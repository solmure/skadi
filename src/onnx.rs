use crate::inputs::*;
#[cfg(feature = "boundaries")]
pub mod boundaries;

use anyhow::{Context, Result, anyhow, ensure};
use ort::{session::Session, value::Tensor};

use serde_json::{Value, json};
use std::{collections::BTreeMap, env, fs, path::Path, time::Instant};
use tokenizers::Tokenizer;

struct Processor {
    tokenizer: Tokenizer,
    vision: Option<Session>,
    audio: Option<Session>,
}

pub(crate) fn environment() -> Result<ort::environment::Environment> {
    let library = env::var_os("ORT_DYLIB_PATH")
        .context("Set ORT_DYLIB_PATH to the ONNX Runtime shared library")?;
    Ok(ort::init_from(library)?.build()?)
}

enum Workload {
    Backbone,
    Multimodal,
    ContextLimit,
}

impl Processor {
    fn load(
        environment: &ort::environment::Environment,
        root: &Path,
        grade: &str,
        threads: usize,
        workload: Workload,
    ) -> Result<(Self, Session)> {
        let suffix = suffix(grade)?;
        let media = matches!(workload, Workload::Multimodal | Workload::ContextLimit);
        ensure!(
            threads > 0 && threads <= std::thread::available_parallelism()?.get(),
            "Invalid thread count {threads}"
        );
        let load = |part: &str| -> Result<Session> {
            let path = root.join("onnx").join(format!("{part}_{suffix}.onnx"));
            let mut builder = Session::builder(environment)?
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("{e}"))?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| anyhow!("{e}"))?;
            // The allocator otherwise retains large attention buffers between layers.
            if matches!(workload, Workload::ContextLimit) {
                builder = builder
                    .with_execution_providers([ort::ep::CPU::default()
                        .with_arena_allocator(false)
                        .build()])
                    .map_err(|e| anyhow!("{e}"))?
                    .with_memory_pattern(false)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            builder
                .commit_from_file(&path)
                .with_context(|| format!("Loading {}", path.display()))
        };
        Ok((
            Self {
                tokenizer: Tokenizer::from_file(root.join("tokenizer.json"))
                    .map_err(|e| anyhow!("Loading tokenizer: {e}"))?,
                vision: media.then(|| load("vision_encoder")).transpose()?,
                audio: media.then(|| load("audio_encoder")).transpose()?,
            },
            load("model")?,
        ))
    }
}
impl Prepare for Processor {
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn encode_audio(
        &mut self,
        features: Vec<f32>,
        mask: Vec<bool>,
        tokens: usize,
    ) -> Result<Vec<f32>> {
        let n = mask.len();
        let out = self
            .audio
            .as_mut()
            .context("Audio encoder required")?
            .run(ort::inputs![
                "input_features"=>Tensor::from_array(([1,n,audio::BINS],features))?,
                "input_features_mask"=>Tensor::from_array(([1,n],mask))?
            ])?;
        let (shape, values) = out["audio_features"].try_extract_tensor::<f32>()?;
        check_features(shape, values, tokens).context("Audio encoder")?;

        Ok(values.to_vec())
    }
    fn encode_image(&mut self, p: media::Patches) -> Result<Vec<f32>> {
        let n = p.positions.len() / 2;
        let out = self
            .vision
            .as_mut()
            .context("Vision encoder required")?
            .run(ort::inputs![
                "pixel_values"=>Tensor::from_array(([1,n,media::WIDTH],p.pixels))?,
                "pixel_position_ids"=>Tensor::from_array(([1,n,2],p.positions))?
            ])?;
        let (shape, values) = out["image_features"].try_extract_tensor::<f32>()?;
        check_features(shape, values, p.tokens).context("Vision encoder")?;

        Ok(values.to_vec())
    }
}

fn embed(backbone: &mut Session, batch: &[&Prepared]) -> Result<Vec<Vec<f32>>> {
    let n = batch.len();
    let width = batch
        .iter()
        .map(|p| p.ids.len())
        .max()
        .context("Empty batch")?;
    let mut ids = vec![0i64; n * width];
    let mut mask = vec![0i64; n * width];
    for (i, p) in batch.iter().enumerate() {
        let range = i * width..i * width + p.ids.len();
        ids[range.clone()].copy_from_slice(&p.ids);
        mask[range].fill(1);
    }
    let features = |get: fn(&Prepared) -> &[f32]| {
        let data: Vec<_> = batch.iter().flat_map(|p| get(p)).copied().collect();
        Tensor::from_array(([data.len() / HIDDEN, HIDDEN], data))
    };
    let out = backbone.run(ort::inputs![
        "input_ids"=>Tensor::from_array(([n,width],ids))?,
        "attention_mask"=>Tensor::from_array(([n,width],mask))?,
        "image_features"=>features(|p|&p.images)?,
        "video_features"=>features(|p|&p.videos)?,
        "audio_features"=>features(|p|&p.sounds)?
    ])?;
    let (shape, values) = out["sentence_embedding"].try_extract_tensor::<f32>()?;
    ensure!(
        **shape == [n as i64, DIM as i64],
        "Unexpected embedding shape {shape:?}"
    );
    values
        .as_chunks::<DIM>()
        .0
        .iter()
        .map(|v| {
            checked_embedding(v)?;
            Ok(v.to_vec())
        })
        .collect()
}

/// A reusable CPU reference for comparing text batches with the native engine.
#[cfg(feature = "cpu")]
pub struct TextEngine {
    processor: Processor,
    backbone: Session,
}

#[cfg(feature = "cpu")]
impl TextEngine {
    #[cfg(all(test, feature = "retrieval"))]
    pub(crate) fn pilot_item(
        &mut self,
        dir: &Path,
        request: &Request,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let input = self.processor.prepare(dir, request)?;
        ensure!(input.ids.len() <= 2048, "ONNX pilot limit exceeded");
        let vector = embed(&mut self.backbone, &[&input])?.remove(0);
        Ok((input.ids, vector))
    }

    pub fn open(root: &Path, grade: &str, threads: usize) -> Result<Self> {
        Self::open_in(&environment()?, root, grade, threads)
    }

    pub(crate) fn open_in(
        environment: &ort::environment::Environment,
        root: &Path,
        grade: &str,
        threads: usize,
    ) -> Result<Self> {
        let (processor, backbone) =
            Processor::load(environment, root, grade, threads, Workload::Backbone)?;
        Ok(Self {
            processor,
            backbone,
        })
    }

    pub fn embed_batch(&mut self, dir: &Path, batch: &[&Request]) -> Result<Vec<crate::Embedding>> {
        let dir = dir.canonicalize()?;
        let inputs = batch
            .iter()
            .map(|request| {
                ensure!(
                    request.parts.iter().all(|p| matches!(p, Part::Text(_))),
                    "The reference text engine accepts only text"
                );
                self.processor.prepare(&dir, request)
            })
            .collect::<Result<Vec<_>>>()?;
        let vectors = embed(&mut self.backbone, &inputs.iter().collect::<Vec<_>>())?;
        Ok(inputs
            .into_iter()
            .zip(vectors)
            .map(|(input, values)| crate::Embedding {
                values,
                tokens: input.ids.len(),
                image_rows: 0,
                video_rows: 0,
                audio_rows: 0,
            })
            .collect())
    }
}

#[cfg(feature = "retrieval")]
pub fn pilot(root: &Path, grade: &str, dir: &Path, task: &str, threads: usize) -> Result<()> {
    let sample = crate::fixtures::retrieval::Sample::load(dir, task)?;
    let (mut processor, mut backbone) =
        Processor::load(&environment()?, root, grade, threads, Workload::Backbone)?;
    let metrics = sample.evaluate(|prompt| {
        let request = Request {
            parts: vec![Part::Text(prompt)],
            total_tokens: None,
        };
        let input = processor.prepare(dir, &request)?;
        ensure!(
            input.ids.len() <= 2048,
            "Pilot limit exceeded ({} tokens), no truncation",
            input.ids.len()
        );
        Ok(embed(&mut backbone, &[&input])?.remove(0))
    })?;
    println!(
        "{}",
        json!({"run":"pilot","engine":"onnx-cpu","grade":grade,"task":task,"threads":threads,"results":metrics})
    );
    Ok(())
}

pub fn run(root: &Path, grade: &str, dir: &Path, case: &str, threads: usize) -> Result<()> {
    let dir = dir.canonicalize()?;
    let exported: Value = serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let suite = case == "smoke";
    let batches = if suite {
        crate::fixtures::smoke_plan(&exported)?
    } else {
        Vec::new()
    };
    let requests: BTreeMap<String, Request> = serde_json::from_value(exported)?;
    ensure!(suite || requests.contains_key(case), "Unknown case {case}");
    let start = Instant::now();
    let long = !suite && requests[case].total_tokens.is_some();
    let workload = if long {
        Workload::ContextLimit
    } else if !suite
        && requests[case]
            .parts
            .iter()
            .all(|p| matches!(p, Part::Text(_)))
    {
        Workload::Backbone
    } else {
        Workload::Multimodal
    };
    let (processor, mut backbone) =
        Processor::load(&environment()?, root, grade, threads, workload)?;
    let mut processor = Some(processor);
    eprintln!(
        "Loaded {grade} CPU sessions in {:.0} ms using {threads} thread(s)",
        start.elapsed().as_secs_f64() * 1000.0
    );
    let mut results = BTreeMap::new();
    for (name, request) in &requests {
        // Run the high-memory context limit separately.
        if (suite && request.total_tokens.is_some()) || (!suite && name != case) {
            continue;
        }
        let start = Instant::now();
        let input = processor
            .as_mut()
            .context("Missing processor")?
            .prepare(&dir, request)
            .with_context(|| format!("Preparing {name}"))?;
        let prepared = start.elapsed();
        if long {
            processor.take();
        }
        let vector = embed(&mut backbone, &[&input])?.remove(0);
        let elapsed = start.elapsed();
        let [image, video, audio] = input.counts();
        let mut row = json!({"case":name,"grade":grade,"device":"cpu","threads":threads,
            "tokens":input.ids.len(),"image_rows":image,"video_rows":video,"audio_rows":audio,
            "video_indices":input.frames,"video_seconds":input.timestamps,"mel_frames":input.mel_frames,
            "prepare_ms":prepared.as_secs_f64()*1000.0,"total_ms":elapsed.as_secs_f64()*1000.0,
            "norm":checked_embedding(&vector)?,"dimensions":vector.len()});
        if !suite {
            row["embedding"] = json!(vector);
        }
        println!("{row}");
        results.insert(name.clone(), (input, vector));
    }
    for mut names in batches {
        for _ in 0..2 {
            let batch = names
                .iter()
                .map(|name| {
                    results
                        .get(name)
                        .map(|r| &r.0)
                        .with_context(|| format!("Missing {name}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let embeddings = embed(&mut backbone, &batch)?;
            let mut min_dot = f64::INFINITY;
            for (v, name) in embeddings.iter().zip(&names) {
                let dot = v
                    .iter()
                    .zip(&results[name].1)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum::<f64>();
                min_dot = min_dot.min(dot);
            }
            println!("{}", json!({"batch":names,"grade":grade,"min_dot":min_dot}));
            ensure!(
                min_dot > 0.999,
                "Check alignment of batch {names:?} with individual outputs"
            );
            names.reverse();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserve_special_tokens_and_reject_overflow() {
        let mut ids = vec![2, 17, 1];
        finish_tokens(&mut ids, Some(LIMIT), 3).unwrap();
        assert_eq!(ids.len(), LIMIT);
        assert_eq!(&ids[..3], &[2, 17, 3]);
        assert_eq!(ids.last(), Some(&1));
        assert!(finish_tokens(&mut ids, Some(LIMIT + 1), 3).is_err());
    }

    #[test]
    fn reject_bad_features_and_vectors() {
        assert!(check_features(&[1, 512], &[0.0; 512], 2).is_err());
        assert!(checked_embedding(&[f32::NAN; DIM]).is_err());
        assert!(checked_embedding(&[0.0; DIM]).is_err());
    }
}

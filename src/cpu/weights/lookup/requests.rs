//! Small Q4 request diagnostics. Only the alternating trial keeps two engines open.
use super::*;
use crate::cpu::backbone::gates::{Mode, vector};
use crate::{Embedding, Engine, Part, Request, fixtures, onnx::TextEngine};
use serde_json::json;
use std::{env, path::PathBuf};

mod correction;
mod paired;
#[cfg(feature = "retrieval")]
mod trace;

#[cfg(feature = "retrieval")]
impl Engine {
    pub(crate) fn set_pilot_method(&mut self, method: &str) -> Result<()> {
        configure(self, method)
    }

    pub(crate) fn grouped_pilot(root: &Path, threads: usize, vector_gelu: bool) -> Result<Self> {
        let mut engine = Self::open(root, "q4", threads)?;
        configure(&mut engine, if vector_gelu { "gelu" } else { "columns" })?;
        Ok(engine)
    }

    pub(crate) fn simd_pilot(root: &Path, threads: usize) -> Result<Self> {
        let mut engine = Self::open(root, "q4", threads)?;
        configure(&mut engine, "simd")?;
        Ok(engine)
    }

    pub(crate) fn checked_strided_item(
        &mut self,
        dir: &Path,
        request: &Request,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let w = &self.model.backbone;
        ensure!(
            matches!(w.experiment, Some(Experiment::VectorInput(_, false))) && !w.strided_attention
        );
        let control = self.pilot_item(dir, request)?;
        self.model.backbone.strided_attention = true;
        let candidate = self.pilot_item(dir, request);
        self.model.backbone.strided_attention = false;
        Self::verify_pilot_item(control, candidate?)
    }

    pub(crate) fn checked_pilot_item(
        &mut self,
        dir: &Path,
        request: &Request,
        check_conversion: bool,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        // Change only one operation and reuse the same packed weights for both calls.
        self.model.backbone.gates = check_conversion.then_some(Mode::Selective(None));
        let control = self.pilot_item(dir, request)?;
        let candidate = if check_conversion {
            let Some(Experiment::Columns(packed)) = self.model.backbone.experiment.take() else {
                anyhow::bail!("Expected the grouped control");
            };
            self.model.backbone.experiment = Some(Experiment::VectorInput(packed, false));
            let result = self.pilot_item(dir, request);
            let Some(Experiment::VectorInput(packed, false)) =
                self.model.backbone.experiment.take()
            else {
                anyhow::bail!("Expected vector conversion");
            };
            self.model.backbone.experiment = Some(Experiment::Columns(packed));
            result
        } else {
            self.model.backbone.gates = Some(Mode::Selective(None));
            self.pilot_item(dir, request)
        };
        Self::verify_pilot_item(control, candidate?)
    }

    fn verify_pilot_item(
        (ids, control): (Vec<i64>, Vec<f32>),
        (tokens, output): (Vec<i64>, Vec<f32>),
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        ensure!(
            ids == tokens
                && control.len() == output.len()
                && output
                    .iter()
                    .zip(&control)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "The pilot candidate changed the input or embedding"
        );
        Ok((tokens, output))
    }

    pub(crate) fn pilot_item(
        &mut self,
        dir: &Path,
        request: &Request,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        use crate::inputs::Prepare;
        let model = &mut self.model;
        self.pool.install(|| {
            let input = model.prepare(dir, request)?;
            ensure!(input.ids.len() <= 2048, "Grouped pilot limit exceeded");
            let vector =
                crate::cpu::forward(&model.backbone, std::slice::from_ref(&input), 768)?.remove(0);
            Ok((input.ids, vector.values))
        })
    }
}

pub(super) fn settings() -> Result<(PathBuf, usize)> {
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!((1..=std::thread::available_parallelism()?.get()).contains(&threads));
    Ok((root.into(), threads))
}

fn configure(engine: &mut Engine, method: &str) -> Result<()> {
    let w = &mut engine.model.backbone;
    ensure!(w.bits == 4 && w.matrices.len() == 146);
    w.cache_rotations = method == "rotary";
    w.strided_attention = method == "strided";
    let method = if w.strided_attention { "simd" } else { method };
    w.gates = match method {
        "gelu" => Some(Mode::Vector),
        "selective" | "rotary" | "simd" | "audit" => Some(Mode::Selective(None)),
        _ => None,
    };
    w.experiment = match method {
        "panel" => None,
        #[cfg(feature = "retrieval")]
        "rounded_panel" => Some(Experiment::RoundedPanel),
        "block" => Some(Experiment::Direct(w4a8::Scaling::Block)),
        "simd" | "audit" => Some(Experiment::VectorInput(
            pack(&engine.pool, w, w4a8::Columns::pack, w4a8::Columns::bytes),
            method == "audit",
        )),
        "columns" | "gelu" | "selective" | "rotary" => Some(Experiment::Columns(pack(
            &engine.pool,
            w,
            w4a8::Columns::pack,
            w4a8::Columns::bytes,
        ))),
        "token" => Some(Experiment::Direct(w4a8::Scaling::Token)),
        "byte" => Some(Experiment::Byte(pack(&engine.pool, w, Matrix::pack, |m| {
            size_of_val(m.blocks.as_slice())
        }))),
        _ => anyhow::bail!("Unknown Q4 method {method}"),
    };
    Ok(())
}

fn pack<T: Send>(
    pool: &rayon::ThreadPool,
    w: &Weights,
    create: fn(&Weights, &Packed) -> T,
    storage: fn(&T) -> usize,
) -> Vec<T> {
    let start = Instant::now();
    let matrices = pack_all(pool, w, create);
    let elapsed = start.elapsed();
    let bytes: usize = matrices.iter().map(storage).sum();
    println!(
        "{}",
        json!({"pack_ns":elapsed.as_nanos(),"packed_bytes":bytes,"matrices":matrices.len()})
    );
    matrices
}

fn compare(reference: &[Embedding], output: &[Embedding]) -> Result<serde_json::Value> {
    ensure!(reference.len() == output.len() && !output.is_empty());
    let mut scores = vec![];
    for (a, b) in reference.iter().zip(output) {
        let counts = |v: &Embedding| [v.tokens, v.image_rows, v.video_rows, v.audio_rows];
        ensure!(counts(a) == counts(b) && a.values.len() == 768 && b.values.len() == 768);
        let dot = |x: &Embedding, y: &Embedding| {
            x.values
                .iter()
                .zip(&y.values)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        let norms = [dot(a, a).sqrt(), dot(b, b).sqrt()];
        ensure!(
            norms.iter().all(|n| (n - 1.).abs() < 1e-5),
            "Nonfinite or unnormalized vector"
        );
        let cosine = dot(a, b) / (norms[0] * norms[1]);
        let max_abs = a
            .values
            .iter()
            .zip(&b.values)
            .map(|(x, y)| (x - y).abs())
            .fold(0_f32, f32::max);
        scores.push(json!({"counts":counts(b),"cosine":cosine,"max_abs":max_abs}));
    }
    Ok(json!(scores))
}

#[test]
#[ignore = "requires pinned Q4 backbone and release build"]
fn q4_selective_arithmetic() -> Result<()> {
    let (root, threads) = settings()?;
    let mut engine = Engine::open(&root, "q4", threads)?;
    let dir = tempfile::tempdir()?;
    let inputs = short_text::inputs(&root)?;
    configure(&mut engine, "columns")?;
    for (group, size) in [(0, 1), (1, 4)] {
        let tokens = short_text::LENGTHS[group];
        let prompts = inputs[group][..size]
            .iter()
            .map(|s| Request {
                parts: vec![Part::Text(s.clone())],
                total_tokens: None,
            })
            .collect::<Vec<_>>();
        let batch = prompts.iter().collect::<Vec<_>>();
        engine.model.backbone.gates = None;
        let original = engine.embed_batch(dir.path(), &batch, 768)?;
        ensure!(original.len() == size && original.iter().all(|v| v.tokens == tokens));
        engine.model.backbone.gates = Some(Mode::Selective(Some(Default::default())));
        let checked = engine.embed_batch(dir.path(), &batch, 768)?;
        let Some(Mode::Selective(Some([ff, ple]))) = engine.model.backbone.gates.take() else {
            unreachable!()
        };
        let ff = ff.into_inner().unwrap();
        let ple = ple.into_inner().unwrap();
        ensure!(ff.lanes() == size * tokens * 24 * 2048 && ple.lanes() == size * tokens * 24 * 512);
        engine.model.backbone.gates = Some(Mode::Selective(None));
        let unchecked = engine.embed_batch(dir.path(), &batch, 768)?;
        for result in [&checked, &unchecked] {
            compare(&original, result)?;
            for (a, b) in original.iter().zip(result) {
                ensure!(
                    a.values
                        .iter()
                        .zip(&b.values)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "Embedding changed"
                );
            }
        }
        println!(
            "{}",
            json!({"threads":threads,"tokens":tokens,"batch":size,"ff":ff,"ple":ple,
            "avx2_fma":vector::available(),"blocks_equal":true,"embeddings_equal":true})
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_selective_requests() -> Result<()> {
    requests(["onnx", "columns", "gelu", "selective"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_rotary_requests() -> Result<()> {
    requests(["onnx", "selective", "rotary"])
}

#[test]
#[ignore = "requires pinned Q4 backbone and release build"]
fn q4_simd_arithmetic() -> Result<()> {
    let (root, threads) = settings()?;
    let mut engine = Engine::open(&root, "q4", threads)?;
    let dir = tempfile::tempdir()?;
    let texts = short_text::inputs(&root)?;
    for (group, size) in [(0, 1), (1, 4)] {
        let items = texts[group][..size]
            .iter()
            .map(|s| Request {
                parts: vec![Part::Text(s.clone())],
                total_tokens: None,
            })
            .collect::<Vec<_>>();
        let batch = items.iter().collect::<Vec<_>>();
        let mut reference = None;
        for method in ["selective", "audit", "simd"] {
            configure(&mut engine, method)?;
            let output = engine.embed_batch(dir.path(), &batch, 768)?;
            ensure!(
                output.len() == size
                    && output
                        .iter()
                        .all(|v| v.tokens == short_text::LENGTHS[group])
            );
            let vectors = output.iter().map(bits).collect::<Vec<_>>();
            ensure!(*reference.get_or_insert_with(|| vectors.clone()) == vectors);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2");
        println!(
            "{}",
            json!({"batch":size,"tokens":short_text::LENGTHS[group],"threads":threads,"avx2":avx2,"blocks_equal":true,"embeddings_equal":true})
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_simd_requests() -> Result<()> {
    requests(["onnx", "selective", "simd"])
}

#[test]
#[ignore = "requires the pinned Q4 export and ONNX Runtime"]
fn q4_strided_requests() -> Result<()> {
    requests(["onnx", "simd", "strided"])
}

fn bits(v: &Embedding) -> Vec<u32> {
    v.values.iter().map(|x| x.to_bits()).collect()
}

#[test]
#[ignore = "requires pinned Q4 backbone and release build"]
fn q4_gelu_arithmetic() -> Result<()> {
    let (root, threads) = settings()?;
    let mut engine = Engine::open(&root, "q4", threads)?;
    let dir = tempfile::tempdir()?;
    let prompts = short_text::inputs(&root)?[1][..4]
        .iter()
        .map(|s| Request {
            parts: vec![Part::Text(s.clone())],
            total_tokens: None,
        })
        .collect::<Vec<_>>();
    let batch = prompts.iter().collect::<Vec<_>>();
    configure(&mut engine, "columns")?;
    engine.model.backbone.gates = Some(Mode::Audit(Default::default()));
    let control = engine.embed_batch(dir.path(), &batch, 768)?;
    ensure!(control.len() == 4 && control.iter().all(|v| v.tokens == 32));
    let Some(Mode::Audit(data)) = engine.model.backbone.gates.take() else {
        unreachable!()
    };
    let [ff, ple] = data.into_inner().unwrap();
    engine.model.backbone.gates = Some(Mode::Vector);
    let output = engine.embed_batch(dir.path(), &batch, 768)?;
    println!(
        "{}",
        json!({"threads":threads,"avx2_fma":vector::available(),
        "ff":ff.report(2048,128),"ple":ple.report(512,128),
        "vs_columns":compare(&control,&output)?})
    );
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_gelu_requests() -> Result<()> {
    requests(["onnx", "columns", "gelu"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_byte_requests() -> Result<()> {
    requests(["onnx", "panel", "byte"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_direct_requests() -> Result<()> {
    requests(["onnx", "panel", "block", "byte", "token"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_columns_requests() -> Result<()> {
    requests(["onnx", "panel", "block", "columns"])
}

fn requests<const N: usize>(methods: [&str; N]) -> Result<()> {
    let (root, threads) = settings()?;
    let texts = short_text::inputs(&root)?;
    // ONNX Runtime allows only one environment in this process. Reopen
    // each session inside it so only one model is resident at a time.
    let environment = crate::onnx::environment()?;
    let dir = tempfile::tempdir()?;
    let mut references = [None, None];
    let mut direct = [None, None];
    for reverse in [false, true] {
        let mut order = methods;
        if reverse {
            order.reverse();
        }
        for method in order {
            let start = Instant::now();
            let mut native = None;
            let mut ort = None;
            if method == "onnx" {
                ort = Some(TextEngine::open_in(&environment, &root, "q4", threads)?);
            } else {
                native = Some(Engine::open(&root, "q4", threads)?);
            }
            let open_ns = start.elapsed().as_nanos();
            if let Some(native) = &mut native {
                configure(native, method)?;
            }
            let mut cases = [(0, 1), (1, 4)];
            if reverse {
                cases.reverse();
            }
            for (group, size) in cases {
                let tokens = short_text::LENGTHS[group];
                let requests: Vec<_> = texts[group][..size]
                    .iter()
                    .map(|s| Request {
                        parts: vec![Part::Text(s.clone())],
                        total_tokens: None,
                    })
                    .collect();
                let batch: Vec<_> = requests.iter().collect();
                let mut samples = vec![];
                let mut scores = None;
                for i in 0..8 {
                    let start = Instant::now();
                    let output = match native.as_mut() {
                        Some(engine) => engine.embed_batch(dir.path(), &batch, 768)?,
                        None => ort.as_mut().unwrap().embed_batch(dir.path(), &batch)?,
                    };
                    let ns = start.elapsed().as_nanos();
                    ensure!(output.len() == size && output.iter().all(|v| v.tokens == tokens));
                    if i >= 3 {
                        samples.push(ns);
                    }
                    if methods
                        .iter()
                        .any(|m| matches!(*m, "columns" | "rotary" | "simd"))
                        && matches!(
                            method,
                            "block" | "columns" | "selective" | "rotary" | "simd" | "strided"
                        )
                    {
                        let vectors: Vec<_> = output.iter().map(bits).collect();
                        ensure!(
                            *direct[group].get_or_insert_with(|| vectors.clone()) == vectors,
                            "Experiment changed text embeddings"
                        );
                    }
                    if references[group].is_none() {
                        ensure!(method == "onnx");
                        compare(&output, &output)?;
                        references[group] = Some(output);
                    } else {
                        let result = compare(references[group].as_ref().unwrap(), &output)?;
                        ensure!(
                            *scores.get_or_insert_with(|| result.clone()) == result,
                            "Unstable vector diagnostics"
                        );
                    }
                }
                println!(
                    "{}",
                    json!({"method":method,"threads":threads,"reverse":reverse,"tokens":tokens,
                    "batch":size,"open_ns":open_ns,"samples_ns":samples,"vs_onnx":scores})
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_byte_inputs() -> Result<()> {
    inputs(&["byte"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_direct_inputs() -> Result<()> {
    inputs(&["block", "token"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_selective_inputs() -> Result<()> {
    inputs(&["columns", "selective"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_rotary_inputs() -> Result<()> {
    inputs(&["selective", "rotary"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_simd_inputs() -> Result<()> {
    inputs(&["selective", "simd"])
}

#[test]
#[ignore = "requires the pinned Q4 export and FFmpeg"]
fn q4_strided_inputs() -> Result<()> {
    inputs(&["simd", "strided"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_gelu_inputs() -> Result<()> {
    inputs(&["columns", "gelu"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_columns_inputs() -> Result<()> {
    inputs(&["block", "columns"])
}

fn inputs(methods: &[&str]) -> Result<()> {
    let (root, threads) = settings()?;
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("fixtures");
    fixtures::run(fixtures::Mode::Export(&dir))?;
    let inputs: HashMap<String, Request> =
        serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let mut engine = Engine::open(&root, "q4", threads)?;
    let longer = Request {
        parts: vec![Part::Text(short_text::inputs(&root)?[1][1].clone())],
        total_tokens: None,
    };
    let unequal = [&inputs["code"], &longer];
    let mixed = [&inputs["all"]];
    let baseline = engine.embed_batch(&dir, &unequal, 768)?;
    ensure!((baseline[0].tokens, baseline[1].tokens) == (16, 32));
    let media = engine.embed_batch(&dir, &mixed, 768)?;
    ensure!(media[0].audio_rows > 0 && media[0].image_rows > 0 && media[0].video_rows > 0);
    let mut direct = None;
    let mut columns = None;
    for &method in methods {
        configure(&mut engine, method)?;
        let output = engine.embed_batch(&dir, &unequal, 768)?;
        let reversed = engine.embed_batch(&dir, &[unequal[1], unequal[0]], 768)?;
        for ((v, item), other) in output.iter().zip(unequal).zip(reversed.iter().rev()) {
            ensure!(
                bits(v) == bits(other) && bits(v) == bits(&engine.embed(&dir, item, 768)?),
                "Batch changed the vector"
            );
        }
        let all = engine.embed_batch(&dir, &mixed, 768)?;
        if methods.contains(&"gelu") {
            if method == "columns" {
                columns = Some((output, all));
                continue;
            }
            let (text, mixed) = columns.as_ref().context("Run grouped control first")?;
            println!(
                "{}",
                json!({"method":method, "threads":threads,
                "unequal_vs_columns":compare(text,&output)?, "mixed_vs_columns":compare(mixed,&all)?,
                "unequal_vs_native":compare(&baseline,&output)?, "mixed_vs_native":compare(&media,&all)?})
            );
            continue;
        }
        if methods
            .iter()
            .any(|m| matches!(*m, "columns" | "rotary" | "simd"))
        {
            let vectors: Vec<_> = output.iter().chain(&all).map(bits).collect();
            ensure!(
                *direct.get_or_insert_with(|| vectors.clone()) == vectors,
                "Experiment changed unequal or mixed embeddings"
            );
        }
        println!(
            "{}",
            json!({"method":method,"threads":threads,"unequal_vs_native":compare(&baseline,&output)?,
        "mixed_vs_native":compare(&media,&all)?})
        );
    }
    Ok(())
}

//! Native EG2 forward pass. ONNX is only the on-disk format.
mod audio;
mod backbone;
mod math;
mod vision;
mod weights;

use crate::inputs::{HIDDEN, Prepare, Request, check_features, media::Patches, suffix};
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;
use weights::Weights;

struct Model {
    root: PathBuf,
    grade: String,
    tokenizer: Tokenizer,
    backbone: Weights,
    vision: Option<Weights>,
    audio: Option<Weights>,
}

impl Model {
    fn open(root: &Path, grade: &str) -> Result<Self> {
        suffix(grade)?;
        let tokenizer = Tokenizer::from_bytes(weights::verified(root, "tokenizer.json")?)
            .map_err(|e| anyhow!("Loading tokenizer: {e}"))?;
        Ok(Self {
            root: root.canonicalize()?,
            grade: grade.to_owned(),
            tokenizer,
            backbone: Weights::open(root, grade, "model")?,
            vision: None,
            audio: None,
        })
    }
}

impl Prepare for Model {
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn encode_audio(
        &mut self,
        features: Vec<f32>,
        mask: Vec<bool>,
        tokens: usize,
    ) -> Result<Vec<f32>> {
        if self.audio.is_none() {
            self.audio = Some(Weights::open(&self.root, &self.grade, "audio_encoder")?);
        }
        let values = audio::encode(self.audio.as_ref().unwrap(), &features, &mask);
        validate(&values, tokens)?;
        Ok(values)
    }
    fn encode_image(&mut self, p: Patches) -> Result<Vec<f32>> {
        if self.vision.is_none() {
            self.vision = Some(Weights::open(&self.root, &self.grade, "vision_encoder")?);
        }
        let tokens = p.tokens;
        let values = vision::encode(self.vision.as_ref().unwrap(), p)?;
        validate(&values, tokens)?;
        Ok(values)
    }
}

fn validate(values: &[f32], tokens: usize) -> Result<()> {
    ensure!(values.len().is_multiple_of(HIDDEN), "Partial feature row");
    check_features(
        &[(values.len() / HIDDEN) as i64, HIDDEN as i64],
        values,
        tokens,
    )
}

/// Loaded CPU model and a dedicated worker pool. The first request of
/// each media type loads that encoder and keeps it for subsequent calls.
pub struct Engine {
    model: Model,
    pool: rayon::ThreadPool,
}

/// One normalized embedding with the input token and feature counts.
#[derive(Debug)]
pub struct Embedding {
    pub values: Vec<f32>,
    pub tokens: usize,
    pub image_rows: usize,
    pub video_rows: usize,
    pub audio_rows: usize,
}

impl Engine {
    /// Open the pinned Q4 or Q8 tokenizer and backbone from a local directory.
    pub fn open(root: &Path, grade: &str, threads: usize) -> Result<Self> {
        ensure!(
            (1..=std::thread::available_parallelism()?.get()).contains(&threads),
            "Invalid thread count"
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        Ok(Self {
            model: Model::open(root, grade)?,
            pool,
        })
    }

    /// Run one request. Text parts should already include the desired task prompt.
    pub fn embed(&mut self, dir: &Path, request: &Request, dim: usize) -> Result<Embedding> {
        self.embed_batch(dir, &[request], dim)?
            .pop()
            .context("Missing embedding")
    }

    /// Process requests in order, resolving media paths under dir. Bound the
    /// temporary backbone storage by splitting before 8,192 total tokens.
    pub fn embed_batch(
        &mut self,
        dir: &Path,
        batch: &[&Request],
        dim: usize,
    ) -> Result<Vec<Embedding>> {
        ensure!(!batch.is_empty(), "Empty batch");
        ensure!(
            matches!(dim, 768 | 512 | 256 | 128),
            "Choose 768, 512, 256 or 128 dimensions"
        );
        let dir = dir.canonicalize()?;
        let model = &mut self.model;
        self.pool.install(|| {
            let mut result = Vec::with_capacity(batch.len());
            let mut group = Vec::new();
            let mut tokens = 0;
            for (i, request) in batch.iter().enumerate() {
                let input = model
                    .prepare(&dir, request)
                    .with_context(|| format!("Preparing request {}", i + 1))?;
                if tokens + input.ids.len() > crate::inputs::LIMIT {
                    result.extend(forward(&model.backbone, &group, dim)?);
                    group.clear();
                    tokens = 0;
                }
                tokens += input.ids.len();
                group.push(input);
            }
            result.extend(forward(&model.backbone, &group, dim)?);
            Ok(result)
        })
    }
}

fn forward(
    model: &Weights,
    group: &[crate::inputs::Prepared],
    dim: usize,
) -> Result<Vec<Embedding>> {
    let vectors = backbone::embed(model, group, dim)?;
    Ok(group
        .iter()
        .zip(vectors)
        .map(|(input, values)| {
            let [image_rows, video_rows, audio_rows] = input.counts();
            Embedding {
                values,
                tokens: input.ids.len(),
                image_rows,
                video_rows,
                audio_rows,
            }
        })
        .collect())
}

pub fn run(
    root: &Path,
    grade: &str,
    dir: &Path,
    cases: &str,
    threads: usize,
    dim: usize,
) -> Result<()> {
    let requests: BTreeMap<String, Request> =
        serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let batch = cases
        .split(',')
        .map(|name| {
            requests
                .get(name)
                .with_context(|| format!("Unknown case {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut engine = Engine::open(root, grade, threads)?;
    let start = Instant::now();
    let vectors = engine.embed_batch(dir, &batch, dim)?;
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    for (name, v) in cases.split(',').zip(vectors) {
        println!(
            "{}",
            json!({"case":name,"engine":"eg2-rust","device":"cpu","threads":threads,
            "grade":grade,"dimensions":dim,"tokens":v.tokens,"image_rows":v.image_rows,
            "video_rows":v.video_rows,"audio_rows":v.audio_rows,"batch_ms":elapsed,
            "embedding":v.values})
        );
    }
    Ok(())
}

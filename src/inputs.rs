pub(crate) mod audio;
pub(crate) mod media;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use std::path::Path;
use tokenizers::Tokenizer;
pub const HIDDEN: usize = 512;
pub const DIM: usize = 768;
pub const LIMIT: usize = 8192;

#[derive(Deserialize)]
pub struct Request {
    pub parts: Vec<Part>,
    pub total_tokens: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Part {
    Text(String),
    Image(String),
    Audio(String),
    Video(String),
}

#[derive(Default)]
pub struct Prepared {
    pub ids: Vec<i64>,
    pub images: Vec<f32>,
    pub videos: Vec<f32>,
    pub sounds: Vec<f32>,
    pub frames: Vec<usize>,
    pub timestamps: Vec<f64>,
    pub mel_frames: Vec<usize>,
}

impl Prepared {
    pub fn counts(&self) -> [usize; 3] {
        [
            self.images.len() / HIDDEN,
            self.videos.len() / HIDDEN,
            self.sounds.len() / HIDDEN,
        ]
    }
}

pub fn checked_embedding(x: &[f32]) -> Result<f32> {
    ensure!(x.len() == DIM, "Expected {DIM} values");
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    ensure!((norm - 1.0).abs() < 1e-4, "Invalid embedding norm {norm}");
    Ok(norm)
}

pub fn check_features(shape: &[i64], values: &[f32], expected: usize) -> Result<()> {
    ensure!(
        expected > 0 && shape == [expected as i64, HIDDEN as i64],
        "Expected [{expected}, {HIDDEN}], got {shape:?}"
    );
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Nonfinite media features"
    );
    Ok(())
}

pub fn path_in(dir: &Path, name: &str) -> Result<std::path::PathBuf> {
    let file = dir.join(name).canonicalize()?;
    ensure!(
        file.starts_with(dir) && file.is_file(),
        "Invalid fixture path {name}"
    );
    Ok(file)
}

pub fn finish_tokens(ids: &mut Vec<i64>, total: Option<usize>, filler: i64) -> Result<()> {
    ensure!(
        ids.first() == Some(&2) && ids.last() == Some(&1),
        "Expected EG2 BOS and EOS"
    );
    let target = total.unwrap_or(ids.len());
    ensure!(
        (ids.len()..=LIMIT).contains(&target),
        "Invalid EG2 sequence length {target} with {} input tokens",
        ids.len()
    );
    ids.pop();
    ids.resize(target - 1, filler);
    ids.push(1);
    Ok(())
}

pub fn suffix(grade: &str) -> Result<&'static str> {
    match grade {
        "q4" => Ok("q4"),
        "q8" => Ok("quantized"),
        _ => bail!("Choose q4 or q8"),
    }
}

pub trait Prepare {
    fn tokenizer(&self) -> &Tokenizer;
    fn encode_audio(
        &mut self,
        features: Vec<f32>,
        mask: Vec<bool>,
        tokens: usize,
    ) -> Result<Vec<f32>>;
    fn encode_image(&mut self, p: media::Patches) -> Result<Vec<f32>>;
    fn prepare(&mut self, dir: &Path, case: &Request) -> Result<Prepared> {
        let mut input = Prepared::default();
        let mut prompt = String::new();
        for part in &case.parts {
            match part {
                Part::Text(text) => prompt.push_str(text),
                Part::Audio(name) => {
                    let data = media::audio_samples(&path_in(dir, name)?)?;
                    let (features, mask) = audio::log_mel(&data)?;
                    let n = mask.len();
                    input.mel_frames.push(n);
                    let tokens = mask.iter().filter(|&&v| v).count().div_ceil(4);
                    input
                        .sounds
                        .extend(self.encode_audio(features, mask, tokens)?);
                    prompt.push_str("<|audio>");
                    prompt.push_str(&"<|audio|>".repeat(tokens));
                    prompt.push_str("<audio|>");
                }
                Part::Image(name) | Part::Video(name) => {
                    let video = matches!(part, Part::Video(_));
                    let budget = if video { 140 } else { 280 };
                    let frames = media::frames(&path_in(dir, name)?, video)?;
                    if video {
                        input.frames.extend(frames.indices);
                        input.timestamps.extend(frames.timestamps);
                    }
                    for frame in frames.images {
                        let p = media::patches(&frame, budget);
                        let tokens = p.tokens;
                        let values = self.encode_image(p)?;
                        let placeholder = if video {
                            input.videos.extend_from_slice(&values);
                            "<|video|>"
                        } else {
                            input.images.extend_from_slice(&values);
                            "<|image|>"
                        };
                        prompt.push_str("<|image>");
                        prompt.push_str(&placeholder.repeat(tokens));
                        prompt.push_str("<image|>");
                    }
                }
            }
        }
        let encode = |text: &str, special| {
            self.tokenizer()
                .encode(text, special)
                .map_err(|e| anyhow!("Tokenizing: {e}"))
        };
        input.ids = encode(&prompt, true)?
            .get_ids()
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let filler = *encode("train", false)?
            .get_ids()
            .first()
            .context("Missing filler token")?;
        finish_tokens(&mut input.ids, case.total_tokens, filler.into())?;
        for (id, count) in [258880, 258884, 258881].into_iter().zip(input.counts()) {
            ensure!(
                input.ids.iter().filter(|&&v| v == id).count() == count,
                "Placeholder {id} doesn't match {count} features"
            );
        }
        Ok(input)
    }
}

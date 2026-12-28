use anyhow::{Context, Result, ensure};
use image::{
    RgbImage,
    imageops::{FilterType, resize},
};
use serde::Deserialize;
use std::{path::Path, process::Command};

pub const PATCH: usize = 16;
pub const WIDTH: usize = PATCH * PATCH * 3;
const POOL: usize = 3;

pub fn audio_samples(path: &Path) -> Result<Vec<u8>> {
    // Decode one extra second so we can reject overlong input.
    decode(
        path,
        &["-vn", "-ar", "16000", "-ac", "1", "-t", "31", "-f", "f32le"],
    )
}

fn decode(path: &Path, options: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
        ])
        .arg(path)
        .args(options)
        .args(["-threads", "1", "pipe:1"])
        .output()
        .context("Starting ffmpeg")?;
    ensure!(
        out.status.success() && !out.stdout.is_empty(),
        "Could not decode {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(out.stdout)
}

#[derive(Deserialize)]
struct Stream {
    width: u32,
    height: u32,
}

fn sample(count: usize, limit: usize) -> Vec<usize> {
    let k = count.min(limit);
    (0..k).map(|i| (2 * i + 1) * count / (2 * k)).collect()
}

pub struct Frames {
    pub indices: Vec<usize>,
    pub timestamps: Vec<f64>,
    pub images: Vec<RgbImage>,
}

pub fn frames(path: &Path, video: bool) -> Result<Frames> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:frame=best_effort_timestamp_time",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("Starting ffprobe")?;
    ensure!(out.status.success(), "Could not probe {}", path.display());
    #[derive(Deserialize)]
    struct Frame {
        best_effort_timestamp_time: Option<String>,
    }
    #[derive(Deserialize)]
    struct Metadata {
        frames: Vec<Frame>,
        streams: Vec<Stream>,
    }
    let meta: Metadata = serde_json::from_slice(&out.stdout)?;
    let Stream { width, height } = *meta.streams.first().context("Missing video stream")?;
    let count = meta.frames.len();
    ensure!(
        count > 0 && (video || count == 1),
        "Invalid input frame count {count}"
    );
    let indices = sample(count, 16);
    let mut timestamps = Vec::new();
    if video {
        for &i in &indices {
            timestamps.push(
                meta.frames[i]
                    .best_effort_timestamp_time
                    .as_deref()
                    .context("Missing video timestamp")?
                    .parse()?,
            );
        }
    }
    // Keep only selected RGB frames in memory, even for long inputs.
    let pixels = width as u64 * height as u64;
    ensure!(
        pixels > 0 && pixels <= 128 * 1024 * 1024 / (3 * indices.len() as u64),
        "Selected frames must fit the smoke runner's 128 MiB RGB budget"
    );
    let size = pixels as usize * 3;
    let filter = format!(
        "select={}",
        indices
            .iter()
            .map(|i| format!("eq(n\\,{i})"))
            .collect::<Vec<_>>()
            .join("+")
    );
    let data = decode(
        path,
        &[
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            &filter,
            "-pix_fmt",
            "rgb24",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
        ],
    )?;
    ensure!(
        data.len() == size * indices.len(),
        "Unexpected decoded RGB frame count"
    );
    let images = data
        .chunks_exact(size)
        .map(|bytes| {
            RgbImage::from_raw(width, height, bytes.to_vec()).context("Missing RGB pixels")
        })
        .collect::<Result<_>>()?;
    Ok(Frames {
        indices,
        timestamps,
        images,
    })
}

pub struct Patches {
    pub pixels: Vec<f32>,
    pub positions: Vec<i64>,
    pub tokens: usize,
}

pub fn patches(image: &RgbImage, budget: usize) -> Patches {
    let (w, h) = image.dimensions();
    let scale = (budget as f64 / (w as f64 * h as f64)).sqrt();
    let side = |x| ((x as f64 * scale).floor() as usize).clamp(1, budget) * PATCH * POOL;
    let (width, height) = (side(w), side(h));
    let resized = resize(image, width as u32, height as u32, FilterType::CatmullRom);
    let count = budget * POOL * POOL;
    let mut pixels = Vec::with_capacity(count * WIDTH);
    let mut positions = Vec::with_capacity(count * 2);
    // Patches run left to right, with interleaved RGB values inside each row.
    for y in (0..height).step_by(PATCH) {
        for x in (0..width).step_by(PATCH) {
            positions.extend([(x / PATCH) as i64, (y / PATCH) as i64]);
            for row in y..y + PATCH {
                let offset = (row * width + x) * 3;
                pixels.extend(
                    resized.as_raw()[offset..offset + PATCH * 3]
                        .iter()
                        .map(|&v| v as f32 / 255.0),
                );
            }
        }
    }
    let tokens = positions.len() / (2 * POOL * POOL);
    pixels.resize(count * WIDTH, 0.0);
    positions.resize(count * 2, -1);
    Patches {
        pixels,
        positions,
        tokens,
    }
}

#[test]
fn midpoint_sampling_and_patch_padding() {
    assert_eq!(sample(4, 16), [0, 1, 2, 3]);
    assert_eq!(sample(32, 16), (1..32).step_by(2).collect::<Vec<_>>());
    let p = patches(&RgbImage::from_pixel(48, 48, image::Rgb([255, 0, 0])), 2);
    assert_eq!(p.tokens, 1);
    assert_eq!(&p.pixels[..3], &[1.0, 0.0, 0.0]);
    assert_eq!(&p.positions[..8], &[0, 0, 1, 0, 2, 0, 0, 1]);
    assert!(p.positions[18..].iter().all(|&v| v == -1));
}

#[test]
#[ignore = "requires FFmpeg and ffprobe with the fixture filters"]
fn sampled_frames_match_full_decode() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("fixtures");
    crate::fixtures::run(crate::fixtures::Mode::Export(&dir))?;
    for (name, video) in [
        ("long.mkv", true),
        ("short.mkv", true),
        ("page.png", false),
        ("chart.png", false),
    ] {
        let path = dir.join(name);
        let all = decode(
            &path,
            &[
                "-an",
                "-pix_fmt",
                "rgb24",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
            ],
        )?;
        let selected = frames(&path, video)?;
        for (j, (&i, frame)) in selected.indices.iter().zip(&selected.images).enumerate() {
            let size = frame.as_raw().len();
            assert_eq!(&all[i * size..(i + 1) * size], frame.as_raw());
            if video {
                assert_eq!(selected.timestamps[j], i as f64 / 2.0);
            }
        }
    }
    Ok(())
}

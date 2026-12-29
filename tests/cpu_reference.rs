#![cfg(all(feature = "cpu", feature = "onnx"))]

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use solmure_skadi::{Engine, Part, Request, fixtures};
use std::{collections::BTreeMap, env, fs, path::PathBuf, process::Command};

#[derive(Deserialize)]
struct Reference {
    embedding: Vec<f32>,
    tokens: usize,
    image_rows: usize,
    video_rows: usize,
    audio_rows: usize,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

// Never open a second copy of the model while the reference is loaded.
#[test]
#[ignore = "requires local EG2 weights, ONNX Runtime and FFmpeg"]
fn mixed_cpu_matches_reference() -> Result<()> {
    compare_cases(&["all", "code"])
}

#[test]
#[ignore = "requires EG2 backbone, ONNX Runtime and FFmpeg fixture tools"]
fn short_cpu_matches_reference() -> Result<()> {
    compare_cases(&["code", "text-en", "text-bn", "source"])
}

#[test]
#[ignore = "requires a pinned EG2 backbone"]
fn uneven_batches_across_projection_cutoff() -> Result<()> {
    let root = PathBuf::from(env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?);
    let grade = env::var("EG2_GRADE")?;
    let threads = env::var("EG2_THREADS").unwrap_or_else(|_| "1".into());
    let mut engine = Engine::open(&root, &grade, threads.parse()?)?;
    let query = |text: &str, tokens| Request {
        parts: vec![Part::Text(format!("task: search result | query: {text}"))],
        total_tokens: Some(tokens),
    };
    // The single requests use panels. At 257 total rows the batch uses
    // the full matrix, with the same positions and pooling per request.
    let a = query("morning train", 97);
    let first = engine.embed(&root, &a, 768)?;
    for length in [159, 160] {
        let b = query("indoor plants", length);
        let second = engine.embed(&root, &b, 768)?;
        let batch = engine.embed_batch(&root, &[&a, &b], 768)?;
        assert_eq!(batch.len(), 2);
        assert_eq!((batch[0].tokens, batch[1].tokens), (97, length));
        assert_eq!(batch[0].values, first.values);
        assert_eq!(batch[1].values, second.values);
    }
    Ok(())
}

fn compare_cases(cases: &[&str]) -> Result<()> {
    let root = PathBuf::from(env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?);
    let grade = env::var("EG2_GRADE")?;
    let threads = env::var("EG2_THREADS").unwrap_or_else(|_| "1".into());
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("inputs");
    fixtures::run(fixtures::Mode::Export(&dir))?;
    let inputs: BTreeMap<String, Request> =
        serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let mut refs = Vec::new();
    for case in cases {
        let out = Command::new(env!("CARGO_BIN_EXE_skadi"))
            .arg("onnx")
            .arg(&root)
            .arg(&grade)
            .arg(&dir)
            .arg(case)
            .arg(&threads)
            .output()?;
        ensure!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        refs.push(serde_json::from_slice::<Reference>(&out.stdout)?);
    }
    let mut engine = Engine::open(&root, &grade, threads.parse()?)?;
    let batch: Vec<_> = cases.iter().map(|&name| &inputs[name]).collect();
    let vectors = engine.embed_batch(&dir, &batch, 768)?;
    assert_eq!(vectors.len(), cases.len());
    for (v, r) in vectors.iter().zip(&refs) {
        assert_eq!(
            (v.tokens, v.image_rows, v.video_rows, v.audio_rows),
            (r.tokens, r.image_rows, r.video_rows, r.audio_rows)
        );
        assert_eq!(v.values.len(), 768);
        assert_eq!(r.embedding.len(), 768);
        let similarity = cosine(&v.values, &r.embedding);
        eprintln!("{} tokens, cosine {similarity:.10}", v.tokens);
        assert!(similarity > 0.999);
    }
    let code = cases.iter().position(|&name| name == "code").unwrap();
    for dim in [512, 256, 128] {
        let v = engine.embed(&dir, &inputs["code"], dim)?;
        assert_eq!(v.values.len(), dim);
        assert!((v.values.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-4);
        assert!(cosine(&v.values, &refs[code].embedding[..dim]) > 0.999);
    }
    Ok(())
}

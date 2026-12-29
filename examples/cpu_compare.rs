//! Small fixed-length CPU comparison. One process owns one engine at a time.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use solmure_skadi::{Embedding, Engine, Part, Request, onnx::TextEngine};
use std::{
    env, fs,
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};

#[path = "../benchmarks/short_text.rs"]
mod short_text;
use short_text::{LENGTHS, inputs};

const WARMUPS: usize = 3;
const SAMPLES: usize = 5;

#[derive(Serialize, Deserialize)]
struct Case {
    tokens: usize,
    size: usize,
    ms: Vec<f64>,
    vectors: Vec<Vec<f32>>,
}

#[derive(Serialize, Deserialize)]
struct Run {
    load_ms: f64,
    peak_kib: Option<usize>,
    cases: Vec<Case>,
}

fn peak_kib() -> Option<usize> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn measure(
    batch: &[&Request],
    tokens: usize,
    mut encode: impl FnMut(&[&Request]) -> Result<Vec<Embedding>>,
) -> Result<Case> {
    let mut ms = Vec::new();
    let mut vectors: Vec<Vec<f32>> = Vec::new();
    for round in 0..WARMUPS + SAMPLES {
        let start = Instant::now();
        let result = encode(batch)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        ensure!(
            result.len() == batch.len()
                && result
                    .iter()
                    .all(|v| v.tokens == tokens && v.values.len() == 768),
            "Unexpected batch shape at {tokens} tokens"
        );
        if round >= WARMUPS {
            ms.push(elapsed);
            if vectors.is_empty() {
                vectors = result.into_iter().map(|v| v.values).collect();
            } else {
                ensure!(
                    result.iter().zip(&vectors).all(|(v, r)| v.values == *r),
                    "Output changed during timing"
                );
            }
        }
    }
    Ok(Case {
        tokens,
        size: batch.len(),
        ms,
        vectors,
    })
}

fn worker(
    root: &Path,
    grade: &str,
    threads: usize,
    engine: &str,
    dir: &Path,
    reverse: bool,
) -> Result<()> {
    let texts: Vec<Vec<String>> = serde_json::from_slice(&fs::read(dir.join("texts.json"))?)?;
    let mut schedule: Vec<_> = LENGTHS
        .into_iter()
        .enumerate()
        .flat_map(|(i, n)| [1, 4].map(|b| (i, n, b)))
        .collect();
    if reverse {
        schedule.reverse();
    }
    let start = Instant::now();
    let mut native = None;
    let mut reference = None;
    match engine {
        "skadi" => native = Some(Engine::open(root, grade, threads)?),
        "onnx" => reference = Some(TextEngine::open(root, grade, threads)?),
        _ => anyhow::bail!("Unknown engine"),
    }
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut cases = Vec::new();
    for (i, n, b) in schedule {
        let requests: Vec<_> = texts[i][..b]
            .iter()
            .map(|s| Request {
                parts: vec![Part::Text(s.clone())],
                total_tokens: None,
            })
            .collect();
        let batch = requests.iter().collect::<Vec<_>>();
        let case = measure(&batch, n, |batch| match native.as_mut() {
            Some(engine) => engine.embed_batch(dir, batch, 768),
            None => reference
                .as_mut()
                .context("Missing reference")?
                .embed_batch(dir, batch),
        })?;
        eprintln!("{grade} {engine} {n} tokens x {b} complete");
        cases.push(case);
    }
    cases.sort_by_key(|c| (c.tokens, c.size));
    let run = Run {
        load_ms,
        peak_kib: peak_kib(),
        cases,
    };
    println!("{}", serde_json::to_string(&run)?);
    Ok(())
}

fn stats(ms: &[f64]) -> serde_json::Value {
    let mut times = ms.to_owned();
    times.sort_by(f64::total_cmp);
    let n = times.len();
    json!({"median_ms":(times[(n-1)/2]+times[n/2])/2.,"p95_ms":times[(95*n).div_ceil(100)-1],
        "requests_per_second":1000.*n as f64/times.iter().sum::<f64>(),"ms":ms})
}

fn agreement(a: &[f32], b: &[f32]) -> Result<(f64, f64)> {
    ensure!(a.len() == b.len(), "Unequal dimensions");
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    let (x, y) = (dot(a, a), dot(b, b));
    ensure!(
        (x - 1.).abs() < 0.0002 && (y - 1.).abs() < 0.0002,
        "Invalid embedding"
    );
    Ok((
        dot(a, b) / (x * y).sqrt(),
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from((x - y).abs()))
            .fold(0., f64::max),
    ))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        args.len() == 3 || args.len() == 6,
        "Usage: cpu_compare MODEL_DIR q4|q8 THREADS"
    );
    let root = Path::new(&args[0]);
    let grade = args[1].to_string_lossy();
    let threads = args[2].to_string_lossy().parse()?;
    if args.len() == 6 {
        return worker(
            root,
            &grade,
            threads,
            &args[3].to_string_lossy(),
            Path::new(&args[4]),
            args[5] == "reverse",
        );
    }
    ensure!(!cfg!(debug_assertions), "Use a release build for timing");
    let tmp = tempfile::tempdir()?;
    fs::write(
        tmp.path().join("texts.json"),
        serde_json::to_vec(&inputs(root)?)?,
    )?;
    let mut runs = Vec::new();
    for (name, order) in [
        ("skadi", "forward"),
        ("onnx", "forward"),
        ("onnx", "reverse"),
        ("skadi", "reverse"),
    ] {
        let output = Command::new(env::current_exe()?)
            .args(&args)
            .arg(name)
            .arg(tmp.path())
            .arg(order)
            .stderr(Stdio::inherit())
            .output()?;
        ensure!(
            output.status.success(),
            "{name} failed with {}",
            output.status
        );
        let run: Run = serde_json::from_slice(&output.stdout)?;
        println!(
            "{}",
            json!({"grade":grade,"threads":threads,"engine":name,"order":order,"load_ms":run.load_ms,"peak_kib":run.peak_kib})
        );
        runs.push(run);
    }
    for i in 0..LENGTHS.len() * 2 {
        let first = &runs[0].cases[i];
        let mut minimum = 1.0_f64;
        let mut maximum = 0.0_f64;
        for (a, b) in [(0, 1), (3, 2)] {
            let (a, b) = (&runs[a].cases[i], &runs[b].cases[i]);
            ensure!(
                [a, b].iter().all(|c| c.size == first.size
                    && c.tokens == first.tokens
                    && c.vectors.len() == first.size),
                "Unpaired cases"
            );
            for (x, y) in a.vectors.iter().zip(&b.vectors) {
                let (cosine, error) = agreement(x, y)?;
                minimum = minimum.min(cosine);
                maximum = maximum.max(error);
            }
        }
        let summary = |a: usize, b: usize| {
            stats(
                &[
                    runs[a].cases[i].ms.as_slice(),
                    runs[b].cases[i].ms.as_slice(),
                ]
                .concat(),
            )
        };
        println!(
            "{}",
            json!({"grade":grade,"threads":threads,"tokens":first.tokens,"batch":first.size,
            "skadi":summary(0,3),"onnx":summary(1,2),"min_cosine":minimum,"max_abs":maximum})
        );
    }
    Ok(())
}

#[test]
fn nearest_rank_and_vector_checks() {
    let sample = stats(&[2., 4., 3., 1.]);
    assert_eq!(sample["median_ms"], 2.5);
    assert_eq!(sample["p95_ms"], 4.);
    assert_eq!(sample["requests_per_second"], 400.);
    assert_eq!(agreement(&[1., 0.], &[0., 1.]).unwrap(), (0., 1.));
    assert!(agreement(&[f32::NAN], &[1.]).is_err());
}

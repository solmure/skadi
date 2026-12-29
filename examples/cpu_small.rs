//! Quick local diagnostic. Excludes model loading and JSON I/O.
use anyhow::{Result, ensure};
use serde_json::json;
use solmure_skadi::{Engine, Part, Request};
use std::{collections::BTreeMap, env, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "Usage: cpu_small MODEL_DIR q4|q8 INPUT_DIR THREADS"
    );
    let grade = &args[1];
    let dir = Path::new(&args[2]);
    let threads = args[3].parse()?;
    let cases: BTreeMap<String, Request> =
        serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let names = ["code", "text-en", "text-bn", "source"];
    let mut requests = Vec::new();
    for key in names {
        let Some(input) = cases.get(key) else {
            anyhow::bail!("Missing {key}")
        };
        ensure!(
            input.total_tokens.is_none()
                && matches!(input.parts.as_slice(),[Part::Text(s)] if s.len()<=512),
            "Expected a short text fixture for {key}"
        );
        requests.push(input);
    }
    let mut engine = Engine::open(Path::new(&args[0]), grade, threads)?;
    for size in [1, 4] {
        let batch = &requests[..size];
        let mut tokens = Vec::new();
        for _ in 0..3 {
            let output = engine.embed_batch(dir, batch, 768)?;
            tokens = output.iter().map(|v| v.tokens).collect();
        }
        let mut samples = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let output = engine.embed_batch(dir, batch, 768)?;
            samples.push(start.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(output);
        }
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"grade":grade,"threads":threads,"cases":&names[..size],"tokens":tokens,
            "warmups":3,"ms":samples,"median_ms":sorted[2],"vectors_per_second":size as f64*5000./samples.iter().sum::<f64>()})
        );
    }
    Ok(())
}

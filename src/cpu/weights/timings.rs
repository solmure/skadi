use super::*;
use std::{env, hint::black_box, time::Instant};

// Cover one whole attention cycle (five sliding layers and one full layer)
// plus the initial and final projections. Never time model loading or checks.
#[test]
#[ignore = "requires pinned EG2 backbone weights and a release build"]
fn projection_timings() -> Result<()> {
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let grade = env::var("EG2_GRADE")?;
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let threads: usize = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!(threads > 0 && threads <= std::thread::available_parallelism()?.get());
    let w = Weights::open(Path::new(&root), &grade, "model")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let matrices: Vec<_> = w.matrices[..37].iter().chain(w.matrices.last()).collect();
    let width = matrices.iter().map(|p| p.width).max().unwrap();
    let x: Vec<_> = (0..512 * width)
        .map(|i| ((i * 37 + i / 41) % 257) as f32 / 117. - 1.)
        .collect();
    pool.install(|| {
        for rows in [16, 64, 95, 96, 97, 128, 256, 512] {
            for (i, &p) in matrices.iter().enumerate() {
                let input = &x[..rows * p.width];
                assert!(
                    w.short_linear(p, input) == w.dense_linear(p, input),
                    "{grade} output mismatch at {rows} rows, projection sample {i}"
                );
            }
            let time = |path: fn(&Weights, &Packed, &[f32]) -> Vec<f32>| {
                let start = Instant::now();
                for &p in &matrices {
                    black_box(path(&w, p, &x[..rows * p.width]));
                }
                start.elapsed().as_secs_f64() * 1000.
            };
            let mut panels = vec![];
            let mut dense = vec![];
            for i in 0..4 {
                if i % 2 == 0 {
                    panels.push(time(Weights::short_linear));
                    dense.push(time(Weights::dense_linear));
                } else {
                    dense.push(time(Weights::dense_linear));
                    panels.push(time(Weights::short_linear));
                }
            }
            println!(
                "{}",
                serde_json::json!({
                    "grade": grade, "threads": threads, "rows": rows,
                    "panels_ms": panels, "dense_ms": dense,
                })
            );
        }
    });
    Ok(())
}

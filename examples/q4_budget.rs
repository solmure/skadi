//! Recompute the small Ryzen Q4 study from the saved timings without model files.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Deserialize)]
struct Call {
    batch: usize,
    tokens: usize,
    threads: usize,
    block: usize,
    total_ns: u64,
    projection_ns: Vec<u64>,
    gaps_ns: Option<[u64; 6]>,
}

impl Call {
    // Indices follow the six gaps in src/cpu/weights/profile.rs. Halve
    // entire intervals once, leaving the measured projections untouched.
    fn scenario(&self, gates: bool, attention: bool) -> Result<Self> {
        let mut call = self.clone();
        let gaps = call.gaps_ns.as_mut().context("Missing interval timings")?;
        for (i, gap) in gaps.iter_mut().enumerate() {
            if (attention && i == 0) || (gates && matches!(i, 2 | 4)) {
                let saved = *gap / 2;
                call.total_ns -= saved;
                *gap -= saved;
            }
        }
        Ok(call)
    }

    fn projected_ms(&self, fraction: f64) -> f64 {
        let ns: u64 = self.projection_ns.iter().sum();
        ((self.total_ns - ns) as f64 + fraction * ns as f64) / 1e6
    }
}

#[test]
fn combine_disjoint_intervals_without_changing_the_control() {
    let call = Call {
        batch: 4,
        tokens: 32,
        threads: 4,
        block: 1,
        total_ns: 200,
        projection_ns: vec![60],
        gaps_ns: Some([20, 10, 30, 10, 50, 10]),
    };
    assert_eq!(call.scenario(true, false).unwrap().total_ns, 160);
    assert_eq!(call.scenario(false, true).unwrap().total_ns, 190);
    let combined = call.scenario(true, true).unwrap();
    assert_eq!(combined.total_ns, 150);
    assert_eq!(combined.gaps_ns, Some([10, 10, 15, 10, 25, 10]));
    assert_eq!(combined.projection_ns, call.projection_ns);
    assert_eq!(call.total_ns, 200);
}

fn scenarios(calls: &[&Call], target: f64) -> Result<()> {
    println!("  Estimates from the follow-up run, assuming 2x faster selected intervals");
    for (label, gates, attention) in [
        ("unchanged", false, false),
        ("gates", true, false),
        ("attention", false, true),
        ("both", true, true),
    ] {
        let replay = calls
            .iter()
            .map(|c| c.scenario(gates, attention))
            .collect::<Result<Vec<_>>>()?;
        let all: Vec<_> = replay.iter().collect();
        let factor = required(&all, target).context("Insufficient budget")?;
        let mut blocks = Vec::new();
        for block in 1..=4 {
            let part: Vec<_> = replay.iter().filter(|c| c.block == block).collect();
            blocks.push(time(&part, 1. / 3.));
        }
        println!(
            "    {label}: projections need {factor:.3}x, at 3x {:.3} ms, blocks {blocks:.3?} ms",
            time(&all, 1. / 3.)
        );
    }
    Ok(())
}

fn time(calls: &[&Call], fraction: f64) -> f64 {
    let mut times: Vec<_> = calls.iter().map(|c| c.projected_ms(fraction)).collect();
    let n = times.len();
    if calls[0].batch == 1 {
        times.sort_by(f64::total_cmp);
        (times[(n - 1) / 2] + times[n / 2]) / 2.
    } else {
        times.iter().sum::<f64>() / n as f64
    }
}

// Recompute the median after scaling each call. Its ordering can change.
fn required(calls: &[&Call], budget: f64) -> Option<f64> {
    if time(calls, 0.) >= budget {
        return None;
    }
    let (mut low, mut high) = (0., 1.);
    for _ in 0..50 {
        let mid = (low + high) / 2.;
        if time(calls, mid) <= budget {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(1. / low)
}

#[test]
fn recompute_median_after_scaling_each_call() {
    let sample = |total, projection| Call {
        batch: 1,
        tokens: 16,
        threads: 4,
        block: 1,
        total_ns: total,
        projection_ns: vec![projection],
        gaps_ns: None,
    };
    let a = sample(100_000_000, 100_000_000);
    let b = sample(80_000_000, 20_000_000);
    let c = sample(70_000_000, 5_000_000);
    let calls = [&a, &b, &c];
    assert_eq!(time(&calls, 1.), 80.);
    // At twice the projection speed the times are 50, 70 and 67.5 ms.
    assert_eq!(time(&calls, 0.5), 67.5);
    assert!((required(&calls, 67.5).unwrap() - 2.).abs() < 1e-10);
    assert!(required(&calls, 59.).is_none());
}

fn main() -> Result<()> {
    let reference = include_str!("../benchmarks/cpu-compare-v2.jsonl")
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    for (tokens, batch) in [(16, 1), (32, 4)] {
        let row = reference
            .iter()
            .find(|r| {
                r["grade"] == "q4"
                    && r["threads"] == 4
                    && r["tokens"] == tokens
                    && r["batch"] == batch
            })
            .context("Missing reference")?;
        let target = if batch == 1 {
            row["onnx"]["median_ms"]
                .as_f64()
                .context("Missing median")?
        } else {
            1000.
                / row["onnx"]["requests_per_second"]
                    .as_f64()
                    .context("Missing throughput")?
        } / 1.25;
        println!("{tokens} tokens x {batch}, budget {target:.3} ms");
        for (followup, data) in [
            (false, include_str!("../benchmarks/q4-profile-v1.jsonl")),
            (true, include_str!("../benchmarks/q4-gaps-v1.jsonl")),
        ] {
            let calls = data
                .lines()
                .map(serde_json::from_str)
                .collect::<Result<Vec<Call>, _>>()?;
            let (off, on): (Vec<_>, Vec<_>) = calls
                .iter()
                .filter(|c| c.tokens == tokens && c.batch == batch)
                .partition(|c| c.projection_ns.is_empty());
            for group in [&off, &on] {
                ensure!(group.len() == 20 && group.iter().all(|c| c.threads == 4));
                for block in 1..=4 {
                    ensure!(group.iter().filter(|c| c.block == block).count() == 5);
                }
            }
            ensure!(on.iter().all(|c| {
                c.projection_ns.len() == 146
                    && c.gaps_ns.is_some() == followup
                    && c.projection_ns
                        .iter()
                        .chain(c.gaps_ns.iter().flatten())
                        .sum::<u64>()
                        <= c.total_ns
            }));
            let delta = time(&on, 1.) / time(&off, 1.) - 1.;
            println!(
                "  off {:.3} ms, on {:.3} ms, change {:+.2}%",
                time(&off, 1.),
                time(&on, 1.),
                delta * 100.
            );
            ensure!(delta.abs() <= 0.05, "Investigate profiler overhead");
            if followup {
                let mut mean = [0.; 6];
                for c in &on {
                    for (m, ns) in mean.iter_mut().zip(c.gaps_ns.unwrap()) {
                        *m += ns as f64 / 1e6 / on.len() as f64;
                    }
                }
                println!("  mean gaps in layer order {mean:.3?} ms");
                scenarios(&on, target)?;
            } else {
                println!(
                    "  remaining {:.3} ms, required {:.3}x",
                    time(&on, 0.),
                    required(&on, target).context("Insufficient budget")?
                );
                for block in 1..=4 {
                    let part: Vec<_> = on.iter().copied().filter(|c| c.block == block).collect();
                    println!(
                        "  block {block} required {:.3}x",
                        required(&part, target).context("Insufficient block budget")?
                    );
                }
            }
        }
    }
    Ok(())
}

//! Replay the two-endpoint selector audit and the AVX2 cost screen.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Sample {
    method: String,
    round: usize,
    total_ns: u64,
    parts: Parts,
}

#[derive(Deserialize)]
struct Parts {
    projection_ns: u64,
    conversion_ns: u64,
    outside_ns: u64,
    gaps_ns: [[u64; 6]; 24],
}

fn load(data: &str, simd: bool) -> Result<(Value, Vec<Sample>)> {
    let mut lines = data.lines();
    let mut read = || -> Result<Value> {
        Ok(serde_json::from_str(
            lines.next().context("Missing setup or audit")?,
        )?)
    };
    let header = read()?;
    let run = if simd {
        "q4-endpoints-simd-v1"
    } else {
        "q4-endpoints-v1"
    };
    ensure!(
        header["run"] == run
            && header["threads"] == 4
            && header["tile_bytes"] == 160
            && (!simd || header["avx2"] == true)
    );
    for _ in 0..2 {
        let layout = read()?;
        ensure!(layout["matrices"] == 146 && layout["packed_bytes"] == 102_531_072);
    }
    let audit = read()?;
    ensure!(audit["tokens"] == 32 && audit["batch"] == 4);
    let samples = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<Sample>, _>>()?;
    ensure!(samples.len() == if simd { 24 } else { 9 });
    for (i, row) in samples.iter().enumerate() {
        let (round, method) = if simd {
            let round = i / 6 + 1;
            let current = (round % 2 == 1) == (i % 6 < 3);
            (round, if current { "current" } else { "endpoints" })
        } else {
            let round = i / 3 + 1;
            (
                round,
                ["scalar", "current", "endpoints"][(i % 3 + round) % 3],
            )
        };
        ensure!(
            row.method == method && row.round == round,
            "Unexpected trial order"
        );
        let p = &row.parts;
        let gaps = p
            .gaps_ns
            .iter()
            .flatten()
            .copied()
            .map(u128::from)
            .sum::<u128>();
        ensure!(p.conversion_ns > 0 && p.conversion_ns < p.projection_ns);
        ensure!(
            gaps + u128::from(p.projection_ns) + u128::from(p.outside_ns)
                == u128::from(row.total_ns)
        );
    }
    Ok((audit, samples))
}

fn check_work(audit: &Value) -> Result<()> {
    let mut total = 0_i128;
    for (name, width) in [("ff", 2048), ("ple", 512)] {
        let gate = &audit[name];
        let lanes = 128 * 24 * width;
        ensure!(gate["lanes"] == lanes);
        let work = &gate["candidate"];
        let number = |v: &Value| v.as_u64().map(i128::from).context("Missing count");
        let fallback = number(&gate["fallback"])?;
        let overlap = number(&work["overlap"])?;
        let selected = number(&work["endpoints"])? + number(&work["rounding"])?;
        let unique = selected + fallback - overlap;
        ensure!(overlap <= selected.min(fallback) && unique <= i128::from(lanes));
        ensure!(unique == number(&work["unique"])?);
        total += unique;
    }
    ensure!(audit["candidate_changed"] == serde_json::json!([0, 0, 0, 0]));
    ensure!(audit["lanes"] == 7_864_320 && audit["unique"].as_u64().map(i128::from) == Some(total));
    let passed = 100 * total <= 7 * 7_864_320;
    ensure!(
        audit["within_budget"] == passed && passed,
        "Scalar work above 7%"
    );
    println!(
        "{total} unique scalar lanes ({:.3}%)",
        total as f64 / 78_643.2
    );
    Ok(())
}

fn means(rows: &[Sample], method: &str, order: Option<usize>) -> i128 {
    let mut times = [0_i128; 5];
    let mut count = 0;
    for row in rows
        .iter()
        .filter(|r| r.method == method && order.is_none_or(|o| (r.round - 1) % 2 == o))
    {
        let p = &row.parts;
        for gaps in &p.gaps_ns {
            times[0] += i128::from(gaps[2]);
            times[1] += i128::from(gaps[4]);
        }
        times[2] += i128::from(p.conversion_ns);
        times[3] += i128::from(p.projection_ns - p.conversion_ns);
        times[4] += i128::from(row.total_ns);
        count += 1;
    }
    let [ff, ple, convert, other, total] = times.map(|t| t as f64 / (count as f64 * 1e6));
    println!(
        "{method:10} ff {ff:.3} ple {ple:.3} conversion {convert:.3} remaining projections {other:.3} batch {total:.3} ms"
    );
    times[0] + times[1]
}

fn replay(portable: &str, simd: &str) -> Result<[bool; 2]> {
    let (a, baseline) = load(portable, false)?;
    let (b, trials) = load(simd, true)?;
    ensure!(a == b, "Audit results differ");
    check_work(&a)?;
    for method in ["scalar", "current", "endpoints"] {
        means(&baseline, method, None);
    }
    Ok([0, 1].map(|order| {
        println!("AVX2, {} first", ["current", "endpoints"][order]);
        let base = means(&trials, "current", Some(order));
        let trial = means(&trials, "endpoints", Some(order));
        println!("Gate change {:+.3} ms", (trial - base) as f64 / 6e6);
        trial - base < 6 * 1_460_000
    }))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut read = |path: &str| std::fs::read_to_string(args.next().unwrap_or_else(|| path.into()));
    let decision = replay(
        &read("benchmarks/q4-endpoints-v1.jsonl")?,
        &read("benchmarks/q4-endpoints-simd-v1.jsonl")?,
    )?;
    println!(
        "{}",
        match decision {
            [true, true] => "Both orders stayed below the allowance.",
            [false, false] => "Stop. Both orders reached the limit.",
            _ => "Inconclusive. Only one order stayed below the allowance.",
        }
    );
    Ok(())
}

#[test]
fn verify_the_two_saved_trials_and_reject_bad_samples() -> Result<()> {
    let a = include_str!("../benchmarks/q4-endpoints-v1.jsonl");
    let b = include_str!("../benchmarks/q4-endpoints-simd-v1.jsonl");
    assert_eq!(replay(a, b)?, [false, false]);
    assert!(replay(a, &b.replacen("\"round\":1", "\"round\":2", 1)).is_err());
    assert!(replay(a, &b.replacen("\"unique\":", "\"unique\":9", 1)).is_err());
    assert!(replay(a, &b.lines().take(27).collect::<Vec<_>>().join("\n")).is_err());
    let (mut audit, _) = load(a, false)?;
    audit["candidate_changed"] = serde_json::json!([0, 1, 0, 0]);
    assert!(check_work(&audit).is_err());
    Ok(())
}

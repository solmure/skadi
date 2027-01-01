//! Replay the small Q4 min-max accuracy and batch decisions without a model.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;

const DIMS: [usize; 4] = [768, 512, 256, 128];
const METHODS: [&str; 3] = ["control", "paired", "minmax"];

fn rows<T: DeserializeOwned>(data: &str, run: &str, count: usize) -> Result<Vec<T>> {
    let mut lines = data.lines();
    let header: Value = serde_json::from_str(lines.next().context("Missing header")?)?;
    ensure!(
        header["run"] == run
            && header["threads"] == 4
            && header["dimensions"] == serde_json::json!(DIMS)
            && header["tile_bytes"] == 160
            && header["pack_order"] == serde_json::json!(["control", "paired"]),
        "Unexpected study, workload or tile layout"
    );
    for _ in 0..2 {
        let pack: Value = serde_json::from_str(lines.next().context("Missing layout")?)?;
        ensure!(pack["matrices"] == 146 && pack["packed_bytes"] == 102_531_072);
    }
    let rows = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<T>, _>>()?;
    ensure!(rows.len() == count, "Expected {count} measurements");
    Ok(rows)
}

#[derive(Deserialize)]
struct Accuracy {
    tokens: usize,
    input: usize,
    control: [f64; 4],
    minmax: [f64; 4],
}

fn accuracy(data: &str) -> Result<bool> {
    let records = rows::<Accuracy>(data, "q4-minmax-accuracy-v1", 8)?;
    let mut passed = true;
    for (batch, tokens) in records.as_chunks::<4>().0.iter().zip([16, 32]) {
        for (d, dim) in DIMS.iter().enumerate() {
            let (mut base, mut trial) = (0., 0.);
            let mut worse = vec![];
            for (i, row) in batch.iter().enumerate() {
                ensure!(row.tokens == tokens && row.input == i + 1);
                let (a, b) = (row.control[d], row.minmax[d]);
                ensure!(a > 0. && a <= 2. && (0.0..=2.0).contains(&b));
                base += a;
                trial += b;
                if b > a {
                    worse.push(row.input);
                }
            }
            let reduction = 100. * (1. - trial / base);
            println!(
                "{tokens} tokens, {dim} dimensions   {reduction:+.2}% less error   worse {worse:?}"
            );
            if matches!(dim, 768 | 256) {
                passed &= trial <= 0.75 * base;
            }
        }
    }
    Ok(passed)
}

#[derive(Deserialize)]
struct Timing {
    block: usize,
    batch: usize,
    tokens: usize,
    sample: usize,
    method: String,
    conversion_ns: u64,
    projection_ns: u64,
    total_ns: u64,
}

fn profile(data: &str) -> Result<[bool; 2]> {
    let records = rows::<Timing>(data, "q4-minmax-profile-v1", 36)?;
    let mut totals = [[[0_i128; 4]; 3]; 2];
    for (i, row) in records.iter().enumerate() {
        let order = i / 9 % 2;
        let position = i / 3 % 3;
        let method = if order == 0 { position } else { 2 - position };
        ensure!(
            row.block == i / 9 + 1
                && row.sample == i % 3 + 1
                && row.batch == 4
                && row.tokens == 32
                && row.method == METHODS[method],
            "Invalid order or workload at sample {}",
            i + 1
        );
        ensure!(
            0 < row.conversion_ns
                && row.conversion_ns < row.projection_ns
                && row.projection_ns <= row.total_ns
        );
        let ns = [
            row.conversion_ns,
            row.projection_ns - row.conversion_ns,
            row.projection_ns,
            row.total_ns,
        ];
        for (sum, t) in totals[order][method].iter_mut().zip(ns) {
            *sum += i128::from(t);
        }
    }
    for (first, sums) in ["control", "minmax"].iter().zip(totals) {
        println!("{first} first, means in ms");
        for (name, sum) in METHODS.iter().zip(sums) {
            let [convert, rest, projections, total] = sum.map(|ns| ns as f64 / 6e6);
            println!(
                "  {name:8} conversion {convert:.3}   remaining {rest:.3}   projections {projections:.3}   batch {total:.3}"
            );
        }
        println!(
            "  Whole batch change {:+.3} ms",
            (sums[2][3] - sums[0][3]) as f64 / 6e6
        );
    }
    Ok(totals.map(|s| s[2][3] - s[0][3] < 6 * 1_460_000))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut load = |kind| {
        std::fs::read_to_string(
            args.next()
                .unwrap_or_else(|| format!("benchmarks/q4-minmax-{kind}-v1.jsonl")),
        )
    };
    let quality = accuracy(&load("accuracy")?)?;
    let budget = profile(&load("profile")?)?;
    println!(
        "{}",
        match (quality, budget) {
            (false, _) => "Stop. Accuracy missed the target.",
            (true, [false, false]) => "Stop. Both orders reached the time limit.",
            (true, [true, true]) => "Passed the development checks.",
            _ => "Inconclusive. Only one order stayed within budget.",
        }
    );
    Ok(())
}

#[test]
fn replay_and_reject_invalid_rows() -> Result<()> {
    let a = include_str!("../benchmarks/q4-minmax-accuracy-v1.jsonl");
    let p = include_str!("../benchmarks/q4-minmax-profile-v1.jsonl");
    assert!(accuracy(a)?);
    assert_eq!(profile(p)?, [false, false]);
    assert!(accuracy(&a.replacen("\"input\":1", "\"input\":2", 1)).is_err());
    assert!(profile(&p.replacen("\"block\":1", "\"block\":2", 1)).is_err());
    assert!(profile(&p.replacen("102531072", "102531073", 1)).is_err());
    assert!(profile(&p.lines().take(38).collect::<Vec<_>>().join("\n")).is_err());
    Ok(())
}

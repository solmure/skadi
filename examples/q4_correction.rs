//! Replay the four-block correction test without a model.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Sample {
    block: usize,
    method: String,
    sample: usize,
    total_ns: u64,
    projection_ns: u64,
    conversion_ns: u64,
}

const METHODS: [&str; 2] = ["control", "paired"];
const LIMIT_NS: i128 = 1_460_000;

fn replay(data: &str) -> Result<[bool; 2]> {
    let mut lines = data.lines();
    let mut read = || -> Result<Value> {
        Ok(serde_json::from_str(
            lines.next().context("Missing setup record")?,
        )?)
    };
    let header = read()?;
    ensure!(
        header["run"] == "q4-correction-v1"
            && header["batch"] == 4
            && header["tokens"] == 32
            && header["threads"] == 4
            && header["warmups"] == 3
            && header["tile_bytes"] == 160
            && header["pack_order"] == serde_json::json!(METHODS),
        "Unexpected workload or tile layout"
    );
    let setup = [read()?, read()?];
    for (name, record) in METHODS.iter().zip(&setup) {
        ensure!(record["matrices"] == 146 && record["packed_bytes"] == 102_531_072);
        let ns = record["pack_ns"].as_u64().context("Missing pack time")?;
        println!("{name} pack {:.3} ms", ns as f64 / 1e6);
    }
    let rows = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<Sample>, _>>()?;
    ensure!(rows.len() == 24, "Expected four blocks of six batches");
    // Sum candidate minus control in nanoseconds, separately by run order.
    let mut sums = [[0_i128; 4]; 2];
    for (i, row) in rows.iter().enumerate() {
        let order = i / 6 % 2;
        let method = if i % 6 < 3 { order } else { 1 - order };
        ensure!(
            row.block == 1 + i / 6 && row.sample == 1 + i % 3 && row.method == METHODS[method],
            "Unexpected order at batch {}",
            i + 1
        );
        ensure!(
            0 < row.conversion_ns
                && row.conversion_ns < row.projection_ns
                && row.projection_ns <= row.total_ns
        );
        let costs = [
            row.conversion_ns,
            row.projection_ns - row.conversion_ns,
            row.projection_ns,
            row.total_ns,
        ];
        for (sum, ns) in sums[order].iter_mut().zip(costs) {
            *sum += if method == 0 {
                -i128::from(ns)
            } else {
                i128::from(ns)
            };
        }
    }
    for (first, sum) in METHODS.iter().zip(sums) {
        let [conversion, remaining, projections, total] = sum.map(|t| t as f64 / 6e6);
        println!(
            "{first} first, mean change in ms   conversion {conversion:+.3}   remaining {remaining:+.3}   projections {projections:+.3}   batch {total:+.3}"
        );
    }
    Ok(sums.map(|s| s[1] < 6 * LIMIT_NS))
}

fn main() -> Result<()> {
    let mut paths: Vec<_> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        paths = vec![
            "benchmarks/q4-correction-v1.jsonl".into(),
            "benchmarks/q4-correction-repeat-v1.jsonl".into(),
        ];
    }
    for path in paths {
        println!("{path}");
        let decision = match replay(&std::fs::read_to_string(path)?)? {
            [true, true] => "Within budget in both orders",
            [false, false] => "Stop, both orders reached the limit",
            _ => "Inconclusive, only one order stayed within budget",
        };
        println!("{decision}");
    }
    Ok(())
}

#[test]
fn saved_orders_and_invalid_records() -> Result<()> {
    for data in [
        include_str!("../benchmarks/q4-correction-v1.jsonl"),
        include_str!("../benchmarks/q4-correction-repeat-v1.jsonl"),
    ] {
        assert_eq!(replay(data)?, [true, true]);
        assert!(replay(&data.replacen("\"block\":1", "\"block\":2", 1)).is_err());
        assert!(replay(&data.replacen("102531072", "102531073", 1)).is_err());
        assert!(replay(&data.lines().take(26).collect::<Vec<_>>().join("\n")).is_err());
    }
    Ok(())
}

#[test]
fn reaching_the_limit_in_one_order_is_inconclusive() -> Result<()> {
    let data = include_str!("../benchmarks/q4-correction-v1.jsonl");
    let mut lines = data
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    for row in &mut lines[3..] {
        row["conversion_ns"] = 1.into();
        let extra = row["method"] == "paired" && row["block"].as_u64().unwrap() % 2 == 1;
        row["projection_ns"] = if extra { 1_460_002 } else { 2 }.into();
    }
    let trial = lines
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(replay(&trial)?, [false, true]);
    Ok(())
}

//! Replay the Q4 fusion decision and the separate attribution check.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Sample {
    block: usize,
    method: String,
    sample: usize,
    total_ns: u64,
    down_projection_ns: Option<[u64; 24]>,
    down_input_ns: [u64; 24],
    parts: Parts,
}
#[derive(Deserialize)]
struct Parts {
    conversion_ns: u64,
    projection_ns: u64,
    gaps_ns: [[u64; 6]; 24],
    outside_ns: u64,
}

fn read_rows<'a>(data: &'a str, id: &str) -> Result<Vec<&'a str>> {
    let mut lines = data.lines();
    let mut read = || -> Result<Value> {
        Ok(serde_json::from_str(
            lines.next().context("Missing setup or audit")?,
        )?)
    };
    let h = read()?;
    ensure!(
        h["run"] == id
            && h["threads"] == 4
            && h["tile_bytes"] == 160
            && (id == "q4-fused-portable-v1" || h["avx2"] == true)
    );
    ensure!(
        h["pack_order"] == json!(["control", "paired"])
            && h["open_ns"].as_u64().unwrap_or_default() > 0
    );
    for _ in 0..2 {
        let p = read()?;
        ensure!(
            p["matrices"] == 146
                && p["packed_bytes"] == 102_531_072
                && p["pack_ns"].as_u64().unwrap_or_default() > 0
        );
    }
    ensure!(
        read()?
            == json!({"batch":4,"tokens":32,"output_bits_checked":3072,"blocks_checked":196608,"exact":true}),
        "Invalid packing audit"
    );
    Ok(lines.collect())
}

fn logged(lines: Vec<&str>) -> Result<Vec<Sample>> {
    let samples = lines
        .into_iter()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Sample>, _>>()?;
    ensure!(samples.len() == 24);
    for (i, row) in samples.iter().enumerate() {
        let block = i / 6 + 1;
        let separate = (block % 2 == 1) == (i % 6 < 3);
        ensure!(
            row.block == block
                && row.sample == i % 3 + 1
                && row.method == if separate { "separate" } else { "fused" },
            "Unexpected trial order"
        );
        let p = &row.parts;
        let gaps = p
            .gaps_ns
            .iter()
            .flatten()
            .map(|&n| u128::from(n))
            .sum::<u128>();
        let down = row
            .down_input_ns
            .iter()
            .map(|&n| u128::from(n))
            .sum::<u128>();
        ensure!(
            row.down_input_ns.iter().all(|&x| x > 0)
                && down < u128::from(p.conversion_ns)
                && p.conversion_ns < p.projection_ns
        );
        ensure!(
            gaps + u128::from(p.projection_ns) + u128::from(p.outside_ns)
                == u128::from(row.total_ns)
        );
    }
    Ok(samples)
}

fn totals(rows: &[Sample], parity: usize, method: &str) -> (i128, i128) {
    let (mut gate, mut down, mut batch) = (0_i128, 0_i128, 0_i128);
    for s in rows
        .iter()
        .filter(|s| s.block % 2 == parity && s.method == method)
    {
        gate += s
            .parts
            .gaps_ns
            .iter()
            .map(|g| i128::from(g[2]))
            .sum::<i128>();
        down += s
            .down_input_ns
            .iter()
            .copied()
            .map(i128::from)
            .sum::<i128>();
        batch += i128::from(s.total_ns);
    }
    let [ff, pack, both, whole] = [gate, down, gate + down, batch].map(|v| v as f64 / 6e6);
    println!("{method:8} gate {ff:.3} down input {pack:.3} combined {both:.3} batch {whole:.3} ms");
    (gate + down, batch)
}

fn replay(portable: &str, avx2: &str) -> Result<[bool; 2]> {
    ensure!(read_rows(portable, "q4-fused-portable-v1")?.is_empty());
    let rows = logged(read_rows(avx2, "q4-fused-avx2-v1")?)?;
    Ok([1, 0].map(|parity| {
        println!("{} first", if parity == 1 { "separate" } else { "fused" });
        let (a, base) = totals(&rows, parity, "separate");
        let (b, trial) = totals(&rows, parity, "fused");
        println!(
            "Combined saving {:.3} ms, batch change {:+.3} ms",
            (a - b) as f64 / 6e6,
            (trial - base) as f64 / 6e6
        );
        a - b >= 6 * 500_000 && trial <= base
    }))
}

fn diagnostic(data: &str) -> Result<(bool, bool)> {
    let lines = read_rows(data, "q4-fused-diagnostic-v1")?;
    ensure!(lines.len() == 48);
    let mut plain = Vec::new();
    let mut timed = Vec::new();
    for (i, line) in lines.into_iter().enumerate() {
        if (i >= 24) == (i % 6 < 3) {
            timed.push(line);
        } else {
            plain.push(serde_json::from_str::<Value>(line)?);
        }
    }
    // For each order and method, sum six batches in integer nanoseconds.
    let mut sums = [[[0_i128; 4]; 2]; 2];
    for (row, other) in logged(timed)?.iter().zip(plain) {
        ensure!(
            other["method"] == row.method
                && other["block"] == row.block
                && other["sample"] == row.sample
                && other["parts"].is_null()
        );
        let plain_ns = other["total_ns"].as_u64().context("Missing batch time")?;
        ensure!(plain_ns > 0);
        let mut down = 0_i128;
        for (total, setup) in row
            .down_projection_ns
            .context("Missing down projection")?
            .into_iter()
            .zip(row.down_input_ns)
        {
            down += i128::from(
                total
                    .checked_sub(setup)
                    .context("Setup exceeds projection")?,
            );
        }
        let rest = i128::from(row.parts.projection_ns - row.parts.conversion_ns) - down;
        ensure!(rest > 0);
        let target = &mut sums[(row.block - 1) % 2][usize::from(row.method == "fused")];
        for (sum, v) in
            target
                .iter_mut()
                .zip([i128::from(plain_ns), i128::from(row.total_ns), down, rest])
        {
            *sum += v;
        }
    }
    let mut stable = true;
    let mut localized = true;
    for (order, [base, trial]) in sums.iter().enumerate() {
        println!("Diagnostic, {} first", ["separate", "fused"][order]);
        for (name, values) in [("separate", base), ("fused", trial)] {
            let [off, on, down, rest] = values.map(|n| n as f64 / 6e6);
            println!(
                "{name:8} unlogged {off:.3} logged {on:.3} down {down:.3} other projections {rest:.3} ms"
            );
        }
        stable &= trial[0] > base[0];
        localized &= trial[2] - base[2] >= 6 * 590_000;
    }
    for i in 0..2 {
        let off = sums[0][i][0] + sums[1][i][0];
        let on = sums[0][i][1] + sums[1][i][1];
        stable &= (on - off).abs() * 100 < 5 * off;
        println!(
            "{} logging change {:+.3}%",
            ["separate", "fused"][i],
            100. * (on - off) as f64 / off as f64
        );
    }
    Ok((stable, localized))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut read = |path: &str| std::fs::read_to_string(args.next().unwrap_or_else(|| path.into()));
    let result = replay(
        &read("benchmarks/q4-fused-portable-v1.jsonl")?,
        &read("benchmarks/q4-fused-avx2-v1.jsonl")?,
    )?;
    println!(
        "{}",
        match result {
            [true, true] => "Both orders passed the timing screen.",
            [false, false] => "Stop. Both orders missed the target.",
            _ => "Inconclusive. Only one order passed.",
        }
    );
    let (stable, localized) = diagnostic(&read("benchmarks/q4-fused-diagnostic-v1.jsonl")?)?;
    if !stable {
        println!("The logging and slowdown checks leave attribution open.");
    }
    println!(
        "{}",
        if localized {
            "Down projection time rose by at least 0.59 ms in both orders."
        } else {
            "The down projections fell short of the predicted increase in at least one order."
        }
    );
    Ok(())
}

#[test]
fn reject_bad_audits_trial_order_or_missing_samples() -> Result<()> {
    let a = include_str!("../benchmarks/q4-fused-portable-v1.jsonl");
    let b = include_str!("../benchmarks/q4-fused-avx2-v1.jsonl");
    assert_eq!(replay(a, b)?, [false, false]);
    let c = include_str!("../benchmarks/q4-fused-diagnostic-v1.jsonl");
    assert_eq!(diagnostic(c)?, (false, false));
    assert!(
        diagnostic(&c.replacen("\"down_projection_ns\":[", "\"down_projection_ns\":[0,", 1))
            .is_err()
    );
    assert!(diagnostic(&c.replacen("\"sample\":1", "\"sample\":2", 1)).is_err());
    assert!(replay(&a.replace("196608", "196607"), b).is_err());
    assert!(replay(a, &b.replacen("\"block\":1", "\"block\":2", 1)).is_err());
    assert!(
        replay(
            a,
            &b.replacen("\"down_input_ns\":[", "\"down_input_ns\":[0,", 1)
        )
        .is_err()
    );
    assert!(replay(a, &b.lines().take(27).collect::<Vec<_>>().join("\n")).is_err());
    Ok(())
}

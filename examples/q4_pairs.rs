//! Replay the short Q4 timing trial without a model or ONNX Runtime.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Pair {
    batch: usize,
    tokens: usize,
    block: usize,
    onnx_first: bool,
    onnx_ns: [u64; 5],
    strided_ns: [u64; 5],
}

fn validate(pairs: &[Pair], batch: usize, tokens: usize) -> Result<()> {
    ensure!(pairs.len() == 20, "Expected 20 complete pairs per case");
    for (i, p) in pairs.iter().enumerate() {
        ensure!(
            (p.batch, p.tokens) == (batch, tokens),
            "Unexpected workload"
        );
        ensure!(
            p.block == i + 1 && p.onnx_first == (i % 2 == 0),
            "Unexpected block order"
        );
        ensure!(
            !p.onnx_ns.contains(&0) && !p.strided_ns.contains(&0),
            "Zero duration"
        );
    }
    Ok(())
}

struct Stats {
    median: f64,
    mean: f64,
    p95: f64,
}

impl Stats {
    fn new(mut ns: Vec<u64>) -> Self {
        ns.sort_unstable();
        let n = ns.len();
        Self {
            median: (ns[(n - 1) / 2] as f64 + ns[n / 2] as f64) / 2e6,
            mean: ns.iter().map(|&t| t as f64).sum::<f64>() / (n as f64 * 1e6),
            p95: ns[(95 * n).div_ceil(100) - 1] as f64 / 1e6,
        }
    }

    fn report(&self, batch: usize) -> Value {
        json!({"median_ms":self.median,"mean_ms":self.mean,"p95_ms":self.p95,
            "requests_s":1000./self.mean,"vectors_s":1000.*batch as f64/self.mean})
    }
}

fn statistics(pairs: &[&Pair]) -> (Stats, Stats, f64, f64) {
    let a = Stats::new(pairs.iter().flat_map(|p| p.onnx_ns).collect());
    let b = Stats::new(pairs.iter().flat_map(|p| p.strided_ns).collect());
    // Throughput ratio cancels the equal vector counts in each paired sample.
    let speed = if pairs[0].batch == 1 {
        a.median / b.median
    } else {
        a.mean / b.mean
    };
    let tail = b.p95 / a.p95;
    (a, b, speed, tail)
}

// SplitMix64 as in q4_retrieval. Reject the incomplete bucket for 20 pairs.
fn index(state: &mut u64, n: u64) -> usize {
    loop {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let x = z ^ (z >> 31);
        if x >= n.wrapping_neg() % n {
            return (x % n) as usize;
        }
    }
}

fn bounds(pairs: &[Pair], mut seed: u64, draws: usize) -> ([f64; 2], [f64; 2]) {
    let mut speed = Vec::with_capacity(draws);
    let mut tail = Vec::with_capacity(draws);
    let mut sample = Vec::with_capacity(pairs.len());
    for _ in 0..draws {
        sample.clear();
        for _ in pairs {
            sample.push(&pairs[index(&mut seed, pairs.len() as u64)]);
        }
        let (_, _, s, t) = statistics(&sample);
        speed.push(s);
        tail.push(t);
    }
    let interval = |mut x: Vec<f64>| {
        x.sort_unstable_by(f64::total_cmp);
        [
            x[(5 * draws).div_ceil(100) - 1],
            x[(95 * draws).div_ceil(100) - 1],
        ]
    };
    (interval(speed), interval(tail))
}

fn main() -> Result<()> {
    let file = std::env::args_os()
        .nth(1)
        .context("Pass a q4-paired-v1 JSONL file")?;
    let suite: Value = serde_json::from_str(include_str!("../benchmarks/suite.json"))?;
    let policy = &suite["policy"];
    let seed = policy["seed"].as_u64().context("Missing seed")?;
    let draws = policy["bootstrap_draws"]
        .as_u64()
        .context("Missing draw count")? as usize;
    ensure!(
        suite["version"] == 1
            && policy["paired_blocks"] == 20
            && policy["requests_per_block"] == 5
            && policy["warmups"] == 3
            && draws > 0
    );
    let rows = std::fs::read_to_string(file)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        rows.len() == 44
            && rows[0]["matrices"] == 146
            && rows[1]["run"] == "q4-paired-v1"
            && rows[1]["dimensions"] == 768,
        "Incomplete or unknown timing trial"
    );
    for (case, (batch, tokens)) in rows[2..].as_chunks::<21>().0.iter().zip([(1, 16), (4, 32)]) {
        let header = &case[0];
        ensure!(
            header["batch"] == batch
                && header["tokens"] == tokens
                && header["simd_bits_equal"] == true
        );
        for key in ["onnx_warmup_ns", "strided_warmup_ns"] {
            ensure!(header[key].as_array().is_some_and(|a| a.len() == 3));
        }
        let pairs = case[1..]
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<Vec<Pair>, _>>()?;
        validate(&pairs, batch, tokens)?;
        for order in [Some(true), Some(false), None] {
            let subset: Vec<_> = pairs
                .iter()
                .filter(|p| order.is_none_or(|first| p.onnx_first == first))
                .collect();
            let (a, b, speed, tail) = statistics(&subset);
            println!(
                "{}",
                json!({"batch":batch,"tokens":tokens,"onnx_first":order,"pairs":subset.len(),
                "onnx":a.report(batch),"strided":b.report(batch),"speedup":speed,"p95_ratio":tail})
            );
        }
        let (speed, tail) = bounds(&pairs, seed, draws);
        let passes = speed[0]
            >= policy["min_speedup"]
                .as_f64()
                .context("Missing speed threshold")?
            && tail[1]
                <= policy["max_p95_ratio"]
                    .as_f64()
                    .context("Missing tail threshold")?;
        println!(
            "{}",
            json!({"batch":batch,"draws":draws,"seed":seed,
            "speedup_p05_p95":speed,"p95_ratio_p05_p95":tail,"timing_pass":passes})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs() -> Vec<Pair> {
        (1..=20)
            .map(|block| Pair {
                batch: 4,
                tokens: 32,
                block,
                onnx_first: block % 2 == 1,
                onnx_ns: [2 * block as u64; 5],
                strided_ns: [block as u64; 5],
            })
            .collect()
    }

    #[test]
    fn reject_missing_reordered_and_zero_samples() {
        let mut rows = pairs();
        validate(&rows, 4, 32).unwrap();
        assert!(validate(&rows[1..], 4, 32).is_err());
        rows[1].onnx_first = true;
        assert!(validate(&rows, 4, 32).is_err());
        rows[1].onnx_first = false;
        rows[1].onnx_ns[0] = 0;
        assert!(validate(&rows, 4, 32).is_err());
    }

    #[test]
    fn resample_the_same_blocks_for_both_engines() {
        assert_eq!(bounds(&pairs(), 20261228, 100), ([2., 2.], [0.5, 0.5]));
    }

    #[test]
    fn reproduce_archived_batch_bounds() -> Result<()> {
        let pairs = include_str!("../benchmarks/q4-paired-v1.jsonl")
            .lines()
            .skip(24)
            .map(serde_json::from_str)
            .collect::<Result<Vec<Pair>, _>>()?;
        validate(&pairs, 4, 32)?;
        let (speed, tail) = bounds(&pairs, 20261228, 10_000);
        assert!((speed[0] - 1.2522423939451497).abs() < 1e-12);
        assert!((tail[1] - 0.9350029293650597).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn nearest_rank_and_throughput_use_all_calls() {
        let s = Stats::new((1..=100).rev().map(|i| i * 1_000_000).collect());
        assert_eq!((s.median, s.p95), (50.5, 95.));
        let mut p = pairs().remove(0);
        p.onnx_ns = [1, 1, 1, 1, 6];
        assert_eq!(statistics(&[&p]).2, 2.);
        p.batch = 1;
        assert_eq!(statistics(&[&p]).2, 1.);
    }
}

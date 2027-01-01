//! Replay the 32-query English or code pilot. A second path compares matching index
//! modes between two runs with the same ONNX ranks and the same corpus.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Deserialize)]
struct Header {
    task: String,
    grade: String,
    queries: usize,
    corpus_ids: Vec<String>,
    dimensions: Vec<usize>,
    archived_scores_verified: bool,
    token_ids_match: bool,
}

#[derive(Deserialize)]
struct Row {
    query: usize,
    id: String,
    dimensions: usize,
    onnx: Observation,
    fresh: Observation,
    existing: Observation,
}

#[derive(Deserialize)]
struct Observation {
    top10: [usize; 10],
    relevant: [Hit; 1], // Each query in these pilots has one labeled target.
    recall_at_10: f64,
    ndcg_at_10: f64,
}

#[derive(Deserialize)]
struct Hit {
    target: usize,
    rank: usize,
}

impl Observation {
    fn validate(&self, targets: usize) -> Result<()> {
        let hit = &self.relevant[0];
        let valid = 1..=targets;
        ensure!(valid.contains(&hit.rank) && valid.contains(&hit.target));
        ensure!(self.top10.iter().all(|i| valid.contains(i)));
        ensure!(self.top10.iter().collect::<HashSet<_>>().len() == 10);
        let position = self.top10.iter().position(|&i| i == hit.target);
        ensure!(position == (hit.rank <= 10).then_some(hit.rank - 1));
        let recall = if hit.rank <= 10 { 1. } else { 0. };
        let ndcg = recall / ((hit.rank + 1) as f64).log2();
        ensure!(
            self.recall_at_10 == recall && (self.ndcg_at_10 - ndcg).abs() < 1e-12,
            "Scores disagree with rank"
        );
        Ok(())
    }
}

// SplitMix64. The high five bits select a uniform index in 0..32.
// Restart from the manifest seed to reuse the same query draws for every pair.
fn bounds(deltas: &[f64; 32], mut state: u64, draws: usize) -> (f64, f64) {
    let mut means = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut sum = 0.;
        for _ in 0..32 {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            sum += deltas[((z ^ (z >> 31)) >> 59) as usize];
        }
        means.push(sum / 32.);
    }
    means.sort_unstable_by(f64::total_cmp);
    (
        means[(5 * draws).div_ceil(100) - 1],
        means[(95 * draws).div_ceil(100) - 1],
    )
}

fn parse(data: &str) -> Result<(Header, Vec<Row>)> {
    let mut lines = data.lines();
    let header: Header = serde_json::from_str(lines.next().context("Empty pilot")?)?;
    ensure!(
        matches!(header.task.as_str(), "text-en" | "code")
            && header.grade == "q4"
            && header.queries == 32
    );
    ensure!(header.dimensions == [768, 512, 256, 128] && header.corpus_ids.len() == 160);
    ensure!(header.corpus_ids.iter().collect::<HashSet<_>>().len() == 160);
    ensure!(header.archived_scores_verified && header.token_ids_match);
    let rows = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<Row>, _>>()?;
    ensure!(
        rows.len() == 32 * 4
            && rows[..32]
                .iter()
                .map(|r| &r.id)
                .collect::<HashSet<_>>()
                .len()
                == 32
    );
    for (dim, group) in header.dimensions.iter().zip(rows.as_chunks::<32>().0) {
        for (i, row) in group.iter().enumerate() {
            ensure!(row.dimensions == *dim && row.query == i + 1 && row.id == rows[i].id);
            for obs in [&row.onnx, &row.fresh, &row.existing] {
                obs.validate(160)?;
                ensure!(obs.relevant[0].target == rows[i].onnx.relevant[0].target);
            }
        }
    }
    Ok((header, rows))
}

impl Row {
    fn observation(&self, mode: &str) -> &Observation {
        match mode {
            "fresh" => &self.fresh,
            "existing" => &self.existing,
            "onnx" => &self.onnx,
            _ => unreachable!(),
        }
    }
}

fn summarize(data: &str, control: Option<&str>) -> Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../benchmarks/suite.json"))?;
    let policy = &manifest["policy"];
    let seed = policy["seed"].as_u64().context("Missing seed")?;
    let draws = policy["bootstrap_draws"]
        .as_u64()
        .context("Missing draws")? as usize;
    ensure!(draws > 0 && policy["confidence"] == 0.95);
    let (header, rows) = parse(data)?;
    let baseline = control.map(parse).transpose()?;
    if let Some((other, previous)) = &baseline {
        ensure!(
            header.task == other.task,
            "Cannot compare different retrieval tasks"
        );
        ensure!(
            header.corpus_ids == other.corpus_ids,
            "Target order changed"
        );
        for (a, b) in rows.iter().zip(previous) {
            ensure!(
                a.id == b.id
                    && a.onnx.top10 == b.onnx.top10
                    && a.onnx.relevant[0].rank == b.onnx.relevant[0].rank
                    && a.onnx.relevant[0].target == b.onnx.relevant[0].target,
                "Control changed at query {}",
                a.query
            );
        }
        println!("Deltas and rank changes compare matching index modes against the second file.");
    }
    for (j, (dim, group)) in header
        .dimensions
        .iter()
        .zip(rows.as_chunks::<32>().0)
        .enumerate()
    {
        for mode in ["onnx", "fresh", "existing"] {
            let mut top1 = 0;
            let mut membership = 0;
            let mut ordered = 0;
            let mut recall = [0.; 32];
            let mut ndcg = [0.; 32];
            let (mut r, mut n) = (0., 0.);
            for (i, row) in group.iter().enumerate() {
                let a = baseline
                    .as_ref()
                    .map_or(&row.onnx, |(_, prev)| prev[32 * j + i].observation(mode));
                let b = row.observation(mode);
                r += b.recall_at_10;
                n += b.ndcg_at_10;
                recall[i] = b.recall_at_10 - a.recall_at_10;
                ndcg[i] = b.ndcg_at_10 - a.ndcg_at_10;
                top1 += usize::from(a.top10[0] != b.top10[0]);
                ordered += usize::from(a.top10 != b.top10);
                membership += usize::from(b.top10.iter().any(|id| !a.top10.contains(id)));
                if a.relevant[0].rank != b.relevant[0].rank {
                    println!(
                        "{dim} {mode} query {} moved from {} to {}",
                        row.query, a.relevant[0].rank, b.relevant[0].rank
                    );
                }
            }
            println!(
                "{dim} {mode} recall {:.6} nDCG {:.6} changed first {top1} ordered {ordered} membership {membership}",
                r / 32.,
                n / 32.
            );
            if mode != "onnx" {
                for (metric, changes) in [("recall", recall), ("nDCG", ndcg)] {
                    let (lo, hi) = bounds(&changes, seed, draws);
                    println!(
                        "  {metric} delta {:+.6} paired p05 {lo:+.6} p95 {hi:+.6}",
                        changes.iter().sum::<f64>() / 32.
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let file = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "benchmarks/q4-columns-english-v1.jsonl".into());
    let control = std::env::args_os()
        .nth(2)
        .map(std::fs::read_to_string)
        .transpose()?;
    summarize(&std::fs::read_to_string(file)?, control.as_deref())
}

#[test]
fn comparisons_reject_different_tasks_even_with_matching_ids() {
    let english = include_str!("../benchmarks/q4-columns-english-v1.jsonl");
    let relabeled = english.replacen("\"text-en\"", "\"code\"", 1);
    let error = summarize(english, Some(&relabeled)).unwrap_err();
    assert!(error.to_string().contains("different retrieval tasks"));
}

#[test]
fn paired_bounds_preserve_a_constant_change() {
    assert_eq!(bounds(&[-0.25; 32], 20261228, 100), (-0.25, -0.25));
    let mut lone_miss = [0.; 32];
    lone_miss[0] = -1.;
    assert_eq!(bounds(&lone_miss, 20261228, 10000), (-3. / 32., 0.));
}

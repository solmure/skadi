//! Replay the eight development inputs without loading the model.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
struct Header {
    run: String,
    threads: usize,
    groups: [String; 8],
    dimensions: [usize; 4],
}

#[derive(Deserialize)]
struct Row {
    tokens: usize,
    input: usize,
    #[serde(alias = "unrounded")]
    scheme: String,
    cosine_distance: [f64; 4],
    conversion_ns: [u64; 8],
    panel_ns: [u64; 8],
    total_ns: u64,
}

fn parse(data: &str) -> Result<(Header, Vec<Row>)> {
    let mut lines = data.lines();
    let header: Header = serde_json::from_str(lines.next().context("Missing header")?)?;
    ensure!(
        header.threads == 4
            && header.dimensions == [768, 512, 256, 128]
            && header.groups
                == [
                    "ple_input",
                    "qkv",
                    "attention_output",
                    "gate_up",
                    "down",
                    "ple_gate",
                    "ple_output",
                    "final"
                ]
    );
    let rows = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<Row>, _>>()?;
    let names: Vec<_> = match header.run.as_str() {
        "q4-rounding-v1" => ["all", "none"]
            .into_iter()
            .chain(header.groups.iter().map(String::as_str))
            .collect(),
        "q4-asymmetric-v1" => vec!["panel", "symmetric", "asymmetric"],
        other => anyhow::bail!("Unknown study {other}"),
    };
    ensure!(
        rows.len() == 8 * names.len(),
        "Expected eight complete inputs"
    );
    for (i, case) in rows.chunks_exact(names.len()).enumerate() {
        for (row, &name) in case.iter().zip(&names) {
            ensure!(
                row.tokens == [16, 32][i / 4] && row.input == i % 4 + 1 && row.scheme == name,
                "Mismatched input or projection group"
            );
            ensure!(row.cosine_distance.iter().all(|d| (0.0..=2.0).contains(d)));
            for (g, group) in header.groups.iter().enumerate() {
                ensure!(
                    (row.conversion_ns[g] == 0) == (name == names[0] || name == group)
                        && row.panel_ns[g] > 0,
                    "Unexpected conversion or panel costs"
                );
            }
            ensure!(
                row.conversion_ns
                    .iter()
                    .chain(&row.panel_ns)
                    .map(|&t| u128::from(t))
                    .sum::<u128>()
                    <= u128::from(row.total_ns)
            );
        }
        ensure!(
            case[0].cosine_distance == [0.; 4] && case[1].cosine_distance.iter().all(|&v| v > 0.)
        );
    }
    Ok((header, rows))
}

// Compare means, not the mean of the four percentage changes.
fn reduction(base: [f64; 4], candidate: [f64; 4]) -> f64 {
    1. - candidate.iter().sum::<f64>() / base.iter().sum::<f64>()
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "benchmarks/q4-rounding-v1.jsonl".into());
    let (header, rows) = parse(&std::fs::read_to_string(path)?)?;
    let width = rows.len() / 8;
    let mut passed = vec![true; width - 2];
    for batch in rows.chunks_exact(4 * width) {
        let cases: Vec<_> = batch.chunks_exact(width).collect();
        let distances =
            |k: usize, d: usize| std::array::from_fn(|i| cases[i][k].cosine_distance[d]);
        println!(
            "{} tokens, dimensions {:?}",
            batch[0].tokens, header.dimensions
        );
        println!(
            "All rounded mean distances {:?}",
            [0, 1, 2, 3].map(|d| distances(1, d).iter().sum::<f64>() / 4.)
        );
        for (k, row) in cases[0].iter().enumerate() {
            let ms = |cost: fn(&Row) -> [u64; 8]| {
                cases.iter().flat_map(|c| cost(&c[k])).sum::<u64>() as f64 / 4e6
            };
            print!(
                "{:16} conversion {:6.2} ms panels {:6.2} ms total {:6.2} ms",
                row.scheme,
                ms(|r| r.conversion_ns),
                ms(|r| r.panel_ns),
                cases.iter().map(|c| c[k].total_ns as f64).sum::<f64>() / 4e6
            );
            if k >= 2 {
                for (d, dim) in header.dimensions.iter().enumerate() {
                    let base = distances(1, d);
                    let values = distances(k, d);
                    let change = reduction(base, values);
                    let worse: Vec<_> = (0..4)
                        .filter(|&i| values[i] > base[i])
                        .map(|i| i + 1)
                        .collect();
                    print!("  {dim} {:+.2}% worse {worse:?}", change * 100.);
                    if matches!(dim, 768 | 256) {
                        passed[k - 2] &= change >= 0.25;
                    }
                }
            }
            println!();
        }
    }
    let winners: Vec<_> = rows[2..width]
        .iter()
        .zip(passed)
        .filter_map(|(row, ok)| ok.then_some(&row.scheme))
        .collect();
    println!("Variants meeting all four 25% thresholds {winners:?}");
    Ok(())
}

#[test]
fn compare_means_before_dividing() {
    assert_eq!(reduction([1., 1., 1., 5.], [1., 1., 1., 3.]), 0.25);
    assert_eq!(reduction([1.; 4], [2.; 4]), -1.);
}

#[test]
fn reject_missing_or_misassigned_records() {
    let data = include_str!("../benchmarks/q4-rounding-v1.jsonl");
    assert!(parse(data).is_ok());
    assert!(parse(&data.replacen("\"input\":1", "\"input\":2", 1)).is_err());
    assert!(parse(&data.lines().take(80).collect::<Vec<_>>().join("\n")).is_err());
}

#[test]
fn asymmetric_study_matches_saved_controls_and_improves_all_prefixes() -> Result<()> {
    let data = include_str!("../benchmarks/q4-asymmetric-v1.jsonl");
    let (_, groups) = parse(include_str!("../benchmarks/q4-rounding-v1.jsonl"))?;
    let (_, ranges) = parse(data)?;
    assert!(parse(&data.replacen("\"asymmetric\"", "\"symmetric\"", 1)).is_err());
    for (old, new) in groups.chunks_exact(10).zip(ranges.chunks_exact(3)) {
        for i in 0..2 {
            assert_eq!(old[i].cosine_distance, new[i].cosine_distance);
        }
        for d in 0..4 {
            assert!(new[2].cosine_distance[d] < new[1].cosine_distance[d]);
        }
    }
    Ok(())
}

//! Replay the Q4 traversal or wide-tile trials without model files.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

type Passes = [u64; 6];

fn median_ms(mut ns: Passes) -> f64 {
    ns.sort_unstable();
    (ns[2] as f64 + ns[3] as f64) / 2e6
}

fn report<const N: usize>(label: &str, times: [Passes; N]) -> f64 {
    let ms = times.map(median_ms);
    let saving = 100. * (1. - ms[N - 1] / ms[0]);
    print!("{label:>14}");
    for v in ms {
        print!(" {v:9.3}");
    }
    println!(" {saving:+7.2}%");
    saving
}

fn check_orders(summary: &Value, methods: &[&str]) -> Result<()> {
    let orders: [Vec<String>; 6] = serde_json::from_value(summary["orders"].clone())?;
    if methods.len() == 2 {
        for (pass, order) in orders.iter().enumerate() {
            ensure!(
                order.len() == 2
                    && order[0] == methods[pass % 2]
                    && order[1] == methods[1 - pass % 2],
                "Expected alternating methods"
            );
        }
    } else {
        let mut sorted = methods.to_vec();
        sorted.sort_unstable();
        ensure!(orders.iter().collect::<BTreeSet<_>>().len() == 6);
        for mut order in orders {
            order.sort_unstable();
            ensure!(order == sorted);
        }
    }
    Ok(())
}

fn replay<const N: usize>(path: &str, reverse: bool, methods: [&str; N]) -> Result<bool> {
    let data = std::fs::read_to_string(path)?;
    let mut lines = data.lines().map(serde_json::from_str::<Value>);
    let header = lines.next().context("Missing header")??;
    ensure!(header["reverse"] == reverse && header["grade"] == "q4");
    println!(
        "Reverse {reverse}, threads {}, AVX2 {}",
        header["threads"], header["avx2"]
    );
    let mut pass = false;
    for count in [16, 128] {
        let summary = lines.next().context("Missing sweep")??;
        ensure!(summary["rows"] == count && summary["bits_equal"] == true);
        check_orders(&summary, &methods)?;
        let mut shapes = BTreeMap::<(u64, u64), [Passes; N]>::new();
        let mut conversion = [[0; 6]; N];
        let mut ids = Vec::new();
        for _ in 0..38 {
            let row = lines.next().context("Missing matrix")??;
            ensure!(row["rows"] == count);
            let key = (
                row["k"].as_u64().context("Missing width")?,
                row["n"].as_u64().context("Missing columns")?,
            );
            let id = row["index"].as_u64().context("Missing index")?;
            ids.push((key, id));
            let times = shapes.entry(key).or_insert([[0; 6]; N]);
            for (m, name) in methods.iter().enumerate() {
                let v = &row[*name];
                let total: Passes = serde_json::from_value(v["total_ns"].clone())?;
                let setup: Passes = serde_json::from_value(v["conversion_ns"].clone())?;
                for i in 0..6 {
                    ensure!(setup[i] <= total[i]);
                    times[m][i] += total[i];
                    conversion[m][i] += setup[i];
                }
            }
        }
        ensure!(shapes.len() == 8);
        ensure!(
            ids.iter().map(|&(_, id)| id).collect::<BTreeSet<_>>()
                == (0..37).chain([145]).collect()
        );
        ensure!(
            ids.is_sorted_by_key(|&(shape, id)| (shape, if reverse { u64::MAX - id } else { id }))
        );
        let mut totals = [[0; 6]; N];
        for (m, name) in methods.iter().enumerate() {
            totals[m] = serde_json::from_value(summary[*name].clone())?;
            for (i, &elapsed) in totals[m].iter().enumerate() {
                ensure!(elapsed > 0 && shapes.values().map(|t| t[m][i]).sum::<u64>() <= elapsed);
            }
        }
        println!("{count} rows, median ms");
        print!("         shape");
        for name in methods {
            print!(" {name:>9}");
        }
        println!("   saved");
        for ((k, n), times) in shapes {
            report(&format!("{k} x {n}"), times);
        }
        report("conversion", conversion);
        let saved = report("whole sweep", totals);
        if count == 128 {
            pass = saved >= 5.;
        }
    }
    ensure!(lines.next().is_none());
    Ok(pass)
}

fn compare<const N: usize>(trial: &str, methods: [&str; N]) -> Result<()> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/benchmarks");
    let first = replay(&format!("{root}/q4-{trial}-v1.jsonl"), false, methods)?;
    let reverse = replay(&format!("{root}/q4-{trial}-order-v1.jsonl"), true, methods)?;
    if first && reverse {
        println!("Both 128-row runs saved at least 5%.");
    } else {
        println!("The two 128-row runs did not both reach 5%.");
    }
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        None => compare("reuse", ["simd", "partition", "reuse"]),
        Some("--wide") => compare("wide", ["simd", "wide"]),
        _ => anyhow::bail!("Expected no argument or --wide"),
    }
}

#[test]
fn wide_schedule_alternates_all_six_passes() {
    let methods = ["simd", "wide"];
    let mut data = serde_json::json!({"orders":[methods, ["wide","simd"], methods, ["wide","simd"], methods, ["wide","simd"]]});
    assert!(check_orders(&data, &methods).is_ok());
    data["orders"][5] = serde_json::json!(methods);
    assert!(check_orders(&data, &methods).is_err());
}

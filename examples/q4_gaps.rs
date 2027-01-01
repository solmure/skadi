//! Replay the Q4 gap diagnostic without loading the model.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

const METHODS: [&str; 2] = ["control", "minmax"];
const PER_ORDER: i128 = 6;

#[derive(Deserialize)]
struct Row {
    block: usize,
    method: String,
    sample: usize,
    total_ns: u64,
    parts: Option<Parts>,
}

#[derive(Deserialize)]
struct Parts {
    conversion_ns: u64,
    projection_ns: u64,
    end_projections_ns: [u64; 2],
    outside_ns: u64,
    gaps_ns: [[u64; 6]; 24],
}

#[derive(Default, Copy, Clone)]
struct Totals {
    off: i128,
    on: i128,
    conversion: i128,
    projection: i128,
    ends: i128,
    outside: i128,
    gaps: [i128; 6],
}

impl Totals {
    fn add(&mut self, row: Row) -> Result<()> {
        let elapsed = i128::from(row.total_ns);
        ensure!(elapsed > 0);
        let Some(parts) = row.parts else {
            self.off += elapsed;
            return Ok(());
        };
        let projection = i128::from(parts.projection_ns);
        let ends = parts
            .end_projections_ns
            .map(i128::from)
            .iter()
            .sum::<i128>();
        let gaps = parts
            .gaps_ns
            .iter()
            .flatten()
            .copied()
            .map(i128::from)
            .sum::<i128>();
        ensure!(
            ends > 0
                && ends < projection
                && parts.conversion_ns > 0
                && parts.conversion_ns < parts.projection_ns
        );
        ensure!(
            elapsed == projection + gaps + i128::from(parts.outside_ns),
            "Projection and gap times did not sum to the measured duration"
        );
        self.on += elapsed;
        self.projection += projection;
        self.conversion += i128::from(parts.conversion_ns);
        self.ends += ends;
        self.outside += i128::from(parts.outside_ns);
        for layer in parts.gaps_ns {
            for (sum, t) in self.gaps.iter_mut().zip(layer) {
                *sum += i128::from(t);
            }
        }
        Ok(())
    }

    fn gates(&self) -> i128 {
        self.gaps[2] + self.gaps[4]
    }
}

#[derive(Debug, PartialEq)]
struct Decision {
    logging_ok: bool,
    overhead_reproduced: bool,
    gates_reached_threshold: bool,
}

fn report(orders: [[Totals; 2]; 2]) -> Decision {
    let mut logging_ok = true;
    for (i, method) in METHODS.iter().enumerate() {
        let off = orders[0][i].off + orders[1][i].off;
        let on = orders[0][i].on + orders[1][i].on;
        logging_ok &= (on - off).abs() * 20 < off;
        println!(
            "{method} logging change {:+.3}%",
            100. * (on - off) as f64 / off as f64
        );
    }
    let ms = |sum: i128| sum as f64 / PER_ORDER as f64 / 1e6;
    let mut overhead_reproduced = true;
    let mut gates_reached_threshold = true;
    for (first, pair) in METHODS.iter().zip(orders) {
        println!("{first} first, mean ms. Gaps follow projection order.");
        for (name, s) in METHODS.iter().zip(pair) {
            println!(
                "{name:8} off {:.3} on {:.3} conversion {:.3} remaining projection {:.3} end projections {:.3} outside {:.3} gaps {:.3?}",
                ms(s.off),
                ms(s.on),
                ms(s.conversion),
                ms(s.projection - s.conversion),
                ms(s.ends),
                ms(s.outside),
                s.gaps.map(ms)
            );
        }
        let off = pair[1].off - pair[0].off;
        let gates = pair[1].gates() - pair[0].gates();
        println!(
            "Change with logging off {:+.3} ms, gates {:+.3} ms",
            ms(off),
            ms(gates)
        );
        overhead_reproduced &= off > 0;
        gates_reached_threshold &= gates >= PER_ORDER * 690_000;
    }
    Decision {
        logging_ok,
        overhead_reproduced,
        gates_reached_threshold,
    }
}

fn replay(data: &str) -> Result<Decision> {
    let mut lines = data.lines();
    let mut read = || -> Result<Value> {
        Ok(serde_json::from_str(
            lines.next().context("Missing setup or gate audit")?,
        )?)
    };
    let header = read()?;
    ensure!(
        header["run"] == "q4-minmax-gaps-v1"
            && header["threads"] == 4
            && header["tile_bytes"] == 160
            && header["pack_order"] == serde_json::json!(["control", "paired"])
    );
    for _ in 0..2 {
        let setup = read()?;
        ensure!(setup["matrices"] == 146 && setup["packed_bytes"] == 102_531_072);
    }
    for method in METHODS {
        let audit = read()?;
        ensure!(audit["method"] == method && audit["batch"] == 4 && audit["tokens"] == 32);
        for (gate, width) in [("ff", 2048), ("ple", 512)] {
            let counts = &audit[gate];
            ensure!(counts["lanes"] == 128 * 24 * width);
            let count = |key: &str| {
                counts[key]
                    .as_u64()
                    .map(i128::from)
                    .context("Missing gate count")
            };
            let unique =
                count("peaks")? + count("rounding")? + count("fallback")? - count("overlap")?;
            let lanes = count("lanes")?;
            ensure!((0..=lanes).contains(&unique) && count("overlap")? <= count("fallback")?);
            let changed = |key: &str| {
                counts["minmax"][key]
                    .as_u64()
                    .map(i128::from)
                    .context("Missing min-max count")
            };
            let blocks = changed("blocks")?;
            ensure!(
                blocks <= lanes / 32
                    && changed("codes")? <= blocks * 32
                    && changed("zeros")? <= blocks
                    && changed("scales")? <= blocks
            );
            println!(
                "{method} {gate} unique scalar lanes {unique}, min-max changes {}",
                counts["minmax"]
            );
        }
    }
    let rows = lines
        .map(serde_json::from_str)
        .collect::<Result<Vec<Row>, _>>()?;
    ensure!(rows.len() == 48, "Expected 48 timed calls");
    let mut orders = [[Totals::default(); 2]; 2];
    for (i, row) in rows.into_iter().enumerate() {
        let block = i / 12 + 1;
        let order = (block - 1) % 2;
        let method = if i % 12 < 6 { order } else { 1 - order };
        let logged = (i % 6 < 3) == (block > 2);
        ensure!(
            row.block == block
                && row.sample == i % 3 + 1
                && row.method == METHODS[method]
                && row.parts.is_some() == logged,
            "Unexpected order at sample {}",
            i + 1
        );
        orders[order][method].add(row)?;
    }
    Ok(report(orders))
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "benchmarks/q4-minmax-gaps-v1.jsonl".into());
    let decision = replay(&std::fs::read_to_string(path)?)?;
    if !decision.logging_ok || !decision.overhead_reproduced {
        println!("Cause unresolved. Check logging and the unlogged overhead.");
    }
    if decision.gates_reached_threshold {
        println!("Both orders reached the gate threshold.");
    } else {
        println!("Drop the gate hypothesis.");
    }
    Ok(())
}

#[test]
fn check_saved_order_totals_and_decision() -> Result<()> {
    let data = include_str!("../benchmarks/q4-minmax-gaps-v1.jsonl");
    assert_eq!(
        replay(data)?,
        Decision {
            logging_ok: true,
            overhead_reproduced: false,
            gates_reached_threshold: false
        }
    );
    assert!(replay(&data.replacen("\"block\":1", "\"block\":2", 1)).is_err());
    assert!(replay(&data.replacen("\"outside_ns\":", "\"outside_ns\":9", 1)).is_err());
    assert!(replay(&data.lines().take(52).collect::<Vec<_>>().join("\n")).is_err());
    Ok(())
}

#[test]
fn five_percent_logging_fails_and_exact_gate_threshold_passes() {
    let control = Totals {
        off: 100_000_000,
        on: 105_000_000,
        ..Default::default()
    };
    let mut trial = Totals {
        off: 110_000_000,
        on: 110_000_000,
        ..Default::default()
    };
    trial.gaps[2] = PER_ORDER * 600_000;
    trial.gaps[4] = PER_ORDER * 90_000;
    assert_eq!(
        report([[control, trial]; 2]),
        Decision {
            logging_ok: false,
            overhead_reproduced: true,
            gates_reached_threshold: true
        }
    );
}

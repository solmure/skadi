//! Keep Q4 panels fixed while varying activation rounding.
use super::*;
use crate::{Engine, Part, Request, fixtures::retrieval::normalize, inputs::checked_embedding};
use serde_json::json;
use std::sync::Mutex;

pub(in crate::cpu::weights) mod asymmetric;

const GROUPS: [&str; 8] = [
    "ple_input",
    "qkv",
    "attention_output",
    "gate_up",
    "down",
    "ple_gate",
    "ple_output",
    "final",
];
const DIMS: [usize; 4] = [768, 512, 256, 128];

// The first and last matrices each run once. The other six repeat in each layer.
fn group(index: usize) -> usize {
    match index {
        0 => 0,
        1..=144 => 1 + (index - 1) % 6,
        145 => 7,
        _ => panic!("Unexpected EG2 projection {index}"),
    }
}

#[derive(Default)]
struct Costs {
    calls: usize,
    conversion_ns: [u128; 8],
    panel_ns: [u128; 8],
}

#[derive(Clone, Copy)]
enum Scheme {
    // One bit per group. The two endpoints use all bits clear or all set.
    Symmetric { unrounded: u8 },
    Asymmetric,
}

pub(in crate::cpu::weights) struct Probe {
    scheme: Scheme,
    costs: Mutex<Costs>,
}

impl Probe {
    pub(super) fn project(&self, w: &Weights, index: usize, x: &[f32]) -> Vec<f32> {
        let p = &w.matrices[index];
        assert!((1..=PANEL_ROWS).contains(&(x.len() / p.width)));
        let g = group(index);
        let start = Instant::now();
        let rounded = match self.scheme {
            Scheme::Symmetric { unrounded } => {
                (unrounded & (1 << g) == 0).then(|| w4a8::rounded_input(x, p.width))
            }
            Scheme::Asymmetric => Some(asymmetric::rounded_input(x, p.width)),
        };
        let panel_start = Instant::now();
        let y = w.short_linear(p, rounded.as_deref().unwrap_or(x));
        let panel_ns = panel_start.elapsed().as_nanos();
        let mut costs = self.costs.lock().unwrap();
        assert_eq!(costs.calls, index);
        costs.calls += 1;
        costs.panel_ns[g] += panel_ns;
        if rounded.is_some() {
            costs.conversion_ns[g] += (panel_start - start).as_nanos();
        }
        y
    }
}

pub(super) fn distances(reference: &[f32], output: &[f32]) -> Result<[f64; 4]> {
    checked_embedding(reference)?;
    checked_embedding(output)?;
    let mut result = [0.; 4];
    for (value, dim) in result.iter_mut().zip(DIMS) {
        let a = normalize(reference, dim)?;
        let b = normalize(output, dim)?;
        // Half the squared distance between unit vectors equals 1 - cosine.
        // This also gives an exact zero when every bit matches.
        *value = 0.5 * a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
        ensure!(value.is_finite());
    }
    Ok(result)
}

#[test]
#[ignore = "requires the pinned Q4 backbone, tokenizer and a release build"]
fn q4_rounding_groups() -> Result<()> {
    let variants: Vec<_> = GROUPS
        .iter()
        .enumerate()
        .map(|(g, &name)| (name, Scheme::Symmetric { unrounded: 1 << g }))
        .collect();
    study("q4-rounding-v1", "unrounded", ["all", "none"], &variants)
}

#[test]
#[ignore = "requires the pinned Q4 backbone, tokenizer and a release build"]
fn q4_asymmetric_ranges() -> Result<()> {
    study(
        "q4-asymmetric-v1",
        "scheme",
        ["panel", "symmetric"],
        &[("asymmetric", Scheme::Asymmetric)],
    )
}

fn study(run: &str, key: &str, controls: [&str; 2], variants: &[(&str, Scheme)]) -> Result<()> {
    let (root, threads) = requests::settings()?;
    let dir = tempfile::tempdir()?;
    let texts = short_text::inputs(&root)?;
    let start = Instant::now();
    let mut engine = Engine::open(&root, "q4", threads)?;
    println!(
        "{}",
        json!({"run":run,"threads":threads,"groups":GROUPS,
        "dimensions":DIMS,"open_ns":start.elapsed().as_nanos()})
    );
    for (texts, tokens) in texts.iter().zip([16, 32]) {
        ensure!(texts.len() == 4);
        for (i, text) in texts.iter().enumerate() {
            let req = Request {
                parts: vec![Part::Text(text.clone())],
                total_tokens: None,
            };
            engine.set_pilot_method("panel")?;
            let (ids, reference) = engine.pilot_item(dir.path(), &req)?;
            ensure!(ids.len() == tokens);
            engine.set_pilot_method("rounded_panel")?;
            let (rounded_ids, rounded) = engine.pilot_item(dir.path(), &req)?;
            ensure!(ids == rounded_ids);
            let endpoints = [
                (
                    controls[0],
                    Scheme::Symmetric { unrounded: u8::MAX },
                    Some(&reference),
                ),
                (
                    controls[1],
                    Scheme::Symmetric { unrounded: 0 },
                    Some(&rounded),
                ),
            ];
            let trials = variants.iter().map(|&(name, scheme)| (name, scheme, None));
            for (name, scheme, control) in endpoints.into_iter().chain(trials) {
                engine.model.backbone.experiment = Some(Experiment::Rounding(Box::new(Probe {
                    scheme,
                    costs: Mutex::default(),
                })));
                let start = Instant::now();
                let (actual_ids, output) = engine.pilot_item(dir.path(), &req)?;
                let total_ns = start.elapsed().as_nanos();
                ensure!(ids == actual_ids, "Changed tokens at input {}", i + 1);
                let distance = distances(&reference, &output)?;
                if let Some(expected) = control {
                    ensure!(
                        expected
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(output.iter().map(|v| v.to_bits())),
                        "Endpoint {name} mismatched at {tokens} tokens, input {}",
                        i + 1
                    );
                }
                let Some(Experiment::Rounding(probe)) = engine.model.backbone.experiment.take()
                else {
                    anyhow::bail!("Lost rounding probe")
                };
                let costs = probe.costs.into_inner().unwrap();
                ensure!(
                    costs.calls == 146
                        && costs
                            .panel_ns
                            .iter()
                            .chain(&costs.conversion_ns)
                            .sum::<u128>()
                            <= total_ns
                );
                println!(
                    "{}",
                    json!({"tokens":tokens,"input":i+1,(key):name,
                    "cosine_distance":distance,"total_ns":total_ns,
                    "conversion_ns":costs.conversion_ns,"panel_ns":costs.panel_ns})
                );
            }
        }
    }
    Ok(())
}

#[test]
fn projection_order_and_multiplicity() {
    let mut count = [0; 8];
    for i in 0..146 {
        count[group(i)] += 1;
    }
    assert_eq!(count, [1, 24, 24, 24, 24, 24, 24, 1]);
    for layer in 0..24 {
        assert_eq!(GROUPS[group(4 + 6 * layer)], "down");
    }
}

#[test]
fn normalize_each_prefix_before_comparing() {
    let mut a = [0.; 768];
    a[0] = 1.;
    let mut b = a;
    b[0] = 0.6;
    b[256] = 0.8;
    let d = distances(&a, &b).unwrap();
    assert!((d[0] - 0.4).abs() < 1e-6 && d[0] == d[1]);
    assert_eq!(&d[2..], &[0., 0.]);
    assert_eq!(distances(&a, &a).unwrap(), [0.; 4]);
    b[0] = f32::NAN;
    assert!(distances(&a, &b).is_err());
}

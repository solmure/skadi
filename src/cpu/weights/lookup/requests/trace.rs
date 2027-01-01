//! Recombine activation integers and scales at the 48 gate outputs only.
use super::*;
use crate::{fixtures::retrieval::query24::Query24, inputs::checked_embedding};
use w4a8::trace::{Source::*, Trace};

#[test]
#[ignore = "requires pinned English pilot, Q4 backbone, release build and ONNX Runtime"]
fn q4_gate_trace() -> Result<()> {
    let (root, threads) = settings()?;
    let dir =
        PathBuf::from(env::var_os("EG2_DATA_DIR").context("Set EG2_DATA_DIR")?).canonicalize()?;
    let case = Query24::load(&root, &dir, threads)?;
    let mut engine = Engine::grouped_pilot(&root, threads, false)?;
    let prompts = short_text::inputs(&root)?[1][..4]
        .iter()
        .map(|s| Request {
            parts: vec![Part::Text(s.clone())],
            total_tokens: None,
        })
        .collect::<Vec<_>>();
    let batch = prompts.iter().collect::<Vec<_>>();
    trace(&mut engine, &dir, &batch, None)?;
    let (tokens, _) = engine.pilot_item(&dir, &case.request)?;
    ensure!(tokens == case.tokens, "Query tokens changed");
    trace(&mut engine, &dir, &[&case.request], Some(&case))?;
    println!(
        "{}",
        json!({"threads":threads,"avx2_fma":vector::available(),
        "endpoints_equal":true,"token_ids_match":true,"scores_verified":true})
    );
    Ok(())
}

fn trace(
    engine: &mut Engine,
    dir: &Path,
    batch: &[&Request],
    case: Option<&Query24>,
) -> Result<()> {
    let name = if case.is_some() { "query24" } else { "short" };
    let lengths = case.map_or_else(|| vec![32; 4], |q| vec![q.tokens.len()]);
    let mut run = |gates| -> Result<Vec<Embedding>> {
        engine.model.backbone.gates = gates;
        let output = engine.embed_batch(dir, batch, 768)?;
        ensure!(output.iter().map(|e| e.tokens).eq(lengths.iter().copied()));
        for v in &output {
            checked_embedding(&v.values)?;
        }
        Ok(output)
    };
    let original = run(None)?;
    let vector = run(Some(Mode::Vector))?;
    for (mode, integers, scales, expected) in [
        ("original", Original, Original, Some(&original)),
        ("vector", Vector, Vector, Some(&vector)),
        ("vector_integers", Vector, Original, None),
        ("vector_scales", Original, Vector, None),
    ] {
        let trace = Trace::new(integers, scales, lengths.clone());
        engine.model.backbone.gates = Some(Mode::Trace(trace));
        let output = engine.embed_batch(dir, batch, 768)?;
        let Some(Mode::Trace(trace)) = engine.model.backbone.gates.take() else {
            unreachable!()
        };
        let changes = trace.finish();
        ensure!(output.iter().map(|e| e.tokens).eq(lengths.iter().copied()));
        for (i, e) in output.iter().enumerate() {
            checked_embedding(&e.values)?;
            if let Some(endpoint) = expected {
                ensure!(
                    e.values
                        .iter()
                        .zip(&endpoint[i].values)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Mismatch in {name} {mode} item {i}"
                );
            }
            let distance = |v: &Embedding| {
                e.values
                    .iter()
                    .zip(&v.values)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let gates: Vec<_> = changes.iter().map(|row| row[i]).collect();
            let integers = gates.iter().map(|entry| entry[0]).sum::<usize>();
            let scales = gates.iter().map(|entry| entry[1]).sum::<usize>();
            let mut row = json!({"case":name,"item":i+1,"mode":mode,"tokens":e.tokens,
                "l2_original":distance(&original[i]),"l2_vector":distance(&vector[i]),
                "changed_integers":integers,"changed_scales":scales,"gates":gates});
            if let Some(query) = case {
                let scores = query.score(&e.values)?;
                if expected.is_some() {
                    query.verify(
                        if mode == "original" {
                            "columns"
                        } else {
                            "gelu"
                        },
                        "existing",
                        &scores,
                    )?;
                }
                row["existing"] = scores;
            }
            println!("{row}");
        }
    }
    Ok(())
}

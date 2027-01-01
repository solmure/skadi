//! Compare both sides of the gate/down boundary in the same request.
use super::*;

#[test]
#[ignore = "requires pinned Q4 backbone and tokenizer in a release build"]
fn q4_fused_portable() -> Result<()> {
    study(false, false)
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer, AVX2 and FMA in a release build"]
fn q4_fused_avx2() -> Result<()> {
    ensure!(vector::available(), "Timing requires AVX2 and FMA");
    study(true, false)
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer, AVX2 and FMA in a release build"]
fn q4_fused_diagnostic() -> Result<()> {
    ensure!(vector::available(), "Timing requires AVX2 and FMA");
    study(true, true)
}

fn study(simd: bool, diagnostic: bool) -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let requests = gaps::development_batch(&root)?;
    let batch: Vec<_> = requests.iter().collect();
    let run = if diagnostic {
        "q4-fused-diagnostic-v1"
    } else if simd {
        "q4-fused-avx2-v1"
    } else {
        "q4-fused-portable-v1"
    };
    let (mut engine, mut layouts) = Layouts::open(&root, threads, run)?;
    layouts.select(&mut engine, Method::MinMax, false);
    engine.model.backbone.gates = None;
    let scalar = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    ensure!(scalar.len() == 4 * 768);
    let separate = || Mode::Endpoints {
        simd: true,
        audit: None,
    };
    for mode in [
        separate(),
        Mode::Fused { simd, audit: true },
        Mode::Fused { simd, audit: false },
    ] {
        engine.model.backbone.gates = Some(mode);
        engine.model.backbone.profile = Some(Log::new("simd"));
        let start = Instant::now();
        let output = engine.embed_batch(dir.path(), &batch, 768)?;
        let elapsed = start.elapsed();
        ensure!(bits(&output)? == scalar, "Gate audit changed the embedding");
        gaps::intervals(&mut engine.model.backbone.profile.take().unwrap(), elapsed)?;
    }
    println!(
        "{}",
        json!({"batch":4,"tokens":32,"output_bits_checked":scalar.len(),"blocks_checked":24*128*64,"exact":true})
    );
    if !simd {
        return Ok(());
    }
    let mut samples = Vec::new();
    for block in 1..=4 {
        for fused in [block % 2 == 0, block % 2 == 1] {
            let method = if fused { "fused" } else { "separate" };
            engine.model.backbone.gates = Some(if fused {
                Mode::Fused { simd, audit: false }
            } else {
                separate()
            });
            let modes = [block > 2, block <= 2];
            for &logged in if diagnostic { &modes[..] } else { &[true][..] } {
                for iteration in 0..6 {
                    engine.model.backbone.profile = logged.then(|| Log::new("simd"));
                    let start = Instant::now();
                    let output = engine.embed_batch(dir.path(), &batch, 768)?;
                    let elapsed = start.elapsed();
                    ensure!(
                        bits(&output)? == scalar,
                        "Unexpected embedding for {method}"
                    );
                    if iteration < 3 {
                        continue;
                    }
                    let mut sample = json!({"block":block,"method":method,"sample":iteration-2,"total_ns":elapsed.as_nanos()});
                    if let Some(mut log) = engine.model.backbone.profile.take() {
                        let down: Vec<_> = log
                            .conversion
                            .as_mut()
                            .unwrap()
                            .get_mut()
                            .unwrap()
                            .iter()
                            .filter(|(i, _)| i % 6 == 4)
                            .map(|(_, d)| d.as_nanos())
                            .collect();
                        ensure!(down.len() == 24);
                        if diagnostic {
                            let spans: Vec<_> = log
                                .events
                                .get_mut()
                                .unwrap()
                                .iter()
                                .filter(|(i, _, _)| i % 6 == 4)
                                .map(|(_, from, to)| (*to - *from).as_nanos())
                                .collect();
                            ensure!(spans.len() == 24);
                            sample["down_projection_ns"] = json!(spans);
                        }
                        sample["down_input_ns"] = json!(down);
                        sample["parts"] = gaps::intervals(&mut log, elapsed)?;
                    }
                    samples.push(sample);
                }
            }
        }
    }
    for row in samples {
        println!("{row}");
    }
    Ok(())
}

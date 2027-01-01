//! Measure the cost of adding a second correction while its offset is zero.
use super::*;
use crate::cpu::weights::profile::Log;

#[cfg(feature = "retrieval")]
mod minmax;

fn bits(output: &[Embedding]) -> Result<Vec<u32>> {
    ensure!(output.len() == 4);
    for item in output {
        ensure!(item.tokens == 32);
        crate::inputs::checked_embedding(&item.values)?;
    }
    Ok(output
        .iter()
        .flat_map(|item| item.values.iter().map(|v| v.to_bits()))
        .collect())
}

fn costs(log: &mut Log, elapsed: Duration) -> Result<(u128, u128)> {
    let events = log.events.get_mut().unwrap();
    let setup = log
        .conversion
        .as_mut()
        .context("Missing conversion log")?
        .get_mut()
        .unwrap();
    ensure!(events.len() == 146 && setup.len() == 146);
    let (mut projection, mut conversion) = (0, 0);
    for (i, ((index, from, to), (j, time))) in events.drain(..).zip(setup.drain(..)).enumerate() {
        ensure!(index == i && j == i && time <= to - from);
        projection += (to - from).as_nanos();
        conversion += time.as_nanos();
    }
    ensure!(projection <= elapsed.as_nanos());
    Ok((projection, conversion))
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_correction_profile() -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let texts = short_text::inputs(&root)?;
    let requests: Vec<_> = texts[1]
        .iter()
        .map(|text| Request {
            parts: vec![Part::Text(text.clone())],
            total_tokens: None,
        })
        .collect();
    let batch: Vec<_> = requests.iter().collect();
    ensure!(batch.len() == 4);
    let start = Instant::now();
    let mut engine = Engine::open(&root, "q4", threads)?;
    let open_ns = start.elapsed().as_nanos();
    let w = &mut engine.model.backbone;
    ensure!(w.bits == 4 && w.matrices.len() == 146);
    w.strided_attention = true;
    w.gates = Some(Mode::Selective(None));
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    println!(
        "{}",
        json!({"run":"q4-correction-v1","threads":threads,"avx2":avx2,
        "open_ns":open_ns,"batch":4,"tokens":32,"tile_bytes":w4a8::TILE_BYTES,
        "warmups":3,"pack_order":["control","paired"]})
    );
    let control = pack(&engine.pool, w, w4a8::Columns::pack, w4a8::Columns::bytes);
    let paired = pack(&engine.pool, w, w4a8::Paired::pack, w4a8::Paired::bytes);
    // Borrow both layouts for one complete comparison before the timed batches.
    w.experiment = Some(Experiment::Paired(paired, Some(control)));
    w.profile = Some(Log::new("simd"));
    let start = Instant::now();
    let audit = engine.embed_batch(dir.path(), &batch, 768)?;
    costs(
        engine.model.backbone.profile.as_mut().unwrap(),
        start.elapsed(),
    )?;
    let Some(Experiment::Paired(paired, Some(control))) = engine.model.backbone.experiment.take()
    else {
        anyhow::bail!("Missing correction audit")
    };
    engine.model.backbone.profile = None;
    engine.model.backbone.experiment = Some(Experiment::VectorInput(control, false));
    let reference = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    ensure!(bits(&audit)? == reference);
    let mut methods = [
        engine.model.backbone.experiment.take(),
        Some(Experiment::Paired(paired, None)),
    ];
    let mut records = Vec::with_capacity(24);
    for block in 1..=4 {
        for index in if block % 2 == 1 { [0, 1] } else { [1, 0] } {
            let method = ["control", "paired"][index];
            engine.model.backbone.experiment = methods[index].take();
            engine.model.backbone.profile = Some(Log::new("simd"));
            for iteration in 0..6 {
                let start = Instant::now();
                let output = engine.embed_batch(dir.path(), &batch, 768)?;
                let elapsed = start.elapsed();
                ensure!(
                    bits(&output)? == reference,
                    "Embedding changed for {method}"
                );
                let (projection, conversion) =
                    costs(engine.model.backbone.profile.as_mut().unwrap(), elapsed)?;
                if iteration >= 3 {
                    records.push(json!({"block":block, "method":method,"sample":iteration-2,
                        "total_ns":elapsed.as_nanos(),"projection_ns":projection,"conversion_ns":conversion}));
                }
            }
            methods[index] = engine.model.backbone.experiment.take();
        }
    }
    for row in records {
        println!("{row}");
    }
    Ok(())
}

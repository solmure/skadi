//! Compare the asymmetric selector with the scalar gates on fixed Q4 inputs.
use super::*;

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_endpoint_selector() -> Result<()> {
    study(false)
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer, AVX2 and FMA in a release build"]
fn q4_endpoint_simd() -> Result<()> {
    ensure!(
        vector::available(),
        "This timing check requires AVX2 and FMA"
    );
    study(true)
}

fn study(simd: bool) -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let requests = gaps::development_batch(&root)?;
    let batch: Vec<_> = requests.iter().collect();
    ensure!(batch.len() == 4);
    let run = if simd {
        "q4-endpoints-simd-v1"
    } else {
        "q4-endpoints-v1"
    };
    let (mut engine, mut layouts) = Layouts::open(&root, threads, run)?;
    layouts.select(&mut engine, Method::MinMax, false);
    engine.model.backbone.gates = None;
    let scalar = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    engine.model.backbone.gates = Some(Mode::Selective(None));
    let current = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;

    // One untimed pass checks the new and old selectors on identical blocks.
    // Also check the packed activations and AVX2 dot products against scalar Rust.
    layouts.select(&mut engine, Method::MinMax, true);
    engine.model.backbone.gates = Some(Mode::Endpoints {
        simd,
        audit: Some(Default::default()),
    });
    let checked = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    let Some(Mode::Endpoints {
        audit: Some([ff, ple]),
        ..
    }) = engine.model.backbone.gates.take()
    else {
        anyhow::bail!("Missing endpoint audit")
    };
    let ff = ff.into_inner().unwrap();
    let ple = ple.into_inner().unwrap();
    ensure!(ff.lanes == 128 * 24 * 2048 && ple.lanes == 128 * 24 * 512);
    let changed = |other: &[u32]| {
        scalar
            .as_chunks::<768>()
            .0
            .iter()
            .zip(other.as_chunks::<768>().0)
            .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count())
            .collect::<Vec<_>>()
    };
    let lanes = ff.lanes + ple.lanes;
    let unique = ff.unique() + ple.unique();
    println!(
        "{}",
        json!({"batch":4,"tokens":32,"ff":ff,"ple":ple,
        "current_changed":changed(&current),"candidate_changed":changed(&checked),
        "lanes":lanes,"unique":unique,"within_budget":100 * unique <= 7 * lanes})
    );
    ensure!(
        checked == scalar,
        "Audited selector changed the final embedding"
    );

    layouts.select(&mut engine, Method::MinMax, false);
    ensure!(100 * unique <= 7 * lanes, "Exceeded scalar work allowance");
    let mut samples = Vec::new();
    let rounds = if simd { 1..=4 } else { 0..=3 };
    for round in rounds {
        let order = if simd {
            if round % 2 == 1 {
                vec![1, 2]
            } else {
                vec![2, 1]
            }
        } else {
            (0..3).map(|i| (i + round) % 3).collect()
        };
        for index in order {
            let (method, mode, expected) = match index {
                0 => ("scalar", None, &scalar),
                1 => ("current", Some(Mode::Selective(None)), &current),
                _ => (
                    "endpoints",
                    Some(Mode::Endpoints { simd, audit: None }),
                    &scalar,
                ),
            };
            engine.model.backbone.gates = mode;
            for iteration in 0..if simd { 6 } else { 1 } {
                engine.model.backbone.profile = Some(Log::new("simd"));
                let start = Instant::now();
                let output = engine.embed_batch(dir.path(), &batch, 768)?;
                let elapsed = start.elapsed();
                ensure!(
                    bits(&output)? == *expected,
                    "Unexpected embedding for {method}"
                );
                let parts =
                    gaps::intervals(&mut engine.model.backbone.profile.take().unwrap(), elapsed)?;
                if round > 0 && (!simd || iteration >= 3) {
                    samples.push(json!({"method":method,"round":round,"total_ns":elapsed.as_nanos(),"parts":parts}));
                }
            }
        }
    }
    for row in samples {
        println!("{row}");
    }
    Ok(())
}

//! Diagnostic only. Keep the scalar gate audit outside all timed batches.
use super::*;
use serde_json::Value;

pub(super) fn intervals(log: &mut Log, elapsed: Duration) -> Result<Value> {
    let events = log.events.get_mut().unwrap();
    ensure!(events.len() == 146);
    let mut gaps = [[0_u128; 6]; 24];
    for (index, pair) in events.windows(2).enumerate() {
        ensure!(pair[0].1 <= pair[0].2 && pair[0].2 <= pair[1].1);
        // Projection 0 precedes the layers. The final layer ends at the start
        // of projection 145, so its sixth interval is included exactly once.
        if index > 0 {
            gaps[(index - 1) / 6][(index - 1) % 6] = (pair[1].1 - pair[0].2).as_nanos();
        }
    }
    ensure!(events[145].1 <= events[145].2);
    let ends = [0, 145].map(|i| (events[i].2 - events[i].1).as_nanos());
    let (projection, conversion) = costs(log, elapsed)?;
    let remaining = elapsed
        .as_nanos()
        .checked_sub(projection + gaps.iter().flatten().sum::<u128>())
        .context("Intervals exceed the request")?;
    Ok(
        json!({"projection_ns":projection,"conversion_ns":conversion,
        "end_projections_ns":ends,"gaps_ns":gaps,"outside_ns":remaining}),
    )
}

#[test]
fn intervals_cover_the_last_layer_and_exclude_the_initial_gap() -> Result<()> {
    let start = Instant::now();
    let mut log = Log::new("simd");
    let mut from = start;
    for i in 0..146 {
        let to = from + Duration::from_nanos(3);
        log.events.get_mut().unwrap().push((i, from, to));
        log.conversion
            .as_mut()
            .unwrap()
            .get_mut()
            .unwrap()
            .push((i, Duration::from_nanos(1)));
        from = to + Duration::from_nanos(i as u64 + 1);
    }
    let parts = intervals(&mut log, from - start)?;
    ensure!(parts["gaps_ns"][0] == json!([2, 3, 4, 5, 6, 7]));
    ensure!(parts["gaps_ns"][23] == json!([140, 141, 142, 143, 144, 145]));
    ensure!(parts["outside_ns"] == 147 && parts["conversion_ns"] == 146);
    ensure!(parts["end_projections_ns"] == json!([3, 3]) && parts["projection_ns"] == 438);
    ensure!(intervals(&mut log, from - start).is_err());
    Ok(())
}

pub(super) fn development_batch(root: &Path) -> Result<Vec<Request>> {
    let texts = short_text::inputs(root)?;
    Ok(texts[1]
        .iter()
        .map(|text| Request {
            parts: vec![Part::Text(text.clone())],
            total_tokens: None,
        })
        .collect())
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_minmax_gate_drift() -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let requests = development_batch(&root)?;
    let batch: Vec<_> = requests.iter().collect();
    let (mut engine, mut layouts) = Layouts::open(&root, threads, "q4-minmax-gate-drift-v1")?;
    for (method, mode) in [("control", Method::Control), ("minmax", Method::MinMax)] {
        layouts.select(&mut engine, mode, false);
        let selected = engine.embed_batch(dir.path(), &batch, 768)?;
        engine.model.backbone.gates = None;
        let scalar = engine.embed_batch(dir.path(), &batch, 768)?;
        bits(&selected)?;
        bits(&scalar)?;
        for (i, (a, b)) in scalar.iter().zip(&selected).enumerate() {
            let pairs = a.values.iter().zip(&b.values);
            let changed = pairs
                .clone()
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let max_abs = pairs.map(|(x, y)| (x - y).abs()).fold(0_f32, f32::max);
            println!(
                "{}",
                json!({"method":method,"input":i+1,"tokens":a.tokens,"changed":changed,
                "max_abs":max_abs,"distance":distances(&a.values,&b.values)?})
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_minmax_gaps() -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let requests = development_batch(&root)?;
    let batch: Vec<_> = requests.iter().collect();
    ensure!(batch.len() == 4);
    let (mut engine, mut layouts) = Layouts::open(&root, threads, "q4-minmax-gaps-v1")?;
    let methods = [("control", Method::Control), ("minmax", Method::MinMax)];
    let mut references = Vec::new();
    for (method, mode) in methods {
        layouts.select(&mut engine, mode, false);
        let reference = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
        let mut audit = Mode::Selective(Some(Default::default()));
        if let Mode::Selective(Some(logs)) = &mut audit {
            for log in logs {
                log.get_mut().unwrap().check_minmax();
            }
        }
        engine.model.backbone.gates = Some(audit);
        let checked = engine.embed_batch(dir.path(), &batch, 768)?;
        ensure!(bits(&checked)? == reference, "Gate audit changed {method}");
        let Some(Mode::Selective(Some([ff, ple]))) = engine.model.backbone.gates.take() else {
            anyhow::bail!("Missing scalar correction counts")
        };
        let ff = ff.into_inner().unwrap();
        let ple = ple.into_inner().unwrap();
        ensure!(ff.lanes() == 128 * 24 * 2048 && ple.lanes() == 128 * 24 * 512);
        println!(
            "{}",
            json!({"method":method,"batch":4,"tokens":32,"ff":ff,"ple":ple})
        );
        references.push(reference);
    }
    let mut samples = Vec::with_capacity(48);
    for block in 1..=4 {
        for index in if block % 2 == 1 { [0, 1] } else { [1, 0] } {
            let (method, mode) = methods[index];
            layouts.select(&mut engine, mode, false);
            for logged in [block > 2, block <= 2] {
                engine.model.backbone.profile = logged.then(|| Log::new("simd"));
                for iteration in 0..6 {
                    let start = Instant::now();
                    let output = engine.embed_batch(dir.path(), &batch, 768)?;
                    let elapsed = start.elapsed();
                    ensure!(
                        bits(&output)? == references[index],
                        "Changed embedding for {method}"
                    );
                    let parts = engine
                        .model
                        .backbone
                        .profile
                        .as_mut()
                        .map(|log| intervals(log, elapsed))
                        .transpose()?;
                    if iteration >= 3 {
                        samples.push(json!({"block":block,"method":method,"sample":iteration-2,
                            "total_ns":elapsed.as_nanos(),"parts":parts}));
                    }
                }
            }
        }
    }
    for row in samples {
        println!("{row}");
    }
    Ok(())
}

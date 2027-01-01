//! Independent timing of the two gates on the grouped Q4 batch.
use super::*;
use crate::cpu::backbone::gates::{Log as GateLog, Mode};

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_gate_profile() -> Result<()> {
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let root = Path::new(&root);
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!((1..=std::thread::available_parallelism()?.get()).contains(&threads));
    let requests = short_text::inputs(root)?[1][..4]
        .iter()
        .map(|text| Request {
            parts: vec![Part::Text(text.clone())],
            total_tokens: None,
        })
        .collect::<Vec<_>>();
    let batch = requests.iter().collect::<Vec<_>>();
    let dir = tempfile::tempdir()?;
    let start = Instant::now();
    let mut engine = Engine::open(root, "q4", threads)?;
    let open = start.elapsed();
    let w = &mut engine.model.backbone;
    ensure!(w.matrices.len() == 146);
    let start = Instant::now();
    let packed = lookup::pack_all(&engine.pool, w, w4a8::Columns::pack);
    let pack = start.elapsed();
    let bytes = packed.iter().map(w4a8::Columns::bytes).sum::<usize>();
    w.experiment = Some(lookup::Experiment::Columns(packed));
    let setup = json!({"threads":threads,"batch":4,"tokens":32,"open_ns":open.as_nanos(),
        "pack_ns":pack.as_nanos(),"packed_bytes":bytes,"matrices":146});
    let mut reference = None;
    let mut totals = [0u128; 3];
    let mut samples = Vec::new();
    // Warm up once per mode, then balance positions and immediate predecessors.
    let orders = [
        [0, 1, 2],
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    for (block, order) in orders.into_iter().enumerate() {
        for (position, mode) in order.into_iter().enumerate() {
            let w = &mut engine.model.backbone;
            w.profile = (mode != 0).then(|| Log::new("gates"));
            w.gates = (mode != 0).then(|| Mode::Profile(GateLog::new(mode == 2)));
            for _ in 0..3 {
                let start = Instant::now();
                let output = engine.embed_batch(dir.path(), &batch, 768)?;
                let elapsed = start.elapsed().as_nanos();
                ensure!(
                    output.len() == 4
                        && output.iter().all(|v| v.tokens == 32
                            && v.values.len() == 768
                            && v.values.iter().all(|x| x.is_finite()))
                );
                let vectors = output.into_iter().map(|v| v.values).collect::<Vec<_>>();
                ensure!(
                    *reference.get_or_insert_with(|| vectors.clone()) == vectors,
                    "Gate profiling changed embeddings"
                );
                let mut sample = json!({"block":block, "position":position+1,
                    "mode":(["off","fused","split"][mode]), "total_ns":elapsed});
                let w = &mut engine.model.backbone;
                if let (Some(log), Some(Mode::Profile(gates))) = (&mut w.profile, &mut w.gates) {
                    let events = log.events.get_mut().unwrap();
                    let [ff, ple] = gates.take(events)?;
                    let mut projections = 0;
                    let mut gaps = [0u128; 6];
                    for (i, &(index, start, end)) in events.iter().enumerate() {
                        ensure!(i == index && end >= start);
                        projections += (end - start).as_nanos();
                        if i > 0 && i + 1 < events.len() {
                            gaps[(i - 1) % 6] += events[i + 1]
                                .1
                                .checked_duration_since(end)
                                .context("Overlapping projections")?
                                .as_nanos();
                        }
                    }
                    events.clear();
                    ensure!(projections + gaps.iter().sum::<u128>() <= elapsed);
                    sample["projection_ns"] = json!(projections);
                    sample["gaps_ns"] = json!(gaps);
                    sample["ff_compact_ns"] = json!(ff[2]);
                    if mode == 1 {
                        sample["ff_fused_ns"] = json!(ff[1]);
                        sample["ple_fused_ns"] = json!(ple[1]);
                    } else {
                        sample["ff_gelu_ns"] = json!(ff[0]);
                        sample["ff_product_ns"] = json!(ff[1]);
                        sample["ple_gelu_ns"] = json!(ple[0]);
                        sample["ple_product_ns"] = json!(ple[1]);
                    }
                }
                if block > 0 {
                    totals[mode] += elapsed;
                    samples.push(sample);
                }
            }
        }
    }
    println!("{setup}");
    for sample in samples {
        println!("{sample}");
    }
    ensure!(
        totals[0].abs_diff(totals[1]) * 20 < totals[0],
        "Fused timing changed mean latency by at least 5%"
    );
    Ok(())
}

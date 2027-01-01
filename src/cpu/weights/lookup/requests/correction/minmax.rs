//! Full asymmetric W4A8 study. Keep only two layouts in memory.
use super::*;
use crate::cpu::weights::lookup::rounding::distances;

mod endpoints;
mod fused;
mod gaps;

struct Layouts {
    control: Vec<w4a8::Columns>,
    paired: Vec<w4a8::Paired>,
}

#[derive(Clone, Copy)]
enum Method {
    Panel,
    Control,
    Paired,
    MinMax,
}

impl Layouts {
    fn open(root: &Path, threads: usize, run: &str) -> Result<(Engine, Self)> {
        let start = Instant::now();
        let engine = Engine::open(root, "q4", threads)?;
        let open_ns = start.elapsed().as_nanos();
        let w = &engine.model.backbone;
        ensure!(w.bits == 4 && w.matrices.len() == 146);
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        println!(
            "{}",
            json!({"run":run,"threads":threads,"avx2":avx2,
            "open_ns":open_ns,"tile_bytes":w4a8::TILE_BYTES,"dimensions":[768,512,256,128],
            "pack_order":["control","paired"]})
        );
        let control = pack(&engine.pool, w, w4a8::Columns::pack, w4a8::Columns::bytes);
        let paired = pack(&engine.pool, w, w4a8::Paired::pack, w4a8::Paired::bytes);
        ensure!(
            control
                .iter()
                .zip(&paired)
                .all(|(c, p)| c.bytes() == p.bytes())
        );
        Ok((engine, Self { control, paired }))
    }

    fn select(&mut self, engine: &mut Engine, method: Method, audit: bool) {
        use std::mem::take;
        let w = &mut engine.model.backbone;
        match w.experiment.take() {
            None => (),
            Some(Experiment::VectorInput(m, _)) => self.control = m,
            Some(Experiment::Paired(m, None) | Experiment::MinMax(m, _)) => self.paired = m,
            _ => unreachable!(),
        }
        w.strided_attention = !matches!(method, Method::Panel);
        w.gates = w.strided_attention.then_some(Mode::Selective(None));
        w.experiment = match method {
            Method::Panel => None,
            Method::Control => Some(Experiment::VectorInput(take(&mut self.control), false)),
            Method::Paired => Some(Experiment::Paired(take(&mut self.paired), None)),
            Method::MinMax => Some(Experiment::MinMax(take(&mut self.paired), audit)),
        };
    }
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_minmax_accuracy() -> Result<()> {
    let (root, threads) = settings()?;
    let dir = tempfile::tempdir()?;
    let texts = short_text::inputs(&root)?;
    let (mut engine, mut layouts) = Layouts::open(&root, threads, "q4-minmax-accuracy-v1")?;
    for (texts, tokens) in texts.iter().zip([16, 32]) {
        ensure!(texts.len() == 4);
        for (i, text) in texts.iter().enumerate() {
            let req = Request {
                parts: vec![Part::Text(text.clone())],
                total_tokens: None,
            };
            layouts.select(&mut engine, Method::Panel, false);
            let (ids, reference) = engine.pilot_item(dir.path(), &req)?;
            ensure!(ids.len() == tokens);
            layouts.select(&mut engine, Method::Control, false);
            let base = engine.pilot_item(dir.path(), &req)?;
            layouts.select(&mut engine, Method::Paired, false);
            let paired = engine.pilot_item(dir.path(), &req)?;
            let (control_ids, control) = Engine::verify_pilot_item(base, paired)?;
            layouts.select(&mut engine, Method::MinMax, true);
            engine.model.backbone.profile = Some(Log::new("simd"));
            let start = Instant::now();
            let (candidate_ids, candidate) = engine.pilot_item(dir.path(), &req)?;
            costs(
                &mut engine.model.backbone.profile.take().unwrap(),
                start.elapsed(),
            )?;
            ensure!(ids == control_ids && ids == candidate_ids);
            println!(
                "{}",
                json!({"tokens":tokens, "input":i+1,
                "control":distances(&reference, &control)?,
                "minmax":distances(&reference, &candidate)?})
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and a release build"]
fn q4_minmax_profile() -> Result<()> {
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
    let (mut engine, mut layouts) = Layouts::open(&root, threads, "q4-minmax-profile-v1")?;
    layouts.select(&mut engine, Method::Control, false);
    let symmetric = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    layouts.select(&mut engine, Method::MinMax, true);
    engine.model.backbone.profile = Some(Log::new("simd"));
    let start = Instant::now();
    let checked = bits(&engine.embed_batch(dir.path(), &batch, 768)?)?;
    costs(
        &mut engine.model.backbone.profile.take().unwrap(),
        start.elapsed(),
    )?;
    let trials = [
        ("control", Method::Control, &symmetric),
        ("paired", Method::Paired, &symmetric),
        ("minmax", Method::MinMax, &checked),
    ];
    let mut samples = Vec::with_capacity(36);
    for block in 1..=4 {
        for index in if block % 2 == 1 { [0, 1, 2] } else { [2, 1, 0] } {
            let (method, mode, expected) = trials[index];
            layouts.select(&mut engine, mode, false);
            engine.model.backbone.profile = Some(Log::new("simd"));
            for iteration in 0..6 {
                let start = Instant::now();
                let output = engine.embed_batch(dir.path(), &batch, 768)?;
                let elapsed = start.elapsed();
                ensure!(
                    bits(&output)? == *expected,
                    "Embedding changed for {method}"
                );
                let (projection, conversion) =
                    costs(engine.model.backbone.profile.as_mut().unwrap(), elapsed)?;
                if iteration >= 3 {
                    samples.push(json!({"block":block,"method":method,"batch":4,"tokens":32,
                        "sample":iteration-2,"total_ns":elapsed.as_nanos(),"projection_ns":projection,
                        "conversion_ns":conversion}));
                }
            }
        }
    }
    for row in samples {
        println!("{row}");
    }
    Ok(())
}

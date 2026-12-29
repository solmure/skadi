//! Small Q4 request diagnostics. Load just one engine at a time.
use super::*;
use crate::{Embedding, Engine, Part, Request, fixtures, onnx::TextEngine};
use serde_json::json;
use std::{env, path::PathBuf};

fn settings() -> Result<(PathBuf, usize)> {
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!((1..=std::thread::available_parallelism()?.get()).contains(&threads));
    Ok((root.into(), threads))
}

fn configure(engine: &mut Engine, method: &str) -> Result<()> {
    let w = &mut engine.model.backbone;
    ensure!(w.bits == 4 && w.matrices.len() == 146);
    w.experiment = match method {
        "panel" => None,
        "block" => Some(Experiment::Direct(w4a8::Scaling::Block)),
        "columns" => Some(Experiment::Columns(pack(
            &engine.pool,
            w,
            w4a8::Columns::pack,
            w4a8::Columns::bytes,
        ))),
        "token" => Some(Experiment::Direct(w4a8::Scaling::Token)),
        "byte" => Some(Experiment::Byte(pack(&engine.pool, w, Matrix::pack, |m| {
            size_of_val(m.blocks.as_slice())
        }))),
        _ => anyhow::bail!("Unknown Q4 method {method}"),
    };
    Ok(())
}

fn pack<T: Send>(
    pool: &rayon::ThreadPool,
    w: &Weights,
    create: fn(&Weights, &Packed) -> T,
    storage: fn(&T) -> usize,
) -> Vec<T> {
    let start = Instant::now();
    let matrices = pack_all(pool, w, create);
    let elapsed = start.elapsed();
    let bytes: usize = matrices.iter().map(storage).sum();
    println!(
        "{}",
        json!({"pack_ns":elapsed.as_nanos(),"packed_bytes":bytes,"matrices":matrices.len()})
    );
    matrices
}

fn compare(reference: &[Embedding], output: &[Embedding]) -> Result<serde_json::Value> {
    ensure!(reference.len() == output.len() && !output.is_empty());
    let mut scores = vec![];
    for (a, b) in reference.iter().zip(output) {
        let counts = |v: &Embedding| [v.tokens, v.image_rows, v.video_rows, v.audio_rows];
        ensure!(counts(a) == counts(b) && a.values.len() == 768 && b.values.len() == 768);
        let dot = |x: &Embedding, y: &Embedding| {
            x.values
                .iter()
                .zip(&y.values)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        let norms = [dot(a, a).sqrt(), dot(b, b).sqrt()];
        ensure!(
            norms.iter().all(|n| (n - 1.).abs() < 1e-5),
            "Nonfinite or unnormalized vector"
        );
        let cosine = dot(a, b) / (norms[0] * norms[1]);
        let max_abs = a
            .values
            .iter()
            .zip(&b.values)
            .map(|(x, y)| (x - y).abs())
            .fold(0_f32, f32::max);
        scores.push(json!({"counts":counts(b),"cosine":cosine,"max_abs":max_abs}));
    }
    Ok(json!(scores))
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_byte_requests() -> Result<()> {
    requests(["onnx", "panel", "byte"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_direct_requests() -> Result<()> {
    requests(["onnx", "panel", "block", "byte", "token"])
}

#[test]
#[ignore = "requires pinned Q4, release build and ONNX Runtime"]
fn q4_columns_requests() -> Result<()> {
    requests(["onnx", "panel", "block", "columns"])
}

fn requests<const N: usize>(methods: [&str; N]) -> Result<()> {
    let (root, threads) = settings()?;
    let texts = short_text::inputs(&root)?;
    // ONNX Runtime allows only one environment in this process. Reopen
    // each session inside it so only one model is resident at a time.
    let environment = crate::onnx::environment()?;
    let dir = tempfile::tempdir()?;
    let mut references = [None, None];
    let mut direct = [None, None];
    for reverse in [false, true] {
        let mut order = methods;
        if reverse {
            order.reverse();
        }
        for method in order {
            let start = Instant::now();
            let mut native = None;
            let mut ort = None;
            if method == "onnx" {
                ort = Some(TextEngine::open_in(&environment, &root, "q4", threads)?);
            } else {
                native = Some(Engine::open(&root, "q4", threads)?);
            }
            let open_ns = start.elapsed().as_nanos();
            if let Some(native) = &mut native {
                configure(native, method)?;
            }
            let mut cases = [(0, 1), (1, 4)];
            if reverse {
                cases.reverse();
            }
            for (group, size) in cases {
                let tokens = short_text::LENGTHS[group];
                let requests: Vec<_> = texts[group][..size]
                    .iter()
                    .map(|s| Request {
                        parts: vec![Part::Text(s.clone())],
                        total_tokens: None,
                    })
                    .collect();
                let batch: Vec<_> = requests.iter().collect();
                let mut samples = vec![];
                let mut scores = None;
                for i in 0..8 {
                    let start = Instant::now();
                    let output = match native.as_mut() {
                        Some(engine) => engine.embed_batch(dir.path(), &batch, 768)?,
                        None => ort.as_mut().unwrap().embed_batch(dir.path(), &batch)?,
                    };
                    let ns = start.elapsed().as_nanos();
                    ensure!(output.len() == size && output.iter().all(|v| v.tokens == tokens));
                    if i >= 3 {
                        samples.push(ns);
                    }
                    if methods.contains(&"columns") && matches!(method, "block" | "columns") {
                        let vectors: Vec<_> = output.iter().map(|v| v.values.clone()).collect();
                        ensure!(
                            *direct[group].get_or_insert_with(|| vectors.clone()) == vectors,
                            "Column layout changed text embeddings"
                        );
                    }
                    if references[group].is_none() {
                        ensure!(method == "onnx");
                        compare(&output, &output)?;
                        references[group] = Some(output);
                    } else {
                        let result = compare(references[group].as_ref().unwrap(), &output)?;
                        ensure!(
                            *scores.get_or_insert_with(|| result.clone()) == result,
                            "Unstable vector diagnostics"
                        );
                    }
                }
                println!(
                    "{}",
                    json!({"method":method,"threads":threads,"reverse":reverse,"tokens":tokens,
                    "batch":size,"open_ns":open_ns,"samples_ns":samples,"vs_onnx":scores})
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_byte_inputs() -> Result<()> {
    inputs(&["byte"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_direct_inputs() -> Result<()> {
    inputs(&["block", "token"])
}

#[test]
#[ignore = "requires pinned Q4 media weights, release build and fixture tools"]
fn q4_columns_inputs() -> Result<()> {
    inputs(&["block", "columns"])
}

fn inputs(methods: &[&str]) -> Result<()> {
    let (root, threads) = settings()?;
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("fixtures");
    fixtures::run(fixtures::Mode::Export(&dir))?;
    let inputs: HashMap<String, Request> =
        serde_json::from_slice(&fs::read(dir.join("requests.json"))?)?;
    let mut engine = Engine::open(&root, "q4", threads)?;
    let longer = Request {
        parts: vec![Part::Text(short_text::inputs(&root)?[1][1].clone())],
        total_tokens: None,
    };
    let unequal = [&inputs["code"], &longer];
    let mixed = [&inputs["all"]];
    let baseline = engine.embed_batch(&dir, &unequal, 768)?;
    ensure!((baseline[0].tokens, baseline[1].tokens) == (16, 32));
    let media = engine.embed_batch(&dir, &mixed, 768)?;
    ensure!(media[0].audio_rows > 0 && media[0].image_rows > 0 && media[0].video_rows > 0);
    let mut direct = None;
    for &method in methods {
        configure(&mut engine, method)?;
        let output = engine.embed_batch(&dir, &unequal, 768)?;
        let reversed = engine.embed_batch(&dir, &[unequal[1], unequal[0]], 768)?;
        for ((v, item), other) in output.iter().zip(unequal).zip(reversed.iter().rev()) {
            ensure!(
                v.values == other.values && v.values == engine.embed(&dir, item, 768)?.values,
                "Batch changed the vector"
            );
        }
        let all = engine.embed_batch(&dir, &mixed, 768)?;
        if methods.contains(&"columns") {
            let vectors: Vec<_> = output
                .iter()
                .chain(&all)
                .map(|v| v.values.clone())
                .collect();
            ensure!(
                *direct.get_or_insert_with(|| vectors.clone()) == vectors,
                "Column layout changed unequal or mixed embeddings"
            );
        }
        println!(
            "{}",
            json!({"method":method,"threads":threads,"unequal_vs_native":compare(&baseline,&output)?,
        "mixed_vs_native":compare(&media,&all)?})
        );
    }
    Ok(())
}

//! Small, opt-in estimate of how much faster Q4 projections need to be.
use super::*;
use crate::{Engine, Part, Request};
use serde_json::json;
use std::{env, sync::Mutex, time::Instant};

pub(super) type Log = Mutex<Vec<(usize, Instant, Instant)>>;

#[test]
#[ignore = "requires pinned Q4 graphs"]
fn q4_shapes() -> Result<()> {
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    for part in ["model", "vision_encoder", "audio_encoder"] {
        let file = format!("onnx/{part}_q4.onnx");
        let graph = ModelProto::parse_from_bytes(&verified(Path::new(&root), &file)?)?
            .graph
            .into_option()
            .context("Missing graph")?;
        let mut shapes = vec![];
        for node in graph.node.iter().filter(|n| n.op_type == "MatMulNBits") {
            ensure!(attr(node, "bits") == 4 && attr(node, "block_size") == 32);
            shapes.push([attr(node, "K"), attr(node, "N")]);
        }
        println!("{}", json!({"part":part, "kn":shapes}));
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_profile() -> Result<()> {
    profile_cases(&["panel"])
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_direct_profile() -> Result<()> {
    profile_cases(&["panel", "block"])
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_columns_profile() -> Result<()> {
    profile_cases(&["block", "columns"])
}

fn profile_cases(methods: &[&str]) -> Result<()> {
    let paired = methods.len() == 2;
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let root = env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?;
    let root = Path::new(&root);
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    let texts = short_text::inputs(root)?;
    let mut engine = Engine::open(root, "q4", threads)?;
    let count = engine.model.backbone.matrices.len();
    ensure!(count == 146);
    #[cfg(feature = "onnx")]
    let mut experiments: Vec<_> = methods
        .iter()
        .map(|&method| match method {
            "panel" => None,
            "block" => Some(lookup::Experiment::Direct(w4a8::Scaling::Block)),
            "columns" => Some(lookup::Experiment::Columns(lookup::pack_all(
                &engine.pool,
                &engine.model.backbone,
                w4a8::Columns::pack,
            ))),
            _ => unreachable!(),
        })
        .collect();
    let dir = tempfile::tempdir()?;
    for (group, size) in [(0, 1), (1, 4)] {
        if paired && size == 1 {
            continue;
        }
        let tokens = short_text::LENGTHS[group];
        let requests: Vec<_> = texts[group][..size]
            .iter()
            .map(|text| Request {
                parts: vec![Part::Text(text.clone())],
                total_tokens: None,
            })
            .collect();
        let batch = requests.iter().collect::<Vec<_>>();
        let mut references = [None, None];
        let mut samples = vec![];
        // Block zero warms both modes. Swap methods between blocks and
        // reverse the order of logging in the second half of paired runs.
        for block in 0..=4 {
            for position in 0..methods.len() {
                let index = if block % 2 == 0 {
                    methods.len() - 1 - position
                } else {
                    position
                };
                let method = methods[index];
                // The two W4A8 layouts must share one exact reference.
                let reference = &mut references[usize::from(method != "panel")];
                #[cfg(feature = "onnx")]
                std::mem::swap(
                    &mut engine.model.backbone.experiment,
                    &mut experiments[index],
                );
                let first = if paired {
                    block > 2
                } else {
                    block != 0 && block % 2 == 0
                };
                for timed in [first, !first] {
                    engine.model.backbone.profile =
                        timed.then(|| Mutex::new(Vec::with_capacity(count)));
                    for _ in 0..if block == 0 || paired { 3 } else { 5 } {
                        let start = Instant::now();
                        let output = engine.embed_batch(dir.path(), &batch, 768)?;
                        let elapsed = start.elapsed();
                        ensure!(
                            output.len() == size
                                && output.iter().all(|v| v.tokens == tokens
                                    && v.values.len() == 768
                                    && v.values.iter().all(|x| x.is_finite()))
                        );
                        let vectors: Vec<_> = output.into_iter().map(|v| v.values).collect();
                        ensure!(
                            *reference.get_or_insert_with(|| vectors.clone()) == vectors,
                            "Profiling changed the embedding"
                        );
                        let mut nanos = vec![];
                        let mut gaps = [0_u128; 6];
                        if let Some(log) = &mut engine.model.backbone.profile {
                            let events = log.get_mut().unwrap();
                            ensure!(events.len() == count);
                            // In each layer measure the interval after each of six projections
                            // up to the next projection. Exclude the initial and final projections.
                            for (expected, &(index, from, to)) in events.iter().enumerate() {
                                ensure!(index == expected);
                                nanos.push((to - from).as_nanos());
                                if index > 0 && index + 1 < count {
                                    gaps[(index - 1) % 6] += (events[index + 1].1 - to).as_nanos();
                                }
                            }
                            events.clear();
                            ensure!(nanos.iter().chain(&gaps).sum::<u128>() <= elapsed.as_nanos());
                        }
                        if block > 0 {
                            let mut sample = json!({"threads":threads, "tokens":tokens, "batch":size,
                            "block":block, "total_ns":elapsed.as_nanos(), "projection_ns":nanos,
                            "gaps_ns":timed.then_some(gaps)});
                            if paired {
                                sample["method"] = json!(method);
                            }
                            samples.push(sample);
                        }
                    }
                }
                #[cfg(feature = "onnx")]
                std::mem::swap(
                    &mut engine.model.backbone.experiment,
                    &mut experiments[index],
                );
            }
        }
        for sample in samples {
            println!("{sample}");
        }
    }
    Ok(())
}

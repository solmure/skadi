//! Small, opt-in estimate of how much faster Q4 projections need to be.
use super::*;
use crate::{Engine, Part, Request};
use serde_json::json;
use std::{env, sync::Mutex, time::Instant};

pub(in crate::cpu) struct Log {
    pub(super) events: Mutex<Vec<(usize, Instant, Instant)>>,
    pub(in crate::cpu) attention: Option<attention::Log>,
    pub(super) conversion: Option<Mutex<Vec<(usize, std::time::Duration)>>>,
}

impl Log {
    pub(super) fn new(method: &str) -> Self {
        Self {
            events: Mutex::new(Vec::with_capacity(146)),
            attention: (method == "attention").then(|| Mutex::new(Vec::with_capacity(24))),
            conversion: matches!(method, "conversion" | "simd")
                .then(|| Mutex::new(Vec::with_capacity(146))),
        }
    }
}

pub(in crate::cpu) mod attention;

#[cfg(feature = "onnx")]
mod gates;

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

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_selective_profile() -> Result<()> {
    profile_cases(&["columns", "selective"])
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_conversion_profile() -> Result<()> {
    profile_cases(&["conversion"])
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_simd_profile() -> Result<()> {
    profile_cases(&["simd"])
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires pinned Q4 backbone, tokenizer and release build"]
fn q4_strided_profile() -> Result<()> {
    profile_cases(&["simd", "strided"])
}

fn check_breakdown(samples: &[serde_json::Value]) -> Result<()> {
    ensure!(samples.len() == 24);
    let mut total = [0u64; 2];
    for block in 1..=4 {
        let mut counts = [0; 2];
        let mut ns = [0u64; 6];
        let mut conversion = 0u64;
        let mut projections = 0u64;
        for row in samples.iter().filter(|r| r["block"] == block) {
            let logged = !row["gaps_ns"].is_null();
            counts[usize::from(logged)] += 1;
            total[usize::from(logged)] +=
                row["total_ns"].as_u64().context("Missing elapsed time")?;
            if let Some(times) = row.get("conversion_ns") {
                conversion += serde_json::from_value::<Vec<u64>>(times.clone())?
                    .iter()
                    .sum::<u64>();
                projections += serde_json::from_value::<Vec<u64>>(row["projection_ns"].clone())?
                    .iter()
                    .sum::<u64>();
            } else if logged {
                for kind in ["sliding", "full"] {
                    let times: [u64; 6] =
                        serde_json::from_value(row["attention_ns"][kind].clone())?;
                    for (sum, elapsed) in ns.iter_mut().zip(times) {
                        *sum += elapsed;
                    }
                }
            }
        }
        ensure!(counts == [3, 3]);
        if projections > 0 {
            eprintln!(
                "Block {block} mean conversion {:.3} ms of {:.3} ms ({:.2}%)",
                conversion as f64 / 3e6,
                projections as f64 / 3e6,
                100. * conversion as f64 / projections as f64
            );
            continue;
        }
        eprintln!(
            "Block {block} mean ms {:?} preparation {:.3} call {:.3}",
            ns.map(|t| t as f64 / 3e6),
            ns[..3].iter().sum::<u64>() as f64 / 3e6,
            ns[3] as f64 / 3e6
        );
    }
    eprintln!("Off and on mean ms {:?}", total.map(|t| t as f64 / 12e6));
    ensure!(
        total[0].abs_diff(total[1]) * 20 < total[0],
        "Profile logging changed latency by at least 5%"
    );
    Ok(())
}

fn profile_cases(methods: &[&str]) -> Result<()> {
    let paired = methods.len() == 2;
    let compare_attention = methods == ["simd", "strided"];
    let breakdown = matches!(methods, ["attention" | "conversion" | "simd"]);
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
            "simd" | "strided" => Some(lookup::Experiment::VectorInput(
                lookup::pack_all(&engine.pool, &engine.model.backbone, w4a8::Columns::pack),
                false,
            )),
            "columns" | "selective" | "attention" | "conversion" => {
                Some(lookup::Experiment::Columns(lookup::pack_all(
                    &engine.pool,
                    &engine.model.backbone,
                    w4a8::Columns::pack,
                )))
            }
            _ => unreachable!(),
        })
        .collect();
    let dir = tempfile::tempdir()?;
    for (group, size) in [(0, 1), (1, 4)] {
        if (paired || breakdown) && size == 1 {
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
                // All paired W4A8 methods must share one exact reference.
                let reference = &mut references[usize::from(method != "panel")];
                #[cfg(feature = "onnx")]
                {
                    let w = &mut engine.model.backbone;
                    w.strided_attention = method == "strided";
                    w.gates = (method == "selective" || breakdown || compare_attention)
                        .then_some(crate::cpu::backbone::gates::Mode::Selective(None));
                    std::mem::swap(&mut w.experiment, &mut experiments[index]);
                }
                let first = if paired {
                    block > 2
                } else {
                    block != 0 && block % 2 == 0
                };
                for timed in [first, !first] {
                    let log_mode = if compare_attention {
                        "attention"
                    } else {
                        method
                    };
                    engine.model.backbone.profile = timed.then(|| Log::new(log_mode));
                    let repeats = if block == 0 || paired || breakdown {
                        3
                    } else {
                        5
                    };
                    for _ in 0..repeats {
                        let start = Instant::now();
                        let output = engine.embed_batch(dir.path(), &batch, 768)?;
                        let elapsed = start.elapsed();
                        ensure!(
                            output.len() == size
                                && output.iter().all(|v| v.tokens == tokens
                                    && v.values.len() == 768
                                    && v.values.iter().all(|x| x.is_finite()))
                        );
                        let vectors: Vec<_> = output
                            .into_iter()
                            .map(|v| v.values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                            .collect();
                        ensure!(
                            *reference.get_or_insert_with(|| vectors.clone()) == vectors,
                            "Profiling changed the embedding"
                        );
                        let mut nanos = vec![];
                        let mut gaps = [0_u128; 6];
                        let mut detail = None;
                        if let Some(log) = &mut engine.model.backbone.profile {
                            let events = log.events.get_mut().unwrap();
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
                            if let Some(marks) = &mut log.attention {
                                detail = Some((
                                    "attention_ns",
                                    attention::summarize(marks, events, size, gaps[0])?,
                                ));
                            }
                            if let Some(log) = &mut log.conversion {
                                let entries = log.get_mut().unwrap();
                                ensure!(entries.len() == count);
                                let mut times = Vec::with_capacity(count);
                                for (i, (index, time)) in entries.drain(..).enumerate() {
                                    ensure!(index == i && time.as_nanos() <= nanos[i]);
                                    times.push(time.as_nanos());
                                }
                                detail = Some(("conversion_ns", json!(times)));
                            }
                            events.clear();
                            ensure!(nanos.iter().chain(&gaps).sum::<u128>() <= elapsed.as_nanos());
                        }
                        if block > 0 {
                            let mut sample = json!({"threads":threads, "tokens":tokens, "batch":size,
                            "block":block, "total_ns":elapsed.as_nanos(), "projection_ns":nanos,
                            "gaps_ns":timed.then_some(gaps)});
                            if paired || breakdown {
                                sample["method"] = json!(method);
                            }
                            if let Some((key, parts)) = detail {
                                sample[key] = parts;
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
        for sample in &samples {
            println!("{sample}");
        }
        if breakdown {
            check_breakdown(&samples)?;
        } else if compare_attention {
            for &method in methods {
                eprintln!("Checking {method}");
                let rows: Vec<_> = samples
                    .iter()
                    .filter(|r| r["method"] == method)
                    .cloned()
                    .collect();
                check_breakdown(&rows)?;
            }
        }
    }
    Ok(())
}

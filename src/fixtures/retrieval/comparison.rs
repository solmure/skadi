//! Paired Q4 pilot. Keep only the two sets of vectors between engine runs.
use super::*;
use crate::{Engine, Part, Request, inputs::checked_embedding, onnx::TextEngine};
use std::{env, path::PathBuf};

mod code_margin;

struct Item {
    id: String,
    tokens: Vec<i64>,
    vector: Vec<f32>,
}

struct Encoded {
    queries: Vec<Item>,
    corpus: Vec<Item>,
}

impl Encoded {
    fn collect(
        sample: &Sample,
        mut encode: impl FnMut(&Request) -> Result<(Vec<i64>, Vec<f32>)>,
    ) -> Result<Self> {
        let mut run = |side: &str, items: &Items| -> Result<Vec<Item>> {
            let mut out = Vec::with_capacity(items.len());
            for (id, prompt) in items {
                let request = Request {
                    parts: vec![Part::Text(prompt.clone())],
                    total_tokens: None,
                };
                let (tokens, vector) = encode(&request).with_context(|| format!("{side} {id}"))?;
                checked_embedding(&vector)?;
                ensure!(
                    (1..=2048).contains(&tokens.len()),
                    "Invalid pilot token count"
                );
                out.push(Item {
                    id: id.clone(),
                    tokens,
                    vector,
                });
                if out.len() == 1 || out.len() % 16 == 0 {
                    eprintln!("{side} {}/{}", out.len(), items.len());
                }
            }
            Ok(out)
        };
        Ok(Self {
            queries: run("queries", &sample.queries)?,
            corpus: run("targets", &sample.corpus)?,
        })
    }

    fn check_inputs(&self, other: &Self) -> Result<()> {
        for (a, b) in [
            (&self.queries, &other.queries),
            (&self.corpus, &other.corpus),
        ] {
            ensure!(a.len() == b.len(), "Item count changed");
            for (x, y) in a.iter().zip(b) {
                ensure!(
                    x.id == y.id && x.tokens == y.tokens,
                    "ID or token mismatch at {}",
                    x.id
                );
            }
        }
        Ok(())
    }

    fn index(&self, dim: usize) -> Result<Vec<(&str, Vec<f64>)>> {
        self.corpus
            .iter()
            .map(|v| Ok((v.id.as_str(), normalize(&v.vector, dim)?)))
            .collect()
    }
}

// The original CSV identifies queries by their one-based seeded position.
fn archived_scores(task: &str, dimensions: &[usize]) -> Result<Vec<Vec<f64>>> {
    let mut lines = include_str!("../../../benchmarks/cpu-pilot-v1.csv").lines();
    let mut header = String::from("task,grade,query_rank");
    for d in dimensions {
        header.push_str(&format!(",recall_{d},ndcg_{d}"));
    }
    ensure!(
        lines.next() == Some(header.as_str()),
        "Pilot dimensions changed"
    );
    let mut saved = Vec::new();
    let prefix = format!("\"{task}\",\"q4\",");
    for line in lines.filter_map(|l| l.strip_prefix(&prefix)) {
        let (position, scores) = line.split_once(',').context("Invalid pilot row")?;
        ensure!(
            position.parse::<usize>()? == saved.len() + 1,
            "Pilot order changed"
        );
        let scores = scores
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        ensure!(scores.len() == 2 * dimensions.len());
        saved.push(scores);
    }
    ensure!(
        saved.len() == 32,
        "Expected 32 archived Q4 queries for {task}"
    );
    Ok(saved)
}

fn verify_reference(task: &str, sample: &Sample, reference: &Encoded) -> Result<()> {
    let saved = archived_scores(task, &sample.dimensions)?;
    ensure!(reference.queries.len() == saved.len());
    for (j, &dim) in sample.dimensions.iter().enumerate() {
        let targets = reference.index(dim)?;
        for (i, q) in reference.queries.iter().enumerate() {
            let ranked = rank(&normalize(&q.vector, dim)?, &targets);
            let (r, n) = score(&ranked, &sample.labels[&q.id]);
            ensure!(
                (r - saved[i][2 * j]).abs() <= 1e-12 && (n - saved[i][2 * j + 1]).abs() <= 1e-12,
                "ONNX result changed at query {}, dimension {dim}",
                i + 1
            );
        }
    }
    Ok(())
}

fn observation(
    ranked: &[(&str, f64)],
    labels: &Labels,
    positions: &BTreeMap<&str, usize>,
) -> Value {
    let (recall, ndcg) = score(ranked, labels);
    let top: Vec<_> = ranked
        .iter()
        .take(10)
        .map(|(id, _)| positions[id])
        .collect();
    let relevant: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter(|(_, (id, _))| labels.contains_key(*id))
        .map(|(i, (id, s))| {
            json!({"target":positions[id],"rank":i+1,"score":s,
            "above":i.checked_sub(1).map(|j|ranked[j].1-s),"below":ranked.get(i+1).map(|v|s-v.1)})
        })
        .collect();
    json!({"recall_at_10":recall,"ndcg_at_10":ndcg,"top10":top,"relevant":relevant})
}

fn compare(sample: &Sample, reference: &Encoded, grouped: &Encoded) -> Result<Vec<Value>> {
    reference.check_inputs(grouped)?;
    let positions: BTreeMap<_, _> = sample
        .corpus
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id.as_str(), i + 1))
        .collect();
    let mut rows = Vec::new();
    for &dim in &sample.dimensions {
        let original = reference.index(dim)?;
        let fresh = grouped.index(dim)?;
        for (i, (a, b)) in reference.queries.iter().zip(&grouped.queries).enumerate() {
            let labels = &sample.labels[&a.id];
            let q = normalize(&a.vector, dim)?;
            let g = normalize(&b.vector, dim)?;
            rows.push(json!({"dimensions":dim,"query":i+1,"id":a.id,
                "onnx":observation(&rank(&q,&original),labels,&positions),
                "fresh":observation(&rank(&g,&fresh),labels,&positions),
                "existing":observation(&rank(&g,&original),labels,&positions)}));
        }
    }
    Ok(rows)
}

#[test]
#[ignore = "requires pinned English pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_columns_retrieval() -> Result<()> {
    pilot("text-en", Method::Original)
}

#[test]
#[ignore = "requires pinned English pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_gelu_retrieval() -> Result<()> {
    pilot("text-en", Method::Vector)
}

#[test]
#[ignore = "requires pinned English pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_selective_retrieval() -> Result<()> {
    pilot("text-en", Method::Selective)
}

#[test]
#[ignore = "requires pinned English pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_simd_retrieval() -> Result<()> {
    pilot("text-en", Method::VectorInput)
}

#[test]
#[ignore = "requires pinned English pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_strided_retrieval() -> Result<()> {
    pilot("text-en", Method::Strided)
}

#[test]
#[ignore = "requires pinned CodeSearchNet pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_strided_code_retrieval() -> Result<()> {
    pilot("code", Method::Strided)
}

enum Method {
    Original,
    Vector,
    Selective,
    VectorInput,
    Strided,
}

fn pilot(task: &str, method: Method) -> Result<()> {
    let vector_gelu = matches!(method, Method::Vector);
    let strided = matches!(method, Method::Strided);
    let conversion = matches!(method, Method::VectorInput) || strided;
    let selective = matches!(method, Method::Selective) || conversion;
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let model = PathBuf::from(env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?);
    let data =
        PathBuf::from(env::var_os("EG2_DATA_DIR").context("Set EG2_DATA_DIR")?).canonicalize()?;
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!((1..=std::thread::available_parallelism()?.get()).contains(&threads));
    let sample = Sample::load(&data, task)?;
    ensure!(sample.queries.len() == 32 && sample.corpus.len() == 160);
    ensure!(
        sample.labels.values().all(|hits| hits.len() == 1),
        "Replay expects one positive per query"
    );
    let reference = {
        eprintln!("Encoding ONNX Q4");
        let mut engine = TextEngine::open(&model, "q4", threads)?;
        Encoded::collect(&sample, |req| engine.pilot_item(&data, req))?
    };
    verify_reference(task, &sample, &reference)?;
    eprintln!("Saved scores reproduced. Encoding grouped W4A8");
    let grouped = {
        let mut engine = if strided {
            Engine::simd_pilot(&model, threads)?
        } else {
            Engine::grouped_pilot(&model, threads, vector_gelu)?
        };
        Encoded::collect(&sample, |req| {
            if strided {
                engine.checked_strided_item(&data, req)
            } else if selective {
                engine.checked_pilot_item(&data, req, conversion)
            } else {
                engine.pilot_item(&data, req)
            }
        })?
    };
    let rows = compare(&sample, &reference, &grouped)?;
    let lengths = reference
        .queries
        .iter()
        .chain(&reference.corpus)
        .map(|v| v.tokens.len());
    let mut header = json!({"task":task,"grade":"q4","threads":threads,"queries":sample.queries.len(),
        "corpus_ids":sample.corpus.iter().map(|(id,_)|id).collect::<Vec<_>>(),
        "max_tokens":lengths.max(),"dimensions":sample.dimensions,"archived_scores_verified":true,
        "token_ids_match":true,"vector_gelu":vector_gelu || selective,
        "selective_gelu":selective,"checked_against_grouped":selective && !conversion});
    if conversion {
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        header["avx2_conversion"] = json!(avx2);
        header["checked_against_selective"] = json!(!strided);
        if strided {
            header["strided_attention"] = json!(true);
            header["checked_against_simd"] = json!(true);
        }
    }
    println!("{header}");
    for row in rows {
        println!("{row}");
    }
    Ok(())
}

#[test]
fn archived_scores_use_the_task_grade_and_dimension_order() -> Result<()> {
    let dims = [768, 512, 256, 128];
    let code = archived_scores("code", &dims)?;
    let english = archived_scores("text-en", &dims)?;
    // Only the Q8 code pilot missed query 28 at 256 dimensions.
    assert_eq!(code[27][4], 1.);
    assert!(code[27][5] < 1.);
    assert_eq!(english[27][5], 1.);
    assert_eq!(english[14][6], 0.);
    assert_eq!(code[14][6], 1.);
    assert!(archived_scores("code", &[128, 256, 512, 768]).is_err());
    assert!(archived_scores("missing", &dims).is_err());
    Ok(())
}

#[test]
fn index_modes_use_the_expected_vectors() -> Result<()> {
    let sample = Sample {
        queries: vec![("q".into(), "query".into())],
        corpus: vec![("z".into(), "first".into()), ("a".into(), "second".into())],
        labels: BTreeMap::from([("q".into(), Labels::from([("z".into(), 1.)]))]),
        dimensions: vec![2],
    };
    let item = |id: &str, vector: [f32; 2]| Item {
        id: id.into(),
        tokens: vec![2, 1],
        vector: vector.into(),
    };
    let make = |x, y| Encoded {
        queries: vec![item("q", x)],
        corpus: vec![item("z", x), item("a", y)],
    };
    let reference = make([1., 0.], [0., 1.]);
    let mut grouped = make([0., 1.], [1., 0.]);
    let scores = compare(&sample, &reference, &grouped)?;
    let row = &scores[0];
    assert_eq!(row["onnx"]["top10"], json!([1, 2]));
    assert_eq!(row["fresh"]["top10"], json!([1, 2]));
    assert_eq!(row["existing"]["top10"], json!([2, 1]));
    assert_eq!(row["existing"]["relevant"][0]["rank"], 2);
    assert_eq!(row["existing"]["ndcg_at_10"], 1. / 3f64.log2());
    grouped.corpus.swap(0, 1);
    assert!(compare(&sample, &reference, &grouped).is_err());
    grouped.corpus.swap(0, 1);
    grouped.queries[0].tokens[0] = 3;
    assert!(compare(&sample, &reference, &grouped).is_err());
    Ok(())
}

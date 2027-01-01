//! Diagnose the tenth-place crossing without changing the pilot or fitting to it.
use super::*;

const DIM: usize = 256;

#[derive(serde::Serialize)]
struct Scores {
    target_143: f64,
    target_132: f64,
    gap: f64,
}

fn scores(query: &[f32], targets: &[Item], dim: usize) -> Result<Scores> {
    let q = normalize(query, dim)?;
    let cosine = |item: &Item| -> Result<f64> {
        Ok(q.iter()
            .zip(normalize(&item.vector, dim)?)
            .map(|(x, y)| x * y)
            .sum())
    };
    let positive = cosine(&targets[0])?;
    let competitor = cosine(&targets[1])?;
    Ok(Scores {
        target_143: positive,
        target_132: competitor,
        gap: positive - competitor,
    })
}

fn verify(row: &Value, mode: &str, scores: &Scores) -> Result<()> {
    let hit = &row[mode]["relevant"][0];
    let score = hit["score"].as_f64().context("Missing score")?;
    ensure!(
        hit["target"] == 143 && (scores.target_143 - score).abs() < 1e-12,
        "{mode} expected target score {score}, got {}",
        scores.target_143
    );
    let rank = hit["rank"].as_u64().context("Missing rank")?;
    let top = row[mode]["top10"].as_array().context("Missing top ten")?;
    let neighbor = top.iter().position(|id| *id == 132).map(|i| i as u64 + 1);
    let (expected, exact) = match (rank, neighbor) {
        (10, None) => (
            hit["below"].as_f64().context("Missing lower neighbor")?,
            false,
        ),
        (_, Some(i)) if i + 1 == rank => (
            -hit["above"].as_f64().context("Missing upper neighbor")?,
            true,
        ),
        (_, Some(i)) if i == rank + 1 => (
            hit["below"].as_f64().context("Missing lower neighbor")?,
            true,
        ),
        _ => bail!("Unexpected boundary ranks"),
    };
    // A target outside the saved top ten can be farther away than the
    // eleventh result. Only enforce equality when we know both positions.
    let difference = scores.gap - expected;
    ensure!(
        difference.abs() < 1e-12 || (!exact && difference > 0.),
        "{mode} expected gap {expected}, exact={exact}, got {}",
        scores.gap
    );
    Ok(())
}

#[test]
fn unsaved_neighbor_gives_only_a_lower_bound() {
    let row = json!({"onnx":{"relevant":[{"target":143,"score":0.8,"rank":10,"below":0.01}],
        "top10":[1,2,3,4,5,6,7,8,9,143]}});
    for gap in [0.005, 0.01, 0.02] {
        let scores = Scores {
            target_143: 0.8,
            target_132: 0.8 - gap,
            gap,
        };
        assert_eq!(verify(&row, "onnx", &scores).is_ok(), gap >= 0.01);
    }
}

#[test]
#[ignore = "requires pinned CodeSearchNet pilot, Q4 weights, release build and ONNX Runtime"]
fn q4_code_margin() -> Result<()> {
    ensure!(!cfg!(debug_assertions), "Use a release build");
    let model = PathBuf::from(env::var_os("EG2_MODEL_DIR").context("Set EG2_MODEL_DIR")?);
    let data =
        PathBuf::from(env::var_os("EG2_DATA_DIR").context("Set EG2_DATA_DIR")?).canonicalize()?;
    let threads = env::var("EG2_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    let archive = include_str!("../../../../benchmarks/q4-strided-code-v1.jsonl")
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    let row = archive
        .iter()
        .find(|r| r["query"] == 28 && r["dimensions"] == DIM)
        .context("Missing query 28")?;
    let sample = Sample::load(&data, "code")?;
    let other = archive
        .iter()
        .find(|r| r["query"] == 28 && r["dimensions"] == 512)
        .context("Missing 512 check")?;
    let query = &sample.queries[27];
    ensure!(row["id"] == query.0 && row["existing"]["top10"][9] == 132);
    let items = [query, &sample.corpus[142], &sample.corpus[131]];
    for (i, pos) in [(1, 143), (2, 132)] {
        ensure!(archive[0]["corpus_ids"][pos - 1] == items[i].0);
    }
    let requests = items.map(|(_, prompt)| Request {
        parts: vec![Part::Text(prompt.clone())],
        total_tokens: None,
    });
    let reference = {
        let mut ort = TextEngine::open(&model, "q4", threads)?;
        requests
            .iter()
            .zip(items)
            .map(|(req, (id, _))| {
                let (tokens, vector) = ort.pilot_item(&data, req)?;
                checked_embedding(&vector)?;
                Ok(Item {
                    id: id.clone(),
                    tokens,
                    vector,
                })
            })
            .collect::<Result<Vec<_>>>()?
    };
    let control = scores(&reference[0].vector, &reference[1..], DIM)?;
    verify(row, "onnx", &control)?;
    verify(
        other,
        "onnx",
        &scores(&reference[0].vector, &reference[1..], 512)?,
    )?;
    println!(
        "{}",
        json!({"method":"onnx","threads":threads,"query":28,"dimensions":DIM,
        "tokens":reference.iter().map(|item|item.tokens.len()).collect::<Vec<_>>(),"onnx_targets":control})
    );
    let mut engine = Engine::open(&model, "q4", threads)?;
    let mut previous = reference[0].vector.clone();
    for method in [
        "panel",
        "rounded_panel",
        "block",
        "columns",
        "selective",
        "simd",
        "strided",
    ] {
        engine.set_pilot_method(method)?;
        let (tokens, vector) = engine.pilot_item(&data, &requests[0])?;
        ensure!(tokens == reference[0].tokens);
        checked_embedding(&vector)?;
        let changed = vector
            .iter()
            .zip(&previous)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let existing = scores(&vector, &reference[1..], DIM)?;
        let mut result = json!({"method":method,"changed_values":changed,"onnx_targets":existing});
        if method == "strided" {
            verify(row, "existing", &existing)?;
            verify(other, "existing", &scores(&vector, &reference[1..], 512)?)?;
            let mut targets = Vec::new();
            for i in [1, 2] {
                let (tokens, vector) = engine.pilot_item(&data, &requests[i])?;
                ensure!(tokens == reference[i].tokens);
                checked_embedding(&vector)?;
                targets.push(Item {
                    id: reference[i].id.clone(),
                    tokens,
                    vector,
                });
            }
            let fresh = scores(&vector, &targets, DIM)?;
            verify(row, "fresh", &fresh)?;
            verify(other, "fresh", &scores(&vector, &targets, 512)?)?;
            result["skadi_targets"] = json!(fresh);
            result["onnx_query_skadi_targets"] =
                json!(scores(&reference[0].vector, &targets, DIM)?);
        }
        println!("{result}");
        previous = vector;
    }
    Ok(())
}

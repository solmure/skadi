//! Recreate the existing-index comparison for the one English query whose
//! 768-dimensional nDCG changed in the vector GELU pilot.
use super::*;
use crate::{Part, Request, inputs::checked_embedding, onnx::TextEngine};

pub(crate) struct Query24 {
    pub request: Request,
    pub tokens: Vec<i64>,
    targets: Vec<(String, Vec<f64>)>,
}

fn text(prompt: &str) -> Request {
    Request {
        parts: vec![Part::Text(prompt.to_owned())],
        total_tokens: None,
    }
}

impl Query24 {
    pub fn load(root: &Path, dir: &Path, threads: usize) -> Result<Self> {
        let sample = Sample::load(dir, "text-en")?;
        ensure!(sample.queries.len() == 32 && sample.corpus.len() == 160);
        let (id, prompt) = &sample.queries[23];
        ensure!(id == "test-international-gmehwasr-con01a");
        ensure!(
            sample.labels[id].len() == 1 && sample.labels[id].contains_key(&sample.corpus[156].0)
        );
        let request = text(prompt);
        let mut engine = TextEngine::open(root, "q4", threads)?;
        let (tokens, vector) = engine.pilot_item(dir, &request)?;
        let mut targets = Vec::new();
        for (i, (id, prompt)) in sample.corpus.into_iter().enumerate() {
            let (_, v) = engine.pilot_item(dir, &text(&prompt))?;
            checked_embedding(&v)?;
            targets.push((id, normalize(&v, 768)?));
            if (i + 1) % 32 == 0 {
                eprintln!("ONNX targets {}/160", i + 1);
            }
        }
        let case = Self {
            request,
            tokens,
            targets,
        };
        let scores = case.score(&vector)?;
        case.verify("columns", "onnx", &scores)?;
        println!(
            "{}",
            json!({"onnx":scores,"query":24,"id":id,"dimensions":768,
            "target_157":case.targets[156].0,"target_138":case.targets[137].0,
            "tokens":case.tokens.len(),"corpus":case.targets.len()})
        );
        Ok(case)
    }

    pub fn score(&self, vector: &[f32]) -> Result<Value> {
        checked_embedding(vector)?;
        let targets = self
            .targets
            .iter()
            .map(|(id, v)| (id.as_str(), v.clone()))
            .collect::<Vec<_>>();
        let ranked = rank(&normalize(vector, 768)?, &targets);
        let find = |pos: usize| {
            ranked
                .iter()
                .enumerate()
                .find(|(_, (id, _))| *id == self.targets[pos - 1].0)
                .unwrap()
        };
        let (i, &(_, positive)) = find(157);
        let (j, &(_, competitor)) = find(138);
        Ok(json!({"rank_157":i+1,"rank_138":j+1,"score_157":positive,
            "score_138":competitor,"gap":positive-competitor}))
    }

    pub fn verify(&self, archive: &str, mode: &str, scores: &Value) -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("benchmarks/q4-{archive}-english-v1.jsonl"));
        let data = std::fs::read_to_string(path)?;
        let mut lines = data.lines();
        let header: Value = serde_json::from_str(lines.next().context("Missing pilot header")?)?;
        let ids: Vec<_> = self.targets.iter().map(|(id, _)| id).collect();
        ensure!(
            header["corpus_ids"] == json!(ids),
            "Pilot target order changed"
        );
        let row: Value = serde_json::from_str(lines.nth(23).context("Missing query 24")?)?;
        ensure!(
            row["query"] == 24
                && row["dimensions"] == 768
                && row["id"] == "test-international-gmehwasr-con01a"
        );
        let saved = &row[mode];
        let hit = &saved["relevant"][0];
        let (gap, positions) = if hit["rank"] == 3 {
            (
                hit["below"].as_f64().context("Missing lower gap")?,
                [157, 138],
            )
        } else {
            ensure!(hit["rank"] == 4);
            (
                -hit["above"].as_f64().context("Missing upper gap")?,
                [138, 157],
            )
        };
        ensure!(
            hit["target"] == 157
                && saved["top10"][2] == positions[0]
                && saved["top10"][3] == positions[1]
        );
        ensure!(
            scores["rank_157"] == hit["rank"]
                && scores["rank_138"].as_u64().unwrap() + hit["rank"].as_u64().unwrap() == 7
        );
        ensure!(
            (scores["score_157"].as_f64().unwrap()
                - hit["score"].as_f64().context("Missing score")?)
            .abs()
                <= 1e-12
                && (scores["gap"].as_f64().unwrap() - gap).abs() <= 1e-12,
            "Score changed from {archive} {mode}"
        );
        Ok(())
    }
}

mod media;
#[cfg(feature = "retrieval")]
pub(crate) mod retrieval;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

const MANIFEST: &str = include_str!("../benchmarks/suite.json");

pub enum Mode<'a> {
    Check,
    Media,
    Export(&'a Path),
}

#[derive(Deserialize)]
struct Suite {
    version: u32,
    grades: Vec<String>,
    devices: Vec<String>,
    dimensions: Vec<u32>,
    prompts: Prompts,
    datasets: BTreeMap<String, Dataset>,
    retrieval: Vec<Task>,
    smoke: Vec<Case>,
    batches: Vec<Vec<String>>,
    token_counts: Vec<u32>,
    policy: Policy,
}

#[derive(Deserialize)]
struct Prompts {
    search: String,
    code: String,
    document: String,
}

#[derive(Deserialize)]
struct Dataset {
    repo: String,
    revision: String,
    split: String,
    terms: String,
}

#[derive(Deserialize)]
struct Task {
    id: String,
    dataset: String,
    queries: usize,
    corpus: usize,
    input: Vec<String>,
    target: String,
}

#[derive(Deserialize)]
struct Policy {
    seed: u64,
    quality_metrics: Vec<String>,
    max_absolute_drop: f64,
    min_speedup: f64,
    max_p95_ratio: f64,
    confidence: f64,
    batch_sizes: Vec<usize>,
    warmups: usize,
    paired_blocks: usize,
    requests_per_block: usize,
    bootstrap_draws: usize,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    parts: Vec<Part>,
    total_tokens: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Part {
    Search {
        search: String,
    },
    Code {
        code: String,
    },
    Document {
        document: String,
        title: Option<String>,
        repeat: Option<usize>,
    },
    Image {
        image: String,
    },
    Audio {
        audio: String,
    },
    Video {
        video: String,
    },
}

impl Part {
    fn expand(&self, prompts: &Prompts) -> Result<Value> {
        let text = match self {
            Self::Search { search } => prompts.search.replace("{query}", search),
            Self::Code { code } => prompts.code.replace("{query}", code),
            Self::Document {
                document,
                title,
                repeat,
            } => {
                let repeat = repeat.unwrap_or(1);
                ensure!((1..=8192).contains(&repeat), "Invalid repeat count");
                let content = vec![document.as_str(); repeat].join(" ");
                prompts.document(title.as_deref(), &content)
            }
            Self::Image { image } => return media::part("image", image),
            Self::Audio { audio } => return media::part("audio", audio),
            Self::Video { video } => return media::part("video", video),
        };
        Ok(json!({"text":text}))
    }
}

type Requests = BTreeMap<String, Value>;

impl Prompts {
    fn document(&self, title: Option<&str>, content: &str) -> String {
        let title = title.filter(|s| !s.is_empty()).unwrap_or("none");
        self.document
            .replace("{content}", content)
            .replacen("{title}", title, 1)
    }
}

impl Suite {
    fn validate(&self) -> Result<Requests> {
        ensure!(self.version == 1, "Unsupported suite version");
        ensure!(
            self.grades == ["Q4", "Q8"] && self.devices == ["cpu", "gpu"],
            "Check grade and device coverage"
        );
        ensure!(
            self.dimensions == [768, 512, 256, 128],
            "Missing output dimensions"
        );
        let mut cases = Requests::new();
        for case in &self.smoke {
            let id = &case.id;
            ensure!(
                !id.is_empty() && !case.parts.is_empty() && !cases.contains_key(id),
                "Empty or repeated case {id}"
            );
            let parts = case
                .parts
                .iter()
                .map(|p| p.expand(&self.prompts))
                .collect::<Result<Vec<_>>>()
                .with_context(|| format!("Invalid case {id}"))?;
            let mut request = json!({"id":id, "parts":parts});
            if let Some(limit) = case.total_tokens {
                request["total_tokens"] = json!(limit);
            }
            cases.insert(id.clone(), request);
        }
        let mixed = cases
            .get("all")
            .and_then(|case| case["parts"].as_array())
            .context("Missing all case")?;
        ensure!(
            mixed.len() == 4
                && mixed
                    .iter()
                    .zip(["text", "image", "audio", "video"])
                    .all(|(part, key)| part.get(key).is_some()),
            "Incorrect mixed request order"
        );
        ensure!(
            cases
                .get("media-limit")
                .is_some_and(|case| case["total_tokens"] == 8192),
            "Missing media boundary"
        );
        for n in [511, 512, 513, 514, 8191, 8192, 8193] {
            ensure!(self.token_counts.contains(&n), "Missing boundary {n}");
        }
        for batch in &self.batches {
            ensure!(
                batch.len() > 1 && batch.iter().all(|id| cases.contains_key(id)),
                "Invalid batch {batch:?}"
            );
        }
        self.validate_tasks(&cases)?;
        self.policy.validate()?;
        Ok(cases)
    }

    fn validate_tasks(&self, cases: &Requests) -> Result<()> {
        for (name, dataset) in &self.datasets {
            ensure!(
                dataset.revision.len() == 40
                    && dataset
                        .revision
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "Unpinned dataset {name}"
            );
            ensure!(
                [&dataset.repo, &dataset.split, &dataset.terms]
                    .iter()
                    .all(|s| !s.trim().is_empty()),
                "Incomplete dataset {name}"
            );
        }
        let mut tasks = HashSet::new();
        for task in &self.retrieval {
            let id = task.id.as_str();
            ensure!(
                cases.contains_key(id) && tasks.insert(id),
                "Unknown or repeated task {id}"
            );
            ensure!(
                self.datasets.contains_key(&task.dataset),
                "Unknown dataset for {id}"
            );
            ensure!(
                task.queries > 0 && task.corpus >= 10,
                "Insufficient samples for {id}"
            );
            ensure!(
                matches!(
                    task.target.as_str(),
                    "document" | "image" | "audio" | "video"
                ),
                "Invalid target for {id}"
            );
            ensure!(
                task.input == ["search"]
                    || task.input == ["code"]
                    || task.input == ["image", "search"],
                "Invalid query for {id}"
            );
        }
        for id in [
            "text-en", "text-bn", "code", "image", "page", "speech", "sound", "video", "mixed",
        ] {
            ensure!(tasks.contains(id), "Missing task {id}");
        }
        Ok(())
    }
}

impl Policy {
    fn validate(&self) -> Result<()> {
        ensure!(self.seed == 20261228, "Unexpected version 1 sampling seed");
        ensure!(
            (0.0..1.0).contains(&self.max_absolute_drop) && self.min_speedup > 1.0,
            "Check quality and speed thresholds"
        );
        ensure!(
            self.max_p95_ratio >= 1.0 && self.confidence > 0.5 && self.confidence < 1.0,
            "Invalid tail settings"
        );
        ensure!(
            self.quality_metrics == ["recall@10", "ndcg@10"] && self.batch_sizes == [1, 4],
            "Check metrics and batch sizes"
        );
        ensure!(
            ![
                self.warmups,
                self.paired_blocks,
                self.requests_per_block,
                self.bootstrap_draws
            ]
            .contains(&0),
            "Sample counts must be positive"
        );
        Ok(())
    }
}

#[cfg(feature = "onnx")]
pub(crate) fn smoke_plan(exported: &Value) -> Result<Vec<Vec<String>>> {
    let suite: Suite = serde_json::from_str(MANIFEST)?;
    let expected = serde_json::to_value(suite.validate()?)?;
    ensure!(
        expected == *exported,
        "Smoke inputs differ from suite.json. Regenerate the fixture directory."
    );
    Ok(suite.batches)
}

pub fn run(mode: Mode<'_>) -> Result<()> {
    let suite: Suite = serde_json::from_str(MANIFEST).context("Invalid benchmarks/suite.json")?;
    let cases = suite.validate()?;
    println!(
        "{} retrieval tasks and {} smoke requests validated",
        suite.retrieval.len(),
        cases.len()
    );
    match mode {
        Mode::Check => Ok(()),
        Mode::Media => {
            let temp = tempfile::tempdir()?;
            media::build(temp.path(), &cases)?;
            temp.close()?;
            Ok(())
        }
        Mode::Export(path) => media::export(path, &cases),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_prompts_and_preserves_media() {
        let suite: Suite = serde_json::from_str(MANIFEST).unwrap();
        let cases = suite.validate().unwrap();
        assert_eq!(cases.len(), 15);
        assert_eq!(
            cases["text-bn"]["parts"][0]["text"],
            "task: search result | query: সকালের ট্রেন কখন ছাড়ে?"
        );
        assert_eq!(
            cases["source"]["parts"][0]["text"],
            "title: last.py | text: def last(items):\n    return items[-1]"
        );
        let passage = cases["passage"]["parts"][0]["text"].as_str().unwrap();
        assert!(passage.starts_with("title: none | text: "));
        assert_eq!(passage.matches("dawn").count(), 64);
        assert_eq!(cases["all"]["parts"][2]["audio"], "speech.wav");
        assert_eq!(cases["media-limit"]["total_tokens"], 8192);
    }

    #[test]
    fn rejects_invalid_manifests() {
        for (key, replacement) in [
            ("/grades", json!(["Q4"])),
            ("/retrieval/8/id", json!("video")),
            ("/datasets/speech/revision", json!("main")),
            ("/batches/0/0", json!("bad")),
            ("/smoke/13/parts/1", json!({"audio":"noise.wav"})),
            ("/smoke/5/parts/0/image", json!("speech.wav")),
            ("/policy/paired_blocks", json!(0)),
            ("/policy/min_speedup", json!(0.5)),
        ] {
            let mut raw: Value = serde_json::from_str(MANIFEST).unwrap();
            *raw.pointer_mut(key).unwrap() = replacement;
            let suite: Suite = serde_json::from_value(raw).unwrap();
            assert!(suite.validate().is_err(), "Accepted invalid {key}");
        }
    }

    #[test]
    fn never_overwrites_an_existing_directory() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("requests.json");
        std::fs::write(&existing, "keep").unwrap();
        assert!(media::export(dir.path(), &Requests::new()).is_err());
        assert_eq!(std::fs::read_to_string(existing).unwrap(), "keep");
    }
}

use super::{MANIFEST, Suite};
use anyhow::{Context, Result, bail, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BinaryHeap, HashSet},
    fs::File,
    io::{self, BufRead, BufReader, Seek},
    path::Path,
};

type Labels = BTreeMap<String, f64>;
type Items = Vec<(String, String)>;

#[cfg(all(test, feature = "cpu"))]
mod comparison;
#[cfg(all(test, feature = "cpu"))]
pub(crate) mod query24;

pub struct Sample {
    queries: Items,
    corpus: Items,
    labels: BTreeMap<String, Labels>,
    dimensions: Vec<usize>,
}

fn rows(
    root: &Path,
    dataset: &str,
    part: &str,
    mut visit: impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    let (hash, name) = include_str!("../../benchmarks/pilot.sha256")
        .lines()
        .filter_map(|s| s.split_once("  "))
        .find(|(_, name)| name.starts_with(&format!("{dataset}/")) && name.contains(part))
        .context("Missing pinned file")?;
    let path = root.join(name);
    let mut file = File::open(&path).with_context(|| path.display().to_string())?;
    let mut sha = Sha256::new();
    io::copy(&mut file, &mut sha)?;
    ensure!(
        format!("{:x}", sha.finalize()) == hash,
        "Checksum mismatch for {name}"
    );
    file.rewind()?;
    if name.ends_with(".jsonl") {
        for line in BufReader::new(file).lines() {
            visit(serde_json::from_str(&line?)?)?;
        }
    } else {
        for row in SerializedFileReader::new(file)?.get_row_iter(None)? {
            visit(row?.to_json_value())?;
        }
    }
    Ok(())
}

fn field<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key]
        .as_str()
        .with_context(|| format!("Expected string {key}"))
}

fn order(seed: u64, task: &str, side: &str, id: &str) -> [u8; 32] {
    Sha256::digest(format!("{seed}/{task}/{side}/{id}")).into()
}

impl Sample {
    pub fn load(root: &Path, task: &str) -> Result<Self> {
        ensure!(
            matches!(task, "code" | "text-en" | "text-bn"),
            "Choose code, text-en or text-bn"
        );
        let suite: Suite = serde_json::from_str(MANIFEST)?;
        suite.validate()?;
        let spec = suite
            .retrieval
            .iter()
            .find(|s| s.id == task)
            .context("Unknown task")?;
        let dataset = &spec.dataset;
        let seed = suite.policy.seed;
        let query_template = match spec.input.as_slice() {
            [kind] if kind == "code" => &suite.prompts.code,
            [kind] if kind == "search" => &suite.prompts.search,
            _ => bail!("Expected a text query"),
        };
        ensure!(spec.target == "document", "Expected a document target");
        let mut queries = Vec::new();
        rows(root, dataset, "queries", |row| {
            let id = field(&row, "_id").or_else(|_| field(&row, "id"))?;
            queries.push((
                id.to_owned(),
                query_template.replace("{query}", field(&row, "text")?),
            ));
            Ok(())
        })?;
        queries.sort_by_cached_key(|(id, _)| (order(seed, task, "query", id), id.clone()));
        ensure!(
            queries.len() == spec.queries && queries.windows(2).all(|w| w[0].0 != w[1].0),
            "Unexpected query count or duplicate ID"
        );
        queries.truncate(32);
        let mut labels: BTreeMap<_, _> = queries
            .iter()
            .map(|(id, _)| (id.clone(), Labels::new()))
            .collect();
        rows(root, dataset, "qrels", |row| {
            if let Some(hits) = labels.get_mut(field(&row, "query-id")?) {
                let score = match row["score"].as_f64() {
                    Some(n) => n,
                    None => field(&row, "score")?.parse()?,
                };
                ensure!(score.is_finite(), "Invalid score");
                if score > 0.0 {
                    let id = field(&row, "corpus-id")?;
                    ensure!(
                        hits.insert(id.to_owned(), score).is_none(),
                        "Duplicate label for {id}"
                    );
                }
            }
            Ok(())
        })?;
        ensure!(
            labels.values().all(|hits| !hits.is_empty()),
            "Query without positives"
        );
        let mut missing: HashSet<_> = labels
            .values()
            .flat_map(|hits| hits.keys().cloned())
            .collect();
        let mut selected = Vec::new();
        let mut others = BinaryHeap::new();
        let mut seen = HashSet::new();
        rows(root, dataset, "corpus", |row| {
            let id = field(&row, "_id").or_else(|_| field(&row, "id"))?;
            ensure!(seen.insert(id.to_owned()), "Duplicate corpus ID {id}");
            let key = order(seed, task, "corpus", id);
            let relevant = missing.remove(id);
            // Only keep the 128 lowest ordered distractors and every positive.
            if !relevant
                && others.len() == 128
                && others.peek().is_some_and(|(hash, _, _)| key > *hash)
            {
                return Ok(());
            }
            let prompt = suite
                .prompts
                .document(row["title"].as_str(), field(&row, "text")?);
            let item = (key, id.to_owned(), prompt);
            if relevant {
                selected.push(item);
            } else {
                others.push(item);
                if others.len() > 128 {
                    others.pop();
                }
            }
            Ok(())
        })?;
        ensure!(
            seen.len() == spec.corpus,
            "Unexpected corpus count {}",
            seen.len()
        );
        ensure!(
            missing.is_empty() && others.len() == 128,
            "Missing positives or distractors"
        );
        selected.extend(others);
        selected.sort_unstable();
        let corpus = selected.into_iter().map(|(_, id, p)| (id, p)).collect();
        Ok(Self {
            queries,
            corpus,
            labels,
            dimensions: suite.dimensions.into_iter().map(|n| n as usize).collect(),
        })
    }

    pub fn evaluate(self, mut encode: impl FnMut(String) -> Result<Vec<f32>>) -> Result<Value> {
        let mut results = Vec::new();
        let mut run = |side: &str, items: Items| -> Result<Vec<_>> {
            eprintln!("Encoding {} {side} items", items.len());
            items
                .into_iter()
                .map(|(id, prompt)| {
                    let vector = encode(prompt).with_context(|| format!("{side} {id}"))?;
                    Ok((id, vector))
                })
                .collect()
        };
        let queries = run("query", self.queries)?;
        let corpus = run("corpus", self.corpus)?;
        for dim in self.dimensions {
            let targets = corpus
                .iter()
                .map(|(id, v)| Ok((id.as_str(), normalize(v, dim)?)))
                .collect::<Result<Vec<_>>>()?;
            let mut recall = 0.;
            let mut ndcg = 0.;
            let mut scores = Vec::new();
            for (id, v) in &queries {
                let query = normalize(v, dim)?;
                let (r, n) = score(&rank(&query, &targets), &self.labels[id]);
                recall += r;
                ndcg += n;
                scores.push(json!({"id":id,"recall_at_10":r,"ndcg_at_10":n}));
            }
            let count = queries.len() as f64;
            results.push(json!({"dimensions":dim,"recall_at_10":recall/count,"ndcg_at_10":ndcg/count,"per_query":scores}));
        }
        Ok(json!({"queries":queries.len(),"corpus":corpus.len(),"metrics":results}))
    }
}

pub(crate) fn normalize(v: &[f32], dim: usize) -> Result<Vec<f64>> {
    let prefix = v.get(..dim).context("Short embedding")?;
    let norm = prefix
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    ensure!(norm > 0. && norm.is_finite(), "Invalid prefix norm");
    Ok(prefix.iter().map(|&x| f64::from(x) / norm).collect())
}

fn rank<'a>(query: &[f64], targets: &[(&'a str, Vec<f64>)]) -> Vec<(&'a str, f64)> {
    let mut ranking: Vec<_> = targets
        .iter()
        .map(|(id, v)| {
            let dot = query.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
            (*id, dot)
        })
        .collect();
    ranking.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    ranking
}

fn score(ranking: &[(&str, f64)], labels: &Labels) -> (f64, f64) {
    let mut ideal: Vec<_> = labels.values().copied().collect();
    ideal.sort_unstable_by(|a, b| b.total_cmp(a));
    let gains: Vec<_> = ranking
        .iter()
        .take(10)
        .map(|(id, _)| labels.get(*id).copied().unwrap_or(0.))
        .collect();
    let dcg = |scores: &[f64]| {
        scores
            .iter()
            .take(10)
            .enumerate()
            .map(|(i, s)| (s.exp2() - 1.) / ((i + 2) as f64).log2())
            .sum::<f64>()
    };
    (
        gains.iter().filter(|&&s| s > 0.).count() as f64 / labels.len() as f64,
        dcg(&gains) / dcg(&ideal),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_and_prompt_are_stable() {
        let suite: Suite = serde_json::from_str(MANIFEST).unwrap();
        assert_eq!(
            order(suite.policy.seed, "code", "query", "7")[..8],
            [0x34, 0x9b, 0x63, 0x0f, 0xe1, 0x7e, 0x46, 0x4e]
        );
        assert_eq!(
            suite.prompts.document(None, "{title}"),
            "title: none | text: {title}"
        );
        assert_eq!(
            suite.prompts.document(Some("{content}"), "x"),
            "title: {content} | text: x"
        );
    }

    #[test]
    fn normalize_after_truncating() {
        assert_eq!(normalize(&[3., 4., 100.], 2).unwrap(), [0.6, 0.8]);
        assert!(normalize(&[0., 1.], 1).is_err());
        assert!(normalize(&[1.], 2).is_err());
        assert!(normalize(&[f32::NAN], 1).is_err());
    }

    #[test]
    fn ties_use_string_ids_and_cutoff_is_ten() {
        let targets =
            ["z", "i", "h", "g", "f", "e", "d", "c", "b", "2", "10"].map(|id| (id, vec![1.]));
        let labels = Labels::from([("10".to_owned(), 1.), ("z".to_owned(), 2.)]);
        let (recall, ndcg) = score(&rank(&[1.], &targets), &labels);
        assert_eq!(recall, 0.5);
        assert!((ndcg - 1. / (3. + 1. / 3f64.log2())).abs() < 1e-12);
    }

    #[test]
    fn scores_include_each_query_at_each_dimension() {
        let sample = Sample {
            queries: vec![("a".into(), "a".into()), ("b".into(), "b".into())],
            corpus: vec![("x".into(), "a".into()), ("y".into(), "b".into())],
            labels: BTreeMap::from([
                ("a".into(), Labels::from([("x".into(), 1.)])),
                ("b".into(), Labels::from([("y".into(), 1.)])),
            ]),
            dimensions: vec![2, 1],
        };
        let result = sample
            .evaluate(|s| {
                Ok(if s == "a" {
                    vec![1., 1.]
                } else {
                    vec![1., -1.]
                })
            })
            .unwrap();
        assert_eq!(result["metrics"][0]["ndcg_at_10"], 1.0);
        assert_eq!(result["metrics"][1]["per_query"][1]["id"], "b");
        assert_eq!(
            result["metrics"][1]["ndcg_at_10"],
            (1. + 1. / 3f64.log2()) / 2.
        );
    }

    #[test]
    fn reject_modified_dataset_before_decoding() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir(tmp.path().join("arguments")).unwrap();
        std::fs::write(tmp.path().join("arguments/queries.jsonl"), b"{}").unwrap();
        let err = rows(tmp.path(), "arguments", "queries", |_| panic!()).unwrap_err();
        assert!(err.to_string().contains("Checksum mismatch"));
    }
}

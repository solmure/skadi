# CPU retrieval pilots

On 28 December 2026 we ran the [suite version 1](suite.md) pilot on the Ryzen 7 5700U. The aim was to check the scoring path on real inputs before spending time on larger runs.

Each task used 32 queries. We included every relevant target for those queries and 128 other targets. The Bengali scores reached the ceiling even at 128 dimensions. This sample is too easy to tell us whether small quality differences will matter on the full corpus.

## Results

We repeated the English Q4 pilot with [Skadi's grouped W4A8 kernel](q4-retrieval.md) on 30 December. That comparison covers both fresh and existing indexes. On 31 December [direct attention reads](q4-strided.md#english-retrieval) preserved all 128 ranking rows.

The [Q4 code comparison](q4-code.md) on 31 December reproduced the reference scores below. With Skadi queries against ONNX targets at 256 dimensions, one target fell out of the top ten. The fresh Skadi index kept all 32 targets in the top ten.

Each cell gives Recall@10 followed by nDCG@10. We used the same grade for queries and targets. These are reference scores. We still need full comparisons against our engine at each grade.

| Task | Grade | Targets | 768 | 512 | 256 | 128 |
| --- | --- | ---: | --- | --- | --- | --- |
| English | Q4 | 160 | 1.0000 / 0.9591 | 1.0000 / 0.9769 | 1.0000 / 0.9769 | 0.9688 / 0.9185 |
| English | Q8 | 160 | 1.0000 / 0.9568 | 1.0000 / 0.9591 | 1.0000 / 0.9337 | 0.9688 / 0.9150 |
| Bengali | Q4 | 193 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Bengali | Q8 | 193 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Code | Q4 | 160 | 1.0000 / 0.9683 | 1.0000 / 0.9693 | 1.0000 / 0.9662 | 1.0000 / 0.9728 |
| Code | Q8 | 160 | 1.0000 / 0.9683 | 1.0000 / 0.9693 | 0.9688 / 0.9572 | 1.0000 / 0.9693 |

The [per-query scores](../benchmarks/cpu-pilot-v1.csv) use the one-based position in the seeded query order. We verified that both grades used the same query IDs in the same order for each task. Each vector was truncated and normalized again before exact ranking. The Q4 English run produced identical JSON on a second run. No timing comparisons were made.

## Repeat a pilot

Use the [ONNX setup](onnx.md) with the pinned tokenizer and the matching backbone graph and weights. Keep each dataset under its manifest key in a local data directory. For example, ArguAna goes under `arguments/` and CodeSearchNet under `python/`. The latter names the code language. All three readers run in Rust.

Check the [dataset terms](suite.md#held-out-retrieval-tasks) and use the revisions in [suite.json](../benchmarks/suite.json). Copy the files for your chosen task using the exact relative paths in [pilot.sha256](../benchmarks/pilot.sha256). The runner checks hashes, query and corpus counts, duplicate IDs and the selected queries' positive labels before starting inference.

```sh
data=/path/to/local/datasets
cargo build --locked --features retrieval
target/debug/skadi pilot "$model" q4 "$data" text-en 4
target/debug/skadi pilot "$model" q8 "$data" text-en 4
```

Choose `text-bn` or `code` to run the other tasks. Each command prints JSON with the sample size, averages and per-query scores. The pilot stops on any input over 2,048 tokens. It never shortens or replaces an example. This guard applies only to the pilot.

We used the [same host and native runtime](cpu-smoke.md) as the smoke tests. We ran one grade and one request at a time, four ONNX threads, one Rayon worker, a debug Rust build and a 4,000,000 KiB virtual memory limit. The largest resident set was 999,828 KiB for Q8 code. Check available memory on each host before choosing these settings.

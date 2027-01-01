# English retrieval with grouped Q4 columns

On 30 December 2026 we checked whether [grouping columns and using INT8 activations](q4-columns.md) changed which documents Skadi found. On this small English sample, the first result and Recall@10 matched ONNX Q4 for every query at every output size. Some documents farther down the list changed. Keep grouped W4A8 experimental.

## Results

We used the [original pilot](pilots.md) with 32 queries, one labeled target per query and 128 distractors. We searched all 160 targets exactly. The fresh index used Skadi for both sides. The existing index used Skadi queries against ONNX Q4 target vectors recreated during this run. The control used ONNX Q4 on both sides.

| Dimensions | Recall@10 for all three | ONNX nDCG@10 | Fresh nDCG@10 | Existing nDCG@10 | Changed top-ten sets, fresh / existing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 1.000000 | 0.959142 | 0.961308 | 0.961308 | 4 / 5 |
| 512 | 1.000000 | 0.976933 | 0.976933 | 0.976933 | 7 / 4 |
| 256 | 1.000000 | 0.976933 | 0.976933 | 0.976933 | 4 / 1 |
| 128 | 0.968750 | 0.918525 | 0.918525 | 0.918525 | 8 / 5 |

The last column counts queries where at least one document entered or left the top ten. Reordering alone doesn't count. Two labeled targets moved.

- At 768 dimensions, query 24's target trailed third place by 0.000235 in cosine similarity with ONNX. It moved from fourth to third in both comparisons, leading the same competing document by 0.000169 with fresh targets and 0.000628 with ONNX targets. This single change explains the entire +0.002166 mean nDCG difference.
- At 128 dimensions, query 15's target ranked 13th with ONNX and with the existing index. It trailed 12th by 0.000563 and 0.000056 respectively. With fresh targets it reached 11th, still 0.005557 behind tenth. All three missed this query.

The [paired bootstrap](benchmarks.md#quality-comes-first) used 10,000 draws of 32 queries with replacement and seed 20261228. The 5th and 95th percentiles of the 768-dimensional nDCG difference were 0 and +0.006499 for both indexes. Every other paired difference was zero on every draw. These bounds only describe this sample. A single additional miss would change mean recall by 0.03125. We need the full tasks before judging the 0.005 quality margin.

## Check the result

Run the [Rust replay](../examples/q4_retrieval.rs) from the project root. It checks the ranks, scores and query order in the [saved results](../benchmarks/q4-columns-english-v1.jsonl) without loading either model. Query numbers and target positions in `corpus_ids` start at one. The fields `above` and `below` give the cosine gaps to adjacent documents.

```sh
cargo run --locked --example q4_retrieval
```

To repeat inference, follow the [ONNX setup](onnx.md) and [pilot data instructions](pilots.md#repeat-a-pilot) for [ArguAna](https://huggingface.co/datasets/mteb/ArguAna/tree/6c1bcf74b13dfd823aff056b79d4d93e702f19c7). Set `EG2_MODEL_DIR`, `EG2_DATA_DIR` and `ORT_DYLIB_PATH`. Adjust the worker counts to fit the host. The filter leaves out the test runner and packing logs.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu,retrieval --lib q4_columns_retrieval \
  -- --ignored --nocapture > pilot.log
grep -E '^\{.*"(task|query)":' pilot.log > pilot.jsonl
cargo run --locked --example q4_retrieval -- pilot.jsonl
```

The [comparison](../src/fixtures/retrieval/comparison.rs) reproduced every [archived ONNX score](../benchmarks/cpu-pilot-v1.csv) within 1e-12 before starting Skadi. Both engines saw the same IDs and tokens on all 192 inputs. The longest had 695 tokens, below the pilot limit of 2,048. We normalized each prefix separately and broke score ties by document ID.

We used the engine at `38e947c` with the new test harness, Rust 1.100.1 in release mode, Linux x86-64, Ryzen 7 5700U AVX2 and ONNX Runtime 1.32.0. The local ONNX Community snapshot `daa72c51243991dfcaf9f9137d2c573d8f7790c0` matched the [pinned hashes](../benchmarks/onnx.sha256) for the tokenizer and Q4 backbone files. Skadi used block-scaled W4A8 for all 146 backbone projections. Neither media encoder ran.

We loaded one engine at a time and ran single requests with four inference threads. The test used a 4,000,000 KiB virtual memory limit and peaked at 623,756 KiB resident. This run measured retrieval quality only.

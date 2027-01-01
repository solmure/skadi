# Q4 code retrieval on the Ryzen

The [prediction](q4-research.md#code-retrieval-with-direct-attention-reads) failed for one case. With 256-dimensional Skadi queries against an existing ONNX Q4 index, query 28's labeled target moved from tenth to eleventh place. That one miss reduced Recall@10 from 1.000000 to 0.968750. Keep the candidate in tests and pause wider runs while we investigate.

## What we tested

On 31 December 2026 we took the [candidate from the paired timing run](q4-paired.md) and tested it on the [CodeSearchNet pilot](pilots.md). The question was whether it preserves Recall@10 and nDCG@10 for both new and existing indexes. This run measures retrieval quality. The timing run used different inputs.

The [Rust runner](../src/fixtures/retrieval/comparison.rs) uses the Python subset of [CodeSearchNetRetrieval](https://huggingface.co/datasets/mteb/CodeSearchNetRetrieval/tree/68e8f0731a656fa4bd5b7c81936d95ad48a39bfe). Python is the language of the indexed code. The runner uses Rust to read the Parquet files. We kept the [original seed and prompts](../benchmarks/suite.json), 32 queries, 32 labeled targets and 128 distractors. Each query has one labeled target.

We used exact search over all 160 targets. ONNX Q4 supplied the reference queries and targets. A fresh index uses Skadi on both sides. An existing index uses Skadi queries against the same ONNX Q4 target vectors. Each shorter vector uses the first 512, 256 or 128 values of the 768-value embedding, normalized again.

## Results

The [comparison](../benchmarks/q4-strided-code-v1.jsonl) reproduced all 128 [archived ONNX rows](../benchmarks/cpu-pilot-v1.csv) within 1e-12 before running Skadi. All 192 inputs had matching token IDs across engines. The two Rust paths with and without direct attention reads returned identical embeddings bit for bit. The longest input had 1,630 tokens, below the 2,048-token pilot limit.

Recall@10 was 1.000000 everywhere except the 256-dimensional existing index. The top result stayed the same for every query. The final column counts how often at least one item entered or left the top ten, ignoring changes in order.

| Dimensions | ONNX nDCG@10 | Fresh nDCG@10 | Existing nDCG@10 | Changed top-ten sets, fresh / existing |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 0.968348 | 0.968348 | 0.968348 | 5 / 4 |
| 512 | 0.969306 | 0.970675 | 0.969306 | 2 / 3 |
| 256 | 0.966250 | 0.966250 | 0.957217 | 2 / 2 |
| 128 | 0.972842 | 0.972842 | 0.972842 | 4 / 1 |

Only query 28 changed a labeled rank. In the fresh 512-dimensional index its target moved from fifth to fourth. We evaluate this gain separately from the 256-dimensional miss.

The [paired bootstrap](benchmarks.md#handling-uncertainty) used 10,000 draws of 32 queries with replacement and seed 20261228. The table gives Skadi minus ONNX. All other differences and bounds were zero.

| Dimensions | Index | Metric | Mean difference | p05 | p95 |
| ---: | --- | --- | ---: | ---: | ---: |
| 512 | Fresh | nDCG@10 | +0.001369 | 0 | +0.004108 |
| 256 | Existing | Recall@10 | −0.031250 | −0.093750 | 0 |
| 256 | Existing | nDCG@10 | −0.009033 | −0.027100 | 0 |

Both 256-dimensional intervals on the existing index span the −0.005 margin. We cannot establish comparable quality there. This sample is too small to determine the size of the effect on the full task.

## Why query 28 missed

The [three-input diagnostic](../src/fixtures/retrieval/comparison/code_margin.rs) used query 28 and targets 143 and 132 in the seeded corpus. They had 52, 260 and 139 tokens respectively. We fixed the ONNX Q4 target vectors and changed how Skadi encoded the query. The gap is the cosine score of the labeled target 143 minus the score of target 132. A negative gap puts the competing result ahead.

| Query path at 256 dimensions | Target 143 | Target 132 | Gap |
| --- | ---: | ---: | ---: |
| ONNX Q4 | 0.749497 | 0.749016 | +0.000481 |
| Skadi Q4 panels | 0.749497 | 0.749017 | +0.000481 |
| Panels with rounded activations | 0.748579 | 0.748693 | −0.000114 |
| Direct block W4A8 | 0.749322 | 0.749448 | −0.000126 |
| Final candidate | 0.749322 | 0.749448 | −0.000126 |

**Activation rounding alone reversed the order of the two targets.** The [rounded panel control](../src/cpu/weights/w4a8.rs) converts each group of 32 activations to signed bytes with the same scale as W4A8. It expands them back to FP32 before the usual panel multiply. This isolates the rounding effect on this pair. We did not search the whole corpus with that control.

The [diagnostic records](../benchmarks/q4-code-margin-v1.jsonl) compare all 768 output values with the preceding method. Grouping columns, selective GELU, SIMD conversion and direct attention reads each preserved every bit of the direct W4A8 query. When we encoded the two targets with Skadi too, the gap became +0.000656 for the Skadi query and +0.001245 for the ONNX query. Rebuilding an index can hide the compatibility issue.

Our first check incorrectly treated target 132 as the original eleventh result. The archive records only the top ten IDs. Target 143 led eleventh place by 0.000233, but it led 132 by 0.000481. The corrected check verifies the target score and uses the recorded margin as a lower bound when the competing rank is unknown. It verifies exact margins for the existing index at 256 dimensions and all three modes at 512, where the two positions are known.

## Repeat the checks

The [Rust replay](../examples/q4_retrieval.rs) works from the saved rows alone. Query numbers and target positions are one-based.

```sh
cargo run --locked --release --example q4_retrieval -- benchmarks/q4-strided-code-v1.jsonl
```

For a new run, follow the [ONNX setup](onnx.md) and [pilot data instructions](pilots.md#repeat-a-pilot). Set `EG2_MODEL_DIR`, `EG2_DATA_DIR` and `ORT_DYLIB_PATH`. The runner checks the [pinned files](../benchmarks/pilot.sha256) under `EG2_DATA_DIR/python/`. Adjust concurrency for the host.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --locked --release -j 2 --features cpu,retrieval --lib q4_strided_code_retrieval \
  -- --ignored --nocapture > code.log
grep -E '^\{.*"(task|query)":' code.log > code.jsonl
cargo run --locked --release --example q4_retrieval -- code.jsonl
cargo test --locked --release -j 2 --features cpu,retrieval --lib q4_code_margin \
  -- --ignored --nocapture
```

We used Linux x86-64, Rust 1.100.1 and ONNX Runtime CPU 1.32.0 on a Ryzen 7 5700U with AVX2 and FMA. The working tree was based on `38e947c`. The cached weights and tokenizer matched the [Q4 pins](../benchmarks/onnx.sha256). We ran one engine and one request at a time with four CPU threads and a 4,000,000 KiB address space limit. Only the Q4 backbone ran. The vision and audio encoders stayed unloaded.

Peak resident memory was 824,132 KiB during the pilot and 772,956 KiB during the final diagnostic. The dataset and temporary builds stayed in scratch storage. The saved results contain IDs, ranks and scores. They omit the source code and query text.

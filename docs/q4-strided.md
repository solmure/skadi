# Reading attention heads from projected rows

On 31 December 2026, reading Q4 attention inputs directly cut the time for four short queries by 9.43% to 13.53% across four comparisons with our SIMD control. Our [prediction](q4-research.md#read-projected-attention-rows-directly) was 3% in each order. Keep this as a test candidate for paired timing.

## What changed

The [SIMD control](q4-conversion.md) splits each projected row into queries, keys and values. The [attention call](../src/cpu/math.rs) then copies each head into its own buffer. We asked whether we could save 3% of batch time by skipping both copies.

The [Rust experiment](../src/cpu/backbone/strided.rs) gives the same FP32 matrix multiply the start of a head and the distance to the next row. Each sliding layer has two key and value heads shared by four query heads. Full attention shares one. We still process one sequence at a time and tile queries in groups of up to 128. The mask, softmax, output assembly, direct rotations, selective GELU and grouped W4A8 projections stay the same.

This is a CPU layout experiment. [FlexAttention](research.md#attention-and-scheduling) informed our decision to keep the mask rule separate. We tested no new mask or sparse kernel.

## Correctness

The [attention checks](../benchmarks/q4-strided-arithmetic-v1.jsonl) compared 6,844,416 FP32 values with dense copies. Every bit matched. Both head widths ran at 1, 16, 32, 129, 511, 512, 513 and 514 tokens. Query zero can see key 512. The 514th token is the first it must exclude in a sliding layer. Unit tests also reject partial rows and heads that cross row boundaries.

The [input checks](../benchmarks/q4-strided-inputs-v1.jsonl) covered 16-token code and 32-token text individually and together in both orders. A mixed request kept 820 tokens with 266 image rows, 480 video rows and 49 audio rows. The backbone, vision encoder and audio encoder all used the pinned Q4 files. Only the backbone changed. Every checked embedding matched the Rust SIMD control bit for bit. The `vs_native` fields compare both methods with the default Rust path, which uses different activation arithmetic.

## Short requests

We timed raw text through 768 normalized values. The [first run](../benchmarks/q4-strided-requests-v1.jsonl) and [repeat](../benchmarks/q4-strided-requests-repeat-v1.jsonl) each ran ONNX Q4, the SIMD control and direct reads, then reversed both engine and workload order. Each case had three warmups and five timed calls per order. With ten samples per row, p95 is the maximum. The single query had 16 tokens. The batch had four queries of 32 tokens each.

| Run | Method | Single median ms | Single p95 ms | Batch mean ms | Batch p95 ms | Batch vectors/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | ONNX Q4 | 34.08 | 35.30 | 150.65 | 159.82 | 26.55 |
| First | SIMD control | 22.37 | 24.84 | 129.82 | 136.50 | 30.81 |
| First | Direct reads | 18.66 | 21.27 | 117.34 | 121.89 | 34.09 |
| Repeat | ONNX Q4 | 33.75 | 35.13 | 145.07 | 152.15 | 27.57 |
| Repeat | SIMD control | 21.13 | 22.82 | 131.79 | 135.26 | 30.35 |
| Repeat | Direct reads | 19.70 | 22.49 | 116.04 | 118.63 | 34.47 |

Batch time fell by 9.43% and 9.78% in the first run and 10.34% and 13.53% in the repeat. Relative to ONNX Q4, the candidate reached 1.83× and 1.71× on median single latency and 1.28× and 1.25× on batch throughput. Two of the four individual batch orders fell below 1.25×. These are pilot estimates. The [benchmark plan](benchmarks.md) requires paired confidence bounds, broader quality checks and comparison with eligible competitors.

Opening each engine took 1.11 to 1.22 seconds. Packing the same 146 Rust matrices added 97.78 MiB and 17.02 to 29.02 ms. Both costs were outside the warm timer. Per-call setup, allocation and output assembly stayed inside.

## Where the batch time went

The [paired profile](../benchmarks/q4-strided-profile-v1.jsonl) alternated methods over four blocks and reversed logging order halfway through. We warmed each combination three times and measured three calls per combination per block. These means sum all 24 layers.

| Work in ms per batch | SIMD control | Direct reads |
| --- | ---: | ---: |
| Normalize QKV | 1.71 | 1.72 |
| Scale and rotate | 9.19 | 8.30 |
| Split rows | 3.79 | 0.13 |
| Attention call | 14.90 | 6.75 |
| Append output | 1.38 | 1.37 |
| Remainder | 0.28 | 0.25 |
| Whole request with logging off | 126.01 | 113.39 |
| Whole request with logging on | 128.41 | 117.39 |

The split and attention call together saved 11.75 ms with the control first and 11.86 ms in reverse. The empty split interval still includes the cost of reading the clock. The attention call includes both matrix products and softmax, so we cannot isolate the cost of copying heads alone. Logging changed mean time by +1.91% and +3.53%, within the 5% limit. All profiled embeddings matched.

## English retrieval

The [English pilot](q4-retrieval.md) used 32 queries and 160 documents. The longest input had 695 tokens. The [paired Rust check](../src/fixtures/retrieval/comparison.rs) compared token IDs and all 768 values of each embedding with the SIMD control before scoring. All 192 matched bit for bit. Peak resident memory was 615,848 KiB.

ONNX Q4 reproduced the saved scores. All 128 ranking rows matched the [earlier results](../benchmarks/q4-columns-english-v1.jsonl) byte for byte. This covers 768, 512, 256 and 128 dimensions with fresh and existing indexes. The [run record](../benchmarks/q4-strided-english-v1.jsonl) points to the shared rows and stores their checksum. This pilot leaves the full corpus, other languages, code and media retrieval open.

## Repeat the checks

Use the [pinned Q4 files](onnx.md) and [fixture tools](suite.md). Set `EG2_MODEL_DIR` and `ORT_DYLIB_PATH` and adjust concurrency to the host.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in arithmetic inputs requests requests profile; do
  cargo test --locked --release -j 2 --features cpu,onnx --lib "q4_strided_$step" -- --ignored --nocapture || break
done
```

For retrieval, set `EG2_DATA_DIR` using the [pilot instructions](pilots.md#repeat-a-pilot). Pass the full rows to the replay tool. The compact SIMD and direct read records contain only metadata and a reference to those rows.

```sh
cargo test --locked --release -j 2 --features cpu,retrieval --lib q4_strided_retrieval \
  -- --ignored --nocapture > pilot.log
grep -E '^\{.*"(task|query)":' pilot.log > pilot.jsonl
cargo run --locked --example q4_retrieval -- pilot.jsonl benchmarks/q4-columns-english-v1.jsonl
```

We used the working tree based on `38e947c`, Rust 1.100.1 and ONNX Runtime 1.32.0 on Linux x86-64. The Ryzen 7 5700U ran on AC power with AVX2 and FMA. The arithmetic check used one worker. Inference used four unpinned threads with a 4,000,000 KiB address space limit.

The cached snapshot `daa72c5` matched all seven [pinned hashes](../benchmarks/onnx.sha256) for Q4 and the tokenizer. Peak resident memory was 52,140 KiB for arithmetic, 1,257,676 KiB for the input checks, 731,028 and 621,496 KiB for timing and 785,472 KiB for profiling. Swap use briefly rose by about 77 MiB during media processing. We ran one test at a time and observed no sustained memory pressure.

# Faster Q4 activation conversion on the Ryzen

On 30 December 2026 we tried AVX2 to convert activations to signed bytes before each grouped Q4 projection. The two short runs reached **1.56× to 1.61× ONNX Q4 speed on one query and 1.15× on a batch of four**. The batch still needs about 10 ms less work to reach 1.25×. These are small diagnostics on one laptop.

## Why conversion

The [attention experiment](q4-attention.md) left us looking for a larger saving. On [38 sampled matrices](q4-columns.md#isolated-projections), conversion took about 16% of projection time. Across all 146 projections on real inputs it took 31.47%. The feed-forward down projections alone spent 13.64 ms converting their inputs.

We kept the same grouped layout, [selective GELU](q4-selective.md), direct rotary calculations and Q4 backbone throughout. Each group of 32 input values shares a scale. The [portable path](../src/cpu/weights/w4a8.rs) divides each value by the largest magnitude, multiplies by 127 and rounds ties to even. It also sums the integers for zero-point correction.

The [AVX2 experiment](../src/cpu/weights/w4a8/conversion.rs) loads four vectors per block and keeps that operation order. After narrowing the integers to bytes it restores the original order across the two halves of each register. The sum can use the bytes in either order. Zero blocks stay zero. The runtime check falls back to portable Rust on other CPUs.

## How much time did we save?

We measured the [portable path](../benchmarks/q4-conversion-v1.jsonl) and [AVX2 path](../benchmarks/q4-simd-profile-v1.jsonl) in separate runs of four 32-token inputs. Each profile alternated logging order across four blocks, with three warmups per mode and three measured calls per mode per block. All embeddings matched within each run. All 146 conversion timers fit inside their projections. Conversion includes allocation, filling the tiles and joining workers.

| Batch mean in ms | Portable | AVX2 |
| --- | ---: | ---: |
| Whole call with logging off | 149.95 | 123.36 |
| Whole call with logging on | 150.44 | 125.41 |
| All projections | 108.16 | 80.42 |
| Conversion inside projections | 34.04 | 5.18 |
| Other projection work | 74.12 | 75.24 |

Logging changed total time by +0.32% and +1.66%. Conversion took 33.91 to 34.31 ms per block with portable Rust and 5.13 to 5.23 ms with AVX2. The ratio of means was 6.57×. The remaining projection work includes the grouped multiply, allocation and output assembly. We used the separate whole-request comparison below to judge speed.

## Whole requests

The [first run](../benchmarks/q4-simd-requests-v1.jsonl) and [repeat](../benchmarks/q4-simd-requests-repeat-v1.jsonl) each ran ONNX Q4, the selective control and the AVX2 candidate. We reversed both engines and cases for the second half of each run. Three warmups preceded five timed calls per order. Each p95 is the maximum of ten samples. Warm times run from raw text through normalized 768-value vectors.

| Run | Method | Single median ms | Single p95 ms | Batch mean ms | Batch p95 ms | Vectors/s in batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | ONNX Q4 | 32.93 | 35.16 | 145.41 | 150.53 | 27.51 |
| First | Selective | 24.43 | 26.41 | 155.68 | 164.64 | 25.69 |
| First | Selective with AVX2 conversion | 20.51 | 22.29 | 126.00 | 128.17 | 31.75 |
| Repeat | ONNX Q4 | 33.83 | 35.25 | 145.42 | 152.46 | 27.51 |
| Repeat | Selective | 24.22 | 27.59 | 155.25 | 159.60 | 25.77 |
| Repeat | Selective with AVX2 conversion | 21.67 | 23.21 | 126.50 | 133.20 | 31.62 |

Against the selective control, AVX2 saved 17.6% and 20.4% of batch time in the first two orders and 19.7% and 17.3% in the repeat. Both predictions passed. At the measured ONNX speeds we need about 116.33 ms per batch. Even eliminating the remaining 5.18 ms of conversion would leave a gap.

Opening a model took 1.07 to 1.16 seconds with local files. Skadi packed the 146 backbone projections in 16.44 to 28.76 ms, adding 97.78 MiB. These one-time costs are outside warm timings. Both Rust paths use the same packed weights and tile sizes.

## What matched

The [arithmetic audit](../benchmarks/q4-simd-arithmetic-v1.jsonl) checked every activation integer, sum and scale bit against the portable path for one 16-token query and four 32-token queries. Both the audited path and the timing path returned exactly the same embedding bits as the selective control. Across the short texts the lowest cosine with ONNX Q4 was 0.999943 rounded to six places.

The [fixture checks](../benchmarks/q4-simd-inputs-v1.jsonl) also matched the selective control bit for bit. A 16-token code request and 32-token text request each matched their individual result in both batch orders. The mixed request kept 820 tokens including 266 image, 480 video and 49 audio rows. The Q4 vision and audio encoders were unchanged.

## English retrieval

We repeated the [English pilot](q4-retrieval.md) with AVX2 conversion on 30 December 2026. ONNX Q4 reproduced its saved scores. The [Rust comparison](../src/cpu/weights/lookup/requests.rs) used the same packed weights and selective GELU for both conversion paths. Token IDs and all 768 embedding values matched bit for bit on all 32 queries and 160 targets. The longest input had 695 tokens.

All 128 ranking rows matched the [earlier results](../benchmarks/q4-columns-english-v1.jsonl) byte for byte. The [run record](../benchmarks/q4-simd-english-v1.jsonl) stores the setup, IDs and checksum of those rows after the header. With both fresh targets and the existing ONNX index, Recall@10 matched ONNX Q4 at every dimension. At 768 dimensions nDCG@10 was 0.961308 against 0.959142 for ONNX. The difference comes from one query. At 512, 256 and 128 dimensions nDCG@10 tied.

The pilot peaked at 792,356 KiB resident with one engine loaded at a time. This covers a small English sample. The candidate stays in tests while broader retrieval, media timing, llama.cpp and the [required confidence bounds](benchmarks.md#what-counts-as-a-win) remain open.

## Repeat the checks

Use the [same hardware and setup as the attention trial](q4-attention.md#repeat-the-checks). Set `EG2_MODEL_DIR` and `ORT_DYLIB_PATH`. Adjust worker counts for the host. The arithmetic output identifies whether AVX2 ran.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in conversion_profile simd_arithmetic simd_requests simd_profile simd_inputs simd_requests; do
  cargo test --locked --release -j 2 --features cpu,onnx --lib "q4_$step" -- --ignored --nocapture || break
done
```

We ran one job at a time on four Ryzen 7 5700U threads. Peak resident memory reached 846,216 KiB for the arithmetic audit, 717,384 KiB for the first timing run and 1,257,516 KiB for the mixed and unequal checks.

For retrieval, follow the [pilot setup](q4-retrieval.md#check-the-result) and set `EG2_DATA_DIR` too. The test compares each embedding before scoring. The replay checks the new ranks against the archived grouped run.

```sh
cargo test --release --locked -j 2 --features cpu,retrieval --lib q4_simd_retrieval \
  -- --ignored --nocapture > pilot.log
grep -E '^\{.*"(task|query)":' pilot.log > pilot.jsonl
cargo run --locked --example q4_retrieval -- pilot.jsonl benchmarks/q4-columns-english-v1.jsonl
```

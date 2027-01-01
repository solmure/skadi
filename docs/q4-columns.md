# Eight output columns at a time for Q4

The grouped layout reduced median latency for one 16-token query below ONNX Runtime in two small Ryzen runs. ONNX still led the four-query batch. The [1.25× speed target](benchmarks.md#what-counts-as-a-win) and retrieval checks remain open. Keep this kernel in tests.

## Whole requests

The [first comparison](../benchmarks/q4-columns-requests-v1.jsonl) used the same pinned EmbeddingGemma 2 Q4 files throughout. Direct and grouped both quantize activations per 32 inputs. Panels are the current native path.

| Q4 method | One 16-token query, median ms | p95 ms | Four 32-token queries, mean ms | p95 ms | Batch vectors/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 32.38 | 33.72 | 143.35 | 145.95 | 27.90 |
| Skadi panels | 51.91 | 53.34 | 269.95 | 276.73 | 14.82 |
| Direct W4A8 | 34.65 | 37.43 | 258.15 | 264.78 | 15.49 |
| Grouped W4A8 | 27.89 | 29.57 | 187.29 | 193.97 | 21.36 |

We [repeated the comparison](../benchmarks/q4-columns-repeat-v1.jsonl) after sharing the packing helper between the [request test](../src/cpu/weights/lookup/requests.rs) and the profiler.

| Q4 method | One 16-token query, median ms | p95 ms | Four 32-token queries, mean ms | p95 ms | Batch vectors/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 32.93 | 33.32 | 145.53 | 155.13 | 27.48 |
| Skadi panels | 57.31 | 61.13 | 275.63 | 284.82 | 14.51 |
| Direct W4A8 | 34.42 | 35.90 | 260.08 | 265.17 | 15.38 |
| Grouped W4A8 | 29.01 | 36.59 | 189.18 | 197.43 | 21.14 |

The single-query median speedups against ONNX were 1.16× and 1.14×. The lead held in both engine orders each time. The repeat had a slower p95 than ONNX. With ten calls per case the slowest call sets p95. These are diagnostics. We have no confidence bounds or llama.cpp comparison.

Each run used one process with one engine loaded at a time. We ran ONNX, panels, direct and grouped, then reversed the engines and cases. Each block included three warmups followed by five calls from text to normalized vectors. Opening took 1.07 to 1.17 seconds with the file cache in place. Packing 146 matrices added 97.78 MiB and took 17.54 to 28.47 ms in the text comparisons. The test keeps the original weights too. Packing and opening are outside warm timings.

## What matched

The two W4A8 layouts returned identical 768-value vectors on the five text inputs, the unequal batch and the mixed fixture. All were finite and normalized. The lowest text cosine against ONNX Q4 was 0.999943 rounded to six places. The largest coordinate difference was 0.001262.

In the [fixture checks](../benchmarks/q4-columns-inputs-v1.jsonl), the 16-token code and 32-token text inputs gave the same vectors alone and in both batch orders. The mixed request preserved 820 tokens including 266 image, 480 video and 49 audio rows. Its cosine against native Q4 was 0.999973. The vision and audio encoders kept their existing Q4 paths. We measured no media speed here.

Grouping columns preserved the [direct W4A8 arithmetic](q4-w4a8.md). Changing activations from FP32 to INT8 still affects the vectors. In the [English retrieval pilot](q4-retrieval.md), some lower ranks changed while the first result and Recall@10 matched ONNX Q4 throughout.

## How much time did the layout save?

The [batch profile](../benchmarks/q4-columns-profile-v1.jsonl) used all 146 backbone projections on four 32-token queries. The projection saving was 73.65 ms on average. This includes activation conversion. The three shapes with 512 outputs fell from 83.35 to 54.86 ms combined. All eight shapes improved.

| Inputs × outputs | Calls | Direct ms | Grouped ms |
| --- | ---: | ---: | ---: |
| 512 × 512 | 48 | 22.04 | 14.52 |
| 1024 × 512 | 20 | 16.10 | 10.42 |
| 2048 × 512 | 28 | 45.21 | 29.92 |
| 512 × 768 | 1 | 0.58 | 0.35 |
| 512 × 2048 | 20 | 26.16 | 14.87 |
| 512 × 3072 | 4 | 7.60 | 4.19 |
| 512 × 4096 | 24 | 60.28 | 32.65 |
| 512 × 12288 | 1 | 7.49 | 4.89 |
| Total | 146 | 185.46 | 111.80 |

We alternated the methods in four blocks after warmup. Each block included three calls per method with logging and three without. Grouped projection time was lower in all four blocks. The [profiler](../src/cpu/weights/profile.rs) changed mean call time by +0.89% for direct and +1.15% for grouped. Both stayed within the 5% diagnostic bound. Outputs matched with logging on and off.

Grouped requests spent 75.08 ms outside projections. The two gate intervals together took 40.41 ms, including activation functions, multiplication and moving data. The attention interval took 27.45 ms. At the ONNX speed from the first text comparison the batch target is 114.68 ms. Even halving the gate intervals alone would leave more than 50 ms to save.

## Isolated projections

We started with the [same 38 matrices](q4-w4a8.md#projection-tests), synthetic activations and four workers. Each entry is the median of four full passes, including allocation, conversion and output assembly. The last column gives the median of per-pass sums for activation conversion alone.

| Rows | Order within shape | Panels ms | Direct ms | Grouped ms | Conversion ms, direct / grouped |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | First | 12.98 | 6.02 | 4.38 | 0.68 / 0.70 |
| 16 | Reversed | 14.12 | 5.92 | 3.75 | 0.68 / 0.66 |
| 128 | First | 54.88 | 46.56 | 25.02 | 4.28 / 4.14 |
| 128 | Reversed | 56.70 | 45.44 | 26.05 | 4.20 / 4.18 |

The [first](../benchmarks/q4-columns-v1.jsonl) and [reversed](../benchmarks/q4-columns-order-v1.jsonl) checks both favored grouped columns at both sizes. We reversed method order on alternate passes and swapped the two W4A8 paths for the last pair. Before timing, all 9,105,408 output values matched the direct layout exactly in each run. Opening and verifying the backbone took about 206 ms. Packing the sample added 28.03 MiB and took 9.13 to 9.83 ms.

## Why the layout works

[QServe, MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) arranges weights and metadata in the order a GPU kernel needs them. We adapted that idea to AVX2. The [original direct kernel](../src/cpu/weights/w4a8/avx2.rs) splits one output across several lanes, then combines the lanes. The [new Rust layout](../src/cpu/weights/w4a8/columns.rs) groups eight adjacent output columns with their scales and zero points. Each 32-bit lane finishes one output independently.

The [AVX2 kernel](../src/cpu/weights/w4a8/columns/avx2.rs) reads four bytes per column for each eight input values. The first four weights occupy the low nibbles and the next four the high nibbles. Four rows reuse each decoded weight vector. The largest possible magnitude before widening is 8 × 2 × 15 × 128 = 30,720 per signed 16-bit lane. We widen to 32 bits before combining the last pair and applying the zero-point correction. Activation scaling, block order and FP32 accumulation are unchanged.

Tests cover signed extremes up to ±61,440 after widening, all packed byte values, asymmetric zero points and every combination of one to seven rows and one to fifteen columns. The portable implementation and AVX2 agreed with the original scalar reference. We ran on x86-64 only.

## How to repeat it

We ran on 29 December 2026 with Linux x86-64, Rust 1.100.1, ONNX Runtime 1.32.0 and a working tree based on `2bfa09f`. The Ryzen 7 5700U was on AC power with the powersave governor. We used four CPU workers without explicit affinity, two build jobs and one test worker. Each inference test had a 4,000,000 KiB address space limit. Process peaks were about 255 MiB for isolated projections, 700 MiB for the first text comparison, 669 MiB for profiling and 1,201 MiB for mixed inputs. Adjust for the host.

Use the [pinned Q4 files](cpu.md#model-files) under `EG2_MODEL_DIR`. Set `ORT_DYLIB_PATH` to the ONNX Runtime library for the text comparison. The mixed fixture needs the vision and audio encoders and the [fixture tools](suite.md). The kernel is compiled only in tests.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu,onnx --lib weights::
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_trial -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_order_check -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_requests -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_profile -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_inputs -- --ignored --nocapture
```

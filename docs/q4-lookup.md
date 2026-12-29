# FP32 lookup for Q4 projections

On 29 December 2026 we tested a [T-MAC](https://arxiv.org/pdf/2407.00088) idea on the Ryzen 7 5700U. Keep the existing panel path. The FP32 lookup passed the arithmetic checks and took longer on both workloads. No matrix shape beat panels in both run orders. The [prototype](../src/cpu/weights/lookup.rs) stays in tests.

## What we learned

| Input rows | Panel time | Lookup time including setup | Table setup | Lookup / panel |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 12.59 ms | 18.38 ms | 0.56 ms | 1.46× |
| 128 | 53.99 ms | 142.12 ms | 1.83 ms | 2.63× |

These are medians across four passes over 38 backbone projections. The inputs were synthetic activations and the weights came from the pinned EG2 Q4 graph. See the [original samples](../benchmarks/q4-lookup-v1.jsonl).

Wider outputs did spread table construction over more results, as [predicted](q4-research.md). With 512 input channels and 16 rows, setup fell from 1.55 ns per output at 512 columns to 0.07 ns at 12,288. But setup accounted for only 3.0% of total lookup time at 16 rows and 1.3% at 128. Even free setup would leave the prototype behind. We have no separate measurement of the cost of shuffles, reductions or memory traffic.

The packed copy for these matrices took 18.73 ms to build and added 28.03 MiB of block data. The largest activation table buffer was 2.03 MiB. Opening and verifying the backbone took 212.63 ms with the OS file cache left in place. These costs exclude tokenizer and media loading. No model weights were modified.

## Why we checked the order

At 16 rows, lookup beat panels on matrix 2 in all four passes. Four other matrices had the same dimensions, 1024 inputs and 512 outputs. Matrix 2 ran first in that group. In a [separate check](../benchmarks/q4-lookup-order-v1.jsonl) we reversed the matrix order within each shape. Matrix 26 now ran first and won across both order averages. Matrix 2 ran last and lost across both. The apparent advantage followed the position. This check cannot identify the underlying cause.

Across all 38 matrices the second run took 12.02 ms for panels and 18.71 ms for lookup. The 512 by 512 group changed winner depending on which method went first. We treat that shape as inconclusive.

## Arithmetic

The [paper](https://arxiv.org/pdf/2407.00088#page=7) describes using symmetry to store half the table. We built eight FP32 entries for each group of four activations. Each entry is the sum of selected values minus half the group sum. The complementary mask gives the opposite sign. One AVX2 permutation selects values for eight output channels. We use four masks per group, one per bit of the unsigned weight.

Combining the four planes with factors 1, 2, 4 and 8 centers the weights at 7.5. For each block of 32, we add `(7.5 - zero_point) × sum(inputs)` and multiply by the original scale. This preserves the quantizer and changes the order of FP32 operations. We tested [byte lookup](q4-byte.md) separately because it changes table precision.

The exhaustive check recovered all 65,536 possible groups of four Q4 weights. An initial AVX2 sign bug failed the small matrix check. Masking the flag before moving it into the sign position fixed it. Both scalar and AVX2 lookup then matched panels exactly on the small cases, including extreme nibbles, asymmetric zero points and a partial tile.

On the pinned matrices we compared the scalar lookup with AVX2 on the first input row of each matrix and checked all 9,105,408 AVX2 output values against panels before timing. The largest relative L2 error was 3.40 × 10⁻⁷ and the largest peak-relative error was 7.61 × 10⁻⁷. Both passed the 10⁻⁵ diagnostic limit. The largest absolute difference was 0.0000477. These are projection checks only. We skipped end-to-end and retrieval runs because the candidate failed the speed test.

We repeated both checks after switching to fixed-size Rust slices in the packing and lookup loops. The error metrics were identical. Packing took 9.71 ms in that validation run. Lookup remained slower in all complete passes. We kept the original samples for the comparison above.

## Timings by shape

K is input width and N is output width. Each pass sums the times of all matrices of that shape. We report the median across passes and divide by rows × N × matrix count for per-value times. The final column divides total lookup time by total panel time for the two panel-first passes and then for the two lookup-first passes. Ratios below one favor lookup.

| Rows | K × N | Count | Panel ms | Lookup ms | Panel ns/value | Lookup ns/value | Setup ns/value | Ratios by order |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 512 × 512 | 12 | 1.003 | 1.684 | 10.20 | 17.13 | 1.550 | 0.97 / 1.70 |
| 16 | 512 × 768 | 1 | 0.158 | 0.198 | 12.86 | 16.09 | 1.009 | 1.44 / 1.06 |
| 16 | 512 × 2048 | 5 | 1.462 | 2.391 | 8.93 | 14.59 | 0.345 | 1.70 / 1.62 |
| 16 | 512 × 3072 | 1 | 0.454 | 0.711 | 9.25 | 14.46 | 0.232 | 1.70 / 1.41 |
| 16 | 512 × 4096 | 6 | 3.426 | 5.680 | 8.71 | 14.44 | 0.196 | 1.67 / 1.34 |
| 16 | 512 × 12288 | 1 | 1.980 | 2.963 | 10.07 | 15.07 | 0.070 | 1.38 / 1.48 |
| 16 | 1024 × 512 | 5 | 0.986 | 1.252 | 24.07 | 30.55 | 1.987 | 1.32 / 1.26 |
| 16 | 2048 × 512 | 7 | 2.182 | 3.371 | 38.05 | 58.79 | 2.687 | 1.47 / 1.61 |
| 128 | 512 × 512 | 12 | 3.868 | 11.349 | 4.92 | 14.43 | 0.521 | 2.78 / 2.98 |
| 128 | 512 × 768 | 1 | 0.572 | 1.436 | 5.82 | 14.61 | 0.265 | 2.54 / 2.52 |
| 128 | 512 × 2048 | 5 | 6.045 | 18.722 | 4.61 | 14.28 | 0.125 | 3.24 / 3.09 |
| 128 | 512 × 3072 | 1 | 1.852 | 5.730 | 4.71 | 14.57 | 0.082 | 3.10 / 3.02 |
| 128 | 512 × 4096 | 6 | 15.176 | 45.348 | 4.82 | 14.42 | 0.069 | 2.95 / 3.01 |
| 128 | 512 × 12288 | 1 | 12.225 | 23.537 | 7.77 | 14.96 | 0.024 | 1.89 / 1.99 |
| 128 | 1024 × 512 | 5 | 3.910 | 9.371 | 11.93 | 28.60 | 0.838 | 2.33 / 2.50 |
| 128 | 2048 × 512 | 7 | 10.018 | 26.486 | 21.84 | 57.73 | 1.469 | 2.84 / 2.28 |

## How to repeat it

Use the [pinned Q4 backbone](cpu.md#model-files) and the [Rust study](../src/cpu/weights/lookup/study.rs). This run used Linux x86-64, Rust 1.100.1, AC power, the powersave governor and four threads without explicit affinity. We used two build jobs, one test worker and a 4,000,000 KiB process address space limit for inference. The working tree was based on `2bfa09f` with the 256-row cutoff. Adjust resources for the host.

```sh
export EG2_MODEL_DIR=/path/to/embeddinggemma-2-ONNX
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu --lib weights::lookup
cargo test --release --locked -j 2 --features cpu --lib q4_lookup_trial -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu --lib q4_lookup_order_check -- --ignored --nocapture
```

Each run checks outputs once, then alternates which path goes first in four pairs of passes. Both paths use the same deterministic input prefix for a given shape and include allocating, writing and releasing outputs. Lookup includes table construction on every call. It splits work over input rows while panels split work over output channels. The comparison measures these implementations together with their scheduling choices. Check the `avx2` field in the output. Other CPUs can use the scalar fallback.

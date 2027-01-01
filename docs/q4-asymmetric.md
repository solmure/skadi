# Asymmetric INT8 activations with the Q4 backbone

On 31 December 2026 asymmetric scaling passed all four [development checks](q4-research.md#asymmetric-activation-ranges). It cut mean cosine distance by **47.28% to 57.67%** at 768 and 256 dimensions. All 32 individual comparisons improved. The next question is how much the extra correction costs in the integer kernel.

The [code retrieval miss](q4-code.md) remains open. We kept retrieval data out of this study. The default engine is unchanged.

## What changed

We borrowed the [range comparison from SpinQuant](research.md#activation-ranges). The [Rust probe](../src/cpu/weights/lookup/rounding.rs) kept the Q4 weights and FP32 panel multiply fixed for all 146 projections. The reference used unrounded activations. The symmetric control used the existing signed INT8 conversion for each block of 32 values. Both controls matched the original implementations bit for bit on all eight inputs. Rerunning the [earlier study](q4-rounding.md) also reproduced all 80 rows of distances.

The [asymmetric conversion](../src/cpu/weights/lookup/rounding/asymmetric.rs) includes zero in the block range. The step is the span divided by 255. We round the negative minimum divided by the step to get the zero point. We round each value divided by the step before adding the zero point, then clamp to 0 through 255. Both rounds use ties to even. Subtracting the zero point and multiplying by the step restores FP32 values. All-zero blocks stay zero.

## Results

Each comparison used the same input IDs and finite, normalized outputs. We normalized each prefix again in FP64. The table shows mean cosine distance from the unrounded Q4 reference in millionths. We compared the means across four inputs at each length. The cutoff was 25% less error at both lengths for 768 and 256 dimensions.

| Tokens | Dimensions | Symmetric | Asymmetric | Less error |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 768 | 63.79 | 28.42 | 55.44% |
| 16 | 512 | 62.57 | 27.08 | 56.72% |
| 16 | 256 | 55.36 | 23.43 | 57.67% |
| 16 | 128 | 37.82 | 15.61 | 58.73% |
| 32 | 768 | 50.58 | 26.67 | 47.28% |
| 32 | 512 | 48.69 | 25.73 | 47.16% |
| 32 | 256 | 44.74 | 23.45 | 47.58% |
| 32 | 128 | 32.23 | 16.62 | 48.44% |

Here is the reduction for each [development input](../benchmarks/short_text.rs). The smallest gain was 24.8% for the train query at 32 tokens and 256 dimensions. The cutoff applies to the mean.

| Tokens | Input | 768 | 512 | 256 | 128 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 1 Train | 52.1% | 54.0% | 56.0% | 49.9% |
| 16 | 2 Garden | 65.5% | 65.4% | 67.3% | 66.3% |
| 16 | 3 Library | 50.8% | 52.7% | 48.3% | 48.6% |
| 16 | 4 Sorting | 54.7% | 56.1% | 58.9% | 64.7% |
| 32 | 1 Train | 26.8% | 29.1% | 24.8% | 32.4% |
| 32 | 2 Garden | 55.2% | 55.4% | 59.9% | 64.4% |
| 32 | 3 Library | 56.5% | 55.9% | 49.9% | 44.4% |
| 32 | 4 Sorting | 47.9% | 46.2% | 50.0% | 43.6% |

## Cost

These are mean milliseconds per request from the [saved measurements](../benchmarks/q4-asymmetric-v1.jsonl). Conversion includes restoring FP32 for the panels. The symmetric control also builds tiles and sums. The asymmetric probe restores each block directly. We ran one pass in fixed order. These times cannot tell us which integer kernel will be faster.

| Tokens | Activations | Conversion | Panels | Whole request |
| ---: | --- | ---: | ---: | ---: |
| 16 | Unrounded | 0 | 42.70 | 54.29 |
| 16 | Symmetric | 5.60 | 42.90 | 59.88 |
| 16 | Asymmetric | 5.25 | 42.13 | 58.48 |
| 32 | Unrounded | 0 | 59.57 | 79.34 |
| 32 | Symmetric | 10.60 | 59.07 | 89.13 |
| 32 | Asymmetric | 10.08 | 58.70 | 88.13 |

For the [AVX2 kernel](../src/cpu/weights/w4a8/columns/avx2.rs), store activation codes as signed bytes `a = code - 128`. Let `d = activation_zero - 128`, `w` be the Q4 codes and `z` the weight zero point. Each block needs

```text
sum(a * w) - z * sum(a) - d * sum(w - z)
```

Only the last term is new. We can compute the weight sum once while packing. A separate signed 16-bit sum for each of the 4,272,128 packed blocks would add 8.15 MiB to the [existing 97.78 MiB](q4-paired.md). Instead, the weight zero point and centered sum fit together in the current 32 bits. The sum stays within ±480. The activation sum stays within ±4096 and fits beside the activation offset in another 32 bits. A portable test checked five blocks across all 4,096 pairs of zero points. All 20,480 integer results matched direct multiplication.

The [paired correction experiment](q4-correction.md) stayed within the earlier 1.46 ms allowance. Min-max conversion also has to fit.

## Repeat the check

Replay the saved rows without model files.

```sh
cargo run --locked --release --example q4_rounding -- benchmarks/q4-asymmetric-v1.jsonl
```

For a fresh run set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). The retrieval feature enables the existing controls. The experiment uses no ONNX session.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --locked --release -j 2 --features cpu,retrieval --lib q4_asymmetric_ranges \
  -- --ignored --nocapture > asymmetric.log
grep -o '{.*}' asymmetric.log > asymmetric.jsonl
cargo run --locked --release --example q4_rounding -- asymmetric.jsonl
```

We used a Ryzen 7 5700U on AC power, Linux x86-64 and Rust 1.100.1 on a working tree based on `38e947c`. The Q4 backbone and tokenizer matched the pinned hashes. Vision and audio stayed unloaded. Opening took 1.25 seconds. We ran one input at a time on four threads with a 4,000,000 KiB address space limit. Peak resident memory was 577,648 KiB. Adjust the limits to the host.

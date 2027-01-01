# Full asymmetric INT8 conversion on the Q4 backbone

On 1 January 2027 we stopped this version. It reduced mean cosine distance by **48.76% to 52.09%** at the two target dimensions. A batch took **1.752 ms longer** with the symmetric control first and **2.147 ms longer** with asymmetric conversion first. Both exceeded the [1.46 ms allowance](q4-research.md#full-asymmetric-conversion).

The default engine is unchanged. This was a development test on eight short text inputs. It leaves the [code retrieval miss](q4-code.md) open. We ran no retrieval tasks or comparisons against ONNX Runtime.

## What we compared

We combined the [range study](q4-asymmetric.md) with the [paired correction](q4-correction.md). The three integer paths used the same Q4 weights, selective GELU, strided attention and four-row tiles.

- **Control** uses the original symmetric INT8 conversion and one correction.
- **Paired** keeps those same bytes and adds a second correction with a zero activation offset.
- **Min-max** includes zero in the range of each block of 32 activations. It uses all 256 codes and the actual activation offset with the paired correction.

The [converter](../src/cpu/weights/w4a8/conversion/minmax.rs) rounds each scaled value to nearest even before adding the offset. Shifting by 128 lets the existing kernel read signed bytes. AVX2 packs with saturation. The [portable calculation](../src/cpu/weights/lookup/rounding/asymmetric.rs) also handles zero and extreme ranges on the AVX2 path. The weight format stays fixed.

The [Rust study](../src/cpu/weights/lookup/requests/correction/minmax.rs) checked the codes, offsets, sums and scale bits against the portable calculation. It compared every integer dot with [direct centered multiplication](../src/cpu/weights/w4a8/columns/correction.rs) across all 146 projections on each individual input and one batch. Those checks passed. The scalar and AVX2 converters also agreed on ties, both signs, zero blocks, extreme ranges and partial tiles.

These comparisons start from the same FP32 inputs to each projection. The [selective GELU rule](q4-selective.md) was designed around symmetric rounding. A [separate gate check](q4-gaps.md) found that it changed some asymmetric codes and scales relative to scalar GELU.

## Embedding accuracy

For each of the [four development strings](../benchmarks/short_text.rs) at each length, we checked identical token IDs and finite normalized outputs. The paired control matched the original integer control bit for bit. We measured cosine distance to the original Skadi Q4 panels with unrounded activations. We normalized each prefix independently and compared the means across the four inputs. The cutoff was 25% less error at 768 and 256 dimensions for both lengths.

| Tokens | Dimensions | Symmetric distance in millionths | Min-max distance in millionths | Less error |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 768 | 58.20 | 28.28 | 51.41% |
| 16 | 512 | 56.72 | 27.42 | 51.66% |
| 16 | 256 | 50.38 | 25.81 | 48.76% |
| 16 | 128 | 35.62 | 17.78 | 50.08% |
| 32 | 768 | 48.87 | 23.70 | 51.51% |
| 32 | 512 | 46.34 | 22.67 | 51.09% |
| 32 | 256 | 42.20 | 20.21 | 52.09% |
| 32 | 128 | 29.76 | 13.32 | 55.25% |

All 32 [individual comparisons](../benchmarks/q4-minmax-accuracy-v1.jsonl) improved. The smallest gain was 23.0% for the 16-token library query at 128 dimensions. These distances measure agreement with our reference. They do not tell us whether the same documents will rank in the top ten.

## Timing

We used four 32-token queries per batch and 768 output dimensions. The [timing records](../benchmarks/q4-minmax-profile-v1.jsonl) cover four blocks with three warmups and three measured calls per method per block. We reversed the order on even blocks. Each timed output matched its untimed reference exactly. Profiling stayed on for all three methods. Paired always ran in the middle, so we cannot separate its position from its timing.

Each row gives mean milliseconds over six measured batches. The whole batch runs from text to normalized vectors. Conversion is included in projections. The last column was the decision metric.

| First method | Method | Conversion | Remaining projection work | Outside projections | Whole batch |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | Control | 4.948 | 75.107 | 32.492 | 112.548 |
| Control | Paired | 4.909 | 71.848 | 31.603 | 108.359 |
| Control | Min-max | 5.461 | 75.231 | 33.608 | 114.300 |
| Min-max | Control | 4.866 | 74.157 | 31.532 | 110.555 |
| Min-max | Paired | 4.908 | 71.387 | 31.874 | 108.169 |
| Min-max | Min-max | 5.453 | 74.329 | 32.920 | 112.702 |

Across both orders, the mean extra 1.950 ms breaks down into 0.550 ms for conversion, 0.148 ms for other projection work and 1.252 ms outside projections. The last part was higher in all four blocks. The timers do not isolate gates, attention, allocation or scheduling within that difference. Even eliminating all extra conversion time would leave the slower order above the allowance.

Each layout still used 102,531,072 bytes of packed weights and 160 bytes per activation tile. The two paired methods shared one layout. Opening took 1.206 seconds in the accuracy study and 1.210 seconds for timing. Packing the control took 31.99 and 31.46 ms. The paired layout took 33.24 and 32.90 ms. The control was packed first in each run. Opening and packing were outside the batch timer.

## Repeat the study

Replay the two saved files without a model.

```sh
cargo run --locked --release --example q4_minmax
```

For a fresh run set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). The retrieval feature provides the shared reference helpers. These tests load only the Q4 backbone and tokenizer. Vision and audio stay unloaded.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for study in accuracy profile
do
  cargo test --locked --release -j 1 --features cpu,retrieval --lib "q4_minmax_$study" \
    -- --ignored --nocapture > "$study.log" || exit 1
  grep -o '{.*}' "$study.log" > "$study.jsonl"
done
cargo run --locked --release --example q4_minmax -- accuracy.jsonl profile.jsonl
```

We ran on a Ryzen 7 5700U with AVX2 on Linux x86-64, AC power and Rust 1.100.1. The working tree was based on `38e947c`. The tokenizer and Q4 files matched their pinned hashes. We used four inference threads and one request or batch at a time with a 4,000,000 KiB address space limit. Peak resident memory was 778,184 KiB for accuracy and 784,952 KiB for timing. We used two build jobs for dependencies and one for the checks. Adjust these limits to each host.

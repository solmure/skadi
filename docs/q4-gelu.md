# Vector GELU on the Ryzen CPU

On 30 December 2026 we changed one part of the [grouped W4A8 experiment](q4-columns.md). Both backbone gates used a vector approximation for the tanh inside GELU. The candidate beat our [5% batch prediction](q4-research.md#vector-gelu) in both orders. It also changed embedding values. This code stays in tests.

## Warm requests

The [short text comparison](../benchmarks/q4-gelu-requests-v1.jsonl) ran from raw text to normalized 768-value vectors. The single query had 16 tokens. The batch had four 32-token queries.

| Q4 method | Single median ms | Single p95 ms | Batch mean ms | Batch p95 ms | Vectors/s in batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 32.24 | 32.98 | 141.72 | 146.05 | 28.23 |
| Grouped W4A8 | 28.14 | 36.23 | 181.51 | 186.18 | 22.04 |
| Grouped W4A8 with vector GELU | 24.34 | 29.86 | 152.90 | 163.35 | 26.16 |

We ran ONNX, grouped and vector GELU, then reversed both engine and case order. Each case had three warmups followed by five measured calls per order. Each p95 is the slowest of ten samples.

| Order | Grouped batch ms | Vector batch ms | Time saved | Single speed relative to ONNX |
| --- | ---: | ---: | ---: | ---: |
| ONNX first | 182.05 | 154.18 | 15.3% | 1.35× |
| ONNX last | 180.98 | 151.61 | 16.2% | 1.31× |

The combined single median implies 1.32× the speed of ONNX on this input. ONNX still led the batch by 11.18 ms. At its measured throughput the 1.25× batch target would require 113.37 ms, another 39.53 ms off the candidate. We need the [formal comparison](benchmarks.md) before claiming a win.

## What changed

The [gate profile](q4-gates.md) found 36.01 ms of GELU work in separate passes. We kept the fused multiplication, row compaction and all 146 grouped projections. The [Rust kernel](../src/cpu/backbone/gates/vector.rs) evaluates eight values together when the CPU has AVX2 and FMA. The portable path uses the same arithmetic.

We took the idea of handling the central region and tails separately from [Powerformer, ACL 2025](research.md#gate-activation). Skadi keeps EG2's cubic argument z. When |z| is at most 10, we compute exp(−2|z|) by separating a power of two and approximating the remaining exponential over a short interval with a seventh-degree polynomial. We reconstruct tanh and restore the sign. Other lanes use the original scalar GELU. All timings include this fallback. We haven't reproduced the paper's algorithm.

## Arithmetic checks

The [audit](../src/cpu/backbone/gates/audit.rs) evaluated the two methods on the same inputs from the original grouped batch. Only the original results entered the next layer. This isolates the immediate change in each gate. The portable and SIMD paths agreed bit for bit on these inputs.

| All 24 layers | Feed-forward | Per-layer input |
| --- | ---: | ---: |
| Values | 6,291,456 | 1,572,864 |
| Scalar fallback lanes | 46 | 2,282 |
| Maximum GELU error | 2.38e−7 | 2.38e−7 |
| Relative L2 error in GELU | 5.61e−8 | 2.65e−8 |
| Maximum error after multiplication | 4.77e−7 | 1.53e−5 |
| Relative L2 error after multiplication | 4.58e−8 | 1.79e−8 |
| Changed INT8 values | 9 | 1 |
| Changed block scales | 50,941 of 196,608 | 6,139 of 49,152 |

The 0.000001 limit applies to GELU before multiplication. Large factors can amplify the difference. The quantizer uses the largest absolute value in each group of 32, so even small changes can alter the scale. In a separate end-to-end pass the lowest cosine against the grouped control was 0.999930 across these four inputs. The largest coordinate difference was 0.001492. This is why we checked rankings separately.

The [arithmetic results](../benchmarks/q4-gelu-arithmetic-v1.jsonl) also include a grid and boundary test with 1,048,824 inputs. We checked signed zero, extreme finite values, floats on both sides of all exponent transitions and the scalar fallback threshold. Maximum GELU error was 2.38e−7. Portable and SIMD results agreed exactly. We also checked all eight possible remainder lengths. These are sampled errors. We have no bound for every FP32 input.

## Did rankings change?

We repeated the [32-query English pilot](q4-retrieval.md) with 160 targets and verified the archived ONNX scores and input token IDs. The [new ranks](../benchmarks/q4-gelu-english-v1.jsonl) and the [original grouped ranks](../benchmarks/q4-columns-english-v1.jsonl) use the same target order. Fresh means the candidate encoded both sides. Existing means it queried the ONNX Q4 target vectors recreated in this run.

| Dimensions | Recall@10 for all | ONNX nDCG@10 | Vector fresh | Vector existing | Changed top-ten sets vs ONNX, fresh / existing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 1.000000 | 0.959142 | 0.961308 | 0.959142 | 6 / 4 |
| 512 | 1.000000 | 0.976933 | 0.976933 | 0.976933 | 7 / 4 |
| 256 | 1.000000 | 0.976933 | 0.976933 | 0.976933 | 4 / 1 |
| 128 | 0.968750 | 0.918525 | 0.918525 | 0.918525 | 6 / 4 |

Every first result matched both controls. Two labeled targets changed rank.

- At 768 dimensions, query 24's target ranked fourth with ONNX and third with grouped W4A8 in both modes. With vector GELU it stayed third on the fresh index. On the existing index it slipped to fourth. Its cosine lead of 0.000628 over target 138 became a deficit of 0.000787. This accounts for the entire nDCG change.
- At 128 dimensions, query 15's target ranked 13th with ONNX. Grouped W4A8 ranked it 11th on fresh targets and 13th on existing ones. Vector GELU ranked it 13th and 14th. The target missed the top ten throughout.

The [paired bootstrap](benchmarks.md#handling-uncertainty) used 10,000 draws. At 768 dimensions the fresh nDCG difference against ONNX was +0.002166 with 5th and 95th percentiles of 0 and +0.006499. Existing-index nDCG matched ONNX. Against grouped W4A8 the existing-index difference was −0.002166 with percentiles of −0.006499 and 0. That interval crosses our −0.005 margin. All other score differences were zero. The internal comparison is inconclusive and this small pilot cannot establish general retrieval quality.

## Mixed and unequal inputs

The [fixture check](../benchmarks/q4-gelu-inputs-v1.jsonl) used the unchanged native Q4 vision and audio encoders. The mixed request kept 820 tokens with 266 image rows, 480 video rows and 49 audio rows. Its cosine against grouped W4A8 was 0.999971. The 16-token code and 32-token text inputs gave identical vectors alone and in both batch orders with the candidate. Their lowest cosine against grouped W4A8 was 0.999927. Media retrieval and timing remain open.

## Repeat the checks

Run the [Rust replay](../examples/q4_retrieval.rs) from the repository root. The first command compares with ONNX. Adding the original grouped file as a second argument compares matching index modes and checks that the ONNX rankings and target order agree.

```sh
cargo run --locked --example q4_retrieval -- benchmarks/q4-gelu-english-v1.jsonl
cargo run --locked --example q4_retrieval -- benchmarks/q4-gelu-english-v1.jsonl benchmarks/q4-columns-english-v1.jsonl
```

We used Linux x86-64 on a Ryzen 7 5700U, Rust 1.100.1, ONNX Runtime 1.32.0 and a working tree based on `38e947c`. The laptop ran on AC power with the powersave governor and no explicit affinity. The [request tests](../src/cpu/weights/lookup/requests.rs) load one engine at a time. Opening took 1.08 to 1.13 seconds with local files. Packing Q4 projections for Skadi added 97.78 MiB and took 17.15 to 32.16 ms. Both costs are outside warm timings.

Follow the [English pilot setup](q4-retrieval.md#check-the-result) for `EG2_MODEL_DIR`, `EG2_DATA_DIR` and `ORT_DYLIB_PATH`. The mixed test needs the [media tools](suite.md) and Q4 media weights. Adjust the worker counts for the host. After building, we limited each inference process to 4,000,000 KiB of address space. Peak resident memory ranged from 624,940 KiB for retrieval to 1,257,564 KiB for the mixed check.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu,retrieval --lib boundaries_and_grid -- --nocapture
for step in arithmetic requests retrieval inputs
do
    cargo test --release --locked -j 2 --features cpu,retrieval --lib "q4_gelu_$step" -- --ignored --nocapture || break
done
```

The [follow-up trace](q4-gate-trace.md) found that changing either the scales or the integers alone moved query 24's target to fourth. The default CPU path still uses the original GELU.

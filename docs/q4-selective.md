# Selective GELU for the Q4 backbone

On 30 December 2026 we tested whether a few scalar calculations could keep the [vector GELU](q4-gelu.md) speed gain while restoring the grouped kernel's quantized activations. On the Ryzen 7 5700U, **3.18% of gate values needed scalar GELU** on both short workloads. All checked blocks and output embeddings matched the original grouped W4A8 path.

## Why these values matter

The [gate trace](q4-gate-trace.md) showed that changes to either scales or integers could move a retrieval result. Each block of 32 products shares a scale set by its largest absolute value. If we know that peak exactly, we only need to distinguish products that could round to different integers.

The [Rust experiment](../src/cpu/backbone/gates/select.rs) does three things.

1. Run vector GELU and multiply by the other gate input. Estimate an interval for the magnitude of each product.
2. Recompute every possible peak with scalar GELU. A value qualifies if its upper bound reaches the largest lower bound in the block. This includes ties. A zero multiplier gives an exact zero.
3. Divide both ends of each remaining interval by the corrected peak, multiply by 127 and round to the nearest integer with ties to even. If the integers differ, recompute that product with scalar GELU. Skip the division when the peak is zero.

The original converter still produces the INT8 blocks. Intermediate FP32 products can differ. The goal is to preserve the integers, sums and scales used by the next projection.

We used the [planned error allowance](q4-research.md#selective-gelu) with extra room for FP32 rounding. **This is an empirical assumption.** An error outside the interval could invalidate the selection. Keep the implementation in tests until we understand its limits across inputs and devices.

## Arithmetic checks

The [audit](../benchmarks/q4-selective-arithmetic-v1.jsonl) compared every scalar product with its interval and checked the [AVX2 selector](../src/cpu/backbone/gates/select/avx2.rs) against the portable implementation. It also compared each converted block with scalar GELU, including the sums used for zero-point correction. Both the audited run and a separate run without those checks returned embeddings identical bit for bit to the grouped control.

| Input | Values | Peak corrections | Rounding corrections | Existing scalar fallback | Overlap | Unique scalar values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One query of 16 tokens | 983,040 | 30,722 | 410 | 255 | 116 | 31,271 |
| Four queries of 32 tokens | 7,864,320 | 245,769 | 3,113 | 2,328 | 1,054 | 250,156 |

The vector kernel already uses scalar GELU for large arguments. Some of those values were selected again. We counted them once in the percentage and included both calculations in the timings. The batch had 245,760 blocks, so almost every peak correction was the one required maximum per block. Tests also cover zero blocks, signed zero, tiny products, tied peaks and half-integer boundaries.

## Whole requests

We [measured warm calls](../benchmarks/q4-selective-requests-v1.jsonl) from text to 768-value embeddings. All Skadi rows use the same grouped Q4 weights and 32-value activation blocks. The only change is how the two gates compute GELU.

| Method | Single median ms | Single p95 ms | Batch mean ms | Batch p95 ms | Batch vectors/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Q4 | 32.65 | 34.76 | 148.19 | 165.57 | 26.99 |
| Original grouped W4A8 | 27.72 | 29.83 | 183.04 | 187.79 | 21.85 |
| Vector GELU | 23.35 | 26.15 | 147.28 | 150.36 | 27.16 |
| Selective GELU | 23.43 | 25.36 | 155.07 | 157.99 | 25.80 |

We ran the methods in table order, then reversed both methods and workloads. Each order used three warmups and five measured calls per case. Each p95 is the slowest of ten calls. Model opening took 1.09 to 1.15 seconds with local files. Skadi packed all 146 projections separately in 17.21 to 29.27 ms, adding 97.78 MiB. Warm times include selection, correction and activation conversion.

| Order | Original batch ms | Selective batch ms | Time saved | Single speed relative to ONNX |
| --- | ---: | ---: | ---: | ---: |
| ONNX first | 184.10 | 154.83 | 15.9% | 1.35× |
| ONNX last | 181.98 | 155.30 | 14.7% | 1.45× |

Selective GELU cleared the 5% batch saving prediction in both orders. It cost 7.79 ms per batch over uncorrected vector GELU. For one short query the combined median was 1.39× as fast as ONNX. ONNX still led the batch by 6.88 ms. At its measured speed the 1.25× throughput goal requires 118.55 ms, another 36.52 ms off the corrected batch. This small run has no paired confidence bounds or llama.cpp comparison.

## Mixed and unequal inputs

The [mixed check](../benchmarks/q4-selective-inputs-v1.jsonl) kept 820 tokens, including 266 image, 480 video and 49 audio rows. The Q4 vision and audio encoders were unchanged. The corrected and original grouped paths returned equal vectors on this request and on the 16-token code and 32-token text requests. Each unequal input also matched its individual result in both batch orders. Media speed and retrieval remain open.

## English retrieval

We repeated the [ArguAna pilot](q4-retrieval.md) with the same 32 queries and 160 targets. ONNX Q4 reproduced its archived scores. For each input, the [comparison](../src/fixtures/retrieval/comparison.rs) checked the tokens and compared every embedding value bit for bit against the original grouped path. All 192 passed. The longest input had 695 tokens.

All 128 ranking rows matched the [grouped results](../benchmarks/q4-columns-english-v1.jsonl) byte for byte. The [run record](../benchmarks/q4-selective-english-v1.jsonl) stores the setup and a checksum of those rows after the header. With both fresh targets and the existing ONNX index, Recall@10 and the first result matched ONNX Q4 at all four dimensions. At 768 dimensions nDCG@10 was 0.961308 against 0.959142 for ONNX. The other three dimensions tied.

Query 24 explains the difference. Its target ranked third on both indexes with selective GELU. The uncorrected [vector path](q4-gelu.md#did-rankings-change) ranked it fourth on the existing index. This small pilot only establishes agreement with the grouped control on these inputs.

## Where the time went

We ran a separate [profile](../benchmarks/q4-selective-profile-v1.jsonl) of four 32-token requests. We kept both packed weight sets in memory and alternated methods across four blocks. Each method had three warmups with logging off and three with it on. Each block measured three calls per method and logging mode. We reversed the logging order halfway through. All output vectors agreed.

| Mean ms per batch | Original grouped | Selective |
| --- | ---: | ---: |
| Whole call without logging | 181.84 | 155.19 |
| Whole call with logging | 182.30 | 155.54 |
| All 146 projections | 108.36 | 111.03 |
| Both gate intervals | 40.12 | 9.57 |
| Attention interval | 26.72 | 27.62 |

Logging added 0.26% and 0.23% respectively. The intervals include all work between the surrounding projections. Attention includes preparing the heads. With selective GELU it took longer than both gates together in every block.

Even subtracting the entire attention interval leaves 126.02 to 130.18 ms across the four blocks. All four exceed the 118.55 ms goal. Holding other costs fixed, the [Rust replay](../examples/q4_budget.rs) estimates that projections would need to run 1.50× as fast. Halving attention time would bring that requirement down to 1.26×. These are estimates. The [follow-up measurement](q4-attention.md) separated preparation from the attention calculation.

## Repeat the checks

Follow the [pilot setup](q4-retrieval.md#check-the-result) for the pinned model, data and ONNX library. The mixed check also needs the [fixture tools](suite.md). Adjust the worker counts to the host. Run each check separately so the timing run has the CPU to itself.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in arithmetic requests inputs retrieval profile; do
  cargo test --release --locked -j 2 --lib --features cpu,retrieval "q4_selective_$step" -- --ignored --nocapture || break
done
```

Replay the archived timings and the identical grouped rankings without loading the model.

```sh
cargo run --locked --example q4_budget -- --selective
cargo run --locked --example q4_retrieval
```

We used the working tree based on `38e947c`, Rust 1.100.1 in release mode and ONNX Runtime 1.32.0 on Linux x86-64. The Ryzen ran on AC power with AVX2 and FMA, four inference threads and no core pinning. We ran one test at a time under a 4,000,000 KiB virtual memory limit. Peak resident memory reached 1,257,980 KiB during the input checks and 769,572 KiB during profiling.

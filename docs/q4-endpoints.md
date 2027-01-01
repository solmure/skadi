# Protecting both ends of the Q4 activation range

On 1 January 2027 both versions of our new selector matched scalar GELU after min-max quantization on all 245,760 gate blocks and all four development embeddings. The selector used scalar GELU for **6.312%** of the gate values, below the 7% limit.

The AVX2 version still missed the [timing limit](q4-research.md#avx2-min-max-selector). Its two gate intervals cost **1.712 ms and 1.883 ms more** than the old selector in the two run orders. Stop this version as a speed candidate. Keep it in tests as a reference for exact results on these inputs.

## Why change the selector?

Our [earlier check](q4-gaps.md) found that the symmetric selector changed every min-max embedding in the batch. It protected the largest absolute value in each block of 32. A smaller value of the opposite sign can set the other end of an asymmetric range. A tiny error there can change the scale for all 32 values.

The [portable selector](../src/cpu/backbone/gates/select/endpoints.rs) uses the same empirical error allowance as the [original selector](q4-selective.md) but keeps the sign of each product. We start with the same approximate GELU products and include zero in each range.

1. Find the smallest upper bound and the largest lower bound. Recompute any product that could set the minimum or maximum, including ties.
2. Use the corrected endpoints to get the exact block scale and zero point for the checked inputs.
3. Round both ends of each remaining product's interval. If the clamped codes differ, recompute that product with scalar GELU.

The [AVX2 implementation](../src/cpu/backbone/gates/select/endpoints/simd.rs) compares eight products at a time. Runtime detection keeps the portable fallback. Both selectors reuse the existing GELU approximation. The signed selection rule is our own extension of the [gate](research.md#gate-activation) and [range](research.md#activation-ranges) experiments.

## What matched

The untimed audit compared the old selector, new selector and scalar GELU on identical inputs at each gate. Every scalar product was inside its estimated interval. AVX2 matched the portable masks and repaired FP32 products bit for bit. The new selector matched every scalar scale, zero point, code and signed sum. The packed activations and integer dot products also passed the existing portable checks.

| Gate | Values | Endpoint repairs | Rounding repairs | Existing scalar fallback | Overlap | Unique scalar values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Feed-forward | 6,291,456 | 393,230 | 3,200 | 46 | 17 | 396,459 |
| Per-layer embedding | 1,572,864 | 98,307 | 423 | 2,280 | 1,072 | 99,938 |
| Total | 7,864,320 | 491,537 | 3,623 | 2,326 | 1,089 | 496,397 |

The old selector used scalar GELU for 250,083 unique values on those same inputs. It changed 33,862 block scales, seven codes and seven signed sums relative to scalar GELU. Zero points matched. These counts differ from the previous diagnostic because this time the new selector supplied the activations for later layers.

We also ran each method through the whole batch. The new selector matched all 3,072 normalized FP32 coordinates from scalar GELU. The old selector changed all 3,072 at the bit level. This checks four 32-token inputs on one CPU. The error allowance is empirical and retrieval quality remains open.

## How much time did it take?

All numbers below are mean milliseconds per batch with profiling enabled. Gate times include the work between adjacent projections, including feed-forward compaction. Conversion is separate from the remaining projection work. Whole batch time includes input preparation and normalization.

The [portable run](../benchmarks/q4-endpoints-v1.jsonl) used one warmup per method and three measured rounds with a different method first each time. These samples established the cost of the portable reference.

| Method | Feed-forward gate | Per-layer gate | Conversion | Other projection work | Whole batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar GELU | 30.888 | 8.216 | 5.388 | 72.722 | 140.897 |
| Old selector | 7.906 | 1.868 | 5.371 | 72.972 | 111.517 |
| Portable selector | 36.704 | 9.119 | 5.423 | 72.380 | 146.508 |

The [AVX2 run](../benchmarks/q4-endpoints-simd-v1.jsonl) alternated the old and new selectors over four blocks. Each method had three warmups and three measured calls per block. Each row below averages six measured calls. The paired Q4 layout, actual min-max conversion and strided attention stayed fixed.

| First method | Method | Both gates | Conversion | Other projection work | Whole batch |
| --- | --- | ---: | ---: | ---: | ---: |
| Old | Old | 9.478 | 5.223 | 73.925 | 112.188 |
| Old | AVX2 | 11.190 | 5.213 | 73.023 | 112.848 |
| AVX2 | Old | 9.382 | 5.112 | 71.917 | 109.017 |
| AVX2 | AVX2 | 11.265 | 5.193 | 72.875 | 112.450 |

The planning estimate was 11.23 ms for both gates. The decision used the change from the old selector in the same run. The extra gate cost exceeded the 1.46 ms allowance by 0.252 and 0.423 ms. Most of that cost came from the feed-forward gate. Whole batch time rose by 0.659 and 3.433 ms. These short runs do not establish a speed result against another engine.

## Repeat the checks

The [Rust replay](../examples/q4_endpoints.rs) reads both saved runs without loading a model.

```sh
cargo run --locked --example q4_endpoints
```

For new measurements set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). The [test harness](../src/cpu/weights/lookup/requests/correction/minmax/endpoints.rs) uses the retrieval feature for shared helpers. It opens no ONNX session and loads no retrieval data. The SIMD timing test requires AVX2 and FMA.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for study in selector simd
do
  cargo test --locked --release -j 2 --features cpu,retrieval --lib "q4_endpoint_$study" \
    -- --ignored --nocapture > "$study.log" || exit 1
  grep -o '{.*}' "$study.log" > "$study.jsonl"
done
cargo run --locked --example q4_endpoints -- selector.jsonl simd.jsonl
```

We used a Ryzen 7 5700U on AC power, Linux x86-64, the powersave governor and Rust 1.100.1 on a working tree based on `38e947c`. The Q4 backbone and tokenizer matched their pinned hashes. Vision and audio stayed unloaded. We used two build jobs, one test worker, four inference threads and one batch at a time under a 4,000,000 KiB address space limit. Adjust limits to the host.

Model opening took 1.22 s for the portable study and 1.24 s for AVX2. The shared harness packed both layouts. The control took 28.60 and 31.30 ms and the paired layout took 29.81 and 34.33 ms. Each used 102,531,072 bytes with 160 bytes per activation tile. Only the paired layout ran in these comparisons. Setup and the audit were outside the timers. Peak resident memory was 785,488 and 784,940 KiB respectively.

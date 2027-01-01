# Packing Q4 down inputs inside the feed-forward gate

On 1 January 2027 the fused path saved **1.406 and 1.552 ms** across the two operations. It missed the [whole batch requirement](q4-research.md#fused-feed-forward-conversion) in both orders. The slowdown disappeared in a separate check, so the effect on whole requests remains unclear. Keep fusion in tests. The default engine still uses panels.

## What we changed

The [selector](q4-endpoints.md) already knows the minimum, maximum and possible INT8 codes for each block. The separate path writes the products back, compacts them, then reads them again to prepare the down projection.

The [fused path](../src/cpu/backbone/gates/select/endpoints/fused.rs) keeps one row of approximate products in 8 KiB of worker scratch. It sends bytes, scales and corrections straight to the [four-row tiles](../src/cpu/weights/w4a8/conversion/fused.rs). This removes the compacted matrix pass and a second worker join. The per-layer gate, strided attention, Q4 weights and asymmetric INT8 quantization are unchanged.

The [AVX2 version](../src/cpu/backbone/gates/select/endpoints/simd.rs) packs the lower bound's code. If both bounds round to the same clamped code, every value in that interval shares it. Otherwise the selector has already recomputed the product with scalar GELU. We replace that byte and adjust the signed sum. Runtime detection requires AVX2 and FMA and leaves a portable fallback.

## What matched

The [portable audit](../benchmarks/q4-fused-portable-v1.jsonl) ran before we implemented AVX2 packing. Both versions used the same existing GELU approximation with runtime dispatch. The portable audit refers to selection and packing on this CPU.

- For each version we checked 196,608 blocks of 32 values across 24 layers. Every scalar product fell within its estimated bounds. Repair masks matched the separate selectors. Bytes, zero points, signed sums and scale bits matched both separate conversion and scalar GELU followed by min-max conversion.
- The complete tiles matched, including padding. Unit tests covered one, three, four and five rows, zero and one-sided blocks, signed extremes, tiny values, ties and half steps.
- All 3,072 normalized FP32 coordinates matched the scalar gate in the same Q4 path bit for bit. We repeated the vector check after each warmup and timed call.

These checks cover four short development strings. The error bounds are empirical. The [code retrieval miss](q4-code.md) remains open.

## First timing test

The [AVX2 run](../benchmarks/q4-fused-avx2-v1.jsonl) used a batch of four 32-token strings. We switched which method went first over four blocks. Each method got three warmups and three timed batches per block. Each row is a mean of six measured batches in milliseconds. We kept all samples.

| First | Method | Gate interval | Down input | Combined | Other projection work after conversion | Whole batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Separate | Separate | 8.866 | 2.111 | 10.977 | 71.212 | 109.773 |
| Separate | Fused | 0.046 | 9.525 | 9.571 | 72.702 | 110.362 |
| Fused | Separate | 9.081 | 2.108 | 11.188 | 71.685 | 111.429 |
| Fused | Fused | 0.047 | 9.589 | 9.636 | 73.477 | 112.012 |

The fused gate runs inside the down input timer. The combined interval includes allocation, packing, joins and any compaction. The other projection column covers all 146 projections with conversion removed. Whole batch time includes input preparation, attention, normalization and pooling. Differences use the raw nanoseconds.

Both orders cleared the 0.50 ms local target with unchanged storage. Whole batch time rose by 0.589 and 0.583 ms. Projection work after conversion rose by 1.491 and 1.793 ms. The first record only kept the total for those projections.

## Did the down projections take longer?

We [predicted](q4-research.md#down-projection-diagnostic) at least 0.59 ms of extra work in the 24 down projections in each order. The [diagnostic](../benchmarks/q4-fused-diagnostic-v1.jsonl) kept the same workload and separated those 24 durations using the existing timestamps. Each method ran with logging off and on, reversing logging order halfway through. Each mode had its own warmups and six measured batches per order. Times are means in milliseconds. Both projection columns exclude input conversion.

| First | Method | Batch without logging | Batch with logging | 24 down projections | Other 122 projections |
| --- | --- | ---: | ---: | ---: | ---: |
| Separate | Separate | 110.409 | 114.335 | 12.359 | 61.329 |
| Separate | Fused | 110.367 | 109.311 | 12.468 | 59.474 |
| Fused | Separate | 111.485 | 115.079 | 12.428 | 62.075 |
| Fused | Fused | 109.786 | 109.377 | 12.427 | 59.723 |

The down projections missed the prediction in both orders. The other 122 projections varied more. Logging changed the pooled means by +3.389% for separate and −0.665% for fused. Both were below the 5% limit in magnitude. With logging off, the batch penalty disappeared in both orders. The cause of the earlier difference remains open. We kept the original decision and the two trials separate.

## Setup and replay

We used Linux x86-64 on a Ryzen 7 5700U on AC power with the powersave governor, Rust 1.100.1 and a working tree based on `38e947c`. The tokenizer and Q4 backbone matched their pinned hashes. Vision and audio stayed unloaded. We used two build jobs, one test worker, four inference threads and one batch at a time with a 4,000,000 KiB address space limit for model runs.

| Study | Open (s) | Control pack (ms) | Paired pack (ms) | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: |
| Portable | 1.199 | 28.29 | 33.24 | 787,056 |
| AVX2 | 1.181 | 28.99 | 33.94 | 787,076 |
| Diagnostic | 1.200 | 30.92 | 31.61 | 787,120 |

Each layout used 102,531,072 bytes. Each activation tile used 160 bytes. Only the paired layout ran. Setup and arithmetic audits stayed outside timed requests. Between the first run and diagnostic we switched the row iterator to fixed-size Rust arrays for Clippy and extended the logging harness.

Run the [Rust replay](../examples/q4_fused.rs) without model files.

```sh
cargo run --locked --example q4_fused
cargo test --locked --example q4_fused
```

For fresh measurements set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files) and check available resources. The [test harness](../src/cpu/weights/lookup/requests/correction/minmax/fused.rs) uses retrieval helpers. It opens no ONNX session and reads no retrieval data.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for study in portable avx2 diagnostic
do
  cargo test --locked --release -j 2 --features cpu,retrieval --lib "q4_fused_$study" \
    -- --ignored --nocapture > "$study.log" || exit 1
  grep -o '{.*}' "$study.log" > "$study.jsonl"
done
cargo run --locked --example q4_fused -- portable.jsonl avx2.jsonl diagnostic.jsonl
```

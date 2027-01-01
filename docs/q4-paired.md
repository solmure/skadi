# Paired Q4 timing on the Ryzen

On 31 December 2026 the [direct attention read experiment](q4-strided.md) cleared both timing thresholds against ONNX Runtime Q4 on two short text workloads. We [expected](q4-research.md#paired-timing-against-onnx-q4) a clear result for one query and an inconclusive batch. The batch lower bound was **1.2522×** against a 1.25× target. That leaves very little margin.

This result covers one laptop and one reference. The default engine still uses panels. We need more retrieval checks, other inputs and a comparison with llama.cpp before making a broader claim.

## Warm requests

Each row covers 100 measured calls. We timed raw strings through normalized 768-value embeddings. One call returned either one vector or four vectors. Times are milliseconds per call.

| Input | Engine | Median | Mean | p95 | Calls/s | Vectors/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 16 tokens | ONNX Q4 | 33.47 | 33.62 | 35.64 | 29.75 | 29.75 |
| 1 × 16 tokens | Skadi Q4 | 17.40 | 17.96 | 19.94 | 55.69 | 55.69 |
| 4 × 32 tokens | ONNX Q4 | 150.41 | 150.22 | 157.88 | 6.66 | 26.63 |
| 4 × 32 tokens | Skadi Q4 | 118.80 | 118.72 | 126.12 | 8.42 | 33.69 |

For one query we divide ONNX median latency by Skadi median latency. For a batch we divide Skadi throughput by ONNX throughput. The p95 ratio is Skadi latency divided by ONNX latency, so smaller is better.

| Input | Speedup | Speed p05 | Speed p95 | p95 ratio | Ratio p05 | Ratio p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 16 | 1.9241× | 1.8903× | 1.9462× | 0.5594 | 0.5405 | 0.5703 |
| 4 × 32 | 1.2653× | 1.2522× | 1.2775× | 0.7988 | 0.7749 | 0.9350 |

The [timing rules](benchmarks.md#handling-uncertainty) require the one-sided 95% lower bound on speedup to reach 1.25× and the upper bound on the p95 ratio to stay at or below 1.05. The table shows both percentiles for each statistic. These bounds describe variation between blocks in this run. They cannot tell us how much another day or another CPU will change the result.

| First engine in the pair | Single speedup | Batch speedup | Single p95 ratio | Batch p95 ratio |
| --- | ---: | ---: | ---: | ---: |
| ONNX | 1.8641× | 1.2634× | 0.5619 | 0.8424 |
| Skadi | 1.9572× | 1.2673× | 0.5479 | 0.7988 |

Each order has ten pairs. The decision uses all 20 pairs together. At the measured ONNX mean, the point estimate for batch time could rise only 1.46 ms before missing the target. The confidence bound has less room.

## What we checked

The [Rust harness](../src/cpu/weights/lookup/requests/paired.rs) keeps both engines open and uses one request at a time. It runs the [same strings](../benchmarks/short_text.rs) as the earlier trial. We recorded a first call for each case, checked the candidate against the SIMD control, then warmed each engine three times. Each pair ran five calls per engine. ONNX went first on odd pairs and Skadi on even pairs.

All five Skadi vectors matched the SIMD control bit for bit. Every warmup and timed call matched its own engine's first output. The [raw records](../benchmarks/q4-paired-v1.jsonl) include token counts and differences from ONNX. The lowest cosine was 0.999943. The earlier [English retrieval pilot](q4-strided.md#english-retrieval) is separate. Repeated vectors on five inputs cannot establish retrieval quality.

We used the pinned Q4 backbone on both sides. Skadi used grouped W4A8, AVX2 activation conversion, selective GELU, direct rotations and direct attention reads. No changes to quantization or inference were made for this comparison. The vision and audio encoders were unused. We did no GPU work.

## Setup costs and limits

| Outside warm timing | ONNX Q4 | Skadi Q4 |
| --- | ---: | ---: |
| Open with local files | 1.200 s | 1.236 s |
| First single call | 33.38 ms | 17.78 ms |
| First batch after the single case | 145.95 ms | 114.58 ms |

Skadi also packed 146 matrices in 21.04 ms using 97.78 MiB. ONNX session setup is included in open time. We opened ONNX first and kept the filesystem cache intact. The opening times may reflect cached reads.

The working tree was based on `38e947c`. We used Rust 1.100.1 and ONNX Runtime CPU 1.32.0 on Linux x86-64. The Ryzen 7 5700U ran on AC power with the powersave governor, AVX2 and FMA. Each engine used four threads with affinity allowed on logical CPUs 0 through 15. We did not pin workers, so sibling placement could change. ONNX intra-op spinning was disabled. The cached snapshot `daa72c5` matched the [pinned Q4 and tokenizer hashes](../benchmarks/onnx.sha256).

We had about 9.4 GiB available just before inference. The process used a 4,000,000 KiB address space limit. Peak resident memory with both engines was 740,508 KiB. Swap use did not grow during measurement.

## Replay or repeat

The [Rust replay](../examples/q4_pairs.rs) uses the [suite seed](../benchmarks/suite.json) 20261228 and 10,000 draws. Each draw selects 20 whole pairs with replacement, keeping all five calls per side. It recomputes the median, total throughput and nearest-rank p95 from the selected calls. ONNX was the only reference. The replay reports each order and the pooled result, where `onnx_first` is null.

```sh
cargo test --locked --example q4_pairs
cargo run --locked --release --example q4_pairs -- benchmarks/q4-paired-v1.jsonl
```

To measure again, follow the [ONNX setup](onnx.md) and check memory for both engines first. Adjust concurrency for the host and keep any new run separate.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --locked --release -j 2 --features cpu,onnx --lib q4_paired_requests \
  -- --ignored --nocapture > paired.log
grep -o '{.*}' paired.log > paired.jsonl
cargo run --locked --release --example q4_pairs -- paired.jsonl
```

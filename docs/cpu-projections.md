# Choosing the CPU projection cutoff

On 29 December 2026 we raised the cutoff from 96 to 256 input rows. At 128 rows, the smaller weight panels took about half as long as full expansion on the Ryzen 7 5700U. They still helped at 256 rows. At 512 rows the two paths were close, so we kept full expansion above 256. This is a starting point for other CPUs.

For a backbone batch, add the tokens in all requests. Four 32-token requests and a single 128-token request both have 128 input rows. The change also applies to quantized projections in the media encoders. We kept the original weight files, scales, zero points and FP32 products.

## Timing the projections alone

The [Rust test](../src/cpu/weights/timings.rs) uses the actual backbone weights with synthetic input values. It covers the initial projection, six layers including both attention types, and the final projection. Each sample includes all 38 projections. The panel path splits output columns among workers. The dense path expands the full matrix and splits input rows among workers.

For each row count we ran both paths on identical inputs and checked that every output value matched exactly. Then we timed four passes per path, alternating which ran first. The table gives median milliseconds and dense time divided by panel time. Higher ratios favor panels. See the [individual samples](../benchmarks/cpu-projections-v1.jsonl).

| Rows | Q4 panels | Q4 dense | Q4 ratio | Q8 panels | Q8 dense | Q8 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 12.9 | 64.6 | 4.99× | 13.3 | 62.9 | 4.72× |
| 64 | 28.9 | 92.3 | 3.19× | 30.1 | 88.3 | 2.93× |
| 95 | 42.6 | 102.4 | 2.41× | 42.6 | 100.8 | 2.36× |
| 96 | 42.4 | 106.1 | 2.50× | 42.0 | 100.5 | 2.39× |
| 97 | 42.3 | 111.9 | 2.64× | 44.5 | 103.3 | 2.32× |
| 128 | 52.9 | 105.3 | 1.99× | 55.8 | 112.0 | 2.01× |
| 256 | 111.7 | 157.1 | 1.41× | 108.6 | 148.9 | 1.37× |
| 512 | 242.4 | 250.0 | 1.03× | 239.9 | 238.3 | 0.99× |

## End-to-end check

We repeated the [short text comparison](cpu-compare.md) with the same inputs, software, four threads, and ten measured calls per engine and case. These are separate runs on one laptop. The [new samples](../benchmarks/cpu-compare-v2.jsonl) include all 16 cases, load times, peak memory, throughput, p95 and vector checks. The table shows the six cases that switched paths. Times are median milliseconds for a whole call.

| Grade | Tokens each | Batch | Skadi before | Skadi after | Latency decrease | ONNX Runtime in rerun |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 32 | 4 | 437.4 | 280.3 | 35.9% | 151.0 |
| Q4 | 64 | 4 | 693.5 | 556.0 | 19.8% | 304.0 |
| Q4 | 128 | 1 | 455.1 | 288.4 | 36.6% | 158.8 |
| Q8 | 32 | 4 | 471.2 | 276.7 | 41.3% | 302.1 |
| Q8 | 64 | 4 | 707.2 | 563.4 | 20.3% | 441.6 |
| Q8 | 128 | 1 | 474.4 | 295.0 | 37.8% | 313.2 |

At Q8, Skadi now had lower median latency in six of eight cases. The two new leads held in both run orders. For four 32-token requests Skadi delivered 14.44 vectors per second against 13.07. For a single 128-token request the latency ratio was 1.06×. Both fall short of the [1.25× target](benchmarks.md). ONNX Runtime remained faster for four 64-token requests, four 128-token requests and all eight Q4 cases.

For every case, the minimum cosine similarity and maximum coordinate error against ONNX Runtime were unchanged from the first run. The largest error across both grades stayed below 0.00000024. These short text checks cannot establish retrieval quality or media speed.

We also paired a 97-token request with one of 159 or 160 tokens. Both sides of the new cutoff returned exactly the same vectors as separate requests at both grades. The Q4 mixed request and code batch passed the same-grade ONNX check. We skipped the Q8 mixed rerun to limit downloads to the backbone.

## How to repeat it

Use the [pinned backbone files](cpu.md#model-files) and set `EG2_THREADS` to suit the host. We used Linux x86-64, Rust 1.100.1, two build jobs, one test worker, four inference threads and a 4,000,000 KiB process address space limit for inference.

```sh
export EG2_MODEL_DIR=/path/to/embeddinggemma-2-ONNX
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for grade in q4 q8
do
    export EG2_GRADE="$grade"
    cargo test --release --locked -j 2 --features cpu,onnx --lib projection_timings -- --ignored --nocapture
    cargo test --release --locked -j 2 --features cpu,onnx --test cpu_reference uneven_batches -- --ignored
done
```

For end-to-end timing use the [same comparison runner](cpu-compare.md#how-to-repeat-it). Keep the earlier results separate when testing a new cutoff.

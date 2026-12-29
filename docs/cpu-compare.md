# Skadi and ONNX Runtime on short text

On 29 December 2026 we timed EmbeddingGemma 2 on a Ryzen 7 5700U with four CPU threads. Both passes gave the same winner for each case.

- At Q4, Skadi took 1.60 to 2.92 times as long as ONNX Runtime by median latency.
- At Q8, Skadi was 1.55 to 3.09 times as fast by median latency for single requests of 16, 32 and 64 tokens and batches of four 16-token requests. ONNX Runtime was faster in the other four cases.
- The largest difference between matching embedding coordinates was 0.000000218 at Q4 and 0.000000239 at Q8, rounded up. Every cosine similarity exceeded 0.999999999999. We checked all 768 dimensions and verified unit length.

These are small diagnostics. We still need retrieval scores and the longer paired runs in the [benchmark plan](benchmarks.md). This run covers synthetic English text only. It tells us nothing about media speed, full context or other devices.

## Warm calls

All times are in milliseconds for the whole batch. With ten samples, the nearest-rank p95 is the slowest call. Throughput is total vectors divided by total measured time. See the [individual timings and vector checks](../benchmarks/cpu-compare-v1.jsonl).

### Q4

| Tokens each | Batch | Skadi median | ONNX median | Skadi p95 | ONNX p95 | Skadi vectors/s | ONNX vectors/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 56.9 | 34.3 | 57.7 | 36.0 | 18.05 | 29.37 |
| 16 | 4 | 146.9 | 84.2 | 153.8 | 91.0 | 27.20 | 47.25 |
| 32 | 1 | 85.1 | 53.0 | 88.4 | 61.0 | 11.79 | 18.46 |
| 32 | 4 | 437.4 | 149.7 | 441.8 | 187.3 | 9.17 | 25.80 |
| 64 | 1 | 150.0 | 86.4 | 154.9 | 92.0 | 6.69 | 11.48 |
| 64 | 4 | 693.5 | 302.3 | 740.4 | 308.8 | 5.73 | 13.21 |
| 128 | 1 | 455.1 | 158.2 | 476.3 | 160.7 | 2.19 | 6.31 |
| 128 | 4 | 1236.6 | 641.7 | 1401.4 | 649.1 | 3.19 | 6.28 |

### Q8

| Tokens each | Batch | Skadi median | ONNX median | Skadi p95 | ONNX p95 | Skadi vectors/s | ONNX vectors/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 60.2 | 186.3 | 76.3 | 217.4 | 16.10 | 5.33 |
| 16 | 4 | 147.0 | 231.3 | 156.0 | 241.6 | 27.05 | 17.32 |
| 32 | 1 | 89.2 | 198.9 | 93.4 | 218.5 | 11.18 | 4.95 |
| 32 | 4 | 471.2 | 306.8 | 503.8 | 344.7 | 8.51 | 12.79 |
| 64 | 1 | 156.9 | 242.5 | 159.2 | 260.2 | 6.40 | 4.09 |
| 64 | 4 | 707.2 | 450.7 | 724.4 | 480.0 | 5.66 | 8.85 |
| 128 | 1 | 474.4 | 320.9 | 503.2 | 364.9 | 2.10 | 3.07 |
| 128 | 4 | 1272.8 | 813.8 | 1557.5 | 844.2 | 2.98 | 4.89 |

## Where the gap appeared

At Q8, four 16-token requests delivered 27.05 vectors per second. Four 32-token requests dropped to 8.51. Both grades show a large jump in latency at 128 total rows, whether those rows came from one request or four.

This run used the [short projection path](cpu-small.md) for up to 96 rows across the batch. We later [compared both paths on identical inputs](cpu-projections.md) and repeated the timings with a 256-row cutoff. Q4 also trails ONNX on the shortest requests, so it needs a separate look at weight decoding and multiplication.

## Startup and memory

| Grade | Engine | Open time in ms, forward / reverse | Peak resident MiB, forward / reverse |
| --- | --- | ---: | ---: |
| Q4 | Skadi | 1288.6 / 1325.5 | 514.8 / 518.8 |
| Q4 | ONNX Runtime | 1278.9 / 1341.6 | 398.3 / 488.7 |
| Q8 | Skadi | 1437.1 / 1468.5 | 645.2 / 651.9 |
| Q8 | ONNX Runtime | 1202.7 / 1172.2 | 530.7 / 621.8 |

Each worker opened one engine once. Linux `VmHWM` covers that worker from startup through all eight cases. The parent process is excluded. Open time includes Skadi's file verification. We checked the ONNX files separately and left the OS file cache in place.

## How to repeat it

Use the [pinned tokenizer and backbone files](cpu.md#model-files) for each grade. Both engines read the same bytes. The cached Q4 files from snapshot `daa72c5` and the Q8 files matched the [pinned hashes](../benchmarks/onnx.sha256). The external weight files were 174,028,800 bytes for Q4 and 313,724,928 for Q8. Neither engine loaded the vision or audio encoder.

The [Rust example](../examples/cpu_compare.rs) cuts four fixed English passages at tokenizer boundaries. Lengths include the search prefix, BOS and EOS. Each single request uses the first passage. Each batch uses all four. The timer includes tokenization, masks, inference, pooling and normalization. It excludes loading, output checks and JSON. Each engine must return the requested token counts and identical vectors across five measured calls within a pass.

We ran Skadi then ONNX in ascending order of length and batch size. We reversed both the engine order and the case order for the second pass. Each case had three warmups and five timed calls per pass, one call at a time. The raw `ms` arrays put the forward pass first. The `requests_per_second` field counts whole batch calls per second.

We used Linux x86-64, Rust 1.100.1 and [ONNX Runtime 1.32.0](onnx.md) with the CPU provider and thread spinning disabled. Skadi used a dedicated four-thread pool and ONNX used four intra-op threads. The laptop ran on AC with the powersave governor and balance_performance preference. We limited builds to two jobs and benchmark workers to 4,000,000 KiB of virtual memory per process. Adjust those limits and the thread count for the host.

```sh
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so.1.32.0
model=/path/to/embeddinggemma-2-ONNX
cargo build --locked --release -j 2 --features cpu,onnx --example cpu_compare
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
target/release/examples/cpu_compare "$model" q4 4 > q4.jsonl
target/release/examples/cpu_compare "$model" q8 4 > q8.jsonl
```

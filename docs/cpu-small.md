# Short CPU check

On 28 December 2026 we compared two builds of our Rust engine on the Ryzen 7 5700U. These timings compare the original full-matrix expansion with the new short projection path. ONNX Runtime supplied reference vectors only.

## What changed

A 16-token request gave the old matrix multiplication just one group of input rows. It also decoded the entire weight matrix before multiplying. In a separate instrumented run, Q4 weight expansion averaged 76 ms per request and multiplication averaged 130 ms across the 146 backbone projections. Q8 took 80 ms and 123 ms respectively.

The [new path](../src/cpu/weights.rs) divides the output columns among workers. Each worker expands up to 256 KiB of weights at a time and multiplies them immediately. The block scales, zero points, FP32 arithmetic and order of the dot products stay the same.

This run used the new path for 1 through 96 input rows. For the backbone, count all tokens in a group of requests. We timed two lengths, 16 and 70. A [later comparison](cpu-projections.md) tested both paths through 512 rows and raised the cutoff to 256.

## Local observations

Each time below is the median of ten warm calls. The batch column measures the time for all four requests together.

| Grade | Code before | Code after | Batch before | Batch after |
| --- | ---: | ---: | ---: | ---: |
| Q4 | 215.8 ms | 50.7 ms | 381.3 ms | 153.8 ms |
| Q8 | 225.8 ms | 59.4 ms | 385.9 ms | 162.5 ms |

The batch contained `code`, `text-en`, `text-bn` and `source` in that order. The lengths were 16, 16, 16 and 22 tokens. Every output had 768 dimensions. Batch throughput rose from 10.46 to 26.07 vectors per second at Q4 and from 10.36 to 24.70 at Q8.

We used Linux x86-64, Rust 1.100.1, release builds with the CPU and ONNX features, four engine threads and a 4,000,000 KiB process address space limit. Each grade ran separately in the order old, new, new, old. Each process warmed each case three times and measured five calls. The timer includes input preparation through normalization. It excludes startup, weight loading and JSON I/O. See the [raw samples](../benchmarks/cpu-small-v1.csv).

At each grade the batch vectors matched the original Rust outputs exactly. The four vectors also passed the matching ONNX cosine check. We repeated the mixed media check at Q4 using the local encoders. We skipped Q8 media in this cycle to limit downloads.

The sample is too small for the [formal benchmark](benchmarks.md). Retrieval quality, longer inputs and speed relative to other engines remain open.

## Repeat locally

Use the [model files and fixture setup](cpu.md). For the short cases you only need the tokenizer and the matching backbone. Set `model` to the model directory and `work` to a new temporary directory.

```sh
cargo run --locked -- fixtures --output "$work/inputs"
cargo build --release --locked --features cpu,onnx --example cpu_small
target/release/examples/cpu_small "$model" q4 "$work/inputs" 4
```

For the same-grade vector check, set [ORT_DYLIB_PATH](onnx.md) and run the following command. Repeat with Q8 when available.

```sh
export EG2_GRADE=q4 EG2_MODEL_DIR="$model" EG2_THREADS=4
cargo test --release --locked --features cpu,onnx --test cpu_reference short_cpu_matches_reference -- --ignored
```

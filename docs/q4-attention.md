# What happens between the Q4 attention projections?

On 30 December 2026 we found that preparing the inputs took longer than the attention call on four short queries. Reusing rotary positions saved too little to justify switching. We kept direct rotations and [measured activation conversion](q4-conversion.md) next.

## Where the time went

We used [selective GELU](q4-selective.md) with grouped W4A8 on four 32-token inputs. The [timer](../src/cpu/backbone.rs) measured elapsed time on the calling thread, including worker joins. We checked that every span fit inside the interval between the QKV and output projections. The [records](../benchmarks/q4-attention-v1.jsonl) give nanoseconds in the table's row order. Each column sums the layers of that type and averages over calls.

| Work in ms per batch | 20 sliding layers | 4 full layers | All |
| --- | ---: | ---: | ---: |
| Normalize QKV | 1.28 | 0.37 | 1.65 |
| Scale and rotate | 6.31 | 2.77 | 9.08 |
| Split rows into queries, keys and values | 2.66 | 0.77 | 3.44 |
| Attention call | 9.37 | 2.93 | 12.29 |
| Append output | 0.88 | 0.38 | 1.26 |
| Remainder | 0.22 | 0.05 | 0.27 |

The first three rows took 14.17 ms of the 27.99 ms interval. Across four blocks, preparation took 13.92 to 14.39 ms and the [attention call](../src/cpu/math.rs) took 12.03 to 12.49 ms. The call includes gathering heads, both matrix products, masking, softmax and putting heads back in order.

We warmed each mode three times and alternated logging order for four blocks of three calls per mode. Mean time was 149.76 ms with logging off and 149.44 ms with it on, a change of −0.21%. All embedding bits matched. Peak resident memory reached 685,712 KiB.

## Reuse positions within a call

The [EG2 reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py) prepares the rotary embeddings by layer type. Our [Rust trial](../src/cpu/backbone/rotary.rs) built separate FP32 tables for sliding and full attention. It kept the same sine and cosine operations and reused the results across heads, layers and sequences. Each sequence starts at position zero. No table survives the call.

The [arithmetic check](../benchmarks/q4-rotary-arithmetic-v1.jsonl) matched direct rotation bit for bit at positions 0 through 819 using both sets of exported frequencies. The tables need 3,072 bytes per position of the longest sequence. That's 48 KiB for one 16-token query, 96 KiB for four 32-token queries and 2,460 KiB for the mixed request.

| Method | Single median ms | Single p95 ms | Batch mean ms | Batch p95 ms |
| --- | ---: | ---: | ---: | ---: |
| ONNX Q4 | 32.71 | 34.20 | 142.92 | 145.59 |
| Selective GELU, direct rotation | 24.95 | 26.80 | 154.96 | 157.64 |
| Selective GELU, shared tables | 24.77 | 26.98 | 154.54 | 162.51 |

We timed [whole requests](../benchmarks/q4-rotary-requests-v1.jsonl) in table order and then reversed both methods and cases. With ONNX first the tables saved 1.84% of batch time, from 155.41 to 152.56 ms. In reverse they cost 1.30%, from 154.51 to 156.52 ms. Neither order reached the 5% threshold. This trial cannot separate the cost of sine and cosine from scaling, rotation arithmetic and scheduling.

Each order used three warmups and five timed calls per case. With ten samples p95 is the maximum. Opening took 1.08 to 1.13 seconds. Packing the 146 Skadi matrices added 97.78 MiB and took 17.39 to 31.71 ms. These costs were outside the timer. Constructing the tables was inside it.

All checked Rust embeddings matched bit for bit between direct rotation and lookup. The [input checks](../benchmarks/q4-rotary-inputs-v1.jsonl) covered 16-token code and 32-token text separately and together in both orders. The mixed input kept 820 tokens with 266 image, 480 video and 49 audio rows. The Q4 media encoders were unchanged. This run measured no media speed or retrieval quality.

## Repeat the checks

Use the [pinned ONNX files](onnx.md) and [fixture tools](suite.md). Set `EG2_MODEL_DIR` and `ORT_DYLIB_PATH`. Adjust concurrency to fit the machine.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in attention_profile rotary_arithmetic rotary_requests rotary_inputs; do
  cargo test --locked --release -j 2 --features cpu,onnx --lib "q4_$step" -- --ignored --nocapture || break
done
```

We used the working tree based on `38e947c`, Linux x86-64, Rust 1.100.1 and ONNX Runtime 1.32.0 on a Ryzen 7 5700U with AVX2 and FMA. We ran on AC power with four unpinned inference threads and one test at a time. The arithmetic check opened the model with one thread. Inference used a 4,000,000 KiB address space limit. Peak resident memory reached 732,764 KiB for timing and 968,584 KiB for the mixed and unequal checks.

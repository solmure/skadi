# Q4 byte lookup on the Ryzen 7 5700U

On 29 December 2026 we tested a second [T-MAC adaptation](research.md#t-mac--eurosys-2025) on EmbeddingGemma 2. Byte lookup helped short queries. ONNX Runtime still led both end-to-end cases. Keep the prototype in tests and keep the current CPU engine as the default. Retrieval quality remains open.

## Whole requests

| Q4 method | One 16-token query, median ms | p95 ms | Four 32-token queries, mean ms | p95 ms | Batch vectors/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime | 32.25 | 35.00 | 148.22 | 153.42 | 26.99 |
| Skadi panels | 52.49 | 56.93 | 278.89 | 294.44 | 14.34 |
| Skadi byte lookup | 40.79 | 43.76 | 276.18 | 288.90 | 14.48 |

The [request trial](../benchmarks/q4-byte-requests-v1.jsonl) used all 146 backbone projections. Byte lookup cut median single-query latency by 22.3% against panels. The saving held in both orders, from 49.62 to 38.71 ms and from 54.06 to 42.00 ms. Batch throughput improved by only 1%. With ten samples per case, p95 is the slowest call and the batch difference is too small to rely on. At these ONNX speeds, reaching the [1.25× target](benchmarks.md) requires 25.80 ms for one query and 118.58 ms per batch.

We used the [same strings](../benchmarks/short_text.rs) as the Q4 profile. We ran ONNX, panels, then bytes and repeated in reverse engine and case order. Each block had three warmups and five timed calls from text through normalization. Our [Rust harness](../src/cpu/weights/lookup/requests.rs) used one process and one model at a time. ONNX Runtime 1.32.0 used one environment with a fresh session per block. We discarded an incomplete run that tried to initialize the environment twice.

Model opening took 1.09 to 1.14 seconds with the OS file cache in place. The byte path also packed 97.78 MiB of backbone weights in 32.66 and 18.04 ms. The prototype retains the original weights too. These are setup costs outside the warm timings.

## Embedding checks

All five text vectors were finite, normalized and 768 values long. Against the pinned ONNX Q4 model the lowest byte cosine was 0.999958 rounded to six places and the largest coordinate difference was 0.001242. Panels stayed within 0.000000137. Byte lookup changes precision even though we use the same Q4 weights.

We also ran [two fixture checks](../benchmarks/q4-byte-inputs-v1.jsonl) against native Q4. The initial code and English fixtures both had 16 tokens. We replaced the English fixture with a 32-token query and asserted both lengths. The byte batch matched the two separate byte calls exactly. Cosines against native Q4 were 0.999962 and 0.999959.

The mixed fixture had 820 tokens, including 266 image, 480 video and 49 audio rows. Its cosine against native Q4 was 0.999974. Only the backbone used byte lookup. The native control used its usual dense path above 256 rows. We checked counts and vectors, with no media speed claim. These are small diagnostics. We still need [same-grade retrieval tests](benchmarks.md#quality-comes-first) across modalities.

## Projection results

We ran the [three methods](../src/cpu/weights/lookup/study.rs) on the same 38 pinned EG2 Q4 backbone matrices and synthetic activations as the [FP32 trial](q4-lookup.md). We kept the weights and packed codes identical between the two lookup methods. The comparison includes setup, calculation, output allocation and release. Both lookup methods split input rows across workers. Panels split output columns.

| Rows | Matrix order | Panels ms | FP32 lookup ms | Byte lookup ms | Byte setup ms | Time saved vs panels |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | First | 13.84 | 20.00 | 8.17 | 1.65 | 41.0% |
| 16 | Reversed | 12.46 | 18.53 | 7.82 | 1.57 | 37.3% |
| 128 | First | 58.09 | 153.34 | 52.14 | 10.68 | 10.2% |
| 128 | Reversed | 54.10 | 143.02 | 49.79 | 10.28 | 8.0% |

These are medians of four complete passes. Setup is the median of the per-pass sums and includes building and quantizing tables. It accounted for about one fifth of byte time. In the first run byte lookup took 8.07 and 6.44 ns per output at 16 and 128 rows. FP32 lookup took 19.77 and 18.95 ns.

The [first run](../benchmarks/q4-byte-v1.jsonl) alternated panels, FP32, bytes and the reverse, then panels, bytes, FP32 and the reverse. The [second run](../benchmarks/q4-byte-order-v1.jsonl) reversed matrix order within each shape. Grouping passes by whether panels or bytes came first gives four comparisons per shape. At 16 rows seven of eight shapes favored bytes in all four. The 512 × 12288 shape was mixed. At 128 rows the 512 × 512 and 2048 × 512 shapes favored panels in all four, and 512 × 768 was mixed.

Opening and verifying the backbone took 207 to 208 ms with the file cache left in place. Packing the 38 matrices added 28.03 MiB and took 9.79 to 9.88 ms. Table storage fell from 260 to 136 bytes per 32 activations, including scale and sum. The largest byte buffer was 1.06 MiB.

## What changed in the arithmetic

We adapted [T-MAC, EuroSys 2025](https://arxiv.org/pdf/2407.00088#page=7). The [Rust prototype](../src/cpu/weights/lookup/byte.rs) shares one scale across eight groups of four inputs. This is coarser than the paper's per-group example. We divide each centered FP32 table entry by the block peak, multiply by 127 and round ties to even. We store both signs so an [AVX2 byte shuffle](../src/cpu/weights/lookup/byte/avx2.rs) can select either.

The four bit planes contribute factors of 1, 2, 4 and 8. With eight groups the sum has magnitude at most 15,240, so the pair sums and reduction fit in signed 16 bits. We widen to 32 bits and apply the zero-point correction using the rounded zero entries. This keeps weights equal to the zero point at exactly zero. Finally we multiply by the table step and original weight scale and accumulate in FP32.

We checked all 65,536 patterns of four Q4 weights, extreme sums, zeros, mirrored signs and a partial tile. On the first row of each pinned matrix, every SIMD integer block sum and final output matched the scalar byte path exactly. Rounding the tables still changed the projection results.

| Across 9,105,408 outputs | Largest relative L2 | Largest peak-relative error | Largest absolute error |
| --- | ---: | ---: | ---: |
| Bytes vs panels | 0.00659028 | 0.01391998 | 0.707811 |
| Bytes vs FP32 lookup | 0.00659027 | 0.01391997 | 0.707806 |

Each maximum is taken over matrix and row-count pairs. The largest L2 ratio occurred on matrix 22, the largest peak-relative error on 6 and the largest absolute difference on 145, all at 128 rows. Both orders gave identical errors. These synthetic inputs cannot predict retrieval scores.

## Separate stage timings

We [replayed one row](../benchmarks/q4-byte-stages-v1.jsonl) of matrix 3, with 512 inputs and 4096 outputs. After one warmup, the median of four single-thread samples was 149.1 µs for selecting and storing table values, 91.8 µs for reducing and widening, 57.5 µs for correction, scaling and accumulation, and 2.8 µs for writing the result. Every replay matched the scalar output. The diagnostic writes 2 MiB of selected values and 256 KiB of sums to separate buffers. The fused code keeps intermediates in registers where possible. These times cannot be added to estimate fused runtime.

## How to repeat it

We used Linux x86-64, AVX2, Rust 1.100.1, AC power and the powersave governor. Four CPU threads ran without explicit affinity, with two build jobs and one test worker. We capped inference address space at 4,000,000 KiB and ran one test at a time. The working tree was based on `2bfa09f` with the 256-row cutoff. Adjust for the host.

Set `EG2_MODEL_DIR` to the [pinned model](cpu.md#model-files). The request tests also build the ONNX feature. Set `ORT_DYLIB_PATH` for the text comparison. The mixed case needs both Q4 media encoders and the [fixture tools](suite.md). The stage replay requires AVX2. Check the `avx2` field in the projection results on other hosts.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu --lib weights::lookup
cargo test --release --locked -j 2 --features cpu --lib q4_byte_trial -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu --lib q4_byte_order_check -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu --lib q4_byte_stages -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_byte_requests -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_byte_inputs -- --ignored --nocapture
```

# Two Q4 corrections in one AVX2 instruction

On 1 January 2027 the paired correction stayed within the [1.46 ms allowance](q4-paired.md) in both orders of two small runs. Packed weights and activation tiles stayed the same size. On the repeat, projection work after conversion took about 0.52 ms less per batch in either order. Whole batches were faster in one order and slower in the other.

The later [full asymmetric conversion test](q4-minmax.md) missed the time allowance. The [code retrieval miss](q4-code.md) remains open. The default engine is unchanged.

## What changed

The [range study](q4-asymmetric.md) found that asymmetric INT8 scaling reduced embedding error on short development inputs. It also introduced a second correction in each dot product. We adapted the idea of arranging low-bit data for the instructions that read it from [QServe](research.md#qserve--mlsys-2025). The paired correction is our own design.

The control uses a 32-bit multiply for the weight zero point and the activation sum. We now pack two signed 16-bit values into each of those slots. The second pair holds the sum of the centered weights and the activation offset. One [AVX2 multiply-add](../src/cpu/weights/w4a8/columns/avx2.rs) computes both products and adds them. We subtract the result from the raw dot.

For timing we kept the symmetric activation bytes, scales and a zero offset. This leaves the extra correction in the kernel while holding the model output fixed. The [portable implementation](../src/cpu/weights/w4a8/columns/correction.rs) subtracts the offsets directly. We checked all 4,096 zero-point pairs against the original Q4 nibbles, including extreme and mixed inputs. Partial rows and columns matched too.

Before timing each run we compared every integer dot in all 146 projections on one real batch. Both layouts gave the same bytes, scales and integer results. All warmup and measured embeddings matched the control bit for bit and passed the length and normalization checks.

## Timings

The [first run](../benchmarks/q4-correction-v1.jsonl) and [repeat](../benchmarks/q4-correction-repeat-v1.jsonl) each used four blocks. Blocks 1 and 3 ran the control first. Blocks 2 and 4 ran the paired version first. Each method ran three warmups followed by three timed batches per block with logging on. The [Rust harness](../src/cpu/weights/lookup/requests/correction.rs) held strided attention, selective GELU and the four [32-token inputs](../benchmarks/short_text.rs) fixed.

Each cell is the paired mean minus the control mean in milliseconds across six batches per method. Negative numbers mean less time. We applied the [cutoff](q4-research.md#paired-zero-point-correction) to projection time after subtracting conversion. This includes allocation and output assembly.

| Run | First method | Conversion | Remaining projection work | All projections | Whole batch |
| --- | --- | ---: | ---: | ---: | ---: |
| First | Control | +0.078 | −1.365 | −1.287 | −0.945 |
| First | Paired | −0.138 | −4.287 | −4.425 | −5.487 |
| Repeat | Control | +0.014 | −0.527 | −0.512 | −0.535 |
| Repeat | Paired | +0.073 | −0.523 | −0.449 | +0.191 |

One control batch in block 2 took 141.68 ms. We kept it and repeated the same test once. On the repeat, mean whole-batch time was 110.547 ms for the control and 110.375 ms for paired correction. The last two blocks went the other way. These samples do not establish an end-to-end speed gain.

| Block | First run, remaining work | Repeat, remaining work | First run, whole batch | Repeat, whole batch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −1.375 | −2.410 | −1.045 | −3.974 |
| 2 | −8.143 | −2.411 | −10.894 | −2.818 |
| 3 | −1.356 | +1.356 | −0.846 | +2.903 |
| 4 | −0.432 | +1.366 | −0.079 | +3.199 |

Each layout used 102,531,072 bytes of packed weights and 160 bytes per activation tile. That avoids the projected 8.15 MiB for a separate weight-sum array. We kept both layouts in memory for the comparison. Packing took 41.79 and 28.66 ms for the control and 35.26 and 31.36 ms for paired correction. We always packed the control first, so these two samples give no clear startup advantage. Opening took 1.19 and 1.23 seconds. Setup was outside the batch timer.

## Repeat the check

Replay both saved runs without the model.

```sh
cargo run --locked --example q4_correction
```

For a new run set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). The test uses the native Q4 backbone. It opens no ONNX session and loads neither vision nor audio. The replay expects the same four-thread workload.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --locked --release -j 1 --features cpu,onnx --lib q4_correction_profile \
  -- --ignored --nocapture > correction.log
grep -o '{.*}' correction.log > correction.jsonl
cargo run --locked --example q4_correction -- correction.jsonl
```

We used a Ryzen 7 5700U with AVX2 on Linux x86-64, AC power, the powersave governor and Rust 1.100.1 on the working tree based on `38e947c`. The tokenizer and Q4 files matched the pinned hashes. Both runs used four inference threads, one batch at a time and a 4,000,000 KiB address space limit. Peak resident memory was 784,300 and 784,488 KiB. We reduced later builds from two jobs to one after brief swap activity during compilation. Adjust the limits to the host.

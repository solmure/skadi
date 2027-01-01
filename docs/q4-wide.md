# Sharing Q4 inputs across sixteen output columns

On 31 December 2026 we tested whether sharing each activation across more columns could speed up the Ryzen Q4 kernel. **Keep the four-row, eight-column kernel.** The wider version halved the input broadcasts but took 12.19% and 19.91% longer at 128 rows. It lost on all eight shapes in both matrix orders.

## What we changed

The [current kernel](../src/cpu/weights/w4a8/columns/avx2.rs) processes four rows and eight output columns together. The [candidate](../src/cpu/weights/w4a8/columns/avx2/wide.rs) processes two rows and sixteen columns. Both produce 32 values with four FP32 accumulator vectors.

The [QServe paper, MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) motivated matching the layout to the instructions that consume the weights. This CPU experiment kept the packed bytes fixed and changed how much work shares each activation. It used the same four-row tasks, [AVX2 input conversion](q4-conversion.md), zero points, scales and accumulation order. An unpaired group of eight columns uses the current kernel. Other CPUs can use the portable scalar path.

## What the compiler emitted

We inspected the release test binary with `nm -S -C` and `objdump -d -C -M intel`. The first implementation called an array helper eight times per block. We replaced the nested array mapping with a direct loop and repeated the correctness checks before timing. Neither timed inner loop contained a call.

These are static instruction counts for one block of 32 inputs and 32 outputs. We counted the loop ending at the backward branch in `columns::avx2::group` and `columns::avx2::wide::run`.

| Operation | Four rows × eight columns | Two rows × sixteen columns |
| --- | ---: | ---: |
| Broadcast input bytes | 32 | 16 |
| Broadcast activation sums | 4 | 2 |
| Load packed weight vectors | 4 | 8 |
| Mask and shift packed weights | 12 | 24 |
| Multiply and add byte pairs | 32 | 32 |
| Store or reload a vector on the stack | 2 | 10 |

The wider loop reads and unpacks twice as many weight vectors to produce the same number of outputs. We also saw five vector store and reload pairs on the stack compared with one in the control. These counts show the tradeoff. They cannot tell us how much time each instruction cost.

## Measurements

The [Rust trial](../src/cpu/weights/lookup/study/reuse.rs) used the same 38 backbone matrices and synthetic inputs as the [weight reuse study](q4-reuse.md). It checked all 9,105,408 output values across both row counts before timing. Every bit matched. Unit tests covered asymmetric zero points, signed extremes, all 256 byte patterns, partial rows and one through 33 columns.

We recorded [ascending matrix IDs](../benchmarks/q4-wide-v1.jsonl) and [descending IDs](../benchmarks/q4-wide-order-v1.jsonl) within each shape. Each result is the median of six passes, alternating which kernel ran first. The timer includes activation conversion, scheduling, output allocation, stores and freeing the output.

| Rows | Matrix order | Current ms | Wide ms | Extra time |
| ---: | --- | ---: | ---: | ---: |
| 16 | Ascending | 3.345 | 4.200 | 25.58% |
| 16 | Descending | 3.352 | 4.156 | 23.97% |
| 128 | Ascending | 22.415 | 25.146 | 12.19% |
| 128 | Descending | 22.032 | 26.419 | 19.91% |

At 128 rows the 512 × 4096 projections took 6.644 versus 7.588 ms in ascending order and 6.748 versus 7.919 ms in descending order. The widest projection, 512 × 12288, took 21.01% and 24.54% longer. Conversion took 1.14 to 1.22 ms across the four 128-row measurements.

We required a 5% saving at 128 rows in each order. Both failed, so we stopped before whole requests, unequal batches and mixed inputs. The [earlier request and retrieval results](q4-conversion.md) apply to the retained SIMD path. The shipping engine is unchanged.

## Repeat the checks

The [Rust replay](../examples/q4_reuse.rs) checks the six alternating passes, eight shapes, matrix IDs and timing totals. It prints per-shape medians without loading weights.

```sh
cargo run --locked --example q4_reuse -- --wide
```

To repeat the trial set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files) and adjust workers for the host. These tests use the Q4 backbone only.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in trial order_check; do
  cargo test --release --locked -j 2 --features cpu,retrieval --lib "q4_wide_$step" -- --ignored --nocapture || break
done
```

We used the working tree based on `38e947c`, Linux x86-64, Rust 1.100.1 and a Ryzen 7 5700U on AC power with the powersave governor. We ran one test at a time on four unpinned threads with a 4,000,000 KiB address space limit. Opening the verified backbone took 200 to 228 ms. Both paths shared the same 28.03 MiB of packed weights, built once in 8.74 to 8.90 ms outside the timer. Peak resident memory was 255,136 KiB.

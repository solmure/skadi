# Reusing packed Q4 weights across input rows

On 30 December 2026 we tested whether changing the order of the grouped multiply could save time on the Ryzen 7 5700U. **Keep the current traversal.** At 128 rows, the new order took 1.93% longer in the first trial and saved 10.47% in the second. We required at least 5% less time in each trial before trying whole requests.

## What changed

The [current SIMD kernel](q4-conversion.md) computes four input rows and eight output columns at a time. It walks through the full matrix for each four-row tile. At 128 rows this means 32 visits to each group of weights. We asked whether making those visits closer together would help.

The [QServe adaptation](q4-columns.md#why-the-layout-works) changed how we store weights. Here all three paths shared one set of packed weights, AVX2 input conversion and the same [dot product and output stores](../src/cpu/weights/w4a8/columns/avx2.rs).

| Path | How we divide the rows | Which loop runs first |
| --- | --- | --- |
| Current SIMD | Rayon distributes four-row tiles | Each tile visits all columns |
| Partition | Up to four contiguous tasks | Each tile still visits all columns |
| Reuse | Same tasks as partition | Each eight-column group visits every tile in its task |

The [partition control](../src/cpu/weights/w4a8/columns.rs) helps separate scheduling from loop order. With four threads and 16 rows each task has just one tile. With 128 rows each task has eight. A worker can reuse weights across those tiles, but writes now jump between rows. We did not measure cache misses.

## Results

We used the [same 38 matrices and synthetic inputs](q4-columns.md#isolated-projections) in both trials. The [first](../benchmarks/q4-reuse-v1.jsonl) used ascending matrix IDs within each shape. The [second](../benchmarks/q4-reuse-order-v1.jsonl) reversed the IDs within each shape. Both tried all six orders of the three methods. Each time below is the median of six complete passes, including conversion, scheduling, output allocation and writes.

| Rows | Matrix order | Current ms | Partition ms | Reuse ms | Time saved vs current |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | First | 3.902 | 3.954 | 4.223 | −8.24% |
| 16 | Reversed | 3.364 | 3.378 | 3.333 | +0.93% |
| 128 | First | 22.667 | 22.524 | 23.104 | −1.93% |
| 128 | Reversed | 22.683 | 22.017 | 20.308 | +10.47% |

Reuse also lost to partition in the first 128-row trial and beat it in the second. The first trial varied substantially. Two reuse passes took 30.94 and 36.97 ms while the fastest took 20.33 ms. We kept every pass. These runs cannot tell us whether the matrix order caused the difference.

The widest projection improved both times. Here are the 128-row medians for the sum of the matrices of each shape within each pass. These medians need not add up to the full pass median.

| Inputs × outputs | Current ms | Reuse ms | Current reversed ms | Reuse reversed ms |
| --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 1.850 | 1.843 | 1.902 | 1.829 |
| 512 × 768 | 0.216 | 0.211 | 0.226 | 0.213 |
| 512 × 2048 | 2.704 | 2.942 | 2.807 | 2.698 |
| 512 × 3072 | 0.822 | 0.831 | 0.833 | 0.793 |
| 512 × 4096 | 7.106 | 7.670 | 6.865 | 6.262 |
| 512 × 12288 | 4.496 | 3.833 | 4.522 | 3.335 |
| 1024 × 512 | 1.459 | 1.473 | 1.514 | 1.426 |
| 2048 × 512 | 4.035 | 3.982 | 3.858 | 3.745 |

The 512 × 12288 matrix occurs once and took 4.77 ms in the [earlier whole batch profile](../benchmarks/q4-simd-profile-v1.jsonl). Even removing that entire projection would leave more than half of the roughly 10 ms gap. The 24 projections of size 512 × 4096 took 29.11 ms together. Their sample result changed direction between trials. We did not choose a special case from these measurements.

## Checks and limits

Both variants matched all 9,105,408 output values bit for bit across the two row counts in each trial. Unit tests covered portable calculations, partial tiles and uneven tasks. The [English pilot](q4-conversion.md#english-retrieval) checked the existing SIMD path. We stopped the new traversal at the [planned cutoff](q4-research.md#packed-weight-reuse), so it has no whole-request, retrieval or media result.

After sharing the dot product code we reran `q4_simd_inputs` on the retained path. The 820-token mixed input and the unequal 16-token and 32-token requests matched the selective control bit for bit. Both sets of [saved diagnostics](../benchmarks/q4-simd-inputs-v1.jsonl) also matched. This separate check peaked at 1,257,872 KiB resident.

Opening the verified backbone took 214 to 219 ms. Packing the 38 matrices took 8.81 to 10.36 ms and added 28.03 MiB once. Peak resident memory was 255,044 KiB. We used Linux x86-64, Rust 1.100.1 in release mode and the working tree based on `38e947c`. The laptop ran on AC power with the powersave governor, four unpinned inference threads, one test at a time and a 4,000,000 KiB address space limit.

## Repeat the trial

The [Rust replay](../examples/q4_reuse.rs) reads both saved trials without loading the model. It checks the matrix IDs, order, timing totals and the recorded arithmetic checks.

```sh
cargo run --locked --example q4_reuse
```

To repeat the [projection test](../src/cpu/weights/lookup/study/reuse.rs), set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). Adjust the workers to the host. We used the same build as the pilot. The projection tests run in Rust and need no ONNX session.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for step in trial order_check; do
  cargo test --release --locked -j 2 --features cpu,retrieval --lib "q4_reuse_$step" -- --ignored --nocapture || break
done
```

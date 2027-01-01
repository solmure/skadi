# What happened to the Q4 batch slowdown?

On 1 January 2027 the [earlier slowdown](q4-minmax.md) disappeared with logging off. The two gate intervals together changed by **+0.292 ms** in one order and **−0.138 ms** in the other. Both fell short of the [0.69 ms prediction](q4-research.md#time-between-projections). Drop the gate hypothesis. The cause of the earlier slowdown remains open.

The untimed check found a separate issue. The [selective GELU shortcut](q4-selective.md) preserved the final embeddings with symmetric rounding. With min-max rounding it changed all four embeddings. The default engine is unchanged. We did not test retrieval or compare against ONNX Runtime.

## Timing

The [Rust diagnostic](../src/cpu/weights/lookup/requests/correction/minmax/gaps.rs) compared the symmetric control and full min-max path on four [32-token inputs](../benchmarks/short_text.rs) in one batch. Both used the same Q4 backbone, selective GELU and strided attention. We alternated which method ran first over four blocks. Logging ran second for the first two blocks and first for the last two. Each combination had three warmups and three measured calls per block. Every embedding matched its own method's uninstrumented reference bit for bit.

Each row gives mean milliseconds per batch over six calls. Positive changes mean min-max took longer.

| First method | Logging | Symmetric | Min-max | Change |
| --- | --- | ---: | ---: | ---: |
| Symmetric | Off | 114.594 | 113.014 | −1.580 |
| Symmetric | On | 111.097 | 110.265 | −0.832 |
| Min-max | Off | 111.981 | 108.509 | −3.472 |
| Min-max | On | 116.222 | 108.703 | −7.518 |

Across both orders logging shifted the symmetric mean by +0.328% and the min-max mean by −1.153%. Both stayed below the 5% limit. Individual calls varied. The [48 samples](../benchmarks/q4-minmax-gaps-v1.jsonl) include a 136.46 ms unlogged min-max batch and a 133.25 ms logged symmetric batch. Our previous test had a third method in the middle of each block. This two-method diagnostic cannot establish a new speed result or overturn the previous stop decision.

### Where the logged time went

Each cell is a mean in milliseconds. The six intervals run from the end of one projection to the start of the next, summed over all 24 layers. They include worker joins and any work between calls. The feed-forward interval includes compaction. The attention interval includes normalization and rotations.

| Work | Symmetric first, control | Symmetric first, min-max | Min-max first, control | Min-max first, min-max |
| --- | ---: | ---: | ---: | ---: |
| Activation conversion | 4.936 | 5.354 | 5.017 | 5.170 |
| Other projection work | 74.146 | 72.240 | 78.080 | 71.655 |
| Attention | 15.744 | 15.968 | 16.471 | 15.485 |
| After attention output | 2.334 | 2.327 | 2.374 | 2.288 |
| Feed-forward gate | 7.568 | 7.809 | 7.690 | 7.599 |
| After down projection | 1.119 | 1.178 | 1.185 | 1.131 |
| Per-layer embedding gate | 1.802 | 1.854 | 1.873 | 1.826 |
| After per-layer embedding output | 2.700 | 2.796 | 2.717 | 2.732 |
| Outside layers and projections | 0.748 | 0.739 | 0.814 | 0.817 |

The initial and final projections together took 4.650, 4.923, 5.937 and 4.829 ms in table order. Those times are already included in the first two rows. The last row covers work such as preparing the inputs, the initial normalization and pooling. All recorded intervals add up to each call's measured duration before rounding.

## What changed in the gates?

We counted scalar corrections outside the timing loop. Symmetric conversion used scalar GELU on 250,156 unique values. Min-max used it on 250,242. That is a difference of 86 out of 7,864,320 gate values. Both paths ran the same selection rule.

The selector protects the largest absolute value in a block and the rounding boundaries of the symmetric quantizer. Min-max needs both ends of the range. A small change at the other end can change the scale even if the codes stay the same.

We held each gate's inputs fixed and ran [both scalar and selective GELU](../src/cpu/backbone/gates/select.rs) on them. On the min-max path we then compared the two versions of each 32-value block after the same portable min-max conversion. The audit also checked symmetric rounding on these inputs.

| Min-max input | Blocks | Changed blocks | Changed scales | Changed zero points | Changed codes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feed-forward | 196,608 | 30,026 | 30,023 | 0 | 5 |
| Per-layer embedding | 49,152 | 4,071 | 4,070 | 0 | 1 |
| Total | 245,760 | 34,097 | 34,093 | 0 | 6 |

Scale and code changes can overlap. The six code differences count individual values. The control rows in the saved audit also show what min-max would have done on the symmetric path's gate inputs. That extra calculation never fed the model.

### Do the differences reach the embeddings?

In a [separate run](../benchmarks/q4-minmax-gate-drift-v1.jsonl) we switched only the gate implementation across all layers. All four symmetric vectors matched exactly. With min-max, all 768 coordinates of each vector differed at the bit level. The table gives the largest absolute coordinate difference at 768 dimensions and cosine distance in millionths after normalizing each prefix.

| Input | Maximum difference | 768 | 512 | 256 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 0.001030 | 38.25 | 36.51 | 31.49 | 20.31 |
| Garden | 0.001452 | 34.82 | 32.62 | 30.20 | 21.83 |
| Library | 0.001102 | 31.54 | 29.96 | 28.15 | 21.66 |
| Sorting | 0.000963 | 30.44 | 30.35 | 27.15 | 18.08 |

This comparison measures the effect of the shortcut on the integer paths. It cannot say which version is closer to the unrounded Q4 panels or whether rankings changed.

## Repeat the checks

Replay the timing decision and correction counts without model files.

```sh
cargo run --locked --example q4_gaps
```

For fresh runs point `EG2_MODEL_DIR` at the [pinned export](cpu.md#model-files). The retrieval feature provides shared test helpers. Neither test needs a retrieval dataset or ONNX session.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for study in gaps gate_drift
do
  cargo test --locked --release -j 2 --features cpu,retrieval --lib "q4_minmax_$study" \
    -- --ignored --nocapture > "$study.log" || exit 1
  grep -o '{.*}' "$study.log" > "$study.jsonl"
done
cargo run --locked --example q4_gaps -- gaps.jsonl
```

We used a Ryzen 7 5700U with AVX2 on Linux x86-64, AC power, the powersave governor and Rust 1.100.1 on the working tree based on `38e947c`. The Q4 files and tokenizer matched their pinned hashes. Vision and audio stayed unloaded. We used two build jobs, four inference threads and one batch at a time under a 4,000,000 KiB address space limit. Adjust limits to the host.

Each layout used 102,531,072 bytes and each tile used 160 bytes. For the timing run, model opening took 1.23 s and packing took 29.12 ms for the control and 31.46 ms for the paired layout. The separate embedding check took 1.18 s to open and 31.91 and 33.64 ms to pack. The control was packed first each time. Setup stayed outside the batch timer. Peak resident memory was 784,848 and 767,888 KiB respectively.

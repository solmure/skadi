# Where the Q4 gate time goes

On 30 December 2026 we timed the two gates in each of EG2's 24 backbone layers on the Ryzen 7 5700U. The split loops spent 36.01 ms on GELU per batch. Copying the feed-forward rows into place took 1.77 ms with the usual fused loops. Even eliminating that copy would save less than 1% of the measured batch time if everything else stayed the same. We followed up with a [vector GELU trial](q4-gelu.md).

## What we measured

The [grouped W4A8 profile](q4-columns.md#how-much-time-did-the-layout-save) put 40.41 ms between the projections surrounding the gates. We repeated the same four 32-token requests with the same Q4 weights and four workers. Each batch evaluates GELU 7,864,320 times across the two gates.

The [existing code](../src/cpu/backbone.rs) evaluates GELU and multiplies by another input in one pass. We timed that loop directly. Then we [split it into two passes](../src/cpu/backbone/gates.rs) so each has its own timer. The split version reads the rows again and waits for workers twice. Its times estimate where the work goes. We can't assign those exact costs to the fused loop.

| Mean ms per batch | Feed-forward gate | Per-layer input gate | Both |
| --- | ---: | ---: | ---: |
| Fused GELU and multiplication | 29.21 | 8.24 | 37.44 |
| Compaction after the fused loop | 1.77 | — | 1.77 |
| Separate GELU pass | 28.09 | 7.92 | 36.01 |
| Separate multiplication pass | 0.92 | 0.72 | 1.64 |
| Compaction after separate passes | 1.69 | — | 1.69 |

The next table uses the entire intervals between projections, including small costs outside the inner timers. Projection time includes conversion of activations to INT8. Attention includes preparing queries, keys and values after their joint projection.

| Mean ms per batch | Timers off | Fused with timers | Split with timers |
| --- | ---: | ---: | ---: |
| Whole request | 180.76 | 183.17 | 182.76 |
| All 146 projections | — | 106.80 | 106.34 |
| Attention interval | — | 29.91 | 29.95 |
| Both gate intervals | — | 39.39 | 39.49 |

Timing the fused path added 1.33% overall, within our 5% limit. Splitting changed mean gate time by +0.11 ms and whole batch time by −0.41 ms relative to timed fusion. The sign varied across blocks. We have no evidence that splitting makes requests faster.

## Check the prediction

The [study plan](q4-research.md#gate-profile) asked whether avoiding row copies could save 9.34 ms and whether GELU would take over 75% of the two split gate intervals. All six blocks favored working on GELU first.

| Block | Mode order | Fused compaction ms | GELU share of split intervals |
| ---: | --- | ---: | ---: |
| 1 | Off, fused, split | 1.69 | 91.00% |
| 2 | Split, fused, off | 1.71 | 91.29% |
| 3 | Fused, split, off | 1.95 | 90.73% |
| 4 | Off, split, fused | 1.73 | 91.36% |
| 5 | Split, off, fused | 1.91 | 91.23% |
| 6 | Fused, off, split | 1.67 | 91.48% |

Halving the measured fused gate intervals would leave about 163.48 ms per batch. Even taking them out entirely leaves 143.79 ms. The earlier ONNX Q4 run implies a 114.68 ms budget for 1.25× throughput. We'll still need gains in projections or attention. We didn't time ONNX again here.

## Repeat the study

We used Linux x86-64, Rust 1.100.1 and a working tree based on `38e947c`. The laptop used AC power and the powersave governor without explicit core affinity. The [profile test](../src/cpu/weights/profile/gates.rs) uses the [pinned Q4 backbone and tokenizer](cpu.md#model-files). The ONNX feature enables the existing comparison code. This test runs only Skadi.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_gate_profile -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu,onnx --lib q4_columns_inputs -- --ignored --nocapture
```

Set `EG2_MODEL_DIR` and adjust the worker counts to the host. The second test also needs Q4 media weights and the [fixture tools](suite.md). We used a 4,000,000 KiB address space limit for each test. Peak resident memory was 685,156 KiB for profiling and 1,229,040 KiB for the separate mixed and unequal input checks.

The [saved measurements](../benchmarks/q4-gates-v1.jsonl) start with setup costs. Opening took 1.18 s. Packing added 97.78 MiB and took 32.06 ms. We warmed each mode three times and recorded three calls per mode in each block. Each of the 54 recorded calls starts with raw text and ends with normalized vectors. Times are in nanoseconds. Entries 0, 2 and 4 of `gaps_ns` hold attention, feed-forward gate and per-layer input gate time respectively.

Every 768-value embedding matched the untimed control exactly. The timers checked all 48 gate spans against their enclosing projection intervals on each logged call. The separate Q4 regression check again matched direct and grouped W4A8 on the mixed fixture and the 16- and 32-token inputs in both orders. It used ordinary fused gates. We made no change to activation precision or the default engine's arithmetic.

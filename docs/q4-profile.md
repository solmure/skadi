# Where Q4 spends time on the Ryzen 7 5700U

On 29 December 2026 we tested the [Q4 research plan](q4-research.md) on four CPU threads. The projections are worth targeting, but a faster dense FP32 multiply alone cannot meet the batch budget under the assumptions below. Test the lookup idea first. Keep the current engine as the control.

## How fast would the projections need to be?

We timed each call to the Rust engine and each of the 146 projections inside it. The target is 1.25× the speed in our [earlier ONNX Runtime run](../benchmarks/cpu-compare-v2.jsonl). These are planning estimates for two text inputs on one machine.

| Input | Timers off | Timers on | Time outside projections | Target | Required projection speedup | Range across four blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 tokens, one query | 52.85 ms | 53.40 ms | 11.00 ms | 27.06 ms | 2.64× | 2.63–2.69× |
| 32 tokens each, four queries | 275.80 ms | 270.27 ms | 82.10 ms | 120.40 ms | 4.91× | 4.39–6.55× |

We used median latency for one query and mean batch time for throughput. Projections took 79.4% and 69.6% of total measured time respectively. The rest fit both budgets as predicted. For each call we divided its projection time by a trial speedup and added back its other work. We found the smallest uniform speedup that met the target. The batch estimate varied substantially. The ranges describe four blocks, not confidence intervals.

Timers changed the overall measurements by +1.05% and −2.00%. The first batch block differed by −8.62%, so small differences within a block deserve caution. All measured and warmup vectors matched their own untimed control exactly. See the [per-call data](../benchmarks/q4-profile-v1.jsonl).

## Why the batch needs another approach

The [pinned graphs](../benchmarks/q4-shapes-v1.jsonl) have 146 backbone, 113 vision and 123 audio quantized projections. Only the backbone ran here. Its input width times output width sums to 136,708,096 weights across eight matrix shapes. A conventional dense dot product over 128 rows needs 35.0 billion FP32 operations counting a multiply and an add separately.

[AMD identifies the 5700U as Zen 2](https://www.amd.com/en/newsroom/press-releases/2021-1-12-amd-announces-world-s-best-mobile-processors-in-c.html). [Zen 2 instruction measurements](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html) give two 256-bit FP32 fused multiply-add instructions per core per cycle. Give four workers their own cores and assume 4.4 GHz throughout, rounding up from the 4.374 GHz Linux limit. That gives an optimistic 563.2 billion operations per second, or **62.1 ms for the batch projections alone**. This ignores unpacking, data movement and all stalls.

The first profile leaves 38.3 ms for projections. Even at that optimistic arithmetic rate we'd need to save another 23.8 ms elsewhere. This bound applies to conventional dense FP32 dot products with unchanged surrounding work. A lookup algorithm does different work and needs its own measurement.

The two most expensive shapes were 512 to 4096 and 2048 to 512. Subtracting their entire measured durations would still leave 29.91 ms for one query and 160.92 ms for the batch. A successful approach needs broader coverage.

## Where the remaining time goes

In a [second run](../benchmarks/q4-gaps-v1.jsonl) we measured the gaps between successive projections. These are mean times per call. Each interval includes all work between those two projections.

| Work across 24 layers | One query | Four queries |
| --- | ---: | ---: |
| Attention including normalization, rotations and rearranging heads | 3.78 ms | 31.46 ms |
| Feed-forward gate including GELU, multiplication and compaction | 4.03 ms | 30.13 ms |
| Per-layer input gate including GELU and multiplication | 1.14 ms | 9.04 ms |
| Other intervals in the layers | 1.27 ms | 7.30 ms |
| Remaining work including input preparation and pooling | 0.23 ms | 0.93 ms |

The two gates together cost more than the attention interval in every block of both cases. The batch gates averaged 39.17 ms. We haven't isolated GELU from the rest of each gate. Timer differences were +2.32% for one query and +0.28% for the batch. Both runs met our 5% overall check. Keep the runs separate because clock speeds and scheduling can vary.

## Repeat the study

Run `cargo run --locked --example q4_budget` to recompute the speedup estimates from the saved samples without loading a model.

We used Linux x86-64, Rust 1.100.1, AC power and the powersave governor. The working tree was based on `2bfa09f` with the [256-row cutoff](cpu-projections.md) and [test-only instrumentation](../src/cpu/weights/profile.rs). Builds used two jobs. The test processes had a 4,000,000 KiB address space limit. Adapt resource limits to the host.

For fresh samples use the [pinned files](cpu.md#model-files). The shape check reads all three Q4 graphs. Timing requires only the tokenizer, Q4 backbone graph and its external data.

```sh
export EG2_MODEL_DIR=/path/to/embeddinggemma-2-ONNX
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu --lib q4_shapes -- --ignored --nocapture
cargo test --release --locked -j 2 --features cpu --lib q4_profile -- --ignored --nocapture
```

The [inputs](../benchmarks/short_text.rs) match the CPU comparison. Each mode had three warmups followed by four blocks of five calls. We alternated which mode went first. The test times one enclosing call per projection, including all workers. The first run saved projection durations only. The current profiler also reports the six gaps in [layer order](../src/cpu/backbone.rs). Arrays use nanoseconds. Empty projection arrays mark controls with the inner timers off.

This study evaluated neither candidate kernel. Same-grade retrieval quality, media timing, Q8 and other machines remain separate questions.

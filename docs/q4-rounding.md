# Where Q4 activation rounding changes the embedding

On 31 December 2026 we tested whether keeping the original activations for just one kind of projection would remove enough error to pursue that approach. **No group met the [25% cutoff](q4-research.md#rounding-by-projection) in all four cases.** The feed-forward down projections helped most. They reduced the mean distance by 23.05% on 32-token inputs at 768 dimensions, missing the cutoff by 1.95 percentage points.

This follows the [code retrieval miss](q4-code.md). We used only the four [development strings](../benchmarks/short_text.rs) at 16 and 32 tokens. We left retrieval data out of the experiment. The miss remains open and the default engine is unchanged.

## What we measured

The [Rust probe](../src/cpu/weights/lookup/rounding.rs) keeps Q4 weights and FP32 panel multiplication fixed. The reference uses the original activations. The rounded control converts each block of 32 activations to signed bytes and expands them back to FP32 before multiplying. In each trial we skip that conversion for one group across the whole backbone. The first and last projections run once each. The other six groups run once in each of 24 layers.

Both endpoints matched the previous controls bit for bit on all eight inputs. Every run checked the token IDs, all 146 projection calls, finite values and unit length. We normalized each output prefix again in FP64. Cosine distance is half the squared distance between those unit vectors. Smaller means closer to the reference.

We compared the mean distance across the four inputs with the mean for the rounded control. Positive percentages mean less error. We required at least 25% at 768 and 256 dimensions for both input lengths. Each trial changes later activations too, so the percentages cannot be added.

| Group left unrounded | 16 tokens, 768 | 16 tokens, 256 | 32 tokens, 768 | 32 tokens, 256 |
| --- | ---: | ---: | ---: | ---: |
| Initial per-layer embedding projection | 7.02% | 5.01% | 1.64% | 4.83% |
| Queries, keys and values | 23.00% | 24.74% | 18.50% | 18.41% |
| Attention output | 17.18% | 17.13% | 16.42% | 16.16% |
| Feed-forward gate and up | 20.99% | 21.06% | 6.03% | 7.07% |
| Feed-forward down | 33.92% | 35.41% | 23.05% | 27.63% |
| Per-layer embedding gate | 21.11% | 21.74% | 18.58% | 24.77% |
| Per-layer embedding output | 10.93% | 12.33% | 10.66% | 15.28% |
| Final projection | 10.60% | 9.90% | 7.21% | 7.20% |

The rounded control's mean distances at 768, 512, 256 and 128 dimensions were 63.79, 62.57, 55.36 and 37.82 millionths for 16 tokens. At 32 tokens they were 50.58, 48.69, 44.74 and 32.23 millionths. These small differences do not establish retrieval quality.

## Individual inputs

The down projection helped every input at every output size. At 32 tokens and 768 dimensions the reduction ranged from 0.47% on the train query to 38.71% on the garden query. Across all eight groups, **35 of 256 comparisons got worse**. The [raw measurements](../benchmarks/q4-rounding-v1.jsonl) include every distance. The replay lists the input numbers that regressed at each size.

Each cell below gives the percentage reduction at 768 / 256 dimensions. Negative numbers mean more error. The names match the saved rows.

| Tokens | Group | 1 Train | 2 Garden | 3 Library | 4 Sorting |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | ple_input | 15.8 / 18.5 | 0.8 / −1.4 | 8.3 / 2.0 | 3.3 / 1.6 |
| 16 | qkv | 39.6 / 36.9 | 28.6 / 22.8 | 3.5 / −1.4 | 19.9 / 33.9 |
| 16 | attention_output | 31.1 / 24.8 | 6.4 / −0.4 | 8.3 / 10.0 | 19.6 / 26.8 |
| 16 | gate_up | 33.0 / 30.5 | 17.0 / 8.9 | 2.8 / 4.2 | 27.0 / 32.4 |
| 16 | down | 36.0 / 34.8 | 33.6 / 31.3 | 24.3 / 24.3 | 39.3 / 45.1 |
| 16 | ple_gate | 38.8 / 36.6 | 26.6 / 26.9 | −0.4 / −11.3 | 18.7 / 29.2 |
| 16 | ple_output | 23.8 / 21.6 | 18.8 / 16.8 | −26.6 / −23.8 | 22.1 / 25.8 |
| 16 | final | 12.6 / 15.6 | 13.7 / 13.7 | 9.2 / 5.5 | 8.0 / 6.6 |
| 32 | ple_input | −2.7 / −0.2 | 19.3 / 25.5 | −6.0 / 0.7 | −7.0 / −12.1 |
| 32 | qkv | 13.3 / 7.2 | 21.0 / 28.7 | 22.4 / 22.4 | 16.7 / 12.0 |
| 32 | attention_output | −1.5 / −4.3 | 23.1 / 22.4 | 22.4 / 25.9 | 19.2 / 17.2 |
| 32 | gate_up | −12.7 / −27.0 | 16.2 / 20.2 | 11.1 / 17.9 | 6.5 / 10.4 |
| 32 | down | 0.5 / 7.8 | 38.7 / 39.3 | 26.5 / 27.4 | 22.3 / 30.6 |
| 32 | ple_gate | −2.0 / −2.9 | 36.5 / 43.9 | 24.2 / 33.6 | 11.6 / 17.3 |
| 32 | ple_output | −25.7 / −25.3 | 20.9 / 28.7 | 20.7 / 21.5 | 21.9 / 27.9 |
| 32 | final | 5.2 / 4.4 | 8.2 / 7.1 | 11.5 / 11.0 | 4.0 / 6.3 |

## Costs

These are means in milliseconds over four individual requests per length. Conversion includes making the signed bytes, scales and sums and expanding back to FP32. The panel timer covers weight decoding, multiplication and output assembly. The remaining time includes input preparation, other backbone work, buffer cleanup and instrumentation.

| Tokens | Activations rounded | Conversion | Panel work | Whole call |
| ---: | --- | ---: | ---: | ---: |
| 16 | All groups | 5.97 | 42.31 | 59.72 |
| 32 | All groups | 11.68 | 63.63 | 96.37 |

The raw records separate costs for every group and trial. Each configuration ran once per input in fixed order. The fast W4A8 kernel skips expansion back to FP32. These costs cannot predict its speed or be subtracted from the [batch budget](q4-paired.md).

## Repeat the checks

Run the [Rust replay](../examples/q4_rounding.rs) without a model or pass a new JSONL file as its argument.

```sh
cargo test --locked --example q4_rounding
cargo run --locked --release --example q4_rounding
```

For a new run set `EG2_MODEL_DIR` to the [pinned export](cpu.md#model-files). The retrieval feature enables the existing rounded panel control. This test uses neither a retrieval dataset nor an ONNX session.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --locked --release -j 2 --features cpu,retrieval --lib q4_rounding_groups \
  -- --ignored --nocapture > rounding.log
grep -o '{.*}' rounding.log > rounding.jsonl
cargo run --locked --release --example q4_rounding -- rounding.jsonl
```

We used a Ryzen 7 5700U on AC power, Linux x86-64 and Rust 1.100.1 on the working tree based on `38e947c`. The tokenizer and Q4 backbone matched the pinned hashes. The vision and audio encoders stayed unloaded. Opening took 1.19 seconds. We used four inference threads, one input at a time, with a 4,000,000 KiB address space limit. Peak resident memory was 577,728 KiB. Adjust concurrency and limits to the host.

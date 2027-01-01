# What moved query 24?

On 30 December 2026 we checked why [vector GELU](q4-gelu.md) changed the ranking of one English query against an existing ONNX Q4 index. **Changing either the INT8 values or the block scales alone moved the target from third to fourth.** ONNX Q4 itself ranked it fourth.

The [prediction](q4-research.md#gate-integers-and-scales) was that keeping the original integers would bring embeddings closer to the grouped control than keeping the original scales. That held for query 24 alone. All four short requests favored keeping the original scales.

## What we changed

Each gate produces blocks of 32 numbers. Skadi stores each block as 32 signed integers and one floating-point scale. A tiny GELU change can affect the largest magnitude in the block, which sets the scale. It can also push a value across an integer rounding boundary.

For each of the 48 gates, we ran the original and vector GELU on the same incoming values. We [selected the integers and scales separately](../src/cpu/weights/w4a8/columns/trace.rs) before calling the usual grouped projection. The sum used for zero-point correction always came from the selected integers.

Each run fed its own result into the next operation. A change in an early scale can therefore change the values that get rounded in later layers, even when using the original rounding path. This measures how each choice affects a whole request. It doesn't give an independent cost or error for each layer.

## How far did the embeddings move?

These are L2 distances to grouped W4A8 with the original GELU. Smaller is closer. We used normalized 768-value embeddings. The four [short texts](../benchmarks/short_text.rs) ran together at 32 tokens each. Query 24 ran separately at 276 tokens.

| Input | Vector integers only | Vector scales only | Both from vector GELU |
| --- | ---: | ---: | ---: |
| Train | 0.006511 | 0.010836 | 0.011807 |
| Garden | 0.000000 | 0.010502 | 0.010235 |
| Library | 0.007607 | 0.009863 | 0.009863 |
| Sorting | 0.009860 | 0.010859 | 0.011235 |
| English query 24 | 0.014964 | 0.014574 | 0.013809 |

The garden request is a useful check. On the original inputs, the two gates agreed on every integer but differed on 14,181 scales. Using vector integers with the original scales gave exactly the original embedding. For the library request the run using vector scales alone reproduced the full vector result. Its two gate calculations agreed on every integer along that path.

Across the short batch, the original path reproduced the [earlier audit](../benchmarks/q4-gelu-arithmetic-v1.jsonl). We counted 9 integer differences and 50,941 scale differences in feed-forward gates, plus 1 integer and 6,139 scales in per-layer input gates. Counts vary as earlier changes propagate.

## Why the rank changed

We [rebuilt all 160 ONNX Q4 targets](../src/fixtures/retrieval/query24.rs) and changed only the query embedding. The gap is the labeled target's cosine score minus its competitor's. A positive gap puts target 157 ahead of target 138.

| Query encoder | Target 157 | Target 138 | Gap | Target rank |
| --- | ---: | ---: | ---: | ---: |
| ONNX Q4 | 0.638495 | 0.638731 | −0.000235 | 4 |
| Grouped Q4, original GELU | 0.639333 | 0.638704 | +0.000628 | 3 |
| Vector integers only | 0.637105 | 0.638910 | −0.001805 | 4 |
| Vector scales only | 0.637895 | 0.638058 | −0.000163 | 4 |
| Both from vector GELU | 0.637654 | 0.638442 | −0.000787 | 4 |

The changes interact. Adding both individual shifts to the original gap would predict −0.002597. We observed −0.000787. Restoring either component on its own also left the final embedding farther from the grouped control than using both vector components.

This query was selected because its rank changed. It tells us why a single correction could fail here. We can't estimate a retrieval loss across other queries from it. See the [English pilot](q4-gelu.md#did-rankings-change) for the comparison against ONNX. The [selective correction](q4-selective.md#english-retrieval) recovered the grouped ranking on both indexes. All experimental paths stay in tests.

## Repeat the diagnostic

Follow the [English pilot setup](q4-retrieval.md#check-the-result) to set `EG2_MODEL_DIR`, `EG2_DATA_DIR` and `ORT_DYLIB_PATH`. Adjust the worker counts for the host.

```sh
export EG2_THREADS=4 RUST_TEST_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cargo test --release --locked -j 2 --features cpu,retrieval --lib q4_gate_trace -- --ignored --nocapture
```

The [test](../src/cpu/weights/lookup/requests/trace.rs) verified the token IDs and target order. It reproduced the archived ranks and the target scores and gaps within 1e−12. Both unmixed paths matched their ordinary embeddings bit for bit on every request. We checked every final vector for finite values and unit norm.

The [raw results](../benchmarks/q4-gate-trace-v1.jsonl) include a pair of counts for each gate in execution order, starting with the feed-forward gate and then the per-layer input gate. Each pair counts differing integers followed by differing scales between the two calculations on that run's inputs.

We ran on Linux x86-64 with a Ryzen 7 5700U, AVX2 and FMA, Rust 1.100.1 and ONNX Runtime 1.32.0. The working tree was based on `38e947c`. We loaded one engine at a time under a 4,000,000 KiB address space limit. Peak resident memory was 830,156 KiB. The diagnostic computes both gates and converts both outputs at every step, so we drew no speed conclusions.

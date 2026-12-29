# How we'll compare engines

A result answers one question at a time. For example, how much faster is Q4 image search on this CPU, and did it find the same relevant images?

## References to try first

On CPU, compare with ONNX Runtime and llama.cpp. ONNX Runtime gives us a control using the exact same files. The GGUF comparisons also measure the effect of changing the quantizer. We've run [small ONNX comparisons](cpu-projections.md). We haven't timed llama.cpp locally.

| Grade | Runtime and files | What to check |
| --- | --- | --- |
| Q4 | ONNX Runtime with [ONNX Community](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/main/onnx) | Use `model_q4`, `vision_encoder_q4` and `audio_encoder_q4`. |
| Q8 | ONNX Runtime with the [same export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) | Use the three `_quantized` graphs. The card calls this grade `q8`. |
| Q8 | llama.cpp with [ggml-org GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/main) | Pair the Q8_0 backbone with the Q8_0 multimodal projector file. Check each media path. |
| Q4 backbone | llama.cpp with [Unsloth at 031f0d4](https://huggingface.co/unsloth/embeddinggemma-2-GGUF/tree/031f0d4b35536f69ab3509d4893c923264fcf253) | Inspect the tensor mix in `embeddinggemma-2-UD-Q4_K_XL.gguf`. The listed projectors are Q8_0, F16 and BF16. Score Q4 text and code separately from mixed-grade media. |
| Q4 backbone | llama.cpp with [AtomicChat GGUF](https://huggingface.co/AtomicChat/embeddinggemma-2-GGUF) | Check the AD-Q4_K_M tensor mix. Pairing it with Q8_0 media encoders makes a mixed-grade run. |
| Diagnostic | [EG2 FP32 export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) through native ONNX Runtime | Check preprocessing against [Google's EG2 specification](https://huggingface.co/google/embeddinggemma-2) and measure quantization drift. |

For ONNX include each graph's `.onnx_data` file. For GGUF, `mmproj` contains media components. Verify the loaded tensors and execution provider before timing. A filename alone doesn't tell us which operations run at which precision.

The file listings reviewed in Phase 0 pointed to [ONNX Community da4d251](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/da4d2517b6a48d3de6d480ac2126ef5353c30713/onnx) and [ggml-org 6ea3e3a](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/6ea3e3a309d12a4779cfda98b8c19800d2d5da71). The earlier local test used a different ONNX snapshot. Check the actual file hashes before reusing its results.

Record model revision and file hashes, runtime commit or version, weight formats by component, group sizes, scales, zero points, activation and accumulator types, and any higher precision exceptions. Include the weight size and peak memory. Keep mixed grades separate.

Compare the same weights on both engines whenever possible. If we also change the quantizer, publish a separate comparison against the original release. That result includes both changes.

## Qualify each runtime

- Start with the pinned EG2 prompt, token IDs, pooling and output size. Change just the image, audio or video while keeping the text constant. Verify that the engine consumed the media and that each change affects the output. A [llama.cpp report](https://github.com/ggml-org/llama.cpp/issues/30082) showed how an unexpected request format could silently produce a text-only result. Repeat the check on the exact build and interface we time.
- Use warm in-process calls on the same physical cores where possible. Record CPU affinity, worker counts and whether siblings share a core. The earlier four-thread runs had no explicit core pinning. Measure HTTP, wrappers such as Ollama or LM Studio, and queue time separately from local inference.
- On edge devices, consider ONNX Runtime and LiteRT-LM. The [LiteRT EG2 bundle card](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/blob/main/README.md) lists a Q4 transformer and embeddings, Q8 vision and mixed 2/4/8-bit audio. Check the text-only bundle separately for Q4 eligibility. Keep the full media comparison mixed-grade.
- On Apple Silicon investigate MLX. For concurrent GPU serving investigate vLLM and SGLang. For browser or mobile deployments investigate Transformers.js and MediaPipe. Confirm EG2, available modalities, quantization, device execution and fallback on each build before including it. These are leads for future hardware.

## Extra CPU checks

Keep the [version 1 schedule](suite.md#timing-inputs) intact. For a separate mixed-length pilot, use the same pinned inputs in the same order across engines. Record useful tokens per second, vectors per second, padded tokens and p50/p95 latency. If a scheduler regroups requests, include the wait, restore the original output order and report that run separately. Freeze a corpus and order before scaling to 1,000 chunks.

Start at 16 and 128 tokens. Add 512 tokens, one image, one short audio clip and mixed input when resources allow. Time raw input through the normalized embedding. Report model open, first embedding, first use of each media tower, warm calls and peak resident memory separately. Keep preprocessing and output dimensions equivalent.

## What counts as a win

These are the version 1 targets we chose before testing our engine. The [manifest](../benchmarks/suite.json) holds the values. Use the [suite guide](suite.md) for inputs and sample sizes.

| Measure | Required result |
| --- | --- |
| Recall@10 and nDCG@10 | Each lower confidence bound on the score difference exceeds −0.005 on a 0 to 1 scale |
| Single request | Lower confidence bound on median latency speedup is at least 1.25× |
| Batch of four | Lower confidence bound on throughput speedup is at least 1.25× |
| Slow requests | Upper confidence bound on our p95 latency divided by reference p95 is at most 1.05 for each batch size |

The half percentage point margin defines similar retrieval quality. A 1.25× latency speedup means a 100 ms request finishes in 80 ms. The p95 limit keeps a faster median from hiding long waits.

Score each grade, device, task and output size separately. A claim about a whole workload needs both speed checks and both quality checks. For a narrower claim name the exact case. If a required case is missing, leave the broader claim open.

Start at 768 dimensions. Repeat quality checks at 512, 256 and 128 with the same truncation and normalization on both sides. Keep prompts, decoding, resize rules, audio resampling, frame selection, timestamps and token budgets identical. Follow the [processor documentation](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2).

## Quality comes first

1. Compare token IDs, media features, masks, positions and pooled vectors on fixed inputs. Verify finite values and unit norms. Repeat alone, in a batch and in a different order.
2. Use held-out queries with relevance labels. Keep calibration inputs separate. Compare Recall@10 and nDCG@10 per task, plus changes in the top results. Use exact vector search to remove index variability.
3. Test both a freshly embedded corpus and queries against an existing reference index. A model can rank well against itself while breaking compatibility with stored vectors.
4. Use every query and the full corpus. For each metric subtract the reference score from ours per query, then average. Check both index modes against every eligible same-grade reference. Keep individual results visible.

Cosine similarity helps debug individual vectors. It can't establish retrieval quality. A gain on text can't offset a loss on audio.

## Timing

- Use the same machine, power mode, device, memory budget and concurrency. Tune each runtime fairly. Log thread counts, drivers, execution providers and fallback operations.
- Report cold startup and weight packing separately. Warm up each engine. Alternate run order and repeat until results are stable. Synchronize GPU work before stopping the timer.
- Measure single requests and batched indexing. Report median and p95 latency, requests per second, batch sizes, input lengths, repetitions and uncertainty. Include preprocessing, transfers and final output in end-to-end timing. Also time model execution separately.
- Compare against the fastest eligible same-grade baseline for each device and workload. Publish each competitor's result. Compute latency speedup as reference time divided by our time. Reverse the ratio for throughput.
- A speed claim needs a quality pass and a repeatable gain above the agreed target. Mark missing comparisons as untested. Report CPU and GPU results separately.

For each timing case, warm up each runtime with three untimed requests. Run 20 paired blocks of five requests per engine, alternating which engine goes first. That's 100 measured requests per engine at each batch size. One request returns either one or four vectors. Use one request in flight. Compute throughput as total vectors divided by total elapsed seconds. Use nearest rank for p95.

## Handling uncertainty

Use 10,000 paired bootstrap draws with seed 20261228. Resample query groups for retrieval and whole timing blocks for speed. Keep captions for the same target together. For queries with several targets, group by query ID. Draw as many groups as the original sample with replacement. Compute the full statistic on each draw, keeping the same sampled IDs for all engines. For timing, reselect the fastest eligible baseline for the primary measure on each draw and compare tails with that same engine.

Use the 5th percentile for a one-sided 95% lower bound and the 95th for an upper bound. These are per-comparison bounds. If a bound misses its threshold, don't claim a win. Mark an interval spanning the threshold as inconclusive. Publish the raw scores and sample sizes. Any larger follow-up needs a new plan fixed before running it.

## Earlier local observation

An exploratory run used ONNX Runtime 1.32.0 and the cached Q4 backbone at revision `daa72c51243991dfcaf9f9137d2c573d8f7790c0`. With eight Ryzen threads and synthetic IDs, requesting INT8 activations changed median inference from about 23 to 19 ms at 16 tokens and from 109 to 122 ms at 128 tokens.

This suggests testing different kernels by input size. The run excluded preprocessing, media, Q8 and retrieval evaluation. It sets no production cutoff or speed target.

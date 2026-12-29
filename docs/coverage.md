# What we could test

Last checked on 29 December 2026. This Linux machine has a Ryzen 7 5700U, integrated Radeon graphics and about 13.5 GiB of usable RAM. CPU and GPU share memory.

## Native Rust CPU engine

| Workload | Q4 and Q8 results |
| --- | --- |
| Code, image, sound and mixed requests | [Single-request checks](cpu.md#local-checks) agreed with the matching ONNX vectors to within 0.000002 per coordinate at 768 dimensions. The mixed case includes text, an image, speech and video. |
| Batch with all four requests | Values matched the individual runs. Code repeated on either side of a Bengali request also produced identical vectors at 128, 256 and 512 dimensions. |
| Reusing a loaded engine | The [integration check](../tests/cpu_reference.rs) ran a mixed and code batch, then requested shorter code vectors from the same instance. |
| Short projection change | [Four short inputs](cpu-small.md) matched the previous Rust batch output exactly at both grades. Each also passed the same-grade ONNX vector check. Timing was limited to one code query and a four-item batch. |
| Short text against ONNX Runtime | On four threads, Skadi had lower median latency in [four of eight Q8 cases initially](cpu-compare.md) and [six after changing the cutoff](cpu-projections.md). ONNX Runtime led all eight Q4 cases in both runs. All 768-dimensional vectors agreed to within 0.00000024 per coordinate. |
| Projection cutoff | Both paths gave identical results for 38 sampled backbone matrices at eight row counts per grade. Unequal batches totaling 256 and 257 tokens matched the single requests exactly at Q4 and Q8. We repeated the mixed check at Q4. Repeat Q8 mixed input when the media weights are available locally. |
| Q4 CPU profile | [Two short text cases](q4-profile.md) on four threads. Both runs matched their controls exactly and stayed within the 5% overall timing check. We recorded the Q4 matrix shapes of all three graphs. Media inference and Q8 were outside this study. |
| Q4 combinations | The [Rust replay](q4-research.md#what-the-replay-suggests) tested four hypothetical combinations on saved samples. No new kernel ran. Verify each candidate on hardware before drawing speed or quality conclusions. |
| Q4 FP32 lookup | [38 backbone matrices at 16 and 128 rows](q4-lookup.md) passed the arithmetic checks on Ryzen AVX2. Reversing matrix order changed which individual matrix led. No shape reliably beat panels. We stopped before end-to-end or retrieval testing. |
| Q4 byte lookup | [Ryzen AVX2 results](q4-byte.md) cover both matrix orders, scalar sums, two text cases against ONNX Q4, unequal inputs and one mixed fixture against native Q4. The backbone changed embedding values. Media encoders stayed unchanged. ONNX led both text cases. Keep the prototype in tests pending better speed and same-grade retrieval checks. Other CPUs and Q8 remain untested for this method. |
| Q4 direct W4A8 | [Ryzen AVX2 checks](q4-w4a8.md) covered both scaling choices and matrix orders, two short text cases against ONNX Q4, unequal batches in both orders, one mixed fixture against native Q4 and a batch profile with block scales. All scalar integer checks passed. Embeddings changed. We kept the Q4 media encoders unchanged. Retrieval, other devices and larger cases remain open. This kernel only handles Q4 weights. |
| Q4 grouped W4A8 | [Ryzen AVX2 checks](q4-columns.md) covered 38 projections in both orders, two short text cases, a 146-projection batch profile, unequal inputs in both orders and one mixed request. The checked outputs matched direct W4A8 with block scales exactly. Vision and audio stayed on native Q4. Keep this path experimental until retrieval and formal timing pass. Media speed, Q8 and other devices remain open. |

Still open on this CPU are the rest of the ordinary fixtures, both orders of all predefined batches, intermediate features, retrieval quality and formal paired timing. Full-context inference stays deferred for both grades. We haven't run the engine on other CPUs or any GPU.

## Reference and hardware checks

| Workload | Device and grade | Evidence |
| --- | --- | --- |
| Ordinary requests and batches | CPU Q4 and Q8 | [14 single requests and four batches in both orders](cpu-smoke.md). Includes text, code, image, audio, video and mixed input at 768 dimensions. |
| Frame selection | CPU, both grades share the decoder | The sampled frames and timestamps matched full FFmpeg decodes on the generated clips. |
| Short attention boundaries | CPU Q4 and Q8 | [511 through 514 tokens](onnx.md#check-attention-around-512-tokens) returned normalized vectors. Full and sliding masks matched Rust at every position, including right padding. |
| English, Bengali and code retrieval | CPU Q4 and Q8 | [Six pilots](pilots.md) completed with 32 queries per task at 768, 512, 256 and 128 dimensions. Full corpora remain open. |
| Length validation | Rust, independent of grade | The input builder rejects 8,193 tokens before inference. |
| Packed integer arithmetic | Radeon Vulkan, 4 and 8 bits | [Small wgpu probe](stack.md) matched CPU values. Only unpacking, dot products and readback were tested. |

## Deferred or blocked

| Workload | What happened | When to revisit |
| --- | --- | --- |
| CPU Q4 and Q8 at 8,191 and 8,192 tokens | Full context is deferred. Q4 `media-limit` reached about 5.8 GiB resident and started swapping. Q8 and the long text cases remain untested. | When full context resumes, use the unchanged inputs on a host with headroom or after reducing peak attention memory. |
| Radeon model inference at both grades | The local ONNX Runtime 1.32.0 library listed CPU and Azure providers only. No local GPU provider was available in this build. | Use a compatible runtime or the Rust GPU backend and verify where every model operation runs. |
| Vulkan video scaling | FFmpeg failed to compile a shader. CPU preprocessing works. | Recheck after a driver or FFmpeg change. Include preprocessing in end-to-end results. |
| Other CPUs and GPUs | No runs on other architectures or drivers yet. | Repeat the checks on each available machine with its own resource limits. |

## Still to build or run here

- Compare real media preprocessing with the reference processor. Generated clips alone can't establish agreement on real inputs.
- Add retrieval readers for image, page, speech, sound, video and mixed tasks. Check permissions before loading the recordings and clips.
- Run full retrieval, including both index modes, and paired timing at batch sizes one and four. The [benchmark gates](benchmarks.md) still apply to each grade and workload.
- Check eligible llama.cpp baselines. Keep CPU fallback visible when adding a GPU backend.

Keep moving on local work when a test is deferred. Record the exact test, hardware, grade and reason here before moving on. Link the result when it becomes available.

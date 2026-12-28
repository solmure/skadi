# What we could test

Last checked on 28 December 2026. This Linux machine has a Ryzen 7 5700U, integrated Radeon graphics and about 13.5 GiB of usable RAM. CPU and GPU share memory.

## Native Rust CPU engine

| Workload | Q4 and Q8 results |
| --- | --- |
| Code, image, sound and mixed requests | [Single-request checks](cpu.md#local-checks) agreed with the matching ONNX vectors to within 0.000002 per coordinate at 768 dimensions. The mixed case includes text, an image, speech and video. |
| Batch with all four requests | Values matched the individual runs. Code repeated on either side of a Bengali request also produced identical vectors at 128, 256 and 512 dimensions. |
| Reusing a loaded engine | The [integration check](../tests/cpu_reference.rs) ran a mixed and code batch, then requested shorter code vectors from the same instance. |
| Short projection change | [Four short inputs](cpu-small.md) matched the previous Rust batch output exactly at both grades. Each also passed the same-grade ONNX vector check. Timing was limited to one code query and a four-item batch. |

Still open on this CPU are the rest of the ordinary fixtures, both orders of all predefined batches, intermediate features, retrieval quality and paired performance. Full-context inference stays deferred for both grades. We haven't run the engine on other CPUs or any GPU.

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

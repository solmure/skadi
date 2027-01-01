# Roadmap

Build the CPU engine from the bottom up on the Ryzen 7 5700U. The first [native forward pass](cpu.md) works for both grades. Next, check it against the references more broadly, then profile and optimize. Keep full context and other hardware in the [coverage log](coverage.md) for later.

## Phase 0. Decide how we'll judge the engine

- [x] Set the scope for both grades and all modalities.
- [x] Identify [candidate baselines](benchmarks.md) and the main comparison pitfalls.
- [x] Review [recent papers](research.md) and pick the first experiments.
- [x] Pin the [test inputs, datasets, permissions and prompts](suite.md).
- [x] Set [quality margins, speed targets and sample sizes](benchmarks.md) for each grade and workload.
- [x] Choose the [initial stack](stack.md) after checking local GPU compute and all six ONNX graphs.

## Phase 1. Establish a reference

- [x] Build a [Rust CPU reference runner](onnx.md) and check all three ONNX graphs on a mixed request.
- [x] Run the 14 ordinary fixtures and all four batches in both orders at Q4 and Q8.
- [x] Check the [short attention boundaries](onnx.md#check-attention-around-512-tokens) against both ONNX graphs.
- [x] Add a repeatable [retrieval pilot](pilots.md) for English, Bengali and code at all four output sizes.

## Phase 2. Build the CPU engine

- [x] Import the pinned Q4 and Q8 files and decode 32-value blocks with their scales and zero points.
- [x] Implement matrix multiplication, normalization, rotary positions and tiled attention.
- [x] Run the backbone, vision tower and audio tower in Rust. Merge inputs in prompt order.
- [x] Return normalized embeddings at all four sizes. Support independent requests in a batch and reuse loaded weights.
- [x] Compare representative single and mixed requests against the same-grade CPU reference.

## Phase 3. Check and improve the CPU engine

Run the remaining ordinary fixtures, both batch orders and intermediate tensor checks. Compare real media preprocessing independently. Extend the [English Q4 comparison](q4-retrieval.md) to the default engine, both grades and all tasks. Run paired timing with eligible baselines. Keep each grade and modality separate.

We [profiled short requests](cpu-small.md) and split short projections by output column. After the [first text comparison](cpu-compare.md) we [raised the cutoff to 256 rows](cpu-projections.md). Q8 now has lower median latency than ONNX Runtime on six of eight short text cases. Q4 still trails on all eight.

The [Q4 profile](q4-profile.md) found that changing projections alone would require about 2.64× faster projections for one short query and 4.91× for four. Under our four-core estimate, conventional dense FP32 arithmetic alone cannot meet that batch budget.

The [FP32 lookup prototype](q4-lookup.md) lost to panels. [Byte lookup](q4-byte.md) and [direct W4A8 multiplication](q4-w4a8.md) reduced latency for a single 16-token query. Direct multiplication took 35.00 ms against 32.78 ms for ONNX Q4. Batch results varied and retrieval remains open. Keep the prototypes in tests.

[Grouping eight output columns](q4-columns.md) preserved the checked direct W4A8 outputs. On one 16-token query it measured 1.16× and 1.14× the speed of ONNX Q4. The four-query batch still trailed ONNX. The [32-query English pilot](q4-retrieval.md) found no drop in Recall@10 or nDCG@10 with either index. Keep this path in tests while broader checks are open.

The [gate profile](q4-gates.md) led to a [vector GELU trial](q4-gelu.md). It reduced grouped batch time by 15.8% and reached 1.32× the speed of ONNX Q4 on one short query. ONNX still led the batch. One target fell a place against the grouped control and matched ONNX on the existing index.

The [gate trace](q4-gate-trace.md) showed that changes in either integers or scales could cause that rank shift. [Selective GELU](q4-selective.md) restored all 192 grouped pilot embeddings and saved 15.3% of grouped batch time. It reached 1.39× ONNX Q4 speed on the short query. The batch took 155.07 ms against 148.19 ms for ONNX. Keep the kernel in tests while its error allowance remains empirical.

[Preparing attention](q4-attention.md) took longer than the attention call, but reusing rotary tables gave inconsistent results. Keep direct rotations. [AVX2 activation conversion](q4-conversion.md) cut batch time by 18.5% to 19.1% on two runs. The experimental path reached 1.56× to 1.61× ONNX Q4 speed on the short query and 1.15× on the batch. About 10 ms per batch remains to reach 1.25×.

The [English pilot](q4-conversion.md#english-retrieval) confirmed that AVX2 conversion preserved the 192 checked embeddings. [Reusing packed weights across more rows](q4-reuse.md) gave inconsistent results. [Sharing inputs across sixteen columns](q4-wide.md) slowed all eight shapes. Keep the four-row, eight-column kernel.

[Reading attention heads directly](q4-strided.md) cut short batch time by 9.43% to 13.53% against the SIMD control. In the [paired timing check](q4-paired.md) this candidate reached 1.924× ONNX Q4 speed on one 16-token query and 1.265× on four 32-token queries. The batch lower bound barely cleared 1.25×.

The [code retrieval pilot](q4-code.md) found a miss at 256 dimensions against an existing ONNX Q4 index. Rounding the query activations alone reversed the critical pair. Keep the fast candidate in tests. [Leaving one projection group unrounded](q4-rounding.md) missed the error reduction target. [Asymmetric INT8](q4-asymmetric.md) cleared it on the same development inputs.

The [paired AVX2 correction](q4-correction.md) fit the existing storage and time allowance. [Full min-max conversion](q4-minmax.md) roughly halved embedding error but missed the time allowance in both orders. The [follow-up diagnostic](q4-gaps.md) could not reproduce the slowdown with logging off. It found that selective GELU changed all four min-max embeddings relative to scalar GELU.

[Protecting both endpoints](q4-endpoints.md) restored exact agreement on the four inputs. The AVX2 gates still missed the cost target in both orders. [Fusing the gate and down conversion](q4-fused.md) saved 1.41 to 1.55 ms locally but missed the whole batch requirement. The slowdown disappeared in the follow-up. Keep both paths in tests.

Next [check the error from using symmetric conversion after the gates](q4-research.md#next-experiment) and min-max on the other 98 projection inputs.

Compare eligible builds of [llama.cpp and ONNX Runtime](benchmarks.md#references-to-try-first) on the same CPU resources. Keep mixed-length indexing separate from fixed-length latency checks.

Study Q8 separately. Four extra weight bits change the cost of lookup tables, and integer dot products can change activation precision. Keep the [quality and speed checks](benchmarks.md) for each workload.

## Phase 4. Add GPU execution and test other machines

Start with Radeon on this laptop. Verify model execution on the device, record any CPU fallback and repeat the same checks with [eligible GPU references](benchmarks.md#qualify-each-runtime).

Return to 8,191 and 8,192 token inference when full-context testing resumes and a host can run the original inputs safely. See the [memory observations](cpu-smoke.md).

Repeat the suite on other x86 and Arm CPUs and GPUs from AMD, Apple, Intel and NVIDIA as hardware becomes available. Publish a support table with the device, driver, grade, modalities tested and results. Keep untested combinations visible.

## Design

One model definition describes EG2. Keep the public Rust API stable. When adding a second backend, group work around projections, attention, gated layers and pooling so kernels can fuse operations. Use measured data transfers and intermediate allocations to choose the boundaries.

1. The processor prepares text and code, images, sampled video frames and audio. It keeps their order, positions and masks.
2. The vision encoder handles images and video frames. The audio encoder handles sound. Each can run independently until their outputs are needed.
3. The shared bidirectional backbone combines the inputs. Pooling, optional truncation and normalization produce one vector per request.
4. The runtime chooses a tested kernel for the device and input shape. Store packed weights separately from the original files.

Use Rust for the runtime, portable CPU code with optional SIMD and wgpu for cross-vendor GPU compute. Verify the full graph on each device. Consider native CUDA, Vulkan or Metal implementations when profiling on that hardware shows where they would help.

This laptop supports AVX2 and FMA but lacks VNNI. Detect instruction sets when opening the engine and select a tested weight layout for the device. Keep x86 VNNI and Arm dot products as separate candidates until tested. Measure packing time and memory. Don't assume a GPU has fast integer dot products or that it can overlap work with a CPU sharing its memory bandwidth.

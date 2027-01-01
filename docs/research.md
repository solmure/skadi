# Research notes for Q4 and Q8

Reviewed 28 December 2026. We revisited T-MAC and QServe on 29 December and checked gate activations on 30 December. This list uses the 2025 and 2026 conference publication years. It includes a CPU paper from EuroSys alongside the AI and ML systems papers.

Most authors tested other models. An embedding request processes the whole input at once. A speedup for generating one token at a time may disappear when we encode a page or a video.

## What Skadi has tested

Our [CPU baseline](cpu-projections.md) decodes weights to FP32 before multiplication. Its panel size and cutoff came from local engineering work. The [attention code](../src/cpu/math.rs) uses visible token ranges, an idea shared with the masking papers below. We have no paper reproduction results so far.

Our [projection and gate profiles](q4-profile.md) led to an [FP32 lookup trial](q4-lookup.md) using T-MAC's mirror symmetry. FP32 lookup lost to panels at both row counts. [Signed byte tables](q4-byte.md) helped single queries. [Direct W4A8 multiplication](q4-w4a8.md) helped more, but batch results varied. [Grouping output columns](q4-columns.md) preserved the direct W4A8 results and cut projection time in the real batch. The [English pilot](q4-retrieval.md) found no drop in either retrieval metric against ONNX Q4. Broader quality checks remain open.

The [Q4 code check](q4-code.md) found a retrieval loss on an existing ONNX index at 256 dimensions. A control that kept the panel multiply and only rounded activations to INT8 reversed the order of the two competing results. The later layout, GELU, SIMD and attention changes kept that query embedding unchanged. On [independent development inputs](q4-rounding.md), keeping any one projection group unrounded fell short of the 25% target in at least one case.

## What to try first

| Question | First experiment | What could go wrong |
| --- | --- | --- |
| Can we speed up Q4 on the Ryzen? | Compare unpacking weights inside the matrix multiply with a lookup table. Include table setup time. | Setup can cost more than it saves for some input sizes. |
| Can we speed up Q8 on the Ryzen? | Pack weights once. Compare a widening integer dot product with the reference arithmetic on the same tensors. | Some AVX2 instructions can silently clamp intermediate sums. |
| Can the Radeon keep Q4 weights packed? | Unpack a small tile in the GPU kernel. Compare against a separate unpacking step. | Extra instructions and memory pressure can cancel the gain. |
| What changes when we quantize activations? | Try W4A8 and W8A8 separately on every modality. Keep the original weights as a control. | A scale that works for text can damage audio or vision retrieval. |

W4A8 means four bits per weight and eight bits per activation. Q4 alone tells us less. Always check the export. Capture real matrix shapes from the backbone and both media encoders before writing a kernel benchmark.

## What to test alongside multiplication

The [Q4 timing replay](q4-research.md#what-the-replay-suggests) pointed us to the gates first. After selective correction, [attention costs more than both gates](q4-selective.md#where-the-time-went). Pair each idea with the current Rust implementation. Measure the change alone before testing combinations and keep the original input order and output dimensions.

| Area | What Skadi does today | Experiment and reason to stop |
| --- | --- | --- |
| Gates | The [vector GELU trial](q4-gelu.md) saved 28.61 ms per batch. The [trace](q4-gate-trace.md) showed that rounding and scales both mattered for one rank change. | Our [selective correction](q4-selective.md) preserved the grouped pilot results while saving 27.97 ms per batch. Check the error allowance across more inputs before trying fused INT8 conversion. |
| Attention | [Reusing rotary positions](q4-attention.md) gave inconsistent results. [Reading projected rows directly](q4-strided.md) saved about 12 ms in splitting and attention on four short queries. | Both short cases passed [paired timing against ONNX Q4](q4-paired.md). For longer inputs test streaming key tiles with online softmax. Measure peak scratch space, runtime and output error on both sides of the 512-token window. |
| Activation conversion | [AVX2 conversion](q4-conversion.md) preserved every checked block and reduced this part of the batch from 34.04 to 5.18 ms. | All 192 [English pilot embeddings](q4-conversion.md#english-retrieval) matched the selective control. Check broader tasks before promotion. |
| Grouped multiply | [Reusing weights across more rows](q4-reuse.md) missed the 5% cutoff in one order. | [Sharing inputs across sixteen columns](q4-wide.md) halved input broadcasts but doubled weight loads. Both orders were slower. Keep the four-row, eight-column kernel. |
| Unequal batches | Projections already share a flat token buffer. Each sequence has its own attention and positions. | Sorting cannot remove padding we already avoid. Test whether grouping by length improves worker balance enough to cover sorting and waiting. Reject it if p95 regresses beyond the benchmark limit. |
| Loading and memory | The [Rust API](../src/cpu.rs) works in process and loads each media encoder on first use. | Measure first use separately from warm reuse. Try reusable scratch buffers where allocations are costly. Compare memory mapping with verified reads only if startup or resident memory is a problem. Include verification and page faults. |
| Scheduling | Each engine owns a Rayon pool. | Measure wakeup time before changing worker policy. Compare scheduling across sequences with splitting heads or tiles. Count idle CPU use and power as costs of spinning. Keep the machine responsive. |
| Media | FFmpeg decodes inputs. Rust prepares patches and audio features. | Time decode, resizing, normalization and mel extraction separately. Try SIMD and buffer reuse before device offload. Include transfers and compare features, timestamps and mixed outputs. |
| Final vectors | Pooling truncates to the requested size before L2 normalization. It still receives a full projected tensor. | If profiling justifies it, try accumulating the requested prefix during the final projection. Check all four output sizes. Binary or INT8 storage is a separate retrieval experiment. |

## Gate activation

### [Powerformer](https://aclanthology.org/2025.acl-long.543/) · ACL 2025

[Section 4](https://aclanthology.org/2025.acl-long.543.pdf#page=4) studies polynomial approximations for functions such as tanh that flatten near the ends of their range. The authors compose polynomials to control the shape near zero while bounding error across the interval.

We adapted the distinction between the central region and the tails for [EG2's tanh on AVX2](q4-gelu.md). We used range reduction and a seventh-degree Taylor polynomial with a scalar fallback. The paper targets encrypted inference, where polynomial depth matters. Our Ryzen measurements include the fallback and show that tiny changes in GELU can affect activation quantization. This is a separate numerical method and benchmark.

[PolyCom, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/725f5e8036cc08adeba4a7c3bcbc6f2c-Abstract-Conference.html) changes the activation during model training. We ruled it out here because we're running a fixed EG2 checkpoint.

## Low-bit matrix multiplication

### [T-MAC](https://tingcao952.github.io/publication/2025-05-01-eurosys-tmac) · EuroSys 2025

The CPU builds tables of partial sums from the input. Packed weight bits select entries, avoiding a full conversion to floating point. The [implementation](https://github.com/microsoft/T-MAC) is a useful reference for CPU layouts.

The [paper](https://arxiv.org/pdf/2407.00088) uses groups of four input values and 16 table entries. Its AVX2 byte lookup depends on entry precision. It also measures matrix multiplication at 256 input positions, while the end-to-end results measure token generation. Test the cost of building and reading tables across EG2 input lengths. Table work grows with bit width, so Q8 needs its own approach.

### [QServe](https://mlsys.org/2025/papers/b169cc82-482c-58b0-a529-d82a243b0ad2) · MLSys 2025

The authors traced substantial GPU cost to converting low-bit weights and partial sums. They reorganized weights around the instructions used in the W4A8 kernel.

The [paper's layout experiment](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) motivates ordering weights for the instructions that consume them. Our [AVX2 adaptation](q4-columns.md) grouped eight output columns, reused each decoded block across four input rows and avoided a horizontal reduction across output lanes. On the Ryzen, projection time fell from 185.46 to 111.80 ms in the four-query profile. The authors used NVIDIA GPUs and eight-bit activations. EG2 uses bidirectional attention, so the paper's cache for autoregressive decoding doesn't apply.

### [any4](https://proceedings.mlr.press/v267/elhoushi25a.html) · ICML 2025

Four bits can select one of 16 learned values. The authors also built tinygemm to use these tables efficiently on GPUs.

Study the lookup layout. Learning a different set of values changes the quantizer. Keep that experiment separate from tests that reuse community weights.

### [CodeGEMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3151e460c41ba67dc55412861184ef35-Abstract-Conference.html) · NeurIPS 2025

For weights represented by a codebook, the kernel computes dot products with the codebook entries once and looks up the resulting partial sums. Repeated entries can then share work.

Revisit if we test a codebook format. Standard grouped integer weights don't automatically have the reuse that makes this useful.

### [DFloat11](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html) · NeurIPS 2025

DFloat11 compresses BF16 weights and reconstructs their original bits on the GPU. We considered this when the goal was full precision. Set it aside because it doesn't address the cost of running existing Q4 and Q8 weights.

## Activation ranges

### [SpinQuant](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf) · ICLR 2025

SpinQuant learns rotations to reduce quantization error. A separate [comparison in Table 12](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf#page=18) tested activation ranges on LLaMA-2 7B with four-bit weights and four-bit activations. Asymmetric scaling improved the reported averages over symmetric scaling. The authors chose min-max ranges without clipping.

Our [range comparison](q4-asymmetric.md) kept EG2's Q4 weights fixed and used eight-bit activation blocks without learned rotations. Asymmetric scaling reduced mean cosine distance by 47.28% to 57.67% at the target dimensions on eight development inputs. Retrieval remains open.

Our [paired AVX2 correction](q4-correction.md) packs two signed 16-bit fields into each existing correction slot. It passed the time and storage checks with symmetric bytes and zero offset. With [full min-max conversion](q4-minmax.md), mean cosine distance fell by 48.76% to 52.09% at the target dimensions. The batch took 1.752 to 2.147 ms longer than the symmetric control. Most of the extra time was outside projections.

The [follow-up](q4-gaps.md) did not reproduce that delay with logging off. The gate intervals missed the predicted 0.69 ms increase in both orders. The audit did find 34,093 changed scales across 245,760 min-max blocks when comparing selective and scalar GELU.

Our [signed interval test](q4-endpoints.md) protects both endpoints and checks the clamped codes at the edges of each interval. It matched every scalar block and all four embeddings using scalar GELU for 6.312% of values. The AVX2 implementation missed the time allowance.

Our [fused conversion](q4-fused.md) reuses a code when the entire interval rounds to it. It combines the selector and the paired correction layout. This is our own extension. The local saving was 1.41 to 1.55 ms. The whole batch result changed direction in a separate check. Next [test the error of keeping symmetric inputs after the gates](q4-research.md#next-experiment).

## Keeping quality across modalities

### [MBQ](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.pdf) · CVPR 2025

The paper found that language and vision tokens respond differently to quantization errors. It weights their contributions during calibration.

Measure error by modality and layer. A video can contribute many more tokens than a short query. Keep both visible when choosing scales. Test audio separately because the paper studied vision and language.

### [MASQuant](https://openaccess.thecvf.com/content/CVPR2026/papers/Hu_MASQuant_Modality-Aware_Smoothing_Quantization_for_Multimodal_Large_Language_Models_CVPR_2026_paper.pdf) · CVPR 2026

Different modalities can need different scaling factors. The authors learn these factors separately and compensate for their differences with a low-rank correction.

First inspect activation ranges on mixed requests. If a shared scale hurts one modality, test separate scales and count the cost of the correction. The [ONNX Community card](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) flags audio as particularly sensitive to Q4.

### [Accuracy-Performance Trade-Offs in LLM Quantization](https://aclanthology.org/2025.acl-long.1304/) · ACL 2025

The authors compared several eight-bit and four-bit formats across Llama models and tasks. Even formats with the same bit width behaved differently.

Record signedness, activation type and scaling rules in each Q8 run. The paper's generation results can't set our retrieval margins.

## Attention and scheduling

### [FlashMask](https://proceedings.iclr.cc/paper_files/paper/2025/hash/44c624d8f4e802453ad12593b2aa8e38-Abstract-Conference.html) · ICLR 2025 and [FlexAttention](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf) · MLSys 2025

FlashMask stores compact mask boundaries. FlexAttention separates the rules for allowed token pairs from the kernel and skips fully masked blocks.

EG2 has 20 local and four full attention layers in its [shared backbone](https://huggingface.co/google/embeddinggemma-2/blob/main/config.json). Compute valid ranges directly. Match the [reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py) on both sides of each window and across padded requests. Never drop a permitted token.

### [IntAttention](https://mlsys.org/2026/papers/9f7b79bc-6303-54b9-9ebd-640130b1322c) · MLSys 2026

The authors replace floating point softmax with clipping, a small lookup table and integer normalization. They measured gains on Arm CPUs.

Profile the Q8 attention path first. This method approximates softmax, so keep it experimental unless it passes the same-grade quality checks for every affected workload.

### [ElasticMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/87726969ce38e9a676ca1fd4459ba77d-Abstract-Conference.html) · NeurIPS 2025

ElasticMM schedules work by modality and separates encoding from later stages. Its original setting was serving large multimodal models.

Compare sequential and overlapping audio and vision work. Measure contention on shared laptop memory. Preserve the original input order when assembling the results.

## Portability and verification

### [HipKittens](https://proceedings.mlsys.org/paper_files/paper/2026/hash/bc75fa9843a7905bbed9d83895a88f7f-Abstract-Conference.html) · MLSys 2026

The authors organize AMD GPU kernels around tiles and hardware-specific memory layouts. Keep those choices inside the GPU backend. Test on the local Radeon before adopting a tile size from another GPU.

### [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html) · ICML 2025 and [FlashInfer-Bench](https://mlsys.org/2026/papers/da477018-ea01-5706-894f-9f396a8eb950) · MLSys 2026

KernelBench counts a speedup only for correct kernels. FlashInfer-Bench uses real workloads to evaluate and select replacements. Keep a small set of representative EG2 shapes with expected outputs and rerun the [end-to-end checks](benchmarks.md) after changing a kernel.

### [Numerical nondeterminism in inference](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) · NeurIPS 2025

Changing batch size or hardware can change the order of floating point operations. Test identical inputs in different batches and compare retrieval rankings as well as vector differences.

## Two implementation cautions

- [ONNX Runtime's quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) describes saturation in AVX2 unsigned by signed byte products. Test extreme values against a wide accumulator. Reducing the range changes the effective precision and must be disclosed.
- [Google's model card](https://huggingface.co/google/embeddinggemma-2) warns that FP16 can overflow in EG2. For operations that need floating point, start with FP32. Validate any BF16 path separately. A Q4 or Q8 weight label doesn't protect the activation path.

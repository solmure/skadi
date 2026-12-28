# Research notes for Q4 and Q8

Reviewed 28 December 2026. This list uses the 2025 and 2026 conference publication years. It includes a CPU paper from EuroSys alongside the AI and ML systems papers.

Most authors tested other models. An embedding request processes the whole input at once. A speedup for generating one token at a time may disappear when we encode a page or a video.

## What to try first

| Question | First experiment | What could go wrong |
| --- | --- | --- |
| Can we speed up Q4 on the Ryzen? | Compare unpacking weights inside the matrix multiply with a lookup table. Include table setup time. | Setup can cost more than it saves for some input sizes. |
| Can we speed up Q8 on the Ryzen? | Pack weights once. Compare a widening integer dot product with the reference arithmetic on the same tensors. | Some AVX2 instructions can silently clamp intermediate sums. |
| Can the Radeon keep Q4 weights packed? | Unpack a small tile in the GPU kernel. Compare against a separate unpacking step. | Extra instructions and memory pressure can cancel the gain. |
| What changes when we quantize activations? | Try W4A8 and W8A8 separately on every modality. Keep the original weights as a control. | A scale that works for text can damage audio or vision retrieval. |

W4A8 means four bits per weight and eight bits per activation. Q4 alone tells us less. Always check the export. Capture real matrix shapes from the backbone and both media encoders before writing a kernel benchmark.

## Low-bit matrix multiplication

### [T-MAC](https://tingcao952.github.io/publication/2025-05-01-eurosys-tmac) · EuroSys 2025

The CPU builds tables of partial sums from the input. Packed weight bits select entries, avoiding a full conversion to floating point. The [implementation](https://github.com/microsoft/T-MAC) is a useful reference for CPU layouts.

Try this for Q4 alongside a simpler SIMD loop. Measure short queries, batches and long sequences. Table work grows with bit width, so Q8 needs its own approach.

### [QServe](https://mlsys.org/2025/papers/b169cc82-482c-58b0-a529-d82a243b0ad2) · MLSys 2025

The authors traced substantial GPU cost to converting low-bit weights and partial sums. They reorganized weights around the instructions used in the W4A8 kernel.

Try packing once at load time and applying scales while computing each tile. Check the whole request including activation conversion. EG2 uses bidirectional attention, so the paper's cache for autoregressive decoding doesn't apply.

### [any4](https://proceedings.mlr.press/v267/elhoushi25a.html) · ICML 2025

Four bits can select one of 16 learned values. The authors also built tinygemm to use these tables efficiently on GPUs.

Study the lookup layout. Learning a different set of values changes the quantizer. Keep that experiment separate from tests that reuse community weights.

### [CodeGEMM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3151e460c41ba67dc55412861184ef35-Abstract-Conference.html) · NeurIPS 2025

For weights represented by a codebook, the kernel computes dot products with the codebook entries once and looks up the resulting partial sums. Repeated entries can then share work.

Revisit if we test a codebook format. Standard grouped integer weights don't automatically have the reuse that makes this useful.

### [DFloat11](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html) · NeurIPS 2025

DFloat11 compresses BF16 weights and reconstructs their original bits on the GPU. We considered this when the goal was full precision. Set it aside because it doesn't address the cost of running existing Q4 and Q8 weights.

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

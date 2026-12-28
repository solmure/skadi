# Initial stack

The [native CPU engine](cpu.md) uses Rust, Rayon and matrixmultiply. It imports the pinned graphs and external tensors directly. The [ONNX reference](onnx.md), [retrieval pilots](pilots.md) and GPU probe have separate build features.

| Part | Choice | Why |
| --- | --- | --- |
| Reference runner | Rust with native ONNX Runtime bindings | Reuse the published exports and inspect intermediate arrays from Rust. |
| Preprocessing | Rust following the [EG2 processor specification](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2) | Share the same inputs across engines. The fixture runner calls FFmpeg and ffprobe for media. |
| Runtime and CPU | Stable Rust, Rayon and matrixmultiply | Use a bounded thread pool and portable FP32 arithmetic. Keep future SIMD kernels behind runtime feature detection. |
| GPU | [wgpu](https://wgpu.rs/) with WGSL compute shaders | Start with Vulkan on Linux. The same interface covers Metal and DirectX 12. |
| Model import | Rust reader for ONNX protobuf and external tensor data | Keep packed bytes and scales intact. Avoid a general graph interpreter in the engine. |
| Other references | llama.cpp for GGUF and the FP32 ONNX export for diagnosis | Drive the native baselines from the Rust runner. |

## What the files contain

We verified both grades of the [ONNX Community export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/da4d2517b6a48d3de6d480ac2126ef5353c30713/onnx) against [the release hashes](../benchmarks/onnx.sha256), including the external weights and tokenizer.

| Graph | Input | Output | MatMulNBits nodes per grade |
| --- | --- | --- | ---: |
| Vision | Pixels and patch positions | Image features, also used for video frames | 113 |
| Audio | Features and validity mask | Audio features | 123 |
| Backbone | Token IDs, mask and three media feature arrays | Hidden states and sentence embedding | 146 |

Both grades use packed matrices with blocks of 32. The `_q4` files specify four bits and the `_quantized` files specify eight. Both also use ordinary matrix multiplies, floating point constants and quantized lookups. Audio includes convolutions. Don't infer an integer activation path from a Q8 filename.

Preserve tensor names, shapes, bit order, group axes, zero points and scales when converting. Record source hashes, offsets and byte counts. Reject unsupported layouts and out-of-bounds data. Check unpacked blocks against the ONNX reference before optimizing. Keep device-specific repacking separate.

## What ran locally

- The Ryzen 7 5700U exposes eight physical cores, AVX2 and FMA. It lacks VNNI. Rust and Cargo 1.100.1 were available.
- Rust wgpu selected the integrated AMD Radeon through Vulkan with RADV RENOIR and Mesa 25.2.8. A small WGSL test unpacked four words at both widths and computed integer dot products. Both outputs matched the CPU. Run `cargo run --locked --features gpu -- probe-gpu` to repeat it.
- A separate FFmpeg Vulkan scaling test failed shader compilation on this host. Decode and prepare media on CPU for the initial comparison. Include preprocessing in both end-to-end times. Track any CPU execution of model layers separately.

The GPU probe checks arithmetic and readback only. Full GPU inference, performance and other devices remain unverified. Query the active device's [buffer and workgroup limits](https://docs.rs/wgpu/latest/wgpu/struct.Limits.html) before allocating. Split weights into smaller buffers as needed. Report software adapters explicitly. Never count a CPU fallback as a GPU result.

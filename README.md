# Skadi

Skadi is a Rust inference engine for [Google's EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2). Our goal is faster inference on modern CPUs and GPUs while preserving the retrieval quality of each quantized model.

The Cargo package is `solmure-skadi`. Import it as `solmure_skadi` in Rust and run `skadi` on the command line.

The [native Rust CPU engine](docs/cpu.md) runs Q4 and Q8 end to end, including mixed requests. It reads the pinned weights directly. You can use the Rust library or the command line without installing ONNX Runtime.

In a [small text comparison](docs/cpu-projections.md#end-to-end-check) on a Ryzen 7 5700U, Skadi had lower median latency than ONNX Runtime in six of eight Q8 cases and none at Q4. We still need to measure retrieval quality and performance across modalities.

## Run the engine

Point `model` at the local [EG2 export](docs/cpu.md#model-files). The mixed example uses FFmpeg and ffprobe.

```sh
cargo build --release --locked --features cpu
work=$(mktemp -d)
target/release/skadi fixtures --output "$work/inputs"
target/release/skadi cpu "$model" q4 "$work/inputs" all 4 768
```

The [coverage log](docs/coverage.md) separates native results from the [ONNX reference](docs/onnx.md) and [retrieval pilots](docs/pilots.md).

## Run the checks

Use stable Rust and Cargo from the repository root. The media check needs FFmpeg and ffprobe. The GPU probe is optional.

```sh
cargo test --locked
cargo run --locked -- fixtures
cargo run --locked -- fixtures --check-media
cargo run --locked --features gpu -- probe-gpu
```

## What counts as a win

| Our engine | Compare with | What must hold |
| --- | --- | --- |
| Q4 | Official or community EG2 Q4 | Clearly faster with similar or better retrieval quality |
| Q8 | Official or community EG2 Q8 | Clearly faster with similar or better retrieval quality |

Each grade has to stand on its own. FP32 helps us diagnose errors. It doesn't set the quality target for Q4 or Q8.

A faster text query is useful. It tells us little about a video search. We'll publish speed and quality by modality, device and grade. If the only way to get a meaningful speedup is to give up quality at the same grade, we'll stop.

## What the engine needs to handle

- Text in multiple languages, code, images, audio and video
- Mixed inputs such as a photo and a question, with one embedding for the whole input
- The full 8,192 token budget shared across modalities
- Normalized embeddings at 768, 512, 256 and 128 dimensions
- CPU and GPU execution across vendors, starting with a Ryzen 7 5700U and its integrated Radeon GPU

We target EG2 only. The original EmbeddingGemma 300M is outside the project.

## Where to start

- [Roadmap](docs/roadmap.md) covers the current phase, design choices and next steps.
- [Benchmark plan](docs/benchmarks.md) explains how we'll compare speed and quality.
- [Test suite](docs/suite.md) lists the datasets, prompts and offline checks.
- [Implementation choices](docs/stack.md) records the initial stack and local hardware checks.
- [Research notes](docs/research.md) link each paper to an experiment or a reason to wait.
- [Agent guide](AGENTS.md) covers how to work in this repository.

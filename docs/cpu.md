# Native CPU engine

The Rust engine runs EmbeddingGemma 2 on CPU. It supports text, code, images, speech, other audio, video frames and mixed requests. It uses FFmpeg and ffprobe for media. Text and code only need the Rust build and model files.

## Model files

Use the [pinned ONNX Community export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/da4d2517b6a48d3de6d480ac2126ef5353c30713). Keep `tokenizer.json` at the root. Under `onnx/` keep the `.onnx` and `.onnx_data` files for each component you need.

| Grade | Backbone | Images and video | Audio |
| --- | --- | --- | --- |
| Q4 | model_q4 | vision_encoder_q4 | audio_encoder_q4 |
| Q8 | model_quantized | vision_encoder_quantized | audio_encoder_quantized |

The engine checks [file hashes](../benchmarks/onnx.sha256) as it loads each component. A different revision needs a layout review. The CPU build reads ONNX as a file format. All three forward passes run in Rust without ONNX Runtime.

## Command line

Build with stable Rust. The example uses four threads. Choose a count that suits the current machine. The default is one.

```sh
cargo build --release --locked --features cpu
model=/path/to/embeddinggemma-2-ONNX
work=$(mktemp -d)
target/release/skadi fixtures --output "$work/inputs"
target/release/skadi cpu "$model" q4 "$work/inputs" all 4
target/release/skadi cpu "$model" q8 "$work/inputs" code,text-bn 4 256
```

Each name selects an entry from `requests.json`. Comma-separated names form a batch. The runner prints one JSON line per request in order. The default output size is 768. You can also request 512, 256 or 128. Each vector is normalized after truncation.

For your own inputs, put a file like this in an input directory with the referenced media. Pass that directory and the name `trip` to the CPU command. Use the [suite prompts](suite.md#preparing-the-inputs) once. The engine preserves the order of parts. It samples video frames without sound. Include a separate audio part for the soundtrack.

```json
{
  "trip": {
    "parts": [
      {"text": "task: search result | query: Find the morning train"},
      {"image": "station.png"},
      {"audio": "announcement.wav"},
      {"video": "platform.mp4"}
    ]
  }
}
```

Remove generated fixtures when done. Keep your original media and model files.

## Rust library

Enable the `cpu` feature on the `solmure-skadi` package. Keep one engine alive to reuse its tokenizer, weights and worker pool. It loads the vision and audio encoders on first use.

```rust
use solmure_skadi::{Engine, Part, Request};
use std::path::Path;

fn encode(model: &Path, inputs: &Path) -> anyhow::Result<Vec<f32>> {
    let mut engine = Engine::open(model, "q4", 4)?;
    let query = Request {
        parts: vec![Part::Text("task: search result | query: morning train".into())],
        total_tokens: None,
    };
    let result = engine.embed(inputs, &query, 768)?;
    Ok(result.values)
}
```

Use `engine.embed_batch(inputs, &[&query, &document], 768)` to encode independent requests. The backbone shares projections between requests. Each request has separate rotary positions, attention and pooling. The engine splits large batches at request boundaries to keep each group within 8,192 total tokens. It never shortens a request.

## What runs

- The [importer](../src/cpu/weights.rs) reads the original Q4 or Q8 blocks, scales and zero points. Embedding lookups unpack individual rows. For up to [256 input rows](cpu-projections.md), workers split the output columns and unpack small groups of weights as needed. Larger projections still expand a full matrix. The [math code](../src/cpu/math.rs) uses matrixmultiply for FP32 products and Rayon for parallel work.
- The [vision tower](../src/cpu/vision.rs) processes valid patches, applies two-dimensional rotary positions and pools 3 by 3 groups. The [audio tower](../src/cpu/audio.rs) subsamples log mel features and applies local attention, clipping and depthwise convolutions. Each audio part supports up to 30 seconds.
- The [backbone](../src/cpu/backbone.rs) merges the features with token embeddings. Its 24 layers alternate groups of five sliding layers with one full attention layer. The sliding window includes keys up to 512 positions on either side. Attention processes up to 128 queries at a time.

The [short CPU check](cpu-small.md) records the first local timing comparison. The current paths both use FP32 arithmetic after unpacking. Direct packed kernels and full performance comparisons are still ahead.

## Local checks

On 28 December 2026 we ran a release build on Linux with Rust 1.100.1 and a Ryzen 7 5700U. We used four threads, one grade at a time and a 4,000,000 KiB process address space limit. We compared each native 768-value vector to its [same-grade ONNX Runtime 1.32.0 reference](onnx.md).

| Check | Q4 | Q8 |
| --- | ---: | ---: |
| Largest absolute coordinate error across code, image, sound and all | 0.00000197 | 0.00000090 |
| Mixed request tokens | 820 | 820 |
| Peak resident memory for the four-request batch | 938 MiB | 1,305 MiB |

In both grades the batch `all,code,sound,image` returned the same values as four single requests. The mixed request used 266 image rows, 49 audio rows and 480 video rows. Shorter output sizes were also checked with code and Bengali inputs. These checks don't establish retrieval quality or speed.

Run the small checks without weights first. The optional comparison uses the [reference library setup](onnx.md), local weights and fixture tools. Repeat with the other grade when available.

```sh
cargo test --locked --features cpu
export EG2_GRADE=q4 EG2_MODEL_DIR="$model" EG2_THREADS=4
cargo test --locked --release --features cpu,onnx --test cpu_reference -- --ignored
```

Full-context inference remains deferred. See [coverage](coverage.md) for the remaining tests.

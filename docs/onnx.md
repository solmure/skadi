# EG2 reference runner

This is the CPU reference runner. Rust prepares the inputs, calls native ONNX Runtime and checks the outputs. A single ordinary text or code case only loads the tokenizer and backbone. The smoke suite and media requests load all three sessions. No Python installation is needed.

## Run a mixed request

Use stable Rust, the [fixture tools](suite.md) and a native ONNX Runtime CPU library. The tested library was 1.32.0 on Linux x86-64. Point `ORT_DYLIB_PATH` at the library file, including its filename. The build doesn't bundle it.

Use a local copy of [ONNX Community at da4d251](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/da4d2517b6a48d3de6d480ac2126ef5353c30713). The root must contain `tokenizer.json` and an `onnx` directory with the graph and external data for the backbone, vision and audio. See [file hashes](../benchmarks/onnx.sha256) for exact names. The runner reads local files only.

Here is a Linux example. Use a fresh directory for the generated inputs. Choose a thread count that leaves the host responsive. The default is one.

```sh
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so.1.32.0
model=/path/to/embeddinggemma-2-ONNX
work=$(mktemp -d)
cargo build --locked --features onnx
target/debug/skadi fixtures --output "$work/inputs"
target/debug/skadi onnx "$model" q4 "$work/inputs" all 2
```

The case named `all` puts text, a page, speech and four video frames in a single request. A named case prints a JSON record containing the embedding. Other examples include `text-bn`, `source`, `sound` and `video-audio`. Look up cases in [suite.json](../benchmarks/suite.json).

## Check one grade at a time

```sh
target/debug/skadi onnx "$model" q4 "$work/inputs" smoke 2
target/debug/skadi onnx "$model" q8 "$work/inputs" smoke 2
```

The smoke command checks 14 individual requests and four padded batches in both orders. It checks the prompts and input order against the embedded manifest. It reuses the prepared media features for the batch checks. Only the backbone is batched. The output is one JSON record per request or batch, with vectors omitted. Setup time goes to standard error.

We deferred `media-limit` after the [memory test](cpu-smoke.md). Skip it for now. It pads the prompt with ordinary text tokens before EOS to reach 8,192 tokens including the image. The runner drops the processor and media sessions before running the backbone and disables the ONNX CPU memory arena for this case. A single full attention matrix can take 1 GiB.

Remove the generated inputs after the run. Keep only compact results and the hashes needed to repeat it.

## Check attention around 512 tokens

Use the same library and model directory as above. Only the tokenizer, backbone graph and its external data are needed for this check and the [retrieval pilots](pilots.md).

```sh
cargo build --locked --features boundaries
target/debug/skadi boundaries "$model" q4 2
target/debug/skadi boundaries "$model" q8 2
```

The runner embeds synthetic sequences of 511, 512, 513 and 514 tokens one at a time. Each JSON line includes the vector for future comparisons. It also extracts the two attention masks from the pinned graph in memory. It compares every bias value against the portable Rust rule, first at the original length and then with right padding to 514. Only the mask check uses padding. The short inputs exercise offsets through 513 in both directions.

## What the checks mean

- Each image uses a budget of 280 soft tokens and each selected frame uses 140. The actual count reflects the aspect ratio. We record frame indices and timestamps. The pinned processor has timestamp text disabled.
- Audio uses 16 kHz mono samples, a 320-sample Hann window, 160-sample hop, 512-point FFT and 128 HTK mel bands. The current runner accepts one clip of up to 30 seconds per audio part. It rejects longer clips.
- The encoders return 512 values per media token. The runner verifies row counts against the placeholders and checks for nonfinite features. A 768-dimensional output must have unit norm within 0.0001.
- The minimum dot product between batched and single outputs must exceed 0.999. This catches broken alignment. Retrieval quality needs the [held-out tasks](suite.md).
- `prepare_ms` includes media decoding and encoder execution. `total_ms` also includes backbone execution. Both exclude session setup. These are single observations in a functional test. Use the [benchmark protocol](benchmarks.md) for speed claims.

## Reproduce the checks

```sh
cargo test --locked --features onnx
cargo test --locked --features onnx sampled_frames_match_full_decode -- --ignored
```

The second check requires FFmpeg. It verifies selected pixels and timestamps against complete decodes of the tiny local fixtures. Independent agreement with the reference processor on real media still needs testing, particularly bicubic resizing and audio resampling.

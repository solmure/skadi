# Test suite version 1

The [manifest](../benchmarks/suite.json) pins every source revision, split, prompt and scoring setting. The [benchmark plan](benchmarks.md) defines a passing result. A fixture check only tests the inputs.

## Run the small checks

Use stable Rust and Cargo from the repository root. Cargo embeds the manifest in the runner and rebuilds it when the file changes. The media check also needs FFmpeg and ffprobe with the flite, drawtext and testsrc2 filters.

```sh
cargo test --locked
cargo run --locked -- fixtures
cargo run --locked -- fixtures --check-media
```

The media check creates two images, short speech, seeded noise and two silent clips in a temporary directory. It decodes them and removes them on exit. To keep inputs for one run, replace `--check-media` with `--output PATH` using a new scratch directory. Use the same files and expanded `requests.json` for every engine. Record their hashes, FFmpeg build and fonts since rendering can differ across machines.

The smoke suite has 15 requests, including all four input types in one sequence. Use the order in `parts`. Run each alone and the listed batches in both orders. Compare output shapes, finite values, masks and normalization against the matching reference.

Use the [short boundary checks](onnx.md#check-attention-around-512-tokens) now. The full-context cases stay in the suite for later.

- Build backbone inputs at the listed token counts using BOS, repeated ordinary text token IDs and EOS. Use the first non-special ID from encoding `train` without special tokens. Count both endpoints. Check offsets 511, 512 and 513 in both directions against the reference mask.
- For `media-limit`, preserve every media and prompt token. Fill the remaining slots immediately before EOS with the same ordinary ID until the total reaches 8,192. Require an explicit length error at 8,193. Never silently crop a benchmark input.
- These cases test limits and padding. Exclude them from retrieval scores and from timing claims about natural data.

## Held-out retrieval tasks

Each link opens the source card. Use the commit in the manifest when loading data. Counts are expected queries and corpus items. Check them before a run.

| Task | Source | Queries | Corpus | Usage |
| --- | --- | ---: | ---: | --- |
| English counterarguments | [ArguAna](https://huggingface.co/datasets/mteb/ArguAna) | 1,406 | 8,674 | CC BY-SA 4.0 |
| Bengali passage search | [MIRACL](https://huggingface.co/datasets/mteb/MIRACLRetrieval) | 411 | 297,265 | CC BY-SA 4.0 |
| Python code | [CodeSearchNet](https://huggingface.co/datasets/mteb/CodeSearchNetRetrieval) | 1,000 | 1,000 | MIT card, preserve source notices |
| English caption to image | [WIT](https://huggingface.co/datasets/mteb/WITT2IRetrieval) | 1,000 | 685 | CC BY-SA 4.0 card, check individual files |
| Question to page | [ViDoRe ArxivQA](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled) | 500 | 500 | CC BY-SA 4.0 |
| Transcript to speech | [FLEURS](https://huggingface.co/datasets/google/fleurs) | 350 | 647 | CC BY 4.0 |
| Caption to sound | [Clotho](https://huggingface.co/datasets/mteb/clotho_t2a_v2) | 5,225 | 1,045 | Conditional on [caption and recording terms](https://zenodo.org/records/4783391) |
| Caption to video | [WikiVideoCaption Mini](https://huggingface.co/datasets/mteb/WikiVideoCaptionMiniIT2VRetrieval) | 1,000 | 985 | Per-file attribution |
| Photo and caption to video | Same clips and labels | 1,000 | 985 | Per-file attribution |

Keep these splits out of tuning and calibration, including Bengali dev. Use separate development inputs for tuning. Keep credits, license records and any required notices with local data. Verify permitted use before downloading. Skip a restricted task when permission is missing and report the gap. Keep third-party data out of git.

## Preparing the inputs

Use [Google's prompt conventions](https://huggingface.co/google/embeddinggemma-2) exactly once. Use the manifest's search prefix for text queries and the code prefix for code searches. Format text and code targets with the document template. Use the supplied title or filename and fall back to `none`. Leave media unprefixed.

Use the source relevance labels with three adjustments for our tasks.

- Pair each ViDoRe query with the page image in its row. Use row indices as stable IDs. Never include answer fields in an embedding.
- For FLEURS, take the normalized transcript in column four of the English test TSV once per sentence ID. Every recording with that ID is relevant. Use the filename for the recording ID.
- For the video task use only the caption as the query. For mixed retrieval put the image first and the prompted caption second. Both use the original relevance labels and silent videos. The caption-only variant is a local task.

Use the reference processor defaults for images and audio. For video select up to 16 frames at equal intervals across the clip. For N decoded frames take K = min(N, 16) and frame floor((i + 0.5) × N / K) for each i from 0 through K − 1. Preserve presentation timestamps and use 140 soft tokens per frame. Disable further frame sampling. This is a fixed local workload. Report it separately from runs at other sampling rates.

Rank by descending dot product of normalized vectors, breaking ties by ascending UTF-8 bytes of the string ID. Relevance above zero counts for recall. For nDCG use gain 2 raised to the relevance score minus one, discounted by log2(rank + 1) with ranks starting at one. Treat missing labels as zero. Flag missing positives or count mismatches before scoring.

## Timing inputs

Time query and corpus encoding separately for every task. Order each side by SHA-256 of the UTF-8 string `20261228/task-id/side/item-id` with side `query` or `corpus`. Break ties by ID. Cycle through this order to form consecutive batches. Reset to the start after warmup. Use the same schedule across engines. Disable result and media feature caches.

For large corpora, stream one shard at a time and compute exact top ten results in blocks. A resource-limited pilot can use the first 32 queries and their positives plus the first 128 other targets in that order. Label it a pilot. It can't replace the full suite.

See [pilot commands and results](pilots.md) for the three tasks supported by the Rust reader so far.

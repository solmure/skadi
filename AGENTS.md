# Working on Skadi

Use `solmure-skadi` for the Cargo package, `solmure_skadi` for Rust imports and `skadi` for the executable. EG2 refers to the EmbeddingGemma 2 model.

Read the [project goals](README.md) and [roadmap](docs/roadmap.md) before changing the design. Check the [benchmark plan](docs/benchmarks.md) before making performance claims. The [research notes](docs/research.md) explain which ideas we've considered.

## Keep the goal in view

- Target EmbeddingGemma 2 only. Keep text, code, images, audio, video and mixed inputs in scope from the first test fixtures.
- Compare Q4 with Q4 and Q8 with Q8. Use FP32 to debug. Name the precision of the backbone, vision encoder and audio encoder separately.
- Preserve prompts, media sampling, input order, masks, pooling and output dimensions. Report any changes to the quantization scheme.
- Keep a portable implementation for every optimized operation. Detect hardware features at runtime. Keep local tuning out of default build flags.
- Test on real hardware before claiming support. Say when a GPU run used the CPU for any model operations.

## Start performance work with a research question

The current engine is our control. Read the [research notes](docs/research.md) and the [active experiment](docs/q4-research.md) before choosing an optimization.

1. Identify a measured bottleneck and estimate how much faster that part must get to affect the whole request. Use the current engine for this estimate. Avoid open-ended tuning of threads, tile sizes or cutoffs.
2. Check the original papers. Favor peer-reviewed work from the last two years at leading AI and systems venues. State which idea we are testing, what differs on EG2 and what evidence would disprove our prediction. For an original idea, explain how it differs from the closest work.
3. Before coding, record the prediction, control, inputs, costs, quality checks and stop condition. Use a small Rust experiment on real EG2 shapes. Change one thing at a time so we can tell what helped. Include setup and conversion costs.
4. Record the outcome, including negative or inconclusive results. Link the code and measurements. Distinguish a paper we read, an idea we adapted and a result we reproduced. Keep experimental paths separate until validated. Apply the [benchmark plan](docs/benchmarks.md) before claiming a win.

Use engineering work to establish controls, test a prediction or carry a proven idea into the engine. Routine fixes, correctness checks and maintenance can proceed directly.

## Work in small steps

Build from the bottom up on the local CPU. Keep the Rust engine usable without ONNX Runtime. Use the pinned exports as data and the separate ONNX runner as a reference. Check each new operation as you add it. Once the end-to-end path works, widen the comparisons before tuning. Keep GPU work and other machines on the [roadmap](docs/roadmap.md).

For engine changes run `cargo test --locked --features cpu`. Use the [native CPU guide](docs/cpu.md) for release builds and the optional same-grade comparison. Check a mixed request and a batch with different sequence lengths when changing the forward pass.

Check the working tree first and preserve other people's changes. Keep performance changes easy to measure separately. Run the checks that apply and report what you couldn't test.

Write commit messages in plain English. Start with a capital letter and describe the change directly. Skip prefixes like `feat:`, `fix:` and `chore:`. For example, use `Speed up short CPU requests`.

Use Rust for the runner, model import, preprocessing, tests and inference engine. Keep Python packages, scripts and interpreter requirements out of the development and runtime paths. Use Cargo for dependencies and keep `Cargo.lock` in version control.

Run `cargo test --locked` and `cargo run --locked -- fixtures` to check the [test manifest](benchmarks/suite.json). Add `--check-media` after `fixtures` to generate and decode the fixtures in temporary storage. For GPU changes, run `cargo test --locked --all-features` and `cargo run --locked --features gpu -- probe-gpu` on suitable hardware. See the [suite guide](docs/suite.md) for dependencies.

Keep the dataset pins, scoring rules and sample sizes fixed during comparisons. Version any changes before a new run and explain why. Use the [initial stack](docs/stack.md) as a starting point and check device limits on each host.

For reference inference changes, follow the [ONNX checks](docs/onnx.md). Run `cargo test --locked --features onnx` and the separate FFmpeg comparison. Start media checks with a single mixed request. For mask or scoring changes, test the `boundaries` or `retrieval` feature too.

Skip full-context inference for now, including `media-limit` and the 8,191 and 8,192 token runs. Keep length validation and the smaller boundary checks. Preserve the full model limits and the original cases for later.

Update the [coverage log](docs/coverage.md) when a test passes, fails, gets skipped or can't run safely. Record the device, grade, workload, reason and what would let us try again. Distinguish missing hardware from unfinished code. Keep working on the parts we can build and verify locally. A deferred test stays open until someone runs it.

Update the roadmap when a decision or milestone changes. Keep docs conversational. For a new paper, include its venue, year, source link, useful idea and limits. Keep published numbers separate from local measurements.

## Keep the machine responsive

Tailor every operation to the machine you're using and its current workload. This includes builds, tests, downloads, data preparation, profiling and benchmarks. Never assume settings from a previous run or another machine are safe here.

- Before heavy work, check CPU load, available RAM, swap activity, free disk space and any container or job limits. For GPU work, check device capabilities and available memory. Count memory shared by the CPU and GPU only once.
- Leave room for the operating system and other work. Set build jobs, test workers, inference threads and batch sizes together. Several workers can each start their own thread pool or load their own copy of the model.
- Start with a small run and measure peak usage before scaling up. If resources are tight or unknown, run one job at a time. Split large suites into smaller runs while preserving each test's inputs.
- Monitor long runs. If swapping grows, memory or disk runs low, the machine overheats or it becomes sluggish, pause or stop your own jobs and retry with a lighter workload. Leave other people's processes alone.
- Record resource limits and any changes to benchmark settings. If a test can't run safely as specified, report the gap and keep any smaller trial separate from the requested result.

## Track disk use and clean up

At the start and end of each work cycle, record filesystem and repository usage. On Linux run `df -B1 .` and `du -sh .`. Use equivalent commands on other platforms.

Reuse existing model files when possible. Put temporary downloads, unpacked weights, build outputs and profiles in a dedicated scratch directory. Track any new caches outside the repository too.

Clean up your own temporary files after each cycle, including failed runs. Leave existing caches, model files and user work alone. Keep weights, media datasets and build artifacts out of version control. Check the final diff and explain any material increase in disk use.

# Can a different Q4 multiply close the CPU gap?

We completed the [first two profiles](q4-profile.md), [FP32 lookup](q4-lookup.md), [byte lookup](q4-byte.md), [direct W4A8](q4-w4a8.md) and [grouped W4A8](q4-columns.md) on 29 December 2026. Grouped W4A8 led on one short query. ONNX Q4 led on the batch. Keep panels as the default while we check retrieval and speed.

## How much time do we need to save?

In our [four-thread Ryzen 7 5700U run](../benchmarks/cpu-compare-v2.jsonl), ONNX Runtime led all eight Q4 text cases. To reach our 1.25× target at those observed speeds, Skadi needs to remove 51.1% to 57.5% of total call time. Start with two cases that have different amounts of weight reuse.

| Q4 input | Skadi | ONNX Runtime | Target time | Time to save |
| --- | ---: | ---: | ---: | ---: |
| One 16-token query | 55.35 ms | 33.83 ms | 27.06 ms | 28.29 ms |
| Four 32-token queries | 280.01 ms | 150.50 ms | 120.40 ms | 159.61 ms |

Divide ONNX time by 1.25. Use median latency for one query. For batches use mean time per batch because the target is vectors per second. These estimates guide the experiment. The [formal comparison](benchmarks.md) still requires confidence bounds, tail latency and retrieval scores.

## First experiment

Instrument the current Rust engine for the two cases above. Record the total time for each call and the elapsed time around its 146 backbone projections. Count parallel workers once by timing the enclosing call. Check instrumentation overhead against a run with timing disabled. The [old profile](cpu-small.md) predates the panel path and cannot answer this question.

For each call, subtract projection time from total time. If even that remainder misses the target across repeated runs, a projection change alone cannot close the gap. Identify the next major cost before building a kernel. Otherwise estimate the required projection speedup by dividing projection time by the time left in the target after other work.

Our prediction is that the remaining time fits both budgets. Use the same short text inputs and four CPU threads. Warm up each case three times with timers off and three times with timers on. Run four paired blocks of five calls per mode, reversing which goes first each block. Check all vectors against the untimed control. If the two modes differ by more than 5% overall, investigate the measurement before using its estimate.

For each candidate speedup, divide each call's projection time by that factor and add back the rest of that call. Find the smallest factor that meets the budget using the median for singles and the mean for batches. Report the range across blocks. This assumes uniform gains across all projections and unchanged costs elsewhere.

## Follow-up on the time outside projections

Our first profile left 82 ms outside projections in the batch. The remaining 38 ms budget looks too small for dense FP32 arithmetic on four cores. Before testing a kernel, repeat the same protocol and group the gaps between projections by the operations in [one backbone layer](../src/cpu/backbone.rs). We predict the two gate operations together cost more than the attention interval because they evaluate GELU millions of times in the batch. Reject that prediction if their combined mean time is lower. Report the rest separately and check whether the ordering holds across blocks. This is a separate run from the original projection estimate.

## Combining changes

Before implementing fusion, check whether a second improvement could change which projection methods are viable. Use all 20 instrumented calls per case from the [follow-up profile](../benchmarks/q4-gaps-v1.jsonl). Keep its own projection times as the control. Halve the two gate intervals together, the attention interval alone, then both. Recompute each call before taking the single-query median or batch mean. Leave every other cost unchanged.

The 2× assumption is a sensitivity test. It applies to entire intervals, including data movement. We expect halving the gates to save more batch time than halving attention. Check whether either alone lets a 3× projection speedup reach the batch target in every block. If the verdict varies by block, keep it open. Any actual kernel still needs separate numerical and retrieval checks.

### What the replay suggests

These are hypothetical timings from `cargo run --locked --example q4_budget`. Each row uses the same follow-up calls. The first profile gave a different estimate of 4.91× for the batch because its measured times differed. Use 4.40× as the control within this table.

| Intervals taking half the time | Projection speedup needed for one query | Needed for four queries | Batch time if projections run 3× faster | Blocks within 120.40 ms |
| --- | ---: | ---: | ---: | ---: |
| None | 2.47× | 4.40× | 139.75 ms | 0 of 4 |
| Both gates | 2.14× | 2.99× | 120.16 ms | 3 of 4 |
| Attention | 2.22× | 3.19× | 124.02 ms | 0 of 4 |
| Both gates and attention | 1.94× | 2.38× | 104.43 ms | 4 of 4 |

Halving the gates saved more in this model. The gate-only change alongside 3× projections missed one block, so that combination remains open. Measure the gate work first, then attention. Time each change alone and together because fusion can change cache use and move conversion work between stages. The replay cannot predict those effects.

## FP32 lookup experiment

Use the [recorded Q4 shapes](../benchmarks/q4-shapes-v1.jsonl) to compare table setup and lookup cost at 16 and 128 total rows. Begin with the backbone matrices that share an input width of 512 and vary in output width. Report time per output value as well as total time. Then include the other input widths in the 38-projection check. Even removing the two most expensive shapes entirely would miss both targets. Keep a separate question open about how much of the measured gate intervals is spent in GELU.

For the first lookup trial, reuse the deterministic inputs from the cutoff study and the same 38 pinned matrices. Use groups of four, mirrored FP32 sums and a separate zero-point correction per 32 weights. Check a scalar version and an AVX2 version against exact small cases. For each real matrix stop before timing if any output is nonfinite, or if the L2 error relative to the panel output or the maximum absolute error relative to its largest magnitude exceeds 0.00001. These are arithmetic diagnostics only.

Predict that wider outputs reduce table setup time per output at width 512. Check the narrowest and widest cases at both row counts. A useful speedup also needs lower total time than panels in both run orders. Keep packing separate and count table setup, lookup and writing the result in each call. Stop this variant if it loses on every shape.

### Order check

At 16 rows, matrix 2 won all four comparisons in the first trial. It ran first among five 1024 by 512 matrices. Test whether the lead follows position by repeating all 38 matrices at 16 rows, reversing only the order within each shape. Matrix 26 will now go first and matrix 2 last. Use the same four alternating passes. A lead for 26 and a loss for 2 in both orders would support the position explanation. If the result varies, leave the cause open. Keep these samples separate.

The [order check](q4-lookup.md#why-we-checked-the-order) supported the position explanation. Neither order produced a repeatable advantage for a whole shape.

## Byte lookup experiment

Test whether the byte lookup in [T-MAC](https://arxiv.org/pdf/2407.00088#page=7) can reduce the cost of reading and combining table entries. Keep the same EG2 Q4 weights, inputs, 38 matrices, row counts and four paired passes. Compare against panels and the FP32 lookup. Keep separate costs for packing, table construction including quantization, lookups, widening, scaling and writing the output. Count the whole operation in the comparison.

Start with a scalar reference for signed byte entries and wide sums. Check whether table rounding changes the results before adding AVX2 byte shuffles. Require exact integer agreement between scalar and SIMD, including extreme sums. Report the table rounding error separately against FP32 lookup and panels. This is a precision experiment. Keep it outside inference until same-grade retrieval checks pass.

Predict lower lookup time per output than the FP32 prototype. Stop if conversion or reduction erases the gain over panels in both run orders. Reverse within-shape order before following up on a single fast matrix.

For the first byte trial, keep the FP32 prototype's packed codes. Share one dynamic scale across the eight groups in a 32-value block. This is coarser than the paper's per-group example. It allows exact integer sums before scaling. Use the rounded table's own zero entry for the zero-point correction. Test zeros, extremes, mirrored codes and a partial output tile. Reject nonfinite results or any mismatch in integer arithmetic. Record relative L2, peak-relative and absolute output errors without using them as a retrieval pass.

Run panels, FP32 lookup and byte lookup on identical synthetic activations. Reverse the three methods on alternate passes. Also swap which of the two lookups is in the middle for the last pair. Measure the fused loop as a whole. Use a separate diagnostic for its stages so timers inside the dot product cannot distort the comparison. Keep any change to activation precision out of production.

### Follow-up on real inputs

The two matrix orders both favored byte lookup overall. Test all 146 backbone projections together, including slower shapes, to avoid choosing winners from a small sample. Keep media encoders unchanged. Predict a larger saving for one 16-token query than for four 32-token queries, with both still short of the 1.25× target against ONNX Q4. Use the same short texts as the profile. Measure whole warm requests in both engine orders, with three warmups and five timed calls per block. Record opening and packing separately. Compare all 768 coordinates to ONNX Q4 and check unit length. Check unequal text lengths and one mixed fixture against panels. These checks can flag drift but cannot establish retrieval quality. Stop before deployment regardless of speed.

The [request results](q4-byte.md#whole-requests) supported this prediction. Byte lookup saved 22.3% on the single query. Its 1% throughput gain on the batch is too small to rely on. It changed the embeddings and added 97.78 MiB of packed data.

## Direct W4A8 experiment

Test [direct W4A8 multiplication](#separate-integer-experiment) on the same 38 Q4 matrices before tuning table lookup. Byte lookup spent about a fifth of its time building tables. Even eliminating that cost would leave a large gap to the [batch budget](#what-the-replay-suggests). Direct multiplication can reuse unpacked weight tiles across input rows and skip table construction. Predict a larger relative gain against byte lookup at 128 rows than at 16.

Start with per-block scales and the existing Q4 layout. Keep the panel and byte paths as controls. Use both matrix orders and include conversion in every call. Compare drift against panels and require exact integer sums against a scalar reference. Stop if it loses to both controls in both orders. If only some shapes improve, check the whole request before deciding where to use it. Keep the FP32 layout comparison separate.

Use a tile of four input rows so even 16 rows can feed four workers. Decode each original weight block once per tile. Quantize activations symmetrically to ±127 with ties to even. First check per-block scaling, then repeat with one scale per token and the same kernel. Expect smaller projection error with block scales. Time four passes with each method in each position once, then reverse the matrix order within each shape. Check signed extremes including −128, asymmetric zeros and tail rows. Require exact agreement on corrected block sums and scalar outputs before measuring speed. Check the faster promising method on the two short text workloads, an unequal batch and a mixed fixture. Keep this test outside normal inference.

### Follow-up on the batch gap

Both scales improved projection times. Per-token scaling was slightly faster there, while per-block scaling had lower relative L2 on all 76 matrix and row-count pairs. We ran both through the request check. Neither improved batch throughput. Counting the initial and final projections once and the other 36 four times still suggests 23 to 34 ms of savings for block scaling at 128 rows.

Test whether the saving shrinks inside real projections. Reuse the four 32-token queries, panels and block scaling. Measure all 146 projections separately from the remaining time. For each method compare timed and untimed calls, check identical vectors, warm each path and alternate method order in four blocks. Keep three samples per mode and block. If mean timing overhead exceeds 5% in either direction for either path, treat the comparison as inconclusive. If the projection saving reaches 23 ms, check which other intervals grew. Otherwise identify the shapes with smaller savings. This is a diagnostic, separate from the uninstrumented request comparison.

The [real batch profile](q4-w4a8.md#why-the-batch-result-matters) found 6.44 ms of projection savings. The three shapes with 512 outputs took 10.83 ms longer together. Per-block and per-token scaling had similar whole-request times, with smaller embedding changes for per-block scaling on these inputs.

## Grouped output columns

Test a [QServe-inspired layout](research.md#qserve--mlsys-2025) with fixed per-block activation scales. The current AVX2 code reduces each row horizontally for every block. Try grouping Q4 weights from adjacent output columns so a vector carries several independent outputs. Keep the arithmetic, step sizes, zero points and order of FP32 accumulation identical. Compare against the original direct layout and panels. Check exact outputs, tail tiles, packing time, extra memory and conversion cost.

Predict lower total projection time on the real four-query batch, including a reduction in the 79.34 ms spent on the three shapes with 512 outputs. Use the same 38-matrix checks and both orders, then the full batch profile. Stop if a gain on synthetic inputs disappears on real requests. Even recovering all 10.83 ms lost on those shapes would leave a large gap. With other work at 77.78 ms, the 117.02 ms batch target leaves only 39.24 ms for projections, down from 178.15 ms. Keep gate and attention work in scope.

Pack eight adjacent columns per vector. Keep the same four input rows and the existing activation conversion. Pair two groups of four weights in each byte vector. Sum at most eight pairs in each signed 16-bit lane before widening. Check the extreme bound of 30,720, zero points, row and column tails and exact agreement with the original block-scaled path. Compare both layouts against panels at 16 and 128 rows. Use the short text comparison, unequal inputs and one mixed fixture. Profile both W4A8 layouts on the same real batch in four alternating blocks. Keep the 5% logging overhead check. Require equal embeddings across layouts. Record packing separately and leave retrieval open.

### Repeat the short text comparison

The first grouped run took less time than ONNX Q4 on one 16-token query but more time for four 32-token queries. After sharing the weight packing helper between the profiler and request tests, repeat both cases with unchanged weights, inputs, workers, warmups and measurement order. Check whether both results hold in each order. Keep the repeat separate. These small runs do not replace the [formal speed and quality checks](benchmarks.md).

The [grouped layout](q4-columns.md) matched direct W4A8 on the projection sample and the checked embeddings. The real batch profile confirmed the saving. Keep the grouped kernel as the W4A8 candidate. It still changes activation precision compared with native panels.

## Next experiment

Check retrieval before spending more time on this precision change. Start with the [pinned English pilot](pilots.md), 32 queries and 160 targets. Compare grouped W4A8 with ONNX Q4 at all four dimensions. Score both a freshly embedded corpus and the existing ONNX index with grouped queries. Check query and target IDs, record per-query Recall@10 and nDCG@10 and inspect changed ranks. Use the original Q4 reference run as a reproducibility check. If scores drop, trace the affected queries before tuning the kernel. The small pilot can expose a problem but cannot certify quality.

For the next speed study, separate GELU, multiplication and compaction inside the two gate intervals. They took 40.41 ms together in the grouped batch profile. Even removing both would leave the batch above the 114.68 ms target from the first text run. Keep measuring projections and attention alongside gate work.

## Two competing explanations

**Can we reuse sums across output channels?** [T-MAC, EuroSys 2025](https://arxiv.org/pdf/2407.00088) suggests grouping four activations and tabulating their possible sums. Test one table per group and input row, reused across output channels. Use the four weight bit planes as indices and preserve EG2's scale and zero point for each block of 32. We expect wider output matrices to repay table construction more easily. Compare widths at the same input length and include setup in the timer.

Start with FP32 table entries to check the arithmetic. The paper's fast byte lookup uses a different representation. Test reduced precision separately and measure any drift. A slow FP32 prototype alone cannot rule out the byte lookup method.

**Can we reuse decoded weights across input rows?** [QServe, MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) motivates arranging weights for the instructions that read them. Test decoding inside the multiply with the original layout first. Then reorder the same Q4 bytes once for AVX2 and repeat with the same arithmetic. Keep activations in FP32. We expect direct multiplication to gain ground against lookup as more rows reuse a weight tile. Drop the reorder if it adds memory or startup time without a repeatable gain over the original layout.

## Separate integer experiment

Test W4A8 separately from the FP32 lookup and layout experiments. Use the same Q4 weights and compare per-token and per-32-value activation scales. Start with a scalar integer reference. Include activation conversion, zero-point correction and rescaling in the timing. Keep residuals, normalization, softmax and pooling in FP32.

On AVX2, test unsigned Q4 values against signed INT8 activations. Before zero-point correction, two products have magnitude at most `2 × 15 × 128 = 3840`. That fits a signed 16-bit pair sum. Widen before accumulating into i32. With unsigned Q8 the bound becomes 65,280, so the same [saturating pair instruction](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) can lose information. Use a widening or split implementation for Q8 and verify extremes against the scalar result.

Compare standalone conversion with conversion fused into RMSNorm or the gate only after the arithmetic passes. Use the actual EG2 operation order. Reject a precision change that fails the [same-grade retrieval checks](benchmarks.md#quality-comes-first) in any affected modality.

## How we'll decide

- Keep the [portable panel path](../src/cpu/weights.rs) as the control. Capture actual matrix sizes from the backbone, vision and audio encoders. Start with the [38 backbone projections](../src/cpu/weights/timings.rs) at 16 and 128 total rows. Use identical weights, inputs and thread counts. Record any unavailable media shapes.
- Check block decoding, zero points, extreme values and partial tiles against the control. Compare output errors before timing. Investigate drift before moving on. Keep activation quantization out of the layout comparison.
- Use one untimed check and four timed passes per path, alternating which goes first against the control. Count table construction, decoding and output assembly. Report one-time packing, extra memory and cold startup separately. Keep results per shape and time the whole set.
- If a candidate loses in both run orders, record where and why if known. If the order changes the result, mark it inconclusive. For promising shapes, rerun the [end-to-end comparison](cpu-compare.md#how-to-repeat-it) and check mixed and unequal-length batches. A kernel timing alone cannot establish a win.
- Record the hardware, code revision, raw samples, deviations and decision here. Keep the portable fallback. Require same-grade retrieval checks for each affected modality before claiming quality.

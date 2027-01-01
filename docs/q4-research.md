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

## English retrieval pilot

Check retrieval before spending more time on this precision change. Start with the [pinned English pilot](pilots.md), 32 queries and 160 targets. Compare grouped W4A8 with ONNX Q4 at all four dimensions. Score both a freshly embedded corpus and the existing ONNX index with grouped queries. Check query and target IDs, record per-query Recall@10 and nDCG@10 and inspect changed ranks. Use the original Q4 reference run as a reproducibility check. If scores drop, trace the affected queries before tuning the kernel. The small pilot can expose a problem but cannot certify quality.

We expect some top-ten lists to change while the two mean metrics stay within 0.005 of ONNX at each dimension in both index modes. Check this separately for each case. Stop the comparison on a token mismatch, invalid vector, changed sample or failure to reproduce the saved ONNX scores. Keep the original 2,048-token pilot limit. Record which queries moved and inspect score gaps for any change in relevant rank. Run one request at a time and load one engine at a time.

The [English comparison](q4-retrieval.md) matched the prediction. No labeled target fell in rank. One query explains the entire nDCG increase at 768 dimensions. Up to eight of 32 queries changed top-ten membership in a single comparison. Keep grouped W4A8 experimental until we check broader retrieval and timing.

## Gate profile

Separate GELU, multiplication and compaction inside the two gate intervals. They took 40.41 ms together in the grouped batch profile. Even removing both would leave the batch above the 114.68 ms target from the first text run. Keep measuring projections and attention alongside gate work.

Use the same four 32-token inputs, grouped Q4 weights and four Ryzen workers. Our question is whether avoiding row copies deserves a separate kernel before working on GELU. Saving 5% of the earlier 186.88 ms call would take 9.34 ms. Predict that compaction costs less than that and GELU accounts for over 75% of the two gates when measured in separate passes. Require both results in each block before prioritizing GELU.

Compare the usual fused loops with timers off and on. In a third mode split GELU and multiplication into two parallel passes on the same rows. This adds a join and extra memory traffic, so report the difference from fused timing. Include activation conversion in projections as usual. Record opening and packing separately. Warm each mode three times. Use all six orders of the three modes, three calls each per block, and compare mean times. Require finite, identical 768-value vectors, all 24 layers and less than 5% overall change from timing the fused path. Stop on a failed check. This is a diagnostic of Skadi's own code.

The [gate profile](q4-gates.md) confirmed both predictions. Compaction took 1.77 ms on average with fused gates. GELU took 36.01 ms in separate passes. Leave the copy alone for now.

## Vector GELU

Can vectorizing the FP32 `tanh` in [EG2's GELU](../src/cpu/math.rs) save at least 5% of a grouped batch? That would take 9.16 ms out of the 183.17 ms timed control. With 36.01 ms as a rough estimate for GELU, we'd need about 1.34× faster GELU if all other costs held steady.

Start with a Rust arithmetic test. Use the [Powerformer observation](research.md#gate-activation) about the central region and the tails. Keep EG2's existing cubic argument and operation order. Compare a bounded polynomial for the central region and a scalar fallback outside its range with the current FP32 tanh. Keep a portable implementation. Test an AVX2 version only after runtime detection. Count fallback lanes and include their work.

Check signed zero, values around segment boundaries, large magnitudes and the actual inputs to both gates on the four 32-token requests. Record the maximum absolute error before and after multiplication, relative L2 error and changed INT8 values and block scales. Stop on nonfinite results or a maximum absolute GELU error over 0.000001. This is an arithmetic screen. Any change in embeddings still needs same-grade retrieval checks in both index modes.

If the arithmetic passes, time the original fused loops and the candidate with the same grouped projections and compaction. Predict at least 5% lower mean batch time in both orders. Check the single 16-token query, unequal lengths and one mixed request for regressions. Keep the experiment in tests.

Use the symmetry of tanh. For an argument of magnitude at most 10, reduce the exponent in exp(−2|z|) to within half of ln(2) and use a seventh-degree Taylor polynomial. Reconstruct tanh and restore its sign. Larger arguments use the original scalar GELU. This differs from Powerformer's composition of minimax polynomials. The small interval lets us use the same coefficients in portable Rust and eight AVX2 lanes with FMA.

First compare both implementations on a uniform grid from −8 to 8 with spacing 1/65536, adjacent floats at every exponent boundary and the fallback threshold, and the actual inputs from the unchanged grouped batch. Require agreement between portable and SIMD results. Reuse the short text comparison with ONNX Q4, grouped columns and grouped columns with vector GELU. Reverse both engine and case order. Use three warmups and five measured calls per case and order. Repeat the English pilot if vectors change and compare against the saved grouped ranks as well as ONNX.

The [vector GELU trial](q4-gelu.md) saved 15.3% and 16.2% of batch time in the two run orders. It passed the arithmetic screen. The English pilot matched or exceeded ONNX Q4 on both metrics. One relevant target fell from third to fourth against the grouped control when querying ONNX targets. Keep the vector path in tests.

## Gate integers and scales

Why can a change of less than 0.000001 in GELU move a result? Across the four 32-token requests, 57,080 of 245,760 block scales changed, along with 10 integer values. Test whether a few rounded integers explain more of the final difference than the many small changes in scale.

Use the same grouped Q4 control, four short requests and English query 24 as a diagnostic. At each gate compute both sets of activation blocks from identical incoming values. Feed the next projection either both original components, both vector components, original scales with vector integers, or vector scales with original integers. Keep the integer sums consistent with the chosen values. Check the two endpoints against the unmodified runs. Stop if either differs or any vector is invalid.

Predict that restoring just the original integers reduces the final L2 difference more than restoring just the scales. Report each query separately. Recheck the score gap between targets 157 and 138 on the existing 768-dimensional index. Use this query only to explain the observed change. Don't tune the kernel on the pilot. This diagnostic runs both paths, so its time cannot establish a speedup. Keep measuring projections and attention separately for the remaining batch gap.

Use one four-item batch for the short inputs and one separate request for query 24. Compare each result to the ordinary grouped embedding. A smaller L2 distance with original integers and vector scales supports the prediction for that input. Report ties separately. Rebuild the 160 ONNX Q4 target vectors once and verify the saved IDs, scores and ranks for both endpoints. Record changes at each of the 48 gate outputs. Each run uses its own incoming activations as it moves through the layers. The two effects can interact.

The [trace](q4-gate-trace.md) contradicted the prediction on all four short requests. Keeping the original scales was more effective on those inputs. On query 24 keeping the original integers helped more than keeping the scales, but both combinations ranked the target fourth. Neither correction alone recovered the grouped result.

## Selective GELU

Can we preserve both components by running scalar GELU only where a small error could change the chosen peak or a rounded integer? This is our own idea for Skadi's block quantizer. The [Powerformer adaptation](research.md#gate-activation) addressed how to approximate tanh. Here the question is which outputs the following operation can distinguish.

Start with the four 32-token requests and the 16-token query. Use the grouped control and keep the current vector kernel as a second comparison. On identical gate inputs, form a conservative interval around each approximate product using the existing 0.000001 GELU screen, the magnitude of the multiplier and FP32 rounding. Recompute possible block maxima with scalar GELU. Using the resulting peak, recompute values whose intervals span more than one rounded INT8 result. Handle zeros, tied peaks and half-integer boundaries explicitly. Count how often each check needs the scalar path. The screen is an empirical assumption. Test it against every scalar result and stop on a missed interval or any difference in scales, integers, sums or final embeddings.

Predict that fewer than 10% of values need scalar GELU and the corrected batch still saves at least 5% against grouped W4A8 in both orders. The [earlier comparison](q4-gelu.md#warm-requests) leaves about 19.54 ms per batch for checks and corrections at that threshold. The single query has only about 1.45 ms of headroom to retain 1.25× the observed ONNX speed. Count all selection, conversion and correction work. If the arithmetic fails, stop before timing. If it passes, check unequal batches, the mixed request and the English pilot with unchanged settings. Keep these experiments in tests.

Use a radius of 1.125e−6 times the absolute multiplier plus four FP32 epsilons times the absolute approximate product, with a floor of the smallest positive normal FP32 value. This gives the empirical screen some rounding headroom. Include every upper magnitude bound that reaches the largest lower bound, including ties. Then round both ends of each remaining interval with the actual division, multiplication and ties-to-even order. Count the existing scalar tail separately, including overlap with corrections. Compare ONNX Q4, grouped, vector and corrected in that order and in reverse, with three warmups and five measured calls per case and order. Keep the full corrected path in the timer and the exhaustive scalar audit outside it.

### Follow-up profile

Selective correction passed the short arithmetic screen and saved over 14% of batch time in both orders. The measured ONNX Q4 time implies a 118.55 ms batch target. Repeat the paired batch profile with the original grouped gates and the corrected gates. Predict that attention now costs more than both gate intervals together, but even eliminating attention would leave the batch over budget. Check both predictions in each block. Report the projection speedup required alone and with half the attention time. Use the existing four alternating blocks of three calls per mode after warmup. Require matching embeddings and less than 5% overall timing overhead for each method before using the estimates.

The [selective trial](q4-selective.md) needed scalar GELU for 3.18% of values. It matched all 192 grouped embeddings in the English pilot. The [profile](q4-selective.md#where-the-time-went) supported both predictions in every block. Attention took 27.62 ms on average and the gates took 9.57 ms. Even with zero attention time the batch would take 127.92 ms. We still need faster projections.

## Attention preparation

How much of the 27.62 ms goes into preparing the heads? The [backbone](../src/cpu/backbone.rs) scales and rotates rows before it copies queries, keys and values into separate arrays for [attention](../src/cpu/math.rs). It calculates sine and cosine repeatedly for the same position and frequency. Measure the cost before adding a cache.

Use the selective Q4 path with four 32-token requests on four threads. Time normalization, scaling with rotation, splitting the rows, the attention call and appending the output separately. Measure elapsed time around parallel work once. Compare the sum with the whole interval between projections and report the remainder. Keep the masks, position resets and arithmetic unchanged. Alternate logging on and off for four blocks of three calls per mode after warmup. Stop on a changed embedding or if logging changes mean batch time by 5% or more.

Predict that preparation takes longer than the attention call in every block. A 5% batch saving needs about 7.76 ms. If scaling and rotation alone take less than that, skip a standalone rotation cache for this target. Otherwise test reusing one table per frequency set within a request, including construction and memory costs. In either case keep working on the larger projection cost.

The [timings](../benchmarks/q4-attention-v1.jsonl) support the prediction in all four blocks. Preparation averaged 14.17 ms against 12.29 ms for the call. Scaling and rotation took 9.08 ms. That clears the cutoff, but a 5% saving needs almost all that time back.

### Reuse rotary positions

The [EG2 reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py) computes positions once per layer type. Test this directly with EG2's exported frequencies. Use one FP32 sine and cosine table per attention type, sized to the longest sequence and shared across the batch. Build both inside each call. Keep the original operation order and restart positions at zero for each sequence. This changes no visible keys or softmax calculations.

Compare direct rotations with table lookup at both head widths, including the 512-token boundary. Stop on a changed bit. Then compare ONNX Q4, selective GELU and selective GELU with tables in that order and in reverse. Keep the same single and batch cases, three warmups and five measured calls. Predict lower mean batch time in both orders, but less than 5% saved because scaling, the rotation itself and worker joins remain. Report single-query median, temporary bytes and each order. Check the unequal and mixed requests. Require identical embeddings between the two Rust methods. Keep this in tests and move on to projections if it misses 5% in either order.

The [rotation trial](q4-attention.md) saved 1.84% of batch time in one order and cost 1.30% in reverse. The predicted improvement did not hold. Continue with direct rotations.

## Activation conversion

The [38-matrix sample](q4-columns.md#isolated-projections) spent about 4.16 ms out of 25 to 26 ms converting activations. Does conversion still take at least 15% of projection time in every block on all 146 real projections? At 154.96 ms per batch, halving conversion would save 5% overall only if conversion takes at least 15.50 ms. Compare the remaining projection time with the 114.33 ms target implied by this run's ONNX Q4 mean.

Collect the [existing conversion timer](../src/cpu/weights/w4a8/columns.rs) inside each projection. Include allocation, peak search, normalization, rounding, sums and the Rayon join. Use the selective control with direct rotations, the same four 32-token texts and four threads. Warm each mode three times, then alternate logging for four blocks of three measured calls per mode. Check all 146 timers are in order and fit within their projections. Stop on changed embedding bits or at least 5% overall timing overhead. If halving conversion alone could save 5% in every block, test exact SIMD conversion next. Otherwise prioritize the grouped multiply.

Conversion took [34.04 of 108.16 ms](../benchmarks/q4-conversion-v1.jsonl), over 31% in every block. Halving that would clear 5% of total time in every block. Even removing it completely would leave 116.39 ms against the 114.33 ms target.

### Exact SIMD conversion

The [QServe layout adaptation](q4-columns.md#why-the-layout-works) improved the multiply. Here we test our own AVX2 implementation of the existing input conversion. Keep direct rotations, selective gates, four rows per tile and a separate scale per 32 values. Use the original division and multiplication order and round ties to even. Predict at least 2× faster conversion and 5% lower whole batch time in both orders. Include allocation, packing, sums and the worker join.

Check zero blocks, extreme finite values, tiny inputs, rounding boundaries, lane order and partial row tiles. Before timing, compare all activation bytes, sums and scale bits with the portable path on the real short inputs. Stop on any discrepancy. Use the same ONNX Q4, control and candidate order and reverse it. Require identical Rust embeddings on text, unequal and mixed inputs. Repeat the conversion profile with the candidate under the same 5% overhead limit. Keep the code in tests.

The [AVX2 trial](q4-conversion.md) cut conversion from 34.04 to 5.18 ms. Both runs led ONNX Q4 on the short query and the batch. The batch reached 1.15× throughput, leaving about 10 ms to save for 1.25×.

## Packed weight reuse

First repeat the [English pilot](q4-retrieval.md) with AVX2 conversion and compare the embedding bits against the selective control. Keep the sample, both indexes and all four dimensions fixed. Stop on any changed bit. Broader retrieval and speed checks stay open.

Can we reuse the packed weights while they are still in cache? Of the 80.42 ms spent in projections, 75.24 ms went to work after conversion. Cutting 10 ms from this part needs about 1.15× its current speed. The [grouped layout](q4-columns.md#why-the-layout-works) follows QServe's idea of storing weights in consumption order. The [current loop](../src/cpu/weights/w4a8/columns.rs) scans every column group for four input rows before moving to the next four. For 128 rows this visits the same weights 32 times. That counts visits, not reads from main memory.

Test one change to the traversal order. Give each worker a disjoint group of input rows and visit one eight-column group at a time across its four-row tiles. Keep the same packed bytes, AVX2 dot product, accumulation order, activation conversion and row-major output. Include worker scheduling, tail rows and output writes. Compare with the current path on the same eight shapes, four threads, 16 and 128 input rows. Predict more benefit at 128 rows and on the widest projections. Check all outputs against the current kernel before timing. Stop if they differ or if the 128-row sample saves less than 5% in either order. If it passes, measure the whole batch and single query including setup, then check unequal and mixed inputs.

The [QServe paper](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) changes the order of packed weights for GPU instructions. Our question is whether changing the CPU loop order helps while leaving those bytes alone. Grouping rows also changes scheduling. Include a third path that groups rows into the same tasks but still visits all columns for one tile before starting the next. This separates the effect of scheduling from the effect of changing the loop order.

Use the same 38 matrices and synthetic inputs as the [grouped experiment](q4-columns.md#isolated-projections). Split the four-row tiles into at most one contiguous task per worker, rounding up. At 16 rows on four threads each task has one tile, so we expect little effect from loop order. At 128 rows each task has eight tiles. Run all six method orders once per row count, then repeat with matrix IDs reversed inside each shape. Use the median of six full passes for each path. Apply the 5% cutoff against the current SIMD path separately in each matrix order. Report the scheduling control and per-shape times too. A faster run alone cannot establish cache hits.

The [English pilot](q4-conversion.md#english-retrieval) matched every bit of the selective control on 192 inputs. The [projection trial](q4-reuse.md) also passed its arithmetic checks. At 128 rows the traversal took 1.93% longer in the first order and saved 10.47% in reverse. It missed our cutoff. Keep the current traversal and leave whole requests with the new order untested.

## Sharing inputs across sixteen columns

Can we share each activation across twice as many output columns? In the Rust 1.100.1 release test binary, the [AVX2 group loop](../src/cpu/weights/w4a8/columns/avx2.rs) used 32 `vpbroadcastd` instructions for the input bytes of a four-row, eight-column tile per block of 32 inputs. It used four more for the sums. We counted instructions in the compiled loop with `objdump`. These counts don't tell us how much time the CPU spent on them.

Test a two-row, sixteen-column tile. This is a second way to apply the [QServe layout idea](research.md#qserve--mlsys-2025) to AVX2. Keep four FP32 accumulator vectors and the same 32 outputs per tile. Feed each broadcast to two adjacent groups of eight output columns. That could halve input broadcasts, but doubles the number of packed weight vectors read and unpacked for the same number of outputs. Inspect the generated loop for the broadcast count and extra stack traffic before interpreting timings.

Keep the current scheduling, four-row conversion tiles, packed weights and scale order. Each task still owns four rows and computes two at a time. Use the old path for an unpaired group of eight columns. Predict at least 5% less time at 128 rows in both matrix orders. A 5% saving on 75.24 ms after conversion would recover about 3.76 ms of the 10 ms gap. Check partial rows and columns, extreme integer inputs, asymmetric zero points and exact output bits against the current kernel. Stop on any difference.

Use the same 38 matrices, 16 and 128 rows, four threads and both orders as the traversal test. Run six passes alternating which method starts, including conversion, allocation and output stores. Report medians and all samples. Stop if either 128-row run misses 5%. If both pass, repeat the short whole requests, unequal batch and mixed check with the existing SIMD control and ONNX Q4.

The [wider tile](q4-wide.md) halved input broadcasts. It also doubled weight loads and used five vector store and reload pairs on the stack, up from one. All outputs matched. At 128 rows it took 12.19% and 19.91% longer. Keep the four-row, eight-column kernel.

## Read projected attention rows directly

Can attention read the projected rows directly? The [current SIMD profile](../benchmarks/q4-simd-profile-v1.jsonl) spent 28.66 ms between the QKV and attention output projections. The [earlier breakdown](q4-attention.md) spent 3.44 ms splitting rows, then 12.29 ms in the attention call, which also copies each head. We need to save roughly 10 ms per batch. Removing the first copy alone cannot get us there.

Keep the current four-row SIMD kernel, direct rotations and selective GELU. Test one change to the [attention inputs](../src/cpu/math.rs). Pass the projected buffer, head offsets and row stride to the existing FP32 matrix multiply. This would skip the initial split and the later copies per head. Unlike [mask optimizations](research.md#attention-and-scheduling), this changes only how we read the same elements. Keep sequence boundaries, grouped key and value mapping, visible ranges, query tiles, softmax and output assembly fixed. Strided reads or internal packing could cancel the saving.

Predict at least 3% less time per four-query batch in each order, about 3.8 ms at 126 ms. Check the strided reads against the existing path at both head widths, including uneven tiles and lengths 511, 512 and 513. Verify slice bounds and compare each output bit. Stop before timing on a mismatch. Run the same 16-token query and four 32-token queries on four threads, including setup and output assembly. Use three warmups and five timed calls per case with ONNX Q4, the SIMD control and the candidate, then reverse engine and case order. Check the unequal and mixed inputs. Stop on any changed Rust embedding or if either batch order misses 3%. Keep the experiment in tests.

The [first two timing runs](q4-strided.md) passed the 3% cutoff in both orders. Check where the time went before choosing a new control. We predict the split and attention call together save at least 3.8 ms in each order. Run the same four-query batch in four alternating blocks with the SIMD control and direct reads. Use three warmups and three measured calls per method and logging mode per block, warming only before the first block. Include allocation and output assembly. Keep model opening and packing separate. Require exact embeddings and less than 5% change in average time from logging for each method. If the reduction is smaller, report the timing result without attributing the whole saving to copies.

For the [English pilot](q4-retrieval.md), compare all 192 token lists and embeddings against the SIMD control before scoring. Require exact agreement and replay all 128 rows at four output sizes against the saved SIMD results. Stop on a mismatch.

The [paired profile](q4-strided.md#where-the-batch-time-went) measured 11.75 and 11.86 ms less work in the split and attention call. Both logging checks passed. Across the two short timing runs direct reads saved 9.43% to 13.53% against SIMD in the individual batch orders. The [English check](q4-strided.md#english-retrieval) matched all 192 embeddings and 128 saved ranking rows.

## Paired timing against ONNX Q4

Does the lead over ONNX Q4 hold when the engines alternate more often? The [short runs](q4-strided.md#short-requests) reached 1.71× to 1.83× on median single latency. The batch reached 1.25× to 1.28× overall, but two of the four orders missed 1.25×. At the repeat's ONNX time of 145.07 ms the target is 116.05 ms. We measured 116.04 ms. Predict the single query clears the lower bound and the batch remains inconclusive.

Freeze the direct read candidate. Use the same raw inputs, one 16-token query and four 32-token queries, 768 dimensions and four CPU threads. Verify the Rust embeddings against the SIMD control before timing and check each engine against its own reference throughout. Use the [paired timing plan](benchmarks.md#timing) for these two cases only. Run three warmups and 20 alternating pairs of five calls per engine with one request in flight. Keep setup, packing and first calls separate. Check memory headroom before keeping both engines open. Stop if either changes outputs or the host comes under pressure.

Report both orders, the paired bootstrap bounds for median latency speedup or batch throughput speedup and the p95 ratio. Require a lower bound of 1.25× and an upper bound of 1.05 for the p95 ratio. If the batch misses, use its measured shortfall to budget the next optimization. Keep the candidate in tests. This comparison leaves llama.cpp, broader retrieval and other workloads open.

The [paired trial](q4-paired.md) cleared both timing thresholds. Single latency improved by 1.924× and batch throughput by 1.265×. The batch lower bound reached 1.2522×. Our prediction that the batch would remain inconclusive was wrong, though the margin is small. Keep the candidate fixed while checking quality.

## Code retrieval with direct attention reads

Does the same Q4 candidate preserve code retrieval? The [English pilot](q4-strided.md#english-retrieval) matched the SIMD control exactly. That leaves open how the activation conversion and selective GELU behave on code. We corrected a misreading of the [archived scores](../benchmarks/cpu-pilot-v1.csv) before running this check. Q4 found every code target in the top ten at every size. The miss was Q8 at 256 dimensions. Q4 queries 28 and 30 still have room to move up or down.

Reuse the pinned CodeSearchNet pilot with 32 queries, 160 targets and the original seed, prompts, relevance labels and scoring. Run one request at a time on four CPU threads with the existing 2,048-token pilot guard. Stop on a longer input without replacing or shortening it. First reproduce the saved ONNX Q4 scores. Check token IDs and require direct reads to match SIMD bit for bit on every embedding. Stop and investigate a mismatch.

Predict no drop in mean Recall@10 or nDCG@10 against ONNX Q4 at 768, 512, 256 or 128 dimensions for both fresh and existing indexes. Report changed ranks and paired bounds for each comparison. Investigate any lower score before widening coverage. This small pilot cannot settle the [full quality gate](benchmarks.md#what-counts-as-a-win).

The [code pilot](q4-code.md) missed the prediction. Query 28 moved from tenth to eleventh at 256 dimensions with the existing ONNX index. Stop here and investigate before testing another task.

## Why did query 28 miss?

Replay only query 28 and targets 143 and 132. At 256 dimensions target 143 fell behind 132 with a Skadi query and ONNX Q4 targets. We predict the sign first changes between Skadi's default Q4 panels and direct block W4A8. Keep ONNX target vectors fixed. Compare ONNX, panels, direct block W4A8, grouped columns, selective GELU, SIMD conversion and direct attention reads. Record both cosine scores, their difference and whether each query vector matches the previous one exactly. A negative gap on panels or a later sign change would contradict our prediction.

Check the same two targets with Skadi embeddings and both endpoint queries to separate query and target effects. Verify IDs, tokens and the recorded scores and adjacent margins before interpreting the result. Stop if they disagree. This diagnoses one crossing. Don't tune a kernel or choose a cutoff on held-out code.

The sign changed at block W4A8. The first diagnostic incorrectly assumed that target 132 was eleventh in the ONNX ranking. Its gap was larger than the margin to eleventh place. The corrected check verifies the recorded target scores, the exact gaps where both positions are known and the lower bound where the second target was outside the saved list. It also checks both targets at 512 dimensions where they were adjacent.

One control can separate rounding from the change of multiply. Convert the same query activations to block INT8 before each projection, expand the integers with their block scales and pass the result to the unchanged FP32 panel multiply. Predict a negative 256-dimensional gap on the two fixed ONNX targets even with floating-point multiplication. If it stays positive, activation rounding alone doesn't reproduce this crossing. Check block and row order, zero blocks and the final partial tile. This is a quality diagnostic only.

The [rounded panel control](q4-code.md#why-query-28-missed) reproduced the reversal. The labeled target led by 0.000481 on panels and trailed by 0.000114 after rounding alone. All four later optimizations kept the direct W4A8 query bit for bit. Leave this candidate out of the default engine.

## Rounding by projection

Is the rounding error concentrated in one kind of projection? Work on the [development strings](../benchmarks/short_text.rs) only. Leave the held-out retrieval tasks untouched. The [paired timings](q4-paired.md) left just 1.46 ms of headroom on the batch point estimate. We need to know whether a small correction could cover enough of the error to justify testing it.

Use the first four strings at 16 and 32 tokens, four CPU threads and one input at a time. Keep panel multiplication fixed. Compare unrounded panels with all inputs rounded, then leave one projection group unrounded per run. Use the six recurring [backbone projections](../src/cpu/backbone.rs) as separate groups and the first and last projection as two more. Verify both endpoints against the existing controls. Check finite normalized embeddings and record cosine distance to unrounded panels at all four output sizes. Report every input and group, including any regressions.

Predict that leaving the feed-forward down projections unrounded reduces mean distance by at least 25% at both lengths at 256 and 768 dimensions. Their inputs follow a multiplicative gate and share a scale within each 32-value block. If no single group reaches that threshold, drop the idea of targeting just one projection group. Report conversion and projection costs separately. These diagnostics cannot establish retrieval quality or speed. Keep the [benchmark rules](benchmarks.md) for any later candidate.

The [projection study](q4-rounding.md) missed the prediction. Leaving the down projections unrounded reduced mean distance by 23.05% at 32 tokens and 768 dimensions. No group cleared all four checks. Stop the single-group approach. The code retrieval miss remains open.

## Asymmetric activation ranges

Can a different activation range reduce error across all eight groups? [SpinQuant's range comparison](research.md#activation-ranges) motivates testing asymmetric min-max scaling. Our symmetric conversion spends half the integer range on each sign even when one side is much smaller. We can measure the effect without changing the pinned Q4 weights or training on held-out data.

Use the same eight development inputs, one request at a time on four CPU threads. Keep the FP32 panels fixed. Compare unrounded activations, the existing symmetric block control and asymmetric INT8 on all projections. For each block of 32 include zero in the range, divide its span by 255 and round the zero point and codes to nearest even. Bound the codes to 0 through 255. Expand with the same scale and zero point. Preserve all-zero blocks. Check zero, constant, one-sided, mixed-sign and extreme blocks and partial row tiles. Verify input IDs, normalized outputs and both existing controls before comparing.

Predict at least 25% lower mean cosine distance than symmetric rounding at both lengths and at 256 and 768 dimensions. Record every input and all four dimensions, including regressions. Stop this variant if any of the four means misses the cutoff. Record conversion and panel work separately. Before considering a fast kernel, account for the extra weight sums, zero-point correction, packing and memory. The [paired run](q4-paired.md) left only 1.46 ms on the batch point estimate. Keep retrieval data out of this diagnostic.

The [range study](q4-asymmetric.md) passed all four checks. Mean cosine distance fell by 47.28% to 57.67% at the two target dimensions. Every individual prefix improved. We still need to check integer multiplication, retrieval and speed.

## Paired zero-point correction

Can we pay for the activation zero point with the space and instructions we already use for weight correction? [QServe](research.md) motivated the grouped weight layout. Our proposal is to pack the two corrections into pairs of signed 16-bit integers so one AVX2 multiply-add handles both. The [current kernel](../src/cpu/weights/w4a8/columns/avx2.rs) uses a 32-bit multiply for one correction. A separate array of weight sums would add 8.15 MiB.

The [portable check](../src/cpu/weights/lookup/rounding/asymmetric.rs) passed. It matched direct centered multiplication on blocks of 32 at both ends of the code ranges and on a mixed block for every possible pair of zero points.

Compare the current grouped kernel with the paired correction on the same 146 EG2 projections. Use the four development strings at 32 tokens as one batch on four threads. Start with the same signed bytes and zero offset so every integer sum and embedding must match exactly. Test nonzero offsets separately against the portable reference. Keep the four-row, eight-column layout and runtime dispatch. Measure packing time and bytes, conversion and remaining projection time separately. Alternate the order across four blocks with three warmups and three measured batches per method per block.

Predict no growth in packed weights or activation tiles. Stop if the mean extra batch time for correction alone reaches 1.46 ms in both orders or the sizes grow. A mixed result is inconclusive. Even a pass leaves less time for min-max conversion. Measure the complete asymmetric kernel separately before repeating the [paired timing](q4-paired.md) and same-grade retrieval checks.

For each order pool its six measured batches per method. Use projection time minus conversion as the estimate of correction cost. Report the change in conversion, all projections and whole batch time too. Keep logging on for both methods. Warm each method three times immediately before its three measured batches in each block.

The first run passed in both orders but one control batch took 141.68 ms. Keep that sample. Repeat once with the same binary and settings and report it separately. Proceed only if both orders of the repeat also stay below the cutoff.

The [repeat](q4-correction.md) also passed. The paired correction reduced remaining projection work by 0.527 and 0.523 ms in the two orders. Packed weights and tile sizes stayed fixed. The repeat's last two blocks favored the control, so keep the original time allowance.

## Full asymmetric conversion

Can the [asymmetric range](q4-asymmetric.md) keep its accuracy benefit in the integer kernel and still fit the original 1.46 ms batch allowance? The repeat spent 4.835 ms on symmetric conversion. If nothing else changes, min-max conversion must stay under 6.295 ms on that workload. We expect two range reductions and zero-point calculation to cost more than a single absolute maximum.

Compare three test paths on the same Q4 weights. Use the strided symmetric control, the paired kernel with zero offset and the paired kernel with asymmetric activations. Keep the gates, attention, activation tile shape and output dimensions fixed. Reuse the [range probe](../src/cpu/weights/lookup/rounding/asymmetric.rs) as the portable reference. Require identical codes, zero points, sums, scales and integer dots for the new AVX2 path. Check ties, zero blocks, both signs, extreme values and partial tiles. Compare the resulting normalized vectors on the same eight development inputs with the original unrounded panels. Require at least 25% lower mean cosine distance than the symmetric integer control at both lengths and 768 and 256 dimensions. Record all four dimensions and regressions.

Predict the full asymmetric path adds less than 1.46 ms per batch against the original symmetric control. Use the [correction protocol](q4-correction.md#timings) and reverse all three methods between blocks with the zero-offset path in the middle. Report setup time, packed bytes, conversion, remaining projection work and whole batch time. Use whole batch time for this decision. Stop if both orders reach the allowance, if storage grows or if an accuracy check fails. Treat split orders as inconclusive. A pass still needs separate paired timing against ONNX Q4 and same-grade retrieval checks. Keep held-out data out of development.

The [full integer test](q4-minmax.md) cleared all four distance checks and kept storage fixed. It missed the time allowance in both orders. Stop this version. Conversion added 0.550 ms on average. Work outside projections accounted for another 1.252 ms. The zero-offset method always ran in the middle, so its timing alone cannot tell us what caused the gap.

## Time between projections

Can we locate the extra time outside the projections? The slowest order missed the allowance by 0.687 ms. We need to save at least 0.69 ms there to make a new design worth testing. The [selective GELU algorithm](q4-selective.md) makes decisions based on gate values, which change when earlier layers use asymmetric conversion. Predict that the two gate intervals together account for at least 0.69 ms of extra time per batch in both orders. The [attention work](q4-strided.md) and other intervals are competing explanations.

Use the stopped path only as a diagnostic alongside the original symmetric control. Keep the four 32-token development inputs, four threads, gates, attention and packing fixed. Alternate the two methods over four blocks. For each method use three warmups and three measured calls with logging off and again with logging on. Reverse logging order halfway through. Include setup and storage separately. Check normalized embeddings bit for bit against each method's own uninstrumented results.

Use the [existing projection events](../src/cpu/weights/profile.rs) to separate all six gaps in each of 24 layers. Measure feed-forward and per-layer embedding gates, attention, remaining gaps, conversion, other projection work and time outside the layers. Count scalar gate corrections separately from timed calls. Report each order and the difference caused by logging. If logging shifts either method's mean by 5% or more, or the extra time disappears without logging, leave attribution open. Drop the gate hypothesis if either order falls short. Keep retrieval and promotion on hold.

Pool the twelve calls per logging mode for each method to check the 5% limit. Require a positive unlogged min-max overhead in both method orders. Use the six logged calls per method in each order for the gate prediction. Count the two end projections separately from the rest of the work outside the layers.

In the untimed correction audit, also check whether selective GELU preserves the scalar GELU results after min-max rounding. The original selector protects the absolute peak and symmetric rounding boundaries. It may miss the other endpoint of an asymmetric range. Hold the input to each gate fixed and count changed blocks, codes, zero points and scales separately. One difference rules out exact equivalence. This check cannot establish retrieval quality.

The gate audit found six different codes and 34,093 different scales on the min-max path. Run a separate untimed check on the same four 32-token inputs. For each integer path change only selective GELU to scalar GELU across all layers. Predict identical final vectors for symmetric conversion and at least one changed vector for min-max. Check norms, compare the bits of all 768 values and record the maximum absolute difference and cosine distance at all four prefix lengths. Use the same four threads and keep the two packed layouts. A changed vector rules out exact interchangeability for that path.

The [diagnostic](q4-gaps.md) rejected the gate timing hypothesis. The two gate intervals changed by +0.292 and −0.138 ms. The earlier slowdown disappeared with logging off. Leave its cause open. The separate check confirmed that all four min-max vectors changed when we switched gates. All four symmetric vectors matched exactly.

## Portable min-max selector

Can a selector that protects both ends of each range reproduce scalar GELU after asymmetric conversion? This is a correctness study. Our [original selector](q4-selective.md) builds on the [Powerformer adaptation](research.md#gate-activation) and assumes a symmetric quantizer. We now need to protect the minimum, maximum and code boundaries used in the [SpinQuant-inspired range study](research.md#activation-ranges).

Start in portable Rust. Use the existing empirical error allowance to bound each signed product. Include zero in the range. Recompute any product that could set either endpoint, including ties. Once both endpoints are fixed, recompute a remaining value only if the two ends of its uncertainty interval could round to different clamped codes. Use the existing min-max conversion rules. Test zeros, one-sided and mixed blocks, tied endpoints, half steps and extreme finite inputs. Stop if any scalar product falls outside its proposed interval.

Use the same four 32-token development inputs on four threads, one batch at a time. Compare scalar GELU, the current selector and the new selector on identical gate inputs. Require bitwise equality with scalar GELU for every scale, zero point, code, sum and final vector on the new path. Keep setup, packing, gates and conversion costs separate. Record the number of unique scalar lanes and the original fallback count. Two endpoints per 32 values would cost 6.25% before ties and rounding corrections. Predict at most 7% of lanes need scalar work. Stop before a SIMD implementation if either check fails. Keep the stopped path out of retrieval and speed claims.

Count the union of fallback, endpoint and rounding lanes across both gates. Run the arithmetic checks outside the timers. For a small cost estimate use one warmup for each method, then three rounds with a different method first each time. Time the gate intervals and conversion with the existing projection events. These samples are for planning.

The portable selector passed the exact checks on 245,760 blocks and four vectors. It used scalar GELU on 496,397 of 7,864,320 lanes (6.31%). The two gate intervals took 45.82 ms against 39.10 ms for scalar GELU and 9.77 ms for the old selector. The portable version is a correctness reference.

## AVX2 min-max selector

Can AVX2 evaluate the same interval tests quickly enough to justify a full timing comparison? The old selector took 9.77 ms. Allowing the entire [1.46 ms batch margin](q4-paired.md) for this change gives a planning ceiling of 11.23 ms. The portable gates would need to get about 4.08 times faster. This is a screen for further work. The conversion cost still matters.

Use runtime AVX2 and FMA detection with a portable fallback. Vectorize the signed bounds, reductions and interval comparisons. Keep the same scalar corrections, rounding, weights, gates and attention. Check all masks and repaired products against portable Rust, then repeat the scalar block and final vector checks. Stop at any mismatch or more than 7% unique scalar lanes.

On the same four 32-token inputs and four threads, compare the old selector and the AVX2 min-max selector using the paired layout and actual min-max conversion. Alternate methods over four blocks with three warmups and three measured calls per method in each block. Use six samples per method in each order. Predict less than 1.46 ms extra time in the two gate intervals together in both orders. Also record whole batch, conversion, remaining projection time and setup costs. Stop this implementation if both orders exceed or meet the limit. A split result is inconclusive. The old selector is only a cost reference because its output differs.

The [AVX2 selector](q4-endpoints.md) matched every portable mask and repaired product. It also matched all scalar quantized blocks and embeddings. Gate time rose by 1.712 and 1.883 ms against the old selector, missing the cutoff by 0.252 and 0.423 ms. Stop the separate implementation as a speed candidate. Keep the exact checks and both references.

## Fused feed-forward conversion

Can the feed-forward gate produce the next projection's INT8 tiles directly? The selector already determines the range and checks two codes per remaining value. The next projection currently reads the products and converts them again. Reuse a code when both bounds agree and compute the scalar code for repaired values. This extends our [paired layout](q4-correction.md) and [selector](q4-endpoints.md). The idea is to avoid repeating range and code calculations across those two operations.

The feed-forward gate accounted for 1.316 and 1.454 ms of the AVX2 increase. We need to recover more than 0.423 ms in the slower order. In the [earlier symmetric profile](../benchmarks/q4-simd-profile-v1.jsonl), converting inputs to the 24 down projections took 1.80 ms per batch across twelve logged calls. That gives a rough target of a quarter of that cost. Measure the actual min-max cost in the new control.

Change only the feed-forward gate and down projection. Compare the separate AVX2 selector and conversion with a fused version on the same four 32-token inputs and four threads. Keep the per-layer gate, attention and paired weights fixed. Start with portable arithmetic. Require exact masks, packed bytes, zero points, steps, sums and output vectors against the separate implementation and scalar GELU. Include zero and one-sided blocks, ties, signed extremes and short final tiles. Stop on any mismatch.

If the arithmetic passes, time AVX2 after runtime detection. Include tile allocation, packing, joins and any remaining compaction. Record model setup and memory separately. Alternate methods for four blocks with three warmups and three measured batches per method per block. Predict a saving of at least 0.50 ms in feed-forward gate plus down-input conversion in both orders, with no increase in mean whole batch time or packed storage. Stop if both orders miss, and treat split orders as inconclusive. Keep retrieval and speed claims on hold.

The [fusion study](q4-fused.md) matched all 196,608 feed-forward blocks and four vectors. It saved 1.406 and 1.552 ms across the two operations, but the batches took 0.589 and 0.583 ms longer. Stop this version. Keep the arithmetic in tests.

## Down projection diagnostic

Did the extra time come from the projections that read the new tiles? The 146 projections together took 1.491 and 1.793 ms longer after excluding input conversion. The first study kept only that sum. We would need to recover about 0.59 ms to break even. A slower down projection and variation across all the other operations would call for different next steps.

Use the stopped version only as a diagnostic. Predict at least 0.59 ms of extra work in the 24 down projections after conversion in each method order. Use the existing event timestamps and subtract each conversion once. Report the other 122 projections separately. Check again with event logging off as in the [earlier gap study](q4-gaps.md). Keep the four 32-token inputs, four threads, test paths, packing, setup accounting and scalar bit checks fixed. Alternate method order over four blocks, reversing logging order halfway. Use three warmups and three measured calls per method and logging mode in each block.

Leave attribution open if logging shifts either method's pooled mean by 5% or more, or the whole batch penalty disappears in either unlogged order. Reject the down projection explanation if either order falls short. This check cannot overturn the original stop decision or establish a cause such as cache misses. Keep retrieval and promotion on hold.

The [diagnostic](q4-fused.md#did-the-down-projections-take-longer) missed the prediction in both orders. The unlogged batches also lost the earlier penalty. Leave the cause open and stop work on this version.

## Next experiment

Can we keep symmetric conversion immediately after both gates and use min-max everywhere else? This is a new split of the [SpinQuant-inspired range study](research.md#activation-ranges). The original symmetric selector could then stay in place for both gates. That would avoid the [1.712 to 1.883 ms selector penalty](q4-endpoints.md) on a path with only 1.46 ms of headroom. We would give up min-max on the down projections, where [rounding mattered most](q4-rounding.md). Check the error first.

Use the portable Q4 panel probe with scalar GELU. Keep symmetric INT8 on the 24 feed-forward down and 24 per-layer output inputs. Apply min-max INT8 to the other 98 projections. Fix this split before looking at results. Compare with unrounded, all-symmetric and all-min-max controls on the same four strings at 16 and 32 tokens. Verify IDs, all 146 projection choices, finite normalized embeddings and reproduction of the earlier controls. Run four threads and one request at a time. Record setup and conversion separately. This probe only estimates error.

Predict at least 25% lower mean cosine distance from the unrounded Q4 panels than the all-symmetric control at both 768 and 256 dimensions for both lengths. Report 512 and 128 too. Stop if any required comparison misses. A pass would justify a separate integer experiment with exact gate checks and the original batch budget. Keep retrieval data out of this decision.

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

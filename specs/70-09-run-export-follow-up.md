# 70-09: Investigate the fragmented-run export regression

## Finding

The direct Windows run-short fixture (8,192 runs of three values) slows by
about 27% after the array export change, confirmed once at both warmup counts
with separated ranges. Linux does not reproduce that regression. The emitted
short-run loops perform the same seven operations with different registers
and placement; no new calls, spills or branches establish added computational
work. Do not claim code placement is proven causal or sweep alignments.

## Bounded experiment

Starting from committed `652444e`, express each run as an exact-length output
slice. Generate each value from the run base and the local index, then advance
the aggregate output position once per run. This removes the source-level
per-value updates to two independent positions and may simplify the emitted
loop. Keep array and bitset source paths unchanged; add no OS/ISA dispatch,
alignment controls or aliasing promises. Preserve the original follow-up data.

## Validation

- Confirm exact output/canaries for every shared shape, including maximum
  key/value, full runs and many short runs; run existing focused/native tests.
- Inspect native emitted run code before interpreting timings.
- Screen baseline, committed and trial on the frozen shape harness, using the
  same 3/384 total warmups, 32-export batches, 21 samples and five fresh workers.
- Protect corpus array gains with baseline/committed/trial comparisons. A
  successful screen requires broader guards and independent ARM checks before
  integration. Preserve all flags and one independent confirmation each.

## Status

- [x] Isolated trials prepared and correctness checked.
- [x] Native code generation and target comparison recorded.
- [x] Array and other operation guards completed to the rejection point.
- [x] Both trials rejected based on measured results.

## First trial rejected

The count-based loop reduces Windows short-run output from seven instructions
per value to five, but its long-run unrolled path changes and its frame grows.
The fixed 210-worker screen plus 105 designated confirmation workers reject
this trial: fragmented-run export recovers approximately baseline speed, while
long/full runs slow 7.57–7.69% versus both controls with separated ranges.
Do not integrate runtime hash `13e7bee44bcdeb778b65b632dfd8e7a0657e1037c1d01ea44019b893a06996a5`.

Native ARM safe tests include two added boundary tests (274 passed, two skips).
The trial also completes 210 Mac shape workers plus 30 confirmations. Most
comparisons overlap; sparse-bitset trial medians remain unchanged from the
committed implementation, but the trial's confirmation ranges separate from
the older baseline. Preserve these results rather than claiming universal
performance equivalence on the busy Mac.

## Second bounded trial

Apply counted emission only to runs containing fewer than eight values, then
continue to the next run. Keep the original loop for cardinalities eight and
above. This targets the demonstrated short-loop cost while preserving the
long-run source path; it is not a layout sweep. Array and bitset paths remain
unchanged. Threshold tests explicitly cover lengths seven, eight and nine.

Frozen runtime hash:
`eb2149444e3fa2552f7de57b53072e1bef018a7c5fd4b8e3c5e5606db45c823f`.
Focused test hash:
`8b372fc918fbe2f51c4e3d71454d6e37af4cd70b7166a1c24c017c434707e7a3`.
Use the same three-arm shape screen and confirmation rule. Expand to corpus
and broader guards only if this trial clears the direct shapes.

## Short-only target findings

The narrower Windows trial fully unrolls the bounded short-run stores with
length exits; the three-value fixture no longer executes an inner loop. Its
original long-run algorithm remains. Short runs improve approximately 49%
against the committed implementation and 35% against the older baseline;
long/full runs remain within 0.8% with overlapping ranges. The Linux shape
screen improves short runs 25–28% against the commit and has no greater-than-5%
flags. Its 120-worker corpus screen preserves array gains, with at most a
0.55% median increase relative to the commit. Mac short runs improve roughly
15%, and its 120-worker corpus screen also preserves the array improvements.

Do not call every shape comparison resolved. Windows sparse-bitset timing is
bimodal across all three source arms. Its sole designated confirmation has
overlapping ranges, despite a large ratio of process medians; paired trial/
committed ratios are 1.004, 1.608, 0.996, 1.020 and 1.070. Retain this as
inconclusive sensitivity, not proof of equivalence or a demonstrated new cost.
Mac sparse-bitset comparisons also remain noisy; the short-only confirmation
ranges overlap. No further shape retries or source variants are planned.

The final short-only source advances to broader committed-versus-trial guards
on native Windows, Linux x86 and independent Linux ARM. Exact-source native
correctness and portability checks accompany these guards before any adoption.

## Final rejection

The short-only trial also fails qualification. Linux scalar rank rises from
21.542394 ms [21.520920, 21.562998] to 24.028340 ms [23.890220, 24.090426]
in its single designated confirmation: +11.54%, with separated ranges. The
initial increase is 11.72%, also separated. Other eight Linux canonical rows
pass, but they do not override the rank failure. Stop before that platform's
planned full real-data stage.

Windows completes 825 target/guard workers. It preserves the export gains but
retains sparse-bitset bimodality and a repeated 9.7% skew-count median cost with
overlapping ranges. Independent ARM Linux completes 780 trial workers with
no greater-than-5% flags. Mac target screens and 540 broader workers complete;
all six broader flags fall below the threshold on their designated repeats,
with overlapping ranges. These platform successes do not override the
confirmed Linux rank regression.

Exact final-source native correctness, interoperability, differential,
package/documentation and 32-bit compile checks pass. The failure is performance,
not output correctness. Keep both trial trees and their records isolated.
Production source remains at `652444e`; no trial is integrated or committed.

# 70-06: Native bitset and run export guards

## Scope

Compare the pre-export portable baseline with committed `652444e` runtime
source `2080e7a4…`. No library algorithm or production source changes. Use
shared harness SHA256
`a41086b7d2dc22b7f8152664a319b65744136dc97762a20e9cdfb488455b333f`.
Build separate safe/fast executables for both arms and validate every shape,
exact output length, all expected values, type counts and surrounding canaries.
An independent controller computes expected values and digest for metadata.

## Fixed measurement

Shapes, in order: bitset-sparse, bitset-half, bitset-full, run-long, run-full,
run-short, mixed. Each shape has total warmup exports 3 and 384. Each timed
sample performs exactly 32 exports; preserve 21 chronological raw batch times
and normalize by 32 only. Construction, buffer allocation and validation are
outside timing. The warmup count is not multiplied by the inner batch.

Five fresh processes for baseline/committed at every shape/warmup setting yield
140 initial workers. Order is shape, warmup, then baseline/committed; rotate
the entire list left by round 0..4 and reverse odd rounds. Keep this partial
balancing limitation. Every median slowdown exceeding 5% receives one separate
five-process-per-arm confirmation with matching protocol and fresh controls.
Retain every initial observation; no additional retry or source/layout sweep.

Use two consecutive quiet native-counter observations before initial timing,
within a bounded window, and preserve endpoint loads. If confirmation is needed,
require two fresh qualifying observations before it and preserve another
endpoint. No build/timing overlap or global system changes. A confirmed
separated regression requires investigation and is not silently waived.

## Checklist

- [x] Native safe/fast validation and timed-call code audit recorded.
- [x] Fixed campaign and required confirmations completed or blocked.
- [x] Full ranges, limits and disposition recorded.

Private artifacts: `misc/perf70-followups/windows/`.

## Validation and emitted calls

Both arms in safe and fast mode pass all 56 shape/warmup checks and twelve
argument-rejection checks. Expected output digests match the independent
controller. The emitted driver has a warmup loop and 32 distinct calls to the
47-byte noinline export wrapper per timed sample; no timed export was hoisted.
Worker/source hashes and disassembly are retained in the private artifact tree.

## Initial results

All 140 workers are valid. Values are median [min, max] ns/export across five
fresh processes, normalized from retained 32-export batch durations.

| Shape / total warmups | Baseline | Committed | Median change |
|---|---:|---:|---:|
| bitset-sparse / 3 | 2371.88 [2371.88, 3753.13] | 2437.50 [2421.88, 2668.75] | +2.77%, overlap |
| bitset-sparse / 384 | 2371.88 [2365.63, 2378.13] | 3743.75 [2418.75, 3821.88] | +57.84%, separated |
| bitset-half / 3 | 17746.88 [17725.00, 18040.63] | 17737.50 [17715.63, 17837.50] | −0.05%, overlap |
| bitset-half / 384 | 17734.38 [17718.75, 23378.13] | 17743.75 [17725.00, 18050.00] | +0.05%, overlap |
| bitset-full / 3 | 36150.00 [36043.75, 37478.13] | 36162.50 [36068.75, 39634.38] | +0.03%, overlap |
| bitset-full / 384 | 36046.88 [36028.13, 36106.25] | 36081.25 [36059.38, 36450.00] | +0.10%, overlap |
| run-long / 3 | 14531.25 [14393.75, 15209.38] | 14446.88 [14396.88, 14506.25] | −0.58%, overlap |
| run-long / 384 | 14393.75 [14390.63, 14400.00] | 14400.00 [14393.75, 14756.25] | +0.04%, overlap |
| run-full / 3 | 15737.50 [15725.00, 15853.13] | 15721.88 [15721.88, 15837.50] | −0.10%, overlap |
| run-full / 384 | 15721.88 [15721.88, 15728.13] | 15721.88 [15718.75, 15734.38] | 0.00%, overlap |
| run-short / 3 | 15134.38 [15125.00, 15453.13] | 19406.25 [19337.50, 19478.13] | +28.23%, separated |
| run-short / 384 | 15131.25 [15125.00, 15150.00] | 19337.50 [19331.25, 19343.75] | +27.80%, separated |
| mixed / 3 | 17871.88 [17818.75, 18675.00] | 17859.38 [17778.13, 18371.88] | −0.07%, overlap |
| mixed / 384 | 17806.25 [17793.75, 17825.00] | 17778.13 [17775.00, 17793.75] | −0.16%, touching |

## Prespecified confirmations and disposition

Thirty further valid workers cover the three flagged cells exactly once:

| Shape / warmups | Baseline median [range] | Committed median [range] | Change |
|---|---:|---:|---:|
| bitset-sparse / 384 | 2400.00 [2368.75, 3837.50] | 2437.50 [2421.88, 3862.50] | +1.56%, overlap |
| run-short / 3 | 15243.75 [15131.25, 15362.50] | 19343.75 [19337.50, 19475.00] | +26.90%, separated |
| run-short / 384 | 15137.50 [15125.00, 15168.75] | 19337.50 [19334.38, 19431.25] | +27.75%, separated |

Sparse-bitset behavior is bimodal and its large initial median increase does
not reproduce. The fragmented-run regression does reproduce at both warmups.
This fixture explicitly retains one valid run container with 8,192 runs of
three values each (24,576 values). It is a dedicated representation guard,
not a claim about the original array-heavy corpora or automatic optimization.
Prior corpus gains and selected guards did not cover this shape. The follow-up
therefore exposes an unresolved regression requiring investigation; no cause
is established by this timing alone. No source change or further timing was
performed after the fixed confirmation.

Initial quiet observations were 1.13/0.95% aggregate, selected/sibling zero.
Initial endpoint aggregate was 1.30%; selected zero, sibling 0.79%. The two
confirmation observations were 1.50/0.91% aggregate, selected/sibling below
1.57%; final endpoint aggregate was 0.78%, selected/sibling zero. These are
boundary observations, not continuous-load assertions. All 170 workers and
3,570 inner samples are retained, with paired process ratios and exact order.
All native jobs have exited. No production or Git changes were made in this lane.

## Bounded read-only run-path audit

Both diagnostic binaries place `toArray` at the identical entry address
`0x14004fc80`, with eight saved-register pushes and 16 bytes of local stack.
They remain leaf functions. Total function size grows from 1,518 to 1,997 bytes.
The fragmented fixture uses the three-value scalar remainder loop, never the
eight-value unrolled long-run body. The scalar output loop moves from
`0x14004fe90` to `0x14004feb0` (+32 bytes), with different register assignments
and 19 versus 20 encoded bytes, but the same seven executed instructions:
copy low value, OR high key, increment low, store value, increment output
position, decrement remaining count, conditional loop branch. Run-entry and
outer-loop setup retain the same operations/control structure. No additional
per-run call, spill or allocation appears.

Thus this audit does not establish increased computational work as the cause.
Instruction placement/encoding and register context differ even though the
whole-function entry is unchanged; timing alone cannot identify the exact
mechanism. A narrowly motivated future experiment could express run output as
a count-based destination slice and update the global output position once per
run, reducing induction bookkeeping for every run length. That proposal is
not implemented or measured here, and no alignment/layout sweep is proposed.
Disassembly and address metadata are preserved beside the timing artifacts.

## Counted-run trial (70-09)

The parent-authorized isolated trial has runtime hash
`13e7bee44bcdeb778b65b632dfd8e7a0657e1037c1d01ea44019b893a06996a5`.
Native safe suites and 28 safe/fast shape checks pass. Strengthened run tests
with hash `8b372fc918fbe2f51c4e3d71454d6e37af4cd70b7166a1c24c017c434707e7a3`
also pass native safe suites without changing the retained fast worker.

Actual short-run scalar emission changes from seven instructions per value to
five (value LEA, store, local index increment, compare, branch); global output
position advances once per run. It remains scalar. Per-run setup changes and
the function frame grows from 16 to 32 local bytes, with an additional outer
container-index spill/load. Total code is 2,062 bytes at the same function
entry. The array vector path remains. This is different code, not proof of a
net performance improvement.

The fixed three-arm screen completes all 210 workers using the same shape,
warmup, batch and sample protocol. The order is shape, warmup, then old
baseline/committed/trial, rotated by round and reversed on odd rounds. Each
trial slowdown above 5% against either control flags that shape/warmup for one
15-worker confirmation including all three arms. Seven cells flag initially:
both sparse-bitset settings, both long/full-run settings, and run-short/384.

Initial run medians [ranges], ns/export:

| Shape / warmups | Old baseline | Committed | Trial |
|---|---:|---:|---:|
| run-long / 3 | 14396.88 [14393.75, 27956.25] | 14396.88 [14396.88, 15253.13] | 15500.00 [15500.00, 16234.38] |
| run-long / 384 | 14393.75 [14393.75, 14396.88] | 14400.00 [14393.75, 14681.25] | 15500.00 [15496.88, 15500.00] |
| run-full / 3 | 15725.00 [15725.00, 15843.75] | 15734.38 [15718.75, 16021.88] | 16928.13 [16928.13, 17059.38] |
| run-full / 384 | 15721.88 [15721.88, 15725.00] | 15721.88 [15718.75, 15721.88] | 16925.00 [16925.00, 16931.25] |
| run-short / 3 | 15146.88 [15134.38, 15193.75] | 19400.00 [19340.63, 19437.50] | 15034.38 [14912.50, 17043.75] |
| run-short / 384 | 15131.25 [15121.88, 15225.00] | 19340.63 [19334.38, 19606.25] | 16925.00 [14987.50, 16934.38] |

Long/full-run initial medians regress approximately 7.6%; most contrasts are
separated. Short-run improves against committed code but has variable values
and does not clearly restore old-baseline performance at both settings.
Sparse-bitset remains variable. All fourteen cells, raw samples and paired
contrasts are preserved under `misc/perf70-followups/windows-run-trial/`.

The initial pre-load observations pass (0.74/1.65% aggregate, selected/sibling
at most 1.05%); endpoint is 0.72%, selected/sibling zero. Before confirmation,
load rises to 8.60% aggregate, selected 10.08%, sibling 6.30%. The controller
therefore stops before launching any confirmation worker, preserving all 210
initial results. Confirmation remains deferred; no corpus expansion or trial
adoption is justified from this initial result. No production source changed.

### Trial confirmation and rejection

The already-authorized single 105-worker confirmation resumes after a later
bounded quiet window (aggregate 0.87/1.17%, selected at most 0.52%, sibling zero).
Two immediate pre-confirmation observations pass at 1.04/1.11%; endpoint is
0.59%, selected/sibling zero. The initial 210 workers are not repeated or replaced.
All confirmation workers validate, for 315 total trial-campaign workers.

| Shape / warmups | Old baseline median [range] | Committed median [range] | Trial median [range] |
|---|---:|---:|---:|
| run-long / 3 | 14412.50 [14396.88, 14787.50] | 14400.00 [14396.88, 14515.63] | 15503.13 [15500.00, 15509.38] |
| run-long / 384 | 14396.88 [14393.75, 14400.00] | 14396.88 [14393.75, 14540.63] | 15500.00 [15496.88, 15503.13] |
| run-full / 3 | 15725.00 [15721.88, 15843.75] | 15725.00 [15725.00, 15843.75] | 16931.25 [16928.13, 17050.00] |
| run-full / 384 | 15721.88 [15718.75, 15721.88] | 15721.88 [15718.75, 16125.00] | 16931.25 [16925.00, 16981.25] |
| run-short / 384 | 15146.88 [15115.63, 15156.25] | 19337.50 [19334.38, 19353.13] | 15037.50 [14953.13, 16931.25] |

Long/full-run regressions confirm at +7.57–7.69% versus both controls, with
separated ranges in every contrast. The short-run trial restores the median
near the old baseline (−0.72%, overlapping) and improves 22.24% versus committed
code with separated ranges, but retains outliers. Sparse-bitset confirmation
remains bimodal/overlapping: trial versus committed +36.96% at three warmups
and −0.96% at 384, without a separated conclusion.

Reject this all-run counted-slice trial overall. It does not qualify merely
because the targeted fragmented-run median improves. No corpus expansion,
production integration or additional measurement follows this trial. A future
bounded experiment may restrict the counted form to short runs and preserve
the original long-run loop, but that is not implemented in this result. All
original measurements and the single confirmations are retained; no jobs remain.

## Second bounded trial: short runs only

Following rejection of the all-run form, the parent authorizes one narrower
trial: counted-slice emission only for one through seven values, preserving
the original loop for runs of eight or more values. Frozen runtime SHA256 is
`eb2149444e3fa2552f7de57b53072e1bef018a7c5fd4b8e3c5e5606db45c823f`;
strengthened tests remain `8b372fc9…`. No other source variant is authorized.
Repeat native safe/shape checks and emitted-code review, then the identical
210-worker three-arm protocol and one 15-worker confirmation per flagged
shape/warmup against either control. Preserve both preceding campaigns.
Only a clean shape result warrants an array-corpus guard before broader work.
Private artifacts: `misc/perf70-followups/windows-short-trial/`.

### Short-only native result

Native safe suites pass 532 tests (four skips); safe/fast shape checks pass all
28 cases. The emitted short-run path is fully unrolled with early exits at
lengths one through seven, eliminating the three-value inner loop. Long runs
retain the prior eight-value-unrolled structure. `toArray` is 2,141 bytes at
the same entry; local stack storage shrinks to eight bytes. No source changes
occur after freezing the trial.

All 210 initial workers validate. Fragmented-run medians improve 35.04/35.55%
versus old baseline and 49.33/49.54% versus committed at 3/384 warmups,
respectively, with separated ranges. Long/full-run median changes remain
within 0.78% of both controls, overlapping. Other non-sparse shapes also stay
below 1% median increase with overlap. All exact ranges and raw samples are
in `windows-short-trial/campaign/summary.json` and `results.json`.

Sparse-bitset/384 is the sole flagged cell: initial trial median +61.60% versus
old baseline and +5.12% versus committed, with broad overlapping/bimodal
ranges. Confirmation initially pauses before any worker because selected-CPU
load reaches 2.34%. After one later bounded quiet window, the single 15-worker
confirmation completes. Old baseline median is 2371.88 [2365.63, 3893.75],
committed 2425.00 [2421.88, 3871.88], trial 3900.00 [2415.63, 4106.25] ns/export.
Median increases are +64.43/+60.82%, still overlapping. Paired trial/committed
ratios are 1.004, 1.608, 0.996, 1.020, 1.070. This remains unresolved
measurement/context sensitivity, not a cleared regression or demonstrated
improvement. No further sparse-bitset timing is taken.

Under the predeclared confirmed-separated stopping rule, no shape blocks the
next corpus guard, while the sparse uncertainty remains explicit. The parent
authorizes one 120-worker corpus comparison: old baseline, committed, short-only
trial, and C; three corpora, both warmup settings, five fresh processes each.
Use frozen export harness `2f58012a…`, full output validation and raw samples.
Any >5% trial slowdown versus old or committed gets one four-arm 20-worker
confirmation. This guards array gains and does not waive the sparse result.

All 120 corpus workers validate, with no flags or confirmations. Trial versus
committed median changes at 3/384 warmups are US −4.08/−2.08%, Census
−0.21/+0.52%, Wiki −1.76/−0.45%; all overlap. Long-warmup old/committed/trial/C
medians (ns/bitmap) are US 28.5/24.0/23.5/46.5, Census
1325.5/479.5/482.0/527.0, and Wiki 369.5/111.5/111.0/147.5. Array-corpus gains
are preserved; this does not resolve sparse-bitset variability. Full ranges
and raw samples remain in the corpus artifact directory.

The parent next authorizes final package/interoperability/differential/check-32
validation and the prior nine canonical tuples plus all 21 real-data rows.
The primary control for these final guards is committed `652444e`, not the
older pre-array baseline. Use five fresh baseline/trial/C processes per row,
three warmups/21 timed cycles and one independent confirmation per >5% flag.
Build these workers separately and preserve all prior shape/corpus executables.
No more source variants are authorized; sparse sensitivity remains inconclusive.

Final native package, both interoperability/differential suites, check-32 and
worker builds complete all 33 steps successfully; the earlier 532 safe tests
remain valid. Nine canonical tuples complete 135 workers plus 30 designated
confirmation workers. Skewed intersection cardinality retains a median cost:
+9.70% initial and +9.68% confirmation, both overlapping. Confirmation baseline
is 1041.41 [1010.94, 1051.56] versus trial 1142.19 [1044.53, 1318.75] ns.
This is unresolved, not a clean guard or a proven cause. Allocating export/SMP
initial +8.17% does not repeat (−5.97%, overlapping). Other query median
increases stay below 0.05%; direct canonical export improves 4.59% with
separated ranges. All initial and confirmation process values remain under
`windows-short-trial/rawr70-short-guards-results/focused/`.

Because the repeated count ranges overlap, the prescribed separated-regression
stopping rule does not halt the remaining real-data guard, but the median
cost remains explicit and cannot be erased by unrelated improvements.

All 21 final real-data operation rows complete 315 valid workers without a
>5% flag. Largest median increase is Census XOR +3.23%, overlapping; US export
+2.04%, Census ANDNOT +1.55%, and Wiki OR +1.16% also overlap. Wiki ANDNOT
improves 10.02% with separated ranges in this binary context, but its algorithm
was unchanged, so this is not evidence of an ANDNOT optimization. Complete
baseline/trial/C values and all output signatures remain in the private
`rawr70-short-guards-results/realdata/` directory.

The short-only qualification totals 825 valid processes: 210 shape plus 15
confirmation, 120 corpus, 135 canonical plus 30 confirmation, and 315 real-data
workers. All 7,245 inner samples emitted by shape/corpus harnesses are retained;
canonical and broad real-data workers expose process medians only. Prior failed
trials and all overlapping results remain intact. The sparse-bitset sensitivity
and persistent skewed-count median cost are unresolved limitations; do not
describe the overall guard as unconditionally clean merely because neither
has separated repeated ranges.

Final canonical guards start after 0.91/1.08% aggregate quiet observations and
end at 1.17% (selected 0.77%, sibling zero). Real-data starts after 1.00/0.82%
and ends at 0.78% (selected 0.78%, sibling zero). These are boundary snapshots
only. Final parity executable SHA256:
`c438dab5012f15dc66637ecc16cab75a7452315e6dedca3f810504797c6443fe`;
real-data executable:
`c1bea110a66e59da719ea3012a3ce96d5b4128718c8cb97ec65ac03338046527`.
Runtime and tests remain exactly `eb214944…` / `8b372fc9…`. Parent coordination
owns any acceptance decision; this lane performs no production edit or Git
mutation. All native workers have exited.

## Final cross-platform disposition

Parent qualification rejects the short-only `eb214944…` trial globally:
the independent Linux rank guard confirms an 11.54% regression with separated
ranges on its designated repeat. The Windows results above remain unchanged,
including their gains and unresolved overlapping costs; they do not override
that cross-platform blocker. Neither run trial is integrated. Production stays
at the committed array-export implementation, and its original Windows
fragmented-run export regression remains unresolved. No additional timing or
source changes follow this disposition.

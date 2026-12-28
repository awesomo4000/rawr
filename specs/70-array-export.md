# 70: Investigate and improve value export

## Goal

Confirm the remaining x86-64 `toArray` gap against CRoaring after extended
warmup, then qualify a bounded algorithmic improvement if the gap persists.
Value export writes into a preallocated buffer; this is not serialization.

## Scope

Start from the published library implementation at `7f397c8` (documentation
commit `fb5743a` leaves it unchanged). Inspect array, bitset and run emission
and identify corpus container shapes. Keep diagnostic harnesses and personal
test infrastructure in ignored `misc/`. Preserve unrelated working-tree work.
Do not revive rejected intersection or result-capacity candidates.

## Validation

Compare Rawr and C with the same output lifetime, short and extended warmup,
fresh-process repetitions, and full output validation outside timing. Inspect
load before timing; never overlap builds or timing on the same physical host.
Use x86-64 Windows/Linux to confirm the gap and macOS/aarch64 as a guard.
Any candidate needs focused correctness, existing tests/interoperability and
broader operation guards before adoption. Record overlapping ranges as such.

## Checklist

- [x] Inspect export paths and dataset shapes.
- [x] Confirm the baseline gap with controlled warmup.
- [x] Test a justified candidate and one mechanism-led tiny-array revision.
- [x] Record results and adopt the reviewed revision with timing follow-ups.

## Initial source and corpus findings

The cached fixtures built with `fromSorted` are dominated by array containers:
US has 2,221 arrays containing 5,985 values, Census has 1,459 arrays containing
975,104 values plus five bitsets containing 28,757 values, and WikiLeaks has
1,892 arrays containing 275,355 values. There are no run containers in these
source fixtures. Array widening therefore precedes dense-bitset decoding as
the candidate target. Eight-lane blocks cover 99.55% of Census array values,
97.67% of WikiLeaks values and 35.56% of US values.

CRoaring explicitly widens eight u16 lanes into u32 lanes with AVX2 (sixteen
with AVX-512); Rawr expresses array export as a scalar loop. Inspect emitted
code before attributing the gap to missing vectorization. A bounded candidate
would explicitly widen eight lanes, combine the high key and store exactly
eight values, then use a scalar tail. It must preserve tiny-array performance
and output bounds without adding a new aliasing promise to the public API.

## Baseline confirmation and native guard status

The fixed baseline campaigns each completed 90 fresh processes on Windows
and Linux, plus twelve full-output functional checks. Extended warmup preserves
the Census/WikiLeaks deficit: Windows ratios are 2.13x and 2.49x C's time;
Linux ratios are 2.18x and 1.66x. All four comparisons have separated
five-process ranges. Original-worker controls also preserve the gaps.
US Census export is already faster than C on both platforms.

Both x86 binaries emit eight unrolled scalar load/OR/store sequences, without
vector widening. The ARM baseline also emits scalar array stores; the isolated
candidate emits widening NEON operations and paired vector stores. This is an
algorithmic candidate, not an alignment sweep.

The isolated candidate passes native safe unit tests (272 passed, two skipped),
105 interoperability fixtures, the 1,000-case differential test, and five
32-bit compile targets. Eighteen baseline/candidate/C full-output checks pass
on ARM. ARM timings are deferred: a bounded six-observation load gate failed
to obtain two consecutive observations at or below 25% aggregate CPU busy.
No timed candidate samples were collected there, and no production change
has been adopted. Personal infrastructure stays in ignored artifacts.

## First candidate result

Explicit eight-lane widening reduces Census/WikiLeaks export time by roughly
54%/52% on Linux and 64%/67% on Windows. However, US Census regresses by
19–24% on Linux and about 21% in the warmed Windows comparison, with separated
ranges. This candidate is not adopted and does not advance to broader guards.

The Linux tiny-array path gains nine non-padding scalar instructions and an
additional conditional branch before the first value load. It does not execute
vector broadcast setup, and there is no newly identified spill frame. A second
bounded candidate therefore adds an explicit scalar early exit for arrays
shorter than eight values, leaving the vector loop and remainder unchanged.
Its native ARM safe tests pass (272 passed, two skipped); target measurement
and emitted-code review remain separate requirements. Both variants and all
first-candidate results are preserved in ignored experiment directories.

## Tiny-array revision target result

The explicit scalar early exit removes the identified generic-tail setup.
The frozen revision passes all 90 target workers on each x86 platform, with
separated baseline/candidate ranges for every dataset and warmup setting.
Linux improves US Census 40–43%, Census1881 55–56%, and WikiLeaks 53%.
Windows improves them 15–16%, 63–64%, and 69–70%, respectively. Census export
is now approximately C parity or better; WikiLeaks beats C in these fixtures.

The earlier tiny-array regression is therefore addressed by an inspected
control-flow change, not by selecting an alignment or OS-specific algorithm.
The revision was isolated while broader guards ran. Those guards use nine
existing parity tuples and all 21 real-data rows with unchanged canonical
timing, five fresh processes per arm, and one independent repeat of any
greater-than-5% regression. Preserve the export-only binaries before building
the broader workers. ARM output checks and safe tests pass; its bounded timing
window again failed the declared load gate, so no ARM speed claim is available.

## Disposition

The final revision clears 915 broader x86 guard workers: 465 on Windows
(including one designated confirmation) and 450 on Linux. Windows' initial
Census ANDNOT flag does not repeat; the repeat improves 2.77% with overlapping
ranges. Linux has no greater-than-5% flags; its largest median increase is
Census XOR at 3.03%, also overlapping. Canonical preallocated and allocating
export improve as well. No confirmed regression appears in this guard scope.

Adopt the reviewed tiny-array revision following the user authorization on
12/28/2026. The large, repeatable gains, passing correctness checks and absence
of confirmed regressions in the x86 guards support committing this scoped
change. Native ARM correctness and portability checks are complete, but ARM
timing remains blocked by the load gate. Existing benchmark
export fixtures also do not provide a dedicated run-container timing guard;
the real corpora have five Census bitsets and no runs. Targeted bitset/run
export timing and ARM performance qualification remain explicit follow-ups;
they are not claimed complete or used to infer unmeasured performance.

All measurement jobs are finished. Production library files now contain the
exact measured revision and its focused tests.
The preceding allocator guide/example was committed and pushed as `fb5743a`;
this initiative's specs and isolated experiments are not a production release.

Integration preserves the measured runtime and test hashes exactly. The main
working-tree integration passes all nine unit/package/documentation build steps
(272 tests passed, two skipped; 35 package files; 168 documented public methods),
formatting and whitespace checks. Unrelated working-tree changes are excluded
from the commit.

## Follow-up results

[70-05](70-05-export-follow-ups.md) confirms the ARM export gains but finds a
repeatable approximately 27% Windows slowdown when exporting many short runs.
Two attempted fixes are rejected by broader guards (long-run export and scalar
rank respectively). The original array change remains committed; no follow-up
runtime change is adopted. The fragmented-run regression and inconclusive
sparse-bitset timing remain documented limitations.

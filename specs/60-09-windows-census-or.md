# 60-09: Attribute and address the Windows Census OR regression

## Goal and fixed controls

Investigate the portable pair's confirmed Census1881 pair-OR increase of
12.40% without erasing its failed qualification. Controls are the accepted bulk
baseline, frozen portable pair and C. No production changes, alignment sweeps,
new dispatch policies or favorable retries. The separate XOR alignment is not
assumed to fix this workload.

## Attribution first

In an isolated diagnostic copy, count the actual matched-container kinds,
normalization/conversion calls and array-run emission shapes for one original
199-pair cycle. Validate results against the original scalar/digest oracle.
Do not treat instrumented timings as performance evidence. Inspect unmodified
baseline/pair machine code and call sites, separating changed executed work
from unrelated executable displacement.

Record one bounded, mechanism-backed intervention here before implementation
and timing. Preserve the old binaries and diagnostic artifacts. An algorithm
change requires meaningful safe/OOM/interoperability checks before measurement.

## Qualification

Use the identical strengthened 3-warmup/21-timed real-data harness and five
fresh interleaved baseline/pair/candidate/C processes on a quiet native x86
host. Keep all samples and one prescribed confirmation per new flag. Guard
the other two original datasets, other real-data operations and protected
canonical rows. Report smaller resolved costs and any remaining blocker.
Root owns subsequent composition; no commit or publication.

## Checklist

- [x] Actual paths/shapes and generated code attributed.
- [x] One intervention specified before implementation.
- [x] Correctness and fixed comparison completed.
- [x] Broader guards and qualified decision recorded.

Private artifacts: `misc/perf60-20261226/census-or-windows/`.

## Attribution and predeclared intervention

The diagnostic uses the original corpus loader and the actual public pair-OR
cycle, not a reconstructed numeric filename order. All three cycles pass the
existing result validation; their instrumented duration is deliberately zero
and is not performance evidence.

Census has 118 matched array/array unions. Only 11 convert to runs, totaling
6328 values and 115 emitted runs; 375 of 390 vector blocks have no gaps.
The other 107 matched unions retain arrays. WikiLeaks has 930 matched array
unions and 864 conversions over 228130 values; US Census has 21 matched array
unions and no conversions. Other unmatched containers are cloned.

The production `bitwiseOr` has the same 1338 normalized instructions across
the accepted baseline, portable pair and earlier three-way candidate, apart
from resolved callees. `cloneContainer` has the same 235 instructions and
address. The portable and three-way normalization helpers also have identical
523-instruction computation after resolving their identical import thunk,
despite different prior Census timings. Thus changed emission work alone
cannot explain all observed differences; static code is not a complete causal
placement proof.

Relative to baseline, inlining the vector conversion grows `arrayToArrayOrRun`
from 1761 to 2135 bytes and its stack reservation from 56 to 72 bytes. This
burdens the common normalization entry even for the 107 nonconverting Census
calls. **One intervention:** outline the complete successful array-to-run
ownership transition into a private `noinline` helper: allocate/emit the run,
then free the old array and return the run container. Keep counting and the
conversion decision in the common helper. Do not change vector emission,
thresholds, allocation order, capacities, cache state or representation.

On allocation failure the caller must retain the old array, exactly as before;
no cleanup may run twice. Inspect emitted common-path size/register preservation
before timing. The additional helper call on actual conversions is a deliberate
tradeoff, guarded especially by WikiLeaks' 864 conversions. Test this one source
against unchanged baseline/pair/C with the prescribed protocol; do not tune
alignment or try additional outlining alternatives.

## Independent intervention result

The frozen outline passes all 39 native validation steps: 516 tests pass and
four architecture cases skip, including the exhaustive allocation-failure
ownership test, both differential suites, both interoperability checks,
package checks and all five 32-bit API targets. Independent ownership review
found no cleanup or metadata change.

The normalizer now inlines into its caller; the conversion remains a separate
1746-byte helper with a 72-byte frame. `bitwiseOr` grows from 6126 to 6558
bytes, but its frame shrinks from 456 to 440 bytes. Census's 107 nonconverting
matched unions avoid entering the former normalizer's eight saved-register
pairs and 72-byte frame. This establishes the intended structural change;
it does not isolate every placement effect introduced by recompilation.

The prescribed four-arm, five-process target screen completes all 60 workers
with matching result signatures and no regression flags. Times below are
microseconds per pair, median [minimum, maximum], with three warmups and
21 timed iterations per process.

| Corpus | Accepted baseline | Portable pair | Outlined pair | C |
| --- | --- | --- | --- | --- |
| US Census | 0.924 [0.895, 0.979] | 0.923 [0.907, 0.990] | 0.908 [0.903, 0.958] | 1.819 [1.764, 1.829] |
| Census1881 | 2.663 [2.635, 3.374] | 2.913 [2.896, 3.017] | 2.593 [2.524, 2.627] | 6.507 [6.311, 6.836] |
| WikiLeaks | 4.396 [4.378, 4.466] | 3.313 [3.286, 3.384] | 3.010 [2.994, 3.089] | 3.238 [3.196, 3.261] |

The outline removes the observed Census regression: -2.62% versus the accepted
baseline and -10.96% versus the preserved portable pair, with separated ranges.
WikiLeaks improves 31.55% versus baseline and 9.15% versus the pair despite
the additional conversion-call boundary. US Census changes -1.79% with
overlapping ranges. Every sample, including the baseline Census outlier,
remains in the result set. No confirmation was required.

Two pre-screen aggregate load samples were 0.78% and 0.85%; selected-core
load was 0.78% and 2.34%, with its sibling idle. The post-screen aggregate
sample was 1.11%, selected core idle, sibling 0.78%. These are boundary
snapshots, not a continuous-load assertion.

This component is qualified for composition, not standalone adoption. The
remaining real-data and canonical guards transfer to the exact combined
candidate in 60-10 to avoid qualifying a source layout that will not ship.
Frozen source SHA256:
`cf4eee74da173ada353e3017ebdfc34924adb638ceeb202c093e378be78ad42c`.
Private reproducible source, validation, code audit and all target samples
remain under the artifact directory above, including `real-target/`.

The exact composed candidate subsequently passes native validation, all 21
Windows real-data guards (315 workers), focused checks (210 plus one cleared
15-worker confirmation), and the full canonical board (1020 workers, no flags).
See 60-10 for the preserved smaller costs, ranges and load qualifications.
This completes the component lane; adoption remains the parent initiative's
cross-platform decision.

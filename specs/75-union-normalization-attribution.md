# 75: Remaining union normalization costs

## Goal

Attribute the remaining WikiLeaks OR cost on baseline `3fadfd0`, after vector
run counting. Preserve representation, allocation capacity, portable bytes and
failure cleanup. Keep unrelated union-policy work untouched.

## Plan

Refresh matched-array diagnostics using actual real-data pairs. Compare merge,
counting, run emission and allocation with inputs/output buffers prepared
outside timing. Keep the complete production operation as a separate control;
diagnostic times are not an additive decomposition. Validate outputs against
an independent membership oracle and production serialization outside timing.

Review historical experiments first. Fused scalar run counting was rejected
in initiative 59; do not repeat it without new evidence. Skipping normalization
remains rejected. Test at most one focused representation-preserving candidate
supported by the new attribution before deciding whether to expand testing.

## Validation

Use isolated snapshots, the pinned corpora and compiler, three warmups and
21 timed samples, five fresh interleaved processes, and existing quiet gates.
Screen all three real-data OR rows, then all 18 nonserialization rows and query
guards if the target qualifies. Confirm >5% slowdowns once. Cross-platform
qualification, safe tests, interop/differential checks and exact representation
audits precede adoption. Preserve rejected/noisy results. No private fleet
details in tracked documentation.

## Checklist

- [x] Attribute current normalization costs and review historical findings.
- [x] Test a bounded candidate if measurements support one.
- [x] Record disposition and integrate only a qualified change.

## Current attribution

The historical fused scalar counter lost 14.52% on WikiLeaks (initiative 59),
and has not been repeated. Current ARM macOS diagnostics use the 930 actual
matched array pairs, independently validate union membership/run counts and
exact production serialization, then time five fresh interleaved processes.
Each sample traverses all pairs 16 times; reported times divide out that batch.

| Diagnostic work across 930 pairs | Median, us | Process range, us |
| --- | ---: | ---: |
| Production container union and teardown | 228.250 | 219.937–237.812 |
| Diagnostic merge, count, normalize and teardown | 209.500 | 201.250–213.312 |
| Same diagnostic with supplied run count | 217.812 | 203.687–226.125 |
| Merge into preallocated output | 153.125 | 151.187–154.437 |
| Count runs in premerged arrays | 25.500 | 23.000–25.812 |
| Emit converting results into scratch storage | 49.937 | 48.062–50.812 |
| Allocation/free replay without payload writes | 18.187 | 17.937–19.125 |

These are separate workloads with different compiler/cache contexts, not
additive components or rigorous ceilings. The supplied-count diagnostic has
no resolved gain; allocation-only replay excludes payload writes and is small
relative to merging. Do not infer that removing allocations would save exactly
18 us. Current evidence favors the merge over another counting change.

## Bounded candidate

Extend the accepted hoisted scalar merge with an eight-value copy when the
eighth remaining value on the chosen side is strictly below the other head.
Sorted uniqueness proves every copied value precedes that head, including
duplicate boundaries. Otherwise retain one-value advancement. Preserve the
existing bulk tail, normalization, allocation requests and result capacities.
Historical diagnostics for the same pinned pairs have median decision streak
length eight (90th percentile 41), motivating a fixed eight-value block rather
than arbitrary threshold tuning. No variant search is planned if this loses.

Test exact-sized output, 7/8/9 boundaries, equality at a block boundary,
alternating and long runs, both argument orders, empty inputs, maximum values,
and randomized membership oracles before the canonical three-corpus OR screen.

The candidate passes 540 safe tests with four platform skips. All 597 adjacent
unions across the three corpora match baseline in serialized bytes, container
types/capacities and allocation requests, with no retained allocations.
The first Mac target screen finds Census OR -26.53% with separated ranges;
WikiLeaks is -4.86% with overlapping ranges and is not yet a resolved gain.
US Census is -1.37% with overlapping ranges. The Census result justifies a
broader screen and x86 qualification; preserve the uncertain WikiLeaks result.

The separate Mac 18-row screen finds Census OR -25.71% and WikiLeaks OR
-11.67%, both with separated ranges. Census AND initially flags at +5.88%
and WikiLeaks total union at +10.69%, both overlapping; their fixed
confirmations are -11.11% (overlapping) and 0.00%, respectively. Ten canonical
query guards pass. Additional sparse OR with SMP/libc/arena and dense OR with
SMP/libc pass after an initial overlapping dense-libc +5.72% flag confirms at
+0.27%. Retain all initial samples. Interop/differential suites and five 32-bit
compile probes also pass locally.

The x86 target screen finds Census OR -25.10% on Linux (separated ranges) and
-19.44% on Windows (overlapping ranges). WikiLeaks is -4.04% on Linux with
overlapping ranges and -6.79% on Windows with separated ranges. Qualification
is still ongoing; these target medians alone do not establish adoption.

## Disposition: rejected

The Linux balanced-XOR guard regresses +6.68% initially and +7.02% in its
designated unchanged-binary confirmation, both with separated process ranges.
Confirmation medians are 380.549 to 407.275 us; baseline spans
379.177–383.644 us and candidate spans 403.642–418.406 us. This is a material
regression, so do not adopt this candidate. XOR source is unchanged, but that
does not establish code layout as the cause or excuse the result. No padding,
alignment search or additional implementation variant was attempted.

The Linux full real-data screen has Census OR -24.46% (separated ranges) and
WikiLeaks OR -3.13% (overlapping ranges), with no >5% slowdown. Sparse OR/libc
initially flags at +5.95% with overlap; confirmation is +2.27% with overlap.
Windows full real-data Census OR is -18.46% with overlap, WikiLeaks OR -4.27%
with separated ranges. Its Census AND +5.59% flag confirms at 0.00%; all query
and allocator-specific OR guards pass. The positive OR results are retained
alongside the Linux XOR failure, not used to select away that failure.

ARM macOS production assembly confirms 128-bit load/store pairs for the
eligible eight-value copies. Candidate source SHA-256 is
`fbdc5aefb1aa2c740556cd49bcfef043752c440916fd63414cc632244a43edfa`,
identical on all measured hosts. The frozen real-data harness remains
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.
Full sources, binaries, raw measurements and load observations remain in
ignored `misc/perf75/`, including collected Windows/Linux results.

Local safe suites, exact byte/representation/allocation audits, 32/64-bit
interop and differential checks, and five 32-bit compile probes pass. Further
native x86 correctness qualification is deliberately not pursued after the
performance rejection. No production source or changelog is changed.

The useful conclusion is narrower than the initial hypothesis: current Mac
allocation replay is relatively small, removing counting has no resolved
complete-operation benefit, and merge batching can materially improve Census
OR. A future controlled containment experiment could test whether limiting
merge code expansion retains that gain without disturbing XOR; this campaign
does not establish that explanation or qualify such an implementation.

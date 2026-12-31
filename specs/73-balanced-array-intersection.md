# 73: Balanced array intersection follow-through

## Goal

Refresh the balanced-array write-AND gap against CRoaring on committed
`cce2d24`, then improve the measured bottleneck without sacrificing unrelated
queries or real-data operations. Previous string-comparison trials remain
rejected; no padding or operating-system dispatch is planned.

## Investigation

Use isolated committed source trees and quiet native hosts. Compare allocating
AND with SMP and libc, allocation-free cardinality, and the existing balanced
attribution diagnostic: preallocated write kernels, count-only kernels, and
full bitmap operations. Allocation counts and output validation occur outside
timing. Keep exact source identities, raw samples and five fresh interleaved
processes per cell.

The canonical balanced fixture contains consecutive-value arrays. Current
cardinality dispatch recognizes that shape, while write dispatch still compares
all blocks. If measurements support this target, test a portable bounded-slice
copy when an operand is contiguous. Distinguish this data-shape optimization
from general SIMD intersection improvements. Protect empty/tiny and gapped
inputs, both argument orders, maximum values, exact output bounds and all
noncontiguous fallbacks. Do not change allocation capacity or container types.

## Qualification

Start with an independent oracle and native safe unit tests. Use controlled
synthetic shapes beyond the canonical fixture, then canonical protected rows
and the three cached real-data corpora on x86 Windows/Linux and ARM macOS.
Retain fixed confirmations for any >5% slowdown; confirmed regressions block
adoption unless explicitly assessed as a documented tradeoff. Preserve noisy
results rather than selecting favorable reruns. No builds overlap timing on a
physical host. Keep personal test infrastructure out of tracked documents.

## Checklist

- [x] Refresh baseline and attribute the gap.
- [x] Implement and independently validate an isolated candidate.
- [x] Measure target, fallbacks, real-data and unrelated-operation guards.
- [x] Record disposition; integrate and commit only a qualified improvement.

## Baseline attribution

The current x86 Linux baseline reproduces the gap: balanced write-AND with SMP
is 222.49 us versus CRoaring 103.93 us (2.14x). The diagnostic independently
measures preallocated Rawr write kernels at 221.53 us versus C at 92.85 us;
full bitmap operations are 226.21 us with SMP and 626.50 us with libc. Thus
allocation is not the dominant cost in the SMP case. These are separate measured
arms, not an additive decomposition of costs. The existing contiguous count-only
shortcut is 1.95 us; it is a different algorithm, not a clean measure of write
overhead alone.

The old Windows C ratio does not reproduce: current medians are 218.76 us for
Rawr/SMP, 436.39 us for Rawr/libc, and 365.95 us for C. Retain this discrepancy
rather than reusing the old 2.4x headline. No cause is established by these runs.

## Candidate and initial evidence

For operands of at least eight values, detect whether the larger sorted-unique
array is contiguous using its endpoint span. Find the smaller array's matching
slice with endpoint shortcuts and lower bounds, then copy it forward. Forward
copy preserves compacting an input in place. Empty/tiny operands and all
noncontiguous cases retain the old kernels. Allocation capacity and container
types are unchanged; this improves a data shape, not the general SIMD algorithm.

Balanced SMP write-AND falls 63.26% on ARM macOS, 69.34% on x86 Windows, and
68.42% on x86 Linux, with separated process ranges. Skewed write-AND improves
75.93%, 44.98% and 43.51% respectively. Five fresh processes per arm and row,
including C, validate on all three platforms.

The independent 32-cell kernel screen covers both operand orders for consecutive,
gapped, disjoint, maximum-value, empty and tiny inputs. Its fixed whole-suite
confirmation finds a small ARM macOS fallback cost: gapped 8x8 is 5.421 to
5.810 ns in one order and 5.342 to 5.799 ns in the other, with separated ranges.
This is approximately 0.4–0.5 ns per kernel call; keep it visible when assessing
the complete-operation and real-data tradeoff. No threshold tuning or padding
has been performed to hide the result.

## First candidate rejected

The ARM macOS real-data screen flags WikiLeaks XOR at +9.09%. Its designated
unchanged-binary confirmation remains +6.70%, with separated ranges: baseline
median 899.50 ns (844.22–924.62), candidate 959.80 ns (934.67–1,010.05).
Reject this version despite the target gains. XOR source is unchanged, but
that does not establish the cause or excuse the measured regression.
The Windows kernel confirmation also finds approximately 0.295 ns overhead
for empty inputs; retain this smaller tradeoff separately. No library edits
have been integrated. Remaining first-candidate results stay in `misc/perf73/`.

## Second bounded candidate

Keep the same eligibility and mathematical shortcut, but put the bounds search
and forward copy in a noinline helper called only for eligible contiguous
inputs. This reduces expansion of the main dispatch function without changing
noncontiguous kernel selection or adding placement padding. Rerun the rejected
real-data cells and query guards before expanding qualification. Independent
tests and target speed must still pass; the first candidate remains rejected.
Artifacts are isolated under `misc/perf73-outlined/`.

The outlined source identity is
`d945a196fd93d5239e0d947e39fcfd13b67edfaae430b0074e7b8be7ae9034c8`.
It passes 536 native safe tests with four expected skips on ARM macOS, along
with CRoaring interop, differential tests and five 32-bit compile probes. The
local target remains 63.36% faster with SMP; all 18 local non-serialization
real-data rows and ten query/fallback guards clear the 5% screening threshold.
The previously regressed WikiLeaks XOR row is -0.54%, with overlapping ranges.

An independent input-shape census finds that adjacent-pair AND can use this
shortcut for 0 of 21 matching array pairs in US Census, 2 of 118 in Census1881,
and 19 of 930 in WikiLeaks. Respectively, 0, 47 and 704 pairs meet the minimum
size check. These counts explain why the real-data workload is principally a
regression guard, not evidence for a broad balanced-intersection speedup.

The outlined ARM kernel confirmation retains one narrow cost: gapped 8x8 in
the reversed operand order rises from 5.280 to 6.530 ns (+23.68%, separated
ranges). No other cell in that confirmation exceeds 5% with separated ranges.
The associated full-operation and real-data local guards pass. This cost is
recorded in absolute time as well as percentage and is not erased by target wins.
All 18 real-data rows also clear the screening threshold on Windows and Linux.
Windows query `select` triggers a confirmation, which returns +0.12% with
overlapping ranges and one retained high outlier. Cross-platform fallback
qualification remains necessary before adoption.

## Final disposition: adopt the outlined version

Production `array_kernels.zig` matches the qualified `d945a196...` source above.
All three native safe suites pass 536 tests with four expected skips; the
integrated workspace suite also passes. CRoaring 32/64-bit interop and
differential checks, all five 32-bit compile probes and formatting checks pass.
The copy helper is present as a separate symbol in the compiled Mac worker.

Final balanced AND medians in microseconds, using SMP for Rawr:

| Platform | Committed baseline | Outlined candidate | Change | C reference in paired screen |
| --- | ---: | ---: | ---: | ---: |
| ARM macOS | 174.500 | 63.938 | -63.36% | 192.375 |
| x86 Windows | 218.213 | 67.756 | -68.95% | 92.694 |
| x86 Linux | 225.352 | 71.247 | -68.38% | 102.686 |

Baseline/candidate ranges separate on every target. C's Windows median shifts
from 365.95 us in the initial standalone audit to 92.69 us in this paired
campaign. Preserve both observations; the exact cross-library ratio is
context-sensitive and its cause is not established. The table's comparisons
use the contemporaneous C arm. Rawr's libc result allocator remains materially
slower than SMP on the x86 fixture; this change does not solve that allocator gap.

All 18 non-serialization real-data rows clear the 5% screening threshold on
each platform. All ten canonical query/fallback guards clear their fixed
confirmation rule; Windows `select` is the only outlined query flag and its
confirmation does not retain the slowdown. Skewed allocating AND also improves.
There is no claim that arbitrary gapped arrays receive the contiguous speedup.

Accept these narrowly measured kernel costs as an explicit tradeoff:

- ARM macOS reversed gapped 8x8: approximately +1.25 ns, confirmed.
- Windows gapped 8x8: approximately +0.42–0.46 ns, confirmed; empty input
  approximately +0.295 ns, confirmed in both orders.
- Linux empty input: approximately +0.315 ns, confirmed in one order. Initial
  tiny gapped-array flags do not persist above 5% in confirmation. A 32x32 cell
  rises 12.53% in the whole-suite confirmation but has overlapping ranges and
  was not an initial flag; retain it as unresolved, not as unchanged.

These costs are confined to tiny standalone kernels in this matrix; measured
full operations and real-data guards pass. They do not justify rejecting the
roughly threefold target improvement, and they are not hidden by changing the
threshold or selecting a different layout. The initial inline candidate stays
rejected because its real-data XOR regression was larger and confirmed.

The outlined campaign retains 1,405 valid timed processes: 225 target, 310
query/confirmation, 810 real-data, and 60 whole-shape-suite processes. Each
shape process measures 32 cells, with independent output oracles, exact-capacity
buffers and canaries. All fixed confirmations and load deferrals are retained.
The shared shape harness SHA-256 is
`345b515a13df7eab2eb2742713f93d4aa3d611705137f44f567c802aed67e082`.
Ignored local and archived cross-platform artifacts preserve full results,
source and binary hashes, manifests, load records, test logs and scripts.

# 82: Select OR construction by measured target

User direction: permit distinct implementations for OS/architecture pairs;
a regression on another target must not veto a win on its intended target.

Baseline: `1727712`. Reconsider the bounded 512-value scratch construction
from initiative 81 for macOS AArch64 and Windows x86-64 only. Linux and all
unmeasured target pairs retain the existing heap construction. Selection is
compile-time, with no runtime OS detection or public API changes. CPU-specific
instructions still require their existing feature gates. This does not claim
the OS itself causes the timing difference, or that every CPU behaves alike.

Keep algorithms shared in this module and place target policy at one dispatch
point. Preserve output representation, final capacities, lazy cardinality,
caller allocator ownership and portable bytes. Preserve the 1 KB scratch
budget and allocation-failure tests. Do not branch on dataset identity or
allocator internals. Do not adopt the earlier 8 KB scratch variant.

## Validation

- Safe unit tests and CRoaring interoperability on the three measured targets.
- Rebuild the integrated target-selection form; compare all 18 real-data rows,
  ten query guards and downstream consumers with five interleaved processes
  and existing load gates. Confirm material regressions on the affected target.
- Verify Linux fallback behavior, and cross-compile representative unselected
  targets. No claim of timed coverage for unmeasured hardware.
- Preserve ignored evidence in `misc/perf82/`; keep private fleet details out
  of tracked files. Adopt target arms independently according to results.

## Checklist

- [x] Implement target selection and test both construction paths.
- [x] Validate selected targets and fallback.
- [x] Record integrated performance and target-specific disposition.
- [x] Update changelog, commit and push qualified changes.

## Implementation and coverage

`useSmallUnionScratch` selects macOS/AArch64 and Windows/x86-64 at comptime.
All other pairs retain the original allocating merge. The selected helper
merges at most 512 values into aligned stack storage, then allocates the final
array or run with the existing thresholds and capacity policy. It never frees
or returns the borrowed stack view. Tests cover target policy, allocation
failure for both output types, threshold boundaries and the upper endpoint.

Safe unit tests and 32/64-bit bitmap interoperability pass on all three native
targets. Mac differential validation also passes. Compile-only tests pass for
Linux/AArch64, FreeBSD/x86-64, macOS/x86-64 and Windows/AArch64. This is coverage
of fallback compilation, not performance or runtime validation on those pairs.

## Integrated macOS results

Five interleaved process medians, positive meaning slower:

- Census pair OR: -15.60%, separated ranges.
- WikiLeaks pair OR: -6.37%, overlapping ranges; US Census: -1.35%, overlapping.
- All 18 real-data rows and ten query guards have no slowdown above 5%.
- Downstream OR: Census -1.28%, WikiLeaks -0.75%, US Census +0.44%, all overlap.
  WikiLeaks downstream AND: -9.98%, separated. Other downstream changes are
  within 3.23%, with overlapping ranges. Retained memory matches baseline.
- Separate consumers with SMP and libc output allocators have no slowdown
  above 5%; WikiLeaks libc improves 5.29% with separated ranges.

The exact integrated Mac arm qualifies independently of Linux. The earlier
cross-platform veto in initiative 81 is superseded by this target policy.

## Integrated Windows results

- Census pair OR: -32.86%, separated ranges. WikiLeaks pair OR: -2.35%;
  US Census pair OR: +2.14%, both overlapping.
- WikiLeaks total union: -27.76%, separated ranges in this campaign.
- No real-data slowdown above 5%. The range-cardinality guard initially flags
  +5.32% with overlap, then clears at +1.28% with overlap on confirmation.
- Downstream Census OR initially flags +6.22% with overlap, then clears at
  +2.86% with overlap on a focused five-process confirmation. Other downstream
  changes are within 4.43%; retained memory matches baseline.

The exact integrated Windows arm qualifies. These results describe measured
machines and compiler settings, not a guarantee for every CPU in each family.

## Linux fallback

The first timing attempt is load-deferred after builds; preserve it. The retry
passes the existing quiet gate. All 18 real-data rows are within 3.41%, with
overlapping ranges. Pair OR changes are -0.51% Census, -0.13% WikiLeaks and
-0.28% US Census. All ten query guards are within 3.38%. The rejected scratch
path is not selected on Linux, with no runtime dispatch overhead.

The `.text` sections of the integrated Linux real-data, query-guard and
downstream executables are byte-for-byte identical to their respective
baseline executables. This directly verifies unchanged generated machine code
in all three consumers, beyond the timing comparison. Native downstream
validation and retained-memory comparison also pass.

Evidence is retained in ignored `misc/perf82/`, including fixed-source and
binary hashes, raw five-process measurements, load observations and validation
logs. Do not infer causal OS effects from this selection; future improvements
can qualify independently for narrower CPU feature sets or other target pairs.

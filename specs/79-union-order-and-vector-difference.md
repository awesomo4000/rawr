# 79: Union ordering and vector difference

Implement the two bounded experiments identified by initiative 78, in order.
Baseline: `018648f`. Preserve normalization, caller allocator choice, public
APIs and wire compatibility. Keep private host configuration in ignored files.

1. [Shorter-first union](79-01-shorter-first-union.md).
2. [Vector array difference](79-02-vector-difference.md), after the first
   experiment has a recorded disposition.

Use isolated candidate trees and fixed executable identities. Validate exact
values, safe-mode tests, and CRoaring interoperability. Measure real datasets
and synthetic guards with fresh interleaved processes and existing quiet gates;
do not overlap compilation and timing on a host. Confirm material regressions
before deciding. Keep useful changes in separate commits and retain rejected
experiments as evidence. Do not infer application speedups from kernel timings.

## Disposition

The experiments were completed in order. Both shorter-first union forms were
rejected after confirmed regressions. The feature-gated x86 vector difference
passed correctness and performance qualification and is retained separately.
See the chunk specs for measured gains, regression screens and limitations.

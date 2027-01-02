# 78: Separate consumer execution costs

## Goal

Determine whether committed Rawr gaps persist in small independent consumer
executables, rather than assuming either language or the large benchmark worker
is responsible. Baseline is `01e332a`; no rejected optimization is included.

## Design

Build one small executable per library/operation. Use the same Zig driver,
compiler, native CPU target, pinned corpus loader and vendored C version.
Rawr executables do not link CRoaring; C executables do not compile Rawr runtime
operations. Preserve the existing disabled-C-AVX512 comparison policy and
report it, rather than claiming best possible CRoaring performance.

Load all inputs outside timing with the libc allocator family. For allocating
OR and ANDNOT, create one result, consume its cardinality, and destroy it
inside timing before the next pair. Compare Rawr with libc and SMP result
allocators against C with its default allocator. Matching allocator families
does not imply matching allocation requests, capacities or representations.

Also measure cardinality-only queries, export into preallocated storage, and
the array merge/difference kernels over matching real-data array-shaped chunks
with preallocated output. These diagnose allocation-free work; they are
different algorithms/workloads and must not be subtracted from full-operation
times to manufacture an allocation percentage.

Validate exact values against independent input-derived oracles outside timing.
Record input and result container types and corpus fingerprints. Use 3 warmups,
21 samples and 16 traversals per sample, then five fresh interleaved processes
under existing quiet gates. Measure Mac and Linux x86 first, across WikiLeaks,
Census and a sparse control. Retain all variation, source/binary identities and
raw evidence. Inspect executable symbols to check library separation.

## Interpretation

Compare with retained committed-code canonical results, clearly noting that
the new consumer has different batching and input allocation. A persistent
gap establishes a cost in these consumer builds, not an intrinsic language
lower bound. Changes between harnesses cannot be assigned solely to placement.
No application-specific priority or general C-parity claim follows without a
representative application workload. Do not change library code in this study.

## Input-order control

The first Mac kernel comparison exposed a semantic implementation difference:
CRoaring puts the shorter array first for union, while Rawr preserves argument
order. Retain those production-path results, then compare original and
shorter-first prepared pairs through the same Rawr executable and kernel
address. Prepare the pointer ordering before timing and validate both orders
against the independent oracle. This controls code placement; it does not
establish the cost of adding a selection branch to the production operation.

An earlier separately compiled shorter-first probe is retained as exploratory
evidence, not used to attribute the effect exclusively to input order.

The sparse control has only 21 eligible kernel pairs. Its Mac kernel samples
are too short for the timer resolution; retain validation and raw results but
exclude those kernel ratios from performance conclusions.

## Checklist

- [x] Build separate consumers and validate every operation.
- [x] Measure allocation-bearing and allocation-free paths.
- [x] Compare platforms and identify persistent versus harness-sensitive gaps.
- [x] Record limitations and practical recommendation without production changes.

Results and limitations: [separate consumer execution costs](../docs/consumer-execution-cost.md).
The main campaigns contain 240 validated processes per platform. Same-executable
input-order controls add 30 per platform; a separate Mac exploratory control
adds 30. No runtime source, public API, allocator policy, or build configuration
was changed in the working repository.

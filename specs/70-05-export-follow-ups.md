# 70-05: Complete export performance follow-ups

## Goal

Measure the committed `652444e` export implementation against its unchanged
pre-optimization baseline on ARM, and directly protect bitset/run export.
Retain the prior frozen source and harness hashes. No algorithm changes are
planned; preserve unrelated working-tree work and private infrastructure.

## Work

1. Retry the fixed ARM corpus campaign in a new artifact directory, preserving
   its two-consecutive-observation load gate and all earlier failed attempts.
2. Build a shared diagnostic for explicitly verified bitset/run shapes. Allocate
   output outside timing, compare every exported value against independent
   expected values, and verify exact lengths and surrounding canaries.
3. Compare baseline and committed code at 3 and 384 warmup cycles, 21 timed
   samples and five fresh processes per cell. Use a fixed inner batch to avoid
   timer quantization; report both batch and normalization. Keep construction
   and validation outside timing. Preserve raw samples and full process ranges.
4. Complete existing ARM canonical export/query and real-data operation guards
   if the host is quiet enough. Never overlap builds and timing on a physical
   host. Record load at campaign boundaries.

Any greater-than-5% slowdown gets one independent fixed confirmation. A
confirmed separated regression requires investigation; do not sweep layouts
or modify the source during qualification. Timing blocked by load remains
unresolved, with completed correctness work retained.

## Checklist

- [x] ARM corpus export comparison completed on macOS and independent ARM Linux.
- [x] Shared shape diagnostic validated and frozen.
- [x] Direct bitset/run comparisons completed on available native platforms.
- [x] ARM broader guards completed or precisely deferred.
- [x] Results and remaining limitations recorded.

## Frozen diagnostic

The shared source hash is
`a41086b7d2dc22b7f8152664a319b65744136dc97762a20e9cdfb488455b333f`.
Seven verified shapes cover sparse/half/full bitsets, long/full/short-run
containers and a mixed array/bitset/run bitmap. Each sample contains 32 exports
to a preallocated output buffer. Warmup means 3 or 384 total individual exports,
independent of that batch size. Normalize batch time by 32; preserve all 21
chronological durations. Two arms, seven shapes, two warmup settings and five
fresh processes give 140 workers. A flagged shape/warmup pair gets ten fresh
confirmation workers, five per arm, once.

Local safe and fast builds of both exact revisions pass all 56 functional
invocations and 36 invalid-argument checks. Assembly confirms 32 calls through
the export boundary per timed sample, with the output writes retained. The
fixture oracle uses independent predicates and verifies container types,
exact-length buffers, guarded output, and all values before and after timing.

The renewed Mac corpus attempt again fails its bounded load gate without
collecting timing samples. An independent ARM Linux host is available and
quiet; run the same source comparisons there while retaining the Mac limitation.
Private host identities and setup remain in ignored artifacts.

## First follow-up findings

A later Mac window meets the unchanged gate and completes 120 corpus workers,
including original-harness controls. Committed export improves Census by
74.8–75.7% and WikiLeaks by 76.7–78.2%, with separated process ranges. US Census
is too small for a resolved difference at this timer granularity; its ranges
overlap. Endpoint aggregate busy is 21.8%, so retain that ambient-load limit.

Dedicated Mac shapes complete 140 workers plus ten designated confirmations.
All ranges overlap. Sparse-bitset short-warmup medians rise 8.57% initially and
16.13% on confirmation, still overlapping; this is inconclusive, not proof of
unchanged performance. Linux x86 completes all 140 shape workers without a
greater-than-5% flag (largest median increase 0.125%).

Windows exposes a confirmed fragmented-run regression missed by the earlier
corpus guards: 8,192 runs of three values export about 27% slower at both warmup
counts, repeated with separated ranges. Other shape cells do not show a
confirmed regression. Preserve this finding and investigate emitted run-loop
code before trying any source change. Broader ARM guards are held until the
run regression is understood; the committed-source ARM Linux target screens
continue to establish platform scope.

## Final disposition

Follow-up measurement is complete. The original array-export change retains
its gains on both ARM platforms. Independent ARM Linux clears all 140 direct
shape workers and 90 corpus workers without a greater-than-5% flag. Windows'
confirmed fragmented-run regression remains a limitation of committed
`652444e`; it must not be described as universally regression-free.

Two bounded fixes were investigated under [70-09](70-09-run-export-follow-up.md).
The general counted loop regresses long/full runs by about 7.6% on Windows.
The short-only variant restores fragmented-run speed and preserves array gains,
but its final Linux scalar-rank guard confirms an 11.54% slowdown with separated
ranges. Both trials are rejected. Neither changes production source.

The short-only trial's broader guards complete on Windows, macOS and ARM Linux;
Linux x86 stops after the confirmed rank failure, before its real-data stage.
These compare the trial against the committed version, not the original
pre-optimization baseline. They must not be relabeled as blanket qualification
of the original array change. All jobs have finished and all raw outcomes,
including inconclusive sparse-bitset results, remain preserved.

Next work should investigate the confirmed platform/context sensitivity with
controlled attribution before another optimization attempt. No additional
source variants or selective retries belong to this completed follow-up.

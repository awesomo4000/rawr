# 76: Contain block-copy union merge

## Goal

Test whether a single non-inlined merge helper retains initiative 75 OR gains
without its confirmed Linux balanced-XOR regression. Baseline is `cb23679`;
the rejected inline candidate remains unadopted. This is a containment test,
not proof that code placement caused the earlier regression.

## Implementation and validation

Keep the identical eight-value merge algorithm and tests in an isolated tree.
Retain an inline public wrapper for the alias assertion and move the merge
body into a private noinline helper. No padding, OS dispatch, thresholds,
normalization or allocation-policy changes.

First run native safe tests and the Linux XOR/three-corpus OR screen, using
fixed baseline/candidate binaries, existing quiet gates and five interleaved
fresh processes. Confirm >5% slowdowns once and retain every sample. If the
candidate qualifies, expand to Mac/Windows, all 18 real-data rows, canonical
query and allocator-specific OR guards, exact representation/allocation audit,
interop/differential checks and five 32-bit probes. Never overlap builds and
timing on one host. Keep personal infrastructure in ignored artifacts only.

## Checklist

- [x] Implement and validate the isolated helper.
- [x] Resolve the Linux XOR blocker and measure OR targets.
- [x] Complete qualification or document rejection.
- [x] Record disposition; publish no unqualified runtime change.

## Controls

Reuse initiative 75 baseline executables byte for byte, verifying their recorded
hashes and all source files against the new baseline snapshot. Only the
candidate is rebuilt. Keep the same frozen 3/21 harness and the prior rejected
candidate evidence. This removes a baseline rebuild as a competing change;
it still does not establish the cause of any performance difference.

The Linux blocker campaign additionally interleaves the exact rejected
initiative 75 candidate as a third arm, verifying its recorded hashes too.
This checks whether the prior XOR penalty reproduces in the current run.
Local safe suites pass 540 tests with four skips. All 597 adjacent unions
match the baseline in exact bytes, representations, capacities and allocation
requests. Native symbol inspection confirms the separate merge helper exists.

## Linux controlled screen

The rejected inline version reproduces its XOR penalty in the same campaign:
baseline median 380.920 us, inline 406.761 us (+6.78%), contained helper
378.485 us (-0.64%). Baseline and inline process ranges separate; helper and
baseline ranges overlap, including one helper sample at 408.834 us. Retain
that variation rather than claiming a universal improvement. The blocker
passes, supporting broader qualification without proving a placement cause.

The separate three-corpus OR screen has Census -23.83% (overlapping ranges,
including one slow candidate sample), WikiLeaks -3.10% (separated ranges),
and US Census -2.59% (overlapping ranges). All signatures match C/baseline.
These remain provisional until full dataset/query/allocator guards complete.

## macOS regression screen

Target Census OR improves 26.72% with separated ranges; WikiLeaks OR improves
4.10% with overlapping ranges. The independent full real-data screen finds
Census OR -24.38% (separated ranges) and WikiLeaks OR -13.36% (overlapping).
However, WikiLeaks ANDNOT regresses +9.15% initially and +12.26% in the fixed
confirmation. Confirmation medians are 778.89 to 874.37 ns per pair. Ranges
overlap, but all five paired confirmation samples favor baseline. This is
not a resolved regression-free result.

The canonical export guard also regresses +14.05% initially and +13.08% in
confirmation, with separated ranges in both campaigns. This independently
blocks adoption. The Mac XOR guard itself is -0.83% with overlapping ranges.
No new runtime source is integrated. Remaining already-started platform checks
will be retained, but further correctness qualification is unnecessary for
this rejected candidate.

## Remaining completed screens

Linux full real-data Census OR is -24.00% and WikiLeaks OR -3.73%, both with
separated ranges; no real-data median slowdown exceeds 5%. Its select flag
(+7.65%, overlapping) confirms at +0.24%, and sparse OR/SMP (+11.17%,
overlapping) confirms at -8.93% with overlap. Broad XOR is -0.17% with overlap.
Windows target Census OR is -22.99% with overlap and WikiLeaks OR -8.09% with
separated ranges. Its full screen shows -21.84% Census OR and -9.05% WikiLeaks
OR with separated ranges; all dataset, query and allocator guards pass.

Other Mac confirmations do not block adoption: US Census export -25.00% with
overlap, Census AND 0.00%, and dense OR/libc +4.50% with overlap. Preserve all
samples, including these noisy rows. Canonical export remains the clear
blocker: baseline median 558 us (551–621), helper 631 us (629–638).

## Export code inspection

The Mac canonical worker contains 238 instructions in `RoaringBitmap.toArray`
in both binaries. After normalizing internal branch targets to function-relative
offsets, the listings differ only in the vector constant load offset. The
loaded 16 bytes are identical: four u32 values 0, 1, 2 and 3. The function entry
moves from offset 40 to offset 20 within a 64-byte boundary, and the constant
location moves by 64 bytes. Full disassembly, normalized listings and constant
bytes are preserved with the measurements.

This supports address/placement sensitivity rather than added work in the
export body, but does not identify an instruction-cache, predictor or other
hardware mechanism. Callers and surrounding code also have different layouts.
It does not justify ignoring the measured regression or selecting favorable
padding. Separating the merge was useful on Linux but insufficient across
the complete platform set.

## Final disposition

Reject this helper version. Keep both initiatives 75 and 76 as recorded
experiments, with no production source or changelog change. All measured
candidate sources have SHA-256
`aac8922ff37359f7935dc072c02d4ad8486e59a85de497079074c43a4c6f6f8f`.
Artifacts, including collected native Windows/Linux evidence, are under
ignored `misc/perf76/`. Safe tests and exact representation/allocation audit
passed locally; extended native interop/differential/32-bit qualification was
not pursued after performance rejection. No private fleet details are tracked.

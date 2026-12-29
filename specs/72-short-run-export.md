# 72: Improve short-run export

## Goal

Reduce `toArray` time for the short stored runs prevalent in optimized WikiLeaks
inputs, without losing array/bitset/long-run performance or unrelated query speed.
The previous bounded counted-loop trial improved short runs but failed the Linux
rank guard; it remains rejected. No source from that trial is adopted blindly.

## Experiment

Start from committed `0dcfaa3` in isolated trees. Test an out-of-line run-container
emitter with bounded short-run expansion, keeping the existing long-run loop.
This tests amortizing the call per container while avoiding expansion of the main
export function. Compare against committed code, not the old pre-array baseline.
Use real corpora with run optimization enabled as the primary target; also guard
unoptimized export, explicit container shapes and canonical query operations.

## Validation and decision

- Check exact-sized and canary-guarded outputs, maximum key/value, every short
  length, mixed lengths, full runs and empty bitmaps; run native safe tests.
- Freeze source and harness identities before measurement. Use matching compiler
  settings and rotated fresh processes, retain raw samples and verify signatures.
- Require quiet hosts; never overlap builds and timing on one host.
- Screen locally, then validate promising code on available native Linux and
  Windows targets, including scalar rank early. Confirm any >5% slowdown once;
  reject confirmed regressions. Overlapping/noisy results remain inconclusive.
- Integrate only a qualified candidate; document rejected trials and limitations.

## Checklist

- [x] Prepare isolated candidate and representative optimized-corpus harness.
- [x] Validate correctness and local target/guard measurements.
- [x] Validate native cross-platform target/guard measurements.
- [x] Record disposition and integrate only if justified.

## Trial 1: out-of-line bounded loop, rejected

The helper version passes local safe native tests (532 pass, four skip) and
56 explicit safe/fast shape checks. On ARM macOS its synthetic short-run export
improves 15–23%, and optimized WikiLeaks export improves 39–50% in the initial
screen. No explicit shape slowdown exceeds 5%. The small US Census export
measurements have microsecond quantization and overlapping ranges, so their
large median percentages are inconclusive.

The canonical scalar-rank guard fails: initial +9.92%, then +11.00% in the
designated confirmation with separated process ranges (baseline median
7.821 ms, candidate 8.681 ms). Reject this version before remote timing;
remote build artifacts may be retained but cannot qualify the candidate.
No production code changed. Raw observations are under ignored `misc/perf72/`.

## Trial 2: bounded block emission

Test inline exact 4/2/1-value writes for runs of one through seven values,
preserving the original long-run loop. Avoid speculative output writes and
avoid incrementing a maximum-u32 start after the final block. This tests a
different short-run algorithm, not padding or arbitrary layout search. Run
canonical guards before expanding the target campaign. Preserve the rejected
helper measurements. Trial artifacts are under ignored `misc/perf72-vector/`.

## Trial 2 results and disposition

Adopt bounded block emission. The exact runtime source SHA-256 is
`8bb941ef2a9305636aefbbc4c27ece0f25857c3b8380174f228f248142d79a77`;
tests are `57f7661399ec55760c3b6c2fe429b5db90431e8efbc8374b5483057aa68b2bd9`.
Production files match the qualified candidate. No allocation, public API,
container-selection or serialization behavior changes.

Real-data measurements optimize both Rawr and CRoaring inputs before timing
when requested. Each of 21 samples batches 32 full corpus exports through a
noinline cycle boundary, with output consumed to prevent elimination. This
removes the microsecond quantization problem in the first trial. Construction,
optimization, allocation and validation are outside timing. Results retain
raw batch durations; the reporting denominator is 6,400 bitmap exports.
Five fresh processes per implementation and cell alternate baseline/candidate
order. Both three- and 384-cycle warmups are tested. Baseline and candidate use
identical compiler options and harness source; CRoaring is a reference arm.

Optimized real-data export changes versus committed code, at the two warmups:

| Platform | US Census | Census1881 | WikiLeaks |
| --- | ---: | ---: | ---: |
| ARM macOS | -2.16% / +1.46% | -16.92% / -18.39% | -36.36% / -38.31% |
| x86 Windows | -3.27% / -2.90% | -8.88% / -8.11% | -7.63% / -10.70% |
| x86 Linux | +0.48% / +0.69% | -0.41% / +1.49% | -1.77% / -3.41% |

WikiLeaks improvements have separated process ranges on macOS and Windows;
Linux ranges overlap, so its small changes are inconclusive. Census1881 ranges
separate on macOS but overlap on Windows and Linux. No optimized or unoptimized
corpus cell exceeds the 5% slowdown gate. The unoptimized Mac array workloads
also improve, despite unchanged array source; those gains should not be
attributed to the short-run algorithm alone.

Explicit 8,192-three-value-run export improves 37.12–37.43% on Windows and
13.56–14.68% on Linux, with separated ranges. It is unchanged on ARM macOS;
the real WikiLeaks mix nevertheless benefits there. Long/full runs and other
shape cells show no confirmed regression. Canonical guards cover scalar rank,
rank-many, select, iteration, caller-buffer export, allocating export with SMP
and libc, and skewed array intersection/write and cardinality operations.
Unlike the rejected helper trial, no query guard shows a confirmed slowdown
above 5%. This is a bounded guard set, not a claim about every workload/layout.

Two Windows observations remain unresolved after their fixed confirmations:

- Sparse-bitset export at extended warmup has +58.97% median time, but both
  arms alternate between roughly 2.4 and 3.9 microseconds with overlapping
  ranges. This reproduces the bimodality documented in initiative 70.
- Skewed intersection cardinality has +8.15% median time, with overlapping
  ranges (baseline 1,004.69–1,225 ns; candidate 1,107.03–1,254.69 ns).

These observations are retained rather than reported as unchanged. The accepted
campaign comprises 1,250 valid timed processes across three platforms, including
the designated confirmations. Load-deferred attempts launched no timed workers;
the Linux affinity preflight was corrected to use an available CPU before timing.
No builds overlap measurements on a physical host.

## Correctness and artifacts

Native safe unit suites pass on macOS, Windows and Linux: 532 passed and four
skipped per platform. Boundary tests cover all short lengths, the 7/8 crossover,
maximum u32, full runs, separated runs, lazy cardinality caches, exact-sized
buffers and canaries. All safe/fast explicit-shape checks and exact corpus
checks pass. Local CRoaring validation (32/64-bit), differential tests (32/64-bit)
and all five 32-bit compile probes pass; formatting checks pass.

The batched corpus harness SHA-256 is
`fc51509f79901d395666b9eaacc53171fc7f59ed151bb524c360eca007e62818`.
Ignored artifacts retain source trees, build and test logs, executable hashes,
load observations, full output signatures, chronological samples and summaries.
The accepted source contains no platform-specific branch or placement padding.

# 59-02: Revisit inline string-comparison intersection

## Scope

Compare the retained inline x86 string-comparison array write kernel against
committed baseline `c0cd150`, which includes the accepted counting improvements
and rank-many alignment. Override only `array_simd.zig` in isolated snapshots.
Preserve earlier failed combinations; a new baseline does not erase their
measurements. No padding, new alignment values, or production edits.

## Validation and screen

Run native safe correctness tests before timing. Verify frozen source and
executable hashes and inspect current host load without changing settings.
Measure balanced/skewed write intersection, rank, rank-many, cached cardinality,
skewed intersection cardinality and large-range cardinality using canonical
batches, three warmups,21 timed samples and five fresh interleaved processes
for baseline/candidate/C. Use manifest C-reference mappings and retain all
results, including noise and failures. One designated unchanged-binary
confirmation addresses any greater-than-5% protected median flags.

A promising focused screen requires a coordinated qualification plan before
any broad campaign. It does not authorize integration or publication.

## Checklist

- [x] Exact isolated source and native correctness checks.
- [x] Quiet-load checks and fixed focused comparison.
- [x] Prescribed flag confirmation if needed.
- [x] Gains, costs and remaining gates recorded.

Private artifacts: `misc/perf59-20261226/string/`.

## Focused result

Both snapshots pass native safe unit, 64-bit, package, C interoperability and
differential checks. The candidate adds four oracle tests; other accepted
production files are identical. The actual write-intersection function contains
both string-comparison instructions, including the explicit-length zero case.

The 135-worker screen and 15-worker designated confirmation all validate.
Balanced write intersection improves 36.3% with SMP and 19.0% with libc.
Skewed write intersection increases 3.3% and 2.5%, respectively. Skewed counting,
cached counting and rank-many stay within 0.6%; large-range counting improves
21.7%. These are focused observations, not full-board qualification.

Scalar rank fails: initial median 14.7882 ms to 15.8976 ms (+7.50%), with
separated ranges. The unchanged-binary confirmation is 14.7958 ms
[14.7784, 14.8045] to 15.8469 ms [15.5587, 15.9383] (+7.10%). The C confirmation
median is 15.8681 ms [15.7556, 15.9965]. Preserve this failure pending diagnosis.

## Prespecified placement diagnosis

Read-only machine-code comparison finds identical normalized computations in
scalar rank (819 bytes, 188 instructions) and its helper (464 bytes, 124
instructions), including register allocation and stack use. Both move back
112 bytes. The timed caller's million-query loop and buffer address are also
unchanged computationally; the caller moves back 128 bytes. Static evidence
alone does not establish the cause of the timing difference.

Run one fixed two-by-two diagnostic using both source binaries and two rank
call-chain positions. In an identical appended RX section, rank/helper RVAs
are either `0x2449650`/`0x2447c20` or `0x24495e0`/`0x2447bb0`. This preserves
their original low-16-bit phases and their separation. Keep the original
functions intact. Retarget both incoming rank calls; repair the copied rank's
one helper call, six RIP operands and two four-entry relative jump tables.
Tables stay at `0x2440100` and `0x2440110` in every arm. Copy the exception
directory to `0x2440200`, adding two sorted entries referencing the original
handler-free unwind metadata. The new section starts contiguously at
`0x243d000`, extends by `0x13000`, and leaves all existing section addresses
unchanged. All 312 normalized instructions must match before execution.

Compare four patched arms, both untouched originals and C in five fresh
interleaved processes, using the same canonical rank protocol and affinity.
Validate each arm, preserve every result, and inspect load before/after.
No new positions or source variants are authorized by this diagnostic.
A result can attribute sensitivity to the rank/helper cluster's placement;
it cannot separate rank from its helper or identify a cache/predictor mechanism.

### Fixed placement result

All 35 workers completed and validated. The canonical worker measures first,
then performs untimed rank validation before emitting its result; static
relocation checks preceded all execution. The two original bodies and existing
sections remain untouched except for the audited incoming call displacements
and PE header bookkeeping.

| Source / position | Median ms | Full process range ms |
| --- | ---: | ---: |
| Baseline original | 14.8058 | 14.7899–14.8140 |
| Candidate original | 15.9164 | 15.8912–15.9679 |
| Baseline / `9650` | 14.8513 | 14.7692–16.1788 |
| Baseline / `95e0` | 15.8945 | 15.8663–15.9820 |
| Candidate / `9650` | 14.8041 | 14.7634–16.9574 |
| Candidate / `95e0` | 15.9186 | 15.8705–15.9749 |
| C reference | 15.9265 | 15.7724–16.4193 |

Paired `95e0 − 9650` differences by process round, in ms:

- Baseline: +1.1012, +0.7430, +1.0150, +1.0860, −0.2843.
- Candidate: +1.1227, −0.9825, +1.0380, +1.1487, +1.1552.

Thus the fixed cluster placement reproduces the slower median and rescues the
faster median in both source contexts. Four of five pairs agree in each source;
the two disagreeing pairs contain retained slower outliers at the otherwise
faster position. This supports a causal placement effect, not a universal
tail-latency clearance, nor identification of the individual function or the
underlying microarchitectural mechanism. No source mitigation or broad-board
qualification has occurred yet.

Aggregate load snapshots before the placement experiment were 1.63% and 1.30%;
afterward, 1.24%. The selected logical core and its sibling were below 0.8%
in each snapshot. These are endpoint samples, not continuous load monitoring.

## Single source mitigation

Test one portable native-64-byte alignment policy for scalar `rank` and
`containerRank`, retaining alignment 1 on Wasm as required by that backend.
Apply this same policy independently to baseline and string-write candidate;
retain both unmodified workers as factorial controls. No alternate alignment
values or padding search. Verify emitted entries, normalized computations,
native safe correctness and direct Wasm scalar-rank compilation. Repeat the
focused target/protected screen with all four source arms and mapped C controls.
A passing screen still requires coordinated broad-board and second native x86
qualification before adoption.

Both aligned snapshots pass native safe unit/64-bit tests, package checks,
interoperability, differential tests and the five-target `check-32` step,
including the direct scalar-rank Wasm API probe. Baseline rank/helper RVAs
become `0xb9680`/`0xb7c40`; candidate RVAs become `0xb9600`/`0xb7bc0`.
All four entries are 64-byte aligned, and each pair retains exactly 312
normalized instructions with identical computation, globals and branch targets.

### Native x86 aligned factorial screen

All 250 workers validate: eight operation rows, ten allocator tuples, five
fresh processes per tuple for original baseline, original string candidate,
aligned baseline, aligned string candidate and C. No SMP/none median increase
exceeds 5% in any of the three prescribed comparisons, so no automatic
confirmation is triggered. The maximum is skewed write intersection +4.37%
between aligned baseline and aligned candidate.

| Operation | Original baseline | Aligned baseline | Aligned candidate | C |
| --- | ---: | ---: | ---: | ---: |
| Balanced write AND, SMP | 219.050 μs | 219.281 μs | 140.425 μs | 93.375 μs |
| Balanced write AND, libc | 440.281 μs | 441.194 μs | 355.469 μs | 92.819 μs |
| Skewed write AND, SMP | 19.164 μs | 19.005 μs | 19.835 μs | 39.111 μs |
| Balanced AND count | 2.684 μs | 2.694 μs | 2.681 μs | 68.869 μs |
| Skewed AND count | 1.010 μs | 1.011 μs | 1.006 μs | 10.241 μs |
| Cached count | 5.615 ns | 5.614 ns | 5.614 ns | 70.116 μs |
| Rank | 14.822 ms | 15.441 ms | 15.433 ms | 15.801 ms |
| RankMany | 358.488 μs | 359.400 μs | 357.450 μs | 393.000 μs |
| Large-range count | 65.031 ms | 65.655 ms | 50.404 ms | 82.526 ms |

The alignment policy removes the measured difference between the two source
contexts for scalar rank (−0.05%), but it does **not** restore original baseline
rank speed: aligned baseline increases 4.17% and aligned candidate 4.12%.
Original string candidate rank is 15.888 ms. Preserve that remaining cost;
do not describe this as an unconditional rank speedup.

The libc skewed-write reporting row increases 6.60% against original baseline
and 5.57% against aligned baseline, with overlapping ranges; it is not silently
included in the SMP/none clearance. Outliers also remain in balanced-write
aligned candidate (219.825 μs maximum versus 140.425 μs median), its C reporting
reference (381.675 μs maximum versus 92.819 μs median), cached-count C and other
rows. All raw samples remain in the private artifact directory.

After one transient load sample of 2.60%, timing was held until two snapshots
of 1.37% and 0.46% aggregate activity, with the selected logical core idle and
its sibling at or below 0.78%. The post-run snapshot is 0.91%, with both idle.
These observations do not establish continuous inactivity. This is a passing
focused median gate with the stated costs/noise, pending independent x86 and
broader qualification; it is not adoption approval.

The bounded pass stops here for the string candidate. Preserve the frozen
source and all results; defer independent native x86 confirmation and the full
board to a later qualification effort. Do not combine it with the independent
bulk-insertion candidate without measuring that exact composition.

## Independent alignment-only ARM screen

The same portable policy on macOS/aarch64 passes 500 safe tests with four
expected skips and all five direct 32-bit API compilation probes. Five fresh
interleaved baseline/aligned/C processes over eight protected rows complete
120 validated workers. Scalar rank is +0.60%, rankMany -4.03%, balanced write
intersection -0.35%, balanced count unchanged, sparse AND +0.69%, cached
cardinality +0.77%, and large-range cardinality +0.22%. Ranges overlap.

Skewed count initially flags +5.08% with overlapping ranges. Its one designated
15-worker confirmation gives 507.813 ns [460.938, 515.625] versus 476.563 ns
[445.313, 515.625]; no >5% increase reproduces. All initial and confirmation
samples are retained. Local background CPU snapshots are approximately 26%
before and 13% after; no builds overlap timing. This is alignment-policy
protection only, not an x86 string-kernel gain or full-board clearance.
Evidence stays under ignored `misc/perf59-20261226/rank-alignment-screen-m4/`
and `rank-alignment-confirmation-m4/`.

# 59-01: Compact bulk insertion on the accepted baseline

Rebase the retained same-key bitset-span helper onto exact commit `c0cd150`.
Only addMany and its noinline span helper change; preserve accepted counting
and rank alignment. Do not carry the failed historical query-alignment trial
forward. No padding, threshold tuning or production edits in this screen.

First pass native safe unit, package, interoperability and differential checks.
Then, on a quiet ARM Linux host, compare baseline/candidate/C in five fresh
interleaved processes using canonical 3-warmup/21-timed workers and batches.
Rows: sequential/random addMany, iteration, skewed write intersection, skewed
intersection cardinality, rank and rankMany. Record all medians/ranges, exact
source/binary hashes and pre/post load. Do not compile during timing.

A promising screen still requires independent-platform measurement, relevant
real-data protection and a full operation board before adoption. Preserve
earlier failed campaigns. Raw artifacts and private infrastructure remain in
ignored `misc/perf59-20261226/bulk/`.

## Final native Windows/x86 screen

The exact compact production source and revised permanent tests pass 504 native
safe tests with four expected skips, package checks, 105 C interoperability
cases, 64-bit interoperability and both 1000-iteration differential suites.
The baseline is exact `c0cd150`, already validated natively in this session.
This candidate contains neither the string-write kernel nor the new scalar-rank
alignment policy. Production source SHA256 is `1c1a0f9b27020a4e7925896698d9bec1f6ad1625135f6609951b5b56bf9f643b`;
the revised test file is `8d46ea1c1ff1ed1ce97d65116f2e87ea9cfacd33e0b4afd3fb2cae58a4715f58`.

All 105 workers validate: seven canonical tuples, five fresh interleaved
baseline/candidate/C processes, three warmups and 21 timed samples. No median
increase exceeds 5%, so the designated confirmation rule triggers no repeats.

| Operation | Baseline median | Candidate median | C median | Change |
| --- | ---: | ---: | ---: | ---: |
| Sequential addMany | 4.9864 ms | 2.0290 ms | 4.0474 ms | −59.31% |
| Random addMany | 293.6883 ms | 292.5735 ms | 331.2303 ms | −0.38% |
| Iterate | 5.1026 ms | 5.1080 ms | 5.0877 ms | +0.11% |
| Skewed write AND | 19.023 μs | 18.995 μs | 39.239 μs | −0.15% |
| Skewed AND count | 1.012 μs | 1.027 μs | 10.273 μs | +1.47% |
| Rank | 14.8349 ms | 15.3605 ms | 15.8424 ms | +3.54% |
| RankMany | 359.338 μs | 359.900 μs | 392.338 μs | +0.16% |

Sequential insertion ranges separate: baseline [4.9779, 4.9985] ms versus
candidate [2.0152, 2.0362] ms. Candidate elapsed time is 0.5013 times C's.
Rank's remaining cost is also resolved in this screen, with separated ranges
[14.8116, 14.8550] ms versus [15.2316, 15.6593] ms; preserve it rather than
claiming every operation is unchanged. All other protected ranges overlap.

Timing was held after an 8.23% aggregate post-build load snapshot until two
snapshots below 2% (1.30% and 1.76%), with the selected logical core/sibling
between 0% and 2.34%. The post-run snapshot rose to 16.45% aggregate and
13.39%/8.59% on that pair. These are endpoint observations, not evidence of
continuous inactivity; the elevated final load remains a qualification on the
measurement environment. No processes or global settings were changed.

All source/binary hashes, validation logs, per-process values and load samples
are preserved under ignored `misc/perf59-20261226/bulk-windows/`. This completes
the requested native Windows focused median gate, with the rank cost and
post-run load qualification stated above; broader evidence and integration
remain governed by the parent initiative.

### Prespecified noise-qualification confirmation

Because the first post-run snapshot was elevated and rank had a separated
3.54% cost, one additional unchanged-binary rank-only confirmation was explicitly
authorized. This is separate from the automatic greater-than-5% flag rule.
Preserve all original 105 workers; do not replace them with the confirmation.

After an initial 6.32% busy sample, two bounded-window snapshots were quiet:
0.98% and 0.85% aggregate, selected core idle and sibling between 0% and 0.78%.
All 15 fresh interleaved confirmation workers validate. Baseline rank is
14.8005 ms [14.7843, 14.8086], candidate 15.3023 ms [15.2351, 15.5634], and C
15.9507 ms [15.7645, 16.0928]. The candidate's 3.39% median cost remains
separated and below the 5% gate: retain it as a measured tradeoff, not noise.
The post-confirmation snapshot is 2.68% aggregate, with the selected pair below
0.8%. Again, these snapshots do not establish continuous host inactivity.

A read-only code audit finds rank's 188 and its helper's 124 normalized
instructions identical to baseline, including computation and referenced
globals; only placement/call displacements differ. This static observation
does not by itself causally attribute the bulk candidate's rank cost.
No code variants, extra offsets or additional timings follow this confirmation.

## Independent macOS/aarch64 screen

The frozen compact source passes 500 safe tests with four expected skips,
105 CRoaring interoperability cases and 64-bit interoperability. A separate
mixed-container, duplicate and endpoint oracle also passes (199 tests, two
expected skips including imported module tests).

Five fresh interleaved baseline/candidate/C processes across seven rows
complete all 105 workers. Sequential addMany improves from 2.269 ms
[2.261, 2.282] to 1.919 ms [1.862, 1.984], a 15.43% reduction; C measures
2.061 ms. Random insertion increases 1.13%, iteration 0.61%, skewed write
intersection 1.78%, skewed count 1.69%, and rank 0.17%; their ranges overlap.
RankMany medians improve 8.21%, but ranges overlap, so no resolved gain is
claimed. No median increase exceeds 5% and no confirmation is triggered.

Local aggregate background activity is approximately 10.4% before and 12.8%
after, with no concurrent builds; these are snapshots, not continuous
monitoring. This is a promising screen, not full-board qualification.
Raw evidence remains under ignored `misc/perf59-20261226/bulk-m4-screen/`.

## Native Linux/aarch64 correctness

The frozen bitmap source has SHA256
`1c1a0f9b27020a4e7925896698d9bec1f6ad1625135f6609951b5b56bf9f643b`.
Native safe tests pass 500 cases with four expected skips; package checks,
both interoperability executables and both differential suites pass. The
standalone mixed-container insertion oracle passes 199 tests with two expected
skips. These checks precede timing, with no compilation during measurement.

The first controller attempt incorrectly read the worker manifest from stdout
although the worker emits it on stderr. It stopped after the first worker
with a missing-batch lookup error. Preserve that failed attempt; the corrected
controller captures both streams, verifies matching manifests and restarts
the entire timing screen in a separate output directory with fresh processes.

Five fresh interleaved processes per arm complete 105 canonical workers:

| Operation | Baseline median | Candidate median | C median | Change |
| --- | ---: | ---: | ---: | ---: |
| Sequential addMany | 10.618 ms | 3.504 ms | 6.343 ms | −67.00% |
| Random addMany | 830.492 ms | 832.473 ms | 910.802 ms | +0.24% |
| Iterate | 15.605 ms | 15.570 ms | 16.706 ms | −0.23% |
| Skewed AND write | 67.005 μs | 66.989 μs | 98.903 μs | −0.02% |
| Skewed AND cardinality | 2.942 μs | 3.250 μs | 31.515 μs | +10.50% |
| Rank | 21.206 ms | 21.206 ms | 27.382 ms | −0.001% |
| RankMany | 711.137 μs | 711.045 μs | 751.885 μs | −0.013% |

Sequential insertion ranges separate: baseline [10.521, 10.649] ms versus
candidate [3.495, 3.510] ms. The candidate is 0.552 times C elapsed time.
All protected-row ranges overlap. The skewed-cardinality median flag receives
one designated five-process-per-arm confirmation: 3.023 μs [2.783, 3.880]
versus 3.112 μs [2.887, 3.969], or +2.95%; C is 31.513 μs. The initial
increase does not reproduce above 5%, and neither run has separated ranges.
Retain both runs; this does not establish a count-query speedup.

All 120 accepted workers pass canonical validation. Initial one-minute load
is 0.373, below the declared 0.5 threshold; final load is 1.0 following the
single active benchmark process. Snapshots are not continuous monitoring.
The native ARM screen is promising, with no confirmed protected regression;
adoption still depends on independent native screens, the full operation
board and real-data checks. Exact worker hashes, individual output, ranges,
load snapshots and the failed controller attempt remain in ignored artifacts.

## Independent macOS/aarch64 real-data guard

The M4 original seven-operation real-data suite completes 315 workers with
matching corpus fingerprints, logical digests and input cardinalities. Initial
median flags are US serialization +7.84%, Census pair AND +9.52%, and WikiLeaks
pair OR +5.60%, all with overlapping ranges. One designated five-process
baseline/candidate/C confirmation per flagged row (45 workers) gives +4%, 0%,
and -5.05%, respectively, again with overlapping ranges. No initial flag
reproduces above 5%; retain both runs. Background CPU after the initial run
is approximately 12.3%. This does not establish a query speedup.

The full M4 board completes 860 validated workers: 42 operation rows and
68 Rawr allocator tuples, with five fresh interleaved processes. No tuple,
including libc/arena reporting variants, has a median increase above 5%.
The maximum is rankMany +3.901%, with overlapping ranges. No designated
confirmation is triggered. Sequential SMP insertion is 2.270 ms
[2.261, 2.281] versus 2.000 ms [1.982, 2.051], an 11.89% reduction;
libc improves 12.86%. This is smaller than the focused screen, but remains
separated. Aggregate CPU after the board is approximately 25%; snapshots
cannot establish continuous isolation. No builds overlapped timing.
Artifacts are in ignored `misc/perf59-20261226/bulk-board-m4/`.

## Independent native Linux x86 screen

The same frozen bitmap source (`1c1a0f9b27020a4e7925896698d9bec1f6ad1625135f6609951b5b56bf9f643b`)
passes 504 safe unit tests with four expected skips, package checks, both
interoperability suites, both 1,000-case differential suites, and the separate
mixed-container oracle (201 passed, two expected skips). The baseline is exact
`c0cd150`; no rejected N1 source is present in this candidate.

Five fresh interleaved baseline/candidate/C processes complete all seven rows
(105 workers), using unchanged canonical batches and 3 warmups/21 timed samples.

| Operation | Unit | Baseline median [range] | Compact median [range] | Change | C median |
| --- | --- | ---: | ---: | ---: | ---: |
| Sequential addMany | ms | 8.3977 [8.3773, 8.4028] | 3.0770 [3.0736, 3.0892] | −63.36% | 5.7514 |
| Random addMany | ms | 513.843 [512.744, 514.798] | 513.238 [511.462, 514.769] | −0.12% | 571.143 |
| Iterate | ms | 12.4814 [12.4573, 12.8754] | 12.5470 [12.5016, 12.8113] | +0.53% | 15.2210 |
| Skewed write AND | us | 37.8283 [37.3254, 38.3295] | 38.4341 [37.1917, 39.2249] | +1.60% | 54.5111 |
| Skewed AND cardinality | us | 1.7778 [1.7767, 1.9561] | 1.7845 [1.7833, 1.7874] | +0.38% | 18.2409 |
| Rank | ms | 23.4611 [23.3849, 23.5209] | 21.5569 [21.5426, 21.5759] | −8.12% | 27.6674 |
| RankMany | us | 575.312 [573.742, 575.600] | 575.557 [575.347, 576.673] | +0.043% | 740.167 |

No median increase exceeds 5%, so no confirmation is triggered. The sequential
gain is separated and the compact result takes 0.535 times C's time. The rank
movement is incidental to this binary; no changed rank algorithm or general
query gain is claimed.

The controller waited for the one-minute load average to fall below 0.5 after
all builds completed (observed 0.449). It pinned workers to one logical CPU.
A one-second actual-CPU observation during timing found only the benchmark
worker active on that CPU, its sibling 0.97% busy, and the other two logical
CPUs 0% and 1.96% busy. This is a spot observation, not continuous isolation
evidence. Post-screen load average is 0.996, including the completed benchmark
work. No builds overlapped timing. Raw logs, manifests, hashes, load snapshots
and controllers are retained in ignored `misc/perf59-20261226/bulk-x86/`.

## Final candidate portability and native validation

The final validation snapshot preserves runtime bitmap hash `1c1a0f9b…`
and adds only the revised permanent insertion tests. Its full
`bitmap_tests.zig` SHA256 is
`8d46ea1c1ff1ed1ce97d65116f2e87ea9cfacd33e0b4afd3fb2cae58a4715f58`.
The tests exercise known and lazy bitset cardinality, duplicate and unsorted
same-key spans, cross-key transitions, existing array/bitset/run containers,
endpoints, and allocation failure. Lazy cache contents are checked before
materializing them for the strict container validator. The initial test
fixture's attempt to validate an intentionally unknown cache was corrected;
no runtime change was needed.

Native Linux/aarch64, FreeBSD/aarch64 and NetBSD/aarch64 each pass all 25
requested build steps: 504 unit tests with four expected skips, package
consumption, 105 CRoaring interoperability cases, 64-bit interoperability,
and both 1,000-case differential suites. Commands on each platform are:

```bash
zig build test test64 check-package validate validate64 difftest difftest64 -Doptimize=safe -j2 --summary all
```

The same Linux/aarch64 snapshot also passes `zig build check-portability
check-32 -j2 --summary all`: all 18 portability cells compile their control,
probe and package targets, both CRoaring feature-option checks pass, and all
five 32-bit API targets compile (including the expanded rankMany probe).
Cross-target compilation is not a claim of native runtime validation on
those other platforms.

All three native snapshots' source hashes match the frozen local snapshot.
Checks run sequentially across the ARM fleet with no concurrent timing.
No host defaults or production files change. Completed generated scratch
caches are removed only where necessary for capacity; logs and source evidence
remain in ignored `misc/perf59-20261226/bulk/final-validation/`.

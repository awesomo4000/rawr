# 70-07: Native x86 bitset and run export guards

## Goal and frozen inputs

Compare published pre-export baseline `7f397c8` with committed `652444e`
without changing either implementation. Protect explicitly verified bitset
and run containers, plus mixed containers, independently of the array-heavy
corpora. The accepted bitmap runtime remains SHA-256
`2080e7a41887cbe54efc5872b82b767943394ab1f8b3b8a1cec4b8dcbcf553e2`.
The shared diagnostic is frozen at
`a41086b7d2dc22b7f8152664a319b65744136dc97762a20e9cdfb488455b333f`.
Private scripts, machine details and raw evidence remain in ignored
`misc/perf70-followups/linux/`.

## Protocol

Seven fixed shapes cover sparse, half-full and full bitsets; long, full and
short runs; and mixed array/bitset/run containers. Allocate output before
timing and check complete values, exact lengths, canaries and container types
outside the clock. Safe and optimized builds both undergo all 28 functional
cells before measurement. Pin source and executable hashes before validation.

Warmup counts are **total individual exports**, either 3 or 384. Each of 21
measured samples performs exactly 32 exports. Retain all raw batch durations
and normalize each process median by 32. This is different from warming up
whole 200-bitmap corpus cycles; do not pool those protocols.

Five fresh processes per shape/warmup/implementation give 140 initial
workers. The cell list is shape-major, warmup-major, baseline then accepted.
Each round rotates that full list left by the round index and reverses odd
rounds, matching the independent platform campaign. Every median increase
above 5% gets one independent five-process-per-arm confirmation using the
same rotation rule. Confirmed separated regressions require investigation;
no source variants or layout sweeps are authorized here.

One fixed logical CPU is used. Require two consecutive quiet observations
before each campaign, bounded to 24 attempts; record actual CPU use and
averaged load. Never overlap builds with timing. A load-blocked campaign
remains unresolved rather than weakening the gate.

## Checklist

- [x] Native safe and optimized functional checks completed.
- [x] Frozen initial comparison completed.
- [x] Any designated confirmations completed: none triggered.
- [x] Results and remaining limitations recorded; no active jobs remain.

## Results

All 56 safe/optimized functional checks and 140 fresh measured workers pass
complete value, type, length, canary and digest validation. No median
increase exceeds 5%, so no confirmation is triggered. Native disassembly
retains the noinline exporter and 32 actual exporter calls per timed sample,
plus a separate warmup-loop call; the exporter calls the bitmap API.

Times below are microseconds per export, normalized from the fixed 32-export
batch. Brackets show all five process medians' minimum and maximum, rounded
for display; unrounded samples remain in the private artifacts.

| Shape | Warmups | Baseline | Accepted | Change |
|---|---:|---:|---:|---:|
| Sparse bitset | 3 | 3.437 [3.432, 3.677] | 3.430 [3.428, 3.549] | -0.22% |
| Sparse bitset | 384 | 3.438 [3.431, 3.449] | 3.430 [3.428, 3.441] | -0.23% |
| Half-full bitset | 3 | 21.069 [20.999, 22.074] | 21.062 [21.053, 22.047] | -0.03% |
| Half-full bitset | 384 | 21.000 [20.987, 21.005] | 20.994 [20.985, 21.051] | -0.03% |
| Full bitset | 3 | 40.129 [40.097, 41.643] | 40.125 [40.100, 42.348] | -0.01% |
| Full bitset | 384 | 40.017 [39.991, 40.058] | 40.018 [39.979, 40.051] | +0.003% |
| Long run | 3 | 23.673 [23.645, 24.708] | 23.071 [23.004, 23.188] | -2.54% |
| Long run | 384 | 23.559 [23.528, 23.582] | 23.041 [22.916, 23.071] | -2.20% |
| Full run | 3 | 25.740 [25.655, 26.752] | 25.217 [25.175, 26.217] | -2.03% |
| Full run | 384 | 25.664 [25.619, 25.694] | 25.229 [25.137, 26.118] | -1.70% |
| Short runs | 3 | 23.908 [23.847, 24.896] | 23.173 [22.156, 24.469] | -3.07% |
| Short runs | 384 | 23.852 [23.836, 25.951] | 22.099 [22.092, 22.121] | -7.35% |
| Mixed | 3 | 21.154 [21.065, 22.121] | 21.168 [21.158, 22.128] | +0.067% |
| Mixed | 384 | 21.056 [21.053, 21.079] | 21.083 [21.075, 21.095] | +0.125% |

Bitsets remain effectively unchanged, with overlapping ranges. Long-run
improvements separate at both warmups, as does the extended-warmup short-run
result; other run ranges overlap. These observations do not imply a new
run algorithm: the committed change still modifies array export only.

The load gate retained two initial failed observations while compile load
decayed, then passed two consecutive observations at approximately 0.25%
and 1.00% aggregate CPU use. Post-campaign use is 0.50%. No compilation or
other benchmark overlaps timing. All jobs finished before this report.
This completes the native x86 bitset/run shape guard; independent ARM
campaign status belongs to the parent follow-up spec.

## Read-only comparison after the independent Windows flag

The short-run fixture contains 8,192 runs with three values per run, so it
executes the scalar remainder loop rather than the eight-value unrolled
body. In both native Linux binaries that loop has the same seven
instructions: move, OR, store, increment output position, increment value,
decrement remaining count, and conditional backedge. Registers differ but
the setup and outer-loop control structure do not add work or calls/spills.
The loop entry moves from offset 32 to offset 0 modulo 64 while the function
entry stays fixed. The long-run eight-value unroll also remains present.
This is a concrete code-placement difference, not evidence that it explains
the separate Windows result. No further Linux timing or source variant was
introduced for this comparison.

## Isolated short-run follow-up under 70-09

The bounded trial runtime `eb2149444e3fa2552f7de57b53072e1bef018a7c5fd4b8e3c5e5606db45c823f`
specializes only runs with fewer than eight values. Focused tests
`8b372fc918fbe2f51c4e3d71454d6e37af4cd70b7166a1c24c017c434707e7a3`
cover singleton through full runs at the maximum key, the 7/8/9 boundary,
separated runs, exact output, canaries and known/lazy caches. Native safe
tests pass 274 cases with two skips, and all 28 safe/fast shape checks match
the original fixture identities. Short runs emit direct stores and one
aggregate position update; larger runs retain the scalar remainder and
eight-value unrolled path, with the new length dispatch before them.

The three-arm shape screen completes 210 workers with no median regression
above 5% against either the old or committed implementation. Short runs
improve 28.25% and 25.10% against committed code at 3 and 384 warmups
(33.20% and 30.51% against the old baseline). The largest long/full-run
median increase against committed code is 3.00%. No confirmation is needed.

The separate four-arm corpus export screen completes 120 workers and 24
full-output checks with no flags. Against committed code, trial changes are
-2.45%/-2.11% on US Census, +0.10%/+0.55% on Census1881 and -1.76%/-2.32%
on WikiLeaks at short/extended warmup respectively. The previously accepted
array gains remain: trial export is 41–55% faster than the old baseline.
Results are preserved separately under ignored
`misc/perf70-followups/linux-runshort/`.

Final broader guards use committed `652444e` as the primary baseline, not
the older pre-export implementation. They reuse the nine canonical tuples
and all 21 real-data rows from 70-03, five fresh processes per arm and one
independent confirmation of every median regression above 5%. Export
workers remain untouched in their original trees.

Before final timing, the exact short-only runtime passes the native safe
unit suite (274 passed, two skipped), the 64-bit suite (258 passed, two
skipped), package consumer, both C interoperability validators, both
differential suites and the supported 32-bit API compile check. Final
guards are built only after those checks finish, with source, harness and
binary hashes retained for both arms.

The final canonical guard blocks this trial: `rank/none` increases 11.72%
initially, then 11.54% in its one designated unchanged-binary confirmation,
with separated ranges both times. Canonical-cycle milliseconds are:

| Rank comparison | Committed | Short-run trial |
|---|---:|---:|
| Initial | 21.535835 [21.487474, 21.812796] | 24.059645 [23.920827, 24.416412] |
| Confirmation | 21.542394 [21.520920, 21.562998] | 24.028340 [23.890220, 24.090426] |

All other eight canonical tuple medians increase by at most 0.264%; export
tuples improve 0.53–4.74% against committed code. The initial 135 workers
and 15 confirmation workers all validate. The confirmed regression stops
qualification before the planned all-21-row real-data guard; that campaign
was **not run** for this trial. The successful targeted shape/corpus screens
and correctness checks do not override this failure. No source change or
additional timing was introduced after the confirmation; no jobs remain.

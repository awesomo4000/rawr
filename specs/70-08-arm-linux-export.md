# 70-08: Independent ARM Linux export follow-up

## Scope

Compare baseline `7f397c8` and committed `652444e` on native ARM Linux,
independent of the macOS machine. Use the unchanged frozen corpus-export
harness and the shared explicit-shape diagnostic. No algorithm or production
source changes are authorized in this lane.

## Protocol and gates

Build both arms before timing. Verify runtime and harness hashes, native safe
checks, exact shape/container/output checks, and corpus signatures. Source
construction and output allocation remain outside timing. The shape diagnostic
uses total warmups of 3 or 384 single exports and 21 samples of 32 exports;
report ns/export by dividing batch durations by 32. Preserve every inner
duration but use fresh processes as the independent observations.

Run five fresh processes per cell: 140 shape workers (seven shapes, two
warmup settings, two arms) and 90 corpus workers (three datasets, two warmup
settings, baseline/committed/C). Rotate cell order by process round and reverse
odd rounds. A median slowdown greater than 5% receives one independent fixed
confirmation; retain overlapping ranges and all initial results.

Pin timing to a declared logical CPU. Before each campaign require two
consecutive two-second counter observations at or below 2% busy for both the
aggregate and selected CPU, with at most eight attempts separated by ten
seconds. Retain every attempt and endpoint observations. Existing idle virtual
machines share this physical host, so these checks do not establish continuous
isolation. Do not alter host configuration or overlap builds and timing.

If target and shape comparisons have no confirmed regression, run the existing
nine canonical export/query guard tuples and the 21-row real-data board with
the retained strengthened 3/21 full harness. Report shape/corpus findings before
that expansion. Never substitute the export-only harness for other operations.

## Status

- [x] Confirmed native Cortex-A76 Linux, separate from the macOS host.
- [x] Verified the retained compiler and corpus availability.
- [x] Native builds, correctness, signatures and hashes complete.
- [x] Shape and corpus comparisons complete.
- [x] Designated confirmations complete if triggered (none triggered).
- [x] Broader guards complete for the short-run-only trial; global rejection recorded.

Private source snapshots, machine details, raw logs, binary hashes and
orchestration are retained in ignored artifacts.

## Native validation

All builds finished before timing. Accepted-source native validation passed
25/25 steps: 528 tests passed with four skips, package validation covered 35
allowlisted files, both interoperability suites passed, and both 1,000-case
differential suites passed. Both baseline and accepted safe/fast shape binaries
passed their checks. Runtime hashes match the frozen baseline and committed
implementation; the shape harness is
`a41086b7d2dc22b7f8152664a319b65744136dc97762a20e9cdfb488455b333f`,
and the corpus harness is
`2f58012a798ebfd70079ab5b70e9c2c67185a040c230de68ec4ddf198aff9872`.

Native emitted-code inspection found one warmup-loop call site and 32 actual
timed calls to the noinline wrapper, which calls `toArray`. The wrapper's
instructions and address match across the two arms; export was not hoisted.
All timed workers matched their metadata, full output signatures, 21 raw
samples, and reported sample median. Shape checks also verify actual container
types, independent expected values, exact lengths and surrounding canaries.

## Explicit shapes: 140 valid workers

Each cell has five fresh processes. Times are median ns/export, normalized
from the fixed batch of 32. Entries show baseline → accepted. Full process
ranges, paired observations and raw inner samples remain in private artifacts.

| Shape | 3 total warmup exports | 384 total warmup exports | Accepted/baseline ratios (3 / 384) |
| --- | ---: | ---: | ---: |
| Sparse bitset, 4,097 values | 5,050.34 → 5,010.41 | 5,051.53 → 5,009.28 | 0.9921 / 0.9916 |
| Half bitset, 32,768 values | 40,484.50 → 39,562.03 | 40,444.56 → 39,576.53 | 0.9772 / 0.9785 |
| Full bitset, 65,536 values | 81,835.91 → 80,025.72 | 81,892.03 → 79,973.03 | 0.9779 / 0.9766 |
| Long run, 60,000 values | 27,795.22 → 27,558.53 | 27,793.50 → 27,542.31 | 0.9915 / 0.9910 |
| Full run, 65,536 values | 30,357.16 → 30,096.16 | 30,351.94 → 30,095.00 | 0.9914 / 0.9915 |
| 8,192 short runs, 24,576 values | 30,787.16 → 30,784.22 | 30,785.97 → 30,784.84 | 0.9999 / 1.0000 |
| Mixed array/bitset/run | 39,621.66 → 39,575.94 | 40,411.00 → 39,563.22 | 0.9988 / 0.9790 |

No accepted median increased, so no confirmation was triggered. The short-run
case overlapped at both warmup settings: ranges were 30,757.06–30,805.06 versus
30,747.81–30,787.12 ns at three warmups, and 30,783.09–30,791.19 versus
30,783.06–30,787.69 ns at 384. The Windows short-run regression did not
reproduce on this ARM platform. Sparse bitsets, short-warmup half bitsets,
long-warmup full runs, and short-warmup mixed shapes also overlapped. Other
small improvements had separated observed ranges; they do not establish a new
algorithmic improvement in the unchanged bitset/run paths.

## Corpus export: 90 valid workers

Times are median [minimum, maximum] ns per bitmap across five fresh processes.
Each timed cycle exports the 200 canonical input bitmaps. The output buffer is
preallocated; these are not allocating-export or serialization measurements.

| Dataset / warmups | Baseline | Accepted | CRoaring |
| --- | ---: | ---: | ---: |
| US Census / 3 | 65.56 [64.44, 105.47] | 54.35 [53.05, 86.20] | 104.44 [103.33, 165.37] |
| US Census / 384 | 61.76 [61.11, 98.52] | 50.00 [49.81, 50.37] | 100.09 [97.50, 100.74] |
| Census1881 / 3 | 3,066.49 [3,057.24, 3,170.47] | 2,171.40 [2,128.99, 2,182.88] | 5,407.98 [5,397.61, 5,425.39] |
| Census1881 / 384 | 3,096.03 [2,971.77, 3,104.08] | 1,871.03 [1,852.69, 2,068.71] | 5,408.91 [5,399.36, 5,409.83] |
| WikiLeaks / 3 | 816.76 [814.08, 818.71] | 414.44 [412.69, 423.70] | 1,549.27 [1,545.74, 1,552.78] |
| WikiLeaks / 384 | 834.08 [801.86, 846.02] | 404.63 [400.56, 410.28] | 1,541.12 [1,540.10, 1,543.81] |

Accepted/baseline ratios were 0.8292/0.8096 for US Census, 0.7081/0.6043 for
Census1881, and 0.5074/0.4851 for WikiLeaks (short/long warmup). US Census at
three warmups overlapped; the other five comparisons had separated ranges.
No slowdown flag or confirmation was triggered. These results establish ARM
corpus-export coverage independently of the load-blocked macOS attempts.

## Load and remaining scope

Both campaigns passed the first two counter observations. Shape preflight
aggregate busy percentages were 0.125% and 0.000%; selected-core values were
both zero. Shape endpoint was 0.250% aggregate and zero on the selected core.
Corpus preflight was 0.125% aggregate twice and zero on the selected core;
both endpoint counters were zero. All workers used the same selected CPU.
No builds overlapped timing and no host configuration was changed.

The platform still had background services and idle virtual machines, and
frequency was not locked. Some sparse-bitset and US Census process maxima were
substantially above their medians; every observation is retained. Endpoint
checks do not prove isolation throughout a campaign or identify the reason
for an outlier.

The 230-worker committed shape/corpus target stage is complete. Broader guards
were initially held for review of the independent Windows short-run finding.
The subsequent explicitly authorized short-run-only experiment follows below;
the committed results and binaries remain preserved separately.

## Short-run-only trial: native preflight and target results

The second bounded trial from the parent initiative has runtime SHA-256
`eb2149444e3fa2552f7de57b53072e1bef018a7c5fd4b8e3c5e5606db45c823f`
and tests `8b372fc918fbe2f51c4e3d71454d6e37af4cd70b7166a1c24c017c434707e7a3`.
Only runs containing fewer than eight values take the new direct-store path;
the original longer-run source remains. No ARM-specific variant was made.

Initial native tests passed 532 tests with four skips. Both safe and fast shape
checks matched the baseline's complete output, type and digest metadata in all
28 invocations. Emitted ARM code uses straight-line stores and length exits
for short runs; the three-value shape avoids the prior per-value loop. The
longer-run inner loop retains its four-value unrolling and registers. The
function grows from 1,344 to 1,472 bytes, with the same 32-byte prologue and no
additional saved registers or spills observed.

The released three-arm shape screen completed 210 valid workers (old baseline,
committed export optimization, and short-run trial). Trial/committed short-run
ratios were 0.7239 and 0.7240 at three and 384 total warmup exports, respectively,
with separated ranges: approximately 27.6% less time. All other trial/committed
shape ratios were between 0.9996 and 1.0018. The long/full-run long-warmup
increases of about 0.18%/0.14% had separated ranges but remained well below the
predeclared 5% gate. The largest trial/old-baseline median increase was 1.6%
for the mixed shape, with overlapping ranges. No confirmation was triggered.

The four-arm corpus screen completed 120 valid workers, adding CRoaring to the
three Rawr arms. Trial/committed ratios were:

| Dataset | Three warmups | 384 warmups |
| --- | ---: | ---: |
| US Census | 0.9860 | 1.0074 |
| Census1881 | 0.9820 | 0.9794 |
| WikiLeaks | 1.0022 | 1.0170 |

All trial/committed corpus ranges overlapped and no slowdown exceeded 5%.
Trial/old-baseline ratios remained between 0.5103 and 0.8125. All 330 trial
target workers passed metadata, full output and sample-median checks. No
confirmation or source adjustment followed these results.

Final exact-source validation completed 31/31 steps, including package checks
(35 allowlisted files), both interoperability suites, both 1,000-case
differential suites, and all five 32-bit targets. The same runtime and tests
that passed the initial 532-test native check were retained without edits.

## Short-run-only trial: broader guards and final disposition

All 135 canonical workers passed. Trial/committed median ratios were:

| Tuple | Ratio | Observed ranges |
| --- | ---: | --- |
| Preallocated export | 0.9944 | Overlap |
| Allocating export, SMP | 1.0024 | Overlap |
| Allocating export, libc | 0.9972 | Overlap |
| Iteration | 1.0058 | Overlap |
| Rank | 0.9920 | Separated, trial faster |
| Rank-many | 1.0003 | Overlap |
| Select | 1.0023 | Overlap |
| Skewed array intersection | 1.0004 | Overlap |
| Skewed array intersection cardinality | 1.0007 | Overlap |

The strengthened 3/21 real-data board completed all 315 workers across its 21
rows. Every trial/committed range overlapped. Median ratios ranged from 0.9772
to 1.0158; the largest increase was WikiLeaks export at 1.58%. No canonical or
real-data cell triggered the greater-than-5% confirmation gate. These existing
workers emit validated process medians, not the individual inner durations;
their complete outputs and manifests are retained.

All four trial stages passed their first two load observations. Aggregate busy
values were at most 0.753%, selected-core values at most 0.995%; endpoint
aggregate values were 0.501%, 0.125%, 0.499%, and 0.251% for shapes, corpus,
canonical guards, and real-data guards, respectively. No builds overlapped
timing. The prior background-service, frequency and endpoint-monitoring limits
still apply.

The ARM trial completed **780 valid timed workers**: 210 shapes, 120 corpus,
135 canonical guards, and 315 real-data guards. No ARM confirmation was
required. Nevertheless, the trial is **not adopted**: the independent native
x86 Linux rank guard confirmed an 11.54% slowdown with separated ranges
(21.542 → 24.028 ms). That cross-platform blocker rejects the second bounded
trial globally. ARM's final fixed real-data stage had already finished when
the rejection arrived. All jobs are stopped, the frozen artifacts are retained,
and no further source variants, integration, or timing expansion follow here.

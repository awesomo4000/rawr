# 70-01: Native baseline export confirmation

## Goal and scope

Confirm baseline `toArray` performance with total warmup cycles 3 and 384,
21 individual timed cycles, and reusable output storage allocated before timing.
Use the accepted portable implementation only. No algorithm candidate, allocator
policy change, production edit or publication belongs to this experiment.

## Protocol and validation

The isolated shared harness changes the real-data worker's warmup count at
runtime, emits all 21 durations, and restricts execution to value export. Both
Rawr and CRoaring output every input bitmap into a preallocated buffer. Outside
timing, compare the complete exported values against every corpus input and
retain the original digest/shape metadata. Validate all twelve dataset/library/
warmup settings with `--check` before timing and reject invalid warmup options.

One fixed campaign has 18 cells: three datasets, Rawr/C, and two warmup counts
(12 new cells), plus the original three-warmup Rawr/C workers on all datasets
(six context controls). Run five fresh processes per cell, 90 workers total.
Order new cells by dataset, warmup, Rawr/C; append original cells by dataset,
Rawr/C. Rotate the 18-cell list by process round 0..4 and reverse odd rounds.
This is deterministic partial balancing, not complete position balancing.
Keep all samples and process medians. No selective retries or source variants.

Verify native hashes, no build/timing overlap, and two consecutive quiet CPU
observations before timing within one bounded window. Preserve endpoint load
samples without claiming continuous monitoring. Normalize cycle times by 200
source bitmaps, not by their unequal cardinalities. Compare libraries at equal
warmup; report new/original context effects separately. Original workers emit
process medians only. No broad operation board or new performance adoption is
implied by this baseline diagnostic.

## Checklist

- [x] Frozen shared harness and native functional validation.
- [x] One fixed campaign completed or precise blocked state retained.
- [x] Full ranges, context effects and conclusions recorded.

Private evidence: `misc/perf70/windows/`.

## Baseline outcome

Harness SHA256 `2f58012a798ebfd70079ab5b70e9c2c67185a040c230de68ec4ddf198aff9872`;
native executable `81c8825cf2cec2b991c9c93e3a0cb743150c0907a69e59489a4d97e7e0125805`.
Twelve full-output functional modes and invalid-warmup rejection checks pass.
All 90 fixed workers are valid, with 1,260 new-worker inner durations and 30
original-control medians. Source/output digests match throughout.

| Corpus / warmups | Rawr ns/bitmap median [range] | C ns/bitmap median [range] | Rawr/C |
|---|---:|---:|---:|
| US / 3 | 30.0 [27.5, 47.0] | 47.5 [47.0, 54.0] | 0.632, touching ranges |
| US / 384 | 28.5 [28.5, 29.0] | 46.5 [46.5, 47.5] | 0.613, separated |
| Census / 3 | 1496.5 [1369.0, 1503.5] | 700.5 [645.0, 725.5] | 2.136, separated |
| Census / 384 | 1496.5 [1463.0, 1528.5] | 701.5 [614.5, 783.0] | 2.133, separated |
| Wiki / 3 | 371.0 [368.5, 457.5] | 148.5 [147.5, 294.0] | 2.498, separated |
| Wiki / 384 | 369.5 [364.5, 419.5] | 148.5 [146.0, 216.5] | 2.488, separated |

Extended warmup does not close the Census/Wiki gap. New/original short-warmup
context ratios for Rawr are 0.857 / 1.006 / 1.000 for US/Census/Wiki; C ratios
are 1.000 / 1.079 / 1.003. All context ranges overlap. Original control ranges,
all five values and paired ratios remain in `campaign/summary.json`.

Actual timed code calls a 1,518-byte `toArray` function for every bitmap. The
array emission loop is scalar, unrolled eight times (`movzwl`, `orl`, `movl`),
with a scalar tail. No widening-vector instructions or alias-versioning branch
appear in that array path. This supports the separately proposed explicit
eight-lane widening experiment; it does not establish a candidate gain.

Two accepted pre-timing aggregate observations are 0.87% and 1.17%, with the
selected CPU and sibling at most 0.53%. Post-timing aggregate is 2.07%, selected
1.54%, sibling 0.77%. These are endpoint samples, not continuous idle evidence;
all outliers remain. No additional baseline measurement was taken.

## Authorized candidate continuation

Following the confirmed gap, validate the frozen eight-lane widening candidate
with native safe tests, interoperability/differential checks and twelve complete
export checks. Inspect actual vector emission. Then run one 90-worker screen:
baseline, candidate and C at 3/384 warmups across three corpora, five fresh
processes each. Rotate/reverse dataset-major, warmup-major, baseline/candidate/C
order as above. Use unchanged shared harness and fresh baseline controls. This
screen cannot substitute for later broader operation guards.

- [x] Native candidate correctness and vector code audit.
- [x] Fixed candidate target screen and qualifications.

Candidate one (`3661aded…`) passes all 35 native preflight steps: 528 tests,
four skips, package, both interoperability/differential suites and check-32.
All twelve output-validation modes pass. Its 1,837-byte export function emits
`vpmovzxwd`, `vpor`, and `vmovdqu`; the compiler unrolls eight vector blocks.

All 90 candidate-screen workers pass validation. Median [range] ns/bitmap:

| Corpus / warmups | Baseline | Candidate | C |
|---|---:|---:|---:|
| US / 3 | 29.0 [20.0, 47.5] | 35.0 [35.0, 35.5] | 47.5 [46.5, 49.0] |
| US / 384 | 28.5 [28.5, 29.0] | 34.5 [34.5, 37.5] | 46.5 [46.5, 50.0] |
| Census / 3 | 1323.0 [1322.0, 1350.0] | 482.0 [481.0, 482.5] | 532.5 [529.0, 536.0] |
| Census / 384 | 1319.5 [1318.0, 1321.5] | 481.0 [479.0, 485.0] | 527.5 [527.0, 534.0] |
| Wiki / 3 | 371.0 [369.0, 371.5] | 122.5 [122.0, 123.0] | 148.0 [147.0, 148.5] |
| Wiki / 384 | 370.0 [368.5, 375.0] | 122.0 [120.5, 122.5] | 147.5 [146.5, 149.0] |

Despite separated 63.5%/67.0% Census/Wiki gains, US regresses 21.05% after
extended warmup with separated ranges; the short-warmup 20.69% increase
overlaps. Candidate one is not qualified for broader adoption. Its complete
screen is retained under `candidate-campaign/`, including baseline drift from
the prior campaign; gains use only freshly interleaved controls. Pre-load
aggregate observations were 2.00% (unrounded below 2%) and 1.17%, selected/
sibling at most 1.56%. Endpoint aggregate 0.91%, selected/sibling both zero.

## Single tiny-path follow-up

An independently audited added scalar-tail setup cost motivates one explicit
length-below-eight scalar path before vector bookkeeping. Preserve candidate
one. Frozen candidate two is `2080e7a41887cbe54efc5872b82b767943394ab1f8b3b8a1cec4b8dcbcf553e2`;
test source remains `7a3fae3f6ea2d92f6c892e437fb6e8103337958f8d06503ed56ffb5172711166`.
Run native safe tests and twelve full-output checks, verify emitted tiny-path
bookkeeping is removed, then one fresh 90-worker screen with the identical
baseline/candidate/C protocol. No layout sweep, helper outlining, or selective
retry. Broader guards remain conditional on this screen.

### Tiny-path outcome

Both native safe suites pass (528 tests, four skips), and all twelve full-output
checks pass. Code inspection confirms cardinalities below eight branch directly
to bounded scalar emission, avoiding the generic vector-tail bookkeeping.
Vector widening remains. The export function is 1,997 bytes at the same entry
as both preceding binaries. Candidate executable SHA256 is
`f8b879a0f2d546e38f5e5f3349d5da6b58fc376bd8e68fcaed40d7ced9dd6b70`;
candidate-one executable remains
`1749cfab2a944a2034f78b23a66690cc42633990823f9da0f539a4cc61baf9f1`.

All 90 fresh workers pass. Median [range] ns/bitmap:

| Corpus / warmups | Baseline | Candidate two | C |
|---|---:|---:|---:|
| US / 3 | 29.0 [28.5, 52.0] | 24.5 [24.0, 25.0] | 48.5 [46.5, 49.5] |
| US / 384 | 28.5 [28.5, 29.0] | 24.0 [23.5, 24.5] | 46.5 [46.5, 47.0] |
| Census / 3 | 1324.0 [1323.0, 1614.5] | 479.5 [478.5, 481.0] | 531.5 [528.5, 836.5] |
| Census / 384 | 1334.0 [1320.0, 1373.0] | 489.5 [474.0, 501.0] | 535.5 [528.0, 572.0] |
| Wiki / 3 | 371.0 [369.5, 371.0] | 113.0 [111.5, 113.5] | 148.5 [147.5, 260.0] |
| Wiki / 384 | 369.5 [366.0, 585.5] | 111.0 [110.5, 112.0] | 149.0 [147.0, 150.5] |

All six candidate/baseline contrasts have separated observed ranges: US improves
15.5/15.8%, Census 63.8/63.3%, Wiki 69.5/70.0% at 3/384 warmups respectively.
The candidate is below C in all six cells, also with separated ranges. These
are narrowly scoped corpus export results, not broad regression clearance.
All outliers and paired ratios remain in `tiny-campaign/`; no retiming occurred.

Accepted pre-load aggregate observations were 1.30% and 1.08%, selected/sibling
at most 1.57%. Endpoint aggregate is 1.04%, selected 0.78%, sibling 1.56%.
Candidate one remains rejected and preserved. Candidate two merits broader
guards, which are held for coordination; no production adoption has occurred.
All Windows build/measurement workers have exited.

## Broader guard authorization

After the passing candidate-two target screen, build a separate isolated guard
tree with unchanged candidate library source and the retained strengthened
real-data harness (SHA256 prefix `814e2d58`, three warmups/21 timed cycles).
Preserve all export-only workers. Compare these nine canonical tuples:
`to-array/none`, `to-array-alloc/smp`, `to-array-alloc/libc`, `iterate/none`,
`rank/none`, `rank-many/none`, `select/none`, `array-skewed-and/smp`, and
`array-skewed-and-cardinality/none`. Use manifest-mapped C references and five
fresh interleaved processes per arm. Rotate arm position and reverse odd rounds.

Also compare all 21 original real-data operation rows with five fresh processes
per baseline/candidate/C arm. Preserve every median increase exceeding 5%,
then run that flagged row once independently with five fresh processes per
arm. A confirmed separated regression blocks expansion/adoption. No source
variant or additional favorable retry is authorized. Quiet-window and endpoint
load requirements remain unchanged. These are selected regression guards,
not a complete canonical operation board.

The nine-tuple guard completes 135/135 valid workers with no flags or repeats.
Candidate/baseline median changes: skewed AND −0.75%, skewed count +0.63%,
iterate −0.73%, rank −1.28%, select −0.02%, rank-many −0.08%; all overlap.
Canonical to-array improves 14.48% with separated ranges; allocating export
improves 19.27% with SMP (overlap) and 12.50% with libc (separated).
All process ranges and reference mappings are retained in
`rawr70-guards-results/focused/`. No broad operation claim beyond these tuples.

All 21 real-data rows complete 315 valid workers. Only Census ANDNOT exceeds
the 5% initial median threshold: +9.57%, with overlapping process ranges.
Its single predeclared independent confirmation completes 15 workers and does
not reproduce the increase: baseline median 944.72 [879.40, 1018.59] versus
candidate 918.59 [889.95, 942.71] ns/pair, −2.77%, overlapping. Both measurements
are retained, without attributing the variation to a specific mechanism.

Among other non-export operations, the largest median increase is US total
union +2.47% with overlap; US AND +1.54%, US serialize/deserialize +1.57%,
and Wiki XOR +1.72% also overlap. No confirmed real-data regression remains.
With the canonical multi-operation harness, export improves Census 63.79% and
Wiki 67.29% with separated ranges; US 26.09% overlaps. Exact all-row process
values, C values and initial ranges are in `realdata/summary.json`; all repeated
outputs are in `realdata/repeat.json`. The different export-only and broad
harness gains must not be interpreted as source changes: binary contexts differ.

Focused guards began after aggregate 0.70/1.13% quiet observations; endpoint
aggregate was 1.17% with selected CPU 2.36% and sibling zero. Real-data guards
began after 0.65/0.87% observations and ended at 1.11%, selected/sibling zero.
These are endpoint observations only. The Windows qualification comprises 135
focused plus 315 real-data plus 15 confirmation workers, all valid. Candidate
two passes this selected guard scope; cross-platform qualification and any
production adoption remain parent decisions. No source variant, broad full
canonical board, publication or automatic adoption occurred here. All native
workers have exited; tracked spec privacy and whitespace checks pass.

# 70-03: Independent native x86 export checks

## Scope and protocol

Use the published `7f397c8` runtime, without rejected intersection or capacity
changes. The shared export harness is frozen at SHA-256
`2f58012a798ebfd70079ab5b70e9c2c67185a040c230de68ec4ddf198aff9872`.
It retains the original 200-bitmap cycle, preallocated output and fixtures,
checks every output value outside timing, and selects 3 or 384 warmup cycles
at runtime before 21 measured cycles. Five fresh processes per cell run on
one fixed logical CPU, with load checked before and after the campaign.
Original retained 3/21 workers provide contemporaneous harness controls.
Private machine details, raw samples and source hashes remain under ignored
`misc/perf70/linux/`.

## Baseline confirmation

All 90 fresh processes and 12 untimed functional checks pass. Medians below
are nanoseconds per exported bitmap; brackets contain five-process ranges.

| Corpus | Warmups | Rawr | C | Rawr/C |
|---|---:|---:|---:|---:|
| US Census | 3 | 67.935 [66.835, 69.790] | 113.225 [112.460, 116.270] | 0.600 |
| US Census | 384 | 60.720 [60.585, 61.840] | 109.735 [109.290, 110.080] | 0.553 |
| Census1881 | 3 | 2397.445 [2389.580, 2421.230] | 1094.530 [1090.870, 1100.355] | 2.190 |
| Census1881 | 384 | 2364.060 [2357.620, 2376.310] | 1086.640 [1073.175, 1098.175] | 2.176 |
| WikiLeaks | 3 | 636.675 [636.170, 639.685] | 389.375 [385.035, 390.330] | 1.635 |
| WikiLeaks | 384 | 627.800 [627.390, 628.555] | 377.770 [376.400, 379.660] | 1.662 |

Original controls reproduce Census at 2417.385 versus 1108.630 ns (2.181x)
and WikiLeaks at 663.105 versus 388.785 ns (1.706x). Thus the harness changes
move WikiLeaks absolute timing somewhat, but neither harness context nor
extended warmup eliminates the deficit. All Census/WikiLeaks Rawr/C ranges
are separated. Aggregate CPU use at both boundaries is approximately 0.25%;
the selected CPU is idle in both boundary samples.

The native array-container export loop emits eight scalar `movzwl`, OR and
32-bit store sequences per iteration, followed by a scalar tail. It does
not vectorize the widening. This directly supports the separately reviewed
eight-lane widening candidate; it does not establish its performance yet.

## Frozen candidate screen

Only the reviewed bitmap runtime and permanent tests change:

- Runtime SHA-256: `3661aded6c3ac817d7ff1cacb36d9b32966182e6fd4f44a7c43ad7f9eb01e01f`.
- Tests SHA-256: `7a3fae3f6ea2d92f6c892e437fb6e8103337958f8d06503ed56ffb5172711166`.

Run native safe tests and build the same export harness, inspect emitted
widening instructions, then validate full outputs and measure baseline,
candidate and C across all three corpora and both warmup counts. Five fresh
interleaved processes per cell give 90 workers. Preserve the baseline-only
campaign separately. No production changes or adoption follow from this
target screen alone; broader operation guards remain required.

## Candidate result: blocked by tiny-container regression

Native safe tests pass. The emitted array path uses AVX2 `vpmovzxwd`,
`vpor`, and `vmovdqu`, unrolled across four eight-element vectors. All 18
functional checks and 90 fresh measured workers pass full value and complete
RESULT signature checks. The first launch was deferred before any worker
because decaying compile load exceeded the preset averaged-load gate; that
rejection is retained separately. The actual campaign passes two consecutive
quiet observations. Aggregate CPU use is 1.75% then 0.25% before timing and
1.00% afterward; no compilation overlaps measurements.

| Corpus | Warmups | Baseline ns | Candidate ns | Change | Candidate/C |
|---|---:|---:|---:|---:|---:|
| US Census | 3 | 68.325 [66.850, 69.725] | 80.970 [80.045, 83.870] | +18.51% | 0.707 |
| US Census | 384 | 61.105 [59.890, 61.890] | 75.815 [73.855, 76.180] | +24.07% | 0.687 |
| Census1881 | 3 | 2399.260 | 1095.690 | -54.33% | 1.015 |
| Census1881 | 384 | 2353.915 | 1065.570 | -54.73% | 0.990 |
| WikiLeaks | 3 | 635.930 | 307.010 | -51.72% | 0.790 |
| WikiLeaks | 384 | 628.015 | 296.745 | -52.75% | 0.786 |

Both US regressions have separated ranges and cost approximately 13–15 ns
per exported bitmap. Both larger-corpus improvements also separate from the
baseline; Census reaches overlapping C ranges, while WikiLeaks becomes
faster than C with separated ranges. Being faster than C on US does not
clear its regression against the existing library. Stop before broader
guards or adoption and retain this exact failed candidate. No new variant
or additional confirmation was run in this screen.

Read-only disassembly attribution finds concrete extra work on nonempty
arrays of length 1–7. Both binaries skip vector setup for those arrays;
the candidate broadcast is already below the length guard. The candidate
instead enters a general post-vector tail, computes remaining length and
two-index addresses, and checks a tail-unrolling condition that tiny inputs
cannot satisfy. Excluding padding, the path before the first scalar value
load grows from 13 to 22 instructions, including one extra conditional
branch. The scalar value loop itself remains equivalent modulo registers.
The prologue and `vzeroupper` are already present in the baseline, so they
are not evidence of a new tiny-path cost. A separately reviewed tiny scalar
path could remove the observed bookkeeping; this analysis does not prove
that outlining or layout changes are required. No second variant is part
of the results above.

## Bounded tiny-path follow-up

Following the concrete extra-instruction finding, the next isolated candidate
retains the original scalar loop for arrays shorter than eight values and
exits that array arm immediately. It keeps the reviewed vector path for
larger arrays, without outlining, padding, alignment changes or a threshold
sweep. Preserve the first candidate and all its failures. Run safe tests and
inspect native disassembly first; if the compiler merges the tiny path back
into the same extra bookkeeping, stop without timing. Otherwise run the
same baseline/candidate/C screen at both warmup settings, with five fresh
processes per cell and two quiet boundary observations before starting.
The follow-up runtime SHA-256 is
`2080e7a41887cbe54efc5872b82b767943394ab1f8b3b8a1cec4b8dcbcf553e2`;
the tests and shared harness retain the hashes above.

This follow-up passes native safe tests and the codegen prerequisite. The
tiny path reaches the first value load after six non-padding instructions,
instead of the first candidate's 22. The compiler emits direct tiny stores
with length-specialized branches, separate from the retained vector path.

All 18 functional checks and 90 fresh measured workers pass, including full
RESULT signatures. Both pre-run load observations show approximately 0.50%
aggregate CPU use and an idle selected CPU; post-run aggregate use is also
0.50%. No build overlaps timing.

| Corpus | Warmups | Baseline ns | Tiny-path candidate ns | Change | Candidate/C |
|---|---:|---:|---:|---:|---:|
| US Census | 3 | 67.930 [67.200, 74.740] | 38.740 [38.270, 41.080] | -42.97% | 0.339 |
| US Census | 384 | 62.110 [60.430, 63.380] | 37.090 [36.530, 37.425] | -40.28% | 0.338 |
| Census1881 | 3 | 2411.770 [2388.230, 2552.170] | 1080.005 [1073.125, 1097.905] | -55.22% | 0.985 |
| Census1881 | 384 | 2356.685 [2348.950, 2364.070] | 1043.350 [1032.745, 1055.705] | -55.73% | 0.966 |
| WikiLeaks | 3 | 637.225 [634.750, 641.050] | 297.810 [296.245, 306.065] | -53.26% | 0.766 |
| WikiLeaks | 384 | 627.655 [627.070, 628.810] | 293.975 [287.245, 312.850] | -53.16% | 0.782 |

All six baseline/candidate improvements have separated ranges. This fixes
the first candidate's tiny-output regression while retaining the larger
export gains. The result qualifies for broader guards, not adoption:
non-export operation checks and independent architecture performance gates
remain outstanding. No broader campaign was automatically launched here.

After review of the target screen, broader qualification was explicitly
authorized on the same frozen follow-up. The nine canonical tuples are
`to-array/none`, `to-array-alloc/smp`, `to-array-alloc/libc`, `iterate/none`,
`rank/none`, `rank-many/none`, `select/none`, `array-skewed-and/smp`, and
`array-skewed-and-cardinality/none`. The real-data guard uses all 21 existing
rows and the retained strengthened 3/21 harness, not the export-only runtime
warmup harness. Preserve export binaries and build guards in a separate
tree. Both campaigns use five fresh interleaved baseline/candidate/C
processes and one independent confirmation of any candidate increase above
5%. A persistent separated regression blocks adoption. C uses its libc
allocator for either allocating Rawr tuple and `none` for nonallocating rows.

The canonical guard completes all 135 workers without a median regression
above 5%; no confirmation is triggered. `to-array` improves 25.07%,
`to-array-alloc/smp` improves 22.54%, and `to-array-alloc/libc` improves
24.47%. The largest remaining median increase is skewed AND cardinality
at 3.40%, with overlapping ranges; rank increases 0.22%, also overlapping.
Iteration, rank-many, selection and skewed write-AND do not increase.
These canonical workloads use their original normalization and must not be
equated with the per-bitmap real-data export times above.

The full real-data guard completes all 315 workers and all 21 rows with
matching output signatures. No median regression exceeds 5%, so no
confirmation is needed. The largest increase is Census XOR at 3.03%, with
overlapping ranges; WikiLeaks total union increases 0.80%, also overlapping.
Export improves 42.84% on US Census, 55.72% on Census1881 and 56.21% on
WikiLeaks, all with separated baseline/candidate ranges. Both guard
campaigns pass their consecutive pre-run quiet checks. Post-run actual CPU
use remains low; averaged load retains the expected decay from the guard
work itself.

All 450 broader guard workers are complete, with no remaining native build
or timing job. The frozen tiny-path candidate passes this platform's target
and broader qualification. Independent architecture qualification remains
a parent-initiative gate; this report does not authorize adoption by itself.
The first candidate's separated US regression remains preserved and is not
pooled with the successful follow-up.

## Checklist

- [x] Confirm baseline deficit and original-worker controls.
- [x] Inspect actual baseline export instructions.
- [x] Validate frozen candidate and emitted widening.
- [x] Complete candidate target screen.
- [x] Report disposition: first candidate rejected; tiny-path revision passes
      the target screen and all 450 broader guard workers.

# 71: Measure fragmented-run prevalence in the real datasets

## Goal

Determine how often the three cached real datasets actually use fragmented
run containers. Distinguish short consecutive streaks in the values from stored
run containers: normal sorted construction uses arrays/bitsets, so reporting
zero runs from construction alone would not answer the practical question.

## Scope and method

Use current committed library code, all 200 bitmaps in each of the three pinned
corpora, and the existing corpus loader/fingerprints. Count representations before
and after `runOptimize`. Also inspect adjacent-pair AND/OR/ANDNOT/XOR and total
union, using both original and optimized inputs, before and after optimizing
their results. These derived workload observations are not independent samples
of application usage.

For each stage report bitmaps, container types, cardinalities, stored run-length
histograms and the maximum runs per container. Record containers with at least
2,048 runs (run-entry storage at least the 8 KiB bitset payload) and with at least
8,192 runs (the regression fixture's run count). Independently census consecutive
streaks in the raw input per 16-bit chunk to avoid confusing data shape with
representation choice. Preserve raw counters and fingerprints in ignored data.

Validate every bitmap structurally and check that optimization preserves exact
exported values. This is a deterministic prevalence audit, not a timing campaign;
no quiet-host requirement, fleet run or new library optimization is necessary.
Do not extrapolate corpus frequency to all applications or imported encodings.

## Checklist

- [x] Independent raw-value streak census.
- [x] Actual source and derived-result representation census.
- [x] Validate optimization invariance and reconcile source totals.
- [x] Record counts, denominators and limits; answer prevalence question.

## Results

Audited committed library `0dcfaa36e7d54d715e025f3da1bb70b4809f8818` with
Zig 0.17.1 in safe mode. All 600 source bitmaps passed exact export comparison
against the input. Every observed bitmap passed structural validation; every
optimization preserved exact exported values. Independent Python raw-value
counts matched source cardinalities, chunk counts and all three fingerprints.

Actual source representations after `runOptimize`:

| Dataset | Run containers / all containers | Bitmaps with runs / 200 | Short entries / all run entries | Maximum runs/container |
| --- | ---: | ---: | ---: | ---: |
| US Census | 6 / 2,221 | 5 | 15 / 16 (93.8%) | 5 |
| Census1881 | 149 / 1,464 | 72 | 1,152 / 1,407 (81.9%) | 283 |
| WikiLeaks | 1,716 / 1,892 | 148 | 34,309 / 42,620 (80.5%) | 461 |

Short means cardinality 1–7 inclusive. In WikiLeaks, these short stored runs
contain 164,948 values, approximately 60% of all 275,355 source values. Thus
short-run export is a relevant workload even though the extreme fixture is
unrepresentative of these inputs. Normal `fromSorted` construction produced no
run containers, as expected from its array/bitset selection policy.

The independent raw-value census found maximum consecutive-streak counts per
chunk of 34, 2,183 and 461 respectively. Census1881 has 17 chunks with at least
2,048 natural streaks; these do not become oversized run containers. Short
streaks account for 99.98%, 99.97% and 83.00% of natural streaks respectively.
Natural streak counts must not be interpreted as actual run-container counts.

Derived workloads comprised 199 adjacent pairs for each of AND, OR, ANDNOT and
XOR plus one total union, with both original and optimized inputs: 4,782 result
objects across the three corpora. Each result was inspected before and after
optimization, giving 9,564 derived representation observations plus 1,200 source
observations. Maximum stored runs/container across derived observations:

| Dataset | Maximum runs/container |
| --- | ---: |
| US Census | 5 |
| Census1881 | 283 |
| WikiLeaks | 1,995 |

The WikiLeaks maximum occurs in the optimized total union. No observed run
container reached 2,048 runs, much less the regression fixture's 8,192
three-value runs. This supports treating the oversized fixture as an edge case
for these corpora, while retaining short-run performance as relevant. It does
not establish frequency in arbitrary applications, imported encodings or other
operation sequences. These overlapping observations are not independent
population samples, and this census measures shape rather than export time.

## Reproduction and artifacts

Ignored `misc/perf71/` contains the Zig representation census, Python raw-value
census, raw TSV, JSON summaries and an isolated archive of the committed code.
Copy `audit_run_prevalence.zig` into that archive's `src/`, compile with
`zig build-exe src/audit_run_prevalence.zig -lc -O safe -femit-bin=audit-runs`,
and run `audit-runs` with the cached corpus root as its sole argument. Capture
stderr for the TSV counters. The audit does not measure elapsed time.

SHA-256 artifact identities:

- Zig audit: `fefc8acfc1a8a614c910281edfe2fa7806cc67032734da60fdbd68bb644b56e8`
- Raw TSV: `d81e5145fbfd6977a2f5d264824231382146bfce74fb4937ccd73a4c168972c1`
- Python census: `fe913d143adc97b83a57316b7344cd1d9fd4cb03d98b357624322aafd07922cb`

Corpus fingerprints: US Census `3dda62df585f1b25`, Census1881
`03d40da10e217e89`, WikiLeaks `0140d2d90eaca255`.

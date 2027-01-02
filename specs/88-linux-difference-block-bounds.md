# 88: Skip disjoint SIMD comparisons on Linux

## Goal and mechanism

Reduce remaining Linux x86-64 WikiLeaks ANDNOT cost against `0451474`.
Sorted block bounds can prove that an eight-by-eight comparison has no
matches. A profile of adjacent array-container pairs finds disjoint ranges
in 5,050/21,405 WikiLeaks block iterations (23.6%) and 1,405/7,175 Census
iterations (19.6%). The sparse corpus has no eligible SIMD pairs.

## Scope

Test one Linux-only bounds check before the existing vector equality work.
Keep accumulated matches from preceding right blocks, output compaction,
allocation policy, and all non-Linux paths unchanged. Do not include the
unqualified initiative 87 OR candidate. Work in an ignored isolated tree.

## Validation

Run native safe suites, explicit pending-match/disjoint-block tests, existing
600-case membership/canary tests, and native 32/64-bit interoperability.
Measure all 18 real-data rows and query/downstream guards with five
interleaved processes, frozen 3/21 harness, and existing quiet gates.
Confirm slowdowns over 5% once. If promising, validate independent ANDNOT
consumers, output/allocation equivalence, and differential suites before
adoption. Record rejected results without runtime changes.

## Checklist

- [x] Implement and validate isolated candidate.
- [x] Measure real-data and regression guards.
- [x] Complete conditional qualification decision and record disposition.

## Results and disposition

Do not adopt: the target workloads do not improve. WikiLeaks ANDNOT changes
from 811.76 to 813.62 ns (+0.23%) and Census from 875.87 to 880.36 ns
(+0.51%), both with overlapping process ranges. The bounds checks avoid
some vector work but produce no measurable full-operation benefit in this
build. This does not establish a hardware cause or a language performance
limit. Vendored C, with AVX-512 disabled, measures 705.17 ns on WikiLeaks
ANDNOT in the same campaign.

All 18 real-data rows and ten query guards stay within the 5% slowdown
threshold. All nine downstream medians stay within 2.37% of baseline, and
retained-memory reports match. No regression confirmations were required.
Native Linux safe suites and 32/64-bit interoperability pass, including the
pending-match test and existing randomized membership/output-bound tests.
Native Mac safe suites pass; both benchmark code sections exactly match
the accepted baseline. Independent consumers and extended differential
qualification were not run because the candidate has no demonstrated gain.

Runtime source remains unchanged. Raw samples, native logs, source/binary
identities, profile script and results remain under ignored `misc/perf88/`.
The profile counts adjacent array pairs in bytewise dataset-file order and
excludes bitsets and inputs too short for the vector path; it is not a
percentage of full-operation execution time.

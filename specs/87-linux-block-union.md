# 87: Linux-specific block union

## Goal

Requalify initiative 76's outlined eight-value union merge on Linux x86-64
against `0451474`. Its earlier Linux results passed, but Mac regressions
blocked global adoption. Platform separation permits a Linux-only candidate;
newer union and multi-union changes require fresh measurements.

## Scope

Select the outlined block merge only on Linux x86-64. Preserve the scalar
fallback elsewhere, input order, allocation policy, output representations,
and portable bytes. Work in an ignored isolated tree until qualification.
Do not change unrelated working-tree changes or private infrastructure docs.

## Validation

Use the frozen 3-warmup/21-sample corpus harness and five interleaved fresh
processes under existing quiet gates. First run safe tests and all 18 real-data
cells against current production and vendored C (AVX-512 disabled). Confirm
slowdowns over 5% once. If qualified, run query and downstream guards,
independent OR consumers, exact representation/allocation audit, and native
32/64-bit interoperability and differential tests. Verify fallback executable
code on Mac remains unchanged. Retain raw observations and source identities.

## Checklist

- [x] Implement isolated target gate and block-boundary tests.
- [x] Run Linux real-data, query, and downstream comparisons.
- [x] Resolve disposition before additional conditional qualification.
- [x] Record disposition and adopt only a qualified target-specific change.

## Results and disposition

Withhold this candidate. Census OR improves 24.10% with separated process
ranges; WikiLeaks OR improves 2.63% with overlapping ranges. However, Census
export is +10.07% initially and +9.22% on the prescribed confirmation, both
with overlapping ranges and substantial variation. Confirmation medians are
584.92 versus 638.85 ns; candidate samples range from 568.75 to 1157.725 ns.
This is an unresolved regression, not proof of a stable 9% execution penalty.
Do not dismiss it or claim an identified placement mechanism.

The other initial real-data flag, WikiLeaks ANDNOT +5.34%, clears at -1.93%.
All ten query guards pass; canonical export is -0.45%. Downstream Census
construction and OR improve 33.18% and 27.81%. Its downstream AND flag
(+8.08%) clears at +2.53% on confirmation, with overlapping ranges. Retained
memory reports match. The remaining downstream medians stay within 5%.

Native Linux safe suites and 32/64-bit interoperability pass. Native Mac safe
suites pass and both Mac benchmark code sections exactly match the accepted
baseline. Extended differential and independent-consumer qualification was
not run after the unresolved real-data export flag; no runtime change was
adopted. Source identities, fixed binaries, all raw samples and confirmation
results remain under ignored `misc/perf87/`. Comparison C has AVX-512 disabled.

# 84: Preserve known cardinality during Linux array-to-run conversion

Baseline: `cec3b3f`. Test Linux/x86-64 independently. Array-to-run conversion
already knows the exact array cardinality, but marks its new run container
unknown, causing a subsequent query to sum emitted run lengths again. Copy the
known count into the result on this target. Keep existing behavior on all other
target pairs. This removes an actual scan without changing merge order,
allocation requests, run pairs, container choices, capacities or wire bytes.

This intentionally changes the internal cache state. Adapt explicit lazy-cache
expectations for the selected target, and check mutation after conversion.
Preserve empty-run initialization and allocation-failure ownership guarantees.

Validate isolated sources under ignored `misc/perf84/`: safe tests, 32/64-bit
bitmap interoperability/differential checks, exact corpus output audit, 18
real-data rows, ten query guards, downstream consumers and separate SMP/libc
OR consumers. Use existing load gates, five interleaved processes and confirm
material regressions. Integrate only if Linux independently qualifies. Verify
other targets retain their generated machine code; keep private fleet details
out of tracked files.

- [x] Implement and validate isolated candidate.
- [x] Measure Linux gains and regression checks.
- [x] Record disposition; integrate and push the accepted Linux-only tradeoff.

## Measurements and explicit tradeoff

Linux canonical WikiLeaks OR improves 3.39% with separated ranges. Census OR
improves 2.47% and US Census OR 5.12%, with overlapping ranges. All 18 canonical
real-data rows have no slowdown above 5%.

The balanced-array XOR guard slows 7.01% initially and 7.58% on confirmation,
both with separated ranges. Preserve this result explicitly; the candidate is
not regression-free. Other query guards have no slowdown above 5%.

Downstream Census/WikiLeaks OR construction improves 13.79%/15.53%, and subsequent
OR improves 10.24%/5.84%. Other downstream medians change by at most 2.48%.
Retained memory matches baseline. Evaluate this as an explicit real-workload
versus synthetic-XOR tradeoff, consistent with the user's emphasis on real
datasets, rather than silently treating the guard as noise. Complete exact
output and independent allocator-consumer checks before deciding.

Mac and Windows safe tests pass; Windows interoperability also passes. Their
real-data and query benchmark machine-code sections are byte-for-byte identical
to their shipped baselines. Linux/AArch64 fallback compile coverage passes.

## Final disposition: adopt on Linux x86-64 with the documented XOR penalty

Independent five-process consumer measurements support the real-workload gains:

| Dataset | SMP result allocation | libc result allocation |
| --- | ---: | ---: |
| WikiLeaks | -7.60% | -9.07% |
| Census | -2.99% | -9.12% |
| US Census | -1.21% | +0.54% |

Positive changes mean slower. These are medians from the measured machine,
not universal guarantees. Exact audits of all 597 adjacent unions match
serialized bytes, container types, final capacities and allocation request
counts. Linux safe tests, 32/64-bit bitmap interoperability and differential
validation pass. Mutation/clone tests exercise the newly populated cache before
the first cardinality query. No extra allocations or representation changes
are introduced.

Accept the Linux-only change for its improvements across realistic OR consumers
and downstream operations. This deliberately accepts a synthetic XOR penalty;
it is not a clean no-regression result and the confirmed guard is not discarded.
Unlike initiative 83, the confirmed regression here is confined to the synthetic
guard in the measured suites, while real-data XOR remains within 1.28% with
overlapping ranges. Applications dominated by balanced-array XOR may prefer
the earlier implementation. The guard changes from approximately 378443 to
407147 ns/op; compare it only within that workload, not against smaller OR
operations. No causal code-placement explanation is claimed.

The changelog records this tradeoff. Mac and Windows retain their existing
cache behavior, with identical machine-code sections in both benchmark
executables. Preserve raw results, validation logs, audits, source and binary
identities under ignored `misc/perf84/`, including `linux-results.tgz` and
`windows-results.tgz`. No padding or layout search was performed.

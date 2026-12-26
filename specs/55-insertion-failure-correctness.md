# 55: Insertion failure correctness

## Findings and scope

Performance-search oracle work exposed two existing insertion hazards in release
`0.17.1`: `insertContainerAt` shifts live pointers before allocating the new
container, leaving invalid ownership if allocation fails; array-to-bitset
conversion discards the insertion boolean and reports a duplicate as newly added.
The latter can overcount a cached bitmap cardinality.

Prepare an isolated correction, separate from performance candidates: finish
fallible creation before shifting live pointers, add cleanup for a failed first
insertion, and return the bitset insertion result. No API changes.

## Validation

- A duplicate insertion at array capacity returns false and keeps cardinality.
- All allocation-failure points during middle insertion leave a destructible
  bitmap without leaks, double frees or invalid ownership.
- Existing native safe suites, package check and CRoaring interop pass.
- Confirm failures on baseline separately; do not mix corrected binaries into
  performance comparisons against the earlier candidate.

Artifacts and prepared patches: `misc/perf-search-20261221/correctness/`.
Status: isolated correction validated on macOS/aarch64. Both safe suites pass
492 tests with four expected SIMD skips; package check and both CRoaring interop
suites pass (105 cases in the 32-bit suite). Baseline duplicate regression test
fails as expected. The failure-injection test also checks validation, exact prior
cardinality and prior membership before rethrowing each allocation failure.

Returning the correct boolean alone was insufficient: converting a duplicate at
4096 leaves a noncanonical 4096-value bitset rejected by validation. The final
patch checks membership before converting a full array, preserving its type for
a duplicate and avoiding allocation entirely.

## Integration

Applied the reviewed correction and permanent tests to the working tree after
native combined-snapshot correctness checks passed on macOS/aarch64,
Linux/aarch64, Linux/x86_64 and Windows/x86_64. The release tags remain unchanged.
The larger adoption campaign records additional BSD and VM validation.

The final working tree, without either bulk-insertion or string-comparison
performance candidates, passes native debug tests and the safe unit suites
(492 passed, four expected SIMD skips), package consumption, both CRoaring
interop suites and both 1,000-iteration differential suites. All 25 safe build
steps succeed. Native correctness checks also pass on both tested BSD systems
and the additional Linux VM. No release tag was changed.

Final-tree fast unit suites also pass (492 passed, four skips), together with
all 18 portability cells, both AVX512 option checks and five 32-bit compile
targets. The portability runner uses the corrected Zig 0.17 CPU feature name.

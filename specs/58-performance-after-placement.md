# 58: Performance after the placement diagnosis

## Goal

On 12/25/2026, continue the authorized CRoaring parity work using the controlled
result from spec 57. Reconsider the substantial count-only improvements without
confusing a demonstrated layout effect with an algorithmic regression. Preserve
all previous measurements and unrelated working-tree changes.

## Work

1. [58-01](58-01-rank-alignment.md): test one source-level mitigation,
   `rankMany` function-entry alignment of 64 bytes, in both correctness-only and
   combined counting source. Inspect emitted code before timing. Use original
   controls and fixed comparisons; no arbitrary padding or alignment search.
2. [58-02](58-02-census-attribution.md): diagnose the standalone contiguous-array
   shortcut's Census1881 regression on native Linux. Compare hot paths and
   generated code against the original and combined sources before changing
   anything. The Windows placement result does not explain this separate case.
3. Qualify the resulting combined source with targeted counts, noncontiguous
   fallback protection, real datasets and broad operation checks. Reuse exact
   unchanged-source evidence where valid; measure new linking contexts explicitly.
   Apply a qualified improvement only after correctness, interoperability and
   relevant platform validation. Do not publish a release or alter tags.

## Measurement rules

Check host load before timing and after each campaign; defer during substantial
unrelated activity. Preserve canonical batches, warmups, trial counts and five
fresh interleaved processes. Retain every result and distinguish a measured
kernel cost from an identified layout effect or an unresolved regression.
If a new broad-board flag appears in unchanged code, investigate its mechanism
rather than automatically rejecting an unrelated algorithm or declaring noise.
Use one designated confirmation when needed, without selecting favorable runs.

Private fleet setup, raw logs and binaries remain in ignored `misc/` or isolated
scratch trees. Keep production edits narrow and reviewable. No OS dispatch,
blanket padding, changes to caller ownership or CRoaring wire format.

## Completion

- [x] Source-level alignment result and scope recorded.
- [x] Census attribution result or precise remaining uncertainty recorded.
- [x] Exact candidate validated or remaining blocker documented.
- [x] Qualified changes integrated, or experiments retained separately.

## Current outcome

The portable three-change candidate is integrated on 12/26/2026 after the final
Windows board passes. It is not released. Its native rank-many confirmation supports the alignment
mitigation by median, while retaining earlier scheduling/load outliers. The
noisy cached-cardinality flag (+19.2%, roughly 1.1 ns) does not reproduce in its
prescribed quiet-host confirmation on 12/26/2026: baseline 5.61199 ns versus
candidate 5.61218 ns. Rank context also matches, 14.817 versus 14.810 ms.
All 30 workers validate. Its routine and relevant caller computations are
unchanged, with an 80-byte displacement; the static audit alone was not used
to waive the flag. Earlier noisy records remain separate. The final Windows
board completes all 1,020 validated workers and 68 Rawr allocator tuples with
no median increase above 5%, including reporting libc/arena variants. No
designated confirmation is triggered. The maximum increase is 3.8726% for
skewed write-AND with SMP. Rank-many is 362.175 versus 359.213 us; cached
cardinality is 5.61123 versus 5.62019 ns. Aggregate CPU after the campaign is
1.17%, with selected core/sibling snapshots of 0%/1.56%. All frozen hashes
match. See 58-01 for the full qualification and retained outliers.

The original five-shape Windows timing evidence can be reused: old and final
portable probes have identical runtime code/data section addresses, sizes and
bytes. Only build metadata differs. The separate broad board now also passes.
No further shape timing is needed for that identical executable.

The portable M4 full board completes all 860 validated workers, covering all
42 rows and 68 Rawr allocator variants with five fresh interleaved processes.
No row, including reporting allocator variants, exceeds a 5% median increase;
no separated-range flag triggers a confirmation. The original seven-operation
real-data suite completes all 315 workers with matching fingerprints, logical
digests and input cardinalities. Its largest median increase is WikiLeaks
serialization/deserialization at 4.41%; all 21 rows remain below 5%.
Local CPU snapshots before and after the campaigns show approximately 18%
background use, with no competing build; they are not continuous monitoring.

Retain the genuine costs: the mixed singleton diagnostic adds 1.497 ns
(24.80%), and the exact Census array replay adds 8.36% net cost, including
generated-code effects. Whole-query improvements do not erase those tradeoffs
or establish universal speedups. See 58-02 for the distinction between replay
and full-query compilation.

The shared tree now contains the wordwise bitset/run count, contiguous-array
count shortcut, native rank-many alignment with the Wasm guard, and expanded
32-bit rank-many compile coverage. Its source hashes match the tested frozen
candidate exactly. Performance source and its patch against the correctness-only
tree are also retained in ignored
`misc/perf58-20261225/candidate/`; measured binaries and resume instructions
remain in the corresponding private experiment directories. Existing tags,
earlier correctness fixes and unrelated user changes are unchanged.

Final shared-tree validation on 12/26/2026 passes all 31 build steps: 500 tests
pass with four expected skips, package consumption passes, all 105 CRoaring
interoperability cases and 64-bit interoperability pass, both 1,000-iteration
differential suites pass, and all five expanded 32-bit probes compile. Formatting
and diff whitespace checks pass. These checks use ReleaseSafe and the exact
tested source hashes; no further timing is needed for the path-only integration.

## Exact aligned candidate: ARM validation and real-data guard

The tentative combined candidate changes only `rankMany` entry alignment to
64 bytes on top of the frozen two counting optimizations. Its `bitmap.zig`
SHA256 is `54f6e6551b7da38e28d125b453f110c3d32ae23add4da1ef506f37c31b950ef6`;
`array_kernels.zig` and `container_ops.zig` remain the previously frozen
`b55ae29d…` and `8e4d09de…` sources. Full hashes are retained with the artifacts.

Native ARM Linux safe suites pass 500 tests with four expected architecture
skips. The package consumer, 105 CRoaring interoperability cases, 64-bit
interoperability and both 1,000-iteration differential suites pass.

The original real-cardinality guard from 56-08 passes all 45 fresh processes:
five interleaved correctness-baseline, aligned-candidate and C workers for
each dataset. Construction remains fromSorted/create+add_many, runOptimize
off, and 199 successive pairs per traversal. Scalar checks, both operand
orders, timed checksums, corpus fingerprints, cardinality digests and input
container histograms all match. Medians in microseconds per traversal:

| Dataset | Correctness baseline | Aligned combined | C |
| --- | ---: | ---: | ---: |
| US census | 13.661 | 13.957 | 5.615 |
| Census1881 | 44.661 | 40.581 | 44.611 |
| WikiLeaks | 291.323 | 281.120 | 250.214 |

US census ranges overlap (baseline 12.340–15.733 us, candidate
12.561–15.817 us). Census1881 and WikiLeaks improve with separated ranges,
by 9.14% and 3.50%. No real-data regression is resolved. These query workers
do not exercise rankMany, so this is generalization protection, not evidence
for the alignment mitigation itself.

Builds completed before timing; pre/post one-minute load was 0.346 after
compiler load settled, with no competing compute job in the process snapshot.
The fixed 16-traversal batches and 3-warmup/21-timed protocol were preserved;
the US batch remains submillisecond. Private evidence is under ignored
`misc/perf58-20261225/arm/`. At this stage BSD checks and broad boards were held
pending the Windows alignment decision. No production source or release tag
changed during these checks.

## Portable alignment correction: exact-source validation

The unconditional annotation is unsupported on WebAssembly, so the final
portable declaration selects alignment 1 for Wasm and 64 for native targets.
This is a portability correction, not an additional alignment sweep. The
corrected `bitmap.zig` SHA256 is
`41e5c5f6b7862c87e190b633b0f3b4827069720b02aeea76d49342bc52295c20`.
The expanded `tools/check_32_api.zig` now invokes rankMany directly; its SHA256
is `a8fe004ce600de38d4227a5826cd6b4b39f0865a42f1dac74f8c2ebe5c45c6ee`.

The old ARM query worker was preserved, and the corrected source rebuilt in
an isolated tree. All four executable ELF sections (`.text`, `.init`, `.fini`,
`.plt`) retain identical addresses, sizes and bytes. The `.text` section is
643404 bytes with SHA256
`0142e7da3f0c4171ee34a594e4c2bb77bb7455ee5e39cf79c6150f9de31e4071`.
The complete binary files differ; only executable-section identity is claimed.
The preceding ARM real-data query evidence is therefore retained without
another timing run. This worker does not test rankMany performance.

The corrected source passes ARM Linux debug and fast suites (500 tests passed,
four expected architecture skips in each run). All 18 portability cells pass,
with zero broken, not-targetable or option failures. Expanded check-32 passes
all five targets, including the direct Wasm rankMany compilation. These are
compile results, not runtime validation of each cross target.

Fresh native ARM FreeBSD and NetBSD safe suites each pass 500 tests with four
expected skips. Both also pass package consumption, 105 CRoaring interop cases,
64-bit interop and both 1,000-iteration differential suites. No platform-specific
source fixes were needed. Private exact-source logs and section comparisons
are retained under ignored `misc/perf58-20261225/portable-validation/`.
No additional timing, full boards, production changes or publishing were
performed in this validation phase; it does not establish adoption by itself.

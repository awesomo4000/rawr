# 85: Qualify known cardinality on Mac and Windows and review remaining gaps

Baseline: `19e2c74`. Continue target-specific optimization. First test the
already-validated known-cardinality conversion on macOS/AArch64 and
Windows/x86-64, retaining its existing Linux/x86-64 selection. Other targets
keep their current policy. The scratch construction policies remain unchanged.

Only extend the compile-time cache policy. Existing mutation, clone,
allocation-failure and run-emission tests cover the changed cache state.
Do not revisit the rejected shorter-first merge or search code padding.

Use isolated trees under ignored `misc/perf85/`, with the shipped per-target
baseline. Run native safe tests and 32/64-bit bitmap interoperability, 18
real-data rows, ten query guards and downstream operations. Use existing
load gates and five interleaved processes, confirming material slowdowns.
Evaluate each target independently and explicitly document any accepted
tradeoffs. If promising, complete exact-output audits, differential tests
and separate SMP/libc consumers. Verify the final integrated policy preserves
Linux code generation. Keep private fleet details out of tracked files.

Also review the latest measured Rawr/CRoaring ratios to prioritize subsequent
work. Ratios from different targets are independent observations, not one
aggregate performance score. Distinguish construction, querying and export.

- [x] Validate and measure Mac and Windows cardinality candidates.
- [x] Record disposition; no additional cache-policy targets qualify.
- [x] Record remaining real-data gaps and the next concrete optimization target.

## Cardinality-extension disposition

Native safe tests and 32/64-bit bitmap interoperability pass on both targets.
Windows Census OR slows 7.58% initially and 8.24% on confirmation; Census ANDNOT
slows 8.22% initially and 7.55% on confirmation. Both confirmation ranges are
separated. WikiLeaks canonical OR is approximately flat. Its downstream OR
construction improves 6.51%, but that does not override the confirmed real-data
regressions. Reject the Windows extension.

Mac's first campaign is deferred by the unchanged load gate. A retry enters
through the gate and measures WikiLeaks OR at -3.18% with overlapping ranges,
and downstream WikiLeaks construction at -8.98% with separated ranges. Census
ANDNOT flags +7.32% initially and +8.40% on confirmation, with overlapping
ranges. Census AND's initial flag clears. The initial campaign's post-load
snapshot is 24.40% busy; confirmation ends at 31.12%, above the 25% admission
threshold. Other query guards are within 4.85%; other downstream medians are
within 3.17%. Retained-memory comparisons pass on both targets.

The Mac extension remains unqualified, rather than being declared definitively
slower from noisy overlapping results. Do not ship it or repeatedly rerun until
a favorable median appears. Independent allocator-consumer and exact-output
audits were not expanded for either unqualified arm. Existing Linux policy and
the shipped Mac/Windows cache policies remain unchanged. Preserve the prepared
candidate and all attempts under ignored `misc/perf85/`.

## Remaining gaps and next target

The latest shipped-code real-data reports are initiative-82 Mac/Windows and
initiative-84 Linux (the intervening Mac/Windows code sections are identical).
Approximate median Rawr/C ratios for the principal gaps are:

| Target | Dataset and operation | Rawr/C |
| --- | --- | ---: |
| macOS/AArch64 | WikiLeaks pair OR | 1.22 |
| macOS/AArch64 | Census total union | 1.16 |
| Linux/x86-64 | WikiLeaks pair OR | 1.18 |
| Linux/x86-64 | WikiLeaks pair ANDNOT | 1.10 |

Most other rows are at or ahead of C in these reports; all 18 Windows medians
are ahead in its report. These are specific workloads and measured targets,
using the existing disabled-CRoaring-AVX512 comparison policy. They are not a
claim against every possible C build or application.

The next concrete target is the scalar `setList` accumulation loop used by
multi-bitmap union and array-to-bitset operations. An input-shape diagnostic
finds 5.88 values per touched word on WikiLeaks, 1.84 on Census and 1.40 on
US Census. Count this across input arrays, not as an exact number of executed
stores in every union. The experiment and its alternatives are tracked in
[initiative 86](86-grouped-bitset-input.md).

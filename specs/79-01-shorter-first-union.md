# 79-01: Shorter-first union

At the allocating array-array union call site, select the shorter input first
(swap ties), matching the ordering studied in initiative 78. Leave the merge,
allocation and normalization algorithms unchanged. This tests the selection
cost in full operations, not just prepared kernel inputs.

Validate with `zig build test test64 validate validate64 difftest difftest64
-Doptimize=safe -Dcpu=native`. Measure full OR on three real corpora with libc
and SMP consumer results, then the canonical real-data and query/export/XOR
guards. Start on Mac ARM64 and Linux x86; expand to Windows and ARM Linux when
the initial change qualifies. Record limitations if a platform is unavailable.

- [x] Implement isolated candidate and pass correctness checks.
- [x] Measure full-operation gains and regression guards.
- [x] Record disposition; commit only a qualified runtime change.

## Initial selection result

Selecting container pointers at the allocating call site improves Mac Census
full OR by about 15–16%, but the standalone US Census SMP consumer slows 12.3%
initially and 12.0% on confirmation with separated ranges. Canonical guards
pass. This form is not qualified for adoption. Preserve it under ignored
`misc/perf79/pointer-candidate/` and its original campaign outputs.

Test a second form that puts ordering and the existing scalar merge in one
non-inlined helper, separating it from allocation/normalization. This is a
call-boundary tradeoff, not a padding search or a claim that placement explains
the first result. Recheck the sparse consumer and all full-operation guards.

## Helper results and disposition

The outlined helper preserves sizeable OR gains: canonical Census improves
16.3% on Mac, 8.5% on Linux x86, and 9.9% on Windows. Canonical WikiLeaks
improves 9.0% on Mac and 7.6% on Windows; Linux is approximately flat (+1.0%).
Small consumers show Census SMP gains of 16.3%/14.3% on Mac/Linux and WikiLeaks
gains of 4.1%/5.3%. The sparse consumer penalty disappears.

However, Linux canonical iteration slows 17.8% initially and 24.4% on
confirmation. Confirmation medians are 4.799 ms baseline versus 5.972 ms
candidate, with separated ranges (4.705–4.953 versus 5.757–6.737 ms).
Mac canonical export is also 5.6% slower on confirmation with overlapping
ranges, and Windows US Census intersection is 9.8% slower with overlap.
These are measured penalties, not established causal attribution to placement.

Reject both union forms for this pass. Production union code and changelog
remain unchanged. Do not search padding or repeatedly adjust layout to rescue
this candidate. Proceed to the separately scoped vector-difference experiment.

Mac and Linux native safe tests and 32/64-bit interop/differential suites pass
for the initial form. The helper passes Mac full native validation and Linux
safe tests; Windows safe 32/64-bit tests and interop pass. The helper's 597
adjacent unions exactly match baseline serialized bytes, representations,
capacities, and allocation request totals. ARM Linux qualification was already
running at rejection: its safe tests and interop pass, but timing is deferred
by the load gate and is not restarted for the rejected candidate. Samples,
executable identities and logs are retained under ignored `misc/perf79/`.

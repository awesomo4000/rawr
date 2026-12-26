# 59: Performance follow-through on the accepted counting baseline

## Goal

On 12/26/2026, pursue substantial remaining improvements against committed
baseline `c0cd150`. Revisit held candidates using fresh measurements on the
accepted counting and rank-alignment implementation. Preserve historical
failures and unrelated working-tree experiments.

## Independent investigations

1. Rebase the retained compact bulk-insertion candidate in an isolated tree.
   Validate its behavior and screen sequential/random insertion plus previous
   query regressions against the new baseline.
2. Rebase the retained x86 string-comparison array-intersection candidate in
   another isolated tree. Validate correctness and screen write intersection,
   rank, cached cardinality, and skewed count on a quiet native x86 host.
3. Audit current real-dataset results and accepted small-array costs. Identify
   the largest actionable remaining query gap before adding another candidate.

## Measurement and integration rules

Use exact committed baseline sources, fixed fixtures and canonical batches,
three warmups and 21 timed samples, with five fresh interleaved processes.
Record hashes, host load, medians and ranges, validation, and all failures.
One owner per physical timing host; no concurrent builds during timing.
Private fleet details and raw artifacts stay in ignored `misc/`.

Diagnose a repeatable query regression rather than dismissing it as placement.
No padding searches, OS-specific dispatch, or altered benchmark fixtures.
Promising changes need relevant real-data and cross-platform correctness
checks and a full operation board before integration. Combined candidates
require their own qualification. Do not publish or retag releases.

## Completion

- [x] Bulk candidate measured or a precise blocker recorded.
- [x] Array write candidate measured or a precise blocker recorded.
- [x] Real-data priorities and small-array findings recorded.
- [x] Qualified changes integrated, or failed candidates retained separately.

## Validation

Run native safe unit tests, package checks, CRoaring interoperability and
differential tests for changed algorithms; preserve wire compatibility.
Run compile portability checks for any new target-sensitive code. Reuse the
existing benchmark harnesses without changing their timing definitions.

## Follow-up from the real-data audit

[59-03](59-03-realdata-priorities.md) identifies WikiLeaks pair OR as the
largest resolved materialization gap. The bounded representation-preserving
fused-count experiment [59-04](59-04-fused-union-run-count.md) is rejected:
all 597 serialized outputs match, but WikiLeaks OR regresses 14.52% with
separated ranges. The idealized scan-removal diagnostic saved only 4.74%
before fused-count bookkeeping. No variant search or production adoption
follows this failed screen.

The string-write candidate improves its target roughly 36%. A controlled
two-function relocation reproduces and rescues the scalar-rank displacement
penalty in both source contexts. One portable 64-byte alignment policy passes
the focused factorial screen but still costs approximately 4.1% in scalar
rank versus the original baseline; it does not fully restore performance.
That candidate remains isolated, without broad-board qualification or adoption.
No new padding, alignment values, or combination with bulk insertion is made.

Compact bulk insertion is the selected adoption candidate. It passes the M4
full board and real-data guards, independent ARM and x86 Linux screens, and
the Windows focused screen. Native checks cover macOS, Linux, Windows and
both BSD systems; the 18-cell portability matrix and five 32-bit probes pass.
The Windows screen ends with increased background activity and a 3.54% rank
increase. One bounded quiet-host rank confirmation retains a separated 3.39%
cost; this is a real measured tradeoff, not dismissed as noise. It remains
below the predeclared 5% gate. Full measurements and limitations belong in 59-01.

## Integration

On 12/26/2026, integrate only compact bulk insertion and its permanent tests.
The production bitmap source retains the exact measured SHA256
`1c1a0f9b27020a4e7925896698d9bec1f6ad1625135f6609951b5b56bf9f643b`.
Tests retain the validated assertions; remove the staging comment and the
initiative-number suffix from the test helper during integration. Preserve
unrelated experiments. String-write/scalar-rank alignment remains isolated;
fused union counting is rejected. No commit, tag or publishing is part of this
performance pass.

Final integrated ReleaseSafe validation passes all 31 build steps: 504 tests
pass with four expected skips, package checks, all 105 CRoaring cases and
64-bit interoperability, both 1,000-iteration differential suites, and all
five 32-bit compilation probes. Production source hash matches the measured
candidate. Formatting and diff checks pass; private validation output remains
in ignored `misc/perf59-20261226/integrated-safe.log`.

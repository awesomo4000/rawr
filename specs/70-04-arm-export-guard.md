# 70-04: ARM export correctness and timing guard

## Scope

Use the same frozen runtime-warmup harness and accepted baseline as the x86
campaigns. Check both isolated array-widening variants on native macOS/aarch64.
Retain the load gate and explicitly distinguish measured and deferred coverage.

## Validation completed

The first vector candidate passes 17/17 build steps: 272 unit tests passed,
two skipped, 105 interoperability fixtures passed, the 1,000-case differential
test passed, and five 32-bit targets compiled. The tiny-array revision passes
native safe tests again (272 passed, two skipped). Both variants pass eighteen
full-output checks against the original corpus values, covering baseline,
candidate and C on three datasets at both warmup settings.

The baseline array path emits scalar loads and stores. The vector candidate
emits NEON widening, vector OR and paired vector stores. This confirms the
intended portable code generation without implying a measured speedup.

The final tiny-array revision subsequently passes the remaining 25/25 native
validation steps: 256 additional 64-bit unit tests pass with two skips,
both interoperability suites pass, both differential suites pass, and all five
32-bit targets compile. Together with its earlier native test step this gives
528 passing unit tests and four skips on the exact final runtime source.
No timing overlapped these builds or tests.

## Timing deferred

Timing requires two consecutive load observations at or below 25% aggregate
CPU busy. Initial baseline checks and bounded six-observation candidate windows
did not meet that criterion. The final separate tiny-revision retry observed
34.50%, 38.51%, 28.18%, 25.15%, 26.66% and 25.40% busy. No timed ARM samples
were collected; there is no claimed ARM speedup or absence of regression.
Load records, source hashes and functional results remain in ignored artifacts.

## Remaining

- [x] Native candidate correctness and output validation.
- [x] Confirm portable vector code generation.
- [x] Measure baseline/candidate/C in a qualifying window.
- [ ] Complete allocating, bitset/run and broader operation performance guards.

## Follow-up outcome

A later qualifying window completes 120 corpus workers, including original
controls. The committed array change improves Census export about 75% and
WikiLeaks 77–78%, with separated ranges. Tiny US Census exports overlap.
The direct shape campaign completes 140 workers plus ten confirmations; all
ranges overlap, with sparse-bitset timing remaining inconclusive. Ambient
aggregate load remains around 22%, so these results are not labeled idle-host
measurements.

Independent ARM Linux confirms the corpus gains and clears the dedicated
shapes; see [70-08](70-08-arm-linux-export.md). Broader Mac measurements of the
later short-run fix compare that trial against the committed version, not the
pre-array baseline. They do not close the unchecked blanket baseline guard
above. The fix is ultimately rejected by a confirmed Linux rank regression;
see [70-09](70-09-run-export-follow-up.md). All work is stopped with raw evidence
preserved and production source unchanged.

# 60-04: Qualify the combined query improvements

## Frozen scope

Compose only the independently screened vector run emission, compact per-key
union source collection, and retained x86 string-write intersection with its
portable scalar-rank/helper alignment. Baseline remains the accepted spec 59
bulk-insertion source. Do not include earlier rejected normalization changes,
fused run counting, padding, thresholds or new platform dispatch.

The initial combined source hashes are recorded in ignored
`misc/perf60-20261226/combined-hashes.json`; its patch against the accepted
baseline is `combined.patch`. Relevant production hashes:

- bitmap: `28f5f7b02b26772ae720a0afe157bcf4006ba27795367ca4a940c71b21cc53b9`
- container operations: `a63c6d6445602202754bc24853b87b168844f978b92ee272e55b94ebe73796a1`
- array SIMD: `cbe642736c369ff757833b560ea897208350d8e2dce4789216ef44aaa63a5cb9`

The isolated real-data harness uses the agreed three/21 protocol in all arms;
it is excluded from the proposed production patch.

## Gates

1. Finish all independent lane screens and retain their costs and failures.
2. Fresh combined native safe/package/interop/differential and API compilation
   checks; meaningful new oracles travel with the corresponding source.
3. Focused target and protected-query screens against the unchanged accepted
   baseline, with five interleaved baseline/candidate/C processes. Use a single
   designated confirmation for new >5% flags; diagnose persistent losses.
4. Full operation boards on native macOS and Windows, original real-data
   operations under the strengthened protocol, and independent native Linux
   protection. Compile portability and available BSD checks before integration.
5. Integrate only an exact qualified source, then verify the shared tree. No
   automatic commit or release. Combined timings cannot be inferred by adding
   independent gains; no historical failure is erased by a combined win.

## Completion

- [ ] Combined correctness and target screens pass.
- [ ] Full boards, real-data guards and independent platform checks recorded.
- [ ] Persistent costs and measurement limits recorded.
- [ ] Qualified source integrated, or precise blocker recorded.

## M4 interaction investigation

Combined correctness passes 514 tests with eight expected architecture skips,
package/interoperability/differential checks and five 32-bit API probes. The
165-worker focused screen flags rankMany +6.16% with overlapping bimodal
ranges; one 15-worker confirmation retains +8.85% with overlapping ranges.
The 315-worker real-data guard retains the target gains (WikiLeaks OR -30.58%,
US total union -24.91%, Census total union -6.13%) but flags WikiLeaks XOR
+12.79% with separated ranges. Its 15-worker confirmation retains +9.66%
with narrowly overlapping ranges. These flags are unresolved, not cleared
by the overlap or by independent-candidate successes.

Pause local full-board qualification. Audit normalized rankMany and XOR hot
paths, callee references, globals and actual placement in both executables.
Then use one predeclared diagnostic with the five already-built source arms
(baseline, vector-only, source-list-only, string/alignment-only, combined),
plus C. Compare rankMany and WikiLeaks XOR with five interleaved fresh
processes, preserving the two harnesses' established protocols. This tests
whether the interaction persists in a contemporaneous comparison; it does
not replace the failed combined gates or select a favorable layout. No source,
alignment or padding variants are introduced by this diagnostic.

The fixed five-arm diagnostic completes all 60 workers. Combined rankMany is
167.625 versus baseline 172.125 us, and WikiLeaks XOR 914.573 versus 904.523
ns/pair. All five source arms show overlapping rank ranges; the previous
combined median penalty does not persist under this ordering. Static audit
finds identical normalized computations/calls in rankMany and inspected XOR
paths, with moved entry/global addresses. This is evidence of context
sensitivity, not causal proof of a particular placement mechanism, and does
not justify discarding the original flags.

To resolve the unstable estimate, predeclare one final stability diagnostic:
30 blocks of fresh baseline/candidate/C processes for each of the two rows,
using all six arm orders equally and alternating row order. Keep source and
each worker's internal protocol unchanged. Retain all 180 results. Report
process medians/ranges plus paired log-ratio means and a fixed-seed 10,000-draw
bootstrap interval over blocks. Advance broad qualification only if both the
raw median increase and the upper 95% paired interval are below 5%; otherwise
retain the unresolved cost and stop repeated timing on these binaries. This
is a fixed noise/stability diagnostic prompted by reversed rankings, not a
sequence of retries until a favorable run appears.

The fixed 180-worker stability diagnostic fails its predeclared advancement
rule. RankMany raw medians are 171.313 versus 181.063 us (+5.69%); paired
geometric mean is +0.92%, with bootstrap interval -1.58% to +3.41%, showing
the effect of its bimodal samples on the median. WikiLeaks XOR medians are
904.523 versus 954.774 ns/pair (+5.56%); paired mean is +5.14%, with interval
+3.62% to +6.63%. All measurements remain recorded. No further timing retry
is used to clear this source. Together with the separated Linux US Census
AND regression, this blocks the three-way candidate from adoption.

Proceed to [60-05](60-05-portable-pair-qualification.md) for one component
ablation: only the two portable union improvements, without the x86 string
kernel or its additional scalar-rank/helper alignment. This does not establish
that the excluded component alone caused each regression. The original
combined source and all failed measurements remain preserved.

## Native Windows combined preflight

The exact combined source passes all 39 requested native build steps, including
518 tests with four expected architecture skips, package checks, both C
interoperability checks, both differential suites and all five 32-bit API
compilation targets. The accepted bulk baseline workers remain unchanged;
their source and executable hashes are verified before every timing phase.
Both real-data workers use the identical strengthened 3/21 harness.

The actual write-intersection function is 2922 bytes and includes both required
string-comparison instructions. Scalar rank, its helper and rankMany entries
are all 64-byte aligned; their emitted sizes remain 819, 464 and 2300 bytes.
These checks establish intended code generation, not performance equivalence.
Private artifacts are under `misc/perf60-20261226/combined-windows/`.

## Native Windows focused result

All 210 workers validate: ten operation rows and 14 allocator tuples, with
five fresh interleaved baseline/candidate/C processes under the canonical 3/21
protocol. No SMP/none median exceeds 5%; no designated confirmation triggers.

| Operation | Baseline median | Candidate median | C median | Change |
| --- | ---: | ---: | ---: | ---: |
| orMany, SMP | 11.886 μs | 10.998 μs | 16.940 μs | −7.47% |
| orMany, libc | 12.910 μs | 12.094 μs | 16.946 μs | −6.32% |
| orMany heap, SMP | 11.846 μs | 11.075 μs | 49.592 μs | −6.51% |
| orMany heap, libc | 13.020 μs | 12.102 μs | 49.484 μs | −7.05% |
| Balanced write AND, SMP | 218.738 μs | 152.881 μs | 92.350 μs | −30.11% |
| Balanced write AND, libc | 452.075 μs | 365.231 μs | 94.031 μs | −19.21% |
| Skewed write AND, SMP | 20.229 μs | 19.866 μs | 38.953 μs | −1.79% |
| Skewed write AND, libc | 31.161 μs | 32.947 μs | 39.157 μs | +5.73% |
| Balanced AND count | 2.672 μs | 2.734 μs | 69.659 μs | +2.34% |
| Skewed AND count | 1.023 μs | 1.021 μs | 10.501 μs | −0.23% |
| Cached count | 5.608 ns | 5.607 ns | 69.841 μs | −0.03% |
| Rank | 15.516 ms | 15.796 ms | 15.677 ms | +1.80% |
| RankMany | 357.250 μs | 357.225 μs | 390.550 μs | −0.007% |
| Large-range count | 65.753 ms | 52.137 ms | 82.290 ms | −20.71% |

Balanced SMP write ranges separate: [217.100, 223.756] μs versus
[139.875, 155.238] μs; candidate elapsed time remains 1.655 times C. Heap
orMany SMP also separates: [11.816, 12.123] μs versus [11.037, 11.677] μs.
Ordinary orMany SMP has overlapping full ranges because the candidate retains
an outlier at 14.566 μs. Preserve the observed median gain without claiming
that every process improved.

The largest protected median increase is balanced count +2.34% with overlap.
Rank +1.80% also overlaps. The libc skewed-write reporting flag is +5.73%,
with ranges [31.126, 40.480] μs versus [31.866, 42.241] μs. It is recorded
separately from the SMP/none gate, not discarded. Both allocator arms and C
retain additional outliers in the raw results; do not infer tail guarantees.

Aggregate load snapshots are 0.72% and 0.78% before, with selected core/sibling
idle, and 1.24% after, with the selected core at 0.78% and sibling idle. These
are endpoint observations, not continuous-load evidence. Hold the full Windows
board pending the independent interaction diagnosis; proceed with the unchanged
combined real-data guard to check the flagged XOR workload independently.

## Native Windows strengthened real-data guard

All 315 initial workers and 30 designated confirmation workers validate, using
the original 600 corpus files, five fresh interleaved processes per cell and
the identical 3/21 harness for baseline, combined candidate and C. Actual
dataset/operation/implementation tuples, corpus fingerprints, logical digests
and input-cardinality signatures agree. No build overlaps these measurements.

Initial median changes against the accepted bulk baseline:

| Operation | US Census | Census1881 | WikiLeaks |
| --- | ---: | ---: | ---: |
| Pair AND | +4.27% | −4.80% | −22.63% |
| Pair OR | −0.11% | −6.11% | −31.13% |
| Pair ANDNOT | −1.73% | −10.70% | −6.30% |
| Pair XOR | +1.30% | +6.85% | −5.91% |
| Total union | −28.27% | −4.13% | −8.97% |
| Export to array | −13.43% | −1.37% | +16.78% |
| Serialize/deserialize | +0.37% | +0.40% | +1.18% |

WikiLeaks OR ranges separate: baseline 4.441 μs/pair [4.388, 4.520] versus
candidate 3.058 [2.957, 3.780]; C median is 3.280 [3.178, 3.666]. Candidate
median elapsed time is 0.932 times C's, but their full ranges overlap.
WikiLeaks AND also separates: 0.520 μs/pair [0.514, 0.528] versus 0.402
[0.390, 0.466]; C median is 0.836. US total-union medians are 799.4 μs to
573.4 μs, with overlapping full ranges because both retain outliers; C is
2324.7 μs. Census total union separates, 724.3 μs [724.1, 746.2] versus
694.4 μs [690.2, 707.0], with C at 1109.6 μs.

The M4 WikiLeaks XOR regression does not reproduce in this Windows guard:
baseline 1.699 μs/pair [1.681, 1.769] versus candidate 1.599 [1.583, 1.721],
with overlapping ranges. This does not clear the separate M4 failure.

Two Windows initial flags receive their single prescribed confirmation:

- Census XOR: initial +6.85%, overlapping. Confirmation is baseline 2.030
  μs/pair [1.974, 2.063] versus candidate 2.127 [2.022, 2.691], or +4.80%
  with overlap; C is 7.706 [7.476, 7.885]. The residual increase and candidate
  outlier remain reported, even though the confirmation is below 5%.
- WikiLeaks export: initial +16.78%, overlapping. Confirmation is 374.0
  ns/bitmap [370.5, 392.0] versus 373.0 [368.0, 626.0], or −0.27% with
  overlap; C is 222.5 [147.5, 295.0]. The initial flag does not reproduce,
  and the large candidate/C outliers are preserved.

Pre-run aggregate load snapshots are 1.37% and 0.98%, with the selected core
idle and sibling at or below 0.78%. The post-run snapshot rises to 10.00%
aggregate, with selected core/sibling at 17.19%/19.53%. C controls on Census
XOR/ANDNOT and WikiLeaks export also show large variation. Thus there is no
persistent greater-than-5% median flag in this prescribed Windows guard, but
the elevated final load and noisy controls materially limit claims about
continuous isolation or small changes. No samples are replaced or dropped.

Exact per-process values, full ranges and raw validation output are preserved
under ignored `misc/perf60-20261226/combined-windows/realdata/`. Full-board
qualification remains paused for the parent interaction investigation.

## Single portable-component ablation

The original three-way composition is blocked by the independent confirmed
regressions; retain all its evidence and do not run another board or timing
retry on that source. Evaluate one separately frozen ablation containing only
portable vector run emission and compact total-union source collection. Restore
the baseline array SIMD kernel and scalar-rank/helper declarations; retain the
already accepted rankMany alignment. No alternate alignment values, padding or
further component combinations are part of this experiment.

Windows qualification starts with fresh native correctness, package,
interoperability, differential and 32-bit API checks on the exact new manifest.
Use the unchanged accepted bulk baseline with fresh interleaved processes for
the same focused targets/protected rows and original three-dataset 3/21 guard.
Only if those gates clear may this ablation proceed to a full Windows board.
Keep all artifacts separate from the rejected composition and preserve smaller
resolved costs, outliers, load observations and designated confirmations.

The separate qualification and its results are owned by
`60-05-portable-pair-qualification.md`; this does not reopen the original
three-way candidate's failed gates.

## Independent native Linux result: original three-way combination blocked

The exact original combined hashes above pass native safe unit tests, package
checks, both interoperability suites and both 1,000-case differential suites.
An untimed independent dump compares all 597 adjacent pair-OR results and three
total-union results against the accepted bulk baseline: all 600 serialized
outputs are byte-identical, using the same fromSorted/no-optimize fixtures.

The strengthened real-data campaign completes 315 workers across all 21 rows.
One new flag receives its sole designated five-process baseline/candidate/C
confirmation (15 additional workers):

| US Census pair AND | Baseline ns/pair [range] | Combined ns/pair [range] | Change | C median |
| --- | ---: | ---: | ---: | ---: |
| Initial | 85.060 [84.392, 101.754] | 99.492 [98.628, 101.955] | +16.97% | 61.085 |
| Confirmation | 84.819 [84.553, 88.774] | 99.462 [99.090, 101.296] | +17.26% | 61.111 |

The confirmation is separated and costs 14.64 ns per pair. It blocks this
combination under the declared gate despite the target gains. No further
retry of this source is proposed. All other 20 real-data median changes are
below +5%. WikiLeaks OR improves 25.88% (6.871 to 5.093 us/pair); total union
improves 18.80%, 8.01% and 12.90% on US Census, Census1881 and WikiLeaks.

The ten-row focused campaign completes 150 workers without a >5% median
increase. Balanced write AND improves 27.69%; skewed write AND increases
3.08%, with overlap. Balanced/skewed count change −0.078%/−0.316%, rank
+0.486%, rankMany +0.081%, cached cardinality +0.781%, large-range cardinality
+0.050%, orMany −3.864%, and orManyHeap −5.256%. This focused pass does not
waive the real-data failure. Total timing workers: 480, including confirmation.

The controller verifies 3 warmups/21 timed samples from both real-data worker
headers, preserves canonical batches, uses fixed logical-CPU affinity, and
waits for a quiet post-build load average. No build overlaps timing. Exact
sources/binaries, raw samples, load snapshots, manifests, validation and the
600-output hashes remain under ignored `misc/perf60-20261226/combined-linux/`.
These results are separate from the independently passing vector-only lane.

Attribution correction: an early read-only US Census shape audit used numeric
CSV suffix order and incorrectly reported 26 matched containers. The actual
bytewise corpus order has 21 matches, all empty, under fingerprint
`0x3dda62df585f1b25`. The timed workers always used the correct loader; all
timing results above remain unchanged. See 60-08 for corrected work counts.

## Native Linux/aarch64 result: retained original composition

The original `28f5f7b0…`/`a63c6d64…`/`cbe64273…` composition also completes
an ARM campaign that was already in flight when the other-platform blockers
were established. Exact remote source hashes match the frozen manifest.
Native validation passes all 31 requested steps: 514 tests with eight expected
skips, package checks, both interoperability and 1,000-case differential
suites, and all five 32-bit API targets. An intermediate status message
incorrectly reused the total-union-only test count; the retained combined
log and these totals are authoritative.

All 315 strengthened real-data workers validate, with no median increase
above 5% across the 21 rows. The 60-worker protected screen reports rank
−1.65%, rankMany +0.062%, skewed write AND −0.070%, and skewed AND cardinality
+7.86%. The count-row ranges overlap widely: baseline 3.045 μs
[2.937, 3.585] versus candidate 3.284 μs [2.695, 3.416]. This flag remains
unresolved; no additional confirmation was launched after the instruction to
stop qualifying the already blocked original composition. These results do
not clear its other-platform blockers or qualify it for adoption.

All 375 worker outputs, source/binary hashes, validation logs and load snapshots
remain in ignored `misc/perf60-20261226/combined-arm/`. No builds overlap
timing, and the subsequent portable pair uses a separate snapshot and results.

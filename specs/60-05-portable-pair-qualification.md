# 60-05: Qualify the two portable union improvements

## Reason and fixed scope

The three-way candidate fails the spec 60-04 combined guard: native Linux
US Census pair-AND retains a separated 17.26% regression, and the fixed M4
stability experiment retains median increases of 5.69% for rankMany and
5.56% for WikiLeaks XOR. Do not retry those binaries or discard these costs.

Test one component ablation: combine only vector run emission and compact
per-key source collection. Exclude the held x86 string-write kernel and its
additional scalar-rank/helper alignment. Preserve the already accepted
rankMany alignment. This is a qualification of independently screened portable
algorithms, not a padding/layout search or evidence that the excluded kernel
alone caused every combined loss.

Frozen components match their individually tested sources:

- bitmap: `b165910140633310ca76f10d00aee4132c75e8438d8f25e39d1518c56579dd9c`
- container operations: `9e61555486e8674fc5e9cb7c833ab5f1a8e80dd6470537f61c59095aaffeead3`
- bitmap tests: `c81005e0c1a4cf25b390788da1e2a487947cc263730a1e2a910e3685c6a8d480`
- array SIMD remains accepted baseline `9a3777eda22246149f797b55f5f5e2d7ac30c70e43ea169c283096c585dea8a3`.

## Gates

Use the unchanged accepted bulk baseline, fixed source hashes, strengthened
three/21 real-data harness, and five fresh interleaved baseline/candidate/C
processes. Fresh safe/package/interop/differential and 32-bit checks precede
timing. Prioritize US Census AND, WikiLeaks XOR and rankMany in addition to
target OR/total-union gains. Retain all initial flags and one designated
confirmation; no favorable-minimum selection or new source variant.

If focused and real-data guards pass, require full macOS/Windows operation
boards, independent Linux protection and compile/BSD validation before
integration. Report smaller resolved costs. If this composition fails, retain
the blocker rather than automatically relaxing the gate or trying arbitrary
combinations. No automatic commit or release.

## Completion

- [ ] Exact portable pair passes correctness and focused/real-data gates.
- [ ] Broad boards and platform checks recorded.
- [ ] Tradeoffs and all earlier failures retained.
- [ ] Qualified pair integrated, or precise blocker recorded.

## Native Linux/aarch64 portable-pair guard

The exact frozen pair passes all 31 native validation steps: 514 safe tests
with four expected skips, package checks, 105 CRoaring interoperability cases,
64-bit interoperability, both 1,000-case differential suites and all five
32-bit API targets. Remote hashes are checked against the frozen source
manifest after building the workers.

All 375 workers validate: 315 strengthened real-data workers across all 21
rows, followed by 60 canonical rank/rankMany/skewed-write/skewed-count workers.
Each row uses five fresh interleaved baseline/candidate/C processes. Results:

| Target | Baseline median [range], μs | Pair median [range], μs | C median, μs | Change |
| --- | ---: | ---: | ---: | ---: |
| WikiLeaks pair OR | 7.273 [7.260, 7.275] | 6.121 [6.114, 6.180] | 3.254 | −15.84% |
| US total union | 2031.676 [2018.621, 2060.325] | 1704.765 [1703.080, 1723.024] | 1876.545 | −16.09% |
| Census total union | 1636.449 [1633.949, 1638.615] | 1540.558 [1537.096, 1544.225] | 1546.132 | −5.86% |
| WikiLeaks total union | 599.342 [596.916, 600.453] | 554.045 [553.248, 554.952] | 546.618 | −7.56% |

All target baseline/candidate ranges separate. No protected median increase
exceeds 1.92% and no increase has separated ranges; no confirmation is
triggered. WikiLeaks XOR changes −0.082%, rankMany −0.175%, skewed write
−0.060%, and skewed count +1.83%, with overlapping ranges. Rank changes
−0.44% with separated ranges, an incidental placement effect rather than a
new query algorithm.

One-minute load is 0.327 before and 0.656 after timing, including completed
benchmark work. These snapshots do not establish continuous CPU isolation.
No builds overlap timing. Raw evidence is retained under ignored
`misc/perf60-20261226/portable-arm/`. This ARM guard passes, but does not
override the separate M4 XOR blocker; the portability matrix and native BSD
qualification remain on hold pending that decision.

## Native Windows preflight

The exact portable-pair manifest passes all 39 requested native build steps:
514 tests with four expected architecture skips, package checks, both C
interoperability executables, both differential suites, all five 32-bit API
targets, and both benchmark workers. The accepted bulk baseline workers are
unchanged and verified by executable hash before each measurement phase.

Actual code generation restores the 3034-byte baseline write-intersection
function, with neither string-comparison instruction present. Scalar rank and
its helper retain the original declarations; only the previously accepted
rankMany function has explicit 64-byte alignment. Frozen sources, executables,
validation logs and disassembly are in ignored
`misc/perf60-20261226/portable-windows/`.

## Native Windows focused screen

All 210 workers validate under the fixed canonical 3/21 protocol, with five
fresh interleaved baseline/candidate/C processes across ten rows and fourteen
allocator tuples. No median increase exceeds 5%, including reporting-only
allocator variants, so no designated confirmation is triggered.

| Operation | Baseline median | Candidate median | C median | Change |
| --- | ---: | ---: | ---: | ---: |
| orMany, SMP | 11.916 μs | 11.086 μs | 16.873 μs | −6.97% |
| orMany, libc | 12.838 μs | 12.227 μs | 16.888 μs | −4.76% |
| orMany heap, SMP | 11.857 μs | 11.157 μs | 49.638 μs | −5.90% |
| orMany heap, libc | 13.112 μs | 12.116 μs | 49.519 μs | −7.60% |
| Balanced write AND, SMP | 217.969 μs | 218.150 μs | 92.300 μs | +0.08% |
| Balanced write AND, libc | 430.819 μs | 426.113 μs | 92.431 μs | −1.09% |
| Skewed write AND, SMP | 18.859 μs | 18.970 μs | 38.869 μs | +0.58% |
| Skewed write AND, libc | 31.159 μs | 31.249 μs | 38.876 μs | +0.29% |
| Balanced AND count | 2.725 μs | 2.772 μs | 69.081 μs | +1.72% |
| Skewed AND count | 1.016 μs | 1.008 μs | 10.169 μs | −0.85% |
| Cached count | 5.607 ns | 5.610 ns | 69.844 μs | +0.06% |
| Rank | 15.595 ms | 15.578 ms | 15.847 ms | −0.11% |
| RankMany | 357.363 μs | 357.238 μs | 390.713 μs | −0.035% |
| Large-range count | 65.781 ms | 51.662 ms | 82.409 ms | −21.46% |

All four multi-union target ranges separate. SMP orMany is
[11.795, 13.186] μs versus [10.945, 11.138] μs; heap orMany is
[11.723, 12.148] μs versus [11.002, 11.280] μs. All smaller protected
increases have overlapping ranges; the largest is balanced count +1.72%.
The large-range reduction is an observed executable-context result, not proof
that either new union algorithm executes in that query.

After an initial post-build load snapshot of 2.14%, timing waited for two
quiet snapshots of 0.59% and 1.56% aggregate, with selected core/sibling at or
below 0.79%. The post-run snapshot is 0.78% aggregate, selected core 1.57% and
sibling idle. These endpoint samples are not continuous-load monitoring.
The full Windows board is held because the separate M4 XOR confirmation still
fails; the unchanged Windows real-data guard continues as independent evidence.

## Native Linux US AND gate: blocked

The exact portable pair passes 514 safe tests with four expected skips,
package checks, both interoperability suites and both 1,000-case differential
suites. It then fails the prioritized US Census pair-AND gate against the
unchanged accepted bulk baseline, using fixed affinity, five fresh interleaved
baseline/pair/C processes and the strengthened 3/21 real-data worker:

| US Census pair AND | Baseline ns/pair [range] | Portable pair ns/pair [range] | Change |
| --- | ---: | ---: | ---: |
| Initial | 84.864 [84.663, 87.387] | 102.367 [100.678, 110.995] | +20.62% |
| Designated confirmation | 85.065 [84.628, 86.834] | 100.673 [99.538, 109.809] | +18.35% |

The confirmation remains separated, costs 15.61 ns per bitmap pair, and has
C median 61.628 ns/pair. All 30 workers validate. No further timing of this
source follows: the all-21 campaign, focused campaign and portable-pair
600-output dump are deliberately not reached after the hard gate. The prior
three-way candidate's exact-byte evidence is retained separately.

Correction retained from independent review: the earlier read-only audit's
26 matches used numeric CSV suffix ordering, while the canonical loader sorts
paths bytewise. That attribution was wrong; the timed workers were unchanged
and used the correct loader. The corrected fingerprint is
`0x3dda62df585f1b25`. There are 21 matched array pairs in the 199 adjacent
bitmap pairs, with shapes 1×{1,2,3,5,6,7}, 2×4 and 7×7; all intersections are
empty. Every match still executes only the scalar tail: no string block,
gallop or bitset intersection executes. The original three-way callee's
executed prologue, array setup and
scalar-tail register allocation/instructions are unchanged; its changed
string block is skipped. The portable pair restores the original SIMD source
yet retains the failure, excluding that held lane as a necessary cause.

Portable executable inspection shows unchanged function sizes for bitwiseAnd,
containerIntersection, initCapacity, the SMP allocator functions and the
real-data cycle. initCapacity keeps its exact address; the others are displaced.
The original three-way scalar-tail loop changes its phase from 16 to 0 modulo
64. These facts support investigating executable context, but do not establish
that a specific entry boundary, allocator placement or cache mechanism causes
the regression. No alignment change or further variant is tested in this lane.
Private evidence remains in `misc/perf60-20261226/portable-linux/` and the
original `combined-linux/` audit artifacts.

## Native Windows real-data blocker

All 315 original-dataset workers and 15 designated confirmation workers
validate under the strengthened 3/21 protocol, with five fresh interleaved
baseline/candidate/C processes. Corpus fingerprints, logical digests and input
cardinalities match. The portable pair independently fails the Windows guard:

- Census1881 pair OR initially increases 8.93%, with overlapping ranges:
  baseline 2.708 μs/pair [2.682, 3.309] versus candidate 2.949 [2.906, 3.034].
- Its unchanged-binary confirmation retains **+12.40% with separated ranges**:
  baseline 2.610 μs/pair [2.588, 2.683] versus candidate 2.934 [2.880, 2.955].
  C is 6.640 μs/pair [6.507, 7.095]. Do not dismiss this persistent cost as
  noise or clear it using improvements on other datasets.

Initial median changes for all original datasets:

| Operation | US Census | Census1881 | WikiLeaks |
| --- | ---: | ---: | ---: |
| Pair AND | −4.31% | −3.88% | +0.58% |
| Pair OR | +0.71% | +8.93% | −24.06% |
| Pair ANDNOT | +0.82% | −7.85% | −2.85% |
| Pair XOR | +0.50% | −0.62% | +0.06% |
| Total union | −22.96% | −5.03% | −6.25% |
| Export to array | −8.96% | −0.08% | −0.14% |
| Serialize/deserialize | +1.80% | −4.13% | −0.11% |

WikiLeaks OR still has a separated target gain: 4.386 μs/pair
[4.365, 4.548] versus 3.331 [3.299, 3.381]; C is 3.208 [3.197, 3.231].
US total-union medians improve from 810.1 μs to 624.1 μs with overlapping
full ranges. Census total union separates: 723.5 μs [720.4, 732.8] versus
687.1 [686.8, 692.2]. WikiLeaks total union also separates: 267.0 μs
[265.2, 268.2] versus 250.3 [250.1, 256.5]. None clears the OR regression.

The prior Linux US AND and M4 WikiLeaks XOR failures do not reproduce here:
Windows US AND is −4.31% with overlap, and WikiLeaks XOR is +0.06% with
overlap. Their independent results remain intact.

Pre-run aggregate load samples are 0.91% and 0.78%, with selected core/sibling
idle. The final sample is 1.18%, with selected core at 1.60% and sibling idle.
These are endpoint observations rather than continuous monitoring. The final
sample provides no elevated-load explanation for the confirmed OR cost.
Preserve all outliers, C variation, medians, ranges and the initial flag under
ignored `misc/perf60-20261226/portable-windows/realdata/`.

Do not run the full Windows board or adopt this unmodified portable pair.
Further work requires a separately specified mechanism investigation; this
qualification does not authorize retries or another component combination.

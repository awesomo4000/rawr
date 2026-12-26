# 60-10: Qualify the regression fixes together

## Candidate and prerequisites

Compose the frozen Linux and Windows interventions in 60-08 and 60-09 with the
two portable union improvements and the single fixed XOR alignment from 60-06.
Compilation and correctness checks may run while their independent native
target measurements are pending. Once a platform's exact-source preflight
passes, its combined focused measurements may proceed independently; retain
the independent target studies and assess all results before adoption. Broad
boards may follow that platform's passing focused stage while other platforms
finish theirs. This scheduling refinement avoids idle platforms without changing
the frozen sources or measurement gates. Keep the original accepted bulk baseline as the
comparison and preserve all prior failed candidates. The held x86 string-write
kernel is outside this composition.

This exact composition must pass its own checks; the individual results do not
transfer automatically. If an independent intervention fails, record it before
deciding whether a composed experiment remains justified.

## Checks

Run safe unit tests, package/API checks, CRoaring interoperability and both
differential suites. Inspect the new allocation ownership transition and the
outlined run conversion. Verify exact real-data AND/OR/total-union bytes against
the accepted baseline. Do not rebuild workers during their timing campaign.

On macOS, native x86 Linux, Windows and ARM Linux, use unchanged fixtures and
canonical parity workers, the frozen strengthened real-data harness, and five
fresh interleaved baseline/candidate/C processes. Retain all samples, endpoint
load observations, and one designated confirmation per new >5% median flag.
Protect all 21 real-data rows and focused rank, rankMany, intersection, count
and multi-union rows before broader operation boards.

If those pass, run full macOS and Windows operation boards, the portability
matrix and available native BSD correctness checks. Report smaller resolved
costs, failures and environment limitations. Do not infer portability from one
native target or use unrelated improvements to waive a regression.

Only a qualified candidate is eligible for production integration, followed by
the relevant local checks and source-hash verification. Preserve unrelated
working-tree changes. No automatic commit, tag or release.

## Completion

- [x] Frozen candidate and hashes recorded.
- [x] Correctness, ownership and byte equivalence pass.
- [x] Four-platform focused and real-data protection recorded.
- [x] Broad boards and portability checks recorded.
- [x] Integration completed or precise disposition recorded.

## macOS/aarch64 focused and real-data results

All 315 strengthened real-data workers and 165 canonical protected workers
validate. The one real-data flag receives its designated 15-worker confirmation,
for 495 workers in total. No protected median increase exceeds 5% after that
confirmation. Times are elapsed time, not throughput percentages.

| Target | Baseline median | Candidate median | Change |
| --- | ---: | ---: | ---: |
| US Census AND | 25.13 ns/pair | 10.05 ns/pair | −60.00% |
| WikiLeaks OR | 2.618 μs/pair | 1.829 μs/pair | −30.13% |
| US total union | 598 μs | 460 μs | −23.08% |
| Census total union | 853 μs | 812 μs | −4.81% |
| WikiLeaks total union | 397 μs | 381 μs | −4.03% |
| Canonical orMany | 11.125 μs | 10.547 μs | −5.20% |

US AND, WikiLeaks OR, US/Census total union and canonical orMany have separated
full ranges. WikiLeaks total-union ranges overlap. The very short US AND row
has approximately 5.03 ns/pair timer granularity, so its percentage should not
be treated as a precise fine-grained estimate.

WikiLeaks XOR is +3.89% with overlap; Census OR is +2.87% with overlap.
Census serialization/deserialization initially increases 5.43% with overlap,
then confirms at 1,275 versus 1,270 ns/bitmap, −0.39% with overlap. Preserve
the initial flag. The protected-screen maximum increase is skewed intersection
count +1.67%, with overlap. Rank is −1.31%; rankMany is −7.07%, with broad
overlapping ranges and the known two-mode behavior, not a claimed new rank
algorithm improvement. Sparse/balanced/skewed write AND have no new flag.

Endpoint CPU observations are approximately 19.3% before and 17.8% after;
they do not establish a quiet dedicated host or continuous monitoring. No
build overlaps timing. Raw samples, manifests, hashes and load snapshots are
retained in the isolated `regression-fixed-*m4/` artifact directories. The local
focused stage passes; the full board remains separate qualification.

## macOS full operation board

The unchanged workers complete all 860 initial full-board processes. Two
primary allocator/none rows trigger their designated confirmations (30 more
workers): balanced XOR starts at +5.34% and confirms at +4.15%, both with
overlapping ranges; skewed intersection count starts at +10.00% and confirms
at −1.67%, also with overlap. No primary flag remains above 5% after confirmation.
The balanced-XOR confirmation is 204.875 μs [202.125, 215.875] versus 213.375 μs
[203.875, 219.750]; retain the smaller observed cost rather than calling it free.

Two reporting-only libc rows receive one additional designated confirmation,
another 30 workers, to quantify their initial >5% observations. Balanced XOR
starts at +7.02% with separated ranges, then confirms at 218.875 versus
220.750 μs, +0.86% with overlapping ranges. Remove-range starts at +9.93%
with overlap, then confirms at 81.909 versus 83.862 ns, +2.38% with overlap.
Preserve all initial results and outliers; no source or batch changes occurred.

All 920 full-board/confirmation workers validate. The local full board passes
the investigation gate, including the additional reporting-allocator checks.
Endpoint CPU usage after the main board is approximately 13.1%, not a claim of
continuous isolation. Raw evidence is under `regression-fixed-board-m4/` and
`regression-fixed-libc-confirmation-m4/` in the ignored initiative directory.

## Frozen source and local preflight

The isolated tree is `misc/perf60-20261226/regression-fixed/`; the complete
manifest and patch are retained alongside it. Production sources are unchanged.

- Bitmap: `8a60b22be2415805ce86dad58f5804f1fc99d1292f32f4beebedd003fb0fafbf`
- Bitmap tests: `bcb966f52dd456c5ee647f0bb0f87b64269239e536ae44fb0e4e0942937b49af`
- Container operations/tests: `cf4eee74da173ada353e3017ebdfc34924adb638ceeb202c093e378be78ad42c`
- Array SIMD/kernels retain the accepted baseline source.
- Real-data harness retains the frozen `814e2d58...` strengthened 3/21 source.

Local macOS/aarch64 preflight passes all 39 requested build steps: 522 safe
tests with four expected skips, package checks, both interoperability suites,
both 1,000-case differential suites, five 32-bit API targets and both Fast
benchmark workers. The XOR entry is actually 128-byte aligned, and the outlined
conversion helper is present. Independent target measurements are still pending
at this checkpoint; no combined timing result is implied.

An untimed Safe probe serializes all 597 adjacent pair ANDs, 597 adjacent pair
ORs and three total unions in canonical corpus order. All 1,197 outputs match
the accepted baseline byte for byte, including length framing: 5,605,501 bytes,
SHA-256 `f2203568b18b6d6b12f0682b53a5e9df6b41bac06f1cc388d1db26313584123f`.
The probe is separate from the frozen timing executables.

## Native Linux/aarch64 correctness preflight

The exact frozen composition passes all 31 native validation steps: 522 safe
tests with four expected skips, package checks, 105 CRoaring interoperability
cases, 64-bit interoperability, both 1,000-case differential suites and all
five 32-bit API compilation targets. Both ReleaseFast benchmark workers build
successfully afterward. Remote source hashes for the bitmap, bitmap tests,
container operations, array SIMD/kernels and strengthened real-data harness
match the frozen manifest; worker hashes and complete logs are retained in
ignored `misc/perf60-20261226/regression-fixed-arm/`.

This checkpoint reports correctness/build preflight only; it predates the
subsequent per-platform timing authorization. Portability-matrix and native
BSD qualification remain held for screen review. The accepted bulk baseline
and all earlier variant evidence remain separate.

## Native Linux/aarch64 focused timing

After per-platform timing authorization, the same verified workers complete
all 375 tests of performance and output: 315 strengthened real-data workers
and 60 canonical rank/rankMany/skewed-write/skewed-count workers. Each row has
five fresh interleaved baseline/candidate/C processes. No median increase
exceeds 5%, so no confirmation is triggered.

| Target | Unit | Baseline median [range] | Candidate median [range] | C median | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| US pair AND | ns/pair | 105.43 [105.16, 141.63] | 45.69 [44.85, 60.21] | 74.82 | −56.67% |
| WikiLeaks pair OR | μs/pair | 7.280 [7.274, 7.337] | 6.241 [6.223, 6.246] | 3.252 | −14.27% |
| US total union | μs | 2038.144 [2022.533, 2061.089] | 1724.975 [1713.271, 1729.697] | 1882.625 | −15.37% |
| Census total union | μs | 1636.067 [1633.271, 1645.030] | 1541.640 [1536.733, 1546.252] | 1544.418 | −5.77% |
| WikiLeaks total union | μs | 599.282 [598.578, 600.559] | 556.819 [555.578, 558.412] | 546.911 | −7.09% |

All target baseline/candidate ranges separate. The largest protected median
increase is Census pair OR at +3.12%, with overlapping ranges. WikiLeaks XOR
changes +0.257%, rankMany +0.077%, skewed write +0.855%, and skewed count
+0.212%, also with overlapping ranges. A smaller resolved cost remains:
WikiLeaks ANDNOT rises 0.424%, from 2701.86 ns/pair [2693.76, 2705.77] to
2713.31 [2708.75, 2716.01]. This cost is retained rather than described as free.

One-minute load is 0.354 before and 0.670 after measurement, including benchmark
work. These are endpoint observations, not continuous CPU isolation. No build
overlaps timing. All raw outputs, manifests, source/worker hashes and load
snapshots remain in ignored `misc/perf60-20261226/regression-fixed-arm/`.
The ARM focused guard passes; other-platform gates, broad boards and remaining
platform validation are separate requirements.

## Native Linux/x86-64 qualification

The exact frozen composition passes all 25 native preflight steps: 522 safe
tests with four skips, package validation, both interoperability suites and
both 1,000-case differential suites. Source hashes match the frozen manifest.
Separate untimed probes compare 597 adjacent pair ANDs, 597 adjacent pair ORs
and three total unions against the accepted baseline; all 1,197 outputs are
byte-identical. The standalone deferred-allocation attribution is in 60-08.

The strengthened real-data screen completes 315 workers across all 21 rows
without a >5% median flag. Ten canonical protected rows add 150 workers, with
one designated 15-worker confirmation. All 480 workers validate. Each row uses
five fresh interleaved baseline/candidate/C processes, fixed logical CPU
affinity, three warmups and 21 timed cycles; no build overlaps timing.

| Target | Unit | Baseline median [range] | Candidate median [range] | C median | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| US pair AND | ns/pair | 85.106 [84.814, 105.869] | 27.528 [27.472, 27.844] | 61.623 | −67.65% |
| Census pair AND | ns/pair | 307.588 [305.196, 310.724] | 236.508 [234.558, 237.342] | 218.548 | −23.11% |
| WikiLeaks pair OR | μs/pair | 6.868 [6.855, 6.947] | 4.924 [4.915, 5.087] | 3.292 | −28.31% |
| US total union | μs | 1512.102 [1483.128, 1613.548] | 1209.300 [1195.000, 1285.571] | 2590.972 | −20.03% |
| Census total union | μs | 1064.614 [1060.879, 1078.375] | 996.447 [990.977, 1004.122] | 1168.616 | −6.40% |
| WikiLeaks total union | μs | 407.098 [403.550, 408.912] | 357.393 [354.644, 359.926] | 353.274 | −12.21% |

All listed baseline/candidate ranges separate. Smaller resolved costs remain:
WikiLeaks AND rises 1.892%, from 1199.372 to 1222.065 ns/pair; WikiLeaks XOR
rises 1.700%, from 3503.407 to 3562.975 ns/pair; WikiLeaks to-array rises
0.383%, from 658.775 to 661.295 ns/bitmap. Their full ranges separate. These
costs are retained rather than claiming every operation is unchanged.

Balanced intersection count initially rises 14.178%, from 5053.969 ns
[5004.688, 6013.594] to 5770.500 [5025.656, 5944.406], with overlapping
ranges. Its one unchanged-binary confirmation is 5060.844 [5046.188, 5797.813]
versus 5036.250 [5022.438, 5821.969], −0.486%, again overlapping. Both
campaigns remain recorded; no third trial is taken. No other protected median
increase exceeds 5%. Rank changes +0.061%, rankMany +0.076%, balanced write
AND −0.013%, skewed write AND −0.063%, and skewed count −0.337%, all with
overlap. Canonical orMany and heap orMany improve 6.534% and 5.079%, with
separated ranges.

One-minute load observations are 0.472 before and 0.553 after real-data timing,
and 0.499 before and 0.971 after protected timing, including the benchmark work.
These are endpoint observations, not continuous isolation evidence. Raw
outputs, exact source/binary hashes, manifests, confirmation and load snapshots
are retained in ignored `misc/perf60-20261226/fixed-linux/`. Native Linux
qualification passes; no additional Linux timing is needed for this composition.

## Windows native qualification

The exact frozen composition passes 39/39 native build steps, 522 tests and
four architecture skips. This includes both differential and interoperability
suites, package validation, exhaustive allocation-failure tests, and all five
32-bit API targets. Source and executable hashes are preserved privately;
the accepted baseline executables are unchanged.

The strengthened real-data screen completes 315/315 fresh workers with matching
oracles and no >5% median flags. US/Census/Wiki pair AND changes -44.07%,
-22.77%, and -3.90%; Wiki OR improves 28.21%. Total union improves 28.10%,
4.88%, and 6.40% respectively. These improvements have separated ranges.
Census OR is the largest increase at +1.87%, with overlapping ranges; Wiki
XOR changes -1.50%, also overlapping. All 21 rows and all C references remain
in the raw results, including serialization. Pre-screen aggregate load
snapshots are 0.91% and 1.56%, with selected core/sibling loads below 1.56%;
afterward aggregate load is 0.59%, with both selected logical processors idle.
These are boundary samples, not continuous monitoring.

The canonical focused screen completes 210 initial workers plus one prescribed
15-worker confirmation. Balanced cardinality initially increases 5.71% with
overlapping ranges; the unchanged-binary confirmation is +0.584%, clearing the
flag. A smaller resolved skewed-write cost remains: +2.41%, separated ranges.
Rank changes +0.83%, rankMany +0.014%, cached cardinality 0%, and large-range
cardinality -16.55%. OR-many and heap OR-many improve 6.68% and 6.94%.
The post-screen aggregate snapshot is 1.89%, selected core 2.34%, sibling
0.79%. The complete canonical board is now running against the same binaries;
focused results are not a substitute for that gate.

Private reproducibility artifacts: `misc/perf60-20261226/fixed-windows/`, with
`validation.log`, `hashes.json`, `realdata/`, `focused/`, controllers and load
snapshots. No additional source variants were introduced.

The full Windows canonical board completes **1020/1020 workers**, covering
five fresh processes per arm and tuple, with repeated manifest-mapped C
references counted in that total. Every SMP/none gating median is below +5%;
no allocator variant exceeds +5%, so no full-board confirmation is required.
The result qualifies this exact composition under the prespecified gate,
while retaining the following costs:

| Row | Median change | Baseline median [range] | Candidate median [range] |
| --- | --- | --- | --- |
| Clone, SMP | +4.565%, separated | 264.490 ns [264.355, 267.371] | 276.563 ns [268.835, 305.176] |
| Sparse AND, SMP | +4.101%, separated | 1.0996 ms [1.0987, 1.1025] | 1.1447 ms [1.1411, 1.1506] |
| Flip, SMP | +3.783%, overlapping | 493.433 ns [490.869, 501.807] | 512.097 ns [498.901, 714.954] |
| To-array, none | +3.284%, overlapping | 1.5558 ms [1.5478, 1.6022] | 1.6069 ms [1.5967, 1.6337] |
| Allocating to-array, SMP | +2.891%, separated | 1.9474 ms [1.9179, 1.9648] | 2.0037 ms [1.9650, 2.1164] |

Scalar rank changes -0.083% and rankMany -0.059%, both with overlapping
ranges. The reporting-only arena sparse-AND variant increases 4.547%, with
overlapping ranges. Skewed write changes -5.669% with overlap in this board;
that does not erase the focused screen's resolved +2.41% cost. All raw
samples and outliers remain available in `board/`; no favorable samples were
substituted and no extra repeats were run.

The post-board load snapshot is 2.408% aggregate, 1.575% on the selected
logical processor and 1.550% on its sibling. It is slightly above the strict
pre-launch aggregate target and is reported rather than treated as proof of
continuous quiet. Combined with the earlier boundary samples, this supports
a qualified median gate, not a universal tail-latency guarantee. The source
and executable hashes remain unchanged throughout all Windows stages.

## Final portability and native BSD correctness

The unchanged frozen composition passes all 18 portability cells: control,
public-API probe and package compilation succeed for every target, with zero
broken or not-targetable cells and zero feature-option failures. Both CRoaring
feature-option probes and all five expanded 32-bit API targets pass. This is
cross-compilation evidence, not native execution on all listed targets.

Native FreeBSD/aarch64 and NetBSD/aarch64 each pass all 25 requested steps:
522 safe tests with four expected skips, package consumption, 105 CRoaring
interoperability cases, 64-bit interoperability, and both 1,000-case
differential suites. Commands on each BSD are:

```bash
zig build test test64 check-package validate validate64 difftest difftest64 -Doptimize=safe -j2 --summary all
```

The Linux matrix uses `zig build check-portability check-32 -j2 --summary all`.
All three validation snapshots independently match the frozen source hashes,
including bitmap `8a60b22b…`, bitmap tests `bcb966f5…`, and container operations
`cf4eee74…`. Raw logs,
exit status and per-platform source hashes remain in ignored
`misc/perf60-20261226/regression-fixed-fleet/`.

## Integration on 12/26/2026

Applied the qualified runtime changes and permanent tests to the working tree,
preserving the accepted bulk insertion work and unrelated changes. Updated the
Unreleased changelog; no commit, tag or release was created. The separate x86
string-write intersection candidate is not part of this adoption.

Bitmap and bitmap-test hashes match the frozen manifest exactly. Zig formatting
changes only whitespace in two container-operation test blocks; runtime source
tokens are unchanged. The formatted production container-operations hash is
`057417f006e34b22e589a992b1945cc70f99a5e01b3a676636053a3bf85029cd`.
The original benchmark sources and binaries remain frozen for reproducibility.

Final production validation passes all 31 steps: 522 safe tests with four
expected skips, package/API checks, both interoperability suites, both
1,000-case differential suites and five 32-bit API targets. `zig fmt --check`
and `git diff --check` pass. The integration patch and before/after source
manifests remain with the ignored initiative artifacts.

The large regressions are resolved, with all four real-data/focused platform
guards and both full boards passing the investigation gate. This is not a
claim that every operation is faster: retain the measured Windows clone
+4.56% and sparse AND +4.10% costs, the Mac balanced-XOR +4.15% confirmation
with overlap, and the smaller native Linux costs above. No OS-specific
algorithm split, normalization-policy change or serialized-format change was
introduced.

# 60-02: String intersection on the accepted bulk baseline

## Goal and scope

Rebase the retained inline x86 string-comparison write-intersection kernel and
the single portable 64-byte scalar-rank/helper alignment policy onto the frozen
accepted compact-bulk baseline. Keep alignment 1 on Wasm. No new alignment
values, padding, cardinality kernel changes or shared production edits.
The existing bulk baseline already has a measured scalar-rank cost; all new
comparisons must measure incremental effects against that exact baseline.

## Validation and measurement

Freeze source and executable hashes. Check feature guards, zero handling and
the permanent independent intersection oracle. Run native safe unit/64-bit,
package, interoperability, differential and 32-bit API checks before timing.
Inspect the actual aligned entries and normalized rank/helper computations.

On a quiet native x86 host, run five fresh interleaved baseline/candidate/C
processes with canonical fixtures, batches, three warmups and 21 timed samples.
The focused screen covers balanced/skewed write intersection, balanced/skewed
counting, rank, rank-many, cached counting and large-range counting. Use exact
manifest reference mappings. Preserve every sample and one designated
unchanged-binary confirmation for each new protected median flag above 5%.
Report libc/arena rows and smaller resolved costs separately.

If the focused gate clears, run the complete canonical operation board with
the same protocol and then the original three-dataset guard if its harness is
available. Independent-platform validation remains required before adoption.
Do not reuse old pre-bulk timings as current controls or combine unrelated
experimental changes. No commit or publication is authorized by this chunk.

## Checklist

- [x] Frozen isolated sources and correctness/code-generation checks.
- [x] Focused incremental screen and prescribed confirmations.
- [ ] Full canonical board or precise blocking result.
- [ ] Original real-data protection and independent-platform evidence.
- [ ] Qualified decision and all costs/limitations recorded.

Private artifacts: `misc/perf60-20261226/string/`.

## Independent ARM protection on the rebased source

On macOS/aarch64, exact frozen sources pass all 31 safe build steps: 504 tests
pass with eight expected architecture skips, package checks, both CRoaring
interop suites, both 1,000-iteration differential suites and all five 32-bit
API probes. The x86 string instructions are inactive on this architecture;
this protects the portable alignment and surrounding compiler effects.

The eight-row focused screen completes 120 validated baseline/candidate/C
workers. The largest median increase is sparse AND +1.21%; scalar rank is
-0.27%, rankMany -5.85%, and all ranges overlap. No >5% increase triggers
confirmation. No resolved incidental query speedup is claimed.

The strengthened three-warmup/21-timed real-data guard completes 315 workers
with matching corpus fingerprints, logical digests and input cardinalities.
All 21 operation/dataset rows remain below a 5% median increase; the largest
is WikiLeaks to-array +2.35%, with overlapping ranges. No confirmation is
triggered. CPU snapshots show approximately 20% background use before the
screen and 11% after both campaigns, without overlapping builds. These are
endpoint observations, not continuous isolation. Broad-board work remains.

Evidence is retained in ignored `misc/perf60-20261226/string-m4-screen/` and
`misc/perf60-20261226/string-realdata-m4/`.

## Frozen source and protocol

The library candidate changes exactly three files: `array_simd.zig`,
`bitmap.zig` and `container_ops.zig`. The accepted bulk test file and counting
kernel remain unchanged. The retained x86 guard requires AVX, SSSE3 and SSE4.2;
zero-containing blocks use explicit lengths. The independent oracle exercises
all 256 masks in both directions with/without zero, every short edge prefix,
maximum values, minimum output capacity with guards, and repeated vector reuse.
The existing 1000 randomized cases remain.

Both real-data workers use an identical isolated harness strengthened from
the historical one-warmup/seven-timed protocol to three warmups/21 timed
samples. Only these constants change; fixtures, operation batches and validation
remain intact. Its SHA256 is
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.
Do not describe prior real-data runs as using the strengthened protocol.

## Native x86 preflight

Both snapshots pass all 39 requested build steps: baseline 504 tests with four
expected skips, candidate 508 with four skips, package validation, both C
interoperability checks, both differential suites and all five 32-bit API
targets. The canonical and strengthened real-data workers build successfully.

The actual production intersection function shrinks from 3034 to 2922 bytes;
both explicit- and implicit-length string-comparison instructions are present.
Scalar rank remains 819 bytes/188 instructions and its helper 464 bytes/124
instructions, with identical normalized computation, branches and global
references. Baseline rank/helper RVAs are `0xb9700`/`0xb7c60`; candidate entries
are `0xb96c0`/`0xb7c00`, both 64-byte aligned. Source and binary hashes and
disassembly are retained privately. These static checks do not establish
performance equivalence of the surrounding executable.

## Native x86 focused incremental result

All 150 workers validate: eight operation rows, ten Rawr allocator tuples,
five fresh interleaved baseline/candidate/C processes, with canonical 3/21
measurement. No protected SMP/none median exceeds the 5% investigation
threshold; no designated confirmation is triggered.

| Operation | Accepted bulk baseline | Candidate | C | Change |
| --- | ---: | ---: | ---: | ---: |
| Balanced write AND, SMP | 218.775 μs | 138.613 μs | 92.206 μs | −36.64% |
| Balanced write AND, libc | 437.375 μs | 354.456 μs | 92.600 μs | −18.96% |
| Skewed write AND, SMP | 18.931 μs | 19.683 μs | 38.930 μs | +3.97% |
| Skewed write AND, libc | 31.241 μs | 32.002 μs | 39.036 μs | +2.44% |
| Balanced AND count | 2.688 μs | 2.713 μs | 69.209 μs | +0.93% |
| Skewed AND count | 0.957 μs | 1.001 μs | 10.189 μs | +4.57% |
| Cached count | 5.615 ns | 5.613 ns | 69.923 μs | −0.04% |
| Rank | 15.268 ms | 15.331 ms | 15.791 ms | +0.42% |
| RankMany | 361.075 μs | 358.225 μs | 393.025 μs | −0.79% |
| Large-range count | 65.783 ms | 50.546 ms | 82.359 ms | −23.16% |

Balanced SMP write ranges separate: [217.256, 219.000] μs versus
[137.638, 139.888] μs. The candidate remains 1.503 times C elapsed time on
that target; this is a substantial improvement, not C parity.

Skewed write costs are also resolved: SMP [18.796, 19.180] μs versus
[19.525, 20.245] μs; libc [31.199, 31.532] μs versus [31.890, 32.407] μs.
Retain those costs. Skewed-count ranges overlap [0.938, 1.055] μs versus
[0.990, 1.051] μs; the largest protected median increase is therefore an
overlapping-range 4.57%. Rank's +0.42% incremental change has overlapping
ranges and includes a baseline outlier at 16.591 ms. The baseline already
includes the accepted bulk change's earlier measured rank cost; do not compare
this increment to pre-bulk numbers. Balanced count retains a candidate outlier
at 5.153 μs. All samples remain intact.

The large-range improvement is an observation in this executable context,
not evidence that the string-intersection algorithm executes in that query.
Static attribution or an independent causal claim is not established here.

Aggregate load snapshots are 1.04% and 0.72% before, with selected core/sibling
below 0.8%, and 0.91% after with both idle. These are endpoint samples, not
continuous-load evidence. Native full-board and real-data timing are held
after this screen so the parent initiative can qualify one exact composition
of independently screened candidates. The isolated source and its incremental
results remain frozen; no new alignment values or variants are introduced.

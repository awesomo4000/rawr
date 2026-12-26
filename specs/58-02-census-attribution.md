# 58-02: Census counting attribution

## Goal and scope

Explain the native Linux standalone shortcut's confirmed Census1881 change
from 43.062 to 50.452 us per traversal. The combined candidate previously took
40.879 us, although this dataset has no run containers. Do not attribute the
difference to executing the word-count kernel or assume the Windows mechanism.

## Work order and validation

Start with read-only source, fixture and hot-path analysis of the preserved
baseline, shortcut-only and combined workers. Identify which functions execute,
whether the new endpoint checks introduce genuine work on these arrays, and
whether inlining, calls, stack use or instruction placement differ between arms.
Record any relevant counter support without installing tools or changing system
configuration. Keep timing isolated from other work on the physical host.

If needed, prescribe a narrow diagnostic before running it. Prefer explicit
path counts outside timed regions or an audited placement control over a new
source optimization. Do not change algorithms, thresholds or add padding during
attribution. Retain scalar logical-result checks and original dataset construction.
The resulting conclusion may be real branch overhead, executable-context
sensitivity, or unresolved; report the strength of evidence honestly.

- [x] Executed paths and fixture shape checked.
- [x] Generated-code differences compared.
- [x] Any diagnostic fixed before measurement and semantically validated.
- [x] Conclusion or remaining uncertainty recorded.

## Preserved-worker audit

The native host was idle (load averages zero) before inspection. The original
worker builds every bitmap with `fromSorted`, does no run optimization, and
retains scalar, bidirectional, checksum and histogram validation after timing.
The exact bytewise-ordered 200 Census1881 input files group into 1459 arrays
and five bitsets, matching the retained worker histogram. Of the matched keys
across the 199 consecutive pairs, all 118 are array/array. Fourteen larger
arrays are contiguous (one fully contains the smaller operand, thirteen need
bounds handling); the remaining 104 execute the new endpoint test then fall
back to 98 gallops and six SIMD intersections.

All three preserved `andCardinality` functions start at the same address,
0x10d3930, and are leaf functions with the same six-register save prologue.
Their sizes differ: baseline 2983 bytes, shortcut 3255, combined 3959.
Thus entry alignment and a leaf/nonleaf change do not explain this regression.
The combined function changes register allocation and internal instruction
placement even in array code: for example, the SIMD loop begins at 0x10d4190
in shortcut-only and 0x10d4450 in combined, with different operand registers.
Both also use red-zone stack spills; absence of explicit stack reservation
does not mean absence of stack traffic.

The shortcut introduces real endpoint work on 104 fallback pairs. That cannot
alone explain why the combined arm, with identical endpoint logic and no
executed run kernel, is faster. The current evidence supports a mixture of
added branch/load work and changed generated-code context, without quantifying
either contribution. Hardware counters remain unavailable under the unchanged
unprivileged monitoring policy.

## Proposed narrow attribution diagnostic

Before further timing, define an allocation-free replay of the exact 118
matched array pairs, extracted outside timing from the original corpus in
original order. Use a separate query-only executable for baseline and shortcut
array kernels, and scalar membership validation plus a digest after timing.
Record contiguous/fallback counts and compare generated code. Keep the ordinary
whole-bitmap workers as separate references; do not substitute replay timings
for adoption gates. With no container switch or unrelated run-kernel body in
this replay, it can distinguish array-kernel endpoint overhead from the larger
function's generated-code context. No algorithm, threshold, padding or alignment
change is proposed.

## Replay result

The diagnostic retained the original bitmap construction and ordered 199-pair
traversal, but used a dedicated noinline helper that merges keys and directly
dispatches the 118 matching array pairs. Scalar, bidirectional, checksum and
histogram validation all passed in 15 fresh interleaved processes on fixed
CPU 3 (3 warmups, 21 timed samples, 16 traversals per sample).

| Source | Median us/traversal | Process range |
| --- | ---: | --- |
| Baseline | 41.731 | 41.582–50.504 |
| Shortcut-only | 45.038 | 44.873–45.444 |
| Combined | 44.988 | 44.725–45.122 |

Shortcut and combined replay helpers are byte/address identical at 0x10d3920,
1521 bytes, with 411 disassembly instruction/data lines. The timed loop calls
the helper inside its backward branch for each bitmap pair; work was not
hoisted. Their timings now overlap tightly, unlike the original whole-bitmap
workers. This isolates the earlier arm divergence to the enclosing query's
generated-code context, rather than execution of a run kernel or different
endpoint logic. It does not identify a particular frontend stall or spill cost.

The baseline's process outlier overlaps both changed arms, so the roughly 7.9%
median replay increase does not resolve the net cost of endpoint checking.
Contiguous and fallback subset costs have not been separately timed. Keep
the earlier confirmed whole-bitmap regression and this limited attribution
distinct; no adoption clearance or source optimization follows from the replay.

One designated unchanged-binary confirmation resolved the replay increase:
baseline 41.524 us [41.294, 41.661], shortcut 44.994 us [44.818, 45.088],
combined 45.046 us [44.897, 45.324]. All fifteen workers validated. Shortcut
adds 8.36% and combined 8.48%, both separated from baseline and overlapping
each other. This establishes a net array-path penalty in this replay, including
the added endpoint checks and their resulting array-kernel code generation.
It does not isolate the cost of endpoint loads alone. The larger original
whole-function divergence still requires enclosing-code context to explain.

## Final aligned candidate native guard

The exact combined counting candidate with rankMany entry alignment passed
native safe unit/package checks, both interoperability suites and both
1000-iteration differential suites. A fresh five-process-per-arm real-data
guard (baseline/candidate/C, all three datasets, 45 workers) passed every
scalar, bidirectional, checksum and histogram check.

| Dataset | Baseline us | Aligned combined us | C us |
| --- | ---: | ---: | ---: |
| US census | 4.008 | 3.996 | 3.124 |
| Census1881 | 43.286 | 40.766 | 40.608 |
| WikiLeaks | 202.597 | 200.122 | 141.215 |

US census ranges overlap; Census and WikiLeaks improve with separated ranges.
No real-data regression was observed. The old combined worker, aligned worker,
and subsequent portable native-64/Wasm-1 alignment guard produce byte-identical
entire native `.text` sections, SHA-256
`8b5e2a2728e2098a461ef22cde0b833728e0a5ee6dcbfcc23b4599ba9b819ba3`.
RankMany is unreachable in this worker. This justifies retaining these timings
for the portable guard on this native target, without claiming equivalence
of programs that actually invoke rankMany.

## Counter-only interval and size audit

Outside timing, the preserved extraction gives:

| Path | Pairs | Interval-disjoint | Small length 1 | 2–4 | 5–16 | 17+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Noncontiguous fallback | 104 | 2 | 32 | 14 | 27 | 31 |
| Contiguous larger array | 14 | 12 | 11 | 1 | 0 | 2 |

The two disjoint fallback pairs have smaller lengths 1 and 2–4, respectively.
Of the twelve disjoint contiguous pairs, ten are singleton-small, one length
2–4, and one length 17+. Therefore an early interval-disjoint check would newly
help only two fallback pairs in this corpus; twelve others are already caught
inside the existing contiguous branch. The fallback population includes 46
pairs of smaller length at most four, making added fixed work a plausible
future lead, not proof of a suitable threshold.

The regressing mixed 1x4096 generalization case is **not interval-disjoint**:
its constructor sets `hit_count = (small.len + 1) / 2 = 1` and selects
`small[0] = large[0]`. The point lies exactly at the larger array's minimum.
An interval-disjoint fast path would not address that case. No optimization,
threshold change, build or timing was performed for this counter-only audit.

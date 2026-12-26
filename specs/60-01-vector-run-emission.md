# 60-01: Vector gap detection for array-to-run conversion

## Goal and baseline

Use the frozen initiative 60 baseline: `c0cd150` plus the accepted compact bulk
bitmap and permanent tests. Investigate the remaining WikiLeaks pairwise OR
gap without changing representation or repeating failed N1 fused counting.

Inspection finds that `arrayToRun` already allocates exact run capacity (with
the existing minimum of four) and writes run fields directly. There is no
per-value `run.add`, repeated allocation, or capacity growth to eliminate.
The conversion still branches over every adjacent value and maintains a
run-length arithmetic dependency. Previous attribution found only a 4.74%
idealized saving from eliminating the separate count scan; that scan remains.

## One bounded candidate

Detect nonconsecutive adjacent values in fixed 16-value vector blocks. Emit
run pairs only for detected boundaries, then handle the scalar tail and final
run. Preserve allocation count, capacity, ownership, lazy cardinality state,
the conversion threshold and every caller. No SIMD-width sweep, new threshold,
normalization removal, fused count, padding or cache-policy change.

Vector loads must remain inside the input slice. Validate block junctions,
empty/singleton inputs, 0/65535 endpoints, tail lengths, dense runs, fragmented
arrays, and deterministic randomized inputs against an independent scalar
emitter. Existing allocation failure behavior is unchanged; exercise the
conversion's allocation failure points in candidate tests nevertheless.

## Validation and screen

Use an isolated candidate and exact frozen baseline. Run native safe tests,
package checks, CRoaring interoperability and differential tests. Compare all
597 adjacent pair-OR serialization outputs byte for byte. Inspect generated
conversion code to verify the intended vector boundary detection.

On a quiet native Linux x86 host, run five fresh interleaved baseline/candidate/C
processes for pair OR on all three pinned corpora, with canonical 3 warmups,
21 timed samples and unchanged batches. If promising, protect sparse OR, dense
OR, skewed intersection cardinality and rankMany before independent-platform
measurement. Since the same normalization helper is also reached by array/run
difference and efficient bitset conversion, protect pair XOR and pair
AND-NOT on all three real corpora if OR qualifies. Preserve all results; stop
this candidate if the OR target loses.
No full board or production adoption follows from this focused screen alone.

Protocol correction: the historical real-data worker uses 1 warmup and 7 timed
samples. Both isolated initiative 60 workers explicitly change those constants
to 3 and 21, identically for Rawr and C. Fixtures and batches are unchanged;
these measurements must not be pooled with the historical 1/7 results. The
shared real-data harness remains unchanged.

```sh
zig build test test64 check-package validate validate64 difftest difftest64 -Doptimize=safe -j2
zig build bench-realdata bench-parity-worker -Dcpu=native -j2
```

- [x] Inspect current conversion and allocation behavior.
- [x] Implement and validate one bounded candidate.
- [x] Verify all real-data OR serialization bytes.
- [x] Complete focused timing and inspect generated code.
- [x] Record candidate disposition and remaining qualification.

## Frozen implementation and independent ARM result

The frozen `container_ops.zig` hash is
`9e61555486e8674fc5e9cb7c833ab5f1a8e80dd6470537f61c59095aaffeead3`.
The matching 3/21 real-data harness hash in both arms is
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.
All allocation counts, capacities and lazy cardinality states are unchanged.

On macOS/aarch64, safe validation passes 512 tests with four expected skips,
package checks, interoperability and both differential suites. The strengthened
real-data suite completes 315 workers across all 21 rows, validating logical
digests and corpus identity. WikiLeaks OR improves from 2.422 us per pair
[2.327, 2.497] to 1.739 us [1.683, 1.819], a separated 28.22% reduction;
C measures 1.156 us. No real-data median increase exceeds 5%; the maximum is
WikiLeaks XOR +2.81%, with overlapping ranges.

The independent protected screen completes 120 workers. No >5% median increase
appears; sparse AND increases 0.70% and large-range cardinality 0.51%, with other
medians down or overlapping. Background CPU before the real-data campaign is
approximately 13%, a spot reading rather than continuous isolation evidence.
These focused results do not replace qualification of an eventual combined
candidate. Raw evidence remains in ignored initiative 60 `or-realdata-m4/`
and `or-m4-screen/` directories.

## Native Linux x86 result

The same frozen source passes 512 safe unit tests with four expected skips,
package checks, both interoperability suites and both 1,000-case differential
suites. All 597 real-data adjacent OR results serialize byte for byte identically
to the accepted bulk baseline. The scalar tests include every short vector
tail, block junctions, 65535 endpoints, long and fragmented runs, randomized
inputs and conversion allocation failures.

Native code generation confirms 16-lane loads, adjacent-value comparison and
a gap-free block skip, followed by trailing-zero detection and boundary-only
run emission. The vector loads are guarded by the remaining input length;
the implementation retains the existing scalar count pass and allocations.

All 45 strengthened OR workers validate. Times are microseconds per pair:

| Dataset | Baseline median [range] | Vector median [range] | Change | C median |
| --- | ---: | ---: | ---: | ---: |
| US Census 2000 | 1.6369 [1.6365, 1.6946] | 1.6351 [1.6344, 1.6372] | −0.11% | 1.6826 |
| Census 1881 | 3.7430 [3.7398, 3.9428] | 3.7328 [3.6938, 3.8720] | −0.27% | 6.3659 |
| WikiLeaks | 6.8672 [6.8560, 7.1293] | 5.2493 [5.2444, 5.9646] | −23.56% | 3.3436 |

The WikiLeaks improvement is separated even with its candidate outlier;
the other two movements are unresolved. The remaining WikiLeaks ratio is
1.570 times C, versus 2.054 times C for the accepted baseline.

All six real-data XOR/AND-NOT protections complete 90 workers, with the largest
median increase WikiLeaks XOR +0.142%, overlapping. Four synthetic protections
complete another 60 workers: sparse OR +0.141%, dense OR −0.433%, skewed AND
cardinality −0.049%, and rankMany +0.136%. No >5% flag occurs, so no designated
confirmation is triggered. The native timing campaign totals 195 workers.

Workers use fixed logical-CPU affinity and wait for the one-minute load average
to fall below 0.5 after compilation. A separate spot sample around the completed
OR campaign finds the worker CPU 2.86% busy and its sibling 0.96%, with no
benchmark or compiler process active at that instant. This is not continuous
isolation evidence. No builds overlap timing. Raw logs, exact hashes, byte
validation and disassembly are retained in ignored `misc/perf60-20261226/or/`.

Disposition: a promising independently screened win on two CPU architectures,
ready for qualification of the exact final combination. No isolated full board
or production integration is claimed here. Historical N1/N2 failures remain
separate and unchanged.

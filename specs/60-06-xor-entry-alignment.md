# 60-06: One fixed XOR entry-alignment experiment

## Motivation and bounds

The portable pair retains a M4 WikiLeaks XOR regression: +6.01% initially
with overlapping ranges, then +7.91% with separated ranges in its designated
confirmation. Its rankMany focused result is +0.41%, and the target union gains
remain. Preserve this failure; do not claim the portable composition qualifies.

The preceding three-way audit found identical executed XOR computations and
calls with displaced code. Audit the portable pair too before interpreting a
placement intervention. The local system reports `hw.cachelinesize = 128`;
this does not identify the instruction-cache or predictor mechanism. Choose
one 128-byte function-entry boundary to hold the low seven address bits fixed.
No sweep, random padding, guessed offsets or OS-specific runtime dispatch.

## Fixed factorial experiment

Apply `align(128)` only to `RoaringBitmap.bitwiseXor` in isolated copies of
both accepted baseline and portable pair; use alignment 1 for Wasm. Keep the
two original binaries as controls. Verify actual entry alignment and normalized
computations/calls after compilation, plus correctness and direct API compile
checks. Do not change the XOR algorithm or other alignment declarations.

Compare all four source arms and C across the strengthened real-data guard:
five fresh interleaved processes, three warmups/21 timed cycles, unchanged
fixtures and batches. Inspect the factorial comparisons separately. The
aligned pair must preserve target gains and pass the 5% investigation gate
against the original baseline, not only against an aligned control that may
itself be slower. Preserve every sample and at most one designated confirmation
per new flag. If this fixed policy fails, do not try another boundary value.

A promising outcome is still an isolated candidate, requiring exact-source
native focused/full boards, real-data protection and portability validation
before integration. It establishes an effect of the source-level policy,
not automatically a particular microarchitectural cause.

## Completion

- [x] Portable XOR computation/placement audit recorded.
- [x] One aligned baseline/pair built and inspected.
- [x] Fixed factorial measurements and limitations recorded.
- [x] Qualified continuation or stopping result recorded.

## Results on 12/26/2026

The portable and three-way real-data executables have identical text and
constant sections on this target. Removing the x86 kernel and scalar-rank
alignment therefore does not change their executed XOR code here.

The four XOR bodies contain the same 1,288 instructions after normalizing
addresses, with identical registers, branches and call targets. Relocated
initializer literals contain the same bytes. Original entries have offsets
92 and 68 modulo 128; aligned entries both have offset zero. Safe unit tests
and direct API compile checks pass: baseline 504 tests/four skips, pair 514
tests/four skips. Benchmark compilation is Fast in both arms. Harness hashes
match the initiative's frozen 3/21 harness.

The fixed factorial completes 525 validated workers across 21 rows and five
arms. Every arm occupies each execution-order position once. Relative to the
original baseline, aligned-pair WikiLeaks OR improves 28.03%, US total union
22.10%, Census total union 4.45%, and WikiLeaks total union 4.97%.
Two aligned-pair increases exceed 5% initially: WikiLeaks XOR +5.85% and Census
serialization/deserialization +9.32%. Their one designated confirmation
completes another 50 workers, preserving all four arms and C.

WikiLeaks XOR times, nanoseconds per pair (median [full range]):

| Arm | Initial | Confirmation |
| --- | ---: | ---: |
| Original baseline | 859.30 [849.25, 954.77] | 839.20 [798.99, 879.40] |
| Portable pair | 969.85 [909.55, 989.95] | 894.47 [869.35, 914.57] |
| Aligned baseline | 884.42 [834.17, 959.80] | 839.20 [804.02, 979.90] |
| Aligned pair | 909.55 [849.25, 1010.05] | 829.15 [819.10, 944.72] |

The aligned-pair confirmation is 1.20% faster than original baseline, with
overlapping ranges; the unaligned pair remains 6.59% slower in this comparison.
Census serialization confirms at 1,190 versus 1,220 ns, +2.52% with overlap.
Thus neither aligned-pair flag persists above the investigation threshold in
its designated confirmation. Preserve the initial flags and wide ranges:
this is supporting evidence for the fixed source-level alignment policy,
not proof of a specific cache mechanism or stable cross-platform benefit.

Load endpoint observations are approximately 10.5% before and 11.3% after
the main factorial, not continuous monitoring or complete machine isolation.
Raw results, source/binary hashes, disassembly and confirmations remain under
ignored initiative 60 artifacts. No further boundary values were tried.

Disposition: locally promising, still isolated. The portable pair's confirmed
Linux US AND and Windows Census OR regressions remain unresolved; those
platforms have not tested this alignment policy. No full-board qualification,
production integration, commit or release follows from this experiment.

# 60-03: Attribute total-union costs

## Goal and frozen scope

Investigate canonical real-data `orMany` on the initiative 60 baseline:
`c0cd150` plus accepted compact bulk insertion. Treat total union separately
from pairwise OR. Preserve fixture construction, normalization policy and
observable representation. No shared production edits or publication.

## Method

Audit Rawr and vendored CRoaring dispatch, ownership and accumulation. Run an
untimed diagnostic over all three unchanged corpora to count actual container
paths, allocations, copies and representations. Instrument only isolated
diagnostic sources; do not infer timing from instrumented workers.

Report attribution before selecting at most one bounded, mechanism-backed
candidate. If justified, validate native correctness and ownership failure
paths, then compare exact baseline/candidate/C using five fresh interleaved
canonical processes (three warmups, 21 timed samples) for total union on all
three corpora and relevant protected queries. No builds during timing; retain
hashes, fixture validation, all samples and load observations in ignored
`misc/perf60-20261226/total-union/`.

## Completion

- [x] Source and actual-path attribution recorded.
- [x] One candidate evaluated, or evidence explains why none is justified.
- [x] Correctness and focused performance results recorded.
- [x] Remaining qualification gates stated.

## Actual-path attribution

The untimed probe uses unchanged sorted construction and verifies exact union
values against vendored CRoaring. Rawr groups by key, clones one bitset (or
allocates an empty one), accumulates matching containers, then repairs once.
CRoaring's `roaring_bitmap_or_many` instead performs a lazy pairwise fold and
repairs once. Pairwise output normalization is not Rawr's total-union path.

| Corpus | Input containers | Output keys | Input array values accumulated | Rawr allocations / requested bytes | C allocations / requested bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| US Census | 2,221 | 548 | 5,839 | 2,032 / 3,880,386 | 2,969 / 3,871,236 |
| Census1881 | 1,464 | 66 | 975,104 | 138 / 567,784 | 272 / 601,405 |
| WikiLeaks | 1,892 | 21 | 275,355 | 48 / 202,704 | 87 / 194,593 |

US Census and WikiLeaks inputs are entirely arrays. Census1881 has five
bitsets across four keys; the word-major bitset loop runs for only one key.
Final representations agree with C: 548 arrays; 65 bitsets plus one array;
and 20 bitsets plus one array, respectively. Allocation counts alone do not
explain the deficit: Rawr allocates fewer times than C on every corpus.
C allocator hooks count malloc/calloc/aligned allocations and requested bytes;
Rawr's existing counting allocator records corresponding calls and bytes.
Neither reports timing, allocator size classes, or equivalent peak ownership.

For multi-source keys Rawr scans all 200 input heads four times: find the key,
count matches, collect bitsets, then accumulate non-bitsets. The US fixture
has 466 multi-source and 82 singleton keys. Total full-head visits are at least
405,800 / 53,000 / 17,000, excluding the US singleton search suffix; only
2,221 / 1,464 / 1,892 containers actually match across all keys. This is direct
control-flow accounting, not a measured fraction of runtime.

## Bounded candidate

Collect matching sources in one pass using the existing pointer-width scratch
allocation. Bitset pointers grow from the front and tagged array/run pointers
grow from the back. Consume only these compact slices. This reduces full-head
visits to 219,400 / 26,600 / 8,600 without adding allocations or scratch bytes.
The first bitset clone, singleton clone, key order and final repair policy stay
the same. Non-bitset accumulation reverses order, which does not change OR
values or representation. Cursors advance while collecting; they are private
temporary state discarded on allocation failure, and inputs remain read-only.

The isolated runtime source SHA256 is
`b165910140633310ca76f10d00aee4132c75e8438d8f25e39d1518c56579dd9c`.
Compile-time assertions require scratch slot size and alignment to match a
bitset pointer on every target.
A mixed-container, repeated-input, singleton-key, endpoint and allocation-failure
oracle checks exact portable output and unchanged source bytes.

The historical real-data worker uses one warmup and seven timed samples.
Initiative 60 strengthens only those constants to three and 21 for every arm;
the frozen harness SHA256 is
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.
Fixtures, batches and output validation stay unchanged. Historical results
must not be relabeled as using this stronger protocol.

## Independent macOS/aarch64 screen

The asserted `b1659101…` candidate completes all 315 strengthened real-data
workers with matching validation. Total union changes as follows:

| Corpus | Baseline median | Candidate median | C median | Change |
| --- | ---: | ---: | ---: | ---: |
| US Census | 575 μs | 440 μs | 433 μs | −23.48% |
| Census1881 | 829 μs | 774 μs | 722 μs | −6.63% |
| WikiLeaks | 357 μs | 347 μs | — | −2.8%, overlapping ranges |

The only initial protected-row median flag is Census pair AND at +10%, with
overlapping ranges. Its designated 15-worker confirmation gives identical
100.50 ns medians; the increase does not reproduce. No WikiLeaks total-union
gain is claimed from overlapping ranges.

The new safe tests pass 506 cases with four expected skips. Package,
interoperability, differential and 32-bit API checks pass. These are isolated
candidate results; a combination with other optimizations requires fresh
validation and its own operation board.

## Native Linux/aarch64 focused screen

The final asserted candidate passes 506 safe tests with four expected skips,
package checks, 105 interoperability cases, 64-bit interoperability, both
1,000-case differential suites and all five 32-bit API compilation targets.
Untimed baseline/candidate diagnostics have identical allocation counts,
requested/peak/live bytes, final representation and portable serialization
hashes on all three corpora; exact values also agree with C. A separate
untimed file comparison after measurement verifies every serialized byte is
identical between baseline and candidate: 16,362 / 540,254 / 171,908 bytes.

Five fresh interleaved processes per arm complete all 225 strengthened workers:
total union, pair AND and pair OR on all three corpora, plus canonical orMany,
orManyHeap, iteration, skewed AND cardinality, rank and rankMany.

| Total union | Baseline median [range], μs | Candidate median [range], μs | C median, μs | Change |
| --- | ---: | ---: | ---: | ---: |
| US Census | 2038.972 [2024.897, 2048.842] | 1710.563 [1705.785, 1726.359] | 1896.490 | −16.11% |
| Census1881 | 1639.155 [1633.359, 1649.656] | 1538.414 [1534.803, 1547.118] | 1539.600 | −6.15% |
| WikiLeaks | 599.299 [597.410, 602.502] | 555.409 [554.446, 557.243] | 546.614 | −7.32% |

All three target baseline/candidate ranges separate. No protected median
increase exceeds 0.46%, so no confirmation is triggered. Canonical orMany and
heap-alias changes are −1.80% and −0.02%, with overlapping ranges. Rank's
incidental −0.44% ranges separate; skewed count's −7.01% ranges overlap.
Neither represents an algorithmic query improvement in this change.

Source, worker and harness hashes, all raw output and load observations remain
in ignored artifacts. Initial one-minute load is 0.471 and final load is 0.838,
including benchmark work; these snapshots are not continuous isolation.
Builds finish before timing. This focused screen passes;
the combined candidate still needs its own native and broad-board qualification.

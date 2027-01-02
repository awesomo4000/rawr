# Separate-consumer execution costs

Measured committed runtime code at `01e332a` with Zig 0.17.1. The remaining
WikiLeaks OR gap persists in small consumers on macOS ARM64 and Linux x86-64.
Linux WikiLeaks ANDNOT also remains substantially slower. These results identify
specific implementation costs; they do not establish an intrinsic Zig speed limit.

The most useful new finding is that union input ordering matters even with the
same executable and kernel address. Preparing the shorter array first removes
much of the isolated Mac union gap. The strongest remaining Linux kernel target
is array difference, where C has an AVX2 implementation and Rawr uses scalar code.

## Method

Sixteen separate executables cover full OR/ANDNOT with Rawr SMP, Rawr libc, or
C default allocation; cardinality-only queries; preallocated export; and
preallocated array union/difference. All use the same Zig driver, corpus loader,
native target, and vendored C source. C uses `-O3 -DNDEBUG` with AVX512 disabled,
matching the existing comparison policy. Zig uses `-O fast`. Symbol audits
confirmed that Rawr consumers contain no CRoaring bitmap symbols and C consumers
contain no Rawr bitmap implementation symbols.

Inputs use the libc allocator family and are built outside timing. Each full
operation produces one result, consumes its cardinality, and destroys it before
the next pair. This matches result lifetimes, not allocation counts or capacities.
Rawr uses `fromSorted`; C uses create/add-many. Input container types match.

Each process validates exact outputs against independent merges of the original
sorted dataset values. Queries validate their cardinalities; export validates
every value. Timed traversals also check cardinality sums. Each process uses
three warmups and 21 samples, with 16 traversals per sample. Tables report the
median of five fresh-process medians, with process order reversed on alternating
rounds. Full operations cover all 199 adjacent pairs in each 200-bitmap corpus.

Array diagnostics select matching high-key chunks with combined length at most
4096 directly from the input values. Both implementations receive identical
values and preallocated storage, without normalization. There are 930 eligible
WikiLeaks pairs, 118 Census1881 pairs, and 21 US Census pairs. Rawr has a noinline
kernel wrapper; C calls its production union/difference kernel through an adapter.
These are diagnostic workloads, not substitutes for the full operations.

The existing quiet gates ran before each process round, with post-round load
snapshots. Mac accepted snapshots stayed below 25% aggregate busy. Linux used
CPU affinity and its existing load/CPU gates. One Linux post-round snapshot
exceeded the selected-CPU threshold (13.1% versus 10%); all samples are retained.
The measurements are not continuously isolated. Small differences and overlapping
ranges should not be treated as established wins.

## Full operations

Nanoseconds per adjacent pair, including result destruction. Ratio is Rawr SMP
time divided by C time; below one favors Rawr.

| Platform | Dataset | Operation | C | Rawr SMP | Rawr libc | SMP/C |
|---|---|---|---:|---:|---:|---:|
| Mac | WikiLeaks | OR | 1023 | 1403 | 1946 | 1.37 |
| Mac | WikiLeaks | ANDNOT | 866 | 747 | 927 | 0.86 |
| Mac | Census1881 | OR | 1070 | 1039 | 1394 | 0.97 |
| Mac | Census1881 | ANDNOT | 750 | 605 | 783 | 0.81 |
| Mac | US Census | OR | 468 | 325 | 674 | 0.70 |
| Mac | US Census | ANDNOT | 246 | 177 | 358 | 0.72 |
| Linux | WikiLeaks | OR | 2001 | 2585 | 3731 | 1.29 |
| Linux | WikiLeaks | ANDNOT | 674 | 1270 | 1883 | 1.88 |
| Linux | Census1881 | OR | 1701 | 1464 | 2746 | 0.86 |
| Linux | Census1881 | ANDNOT | 1026 | 926 | 1438 | 0.90 |
| Linux | US Census | OR | 898 | 640 | 1176 | 0.71 |
| Linux | US Census | ANDNOT | 432 | 331 | 610 | 0.77 |

The important gaps have separated process ranges: Mac WikiLeaks OR is
1359–1414 ns for Rawr SMP versus 1018–1033 ns for C. Linux WikiLeaks OR is
2549–2683 versus 1874–2113 ns; ANDNOT is 1236–1289 versus 672–699 ns.
Rawr libc is slower than Rawr SMP in every full-operation cell in this study.
Different executables still have different layouts, so this is not a pure
allocator-cost attribution.

WikiLeaks OR produces different representations: C returns 2835 array
containers across the pairs; Rawr returns 1971 arrays and 864 runs. Rawr performs
normalization work that C does not perform here. ANDNOT returns the same 1873
array containers in both implementations. Container counts are not allocation
capacity or peak-memory measurements.

## Allocation-free diagnostics

Ratios are Rawr/C. Union initially preserves each implementation's production
input-order policy; the next section controls that difference.

| Platform | Dataset | OR count | ANDNOT count | Export | Array union | Array difference |
|---|---|---:|---:|---:|---:|---:|
| Mac | WikiLeaks | 1.19 | 1.21 | 0.21 | 1.41 | 1.03 |
| Mac | Census1881 | 0.92 | 0.88 | 0.24 | 1.71 | 0.89 |
| Linux | WikiLeaks | 1.21 | 1.22 | 0.91 | 0.71 | 2.84 |
| Linux | Census1881 | 1.08 | 0.95 | 0.96 | 1.18 | 1.95 |

Linux WikiLeaks array difference is 190.5 ns/pair for Rawr versus 67.0 ns for C.
Its process ranges remain separated, 189.3–201.9 versus 61.4–115.2 ns. The host
supports AVX2; C's production dispatch selects its vector difference path when
that feature is available. Rawr's `arrayDifferenceWrite` is scalar. This is a
concrete SIMD coverage difference to investigate, not proof that SIMD explains
every nanosecond of the full-operation gap.

Linux WikiLeaks union already has a faster Rawr merge kernel despite slower
full OR. Optimizing the merge alone therefore cannot explain or remove all of
that full-operation gap. Normalization and allocation remain relevant.

US Census kernel samples on Mac are only approximately 1–2 microseconds per
sample and too coarse for useful ratios. They passed validation, but are
excluded from kernel performance conclusions. Export remains competitive in
these consumer builds. Query and materializing algorithms differ: subtracting
their times would not produce a valid allocation-cost percentage.

## Same-executable union input-order control

C's `fast_union_uint16` puts the shorter input first, swapping ties. Rawr's
production helper preserves caller order. An exploratory separately compiled
shorter-first variant improved substantially, but also changed code layout.
The confirmation instead prepares pointer order outside timing and uses the
same Rawr executable and kernel address for both treatments. Both orders pass
exact-value validation. Five fresh-process rounds were run on each platform.

| Platform | Dataset | Original order ns | Shorter-first ns | Reduction | C reference ns |
|---|---|---:|---:|---:|---:|
| Mac | WikiLeaks | 137.3 | 112.1 | 18.4% | 100.9 |
| Mac | Census1881 | 654.7 | 389.8 | 40.5% | 376.1 |
| Linux | WikiLeaks | 190.8 | 177.4 | 7.0% | 274.9 |
| Linux | Census1881 | 742.9 | 531.7 | 28.4% | 633.4 |

Within each dataset/platform the original and shorter-first Rawr process ranges
are separated. Mac Census is now close to C: 379.8–413.7 ns versus 374.5–403.6 ns,
with overlapping ranges. Mac WikiLeaks still trails: 108.9–113.1 versus
99.9–103.5 ns. This demonstrates a data-order effect with fixed kernel placement.
It does not identify the hardware mechanism or measure the cost of adding a
selection branch to production. The measured reductions are kernel results,
not promised full-OR speedups.

## Interpretation and next work

The earlier canonical committed-code WikiLeaks ratios were approximately
1.39 for Mac OR, 1.22 for Linux OR, and 1.96 for Linux ANDNOT. Those gaps persist
here. Other comparisons move substantially: Linux Census OR changes from
approximately 0.31 to 0.86. The new harness changes batching, input allocation,
inlining context and placement; these changes cannot be assigned solely to
code placement. Neither harness is a representative application by itself.

The next bounded experiments should be:

1. Put the shorter array first at the production union call site, preserving
   normalization and allocation policy. Test full operations and downstream
   workloads before retaining it; the prepared-input diagnostic excludes the
   selection branch and changes no production code.
2. Add an x86 vector array-difference path with a scalar fallback, starting with
   exact output validation and the Linux WikiLeaks case. Validate other data
   shapes and architectures before adoption.
3. Revisit union normalization costs only with explicit representation and
   downstream-workload controls. Its output differs intentionally from C here.

These results justify focused experiments. They do not justify an open-ended
search for parity in every microbenchmark. No runtime library change was made
in this study.

## Retained evidence

Local ignored artifacts are under `misc/perf78/`: `original-sources.tgz`,
`sources.json`, `binaries.json`, the isolated source tree and build driver,
`mac-results/`, `mac-control/`, `mac-runtime-control/`, and
`linux-evidence/`. The latter contains the Linux initial and runtime-order
campaigns, binary hashes, CPU capabilities and symbol audits. Raw sample arrays,
corpus fingerprints, result histograms, gate snapshots, and exploratory results
are retained. `control-identities.json` records the later control sources and
Mac binaries. These artifacts are local evidence, not distributed benchmark
fixtures; private test-host configuration is not part of this report.

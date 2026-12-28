# 70-02: Explicit array-container widening for value export

## Goal and scope

Test one bounded improvement to `RoaringBitmap.toArray`: widen eight array
container values from `u16` to `u32`, combine the high key, and write eight
output values per iteration. Keep an exact scalar tail and the existing bitset
and run paths. The isolated candidate starts from published baseline `7f397c8`.
There are no allocator, representation, alignment, OS-dispatch, or public
ownership-contract changes.

## Attribution

The canonical inputs use sorted construction without run optimization. An
untimed parse of the cached inputs gives:

| Dataset | Array containers | Array values | Bitset containers | Bitset values |
| --- | ---: | ---: | ---: | ---: |
| US Census | 2,221 | 5,985 | 0 | 0 |
| Census1881 | 1,459 | 975,104 | 5 | 28,757 |
| WikiLeaks | 1,892 | 275,355 | 0 | 0 |

Complete eight-lane blocks cover 35.56%, 99.55%, and 97.67% of array values,
respectively. US Census has 2,025 arrays shorter than eight values and is an
important guard against added dispatch cost. Census's five bitset cardinalities
are 4,211, 4,650, 5,466, 5,499, and 8,931: only one reaches the vendored C
decoder's 8,192-value SIMD threshold. A bitset decoder would therefore miss
almost all work in these particular export fixtures.

Rawr's array export is a scalar source loop in `src/bitmap.zig`. Vendored
CRoaring explicitly widens eight values with AVX2 or sixteen with AVX-512 in
`vendor/roaring.c`. Source appearance does not establish emitted behavior:
inspect baseline assembly before attributing a gain to vectorization. LLVM
may already vectorize the original loop or introduce alias/version checks.

## Candidate and correctness

The candidate loads exactly eight available input values, widens the vector,
ORs the high key into each lane, and stores exactly eight values. It adds no
`noalias` assertion or architecture requirement. The remaining zero to seven
values use the scalar loop. No store may extend beyond the supplied output
slice, even when a following container exists.

Focused tests cover lengths zero through 33, 63/64/65, and 4,095/4,096;
exact-sized allocations; three destination offsets with surrounding canaries;
the highest key and value; mixed array/bitset/run order; and empty, singleton,
and full bitsets. Top-level and container lazy cardinality caches must remain
unchanged. Expected values come from independent sorted fixtures.

## Qualification gates

1. Compile and run focused tests plus existing native unit, package,
   interoperability, differential, and portability checks.
2. Confirm the retained export gap with short and extended warmup on native
   x86-64, preserving preallocated output lifetime and full output validation.
3. Compare candidate and baseline using the same harness and corpus fixtures,
   fresh processes, all samples, declared load checks, and no build overlap.
4. Protect tiny-array export, bitset/run export, allocating export, and other
   queries against dispatch and code-placement costs. Include a native ARM
   control and broader operation guards; record any deferred coverage in the
   parent adoption decision.
5. Distinguish separated ranges from overlapping medians; do not infer a gain
   from scalar source syntax, a single process, or an allocating-row result.

## Status

- [x] Corpus shapes and C/Rawr source paths inspected.
- [x] One isolated candidate and focused correctness tests prepared.
- [x] Native checks and emitted-code comparison complete.
- [x] Warmed baseline gap and candidate target measurements recorded.
- [ ] Protected operations and cross-platform gates complete.
- [x] Adoption recorded in the parent spec with timing follow-ups.

The measured tiny-array revision is adopted by the parent initiative.
Private build and timing artifacts stay under ignored `misc/` directories.

Initial native safe validation completed 17/17 build steps: 272 tests passed
with two skips, all 105 interoperability checks passed, the 1,000-case
differential test passed, and all five 32-bit targets compiled. Test helpers
were subsequently renamed descriptively without changing test logic or the
runtime candidate. Subsequent final-revision validation is recorded below.

Final revision status: both x86 target screens and 915 broader guard workers
clear the frozen tiny-array revision. No confirmed regression remains in those
measured rows. Exact final-source ARM tests/interoperability/differential and
32-bit compile checks pass. The user authorized committing the scoped revision
with ARM timing and dedicated bitset/run export timing retained as follow-ups;
existing random/corpus export rows do not cover run export. Preserve both
experiments and their results.

## Second bounded experiment: bypass the generic tail for tiny arrays

The native Linux assembly audit of the first candidate found that arrays with
fewer than eight values entered the generic post-vector tail. Before the first
value, this path used 22 instructions versus 13 in the baseline and one extra
conditional branch. The additional work was scalar setup and address
bookkeeping, not vector initialization or register spills. This matters because
2,025 of the 2,221 US Census containers are shorter than eight values.

A second isolated candidate adds an early `values.len < 8` scalar loop and
continues directly to the next container afterward. The vector-eight path and
its remainder handling are unchanged. There is no helper outlining, alignment
change, or architecture-specific dispatch. Candidate one and its artifacts are
preserved, and all focused tests remain byte-identical.

The second candidate runtime SHA-256 is
`2080e7a41887cbe54efc5872b82b767943394ab1f8b3b8a1cec4b8dcbcf553e2`;
the test source hash is
`7a3fae3f6ea2d92f6c892e437fb6e8103337958f8d06503ed56ffb5172711166`.
Its emitted tiny path bypasses the generic-tail bookkeeping. The native target
screens and broader guards reported above validate this exact revision.

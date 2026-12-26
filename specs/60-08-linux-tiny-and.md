# 60-08: Defer empty intersection result allocation

## Attribution before intervention

Use the accepted bulk baseline and frozen portable pair from 60-05, retaining
their failed qualifications. The canonical real-data loader orders filenames
bytewise, not by numeric CSV suffix. The earlier 26-match US Census audit used
numeric ordering and was wrong for this benchmark. Its timed workers were
unmodified and still used the correct loader. Correct ordering yields 21
matched array pairs, 19 with a singleton operand, and no nonempty intersections.
The canonical fingerprint is `0x3dda62df585f1b25`, with 5,985 values and 2,221
input containers. All matching arrays are shorter than eight values; no vector
string instruction executes. The top-level merge makes 2,634 key comparisons.

The current scratch allocator already avoids heap allocation for empty
container intersections. A singleton shortcut would therefore remove temporary
container construction/dispatch, not the principal result storage allocations.
Every one of the 199 bitmap pairs still creates two top-level backing arrays
before discovering that its result is empty, then frees both. There are 398
avoidable heap allocation/free pairs in this corpus. This is an operation count,
not a measured percentage attribution. Key skipping remains a separate lead.

## One bounded intervention

Initialize allocating AND with existing zero-capacity bitmap storage. Defer
the original exact-capacity top-level allocation until the first nonempty
container intersection is known. Preserve the original capacity hint for
nonempty results, scratch behavior, result types, serialization and input
immutability. This uses already supported `initCapacity(allocator, 0)`; it adds
no inline storage or new representation. Do not also change key traversal,
singleton kernels, thresholds or alignment.

The allocation transition must free a heap-backed temporary intersection if
top-level allocation fails. A scratch-backed temporary needs no deallocation.
Retain the existing append/clone ownership rules and test every failure point.

## Validation and measurements

Make isolated accepted-baseline-plus-change and portable-pair-plus-change arms.
Use scalar set oracles, both operand orders, empty/disjoint and mixed container
cases, exact-capacity checks for nonempty results, and exhaustive allocation
failure checks. Validate native safe units, package checks, interoperability
and differential tests before timing. Compare all 597 real-data pair-AND bytes
and preserve prior union byte-equivalence evidence separately.

Use the original accepted baseline, five fresh interleaved processes and fixed
3-warmup/21-timed real-data workers. First screen US Census pair AND on the
two source arms plus C. If it qualifies, run all 21 real-data rows and the
existing ten protected canonical rows for the exact final composition in
60-10 rather than duplicate broad qualification of an intermediate tree, reporting
union gains and every new >5% flag with one designated confirmation. No source
variants, timing retries, full board or production integration are implied.

- [x] Corrected corpus fingerprint and operation counts independently verified.
- [x] Bounded candidate implemented with ownership oracles.
- [x] Native correctness and exact bytes pass.
- [x] Focused and broad guards recorded with source hashes (exact composition in 60-10).

## Native correctness result

The standalone change passed 263 safe tests with two skips. The portable pair
plus deferred allocation passed all 25 preflight steps: 520 safe tests with four
skips, package checks, both interoperability checks, and both 1,000-case
differential tests. Every one of the 597 canonical pair-AND outputs serialized
identically across the accepted baseline and both candidate arms. This includes
the all-empty US Census results and nonempty results in the other corpora.

Frozen bitmap hashes are `500e80765ded5d225d186cafb5b85bc5685fb7c0ff009dde4c78ea384dcf2706`
for the standalone change and
`299c05e84e06d845f8de89035fa619115b70771e55dce226bce4510e59f8e423`
for the portable composition. Their permanent test hashes are respectively
`f041fe9f5f014f301b31f9ab198f5b4ff215c81ab23e6934f1d7d45efe69cae1`
and `bcb966f52dd456c5ee647f0bb0f87b64269239e536ae44fb0e4e0942937b49af`.
The real-data harness remains the frozen 3/21 version
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.

## Native target result

The predeclared 20-worker target screen passed after the quiet-load gate. Each
arm used five fresh processes, three warmups and 21 timed cycles on the same
fixed logical CPU. All digests, source fingerprints and result metadata agreed.

| US Census pair AND | Median ns | Process range ns | Change versus accepted baseline |
|---|---:|---:|---:|
| Accepted baseline | 85.623 | 84.508–90.633 | — |
| Deferred allocation alone | 42.553 | 41.915–43.754 | −50.30% |
| Portable pair plus deferred allocation | 28.357 | 27.472–37.940 | −66.88% |
| C | 61.382 | 59.955–62.106 | — |

Removing the 398 unnecessary allocation/free pairs is a demonstrated work
reduction and both candidate ranges are below baseline and C. The difference
between the two candidate arms is not separately attributed; their unrelated
union kernels do not execute in this query. It is not evidence that those union
algorithms accelerate AND. Broad qualification now moves to the exact 60-10
composition, retaining these independent target results and all prior failures.

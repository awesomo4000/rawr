# 79-02: Vector array difference

After the union experiment, add a feature-gated x86 vector difference writer
with the current scalar fallback. Use sorted u16 blocks, accumulate equality
matches until a left block is complete, compact unmatched values, and finish
tails without overreads or overwriting the output capacity. Output is disjoint
from inputs and capacity is at least the left input length.

Tests must cover empty inputs, block/tail boundaries, repeated comparisons of
one left block, disjoint/identical inputs, skew, maximum u16 values and randomized
comparison against an independent membership oracle. Run safe tests on x86
and scalar platforms, interop/differential suites and compile fallback targets.
Measure full ANDNOT and preallocated difference on real datasets before broad
query/OR/export guards. Preserve all measurements and confirm material losses.

- [x] Implement vector kernel and feature-gated dispatch.
- [x] Validate values, boundaries, fallback builds and wire interoperability.
- [x] Measure affected operations and regression guards.
- [x] Record disposition and commit separately if qualified.

## Candidate design

The first candidate uses the existing x86 AVX+SSSE3 feature gate and eight-u16
vectors. It accumulates equality masks across right blocks, flushes unmatched
left lanes with the existing byte-shuffle table, and preserves partial matches
when transitioning to a scalar tail. Packed writes stay within the left-length
output capacity; unused capacity may be overwritten. The scalar writer remains
the fallback for unsupported targets and short inputs. No OS-specific branch,
allocator policy or container normalization change is introduced.

Three new tests exercise all 256 lane masks, repeated right blocks/tails and
maximum values, plus 600 randomized input pairs against an independent
membership oracle. Output capacity has leading/trailing canaries. Native x86
tests pass; non-x86 runs explicitly skip the vector-only tests.

Initial separate Linux consumers show WikiLeaks SMP ANDNOT 1192 to 783 ns
(-34.3%) and its preallocated difference kernel 185.8 to 82.2 ns (-55.8%).
Census SMP improves 923.8 to 846.8 ns (-8.3%); sparse SMP is +0.5%. These are
provisional until broader correctness, platform and regression checks finish.
Artifacts are isolated under ignored `misc/perf80/`.

## Qualification and disposition

Keep this vector-difference candidate. Production implementation matches the
tested isolated candidate; integration only clarifies two documentation comments.
The rejected union changes are not included.

Canonical real-data ANDNOT improves 40.9% on Linux WikiLeaks and 10.7% on
Linux Census; Windows improves 29.1% and 13.1%, respectively. Sparse controls
stay essentially flat. Linux WikiLeaks changes from 1349 to 797 ns/pair, with
C at 725 ns in the same campaign: the remaining measured gap is about 10%.
Windows WikiLeaks is 924 ns versus C at 1483 ns. These are fixed-workload
measurements, not a universal parity claim. Allocation-free and full-operation
times are not subtracted to assign cost percentages.

All 18 real-data rows and ten canonical query/export/XOR guards were measured
on Mac ARM64, Linux x86-64 and Windows x86-64, using five interleaved fresh
processes and the existing quiet gates. Linux and Windows have no >5% guard
flags. Mac's initial tiny-export, total-union and rank-many flags do not
reproduce on confirmation. All samples, including load-deferred attempts,
are retained. No confirmed material regression remains in these screens.

A separate Linux kernel screen covers 32 shapes: five patterns (disjoint in
both orders, identical, interleaved and partial overlap) at lengths 8, 16, 32,
128, 1024 and 4096, plus two 8-versus-4096 skew cases. All candidate medians
improve, by 14–67%; 30 have separated process ranges. These are synthetic
kernel results, not promised full-operation gains.

Native safe 32/64-bit bitmap tests and CRoaring interoperability pass on all
three tested platforms; Mac/Linux also pass the seeded 32/64-bit differential
suites. Linux executes the additional AVX+SSSE3-only kernel tests, baseline
x86-64 scalar suite, and 32-bit x86 scalar suite successfully. The baseline
scalar suites each pass 275 tests with seven explicit feature skips; the
minimum-vector suite passes five with two NEON skips. The new vector tests
pass on native Linux and Windows and skip explicitly on Mac ARM64.

The path uses full packed stores only when eight left-input capacity slots
remain. It can overwrite unused result capacity, never memory beyond the
caller-provided output slice. All public bitmap operations still return the
same values and representations, with unchanged allocation lifetimes.

Binary/source hashes, raw samples, signatures and correctness logs are under
`misc/perf80/`, including `mac-corpus/`, `mac-guards/`, the native evidence
archives, the independent consumers and the synthetic shape runner. Private
test-host setup is not tracked.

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

- [ ] Implement vector kernel and feature-gated dispatch.
- [ ] Validate values, boundaries, fallback builds and wire interoperability.
- [ ] Measure affected operations and regression guards.
- [ ] Record disposition and commit separately if qualified.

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

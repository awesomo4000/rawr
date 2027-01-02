# Changelog

## Unreleased

- Speed up multi-bitmap union on Linux and Windows x86-64 with independently
  selected array-accumulation helpers, preserving allocation policy, container
  choices and portable bytes. Other targets retain their existing path.
- Preserve known cardinality during array-to-run conversion on Linux x86-64,
  improving measured real-data OR workloads. Initial measurements showed an
  approximately 8% synthetic balanced-array XOR slowdown; other targets
  retain their existing cache policy.
- Select bounded scratch construction for small array unions on macOS ARM64
  and Windows x86-64, preserving the existing path on other targets and keeping
  container choices, final capacities and portable serialized bytes unchanged.
- Speed up x86 array difference with vector comparisons and packed output,
  preserving scalar fallbacks, allocation policy and output capacity bounds.
- Speed up array run counting during normalization with a portable vector
  reduction, preserving container choices, allocation sizes and serialized bytes.
- Speed up intersections with consecutive array values by copying the matching
  slice, preserving general SIMD/galloping fallbacks and exact output bounds.
- Speed up short-run value export with exact 4/2/1-value stores, including
  portable vector stores, while preserving output bounds and maximum values.
- Speed up array-container value export with portable vector widening and a
  dedicated scalar path for tiny arrays, preserving exact output bounds.
- Avoid top-level allocations when an allocating intersection is empty, while
  preserving exact capacity for nonempty results and allocation-failure cleanup.
- Speed up run emission and keep array-to-run conversion out of the common
  normalization path without changing container choices or serialized bytes.
- Reduce repeated input scans in multi-bitmap union using the existing scratch
  allocation, and align native XOR entry points while preserving WebAssembly
  compatibility.
- Speed up bulk insertion of consecutive same-chunk values into bitset
  containers by avoiding repeated container dispatch.
- Count bitset/run intersections by masked words and contiguous-array
  intersections by bounds instead of scanning every value.
- Align native `rankMany` entry points to reduce the observed code-placement
  penalty, preserving WebAssembly compatibility and adding compile coverage.
- Preserve cached cardinality and array representation when adding a duplicate
  to a full array container.
- Keep existing containers valid if allocation fails during insertion.
- Update the AVX512 portability check for Zig 0.17 CPU feature names.

## 0.17.1 — 12/21/2026

- Upgrade the compiler requirement and build tooling to Zig 0.17.1.
- Preserve the public bitmap APIs and CRoaring portable serialization format.
- Validate unit tests, package consumption, and CRoaring interoperability.
- Keep performance experiments separate from this compatibility release.

## 0.16.0 — 12/18/2026

- Tag the final pre-upgrade revision compatible with Zig 0.16.0 (`fd00c22`).

# Changelog

## Unreleased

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

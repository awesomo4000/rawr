<!-- SPDX-License-Identifier: MPL-2.0 -->

# 53: Upgrade to Zig 0.17.1

## Goal and scope

Upgrade from Zig 0.16.0 to 0.17.1 while preserving public APIs, portable
serialization, and current performance. Release tag `0.16.0` records the starting
point at `fd00c22`. Performance tuning and CRoaring parity work are out of scope.

## Implementation sequence

1. Obtain and verify the official compiler; compile the existing build and tests.
2. Make only required compatibility changes to library, tools, and build code.
3. Update the minimum compiler version and current documentation after validation.

## Validation

Run `zig build`, `zig build test test64` in debug, safe, and fast,
`zig build validate validate64`, and `zig build check-docs check-package check-32`.
Build the standard benchmark executables and the parity worker. Preserve wire
compatibility as a release requirement. Record unavailable checks explicitly.

Repeat only the existing quick performance check, using
`zig build bench-parity-worker -Dcpu=native` followed by
`./zig-out/bin/bench_parity_worker --row=add-random --implementation=rawr --allocator=smp`.
The Zig 0.16.0 baseline is 272.488 ms (3 warmups, median of 21 samples), saved in
`misc/zig-0.16.0-perf-baseline-20261218-045311.txt`. This checks random insertion
and allocation, not performance across all operations. Investigate a slowdown
greater than 10% with a controlled repeat before accepting it.

## Checklist

- [x] Verify compiler and identify compatibility changes.
- [x] Implement required changes and update version documentation.
- [x] Pass correctness, package, and interoperability validation.
- [x] Build benchmark executables and compare the quick baseline.

## Release

Publish `0.16.0` at the unchanged pre-upgrade revision and `0.17.1` at the
compatibility upgrade. Set the package version to `0.17.1` and document package
consumption. Exclude the subsequent union experiment and personal local files
from the release commit. Validate the staged release snapshot before tagging.

## Findings

- Used the already installed mise compiler, reporting `0.17.1`, with
  `ZIG_GLOBAL_CACHE_DIR=/tmp/rawr-zig-0.17.1-cache` for sandbox write access.
  The repository now pins this compiler in `mise.toml`.
- Migrated optimization enum values and CLI options to debug/safe/fast, repeated
  array initialization to `@splat`, integer type construction to `@Int`, and
  enum/struct reflection to field values/names and declaration names. Updated
  the documentation checker's AST parse options. No public bitmap API or wire
  format changes were needed.
- The allocator benchmark parser accepts both old `ReleaseFast` and new `fast`
  metadata; its existing self-test passes with coverage for both spellings.
- Native macOS/aarch64: both unit suites pass in all three modes (488 passed,
  4 expected x86 SIMD skips per combined run). `check-docs` covers 168 methods;
  `check-package` passes with 33 allowlisted files; all five `check-32` targets
  compile. `validate` passes 105 cases and `validate64` passes.
- Static library, standard benchmarks, parity worker, and the affected native
  diagnostic benchmark targets build. Tool build details are recorded in
  `misc/zig-0.17.1-upgrade-tools.txt`. The cross-platform runtime matrix and
  x86-only diagnostic executables were not rerun on this ARM host; historical
  platform evidence remains explicitly attributed to Zig 0.16.0.
- Quick benchmark: 278.978 ms versus 272.488 ms, a 2.38% increase, below the 10%
  investigation threshold. Result validation passed. Saved in
  `misc/zig-0.17.1-perf-baseline-20261218-052138.txt`. This single workload does
  not establish a performance result for the full operation set.

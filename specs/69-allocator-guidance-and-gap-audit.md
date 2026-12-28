# 69: Document temporary-result allocation and audit remaining C gaps

## Goal

Document the measured allocator options without implying a universal speedup
or changing library defaults. Provide a runnable Zig 0.17.1 example that keeps
inputs independently owned, consumes temporary results before destruction,
and resets caller-owned storage only after destruction. Audit retained
published-baseline comparisons for remaining non-serialization CRoaring gaps.

## Scope

Add focused guidance linked from README, a runnable example, and package
allowlist entries for those two files. Preserve unrelated build and downstream
work. No library, allocator-policy, benchmark-protocol, commit or push change.
Keep personal setup and private infrastructure out of public files.

Document the exact initiative-68 coverage: full ANDNOT on three corpora,
temporary per-pair lifetimes, reset inside timing, short/long warmup, memory
reservation versus actual use, overlapping ranges and the small arena cost.
Do not infer safety/performance for arbitrary operations or escaping results.

Use retained exact accepted-baseline artifacts for gap ratios. Distinguish
superseded measurements, source/allocator context and short-warmup limitations.
Do not produce new performance numbers or adopt rejected candidates.

## Validation

Run the example in safe and fast modes, verify its output, check formatting,
and run package/documentation checks. Verify the library source diff remains
empty. Review new public text for private setup references. Tests of performance
are unnecessary because runtime library behavior does not change.

## Completion

- [x] README guidance, focused document and runnable example complete.
- [x] Package/documentation and example checks pass.
- [x] Remaining-gap audit and coverage limits recorded.

## Documentation and validation

Added the focused lifetime guide and runnable example, linked from README and
included in the package allowlist. Independent review confirms destruction
before reset, independent source ownership and error cleanup. The example runs
successfully in safe and fast modes, printing totals of 9 for both allocators.
Formatting/diff checks pass. Package and public-documentation checks pass all
six steps (35 allowlisted files; 168 directly documented public methods).
The library source diff remains empty; unrelated working-tree changes remain
untouched. New public text contains no personal infrastructure details.

## Regression scope

Initiative 68 changed only isolated harnesses. Fixed-buffer medians improve in
all 24 matched platform/dataset/warmup/campaign comparisons, with some overlapping
ranges. Arena has two slower Windows Census medians, both overlapping: about
0.16% in the first long-warmup campaign and 6.03% in the second short-warmup
campaign. There is no separated-range allocator slowdown in that dataset scope,
but no full operation-board qualification was performed. Long-lived outputs,
other operations and concurrent shared-reset lifetimes remain outside coverage.

## Retained published-baseline gaps

Read-only audit uses the baseline arms matching accepted `7f397c8`, not rejected
candidate arms. All following comparisons have separated five-process ranges:

| Workload/platform | Rawr | CRoaring | Rawr/C |
| --- | ---: | ---: | ---: |
| Balanced array write-AND, Windows x86-64 | 217.913 us | 92.400 us | 2.36x |
| Balanced array write-AND, Linux x86-64 | 298.308 us | 119.749 us | 2.49x |
| Census value export, Windows x86-64 | 1.326 us | 0.533 us | 2.49x |
| WikiLeaks value export, Windows x86-64 | 371 ns | 148 ns | 2.51x |
| Census value export, Linux x86-64 | 2.419 us | 1.107 us | 2.19x |
| WikiLeaks value export, Linux x86-64 | 662 ns | 389 ns | 1.70x |
| WikiLeaks OR, macOS/aarch64 | 1.709 us | 1.111 us | 1.54x |
| WikiLeaks OR, Linux x86-64 | 4.938 us | 3.346 us | 1.48x |

Sources are ignored initiative-61 artifacts: Windows `focused/summary.json`
and `realdata/summary.json`, Linux `focused/initial-summary.json` and
`realdata/initial-summary.json`, plus `realdata-m4/summary.json` and
`board-m4/results.json`, under `misc/perf61-20261226/`.

These use three warmups and 21 timed samples, with original canonical batch
normalization. Allocating comparisons pair Rawr SMP with C's ordinary allocator;
warmup/context effects need renewed checks before optimization conclusions.
Value export is `toArray` into a preallocated output buffer, not serialization;
its timed loop makes no result allocations, making it a useful next target
with less direct allocator-call ambiguity.

The gaps are platform-specific. macOS balanced AND and export beat C; Windows
WikiLeaks OR is approximately tied with overlapping ranges. Smaller retained
gaps include Linux WikiLeaks ANDNOT/AND at 1.29x/1.24x, macOS lazy-OR construction
at 1.25x and Census total union at 1.16x. Earlier pre-fix OR/empty-AND figures
are superseded. No fresh benchmark run, rejected optimization adoption, commit
or push accompanies this audit.

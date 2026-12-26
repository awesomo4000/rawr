# 58-01: Source-level rank alignment

## Goal and scope

Determine whether `align(64)` on `RoaringBitmap.rankMany` removes the demonstrated
Windows placement penalty through a supported Zig control. This alignment is
chosen before measurement as a conventional cache-line-sized function boundary,
not selected by sweeping offsets. It is not guaranteed to align internal loops.

## Implementation and validation

Use isolated copies of correctness-only and frozen combined counting source.
Add only function-entry `align(64)` to each. Preserve originals as controls.
Check compiler/options, source hashes, linked function address, body size,
normalized instructions and internal loop offsets. If compilation changes
computation, report that before interpreting results as placement-only.

After native safe tests and an idle-host check, compare original baseline,
original combined, aligned baseline, aligned combined and C on canonical
rank-many using five fresh interleaved processes. Keep the fixed batching and
process affinity. Retain all results. No new alignment values are authorized by
this screen. If this mitigation works, protect balanced/skewed counting, rank,
range cardinality, cached cardinality and mixed bitset/run target shapes before
spending another broad campaign. A successful row does not authorize adoption.

The annotation preserves function behavior but may influence a whole executable's
placement. It cannot promise stable performance at arbitrary consumer link
layouts, and it does not prevent inlining. Validate the actual combined source.

## Portability refinement

A direct wasm32 compile probe calling `rankMany` rejects unconditional
`align(64)`: the target supports function alignment 1 only. The existing
`check-32` probe did not call this method. Add sorted rank queries and consume
their results in that probe, then use a compile-time alignment constant:
`if (@import("builtin").cpu.arch.isWasm()) 1 else 64`.
This is a target capability accommodation, not another native alignment value
or an OS-specific performance path. The direct wasm32 probe now compiles.
The portable bitmap source SHA256 is
`41e5c5f6b7862c87e190b633b0f3b4827069720b02aeea76d49342bc52295c20`.
Preserve earlier binaries and verify native emitted-code equivalence before
reusing their timing evidence.

## M4 focused evidence

The four-arm public screen completes 200 validated workers across eight rows,
including original/aligned baseline, original/aligned combined, and C. The
aligned combined retains approximately 45-fold balanced and 28-fold skewed
contiguous-array counting gains. All other medians stay within 2% of the
correctness-only baseline except rank-many, initially +6.27% with overlapping
ranges. Local background CPU use was approximately 18%, with no competing
build; timings are retained with this limitation.

The one designated unchanged 25-worker rank-many confirmation does not
reproduce a baseline regression: baseline 187.250 us [171.250,195.625], aligned
combined 181.500 [170.250,189.250]. Original combined is 171.000
[165.375,174.875], and aligned baseline 182.500 [169.875,185.250]. Thus alignment
is not the fastest observed M4 layout; these measurements support the candidate
against the original baseline while retaining variation and the comparison to
unaligned combined. They do not establish that alignment is universally free.

After the Wasm guard, every Mach-O `__TEXT` section in both aligned workers
matches its pre-guard address, size and bytes. Reuse of those native timing
results is therefore justified. The expanded 32-bit probe passes all five
targets, including Wasm. A full canonical M4 board now measures the portable
combined source against correctness-only and C.

- [x] Exact source and emitted-code audit.
- [x] Safe tests and fixed rank-many comparison.
- [x] Protected operation screen if applicable.
- [x] Outcome and limitations recorded.

## Windows source and emitted code

The only annotation change is `align(64)` on `rankMany`, applied independently
to correctness-only and frozen combined-counting snapshots. Both native safe
unit suites pass. Baseline and combined linked function RVAs become `0xbadc0`
and `0xbae00`; both are 64-byte aligned. Each remains 2300 bytes and 545
normalized instructions identical to its corresponding original, preserving
computation, spills and internal relative branches. The hot run-loop offset
remains `0x6e8`, placing its heads at RVAs `0xbb4a8` and `0xbb4e8`; function
entry alignment does not align that loop.

## Initial rank screen and designated confirmation

Five fresh interleaved canonical processes per arm give these medians [ranges]
in microseconds. Every result passes logical validation; no samples are dropped.

| Arm | Initial screen | Unchanged confirmation |
|---|---:|---:|
| Original baseline | 603.588 [357.638, 707.238] | 357.213 [357.163, 360.988] |
| Original combined | 417.125 [416.900, 831.863] | 417.863 [416.513, 433.363] |
| Aligned baseline | 380.763 [359.388, 701.425] | 358.375 [357.338, 697.925] |
| Aligned combined | 362.000 [358.088, 697.713] | 360.488 [357.763, 696.388] |
| C | 393.013 [391.713, 397.013] | 391.250 [390.950, 692.025] |

Aggregate load snapshots were approximately 9% before and after the first
screen. A topology audit confirms the selected logical processor shares a core
with the next logical processor. Two direct per-core samples before the one
designated confirmation report selected/sibling busy rates 0.78%/0% and
0.78%/0.78%; afterward they are 2.34%/2.36%. These are snapshots, not continuous
load monitoring. A process snapshot between screens found an active compiler
on the host; it exited before further attribution, so its ownership and impact
on individual measurements are not established. No process or settings changed.

Exact executable hashes are verified before the confirmation. Four of five
observations for each aligned arm are approximately 358–362 us, but each also
has a roughly 697-us outlier, and C has two roughly 685–692-us observations.
The median alignment benefit reproduces; upper-range noise remains material.
No further alignment values or repeated timing attempts were selected.

Private artifacts: `misc/alignment-20261225/`.

The subsequent 75-worker protected screen retains large balanced/skewed
cardinality gains, but cached cardinality has a +19.2% median flag with
overlapping ranges: baseline 5.694 ns [5.614, 8.154], aligned combined 6.787 ns
[5.606, 8.262]. Its C control spans 75.8–134.9 us. Other baseline controls are
also unstable (skewed counting 10.6–20.6 us, rank 14.8–23.2 ms). This does not
clear the protected gate; no results are dropped. The broad board is held
pending the portable-alignment spelling's native equivalence check and the
prespecified treatment of this new flag. Pre-portability workers/probe remain
preserved separately.

## Portable spelling and paused follow-up

The supported source spelling uses alignment 1 on Wasm and 64 elsewhere,
because Wasm rejects the unconditional annotation. Native safe suites pass
again: 492 tests for the aligned correctness baseline and 500 for aligned
combined source, with four architecture skips each. Both Windows workers and
the exact combined shape probe have identical runtime sections, addresses and
sizes before/after this portability correction: `.text`, `.rdata`, `.data`,
`.pdata`, `.tls` and `.reloc`. Only build-ID metadata changes. Existing native
measurements therefore remain attributable to the corrected spelling.

A stricter prerequisite for the protected-flag confirmation requires two low
selected-core/sibling samples and aggregate busy below 2%. A bounded roughly
five-minute monitoring window records aggregate loads 12.76%, 11.39%, 9.95%,
9.50%, 9.25% and 9.97%; the prerequisite never holds. The sibling reaches
22.48% in one sample. These snapshots do not continuously measure the earlier
timed periods. No processes or settings are changed.

The cached-cardinality flag confirmation (with rank context), five shape
measurements and broad board remain pending. No new timing is launched during
this bounded check, and no further alignment values are tried. This candidate
is not yet qualified for adoption.

## Read-only cached-cardinality attribution

Against the correctness-only worker, the portable aligned combined worker's
cached-cardinality benchmark leaf moves by 80 bytes, but retains all 736 bytes
of function length and 158 normalized instructions. Registers, the 24-byte
stack reservation, spills, cache test, relative branches and observable result
sink agree. The two alternating bitmap objects and selector retain identical
absolute addresses. The corresponding dispatcher call site also moves 80 bytes
without changing its call/jump structure.

The full dispatcher (3513 instructions) and timing batch (149 instructions)
differ only in relocated calls. All named callee identities match; the five
unnamed import thunks still target the same import-address-table slots. No
changed cached-cardinality computation is found. This establishes displacement
of otherwise unchanged timed code, but does not establish whether placement,
host contention or another effect caused the noisy protected-screen flag.
The flag remains pending its prescribed confirmation.

A later authorized three-sample idle recheck also fails the prerequisite:
aggregate busy is 9.70%, 8.85% and 8.91%. The final selected-core/sibling
sample is 28.91%/5.43%. No additional performance measurements are launched;
the prescribed confirmation, shapes and broad Windows board remain pending.

## Reuse of the validated five-shape probe

A read-only comparison of the preserved initiative-56 combined probe against
the current portable aligned probe finds identical runtime code and data:
`.text`, `.rdata`, `.data`, `.pdata`, `.tls` and `.reloc` have identical RVAs,
sizes and bytes. Only `.buildid` differs. The executable `.text` virtual size
is 817030 bytes; its raw-section SHA256 is
`1bf2aa0df7cad9e3ac6aa62b0112521d1dbb6f955939034e773c38298d981ffb`.

The original final 75-worker five-shape results therefore apply to the exact
current runtime probe, and no new shape timing is needed. Whole executable
files are not byte-identical because build metadata differs. This does not
reuse the broad board: its rank-many code is affected by alignment. The old
board's only confirmed gating failure was rank-many, now mitigated by the
alignment screen's median evidence; the new noisy cached-cardinality flag
still needs its prescribed confirmation, and the new broad board is pending.

## 12/26/2026 resumed confirmation

After exact frozen worker/source hashes were verified, two pre-run direct
load samples measured 1.24% and 1.43% aggregate busy with low selected-core/
sibling load. The one deferred 30-worker cached-cardinality/rank-context
confirmation clears the prior flag: cached-cardinality medians are 5.61199 ns
[5.61028, 5.61600] baseline and 5.61218 ns [5.60608, 5.61390] candidate
(+0.0034%). Rank medians are 14.817 versus 14.810 ms. All results validate.
The C cached-cardinality control retains one 141.6-us outlier against a roughly
70-us median; it is not discarded. Post-run aggregate busy is 1.24%.

These are before/after snapshots, not continuous-load guarantees. The original
noisy screen remains preserved. The final unchanged-source canonical Windows
board is now running in new dated artifacts under ignored
`misc/alignment-20261226/`; adoption remains gated on its outcome.

## Final Windows gate completed

The unchanged portable aligned combined candidate completes all 1020 canonical
workers: five fresh interleaved processes for each of 68 Rawr row/allocator
tuples, baseline/candidate plus the manifest-mapped C reference. All results
validate. No median increase exceeds 5% in either gating SMP/none or reporting
libc/arena tuples, so no new-flag confirmation is triggered. The largest median
increase is 3.873% for skewed array write intersection with SMP allocation.

Balanced array intersection cardinality improves from 151.984 to 2.691 us;
skewed array cardinality improves from 9.502 to 1.048 us. Rank-many medians are
362.175 versus 359.213 us; the baseline's 569.038-us outlier remains retained.
Cached-cardinality medians are 5.61123 versus 5.62019 ns (+0.16%), with overlapping
ranges. The earlier noisy protected flag does not reproduce in its prescribed
confirmation or the final board.

Post-board aggregate busy is 1.17%, selected-core load is 0%, and sibling load
is 1.56%. As before, these are before/after snapshots rather than continuous
host-load evidence or a universal tail-latency guarantee. All previous failures
and noisy runs remain separate; none are overwritten. The native runtime
identity proof supplies the unchanged five-shape results without redundant
timing. This passes the Windows adoption gate for the exact frozen source;
integration and overall cross-platform qualification remain the parent task.

Complete records, summary, flags and load snapshots are under ignored
`misc/alignment-20261226/`. No production files or release tags were changed
by this measurement lane.

## 12/26/2026 resumption

The owner authorized resuming the saved checks after the host became available.
Two direct samples showed 1.24% and 1.43% aggregate busy, with the selected core
and its actual SMT sibling lightly loaded. Frozen source and executable hashes
were verified before launching the previously prescribed cached-cardinality and
rank-context confirmation. New results are retained separately from the noisy
12/25/2026 measurements; source, affinity and measurement protocol are unchanged.

# 57: Controlled code-placement experiment

## Goal

On 12/25/2026, investigate whether code placement causes the confirmed Windows
`rankMany` slowdown from initiative 56. Establish which placement controls the
project's Zig 0.17.1 compiler actually supports. This is diagnostic work, not
authorization to adopt the previously rejected counting optimizations.

## Hypothesis and predictions

The original baseline and combined candidate execute the same 2300-byte
`rankMany` instruction sequence, with the function moved by 32 bytes and its
input/output globals unchanged. Baseline is approximately 357 us and candidate
416 us. This is evidence of a placement interaction, not proof of a specific
instruction-cache or branch-predictor mechanism.

A controlled intervention must change the function position while holding its
instructions, inputs, caller and other executable layout fixed. If placement
is causal, an unfavorable position should slow the baseline and a favorable
position should rescue the candidate. Merely rebuilding with arbitrary source
padding is insufficient because it may move many other functions.

## Work order

1. Preserve and hash the original binaries; repeat their existing canonical
   rank-many comparison to establish that the effect still exists.
2. Audit a feasible isolated relocation of the call-free function. Explicitly
   handle relative data references, incoming calls and unwind metadata. Reject
   an intervention that changes useful computation or invalidates correctness.
3. Predeclare the positions before measurement. Prefer the observed two
   positions in a fixed reserved region; distinguish exact-address restoration
   from merely reproducing offsets modulo a cache-line boundary. Use identical
   relocation mechanics for both original arms and preserve unmodified controls.
4. Verify machine code and executable differences before timing. Use five fresh
   interleaved processes with the existing canonical batches, warmups and result
   validation. Retain every result, including failed hypotheses. Do not select
   the fastest layout from an open-ended search.
5. Probe Zig function alignment and section controls with small compile-only
   examples, then inspect emitted code. Clearly distinguish function-entry
   alignment, internal loop alignment and final link placement. Any further
   production-shaped alignment experiment requires a mechanism and fixed scope.

## Constraints and validation

Keep production source and release tags unchanged. Store binaries, remote
configuration, private host details and raw timing artifacts only in ignored
`misc/` or isolated scratch directories. Sequence work on each physical host;
do not compile concurrently with its timings. Hardware counters may support a
mechanism if available without changing global configuration, but absence of
counters does not justify guessing a microarchitectural cause.

Compile-only controls use the installed compiler and object inspection. The
placement experiment must pass existing logical-result checks, with disassembly
and patch audits proving its intended scope. A result in an isolated harness
does not by itself establish the original executable's cause.

## Checklist

- [x] Original effect reproduced or its absence reported.
- [x] Intervention and fixed positions recorded before timing.
- [x] Executable/code/relocation correctness audited.
- [x] Controlled results and limitations recorded.
- [x] Zig controls demonstrated with emitted-code evidence.
- [x] Final report distinguishes evidence from causal conclusions.

## Predeclared PE intervention

Use both preserved baseline and combined Windows executables, plus their
unmodified controls. Add an identically located 64 KiB executable/readable
section at RVA `0x02440000`, without moving existing sections. Place the copied
function at RVA `0x0244adb0` or `0x0244add0`. These preserve the low 16 address
bits of the original two positions, including their page and cache-line phases;
they do not reproduce the original absolute addresses.

Retarget audited incoming direct calls by changing their displacement only.
Do not introduce a trampoline or change call-site instruction sizes. Keep the
original function intact. Relocate RIP-relative operands explicitly, preserve
their original data targets except for a cloned four-entry internal jump table,
and retain internal branch displacements. Put the cloned table at fixed RVA
`0x02440100`, with entries adjusted to the copied branch targets. Put a copied,
extended sorted exception directory at fixed RVA `0x02440200`, reusing the
original unwind description for the copied function. Audit incoming references,
PE relocation entries and address-taking before executing patches.

This is a two-source-by-two-position experiment, not an offset search. Compare
positions within each original executable first; the unmodified controls expose
effects caused by moving to the new region itself. Reject the patch if byte
differences outside the new region, direct-call displacements and required PE
bookkeeping cannot be explained.

## PE verification and first controlled results

Both originals have two incoming direct calls (validation and timing), no
absolute function-entry pointer, and no other direct entry reference in the
disassembly. Their unwind description has no handler/chained flags. All four
copies preserve 545 normalized instructions, internal branch offsets and
external global targets. Twenty-six RIP-relative operands and four cloned
jump-table entries are adjusted explicitly. Original function bodies remain
byte-identical; a whitelist limits existing-image changes to call displacements
and PE bookkeeping. Remote hashes match the audited files.

The first PE container left a section gap and Windows rejected it before
execution. Starting the new section at RVA `0x0243d000`, size `0x13000`, with a
0x3000-byte reserved prefix fixes loading while preserving every predeclared
function/table/directory address. The rejected artifact and two completed
original controls before that failure remain retained separately.

An unchanged reproduction gives 356.813 us baseline [356.625, 416.850] and
416.013 us combined [415.875, 416.088]. The baseline high outlier causes overlap.
The fixed 35-worker experiment passes logical validation but has broad timing
noise, including both unchanged controls and C. Median [range], microseconds:

| Arm | Median [range] |
|---|---:|
| Original baseline | 375.150 [356.925, 741.888] |
| Original combined | 435.613 [416.013, 1061.238] |
| Baseline copy at adb0 | 437.475 [357.325, 1106.575] |
| Baseline copy at add0 | 455.913 [415.938, 1019.600] |
| Combined copy at adb0 | 396.863 [373.513, 452.375] |
| Combined copy at add0 | 501.863 [432.100, 786.000] |
| C | 398.150 [389.888, 618.513] |

The median directions are not sufficient for a clean causal
conclusion: relevant ranges overlap and controls are unstable. All per-process
values and rotating/reversed invocation orders are retained. A read-only host
check afterward reports 90% CPU load with substantial unrelated consumers.
This does not establish what caused each earlier outlier, but it blocks the
prespecified confirmation while contention is active. No processes or global
settings were changed, and no confirmation or extra positions were launched.

Private artifacts: `misc/placement-20261225/`, including original reproduction,
loader failure, all 35 controlled results, patch hashes, normalized disassembly,
paired per-round differences and the contention snapshot.

Per-round differences in microseconds retain the instability rather than
selecting low samples. `B`/`K` are original baseline/combined, `b0`/`b1` their
baseline copies at adb0/add0, `k0`/`k1` the combined copies, and `C` is CRoaring:

| Round | Invocation order | b1 minus b0 | k1 minus k0 | K minus B |
|---|---|---:|---:|---:|
| 0 | B K b0 b1 k0 k1 C | -86.975 | 389.138 | 319.350 |
| 1 | B C k1 k0 b1 b0 K | -21.538 | 130.688 | 67.925 |
| 2 | b0 b1 k0 k1 C B K | 14.800 | -13.725 | 78.688 |
| 3 | b0 K B C k1 k0 b1 | 77.688 | 105.050 | 59.088 |
| 4 | k0 k1 C B K b0 b1 | 118.638 | 58.588 | 50.538 |

## Prespecified confirmation under quiet conditions

The deferred confirmation ran once after two consecutive direct two-second
system-time samples measured 1.69% and 1.10% aggregate CPU busy, 67 seconds
apart. Post-run busy was 0.78%. These are before/after snapshots, not continuous
load monitoring during the experiment. Exact retained executable hashes were verified
before execution. The same seven arms, five fresh processes, fixed affinity,
canonical batches/warmups/trials and rotating/reversed order were retained.
All 35 logical validations pass; the earlier noisy data is not replaced.

| Arm | Median [range], us |
|---|---:|
| Original baseline | 357.050 [356.950, 361.438] |
| Original combined | 416.075 [415.938, 417.538] |
| Baseline copy at adb0 | 357.075 [356.800, 358.400] |
| Baseline copy at add0 | 416.113 [415.775, 419.138] |
| Combined copy at adb0 | 357.238 [357.100, 358.750] |
| Combined copy at add0 | 416.138 [416.100, 417.338] |
| C | 390.288 [390.150, 390.638] |

Per-round differences, using exactly the invocation orders in the preceding
table, are positive for both source executables in every round:

| Round | b1 minus b0, us | k1 minus k0, us | K minus B, us |
|---|---:|---:|---:|
| 0 | 59.038 | 57.388 | 58.950 |
| 1 | 58.825 | 60.100 | 54.588 |
| 2 | 62.025 | 58.963 | 59.025 |
| 3 | 57.375 | 59.038 | 59.213 |
| 4 | 59.475 | 58.788 | 60.588 |

This controlled intervention establishes a causal placement effect in this
benchmark: changing only the audited copied function position and necessary
references reproduces the slowdown in the baseline executable and removes it
from the combined executable. Both source binaries converge to approximately
357 us at adb0 and 416 us at add0, matching their respective original phases.
The two positions are separated by 32 bytes in a new region with the original
low 16 address bits preserved. This does not identify a particular instruction
cache, decoded-instruction cache or branch-predictor mechanism, prove behavior
at arbitrary addresses, or authorize production adoption of the rejected
algorithms. No new positions, source changes or extra confirmations were used.

Confirmation records and hashes are stored separately under ignored
`misc/placement-20261225/rawr-placement-confirmation-20261225/`;
`confirmation-paired.json` retains ordered paired differences. AMD profiler
executables were not found in PATH or checked standard installation locations;
no profiler was installed or started.

## Zig controls: compile-only evidence

The installed compiler accepts function `align(64)` and `linksection` after
the parameter list. A Windows DLL probe places the aligned function at RVA
`0x1040` and the section-selected function in executable/readable `.rank` at
RVA `0x6000`. LLVM IR contains `align 64`; assembly requests `.p2align 6`.
Linux ELF and macOS Mach-O object probes also preserve 64-byte alignment and
their named sections (`.rank` and `__TEXT,__rank`, respectively).

An isolated correctness-only worker rebuild adding only `align(64)` to
`rankMany`, cross-compiled for Windows/x86_64 with the `znver4` CPU, places its
2300-byte function at `0x1400ba440`. Its run-loop header is `0x1400bab28`,
40 modulo 64. This proves function-entry alignment is available, and is not
equivalent to aligning the internal loop. Other code and global addresses also
move in this rebuild, so it is explicitly excluded from the causal comparison.
No performance claim follows from this compile-only probe.

See [the placement notes](../docs/code-placement.md) for syntax and inspection
commands. Private source, objects, assembly and symbol dumps remain under the
ignored `misc/placement-20261225/` experiment directory.

<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-04: Adopt the string-compare scheme in the x86_64 array intersect

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).
Gated on: [52-03](52-03-array-balanced-attribution.md) accepted.

**A gated production candidate.** `52-03` found a resolved improvement in diagnosis; this chunk decides
whether it survives as production code on the canonical board.

## 1. What `52-03` established, and what it did not

On Skylake, replacing `compareAny` with CRoaring's string-compare scheme cut the write kernel's replay time
by **28.1%**, with A1 and A5 ranges cleanly separated. Recovery of the A1–A2 gap was **0.484, interval
`[0.4345, 0.5239]`** — **≥50% not established**. A5 still trails CRoaring's kernel by 1.72x.

**This chunk claims nothing beyond that.** It does not predict parity, it does not assume the Skylake
result transfers to Zen 4, and **only the write kernel was measured**. Every claim it makes is measured
here.

## 2. The change

In `src/array_simd.zig`, **x86_64 instantiation only**: replace `compareAny` in `intersectWriteSimd` with
the scheme `52-03`'s A5 used, from `src/bench_balanced_candidate.zig` — **`PCMPESTRM` while either vector
contains a zero, `PCMPISTRM` otherwise**. Packing, output copy, advancement and the scalar tail are
unchanged. **The NEON path is untouched.**

- **Name `sse4_2` in the x86 gate explicitly.** Zig 0.16's `avx` already depends on `sse4_2`, so this
  widens no requirement and does not raise spec 52 §6's dispatch fork; naming it makes the dependency
  visible instead of inherited.
- **Production inline assembly needs review as production code**: operand constraints, clobbers including
  flags, and register usage. A benchmark arm can tolerate looseness that a library cannot.

## 3. The cardinality kernel is a separate decision

`intersectCardSimd` also uses `compareAny`. **It was not measured in `52-03`, so it may not be changed on
the strength of the write result.** Measure its replacement as **its own arm** — same `52-03` §3 rig and
§3.2 recovery rule, its own designated interleaved set — and adopt it **only if its own recovery shows a
resolved improvement**. The two kernels are adopted or rejected independently, and the report says which
happened for each.

## 4. Correctness

**`52-03` §3.1's oracle corpus becomes a permanent test** in the test suite, not a one-off preflight:
partial masks, 0 (which drives the `PCMPESTRM` prefix), 65535, empty and short inputs, vector-boundary
lengths, and seeded randomized sorted inputs, against a scalar oracle, **for every kernel this chunk
changes**. Existing unit, differential and interop suites stay green.

## 5. Codegen at the production call site

`52-03` verified A5 at a non-inlined benchmark symbol. **Production inlines into its call sites**, so
re-record disassembly **at the inlined bodies of `arrayIntersectArray`** — and of the cardinality call site
if §3 adopts — confirming both string-compare instructions are emitted and the scalar tail is intact. As in
`51-02`, a benchmark symbol is not evidence about the shipped code.

## 6. Gates

**Paired exact-HEAD boards** on every host — clean-HEAD and candidate in the same session on the same
machine. Separated ranges across different runs are not evidence of a code effect; `51-02` withdrew a
phantom 6.2% regression for exactly that reason.

| host | role |
| --- | --- |
| Skylake | primary — quiet, and `52-02` found the gap present |
| Zen 4 | the host where the gap was first found; same-session pairing handles its drift |
| M4 | **negative control** — the aarch64 path is untouched, so any movement must be explained as layout, by instruction identity |

**Target:** `bitwiseAnd (array balanced)` under SMP must improve with **non-overlapping clean-HEAD and
candidate ranges** on Skylake and on Zen 4. Report the new ratio on each host. **No pre-registered parity
target** — diagnosis recovered about half the kernel gap, so predicting parity would be a guess.

**Protected rows**, from `52-03` §6, under **every existing allocator variant on all three hosts**:
`bitwiseAnd (sparse)`, `bitwiseAnd (dense)`, `bitwiseAnd (array balanced)`, `bitwiseAnd (array skewed)`,
and both `andCardinality` rows. **None may regress beyond the 5% gate.** `array skewed` and `sparse` matter
most: rawr leads on both under SMP. The whole board is held to the same gate, with any moved untouched row
explained by instruction identity per spec 28.

**libc variants are reported, not gated**, per owner policy.

**Portability:** the full 18-cell `check-portability` matrix stays green, and the **baseline no-AVX cell
still selects the scalar array-intersection path**.

## 7. Wording

Report the outcome as "the string-compare scheme improved the write kernel; the board moved from X to Y on
host Z." **Never "closes the gap"** unless a host's range verdict says so, and never carry a Skylake figure
to Zen 4.

## 8. Out of scope

- **The per-block `memcpy`** — that is `52-05`, measured on top of this chunk, never bundled with it.
- The dense run-container group — `52-06`.
- Any change to dispatch, the NEON path, or allocation sizing.

## Acceptance

- x86_64 write kernel uses the string-compare scheme; NEON untouched; `sse4_2` named in the gate;
  inline assembly reviewed as production code.
- Cardinality kernel measured as **its own arm with its own recovery**, adopted only on its own resolved
  improvement; the report states the decision for each kernel separately.
- §4 oracle corpus permanent in the test suite for every changed kernel; existing suites green.
- §5 disassembly at the **inlined production call sites**.
- §6 paired exact-HEAD boards on Skylake, Zen 4 and M4; balanced-AND SMP improves with non-overlapping
  ranges on Skylake and Zen 4; **all protected rows within the 5% gate under every existing variant on all
  three hosts**; M4 movement explained by instruction identity; libc reported not gated.
- 18-cell portability matrix green, with the baseline no-AVX cell still scalar.
- §7 wording; no cross-host carry-over.

## Estimate

**S/M** — the kernel exists from `52-03`. The cardinality arm, the paired boards on three hosts, and
production-grade assembly review are the work.

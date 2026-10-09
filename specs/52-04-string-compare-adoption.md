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

**"x86_64 only" needs a mechanism, because the loop is shared.** `intersectWriteSimd` and
`intersectCardSimd` are generic over `shuffle` and `movemask` and serve **both** the x86 and NEON paths
(`array_simd.zig:129`, `:139`); `compareAny` is called inside them (`:86`, `:116`). Editing the shared loop
in place would change NEON too. **Make the compare a comptime parameter** — or give x86 its own loop — so
the NEON instantiation provably compiles to what it does today. M4's negative control (§6) checks that by
instruction identity.

- **Name `sse4_2` in the x86 gate explicitly.** Zig 0.16's `avx` already depends on `sse4_2`, so this
  widens no requirement and does not raise spec 52 §6's dispatch fork; naming it makes the dependency
  visible instead of inherited.
- **Production inline assembly needs review as production code**: operand constraints, clobbers including
  flags, and register usage. A benchmark arm can tolerate looseness that a library cannot.

## 3. The cardinality kernel is a separate decision

`intersectCardSimd` also uses `compareAny`. **It was not measured in `52-03`, so it may not be changed on
the strength of the write result.** Measure its replacement as **its own arm** — same `52-03` §3 rig and
§3.2 recovery rule, its own designated interleaved set.

**The diagnostic criterion is the same for both kernels: a resolved improvement** — non-overlapping ranges
and `N_min > 0` — **not ≥50% recovery.** The write kernel was carried forward on exactly that basis, since
its ≥50% classification was inconclusive; holding the cardinality kernel to a stricter bar would be
inconsistent. A kernel that passes diagnosis then faces §6's board gates independently.

### 3.1 Four outcomes, all legitimate

| write kernel | cardinality kernel | result |
| --- | --- | --- |
| adopted | adopted | both change |
| adopted | rejected | write only |
| rejected | adopted | cardinality only |
| rejected | rejected | **neither — a complete, valid outcome** |

**This chunk delivers a decision per kernel, not an adoption.** "Neither" means the `52-03` improvement did
not survive production gates, and that is worth knowing.

## 4. Correctness

**`52-03` §3.1's oracle corpus becomes a permanent test** in the test suite, not a one-off preflight:
partial masks, 0 (which drives the `PCMPESTRM` prefix), 65535, empty and short inputs, vector-boundary
lengths, and seeded randomized sorted inputs, against a scalar oracle, **for every kernel this chunk
changes**. Existing unit, differential and interop suites stay green.

## 5. Codegen at the production call site

`52-03` verified A5 at a benchmark symbol. **Do not assume production inlines it** — `52-03` found the
shipped SIMD function remained a separate called function. **Follow the actual production call chain** from
`arrayIntersectArray`, and from the cardinality entry point if §3 adopts, and **inspect the code wherever
the comparison lands**, inlined or called. Confirm both string-compare instructions are emitted and the
scalar tail is intact. A benchmark symbol is not evidence about the shipped code; neither is an assumption
about where LLVM put it.

## 6. Gates

**Paired exact-HEAD boards** on every host — clean-HEAD and candidate in the same session on the same
machine. Separated ranges across different runs are not evidence of a code effect; `51-02` withdrew a
phantom 6.2% regression for exactly that reason.

| host | role |
| --- | --- |
| Skylake | primary — quiet, and `52-02` found the gap present |
| Zen 4 | the host where the gap was first found; same-session pairing handles its drift |
| M4 | **negative control** — the aarch64 path is untouched, so any movement must be explained as layout, by instruction identity |

**Report the new ratio on each host. No pre-registered parity target** — diagnosis recovered about half
the write-kernel gap, so predicting parity would be a guess.

**Which variants gate adoption — stated once.** The **SMP** variant and the **`default`** variant of rows
that take no allocator gate. **libc variants are measured and reported on every row, and gate nothing**,
per owner policy. An earlier draft said "every existing allocator variant" and then exempted libc, which
contradicted itself.

**Protected rows**, from `52-03` §6, on all three hosts under the gating variants: `bitwiseAnd (sparse)`,
`bitwiseAnd (dense)`, `bitwiseAnd (array balanced)`, `bitwiseAnd (array skewed)`, and both
`andCardinality` rows. **None may regress beyond the 5% gate.** `array skewed` and `sparse` matter most:
rawr leads on both under SMP. The whole board is held to the same gate on its gating variants, with any
moved untouched row explained by instruction identity per spec 28.

**Each kernel's own target row:** the write kernel needs `bitwiseAnd (array balanced)` SMP to improve with
non-overlapping ranges; the cardinality kernel needs `andCardinality (array balanced)` `default` to improve
likewise. On Skylake and on Zen 4.

**Portability:** the full 18-cell `check-portability` matrix stays green, and the **baseline no-AVX cell
still selects the scalar array-intersection path**.

## 7. Wording

Report **each kernel's decision in its own terms.** For an adopted kernel: "the string-compare scheme
improved the {write | cardinality} kernel; its target row moved from X to Y on host Z." For a rejected one:
the gate it failed. **Never "closes the gap"** unless a host's range verdict says so, and never carry a
Skylake figure to Zen 4. *(An earlier draft prescribed a sentence saying the write kernel improved, which
the cardinality-only and neither outcomes would have made false.)*

## 8. Out of scope

- **The per-block `memcpy`** — that is `52-05`, measured on top of this chunk, never bundled with it.
- The dense run-container group — `52-06`.
- Any change to dispatch, the NEON path, or allocation sizing.

## Acceptance

- **A decision for each kernel**, per §3.1 — adopted or rejected, with the reason. **"Neither" is a valid
  completion.** No kernel is required to change.
- For any adopted kernel: x86_64 path only, NEON untouched, `sse4_2` named in the gate, inline assembly
  reviewed as production code.
- Cardinality kernel measured as **its own arm**, held to the **same resolved-improvement criterion** as the
  write kernel, not ≥50%.
- §4 oracle corpus permanent in the test suite for every changed kernel; existing suites green.
- §5 disassembly **along the actual production call chain, wherever the comparison lands**.
- §6 paired exact-HEAD boards on Skylake, Zen 4 and M4. **SMP and `default` variants gate; libc is reported
  and gates nothing.** Each adopted kernel's own target row improves with non-overlapping ranges on
  Skylake and Zen 4; all protected rows within the 5% gate on their gating variants on all three hosts; M4
  movement explained by instruction identity.
- 18-cell portability matrix green, with the baseline no-AVX cell still scalar.
- §7 wording; no cross-host carry-over.

## Estimate

**S/M** — the kernel exists from `52-03`. The cardinality arm, the paired boards on three hosts, and
production-grade assembly review are the work.

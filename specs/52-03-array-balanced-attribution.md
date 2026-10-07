<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-03: Attribute the balanced-array AND gap

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).
Gated on: [52-02](52-02-skylake-inventory.md) — **runs only on a host where the gap is present.**

**Diagnosis only. No production change.** `bitwiseAnd` is the owner's protected row, so this chunk
establishes where its x86_64 gap lives before anything is changed.

## 1. What the board already shows

The Zen 4 board carries a **kernel-only sibling**: `andCardinality (array balanced)` runs the intersect
kernel and builds no result. Both rows, same run, SMP variant, ns/op:

| row | rawr | CRoaring | ratio |
| --- | ---: | ---: | ---: |
| `bitwiseAnd (array balanced)` | 152,770 | 56,833 | 2.688x |
| `andCardinality (array balanced)` | 101,398 | 46,249 | **2.192x** |

**The kernel-only path is already 2.2x behind with no result allocation at all.** Subtracting within that
run gives roughly **55,100 ns of gap on the cardinality path** and **40,800 ns of gap in what AND adds on
top of it** — about **57% and 43%** under SMP.

**That second term is not pure construction.** What AND adds over cardinality is result allocation and
assembly **plus** the shuffle-and-store step the cardinality kernel skips. §3's A1-versus-A3 arms separate
the two; until then, "43% construction" would overstate what the subtraction shows.

**This corrects an emphasis drawn earlier from the allocator swing.** Changing only rawr's allocator moves
the AND row from 152,770 to **519,336 ns** — 3.4x — which seemed to say allocation dominates. It does
under **libc**, but owner policy gates on SMP, and **under SMP the kernel term is the larger one.** Both
terms matter; neither may be dropped.

**The sibling is a proxy, not an identical kernel.** Cardinality uses `intersectCardX86` against
CRoaring's `intersect_vector16_cardinality`; the write path uses `intersectWriteX86` against
`intersect_vector16`. They share the compare-and-advance loop but differ in the shuffle-and-store step.
That is why §3 measures both.

On aarch64 rawr leads on both rows (0.697x and 0.624x) — CRoaring's array intersect is scalar there, per
`CROARING_IS_X64` — so **aarch64 is not a target and appears only as a negative control.**

**`52-02` must reproduce this shape on the measured host before §3 runs.** These are 08/28 Zen 4 figures.

## 2. Fixture facts — report them, do not assume them

From `bench_croaring.zig`, with `N_ARRAY_BENCH_CONTAINERS = 200`: **A** holds keys 0–199 with values
0–2047; **B** holds keys 20–219 with values 1024–3071. That gives **180 matched array pairs**, each
intersecting to **1,024 values**, and 40 unmatched containers that AND drops.

**Have the harness report** matched pairs, per-pair input and output cardinalities, and unmatched counts.
These figures are read from source and must be confirmed from the run.

## 3. Layer A — the kernel, with preallocated output

Replay the 180 matched pairs with **preallocated, non-aliased outputs and zero timed allocation**,
batched behind one call boundary — `51-00`'s Layer A pattern, which worked.

| arm | runs |
| --- | --- |
| **A1** | rawr `intersectWrite` (shipped) |
| **A2** | CRoaring `intersect_vector16` (shipped) |
| **A3** | rawr `intersectCard` (shipped) |
| **A4** | CRoaring `intersect_vector16_cardinality` (shipped) |
| **A5** | rawr's `intersectWriteSimd` loop with **only `compareAny` replaced** by an SSE4.2 `PCMPESTRM` compare |

**A5 is the same-loop alternative spec 52 §1.3 asked for**, because comparing two shipped kernels cannot
isolate one difference when their loops differ throughout. **Diagnostic only** — inline assembly is
acceptable in a benchmark arm and is never a production proposal. Adopting SSE4.2 would raise the dispatch
fork of spec 52 §6.

**Instruction count does not predict A5's result, and an earlier framing implied it did.** Replacing eight
splat-compares and eight ORs with one `PCMPESTRM` reads like 16-to-1, but `PCMPESTRM` is microcoded with
high latency on several microarchitectures. **A5 may well be slower than A1.** That is why it is measured.

**A5 must differ from A1 only in the compare.** Verify with disassembly at distinct non-inlined symbols —
`51-01` established that a shared dispatcher yields one symbol, not one per arm — and confirm the emitted
`PCMPESTRM`. **A5's output must match A1's byte for byte** on every pair, or it is a different algorithm.

### 3.1 Recovery rule

Using `51-01` §7's interval form and sign tables, with recovery `= (A1 − A5) / (A1 − A2)`:

| interval | classification |
| --- | --- |
| `S_min >= 0.50` | **`compareAny` is the majority of the write-kernel gap** |
| `N_min > 0` and `S_max < 0.50` | **contributes, minority** |
| `N_max <= 0` | **not implicated** — A5 is no faster |
| otherwise | **inconclusive** — rerun once |

**If `compareAny` is not implicated, the kernel gap lies elsewhere in the loop** — advance logic,
shuffle-table load, store path or tail handling — and the next step is **instruction accounting of A1
against A2 from disassembly**, not another arm chosen by guesswork.

**A3 against A4 says whether the gap survives without the shuffle-and-store step.** If A3–A4 accounts for
most of A1–A2, the compare-and-advance loop carries it; if not, the write step does.

## 4. Layer B — production construction

| arm | runs |
| --- | --- |
| **B1** | rawr `bitwiseAnd`, SMP |
| **B2** | CRoaring `roaring_bitmap_and` |
| **B3** | rawr `bitwiseAnd`, libc — **reported, not gated**, per owner policy |

**Construction term per side = B − A1 (rawr) and B2 − A2 (CRoaring)**, within one run on one binary.
Validate arm meaning directly rather than through the arithmetic, as `51-00` did: identical pair counts,
matching output digests across arms, zero timed allocation in Layer A.

**Count allocations per operation on both sides.** From source, each rawr result container costs **two**
allocations — `ArrayContainer.init` calls `create` for the header and `alignedAlloc` for 32-byte-aligned
values — and its capacity is `@min(a, b)` = **2,048 values for a 1,024-value result**. Report allocation
counts, bytes requested and bytes written for both sides. **These are candidates, not causes.** The
two-allocation layout has history — spec 32's Array-header change was a NO-GO — so it is recorded as a
measured fact, not proposed as a lever.

## 5. Where the variance lives

On the quiet host, qualification showed **rawr/SMP at 8.82% spread against CRoaring's 1.75%** on this row.
Report spread for every arm:

- **Layer A tight, B1 spread** → the variance lives in construction and allocation, consistent with
  spec 37's address sensitivity.
- **A1 spread too** → it lives in the kernel, through input layout or table-load alignment.

**Rerun B1 and A1 at ≥15 fresh processes** with per-process values reported. `52-02` §5 does this for the
board row; this chunk does it per arm.

## 6. Protected rows

No production change here, but **any later fix must not regress** `bitwiseAnd (sparse)`,
`bitwiseAnd (dense)`, `bitwiseAnd (array balanced)` or `bitwiseAnd (array skewed)` on either host under
any existing allocator variant. `array skewed` and `sparse` matter most — rawr leads on both under SMP,
so they are what a balanced-path change could most easily damage. **Recorded here so the fix chunk
inherits it.**

## 7. What this chunk may not conclude

- **No production change and no SSE4.2 adoption.** A5 is diagnostic.
- **No claim beyond the measured host.** A Skylake decomposition is not a Zen 4 decomposition.
- **The §1 figures motivate this chunk; they are not its result.** Only the §3 and §4 measurements are.
- **Construction candidates are not causes** until an arm isolates them.

## Acceptance

- Runs only on a host where `52-02` found the gap **present**; §2 fixture facts reported from the run.
- Layer A arms A1–A5 with preallocated non-aliased outputs and **zero timed allocation**; A5 confirmed by
  **disassembly at distinct symbols** to differ from A1 only in the compare, with **byte-identical output**.
- §3.1 recovery interval and classification reported for A5; A3–A4 reported against A1–A2.
- Layer B arms B1–B3; construction term per side; **arm meaning validated directly**; allocation counts,
  bytes requested and bytes written for both sides.
- §5 spread per arm, with **A1 and B1 rerun at ≥15 processes** and per-process values reported.
- §6 protected rows recorded for the fix chunk.
- No production change; existing suites plus `check-32`, `check-docs`, `check-package`,
  `check-portability` green.

## Estimate

**M** — `51-00`'s rig supplies the Layer A pattern. A5's assembly and its disassembly check are the new
work.

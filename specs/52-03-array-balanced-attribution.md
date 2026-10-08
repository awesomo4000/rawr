<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-03: Attribute the balanced-array AND gap

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).
Gated on: [52-02](52-02-skylake-inventory.md) — **runs only on a host where the SMP balanced-AND gap is
present.** Not any allocator's gap: the libc variant is reported under owner policy but never gates.

**Diagnosis only. No production change.** `bitwiseAnd` is the owner's protected row, so this chunk
establishes where its x86_64 gap lives before anything is changed.

## 1. What the board already shows

The Zen 4 board carries a **cardinality sibling**, `andCardinality (array balanced)`. It builds no result
container, but it is a **complete bitmap operation** — top-level key traversal, dispatch and the
cardinality kernel — **not kernel-only**, and its allocator variant is **`default`, not SMP**. Same run,
ns/op:

| row | variant | rawr | CRoaring | ratio |
| --- | --- | ---: | ---: | ---: |
| `bitwiseAnd (array balanced)` | SMP | 152,770 | 56,833 | 2.688x |
| `andCardinality (array balanced)` | default | 101,398 | 46,249 | **2.192x** |

**The cardinality path is already 2.2x behind with no result container built.** Subtracting within that
run gives roughly **55,100 ns of gap on the cardinality path** and **40,800 ns of gap in what AND adds on
top of it** — about **57% and 43%** under SMP.

**That second term is not pure construction.** What AND adds over cardinality is result allocation and
assembly **plus** the shuffle-and-store step the cardinality kernel skips. §3 compares the write and
cardinality kernels, but does not isolate construction or write cost — so calling it "43% construction"
would overstate what the subtraction shows, before §3 and after it.

**The 57/43 split is descriptive arithmetic, not causal attribution.** It subtracts two complete
operations that differ in more than one respect, under different allocator variants.

**It does correct an emphasis drawn earlier from the allocator swing.** Changing only rawr's allocator moves
the AND row from 152,770 to **519,336 ns** — 3.4x — which seemed to say allocation dominates. It does
under **libc**, but owner policy gates on SMP, and under SMP the cardinality-path term is the larger
**descriptively**. Both terms matter; neither may be dropped.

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
| **A5** | rawr's `intersectWriteSimd` loop with **only `compareAny` replaced** by CRoaring's string-compare scheme: **`PCMPESTRM` while either vector contains a zero, `PCMPISTRM` otherwise** |

**A5 is the same-loop alternative spec 52 §1.3 asked for**, because comparing two shipped kernels cannot
isolate one difference when their loops differ throughout. **Diagnostic only** — inline assembly is
acceptable in a benchmark arm and is never a production proposal. Adopting SSE4.2 would raise the dispatch
fork of spec 52 §6.

**A5 follows the reference's actual hot path.** An earlier draft specified `PCMPESTRM` alone. CRoaring's
`intersect_vector16` (`roaring.c:822`) uses explicit-length `PCMPESTRM` only in a prefix loop while either
vector contains a zero — the implicit-length form treats 0 as a terminator — and then **implicit-length
`PCMPISTRM` for the main loop**. The balanced fixture's A side starts at value 0, so both paths run. Testing
`PCMPESTRM` alone would have measured the reference's prefix instruction, not the one it spends its time
in.

**Instruction count does not predict A5's result**, and an earlier framing implied it did. Eight
splat-compares and eight ORs against one string-compare instruction reads like 16-to-1, but these
instructions are microcoded with high latency on several microarchitectures. **A5 may well be slower than
A1.** That is why it is measured.

**A5 must differ from A1 only in the compare.** Verify with disassembly at distinct non-inlined symbols —
`51-01` established that a shared dispatcher yields one symbol, not one per arm — and confirm both
string-compare instructions are emitted.

### 3.1 Correctness corpus — the fixture is not enough

The 180 regular pairs are aligned, contiguous ranges. They exercise mostly **empty and full** match masks
and leave partial masks and tails largely untested — a kernel that is wrong on partial masks could pass
every fixture pair. **Before timing anything, differential-test A1, A2 and A5 against a scalar oracle —
in a separate correctness executable, run by the controller as its own process, before any timing worker
is launched.** Timing workers then start fresh. That is what lets this requirement coexist with §4.1's rule
that validation never runs ahead of timing inside a measurement process. Test over:

- **partial match masks** — vectors where some but not all lanes match;
- **value 0**, which exercises A5's prefix path, and **65535**;
- **empty and short inputs**, below one vector;
- **vector-boundary lengths** — 7, 8, 9, 15, 16, 17 and their neighbours on either side;
- **randomized sorted inputs** with a recorded seed.

**Give CRoaring's output adequate slack** — its vector path can write past the final cardinality — and
**compare only the initialized result elements**, up to the returned cardinality. Comparing slack bytes
would either fail spuriously or, worse, pass on uninitialized memory.

### 3.2 Recovery rule

**Recovery is computed from one designated measurement set containing all three arms — A1, A2 and A5 —
with their processes interleaved.** Never mix samples from different campaigns: A1 and A2 are also rerun
for §5, and a recovery taken from a fresh A1/A2 rerun against an older A5 would be cross-run arithmetic.
**The §5 variance follow-up is a separate dataset** unless A5 is included in it, in which case that
interleaved set may serve as the designated one, and the artifact must say which.

Using `51-01` §7's interval form and sign tables, with recovery `= (A1 − A5) / (A1 − A2)`:

| interval | classification |
| --- | --- |
| `S_min >= 0.50` | **the replacement recovers at least half** of the A1–A2 gap |
| `N_min > 0` and `S_max < 0.50` | **partial recovery** |
| `N_max <= 0` | **no demonstrated recovery** |
| otherwise | **inconclusive** — rerun **all three arms** once, interleaved, and **preserve the initial results** alongside the retry |

**These classify the replacement, not the mechanism.** An earlier draft read "no recovery" as `compareAny`
being **not implicated** and redirected the investigation elsewhere. **That does not follow**: it shows
only that *this* replacement did not help. A different formulation of the compare could still recover the
gap, and `compareAny` is **not cleared** by A5 losing.

**If there is no demonstrated recovery, instruction accounting of A1 against A2 from disassembly** is the
next diagnostic — across the whole loop, including `compareAny` — rather than another arm chosen by
guesswork.

**A3 against A4 reports whether the gap persists in the cardinality kernels.** It does **not** isolate the
cost of the write step. An earlier draft read A3–A4 accounting for most of A1–A2 as the compare-and-advance
loop "carrying" the gap, and the remainder as the write step. **That does not follow**: these are
separately compiled kernels, and removing the stores can also change scheduling, register allocation and
loads. Report the comparison as **suggestive** of where the gap lives, not as a measured write cost.

## 4. Layer B — production construction

| arm | runs |
| --- | --- |
| **B1** | rawr `bitwiseAnd`, SMP |
| **B2** | CRoaring `roaring_bitmap_and` |
| **B3** | rawr `bitwiseAnd`, libc — **reported, not gated**, per owner policy |

**`B − A` is an end-to-end-minus-replay residual, not an isolated construction cost.** An earlier draft
called it construction. Layer B includes top-level key traversal, dispatch, result allocation, assembly
and **result teardown**; Layer A replays matched pairs into preallocated output whose residency and reuse
differ from a freshly allocated result. Report `B1 − A1` and `B2 − A2` **under that name**, and attribute
nothing within them without an arm that isolates it.

**Layer B's timed boundary matches the board's exactly.** Both board bodies free the result inside the
timed region — `defer result.deinit()` and `defer c.roaring_bitmap_free(result)` (`bench_croaring.zig:429`,
`:1038`) — so B1, B2 and B3 **time teardown too**. Excluding it would make Layer B incomparable with the
row being explained.

Validate arm meaning directly rather than through the arithmetic, as `51-00` did: identical pair counts,
matching output digests across arms, zero timed allocation in Layer A.

**Count allocations per operation on both sides.** From source, each rawr result container costs **two**
allocations — `ArrayContainer.init` calls `create` for the header and `alignedAlloc` for 32-byte-aligned
values — and its capacity is `@min(a, b)` = **2,048 values for a 1,024-value result**. Report allocation
counts, bytes requested and bytes written for both sides. **These are candidates, not causes.** The
two-allocation layout has history — spec 32's Array-header change was a NO-GO — so it is recorded as a
measured fact, not proposed as a lever.

## 4.1 Measurement lifecycle — pinned, not implied

"One run, one binary" does not prevent the conditioning mistake of spec 35, where validation run ahead of
the timed cell preconditioned SMP and produced a 1.52 ms artifact. So, for every arm:

| item | pinned |
| --- | --- |
| process | **one fresh process per arm per measurement** |
| process count | **≥5** per arm, **≥15** for A1 and B1 per §5 |
| warmup / timed | **3 warmup, 21 timed** iterations, matching spec 22 |
| Layer A unit | **`elapsed / replay_repetitions`** — the time to process **all 180 matched pairs**, which is the whole-operation equivalent. A per-pair figure (that ÷ 180) may be shown for reading, never used in arithmetic. *(An earlier draft divided by 180 and called it per-operation; that is per-pair.)* |
| Layer B unit | **`elapsed / bitmap_operation_repetitions`** — one `bitwiseAnd` or `roaring_bitmap_and` processes all 180 pairs, so this is already whole-operation. **Layer B keeps the canonical board batching**, stated explicitly in the artifact. |
| `B − A` | **whole-operation units on both sides**, never mixing a per-pair Layer A figure with a per-operation Layer B figure |
| Layer A outputs | allocated **once per process before warmup**, **pre-touched** with a full write, then **reused** for every iteration; non-aliased with inputs |
| Layer B results | allocated and freed **inside** every timed iteration, matching the board |
| fixtures | built before warmup, outside timing, identically for every arm |
| validation and accounting | **after timing, or in separate processes** — output digests, allocation counts and byte counts must never run ahead of the timed region in the same process |

## 5. Where the variance lives

On the quiet host, qualification showed **rawr/SMP at 8.82% spread against CRoaring's 1.75%** on this row.
Report spread for every arm:

- **Layer A tight, B1 spread** → **suggests** the variance enters through what Layer B adds — traversal,
  allocation, assembly or teardown — which would be **consistent with**, not proof of, spec 37's address
  sensitivity.
- **A1 spread too** → **suggests** a kernel-side source, such as input layout or table-load alignment.

**Rerun A1 and B1 at ≥15 fresh processes, interleaved with A2 and B2** — alternating rawr and CRoaring
processes rather than one block and then the other, so host drift lands on both sides. Report all
per-process values. `52-02` §5.1 does this for the board row; this chunk does it per arm.

**Every reading in this section is a hypothesis about where variance lives**, not a demonstration.
CRoaring's processes are sequential with rawr's, not simultaneous, and bimodality does not by itself prove
address-layout sensitivity.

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

- Runs only on a host where `52-02` found the **SMP** balanced-AND gap **present**; §2 fixture facts
  reported from the run.
- Layer A arms A1–A5 with preallocated non-aliased outputs and **zero timed allocation**; A5 implementing
  **CRoaring's scheme — `PCMPESTRM` while a vector contains zero, `PCMPISTRM` otherwise** — confirmed by
  **disassembly at distinct symbols** to differ from A1 only in the compare.
- **§3.1 scalar-oracle differential tests pass for A1, A2 and A5 in a separate correctness process** run
  before any timing worker, covering partial masks, 0, 65535, empty and short inputs, vector-boundary
  lengths, and seeded randomized sorted inputs; CRoaring given output slack; **only initialized elements
  compared**.
- §3.2 recovery computed from **one designated interleaved set containing A1, A2 and A5**, classifying
  **the replacement, not the mechanism** — no outcome declares `compareAny` cleared; an inconclusive retry
  reruns all three and **preserves the initial results**.
- A3–A4 reported against A1–A2 as **whether the gap persists in the cardinality kernels**, described as
  suggestive and **not** as an isolated write cost.
- Layer B arms B1–B3 with **teardown inside timing, matching the board**; `B − A` reported **as an
  end-to-end-minus-replay residual, not as construction**; **arm meaning validated directly**; allocation
  counts, bytes requested and bytes written for both sides.
- **§4.1 lifecycle pinned as tabulated**, with validation and accounting **after timing or in separate
  processes**, and **whole-operation units** throughout: Layer A as `elapsed / replay_repetitions` for all
  180 pairs, Layer B as `elapsed / bitmap_operation_repetitions` with canonical batching, and `B − A` never
  mixing a per-pair figure into the subtraction.
- §5 spread per arm, with **A1 and B1 rerun at ≥15 processes interleaved with A2 and B2**, per-process
  values reported, and every variance reading **stated as a hypothesis**.
- §6 protected rows recorded for the fix chunk.
- No production change; existing suites plus `check-32`, `check-docs`, `check-package`,
  `check-portability` green.

## Verification record — implemented, reviewed, ACCEPTED

**Recovery recomputed from the designated set**, µs per whole 180-pair replay:

| arm | median | range |
| --- | ---: | --- |
| A1 shipped rawr | 380.774 | 378.902–384.450 |
| A2 CRoaring | 159.334 | 155.896–161.786 |
| A5 replacement | 273.685 | 270.707–279.597 |

`N = [99.305, 113.743]`, `D = [217.116, 228.554]`, `S = [0.4345, 0.5239]`, point **0.484**. `S_min < 0.50 <=
S_max`, so **inconclusive** against the ≥50% threshold, correctly classified and correctly retried once.
`N_min > 0` and the A1 and A5 ranges are separated, so **the improvement itself is resolved: A5 takes
28.1% less time.** The uncertainty is about the threshold, not the direction.

**What this establishes, at the strength it supports:**

- **Replacing `compareAny` with CRoaring's string-compare scheme recovers roughly half of the write-kernel
  gap on Skylake.** Not ≥50% established; a resolved improvement of about 107 µs per replay.
- **The caution recorded in §3 that these instructions might lose did not apply on this host.** It was
  right to measure rather than argue; the outcome went the other way.
- **A5 still trails CRoaring by 1.72x**, so roughly half the kernel gap remains.
- **Both Layer B implementations allocate and free 362 times per operation.** The two-allocations-per-
  container observation in §4 is therefore **not an allocation-count disadvantage** in this case.
- Layer B ran in a diagnostic harness with different setup and binary from the canonical worker. **Its
  ratio does not replace the board's.**

**The memcpy lead, recorded but not established.** rawr and A5 still issue a runtime-length `memcpy` per
nonempty match block — **23,040 calls per replay**, 128 per pair. CRoaring stores the whole packed vector
and advances by the match count, overwriting the excess on the next store. That full-width store is
precisely **why CRoaring needs the output slack** §3.1 had to provide it: the scheme writes past the final
cardinality by design. rawr sizes results at `@min(a, b)`, which happens to leave slack in this fixture but
guarantees none in general. **A bounded full-store experiment would need guaranteed slack**, and it belongs
in its own chunk, never bundled with adopting the compare.

## Estimate

**M** — `51-00`'s rig supplies the Layer A pattern. A5's assembly and its disassembly check are the new
work.

## Outcome: 10/08/2026

Implemented as a benchmark-only diagnostic after `52-02` resolved the Skylake
SMP balanced-AND gap as present, 2.037x with interval [1.956, 2.071]. No library
code or public API changed. Results and protocol details are in
[the attribution report](../docs/balanced-and-attribution.md), with
[all process medians](../docs/balanced-and-attribution-results.json).

The designated interleaved A1/A2/A5 retry reports 380.774 / 159.334 / 273.685 us
per whole operation. A5 takes 28.1% less time than A1 with separated ranges.
Recovery has a 48.4% point estimate and [43.45%, 52.39%] full-range interval:
**inconclusive at the 50% threshold after the one allowed retry**. This classifies
the replacement, not the cause, and does not clear `compareAny` or authorize SSE4.2
adoption. The initial and follow-up datasets are retained, not discarded.

The complete 15-process-per-arm follow-up reports write and cardinality replay
ratios of 2.390x and 2.400x. Cardinality remains behind; this does not isolate
write cost. Whole-operation B-A residuals are 29.117 us for rawr/SMP and 8.217 us
for CRoaring, not construction time. B1's 11.36% spread against A1's 1.81% only
suggests variability in what the bitmap operation adds.

Both Layer B implementations allocate/free 362 times. Requested bytes are
743600 for rawr and 745280 for CRoaring. Layer A has zero timed allocation.
Payload-store counts are source-derived, not measured memory traffic.

The fixture allocation order was corrected after the first campaign; the entire
205-process protocol was then rerun. The first campaign remains marked superseded.
Layer B matches the canonical timed body and four-bitmap allocation order, but
omits unrelated static canonical dataset preparation and uses a different binary.
Its 2.446x ratio is diagnostic-only, not a canonical board update or a quantitative
decomposition of the earlier board gap.

Preflight passed 1401 scalar-oracle cases in a separate ReleaseSafe process.
Its final output-poisoning improvement passed a supplemental 1401-case run,
with the measured worker binary verified unchanged.
Emitted A1/A5 batch instructions match after symbol/address normalization and
their separate SIMD functions contain the intended comparison difference. The
codegen guard and its missing-instruction/symbol controls passed. Independent
ReleaseSafe suites, both differential tests, check-32, check-docs, check-package
and all portability cells passed: 37 steps, 488 tests passed, four architecture
skips. The package remains 33 files. Protected rows in section 6 remain required
for any future production change.

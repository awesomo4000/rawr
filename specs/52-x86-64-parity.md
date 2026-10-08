<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52: The x86_64 gap

**Target.** The canonical SMP board splits by architecture. On the clean-`b3ab49f` boards of 08/28,
**aarch64 (M4) has 5 of 27 SMP rows** over the 1.10x gate and **x86_64 (Zen 4) has 13 of 27**, several
near or above 2.7x. On the candidate boards the counts are 3 and 13.

**Diagnosis first. No kernel written until attribution earns it.** An earlier draft of this spec proposed
a vector-width explanation. §1 records why that was wrong, because the way it was wrong is instructive.

## 1. What an earlier draft got wrong

### 1.1 rawr is not uniformly 128-bit

The first draft claimed every production vector in rawr is 128-bit. **False.** `bitset_container.zig`,
`container_ops.zig` and `bitmap.zig` all use `@Vector(VEC_SIZE, u64)` with `VEC_SIZE = 8` — a **512-bit
logical vector**. Only `array_simd.zig` is 128-bit.

The claim came from a search for `@Vector\([0-9]+`, which **cannot match a named constant** and so could
not find the wide vectors it was used to rule out. This is the same failure this campaign has now hit
three times: spec 51's original hypothesis found a symbol without checking reachability, and spec 47's
first grep excluded the files that would have contradicted it. **A search that cannot express the defect
is not evidence of its absence.**

**More importantly, source width does not determine emitted width.** LLVM legalizes a 512-bit logical
vector however it chooses for the target: it may split it into narrower vector operations, scalarize it
entirely, or select a different sequence altogether — vector `@popCount` is a particular case where the
lowering is not obvious. **Predicting an instruction count from the source width is the same error in a
smaller form.** Only production disassembly is authoritative, and this spec may not restate a width claim
without one.

### 1.2 CRoaring is not scalar on aarch64

The first draft said CRoaring runs scalar on aarch64. **True only for array intersection.** Its bitset
container operations use NEON under `CROARING_USENEON` (`roaring.c:7990`). So the comfortable story —
rawr vectorized against an unvectorized reference on aarch64 — is wrong for bitset container operations.
*(This sentence once called the failing rows "the bitset cluster". `52-02` found the dense fixtures use
**run containers** built by range insertion, so they are not a bitset cluster either.)*

**Architecture claims must be made per cluster and backed by disassembly**, never as one statement about
"CRoaring on ARM".

### 1.3 The array-intersection framing overstated the evidence

Both kernels are 128-bit and both use a 256-entry shuffle-mask table. CRoaring uses `_mm_cmpestrm` **and
`_mm_cmpistrm`**, and its dispatch is AVX2-gated even though the instructions are 128-bit. rawr's
`compareAny` (`array_simd.zig:33`) unrolls eight lane-splat compares and eight ORs.

That is a real difference, but **comparing the two shipped kernels cannot isolate it** — the surrounding
loops differ too. Attribution needs a same-loop alternative arm, or disassembly plus instruction
accounting.

**Spec 15 was parked, not executed.** It establishes that `vpshufb` cannot compact across 128-bit lanes,
which rules out **one** AVX2 compaction strategy. It does not establish that every AVX2 approach is a
dead end, and this spec may not claim that it does.

## 2. The allocator evidence, which reframes the whole target

Most board rows run under **both** allocators (not all — see §4 for the variants that do not pair). The
first draft never cross-referenced them. Doing so splits the failing rows immediately:

| Zen 4 clean-HEAD row | SMP | libc |
| --- | ---: | ---: |
| `toArrayAlloc (1M values)` | **2.914x** | **1.043x** |
| `serialize` | **2.771x** | **0.805x** |

**The two largest gaps are allocator-localized.** Same operation, same code, different result allocator.
That points at SMP allocation or allocator conditioning on this host — **not** at conversion or
serialization code, and not at vector width. The cluster the first draft labelled "unknown mechanism"
has a strong candidate, and it is not a kernel.

### 2.1 The `serialize` movement is open, and its anchor is rawr's own time

Two earlier versions of this section got this wrong in opposite directions. The first claimed spec 28 had
measured the libc row and the contradiction dissolved — false, spec 28 measured Zen 4 SMP. The second then
anchored on spec 28's stated **0.81x** as a production parity ratio — **also unsound**, because the Zen 4
production artifact behind it, `misc/parity-20260728-204017-summary.txt`, **is not retained**, and the
separate `0.802x` figure in that spec comes from the **factorial diagnostic harness**, not the board.
**The historical production parity ratio is unknown.** Today's libc figure of `0.805x` is a coincidence,
and treating a numeric near-match as an identification is the error that produced the first version.

**What is durable is rawr's own absolute production SMP time**, which depends on neither the missing
artifact nor on what CRoaring was doing:

| | rawr SMP `serialize` |
| --- | ---: |
| spec 28 outcome, commit `2ba714a` | **0.824 ms** |
| clean-`b3ab49f` board, 08/28 | **2.004 ms** |

**Part B resolved the movement on 08/29/2026.** In one current WSL2 session, `2ba714a` measured
**2.032 [2.011, 2.324] ms** and current `7d295e0` measured **2.094 [2.063, 2.261] ms** under rawr/SMP.
The historical `0.824 ms` point lies below the complete current-session old-commit range, while the two
current-session commit ranges overlap. The historical movement is therefore **session- and
environment-conditioned**, and later commit/binary changes show no resolved rawr movement in this run.
The row audit passed; both workers used Zig 0.16.0 and the same build protocol. See
[`52-00` §B.4](52-00-host-validation.md#b4-outcome-complete-08292026). The historical production parity
ratio remains unknown because its artifact is still missing.

This does not weaken §2's split. `toArrayAlloc` and `serialize` are still allocator-localized *today*.
But `serialize` additionally has a history in which its SMP time was far lower, so it is not a static
allocator story.

**One row runs the other way and needs its own account:** `bitwiseAnd (array balanced)` is **2.688x under
SMP and 9.138x under libc**. Whatever is happening there, "libc exonerates the code" does not apply.

**A second localization comes free from the board.** Of the two **array-path** intersection rows, only
the balanced case fails. *(An earlier wording said "of four intersection rows, only balanced fails" —
contradicted by the dense row in the same table, which fails at 1.691x. Source inspection during
52-02 also corrected its type: the dense fixture is built by range insertion and uses run containers.)*

| Zen 4 | SMP | libc |
| --- | ---: | ---: |
| `bitwiseAnd (sparse)` | 0.601x | 1.391x |
| `bitwiseAnd (array skewed)` | 0.663x | 0.964x |
| `bitwiseAnd (dense)` | 1.691x | 1.668x |
| `bitwiseAnd (array balanced)` | **2.688x** | **9.138x** |

**Under SMP** rawr is faster on both the sparse and skewed rows. CRoaring uses galloping for the
32-versus-4096 skewed pairs; the sparse row dispatches by each pair's cardinalities and must not be
described as uniformly galloping. The sparse libc figure is 1.391x, so this is an SMP statement,
not a general one. Among these array-path rows the
gap is specific to the **balanced case, where the vector kernel actually runs**; dense AND is a separate
run-container gap.

## 3. Inventory — all 13 Zen 4 SMP rows over the gate

**52-02 update, 10/08/2026:** the [Skylake inventory](../docs/skylake-inventory.md)
completed 910 fresh worker processes at `51d4cde`. Eight of the 13 historical
SMP gaps are present on Skylake; five are not reproduced there. Balanced AND
is **2.037x [1.956, 2.071]** under SMP, clearing the gate for 52-03.
Sequential add is also present, where the historical range verdict was unresolved.
These are host-specific observations, not cross-host changes or explanations.
The full report retains all variants, initial/follow-up ranges and process values.

Clean-`b3ab49f` board, `parity-20260828-134456`.

**These figures are provisional.** `52-00` Part B showed this environment producing a **2.47x different
result for identical code** against a historical run, so an 08/28 measurement is a snapshot of that
session rather than an established inventory. **Part A re-measures every row in its own session**, and no
row may be opened, closed, or planned against on the strength of this table alone.

| row | SMP | libc | classification |
| --- | ---: | ---: | --- |
| `toArrayAlloc (1M values)` | 2.914 | 1.043 | **allocator-localized** — new attribution |
| `serialize` | 2.771 | 0.805 | **allocator-localized today**, but rawr's own SMP time went **0.824 ms → 2.004 ms** with the code unchanged — **open**, see §2.1. Historical parity ratio unknown. |
| `bitwiseAnd (array balanced)` | 2.688 | 9.138 | **new attribution** — balanced vector path, libc worse |
| `lazyOr repair (sparse)` | 1.753 | 1.338 | **previously diagnosed** (38/39); opt-in remedy exists |
| `bitwiseAnd (dense)` | 1.691 | 1.668 | new attribution — run containers from range insertion |
| `clone (dense)` | 1.633 | 1.617 | **previously diagnosed** (27) — analysed residual on M4, open here |
| `addRange (1M)` | 1.414 | 1.526 | new attribution |
| `flip wide range (dense)` | 1.381 | 1.532 | new attribution |
| `bitwiseOr (dense)` | 1.322 | 1.404 | new attribution — run containers from range insertion |
| `lazyOr+repair (pre-adoption baseline)` | 1.293 | 3.927 | **reference variant, not a shipped row** |
| `addMany (sequential 1M)` | 1.220 | 1.160 | new attribution |
| `lazyOr+repair (sparse)` | 1.211 | 1.199 | **previously diagnosed** (39-01); opt-in remedy exists |
| `lazyOr+repair (sparse, descending frees)` | 1.114 | — | **this is the opt-in remedy row** |

**The unexplained set is far smaller than thirteen.** One row is a baseline reference variant, three are
already diagnosed with an opt-in remedy shipped, and one is a documented analysed residual. **Do not
relabel known allocator, clone and repair findings as generic SIMD-width problems** — that is precisely
what the first draft's framing would have done.

`add (sequential 1M)` sits on the gate at 1.097 clean / 1.112 candidate and is listed here only so its
borderline status is on the record.

## 4. Stage 0: establish whether the host is representative

The x86_64 host runs **WSL2**. Spec 36 already returned inconclusive on it. Given §2, the two largest
rows are allocator-shaped, and allocator behaviour is exactly what a different kernel and page-management
path would change.

**Run the canonical board on native Linux x86_64 on the same physical machine.**

**Honest scope of the comparison.** Native boot does **not** change one variable. It preserves the CPU
and changes the kernel, libc and userland, the scheduler, page management, and possibly power and
frequency configuration. It is the *closest available* comparison, not a clean one, and the record must
say so. A cloud instance changes the hardware as well; Windows additionally changes CRoaring's C
toolchain and needs MSYS2 or Git Bash inside the pipeline that produces the numbers. *(This once added
that rawr's Windows support was unverified. [Spec 47](47-portability-matrix.md) has since verified Windows
runtime on x86_64 GNU and MSVC and on aarch64 GNU and MSVC — see `docs/portability.md` — so the remaining
objection is measurement comparability, not support.)*

**Pin the configuration, or the comparison means nothing:**

- source commit, Zig version, optimization mode (`ReleaseFast`), and CPU configuration (`-Dcpu=native`);
- the spec 22 process protocol: fresh process per cell, warmup then timed, **≥5 process medians with full
  ranges**;
- **every existing manifest variant**, with the SMP/libc comparison reported **where both exist**. The
  board does not pair them universally and this spec must not pretend otherwise:
  `lazy-or-repair-descending` is **SMP-only**; the default/non-allocating and arena rows have no SMP/libc
  pair; the pre-adoption rows carry rawr SMP and libc but reference **another row's** CRoaring tuple, so
  their libc ratio is not a like-for-like comparison. A libc descending-free diagnostic, if wanted, is a
  **benchmark-only tuple to be added**, not something the canonical board already contains.
- **CRoaring's dispatch reported per row, by the weaker of the two available methods, and labelled as
  such.** The canonical worker currently reports only the compile-time AVX-512 setting, so `52-00` will
  report `croaring_hardware_support()` once per host and **map each row to its source-gated expected
  path**. That is sufficient here, because the purpose is to confirm the reference did not change branch
  between the two environments. **It is not branch observation and may not be described as one.**
  Instrumented benchmark-only C wrappers that report the branch actually taken — which `51-00` built and
  proved out — belong in Stage 1, where the branch is the thing under study.
- **Binary identity is stated, not assumed.** Both environments are Linux x86_64, so prefer building the
  worker once, copying it across, and recording its SHA-256. If toolchain or glibc differences prevent
  that, record **both** SHA-256 values and report that the binaries differ — the comparison is then "same
  source and build configuration", not "same binary". See `52-00` §A.2.

**Verdict rule, per row, pre-registered:**

| condition | verdict |
| --- | --- |
| `rawr_min / croaring_max > 1.10` | **gap survives** |
| `rawr_max / croaring_min <= 1.10` | **gap closes** |
| otherwise | **inconclusive** — rerun once, then report as inconclusive |

Applied to the **15 unique rows**: all 13 of §3 plus the `bitwiseAnd (sparse)` and `bitwiseAnd (array
skewed)` controls (dense and balanced intersection are already among the 13), **under each allocator
variant that exists for that row**. "Collapse" is not a
verdict; this table is.

**Stage 0 decides what the campaign is about.** If the allocator-localized rows close on native Linux,
those gaps are **environment-conditioned** and the campaign is mostly about kernels. **That is the only
claim the experiment supports.** It cannot isolate WSL2 from the kernel, libc, the scheduler, or page
behaviour, because native boot changes all of them together. "Host artifact" names a cause the design
cannot identify and must not be used.

## 5. What must not regress — named rows, not categories

**Owner constraint: intersection must not regress.** Stated as exact rows, on **both hosts** and under
**each allocator variant that exists for the row**:

- `bitwiseAnd (sparse)`
- `bitwiseAnd (dense)`
- `bitwiseAnd (array balanced)`
- `bitwiseAnd (array skewed)`

`array skewed` and `sparse` matter most here: rawr is currently **faster** than CRoaring on both, so they
are the rows a specialized balanced-path kernel could most easily damage.

**aarch64 is a negative control and must not move.** The risk is not the kernel — per-arch work is
comptime-dispatched and leaves the aarch64 path alone. The risks are the two this campaign has already
been bitten by:

- **Whole-binary layout movement** (spec 28). Every aarch64 comparison uses the **paired exact-HEAD
  protocol** from `51-02`: clean-HEAD and candidate boards in the same session on the same machine.
  Separated ranges across different runs are not evidence of a code effect — that produced a phantom 6.2%
  regression in `51-02` which was then withdrawn.
- **Shared structure changes** (spec 32's Array-header NO-GO). Nothing here may change a container layout
  or shared struct to serve x86_64.

**Gate every host and every row, never an aggregate** — spec 35's dual stop-gate.

## 6. The dispatch fork — settle before any kernel

rawr uses **compile-time** feature detection (`builtin.cpu.features`); CRoaring uses **runtime** dispatch.
Under `-Dcpu=native` the board is fair either way, but **a library distributed for generic x86_64 gets
nothing from a compile-time-only specialized path**.

This is a distribution decision, not a performance one, and it shapes every kernel written afterwards.
*(This once said `_mm_cmpestrm` and `_mm_cmpistrm` sit "above rawr's current `avx + ssse3` floor" and so
raise this fork. **Wrong**: in Zig 0.16's target model `avx` **depends on `sse4_2`** (`std/Target/x86.zig`),
so every target that passes the existing `has_x86_simd` gate already has SSE4.2. Adopting the
string-compare instructions inside that gate widens no requirement and does not, by itself, raise this
fork. Name `sse4_2` in the gate anyway, so the dependency is visible rather than inherited.)*

**The reference's own build is part of this.** `52-00` recorded that the benchmark compiles CRoaring with
**AVX-512 disabled**, on a CPU that reports AVX-512 support. Every x86_64 figure in this campaign is
therefore rawr against **CRoaring-without-AVX-512**, not against an AVX-512-enabled CRoaring build. CPU
support alone does not establish that the enabled build is faster; no such comparison has been measured.
**Either justify the disabled setting on the record or state it as a scope limit on every claim** — a
campaign about x86_64 vectorization cannot leave the reference's vectorization configured by an
unexamined flag.

**Which CRoaring build is the fair reference is now an open scope question.** With a working opt-in path,
the campaign must decide whether the reference is the default-off build it has always used or an
AVX-512-enabled one on a capable CPU, since CRoaring's own dispatch would use those paths where compiled
in. **This is not a question `52-00` Part B answers and it must not be settled by assumption.** Measuring
default-off against enabled on the same host is a candidate experiment for Part A; until it is run,
neither build is established as the faster reference and every x86_64 figure stays scoped to default-off.

Stage 0 also found that the documented `-Dcroaring-avx512=true` path did not compile: the C amalgamation
auto-detected the macro, but translate-c processed rawr's narrow wrapper without seeing that definition.
The build now defines the same explicit `0` or `1` for the C compilation and translate-c. On Zen 4, the
enabled worker builds, reports AVX-512 on, reports AVX2 and AVX-512 runtime support, and completes a real
CRoaring tuple. That establishes a coherent opt-in build path, **not a performance result**; the existing
campaign figures remain scoped to the default-off reference build.

## 7. Out of scope

- **Adding a 32-bit limitation.** rawr ships 32-bit support (spec 40).
- **Any aarch64 kernel change.** aarch64 is **outside this x86_64-focused campaign** and appears only as
  a negative control. It is not claimed to be at parity — the clean board has five SMP rows over the
  gate, which is separate work.
- **Re-deriving the lazy-OR repair rows.** Specs 38 and 39 diagnosed them and shipped an opt-in remedy;
  this campaign records their status rather than reopening them.

## 8. Chunking

- **[`52-00`](52-00-host-validation.md) — Stage 0, host validation.** Two parts. **Part A**: the canonical
  board on native Linux x86_64 *and* WSL2, same machine, same commit, **both measured fresh** — the 08/28
  boards may not be reused, since assuming this environment has not drifted is assuming the answer.
  **Part B**: reconcile the §2.1 `serialize` discrepancy by running `2ba714a` and `HEAD` in the current
  environment. **Part B needs no new hardware and can start immediately.** No production change.
- **[`52-01`](52-01-large-allocation-faults.md) — why SMP loses on single large allocations.** Diagnosis
  only, no hardware beyond the existing x86_64 Linux KVM guest. Takes the two largest rows
  (`serialize`, `toArrayAlloc`), excludes spec 37's many-buffer **ordering** mechanism — both make a
  single allocation — and tests a **route threshold at SMP's pooled size ceiling of 32 KiB** instead,
  where `32769` bytes already takes `PageAllocator.map`. Controls separate *mapping churn* from *fault
  cost* and attempt to **induce the behaviour in glibc** via its allocation tunables. Reproduction only
  explains the measured host; transfer to historical WSL2 figures requires fresh WSL2 evidence.
  **Implemented 10/06/2026**, with results in
  [the diagnosis report](../docs/large-allocation-faults.md). The bare boundary discontinuity resolves
  on both Linux hosts, and glibc induction reproduces release/re-touch cost. This does not isolate
  fault-handler time. Production KVM serialize reproduces the split; KVM toArrayAlloc remains
  unresolved after its retry. Neither aarch64 row exceeds the 10% range gate. WSL2 transfer stays
  unverified. No production change, allocator decision, or board update follows from this diagnosis.
- **[`52-02`](52-02-skylake-inventory.md) — the x86_64 inventory on a quiet bare-metal host.** Full board on
  a Skylake i5 (AVX2, no AVX-512), classifying the 13 Zen 4 rows as **observed on both recorded hosts**,
  **not reproduced on Skylake**, or unresolved, and reporting any Skylake-only gap. CRoaring's spread,
  from separate sequential processes, is a **reference suggesting** whether variance is rawr's — not proof.
  **Measurement only.**
- **[`52-03`](52-03-array-balanced-attribution.md) — attribute the balanced-array AND gap**, gated on
  `52-02` showing the **SMP** gap present. The board's `andCardinality` sibling — a complete bitmap
  operation with no allocator variant — reads 2.192x on Zen 4, which **describes** the gap as roughly 57% on
  the cardinality path and 43% added by AND, without attributing cause. Layer A tests a same-loop
  replacement of `compareAny` using CRoaring's own string-compare scheme; Layer B measures an end-to-end
  residual. **Diagnosis only.**
  **Implemented 10/08/2026** after the final Skylake SMP entry gate passed.
  [The report](../docs/balanced-and-attribution.md) records a resolved 28.1%
  kernel-time reduction for A5, but recovery [43.45%, 52.39%] remains inconclusive
  against the 50% threshold after its allowed retry. No production change or
  SSE4.2 adoption. Cardinality replay still trails CRoaring. Diagnostic Layer B
  differs from the canonical worker's broader setup and binary, so its ratios
  do not update the board or quantitatively decompose the canonical gap.
- **[`52-04`](52-04-string-compare-adoption.md) — adopt the string-compare scheme**, a gated production
  candidate from `52-03`'s resolved 28.1% kernel improvement. ≥50% recovery was **not** established and is
  not claimed. The cardinality kernel is a separate arm held to the same resolved-improvement criterion,
  and the chunk delivers **a decision per kernel** — "neither" is a valid outcome. SMP and `default`
  variants gate; libc gates nothing. Paired exact-HEAD boards on Skylake, Zen 4 and M4.
- **[`52-05`](52-05-full-vector-store.md) — full-vector store**, diagnosis with a stop/go, measured **on top
  of** `52-04` and never bundled with it. Keeps the kernel's `out.len >= min(a.len, b.len)` contract; the
  candidate is a bounds-checked store, tested at the minimum legal capacity inside a guarded buffer.
- **[`52-06`](52-06-dense-run-group.md) — the dense-fixture group**, now the largest resolved x86_64 gap.
  **Two workloads, analysed separately:** five ~1 µs operations on small single-run-container fixtures,
  where per-container fixed work is the hypothesis; and `add-many-sequential`, ~12 ms of single-value
  insertion through the array-to-bitset path. Spec 32's Run header is already shipped here. On Skylake libc
  beats SMP on the five, but rawr still trails with libc on both sides. **Diagnosis only.**

### Integration — parallel work, serialized measurement

`52-04`, `52-06`, `51-03` and `10-21` are independent and may proceed in **separate worktrees** for
diagnosis and harness development. Two rules keep that from corrupting the measurements:

- **Benchmark campaigns run one at a time on each host.** Two campaigns sharing a machine measure each
  other.
- **Production candidates — `52-04` and `51-03` — are measured against a frozen baseline, and a fresh
  combined regression board runs after both are integrated.** Each changes the binary, and spec 28
  established that layout movement from one change moves untouched rows; their individual paired boards do
  not establish that they compose.
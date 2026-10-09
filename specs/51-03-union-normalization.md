<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 51-03: Eager run normalization in array union

Toplevel: [51-array-union-difference-kernels.md](51-array-union-difference-kernels.md).
Gated on: [51-02](51-02-productize-branchy-merge.md) accepted.

**Two candidates, measured separately. One is representation-preserving and may be adopted on
measurement; the other changes representation and needs an owner decision even if it wins.**

## 1. What is left, and where it came from

After `51-02` shipped the branchy merge, `wikileaks-noquotes` OR stands at **1.798x on M4 and 1.998x on
Zen 4**. `51-02`'s consistency table found the post-change residual lining up with `51-00`'s non-scalar
terms, which are dominated by normalization: **+0.224 ms on M4, +0.376 ms on Zen 4**. Of 930 array-array
unions on that corpus, **864 convert to runs**.

That is a cross-run consistency observation, not a measurement of this chunk's candidates. This chunk
measures them.

## 2. Where normalization runs, and where it does not

`arrayToArrayOrRun` is called from **four** places: array union (`container_ops.zig:537`),
`arrayDifferenceRun` (`:1153`), `runDifferenceBitset` (`:1262`) and the generic `bitsetToArrayOrRun`
(`:1540`).

**It is not called by:** array-array difference, array-array XOR, or **in-place array union**
(`arrayUnionArrayInPlace`, `:366`), which returns the array or a bitset and never a run.

**So rawr's normalization policy is already inconsistent.** `a.bitwiseOr(b)` can return run containers
where `a.bitwiseOrInPlace(b)` returns arrays for identical inputs. Callers therefore cannot rely on union
normalizing today. That bears on N2's risk; it is not by itself a reason to adopt anything.

**Scope: the merge path of array union only.** Even inside `arrayUnionArray`, normalization runs only on
the merge path. When combined cardinality exceeds 4,096 the function builds a **bitset**, and if the actual
cardinality falls back to 4,096 or fewer it demotes to an **array through `bitsetToArray` without
normalizing** (`container_ops.zig:514`). **That >4,096 path is preserved exactly by both candidates** and
tested as such. The other three call sites are unchanged, and the audit above is recorded so nobody
assumes they were considered and kept.

**The conversion rule both candidates must respect** (`arrayToArrayOrRun`): convert to runs when
`run_count * 4 < cardinality * 2`.

## 3. Candidates, cheapest first

**N1 — fuse run counting into the merge.** Normalization currently runs a separate `countRunsInArray` pass
over the merged result. The merge already visits every output element, so it can count run transitions as
it writes. **Representation unchanged**: the same results convert to runs, by the same rule. N1 removes
only the second pass.

**Two complications to design for, not discover:**

- **`51-02` made the tails bulk copies.** A counter in the merge body never sees the elements a bulk copy
  writes, so N1 must count runs over the copied tail separately **and across the junction** where the merge
  body hands off to the tail. A run spanning that junction is the case most likely to be miscounted.
- **N1 adds per-element work to the hot loop `51-02` just shipped.** The benefit is removing one pass; the
  cost is a compare and increment per output element in the merge. **The net can be negative**, and the
  board gate in §7 is what decides it, including OR rows where no result converts.

**N1's ceiling may be small, and that is worth knowing in advance.** `51-00` established that the
normalization term is **scan plus conversion plus conversion allocation** — with 864 of 930 converting, much
of it may be the conversion itself, which N1 does not touch. N1 recovers only the scan share.

**N2 — no eager normalization in array union.** Return the merged array, as CRoaring does and as rawr's own
array difference, XOR and in-place union already do. **Representation changes**: results that convert
today would stay arrays. `51-00`'s **B3 arm already measured this** — merge and allocate, skip
`arrayToArrayOrRun` — so N2's ceiling is known as `B1 − B3`.

## 4. Correctness

- **N1 must produce byte-identical serialized output to HEAD on every corpus.** It claims no representation
  change, so this is the falsifiable test of that claim: run all three spec 50 corpora through OR under both
  builds and compare serialized bytes. **Any difference fails N1**, regardless of timing.
- **N1 needs permanent tests for the logic it adds** — the corpora exercise realistic shapes but not the
  edges. In the test suite:
  - empty and single-element results;
  - **duplicates across the two inputs**, which the merge collapses;
  - values **0 and 65,535**;
  - **runs spanning the merge-body / tail junction**, from each side's tail;
  - the **conversion threshold**: inputs where `run_count * 4` **equals** `cardinality * 2`, and the
    nearest realizable cases on either side, **±2**. *(An earlier draft asked for ±1. Both expressions are
    always even, so a difference of 1 cannot occur.)*
  - **seeded randomized inputs**, asserting N1's fused count equals the existing `countRunsInArray` result
    on every case;
  - the **>4,096 path** unchanged: combined cardinality above 4,096 still builds a bitset, and still demotes
    to an un-normalized array when the actual cardinality is 4,096 or fewer.
- N2 changes container types by design. Its correctness is **semantic equality** — identical values and
  cardinality per result — plus the existing differential suites.
- Both: existing unit, differential and interop suites green.

## 5. Measurement

- **The spec 50 real-data harness**, all three corpora, OR and the other rows it carries.
- **`51-00`'s Layer B rig** for B1 against N1 and N2 on `wikileaks-noquotes`.
- **Paired exact-HEAD canonical boards**, clean-HEAD and candidate in one session per host.
- Hosts: **M4** (where OR is 1.798x) and **Skylake** (quiet x86_64). Zen 4 optional.
- `52-03` §4.1's lifecycle: fresh processes, ≥5, 3 warmup / 21 timed, validation and accounting after
  timing or in separate processes.

## 6. N2's representation trade — measured, then decided

N2 can win on OR timing and still be the wrong change. Measure what it moves **outside** the OR row, on a
**defined downstream workload** so the trade does not depend on whatever an implementation happens to pick.

**The workload.** On each spec 50 corpus, in its pinned bytewise order, for each consecutive triple
`(x_i, x_{i+1}, x_{i+2})`:

- build **`R_i = x_i ∪ x_{i+1}`** under the candidate, **outside timing**;
- time **`R_i ∪ x_{i+2}`** and, separately, **`R_i ∩ x_{i+2}`**, each result **freed inside timing**,
  matching the board's convention.

That gives each candidate's union results a realistic consumer. Then report, per corpus:

- **serialized size**, summed over every `R_i`, in the portable format;
- **memory footprint**, summed container bytes over every `R_i`;
- **the two downstream timings** above, per candidate;
- **the full canonical board**.

**Audit the documentation and API.** If `API.md`, the README or any test promises that union returns
run-normalized containers, N2 breaks that promise and the audit must say so. Given §2, a promise would
already be false for the in-place path.

**One fact to record, not to argue from — scoped to this path:** for **array-array unions on the merge
path**, N2 would make rawr's output container type match CRoaring's, which also returns an array there
until `runOptimize`. That makes serialized output **closer** to CRoaring's for those containers. It says
nothing about union generally — the bitset path and the other operations keep their own behaviour on both
sides.

**N2 is not adopted on measurement alone.** Its results go to the owner as a trade: OR time recovered
against serialized size, memory and downstream cost.

## 7. Gates

**N1 is adopted** if `wikileaks-noquotes` OR improves with **non-overlapping clean-HEAD and candidate
ranges** on M4 and on Skylake, serialized output is **byte-identical** on every corpus, and the paired
board holds the 5% gate with moved untouched rows explained by instruction identity.

**N2 is reported**, with §6's trade measured, and **adopted only on owner decision**.

## Acceptance

- §2 audit of all four call sites and the non-normalizing paths recorded; scope limited to the **merge
  path** of array union; **the >4,096 path preserved exactly**.
- **N1 implemented and measured**, counting runs over the bulk-copied tail and across the junction, with
  **byte-identical serialized output on all three corpora**.
- **N1's permanent tests** in the suite: empty, single, duplicates, 0 and 65,535, junction-spanning runs,
  the equality and ±2 threshold cases, seeded randomized equality against `countRunsInArray`, and the unchanged
  >4,096 path.
- **N2 measured** in the `51-00` rig and on the real-data harness, with §6's **defined downstream workload**
  — `R_i` built outside timing, `R_i ∪ x_{i+2}` and `R_i ∩ x_{i+2}` timed with teardown inside — and
  serialized size and memory summed over every `R_i`.
- The CRoaring representation fact **scoped to the array-array merge path**.
- Documentation and API audit stated, including any promise N2 would break.
- §5 lifecycle, paired exact-HEAD boards on M4 and Skylake.
- N1 adopted or rejected under §7, **including OR rows where nothing converts**; **N2 handed to the owner,
  not adopted here**.

## Estimate

**M** — N1 is a small change to the merge. N2's downstream and size measurements are the work.

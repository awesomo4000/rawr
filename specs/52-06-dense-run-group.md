<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-06: The dense-fixture group on x86_64

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).

**Diagnosis only. No production change.** This is now the largest resolved x86_64 gap.

## 1. The rows — two different workloads, not one

`52-02` found these rows **observed on both recorded hosts**. Skylake, ms per manifest operation:

| row | rawr SMP | rawr libc | CRoaring | SMP ratio | libc ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense-and` | 0.000721 | 0.000620 | 0.000381 | 1.895x | 1.628x |
| `dense-or` | 0.001341 | 0.001095 | 0.000811 | 1.654x | 1.35x |
| `add-range` | 0.001594 | 0.001307 | 0.000922 | 1.728x | 1.417x |
| `clone` | 0.000863 | 0.000683 | 0.000471 | 1.832x | 1.449x |
| `flip` | 0.001491 | 0.001223 | 0.000888 | 1.680x | 1.378x |
| `add-many-sequential` | **11.894** | 11.956 | 7.881 | 1.509x | 1.517x |

**`add-many-sequential` is a different workload and is analysed separately in §4.** It inserts a million
values one by one through the **array-to-bitset** path and runs in about **12 ms**, four orders of magnitude
above the others. An earlier draft grouped it with the rest under a run-container fixed-cost hypothesis it
cannot inherit, and excluded bitset work from scope. **Both were wrong.**

**The other five share small dense fixtures.** `dense_a = addRange(0, 499_999)` occupies keys 0–7, **eight
containers**; `dense_b = addRange(250_000, 749_999)` occupies keys 3–11, **nine containers**. **Five keys
match** (3–7). So AND performs five container intersections and drops three plus four unmatched
containers; OR performs five container unions and **clones the seven unmatched containers**. `add-range`
builds sixteen containers over 1M values. An earlier draft said eight matched operations; it is five.

These operations run in **roughly one microsecond**, which makes a **per-container fixed-work** explanation
plausible — traversal, dispatch, two allocations per result container, header initialisation, assembly and
teardown. **A hypothesis, not a conclusion.** Report each row's actual container counts and types from the
run.

## 2. What is already known, and must not be re-proposed

- **Spec 32's compact Run header is already shipped on every architecture.** On aarch64 it closed this
  group — `clone` 1.788x → 0.672x, dense AND 1.587x → 0.845x — by moving the header from SMP's 32-byte to
  its 16-byte class. **On x86_64 the rows remain behind with that change in place**, so the header size
  class is not the remaining lever.
- **The allocator is a component on Skylake, but not the whole gap.** An earlier draft cited Zen 4 — dense
  AND 1.691x SMP against 1.668x libc — to say the allocator was not involved. **Skylake contradicts that
  generalisation**: libc is materially better than SMP on all five dense-fixture rows. But with libc on both
  sides, rawr still trails by **1.35–1.63x**, so the allocator explains part and not all of it.
- **Spec 27:** direct-capacity `clone` regressed despite fewer allocations, and exact pre-sizing has
  repeatedly lost. Not to be reprised without new evidence.

## 3. The five dense-fixture rows

### 3.1 Allocation accounting

Per operation, both sides, **in a separate accounting process**: allocation and free counts, bytes
requested and bytes used. From source, each rawr run container costs **two** allocations — `create` for the
header, `alloc` for the runs array — and **`clone` allocates the runs array at `capacity`, not `n_runs`**
(`run_container.zig:67`). Recorded facts, not causes; `52-03` found array-path counts equal on both sides.

### 3.2 `clone` — the anchor probe

`clone` has no kernel: traverse, allocate, copy one run per container. Arms:

| arm | runs | timed | outside timing |
| --- | --- | --- | --- |
| **K1** | rawr `clone`, as the board runs it | clone and its teardown | fixture build |
| **K2** | CRoaring `roaring_bitmap_copy`, as the board runs it | copy and `roaring_bitmap_free` | fixture build |
| **K3** | rawr, **every allocation done before warmup** — the result's top-level key and container arrays and each container's header and runs array, at the sizes K1 would request | traversal and copy into that storage | all allocation; storage reused across iterations and **pre-touched** before warmup |
| **K4** | rawr, **allocation and initialisation only** — the same top-level arrays and containers created, headers initialised to K1's values, **no runs copied** | creation and teardown | fixture build |

**Validate K1, K2 and K3 output digests match**, after timing or in a separate process. **K4 has no
comparable output**; validate its allocation counts against K1's instead.

**K1 − K3 and K1 − K4 are residuals, reported under those names.** Removing allocation also changes
residency and reuse, as `52-03` §4 established for `B − A`. Neither isolates a cost on its own; read them
against K2.

### 3.3 Dense AND and OR, layered

`51-00`'s Layer A/Layer B pattern at container granularity, **for both implementations**:

| arm | runs |
| --- | --- |
| **LA-rawr** | the five matched container operations into preallocated, pre-touched result containers, through the §3.3.1 adaptation |
| **LA-CR** | CRoaring's internal run-container AND or OR over the same five pairs into preallocated results, through a benchmark-only wrapper as `51-00` did for its array kernels |
| **LB-rawr**, **LB-CR** | the full bitmap operation, teardown inside timing, as the board runs it |

**OR's Layer B includes cloning the seven unmatched containers**, which Layer A does not replay. State that
explicitly, and report clone counts.

### 3.3.1 The allocation-free rawr replay must follow the shipped branches

**Shipped `runIntersectRun` and `runUnionRun` allocate their results internally**, so "into preallocated
results" needs an explicit mechanism. Use a **benchmark-only adaptation** of each that takes caller-provided
result storage and is otherwise the shipped function: the same branches, in the same order, the same loop
body.

**This is not a detail here, because the shipped branches are not a merge.** `runUnionRun` returns a clone
of any full-run operand without merging (`container_ops.zig:636-638`), and **every matched OR pair in this
fixture has a full-run operand** — keys 4–6 are full on both sides, key 3 is full in A and key 7 full in B.
So **all five matched OR operations take the identity-clone branch**, and rawr's dense OR produces
**twelve clones and no merges**. A replay that ran a generic run merge would measure work production never
does. `runIntersectRun` has no such shortcut and does merge.

**Require correspondence and verify it:**

- the adaptation takes **the same branch as the shipped function on every pair**, recorded per pair;
- its output is **digest-identical** to the shipped function's;
- the timed region performs **zero allocations**, verified by counting, not assumed.

Report **the branch each matched pair took on each side** — CRoaring included — since a shortcut taken on
one side only would dominate the comparison. **That rawr's OR is entirely clones is a reason to read it
against §3.2's `clone` arms**, as a hypothesis rather than a finding.

`LB − LA` per side is an **end-to-end-minus-replay residual**, never construction.

### 3.4 `flip` and `add-range`

Accounting per §3.1, plus a build-path breakdown: container creations, growth reallocations and
conversions. They construct rather than combine, so they get no layered arms.

## 4. `add-many-sequential`, separately

**About 12 ms for a million single-value insertions through the array-to-bitset path.** That is
per-element insertion and conversion work, not small-container fixed cost. Report:

- the **container-type trajectory** — at what cardinality each container converts from array to bitset;
- **conversion counts and growth reallocations** per container, both sides;
- per-element time on each side, as `total ÷ 1,000,000` for reading only.

Notably, **SMP and libc read the same here** (1.509x and 1.517x), unlike the dense-fixture rows. That
argues against an allocator explanation for this row specifically, which is a further reason not to group
it with them.

## 5. Measurement

`52-03` §4.1's lifecycle, with one change: **batching is per row, not inherited.** The dense-fixture rows
run in about a microsecond, so `52-03`'s batch would leave them poorly resolved. **Calibrate a batch count
per row in disposable processes** so each timed iteration exceeds 1 ms, and **pass the fixed count into
fresh measurement workers** — calibrating inside a worker would precondition the allocator, as `52-01`
found. Record the count per row.

Otherwise: one fresh process per arm, ≥5 processes, 3 warmup / 21 timed, fixtures outside timing,
validation and accounting after timing or in separate processes, rawr and CRoaring **interleaved** in any
designated set.

**Hosts:** Skylake primary. Zen 4 optional. **M4 is a negative control** — the group is at parity there,
so a decomposition that also flags M4 has found something other than the x86_64 gap.

## 6. Reading the results

Per row, classify **descriptively** as *per-container fixed work dominates*, *payload or per-element work
dominates*, *mixed*, or **unresolved** when the residuals do not distinguish them. Cite the residuals that
support each call. **Do not attribute across rows without per-row evidence** — `clone` pointing at the
per-container path is a reason to check the others, not a finding about them.

## 7. Out of scope

- Any production change; a fix gets its own chunk with `52-04`'s board gates.
- Re-proposing the Run header size class, allocator replacement, or exact pre-sizing.

## Acceptance

- **`add-many-sequential` analysed separately per §4**, with container-type trajectory, conversion and
  growth counts on both sides.
- Container counts and types per row **reported from the run**, confirming 8 and 9 containers with 5
  matched for the dense fixtures.
- §3.1 accounting for the five dense-fixture rows on both sides, in a separate process.
- §3.2 `clone` arms **K1–K4 as tabulated**, K1–K3 digests validated, K4 validated by allocation count,
  residuals reported **under their names** and read against K2.
- §3.3 Layer A and B **for both implementations**; OR's unmatched clones counted; **the branch each matched
  pair took reported per side**; `LB − LA` reported as a residual.
- §3.3.1 rawr replay through a **benchmark-only adaptation of the shipped functions**, taking **the same
  branch as production on every pair** — the identity clone for all five OR pairs — with digest-identical
  output and **zero timed allocations verified by count**.
- §3.4 build-path breakdown for `flip` and `add-range`.
- §5 lifecycle with **per-row batch counts calibrated in disposable processes**.
- §6 descriptive classification per row **including an unresolved outcome**; no cross-row attribution.
- No production change.

## Estimate

**M** — six rows in two groups. `clone`'s arms and CRoaring's Layer A wrapper are the new work.

<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-06: The dense run-container group on x86_64

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).

**Diagnosis only. No production change.** This is now the largest resolved x86_64 gap.

## 1. The group

`52-02` found six rows **observed on both recorded hosts**, all with tight Skylake ranges:

| row | Skylake | what it does (from `bench_croaring.zig`) |
| --- | ---: | --- |
| `dense-and` | 1.895x | `dense_a ∩ dense_b` |
| `clone` | 1.832x | `dense_a.clone()` |
| `add-range` | 1.728x | new bitmap, `addRange(0, 999_999)` |
| `flip` | 1.680x | `dense_a.flip(100_000, 650_000)` |
| `dense-or` | 1.654x | `dense_a ∪ dense_b` |
| `add-many-sequential` | 1.509x | new bitmap, `addMany` over 0–999,999 |

**The dense fixtures are small.** `dense_a = addRange(0, 499_999)` and `dense_b = addRange(250_000,
749_999)` give **about eight containers each, each holding a single run**. The two constructors build
about **sixteen** containers over 1M values. The board times these whole operations in **hundreds of
nanoseconds**.

**So this group is unlikely to be kernel-throughput-bound.** With one run per container there is almost no
payload to process; the time goes on per-container fixed work — traversal, dispatch, two allocations per
result container, header initialisation, bitmap-level assembly and teardown. **That is the hypothesis this
chunk tests, not a conclusion.** Report each row's actual container count, container type and run count
from the run, since `add-many-sequential` in particular may not end as run containers.

## 2. What is already known, and must not be re-proposed

- **Spec 32's compact Run header is already shipped on every architecture.** It shrank the header from 24
  to 16 bytes, moving it from SMP's 32-byte class to its 16-byte class, and on aarch64 that closed this same
  group — `clone` 1.788x → 0.672x, dense AND 1.587x → 0.845x. **On x86_64 the rows remain behind with that
  change in place**, so the header-size-class lever is spent here. Whatever is left is something else.
- **Not the allocator choice.** On the Zen 4 board, dense AND is **1.691x under SMP and 1.668x under
  libc** — and with libc on both sides the comparison is like-for-like and still 1.67x.
- **Spec 27:** direct-capacity `clone` regressed despite fewer allocations, and exact pre-sizing has
  repeatedly lost. Not to be reprised without new evidence.

## 3. Questions, cheapest first

**3.1 Allocation accounting for all six rows, both sides.** Allocation and free counts, and bytes requested
versus bytes used, **per operation**, in a separate accounting process. From source: each rawr run
container costs **two** allocations (`create` for the header, `alloc` for the runs array), and **`clone`
allocates the runs array at `capacity`, not `n_runs`** (`run_container.zig:67`). Those are recorded facts,
not causes — `52-03` found array-path counts equal on both sides at 362, so equal counts here would be
unsurprising and informative.

**3.2 `clone` as the anchor probe.** It has no kernel at all: traverse, allocate, copy one run per
container. **If `clone` is 1.8x behind, the shared per-container path is behind**, and the other rows are
likely to share it. Decompose it with arms that each remove one thing:

| arm | runs |
| --- | --- |
| **K1** | rawr `clone` as shipped |
| **K2** | CRoaring `roaring_bitmap_copy` |
| **K3** | rawr, headers and runs arrays **preallocated**, timing only traversal and copy |
| **K4** | rawr, allocation only — create and free the same containers with no copy |

**These isolate nothing on their own** — removing allocation also changes residency, as `52-03` §4
established for `B − A`. Report K1 − K3 and K1 − K4 as **residuals under those names**, and read them
against K2.

**3.3 Dense AND and OR, layered.** `51-00`'s Layer A/Layer B pattern at container granularity: Layer A
replays the eight matched container operations into preallocated results; Layer B is the full bitmap
operation. **`B − A` is an end-to-end-minus-replay residual, not construction**, per `52-03` §4.

**3.4 `flip`, `add-range` and `add-many-sequential`** get accounting from §3.1 plus a build-path breakdown —
container creations, growth reallocations, and conversions — rather than layered arms, since they construct
rather than combine.

## 4. Measurement

`52-03` §4.1's lifecycle, unchanged: one fresh process per arm, ≥5 processes, 3 warmup / 21 timed,
**whole-operation units**, fixtures built outside timing, preallocated outputs pre-touched once before
warmup, and **validation and accounting after timing or in separate processes**. Interleave rawr and
CRoaring processes in any designated set.

**Hosts:** Skylake is primary — quiet, and these gaps are resolved there. Zen 4 is optional. **M4 is a
negative control**, since the group is at parity there; a decomposition that also flags M4 has found
something other than the x86_64 gap.

## 5. Reading the results

Per row, classify **descriptively** as *per-container fixed work dominates*, *payload work dominates*, or
*mixed*, citing the residuals that support it. **Do not attribute across rows without per-row evidence** —
`clone` pointing at the per-container path is a reason to check the others, not a finding about them.

## 6. Out of scope

- Any production change; a fix gets its own chunk with `52-04`'s board gates.
- Re-proposing the Run header size class, allocator replacement, or exact pre-sizing (§2).
- Bitset-container work — **these fixtures are run containers**, which `52-02` established.

## Acceptance

- Per-row container count, type and run count **reported from the run**.
- §3.1 accounting for all six rows on both sides, in a separate process: allocations, frees, bytes
  requested and bytes used.
- §3.2 `clone` arms K1–K4, with residuals reported **under their names** and read against K2.
- §3.3 Layer A/B for dense AND and OR, `B − A` reported as a residual.
- §3.4 build-path breakdown for `flip`, `add-range` and `add-many-sequential`.
- §4 lifecycle; Skylake primary; M4 as negative control.
- §5 per-row descriptive classification, **no cross-row attribution without per-row evidence**.
- No production change.

## Estimate

**M** — six rows, but the fixtures are tiny and the rig exists. `clone`'s four arms are the core.

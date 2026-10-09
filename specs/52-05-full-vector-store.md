<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-05: Full-vector store in the x86_64 array intersect

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).
Gated on: [52-04](52-04-string-compare-adoption.md) resolved — adopted or rejected.

**Diagnosis, with a stop/go.** A GO authorizes a production chunk modelled on `52-04`; this chunk changes
no production code.

## 1. The lead

`52-03` found rawr's write kernel — shipped and A5 alike — issuing a **runtime-length `memcpy` per nonempty
match block**: shuffle into a scratch vector, then `@memcpy(out[count..][0..matched], scratch[0..matched])`
(`array_simd.zig:92`). That is **23,040 calls per replay** on the balanced fixture, 128 per pair. CRoaring
instead **stores the whole packed vector** at the output position and advances by the match count, letting
the next store overwrite the excess.

**This is a lead, not a cause.** Nothing has measured what those calls cost.

## 2. Sequencing — never bundled with `52-04`

Both chunks edit `intersectWriteSimd`. **Measure this on top of whatever `52-04` concluded**: against the
string-compare kernel if it was adopted, against the shipped kernel if not, and state which. Measuring both
changes together would leave neither attributable.

## 3. Slack is a correctness precondition first

A full 16-byte store at `out[count]` writes up to **7 `u16` past the final result**. CRoaring depends on
output slack for exactly this, which is why `52-03` §3.1 had to give it some.

**The contract this chunk keeps.** The kernel asserts `out.len >= @min(a.len, b.len)` (`array_simd.zig`,
`array_kernels.zig`). **That minimum legal capacity is not changed here.** An earlier draft tested an
output exactly as long as the result, which violates the contract whenever the intersection is partial.
Under the existing contract, slack past the final store is **`out.len − count`, which can be anywhere from
0 to 7 elements or more** depending on how many inputs matched and where the last store lands:

- **identical inputs** fill `min(a.len, b.len)` exactly, leaving **zero** slack;
- rawr's own dispatch test (`array_kernels.zig:370`) runs at the minimum legal capacity of 6 with a
  3-element result. **It does not exercise the store at all**: both inputs are shorter than one 8-lane
  vector, so it runs only the scalar tail. An earlier draft cited it as a test that would catch an
  unguarded full store. **It would pass with that defect present.** It stays as a compatibility test, not
  as an overrun control.

**Two arms, measured in this order:**

| arm | design | slack requirement |
| --- | --- | --- |
| **F1** | **bounds-checked full store** — full 16-byte store while `count + 8 <= out.len`, exact copy otherwise | **none beyond the existing contract**; works at the minimum legal capacity |
| **F2** | **unguarded full store** | **its own requirement: `out.len >= @min(a.len, b.len) + 8`**, which the harness must provide and which production does not guarantee |

**F1 is the candidate. F2 is a comparison arm**, not a performance ceiling — an earlier draft called it an
upper bound. Extra capacity can change layout and size class, and allocation sits **outside** Layer A's
timing, so F2's Layer A figure says nothing about what raising production capacity would cost. **Any
conclusion about allocation effects needs its own measurement**, in a separate arm that allocates the
larger capacity inside timing.

**The loop is shared with NEON.** `intersectWriteSimd` serves both paths, and the per-block copy is in that
shared loop. **Implement F1 and F2 for the x86 instantiation only**, by the same comptime mechanism `52-04`
§2 specifies, so NEON compiles to what it does today.

**Aliasing audit.** A full store past `count` would clobber unread input if the output aliased an input.
**Today no production caller aliases** — `bitwiseAndInPlace` routes through `containerIntersection` into a
scratch-allocated container, and the only production caller is `arrayIntersectArray`. **Record that audit.**
**Put a disjointness assertion in the F1 and F2 candidate kernels** — not in production, since this chunk
changes no production code. If §6 is a GO, the production chunk adds it there, of the kind `51-02` added
to union and difference.

## 4. Correctness

The permanent oracle corpus from `52-04` §4, plus the cases this design specifically endangers — all **at
the minimum legal capacity**, `min(a.len, b.len)`, unless stated:

- **identical inputs**, so the result fills capacity exactly and slack is zero;
- **every reachable overrun distance.** A nonempty full-width store writes 8 lanes starting at `count`, and
  overruns when `count + 8 > out.len` with at least one match — so `count` ranges over
  **`out.len − 7` through `out.len − 1`**. Construct a case for each. *(An earlier draft said "0 through 7
  elements before `out.len`". A nonempty store starting **at** `out.len` is not a reachable state, since
  `count` cannot exceed the result.)*
- **repeated use of one input vector** across several stores — one side's vector matched against several
  vectors of the other — so the store path fires repeatedly from the same input lanes;
- the existing dispatch test at `array_kernels.zig:370`, unchanged and passing, **as a compatibility test
  only**;
- **for F2 only**, the same cases at `min(a.len, b.len) + 8`, its own declared capacity.

**A seeded control proving the guard is load-bearing, on a case that actually enters SIMD.** Take an
8-element A matched across **two** B vectors so the first block emits 3 matches and the second emits 5. The
second full store starts at index 3 and writes indices 3–10, **overrunning an 8-element output** at the
minimum legal capacity. **Remove F1's bounds check and show the guarded-buffer assertion fires**; restore
it and show it passes. Without that control, a guarded-buffer check that never saw an overrun is not
evidence it would.

**Compare only initialized elements**, and **run every case inside a larger guarded buffer, asserting that
nothing past `out.len` was written.** An out-of-bounds write that lands in unread memory would otherwise
pass silently.

## 5. Measurement

`52-03`'s Layer A rig and its §4.1 lifecycle, unchanged: fresh process per arm, 3 warmup / 21 timed, ≥5
processes, whole-operation units, outputs pre-touched once, validation and accounting **after timing or in
separate processes**, correctness preflight in its own process.

**Arms: the `52-04` baseline kernel, F1, F2, and CRoaring's A2**, from one designated interleaved set.

**Hosts.** **Skylake is primary**: quiet, and the gap is resolved there. **Zen 4 is secondary**, measured
when available. **M4 is not measured** — the change is x86_64-only by construction — but the NEON path's
identity is checked by disassembly.
Recovery of the remaining kernel gap, `(base − F1) / (base − A2)`, uses `52-03` §3.2's interval form, sign
tables and wording — **it classifies the replacement, not the mechanism**, so a loss does not clear the
copy as a cost.

**Count the calls.** Report the number of variable-length copies per replay for every arm, so a timing
change can be read against the count it removed.

## 6. Stop/go

- **GO** for a production chunk if **F1 shows a resolved improvement on Skylake** — non-overlapping ranges
  — **and no resolved regression on Zen 4** where Zen 4 was measured, with the §4 corpus passing including
  the guarded-buffer check.
- **Conflicting hosts:** a resolved improvement on Skylake with a **resolved regression on Zen 4 is a
  STOP**, reported as host-conditioned. If Zen 4 was not measured, a GO is **Skylake-scoped** and the
  production chunk must measure Zen 4 before adoption.
- **STOP** if F1 shows no resolved improvement on Skylake. **F2 winning alone is not a GO**: its result
  depends on extra capacity whose cost this chunk does not measure.

## 7. Out of scope

- Any production change. A GO starts a separate chunk with `52-04`'s board gates and protected rows.
- Changing `ArrayContainer` capacity in production, which F2 only simulates.

## Acceptance

- Measured on top of `52-04`'s outcome, with the baseline kernel stated.
- **The existing `out.len >= @min(a.len, b.len)` contract kept**; F1 needs no more; **F2's own
  `+ 8` requirement stated and supplied** by the harness.
- **F1 and F2 implemented for the x86 instantiation only**; NEON identity confirmed by disassembly.
- F2 described as a **comparison arm, not a ceiling**; no conclusion about allocation effects without an
  arm that allocates inside timing.
- **Aliasing audit recorded**; **disjointness assertion in the candidate kernels, not production**.
- §4 corpus passing **at the minimum legal capacity** — identical inputs, **every reachable overrun distance
  with `count` from `out.len − 7` to `out.len − 1`**, repeated single-vector stores, and the existing
  dispatch test as **compatibility only** — plus F2's cases at its own capacity, with **the guarded-buffer
  check** throughout.
- **The seeded SIMD overrun control**: F1 with its bounds check removed makes the guarded-buffer assertion
  fire on the 3-then-5 case; restored, it passes.
- §5 lifecycle; one designated interleaved set of base, F1, F2 and A2; Skylake primary, Zen 4 secondary;
  recovery classifying the replacement; variable-length copy counts per arm.
- §6 stop/go stated **including the conflicting-host rule**; no production change.

## Estimate

**S** — one kernel variant and one sizing variant in an existing rig. The guarded-buffer correctness work
is most of it.

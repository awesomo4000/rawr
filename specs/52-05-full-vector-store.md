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
output slack for exactly this, which is why `52-03` §3.1 had to give it some. rawr guarantees none:

- `arrayIntersectArray` sizes results at `@min(a.cardinality, b.cardinality)`. The balanced fixture
  happens to leave slack (2,048 slots for 1,024 results), but **identical inputs fill the buffer exactly**.
- **rawr's own dispatch test passes an output of exactly `a.len`** (`array_kernels.zig:370`). An unguarded
  full store would write out of bounds in the existing suite.

**Two designs, measured in this order:**

| arm | design | cost |
| --- | --- | --- |
| **F1** | **bounds-checked full store** — full 16-byte store while `count + 8 <= out.len`, exact copy otherwise | no allocation change; one compare per block |
| **F2** | **guaranteed slack** — result capacity raised by 8 and the store left unguarded | changes allocation sizing, which is where spec 27's pre-sizing losses lived |

**F1 is the candidate; F2 is an upper bound.** F2 alters bytes requested and possibly size class, so a win
there cannot be read as a kernel result — report it as the ceiling F1 is measured against, not as a design
proposal.

**Aliasing audit.** A full store past `count` would clobber unread input if the output aliased an input:
with a shared buffer, `out[count..count + 8]` can reach past the read cursor. **Today no production caller
aliases** — `bitwiseAndInPlace` routes through `containerIntersection` into a scratch-allocated container,
and the only production caller is `arrayIntersectArray`. **Record that audit, and add a disjointness
assertion to the kernel** of the kind `51-02` added to union and difference, so a future aliasing caller
fails in Debug and ReleaseSafe rather than corrupting data.

## 4. Correctness

The permanent oracle corpus from `52-04` §4, plus the cases this design specifically endangers:

- **output length exactly equal to the result** — the zero-slack case;
- **output length equal to the result plus 1 through 7** — every partial-slack boundary;
- the existing exact-size dispatch test, unchanged and passing.

**Compare only initialized elements**, and additionally **assert the bytes after `out.len` are untouched**
by running each case inside a larger guarded buffer. An out-of-bounds write that happens to land in
unread memory would otherwise pass silently.

## 5. Measurement

`52-03`'s Layer A rig and its §4.1 lifecycle, unchanged: fresh process per arm, 3 warmup / 21 timed, ≥5
processes, whole-operation units, outputs pre-touched once, validation and accounting **after timing or in
separate processes**, correctness preflight in its own process.

**Arms: the `52-04` baseline kernel, F1, F2, and CRoaring's A2**, from one designated interleaved set.
Recovery of the remaining kernel gap, `(base − F1) / (base − A2)`, uses `52-03` §3.2's interval form, sign
tables and wording — **it classifies the replacement, not the mechanism**, so a loss does not clear the
copy as a cost.

**Count the calls.** Report the number of variable-length copies per replay for every arm, so a timing
change can be read against the count it removed.

## 6. Stop/go

- **GO** for a production chunk if **F1 shows a resolved improvement** over the baseline — non-overlapping
  ranges — and the §4 corpus passes including the guarded-buffer check.
- **STOP** if F1 shows no resolved improvement. F2 winning alone is **not** a GO: it would mean the gain
  needs an allocation change, which belongs to a separate decision gated on the board.

## 7. Out of scope

- Any production change. A GO starts a separate chunk with `52-04`'s board gates and protected rows.
- Changing `ArrayContainer` capacity in production, which F2 only simulates.

## Acceptance

- Measured on top of `52-04`'s outcome, with the baseline kernel stated.
- **F1 and F2 both measured**, F2 reported only as a ceiling.
- **Aliasing audit recorded** and a **disjointness assertion added** to the kernel.
- §4 corpus passing, **including zero-slack and every partial-slack length**, the existing exact-size test,
  and **the guarded-buffer check that nothing past `out.len` was written**.
- §5 lifecycle; one designated interleaved set of base, F1, F2 and A2; recovery classifying the
  replacement; variable-length copy counts per arm.
- §6 stop/go stated; no production change.

## Estimate

**S** — one kernel variant and one sizing variant in an existing rig. The guarded-buffer correctness work
is most of it.

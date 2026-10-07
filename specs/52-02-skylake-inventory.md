<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-02: The x86_64 inventory on a quiet bare-metal host

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).

**Measurement only. No production change.**

## 1. Why this comes before any attribution

Every x86_64 gap in spec 52 comes from **one WSL2 session on 08/28**, and toplevel §3 already marks that
inventory provisional. `52-01` §6 established the rule this chunk applies to the whole board: **reproduce
on the measured host before explaining anything.**

A second x86_64 host is now available that is **bare metal, quiet, and microarchitecturally different**:
an Intel Core i5-6300U (Skylake, 2 cores / 4 threads), AVX2 and SSE4.2, **no AVX-512**. Which Zen 4 gaps
reproduce on it is itself the information wanted:

- **x86_64-general** — present on Skylake and on the Zen 4 board. Worth attributing.
- **Zen 4- or WSL2-specific** — absent on Skylake. Points at AVX-512 codegen or the environment rather
  than at rawr's algorithms.
- **Previously unresolvable** — the dense-bitset rows sit at 1.2–1.7x, exactly the range the KVM guest
  could not resolve with ~30% range widths.

**This chunk sorts the rows. It explains none of them.**

## 2. The host and its recorded conditions

Already qualified on four rows (sparse AND, balanced-array AND, `toArrayAlloc`, `serialize`): 11 of 12
tuples under 1.8% spread, including the rawr/libc controls. **Re-record the conditions in this chunk's
artifact**, since a qualification from another run does not travel with these numbers:

- CPU model, kernel, glibc, Zig version, source commit;
- **turbo disabled, `performance` governor, the observed fixed frequency, temperatures, and any throttle
  or SMI events** during the run;
- **affinity-controlled, not kernel-isolated** — the pinned core and its offline SMT sibling;
- THP policy;
- **ASLR left on, deliberately.** The board runs a fresh process per cell to sample across memory
  layouts, and spec 37 showed SMP's cost depends on the addresses it returns. Disabling ASLR would make
  ranges look tighter while making them less true.

**These conditions make it a measurement instrument, not a model of any user.** Absolute times at a fixed
2.4 GHz with turbo off are not representative of a deployed machine. Ratios are computed within one run
and remain valid; absolute numbers are context only.

## 3. What to run

The **full canonical board** at one pinned commit, spec 22 protocol: fresh process per cell, 3 warmup /
21 timed, **≥5 process medians with full ranges**. **Every existing manifest variant**, with SMP/libc
compared **where both exist** — the same manifest constraints as `52-00` §A.2 apply: some rows are
SMP-only, some have no pair, and the pre-adoption rows reference another row's CRoaring tuple.

**CRoaring dispatch** reported as `croaring_hardware_support()` plus a source mapping per row, **labelled
a source mapping and not branch observation**, as in `52-00`.

## 4. Verdicts

**Per row, per existing allocator variant**, using `52-00` §A.4's range rule rather than a new one:

| condition | verdict |
| --- | --- |
| `rawr_min / croaring_max > 1.10` | **gap present** |
| `rawr_max / croaring_min <= 1.10` | **gap absent** |
| otherwise | **unresolved** — rerun once, then report as unresolved |

**Then classify each of the 13 Zen 4 rows** against its Skylake verdict: *reproduces*, *absent on
Skylake*, or *unresolved*.

**And report every row that fails on Skylake but not on the Zen 4 board.** Checking only the 13 known
rows would leave a Skylake-only gap invisible, and that would be a finding in its own right.

## 5. Variance — the in-run control

**Report CRoaring's spread beside rawr's on every row**, as `(max − min) / median`. CRoaring runs in the
same process, on the same host, at the same time, so **where CRoaring is tight and rawr is not, the
variance belongs to rawr's code path, not to the host**. That separation is the main thing a quiet host
can do that a noisy one cannot.

**Pre-registered flag:** a row is flagged when **rawr's spread exceeds 3% and exceeds twice CRoaring's
spread on the same row**. Balanced-array AND already meets it in qualification (8.82% against 1.75%).

**For every flagged row, rerun that row alone at ≥15 fresh processes** and report all per-process
values. Five values cannot distinguish a bimodal distribution — some processes fast, some slow, which
would mean layout luck in spec 37's sense — from uniform scatter, and that distinction is what tells
`52-03` where to look.

## 6. Kernel-only siblings

The board already carries `andCardinality (array balanced)` and `andCardinality (array skewed)`, which run
the intersect kernel **without building a result**. **Report each beside its `bitwiseAnd` sibling** and
state, per row, the within-run difference between them. On the Zen 4 board those pairs read 2.192x
against 2.688x for balanced, which is the basis for `52-03`'s decomposition — Skylake must show whether
that shape holds.

## 7. What this chunk may not conclude

- **A Skylake inventory, nothing more.** A row absent on Skylake is **not** refuted on Zen 4, and a row
  present on Skylake does **not** confirm the Zen 4 magnitude. Different microarchitecture, no AVX-512,
  and rawr's own `@Vector(VEC_SIZE, u64)` codegen differs between the two.
- **No difference of ratios across hosts**, and no cross-run arithmetic.
- **No claim about what users experience.** Quiet conditions are for precision.
- **No attribution.** Flagged variance and sibling differences are reported, not explained.

## Acceptance

- Host conditions recorded in this chunk's artifact per §2, including affinity rather than isolation and
  **ASLR on**.
- Full canonical board at one pinned commit, every existing manifest variant, SMP/libc compared where
  both exist; CRoaring dispatch reported as a labelled source mapping.
- §4 range verdict per row per existing variant, each of the 13 Zen 4 rows classified, and **every
  Skylake-only failing row reported**.
- **CRoaring spread reported beside rawr spread on every row**; §5 flag applied as pre-registered; every
  flagged row rerun at **≥15 processes with all per-process values reported**.
- `andCardinality` siblings reported beside their `bitwiseAnd` rows per §6.
- No cross-host ratio differences; no attribution; no production change.
- Existing suites plus `check-32`, `check-docs`, `check-package`, `check-portability` green.

## Estimate

**S** — the existing board on a qualified host, plus one targeted rerun per flagged row.

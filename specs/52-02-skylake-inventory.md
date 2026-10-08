<!-- SPDX-License-Identifier: MPL-2.0 -->

# Spec 52-02: The x86_64 inventory on a quiet bare-metal host

Toplevel: [52-x86-64-parity.md](52-x86-64-parity.md).

**Measurement only. No production change.**

## Implementation outcome, 10/08/2026

Complete. [Report](../docs/skylake-inventory.md) and
[per-process data](../docs/skylake-inventory-results.json) accompany the controller
`scripts/run-skylake-inventory.py`. The canonical worker and library are unchanged.

- Pinned source `51d4cde`, Zig 0.16.0, native Skylake ReleaseFast, CRoaring AVX-512
  off. Runtime support reports AVX2 on. All 42 rows, 104 tuples: 520 initial
  processes plus 390 interleaved follow-up processes over nine rows, 910 total.
- All final verdicts use the specified range rule. Eight of the historical 13
  Zen 4 SMP gaps are observed on both recorded hosts; five are not reproduced on
  Skylake. No cross-host ratio subtraction or causal attribution is made.
- Sequential add is additionally gap-present under SMP and libc; both historical
  range verdicts were unresolved, not absent. No historically gap-absent variant
  becomes gap-present. Final `to-array` and `rank` default rows remain unresolved.
- **Balanced AND SMP is 2.037x [1.956, 2.071], gap present.** Its rawr spread is
  2.84%, reference 2.94%; neither variant triggers a follow-up. This is its final
  dataset under the rule, and **52-03 is unblocked**.
- CPU 3 stayed at 2400 MHz over 1587 telemetry samples, 36-52 C, zero SMIs and
  zero thermal throttles. Before/after settings match: performance governor,
  turbo off, sibling offline, ASLR enabled, THP madvise. Affinity only, not isolation.
- Initial and follow-up datasets are retained separately, including every process
  value and every existing variant. Cardinality sibling arithmetic is descriptive
  and uses the initial dataset for both members, without mixing follow-up samples.
- Source mapping covers every row and is labelled as non-observational. It also
  corrects two umbrella labels: dense-range fixtures contain runs, not bitsets;
  sparse AND is not uniformly galloping.
- Normal build, Debug and ReleaseSafe unit suites, ReleaseSafe interop and
  differential suites, `check-32`, `check-docs`, `check-package`, and all 18
  `check-portability` cells passed on an independent Linux validation host.
  Controller boundary/malformed-result tests and a full-manifest synthetic
  follow-up test passed. Logs are in `misc/skylake-52-02-validation/`.

## 1. Why this comes before any attribution

Every x86_64 gap in spec 52 comes from **one WSL2 session on 08/28**, and toplevel §3 already marks that
inventory provisional. `52-01` §6 established the rule this chunk applies to the whole board: **reproduce
on the measured host before explaining anything.**

A second x86_64 host is now available that is **bare metal, quiet, and microarchitecturally different**:
an Intel Core i5-6300U (Skylake, 2 cores / 4 threads), AVX2 and SSE4.2, **no AVX-512**. Which Zen 4 gaps
reproduce on it is itself the information wanted:

- **Observed on both recorded hosts** — present on Skylake and on the Zen 4 board. Worth attributing.
- **Not reproduced on Skylake** — absent here. This does **not** make it Zen 4- or WSL2-specific, and it
  does not rule out algorithmic behaviour that is conditioned by microarchitecture. It says the gap was
  not observed on this host.

*(An earlier draft used "x86_64-general" and "Zen 4/WSL2-specific". Neither is supportable from one quiet
host compared against one historical, provisional board.)*
- **Previously unresolvable** — the dense-range rows sit at 1.2–1.7x, exactly the range the KVM guest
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

**Then classify each of the 13 Zen 4 rows** against its Skylake verdict: *observed on both recorded
hosts*, *not reproduced on Skylake*, or *unresolved*.

**And report every row that fails on Skylake but not on the Zen 4 board.** Checking only the 13 known
rows would leave a Skylake-only gap invisible, and that would be a finding in its own right.

## 5. Variance — the in-run control

**Report CRoaring's spread beside rawr's on every row**, as `(max − min) / median`.

**CRoaring is a reference, not a simultaneous control.** An earlier draft said it runs "in the same
process, at the same time". **Wrong** — the canonical protocol runs each tuple in its own fresh process,
sequentially. So when CRoaring is tight and rawr is not, that **suggests** the variance belongs to rawr's
code path, but host drift between the two sets of processes is not excluded. It is a hypothesis to
carry, not a conclusion.

**Pre-registered flag:** a row is flagged when **rawr's spread exceeds 3% and exceeds twice CRoaring's
spread on the same row**. Balanced-array AND already meets it in qualification (8.82% against 1.75%).

### 5.1 One follow-up rule for both flagged and unresolved rows

`§4` allows one retry for an unresolved verdict, and the flag above calls for more processes. **They are
one follow-up, not two**, so a row that is both unresolved and flagged is rerun once:

- **≥15 fresh processes per tuple**, rerunning **both the rawr and the CRoaring tuples**, under **every
  existing allocator variant** for that row;
- **rawr and CRoaring processes interleaved** — alternating, not one block then the other — so host drift
  over the follow-up lands on both sides rather than masquerading as a difference between them;
- **the follow-up dataset determines that row's final verdict**, and **the initial results are preserved
  and reported alongside it**. Neither run may be chosen for being tighter.

**Report all per-process values for the follow-up.** Five values cannot distinguish bimodal from uniform
scatter. **Bimodality, if seen, is a hypothesis about layout sensitivity in spec 37's sense — not proof
of it**; other causes of two process populations exist and none is excluded here.

## 6. Cardinality siblings

The board carries `andCardinality (array balanced)` and `andCardinality (array skewed)`. They build no
result container, but they are **complete bitmap operations** — top-level key traversal, dispatch and the
cardinality kernel — **not kernel-only**, and their allocator variant is **`default`, not SMP**. An earlier
draft called them kernel-only.

**Report each beside its `bitwiseAnd` sibling** with the within-run difference, labelled as **descriptive**.
On the Zen 4 board those pairs read 2.192x against 2.688x for balanced; Skylake shows whether that shape
holds. It motivates `52-03` and attributes nothing.

## 7. What this chunk may not conclude

- **A Skylake inventory, nothing more.** A row absent on Skylake is **not** refuted on Zen 4, and a row
  present on Skylake does **not** confirm the Zen 4 magnitude. Different microarchitecture, no AVX-512,
  and rawr's own `@Vector(VEC_SIZE, u64)` codegen differs between the two.
- **No difference of ratios across hosts**, and no cross-run arithmetic.
- **No claim about what users experience.** Quiet conditions are for precision.
- **No attribution.** Flagged variance and sibling differences are reported, not explained.
- **No host-specificity claim** from a row being absent here, per §1.

## Acceptance

- Host conditions recorded in this chunk's artifact per §2, including affinity rather than isolation and
  **ASLR on**.
- Full canonical board at one pinned commit, every existing manifest variant, SMP/libc compared where
  both exist; CRoaring dispatch reported as a labelled source mapping.
- §4 range verdict per row per existing variant; each of the 13 Zen 4 rows classified as **observed on
  both recorded hosts**, **not reproduced on Skylake**, or unresolved; **every Skylake-only failing row
  reported**.
- **CRoaring spread reported beside rawr spread on every row**, described as a sequential reference rather
  than a simultaneous control; §5 flag applied as pre-registered.
- **One §5.1 follow-up per flagged or unresolved row**: ≥15 processes per tuple, rawr and CRoaring
  **interleaved**, every existing allocator variant, follow-up deciding the verdict, **initial results
  preserved**, all per-process values reported, and bimodality stated as a hypothesis.
- `andCardinality` siblings reported beside their `bitwiseAnd` rows per §6, labelled descriptive and
  **not kernel-only**.
- No cross-host ratio differences; no attribution; no production change.
- Existing suites plus `check-32`, `check-docs`, `check-package`, `check-portability` green.

## Verification record — implemented, reviewed, ACCEPTED

**The classification, from `docs/skylake-inventory.md`:**

| observed on both recorded hosts | Skylake | not reproduced on Skylake | Skylake |
| --- | ---: | --- | ---: |
| `array-balanced-and` | 2.037x | `serialize` | 0.934x |
| `dense-and` | 1.895x | `lazy-or-repair-only` | 0.935x |
| `clone` | 1.832x | `lazy-or-repair-baseline` | 0.929x |
| `add-range` | 1.728x | `lazy-or-repair` | 0.949x |
| `flip` | 1.680x | `lazy-or-repair-descending` | 0.958x |
| `dense-or` | 1.654x | | |
| `to-array-alloc` | 1.597x | | |
| `add-many-sequential` | 1.509x | | |

None of the 13 is unresolved here. `add (sequential)` is additionally gap-present; its historical
verdicts were unresolved, not absent.

**What the inventory says, stated at the strength it supports:**

- **The largest resolved x86_64 gap is the dense-fixture group** — `dense-and`, `clone`, `add-range`,
  `flip`, `dense-or`, `add-many-sequential`, six rows at 1.5–1.9x with tight ranges. **These fixtures use
  run containers built by range insertion, not bitsets**, which this chunk established and which corrects
  how spec 52 had been describing them. On aarch64 the same rows were closed by spec 32's compact Run
  header. That is a pointer, not an explanation.
- **`serialize` is not reproduced while `to-array-alloc` is**, although `52-01` traced both to the same SMP
  re-touch behaviour. That does not contradict `52-01` — the penalty is additive and its share of each
  row's work differs by host — but it is a data point any later explanation of either row must accommodate.
- **All four lazy-OR repair rows are not reproduced**, with rawr ahead on Skylake.

**One retraction this run forces.** Qualification had shown balanced-AND rawr spread at **8.82%** against
CRoaring's 1.75%, and that figure was used — in review discussion and in `52-03` §5 — as the best example of
a quiet host separating rawr's own variance from the host's. **In the full run it was 2.84% against
2.94%** and triggered no follow-up. The qualification figure did not recur. §5's insistence that such
readings are hypotheses rather than findings is what kept that from reaching a spec as a conclusion.

**Process held:** initial and follow-up datasets retained separately with every per-process value, the
cardinality arithmetic drawn from one dataset, the source mapping labelled non-observational, and host
conditions re-recorded with ASLR on.

## Estimate

**S** — the existing board on a qualified host, plus one targeted rerun per flagged row.

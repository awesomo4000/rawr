# 60: Remaining query gaps against CRoaring

## Goal and baseline

Continue on 12/26/2026 from `c0cd150` plus the accepted spec 59 compact-bulk
insertion change and tests. Preserve all unrelated working-tree changes.
Freeze this baseline before experimentation; do not compare new candidates
against the pre-bulk source or combine unqualified improvements.

## Independent lanes

1. WikiLeaks pairwise OR: investigate conversion and allocation costs after
   the failed fused-count experiment. Prefer representation-preserving changes
   to the existing conversion, with exact output-byte and ownership checks.
2. X86 balanced-array intersection: rebase the retained string-write plus
   portable scalar-rank alignment candidate on the accepted bulk baseline.
   Measure its target and rank tradeoff afresh, then qualify the full operation
   board and real datasets if the focused screen passes.
3. Total union: attribute the US Census and Census1881 deficits in `orMany`.
   Count actual container paths and allocations before selecting one bounded
   algorithm or allocation change. Raw pairwise OR and total union are distinct
   workloads; do not transfer attribution between them.

## Protocol and limits

Use isolated source snapshots and one owner per physical timing machine.
Keep private infrastructure and raw evidence under ignored `misc/`. Use
canonical fixtures, batches, three warmups, 21 timed samples, and five fresh
interleaved processes. Inspect load before and after; do not build during timing.
Preserve all samples, source hashes, prior failures, and known tradeoffs.

Protocol clarification: the existing real-data worker uses one warmup and
seven timed cycles, unlike the operation board's three/21. For initiative 60,
change only those two constants in each isolated real-data harness to three/21,
identically for baseline, candidate and C. Keep fixtures, batching, validation
and output semantics unchanged, and record harness hashes. Historical real-data
results retain their original one/seven protocol; no retrospective claim of
three/21 is made. The shared production harness is unchanged in this initiative.

One designated confirmation per new regression flag, with a stated additional
noise check only when evidence warrants it. Diagnose computation and placement
separately; no arbitrary padding or alignment sweeps. No normalization-policy
change or intentional memory/representation trade in the OR lane.

Candidates need meaningful correctness oracles, allocation-failure coverage
where ownership changes, CRoaring interoperability, relevant real data, and
cross-platform protection before adoption. A combined candidate needs its own
qualification. Keep the existing 5% broad-board investigation threshold,
reporting smaller resolved costs rather than describing them as free.
No automatic commit, release, tag, or publication.

Qualification scheduling: first retain independent correctness and focused
measurements for each candidate. If multiple lanes pass, compose their frozen
changes and validate/measure that exact combined source before running broad
boards. This replaces redundant standalone broad boards, not the combined
regression gate. Individual failures and resolved costs remain visible; no
assumption that separately measured timings transfer to the combined binary.

## Completion

- [x] Conversion/allocation candidate evaluated or precise limit recorded.
- [x] X86 intersection candidate qualified or remaining costs recorded.
- [x] Total-union attribution and bounded experiment completed.
- [x] Qualified changes integrated and final validation recorded.

## Initial qualification outcome on 12/26/2026

Three isolated improvements were retained: vector run emission, compact
multi-union source collection, and x86 string-based write intersection.
Correctness and focused target measurements were promising; their composition
did not yet qualify for adoption. The original three-way combination and
portable two-way combination retain separate failures, documented in 60-04
and 60-05. The portable pair passes ARM Linux, but confirms US Census AND
+18.35% on x86 Linux and Census1881 OR +12.40% on Windows.

The one fixed XOR entry-alignment experiment in 60-06 clears its local M4
confirmation flags, with overlapping ranges. At that checkpoint it had not
been tested on other platforms and could not resolve their blockers by
inference. No candidate had been copied into production; the accepted
initiative 59 bulk-insertion changes remained intact.

This led to the investigations in 60-07 through 60-10: the tiny-array AND path
on Linux and Census OR on Windows, with mechanism attribution before further
changes. Static identity
and address movement alone do not establish causation or justify ignoring a
measured regression. Preserve all frozen candidates and failed qualifications.

## Adopted follow-through on 12/26/2026

Deferring top-level allocation until an AND result is nonempty resolves the
Linux deficit. Outlining the successful array-to-run ownership transition
removes conversion setup from nonconverting array unions and resolves the
Windows deficit. The exact composition with both portable union improvements
and the fixed XOR alignment passes all four real-data/focused platform guards,
full macOS and Windows boards, 18 portability targets, and native BSD checks.

Integrated this composition and its tests. Final working-tree validation passes
522 tests plus package, interoperability, differential and 32-bit checks.
Measured smaller costs remain in 60-10; the original failed sources remain
failed, rather than being cleared retroactively. The string-based balanced-AND
candidate remains isolated for separate follow-up. No commit or release.

## Commit authorization

The user subsequently authorized committing the validated portable improvements
and accepted initiative 59 bulk insertion as a separate baseline. Include their
tests, changelog and qualification specs. Exclude the rejected string-based
intersection candidate and unrelated working-tree experiments. This step does
not publish a release or create a tag.

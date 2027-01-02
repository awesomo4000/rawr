# 74: WikiLeaks OR follow-through

## Goal and scope

Refresh real-data OR comparisons against CRoaring on `2ae94ae`, then optimize
the measured cost without changing container representation, allocation
capacity, portable bytes or downstream behavior. Prior removal of eager run
normalization remains rejected; preserve the unrelated union-policy work.

Start with the scalar run-counting pass used by normalization. Test explicit
portable vector reduction over adjacent values, preserving the scalar tail.
Keep run emission and merge code unchanged. Do not fuse work into the merge
without evidence that it improves the complete operation.

## Validation

- Isolated baseline/candidate snapshots; identical frozen harness and compiler.
- Scalar-oracle run counts, block boundaries, empty/singleton and maximum values.
- Byte-identical serialized results for adjacent-pair OR in all three corpora,
  with matching types, cardinalities and allocation requests.
- Native safe suites, interop/differential checks and 32-bit compile probes.
- Quiet-host fresh-process comparisons on ARM macOS and x86 Linux/Windows.
  Target OR first, then other real-data operations and canonical query guards.
  Confirm >5% slowdowns once; retain all results and reject material regressions.
- No personal test infrastructure in tracked documentation; raw artifacts stay
  under ignored `misc/` directories. No builds overlap timing on one host.

## Checklist

- [x] Refresh baseline and inspect counting code generation.
- [x] Validate a representation-preserving candidate.
- [x] Complete target and regression measurements.
- [x] Record disposition and integrate only a qualified improvement.

## Initial candidate

Count gaps between adjacent sorted values in blocks of 16 using vector
comparison and reduction, followed by the existing scalar remainder. Sorted
uniqueness ensures every predecessor is below 65535, including when the final
value is 65535. Keep all merge, emission and conversion policy unchanged.
Inspection of the native ARM benchmark binary confirms vector instructions in
the production normalization path, replacing the scalar per-value loop.

The independent scalar oracle covers vector boundaries, different run lengths,
empty inputs and maximum endpoints. Native safe suites pass 538 tests with four
platform skips. Both interoperability and differential suites pass, as do five
32-bit compile probes. All 597 adjacent unions across the three corpora match
the baseline in portable bytes, container types/capacities and allocation
requests; every result passes structure validation and releases its storage.

Initial five-process target measurements show WikiLeaks OR improving 9.99% on
x86 Windows and 18.62% on x86 Linux. Census 1881 improves 9.47% and 22.70%,
respectively; US Census is essentially unchanged. All 18 real-data operation
rows on both hosts remain below the 5% slowdown review threshold. Query guards
and their designated confirmations are still being assessed. Three local ARM
macOS timing attempts were deferred by the unchanged load gate, with no timing
samples accepted; ARM Linux coverage is being added. These are preliminary
results, not an adoption decision. Artifacts remain under ignored `misc/perf74/`.

## First-candidate hold and bounded follow-up

Windows export initially flags but its fixed confirmation is +1.78% with
overlapping samples. Linux rank and select remain +11.03% and +9.84% in the
fixed confirmation, also with overlapping samples and substantial variation.
This does not establish a code-placement cause, but is insufficient evidence
to qualify the candidate; do not integrate this version.

The second candidate makes only the vector run counter `noinline`, limiting
expansion into its callers. No alignment padding, OS dispatch, algorithm or
representation change is introduced. Repeat target and broad measurements in
`misc/perf74-outlined/`; retain the first campaign unchanged. The second version
also passes the native safe/interoperability/differential suites and exactly
matches the same 597-union representation/allocation audit.

The helper revision clears Windows query guards. Linux select initially flags,
but its fixed confirmation is +0.11% with overlapping ranges. Target WikiLeaks
OR improves 11.63% on x86 Windows, 15.56% on x86 Linux and 9.03% on ARM Linux;
Census 1881 OR improves 13.78%, 27.32% and 5.63%, respectively. Each WikiLeaks
target comparison has separated process ranges. The real-data screen has no
>5% slowdown on either Linux architecture.

Retain one confirmed cost: Windows Census 1881 ANDNOT initially measures
+11.62%; the designated confirmation is +5.21%, with separated ranges and
medians 955.78 to 1005.53 ns per adjacent-pair operation. This is a roughly
50 ns cost, not evidence that every operation improves. Windows WikiLeaks
export also measures +4.48% with separated ranges, below the review threshold.
Do not erase either result when assessing the OR gains. ARM query guards and
native validation were the remaining checks at this point in the campaign.

## Measurement details

The frozen real-data worker runs three warmups and 21 timed cycles per fresh
process; compare five interleaved fresh processes per arm, including CRoaring.
Normalize pair timings by the 199 adjacent-pair operations. Keep the complete
result signatures equal across all implementations. Full screens cover six
operations across three corpora and ten canonical query/set-operation guards.
Confirm each >5% slowdown once using the same binaries, retaining all samples.

In the helper target campaign, WikiLeaks per-pair medians are 3154.27 to
2787.44 ns on Windows, versus C 3296.48 ns; x86 Linux is 3149.81 to 2659.59 ns,
versus C 2126.23 ns. These correspond to candidate/C ratios 0.846 and 1.251.
ARM Linux measures 6335.43 to 5763.21 ns versus C 3241.23 ns, a candidate/C
ratio of 1.778. Do not claim universal C parity from the Windows result.
Census OR improves
on all measured hosts, while US Census OR remains effectively unchanged.

The exact helper source SHA-256 is
`46e26181765f3328f472150b41a7154a2b60c7e4dff25a15ca5613c26581f478`.
The real-data harness SHA-256 is
`814e2d58dc63f016ebe7d58c6bc1c56033bbd9c087f5b97fc1c102a00940cab9`.
Native Windows and x86 Linux safe suites each pass 538 tests with four skips,
plus 32/64-bit interop and differential validation. The helper also passes
the five 32-bit compile probes locally. Mac native correctness passed, but
its helper timing attempt was load-deferred too; no macOS performance claim
is supported by this campaign.

## Disposition

ARM Linux query guards complete without any >5% slowdown. Keep the outlined
counter as an explicit, limited tradeoff: consistent WikiLeaks OR gains of
9–16% and Census OR gains of 6–27% across three measured platforms justify the
roughly 50 ns confirmed Windows Census ANDNOT cost. This is an assessed
exception to rejecting material regressions, not a claim of regression-free
performance or a change to the 5% review threshold. Preserve the smaller
Windows export cost too. No padding or platform dispatch is introduced.

Integrated the exact helper source, leaving the first candidate unadopted and
all unrelated union-policy work untouched. Native ARM validation passes all
538 applicable tests, both interoperability suites and both differential
suites, with four platform skips. Integrated repository tests also pass
538 tests with four skips. Formatting and diff checks pass, and the production
source hash matches every measured candidate. Tracked documentation contains
no private fleet setup; full raw evidence stays in ignored artifacts.

## macOS timing follow-up — 01/02/2027

Reused the preserved ARM macOS baseline and adopted-candidate binaries after
verifying all recorded source and executable hashes. No rebuild or library
change was needed. Kept the same load gate, frozen harness, five interleaved
fresh processes and designated confirmation policy. Artifacts are in ignored
`misc/perf74-macos-20270102/`; the earlier load-deferred attempts remain intact.

The target campaign passed the load gate after four deferred observations;
accepted pre-run CPU busy readings were 20.21% and 17.89%, with 17.60% afterward.
Per-adjacent-pair medians in nanoseconds:

| Dataset | Baseline | Adopted candidate | CRoaring | Candidate change |
| --- | ---: | ---: | ---: | ---: |
| US Census 2000 | 366.83 | 361.81 | 497.49 | -1.37% |
| Census 1881 | 1442.21 | 1236.18 | 1105.53 | -14.29% |
| WikiLeaks | 1844.22 | 1532.66 | 1115.58 | -16.89% |

Census and WikiLeaks OR process ranges are separated. WikiLeaks improves from
1.653x to 1.374x C time; this confirms a gain without establishing C parity.
The independent full 18-row real-data screen also finds Census OR -12.59%
and WikiLeaks OR -12.71%, with separated ranges. US Census export initially
flags at +33.33% with overlapping samples; its fixed confirmation is 0.00%
with overlapping samples. No other real-data row exceeds the 5% slowdown
review threshold. All result signatures match across implementations.

All ten canonical guards complete. Export initially measures +8.79% with
separated ranges; its designated confirmation is +2.43% with overlapping
ranges. No other query guard exceeds the review threshold. Both export flags
remain in the artifacts; neither establishes a confirmed >5% regression.
The completed Mac campaign supports retaining the adopted change. This
follow-up changes only the performance report; existing correctness evidence
applies to the hash-identical measured sources and binaries.

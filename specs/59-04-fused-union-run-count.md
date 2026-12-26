# 59-04: Representation-preserving union run counting

Baseline `c0cd150`; follow spec 51-03 N1. Work in isolated snapshots only.

First refresh the matched-array WikiLeaks OR attribution on a quiet native
x86 host. Compare the production merge plus normalization against an otherwise
identical diagnostic that receives the correct run count precomputed outside
timing. The latter retains conversion allocations, run construction and result
teardown, removing only the run-count scan. Validate precomputed counts and
serialized output outside timing. This is attribution, not a deployable change.

If the saved scan is material and resolved in five fresh interleaved processes,
implement one fused-count merge candidate. Preserve bulk-copy tails, count the
tail and its junction correctly, retain the exact conversion inequality and
the >4096 path. Add boundary, duplicate, junction, threshold and randomized
oracle tests; compare all real-data OR serialized bytes with baseline.

Screen all three real-data OR corpora and protected operations under the normal
3-warmup/21-timed, five-process protocol. No full board or integration until the
screen qualifies. Preserve negative outcomes and all prior N2 failures. No
normalization removal, new size threshold or memory trade is part of N1.

## Initial attribution

On native Linux x86, all 930 matched WikiLeaks array pairs passed an independent
65,536-value membership and run-count oracle. Diagnostic results serialize to
exactly the production bytes, including container representation. Conversion
allocation and array-before-run destruction order match in both timing arms.

Five fresh interleaved processes, fixed CPU affinity, 3 warmups and 21 timed
samples (16 traversals per sample) produced:

| Matched-array work | Median | Process range |
| --- | ---: | ---: |
| Merge, count scan, conversion, teardown | 1.046485 ms | 1.045178–1.049742 ms |
| Merge, supplied count, conversion, teardown | 0.996911 ms | 0.995772–0.997470 ms |

The resolved saving is 4.74%, or 49.574 microseconds across 930 pairs. This is an
idealized ceiling for removing the scan in this diagnostic, before adding
fused-count bookkeeping. It is not an observed production improvement or a
whole-bitmap OR result; it also cannot rule out compiler-context effects between
the two specialized diagnostic functions.

The one candidate counts transitions during the merge and separately in the
unmerged bulk-copy tail. The screen is pair-OR on all three corpora, followed
by sparse-OR, dense-OR, skewed intersection cardinality and rank-many protected
rows. Each uses five fresh interleaved baseline/candidate/C processes with the
canonical worker protocol. A losing OR target stops this candidate; no threshold
or alternate implementation search is authorized within N1.

## Outcome: rejected

The isolated implementation passed safe unit tests (260 passed, 2 skipped),
including permanent candidate tests for empty inputs, duplicates, 0/65535,
tail junctions, conversion thresholds, the >4096 branch, and 128 deterministic
randomized cases. All 597 adjacent pair-OR results across the three pinned
corpora serialize byte for byte identically to the exact baseline.

The canonical three-corpus screen completed 45 fresh workers, interleaving
baseline, candidate and C five times. Digests, corpus fingerprints and source
cardinalities matched. Native CPU flags and the existing disabled C AVX-512
policy were retained. Times below are microseconds per bitmap pair:

Protocol correction discovered during initiative 60: this historical real-data
worker used 1 warmup and 7 timed samples, despite the intended 3/21 protocol
stated above. The custom scan-attribution harness really did use 3/21. Preserve
the rejection results under their actual protocol; do not pool them with new
initiative 60 measurements using the strengthened 3/21 real-data worker.

| Dataset | Baseline median [range] | Fused median [range] | Change | C median |
| --- | ---: | ---: | ---: | ---: |
| US Census 2000 | 1.6227 [1.6214, 1.6250] | 1.6237 [1.6065, 1.6835] | +0.06% | 1.6896 |
| Census 1881 | 3.8800 [3.7294, 4.0910] | 3.8172 [3.5839, 3.8905] | −1.62% | 6.4226 |
| WikiLeaks | 7.0526 [6.8764, 7.1827] | 8.0764 [7.7621, 10.1226] | +14.52% | 3.3410 |

WikiLeaks is a clear loss: even the candidate's best process is slower than the
baseline's worst. One candidate outlier widens its range but does not determine
the rejection. The small apparent Census gain is unresolved. The saved scan
does not translate into a useful gain with this fused merge implementation;
the experiment does not isolate bookkeeping from compiler-context costs.

Per the stopping rule, protected rows, a full board, other architectures and
further variants were not run. No shared production source changed and no
candidate is proposed for adoption. Existing failed N2 evidence remains valid.

Validation commands in the isolated trees:

```sh
zig build test -Doptimize=safe --summary all
zig build bench-realdata bench-parity-worker -Dcpu=native -j2
```

- [x] Refresh scan-removal attribution with independent oracles.
- [x] Implement and test one representation-preserving fused candidate.
- [x] Compare all three corpora's OR serialization bytes.
- [x] Complete the five-process canonical OR screen.
- [x] Reject the failed target and stop without variant selection.
- [ ] Protected/full-board qualification: deliberately not reached.

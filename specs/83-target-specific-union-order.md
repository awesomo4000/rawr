# 83: Revisit shorter-first union on selected targets

Baseline: `cec3b3f`. Test the outlined shorter-first scalar union merge from
initiative 79 on macOS/AArch64 and Windows/x86-64, on top of their newly adopted
bounded scratch construction. Linux and unmeasured targets retain their current
merge. This is one combined candidate, not a layout or padding sweep.

At both allocating array union merge sites (scratch and heap), select the
shorter input first, swapping ties, in a shared non-inlined helper. Leave the
generic scalar writer, bitset path, normalization thresholds, allocation
requests, final capacities and cardinality cache policy unchanged. Keep OS and
architecture policy distinct from the existing scratch policy so either can
qualify independently in future.

## Validation and acceptance

Use isolated trees under ignored `misc/perf83/`. Compare with the actual shipped
target-specific baseline, not pre-82 binaries. Run safe tests and 32/64-bit
bitmap interoperability. Measure 18 real-data rows, ten query guards and
downstream operations with existing quiet gates and five interleaved processes.
Confirm material regressions on the affected target; do not veto another
target for those results. Check separate SMP/libc consumers when promising.
Verify exact output bytes/representation/capacities if adopted. Preserve Linux
machine code and cross-target compilation when integrating. No private fleet
details in tracked documentation.

- [x] Implement and validate isolated candidate.
- [x] Measure independently on macOS and Windows.
- [x] Record target-specific disposition; neither arm qualifies.

## Results: reject both arms independently

Native safe tests and 32/64-bit bitmap interoperability pass on both targets.
All results compare with the shipped scratch-path baseline, `cec3b3f`.

Mac Census OR improves 16.59% with separated ranges, and WikiLeaks OR improves
7.43% with overlap. However, confirmed Census ANDNOT slows 19.17% and WikiLeaks
ANDNOT slows 13.92%, both with separated ranges. The export guard also remains
5.98% slower on confirmation, with overlapping ranges. Reject the Mac arm.
The tiny US Census AND flag clears on confirmation. Downstream build and OR
improvements do not override the confirmed ANDNOT penalties.

Windows Census OR improves 17.36% and WikiLeaks OR 3.74%, both with separated
ranges. All 18 real-data rows and ten query guards have no slowdown above 5%.
However, downstream Census AND slows 10.62% initially and 8.55% on confirmation,
with separated confirmation ranges. US Census downstream AND slows 9.45%
initially and 9.72% on confirmation, with overlap. Reject the Windows arm too.
Retained-memory checks pass; these are timing penalties, not representation
changes or established causal attribution to code placement.

No runtime code or changelog changes are adopted. Mac and Windows retain their
initiative-82 scratch path. Linux was never selected for this experiment.
Preserve source trees, binary identities, raw timings and confirmations under
ignored `misc/perf83/`. The local Windows-only policy edit was prepared after
initial OR results but was not built or timed after downstream rejection;
`both-target-candidate/` retains the measured Mac candidate, and the remote
Windows source archive retains its measured two-target policy.

# 77: Controlled macOS export placement

## Goal

Test whether placement causes the initiative 76 Mac export regression while
holding computation and surrounding executable layout fixed. Do not adopt
either rejected merge implementation or change the production library.

## Controls and predeclared intervention

Preserve and hash the initiative 76 baseline/helper canonical workers. Recheck
their export difference with five fresh interleaved processes and existing
quiet gates. Audit the call-free 952-byte ARM64 export function, incoming calls,
PC-relative data references and unwind metadata before any patched execution.

If feasible, reuse the existing zero-filled gap before `__DATA_CONST`, extending
only the `__TEXT` segment coverage without moving other code/data. Put copied
functions at virtual addresses `0x10008aa68` and `0x10008aad4` in each original
image. These preserve the original low 14 address bits, not the full absolute
addresses. Retarget direct calls without trampolines, relocate data references,
preserve original function bodies and constants, and provide valid unwind
metadata. Re-sign only these owned diagnostic artifacts with ad-hoc signatures.
Reject any patch whose byte differences or references cannot be explained.

Use two sources by two fixed positions plus unchanged controls. Keep every
result, use five interleaved fresh processes per campaign, and permit no offset
search. Before the first patched timing, fix two complete campaigns using the
same binaries and positions regardless of the first outcome. Report both;
do not select whichever run favors the hypothesis.
Validate every worker result before interpreting timing. A controlled move
must reproduce/rescue the slowdown to establish placement as causal; otherwise
report the failed or inconclusive hypothesis. Inspect available counter tools
without installing software, changing system configuration, or assuming access.

## Checklist

- [x] Original effect reproduced or absence reported.
- [x] Intervention, code/data references and unwind metadata audited.
- [x] Fixed-position experiment completed and interpreted.
- [x] Hardware-counter availability and limitations recorded.
- [x] Findings recorded without production changes or private fleet details.

## Original reproduction and patch audit

The unchanged originals reproduce a higher helper median: baseline 576 us
(550–670), helper 650 us (645–683). The ranges overlap; retain that variation.
The worker retains its canonical result validation, warmups, timed cycles and
batch. Quiet-host observations precede the campaign; no builds overlap timing.

Both Mach-O files have a zero-filled gap before `__DATA_CONST`. Extend the
existing `__TEXT` segment to its boundary without changing any other segment
address or original instruction body. Three incoming direct calls are retargeted
by displacement only. The copied function is call-free; internal branches
remain internal. Three ADRP instructions retain their original global/constant
targets. No other direct entry/interior reference, ADR reference, outside ADRP
reference to its original page, or absolute entry pointer was found in the
audited mapped content. The two copies within each source are byte-identical.

The original function uses a DWARF unwind record. Copy that record, preserving
its CFA instructions and original CIE reference, and update only its code
address and CIE-relative offset. Extend `__eh_frame` without moving old records.
Clone the regular compact-unwind table into reserved space, preserving every
old function/encoding entry and adding a no-unwind gap plus the relocated
function entry. Retain the original sentinel semantics for old addresses.
An independent DWARF decoder finds all four new ranges. Code-sign verification
passes on all four ad-hoc-signed diagnostic copies.

A byte whitelist accounts for all changes: copied code and unwind records in
the reserved gap, the three direct-call displacements, segment/section metadata,
and signing metadata. Original function bodies and constants remain unchanged.
All four patched workers pass the normal export correctness validation before
the two prespecified timing campaigns. Full scripts, patch audits, signatures,
disassemblies and worker output remain in ignored `misc/perf77/`.

## Hardware-counter availability

`xctrace list templates` fails because the active developer tools contain only
Command Line Tools; no standard Xcode application was found. The installed
`powermetrics` advertises CPU/power/activity samplers, not the per-workload
instruction-cache/branch-miss measurements needed here. No suitable profiling
capability was found among the available native-analysis tools. No software
was installed, privilege/settings changed, or counters fabricated. Placement
timing can establish a causal address effect, but cannot distinguish cache,
predictor or other hardware mechanisms without further evidence.

## Controlled results

The first attempted controlled campaign is load-deferred before any timing
samples, with busy readings reaching roughly 50–80%. Preserve it separately.
After cooldown, the unchanged gate admits both prespecified campaigns. The
first has accepted pre-run readings 24.70% and 23.50%, post-run 18.18%; the
second has 18.36% and 21.81%, post-run 23.48%. These are snapshots, not
continuous isolation. All 60 controlled workers pass logical validation.

Times are medians [minimum–maximum] across five fresh processes, in us.
Position 0 ends in `aa68`; position 1 ends in `aad4`.

| Source and position | First campaign | Second campaign |
| --- | ---: | ---: |
| Original baseline | 605 [541–625] | 601 [591–629] |
| Original helper | 648 [629–663] | 654 [638–679] |
| Baseline copy, position 0 | 610 [561–647] | 597 [537–615] |
| Baseline copy, position 1 | 645 [628–658] | 627 [621–630] |
| Helper copy, position 0 | 620 [594–662] | 594 [544–620] |
| Helper copy, position 1 | 641 [629–655] | 627 [623–643] |

The first campaign has overlapping copied-function ranges. Position 1 is
slower in four of five paired rounds for each source. Preserve its two reverse
comparisons. In the prespecified second campaign, copied-function ranges
separate for both sources, and all ten paired differences favor position 0.
Baseline position-1-minus-position-0 differences are 91, 15, 21, 66 and 29 us;
helper differences are 3, 81, 22, 83 and 49 us. Median position penalties are
5.03% and 5.56%, respectively. Both sources converge to similar timings at
each fixed position.

This establishes a causal placement effect in the controlled export workload:
changing only the copied function location and necessary references changes
runtime despite identical copied instruction bytes. It explains a component,
not necessarily all, of the original regression. In the second campaign the
original gap is 53 us, while the within-region position gaps are 30 and 33 us.
The new region itself and other layout differences remain relevant; this is
not exact absolute-address restoration or proof of a universal good alignment.

No algorithm, source alignment, padding search, release tag or production
library change is adopted. Counter evidence is unavailable, so no specific
instruction-cache or branch-predictor cause is claimed. The validated scripts
and binaries remain ready under ignored `misc/perf77/`. No additional
measurements beyond the two predeclared campaigns were started.

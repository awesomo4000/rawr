# 81: Allocate only the final array-union representation

Baseline: `c22d4f2`. Test a bounded construction change after the rejected
merge/order experiments. Preserve sorted values, container selection, final
capacities, lazy cardinality policy, caller allocators and portable bytes.

For array-array unions whose combined input cardinality is at most 4096,
merge into an aligned 8 KB stack buffer in a separate non-inlined helper.
Count runs using the existing routine. Allocate and emit a run directly when
the existing threshold selects it; otherwise allocate the existing array
capacity and copy the merged values. Never return or free the borrowed scratch
view. Large array unions keep their existing bitset path.

This removes the intermediate heap array for converting results, at the cost
of a copy for retained arrays and bounded stack space per active helper call.
Do not change counting, merge order, conversion thresholds or cache state.
Allocation request counts intentionally change; final capacities and bytes
must remain identical. Verify cleanup under failures for both result types.

Use isolated trees and fixed binaries, independent real-data value validation,
exact serialization/type/capacity audit, safe tests and interoperability.
Screen separate consumers with SMP/libc and all three real corpora on Mac and
Linux x86 first. Expand promising candidates to all 18 real-data rows,
query/export/XOR guards, downstream result workloads and Windows. Use existing
quiet gates and five fresh interleaved processes, retaining flags and their
confirmation. Preserve private infrastructure only in ignored artifacts.

- [x] Implement and validate the isolated construction candidate.
- [x] Measure gains and confirm material regressions.
- [x] Test across platforms and downstream uses; qualification failed.
- [x] Record disposition; integrate only a qualified change (neither qualifies).

## First candidate and bounded refinement

The 4096-value scratch form passes safe tests and exact value/type/capacity
audits. Across 199 WikiLeaks pairs it removes 1728 allocations/frees and
672112 cumulatively requested bytes; Census removes 22 and 15096 bytes.
Small consumers improve WikiLeaks OR by about 4%/10% (Mac SMP/libc) and
8%/13% (Linux). However Linux canonical Census OR regresses 13.3% initially
and 11.4% on confirmation, with separated ranges. Reject the unrestricted form.

Input-shape profiling finds that direct consecutive-range construction would
cover only 15 of 864 WikiLeaks conversions, so no interval fast path is built.
Instead test one bounded refinement: a 512-value limit and 1 KB scratch buffer,
with the original allocating merge for larger inputs. This covers 723 of the
864 WikiLeaks conversions while reducing the Census extra retained-array copy
from 264268 to 7738 bytes per corpus traversal. The threshold follows the
declared 1 KB scratch budget; do not run a threshold or code-layout sweep.

Retain the original candidate and measurements under `misc/perf81/`. The Mac
Census intersection flag is a 2 microsecond difference in a short traversal
(12.5%, overlapping ranges), not an established timer artifact. Preserve it
and use adequately batched downstream work when assessing the refinement.

## Bounded candidate disposition: rejected

The 512-value form preserves exact values, portable bytes, representation and
final capacity across all 597 adjacent corpus pairs. It removes 1446 allocation
and free calls and 316472 cumulative requested bytes from WikiLeaks, and 12
calls and 640 bytes from Census. Retained memory is unchanged. Allocation
failure and boundary tests pass, including totals around 512 and 4096 and
values ending at 65535. Safe tests and interoperability pass on macOS ARM64,
Linux x86-64 and Windows x86-64; differential validation passes on Mac/Linux.
The additional 32-bit test binary was compiled but not executed.

Five-process interleaved canonical measurements reject the candidate:

| Platform | Census OR | WikiLeaks OR | Disposition |
| --- | ---: | ---: | --- |
| macOS ARM64 | -12.03% | +3.15% | WikiLeaks ranges overlap |
| Linux x86-64, confirmation | +13.73% | +6.95% | Both ranges separated |
| Windows x86-64 | -33.23% | -2.91% | WikiLeaks ranges overlap |

Positive changes mean slower. Mac initial non-OR flags clear on confirmation;
the separately rebuilt, 64-times-batched Census AND diagnostic gives -0.92%
with overlapping ranges. It does not establish that the earlier flag was
solely timer quantization. The bounded Linux and Windows query guard suites
have no flags above 5%.

Downstream workloads also depend on the harness. Linux Census/WikiLeaks build
improve 12.76%/11.62%, and subsequent OR improve 12.60%/10.08%, with separated
ranges. Linux US Census build is +5.61% with overlapping ranges, not confirmed
because the canonical OR regressions already reject the candidate. Other
Linux downstream changes are within 2.61%. Windows downstream changes are
within 2.74%, all with overlapping ranges. Mac downstream Census OR is +4.37%
with overlapping ranges; WikiLeaks AND improves 8.87% with separated ranges.
These wins do not override the canonical failures.

## Input allocator diagnostic

Keep result allocation fixed to SMP and choose libc or SMP for input bitmap
construction at runtime in the same executable. Each source arm therefore
has fixed code placement across allocator choices. Five interleaved processes,
21 samples and 16 traversals per sample give candidate changes:

| Dataset | libc inputs | SMP inputs |
| --- | ---: | ---: |
| Census | +3.70% | +4.14% |
| WikiLeaks | -0.65% | +1.25% |

Census SMP ranges are separated; the other ranges overlap. Switching only
input allocation does not explain away the regression or reproduce the full
canonical gap. This does not isolate all allocator history, layout or harness
effects, and no causal attribution is claimed.

All production OR code remains at the baseline. Preserve the rejected source
trees, fixed-binary identities, raw measurements and audits in ignored
`misc/perf81/`, including `linux-bounded-results.tgz`, `windows-results.tgz`
and `linux-input-factorial-results.json`. No runtime or changelog change is
appropriate. A separate possible follow-up is preserving known cardinality
during array-to-run conversion; it has not been implemented or measured here.

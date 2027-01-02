# 86: Group sorted bitset input by destination word

Baseline: `19e2c74`. Test a Linux/x86-64-specific `setList` implementation that
accumulates masks for consecutive values sharing one destination word, then
updates that word once. Preserve the existing per-value path elsewhere.
Both paths invalidate cardinality even for empty input; preserve existing
bits, exact values, allocation behavior and serialization.

Input profiling across the pinned sorted array containers finds 275355
WikiLeaks values in 46839 word groups (5.88 values/group), 975104 Census values
in 530172 groups (1.84), and 5985 US Census values in 4265 groups (1.40).
These counts include every input array, including singleton-key containers;
not every input is accumulated by `orMany`. This motivates a trial but does
not prove a speedup: grouping adds a branch, particularly relevant to sparse
inputs. Do not introduce dataset-specific rules or a threshold sweep.

Use isolated trees in ignored `misc/perf86/`. First run the bitset safe tests
and screen total union on all three corpora against the shipped baseline and
vendored C. Validate masks against an independent per-value oracle, including
empty input, full words, endpoints, duplicates, repeated updates and unordered
word revisits. If promising, expand to native safe unit/interoperability tests,
all 18 real-data rows, query guards, downstream consumers and exact output
audits. Use existing load gates and five interleaved processes; record all
flags and confirm material slowdowns. Other targets qualify independently
only after the initial screen justifies expansion.

- [x] Implement and validate the isolated grouped-write candidate.
- [x] Screen real-data total union and evaluate sparse-input cost.
- [x] Expand promising targets and record disposition.

## Grouped loop rejected; bounded unroll refinement

All ten bitset safe tests pass, but the grouped loop slows Census total union
266.12% initially and 265.99% on confirmation, and WikiLeaks 99.39% initially
and 97.01% on confirmation. Ranges separate. US Census is approximately flat.
Reject this algorithm; store reduction alone does not establish lower cost.

A small exported baseline `setList` assembly probe shows a scalar loop that
reloads the words pointer each iteration, with no unrolling. This probe is not
proof of code generation in every inlined full-operation call site. Test one
different, bounded refinement: keep the pointer local and explicitly unroll
four per-value updates, with the original scalar tail. There is no per-word
grouping branch and no new instruction-set requirement. Preserve forward update
order, empty-input cache invalidation, all existing bits and allocation policy.
Retain the rejected grouped sources and measurements. Do not sweep unroll
factors or padding; qualify this form through full operations if its screen wins.

The unrolled Linux screen improves Census total union 11.63% with separated
ranges, WikiLeaks 6.11% with overlap and US Census 2.42% with overlap. Expand
qualification to all real-data rows and query/downstream guards on Linux, and
independently test macOS/AArch64 and Windows/x86-64. Add tail-length coverage
for the fixed four-value block before this integrated qualification. The
known-cardinality extension from initiative 85 is not part of these trees.

## Narrow the unroll to multi-bitmap union

The global unroll materially improves Census total union on Mac (-27.83%)
and Windows (-18.51%), but changes other operations unfavorably. Mac confirms
US Census OR +11.11%, ANDNOT +8.11%, cardinality +9.13% and export +9.57%, all
with separated ranges. Windows confirms US Census XOR +11.63%, Census AND
+13.66%, Census XOR +15.83% and WikiLeaks XOR +21.07%, all separated. Reject
global adoption on those targets, regardless of the total-union win.

Test a narrower implementation in `misc/perf86/narrow/`: leave public `setList`
exactly at baseline and call a private four-value accumulation helper only for
array sources inside `foldManyOrKey`. Other source types keep their existing
path. This scopes the algorithm to the operation that improved, rather than
changing every array-to-bitset call site. Test the same three target pairs
independently, preserving the fallback elsewhere. Keep all earlier candidates
and measurements; this is a call-site scope change, not a padding search.

The narrow inline form removes most of the unrelated penalties, but Mac
WikiLeaks total union confirms +11.92% with separated ranges, and Windows
Census AND confirms +11.18% with separated ranges. Test one final structural
form under `misc/perf86/outlined/`: make the private unrolled helper non-inlined.
It performs the same updates and adds one call per array container, amortized
over its values. This bounds dispatcher expansion; it does not assert that
placement caused the earlier penalties. No padding, alignment or unroll-factor
sweep is authorized by this spec. Choose independently per measured target.

## Final selections

Keep the narrow inline helper on Linux/x86-64 and the narrow outlined helper
on Windows/x86-64. Keep baseline behavior on macOS and every unmeasured target
pair. The choice is compile-time; no runtime OS lookup, added allocations or
changes to public `setList` are introduced. Tests cover all four tail lengths,
pre-existing bits, empty input, full words, endpoints, duplicates and word
revisits. Allocation and representation policies remain unchanged.

The final broad real-data campaign compares each selected form with `19e2c74`:

| Target | US Census total union | Census total union | WikiLeaks total union |
| --- | ---: | ---: | ---: |
| Linux/x86-64, inline | -3.50% | -8.85% | -5.03% |
| Windows/x86-64, outlined | -0.93% | -20.49% | -30.05% |

Negative means faster. Census and WikiLeaks ranges separate on both targets;
US Census ranges overlap. All 18 real-data rows, ten query guards and downstream
checks have no new slowdown above 5% for these selected forms. Linux downstream
medians are within 1.26%; Windows within 1.15%. Retained-memory checks match.
Linux synthetic balanced-array XOR improves 6.22% in this build; do not present
that incidental change as a new XOR algorithm or assume it transfers to every
consumer layout.

The global unroll is rejected on Linux as well: Census pair OR confirms +22.55%
and WikiLeaks pair OR +9.38%, both separated. The final call-site scope avoids
those penalties. Mac's final outlined form improves Census total union 27.92%
but WikiLeaks total union flags +7.67% initially (separated), then +5.19% with
overlap; `rankMany` confirms +9.18% with overlap. It remains unqualified. Do not
ship the Mac form on the strength of the Census win alone.

## Independent consumer and exact-output checks

A separate `orMany` executable loads inputs with libc, constructs and frees
one result at a time using either SMP or libc, and batches 16 calls per sample.
It uses three warmup samples, 21 measured samples and five interleaved fresh
processes. Before timing, it compares every exported value with an independent
sorted/deduplicated concatenation of the input values. This differs from the
canonical worker in allocator history and executable context.

| Target / dataset | SMP result allocator | libc result allocator |
| --- | ---: | ---: |
| Linux / Census | -9.40% | -8.31% |
| Linux / WikiLeaks | -10.83% | -8.44% |
| Linux / US Census | -0.97% | -1.03% |
| Windows / Census | -19.11% | -13.89% |
| Windows / WikiLeaks | -3.31% | -3.49% |
| Windows / US Census | +4.39% | +1.50% |

The Windows WikiLeaks gain is strongly context-dependent: do not call the
canonical 30% change an intrinsic execution-cost reduction of that magnitude.
Independent consumers still improve there, while the sparse Windows control
has a small cost. All reported timings are measurements of these targets and
builds, not universal CPU guarantees.

Exact total-union audits match every serialized byte, container type, final
capacity and allocation-request count on all three corpora. Native safe tests,
32/64-bit bitmap interoperability and differential checks pass for the selected
Linux and Windows forms. The selected algorithms preserve the previous Linux
known-cardinality policy and Mac/Windows lazy policy.

## Integration verification

The final dispatcher uses the inline body on Linux and an outlined wrapper
on Windows, and excludes Mac. Mac's rebuilt real-data and query benchmark
machine-code sections are byte-for-byte identical to the shipped baseline;
native safe tests and interoperability pass. Linux/AArch64 and Linux/x86
fallback tests compile. Final Linux/Windows safe tests and interoperability
pass. All four rebuilt executables on each target (real-data, query guards,
standalone multi-union and downstream) have machine-code sections byte-for-byte
identical to their respective measured winners. The integrated runtime source
matches this final validated policy. The only subsequent source difference is
formatter spacing on two test-fixture lines; runtime declarations and test
tokens are unchanged. No additional timing rerun is needed for test formatting.

Evidence remains under ignored `misc/perf86/`: the grouped/global trials at
the root, the narrow inline trial under `narrow/`, the outlined trial under
`outlined/`, and the combined policy checks under `final/`. Archives retain
raw process measurements, admission/post-load observations, exact audits and
source/binary identities. No private fleet configuration is tracked.

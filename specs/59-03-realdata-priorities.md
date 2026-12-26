# 59-03: Remaining real-data query priorities

Baseline: accepted `c0cd150`. This is a read-only audit of the exact accepted
source and retained final-candidate evidence. No new timings or source changes.
Serialization remains low priority at the owner's direction.

## Current materialization gaps

Final M4 real-data measurements, five fresh processes per tuple. Pair timings
are ns per pair; total union is us per complete 200-bitmap union.

| Workload | Rawr | C | Rawr/C | Interpretation |
| --- | ---: | ---: | ---: | --- |
| WikiLeaks pair OR, ns | 2603.02 | 1246.23 | 2.089 | Separated ranges; largest pairwise deficit |
| US census total union, us | 582 | 446 | 1.305 | Separated ranges |
| Census1881 total union, us | 814 | 670 | 1.215 | Separated ranges |
| Census1881 pair OR, ns | 1407.04 | 1175.88 | 1.197 | Ranges overlap; not a resolved new loss |
| WikiLeaks total union, us | 359 | 335 | 1.072 | Separated ranges |

Pair AND beats C on all three corpora (0.400/0.750/0.752); XOR ratios are
0.694/0.655/0.369. Census1881 ANDNOT is approximately tied (1.012, overlap).
Serialization/deserialization Census1881 is 1.694x, but does not lead this work.

## Counting is a separate workload

The real-cardinality guard traverses 199 successive pairs without allocating
results. On native Linux/x86_64, the accepted candidate measured US census
3.996 us versus C 3.124 us (1.279x), Census1881 40.766 versus 40.608 us
(1.004x, overlapping ranges), WikiLeaks 200.122 versus 141.215 us (1.417x).
Native Linux/aarch64 retained medians are US census 13.957 versus 5.615 us
(2.486x, noisy but separated), Census1881 40.581 versus 44.611 us (0.910x),
WikiLeaks 281.120 versus 250.214 us (1.124x). Do not transfer these ratios
between architectures or compare them to allocating pair-AND measurements.

These inputs have zero run containers. Consequently improving array/run
intersection cannot explain these current counting gaps. The accepted
contiguous shortcut still adds a confirmed 1.497 ns in mixed 1x4096 dispatch;
the Census array replay adds 8.36% relative to its old array kernel. Preserve
these costs explicitly. Only two of 104 Census fallback pairs are interval
disjoint, and the mixed singleton equals the larger array's first value:
an interval-disjoint shortcut does not address either broad fallback overhead
or that singleton regression. Forty-six fallback pairs have at most four
smaller values, but this is not evidence for an arbitrary size threshold.

## Mechanism-backed next experiment

**First priority: the existing representation-preserving N1 union experiment
from spec 51-03.** WikiLeaks OR remains the clearest large measured gap.
Historical attribution isolated normalization: 864 of 930 matched array pairs
converted to runs, and skipping normalization materially reduced time. The
accepted source still merges into an array, scans it to count runs, allocates
a run header/payload, scans again to construct runs, and frees the array.
The prior N2 candidate removed all this but increased retained memory and
failed downstream gates; it must not be silently revived.

N1 counts transitions during the merge, retaining the exact conversion rule,
output representation and serialization. It targets a known extra pass rather
than a guessed instruction-width cause. Its ceiling is limited: allocation
and conversion work remain, and extra merge-loop work may outweigh the saved
scan. Before implementation, rerun the existing scan/conversion attribution
on the accepted baseline in the assigned timing slot. Then isolate N1 only,
including copied-tail and junction counts, and compare byte-identical output,
allocation counts, OR on all three corpora, and downstream operations. Use
spec 51-03's existing oracle and adoption gates. No new threshold is proposed.

**Second priority: total-union path attribution.** The harness uses `orMany`,
not repeated pairwise OR. Audit actual matched-container and conversion counts
before attributing its 21–31% deficits to the pairwise normalization mechanism.
The roughly 136–144 us absolute per-union deficits justify that accounting.

**Independent future lead:** `arrayIntersectRun{,Card}` performs a run lookup
for every array value; vendored C uses a monotonic run cursor and advances
array positions toward run starts. Rawr's array/run OR also constructs an 8 KB
bitset, while C merges directly into runs. These are concrete computational
differences relevant to intermediate union results, but absent from the
current zero-run counting corpora. Measure their actual downstream incidence
before proposing another kernel. They are not explanations for current raw
pair-AND or real-cardinality ratios.

All source and C comparisons here are structural evidence. No new candidate
has been measured or adopted in this audit; no fleet information is recorded.

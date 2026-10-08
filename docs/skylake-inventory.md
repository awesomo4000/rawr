<!-- SPDX-License-Identifier: MPL-2.0 -->

# Skylake parity inventory

Spec [52-02](../specs/52-02-skylake-inventory.md). Measurement only, with no
production change. Source revision `51d4cdea5f8205379a728280ad58f63afa39a3fe`.

## Host and build

Intel Core i5-6300U, Skylake, bare metal; Linux 6.8.0-139-generic, glibc 2.39,
Zig 0.16.0, ReleaseFast, `-Dcpu=native`. The compiled rawr array-intersection
path is x86 SIMD. Worker SHA-256:
`18761933cf90a16e2dbe1237a7d175e00a104a8db1552f08e687b03ef8391019`.

Workers are pinned to logical CPU 3; its SMT sibling CPU 1 is offline. The
monitor runs on CPUs 0 and 2. This is affinity control, **not kernel isolation**.
Turbo is disabled, the governor and energy preference are `performance`, and
the frequency cap is 2.4 GHz. AC power is connected. The desktop session and
maintenance timers are stopped, while thermal protection remains active.
ASLR stays enabled at 2. THP and defrag stay at `madvise`; neither policy was
changed for this run. No allocator tunables or preload variables were present.

These conditions are for repeatability, not a deployment model. Absolute times
at fixed frequency are not predictions for users. Comparisons with the
historical Zen 4 board classify observations only, without cross-host ratio
subtraction or claims about which hardware or environment property caused them.

## Protocol

The existing 42-row canonical manifest supplies every tuple and its CRoaring
reference, including cross-row references. Each worker has three warmups and 21
timed iterations. Five fresh processes supply the initial median and full range.
Rawr uses each allocator variant declared by the manifest; CRoaring uses libc.

A rawr/reference range entirely above 1.10 means gap present. An upper endpoint
at or below 1.10 means gap absent. Otherwise the result is unresolved. A rawr
spread above 3% and above twice the reference spread flags variance.

Every flagged or unresolved row gets one interleaved follow-up under all its
existing variants. Each rawr variant runs in 15 fresh processes, immediately
alternating with its actual CRoaring reference. A reference shared by two
variants receives 30 samples in that row's follow-up dataset. The follow-up
decides the final verdict, regardless of whether it is tighter. The initial
dataset is retained separately. No samples are pooled across those datasets.

Times are normalized by the manifest batch count before comparison. The reported
ratio is rawr time divided by CRoaring time; below 1.0 means rawr is faster.
Spreads are `(max-min)/median`. CRoaring is a sequential reference, not a
simultaneous control. Neither tight reference timing nor rawr bimodality proves
a cause for rawr variance.

## CRoaring source mapping

This is a mapping from the vendored source and fixture construction, **not branch
observation**. Runtime support reports `AVX2=on, AVX512=off`. The reference was
compiled with AVX-512 disabled; this CPU does not support AVX-512 either.
Compiler auto-vectorization and libc routines are not characterized by this map.

The entry points come from `parityRun` and the fixture initializers in
[`bench_croaring.zig`](../src/bench_croaring.zig). Container dispatch is in
[`roaring.c`](../vendor/roaring.c) and inline routines in
[`roaring.h`](../vendor/roaring.h).

| Manifest row IDs | Expected source path on this host |
| --- | --- |
| `add-random`, `add-sequential` | `roaring_bitmap_add`, array insertion and array-to-bitset promotion according to cardinality. |
| `add-many-random`, `add-many-sequential` | `roaring_bitmap_add_many`, bulk-context insertion and type-dependent updates. |
| `add-range` | `roaring_bitmap_add_range`, `container_from_range` with step 1, run creation for these ranges. |
| `contains-hit`, `contains-miss` | Bitmap lookup followed by array membership on the random-value fixture. The miss probe is the existing high-bit-OR probe, not guaranteed to miss. |
| `sparse-and`, `sparse-and-arena` | Array intersection: cardinality ratio greater than 64 selects skewed intersection; other pairs select `intersect_vector16` under AVX2 support, with scalar tails. This is not a uniformly galloping row. |
| `dense-and` | Run/run intersection. Range-built inputs are not bitsets. |
| `sparse-or`, `sparse-or-arena` | Array union through `fast_union_uint16` and `union_vector16` under AVX2 support; unmatched containers cloned. |
| `dense-or` | Run/run union, not a bitset word loop. |
| `lazy-or-repair`, `lazy-or-repair-baseline`, `lazy-or-repair-descending` | Same reference: `roaring_bitmap_lazy_or(..., true)` then repair. Forced bitset construction for matching arrays; repair computes bitset cardinality with AVX2 Harley-Seal and converts sparse results back to arrays. |
| `lazy-or-construction`, `lazy-or-construction-baseline` | Same lazy construction reference, without repair inside timing. Result free is outside this phase timer. |
| `lazy-or-repair-only` | Lazy construction outside timing; the repair path above inside timing; result free outside timing. |
| `or-many`, `or-many-heap`, `xor-many` | Respective n-way APIs on mixed array/bitset/run inputs. Type-pair dispatch, AVX2 array kernels and bitset kernels where their source predicates apply; not one uniform kernel. |
| `array-balanced-and`, `array-balanced-and-cardinality` | 2048-versus-2048 array pairs select `intersect_vector16` and its cardinality sibling. Explicit-length string comparison handles zero-containing prefixes, implicit-length comparison the subsequent vector loop. |
| `array-balanced-xor` | `array_container_xor`, AVX2-gated `xor_vector16` for distinct output at these capacities. |
| `array-skewed-and`, `array-skewed-and-cardinality` | 32-versus-4096 pairs satisfy the strict 64x skew test; `intersect_skewed_uint16` and its cardinality sibling. |
| `iterate` | `rawr_cr_iterate_pull`, consuming the bitmap iterator over the random-value array containers. |
| `to-array`, `to-array-alloc` | `roaring_bitmap_to_uint32_array`; array conversion selects `array_container_to_uint32_array_vector16` under AVX2 support. Allocating row also allocates/frees its output inside timing. |
| `serialize` | Portable size calculation and portable serialization of the random-value fixture, including output allocation/free. Container bytes copied by serialization routines. |
| `deserialize`, `deserialize-arena` | `roaring_bitmap_portable_deserialize_safe` plus result free; safe parsing, allocation and container copying. Same CRoaring reference for arena. |
| `cardinality` | Alternating bitmap selection and `roaring_bitmap_get_cardinality`, using stored container cardinalities. |
| `rank`, `select`, `rank-many` | Corresponding query APIs over run containers from the dense-range fixture. |
| `range-cardinality-small`, `range-cardinality-large` | `roaring_bitmap_range_cardinality_closed` on a true bitset fixture containing every third value, using bitset range-count routines. |
| `flip`, `remove-range`, `clone` | Run-container dense-range fixture; respectively flipped copy, bitmap copy plus closed-range removal, and bitmap copy. |

The earlier umbrella called dense AND/OR bitset paths. `initCRoaringDenseBitmaps`
adds long ranges to empty bitmaps, and `container_from_range` selects runs for
step 1 at these lengths. The sparse AND row was also incorrectly described as
uniformly galloping. These corrections change the path labels, not the timings
or any gate.

## Reproduction and validation

On the qualified Linux host, with the recorded runtime settings and telemetry
running on the other core:

```sh
zig build bench-parity-worker bench-croaring-support -Dcpu=native
python3 scripts/run-skylake-inventory.py --self-test
taskset -c 3 python3 scripts/run-skylake-inventory.py \
  --source-commit "$(git rev-parse HEAD)" --output misc/skylake-inventory
```

The output directory must not already exist. The controller does not reconfigure
the host or build the worker. It records the supplied source revision, worker
hash, runtime support, header, manifest and before/after policy snapshots.
Keep the complete directory and the external turbostat log. CPU 3 and its
offline sibling are specific to this host's topology, not generic instructions
for another machine.

Validation used an independent Linux x86_64 host so it did not compete with the
measurement. At the pinned source revision:

- Normal `zig build` passed.
- `zig build test test64` passed: 488 tests, four architecture-specific skips.
- `zig build test test64 validate validate64 difftest difftest64 -Doptimize=ReleaseSafe`
  passed, including 105 32-bit interop cases and both randomized differential suites.
- `check-32`, `check-docs`, `check-package`, and `check-portability` passed. The
  package has 33 allowlisted files; all 18 portability cells and both AVX-512
  build-option controls passed.
- Controller boundary and malformed-result controls passed. A mocked full
  manifest run also checked batch normalization, all-variant follow-up scope,
  rawr/reference alternation, shared-reference sample counts, preservation of
  the initial dataset, and selection of the follow-up verdict.

Validation logs are retained in `misc/skylake-52-02-validation/`. No library,
vendor, package, public API or canonical worker source changed in this chunk.

## Outcome, 10/08/2026

All 42 rows and 104 manifest tuples completed: 520 initial processes, then 390 follow-up processes across nine rows. All worker validations passed. The final balanced-AND SMP ratio is **2.037x [1.956, 2.071]**, gap present. Neither variant triggered a follow-up, so its five-process dataset is final under the registered rule. **52-03 is unblocked.**

Turbostat captured 1587 CPU-3 samples: busy frequency 2400-2400 MHz, core temperature 36-52 C, summed SMI count 0, maximum reported core throttle count 0. All before/after power, affinity, ASLR, THP and throttle-counter snapshots match.

Raw artifacts are in `misc/skylake-52-02/`, with `misc/rawr-inventory-turbostat-id0y335_.txt` and `misc/rawr-52-02-campaign.log`. The committed [measurement data](skylake-inventory-results.json) preserve **every per-process value**, initial and follow-up aggregates, reference tuple, variance flags and ratio intervals. Data values are normalized nanoseconds per manifest operation.

### Historical 13-row classification

The historical 08/28 Zen 4 inventory remains provisional. These labels compare observations, not magnitudes or causes. Eight of its 13 SMP gaps are observed on both recorded hosts; five are not reproduced on Skylake. None of the thirteen is unresolved here.

| Row | Skylake SMP ratio | Ratio interval | Classification |
| --- | ---: | --- | --- |
| `to-array-alloc` | 1.597x | [1.587, 1.607] | observed on both recorded hosts |
| `serialize` | 0.934x | [0.925, 0.937] | not reproduced on Skylake |
| `array-balanced-and` | 2.037x | [1.956, 2.071] | observed on both recorded hosts |
| `lazy-or-repair-only` | 0.935x | [0.934, 0.936] | not reproduced on Skylake |
| `dense-and` | 1.895x | [1.882, 1.897] | observed on both recorded hosts |
| `clone` | 1.832x | [1.762, 1.886] | observed on both recorded hosts |
| `add-range` | 1.728x | [1.622, 1.741] | observed on both recorded hosts |
| `flip` | 1.680x | [1.661, 1.691] | observed on both recorded hosts |
| `dense-or` | 1.654x | [1.612, 1.841] | observed on both recorded hosts |
| `lazy-or-repair-baseline` | 0.929x | [0.927, 0.930] | not reproduced on Skylake |
| `add-many-sequential` | 1.509x | [1.506, 1.513] | observed on both recorded hosts |
| `lazy-or-repair` | 0.949x | [0.948, 0.953] | not reproduced on Skylake |
| `lazy-or-repair-descending` | 0.958x | [0.958, 0.962] | not reproduced on Skylake |

### Newly resolved gaps

Compared with the retained `parity-20260828-134456-aggregate.tsv`, using range verdicts independently within each dataset. A historical unresolved result is not relabelled absent. No cross-host difference of ratios is computed.

| Row / variant | Skylake ratio | Historical range verdict |
| --- | ---: | --- |
| `add-sequential` / smp | 1.242x | unresolved |
| `add-sequential` / libc | 1.236x | unresolved |

### Cardinality siblings

These are complete bitmap operations, not kernel-only measurements. The table uses **initial datasets for both siblings**, keeping the within-campaign descriptive subtraction separate from any final follow-up verdict. Values are ns per whole operation. `none` in the manifest is the displayed `default` variant. AND is SMP.

| Shape | AND rawr / CR | Cardinality rawr / CR | AND minus cardinality, rawr / CR |
| --- | ---: | ---: | ---: |
| balanced | 393982.9 / 193453.5 | 260558.1 / 139944.0 | 133424.8 / 53509.5 |
| skewed | 46751.4 / 66963.7 | 23144.7 / 25880.2 | 23606.7 / 41083.5 |

These differences include changes in the kernels as well as result handling. They do not isolate construction or writes. Final verdicts and spreads follow below.

### Final full board

All times are ms per manifest operation, including rows originally displayed in ns/op. `F` denotes the single follow-up dataset; `I` denotes the initial dataset. `R/C spread` reports rawr and reference percentages. All existing allocator variants are included.

| Row / variant | Set; R/C n | rawr median [min, max] | CR median [min, max] | Ratio [low, high] | R/C spread | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `add-random` / smp | I; 5/5 | 662.296807 [659.727737, 663.134147] | 697.574317 [695.868568, 699.876823] | 0.9494x [0.9426, 0.953] | 0.51% / 0.57% | absent |
| `add-random` / libc | I; 5/5 | 713.002499 [711.556951, 716.518849] | 697.574317 [695.868568, 699.876823] | 1.022x [1.017, 1.03] | 0.70% / 0.57% | absent |
| `add-sequential` / smp | I; 5/5 | 15.307859 [15.216477, 15.518151] | 12.323139 [12.251723, 12.430574] | 1.242x [1.224, 1.267] | 1.97% / 1.45% | present |
| `add-sequential` / libc | I; 5/5 | 15.228668 [15.192321, 15.248291] | 12.323139 [12.251723, 12.430574] | 1.236x [1.222, 1.245] | 0.37% / 1.45% | present |
| `add-many-random` / smp | I; 5/5 | 642.897340 [640.387286, 643.899412] | 703.994393 [700.516161, 706.226645] | 0.9132x [0.9068, 0.9192] | 0.55% / 0.81% | absent |
| `add-many-random` / libc | I; 5/5 | 693.724348 [692.258285, 694.339286] | 703.994393 [700.516161, 706.226645] | 0.9854x [0.9802, 0.9912] | 0.30% / 0.81% | absent |
| `add-many-sequential` / smp | I; 5/5 | 11.893695 [11.892230, 11.910969] | 7.881400 [7.874732, 7.894136] | 1.509x [1.506, 1.513] | 0.16% / 0.25% | present |
| `add-many-sequential` / libc | I; 5/5 | 11.955681 [11.947499, 11.961953] | 7.881400 [7.874732, 7.894136] | 1.517x [1.513, 1.519] | 0.12% / 0.25% | present |
| `add-range` / smp | F; 15/30 | 0.001594 [0.001588, 0.001599] | 0.000922 [0.000919, 0.000979] | 1.728x [1.622, 1.741] | 0.74% / 6.51% | present |
| `add-range` / libc | F; 15/30 | 0.001307 [0.001304, 0.001333] | 0.000922 [0.000919, 0.000979] | 1.417x [1.333, 1.451] | 2.20% / 6.51% | present |
| `contains-hit` / none | I; 5/5 | 299.303162 [298.784710, 300.596761] | 339.861519 [339.097887, 340.624659] | 0.8807x [0.8772, 0.8865] | 0.61% / 0.45% | absent |
| `contains-miss` / none | I; 5/5 | 274.886291 [274.455405, 275.800513] | 301.064275 [300.520520, 302.216002] | 0.913x [0.9081, 0.9177] | 0.49% / 0.56% | absent |
| `sparse-and` / smp | I; 5/5 | 2.707714 [2.705239, 2.712344] | 3.665433 [3.647847, 3.677739] | 0.7387x [0.7356, 0.7435] | 0.26% / 0.82% | absent |
| `sparse-and` / libc | I; 5/5 | 5.388365 [5.386293, 5.494689] | 3.665433 [3.647847, 3.677739] | 1.47x [1.465, 1.506] | 2.01% / 0.82% | present |
| `sparse-and-arena` / arena | I; 5/5 | 3.182658 [3.174073, 3.186407] | 3.665433 [3.647847, 3.677739] | 0.8683x [0.8631, 0.8735] | 0.39% / 0.82% | absent |
| `dense-and` / smp | I; 5/5 | 0.000721 [0.000720, 0.000722] | 0.000381 [0.000380, 0.000383] | 1.895x [1.882, 1.897] | 0.21% / 0.62% | present |
| `dense-and` / libc | I; 5/5 | 0.000620 [0.000610, 0.000625] | 0.000381 [0.000380, 0.000383] | 1.628x [1.594, 1.644] | 2.45% / 0.62% | present |
| `sparse-or` / smp | I; 5/5 | 8.412658 [8.400411, 8.467984] | 13.213489 [13.193554, 13.226437] | 0.6367x [0.6351, 0.6418] | 0.80% / 0.25% | absent |
| `sparse-or` / libc | I; 5/5 | 19.879031 [19.871675, 19.917165] | 13.213489 [13.193554, 13.226437] | 1.504x [1.502, 1.51] | 0.23% / 0.25% | present |
| `sparse-or-arena` / arena | I; 5/5 | 10.751084 [10.714839, 10.769081] | 13.213489 [13.193554, 13.226437] | 0.8136x [0.8101, 0.8162] | 0.50% / 0.25% | absent |
| `dense-or` / smp | F; 15/30 | 0.001341 [0.001334, 0.001483] | 0.000811 [0.000805, 0.000828] | 1.654x [1.612, 1.841] | 11.08% / 2.78% | present |
| `dense-or` / libc | F; 15/30 | 0.001095 [0.001093, 0.001177] | 0.000811 [0.000805, 0.000828] | 1.35x [1.32, 1.461] | 7.70% / 2.78% | present |
| `lazy-or-repair` / smp | I; 5/5 | 100.971164 [100.816444, 101.286598] | 106.347887 [106.265073, 106.376941] | 0.9494x [0.9477, 0.9532] | 0.47% / 0.11% | absent |
| `lazy-or-repair` / libc | I; 5/5 | 114.832228 [114.803434, 115.004526] | 106.347887 [106.265073, 106.376941] | 1.08x [1.079, 1.082] | 0.18% / 0.11% | absent |
| `lazy-or-repair-baseline` / smp | I; 5/5 | 98.795726 [98.650206, 98.841765] | 106.347887 [106.265073, 106.376941] | 0.929x [0.9274, 0.9301] | 0.19% / 0.11% | absent |
| `lazy-or-repair-baseline` / libc | I; 5/5 | 223.729609 [223.048518, 227.475970] | 106.347887 [106.265073, 106.376941] | 2.104x [2.097, 2.141] | 1.98% / 0.11% | present |
| `lazy-or-repair-descending` / smp | I; 5/5 | 101.918482 [101.910689, 102.247508] | 106.347887 [106.265073, 106.376941] | 0.9583x [0.958, 0.9622] | 0.33% / 0.11% | absent |
| `lazy-or-construction` / smp | I; 5/5 | 72.477559 [72.452717, 72.504360] | 175.788452 [175.536865, 176.225663] | 0.4123x [0.4111, 0.413] | 0.07% / 0.39% | absent |
| `lazy-or-construction` / libc | I; 5/5 | 80.283437 [80.261349, 80.343575] | 175.788452 [175.536865, 176.225663] | 0.4567x [0.4554, 0.4577] | 0.10% / 0.39% | absent |
| `lazy-or-construction-baseline` / smp | I; 5/5 | 70.400350 [70.390453, 70.762515] | 175.788452 [175.536865, 176.225663] | 0.4005x [0.3994, 0.4031] | 0.53% / 0.39% | absent |
| `lazy-or-construction-baseline` / libc | I; 5/5 | 178.041764 [177.695822, 178.477274] | 175.788452 [175.536865, 176.225663] | 1.013x [1.008, 1.017] | 0.44% / 0.39% | absent |
| `lazy-or-repair-only` / smp | I; 5/5 | 25.447329 [25.421489, 25.455559] | 27.211025 [27.207755, 27.215470] | 0.9352x [0.9341, 0.9356] | 0.13% / 0.03% | absent |
| `lazy-or-repair-only` / libc | I; 5/5 | 27.790656 [27.750824, 27.811455] | 27.211025 [27.207755, 27.215470] | 1.021x [1.02, 1.022] | 0.22% / 0.03% | absent |
| `or-many` / smp | I; 5/5 | 0.058064 [0.057908, 0.058206] | 0.086416 [0.085685, 0.087882] | 0.6719x [0.6589, 0.6793] | 0.51% / 2.54% | absent |
| `or-many` / libc | I; 5/5 | 0.059060 [0.058738, 0.059538] | 0.086416 [0.085685, 0.087882] | 0.6834x [0.6684, 0.6948] | 1.35% / 2.54% | absent |
| `or-many-heap` / smp | I; 5/5 | 0.058007 [0.057713, 0.058136] | 0.195595 [0.195438, 0.196077] | 0.2966x [0.2943, 0.2975] | 0.73% / 0.33% | absent |
| `or-many-heap` / libc | I; 5/5 | 0.058900 [0.058805, 0.059066] | 0.195595 [0.195438, 0.196077] | 0.3011x [0.2999, 0.3022] | 0.44% / 0.33% | absent |
| `xor-many` / smp | I; 5/5 | 0.054710 [0.054375, 0.054992] | 0.268843 [0.268689, 0.269479] | 0.2035x [0.2018, 0.2047] | 1.13% / 0.29% | absent |
| `xor-many` / libc | I; 5/5 | 0.056202 [0.055904, 0.056664] | 0.268843 [0.268689, 0.269479] | 0.2091x [0.2075, 0.2109] | 1.35% / 0.29% | absent |
| `array-balanced-and` / smp | I; 5/5 | 0.393983 [0.387790, 0.398977] | 0.193454 [0.192609, 0.198288] | 2.037x [1.956, 2.071] | 2.84% / 2.94% | present |
| `array-balanced-and` / libc | I; 5/5 | 0.945094 [0.943361, 0.950140] | 0.193454 [0.192609, 0.198288] | 4.885x [4.758, 4.933] | 0.72% / 2.94% | present |
| `array-balanced-and-cardinality` / none | F; 15/15 | 0.258971 [0.256901, 0.266538] | 0.141024 [0.139569, 0.145660] | 1.836x [1.764, 1.91] | 3.72% / 4.32% | present |
| `array-balanced-xor` / smp | I; 5/5 | 0.629525 [0.626327, 0.633212] | 0.694507 [0.688781, 0.699606] | 0.9064x [0.8953, 0.9193] | 1.09% / 1.56% | absent |
| `array-balanced-xor` / libc | I; 5/5 | 1.641819 [1.635903, 1.661993] | 0.694507 [0.688781, 0.699606] | 2.364x [2.338, 2.413] | 1.59% / 1.56% | present |
| `array-skewed-and` / smp | F; 15/30 | 0.046877 [0.044880, 0.059340] | 0.067072 [0.066850, 0.067473] | 0.6989x [0.6652, 0.8877] | 30.85% / 0.93% | absent |
| `array-skewed-and` / libc | F; 15/30 | 0.065111 [0.062593, 0.067735] | 0.067072 [0.066850, 0.067473] | 0.9708x [0.9277, 1.013] | 7.90% / 0.93% | absent |
| `array-skewed-and-cardinality` / none | F; 15/15 | 0.021767 [0.021725, 0.023569] | 0.025923 [0.025729, 0.026063] | 0.8397x [0.8336, 0.9161] | 8.47% / 1.29% | absent |
| `iterate` / none | I; 5/5 | 13.390888 [13.378162, 13.410820] | 15.466588 [15.418598, 15.507216] | 0.8658x [0.8627, 0.8698] | 0.24% / 0.57% | absent |
| `to-array` / none | F; 15/15 | 5.392797 [5.250878, 5.406529] | 4.846658 [4.841677, 4.871082] | 1.113x [1.078, 1.117] | 2.89% / 0.61% | unresolved |
| `to-array-alloc` / smp | I; 5/5 | 8.965368 [8.936415, 8.986015] | 5.614791 [5.590586, 5.630016] | 1.597x [1.587, 1.607] | 0.55% / 0.70% | present |
| `to-array-alloc` / libc | I; 5/5 | 5.409265 [5.389365, 5.424576] | 5.614791 [5.590586, 5.630016] | 0.9634x [0.9573, 0.9703] | 0.65% / 0.70% | absent |
| `serialize` / smp | I; 5/5 | 6.930497 [6.885193, 6.948866] | 7.422280 [7.419762, 7.440317] | 0.9337x [0.9254, 0.9365] | 0.92% / 0.28% | absent |
| `serialize` / libc | I; 5/5 | 4.516807 [4.503310, 4.536530] | 7.422280 [7.419762, 7.440317] | 0.6085x [0.6053, 0.6114] | 0.74% / 0.28% | absent |
| `deserialize` / smp | I; 5/5 | 8.559099 [8.533298, 8.568129] | 22.248455 [22.196333, 22.298225] | 0.3847x [0.3827, 0.386] | 0.41% / 0.46% | absent |
| `deserialize` / libc | I; 5/5 | 19.322328 [19.306342, 19.336302] | 22.248455 [22.196333, 22.298225] | 0.8685x [0.8658, 0.8711] | 0.16% / 0.46% | absent |
| `deserialize-arena` / arena | I; 5/5 | 9.639884 [9.629569, 9.687994] | 22.248455 [22.196333, 22.298225] | 0.4333x [0.4319, 0.4365] | 0.61% / 0.46% | absent |
| `cardinality` / none | I; 5/5 | 0.000008 [0.000008, 0.000008] | 0.668287 [0.666223, 0.670259] | 1.129e-05x [1.126e-05, 1.133e-05] | 0.03% / 0.60% | absent |
| `rank` / none | F; 15/15 | 34.297236 [34.159424, 35.661236] | 31.374184 [31.329417, 31.499822] | 1.093x [1.084, 1.138] | 4.38% / 0.54% | unresolved |
| `select` / none | I; 5/5 | 28.277864 [28.211215, 28.682474] | 29.054613 [29.044586, 29.067905] | 0.9733x [0.9705, 0.9875] | 1.67% / 0.08% | absent |
| `rank-many` / none | F; 15/15 | 0.841025 [0.826390, 0.863903] | 0.943660 [0.938273, 0.951044] | 0.8912x [0.8689, 0.9207] | 4.46% / 1.35% | absent |
| `range-cardinality-small` / none | I; 5/5 | 38.036301 [37.966929, 38.138337] | 383.282794 [381.779940, 383.370891] | 0.09924x [0.09903, 0.0999] | 0.45% / 0.42% | absent |
| `range-cardinality-large` / none | I; 5/5 | 266.591261 [266.318969, 266.618002] | 442.245196 [442.185286, 442.297624] | 0.6028x [0.6021, 0.603] | 0.11% / 0.03% | absent |
| `flip` / smp | I; 5/5 | 0.001491 [0.001487, 0.001498] | 0.000888 [0.000886, 0.000895] | 1.68x [1.661, 1.691] | 0.79% / 0.96% | present |
| `flip` / libc | I; 5/5 | 0.001223 [0.001222, 0.001229] | 0.000888 [0.000886, 0.000895] | 1.378x [1.365, 1.387] | 0.63% / 0.96% | present |
| `remove-range` / smp | F; 15/30 | 0.000355 [0.000354, 0.000361] | 0.000557 [0.000556, 0.000606] | 0.6366x [0.584, 0.6484] | 1.89% / 8.94% | absent |
| `remove-range` / libc | F; 15/30 | 0.000306 [0.000305, 0.000325] | 0.000557 [0.000556, 0.000606] | 0.5497x [0.5033, 0.5838] | 6.44% / 8.94% | absent |
| `clone` / smp | I; 5/5 | 0.000863 [0.000854, 0.000873] | 0.000471 [0.000463, 0.000485] | 1.832x [1.762, 1.886] | 2.13% / 4.72% | present |
| `clone` / libc | I; 5/5 | 0.000683 [0.000675, 0.000687] | 0.000471 [0.000463, 0.000485] | 1.449x [1.391, 1.484] | 1.73% / 4.72% | present |

### Initial results for followed-up rows

These initial results are retained even when the follow-up is wider. A row can be retried because another variant triggered the rule. Trigger labels below apply to each variant, not to the row as a whole. Follow-up sample values are all in the linked JSON; no cluster or sample was discarded. Remaining spread is reported without assigning it to layout or host drift.

| Row / variant | rawr median [min, max] | CR median [min, max] | Ratio | R/C spread | Initial gap; variance flag |
| --- | --- | --- | ---: | --- | --- |
| `add-range` / smp | 0.001595 [0.001594, 0.001776] | 0.000922 [0.000919, 0.000935] | 1.729x | 11.43% / 1.72% | present; True |
| `add-range` / libc | 0.001307 [0.001305, 0.001311] | 0.000922 [0.000919, 0.000935] | 1.417x | 0.44% / 1.72% | present; False |
| `dense-or` / smp | 0.001347 [0.001318, 0.001495] | 0.000810 [0.000808, 0.000833] | 1.663x | 13.14% / 3.05% | present; True |
| `dense-or` / libc | 0.001095 [0.001093, 0.001102] | 0.000810 [0.000808, 0.000833] | 1.353x | 0.83% / 3.05% | present; False |
| `array-balanced-and-cardinality` / none | 0.260558 [0.258087, 0.266024] | 0.139944 [0.139516, 0.141478] | 1.862x | 3.05% / 1.40% | present; True |
| `array-skewed-and` / smp | 0.046751 [0.044955, 0.060520] | 0.066964 [0.066924, 0.067259] | 0.6982x | 33.29% / 0.50% | absent; True |
| `array-skewed-and` / libc | 0.062784 [0.062709, 0.064681] | 0.066964 [0.066924, 0.067259] | 0.9376x | 3.14% / 0.50% | absent; True |
| `array-skewed-and-cardinality` / none | 0.023145 [0.021741, 0.024557] | 0.025880 [0.025782, 0.026078] | 0.8943x | 12.17% / 1.14% | absent; True |
| `to-array` / none | 5.387264 [5.377337, 5.402826] | 4.853092 [4.846326, 4.907718] | 1.11x | 0.47% / 1.27% | unresolved; False |
| `rank` / none | 34.606150 [34.172845, 35.329129] | 31.399859 [31.302321, 31.407488] | 1.102x | 3.34% / 0.33% | unresolved; True |
| `rank-many` / none | 0.833773 [0.823503, 0.851008] | 0.943341 [0.940386, 0.946260] | 0.8839x | 3.30% / 0.62% | absent; True |
| `remove-range` / smp | 0.000358 [0.000355, 0.000376] | 0.000557 [0.000557, 0.000558] | 0.6433x | 6.00% / 0.27% | absent; True |
| `remove-range` / libc | 0.000305 [0.000305, 0.000310] | 0.000557 [0.000557, 0.000558] | 0.5479x | 1.62% / 0.27% | absent; False |

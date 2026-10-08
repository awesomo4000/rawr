<!-- SPDX-License-Identifier: MPL-2.0 -->

# Balanced-array AND attribution

Measured 10/08/2026 for spec 52-03. Diagnosis only; no production code, public API,
or canonical board row changed.

## Result

The string-comparison replacement A5 reduces kernel time by **28.1%** in the final
designated measurement. Its point estimate recovers **48.4%** of the A1-A2 gap,
but the full-range recovery interval is **43.45-52.39%**. The pre-registered
"at least half recovered" classification remains **inconclusive after its one
allowed retry**. The timing improvement itself is resolved: A5's maximum is below
A1's minimum. This does not clear `compareAny`, establish a hardware mechanism,
or authorize production SSE4.2 adoption.

The [52-02 inventory](skylake-inventory.md) supplied the required entry gate:
canonical SMP balanced AND was 2.037x CRoaring, with ratio interval
[1.956, 2.071], hence present. Eight of the 13 historical gap rows reproduced on
Skylake. These are host-scoped findings, not a Zen 4 decomposition.

## Build and process conditions

- Bare-metal Intel Core i5-6300U, Skylake, Linux 6.8.0-139-generic, glibc 2.39.
- Zig 0.16.0, ReleaseFast worker, ReleaseSafe correctness executable, native CPU.
- CRoaring AVX-512 disabled. This CPU has no AVX-512. AVX2 availability checked;
  A2/A4 call `intersect_vector16` / `intersect_vector16_cardinality` directly.
- CPU 3 affinity, sibling CPU 1 offline, turbo disabled, performance governor,
  2.4 GHz maximum. Affinity-controlled, not kernel-isolated. AC power.
- ASLR remained enabled at 2; THP remained `madvise`. Recorded policy matched
  before and after. During the definitive run, 35 CPU-3 telemetry samples recorded
  2400 MHz, 35-39 C, zero SMIs and zero throttle events.
- Source base `dc261ec` plus the benchmark-only additions committed with this
  report. Library code is unchanged from the 52-02 measurement.
- Worker SHA-256: `ec203e53528cc950517562b06123c9df7eccbd7e350f01fe4b8e061f0d902454`.
- Preflight SHA-256: `695b0d9b43c671bb2212a886ce994cbca82e73dddcad14bc7da6ea4f3b320992`.

Every arm runs in a fresh process. Each process measures three warmups and 21
timed batches, then reports the sorted median. Each batch repeats the entire
operation 16 times. Values below divide by 16, **not by 180**. Validation and
allocation accounting occur after timing. The scalar-oracle preflight is a
separate executable and process, run before launching any timing workers.

The initial dataset has five processes per arm. The follow-up has 15 per arm,
interleaved A1/A2/A5/A3/A4/B1/B2/B3. Its recovery interval straddled 50%, triggering
one 15-process-per-arm A1/A2/A5 retry. Total: 205 timing processes. The retry is
the designated recovery dataset; residuals use only the complete follow-up.
All per-process medians, accounting, digests and policy snapshots are retained in
[the results JSON](balanced-and-attribution-results.json).

## Fixture and arms

The balanced inputs each have 200 array containers, with 180 matching keys and
20 unmatched keys on either side. Each matched pair has 2048 values per operand
and 1024 output values. The fixture initializer creates all four canonical array
bitmaps first, then fills them, including the two unused skewed inputs.

Layer A preallocates and pre-touches distinct output buffers, with eight elements
of extra capacity for CRoaring. The kernels allocate nothing inside timing.
Only initialized output elements are checked. Every arm returns the same fixture
digest, `0x32020e7843771325`.

| Arm | Measured work |
| --- | --- |
| A1 | Shipped rawr intersection-write replay over all 180 pairs |
| A2 | CRoaring intersection-write replay over the same pairs |
| A3 | Shipped rawr intersection-cardinality replay |
| A4 | CRoaring intersection-cardinality replay |
| A5 | A1 loop with explicit/implicit string comparison replacing `compareAny` |
| B1 | rawr/SMP bitmap AND, including result teardown |
| B2 | CRoaring/libc bitmap AND, including result teardown |
| B3 | rawr/libc bitmap AND, including result teardown; reporting only |

Layer B retains the canonical timed operation and batch size. It is not the
canonical worker binary. In particular, the canonical preparation also fills
unrelated static random, sequential and query datasets before creating these
four bitmaps. The diagnostic omits that unrelated static initialization, which
does not allocate on the heap. Binary layout and call context also differ.
Consequently B1/B2's 2.446x is **not a new canonical ratio**, and this diagnostic
must not be subtracted from the earlier 2.037x board measurement. Quantitative
transfer to the canonical gap remains unverified.

## Measurements

Microseconds per whole operation, median [minimum, maximum] of process medians.
Spread is `(maximum - minimum) / median`. The complete follow-up is the dataset
for variance, cardinality comparisons and B-A residuals.

| Arm | Initial, 5 processes | Follow-up, 15 processes | Follow-up spread |
| --- | ---: | ---: | ---: |
| A1 | 383.704 [380.737, 385.353] | 382.993 [378.511, 385.445] | 1.81% |
| A2 | 160.665 [159.023, 161.431] | 160.263 [157.344, 163.613] | 3.91% |
| A5 | 276.233 [275.808, 277.867] | 275.056 [266.380, 279.729] | 4.85% |
| A3 | 261.797 [258.127, 264.664] | 260.904 [255.654, 262.788] | 2.73% |
| A4 | 112.009 [110.335, 113.941] | 108.701 [106.843, 112.919] | 5.59% |
| B1 | 415.682 [413.330, 417.360] | 412.111 [410.573, 457.403] | 11.36% |
| B2 | 169.186 [167.326, 170.950] | 168.480 [165.853, 171.608] | 3.42% |
| B3 | 973.338 [965.667, 974.429] | 967.257 [962.634, 982.232] | 2.03% |

| Final designated retry | Median [minimum, maximum], us | Spread |
| --- | ---: | ---: |
| A1 | 380.774 [378.902, 384.450] | 1.46% |
| A2 | 159.334 [155.896, 161.786] | 3.70% |
| A5 | 273.685 [270.707, 279.597] | 3.25% |

Recovery is `(A1-A5)/(A1-A2)`, with sign checks before division. The complete
follow-up yielded [43.31%, 55.41%]; the retry yields [43.45%, 52.39%]. Both
straddle the 50% threshold. The initial five-process interval was [45.45%,
49.95%]; it is retained, not substituted for the required follow-up or retry.
A5 still costs 1.718x A2 in the final retry.

In the complete follow-up, write replay is 2.390x and cardinality replay is
2.400x CRoaring. The cardinality gap persists. This is suggestive, not a separation
of write cost: these are separately compiled kernels with different scheduling,
loads and register allocation.

Whole-operation B-A residuals from that same follow-up are:

| Side | Median difference, us | Conservative range, us |
| --- | ---: | ---: |
| rawr/SMP, B1-A1 | 29.117 | [25.128, 78.892] |
| CRoaring/libc, B2-A2 | 8.217 | [2.240, 14.264] |

These are end-to-end-minus-replay residuals, not isolated construction time.
B1's 11.36% spread against A1's 1.81% suggests variability in what Layer B adds.
It does not prove allocator address sensitivity. The reference processes are
interleaved but sequential, not simultaneous controls.

## Accounting and emitted code

Post-timing accounting uses the actual operations. Rawr uses CountingAllocator;
CRoaring hooks delegate to libc. Layer A has no allocator argument or allocator
calls in the rawr kernels; CRoaring's post-timing hook counts are also zero.

| Arm | Alloc / free | Resize | Requested bytes | Logical payload bytes | Source-derived payload stores, bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 / A5 | 0 / 0 | 0 | 0 | 368640 | 368640 |
| A2 | 0 / 0 | 0 | 0 | 368640 | 737280 |
| A3 / A4 | 0 / 0 | 0 | 0 | 0 | 0 |
| B1 / B3 | 362 / 362 | 0 | 743600 | 368640 | 368640 |
| B2 | 362 / 362 | 0 | 745280 | 368640 | 737280 |

Payload stores are source-derived for this regular fixture, not measured memory
traffic. They exclude metadata and allocator writes. CRoaring stores a vector
even for an empty mask; rawr/A5 copy only matched elements. Both Layer B sides
allocate and free 362 times. Allocation count alone does not explain this gap.

Disassembly shows distinct batch symbols. A1/A5 batch instructions are identical
after symbol and address normalization, each calling its own SIMD function.
A1 uses eight broadcasts, eight word compares and seven ORs for `compareAny`.
A5 uses `vpcmpestrm` for vectors containing zero, then `vpcmpistrm`. Both retain
the shuffle, popcount, matched-length memcpy call, maximum-based advancement and
scalar tail. This checks the intended replacement in emitted code; it does not
identify which hardware effect accounts for the timing difference.

One unmeasured lead remains in that code: both rawr variants call
`compiler_rt.memcpy.memcpyFast` for each nonempty match block. This fixture has
128 such blocks per pair, or 23040 calls per operation. CRoaring stores its packed
vector directly. A separately specified full-mask copy/store experiment could
test that cost while retaining bounded writes. No such optimization was made or
measured here, and the cardinality comparison does not isolate its cost.

## Verification and provenance

The separate ReleaseSafe scalar-oracle executable passed 1401 cases: empty and
short inputs, vector boundaries, partial masks, zero, 65535, full 4096-value
inputs and 1000 seeded randomized cases. It checks all five Layer A arms.
All definitive workers passed their post-timing validation and accounting checks.

A final preflight audit added output poisoning before each write arm, so stale
answers from a previous arm cannot satisfy the next arm's element checks. The
strengthened preflight passed all 1401 cases in a separate post-campaign run.
Its SHA-256 is `8187142124226515270ca94de5838606862664d30f65dfa090d4346e69016532`.
The timing worker's SHA-256 remained unchanged. The results JSON retains the
preflight hash actually used before the campaign rather than rewriting history.

The emitted-code guard passed. Removing the implicit string comparison or the
candidate batch symbol from disposable disassembly copies made it fail.
The controller's sign/threshold controls passed. Recorded aggregates were
independently recomputed from the retained per-process medians.

On an independent Linux x86_64 host, ReleaseSafe verification passed all 37 build
steps: `test`, `test64`, `validate`, `validate64`, `difftest`, `difftest64`,
`check-32`, `check-docs`, `check-package`, and `check-portability`. Test summary:
488 passed, four architecture-specific skips. Package count remains 33. The
18-cell portability matrix and both AVX-512 build-option checks passed.

A first complete diagnostic campaign used a different fixture allocation order:
it initialized and filled each bitmap before creating the next. A source audit
caught the difference before adoption of its result. The initializer was fixed
and the entire protocol rerun, not just favorable cells. The first campaign is
superseded and no value from it enters the definitive calculations.

Raw local artifacts remain under gitignored `misc/`:

- `balanced-52-03-canonical-init/`: definitive worker logs and results.
- `rawr-52-03-final-disassembly.txt`: full definitive disassembly.
- `rawr-inventory-turbostat-ep7bwdby.txt`: definitive telemetry.
- `rawr-52-03-final-validation.log`: independent validation log.
- `balanced-52-03/`: superseded first campaign, preserved for provenance.

The committed JSON retains every definitive process median. The committed
[codegen excerpt](balanced-and-codegen.txt) retains the diagnostic symbols,
including upstream CRoaring code under its existing upstream terms; see
[third-party notices](../THIRD_PARTY_NOTICES.md).

## Reproduction and follow-up boundary

On a qualified x86_64 Linux host with AVX2 and SSE4.2:

```sh
zig build bench-balanced-attribution -Dcpu=native -j2
taskset -c 3 python3 scripts/run-balanced-attribution.py \
  --source-commit "$(git rev-parse HEAD)" --output misc/balanced-new-run
objdump -d --no-show-raw-insn zig-out/bin/bench_balanced_attribution > /tmp/balanced-codegen.txt
python3 scripts/check-balanced-codegen.py /tmp/balanced-codegen.txt
python3 scripts/run-balanced-attribution.py --self-test
```

Select an appropriate CPU and record host policy and telemetry rather than
assuming CPU 3 is quiet elsewhere. The build step is intentionally x86_64 Linux
only. The codegen guard pins this Zig/native diagnostic, not arbitrary compilers.

Any later production proposal must protect sparse, dense, balanced-array and
skewed-array AND on both hosts under every existing allocator variant. This
chunk neither changes that requirement nor claims those rows improved.

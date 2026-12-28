<!-- SPDX-License-Identifier: MPL-2.0 -->

# Allocators for temporary bitmap results

Rawr accepts caller-provided allocators. When a result is consumed and discarded
before the next operation, a fixed buffer or retained arena can reuse storage
without changing Rawr itself. Keep input bitmaps on an allocator with a separate
lifetime.

Use `FixedBufferAllocator` when an explicit memory budget fits the workload.
It cannot grow and returns `error.OutOfMemory` when exhausted. An
`ArenaAllocator` backed by `page_allocator` can grow; resetting with
`.retain_capacity` keeps backing storage for later operations. Check the reset
result and release the arena with `deinit` when the batch is finished.

## Runnable example

From the repository root, with Zig 0.17.1:

```sh
zig run -O safe --dep rawr -Mroot=examples/temporary_results.zig -Mrawr=src/roaring.zig
```

The [complete example](../examples/temporary_results.zig) repeatedly computes
ANDNOT using both strategies. Its helper destroys the result before returning
an independent count, so the caller can safely reset storage afterward:

```zig
fn differenceCount(allocator: std.mem.Allocator, left: *const Bitmap, right: *const Bitmap) !u64 {
    var result = try left.bitwiseDifference(allocator, right);
    defer result.deinit();
    return result.cardinality();
}

const count = try differenceCount(fixed.allocator(), &left, &right);
fixed.reset(); // The temporary result has already been destroyed.
```

Expected output:

```text
fixed-buffer total: 9
retained-arena total: 9
```

Destroy **every result before resetting**. A bitmap, iterator or borrowed slice
must not escape its scratch lifetime. A `defer result.deinit()` in an outer
scope does not make an earlier reset safe: that defer would run too late.
If a result must survive, clone it with its long-lived allocator before
destroying the temporary result and resetting storage. Separately allocated
serialization output follows the lifetime of its own allocator.

Do not reset storage while another operation or thread still uses it. Give
independent concurrent operations separate scratch contexts, or synchronize
their entire lifetimes. Individual frees do not generally reclaim all interior
arena/fixed-buffer space, so size buffers for actual highwater use, including
alignment and temporary growth, rather than only the final serialized size.

## What was measured

The 12/27/2026 experiment used the accepted `7f397c8` library with full ANDNOT on
US Census, Census1881 and WikiLeaks corpora, on Windows/x86-64 and macOS/aarch64.
Sources stayed on SMP. Timed work included result construction, cardinality,
destruction and per-result reset; initial scratch setup and final teardown
were outside timing. Each platform ran two fixed campaigns of five fresh
processes per cell, with either 3 or 384 warmup cycles and 21 timed cycles.

Fixed-buffer medians were lower than SMP in every tested allocator comparison,
though some ranges overlapped. Warmed-up US Census used about 39% less time on
Windows and 26–28% less on macOS. Arena gains were smaller and mixed: one
Windows Census short-warmup comparison was about 6% slower, with overlapping
ranges. Changing the benchmark harness also affected SMP timings, so these
allocator ratios compare modes within the same diagnostic executable.

The fixed buffer reserved 8 MiB but peaked at 305,696 bytes (about 299 KiB) on
these fixtures. Retained arena usable capacity reached 744,072 bytes (about
727 KiB), varying by platform and dataset. These exclude input bitmaps and are
not process RSS. Neither the benchmark's buffer limit nor the example's 16 KiB
buffer is a bound for arbitrary inputs.

This was not a broad operation-board test. It does not establish gains for OR,
AND, rank, serialization, long-lived results or shared concurrent scratch
storage. No allocator default or library algorithm changed. Warmup sensitivity
is part of the result: distinguish short-run and repeated-use measurements
instead of silently replacing one with the other.

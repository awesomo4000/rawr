// SPDX-License-Identifier: MPL-2.0
//! Spec 52-03. All validation and allocation accounting follow measurement.
const std = @import("std");
const rawr = @import("roaring.zig");
const kernels = @import("array_kernels.zig");
const candidate = @import("bench_balanced_candidate.zig");
const c = @import("c");
const clock = @import("bench_time.zig");
const Counting = @import("counting_allocator.zig").CountingAllocator;
const Bitmap = rawr.RoaringBitmap;
const alloc = std.heap.smp_allocator;
const Pair = c.rawr_balanced_pair;
const Arm = enum { A1, A2, A3, A4, A5, B1, B2, B3 };
const repetitions = 16; // Canonical array-balanced-and batch, for both layers.
const matched = 180;

const Sources = struct {
    raw: [4]Bitmap = undefined,
    cr: [4]*c.roaring_bitmap_t = undefined,
    c_side: bool,
    pairs: ?[]Pair = null,

    fn init(comptime arm: Arm) !Sources {
        var s = Sources{ .c_side = arm == .B2 };
        // Match the canonical initializer, including its two skewed fixtures.
        const starts = [_]usize{ 0, 20, 0, 20 };
        const lows = [_]usize{ 0, 1024, 2048, 0 };
        const cards = [_]usize{ 2048, 2048, 32, 4096 };
        for (0..4) |i| {
            if (s.c_side) s.cr[i] = c.roaring_bitmap_create() orelse return error.OutOfMemory else s.raw[i] = try Bitmap.init(alloc);
        }
        for (0..4) |i| {
            for (starts[i]..starts[i] + 200) |key| {
                for (lows[i]..lows[i] + cards[i]) |low| {
                    const value: u32 = @intCast((key << 16) | low);
                    if (s.c_side) c.roaring_bitmap_add(s.cr[i], value) else _ = try s.raw[i].add(value);
                }
            }
        }
        if (@backingInt(arm) <= @backingInt(Arm.A5)) {
            s.pairs = try alloc.alloc(Pair, matched);
            for (s.pairs.?, 0..) |*p, i| {
                const a = s.raw[0].containers[i + 20].getArray();
                const b = s.raw[1].containers[i].getArray();
                const output = try alloc.alloc(u16, 2056); // C may store eight lanes past logical end.
                @memset(output, 0);
                p.* = .{ .left = a.values.ptr, .left_len = a.cardinality, .right = b.values.ptr, .right_len = b.cardinality, .output = output.ptr, .capacity = output.len };
            }
        }
        return s;
    }
    fn deinit(s: *Sources) void {
        if (s.pairs) |pairs| {
            for (pairs) |p| alloc.free(p.output[0..p.capacity]);
            alloc.free(pairs);
        }
        if (s.c_side) {
            for (s.cr) |bm| c.roaring_bitmap_free(bm);
        } else {
            for (&s.raw) |*bm| bm.deinit();
        }
    }
};

noinline fn a1(pairs: []Pair) usize {
    var count: usize = 0;
    for (pairs) |p| count += @call(.always_inline, kernels.intersectWrite, .{ p.left[0..p.left_len], p.right[0..p.right_len], p.output[0..p.capacity] });
    return count;
}
noinline fn a3(pairs: []Pair) usize {
    var count: usize = 0;
    for (pairs) |p| count += @intCast(@call(.always_inline, kernels.intersectCard, .{ p.left[0..p.left_len], p.right[0..p.right_len] }));
    return count;
}
noinline fn a5(pairs: []Pair) usize {
    var count: usize = 0;
    for (pairs) |p| count += @call(.always_inline, candidate.intersectWrite, .{ p.left[0..p.left_len], p.right[0..p.right_len], p.output[0..p.capacity] });
    return count;
}
noinline fn bitmapRawr(s: *Sources, comptime backing: std.mem.Allocator) void {
    var result = s.raw[0].bitwiseAnd(backing, &s.raw[1]) catch @panic("allocation failed");
    defer result.deinit();
    std.mem.doNotOptimizeAway(&result);
}
noinline fn bitmapCR(s: *Sources) void {
    const result = c.roaring_bitmap_and(s.cr[0], s.cr[1]) orelse @panic("allocation failed");
    defer c.roaring_bitmap_free(result);
    std.mem.doNotOptimizeAway(result);
}
fn once(comptime arm: Arm, s: *Sources) void {
    switch (arm) {
        .A1 => std.mem.doNotOptimizeAway(a1(s.pairs.?)),
        .A2 => std.mem.doNotOptimizeAway(c.rawr_balanced_a2(s.pairs.?.ptr, s.pairs.?.len)),
        .A3 => std.mem.doNotOptimizeAway(a3(s.pairs.?)),
        .A4 => std.mem.doNotOptimizeAway(c.rawr_balanced_a4(s.pairs.?.ptr, s.pairs.?.len)),
        .A5 => std.mem.doNotOptimizeAway(a5(s.pairs.?)),
        .B1 => bitmapRawr(s, alloc),
        .B2 => bitmapCR(s),
        .B3 => bitmapRawr(s, std.heap.c_allocator),
    }
}
fn batch(comptime arm: Arm, s: *Sources) u64 {
    const start = clock.monotonicNanos();
    for (0..repetitions) |_| once(arm, s);
    return clock.monotonicNanos() - start;
}

fn hashValue(hash: u64, value: u32) u64 {
    return (hash ^ value) *% 1099511628211;
}
fn expectedDigest() u64 {
    var hash: u64 = 14695981039346656037;
    for (20..200) |key| for (1024..2048) |low| {
        hash = hashValue(hash, @intCast((key << 16) | low));
    };
    return hash;
}
fn validate(comptime arm: Arm, s: *Sources) !u64 {
    var hash: u64 = 14695981039346656037;
    var count: usize = 0;
    if (s.pairs) |pairs| {
        // Confirm fixture and output after timing; cardinality arms are also
        // checked independently by the preflight executable.
        for (pairs, 0..) |p, i| {
            if (p.left_len != 2048 or p.right_len != 2048 or s.raw[0].keys[i + 20] != i + 20 or s.raw[1].keys[i] != i + 20)
                return error.FixtureMismatch;
            const n = switch (arm) {
                .A1 => kernels.intersectWrite(p.left[0..p.left_len], p.right[0..p.right_len], p.output[0..p.capacity]),
                .A2 => c.rawr_balanced_a2(&p, 1),
                .A3 => @as(usize, @intCast(kernels.intersectCard(p.left[0..p.left_len], p.right[0..p.right_len]))),
                .A4 => c.rawr_balanced_a4(&p, 1),
                .A5 => candidate.intersectWrite(p.left[0..p.left_len], p.right[0..p.right_len], p.output[0..p.capacity]),
                else => unreachable,
            };
            if (n != 1024) return error.CardinalityMismatch;
            if (arm == .A3 or arm == .A4) {
                for (1024..2048) |low| hash = hashValue(hash, @intCast(((i + 20) << 16) | low));
            } else for (p.output[0..n], 0..) |v, j| {
                if (v != j + 1024) return error.ElementMismatch;
                hash = hashValue(hash, @intCast(((i + 20) << 16) | v));
            }
            count += n;
        }
    } else if (arm == .B2) {
        var stats: c.roaring_statistics_t = undefined;
        for (s.cr[0..2]) |bm| {
            c.roaring_bitmap_statistics(bm, &stats);
            if (stats.n_array_containers != 200 or stats.cardinality != 200 * 2048) return error.FixtureMismatch;
        }
        const result = c.roaring_bitmap_and(s.cr[0], s.cr[1]) orelse return error.OutOfMemory;
        defer c.roaring_bitmap_free(result);
        count = @intCast(c.roaring_bitmap_get_cardinality(result));
        if (count != matched * 1024) return error.CardinalityMismatch;
        const values = try alloc.alloc(u32, count);
        defer alloc.free(values);
        c.roaring_bitmap_to_uint32_array(result, values.ptr);
        for (values) |v| hash = hashValue(hash, v);
    } else {
        if (s.raw[0].size != 200 or s.raw[1].size != 200) return error.FixtureMismatch;
        var result = try s.raw[0].bitwiseAnd(alloc, &s.raw[1]);
        defer result.deinit();
        var it = result.iterator();
        while (it.next()) |v| {
            count += 1;
            hash = hashValue(hash, v);
        }
    }
    if (count != matched * 1024 or hash != expectedDigest()) return error.OutputMismatch;
    return hash;
}

fn account(comptime arm: Arm, s: *Sources) !void {
    var calls: u64 = 0;
    var frees: u64 = 0;
    var bytes: u64 = 0;
    var resizes: u64 = 0;
    if (arm == .B1 or arm == .B3) {
        var counter = Counting.init(if (arm == .B1) alloc else std.heap.c_allocator);
        var result = try s.raw[0].bitwiseAnd(counter.allocator(), &s.raw[1]);
        result.deinit();
        if (counter.stats.live_bytes != 0) return error.AccountingLeak;
        calls = counter.stats.alloc_calls;
        frees = counter.stats.free_calls;
        bytes = counter.stats.cumulative_bytes;
        resizes = counter.stats.resize_calls + counter.stats.remap_calls;
    } else {
        c.rawr_balanced_start_counting();
        once(arm, s);
        const stats = c.rawr_balanced_get_counts();
        calls = stats.allocations;
        frees = stats.frees;
        bytes = stats.bytes;
        resizes = stats.resizes;
        if (s.pairs != null and (calls != 0 or resizes != 0)) return error.LayerAAllocated;
    }
    const logical: u64 = if (arm == .A3 or arm == .A4) 0 else matched * 1024 * 2;
    // Payload stores only, not metadata writes. CR's regular fixture executes
    // 128 empty-mask plus 128 full-mask vector stores per matched pair.
    const stores: u64 = if (arm == .A2 or arm == .B2) matched * 256 * 16 else logical;
    clock.print("ACCOUNT\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ @tagName(arm), calls, frees, resizes, bytes, logical, stores });
}

fn run(comptime arm: Arm) !void {
    var sources = try Sources.init(arm);
    defer sources.deinit();
    for (0..3) |_| _ = batch(arm, &sources);
    var times: [21]u64 = undefined;
    for (&times) |*time| time.* = batch(arm, &sources);
    std.mem.sort(u64, &times, {}, std.sort.asc(u64));
    const digest = try validate(arm, &sources);
    try account(arm, &sources);
    clock.print("FIXTURE\tmatched=180\tleft=2048\tright=2048\tresult=1024\tunmatched-left=20\tunmatched-right=20\tdigest=0x{x}\n", .{digest});
    clock.print("RESULT\t{s}\t{d}\t{d}\n", .{ @tagName(arm), repetitions, times[10] });
}
pub fn main(init: std.process.Init) !void {
    if (comptime !@import("array_simd.zig").has_x86_simd or
        !std.Target.x86.featureSetHas(@import("builtin").cpu.features, .sse4_2))
        return error.RequiresCompiledX86SIMDAndSSE42;
    if (!c.rawr_balanced_avx2()) return error.RequiresAVX2;
    var args = try init.minimal.args.iterateAllocator(alloc);
    defer args.deinit();
    _ = args.skip();
    const name = args.next() orelse return error.MissingArm;
    if (args.next() != null) return error.ExtraArgument;
    if (std.mem.eql(u8, name, "--header")) {
        clock.printBenchEnvironment();
        clock.print("# protocol: 3w/21t median; batch=16; whole-operation units\n# CR branch: direct intersect_vector16/intersect_vector16_cardinality; AVX2 checked\n", .{});
        return;
    }
    inline for (@typeInfo(Arm).@"enum".field_names, @typeInfo(Arm).@"enum".field_values) |field_name, field_value| {
        if (std.mem.eql(u8, name, field_name)) return run(@fromBackingInt(@intCast(field_value)));
    }
    return error.UnknownArm;
}

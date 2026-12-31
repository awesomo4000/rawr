// SPDX-License-Identifier: MPL-2.0

const std = @import("std");
const array_simd = @import("array_simd.zig");

const skew_threshold = 64; // Scalar merge-vs-gallop crossover.
const x86_skew_threshold = 12; // Measured x86 SIMD-vs-gallop crossover.
const neon_skew_threshold = 40; // Measured AArch64 NEON-vs-gallop crossover.

pub const WriteKernel = *const fn ([]const u16, []const u16, []u16) usize;
pub const CardKernel = *const fn ([]const u16, []const u16) u64;
pub const BoolKernel = *const fn ([]const u16, []const u16) bool;

pub const WriteBenchKernel = struct {
    name: []const u8,
    func: WriteKernel,
};

pub const CardBenchKernel = struct {
    name: []const u8,
    func: CardKernel,
};

pub const BoolBenchKernel = struct {
    name: []const u8,
    func: BoolKernel,
};

pub const write_bench_kernels = if (array_simd.has_x86_simd)
    [_]WriteBenchKernel{
        .{ .name = "dispatch", .func = intersectWrite },
        .{ .name = "simd-x86", .func = array_simd.intersectWriteX86 },
        .{ .name = "gallop", .func = intersectWriteGallop },
        .{ .name = "merge", .func = intersectWriteMerge },
    }
else if (array_simd.has_neon)
    [_]WriteBenchKernel{
        .{ .name = "dispatch", .func = intersectWrite },
        .{ .name = "simd-neon", .func = array_simd.intersectWriteNeon },
        .{ .name = "gallop", .func = intersectWriteGallop },
        .{ .name = "merge", .func = intersectWriteMerge },
    }
else
    [_]WriteBenchKernel{
        .{ .name = "dispatch", .func = intersectWrite },
        .{ .name = "gallop", .func = intersectWriteGallop },
        .{ .name = "merge", .func = intersectWriteMerge },
    };

pub const card_bench_kernels = if (array_simd.has_x86_simd)
    [_]CardBenchKernel{
        .{ .name = "dispatch", .func = intersectCard },
        .{ .name = "simd-x86", .func = array_simd.intersectCardX86 },
        .{ .name = "gallop", .func = intersectCardGallop },
        .{ .name = "merge", .func = intersectCardMerge },
    }
else if (array_simd.has_neon)
    [_]CardBenchKernel{
        .{ .name = "dispatch", .func = intersectCard },
        .{ .name = "simd-neon", .func = array_simd.intersectCardNeon },
        .{ .name = "gallop", .func = intersectCardGallop },
        .{ .name = "merge", .func = intersectCardMerge },
    }
else
    [_]CardBenchKernel{
        .{ .name = "dispatch", .func = intersectCard },
        .{ .name = "gallop", .func = intersectCardGallop },
        .{ .name = "merge", .func = intersectCardMerge },
    };

pub const bool_bench_kernels = [_]BoolBenchKernel{
    .{ .name = "dispatch", .func = intersectBool },
    .{ .name = "gallop", .func = intersectBoolGallop },
    .{ .name = "merge", .func = intersectBoolMerge },
};

pub inline fn lowerBound(values: []const u16, target: u16) usize {
    var lo: usize = 0;
    var hi = values.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (values[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/// Find the first element in `arr[start..]` greater than or equal to `target`.
pub fn gallopSearch(arr: []const u16, target: u16, start: usize) usize {
    if (start >= arr.len) return arr.len;

    var step: usize = 1;
    var hi = start;
    while (hi < arr.len and arr[hi] < target) {
        hi += step;
        step *= 2;
    }
    if (hi > arr.len) hi = arr.len;

    var lo = if (step > 2) hi -| (step / 2) else start;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn orderedBySize(a: []const u16, b: []const u16) struct {
    small: []const u16,
    big: []const u16,
} {
    return if (a.len <= b.len)
        .{ .small = a, .big = b }
    else
        .{ .small = b, .big = a };
}

fn shouldGallop(a_len: usize, b_len: usize) bool {
    return shouldGallopAtRatio(a_len, b_len, skew_threshold);
}

fn shouldGallopWriteOrCard(a_len: usize, b_len: usize) bool {
    const threshold = if (array_simd.has_x86_simd)
        x86_skew_threshold
    else if (array_simd.has_neon)
        neon_skew_threshold
    else
        skew_threshold;
    return shouldGallopAtRatio(a_len, b_len, threshold);
}

fn shouldGallopAtRatio(a_len: usize, b_len: usize, threshold: u32) bool {
    const small: u32 = @intCast(@min(a_len, b_len));
    const big: u32 = @intCast(@max(a_len, b_len));
    return small * threshold <= big;
}

pub fn intersectWrite(a: []const u16, b: []const u16, out: []u16) usize {
    if (a.len >= 8 and b.len >= 8) {
        const ordered = orderedBySize(a, b);
        const first = ordered.big[0];
        const last = ordered.big[ordered.big.len - 1];
        // Sorted unique values fill the range when endpoint span equals length.
        if (@as(usize, last) - first + 1 == ordered.big.len) {
            return writeWithinRange(ordered.small, first, last, out);
        }
    }
    return if (shouldGallopWriteOrCard(a.len, b.len))
        intersectWriteGallop(a, b, out)
    else if (comptime array_simd.has_x86_simd)
        array_simd.intersectWriteX86(a, b, out)
    else if (comptime array_simd.has_neon)
        array_simd.intersectWriteNeon(a, b, out)
    else
        intersectWriteMerge(a, b, out);
}

noinline fn writeWithinRange(values: []const u16, first: u16, last: u16, out: []u16) usize {
    const small_first = values[0];
    const small_last = values[values.len - 1];
    if (small_last < first or small_first > last) return 0;
    const lo = if (small_first >= first) 0 else lowerBound(values, first);
    const hi = if (small_last <= last) values.len else lowerBound(values, last + 1);
    const count = hi - lo;
    std.mem.copyForwards(u16, out[0..count], values[lo..hi]);
    return count;
}

pub fn intersectWriteGallop(a: []const u16, b: []const u16, out: []u16) usize {
    const ordered = orderedBySize(a, b);
    std.debug.assert(out.len >= ordered.small.len);

    var count: usize = 0;
    var lo: usize = 0;
    for (ordered.small) |value| {
        lo = gallopSearch(ordered.big, value, lo);
        if (lo < ordered.big.len and ordered.big[lo] == value) {
            out[count] = value;
            count += 1;
            lo += 1;
        }
    }
    return count;
}

pub fn intersectWriteMerge(a: []const u16, b: []const u16, out: []u16) usize {
    std.debug.assert(out.len >= @min(a.len, b.len));

    var i: usize = 0;
    var j: usize = 0;
    var count: usize = 0;
    while (i < a.len and j < b.len) {
        const av = a[i];
        const bv = b[j];
        out[count] = av;
        count += @intFromBool(av == bv);
        i += @intFromBool(av <= bv);
        j += @intFromBool(bv <= av);
    }
    return count;
}

pub fn intersectCard(a: []const u16, b: []const u16) u64 {
    const ordered = orderedBySize(a, b);
    if (ordered.small.len == 0) return 0;
    const first = ordered.big[0];
    const last = ordered.big[ordered.big.len - 1];
    // Sorted unique values fill this range exactly when its span equals length.
    if (@as(usize, last) - first + 1 == ordered.big.len) {
        const small_first = ordered.small[0];
        const small_last = ordered.small[ordered.small.len - 1];
        if (small_last < first or small_first > last) return 0;
        const lo = if (small_first >= first) 0 else lowerBound(ordered.small, first);
        // last < small_last guarantees last + 1 cannot overflow u16.
        const hi = if (small_last <= last) ordered.small.len else lowerBound(ordered.small, last + 1);
        return hi - lo;
    }
    return if (shouldGallopWriteOrCard(a.len, b.len))
        intersectCardGallop(a, b)
    else if (comptime array_simd.has_x86_simd)
        array_simd.intersectCardX86(a, b)
    else if (comptime array_simd.has_neon)
        array_simd.intersectCardNeon(a, b)
    else
        intersectCardMerge(a, b);
}

fn expectCardinalityOracle(a: []const u16, b: []const u16) !void {
    var expected: u64 = 0;
    for (a) |av| {
        for (b) |bv| {
            if (av == bv) {
                expected += 1;
                break;
            }
        }
    }
    try std.testing.expectEqual(expected, intersectCard(a, b));
    try std.testing.expectEqual(expected, intersectCard(b, a));
}

fn expectWriteOracle(a: []const u16, b: []const u16) !void {
    const allocator = std.testing.allocator;
    const capacity = @min(a.len, b.len);
    const expected = try allocator.alloc(u16, capacity);
    defer allocator.free(expected);
    var count: usize = 0;
    for (a) |av| {
        for (b) |bv| {
            if (av == bv) {
                expected[count] = av;
                count += 1;
                break;
            }
        }
    }
    const guarded = try allocator.alloc(u16, capacity + 2);
    defer allocator.free(guarded);
    for (0..2) |order| {
        @memset(guarded, 0xa5c3);
        const actual = if (order == 0)
            intersectWrite(a, b, guarded[1 .. capacity + 1])
        else
            intersectWrite(b, a, guarded[1 .. capacity + 1]);
        try std.testing.expectEqualSlices(u16, expected[0..count], guarded[1 .. actual + 1]);
        try std.testing.expectEqual(@as(u16, 0xa5c3), guarded[0]);
        try std.testing.expectEqual(@as(u16, 0xa5c3), guarded[capacity + 1]);
    }
}

test "write intersection contiguous bounds and noncontiguous fallbacks" {
    var complete: [65536]u16 = undefined;
    for (&complete, 0..) |*value, i| value.* = @intCast(i);
    const sparse = [_]u16{ 0, 1, 7, 8, 17, 31, 32, 63, 64, 127, 255, 1024, 32768, 65533, 65534, 65535 };
    for ([_]usize{ 0, 1, 7, 8, 9, 16 }) |len| {
        try expectWriteOracle(sparse[0..len], &complete);
        try expectWriteOracle(sparse[0..len], complete[8..32]);
        try expectWriteOracle(sparse[0..len], complete[65528..]);
        try expectWriteOracle(sparse[0..len], complete[128..144]);
    }
    for ([_]usize{ 7, 8, 9, 31, 32, 33, 64 }) |len| {
        try expectWriteOracle(complete[0..len], complete[len / 2 .. len + len / 2]);
        try expectWriteOracle(complete[65536 - len ..], complete[65536 - 2 * len .. 65536 - len]);
        try expectWriteOracle(complete[65536 - len ..], complete[65536 - len ..]);
    }
    var gapped: [64]u16 = undefined;
    for (&gapped, 0..) |*value, i| value.* = @intCast(2 * i);
    try expectWriteOracle(&gapped, complete[32..96]);
    try expectWriteOracle(gapped[0..32], gapped[16..48]);
}

test "contiguous write shortcut supports compacting an input in place" {
    var input: [32]u16 = undefined;
    var range: [32]u16 = undefined;
    for (0..2) |order| {
        for (&input, &range, 0..) |*a, *b, i| {
            a.* = @intCast(i);
            b.* = @intCast(i + 8);
        }
        const count = if (order == 0)
            intersectWrite(&input, &range, &input)
        else
            intersectWrite(&range, &input, &input);
        try std.testing.expectEqual(@as(usize, 24), count);
        for (input[0..count], 8..) |value, expected| try std.testing.expectEqual(@as(u16, @intCast(expected)), value);
    }
}

test "cardinality contiguous shortcut exhaustive subsets and maximum endpoints" {
    var a: [8]u16 = undefined;
    var b: [8]u16 = undefined;
    for ([_]u16{ 0, 65528 }) |offset| {
        for (0..256) |mask_a| {
            var a_len: usize = 0;
            for (0..8) |bit| {
                if (mask_a & (@as(usize, 1) << @intCast(bit)) != 0) {
                    a[a_len] = offset + @as(u16, @intCast(bit));
                    a_len += 1;
                }
            }
            for (0..256) |mask_b| {
                var b_len: usize = 0;
                for (0..8) |bit| {
                    if (mask_b & (@as(usize, 1) << @intCast(bit)) != 0) {
                        b[b_len] = offset + @as(u16, @intCast(bit));
                        b_len += 1;
                    }
                }
                try expectCardinalityOracle(a[0..a_len], b[0..b_len]);
            }
        }
    }
}

test "cardinality contiguous shortcut sparse spanning and complete u16 range" {
    var complete: [65536]u16 = undefined;
    for (&complete, 0..) |*value, i| value.* = @intCast(i);
    const sparse = [_]u16{ 0, 1, 20, 8192, 32768, 65534, 65535 };
    try expectCardinalityOracle(&sparse, &complete);
    try expectCardinalityOracle(&sparse, complete[1..65535]);
    try expectCardinalityOracle(&sparse, complete[2..8192]);
    try expectCardinalityOracle(&sparse, complete[8192..32769]);
    try expectCardinalityOracle(&sparse, complete[65528..]);
}

pub fn intersectCardGallop(a: []const u16, b: []const u16) u64 {
    const ordered = orderedBySize(a, b);
    if (ordered.small.len == 0) return 0;

    var count: u64 = 0;
    var small_index: usize = 0;
    var big_index: usize = 0;
    var small_value = ordered.small[small_index];
    var big_value = ordered.big[big_index];

    while (true) {
        if (big_value < small_value) {
            big_index = advanceUntilCard(ordered.big, big_index, small_value);
            if (big_index == ordered.big.len) break;
            big_value = ordered.big[big_index];
        } else if (small_value < big_value) {
            small_index += 1;
            if (small_index == ordered.small.len) break;
            small_value = ordered.small[small_index];
        } else {
            count += 1;
            small_index += 1;
            if (small_index == ordered.small.len) break;
            small_value = ordered.small[small_index];
            big_index = advanceUntilCard(ordered.big, big_index, small_value);
            if (big_index == ordered.big.len) break;
            big_value = ordered.big[big_index];
        }
    }
    return count;
}

inline fn advanceUntilCard(values: []const u16, position: usize, target: u16) usize {
    var lower = position + 1;
    if (lower >= values.len or values[lower] >= target) return lower;

    var span: usize = 1;
    while (span < values.len - lower and values[lower + span] < target) {
        span *= 2;
    }

    var upper = if (span < values.len - lower) lower + span else values.len - 1;
    if (values[upper] == target) return upper;
    if (values[upper] < target) return values.len;

    lower += span / 2;
    while (lower + 1 != upper) {
        const middle = lower + (upper - lower) / 2;
        if (values[middle] == target) return middle;
        if (values[middle] < target) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    return upper;
}

pub fn intersectCardMerge(a: []const u16, b: []const u16) u64 {
    var i: usize = 0;
    var j: usize = 0;
    var count: u64 = 0;
    while (i < a.len and j < b.len) {
        const av = a[i];
        const bv = b[j];
        count += @intFromBool(av == bv);
        i += @intFromBool(av <= bv);
        j += @intFromBool(bv <= av);
    }
    return count;
}

pub fn intersectBool(a: []const u16, b: []const u16) bool {
    return if (shouldGallop(a.len, b.len))
        intersectBoolGallop(a, b)
    else
        intersectBoolMerge(a, b);
}

pub fn intersectBoolGallop(a: []const u16, b: []const u16) bool {
    const ordered = orderedBySize(a, b);

    var lo: usize = 0;
    for (ordered.small) |value| {
        lo = gallopSearch(ordered.big, value, lo);
        if (lo < ordered.big.len and ordered.big[lo] == value) return true;
    }
    return false;
}

pub fn intersectBoolMerge(a: []const u16, b: []const u16) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len and j < b.len) {
        const av = a[i];
        const bv = b[j];
        if (av == bv) return true;
        i += @intFromBool(av < bv);
        j += @intFromBool(bv < av);
    }
    return false;
}

test "gallop and merge intersection kernels agree" {
    const a = [_]u16{ 1, 3, 5, 7, 9, 1000 };
    const b = [_]u16{ 0, 3, 4, 7, 10, 1000, 2000 };
    var gallop_out: [a.len]u16 = undefined;
    var merge_out: [a.len]u16 = undefined;

    const gallop_len = intersectWriteGallop(&a, &b, &gallop_out);
    const merge_len = intersectWriteMerge(&a, &b, &merge_out);
    try std.testing.expectEqual(gallop_len, merge_len);
    try std.testing.expectEqualSlices(u16, gallop_out[0..gallop_len], merge_out[0..merge_len]);
    try std.testing.expectEqual(@as(u64, gallop_len), intersectCardGallop(&a, &b));
    try std.testing.expectEqual(@as(u64, merge_len), intersectCardMerge(&a, &b));
    try std.testing.expect(intersectBoolGallop(&a, &b));
    try std.testing.expect(intersectBoolMerge(&a, &b));
}

test "intersection kernels handle empty and disjoint inputs" {
    const empty = [_]u16{};
    const a = [_]u16{ 1, 2, 3 };
    const b = [_]u16{ 4, 5, 6 };
    var out: [3]u16 = undefined;

    try std.testing.expectEqual(@as(usize, 0), intersectWriteGallop(&empty, &a, out[0..0]));
    try std.testing.expectEqual(@as(usize, 0), intersectWriteMerge(&a, &b, &out));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&empty, &a));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&a, &empty));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&empty, &empty));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&a, &b));
    try std.testing.expectEqual(@as(u64, 0), intersectCardMerge(&a, &b));
    try std.testing.expect(!intersectBoolGallop(&a, &b));
    try std.testing.expect(!intersectBoolMerge(&a, &b));
}

test "cardinality gallop handles singleton and reversed inputs" {
    const singleton_hit = [_]u16{7};
    const singleton_miss = [_]u16{8};
    const values = [_]u16{ 1, 3, 7, 9, 1000 };

    try std.testing.expectEqual(@as(u64, 1), intersectCardGallop(&singleton_hit, &singleton_hit));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&singleton_hit, &singleton_miss));
    try std.testing.expectEqual(@as(u64, 1), intersectCardGallop(&singleton_hit, &values));
    try std.testing.expectEqual(@as(u64, 1), intersectCardGallop(&values, &singleton_hit));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&singleton_miss, &values));
    try std.testing.expectEqual(@as(u64, 0), intersectCardGallop(&values, &singleton_miss));

    const a = [_]u16{ 1, 2, 7, 20, 100, 1000 };
    const b = [_]u16{ 0, 2, 3, 7, 8, 20, 21, 1000, 2000 };
    const expected = intersectCardMerge(&a, &b);
    try std.testing.expectEqual(expected, intersectCardGallop(&a, &b));
    try std.testing.expectEqual(expected, intersectCardGallop(&b, &a));
}

test "intersection dispatch uses gallop at inclusive skew boundary" {
    try std.testing.expect(shouldGallop(1, 64));
    try std.testing.expect(shouldGallop(64, 1));
    try std.testing.expect(shouldGallop(0, 64));
    try std.testing.expect(!shouldGallop(1, 63));
    try std.testing.expect(!shouldGallop(64, 64));
}

test "intersection dispatch shapes agree with reference kernels" {
    const a = [_]u16{ 1, 3, 5, 7, 9, 1000 };
    const b = [_]u16{ 0, 3, 4, 7, 10, 1000, 2000 };
    var dispatch_out: [a.len]u16 = undefined;
    var reference_out: [a.len]u16 = undefined;

    const dispatch_len = intersectWrite(&a, &b, &dispatch_out);
    const reference_len = intersectWriteMerge(&a, &b, &reference_out);
    try std.testing.expectEqual(reference_len, dispatch_len);
    try std.testing.expectEqualSlices(u16, reference_out[0..reference_len], dispatch_out[0..dispatch_len]);
    try std.testing.expectEqual(@as(u64, reference_len), intersectCard(&a, &b));
    try std.testing.expectEqual(reference_len != 0, intersectBool(&a, &b));
}

test "lower bound handles hits misses and insertion points" {
    const keys = [_]u16{ 2, 6, 10, 14 };

    try std.testing.expectEqual(@as(usize, 0), lowerBound(&keys, 1));
    try std.testing.expectEqual(@as(usize, 0), lowerBound(&keys, 2));
    try std.testing.expectEqual(@as(usize, 2), lowerBound(&keys, 7));
    try std.testing.expectEqual(@as(usize, 3), lowerBound(&keys, 14));
    try std.testing.expectEqual(@as(usize, keys.len), lowerBound(&keys, 15));
}

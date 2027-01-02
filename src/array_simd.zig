// SPDX-License-Identifier: MPL-2.0

const std = @import("std");
const builtin = @import("builtin");

pub const has_x86_simd = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx) and
    std.Target.x86.featureSetHas(builtin.cpu.features, .ssse3);
pub const has_neon = builtin.cpu.arch == .aarch64 and
    std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon);

fn genShuffleEntry(comptime mask: u8) [16]u8 {
    var entry: [16]u8 = @splat(0xff);
    var out: usize = 0;
    inline for (0..8) |lane| {
        if (mask & (1 << lane) != 0) {
            entry[out * 2] = @intCast(lane * 2);
            entry[out * 2 + 1] = @intCast(lane * 2 + 1);
            out += 1;
        }
    }
    return entry;
}

pub const shuffle_mask16: [256][16]u8 = blk: {
    @setEvalBranchQuota(10_000);
    var table: [256][16]u8 = undefined;
    for (&table, 0..) |*entry, mask| {
        entry.* = genShuffleEntry(@intCast(mask));
    }
    break :blk table;
};

inline fn compareAny(comptime movemask8: anytype, a: @Vector(8, u16), b: @Vector(8, u16)) u8 {
    var matches: @Vector(8, bool) = @splat(false);
    inline for (0..8) |lane| {
        matches = matches | (a == @as(@Vector(8, u16), @splat(b[lane])));
    }
    return movemask8(matches);
}

inline fn movemaskX86(matches: @Vector(8, bool)) u8 {
    return @bitCast(matches);
}

inline fn movemaskNeon(matches: @Vector(8, bool)) u8 {
    return @bitCast(matches);
}

inline fn shuffleX86(value: @Vector(16, u8), mask: [16]u8) @Vector(16, u8) {
    const mask_vector: @Vector(16, u8) = mask;
    return asm ("vpshufb %[mask], %[value], %[out]"
        : [out] "=x" (-> @Vector(16, u8)),
        : [value] "x" (value),
          [mask] "x" (mask_vector),
    );
}

inline fn shuffleNeon(value: @Vector(16, u8), mask: [16]u8) @Vector(16, u8) {
    const mask_vector: @Vector(16, u8) = mask;
    return asm ("tbl %[out].16b, { %[value].16b }, %[mask].16b"
        : [out] "=w" (-> @Vector(16, u8)),
        : [value] "w" (value),
          [mask] "w" (mask_vector),
    );
}

fn intersectWriteSimd(
    comptime shuffle: anytype,
    comptime movemask8: anytype,
    a: []const u16,
    b: []const u16,
    out: []u16,
) usize {
    std.debug.assert(out.len >= @min(a.len, b.len));

    var ia: usize = 0;
    var ib: usize = 0;
    var count: usize = 0;
    const block_end_a = a.len & ~@as(usize, 7);
    const block_end_b = b.len & ~@as(usize, 7);

    while (ia < block_end_a and ib < block_end_b) {
        const va: @Vector(8, u16) = a[ia..][0..8].*;
        const vb: @Vector(8, u16) = b[ib..][0..8].*;
        const mask = compareAny(movemask8, va, vb);
        if (mask != 0) {
            const packed_bytes = shuffle(@bitCast(va), shuffle_mask16[mask]);
            const scratch: [8]u16 = @bitCast(packed_bytes);
            const matched: usize = @popCount(mask);
            std.debug.assert(count + matched <= out.len);
            @memcpy(out[count..][0..matched], scratch[0..matched]);
            count += matched;
        }

        const max_a = a[ia + 7];
        const max_b = b[ib + 7];
        if (max_a <= max_b) ia += 8;
        if (max_b <= max_a) ib += 8;
    }

    count += intersectWriteTail(a[ia..], b[ib..], out[count..]);
    return count;
}

fn intersectCardSimd(comptime movemask8: anytype, a: []const u16, b: []const u16) u64 {
    var ia: usize = 0;
    var ib: usize = 0;
    var count: u64 = 0;
    const block_end_a = a.len & ~@as(usize, 7);
    const block_end_b = b.len & ~@as(usize, 7);

    while (ia < block_end_a and ib < block_end_b) {
        const va: @Vector(8, u16) = a[ia..][0..8].*;
        const vb: @Vector(8, u16) = b[ib..][0..8].*;
        count += @popCount(compareAny(movemask8, va, vb));

        const max_a = a[ia + 7];
        const max_b = b[ib + 7];
        if (max_a <= max_b) ia += 8;
        if (max_b <= max_a) ib += 8;
    }

    return count + intersectCardTail(a[ia..], b[ib..]);
}

pub fn intersectWriteX86(a: []const u16, b: []const u16, out: []u16) usize {
    if (comptime !has_x86_simd) unreachable;
    return intersectWriteSimd(shuffleX86, movemaskX86, a, b, out);
}

pub fn intersectCardX86(a: []const u16, b: []const u16) u64 {
    if (comptime !has_x86_simd) unreachable;
    return intersectCardSimd(movemaskX86, a, b);
}

/// Sorted unique inputs; output is disjoint from both with capacity at least a.len.
/// Packed stores may touch unused output lanes, but never exceed that capacity.
pub fn differenceWriteX86(a: []const u16, b: []const u16, out: []u16) usize {
    if (comptime !has_x86_simd) unreachable;
    std.debug.assert(out.len >= a.len);
    var ia: usize = 0;
    var ib: usize = 0;
    var count: usize = 0;
    var matched: u8 = 0;
    while (ia + 8 <= a.len and ib + 8 <= b.len) {
        const va: @Vector(8, u16) = a[ia..][0..8].*;
        const vb: @Vector(8, u16) = b[ib..][0..8].*;
        matched |= compareAny(movemaskX86, va, vb);
        const max_a = a[ia + 7];
        const max_b = b[ib + 7];
        if (max_a <= max_b) {
            count += writeDifferenceBlock(va, ~matched, out[count..]);
            ia += 8;
            matched = 0;
        }
        if (max_b <= max_a) ib += 8;
    }
    // A left block can span several right blocks. Preserve its accumulated
    // matches when the right input reaches its short tail.
    if (matched != 0) {
        const va: @Vector(8, u16) = a[ia..][0..8].*;
        for (b[ib..]) |v| matched |= movemaskX86(va == @as(@Vector(8, u16), @splat(v)));
        count += writeDifferenceBlock(va, ~matched, out[count..]);
        ia += 8;
    }
    return count + differenceWriteTail(a[ia..], b[ib..], out[count..]);
}

inline fn writeDifferenceBlock(value: @Vector(8, u16), keep: u8, out: []u16) usize {
    if (keep == 0) return 0;
    const compacted: [8]u16 = @bitCast(shuffleX86(@bitCast(value), shuffle_mask16[keep]));
    // count <= consumed left values, so each complete left block has eight
    // available output slots even when earlier blocks compacted heavily.
    out[0..8].* = compacted;
    return @popCount(keep);
}

fn differenceWriteTail(a: []const u16, b: []const u16, out: []u16) usize {
    var ia: usize = 0;
    var ib: usize = 0;
    var count: usize = 0;
    while (ia < a.len and ib < b.len) {
        if (a[ia] < b[ib]) {
            out[count] = a[ia];
            count += 1;
            ia += 1;
        } else if (a[ia] == b[ib]) {
            ia += 1;
            ib += 1;
        } else ib += 1;
    }
    @memcpy(out[count..][0 .. a.len - ia], a[ia..]);
    return count + a.len - ia;
}

pub fn intersectWriteNeon(a: []const u16, b: []const u16, out: []u16) usize {
    if (comptime !has_neon) unreachable;
    return intersectWriteSimd(shuffleNeon, movemaskNeon, a, b, out);
}

pub fn intersectCardNeon(a: []const u16, b: []const u16) u64 {
    if (comptime !has_neon) unreachable;
    return intersectCardSimd(movemaskNeon, a, b);
}

fn intersectWriteTail(a: []const u16, b: []const u16, out: []u16) usize {
    var ia: usize = 0;
    var ib: usize = 0;
    var count: usize = 0;
    while (ia < a.len and ib < b.len) {
        const av = a[ia];
        const bv = b[ib];
        if (av == bv) {
            out[count] = av;
            count += 1;
        }
        ia += @intFromBool(av <= bv);
        ib += @intFromBool(bv <= av);
    }
    return count;
}

fn intersectCardTail(a: []const u16, b: []const u16) u64 {
    var ia: usize = 0;
    var ib: usize = 0;
    var count: u64 = 0;
    while (ia < a.len and ib < b.len) {
        const av = a[ia];
        const bv = b[ib];
        count += @intFromBool(av == bv);
        ia += @intFromBool(av <= bv);
        ib += @intFromBool(bv <= av);
    }
    return count;
}

test "x86 SIMD intersection handles block boundaries and tails" {
    if (!has_x86_simd) return error.SkipZigTest;

    const a = [_]u16{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32 };
    const b = [_]u16{ 1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30, 33 };
    const expected = [_]u16{ 2, 6, 10, 14, 18, 22, 26, 30 };
    var out: [a.len]u16 = undefined;

    const len = intersectWriteX86(&a, &b, &out);
    try std.testing.expectEqualSlices(u16, &expected, out[0..len]);
    try std.testing.expectEqual(@as(u64, expected.len), intersectCardX86(&a, &b));
}

test "x86 SIMD intersection matches scalar randomized inputs" {
    if (!has_x86_simd) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x11_05_51_4d_44);
    var values_a: [4096]u16 = undefined;
    var values_b: [4096]u16 = undefined;
    var expected: [4096]u16 = undefined;
    var actual: [4096]u16 = undefined;
    var present_a: [1 << 16]bool = undefined;
    var present_b: [1 << 16]bool = undefined;

    for (0..1000) |iteration| {
        const len_a = if (iteration < 80) iteration % 40 else prng.random().uintLessThan(usize, values_a.len + 1);
        const len_b = if (iteration < 80) (iteration * 7) % 40 else prng.random().uintLessThan(usize, values_b.len + 1);
        fillExactSorted(prng.random(), values_a[0..len_a], &present_a);
        fillExactSorted(prng.random(), values_b[0..len_b], &present_b);

        const expected_len = intersectWriteTail(values_a[0..len_a], values_b[0..len_b], &expected);
        const actual_len = intersectWriteX86(values_a[0..len_a], values_b[0..len_b], &actual);
        try std.testing.expectEqual(expected_len, actual_len);
        try std.testing.expectEqualSlices(u16, expected[0..expected_len], actual[0..actual_len]);
        try std.testing.expectEqual(@as(u64, expected_len), intersectCardX86(values_a[0..len_a], values_b[0..len_b]));
    }
}

test "NEON intersection handles block boundaries and tails" {
    if (!has_neon) return error.SkipZigTest;

    const a = [_]u16{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32 };
    const b = [_]u16{ 1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30, 33 };
    const expected = [_]u16{ 2, 6, 10, 14, 18, 22, 26, 30 };
    var out: [a.len]u16 = undefined;

    const len = intersectWriteNeon(&a, &b, &out);
    try std.testing.expectEqualSlices(u16, &expected, out[0..len]);
    try std.testing.expectEqual(@as(u64, expected.len), intersectCardNeon(&a, &b));
}

test "NEON intersection matches scalar randomized inputs" {
    if (!has_neon) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x11_06_4e_45_4f_4e);
    var values_a: [4096]u16 = undefined;
    var values_b: [4096]u16 = undefined;
    var expected: [4096]u16 = undefined;
    var actual: [4096]u16 = undefined;
    var present_a: [1 << 16]bool = undefined;
    var present_b: [1 << 16]bool = undefined;

    for (0..1000) |iteration| {
        const len_a = if (iteration < 80) iteration % 40 else prng.random().uintLessThan(usize, values_a.len + 1);
        const len_b = if (iteration < 80) (iteration * 7) % 40 else prng.random().uintLessThan(usize, values_b.len + 1);
        fillExactSorted(prng.random(), values_a[0..len_a], &present_a);
        fillExactSorted(prng.random(), values_b[0..len_b], &present_b);

        const expected_len = intersectWriteTail(values_a[0..len_a], values_b[0..len_b], &expected);
        const actual_len = intersectWriteNeon(values_a[0..len_a], values_b[0..len_b], &actual);
        try std.testing.expectEqual(expected_len, actual_len);
        try std.testing.expectEqualSlices(u16, expected[0..expected_len], actual[0..actual_len]);
        try std.testing.expectEqual(@as(u64, expected_len), intersectCardNeon(values_a[0..len_a], values_b[0..len_b]));
    }
}

fn fillExactSorted(random: std.Random, out: []u16, present: *[1 << 16]bool) void {
    @memset(present, false);

    var count: usize = 0;
    while (count < out.len) {
        const value = random.int(u16);
        if (!present[value]) {
            present[value] = true;
            count += 1;
        }
    }

    count = 0;
    for (present, 0..) |is_present, value| {
        if (is_present) {
            out[count] = @intCast(value);
            count += 1;
        }
    }
}

test "x86 difference packs every lane mask within output capacity" {
    if (!has_x86_simd) return error.SkipZigTest;
    const a = [_]u16{ 10, 20, 30, 40, 50, 60, 70, 80 };
    for (0..256) |mask| {
        var b: [8]u16 = undefined;
        var expected: [8]u16 = undefined;
        var bn: usize = 0;
        var en: usize = 0;
        for (a, 0..) |v, lane| {
            if ((mask & (@as(usize, 1) << @intCast(lane))) != 0) {
                b[bn] = v;
                bn += 1;
            } else {
                expected[en] = v;
                en += 1;
            }
        }
        for (bn..8) |i| b[i] = @intCast(200 + i);
        var guarded: [10]u16 = @splat(0xaaaa);
        const n = differenceWriteX86(&a, &b, guarded[1..9]);
        try std.testing.expectEqualSlices(u16, expected[0..en], guarded[1..][0..n]);
        try std.testing.expectEqual(@as(u16, 0xaaaa), guarded[0]);
        try std.testing.expectEqual(@as(u16, 0xaaaa), guarded[9]);
    }
}

test "x86 difference retains matches across right blocks and tails" {
    if (!has_x86_simd) return error.SkipZigTest;
    const a = [_]u16{
        0,
        8,
        16,
        24,
        32,
        40,
        48,
        65535,
    };
    var b: [50]u16 = undefined;
    for (&b, 0..) |*v, i| v.* = @intCast(i);
    var out: [8]u16 = undefined;
    for (0..51) |len| {
        var expected: [8]u16 = undefined;
        var n: usize = 0;
        for (a) |v| if (v >= len) {
            expected[n] = v;
            n += 1;
        };
        const actual = differenceWriteX86(&a, b[0..len], &out);
        try std.testing.expectEqualSlices(u16, expected[0..n], out[0..actual]);
    }
    const n = differenceWriteX86(&a, &a, &out);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "x86 difference agrees with independent membership oracle" {
    if (!has_x86_simd) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0xd1ff_79_02);
    var a: [4096]u16 = undefined;
    var b: [4096]u16 = undefined;
    var present_a: [65536]bool = undefined;
    var present_b: [65536]bool = undefined;
    var expected: [4096]u16 = undefined;
    var guarded: [4098]u16 = undefined;
    for (0..600) |iteration| {
        const an = if (iteration < 100) iteration % 33 else prng.random().uintLessThan(usize, 4097);
        const bn = if (iteration < 100) (iteration * 7) % 33 else prng.random().uintLessThan(usize, 4097);
        fillExactSorted(prng.random(), a[0..an], &present_a);
        fillExactSorted(prng.random(), b[0..bn], &present_b);
        var en: usize = 0;
        for (a[0..an]) |v| if (!present_b[v]) {
            expected[en] = v;
            en += 1;
        };
        @memset(&guarded, 0xaaaa);
        const n = differenceWriteX86(a[0..an], b[0..bn], guarded[1..][0..an]);
        try std.testing.expectEqualSlices(u16, expected[0..en], guarded[1..][0..n]);
        try std.testing.expectEqual(@as(u16, 0xaaaa), guarded[0]);
        try std.testing.expectEqual(@as(u16, 0xaaaa), guarded[an + 1]);
    }
}

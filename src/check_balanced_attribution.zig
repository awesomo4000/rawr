// SPDX-License-Identifier: MPL-2.0
const std = @import("std");
const kernels = @import("array_kernels.zig");
const candidate = @import("bench_balanced_candidate.zig");
const c = @import("c");

fn poison(output: []u16, expected: []const u16) void {
    @memset(output, 0xaaaa);
    // Every expected element must be overwritten, even if an earlier arm passed.
    for (expected, 0..) |value, i| output[i] = ~value;
}

fn check(a: []const u16, b: []const u16) !void {
    var expected: [4096]u16 = undefined;
    var output: [4104]u16 = undefined;
    var n: usize = 0;
    for (a) |v| {
        for (b) |w| {
            if (v == w) {
                expected[n] = v;
                n += 1;
                break;
            }
        }
    }
    const p = c.rawr_balanced_pair{ .left = a.ptr, .left_len = a.len, .right = b.ptr, .right_len = b.len, .output = &output, .capacity = output.len };
    poison(&output, expected[0..n]);
    const a1 = kernels.intersectWrite(a, b, &output);
    if (a1 != n or !std.mem.eql(u16, expected[0..n], output[0..n])) return error.A1Mismatch;
    poison(&output, expected[0..n]);
    const a2 = c.rawr_balanced_a2(&p, 1);
    if (a2 != n or !std.mem.eql(u16, expected[0..n], output[0..n])) return error.A2Mismatch;
    poison(&output, expected[0..n]);
    const a5 = candidate.intersectWrite(a, b, &output);
    if (a5 != n or !std.mem.eql(u16, expected[0..n], output[0..n])) return error.A5Mismatch;
    if (kernels.intersectCard(a, b) != n or c.rawr_balanced_a4(&p, 1) != n) return error.CardMismatch;
}

pub fn main() !void {
    if (!c.rawr_balanced_avx2()) return error.RequiresAVX2;
    const edge = [_]u16{ 0, 1, 3, 5, 8, 9, 11, 13, 16, 22, 29, 32, 42, 53, 64, 255, 1024, 65534, 65535 };
    const other = [_]u16{ 0, 2, 3, 6, 7, 9, 10, 13, 15, 22, 30, 32, 41, 53, 63, 254, 1024, 65533, 65535 };
    for (0..edge.len + 1) |i| for (0..other.len + 1) |j| {
        try check(edge[0..i], other[0..j]);
    };
    var a: [4096]u16 = undefined;
    var b: [4096]u16 = undefined;
    for (&a, &b, 0..) |*av, *bv, i| {
        av.* = @intCast(i * 2);
        bv.* = @intCast(i * 3);
    }
    try check(&a, &b);
    const seed = 0x52_03_a551;
    var prng = std.Random.DefaultPrng.init(seed);
    for (0..1000) |_| {
        const na = prng.random().uintLessThan(usize, 513);
        const nb = prng.random().uintLessThan(usize, 513);
        for (a[0..na]) |*v| v.* = prng.random().int(u16);
        for (b[0..nb]) |*v| v.* = prng.random().int(u16);
        std.mem.sort(u16, a[0..na], {}, std.sort.asc(u16));
        std.mem.sort(u16, b[0..nb], {}, std.sort.asc(u16));
        try check(a[0..unique(a[0..na])], b[0..unique(b[0..nb])]);
    }
    std.debug.print("PREFLIGHT OK cases=1401 seed=0x{x} arms=A1,A2,A3,A4,A5\n", .{seed});
}
fn unique(values: []u16) usize {
    var n: usize = 0;
    for (values) |v| {
        if (n == 0 or values[n - 1] != v) {
            values[n] = v;
            n += 1;
        }
    }
    return n;
}

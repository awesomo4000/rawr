// SPDX-License-Identifier: MPL-2.0
//! Diagnostic copy of the shipped x86 loop. Only its comparison is replaced.
const std = @import("std");
const kernels = @import("array_kernels.zig");
const simd = @import("array_simd.zig");

inline fn compareStrings(a: @Vector(8, u16), b: @Vector(8, u16)) u8 {
    // Sorted, unique inputs: a zero, if present, is the first lane.
    const bits = if (a[0] == 0 or b[0] == 0)
        asm ("vpcmpestrm $1, %[a], %[b]"
            : [out] "={xmm0}" (-> @Vector(2, u64)),
            : [a] "x" (a),
              [b] "x" (b),
              [alen] "{eax}" (@as(u32, 8)),
              [blen] "{edx}" (@as(u32, 8)),
            : .{ .cc = true })
    else
        asm ("vpcmpistrm $1, %[a], %[b]"
            : [out] "={xmm0}" (-> @Vector(2, u64)),
            : [a] "x" (a),
              [b] "x" (b),
            : .{ .cc = true });
    return @truncate(bits[0]);
}

pub fn intersectWrite(a: []const u16, b: []const u16, out: []u16) usize {
    // Match array_kernels.intersectWrite's x86 dispatch, including empty inputs.
    const small: u32 = @intCast(@min(a.len, b.len));
    const big: u32 = @intCast(@max(a.len, b.len));
    if (small * 12 <= big)
        return kernels.intersectWriteGallop(a, b, out);
    // A1's emitted batch calls the shipped SIMD leaf. Keep that call boundary
    // in A5 too, rather than accidentally benchmarking extra inlining.
    return @call(.never_inline, intersectWriteX86, .{ a, b, out });
}

fn intersectWriteX86(a: []const u16, b: []const u16, out: []u16) usize {
    std.debug.assert(out.len >= @min(a.len, b.len));
    var ia: usize = 0;
    var ib: usize = 0;
    var count: usize = 0;
    const block_end_a = a.len & ~@as(usize, 7);
    const block_end_b = b.len & ~@as(usize, 7);
    while (ia < block_end_a and ib < block_end_b) {
        const va: @Vector(8, u16) = a[ia..][0..8].*;
        const vb: @Vector(8, u16) = b[ib..][0..8].*;
        const mask = compareStrings(va, vb);
        if (mask != 0) {
            const mask_vector: @Vector(16, u8) = simd.shuffle_mask16[mask];
            const packed_bytes = asm ("vpshufb %[mask], %[value], %[out]"
                : [out] "=x" (-> @Vector(16, u8)),
                : [value] "x" (@as(@Vector(16, u8), @bitCast(va))),
                  [mask] "x" (mask_vector),
            );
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

// Verbatim scalar tail from array_simd; not part of the experiment.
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

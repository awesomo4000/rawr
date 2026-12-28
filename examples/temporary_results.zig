// SPDX-License-Identifier: MPL-2.0

const std = @import("std");
const rawr = @import("rawr");
const Bitmap = rawr.RoaringBitmap;

// Return an independent scalar, not a bitmap or iterator borrowing scratch memory.
fn differenceCount(allocator: std.mem.Allocator, left: *const Bitmap, right: *const Bitmap) !u64 {
    var result = try left.bitwiseDifference(allocator, right);
    defer result.deinit();
    return result.cardinality();
}

pub fn main() !void {
    // Inputs outlive both scratch allocators and never occupy their storage.
    var left = try Bitmap.fromSorted(std.heap.smp_allocator, &.{ 1, 2, 3, 65536, 65537 });
    defer left.deinit();
    var right = try Bitmap.fromSorted(std.heap.smp_allocator, &.{ 2, 65536 });
    defer right.deinit();

    // This bound is for the small example, not arbitrary application inputs.
    var storage: [16 * 1024]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&storage);
    var fixed_total: u64 = 0;
    for (0..3) |_| {
        const count = try differenceCount(fixed.allocator(), &left, &right);
        if (count != 3) return error.UnexpectedResult;
        fixed_total += count;
        // differenceCount has already destroyed its result.
        fixed.reset();
    }

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var arena_total: u64 = 0;
    for (0..3) |_| {
        const count = try differenceCount(arena.allocator(), &left, &right);
        if (count != 3) return error.UnexpectedResult;
        arena_total += count;
        // Retain backing storage for the next operation; do not ignore failure.
        if (!arena.reset(.retain_capacity)) return error.OutOfMemory;
    }

    std.debug.print("fixed-buffer total: {d}\nretained-arena total: {d}\n", .{ fixed_total, arena_total });
}

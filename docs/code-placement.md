# Code placement with Zig 0.17.1

These controls were checked with the project's compiler on 12/25/2026. They
control emitted code placement; they do not promise a performance improvement.
The controlled `rankMany` investigation is recorded in
[spec 57](../specs/57-code-placement.md).

## Controlled result

The Windows/x86_64 `rankMany` experiment confirms a placement effect. With
identical function computation and surrounding executable layout fixed, its
two predeclared entry positions produce these median times:

| Original source | Entry ending in `adb0` | Entry ending in `add0` |
|---|---:|---:|
| Baseline | 357.075 us | 416.113 us |
| Counting-optimization candidate | 357.238 us | 416.138 us |

Moving the baseline reproduces the slowdown; moving the candidate rescues it.
All five paired comparisons agree for both sources. The unchanged controls
also retain their original fast/slow timings. This establishes placement as a
cause of this regression, but does not identify an instruction-cache or branch
prediction mechanism, or a universal favorable alignment for every processor.

The first noisy run is retained separately. Its single predetermined repeat
ran after two low-load checks, with before/after CPU samples below 2%; all 35
workers passed logical validation. The production library was not modified.
The compile-only `align(64)` probe below is a separate demonstration of Zig
controls, not a measured performance fix.

## Controlled macOS export result

The ARM macOS export experiment in [spec 77](../specs/77-export-placement.md)
also establishes a placement effect. Two preserved source binaries receive
copies of the same export function at two fixed positions in reserved space,
with surrounding code/data fixed except required references and metadata.
Copied instruction bytes are identical between positions within each source.

Two campaigns were specified before patched timing. The first has overlapping
ranges; the second has separated ranges and all ten paired comparisons favor
the same position. Second-campaign medians are:

| Source | Position ending in `aa68` | Position ending in `aad4` |
| --- | ---: | ---: |
| Baseline copy | 597 us | 627 us |
| Merge-helper copy | 594 us | 627 us |

The 5–6% position penalty explains a component of the original regression,
not necessarily its full 53 us gap in that campaign. The copies preserve the
original low 14 address bits, not exact absolute addresses. Original controls,
all samples, relocation audits and unwind validation are retained. Hardware
counter tooling was unavailable; the result does not identify a cache or
predictor mechanism, establish universal alignment, or authorize the rejected
merge optimization. No production export alignment was changed.

## Function alignment

Put `align` after the parameters and before the return type:

```zig
pub fn rankMany(self: *const Self, values: []const u32, out: []u64) align(64) void {
    // Existing body.
}
```

This requests a 64-byte-aligned entry for an emitted out-of-line function. It
does not prevent inlining or align every loop inside the function. Alignment
of a data pointer is a different property and does not align its caller's code.

WebAssembly rejects function alignment greater than 1 in this compiler.
For code also targeting Wasm, a compile-time guard preserves native alignment
without adding a runtime branch:

```zig
const function_alignment = if (@import("builtin").cpu.arch.isWasm()) 1 else 64;
```

Use `align(function_alignment)` on the declaration. A direct compile probe
must actually call the method: merely importing the module can leave an
unsupported annotation unanalyzed. The project's 32-bit API probe now includes
`rankMany` for this reason. This guard does not establish backend support on
every target beyond those compiled in the portability checks.

In a compile-only Windows worker probe, `rankMany` starts at `0x1400ba440`,
which is divisible by 64. Its existing run-processing loop starts at
`0x1400bab28`, or 40 bytes into a 64-byte block. The function remains 2300 bytes.
Thus the entry annotation works, but does not directly control that loop.
The rebuild also moves other code and globals; it is not a controlled causal
experiment merely because only one source annotation changed.

## Named code sections

`linksection` selects an object-format section:

```zig
const builtin = @import("builtin");
const hot_section = if (builtin.os.tag == .macos) "__TEXT,__rank" else ".rank";

export fn placement_probe(x: u64) align(64) linksection(hot_section) u64 {
    return x +% 1;
}
```

The tested Windows DLL contains an executable/readable `.rank` section. Linux
ELF and macOS Mach-O object probes also preserve the named section and 64-byte
alignment. Mach-O uses a segment/section pair; `.rank` alone is not the same
section specification on that format.

Section selection does not specify an absolute address or the order of all
other functions. Final placement is still a linker concern. Zig exposes custom
linker-script support for appropriate targets and `-ffunction-sections`; neither
should be treated as a portable fixed-address guarantee across object formats.

## Check the emitted code

For a small exported probe file, useful commands include:

```sh
zig build-obj probe.zig -O ReleaseFast -target x86_64-linux -femit-bin=probe.o
llvm-readobj --sections --symbols probe.o
llvm-objdump -d probe.o

zig build-lib probe.zig -dynamic -O ReleaseFast -target x86_64-windows -femit-bin=probe.dll
llvm-readobj --sections --coff-exports probe.dll
llvm-objdump -d probe.dll
```

The installed compiler also accepts `-femit-llvm-ir=probe.ll` and
`-femit-asm=probe.s`. Function annotations appear as `align 64` in LLVM IR and
`.p2align 6` in x86 assembly. Inspect the linked binary as well as intermediate
output: actual function addresses and internal branch targets are the evidence.

No direct loop-alignment annotation was found in the installed Zig language
reference or grammar. LLVM has loop-alignment controls, but that does not mean
Zig exposes them as source syntax. An inline assembly alignment directive can
affect code generation; it is not a general guarantee that the compiler's final
loop header will land there. Hand-written assembly is a separate, target-specific
implementation choice, not a necessary first step for this library.

## Diagnostic discipline

Following the controlled experiment, spec 58 adopts 64-byte native `rankMany`
entry alignment with alignment 1 for WebAssembly. The combined counting changes
and alignment pass the final native Windows and macOS operation boards, with
additional Linux/BSD correctness and portability validation. This is a measured
mitigation for this function, not a guarantee of optimal layout on every CPU.

Do not choose arbitrary padding by repeatedly rebuilding until a benchmark
improves. Predeclare the addresses or offsets, hold the rest of the executable
fixed, validate code references and unwind metadata, and retain every result.
Function alignment can be a justified fix after a mechanism is established,
but blanket alignment can increase code size and change other hot paths.

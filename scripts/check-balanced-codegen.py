#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Check the pinned Zig/x86 diagnostic's emitted boundaries, not performance."""
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
symbols = {}
name = None
for line in text.splitlines():
    match = re.fullmatch(r'[0-9a-f]+ <(.+)>:', line)
    if match:
        name = match[1]
        symbols[name] = []
    elif name and re.match(r'\s*[0-9a-f]+:', line):
        symbols[name].append(line.split(':',1)[1].strip())

a1 = 'bench_balanced_attribution.a1'
a5 = 'bench_balanced_attribution.a5'
leaf1 = 'array_simd.intersectWriteX86'
leaf5 = 'bench_balanced_candidate.intersectWriteX86'


def normalized(symbol, leaf):
    code = '\n'.join(symbols[symbol]).replace(symbol, 'SELF').replace(leaf, 'LEAF')
    return re.sub(r'\b[0-9a-f]+ <', '<', code)


assert normalized(a1,leaf1) == normalized(a5,leaf5), 'BatchInstructionsDiffer'
for symbol in [a1, a5, 'bench_balanced_attribution.a3', 'rawr_balanced_a2', 'rawr_balanced_a4']:
    assert symbol in symbols, ('MissingDistinctSymbol',symbol)
base = '\n'.join(symbols[leaf1])
alternative = '\n'.join(symbols[leaf5])
assert len(re.findall(r'\bvpcmpeqw\b',base)) == 8, 'UnexpectedBaselineCompare'
assert len(re.findall(r'\bvpbroadcastw\b',base)) == 8, 'UnexpectedBaselineBroadcast'
assert len(re.findall(r'\bvpor\b',base)) == 7, 'UnexpectedBaselineOr'
assert 'vpcmpestrm' in alternative and 'vpcmpistrm' in alternative, 'MissingComparePath'
for code in [base, alternative]:
    assert 'vpshufb' in code and 'popcnt' in code, 'MissingPackOrCount'
    assert len(re.findall(r'call.*<compiler_rt.memcpy.memcpyFast>', code)) == 1, 'CopyBoundaryChanged'
print('CODEGEN OK: A1/A5 batch instructions identical after symbol/address normalization')
print('A1: 8 broadcasts, 8 compares, 7 ORs; A5: explicit/implicit string comparison')
print('Both retain shuffle, popcount, matched-length memcpy, and distinct SIMD leaves')

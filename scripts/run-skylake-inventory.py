#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Spec 52-02: canonical workers, followed by one interleaved retry per row."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def aggregate(values):
    median = statistics.median(values)
    if median <= 0:
        raise ValueError('NonPositiveTime')
    return {'median': median, 'min': min(values), 'max': max(values),
            'spread': (max(values) - min(values)) / median, 'values': values}


def comparison(rawr, reference):
    low = rawr['min'] / reference['max']
    high = rawr['max'] / reference['min']
    verdict = 'present' if low > 1.10 else 'absent' if high <= 1.10 else 'unresolved'
    return {'verdict': verdict, 'ratio': rawr['median'] / reference['median'],
            'interval': [low, high], 'flagged': rawr['spread'] > .03 and rawr['spread'] > 2 * reference['spread']}


def parse_result(text, key, batch, unit):
    rows = [x.split('\t') for x in text.splitlines() if x.startswith('RESULT\t')]
    if len(rows) != 1 or len(rows[0]) != 7:
        raise ValueError('ResultCount')
    r = rows[0]
    if r[1:4] != list(key) or r[4] != unit or r[5] != str(batch):
        raise ValueError('ResultTuple')
    ns = int(r[6])
    if ns <= 0:
        raise ValueError('NonPositiveTime')
    return ns / batch


def self_test():
    assert comparison(aggregate([120, 121, 122]), aggregate([100, 101, 102]))['verdict'] == 'present'
    assert comparison(aggregate([99, 100, 110]), aggregate([100, 101, 102]))['verdict'] == 'absent'
    assert comparison(aggregate([100, 110, 120]), aggregate([100, 101, 102]))['verdict'] == 'unresolved'
    assert comparison(aggregate([100, 101, 120]), aggregate([100, 100, 101]))['flagged']
    key = ('row', 'rawr', 'smp')
    valid = 'RESULT\trow\trawr\tsmp\tms\t1\t123'
    assert parse_result(valid, key, 1, 'ms') == 123
    for bad in [valid + '\n' + valid, valid.replace('smp', 'libc'), valid.replace('\t1\t', '\t2\t')]:
        try:
            parse_result(bad, key, 1, 'ms')
        except ValueError:
            continue
        raise AssertionError('MutationNotDetected')


def snapshot():
    paths = ['/sys/devices/system/cpu/online', '/sys/devices/system/cpu/isolated',
             '/sys/devices/system/cpu/intel_pstate/no_turbo', '/proc/sys/kernel/randomize_va_space',
             '/sys/class/power_supply/AC/online', '/sys/kernel/mm/transparent_hugepage/enabled',
             '/sys/kernel/mm/transparent_hugepage/defrag']
    for pattern in ['cpu*/thermal_throttle/*_throttle_count', 'cpufreq/policy*/scaling_governor',
                    'cpufreq/policy*/scaling_max_freq', 'cpufreq/policy*/energy_performance_preference']:
        paths += [str(p) for p in Path('/sys/devices/system/cpu').glob(pattern)]
    result = {}
    for path in paths:
        try:
            result[path] = Path(path).read_text().strip()
        except OSError as e:
            result[path] = f'unavailable errno={e.errno}'
    return result


def report(out, records):
    lines = ['Spec 52-02, ms per whole operation; full ranges of process medians.',
             'Spread=(max-min)/median. Follow-up supersedes initial per row, never pooled.', '']
    for r in records:
        lines.append(r['row'] + '/' + r['allocator'])
        for phase in ['initial', 'followup']:
            if phase not in r:
                continue
            v = r[phase]
            parts = []
            for name in ['rawr', 'reference']:
                a = v[name]
                parts.append(f"{name}={a['median']/1e6:.6f} [{a['min']/1e6:.6f},{a['max']/1e6:.6f}] spread={a['spread']*100:.2f}% n={len(a['values'])}")
            c = v['comparison']
            lines.append(f"  {phase}: {'; '.join(parts)} ratio={c['ratio']:.4f} [{c['interval'][0]:.4f},{c['interval'][1]:.4f}] {c['verdict']} flagged={c['flagged']}")
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=Path, default=Path('zig-out/bin/bench_parity_worker'))
    p.add_argument('--source-commit')
    p.add_argument('--output', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    self_test()
    if args.self_test:
        print('verdict boundary, variance flag, tuple/count/batch controls: OK')
        return
    if not args.source_commit:
        p.error('--source-commit is required; build the worker first at that revision')
    out = args.output or Path('misc') / time.strftime('skylake-inventory-%Y%m%d-%H%M%S', time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    worker = args.worker.resolve()
    env = os.environ.copy()
    removed = {k: env.pop(k) for k in list(env) if k.startswith('MALLOC_') or k in ('GLIBC_TUNABLES', 'LD_PRELOAD', 'LD_AUDIT')}

    def call(command, name):
        with (out / name).open('w') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
        return (out / name).read_text()

    manifest = call([str(worker), '--list'], 'manifest.tsv')
    call([str(worker), '--header'], 'header.txt')
    call([str(worker.parent / 'bench_croaring_support')], 'support.txt')
    call(['lscpu'], 'cpu.txt')
    rows, tuples = {}, {}
    for line in manifest.splitlines():
        f = line.split('\t')
        if f[0] == 'ROW':
            rows[f[1]] = {'name': f[2], 'unit': f[8]}
        elif f[0] == 'TUPLE':
            key = tuple(f[1:4])
            if key in tuples:
                raise ValueError('DuplicateTuple')
            tuples[key] = {'reference': tuple(f[4:7]), 'batch': int(f[7])}
    if len(rows) != 42 or any(t['reference'] not in tuples for k,t in tuples.items() if k[1] == 'rawr'):
        raise ValueError('ManifestMismatch')
    meta = {'source_commit': args.source_commit, 'worker_sha256': hashlib.sha256(worker.read_bytes()).hexdigest(),
            'uname': list(os.uname()), 'libc': os.confstr('CS_GNU_LIBC_VERSION'), 'affinity': sorted(os.sched_getaffinity(0)),
            'removed_environment': removed, 'before': snapshot(), 'initial_runs': 5, 'followup_rawr_runs': 15}
    (out / 'environment.json').write_text(json.dumps(meta, indent=2))
    initial = {}
    process_count = 0

    def run(key, phase, index):
        nonlocal process_count
        text = call([str(worker), '--row='+key[0], '--implementation='+key[1], '--allocator='+key[2]],
                    phase+'-'+'-'.join(key)+'-'+str(index)+'.txt')
        value = parse_result(text, key, tuples[key]['batch'], rows[key[0]]['unit'])
        process_count += 1
        print('RUN', process_count, phase, *key, index, flush=True)
        return value

    for key in tuples:
        initial[key] = aggregate([run(key, 'initial', i) for i in range(5)])
    records = []
    for key,t in tuples.items():
        if key[1] != 'rawr':
            continue
        ref = t['reference']
        records.append({'row': key[0], 'allocator': key[2], 'reference_tuple': ref,
                        'initial': {'rawr': initial[key], 'reference': initial[ref],
                                    'comparison': comparison(initial[key], initial[ref])}})
    (out / 'results.json').write_text(json.dumps(records, indent=2))
    report(out, records)
    follow_rows = {r['row'] for r in records if r['initial']['comparison']['flagged'] or r['initial']['comparison']['verdict'] == 'unresolved'}
    expected = len(tuples) * 5
    for row in rows:
        if row not in follow_rows:
            continue
        keys = [k for k in tuples if k[0] == row and k[1] == 'rawr']
        samples = {k: [] for k in keys}
        samples.update({tuples[k]['reference']: [] for k in keys})
        # Each rawr variant alternates with its actual reference. A shared
        # reference receives 15 samples per rawr variant, all in this dataset.
        for rep in range(15):
            for key in keys:
                ref = tuples[key]['reference']
                for k in [key, ref]:
                    samples[k].append(run(k, 'follow-'+row, len(samples[k])))
        expected += len(keys) * 30
        for r in records:
            if r['row'] != row:
                continue
            a = aggregate(samples[(row, 'rawr', r['allocator'])])
            b = aggregate(samples[tuple(r['reference_tuple'])])
            r['followup'] = {'rawr': a, 'reference': b, 'comparison': comparison(a,b)}
        (out / 'results.json').write_text(json.dumps(records, indent=2))
        report(out, records)
    if process_count != expected:
        raise ValueError('ProcessCountMismatch')
    meta.update({'after': snapshot(), 'process_count': process_count, 'followup_rows': sorted(follow_rows)})
    (out / 'environment.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE',out,'processes',process_count,flush=True)


if __name__ == '__main__':
    main()

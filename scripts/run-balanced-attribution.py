#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Spec 52-03. Separate preflight, fresh workers, designated recovery dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

ARMS = ['A1', 'A2', 'A5', 'A3', 'A4', 'B1', 'B2', 'B3']


def policy():
    paths = ['/sys/devices/system/cpu/online', '/sys/devices/system/cpu/isolated',
             '/sys/devices/system/cpu/intel_pstate/no_turbo', '/proc/sys/kernel/randomize_va_space',
             '/sys/devices/system/cpu/cpufreq/policy3/scaling_governor',
             '/sys/devices/system/cpu/cpufreq/policy3/scaling_max_freq',
             '/sys/devices/system/cpu/cpu3/thermal_throttle/core_throttle_count',
             '/sys/devices/system/cpu/cpu3/thermal_throttle/package_throttle_count',
             '/sys/kernel/mm/transparent_hugepage/enabled', '/sys/class/power_supply/AC/online']
    return {p:Path(p).read_text().strip() if Path(p).exists() else 'unavailable' for p in paths}


def aggregate(values):
    m = statistics.median(values)
    return dict(median=m, min=min(values), max=max(values),
                spread=(max(values)-min(values))/m, values=values)


def recovery(samples):
    a, b, c = [aggregate(samples[x]) for x in ('A1', 'A2', 'A5')]
    d = [a['min']-b['max'], a['max']-b['min']]
    n = [a['min']-c['max'], a['max']-c['min']]
    interval = None
    if d[1] <= 0:
        verdict = 'no gap to recover'
    elif d[0] <= 0:
        verdict = 'inconclusive'
    elif n[1] <= 0:
        verdict = 'no demonstrated recovery'
    elif n[0] < 0:
        verdict = 'inconclusive'
    else:
        interval = [n[0]/d[1], n[1]/d[0]]
        verdict = ('at least half recovered' if interval[0] >= .5 else
                   'partial recovery' if n[0] > 0 and interval[1] < .5 else 'inconclusive')
    return dict(verdict=verdict, numerator=n, denominator=d, interval=interval)


def self_test():
    assert recovery(dict(A1=[200], A2=[100], A5=[140]))['verdict'] == 'at least half recovered'
    assert recovery(dict(A1=[200], A2=[100], A5=[180]))['verdict'] == 'partial recovery'
    assert recovery(dict(A1=[200], A2=[100], A5=[220]))['verdict'] == 'no demonstrated recovery'
    assert recovery(dict(A1=[100], A2=[200], A5=[80]))['verdict'] == 'no gap to recover'
    assert recovery(dict(A1=[100,200], A2=[150], A5=[80]))['verdict'] == 'inconclusive'
    assert recovery(dict(A1=[190,210], A2=[100], A5=[195,205]))['verdict'] == 'inconclusive'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bin-dir', type=Path, default=Path('zig-out/bin'))
    p.add_argument('--output', type=Path)
    p.add_argument('--source-commit')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    self_test()
    if args.self_test:
        print('Recovery sign and threshold controls: OK')
        return
    if not args.output or not args.source_commit:
        p.error('--output and --source-commit are required')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    worker = (args.bin_dir/'bench_balanced_attribution').resolve()
    preflight = (args.bin_dir/'check_balanced_attribution').resolve()
    env = {k:v for k,v in os.environ.items() if not k.startswith('MALLOC_') and k not in ('GLIBC_TUNABLES','LD_PRELOAD','LD_AUDIT')}

    def call(command, name):
        with (out/name).open('w') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        return (out/name).read_text()

    # Correctness cannot condition any timing worker: a distinct executable/process.
    pre = call([str(preflight)], 'preflight.txt')
    if 'PREFLIGHT OK cases=1401' not in pre:
        raise ValueError('PreflightMissing')
    call([str(worker), '--header'], 'header.txt')
    meta = dict(source_base=args.source_commit, worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
                preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest(),
                affinity=sorted(os.sched_getaffinity(0)), before=policy(),
                protocol='3w/21t; batch=16; ns per whole operation')
    datasets = {}
    counts = {}
    digest = None
    process_count = 0

    def campaign(name, arms, runs):
        nonlocal digest, process_count
        samples = {arm:[] for arm in arms}
        for i in range(runs):
            for arm in arms:
                text = call([str(worker), arm], f'{name}-{arm}-{i}.txt')
                lines = [x.split('\t') for x in text.splitlines()]
                result = [x for x in lines if x[0] == 'RESULT']
                accounting = [x for x in lines if x[0] == 'ACCOUNT']
                fixture = [x for x in lines if x[0] == 'FIXTURE']
                if len(result)!=1 or len(accounting)!=1 or len(fixture)!=1:
                    raise ValueError('RecordCountMismatch')
                r = result[0]
                if len(r)!=4 or r[1]!=arm or r[2]!='16' or int(r[3])<=0:
                    raise ValueError('ResultTupleMismatch')
                fields = dict(x.split('=',1) for x in fixture[0][1:])
                expected = dict(matched='180',left='2048',right='2048',result='1024',**{'unmatched-left':'20','unmatched-right':'20'})
                if any(fields.get(k)!=v for k,v in expected.items()):
                    raise ValueError('FixtureMismatch')
                if digest is not None and fields['digest'] != digest:
                    raise ValueError('DigestMismatch')
                digest = fields['digest']
                a = accounting[0]
                if len(a)!=8 or a[1]!=arm:
                    raise ValueError('AccountingTupleMismatch')
                observation = list(map(int,a[2:]))
                if arm in counts and counts[arm] != observation:
                    raise ValueError('AccountingDrift')
                counts[arm] = observation
                if arm.startswith('A') and any(observation[:4]):
                    raise ValueError('LayerAAllocated')
                samples[arm].append(int(r[3])/16)
                process_count += 1
                print(name, arm, i, flush=True)
        datasets[name] = {arm:aggregate(values) for arm,values in samples.items()}
        return samples

    campaign('initial', ARMS, 5)
    # All arms are repeated, so B-A and cardinality comparisons share this set.
    samples = campaign('followup', ARMS, 15)
    decision = recovery(samples)
    designated = 'followup'
    if decision['verdict'] == 'inconclusive':
        samples = campaign('recovery-retry', ['A1','A2','A5'], 15)
        decision = recovery(samples)
        designated = 'recovery-retry'
    expected_count = 160 + (45 if designated == 'recovery-retry' else 0)
    if process_count != expected_count:
        raise ValueError('ProcessCountMismatch')
    meta.update(process_count=process_count, designated_recovery=designated, after=policy(),
                residual_dataset='followup', recovery=decision, fixture_digest=digest,
                accounting_columns=['allocations','frees','resizes','requested_bytes','logical_payload_bytes','source_derived_payload_store_bytes'])
    result = dict(metadata=meta, datasets=datasets, accounting=counts)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

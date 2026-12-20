"""Synthetic private event and placement receipts. No linked runtime or model."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('check-q4r-receipt')


def proof(path, serial):
    calls = []
    for i, t in enumerate([512, 512, 512, 230] + [1] * 127):
        b = 8192 if t == 1 else (1 if serial else 2048)
        calls.append({'graph': 3 * i + 10, 'drain': 3 * i + 11, 'tokens': t, 'width': b, 'events': 8192 // b,
                      'request': (8 * t * b + 255) & ~255})
    return {'role': 'serial-reference' if serial else 'tiled-replay', 'capture': str(path.resolve()),
            'weight': 'blk.1.ple_conv1d.weight', 'model': 1, 'load': 1, 'slot': 0, 'generation': 1,
            'context': 8, 'queue': 4096, 'device': 0, 'plan': 8388608, 'calls': calls}


@pytest.mark.parametrize('serial', [False, True])
def test_direct(gate, tmp_path, serial):
    doc = proof(tmp_path, serial)
    gate.validate(doc, tmp_path, serial)
    events = list(gate.tiles(doc))
    assert len(events) == (32768 if serial else 16)
    assert events[0].startswith('[SYCL-Q4R-DOT4] device=0 graph=10 weight=blk.1.ple_conv1d.weight tokens=512 first=0 ')
    assert events[-1].endswith('bytes=2048 recording=0' if serial else 'bytes=3768320 recording=0')
    for changed in [{'capture': 'other'}, {'plan': 33554432}, {'device': False}, {'generation': 0},
                    {'context': 0}, {'queue': 0}, {'calls': doc['calls'][:-1]}, {'weight': 'decoy'}]:
        with pytest.raises(ValueError):
            gate.validate(dict(doc, **changed), tmp_path, serial)
    with pytest.raises(ValueError):
        gate.validate(doc, tmp_path, not serial)


@pytest.mark.parametrize('i,change', [(0, {'graph': 0}), (1, {'graph': 10}), (2, {'tokens': 230}),
                                      (3, {'request': 1840}), (4, {'width': 2048}), (5, {'events': True}),
                                      (6, {'drain': 1}), (7, {'drain': 10000}), (130, {'events': 2})])
def test_bad_call(gate, tmp_path, i, change):
    doc = proof(tmp_path, True)
    doc['calls'][i].update(change)
    with pytest.raises(ValueError):
        gate.validate(doc, tmp_path, True)


def test_full_placement(gate, tmp_path):
    doc = proof(tmp_path, False)
    frame = gate.expected_experts()
    assert len(frame) == 30720
    resident = 'expert layer=25 role=gate index=203 resident=1 target=0 layout=1 backing=1'
    host = 'expert layer=25 role=gate index=204 resident=0 target=-1 layout=0 backing=0'
    assert {resident, host} <= frame
    lines = list(gate.plan_records(doc))
    gate.check_plan(iter(lines), doc)
    for wrong in [lines[:-1], lines + [lines[-1]], lines[1:], lines[:100] + lines[101:],
                  [line.replace('slots=68', 'slots=67') for line in lines],
                  [line.replace('ctx=1048576', 'ctx=8192') for line in lines],
                  [line.replace(resident, resident.replace('203', '204')).replace(host, host.replace('204', '203'))
                   for line in lines]]:
        with pytest.raises(ValueError):
            gate.check_plan(iter(wrong), doc)


def test_custody(gate, tmp_path):
    path = tmp_path.resolve()
    doc = proof(path, True)
    for name in gate.FILES:
        (path / name).write_bytes(b'0\n')
    (path / 'dot4.json').write_text(json.dumps(doc))
    (path / 'hashes').write_text(''.join('d' * 64 + '  ' + f + '\n' for f in
                                        ['libggml-base.so', 'libggml-cpu.so', 'test-q4r-fixed-prefix']))
    instrumentation = {'card': '0000:04:00.0', 'driver': 'fixture', 'trace': 'layers', 'profiler': False,
                       'environment': gate.ENV}
    (path / 'env').write_text(json.dumps(instrumentation, sort_keys=True, separators=(',', ':')))
    (path / 'guard').write_text('# bench-guard: VALID pci=0000:04:00.0 card=/sys/class/drm/card0 '
                                'pre_throttle=0 post_throttle=0 '
                                'pre_shmem_raw=1kB pre_tmpfs=1kB pre_shmem_eff=0kB post_shmem_raw=1kB '
                                'post_tmpfs=1kB post_shmem_eff=0kB pre_remainder=1kB pre_backing=1kB '
                                'post_remainder=1kB post_backing=1kB '
                                f'cmd: python3 -B /bin/monitor.py {path.parent} /bin/test-q4r-fixed-prefix '
                                f'{path} - serial-reference /archive/tp42-ra16/logs/grouped/manifest.json '
                                '/archive/tp42-capture/logs/wallref/rows.bin scripts/sycl-moe-exec-prompts/code-2k.txt\n'
                                'peak_KiB 1000 peak_vram_MiB 2000 inner_rc 0\n')
    with (path / 'stderr').open('w') as stream:
        for record in gate.plan_records(doc):
            print(gate.PLAN + record, file=stream)
        for tile in gate.tiles(doc):
            print(tile, file=stream)
        print('[SCRATCH-STATS] device=0 cohort=mul-mat-dequant-f16-src1 uses=132 allocs=1 op_growths=0 '
              'capacity=8192.0 KB planned=8192.0 KB peak_demand=64.0 KB', file=stream)
        for _ in range(2):
            print('kv residency: 0 layer(s) on device, 10 on the host KV tier, 0 on CPU', file=stream)
        print('[MOE-EXEC] summary: 52 layer-ubatches ring, 18 cpu, 4 forced, 5268 MiB streamed, '
              '216 windows, 52 exposed, 0 misses', file=stream)
        print('[VRAM-ARENA] last release on device 0 (model-release)', file=stream)
    evidence = {'build': gate.digest(path / 'hashes'), 'instrumentation': gate.digest(path / 'env'),
                'shards': gate.SHARDS, 'placement': gate.placement_digest(doc)}
    (path / 'evidence.json').write_text(json.dumps(evidence))

    def seal():
        receipt = {'role': doc['role'], 'capture': str(path), 'reference': None,
                   'files': {name: gate.digest(path / name) for name in gate.FILES}}
        (path / 'receipt.json').write_text(json.dumps(receipt))
        return gate.digest(path / 'receipt.json')

    pin = seal()
    assert gate.arm(path, pin) == '-'
    with pytest.raises(ValueError, match='external'):
        gate.arm(path, '0' * 64)
    for name, old, new in [('inner.rc', '0', '1'), ('outer.rc', '0', '1'), ('guard', 'VALID', 'INVALID'),
                           ('guard', 'cmd: python3', 'cmd: /bin/echo python3'), ('guard', 'rows.bin', 'wrong.bin'),
                           ('guard', 'pre_backing=1kB', 'pre_backing=104857600kB'),
                           ('guard', 'serial-reference', 'tiled-replay'), ('guard', 'pre_throttle=0', 'pre_throttle=1'),
                           ('stderr', '52 layer-ubatches', '152 layer-ubatches'),
                           ('stderr', '0 misses', '0 misses\n[MOE-EXEC] summary: 52 layer-ubatches ring, 5 misses'),
                           ('stderr', '0 on CPU', '0 on CPU\nkv residency: 10 layer(s) on device, 0 on the host KV tier'),
                           ('stderr', 'first=1 ', 'first=0 '), ('stderr', 'allocs=1', 'allocs=2'),
                           ('stderr', 'recording=0', 'recording=1'), ('stderr', 'uses=132', 'uses=87'),
                           ('guard', 'post_throttle=0 ', 'post_throttle=0 post_throttle=1 '),
                           ('evidence.json', evidence['placement'], 'a' * 64)]:
        file = path / name
        saved = file.read_text()
        assert old in saved
        file.write_text(saved.replace(old, new, 1))
        with pytest.raises(ValueError, match='receipt'):
            gate.arm(path, pin)
        with pytest.raises(ValueError):
            gate.arm(path, seal())
        file.write_text(saved)
        assert seal() == pin

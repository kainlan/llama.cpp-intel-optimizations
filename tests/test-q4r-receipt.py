"""Synthetic private event and placement receipts. No linked runtime or model."""

import importlib
import json
from pathlib import Path
import re

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('check-q4r-receipt')


def scratch_lines_printed(held):
    """The cohorts whose plan line the backend prints at teardown, with `held` bytes in every opt-in cohort.

    The table and the print condition are read from the backend source: running them takes a device context."""
    source = (Path(__file__).resolve().parents[1] / 'ggml/src/ggml-sycl/ggml-sycl.cpp').read_text(encoding='utf-8')
    body = source.split('void ggml_backend_sycl_context::log_planned_scratch_stats() {', 1)[1].split('\n}\n', 1)[0]
    table = body.split('const cohort_t cohorts[] = {', 1)[1].split('};', 1)[0]
    condition = re.search(r'if \((dev == device.*?)\) \{', body, re.S).group(1)
    for old, new in [('&&', ' and '), ('||', ' or '), ('q4r_placement_enabled()', 'True'), ('c.', '')]:
        condition = condition.replace(old, new)
    condition = '(' + re.sub(r'!(?!=)', ' not ', condition) + ')'
    printed = []
    for row in re.split(r'\n\s*\{ "', table)[1:]:
        optional = re.search(r',\s*true\s*\},', row) is not None
        bytes_ = held if optional else 0
        values = {'dev': 0, 'device': 0, 'q4r_optional': optional, 'capacity': bytes_, 'planned': bytes_}
        if eval(condition, {'__builtins__': {}}, values):
            printed.append(row.split('"', 1)[0])
    return printed


def test_backend_prints_the_checkers_scratch_cohorts(gate):
    expected = [line.split('cohort=')[1].split()[0] for line in gate.scratch(False)]
    assert scratch_lines_printed(0) == expected
    assert scratch_lines_printed(74752) == expected + ['qwen4-gdn-decode']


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
    changes: list[dict[str, object]] = [
        {'capture': 'other'}, {'plan': 33554432}, {'device': False}, {'generation': 0},
        {'context': 0}, {'queue': 0}, {'calls': doc['calls'][:-1]}, {'weight': 'decoy'},
    ]
    for changed in changes:
        with pytest.raises(ValueError):
            gate.validate(dict(doc, **changed), tmp_path, serial)
    with pytest.raises(ValueError):
        gate.validate(doc, tmp_path, not serial)


@pytest.mark.parametrize('i,change', [(0, {'graph': 0}), (0, {'graph': 1}), (1, {'graph': 10}), (2, {'tokens': 230}),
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


@pytest.mark.parametrize('serial', [True, False])
def test_probe_trace(gate, serial):
    import io

    records = list(gate.probe_trace(serial))
    assert len(records) == 30 + (131074 if serial else 66)
    assert records[1].endswith('channels=1 bytes=4096 recording=0' if serial else
                               'channels=2048 bytes=8388608 recording=0')
    # Graph 2 declined before a write, graph 3 after exactly one returned event.
    assert not any(' graph=2 ' in row for row in records)
    assert sum(' graph=3 ' in row for row in records) == 1
    records.extend(['[SYCL-Q4R-PLAN] scratch device=0 cohort=mul-mat-dequant-f16-src1 bytes=8388608 planned=0',
                    ('[SCRATCH-STATS] device=0 cohort=mul-mat-dequant-f16-src1 uses=16414 allocs=1 op_growths=0 '
                     f'capacity=8192.0 KB planned=0.0 KB peak_demand={64 if serial else 8192}.0 KB')])
    log = '\n'.join(records) + '\n'
    gate.check_probe_log(io.StringIO(log), serial)
    for old, new in [('graph=1 ', 'graph=2 '), ('first=0 ', 'first=1 '), ('recording=0', 'recording=1'),
                     ('demand=8388608', 'demand=33554432'), ('allocs=1', 'allocs=2'), ('planned=0\n', 'planned=1\n')]:
        with pytest.raises(ValueError):
            gate.check_probe_log(io.StringIO(log.replace(old, new, 1)), serial)
    with pytest.raises(ValueError):
        gate.check_probe_log(io.StringIO(log + records[1] + '\n'), serial)


def probe_rows(serial):
    rows = []
    for t in (512, 230, 1):
        for i in range(10):
            inject = i + 1 if t > 1 and i in (1, 2) else 0
            n = 1 if t == 1 or inject == 3 else 8192 if serial or inject else 4
            rows.append(f'private T={t} inject={inject} status={-int(inject == 3)} calls={n + 1 + bool(inject)} '
                        f'declined={int(bool(inject))} engaged={n} ok=1')
            if inject != 3:
                exact = '' if serial else f'legacy_mismatches=0/{t * 8192} '
                rows.append(f'{exact}C=8192 T={t} S=1 f32=0 pass={i % 5} '
                            'compute_us=32.1 sequential_diff=1 pairwise_diff=1 ok=1')
            if t == 1 and i % 5 == 4:
                rows.append(f'replays=0 rebind={i // 5}')
    return rows


def test_probe_rows(gate):
    rows = probe_rows(False)
    gate.check_probe_rows(rows, False)
    for old, new in [('rebind=1', 'rebind=0'), ('engaged=4', 'engaged=8192'), ('calls=8194', 'calls=8193'),
                     ('mismatches=0', 'mismatches=1'), ('status=-1', 'status=0'), ('inject=3', 'inject=0')]:
        with pytest.raises(ValueError):
            gate.check_probe_rows('\n'.join(rows).replace(old, new, 1).splitlines(), False)
    with pytest.raises(ValueError):
        gate.check_probe_rows(rows, True)


def test_probe_pair(gate, tmp_path):
    ref = tmp_path / 'serial'
    ref.mkdir()
    with (ref / 'ref.bin').open('wb') as stream:
        stream.truncate(219152384)
    parent = None
    builds = []
    for serial in (True, False):
        path = ref if serial else tmp_path / 'tiled'
        path.mkdir(exist_ok=True)
        for name in ('inner.rc', 'outer.rc'):
            (path / name).write_bytes(b'0\n')
        role = '--write-serial' if serial else '--check-tiled'
        env = {'card': '0000:04:00.0', 'driver': 'fixture', 'trace': 'dot4', 'profiler': False,
               'environment': gate.PROBE_ENV}
        (path / 'env').write_text(json.dumps(env, sort_keys=True, separators=(',', ':')))
        (path / 'hashes').write_text(''.join('b' * 64 + '  ' + f + '\n' for f in
                                            ['libggml-base.so', 'libggml-cpu.so', 'test-q4r-dot4-device']))
        with (path / 'guard').open('w') as out:
            print('# bench-guard: VALID pci=0000:04:00.0 card=/sys/class/drm/card0 pre_throttle=0 post_throttle=0 '
                  'pre_shmem_raw=1kB pre_tmpfs=0kB pre_shmem_eff=1kB post_shmem_raw=1kB post_tmpfs=0kB '
                  'post_shmem_eff=1kB pre_remainder=1kB pre_backing=2kB post_remainder=1kB post_backing=2kB '
                  f'cmd: python3 -B /bin/monitor.py {path} /bin/test-q4r-dot4-device {role} {ref}/ref.bin', file=out)
            print(*probe_rows(serial), 'peak_KiB 1000 peak_vram_MiB 2000 inner_rc 0', sep='\n', file=out)
        with (path / 'stderr').open('w') as out:
            for line in gate.probe_trace(serial):
                print(line, file=out)
            print('[SYCL-Q4R-PLAN] scratch device=0 cohort=mul-mat-dequant-f16-src1 bytes=8388608 planned=0', file=out)
            print('[SCRATCH-STATS] device=0 cohort=mul-mat-dequant-f16-src1 uses=16414 allocs=1 op_growths=0 '
                  f'capacity=8192.0 KB planned=0.0 KB peak_demand={64 if serial else 8192}.0 KB', file=out)
        files = {name: gate.digest(path / name) for name in ('guard', 'stderr', 'env', 'hashes', 'inner.rc', 'outer.rc')}
        files['ref.bin'] = gate.digest(ref / 'ref.bin')
        receipt = {'capture': str(path), 'role': role, 'reference': parent, 'files': files}
        (path / 'receipt.json').write_text(json.dumps(receipt))
        pin = gate.digest(path / 'receipt.json')
        builds.append(gate.probe_arm(path, pin, ref, parent))
        if not serial:
            with pytest.raises(ValueError, match='receipt'):
                gate.probe_arm(path, pin, ref, 'a' * 64)
        parent = pin
    assert builds[0] == builds[1]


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
        warmup = ('[SYCL-Q4R-DOT4] device=0 graph=1 weight=blk.1.ple_conv1d.weight '
                  'tokens=2 first=0 channels=8192 bytes=131072 recording=0\n')
        stream.write(warmup)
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
                           ('stderr', warmup, ''), ('stderr', warmup, warmup * 2),
                           ('stderr', warmup, warmup.replace('graph=1 ', 'graph=10 ')),
                           ('stderr', warmup, warmup.replace('tokens=2 ', 'tokens=1 ')),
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

    # common_log writes a prefix and its message separately, so a record can land between the two.
    log = (path / 'stderr').read_text()
    prefix = '1.35.399.430 W '
    ring = '[SYCL-Q4R-PLAN] ring '
    stats = '[SCRATCH-STATS] '
    assert log.count(ring) == log.count(stats) == 1 and log.index(ring) < log.index(stats)
    split = log.replace(ring, prefix + ring)
    release = '[VRAM-ARENA] last release'
    (path / 'stderr').write_text(split)
    assert gate.arm(path, seal()) == '-'
    for wrong in [log.replace(ring, prefix * 2 + ring), log.replace(ring, 'W ' + ring), log.replace(ring, ' ' + ring),
                  log.replace(ring, prefix + 'text ' + ring), log.replace(ring, prefix + ring.strip() + '  '),
                  split.replace('slots=68', 'slots=67'),                      # the record itself stays exact
                  split.replace(stats, prefix + stats),                       # no message lost its prefix
                  split.replace(warmup, prefix + warmup),                     # two prefixes, one message
                  log.replace(release, prefix + warmup + release),            # a repeat is still a repeat
                  log.replace(warmup, '') + prefix + warmup,                  # out of order, no message after it
                  log + prefix + gate.PLAN + 'ring']:
        assert wrong != log
        (path / 'stderr').write_text(wrong)
        with pytest.raises(ValueError):
            gate.arm(path, seal())
    (path / 'stderr').write_text(log)
    assert seal() == pin

    # Host inotify watches used up: UCX says so once on stdout at start-up. Nothing else may print there.
    guard = (path / 'guard').read_text()
    ucx = ('[1797998991.789640] [host-1:2227747:f]        vfs_fuse.c:305  UCX  ERROR '
           'inotify_add_watch(/run/user/1000/ucx) failed: No space left on device\n')
    for text, good in [(ucx, True), (ucx * 2, False), (ucx + 'x\n', False), ('x\n', False), ('\n', False),
                       (ucx.replace('vfs_fuse', 'ib_device'), False), (ucx.replace('/run/user/1000/ucx', '/tmp'), False),
                       (ucx.replace('No space left on device', 'Permission denied'), False),
                       (ucx.replace('device\n', 'device x\n'), False), ('x ' + ucx, False)]:
        (path / 'guard').write_text(guard.replace('\npeak_KiB', '\n' + text + 'peak_KiB'))
        if good:
            assert gate.arm(path, seal()) == '-'
        else:
            with pytest.raises(ValueError, match='guard does not identify capture'):
                gate.arm(path, seal())
    (path / 'guard').write_text(guard)
    assert seal() == pin

    # A stale recovery override must not be accepted even if the producer reseals all evidence.
    instrumentation['environment'] = sorted(set(gate.ENV) | {'SYCL_PREFLIGHT_USE_RECOVERY=1'})
    (path / 'env').write_text(json.dumps(instrumentation, sort_keys=True, separators=(',', ':')))
    evidence['instrumentation'] = gate.digest(path / 'env')
    (path / 'evidence.json').write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match='unexpected environment'):
        gate.arm(path, seal())


def test_whole_lines(gate):
    prefix, record = '2.27.573.474 W ', gate.PLAN + 'ring\n'
    plain = ['0.00.000.001 I a\n', record, 'raw\n', prefix + 'b\n']
    assert list(gate.whole_lines(plain)) == plain
    assert list(gate.whole_lines([prefix + record, record, 'b\n', 'c\n'])) == [record, record, prefix + 'b\n', 'c\n']
    for wrong in [[prefix + record], [prefix + record, prefix + 'b\n'], [prefix + record, prefix + record, 'b\n']]:
        with pytest.raises(ValueError, match='log prefix'):
            list(gate.whole_lines(wrong))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

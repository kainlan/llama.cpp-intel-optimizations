"""Read-only Q4R diagnostic checks. Receipt SHA-256 must come from independent custody.

Checks the published plan and private DOT4 records, not timing, hardware health or
who ran a command. Never discovers devices, launches a process or issues approval.
"""

import argparse
import hashlib
import importlib
import itertools
import json
import re
from pathlib import Path
from typing import Any

projection = importlib.import_module('check-q4r-projection')
require = projection.require
ENV = sorted(['GGML_CPU_FA_F16_ROWS=1', 'GGML_SYCL_CPU_Q8_ROW_GROUPS=1', 'GGML_SYCL_F16_DOT4=tiled',
              'GGML_SYCL_MOE_PP_Q8_0_HYBRID=1', 'GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1', 'GGML_SYCL_DISABLE_GRAPH=1',
              'GGML_SYCL_OP_TIMEOUT_MS=180000', 'GGML_SYCL_Q4R_PLACEMENT=1', 'LLAMA_GRAPH_RESULT_DEBUG=0',
              'LLAMA_GRAPH_REUSE_DISABLE=1', 'LLAMA_KV_ROWS_DISABLE=1', 'LLAMA_QWEN4_PLE_IM2COL=1',
              'LLAMA_QWEN4_PLE_OVERLAP=1', 'ONEAPI_DEVICE_SELECTOR=level_zero:0', 'ZES_ENABLE_SYSMAN=1'])
PLAN = '[SYCL-Q4R-PLAN] '
DOT = '[SYCL-Q4R-DOT4] '
LOG_PREFIX = re.compile(r'\d+\.\d{2}\.\d{3}\.\d{3} [DIWE] ')
# A host with no inotify watches left makes UCX (loaded by oneCCL) print this once at start-up.
UCX_WATCH = re.compile(r'\[\d+\.\d{6}\] \[[\w.-]+:\d+:\w+\] +vfs_fuse\.c:\d+ +UCX +ERROR '
                       r'inotify_add_watch\(/run/user/\d+/ucx\) failed: No space left on device')
SHARDS = ['58df3f449eefddd513b383073720fd9781a3e61e78736a450ef66995537f0f50',
          '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e']
GEOMETRY = ('device=0 ctx=1048576 ubatch=512 kv_slots=40 ring_room=75759616 mmvq=190709760 mmid=0 '
            'onednn=58720256 pp_depth=1 pp_weight=142606336 pp_activation=99614720 pp_output=199229440 '
            'pp_scratch=441450496')
FILES = ('manifest.json', 'rows.bin', 'prompt-routes.bin', 'evidence.json', 'dot4.json', 'stderr',
         'guard', 'inner.rc', 'outer.rc', 'env', 'hashes')


def validate(doc: dict[str, Any], path: Path, serial: bool) -> None:
    role = 'serial-reference' if serial else 'tiled-replay'
    fields = {'model', 'load', 'slot', 'generation', 'context', 'device', 'queue', 'plan'}
    require(type(doc) is dict and doc.keys() == fields | {'capture', 'role', 'weight', 'calls'} and
            all(type(doc[k]) is int and int(k not in ('slot', 'device')) <= doc[k] < 2**64 for k in fields),
            'invalid ownership record')
    require(doc['role'] == role and doc['capture'] == str(path.resolve()) and doc['device'] == 0 and
            doc['weight'] == 'blk.1.ple_conv1d.weight' and doc['plan'] == 8388608 and doc['slot'] < 2**32 - 1,
            'wrong arm, owner or plan')
    calls: list[dict[str, int]] = doc['calls']
    require(type(calls) is list and len(calls) == 131, 'missing or extra PLE calls')
    last_graph = 1  # The fixed two-token warmup precedes traced prompt graphs.
    last_drain = 0
    for i, call in enumerate(calls):
        require(type(call) is dict and call.keys() == {'graph', 'drain', 'tokens', 'width', 'events', 'request'} and
                all(type(v) is int and 0 < v < 2**64 for v in call.values()), f'bad call {i}')
        tokens = (512, 512, 512, 230)[i] if i < 4 else 1
        width = (1 if serial else 2048) if i < 4 else 8192
        require(call['graph'] > last_graph and call['drain'] >= max(call['graph'], last_drain) and
                (i < 4 or call['graph'] > last_drain) and call['tokens'] == tokens and call['width'] == width and
                call['events'] == 8192 // width and call['request'] == (8 * width * tokens + 255) // 256 * 256,
                f'invalid submission or drain at call {i}')
        last_graph, last_drain = call['graph'], call['drain']


def tiles(doc):
    for call in doc['calls'][:4]:
        for first in range(0, 8192, call['width']):
            yield (f"{DOT}device=0 graph={call['graph']} weight={doc['weight']} tokens={call['tokens']} "
                   f"first={first} channels={call['width']} bytes={call['request']} recording=0")


def expected_experts():
    rows = set()
    for layer in range(40):
        for index in range(256):
            d = int(layer * 256 + index < 6604)
            for role in ('gate', 'up', 'down'):
                rows.add(f'expert layer={layer} role={role} index={index} resident={d} target={d-1} layout={d} backing={d}')
    return rows


def scratch(final):
    for cohort, planned in [('mmq-src1-q8', 4718848), ('mul-mat-dequant-f16-src0', 1017118720),
                            ('mul-mat-dequant-f16-src1', 8388608), ('moe-host-scatter', 65568)]:
        held = planned if final and not cohort.endswith('src0') else 0
        yield f'scratch device=0 cohort={cohort} bytes={held} planned={planned}'


def plan_records(doc):
    for _ in range(2):
        yield from scratch(False)
    experts = expected_experts()
    for seq in (1, 2):
        owner = (f"model={doc['model']} load={doc['load']} slot={doc['slot']} generation={doc['generation']} "
                 f'version=3 sequence={seq}')
        yield f'begin {GEOMETRY} {owner}'
        for slot in range(40):
            yield f'kv slot={slot} target=-1'
        yield from experts
        yield f'end experts=30720 {owner}'
    for size in (1814646528, 952203776, 1770088832, 1073738752, 1814646528, 952203776):
        yield f'compute device=0 bytes={size} zone=runtime term=2888385280'
    yield 'ring device=0 slots=68 region=34 slot_bytes=1114112 bytes=75759616'
    yield from scratch(True)


def placement_digest(doc):
    # Normalize process-local owner IDs only after requiring exact agreement with both raw frames.
    canonical = dict(doc, model=1, load=1, slot=0, generation=1)
    data = {'plan': sorted(plan_records(canonical)), 'host_kv_layers': 10}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_plan(lines, doc):
    expected = iter(plan_records(doc))
    for record in expected:
        if record.startswith(('kv ', 'expert ')):
            # Slot and expert publication order within each section is immaterial. Check multiplicity.
            count = 40 if record.startswith('kv ') else 30720
            section = {record} | {next(expected) for _ in range(count - 1)}
            for _ in range(count):
                actual = next(lines, None)
                require(actual in section, f'missing, duplicate or changed placement: {actual}')
                section.remove(actual)
        else:
            require(next(lines, None) == record, f'missing or changed plan: {record}')
    require(next(lines, None) is None, 'extra plan record')


def whole_lines(stream):
    # common_log writes a line's prefix and its message in separate calls, and Q4R records go straight to
    # stderr, so a record can land between the two. Give that prefix back to the message that lost it: the
    # next line that is not a record. The record's own text is not changed, and nothing else is repaired.
    owed = ''
    for raw in stream:
        match = LOG_PREFIX.match(raw)
        if match and raw.startswith((PLAN, DOT), match.end()):
            require(not owed, 'second log prefix before a message')
            owed = match[0]
            raw = raw[match.end():]
        elif owed and not raw.startswith((PLAN, DOT)):
            require(not match, 'log prefix without a message')
            raw = owed + raw
            owed = ''
        yield raw
    require(not owed, 'log prefix without a message')


def check_log(path, doc):
    # Warmup runs before the private witness binds. Verify it separately from the four PP calls.
    warmup = (f"{DOT}device=0 graph=1 weight={doc['weight']} tokens=2 first=0 "
              'channels=8192 bytes=131072 recording=0')
    pending = itertools.chain((warmup,), tiles(doc))
    plan = []
    stats = kv = ring = released = 0
    with path.open(encoding='utf-8') as stream:
        for raw in whole_lines(stream):
            line = raw.removesuffix('\n')
            if '[SYCL-Q4R-' in line:
                require(raw.endswith('\n') and line.startswith((PLAN, DOT)), 'malformed Q4R record')
                if line.startswith(PLAN):
                    plan.append(line[len(PLAN):])
                else:
                    require(line == next(pending, None), 'unexpected or reordered DOT4 tile')
            if '[SCRATCH-STATS]' in line and 'cohort=mul-mat-dequant-f16-src1 ' in line:
                stats += 1
                match = re.search(r'device=0 cohort=mul-mat-dequant-f16-src1 uses=(\d+) allocs=1 op_growths=0 '
                                  r'capacity=8192\.0 KB planned=8192\.0 KB peak_demand=([0-9.]+) KB$', line)
                minimum = max(call['request'] for call in doc['calls']) / 1024
                require(match and int(match[1]) >= 131 and minimum <= float(match[2]) <= 8192,
                        'invalid scratch accounting')
            if 'kv residency:' in line:
                require(line.count('kv residency:') == 1 and line.endswith(
                    'kv residency: 0 layer(s) on device, 10 on the host KV tier, 0 on CPU'), 'wrong KV residency')
                kv += 1
            if '[MOE-EXEC] summary:' in line or 'layer-ubatches ring' in line:
                require(line.count('layer-ubatches ring') == 1 and line.count('[MOE-EXEC] summary:') == 1 and
                        line.endswith('[MOE-EXEC] summary: 52 layer-ubatches ring, 18 cpu, 4 forced, 5268 MiB streamed, '
                                      '216 windows, 52 exposed, 0 misses'), 'wrong executor summary')
                ring += 1
            if '[VRAM-ARENA] last release' in line:
                require('[VRAM-ARENA] last release on device 0 (model-release)' in line, 'wrong arena release')
                released += 1
            require(not re.search(r'op_growths=[1-9]|hold_spills_|\[SYCL-ASYNC-FAILURE\]', line), 'backend failure')
    require(next(pending, None) is None, 'short DOT4 trace')
    require((stats, kv, ring, released) == (1, 2, 1, 1), 'missing scratch, KV, ring or release evidence')
    check_plan(iter(plan), doc)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def parse(data):
    try:
        return json.loads(data, object_pairs_hook=projection.prefix.unique_fields)
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid receipt JSON: {exc}') from exc


def arm(path, pin, reference=None):
    raw = (path / 'receipt.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, 'wrong external receipt pin')
    receipt = parse(raw)
    doc = parse((path / 'dot4.json').read_bytes())
    validate(doc, path, reference is None)
    require(receipt == {'capture': doc['capture'], 'role': doc['role'], 'reference': reference,
                        'files': {name: digest(path / name) for name in FILES}}, 'wrong receipt or artifacts')
    evidence = parse((path / 'evidence.json').read_bytes())
    require(evidence['shards'] == SHARDS and evidence['build'] == receipt['files']['hashes'] and
            evidence['instrumentation'] == receipt['files']['env'], 'wrong build, shards or settings')
    require(evidence['placement'] == placement_digest(doc), 'wrong placement digest')
    command, output = guard_and_build(path, 'test-q4r-fixed-prefix', 'layers', ENV)
    quiet = not output or (len(output) == 1 and UCX_WATCH.fullmatch(output[0]))
    require(quiet and len(command) == 11 and command[3] == str(path.resolve().parent) and
            command[5] == doc['capture'] and command[7] == doc['role'] and
            command[8].endswith('/tp42-ra16/logs/grouped/manifest.json') and
            command[9].endswith('/tp42-capture/logs/wallref/rows.bin') and
            command[10].endswith('scripts/sycl-moe-exec-prompts/code-2k.txt'), 'guard does not identify capture')
    check_log(path / 'stderr', doc)
    return command[-5]


def guard_and_build(path, binary, trace, environment):
    raw_env = (path / 'env').read_bytes()
    env = parse(raw_env)
    require(type(env) is dict and type(env.get('driver')) is str and env['driver'].strip() and
            env == {'card': '0000:04:00.0', 'driver': env['driver'], 'trace': trace, 'profiler': False,
                    'environment': environment} and env['profiler'] is False and
            raw_env == json.dumps(env, sort_keys=True, separators=(',', ':')).encode(), 'unexpected environment')
    inventory = (path / 'hashes').read_bytes().decode()
    names: list[str] = []
    for line in inventory.splitlines(keepends=True):
        match = re.fullmatch(r'[0-9a-f]{64}  ([^/\s]+)\n', line)
        if not match or (names and match[1] <= names[-1]):
            raise ValueError('invalid build inventory')
        names.append(match[1])
    require(binary in names and all(
        sum(bool(re.fullmatch(lib + r'\.so(?:\.\d+)*', name)) for name in names) == 1
        for lib in ('libggml-base', 'libggml-cpu')), 'missing build inputs')
    require(not any(p.startswith(('libllama', 'libggml.so', 'libggml-sycl')) for p in names),
            'ordinary library in private inventory')
    require(all((path / name).read_bytes() == b'0\n' for name in ('inner.rc', 'outer.rc')), 'failed process')
    guard = (path / 'guard').read_text().splitlines()
    require(len(guard) >= 2 and guard[0].count(' cmd: ') == 1, 'missing or duplicate guard')
    header, payload = guard[0].split(' cmd: ')
    match = re.fullmatch(
        r'# bench-guard: VALID pci=0000:04:00\.0 card=/sys/class/drm/card\d+ pre_throttle=0 post_throttle=0 '
        r'pre_shmem_raw=\d+kB pre_tmpfs=\d+kB pre_shmem_eff=\d+kB post_shmem_raw=\d+kB '
        r'post_tmpfs=\d+kB post_shmem_eff=\d+kB pre_remainder=\d+kB pre_backing=(\d+)kB '
        r'post_remainder=\d+kB post_backing=(\d+)kB', header)
    peak = re.fullmatch(r'peak_KiB ([1-9]\d*) peak_vram_MiB [1-9]\d* inner_rc 0', guard[-1])
    require(match and peak and max(int(match[1]), int(match[2]), int(peak[1])) < 100 * 1024**2, 'invalid guard')
    command = payload.split()
    require(len(command) >= 5 and command[:2] == ['python3', '-B'] and command[2].endswith('/monitor.py') and
            command[4].endswith('/' + binary), 'wrong guard command')
    return command, guard[1:-1]


PROBE_ENV = sorted(['GGML_SYCL_DISABLE_GRAPH=1', 'GGML_SYCL_F16_DOT4=tiled', 'GGML_SYCL_Q4R_PLACEMENT=1',
                    'GGML_SYCL_ZERO_ALLOC_TRACE=1', 'ONEAPI_DEVICE_SELECTOR=level_zero:0', 'ZES_ENABLE_SYSMAN=1'])


def probe_cases():
    for t in (512, 230, 1):
        for i in range(10):
            yield t, i, (i + 1 if t > 1 and i in (1, 2) else 0)


def probe_trace(serial):
    for graph, (t, _, inject) in enumerate(probe_cases(), 1):
        plane = (8 * t + 255) & ~255
        demand = 8 * t * (8192 if t == 1 else 2048)
        yield (f'[SYCL-ZERO-ALLOC-TRACE] device=0 f16-src1 node=dot4 full={65536 * t} '
               f'plane={plane} demand={demand}')
        if t == 1:
            continue  # PP-only trace; decode is checked through the returned-event and site counters.
        width = 1 if serial else 2048
        for i in range(inject - 2 if inject else 8192 // width):
            yield (f'{DOT}device=0 graph={graph} weight=blk.1.probe.weight tokens={t} first={width * i} '
                   f'channels={width} bytes={plane if serial else demand} recording=0')


def check_probe_log(stream, serial):
    pending = probe_trace(serial)
    stats = held = 0
    cohort = 'cohort=mul-mat-dequant-f16-src1 '
    for raw in stream:
        line = raw.removesuffix('\n')
        if '[SYCL-Q4R-DOT4' in line or 'f16-src1 node=' in line:
            require(raw.endswith('\n') and line == next(pending, None), 'wrong graph walk or returned tile')
        if cohort in line and '[SYCL-Q4R-PLAN]' in line:
            held += 1
            require(line == PLAN + 'scratch device=0 ' + cohort + 'bytes=8388608 planned=0', 'wrong holding')
        if cohort in line and '[SCRATCH-STATS]' in line:
            stats += 1
            match = re.fullmatch(r'\[SCRATCH-STATS\] device=0 ' + cohort + r'uses=(\d+) allocs=1 op_growths=0 '
                                 r'capacity=8192\.0 KB planned=0\.0 KB peak_demand=(\d+)\.0 KB', line)
            require(match and int(match[1]) >= 30 and int(match[2]) == (64 if serial else 8192), 'bad scratch stats')
        require(not re.search(r'op_growths=[1-9]|hold_spills_|\[SYCL-(?:ASYNC-FAILURE|SYNC-DIAG)\]', line),
                'backend failure')
    require(next(pending, None) is None and stats == held == 1, 'incomplete DOT4 evidence')


def check_probe_rows(rows, serial):
    output = iter(rows)
    for t, i, inject in probe_cases():
        n = 1 if t == 1 or inject == 3 else 8192 if serial or inject == 2 else 4
        require(next(output, None) == (
            f'private T={t} inject={inject} status={-int(inject == 3)} calls={1 + n + bool(inject)} '
            f'declined={int(bool(inject))} engaged={n} ok=1'), 'unexpected decline or submission count')
        if inject == 3:
            continue
        prefix = '' if serial else f'legacy_mismatches=0/{8192 * t} '
        require(re.fullmatch(prefix + f'C=8192 T={t} S=1 f32=0 pass={i % 5} ' +
                             r'compute_us=\d+\.\d sequential_diff=\d+ pairwise_diff=\d+ ok=1', next(output, '')),
                'missing or mismatched output')
        if t == 1 and i % 5 == 4:
            require(next(output, None) == f'replays=0 rebind={i // 5}', 'unexpected replay or missing rebind')
    require(next(output, None) is None, 'extra guard output')


def probe_arm(path, pin, reference, parent_pin=None):
    serial = parent_pin is None
    raw = (path / 'receipt.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, 'wrong external receipt pin')
    files = {name: digest(path / name) for name in ('guard', 'stderr', 'hashes', 'env', 'inner.rc', 'outer.rc')}
    stream = reference / 'ref.bin'
    require(not stream.is_symlink() and stream.is_file() and stream.stat().st_size == 219152384, 'wrong reference')
    files['ref.bin'] = digest(stream)
    role = '--write-serial' if serial else '--check-tiled'
    require(parse(raw) == {'capture': str(path.resolve()), 'role': role, 'reference': parent_pin, 'files': files},
            'wrong fixture receipt or artifacts')
    command, rows = guard_and_build(path, 'test-q4r-dot4-device', 'dot4', PROBE_ENV)
    require(command[3] == str(path.resolve()) and command[5:] == [role, str(stream.resolve())], 'wrong fixture arm')
    check_probe_rows(rows, serial)
    with (path / 'stderr').open(encoding='utf-8') as log:
        check_probe_log(log, serial)
    return files['hashes'], files['env'], files['ref.bin'], command[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true', help='model-free DOT4 fixture only')
    for name in ('ra16', 'wallref', 'reference', 'replay'):
        parser.add_argument('--' + name, required=name == 'reference', type=Path)
    parser.add_argument('--reference-sha', required=True)
    parser.add_argument('--replay-sha')
    args = parser.parse_args()
    try:
        require((args.replay is None) == (args.replay_sha is None), 'provide replay and pin together')
        if args.probe:
            require(not args.ra16 and not args.wallref, 'model files not allowed with --probe')
            baseline = probe_arm(args.reference, args.reference_sha, args.reference)
            if args.replay:
                require(baseline == probe_arm(args.replay, args.replay_sha, args.reference, args.reference_sha),
                        'different fixture builds, inputs or settings')
            print(json.dumps({'probe': 'pair' if args.replay else 'serial only', 'reference_sha256': baseline[2]}))
            return
        require(args.ra16 and args.wallref, 'model receipts require --ra16 and --wallref')
        require(arm(args.reference, args.reference_sha) == '-', 'reference used replay input')
        if args.replay:
            require(arm(args.replay, args.replay_sha, args.reference_sha) == str(args.reference.resolve()),
                    'wrong reference input')
            for name in ('guard', 'stderr', 'dot4.json', 'receipt.json'):
                require(not (args.reference / name).samefile(args.replay / name), f'shared {name}')
        result = projection.check(args.ra16, args.wallref, args.reference, args.replay)
    except (ValueError, TypeError, KeyError, IndexError, EOFError, OSError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == '__main__':
    main()

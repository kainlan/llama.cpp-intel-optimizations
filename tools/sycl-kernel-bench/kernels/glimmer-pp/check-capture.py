"""Offline checks for one guarded G31 graph-overlay capture (Glimmer sections 13 and 57)."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

EXPECTED = 'ccac730b7dc72db0f55e01980ab2b1e0ee9aa8b05492abc08999ea5753e1711e'


def check(data: bytes, log: str) -> None:
    if not log.startswith('# bench-guard: VALID pci=0000:04:00.0 '):
        raise ValueError('missing B70 bench guard')
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError('capture does not match section 13')
    lines = log.splitlines()
    for expected in (
        'captured=40 n_vocab=202048 n_swa=2048 n_layer_swa=39 input_tokens=2066 finite=1',
        'JOINT ep=153', 'ZGAF kv=312', 'U5WR gate_up=306 down=153 qg=309 o=153',
    ):
        if lines.count(expected) != 1:
            raise ValueError(f'expected once: {expected}')
    for key in ('JOINT ', 'ZGAF ', 'U5WR '):
        if sum(line.startswith(key) for line in lines) != 1:
            raise ValueError(f'duplicate diagnostic report: {key}')
    for name in ('libllama.so.1', 'libggml-sycl.so.1', 'libexperiment.so'):
        if sum(line.startswith('loaded=') and Path(line[7:]).name == name for line in lines) != 1:
            raise ValueError(f'expected one loaded {name}')
    final = [line for line in lines if line.startswith('[GRAPH-DIAG] phase=final') and 'calls=40 ' in line]
    if len(final) != 1 or 'calls=40 pp=4 tg=36' not in final[0] or not re.search(
        r'full_record=3/3 fail=0 full_replay=30\b', final[0]
    ):
        raise ValueError('unexpected graph record/replay counts')
    if 'leaked mem_handle' in log or 'stream_dma_refusals=0 device_copies_outside_materialization=0' not in log:
        raise ValueError('memory ownership or placement')
    for cohort in ('mmq-src1-q8', 'mul-mat-dequant-f16-src0', 'mul-mat-dequant-f16-src1'):
        stats = [line for line in lines if f'cohort={cohort} ' in line]
        if not stats or not all('op_growths=0 ' in line for line in stats):
            raise ValueError(f'check scratch: {cohort}')
    for counts in ('Q4_K projections 0/624', 'Q4_K residual and norm 0/306',
                   'Q4_K gate pack 0/312', 'Q4_K heads 0/156'):
        if not re.search(re.escape(counts) + r'\b', log):
            raise ValueError(f'alias checks: {counts}')
    # Three recordings, not one log entry per replay. The last gate follows a gather.
    groups = Counter((f'Qcur-{i}', '4' if i < 51 else '3') for i in range(52) for _ in range(3))
    groups.update({(f'ffn_gate-{i}', '2'): 3 for i in range(52)})
    prefixes = groups.copy()
    del prefixes['Qcur-0', '4']
    del prefixes['ffn_gate-51', '2']
    gates = Counter({(f'attn_o_proj-{i}', '4096'): 3 for i in range(52)})
    gates.update({(f'ffn_out-{i}', '19968'): 3 for i in range(52)})
    heads = Counter({(f'Qcur_rope-{i}', str(int(i % 4 != 3)), '1', str(int(i != 51))): 3 for i in range(52)})
    for pattern, want in (
        (r'grouped Q4_K projections: (\S+) count=(\d+)', groups),
        (r'joined Q4_K prefix: (\S+) count=(\d+)', prefixes),
        (r'joined Q4_K gate: (\S+) k=(\d+)', gates),
        (r'joined Q4_K heads: (\S+) rope=(\d) kv=(\d) cast=(\d)', heads),
    ):
        if Counter(re.findall(pattern, log)) != want:
            raise ValueError(f'wrong decode coverage: {pattern}')


def projection_times(log: str) -> list[dict[str, int]]:
    """Partition each process-to-logits interval, without comparing host and device epochs."""
    records = [line.split() for line in log.splitlines() if line.startswith(('PP_WALL', 'PP_EVENT'))]
    # Q, K leaves and fold, V leaves and fold, attention gate, O, joint, down.
    order = 'QLFLFQOJD' * 51 + 'QLFLF'
    if len(records) != 3 * (1 + len(order)):
        raise ValueError('wrong number of profiling records')
    rows = iter(records)
    result = []
    last = 0
    for start in (0, 528, 1040):
        tag, pos, duration = next(rows)
        if (tag, pos) != ('PP_WALL', str(start)):
            raise ValueError(f'wrong profiling batch at {start}')
        totals: Counter[str] = Counter()
        prev = ''
        for kind in order:
            tag, pos, name, begin_ns, end_ns = next(rows)
            begin, end = int(begin_ns), int(end_ns)
            if (tag, pos, name) != ('PP_EVENT', str(start), kind) or not 0 < begin < end or begin < last:
                raise ValueError(f'wrong or overlapping event at {start}: {kind}')
            if prev:
                totals[prev + kind] += begin - last
            totals[kind] += end - begin
            prev, last = kind, end
        wall = int(duration)
        outside = wall - sum(totals.values())
        if outside < 0:
            raise ValueError(f'device span exceeds host interval at {start}')
        result.append(dict(start=start, wall=wall, outside=outside, **totals))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('log', type=Path)
    parser.add_argument('--events', action='store_true', help='require the optional queue profiling records')
    args = parser.parse_args()
    try:
        log = args.log.read_text(errors='replace')
        check(args.capture.read_bytes(), log)
        if args.events:
            for row in projection_times(log):
                print('ns:', ' '.join(f'{key}={value}' for key, value in row.items()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print('40 exact rows; joint, K/V, graph replay, scratch and alias checks passed')


if __name__ == '__main__':
    main()

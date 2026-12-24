"""Offline checks for one guarded G31 graph-overlay capture (Glimmer sections 13 and 57)."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

EXPECTED = 'ccac730b7dc72db0f55e01980ab2b1e0ee9aa8b05492abc08999ea5753e1711e'


# ur0k hooks: the library prints the switches as parsed (switches.hpp) and one counter per hook at exit.
SWITCHES = re.compile(r'GLIMMER switches best=([01]) fa_tile=(-?\d+) mask_once=([01]) norm=([01]) qhint=([01]) '
                      r'hints_built=([01])')
HOOK_LINES = ('GLIMMER switches ', '9IO2 norm=', 'QHINT q=', 'FATILE ops=', 'MASKONCE staged=')


def counter(lines: list[str], pattern: str) -> tuple[int, ...]:
    found = [m for line in lines if (m := re.fullmatch(pattern, line))]
    if len(found) != 1:
        raise ValueError(f'expected one counter line: {pattern}')
    return tuple(int(g) for g in found[0].groups())


def check_hooks(lines: list[str], full: int, warm: int = 0) -> dict[str, int]:
    """Pair each switch with its counter. A hook that is on must have run: an earlier capture passed with a hook
    that never ran. A hook that is off must not have run. Returns the switches."""
    for key in HOOK_LINES:
        if sum(line.startswith(key) for line in lines) != 1:
            raise ValueError(f'expected one diagnostic report: {key.strip()}')
    best, tile, mask_once, norm, qhint, hints = counter(lines, SWITCHES.pattern)
    tile_on = tile in (128, 256)  # mask-tile.hpp tile_supported(); any other value leaves the hook off
    norms, = counter(lines, r'9IO2 norm=(\d+)')
    hinted, = counter(lines, r'QHINT q=(\d+)')
    tiles, = counter(lines, r'FATILE ops=(\d+)')
    staged, reused = counter(lines, r'MASKONCE staged=(\d+) reused=(\d+)')
    if qhint and not hints:
        raise ValueError('GLIMMER_QHINT is on but libexperiment.so was built without GLIMMER_HINTS')
    # Exact where every 512-row batch takes the hook: 101 fused norms and 103 Q/gate launches per batch.
    if norms != (101 * full if norm else 0):
        raise ValueError(f'fused norm {"on" if norm else "off"}: 9IO2 norm={norms}, want {101 * full if norm else 0}')
    if hinted != (103 * full if qhint else 0):
        raise ValueError(f'Q hint {"on" if qhint else "off"}: QHINT q={hinted}, want {103 * full if qhint else 0}')
    # Only start-0 batches (the first and each warm one) have the proven causal mask, 52 attention ops each.
    if tiles != (52 * (1 + warm) if tile_on else 0):
        raise ValueError(f'attention tiles {"on" if tile_on else "off"}: FATILE ops={tiles}, '
                         f'want {52 * (1 + warm) if tile_on else 0}')
    # A graph that runs directly has two masks for its 52 attention ops: 2 staged, 50 reused, short batches and decodes
    # included. A recorded or replayed graph counts nothing, so the number of graphs is only bounded from below here.
    if (staged < 2 * full or staged % 2 or reused != 25 * staged) if mask_once else staged + reused:
        raise ValueError(f'mask once {"on" if mask_once else "off"}: MASKONCE staged={staged} reused={reused}, '
                         f'want {f"at least {2 * full} staged and 25 reused for each" if mask_once else "0 and 0"}')
    return dict(best=best, fa_tile=tile if tile_on else 0, mask_once=mask_once, norm=norm, qhint=qhint)


def check(data: bytes, log: str, warm: int = 0, legacy: bool = False) -> None:
    if not log.startswith('# bench-guard: VALID pci=0000:04:00.0 '):
        raise ValueError('missing B70 bench guard')
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError('capture does not match section 13')
    lines = log.splitlines()
    full = 3 + warm  # 512-token batches, each with every full-prompt projection
    for expected in (
        'captured=40 n_vocab=202048 n_swa=2048 n_layer_swa=39 input_tokens=2066 finite=1',
        f'JOINT ep={51 * full}', f'ZGAF kv={104 * full}',
        f'U5WR gate_up={102 * full} down={51 * full} qg={103 * full} o={51 * full}',
        *([f'warm={warm} rows identical to the first'] if warm else []),
    ):
        if lines.count(expected) != 1:
            raise ValueError(f'expected once: {expected}')
    for key in ('JOINT ', 'ZGAF ', 'U5WR '):
        if sum(line.startswith(key) for line in lines) != 1:
            raise ValueError(f'duplicate diagnostic report: {key}')
    if not legacy:
        check_hooks(lines, full, warm)
    for name in ('libllama.so.1', 'libggml-sycl.so.1', 'libexperiment.so'):
        if sum(line.startswith('loaded=') and Path(line[7:]).name == name for line in lines) != 1:
            raise ValueError(f'expected one loaded {name}')
    calls = f'calls={40 + warm} '
    final = [line for line in lines if line.startswith('[GRAPH-DIAG] phase=final') and calls in line]
    if len(final) != 1 or f'{calls}pp={4 + warm} tg=36' not in final[0] or not re.search(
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


# Q, K leaves and fold, V leaves and fold, attention gate, O, joint, down.
# The last layer keeps only its Q/K/V batched: the rest follows the one-row gather.
LAYER = 'QLFLFQOJD'
ORDER = LAYER * 51 + 'QLFLF'
COLD = (0, 528, 1040)
# Empty prefix again, after a context reset in the same process.
WARM = ('warm1', 'warm2', 'warm3')


def projection_events(log: str, batches: tuple[int | str, ...] = COLD) -> list[dict[str, Any]]:
    """Return start, host wall and ordered (kind, begin, end) device events of each batch, in ns."""
    records = [line.split() for line in log.splitlines() if line.startswith(('PP_WALL', 'PP_EVENT'))]
    if len(records) != len(batches) * (1 + len(ORDER)):
        raise ValueError('wrong number of profiling records')
    rows = iter(records)
    result = []
    last = 0
    for start in batches:
        tag, pos, duration, *extra = next(rows)
        if (tag, pos, extra) != ('PP_WALL', str(start), []):
            raise ValueError(f'wrong profiling batch at {start}')
        events = []
        for kind in ORDER:
            row = next(rows)
            if row[:3] != ['PP_EVENT', str(start), kind] or len(row) != 5:
                raise ValueError(f'wrong event at {start}: {kind}')
            begin, end = int(row[3]), int(row[4])
            if not 0 < begin < end or begin < last:
                raise ValueError(f'empty or overlapping event at {start}: {kind}')
            events.append((kind, begin, end))
            last = end
        if int(duration) < last - events[0][1]:
            raise ValueError(f'device span exceeds host interval at {start}')
        result.append(dict(start=start, wall=int(duration), events=events))
    return result


def projection_times(log: str, batches: tuple[int | str, ...] = COLD) -> list[dict[str, Any]]:
    """Partition each process-to-logits interval, without comparing host and device epochs."""
    result = []
    for row in projection_events(log, batches):
        totals: Counter[str] = Counter()
        prev, last = '', 0
        for kind, begin, end in row['events']:
            if prev:
                totals[prev + kind] += begin - last
            totals[kind] += end - begin
            prev, last = kind, end
        outside = row['wall'] - sum(totals.values())
        result.append(dict(start=row['start'], wall=row['wall'], outside=outside, **totals))
    return result


def steady_layers(row: dict[str, Any]) -> dict[str, Any]:
    """Partition layers 1..50, each from its Q start to the next layer's Q start.

    Layer 0 carries first-use costs. The last layer and both ends of the host
    interval are not in here. Sums are exact; scale by 51 / periods only to report.
    """
    kinds = dict(zip('QLFOJD', ('q_gate', 'kv', 'kv', 'o', 'joint', 'down')))
    # Positions inside LAYER, because both the attention gate and Q are 'Q'.
    gaps = {5: 'gate_to_o', 6: 'o_to_joint', 8: 'down_to_q'}
    n = len(LAYER)
    events = row['events']
    ns: Counter[str] = Counter()
    for i in range(n, 51 * n):
        kind, begin, end = events[i]
        ns[kinds[kind]] += end - begin
        ns[gaps.get(i % n, 'other_gaps')] += events[i + 1][1] - end
    # Median over all 51 layers with an O product: the cold first one does not move it.
    attention = median(events[i + 6][1] - events[i + 5][2] for i in range(0, 51 * n, n))
    return dict(periods=50, ns=dict(ns), median_gate_to_o_ns=attention)


def trace_charges(log: str, row: dict[str, Any]) -> dict[str, Any]:
    """Charge every device nanosecond of one batch to the graph node that submitted it.

    A mark holds the queue's last event after its node. The queue is in order, so
    a node owns the time from the previous mark's end to its own end, gaps included.
    oneAPI 2026.2 answers with a new marker command when the node's own command has
    no event. Nodes that only view a tensor submit nothing else: their median is the
    cost of one marker, already included in every charge. Subtract it only to report.
    """
    batch = str(row['start'])
    hosts = [line.split()[2:] for line in log.splitlines() if line.startswith(f'PP_HOST {batch} ')]
    if len(hosts) != 1 or len(hosts[0]) != 3:
        raise ValueError(f'expected one host record at {batch}')
    first, graph_end, graphs = map(int, hosts[0])
    if not 0 <= first < graph_end <= row['wall'] or graphs != 1:
        raise ValueError(f'wrong host interval at {batch}')
    marks = [line.split()[2:] for line in log.splitlines() if line.startswith(f'PP_MARK {batch} ')]
    if len(marks) < 2 or any(len(m) != 6 for m in marks):
        raise ValueError(f'wrong marks at {batch}')
    # The first batch of a process finds no earlier event. Start at its first node instead.
    if marks[0][0] != 'base' and (row['start'] != 0 or marks[0][:2] != ['GET_ROWS', 'embd']):
        raise ValueError(f'missing base mark at {batch}')
    pending = list(row['events'])
    last = base = int(marks[0][5])
    host = 0
    layer = -1
    charges: list[dict[str, Any]] = []
    for label, name, host_ns, _, begin, end in marks[1:]:
        t = int(begin), int(end)
        if not 0 < last <= t[0] <= t[1] or int(host_ns) < host:
            raise ValueError(f'mark without ordered timestamps at {batch}: {label} {name}')
        host = int(host_ns)
        if found := re.search(r'-(\d+)(?:_|$)', name):
            layer = int(found[1])
        inside = 0
        kinds = ''
        while pending and pending[0][1] < t[1]:
            kind, start, stop = pending.pop(0)
            if start < last or stop > t[1]:
                raise ValueError(f'projection {kind} crosses a mark at {batch}: {label} {name}')
            inside += stop - start
            kinds += kind
        charges.append(dict(label=label, name=name, layer=layer, kinds=kinds, projection=inside,
                            other=t[1] - last - inside))
        last = t[1]
    if pending:
        raise ValueError(f'projection outside the marks at {batch}')
    if sum(c['label'] == 'fa-sdpa' for c in charges) != 52:
        raise ValueError(f'expected oneDNN attention on 52 layers at {batch}')
    span = last - base
    if sum(c['projection'] + c['other'] for c in charges) != span:
        raise ValueError(f'charges do not add up at {batch}')
    empty = [c['other'] for c in charges if c['label'] in ('RESHAPE', 'VIEW', 'PERMUTE')]
    if len(empty) < 52:
        raise ValueError(f'too few empty nodes to price a mark at {batch}')
    return dict(start=row['start'], wall=row['wall'], span=span, marker=int(median(empty)), before_nodes=first, dispatch=graph_end - first,
                after_nodes=row['wall'] - graph_end, charges=charges)


def steady_roles(trace: dict[str, Any]) -> Counter[str]:
    """Sum non-projection ns by role over layers 1..50, less one marker per mark.

    Layer 0 and layer 51 with the head keep their own rows. A projection's row is
    the time its interval spends outside the projection kernels: casts and gaps.
    """
    groups = {'QLFLFQ': 'Q group', 'QLFLF': 'Q group', 'O': 'O', 'JD': 'FFN'}
    roles: Counter[str] = Counter()
    for c in trace['charges']:
        name = re.sub(r'-?\d+', '', c['name'])
        if not 1 <= c['layer'] <= 50:
            key = 'layer 0 and input' if c['layer'] < 1 else 'layer 51 and head'
        elif c['label'] in ('RESHAPE', 'VIEW', 'PERMUTE'):
            key = 'views'
        elif c['kinds']:
            key = 'casts of ' + groups[c['kinds']]
        elif c['label'] == 'RMS_NORM' and name == 'node_':
            key = 'RMS_NORM post, residual'
        else:
            key = c['label'] if c['label'].startswith('fa-') else f'{c["label"]} {name}'
        roles[key] += c['other'] - trace['marker']
    return roles


def hook_lines(full: int, warm: int = 0, best: int = 1, tile: int = 128, mask_once: int = 1, norm: int = 1,
               qhint: int = 1, hints: int = 1, **counts: int) -> list[str]:
    """Synthetic exit report of a passing run, for the self-test; `counts` overrides a counter."""
    c = dict(norms=101 * full * norm, q=103 * full * qhint, ops=52 * (1 + warm) * (tile in (128, 256)),
             staged=2 * full * mask_once, reused=50 * full * mask_once)
    c.update(counts)
    return [f'GLIMMER switches best={best} fa_tile={tile} mask_once={mask_once} norm={norm} qhint={qhint} '
            f'hints_built={hints}', f'9IO2 norm={c["norms"]}', f'QHINT q={c["q"]}', f'FATILE ops={c["ops"]}',
            f'MASKONCE staged={c["staged"]} reused={c["reused"]}']


def self_test() -> None:
    """The hook check must pass a consistent report and refuse every hook that is on with a zero counter, every hook
    that is off with a nonzero one, a Q hint without a hinted library and a missing or doubled report line."""
    good = [
        dict(),
        dict(best=0, tile=0, mask_once=0, norm=0, qhint=0),
        dict(best=1, qhint=0),  # BEST without the Q hint
        dict(best=0, tile=256, mask_once=0, norm=0, qhint=0),
        dict(best=0, tile=64, mask_once=0, norm=0, qhint=0),  # unsupported tile: the hook is off
    ]
    for kw in good:
        check_hooks(hook_lines(3, **kw), 3)
    check_hooks(hook_lines(6, 3), 6, 3)
    cases = {
        'norm on, zero': hook_lines(3, norms=0),
        'norm off, ran': hook_lines(3, norm=0, norms=303),
        'norm short': hook_lines(3, norms=302),
        'qhint on, zero': hook_lines(3, q=0),
        'qhint off, ran': hook_lines(3, qhint=0, q=309),
        'qhint short': hook_lines(3, q=308),
        'qhint without hinted library': hook_lines(3, hints=0),
        'tile on, zero': hook_lines(3, ops=0),
        'tile on, one op declined': hook_lines(3, ops=51),
        'tile off, ran': hook_lines(3, tile=0, ops=52),
        'tile more than start-0 ops': hook_lines(3, ops=53),
        'mask on, never reused': hook_lines(3, reused=0),
        'mask on, never staged': hook_lines(3, staged=0),
        'mask on, one reuse short': hook_lines(3, reused=149),
        'mask on, fewer graphs than batches': hook_lines(3, staged=4, reused=100),
        'mask off, staged': hook_lines(3, mask_once=0, staged=2),
        'mask off, reused': hook_lines(3, mask_once=0, reused=1),
        'no switches line': hook_lines(3)[1:],
        'doubled counter': hook_lines(3) + ['QHINT q=309'],
        'malformed switches': ['GLIMMER switches best=1 fa_tile=128 mask_once=1 norm=1 qhint=1'] + hook_lines(3)[1:],
    }
    # Each refusal must name the broken rule, not fail for an unrelated reason.
    reasons = {'norm': 'fused norm', 'qhint': 'Q hint', 'qhint without': 'GLIMMER_HINTS', 'tile': 'attention tiles',
               'mask': 'mask once', 'no switches': 'GLIMMER switches', 'doubled': 'QHINT',
               'malformed': 'counter line'}
    for name, lines in cases.items():
        want = max((key for key in reasons if name.startswith(key)), key=len)
        try:
            check_hooks(lines, 3)
        except ValueError as exc:
            if reasons[want] not in str(exc):
                raise AssertionError(f'self-test: {name} refused for another reason: {exc}') from exc
            continue
        raise AssertionError(f'self-test: accepted {name}')
    print(f'self-test: {len(good) + 1} consistent reports pass, {len(cases)} refused')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, nargs='?')
    parser.add_argument('log', type=Path, nargs='?')
    parser.add_argument('--events', action='store_true', help='require the optional queue profiling records')
    parser.add_argument('--warm', action='store_true', help='require warm batches and node marks (trace.patch)')
    parser.add_argument('--legacy', action='store_true',
                        help='a capture from before ur0k: no switch report, hook counters not checked')
    parser.add_argument('--self-test', action='store_true', help='check the hook counter rules, no capture')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.capture or not args.log:
        parser.error('capture and log are required')
    try:
        log = args.log.read_text(errors='replace')
        warm = len(WARM) if args.warm else 0
        check(args.capture.read_bytes(), log, warm, args.legacy)
        if not args.legacy:
            hooks = check_hooks(log.splitlines(), 3 + warm, warm)
            print('hooks:', ' '.join(f'{key}={value}' for key, value in hooks.items()))
        batches = COLD + WARM if args.warm else COLD
        if args.events or args.warm:
            for row in projection_times(log, batches):
                print('ns:', ' '.join(f'{key}={value}' for key, value in row.items()))
        if args.warm:
            for row in projection_events(log, batches):
                trace = trace_charges(log, row)
                roles = steady_roles(trace)
                del trace['charges']
                print('trace:', ' '.join(f'{key}={value}' for key, value in trace.items()))
                for key, value in roles.most_common():
                    print(f'  {value / 1e6:8.3f} ms  {key}')
                print(f'  {sum(roles.values()) / 1e6:8.3f} ms  total outside projections, less markers')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print('40 exact rows; joint, K/V, graph replay, scratch, alias and hook counter checks passed')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Reduce Q4R transfers.json for the six C1 SET_ROWS sites and PP k-pool inputs.

Host intervals only. copy_src is inside host_wait, itself inside edge; neither
waits nor the remaining wall time measure DMA or achievable savings.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PRODUCERS = range(0, 60, 10)
VIEW = '_(reshaped)_(view)'


def require(ok, context):
    if not ok:
        raise ValueError(f'inconsistent Q4R trace: {context}')


def measure(split, index, producer, consumer, op, size):
    """Join one sync input, its physical leg and its five non-overlapping host waits."""
    key = (split['generation'], split['split'], index)
    thread = split['thread']
    edge = split['edges'][index]
    src, dst, direction, kind = (('SYCL0', 'CPU', 'D2H', 'd2h') if op == 'SET_ROWS' else
                                 ('CPU', 'SYCL0', 'H2D', 'h2d_final'))
    require((edge['generation'], edge['split'], edge['index']) == key and
            (edge['thread'], edge['owner'], split['backend'], edge['producer']) == (thread, src, dst, producer) and
            (edge['tensor'], edge['consumer'], edge['mode'], edge['view']) == (VIEW, consumer, 'sync', 1) and
            edge['physical'] == {direction: size} and edge['bytes'] == size > 0, key)
    start, end = edge['begin_ns'], edge['end_ns']
    leg = split['legs'][index]
    require((leg['input_index'], leg['thread'], leg['path'], leg['dir'], leg['bytes']) ==
            (index, thread, 'sycl.memcpy.mem_ops', direction, size), key)

    # Scheduler and backend waits are separate streams in the ledger. PP inputs
    # repeat tensor names, so partition by edge interval before checking identity.
    waits = sorted((w for w in split['waits'] if start <= w['begin_ns'] < end), key=lambda w: w['begin_ns'])
    require(len(waits) == 5 and type(leg['ns']) is int and waits[2]['end_ns'] <= leg['ns'] <= waits[3]['begin_ns'], key)
    for w, site, backend in zip(waits, ('slot_reuse', 'copy_src', 'copy_dst'), (dst, src, dst)):
        require((w['site'], w['backend'], w['split'], w['source_split']) == (site, backend, split['split'], str(producer))
                and (w['input'], w['consumer'], w['op'], w['alias'], w['view'], w['slot'], w['user']) ==
                (VIEW, consumer, op, 'distinct_buffers', 1, '0', '0'), key)
    for w, name in zip(waits[3:], (kind, 'sync')):
        require(w['site'] == leg['site'] and w['kind'] == name, key)
    stats = Counter(edges=1, physical_bytes=size, edge_ns=end-start)
    previous = start
    for w, label in zip(waits, ('slot_reuse', 'copy_src', 'copy_dst', 'transfer_wait', 'sync')):
        require(w['thread'] == thread and type(w['begin_ns']) is type(w['end_ns']) is int and
                previous <= w['begin_ns'] <= w['end_ns'] <= end, key)
        previous = w['end_ns']
        stats[label + '_ns'] = previous - w['begin_ns']
        stats['host_wait_ns'] += stats[label + '_ns']
    return direction, stats


def summarize(graphs):
    sites: defaultdict[tuple[str, str, int, int, int, str, str], Counter[str]] = defaultdict(Counter)
    totals: defaultdict[str, Counter[str]] = defaultdict(Counter)
    previous = 0
    require(graphs, 'empty archive')
    thread = graphs[0]['splits'][0]['thread']
    for n, graph in enumerate(graphs):
        phase, tokens, splits = graph['phase'], graph['tokens'], graph['splits']
        generation = graph['generation']
        require(generation == graphs[0]['generation'] + n and graph['ubatch'] == n and
                type(tokens) is int and ((phase == 'decode' and tokens == 1) or (phase == 'prompt' and tokens > 1)) and
                len(splits) == 101, generation)
        references: Counter[int] = Counter()
        for i, s in enumerate(splits):
            require((s['thread'], s['generation'], s['split'], s['total']) == (thread, generation, i, len(splits)) and
                    previous <= s['begin_ns'] <= s['compute_ns'] <= s['end_ns'] and s['inputs'] == len(s['edges']),
                    (generation, i))
            previous = s['end_ns']
            references.update(e['producer'] for e in s['edges'])
        for i in PRODUCERS:
            # Only one explicit input edge references each producer. This does
            # not enumerate readers of the copy, its views or the backing store.
            require(references[i] == 1, (generation, i))
        for i in range(1, 101):
            pool = phase == 'prompt' and i % 10 == 2
            if not pool and i-1 not in PRODUCERS:
                continue
            s = splits[i]
            count = 4 if pool else 1
            # The first PP group also carries a separate user ROPE input.
            extra = int(pool and i == 2 and s['inputs'] == 5 and s['edges'][-1]['mode'] == 'user')
            require(splits[i-1]['backend'] == ('CPU' if pool else 'SYCL0') and
                    s['inputs'] == len(s['legs']) == count + extra and len(s['waits']) == count*5 + extra*3,
                    (generation, i))
            previous_edge = s['begin_ns']
            for j, e in enumerate(s['edges']):
                require(type(e['begin_ns']) is type(e['end_ns']) is type(e['bytes']) is int and
                        previous_edge <= e['begin_ns'] < e['end_ns'] <= s['compute_ns'], (generation, i, j))
                previous_edge = e['end_ns']
            for j in range(count):
                producer = -1 if j else i-1
                if pool:
                    op = 'ADD' if j else 'CONT'
                    consumer = s['edges'][j]['consumer']
                    require(consumer.startswith('node_') if j else consumer == VIEW + '_(cont)', (generation, i, j))
                    size = s['edges'][0]['bytes']
                else:
                    op = 'SET_ROWS'
                    consumer = f'cache_idx_k_l{4*(i//10)+3}_(view)'
                    size = 1024*tokens
                direction, stats = measure(s, j, producer, consumer, op, size)
                sites[phase, direction, producer, i, j, op, consumer].update(stats)
                totals[phase + ('_kpool' if pool else '_SET_ROWS')].update(stats)
    return {
        'graphs': Counter(g['phase'] for g in graphs),
        'totals': totals,
        'input_tensor': VIEW, 'view': 1, 'alias': 'distinct_buffers', 'slot': 0,
        'routes': {'D2H': 'SYCL0 -> CPU', 'H2D': 'CPU -> SYCL0'},
        'sites': [dict(phase=p, direction=d, producer=None if src == -1 else src, split=i,
                       index=j, op=op, first_consumer=name, **values)
                  for (p, d, src, i, j, op, name), values in sites.items()],
        'producer_completion_ns': None, 'last_use_ns': None, 'device_ns': None,
        'limits': 'One explicit edge per C1 producer; only first computed reader traced. No backing lifetime, '
                  'event status, residency or device time. Host waits are included in edge wall. '
                  'PP views identified by split and op pattern, not traced strides. Null producer means unknown.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transfers', type=Path)
    args = parser.parse_args()
    try:
        data = args.transfers.read_bytes()
        report = summarize(json.loads(data)['graphs'])
    except (OSError, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        parser.error(f'invalid transfers: {exc}')
    print(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(), **report), indent=2))


if __name__ == '__main__':
    main()

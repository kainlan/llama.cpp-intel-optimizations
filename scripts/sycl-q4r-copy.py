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


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def integers(*values):
    # Python equality alone accepts false == 0 and 1.0 == 1, even inside dicts.
    return all(type(value) is int for value in values)


def measure(split, index, producer, consumer, op, size, waits):
    """Join one input, its physical leg and its non-overlapping host waits."""
    key = (split['generation'], split['split'], index)
    thread = split['thread']
    edge = split['edges'][index]
    src, dst, direction, kind = (('SYCL0', 'CPU', 'D2H', 'd2h') if op == 'SET_ROWS' else
                                 ('CPU', 'SYCL0', 'H2D', 'h2d_final'))
    user = op == 'ROPE'
    tensor = edge['tensor'] if user else VIEW
    view = int(not user)
    require(integers(edge['generation'], edge['split'], edge['index'], edge['thread'], edge['view'], edge['bytes']) and
            (edge['generation'], edge['split'], edge['index']) == key and
            (edge['thread'], edge['owner'], split['backend'], edge['producer']) == (thread, src, dst, producer) and
            (not user or tensor.startswith('leaf_')) and
            (edge['tensor'], edge['consumer'], edge['mode'], edge['view']) ==
            (tensor, consumer, 'user' if user else 'sync', view) and edge['bytes'] == size > 0 and
            edge['physical'] == {direction: size} and integers(edge['physical'][direction]), key)
    start, end = edge['begin_ns'], edge['end_ns']
    leg = split['legs'][index]
    require(integers(leg['input_index'], leg['thread'], leg['bytes'], leg['ns']) and
            (leg['input_index'], leg['thread'], leg['path'], leg['dir'], leg['bytes']) ==
            (index, thread, 'sycl.memcpy.mem_ops', direction, size) and
            isinstance(leg['site'], str) and leg['site'] and waits[-3]['end_ns'] <= leg['ns'] <= waits[-2]['begin_ns'], key)

    scheduler = ('user_input',) if user else ('slot_reuse', 'copy_src', 'copy_dst')
    for w, site, backend in zip(waits, scheduler, (dst, src, dst)):
        require(integers(w['split'], w['view']) and
                (w['site'], w['backend'], w['split'], w['source_split']) == (site, backend, split['split'], str(producer))
                and (w['input'], w['consumer'], w['op'], w['alias'], w['view'], w['slot'], w['user']) ==
                (tensor, consumer, op, 'distinct_buffers', view, '0', '1' if user else '0'), key)
    for w, name in zip(waits[-2:], (kind, 'sync')):
        require(w['site'] == leg['site'] and w['kind'] == name, key)
    stats = Counter(edges=1, physical_bytes=size, edge_ns=end-start)
    previous = start
    for w, label in zip(waits, scheduler + ('transfer_wait', 'sync')):
        require(integers(w['thread'], w['begin_ns'], w['end_ns']) and w['thread'] == thread and
                previous <= w['begin_ns'] <= w['end_ns'] <= end and w['begin_ns'] < end, key)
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
        require(integers(generation, graph['ubatch'], tokens) and
                generation == graphs[0]['generation'] + n and graph['ubatch'] == n and
                ((phase == 'decode' and tokens == 1) or (phase == 'prompt' and tokens > 1)) and
                len(splits) == 101, generation)
        references: Counter[int] = Counter()
        for i, s in enumerate(splits):
            require(integers(s['thread'], s['generation'], s['split'], s['total'], s['inputs'],
                             s['begin_ns'], s['compute_ns'], s['end_ns']) and
                    (s['thread'], s['generation'], s['split'], s['total']) == (thread, generation, i, len(splits)) and
                    previous <= s['begin_ns'] <= s['compute_ns'] <= s['end_ns'] and s['inputs'] == len(s['edges']),
                    (generation, i))
            previous = s['end_ns']
            for e in s['edges']:
                require(integers(e['producer']), (generation, i))
                references[e['producer']] += 1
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
            extra = int(pool and i == 2)
            require(splits[i-1]['backend'] == ('CPU' if pool else 'SYCL0') and
                    s['inputs'] == len(s['legs']) == count + extra and len(s['waits']) == count*5 + extra*3,
                    (generation, i))
            # Merge both wait streams. Fixed slices exhaust the split; measure
            # checks each whole slice lies in its disjoint edge interval.
            waits = sorted(s['waits'], key=lambda w: w['begin_ns'])
            previous_edge = s['begin_ns']
            for j, e in enumerate(s['edges']):
                require(integers(e['begin_ns'], e['end_ns']) and
                        previous_edge <= e['begin_ns'] < e['end_ns'] <= s['compute_ns'], (generation, i, j))
                previous_edge = e['end_ns']
                producer = -1 if j else i-1
                if pool:
                    consumer = e['consumer']
                    require(consumer.startswith('node_') if j else consumer == VIEW + '_(cont)', (generation, i, j))
                    if j == count:
                        # Validate ROPE without charging it to the k-pool views.
                        measure(s, j, producer, consumer, 'ROPE', e['bytes'], waits[j*5:])
                        continue
                    op = 'ADD' if j else 'CONT'
                    size = s['edges'][0]['bytes']
                else:
                    op = 'SET_ROWS'
                    consumer = f'cache_idx_k_l{4*(i//10)+3}_(view)'
                    size = 1024*tokens
                direction, stats = measure(s, j, producer, consumer, op, size, waits[j*5:j*5+5])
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
        report = summarize(json.loads(data, object_pairs_hook=unique_object)['graphs'])
    except (OSError, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        parser.error(f'invalid transfers: {exc}')
    print(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(), **report), indent=2))


if __name__ == '__main__':
    main()

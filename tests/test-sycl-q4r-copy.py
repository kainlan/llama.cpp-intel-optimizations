#!/usr/bin/env python3
"""Host-only Q4R transfer joins; no archive needed."""
import runpy
import unittest
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/sycl-q4r-copy.py'


def graph(prompt=False):
    splits = []
    for i in range(101):
        t = 1000 * (i + 1)
        dst = 'CPU' if i % 10 == 1 else 'SYCL0'
        s: dict[str, Any] = {
            'thread': 7, 'generation': 2, 'split': i, 'total': 101, 'backend': dst, 'inputs': 0,
            'begin_ns': t, 'compute_ns': t+800, 'end_ns': t+900, 'edges': [], 'waits': [], 'legs': []}
        splits.append(s)
        pool = prompt and i % 10 == 2
        if not pool and not (i % 10 == 1 and i <= 51):
            continue
        src, direction, kind = ('CPU', 'H2D', 'h2d_final') if pool else ('SYCL0', 'D2H', 'd2h')
        s['inputs'] = 4 if pool else 1
        for j in range(s['inputs']):
            t += 100
            producer = -1 if j else i-1
            consumer = f'cache_idx_k_l{4*(i//10)+3}_(view)'
            op = 'SET_ROWS'
            if pool:
                consumer = f'node_{i}_{j}' if j else '_(reshaped)_(view)_(cont)'
                op = 'ADD' if j else 'CONT'
            size = 262656 if pool else 1024 * (512 if prompt else 1)
            tensor = '_(reshaped)_(view)'
            s['edges'].append({'thread': 7, 'generation': 2, 'split': i, 'index': j, 'owner': src,
                               'producer': producer, 'tensor': tensor, 'consumer': consumer, 'mode': 'sync',
                               'view': 1, 'bytes': size, 'physical': {direction: size}, 'begin_ns': t, 'end_ns': t+90})
            s['legs'].append({'thread': 7, 'ns': t+45, 'dir': direction, 'bytes': size, 'site': 'copy:42',
                              'path': 'sycl.memcpy.mem_ops', 'input_index': j})
            for backend, site, a, b in [(dst, 'slot_reuse', 1, 4), (src, 'copy_src', 5, 35), (dst, 'copy_dst', 36, 40)]:
                s['waits'].append({'thread': 7, 'backend': backend, 'split': i, 'site': site, 'slot': '0', 'user': '0',
                                   'source_split': str(producer), 'input': tensor, 'consumer': consumer, 'op': op,
                                   'alias': 'distinct_buffers', 'view': 1, 'begin_ns': t+a, 'end_ns': t+b})
            for name, a, b in [(kind, 50, 60), ('sync', 70, 71)]:
                s['waits'].append({'thread': 7, 'site': 'copy:42', 'kind': name, 'begin_ns': t+a, 'end_ns': t+b})
    return {'generation': 2, 'ubatch': 0, 'tokens': 512 if prompt else 1,
            'phase': 'prompt' if prompt else 'decode', 'splits': splits}


class TestCopies(unittest.TestCase):
    def setUp(self):
        self.reduce = runpy.run_path(str(SCRIPT))['summarize']

    def test_breakdown(self):
        result = self.reduce([graph()])
        self.assertEqual([s['producer'] for s in result['sites']], list(range(0, 60, 10)))
        self.assertIsNone(result['last_use_ns'])
        self.assertIsNone(result['device_ns'])
        self.assertIsNone(result['producer_completion_ns'])
        self.assertEqual(result['totals']['decode_SET_ROWS'], {
            'edges': 6, 'physical_bytes': 6144, 'edge_ns': 540, 'slot_reuse_ns': 18, 'copy_src_ns': 180,
            'copy_dst_ns': 24, 'transfer_wait_ns': 60, 'sync_ns': 6, 'host_wait_ns': 288})

    def test_prompt_views_do_not_inherit_the_previous_producer(self):
        result = self.reduce([graph(True)])
        views = [s for s in result['sites'] if s['direction'] == 'H2D']
        self.assertEqual(len(views), 40)
        self.assertEqual(sum(s['producer'] is None for s in views), 30)
        self.assertEqual(result['totals']['prompt_kpool']['physical_bytes'], 40 * 262656)

    def test_reject_inconsistent_evidence(self):
        for change in [lambda s: s['edges'][0].update(generation=3), lambda s: s.update(backend='SYCL1'),
                       lambda s: s['edges'][0].update(physical={}), lambda s: s['legs'][0].update(bytes=1),
                       lambda s: s['legs'].append(s['legs'][0]), lambda s: s['legs'][0].update(input_index=1),
                       lambda s: s['waits'][0].update(op='ADD'), lambda s: s['waits'][1].update(source_split='10'),
                       lambda s: s['waits'][2].update(alias='same_addr'), lambda s: s['waits'][1].update(thread=8),
                       lambda s: s['waits'][1].update(end_ns=s['waits'][2]['end_ns']), lambda s: s['waits'].pop(),
                       lambda s: s['waits'][2].update(consumer='other'), lambda s: s['waits'][3].update(site='wrong')]:
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                g = graph()
                change(g['splits'][1])
                self.reduce([g])

    def test_reject_ambiguous_prompt_inputs(self):
        for change in [lambda s: s['legs'][0].update(ns=s['legs'][1]['ns']),
                       lambda s: s['edges'][1].update(producer=1),
                       lambda s: s['waits'][1].update(begin_ns=3105.5),
                       lambda s: s['waits'][3].update(kind='d2h'),
                       lambda s: s['waits'][6].update(consumer='node_2_2')]:
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                g = graph(True)
                change(g['splits'][2])
                self.reduce([g])
        g = graph(True)
        g['splits'][61]['backend'] = 'SYCL0'
        with self.assertRaises(ValueError):
            self.reduce([g])

    def test_reject_duplicate_producer_reference_or_wrong_phase(self):
        g = graph()
        g['splits'][52].update(inputs=1, edges=[{'producer': 50}])
        with self.assertRaises(ValueError):
            self.reduce([g])
        g = graph(True)
        g['phase'] = 'decode'
        with self.assertRaises(ValueError):
            self.reduce([g])

    def test_reject_duplicate_generation_or_missing_site(self):
        g = graph()
        with self.assertRaises(ValueError):
            self.reduce([g, g])
        g['splits'][51]['edges'].clear()
        with self.assertRaises(ValueError):
            self.reduce([g])


if __name__ == '__main__':
    unittest.main()

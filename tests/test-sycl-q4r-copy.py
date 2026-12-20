#!/usr/bin/env python3
"""Host-only Q4R transfer joins; no archive needed."""
import json
import runpy
import subprocess
import sys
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
        s['inputs'] = (5 if i == 2 else 4) if pool else 1
        for j in range(s['inputs']):
            t += 100
            user = j == 4
            producer = -1 if j else i-1
            consumer = f'cache_idx_k_l{4*(i//10)+3}_(view)'
            op = 'SET_ROWS'
            if pool:
                consumer = f'node_{i}_{j}' if j else '_(reshaped)_(view)_(cont)'
                op = 'ADD' if j else 'CONT'
            size = 262656 if pool else 1024 * (512 if prompt else 1)
            tensor = '_(reshaped)_(view)'
            scheduler = [(dst, 'slot_reuse', 1, 4), (src, 'copy_src', 5, 35), (dst, 'copy_dst', 36, 40)]
            if user:
                op, tensor, size = 'ROPE', 'leaf_98', 2064
                scheduler = [(dst, 'user_input', 1, 4)]
            s['edges'].append({'thread': 7, 'generation': 2, 'split': i, 'index': j, 'owner': src,
                               'producer': producer, 'tensor': tensor, 'consumer': consumer,
                               'mode': 'user' if user else 'sync', 'view': int(not user), 'bytes': size,
                               'physical': {direction: size}, 'begin_ns': t, 'end_ns': t+90})
            s['legs'].append({'thread': 7, 'ns': t+45, 'dir': direction, 'bytes': size, 'site': 'copy:42',
                              'path': 'sycl.memcpy.mem_ops', 'input_index': j})
            for backend, site, a, b in scheduler:
                s['waits'].append({'thread': 7, 'backend': backend, 'split': i, 'site': site, 'slot': '0',
                                   'user': str(int(user)),
                                   'source_split': str(producer), 'input': tensor, 'consumer': consumer, 'op': op,
                                   'alias': 'distinct_buffers', 'view': int(not user), 'begin_ns': t+a, 'end_ns': t+b})
            for name, a, b in [(kind, 50, 60), ('sync', 70, 71)]:
                s['waits'].append({'thread': 7, 'site': 'copy:42', 'kind': name, 'begin_ns': t+a, 'end_ns': t+b})
        # The archive records scheduler waits before backend waits.
        s['waits'].sort(key=lambda w: 'kind' in w)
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
                       lambda s: s['waits'][13].update(kind='d2h'),
                       lambda s: s['waits'][4].update(consumer='node_2_2')]:
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                g = graph(True)
                change(g['splits'][2])
                self.reduce([g])
        g = graph(True)
        g['splits'][61]['backend'] = 'SYCL0'
        with self.assertRaises(ValueError):
            self.reduce([g])

    def test_reject_unaccounted_prompt_input(self):
        for change in [lambda s: s['legs'][4].update(s['legs'][1]),
                       lambda s: s['edges'][4].update(index=1),
                       lambda s: s['edges'][4].update(generation=6),
                       lambda s: s['edges'][4].update(physical={'H2D': 2064.0}),
                       lambda s: s['legs'][4].update(ns=s['legs'][1]['ns']),
                       lambda s: s['waits'][12].update(op='ADD'),
                       lambda s: s['waits'][12].update(user='0'),
                       lambda s: s['waits'][12].update(alias='same_addr'),
                       lambda s: s['waits'][12].update(begin_ns=s['edges'][3]['end_ns']),
                       lambda s: s['waits'][-1].update(kind='h2d_final'),
                       lambda s: s['waits'][-1].update(begin_ns=s['waits'][-2]['begin_ns'])]:
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                g = graph(True)
                change(g['splits'][2])
                self.reduce([g])
        g = graph(True)
        s = g['splits'][2]
        s['waits'][12] = dict(s['waits'][4], begin_ns=s['edges'][1]['begin_ns'] - 1,
                              end_ns=s['edges'][1]['end_ns'], alias='same_addr')
        with self.assertRaises(ValueError):
            self.reduce([g])

    def test_reject_missing_rope_or_malformed_site(self):
        g = graph(True)
        s = g['splits'][2]
        s['inputs'] -= 1
        s['edges'].pop()
        s['legs'].pop()
        s['waits'].pop(12)
        del s['waits'][-2:]
        with self.assertRaises(ValueError):
            self.reduce([g])

        g = graph()
        s = g['splits'][1]
        s['legs'][0]['site'] = s['waits'][3]['site'] = s['waits'][4]['site'] = False
        with self.assertRaises(ValueError):
            self.reduce([g])

    def test_reject_non_integer_joins(self):
        g = graph()
        s = g['splits'][1]
        edge = s['edges'][0]
        for name, record in [('graph', g), ('split', s), ('edge', edge), ('physical', edge['physical']),
                             ('leg', s['legs'][0]), ('scheduler', s['waits'][1]), ('backend', s['waits'][3])]:
            for field, value in record.items():
                if type(value) is not int:
                    continue
                for invalid in [float(value), bool(value)] if value in (0, 1) else [float(value)]:
                    with self.subTest(name=name, field=field, invalid=invalid), self.assertRaises(ValueError):
                        record[field] = invalid
                        self.reduce([g])
                    record[field] = value

    def test_reject_duplicate_json_key(self):
        data = json.dumps({'graphs': [graph()]}).replace('"D2H": 1024', '"D2H": 1, "D2H": 1024', 1)
        result = subprocess.run([sys.executable, '-B', SCRIPT, '/dev/stdin'], input=data,
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, '')
        self.assertIn('duplicate', result.stderr)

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

#!/usr/bin/env python3
"""Offline test-fixed-prefix fixtures for the swap replay; no model or device."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name('replay-sycl-moe-swap.py')


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def capture(self, prompt, decode, used=1, replay=False):
        # Each row flattens [layer, top-k]. Only rows.bin contains logits and residuals.
        layers = len(prompt[0]) // used
        n = len(decode) + 1
        settings = {
            'model': 'fixture', 'vocab': 2, 'prompt': [0] * len(prompt), 'cap': n, 'eog_ids': [],
            'ctx': len(prompt) + n, 'batch': 4, 'ubatch': 2, 'threads': 1, 'threads_batch': 1,
            'warmup': False, 'layers': layers, 'width': 1, 'experts': 4, 'used': used,
        }
        doc = {'version': 1, 'settings': settings, 'replay': replay, 'targets': [0] * n,
               'greedy': [0] * n, 'eog': False}
        (self.path / 'manifest.json').write_text(json.dumps(doc), encoding='utf-8')
        with (self.path / 'prompt-routes.bin').open('wb') as f:
            for ids in prompt:
                f.write(struct.pack(f'<{len(ids)}i', *ids))
        with (self.path / 'rows.bin').open('wb') as f:
            for ids in [prompt[-1], *decode]:
                f.write(struct.pack('<ff', 1, 0))
                for i in range(0, len(ids), used):
                    f.write(struct.pack(f'<f{used}i', 0, *ids[i:i + used]))
        return doc

    def run_cli(self, *extra, slots=2, error=None):
        result = subprocess.run([sys.executable, '-B', SCRIPT, self.path, '--spread-slots', str(slots),
                                 '--prompt-gate', '1.69', '--triplet-bytes', '20', *extra],
                                text=True, capture_output=True, check=False)
        if error:
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(error, result.stderr)
            self.assertEqual(result.stdout, '')
            return {}
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_startup_hole_and_movement_are_charged_once(self):
        self.capture([[1, -1], [1, 0]], [[1, 0]] * 3, replay=True)
        report = self.run_cli('--horizons', '1', '2', '3', '32')
        self.assertEqual(report['prompt_missing_last_layer'], 1)
        self.assertEqual(report['missing_horizons'], [32])
        self.assertEqual(report['decode_steps'], 3)
        self.assertIsNone(report['measured_wall_ms'])
        self.assertIsNone(report['measured_migration_ms'])
        rows = report['horizons']
        first = rows['1']['freeze']
        self.assertEqual(first['hits'], 1)
        self.assertEqual(first['movement']['d2h_bytes'], 20)
        self.assertEqual(first['movement']['h2d_bytes'], 0)
        self.assertEqual(first['movement']['pending'], 1)
        self.assertEqual(rows['2']['freeze']['hits'], 2)  # still no admission during second graph
        last = rows['3']['freeze']
        self.assertEqual(last['movement'], last['startup'])
        self.assertEqual(last['movement']['transactions'], 2)
        self.assertEqual(last['movement']['h2d_bytes'], 20)
        self.assertEqual(last['movement']['peak_transient_host_bytes'], 20)
        self.assertEqual(last['movement']['pending'], 0)
        self.assertEqual((last['hits'], last['pairs'], last['host_jobs']), (4, 6, 2))
        self.assertEqual(last['jobs_eliminated'], 1)
        self.assertEqual(rows['3']['no_swap']['host_jobs'], 3)
        self.assertEqual(rows['3']['no_swap']['movement']['transactions'], 0)

    def test_price_includes_startup_pending_and_host_room(self):
        self.capture([[1, 1], [1, 1]], [[1, 1]] * 3)
        rows = self.run_cli('--horizons', '1', '3', '--pinned-triplet-bytes', '24', '--host-room-bytes', '47',
                            '--cost-us', '2', '3', '7', '11')['horizons']
        first = rows['1']['freeze']['scenario']
        self.assertEqual(first['movement_us'], 4)
        self.assertEqual(first['remap_us'], 7)
        self.assertEqual(first['peak_pinned_bytes'], 48)
        self.assertFalse(first['fits_host_room'])
        final = rows['3']['freeze']['scenario']
        self.assertEqual(final['movement_us'], 10)
        self.assertEqual(final['remap_us'], 14)
        self.assertEqual(final['net_us'], -2)
        self.assertEqual(final['break_even_us_per_job'], 12)
        self.assertIsNone(rows['3']['no_swap']['scenario']['break_even_us_per_job'])
        self.assertTrue(rows['3']['no_swap']['scenario']['fits_host_room'])
        self.run_cli('--cost-us', '2', 'nan', '0', '0', error='finite')
        self.run_cli('--pinned-triplet-bytes', '19', error='payload')
        self.run_cli('--host-room-bytes', '100', error='pinned')

    def test_prefix_invariance_and_periodic_budget(self):
        prefix = [[1, 1]] * 4
        self.capture([[0, 0]], prefix + [[1, 1]] * 3)
        args = ('--period', '4', '--cap', '1', '--horizons', '4', '5', '6')
        a = self.run_cli(*args)['horizons']
        self.capture([[0, 0]], prefix + [[0, 0]] * 3)
        b = self.run_cli(*args)['horizons']
        self.assertEqual(a['4'], b['4'])
        self.assertEqual(a['4']['capped']['hits'], 0)
        self.assertEqual(a['4']['capped']['movement']['pending'], 1)  # global, not per layer
        self.assertEqual(a['5']['capped']['hits'], 0)
        self.assertEqual(a['6']['capped']['hits'], 1)
        self.assertEqual(a['6']['current']['hits'], 2)
        self.assertEqual(a['6']['freeze']['hits'], 0)
        self.assertEqual(b['6']['capped']['jobs_created'], 2)  # eviction hole, then shifted task
        self.assertEqual(b['6']['capped']['jobs_eliminated'], 0)

    def test_prompt_only_vs_current_and_global_startup_cap(self):
        self.capture([[2, 1]], [[2, 1], [2, 1], [0, 1]])
        rows = self.run_cli('--startup-cap', '1')['horizons']['3']
        self.assertEqual(rows['current']['startup']['admitted'], 2)  # first decode also counted
        self.assertEqual(rows['freeze']['startup']['admitted'], 2)
        self.assertEqual(rows['capped']['startup']['admitted'], 1)
        self.assertEqual(rows['capped']['hits'], 2)  # tied gain: lower incoming ID first, layer 1
        self.capture([[2, 1]], [[0, 0], [2, 1], [2, 1]])
        rows = self.run_cli()['horizons']['3']
        self.assertEqual(rows['current']['startup']['admitted'], 0)
        self.assertEqual(rows['freeze']['startup']['admitted'], 2)  # never uses first decode

    def test_step_zero_is_not_a_second_prompt_observation(self):
        # PP ties. Even with decode 1 the gain is only 1, below the current gate.
        self.capture([[0], [2]], [[2]] * 3)
        rows = self.run_cli(slots=1)['horizons']['3']
        for policy in ('freeze', 'capped', 'current'):
            self.assertEqual(rows[policy]['movement']['evicted'], 0, policy)
            self.assertEqual(rows[policy]['hits'], 0, policy)

    def test_current_gate_disabled_and_default_96_pair_cap(self):
        # No PP boundary at K=0. Only 96 of the 97 layers can move after step 4.
        row = [1] * 97
        self.capture([row], [row] * 6)
        policies = self.run_cli('--prompt-gate', '0', '--horizons', '4', '6', slots=97)['horizons']
        current = policies['4']['current']
        self.assertEqual(current['startup']['evicted'], 0)
        self.assertEqual(current['movement']['pending'], 96)
        self.assertEqual(policies['6']['current']['hits'], 96)
        self.assertEqual(policies['6']['current']['host_jobs'], 6 * 97 - 96)

    def test_no_slots_or_no_candidates(self):
        self.capture([[3, 3]], [[3, 3]] * 5)
        for slots, hits in [(0, 0), (8, 10)]:
            for row in self.run_cli(slots=slots)['horizons']['5'].values():
                self.assertEqual(row['hits'], hits)
                self.assertEqual(row['movement']['transactions'], 0)
                self.assertEqual(row['net_jobs_saved'], 0)

    def test_hit_is_not_an_eliminated_host_job(self):
        self.capture([[1, 2]], [[1, 2]] * 512, used=2)
        report = self.run_cli(slots=1)
        self.assertEqual(set(report['horizons']), {'32', '128', '512'})
        for step, policies in report['horizons'].items():
            freeze = policies['freeze']
            self.assertEqual(freeze['hits'], int(step) - 2)
            self.assertEqual(freeze['host_jobs'], int(step))
            self.assertEqual(freeze['jobs_eliminated'], 0)

    def test_missing_requested_intermediate_row(self):
        self.capture([[1, -1]] * 4 + [[1, 2]], [[1, 0]])
        self.run_cli(error='invalid or duplicate expert IDs')

    def test_uneven_slots_and_short_trace(self):
        self.capture([[0, 0]], [[1, 1]])
        report = self.run_cli(slots=3)
        self.assertEqual(report['slots_per_layer'], [2, 1])
        self.assertEqual(report['missing_horizons'], [32, 128, 512])
        self.assertEqual(report['horizons']['1']['no_swap']['hits'], 1)

    def test_reject_missing_partial_duplicate_and_cross_capture_routes(self):
        for prompt, decode in [([[-1, 0, 2, 3], [1, 0, 2, 3]], [[1, 2, 3, 0]]),
                               ([[1, 2, -1, 0], [1, 0, 2, 3]], [[1, 2, 3, 0]]),
                               ([[1, 0, -1, -1]], [[1, 2, 3, 0]]),
                               ([[1, 0, 2, 3]], [[1, 2, 3, 3]]),
                               ([[1, 0, 2, 3]], [[1, 2, 3, 4]])]:
            self.capture(prompt, decode, used=2)
            self.run_cli(error='expert')
        self.capture([[1, 0]], [[1, 1]])
        routes = self.path / 'prompt-routes.bin'
        routes.write_bytes(struct.pack('<ii', 1, 2))
        self.run_cli(error='final prompt')
        routes.write_bytes(b'')
        self.run_cli(error='prompt-routes.bin')
        routes.unlink()
        self.run_cli(error='prompt-routes.bin')

    def test_reject_divergence_and_incomplete_decode(self):
        doc = self.capture([[0, 1]], [[2, 3]], replay=True)
        manifest = self.path / 'manifest.json'
        doc['targets'][1] = 1
        manifest.write_text(json.dumps(doc), encoding='utf-8')
        self.run_cli(error='divergent')
        self.capture([[0, 1]], [[2, 3]])
        rows = self.path / 'rows.bin'
        rows.write_bytes(rows.read_bytes()[:-4])
        self.run_cli(error='truncated')

    def test_invalid_config_and_no_decode(self):
        self.capture([[0, 0]], [[1, 0]])
        for key, value in [('--spread-slots', '9'), ('--triplet-bytes', '-1'), ('--prompt-gate', 'nan'),
                           ('--horizons', '0'), ('--period', '0'), ('--cap', '-1'), ('--startup-cap', '-1')]:
            self.run_cli(key, value, error=key)
        self.capture([[0, 0]], [])
        self.run_cli(error='decode')


if __name__ == '__main__':
    unittest.main()

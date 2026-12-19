#!/usr/bin/env python3
"""Host-only fixtures for scripts/sycl-decode-edges.py; no SYCL runtime required."""
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def job(i, layer, kind, submit, ready, end, signal):
    return (f"0.05 W [CPU-EXPERT-POOL-JOB] token=4 job={i} layer={layer} kind={kind} "
            f"submit={submit}us inputs_ready={ready}us compute_start={ready}us "
            f"compute_end={end}us signal={signal}us")


JOBS = [job(0, 0, 'down', 0, 5, 10, 10), job(1, 1, 'gate', 15, 110, 130, 130),
        job(2, 1, 'down', 25, 140, 150, 150), job(3, 2, 'gate_up', 30, 190, 200, 200)]
CENSUS = ['[MOE-HOSTPATH-WAITS] token=4 B8=1/51us driver_us=40 reaper=8/999us',
          '[CPU-EXPERT-POOL-TRACE] token=4 jobs=4 stamped=4']
TRACE = ['[MOE-SPLIT] thread=8 backend=SYCL0 split=2 tail=mul-1 submit_end_ns=1130000',
         '[MOE-B8] token=4 thread=8 backend=SYCL0 fence=event begin_ns=1140000 driver_ns=1150000 end_ns=1190000',
         '[MOE-SYNC] thread=9 backend=SYCL0 site=wrong split=3 begin_ns=1135000 end_ns=1195000',
         '[MOE-SYNC] thread=8 backend=SYCL0 site=copy_src split=3 begin_ns=1135000 end_ns=1195000 '
         'input=mul-1 consumer=conv-1 alias=unknown slot=0', *CENSUS,
         '[MOE-JOB-CLOCK] token=4 thread=8 t0_ns=1000000', *JOBS]


class DecodeEdges(unittest.TestCase):
    def analyze(self, lines):
        return runpy.run_path(str(ROOT / 'scripts/sycl-decode-edges.py'))['analyze'](lines, skip=0)

    def test_gate_bounds_join_by_exact_submit_across_wrap(self):
        # Device epoch deliberately unrelated to steady_clock. Marker serial zero is valid at wrap.
        mark = ('[MOE-GATE-PROBE] device=0 layer=1 host_submit_ns=1015001 serial=0 act=reuse runs=1 '
                'ready=1 submit_ns=51 producer_ns=91 act_ns=94 ids_ns=102 inputs_ns=111 marker_ns=125')
        lines = [line + (' host_submit_ns=1015001' if 'job=1 ' in line else '') for line in TRACE]
        # The next token's mark may precede the census, and its jobs may never print.
        next_mark = mark.replace('1015001', '2115001')
        row, = self.analyze([next_mark, *lines, mark])
        gate = row['jobs_detail'][1]['gate_probe']
        self.assertEqual((gate['serial'], gate['act'], gate['ready']), (0, 'reuse', 1))
        self.assertEqual(gate['bounds_ns'], dict(producer=40, act=3, ids=8, inputs=9, marker=14))
        self.assertNotIn('gate_probe', row['jobs_detail'][3])  # fused gate_up is not a gate
        for bad in ([], [mark, mark], [next_mark], [mark, '[MOE-GATE-DROP] observer backlog'],
                    [mark.replace('layer=1', 'layer=2')],
                    [mark.replace('ids_ns=102', 'ids_ns=92')], [mark.replace('submit_ns=51', 'submit_ns=0')],
                    [mark.replace('serial=0', 'serial=4294967296')], [mark.replace('ready=1', 'ready=0')]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.analyze([*lines, *bad])
        with self.assertRaises(ValueError):
            self.analyze([mark, *[s.replace('1015001', '1016001') for s in lines]])

    def test_required_gate_probes_cannot_silently_downgrade_to_level_three(self):
        analyze = runpy.run_path(str(ROOT / 'scripts/sycl-decode-edges.py'))['analyze']
        with self.assertRaisesRegex(ValueError, 'missing gate probe'):
            analyze(TRACE, skip=0, require_gate_probes=True)
        with self.assertRaisesRegex(ValueError, 'no scored gate'):
            analyze([s.replace('kind=gate ', 'kind=up ') for s in TRACE], skip=0, require_gate_probes=True)

    def test_edge_totals_use_source_not_last_submission(self):
        script = runpy.run_path(str(ROOT / 'scripts/sycl-decode-edges.py'))
        lines = [line.replace('consumer=conv-1', 'consumer=conv-1 source_split=0 op=SET_ROWS') for line in TRACE]
        row, = self.analyze(lines)
        # A second census has no waits; it must still count towards the denominator.
        group, = script['edge_totals']([row, {'edges': []}])
        self.assertEqual(group['source_split'], '0')
        self.assertEqual(group['consumer'], 'conv-1')
        self.assertEqual((group['op'], group['calls'], group['driver_us']), ('SET_ROWS', .5, 20))
        self.assertEqual(group['gate_us'], 5)
        self.assertEqual(script['edge_totals']([{'edges': []}]), [])

    def test_b8_join_and_residual(self):
        row, = self.analyze(TRACE)
        edge, = row['edges']
        self.assertEqual((edge['site'], edge['producer_split'], edge['consumer']), ('copy_src', 2, 'conv-1'))
        self.assertEqual((edge['gate_us'], edge['driver_us']), (10, 40))
        self.assertEqual((row['chain_us'], row['first_gate_us'], row['residual_us']), (150, 100, 50))
        self.assertEqual((row['residual_gate_us'], row['residual_before_submit_us']), (40, 0))
        self.assertEqual((row['compute_us'], row['residual_b8_us'], row['compute_b8_us']), (45, 40, 10))
        self.assertEqual(row['gaps'][-1]['submit_lag_us'], -120)

    def test_no_inferred_edge_or_cross_thread_pairing(self):
        edge, = self.analyze(TRACE[:3] + TRACE[4:])[0]['edges']
        self.assertEqual(edge['site'], 'unattributed')

    def test_old_level_two_and_missing_layer_zero(self):
        row, = self.analyze(CENSUS + [x.replace('layer=0', 'layer=7') for x in JOBS])
        self.assertIsNone(row['residual_b8_us'])
        self.assertEqual((row['first_gate_us'], row['residual_us']), (0, 150))

    def test_overlap_union_not_sum(self):
        # Concurrent workers can have out-of-order signal and ready stamps.
        jobs = [job(0, 0, 'down', 0, 0, 10, 10), job(1, 1, 'gate', 1, 100, 120, 120),
                job(2, 1, 'down', 2, 10, 20, 20), job(3, 2, 'gate', 30, 130, 140, 140)]
        row, = self.analyze(CENSUS + jobs)
        self.assertEqual((row['chain_us'], row['first_gate_us'], row['residual_us']), (120, 90, 30))
        self.assertEqual(row['residual_before_submit_us'], 0)

    def test_batched_reads_and_distinct_source(self):
        read = '[MOE-SYNC] thread=8 backend=SYCL0 site=host_input split=3 input=a source_split=1 consumer=x'
        edge, = self.analyze([read, read.replace('input=a', 'input=b')] +
                             [s.replace('site=copy_src', 'site=host_read') for s in TRACE])[0]['edges']
        self.assertEqual([r['input'] for r in edge['host_inputs']], ['a', 'b'])
        self.assertEqual((edge['producer_split'], edge['host_inputs'][0]['source_split']), (2, '1'))

    def test_submit_and_compute_phases_in_residual(self):
        row, = self.analyze(TRACE[:-1] + [job(3, 2, 'gate_up', 170, 190, 200, 200)])
        self.assertEqual(row['residual_before_submit_us'], 20)
        self.assertEqual(row['residual_after_submit_us'], 30)
        self.assertEqual(row['gaps'][-1]['b8_us'], 40)
        self.assertEqual(row['gaps'][-1]['compute_us'], 0)

    def test_ready_to_compute_is_not_input_wait(self):
        lines = [s.replace('compute_start=110us', 'compute_start=119us')
                 .replace('compute_start=190us', 'compute_start=194us')
                 .replace('signal=150us', 'signal=154us') for s in TRACE]
        row, = self.analyze(lines)
        self.assertEqual(row['pool_start_us'], 13)
        self.assertEqual(row['gate_start_us'], 13)
        self.assertEqual(row['publish_us'], 4)
        self.assertEqual(row['residual_gate_us'], 36)
        self.assertEqual(row['incomplete_jobs'], 0)

    def test_pickup_splits_the_exposed_post_submit_gap(self):
        lines = TRACE[:-4] + [f'{j} pickup={t}us' for j, t in zip(JOBS, [3, 50, 120, 180], strict=True)]
        row, = self.analyze(lines)
        # Gap 130..140 was picked up before the previous signal. The gate 150..190
        # spent 30 us queued, then 10 us waiting on inputs. Exclude the PLE gap.
        self.assertEqual(row['residual_queue_us'], 30)
        self.assertEqual(row['residual_input_us'], 20)
        self.assertEqual(row['residual_gate_input_us'], 10)
        self.assertEqual(row['gaps'][-1]['pickup_us'], 180)
        legacy, = self.analyze(TRACE)
        self.assertIsNone(legacy['residual_input_us'])
        for bad in ('pickup=191us', 'pickup=29us', 'pickup=-', ''):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.analyze(lines[:-1] + [lines[-1].replace('pickup=180us', bad)])

    def test_zero_row_control_requires_complete_triplets_and_adjacent_layers(self):
        script = runpy.run_path(str(ROOT / 'scripts/sycl-decode-edges.py'))
        lines = [CENSUS[0], CENSUS[1].replace('4 stamped=4', '9 stamped=9')]
        for i in range(9):
            t = 10 * i
            rows = 0 if 3 <= i < 6 else 100
            lines.append(job(i, 2 + i // 3, ('gate', 'up', 'down')[i % 3], t, t + 2, t + 4, t + 5)
                         + f' rows={rows}')
        row, = self.analyze(lines)
        self.assertEqual(script['gate_controls']([row]), [(3, False, True, 7), (4, True, False, 7)])
        for old, new in [('rows=0', 'rows=1'), ('kind=up', 'kind=other'), (' rows=0', '')]:
            altered = lines.copy()
            altered[6] = altered[6].replace(old, new)
            self.assertEqual(script['gate_controls'](self.analyze(altered)), [])
        altered = [s.replace('layer=3', 'layer=9') for s in lines]
        self.assertEqual(script['gate_controls'](self.analyze(altered)), [])
        self.assertEqual(script['gate_controls'](self.analyze(TRACE)), [])

    def test_submit_tails_union_by_destination_and_remove_first_gate_time(self):
        script = runpy.run_path(str(ROOT / 'scripts/sycl-decode-edges.py'))
        # First gate covers [10,110]. The two up gaps overlap it and each other.
        jobs = [job(0, 0, 'down', 0, 5, 10, 10), job(1, 1, 'gate', 15, 110, 130, 130),
                job(2, 1, 'up', 160, 165, 170, 170), job(3, 1, 'down', 10, 20, 25, 30),
                job(4, 2, 'up', 150, 175, 185, 190), job(5, 2, 'down', 210, 212, 220, 220)]
        row, = self.analyze([CENSUS[0].replace('B8=1', 'B8=0'), CENSUS[1].replace('=4 stamped=4', '=6 stamped=6'),
                             *jobs])
        self.assertEqual(row['residual_before_submit_us'], 70)
        self.assertEqual(script['submit_tails']([row], 70), [])
        self.assertEqual(script['submit_tails']([row], 69), [(4, 70, {'up': 50, 'down': 20})])
        incomplete, = self.analyze([s.replace('signal=150us', 'signal=-') for s in TRACE])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            script['submit_tails']([incomplete], 1000)

    def test_missing_signal_does_not_bridge(self):
        row, = self.analyze([s.replace('signal=150us', 'signal=-') for s in TRACE])
        self.assertEqual((row['missing_pairs'], row['residual_us']), (1, 10))
        self.assertEqual(row['incomplete_jobs'], 1)

    def test_incomplete_or_ambiguous_logs_rejected(self):
        for lines in (TRACE[:-1], TRACE + [JOBS[0]], TRACE[2:], TRACE + [CENSUS[0]], TRACE + [TRACE[6]],
                      [x.replace('submit=30us', 'submit=199us') for x in TRACE],
                      [x.replace('driver_ns=1150000', 'driver_ns=1200000') for x in TRACE]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                self.analyze(lines)

    def test_scheduler_sites_and_existing_wait_stamps(self):
        backend = (ROOT / 'ggml/src/ggml-backend.cpp').read_text()
        sycl = (ROOT / 'ggml/src/ggml-sycl/ggml-sycl.cpp').read_text()
        for site in ('user_input', 'slot_reuse', 'copy_src', 'copy_dst', 'split_reuse', 'host_read', 'eval'):
            self.assertIn('"' + site + '"', backend)
        for tag in ('[MOE-SYNC]', '[MOE-SPLIT]'):
            self.assertIn(tag, backend)
        self.assertIn('[MOE-B8]', sycl)
        self.assertIn('[MOE-JOB-CLOCK]', sycl)
        self.assertIn('w.b8_end = t_waited;', sycl)
        self.assertIn('moe_hostpath_trace_level() >= 3', sycl)


if __name__ == '__main__':
    unittest.main()

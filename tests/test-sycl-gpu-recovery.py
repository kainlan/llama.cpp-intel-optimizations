"""Host-only tests. All device launches and journal entries are simulated."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from contextlib import nullcontext
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
spec = importlib.util.spec_from_file_location('recovery', SCRIPTS / 'sycl-gpu-recover.py')
assert spec and isinstance(spec.loader, SourceFileLoader)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
PCI = '0000:04:00.0'
PREFIX = f'xe {PCI}: [drm] Tile0: GT0: '
PASS = f'# bench-guard: VALID pci={PCI} card=card0\nEXACT pci={PCI} words=65536\n'


def triple(engine):
    num = 5 if engine == 'ccs' else 3
    return [PREFIX + 'ASID: 12\n Faulted Address: 0xabcd FaultType: 0 AccessType: 0 FaultLevel: 4 '
            f'EngineClass: {num} {engine} EngineInstance: 0',
            PREFIX + 'Fault response: Unsuccessful -ENOENT',
            PREFIX + f'Engine reset: engine_class={engine}, logical_mask: 0x1, guc_id=6, state=0x289']


START = ['Linux version 7.1', 'wPre[123]: segfault at 123']
HISTORY = [*START, *triple('ccs'), *triple('bcs'), 'traps: smoke[45] general protection fault ip:abc', *triple('bcs')]


def records(messages):
    return [{'_BOOT_ID': 'boot', '__MONOTONIC_TIMESTAMP': str(i * 1000), '__CURSOR': str(i), 'MESSAGE': m}
            for i, m in enumerate(messages)]


class Recovery(unittest.TestCase):
    def test_clean_hour_and_device(self):
        entries = records(HISTORY)
        boundary = recovery.HOUR + int(entries[-1]['__MONOTONIC_TIMESTAMP'])
        self.assertEqual(len(recovery.classify(entries, 'boot', PCI, boundary)['resets']), 3)
        for boot, pci, now in [('boot', PCI, boundary - 1), ('other', PCI, boundary),
                               ('boot', '0000:09:00.0', boundary)]:
            with self.subTest(boot=boot, pci=pci, now=now), self.assertRaises(recovery.Refused):
                recovery.classify(entries, boot, pci, now)

    def test_incomplete_or_unexplained(self):
        for bad in [[], START, HISTORY[1:], HISTORY[:-1], [HISTORY[0], *HISTORY[2:]],
                    [*START, *triple('bcs'), *triple('bcs')], [*START, *triple('vcs')],
                    [*START, *triple('ccs'), *[m.replace('ASID: 12', 'ASID: 13') for m in triple('bcs')]],
                    [*HISTORY, START[1]], [*HISTORY, 'GT reset'], [*HISTORY, 'GPU hang'],
                    [*HISTORY, 'CAT error'], [*HISTORY, 'job timed out'], [*HISTORY, 'Oops']]:
            with self.subTest(bad=bad), self.assertRaises(recovery.Refused):
                recovery.classify(records(bad), 'boot', PCI, 2 * recovery.HOUR)
        entries = records([*START, *triple('bcs')])
        entries[-1]['__MONOTONIC_TIMESTAMP'] = '3000000'
        with self.assertRaises(recovery.Refused):
            recovery.classify(entries, 'boot', PCI, 2 * recovery.HOUR)

    def test_process_snapshot_refusals(self):
        quiet = 'S 1 1 - systemd\nS 2 3 - Paseo Daemon\n'
        for rows, reason in [('', 'no process list'), ('S 1', 'incomplete process row'),
                             (quiet + 'S 4 5 - llama-cli', 'GPU consumer active'),
                             (quiet + 'D 6 7 jbd2_log_wait_commit Paseo Daemon',
                              'uninterruptible task: pid=6 tid=7 wchan=jbd2_log_wait_commit comm=Paseo Daemon'),
                             (quiet + 'D 8 9 dma_fence_wait worker', 'uninterruptible task: pid=8 tid=9')]:
            with self.subTest(rows=rows), self.assertRaisesRegex(recovery.Refused, reason):
                recovery.check_processes(rows)
        recovery.check_processes(quiet)

    def test_guard_and_exact_result(self):
        recovery.check_result(0, PASS, PCI)
        for rc, output in [(124, PASS), (139, PASS), (1, PASS), (0, ''), (0, PASS.replace('VALID', 'SUSPECT')),
                           (0, PASS.replace('65536', '1')), (0, PASS.replace(PCI, '0000:09:00.0')),
                           (0, PASS + 'unexpected\n')]:
            with self.subTest(rc=rc, output=output), self.assertRaises(recovery.Refused):
                recovery.check_result(rc, output, PCI)

    def test_qualification_and_invalidation(self):
        before = recovery.classify(records(HISTORY), 'boot', PCI, 2 * recovery.HOUR)
        changed = dict(before, pci='0000:09:00.0')
        for pre, post, rc, ok in [(before, before, 0, True), (changed, before, 0, False),
                                  (before, changed, 0, False), (before, before, 139, False)]:
            with self.subTest(rc=rc, pre=pre, post=post), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(recovery, 'locked', return_value=nullcontext()), \
                    patch.object(recovery, 'snapshot', side_effect=[pre, post]), \
                    patch.object(recovery, 'backing'), patch.object(recovery.time, 'sleep'), \
                    patch.object(recovery, 'run_guard', return_value=rc), \
                    patch('builtins.print'), patch.object(recovery.subprocess, 'run') as run:
                work = Path(tmp)
                receipt = work / 'receipt'
                (work / 'guard.log').write_text(PASS)
                if ok:
                    recovery.qualify(work, receipt, before)
                    self.assertEqual(receipt.read_text(), json.dumps(before))
                else:
                    with self.assertRaises(recovery.Refused):
                        recovery.qualify(work, receipt, before)
                    if pre == before:
                        self.assertEqual(receipt.read_text(), 'NOT QUALIFIED\n')
                    else:
                        self.assertFalse(receipt.exists())
                        self.assertEqual(run.call_count, 1)  # Compile only.

    def test_interrupted_or_orphaned_guard_retains_lock(self):
        for exception, sessions in [(KeyboardInterrupt(), '1'), (None, '1 42'), (None, ''), (None, '1 13')]:
            with self.subTest(sessions=sessions), patch.object(recovery, 'shell', return_value='/fake/.git') as shell, \
                    patch.object(recovery.subprocess, 'Popen') as popen, \
                    patch.object(recovery.subprocess, 'check_output', return_value=sessions):
                popen.return_value.pid = 42
                popen.return_value.wait.side_effect = exception
                popen.return_value.wait.return_value = 0
                if sessions == '1 13':
                    with recovery.locked('GPU'):
                        self.assertEqual(recovery.run_guard(['fake'], {}), 0)
                    self.assertIn('sycl_lock_release', shell.call_args.args[0])
                else:
                    with self.assertRaises(recovery.CustodyUnknown), recovery.locked('GPU'):
                        recovery.run_guard(['fake'], {})
                    self.assertIn('sycl_lock_take', shell.call_args.args[0])
                self.assertTrue(popen.call_args.kwargs['start_new_session'])

    def test_marker_survives_login_change(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recovery.pwd, 'getpwuid') as account:
            account.return_value.pw_dir = tmp
            first = recovery.receipt_path('boot1')
            first.write_text('NOT QUALIFIED')
            with patch.dict(recovery.os.environ, HOME='/other', XDG_RUNTIME_DIR='/other'):
                self.assertEqual(recovery.receipt_path('boot1'), first)
                self.assertFalse(recovery.receipt_path('boot2').exists())
                with self.assertRaises(FileExistsError):
                    recovery.receipt_path('boot1').touch(exist_ok=False)

    def test_preflight_is_opt_in_and_narrow(self):
        # Stub the receipt verifier: no system journal, selector enumeration or GPU operations.
        script = '''
            source "$1"
            sycl_preflight_journal_has_current_boot_gpu_faults() { return 0; }
            sycl_preflight_uninterruptible_gpu_work() { :; }
            sycl_preflight_external_gpu_consumers() { :; }
            python3() { [[ $3 == verify && $verified == yes ]]; }
            unset ONEAPI_DEVICE_SELECTOR
            if [[ $4 != unset ]]; then export ONEAPI_DEVICE_SELECTOR=$4; fi
            SYCL_PREFLIGHT_USE_RECOVERY=$2 verified=$3 sycl_gpu_preflight_check "$5"
        '''
        s = recovery.SELECTOR
        for args, rc in [(('1', 'yes', s, s), 0), (('0', 'yes', s, s), 4), (('1', 'no', s, s), 4),
                         (('1', 'yes', 'unset', s), 4), (('1', 'yes', '', s), 4), (('1', 'yes', s, 'opencl:0'), 4),
                         (('1', 'yes', s, 'level_zero:1'), 4), (('1', 'yes', 'level_zero:0,1', s), 4),
                         (('1', 'yes', 'level_zero:gpu', 'level_zero:gpu'), 4)]:
            with self.subTest(args=args):
                command = ['bash', '-euc', script, '_', SCRIPTS / 'sycl-gpu-preflight.sh', *args]
                self.assertEqual(subprocess.run(command, check=False, capture_output=True).returncode, rc)


if __name__ == '__main__':
    unittest.main()

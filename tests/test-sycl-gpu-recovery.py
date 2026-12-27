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


def triple(engine, asid=12):
    num = 5 if engine == 'ccs' else 3
    return [PREFIX + f'ASID: {asid}\n Faulted Address: 0xabcd FaultType: 0 AccessType: 0 FaultLevel: 4 '
            f'EngineClass: {num} {engine} EngineInstance: 0',
            PREFIX + 'Fault response: Unsuccessful -ENOENT',
            PREFIX + f'Engine reset: engine_class={engine}, logical_mask: 0x1, guc_id=6, state=0x289']


def interleaved(asid=12, other=None):
    """Both engines fault before either reset, as on 2026-12-26 16:54:13."""
    ccs, bcs = triple('ccs', asid), triple('bcs', other or asid)
    return [*ccs[:2], *bcs[:2], ccs[2], bcs[2]]


START = ['Linux version 7.1']
HISTORY = [*START, *triple('bcs', 11), *interleaved(12), *triple('ccs', 13), *triple('bcs', 13)]


def records(messages):
    return [{'_BOOT_ID': 'boot', '__MONOTONIC_TIMESTAMP': str(i * 1000), '__CURSOR': str(i), 'MESSAGE': m}
            for i, m in enumerate(messages)]


class Recovery(unittest.TestCase):
    def test_clean_hour_and_device(self):
        entries = records(HISTORY)
        boundary = recovery.HOUR + int(entries[-1]['__MONOTONIC_TIMESTAMP'])
        self.assertEqual(len(recovery.classify(entries, 'boot', PCI, boundary)['resets']), 5)
        for boot, pci, now in [('boot', PCI, boundary - 1), ('other', PCI, boundary),
                               ('boot', '0000:09:00.0', boundary)]:
            with self.subTest(boot=boot, pci=pci, now=now), self.assertRaises(recovery.Refused):
                recovery.classify(entries, boot, pci, now)

    def test_incomplete_or_unexplained(self):
        fault, response, reset = triple('bcs')
        for bad in [[], START, HISTORY[1:], HISTORY[:-1],
                    # Each part of the triple is necessary, and in this order.
                    [*START, reset], [*START, fault, response], [*START, fault, reset], [*START, response, reset],
                    [*START, response, fault, reset], [*START, fault, response, response, reset],
                    [*START, fault, response, reset, reset],
                    # A bad address in a live process.
                    [*START, fault, response.replace('ENOENT', 'EINVAL'), reset],
                    [*START, fault, response, reset.replace('0x289', '0x1')],
                    [*START, fault, response, triple('ccs')[2]], [*START, fault.replace('Level: 4', 'Level: 1')],
                    [*START, fault, response, reset.replace(PCI, '0000:09:00.0')],
                    [*START, *triple('bcs'), *triple('bcs')], [*START, *triple('vcs')],
                    [*START, *interleaved(12, 13)], [*START, fault, triple('ccs')[0], response, response],
                    *[[*HISTORY, line] for line in ('GT reset', 'GPU hang', 'CAT error', 'job timed out', 'Oops',
                                                    'Out of memory: Killed process 1')]]:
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
                             (quiet + 'D 6 7 jbd2_log_wait_commit llama-bench', 'uninterruptible task: pid=6 tid=7'),
                             (quiet + 'D 8 9 dma_fence_wait worker', 'uninterruptible task: pid=8 tid=9')]:
            with self.subTest(rows=rows), self.assertRaisesRegex(recovery.Refused, reason):
                recovery.check_processes(rows)
        recovery.check_processes(quiet)
        recovery.check_processes(quiet + 'D 6 7 jbd2_log_wait_commit Paseo Daemon')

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

    def test_only_a_passed_attempt_can_be_replaced(self):
        old = recovery.classify(records(HISTORY[:4]), 'boot', PCI, 2 * recovery.HOUR)
        new = recovery.classify(records(HISTORY), 'boot', PCI, 2 * recovery.HOUR)
        for content, action, rc, attempts in [(None, 'qualify', 0, 1), (json.dumps(old), 'qualify', 0, 1),
                                              (json.dumps(new), 'qualify', 0, 0), ('NOT QUALIFIED\n', 'qualify', 1, 0),
                                              (json.dumps(new), 'verify', 0, 0), (json.dumps(old), 'verify', 1, 0),
                                              ('NOT QUALIFIED\n', 'verify', 1, 0), (None, 'verify', 1, 0)]:
            with self.subTest(content=content, action=action), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / 'receipt'
                if content is not None:
                    receipt.write_text(content)
                env = {'TMPDIR': tmp, 'ONEAPI_DEVICE_SELECTOR': recovery.SELECTOR}
                with patch.dict(recovery.os.environ, env, clear=True), \
                        patch.object(recovery.sys, 'argv', ['recover', action]), \
                        patch.object(recovery, 'snapshot', return_value=new), \
                        patch.object(recovery, 'receipt_path', return_value=receipt), \
                        patch.object(recovery.signal, 'signal'), patch('builtins.print'), \
                        patch.object(recovery, 'qualify',
                                     side_effect=lambda w, r, b: r.write_text(json.dumps(b))) as qualify:
                    if rc:
                        self.assertRaises(recovery.Refused, recovery.main)
                    else:
                        recovery.main()
                    self.assertEqual(qualify.call_count, attempts)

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

    def test_preflight_uses_a_verified_receipt(self):
        # Stub the receipt verifier: no system journal, selector enumeration or GPU operations.
        script = '''
            source "$1"
            sycl_preflight_journal_has_current_boot_gpu_faults() { return 0; }
            sycl_preflight_b50_sysfs_bad() { return 1; }
            sycl_preflight_uninterruptible_gpu_work() { :; }
            sycl_preflight_external_gpu_consumers() { :; }
            python3() { [[ $3 == verify && $verified == yes ]]; }
            verified=$2 sycl_gpu_preflight_check "$3"
        '''
        for args, rc in [(('yes', 'level_zero:0'), 0), (('yes', 'level_zero:0,1'), 0), (('no', 'level_zero:0'), 4),
                         (('no', 'level_zero:0,1'), 4), (('yes', 'level_zero:1'), 4), (('yes', 'level_zero:gpu'), 4),
                         (('yes', 'level_zero:0,1,2'), 4)]:
            with self.subTest(args=args):
                command = ['bash', '-euc', script, '_', SCRIPTS / 'sycl-gpu-preflight.sh', *args]
                self.assertEqual(subprocess.run(command, check=False, capture_output=True).returncode, rc)


if __name__ == '__main__':
    unittest.main()

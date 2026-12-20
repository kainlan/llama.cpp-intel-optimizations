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
                    patch('builtins.print'), patch.object(recovery.subprocess, 'run') as run:
                work = Path(tmp)
                receipt = work / 'receipt'
                (work / 'guard.log').write_text(PASS)
                run.return_value.returncode = rc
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

    def test_preflight_is_opt_in_and_narrow(self):
        # Stub the receipt verifier: no system journal, selector enumeration or GPU operations.
        script = '''
            source "$1"
            sycl_preflight_journal_has_current_boot_gpu_faults() { return 0; }
            sycl_preflight_uninterruptible_gpu_work() { :; }
            sycl_preflight_external_gpu_consumers() { :; }
            python3() { [[ $3 == verify && $verified == yes ]]; }
            SYCL_PREFLIGHT_USE_RECOVERY=$2 verified=$3 ONEAPI_DEVICE_SELECTOR=$4 sycl_gpu_preflight_check "$5"
        '''
        s = recovery.SELECTOR
        for args, rc in [(('1', 'yes', s, s), 0), (('0', 'yes', s, s), 4), (('1', 'no', s, s), 4),
                         (('1', 'yes', s, 'level_zero:1'), 4), (('1', 'yes', 'level_zero:0,1', s), 4),
                         (('1', 'yes', 'level_zero:gpu', 'level_zero:gpu'), 4)]:
            with self.subTest(args=args):
                command = ['bash', '-euc', script, '_', SCRIPTS / 'sycl-gpu-preflight.sh', *args]
                self.assertEqual(subprocess.run(command, check=False, capture_output=True).returncode, rc)


if __name__ == '__main__':
    unittest.main()

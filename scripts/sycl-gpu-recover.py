"""Qualify a B70 after Xe engine resets that only tore down a closed address space. Never run a model here."""

import argparse
import json
import os
import pwd
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
SELECTOR = 'level_zero:0'
HOUR = 3600_000_000
TEARDOWN = 2_000_000  # longest time from a fault to the reset of its engine
# Additional vetoes beyond the preflight's shared fault expression. Include the entire
# multiline Xe fault, not just the single-line response. Never accept a bare reset.
DANGER = (r'GT reset|GPU hang|CAT error|guc_id|blocked for more than|lockup|job timed out|'
          r'Out of memory:|Killed process|Missed \d+ kernel messages|'
          r'(?:^xe |^i915 |\[drm\]|\bGPU\b|\bGuC\b).*(?:fault|ASID:|reset|wedg|error|\bhang|'
          r'timed ?out|timeout|failed|lost|stall|coredump)')
FAULT = (r'ASID: (\d+) Faulted Address: 0x[0-9a-f]+ FaultType: 0 AccessType: 0 FaultLevel: 4 '
         r'EngineClass: (5 ccs|3 bcs) EngineInstance: 0')


class Refused(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Refused(message)


def classify(entries, boot, pci, now):
    """Accept only the resets that end the work of a process whose address space is already closed.

    The driver answers a page fault with -ENOENT when xe_vm_is_closed() holds for the faulting address
    space (xe_pagefault_service); a bad address of a live process gives -EINVAL. So the triple fault,
    -ENOENT, reset of the same engine is a teardown, however the process ended: a crash logs a segfault
    line, a SIGTERM or SIGKILL logs nothing. The engines of one address space can interleave. Everything
    else that the query selects is a refusal.
    """
    prefix = f'xe {pci}: [drm] Tile0: GT0: '
    previous = -1
    pending: dict[str, tuple[str, int]] = {}  # engine -> (address space, time of the fault)
    unanswered = None
    done: set[tuple[str, str]] = set()
    resets = []
    for entry in entries:
        stamp = int(entry['__MONOTONIC_TIMESTAMP'])
        message = ' '.join(entry['MESSAGE'].split())
        require(entry['_BOOT_ID'] == boot and previous <= stamp <= now, 'invalid boot or journal chronology')
        if previous < 0:
            require(message.startswith('Linux version '), 'missing beginning of kernel journal')
            previous = stamp
            continue
        previous = stamp
        require(message.startswith(prefix), f'unclassified kernel fault: {message[:160]}')
        detail = message[len(prefix):]
        fault = re.fullmatch(FAULT, detail)
        reset = re.fullmatch(r'Engine reset: engine_class=(ccs|bcs), logical_mask: 0x1, guc_id=[1-9]\d*, state=0x289',
                             detail)
        if fault:
            asid, engine = fault[1], fault[2].split()[1]
            require(unanswered is None, 'fault before the response to the previous one')
            require(engine not in pending and (asid, engine) not in done, 'repeated engine reset in one incident')
            require(all(asid == other for other, _ in pending.values()), 'multiple address spaces in one incident')
            pending[engine] = (asid, stamp)
            unanswered = engine
        elif unanswered and detail == 'Fault response: Unsuccessful -ENOENT':
            unanswered = None
        elif reset and reset[1] in pending and reset[1] != unanswered:
            asid, start = pending.pop(reset[1])
            require(stamp - start <= TEARDOWN, 'engine reset long after its fault')
            done.add((asid, reset[1]))
            resets.append([stamp, entry['__CURSOR'], detail])
        else:
            raise Refused(f'unclassified Xe fault: {detail[:160]}')
    require(resets and not pending, 'no complete eligible reset history')
    age = now - resets[-1][0]
    require(age >= HOUR, f'clean hour incomplete: {(HOUR - age + 999999) // 1000000} seconds remaining')
    return {'boot': boot, 'pci': pci, 'selector': SELECTOR, 'resets': resets}


def shell(script, *args):
    return subprocess.check_output(['bash', '-euc', script, 'recovery', *args], cwd=HERE, text=True).strip()


def snapshot(processes=True):
    # Use the same topology and fault expression as ordinary preflight. No fake sysfs roots.
    pci, pattern = shell('''
        source ./sycl-gpu-preflight.sh
        DRM_ROOT=/sys/class/drm
        refuse() { echo "$*" >&2; exit 4; }
        derive_card_for_selector 0
        [[ $(<"$DERIVED_CARD/device/device") == 0xe223 ]]
        printf '%s\\n%s\\n' "$DERIVED_PCI" "$SYCL_PREFLIGHT_FAULT_RE"
    ''').splitlines()
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', '')
    # Select in journald, but classify every returned record. A truncated, unreadable or
    # empty journal is not affirmative evidence. Timestamps use CLOCK_MONOTONIC, not wall time.
    query = f'(?is)^Linux version |{pattern}|{DANGER}'
    raw = subprocess.check_output(['journalctl', '-k', '-b', '--no-pager', '--all', '-o', 'json',
                                   '--output-fields=MESSAGE', '--grep', query], timeout=30)
    result = classify(map(json.loads, raw.splitlines()), boot, pci, time.monotonic_ns() // 1000)
    if processes:
        # A later ps can miss a transient wait. Report the thread from this same snapshot.
        check_processes(subprocess.check_output(['ps', '-eLo', 'state=,pid=,tid=,wchan:36=,comm='], text=True))
    return result


def check_processes(output):
    require(output.strip(), 'no process list')
    consumers = {'llama-bench', 'llama-cli', 'llama-completio', 'llama-server', 'sycl-ls', 'clinfo', 'vainfo',
                 'intel_gpu_top'}
    active = False
    for row in output.splitlines():
        fields = row.split(maxsplit=4)
        require(len(fields) == 5, 'incomplete process row')
        state, pid, tid, wchan, comm = fields
        # A thread that waits for a disk is ordinary on this host and says nothing about the card.
        if state == 'D' and (comm in consumers or re.search(r'drm|xe_|i915|ttm|dma_fence|dma_resv|guc', wchan)):
            raise Refused(f'uninterruptible task: pid={pid} tid={tid} wchan={wchan} comm={comm}')
        active |= comm in consumers
    require(not active, 'GPU consumer active')


class CustodyUnknown(Refused):
    """The caller must retain GPU.lock for manual inspection."""


@contextmanager
def locked(name):
    # All worktrees must contend for the same locks. Never reclaim a foreign lock.
    root = Path(shell('git rev-parse --path-format=absolute --git-common-dir')).parent
    lock = root / f'{name}.lock'
    holder = f'B70 recovery pid={os.getpid()} start={time.monotonic_ns()}'
    shell('source ./sycl-lock.sh; sycl_lock_take "$1" "$2" 1', lock, holder)
    release = True
    try:
        yield
    except CustodyUnknown:
        release = False
        raise
    finally:
        if release:
            shell('source ./sycl-lock.sh; sycl_lock_release "$1" "$2"', lock, holder)


def interrupted(signum, _frame):
    # Do not let subprocess.run kill just the guard and release GPU.lock over a live
    # descendant. Finish waiting for the bounded child; never publish on interruption.
    global stop_signal
    stop_signal = signum


stop_signal = None


def backing():
    kb = int(shell('source ./sycl-host-backing.sh; sycl_gpu_host_backing_kb'))
    print(f'host backing: {kb} KiB', flush=True)
    require(0 <= kb < 30 * 1024 * 1024, 'host backing too high')


def check_result(rc, output, pci):
    lines = output.splitlines()
    require(rc == 0 and lines and lines[0].startswith(f'# bench-guard: VALID pci={pci} '),
            f'canary exit {rc}, missing VALID verdict or wrong PCI device')
    require(lines[1:] == [f'EXACT pci={pci} words=65536'], 'missing or unexpected canary output')


def run_guard(command, env):
    # timeout can create another process group. Inspect the entire isolated session,
    # not just the bash PID or its group, before allowing the context to unlock.
    try:
        guard = subprocess.Popen(command, env=env, start_new_session=True)
        rc = guard.wait()
        sessions = subprocess.check_output(['ps', '-eo', 'sid='], text=True).split()
        if not sessions or str(guard.pid) in sessions:
            raise CustodyUnknown('guard descendants not confirmed gone; GPU.lock retained')
    except (OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        raise CustodyUnknown('cannot confirm guard exit; GPU.lock retained') from exc
    return rc


def receipt_path(boot):
    # Use the account home, not $HOME or the login-scoped XDG runtime directory.
    state = Path(pwd.getpwuid(os.getuid()).pw_dir) / '.local/state/llama-sycl-recovery'
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not state.is_symlink() and state.stat().st_uid == os.getuid() and not state.stat().st_mode & 0o077,
            'unsafe recovery state directory')
    return state / f'{boot}.json'


def passed(receipt):
    """The history a successful attempt recorded, or None. A failed attempt leaves no JSON."""
    try:
        return json.loads(receipt.read_text())
    except (OSError, ValueError):
        return None


def qualify(work, receipt, before):
    binary = work / 'canary'
    log = work / 'guard.log'
    with locked('BUILD'):
        subprocess.run(['icpx', '-std=c++17', '-O2', '-fsycl', HERE / 'sycl-recovery-canary.cpp', '-o', binary],
                       check=True, timeout=90)
    with locked('GPU'):
        require(snapshot() == before, 'history changed before launch')
        backing()
        require(stop_signal is None, 'interrupted before launch')
        # This consumes the attempt even on timeout, crash or interrupted teardown. Only a passed attempt,
        # which a later eligible reset made stale, may be replaced.
        with receipt.open('w' if passed(receipt) else 'x') as f:
            f.write('NOT QUALIFIED\n')
        pci = before['pci']
        env = dict(os.environ, ONEAPI_DEVICE_SELECTOR=SELECTOR, BENCH_GUARD_POST_RECHECK_S='5')
        rc = run_guard(['bash', HERE / 'bench-guard.sh', '--max-wait', '0', '--budget', '30',
                        '--log', log, '--', binary, pci], env)
        time.sleep(5)
        backing()
        output = log.read_text() if log.exists() else ''
        print(output, end='')
        check_result(rc, output, pci)
        require(snapshot() == before, 'history changed during probe or teardown')
        require(stop_signal is None, 'interrupted during qualification')
        with tempfile.NamedTemporaryFile(dir=receipt.parent, mode='w', delete=False) as f:
            json.dump(before, f)
        require(stop_signal is None, 'interrupted before publication')
        os.replace(f.name, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'qualify', 'verify'))
    args = parser.parse_args()
    if args.action == 'qualify':
        require(not any(os.environ.get(k) for k in ('LD_PRELOAD', 'ZE_ENABLE_TRACING_LAYER',
                                                    'ZET_ENABLE_API_TRACING_EXP', 'ZE_AFFINITY_MASK',
                                                    'SYCL_DEVICE_FILTER', 'ZE_FLAT_DEVICE_HIERARCHY')),
                'tracing, preload or device overrides present')
        require(os.environ.get('ONEAPI_DEVICE_SELECTOR') == SELECTOR, 'export ONEAPI_DEVICE_SELECTOR=level_zero:0')
    # The preflight makes its own process checks, as on a clean boot, so verify asks for the history alone.
    before = snapshot(processes=args.action != 'verify')
    receipt = receipt_path(before['boot'])
    if args.action == 'status':
        state = 'none' if not receipt.exists() else 'qualified' if passed(receipt) == before else \
            'passed, then a new reset' if passed(receipt) else 'failed'
        print(f"Candidate only: {before['pci']}, {len(before['resets'])} resets; attempt={state}")
        return
    if args.action == 'qualify' and passed(receipt) != before:
        require(not receipt.exists() or passed(receipt), 'the attempt of this boot failed')
        legacy = Path('/run/user') / str(os.getuid()) / f"llama-sycl-b70-recovery-{before['boot']}.json"
        require(not legacy.exists(), 'attempt already recorded by previous guard')
        require(os.environ.get('TMPDIR') and Path(os.environ['TMPDIR']).is_dir(), 'set TMPDIR to a scratch directory')
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as work:
            qualify(Path(work), receipt, before)
    require(passed(receipt) == before, 'no matching successful recovery')
    print(f"[sycl-preflight] {SELECTOR} pci={before['pci']}: qualified after a teardown reset", file=sys.stderr)


if __name__ == '__main__':
    try:
        main()
    except (Refused, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f'[sycl-recovery] REFUSED: {exc}')

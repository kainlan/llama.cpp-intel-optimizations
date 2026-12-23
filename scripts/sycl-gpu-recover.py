"""Qualify a B70 after crash-associated Xe context resets. Never run a model here."""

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
CRASH = r'(?:segfault at |general protection fault )'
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
    """Only CCS and/or BCS teardown triples following a crash are candidates for a probe."""
    prefix = f'xe {pci}: [drm] Tile0: GT0: '
    previous = -1
    crash = None
    pending = None
    response = False
    resets = []
    last_reset = -1
    engines: set[str] = set()
    asid = None
    for entry in entries:
        stamp = int(entry['__MONOTONIC_TIMESTAMP'])
        message = ' '.join(entry['MESSAGE'].split())
        require(entry['_BOOT_ID'] == boot and previous <= stamp <= now, 'invalid boot or journal chronology')
        if previous < 0:
            require(message.startswith('Linux version '), 'missing beginning of kernel journal')
            previous = stamp
            continue
        previous = stamp
        if re.match(r'(?:traps: )?[^\n]+\[\d+\]:? ' + CRASH, message):
            require(not pending, 'crash during an incomplete fault sequence')
            crash = stamp
            engines.clear()
            continue
        require(message.startswith(prefix), f'unclassified kernel fault: {message[:160]}')
        require(crash is not None and stamp - crash <= 2_000_000, 'no immediately preceding process crash')
        detail = message[len(prefix):]
        fault = re.fullmatch(FAULT, detail)
        if fault and not pending:
            engine = fault[2].split()[1]
            require(engine not in engines, 'repeated engine reset in one incident')
            if engines:
                require(asid == fault[1], 'multiple address spaces in one incident')
            asid = fault[1]
            pending = engine
        elif pending and not response and detail == 'Fault response: Unsuccessful -ENOENT':
            response = True
        elif pending and response and re.fullmatch(
                rf'Engine reset: engine_class={pending}, logical_mask: 0x1, guc_id=[1-9]\d*, state=0x289', detail):
            engines.add(pending)
            last_reset = stamp
            resets.append([stamp, entry['__CURSOR'], detail])
            pending = None
            response = False
        else:
            raise Refused(f'unclassified Xe fault: {detail[:160]}')
    require(resets and not pending, 'no complete eligible reset history')
    require(crash is not None and crash < last_reset, 'another crash since the last reset')
    age = now - last_reset
    require(age >= HOUR, f'clean hour incomplete: {(HOUR - age + 999999) // 1000000} seconds remaining')
    return {'boot': boot, 'pci': pci, 'selector': SELECTOR, 'resets': resets}


def shell(script, *args):
    return subprocess.check_output(['bash', '-euc', script, 'recovery', *args], cwd=HERE, text=True).strip()


def snapshot():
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
    query = f'(?is)^Linux version |{pattern}|{DANGER}|{CRASH}'
    raw = subprocess.check_output(['journalctl', '-k', '-b', '--no-pager', '--all', '-o', 'json',
                                   '--output-fields=MESSAGE', '--grep', query], timeout=30)
    result = classify(map(json.loads, raw.splitlines()), boot, pci, time.monotonic_ns() // 1000)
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
        if state == 'D':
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
        # Exclusive creation consumes this boot's attempt even on timeout, crash or interrupted teardown.
        with receipt.open('x') as f:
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
    require(not any(os.environ.get(k) for k in ('LD_PRELOAD', 'ZE_ENABLE_TRACING_LAYER', 'ZET_ENABLE_API_TRACING_EXP',
                                                'ZE_AFFINITY_MASK', 'SYCL_DEVICE_FILTER', 'ZE_FLAT_DEVICE_HIERARCHY')),
            'tracing, preload or device overrides present')
    if args.action != 'status':
        require(os.environ.get('ONEAPI_DEVICE_SELECTOR') == SELECTOR, 'export ONEAPI_DEVICE_SELECTOR=level_zero:0')
    before = snapshot()
    receipt = receipt_path(before['boot'])
    if args.action == 'status':
        print(f"Candidate only: {before['pci']}, {len(before['resets'])} resets; attempt recorded={receipt.exists()}")
        return
    if args.action == 'qualify':
        require(not receipt.exists(), 'attempt already recorded')
        legacy = Path('/run/user') / str(os.getuid()) / f"llama-sycl-b70-recovery-{before['boot']}.json"
        require(not legacy.exists(), 'attempt already recorded by previous guard')
        require(os.environ.get('TMPDIR') and Path(os.environ['TMPDIR']).is_dir(), 'set TMPDIR to a scratch directory')
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as work:
            qualify(Path(work), receipt, before)
    try:
        saved = json.loads(receipt.read_text())
    except (OSError, ValueError) as exc:
        raise Refused('missing or failed recovery attempt') from exc
    require(saved == before, 'no matching successful recovery')
    print(f"[sycl-preflight] recovered {SELECTOR} pci={before['pci']} (not a clean boot)", file=sys.stderr)


if __name__ == '__main__':
    try:
        main()
    except (Refused, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f'[sycl-recovery] REFUSED: {exc}')

"""Check the offline Glimmer G31 fixture without loading the DSO or initializing SYCL."""

import argparse
import hashlib
import io
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

# Measured device text only; host and offload metadata can vary by build directory.
EXPECTED = {
    '.text._ZTSN4xmx25ReuseILi4ELi4ELi16ELi2ELi3EEE':
        'b1cd2c1c5af63bb7828f299da412a9faae0b2f9d66817c9807084412ccc44d6f',
    '.text._ZTSN4xmx28EpilogueILi4ELi4ELi16ELi2ELi3ELb0EEE':
        'ad29454490b0bb26dda9a3d63dbbb947365de66a0859dd3bafa8e10b22adaec0',
    '.text._ZTSN4xmx25JointILi4ELi4ELi16ELi2ELi3ELb0EEE':
        'b164cd8effb6f4cb4f3ce51c993419d866ec3f0525e90e952c5b3b2647cc8c5f',
    '.text._ZTSN4xmx22KVILi0EEE':
        '9493e3956c83eb6bbfcd61848c01645f57b29c3d0306b5f56859f556a1c1bdbf',
    '.text._ZTSN4xmx24FoldILi0EEE':
        '1503cff2941c66cd3ef44b2d6681afd079d8c9d49380725af1f6edb2ccfd80c1',
}


# Compressed-weight hints: panels ahead, separate matrix (0) or joint gate and up (1).
HINTS = {f'.text._ZTSN4xmx24HintILi{ahead}ELb{joint}EEE': joint for ahead in (2, 4, 6) for joint in (0, 1)}
CONTROLS = ('.text._ZTSN4xmx25ReuseILi4ELi4ELi16ELi2ELi3EEE',
            '.text._ZTSN4xmx25JointILi4ELi4ELi16ELi2ELi3ELb0EEE')
KV_CONTROL = '.text._ZTSN4xmx22KVILi0EEE'


# Checkpointed down projection and hinted K/V: (section, copies of the control's work, hint loads per copy, ahead).
# Prefix is one Reuse pass, Rest holds a continuation and a whole-tile pass, Variant 2 continues and 3 is the
# negative control. Ahead 0 is the control feed.
def checkpoint_kernels(ahead: tuple[int, ...]) -> dict[str, tuple[int, int]]:
    kernels = {}
    for a in ahead:
        kernels[f'.text._ZTSN4xmx26PrefixILi{a}EEE'] = (1, a)
        for variant in (2, 3):
            kernels[f'.text._ZTSN4xmx24RestILi{a}ELi{variant}EEE'] = (2, a)
    return kernels


KV_HINTS = {f'.text._ZTSN4xmx26KVHintILi{a}EEE': a for a in (2, 4, 6)}


def disassemble(code: bytes) -> str:
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'kernel.bin'
        path.write_bytes(code)
        return subprocess.run(['iga64', '-d', '-p=xe2', str(path)], check=True, capture_output=True, text=True).stdout


def issue(asm: str) -> Counter[str]:
    """Count what a hint may not change, and the block loads that write no register."""
    counts: Counter[str] = Counter()
    for line in asm.splitlines():
        op = line.split('//')[0].split()
        if op and op[0].startswith('('):  # predicated
            op = op[1:]
        if not op:
            continue
        kind = op[0].split('.')[0]
        if kind in ('send', 'sendc', 'sends', 'sendsc'):
            destination = next(field for field in op[1:] if '|' not in field)
            hint = 'load_block2d' in line and destination.split(':')[0] == 'null' and ' rd:0;' in line
            counts['hint' if hint else op[0]] += 1
        elif kind in ('dpas', 'dpasw', 'sync'):
            counts[op[0] if kind != 'sync' else 'sync.bar' if op[0] == 'sync.bar' else 'sync'] += 1
    del counts['sync']  # dependency tokens vary with register allocation
    return counts


def check_hints(sections: dict[str, bytes], names: tuple[str, ...] = tuple(HINTS)) -> None:
    for name in names:
        if name not in sections:
            raise ValueError(f'missing hint kernel: {name}')
        got = issue(disassemble(sections[name]))
        want = issue(disassemble(sections[CONTROLS[HINTS[name]]]))
        if want['hint'] or got.pop('hint', 0) != 1:
            raise ValueError(f'expected one block load to the null register: {name}')
        want.pop('hint', None)
        # Any register spill, retained panel, SLM access or barrier adds a send.
        if got != want or not got['dpas.8x8']:
            raise ValueError(f'hint changed other work: {name} {dict(got)} != {dict(want)}')


def sends(asm: str) -> Counter[str]:
    """Every send by its message name, so a spill or a new access kind shows as a new name."""
    counts: Counter[str] = Counter()
    for line in asm.splitlines():
        op = line.split('//')[0].split()
        if op and op[0].startswith('('):  # predicated
            op = op[1:]
        if op and op[0].split('.')[0] in ('send', 'sendc', 'sends', 'sendsc'):
            comment = line.partition('//')[2]
            name = re.sub(r'\[[^\]]*\]', '', comment.rpartition(';')[2].strip()).removesuffix('.flat')
            counts[name or '?'] += 1
    return counts


def check_checkpoint(sections: dict[str, bytes], ahead: tuple[int, ...]) -> None:
    """No new send kinds, the DPAS and SLM work of the control per pass, and the hint loads that were asked for.

    The zebin carries no scratch buffer (check() refuses one), and a spill to scratch would be a send kind
    the control does not issue. The extra stores of the negative control are the accumulator rejoining, so only
    the kinds are bound there, not the counts.
    """
    control = sends(disassemble(sections[CONTROLS[0]]))
    control_dpas = issue(disassemble(sections[CONTROLS[0]]))['dpas.8x8']
    allowed = set(control) | {'load.ugm.d32.a64', 'load_block2d.ugm.d32.a64.uc.ca'}
    for name, (copies, a) in checkpoint_kernels(ahead).items():
        if name not in sections:
            raise ValueError(f'missing checkpoint kernel: {name}')
        asm = disassemble(sections[name])
        got = sends(asm)
        extra = set(got) - allowed
        if extra:
            raise ValueError(f'new send kinds in {name}: {sorted(extra)}')
        if issue(asm)['dpas.8x8'] != copies * control_dpas:
            raise ValueError(f'unexpected DPAS count in {name}')
        if got['store.slm.d64x64t.a32'] != copies * control['store.slm.d64x64t.a32']:
            raise ValueError(f'unexpected SLM stores in {name}')
        if got['load_block2d.ugm.d32.a64.uc.ca'] != (copies if a else 0):
            raise ValueError(f'unexpected hint loads in {name}')
        if 'Prefix' in name and got['store_block2d.ugm.d32.a64'] != 16:
            raise ValueError(f'prefix stores more than its accumulator: {name}')
    if any(a for a in ahead):
        want = sends(disassemble(sections[KV_CONTROL]))
        for name, a in KV_HINTS.items():
            got = sends(disassemble(sections[name]))
            want_hint = Counter(want)
            want_hint['load_block2d.ugm.d32.a64.uc.ca'] += 1
            if got != want_hint:
                raise ValueError(f'K/V hint changed other work: {name} {dict(got)} != {dict(want_hint)}')


def check(data: bytes, extra: frozenset[str] = frozenset()) -> dict[str, bytes]:
    seen = set()
    sections = {}
    # oneAPI 2026.2 embeds more than one uncompressed zebin in this library.
    for match in re.finditer(b'\x7fELF', data):
        image = ELFFile(io.BytesIO(data[match.start():]))
        info = image.get_section_by_name('.ze_info')
        if not info:
            continue
        if b'per_thread_memory_buffers' in info.data():
            raise ValueError('a kernel declares per-thread scratch memory (a register spill)')
        for section in image.iter_sections():
            name = section.name
            if name in HINTS or name in CONTROLS or name in extra or name == KV_CONTROL:
                if name in sections:
                    raise ValueError(f'duplicate kernel: {name}')
                sections[name] = section.data()
            if name not in EXPECTED:
                continue
            if name in seen:
                raise ValueError(f'duplicate kernel: {name}')
            code = section.data()
            digest = hashlib.sha256(code).hexdigest()
            if digest != EXPECTED[name]:
                raise ValueError(f'changed kernel: {name} ({len(code)} bytes, sha256 {digest})')
            seen.add(name)
    missing = EXPECTED.keys() - seen
    if missing:
        raise ValueError('missing kernels: ' + ', '.join(sorted(missing)))
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--hints', action='store_true', help='also audit the weight hint variants with iga64')
    parser.add_argument('--checkpoint', action='store_true',
                        help='also audit the checkpointed down kernels (and the hinted K/V kernels with --hints)')
    args = parser.parse_args()
    ahead = (0, 2, 4, 6) if args.hints else (0,)
    try:
        wanted = frozenset(checkpoint_kernels(ahead)) | (frozenset(KV_HINTS) if args.hints else frozenset())
        sections = check(args.library.read_bytes(), wanted if args.checkpoint else frozenset())
        if args.hints:
            check_hints(sections)
        if args.checkpoint:
            check_checkpoint(sections, ahead)
    except (OSError, ELFError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f'{len(EXPECTED)} G31 kernel sections match the measured device text')
    if args.hints:
        print(f'{len(HINTS)} hint kernels add one null-destination block load and no other send, DPAS or barrier')
    if args.checkpoint:
        print(f'{len(checkpoint_kernels(ahead))} checkpoint kernels issue no send kind the control does not, '
              'and no scratch buffer is declared')


if __name__ == '__main__':
    main()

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


def check(data: bytes) -> dict[str, bytes]:
    seen = set()
    sections = {}
    # oneAPI 2026.2 embeds more than one uncompressed zebin in this library.
    for match in re.finditer(b'\x7fELF', data):
        image = ELFFile(io.BytesIO(data[match.start():]))
        if not image.get_section_by_name('.ze_info'):
            continue
        for section in image.iter_sections():
            name = section.name
            if name in HINTS or name in CONTROLS:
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
    args = parser.parse_args()
    try:
        sections = check(args.library.read_bytes())
        if args.hints:
            check_hints(sections)
    except (OSError, ELFError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f'{len(EXPECTED)} G31 kernel sections match the measured device text')
    if args.hints:
        print(f'{len(HINTS)} hint kernels add one null-destination block load and no other send, DPAS or barrier')


if __name__ == '__main__':
    main()

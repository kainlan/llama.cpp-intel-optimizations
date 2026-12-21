"""Check the offline Glimmer G31 fixture without loading the DSO or initializing SYCL."""

import argparse
import hashlib
import io
import re
from pathlib import Path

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


def check(data: bytes) -> None:
    seen = set()
    # oneAPI 2026.2 embeds more than one uncompressed zebin in this library.
    for match in re.finditer(b'\x7fELF', data):
        image = ELFFile(io.BytesIO(data[match.start():]))
        if not image.get_section_by_name('.ze_info'):
            continue
        for section in image.iter_sections():
            name = section.name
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    args = parser.parse_args()
    try:
        check(args.library.read_bytes())
    except (OSError, ELFError, ValueError) as exc:
        parser.error(str(exc))
    print(f'{len(EXPECTED)} G31 kernel sections match the measured device text')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Reject a spilling or scratch-using GPU kernel in a built binary.

usage: check-spill.py <binary> <kernel-name-regex> [--expect-spill]

Walks every uncompressed embedded GPU ELF image (the same scan as check-isa.py), reads its .ze_info
and prints, for each kernel whose mangled name matches, the GRF count and any per_thread_memory_buffers
entry (scratch space the compiler needed for spills or private memory). Exit 0 only when at least one
kernel matched and none of the matches uses scratch; --expect-spill inverts the second half and is the
positive control: run it on a kernel that is known to spill, or the check proves nothing.
Requires pyelftools.
"""
import io
import re
import sys

from elftools.elf.elffile import ELFFile


def kernels(data):
    for m in re.finditer(b"\x7fELF", data):
        try:
            img = ELFFile(io.BytesIO(data[m.start():]))
        except Exception:
            continue
        zi = img.get_section_by_name(".ze_info")
        if zi is None:
            continue
        text = zi.data().decode("latin1")
        for blk in re.split(r"\n  - name:\s+", text)[1:]:
            yield blk.split("\n", 1)[0].strip(), blk


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    expect_spill = "--expect-spill" in sys.argv
    data = open(args[0], "rb").read()
    pattern = re.compile(args[1])
    matched = 0
    scratch = 0
    for name, blk in kernels(data):
        if not pattern.search(name):
            continue
        matched += 1
        grf = re.search(r"grf_count:\s+(\d+)", blk)
        buffers = re.findall(r"per_thread_memory_buffers:(?:.*\n)+?(?=\S|\Z)", blk)
        used = "per_thread_memory_buffers" in blk
        size = re.findall(r"size:\s+(\d+)", blk.split("per_thread_memory_buffers", 1)[1]) if used else []
        print(f"{name[:90]}: grf_count={grf.group(1) if grf else '?'} scratch={'YES ' + ','.join(size) if used else 'none'}")
        scratch += used
    if not matched:
        print("no kernel matched")
        return 2
    ok = scratch > 0 if expect_spill else scratch == 0
    print("check-spill " + ("OK" if ok else "FAIL"))
    return 0 if ok else 1


sys.exit(main())

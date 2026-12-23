#!/usr/bin/env python3
"""Instruction mix of the int8 FFN kernels in libint8ffn.so (device text, no GPU needed).

usage: check-int8-isa.py <libint8ffn.so> [--dump <kernel-substring> <out.asm>]

Reads every uncompressed embedded GPU ELF image (as check-isa.py does), disassembles each
glimmer_int8::Gemm text section with iga64 and prints, for the whole kernel, the counts of DPAS, send
(by message), ALU, mad, sync and other instructions, plus the same counts inside the innermost hot loop
(the largest basic loop body between two backward jumps). Exit 0 when no Gemm kernel carries a scratch
access (spill) and every hot loop holds the int8 DPAS count of its mode (HOT_LOOP_DPAS: 8 chained dpas per 16x8 tile, 2x2 tiles per
thread in the 16-row shape, 4x2 in the wide shape, per K256 block); use check-spill.py for grf_count.
Requires pyelftools and iga64 (oneAPI).
"""
import io
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile

# int8 dpas of the hot loop per mode (see int8-ffn.hpp): 64 per K256 block in the wide (32-row) shape, 32 in the
# 16-row shape. The loop body is two blocks for the arms with one block per barrier pair and for reg, the super-step
# for the ring arms: x2 two blocks, x4 four.
HOT_LOOP_DPAS = {
    0: 128,  # 32r-early
    1: 64,   # reg (16 rows)
    2: 128,  # neg (32r-early)
    3: 128,  # feed-32r
    4: 128,  # feed-32r-nobar
    5: 128,  # 32r-x2
    6: 256,  # 32r-x4
    7: 64,   # 16r-x2
}


def expected_dpas(name):
    m = re.search(r"GemmILi(\d+)E", name)
    return HOT_LOOP_DPAS[int(m.group(1))] if m else None


def sections(data):
    found = {}
    for m in re.finditer(b"\x7fELF", data):
        try:
            image = ELFFile(io.BytesIO(data[m.start():]))
        except Exception:
            continue
        for s in image.iter_sections():
            if s.name.startswith(".text._ZTSN12glimmer_int8"):
                found.setdefault(s.name, s.data())
    return found


def disassemble(code):
    with TemporaryDirectory() as d:
        p = Path(d) / "k.bin"
        p.write_bytes(code)
        return subprocess.run(["iga64", "-d", "-p=xe2", str(p)], check=True, capture_output=True, text=True).stdout


def opname(line):
    body = line.split("//")[0].split()
    if body and body[0].startswith("("):
        body = body[1:]
    return body[0] if body else None


def mix(asm):
    counts = Counter()
    for line in asm.splitlines():
        op = opname(line)
        if not op or not re.match(r"[a-z]", op):
            continue
        kind = op.split(".")[0]
        if kind in ("send", "sendc", "sends", "sendsc"):
            comment = line.partition("//")[2]
            name = re.sub(r"\[[^\]]*\]", "", comment.rpartition(";")[2].strip()).removesuffix(".flat")
            counts["send:" + (name or "?")] += 1
        elif kind == "dpas":
            counts["dpas"] += 1
        elif kind in ("mad", "mac", "mul", "add", "mov", "and", "or", "xor", "shr", "shl", "asr", "sel", "cmp", "math",
                      "bfn", "addc", "mach", "line", "frc", "rndd", "rnde", "rndu", "rndz"):
            counts["alu:" + kind] += 1
        elif kind == "sync":
            counts["sync"] += 1
        elif kind in ("jmpi", "brd", "brc", "goto", "join", "while", "break", "call", "ret", "halt", "if", "else", "endif"):
            counts["flow"] += 1
        else:
            counts["other:" + kind] += 1
    return counts


def hot_loop(asm):
    """The longest backward-jump body: label -> brd/jmpi back to it."""
    lines = asm.splitlines()
    labels = {}
    for i, line in enumerate(lines):
        m = re.match(r"\s*(L\d+):", line)
        if m:
            labels[m.group(1)] = i
    best = (0, 0, 0)
    for i, line in enumerate(lines):
        m = re.search(r"(?:jmpi|brd|brc)[^L]*\b(L\d+)", line)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            span = i - labels[m.group(1)]
            if span > best[0]:
                best = (span, labels[m.group(1)], i)
    return "\n".join(lines[best[1]:best[2] + 1])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = Path(args[0]).read_bytes()
    dump = None
    if "--dump" in sys.argv:
        k = sys.argv.index("--dump")
        dump = (sys.argv[k + 1], sys.argv[k + 2])
    ok = True
    for name, code in sorted(sections(data).items()):
        if "Gemm" not in name:
            continue
        asm = disassemble(code)
        if dump and dump[0] in name:
            Path(dump[1]).write_text(asm)
        whole, loop = mix(asm), mix(hot_loop(asm))
        print(f"== {name}")
        for label, c in (("kernel", whole), ("hot loop", loop)):
            alu = sum(v for k, v in c.items() if k.startswith("alu:"))
            sends = sum(v for k, v in c.items() if k.startswith("send:"))
            print(f"  {label}: dpas={c['dpas']} alu={alu} send={sends} sync={c['sync']} flow={c['flow']} "
                  f"other={sum(v for k, v in c.items() if k.startswith('other:'))}")
            for k, v in sorted(c.items()):
                if k.startswith(("send:", "alu:mad", "alu:mov", "alu:mul", "alu:add", "other:")):
                    print(f"     {k}: {v}")
        # a spill is a load/store on the scratch surface: the message name ends in ".ss"
        spills = sum(v for k, v in whole.items() if k.startswith("send:") and k.endswith(".ss"))
        print(f"  scratch (spill) messages: {spills}")
        if spills:
            ok = False
        want = expected_dpas(name)
        if loop["dpas"] != want:
            print(f"  hot loop dpas {loop['dpas']} != {want}")
            ok = False
    print("check-int8-isa " + ("OK" if ok else "FAIL (scratch access or dpas count)"))
    return 0 if ok else 1


sys.exit(main())

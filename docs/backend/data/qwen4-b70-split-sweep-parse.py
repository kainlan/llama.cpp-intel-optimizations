#!/usr/bin/env python3
"""Join the [MOE-Q8-SPLIT] lines of one GGML_SYCL_MOE_Q8_SPLIT_PCT run with the
[MOE-EXEC-TRACE] index lines (graph_seq -> ubatch) into one row per layer-batch.

  python3 -B qwen4-b70-split-sweep-parse.py LOG --pcts 50,67,80 --layers 26-38 --batches 12
  python3 -B qwen4-b70-split-sweep-parse.py --self-test

Output (stdout, tab separated): layer batch ubatch graph_seq tokens pct gpu_experts gpu_rows rows.
Refuses (exit 1, reason on stderr): a malformed or duplicate line, a pct that is not
list[(layer + batch) % n], admission and executor disagreeing below 512 tokens, a
layer-batch missing from --layers x --batches, and a split line with no index line.
"""
import argparse, re, sys, tempfile, os

SPLIT = re.compile(r"\[MOE-Q8-SPLIT\] (?!%)(?P<kv>(?:\w+=\d+ ?)+)\s*$")
SPLIT_HEAD = re.compile(r"\[MOE-Q8-SPLIT\] layer=")
INDEX = re.compile(r"\[MOE-EXEC-TRACE\] index dev=(-?\d+) graph_seq=(\d+) ubatch=(\d+) layer=(-?\d+)")
KEYS = ("layer", "batch", "graph_seq", "tokens", "pct", "adm_experts", "adm_gpu_rows", "gpu_experts", "gpu_rows", "rows")


def parse(lines, pcts, layers, batches):
    rows, index, seen = [], {}, set()
    for n, line in enumerate(lines, 1):
        m = INDEX.search(line)
        if m:
            index[(int(m.group(4)), int(m.group(2)))] = int(m.group(3))
            continue
        if not SPLIT_HEAD.search(line):
            continue
        m = SPLIT.search(line)
        if not m:
            raise ValueError(f"line {n}: malformed [MOE-Q8-SPLIT] line")
        kv = dict(p.split("=") for p in m.group("kv").split())
        if tuple(kv) != KEYS:
            raise ValueError(f"line {n}: fields {list(kv)} are not {list(KEYS)}")
        r = {k: int(v) for k, v in kv.items()}
        key = (r["layer"], r["batch"])
        if key in seen:
            raise ValueError(f"line {n}: duplicate layer-batch {key}")
        seen.add(key)
        want = pcts[(r["layer"] + r["batch"]) % len(pcts)]
        if r["pct"] != want:
            raise ValueError(f"line {n}: layer {key[0]} batch {key[1]} has pct {r['pct']}, rotation says {want}")
        if r["tokens"] < 512 and (r["adm_experts"], r["adm_gpu_rows"]) != (r["gpu_experts"], r["gpu_rows"]):
            raise ValueError(f"line {n}: admission {r['adm_experts']}/{r['adm_gpu_rows']} "
                             f"!= executor {r['gpu_experts']}/{r['gpu_rows']} at {r['tokens']} tokens")
        rows.append(r)
    for r in rows:
        k = (r["layer"], r["graph_seq"])
        if k not in index:
            raise ValueError(f"layer {r['layer']} graph_seq {r['graph_seq']}: no [MOE-EXEC-TRACE] index line (run with EXEC_TRACE>=1)")
        r["ubatch"] = index[k]
    missing = [(l, b) for l in layers for b in batches if (l, b) not in seen]
    if missing:
        raise ValueError(f"{len(missing)} layer-batches have no split line, first {missing[:5]}")
    return rows


def render(rows):
    cols = ("layer", "batch", "ubatch", "graph_seq", "tokens", "pct", "gpu_experts", "gpu_rows", "rows")
    out = ["\t".join(cols)]
    for r in sorted(rows, key=lambda r: (r["batch"], r["layer"])):
        out.append("\t".join(str(r[c]) for c in cols))
    return "\n".join(out) + "\n"


def span(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


GOOD = ("[MOE-EXEC-TRACE] index dev=0 graph_seq=77 ubatch=3 layer=30 prepare=1 layers=1\n"
        "[MOE-Q8-SPLIT] layer=30 batch=4 graph_seq=77 tokens=128 pct=67 adm_experts=26 adm_gpu_rows=688 "
        "gpu_experts=26 gpu_rows=688 rows=1024\n")


def self_test():
    p = [50, 67, 80]
    ok = parse(["12:00:01 " + GOOD.splitlines()[0], GOOD.splitlines()[1]], p, [30], [4])
    assert len(ok) == 1 and ok[0]["ubatch"] == 3 and "\t3\t77\t" in render(ok)
    bad = {
        "duplicate": GOOD + GOOD.splitlines()[1] + "\n",
        "wrong pct": GOOD.replace("pct=67", "pct=80"),
        "adm vs exec": GOOD.replace("adm_gpu_rows=688", "adm_gpu_rows=600"),
        "truncated": GOOD.replace(" rows=1024", ""),
        "no index": GOOD.splitlines()[1] + "\n",
        "placeholder": GOOD.replace("layer=30 batch=4", "layer=%d batch=%llu"),
    }
    for name, text in bad.items():
        try:
            parse(text.splitlines(), p, [30], [4])
        except ValueError:
            continue
        raise AssertionError(f"accepted: {name}")
    try:
        parse(GOOD.splitlines(), p, [30, 31], [4])
        raise AssertionError("accepted a missing layer-batch")
    except ValueError:
        pass
    # 512 tokens: admission is not computed, so adm fields differ freely.
    g512 = GOOD.replace("tokens=128", "tokens=512").replace("adm_gpu_rows=688", "adm_gpu_rows=0")
    assert parse(g512.splitlines(), p, [30], [4])
    print("self-test OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    ap.add_argument("--pcts")
    ap.add_argument("--layers")
    ap.add_argument("--batches", type=int)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.log and a.pcts and a.layers and a.batches):
        ap.error("LOG, --pcts, --layers and --batches are required")
    try:
        with open(a.log, errors="replace") as f:
            rows = parse(f, [int(x) for x in a.pcts.split(",")], span(a.layers), range(a.batches))
    except ValueError as e:
        print("refused:", e, file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(render(rows))


if __name__ == "__main__":
    main()

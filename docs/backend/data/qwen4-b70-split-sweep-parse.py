#!/usr/bin/env python3
"""Join the [MOE-Q8-SPLIT] lines of one GGML_SYCL_MOE_Q8_SPLIT_PCT run with the
[MOE-EXEC-TRACE] index lines (graph_seq -> ubatch) into one row per layer-batch.

  python3 -B qwen4-b70-split-sweep-parse.py LOG --pcts 50,67,80 --layers 26-38 --batches 12
  python3 -B qwen4-b70-split-sweep-parse.py --self-test

Output (stdout, tab separated): layer batch ubatch graph_seq tokens pct gpu_experts gpu_rows rows wall_ms.
`ubatch` counts the prompt micro-batches that have split lines, from 0. `wall_ms` is the time from the layer's index
line to the next layer's, by the log's own time stamps, or - for a micro-batch's last indexed layer. On the run
q4r-ple-8d264ae8b0/ple-replay it is within 0.43 ms of the gate-to-gate wall of the level-5 trace on all 48 host-backed
layer-batches (median difference 0.0003 ms).
Refuses (exit 1, reason on stderr): a malformed or duplicate line, a pct that is not
list[(layer + batch) % n], admission and executor disagreeing below 512 tokens, a
layer-batch missing from --layers x --batches, two batches in one micro-batch (unless --split-ordinal), impossible row
counts, a wall that is not positive, and a split line with no index line or no time stamps.
"""
import argparse, re, sys, tempfile, os

SPLIT = re.compile(r"\[MOE-Q8-SPLIT\] (?!%)(?P<kv>(?:\w+=\d+ ?)+)\s*$")
SPLIT_HEAD = re.compile(r"\[MOE-Q8-SPLIT\] layer=")
INDEX = re.compile(r"^(?:(\d+)\.(\d+)\.(\d+)\.(\d+) \S+ )?\[MOE-EXEC-TRACE\] index dev=(-?\d+) graph_seq=(\d+) ubatch=(\d+) layer=(-?\d+)")
KEYS = ("layer", "batch", "graph_seq", "tokens", "pct", "adm_experts", "adm_gpu_rows", "gpu_experts", "gpu_rows", "rows")


def parse(lines, pcts, layers, batches, split_ordinal=False):
    rows, index, order = [], {}, []
    for n, line in enumerate(lines, 1):
        m = INDEX.search(line)
        if m:
            t = None
            if m.group(1) is not None:
                t = int(m.group(1)) * 60000 + int(m.group(2)) * 1000 + int(m.group(3)) + int(m.group(4)) / 1000
            index[(int(m.group(8)), int(m.group(6)))] = (int(m.group(7)), len(order))
            order.append((int(m.group(7)), t))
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
        want = pcts[(r["layer"] + r["batch"]) % len(pcts)]
        if r["pct"] != want:
            raise ValueError(f"line {n}: layer {key[0]} batch {key[1]} has pct {r['pct']}, rotation says {want}")
        if r["tokens"] < 512 and (r["adm_experts"], r["adm_gpu_rows"]) != (r["gpu_experts"], r["gpu_rows"]):
            raise ValueError(f"line {n}: admission {r['adm_experts']}/{r['adm_gpu_rows']} "
                             f"!= executor {r['gpu_experts']}/{r['gpu_rows']} at {r['tokens']} tokens")
        if not (0 < r["gpu_experts"] and 0 < r["gpu_rows"] <= r["rows"]):
            raise ValueError(f"line {n}: {r['gpu_experts']} experts and {r['gpu_rows']} GPU rows of {r['rows']}")
        rows.append(r)
    for r in rows:
        k = (r["layer"], r["graph_seq"])
        if k not in index:
            raise ValueError(f"layer {r['layer']} graph_seq {r['graph_seq']}: no [MOE-EXEC-TRACE] index line (run with EXEC_TRACE>=1)")
        r["ubatch"], at = index[k]
        r["wall_ms"] = "-"  # the micro-batch's last indexed layer has no end
        if at + 1 < len(order) and order[at + 1][0] == r["ubatch"]:
            if order[at + 1][1] is None or order[at][1] is None:
                raise ValueError(f"layer {r['layer']} graph_seq {r['graph_seq']}: no time stamp for its wall")
            r["wall_ms"] = round(order[at + 1][1] - order[at][1], 3)
            if r["wall_ms"] <= 0:
                raise ValueError(f"layer {r['layer']} graph_seq {r['graph_seq']}: wall {r['wall_ms']} ms, the log is out of order")
    batch_of = {}
    for r in rows:
        if not split_ordinal and batch_of.setdefault(r["ubatch"], r["batch"]) != r["batch"]:
            raise ValueError(f"micro-batch {r['ubatch']} has batches {batch_of[r['ubatch']]} and {r['batch']}: the build "
                             "counts scheduler splits (before 1018ee09a0; --split-ordinal accepts it)")
    rank = {u: i for i, u in enumerate(sorted({r["ubatch"] for r in rows}))}
    seen = set()
    for r in rows:
        r["ubatch"] = rank[r["ubatch"]]
        key = (r["layer"], r["ubatch"])
        if key in seen:
            raise ValueError(f"duplicate layer-batch {key}")
        seen.add(key)
    missing = [(l, b) for l in layers for b in batches if (l, b) not in seen]
    if missing:
        raise ValueError(f"{len(missing)} layer-batches have no split line, first {missing[:5]}")
    return rows


def render(rows):
    cols = ("layer", "batch", "ubatch", "graph_seq", "tokens", "pct", "gpu_experts", "gpu_rows", "rows", "wall_ms")
    out = ["\t".join(cols)]
    for r in sorted(rows, key=lambda r: (r["ubatch"], r["layer"])):
        out.append("\t".join(str(r[c]) for c in cols))
    return "\n".join(out) + "\n"


def span(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


GOOD = ("1.02.003.500 I [MOE-EXEC-TRACE] index dev=0 graph_seq=77 ubatch=3 layer=30 prepare=1 layers=1\n"
        "[MOE-Q8-SPLIT] layer=30 batch=4 graph_seq=77 tokens=128 pct=67 adm_experts=26 adm_gpu_rows=688 "
        "gpu_experts=26 gpu_rows=688 rows=1024\n"
        "1.02.043.750 I [MOE-EXEC-TRACE] index dev=0 graph_seq=78 ubatch=3 layer=31 prepare=0 layers=1\n")


def self_test():
    p = [50, 67, 80]
    ok = parse(GOOD.splitlines(), p, [30], [0])
    assert len(ok) == 1 and ok[0]["ubatch"] == 0 and ok[0]["wall_ms"] == 40.25 and "\t4\t0\t77\t" in render(ok)
    for last in ("\n".join(GOOD.splitlines()[:2]), GOOD.replace("graph_seq=78 ubatch=3", "graph_seq=78 ubatch=4")):
        assert parse(last.splitlines(), p, [30], [0])[0]["wall_ms"] == "-"
    bad = {
        "duplicate": GOOD + GOOD.splitlines()[1] + "\n",
        "wrong pct": GOOD.replace("pct=67", "pct=80"),
        "adm vs exec": GOOD.replace("adm_gpu_rows=688", "adm_gpu_rows=600"),
        "truncated": GOOD.replace(" rows=1024", ""),
        "no index": GOOD.splitlines()[1] + "\n",
        "no time stamp": GOOD.replace("1.02.043.750 I ", ""),
        "cut rows": GOOD.replace(" rows=1024", " rows=10"),
        "log backwards": GOOD.replace("1.02.043.750", "1.01.043.750"),
        "placeholder": GOOD.replace("layer=30 batch=4", "layer=%d batch=%llu"),
    }
    for name, text in bad.items():
        try:
            parse(text.splitlines(), p, [30], [0])
        except ValueError:
            continue
        raise AssertionError(f"accepted: {name}")
    try:
        parse(GOOD.splitlines(), p, [30, 31], [0])
        raise AssertionError("accepted a missing layer-batch")
    except ValueError:
        pass
    # Two layers of one micro-batch, the second from the next scheduler split: one batch, or a build that counts splits.
    two = GOOD.replace(" layer=31 prepare=0", " layer=31 prepare=1") + GOOD.splitlines()[1].replace(
        "layer=30 batch=4 graph_seq=77", "layer=31 batch=4 graph_seq=78").replace("pct=67", "pct=80") + "\n"
    assert len(parse(two.splitlines(), p, [30, 31], [0])) == 2
    splits = two.replace("layer=31 batch=4 graph_seq=78 tokens=128 pct=80", "layer=31 batch=6 graph_seq=78 tokens=128 pct=67")
    assert len(parse(splits.splitlines(), p, [30, 31], [0], split_ordinal=True)) == 2
    try:
        parse(splits.splitlines(), p, [30, 31], [0])
        raise AssertionError("accepted two batches in one micro-batch")
    except ValueError:
        pass
    # 512 tokens: admission is not computed, so adm fields differ freely.
    g512 = GOOD.replace("tokens=128", "tokens=512").replace("adm_gpu_rows=688", "adm_gpu_rows=0")
    assert parse(g512.splitlines(), p, [30], [0])
    print("self-test OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    ap.add_argument("--pcts")
    ap.add_argument("--layers")
    ap.add_argument("--batches", type=int)
    ap.add_argument("--split-ordinal", action="store_true", help="the build counted scheduler splits as batches")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.log and a.pcts and a.layers and a.batches):
        ap.error("LOG, --pcts, --layers and --batches are required")
    try:
        with open(a.log, errors="replace") as f:
            rows = parse(f, [int(x) for x in a.pcts.split(",")], span(a.layers), range(a.batches),
                         a.split_ordinal)
    except ValueError as e:
        print("refused:", e, file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(render(rows))


if __name__ == "__main__":
    main()

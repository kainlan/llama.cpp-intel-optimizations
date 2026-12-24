#!/usr/bin/env python3
"""Compare the token quality of two KV cache types from llama-perplexity logits files.

Sub-commands (the run order is in scripts/kv-type-quality-run.sh):

  corpus   build the deterministic corpus and the planted-code list from tracked docs
  extract  reduce one --save-all-logits file to per-token NLL, top-1 and KL against a reference arm
  compare  paired NLL increase of each arm over the reference, with a block bootstrap bound

A target's log-probability is read from the file, which floors every log-probability 16 nats below the
largest one. A floored target therefore under-states NLL. compare() corrects for this with the exact
perplexity that llama-perplexity prints (--exact-ref / --exact-arm): the upper bound grows by however much
the exact increase exceeds the file's increase.

The bootstrap resamples blocks of consecutive tokens, because neighbouring tokens of one document share
their difficulty and their history. Resampling single tokens would give a bound that is too narrow.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys

import numpy as np

BOOT = 10000
SEED = 1234
BLOCKS = (256, 1024)


class Refused(Exception):
    pass


class Logits:
    """One --save-all-logits file: header, tokens, then one record per scored token."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        head = self.f.read(20)
        if len(head) != 20 or head[:8] != b"_logits_":
            raise Refused(f"{path}: not a llama-perplexity logits file")
        self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<iii", head[8:])
        if self.n_ctx < 4 or self.n_vocab < 1 or self.n_chunk < 1:
            raise Refused(f"{path}: bad header")
        self.per_chunk = self.n_ctx - 1 - self.n_ctx // 2
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        expect = 20 + 4 * self.n_chunk * self.n_ctx + 2 * self.nv * self.n_chunk * self.per_chunk
        size = os.path.getsize(path)
        if size != expect:
            raise Refused(f"{path}: {size} bytes, expected {expect} (truncated or unfinished run)")
        self.tokens = np.frombuffer(self.f.read(4 * self.n_chunk * self.n_ctx), dtype="<i4")

    def records(self):
        """Yields (log-probabilities over the vocabulary, the stored floor) per scored token."""
        for _ in range(self.n_chunk * self.per_chunk):
            rec = np.frombuffer(self.f.read(2 * self.nv), dtype="<u2")
            scale, low = np.frombuffer(rec[:4].tobytes(), dtype="<f4")
            yield float(scale) * rec[4:4 + self.n_vocab].astype(np.float64) + float(low), float(low)


def targets(tokens, n_ctx, per_chunk):
    """Position in the token stream of every scored target."""
    first = n_ctx // 2 + 1
    return (np.arange(tokens.size // n_ctx)[:, None] * n_ctx + first + np.arange(per_chunk)[None, :]).ravel()


def extract(path, ref_path):
    arm, ref = Logits(path), Logits(ref_path)
    shape = (arm.n_ctx, arm.n_vocab, arm.n_chunk)
    if shape != (ref.n_ctx, ref.n_vocab, ref.n_chunk) or not np.array_equal(arm.tokens, ref.tokens):
        raise Refused(f"{path}: header or tokens differ from {ref_path}")
    want = arm.tokens[targets(arm.tokens, arm.n_ctx, arm.per_chunk)]
    n = want.size
    nll, kl = np.empty(n), np.empty(n)
    top1 = np.empty(n, dtype=np.int32)
    capped = 0
    for i, ((lp, low), (rp, _)) in enumerate(zip(arm.records(), ref.records())):
        nll[i] = -lp[want[i]]
        top1[i] = int(np.argmax(lp))
        capped += lp[want[i]] <= low
        p, q = np.exp(rp), np.exp(lp)
        sp, sq = p.sum(), q.sum()
        kl[i] = np.sum(p / sp * ((rp - math.log(sp)) - (lp - math.log(sq))))
    return {"nll": nll, "kl": kl, "top1": top1, "capped": int(capped), "tokens": arm.tokens, "n_ctx": arm.n_ctx,
            "n_chunk": arm.n_chunk}


def paired_bound(delta, groupings):
    """One-sided 95% upper bound of the mean of delta. Each grouping assigns a resampling unit to every
    element; the widest of the bounds decides."""
    upper = -math.inf
    for group in groupings:
        _, inv = np.unique(group, return_inverse=True)
        sums = np.bincount(inv, weights=delta)
        counts = np.bincount(inv)
        pick = np.random.default_rng(SEED).integers(0, sums.size, size=(BOOT, sums.size))
        means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
        upper = max(upper, float(np.quantile(means, 0.95)))
    return {"mean": float(delta.mean()), "upper95": upper}


def code_hits(tokens, n_ctx, digit_ids, codes):
    """(chunk, start) of every planted code in the token stream."""
    if len(digit_ids) != 10 or len(set(digit_ids)) != 10:
        raise Refused("digit ids must be ten distinct tokens, one per digit")
    digit = {t: str(d) for d, t in enumerate(digit_ids)}
    wanted = set(codes)
    hits = []
    for chunk in range(tokens.size // n_ctx):
        text = "".join(digit.get(int(t), " ") for t in tokens[chunk * n_ctx:(chunk + 1) * n_ctx])
        for m in re.finditer(r"\d+", text):
            if m.group() in wanted:
                hits.append((chunk, m.start(), m.group()))
    return hits


def compare(ref, arm, digit_ids, codes, min_tokens=20000, bar=0.01, min_recall_items=0, exact_delta=None):
    if ref["n_ctx"] != arm["n_ctx"] or not np.array_equal(ref["tokens"], arm["tokens"]):
        raise Refused("arms were run over different tokens")
    n_ctx = int(ref["n_ctx"])
    per_chunk = n_ctx - 1 - n_ctx // 2
    keep = np.ones(ref["nll"].size, dtype=bool)
    items = ref_hits = arm_hits = 0
    seen = set()
    for chunk, start, code in code_hits(ref["tokens"], n_ctx, digit_ids, codes) if codes else []:
        rec = start - n_ctx // 2 - 1
        span = range(max(rec, 0), min(rec + len(code), per_chunk))
        keep[[chunk * per_chunk + i for i in span]] = False
        # a recall item is a repeat of a code, wholly inside the scored half
        if (chunk, code) in seen and rec >= 0 and len(span) == len(code):
            lo = chunk * per_chunk + rec
            want = ref["tokens"][chunk * n_ctx + start:chunk * n_ctx + start + len(code)]
            items += 1
            ref_hits += bool(np.array_equal(ref["top1"][lo:lo + len(code)], want))
            arm_hits += bool(np.array_equal(arm["top1"][lo:lo + len(code)], want))
        seen.add((chunk, code))

    delta_all = arm["nll"] - ref["nll"]
    delta = delta_all[keep]
    where = np.arange(ref["nll"].size)[keep]
    chunk, offset = where // per_chunk, where % per_chunk
    groupings = [chunk * per_chunk + offset // b for b in BLOCKS]
    if ref["n_chunk"] >= 8:
        groupings.append(chunk)
    res = paired_bound(delta, groupings)
    cap_bias = 0.0 if exact_delta is None else max(0.0, exact_delta - float(delta_all.mean()))
    res.update({
        "tokens": int(delta.size), "nll_ref": float(ref["nll"][keep].mean()), "nll_arm": float(arm["nll"][keep].mean()),
        "mean_kl": float(arm["kl"][keep].mean()), "cap_bias": cap_bias, "capped_ref": int(ref["capped"]),
        "capped_arm": int(arm["capped"]), "recall_items": items, "recall_ref": ref_hits, "recall_arm": arm_hits,
    })
    res["upper95"] += cap_bias
    mean = res["mean"] + cap_bias
    if res["tokens"] < min_tokens or items < min_recall_items:
        verdict = "INCONCLUSIVE"
    elif mean > bar or arm_hits < ref_hits:
        verdict = "FAIL"
    elif items and 2 * ref_hits < items:
        verdict = "INCONCLUSIVE"  # the reference itself cannot recall, so the set says nothing
    elif res["upper95"] <= bar:
        verdict = "PASS"
    else:
        verdict = "NOT-SHOWN"
    res["verdict"] = verdict
    return res


def load(path):
    with np.load(path) as z:
        return {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}


def exact_ppl(log_path):
    with open(log_path, encoding="utf-8", errors="replace") as f:
        found = re.findall(r"Final estimate: PPL = ([0-9.]+)", f.read())
    if not found:
        raise Refused(f"{log_path}: no final perplexity, the run did not finish")
    return float(found[-1])


ADJ = "Amber Basalt Cobalt Dusty Ember Frosty Gilded Hollow Indigo Jade Kindred Lunar Mossy Nimble Ochre Pale Quiet Russet Silver Tawny".split()
NOUN = "Kestrel Lantern Meadow Harbor Falcon Thicket Quarry Beacon Willow Ferry Canyon Orchard Summit Delta Glacier Bramble Cairn Ridge Sparrow Atoll".split()


def build_corpus(docs, size=600_000, every=1600, distance=28_000):
    """Docs text of `size` characters with a fact at every `every` characters and, `distance` characters
    after each fact, a line that repeats it. Returns (text, codes)."""
    rng = random.Random(SEED)
    text = docs[:size]
    if len(text) < size:
        raise Refused(f"only {len(text)} characters of docs, need {size}")
    names = [f"Project {a} {n}" for a in ADJ for n in NOUN]
    rng.shuffle(names)
    inserts, codes = [], []
    at = 400
    while at + distance < size and names:
        name = names.pop()
        code = str(rng.randrange(10000, 100000))
        if code in codes or code in docs:
            continue
        codes.append(code)
        inserts.append((at, f"\nThe access code for {name} is {code}.\n"))
        inserts.append((at + distance + every // 2, f"\nReminder: the access code for {name} is {code}.\n"))
        at += every
    out, last = [], 0
    for pos, line in sorted(inserts):
        pos = text.find("\n", pos)
        if pos < 0:
            pos = len(text)
        out.append(text[last:pos])
        out.append(line)
        last = pos
    out.append(text[last:])
    return "".join(out), codes


def tracked_docs(commit, dirs=("docs/backend", "docs/design")):
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", *dirs], check=True,
                           capture_output=True, text=True).stdout.split("\n")
    parts = [subprocess.run(["git", "show", f"{commit}:{n}"], check=True, capture_output=True, text=True,
                            encoding="utf-8").stdout for n in sorted(names) if n.endswith(".md")]
    return "\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus")
    c.add_argument("--commit", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--codes", required=True)
    e = sub.add_parser("extract")
    e.add_argument("logits")
    e.add_argument("--ref", required=True, help="the reference arm's logits file")
    e.add_argument("--out", required=True)
    m = sub.add_parser("compare")
    m.add_argument("--ref", required=True)
    m.add_argument("--ref-log", required=True)
    m.add_argument("--arm", action="append", required=True, help="NAME=EXTRACTED.npz=LOG")
    m.add_argument("--codes", required=True)
    m.add_argument("--digit-ids", required=True, help="llama-tokenize --ids output of 0123456789")
    m.add_argument("--min-tokens", type=int, default=20000)
    m.add_argument("--min-recall-items", type=int, default=0)
    m.add_argument("--bar", type=float, default=0.01)
    args = ap.parse_args(argv)

    if args.cmd == "corpus":
        text, codes = build_corpus(tracked_docs(args.commit))
        data = text.encode("utf-8")
        with open(args.out, "wb") as f:
            f.write(data)
        with open(args.codes, "w", encoding="utf-8") as f:
            json.dump(codes, f)
        print(f"{args.out}: {len(data)} bytes, {len(codes)} codes, sha256 {hashlib.sha256(data).hexdigest()}")
    elif args.cmd == "extract":
        res = extract(args.logits, args.ref)
        with open(args.out, "wb") as f:
            np.savez_compressed(f, **res)
        print(f"{args.out}: {res['nll'].size} tokens, mean NLL {res['nll'].mean():.4f}, "
              f"{res['capped']} floored targets")
    else:
        ref = load(args.ref)
        ref_nll = math.log(exact_ppl(args.ref_log))
        with open(args.codes, encoding="utf-8") as f:
            codes = json.load(f)
        digit_ids = json.loads(args.digit_ids)
        for spec in args.arm:
            name, path, log = spec.split("=")
            exact_delta = math.log(exact_ppl(log)) - ref_nll
            res = compare(ref, load(path), digit_ids, codes, args.min_tokens, args.bar, args.min_recall_items,
                          exact_delta=exact_delta)
            print(json.dumps({"arm": name, **res}))


if __name__ == "__main__":
    try:
        main()
    except Refused as err:
        sys.exit(f"refused: {err}")

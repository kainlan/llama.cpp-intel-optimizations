#!/usr/bin/env python3
"""Fit the CPU/GPU split of the Qwen4 hybrid prompt layers from one GGML_SYCL_MOE_Q8_SPLIT_PCT run and price every
whole-expert boundary against the shipped 67% (llama.cpp-csxv, for llama.cpp-fpqc).

  python3 -I docs/backend/data/qwen4-b70-split-sweep-fit.py docs/backend/data/qwen4-b70-split-sweep.tsv

The TSV is the output of qwen4-b70-split-sweep-parse.py.

Model per layer-batch: wall = c + h * host_kv + max(a * cpu_rows, b * gpu_experts + g * gpu_rows), with c and h
separate for the 512-token micro-batches and the tail. Expert counts at other boundaries come from the route capture.
"""
import csv, struct, sys
from collections import Counter

import numpy as np

ROUTES = '/Apps/llama.cpp/.codescout/measurements/442z-layers-8a4954236b/serial/layers/prompt-routes.bin'


def load(path):
    rows = [{k: (float(v) if k == 'wall_ms' else int(v)) for k, v in r.items() if v != '-'}
            for r in csv.DictReader(open(path), delimiter='\t')]
    want = {(b, l) for b in range(4) for l in range(26, 39)}
    have = [(r['ubatch'], r['layer']) for r in rows]
    if len(have) != len(want) or set(have) != want:
        sys.exit(f'refused: {len(have)} rows for {len(set(have))} layer-batches, not layers 26-38 of 4 micro-batches once each')
    raw = open(ROUTES, 'rb').read()
    cnt = [[Counter() for _ in range(40)] for _ in range(4)]
    for i, ids in enumerate(struct.iter_unpack('<8i', raw)):
        pos, layer = divmod(i, 40)
        if layer != 39:
            cnt[pos // 512][layer].update(ids)
    counts = {(b, l): sorted(cnt[b][l].values(), reverse=True) for b in range(4) for l in range(26, 39)}
    return rows, counts


def prefix(counts, pct):
    rows, g, e = sum(counts), 0, 0
    while g < (rows * pct + 99) // 100:
        g += counts[e]
        e += 1
    return e, g


def design(rows, theta):
    a, b, g = theta
    return np.array([max(a * (r['rows'] - r['gpu_rows']), b * r['gpu_experts'] + g * r['gpu_rows']) for r in rows])


def linear(rows):
    X = np.zeros((len(rows), 4))
    for i, r in enumerate(rows):
        t = 0 if r['tokens'] == 512 else 2
        X[i, t] = 1
        X[i, t + 1] = (r['layer'] - 26) % 4 == 0
    return X


def fit(rows):
    """Grid over the three rates, least squares for the offsets, then a finer grid around the best."""
    y = np.array([r['wall_ms'] for r in rows])
    X = linear(rows)
    P = X @ np.linalg.pinv(X)
    best = None
    grids = [np.linspace(0.002, 0.03, 15), np.linspace(0, 0.5, 11), np.linspace(0, 0.012, 13)]
    for _ in range(4):
        for a in grids[0]:
            for b in grids[1]:
                for g in grids[2]:
                    d = y - design(rows, (a, b, g))
                    e = d - P @ d
                    s = float(e @ e)
                    if best is None or s < best[0]:
                        best = (s, (a, b, g))
        steps = [gr[1] - gr[0] for gr in grids]
        grids = [np.clip(np.linspace(t - s, t + s, 9), 0, None) for t, s in zip(best[1], steps)]
    theta = best[1]
    off = np.linalg.pinv(X) @ (y - design(rows, theta))
    return theta, off, (best[0] / max(1, len(rows) - 7)) ** 0.5


def price(counts, theta):
    """(gain in ms of the best whole-expert boundary over 67%, its percent of the rows)."""
    a, b, g = theta
    rows = sum(counts)
    cost = lambda e, r: max(a * (rows - r), b * e + g * r)
    base = cost(*prefix(counts, 67))
    best, at, r = base, prefix(counts, 67)[1], 0
    for e, c in enumerate(counts[:-1], 1):
        r += c
        if cost(e, r) < best:
            best, at = cost(e, r), r
    return base - best, 100 * at / rows


def fixed(all_counts, theta, pct):
    a, b, g = theta
    t = 0
    for c in all_counts.values():
        for p, s in ((67, 1), (pct, -1)):
            e, r = prefix(c, p)
            t += s * max(a * (sum(c) - r), b * e + g * r)
    return t


def main():
    rows, counts = load(sys.argv[1])
    same = sum(prefix(counts[(r['ubatch'], r['layer'])], r['pct']) == (r['gpu_experts'], r['gpu_rows']) for r in rows)
    print(f'run boundaries equal to the route capture: {same} of {len(rows)}')
    use = [r for r in rows if 'wall_ms' in r]
    theta, off, rms = fit(use)
    print('fit on %d layer-batches: a %.5f ms/cpu row, b %.4f ms/gpu expert, g %.5f ms/gpu row, residual %.2f ms'
          % ((len(use),) + theta + (rms,)))
    err = {512: [], 230: []}
    gains, fixed_gains = [], {p: [] for p in (60, 64, 70, 72, 74, 76)}
    for layer in sorted({r['layer'] for r in use}):
        th, o, _ = fit([r for r in use if r['layer'] != layer])
        held = [r for r in use if r['layer'] == layer]
        for r, p in zip(held, design(held, th) + linear(held) @ o):
            err[r['tokens']].append(abs(p - r['wall_ms']))
        gains.append(sum(price(c, th)[0] for c in counts.values()))
        for p in fixed_gains:
            fixed_gains[p].append(fixed(counts, th, p))
    print('held-out layer mean absolute error: %.2f ms at 512 tokens, %.2f ms at 230' % (np.mean(err[512]), np.mean(err[230])))
    one = [price(c, theta) for c in counts.values()]
    print('best boundary per layer-batch: gain mean %.2f ms, max %.2f ms, at %.0f-%.0f%% of the rows'
          % (np.mean([x[0] for x in one]), max(x[0] for x in one), min(x[1] for x in one), max(x[1] for x in one)))
    print('oracle total over the 52 host-backed layer-batches: %.1f ms (left-out-layer fits %.1f to %.1f)'
          % (sum(x[0] for x in one), min(gains), max(gains)))
    for p, v in fixed_gains.items():
        print('fixed %d%%: %.1f ms saved in total (%.1f to %.1f)' % (p, fixed(counts, theta, p), min(v), max(v)))


main()

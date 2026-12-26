#!/usr/bin/env python3
"""Offline CPU/GPU split oracle for Qwen4 prompt layer-batches (llama.cpp-d361, unit H1 of wave 2).

Python mirror of moe_split_finish / moe_split_oracle in tests/test-moe-stream-phase.cpp (ggml-sycl), run over the archived
442z routes, with a held-out check of the one measured quantity the archive gives (layer wall) and a sensitivity grid
over the rates the archive does not give. Reads only archives; allocates no device.

  python3 -I docs/backend/data/qwen4-b70-split-oracle.py            # full report
  python3 -I docs/backend/data/qwen4-b70-split-oracle.py --golden   # the case that test pins against the C++ copy
"""
import heapq, itertools, json, math, struct, sys
from collections import Counter

import numpy as np

M = '/Apps/llama.cpp/.codescout/measurements/'
ROUTES = M + '442z-layers-8a4954236b/serial/layers/prompt-routes.bin'
JOINED = M + 'q4r-ple-8d264ae8b0/ple-replay/joined.json'
TOKENS = (512, 512, 512, 230)
LAYERS = range(26, 38)  # host-backed layers with a logged hybrid split and a wall
HIDDEN, FF, USED = 2048, 512, 8
MATRIX = FF * HIDDEN / 32 * 34  # one Q8_0 gate, up or down matrix, bytes
ROW_FLOPS = 3 * 2 * FF * HIDDEN


def gpu_target(rows):  # moe_stream_q8_gpu_target: ceil(67%)
    return (67 * rows + 99) // 100


def load_counts():
    raw = open(ROUTES, 'rb').read()
    cnt = [[Counter() for _ in range(40)] for _ in range(4)]
    for i, ids in enumerate(struct.iter_unpack('<8i', raw)):
        pos, layer = divmod(i, 40)
        if layer == 39 and pos != 1765:
            continue
        cnt[pos // 512][layer].update(ids)
    return {(b, L): sorted(cnt[b][L].values(), reverse=True) for b in range(4) for L in LAYERS}


def load_walls():
    j = json.load(open(JOINED))
    w = {(x['ubatch'], x['layer']): x['wall_ns'] / 1e3 for x in j['windows'] if x['phase'] == 'prompt' and x['wall_ns'] is not None}
    return {(b, L): w[(b, L)] for b in range(4) for L in LAYERS if (b, L) in w}


def baseline_experts(counts):
    rows = sum(counts)
    g = e = 0
    while e < len(counts) and g < gpu_target(rows):
        g += counts[e]
        e += 1
    return e


def finish(counts, k, tokens, r):
    """moe_split_finish. r is a dict of the rates; returns finish time in us."""
    rows_cpu = sum(counts[k:])
    staged = 3 * k
    padded = sum(-(-c // r['row_pad']) * r['row_pad'] for c in counts[:k])
    load = [0.0] * r['cpu_workers']
    heapq.heapify(load)
    for c in counts[k:]:
        t = max(3 * MATRIX / (r['cpu_gbps_worker'] * 1e3), c * ROW_FLOPS / (r['cpu_gflops_worker'] * 1e3))
        heapq.heappush(load, heapq.heappop(load) + t)
    cpu_us = max(load)
    in_us = 4 * (2 * HIDDEN * tokens + FF * rows_cpu) / (r['d2h_gbps'] * 1e3)
    result_us = 4 * (2 * FF + HIDDEN) * rows_cpu / (r['h2d_gbps'] * 1e3)
    stage_us = staged * MATRIX / (r['h2d_gbps'] * 1e3)
    device = (r['dev_fixed_us'] + stage_us * (1 - r['stage_hidden']) + staged * r['dev_matrix_us'] +
              padded * ROW_FLOPS / (r['dev_gflops'] * 1e3) + (in_us if r['shared_copy_queue'] else 0))
    host = in_us + 3 * r['cpu_job_us'] + cpu_us
    ret = (1 - r['return_hidden']) * result_us + r['scatter_us_row'] * rows_cpu
    fin = r['prep_us'] + max(device, host) + ret
    if r['shared_copy_queue']:
        fin = max(fin, r['prep_us'] + stage_us + in_us + result_us + r['scatter_us_row'] * rows_cpu)
    return fin


def oracle(counts, tokens, r, min_gain=0.0):
    base = baseline_experts(counts)
    fin = [finish(counts, k, tokens, r) for k in range(1, len(counts))]
    best_k, best = base, fin[base - 1]
    for k in range(1, len(counts)):
        if fin[k - 1] < best:
            best, best_k = fin[k - 1], k
    wins = best_k != base and best < fin[base - 1] - min_gain
    return (best_k if wins else base), base, fin[base - 1], best, fin


BASE_RATES = dict(h2d_gbps=20, d2h_gbps=20, dev_gflops=5000, dev_matrix_us=100, dev_fixed_us=0, cpu_gflops_worker=30,
                  cpu_gbps_worker=10, cpu_workers=16, cpu_job_us=50, prep_us=200, scatter_us_row=0.5, stage_hidden=0,
                  return_hidden=0, row_pad=8, shared_copy_queue=True)


def golden():
    c = [40, 30, 20, 10, 5, 3, 2, 1] + [1] * 0
    toks = 111  # scale model: 888 routes is not 111*8 here, so price through finish only
    print('finish_us k=1..7', [round(finish(c, k, toks, BASE_RATES), 6) for k in range(1, 8)])


def wall_features(b, L, counts):
    s = TOKENS[b] / 512
    e = baseline_experts(counts)
    return [s, s * (1 if L % 4 == 2 else 0), 3 * e]


def lolo(counts, walls):
    """Leave-one-layer-out fit of wall = a*s + b*s*attn + c*3e (us). Returns predictions for every (b, L)."""
    keys = sorted(counts)
    pred = {}
    for held in LAYERS:
        tr = [k for k in keys if k[1] != held]
        X = np.array([wall_features(b, L, counts[(b, L)]) for b, L in tr])
        y = np.array([walls[k] for k in tr])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        for b, L in keys:
            if L == held:
                pred[(b, L)] = float(np.dot(wall_features(b, L, counts[(b, L)]), coef))
    return pred


def main():
    counts, walls = load_counts(), load_walls()
    counts = {k: v for k, v in counts.items() if k in walls}
    keys = sorted(counts)
    full = [k for k in keys if k[0] < 3]
    tail = [k for k in keys if k[0] == 3]
    print('== routes check: 67% prefix per layer-batch (b, L, experts, gpu_rows)')
    for k in keys[:3] + tail[:1]:
        c = counts[k]
        e = baseline_experts(c)
        print(k, e, sum(c[:e]))
    print('\n== held-out layer-wall error, leave-one-layer-out (the one measured quantity; us)')
    pred = lolo(counts, walls)
    for name, ks in (('full 512-token batches', full), ('230-token tail', tail), ('all 48', keys)):
        err = np.array([pred[k] - walls[k] for k in ks])
        mape = np.mean([abs(pred[k] - walls[k]) / walls[k] for k in ks])
        print('%-24s n=%2d  MAE %.0f us  RMSE %.0f us  MAPE %.1f%%' % (name, len(ks), np.mean(abs(err)),
                                                                   math.sqrt(np.mean(err ** 2)), 100 * mape))
    err_full = math.sqrt(np.mean([(pred[k] - walls[k]) ** 2 for k in full]))
    err_tail = math.sqrt(np.mean([(pred[k] - walls[k]) ** 2 for k in tail]))
    err_all = math.sqrt(np.mean([(pred[k] - walls[k]) ** 2 for k in keys]))
    print('\n== sensitivity: gain of the best whole-expert boundary over the 67% one, assumed rates (us)')
    grid = dict(h2d_gbps=(19, 31.5), cpu_gflops_worker=(10, 27.5, 60), dev_gflops=(3000, 10000),
                dev_matrix_us=(0, 160), stage_hidden=(0, 0.9), return_hidden=(0, 0.5), row_pad=(1, 16),
                shared_copy_queue=(True, False))
    names = list(grid)
    out = []
    for vals in itertools.product(*grid.values()):
        r = dict(BASE_RATES, **dict(zip(names, vals)))
        r['d2h_gbps'] = r['h2d_gbps']
        gain, dk, basef = {}, {}, {}
        for k in keys:
            ch, base, tb, tbest, _ = oracle(counts[k], TOKENS[k[0]], r)
            gain[k], dk[k], basef[k] = tb - tbest, ch - base, tb
        out.append((dict(zip(names, vals)), gain, dk, basef))
    # A grid point is admissible only if it does not contradict the archive: the predicted MoE finish of the 67% plan
    # is part of the observed layer wall, so it may not exceed it on any layer-batch, and it should explain most of it.
    ok = [o for o in out if all(o[3][k] <= walls[k] for k in keys)]
    print('grid points: %d; admissible (67%% finish never above the observed layer wall): %d' % (len(out), len(ok)))
    for name, pts in (('all points', out), ('admissible points', ok)):
        if not pts:
            continue
        # the oracle's own held-out error: the larger of the wall model's RMSE and its baseline-vs-wall miss
        def margin(o, ks, rm):
            return max(rm, math.sqrt(np.mean([(o[3][k] - walls[k]) ** 2 for k in ks])))
        cf = [sum(o[1][k] > margin(o, full, err_full) for k in full) for o in pts]
        ct = [sum(o[1][k] > margin(o, tail, err_tail) for k in tail) for o in pts]
        print('%s: max full layer-batches (of %d) with gain > margin %d; max tail (of %d) %d; '
              'points with a majority of full layer-batches clearing: %d' % (
                  name, len(full), max(cf), len(tail), max(ct), sum(c > len(full) / 2 for c in cf)))
    cal = [o for o in ok if 0.7 <= float(np.median([o[3][k] / walls[k] for k in keys])) <= 1.0]
    print('calibrated points (admissible and the 67%% finish explains 70-100%% of the median layer wall): %d' % len(cal))
    for o in cal:
        nf = sum(o[1][k] > err_full for k in full)
        nt = sum(o[1][k] > err_tail for k in tail)
        print('  full %2d/36 tail %2d/12 clear the wall-model RMSE; median gain full %6.0f tail %6.0f us; %s' % (
            nf, nt, float(np.median([o[1][k] for k in full])), float(np.median([o[1][k] for k in tail])),
            ' '.join('%s=%s' % kv for kv in o[0].items())))
    if ok:
        top = max(ok, key=lambda o: float(np.median([o[1][k] for k in full])))
        print('largest median full-batch gain among admissible points: %.0f us at %s' % (
            float(np.median([top[1][k] for k in full])), top[0]))
        print('  tail median gain there %.0f us; median baseline/wall %.2f; median boundary shift (full) %d experts' % (
            float(np.median([top[1][k] for k in tail])), float(np.median([top[3][k] / walls[k] for k in keys])),
            int(np.median([top[2][k] for k in full]))))
        mx = max(max(o[1][k] for k in full) for o in ok)
        print('largest single full-batch gain among admissible points: %.0f us (held-out RMSE %.0f us)' % (mx, err_full))
        mt = max(max(o[1][k] for k in tail) for o in ok)
        print('largest single tail gain among admissible points: %.0f us (held-out RMSE %.0f us)' % (mt, err_tail))
    return out, names


if __name__ == '__main__':
    if '--golden' in sys.argv:
        golden()
    else:
        main()

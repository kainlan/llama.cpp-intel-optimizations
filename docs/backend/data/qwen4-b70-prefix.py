"""PP1766 Gen5 x8 payload bounds, not timing predictions. Pass the q4r-ple-8d264ae8b0/ple-replay directory.

Freeze the archived routes and all non-ring H2D (including existing CPU results).
Keep at most K hottest staged experts per layer-batch; return each displaced row
as three F32 outputs. K=0 is accounting only, not a proposed executor path.
"""

import argparse
import hashlib
import json
import re
import runpy
from itertools import combinations_with_replacement
from pathlib import Path

BATCHES = (512, 512, 512, 230)
RING_LEGS = (1140, 1251, 1485, 1083)
H2D = (1598673212, 1724747952, 1985786360, 1356129924)
MATRIX = 1114112
WIDTHS = {'gate': 512, 'up': 512, 'down': 2048}
ROW = 4 * sum(WIDTHS.values())
BASE = sum(H2D) - sum(RING_LEGS) * MATRIX


def shifted(e, r, tokens, cpu_rows, cpu_limit, target, cap):
    """Rows lost from the sorted E-expert, R-row GPU prefix at the given cap."""
    # The last GPU frequency dominates the CPU average and had to take the
    # cumulative count across target. Distinct top-8 IDs allow at most T per expert.
    floor = max((cpu_rows + cpu_limit - 1) // cpu_limit, r - target + 1)
    if not (0 < target <= r and e * floor <= r <= e * tokens):
        raise ValueError('infeasible frequency summary')
    k = min(cap, e)
    lo = max(r - k * tokens, (e - k) * floor)
    # The most even integer histogram minimizes the retained top k: the
    # remainder belongs to the hottest experts, not the displaced suffix.
    q, rem = divmod(r, e)
    return lo, r - k * q - min(k, rem)


def self_test():
    # Compare both extrema with all small descending histograms, including ties.
    cases = {}
    for t in range(1, 6):
        for n in range(2, 7):
            for hist in combinations_with_replacement(range(1, t + 1), n):
                h = hist[::-1]
                for e in range(1, n):
                    r = sum(h[:e])
                    for target in range(r - h[e - 1] + 1, r + 1):
                        for k in range(e + 1):
                            key = e, r, t, sum(h[e:]), n - e, target, k
                            cases.setdefault(key, []).append(sum(h[k:e]))
    for key, values in cases.items():
        assert shifted(*key) == (min(values), max(values)), key
    print(f'{len(cases)} histogram cases passed')


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'expected archived ple-replay/{path.name}')
    return data


def summaries(directory):
    log = pinned(directory / 'stderr', '20d932080310d1a87ac83c67e442539006a0da913f3781e0c5cb971c0072b52d').decode()
    roles = re.findall(r'\[MOE-Q8-HYBRID\] tensor=blk\.(\d+)\.ffn_(\w+)_exps\.weight '
                       r'gpu_experts=(\d+) gpu_rows=(\d+) cpu_rows=(\d+) misses=0 tokens=(\d+)', log)
    decisions = re.findall(r'\[MOE-EXEC-TRACE\] dev 0 layer (\d+): ring \(p=([01])\.(\d\d) ', log)
    assert len(roles) == log.count('[MOE-Q8-HYBRID]') == 156 and len(decisions) == 52
    del log
    ledger = json.loads(pinned(directory / 'transfers.json',
                               'ce3596a02c374fe19836fab65b24e0964090b1188ca21646b2282c63749b203e'))
    assert ledger['ctx'] == 1048576 and len(ledger['graphs']) == 4 + 127
    roles, decisions = iter(roles), iter(decisions)
    for i, t in enumerate(BATCHES):
        graph = ledger['graphs'][i]
        assert (graph['phase'], graph['ubatch'], graph['tokens']) == ('prompt', i, t)
        results = []
        staged = 0
        for layer in range(26, 39):
            decision_layer, whole, frac = map(int, next(decisions))
            assert decision_layer == layer
            for role, width in WIDTHS.items():
                block, name, *counts = next(roles)
                assert (int(block), name) == (layer, role)
                if role == 'gate':
                    e, r, cpu, tokens = map(int, counts)
                    assert tokens == t and r + cpu == t * 8 and 0 < e < 256 and cpu > 0
                assert tuple(map(int, counts)) == (e, r, cpu, t)
                results.append(cpu * width * 4)
                staged += e
            # Full-batch p is modeled, not a census. Only the 230-token tail
            # reports touched/256 rounded to two places (moe_stream_q8_tail_weigh).
            touched_max = 256 if t == 512 else (2 * frac + 1) * 256 // 200
            assert whole == int(t == 512) and touched_max > e
            yield e, r, t, cpu, touched_max - e, (67 * t * 8 + 99) // 100

        legs = [leg for s in graph['splits'] for leg in s['legs'] if leg['dir'] == 'H2D']
        assert sum(leg['bytes'] for leg in legs) == H2D[i]
        assert staged == RING_LEGS[i]
        assert [leg['bytes'] for leg in legs if leg['site'] == 'moe-stream-plan.cpp:685'] == [MATRIX] * staged
        assert [leg['bytes'] for leg in legs if leg['site'] == 'ggml-sycl.cpp:104974'] == results


def report(groups):
    results = ROW * sum(g[3] for g in groups)
    print(f'fixed H2D={BASE} B (includes {results} B CPU results)')
    print('cap ring_B shifted_rows_lo shifted_rows_hi H2D_lo_B H2D_hi_B')
    best = []
    independent = [sum(H2D)] * len(groups)
    for cap in range(max(g[0] for g in groups) + 1):
        ring = [3 * MATRIX * min(cap, g[0]) for g in groups]
        low, high = zip(*(shifted(*g, cap) for g in groups))
        for i, payload in enumerate(ring):
            independent[i] = min(independent[i], payload + ROW * low[i])
        fixed = BASE + sum(ring)
        lo, hi = fixed + ROW * sum(low), fixed + ROW * sum(high)
        best.append((lo, cap))
        print(cap, sum(ring), sum(low), sum(high), lo, hi)
    assert lo == hi == sum(H2D)
    floor = BASE + sum(independent)
    minimum, knee = min(best)
    assert best[0][0] == BASE + ROW * sum(g[1] for g in groups)
    assert best[knee - 1][0] > minimum < best[knee + 1][0] and floor <= minimum
    print(f'minimum common-cap lower bound={minimum} B at cap={knee}; '
          f'independent layer-batch caps lower bound={floor} B')
    # Even if all unrelated H2D vanished, staged weights and the CPU replies share the link.
    print(f'ring + CPU results alone >= {floor - BASE + results} B')
    roof = runpy.run_path(str(Path(__file__).with_name('qwen4-b70-roofline.py')))
    assert roof['batches'] == BATCHES and roof['ring_matrix'] == MATRIX
    assert roof['prompt_h2d'] == H2D and roof['ring_legs'] == RING_LEGS
    compute, _, joint = roof['roof'](roof['pp'], roof['pp_ops'], roof['pp_weights'])
    for goal, rate in [('compute', compute), ('joint', joint)]:
        seconds = roof['pp'] / (.8 * rate)
        budget = int(seconds * roof['pcie'] / 2)  # negotiated x8, before packet overhead
        print(f'{goal} {seconds * 1000:.3f} ms: budget={budget} B; '
              f'{"excluded even with independent caps" if floor > budget else "not excluded by floor"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?')
    args = parser.parse_args()
    if not __debug__:
        parser.error('archive checks require assertions; run without -O')
    self_test()
    if args.directory:
        report(list(summaries(args.directory)))

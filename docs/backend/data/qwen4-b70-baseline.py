"""Offline only: partition the archived ple-replay trace and bound each Q4R candidate.

Pass the q4r-ple-8d264ae8b0/ple-replay directory. Every figure comes from that one traced process.
A ceiling is the wall during which the named activity could have run. It assumes the work becomes free
and nothing replaces it, so ceilings overlap and must never be added or read as predicted gains. Where the
trace leaves part of an activity unstamped, the ceiling is the wall of the layers that contain it.
"""

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

PINS = {
    'stderr': '20d932080310d1a87ac83c67e442539006a0da913f3781e0c5cb971c0072b52d',
    'raw.json': '952829b6ac47cfa65af65864b04dd68ce1a2192803dcd42eb280f5953bab3c89',
    'transfers.json': 'ce3596a02c374fe19836fab65b24e0964090b1188ca21646b2282c63749b203e',
    'plain/manifest.json': '1bd7cc4b1000c76e3903743046bffca693e1a11847d2b9aa25613b161ebc313a',
    'guard': '923d11d863a7e22bd4041a1738989ea3874a47880e509619e6fafded991ac3b1',
}
PHASES = {'prompt': 4, 'decode': 127}
MAIN = ('SYCL0 inputs', 'SYCL0 compute', 'CPU inputs', 'CPU compute', 'between splits', 'between graphs')


def pinned(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f'wrong archive: {root / name}')
    return data


def union(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def clip(spans, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in spans if min(b, hi) > max(a, lo)]


def windows(graphs):
    """First split to last split per phase. Refuse a missing, short, reordered or overlapping phase."""
    out = {}
    last = None
    for g in graphs:
        spans = [(s['begin_ns'], s['compute_ns'], s['end_ns']) for s in g['splits']]
        flat = [x for s in spans for x in s]
        if not flat or flat != sorted(flat) or (last is not None and flat[0] < last):
            raise ValueError('scheduler intervals overlap or run backwards')
        last = flat[-1]
        lo, _, n = out.get(g['phase'], (flat[0], None, 0))
        out[g['phase']] = (lo, last, n + 1)
    if {k: v[2] for k, v in out.items()} != PHASES or out['prompt'][1] > out['decode'][0]:
        raise ValueError('missing or incomplete phase')
    return {k: v[:2] for k, v in out.items()}


def main_thread(graphs):
    """Disjoint submitting-thread states; whatever no split covers is a gap."""
    out = defaultdict(list)
    prev = None
    for g in graphs:
        for i, s in enumerate(g['splits']):
            if prev is not None and s['begin_ns'] > prev[0]:
                same = prev[1] == g['phase']
                if i or same:
                    out['between splits' if i else 'between graphs'].append((prev[0], s['begin_ns']))
            out[s['backend'] + ' inputs'].append((s['begin_ns'], s['compute_ns']))
            out[s['backend'] + ' compute'].append((s['compute_ns'], s['end_ns']))
            prev = (s['end_ns'], g['phase'])
    if set(out) - set(MAIN):
        raise ValueError('unknown scheduler backend')
    return out


def partition(state, busy, lo, hi):
    """Exact wall by (main-thread state, frozenset of concurrently busy resources)."""
    points = []
    for kind, table in ((0, state), (1, busy)):
        for key, spans in table.items():
            for a, b in clip(spans, lo, hi):
                points += [(a, 1, kind, key), (b, -1, kind, key)]
    points.sort(key=lambda p: p[:2])
    on, out, last = Counter(), Counter(), lo
    for x, step, kind, key in points:
        if x > last:
            held = [k for k in state if on[0, k]]
            if len(held) != 1:
                raise ValueError('main-thread states must cover the window exactly once')
            out[held[0], frozenset(k for k in busy if on[1, k])] += x - last
            last = x
        on[kind, key] += step
    if last != hi or sum(out.values()) != hi - lo:
        raise ValueError('partition does not reconcile with the wall')
    return out


def device_events(events, graphs):
    """Map device stamps to the host clock with one offset per graph.

    The offset is the smallest start-minus-submit, so spans can sit early by that one command's
    unknown latency. Failed stamps are counted, never priced.
    """
    starts = [g['splits'][0]['begin_ns'] for g in graphs]
    rows, offset, failed, submits, blocks = [], {}, Counter(), [], []
    for e in events:
        host = (e['host_submit_begin_us'] * 1000, e['host_submit_end_us'] * 1000)
        i = bisect_right(starts, host[0] + 999) - 1
        if i < 0:
            continue
        if e['queue_kind'] == 'host':
            if e['name'].startswith('moe.pp.island.') and e['name'].endswith('_wait'):
                blocks.append(host)
            continue
        submits.append(host)
        if e['timestamp_status'] != 'ok':
            failed[graphs[i]['phase'], e['queue_kind']] += 1
            continue
        delta = e['device_start_ns'] - host[0]
        offset[i] = min(offset.get(i, delta), delta)
        rows.append((i, e))
    out = [(e['device_start_ns'] - offset[i], e['device_end_ns'] - offset[i], e) for i, e in rows]
    return out, failed, submits, blocks, (min(offset.values()), max(offset.values()))


def recorded_waits(transfers):
    """Every recorded wait, including the logits readback that the scheduler charges to no split."""
    rows = [w for g in transfers['graphs'] for s in g['splits'] for w in s['waits']]
    rows += transfers['outside_split_waits']
    return [(w['begin_ns'], w['end_ns'], w['site']) for w in rows]


def layer_regions(log, graphs):
    """Prompt regions between ID refreshes: before layer 0, layers 0-24, 25, and 26 to the last crossing.

    The refresh ends once per layer and micro-batch, ahead of that layer's gate projection. The last
    region ends with split 90, the final SYCL split before layer 39's attention.
    """
    gates = [(int(m[2]), int(m[1])) for m in re.finditer(
        r'\[Q4R-IDS\][^\n]*consumer=blk\.(\d+)\.ffn_gate_exps\.weight mode=refresh [^\n]*end_ns=(\d+)', log)]
    out = defaultdict(list)
    for g in (g for g in graphs if g['phase'] == 'prompt'):
        lo = g['splits'][0]['begin_ns']
        hi = next(s['end_ns'] for s in g['splits'] if s['split'] == 90)
        own = [x for x in gates if lo <= x[0] <= hi]
        if [layer for _, layer in own] != list(range(39)):
            raise ValueError('prompt ID refreshes do not cover layers 0-38 once each')
        t = [x[0] for x in own]
        for name, a, b in (('before layer 0 experts', lo, t[0]), ('layers 0-24, resident experts', t[0], t[25]),
                           ('layer 25, mixed experts', t[25], t[26]), ('layers 26-38, host experts', t[26], hi)):
            out[name].append((a, b))
    return out


def within(spans, bounds):
    return [x for lo, hi in bounds for x in clip(spans, lo, hi)]


def expert_jobs(log):
    base, out = {}, []
    for line in log.splitlines():
        if 'CPU-EXPERT-POOL-JOB' not in line:
            continue
        f = dict(re.findall(r'(\w+)=(\S+)', line))
        us = {k: int(f[k].removesuffix('us')) * 1000 for k in ('submit', 'compute_start', 'compute_end')}
        if 'host_submit_ns' in f:
            base[f['token']] = int(f['host_submit_ns']) - us['submit']
        b = base[f['token']]
        out.append((b + us['compute_start'], b + us['compute_end'], int(f['layer'])))
    return out


def label_suffix(jobs, order, dots):
    """Name the layer of the unlabelled hybrid suffix jobs: gate, up, down per ring layer-batch, in order.

    Require every triple to run between the first staged dot of its layer-batch and that of the next one.
    """
    suffix = sorted(j for j in jobs if j[2] < 0)
    first, seen = [], None
    for host, layer in sorted(dots):
        if layer != seen:
            first.append((host, layer))
            seen = layer
    if len(suffix) != 3 * len(order) or [layer for _, layer in first] != order:
        raise ValueError('hybrid suffix jobs do not match the ring decisions')
    out = [j for j in jobs if j[2] >= 0]
    for k, (host, layer) in enumerate(first):
        triple = suffix[3 * k:3 * k + 3]
        if triple[-1][0] < host or (k + 1 < len(first) and triple[-1][0] >= first[k + 1][0]):
            raise ValueError('hybrid suffix job outside its layer-batch')
        out += [(a, b, layer) for a, b, _ in triple]
    return out


def host_attention(graphs):
    """Layers whose K and V caches are consumed by a CPU split, with every such split's backend."""
    seen = defaultdict(set)
    for g in graphs:
        for s in g['splits']:
            for e in s['edges']:
                if m := re.match(r'cache_[kv]_l(\d+)', e['consumer']):
                    seen[int(m[1])].add(s['backend'])
    if any(b != {'CPU'} for b in seen.values()):
        raise ValueError('KV cache consumed outside the CPU backend')
    return set(seen)


def layer_plan(log):
    """Resident roles per layer (two identical publications) and prompt executor choices after warmup."""
    resident, order, arms = Counter(), [], defaultdict(Counter)
    warm = set()
    for line in log.splitlines():
        if m := re.search(r'\[SYCL-Q4R-PLAN\] expert layer=(\d+) role=\w+ index=\d+ resident=(\d)', line):
            resident[int(m[1])] += int(m[2])
        elif m := re.search(r'\[MOE-EXEC-TRACE\] dev 0 layer (\d+): (ring|cpu) \(', line):
            # The one-token warmup graph visits each host layer once before the prompt.
            if int(m[1]) in warm:
                arms[int(m[1])][m[2]] += 1
                if m[2] == 'ring':
                    order.append(int(m[1]))
            warm.add(int(m[1]))
    if sorted(resident) != list(range(40)) or any(n % 6 for n in resident.values()):
        raise ValueError('incomplete placement publication')
    return {i: resident[i] // 6 for i in range(40)}, order, arms


def report(root):
    log = pinned(root, 'stderr').decode(errors='replace')
    transfers = json.loads(pinned(root, 'transfers.json'))
    graphs = transfers['graphs']
    events = json.loads(pinned(root, 'raw.json'))['raw_events']
    phase = windows(graphs)
    state = main_thread(graphs)
    device, failed, submits, blocks, offsets = device_events(events, graphs)
    resident, order, arms = layer_plan(log)
    dots = [(e['host_submit_begin_us'] * 1000, int(e['node_tensor'].rsplit('-', 1)[1]))
            for _, _, e in device if e['category'] == 'moe.pp.staged_dot']
    jobs = label_suffix(expert_jobs(log), order, dots)
    cpu_kv = host_attention(graphs)
    waits = recorded_waits(transfers)
    busy = {
        'wait': [w[:2] for w in waits] + blocks,
        'submit': submits,
        'device': [d[:2] for d in device],
        'expert': [j[:2] for j in jobs],
    }
    manifest = json.loads(pinned(root, 'plain/manifest.json'))
    peak = re.search(r'peak_KiB (\d+) peak_vram_MiB (\d+) inner_rc 0', pinned(root, 'guard').decode())
    if peak is None:
        raise ValueError('guard record has no successful peak sample')
    before = phase['prompt'][0] / 1e6 - manifest['prefill_steady_us'] / 1e3
    print(f'cold startup {manifest["startup_us"] / 1e6:.3f} s; peak VRAM {peak[2]} MiB, host backing {peak[1]} KiB')
    print(f'before the first prompt split {before:.3f} ms, outside every row below')
    print(f'between the phases {(phase["decode"][0] - phase["prompt"][1]) / 1e6:.3f} ms, also outside every row')
    steps = [(g['splits'][-1]['end_ns'] - g['splits'][0]['begin_ns']) / 1e6 for g in graphs if g['phase'] == 'decode']
    print(f'decode graph wall ms: first two {steps[0]:.1f}, {steps[1]:.1f}; median of the rest {median(steps[2:]):.1f}')
    print(f'host-to-device clock offset spread across graphs: {(offsets[1] - offsets[0]) / 1e3:.0f} us')

    def ms(spans, name):
        return union(clip(spans, *phase[name])) / 1e6

    def kernels(name, *categories):
        return ms([d[:2] for d in device if d[2]['category'] in categories], name)

    def site(name, *sites):
        return ms([w[:2] for w in waits if w[2] in sites], name)

    for name, (lo, hi) in phase.items():
        cells = partition(state, busy, lo, hi)
        wall = (hi - lo) / 1e6
        lost = {q: n for (p, q), n in failed.items() if p == name}
        print(f'\n{name}: {wall:.3f} ms, {PHASES[name]} graphs; failed device stamps {lost}')
        print('  main thread | total | recorded wait | submitting | neither | of neither: device or expert busy')
        for s in MAIN:
            row = [0] * 5
            for (held, on), v in cells.items():
                if held == s:
                    k = 1 if 'wait' in on else 2 if 'submit' in on else 3
                    row[0] += v
                    row[k] += v
                    row[4] += v if k == 3 and on & {'device', 'expert'} else 0
            print(f'  {s:14} ' + ' '.join(f'{v / 1e6:9.1f}' for v in row))
        idle = sum(v for (_, on), v in cells.items() if not on)
        print(f'  labelled device union {ms(busy["device"], name):.1f}, host expert jobs {ms(busy["expert"], name):.1f},'
              f' recorded waits {ms(busy["wait"], name):.1f}, nothing recorded {idle / 1e6:.1f}')
        top = Counter()
        for d in device:
            if lo <= d[0] < hi:
                top[d[2]['category']] += 0
        for c in top:
            top[c] = kernels(name, c)
        print('  device unions: ' + ', '.join(f'{c}={v:.1f}' for c, v in top.most_common(8)))
        splits = state['SYCL0 inputs'] + state['CPU inputs']
        compute = state['SYCL0 compute']
        island = splits + state['CPU compute'] + state['between splits']
        rows = [('K CPU splits, split inputs, split gaps', ms(island, name)),
                ('C split inputs', ms(splits, name)),
                ('between graphs', ms(state['between graphs'], name)),
                ('R expert-ID snapshot waits', site(name, 'ggml-sycl.cpp:77207'))]
        if name == 'prompt':
            regions = layer_regions(log, graphs)
            rows += [(f'SYCL compute, {k}', ms(within(compute, v), name)) for k, v in regions.items()]
        else:
            own = sum(v for (s, on), v in cells.items() if s == 'SYCL0 compute' and 'wait' not in on)
            rows.append(('D SYCL compute outside recorded waits', own / 1e6))
        print('  ceilings, overlapping, not gains:')
        for label, v in sorted(rows, key=lambda x: -x[1]):
            print(f'    {label:44} {v:8.1f} ms {100 * v / wall:5.1f}%')
        stage = [d[:2] for d in device if d[2]['category'] in ('moe.pp.staged_dot', 'moe.pp.stage')]
        stage += [(e['host_submit_begin_us'] * 1000, e['host_submit_end_us'] * 1000)
                  for e in events if e['category'] == 'moe.pp.stage']
        parts = {'host expert jobs': ms(busy['expert'], name),
                 'jobs, staged dots, stage kernels and submissions, joins': ms(busy['expert'] + stage + blocks, name),
                 'resident dequant': kernels(name, 'moe.pp.dequant'),
                 'resident decode id-GEMV': ms([d[:2] for d in device if '.id_soa_' in d[2]['name']], name),
                 'only an expert job recorded': sum(v for (_, on), v in cells.items() if on == {'expert'}) / 1e6,
                 'waits between graphs': ms(within(busy['wait'], state['between graphs']), name)}
        print('  recorded parts, lower bounds: ' + ', '.join(f'{k}={v:.1f}' for k, v in parts.items()))

    # Split 10k covers the MoE blocks from one host-attention layer up to the next.
    print('\nSYCL compute by attention segment, ms (prompt, decode):')
    for k in range(11):
        spans = [(s['compute_ns'], s['end_ns']) for g in graphs for s in g['splits'] if s['split'] == 10 * k]
        layers = f'{max(4 * k - 1, 0)}-{min(4 * k + 2, 39)}'
        print(f'  layers {layers:6} {ms(spans, "prompt"):8.1f} {ms(spans, "decode"):8.1f}')

    print('\nlayer | KV attention | experts on device | prompt ring/cpu batches | staged MiB | host jobs ms prompt/decode')
    staged = Counter()
    for a, _, e in device:
        if e['category'] == 'moe.pp.staged_dot' and phase['prompt'][0] <= a < phase['prompt'][1]:
            staged[int(e['node_tensor'].rsplit('-', 1)[1])] += e['bytes']
    for i in range(40):
        own = [j[:2] for j in jobs if j[2] == i]
        print(f'  {i:2} {"CPU" if i in cpu_kv else "-":3} {resident[i]:4}'
              f' {arms[i]["ring"]}/{arms[i]["cpu"]} {staged[i] / 2**20:8.1f}'
              f' {ms(own, "prompt"):7.1f} {ms(own, "decode"):7.1f}')
    assert sum(resident.values()) == 6604 and sum(staged.values()) == 5524881408
    assert sum(a['ring'] for a in arms.values()) == 52 and sum(a['cpu'] for a in arms.values()) == 4


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    report(parser.parse_args().archive)

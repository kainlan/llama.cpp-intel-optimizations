"""Offline only: compare the rejected serial prefix with the archived exact plain control.

Never produce a reference or infer ordered route parity from aggregate counts.
"""

import argparse
import hashlib
import json
import re
import struct
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'wrong archive: {path}')
    return data


def prefix(serial, plain, manifest):
    rows = pinned(serial / 'layers/rows.bin', 'bc0eced95d7e427cb7e8a0f7eabe8f1ca345ffbe0c59515096916863a68e0a51')
    vocab = 248320
    stride = 4 * (vocab + 40 * (8192 + 8))
    assert len(rows) == 2 * stride and not (serial / 'layers/manifest.json').exists()
    assert manifest['targets'] == manifest['greedy'] and len(manifest['targets']) == 128
    assert manifest['targets'][:3] == [198, 5236, 524]
    for i in range(3):
        logits = plain[i * 4 * vocab:(i + 1) * 4 * vocab]
        values = struct.unpack('<248320f', logits)
        assert max(range(vocab), key=values.__getitem__) == manifest['targets'][i]
        if i < 2:
            assert rows[i * stride:i * stride + len(logits)] == logits
    print('Two complete rows match plain; prediction 3 expected ID 524, actual ID and failed bytes unavailable')
    # l_last feeds the next layer's HC norm unchanged here (no PLE at these layers).
    # Test counterfactual grouping on recorded data; these are NOT prediction 3 rows.
    for step, layer, channel in ((0, 17, 0), (1, 12, 1)):
        offset = step * stride + 4 * (vocab + layer * (8192 + 8) + channel * 2048)
        bounds = rms_bounds(struct.unpack_from('<2048f', rows, offset))
        scalar, vector = bounds['scalar'], bounds['float4']
        assert scalar[1] < vector[0] or vector[1] < scalar[0]
        print(f'Prediction {step + 1} l_last-{layer} channel {channel} RMS sum bounds: {bounds}')


def prompt_counts(serial, log):
    routes = pinned(serial / 'layers/prompt-routes.bin',
                    '8a74aeaeabdb8b2f004d36bb243c851bc35b54d601a8532a4dcf517e7b5d634f')
    assert len(routes) == 1766 * 40 * 8 * 4
    counts: list[list[Counter[int]]] = [[Counter() for _ in range(40)] for _ in range(4)]
    for index, ids in enumerate(struct.iter_unpack('<8i', routes)):
        position, layer = divmod(index, 40)
        if layer == 39 and position != 1765:
            assert ids == (-1,) * 8
            continue
        assert len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 256
        counts[position // 512][layer].update(ids)

    # Executor records precede their split's *closing* log line. Match by layer and role order,
    # not by attributing them to the most recently printed split generation.
    executed = re.findall(r'executor device 0 tensor=blk\.(\d+)\.ffn_(\w+)_exps\.weight '
                          r'experts=(\d+) staged=(\d+) arm=f16 misses=0 ', log)
    hybrid = re.findall(r'\[MOE-Q8-HYBRID\] tensor=blk\.(\d+)\.ffn_(\w+)_exps\.weight '
                        r'gpu_experts=(\d+) gpu_rows=(\d+) cpu_rows=(\d+) misses=0 tokens=(\d+)', log)
    assert len(executed) == 3 * (26 + 4 * 39) and len(hybrid) == 3 * 4 * 13
    projections, staged = iter(executed), iter(hybrid)
    roles = ('gate', 'up', 'down')
    for layer in range(26):  # two-token warmup, no corresponding saved routes
        for role in roles:
            assert next(projections)[:2] == (str(layer), role)
    for batch, tokens in zip(counts, (512, 512, 512, 230)):
        for layer, hist in enumerate(batch[:39]):
            for role in roles:
                block, name, experts, ring = next(projections)
                assert (block, name) == (str(layer), role)
                if layer < 26:
                    # The device has all of layers 0..24 and the first 204 experts of layer 25.
                    assert int(experts) == sum((layer, e) < (25, 204) for e in hist) and ring == '0'
                else:
                    b, r, k, gpu, cpu, t = next(staged)
                    assert (b, r, k, t) == (block, name, experts, str(tokens)) and k == ring
                    assert int(gpu) == sum(n for _, n in hist.most_common(int(k)))
                    assert int(cpu) + int(gpu) == 8 * tokens
    print('PP: 312 resident projection counts and 156 staged row totals agree; no rank or layer-39 proof')


def decode(log, manifest, events):
    # Only host submission order is evidence here. During recording device timestamps can fail,
    # and the profiler graph_recorded field does not identify segmented recording.
    anchor = manifest['prefill_steady_us']
    ends = [anchor + t for t in manifest['elapsed_us']]
    chunks = re.split(r'\[Q4R-SPLIT\].*?generation=\d+ split=100 total=101 ', log)
    assert len(chunks) == 133  # warmup + four prompt ubatches + 127 decode inputs
    expanded = {
        'norm.rms_norm_mul': ('norm.rms_norm', 'sycl.binbcast.mul'),
        'norm.add_rms_norm': ('sycl.binbcast.add', 'norm.rms_norm'),
        'sycl.binbcast.mul_add_fused': ('sycl.binbcast.mul', 'sycl.binbcast.add'),
    }
    sequences = []
    for gen, (start, end) in enumerate(pairwise(ends[:3]), 6):
        spans = re.findall(fr'\[Q4R-SPLIT\].*?generation={gen} split=(\d+) total=101 .*?'
                           r'begin_ns=(\d+) .*?end_ns=(\d+)', log)
        assert [int(s) for s, _, _ in spans] == list(range(101))
        assert all(start <= int(b) // 1000 <= int(e) // 1000 <= end for _, b, e in spans)
        records = chunks[gen - 1].count('[SYCL-SEG-SLOT] recorded split:')
        assert records == (0 if gen == 6 else 41)
        window = sorted((e for e in events if start <= e['host_submit_begin_us'] < end),
                        key=lambda e: e['host_submit_begin_us'])
        names = [e['name'] for e in window]
        gates = [i for i, name in enumerate(names) if name == 'mulmat.f32_small_gemv']
        assert len(gates) == 40
        if gen == 6:
            assert [window[i]['node_tensor'] for i in gates] == [f'shared_expert_gate-{j}' for j in range(40)]
            assert all(names[i + 1] == 'sycl.binbcast.mul_add_fused' for i in gates)
        else:
            # No per-node names on the recording path: this is adjacency, not tensor identity.
            assert all(names[i + 1:i + 3] == ['sycl.binbcast.mul', 'sycl.binbcast.add'] for i in gates)
        totals = tuple(names.count(k) for k in ('sycl.binbcast.mul_add_fused', 'norm.rms_norm_mul',
                                               'norm.add_rms_norm', 'norm.rms_norm'))
        assert totals == ((40, 153, 1, 60) if gen == 6 else (0, 0, 0, 214))
        arithmetic = [e for e in window if e['name'] not in ('sycl.memcpy.mem_ops', 'sycl.memcpy.mem_fill')]
        assert arithmetic[0]['name'] == 'sycl.binbcast.repeat'
        assert arithmetic[1]['name'] == ('norm.rms_norm_mul' if gen == 6 else 'norm.rms_norm')
        assert arithmetic[1]['metadata'] == 'ncols=2048;nrows=4'
        if gen == 6:
            assert arithmetic[0]['node_tensor'] == 'hc_init'
            assert arithmetic[18]['name'] == 'norm.rms_norm_mul'
            assert arithmetic[18]['metadata'] == 'ncols=128;nrows=32'
            assert arithmetic[22]['node_tensor'] == 'linear_attn_out-0'
        sequences.append([(op, e['metadata'] if op == 'norm.rms_norm' else None)
                          for e in arithmetic for op in expanded.get(e['name'], (e['name'],))])
        print(f'Plain prediction {gen - 4}: {records} recorded splits; MUL+ADD, RMS+MUL, ADD+RMS, RMS = {totals}')
    assert len(sequences[0]) == 2609 and sequences[0] == sequences[1]
    print('2609 expanded profiler labels and RMS shapes agree; first fusion change is RMS+MUL 2048x4')

    # Replays do not resubmit the recorded kernels to the profiler. A later key warms up too.
    recorded = {i: chunk.count('[SYCL-SEG-SLOT] recorded split:') for i, chunk in enumerate(chunks[5:-1], 2)}
    assert {i: n for i, n in recorded.items() if n} == {3: 41, 29: 10}
    later = Counter((bisect_right(ends, e['host_submit_begin_us']) + 1, e['name'], e['metadata']) for e in events
                    if ends[2] <= e['host_submit_begin_us'] < ends[-1] and e['name'].startswith('norm.'))
    assert later == {(28, 'norm.rms_norm_mul', 'ncols=128;nrows=4'): 10,
                     (29, 'norm.rms_norm', 'ncols=128;nrows=4'): 10}
    # Identify the ten late warmups by named RoPE consumers, not just their shared RMS shape.
    for gen in (6, 32):
        spans = re.findall(fr'\[Q4R-SPLIT\].*?generation={gen} split=(\d+) total=101 .*?'
                           r'begin_ns=(\d+) .*?end_ns=(\d+)', log)
        indexers = sorted((e for e in events if ends[gen - 6] <= e['host_submit_begin_us'] < ends[gen - 5]
                           and (e['name'] == 'sycl.rope' or e['name'] == 'norm.rms_norm_mul')),
                          key=lambda e: e['host_submit_begin_us'])
        for layer, split in zip(range(3, 40, 4), range(6, 101, 10)):
            s, start_ns, end_ns = spans[split]
            assert int(s) == split
            rms, rope = [e for e in indexers if int(start_ns) // 1000 <= e['host_submit_begin_us'] < int(end_ns) // 1000]
            assert rms['name'] == 'norm.rms_norm_mul' and rms['metadata'] == 'ncols=128;nrows=4'
            assert rope['name'] == 'sycl.rope' and rope['node_tensor'] == f'indexer_q-{layer}'
    print('Plain predictions 28/29: ten indexer_q 128x4 RMS+MUL warmups then ten recorded splits')


FUSED = ('sycl.binbcast.mul_add_fused', 'norm.rms_norm_mul', 'norm.add_rms_norm', 'norm.rms_norm')


def split_policy(log, events):
    """Feed the archived plain profile to the capture's split policy rule (ggml-sycl/tests/q4r-split-policy.hpp).

    The archive holds no keys. A key's life is read from its records: a key records on its second sight, so every
    recorded split had its warmup on the previous step. The rule then predicts each split's arithmetic (first sight
    fused, later sights node by node) and, with the fused inventories of prediction 2, the profiled fusion counts.
    """
    lines = re.findall(r'\[Q4R-SPLIT\].*?generation=(\d+) split=(\d+) total=101 backend=(\S+) inputs=\d+ '
                       r'begin_ns=(\d+) compute_ns=\d+ end_ns=(\d+)', log)
    device = {}
    for g, s, backend, begin, end in lines:
        if backend == 'SYCL0':
            device.setdefault(int(g), {})[int(s)] = (int(begin) // 1000, int(end) // 1000)
    assert len(device) == 132 and all(len(splits) == 51 for splits in device.values())
    # A recorded line belongs to the split whose [Q4R-SPLIT] line follows it.
    recorded, slots, pending = Counter(), [], []
    for line in log.splitlines():
        if '[SYCL-SEG-SLOT] recorded split:' in line or '[SYCL-SEG-SLOTS]' in line:
            pending.append(line)
        elif '[Q4R-SPLIT]' in line and pending:
            g, s = (int(x) for x in re.search(r'generation=(\d+) split=(\d+)', line).groups())
            for p in pending:
                if 'recorded split:' in p:
                    recorded[g, s] += 1
                else:
                    slots.append((g, s, p))
            pending = []
    assert not pending and set(recorded.values()) == {1}
    keyed = sorted({s for _, s in recorded})
    assert len(keyed) == 41 and set(device[6]) - set(keyed) == set(range(8, 101, 10))
    # Every counter line fits 41 keyed calls per decode step, and no key ever failed, went unprofitable or left.
    for g, s, p in slots:
        counts = dict(re.findall(r'(\w+)=(\d+)', p.split('[SYCL-SEG-SLOTS]')[1]))
        assert int(counts['calls']) == 41 * (g - 6) + sum(k <= s for k in keyed)
        assert g not in (32, 33) and counts['keys'] == counts['warmups'] == counts['records'] == str(41 if g < 32 else 51)
        assert {counts[k] for k in ('directs', 'failures', 'unprofitable', 'evictions', 'churned')} == {'0'}
    assert len(slots) == 5
    # The profile in capture steps (generation 5 + step): warmups on the step before each record.
    records = Counter(g - 5 for g, _ in recorded)
    profile = {}
    for step, n in records.items():
        profile.setdefault(step - 1, [0, 0])[0] += n
        profile.setdefault(step, [0, 0])[1] += n
    assert profile == {1: [41, 0], 2: [0, 41], 27: [10, 0], 28: [0, 10]}
    header = (Path(__file__).resolve().parents[3] / 'ggml/src/ggml-sycl/tests/q4r-split-policy.hpp').read_text()
    table = re.search(r'return \{\s*128, 41, \{ (.*?) \}\s*\};', header, re.S).group(1)
    assert [[int(x) for x in t] for t in re.findall(r'\{ (\d+), (\d+), (\d+) \}', table)] == \
        [[k, *profile[k]] for k in sorted(profile)]

    ordered = sorted(events, key=lambda e: e['host_submit_begin_us'])
    stamps = [e['host_submit_begin_us'] for e in ordered]

    def window(g, s):
        b, e = device[g][s]
        return ordered[bisect_left(stamps, b):bisect_right(stamps, e)]

    def inventory(g, s):
        return Counter((e['name'], e['metadata']) for e in window(g, s) if e['name'] in FUSED)

    # The policy rule on keys whose life the records give: first sight fused, later sights node by node.
    firsts = {s: {g - 1 for g, k in recorded if k == s} for s in keyed}
    assert all(6 in f for f in firsts.values()) and Counter(len(f) for f in firsts.values()) == {1: 31, 2: 10}
    inventories = {s: inventory(6, s) for s in device[6]}
    expand = {'norm.rms_norm_mul': 'norm.rms_norm', 'norm.add_rms_norm': 'norm.rms_norm'}
    for g in (6, 7, 32, 33):
        predicted, mode = Counter(), {}
        for s in device[g]:
            if s not in keyed:
                predicted.update(inventories[s])  # not keyed: direct and fused every step
                continue
            mode[s] = 'fused' if g in firsts[s] else 'record' if g - 1 in firsts[s] else 'replay'
            if mode[s] == 'fused':
                predicted.update(inventories[s])
            elif mode[s] == 'record':
                # Recording submits each node once; replays submit nothing to the profiler.
                for (name, meta), n in inventories[s].items():
                    if name == 'norm.rms_norm':
                        predicted[name, meta] += n
                    elif name in expand:
                        predicted[expand[name], meta] += n
        observed = Counter()
        for s in device[g]:
            observed.update(inventory(g, s))
        assert predicted == observed, (g, predicted, observed)
        totals = tuple(sum(n for (name, _), n in observed.items() if name == k) for k in FUSED)
        records_now = sum(m == 'record' for m in mode.values())
        assert records_now == sum(recorded[g, s] for s in keyed)
        print(f'Policy on plain prediction {g - 4}: {Counter(mode.values())}; predicted MUL+ADD, RMS+MUL, ADD+RMS, '
              f'RMS = {totals}' + (f' ({dict(observed)})' if g >= 32 else ''))
    print('Split policy: profile {1: 41 warmups, 2: 41 records, 27: 10 warmups, 28: 10 records} matches the header')


def f32(v):
    return struct.unpack('>f', struct.pack('>f', v))[0]


def xor32(lanes):
    # common.hpp warp_reduce_sum: only lane zero is consumed by the next reduction.
    assert len(lanes) == 32
    for mask in (16, 8, 4, 2, 1):
        lanes = [f32(lanes[i] + lanes[i ^ mask]) for i in range(mask)]
    return lanes[0]


def rounding_example():
    # Every input and the exact 48-bit product fit in binary64. Round at the two possible FP32 boundaries.
    x, gate, bias = 1 + 2**-23, 0.5 - 2**-24, -0.5
    product = f32(x * gate)
    separate = struct.pack('>f', product + bias).hex()
    contracted = struct.pack('>f', x * gate + bias).hex()
    assert (separate, contracted) == ('00000000', 'a8000000')
    print(f'Synthetic FP32: separate=0x{separate}, contracted=0x{contracted}; not the rejected operands')

    # norm.cpp: only the first subgroup has nonzero inputs in this synthetic row. Each float4
    # dot is exact here, so the order within a dot does not matter.
    squares = [0.] * 128
    squares[0] = 1.
    squares[4:7] = [2**-24] * 3
    scalar = struct.pack('>f', xor32(squares[:32])).hex()
    vector = struct.pack('>f', xor32([sum(squares[i:i + 4]) for i in range(0, 128, 4)])).hex()
    assert (scalar, vector) == ('3f800000', '3f800002')
    print(f'Synthetic RMS sum of squares before rsqrt: scalar=0x{scalar}, float4=0x{vector}')


def round_significand(n):
    # Nonnegative integer in fixed units. All nonzero partial sums in these rows are
    # normal FP32. Discard low bits with nearest-even rounding, without a binary64 detour.
    shift = n.bit_length() - 24
    if shift <= 0:
        return n
    high, low = divmod(n, 1 << shift)
    half = 1 << (shift - 1)
    return (high + int(low > half or (low == half and high & 1))) << shift


def embedding_sum(shard):
    # First shard of Qwen4-35B-A3B-Unbound v1.2 Q8_0. Only read the one pinned row.
    # Coalesced GET_ROWS multiplies a half scale and signed byte in float, not half.
    with shard.open('rb') as f:
        f.seek(555839936 + 5236 * 2176)
        row = f.read(2176)
    assert hashlib.sha256(row).hexdigest() == '070612341c6246f906feba4efd651aa744474253f041d2e4a07e9a46838be07c'
    x = [d * q for d, *qs in struct.iter_unpack('<e32b', row) for q in qs]
    bounds = rms_bounds(x)
    assert all(pair == ['3e92dd6a', '3e92dd6a'] for pair in bounds.values())
    print(f'Token 5236 first RMS sum bounds: {bounds}; not a device output')


def rms_bounds(x):
    # Choose one power-of-two denominator so that every input and square is exact.
    assert len(x) == 2048 and all(v == 0 or 2**-60 <= abs(v) < 16 for v in x)
    denominator = max(v.as_integer_ratio()[1] for v in x)
    squares = [int(v * denominator)**2 for v in x]

    def bound(group, extreme):
        # Enclose every grouping and optional FP32 rounding inside a work-item, including
        # contracted products. Addition and nearest-even rounding are monotone.
        @lru_cache(None)
        def partial(mask):
            if mask.bit_count() == 1:
                value = group[mask.bit_length() - 1]
            else:
                value = extreme(partial(i) + partial(mask ^ i) for i in range(1, mask)
                                if i & mask == i and i < (mask ^ i))
            return extreme(value, round_significand(value))

        return round_significand(partial((1 << len(group)) - 1)) / denominator**2

    # 1024 work-items; 32-wide subgroups and a second XOR reduction of their lane-zero sums.
    bounds: dict[str, list[str]] = {}
    for name, groups in [('scalar', [[squares[i], squares[i + 1024]] for i in range(1024)]),
                         ('float4', [squares[i:i + 4] for i in range(0, 2048, 4)])]:
        for extreme in (min, max):
            lanes = [bound(g, extreme) for g in groups] + [0.] * (1024 - len(groups))
            total = xor32([xor32(lanes[i:i + 32]) for i in range(0, 1024, 32)])
            bounds.setdefault(name, []).append(struct.pack('>f', total).hex())
    return bounds


def main(root, shard):
    if not __debug__:
        raise RuntimeError('run without -O')
    serial = root / 'woon-layers-1c122b28a7/serial'
    control = root / 'q4r-ple-8d264ae8b0/ple-replay'
    failed = pinned(serial / 'stderr', '01c8d9b9ef9eac165ef5f9ad875dcbf1fce9969681b7fb3e53d955de3db0df16')
    assert b'fixed-prefix: Q4R: prediction or logit drift' in failed and b'graph reuse disabled' in failed
    assert b'[SYCL-SEG-SLOT] recorded split:' not in failed
    manifest = json.loads(pinned(control / 'plain/manifest.json',
                                 '1bd7cc4b1000c76e3903743046bffca693e1a11847d2b9aa25613b161ebc313a'))
    prefix(serial, pinned(control / 'plain/rows.bin',
                          '7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf'), manifest)
    log = pinned(control / 'stderr', '20d932080310d1a87ac83c67e442539006a0da913f3781e0c5cb971c0072b52d').decode()
    assert 'RMS_NORM+MUL 0/922, ADD+RMS_NORM 0/6, MUL+ADD 0/42)' in log
    assert b'RMS_NORM+MUL 0/1065, ADD+RMS_NORM 0/7, MUL+ADD 0/82)' in failed
    prompt_counts(serial, log)
    profile = json.loads(pinned(control / 'raw.json',
                                '952829b6ac47cfa65af65864b04dd68ce1a2192803dcd42eb280f5953bab3c89'))
    decode(log, manifest, profile['raw_events'])
    split_policy(log, profile['raw_events'])
    rounding_example()
    if shard:
        assert 'label=token_embd.weight action=stage-dense layout=coalesced bytes=540344320' in log
        embedding_sum(shard)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements', type=Path)
    parser.add_argument('--shard', type=Path, help='optional first GGUF shard for offline token 5236 bounds')
    args = parser.parse_args()
    main(args.measurements, args.shard)

"""Offline Qwen4 v1.2 Q8_0 B70 roofline. No model, GPU, or third-party packages."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

pp = 1766
batches = (512, 512, 512, 230)
tg_prior = range(pp, pp + 127)  # prediction 1 came from PP
bw, xmx, ddr, pcie = 608e9, 367e12, 89.6e9, 32e9 * 16 * 128 / 130 / 8


def q(n):
    assert n % 32 == 0
    return n // 32 * 34


# Counts in matrix elements (one MAC per used element per row).
d = 2048
hc = 8192 * (260 + 256)
expert = 3 * d * 512
triplet = q(expert)
recurrent = 30 * d * (8192 + 4096 + 64 + 4096)
attention = 10 * d * (8192 + 2 * 512 + 4096)
ple = d * (8192 + d)
head = 2 * 8192 * 256 + d * 248320
router = d * (256 + 1)
indexer = 10 * d * (512 + 128)
# Other learned vectors and convolutions, including the final HC norm.
small = (81 * 8192 + 30 * (8192 * 4 + 32 * 2 + 128) + 10 * (2 * 256 + 2 * 128) + 3 * 8192) * 4 + 4 * 8192 * 2
fixed = q(80 * hc + recurrent + attention + ple + head + 40 * expert) + 4 * 40 * router + 2 * indexer + small
trunk = fixed + 40 * 256 * triplet + q(d * 248320)  # full input embeddings, excludes lazy PLE and NextN
state = 4 * (30 * (128 * 4096 + 3 * 8192) + 9 * 8192)

ffn_rows = 39 * pp + 1
expert_rows = 8 * ffn_rows
pp_ops = 2 * (pp * (recurrent + attention + ple + 40 * hc) + ffn_rows * (hc + 9 * expert) + head)
tg_ops = 2 * (recurrent + attention + ple + 80 * hc + 40 * 9 * expert + head)
pp_unique, host_unique = 8501, 2846  # archived fayu/probe, not a prediction of future routes
batch_unique = (6723, 6955, 7342, 5784)
pp_batch_triplets = sum(batch_unique)
pp_weights = fixed + pp_unique * triplet + q(603 * d + (1243 + 1447) * 8 * 128)
tg_weights = fixed + 40 * 8 * triplet + q(d + 16 * 128)


def kv_bytes(prior):
    # Contiguous sequence. Read prior selected KV and old pooled keys; append KV and raw key.
    # On pool completion read three old raw keys and write the new pooled key.
    pools, tail = divmod(prior + 1, 4)
    kv = 2048 * (min(pools, 512) * 4 + tail)  # includes this input's write
    idx = 256 * (prior // 4 + 1 + (4 if not tail else 0))
    return 10 * (kv + idx)


def roof(tokens, ops, size, compute=xmx, bandwidth=bw):
    math = tokens * compute / ops
    memory = tokens * bandwidth / size
    return math, memory, min(math, memory)


def pp_break_even():
    # Integer payload floors, not rounded times or rates. Relax placement entirely: an ideal
    # split reads any byte on either bus, no PCIe cost, unlimited CPU throughput, no rereads.
    target = 293_600_000_000_000
    base = pp_weights - pp_unique * triplet
    assert target == xmx * .8 and base == 2_544_943_104
    for label, rate, fits in [('device', bw, 5240), ('device + DDR', bw + ddr, 6124)]:
        capacity = pp_ops * int(rate) // target
        assert (capacity - base) // triplet == fits
        bits = 8 * (capacity - base) / (pp_unique * expert)
        print(f'PP 80% {label}: {capacity} B, short {pp_weights - capacity} B; '
              f'after fixed + gathers: {fits} whole Q8 triplets or {bits:.5f} bits/routed element')


def check_capture(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != '89c153b80d986b2c9269de10a4a5a74ff2313d430bc00f3bd2787283ce81493a':
        raise ValueError('expected the archived fayu/probe prompt-routes.bin')
    sets = [set() for _ in batches]
    for i, row in enumerate(struct.iter_unpack('<8i', data)):
        token, layer = divmod(i, 40)
        if layer == 39 and token != pp - 1:
            assert row == (-1,) * 8
            continue
        assert len(set(row)) == 8 and 0 <= min(row) <= max(row) < 256
        sets[token // 512].update((layer, e) for e in row)
    union = set.union(*sets)
    assert tuple(map(len, sets)) == batch_unique and len(union) == pp_unique
    assert sum(key >= (25, 204) for key in union) == host_unique
    assert sum(key >= (25, 204) for batch in sets for key in batch) == 8891
    # Count repeated identities, not repeated outputs: the input rows are different each time.
    for name, resident in [('device', True), ('host', False)]:
        groups = [{key for key in batch if (key < (25, 204)) == resident} for batch in sets]
        distinct = set.union(*groups)
        histogram = [sum(sum(key in batch for batch in groups) == n for key in distinct) for n in range(1, 5)]
        assert sum(n * count for n, count in enumerate(histogram, 1)) == sum(map(len, groups))
        adjacent = sum(len(groups[i - 1] & groups[i]) for i in range(1, len(groups)))
        repeats = sum(map(len, groups)) - len(distinct)
        assert (repeats, adjacent) == ((12258, 11812) if resident else (6045, 5814))
        print(f'fayu {name}: active in 1/2/3/4 batches={histogram}; repeated={repeats} '
              f'({repeats * triplet} B), adjacent={adjacent}, after a gap={repeats - adjacent}')
    prompt = json.loads(path.with_name('manifest.json').read_text())['settings']['prompt']
    assert len(prompt) == pp and len(set(prompt)) == 603 and 248044 not in prompt
    padded = [248044, 248044] + prompt
    for n, expected in [(2, 1243), (3, 1447)]:
        assert len({tuple(padded[i - n:i]) for i in range(3, pp + 3)}) == expected
    print('archived route and prompt census passed')


# A separate diagnostic, not route evidence. One ring leg carries one expert matrix, not a triplet.
ring_legs = (1140, 1251, 1485, 1083)
ring_matrix = q(d * 512)
prompt_h2d = (1598673212, 1724747952, 1985786360, 1356129924)


def padded_pools(fill):
    # kpool_pad reserves a sentinel even at an exact multiple of 64.
    return (fill // 4 // 64 + 1) * 64


def check_attention_inputs(graph, split, layer):
    # The unindexed D2H occurs after the indexer inputs, BEFORE compute. Check
    # consistency with the next split's prefetch, not a unique allocation identity.
    following = graph['splits'][split['split'] + 1]
    assert following['backend'] == 'CPU' and following['generation'] == graph['generation']
    query, mask = following['edges']
    assert query['consumer'] == mask['consumer'] and query['owner'] == mask['owner'] == 'SYCL0'
    assert query['tensor'] == f'Qcur-{layer}_(view)_(permuted)_(copy)'
    assert query['mode'] == 'prefetch' and query['physical'] == {}
    prefetch, = [leg for leg in split['legs'] if 'input_index' not in leg]
    assert max(e['end_ns'] for e in split['edges']) <= prefetch['ns'] <= split['compute_ns']
    assert prefetch['dir'] == 'D2H' and prefetch['bytes'] == query['bytes'] == graph['tokens'] * 8192
    assert mask['tensor'] == f'kq_mask_qsa-{layer}' and mask['mode'] == 'sync'
    assert mask['producer'] == split['split'] and mask['physical'] == {'D2H': mask['bytes']}
    copy, = following['legs']
    assert copy['input_index'] == mask['index'] and copy['dir'] == 'D2H' and copy['bytes'] == mask['bytes']
    assert mask['begin_ns'] <= copy['ns'] <= mask['end_ns']
    return prefetch['bytes'], copy['bytes']


def check_indexer(graphs):
    # Only this digest-pinned, contiguous, single-sequence replay. Count the actual
    # leg once, not the logical edge plus its physical copy. No allocator identity.
    for phase, group in [('PP', graphs[:len(batches)]), ('TG', graphs[len(batches):])]:
        fill = 0 if phase == 'PP' else pp
        edges = total = padding = wall = queries = masks = 0
        for graph in group:
            fill += graph['tokens']
            pools = padded_pools(fill)
            assert pools <= 2048 // 4
            layers = []
            for split in graph['splits']:
                for edge in split['edges']:
                    if not edge['tensor'].startswith('indexer_k-'):
                        continue
                    layer = int(edge['tensor'].split('-')[1])
                    layers.append(layer)
                    assert (edge['owner'], split['backend'], edge['mode'], edge['consumer']) == (
                        'CPU', 'SYCL0', 'sync', f'indexer_score-{layer}')
                    assert edge['split'] == split['split'] == edge['producer'] + 1
                    assert graph['generation'] == split['generation'] == edge['generation']
                    q_bytes, mask_bytes = check_attention_inputs(graph, split, layer)
                    queries += q_bytes
                    masks += mask_bytes
                    leg, = [leg for leg in split['legs'] if leg.get('input_index') == edge['index']]
                    assert split['thread'] == edge['thread'] == leg['thread']
                    assert leg['dir'] == 'H2D' and leg['bytes'] == edge['bytes'] == pools * 128 * 4
                    assert edge['physical'] == {'H2D': leg['bytes']}
                    assert edge['begin_ns'] <= leg['ns'] <= edge['end_ns']
                    edges += 1
                    total += leg['bytes']
                    padding += (pools - fill // 4) * 128 * 4
                    wall += edge['end_ns'] - edge['begin_ns']
            assert layers == list(range(3, 40, 4))
        print(f'{phase} indexer_k: {edges} edges, {total} B, padding={padding} B, '
              f'host edge wall={wall / 1e6:.3f} ms (not DMA time or savings)')
        print(f'{phase} D2H consistent with Qcur={queries} B, mask={masks} B')
        if phase == 'TG':
            # The first decode upload includes all complete prompt pools. Count it once.
            unique = (fill // 4) * 10 * 128 * 4
            print(f'TG append-only pool model: distinct={unique} B, repeated={total - padding - unique} B')


def check_transfers(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != 'ce3596a02c374fe19836fab65b24e0964090b1188ca21646b2282c63749b203e':
        raise ValueError('expected the archived ple-replay/transfers.json')
    ledger = json.loads(data)
    graphs = ledger['graphs']
    assert ledger['ctx'] == 1048576 and len(graphs) == len(batches) + len(tg_prior)
    for i, graph in enumerate(graphs):
        prompt = i < len(batches)
        assert graph['phase'] == ('prompt' if prompt else 'decode')
        assert graph['tokens'] == (batches[i] if prompt else 1)
        all_legs = [leg for split in graph['splits'] for leg in split['legs']]
        if prompt:
            assert sum(leg['bytes'] for leg in all_legs if leg['dir'] == 'H2D') == prompt_h2d[i]
        legs = [leg for leg in all_legs if leg['site'] == 'moe-stream-plan.cpp:685']
        assert len(legs) == (ring_legs[i] if prompt else 0)
        assert all(leg['dir'] == 'H2D' and leg['bytes'] == ring_matrix for leg in legs)
    check_indexer(graphs)
    print('archived ple-replay staging census passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, help='verify local fayu/probe capture and adjacent manifest.json')
    parser.add_argument('--transfers', type=Path, help='verify local ple-replay/transfers.json staging legs')
    args = parser.parse_args()
    if args.routes:
        check_capture(args.routes)
    if args.transfers:
        check_transfers(args.transfers)
    assert [padded_pools(fill) for fill in (0, 1791, 1792, 2047, 2048)] == [64, 448, 512, 512, 576]
    assert sum(batches) == pp and expert_rows == 551000
    assert triplet == 3342336 and q(128) * 160003584 == 21760487424
    assert round((trunk + 915168256) / 2**20, 1) == 36451.1  # archived NextN and total, excluding lazy table
    assert state == 66158592 and kv_bytes(0) == 23040
    assert len(tg_prior) == 127 and kv_bytes(2**20 - 1) == 713041920
    assert pp_batch_triplets == 26804 and (pp_batch_triplets - 8891) * 3 == 53739
    assert roof(100, 50, 25, 10, 1) == (20, 4, 4)
    assert pp_weights == 30958141440 and tg_weights == 3610256128
    pp_break_even()
    compute, memory, pp_peak = roof(pp, pp_ops, pp_weights)
    assert 53526.5 < .8 * compute < 53526.6 and memory < .8 * compute
    assert 134.72 < .8 * bw / tg_weights < 134.74
    print(f'trunk={trunk} fixed={fixed} state={state} triplet={triplet} expert rows={expert_rows}')
    print(f'non-Q8 PP projection ops={2 * (ffn_rows * router + pp * indexer)}')
    print(f'causal QK+AV ops={4 * 10 * 16 * 256 * pp * (pp + 1) // 2}')
    print(f'PP at 80% compute: {pp_ops / (.8 * xmx) * 1000:.3f} ms, '
          f'{pp_weights * .8 * xmx / pp_ops / 1e9:.2f} GB/s required')
    mean_kv = sum(map(kv_bytes, tg_prior)) / len(tg_prior)
    print(f'KV+index B/input={mean_kv:.2f} last-capacity-step={kv_bytes(2**20 - 1)}')
    for name, tokens, ops, size in [('PP', pp, pp_ops, pp_weights), ('TG weights', 1, tg_ops, tg_weights),
                                    ('TG + state/KV', 1, tg_ops, tg_weights + 2 * state + mean_kv)]:
        rates = roof(tokens, ops, size)
        target = min(rates) * .8
        count = pp if name == 'PP' else len(tg_prior)
        print(f'{name}: {ops} ops, {size:.2f} B; compute, memory, joint t/s at 100% then 80%:')
        for factor in (1, .8):
            print('  ', *(f'{rate * factor:.2f}' for rate in rates))
        print(f'  joint 80% for {count} inputs: {count * 1000 / target:.3f} ms')
    tg128 = sum(tg_weights + 2 * state + kv_bytes(i) for i in range(pp, pp + 128))
    print(f'128 actual TG inputs (129 predictions), 80%: {tg128 * 1000 / (.8 * bw):.3f} ms')
    for label, n in [('oracle', pp_unique - 6604), ('fixed', host_unique)]:
        print(f'{label} host B={n * triplet}, service ms at DDR, Gen5 x16, x8:',
              *(f'{n * triplet * 1000 / rate:.3f}' for rate in (ddr, pcie, pcie / 2)))
    # ple-replay H2D window legs, not inferred from fayu routes. This conditional ceiling assumes
    # the same demand transfers in the timed phase, even with perfect overlap and no packet cost.
    staged = sum(ring_legs) * ring_matrix
    link = pcie / 2  # 02:00.0 negotiated Gen5 x8
    other = sum(prompt_h2d) - staged
    assert staged == 5524881408 and other == 1140456040
    print(f'ple-replay staging alone: {1000 * staged / link:.3f} ms, at most {pp * link / staged:.2f} PP t/s; '
          f'non-ring H2D={other} B ({1000 * other / link:.3f} ms minimum)')
    for label, peak, expected in [('compute', compute, 933), ('joint', pp_peak, 1799)]:
        budget = link * pp / (.8 * peak)
        matrices = int(budget // ring_matrix)
        assert matrices == expected
        print(f'PP 80% {label} budget: {budget / 1e9:.3f} GB H2D, {matrices} matrices if nothing else crosses; '
              f'cut staged bytes by at least {100 * (1 - budget / staged):.2f}%; '
              f'after fixed non-ring H2D: {budget - other:+.0f} B')
    host = 382e6 + mean_kv
    gpu = tg_weights + 2 * state - 382e6
    print(f'later TG sensitivity: {gpu / bw * 1000:.3f} ms device, {host / ddr * 1000:.3f} ms host, '
          f'{.8 / max(gpu / bw, host / ddr):.2f} t/s at 80% of overlapped roof')


if __name__ == '__main__':
    main()

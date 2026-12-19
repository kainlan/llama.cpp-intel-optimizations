#!/usr/bin/env python3
"""Attribute a single submitter's decode census (GGML_SYCL_MOE_IDS_COPY_TRACE=3).

    python3 scripts/sycl-decode-edges.py run.err --skip 4 --details edges.jsonl

Level 2 logs support job analysis only. Level 4 adds gate observer bounds in a
separate device clock domain. Other times are host steady-clock microseconds;
job lines round to us. A split tail is the latest submitted graph on the waited
backend, not necessarily the tensor producer. A successful wait's end_ns is an
upper bound on completion, NOT a device timestamp or a removable stall. Reaper,
compute, waits and job gaps overlap; never add them. An absent host job does not
prove a device-only layer was idle. The last, still-open census is not scored.

--producer-readiness joins SET_ROWS source waits to the scheduler's source
split and first computed reader. 'bounded' means only that a successful graph
wait bounds completion from above on the host. A view or distinct buffers say
nothing about storage lifetime. Slot reuse and destination sync are separate
host calls; none of these intervals measures a transfer or device service.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from itertools import pairwise
from typing import Any

TAGS = re.compile(r'\[(MOE-(?:SPLIT|SYNC|B8|JOB-CLOCK|HOSTPATH-WAITS|GATE-PROBE)|CPU-EXPERT-POOL-(?:TRACE|JOB))\] (.*)')


def union(spans):
    result: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], b)
        else:
            result.append((a, b))
    return result


def length(spans):
    return sum(b - a for a, b in union(spans))


def overlap(left, right):
    return length(left) + length(right) - length(left + right)


def job_chain(jobs, waits):
    compute, gaps, chain, first, gates, before, after = [], [], [], [], [], [], []
    starts, gate_starts, published = [], [], []
    queued, inputs, gate_inputs = [], [], []
    has_pickup = bool(jobs) and all(j.get('pickup') is not None for j in jobs)
    missing = incomplete = 0
    for j in jobs:
        a, b = j['compute_start'], j['compute_end']
        ready, signal = j['inputs_ready'], j['signal']
        if None in (j['submit'], ready, a, b, signal):
            incomplete += 1
        if a is not None and b is not None:
            compute.append((a, b))
        if ready is not None and a is not None:
            starts.append((ready, a))
            if j['kind'] in ('gate', 'gate_up'):
                gate_starts.append((ready, a))
        if b is not None and signal is not None:
            published.append((b, signal))
    compute = union(compute)
    if waits is not None:
        waits = union(waits)

    def covered(a, b, spans):
        return sum(max(0, min(b, end) - max(a, start)) for start, end in spans)

    for prev, cur in pairwise(jobs):
        a, b, submit = prev['signal'], cur['inputs_ready'], cur['submit']
        if a is None or b is None or submit is None:
            missing += 1
            continue
        if a >= b:
            continue
        gate = cur['kind'] in ('gate', 'gate_up')
        ple = gate and prev['kind'] == 'down' and prev['layer'] == 0 and cur['layer'] == 1
        chain.append((a, b))
        if ple:
            first.append((a, b))
        elif gate:
            gates.append((a, b))
        before.append((a, min(b, submit)))
        after.append((max(a, submit), b))
        # Only count the part exposed after the preceding signal. Pickup is a host
        # stamp before the prologue; pickup to ready includes marker observation.
        pickup = cur.get('pickup')
        if pickup is not None:
            queued.append((max(a, submit), pickup))
            inputs.append((max(a, pickup), b))
            if gate:
                gate_inputs.append((max(a, pickup), b))
        gaps.append({'layer': cur['layer'], 'kind': cur['kind'], 'prev_layer': prev['layer'],
                     'prev_kind': prev['kind'], 'first_gate': ple, 'gap_us': b - a,
                     'signal_us': a, 'pickup_us': pickup, 'ready_us': b, 'compute_us': covered(a, b, compute),
                     'b8_us': None if waits is None else covered(a, b, waits),
                     'submit_lag_us': submit - a, 'ready_after_submit_us': b - max(a, submit)})
    # Remove the first gate's *time*, not just its row: other jobs can overlap it.
    def residual(spans):
        return length(spans + first) - length(first)

    return {
        'jobs': len(jobs), 'gaps': gaps, 'missing_pairs': missing, 'incomplete_jobs': incomplete,
        'pool_start_us': length(starts), 'gate_start_us': length(gate_starts), 'publish_us': length(published),
        'compute_us': length(compute), 'chain_us': length(chain), 'first_gate_us': length(first),
        'residual_us': residual(chain), 'residual_gate_us': residual(gates),
        'residual_before_submit_us': residual(before), 'residual_after_submit_us': residual(after),
        'residual_queue_us': residual(queued) if has_pickup else None,
        'residual_input_us': residual(inputs) if has_pickup else None,
        'residual_gate_input_us': residual(gate_inputs) if has_pickup else None,
        'residual_compute_us': overlap(chain, compute) - overlap(first, compute),
        'residual_b8_us': None if waits is None else overlap(chain, waits) - overlap(first, waits),
        'compute_b8_us': None if waits is None else overlap(compute, waits),
    }


def submit_tails(rows, threshold_us):
    """Expose long pre-submit unions separately from worker pickup and input waits.

    Like job_chain, subtract the first gate's entire interval even from other jobs.
    Per-kind unions may overlap; the census total is not their sum.
    """
    tails = []
    for row in rows:
        if row['missing_pairs'] or row['incomplete_jobs']:
            raise ValueError(f"incomplete jobs in census {row['token']}")
        total = row['residual_before_submit_us']
        if total <= threshold_us:
            continue
        first, spans = [], defaultdict(list)
        for gap in row['gaps']:
            start = gap['signal_us']
            if gap['first_gate']:
                first.append((start, gap['ready_us']))
            elif gap['submit_lag_us'] > 0:
                spans[gap['kind']].append((start, start + gap['submit_lag_us']))
        by_kind = {k: length(v + first) - length(first) for k, v in spans.items()}
        tails.append((row['token'], total, {k: v for k, v in by_kind.items() if v}))
    return tails


def gate_controls(rows):
    """Adjacent down-to-gate gaps, including overlap (zero). No job is not a zero-row job."""
    samples = []
    for row in rows:
        by_layer = defaultdict(list)
        for j in row['jobs_detail']:
            by_layer[j['layer']].append(j)
        zero = {}
        for layer, group in by_layer.items():
            if [j['kind'] for j in group] != ['gate', 'up', 'down']:
                continue
            counts = [j.get('rows') for j in group]
            if None not in counts and len({n == 0 for n in counts}) == 1:
                zero[layer] = counts[0] == 0
        for prev, cur in pairwise(row['jobs_detail']):
            layer = cur['layer']
            if (layer < 2 or prev['layer'] != layer - 1 or layer not in zero or layer - 1 not in zero or
                    prev['kind'] != 'down' or cur['kind'] != 'gate'):
                continue
            if prev['signal'] is not None and cur['inputs_ready'] is not None:
                gap = max(0, cur['inputs_ready'] - prev['signal'])
                samples.append((layer, zero[layer - 1], zero[layer], gap))
    return samples


def gate_probe(fields):
    """In-order device observer milestones, not copy durations or worker observation times."""
    result: dict[str, Any] = {k: int(fields[k]) for k in ('layer', 'device', 'serial', 'runs', 'ready')}
    result['act'] = fields['act']
    stages = ('submit', 'producer', 'act', 'ids', 'inputs', 'marker')
    times = [int(fields[k + '_ns']) for k in stages]
    if (not 0 <= result['serial'] < 2**32 or result['device'] < 0 or result['runs'] < 1
            or result['act'] not in ('reuse', 'staging', 'pool', 'gather') or result['ready'] not in (0, 1)
            or (not result['ready'] and times[3] != times[4]) or times[0] <= 0 or times != sorted(times)):
        raise ValueError('invalid gate probe metadata or device timestamps')
    result['bounds_ns'] = {k: b - a for k, (a, b) in zip(stages[1:], pairwise(times))}
    return result


def classify_set_rows(records):
    """Join within one submitter's split sequence, which may wrap inside a census."""
    submitted = {}
    copies = defaultdict(dict)
    operations = defaultdict(set)
    previous_end = 0
    for f, edge in records:
        split = int(f['split'])
        if 'site' in f:
            # The copy name alone can repeat across slots, views and graph runs.
            key = tuple(f.get(k) for k in ('split', 'slot', 'source_split', 'input', 'consumer', 'alias', 'view', 'user'))
            # Check all three sites before filtering. An inconsistent copy_src
            # operation must not silently remove a SET_ROWS wait from the census.
            operations[key].add(f.get('op'))
            if 'SET_ROWS' in operations[key] and len(operations[key]) != 1:
                raise ValueError(f'conflicting SET_ROWS operations {key}')
            if f.get('op') != 'SET_ROWS':
                continue
            group = copies[key]
            if f['site'] in group:
                raise ValueError(f'ambiguous SET_ROWS {key}')
            a, b = int(f['begin_ns']), int(f['end_ns'])
            if not 0 < a <= b or previous_end > a:
                raise ValueError(f'invalid SET_ROWS timestamps {key}')
            previous_end = b
            group[f['site']] = (f['backend'], edge, (b - a) / 1000)
            continue

        # MOE-SPLIT is emitted after this split's input fences and graph submission.
        submit_end = int(f['submit_end_ns']) if 'submit_end_ns' in f else None
        if submit_end is not None:
            if submit_end <= 0 or submit_end < previous_end:
                raise ValueError(f'invalid split submission time {split}')
            previous_end = submit_end
        if submitted and split <= next(reversed(submitted)):
            submitted.clear()
        for key, group in copies.items():
            if 'copy_src' not in group:
                continue
            backend, wait, _ = group['copy_src']
            if not backend.startswith('SYCL'):
                continue
            if not wait:
                raise ValueError(f'unmatched SET_ROWS source wait {key}')
            source = int(wait.get('source_split', -1))
            source_backend, stamp = submitted.get(source, (None, None))
            if source_backend != backend:
                stamp = None
            destination = f['backend'] if int(wait['split']) == split else None
            if (any(wait.get(k) in (None, '', '-') for k in ('input', 'consumer')) or
                    int(wait.get('slot', -1)) < 0 or wait.get('user') != '0' or wait.get('view') not in ('0', '1') or
                    wait.get('alias') not in ('same_addr', 'same_buffer', 'distinct_buffers', 'unknown')):
                status = 'incomplete_identity'
            elif (destination != 'CPU' or submit_end is None or list(group) != ['slot_reuse', 'copy_src', 'copy_dst'] or
                  any(group[k][0] != destination for k in ('slot_reuse', 'copy_dst'))):
                status = 'incomplete_destination'
            elif source < 0 or source >= split or stamp is None:
                status = 'unknown_source'
            elif (wait['fence'] != 'event' or wait['producer_split'] != source or
                  int(wait['submit_end_ns']) != stamp):
                status = 'unconfirmed_event'
            else:
                status = 'bounded'
            wait['readiness'] = dict(status=status, destination_backend=destination, source_submit_ns=stamp,
                                     source_completion_upper_ns=int(wait['end_ns']) if status == 'bounded' else None,
                                     bytes=None, copy_us=None, last_use_ns=None, device_us=None)
            for site in ('slot_reuse', 'copy_src', 'copy_dst'):
                wait['readiness'][site + '_us'] = group[site][2] if site in group else None
        copies.clear()
        operations.clear()
        submitted[split] = f['backend'], submit_end


def analyze(lines, skip=4, *, require_gate_probes=False, producer_readiness=False):
    """Join by host interval containment, not textual adjacency or relative device clocks."""
    closed, expected, clocks = {}, {}, {}
    probes: dict[int, dict[str, str]] = {}
    linked: set[int] = set()
    pickup_present = None
    jobs: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    waits: dict[int, list[dict[str, Any]]] = defaultdict(list)
    host_inputs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    last: dict[tuple[str, str], dict[str, str]] = {}
    pending: dict[tuple[str, str], dict[str, Any]] = {}
    records = defaultdict(list)
    for line in lines:
        if producer_readiness and ('[SYCL-ASYNC-FAILURE]' in line or '[SYCL-SYNC-DIAG]' in line):
            raise ValueError(f'failed synchronization: {line.strip()}')
        if '[MOE-GATE-DROP]' in line:
            raise ValueError('gate observer dropped evidence; cannot qualify this capture')
        match = TAGS.search(line)
        if not match:
            continue
        tag, fields = match.groups()
        pairs = re.findall(r'(\w+)=([^\s]*)', fields)
        f = dict(pairs)
        if producer_readiness and tag in ('MOE-SPLIT', 'MOE-SYNC', 'MOE-B8') and len(f) != len(pairs):
            raise ValueError(f'duplicate field in {tag}')
        if producer_readiness and tag == 'MOE-SYNC':
            # Scheduler fields are merged into B8 records. Never let them supply
            # a fence, timestamps from the driver, or a derived verdict.
            allowed = {'thread', 'backend', 'site', 'split', 'slot', 'begin_ns', 'end_ns', 'input',
                       'source_split', 'consumer', 'op', 'alias', 'view', 'user'}
            if f.keys() - allowed or (f['site'] == 'copy_src' and not f.get('op')):
                raise ValueError('invalid scheduler attribution fields')
        if producer_readiness and tag == 'MOE-B8' and 'readiness' in f:
            raise ValueError('unexpected B8 readiness verdict')
        token = int(f.get('token', -1))
        if tag == 'MOE-GATE-PROBE':
            stamp = int(f['host_submit_ns'])
            if stamp <= 0 or stamp in probes:
                raise ValueError(f'invalid or duplicate gate probe {stamp}')
            probes[stamp] = f
        elif tag == 'MOE-HOSTPATH-WAITS':
            if token in closed:
                raise ValueError('duplicate census; use a single run and submitter')
            closed[token] = int(f['B8'].split('/')[0])
        elif tag == 'CPU-EXPERT-POOL-TRACE':
            if token in expected:
                raise ValueError(f'duplicate pool summary for census {token}')
            expected[token] = int(f['stamped'])
        elif tag == 'CPU-EXPERT-POOL-JOB':
            i = int(f['job'])
            if i in jobs[token]:
                raise ValueError(f'duplicate job {token}/{i}')
            j: dict[str, Any] = {'kind': f['kind'], 'layer': int(f['layer'])}
            if 'rows' in f:
                j['rows'] = int(f['rows'])
                if j['rows'] < 0:
                    raise ValueError(f'invalid job rows {token}/{i}')
            if pickup_present is None:
                pickup_present = 'pickup' in f
            if pickup_present != ('pickup' in f) or f.get('pickup') == '-':
                raise ValueError(f'incomplete pickup trace {token}/{i}')
            fields_us = ('submit', 'pickup', 'inputs_ready', 'compute_start', 'compute_end', 'signal')
            for k in fields_us:
                if k == 'pickup' and not pickup_present:
                    j[k] = None
                else:
                    j[k] = None if f[k] == '-' else int(f[k].removesuffix('us'))
            stamps = [j[k] for k in fields_us if j[k] is not None]
            if stamps != sorted(stamps):
                raise ValueError(f'invalid job timestamps {token}/{i}')
            if 'host_submit_ns' in f:
                stamp = int(f['host_submit_ns'])
                if stamp <= 0 or stamp in linked or j['kind'] != 'gate':
                    raise ValueError(f'invalid or duplicate gate job stamp {stamp}')
                linked.add(stamp)
                j['host_submit_ns'] = stamp
            jobs[token][i] = j
        elif tag == 'MOE-JOB-CLOCK':
            if token in clocks:
                raise ValueError(f'duplicate job clock for census {token}')
            clocks[token] = f['thread'], int(f['t0_ns'])
        else:
            key = f['thread'], f['backend']
            if tag == 'MOE-SPLIT':
                last[key] = f
                if producer_readiness:
                    records[f['thread']].append((f, None))
            elif tag == 'MOE-B8':
                a, d, b = (int(f[k]) for k in ('begin_ns', 'driver_ns', 'end_ns'))
                if not a <= d <= b:
                    raise ValueError(f'invalid B8 timestamps in census {token}')
                producer = last.pop(key, {})
                edge: dict[str, Any] = dict(f, site='unattributed', producer_split=int(producer.get('split', -1)),
                                            tail=producer.get('tail'), submit_end_ns=producer.get('submit_end_ns'),
                                            gate_us=(d - a) / 1000, driver_us=(b - d) / 1000)
                waits[token].append(edge)
                pending[key] = edge
            elif f['site'] == 'host_input':
                host_inputs[key].append(f)
            else:
                reads = host_inputs.pop(key, []) if f['site'] == 'host_read' else []
                wait = pending.get(key)
                if wait and int(f['begin_ns']) <= int(wait['begin_ns']) and int(wait['end_ns']) <= int(f['end_ns']):
                    pending.pop(key)
                    wait.update({k: v for k, v in f.items() if k not in ('begin_ns', 'end_ns')})
                    if reads:
                        wait['host_inputs'] = reads
                else:
                    wait = None
                if producer_readiness and f['site'] in ('slot_reuse', 'copy_src', 'copy_dst'):
                    records[f['thread']].append((f, wait))

    if producer_readiness:
        for thread in {thread for thread, _ in clocks.values()}:
            classify_set_rows(records[thread])
    result = []
    for token in list(closed)[skip:]:
        if token not in expected or sorted(jobs[token]) != list(range(expected[token])):
            raise ValueError(f'incomplete job census {token}; use trace level 2, 3 or 4')
        spans = None
        edges = []
        if clocks or waits:
            if token not in clocks:
                raise ValueError(f'missing job clock for census {token}')
            thread, base = clocks[token]
            edges = [e for e in waits[token] if e['thread'] == thread]
            if len(edges) != closed[token]:
                raise ValueError(f'incomplete B8 census {token}: {len(edges)} of {closed[token]}')
            spans = [((int(e['begin_ns']) - base) / 1000, (int(e['end_ns']) - base) / 1000) for e in edges]
        ordered = [jobs[token][i] for i in range(expected[token])]
        if require_gate_probes or probes or linked:
            for i, job in enumerate(ordered):
                if job['kind'] != 'gate':
                    continue
                stamp = job.get('host_submit_ns', 0)
                if stamp not in probes or token not in clocks or job['submit'] is None:
                    raise ValueError(f'missing gate probe or host clock {token}/{i}')
                probe = gate_probe(probes[stamp])
                if probe['layer'] != job['layer'] or abs(stamp - clocks[token][1] - 1000 * job['submit']) > 500:
                    raise ValueError(f'mismatched gate probe {token}/{i}')
                job['gate_probe'] = probe
        result.append(dict(token=token, edges=edges, jobs_detail=ordered, **job_chain(ordered, spans)))
    if not result:
        raise ValueError('no closed censuses after warm-up')
    if require_gate_probes and not any('gate_probe' in j for r in result for j in r['jobs_detail']):
        raise ValueError('no scored gate probes after warm-up')
    if producer_readiness:
        scored = [e for row in result for e in row['edges']]
        if any(e['site'] == 'unattributed' or (e['site'] == 'copy_src' and e.get('op') == 'SET_ROWS'
                                               and 'readiness' not in e) for e in scored):
            raise ValueError('unmatched wait or missing SET_ROWS consumer submission')
        if not any('readiness' in e for e in scored):
            raise ValueError('no scored SET_ROWS source waits')
    return result


def edge_totals(rows):
    """Rank fence costs per closed census. Never substitute the last submission for an unknown source."""
    fields = ('backend', 'site', 'fence', 'source_split', 'split', 'input', 'consumer', 'op', 'alias', 'view', 'user')
    groups = defaultdict(list)
    for row in rows:
        for edge in row['edges']:
            groups[tuple(edge.get(k, '?') for k in fields)].append(edge)
    totals = []
    for key, edges in groups.items():
        totals.append(dict(zip(fields, key), calls=len(edges) / len(rows),
                           driver_us=sum(e['driver_us'] for e in edges) / len(rows),
                           gate_us=sum(e['gate_us'] for e in edges) / len(rows)))
    return sorted(totals, key=lambda g: g['driver_us'] + g['gate_us'], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', type=argparse.FileType('r'))
    parser.add_argument('--skip', type=int, default=4, help='discard first N readback censuses (default 4)')
    parser.add_argument('--details', help='write one JSON line per closed census, with individual waits and gaps')
    parser.add_argument('--rank-edges', action='store_true', help='show per-census fence costs by input and consumer')
    parser.add_argument('--producer-readiness', action='store_true', help='report SET_ROWS host completion bounds')
    parser.add_argument('--gate-controls', action='store_true', help='group adjacent gate gaps by zero-row triplets')
    parser.add_argument('--require-gate-probes', action='store_true', help='require level 4 evidence on scored gates')
    parser.add_argument('--submit-tail-us', type=int, help='show censuses above this pre-submit union, by destination kind')
    args = parser.parse_args()
    if args.skip < 0:
        parser.error('--skip must be nonnegative')
    if args.submit_tail_us is not None and args.submit_tail_us < 0:
        parser.error('--submit-tail-us must be nonnegative')
    try:
        rows = analyze(args.log, args.skip, require_gate_probes=args.require_gate_probes,
                       producer_readiness=args.producer_readiness)
        tails = submit_tails(rows, args.submit_tail_us) if args.submit_tail_us is not None else []
    except (KeyError, ValueError) as err:
        parser.error(f'invalid trace: {err}')
    if args.details:
        try:
            with open(args.details, 'x') as out:
                for row in rows:
                    print(json.dumps(row), file=out)
        except OSError as err:
            parser.error(str(err))
    print('Host census unions; overlapping measures, not additive or removable time.')
    for key in rows[0]:
        if key in ('token', 'edges', 'gaps', 'jobs_detail') or any(row[key] is None for row in rows):
            continue
        values = sorted(row[key] for row in rows)
        print(f'{key} n={len(values)} mean={statistics.mean(values):.2f} median={statistics.median(values):.2f} '
              f'p95={values[int(.95*len(values))]:.2f}')
    sites = defaultdict(list)
    for row in rows:
        for edge in row['edges']:
            sites[edge['site'], edge['fence']].append(edge)
    for (site, fence), group in sites.items():
        gate = sum(e['gate_us'] for e in group) / len(rows)
        driver = sum(e['driver_us'] for e in group) / len(rows)
        print(f'{site} {fence} calls/census={len(group)/len(rows):.2f} gate_us/census={gate:.2f} '
              f'driver_us/census={driver:.2f}')
    if args.submit_tail_us is not None:
        print(f'submit tails n={len(tails)}/{len(rows)} total_us={sum(t[1] for t in tails)}')
        for token, total, by_kind in tails:
            print(f'submit tail token={token} union_us={total}', *(f'{k}_us={v}' for k, v in sorted(by_kind.items())))
    probes = [job['gate_probe'] for row in rows for job in row['jobs_detail'] if 'gate_probe' in job]
    if probes:
        print('Device observer gaps (ns), not host wait components or kernel durations.')
        for key in probes[0]['bounds_ns']:
            values = sorted(p['bounds_ns'][key] for p in probes)
            print(f'gate {key} n={len(values)} median_ns={statistics.median(values):.1f} '
                  f'p95_ns={values[int(.95*len(values))]}')
    if args.gate_controls:
        groups = defaultdict(list)
        for _, previous, current, gap in gate_controls(rows):
            groups[previous, current].append(gap)
        if not groups:
            print('gate controls unavailable: no complete adjacent triplets')
        for (previous, current), gaps in sorted(groups.items()):
            print(f'gate prev_zero={previous} current_zero={current} n={len(gaps)} '
                  f'mean_us={statistics.mean(gaps):.2f} median_us={statistics.median(gaps):.2f}')
    if args.producer_readiness:
        print('SET_ROWS host waits only; no transfer, device time, last use or removable wait inferred.')
        for row in rows:
            for edge in row['edges']:
                if 'readiness' in edge:
                    fields = ('token', 'backend', 'source_split', 'input', 'split', 'consumer', 'slot',
                              'alias', 'view', 'fence', 'gate_us', 'driver_us')
                    print('SET_ROWS', *(f'{k}={edge.get(k, "?")}' for k in fields),
                          *(f'{k}={v if v is not None else "?"}' for k, v in edge['readiness'].items()))
    if args.rank_edges:
        for group in edge_totals(rows):
            print('edge', ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in group.items()))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replay a single test-fixed-prefix layers capture with prompt-routes.bin.

Example for uniform IQ4_NL triplets (use the run's own device_slots and K):
  python3 scripts/replay-sycl-moe-swap.py DIR --spread-slots 4926 \
      --triplet-bytes 2764800 --prompt-gate 1.69 --period 16 --cap 16

All policies start from the same unranked spread placement. Freeze ranks only
prompt counts, retaining incumbents on ties. Capped uses the same startup
(optionally capped) then the decode rule with a smaller global swap budget.
Current models moe-swap-policy.hpp defaults, including the first decode in the
prompt gate. As in moe-swap-driver.hpp, evict AFTER graph t, admit AFTER t+1;
the new experts can first hit at t+2. A horizon includes its trailing boundary,
not a hypothetical drain. PP is not a decode step. Host jobs count layer-steps
with at least one miss, not actual kernel submissions.

Assume every triplet is swappable and all moves succeed. Optional scenario prices
are exposed completion time per triplet per direction, remap per transaction
and savings per eliminated layer-job. Do not substitute copy submit time or
count overlapped work twice. Insufficient room invalidates the scenario rather
than modeling retries. Compare untraced matched runs before accepting any win.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

prefix = importlib.import_module('compare-fixed-prefix')


def read_capture(path):
    # Reuse the v1 shape, token history, EOG and exact row-size checks for either arm.
    replay = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))['replay']
    prefix.require(type(replay) is bool, 'invalid replay flag')
    doc = prefix.manifest(path, replay)
    s = doc['settings']
    layers, used, experts = s['layers'], s['used'], s['experts']
    prefix.require(layers > 0, 'need a layers capture')
    prefix.require(doc['targets'] == doc['greedy'], 'divergent fixed prefix')
    prefix.require(len(doc['targets']) > 1, 'no decode steps')

    def read_ids(stream, allow_missing=False):
        ids = tuple(prefix.read(stream, used, 'i'))
        if allow_missing and ids == (-1,) * used:
            return ()
        prefix.require(len(set(ids)) == used and all(0 <= e < experts for e in ids),
                       f'{stream.name}: invalid or duplicate expert IDs')
        return ids

    prompt: list[Counter[int]] = [Counter() for _ in range(layers)]
    last: list[tuple[int, ...]] = []
    n_prompt = len(s['prompt'])
    missing = 0
    routes = path / 'prompt-routes.bin'
    prefix.require(routes.stat().st_size == n_prompt * layers * used * 4, 'wrong prompt-routes.bin size')
    with routes.open('rb') as stream:
        for t in range(n_prompt):
            last = []
            for layer, counts in enumerate(prompt):
                # Output gather can trim only earlier PP rows of the final layer.
                ids = read_ids(stream, t < n_prompt - 1 and layer == layers - 1)
                missing += not ids
                counts.update(ids)
                last.append(ids)

    decode = []
    with (path / 'rows.bin').open('rb') as stream:
        for step, greedy in enumerate(doc['greedy']):
            logits = prefix.read(stream, s['vocab'])
            prefix.require(logits.index(max(logits)) == greedy, 'greedy ID does not match logits')
            row = []
            for _ in range(layers):
                prefix.read(stream, s['width'])
                row.append(read_ids(stream))
            if step == 0:
                prefix.require(row == last, 'final prompt routes differ from rows.bin')
            else:
                decode.append(row)
    return s, prompt, missing, decode


def proposals(usage, resident, minimum, margin, cap):
    # Same tie breaks as moe_swap_collect_block and moe_swap_proposal_before.
    pairs = []
    for layer, (counts, here) in enumerate(zip(usage, resident)):
        hosts = sorted((-u, e) for e, u in counts.items() if u >= minimum and e not in here)
        victims = sorted((counts[e], e) for e in here)
        for (negative, incoming), (cold, outgoing) in zip(hosts, victims):
            if -negative < cold + margin:
                break
            pairs.append((negative + cold, incoming, layer, outgoing))
    return sorted(pairs)[:cap]


@dataclass
class Movement:
    evicted: int = 0
    admitted: int = 0
    transactions: int = 0
    peak: int = 0

    def snapshot(self, size):
        return {
            'evicted': self.evicted, 'admitted': self.admitted, 'pending': self.evicted - self.admitted,
            'transactions': self.transactions, 'peak_transient_host_bytes': self.peak * size,
            'd2h_bytes': self.evicted * size, 'h2d_bytes': self.admitted * size,
        }


def scenario(movement, saved, args):
    # The high-water batch, not cumulative payload, consumes transient pinned room.
    result = {}
    if args.pinned_triplet_bytes is not None:
        peak = movement.peak * args.pinned_triplet_bytes
        result['peak_pinned_bytes'] = peak
        if args.host_room_bytes is not None:
            result['fits_host_room'] = peak <= args.host_room_bytes
    if args.cost_us is not None:
        evict, admit, remap, job = args.cost_us
        transfer = evict * movement.evicted + admit * movement.admitted
        mapping = remap * movement.transactions
        cost = transfer + mapping
        net = job * saved - cost
        prefix.require(math.isfinite(net) and math.isfinite(cost), 'scenario price overflow')
        result.update(movement_us=transfer, remap_us=mapping, net_us=net,
                      break_even_us_per_job=cost / saved if saved > 0 else None)
    return result


def simulate(policy, slots, prompt, decode, horizons, args):
    resident = [set(range(n)) for n in slots]
    usage = [counts.copy() for counts in prompt]
    period, cap = (4, 96) if policy == 'current' else (args.period, args.cap)
    pending: list[tuple[float, int, int, int]] = []
    movement = Movement()
    startup = movement.snapshot(args.triplet_bytes)
    pairs = hits = jobs = eliminated = created = 0
    for step, row in enumerate(decode, 1):
        # Score before observing this graph. Compare job presence on the very same layer-step.
        for layer, ids in enumerate(row):
            found = sum(e in resident[layer] for e in ids)
            host = found < len(ids)
            baseline_host = any(e >= slots[layer] for e in ids)
            pairs += len(ids)
            hits += found
            jobs += host
            eliminated += baseline_host and not host
            created += host and not baseline_host
            usage[layer].update(ids)

        if pending:
            # No periodic proposals or decay while a previous batch is in flight.
            for _, incoming, layer, _ in pending:
                resident[layer].add(incoming)
            movement.admitted += len(pending)
            movement.transactions += 1
            pending = []
        else:
            if step == 1 and policy in ('freeze', 'capped'):
                limit = args.startup_cap if policy == 'capped' else None
                pending = proposals(prompt, resident, 1, 1, limit)
            elif step == 1 and policy == 'current' and args.prompt_gate > 0:
                gate = max(1.5, args.prompt_gate)
                pending = proposals(usage, resident, gate, gate, None)
            elif policy in ('current', 'capped') and step % period == 0:
                pending = proposals(usage, resident, 2, 1.5, cap)
                for counts in usage:
                    for e in counts:
                        value = counts[e] * 0.7
                        counts[e] = value if value >= 1e-12 else 0.0
            if pending:
                for _, _, layer, outgoing in pending:
                    resident[layer].remove(outgoing)
                movement.evicted += len(pending)
                movement.transactions += 1
                movement.peak = max(movement.peak, len(pending))

        if step <= 2:
            startup = movement.snapshot(args.triplet_bytes)
        if step in horizons:
            horizons[step][policy] = {
                'pairs': pairs, 'hits': hits, 'hit_rate': hits / pairs,
                'host_jobs': jobs, 'host_jobs_per_step': jobs / step,
                'jobs_eliminated': eliminated, 'jobs_created': created, 'net_jobs_saved': eliminated - created,
                'startup': startup, 'movement': movement.snapshot(args.triplet_bytes),
                'scenario': scenario(movement, eliminated - created, args),
            }


def replay(args):
    s, prompt, missing, decode = read_capture(args.capture)
    layers = s['layers']
    prefix.require(0 <= args.spread_slots <= layers * s['experts'], 'invalid --spread-slots')
    base, extra = divmod(args.spread_slots, layers)
    slots = [base + (layer < extra) for layer in range(layers)]
    steps = len(decode)
    requested = set(args.horizons)
    horizons: dict[int, dict[str, object]] = {h: {} for h in sorted(requested | {steps}) if h <= steps}
    for policy in ('no_swap', 'freeze', 'capped', 'current'):
        simulate(policy, slots, prompt, decode, horizons, args)
    return {
        'decode_steps': steps, 'prompt_tokens': len(s['prompt']), 'prompt_missing_last_layer': missing,
        'experts': s['experts'], 'used': s['used'], 'slots_per_layer': slots, 'triplet_bytes': args.triplet_bytes,
        'prompt_gate': args.prompt_gate, 'startup_cap': args.startup_cap, 'period': args.period, 'cap': args.cap,
        'missing_horizons': sorted(requested - horizons.keys()), 'horizons': horizons,
        'basis': 'simulated unranked spread; all moves succeed; startup = first two decode boundaries',
        'pinned_triplet_bytes': args.pinned_triplet_bytes, 'host_room_bytes': args.host_room_bytes,
        'scenario_cost_us': dict(zip(('evict', 'admit', 'remap', 'job'), args.cost_us or [])),
        'measured_migration_ms': None, 'measured_wall_ms': None,
        'decision': 'hold: no measured completion, remap, host-room cost or matched cumulative wall',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--spread-slots', type=int, required=True, help='total unranked device triplets')
    parser.add_argument('--triplet-bytes', type=int, required=True, help='gate + up + down for one expert')
    parser.add_argument('--prompt-gate', type=float, required=True, help='current K (0 disables prompt gate)')
    parser.add_argument('--period', type=int, default=16, help='capped policy decode period')
    parser.add_argument('--cap', type=int, default=16, help='global pairs per capped periodic boundary')
    parser.add_argument('--startup-cap', type=int, help='global pairs at capped startup (default: same as freeze)')
    parser.add_argument('--pinned-triplet-bytes', type=int, help='actual host charge including alignment')
    parser.add_argument('--host-room-bytes', type=int, help='transient room available at every boundary')
    parser.add_argument('--cost-us', type=float, nargs=4, metavar=('EVICT', 'ADMIT', 'REMAP', 'JOB'),
                        help='hypothetical non-overlapping costs, not measurements')
    parser.add_argument('--horizons', type=int, nargs='+', default=[32, 128, 512],
                        help='decode steps; actual final step always included')
    args = parser.parse_args()
    if args.cost_us and any(not math.isfinite(v) or v < 0 for v in args.cost_us):
        parser.error('--cost-us values must be finite and nonnegative')
    if args.pinned_triplet_bytes is not None and args.pinned_triplet_bytes < args.triplet_bytes:
        parser.error('--pinned-triplet-bytes cannot be smaller than the payload')
    if args.host_room_bytes is not None and (args.pinned_triplet_bytes is None or args.host_room_bytes < 0):
        parser.error('--host-room-bytes must be nonnegative and requires --pinned-triplet-bytes')
    if not math.isfinite(args.prompt_gate) or args.prompt_gate < 0:
        parser.error('--prompt-gate must be finite and nonnegative')
    if args.triplet_bytes <= 0 or args.period <= 0 or min(args.horizons) <= 0:
        parser.error('--triplet-bytes, --period and --horizons must be positive')
    if args.cap < 0 or (args.startup_cap is not None and args.startup_cap < 0):
        parser.error('--cap and --startup-cap must be nonnegative')
    try:
        report = replay(args)
    except (ValueError, KeyError, TypeError, EOFError, OSError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

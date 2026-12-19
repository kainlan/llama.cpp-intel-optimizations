"""Compare test-fixed-prefix captures. Exit 0 exact, 1 observed drift, 2 invalid.

No tolerance, acceptance threshold or implicit truncation to the shorter arm.
Step 0 predicts the first continuation token from the whole prompt. Position is
that of the last input token, not the predicted token. See docs/backend/fixed-prefix.md.
"""

import argparse
import array
import hashlib
import json
import re
import math
import statistics
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_ids(ids, size, name):
    require(type(ids) is list and ids and all(type(i) is int and 0 <= i < size for i in ids),
            f'invalid {name} IDs')


def unique_fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate JSON field')
    return result


def manifest(path, replay):
    doc = json.loads((path / 'manifest.json').read_text(encoding='utf-8'), object_pairs_hook=unique_fields)
    require(type(doc['version']) is int and doc['version'] == 1 and doc['replay'] is replay,
            f'{path}: wrong format or arm')
    s = doc['settings']
    require(isinstance(s['model'], str) and s['model'] and type(s['warmup']) is bool, 'invalid settings')
    for key in ('vocab', 'cap', 'batch', 'ubatch', 'ctx', 'threads', 'threads_batch',
                'layers', 'width', 'experts', 'used'):
        require(type(s[key]) is int and 0 <= s[key] <= 2**31 - 1, f'invalid {key}')
    require(s['vocab'] >= 2 and 0 < s['ubatch'] <= s['batch'] and min(s['threads'], s['threads_batch']) > 0,
            'invalid shape')
    if s['layers']:
        require(s['width'] > 0 and 0 < s['used'] <= s['experts'], 'invalid trace shape')
    else:
        require(s['width'] == s['used'] == s['experts'] == 0, 'unexpected trace shape')
    check_ids(s['prompt'], s['vocab'], 'prompt')
    if 'prefill_rows' in s:
        rows = s['prefill_rows']
        require(type(rows) is int and rows == min(len(s['prompt']), s['ubatch']) and s['layers'] >= 2,
                'invalid prefill shape')
    for key in ('targets', 'greedy'):
        check_ids(doc[key], s['vocab'], key)
    steps = len(doc['targets'])
    require(steps == len(doc['greedy']) and steps <= s['cap'] and len(s['prompt']) + s['cap'] - 1 <= s['ctx'],
            'invalid capture length')
    require(type(doc['eog']) is bool and (doc['eog'] or steps == s['cap']), 'unfinished capture')
    eog = s['eog_ids']
    if eog != []:
        check_ids(eog, s['vocab'], 'EOG')
    require(sorted(set(eog)) == eog and not set(eog).intersection(doc['targets'][:-1]) and
            (doc['targets'][-1] in eog) == doc['eog'], 'invalid EOG history')
    if not replay:
        require(doc['targets'] == doc['greedy'], 'reference is not greedy')
    row_size = 4 * (s['vocab'] + s['layers'] * (s['width'] + s['used']))
    require((path / 'rows.bin').stat().st_size == steps * row_size, f'{path}: truncated or trailing data')
    return doc


def read(stream, count, code='f'):
    values = array.array(code)
    require(values.itemsize == 4, 'expected 32-bit float and int')
    values.fromfile(stream, count)
    if sys.byteorder != 'little':
        values.byteswap()
    if code == 'f':
        require(all(map(math.isfinite, values)), f'{stream.name}: nonfinite value')
    return values


def top_two(row, greedy):
    # max returns the lowest ID in a tie, like std::max_element in the probe.
    first = max(range(len(row)), key=row.__getitem__)
    require(first == greedy, 'stored greedy ID does not match logits')
    second = max((i for i in range(len(row)) if i != first), key=row.__getitem__)
    return {'ids': [first, second], 'logits': [row[first], row[second]], 'margin': row[first] - row[second]}


def delta(a, b):
    peak = total = 0.0
    for x, y in zip(a, b):
        diff = abs(x - y)
        peak = max(peak, diff)
        total += diff * diff
    return {'max_abs': peak, 'rms': math.sqrt(total / len(a))}


def can_crop_route(settings, pos, layer):
    # common_batch_get_one requests the last token of each logical decode, not just the last prompt token.
    return (layer == settings['layers'] - 1 and pos + 1 < len(settings['prompt']) and
            (pos + 1) % settings['batch'] != 0)


def compare_prompt_routes(ref, arm, settings, report):
    paths = [directory / 'prompt-routes.bin' for directory in (ref, arm)]
    if not any(path.exists() for path in paths):
        return None, None  # legacy layers or plain capture
    layers, used = settings['layers'], settings['used']
    tokens = len(settings['prompt'])
    require(layers and all(path.stat().st_size == 4 * tokens * layers * used for path in paths),
            'missing or malformed prompt routes')
    first = None
    last = []
    first_rank = first_set = None
    with paths[0].open('rb') as a, paths[1].open('rb') as b:
        for pos in range(tokens):
            for layer in range(layers):
                pair = [list(read(stream, used, 'i')) for stream in (a, b)]
                for ids in pair:
                    if can_crop_route(settings, pos, layer) and ids == [-1] * used:
                        continue  # cropped layer, no prediction requested here
                    check_ids(ids, settings['experts'], 'prompt expert')
                    require(len(set(ids)) == used, 'duplicate prompt expert')
                if pair[0] != pair[1]:
                    if first is None:
                        first = dict(position=pos, layer=layer, reference=pair[0], candidate=pair[1])
                    if pos < settings.get('prefill_rows', 0):
                        key = (layer, pos)
                        if first_rank is None or key < first_rank:
                            first_rank = key
                        if (first_set is None or key < first_set) and set(pair[0]) != set(pair[1]):
                            first_set = key
                if pos == tokens - 1:
                    last.append(pair)
    if 'prefill_rows' in settings:
        for kind, change in (('rank', first_rank), ('set', first_set)):
            report[f'first_prefill_{kind}_delta'] = {'layer': change[0], 'position': change[1]} if change else None
    return first, last


def compare_prefill(ref, arm, settings):
    paths = [directory / 'prefill.bin' for directory in (ref, arm)]
    if 'prefill_rows' not in settings:
        require(not any(path.exists() for path in paths), 'unexpected prefill data')
        return None
    rows, layers, width = settings['prefill_rows'], settings['layers'], settings['width']
    require(all(path.stat().st_size == 4 * rows * width * (layers - 1) for path in paths),
            'truncated or trailing prefill data')
    # The final layer can be cropped to zero rows. Compare in graph order before the tail,
    # not token-major order: a change at any position can affect later attention layers.
    first = None
    with paths[0].open('rb') as a, paths[1].open('rb') as b:
        for layer in range(layers - 1):
            for pos in range(rows):
                x, y = read(a, width), read(b, width)
                if (first is None or first['layer'] == layer) and x != y:
                    if first is None:
                        first = {'layer': layer, 'position': pos, 'changed_rows': 0, **delta(x, y)}
                    first['changed_rows'] += 1
    return first


def timing(doc):
    # Legacy captures have neither field. Always report raw arms, never a speed ratio.
    if 'startup_us' not in doc and 'elapsed_us' not in doc:
        return None
    startup, elapsed = doc.get('startup_us'), doc.get('elapsed_us')
    require(type(startup) is int and 0 <= startup < 2**63, 'invalid startup time')
    require(type(elapsed) is list and len(elapsed) == len(doc['targets']) and
            all(type(t) is int and 0 < t < 2**63 for t in elapsed) and
            all(a < b for a, b in zip(elapsed, elapsed[1:])), 'invalid cumulative times')
    # Step 0 is prefill. Exclude the first four decode intervals, not four predictions.
    later = sorted(b - a for a, b in zip(elapsed[4:], elapsed[5:]))
    return {'startup': startup, 'first_logits': elapsed[0],
            'cumulative': {str(n): elapsed[n - 1] for n in (32, 128, 512) if n <= len(elapsed)},
            'later_count': len(later), 'later_median': statistics.median(later) if later else None,
            'later_p95': later[95 * len(later) // 100] if later else None}


def evidence(path, settings, mode):
    observed = 'prefill' if 'prefill_rows' in settings else 'layers' if settings['layers'] else 'plain'
    require(mode == observed, f'{path}: expected {mode} capture, got {observed}')
    doc = json.loads((path / 'evidence.json').read_text(encoding='utf-8'), object_pairs_hook=unique_fields)
    fields = {'build', 'prompt', 'placement', 'instrumentation', 'manifest'}
    require(type(doc) is dict and doc.keys() == fields | {'shards'}, f'{path}: invalid evidence fields')
    require(type(doc['shards']) is list and doc['shards'], f'{path}: expected ordered shard digests')
    for digest in [doc[key] for key in fields] + doc['shards']:
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'{path}: invalid SHA-256')
    require(doc.pop('manifest') == hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest(),
            f'{path}: evidence does not belong to capture')
    return doc


def same_bytes(left, right):
    # Do not use metadata-based comparisons: equal-sized files can also have the same mtime.
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            chunk = a.read(1024 * 1024)
            if chunk != b.read(1024 * 1024):
                return False
            if not chunk:
                return True


def compare(ref, arm, qualify=None):
    left = manifest(ref, False)
    right = manifest(arm, True)
    for key in ('settings', 'targets', 'eog'):
        require(left[key] == right[key], f'different {key}: not a matched replay')
    s = left['settings']
    if qualify:
        reference = evidence(ref, s, qualify)
        candidate = evidence(arm, right['settings'], qualify)
        for key in reference:
            require(reference[key] == candidate[key], f'different {key}: not a matched replay')
    report = {'first_flip': None, 'first_logit_delta': None, 'first_layer_delta': None, 'first_route_delta': None,
              'layers_observed': bool(s['layers']), 'eog': left['eog'], 'steps': []}
    report['timing_us'] = {'reference': timing(left), 'candidate': timing(right)}
    report['first_prefill_delta'] = compare_prefill(ref, arm, s)
    report['first_prompt_route_delta'], last = compare_prompt_routes(ref, arm, s, report)
    report['prompt_routes_observed'] = last is not None
    require(last is not None or 'prefill_rows' not in s, 'missing prefill route history')
    if qualify:
        require(qualify == 'plain' or last is not None, 'qualification requires prompt routes')
        files = ['rows.bin']
        if last is not None:
            files.append('prompt-routes.bin')
        if qualify == 'prefill':
            files.append('prefill.bin')
        report['exact_files'] = {name: same_bytes(ref / name, arm / name) for name in files}
    with (ref / 'rows.bin').open('rb') as a, (arm / 'rows.bin').open('rb') as b:
        for i, target in enumerate(left['targets']):
            x, y = read(a, s['vocab']), read(b, s['vocab'])
            predicted = right['greedy'][i]
            step = {'step': i, 'position': len(s['prompt']) - 1 + i, 'target': target,
                    'reference': top_two(x, target), 'candidate': top_two(y, predicted),
                    'logit_delta': delta(x, y), 'layer_delta': None, 'route_delta': None}
            if predicted != target and report['first_flip'] is None:
                report['first_flip'] = i
            if step['logit_delta']['max_abs'] and report['first_logit_delta'] is None:
                report['first_logit_delta'] = i
            for layer in range(s['layers']):
                x, y = read(a, s['width']), read(b, s['width'])
                if step['layer_delta'] is None and x != y:
                    step['layer_delta'] = dict(layer=layer, **delta(x, y))
                    if report['first_layer_delta'] is None:
                        report['first_layer_delta'] = {'step': i, 'layer': layer}
                rx, ry = [list(read(stream, s['used'], 'i')) for stream in (a, b)]
                if i == 0 and last is not None:
                    require(last[layer] == [rx, ry], 'prompt routes disagree with first prediction')
                for ids in (rx, ry):
                    check_ids(ids, s['experts'], 'expert')
                    require(len(set(ids)) == len(ids), 'duplicate expert')
                if step['route_delta'] is None and rx != ry:
                    step['route_delta'] = {'layer': layer, 'reference': rx, 'candidate': ry}
                    if report['first_route_delta'] is None:
                        report['first_route_delta'] = {'step': i, 'layer': layer}
            report['steps'].append(step)
        require(not a.read(1) and not b.read(1), 'trailing data')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--qualify', choices=('plain', 'layers', 'prefill'),
                        help='require matched evidence.json and byte-identical files for this capture mode')
    args = parser.parse_args()
    try:
        report = compare(args.reference, args.candidate, args.qualify)
    except (ValueError, KeyError, TypeError, EOFError, OSError, OverflowError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    drift = any(value is not None for name, value in report.items() if name.startswith('first_'))
    return int(drift or not all(report.get('exact_files', {}).values()))


if __name__ == '__main__':
    sys.exit(main())

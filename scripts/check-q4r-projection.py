"""Check Q4R layers against historical plain logits, with optional real layers replay.

Offline only. A pass is not proof of provenance, placement, submissions, or speed.
The first invocation takes only the reference. Never create a synthetic replay.
"""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

prefix = importlib.import_module('compare-fixed-prefix')
require = prefix.require

# docs/backend/data/qwen-tp42-qualification.md (ra16) and docs/backend/fixed-prefix.md.
# ra16 is the tb16 token/settings oracle. Only the logit bytes come from tb4 wallref.
RA16_SHA = '9695f282b0cb0774f351e1c712e20fc40a4ad8af24bfcae20c281d79925af5ec'
ROWS_SHA = '7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf'
PROMPT_SHA = '30a9430524da628c979d9a8d2b03d18625e420901af116ea89e630e040b606c6'
TRACE = {'layers': 40, 'width': 8192, 'experts': 256, 'used': 8}  # full four-channel residual


def route(stream, settings, cropped=False):
    used = settings['used']
    ids = list(prefix.read(stream, used, 'i'))
    if cropped:
        require(ids == [-1] * used, f'{stream.name}: expected cropped final layer')
    else:
        prefix.check_ids(ids, settings['experts'], 'expert')
        require(len(set(ids)) == used, f'{stream.name}: duplicate expert')
    return ids


def prompt_tail(path, settings):
    tokens, layers = len(settings['prompt']), settings['layers']
    require(path.stat().st_size == 4 * tokens * layers * settings['used'], f'{path}: wrong route size')
    with path.open('rb') as stream:
        last = []
        for pos in range(tokens):
            # This Qwen4 graph crops every unrequested final-layer row, not just an optional subset.
            last = [route(stream, settings, prefix.can_crop_route(settings, pos, layer)) for layer in range(layers)]
        return last


def check_arm(path, replay, history, wallref):
    prefill = path / 'prefill.bin'
    require(not prefill.exists() and not prefill.is_symlink(), f'{path}: unexpected prefill data')
    doc = prefix.manifest(path, replay)
    settings = doc['settings']
    require(settings == dict(history['settings'], **TRACE), f'{path}: settings differ from traced ra16 contract')
    require(doc['targets'] == doc['greedy'] == history['targets'] and not doc['eog'],
            f'{path}: prediction history differs from ra16')
    require(doc.keys() == history.keys() and prefix.timing(doc) is not None, f'{path}: incomplete v1 manifest')
    steady = doc['prefill_steady_us']
    require(type(steady) is int and 0 < steady < 2**63, f'{path}: invalid prefill timestamp')
    evidence = prefix.evidence(path, settings, 'layers')
    require(evidence['prompt'] == PROMPT_SHA, f'{path}: wrong prompt SHA-256')
    require(len(evidence['shards']) == len(set(evidence['shards'])) == 2, f'{path}: expected two distinct shards')

    tail = prompt_tail(path / 'prompt-routes.bin', settings)
    projection = hashlib.sha256()
    with (path / 'rows.bin').open('rb') as rows, wallref.open('rb') as plain:
        for step, greedy in enumerate(doc['greedy']):
            logits = prefix.read(rows, settings['vocab'])
            prefix.top_two(logits, greedy)  # finite values, lowest-ID tie break
            if sys.byteorder != 'little':
                logits.byteswap()  # recover the exact on-disk representation, including signed zero
            data = logits.tobytes()
            require(data == plain.read(len(data)), f'{path}: step {step} logit bytes differ from wallref')
            projection.update(data)
            for layer in range(settings['layers']):
                prefix.read(rows, settings['width'])  # every captured residual must be finite
                ids = route(rows, settings)
                if step == 0:
                    require(ids == tail[layer], f'{path}: layer {layer} prompt tail disagrees with first prediction')
        require(not plain.read(1) and not rows.read(1), 'trailing logit or trace bytes')
    # Equality at every step and simultaneous EOF bind this digest to both files.
    require(projection.hexdigest() == ROWS_SHA, f'{path}: projected logits fail historical SHA-256')


def check(ra16, wallref, reference, replay=None):
    # The archived grouped manifest is immutable. No adjacent grouped rows or sidecar are required.
    raw = ra16.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RA16_SHA, 'wrong ra16 manifest SHA-256')
    history = json.loads(raw, object_pairs_hook=prefix.unique_fields)
    check_arm(reference, False, history, wallref)
    if replay is not None:
        check_arm(replay, True, history, wallref)
        for name in ('rows.bin', 'prompt-routes.bin'):
            require(not (reference / name).samefile(replay / name), f'shared {name} is not independent evidence')
        report = prefix.compare(reference, replay, qualify='layers')
        require(report['exact_files'] == {'rows.bin': True, 'prompt-routes.bin': True} and
                all(value is None for name, value in report.items() if name.startswith('first_')),
                'layers parity failed: rows or ordered routes differ')
    return {'arms': 1 if replay is None else 2, 'steps': len(history['targets']), 'projected_sha256': ROWS_SHA}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ra16', required=True, type=Path, help='archived tp42-ra16/logs/grouped/manifest.json')
    parser.add_argument('--wallref', required=True, type=Path, help='archived tp42-capture/logs/wallref/rows.bin')
    parser.add_argument('reference', type=Path, help='serial-reference layers directory')
    parser.add_argument('replay', nargs='?', type=Path, help='optional tiled-replay layers directory')
    args = parser.parse_args()
    try:
        result = check(args.ra16, args.wallref, args.reference, args.replay)
    except (ValueError, KeyError, TypeError, EOFError, OSError, OverflowError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == '__main__':
    main()

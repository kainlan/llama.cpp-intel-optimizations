"""Tiny offline Q4R v1 captures. Neither models nor private archives are required."""

import hashlib
import importlib
import json
import struct
from pathlib import Path

import pytest

TRACE = {'layers': 2, 'width': 2, 'experts': 4, 'used': 2}
LOGITS = [struct.pack('<4f', *row) for row in ((1, 1, 0, -1), (0, 2, 1, -1))]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record(path, doc, **changes):
    manifest = json.dumps(doc).encode()
    (path / 'manifest.json').write_bytes(manifest)
    evidence = {'manifest': digest(manifest), 'prompt': 'a' * 64, 'shards': ['b' * 64, 'c' * 64],
                'build': 'd' * 64, 'placement': 'e' * 64, 'instrumentation': 'f' * 64}
    evidence.update(changes)
    (path / 'evidence.json').write_text(json.dumps(evidence))


def mutate(path, offset, fmt, *values):
    with path.open('r+b') as stream:
        stream.seek(offset)
        stream.write(struct.pack('<' + fmt, *values))


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    gate = importlib.import_module('check-q4r-projection')
    history, wallref = tmp_path / 'ra16.json', tmp_path / 'wallref.bin'
    settings = {'model': 'tiny', 'vocab': 4, 'prompt': [0, 2, 1], 'eog_ids': [3], 'cap': 2, 'ctx': 8,
                'batch': 2, 'ubatch': 1, 'threads': 4, 'threads_batch': 16, 'warmup': True,
                'layers': 0, 'width': 0, 'experts': 0, 'used': 0}
    doc = {'version': 1, 'settings': settings, 'replay': False, 'eog': False, 'targets': [0, 1], 'greedy': [0, 1],
           'startup_us': 1, 'prefill_steady_us': 12, 'elapsed_us': [2, 3]}
    history.write_text(json.dumps(doc))
    wallref.write_bytes(b''.join(LOGITS))
    # Only the test process substitutes miniature frozen inputs. The CLI has no pin overrides.
    monkeypatch.setattr(gate, 'RA16_SHA', digest(history.read_bytes()))
    monkeypatch.setattr(gate, 'ROWS_SHA', digest(wallref.read_bytes()))
    monkeypatch.setattr(gate, 'PROMPT_SHA', 'a' * 64)
    monkeypatch.setattr(gate, 'TRACE', TRACE)
    ref, arm = tmp_path / 'reference', tmp_path / 'replay'
    for path in (ref, arm):
        path.mkdir()
        record(path, dict(doc, settings=dict(settings, **TRACE), replay=path == arm))
        # Crop the first position only: position 1 ends a logical batch and 2 ends the prompt.
        (path / 'prompt-routes.bin').write_bytes(struct.pack('<12i', 2, 3, -1, -1, 0, 2, 1, 2, 1, 0, 3, 2))
        with (path / 'rows.bin').open('wb') as rows:
            for i, logits in enumerate(LOGITS):
                rows.write(logits)
                rows.write(struct.pack('<2f2i2f2i', 1, 2, 1, i * 2, 3, 0, 3, 2))
    return gate, history, wallref, ref, arm


def test_reject_stale_prefill_before_replay(capture):
    gate, history, wallref, ref, _ = capture
    (ref / 'prefill.bin').write_bytes(b'x')
    with pytest.raises(ValueError, match='unexpected prefill'):
        gate.check(history, wallref, ref)


def test_reference_then_real_pair(capture, monkeypatch):
    gate, history, wallref, ref, arm = capture
    with monkeypatch.context() as patch:
        patch.setattr(gate.prefix, 'compare', lambda *a, **kw: pytest.fail('no synthetic replay'))
        assert gate.check(history, wallref, ref)['arms'] == 1
    report = gate.check(history, wallref, ref, arm)
    assert report['arms'] == 2 and report['projected_sha256'] == digest(wallref.read_bytes())


def test_archives_are_pinned(capture):
    gate, history, wallref, ref, _ = capture
    original = history.read_bytes()
    history.write_bytes(original + b'\n')
    with pytest.raises(ValueError, match='ra16'):
        gate.check(history, wallref, ref)
    history.write_bytes(original)
    mutate(wallref, 8, 'f', -0.0)
    with pytest.raises(ValueError, match='logit bytes'):
        gate.check(history, wallref, ref)
    # Mutating both inputs identically must not change the accepted history.
    mutate(ref / 'rows.bin', 8, 'f', -0.0)
    with pytest.raises(ValueError, match='SHA-256'):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('name', ['manifest.json', 'evidence.json', 'prompt-routes.bin', 'rows.bin'])
def test_missing_input(capture, name):
    gate, history, wallref, ref, _ = capture
    (ref / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        gate.check(history, wallref, ref)


def test_missing_archives(capture):
    gate, history, wallref, ref, _ = capture
    for path in (wallref, history):
        path.unlink()
        with pytest.raises(FileNotFoundError, match=path.name):
            gate.check(history, wallref, ref)


@pytest.mark.parametrize('change, error', [
    ({'replay': True}, 'wrong format or arm'),
    ({'targets': [0, 3], 'greedy': [0, 3], 'eog': True}, 'history'),
    ({'targets': [3], 'greedy': [3], 'eog': True, 'elapsed_us': [2]}, 'history'),
    ({'greedy': [1, 1], 'targets': [1, 1]}, 'history'),
    ({'elapsed_us': [2, 2]}, 'cumulative'),
    ({'prefill_steady_us': False}, 'prefill'),
])
def test_manifest(capture, change, error):
    gate, history, wallref, ref, _ = capture
    doc = json.loads((ref / 'manifest.json').read_text())
    record(ref, dict(doc, **change))
    if len(change.get('targets', [])) == 1:
        rows = ref / 'rows.bin'
        rows.write_bytes(rows.read_bytes()[:48])
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('settings', [{'threads_batch': 4}, {'prompt': [0, 1, 2]}, {'prefill_rows': 1},
                                      {'warmup': False}, {'experts': 5}, {'model': 'different'}])
def test_matched_drift_from_archive(capture, settings):
    gate, history, wallref, ref, arm = capture
    for path in (ref, arm):
        doc = json.loads((path / 'manifest.json').read_text())
        doc['settings'].update(settings)
        record(path, doc)
    with pytest.raises(ValueError, match='settings'):
        gate.check(history, wallref, ref, arm)


@pytest.mark.parametrize('changes, error', [
    ({'prompt': '0' * 64}, 'prompt'), ({'shards': ['b' * 64]}, 'shards'),
    ({'manifest': 'f' * 64}, 'does not belong'), ({'extra': 'd' * 64}, 'fields'),
])
def test_sidecar(capture, changes, error):
    gate, history, wallref, ref, _ = capture
    record(ref, json.loads((ref / 'manifest.json').read_text()), **changes)
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('offset, ids, error', [
    (0, (-1, -1), 'expert'), (8, (-1, 2), 'crop'), (8, (1, 2), 'crop'),
    (24, (-1, -1), 'expert'), (32, (0, 1), 'first prediction'), (40, (3, 3), 'expert'),
])
def test_prompt_routes(capture, offset, ids, error):
    gate, history, wallref, ref, _ = capture
    mutate(ref / 'prompt-routes.bin', offset, '2i', *ids)
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('offset, fmt, value, error', [
    (8, 'f', -0.0, 'logit'), (52, 'f', 0, 'greedy'), (84, 'f', float('nan'), 'nonfinite'),
    (88, 'i', 2, 'expert'), (92, 'i', 4, 'expert'),
])
def test_each_arm_validates_its_own_rows(capture, offset, fmt, value, error):
    gate, history, wallref, ref, arm = capture
    mutate(arm / 'rows.bin', offset, fmt, value)
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref, arm)
    mutate(ref / 'rows.bin', offset, fmt, value)
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('file, offset, fmt, values', [
    ('rows.bin', 84, 'f', (-0.0,)), ('rows.bin', 88, '2i', (2, 3)),
    ('prompt-routes.bin', 0, '2i', (3, 2)),
])
def test_qualified_pair_requires_byte_parity(capture, file, offset, fmt, values):
    gate, history, wallref, ref, arm = capture
    mutate(arm / file, offset, fmt, *values)
    with pytest.raises(ValueError, match='parity'):
        gate.check(history, wallref, ref, arm)


@pytest.mark.parametrize('name, error', [('rows.bin', 'truncated'), ('prompt-routes.bin', 'size'),
                                         ('wallref.bin', 'logit')])
@pytest.mark.parametrize('truncate', [True, False])
def test_exact_file_sizes(capture, name, error, truncate):
    gate, history, wallref, ref, _ = capture
    path = wallref if name == wallref.name else ref / name
    data = path.read_bytes()
    path.write_bytes(data[:-1] if truncate else data + b'\x00')
    with pytest.raises(ValueError, match=error):
        gate.check(history, wallref, ref)


@pytest.mark.parametrize('name', ['rows.bin', 'prompt-routes.bin'])
def test_shared_binary_is_not_a_replay(capture, name):
    gate, history, wallref, ref, arm = capture
    (arm / name).unlink()
    (arm / name).symlink_to(ref / name)
    with pytest.raises(ValueError, match='shared'):
        gate.check(history, wallref, ref, arm)


def test_replay_role_and_evidence(capture):
    gate, history, wallref, ref, arm = capture
    with pytest.raises(ValueError, match='wrong format or arm'):
        gate.check(history, wallref, arm, ref)
    with pytest.raises(ValueError, match='wrong format or arm'):
        gate.check(history, wallref, ref, ref)
    doc = json.loads((arm / 'manifest.json').read_text())
    record(arm, dict(doc, greedy=[1, 1]))
    with pytest.raises(ValueError, match='history'):
        gate.check(history, wallref, ref, arm)
    for field, value in [('placement', '0' * 64), ('shards', ['c' * 64, 'b' * 64])]:
        record(arm, doc, **{field: value})
        with pytest.raises(ValueError, match='different ' + field):
            gate.check(history, wallref, ref, arm)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

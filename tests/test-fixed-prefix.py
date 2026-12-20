"""Offline fixture gate: no model, llama binary, device discovery or third-party math."""

import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'compare-fixed-prefix.py'


def capture(path, *, replay=False, flip=False, layers=False):
    path.mkdir()
    settings = {'model': 'tiny', 'vocab': 4, 'prompt': [3, 2], 'eog_ids': [3], 'cap': 4, 'ctx': 16, 'batch': 4,
                'ubatch': 2, 'threads': 1, 'threads_batch': 1, 'warmup': True,
                'layers': 2 if layers else 0, 'width': 2 if layers else 0,
                'experts': 4 if layers else 0, 'used': 2 if layers else 0}
    targets = [0, 1, 3]
    manifest = {'version': 1, 'settings': settings, 'replay': replay, 'eog': True,
                'targets': targets, 'greedy': [0, 2, 3] if flip else targets}
    (path / 'manifest.json').write_text(json.dumps(manifest))
    rows = [(1, 1, 0, -1), (0, 5, 5.00001 if flip else 4.99999, 1), (0, 1, 2, 3)]
    with (path / 'rows.bin').open('wb') as out:
        for i, row in enumerate(rows):
            out.write(struct.pack('<4f', *row))
            if layers:
                out.write(struct.pack('<2f2i', 1, 2, 0, 3))
                out.write(struct.pack('<2f2i', 1, 3 if flip and i == 0 else 2, 1, 0 if flip and i == 1 else 3))
    return path


def compare(ref, arm, rc, *options):
    run = subprocess.run([sys.executable, str(SCRIPT), str(ref), str(arm), *options],
                         capture_output=True, text=True, check=False)
    assert run.returncode == rc, run.stderr + run.stdout
    if rc == 2:
        assert not run.stdout and 'error:' in run.stderr and 'Traceback' not in run.stderr
        return {}
    return json.loads(run.stdout)


def record_evidence(directory, **changes):
    evidence: dict[str, object] = {
        key: hashlib.sha256(key.encode()).hexdigest() for key in ('build', 'prompt', 'placement', 'instrumentation')
    }
    evidence['shards'] = ['a' * 64, 'b' * 64]
    evidence['manifest'] = hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()
    evidence.update(changes)
    (directory / 'evidence.json').write_text(json.dumps(evidence))


# Compile the real capture CLI against the public llama/ggml declarations, but supply
# only host buffers and callbacks. The output embedding is NOT the pre-mixer width.
MOCK_COMMON = r'''
#include "llama.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using llama_tokens = std::vector<llama_token>;
enum { LLAMA_EXAMPLE_COMPLETION, COMMON_CONVERSATION_MODE_DISABLED };
struct common_params {
    struct { std::string path = "mock"; } model;
    struct { bool backend_sampling = false; float temp = 0; } sampling;
    int n_predict = 2, conversation_mode = COMMON_CONVERSATION_MODE_DISABLED;
    bool warmup = false;
    ggml_numa_strategy numa = GGML_NUMA_STRATEGY_DISABLED;
    ggml_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data = nullptr;
    std::string prompt;
};
void common_init() {}
void llama_backend_init() {}
void llama_backend_free() {}
void llama_numa_init(ggml_numa_strategy) {}
bool common_params_parse(int argc, char ** argv, common_params & p, int) {
    p.prompt = argv[1];
    if (p.prompt == "delayed") p.n_predict = 1;
    return argc == 2;
}
struct llama_model {};
struct llama_context {
    common_params & p;
    llama_context * context() { return this; }
    llama_model * model() { static llama_model m; return &m; }
};
std::string fault;
llama_context * common_init_from_params(common_params & p) {
    static llama_context ctx{p};
    fault = p.prompt;
    assert((fault == "plain") == (p.cb_eval == nullptr));
    return &ctx;
}
int32_t llama_model_n_embd_out(const llama_model *) { return 2048; }
int32_t llama_model_n_embd_nextn(const llama_model *) { return fault == "width" ? 2048 : 8192; }
// A wrapping 32-bit multiply would accept (2^30 + 2048) * 4 == 8192.
int32_t llama_model_n_embd(const llama_model *) { return fault == "overflow" ? (1 << 30) + 2048 : 2048; }
int32_t llama_model_n_layer(const llama_model *) { return 2; }
int32_t llama_model_meta_val_str(const llama_model *, const char * key, char * buf, size_t size) {
    assert(fault != "plain");
    if (!strcmp(key, "qwen4exp.hyper_connection.count")) {
        if (fault == "missing") return -1;
        return snprintf(buf, size, "%s", fault == "malformed" ? "4x" : fault == "count" ? "3" : "4");
    }
    return snprintf(buf, size, "%d", !strcmp(key, "qwen4exp.expert_count") ? 4 : 2);
}
const llama_vocab * llama_model_get_vocab(const llama_model *) { return nullptr; }
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 4; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token) { return false; }
llama_tokens common_tokenize(llama_context *, const std::string &, bool, bool) {
    if (fault == "delayed") return {0, 1, 0, 1};
    return {0, 1};
}
uint32_t llama_n_ctx_seq(const llama_context *) { return 8; }
uint32_t llama_n_batch(const llama_context *) { return 2; }
uint32_t llama_n_ubatch(const llama_context *) { return 2; }
int32_t llama_n_threads(llama_context *) { return 1; }
int32_t llama_n_threads_batch(llama_context *) { return 1; }
float * llama_get_logits_ith(llama_context *, int32_t) { static float row[] = {1, 0, 0, 0}; return row; }
struct llama_batch_ext { int rows; };
std::unique_ptr<llama_batch_ext> common_batch_get_one(llama_context *, const llama_token *, int count) {
    return std::make_unique<llama_batch_ext>(llama_batch_ext{count});
}
bool ggml_is_empty(const ggml_tensor * t) { return !t->ne[2]; }
bool ggml_backend_tensor_has_storage(const ggml_tensor * t) { return t->data != nullptr; }
bool ggml_is_contiguous(const ggml_tensor * t) {
    size_t stride = 4;
    for (int i = 0; i < 4; ++i) {
        if (t->ne[i] != 1 && t->nb[i] != stride) return false;
        stride *= t->ne[i];
    }
    return true;
}
size_t ggml_nbytes(const ggml_tensor * t) {
    size_t size = 4;
    for (int i = 0; i < 4; ++i) size += (t->ne[i] - 1) * t->nb[i];
    return size;
}
void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, size_t off, size_t bytes) {
    assert(off + bytes <= ggml_nbytes(t));
    memcpy(dst, static_cast<const char *>(t->data) + off, bytes);
}
int32_t llama_process(llama_context * ctx, llama_process_type, llama_batch_ext * batch) {
    auto & p = ctx->p;
    if (!p.cb_eval) return 0;
    auto emit = [&](ggml_tensor & t) {
        if (p.cb_eval(&t, true, p.cb_eval_user_data)) assert(p.cb_eval(&t, false, p.cb_eval_user_data));
    };
    const bool pp = batch->rows == 2;
    for (int layer = 0; layer < 2; ++layer) {
        int rows = layer == 1 ? 1 : batch->rows;  // final layer cropped to the requested token
        int32_t ids[] = {0, 1, 2, 3};
        ggml_tensor route{};
        route.type = GGML_TYPE_I32;
        route.data = ids;
        snprintf(route.name, sizeof(route.name), "ffn_moe_topk-%d", layer);
        route.ne[0] = 2; route.ne[1] = rows; route.ne[2] = route.ne[3] = 1;
        route.nb[0] = 4; route.nb[1] = 8; route.nb[2] = route.nb[3] = 8 * rows;
        static ggml_tensor delayed{};
        static std::vector<float> saved;
        if (layer && delayed.data) emit(delayed);  // late PP1 residual before the last PP2 route
        emit(route);
        if (!pp && fault == "stale") continue;
        ggml_tensor t{};
        snprintf(t.name, sizeof(t.name), "l_last-%d", layer);
        t.type = fault == "dtype" ? GGML_TYPE_I32 : GGML_TYPE_F32;
        t.ne[0] = 2048; t.ne[1] = 4; t.ne[2] = rows; t.ne[3] = 1;
        if (fault == "transpose") std::swap(t.ne[0], t.ne[1]);
        if (fault == "short") t.ne[1] = 3;
        if (fault == "crop") t.ne[2] = 1;
        if (fault == "multi" && !pp) t.ne[2] = 2;
        t.nb[0] = 4;
        for (int i = 1; i < 4; ++i) t.nb[i] = t.nb[i-1] * t.ne[i-1];
        if (fault == "stride" && !pp) t.nb[2] += 4;  // singleton: ggml_is_contiguous ignores this
        if (fault == "padded") t.nb[1] += 4;
        if (fault == "extent") t.nb[3] += 4;
        std::vector<float> data(t.nb[3] / 4);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (pp ? 0 : 40000) + layer * 20000 + i;
        if (fault == "flip" && !pp && layer == 1) data.back() = std::nextafter(data.back(), 100000.f);
        t.data = data.data();
        if (layer && fault == "delayed") {
            saved = data;
            delayed = t;
            delayed.data = saved.data();
            continue;
        }
        emit(t);
        if (fault == "duplicate") emit(t);
    }
    return 0;
}
'''


def test_qwen4exp_capture(tmp_path):
    root = SCRIPT.parents[1]
    (tmp_path / 'arg.h').write_text('')
    (tmp_path / 'common.h').write_text(MOCK_COMMON)
    binary = tmp_path / 'capture'
    subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', tmp_path, '-I', root / 'include',
                    '-I', root / 'ggml/include', '-I', root / 'vendor', root / 'tests/test-fixed-prefix.cpp',
                    '-o', binary], check=True)

    def run(mode, fault='valid', ref='-', error=None):
        path = tmp_path / f'{mode}-{fault}-{ref != "-"}'
        result = subprocess.run([binary, path, ref, mode, fault], capture_output=True, text=True, check=False)
        if error:
            assert result.returncode == 1 and error in result.stderr, (fault, result.stderr)
            assert not (path / 'manifest.json').exists()
        else:
            assert result.returncode == 0, result.stderr
        return path

    plain = run('plain', 'plain')
    assert json.loads((plain / 'manifest.json').read_text())['settings']['width'] == 0
    assert (plain / 'rows.bin').read_bytes() == struct.pack('<4f', 1, 0, 0, 0) * 2
    for mode in ('layers', 'prefill'):
        ref = run(mode)
        arm = run(mode, ref=ref)
        assert json.loads((ref / 'manifest.json').read_text())['settings']['width'] == 8192
        assert (ref / 'prompt-routes.bin').read_bytes() == struct.pack('<8i', 0, 1, -1, -1, 2, 3, 0, 1)
        if mode == 'prefill':
            assert (ref / 'prefill.bin').read_bytes() == struct.pack('<16384f', *range(16384))
        rows = bytearray((ref / 'rows.bin').read_bytes())
        logits = struct.pack('<4f', 1, 0, 0, 0)

        def layer(start, *ids):
            return struct.pack('<8192f2i', *range(start, start + 8192), *ids)

        prompt = logits + layer(8192, 2, 3) + layer(20000, 0, 1)
        decode = logits + layer(40000, 0, 1) + layer(60000, 0, 1)
        assert rows == prompt + decode
        for path in (ref, arm):
            record_evidence(path)
        compare(ref, arm, 0, '--qualify', mode)
        changed = run(mode, 'flip', ref=ref)
        record_evidence(changed)
        rows[-12] ^= 1  # last F32 in channel four, before the two expert IDs
        assert (changed / 'rows.bin').read_bytes() == rows
        report = compare(ref, changed, 1, '--qualify', mode)
        assert report['first_layer_delta'] == {'step': 1, 'layer': 1}
    for fault in ('width', 'count', 'overflow', 'missing', 'malformed'):
        run('layers', fault, error='qwen4exp')
    for fault in ('transpose', 'short', 'crop', 'dtype', 'padded', 'extent', 'duplicate'):
        run('layers', fault, error='missing logical batch routes')
    for fault in ('stride', 'multi'):
        run('layers', fault, error='invalid or incomplete decode routes')
    run('layers', 'stale', error='missing layer or route callback')
    run('layers', 'delayed', error='missing logical batch routes')


def test_byte_gate_not_just_numeric_equality(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True)
    for path in (ref, arm):
        record_evidence(path)
    strict = ('--qualify', 'plain')
    assert compare(ref, arm, 0, *strict)['exact_files'] == {'rows.bin': True}
    with (arm / 'rows.bin').open('r+b') as data:
        data.seek(8)
        data.write(struct.pack('<f', -0.0))
    assert compare(ref, arm, 0)['first_logit_delta'] is None  # legacy numeric mode
    report = compare(ref, arm, 1, *strict)
    assert report['exact_files'] == {'rows.bin': False} and not report['prompt_routes_observed']
    compare(ref, arm, 2, '--qualify', 'layers')


def test_evidence_must_match_and_belong_to_capture(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True)
    strict = ('--qualify', 'plain')
    compare(ref, arm, 2, *strict)
    record_evidence(ref)
    for key in ('build', 'prompt', 'placement', 'instrumentation', 'manifest'):
        record_evidence(arm, **{key: 'c' * 64})
        compare(ref, arm, 2, *strict)
    for shards in ([], ['b' * 64, 'a' * 64], ['a' * 64], [None]):
        record_evidence(arm, shards=shards)
        compare(ref, arm, 2, *strict)
    for path in (ref, arm):
        record_evidence(path, placement='unknown')
    compare(ref, arm, 2, *strict)
    for path in (ref, arm):
        record_evidence(path)
    compare(ref, arm, 0, *strict)
    (arm / 'evidence.json').write_bytes((ref / 'evidence.json').read_bytes())
    compare(ref, arm, 2, *strict)


def test_ambiguous_capture_evidence(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True)
    record_evidence(ref)
    record_evidence(arm)
    strict = ('--qualify', 'plain')
    sidecar = arm / 'evidence.json'
    original = sidecar.read_text()
    for bad in ('{"prompt":"' + 'c' * 64 + '",' + original[1:], '[' * 20000 + ']' * 20000):
        sidecar.write_text(bad)
        compare(ref, arm, 2, *strict)
    manifest = arm / 'manifest.json'
    manifest.write_text('{"replay":false,' + manifest.read_text()[1:])
    record_evidence(arm)
    compare(ref, arm, 2, *strict)


def test_route_gate_requires_ordered_observations(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    arm = capture(tmp_path / 'arm', replay=True, layers=True)
    for path in (ref, arm):
        record_evidence(path)
    strict = ('--qualify', 'layers')
    assert not compare(ref, arm, 0)['prompt_routes_observed']
    compare(ref, arm, 2, *strict)
    for path in (ref, arm):
        (path / 'prompt-routes.bin').write_bytes(struct.pack('<8i', 1, 2, -1, -1, 0, 3, 1, 3))
    compare(ref, arm, 2, '--qualify', 'plain')
    compare(ref, arm, 2, '--qualify', 'prefill')
    assert compare(ref, arm, 0, *strict)['exact_files']['prompt-routes.bin']
    (arm / 'prompt-routes.bin').write_bytes(struct.pack('<8i', 2, 1, -1, -1, 0, 3, 1, 3))
    assert not compare(ref, arm, 1, *strict)['exact_files']['prompt-routes.bin']


def test_elapsed_evidence(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True, flip=True)
    for path in (ref, arm):
        manifest = path / 'manifest.json'
        doc = json.loads(manifest.read_text())
        doc.update(startup_us=900, elapsed_us=[100, 120, 150])
        manifest.write_text(json.dumps(doc))
    result = compare(ref, arm, 1)
    assert result['timing_us']['reference'] == result['timing_us']['candidate'] == {
        'startup': 900, 'first_logits': 100, 'cumulative': {}, 'later_count': 0,
        'later_median': None, 'later_p95': None}
    for bad in (None, True, [1, 2], [0, 1, 2], [1, 2, 2], [1, 3, 2], [True, 2, 3], [1, 2, 3.0]):
        manifest.write_text(json.dumps(dict(doc, elapsed_us=bad)))
        compare(ref, arm, 2)
    doc.pop('startup_us')
    manifest.write_text(json.dumps(doc))
    compare(ref, arm, 2)


def test_elapsed_horizons(tmp_path):
    for name in ('ref', 'arm'):
        path = capture(tmp_path / name, replay=name == 'arm')
        manifest = path / 'manifest.json'
        doc = json.loads(manifest.read_text())
        doc['settings'].update(cap=512, ctx=1024)
        doc.update(startup_us=10, elapsed_us=[100 + i * i for i in range(512)],
                   targets=[0] * 512, greedy=[0] * 512, eog=False)
        manifest.write_text(json.dumps(doc))
        (path / 'rows.bin').write_bytes(struct.pack('<4f', 1, 0, 0, 0) * 512)
    times = compare(tmp_path / 'ref', tmp_path / 'arm', 0)['timing_us']['reference']
    assert times['cumulative'] == {str(i): 100 + (i - 1)**2 for i in (32, 128, 512)}
    assert times['later_count'] == 507
    assert times['later_median'] == 515
    assert times['later_p95'] == 971


def test_prefill_residual_history(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    arm = capture(tmp_path / 'arm', replay=True, layers=True)
    for directory in (ref, arm):
        path = directory / 'manifest.json'
        doc = json.loads(path.read_text())
        doc['settings'].update(layers=3, prefill_rows=2)
        path.write_text(json.dumps(doc))
        old = (directory / 'rows.bin').read_bytes()
        (directory / 'rows.bin').write_bytes(b''.join(old[i:i+48] + struct.pack('<2f2i', 1, 2, 1, 3)
                                                      for i in range(0, len(old), 48)))
        (directory / 'prompt-routes.bin').write_bytes(struct.pack('<12i', 1, 2, 0, 3, -1, -1, 0, 3, 1, 3, 1, 3))
    a, b = (p / 'prefill.bin' for p in (ref, arm))
    a.write_bytes(struct.pack('<8f', *range(8)))
    compare(ref, arm, 2)
    b.write_bytes(a.read_bytes())
    assert compare(ref, arm, 0)['first_prefill_delta'] is None
    for path in (ref, arm):
        record_evidence(path)
    assert compare(ref, arm, 0, '--qualify', 'prefill')['exact_files']['prefill.bin']
    manifest = arm / 'manifest.json'
    original_manifest = manifest.read_text()
    malformed = json.loads(original_manifest)
    malformed['settings']['prefill_rows'] = 2.0
    manifest.write_text(json.dumps(malformed))
    record_evidence(arm)
    compare(ref, arm, 2, '--qualify', 'prefill')
    manifest.write_text(original_manifest)
    record_evidence(arm)
    b.write_bytes(struct.pack('<8f', -0.0, *range(1, 8)))
    assert not compare(ref, arm, 1, '--qualify', 'prefill')['exact_files']['prefill.bin']
    b.write_bytes(struct.pack('<8f', 0, 1, 2, 9, 0, 5, 6, 7))
    report = compare(ref, arm, 1)
    first = report['first_prefill_delta']
    assert (first['layer'], first['position'], first['max_abs']) == (0, 1, 6)
    assert first['changed_rows'] == 1
    assert report['first_prefill_rank_delta'] is None
    assert report['first_prefill_set_delta'] is None
    # Position zero changes one layer later than position one. Ranking changes before membership.
    routes = arm / 'prompt-routes.bin'
    original = routes.read_bytes()
    rows = arm / 'rows.bin'
    predictions = rows.read_bytes()
    rows.write_bytes(predictions[:24] + struct.pack('<2i', 3, 0) + predictions[32:])
    routes.write_bytes(struct.pack('<12i', 1, 2, 1, 3, -1, -1, 3, 0, 1, 3, 1, 3))
    report = compare(ref, arm, 1)
    assert report['first_prefill_rank_delta'] == {'layer': 0, 'position': 1}
    assert report['first_prefill_set_delta'] == {'layer': 1, 'position': 0}
    assert report['first_prompt_route_delta']['position'] == 0
    routes.write_bytes(original)
    rows.write_bytes(predictions)
    for invalid in (a.read_bytes()[:-1], a.read_bytes() + b'x', struct.pack('<8f', *range(7), math.inf)):
        b.write_bytes(invalid)
        compare(ref, arm, 2)


def test_prompt_route_history(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    arm = capture(tmp_path / 'arm', replay=True, layers=True)
    rows = [1, 2, -1, -1, 0, 3, 1, 3]
    a, b = (p / 'prompt-routes.bin' for p in (ref, arm))
    a.write_bytes(struct.pack('<8i', *rows))
    compare(ref, arm, 2)
    b.write_bytes(a.read_bytes())
    assert compare(ref, arm, 0)['first_prompt_route_delta'] is None
    b.write_bytes(struct.pack('<8i', 2, 1, *rows[2:]))
    first = compare(ref, arm, 1)['first_prompt_route_delta']
    assert first == {'position': 0, 'layer': 0, 'reference': [1, 2], 'candidate': [2, 1]}
    for index, value in ((0, -1), (0, 2), (0, 4), (2, 1), (4, 2)):
        bad = rows.copy()
        bad[index] = value
        b.write_bytes(struct.pack('<8i', *bad))
        compare(ref, arm, 2)
    b.write_bytes(a.read_bytes()[:-1])
    compare(ref, arm, 2)


def test_requested_batch_tail_cannot_be_cropped(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    arm = capture(tmp_path / 'arm', replay=True, layers=True)
    for directory in (ref, arm):
        path = directory / 'manifest.json'
        doc = json.loads(path.read_text())
        doc['settings'].update(batch=1, ubatch=1)
        path.write_text(json.dumps(doc))
        (directory / 'prompt-routes.bin').write_bytes(struct.pack('<8i', 1, 2, -1, -1, 0, 3, 1, 3))
    compare(ref, arm, 2)


def test_tie_and_eog(tmp_path):
    report = compare(capture(tmp_path / 'ref'), capture(tmp_path / 'arm', replay=True), 0)
    assert report['first_flip'] is None and report['first_logit_delta'] is None
    assert report['steps'][0]['reference'] == {'ids': [0, 1], 'logits': [1, 1], 'margin': 0}
    assert report['steps'][-1]['target'] == 3
    assert report['steps'][-1]['position'] == 3
    assert not report['layers_observed']


def test_near_tie_flip_and_teacher_forcing(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    arm = capture(tmp_path / 'arm', replay=True, flip=True, layers=True)
    report = compare(ref, arm, 1)
    assert report['first_flip'] == report['first_logit_delta'] == 1
    assert report['first_layer_delta'] == {'step': 0, 'layer': 1}
    assert report['first_route_delta'] == {'step': 1, 'layer': 1}
    assert report['steps'][0]['layer_delta']['max_abs'] == 1
    flip = report['steps'][1]
    assert flip['target'] == 1 and flip['candidate']['ids'] == [2, 1]
    assert 0 < flip['reference']['margin'] < 2e-5
    assert 0 < flip['candidate']['margin'] < 2e-5
    assert math.isclose(flip['logit_delta']['rms'], 1e-5, rel_tol=0.01)
    assert flip['route_delta'] == {'layer': 1, 'reference': [1, 3], 'candidate': [1, 0]}
    assert len(report['steps']) == 3  # candidate did not feed its own prediction


def test_nonwinning_logit_drift_is_not_a_match(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True)
    with (arm / 'rows.bin').open('r+b') as data:
        data.seek(12)
        data.write(struct.pack('<f', -9))
    report = compare(ref, arm, 1)
    assert report['first_flip'] is None and report['first_logit_delta'] == 0
    assert report['steps'][0]['logit_delta']['max_abs'] == 8


def test_eog_and_context_feasibility(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True)
    for settings in ({'cap': 16}, {'eog_ids': [0, 3]}, {'eog_ids': [2]}, {'eog_ids': [3, 4]},
                     {'eog_ids': [3, 3]}, {'ubatch': 5}):
        for path in (ref, arm):
            manifest = path / 'manifest.json'
            doc = json.loads(manifest.read_text())
            doc['settings'].update({'cap': 4, 'eog_ids': [3]}, **settings)
            manifest.write_text(json.dumps(doc))
        compare(ref, arm, 2)


def test_candidate_eog_does_not_end_teacher_forcing(tmp_path):
    ref = capture(tmp_path / 'ref')
    arm = capture(tmp_path / 'arm', replay=True, flip=True)
    for path in (ref, arm):
        manifest = path / 'manifest.json'
        doc = json.loads(manifest.read_text())
        doc['settings']['eog_ids'] = [2, 3]
        manifest.write_text(json.dumps(doc))
    assert len(compare(ref, arm, 1)['steps']) == 3


def test_refuse_invalid_or_unmatched_evidence(tmp_path):
    ref = capture(tmp_path / 'ref', layers=True)
    for bad in ('truncated', 'trailing', 'nan', 'inf', 'bad_expert', 'duplicate_expert',
                'prompt', 'shape', 'greedy', 'wrong_argmax', 'negative', 'oversize',
                'fractional', 'boolean', 'history', 'short', 'unfinished', 'bad_json'):
        arm = capture(tmp_path / bad, replay=True, layers=True)
        corrupt(arm, bad)
        compare(ref, arm, 2)


def corrupt(arm, bad):
    rows = arm / 'rows.bin'
    manifest = arm / 'manifest.json'
    doc = json.loads(manifest.read_text())
    if bad == 'truncated':
        rows.write_bytes(rows.read_bytes()[:-1])
    elif bad == 'trailing':
        rows.write_bytes(rows.read_bytes() + b'x')
    elif bad in ('nan', 'inf'):
        rows.write_bytes(struct.pack('<f', float(bad)) + rows.read_bytes()[4:])
    elif bad in ('bad_expert', 'duplicate_expert'):
        rows.write_bytes(rows.read_bytes()[:-4] + struct.pack('<i', 4 if bad == 'bad_expert' else 1))
    elif bad == 'prompt':
        doc['settings']['prompt'][0] = 1
    elif bad == 'shape':
        doc['settings']['ubatch'] = 1
    elif bad in ('wrong_argmax', 'greedy'):
        doc['greedy'][0] = 1 if bad == 'wrong_argmax' else 4
    elif bad in ('negative', 'oversize', 'fractional', 'boolean', 'history'):
        doc['targets'][0] = {'negative': -1, 'oversize': 4, 'fractional': 1.1, 'boolean': False, 'history': 1}[bad]
    elif bad == 'short':
        doc['targets'].pop()
    elif bad == 'unfinished':
        doc['eog'] = False
    manifest.write_text('{' if bad == 'bad_json' else json.dumps(doc))

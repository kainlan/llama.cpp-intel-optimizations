"""Exercise the private bind and publication code without initializing llama or SYCL."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bind_and_publish(tmp_path):
    # A 40-block trunk with one additional NextN slot (not a 41st routed layer).
    source = (ROOT / 'tests/q4r-capture.hpp').read_text()
    code = r'''
#include "tests/q4r-history.hpp"
#include "ggml/src/ggml-sycl/tests/q4r-dot4-witness.hpp"
#include <bitset>
#include <cassert>
#include <optional>
namespace q4r {
using json = nlohmann::json;
namespace fs = std::filesystem;
witness capture;
void check_registry() {}
bool late_error = false;
bool clean_teardown() { return !late_error; }
void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
struct History { json doc; };
History history_data;
History * oracle = &history_data;
constexpr int LLM_ARCH_QWEN4EXP = 1, GGML_TYPE_F16 = 2;
struct Weight { int type = GGML_TYPE_F16; int ne[4] = {4, 1, 8192, 1}; } weight;
bool ggml_is_contiguous(const Weight *) { return true; }
struct llama_model {
    int arch = LLM_ARCH_QWEN4EXP;
    struct Params { int n_layer_all = 41, n_layer_nextn = 1; std::bitset<41> is_ple_impl{2}; } hparams;
    struct Layer { Weight * ple_conv1d = &weight; };
    std::vector<Layer> layers = std::vector<Layer>(41);
    struct Token { uint64_t model_id, load_txn_id; uint32_t slot; uint64_t slot_generation; };
    Token get_sycl_model_token() const { return {1, 2, 0, 3}; }
    Weight * get_tensor(const char * name) const { return !strcmp(name, ple_name) ? &weight : nullptr; }
};
''' + source[source.index('static void bind_model('):] + r'''
int main(int argc, char ** argv) {
    using namespace q4r;
    llama_model model;
    json settings = {{"layers", 40}};
    oracle->doc["settings"] = settings;
    assert(capture.configure("tiled-replay", true));
    const std::string fault = argv[2];
    if (fault == "short") model.layers.pop_back();
    if (fault == "nextn") model.hparams.n_layer_nextn = 0;
    if (fault == "extra") model.hparams.is_ple_impl.set(2);
    if (fault == "weight") model.layers[1].ple_conv1d = nullptr;
    if (fault == "settings") settings["layers"] = 41;
    try { bind_model(model, settings); } catch (const std::runtime_error &) { return 3; }
    binding engine{{1, 2, 0, 3}, 4, &weight, 0};
    int graph = 0;
    for (int step = 0; step < 128; ++step) {
        assert(capture.begin(step, step ? 1 : 1766));
        for (int i = 0; i < (step ? 1 : 4); ++i) {
            int t = step ? 1 : i == 3 ? 230 : 512;
            int b = step ? 8192 : 2048;
            assert(capture.start(engine, &weight, ++graph, t, b, true) == b);
            for (int j = 0; j < 8192; j += b) assert(capture.executed(j, b, 8*t*b));
            assert(capture.submitted());
            capture.drain(engine, graph, false);
        }
        assert(capture.end());
    }
    if (fault == "late") capture.fail();
    late_error = fault == "async";
    try { publish(argv[1], "tiled-replay"); } catch (const std::runtime_error &) { return 4; }
}
'''
    binary = tmp_path / 'bind'
    subprocess.run(['c++', '-std=c++17', '-I', ROOT, '-I', ROOT / 'vendor', '-x', 'c++', '-', '-o', binary],
                   input=code, text=True, check=True)
    output = tmp_path / 'dot4.json'
    for fault in ['short', 'nextn', 'extra', 'weight', 'settings', 'late', 'async', 'ok']:
        rc = subprocess.run([binary, tmp_path, fault], check=False).returncode
        assert rc == {'ok': 0, 'late': 4, 'async': 4}.get(fault, 3), fault
        assert output.exists() == (fault == 'ok')
    proof = json.loads(output.read_bytes())
    assert proof['capture'] == str(tmp_path.resolve()) and proof['role'] == 'tiled-replay'
    assert len(proof['calls']) == 131
    assert proof['calls'][3] == {'graph': 4, 'drain': 4, 'tokens': 230, 'width': 2048, 'events': 4, 'request': 3768320}
    assert proof['calls'][-1] == {'graph': 131, 'drain': 131, 'tokens': 1, 'width': 8192, 'events': 1, 'request': 65536}


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

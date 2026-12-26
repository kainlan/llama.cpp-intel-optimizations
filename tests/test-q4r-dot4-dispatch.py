"""Host-only regression for private PLE admission, execute coverage and drain receipts."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / 'ggml/src/ggml-sycl'


def fixture():
    backend = (SYCL / 'ggml-sycl.cpp').read_text()

    def part(start, end, after=''):
        i = backend.index(start, backend.index(after))
        return backend[i:backend.index(end, i)]

    # Take whole decision points, including the code outside the tile loop.
    small = 'static bool ggml_sycl_mul_mat_small_dot('
    sync = 'static void ggml_backend_sycl_synchronize('
    guard = '#if defined(GGML_SYCL_PRIVATE_TESTING)'
    return r'''
#include "graph-phase.hpp"
#include "f16-dot4.hpp"
#include "fallback-error.hpp"
#define GGML_LOG_WARN(...) std::fprintf(stderr, __VA_ARGS__)
#include <cstdio>
#include "tests/q4r-dot4-witness.hpp"
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#define GGML_SYCL_PRIVATE_TESTING 1
#define GGML_SYCL_F16 1
#define GGML_SYCL_DNNL 1
q4r::witness q4r::capture;
q4r::fixture q4r::probe;
ggml_tensor weight{}, x{}, y{};
bool ggml_sycl_tensor_is_weight(const ggml_tensor * t) { return t->type == GGML_TYPE_F16; }
bool ggml_is_contiguous(const ggml_tensor *) { return true; }
''' + part('using ggml_sycl::f16_dot4_mode;', '[[nodiscard]] static bool ggml_sycl_mul_mat_small_dot') + r'''
std::string fault;
int events = 0;
namespace sycl { using event = int; }
struct Queue {
    void wait_and_throw() { if (fault == "empty") throw std::runtime_error(""); }
} queue;
struct Context {
    std::atomic<bool> graph_phase_is_decode{false};
    uint64_t graph_compute_seq = 0;
    int device = 0;
    Queue * stream(int, int) { return &queue; }
} ctx;
q4r::binding q4r_binding(Context &, Queue * q) { return {{1, 2, 0, 3}, 4, q, 0}; }
bool q4r_direct_only() { return fault != "graph"; }
bool ggml_sycl_graph_recording_active() { return false; }
bool q4r_placement_enabled() { return false; }

bool dispatch(ggml_tensor * src0, int64_t tokens) {
    ++ctx.graph_compute_seq;
    ggml_tensor * src1 = &x;
    x.ne[1] = y.ne[1] = tokens;
    y.op = GGML_OP_MUL_MAT;
    y.src[0] = src0;
    y.src[1] = src1;
    ggml_tensor prev = y, one = x;
    one.ne[1] = 1;
    prev.src[1] = &one;
    ggml_tensor * nodes[] = {&prev, &y};
    const int skip = fault == "phase" ? 0 : 1;
    ctx.graph_phase_is_decode = ggml_sycl::graph_phase_is_decode(nodes + skip, 2 - skip, false);
''' + part(guard, '// P4 TG-cost-visibility', 'const layout_mode *         forced_layout = nullptr) {') + r'''
    y.op_params[0] = fault == "precision";
    if (!ggml_sycl_f16_dot4_admits(src0, src1, &y)) return false;
    auto * stream = &queue;
    auto mode = ggml_sycl_f16_dot4_mode();
    struct Cache {
        void unpin_on_event(int, int, int) {
            if (fault == "pin") throw std::runtime_error("unpin");
        }
    } cache;
    struct Pin { int key, layout; };
    struct Guard { Pin pins[1]{}; int unpinned_from = 0, pin_count = 1; Cache * cache; } pin_guard{{}, 0, 1, &cache};
    struct Ticket { void commit(int e) { assert(e == events); } };
    std::optional<Ticket> retention_ticket{Ticket{}};
''' + part('auto finish =', '#if GGML_SYCL_DEQUANT_F16_ARM', small) + part(
        guard, 'const bool recording =', '// Only the recording thread can pin the activation backing') + r'''
    const bool recording = false;
    const size_t bytes = (2 * elems + 255) / 256 * 256;
    static float b[4 * 512 * 8192];
    int act = 0, copies = 0;
    auto mark_submitted = [] {};
    std::function<void(float *, int, int64_t, Queue *)> convert =
        [&](float * p, int, int64_t n, Queue *) { assert(p == b + copies * elems && n == elems); ++copies; };
    auto gemm = [&](int64_t first, bool query) -> std::optional<int> {
        if (query) return fault == "query" ? std::nullopt : std::optional<int>(0);
        assert(first == (copies - 1) * batch);
        if ((fault == "first" && !first) || (fault == "late" && first)) return {};
        return ++events;
    };
''' + part('if (!convert || !gemm(0, true))', '\n    }\n#endif', small) + r'''
}

void sync(bool use_deferred_decode_event) {
    auto * sycl_ctx = &ctx;
    auto * stream = &queue;
    std::string drain_error;
    try {
        if (!use_deferred_decode_event) stream->wait_and_throw();
''' + part('} catch (const std::exception & e)', 'ggml_sycl_cpu_job_gates_clear', sync) + r'''
    if (!drain_error.empty()) {
''' + part(guard, 'if (ctx->async_failure_reported)', 'static void ggml_sycl_async_failure_report(') + r'''
        return;
    }
''' + part(guard, '} catch (const std::exception & exc)', 'ggml_sycl_run_expert_swap_at_boundary(backend);') + r'''
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    const std::string test = argv[1];
    const bool serial = test == "serial";
    auto & w = q4r::capture;
    for (auto * t : {&weight, &x, &y}) {
        t->type = t == &weight ? GGML_TYPE_F16 : GGML_TYPE_F32;
        t->ne[0] = t == &y ? 1 : 4;
        t->ne[1] = t->ne[3] = 1;
        t->ne[2] = 8192;
    }
    if (test == "probe-serial" || test == "probe-tiled") {
        const bool single = test == "probe-serial";
        std::strcpy(weight.name, "blk.1.probe.weight");
        assert(q4r::probe.configure(single));
        ggml_tensor rebound = weight;
        auto & p = q4r::probe;
        assert(!p.begin(&weight, 513));
        for (int t : {512, 230, 1}) {
            const int count = t == 1 ? 1 : (single ? 8192 : 4);
            for (auto * ptr : {&weight, &rebound}) {
                for (auto error : {"first", "late", ""}) {
                    fault = error;
                    if (t == 1 && !fault.empty()) continue;
                    int before = events;
                    assert(p.begin(ptr, t));
                    assert(p.walk(0, 0, size_t(t) * (t == 1 ? 65536 : 16384), q4r::budget));
                    bool threw = false, ok = false;
                    try { ok = dispatch(ptr, t); } catch (const ggml_sycl_fallback_error &) { threw = true; }
                    assert(threw == (fault == "late") && ok == fault.empty());
                    sync(t == 1);
                    sync(false);
                    const int expected = fault.empty() ? count : fault == "late";
                    assert(events - before == expected && p.end(expected, ok));
                }
            }
        }
        assert(!q4r::probe.configure(!single));
        return 0;
    }
    if (test.rfind("bad-", 0) == 0) {
        auto & p = q4r::probe;
        std::strcpy(weight.name, "blk.1.probe.weight");
        assert(p.configure(false) && p.begin(&weight, 512));
        if (test == "bad-plan") return p.walk(0, q4r::budget + 1, q4r::budget, 0);
        if (test == "bad-capacity") return p.walk(0, 0, q4r::budget, q4r::budget - 1);
        if (test == "bad-demand") return p.walk(0, 0, 4 * q4r::budget, 0);
        assert(p.walk(0, 0, q4r::budget, 0));
        fault = test.substr(4);
        ggml_tensor alias = weight;
        if (fault == "name") std::strcpy(weight.name, q4r::ple_name);
        try { dispatch(fault == "alias" ? &alias : &weight, 512); }
        catch (const ggml_sycl_fallback_error &) {}
        if (fault == "stale") ++ctx.graph_compute_seq;
        sync(fault == "deferred");
        return p.end(4, true);
    }
    std::strcpy(weight.name, q4r::ple_name);
    assert(w.configure(serial ? "serial-reference" : "tiled-replay", !serial));
    assert(w.bind({1, 2, 0, 3}, &weight));
    assert(dispatch(&weight, 512) && events == 4); // Unmeasured warmup.
    events = 0;
    for (int step = 0; step < 128; ++step) {
        assert(w.begin(step, step ? 1 : 1766));
        for (int i = 0; i < (step ? 1 : 4); ++i) {
            if (!step && i == 1 && test != "serial" && test != "tiled" && test != "deferred") {
                fault = test;
                ggml_tensor alias = weight;
                try { dispatch(test == "alias" ? &alias : &weight, 512); }
                catch (const ggml_sycl_fallback_error &) {}
                sync(false);
                return w.valid() ? 1 : 0;
            }
            assert(dispatch(&weight, step ? 1 : i == 3 ? 230 : 512));
            sync(step != 0); // Callback event on TG is not a full stream drain.
        }
        if (step && test == "deferred") return w.end() ? 1 : 0;
        sync(false); // Existing logits synchronization.
        assert(w.end());
    }
    assert(w.complete() && events == (serial ? 32768 : 16) + 127);
}
'''


class TestPrivateDispatch(unittest.TestCase):
    def test_reference_stream(self):
        # Compile only the file protocol, with no SYCL or ggml linkage. A sparse exact-size
        # stream lets us check truncation, trailing data and signed zero without device output.
        source = (ROOT / 'tests/test-sycl-f16-dot4.cpp').read_text()
        start = source.index('struct reference_file {')
        end = source.index('\n};', start) + 3
        code = r'''
#define GGML_SYCL_Q4R_FIXTURE 1
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
''' + source[start:end] + r'''
int main(int argc, char ** argv) {
    assert(argc == 3);
    using ref = reference_file;
    static_assert(ref::size == 219152384);
    ref out, in;
    assert(out.open(argv[1], true));
    assert(!in.open(argv[1], true) && !in.open(argv[1], false));
    assert(out.compare({-0.f, 2.f}));
    assert(!out.finish() && !in.open(argv[1], false));
    assert(!truncate(argv[1], ref::size));
    assert(!symlink(argv[1], argv[2]) && !in.open(argv[2], false));
    assert(in.open(argv[1], false) && in.compare({-0.f, 2.f}) && in.exact);
    assert(!in.finish());
    assert(in.open(argv[1], false) && in.compare({0.f, 2.f}) && !in.exact);
    assert(!fseek(in.file, ref::size, SEEK_SET) && in.finish());
    assert(in.open(argv[1], false) && !fseek(in.file, ref::size, SEEK_SET));
    assert(!truncate(argv[1], ref::size + 1));
    assert(!in.finish() && !in.open(argv[1], false));
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'stream'
            subprocess.run(['c++', '-std=c++17', '-x', 'c++', '-', '-o', exe], input=code, text=True, check=True)
            subprocess.run([exe, Path(tmp) / 'ref', Path(tmp) / 'link'], check=True, timeout=5,
                           stdout=subprocess.PIPE)

    def test_private_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'dispatch'
            subprocess.run(['c++', '-std=c++17', '-I', SYCL, '-I', ROOT / 'ggml/include',
                            '-x', 'c++', '-', '-o', exe], input=fixture(), text=True, check=True)
            for case in ['tiled', 'serial', 'deferred', 'alias', 'precision', 'phase', 'graph', 'query',
                         'first', 'late', 'pin', 'empty', 'probe-serial', 'probe-tiled', 'bad-empty',
                         'bad-pin', 'bad-name', 'bad-alias', 'bad-stale', 'bad-deferred', 'bad-graph',
                         'bad-phase', 'bad-plan', 'bad-capacity', 'bad-demand']:
                with self.subTest(case=case):
                    subprocess.run([exe, case], check=True, timeout=5, env=dict(os.environ, GGML_SYCL_F16_DOT4='tiled'))


if __name__ == '__main__':
    unittest.main()

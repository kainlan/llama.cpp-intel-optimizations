"""Host-only: exercise the production f16 graph sizing block and plan floor without SYCL."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SYCL = Path(__file__).resolve().parents[1] / 'ggml/src/ggml-sycl'


FIXTURE = r'''
#include "zone-sizing.hpp"
#include "tlsf-allocator.hpp"
#include "f16-dot4.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define GGML_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#define GGML_LOG_WARN(...) std::fprintf(stderr, __VA_ARGS__)
#define GGML_SYCL_F16 1
#define GGML_SYCL_DNNL 1
enum { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_PREC_UNDEFINED };
struct ggml_tensor {
    int type;
    int64_t ne[4];
    const char * name = "test";
    int op_params[1] = {GGML_PREC_UNDEFINED};
};
bool ggml_sycl_tensor_is_weight(const ggml_tensor * t) { return t->type == GGML_TYPE_F16; }
bool ggml_is_contiguous(const ggml_tensor *) { return true; }
// DOT4_POLICY
int64_t ggml_nrows(const ggml_tensor * t) { return t->ne[1] * t->ne[2] * t->ne[3]; }
struct context { int device = 0; } ctx;

bool size_node(const ggml_tensor * src0, const ggml_tensor * src1, bool legacy_draws, bool unified_draws,
               bool split_input, size_t & demand) {
    const ggml_tensor dst{GGML_TYPE_F32, {1, src1->ne[1], src1->ne[2], 1}};
    const auto * node = &dst;
    const bool need_src0_f16 = src0->type != GGML_TYPE_F16;
    const bool need_src1_f16 = src1->type != GGML_TYPE_F16;
    auto ggml_sycl_mul_mat_src0_tensor_split = [&](const ggml_tensor *, int) { return split_input; };
    int tensor_split = 0;
    // GRAPH_SIZING
    (void) split;
    demand = src1_bytes;
    return true;
}

int main(int argc, char **) {
    const bool enabled = argc == 2;
    const char * mode = std::getenv("GGML_SYCL_F16_DOT4");
    // Unset and a value that names no mode take the default, tiled.
    const bool tiled = !mode || std::strcmp(mode, "tiled") == 0 || std::strcmp(mode, "tiled-extra") == 0;
    for (int channels : {8192, 10240, 8191}) {
        for (int tokens : {1, 17, 128, 129, 230, 349, 512, 513}) {
            ggml_tensor a{GGML_TYPE_F16, {4, 1, channels, 1}};
            ggml_tensor b{GGML_TYPE_F32, {4, tokens, channels, 1}};
            size_t demand, plane, full;
            assert(ggml_sycl::zone_dequant_f16_region_bytes(tokens * 4, &plane));
            assert(ggml_sycl::zone_dequant_f16_region_bytes(ggml_nrows(&b) * 4, &full));
            assert(size_node(&a, &b, true, false, false, demand));
            const bool group = tiled && channels == 8192 && tokens > 128;
            const size_t expected = group ? size_t(2048 * tokens * 4 * 2) : (enabled ? plane : full);
            if (demand != expected) {
                std::fprintf(stderr, "C=%d T=%d expected=%zu got=%zu\n", channels, tokens, expected, demand);
                return 1;
            }
            // Reconstruct the reported arena delta, including the scratchpad's TLSF grain.
            // This checks the accounting hypothesis, not the historical identity of the owners.
            if (!enabled && !tiled && ((tokens == 512 && channels != 8191) || (tokens == 349 && channels == 10240))) {
                const size_t mib = 1024 * 1024;
                const size_t plan = size_t(channels) * 1024;
                const size_t pair = 7 * plan;
                const size_t pad = ggml_sycl::tlsf_allocator::round_request(69760, 64);
                assert(pad == 69888);
                const size_t delta = demand - plan + pair + pad;
                assert(delta == (tokens == 349 ? 91574528 : (channels == 8192 ? 80 : 100) * mib + pad));
            }
            // Existing 8/10 MiB plan is never shrunk. A short plan must still cover the aligned op.
            for (size_t plan : {size_t(channels) * 1024, size_t(1)}) {
                size_t capacity = plan;
                auto grow = [&](size_t bytes) { capacity = bytes; return true; };
                assert(ggml_sycl::zone_walk_ensure_dense_buffer(capacity, plan, demand, demand, grow) ==
                       ggml_sycl::ZONE_WALK_BUFFER_RESULT_HELD);
                assert(capacity == std::max(plan, expected));
                assert(capacity >= plane);
            }
            assert(size_node(&a, &b, false, true, false, demand) && demand == full);
            assert(size_node(&a, &b, true, false, true, demand) && demand == full);
            a.type = GGML_TYPE_Q8_0;
            assert(size_node(&a, &b, true, false, false, demand) && demand == full);
            a.type = GGML_TYPE_F16;
            b.ne[2] = 1;
            assert(size_node(&a, &b, true, false, false, demand) && demand == plane);
        }
    }
}
'''


class F16Src1Plane(unittest.TestCase):
    backend: str
    binary: Path

    @classmethod
    def setUpClass(cls):
        cls.backend = (SYCL / 'ggml-sycl.cpp').read_text()
        walk = cls.backend.split('static bool ggml_sycl_dequant_f16_ensure_for_graph(', 1)[1]
        begin = walk.index('size_t src0_bytes = 0;')
        sizing = walk[begin:walk.index('const int  d_begin', begin)]
        start = cls.backend.index('using ggml_sycl::f16_dot4_mode;')
        policy = cls.backend[start:cls.backend.index('// Both small dot routes', start)]
        program = FIXTURE.replace('// GRAPH_SIZING', sizing).replace('// DOT4_POLICY', policy)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.binary = Path(directory.name) / 'walk'
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror=format', '-DZONE_SIZING_STANDALONE',
                        '-I', SYCL, SYCL / 'zone-sizing.cpp', '-x', 'c++', '-', '-o', cls.binary],
                       input=program, text=True, check=True)

    def test_walk(self):
        for switch in ('', '0', '1', 'yes'):
            with self.subTest(switch=switch):
                env = dict(os.environ, GGML_SYCL_ZERO_ALLOC_TRACE='1', GGML_SYCL_F16_DOT4='0')
                env.pop('GGML_SYCL_F16_SRC1_PLANE', None)
                if switch:
                    env['GGML_SYCL_F16_SRC1_PLANE'] = switch
                result = subprocess.run([self.binary] + (['enabled'] if switch == '1' else []),
                                        env=env, capture_output=True, text=True, timeout=10, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('full=33554432 plane=4096', result.stderr)
                self.assertIn('full=41943040 plane=4096', result.stderr)
                self.assertIn('full=28590080 plane=2816', result.stderr)

    def test_tiled_walk(self):
        for mode in ('capture', 'tiled', 'tiled-extra', None):
            for plane in ('0', '1'):
                with self.subTest(mode=mode, plane=plane):
                    env = dict(os.environ, GGML_SYCL_F16_SRC1_PLANE=plane)
                    env.pop('GGML_SYCL_F16_DOT4', None)
                    if mode:
                        env['GGML_SYCL_F16_DOT4'] = mode
                    result = subprocess.run([self.binary] + (['enabled'] if plane == '1' else []),
                                            env=env, capture_output=True, text=True, timeout=10, check=False)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_tiled_submission_failures(self):
        # Run the production submit loop with a declining GEMM. Returning false after a write
        # would let the caller dispatch another implementation over the partially written output.
        start = self.backend.index('if (!convert || !gemm(0, true))', self.backend.index('ggml_sycl_mul_mat_small_dot('))
        loop = self.backend[start:self.backend.index('\n    }\n#endif', start)]
        start = self.backend.index('static bool q4r_placement_enabled()')
        gate = self.backend[start:self.backend.index('\n}', start) + 2]
        source = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include "fallback-error.hpp"
''' + gate + r'''
void check(int64_t tokens, int tiles, bool recording = false) {
    struct { int device; int64_t graph_compute_seq; } ctx{int(tokens == 512), 47 + tokens};
    struct weight { const char * name; } w{tokens == 512 ? "blk.2.probe.weight" : "blk.1.ple_conv1d.weight"};
    const auto * src0 = &w;
    const int64_t batch = 8192 / tiles, elems = 4 * tokens * batch;
    const size_t bytes = 2 * elems;
    struct shape { int64_t ne[4]; } x{{4, tokens, 8192, 1}};
    const auto * src1 = &x;
    static float b[4 * 512 * 8192];
    static uint16_t act[4 * 512 * 8192];
    // 0: descriptor query; 1: first execute (dst untouched); 2..tiles: partial write.
    const int no_decline = tiles + 1;
    for (int fail = 0; fail <= no_decline; ++fail) {
        int queries = 0, marks = 0, copies = 0, submits = 0, commits = 0;
        auto mark_submitted = [&] { assert(++marks == 1 && queries == 1); };
        auto copy = [&](const float * input, uint16_t * output, int64_t n, int) {
            assert(marks == 1 && copies == submits && copies < tiles);
            assert(input == b + copies * elems && output == act && n == elems);
            ++copies;
        };
        std::function<void(const float *, uint16_t *, int64_t, int)> convert = copy;
        const int stream = 0;
        auto gemm = [&](int64_t first, bool query) -> std::optional<int> {
            assert(first == submits * batch);
            if (query) { assert(!copies && ++queries == 1); }
            else { assert(++submits == copies); }
            if (submits == fail) return std::nullopt;
            return submits;
        };
        auto finish = [&](int event) { assert(event == tiles && ++commits == 1); return true; };
        auto submit = [&]() -> bool {
''' + loop + r'''
        };
        try {
            const bool success = submit();
            assert(fail <= 1 || fail == no_decline);
            assert(success == (fail == no_decline));
        } catch (const ggml_sycl_fallback_error & e) {
            assert(fail >= 2 && fail <= tiles && submits == fail);
            assert(std::strcmp(e.what(), "dnnl_decline_after_write:dnnl_gemm") == 0);
        }
        assert(queries == 1 && marks == (fail != 0) && commits == (fail == no_decline));
        assert(submits == copies && submits == (fail == no_decline ? tiles : fail));
    }
}
int main() {
    try {
        check(1, 1);
        check(230, 1);
        check(230, 4);
        check(230, 4, true);
        check(512, 4);
    } catch (const std::exception &) {
        // Direct compute_forward treats this as fatal rather than returning GGML_STATUS_FAILED.
        return 1;
    }
}
'''
        binary = self.binary.with_name('submit')
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-I', SYCL, '-x', 'c++', '-', '-o', binary],
                       input=source, text=True, check=True)
        def audit(value):
            env = dict(os.environ, GGML_SYCL_Q4R_PLACEMENT=value)
            return subprocess.run([binary], env=env, check=True, timeout=10, capture_output=True, text=True).stderr

        for disabled in ('', '0', '1-extra'):
            self.assertEqual(audit(disabled), '')
        # Neither descriptor queries nor refused executes submit anything. A late failure
        # leaves the successful prefix visible. Recording is not a direct submission.
        expected = []
        for tokens, tiles, recording in ((230, 1, 0), (230, 4, 0), (230, 4, 1), (512, 4, 0)):
            batch = 8192 // tiles
            identity = ('device=1 graph=559 weight=blk.2.probe.weight' if tokens == 512 else
                        'device=0 graph=277 weight=blk.1.ple_conv1d.weight')
            for successful in range(1, tiles + 1):
                for i in range(successful):
                    expected.append(f'[SYCL-Q4R-DOT4] {identity} tokens={tokens} first={i * batch} '
                                    f'channels={batch} bytes={8 * tokens * batch} recording={recording}')
        self.assertEqual(audit('1').splitlines(), expected)

    def test_unkeyed_moe_graphlet_rejects_dot4_on_both_bindings(self):
        # Use the backend's actual shape and recording predicates. A same-shape rebind must not
        # be eligible either at record time or when validating a previously cached block.
        start = self.backend.index('using ggml_sycl::f16_dot4_mode;')
        shape = self.backend[start:self.backend.index('static bool ggml_sycl_f16_dot4_admits', start)]
        start = self.backend.index('static bool ggml_sycl_unkeyed_dot4')
        guard = self.backend[start:self.backend.index('static int moe_block_graphlet_requested_size_from_env', start)]
        source = r'''
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "f16-dot4.hpp"
#define GGML_LOG_WARN(...) std::fprintf(stderr, __VA_ARGS__)
#define GGML_SYCL_F16 1
#define GGML_SYCL_DNNL 1
enum { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_OP_FLASH_ATTN_EXT };
enum { GGML_TYPE_F16, GGML_TYPE_F32, GGML_PREC_UNDEFINED };
struct ggml_tensor {
    int type, ne[4];
    int op = GGML_OP_MUL_MAT;
    int op_params[1] = {GGML_PREC_UNDEFINED};
    ggml_tensor * src[2]{};
};
struct ggml_cgraph { int n_nodes; ggml_tensor * nodes[2]; };
bool ggml_sycl_tensor_is_weight(const ggml_tensor * t) { return t->type == GGML_TYPE_F16; }
bool ggml_is_contiguous(const ggml_tensor *) { return true; }
bool ggml_sycl_is_noop(const ggml_tensor *) { return false; }
bool ggml_sycl_flash_attn_graph_allow_enabled() { return false; }
''' + shape + guard + r'''
int main(int argc, char **) {
    const bool enabled = argc == 2;
    ggml_tensor moe{GGML_TYPE_F32, {1, 1, 1, 1}, GGML_OP_MUL_MAT_ID};
    ggml_tensor w{GGML_TYPE_F16, {4, 1, 8192, 1}}, x{GGML_TYPE_F32, {4, 1, 8192, 1}};
    ggml_tensor dot{GGML_TYPE_F32, {1, 1, 8192, 1}};
    dot.src[0] = &w;
    dot.src[1] = &x;
    ggml_tensor w2 = w, x2 = x, dot2 = dot;
    dot2.src[0] = &w2;
    dot2.src[1] = &x2;
    ggml_cgraph graph{2, {&moe, &dot}};
    for (int i = 0; i < 2; ++i) {
        if (i) graph.nodes[1] = &dot2;
        assert(moe_block_graphlet_range_recordable(&graph, 0, 1));
        assert(moe_block_graphlet_range_recordable(&graph, 0, 2) == !enabled);
        assert(ggml_sycl_has_unkeyed_dot4(&graph) == enabled);
    }
    dot2.op_params[0] = 42;
    assert(!ggml_sycl_has_unkeyed_dot4(&graph));
    assert(moe_block_graphlet_range_recordable(&graph, 0, 2));
}
'''
        binary = self.binary.with_name('graphlet')
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-I', SYCL, '-x', 'c++', '-', '-o', binary],
                       input=source, text=True, check=True)
        for mode in ('0', 'capture', 'tiled', 'batched', 'scalar', '1'):
            with self.subTest(mode=mode):
                subprocess.run([binary] + (['enabled'] if mode != '0' else []),
                               env=dict(os.environ, GGML_SYCL_F16_DOT4=mode), check=True)

    def test_plane_lifetime(self):
        # Guard the dispatch and queue assumptions on which this smaller reservation depends.
        op = self.backend.split('inline void ggml_sycl_op_mul_mat_sycl(', 1)[1].split('catch (', 1)[0]
        self.assertIn('zone_dequant_f16_region_bytes(src1_ncols * ne10, &src1_bytes)', op)
        self.assertIn('size_t ne = src1_ncols * ne10;', op)
        self.assertIn('to_fp16_sycl(src1_ddf_i, dst_f16, ne, stream)', op)
        self.assertIn('stream == ctx.stream(id, 0)', op)
        loop = self.backend.split('static bool ggml_sycl_op_mul_mat(', 1)[1]
        loop = loop[:loop.index('dev[i].row_high, src1_ncols, src1_padded_row_size, stream);')]
        self.assertIn('MUL_MAT_SRC1_COL_STRIDE : ne11;', loop)
        self.assertIn('for (int64_t i0 = 0; i0 < ne13 * ne12; ++i0)', loop)
        common = (SYCL / 'common.hpp').read_text()
        ensure = common.split('inline void * ggml_sycl_runtime_scratch_ensure(', 1)[1].split('\n}', 1)[0]
        self.assertIn('GGML_ASSERT(queue.has_property<sycl::property::queue::in_order>()', ensure)
        self.assertIn('retain_handles_until_event({ std::move(backing) }', ensure)


if __name__ == '__main__':
    unittest.main()

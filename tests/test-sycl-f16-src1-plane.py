"""Host-only: exercise the production f16 graph sizing block and plan floor without SYCL."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SYCL = Path(__file__).resolve().parents[1] / 'ggml/src/ggml-sycl'


FIXTURE = r'''
#include "zone-sizing.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define GGML_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#define GGML_LOG_WARN(...) std::fprintf(stderr, __VA_ARGS__)
enum { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0 };
struct ggml_tensor { int type; int64_t ne[4]; const char * name = "test"; };
int64_t ggml_nrows(const ggml_tensor * t) { return t->ne[1] * t->ne[2] * t->ne[3]; }
struct context { int device = 0; } ctx;

bool size_node(const ggml_tensor * src0, const ggml_tensor * src1, bool legacy_draws, bool unified_draws,
               bool split_input, size_t & demand) {
    const auto * node = src1;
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
    for (int channels : {8192, 10240}) {
        for (int tokens : {1, 17, 230, 349, 512}) {
            ggml_tensor a{GGML_TYPE_F16, {4, 1, channels, 1}};
            ggml_tensor b{GGML_TYPE_F32, {4, tokens, channels, 1}};
            size_t demand, plane, full;
            assert(ggml_sycl::zone_dequant_f16_region_bytes(tokens * 4, &plane));
            assert(ggml_sycl::zone_dequant_f16_region_bytes(ggml_nrows(&b) * 4, &full));
            assert(size_node(&a, &b, true, false, false, demand));
            assert(demand == (enabled ? plane : full));
            // Existing 8/10 MiB plan is never shrunk. A short plan must still cover the aligned op.
            for (size_t plan : {size_t(channels) * 1024, size_t(1)}) {
                size_t capacity = plan;
                auto grow = [&](size_t bytes) { capacity = bytes; return true; };
                assert(ggml_sycl::zone_walk_ensure_dense_buffer(capacity, plan, demand, demand, grow) ==
                       ggml_sycl::ZONE_WALK_BUFFER_RESULT_HELD);
                assert(capacity == std::max(plan, enabled ? plane : full));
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
        program = FIXTURE.replace('// GRAPH_SIZING', sizing)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.binary = Path(directory.name) / 'walk'
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror=format', '-DZONE_SIZING_STANDALONE',
                        '-I', SYCL, SYCL / 'zone-sizing.cpp', '-x', 'c++', '-', '-o', cls.binary],
                       input=program, text=True, check=True)

    def test_walk(self):
        for switch in ('', '0', '1', 'yes'):
            with self.subTest(switch=switch):
                env = dict(os.environ, GGML_SYCL_ZERO_ALLOC_TRACE='1')
                env.pop('GGML_SYCL_F16_SRC1_PLANE', None)
                if switch:
                    env['GGML_SYCL_F16_SRC1_PLANE'] = switch
                result = subprocess.run([self.binary] + (['enabled'] if switch == '1' else []),
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('full=33554432 plane=4096', result.stderr)
                self.assertIn('full=41943040 plane=4096', result.stderr)
                self.assertIn('full=28590080 plane=2816', result.stderr)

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

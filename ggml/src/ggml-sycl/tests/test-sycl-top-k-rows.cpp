// The SYCL kernel of "ggml_internal_top_k_rows" (llama.cpp-i7kf) against the CPU op, bit for bit, on random inputs:
// dead picks (-inf, NaN, out of range), duplicate picks, cells outside the KV, the missing tail, padding, a short dst
// and strided operands, for I32 and F16 and for 1 to 4 rows.
//
//   test-sycl-top-k-rows --rule   the per-entry rule of top-k-rows-rule.hpp, run by a host loop. No SYCL object is
//                                 created, so no device is touched.
//   test-sycl-top-k-rows          the kernel of top-k-rows-kernel.hpp on the opencl:cpu device
//   test-sycl-top-k-rows --gpu    the same kernel on the selected GPU
//
// Both modes also run the predicate matrix. The reference is ggml-cpu's compute of the same node.
// Exit 77 (ctest SKIP) when the device of the mode is not visible -- a skip is not a pass.

#include "../top-k-rows-kernel.hpp"
#include "../top-k-rows-rule.hpp"
#include "ggml-cpu.h"
#include "sycl-kernel-profiler-off.hpp"
#include "sycl-test-skip.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace ggml_sycl_top_k_rows;

namespace {

int g_cases  = 0;
int g_failed = 0;

std::mt19937 g_rng(20261225);

int rnd(int lo, int hi) {  // [lo, hi]
    return std::uniform_int_distribution<int>(lo, hi)(g_rng);
}

void expect(bool ok, const char * what) {
    g_cases++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL: %s\n", what);
    }
}

constexpr size_t ARENA_SIZE = 16u << 20;

struct shape {
    ggml_type type;
    int       n_top, n_pool, n_blk, n_extra, n_res, n_kv;
    int       ne1, ne2;  // rows = ne1 * ne2
    bool      strided;
};

struct nodes {
    ggml_tensor * top_k;
    ggml_tensor * score;
    ggml_tensor * blocks;
    ggml_tensor * extra;
    ggml_tensor * dst;
};

// A tensor of the given extent; strided: a view with a padded row and a doubled element stride into a larger tensor.
ggml_tensor * new_operand(ggml_context * ctx, ggml_type type, int ne0, int ne1, int ne2, bool strided) {
    if (!strided) {
        return ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    }
    ggml_tensor * base = ggml_new_tensor_3d(ctx, type, 2 * ne0 + 3, ne1, ne2);
    memset(base->data, 0x11, ggml_nbytes(base));
    ggml_tensor * view = ggml_view_3d(ctx, base, ne0, ne1, ne2, base->nb[1], base->nb[2], 0);
    view->nb[0]        = 2 * ggml_type_size(type);
    return view;
}

void fill_i32(ggml_tensor * t, int lo, int hi) {
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
            for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                *(int32_t *) ((char *) t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2]) = rnd(lo, hi);
            }
        }
    }
}

void fill_score(ggml_tensor * t, int & n_dead) {
    const float inf = std::numeric_limits<float>::infinity();
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
            for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                const int kind = rnd(0, 15);
                float     v    = (float) rnd(-1000, 1000) / 7.0f;
                if (kind < 3) {
                    v = -inf;
                    n_dead++;
                } else if (kind == 3) {
                    v = std::numeric_limits<float>::quiet_NaN();
                    n_dead++;
                } else if (kind == 4) {
                    v = inf;
                }
                memcpy((char *) t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2], &v, sizeof(v));
            }
        }
    }
}

// the node qsa_top_k_rows of src/models/qwen4exp.cpp builds
ggml_tensor * new_top_k_rows(ggml_context * ctx,
                             ggml_tensor *  top_k,
                             ggml_tensor *  score,
                             ggml_tensor *  blocks,
                             ggml_tensor *  extra,
                             ggml_type      type,
                             int            n_res,
                             int            n_kv,
                             int            n_group,
                             const char *   id = "ggml_internal_top_k_rows") {
    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res    = ggml_custom_4d(ctx, type, n_res, top_k->ne[1], top_k->ne[2], top_k->ne[3], args, 4, nullptr,
                                          GGML_N_TASKS_MAX, const_cast<char *>(id));
    const int32_t params[2] = { n_kv, n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}

nodes make_nodes(ggml_context * ctx, const shape & s, int & n_dead) {
    nodes n;
    n.top_k  = new_operand(ctx, GGML_TYPE_I32, s.n_top, s.ne1, s.ne2, s.strided);
    n.score  = new_operand(ctx, GGML_TYPE_F32, s.n_pool, s.ne1, s.ne2, s.strided);
    n.blocks = new_operand(ctx, GGML_TYPE_I32, s.n_blk, s.n_pool, 1, s.strided);
    n.extra  = new_operand(ctx, GGML_TYPE_I32, s.n_extra, s.ne1, s.ne2, s.strided);
    fill_i32(n.top_k, -1, s.n_pool);  // out of range on both sides; a small pool gives duplicate picks
    fill_score(n.score, n_dead);
    fill_i32(n.blocks, -2, s.n_kv + 2);
    fill_i32(n.extra, -2, s.n_kv + 2);
    n.dst = new_top_k_rows(ctx, n.top_k, n.score, n.blocks, n.extra, s.type, s.n_res, s.n_kv, 1);
    return n;
}

// Runs one shape: the CPU op into the node, the code under test into `out`, byte compare.
void test_shape(sycl::queue * q, void * arena, void * out, const shape & s, int & n_dead) {
    ggml_init_params params = { ARENA_SIZE, arena, false };
    ggml_context *   ctx    = ggml_init(params);

    const nodes   n  = make_nodes(ctx, s, n_dead);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, n.dst);
    const bool computed = ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS;

    top_k_rows_args a = top_k_rows_shape(n.dst);
    a.top_k           = static_cast<const int32_t *>(n.top_k->data);
    a.score           = static_cast<const float *>(n.score->data);
    a.blocks          = static_cast<const int32_t *>(n.blocks->data);
    a.extra           = static_cast<const int32_t *>(n.extra->data);
    a.dst             = out;

    const size_t nbytes = ggml_nbytes(n.dst);
    memset(out, 0x5A, nbytes);
    if (q == nullptr) {
        for (int64_t ir = 0; ir < a.ne1 * a.ne2 * a.ne3; ++ir) {
            const top_k_rows_row r = top_k_rows_row_at(a, ir);
            for (int64_t t = top_k_rows_tail(a) - 1; t >= 0; --t) {
                top_k_rows_put_tail(a, r, t);
            }
            for (int64_t w = a.n_top - 1; w >= 0; --w) {
                const int32_t p    = top_k_rows_pick(a, r, w);
                int64_t       rank = 0;
                for (int64_t j = 0; j < a.n_top; ++j) {
                    rank += top_k_rows_before(top_k_rows_pick(a, r, j), j, p, w);
                }
                for (int64_t k = a.n_blk - 1; k >= 0; --k) {
                    top_k_rows_put_cell(a, r, p, rank, k);
                }
            }
        }
    } else {
        top_k_rows_launch(*q, a).wait_and_throw();
    }

    char what[256];
    snprintf(what, sizeof(what), "%s top=%d pool=%d blk=%d extra=%d res=%d kv=%d rows=%dx%d strided=%d",
             ggml_type_name(s.type), s.n_top, s.n_pool, s.n_blk, s.n_extra, s.n_res, s.n_kv, s.ne1, s.ne2,
             (int) s.strided);
    expect(computed && ggml_sycl_top_k_rows::op_supported(n.dst) && memcmp(out, n.dst->data, nbytes) == 0, what);

    ggml_free(ctx);
}

void test_cells(sycl::queue * q, void * arena, void * out) {
    int       n_dead = 0;
    const int before = g_cases;
    for (ggml_type type : { GGML_TYPE_I32, GGML_TYPE_F16 }) {
        for (int rows = 1; rows <= 4; ++rows) {
            for (bool strided : { false, true }) {
                // kpool 64 and top_k/kpool picks, as Qwen3.8 builds it: n_res past the picks' blocks and the tail
                test_shape(q, arena, out, { type, 32, 96, 64, 63, 2112 + 64, 8192, rows, 1, strided }, n_dead);
                // more picks than one sub-group ranks at once, blocks that do not fill one
                test_shape(q, arena, out, { type, 77, 90, 4, 3, 320, 360, rows, 1, strided }, n_dead);
                test_shape(q, arena, out, { type, 33, 40, 37, 5, 1280, 1500, rows, 1, strided }, n_dead);
                // small pool: duplicate picks, padding after the tail
                test_shape(q, arena, out, { type, 5, 5, 4, 3, 32, 100, rows, 1, strided }, n_dead);
                // no padding at all
                test_shape(q, arena, out, { type, 7, 12, 4, 3, 31, 40, rows, 1, strided }, n_dead);
                // a dst shorter than the picks' blocks
                test_shape(q, arena, out, { type, 7, 12, 4, 3, 17, 40, rows, 1, strided }, n_dead);
                test_shape(q, arena, out, { type, 1, 1, 1, 1, 2, 1, rows, 1, strided }, n_dead);
            }
        }
        test_shape(q, arena, out, { type, 6, 9, 8, 7, 64, 500, 2, 2, false }, n_dead);
        for (int i = 0; i < 60; ++i) {
            const int n_pool = rnd(1, 40);
            const int n_top  = rnd(1, n_pool);
            const int n_blk  = rnd(1, 16);
            const int n_ext  = rnd(1, 15);
            test_shape(q, arena, out,
                       { type, n_top, n_pool, n_blk, n_ext, n_top * n_blk + n_ext + rnd(0, 20), rnd(1, 700), rnd(1, 4),
                         1, rnd(0, 1) == 1 },
                       n_dead);
        }
    }
    // the comparisons above covered dead picks, and a loop that stopped running cannot pass in silence
    expect(n_dead > 100, "dead scores occurred");
    expect(g_cases - before >= 200, "cell comparisons ran");
}

void test_predicate() {
    ggml_init_params params = { ARENA_SIZE, nullptr, false };
    ggml_context *   ctx    = ggml_init(params);

    ggml_tensor * top_k  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
    ggml_tensor * score  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, 2);
    ggml_tensor * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 10);
    ggml_tensor * extra  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 7, 2);

    auto node = [&](ggml_type type, int n_group) {
        return new_top_k_rows(ctx, top_k, score, blocks, extra, type, 64, 100, n_group);
    };

    expect(op_supported(node(GGML_TYPE_I32, 1)), "admits I32 row lists");
    expect(op_supported(node(GGML_TYPE_F16, 1)), "admits F16 row masks");
    expect(!op_supported(node(GGML_TYPE_F32, 1)), "declines an F32 row mask");
    expect(!op_supported(node(GGML_TYPE_I32, 2)), "declines a group of two rows");
    expect(!op_supported(new_top_k_rows(ctx, top_k, score, blocks, extra, GGML_TYPE_I32, 64, 0, 1)), "declines n_kv 0");
    expect(!op_supported(
               new_top_k_rows(ctx, top_k, score, blocks, extra, GGML_TYPE_I32, 64, 100, 1, "ggml_internal_other")),
           "declines another internal op");
    expect(!op_supported(ggml_add(ctx, score, score)), "declines a node that is not a custom op");
    expect(!op_supported(nullptr), "declines no node");

    for (int rows : { 4, 5 }) {
        ggml_tensor * k  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, rows);
        ggml_tensor * s  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, rows);
        ggml_tensor * e  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 7, rows);
        const bool    ok = op_supported(new_top_k_rows(ctx, k, s, blocks, e, GGML_TYPE_I32, 64, 100, 1));
        expect(ok == (rows == 4), rows == 4 ? "admits four rows" : "declines five rows");
    }

    ggml_tensor * score_short = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, 2);
    expect(!op_supported(new_top_k_rows(ctx, top_k, score_short, blocks, extra, GGML_TYPE_I32, 64, 100, 1)),
           "declines a score row that does not cover the blocks");
    ggml_tensor * score_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 10, 2);
    expect(!op_supported(new_top_k_rows(ctx, top_k, score_f16, blocks, extra, GGML_TYPE_I32, 64, 100, 1)),
           "declines an F16 score");
    ggml_tensor * extra_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 7, 3);
    expect(!op_supported(new_top_k_rows(ctx, top_k, score, blocks, extra_rows, GGML_TYPE_I32, 64, 100, 1)),
           "declines extra cells of another row count");
    ggml_tensor * blocks_3d = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 8, 10, 2);
    expect(!op_supported(new_top_k_rows(ctx, top_k, score, blocks_3d, extra, GGML_TYPE_I32, 64, 100, 1)),
           "declines a 3-D block table");

    ggml_tensor * no_extra = node(GGML_TYPE_I32, 1);
    no_extra->src[3]       = nullptr;
    expect(!op_supported(no_extra), "declines a missing operand");

    ggml_free(ctx);
}

}  // namespace

int main(int argc, char ** argv) {
    const bool rule = argc == 2 && strcmp(argv[1], "--rule") == 0;
    const bool gpu  = argc == 2 && strcmp(argv[1], "--gpu") == 0;
    if (argc > 1 && !rule && !gpu) {
        fprintf(stderr, "usage: %s [--rule | --gpu]\n", argv[0]);
        return 1;
    }

    test_predicate();

    if (rule) {
        std::vector<char> arena(ARENA_SIZE);
        std::vector<char> out(1u << 20);
        test_cells(nullptr, arena.data(), out.data());
    } else {
        std::vector<sycl::device> devs;
        try {
            devs = sycl::device::get_devices(gpu ? sycl::info::device_type::gpu : sycl::info::device_type::cpu);
        } catch (const sycl::exception & e) {
            fprintf(stderr, "SYCL exception while enumerating devices: %s\n", e.what());
        }
        if (devs.empty()) {
            fprintf(stderr, "SKIP: no SYCL %s device visible; this run proves NOTHING about the top-k rows kernel.\n",
                    gpu ? "GPU" : "CPU");
            return g_failed == 0 ? SYCL_TEST_SKIP : 1;
        }
        printf("device: %s\n", devs[0].get_info<sycl::info::device::name>().c_str());
        sycl::queue q(devs[0], sycl::property::queue::in_order{});
        void *      arena = sycl::malloc_shared(ARENA_SIZE, q);
        void *      out   = sycl::malloc_shared(1u << 20, q);
        if (arena == nullptr || out == nullptr) {
            fprintf(stderr, "FAIL: USM allocation\n");
            return 1;
        }
        test_cells(&q, arena, out);
        sycl::free(arena, q);
        sycl::free(out, q);
    }

    printf("%s: %d checks, %d failed\n", rule ? "rule" : "kernel", g_cases, g_failed);
    return g_failed == 0 ? 0 : 1;
}

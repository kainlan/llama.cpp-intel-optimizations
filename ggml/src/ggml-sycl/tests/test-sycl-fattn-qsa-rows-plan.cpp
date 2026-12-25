// Host test of the plan of the row-list flash attention kernel (fattn-qsa-rows.hpp, llama.cpp-pdlw): which ops it
// accepts and how it divides them. It builds tensor headers by hand, reads no data and links nothing.
#include "fattn-qsa-rows.hpp"

#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace qsa = ggml_sycl::qsa_rows;

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

static size_t elem_size(ggml_type t) {
    return t == GGML_TYPE_F16 ? 2 : 4;
}

static void set_shape(ggml_tensor & t, ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    t       = ggml_tensor{};
    t.type  = type;
    t.ne[0] = n0;
    t.ne[1] = n1;
    t.ne[2] = n2;
    t.ne[3] = n3;
    t.nb[0] = elem_size(type);
    for (int i = 1; i < 4; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
}

// A decode step: n_batch query rows in each of n_stream streams, 16 query heads over 2 KV heads of 256, a list of
// n_cells cells into a K/V of 4096 rows.
struct graph {
    ggml_tensor q, k, v, mask, rows, sinks, dst;

    graph(int64_t n_cells, int64_t n_batch = 1, int64_t n_stream = 1) {
        set_shape(q, GGML_TYPE_F32, 256, n_batch, 16, n_stream);
        set_shape(k, GGML_TYPE_F16, 256, 4096, 2, 1);
        set_shape(v, GGML_TYPE_F16, 256, 4096, 2, 1);
        set_shape(mask, GGML_TYPE_F16, n_cells, n_batch, 1, n_stream);
        set_shape(rows, GGML_TYPE_I32, n_cells, n_stream, 1, 1);
        set_shape(dst, GGML_TYPE_F32, 256, 16, n_batch, n_stream);
        set_shape(sinks, GGML_TYPE_F32, 16, 1, 1, 1);
        dst.src[0] = &q;
        dst.src[1] = &k;
        dst.src[2] = &v;
        dst.src[3] = &mask;
        dst.src[5] = &rows;
    }

    void set_param(int slot, float value) { std::memcpy((char *) dst.op_params + slot * 4, &value, 4); }

    qsa::plan plan() const { return qsa::make_plan(&dst); }

    qsa::reason why() const { return plan().why; }
};

static void test_sizes() {
    {
        const qsa::plan p = graph(0).plan();
        CHECK(p.accepted && p.why == qsa::reason::ACCEPT);
        CHECK(p.n_tiles == 0 && p.n_splits == 1 && p.partial_floats == 0 && p.n_work_groups == 2);
    }
    {
        const qsa::plan p = graph(1).plan();
        CHECK(p.accepted && p.n_tiles == 1 && p.n_splits == 1 && p.tiles_per_split == 1 && p.partial_floats == 0);
        CHECK(p.group == 8 && p.head_dim == 256);
    }
    // 512 cells fit one split: no merge
    CHECK(graph(512).plan().n_splits == 1);
    CHECK(graph(513).plan().n_splits == 2);
    for (const int64_t n : { 2048, 2051 }) {
        const qsa::plan p = graph(n).plan();
        CHECK(p.accepted && p.n_tiles == (n + 15) / 16);
        // the splits cover every tile and none is empty
        CHECK(p.tiles_per_split * p.n_splits >= p.n_tiles);
        CHECK(p.tiles_per_split * (p.n_splits - 1) < p.n_tiles);
        CHECK(p.n_splits > 1 && p.n_work_groups == 2 * p.n_splits);
        CHECK(p.partial_floats == (size_t) 16 * p.n_splits * 258);
    }
    CHECK(graph(1 << 20).plan().n_splits == qsa::MAX_SPLITS);
    CHECK(graph(1792).plan().slm_bytes <= 64 * 1024);
}

// The scratch a launch writes depends on the variant: the dispatcher and the device test size it with this.
static void test_variant_scratch() {
    const qsa::plan short_list = graph(100, 2, 1).plan();
    const qsa::plan long_list  = graph(2304, 2, 1).plan();
    CHECK(qsa::variant_partial_floats(short_list, qsa::variant::SG16) == short_list.partial_floats);
    CHECK(qsa::variant_partial_floats(long_list, qsa::variant::SG16) == long_list.partial_floats);
    // a thread per part and a merge in SLM: no scratch at any length
    for (const qsa::variant v :
         { qsa::variant::P32, qsa::variant::P32_PF, qsa::variant::P64_PF, qsa::variant::H2_PF }) {
        CHECK(qsa::variant_splits(long_list, v) == 1);
        CHECK(qsa::variant_partial_floats(long_list, v) == 0);
    }
    // eight work-groups per (query row, head) at any length, one record of 258 floats each
    CHECK(qsa::variant_splits(short_list, qsa::variant::L1_SHARE) == 8);
    CHECK(qsa::variant_partial_floats(short_list, qsa::variant::L1_SHARE) == (size_t) 2 * 16 * 8 * 258);
    CHECK(qsa::variant_partial_floats(long_list, qsa::variant::L1_SHARE) == (size_t) 2 * 16 * 8 * 258);
}

static void test_query_rows() {
    for (int n = 1; n <= 4; ++n) {
        CHECK(graph(100, n, 1).plan().accepted);
        CHECK(graph(100, 1, n).plan().accepted);
    }
    CHECK(graph(100, 2, 2).plan().n_query_rows == 4);
    CHECK(graph(100, 5, 1).why() == qsa::reason::QUERY_ROWS);
    CHECK(graph(100, 1, 5).why() == qsa::reason::QUERY_ROWS);
    CHECK(graph(100, 3, 2).why() == qsa::reason::QUERY_ROWS);
}

static void test_declines() {
    {
        graph g(100);
        g.dst.src[5] = nullptr;
        CHECK(g.why() == qsa::reason::NO_ROW_LIST);
    }
    {
        graph g(100);
        g.dst.src[3] = nullptr;
        CHECK(g.why() == qsa::reason::NO_ROW_LIST);
    }
    {
        graph g(100);
        g.dst.src[4] = &g.sinks;
        CHECK(g.why() == qsa::reason::SINKS);
    }
    for (int slot = 6; slot <= 8; ++slot) {
        graph g(100);
        g.dst.src[slot] = &g.sinks;
        CHECK(g.why() == qsa::reason::BIAS);
    }
    {
        graph g(100);
        g.set_param(1, 8.0f);
        CHECK(g.why() == qsa::reason::ALIBI);
    }
    {
        graph g(100);
        g.set_param(2, 30.0f);
        CHECK(g.why() == qsa::reason::SOFTCAP);
    }
    {
        graph g(100);
        g.dst.op_params[5] = 1;
        CHECK(g.why() == qsa::reason::PAGED);
    }
    {
        graph g(100);
        g.q.type  = GGML_TYPE_F16;
        g.q.nb[0] = 2;
        CHECK(g.why() == qsa::reason::ACCEPT);
    }
    for (ggml_tensor graph::* t : { &graph::k, &graph::v, &graph::mask }) {
        graph g(100);
        (g.*t).type = GGML_TYPE_F32;
        CHECK(g.why() == qsa::reason::TYPE);
    }
    {
        graph g(100);
        g.k.ne[0] = g.v.ne[0] = g.q.ne[0] = 192;
        CHECK(g.why() == qsa::reason::HEAD_DIM);
    }
    {
        graph g(100);
        g.v.ne[0] = 128;
        CHECK(g.why() == qsa::reason::HEAD_DIM);
    }
    {
        graph g(100);
        g.k.ne[2] = g.v.ne[2] = 3;
        CHECK(g.why() == qsa::reason::HEADS);
    }
    {
        graph g(100);
        g.q.ne[2] = 40;
        CHECK(g.why() == qsa::reason::HEADS);
    }
    {
        graph g(100);
        g.rows.ne[0] = 99;
        CHECK(g.why() == qsa::reason::SHAPE);
    }
    {
        graph g(100);
        g.k.ne[3] = g.v.ne[3] = 2;
        CHECK(g.why() == qsa::reason::SHAPE);
    }
    {
        graph g(100, 1, 2);
        g.rows.ne[1] = 1;
        CHECK(g.why() == qsa::reason::SHAPE);
    }
    {
        graph g(100);
        g.k.nb[0] = 4;
        CHECK(g.why() == qsa::reason::LAYOUT);
    }
    {
        graph g(100);
        g.dst.nb[1] = 2048;
        CHECK(g.why() == qsa::reason::LAYOUT);
    }
}

int main() {
    test_sizes();
    test_variant_scratch();
    test_query_rows();
    test_declines();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("fattn-qsa-rows plan: all checks passed\n");
    return 0;
}

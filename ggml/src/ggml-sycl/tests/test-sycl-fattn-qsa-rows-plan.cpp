// Host test of the plan of the row-list flash attention kernel (fattn-qsa-rows.hpp, llama.cpp-pdlw): which ops it
// accepts, how it divides them and where their K/V may sit. It builds tensor headers by hand and reads no data.
#include "fattn-qsa-rows.hpp"
#include "ggml-backend-impl.h"  // a buffer that is not host memory, built by hand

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

// A work-group per (query row, head) at any list length: nothing is merged between work-groups, so the plan asks for no
// scratch.
static void test_sizes() {
    for (const int64_t n : { 0, 1, 512, 513, 2048, 2051, 1 << 20 }) {
        const qsa::plan p = graph(n).plan();
        CHECK(p.accepted && p.why == qsa::reason::ACCEPT);
        CHECK(p.n_cells == n && p.head_dim == 256 && p.n_head == 16 && p.group == 8);
        CHECK(p.n_work_groups == 16);
    }
    CHECK(graph(100, 3, 1).plan().n_work_groups == 3 * 16);
    CHECK(graph(100, 2, 2).plan().n_work_groups == 4 * 16);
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

static void test_kv_in_host_memory() {
    ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
    CHECK(host != nullptr);
    ggml_backend_buffer_type device_buft{};  // no is_host: device memory
    ggml_backend_buffer      device{};
    device.buft = &device_buft;
    {
        graph g(100);
        CHECK(!qsa::kv_in_host_memory(&g.dst));
        g.q.buffer = g.mask.buffer = g.rows.buffer = host;
        g.k.buffer = g.v.buffer = &device;
        CHECK(!qsa::kv_in_host_memory(&g.dst));
        g.k.buffer = host;
        CHECK(qsa::kv_in_host_memory(&g.dst));
    }
    {
        graph g(100);
        g.v.buffer = host;
        CHECK(qsa::kv_in_host_memory(&g.dst));
    }
    {
        // the cache's K and V are views of the cache tensor, which owns the buffer
        graph       g(100);
        ggml_tensor cache{};
        cache.buffer = host;
        g.k.view_src = &cache;
        CHECK(qsa::kv_in_host_memory(&g.dst));
    }
    ggml_backend_buffer_free(host);
}

int main() {
    test_sizes();
    test_query_rows();
    test_declines();
    test_kv_in_host_memory();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("fattn-qsa-rows plan: all checks passed\n");
    return 0;
}

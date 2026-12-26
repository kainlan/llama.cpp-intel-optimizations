// The accept-or-decline rule of the fused Qwen4 decode MoE block (ggml-sycl/qwen4-decode-moe.hpp). The graphs here are
// built with the ops llm_graph_context::build_moe_ffn and build_ffn use for Qwen4; no weight data, no device.

#include "ggml.h"
#include "qwen4-decode-moe.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace ggml_sycl::qwen4_moe;

static int n_failed = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
            n_failed++;                                                     \
        }                                                                   \
    } while (0)

#define CHECK_DECLINE(facts_, want)                                                                     \
    do {                                                                                                \
        const decline got = decide(facts_);                                                             \
        if (got != (want)) {                                                                            \
            fprintf(stderr, "FAIL %s:%d: decided %s, want %s\n", __func__, __LINE__, decline_name(got), \
                    decline_name(want));                                                                \
            n_failed++;                                                                                 \
        }                                                                                               \
    } while (0)

struct graph_opts {
    int   rows       = 1;
    float w_scale    = 0.0f;   // != 0: SCALE after the weight normalization
    float w_bias     = 0.0f;   // != 0: a biased SCALE, which the block does not apply
    bool  shared     = true;   // the shared expert and its gate
    bool  ascending  = false;  // argsort order
    bool  stranger   = false;  // an unrelated node between the router and the experts
    bool  probs_read = false;  // another node reads the router probabilities after the block
    float sm_scale   = 1.0f;   // of the router softmax
    bool  sm_mask    = false;
};

struct graph {
    ggml_context * ctx   = nullptr;
    ggml_cgraph *  gf    = nullptr;
    ggml_tensor *  probs = nullptr;
    ggml_tensor *  out   = nullptr;
    int            sm    = -1;  // node index of the router softmax

    ~graph() { ggml_free(ctx); }
};

static void build(graph & g, const graph_opts & o) {
    ggml_init_params ip = { 4u * 1024 * 1024, nullptr, /*no_alloc=*/true };
    g.ctx               = ggml_init(ip);
    ggml_context * c    = g.ctx;
    g.gf                = ggml_new_graph_custom(c, 512, false);

    const int64_t rows        = o.rows;
    ggml_tensor * x           = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, rows);
    ggml_tensor * gate_inp    = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, N_EXPERTS);
    ggml_tensor * gate_inp_sh = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, 1);
    ggml_tensor * gate_sh     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF);
    ggml_tensor * up_sh       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF);
    ggml_tensor * down_sh     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_FF, N_EMBD);
    ggml_tensor * gate_exps   = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF, N_EXPERTS);
    ggml_tensor * up_exps     = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_EMBD, N_FF, N_EXPERTS);
    ggml_tensor * down_exps   = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, N_FF, N_EMBD, N_EXPERTS);

    ggml_tensor * logits = ggml_mul_mat(c, gate_inp, x);
    ggml_tensor * mask   = o.sm_mask ? ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EXPERTS, rows) : nullptr;
    ggml_tensor * probs  = ggml_soft_max_ext(c, logits, mask, o.sm_scale, 0.0f);
    ggml_tensor * ids;
    if (o.ascending) {
        ggml_tensor * sorted = ggml_argsort(c, probs, GGML_SORT_ORDER_ASC);
        ids = ggml_view_4d(c, sorted, TOP_K, sorted->ne[1], 1, 1, sorted->nb[1], sorted->nb[2], sorted->nb[3], 0);
    } else {
        ids = ggml_argsort_top_k(c, probs, TOP_K);
    }
    ggml_tensor * probs3  = ggml_reshape_3d(c, probs, 1, N_EXPERTS, rows);
    ggml_tensor * weights = ggml_get_rows(c, probs3, ids);
    weights               = ggml_reshape_2d(c, weights, TOP_K, rows);
    ggml_tensor * sum     = ggml_sum_rows(c, weights);
    sum                   = ggml_clamp(c, sum, 6.103515625e-5f, INFINITY);
    weights               = ggml_div(c, weights, sum);
    weights               = ggml_reshape_3d(c, weights, 1, TOP_K, rows);
    if (o.w_scale != 0.0f || o.w_bias != 0.0f) {
        weights = ggml_scale_bias(c, weights, o.w_scale != 0.0f ? o.w_scale : 1.0f, o.w_bias);
    }
    ggml_build_forward_expand(g.gf, weights);
    ggml_build_forward_expand(g.gf, x);
    if (o.stranger) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, gate_inp_sh));
    }

    ggml_tensor * xr      = ggml_reshape_3d(c, x, N_EMBD, 1, rows);
    ggml_tensor * up      = ggml_mul_mat_id(c, up_exps, xr, ids);
    ggml_tensor * gate    = ggml_mul_mat_id(c, gate_exps, xr, ids);
    ggml_tensor * glu     = ggml_swiglu_split(c, gate, up);
    ggml_tensor * down    = ggml_mul_mat_id(c, down_exps, glu, ids);
    ggml_tensor * experts = ggml_mul(c, down, weights);
    ggml_build_forward_expand(g.gf, experts);

    ggml_tensor * views[TOP_K];
    for (int i = 0; i < TOP_K; i++) {
        views[i] = ggml_view_2d(c, experts, N_EMBD, rows, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(g.gf, views[i]);
    }
    ggml_tensor * out = views[0];
    for (int i = 1; i < TOP_K; i++) {
        out = ggml_add(c, out, views[i]);
        ggml_build_forward_expand(g.gf, out);
    }

    if (o.shared) {
        ggml_tensor * sh_up   = ggml_mul_mat(c, up_sh, x);
        ggml_tensor * sh_gate = ggml_mul_mat(c, gate_sh, x);
        ggml_tensor * sh_glu  = ggml_swiglu_split(c, sh_gate, sh_up);
        ggml_tensor * sh_down = ggml_mul_mat(c, down_sh, sh_glu);
        ggml_tensor * sg      = ggml_sigmoid(c, ggml_mul_mat(c, gate_inp_sh, x));
        out                   = ggml_add(c, out, ggml_mul(c, sh_down, sg));
    }
    ggml_build_forward_expand(g.gf, out);
    if (o.probs_read) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, probs));
    }

    g.probs = probs;
    g.out   = out;
    for (int i = 0; i < g.gf->n_nodes; i++) {
        if (g.gf->nodes[i] == probs) {
            g.sm = i;
        }
    }
}

// Facts of a block that is fully on the card with every weight in the layout the kernels read.
static facts good_facts(const graph & g, const block & b) {
    facts f = facts_of(g.gf, b);
    for (int r = 0; r < W_COUNT; r++) {
        weight_fact & w   = f.weights[r];
        w.layout          = w.type == GGML_TYPE_F32 ? weight_layout::AOS : weight_layout::SOA;
        w.on_card         = true;
        w.experts_on_card = r >= W_GATE_EXPS ? N_EXPERTS : 0;
    }
    f.max_work_group = 1024;
    return f;
}

static bool match(const graph_opts & o, graph & g, block & b) {
    build(g, o);
    return walk(g.gf, g.sm, b);
}

static void qwen4_block_is_accepted_for_one_to_four_rows() {
    for (int rows = 1; rows <= MAX_ROWS; rows++) {
        graph      g;
        block      b;
        graph_opts o;
        o.rows = rows;
        CHECK(match(o, g, b));
        if (!b.out) {
            continue;
        }
        CHECK(b.out == g.out);
        CHECK(b.weight_scale == 1.0f);
        CHECK(b.clamp_min == 6.103515625e-5f);
        CHECK_DECLINE(good_facts(g, b), decline::NONE);
        CHECK(b.consumed() == g.gf->n_nodes - g.sm);
    }
}

static void walk_reads_the_weight_scale() {
    graph      g;
    block      b;
    graph_opts o;
    o.w_scale = 2.5f;
    CHECK(match(o, g, b));
    CHECK(b.weight_scale == 2.5f);
}

static void walk_reads_the_weights_by_their_role() {
    graph g;
    block b;
    CHECK(match({}, g, b));
    if (!b.out) {
        return;
    }
    CHECK(b.weights[W_GATE_SH] != b.weights[W_UP_SH]);
    CHECK(b.weights[W_GATE_EXPS] != b.weights[W_UP_EXPS]);
    CHECK(b.weights[W_DOWN_SH]->ne[0] == N_FF);
    CHECK(b.weights[W_DOWN_EXPS]->ne[0] == N_FF);
    CHECK(b.weights[W_GATE_INP_SH]->ne[1] == 1);
}

// One change to the Qwen4 graph that the walk must refuse.
#define CHECK_REFUSED(change)                                             \
    do {                                                                  \
        graph      g;                                                     \
        block      b;                                                     \
        graph_opts o;                                                     \
        change;                                                           \
        if (match(o, g, b)) {                                             \
            fprintf(stderr, "FAIL %s:%d: matched\n", __func__, __LINE__); \
            n_failed++;                                                   \
        }                                                                 \
    } while (0)

static void walk_refuses_a_block_that_is_not_qwen4() {
    CHECK_REFUSED(o.shared = false);
    CHECK_REFUSED(o.ascending = true);
    CHECK_REFUSED(o.stranger = true);  // an unrelated node inside the block
    CHECK_REFUSED(o.w_bias = 0.5f);
    CHECK_REFUSED(o.sm_scale = 0.5f);
    CHECK_REFUSED(o.sm_mask = true);

    graph g;
    block b;
    build(g, {});
    CHECK(!walk(g.gf, g.sm + 1, b));
    CHECK(!walk(g.gf, -1, b));
}

// The launches compute the block's matmuls themselves, so one that carries a precision tag or a scale_a, which only its
// own dispatch applies, is refused.
static void walk_refuses_a_matmul_that_asks_for_more_than_a_product() {
    graph g;
    block b;
    build(g, {});
    CHECK(walk(g.gf, g.sm, b));
    ggml_tensor * scale    = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
    int           n_matmul = 0;
    for (int i = g.sm + 1; i < g.gf->n_nodes; i++) {
        ggml_tensor * mm = g.gf->nodes[i];
        if (mm->op != GGML_OP_MUL_MAT && mm->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        n_matmul++;
        CHECK(ggml_prec_set_acc(mm, GGML_PREC_F32));
        CHECK(!walk(g.gf, g.sm, b));
        CHECK(ggml_prec_set_acc(mm, GGML_PREC_UNDEFINED));

        const int i_scale = mm->op == GGML_OP_MUL_MAT ? 2 : 3;
        mm->src[i_scale]  = scale;
        CHECK(!walk(g.gf, g.sm, b));
        mm->src[i_scale] = nullptr;
        CHECK(walk(g.gf, g.sm, b));
    }
    CHECK(n_matmul == 7);
}

// The fact of a weight the backend found no copy of on the card.
static weight_fact off_card(weight_fact w) {
    w.layout          = weight_layout::OTHER;
    w.on_card         = false;
    w.experts_on_card = 0;
    return w;
}

// One change to the facts of an accepted block, and the reason it declines for.
#define CHECK_CHANGE_DECLINES(want, change) \
    do {                                    \
        facts f = good_facts(g, b);         \
        change;                             \
        CHECK_DECLINE(f, want);             \
    } while (0)

static void each_fact_has_its_own_decline() {
    graph g;
    block b;
    CHECK(match({}, g, b));
    if (!b.out) {
        return;
    }
    CHECK_CHANGE_DECLINES(decline::OBSERVERS, f.observers = true);
    CHECK_CHANGE_DECLINES(decline::TOPOLOGY, f.topology = false);
    CHECK_CHANGE_DECLINES(decline::ROWS, f.rows = MAX_ROWS + 1);
    CHECK_CHANGE_DECLINES(decline::ROWS, f.rows = 0);
    CHECK_CHANGE_DECLINES(decline::TYPES, f.input_type = GGML_TYPE_F16);
    CHECK_CHANGE_DECLINES(decline::TYPES, f.weights[W_GATE_EXPS].type = GGML_TYPE_Q4_K);
    CHECK_CHANGE_DECLINES(decline::TYPES, f.weights[W_GATE_INP_SH].type = GGML_TYPE_F16);
    CHECK_CHANGE_DECLINES(decline::SHAPES, f.weights[W_DOWN_EXPS].ne[2] = N_EXPERTS / 2);
    CHECK_CHANGE_DECLINES(decline::SHAPES, f.weights[W_GATE_SH].ne[1] = N_FF / 2);
    CHECK_CHANGE_DECLINES(decline::SHAPES, f.contiguous = false);
    CHECK_CHANGE_DECLINES(decline::LAYOUTS, f.weights[W_UP_SH].layout = weight_layout::AOS);
    CHECK_CHANGE_DECLINES(decline::LAYOUTS, f.weights[W_GATE_INP_SH].layout = weight_layout::SOA);
    CHECK_CHANGE_DECLINES(decline::LAYOUTS, f.weights[W_DOWN_EXPS].layout = weight_layout::OTHER);
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_DOWN_SH].on_card = false);
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_GATE_INP_SH].evicting = true);
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_UP_EXPS].experts_on_card = N_EXPERTS - 1);
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_GATE_EXPS].experts_evicting = 1);
    // What a weight with no copy on the card looks like: it has no layout either, and residency is the reason.
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_UP_EXPS] = off_card(f.weights[W_UP_EXPS]));
    CHECK_CHANGE_DECLINES(decline::RESIDENCY, f.weights[W_GATE_SH] = off_card(f.weights[W_GATE_SH]));
    CHECK_CHANGE_DECLINES(decline::OPERANDS, f.operands_ready = false);
    CHECK_CHANGE_DECLINES(decline::ESCAPE, f.nodes.front().uses++);
    CHECK_CHANGE_DECLINES(decline::ESCAPE, f.nodes.back().graph_output = true);
    CHECK_CHANGE_DECLINES(decline::GROUP, f.max_work_group = REQUIRED_WORK_GROUP - 1);
}

static void a_block_node_read_outside_the_block_declines() {
    graph      g;
    block      b;
    graph_opts o;
    o.probs_read = true;
    CHECK(match(o, g, b));
    if (b.out) {
        CHECK_DECLINE(good_facts(g, b), decline::ESCAPE);
    }
}

static void a_block_node_marked_as_output_declines() {
    graph g;
    block b;
    build(g, {});
    ggml_set_output(g.probs);
    CHECK(walk(g.gf, g.sm, b));
    if (b.out) {
        CHECK_DECLINE(good_facts(g, b), decline::ESCAPE);
    }
}

// The block result is read by the next layer, so its use count and OUTPUT flag are not the block's business.
static void the_block_result_may_be_read_outside() {
    graph g;
    block b;
    build(g, {});
    ggml_set_output(g.out);
    ggml_build_forward_expand(g.gf, ggml_neg(g.ctx, g.out));
    CHECK(walk(g.gf, g.sm, b));
    if (b.out) {
        CHECK_DECLINE(good_facts(g, b), decline::NONE);
    }
}

int main() {
    qwen4_block_is_accepted_for_one_to_four_rows();
    walk_reads_the_weight_scale();
    walk_reads_the_weights_by_their_role();
    walk_refuses_a_block_that_is_not_qwen4();
    walk_refuses_a_matmul_that_asks_for_more_than_a_product();
    each_fact_has_its_own_decline();
    a_block_node_read_outside_the_block_declines();
    a_block_node_marked_as_output_declines();
    the_block_result_may_be_read_outside();
    fprintf(stderr, "%s: %d failed\n", __FILE__, n_failed);
    return n_failed == 0 ? 0 : 1;
}

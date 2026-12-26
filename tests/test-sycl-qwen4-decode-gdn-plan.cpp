// The accept-or-decline rule of the two fused ranges of a resident Qwen4 recurrent layer (ggml-sycl/qwen4-decode-gdn.hpp),
// and the arithmetic of their kernels against the ggml CPU ops. The graphs here are built with the ops and names
// llama_model_qwen4exp::graph::build_layer_attn_linear uses; no device.

#include "ggml-cpu.h"
#include "ggml.h"
#include "qwen4-decode-gdn.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ggml_sycl::qwen4_gdn;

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
    int    seqs      = 1;      // S
    int    tokens    = 1;      // T per sequence
    bool   ple       = false;  // the layer also has the per-layer-embedding gate
    bool   unnamed   = false;  // the builder named nothing
    float  bias      = 0.0f;   // of the q SCALE, which the kernels do not apply
    size_t k_shift   = 0;      // floats the k view starts past its place
    bool   stranger  = false;  // an unrelated compute node inside each range
    bool   read_soft = false;  // another node reads the softplus output
    bool   read_ba   = false;  // another node reads the beta/alpha MUL_MAT
    bool   read_silu = false;  // a fourth view of the SiLU
    bool   read_rms  = false;  // another node reads the q RMS norm
    bool   read_q    = false;  // another node reads the q the kernels write
    bool   read_sig  = false;  // another node reads the output gate
    bool   replay    = false;  // k, v, the gate and beta are copied to the replay store after the gated delta net
};

struct graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;

    ggml_tensor * conv = nullptr;
    ggml_tensor * q    = nullptr;
    ggml_tensor * soft = nullptr;
    ggml_tensor * rms  = nullptr;  // the output norm
    ggml_tensor * out  = nullptr;  // the output MUL_MAT

    int i_conv = -1;
    int i_rms  = -1;

    ~graph() { ggml_free(ctx); }
};

static int node_index(const ggml_cgraph * gf, const ggml_tensor * t) {
    for (int i = 0; i < gf->n_nodes; i++) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

static void name(const graph_opts & o, ggml_tensor * t, const char * n, const int layer) {
    if (!o.unnamed) {
        ggml_format_name(t, "%s-%d", n, layer);
    }
}

static void build(graph & g, const graph_opts & o) {
    ggml_init_params ip = { 4u * 1024 * 1024, nullptr, /*no_alloc=*/true };
    g.ctx               = ggml_init(ip);
    ggml_context * c    = g.ctx;
    g.gf                = ggml_new_graph_custom(c, 256, false);

    const int64_t S    = o.seqs;
    const int64_t T    = o.tokens;
    const int64_t rows = S * T;
    const int     il   = 3;

    ggml_tensor * prev = ggml_neg(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, rows));
    name(o, prev, "l_last", il - 1);
    ggml_tensor * cur = prev;
    if (o.ple) {
        ggml_tensor * gate = ggml_sigmoid(c, cur);
        name(o, gate, "ple_gate", il);
        cur = ggml_mul(c, cur, gate);
    }

    // qkv and z read the layer input through one MUL_MAT, so the input is computed ahead of the convolution.
    ggml_tensor * w_qkvz      = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, N_CHANNELS + OUT_IN);
    ggml_tensor * qkvz        = ggml_mul_mat(c, w_qkvz, cur);
    ggml_tensor * qkv_mixed   = ggml_view_3d(c, qkvz, N_CHANNELS, T, S, qkvz->nb[1], qkvz->nb[1] * T, 0);
    ggml_tensor * conv_states = ggml_new_tensor_3d(c, GGML_TYPE_F32, CONV_K - 1, N_CHANNELS, S);
    ggml_tensor * conv_input  = ggml_concat(c, conv_states, ggml_transpose(c, qkv_mixed), 0);
    ggml_tensor * kernel      = ggml_new_tensor_2d(c, GGML_TYPE_F32, CONV_K, N_CHANNELS);
    ggml_tensor * w_ba        = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, N_EMBD, BA_OUT);
    ggml_tensor * w_dt        = ggml_new_tensor_1d(c, GGML_TYPE_F32, V_HEADS);
    ggml_tensor * w_a         = ggml_new_tensor_1d(c, GGML_TYPE_F32, V_HEADS);
    ggml_tensor * w_norm      = ggml_new_tensor_1d(c, GGML_TYPE_F32, HEAD_DIM);
    ggml_tensor * w_out       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, OUT_IN, N_EMBD);

    g.conv = ggml_ssm_conv(c, conv_input, kernel);
    name(o, g.conv, "conv_output_raw", il);
    ggml_tensor * silu = ggml_silu(c, g.conv);

    const size_t nb1  = ggml_row_size(silu->type, N_CHANNELS);
    const auto   part = [&](const int heads, const size_t offset) {
        return ggml_view_4d(c, silu, HEAD_DIM, heads, T, S, ggml_row_size(silu->type, HEAD_DIM), nb1, nb1 * T,
                              offset * sizeof(float));
    };
    ggml_tensor * q_view = part(KQ_HEADS, 0);
    ggml_tensor * k_view = part(KQ_HEADS, HEAD_DIM * KQ_HEADS + o.k_shift);
    ggml_tensor * v      = part(V_HEADS, 2 * HEAD_DIM * KQ_HEADS);

    ggml_tensor * q_rms = ggml_rms_norm(c, q_view, 1e-6f / HEAD_DIM);
    g.q                 = o.bias != 0.0f ? ggml_scale_bias(c, q_rms, 1.0f / std::sqrt(float(HEAD_DIM)), o.bias) :
                                           ggml_scale(c, q_rms, 1.0f / std::sqrt(float(HEAD_DIM)));
    ggml_tensor * k     = ggml_scale(c, ggml_rms_norm(c, k_view, 2e-6f / HEAD_DIM), 0.5f);

    ggml_tensor * ba   = ggml_mul_mat(c, w_ba, cur);
    ggml_tensor * beta = ggml_view_4d(c, ba, 1, V_HEADS, T, S, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
    ggml_tensor * alpha =
        ggml_view_3d(c, ba, V_HEADS, T, S, ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, V_HEADS));
    beta               = ggml_sigmoid(c, beta);
    g.soft             = ggml_softplus(c, ggml_add(c, alpha, w_dt));
    ggml_tensor * gate = ggml_reshape_4d(c, ggml_mul(c, g.soft, w_a), 1, V_HEADS, T, S);

    ggml_tensor * state = ggml_new_tensor_4d(c, GGML_TYPE_F32, HEAD_DIM, HEAD_DIM, V_HEADS, S);
    ggml_tensor * result =
        ggml_gated_delta_net_ext(c, g.q, k, v, gate, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output = ggml_view_4d(c, result, HEAD_DIM, V_HEADS, T, S, ggml_row_size(result->type, HEAD_DIM),
                                        ggml_row_size(result->type, HEAD_DIM * V_HEADS),
                                        ggml_row_size(result->type, HEAD_DIM * V_HEADS * T), 0);

    if (o.stranger) {
        ggml_build_forward_expand(g.gf, silu);
        ggml_build_forward_expand(g.gf, ggml_neg(c, w_dt));
    }
    ggml_build_forward_expand(g.gf, result);
    if (o.replay) {
        // store_inputs: a view of each new input, copied into a row of the replay store.
        for (ggml_tensor * x : { k, v, gate, beta }) {
            ggml_tensor * x_st =
                ggml_view_4d(c, x, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], 0);
            ggml_build_forward_expand(g.gf, ggml_cpy(c, x_st, ggml_dup_tensor(c, x_st)));
        }
    }
    if (o.read_soft) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, g.soft));
    }
    if (o.read_ba) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, ba));
    }
    if (o.read_silu) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, ggml_view_1d(c, silu, HEAD_DIM, 0)));
    }
    if (o.read_rms) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, q_rms));
    }
    if (o.read_q) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, g.q));
    }

    // z is a part of a wider matrix, so its rows are apart.
    ggml_tensor * z_2d = ggml_view_2d(c, qkvz, OUT_IN, rows, qkvz->nb[1], N_CHANNELS * sizeof(float));
    ggml_tensor * z = ggml_view_4d(c, z_2d, HEAD_DIM, V_HEADS, T, S, ggml_row_size(z_2d->type, HEAD_DIM), z_2d->nb[1],
                                   z_2d->nb[1] * T, 0);

    g.rms = ggml_rms_norm(c, output, 1e-6f);
    name(o, g.rms, "norm", il);
    ggml_tensor * normed = ggml_mul(c, g.rms, w_norm);
    ggml_tensor * sig    = ggml_sigmoid(c, z);
    ggml_tensor * flat   = ggml_reshape_2d(c, ggml_mul(c, normed, sig), OUT_IN, rows);
    g.out                = ggml_mul_mat(c, w_out, flat);
    if (o.stranger) {
        ggml_build_forward_expand(g.gf, normed);
        ggml_build_forward_expand(g.gf, ggml_neg(c, w_a));
    }
    ggml_build_forward_expand(g.gf, g.out);
    if (o.read_sig) {
        ggml_build_forward_expand(g.gf, ggml_neg(c, sig));
    }

    g.i_conv = node_index(g.gf, g.conv);
    g.i_rms  = node_index(g.gf, g.rms);
}

// Facts of a stage whose weights are on the card in the layouts the kernels read.
static facts good_facts(const ggml_cgraph * gf, const block & b) {
    facts               f     = facts_of(gf, b);
    int                 count = 0;
    const weight_spec * specs = weight_specs(b.st, count);
    for (int r = 0; r < count; r++) {
        f.weights[r].layout  = specs[r].layout;
        f.weights[r].on_card = true;
    }
    f.max_work_group = 1024;
    return f;
}

static facts good_facts(const graph & g, const block & b) {
    return good_facts(g.gf, b);
}

static void both_ranges_are_accepted_for_one_to_four_rows() {
    for (int seqs = 1; seqs <= MAX_ROWS; seqs++) {
        for (int tokens = 1; seqs * tokens <= MAX_ROWS; tokens++) {
            graph      g;
            graph_opts o;
            o.seqs   = seqs;
            o.tokens = tokens;
            build(g, o);
            block conv;
            block out;
            CHECK(walk(g.gf, g.i_conv, conv));
            CHECK(walk(g.gf, g.i_rms, out));
            if (conv.conv_input == nullptr || out.out == nullptr) {
                continue;
            }
            CHECK(conv.st == stage::CONV_TO_GDN && out.st == stage::GDN_TO_OUT);
            CHECK(conv.layer == 3 && out.layer == 3);
            CHECK(conv.rows == seqs * tokens && out.rows == seqs * tokens);
            CHECK(conv.q == g.q);
            CHECK(out.out == g.out);
            CHECK(conv.eps_q == 1e-6f / HEAD_DIM && conv.eps_k == 2e-6f / HEAD_DIM);
            CHECK(conv.scale_q == 1.0f / std::sqrt(float(HEAD_DIM)) && conv.scale_k == 0.5f);
            CHECK(out.eps == 1e-6f);
            CHECK_DECLINE(good_facts(g, conv), decline::NONE);
            CHECK_DECLINE(good_facts(g, out), decline::NONE);
        }
    }
}

// A range ends at its last kernel output, so the gated delta net and the state copies stay with the walk.
static void a_range_is_the_nodes_it_replaces() {
    graph g;
    build(g, {});
    block conv;
    block out;
    CHECK(walk(g.gf, g.i_conv, conv));
    CHECK(walk(g.gf, g.i_rms, out));
    if (conv.conv_input == nullptr || out.out == nullptr) {
        return;
    }
    CHECK(g.gf->nodes[conv.first] == g.conv);
    CHECK(g.gf->nodes[conv.last] == conv.beta);
    CHECK(g.gf->nodes[out.first] == g.rms);
    CHECK(g.gf->nodes[out.last] == g.out);
    for (int i = conv.first; i <= conv.last; i++) {
        CHECK(g.gf->nodes[i]->op != GGML_OP_GATED_DELTA_NET && g.gf->nodes[i]->op != GGML_OP_CPY);
    }
    for (ggml_tensor * t : conv.nodes) {
        const int i = node_index(g.gf, t);
        CHECK(i >= conv.first && i <= conv.last);
    }
}

static void walk_refuses_what_is_not_the_layer() {
    const auto refused = [](const graph_opts & o, const bool conv_stage) {
        graph g;
        build(g, o);
        block b;
        return !walk(g.gf, conv_stage ? g.i_conv : g.i_rms, b);
    };
    graph_opts biased;
    biased.bias = 0.5f;
    CHECK(refused(biased, true));
    graph_opts shifted;
    shifted.k_shift = HEAD_DIM;
    CHECK(refused(shifted, true));
    graph_opts stranger;
    stranger.stranger = true;
    CHECK(refused(stranger, true));
    CHECK(refused(stranger, false));

    graph g;
    build(g, {});
    block b;
    CHECK(!walk(g.gf, g.i_conv + 1, b));
    CHECK(!walk(g.gf, g.i_rms + 1, b));
    CHECK(!walk(g.gf, -1, b));
    CHECK(!walk(g.gf, g.gf->n_nodes, b));
}

// The kernels compute these two matmuls themselves, so one that carries a precision tag or a scale_a, which only its own
// dispatch applies, is not matched.
static void walk_refuses_a_matmul_that_asks_for_more_than_a_product() {
    graph g;
    build(g, {});
    ggml_tensor * scale    = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
    int           n_matmul = 0;
    for (int i = 0; i < g.gf->n_nodes; i++) {
        ggml_tensor * mm = g.gf->nodes[i];
        // The first matmul, of the layer input, stays with the walk.
        if (mm->op != GGML_OP_MUL_MAT || (mm != g.out && mm->src[0]->ne[1] != BA_OUT)) {
            continue;
        }
        n_matmul++;
        const int i_anchor = mm == g.out ? g.i_rms : g.i_conv;
        block     b;
        CHECK(ggml_prec_set_acc(mm, GGML_PREC_F32));
        CHECK(!walk(g.gf, i_anchor, b));
        CHECK(ggml_prec_set_acc(mm, GGML_PREC_UNDEFINED));
        mm->src[2] = scale;
        CHECK(!walk(g.gf, i_anchor, b));
        mm->src[2] = nullptr;
        CHECK(walk(g.gf, i_anchor, b));
    }
    CHECK(n_matmul == 2);
}

// One change to the facts of an accepted range, and the reason it declines for.
#define CHECK_CHANGE_DECLINES(block_, want, change) \
    do {                                            \
        facts f = good_facts(g, block_);            \
        change;                                     \
        CHECK_DECLINE(f, want);                     \
    } while (0)

static void each_fact_has_its_own_decline() {
    graph g;
    build(g, {});
    block conv;
    block out;
    CHECK(walk(g.gf, g.i_conv, conv));
    CHECK(walk(g.gf, g.i_rms, out));
    if (conv.conv_input == nullptr || out.out == nullptr) {
        return;
    }
    for (const block * b : { &conv, &out }) {
        CHECK_CHANGE_DECLINES(*b, decline::OBSERVERS, f.observers = true);
        CHECK_CHANGE_DECLINES(*b, decline::TOPOLOGY, f.topology = false);
        CHECK_CHANGE_DECLINES(*b, decline::PLE_LAYER, f.ple_layer = true);
        CHECK_CHANGE_DECLINES(*b, decline::ROWS, f.rows = 0);
        CHECK_CHANGE_DECLINES(*b, decline::ROWS, f.rows = MAX_ROWS + 1);
        CHECK_CHANGE_DECLINES(*b, decline::TYPES, f.types = false);
        CHECK_CHANGE_DECLINES(*b, decline::SHAPES, f.shapes = false);
        CHECK_CHANGE_DECLINES(*b, decline::OPERANDS, f.operands_ready = false);
        CHECK_CHANGE_DECLINES(*b, decline::ESCAPE, f.nodes.front().uses++);
        CHECK_CHANGE_DECLINES(*b, decline::ESCAPE, f.nodes.back().graph_output = true);
        CHECK_CHANGE_DECLINES(*b, decline::GROUP, f.max_work_group = REQUIRED_WORK_GROUP - 1);
    }
    CHECK_CHANGE_DECLINES(conv, decline::TYPES, f.weights[W_BA].type = GGML_TYPE_Q4_K);
    CHECK_CHANGE_DECLINES(conv, decline::TYPES, f.weights[W_CONV].type = GGML_TYPE_F16);
    CHECK_CHANGE_DECLINES(conv, decline::SHAPES, f.weights[W_BA].ne[1] = V_HEADS);
    CHECK_CHANGE_DECLINES(conv, decline::SHAPES, f.weights[W_A].ne[0] = 1);
    CHECK_CHANGE_DECLINES(conv, decline::LAYOUTS, f.weights[W_BA].layout = weight_layout::AOS);
    CHECK_CHANGE_DECLINES(conv, decline::LAYOUTS, f.weights[W_CONV].layout = weight_layout::OTHER);
    CHECK_CHANGE_DECLINES(conv, decline::RESIDENCY, f.weights[W_DT].on_card = false);
    CHECK_CHANGE_DECLINES(out, decline::TYPES, f.weights[W_OUT].type = GGML_TYPE_F32);
    CHECK_CHANGE_DECLINES(out, decline::SHAPES, f.weights[W_OUT].ne[0] = N_EMBD);
    CHECK_CHANGE_DECLINES(out, decline::LAYOUTS, f.weights[W_OUT].layout = weight_layout::AOS);
    CHECK_CHANGE_DECLINES(out, decline::RESIDENCY, f.weights[W_NORM].evicting = true);
    // A weight with no copy on the card has no layout either, and residency is the reason.
    CHECK_CHANGE_DECLINES(out, decline::RESIDENCY, {
        f.weights[W_OUT].on_card = false;
        f.weights[W_OUT].layout  = weight_layout::OTHER;
    });
}

// Both ranges of a layer whose per-layer-embedding gate is in the walked graph stay as they are, and so do those of a
// layer whose number cannot be told.
static void the_ple_layer_and_an_unnamed_layer_decline() {
    for (const bool unnamed : { false, true }) {
        graph      g;
        graph_opts o;
        o.ple     = !unnamed;
        o.unnamed = unnamed;
        build(g, o);
        block conv;
        block out;
        CHECK(walk(g.gf, g.i_conv, conv));
        CHECK(walk(g.gf, g.i_rms, out));
        if (conv.conv_input == nullptr || out.out == nullptr) {
            continue;
        }
        CHECK_DECLINE(good_facts(g, conv), decline::PLE_LAYER);
        CHECK_DECLINE(good_facts(g, out), decline::PLE_LAYER);
    }
}

// The scheduler splits the graph around a per-layer convolution it runs on another backend. The split the stages walk
// then starts past the gate, and they run.
static void a_ple_gate_in_an_earlier_split_does_not_decline() {
    graph      g;
    graph_opts o;
    o.ple = true;
    build(g, o);
    int i0 = 0;
    while (i0 < g.gf->n_nodes && std::strcmp(g.gf->nodes[i0]->name, "ple_gate-3") != 0) {
        i0++;
    }
    i0 += 2;  // past the gate and the product it scales
    CHECK(i0 < g.i_conv);
    if (i0 >= g.i_conv) {
        return;
    }
    ggml_cgraph split = ggml_graph_view(g.gf, i0, g.gf->n_nodes);
    block       conv;
    block       out;
    CHECK(walk(&split, g.i_conv - i0, conv));
    CHECK(walk(&split, g.i_rms - i0, out));
    if (conv.conv_input == nullptr || out.out == nullptr) {
        return;
    }
    CHECK_DECLINE(good_facts(&split, conv), decline::NONE);
    CHECK_DECLINE(good_facts(&split, out), decline::NONE);
}

static void a_tensor_the_kernels_do_not_write_may_not_be_read_outside() {
    const auto decides = [](const graph_opts & o, const bool conv_stage, const decline want) {
        graph g;
        build(g, o);
        block b;
        if (!walk(g.gf, conv_stage ? g.i_conv : g.i_rms, b)) {
            fprintf(stderr, "FAIL %s:%d: not matched\n", __func__, __LINE__);
            n_failed++;
            return;
        }
        CHECK_DECLINE(good_facts(g, b), want);
    };
    graph_opts soft;
    soft.read_soft = true;
    decides(soft, true, decline::ESCAPE);
    graph_opts ba;
    ba.read_ba = true;
    decides(ba, true, decline::ESCAPE);
    graph_opts silu;
    silu.read_silu = true;
    decides(silu, true, decline::ESCAPE);
    graph_opts rms;
    rms.read_rms = true;
    decides(rms, true, decline::ESCAPE);
    graph_opts sig;
    sig.read_sig = true;
    decides(sig, false, decline::ESCAPE);
    // q, k, v, the gate and beta are written, so a reader elsewhere is fine.
    graph_opts q;
    q.read_q = true;
    decides(q, true, decline::NONE);
    graph_opts replay;
    replay.replay = true;
    decides(replay, true, decline::NONE);

    // A reader that the scheduler put in a later split: this split's nodes end before it, but the graph still counts it.
    for (const graph_opts & o : { soft, ba, rms, silu, sig }) {
        graph g;
        build(g, o);
        const bool conv_stage = !o.read_sig;
        const int  i_anchor   = conv_stage ? g.i_conv : g.i_rms;
        // This split ends before the reader: the first NEG after the anchor, or the view of the SiLU that it negates.
        int        reader     = i_anchor + 1;
        const auto is_neg     = [](const ggml_tensor * t) {
            return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_NEG;
        };
        while (reader < g.gf->n_nodes && !is_neg(g.gf->nodes[reader])) {
            reader++;
        }
        CHECK(reader < g.gf->n_nodes);
        g.gf->n_nodes = o.read_silu ? reader - 1 : reader;
        block b;
        CHECK(walk(g.gf, i_anchor, b));
        if (conv_stage ? b.conv_input != nullptr : b.out != nullptr) {
            CHECK_DECLINE(good_facts(g, b), decline::ESCAPE);
        }
    }

    graph g;
    build(g, {});
    ggml_set_output(g.soft);
    ggml_set_output(g.rms);
    block conv;
    block out;
    CHECK(walk(g.gf, g.i_conv, conv));
    CHECK(walk(g.gf, g.i_rms, out));
    if (conv.conv_input != nullptr && out.out != nullptr) {
        CHECK_DECLINE(good_facts(g, conv), decline::ESCAPE);
        CHECK_DECLINE(good_facts(g, out), decline::ESCAPE);
    }
}

// The host side of the kernels' math parameter: ggml's definitions of the ops.
struct std_math {
    static float silu(const float x) { return x / (1.0f + std::exp(-x)); }

    static float sigmoid(const float x) { return 1.0f / (1.0f + std::exp(-x)); }

    static float softplus(const float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

    static float rsqrt(const float x) { return 1.0f / std::sqrt(x); }
};

static void fill_random(ggml_tensor * t, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    float *                               data = static_cast<float *>(t->data);
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        data[i] = dist(rng);
    }
}

static const float * f32_data(const ggml_tensor * t) {
    return static_cast<const float *>(t->data);
}

// Reports the first value of `got` that is far from `want`.
static void check_close(const char * what, const float * got, const float * want, const size_t n, const int rows) {
    for (size_t i = 0; i < n; i++) {
        if (!(std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i])))) {
            fprintf(stderr, "FAIL %s rows %d: value %zu is %.7g, the CPU ops give %.7g\n", what, rows, i, got[i],
                    want[i]);
            n_failed++;
            return;
        }
    }
}

// Every value the CONV_TO_GDN range writes for the gated delta net, from the kernels' functions and from the CPU ops.
// The beta/alpha MUL_MAT is Q8 on the card, so its sum is an input here.
static void the_conv_range_computes_what_the_cpu_ops_compute() {
    std::mt19937 rng(1);
    for (int seqs = 1; seqs <= MAX_ROWS; seqs++) {
        for (int tokens = 1; seqs * tokens <= MAX_ROWS; tokens++) {
            const int        rows = seqs * tokens;
            ggml_init_params ip   = { 64u * 1024 * 1024, nullptr, /*no_alloc=*/false };
            ggml_context *   c    = ggml_init(ip);

            ggml_tensor * conv_input = ggml_new_tensor_3d(c, GGML_TYPE_F32, CONV_K - 1 + tokens, N_CHANNELS, seqs);
            ggml_tensor * w          = ggml_new_tensor_2d(c, GGML_TYPE_F32, CONV_K, N_CHANNELS);
            ggml_tensor * ba         = ggml_new_tensor_3d(c, GGML_TYPE_F32, BA_OUT, tokens, seqs);
            ggml_tensor * dt         = ggml_new_tensor_1d(c, GGML_TYPE_F32, V_HEADS);
            ggml_tensor * a          = ggml_new_tensor_1d(c, GGML_TYPE_F32, V_HEADS);
            for (ggml_tensor * t : { conv_input, w, ba, dt, a }) {
                fill_random(t, rng);
            }

            ggml_tensor * silu = ggml_silu(c, ggml_ssm_conv(c, conv_input, w));
            const size_t  nb1  = ggml_row_size(silu->type, N_CHANNELS);
            const auto    part = [&](const int heads, const size_t offset) {
                return ggml_view_4d(c, silu, HEAD_DIM, heads, tokens, seqs, ggml_row_size(silu->type, HEAD_DIM), nb1,
                                       nb1 * tokens, offset * sizeof(float));
            };
            const float   eps_q = 1e-6f / HEAD_DIM;
            const float   eps_k = 2e-6f / HEAD_DIM;
            ggml_tensor * q     = ggml_scale(c, ggml_rms_norm(c, part(KQ_HEADS, 0), eps_q), 0.25f);
            ggml_tensor * k     = ggml_scale(c, ggml_rms_norm(c, part(KQ_HEADS, HEAD_DIM * KQ_HEADS), eps_k), 0.5f);
            ggml_tensor * beta  = ggml_sigmoid(c, ggml_view_4d(c, ba, 1, V_HEADS, tokens, seqs, ggml_element_size(ba),
                                                               ba->nb[1], ba->nb[1] * tokens, 0));
            ggml_tensor * alpha = ggml_view_3d(c, ba, V_HEADS, tokens, seqs, ba->nb[1], ba->nb[1] * tokens,
                                               ggml_row_size(ba->type, V_HEADS));
            ggml_tensor * gate  = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, dt)), a);

            ggml_cgraph * gf = ggml_new_graph(c);
            for (ggml_tensor * t : { q, k, beta, gate }) {
                ggml_build_forward_expand(gf, t);
            }
            CHECK(ggml_graph_compute_with_ctx(c, gf, 4) == GGML_STATUS_SUCCESS);

            std::vector<float> qk(kernel::QK_CHANNELS);
            std::vector<float> got_silu(ggml_nelements(silu), 0.0f);
            std::vector<float> got_q(ggml_nelements(q));
            std::vector<float> got_k(ggml_nelements(k));
            std::vector<float> got_beta(V_HEADS * rows);
            std::vector<float> got_gate(V_HEADS * rows);
            for (int row = 0; row < rows; row++) {
                for (int channel = 0; channel < N_CHANNELS; channel++) {
                    kernel::conv_channel<std_math>(f32_data(conv_input), f32_data(w), tokens, row, channel, qk.data(),
                                                   got_silu.data());
                }
                for (int index = 0; index < 2 * KQ_HEADS; index++) {
                    float sum = 0.0f;
                    for (int lane = 0; lane < kernel::LANES; lane++) {
                        sum += kernel::head_squares(qk.data() + index * HEAD_DIM, lane);
                    }
                    const bool  is_q  = index < KQ_HEADS;
                    const float scale = kernel::rms_scale<std_math>(sum, is_q ? eps_q : eps_k);
                    for (int lane = 0; lane < kernel::LANES; lane++) {
                        kernel::qk_store(qk.data(), row, index, lane, scale, is_q ? 0.25f : 0.5f, got_q.data(),
                                         got_k.data());
                    }
                }
                for (int o = 0; o < BA_OUT; o++) {
                    kernel::gate_store<std_math>(f32_data(ba)[row * BA_OUT + o], row, o, f32_data(dt), f32_data(a),
                                                 got_beta.data(), got_gate.data());
                }
            }

            // v is the part of each row of the SiLU after q and k.
            for (int row = 0; row < rows; row++) {
                const size_t v = static_cast<size_t>(row) * N_CHANNELS + kernel::QK_CHANNELS;
                check_close("v", got_silu.data() + v, f32_data(silu) + v, N_CHANNELS - kernel::QK_CHANNELS, rows);
            }
            check_close("q", got_q.data(), f32_data(q), got_q.size(), rows);
            check_close("k", got_k.data(), f32_data(k), got_k.size(), rows);
            check_close("beta", got_beta.data(), f32_data(beta), got_beta.size(), rows);
            check_close("gate", got_gate.data(), f32_data(gate), got_gate.size(), rows);
            ggml_free(c);
        }
    }
}

// The values the GDN_TO_OUT range quantizes: the output norm, its weight and the output gate, whose rows are parts of a
// wider matrix.
static void the_out_range_computes_what_the_cpu_ops_compute() {
    std::mt19937 rng(2);
    for (int seqs = 1; seqs <= MAX_ROWS; seqs++) {
        for (int tokens = 1; seqs * tokens <= MAX_ROWS; tokens++) {
            const int        rows = seqs * tokens;
            ggml_init_params ip   = { 64u * 1024 * 1024, nullptr, /*no_alloc=*/false };
            ggml_context *   c    = ggml_init(ip);

            ggml_tensor * output = ggml_new_tensor_4d(c, GGML_TYPE_F32, HEAD_DIM, V_HEADS, tokens, seqs);
            ggml_tensor * qkvz   = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_CHANNELS + OUT_IN, rows);
            ggml_tensor * w      = ggml_new_tensor_1d(c, GGML_TYPE_F32, HEAD_DIM);
            for (ggml_tensor * t : { output, qkvz, w }) {
                fill_random(t, rng);
            }
            ggml_tensor * z_2d = ggml_view_2d(c, qkvz, OUT_IN, rows, qkvz->nb[1], N_CHANNELS * sizeof(float));
            ggml_tensor * z    = ggml_view_4d(c, z_2d, HEAD_DIM, V_HEADS, tokens, seqs,
                                              ggml_row_size(z_2d->type, HEAD_DIM), z_2d->nb[1], z_2d->nb[1] * tokens, 0);

            const float   eps   = 1e-6f;
            ggml_tensor * gated = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, output, eps), w), ggml_sigmoid(c, z));
            ggml_cgraph * gf    = ggml_new_graph(c);
            ggml_build_forward_expand(gf, gated);
            CHECK(ggml_graph_compute_with_ctx(c, gf, 4) == GGML_STATUS_SUCCESS);

            const size_t       z_stride = z->nb[2] / sizeof(float);
            std::vector<float> got(ggml_nelements(gated));
            for (int row = 0; row < rows; row++) {
                for (int hd = 0; hd < V_HEADS; hd++) {
                    const float * head = f32_data(output) + kernel::out_head(row, hd);
                    float         sum  = 0.0f;
                    for (int lane = 0; lane < kernel::LANES; lane++) {
                        sum += kernel::head_squares(head, lane);
                    }
                    const float scale = kernel::rms_scale<std_math>(sum, eps);
                    for (int n = 0; n < HEAD_DIM; n++) {
                        got[kernel::out_head(row, hd) + n] = kernel::out_value<std_math>(
                            head, f32_data(z) + kernel::z_head(row, hd, z_stride), f32_data(w), scale, n);
                    }
                }
            }
            check_close("gated output", got.data(), f32_data(gated), got.size(), rows);
            ggml_free(c);
        }
    }
}

// The first launch writes the SiLU while it reads conv_input and cur, so the allocator's reuse of their room declines.
static void a_range_whose_outputs_overlap_what_it_reads_declines() {
    graph g;
    build(g, {});
    block b;
    CHECK(walk(g.gf, g.i_conv, b));
    if (b.conv_input == nullptr) {
        return;
    }
    // Addresses far enough apart for every tensor, which the check compares and never follows.
    const size_t span = 1u << 24;
    const auto   at   = [&](const size_t slot) {
        return reinterpret_cast<const void *>((slot + 1) * span);
    };
    const auto apart = [&](const void * conv_input, const void * cur, const void * q) {
        return conv_outputs_apart(b, conv_input, cur, at(2), q, at(4), at(5), at(6));
    };
    CHECK(apart(at(0), at(1), at(3)));
    CHECK(!apart(at(2), at(1), at(3)));
    CHECK(!apart(at(0), at(2), at(3)));
    CHECK(!apart(at(0), at(1), at(2)));
    CHECK(!apart(at(0), at(1), nullptr));
    // q is written when both reads are done.
    CHECK(apart(at(3), at(1), at(3)));
}

// A block-3 recurrent convolution weight, as the load-time plan records it.
static planned_tensor conv_weight(const int device, const int64_t channels = N_CHANNELS) {
    return { "blk.3.ssm_conv1d.weight", CONV_K, channels, device };
}

// q and k of 16 heads of 128 as floats, then the beta/alpha input of 2048 as Q8_1, for four rows.
static void a_recurrent_layer_on_the_card_plans_the_conv_stage_at_four_rows() {
    constexpr size_t want = 4 * (4096 * sizeof(float) + 2048 + 2048 / 32 * 4);
    CHECK(planned_scratch_bytes({ conv_weight(1) }, 1) == want);
    CHECK(scratch_bytes(stage::CONV_TO_GDN, MAX_ROWS) <= want);
    CHECK(scratch_bytes(stage::GDN_TO_OUT, MAX_ROWS) <= want);
}

static void a_card_without_such_a_layer_plans_nothing() {
    const planned_tensor other = { "blk.3.attn_q.weight", CONV_K, N_CHANNELS, 0 };
    CHECK(planned_scratch_bytes({ conv_weight(0) }, 1) == 0);
    CHECK(planned_scratch_bytes({ conv_weight(-1) }, 0) == 0);
    CHECK(planned_scratch_bytes({ conv_weight(0, 1024) }, 0) == 0);
    CHECK(planned_scratch_bytes({ other }, 0) == 0);
}

// The per-layer-embedding layer declines both stages; a later tensor of another layer does not change that.
static void a_per_layer_embedding_layer_plans_nothing() {
    const planned_tensor        ple     = { "blk.3.ple_conv1d.weight", 3, 1, 0 };
    const planned_tensor        other   = { "blk.30.attn_q.weight", 8, 8, 0 };
    std::vector<planned_tensor> tensors = { conv_weight(0), ple, other };
    CHECK(planned_scratch_bytes(tensors, 0) == 0);
    tensors.push_back({ "blk.30.ssm_conv1d.weight", CONV_K, N_CHANNELS, 0 });
    CHECK(planned_scratch_bytes(tensors, 0) != 0);
}

// The context-end line: a group for each of recorded or eager and stage that has a count, "ran" for a stage that ran
// and the decline's name otherwise.
static void stage_counts_state_each_outcome_by_recording_and_stage() {
    stage_counts c;
    CHECK(c.line().empty());
    c.add(false, stage::CONV_TO_GDN, decline::NONE);
    c.add(false, stage::CONV_TO_GDN, decline::NONE);
    c.add(false, stage::CONV_TO_GDN, decline::PLE_LAYER);
    c.add(true, stage::GDN_TO_OUT, decline::SCRATCH);
    c.add(true, stage::GDN_TO_OUT, decline::NONE);
    CHECK(c.line() == "eager conv ran=2 ple-layer=1; recorded out ran=1 scratch=1");
    c.add(false, stage::GDN_TO_OUT, decline::OBSERVERS);
    c.add(true, stage::CONV_TO_GDN, decline::RANGE);
    c.add(true, stage::CONV_TO_GDN, decline::HELD);
    CHECK(c.line() ==
          "eager conv ran=2 ple-layer=1; eager out observers=1; recorded conv range=1 held=1; "
          "recorded out ran=1 scratch=1");
}

int main() {
    both_ranges_are_accepted_for_one_to_four_rows();
    a_range_is_the_nodes_it_replaces();
    walk_refuses_what_is_not_the_layer();
    walk_refuses_a_matmul_that_asks_for_more_than_a_product();
    each_fact_has_its_own_decline();
    the_ple_layer_and_an_unnamed_layer_decline();
    a_ple_gate_in_an_earlier_split_does_not_decline();
    a_tensor_the_kernels_do_not_write_may_not_be_read_outside();
    a_range_whose_outputs_overlap_what_it_reads_declines();
    a_recurrent_layer_on_the_card_plans_the_conv_stage_at_four_rows();
    a_card_without_such_a_layer_plans_nothing();
    a_per_layer_embedding_layer_plans_nothing();
    stage_counts_state_each_outcome_by_recording_and_stage();
    the_conv_range_computes_what_the_cpu_ops_compute();
    the_out_range_computes_what_the_cpu_ops_compute();
    fprintf(stderr, "%s: %d failed\n", __FILE__, n_failed);
    return n_failed == 0 ? 0 : 1;
}

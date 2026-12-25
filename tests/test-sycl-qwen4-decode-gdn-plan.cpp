// The accept-or-decline rule of the two fused ranges of a resident Qwen4 recurrent layer (ggml-sycl/qwen4-decode-gdn.hpp).
// The graphs here are built with the ops and names llama_model_qwen4exp::graph::build_layer_attn_linear uses; no weight
// data, no device.

#include "ggml.h"
#include "qwen4-decode-gdn.hpp"

#include <cmath>
#include <cstdio>
#include <string>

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
    name(o, prev, "l_out", il - 1);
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
static facts good_facts(const graph & g, const block & b) {
    facts               f     = facts_of(g.gf, b);
    int                 count = 0;
    const weight_spec * specs = weight_specs(b.st, count);
    for (int r = 0; r < count; r++) {
        f.weights[r].layout  = specs[r].layout;
        f.weights[r].on_card = true;
    }
    f.max_work_group = 1024;
    return f;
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

// Both ranges of the layer with the per-layer-embedding convolution stay as they are, and so does a layer whose number
// cannot be told.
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

int main() {
    both_ranges_are_accepted_for_one_to_four_rows();
    a_range_is_the_nodes_it_replaces();
    walk_refuses_what_is_not_the_layer();
    each_fact_has_its_own_decline();
    the_ple_layer_and_an_unnamed_layer_decline();
    a_tensor_the_kernels_do_not_write_may_not_be_read_outside();
    fprintf(stderr, "%s: %d failed\n", __FILE__, n_failed);
    return n_failed == 0 ? 0 : 1;
}

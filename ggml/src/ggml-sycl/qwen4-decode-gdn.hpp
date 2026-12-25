// SPDX-License-Identifier: MIT
//
// Two launches each for the two ends of a resident Qwen4 recurrent (GDN) decode layer (llama.cpp-p1ia).
//
// What the decode walk otherwise runs node by node on either side of the gated delta net:
//   CONV_TO_GDN  the depthwise convolution and SiLU, the q and k norms and scales, the beta/alpha MUL_MAT with its
//                sigmoid and softplus gate. It writes only what the gated delta net (or a replay copy) reads: v, the
//                scaled q and k, the gate and beta.
//   GDN_TO_OUT   the output norm, its sigmoid gate and the output MUL_MAT.
// The gated delta net between them, and every recurrent and convolution state tensor, stay with the ordinary walk. The
// plan part here needs no SYCL, so a host test checks the decline table; the kernels are in qwen4-decode-gdn.cpp.
//
// Env GGML_SYCL_QWEN4_FUSED_DECODE=2 turns it on; unset, or any other value, leaves it off. The fused MoE block reads
// the same variable and is on unless it is 0. ggml_sycl_qwen4_decode_gdn_enabled() is the one place that reads it for
// this stage.
#pragma once

#include "qwen4-decode-moe.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ggml_sycl::qwen4_gdn {

using ggml_sycl::qwen4_moe::node_use;
using ggml_sycl::qwen4_moe::weight_fact;
using ggml_sycl::qwen4_moe::weight_layout;

constexpr int HEAD_DIM   = 128;
constexpr int KQ_HEADS   = 16;
constexpr int V_HEADS    = 32;
constexpr int N_CHANNELS = HEAD_DIM * (2 * KQ_HEADS + V_HEADS);  // 8192: q, k and v
constexpr int N_EMBD     = 2048;
constexpr int CONV_K     = 4;
constexpr int BA_OUT     = 2 * V_HEADS;  // beta rows, then alpha rows
constexpr int OUT_IN     = HEAD_DIM * V_HEADS;
constexpr int MAX_ROWS   = 4;

constexpr int64_t REQUIRED_WORK_GROUP = 16 * 32;  // of the output MUL_MAT, the widest launch

enum class stage : uint8_t { CONV_TO_GDN, GDN_TO_OUT };

enum class decline : int {
    NONE = 0,
    OBSERVERS,  // no in-order queue; the dispatcher keeps a probe, a trace, an offload or a split from asking
    TOPOLOGY,   // the nodes are not the Qwen4 recurrent layer
    PLE_LAYER,  // the layer also runs the per-layer-embedding convolution, or its number cannot be told
    ROWS,       // not 1 to MAX_ROWS
    TYPES,
    SHAPES,
    LAYOUTS,
    RESIDENCY,  // a weight is off the card, or being evicted
    OPERANDS,   // an input or output is not a finished dense device buffer
    ESCAPE,     // a tensor the kernels do not write is read, or must be written out, outside them
    GROUP,      // the card cannot hold the work-group the kernels need
    SCRATCH,    // the SCRATCH zone has no room for the block the launches share
};

inline const char * decline_name(const decline d) {
    switch (d) {
        case decline::NONE:
            return "none";
        case decline::OBSERVERS:
            return "observers";
        case decline::TOPOLOGY:
            return "topology";
        case decline::PLE_LAYER:
            return "ple-layer";
        case decline::ROWS:
            return "rows";
        case decline::TYPES:
            return "types";
        case decline::SHAPES:
            return "shapes";
        case decline::LAYOUTS:
            return "layouts";
        case decline::RESIDENCY:
            return "residency";
        case decline::OPERANDS:
            return "operands";
        case decline::ESCAPE:
            return "escape";
        case decline::GROUP:
            return "group";
        case decline::SCRATCH:
            return "scratch";
    }
    return "unknown";
}

// The weights of each stage, in the order of facts::weights.
enum conv_weight_role { W_CONV = 0, W_BA, W_DT, W_A, W_CONV_COUNT };

enum out_weight_role { W_NORM = 0, W_OUT, W_OUT_COUNT };

struct weight_spec {
    ggml_type     type;
    int64_t       ne0;
    int64_t       ne1;
    weight_layout layout;
};

inline const weight_spec * weight_specs(const stage st, int & count) {
    static const weight_spec conv[W_CONV_COUNT] = {
        { GGML_TYPE_F32,  CONV_K,  N_CHANNELS, weight_layout::AOS },
        { GGML_TYPE_Q8_0, N_EMBD,  BA_OUT,     weight_layout::SOA },
        { GGML_TYPE_F32,  V_HEADS, 1,          weight_layout::AOS },
        { GGML_TYPE_F32,  V_HEADS, 1,          weight_layout::AOS },
    };
    static const weight_spec out[W_OUT_COUNT] = {
        { GGML_TYPE_F32,  HEAD_DIM, 1,      weight_layout::AOS },
        { GGML_TYPE_Q8_0, OUT_IN,   N_EMBD, weight_layout::SOA },
    };
    if (st == stage::CONV_TO_GDN) {
        count = W_CONV_COUNT;
        return conv;
    }
    count = W_OUT_COUNT;
    return out;
}

// The facts one decision reads, for either stage.
struct facts {
    stage                    st             = stage::CONV_TO_GDN;
    bool                     observers      = false;
    bool                     topology       = false;
    bool                     ple_layer      = false;
    int64_t                  rows           = 0;
    bool                     types          = false;  // every compute input and output is F32
    bool                     shapes         = false;  // and dense with the layer's widths
    bool                     operands_ready = true;   // the caller's answer for the buffers the kernels touch
    std::vector<weight_fact> weights;                 // by conv_weight_role or out_weight_role
    std::vector<node_use>    nodes;                   // every tensor the kernels consume but never write
    int64_t                  max_work_group = 0;      // of the device
};

// The one decision. It reads nothing but `f`, so every reason it returns has a host test.
inline decline decide(const facts & f) {
    if (f.observers) {
        return decline::OBSERVERS;
    }
    if (!f.topology) {
        return decline::TOPOLOGY;
    }
    if (f.ple_layer) {
        return decline::PLE_LAYER;
    }
    if (f.rows < 1 || f.rows > MAX_ROWS) {
        return decline::ROWS;
    }

    int                 count = 0;
    const weight_spec * specs = weight_specs(f.st, count);
    if (!f.types || f.weights.size() != static_cast<size_t>(count)) {
        return decline::TYPES;
    }
    for (int r = 0; r < count; r++) {
        if (f.weights[r].type != specs[r].type) {
            return decline::TYPES;
        }
    }
    if (!f.shapes) {
        return decline::SHAPES;
    }
    for (int r = 0; r < count; r++) {
        const weight_fact & w = f.weights[r];
        if (w.ne[0] != specs[r].ne0 || w.ne[1] != specs[r].ne1 || w.ne[2] != 1) {
            return decline::SHAPES;
        }
    }

    // Residency before layout: a weight that is off the card has no layout here to judge.
    for (const weight_fact & w : f.weights) {
        if (!w.on_card || w.evicting) {
            return decline::RESIDENCY;
        }
    }
    for (int r = 0; r < count; r++) {
        if (f.weights[r].layout != specs[r].layout) {
            return decline::LAYOUTS;
        }
    }

    if (!f.operands_ready) {
        return decline::OPERANDS;
    }
    for (const node_use & n : f.nodes) {
        if (n.graph_output || n.uses != n.uses_in_block) {
            return decline::ESCAPE;
        }
    }
    if (f.max_work_group < REQUIRED_WORK_GROUP) {
        return decline::GROUP;
    }
    return decline::NONE;
}

// ---------------------------------------------------------------------------------------------------------------------
// The walks: find a stage in a graph, anchored at its first node. They match by edges, not by names (the layer number
// alone comes from a name), then ask that the matched nodes and nothing that computes form one run of the graph.

struct block {
    stage   st    = stage::CONV_TO_GDN;
    int     first = 0;   // first and last node index of the stage, both included
    int     last  = 0;
    int     layer = -1;  // from the anchor's name, -1 if it names none
    int64_t rows  = 0;

    ggml_tensor *              weights[W_CONV_COUNT] = {};  // by conv_weight_role or out_weight_role
    std::vector<ggml_tensor *> nodes;                       // the compute nodes the kernels stand in for

    // CONV_TO_GDN: the inputs and the written tensors.
    ggml_tensor * conv_input = nullptr;  // [CONV_K - 1 + T, N_CHANNELS, S]
    ggml_tensor * cur        = nullptr;  // the layer input of the beta/alpha MUL_MAT, [N_EMBD, rows]
    ggml_tensor * silu       = nullptr;  // [N_CHANNELS, T, S]; only the v region is written
    ggml_tensor * q          = nullptr;  // [HEAD_DIM, KQ_HEADS, T, S]
    ggml_tensor * k          = nullptr;
    ggml_tensor * gate       = nullptr;  // [V_HEADS, T, S]
    ggml_tensor * beta       = nullptr;  // [1, V_HEADS, T, S]
    float         eps_q      = 0.0f;
    float         eps_k      = 0.0f;
    float         scale_q    = 1.0f;
    float         scale_k    = 1.0f;

    // GDN_TO_OUT.
    ggml_tensor * gdn_out = nullptr;  // the gated delta net result's output view, [HEAD_DIM, V_HEADS, T, S]
    ggml_tensor * z       = nullptr;  // the gate view, [HEAD_DIM, V_HEADS, T, S]
    ggml_tensor * out     = nullptr;  // the output MUL_MAT, [N_EMBD, rows]
    float         eps     = 0.0f;

    int consumed() const { return last - first + 1; }
};

namespace detail {

namespace moe = ggml_sycl::qwen4_moe::detail;
using moe::is_op;
using moe::is_reshape_like;
using moe::op_param_f32;
using moe::view_offset;

// The layer number a graph node's name ends in ("...-7"), or -1.
inline int layer_of(const ggml_tensor * t) {
    const char * dash = std::strrchr(t->name, '-');
    if (dash == nullptr || dash[1] == '\0') {
        return -1;
    }
    int layer = 0;
    for (const char * p = dash + 1; *p != '\0'; p++) {
        if (*p < '0' || *p > '9' || layer > 100000) {
            return -1;
        }
        layer = layer * 10 + (*p - '0');
    }
    return layer;
}

// Whether layer `layer` runs the per-layer-embedding gate, looked for backwards from node `from` to the end of the
// layer before.
inline bool has_ple(const ggml_cgraph * g, const int from, const int layer) {
    char gate[32];
    char prev[32];
    std::snprintf(gate, sizeof(gate), "ple_gate-%d", layer);
    std::snprintf(prev, sizeof(prev), "l_out-%d", layer - 1);
    for (int n = from; n >= 0; n--) {
        const char * name = g->nodes[n]->name;
        if (std::strcmp(name, gate) == 0) {
            return true;
        }
        if (std::strcmp(name, prev) == 0) {
            break;
        }
    }
    return false;
}

inline bool is_unary(const ggml_tensor * t, const int unary) {
    return is_op(t, GGML_OP_UNARY) && t->op_params[0] == unary;
}

// The one view a tensor is read through: a VIEW of `of` at `offset` bytes.
inline bool is_view_of(const ggml_tensor * t, const ggml_tensor * of, const size_t offset) {
    return is_op(t, GGML_OP_VIEW) && t->src[0] == of && view_offset(t) == offset;
}

inline bool dims(const ggml_tensor * t, const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3) {
    return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == ne3;
}

// Records the graph indices of b.nodes, the first at b.first, and sets b.last; false if a node is missing or some
// other node of the run computes.
inline bool close_run(const ggml_cgraph * g, block & b) {
    const int        end = std::min(g->n_nodes, b.first + 64);
    std::vector<int> index(b.nodes.size(), -1);
    size_t           found = 0;
    for (int n = b.first; n < end && found < b.nodes.size(); n++) {
        const ggml_tensor * node = g->nodes[n];
        const auto          it   = std::find(b.nodes.begin(), b.nodes.end(), node);
        if (it == b.nodes.end()) {
            if (!is_reshape_like(node)) {
                return false;
            }
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        index[static_cast<size_t>(it - b.nodes.begin())] = n;
        found++;
        b.last = n;
    }
    return found == b.nodes.size() && index[0] == b.first;
}

inline bool match_conv(const ggml_cgraph * g, ggml_tensor * gdn, block & b) {
    ggml_tensor * conv = g->nodes[b.first];
    ggml_tensor * q    = gdn->src[0];
    ggml_tensor * k    = gdn->src[1];
    ggml_tensor * v    = gdn->src[2];
    ggml_tensor * gate = gdn->src[3];
    ggml_tensor * beta = gdn->src[4];
    if (!q || !k || !v || !gate || !beta || !is_op(v, GGML_OP_VIEW)) {
        return false;
    }
    ggml_tensor * silu = v->src[0];
    if (!is_unary(silu, GGML_UNARY_OP_SILU) || silu->src[0] != conv) {
        return false;
    }
    const int64_t t = v->ne[2];
    const int64_t s = v->ne[3];

    // q, k and v are the three parts of each row of the SiLU: KQ_HEADS, KQ_HEADS and V_HEADS heads.
    const size_t part      = static_cast<size_t>(HEAD_DIM) * KQ_HEADS * sizeof(float);
    const auto   part_view = [&](const ggml_tensor * view, const size_t offset, const int heads) {
        return is_view_of(view, silu, offset) && dims(view, HEAD_DIM, heads, t, s) &&
               view->nb[1] == HEAD_DIM * sizeof(float) && view->nb[2] == silu->nb[1] && view->nb[3] == silu->nb[2];
    };
    const auto norm_of = [&](const ggml_tensor * scale, const size_t offset, float & eps, float & factor) {
        if (!is_op(scale, GGML_OP_SCALE) || op_param_f32(scale, 1) != 0.0f) {
            return false;
        }
        const ggml_tensor * rms = scale->src[0];
        if (!is_op(rms, GGML_OP_RMS_NORM) || !part_view(rms->src[0], offset, KQ_HEADS)) {
            return false;
        }
        eps    = op_param_f32(rms, 0);
        factor = op_param_f32(scale, 0);
        return true;
    };
    if (!norm_of(q, 0, b.eps_q, b.scale_q) || !norm_of(k, part, b.eps_k, b.scale_k) ||
        !part_view(v, 2 * part, V_HEADS)) {
        return false;
    }

    if (!is_reshape_like(gate) || !is_op(gate->src[0], GGML_OP_MUL)) {
        return false;
    }
    ggml_tensor * mul = gate->src[0];
    ggml_tensor * sp  = mul->src[0];
    if (!is_unary(sp, GGML_UNARY_OP_SOFTPLUS) || !is_op(sp->src[0], GGML_OP_ADD)) {
        return false;
    }
    ggml_tensor * add   = sp->src[0];
    ggml_tensor * alpha = add->src[0];
    ggml_tensor * dt    = add->src[1];
    ggml_tensor * a     = mul->src[1];

    if (!is_unary(beta, GGML_UNARY_OP_SIGMOID) || !is_op(beta->src[0], GGML_OP_VIEW)) {
        return false;
    }
    ggml_tensor * beta_view = beta->src[0];
    ggml_tensor * ba        = beta_view->src[0];
    if (!is_op(ba, GGML_OP_MUL_MAT) || !is_view_of(alpha, ba, V_HEADS * sizeof(float))) {
        return false;
    }
    const size_t ba_row = ba->nb[1];
    if (view_offset(beta_view) != 0 || !dims(beta_view, 1, V_HEADS, t, s) || beta_view->nb[1] != sizeof(float) ||
        beta_view->nb[2] != ba_row || beta_view->nb[3] != ba_row * t || !dims(alpha, V_HEADS, t, s, 1) ||
        alpha->nb[1] != ba_row || alpha->nb[2] != ba_row * t) {
        return false;
    }

    b.weights[W_CONV] = conv->src[1];
    b.weights[W_BA]   = ba->src[0];
    b.weights[W_DT]   = dt;
    b.weights[W_A]    = a;
    b.conv_input      = conv->src[0];
    b.cur             = ba->src[1];
    b.silu            = silu;
    b.q               = q;
    b.k               = k;
    b.gate            = mul;
    b.beta            = beta;
    b.rows            = t * s;
    b.nodes           = { conv, silu, q->src[0], q, k->src[0], k, ba, add, sp, mul, beta };
    return close_run(g, b);
}

inline bool match_out(const ggml_cgraph * g, ggml_tensor * out, block & b) {
    ggml_tensor * rms     = g->nodes[b.first];
    ggml_tensor * gdn_out = rms->src[0];
    ggml_tensor * flat    = out->src[1];
    if (!is_reshape_like(flat)) {
        return false;
    }
    ggml_tensor * gated = flat->src[0];
    if (!is_op(gated, GGML_OP_MUL)) {
        return false;
    }
    ggml_tensor * normed = gated->src[0];
    ggml_tensor * sig    = gated->src[1];
    if (!is_op(normed, GGML_OP_MUL) || normed->src[0] != rms || !is_unary(sig, GGML_UNARY_OP_SIGMOID)) {
        return false;
    }
    b.weights[W_NORM] = normed->src[1];
    b.weights[W_OUT]  = out->src[0];
    b.gdn_out         = gdn_out;
    b.z               = sig->src[0];
    b.out             = out;
    b.eps             = op_param_f32(rms, 0);
    b.rows            = gdn_out->ne[2] * gdn_out->ne[3];
    b.nodes           = { rms, normed, sig, gated, flat, out };

    // The reshape that flattens the heads is a node of the run that does not compute.
    block run = b;
    run.nodes = { rms, normed, sig, gated, out };
    if (!close_run(g, run)) {
        return false;
    }
    b.last  = run.last;
    b.nodes = run.nodes;
    b.nodes.push_back(flat);
    return true;
}

}  // namespace detail

// True when the node at i starts one of the two stages, with `out` filled.
inline bool walk(const ggml_cgraph * g, const int i, block & out) {
    if (i < 0 || i >= g->n_nodes) {
        return false;
    }
    ggml_tensor * node = g->nodes[i];
    block         b;
    b.first = i;
    if (node->op == GGML_OP_SSM_CONV) {
        if (node->ne[0] != N_CHANNELS || node->src[1]->ne[0] != CONV_K) {
            return false;
        }
        b.st          = stage::CONV_TO_GDN;
        b.layer       = detail::layer_of(node);
        const int end = std::min(g->n_nodes, i + 64);
        for (int n = i + 1; n < end; n++) {
            ggml_tensor * gdn = g->nodes[n];
            if (gdn->op == GGML_OP_GATED_DELTA_NET && detail::match_conv(g, gdn, b)) {
                out = b;
                return true;
            }
        }
        return false;
    }
    if (node->op == GGML_OP_RMS_NORM) {
        const ggml_tensor * in = node->src[0];
        if (node->ne[0] != HEAD_DIM || node->ne[1] != V_HEADS || !detail::is_op(in, GGML_OP_VIEW) ||
            !detail::is_op(in->src[0], GGML_OP_GATED_DELTA_NET) || detail::view_offset(in) != 0) {
            return false;
        }
        b.st          = stage::GDN_TO_OUT;
        b.layer       = detail::layer_of(node);
        const int end = std::min(g->n_nodes, i + 16);
        for (int n = i + 1; n < end; n++) {
            ggml_tensor * mm = g->nodes[n];
            if (mm->op == GGML_OP_MUL_MAT && detail::match_out(g, mm, b)) {
                out = b;
                return true;
            }
        }
        return false;
    }
    return false;
}

// The use counts of the tensors the kernels consume without writing them: all their readers must be in the run.
inline std::vector<node_use> node_uses(const ggml_cgraph * g, const block & b) {
    std::vector<const ggml_tensor *> unwritten;
    if (b.st == stage::CONV_TO_GDN) {
        // conv, q and k norms, ba, add and softplus, and the views of the SiLU and of ba that only the kernels read.
        const ggml_tensor * conv = b.nodes[0];
        const ggml_tensor * ba   = b.nodes[6];
        unwritten                = {
            conv, b.nodes[2], b.nodes[4], ba, b.nodes[7], b.nodes[8], b.nodes[2]->src[0], b.nodes[4]->src[0]
        };
        for (int n = b.first; n <= b.last; n++) {
            const ggml_tensor * node = g->nodes[n];
            if (node->op == GGML_OP_VIEW && node->src[0] == ba) {
                unwritten.push_back(node);
            }
        }
    } else {
        // Everything but the output MUL_MAT.
        for (const ggml_tensor * node : b.nodes) {
            if (node != b.out) {
                unwritten.push_back(node);
            }
        }
    }

    std::vector<node_use> uses(unwritten.size());
    for (size_t k = 0; k < unwritten.size(); k++) {
        uses[k].graph_output = (unwritten[k]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    }
    // One pass: a reader comes after what it reads, so nothing before the run can be one.
    for (int n = b.first; n < g->n_nodes; n++) {
        for (const ggml_tensor * src : g->nodes[n]->src) {
            if (src == nullptr) {
                continue;
            }
            const auto it = std::find(unwritten.begin(), unwritten.end(), src);
            if (it != unwritten.end()) {
                node_use & u = uses[static_cast<size_t>(it - unwritten.begin())];
                u.uses++;
                u.uses_in_block += n <= b.last ? 1 : 0;
            }
        }
    }
    // The SiLU is written for v only: its readers are the q, k and v views and nothing else.
    if (b.st == stage::CONV_TO_GDN) {
        node_use silu;
        silu.graph_output  = (b.silu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
        silu.uses_in_block = 3;
        for (int n = b.first; n < g->n_nodes; n++) {
            for (const ggml_tensor * src : g->nodes[n]->src) {
                silu.uses += src == b.silu ? 1 : 0;
            }
        }
        uses.push_back(silu);
    }
    return uses;
}

// The facts the graph states by itself; the caller adds residency, layouts, operands, the device limit and observers.
inline facts facts_of(const ggml_cgraph * g, const block & b) {
    facts f;
    f.st        = b.st;
    f.topology  = true;
    f.ple_layer = b.layer < 0 || detail::has_ple(g, b.first, b.layer);
    f.rows      = b.rows;

    int count = 0;
    weight_specs(b.st, count);
    f.weights.resize(count);
    for (int r = 0; r < count; r++) {
        const ggml_tensor * w = b.weights[r];
        f.weights[r].type     = w->type;
        for (int d = 0; d < 3; d++) {
            f.weights[r].ne[d] = w->ne[d];
        }
    }

    const auto f32 = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32;
    };
    const auto dense = [&](const ggml_tensor * t, const int64_t ne0, const int64_t ne1) {
        return ggml_is_contiguous(t) && t->ne[0] == ne0 && t->ne[1] == ne1;
    };
    if (b.st == stage::CONV_TO_GDN) {
        const int64_t t = b.gate->ne[1];
        const int64_t s = b.gate->ne[2];
        f.types  = f32(b.conv_input) && f32(b.cur) && f32(b.silu) && f32(b.q) && f32(b.k) && f32(b.gate) && f32(b.beta);
        f.shapes = dense(b.conv_input, CONV_K - 1 + t, N_CHANNELS) && b.conv_input->ne[2] == s &&
                   dense(b.silu, N_CHANNELS, t) && b.silu->ne[2] == s && dense(b.cur, N_EMBD, b.rows) &&
                   dense(b.q, HEAD_DIM, KQ_HEADS) && dense(b.k, HEAD_DIM, KQ_HEADS) && dense(b.gate, V_HEADS, t) &&
                   dense(b.beta, 1, V_HEADS);
    } else {
        f.types  = f32(b.gdn_out) && f32(b.z) && f32(b.out);
        // The gate view is strided: rows of HEAD_DIM * V_HEADS floats, a fixed step apart.
        f.shapes = b.gdn_out->nb[1] == HEAD_DIM * sizeof(float) && b.gdn_out->nb[2] == b.gdn_out->nb[1] * V_HEADS &&
                   b.gdn_out->nb[3] == b.gdn_out->nb[2] * b.gdn_out->ne[2] && b.z->ne[0] == HEAD_DIM &&
                   b.z->ne[1] == V_HEADS && b.z->ne[2] * b.z->ne[3] == b.rows && b.z->nb[0] == sizeof(float) &&
                   b.z->nb[1] == HEAD_DIM * sizeof(float) && b.z->nb[3] == b.z->nb[2] * b.z->ne[2] &&
                   dense(b.out, N_EMBD, b.rows);
    }
    f.nodes = node_uses(g, b);
    return f;
}

}  // namespace ggml_sycl::qwen4_gdn

// ---------------------------------------------------------------------------------------------------------------------
// The launch, only for SYCL translation units.
#ifdef SYCL_LANGUAGE_VERSION

#    include "mem-handle.hpp"

#    include <sycl/sycl.hpp>

struct ggml_backend_sycl_context;

namespace ggml_sycl::qwen4_gdn {

// Bytes of scratch one stage of `rows` rows needs.
size_t scratch_bytes(stage st, int rows);

struct launch_args {
    sycl::queue *            queue   = nullptr;  // in order
    stage                    st      = stage::CONV_TO_GDN;
    int                      rows    = 0;
    void *                   scratch = nullptr;  // scratch_bytes(st, rows), device
    std::vector<sycl::event> depends;

    // CONV_TO_GDN
    const float * conv_input = nullptr;  // [3 + T, N_CHANNELS, S]
    int           seq_tokens = 1;        // T
    const float * conv_w     = nullptr;  // [CONV_K, N_CHANNELS]
    const float * cur        = nullptr;  // [N_EMBD] per row
    const void *  ba_w       = nullptr;  // Q8_0 SOA, BA_OUT x N_EMBD
    const float * dt         = nullptr;  // [V_HEADS]
    const float * a          = nullptr;  // [V_HEADS]
    float *       silu       = nullptr;  // [N_CHANNELS] per row; only the v region is written
    float *       q          = nullptr;  // [KQ_HEADS * HEAD_DIM] per row
    float *       k          = nullptr;
    float *       gate       = nullptr;  // [V_HEADS] per row
    float *       beta       = nullptr;  // [V_HEADS] per row
    float         eps_q      = 0.0f;
    float         eps_k      = 0.0f;
    float         scale_q    = 1.0f;
    float         scale_k    = 1.0f;

    // GDN_TO_OUT
    const float * gdn_out  = nullptr;  // [OUT_IN] per row, dense
    const float * z        = nullptr;  // [OUT_IN] per row, rows z_stride floats apart
    size_t        z_stride = 0;
    const float * norm_w   = nullptr;  // [HEAD_DIM]
    const void *  out_w    = nullptr;  // Q8_0 SOA, N_EMBD x OUT_IN
    float *       out      = nullptr;  // [N_EMBD] per row
    float         eps      = 0.0f;
};

// Submits the two launches on args.queue and returns the second's event. A second launch that throws a
// sycl::exception drains the queue before it rethrows, so the caller may release its leases.
sycl::event launch(const launch_args & args);

}  // namespace ggml_sycl::qwen4_gdn

bool ggml_sycl_qwen4_decode_gdn_enabled();

// Runs the stage that starts at node i of cgraph and ends before `end`, if the env turns it on and every fact allows.
// Returns the number of nodes consumed, or 0 with nothing submitted and nothing marked. The caller has checked the
// observers (a probe, a trace, an offload, a split) before it calls; a recording command graph is allowed. The hooks
// are the MoE block's.
int ggml_sycl_qwen4_decode_gdn_try(ggml_backend_sycl_context &       ctx,
                                   ggml_cgraph *                     cgraph,
                                   int                               i,
                                   int                               end,
                                   const ggml_sycl_qwen4_moe_hooks & hooks);

#endif  // SYCL_LANGUAGE_VERSION

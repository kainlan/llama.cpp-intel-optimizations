// SPDX-License-Identifier: MIT
//
// One-launch-chain decode of a fully resident Qwen4 MoE block (llama.cpp-87g7).
//
// The block is what the decode walk otherwise runs node by node: the router softmax and top 8, the three expert
// MUL_MAT_IDs with their GLU, the weighting and the ADDs that sum the experts, and the shared expert with its sigmoid
// gate. The router MUL_MAT before it stays where it is. The plan part here needs no SYCL, so a host test checks the
// decline table; the kernels and the launch are in qwen4-decode-moe.cpp.
//
// On by default (llama.cpp-5zwi). Env GGML_SYCL_QWEN4_FUSED_DECODE=0 turns it off, read in
// ggml_sycl_qwen4_decode_moe_enabled(). The value 2 also turns on qwen4-decode-gdn.cpp, which reads it itself.
#pragma once

#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_sycl::qwen4_moe {

constexpr int N_EXPERTS = 256;
constexpr int TOP_K     = 8;
constexpr int N_EMBD    = 2048;
constexpr int N_FF      = 512;
constexpr int MAX_ROWS  = 4;

// The largest work-group any of the launches needs: 16 sub-groups of 32 lanes.
constexpr int64_t REQUIRED_WORK_GROUP = 16 * 32;

enum class decline : int {
    NONE = 0,
    OBSERVERS,  // something watches or rewrites a node: a probe, a trace, offload, a split, a recorded graph
    TOPOLOGY,   // the nodes are not the Qwen4 block
    ROWS,       // not 1 to MAX_ROWS
    TYPES,
    SHAPES,
    LAYOUTS,
    RESIDENCY,  // a weight or an expert is off the card, or being evicted
    OPERANDS,   // x, the router logits or the output is not a finished dense device buffer of the block's own
    ESCAPE,     // a node inside the block is read, or must be written out, outside it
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

// The weights the block reads, in the order of facts::weights.
enum weight_role {
    W_GATE_INP = 0,  // router, read by the MUL_MAT that stays outside the block
    W_GATE_INP_SH,
    W_GATE_SH,
    W_UP_SH,
    W_DOWN_SH,
    W_GATE_EXPS,
    W_UP_EXPS,
    W_DOWN_EXPS,
    W_COUNT,
};

enum class weight_layout : uint8_t { AOS, SOA, OTHER };

// One weight tensor as plain facts. experts_on_card and experts_evicting are read for the three expert tensors only.
struct weight_fact {
    ggml_type     type             = GGML_TYPE_COUNT;
    int64_t       ne[3]            = { 0, 0, 0 };
    weight_layout layout           = weight_layout::OTHER;
    bool          on_card          = false;
    bool          evicting         = false;
    int32_t       experts_on_card  = 0;
    int32_t       experts_evicting = 0;
};

// What one block node does outside the block: uses in the whole graph against uses by block nodes.
struct node_use {
    int32_t uses          = 0;
    int32_t uses_in_block = 0;
    bool    graph_output  = false;
};

struct facts {
    bool                  observers      = false;
    bool                  topology       = false;
    int64_t               rows           = 0;
    ggml_type             input_type     = GGML_TYPE_COUNT;  // router input x
    ggml_type             output_type    = GGML_TYPE_COUNT;
    bool                  contiguous     = false;            // x, the router logits and the output
    bool                  operands_ready = true;             // the caller's answer for the same three buffers
    weight_fact           weights[W_COUNT];
    std::vector<node_use> nodes;                             // every block node but the root
    int64_t               max_work_group = 0;                // of the device
};

// The part of the decision that types, shapes and weights settle. The planner of the recorded segments asks it
// before the block's operands exist; decide() asks it again at dispatch.
inline decline decide_weights(const facts & f) {
    const auto is_expert = [](int r) {
        return r == W_GATE_EXPS || r == W_UP_EXPS || r == W_DOWN_EXPS;
    };
    const auto is_f32 = [](int r) {
        return r == W_GATE_INP || r == W_GATE_INP_SH;
    };

    if (f.input_type != GGML_TYPE_F32 || f.output_type != GGML_TYPE_F32) {
        return decline::TYPES;
    }
    for (int r = 0; r < W_COUNT; r++) {
        if (f.weights[r].type != (is_f32(r) ? GGML_TYPE_F32 : GGML_TYPE_Q8_0)) {
            return decline::TYPES;
        }
    }

    // ne0 is the columns, ne1 the rows, ne2 the experts.
    static const int64_t shapes[W_COUNT][3] = {
        { N_EMBD, N_EXPERTS, 1         }, // gate_inp
        { N_EMBD, 1,         1         }, // gate_inp_shexp
        { N_EMBD, N_FF,      1         }, // gate_shexp
        { N_EMBD, N_FF,      1         }, // up_shexp
        { N_FF,   N_EMBD,    1         }, // down_shexp
        { N_EMBD, N_FF,      N_EXPERTS }, // gate_exps
        { N_EMBD, N_FF,      N_EXPERTS }, // up_exps
        { N_FF,   N_EMBD,    N_EXPERTS }, // down_exps
    };
    for (int r = 0; r < W_COUNT; r++) {
        for (int d = 0; d < 3; d++) {
            if (f.weights[r].ne[d] != shapes[r][d]) {
                return decline::SHAPES;
            }
        }
    }
    if (!f.contiguous) {
        return decline::SHAPES;
    }

    // Residency before layout: a weight that is off the card has no layout here to judge.
    for (int r = 0; r < W_COUNT; r++) {
        const weight_fact & w = f.weights[r];
        if (r == W_GATE_INP) {
            continue;
        }
        if (!w.on_card || w.evicting) {
            return decline::RESIDENCY;
        }
        if (is_expert(r) && (w.experts_on_card != N_EXPERTS || w.experts_evicting != 0)) {
            return decline::RESIDENCY;
        }
    }

    for (int r = 0; r < W_COUNT; r++) {
        // The router MUL_MAT reads gate_inp through the backend's own kernel, so its layout is not this plan's.
        if (r == W_GATE_INP) {
            continue;
        }
        if (f.weights[r].layout != (is_f32(r) ? weight_layout::AOS : weight_layout::SOA)) {
            return decline::LAYOUTS;
        }
    }
    return decline::NONE;
}

// The one decision. It reads nothing but `f`, so every reason it returns has a host test.
inline decline decide(const facts & f) {
    if (f.observers) {
        return decline::OBSERVERS;
    }
    if (!f.topology) {
        return decline::TOPOLOGY;
    }
    if (f.rows < 1 || f.rows > MAX_ROWS) {
        return decline::ROWS;
    }

    const decline weights = decide_weights(f);
    if (weights != decline::NONE) {
        return weights;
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
// The walk: find the block in a graph, anchored at the router softmax. It matches by edges, not by names, then asks
// that the matched nodes form one run of the graph, and fills only what decide() and the launch need.

struct block {
    ggml_tensor *              x                = nullptr;  // router input [N_EMBD, rows]
    ggml_tensor *              logits           = nullptr;  // the router MUL_MAT, computed before the block
    ggml_tensor *              out              = nullptr;  // the block's result, [N_EMBD, rows]
    ggml_tensor *              weights[W_COUNT] = {};
    float                      weight_scale     = 1.0f;     // the SCALE after the router weights' normalization
    float                      clamp_min        = 0.0f;     // the floor of the router weights' sum
    int                        first            = 0;        // first and last node index of the block, both included
    int                        last             = 0;
    std::vector<ggml_tensor *> nodes;                       // the block's op nodes, root last
    std::vector<int>           indices;                     // their graph indices, in the same order

    int consumed() const { return last - first + 1; }
};

namespace detail {

inline bool is_op(const ggml_tensor * t, const ggml_op op) {
    return t != nullptr && t->op == op;
}

inline bool is_swiglu_split(const ggml_tensor * t) {
    return is_op(t, GGML_OP_GLU) && t->op_params[0] == GGML_GLU_OP_SWIGLU && t->src[1] != nullptr &&
           t->op_params[1] == 0;
}

inline bool is_reshape_like(const ggml_tensor * t) {
    return t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW);
}

// A matmul the launches may compute: no scale_a, which only the node's own dispatch applies, and no precision tag,
// which the ordinary kernels honour and these do not.
inline bool is_plain_mm(const ggml_tensor * t) {
    return ggml_get_src_scale(t, 0) == nullptr && t->op_params[0] == GGML_PREC_UNDEFINED;
}

inline bool is_mm(const ggml_tensor * t, const ggml_tensor * x) {
    return is_op(t, GGML_OP_MUL_MAT) && t->src[1] == x;
}

// The byte offset a view starts at, relative to its source.
inline size_t view_offset(const ggml_tensor * t) {
    size_t offset = 0;
    memcpy(&offset, t->op_params, sizeof(offset));
    return offset;
}

inline bool is_sigmoid(const ggml_tensor * t) {
    return is_op(t, GGML_OP_UNARY) && t->op_params[0] == GGML_UNARY_OP_SIGMOID;
}

inline float op_param_f32(const ggml_tensor * t, const int i) {
    float v = 0.0f;
    memcpy(&v, &t->op_params[i], sizeof(v));
    return v;
}

// Appends n and its chain to the block; false if it is null, which a partial match is.
inline bool add(block & b, ggml_tensor * n) {
    if (n == nullptr) {
        return false;
    }
    b.nodes.push_back(n);
    return true;
}

inline bool match_root(const ggml_cgraph * g, const int i_sm, ggml_tensor * root, block & b) {
    ggml_tensor * sm = g->nodes[i_sm];
    b                = block{};
    b.out            = root;

    ggml_tensor * moe = root->src[0];
    ggml_tensor * sh  = root->src[1];
    if (!is_op(sh, GGML_OP_MUL) || !is_sigmoid(sh->src[1])) {
        return false;
    }
    ggml_tensor * sig     = sh->src[1];
    ggml_tensor * sh_gate = sig->src[0];
    ggml_tensor * sh_down = sh->src[0];
    b.logits              = sm->src[0];
    b.x                   = b.logits->src[1];
    if (!is_mm(sh_gate, b.x) || !is_op(sh_down, GGML_OP_MUL_MAT) || !is_swiglu_split(sh_down->src[1])) {
        return false;
    }
    ggml_tensor * sh_glu = sh_down->src[1];
    if (!is_mm(sh_glu->src[0], b.x) || !is_mm(sh_glu->src[1], b.x)) {
        return false;
    }
    b.weights[W_GATE_INP]    = b.logits->src[0];
    b.weights[W_GATE_INP_SH] = sh_gate->src[0];
    b.weights[W_GATE_SH]     = sh_glu->src[0]->src[0];
    b.weights[W_UP_SH]       = sh_glu->src[1]->src[0];
    b.weights[W_DOWN_SH]     = sh_down->src[0];

    // The expert sum: ((v0 + v1) + v2) + ... + v7, each v_k a view of the weighted expert outputs at k rows.
    ggml_tensor * views[TOP_K]    = {};
    ggml_tensor * adds[TOP_K - 1] = {};
    ggml_tensor * cur             = moe;
    for (int k = TOP_K - 1; k > 0; k--) {
        if (!is_op(cur, GGML_OP_ADD)) {
            return false;
        }
        adds[k - 1] = cur;
        views[k]    = cur->src[1];
        cur         = cur->src[0];
    }
    views[0] = cur;
    if (!is_op(views[0], GGML_OP_VIEW) || !is_op(views[0]->src[0], GGML_OP_MUL)) {
        return false;
    }
    ggml_tensor * weighted = views[0]->src[0];
    for (int k = 0; k < TOP_K; k++) {
        const ggml_tensor * v = views[k];
        if (!is_op(v, GGML_OP_VIEW) || v->src[0] != weighted || view_offset(v) != k * weighted->nb[1] ||
            v->ne[0] != weighted->ne[0] || v->ne[1] != weighted->ne[2] || v->nb[1] != weighted->nb[2]) {
            return false;
        }
    }

    ggml_tensor * experts  = weighted->src[0];
    ggml_tensor * rweights = weighted->src[1];
    if (!is_op(experts, GGML_OP_MUL_MAT_ID) || !is_swiglu_split(experts->src[1])) {
        return false;
    }
    ggml_tensor * ex_glu  = experts->src[1];
    ggml_tensor * gate_mm = ex_glu->src[0];
    ggml_tensor * up_mm   = ex_glu->src[1];
    ggml_tensor * ids     = experts->src[2];
    if (!is_op(gate_mm, GGML_OP_MUL_MAT_ID) || !is_op(up_mm, GGML_OP_MUL_MAT_ID) || gate_mm->src[2] != ids ||
        up_mm->src[2] != ids || gate_mm->src[1] != up_mm->src[1]) {
        return false;
    }
    ggml_tensor * xr = gate_mm->src[1];
    if (!is_reshape_like(xr) || xr->src[0] != b.x || xr->ne[0] != b.x->ne[0] || xr->ne[1] != 1 ||
        xr->ne[2] != b.x->ne[1]) {
        return false;
    }
    for (const ggml_tensor * mm : { sh_gate, sh_down, sh_glu->src[0], sh_glu->src[1], experts, gate_mm, up_mm }) {
        if (!is_plain_mm(mm)) {
            return false;
        }
    }
    b.weights[W_GATE_EXPS] = gate_mm->src[0];
    b.weights[W_UP_EXPS]   = up_mm->src[0];
    b.weights[W_DOWN_EXPS] = experts->src[0];

    // ids: the top TOP_K of the router probabilities.
    if (!is_op(ids, GGML_OP_VIEW) || !is_op(ids->src[0], GGML_OP_ARGSORT) || ids->src[0]->src[0] != sm ||
        ids->src[0]->op_params[0] != GGML_SORT_ORDER_DESC || ids->ne[0] != TOP_K || view_offset(ids) != 0 ||
        ids->type != GGML_TYPE_I32 || ids->nb[1] != ids->src[0]->nb[1]) {
        return false;
    }
    ggml_tensor * argsort = ids->src[0];

    // Router weights: optional SCALE, then reshape(div(reshape(get_rows), clamp(sum_rows))).
    ggml_tensor * scale = nullptr;
    if (is_op(rweights, GGML_OP_SCALE)) {
        scale = rweights;
        if (op_param_f32(scale, 1) != 0.0f) {
            return false;
        }
        b.weight_scale = op_param_f32(scale, 0);
        rweights       = scale->src[0];
    }
    if (!is_reshape_like(rweights) || !is_op(rweights->src[0], GGML_OP_DIV)) {
        return false;
    }
    ggml_tensor * div = rweights->src[0];
    ggml_tensor * w2  = div->src[0];
    ggml_tensor * clp = div->src[1];
    if (!is_reshape_like(w2) || !is_op(w2->src[0], GGML_OP_GET_ROWS) || !is_op(clp, GGML_OP_CLAMP) ||
        !is_op(clp->src[0], GGML_OP_SUM_ROWS) || clp->src[0]->src[0] != w2) {
        return false;
    }
    ggml_tensor * gr  = w2->src[0];
    ggml_tensor * sum = clp->src[0];
    ggml_tensor * p   = gr->src[0];
    if (gr->src[1] != ids || !is_reshape_like(p) || p->src[0] != sm || p->ne[0] != 1 || p->ne[1] != N_EXPERTS) {
        return false;
    }
    if (op_param_f32(clp, 1) < 1e30f) {
        return false;  // an upper clamp the weight kernel does not apply
    }
    b.clamp_min = op_param_f32(clp, 0);

    bool ok = add(b, sm) && add(b, p) && add(b, argsort) && add(b, ids) && add(b, gr) && add(b, w2) && add(b, sum) &&
              add(b, clp) && add(b, div) && add(b, rweights);
    if (scale != nullptr) {
        ok = ok && add(b, scale);
    }
    ok = ok && add(b, up_mm) && add(b, gate_mm) && add(b, ex_glu) && add(b, experts) && add(b, weighted);
    for (ggml_tensor * v : views) {
        ok = ok && add(b, v);
    }
    for (ggml_tensor * a : adds) {
        ok = ok && add(b, a);
    }
    ok = ok && add(b, sh_glu->src[1]) && add(b, sh_glu->src[0]) && add(b, sh_glu) && add(b, sh_down) &&
         add(b, sh_gate) && add(b, sig) && add(b, sh) && add(b, root);
    if (!ok) {
        return false;
    }

    // Every node from the softmax to the root is a block node or the x reshape, and every block node is in that range.
    b.indices.assign(b.nodes.size(), -1);
    int last = -1;
    for (int n = i_sm; n < g->n_nodes; n++) {
        ggml_tensor * node = g->nodes[n];
        const auto    it   = std::find(b.nodes.begin(), b.nodes.end(), node);
        if (it == b.nodes.end()) {
            if (node != xr) {
                return false;
            }
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        b.indices[(size_t) (it - b.nodes.begin())] = n;
        if (node == root) {
            last = n;
            break;
        }
    }
    if (last < 0 || std::find(b.indices.begin(), b.indices.end(), -1) != b.indices.end()) {
        return false;
    }
    b.first = i_sm;
    b.last  = last;
    return true;
}

}  // namespace detail

// True when the node at i is the router softmax of a Qwen4 MoE block, with `out` filled.
inline bool walk(const ggml_cgraph * g, const int i, block & out) {
    if (i < 0 || i >= g->n_nodes) {
        return false;
    }
    const ggml_tensor * sm = g->nodes[i];
    // The kernel is the plain softmax: no mask, no attention sinks and scale 1.
    if (sm->op != GGML_OP_SOFT_MAX || sm->ne[0] != N_EXPERTS || sm->ne[2] != 1 || sm->ne[3] != 1 ||
        sm->src[1] != nullptr || sm->src[2] != nullptr || detail::op_param_f32(sm, 0) != 1.0f) {
        return false;
    }
    const ggml_tensor * logits = sm->src[0];
    if (!detail::is_op(logits, GGML_OP_MUL_MAT) || logits->ne[0] != N_EXPERTS) {
        return false;
    }
    // The block is under 64 nodes long.
    const int end = std::min(g->n_nodes, i + 64);
    for (int n = i + 1; n < end; n++) {
        ggml_tensor * root = g->nodes[n];
        if (root->op == GGML_OP_ADD && detail::is_op(root->src[1], GGML_OP_MUL) &&
            detail::match_root(g, i, root, out)) {
            return true;
        }
    }
    return false;
}

// The escape facts of a matched block, one per node but the root.
inline std::vector<node_use> node_uses(const ggml_cgraph * g, const block & b) {
    std::vector<node_use> uses;
    uses.reserve(b.nodes.size());
    for (size_t k = 0; k + 1 < b.nodes.size(); k++) {
        const ggml_tensor * node = b.nodes[k];
        node_use            u;
        u.uses         = ggml_node_get_use_count(g, b.indices[k]);
        u.graph_output = (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
        for (const ggml_tensor * other : b.nodes) {
            for (const ggml_tensor * src : other->src) {
                if (src == node) {
                    u.uses_in_block++;
                }
            }
        }
        uses.push_back(u);
    }
    return uses;
}

// The facts the graph states by itself; the caller adds layout, residency, the device limit and the observers.
inline facts facts_of(const ggml_cgraph * g, const block & b) {
    facts f;
    f.topology    = true;
    f.rows        = b.x->ne[1];
    f.input_type  = b.x->type;
    f.output_type = b.out->type;
    // The router logits are N_EXPERTS wide and the input and output N_EMBD wide, rows apart with no gap.
    f.contiguous  = ggml_is_contiguous(b.x) && ggml_is_contiguous(b.logits) && ggml_is_contiguous(b.out) &&
                   b.x->ne[0] == N_EMBD && b.x->ne[2] == 1 && b.out->ne[0] == N_EMBD && b.out->ne[1] == b.x->ne[1];
    for (int r = 0; r < W_COUNT; r++) {
        const ggml_tensor * w = b.weights[r];
        f.weights[r].type     = w->type;
        for (int d = 0; d < 3; d++) {
            f.weights[r].ne[d] = w->ne[d];
        }
    }
    f.nodes = node_uses(g, b);
    return f;
}

}  // namespace ggml_sycl::qwen4_moe

// ---------------------------------------------------------------------------------------------------------------------
// The launch, only for SYCL translation units.
#ifdef SYCL_LANGUAGE_VERSION

#    include "mem-handle.hpp"

#    include <sycl/sycl.hpp>

struct ggml_backend_sycl_context;

namespace ggml_sycl::qwen4_moe {

// Bytes of scratch one launch chain of `rows` rows needs.
size_t scratch_bytes(int rows);

struct launch_args {
    sycl::queue *            queue        = nullptr;  // in order
    int                      rows         = 0;
    const float *            logits       = nullptr;  // router logits, [N_EXPERTS] per row
    const float *            x            = nullptr;  // router input, [N_EMBD] per row
    const float *            gate_inp_sh  = nullptr;  // [N_EMBD]
    const void * const *     gate_table   = nullptr;  // device table: expert id -> Q8_0 SOA gate matrix
    const void * const *     up_table     = nullptr;
    const void * const *     down_table   = nullptr;
    const void *             gate_sh      = nullptr;  // Q8_0 SOA
    const void *             up_sh        = nullptr;
    const void *             down_sh      = nullptr;
    void *                   scratch      = nullptr;  // scratch_bytes(rows), device
    float                    weight_scale = 1.0f;
    float                    clamp_min    = 0.0f;
    float *                  out          = nullptr;  // [N_EMBD] per row
    std::vector<sycl::event> depends;
};

// Submits the chain on args.queue and returns the last launch's event. The router ids are computed on the device and
// read by the launches after it, so no launch waits and nothing baked at submit time depends on them. A later
// launch that throws a sycl::exception drains the queue before it rethrows, so the caller may release its leases.
sycl::event launch(const launch_args & args);

// Reads the block's top-8 ids of `row` back from the scratch of a finished launch, for tests.
const int32_t * scratch_ids(const void * scratch, int row);

// The slice of the context's SCRATCH zone a fused decode chain writes through, reused while it is large enough and on
// `stream`, which is in order. Empty when the zone refuses it. Not for launches a command graph records: the zone is
// reset at graph boundaries.
ggml_sycl::mem_handle scratch_handle(ggml_backend_sycl_context & ctx, sycl::queue * stream, size_t bytes);

}  // namespace ggml_sycl::qwen4_moe

using ggml_sycl_qwen4_expert_table_fn = const void * const * (*) (ggml_backend_sycl_context &,
                                                                  const ggml_tensor *,
                                                                  int64_t,
                                                                  ggml_layout_mode * layout_out);

// What the launch needs from ggml-sycl.cpp, which owns the graph's buffer bindings.
struct ggml_sycl_qwen4_moe_hooks {
    void * self                                                    = nullptr;
    // The device buffer a compute tensor is bound to, or null where the tensor has no dense one of its own.
    float * (*compute)(void * self, const ggml_tensor * t)         = nullptr;
    // The device buffer of an array-of-structures weight, or null.
    const void * (*weight_aos)(void * self, const ggml_tensor * w) = nullptr;
    // The check that made the last compute or weight_aos return null, or null where none is known.
    const char * (*why)(void * self)                               = nullptr;
    ggml_sycl_qwen4_expert_table_fn      expert_table              = nullptr;
    // The launch moves its leases here; they live until its last event.
    std::vector<ggml_sycl::mem_handle> * owners                    = nullptr;
};

bool ggml_sycl_qwen4_decode_moe_enabled();

// Whether the block's shapes, types and weights let the kernels take it now: every expert and the shared expert on the
// card in the layout they read. The planner of the recorded segments asks this, so that a block with host experts
// keeps its recorded segments. Submits no launch; the leases it takes go to hooks.owners.
bool ggml_sycl_qwen4_decode_moe_resident(ggml_backend_sycl_context &         ctx,
                                         const ggml_cgraph *                 cgraph,
                                         const ggml_sycl::qwen4_moe::block & b,
                                         const ggml_sycl_qwen4_moe_hooks &   hooks);

// Runs the block that starts at node i of cgraph and ends before `end`, if it is a fully resident Qwen4 block and the
// env turns the kernels on. Returns the number of nodes consumed, or 0 with nothing submitted and nothing marked. The
// caller has checked the observers (a probe, a trace, a split, a recorded graph) before it calls.
int ggml_sycl_qwen4_decode_moe_try(ggml_backend_sycl_context &       ctx,
                                   ggml_cgraph *                     cgraph,
                                   int                               i,
                                   int                               end,
                                   const ggml_sycl_qwen4_moe_hooks & hooks);

#endif  // SYCL_LANGUAGE_VERSION

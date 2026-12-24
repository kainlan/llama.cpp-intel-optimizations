#pragma once

#include "ggml-impl.h"

struct ggml_sycl_q4_gate {
    const ggml_tensor * gate;
    const ggml_tensor * value;
    const ggml_tensor * sig;
    const ggml_tensor * product;
    int                 length;
};

// Keep all outputs, including those visible to consumers beyond the recording range.
static inline bool ggml_sycl_q4_gate_match(const ggml_cgraph * graph, int i, ggml_sycl_q4_gate & result) {
    if (!graph || i < 0 || i > graph->n_nodes - 2) {
        return false;
    }
    auto * const * n         = graph->nodes + i;
    const bool     attention = n[0] && n[0]->op == GGML_OP_UNARY;
    const int      length    = attention ? 3 : 2;
    if (!n[0] || !n[1] || (attention && (i > graph->n_nodes - 3 || !n[2]))) {
        return false;
    }
    if (attention) {
        if (ggml_get_unary_op(n[0]) != GGML_UNARY_OP_SIGMOID || n[1]->src[1] != n[0] ||
            !ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT }, { i, i + 1, i + 2 })) {
            return false;
        }
    } else if (n[0]->op != GGML_OP_GLU || ggml_get_glu_op(n[0]) != GGML_GLU_OP_SWIGLU ||
               ggml_get_op_params_i32(n[0], 1) != 0 ||
               !ggml_can_fuse_subgraph(graph, i, { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i, i + 1 })) {
        return false;
    }
    const auto * gate    = n[0]->src[0];
    const auto * value   = attention ? n[1]->src[0] : n[0]->src[1];
    const auto * product = n[length - 2];
    const auto * dst     = n[length - 1];
    const int    width   = attention ? 4096 : 19968;
    const auto   row     = [width](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == width && ggml_nrows(t) == 1 && ggml_is_contiguous(t);
    };
    if (!row(gate) || !row(value) || !row(n[0]) || !row(product) || gate->view_src || n[0]->view_src ||
        product->view_src || dst->src[1] != product || !dst->src[0] || dst->src[0]->type != GGML_TYPE_Q4_K ||
        dst->ne[0] != 6656 || ggml_nrows(dst) != 1) {
        return false;
    }
    for (int j = 0; j < length; ++j) {
        if (gate == n[j] || value == n[j]) {
            return false;
        }
    }
    // The attention result may flatten one contiguous buffer. No arbitrary slices.
    if (value->view_src &&
        (!attention || value->op != GGML_OP_RESHAPE || value->view_offs || value->view_src->view_src ||
         value->view_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(value->view_src) ||
         ggml_nbytes(value->view_src) != ggml_nbytes(value))) {
        return false;
    }
    result = { gate, value, attention ? n[0] : nullptr, product, length };
    return true;
}

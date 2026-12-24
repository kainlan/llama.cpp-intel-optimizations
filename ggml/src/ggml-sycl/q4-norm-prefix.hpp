#pragma once

#include "ggml-impl.h"

#include <cmath>

struct ggml_sycl_q4_prefix {
    const ggml_tensor * x;
    const ggml_tensor * post;
    const ggml_tensor * skip;
    const ggml_tensor * pre;
    const ggml_tensor * residual;
    const ggml_tensor * normalized;
    float               post_eps;
    float               pre_eps;
};

// The two surviving outputs can have additional consumers. All other intermediates must be dead.
static inline bool ggml_sycl_q4_norm_prefix(const ggml_cgraph * graph, int i, ggml_sycl_q4_prefix & result) {
    if (!graph || i < 0 || i > graph->n_nodes - 6) {
        return false;
    }
    auto * const * n = graph->nodes + i;
    if (!n[5] || n[5]->op != GGML_OP_MUL_MAT || n[5]->src[1] != n[4] || !n[5]->src[0] ||
        n[5]->src[0]->type != GGML_TYPE_Q4_K) {
        return false;
    }
    const auto row = [](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == 6656 && ggml_nrows(t) == 1 && !t->view_src &&
               ggml_is_contiguous(t);
    };
    for (int j = 0; j < 5; ++j) {
        if (!row(n[j])) {
            return false;
        }
    }
    if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL },
                                { i + 2, i + 4 }) ||
        n[3]->src[0] != n[2]) {
        return false;
    }
    // Use counts alone do not identify the edges of a subgraph.
    const auto other = [](const ggml_tensor * node, const ggml_tensor * parent) -> const ggml_tensor * {
        if ((node->src[0] == parent) == (node->src[1] == parent)) {
            return nullptr;
        }
        return node->src[node->src[0] == parent ? 1 : 0];
    };
    const auto * x    = n[0]->src[0];
    const auto * post = other(n[1], n[0]);
    const auto * skip = other(n[2], n[1]);
    const auto * pre  = other(n[4], n[3]);
    // An extra internal edge (for example, skip = first RMS) also passes the
    // use-count test, but its source would be read before it was materialized.
    for (const auto * input : { x, post, skip, pre }) {
        if (!row(input) || input == n[0] || input == n[1] || input == n[2] || input == n[3] || input == n[4]) {
            return false;
        }
    }
    const float post_eps = ggml_get_op_params_f32(n[0], 0);
    const float pre_eps  = ggml_get_op_params_f32(n[3], 0);
    if (!std::isfinite(post_eps) || !std::isfinite(pre_eps) || post_eps <= 0 || pre_eps <= 0) {
        return false;
    }
    result = { x, post, skip, pre, n[2], n[4], post_eps, pre_eps };
    return true;
}

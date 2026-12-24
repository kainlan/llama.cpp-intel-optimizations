#pragma once

#include "ggml-impl.h"

struct ggml_sycl_q4_heads {
    const ggml_tensor * q;
    const ggml_tensor * k;
    const ggml_tensor * q_mul;
    const ggml_tensor * k_mul;
    const ggml_tensor * q_out;
    const ggml_tensor * k_out;
    const ggml_tensor * pos;
    const ggml_tensor * v;
    const ggml_tensor * ks;
    const ggml_tensor * vs;
    const ggml_tensor * cast;
    int                 length;
    int                 norm_length;
    int                 store_length;
};

// Only the two RMS results disappear. The other F32 results, including the inputs to RoPE,
// must survive even if their only other reader is outside this graph view.
static inline bool ggml_sycl_q4_heads_match(const ggml_cgraph * graph, int i, ggml_sycl_q4_heads & result) {
    if (!graph || i < 0 || i > graph->n_nodes - 5 || !graph->nodes[i] || graph->nodes[i]->ne[0] != 128 ||
        graph->nodes[i]->ne[1] != 32) {
        return false;
    }
    const auto matrix = [](const ggml_tensor * t, ggml_type type, int cols, int64_t rows) {
        return t && t->type == type && t->ne[0] == cols && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 &&
               ggml_is_contiguous(t);
    };
    const auto projection = [&](const ggml_tensor * t, int rows) {
        if (!matrix(t, GGML_TYPE_F32, 128, rows) || t->op != GGML_OP_RESHAPE || t->view_offs ||
            t->view_src != t->src[0]) {
            return false;
        }
        const auto * mm = t->src[0];
        return matrix(mm, GGML_TYPE_F32, 128 * rows, 1) && mm->op == GGML_OP_MUL_MAT && !mm->view_src &&
               matrix(mm->src[0], GGML_TYPE_Q4_K, 6656, 128 * rows) && matrix(mm->src[1], GGML_TYPE_F32, 6656, 1);
    };
    int  next = i;
    auto take = [&](ggml_op op) -> const ggml_tensor * {
        if (next == graph->n_nodes) {
            return nullptr;
        }
        const auto * node = graph->nodes[next];
        if (!node || node->op != op || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return nullptr;
        }
        ++next;
        return node;
    };
    ggml_sycl_q4_heads h{};
    auto branch = [&](int rows, const ggml_tensor *& x, const ggml_tensor *& mul, const ggml_tensor *& out) {
        const int    start = next;
        const auto * norm  = take(GGML_OP_RMS_NORM);
        mul                = take(GGML_OP_MUL);
        if (!matrix(norm, GGML_TYPE_F32, 128, rows) || !matrix(mul, GGML_TYPE_F32, 128, rows) ||
            !projection(norm->src[0], rows) || norm->view_src || mul->view_src || mul->src[0] != norm ||
            !matrix(mul->src[1], GGML_TYPE_F32, 128, 1) || mul->src[1]->op != GGML_OP_NONE ||
            ggml_get_op_params_f32(norm, 0) != 1e-5f ||
            !ggml_can_fuse_subgraph(graph, start, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { start + 1 })) {
            return false;
        }
        x   = norm->src[0];
        out = take(GGML_OP_ROPE);
        if (!out) {
            out = mul;
            return true;
        }
        const auto * pos = out->src[1];
        if (!matrix(out, GGML_TYPE_F32, 128, rows) || out->view_src || out->src[0] != mul || out->src[2] ||
            !matrix(pos, GGML_TYPE_I32, 1, 1) || pos->op != GGML_OP_NONE || (h.pos && pos != h.pos) ||
            ggml_get_op_params_i32(out, 1) != 128 || ggml_get_op_params_i32(out, 2) != 0 ||
            ggml_get_op_params_f32(out, 5) != 500000.f || ggml_get_op_params_f32(out, 6) != 1.f ||
            ggml_get_op_params_f32(out, 7) != 0.f || ggml_get_op_params_f32(out, 8) != 1.f ||
            ggml_get_op_params_i32(out, 15) != 0) {  // The fused kernel rotates from dimension zero.
            return false;
        }
        h.pos = pos;
        return true;
    };
    if (!branch(32, h.q, h.q_mul, h.q_out)) {
        return false;
    }
    const auto * k = take(GGML_OP_RESHAPE);
    if (!k || !branch(2, h.k, h.k_mul, h.k_out) || h.k != k || h.q->src[0]->src[1] != k->src[0]->src[1] ||
        (h.q_out == h.q_mul) != (h.k_out == h.k_mul)) {
        return false;
    }
    h.length = h.norm_length = next - i;
    result                   = h;

    // Only extend across the exact zero-offset views. A shortened range may still use the prefix.
    const auto * v = take(GGML_OP_RESHAPE);
    if (!projection(v, 2) || v->src[0]->src[1] != k->src[0]->src[1]) {
        return true;
    }
    auto store = [&](const ggml_tensor * source) -> const ggml_tensor * {
        const auto * row = take(GGML_OP_VIEW);
        const auto * dst = take(GGML_OP_SET_ROWS);
        if (!matrix(row, GGML_TYPE_F32, 256, 1) || row->src[0] != source || row->view_offs ||
            row->view_src != (source->view_src ? source->view_src : source) || !dst || dst->src[0] != row ||
            !matrix(dst->src[1], GGML_TYPE_I64, 1, 1) || dst->src[1]->op != GGML_OP_NONE ||
            !matrix(dst, GGML_TYPE_F16, 256, dst->ne[1]) || dst->ne[1] <= 0 || dst->view_offs || !dst->view_src ||
            dst->view_src != dst->src[2] || dst->view_src->op != GGML_OP_NONE ||
            !ggml_are_same_shape(dst, dst->view_src) || !ggml_are_same_stride(dst, dst->view_src)) {
            return nullptr;
        }
        return dst;
    };
    h.v  = v;
    h.ks = store(h.k_out);
    h.vs = store(v);
    if (!h.ks || !h.vs) {
        return true;
    }
    h.length = h.store_length = next - i;
    result                    = h;
    const auto * view         = take(GGML_OP_VIEW);
    const auto * perm         = take(GGML_OP_PERMUTE);
    const auto * cast         = take(GGML_OP_CPY);
    if (view && perm && cast && view->src[0] == h.q_out && view->view_src == h.q_out && !view->view_offs &&
        perm->src[0] == view && perm->view_src == h.q_out && !perm->view_offs && perm->type == GGML_TYPE_F32 &&
        perm->ne[0] == 128 && perm->ne[1] == 1 && perm->ne[2] == 32 && perm->ne[3] == 1 && ggml_is_contiguous(perm) &&
        cast->src[0] == perm && cast->src[1] == cast && !cast->view_src && cast->type == GGML_TYPE_F16 &&
        ggml_are_same_shape(perm, cast) && ggml_is_contiguous(cast)) {
        result.cast   = cast;
        result.length = next - i;
    }
    return true;
}

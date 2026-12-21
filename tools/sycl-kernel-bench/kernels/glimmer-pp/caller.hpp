// Included inside ggml-sycl.cpp by the isolated G31 overlay only.
#pragma once

#include "experiment.hpp"

static int glimmer_prompt(ggml_backend_sycl_context &                     ctx,
                          ggml_cgraph *                                   graph,
                          int                                             index,
                          const std::unordered_set<const ggml_tensor *> & fused) {
    const int     dev   = ctx.device;
    auto **       nodes = graph->nodes + index;
    auto *        first = nodes[0];
    auto *        a     = first->src[1];
    const bool    ffn   = first->ne[0] == 19968;
    constexpr int k     = 6656;
    const auto    dense = [](const ggml_tensor * t, int width) {
        return t && !t->view_src && t->type == GGML_TYPE_F32 && t->ne[0] == width && t->ne[1] == 512 &&
               ggml_nrows(t) == 512 && ggml_is_contiguous(t);
    };
    if ((!ffn && first->ne[0] != 4096) || !dense(a, k) || !first->src[0] || first->src[0]->type != GGML_TYPE_Q4_K) {
        return 0;
    }

    auto *       q     = ctx.stream();
    const char * guard = std::getenv("GLIMMER_R0NK");
    if (!guard || std::strcmp(guard, "guarded") || !q->is_in_order() || !ggml_sycl_q4_g31(*q) ||
        q->get_backend() != sycl::backend::ext_oneapi_level_zero ||
        q->get_device().get_info<sycl::info::device::name>().find("B70") == std::string::npos ||
        q->get_device().get_info<sycl::info::device::driver_version>() != "1.18.40734+11" ||
        !ggml_sycl_onednn_deterministic_enabled()) {
        return 0;
    }

    const int left  = graph->n_nodes - index;
    int       count = ffn ? 4 : 3;
    if (count == 3 && left >= 4 && nodes[3] && nodes[3]->op == GGML_OP_MUL_MAT && nodes[3]->src[1] == a &&
        nodes[3]->ne[0] == 4096) {
        ++count;
    }
    if (left < count || !ggml_sycl_fusion_chain_accessible_on_device(graph, index, count, dev)) {
        return 0;
    }
    for (int j = 0; j < count; ++j) {
        if (!nodes[j] || fused.count(nodes[j]) || ggml_sycl_is_noop(nodes[j])) {
            return 0;
        }
    }

    // Only down may escape. Its output can reuse the dead projection buffers.
    int gate = 0;
    if (ffn) {
        auto * mid = nodes[2];
        if (!ggml_can_fuse_subgraph(graph, index, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT },
                                    { index + 3 }) ||
            !dense(mid, 19968) || ggml_get_glu_op(mid) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(mid, 1)) {
            return 0;
        }
        gate = mid->src[0] == first ? 0 : 1;
        if (mid->src[0] != nodes[gate] || mid->src[1] != nodes[1 - gate]) {
            return 0;
        }
    }

    ggml_sycl_q4_bindings bindings{ dev, {} };
    auto *                input = bindings.bind_compute(a);
    if (!input) {
        return 0;
    }
    const void * w[4]{};
    float *      out[4]{};
    ggml_sycl_fusion_operand reads[5] = { { a, input, false } }, writes[4]{};
    const int matrices = ffn ? 3 : count;
    for (int j = 0; j < matrices; ++j) {
        const bool down   = ffn && j == 2;
        auto *     dst    = nodes[down ? 3 : j];
        auto *     weight = dst->src[0];
        const int  rows   = down ? 6656 : ffn ? 19968 : j == 0 || j == 3 ? 4096 : 256;
        if (dst->op != GGML_OP_MUL_MAT || dst->src[1] != (down ? nodes[2] : a) || !dense(dst, rows) ||
            ggml_sycl_mul_mat_has_scale(dst) || ggml_get_op_params_i32(dst, 0) != GGML_PREC_UNDEFINED || !weight ||
            weight->type != GGML_TYPE_Q4_K || weight->ne[0] != (down ? 19968 : k) || weight->ne[1] != rows ||
            ggml_nrows(weight) != rows || !std::strstr(weight->name, ffn ? ".ffn_" : ".attn_")) {
            return 0;
        }
        w[j]   = bindings.bind_weight(weight);
        out[j] = bindings.bind_compute(dst);
        if (!w[j] || !out[j] || ((uintptr_t(w[j]) | uintptr_t(out[j])) & 63)) {
            return 0;
        }
        reads[j + 1] = { weight, w[j], false };
        writes[j]    = { dst, out[j], false };
    }
    if (ggml_sycl_fusion_alias_check(writes, ffn ? 2 : count, reads, matrices + 1).verdict !=
            GGML_SYCL_FUSION_ALIAS_SAFE ||
        (ffn &&
         ggml_sycl_fusion_alias_check(writes + 2, 1, reads + 1, matrices).verdict != GGML_SYCL_FUSION_ALIAS_SAFE)) {
        return 0;
    }

    // Source 1 holds the shared cast. Source 0 is either eight K/V leaves
    // or the half input to down. Joint reads and writes these concurrently.
    const size_t norm_bytes = 512 * k * sizeof(sycl::half);
    const size_t side_bytes = ffn ? 512 * 19968 * sizeof(sycl::half) : 8 * 512 * 256 * sizeof(float);
    auto         cast       = ggml_get_to_fp16_sycl(a->type, first);
    if (!cast || ggml_sycl::unified_cache_get_planned_dequant_f16_buffer_bytes(dev, true) < norm_bytes ||
        ggml_sycl::unified_cache_get_planned_dequant_f16_buffer_bytes(dev, false) < side_bytes) {
        return 0;
    }
    auto * half = static_cast<sycl::half *>(
        ggml_sycl_dequant_f16_scratch(ctx.dequant_f16_src1_scratch, dev, *q, first->src[0], norm_bytes, true));
    void * side =
        ggml_sycl_dequant_f16_scratch(ctx.dequant_f16_src0_scratch, dev, *q, first->src[0], side_bytes, false);
    if (!half || !side || ((uintptr_t(half) | uintptr_t(side)) & 63) ||
        (uintptr_t(side) < uintptr_t(half) + norm_bytes && uintptr_t(half) < uintptr_t(side) + side_bytes)) {
        return 0;
    }

    split_merge_drain();
    cast(input, half, 512 * k, q);
    sycl::event done;
    if (ffn) {
        glimmer_joint_swiglu(q, w[gate], w[1 - gate], half, out[gate], out[1 - gate], side);
        done = glimmer_project(*q, w[2], side, out[2], 19968, 6656);
    } else {
        for (int j = 0; j < count; ++j) {
            done = j == 1 || j == 2 ? glimmer_project_kv(*q, w[j], half, side, out[j]) :
                                      glimmer_project(*q, w[j], half, out[j], k, 4096);
        }
    }
    ggml_sycl::retain_handles_until_event(std::move(bindings.owners), std::move(done));
    return count;
}

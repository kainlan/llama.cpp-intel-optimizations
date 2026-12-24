// Included inside ggml-sycl.cpp by the isolated G31 overlay only.
#pragma once

#include "experiment.hpp"
#include "norm-plan.hpp"
#include "switches.hpp"

// One planned projection group: every decline check, the bindings and both scratch buffers, with nothing
// submitted. glimmer_prompt runs it after a cast of its F32 input. glimmer_prompt_norm runs it on a half
// buffer the fused norm kernel just wrote.
struct glimmer_group {
    int                   count      = 0;
    bool                  ffn        = false;
    int                   gate       = 0;
    to_fp16_sycl_t        cast       = nullptr;
    float *               input      = nullptr;  // the F32 activation, bound only when the group casts it
    const void *          w[4]       = {};
    float *               out[4]     = {};
    sycl::half *          half       = nullptr;
    void *                side       = nullptr;
    size_t                norm_bytes = 0;
    size_t                side_bytes = 0;
    ggml_sycl_q4_bindings bindings{ 0, {} };
};

// `norm_a` is the activation node a fused norm produces: the group must read exactly it, and it is never
// bound or cast because the half copy is written by the norm kernel.
static bool glimmer_group_plan(ggml_backend_sycl_context &                     ctx,
                               ggml_cgraph *                                   graph,
                               int                                             index,
                               const std::unordered_set<const ggml_tensor *> & fused,
                               const ggml_tensor *                             norm_a,
                               glimmer_group &                                 g) {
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
    if ((!ffn && first->ne[0] != 4096) || !dense(a, k) || !first->src[0] || first->src[0]->type != GGML_TYPE_Q4_K ||
        (norm_a && a != norm_a)) {
        return false;
    }

    auto *       q     = ctx.stream();
    const char * guard = std::getenv("GLIMMER_R0NK");
    if (!guard || std::strcmp(guard, "guarded") || !q->is_in_order() || !ggml_sycl_q4_g31(*q) ||
        q->get_backend() != sycl::backend::ext_oneapi_level_zero ||
        q->get_device().get_info<sycl::info::device::name>().find("B70") == std::string::npos ||
        q->get_device().get_info<sycl::info::device::driver_version>() != "1.18.40734+11" ||
        !ggml_sycl_onednn_deterministic_enabled()) {
        return false;
    }

    const int left  = graph->n_nodes - index;
    int       count = ffn ? 4 : 3;
    if (count == 3 && left >= 4 && nodes[3] && nodes[3]->op == GGML_OP_MUL_MAT && nodes[3]->src[1] == a &&
        nodes[3]->ne[0] == 4096) {
        ++count;
    }
    if (left < count || !ggml_sycl_fusion_chain_accessible_on_device(graph, index, count, dev)) {
        return false;
    }
    for (int j = 0; j < count; ++j) {
        if (!nodes[j] || fused.count(nodes[j]) || ggml_sycl_is_noop(nodes[j])) {
            return false;
        }
    }

    // Only down may escape. Its output can reuse the dead projection buffers.
    int gate = 0;
    if (ffn) {
        auto * mid = nodes[2];
        if (!ggml_can_fuse_subgraph(graph, index, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT },
                                    { index + 3 }) ||
            !dense(mid, 19968) || ggml_get_glu_op(mid) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(mid, 1)) {
            return false;
        }
        gate = mid->src[0] == first ? 0 : 1;
        if (mid->src[0] != nodes[gate] || mid->src[1] != nodes[1 - gate]) {
            return false;
        }
    }

    g.bindings.device = dev;
    float * input     = nullptr;
    if (!norm_a) {
        input = g.bindings.bind_compute(a);
        if (!input) {
            return false;
        }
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
            return false;
        }
        w[j]   = g.bindings.bind_weight(weight);
        out[j] = g.bindings.bind_compute(dst);
        if (!w[j] || !out[j] || ((uintptr_t(w[j]) | uintptr_t(out[j])) & 63)) {
            return false;
        }
        reads[j + 1] = { weight, w[j], false };
        writes[j]    = { dst, out[j], false };
    }
    // Without the cast nothing reads the F32 activation: the group reads the half copy instead.
    const ggml_sycl_fusion_operand * r0 = norm_a ? reads + 1 : reads;
    const int                        rn = norm_a ? matrices : matrices + 1;
    if (ggml_sycl_fusion_alias_check(writes, ffn ? 2 : count, r0, rn).verdict != GGML_SYCL_FUSION_ALIAS_SAFE ||
        (ffn &&
         ggml_sycl_fusion_alias_check(writes + 2, 1, reads + 1, matrices).verdict != GGML_SYCL_FUSION_ALIAS_SAFE)) {
        return false;
    }

    // Source 1 holds the shared cast. Source 0 is either eight K/V leaves
    // or the half input to down. Joint reads and writes these concurrently.
    const size_t norm_bytes = 512 * k * sizeof(sycl::half);
    const size_t side_bytes = ffn ? 512 * 19968 * sizeof(sycl::half) : 8 * 512 * 256 * sizeof(float);
    auto         cast       = ggml_get_to_fp16_sycl(a->type, first);
    if (!cast || ggml_sycl::unified_cache_get_planned_dequant_f16_buffer_bytes(dev, true) < norm_bytes ||
        ggml_sycl::unified_cache_get_planned_dequant_f16_buffer_bytes(dev, false) < side_bytes) {
        return false;
    }
    auto * half = static_cast<sycl::half *>(
        ggml_sycl_dequant_f16_scratch(ctx.dequant_f16_src1_scratch, dev, *q, first->src[0], norm_bytes, true));
    void * side =
        ggml_sycl_dequant_f16_scratch(ctx.dequant_f16_src0_scratch, dev, *q, first->src[0], side_bytes, false);
    if (!half || !side || ((uintptr_t(half) | uintptr_t(side)) & 63) ||
        (uintptr_t(side) < uintptr_t(half) + norm_bytes && uintptr_t(half) < uintptr_t(side) + side_bytes)) {
        return false;
    }
    // The projections write their outputs while the half copy and the side buffer are still being read.
    for (int j = 0; j < matrices; ++j) {
        const uintptr_t lo = uintptr_t(out[j]), hi = lo + ggml_nbytes(writes[j].t);
        for (const auto & s : {
                 std::pair<uintptr_t, size_t>{ uintptr_t(half), norm_bytes },
                 std::pair<uintptr_t, size_t>{ uintptr_t(side), side_bytes }
        }) {
            if (lo < s.first + s.second && s.first < hi) {
                return false;
            }
        }
    }

    g.count      = count;
    g.ffn        = ffn;
    g.gate       = gate;
    g.cast       = cast;
    g.input      = input;
    g.half       = half;
    g.side       = side;
    g.norm_bytes = norm_bytes;
    g.side_bytes = side_bytes;
    for (int j = 0; j < 4; ++j) {
        g.w[j]   = w[j];
        g.out[j] = out[j];
    }
    return true;
}

// GLIMMER_QHINT=1 (or GLIMMER_BEST=1): the q shape (Q and the attention gate, k 6656, n 4096) runs the 6-panel
// weight hint instead of the control. Same operands, one launch each, same logical counters; bits equal in the
// replay (README, p1vl). Needs a library built with GLIMMER_HINTS: without one the hook stays off and says so,
// and its QHINT counter stays zero for the checker.
static bool glimmer_qhint_enabled() {
    static const bool on = [] {
        const bool asked = glimmer_switch_on("GLIMMER_QHINT");
        if (asked && !glimmer_hints_built()) {
            GGML_LOG_WARN("GLIMMER_QHINT: libexperiment.so lacks GLIMMER_HINTS, the Q hint stays off\n");
        }
        return asked && glimmer_hints_built();
    }();
    return on;
}

// Submits the planned group and hands its bindings to the last event. `cast_input` is false when the half
// copy is already written. Returns the last event; the caller adds any further owners to it.
static sycl::event glimmer_group_run(ggml_backend_sycl_context & ctx, glimmer_group & g, bool cast_input) {
    auto *        q = ctx.stream();
    constexpr int k = 6656;
    if (cast_input) {
        g.cast(g.input, g.half, 512 * k, q);
    }
    sycl::event done;
    if (g.ffn) {
        glimmer_joint_swiglu(q, g.w[g.gate], g.w[1 - g.gate], g.half, g.out[g.gate], g.out[1 - g.gate], g.side);
        done = glimmer_project(*q, g.w[2], g.side, g.out[2], 19968, 6656);
    } else {
        const bool hint = glimmer_qhint_enabled();
        for (int j = 0; j < g.count; ++j) {
            if (j == 1 || j == 2) {
                done = glimmer_project_kv(*q, g.w[j], g.half, g.side, g.out[j]);
            } else if (hint) {
                done = glimmer_project_hint(*q, 6, false, nullptr, g.w[j], g.half, nullptr, g.out[j], nullptr, k, 4096);
            } else {
                done = glimmer_project(*q, g.w[j], g.half, g.out[j], k, 4096);
            }
        }
    }
    return done;
}

static int glimmer_prompt(ggml_backend_sycl_context &                     ctx,
                          ggml_cgraph *                                   graph,
                          int                                             index,
                          const std::unordered_set<const ggml_tensor *> & fused) {
    glimmer_group g;
    if (!glimmer_group_plan(ctx, graph, index, fused, nullptr, g)) {
        return 0;
    }
    split_merge_drain();
    auto done = glimmer_group_run(ctx, g, true);
    ggml_sycl::retain_handles_until_event(std::move(g.bindings.owners), std::move(done));
    return g.count;
}

// RMS_NORM, MUL, ADD, RMS_NORM, MUL at `index`, then a Glimmer group: one kernel writes the residual r
// (F32, kept for the next layer) and the half copy the group reads, so the two F32 activations in between
// and the separate cast never exist. Returns the nodes consumed, or 0 with nothing submitted. The caller
// holds the same eager, no-observer guard as for glimmer_prompt.
static int glimmer_prompt_norm(ggml_backend_sycl_context &                     ctx,
                               ggml_cgraph *                                   graph,
                               int                                             index,
                               const std::unordered_set<const ggml_tensor *> & fused) {
    constexpr int chain = 5;
    if (index < 0 || graph->n_nodes - index <= chain) {
        return 0;
    }
    auto ** n = graph->nodes + index;
    for (int j = 0; j < chain; ++j) {
        if (!n[j] || fused.count(n[j]) || ggml_sycl_is_noop(n[j])) {
            return 0;
        }
    }
    const ggml_op ops[chain] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    for (int j = 0; j < chain; ++j) {
        if (n[j]->op != ops[j]) {
            return 0;
        }
    }
    if (!ggml_can_fuse_subgraph(graph, index, { ops[0], ops[1], ops[2], ops[3], ops[4] }, { index + 2, index + 4 }) ||
        n[3]->src[0] != n[2] || n[1]->src[0] != n[0] || n[4]->src[0] != n[3]) {
        return 0;
    }
    // Use counts alone do not identify the edges of a subgraph: each side input must come from outside.
    const auto other = [](const ggml_tensor * node, const ggml_tensor * parent) -> const ggml_tensor * {
        if ((node->src[0] == parent) == (node->src[1] == parent)) {
            return nullptr;
        }
        return node->src[node->src[0] == parent ? 1 : 0];
    };
    const ggml_tensor * x      = n[0]->src[0];
    const ggml_tensor * w_post = n[1]->src[1];
    const ggml_tensor * res    = other(n[2], n[1]);
    const ggml_tensor * w_pre  = n[4]->src[1];
    for (const auto * t : { x, w_post, res, w_pre }) {
        if (!t || t == n[0] || t == n[1] || t == n[2] || t == n[3] || t == n[4]) {
            return 0;
        }
    }
    if (!ggml_sycl_fusion_chain_accessible_on_device(graph, index, chain, ctx.device)) {
        return 0;
    }

    glimmer_group g;
    if (!glimmer_group_plan(ctx, graph, index + chain, fused, n[4], g)) {
        return 0;
    }

    // Readers of each chain node among the chain, and of `a` among the group.
    glimmer_norm_facts f;
    f.chain = true;
    for (int j = 0; j < chain; ++j) {
        f.uses[j]   = ggml_node_get_use_count(graph, index + j);
        f.output[j] = (n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || n[j]->view_src;
        for (int m = j + 1; m < chain; ++m) {
            for (const auto * s : n[m]->src) {
                f.chain_uses[j] += s == n[j];
            }
        }
    }
    for (int m = chain; m < chain + g.count; ++m) {
        for (const auto * s : n[m]->src) {
            f.group_reads_of_a += s == n[4];
        }
    }
    f.group_ok = true;

    ggml_sycl_q4_bindings nb{ ctx.device, {} };
    const float *         xp       = nb.bind_compute(x);
    const float *         rp       = nb.bind_compute(res);
    float *               out      = nb.bind_compute(n[2]);
    const float *         wpo      = static_cast<const float *>(nb.bind_weight(w_post));
    const float *         wpr      = static_cast<const float *>(nb.bind_weight(w_pre));
    const auto            describe = [](const ggml_tensor * t, const void * p) {
        glimmer_norm_tensor d;
        d.f32        = t->type == GGML_TYPE_F32;
        d.view       = t->view_src != nullptr;
        d.contiguous = ggml_is_contiguous(t);
        d.ne0        = t->ne[0];
        d.ne1        = t->ne[1];
        d.rows       = ggml_nrows(t);
        d.lo         = uint64_t(uintptr_t(p));
        d.bytes      = ggml_nbytes(t);
        return d;
    };
    f.x          = describe(x, xp);
    f.w_post     = describe(w_post, wpo);
    f.res        = describe(res, rp);
    f.r          = describe(n[2], out);
    f.w_pre      = describe(w_pre, wpr);
    f.a          = describe(n[4], nullptr);
    f.eps_post   = ggml_get_op_params_f32(n[0], 0);
    f.eps_pre    = ggml_get_op_params_f32(n[3], 0);
    f.half_lo    = uint64_t(uintptr_t(g.half));
    f.half_bytes = g.norm_bytes;
    f.side_lo    = uint64_t(uintptr_t(g.side));
    f.side_bytes = g.side_bytes;

    const auto plan = glimmer_norm_decide(f);
    if (plan.reason != GLIMMER_NORM_OK || !xp || !rp || !out || !wpo || !wpr) {
        return 0;
    }
    // The graph's own alias rule, over the one tensor the kernel writes.
    const ggml_sycl_fusion_operand writes[] = {
        { n[2], out, true }
    };
    const ggml_sycl_fusion_operand reads[] = {
        { x,      xp,  true  },
        { res,    rp,  true  },
        { w_post, wpo, false },
        { w_pre,  wpr, false }
    };
    if (ggml_sycl_fusion_alias_check(writes, 1, reads, 4).verdict != GGML_SYCL_FUSION_ALIAS_SAFE) {
        return 0;
    }

    auto * q = ctx.stream();
    split_merge_drain();
    glimmer_norm(*q, xp, wpo, rp, wpr, out, g.half, plan.eps_post, plan.eps_pre);
    auto done = glimmer_group_run(ctx, g, false);
    ggml_sycl::retain_handles_until_event(std::move(nb.owners), done);
    ggml_sycl::retain_handles_until_event(std::move(g.bindings.owners), std::move(done));
    return chain + g.count;
}

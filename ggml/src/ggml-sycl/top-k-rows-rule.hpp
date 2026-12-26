#ifndef GGML_SYCL_TOP_K_ROWS_RULE_HPP
#define GGML_SYCL_TOP_K_ROWS_RULE_HPP

// The internal op "ggml_internal_top_k_rows" (src/models/qwen4exp.cpp builds it, ggml-cpu/ops.cpp
// ggml_compute_forward_top_k_rows is the reference): which of its nodes the SYCL kernel implements, and what that
// kernel writes.
//
// Pure ggml on purpose -- no SYCL, no backend header -- so tests/test-sycl-top-k-rows runs the SAME predicate and the
// SAME per-entry rule the kernel runs, on a host, against the CPU op.
//
//   picks = top_k[:, i] sorted ascending (top_k's order is unspecified)
//   entry e < n_top*n_blk:  p = picks[e / n_blk], live when 0 <= p < n_pick and score[p, i] > -inf;
//                           the cell is blocks[e % n_blk, p]
//   the next n_extra:       extra[:, i]
//   the rest:               padding
// A dead pick, a cell outside [0, n_kv) and the padding are -1. An I32 dst holds the cell, an F16 dst holds 0 for a
// listed cell and -inf for -1.
//
// The kernel takes one group per row (n_group == 1, a list per query row) and at most TOP_K_ROWS_MAX_ROWS rows: the
// graph builds the list form only for decode steps.

#include "ggml-impl.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ggml_sycl_top_k_rows {

constexpr int64_t TOP_K_ROWS_MAX_ROWS = 4;

// -inf as an F16 cell pattern
constexpr uint16_t TOP_K_ROWS_NINF_F16 = 0xFC00;

// The stride of `t` along `dim` in elements of its own type; the predicate admits only whole-element strides.
inline int64_t elem_stride(const ggml_tensor * t, int dim) {
    return (int64_t) (t->nb[dim] / ggml_type_size(t->type));
}

inline bool strides_whole(const ggml_tensor * t, int n_dims) {
    const size_t ts = ggml_type_size(t->type);
    for (int d = 0; d < n_dims; ++d) {
        if (t->nb[d] % ts != 0) {
            return false;
        }
    }
    return true;
}

// top_k  [n_top, ne1, ne2, ne3]       i32
// score  [n_pick, ne1, ne2, ne3]      f32
// blocks [n_blk, n_pick]              i32
// extra  [n_extra, ne1, ne2, ne3]     i32
// dst    [n_res, ne1, ne2, ne3]       i32 or f16
// It reads types, shapes, strides and op_params, never data: llama's fused-op resolver asks the capability query about
// a node that has no storage yet.
inline bool op_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr || std::strcmp(id, "ggml_internal_top_k_rows") != 0) {
        return false;
    }
    if (ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 0) <= 0 ||
        ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1) != 1) {
        return false;
    }

    const ggml_tensor * top_k  = op->src[0];
    const ggml_tensor * score  = op->src[1];
    const ggml_tensor * blocks = op->src[2];
    const ggml_tensor * extra  = op->src[3];
    if (top_k == nullptr || score == nullptr || blocks == nullptr || extra == nullptr) {
        return false;
    }
    if ((op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16) || top_k->type != GGML_TYPE_I32 ||
        score->type != GGML_TYPE_F32 || blocks->type != GGML_TYPE_I32 || extra->type != GGML_TYPE_I32) {
        return false;
    }
    if (ggml_nrows(op) > TOP_K_ROWS_MAX_ROWS) {
        return false;
    }

    // a row is one run of entries, and every other stride is walked in whole elements
    if (op->nb[0] != ggml_type_size(op->type) || !strides_whole(op, GGML_MAX_DIMS) ||
        !strides_whole(top_k, GGML_MAX_DIMS) || !strides_whole(score, GGML_MAX_DIMS) || !strides_whole(blocks, 2) ||
        !strides_whole(extra, GGML_MAX_DIMS)) {
        return false;
    }

    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (op->ne[d] != top_k->ne[d] || score->ne[d] != top_k->ne[d] || extra->ne[d] != top_k->ne[d]) {
            return false;
        }
    }
    // blocks is read through its first two dims, and a pick indexes both blocks and score
    return blocks->ne[2] == 1 && blocks->ne[3] == 1 && score->ne[0] == blocks->ne[1];
}

// The kernel's arguments. Every stride is in ELEMENTS of its operand.
struct top_k_rows_args {
    const int32_t * top_k;
    const float *   score;
    const int32_t * blocks;
    const int32_t * extra;
    void *          dst;
    bool            f16;  // dst is F16, else I32
    int64_t         n_kv, n_res, ne1, ne2, ne3;
    int64_t         n_top, n_pick, n_blk, n_extra;
    int64_t         sk0, sk1, sk2, sk3;
    int64_t         ss0, ss1, ss2, ss3;
    int64_t         sb0, sb1;
    int64_t         se0, se1, se2, se3;
    int64_t         sd1, sd2, sd3;
};

// The dimensions and strides of an admitted node; the five pointers are the caller's to fill.
inline top_k_rows_args top_k_rows_shape(const ggml_tensor * op) {
    const ggml_tensor * top_k  = op->src[0];
    const ggml_tensor * score  = op->src[1];
    const ggml_tensor * blocks = op->src[2];
    const ggml_tensor * extra  = op->src[3];

    top_k_rows_args a = {};
    a.f16             = op->type == GGML_TYPE_F16;
    a.n_kv            = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 0);
    a.n_res           = op->ne[0];
    a.ne1             = op->ne[1];
    a.ne2             = op->ne[2];
    a.ne3             = op->ne[3];
    a.n_top           = top_k->ne[0];
    a.n_pick          = blocks->ne[1];
    a.n_blk           = blocks->ne[0];
    a.n_extra         = extra->ne[0];
    a.sk0             = elem_stride(top_k, 0);
    a.sk1             = elem_stride(top_k, 1);
    a.sk2             = elem_stride(top_k, 2);
    a.sk3             = elem_stride(top_k, 3);
    a.ss0             = elem_stride(score, 0);
    a.ss1             = elem_stride(score, 1);
    a.ss2             = elem_stride(score, 2);
    a.ss3             = elem_stride(score, 3);
    a.sb0             = elem_stride(blocks, 0);
    a.sb1             = elem_stride(blocks, 1);
    a.se0             = elem_stride(extra, 0);
    a.se1             = elem_stride(extra, 1);
    a.se2             = elem_stride(extra, 2);
    a.se3             = elem_stride(extra, 3);
    a.sd1             = elem_stride(op, 1);
    a.sd2             = elem_stride(op, 2);
    a.sd3             = elem_stride(op, 3);
    return a;
}

// The entries of one row past the picks' blocks: its extra cells, then padding.
inline int64_t top_k_rows_tail(const top_k_rows_args & a) {
    const int64_t n_tail = a.n_res - a.n_top * a.n_blk;
    return n_tail > 0 ? n_tail : 0;
}

// score > -inf without floating point, so no fp-model of the device compiler can fold it: false for -inf and NaN.
inline bool top_k_rows_score_live(const float * s) {
    uint32_t u = 0;
    std::memcpy(&u, s, sizeof(u));
    return u != 0xFF800000u && (u & 0x7FFFFFFFu) <= 0x7F800000u;
}

inline void top_k_rows_put(const top_k_rows_args & a, int64_t row_offset, int64_t e, int32_t c) {
    if (c < 0 || c >= a.n_kv) {
        c = -1;
    }
    if (a.f16) {
        static_cast<uint16_t *>(a.dst)[row_offset + e] = c >= 0 ? 0 : TOP_K_ROWS_NINF_F16;
    } else {
        static_cast<int32_t *>(a.dst)[row_offset + e] = c;
    }
}

// The coordinates of row ir.
struct top_k_rows_row {
    int64_t i1;
    int64_t i2;
    int64_t i3;
};

inline top_k_rows_row top_k_rows_row_at(const top_k_rows_args & a, int64_t ir) {
    return { ir % a.ne1, (ir / a.ne1) % a.ne2, ir / (a.ne1 * a.ne2) };
}

inline int32_t top_k_rows_pick(const top_k_rows_args & a, const top_k_rows_row & r, int64_t w) {
    return a.top_k[w * a.sk0 + r.i1 * a.sk1 + r.i2 * a.sk2 + r.i3 * a.sk3];
}

// Whether pick j (value q) lands before pick w (value p) in the ascending order. Equal picks, which have equal blocks,
// keep their index order. The rank of pick w is the number of picks before it.
inline bool top_k_rows_before(int32_t q, int64_t j, int32_t p, int64_t w) {
    return q < p || (q == p && j < w);
}

// Writes cell k of the block of pick w (value p), whose rank is `rank`. Over all w and k these and the tail entries
// write each of a row's n_res entries once.
inline void top_k_rows_put_cell(const top_k_rows_args & a,
                                const top_k_rows_row &  r,
                                int32_t                 p,
                                int64_t                 rank,
                                int64_t                 k) {
    const int64_t e = rank * a.n_blk + k;
    if (e >= a.n_res) {
        return;
    }
    const bool live = p >= 0 && p < a.n_pick &&
                      top_k_rows_score_live(a.score + p * a.ss0 + r.i1 * a.ss1 + r.i2 * a.ss2 + r.i3 * a.ss3);
    top_k_rows_put(a, r.i1 * a.sd1 + r.i2 * a.sd2 + r.i3 * a.sd3, e, live ? a.blocks[k * a.sb0 + p * a.sb1] : -1);
}

// Writes entry t past the picks' blocks.
inline void top_k_rows_put_tail(const top_k_rows_args & a, const top_k_rows_row & r, int64_t t) {
    const int32_t c = t < a.n_extra ? a.extra[t * a.se0 + r.i1 * a.se1 + r.i2 * a.se2 + r.i3 * a.se3] : -1;
    top_k_rows_put(a, r.i1 * a.sd1 + r.i2 * a.sd2 + r.i3 * a.sd3, a.n_top * a.n_blk + t, c);
}

}  // namespace ggml_sycl_top_k_rows

#endif  // GGML_SYCL_TOP_K_ROWS_RULE_HPP

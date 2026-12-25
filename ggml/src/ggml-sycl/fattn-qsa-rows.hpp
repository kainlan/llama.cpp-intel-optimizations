//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// FLASH_ATTN_EXT over a K/V row list (ggml_flash_attn_ext_rows, src[5]) for the few query rows of a decode step: the
// kernel reads only the listed cells. This header holds the host half, the plan: whether an op is accepted, and how the
// kernel divides it. The dispatcher and the host test both call it. It includes no SYCL header.
#ifndef GGML_SYCL_FATTN_QSA_ROWS_HPP
#define GGML_SYCL_FATTN_QSA_ROWS_HPP

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ggml_sycl {
namespace qsa_rows {

constexpr int     SUBGROUP            = 16;
constexpr int     TILE                = SUBGROUP;  // listed cells scored at once, one per lane
constexpr int     K_PAD               = 8;         // elements padding each K row in SLM
constexpr int     MAX_QUERY_ROWS      = 4;
constexpr int     MAX_GROUP           = 16;        // query heads per KV head: one subgroup each
constexpr int64_t MIN_TILES_PER_SPLIT = 32;        // shorter lists are not split, so need no merge
constexpr int64_t MAX_SPLITS          = 64;

enum class reason {
    ACCEPT,
    NO_ROW_LIST,
    QUERY_ROWS,
    TYPE,
    HEAD_DIM,
    HEADS,
    SHAPE,
    LAYOUT,
    SINKS,
    BIAS,
    ALIBI,
    SOFTCAP,
    PAGED,
};

inline const char * reason_name(reason r) {
    // clang-format off
    switch (r) {
        case reason::ACCEPT:      return "accept";
        case reason::NO_ROW_LIST: return "no row list";
        case reason::QUERY_ROWS:  return "more than 4 query rows";
        case reason::TYPE:        return "operand type";
        case reason::HEAD_DIM:    return "head dimension";
        case reason::HEADS:       return "head counts";
        case reason::SHAPE:       return "operand shape";
        case reason::LAYOUT:      return "operand layout";
        case reason::SINKS:       return "attention sinks";
        case reason::BIAS:        return "attention bias";
        case reason::ALIBI:       return "ALiBi max_bias";
        case reason::SOFTCAP:     return "logit softcap";
        case reason::PAGED:       return "paged layout";
    }
    // clang-format on
    return "?";
}

struct plan {
    reason  why             = reason::NO_ROW_LIST;
    bool    accepted        = false;
    int     head_dim        = 0;
    int     n_head          = 0;
    int     n_head_kv       = 0;
    int     group           = 0;  // query heads per KV head
    int     n_batch         = 0;  // query rows of one stream
    int     n_stream        = 0;
    int     n_query_rows    = 0;  // n_batch * n_stream
    int64_t n_cells         = 0;  // row list length
    int64_t n_tiles         = 0;
    int64_t tiles_per_split = 0;
    int     n_splits        = 1;
    int64_t n_work_groups   = 0;
    size_t  slm_bytes       = 0;
    size_t  partial_floats  = 0;  // scratch for the merge, 0 when n_splits == 1
};

inline plan decline(reason why) {
    plan p;
    p.why = why;
    return p;
}

// The device kernels that run an accepted plan. SG16 is the control. The others are ESIMD: a thread runs the online
// softmax of its own part of the list and a work-group merges its parts in SLM.
enum class variant {
    SG16,      // a work-group per (query row, K/V head, split), a subgroup per query head, K and V staged in SLM
    P32,       // 32 threads per (query row, head)
    P32_PF,    // P32 that also prefetches K and V PREFETCH_CELLS entries ahead
    P64_PF,    // 64 threads per (query row, head)
    H2_PF,     // P32_PF with two query heads of one K/V head per thread, which share K and V
    L1_SHARE,  // a work-group per (query row, K/V head, split): the query heads of one part read the same cells
};
constexpr int     VARIANT_COUNT   = 6;
constexpr variant DEFAULT_VARIANT = variant::P32_PF;  // the one the dispatcher launches

constexpr int PREFETCH_CELLS = 8;                     // list entries
constexpr int SHARE_THREADS  = 32;  // threads of an L1_SHARE work-group, rounded down to a multiple of the group
constexpr int SHARE_SPLITS   = 8;   // parts of the list of an L1_SHARE work-group each

inline const char * variant_name(variant v) {
    // clang-format off
    switch (v) {
        case variant::SG16:     return "sg16";
        case variant::P32:      return "p32";
        case variant::P32_PF:   return "p32-pf8";
        case variant::P64_PF:   return "p64-pf8";
        case variant::H2_PF:    return "h2-pf8";
        case variant::L1_SHARE: return "l1-share";
    }
    // clang-format on
    return "?";
}

// Parts of the list whose results the merge kernel combines; 1 means no merge kernel.
inline int variant_splits(const plan & p, variant v) {
    if (v == variant::SG16) {
        return p.n_splits;
    }
    return v == variant::L1_SHARE ? SHARE_SPLITS : 1;
}

// Floats of scratch the launch of a variant needs: per (query row, head, split), head_dim weighted sums, max and sum.
inline size_t variant_partial_floats(const plan & p, variant v) {
    const int splits = variant_splits(p, v);
    return splits > 1 ? (size_t) p.n_query_rows * p.n_head * splits * (p.head_dim + 2) : 0;
}

// Reads tensor headers only, never data.
inline plan make_plan(const ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (!q || !k || !v || !mask || !kv_rows) {
        return decline(reason::NO_ROW_LIST);
    }
    if (dst->src[4]) {
        return decline(reason::SINKS);
    }
    for (int i = 6; i < 9; ++i) {
        if (dst->src[i]) {
            return decline(reason::BIAS);
        }
    }
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    std::memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return decline(reason::ALIBI);
    }
    if (softcap != 0.0f) {
        return decline(reason::SOFTCAP);
    }
    if (dst->op_params[5] != 0) {
        return decline(reason::PAGED);
    }
    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) || k->type != GGML_TYPE_F16 ||
        v->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 || kv_rows->type != GGML_TYPE_I32 ||
        dst->type != GGML_TYPE_F32) {
        return decline(reason::TYPE);
    }

    const int64_t dim = q->ne[0];
    if ((dim != 64 && dim != 128 && dim != 256) || k->ne[0] != dim || v->ne[0] != dim) {
        return decline(reason::HEAD_DIM);
    }

    const int64_t n_batch   = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_stream  = q->ne[3];
    const int64_t n_head_kv = k->ne[2];
    if (n_batch * n_stream > MAX_QUERY_ROWS) {
        return decline(reason::QUERY_ROWS);
    }
    if (n_head_kv < 1 || n_head % n_head_kv != 0 || n_head / n_head_kv > MAX_GROUP || v->ne[2] != n_head_kv) {
        return decline(reason::HEADS);
    }

    const int64_t n_cells = kv_rows->ne[0];
    if (k->ne[3] != 1 || v->ne[3] != 1 || v->ne[1] != k->ne[1] || k->ne[1] > INT32_MAX || mask->ne[0] != n_cells ||
        mask->ne[1] != n_batch || (mask->ne[2] != 1 && mask->ne[2] != n_head) ||
        (mask->ne[3] != 1 && mask->ne[3] != n_stream) || kv_rows->ne[1] != n_stream || kv_rows->ne[2] != 1 ||
        kv_rows->ne[3] != 1 || dst->ne[0] != dim || dst->ne[1] != n_head || dst->ne[2] != n_batch ||
        dst->ne[3] != n_stream) {
        return decline(reason::SHAPE);
    }
    const size_t q_size = q->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(ggml_fp16_t);
    if (q->nb[0] != q_size || k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t) ||
        mask->nb[0] != sizeof(ggml_fp16_t) || kv_rows->nb[0] != sizeof(int32_t) || dst->nb[0] != sizeof(float) ||
        dst->nb[1] != dim * sizeof(float) || dst->nb[2] != dst->nb[1] * n_head || dst->nb[3] != dst->nb[2] * n_batch) {
        return decline(reason::LAYOUT);
    }

    plan p;
    p.why          = reason::ACCEPT;
    p.accepted     = true;
    p.head_dim     = (int) dim;
    p.n_head       = (int) n_head;
    p.n_head_kv    = (int) n_head_kv;
    p.group        = (int) (n_head / n_head_kv);
    p.n_batch      = (int) n_batch;
    p.n_stream     = (int) n_stream;
    p.n_query_rows = (int) (n_batch * n_stream);
    p.n_cells      = n_cells;
    p.n_tiles      = (n_cells + TILE - 1) / TILE;

    int64_t splits    = (p.n_tiles + MIN_TILES_PER_SPLIT - 1) / MIN_TILES_PER_SPLIT;
    splits            = splits < 1 ? 1 : (splits > MAX_SPLITS ? MAX_SPLITS : splits);
    p.tiles_per_split = (p.n_tiles + splits - 1) / splits;
    if (p.tiles_per_split > 0) {
        splits = (p.n_tiles + p.tiles_per_split - 1) / p.tiles_per_split;
    }
    p.n_splits      = (int) splits;
    p.n_work_groups = (int64_t) p.n_query_rows * n_head_kv * splits;

    // queries as float, one tile of K (padded) and V, and the tile's cell numbers
    p.slm_bytes = p.group * dim * sizeof(float) + TILE * (dim + K_PAD) * sizeof(ggml_fp16_t) +
                  TILE * dim * sizeof(ggml_fp16_t) + TILE * sizeof(int32_t);
    // per (query row, head, split): head_dim weighted sums, then max and weight sum
    p.partial_floats = splits > 1 ? (size_t) p.n_query_rows * n_head * splits * (dim + 2) : 0;
    return p;
}

}  // namespace qsa_rows
}  // namespace ggml_sycl

#endif  // GGML_SYCL_FATTN_QSA_ROWS_HPP

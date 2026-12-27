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

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ggml_sycl {
namespace qsa_rows {

constexpr int MAX_QUERY_ROWS = 4;
constexpr int MAX_GROUP      = 16;  // query heads per KV head, the widest group the device test runs
constexpr int THREADS        = 32;  // threads of a work-group, each over its own part of the list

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
    reason  why           = reason::NO_ROW_LIST;
    bool    accepted      = false;
    bool    kv_nvfp4      = false;  // K and V are both NVFP4; else both F16
    int     head_dim      = 0;
    int     n_head        = 0;
    int     n_head_kv     = 0;
    int     group         = 0;  // query heads per KV head
    int     n_batch       = 0;  // query rows of one stream
    int     n_stream      = 0;
    int     n_query_rows  = 0;  // n_batch * n_stream
    int64_t n_cells       = 0;  // row list length
    int64_t n_work_groups = 0;  // one per (query row, head)
};

inline plan decline(reason why) {
    plan p;
    p.why = why;
    return p;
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
    // one form for K and V: the kernel reads both through one row reader
    const bool kv_nvfp4 = k->type == GGML_TYPE_NVFP4;
    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) || (k->type != GGML_TYPE_F16 && !kv_nvfp4) ||
        v->type != k->type || mask->type != GGML_TYPE_F16 || kv_rows->type != GGML_TYPE_I32 ||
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
    if (q->nb[0] != q_size || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type) ||
        mask->nb[0] != sizeof(ggml_fp16_t) || kv_rows->nb[0] != sizeof(int32_t) || dst->nb[0] != sizeof(float) ||
        dst->nb[1] != dim * sizeof(float) || dst->nb[2] != dst->nb[1] * n_head || dst->nb[3] != dst->nb[2] * n_batch) {
        return decline(reason::LAYOUT);
    }

    plan p;
    p.why           = reason::ACCEPT;
    p.accepted      = true;
    p.kv_nvfp4      = kv_nvfp4;
    p.head_dim      = (int) dim;
    p.n_head        = (int) n_head;
    p.n_head_kv     = (int) n_head_kv;
    p.group         = (int) (n_head / n_head_kv);
    p.n_batch       = (int) n_batch;
    p.n_stream      = (int) n_stream;
    p.n_query_rows  = (int) (n_batch * n_stream);
    p.n_cells       = n_cells;
    p.n_work_groups = (int64_t) p.n_query_rows * n_head;
    return p;
}

// K or V in host memory (a host KV buffer, or --no-kv-offload's CPU one): a card reads no host K/V, so supports_op
// keeps such a row-list op on the CPU. A view answers for the tensor it views.
inline bool kv_in_host_memory(const ggml_tensor * dst) {
    for (int i = 1; i <= 2; ++i) {
        const ggml_tensor * t = dst->src[i]->view_src != nullptr ? dst->src[i]->view_src : dst->src[i];
        if (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
            return true;
        }
    }
    return false;
}

}  // namespace qsa_rows
}  // namespace ggml_sycl

#endif  // GGML_SYCL_FATTN_QSA_ROWS_HPP

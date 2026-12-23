#pragma once

#include "ggml.h"

// Whether the packed graph copies the gathered keys to one dense tensor before slicing them. Bound to one 512-token
// micro-batch plus a boundary pool: a full-context regroup can be hundreds of MiB.
static inline bool qwen4_kpool_packs(const ggml_tensor * rows, int64_t kpool) {
    return ggml_is_matrix(rows) && kpool == 4 && rows->ne[0] == 128 && rows->ne[1] % kpool == 0 &&
           rows->ne[1] / kpool <= 129 && rows->type == GGML_TYPE_F32;
}

// The dense copy of the packed graph, for the probe that keeps the plain reduction (LLAMA_QWEN4_PACK_KPOOL=2): the
// graph re-plans like the packed one, nothing reads the copy, and the arithmetic is the plain one. nullptr where the
// packed graph would not copy.
static inline ggml_tensor * qwen4_kpool_probe_copy(ggml_context * ctx, ggml_tensor * rows, int64_t kpool) {
    return qwen4_kpool_packs(rows, kpool) ? ggml_cont_3d(ctx, rows, rows->ne[0], kpool, rows->ne[1] / kpool) : nullptr;
}

// Reduce consecutive groups of gathered raw keys, preserving the original left-to-right additions.
static inline ggml_tensor * qwen4_kpool_mean(ggml_context * ctx, ggml_tensor * rows, int64_t kpool, bool pack) {
    GGML_ASSERT(kpool > 0 && ggml_is_matrix(rows) && rows->ne[1] % kpool == 0);
    const int64_t width = rows->ne[0];
    const int64_t count = rows->ne[1] / kpool;
    // A reshape leaves each strided slice on the gather backend. Materializing before slicing
    // lets the scheduler transfer one dense source instead. Bound it to one 512-token
    // micro-batch plus a boundary pool: a full-context regroup can be hundreds of MiB.
    if (pack && qwen4_kpool_packs(rows, kpool)) {
        rows = ggml_cont_3d(ctx, rows, width, kpool, count);
    } else {
        rows = ggml_reshape_3d(ctx, rows, width, kpool, count);
    }
    ggml_tensor * sum = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, rows, width, count, rows->nb[2], i * rows->nb[1]);
        sum                 = sum ? ggml_add(ctx, sum, slice) : ggml_cont(ctx, slice);
    }
    return ggml_scale(ctx, sum, 1.0f / (float) kpool);
}

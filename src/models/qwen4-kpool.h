#pragma once

#include "ggml-backend.h"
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

// Whether the rows a gather reads sit in host memory: the buffer of the cache tensor the get_rows reads decides, as
// the placement of the attention does, not the environment, a layer number or a context size. A cache tensor without
// a buffer (a graph that is only measured) is not host data.
static inline bool qwen4_kpool_rows_on_host(const ggml_tensor * rows) {
    if (rows == nullptr || rows->op != GGML_OP_GET_ROWS || rows->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * cache = rows->src[0]->view_src ? rows->src[0]->view_src : rows->src[0];
    return cache->buffer != nullptr && ggml_backend_buffer_is_host(cache->buffer);
}

// The k-pool reduction of one layer: qwen4_kpool_mean, and with `cpu` set on a layer whose gathered rows are host data
// (LLAMA_QWEN4_KPOOL_CPU=1) the five ops of the reduction handed to `pin`, which places them on the CPU backend. The
// nodes are the same whether or not they are pinned and whatever the pool count, so the graph never re-plans. A layer
// whose rows are not host data gets the graph of `pack` alone. The pin wins over the packing: rows that are already
// on the CPU gain nothing from a dense copy on the device.
template <class Pin>
static inline ggml_tensor * qwen4_kpool_reduce(ggml_context * ctx,
                                               ggml_tensor *  rows,
                                               int64_t        kpool,
                                               bool           pack,
                                               bool           cpu,
                                               Pin &&         pin) {
    const bool    pinned = cpu && qwen4_kpool_rows_on_host(rows);
    ggml_tensor * mean   = qwen4_kpool_mean(ctx, rows, kpool, pack && !pinned);
    if (pinned) {
        // scale, the additions from the last to the first, then the cont of the first slice
        GGML_ASSERT(mean->op == GGML_OP_SCALE);
        pin(mean);
        ggml_tensor * t = mean->src[0];
        for (; t->op == GGML_OP_ADD; t = t->src[0]) {
            pin(t);
        }
        GGML_ASSERT(t->op == GGML_OP_CONT);
        pin(t);
    }
    return mean;
}

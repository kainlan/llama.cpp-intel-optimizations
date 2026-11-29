#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

#include "ggml.h"

// Environment facts for the native SYCL small-m (ne01 <= 16, ne11 == 1) F32 GEMV fast path.
struct ggml_sycl_mul_mat_f32_small_gemv_env {
    bool split           = false;
    bool has_weight      = false;
    bool tensor_parallel = false;
    bool recording       = false;
    bool on_device       = false;
    bool src0_aos        = false;
    bool src1_aos        = false;
    bool multi_plane     = false;
};

// Element strides and iteration bounds extracted from admitted F32 tensors.
struct ggml_sycl_f32_small_gemv_geom {
    int64_t ne00          = 0;
    int64_t ne01          = 0;
    int64_t ne12          = 0;
    int64_t ne13          = 0;
    int64_t sa1           = 0;
    int64_t sa2           = 0;
    int64_t sa3           = 0;
    int64_t sb2           = 0;
    int64_t sb3           = 0;
    int64_t sd2           = 0;
    int64_t sd3           = 0;
    int64_t total_outputs = 0;
};

inline bool ggml_sycl_f32_small_gemv_stride_elems(size_t nb_bytes, int64_t * out_elems) {
    if (nb_bytes % sizeof(float) != 0) {
        return false;
    }
    const size_t elems = nb_bytes / sizeof(float);
    if (elems > static_cast<size_t>(INT64_MAX)) {
        return false;
    }
    if (out_elems != nullptr) {
        *out_elems = static_cast<int64_t>(elems);
    }
    return true;
}

// Pure host-testable tensor/stride admissibility predicate for the native F32 small-m GEMV path.
// Admits F32 x F32 -> F32 with ne11 == 1, 1 <= ne01 <= 16, contiguous inner dimension,
// matching batch dims (ne02 == ne12, ne03 == ne13), float-aligned outer strides, and nd_range
// within 32-bit work-group bounds (total_outputs <= INT_MAX / 32).
inline bool ggml_sycl_mul_mat_f32_small_gemv_admits(const ggml_tensor *             src0,
                                                    const ggml_tensor *             src1,
                                                    const ggml_tensor *             dst,
                                                    ggml_sycl_f32_small_gemv_geom * geom_out = nullptr) {
    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne13 = src1->ne[3];

    if (ne01 < 1 || ne01 > 16) {
        return false;
    }
    if (ne00 < 1 || ne00 != ne10) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (ne02 < 1 || ne03 < 1 || ne02 != ne12 || ne03 != ne13) {
        return false;
    }
    if (dst->ne[0] != ne01 || dst->ne[1] != 1 || dst->ne[2] != ne12 || dst->ne[3] != ne13) {
        return false;
    }

    int64_t sa1 = 0, sa2 = 0, sa3 = 0;
    int64_t sb2 = 0, sb3 = 0;
    int64_t sd1 = 0, sd2 = 0, sd3 = 0;
    if (!ggml_sycl_f32_small_gemv_stride_elems(src0->nb[1], &sa1) ||
        !ggml_sycl_f32_small_gemv_stride_elems(src0->nb[2], &sa2) ||
        !ggml_sycl_f32_small_gemv_stride_elems(src0->nb[3], &sa3) ||
        !ggml_sycl_f32_small_gemv_stride_elems(src1->nb[2], &sb2) ||
        !ggml_sycl_f32_small_gemv_stride_elems(src1->nb[3], &sb3) ||
        !ggml_sycl_f32_small_gemv_stride_elems(dst->nb[1],  &sd1) ||
        !ggml_sycl_f32_small_gemv_stride_elems(dst->nb[2],  &sd2) ||
        !ggml_sycl_f32_small_gemv_stride_elems(dst->nb[3],  &sd3)) {
        return false;
    }
    (void) sd1;

    // Overflow-safe check: total_outputs = ne01 * ne12 * ne13 <= INT_MAX / 32
    constexpr int64_t max_outputs = static_cast<int64_t>(INT_MAX) / 32;
    if (ne12 > max_outputs / ne01) {
        return false;
    }
    const int64_t ne01_ne12 = ne01 * ne12;
    if (ne13 > max_outputs / ne01_ne12) {
        return false;
    }
    const int64_t total_outputs = ne01_ne12 * ne13;

    if (geom_out != nullptr) {
        geom_out->ne00          = ne00;
        geom_out->ne01          = ne01;
        geom_out->ne12          = ne12;
        geom_out->ne13          = ne13;
        geom_out->sa1           = sa1;
        geom_out->sa2           = sa2;
        geom_out->sa3           = sa3;
        geom_out->sb2           = sb2;
        geom_out->sb3           = sb3;
        geom_out->sd2           = sd2;
        geom_out->sd3           = sd3;
        geom_out->total_outputs = total_outputs;
    }
    return true;
}

// Environment admissibility: requires all 3 operands on device with AOS src0/src1 layout,
// single-device non-TP operands. Device-resident AOS F32 weights (including Task D1b's
// direct weight src1) are admitted and retained via terminal_retention_ticket + pin/unpin.
// Pure SYCL parallel_for is graph-recordable, so env.recording does not disqualify the route.
// Non-weight, non-recording multi-plane (ne12 * ne13 >= 2) F32 activation matmuls belong to
// f32_batched and its per-plane orchestrator fallback (do not hijack f32_batched decline).
inline bool ggml_sycl_mul_mat_f32_small_gemv_env_admits(const ggml_sycl_mul_mat_f32_small_gemv_env & env) {
    if (env.multi_plane && !env.has_weight && !env.recording) {
        return false;
    }
    return !env.split && !env.tensor_parallel && env.on_device && env.src0_aos && env.src1_aos;
}

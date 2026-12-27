#pragma once

#include "ggml-impl.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>

// What the SYCL PAD admits and what it reads. Kept apart from pad.cpp and free of SYCL, so a host test can run the
// kernel's own indexing against the CPU backend.

// F32 only and no wrap-around. The source's elements must lie contiguous along dimension 0; rows, planes and volumes
// may have gaps between them (a view of part of a block).
static inline bool ggml_sycl_pad_supported(const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    return ggml_get_op_params_i32(op, 8) == 0 && op->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 &&
           (src->nb[0] == sizeof(float) || src->ne[0] == 1);
}

// The source of one PAD, as the kernel reads it.
struct ggml_sycl_pad_source {
    const char * data;
    int64_t      before[4];  // zeros ahead of the source in each dimension
    int64_t      ne[4];      // the source's extents
    size_t       nb[4];      // the source's strides in bytes

    // element (i0, i1, i2, i3) of the result
    float at(int64_t i0, int64_t i1, int64_t i2, int64_t i3) const {
        const int64_t pos[4] = { i0 - before[0], i1 - before[1], i2 - before[2], i3 - before[3] };
        size_t        offset = 0;
        for (int d = 0; d < 4; ++d) {
            if (pos[d] < 0 || pos[d] >= ne[d]) {
                return 0.0f;
            }
            offset += size_t(pos[d]) * nb[d];
        }
        return *reinterpret_cast<const float *>(data + offset);
    }
};

static inline ggml_sycl_pad_source ggml_sycl_pad_source_of(const ggml_tensor * op, const void * src_data) {
    const ggml_tensor *  src = op->src[0];
    ggml_sycl_pad_source s{ static_cast<const char *>(src_data), {}, {}, {} };
    for (int d = 0; d < 4; ++d) {
        s.before[d] = ggml_get_op_params_i32(op, 2 * d);
        s.ne[d]     = src->ne[d];
        s.nb[d]     = src->nb[d];
    }
    return s;
}

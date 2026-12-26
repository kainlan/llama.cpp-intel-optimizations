//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

//#include "common.hpp"
#include "pad.hpp"

static void pad_f32(const ggml_sycl_pad_source & src,
                    float *                      dst,
                    const int                    ne0,
                    const int                    ne1,
                    const int                    ne2,
                    const int                    ne3,
                    sycl::nd_item<3>             item_ct1) {
    int i0 = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
    int i1 = item_ct1.get_group(1);
    int i2 = item_ct1.get_group(0) % ne2;
    int i3 = item_ct1.get_group(0) / ne2;
    if (i0 >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3) {
        return;
    }

    // operation
    const int64_t dst_idx = i3*(ne0*ne1*ne2) + i2*(ne0*ne1) + i1*ne0 + i0;
    dst[dst_idx]          = src.at(i0, i1, i2, i3);
}

static void pad_f32_sycl(const ggml_sycl_pad_source & src,
                         float *                      dst,
                         const int                    ne0,
                         const int                    ne1,
                         const int                    ne2,
                         const int                    ne3,
                         dpct::queue_ptr              stream) {
    int num_blocks = (ne0 + SYCL_PAD_BLOCK_SIZE - 1) / SYCL_PAD_BLOCK_SIZE;
    dpct::dim3 gridDim(num_blocks, ne1, ne2 * ne3);
    ggml_sycl_profile_op(*stream, "sycl.pad", [&] {
        return stream->parallel_for(
            sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_PAD_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_PAD_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) { pad_f32(src, dst, ne0, ne1, ne2, ne3, item_ct1); });
    });
}

void ggml_sycl_op_pad(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    auto src0 = dst.src(0);
    const float * src0_d = src0.resolve_as<const float>();
    float * dst_d = dst.resolve_as<float>();
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(ggml_sycl_pad_supported(dst.raw()));

    pad_f32_sycl(ggml_sycl_pad_source_of(dst.raw(), src0_d), dst_d, dst.ne(0), dst.ne(1), dst.ne(2), dst.ne(3), stream);
}

void ggml_sycl_pad(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/1);
    ggml_sycl_op_pad(ctx, dst);
}

//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_DMMV_HPP
#define GGML_SYCL_DMMV_HPP

#include "common.hpp"


void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Q6_K DMMV kernel dispatch functions (for unit testing)
void dequantize_mul_mat_vec_q6_K_sycl(const void *vx, const float *y,
                                      float *dst, const int ncols,
                                      const int nrows,
                                      dpct::queue_ptr stream);

void dequantize_mul_mat_vec_q6_K_sycl_soa(const void *vx, const float *y,
                                          float *dst, const int ncols,
                                          const int nrows, const int64_t ne01,
                                          const int row_low,
                                          dpct::queue_ptr stream);

// The kernel a Q8_0 SOA matvec launch submitted. The launch reads the two variables below each time; either one being
// set, to any value, selects its kernel, and the simple one wins when both are set.
enum dmmv_q8_0_soa_kernel {
    DMMV_Q8_0_SOA_KERNEL_REORDER = 0,
    DMMV_Q8_0_SOA_KERNEL_SIMPLE  = 1,  // GGML_SYCL_DMMV_SIMPLE_SOA
    DMMV_Q8_0_SOA_KERNEL_DIRECT  = 2,  // GGML_SYCL_DMMV_DIRECT_SOA
};

#if defined(GGML_SYCL_PRIVATE_TESTING)
// Bytes of one activation as the matvec kernels read it (dfloat): 2, an f16, in a GGML_SYCL_F16 build, else 4, a
// float. A test asks, because the definition is set for the backend's sources and its own file may not carry it.
size_t dmmv_test_activation_bytes();

// The Q8_0 SOA matvec launch as ggml_sycl_dmmv_dispatch makes it, for a device test that has no ggml tensor. vx is a
// layout buffer of layout_rows rows in matrices of layout_matrix_rows rows each, y has ncols activations of
// dmmv_test_activation_bytes() each, dst gets nrows floats for the buffer rows
// [layout_row_low, layout_row_low + nrows), which must lie in one matrix. Submits to q without waiting and returns
// the kernel it submitted.
dmmv_q8_0_soa_kernel dmmv_test_q8_0_soa_launch(sycl::queue & q,
                                               const void *  vx,
                                               const void *  y,
                                               float *       dst,
                                               int           ncols,
                                               int           nrows,
                                               int64_t       layout_rows,
                                               int64_t       layout_row_low,
                                               int64_t       layout_matrix_rows);
#endif

#endif // GGML_SYCL_DMMV_HPP

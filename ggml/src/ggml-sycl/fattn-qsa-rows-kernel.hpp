//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// The device half of the row-list flash attention of fattn-qsa-rows.hpp.
#ifndef GGML_SYCL_FATTN_QSA_ROWS_KERNEL_HPP
#define GGML_SYCL_FATTN_QSA_ROWS_KERNEL_HPP

#include "fattn-qsa-rows.hpp"

#include <sycl/sycl.hpp>

namespace ggml_sycl {
namespace qsa_rows {

// Device pointers and byte strides of an accepted op. K and V are F16, Q is F32 or F16.
struct args {
    const char * q;
    size_t       qnb1, qnb2, qnb3;
    bool         q_f16;
    const char * k;
    size_t       knb1, knb2;
    const char * v;
    size_t       vnb1, vnb2;
    const char * mask;  // F16, [n_cells, n_batch, mne2, mne3]
    size_t       mnb1, mnb2, mnb3;
    int64_t      mne2, mne3;
    const char * rows;  // I32, [n_cells, n_stream]
    size_t       rnb1;
    int64_t      n_kv;  // cells of K and V: a list entry outside [0, n_kv) is not read
    float        scale;
    float *      dst;
    float *      partial;  // variant_partial_floats floats, unused when that is 0
};

// Submits the kernels of an accepted plan and returns the event of the last one. Does not wait. `first`, when not null,
// receives the event of the first one (the same event when there is one kernel).
sycl::event launch(sycl::queue & queue,
                   const plan &  p,
                   const args &  a,
                   variant       v     = DEFAULT_VARIANT,
                   sycl::event * first = nullptr);

}  // namespace qsa_rows
}  // namespace ggml_sycl

#endif  // GGML_SYCL_FATTN_QSA_ROWS_KERNEL_HPP

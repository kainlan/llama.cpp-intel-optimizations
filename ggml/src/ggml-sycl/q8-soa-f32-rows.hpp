#pragma once

// llama.cpp-ppzd: Q8_0 SOA to row-major f32, for an op that sets an accumulator precision and therefore takes
// MUL_MAT's fp32 dequant arm. Header-only and free of the backend, so the host test
// (tests/test-sycl-q8-soa-f32-rows.cpp) runs the production kernel on the SYCL CPU device.

#include "q8-scale-plane.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// src is a complete SOA buffer of total_rows rows of blocks_per_row blocks whose scale planes have matrix_rows rows
// each (q8-scale-plane.hpp); total_rows % matrix_rows == 0. dst receives the buffer's rows [first_row,
// first_row + n_rows), row-major, each value the f32 product of the block's f16 scale and the int8 quant, as ggml's
// own Q8_0 dequantisation computes it. A row is addressed by its number in the buffer, so a slice of a matrix, one
// matrix of a 3-D weight and a range that crosses matrices all convert. The kernel reads half values, so the device
// needs sycl::aspect::fp16.
inline sycl::event ggml_sycl_q8_0_soa_kbn_rows_to_f32(sycl::queue & stream,
                                                      const void *  src,
                                                      float *       dst,
                                                      int64_t       blocks_per_row,
                                                      int64_t       total_rows,
                                                      int64_t       matrix_rows,
                                                      int64_t       first_row,
                                                      int64_t       n_rows) {
    constexpr size_t qk      = static_cast<size_t>(GGML_SYCL_Q8_SCALE_PLANE_QK);
    constexpr size_t wg_size = 256;

    const auto * qs = static_cast<const int8_t *>(src);
    const auto * d  = reinterpret_cast<const sycl::half *>(
        qs + ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows, blocks_per_row));
    const uint32_t bpr   = static_cast<uint32_t>(blocks_per_row);
    const uint32_t mr    = static_cast<uint32_t>(matrix_rows);
    const size_t   first = static_cast<size_t>(first_row) * static_cast<size_t>(blocks_per_row) * qk;
    const size_t   elems = static_cast<size_t>(n_rows) * static_cast<size_t>(blocks_per_row) * qk;

    // One lane per element.
    return stream.parallel_for(
        sycl::nd_range<1>((elems + wg_size - 1) / wg_size * wg_size, wg_size), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            if (i < elems) {
                const size_t in = first + i;
                const float  df = static_cast<float>(
                    d[ggml_sycl_q8_0_soa_scale_kbn_index_of_block(static_cast<uint32_t>(in / qk), bpr, mr)]);
                dst[i] = df * static_cast<float>(qs[in]);
            }
        });
}

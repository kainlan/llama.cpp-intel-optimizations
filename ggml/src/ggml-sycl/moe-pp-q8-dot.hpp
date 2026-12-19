#pragma once

#include "common.hpp"

#include <sycl/ext/intel/math/imf_rounding_math.hpp>

namespace ggml_sycl {

// Diagnostic counterpart of the x86 AVX2 Q8_0 CPU island. One work-group shares a
// quantized activation across a tile of output columns. Neither input is a host pointer.
constexpr size_t pp_q8_tile       = 128;
constexpr size_t pp_q8_max_blocks = 64;

inline sycl::event pp_q8_dot(sycl::queue &            queue,
                             const void *             weights,
                             const char *             src,
                             const mmid_row_mapping * maps,
                             float *                  dst,
                             size_t                   rows,
                             size_t                   k,
                             size_t                   n,
                             size_t                   ne11,
                             size_t                   nb11,
                             size_t                   nb12) {
    GGML_ASSERT(k && k % QK8_0 == 0 && k / QK8_0 <= pp_q8_max_blocks && rows && n && ne11);
    const size_t blocks = k / QK8_0;
    const auto * w      = static_cast<const block_q8_0 *>(weights);
    const size_t padded = ((n + pp_q8_tile - 1) / pp_q8_tile) * pp_q8_tile;
    return queue.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<block_q8_0, 1> act(blocks, cgh);
        cgh.parallel_for(sycl::nd_range<2>({ rows, padded }, { 1, pp_q8_tile }), [=](sycl::nd_item<2> it) {
            const size_t row = it.get_global_id(0);
            const size_t col = it.get_global_id(1);
            const size_t b   = it.get_local_id(1);
            if (b < blocks) {
                const auto   map = maps[row];
                const auto * x =
                    reinterpret_cast<const float *>(src + (map.i1 % ne11) * nb11 + map.i2 * nb12) + b * QK8_0;
                float amax = 0;
                for (int i = 0; i < QK8_0; ++i) {
                    amax = sycl::fmax(amax, sycl::fabs(x[i]));
                }
                // icx's quantize_row_q8_0 multiplies by 1/127 for d, divides for id, then rounds to even.
                const float id = amax == 0 ? 0 : sycl::ext::intel::math::fdiv_rn(127.0f, amax);
                act[b].d       = sycl::half(amax * (1.0f / 127.0f));
                for (int i = 0; i < QK8_0; ++i) {
                    act[b].qs[i] = static_cast<int8_t>(sycl::rint(x[i] * id));
                }
            }
            sycl::group_barrier(it.get_group());
            if (col >= n) {
                return;
            }
            float sums[8] = {};
            for (size_t j = 0; j < blocks; ++j) {
                const auto & weight = w[col * blocks + j];
                const float  scale  = float(weight.d) * float(act[j].d);
#pragma unroll
                for (int lane = 0; lane < 8; ++lane) {
                    int dot = 0;
#pragma unroll
                    for (int i = 4 * lane; i < 4 * lane + 4; ++i) {
                        dot += int(weight.qs[i]) * int(act[j].qs[i]);
                    }
                    sums[lane] = sycl::fma(scale, float(dot), sums[lane]);
                }
            }
            // Match hsum_float_8, including its reduction order.
            for (int step = 4; step; step /= 2) {
                for (int lane = 0; lane < step; ++lane) {
                    sums[lane] = sycl::ext::intel::math::fadd_rn(sums[lane], sums[lane + step]);
                }
            }
            dst[row * n + col] = sums[0];
        });
    });
}

}  // namespace ggml_sycl

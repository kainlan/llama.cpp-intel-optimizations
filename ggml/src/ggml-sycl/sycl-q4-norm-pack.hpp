#pragma once

#include "ggml-sycl/common.hpp"

// Caller checks one full 6656-wide row, SG32 and distinct float outputs.
// Only normalized may partially overlap skip (see below). Keep ncols runtime
// for both divisors to match rms_norm_mul_registers rounding.
static inline void ggml_sycl_q4_norm_pack(sycl::queue & q,
                                          const float * x,
                                          const float * post,
                                          const float * skip,
                                          const float * pre,
                                          float *       residual,
                                          float *       normalized,
                                          block_q8_1 *  packed,
                                          float         post_eps,
                                          float         pre_eps,
                                          int           ncols) {
    constexpr int width = 6656;
    constexpr int wg    = 1024;
    constexpr int count = (width + wg - 1) / wg;
    static_assert(QK8_1 == 32 && width % QK8_1 == 0);

    q.submit([&](sycl::handler & h) {
        // Separate partials: the second reduction can start while other
        // subgroups are still reading the first reduction's sums.
        sycl::local_accessor<float, 1> partial(sycl::range<1>(2 * 32), h);
        sycl::range<3>                 r(1, 1, wg);
        h.parallel_for(sycl::nd_range<3>(r, r), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const int  tid = it.get_local_id(2);
            const auto sg  = it.get_sub_group();
            float      v[count];
            auto       scale = [&](int offset, float eps) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < count; ++j) {
                    if (tid + j * wg < width) {
                        sum += v[j] * v[j];
                    }
                }
                sum = warp_reduce_sum(sum, it);
                if (sg.leader()) {
                    partial[offset + sg.get_group_linear_id()] = sum;
                }
                sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
                sum = warp_reduce_sum(partial[offset + sg.get_local_linear_id()], it);
                return sycl::rsqrt(sum / ncols + eps);
            };

#pragma unroll
            for (int j = 0; j < count; ++j) {
                const int col = tid + j * wg;
                if (col < width) {
                    v[j] = x[col];
                }
            }
            const float post_scale = scale(0, post_eps);
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const int col = tid + j * wg;
                if (col < width) {
                    v[j]          = post_scale * v[j] * post[col] + skip[col];
                    residual[col] = v[j];
                }
            }
            // The workgroup barrier in scale also orders global skip reads
            // before normalized stores. The alias gate relies on one group.
            const float pre_scale = scale(32, pre_eps);
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const int col = tid + j * wg;
                if (col < width) {  // Whole subgroups, including the last tile.
                    const float y   = pre_scale * v[j] * pre[col];
                    normalized[col] = y;

                    // quantize_q8_1<1>: store the float sum, not d * sum(qs).
                    float sum = 0.0f;
                    sum += y;
                    sum        = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                    float amax = sycl::fmax(0.0f, sycl::fabs(y));
                    amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());

                    const float d = amax == 0 ? 1.0f : amax / 127.0f;

                    packed[col / QK8_1].qs[col % QK8_1] = sycl::round(y / d);
                    if (col % QK8_1 == 0) {
                        packed[col / QK8_1].ds = sycl::half2(sycl::half(amax == 0 ? 0.0f : d), sycl::half(sum));
                    }
                }
            }
        });
    });
}

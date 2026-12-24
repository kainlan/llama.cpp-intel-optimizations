#pragma once

#include "ggml-sycl/common.hpp"

// Split SwiGLU or sigmoid gating followed by quantize_q8_1<1>. Load both
// operands before either store: identical-layout, same-lane reuse is legal.
// Do not rewrite SiLU as x * sigmoid(x); the division rounds differently.
static inline void ggml_sycl_q4_gate_pack(sycl::queue & q,
                                          const float * gate,
                                          const float * value,
                                          float *       sig,
                                          float *       product,
                                          block_q8_1 *  packed) {
    static_assert(QK8_1 == 32);
    const size_t width = sig ? 4096 : 19968;
    q.parallel_for(sycl::nd_range<1>(width, QK8_1), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const auto  i           = it.get_global_id(0);
        const float x           = gate[i];
        const float v           = value[i];
        const float denominator = 1.0f + sycl::native::exp(-x);
        float       y;
        if (sig) {
            const float s = 1.0f / denominator;
            sig[i]        = s;
            y             = v * s;
        } else {
            y = (x / denominator) * v;
        }
        product[i] = y;

        const auto sg  = it.get_sub_group();
        float      sum = 0.0f;
        sum += y;
        sum                          = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        float amax                   = sycl::fmax(0.0f, sycl::fabs(y));
        amax                         = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        const float d                = amax == 0 ? 1.0f : amax / 127.0f;
        auto &      block            = packed[it.get_group(0)];
        block.qs[it.get_local_id(0)] = sycl::round(y / d);
        if (it.get_local_id(0) == 0) {
            block.ds = sycl::half2(sycl::half(amax == 0 ? 0.0f : d), sycl::half(sum));
        }
    });
}

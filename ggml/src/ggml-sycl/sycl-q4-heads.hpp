#pragma once

#include "ggml-sycl/common.hpp"

struct ggml_sycl_head_args {
    const float * x;
    const float * weight;
    float *       mul;
    float *       out;
};

struct ggml_sycl_head_store {
    sycl::half *    dst;
    const int64_t * index;
    int64_t         rows;
};

// One subgroup per head. Keep the lane order of rms_norm_mul_f32 and the adjacent
// pairs of rope_norm<float, false>. All three dynamic indices are read on replay.
static inline void ggml_sycl_q4_prepare_heads(sycl::queue &        queue,
                                              ggml_sycl_head_args  q,
                                              ggml_sycl_head_args  k,
                                              const int32_t *      pos,
                                              const float *        v,
                                              ggml_sycl_head_store ks,
                                              ggml_sycl_head_store vs,
                                              sycl::half *         cast) {
    const float theta_scale = powf(500000.f, -2.f / 128);
    queue.parallel_for(sycl::nd_range<3>({ 1, 1, size_t(v ? 36 : 34) * 32 }, { 1, 1, 32 }),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int head  = it.get_group(2);
                           const int lane  = it.get_local_id(2);
                           auto      store = [](ggml_sycl_head_store target, int col, float value) {
                               const int64_t row = *target.index;
                               if (row >= 0 && row < target.rows) {
                                   target.dst[row * 256 + col] = sycl::half(value);
                               }
                           };
                           if (head >= 34) {
                               for (int i = lane; i < 128; i += 32) {
                                   const int col = (head - 34) * 128 + i;
                                   store(vs, col, v[col]);
                               }
                               return;
                           }
                           const auto    b      = head < 32 ? q : k;
                           const int     offset = (head < 32 ? head : head - 32) * 128;
                           const float * x      = b.x + offset;
                           auto          put    = [&](int i, float value) {
                               b.out[offset + i] = value;
                               if (head < 32 && cast) {
                                   cast[offset + i] = sycl::half(value);
                               } else if (head >= 32 && ks.dst) {
                                   store(ks, offset + i, value);
                               }
                           };
                           float sum = 0.f;
                           for (int i = lane; i < 128; i += 32) {
                               sum += x[i] * x[i];
                           }
                           sum               = warp_reduce_sum(sum, it);
                           const float scale = sycl::rsqrt(sum / 128 + 1e-5f);
                           if (pos) {
                               // Lanes change from strided to paired reads before any in-place write.
                               sycl::group_barrier(it.get_sub_group());
                               for (int i = 2 * lane; i < 128; i += 64) {
                                   const float theta     = pos[0] * sycl::pow(theta_scale, i / 2.f);
                                   const float cs        = sycl::cos(theta);
                                   const float sn        = sycl::sin(theta);
                                   const float a         = scale * x[i] * b.weight[i];
                                   const float d         = scale * x[i + 1] * b.weight[i + 1];
                                   b.mul[offset + i]     = a;
                                   b.mul[offset + i + 1] = d;
                                   put(i, a * cs - d * sn);
                                   put(i + 1, a * sn + d * cs);
                               }
                           } else {
                               for (int i = lane; i < 128; i += 32) {
                                   put(i, scale * x[i] * b.weight[i]);
                               }
                           }
                       });
}

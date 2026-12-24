// Fused post norm + residual add + pre norm + half cast for the Glimmer prompt shape (norm-prompt.hpp).
//
// This file is in ggml-sycl-prompt, not in ggml-sycl, for the build the kernel was measured in: -fp-model=precise
// and the G31 large-GRF AOT link (CMakeLists.txt). The kernel is the one the kernel-bench overlay measured.
//
// Bit identity with the backend chain rests on reproducing its arithmetic exactly: the same 1024 threads per row,
// the same strided column order, the same fma accumulation, the same XOR butterfly twice with 32 partials between,
// `x * (1/ncols)` folded into one fma with epsilon, and the same product order in both outputs. Every operation is
// written out, because nothing may be contracted or reassociated for us. The device test compares every bit
// against the backend's own ops; the order is not a style choice.

#include "norm-prompt.hpp"

#include "norm-prompt-plan.hpp"

#include <cstddef>

namespace {

constexpr int norm_threads    = 1024;
constexpr int norm_sub_group  = 32;
constexpr int norm_per_thread = 7;  // columns tid, tid + 1024, ... up to 7168

static_assert(ggml_sycl_norm_cols % norm_sub_group == 0, "a row is whole sub-groups");
static_assert(ggml_sycl_norm_cols <= norm_threads * norm_per_thread, "a row fits the per-thread columns");

// Same sequence as the backend's warp_reduce_sum: x += partner for masks 16, 8, 4, 2, 1.
inline float norm_butterfly(sycl::sub_group sg, float x) {
#pragma unroll
    for (int mask = norm_sub_group / 2; mask > 0; mask >>= 1) {
        x += sycl::permute_group_by_xor(sg, x, mask);
    }
    return x;
}

struct norm_fused {
    const float *                  x;
    const float *                  w_post;
    const float *                  res;
    const float *                  w_pre;
    float *                        r;
    sycl::half *                   out;
    int                            cols;
    float                          eps_post;
    float                          eps_pre;
    sycl::local_accessor<float, 1> s_post;
    sycl::local_accessor<float, 1> s_pre;

    [[sycl::reqd_sub_group_size(norm_sub_group)]] void operator()(sycl::nd_item<1> it) const {
        const int  tid   = it.get_local_id(0);
        const auto sg    = it.get_sub_group();
        const int  lane  = sg.get_local_linear_id();
        const int  warp  = sg.get_group_linear_id();
        const auto base  = size_t(it.get_group(0)) * cols;
        const auto rcp   = sycl::native::recip(float(cols));
        const auto total = [&](float tmp, sycl::local_accessor<float, 1> partial) {
            tmp = norm_butterfly(sg, tmp);
            if (lane == 0) {
                partial[warp] = tmp;
            }
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0.f;
            sum += partial[lane];
            return norm_butterfly(sg, sum);
        };

        float v[norm_per_thread];
        float tmp = 0.f;
#pragma unroll
        for (int j = 0; j < norm_per_thread; ++j) {
            const int col = tid + j * norm_threads;
            if (col < cols) {
                v[j] = x[base + col];
                tmp  = sycl::fma(v[j], v[j], tmp);
            }
        }
        const float scale_post = sycl::rsqrt(sycl::fma(total(tmp, s_post), rcp, eps_post));

        tmp = 0.f;
#pragma unroll
        for (int j = 0; j < norm_per_thread; ++j) {
            const int col = tid + j * norm_threads;
            if (col < cols) {
                v[j]          = sycl::fma(scale_post * v[j], w_post[col], res[base + col]);
                r[base + col] = v[j];
                tmp           = sycl::fma(v[j], v[j], tmp);
            }
        }
        const float scale_pre = sycl::rsqrt(sycl::fma(total(tmp, s_pre), rcp, eps_pre));

#pragma unroll
        for (int j = 0; j < norm_per_thread; ++j) {
            const int col = tid + j * norm_threads;
            if (col < cols) {
                out[base + col] = sycl::half((scale_pre * v[j]) * w_pre[col]);
            }
        }
    }
};

}  // namespace

sycl::event ggml_sycl_norm_prompt(sycl::queue & q,
                                  const float * x,
                                  const float * w_post,
                                  const float * res,
                                  const float * w_pre,
                                  float *       r,
                                  sycl::half *  half_out,
                                  float         eps_post,
                                  float         eps_pre,
                                  int           rows) {
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> s_post(sycl::range<1>(norm_threads / norm_sub_group), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(norm_threads / norm_sub_group), h);
        h.parallel_for(
            sycl::nd_range<1>(size_t(rows) * norm_threads, norm_threads),
            norm_fused{ x, w_post, res, w_pre, r, half_out, ggml_sycl_norm_cols, eps_post, eps_pre, s_post, s_pre });
    });
}

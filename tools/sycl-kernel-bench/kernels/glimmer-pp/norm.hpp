#pragma once

// Fused post norm + residual add + pre norm + half cast for the Glimmer PP512 shape.
//
// It replaces five backend kernels and the F32 -> F16 cast that follow O and down:
//   r = rms_norm(x, eps_post) * w_post + res        (backend rms_norm_mul_add_f32_slm_cached)
//   a = rms_norm(r, eps_pre) * w_pre                (backend rms_norm_mul_f32_slm_cached)
//   half_out = half(a)                              (convert_unary_sycl<float>, round to nearest even)
// r stays F32 because the next layer reads it. `a` is never written: its only readers take half_out.
//
// Bit identity with the backend chain rests on reproducing its arithmetic exactly: the same 1024 threads
// per row, the same strided column order, the same fma accumulation, the same XOR butterfly twice with
// 32 partials between, `x * (1/ncols)` folded into one fma with epsilon, and the same product order in
// both outputs. Every operation below is written out, because this file is built with -fp-model=precise
// and nothing may be contracted or reassociated for us. The probe compares every bit against the
// backend kernels; the order is not a style choice.

#include <cstddef>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace glimmer_norm_kernel {

constexpr int threads    = 1024;
constexpr int sub_group  = 32;
constexpr int per_thread = 7;  // columns tid, tid + 1024, ... up to 7168
constexpr int max_cols   = threads * per_thread;

// Same sequence as the backend's warp_reduce_sum: x += partner for masks 16, 8, 4, 2, 1.
inline float butterfly(sycl::sub_group sg, float x) {
#pragma unroll
    for (int mask = sub_group / 2; mask > 0; mask >>= 1) {
        x += sycl::permute_group_by_xor(sg, x, mask);
    }
    return x;
}

struct fused {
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

    [[sycl::reqd_sub_group_size(sub_group)]] void operator()(sycl::nd_item<1> it) const {
        const int  tid   = it.get_local_id(0);
        const auto sg    = it.get_sub_group();
        const int  lane  = sg.get_local_linear_id();
        const int  warp  = sg.get_group_linear_id();
        const auto base  = size_t(it.get_group(0)) * cols;
        const auto rcp   = sycl::native::recip(float(cols));
        const auto total = [&](float tmp, sycl::local_accessor<float, 1> partial) {
            tmp = butterfly(sg, tmp);
            if (lane == 0) {
                partial[warp] = tmp;
            }
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0.f;
            sum += partial[lane];
            return butterfly(sg, sum);
        };

        float v[per_thread];
        float tmp = 0.f;
#pragma unroll
        for (int j = 0; j < per_thread; ++j) {
            const int col = tid + j * threads;
            if (col < cols) {
                v[j] = x[base + col];
                tmp  = sycl::fma(v[j], v[j], tmp);
            }
        }
        const float scale_post = sycl::rsqrt(sycl::fma(total(tmp, s_post), rcp, eps_post));

        tmp = 0.f;
#pragma unroll
        for (int j = 0; j < per_thread; ++j) {
            const int col = tid + j * threads;
            if (col < cols) {
                v[j]          = sycl::fma(scale_post * v[j], w_post[col], res[base + col]);
                r[base + col] = v[j];
                tmp           = sycl::fma(v[j], v[j], tmp);
            }
        }
        const float scale_pre = sycl::rsqrt(sycl::fma(total(tmp, s_pre), rcp, eps_pre));

#pragma unroll
        for (int j = 0; j < per_thread; ++j) {
            const int col = tid + j * threads;
            if (col < cols) {
                out[base + col] = sycl::half((scale_pre * v[j]) * w_pre[col]);
            }
        }
    }
};

}  // namespace glimmer_norm_kernel

// One work-group per row. cols must be a multiple of 32 and at most 7168. The caller keeps every
// pointer alive until the returned event completes. x or res may be identical to r; nothing else
// may overlap a write (norm-plan.hpp).
inline sycl::event glimmer_norm_submit(sycl::queue & q,
                                       const float * x,
                                       const float * w_post,
                                       const float * res,
                                       const float * w_pre,
                                       float *       r,
                                       sycl::half *  out,
                                       int           rows,
                                       int           cols,
                                       float         eps_post,
                                       float         eps_pre) {
    namespace k = glimmer_norm_kernel;
    if (rows <= 0 || cols <= 0 || cols % k::sub_group || cols > k::max_cols) {
        throw std::runtime_error("unsupported Glimmer norm shape");
    }
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> s_post(sycl::range<1>(k::threads / k::sub_group), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(k::threads / k::sub_group), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows) * k::threads, k::threads),
                       k::fused{ x, w_post, res, w_pre, r, out, cols, eps_post, eps_pre, s_post, s_pre });
    });
}

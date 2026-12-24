// Reference side of norm-probe.cpp: the exact backend kernels, compiled with the backend's flags
// (fast fp-model, fma contraction) as ggml-sycl.cpp compiles them. See README.md for the flags.
#include "norm-reference.hpp"

#include "ggml-sycl/norm.cpp"

#include <sycl/ext/intel/esimd.hpp>

namespace esimd = sycl::ext::intel::esimd;

sycl::event glimmer_ref_post(sycl::queue & q,
                             const float * x,
                             const float * w,
                             const float * add,
                             float *       dst,
                             int           ncols,
                             int           nrows,
                             float         eps,
                             int           wgs) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(32), cgh);
        sycl::local_accessor<float, 1> s_x(sycl::range<1>(ncols), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nrows) * sycl::range<3>(1, 1, wgs), sycl::range<3>(1, 1, wgs)),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                if (wgs != 1024) {
                    // The kernel reads 32 partials whatever the group size; zero what it will not write.
                    if (it.get_local_id(2) < 32) {
                        s_sum[it.get_local_id(2)] = 0.f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                rms_norm_mul_add_f32_slm_cached(x, w, add, dst, ncols, ncols, (int64_t) ncols * nrows,
                                                (int64_t) ncols * nrows, 0, 0, 0, ncols, 1, 1, 1, ncols, 0, 0, ncols,
                                                nrows, 1, 1, ncols, (int64_t) ncols * nrows, (int64_t) ncols * nrows,
                                                eps, it, get_pointer(s_sum), get_pointer(s_x), wgs);
            });
    });
}

sycl::event glimmer_ref_pre(sycl::queue & q,
                            const float * x,
                            const float * w,
                            float *       dst,
                            int           ncols,
                            int           nrows,
                            float         eps,
                            int           wgs) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(32), cgh);
        sycl::local_accessor<float, 1> s_x(sycl::range<1>(ncols), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nrows) * sycl::range<3>(1, 1, wgs), sycl::range<3>(1, 1, wgs)),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                if (wgs != 1024) {
                    if (it.get_local_id(2) < 32) {
                        s_sum[it.get_local_id(2)] = 0.f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                rms_norm_mul_f32_slm_cached(x, w, dst, ncols, ncols, (int64_t) ncols * nrows, (int64_t) ncols * nrows,
                                            0, 0, 0, ncols, (int64_t) ncols * nrows, (int64_t) ncols * nrows, ncols, 1,
                                            1, 1, eps, it, get_pointer(s_sum), get_pointer(s_x), wgs);
            });
    });
}

// Copy of the Battlemage branch of convert_unary_sycl (ggml-sycl/convert.cpp, "constexpr size_t width = 128").
sycl::event glimmer_ref_cast(sycl::queue & q, const float * x, sycl::half * y, int64_t k) {
    constexpr size_t width = 128;
    constexpr size_t group = 8;
    return q.parallel_for(sycl::nd_range<1>(k / width, group), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const size_t i = item.get_global_linear_id() * width;
        const auto   v = esimd::block_load<float, width>(x + i);
        esimd::block_store<sycl::half, width>(y + i, esimd::simd<sycl::half, width>(v));
    });
}

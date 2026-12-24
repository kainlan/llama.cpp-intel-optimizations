#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

// The backend's own kernels for the chain the fused norm replaces, built from norm-reference.cpp with
// the backend's compile flags. wgs is 1024 as dispatched; any other value is only for negative controls.
sycl::event glimmer_ref_post(sycl::queue & q,
                             const float * x,
                             const float * w,
                             const float * add,
                             float *       dst,
                             int           ncols,
                             int           nrows,
                             float         eps,
                             int           wgs);
sycl::event glimmer_ref_pre(sycl::queue & q,
                            const float * x,
                            const float * w,
                            float *       dst,
                            int           ncols,
                            int           nrows,
                            float         eps,
                            int           wgs);
// The contiguous F32 -> F16 converter of ggml-sycl/convert.cpp (convert_unary_sycl, Battlemage branch).
sycl::event glimmer_ref_cast(sycl::queue & q, const float * x, sycl::half * y, int64_t k);

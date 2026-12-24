#ifndef GGML_SYCL_UNARY_OP_KERNELS_HPP
#define GGML_SYCL_UNARY_OP_KERNELS_HPP

// Element-wise unary functors and the two kernels that apply them to a tensor: the strided generic kernel and the
// linear kernel for a contiguous src and dst.
//
// Header-only and free of every backend header on purpose, so tests/test-sycl-unary-contiguous compiles the SAME
// functors and kernels element_wise.cpp launches and compares them bit for bit on a device. element_wise.cpp is the
// only production caller: ggml_sycl_op_unary picks the linear kernel when src0 and dst are contiguous with the same
// shape, and the generic kernel for everything else.
//
// Both kernels apply the same functor to the same element, so for a contiguous operand pair the outputs are equal
// bit for bit. The linear kernel indexes with the flat element number, so it is also correct in place (src == dst).

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#ifndef __dpct_inline__
#    define __dpct_inline__ __inline__ __attribute__((always_inline))
#endif

namespace ggml_sycl_unary {

/* Unary OP funcs */
template<typename T>
static __dpct_inline__ T op_sgn(T x) {
    return x > static_cast<T>(0.f) ? static_cast<T>(1.f) : ((x < static_cast<T>(0.f) ? static_cast<T>(-1.f) : static_cast<T>(0.f)));
}

template<typename T>
static __dpct_inline__ T op_abs(T x) {
    return sycl::fabs(x);
}

template<typename T>
static __dpct_inline__ T op_elu(T x) {
    return (x > static_cast<T>(0.f)) ? x : sycl::expm1(x);
}

template<typename T>
static __dpct_inline__ T op_gelu(T x) {
    const T GELU_COEF_A    = static_cast<T>(0.044715f);
    const T SQRT_2_OVER_PI = static_cast<T>(0.79788456080286535587989211986876f);
    return static_cast<T>(0.5f) * x *
           (static_cast<T>(1.0f) +
            sycl::tanh(SQRT_2_OVER_PI * x * (static_cast<T>(1.0f) + GELU_COEF_A * x * x)));
}

template<typename T>
static __dpct_inline__ T op_silu(T x) {
    // Use native::exp for better performance (2-3x faster)
    // Precision is sufficient for neural network activations
    return x / (static_cast<T>(1.0f) + sycl::native::exp(-x));
}

template<typename T>
static __dpct_inline__ T op_gelu_quick(T x) {
    const T GELU_QUICK_COEF_LOCAL = static_cast<T>(-1.702f);
    // Use native::exp for better performance (2-3x faster)
    // Precision is sufficient for neural network activations
    return x * (static_cast<T>(1.0f) / (static_cast<T>(1.0f) + sycl::native::exp(GELU_QUICK_COEF_LOCAL * x)));
}

template<typename T>
static __dpct_inline__ T op_gelu_erf(T x) {
    const T SQRT_2_INV = static_cast<T>(0.70710678118654752440084436210484f);
    return static_cast<T>(0.5f) * x * (static_cast<T>(1.0f) + sycl::erf(x * SQRT_2_INV));
}

template<typename T>
static __dpct_inline__ T op_tanh(T x) {
    return sycl::tanh(x);
}

template<typename T>
static __dpct_inline__ T op_relu(T x) {
    return sycl::fmax(x, static_cast<T>(0));
}

template<typename T>
static __dpct_inline__ T op_sigmoid(T x) {
    // Use native::exp for better performance (2-3x faster)
    // Precision is sufficient for neural network activations
    return static_cast<T>(1.0f) / (static_cast<T>(1.0f) + sycl::native::exp(-x));
}

template<typename T>
static __dpct_inline__ T op_softplus(T x) {
    // Same formula and large-x passthrough as the CPU backend's op_softplus
    // (ggml-cpu/unary-ops.cpp); log1p keeps exp(x) where 1 + exp(x) rounds to 1.
    // Computed in f32 so f16 inputs cannot overflow exp().
    const float xf = static_cast<float>(x);
    return static_cast<T>(xf > 20.0f ? xf : sycl::log1p(sycl::exp(xf)));
}

template<typename T>
static __dpct_inline__ T op_hardsigmoid(T x) {
    return sycl::fmin(static_cast<T>(1.0f), sycl::fmax(static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
}

template<typename T>
static __dpct_inline__ T op_hardswish(T x) {
    return x * sycl::fmin(static_cast<T>(1.0f), sycl::fmax(static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
}

template<typename T>
static __dpct_inline__ T op_exp(T x) {
    return sycl::exp(x);
}

template<typename T>
static __dpct_inline__ T op_neg(T x) {
    return -x;
}

template<typename T>
static __dpct_inline__ T op_step(T x) {
    return (x > static_cast<T>(0.0f)) ? static_cast<T>(1.0f) : static_cast<T>(0.0f);
}

template<typename T>
static __dpct_inline__ T op_clamp(T x, float min_val, float max_val) {
    return x < static_cast<T>(min_val) ? static_cast<T>(min_val) : (x > static_cast<T>(max_val) ? static_cast<T>(max_val) : x);
}

// Work-group size both launchers use.
constexpr int UNARY_BLOCK_SIZE = 256;
// The linear launcher caps the group count so the global range stays inside the 32-bit ids the device compiler
// assumes whatever the element count; each work-item then strides over the tensor.
constexpr int64_t UNARY_MAX_GROUPS = 1 << 20;

template<typename T, typename F>
static void unary_op_generic_kernel(
        const T * x,
        T * dst,
        const int k,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        const size_t nbd0, const size_t nbd1, const size_t nbd2, const size_t nbd3,
        const sycl::nd_item<1> & item_ct1,
        F func) {

        (void) ne3;
    for (size_t i = item_ct1.get_global_id(0); i < (size_t) k; i += item_ct1.get_global_range(0)) {
        const int64_t i0 =  i % ne0;
        const int64_t i1 = (i / ne0)        % ne1;
        const int64_t i2 = (i / (ne0*ne1))  % ne2;
        const int64_t i3 =  i / (ne0*ne1*ne2);

        const char * src_base = (const char *) x;
        char       * dst_base = (char *) dst;

        const T * srcp = (const T *)(src_base + i0*nb0  + i1*nb1  + i2*nb2  + i3*nb3 );
        T *       dstp = (T *)(dst_base + i0*nbd0 + i1*nbd1 + i2*nbd2 + i3*nbd3);

        *dstp = func(*srcp);
    }
}

// Contiguous src and dst of the same shape: element i of src maps to element i of dst. The index is 64-bit.
template<typename T, typename F>
static void unary_op_linear_kernel(const T * x, T * dst, const int64_t k, const sycl::nd_item<1> & item_ct1, F func) {
    for (size_t i = item_ct1.get_global_id(0); i < (size_t) k; i += item_ct1.get_global_range(0)) {
        dst[i] = func(x[i]);
    }
}

// True when a tensor with extents ne and byte strides nb holds its elements back to back in row-major order (the
// ggml_is_contiguous rule: a stride is only checked on an extent above 1).
static inline bool unary_layout_is_linear(const int64_t * ne, const size_t * nb, const size_t elem_size) {
    if (ne[0] != 1 && nb[0] != elem_size) {
        return false;
    }
    size_t next = elem_size * (size_t) ne[0];
    for (int d = 1; d < 4; ++d) {
        if (ne[d] != 1) {
            if (nb[d] != next) {
                return false;
            }
            next *= (size_t) ne[d];
        }
    }
    return true;
}

template<typename T, typename F>
static sycl::event unary_op_launch_generic(
        sycl::queue & stream, const T * x, T * dst, const int k,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        const size_t nbd0, const size_t nbd1, const size_t nbd2, const size_t nbd3,
        F func) {
    const int num_blocks = (k + UNARY_BLOCK_SIZE - 1) / UNARY_BLOCK_SIZE;
    return stream.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(UNARY_BLOCK_SIZE),
                          sycl::range<1>(UNARY_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) {
            unary_op_generic_kernel(x, dst, k, ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3, nbd0, nbd1, nbd2, nbd3,
                                    item_ct1, func);
        });
}

template<typename T, typename F>
static sycl::event unary_op_launch_linear(
        sycl::queue & stream, const T * x, T * dst, const int64_t k, F func,
        const int64_t max_groups = UNARY_MAX_GROUPS) {
    const int64_t wanted     = (k + UNARY_BLOCK_SIZE - 1) / UNARY_BLOCK_SIZE;
    const size_t  num_blocks = (size_t) (wanted < max_groups ? wanted : max_groups);
    return stream.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(UNARY_BLOCK_SIZE),
                          sycl::range<1>(UNARY_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) {
            unary_op_linear_kernel(x, dst, k, item_ct1, func);
        });
}

}  // namespace ggml_sycl_unary

#endif  // GGML_SYCL_UNARY_OP_KERNELS_HPP

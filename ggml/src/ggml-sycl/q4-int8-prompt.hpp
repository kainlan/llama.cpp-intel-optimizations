#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

// 8-bit product of the Q4_K feed-forward block for up to 512 rows on the B70 (Battlemage G31): the Q4_K weights are
// expanded in shared local memory to int8 (16-bit fixed point, one scale per 256 block) and multiplied with int8
// activations on the XMX (dpas) into int32 chains, scaled per block in fp32. It is approximate by construction
// (the result differs from the exact group in the quantisation of both operands), which is why the backend lets
// GGML_SYCL_PP_FFN_INT8=0 select the exact group instead. Kernels: q4-int8-prompt.cpp.
//
// Same contract as q4-prompt.hpp: every entry only submits to the in-order queue and returns the kernel's event;
// it checks nothing on the device and throws nothing. The caller (the backend's graph walk) has already
// established the G31 arch, the shapes, the AOS Q4_K layout of every weight and the 64-byte alignment of every
// pointer, and keeps every binding alive until the returned event completes. Sizes of the activation buffers are
// in q4-int8-plan.hpp.
//
// `rows` is the batch's row count, q4_prompt_rows_floor to 512 (q4-prompt-split.hpp). 512 rows launch the full
// kernels; fewer launch variants that leave nothing past the last row of an output written and read nothing past
// the last row of an input.
//
// An activation of K columns is q int8 [rows][K] followed (in a buffer of its own, 64-byte aligned) by
// d float [K / 256][512]: one scale per 256 columns of a row, at a row stride of 512, dequantised value = q * d.

// Quantise rows x k halves (row pitch k, k a multiple of 256) into q and d. Per 256 block: iscale = 127 / amax,
// q = rne(x * iscale) clamped to +-127, d = 1 / iscale; an all-zero block gives zeros and d = 0. The d entries of
// the rows from `rows` to the next multiple of 32 are written as 0 (the kernels read d 32 rows at a time).
sycl::event ggml_sycl_q4_int8_quantize(sycl::queue &      q,
                                       const sycl::half * from,
                                       int                k,
                                       int8_t *           q_out,
                                       float *            d_out,
                                       int                rows);

// Gate and up (K 6656, N 19968) times the activation (K 6656), then SwiGLU: the F16 product [rows][19968] goes to
// `mid`.
sycl::event ggml_sycl_q4_int8_joint(sycl::queue &  q,
                                    const void *   wg,
                                    const void *   wu,
                                    const int8_t * a_q,
                                    const float *  a_d,
                                    sycl::half *   mid,
                                    int            rows);

// Down (K 19968, N 6656) times the activation (K 19968): F32 [rows][6656] to `out`.
sycl::event ggml_sycl_q4_int8_down(sycl::queue &  q,
                                   const void *   wd,
                                   const int8_t * a_q,
                                   const float *  a_d,
                                   float *        out,
                                   int            rows);

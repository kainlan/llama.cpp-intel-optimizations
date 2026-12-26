//
// Kernel bodies of MMVQ that a test compiles for itself: the fused addend, the end of a multi-row kernel, and the Q4_K
// AOS dot, walk and multi-row kernel (llama.cpp-ceoz). The library's spir64 module of the MMVQ kernels does not compile
// for a CPU device (it holds users of split barriers), so tests/test-sycl-mmvq-q4-k-rows.cpp builds the Q4_K kernel
// from here and checks its bits without a card.
//

#ifndef GGML_SYCL_MMVQ_ROWS_KERNELS_HPP
#define GGML_SYCL_MMVQ_ROWS_KERNELS_HPP

#include "mmvq.hpp"
#include "vecdotq.hpp"

#include <cstdint>
#include <cstring>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// The fused-add MMVQ kernels take dst and fused_add WITHOUT __restrict__: the fusion alias gate
// (fusion-alias.hpp) admits an output that is the addend itself (identical address, shape and strides), and
// each row is read and written by one lane in one expression. A restrict-qualified pair would make that
// formally undefined and let the compiler reorder the load and the store.
static __dpct_inline__ float mmvq_fused_add_value(const float * add,
                                                  const int64_t add_ne0,
                                                  const int64_t add_nb0,
                                                  const int64_t row) {
    if (!add || row < 0 || row >= add_ne0 || add_nb0 <= 0) {
        return 0.0f;
    }
    return *(const float *) ((const char *) add + row * add_nb0);
}

// The end of a multi-row kernel: each row's sub-group sum and its write, as the one-row kernel ends. Row r writes
// dst + r * dst_row_stride. The fused addend is the same for every activation row, as in the per-row loop, which
// passes one addend to each of its launches.
template <int ROWS>
static __dpct_inline__ void mmvq_rows_finish(const sycl::nd_item<3> & nd_item,
                                             const float (&partial_sum)[ROWS],
                                             float *       dst,
                                             const int64_t dst_row_stride,
                                             const int     row,
                                             const float * fused_add,
                                             const int64_t fused_add_ne0,
                                             const int64_t fused_add_nb0,
                                             const int64_t fused_add_row_base) {
    const auto sg = nd_item.get_sub_group();
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float sum = sycl::reduce_over_group(sg, partial_sum[r], std::plus<>());
        if (sg.leader()) {
            dst[r * dst_row_stride + row] =
                sum + mmvq_fused_add_value(fused_add, fused_add_ne0, fused_add_nb0, fused_add_row_base + row);
        }
    }
}

// Same eight products per nibble and lane as vec_dot_q4_K_q8_1_common. On G31, using
// scalar packed operands doubled the number of native DP4As in the AOT kernel.
// The rounded ds[1] is not a substitute for the two integer partial sums.
template <bool Packed>
static __dpct_inline__ float mmvq_q4_k_aos_dot_impl(const void * __restrict__ vx,
                                                    const block_q8_1 * __restrict__ y,
                                                    const int &              iqs,
                                                    const ggml_sycl_q4_rhs * planes = nullptr) {
    static_assert(QK_K == 256 && QK8_1 == 32 && QI4_K == 32 && VDR_Q4_K_Q8_1_MMVQ == 2);
    const auto & x    = *static_cast<const block_q4_K *>(vx);
    const int    pair = iqs / 8;
    const int    part = (iqs / 2) % 4;
    const auto * rhs  = y + 2 * pair;

    // Two adjacent 6-bit scales and minima. Pairs 2 and 3 take their
    // high bits from the first eight bytes and low nibbles from the last four.
    const uint8_t * s = x.scales + 2 * (pair % 2);
    uint16_t        lo, mid, hi;
    std::memcpy(&lo, s, 2);
    std::memcpy(&mid, s + 4, 2);
    std::memcpy(&hi, s + 8, 2);
    const int scale = pair < 2 ? lo & 0x3f3f : (hi & 0x0f0f) | ((lo & 0xc0c0) >> 2);
    const int bias  = pair < 2 ? mid & 0x3f3f : ((hi >> 4) & 0x0f0f) | ((mid & 0xc0c0) >> 2);

    int   dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
    float d0, d1;
    if constexpr (Packed) {
        const int      index = iqs / 2;
        const uint32_t md0   = planes->plane[4][index];
        const uint32_t md1   = planes->plane[5][index];
        sum0                 = int32_t(md0) >> 16;
        sum1                 = int32_t(md1) >> 16;
        d0                   = float(sycl::bit_cast<sycl::half>(uint16_t(md0)));
        d1                   = float(sycl::bit_cast<sycl::half>(uint16_t(md1)));
    } else {
        d0 = rhs[0].ds[0];
        d1 = rhs[1].ds[0];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int offset = 4 * part + 16 * i;
        int       a, b;
        uint32_t  q;
        if constexpr (Packed) {
            a = int(planes->plane[i][iqs / 2]);
            b = int(planes->plane[i + 2][iqs / 2]);
        } else {
            std::memcpy(&a, rhs[0].qs + offset, 4);
            std::memcpy(&b, rhs[1].qs + offset, 4);
            sum0 = dpct::dp4a(0x01010101, a, sum0);
            sum1 = dpct::dp4a(0x01010101, b, sum1);
        }
        std::memcpy(&q, x.qs + 32 * pair + offset, 4);
        dot0 = dpct::dp4a(int(q & 0x0f0f0f0fu), a, dot0);
        dot1 = dpct::dp4a(int((q >> 4) & 0x0f0f0f0fu), b, dot1);
    }
    // The float steps are fma by name, so that every caller rounds them alike: the walk of one activation row, the walk
    // of several (llama.cpp-ceoz) and the sibling projections give a row the same bits, whatever the compiler would
    // contract. It is the contraction IGC chose for the plain expression on bmg-g31.
    const float dot = sycl::fma(d0, float(dot0 * (scale & 63)), d1 * float(dot1 * (scale >> 8)));
    const float sub = sycl::fma(d0, float(sum0 * (bias & 63)), d1 * float(sum1 * (bias >> 8)));
    return sycl::fma(float(x.dm[0]), dot, -(float(x.dm[1]) * sub));
}

// A lane's part of the dot of one Q4_K weight row with ROWS activation rows, y_row_blocks Q8_1 blocks apart. The rows
// share the walk: the compiler merges the loads of a weight block that the inlined calls repeat, so a lane reads each
// block once for all of them. Each row keeps four independent sums, as in mul_mat_vec_q. Rotating them over one
// unrolled loop body avoids the G31 compiler retry seen with four separate dot expressions.
template <int ROWS, bool Packed = false>
static __dpct_inline__ void mmvq_q4_k_aos_walk(const block_q4_K * x,
                                               const block_q8_1 * y,
                                               const size_t       y_row_blocks,
                                               const int          blocks,
                                               const int          lane,
                                               float (&partial)[ROWS],
                                               const ggml_sycl_q4_rhs * planes = nullptr) {
    // The order of these sums is part of the result. icpx's default floating-point model is fast (oneAPI DPC++/C++
    // Compiler Developer Guide, "-fp-model"), which lets the compiler regroup them, and it grouped a launch of 7 or 8
    // rows differently from a launch of one (the CPU test saw outputs one ulp apart). So the walk keeps its sums in the
    // order written (Clang Language Extensions, "#pragma clang fp").
#pragma clang fp reassociate(off)
    auto dot = [&](int b, int r) {
        return mmvq_q4_k_aos_dot_impl<Packed>(x + b, y + r * y_row_blocks + 8 * b, 2 * (lane % 16),
                                              Packed ? planes + b : nullptr);
    };
    int       i       = lane / 16;
    // A lane reads every second block. Round its trip count down independently:
    // for seven blocks the first half has four steps, the second only three.
    const int end     = (blocks + 1 - i) & ~7;
    float     a[ROWS] = {}, b[ROWS] = {}, c[ROWS] = {}, d[ROWS] = {};
#pragma nounroll
    for (; i < end; i += 8) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float next = a[r] + dot(i + j, r);
                a[r]             = b[r];
                b[r]             = c[r];
                c[r]             = d[r];
                d[r]             = next;
            }
        }
    }
#pragma nounroll
    for (; i < blocks; i += 2) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            a[r] += dot(i, r);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        partial[r] = (a[r] + b[r]) + (c[r] + d[r]);
    }
}

// llama.cpp-ceoz: ROWS activation rows of a Q4_K weight in AOS layout in one launch of the one-row kernel's geometry,
// one sub-group per weight row. Per output the terms, their order and the sub-group reduction are the one-row kernel's,
// so each output has the bits ROWS one-row launches give. Activation row r is y_row_blocks Q8_1 blocks after row r - 1
// and writes dst + r * dst_row_stride.
//
// Registers: each row keeps four fp32 sums per lane, 8 registers of 64 bytes at sub-group size 32, so the rows' sums
// grow to 64 of the 128 registers of the default file. Built for bmg-g21 and bmg-g31 with 128 registers, 2 to 5 rows do
// not spill and 6, 7 and 8 rows spill 192, 896 and 512 bytes; with 256 registers none of 3 to 8 rows spills. So a
// launch of MMVQ_Q4_K_LARGE_GRF_MIN_ROWS rows or more asks for the 256-register file (LargeGrf; the property is the
// sycl_ext_intel_grf_size extension). Xe2-HPG has both sizes (oneAPI GPU Optimization Guide, "Intel Xe GPU
// Architecture", the hardware table); the larger one leaves an execution unit half the threads (the same guide, "Small
// Register Mode vs. Large Register Mode", which states it for Data Center GPU Max), which is why fewer rows keep the
// default. It is asked only of a GPU with XMX: the extension lists DG2 among the devices with that size, and the table
// lists Xe2.
constexpr int MMVQ_Q4_K_LARGE_GRF_MIN_ROWS = 6;

template <int ROWS, bool LargeGrf> struct mmvq_q4_k_aos_rows_kernel {
    const block_q4_K * x;
    const block_q8_1 * y;
    size_t             y_row_blocks;
    float *            dst;
    int64_t            dst_row_stride;
    int                blocks;  // the Q4_K blocks of a weight row
    const float *      fused_add;
    int64_t            fused_add_ne0;
    int64_t            fused_add_nb0;
    int64_t            fused_add_row_base;

    void operator()(sycl::nd_item<3> nd_item) const {
        const int row = nd_item.get_group(2);
        float     partial[ROWS];
        mmvq_q4_k_aos_walk<ROWS>(x + static_cast<size_t>(row) * blocks, y, y_row_blocks, blocks,
                                 nd_item.get_local_id(2), partial);
        mmvq_rows_finish<ROWS>(nd_item, partial, dst, dst_row_stride, row, fused_add, fused_add_ne0, fused_add_nb0,
                               fused_add_row_base);
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        if constexpr (LargeGrf) {
            return syclex::properties{ sycl::ext::intel::experimental::grf_size<256>,
                                       syclex::sub_group_size<WARP_SIZE> };
        } else {
            return syclex::properties{ syclex::sub_group_size<WARP_SIZE> };
        }
    }
};

#endif  // GGML_SYCL_MMVQ_ROWS_KERNELS_HPP

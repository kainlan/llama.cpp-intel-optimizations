//
// MIT license
// Copyright (C) 2025 Codeplay Software Ltd.
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_QUANTS_HPP
#define GGML_SYCL_QUANTS_HPP

#include "ggml-common.h"
#include "ggml.h"
#include "q8-scale-plane.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace ggml_sycl_reordered {

// The reordered block moves quants (qs) and  scales(d) to two
// uniform regions of memory that is contiguous in the same tensor.
// What this means is that instead of having:
// [d0, qs0] [d1, qs1] [d2, qs2] ... [dN, qsN]
// We have:
// [qs0, qs1, qs2, ..., qsN]  [d0, d1, d2, ..., dN]
//
// Notes: out-of-bounds qs will run into d values
// Aligment relies on the allocated size of qs

template <ggml_type type> struct block_q_t;

// qk number of weights / quants in a block
// qr number of weights in a byte (described as 'before dequantization')
//    for quantization types that has low and high bits split, qr is calculated with
//    using the lower bits, e.g for Q6 quants QR6 is 2
// qi number of 32 bit integers needed to represent all the quants from a block (`qs` field)
// See ggml-common.h to see how these are calculated
template <> struct block_q_t<GGML_TYPE_Q4_0> {
    struct traits {
        static constexpr uint32_t qk       = QK4_0;
        static constexpr uint32_t qi       = QI4_0;
        static constexpr uint32_t qr       = QR4_0;
        static constexpr uint32_t vdr_mmvq = 2;
    };

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (QK4_0 / QR4_0), 0 };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        // Q4_0: 32 4-bit quants = 16 bytes per block
        // Memory layout: [qs: nblocks * 16 bytes][d: nblocks * 2 bytes]
        auto nblocks = (nrows * (ncols / traits::qk));  // nrows * (ncols / 32)
        auto total_qs_bytes = nblocks * (traits::qk / 2);  // nblocks * 16
        auto d_offset = total_qs_bytes + block_index * sizeof(ggml_half);
        return { d_offset, 0 };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_Q3_K> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI3_K;
        static constexpr uint32_t qr       = QR3_K;
        static constexpr uint32_t vdr_mmvq = 1;
    };

    // Reordered layout: [qs (QK_K/4 per block)] [hmask (QK_K/8 per block)] [scales] [d]
    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int n_blocks) {
        auto qs_offset    = block_index * (QK_K / 4);
        auto hmask_offset = n_blocks * (QK_K / 4) + block_index * (QK_K / 8);
        return { qs_offset, hmask_offset };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        auto nblocks        = (nrows * (ncols / QK_K));
        auto total_qs_bytes = nblocks * (QK_K / 4) + nblocks * (QK_K / 8);
        return { total_qs_bytes + block_index * 12,
                 total_qs_bytes + nblocks * 12 + block_index * sizeof(ggml_half) };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_Q4_K> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI4_K;
        static constexpr uint32_t qr       = QR4_K;
        static constexpr uint32_t vdr_mmvq = 2;
    };

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (traits::qk / traits::qr), 0 };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        auto nblocks = (nrows * (ncols / QK_K));
        return { nblocks * (QK_K / 2) + (block_index * K_SCALE_SIZE),
                 (nblocks * QK_K / 2) + (nblocks * K_SCALE_SIZE) + (block_index * sizeof(ggml_half2)) };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_Q5_K> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI5_K;
        static constexpr uint32_t qr       = QR5_K;
        static constexpr uint32_t vdr_mmvq = 2;
    };

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int n_blocks) {
        const auto qs_offset = block_index * (QK_K / 2);
        const auto qh_offset = n_blocks * (QK_K / 2) + block_index * (QK_K / 8);
        return { qs_offset, qh_offset };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        const auto nblocks        = (nrows * (ncols / QK_K));
        const auto total_qs_bytes = nblocks * (QK_K / 2) + nblocks * (QK_K / 8);
        return { total_qs_bytes + block_index * K_SCALE_SIZE,
                 total_qs_bytes + nblocks * K_SCALE_SIZE + block_index * sizeof(ggml_half2) };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_Q6_K> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI6_K;
        static constexpr uint32_t qr       = QR6_K;
        static constexpr uint32_t vdr_mmvq = 1;
    };

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int n_blocks) {
        auto low_bits_index  = block_index * (QK_K / QR6_K);
        // the index of high bits it's after all low bits
        auto high_bits_index = n_blocks * (QK_K / 2) + (block_index * (QK_K / 4));
        return { low_bits_index, high_bits_index };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        auto nblocks        = (nrows * (ncols / QK_K));
        auto total_qs_bytes = nblocks * (QK_K / 2) + nblocks * (QK_K / 4);
        auto block_scales   = total_qs_bytes + block_index * (QK_K / 16);
        auto sb_scale       = total_qs_bytes + nblocks * (QK_K / 16) + block_index * sizeof(ggml_half);
        return { block_scales, sb_scale };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_IQ3_XXS> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI3_XXS / 2;
        static constexpr uint32_t qr       = QR3_XXS;
        static constexpr uint32_t vdr_mmvq = 1;
    };

    // Reordered layout: [96-byte qs records for all blocks][2-byte d records for all blocks].
    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (3 * QK_K / 8), 0 };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        const int nblocks = nrows * (ncols / QK_K);
        return { nblocks * (3 * QK_K / 8) + block_index * sizeof(ggml_half), 0 };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_IQ3_S> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI3_S / 2;
        static constexpr uint32_t qr       = QR3_S;
        static constexpr uint32_t vdr_mmvq = 1;
    };

    // Reordered layout: [qs][qh][signs][{d, scales} per block]. Keeping the small
    // metadata together leaves the generic reordered dot interface at two offset pairs.
    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int nblocks) {
        return { block_index * (QK_K / 4),
                 nblocks * (QK_K / 4) + block_index * (QK_K / 32) };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        const int nblocks = nrows * (ncols / QK_K);
        const int signs_base = nblocks * (QK_K / 4 + QK_K / 32);
        const int metadata_base = signs_base + nblocks * (QK_K / 8);
        return { signs_base + block_index * (QK_K / 8),
                 metadata_base + block_index * (sizeof(ggml_half) + IQ3S_N_SCALE) };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_IQ4_NL> {
    struct traits {
        static constexpr uint32_t qk       = QK4_NL;
        static constexpr uint32_t qi       = QI4_NL;
        static constexpr uint32_t qr       = QR4_NL;
        static constexpr uint32_t vdr_mmvq = 4;
    };

    // Reordered layout: [qs (QK4_NL/2 per block)][d]
    static constexpr int record_size = offsetof(block_iq4_nl, qs);

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (QK4_NL / 2), 0 };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        return { (ncols / QR4_NL * nrows) + block_index * sizeof(ggml_half), 0 };
    }

    static float group_scale(const uint8_t * record, const int /* group */) {
        return *reinterpret_cast<const ggml_half *>(record);
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

template <> struct block_q_t<GGML_TYPE_IQ4_XS> {
    struct traits {
        static constexpr uint32_t qk       = QK_K;
        static constexpr uint32_t qi       = QI4_XS;
        static constexpr uint32_t qr       = QR4_XS;
        static constexpr uint32_t vdr_mmvq = 4;
    };

    // Reordered layout: [qs (QK_K/2 per block)][{d, scales_h, scales_l} per block, as in block_iq4_xs]
    static constexpr int record_size = offsetof(block_iq4_xs, qs);

    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (QK_K / 2), 0 };
    }

    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        const int nblocks = nrows * (ncols / QK_K);
        return { nblocks * (QK_K / 2) + block_index * (int) offsetof(block_iq4_xs, qs), 0 };
    }

    static float group_scale(const uint8_t * record, const int group) {
        const uint16_t scales_h = *reinterpret_cast<const uint16_t *>(record + offsetof(block_iq4_xs, scales_h));
        const uint8_t  scales_l = record[offsetof(block_iq4_xs, scales_l) + group / 2];
        const int      ls       = ((scales_l >> (4 * (group % 2))) & 0xf) | (((scales_h >> (2 * group)) & 3) << 4);
        return (float) *reinterpret_cast<const ggml_half *>(record + offsetof(block_iq4_xs, d)) * (ls - 32);
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

// IQ4_NL blocks and IQ4_XS sub-blocks are 32-value groups of 16 qs bytes, so in both layouts the qs of
// group g start at 16 * g; tail is the first byte after all qs, where the per-block records start
template <ggml_type type> inline float iq4_group_scale(const uint8_t * tail, const int64_t g) {
    using block_t = block_q_t<type>;
    constexpr int64_t groups = block_t::traits::qk / QK4_NL;
    return block_t::group_scale(tail + g / groups * block_t::record_size, (int) (g % groups));
}

// Q8_0: 32 int8 quants (32 bytes) + fp16 scale (2 bytes) = 34 bytes per block
// Reordered: all quants contiguous in block order, then the scale plane of q8-scale-plane.hpp, which is NOT in
// block order: it is stored [blocks_per_row][nrows]. So this type has no get_d_offset(nrows, ncols,
// block_index); a reader names the row and the block within it.
template <> struct block_q_t<GGML_TYPE_Q8_0> {
    struct traits {
        static constexpr uint32_t qk       = QK8_0;
        static constexpr uint32_t qi       = QI8_0;
        static constexpr uint32_t qr       = QR8_0;
        static constexpr uint32_t vdr_mmvq = 2;
    };

    // Block offset: each block contributes QK8_0 bytes of quants
    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * QK8_0, 0 };
    }

    // Scale offset of block kb of row `row` in a one-matrix buffer of nrows rows: after all quants.
    static constexpr std::pair<int, int> get_d_offset_kbn(int nrows, int ncols, int row, int kb) {
        const int blocks_per_row = ncols / (int) traits::qk;
        return { (int) ggml_sycl_q8_0_soa_scale_plane_offset_bytes(nrows, blocks_per_row) +
                     (int) ggml_sycl_q8_0_soa_scale_kbn_index(row, kb, nrows) * (int) sizeof(ggml_half),
                 0 };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

// q8-scale-plane.hpp is ggml-free; tie its constants to the Q8_0 definitions.
static_assert(GGML_SYCL_Q8_SCALE_PLANE_QK == QK8_0, "q8-scale-plane.hpp block width must equal QK8_0");
static_assert(sizeof(ggml_half) == sizeof(uint16_t), "q8-scale-plane.hpp scale width must equal ggml_half");

// MXFP4: 32 4-bit elements packed in 16 bytes + 1 byte E8M0 exponent = 17 bytes per block
// Reordered: [qs0..qsN] [scale0..scaleN] - all quants contiguous, then all scales
template <> struct block_q_t<GGML_TYPE_MXFP4> {
    struct traits {
        static constexpr uint32_t qk       = QK_MXFP4;
        static constexpr uint32_t qi       = QI_MXFP4;
        static constexpr uint32_t qr       = QR_MXFP4;
        static constexpr uint32_t vdr_mmvq = 2;
    };

    // Block offset: each block contributes QK_MXFP4/2 bytes of quants (4-bit packed)
    static constexpr std::pair<int, int> get_block_offset(const int block_index, const int /* nblocks */) {
        return { block_index * (QK_MXFP4 / 2), 0 };
    }

    // Scale offset: after all quants (ncols/2 bytes per row), scales are 1 byte each
    static constexpr std::pair<int, int> get_d_offset(int nrows, int ncols, const int block_index) {
        return { (ncols / 2 * nrows) + block_index * sizeof(uint8_t), 0 };
    }

    static constexpr int block_to_q8_1_ratio() { return traits::qk / QK8_1; }
};

// Scale offset of block kb of row `row` (both counted over the whole buffer of nrows rows) for a kernel that
// serves several reordered types: Q8_0 keeps a [blocks_per_row][nrows] plane, every other type keeps its
// per-block records in block order.
template <typename block_type> constexpr std::pair<int, int> soa_d_offset(int nrows, int ncols, int row, int kb) {
    if constexpr (std::is_same_v<block_type, block_q_t<GGML_TYPE_Q8_0>>) {
        return block_type::get_d_offset_kbn(nrows, ncols, row, kb);
    } else {
        return block_type::get_d_offset(nrows, ncols, row * (ncols / (int) block_type::traits::qk) + kb);
    }
}

}  // namespace ggml_sycl_reordered

#endif  // GGML_SYCL_QUANTS_HPP

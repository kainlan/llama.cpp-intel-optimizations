#pragma once
//
// Row tiles for a causal FlashAttention op of one 512-row prompt ubatch (start position 0, n_kv = 512).
//
// For the causal mask of that shape, row i attends columns [0, i] only, so a tile of rows [t0, t1) needs the K/V
// columns [0, t1) and every dropped column is -inf for every row of the tile. The oneDNN route runs such an op as
// four tiles of 128 rows, each against its own K/V prefix.
//
// The mask is proven by reading it, never assumed: element (i, k) must be +0.0 for k <= i and -inf for k > i, bit
// for bit. Any other mask (another start position, a sliding window, a -0.0, a different stride) is declined and the
// op runs untiled. Two sizes are measured and not taken: 32-row and 64-row tiles change the output bits on the B70
// and are slower than 128.
//
// Standard headers only, so a host test pins the predicate and the arithmetic.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#include <cstddef>
#include <cstdint>

namespace ggml_sycl {

constexpr int      FATTN_CAUSAL_ROWS      = 512;  // query rows of the proven op
constexpr int      FATTN_CAUSAL_N_KV      = 512;  // K/V columns of the proven op
constexpr int      FATTN_CAUSAL_TILE_ROWS = 128;  // rows per tile
constexpr int      FATTN_CAUSAL_K_ALIGN   = 64;   // granularity of a tile's K range
constexpr int      FATTN_CAUSAL_MAX_TILES = FATTN_CAUSAL_ROWS / FATTN_CAUSAL_TILE_ROWS;
constexpr uint16_t FATTN_F16_POS_ZERO     = 0x0000;
constexpr uint16_t FATTN_F16_NEG_INF      = 0xFC00;

// The tiles of the proven op: tile c covers rows [c * rows, (c + 1) * rows) against K/V columns [0, k_end[c]).
struct fattn_causal_tile_plan {
    int rows                          = FATTN_CAUSAL_TILE_ROWS;
    int n_tiles                       = FATTN_CAUSAL_MAX_TILES;
    int k_end[FATTN_CAUSAL_MAX_TILES] = {};
};

// K columns [0, k_end) a row tile ending at row t1 (exclusive) must see: t1 rounded up to `align`, at most n_kv.
inline int fattn_causal_tile_k_end(int t1, int n_kv, int align) {
    const int up = (t1 + align - 1) / align * align;
    return up < n_kv ? up : n_kv;
}

inline fattn_causal_tile_plan fattn_causal_tile_plan_make() {
    fattn_causal_tile_plan plan;
    for (int c = 0; c < plan.n_tiles; ++c) {
        plan.k_end[c] = fattn_causal_tile_k_end((c + 1) * plan.rows, FATTN_CAUSAL_N_KV, FATTN_CAUSAL_K_ALIGN);
    }
    return plan;
}

// True when a mask tensor has the proven layout: f16 elements, 512 columns, 512 rows, one plane, dense elements
// along a row and a row stride (bytes) that holds the 512 columns and is a whole number of elements.
inline bool
fattn_causal_mask_layout_ok(bool is_f16, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb0, size_t nb1) {
    return is_f16 && ne0 == FATTN_CAUSAL_N_KV && ne1 == FATTN_CAUSAL_ROWS && ne2 == 1 && ne3 == 1 && nb0 == 2 &&
           nb1 % 2 == 0 && nb1 >= (size_t) FATTN_CAUSAL_N_KV * 2;
}

// True when `m` ([512 rows][row_stride elements], the first 512 columns read) is exactly the causal mask of a ubatch
// at start position 0: +0.0 for k <= i, -inf for k > i, compared as f16 bit patterns.
inline bool fattn_causal_mask_is_start0(const uint16_t * m, size_t row_stride) {
    if (!m || row_stride < (size_t) FATTN_CAUSAL_N_KV) {
        return false;
    }
    for (int i = 0; i < FATTN_CAUSAL_ROWS; ++i) {
        const uint16_t * row = m + (size_t) i * row_stride;
        for (int k = 0; k < FATTN_CAUSAL_N_KV; ++k) {
            if (row[k] != (k > i ? FATTN_F16_NEG_INF : FATTN_F16_POS_ZERO)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace ggml_sycl

// mask-tile: host-only predicate and tile arithmetic for the GLIMMER_FA_TILE diagnostic of
// ggml/src/ggml-sycl (graph.patch). One source for the backend hook, check-mask.cpp and mask-probe.cpp.
//
// The proven shape is one Muse-Glimmer prompt ubatch at start position 0: 512 query rows against
// n_kv = 512 columns, f16 mask. The mask is proven by reading it, never by assumption: element (i, k) must be
// 0.0 for k <= i and -inf for k > i, bit for bit. For such a mask a row tile [t0, t1) can only attend columns
// [0, t1), so a call may be given the K range [0, k_end) with k_end >= t1 and every dropped column is -inf for
// every row of the tile. The lower bound is always 0 (the window of the sliding layers is wider than 512 here),
// so K, V and the mask need no base offset, only a shorter ne11.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace glimmer_mask {

constexpr int      PROVEN_ROWS = 512;
constexpr int      PROVEN_N_KV = 512;
constexpr int      K_ALIGN     = 64;      // k_end granularity of the hook
constexpr uint16_t F16_ZERO    = 0x0000;  // +0.0
constexpr uint16_t F16_NEG_INF = 0xFC00;  // -inf

// Tile sizes the hook accepts. On the B70, 32 rows change output bits, 64 rows change them with K_ALIGN 64,
// and both are slower than 128 rows (mask-probe.cpp, llama.cpp-cue2).
inline bool tile_supported(int tile) {
    return tile == 128 || tile == 256;
}

// True when `m` ([rows][row_stride] f16 bit patterns, first n_kv columns used) is exactly the causal mask of
// a ubatch at start position 0 with 512 rows and 512 columns.
inline bool mask_is_causal_start0(const uint16_t * m, size_t row_stride) {
    if (!m || row_stride < (size_t) PROVEN_N_KV) {
        return false;
    }
    for (int i = 0; i < PROVEN_ROWS; ++i) {
        const uint16_t * row = m + (size_t) i * row_stride;
        for (int k = 0; k < PROVEN_N_KV; ++k) {
            if (row[k] != (k > i ? F16_NEG_INF : F16_ZERO)) {
                return false;
            }
        }
    }
    return true;
}

// K columns [0, k_end) a row tile ending at row t1 (exclusive) may attend.
inline int tile_k_end(int t1, int n_kv, int align) {
    return std::min(n_kv, (t1 + align - 1) / align * align);
}

}  // namespace glimmer_mask

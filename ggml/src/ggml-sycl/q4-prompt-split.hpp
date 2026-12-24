#pragma once

// Reduction cuts of the Q4_K prompt projections (q4-prompt.cpp). Host-includable: no SYCL, no ggml.
// The cuts reproduce, in bits, the reduction tree oneDNN's deterministic matmul uses for the Glimmer shapes
// on the B70 (G31). They are a model of those descriptors, not a general rule; see docs/plans/
// 2026-12-19-muse-glimmer-sycl.md, sections 36 and 54.

// K and V have a different reduction tree. Intersect one K832 leaf with the four K256 weight panels it
// touches. Inner offsets count K16s.
struct q4_prompt_kv_leaf {
    int begin, finish, first, limit;

    constexpr explicit q4_prompt_kv_leaf(int leaf) :
        begin(leaf * 832),
        finish(begin + 832),
        first(begin / 256),
        limit((finish + 255) / 256) {}

    constexpr int start(int ib) const { return ib == first ? (begin % 256) / 16 : 0; }

    constexpr int end(int ib) const { return ib + 1 == limit ? (finish - 256 * ib) / 16 : 16; }
};

// Stream-K reverse walk in K32 units for the B70 descriptors of the 512-row shapes. The extra unit models the
// boundary between tiles. Returns the K at which the tile at (row, col) meets its second segment, or K for a
// single linear reduction. 32 tiles of 128 columns (the 4096-wide projections) never cut.
constexpr int q4_prompt_split(int K, int N, int row, int col) {
    const int tiles = N / 128, length = K / 32 + 1;
    if (tiles == 32) {
        return K;
    }
    const int tail = 32 + (tiles % 32), span = (tail * length + 31) / 32;
    const int reverse = tiles - 1 - (col / 256 * 2 + row / 256);
    const int wave    = (reverse * length + span - 1) / span;
    const int offset  = wave * span - reverse * length;
    return wave > 0 && wave < 32 && offset > 0 && offset < length - 1 ? K - 32 * offset : K;
}

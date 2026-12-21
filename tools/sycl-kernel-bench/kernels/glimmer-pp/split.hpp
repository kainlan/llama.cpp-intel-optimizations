#pragma once

// K and V have a different reduction tree. Intersect one K832 leaf
// with the four K256 weight panels it touches. Inner offsets count K16s.
struct glimmer_kv_leaf {
    int begin, finish, first, limit;

    constexpr explicit glimmer_kv_leaf(int leaf) :
        begin(leaf * 832),
        finish(begin + 832),
        first(begin / 256),
        limit((finish + 255) / 256) {}

    constexpr int start(int ib) const { return ib == first ? (begin % 256) / 16 : 0; }

    constexpr int end(int ib) const { return ib + 1 == limit ? (finish - 256 * ib) / 16 : 16; }
};

// Diagnostic only: Stream-K reverse walk in K32 units for four B70 descriptors.
// The extra unit models the boundary between tiles (see Glimmer plan, section 36).
// Return K for a single linear reduction. Do not infer other oneDNN schedules.
constexpr int glimmer_split(int K, int N, int row, int col) {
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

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

// Checkpointed FFN down projection (K 19968, N 6656): 104 tiles of 64 columns, each with two 256-row halves
// that can be cut at a different K32. A tile may stop after `mark` K256 panels and continue only if both of
// its halves are cut after that panel, so the saved accumulator is a prefix of the original DPAS chain.
constexpr bool glimmer_down_checkpointable(int mark, int tile) {
    return glimmer_split(19968, 6656, 0, tile * 64) > mark * 256 &&
           glimmer_split(19968, 6656, 256, tile * 64) > mark * 256;
}

// `prefix` lists the tiles of the first launch (the first `count` checkpointable tiles, ascending). `rest` is the
// second launch: those tiles again, each flagged as a continuation, then every other tile as a whole tile.
struct glimmer_down_plan {
    static constexpr int tiles         = 6656 / 64;
    static constexpr int continued     = 1 << 16;
    int                  prefix[tiles] = {}, rest[tiles] = {};
    int                  eligible = 0, count = 0, mark = 0;

    constexpr glimmer_down_plan(int mark_, int count_) : count(count_), mark(mark_) {
        bool taken[tiles] = {};
        for (int tile = 0; tile < tiles; ++tile) {
            eligible += glimmer_down_checkpointable(mark, tile);
        }
        int n = 0;
        for (int tile = 0; tile < tiles && n < count; ++tile) {
            if (glimmer_down_checkpointable(mark, tile)) {
                prefix[n]   = tile;
                rest[n++]   = tile | continued;
                taken[tile] = true;
            }
        }
        for (int tile = 0; tile < tiles; ++tile) {
            if (!taken[tile]) {
                rest[n++] = tile;
            }
        }
    }
};

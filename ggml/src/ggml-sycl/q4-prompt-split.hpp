#pragma once

// Reduction cuts of the Q4_K prompt projections (q4-prompt.cpp), and the row counts the path takes.
// Host-includable: no SYCL, no ggml. The cuts reproduce, in bits, the reduction tree oneDNN's deterministic
// matmul uses for the Glimmer shapes on the B70 (G31) at 512 rows. They are a model of those descriptors, not a
// general rule; see docs/plans/2026-12-19-muse-glimmer-sycl.md, sections 36 and 54.
#include <cstdint>

// Rows of one prompt micro-batch the path takes: the fused norm, the projections and the FFN. The kernels' launch
// shapes and the scratch plan are sized for the maximum. Below the floor the ordinary path runs. The floor is not
// a break-even point: it is the smallest count the device tests run, and at 64 rows the FFN group was still faster
// than the oneDNN route on the B70.
constexpr int q4_prompt_rows_max   = 512;
constexpr int q4_prompt_rows_floor = 64;

constexpr bool q4_prompt_rows_ok(int64_t rows) {
    return rows >= q4_prompt_rows_floor && rows <= q4_prompt_rows_max;
}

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

// Stream-K reverse walk in K32 units for the B70 descriptors of the 256 x 256 tiles: two row tiles above 256 rows,
// one at or below. The extra unit models the boundary between tiles. Returns the K at which the tile at (row, col)
// meets its second segment, or K for a single linear reduction. 32 tiles or fewer never cut (at 512 rows, the
// 4096-wide projections).
//
// The cuts depend on `rows` only through the row tiles. Down, O, and gate and up cut differently at 256 rows or
// fewer than above, so their bits differ across that line. Q and the attention gate never cut, and K and V do not
// use this function.
//
// The model is fitted on 512 rows. At fewer rows oneDNN changes its own order with the row count, so kernel and
// oneDNN bits can differ there: on the B70 (driver 26.44, the build's oneDNN) down and O differed at 257 rows, Q
// and the attention gate at 256, and K and V at 448 and at every smaller count tested. Gate and up equalled it
// at 500, 448 and 256 rows and differed at 257, 128, 96 and 64, in about 0.1 % of the F16 outputs. The error against
// exact arithmetic stayed of the size seen at 512 rows (test-sycl-q4-prompt-device).
constexpr int q4_prompt_split(int K, int N, int row, int col, int rows = q4_prompt_rows_max) {
    const int row_tiles = rows > 256 ? 2 : 1;
    const int tiles = row_tiles == 2 ? N / 128 : N / 256, length = K / 32 + 1;
    if (tiles <= 32) {
        return K;
    }
    const int tail = 32 + (tiles % 32), span = (tail * length + 31) / 32;
    const int reverse = tiles - 1 - (col / 256 * row_tiles + row / 256);
    const int wave    = (reverse * length + span - 1) / span;
    const int offset  = wave * span - reverse * length;
    return wave > 0 && wave < 32 && offset > 0 && offset < length - 1 ? K - 32 * offset : K;
}

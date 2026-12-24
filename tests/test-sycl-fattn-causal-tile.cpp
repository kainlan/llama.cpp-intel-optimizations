// The oneDNN FlashAttention route runs a 512-row prompt op as four 128-row tiles when its mask is proven to be the
// start-0 causal mask (ggml-sycl/fattn-causal-tile.hpp). A wrong proof would drop attended columns, so this pins:
//   - the tile plan: four tiles of 128 rows, K prefixes 128, 256, 384, 512 (each tile sees every column a row of it
//     attends, and no tile asks for more than n_kv);
//   - the head dimension: 128 is accepted; 64, 127, 256 and 512 are refused (Gemma 4 E4B, head dimension 256, changed
//     its output bits under the tiles on the B70);
//   - the predicate accepts the causal mask, with any row stride that holds the columns;
//   - the predicate refuses a mask that differs in one element at each boundary, a start position above 0, a sliding
//     window, a -0.0 where +0.0 belongs, a finite value where -inf belongs, and a layout that is not the proven one.
//
// Host-only: the header includes standard headers only.
#include "ggml-sycl/fattn-causal-tile.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ggml_sycl;

static int g_failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAILED: %s\n", what);
        g_failures++;
    }
}

static constexpr uint16_t F16_NEG_ZERO = 0x8000;
static constexpr uint16_t F16_ONE      = 0x3C00;
static constexpr uint16_t F16_NAN      = 0x7E00;
static constexpr uint16_t F16_POS_INF  = 0x7C00;

// A mask of `rows` x `stride` elements. Element (i, k) is `value(i, k)` for k < n_kv and `pad` beyond.
static std::vector<uint16_t> build_mask(size_t stride, int start, int window = 0) {
    std::vector<uint16_t> m((size_t) FATTN_CAUSAL_ROWS * stride, 0x1234);  // padding is never read
    for (int i = 0; i < FATTN_CAUSAL_ROWS; ++i) {
        for (int k = 0; k < FATTN_CAUSAL_N_KV; ++k) {
            const bool visible         = k <= i + start && (window == 0 || k > i + start - window);
            m[(size_t) i * stride + k] = visible ? FATTN_F16_POS_ZERO : FATTN_F16_NEG_INF;
        }
    }
    return m;
}

static bool proves(const std::vector<uint16_t> & m, size_t stride) {
    return fattn_causal_mask_is_start0(m.data(), stride);
}

static void test_plan() {
    const fattn_causal_tile_plan p = fattn_causal_tile_plan_make();
    check(p.rows == 128 && p.n_tiles == 4, "plan is four tiles of 128 rows");
    const int want[4] = { 128, 256, 384, 512 };
    for (int c = 0; c < p.n_tiles; ++c) {
        check(p.k_end[c] == want[c], "tile K prefix is the end row of the tile");
        // every column a row of the tile attends (k <= row) lies inside the prefix
        check(p.k_end[c] >= (c + 1) * p.rows, "tile prefix covers its last row");
        check(p.k_end[c] <= FATTN_CAUSAL_N_KV, "tile prefix stays within n_kv");
        check(p.k_end[c] % FATTN_CAUSAL_K_ALIGN == 0, "tile prefix is aligned");
    }
    check(p.n_tiles * p.rows == FATTN_CAUSAL_ROWS, "tiles cover every row exactly");
    check(p.n_tiles <= FATTN_CAUSAL_MAX_TILES, "plan fits its array");
    check(fattn_causal_tile_k_end(100, 512, 64) == 128, "k_end rounds up to the alignment");
    check(fattn_causal_tile_k_end(500, 512, 64) == 512, "k_end rounds up and is capped at n_kv");
    check(fattn_causal_tile_k_end(512, 512, 64) == 512, "k_end of the last row is n_kv");
    check(fattn_causal_tile_k_end(64, 512, 64) == 64, "k_end of an aligned row is that row");
}

static void test_accepts() {
    for (size_t stride : { (size_t) 512, (size_t) 576, (size_t) 1024 }) {
        const std::vector<uint16_t> m = build_mask(stride, 0);
        check(proves(m, stride), "causal start-0 mask is proven (any row stride that holds the columns)");
    }
}

// One wrong element at each boundary of the triangle and of the matrix.
static void test_one_wrong_element() {
    const int pts[][2] = {
        { 0,   0   },
        { 0,   1   },
        { 0,   511 },
        { 1,   0   },
        { 1,   1   },
        { 1,   2   },
        { 127, 127 },
        { 127, 128 },
        { 128, 127 },
        { 128, 128 },
        { 255, 256 },
        { 256, 255 },
        { 510, 511 },
        { 511, 510 },
        { 511, 511 }
    };
    const uint16_t wrong[] = { F16_ONE, F16_NEG_ZERO, F16_NAN, F16_POS_INF, FATTN_F16_NEG_INF, FATTN_F16_POS_ZERO };
    for (const auto & pt : pts) {
        for (uint16_t w : wrong) {
            std::vector<uint16_t> m   = build_mask(512, 0);
            const uint16_t        was = m[(size_t) pt[0] * 512 + pt[1]];
            if (w == was) {
                continue;  // not a change
            }
            m[(size_t) pt[0] * 512 + pt[1]] = w;
            if (proves(m, 512)) {
                std::printf("FAILED: accepted a mask with element (%d, %d) = 0x%04x, want 0x%04x\n", pt[0], pt[1], w,
                            was);
                g_failures++;
            }
        }
    }
}

static void test_other_masks() {
    check(!proves(build_mask(512, 1), 512), "start 1 mask is refused");
    check(!proves(build_mask(512, 64), 512), "start 64 mask is refused");
    check(!proves(build_mask(512, 512), 512), "start 512 mask (fully visible) is refused");
    check(!proves(build_mask(512, 0, 256), 512), "sliding window of 256 is refused");
    check(!proves(build_mask(512, 0, 511), 512), "sliding window of 511 is refused");
    // a mask that reads as causal under a stride too small to hold the columns
    const std::vector<uint16_t> m = build_mask(512, 0);
    check(!fattn_causal_mask_is_start0(m.data(), 511), "row stride below n_kv is refused");
    check(!fattn_causal_mask_is_start0(nullptr, 512), "null mask is refused");
    // the same bits read with the wrong stride are a different matrix
    check(!fattn_causal_mask_is_start0(m.data(), 513), "causal bits read at a stride one element wider are refused");
    // all-zero (no masking) and all -inf
    check(!proves(std::vector<uint16_t>((size_t) 512 * 512, FATTN_F16_POS_ZERO), 512), "all-visible mask is refused");
    check(!proves(std::vector<uint16_t>((size_t) 512 * 512, FATTN_F16_NEG_INF), 512), "all-masked mask is refused");
}

static void test_layout() {
    const size_t nb1 = 512 * 2;
    check(fattn_causal_mask_layout_ok(true, 512, 512, 1, 1, 2, nb1), "dense f16 512 x 512 layout is accepted");
    check(fattn_causal_mask_layout_ok(true, 512, 512, 1, 1, 2, 1024 * 2), "wider row stride is accepted");
    check(!fattn_causal_mask_layout_ok(false, 512, 512, 1, 1, 2, nb1), "non-f16 mask is refused");
    check(!fattn_causal_mask_layout_ok(true, 511, 512, 1, 1, 2, nb1), "ne0 != 512 is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 511, 1, 1, 2, nb1), "ne1 != 512 is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 512, 2, 1, 2, nb1), "ne2 != 1 is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 512, 1, 2, 2, nb1), "ne3 != 1 is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 512, 1, 1, 4, nb1), "element stride other than 2 bytes is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 512, 1, 1, 2, nb1 - 2), "row stride below the columns is refused");
    check(!fattn_causal_mask_layout_ok(true, 512, 512, 1, 1, 2, nb1 + 1), "odd byte row stride is refused");
}

static void test_head_dim() {
    check(fattn_causal_head_dim_ok(128), "head dimension 128 is accepted");
    for (int64_t d : { 0, 1, 64, 127, 129, 192, 256, 512 }) {
        check(!fattn_causal_head_dim_ok(d), "a head dimension other than 128 is refused");
    }
}

int main() {
    test_head_dim();
    test_plan();
    test_accepts();
    test_one_wrong_element();
    test_other_masks();
    test_layout();
    if (g_failures) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}

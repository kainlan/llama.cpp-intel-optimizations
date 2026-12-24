// Host-only check of the reduction cuts the Q4_K prompt projections reproduce (q4-prompt-split.hpp): the cut count
// and place for the three shapes that cut, the K/V leaf coverage of the K axis, and the 4096-wide projections
// that never cut. The expected cuts are the oneDNN deterministic matmul's, observed on the B70 and saved here;
// a swapped row order must disagree with them, so the check cannot pass on a map that ignores the row.
#include "q4-prompt-split.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check_condition(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "check failed: %s\n", what);
        exit(1);
    }
}

// Observed FFN cuts, indexed by row half then 256-column region.
inline constexpr int cuts6656[] = {
    6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    6656, 6560, 5728, 4896, 4064, 3232, 2400, 1568, 736,  6656, 6656, 6656, 6656, 6656, 6656, 6656, 6624, 5792,
    4960, 4128, 3296, 2464, 1632, 800,  6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656,
    5696, 4864, 4032, 3200, 2368, 1536, 704,  6656, 6656, 6656, 6656, 6656, 6656, 6656, 6592, 5760, 4928, 4096,
    3264, 2432, 1600, 768,  6656, 6656, 6656, 6656, 6656, 6656, 6656, 6656
};
inline constexpr int cuts19968[] = { 19968, 19968, 17120, 9632,  2144,  19968, 19680, 12192, 4704,  19968, 19968,
                                     14752, 7264,  19968, 19968, 17312, 9824,  2336,  19968, 19872, 12384, 4896,
                                     19968, 19968, 14944, 7456,  12096, 4608,  19968, 19968, 14656, 7168,  19968,
                                     19968, 17216, 9728,  2240,  19968, 19776, 12288, 4800,  19968, 19968, 14848,
                                     7360,  19968, 19968, 17408, 9920,  2432,  19968, 19968 };

template <int K, int N, int L> static void check(const int (&map)[L]) {
    static_assert(L == 2 * (N / 256));
    int cuts = 0, errors = 0, negative = 0;
    for (int i = 0; i < L; ++i) {
        int x = i % (N / 256) * 256, y = i / (N / 256) * 256;
        int c = q4_prompt_split(K, N, y, x);
        check_condition(c > 0 && c <= K && c % 32 == 0, "cut is a K32 multiple inside K");
        cuts += c < K;
        errors += c != map[i];
        negative += q4_prompt_split(K, N, 511 - y, x) != map[i];
        for (int a = 0; a < 256; a += 32) {
            // The joint kernel uses 32 columns of each sibling; the ordinary group uses 64.
            for (int b = 0; b < 256; b += 32) {
                check_condition(q4_prompt_split(K, N, y + a, x + b) == c, "cut constant inside a 256x256 region");
            }
        }
    }
    printf("K=%d total=%d cuts=%d errors=%d swapped=%d\n", K, L, cuts, errors, negative);
    check_condition(!errors, "cuts equal the observed map");
    check_condition(cuts == 31, "31 cut regions");
    check_condition(negative > 0, "swapped row order disagrees");
}

static void check_kv() {
    int next = 0;
    for (int leaf = 0; leaf < 8; ++leaf) {
        const q4_prompt_kv_leaf span(leaf);
        check_condition(span.limit - span.first == 4, "four weight panels per leaf");
        for (int ib = span.first; ib < span.limit; ++ib) {
            const int start = span.start(ib), end = span.end(ib);
            check_condition(start >= 0 && start < end && end <= 16 && !(start % 2) && !(end % 2),
                            "leaf range inside a panel in K32 steps");
            for (int t = start; t < end; t += 2) {
                check_condition(ib * 256 + t * 16 == next, "leaves tile K contiguously");
                next += 32;
            }
        }
        check_condition(next == (leaf + 1) * 832, "leaf covers 832");
    }
    check_condition(next == 6656, "eight leaves cover K");
    // FP32 addition order matters even with only three nonzero leaves.
    const float v[8]    = { 0x1p24f, 1.f, -0x1p24f };
    float       forward = v[0], reverse = v[7];
    for (int i = 1; i < 8; ++i) {
        forward += v[i];
        reverse += v[7 - i];
    }
    check_condition(forward == 0.f && reverse == 1.f, "forward and reverse fold differ");
    puts("K/V: 8 contiguous K832 leaves, reverse fold differs");
}

// The rows the path takes, and what the cut model says away from 512 rows. The bits for those row counts are the
// device test's to prove: nothing here was observed from oneDNN.
static void check_rows() {
    static_assert(q4_prompt_rows_floor == 64 && q4_prompt_rows_max == 512);
    check_condition(!q4_prompt_rows_ok(q4_prompt_rows_floor - 1), "below the floor is refused");
    check_condition(q4_prompt_rows_ok(q4_prompt_rows_floor), "the floor is taken");
    check_condition(q4_prompt_rows_ok(100) && q4_prompt_rows_ok(511), "a non-multiple of 32 is taken");
    check_condition(q4_prompt_rows_ok(q4_prompt_rows_max), "the maximum is taken");
    check_condition(!q4_prompt_rows_ok(q4_prompt_rows_max + 1), "above the maximum is refused");
    check_condition(!q4_prompt_rows_ok(0) && !q4_prompt_rows_ok(-1), "no rows");

    // Above 256 rows there are two row tiles, as at 512, so the map is the 512-row one.
    for (int rows : { 257, 448, 511 }) {
        for (int row = 0; row < rows; row += 32) {
            for (int col = 0; col < 19968; col += 256) {
                check_condition(q4_prompt_split(6656, 19968, row, col, rows) == q4_prompt_split(6656, 19968, row, col),
                                "above 256 rows cuts as at 512");
            }
        }
    }
    // At or below 256 rows there is one row tile: 26 and 16 tiles never cut, and the 78 of gate and up do.
    for (int rows : { q4_prompt_rows_floor, 100, 256 }) {
        int cuts = 0;
        for (int row = 0; row < rows; row += 32) {
            for (int col = 0; col < 19968; col += 256) {
                const int c = q4_prompt_split(6656, 19968, row, col, rows);
                check_condition(c > 0 && c <= 6656 && c % 32 == 0, "cut is a K32 multiple inside K");
                check_condition(c == q4_prompt_split(6656, 19968, 0, col, rows), "one row tile, one cut per column");
                cuts += c < 6656;
            }
        }
        check_condition(cuts > 0, "gate and up still cut");
        for (int col = 0; col < 6656; col += 64) {
            check_condition(q4_prompt_split(19968, 6656, 0, col, rows) == 19968, "down is linear at one row tile");
            check_condition(q4_prompt_split(4096, 6656, 0, col, rows) == 4096, "O is linear at one row tile");
        }
    }
    puts("rows: floor 64, maximum 512");
}

int main() {
    check_rows();
    check_kv();
    check<6656, 19968>(cuts6656);
    check<19968, 6656>(cuts19968);
    int out[52];
    for (int & v : out) {
        v = 4096;
    }
    for (int i = 1; i < 32; ++i) {
        int x = 52 * 129 - i * ((52 * 129 + 31) / 32), r = x / 129;
        int b = 32 * (x % 129 - 1);
        if (b > 0 && b < 4096) {
            out[(r % 2) * 26 + r / 2] = b;
        }
    }
    check<4096, 6656>(out);
    for (int row = 0; row < 512; row += 32) {
        for (int col = 0; col < 4096; col += 64) {
            check_condition(q4_prompt_split(6656, 4096, row, col) == 6656, "4096-wide projections never cut");
        }
    }
    puts("Q/gate all linear");
    return 0;
}

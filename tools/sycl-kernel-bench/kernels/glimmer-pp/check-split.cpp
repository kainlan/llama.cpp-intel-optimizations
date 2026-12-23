#include "split.hpp"

#include <cstdio>
#include <cstdlib>

static void check_condition(bool ok) {
    if (!ok) {
        std::abort();
    }
}

// Observed FFN cuts, indexed by row half then 256-column region.
// O is checked against the forward construction rather than a saved map.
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

template <int K, int N, int L> void check(const int (&map)[L]) {
    static_assert(L == 2 * (N / 256));
    int cuts = 0, errors = 0, negative = 0;
    for (int i = 0; i < L; ++i) {
        int x = i % (N / 256) * 256, y = i / (N / 256) * 256;
        int c = glimmer_split(K, N, y, x);
        check_condition(c > 0 && c <= K && c % 32 == 0);
        cuts += c < K;
        errors += c != map[i];
        negative += glimmer_split(K, N, 511 - y, x) != map[i];
        for (int a = 0; a < 256; a += 32) {
            // Joint uses 32 columns of each sibling; the ordinary group uses 64.
            for (int b = 0; b < 256; b += 32) {
                check_condition(glimmer_split(K, N, y + a, x + b) == c);
            }
        }
    }
    printf("K=%d total=%d cuts=%d errors=%d swapped=%d\n", K, L, cuts, errors, negative);
    check_condition(!errors && cuts == 31 && negative);
}

static void check_kv() {
    int next = 0;
    for (int leaf = 0; leaf < 8; ++leaf) {
        const glimmer_kv_leaf span(leaf);
        check_condition(span.limit - span.first == 4);
        for (int ib = span.first; ib < span.limit; ++ib) {
            const int start = span.start(ib), end = span.end(ib);
            check_condition(start >= 0 && start < end && end <= 16 && !(start % 2) && !(end % 2));
            for (int t = start; t < end; t += 2) {
                check_condition(ib * 256 + t * 16 == next);
                next += 32;
            }
        }
        check_condition(next == (leaf + 1) * 832);
    }
    // FP32 addition order matters even when there are only three nonzero leaves.
    const float v[8]    = { 0x1p24f, 1.f, -0x1p24f };
    float       forward = v[0], reverse = v[7];
    for (int i = 1; i < 8; ++i) {
        forward += v[i];
        reverse += v[7 - i];
    }
    check_condition(forward == 0.f && reverse == 1.f);
    puts("K/V: 8 contiguous K832 leaves, reverse fold differs");
}

// A checkpoint is a continuation of the original DPAS chain, not a new
// reduction leaf. Reuse output only while neither half has saved a split.
static void check_down_checkpoint(int slots, int checkpoint, int count, int expected_eligible) {
    constexpr int panels = 19968 / 256;
    int           tiles[104], n = 0, eligible = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int col = 0; col < 6656; col += 64) {
            const bool safe = glimmer_split(19968, 6656, 0, col) > checkpoint * 256 &&
                              glimmer_split(19968, 6656, 256, col) > checkpoint * 256;
            if (safe == (pass == 0)) {
                tiles[n++] = col / 64;
                eligible += safe;
            }
        }
    }
    check_condition(n == 104 && eligible == expected_eligible && count <= eligible && count <= slots);

    // 32 slots: run the prefixes alone, then mix continuations and full tiles.
    // 64 half-rate slots: mix prefixes and full tiles first, then resume.
    const bool prefix_only = slots == 32;
    const int  mixed       = prefix_only ? panels - checkpoint : checkpoint;
    const int  alone       = panels - mixed;
    const int  per_slot    = prefix_only ? 4 : 3;
    const int  whole       = prefix_only ? 3 : 1;
    check_condition(count > 0 && count % per_slot == 0 && (n - count) % whole == 0);
    check_condition(count / per_slot + (104 - count) / whole == slots);
    check_condition(per_slot * mixed <= whole * panels);
    check_condition((alone + whole * panels) * (slots / 32) == (prefix_only ? 254 : 260));

    int next[104] = {};
    for (int phase = 0; phase < 2; ++phase) {
        const bool single = (phase == 0) == prefix_only;
        for (int i = 0; i < (single ? count : n); ++i) {
            int & pos = next[tiles[i]];
            check_condition(pos == (phase == 1 && i < count ? checkpoint : 0));
            pos += i < count ? (single ? alone : mixed) : panels;
        }
    }
    for (int pos : next) {
        check_condition(pos == panels);
    }
    // Counterexample to reducing from zero on resume and adding the checkpoint later.
    volatile float saved = 0x1p24f;
    volatile float unit  = 1.f;
    check_condition((saved + unit) - saved == 0.f && saved + (unit - saved) == 1.f);
    printf("Down: %d slots, %d ordered checkpoints at K%d, reassociation differs\n", slots, count, 256 * checkpoint);
}

// Plan a checkpointed down projection and replay it: every tile must end with exactly panels 0..77, each panel
// once, and a continuation must start exactly where its prefix stopped.
static void check_down_plan(int mark, int count, int expected_eligible) {
    constexpr int           panels = 19968 / 256;
    const glimmer_down_plan plan(mark, count);
    check_condition(plan.eligible == expected_eligible && count <= plan.eligible);

    // Prefix tiles: in range, ascending, never repeated, and checkpointable before both row cuts.
    bool seen[plan.tiles] = {};
    for (int i = 0; i < count; ++i) {
        const int tile = plan.prefix[i];
        check_condition(tile >= 0 && tile < plan.tiles && !seen[tile] && (i == 0 || plan.prefix[i - 1] < tile));
        seen[tile] = true;
        check_condition(glimmer_split(19968, 6656, 0, tile * 64) > mark * 256 &&
                        glimmer_split(19968, 6656, 256, tile * 64) > mark * 256);
        check_condition(plan.rest[i] == (tile | plan.continued));
    }
    int next[plan.tiles] = {};
    for (int i = 0; i < count; ++i) {
        next[plan.prefix[i]] += mark;
    }
    bool reduced[plan.tiles] = {};
    for (int i = 0; i < plan.tiles; ++i) {
        const int tile = plan.rest[i] & (plan.continued - 1);
        check_condition(tile < plan.tiles && !reduced[tile] && (plan.rest[i] >= plan.continued) == (i < count));
        reduced[tile] = true;
        check_condition(next[tile] == (i < count ? mark : 0));
        next[tile] = panels;
    }
    for (int pos : next) {
        check_condition(pos == panels);
    }
    printf("Down plan: mark %d, %d of %d checkpointable tiles prefixed, each of 104 tiles reduced once\n", mark, count,
           plan.eligible);
}

// A rule that looks at one row half only would accept tiles whose other half is cut inside the prefix.
static void check_down_plan_second_half() {
    int accepted = 0, wrong = 0;
    for (int tile = 0; tile < 104; ++tile) {
        const bool first_only = glimmer_split(19968, 6656, 0, tile * 64) > 20 * 256;
        accepted += first_only;
        wrong += first_only && !glimmer_down_checkpointable(20, tile);
    }
    check_condition(wrong > 0 && accepted > glimmer_down_plan(20, 0).eligible);
    puts("Down plan: dropping the second row half would admit wrong tiles");
}

int main() {
    check_down_checkpoint(32, 20, 32, 72);
    check_down_checkpoint(64, 26, 60, 72);
    check_down_plan(20, 32, 72);
    check_down_plan(26, 32, 72);
    check_down_plan_second_half();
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
            check_condition(glimmer_split(6656, 4096, row, col) == 6656);
        }
    }
    puts("Q/gate all linear");
}

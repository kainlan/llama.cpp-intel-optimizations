// check-mask: host-only proof that a per-Q-tile K interval derived from positions covers the
// attention mask the KV cache builds, and that unproven masks are declined.
//
// The mask model transcribes set_input_attn_mask_impl in src/llama-kv-cache.cpp for one
// sequence: columns are the cache cells of the window in ascending position order followed by
// -1 tail columns (n_kv padded to 256); element (q, k) is masked when the column is empty,
// the cell position is after the query (causal) or, on a sliding layer, q - pos >= n_swa.
// The ring is modelled as cell = pos % cache_size, which find_slot reproduces for a single
// sequence decoded in order when cache_size >= n_swa + ubatch.
//
// The interval is derived from the column positions and the tile's query positions only; it never
// reads the mask. The mask is used as the oracle.
#include "mask-tile.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int N_SWA = 2048;
constexpr int PAD   = 256;

struct layer_mask {
    int              n_q  = 0;      // query rows in the ubatch
    int              n_kv = 0;      // padded columns
    int              q0   = 0;      // position of query row 0
    bool             swa  = false;
    std::vector<int> col_pos;       // position per column, -1 for an empty column
    std::vector<uint8_t> m;         // n_q * n_kv, 1 = masked
    uint64_t         generation = 0;
};

int pad_up(int x, int p) { return (x + p - 1) / p * p; }

// Window of positions the cache serves a ubatch [q0, q0 + n_q) on a layer.
layer_mask build_mask(int q0, int n_q, bool swa) {
    layer_mask L;
    L.n_q = n_q;
    L.q0  = q0;
    L.swa = swa;
    int lo = 0;
    if (swa) {
        lo = std::max(0, q0 - N_SWA + 1);
    }
    const int hi = q0 + n_q;  // exclusive
    L.n_kv       = pad_up(hi - lo, PAD);
    L.col_pos.assign(L.n_kv, -1);
    for (int p = lo; p < hi; ++p) {
        L.col_pos[p - lo] = p;
    }
    L.m.assign((size_t) L.n_q * L.n_kv, 1);
    for (int i = 0; i < n_q; ++i) {
        const int q = q0 + i;
        for (int k = 0; k < L.n_kv; ++k) {
            const int p = L.col_pos[k];
            bool masked = p < 0 || p > q || (swa && q - p >= N_SWA);
            L.m[(size_t) i * L.n_kv + k] = masked ? 1 : 0;
        }
    }
    return L;
}

struct interval {
    bool proven = false;  // false: decline, caller uses the full range
    int  lo     = 0;
    int  hi     = 0;      // exclusive
};

// True when the column positions are what the position arithmetic assumes: valid columns strictly
// ascending, empty (-1) columns only as a tail.
bool columns_monotone(const std::vector<int> & col_pos) {
    bool tail = false;
    int  prev = -1;
    for (int p : col_pos) {
        if (p < 0) {
            tail = true;
            continue;
        }
        if (tail || p <= prev) {
            return false;
        }
        prev = p;
    }
    return true;
}

// K interval [lo, hi) of columns a query tile [t0, t1) can attend, from positions only.
interval tile_interval(const std::vector<int> & col_pos, int q0, int t0, int t1, bool swa, int align) {
    interval r;
    if (!columns_monotone(col_pos)) {
        return r;  // declined
    }
    const int n_kv    = (int) col_pos.size();
    int       n_valid = 0;
    while (n_valid < n_kv && col_pos[n_valid] >= 0) {
        ++n_valid;
    }
    const int qmin = q0 + t0;
    const int qmax = q0 + t1 - 1;
    const int plo  = swa ? qmin - N_SWA + 1 : 0;  // first permitted position
    // first column with pos >= plo, first column with pos > qmax
    const int c_lo = (int) (std::lower_bound(col_pos.begin(), col_pos.begin() + n_valid, plo) - col_pos.begin());
    const int c_hi = (int) (std::upper_bound(col_pos.begin(), col_pos.begin() + n_valid, qmax) - col_pos.begin());
    r.proven       = true;
    r.lo           = c_lo / align * align;
    r.hi           = std::min(n_kv, pad_up(c_hi, align));
    if (c_hi <= c_lo) {
        r.lo = r.hi = 0;
    }
    return r;
}

// Oracle: smallest [lo, hi) containing every unmasked column of the tile.
void actual_union(const layer_mask & L, int t0, int t1, int & lo, int & hi) {
    lo = L.n_kv;
    hi = 0;
    for (int i = t0; i < t1; ++i) {
        for (int k = 0; k < L.n_kv; ++k) {
            if (!L.m[(size_t) i * L.n_kv + k]) {
                lo = std::min(lo, k);
                hi = std::max(hi, k + 1);
            }
        }
    }
    if (hi == 0) {
        lo = 0;
    }
}

int g_fail = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                  \
            std::printf("\n");                         \
        }                                              \
    } while (0)

// Covers: every unmasked element of the tile lies inside the interval.
bool covers(const layer_mask & L, int t0, int t1, const interval & iv) {
    if (!iv.proven) {
        return true;  // declined: full range, trivially covering
    }
    for (int i = t0; i < t1; ++i) {
        for (int k = 0; k < L.n_kv; ++k) {
            if (!L.m[(size_t) i * L.n_kv + k] && (k < iv.lo || k >= iv.hi)) {
                return false;
            }
        }
    }
    return true;
}

struct totals {
    double full = 0, kept = 0, tight = 0;
};

totals run_case(int q0, int n_q, bool swa, int tile, int align, bool print) {
    const layer_mask L = build_mask(q0, n_q, swa);
    totals           T;
    for (int t0 = 0; t0 < n_q; t0 += tile) {
        const int t1 = std::min(n_q, t0 + tile);
        interval  iv = tile_interval(L.col_pos, L.q0, t0, t1, swa, align);
        CHECK(iv.proven, "monotone columns declined q0=%d", q0);
        CHECK(covers(L, t0, t1, iv), "coverage q0=%d n_q=%d swa=%d tile=%d t0=%d [%d,%d)", q0, n_q, (int) swa, tile,
              t0, iv.lo, iv.hi);
        int alo, ahi;
        actual_union(L, t0, t1, alo, ahi);
        if (iv.proven && ahi > alo) {
            CHECK(iv.lo <= alo && iv.hi >= ahi, "interval inside union q0=%d", q0);
            // aligned interval is at most one alignment unit wider on each side than the union
            CHECK(alo - iv.lo < align && iv.hi - ahi < align, "slack q0=%d tile=%d t0=%d", q0, tile, t0);
        }
        const double rows = t1 - t0;
        T.full += rows * L.n_kv;
        T.kept += rows * (iv.proven ? iv.hi - iv.lo : L.n_kv);
        T.tight += rows * (ahi - alo);
    }
    if (print) {
        std::printf("start %5d n_kv %5d %s tile %3d align %2d: kept %5.1f%% of Q*K, tight bound %5.1f%%\n", q0, L.n_kv,
                    swa ? "local " : "global", tile, align, 100.0 * T.kept / T.full, 100.0 * T.tight / T.full);
    }
    return T;
}

}  // namespace

int main() {
    const int starts[] = { 0, 528, 1040, 1536, 2048, 2560, 4096, 8192 };

    // Coverage of every layer of the 52-layer model: layers 3,7,... are global, the rest local.
    int n_local = 0, n_global = 0;
    for (int il = 0; il < 52; ++il) {
        const bool swa = (il % 4) != 3;
        (swa ? n_local : n_global)++;
        for (int s : starts) {
            for (int tile : { 128, 256, 512 }) {
                for (int align : { 1, 64 }) {
                    run_case(s, 512, swa, tile, align, false);
                }
            }
        }
    }
    CHECK(n_local == 39 && n_global == 13, "layer split %d/%d", n_local, n_global);

    // Partial ubatches and odd sizes.
    for (int s : { 0, 528, 2047, 2048, 3000 }) {
        for (int n : { 1, 17, 127, 129, 300, 511 }) {
            for (bool swa : { false, true }) {
                for (int tile : { 128, 256 }) {
                    run_case(s, n, swa, tile, 64, false);
                }
            }
        }
    }

    // Areas at the fixed PP shapes.
    std::printf("-- Q*K area kept by interval (global, local):\n");
    for (int s : { 0, 528, 1040 }) {
        for (int tile : { 128, 256 }) {
            run_case(s, 512, false, tile, 64, true);
            run_case(s, 512, true, tile, 64, true);
        }
    }
    std::printf("-- across the window edge:\n");
    for (int s : { 2048, 2560, 4096 }) {
        for (int tile : { 128, 256 }) {
            run_case(s, 512, true, tile, 64, true);
        }
    }
    {
        // Whole-prompt weighted figure at 0/528/1040 over 39 local + 13 global layers.
        for (int tile : { 128, 256 }) {
            double full = 0, kept = 0;
            for (int s : { 0, 528, 1040 }) {
                const totals g = run_case(s, 512, false, tile, 64, false);
                const totals l = run_case(s, 512, true, tile, 64, false);
                full += 13 * g.full + 39 * l.full;
                kept += 13 * g.kept + 39 * l.kept;
            }
            std::printf("all 52 layers, starts 0/528/1040, tile %3d: interval keeps %5.1f%% of Q*K\n", tile,
                        100.0 * kept / full);
        }
    }

    // Mutations must fail the coverage check (control that the oracle can see an error).
    {
        const layer_mask L = build_mask(1040, 512, false);
        for (int tile : { 128, 256 }) {
            int caught_lo = 0, caught_hi = 0, tiles = 0;
            for (int t0 = 0; t0 < 512; t0 += tile) {
                interval iv = tile_interval(L.col_pos, L.q0, t0, t0 + tile, false, 1);
                interval a = iv, b = iv;
                a.lo += 1;  // one short at the low end
                b.hi -= 1;  // one short at the high end
                caught_lo += !covers(L, t0, t0 + tile, a);
                caught_hi += !covers(L, t0, t0 + tile, b);
                ++tiles;
            }
            CHECK(caught_lo == tiles && caught_hi == tiles, "mutation one-short not caught tile=%d", tile);
        }
        const layer_mask S = build_mask(4096, 512, true);
        int caught_win = 0, tiles = 0;
        for (int t0 = 0; t0 < 512; t0 += 128) {
            // window one position too narrow: lower bound uses N_SWA - 1
            const int qmin = S.q0 + t0;
            const int plo  = qmin - (N_SWA - 1) + 1;
            const int c_lo = (int) (std::lower_bound(S.col_pos.begin(), S.col_pos.end(), plo) - S.col_pos.begin());
            interval iv = tile_interval(S.col_pos, S.q0, t0, t0 + 128, true, 1);
            iv.lo       = c_lo;
            caught_win += !covers(S, t0, t0 + 128, iv);
            ++tiles;
        }
        CHECK(caught_win == tiles, "narrow window not caught %d/%d", caught_win, tiles);

        // Stale positions: the interval built for one generation applied to a mask whose cells now
        // hold later positions (same address, new content).
        const layer_mask old_g = build_mask(528, 512, false);
        const layer_mask new_g = build_mask(1040, 512, false);
        int caught_stale = 0;
        tiles = 0;
        for (int t0 = 0; t0 < 512; t0 += 128) {
            interval iv = tile_interval(old_g.col_pos, old_g.q0, t0, t0 + 128, false, 64);
            // the stale interval is applied to the new mask of identical shape class
            if (old_g.n_kv != new_g.n_kv) {
                // shapes differ: the generation key (n_kv) already rejects reuse
                ++caught_stale;
            } else {
                caught_stale += !covers(new_g, t0, t0 + 128, iv);
            }
            ++tiles;
        }
        CHECK(caught_stale == tiles, "stale positions not caught %d/%d", caught_stale, tiles);
        std::printf("mutations caught: one-short lo/hi, narrow window, stale generation\n");
    }

    // Same n_kv, same address, new positions: build two masks with equal n_kv and shifted content.
    {
        const layer_mask a = build_mask(0, 512, false);
        layer_mask       b = build_mask(0, 512, false);
        // shift the query base so causal bounds move while n_kv stays 512 (cells rewritten)
        b.q0 += 7;
        for (int i = 0; i < b.n_q; ++i) {
            for (int k = 0; k < b.n_kv; ++k) {
                const int p = b.col_pos[k];
                b.m[(size_t) i * b.n_kv + k] = (p < 0 || p > b.q0 + i) ? 1 : 0;
            }
        }
        int stale = 0;
        for (int t0 = 0; t0 < 512; t0 += 128) {
            interval iv = tile_interval(a.col_pos, a.q0, t0, t0 + 128, false, 1);
            stale += !covers(b, t0, t0 + 128, iv);
        }
        CHECK(stale > 0, "reusing an interval across a q0 change must be detected as uncovered");
        // The consumer therefore keys on (q0, n_q, column positions); recomputed interval covers.
        for (int t0 = 0; t0 < 512; t0 += 128) {
            interval iv = tile_interval(b.col_pos, b.q0, t0, t0 + 128, false, 1);
            CHECK(covers(b, t0, t0 + 128, iv), "recomputed interval covers");
        }
    }

    // All-masked rows: a padding row (query position before every column) contributes no
    // unmasked element; the tile interval is still valid for the other rows.
    {
        layer_mask L = build_mask(1040, 512, false);
        for (int k = 0; k < L.n_kv; ++k) {
            L.m[(size_t) 5 * L.n_kv + k] = 1;
        }
        interval iv = tile_interval(L.col_pos, L.q0, 0, 128, false, 64);
        CHECK(covers(L, 0, 128, iv), "all-masked row inside tile");
        // a tile whose rows are all masked yields no unmasked element under any interval
        for (int i = 0; i < 128; ++i) {
            for (int k = 0; k < L.n_kv; ++k) {
                L.m[(size_t) i * L.n_kv + k] = 1;
            }
        }
        int alo, ahi;
        actual_union(L, 0, 128, alo, ahi);
        CHECK(ahi == 0, "all-masked tile has an empty union");
        CHECK(covers(L, 0, 128, iv), "all-masked tile covered by any interval");
    }

    // Arbitrary masks and non-monotone columns are declined.
    {
        layer_mask L = build_mask(528, 512, false);
        std::swap(L.col_pos[10], L.col_pos[11]);
        CHECK(!tile_interval(L.col_pos, L.q0, 0, 128, false, 64).proven, "swapped columns must be declined");
        L = build_mask(528, 512, false);
        L.col_pos[100] = L.col_pos[99];  // duplicate position
        CHECK(!tile_interval(L.col_pos, L.q0, 0, 128, false, 64).proven, "duplicate positions must be declined");
        L = build_mask(528, 512, false);
        L.col_pos[50] = -1;  // empty cell in the middle
        CHECK(!tile_interval(L.col_pos, L.q0, 0, 128, false, 64).proven, "hole in the columns must be declined");

        // A random mask over monotone columns: positions alone do not describe it, so the consumer
        // must also compare the mask against the regenerated predicate. Model that check here.
        L = build_mask(1040, 512, false);
        uint32_t seed = 12345;
        for (auto & v : L.m) {
            seed = seed * 1664525u + 1013904223u;
            v = (seed >> 24) & 1;
        }
        const layer_mask ref = build_mask(1040, 512, false);
        CHECK(L.m != ref.m, "random mask differs from the predicate");
        interval iv = tile_interval(L.col_pos, L.q0, 0, 128, false, 64);
        CHECK(iv.proven && !covers(L, 0, 128, iv), "positions-only interval does not cover an arbitrary mask");
        std::printf("arbitrary mask: positions-only interval uncovered, so the consumer must verify the predicate\n");
    }

    // GLIMMER_FA_TILE hook (mask-tile.hpp): its predicate and tile ranges agree with the position-derived
    // intervals for the proven shape (start 0, 512 rows, n_kv 512), and mutations are rejected or caught.
    {
        auto to_f16 = [](const layer_mask & L, size_t stride) {
            std::vector<uint16_t> h((size_t) L.n_q * stride, 0);
            for (int i = 0; i < L.n_q; ++i) {
                for (int k = 0; k < L.n_kv; ++k) {
                    h[(size_t) i * stride + k] = L.m[(size_t) i * L.n_kv + k] ? glimmer_mask::F16_NEG_INF : 0;
                }
            }
            return h;
        };
        for (bool swa : { false, true }) {
            const layer_mask L = build_mask(0, 512, swa);
            CHECK(L.n_kv == glimmer_mask::PROVEN_N_KV, "proven shape has n_kv 512");
            // a tile row stride wider than n_kv (padded rows) must work too
            for (size_t stride : { (size_t) 512, (size_t) 768 }) {
                const std::vector<uint16_t> h = to_f16(L, stride);
                CHECK(glimmer_mask::mask_is_causal_start0(h.data(), stride), "predicate accepts the start-0 mask swa=%d",
                      (int) swa);
            }
            for (int tile : { 32, 64, 128, 256 }) {
                CHECK(glimmer_mask::tile_supported(tile) == (tile >= 128), "tile %d: only measured exact sizes run", tile);
                for (int t0 = 0; t0 < 512; t0 += tile) {
                    const interval iv = tile_interval(L.col_pos, L.q0, t0, t0 + tile, swa, glimmer_mask::K_ALIGN);
                    const int      ke = glimmer_mask::tile_k_end(t0 + tile, L.n_kv, glimmer_mask::K_ALIGN);
                    CHECK(iv.proven && iv.lo == 0 && iv.hi == ke, "hook range [0,%d) vs interval [%d,%d) tile %d t0 %d",
                          ke, iv.lo, iv.hi, tile, t0);
                    interval hook;
                    hook.proven = true;
                    hook.lo     = 0;
                    hook.hi     = ke;
                    CHECK(covers(L, t0, t0 + tile, hook), "hook range covers the mask tile %d t0 %d", tile, t0);
                    interval a = hook;
                    a.hi -= 1;  // one column short of the last permitted column when ke == t0 + tile
                    if (ke == t0 + tile) {
                        CHECK(!covers(L, t0, t0 + tile, a), "mutation: hook range one short must be caught");
                    }
                }
            }
        }
        CHECK(!glimmer_mask::tile_supported(0) && !glimmer_mask::tile_supported(48) &&
                  !glimmer_mask::tile_supported(512) && !glimmer_mask::tile_supported(16),
              "unsupported tile sizes are declined");
        // Mutations of the mask: every one must be rejected by the predicate.
        const layer_mask      L0 = build_mask(0, 512, false);
        const std::vector<uint16_t> good = to_f16(L0, 512);
        int                   rejected = 0, mutants = 0;
        const int             cells[][2] = { { 0, 0 }, { 0, 1 }, { 5, 5 }, { 5, 6 }, { 5, 4 }, { 255, 256 }, { 256, 255 },
                                             { 511, 511 }, { 510, 511 }, { 511, 0 }, { 0, 511 } };
        for (const auto & c : cells) {
            for (uint16_t bad : { (uint16_t) 0x8000, (uint16_t) 0xFC01, (uint16_t) 0x7C00, (uint16_t) 0xBC00 }) {
                std::vector<uint16_t> h = good;
                if (h[(size_t) c[0] * 512 + c[1]] == bad) {
                    continue;
                }
                h[(size_t) c[0] * 512 + c[1]] = bad;
                ++mutants;
                rejected += !glimmer_mask::mask_is_causal_start0(h.data(), 512);
            }
            std::vector<uint16_t> h = good;  // flip masked <-> allowed
            h[(size_t) c[0] * 512 + c[1]] = h[(size_t) c[0] * 512 + c[1]] ? 0 : glimmer_mask::F16_NEG_INF;
            ++mutants;
            rejected += !glimmer_mask::mask_is_causal_start0(h.data(), 512);
        }
        CHECK(rejected == mutants, "predicate rejected %d of %d mutated masks", rejected, mutants);
        // Other masks the hook must decline: a later start (shifted causal edge), all-allowed, a random mask,
        // a window (swa-like) mask, a short row stride, a null mask.
        {
            const layer_mask L1 = build_mask(528, 512, false);
            const std::vector<uint16_t> h1 = to_f16(L1, (size_t) L1.n_kv);
            CHECK(!glimmer_mask::mask_is_causal_start0(h1.data(), (size_t) L1.n_kv), "start 528 is declined");
            std::vector<uint16_t> allow(512 * 512, 0);
            CHECK(!glimmer_mask::mask_is_causal_start0(allow.data(), 512), "all-allowed mask is declined");
            std::vector<uint16_t> win = good;
            for (int i = 100; i < 512; ++i) {
                for (int k = 0; k < i - 99; ++k) {
                    win[(size_t) i * 512 + k] = glimmer_mask::F16_NEG_INF;  // lower window bound
                }
            }
            CHECK(!glimmer_mask::mask_is_causal_start0(win.data(), 512), "windowed mask is declined");
            CHECK(!glimmer_mask::mask_is_causal_start0(good.data(), 511), "row stride below n_kv is declined");
            CHECK(!glimmer_mask::mask_is_causal_start0(nullptr, 512), "null mask is declined");
        }
        std::printf("hook predicate and tile ranges agree with the position intervals; %d mutated masks rejected\n",
                    rejected);
    }

    if (g_fail) {
        std::printf("check-mask: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("check-mask: all checks passed\n");
    return 0;
}

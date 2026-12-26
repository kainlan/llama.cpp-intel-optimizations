// Host-only checks of the Q4_K int4 few-row route (llama.cpp-54rz): the switch, the one-scale record made from the
// pieces of an upload, the split table, the scratch layout, the activation scale, and the kernel's thread program over
// host operations. The program is compared bit for bit with a reference that sums in the order the program states, and
// row r of an M-row product with the one-row product of that row, for every M and every split. No device.
#include "q4-int4-plan.hpp"
#include "q4-int4-tile.hpp"

#define GGML_COMMON_DECL_C  // block.d and block.dmin, as ggml-quants.c reads them
#include "ggml-common.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// ggml-base exports it (ggml-quants.c); its header is private to ggml.
extern "C" void dequantize_row_q4_K(const block_q4_K * x, float * y, int64_t k);

static int failures = 0;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            if (++failures <= 20) {                             \
                std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
                std::printf(__VA_ARGS__);                       \
                std::printf("\n");                              \
            }                                                   \
        }                                                       \
    } while (0)

static constexpr int    QK          = ggml_sycl_q4_int4_qk;
static constexpr int    ROWS_MAX    = ggml_sycl_q4_int4_rows_max;
static constexpr size_t BLOCK_BYTES = ggml_sycl_q4_int4_block_bytes;

static_assert(sizeof(block_q4_K) == BLOCK_BYTES, "the scanner's block size is not block_q4_K's");

static void check_switch() {
    CHECK(ggml_sycl_q4_int4_parse_switch(nullptr) == GGML_SYCL_Q4_INT4_SWITCH_UNSET, "unset");
    CHECK(ggml_sycl_q4_int4_parse_switch("") == GGML_SYCL_Q4_INT4_SWITCH_UNSET, "empty");
    CHECK(ggml_sycl_q4_int4_parse_switch("0") == GGML_SYCL_Q4_INT4_SWITCH_OFF, "0");
    CHECK(ggml_sycl_q4_int4_parse_switch("1") == GGML_SYCL_Q4_INT4_SWITCH_ON, "1");
    for (const char * bad : { "2", "on", "true", "01", "10", " 1", "1 " }) {
        CHECK(ggml_sycl_q4_int4_parse_switch(bad) == GGML_SYCL_Q4_INT4_SWITCH_BAD, "'%s'", bad);
    }
    // "1" and "0" decide; anything else takes the default.
    CHECK(ggml_sycl_q4_int4_switch_on(GGML_SYCL_Q4_INT4_SWITCH_ON), "1 is on");
    CHECK(!ggml_sycl_q4_int4_switch_on(GGML_SYCL_Q4_INT4_SWITCH_OFF), "0 is off");
    CHECK(ggml_sycl_q4_int4_switch_on(GGML_SYCL_Q4_INT4_SWITCH_UNSET) == ggml_sycl_q4_int4_default_on, "unset");
    CHECK(ggml_sycl_q4_int4_switch_on(GGML_SYCL_Q4_INT4_SWITCH_BAD) == ggml_sycl_q4_int4_default_on, "bad value");
}

// The 12 scale bytes with all 8 sub-scales sc and all 8 sub-mins mn.
static void set_codes(uint8_t * scales, int sc, int mn) {
    for (int j = 0; j < 4; ++j) {
        scales[j]     = (uint8_t) ((sc & 63) | (((sc >> 4) & 3) << 6));
        scales[j + 4] = (uint8_t) ((mn & 63) | (((mn >> 4) & 3) << 6));
        scales[j + 8] = (uint8_t) ((sc & 0xF) | ((mn & 0xF) << 4));
    }
}

// Whether ggml decodes one scale and one minimum for all 8 sub-blocks. With d = dmin = 1, a zero nibble decodes to
// -min and a nibble of 1 to scale - min.
static bool uniform_by_ggml(const uint8_t * scales) {
    block_q4_K b;
    std::memset(&b, 0, sizeof(b));
    b.d    = ggml_fp32_to_fp16(1.f);
    b.dmin = ggml_fp32_to_fp16(1.f);
    std::memcpy(b.scales, scales, sizeof(b.scales));
    float zero[QK], one[QK];
    dequantize_row_q4_K(&b, zero, QK);
    std::memset(b.qs, 0x11, sizeof(b.qs));
    dequantize_row_q4_K(&b, one, QK);
    for (int k = 32; k < QK; k += 32) {
        if (zero[k] != zero[0] || one[k] - zero[k] != one[0] - zero[0]) {
            return false;
        }
    }
    return true;
}

static void check_block_uniform() {
    size_t wrong = 0, mixed = 0, cases = 0;
    auto   one = [&](const uint8_t * scales) {
        const bool want = uniform_by_ggml(scales);
        wrong += ggml_sycl_q4_int4_block_uniform(scales) != want;
        mixed += !want;
        ++cases;
    };
    uint8_t s[12];
    // Every pair of codes, and every single-bit change of each: the 96 bits are the 16 codes.
    for (int sc = 0; sc < 64; ++sc) {
        for (int mn = 0; mn < 64; ++mn) {
            set_codes(s, sc, mn);
            CHECK(ggml_sycl_q4_int4_block_uniform(s), "sc=%d mn=%d refused", sc, mn);
            one(s);
            for (int bit = 0; bit < 96; ++bit) {
                s[bit / 8] ^= (uint8_t) (1 << (bit % 8));
                one(s);
                s[bit / 8] ^= (uint8_t) (1 << (bit % 8));
            }
        }
    }
    CHECK(mixed == 4096u * 96u, "%zu of the changed blocks are mixed", mixed);
    std::mt19937 rng(5);
    for (int i = 0; i < 20000; ++i) {
        for (uint8_t & v : s) {
            v = (uint8_t) rng();
        }
        one(s);
    }
    CHECK(wrong == 0, "block_uniform differs from ggml's decoding for %zu of %zu blocks", wrong, cases);
    std::printf("one-scale block test: %zu blocks against ggml's decoding, %zu of them mixed\n", cases, mixed);
}

// Feeds `bytes` in pieces of `piece` bytes (0: random sizes).
static void feed_all(ggml_sycl_q4_int4_scan & scan, const std::vector<uint8_t> & bytes, size_t piece) {
    std::mt19937 rng(17);
    for (size_t at = 0; at < bytes.size();) {
        const size_t n = std::min(bytes.size() - at, piece ? piece : 1 + rng() % 400);
        scan.feed(bytes.data() + at, at, n, bytes.size());
        at += n;
    }
}

static void check_scan() {
    const size_t         blocks = 40;
    std::vector<uint8_t> uniform(blocks * BLOCK_BYTES, 0x5a);
    for (size_t b = 0; b < blocks; ++b) {
        set_codes(uniform.data() + b * BLOCK_BYTES + 4, (int) (b * 7 % 64), (int) (b * 11 % 64));
    }
    using state           = ggml_sycl_q4_int4_scan;
    const size_t pieces[] = { uniform.size(), 1, 7, 15, 16, 17, 143, 144, 145, 1000, 0 };
    for (size_t piece : pieces) {
        state scan;
        CHECK(!scan.uniform(), "an empty record is uniform");
        feed_all(scan, uniform, piece);
        CHECK(scan.at == state::UNIFORM, "piece %zu: state %d", piece, (int) scan.at);
        for (size_t bad : { (size_t) 0, blocks / 2, blocks - 1 }) {
            // The last scale byte of the header: a piece boundary before it must not hide it.
            std::vector<uint8_t> m = uniform;
            m[bad * BLOCK_BYTES + 15] ^= 0x10;
            state s;
            feed_all(s, m, piece);
            CHECK(s.at == state::MIXED, "piece %zu, block %zu broken: state %d", piece, bad, (int) s.at);
            feed_all(s, uniform, piece);
            CHECK(s.at == state::UNIFORM, "a whole re-upload after a mixed one: state %d", (int) s.at);
        }
    }
    const uint8_t * d = uniform.data();
    const size_t    n = uniform.size();
    {
        state s;
        s.feed(d, 0, 1000, n);
        CHECK(s.at == state::PARTIAL && !s.uniform(), "part of a weight: state %d", (int) s.at);
        s.feed(d + 1100, 1100, n - 1100, n);
        CHECK(s.at == state::BROKEN, "a gap: state %d", (int) s.at);
        s.feed(d + 1000, 1000, n - 1000, n);
        CHECK(s.at == state::BROKEN, "the missing piece afterwards: state %d", (int) s.at);
        s.feed(d, 0, n, n);
        CHECK(s.at == state::UNIFORM, "whole again: state %d", (int) s.at);
        s.feed(d + 144, 144, 144, n);
        CHECK(s.at == state::BROKEN, "a write into the middle: state %d", (int) s.at);
    }
    {
        state s;
        s.feed(d, 0, n, n);
        s.feed(d, 0, 144, n);
        CHECK(s.at == state::PARTIAL, "a new write of the first block only: state %d", (int) s.at);
        s.invalidate();
        s.feed(d + 144, 144, n - 144, n);
        CHECK(s.at == state::BROKEN, "the rest after invalidate: state %d", (int) s.at);
    }
    {
        state s;
        s.feed(nullptr, 0, n, n);
        CHECK(s.at == state::BROKEN, "no bytes: state %d", (int) s.at);
        state odd;
        odd.feed(d, 0, n - 1, n - 1);
        CHECK(odd.at == state::BROKEN, "not whole blocks: state %d", (int) odd.at);
        state big;
        big.feed(d, 0, n, n - 144);
        CHECK(big.at == state::BROKEN, "more bytes than the weight: state %d", (int) big.at);
    }
}

static void check_rounding() {
    size_t tested = 0, bad = 0;
    auto   one = [&](float x) {
        const float want = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
        bad += ggml_sycl_q4_int4_fp16_round(x) != want;
        ++tested;
    };
    // Every positive finite fp16 value, the midpoint to the next one and the floats on either side of it.
    for (uint32_t h = 0; h < 0x7bff; ++h) {
        const float lo = ggml_fp16_to_fp32((ggml_fp16_t) h), hi = ggml_fp16_to_fp32((ggml_fp16_t) (h + 1));
        const float mid = lo + (hi - lo) / 2;
        one(lo);
        one(mid);
        one(std::nextafter(mid, 0.f));
        one(std::nextafter(mid, 1e9f));
    }
    CHECK(bad == 0, "fp16 rounding differs from ggml for %zu of %zu values", bad, tested);
    CHECK(ggml_sycl_q4_int4_row_scale(0.f) == 0x1p-24f, "scale of a zero row %a", ggml_sycl_q4_int4_row_scale(0.f));
    CHECK(ggml_sycl_q4_int4_row_scale(127.f) == 1.f, "scale of amax 127 %a", ggml_sycl_q4_int4_row_scale(127.f));
}

static void check_split() {
    size_t cases = 0;
    for (int k = QK; k <= 19968; k += QK) {
        for (int n : { 16, 32, 4096, 6656, 19968, 32768 }) {
            for (int rows = 1; rows <= ROWS_MAX; ++rows) {
                const ggml_sycl_q4_int4_split s      = ggml_sycl_q4_int4_pick_split(k, n, rows);
                const int                     chunks = ggml_sycl_q4_int4_chunks(k);
                const int                     bytes  = chunks * ggml_sycl_q4_int4_groups(rows) * 512;
                CHECK(s.parts >= 1 && s.parts <= chunks && s.prefetch >= 0, "k=%d n=%d rows=%d: parts %d of %d", k, n,
                      rows, s.parts, chunks);
                CHECK(bytes <= s.parts * 4096, "k=%d n=%d rows=%d: %d B of SLM for %d threads", k, n, rows, bytes,
                      s.parts);
                ++cases;
            }
        }
    }
    std::printf("split table: %zu shape and row cases\n", cases);
}

static void check_scratch_layout() {
    for (int k : { 256, 512, 4096, 6656, 19968 }) {
        for (int rows = 1; rows <= ROWS_MAX; ++rows) {
            const ggml_sycl_q4_int4_scratch s  = ggml_sycl_q4_int4_scratch_layout(k, rows);
            const size_t                    mr = 8 * (size_t) ggml_sycl_q4_int4_groups(rows);
            const size_t                    kb = (size_t) k / QK;
            CHECK(s.sa >= (size_t) rows * k && s.sum >= s.sa + mr * 4 && s.block_max >= s.sum + kb * mr * 4 &&
                      s.bytes >= s.block_max + rows * kb * 4,
                  "k=%d rows=%d: regions overlap", k, rows);
            CHECK(((s.sa | s.sum | s.block_max | s.bytes) & 63) == 0, "k=%d rows=%d: not 64-byte aligned", k, rows);
            // The Q8_1 buffer holds 9/8 bytes a column a row; a pass fits what 8 rows of the same width take there.
            CHECK(s.bytes <= (size_t) (rows < 8 ? 8 : rows) * k * 9 / 8, "k=%d rows=%d: %zu bytes", k, rows, s.bytes);
        }
    }
}

// ---- the thread program over host operations -----------------------------------------------------------------

struct host_activations {
    int                 rows, k, mr;
    std::vector<int8_t> q;    // [rows][k]
    std::vector<float>  sa;   // [mr]
    std::vector<float>  sum;  // [k / 256][mr]
};

// The arithmetic of the two rounding kernels. Padding rows of sa and sum are NaN: the device leaves them unwritten.
static host_activations round_rows(const float * x, int rows, int k) {
    host_activations a;
    a.rows = rows;
    a.k    = k;
    a.mr   = 8 * ggml_sycl_q4_int4_groups(rows);
    a.q.assign((size_t) rows * k, 0);
    a.sa.assign(a.mr, std::numeric_limits<float>::quiet_NaN());
    a.sum.assign((size_t) (k / QK) * a.mr, std::numeric_limits<float>::quiet_NaN());
    for (int r = 0; r < rows; ++r) {
        const float * row  = x + (size_t) r * k;
        float         amax = 0.f;
        for (int i = 0; i < k; ++i) {
            amax = std::fmax(amax, std::fabs(row[i]));
        }
        const float s = ggml_sycl_q4_int4_row_scale(amax);
        a.sa[r]       = s;
        for (int ib = 0; ib < k / QK; ++ib) {
            int acc = 0;
            for (int i = ib * QK; i < (ib + 1) * QK; ++i) {
                const float v           = std::min(127.f, std::max(-127.f, std::nearbyint(row[i] / s)));
                a.q[(size_t) r * k + i] = (int8_t) v;
                acc += (int) v;
            }
            a.sum[(size_t) ib * a.mr + r] = (float) acc;
        }
    }
    return a;
}

// The 2D block loads, the dpas and the SLM of the device kernel in plain C++, with the same out-of-surface rules (a
// load reads zero, a store writes nothing).
struct host_ops {
    const block_q4_K * w;
    const int8_t *     aq;
    const float *      sum;
    const float *      sa;
    float *            out;  // [rows][n]
    float *            slm;  // [chunks][G][128]
    int                k, n, rows, mr, col;

    struct Block {
        uint32_t hdr[64];
        uint32_t pay[8][64];
    };

    struct Nib {
        uint32_t v[128];  // [8 dwords of columns][16 outputs]
    };

    struct ATile {
        uint32_t v[128];  // [2 halves of 32 columns][8 rows][8 dwords]
    };

    struct Acc {
        int32_t v[128] = {};  // [8 rows][16 outputs]
    };

    struct Sum {
        float v[8];
    };

    struct Scale {
        float s[16], mm[16];
    };

    struct F {
        float v[128];  // [8 rows][16 outputs]
    };

    int blocks() const { return k / QK; }

    // Transposed 2D load of 4 dword columns x 16 rows of the weight: to[c * 16 + r].
    void load_t(uint32_t * to, int x) const {
        const int        row_dw = blocks() * ggml_sycl_q4_int4::BLOCK_DW;
        const uint32_t * base   = reinterpret_cast<const uint32_t *>(w);
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 16; ++r) {
                const bool in  = x + c < row_dw && col + r < n;
                to[c * 16 + r] = in ? base[(size_t) (col + r) * row_dw + x + c] : 0u;
            }
        }
    }

    void load(Block & b, int ib) const {
        load_t(b.hdr, ib * ggml_sycl_q4_int4::BLOCK_DW);
        for (int u = 0; u < 8; ++u) {
            load_t(b.pay[u], ib * ggml_sycl_q4_int4::BLOCK_DW + 4 + 4 * u);
        }
    }

    void fetch_ahead(int, int) const {}

    void nibbles(const Block & b, int c, Nib & lo, Nib & hi) const {
        for (int i = 0; i < 128; ++i) {
            const uint32_t words = b.pay[2 * c + i / 64][i % 64];
            lo.v[i]              = words & 0x0f0f0f0fu;
            hi.v[i]              = (words >> 4) & 0x0f0f0f0fu;
        }
    }

    // Two blocks of 8 dwords x 8 rows of the int8 activations (k bytes a row), side by side.
    void load_a(ATile & a, int ib, int c, int g) const {
        const int x = ib * (QK / 4) + 16 * c, y = 8 * g;
        for (int b = 0; b < 2; ++b) {
            for (int r = 0; r < 8; ++r) {
                for (int d = 0; d < 8; ++d) {
                    uint32_t v = 0;
                    if (y + r < rows && (x + 8 * b + d) * 4 < k) {
                        std::memcpy(&v, aq + (size_t) (y + r) * k + (size_t) (x + 8 * b + d) * 4, 4);
                    }
                    a.v[b * 64 + r * 8 + d] = v;
                }
            }
        }
    }

    // dpas.8x8 of signed bytes: C[r][o] += sum over d < 8, j < 4 of A[r][d] byte j * B[d][o] byte j.
    template <int Half> void dpas(Acc & c, const Nib & b, const ATile & a, bool first) const {
        for (int r = 0; r < 8; ++r) {
            for (int o = 0; o < 16; ++o) {
                int32_t s = first ? 0 : c.v[r * 16 + o];
                for (int d = 0; d < 8; ++d) {
                    for (int j = 0; j < 4; ++j) {
                        const int8_t av = (int8_t) (a.v[Half * 64 + r * 8 + d] >> (8 * j));
                        const int8_t bv = (int8_t) (b.v[d * 16 + o] >> (8 * j));
                        s += (int32_t) av * (int32_t) bv;
                    }
                }
                c.v[r * 16 + o] = s;
            }
        }
    }

    void scales(const Block & b, Scale & s) const {
        for (int o = 0; o < 16; ++o) {
            const uint32_t dm = b.hdr[o];
            s.s[o]            = ggml_fp16_to_fp32((ggml_fp16_t) (dm & 0xffffu)) * (float) (b.hdr[16 + o] & 63u);
            s.mm[o]           = ggml_fp16_to_fp32((ggml_fp16_t) (dm >> 16)) * (float) (b.hdr[32 + o] & 63u);
        }
    }

    void load_sum(Sum & s, int ib, int g) const { std::memcpy(s.v, sum + (size_t) ib * mr + 8 * g, sizeof(s.v)); }

    void zero(F & f) const {
        for (float & v : f.v) {
            v = 0.f;
        }
    }

    void add(F & f, const Acc & acc, const Scale & s, const Sum & sm) const {
        for (int r = 0; r < 8; ++r) {
            for (int o = 0; o < 16; ++o) {
                float & v = f.v[r * 16 + o];
                v         = std::fma((float) acc.v[r * 16 + o], s.s[o], v);
                v         = std::fma(sm.v[r], -s.mm[o], v);
            }
        }
    }

    void put(int chunk, int g, int G, const F & f) const {
        std::memcpy(slm + (size_t) (chunk * G + g) * 128, f.v, sizeof(f.v));
    }

    void barrier() const {}

    void get(F & f, int chunk, int g, int G) const {
        std::memcpy(f.v, slm + (size_t) (chunk * G + g) * 128, sizeof(f.v));
    }

    void add_chunk(F & f, int chunk, int g, int G) const {
        for (int i = 0; i < 128; ++i) {
            f.v[i] += slm[(size_t) (chunk * G + g) * 128 + i];
        }
    }

    void store(const F & f, int g) const {
        for (int r = 0; r < 8 && 8 * g + r < rows; ++r) {
            for (int o = 0; o < 16 && col + o < n; ++o) {
                out[(size_t) (8 * g + r) * n + col + o] = f.v[r * 16 + o] * sa[8 * g + r];
            }
        }
    }
};

template <int G> static void host_tiles(host_ops o, int parts) {
    for (int t = 0; t < o.n / 16; ++t) {
        std::vector<float> slm((size_t) ggml_sycl_q4_int4_chunks_max * G * 128,
                               std::numeric_limits<float>::quiet_NaN());
        o.slm = slm.data();
        o.col = 16 * t;
        // A barrier is nothing on the host, so part 0, which reads the other parts' sums, runs last.
        for (int p = parts - 1; p >= 0; --p) {
            ggml_sycl_q4_int4::tile_run<G, ggml_sycl_q4_int4::double_buffered(G)>(o, p, parts);
        }
    }
}

static std::vector<float> host_product(const std::vector<block_q4_K> & w,
                                       const float *                   x,
                                       int                             rows,
                                       int                             k,
                                       int                             n,
                                       int                             parts) {
    const host_activations a = round_rows(x, rows, k);
    std::vector<float>     out((size_t) rows * n, std::numeric_limits<float>::quiet_NaN());
    host_ops o{ w.data(), a.q.data(), a.sum.data(), a.sa.data(), out.data(), nullptr, k, n, rows, a.mr, 0 };
    switch (ggml_sycl_q4_int4_groups(rows)) {
        case 1:
            host_tiles<1>(o, parts);
            break;
        case 2:
            host_tiles<2>(o, parts);
            break;
        case 3:
            host_tiles<3>(o, parts);
            break;
        case 4:
            host_tiles<4>(o, parts);
            break;
        case 5:
            host_tiles<5>(o, parts);
            break;
        case 6:
            host_tiles<6>(o, parts);
            break;
        case 7:
            host_tiles<7>(o, parts);
            break;
        default:
            host_tiles<8>(o, parts);
            break;
    }
    return out;
}

// One row in the stated order: each chunk of blocks summed from zero, the chunk sums added in their order, the row
// scale once.
static std::vector<float> reference_row(const std::vector<block_q4_K> & w, const float * x, int k, int n) {
    const host_activations a      = round_rows(x, 1, k);
    const int              kb     = k / QK;
    const int              chunks = ggml_sycl_q4_int4_chunks(k);
    std::vector<float>     out(n);
    for (int o = 0; o < n; ++o) {
        float total = 0.f;
        for (int c = 0; c < chunks; ++c) {
            float f = 0.f;
            for (int ib = c * kb / chunks; ib < (c + 1) * kb / chunks; ++ib) {
                const block_q4_K & b   = w[(size_t) o * kb + ib];
                int32_t            dot = 0;
                for (int g = 0; g < 4; ++g) {
                    for (int l = 0; l < 32; ++l) {
                        dot += a.q[ib * QK + 64 * g + l] * (b.qs[32 * g + l] & 0xF);
                        dot += a.q[ib * QK + 64 * g + 32 + l] * (b.qs[32 * g + l] >> 4);
                    }
                }
                const float s  = ggml_fp16_to_fp32(b.d) * (float) (b.scales[0] & 63);
                const float mm = ggml_fp16_to_fp32(b.dmin) * (float) (b.scales[4] & 63);
                f              = std::fma((float) dot, s, f);
                f              = std::fma(a.sum[(size_t) ib * a.mr], -mm, f);
            }
            total = c == 0 ? f : total + f;
        }
        out[o] = total * a.sa[0];
    }
    return out;
}

static std::vector<block_q4_K> make_weight(int k, int n, uint32_t seed) {
    std::vector<block_q4_K>               w((size_t) n * (k / QK));
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> d(1e-4f, 4e-4f);
    for (block_q4_K & b : w) {
        std::memset(&b, 0, sizeof(b));
        b.d    = ggml_fp32_to_fp16(d(rng));
        b.dmin = ggml_fp32_to_fp16(d(rng) * 7.5f);
        set_codes(b.scales, (int) (rng() & 63), (int) (rng() & 63));
        for (uint8_t & q : b.qs) {
            q = (uint8_t) rng();
        }
    }
    return w;
}

// Rows of very different magnitudes; row 0 is all zero.
static std::vector<float> make_activations(int rows, int k, uint32_t seed) {
    std::vector<float>                    x((size_t) rows * k);
    std::mt19937                          rng(seed);
    std::normal_distribution<float>       norm(0.f, 1.f);
    std::uniform_real_distribution<float> mag(-3.f, 2.f);
    for (int r = 1; r < rows; ++r) {
        const float m = std::pow(10.f, mag(rng));
        for (int i = 0; i < k; ++i) {
            x[(size_t) r * k + i] = m * norm(rng);
        }
    }
    return x;
}

// part_begin makes no divide: it is p * blocks / parts for every part count of the kernel, up to the bound it states.
static void check_part_begin() {
    size_t bad = 0, values = 0;
    for (int parts = 1; parts <= ggml_sycl_q4_int4_chunks_max; ++parts) {
        for (int blocks = 1; blocks < 98304 / ggml_sycl_q4_int4_chunks_max; ++blocks) {
            for (int p = 0; p <= parts; ++p) {
                bad += ggml_sycl_q4_int4::part_begin(p, parts, blocks) != (int) ((int64_t) p * blocks / parts);
                ++values;
            }
        }
    }
    CHECK(bad == 0, "part_begin: %zu of %zu boundaries differ from p * blocks / parts", bad, values);
    std::printf("part_begin vs p * blocks / parts: %zu boundaries\n", values);
}

static void check_tile_program() {
    struct shape {
        int k, n;
    };

    const shape shapes[] = {
        { 256,  16 }, // one chunk
        { 512,  48 }, // two
        { 768,  16 }, // three
        { 1280, 32 }, // four, of unequal length
        { 6656, 16 },
    };
    size_t values = 0;
    for (const shape & s : shapes) {
        const std::vector<block_q4_K>   w = make_weight(s.k, s.n, 100 + (uint32_t) s.k);
        const std::vector<float>        x = make_activations(ROWS_MAX, s.k, 200 + (uint32_t) s.k);
        std::vector<std::vector<float>> single(ROWS_MAX);
        for (int r = 0; r < ROWS_MAX; ++r) {
            single[r] = reference_row(w, x.data() + (size_t) r * s.k, s.k, s.n);
        }
        for (int parts = 1; parts <= ggml_sycl_q4_int4_chunks(s.k); ++parts) {
            for (int rows = 1; rows <= ROWS_MAX; ++rows) {
                const std::vector<float> got = host_product(w, x.data(), rows, s.k, s.n, parts);
                size_t                   bad = 0;
                for (int r = 0; r < rows; ++r) {
                    bad += std::memcmp(got.data() + (size_t) r * s.n, single[r].data(), (size_t) s.n * 4) != 0;
                }
                CHECK(bad == 0, "k=%d n=%d rows=%d parts=%d: %zu rows differ from their one-row reference", s.k, s.n,
                      rows, parts, bad);
                values += (size_t) rows * s.n;
            }
        }
    }
    std::printf("thread program (host operations) vs one-row reference: %zu values, bit for bit\n", values);

    // Control: the comparison sees one changed weight nibble, in that output of every row but the zero one.
    const int                k = 1280, n = 32, rows = 9;
    std::vector<block_q4_K>  w = make_weight(k, n, 4);
    const std::vector<float> x = make_activations(rows, k, 4);
    const std::vector<float> a = host_product(w, x.data(), rows, k, n, 2);
    w[(size_t) 21 * (k / QK) + 3].qs[77] ^= 0x10;
    const std::vector<float> b    = host_product(w, x.data(), rows, k, n, 2);
    size_t                   diff = 0, elsewhere = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) {
            ++diff;
            elsewhere += i % n != 21;
        }
    }
    CHECK(diff > 0 && elsewhere == 0, "control: %zu values differ, %zu outside output 21", diff, elsewhere);
}

int main() {
    check_switch();
    check_block_uniform();
    check_scan();
    check_rounding();
    check_split();
    check_scratch_layout();
    check_part_begin();
    check_tile_program();
    std::printf("%s: %d failures\n", failures ? "FAILED" : "PASS", failures);
    return failures ? 1 : 0;
}

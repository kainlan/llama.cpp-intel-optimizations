// Live check of the 8-bit FFN kernels (q4-int8-prompt.cpp, llama.cpp-s9j7) on the B70 (Battlemage G31).
//
// The quantiser, the joint gate+up+SwiGLU kernel and the down kernel are run on the card on synthetic Q4_K weights
// (ggml's own quantiser over pseudo-random floats) and three kinds of activation: random, extreme (a huge, a tiny,
// an outlier and a constant-maximum row) and zero blocks (zero rows and zero 256-blocks). Their outputs are held
// against the host reference of the trial (int8_ref below, copied from tools/sycl-kernel-bench/kernels/glimmer-pp/
// int8-ref.hpp): the device quantiser against the host rule, and the two matrix kernels, at sampled rows and
// columns, against
//   * the true value (the Q4_K weight as it is, the int8 activation as the device quantised it), within the error
//     the 8-bit weight rounding and the fp32 accumulation allow;
//   * the emulation of the device algorithm, within the fp32 accumulation order alone.
// The budgets are those of the trial's replay.cpp.
//
// Those checks run at 512 rows. At the smaller row counts of prompt_rows_test::compare_rows the quantiser and both
// matrix kernels must give, row for row, the bits they give at 512 rows, and leave the guard rows behind the last
// row of every output unchanged.
//
// Wrong-scale control: the same kernels run with every activation scale d multiplied by 1.0625. The checks must
// leave their budget wherever the host says the wrong scale moves the result by more than four budgets, and the
// wrong-scale outputs must equal the host's prediction for the wrong scales. A check that cannot see a wrong scale
// would pass this fixture whatever the kernels did. The quantiser check has its own control: a corrupted scale and
// a corrupted value must be reported.
//
// With --time the test compares nothing: it prints the median wall time of the FFN group at each row count of
// prompt_rows_test::timing_rows, for the 8-bit kernels (both quantisations included) and for the same matmuls on
// the ordinary oneDNN route (which includes its own F32 -> F16 cast of the activation).
//
// The process exits 1 on any failure, 77 when there is no SYCL GPU or the device is not a G31. It opens the card:
// run it by hand (CLAUDE.md, "Running Tests"), pinned to the B70.
#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "common.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "mem-ops.hpp"
#include "q4-int8-plan.hpp"
#include "q4-int8-prompt.hpp"
#include "test-sycl-prompt-rows.hpp"
#include "unified-cache.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using prompt_rows_test::compare_rows;
using prompt_rows_test::gpu_io;
using prompt_rows_test::guard_byte;
using prompt_rows_test::guarded;
using prompt_rows_test::median_ms;
using prompt_rows_test::q4_weight;
using prompt_rows_test::reference_group_ms;
using prompt_rows_test::require;
using prompt_rows_test::timing_rows;

namespace int8_ref {

constexpr int QK    = 256;
constexpr int BYTES = 144;  // one Q4_K block: d, dmin (half), 12 scale bytes, 128 nibble bytes

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float          v;
    if (e == 0) {
        v = std::ldexp(float(m), -24);
    } else if (e == 31) {
        v = m ? NAN : INFINITY;
    } else {
        v = std::ldexp(float(1024 + m), int(e) - 25);
    }
    return sign ? -v : v;
}

// Round to nearest even binary16 and back (finite inputs below 65520; the operands here stay far inside).
inline float half_round(float x) {
    if (x == 0.f || !std::isfinite(x)) {
        return x;
    }
    int e;
    std::frexp(x, &e);  // |x| in [2^(e-1), 2^e)
    const int ulp = (e - 1 < -14 ? -14 : e - 1) - 10;
    return std::ldexp(std::nearbyint(std::ldexp(x, -ulp)), ulp);
}

// get_scale_min_k4 of ggml: the 6-bit scale and minimum of group j.
inline void scale_min(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Weight nibble of element k (0..255) of a block: chunk c = k / 64 holds group 2c in the low and 2c+1 in the high nibble.
inline int nibble(const uint8_t * b, int k) {
    const uint8_t byte = b[16 + 32 * (k / 64) + (k % 32)];
    return ((k / 32) & 1) ? (byte >> 4) : (byte & 15);
}

struct result {
    double value;  // exact, or the emulated device value
    double bound;  // first-order error bound of the emulated value against the exact one (0 for the exact)
    double fp32;   // noise of the fp32 accumulation alone: how far a faithful device run may stray from the emulation
};

// The true value: sum over blocks of da * (d * sum_g sc_g * sum q_w * q_a - dmin * sum_g mn_g * sum q_a).
// wrow = K / 256 Q4_K blocks of one output column, qa = K int8, da = one scale per 256 columns.
inline double ref_dot(const uint8_t * wrow, const int8_t * qa, const float * da, int K) {
    double total = 0;
    for (int b = 0; b < K / QK; ++b) {
        const uint8_t * w = wrow + size_t(b) * BYTES;
        uint16_t        hd, hm;
        std::memcpy(&hd, w, 2);
        std::memcpy(&hm, w + 2, 2);
        const double d = half_to_float(hd), dmin = half_to_float(hm);
        double       dotq = 0, dotm = 0;
        for (int g = 0; g < 8; ++g) {
            int sc, mn;
            scale_min(w + 4, g, sc, mn);
            long pq = 0, sa = 0;
            for (int k = 32 * g; k < 32 * g + 32; ++k) {
                pq += long(nibble(w, k)) * qa[size_t(b) * QK + k];
                sa += qa[size_t(b) * QK + k];
            }
            dotq += double(sc) * double(pq);
            dotm += double(mn) * double(sa);
        }
        total += double(da[b]) * (d * dotq - dmin * dotm);
    }
    return total;
}

// The weight rule of the int8 chain. One Q4_K block of one output column becomes 256 signed bytes n[k] with ONE
// scale dw (a float), so the dequantised weight is n * dw. In 8.8 fixed point, per group g of 32 elements:
//   ds_g = d * sc_g, dm_g = dmin * mn_g          (weight of nibble q in group g is ds_g * q - dm_g)
//   amax = max over the 8 groups of max(|15 ds_g - dm_g|, |dm_g|)   (the two ends of every group)
//   dw   = amax / 127,  s = 32512 * (1 / amax)   (32512 = 127 * 256)
//   a_g  = rne(ds_g * s),  b_g = rne(128 - dm_g * s)             (16-bit integers; 128 is the rounding half step)
//   v    = q * a_g + b_g  (16-bit wrapping arithmetic),  n = v >> 8 (arithmetic: the high byte of v)
// v / 256 is the weight in units of dw plus a half, so n is the weight rounded half up; a and b carry rounding errors
// of at most half a unit of 1/256 each (15 * 0.5 + 0.5 over 256 = 0.031 step at q = 15), so n stands within 0.531 step
// of the weight, and the true v never leaves -32392 .. 32648 so the 16 bits hold it and n stays in -127..127. A zero
// block (amax == 0) gives dw = 0, a = 0, b = 128 and n = 0 for every element, never NaN. `neg` adds 7 to the scale of
// group 3 (MODE_NEG; the caller says whether this is block 0). `amb[k]` marks an element whose n changes when a or b of
// its group is rounded the other way, which the device may do where 256 * A or 256 * B lies within the evaluation noise
// of a half integer (its reciprocal and fused multiply-adds are not required to match the host's last bit).
constexpr float TIE_REL = 1.5e-6f;  // relative noise of s * ds and s * dm
constexpr float TIE_ABS = 1e-4f;

struct block_weights {
    float  dw;
    int8_t n[QK];
    bool   amb[QK];
};

// The fixed-point pair of one group and the pair rounded the other way where the rounding is within the noise.
struct group_fixed {
    int a, b, a_alt, b_alt;
};

inline int round_alt(float x, int r, float tol) {
    const float fl = std::floor(x);
    if (std::fabs(x - fl - 0.5f) >= tol) {
        return r;
    }
    return r == int(fl) ? int(fl) + 1 : int(fl);
}

inline group_fixed make_group_fixed(float ds, float dm, float s) {
    group_fixed g;
    const float xa = ds * s, xb = 128.f - dm * s;
    g.a     = int(std::nearbyint(xa));
    g.b     = int(std::nearbyint(xb));
    g.a_alt = round_alt(xa, g.a, TIE_REL * std::fabs(xa) + TIE_ABS);
    g.b_alt = round_alt(xb, g.b, TIE_REL * (std::fabs(dm * s) + 128.f) + TIE_ABS);
    return g;
}

// n of nibble q under the 16-bit wrapping arithmetic of the device.
inline int fixed_n(int q, int a, int b) {
    const uint16_t v = uint16_t(q * a + b);
    return int(int16_t(v)) >> 8;
}

inline void expand_block(const uint8_t * w, bool neg, block_weights & out) {
    uint16_t hd, hm;
    std::memcpy(&hd, w, 2);
    std::memcpy(&hm, w + 2, 2);
    const float d = half_to_float(hd), dmin = half_to_float(hm);
    float       ds[8], dm[8], amax = 0.f;
    for (int g = 0; g < 8; ++g) {
        int sc, mn;
        scale_min(w + 4, g, sc, mn);
        if (neg && g == 3) {
            sc += 7;
        }
        ds[g] = d * float(sc);
        dm[g] = dmin * float(mn);
        amax  = std::fmax(amax, std::fmax(std::fabs(15.f * ds[g] - dm[g]), std::fabs(dm[g])));
    }
    const float s = amax != 0.f ? 32512.f * (1.f / amax) : 0.f;
    out.dw        = amax * (1.f / 127.f);
    group_fixed gf[8];
    for (int g = 0; g < 8; ++g) {
        gf[g] = make_group_fixed(ds[g], dm[g], s);
    }
    for (int k = 0; k < QK; ++k) {
        const group_fixed & f = gf[k / 32];
        const int           q = nibble(w, k);
        const int           n = fixed_n(q, f.a, f.b);
        out.n[k]              = int8_t(n);
        out.amb[k] =
            fixed_n(q, f.a_alt, f.b) != n || fixed_n(q, f.a, f.b_alt) != n || fixed_n(q, f.a_alt, f.b_alt) != n;
    }
}

// The device algorithm of the int8 chain in the same arithmetic. Per block: the expansion above, the exact int32
// chain I = sum n * q_a (|I| < 2^23, so also exact as float), then acc += float(I) * da * dw in fp32.
//  value  the emulated output;
//  bound  how far the emulation may stand from ref_dot: every weight is rounded to a multiple of dw (0.55 step: half a
//         step plus the fixed-point error of a and b), plus the fp32 accumulation noise;
//  fp32   how far a faithful device run may stray from the emulation: the fp32 accumulation noise plus, for every
//         element marked amb, the value of one flipped weight step (the device may round a or b the other way).
inline result emulate(const uint8_t * wrow, const int8_t * qa, const float * da, int K, bool neg = false) {
    float         acc = 0;
    double        l1 = 0, round_bound = 0, flip = 0;
    block_weights bw;
    for (int b = 0; b < K / QK; ++b) {
        const uint8_t * w = wrow + size_t(b) * BYTES;
        expand_block(w, neg && b == 0, bw);
        int    chain = 0;
        double asum = 0, aflip = 0;
        for (int k = 0; k < QK; ++k) {
            const int a = qa[size_t(b) * QK + k];
            chain += int(bw.n[k]) * a;
            asum += std::abs(a);
            aflip += bw.amb[k] ? std::abs(a) : 0;
        }
        const float t = float(chain) * da[b];
        acc += t * bw.dw;
        l1 += std::fabs(double(t) * double(bw.dw));
        round_bound += 0.55 * double(bw.dw) * double(std::fabs(da[b])) * asum;
        flip += double(bw.dw) * double(std::fabs(da[b])) * aflip;
    }
    // up to three fp32 roundings per block (the two products and the accumulate), each half an ulp of the partial sum
    const double noise = (3.0 * (K / QK) + 4.0) * std::ldexp(1.0, -24) * l1;
    return { double(acc), round_bound + noise, noise + flip };
}

// The quantiser of the device: one 256-block. Returns d = 1 / iscale (0 for an all-zero block).
inline float quantize_block(const float * x, int8_t * q) {
    float amax = 0;
    for (int k = 0; k < QK; ++k) {
        amax = std::fmax(amax, std::fabs(x[k]));
    }
    if (amax == 0.f) {
        std::memset(q, 0, QK);
        return 0.f;
    }
    const float iscale = 127.f / amax;
    for (int k = 0; k < QK; ++k) {
        int v = int(std::nearbyintf(x[k] * iscale));
        v     = v > 127 ? 127 : (v < -127 ? -127 : v);
        q[k]  = int8_t(v);
    }
    return 1.f / iscale;
}

}  // namespace int8_ref

namespace {

constexpr int    rows       = ggml_sycl_q4_int8_rows;
constexpr int    k_up       = ggml_sycl_q4_int8_k_up;
constexpr int    k_down     = ggml_sycl_q4_int8_k_down;
constexpr size_t min_detect = 20;       // detectable wrong-scale samples the control needs
constexpr float  wrong_d    = 1.0625f;  // the wrong scale of the control: every d times this

template <class F> void parallel_for(size_t n, F && f) {
    const size_t             nt = std::max<size_t>(1, std::min<size_t>(8, std::thread::hardware_concurrency()));
    std::atomic<size_t>      next{ 0 };
    std::vector<std::thread> workers;
    for (size_t t = 0; t < nt; ++t) {
        workers.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < n;) {
                f(i);
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
}

struct xorshift {
    uint64_t s = 0x9E3779B97F4A7C15ull;

    float next() {  // uniform in [-1, 1)
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>(static_cast<int32_t>(s >> 32)) * (1.0f / 2147483648.0f);
    }
};

// Q4_K bytes for n weight rows of k values, ggml's quantiser over pseudo-random values in [-0.06, 0.06). Every
// 101st row (from row 5) is all zero: a zero weight block, which the expansion must turn into zeros, never NaN.
std::vector<uint8_t> make_weight(xorshift & rng, int64_t n, int64_t k) {
    const size_t         row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k);
    std::vector<uint8_t> out(row_bytes * static_cast<size_t>(n));
    std::vector<float>   row(static_cast<size_t>(k));
    for (int64_t r = 0; r < n; ++r) {
        for (auto & v : row) {
            v = r % 101 == 5 ? 0.0f : 0.06f * rng.next();
        }
        const size_t written = ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(),
                                                   out.data() + row_bytes * static_cast<size_t>(r), 0, 1, k, nullptr);
        require(written == row_bytes, "ggml_quantize_chunk wrote a short Q4_K row");
    }
    return out;
}

uint16_t f16_bits(float v) {
    return ggml_fp32_to_fp16(v);
}

enum act_kind { ACT_RANDOM, ACT_EXTREME, ACT_ZERO_BLOCKS };

// What make_activation puts in one row.
enum act_row { ROW_PLAIN, ROW_LARGE, ROW_TINY, ROW_OUTLIER, ROW_SMALL, ROW_ALTERNATING, ROW_ZERO, ROW_PARTIAL };

constexpr act_row act_row_case(int kind, int r) {
    if (kind == ACT_EXTREME) {
        if (r == 6) {
            return ROW_ALTERNATING;
        }
        return r % 4 == 0 ? ROW_LARGE : (r % 4 == 1 ? ROW_TINY : (r % 4 == 2 ? ROW_OUTLIER : ROW_SMALL));
    }
    if (kind == ACT_ZERO_BLOCKS) {
        return r % 8 == 0 ? ROW_ZERO : ROW_PARTIAL;
    }
    return ROW_PLAIN;
}

// The rows the matrix checks judge by the spot columns: the 16-row thread edges, and rows 1, 2 and 6 for the tiny,
// outlier and alternating rows, which never stand at an edge.
constexpr bool sample_row(int r) {
    return r % 16 == 0 || r % 16 == 15 || r == 1 || r == 2 || r == 6;
}

constexpr bool every_row_case_is_sampled() {
    for (int kind : { ACT_RANDOM, ACT_EXTREME, ACT_ZERO_BLOCKS }) {
        unsigned present = 0, sampled = 0;
        for (int r = 0; r < rows; ++r) {
            present |= 1u << act_row_case(kind, r);
            sampled |= sample_row(r) ? 1u << act_row_case(kind, r) : 0u;
        }
        if (present != sampled) {
            return false;
        }
    }
    return true;
}

static_assert(every_row_case_is_sampled(), "a row case of make_activation is on no row sample_grid judges");

const char * act_kind_name(int kind) {
    return kind == ACT_RANDOM ? "random" : (kind == ACT_EXTREME ? "extreme" : "zero blocks");
}

// 512 x k activation as F16 bits. `big` is the magnitude of the extreme kind's large and alternating rows.
//   extreme: row % 4 == 0 large, 1 tiny (F16 denormals), 2 an outlier of 1000 x in every block, 3 small; row 6 is
//            +-big alternating (every block's amax is the same value);
//   zero blocks: row % 8 == 0 all zero, and in the other rows every block with (block + row) % 3 == 0.
std::vector<uint16_t> make_activation(xorshift & rng, int kind, int k, float big) {
    std::vector<uint16_t> a(static_cast<size_t>(rows) * static_cast<size_t>(k));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < k; ++c) {
            float v = rng.next();
            switch (act_row_case(kind, r)) {
                case ROW_LARGE:
                    v *= big;
                    break;
                case ROW_TINY:
                    v *= std::ldexp(1.0f, -20);
                    break;
                case ROW_OUTLIER:
                    v *= c % 256 == 100 ? 1000.0f : 1.0f;
                    break;
                case ROW_SMALL:
                    v *= 1e-3f;
                    break;
                case ROW_ALTERNATING:
                    v = c % 2 ? -big : big;
                    break;
                case ROW_ZERO:
                    v = 0.0f;
                    break;
                case ROW_PARTIAL:
                    v = (c / 256 + r) % 3 == 0 ? 0.0f : v;
                    break;
                case ROW_PLAIN:
                    break;
            }
            a[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(c)] = f16_bits(v);
        }
    }
    return a;
}

// ---- the quantiser against the host rule

struct quant_stats {
    std::atomic<size_t> values{ 0 }, ties{ 0 }, wrong_q{ 0 }, wrong_d{ 0 };
};

// `x` is 512 x k halves, `q` the device's int8 [512][k], `d` its scales [k / 256][512]. A value may differ by 1 only
// where x * iscale lies within 1e-3 of a rounding tie (the device division is not required to match the host's last
// bit); d must agree to 5e-7 relative.
void check_quant(const std::vector<uint16_t> & x,
                 int                           k,
                 const std::vector<int8_t> &   q,
                 const std::vector<float> &    d,
                 quant_stats &                 s) {
    const int nb = k / 256;
    parallel_for(rows, [&](size_t r) {
        std::vector<float>  xs(256);
        std::vector<int8_t> hq(256);
        for (int b = 0; b < nb; ++b) {
            for (int i = 0; i < 256; ++i) {
                xs[static_cast<size_t>(i)] =
                    int8_ref::half_to_float(x[r * static_cast<size_t>(k) + static_cast<size_t>(b) * 256 + i]);
            }
            const float hd     = int8_ref::quantize_block(xs.data(), hq.data());
            const float iscale = hd != 0.f ? 1.f / hd : 0.f;
            const float dd     = d[static_cast<size_t>(b) * rows + r];
            if (!(std::fabs(dd - hd) <= 5e-7 * std::fabs(hd))) {
                ++s.wrong_d;
            }
            for (int i = 0; i < 256; ++i) {
                const int8_t dq = q[r * static_cast<size_t>(k) + static_cast<size_t>(b) * 256 + i];
                if (dq != hq[static_cast<size_t>(i)]) {
                    const double v    = double(xs[static_cast<size_t>(i)]) * double(iscale);
                    const double frac = std::fabs(std::fabs(v - std::trunc(v)) - 0.5);
                    if (std::abs(int(dq) - int(hq[static_cast<size_t>(i)])) == 1 && frac < 1e-3) {
                        ++s.ties;
                    } else {
                        ++s.wrong_q;
                    }
                }
                ++s.values;
            }
        }
    });
}

// ---- the matrix kernels against the host reference

struct sample {
    int r, c;

    bool operator<(const sample & o) const { return r != o.r ? r < o.r : c < o.c; }

    bool operator==(const sample & o) const { return r == o.r && c == o.c; }
};

std::vector<int> edge_columns(int n) {  // the tile edges of the 16-column fragments
    std::vector<int> v;
    for (int c = 0; c < n; ++c) {
        if (c % 16 == 0 || c % 16 == 15) {
            v.push_back(c);
        }
    }
    return v;
}

// Includes columns 5, 106 and 207: zero weight rows (make_weight).
std::vector<int> spot_columns(int n) {
    std::vector<int> v{ 0,  1,   5,   15,        16,    17,     31,     32,     33,     63,     64,
                        65, 106, 207, n / 2 - 1, n / 2, n - 33, n - 32, n - 17, n - 16, n - 15, n - 1 };
    uint32_t         s = 12345;
    for (int i = 0; i < 48; ++i) {
        s = s * 1664525u + 1013904223u;
        v.push_back(int((s >> 8) % uint32_t(n)));
    }
    return v;
}

// Grid A: every sample_row (the 16-row thread edges and rows 1, 2, 6) by the spot columns. Grid B: the first and the
// last row by every tile-edge column.
std::vector<sample> sample_grid(int n) {
    std::vector<sample> v;
    for (int r = 0; r < rows; ++r) {
        if (sample_row(r)) {
            for (int c : spot_columns(n)) {
                v.push_back({ r, c });
            }
        }
    }
    for (int r : { 0, rows - 1 }) {
        for (int c : edge_columns(n)) {
            v.push_back({ r, c });
        }
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// The device's quantised activation as the host holds it after a read back.
struct host_act {
    std::vector<int8_t> q;  // [512][k]
    std::vector<float>  d;  // [k / 256][512]
    int                 k = 0;

    std::vector<float> row_scales(int r) const {
        std::vector<float> s(static_cast<size_t>(k / 256));
        for (size_t b = 0; b < s.size(); ++b) {
            s[b] = d[b * rows + static_cast<size_t>(r)];
        }
        return s;
    }

    const int8_t * row_q(int r) const { return q.data() + static_cast<size_t>(r) * static_cast<size_t>(k); }
};

// What the host says one output is: the true value with the budget of the device against it, the emulated device
// value with the budget of the fp32 accumulation order, and (for the control) the emulation with the wrong scales.
struct pred {
    double exact, e_exact, emu, e_emu, neg, e_neg;
};

double silu(double g) {
    return g / (1.0 + std::exp(-g));
}

// SwiGLU error budget: first order in the gate and up errors (silu' <= 1.1), the half rounding of the result, and
// the fast exp2 / reciprocal of the kernel (2^-18 relative).
double mid_budget(double g, double u, double eg, double eu, double mid) {
    return 1.1 * eg * std::fabs(u) + std::fabs(silu(g)) * eu +
           (std::ldexp(1.0, -10) + std::ldexp(1.0, -18)) * std::fabs(mid) + std::ldexp(1.0, -24);
}

const uint8_t * column(const std::vector<uint8_t> & w, int c, int k) {
    return w.data() + static_cast<size_t>(c) * ggml_row_size(GGML_TYPE_Q4_K, k);
}

// `wrong` is the activation with the wrong scales (null: no control prediction).
pred predict_joint(const std::vector<uint8_t> & wg,
                   const std::vector<uint8_t> & wu,
                   const host_act &             a,
                   const host_act *             wrong,
                   const sample &               s) {
    const std::vector<float> da = a.row_scales(s.r);
    const int8_t *           qa = a.row_q(s.r);
    const uint8_t *          g  = column(wg, s.c, a.k);
    const uint8_t *          u  = column(wu, s.c, a.k);

    const double gx = int8_ref::ref_dot(g, qa, da.data(), a.k);
    const double ux = int8_ref::ref_dot(u, qa, da.data(), a.k);
    const auto   ge = int8_ref::emulate(g, qa, da.data(), a.k);
    const auto   ue = int8_ref::emulate(u, qa, da.data(), a.k);

    pred p{};
    p.exact   = silu(gx) * ux;
    p.e_exact = mid_budget(gx, ux, ge.bound + 2 * ge.fp32, ue.bound + 2 * ue.fp32, p.exact);
    p.emu     = silu(ge.value) * ue.value;
    p.e_emu   = mid_budget(ge.value, ue.value, 2 * ge.fp32, 2 * ue.fp32, p.emu);
    if (wrong) {
        const std::vector<float> dw = wrong->row_scales(s.r);
        const auto               gn = int8_ref::emulate(g, qa, dw.data(), a.k);
        const auto               un = int8_ref::emulate(u, qa, dw.data(), a.k);
        p.neg                       = silu(gn.value) * un.value;
        p.e_neg                     = mid_budget(gn.value, un.value, 2 * gn.fp32, 2 * un.fp32, p.neg);
    }
    return p;
}

pred predict_down(const std::vector<uint8_t> & wd, const host_act & a, const host_act * wrong, const sample & s) {
    const std::vector<float> da = a.row_scales(s.r);
    const int8_t *           qa = a.row_q(s.r);
    const uint8_t *          w  = column(wd, s.c, a.k);

    const double ex = int8_ref::ref_dot(w, qa, da.data(), a.k);
    const auto   e  = int8_ref::emulate(w, qa, da.data(), a.k);

    pred p{};
    p.exact   = ex;
    p.e_exact = e.bound + 2 * e.fp32 + 1e-30;
    p.emu     = e.value;
    p.e_emu   = 2 * e.fp32 + 1e-30;
    if (wrong) {
        const std::vector<float> dw = wrong->row_scales(s.r);
        const auto               n  = int8_ref::emulate(w, qa, dw.data(), a.k);
        p.neg                       = n.value;
        p.e_neg                     = 2 * n.fp32 + 1e-30;
    }
    return p;
}

struct verdict {
    size_t n = 0, over_exact = 0, over_emu = 0, nonfinite = 0;
    size_t detectable = 0, detected = 0, neg_off = 0;
    double worst_exact = 0, worst_emu = 0;
};

// `got[i]` is the device output at samples[i]. The honest run must stay inside the exact budget and inside the
// emulation budget. In a control run (`control`), wherever the wrong-scale emulation moves the value by more than
// four emulation budgets the output must leave the emulation budget, and it must stay within the budget of the
// wrong-scale emulation.
verdict judge(const std::vector<pred> & preds, const std::vector<double> & got, bool control) {
    verdict v;
    for (size_t i = 0; i < preds.size(); ++i) {
        const pred & p      = preds[i];
        const double f      = got[i];
        const bool   finite = std::isfinite(f);
        const double rx = std::fabs(f - p.exact) / p.e_exact, re = std::fabs(f - p.emu) / p.e_emu;
        ++v.n;
        v.nonfinite += !finite;
        v.over_exact += !(rx <= 1.0);
        v.over_emu += !(re <= 1.0);
        v.worst_exact = std::max(v.worst_exact, std::isfinite(rx) ? rx : 1e30);
        v.worst_emu   = std::max(v.worst_emu, std::isfinite(re) ? re : 1e30);
        if (control) {
            if (std::fabs(p.neg - p.emu) > 4 * p.e_emu) {
                ++v.detectable;
                v.detected += finite && std::fabs(f - p.emu) > p.e_emu;
            }
            v.neg_off += !(finite && std::fabs(f - p.neg) <= p.e_neg);
        }
    }
    return v;
}

bool report_honest(const char * what, const char * kind, const verdict & v) {
    const bool ok = v.nonfinite == 0 && v.over_exact == 0 && v.over_emu == 0;
    std::fprintf(stderr,
                 "  %s %s [%s]: samples=%zu nonfinite=%zu over_exact_budget=%zu (worst %.3f) "
                 "over_emulation_budget=%zu (worst %.3f)\n",
                 ok ? "PASS" : "FAIL", what, kind, v.n, v.nonfinite, v.over_exact, v.worst_exact, v.over_emu,
                 v.worst_emu);
    return ok;
}

bool report_control(const char * what, const verdict & v) {
    const bool ok = v.nonfinite == 0 && v.detectable >= min_detect && v.detected == v.detectable && v.neg_off == 0;
    std::fprintf(stderr,
                 "  %s control %s [wrong scale x%.4f]: samples=%zu nonfinite=%zu detectable=%zu detected=%zu "
                 "off_prediction=%zu\n",
                 ok ? "PASS" : "FAIL", what, double(wrong_d), v.n, v.nonfinite, v.detectable, v.detected, v.neg_off);
    return ok;
}

// ---- fewer rows than 512

// The Q4_K weights of the group on the card.
struct dev_weights {
    const void * gate;
    const void * up;
    const void * down;
};

// Bit comparison of the first values of `full` against `got`; prints the first difference.
template <class T>
bool same_prefix(const char * what, int n_rows, const std::vector<T> & got, const std::vector<T> & full, size_t cols) {
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &full[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "  MISMATCH %s rows %d: first difference from the 512-row run at row %zu column %zu\n",
                         what, n_rows, i / cols, i % cols);
            return false;
        }
    }
    return true;
}

// The first `n_rows` rows of `x` quantised on the card. q must equal the 512-row run's q; a scale of a row of the
// batch must equal the 512-row run's, the scales up to the next multiple of 32 must be 0 and the rest untouched.
struct rows_act {
    guarded q, d;
    bool    ok;
};

rows_act quantise_rows(const gpu_io & gpu, const std::vector<uint16_t> & x, const host_act & full, int n_rows) {
    const int                   k       = full.k;
    const size_t                d_bytes = ggml_sycl_q4_int8_act_d_bytes(k);
    const ggml_sycl::mem_handle halves  = gpu.alloc_activation(x, k, n_rows);
    rows_act                    a{ guarded(gpu, static_cast<size_t>(k), n_rows), guarded(gpu, d_bytes, 1), true };
    ggml_sycl_q4_int8_quantize(gpu.q, static_cast<const sycl::half *>(gpu.ptr(halves)), k,
                               static_cast<int8_t *>(gpu.ptr(a.q.h)), static_cast<float *>(gpu.ptr(a.d.h)), n_rows)
        .wait_and_throw();

    std::vector<int8_t> q(static_cast<size_t>(n_rows) * k);
    a.ok = a.q.read(gpu, q.data(), "quantiser q", n_rows);
    a.ok &= same_prefix("quantiser q", n_rows, q, full.q, static_cast<size_t>(k));

    std::vector<float> d(d_bytes / sizeof(float));
    a.ok &= a.d.read(gpu, d.data(), "quantiser d", 1);
    float untouched;
    std::memset(&untouched, guard_byte, sizeof(untouched));
    const int written = (n_rows + 31) / 32 * 32;
    size_t    wrong   = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        const int   r    = static_cast<int>(i % rows);
        const float want = r < n_rows ? full.d[i] : (r < written ? 0.0f : untouched);
        wrong += std::memcmp(&d[i], &want, sizeof(float)) != 0;
    }
    if (wrong) {
        std::fprintf(stderr, "  MISMATCH quantiser d rows %d: %zu scales differ\n", n_rows, wrong);
        a.ok = false;
    }
    return a;
}

// Quantiser, joint and down at `n_rows` rows against their 512-row results.
bool check_rows(const gpu_io &                gpu,
                const dev_weights &           w,
                const std::vector<uint16_t> & x_up,
                const host_act &              full_up,
                const std::vector<uint16_t> & full_mid,
                const std::vector<uint16_t> & x_down,
                const host_act &              full_down,
                const std::vector<float> &    full_res,
                int                           n_rows) {
    const rows_act up   = quantise_rows(gpu, x_up, full_up, n_rows);
    const rows_act down = quantise_rows(gpu, x_down, full_down, n_rows);
    bool           ok   = up.ok && down.ok;

    const guarded mid(gpu, k_down * sizeof(uint16_t), n_rows);
    ggml_sycl_q4_int8_joint(gpu.q, w.gate, w.up, static_cast<const int8_t *>(gpu.ptr(up.q.h)),
                            static_cast<const float *>(gpu.ptr(up.d.h)), static_cast<sycl::half *>(gpu.ptr(mid.h)),
                            n_rows)
        .wait_and_throw();
    std::vector<uint16_t> got_mid(static_cast<size_t>(n_rows) * k_down);
    ok &= mid.read(gpu, got_mid.data(), "joint", n_rows);
    ok &= same_prefix("joint", n_rows, got_mid, full_mid, k_down);

    const guarded res(gpu, k_up * sizeof(float), n_rows);
    ggml_sycl_q4_int8_down(gpu.q, w.down, static_cast<const int8_t *>(gpu.ptr(down.q.h)),
                           static_cast<const float *>(gpu.ptr(down.d.h)), static_cast<float *>(gpu.ptr(res.h)), n_rows)
        .wait_and_throw();
    std::vector<float> got_res(static_cast<size_t>(n_rows) * k_up);
    ok &= res.read(gpu, got_res.data(), "down", n_rows);
    ok &= same_prefix("down", n_rows, got_res, full_res, k_up);
    return ok;
}

// ---- --time: the FFN group at each row count, 8-bit kernels beside the ordinary route

void run_timing(const gpu_io &      gpu,
                ggml_backend_t      backend,
                const dev_weights & w,
                const q4_weight &   gate,
                const q4_weight &   up,
                const q4_weight &   down,
                xorshift &          rng) {
    const std::vector<uint16_t> x = make_activation(rng, ACT_RANDOM, k_up, 8.0f);
    std::vector<float>          x32(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x32[i] = ggml_fp16_to_fp32(x[i]);
    }

    std::printf("ms per FFN group, median of 7\n%6s  %10s %10s\n", "rows", "8-bit", "onednn");
    for (const int n_rows : timing_rows) {
        const size_t                values   = static_cast<size_t>(n_rows);
        const ggml_sycl::mem_handle halves   = gpu.alloc_activation(x, k_up, n_rows);
        const ggml_sycl::mem_handle up_act   = gpu.alloc(ggml_sycl_q4_int8_act_bytes(k_up, n_rows));
        const ggml_sycl::mem_handle down_act = gpu.alloc(ggml_sycl_q4_int8_act_bytes(k_down, n_rows));
        const ggml_sycl::mem_handle mid      = gpu.alloc(values * k_down * sizeof(uint16_t));
        const ggml_sycl::mem_handle res      = gpu.alloc(values * k_up * sizeof(float));
        int8_t *                    up_q     = static_cast<int8_t *>(gpu.ptr(up_act));
        int8_t *                    down_q   = static_cast<int8_t *>(gpu.ptr(down_act));
        float *      up_d   = reinterpret_cast<float *>(up_q + ggml_sycl_q4_int8_act_q_bytes(k_up, n_rows));
        float *      down_d = reinterpret_cast<float *>(down_q + ggml_sycl_q4_int8_act_q_bytes(k_down, n_rows));
        sycl::half * mid_h  = static_cast<sycl::half *>(gpu.ptr(mid));

        const double ms  = median_ms([&]() {
            ggml_sycl_q4_int8_quantize(gpu.q, static_cast<const sycl::half *>(gpu.ptr(halves)), k_up, up_q, up_d,
                                        n_rows);
            ggml_sycl_q4_int8_joint(gpu.q, w.gate, w.up, up_q, up_d, mid_h, n_rows);
            ggml_sycl_q4_int8_quantize(gpu.q, mid_h, k_down, down_q, down_d, n_rows);
            ggml_sycl_q4_int8_down(gpu.q, w.down, down_q, down_d, static_cast<float *>(gpu.ptr(res)), n_rows)
                .wait_and_throw();
        });
        const double ref = reference_group_ms(backend, { &gate, &up, &down }, true, x32, k_up, n_rows);
        std::printf("%6d  %10.2f %10.2f\n", n_rows, ms, ref);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const bool timing = argc == 2 && std::strcmp(argv[1], "--time") == 0;
    if (argc > 1 && !timing) {
        std::fprintf(stderr, "usage: %s [--time]\n", argv[0]);
        return 1;
    }
    try {
        bool have_gpu = false;
        for (const auto & d : sycl::device::get_devices()) {
            have_gpu |= d.is_gpu();
        }
        if (!have_gpu || ggml_backend_sycl_get_device_count() < 1) {
            std::fprintf(stderr, "SKIP: no usable SYCL GPU\n");
            return LLAMA_TEST_EXIT_SKIP;
        }

        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_sycl_init(0),
                                                                            &ggml_backend_free);
        require(backend != nullptr, "SYCL backend init failed");
        ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache_for_device(0);
        require(cache != nullptr, "SYCL unified cache unavailable for device 0");
        sycl::queue & q      = cache->get_queue();
        const int     device = ggml_sycl_get_device_id_from_queue(q);

        namespace ex = sycl::ext::oneapi::experimental;
        if (q.get_device().get_info<ex::info::device::architecture>() != ex::architecture::intel_gpu_bmg_g31) {
            std::fprintf(stderr, "SKIP: the selected device is not a Battlemage G31\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        const std::string driver = q.get_device().get_info<sycl::info::device::driver_version>();
        std::fprintf(stderr, "device %s, driver %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                     driver.c_str());

        const gpu_io gpu{ q, device };
        auto         alloc_dev = [&](size_t bytes) {
            return gpu.alloc(bytes);
        };
        auto ptr_of = [&](const ggml_sycl::mem_handle & h) {
            return gpu.ptr(h);
        };
        auto upload = [&](const ggml_sycl::mem_handle & dst, const void * src, size_t bytes) {
            gpu.upload(dst, src, bytes);
        };
        auto download = [&](void * dst, const ggml_sycl::mem_handle & src, size_t bytes) {
            gpu.download(dst, src, bytes);
        };

        xorshift rng;
        int      failed = 0;

        std::fprintf(stderr, "weights: gate, up (k %d n %d) and down (k %d n %d)\n", k_up, k_down, k_down, k_up);
        const std::vector<uint8_t> wg  = make_weight(rng, k_down, k_up);
        const std::vector<uint8_t> wu  = make_weight(rng, k_down, k_up);
        const std::vector<uint8_t> wd  = make_weight(rng, k_up, k_down);
        ggml_sycl::mem_handle      hwg = alloc_dev(wg.size());
        ggml_sycl::mem_handle      hwu = alloc_dev(wu.size());
        ggml_sycl::mem_handle      hwd = alloc_dev(wd.size());
        upload(hwg, wg.data(), wg.size());
        upload(hwu, wu.data(), wu.size());
        upload(hwd, wd.data(), wd.size());
        const dev_weights weights{ ptr_of(hwg), ptr_of(hwu), ptr_of(hwd) };
        if (timing) {
            run_timing(gpu, backend.get(), weights, { wg, k_up, k_down }, { wu, k_up, k_down }, { wd, k_down, k_up },
                       rng);
            return 0;
        }

        // One activation on the card: the halves, the quantiser's int8 and scales (one buffer, d after q, as the
        // backend lays it out), read back.
        struct dev_act {
            ggml_sycl::mem_handle halves, buf;
            host_act              host;
            size_t                q_bytes = 0, bytes = 0;
        };

        auto quantise = [&](const std::vector<uint16_t> & x, int k, quant_stats & stats) {
            dev_act a;
            a.halves  = alloc_dev(x.size() * sizeof(uint16_t));
            a.q_bytes = ggml_sycl_q4_int8_act_q_bytes(k, rows);
            a.bytes   = ggml_sycl_q4_int8_act_bytes(k, rows);
            a.buf     = alloc_dev(a.bytes);
            upload(a.halves, x.data(), x.size() * sizeof(uint16_t));
            uint8_t * base = static_cast<uint8_t *>(ptr_of(a.buf));
            ggml_sycl_q4_int8_quantize(q, static_cast<const sycl::half *>(ptr_of(a.halves)), k,
                                       reinterpret_cast<int8_t *>(base), reinterpret_cast<float *>(base + a.q_bytes),
                                       rows)
                .wait_and_throw();
            std::vector<uint8_t> raw(a.bytes);
            download(raw.data(), a.buf, a.bytes);
            a.host.k = k;
            a.host.q.resize(a.q_bytes);
            a.host.d.resize(ggml_sycl_q4_int8_act_d_bytes(k) / sizeof(float));
            std::memcpy(a.host.q.data(), raw.data(), a.q_bytes);
            std::memcpy(a.host.d.data(), raw.data() + a.q_bytes, a.host.d.size() * sizeof(float));
            check_quant(x, k, a.host.q, a.host.d, stats);
            return a;
        };
        // The same activation with every scale times wrong_d, uploaded over the buffer.
        auto corrupt = [&](dev_act & a) {
            host_act wrong = a.host;
            for (auto & v : wrong.d) {
                v *= wrong_d;
            }
            std::vector<uint8_t> raw(a.bytes);
            std::memcpy(raw.data(), wrong.q.data(), a.q_bytes);
            std::memcpy(raw.data() + a.q_bytes, wrong.d.data(), wrong.d.size() * sizeof(float));
            upload(a.buf, raw.data(), a.bytes);
            return wrong;
        };
        auto run_joint = [&](const dev_act & a) {
            ggml_sycl::mem_handle mid  = alloc_dev(static_cast<size_t>(rows) * k_down * sizeof(uint16_t));
            const uint8_t *       base = static_cast<const uint8_t *>(ptr_of(a.buf));
            ggml_sycl_q4_int8_joint(q, ptr_of(hwg), ptr_of(hwu), reinterpret_cast<const int8_t *>(base),
                                    reinterpret_cast<const float *>(base + a.q_bytes),
                                    static_cast<sycl::half *>(ptr_of(mid)), rows)
                .wait_and_throw();
            std::vector<uint16_t> out(static_cast<size_t>(rows) * k_down);
            download(out.data(), mid, out.size() * sizeof(uint16_t));
            return out;
        };
        auto run_down = [&](const dev_act & a) {
            ggml_sycl::mem_handle res  = alloc_dev(static_cast<size_t>(rows) * k_up * sizeof(float));
            const uint8_t *       base = static_cast<const uint8_t *>(ptr_of(a.buf));
            ggml_sycl_q4_int8_down(q, ptr_of(hwd), reinterpret_cast<const int8_t *>(base),
                                   reinterpret_cast<const float *>(base + a.q_bytes), static_cast<float *>(ptr_of(res)),
                                   rows)
                .wait_and_throw();
            std::vector<float> out(static_cast<size_t>(rows) * k_up);
            download(out.data(), res, out.size() * sizeof(float));
            return out;
        };

        const std::vector<sample> grid_up   = sample_grid(k_down);  // joint: n = 19968
        const std::vector<sample> grid_down = sample_grid(k_up);    // down: n = 6656

        auto joint_preds = [&](const host_act & a, const host_act * wrong) {
            std::vector<pred> p(grid_up.size());
            parallel_for(p.size(), [&](size_t i) { p[i] = predict_joint(wg, wu, a, wrong, grid_up[i]); });
            return p;
        };
        auto down_preds = [&](const host_act & a, const host_act * wrong) {
            std::vector<pred> p(grid_down.size());
            parallel_for(p.size(), [&](size_t i) { p[i] = predict_down(wd, a, wrong, grid_down[i]); });
            return p;
        };
        auto joint_values = [&](const std::vector<uint16_t> & out) {
            std::vector<double> v(grid_up.size());
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = ggml_fp16_to_fp32(out[static_cast<size_t>(grid_up[i].r) * k_down + grid_up[i].c]);
            }
            return v;
        };
        auto down_values = [&](const std::vector<float> & out) {
            std::vector<double> v(grid_down.size());
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = out[static_cast<size_t>(grid_down[i].r) * k_up + grid_down[i].c];
            }
            return v;
        };

        for (int kind : { ACT_RANDOM, ACT_EXTREME, ACT_ZERO_BLOCKS }) {
            const char * name = act_kind_name(kind);
            std::fprintf(stderr, "activation: %s\n", name);
            // The joint's input is kept where gate and up stay finite in F16; the down input has no such limit.
            const std::vector<uint16_t> x_up   = make_activation(rng, kind, k_up, 8.0f);
            const std::vector<uint16_t> x_down = make_activation(rng, kind, k_down, 30000.0f);

            quant_stats su, sd;
            dev_act     a_up   = quantise(x_up, k_up, su);
            dev_act     a_down = quantise(x_down, k_down, sd);
            for (const auto * s : { &su, &sd }) {
                const bool ok = s->wrong_q == 0 && s->wrong_d == 0;
                std::fprintf(stderr, "  %s quantiser [%s] k=%d: values=%zu tie_flips=%zu wrong_q=%zu wrong_d=%zu\n",
                             ok ? "PASS" : "FAIL", name, s == &su ? k_up : k_down, size_t(s->values), size_t(s->ties),
                             size_t(s->wrong_q), size_t(s->wrong_d));
                failed += !ok;
            }

            const std::vector<uint16_t> mid = run_joint(a_up);
            failed += !report_honest("joint gate+up+swiglu", name,
                                     judge(joint_preds(a_up.host, nullptr), joint_values(mid), false));
            const std::vector<float> res = run_down(a_down);
            failed += !report_honest("down", name, judge(down_preds(a_down.host, nullptr), down_values(res), false));

            for (const int n_rows : compare_rows) {
                if (n_rows == rows) {
                    continue;
                }
                const bool ok = check_rows(gpu, weights, x_up, a_up.host, mid, x_down, a_down.host, res, n_rows);
                std::fprintf(stderr, "  %s rows %d equal the first rows of the 512-row run [%s]\n",
                             ok ? "PASS" : "FAIL", n_rows, name);
                failed += !ok;
            }

            if (kind == ACT_RANDOM) {
                const host_act wrong_up = corrupt(a_up);
                const auto     mid_w    = run_joint(a_up);
                failed += !report_control("joint gate+up+swiglu",
                                          judge(joint_preds(a_up.host, &wrong_up), joint_values(mid_w), true));
                const host_act wrong_down = corrupt(a_down);
                const auto     res_w      = run_down(a_down);
                failed +=
                    !report_control("down", judge(down_preds(a_down.host, &wrong_down), down_values(res_w), true));
            }
        }

        // The quantiser check's own control: it must report a scale and a value it is shown wrong.
        {
            const std::vector<uint16_t> x = make_activation(rng, ACT_RANDOM, k_up, 8.0f);
            quant_stats                 base, bad_d, bad_q;
            dev_act                     a = quantise(x, k_up, base);
            std::vector<float>          d = a.host.d;
            d[3] *= 1.001f;
            check_quant(x, k_up, a.host.q, d, bad_d);
            std::vector<int8_t> qq = a.host.q;
            qq[77]                 = int8_t(qq[77] > 100 ? qq[77] - 5 : qq[77] + 5);
            check_quant(x, k_up, qq, a.host.d, bad_q);
            const bool ok = base.wrong_q == 0 && base.wrong_d == 0 && bad_d.wrong_d == 1 && bad_q.wrong_q == 1;
            std::fprintf(stderr,
                         "  %s quantiser control: honest wrong=%zu, one scale off by 0.1%% reported %zu, "
                         "one value off by 5 reported %zu\n",
                         ok ? "PASS" : "FAIL", size_t(base.wrong_q + base.wrong_d), size_t(bad_d.wrong_d),
                         size_t(bad_q.wrong_q));
            failed += !ok;
        }

        if (failed) {
            std::fprintf(stderr, "FAIL: %d checks failed (driver %s)\n", failed, driver.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "PASS: 8-bit quantiser, joint and down kernels within budget, equal in bits at every row "
                     "count, wrong-scale controls caught\n");
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

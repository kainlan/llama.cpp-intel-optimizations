// Q4R K1 (llama.cpp-xtyg): model-free CPU/GPU parity fixture for the Qwen4 QSA attention layer.
//
// QUESTION. The ten Qwen4 attention layers run on the CPU today (host KV). Would the same layer run on the
// GPU give the same bits? If not, WHERE do the bits first differ? This binary feeds one set of inputs to
// every stage of the layer on four executors and compares them bit for bit. No model is loaded.
//
// STAGES, in model order (src/models/qwen4exp.cpp build_qsa_mask and build_attn_mha). Each stage is its own
// graph and takes the CPU-today OUTPUT of the stage before it as input, so a difference in stage N is
// produced by the op of stage N and not inherited:
//   kv_write_k, kv_write_v  GGML_OP_SET_ROWS of F32 rows into an F16 cache  (the K/V writes)
//   idx_score               GGML_OP_LIGHTNING_INDEXER (4 heads, 128 dims, pooled keys, pool mask)
//   topk                    GGML_OP_TOP_K, compared as the set of live picks per row (the order is unspecified)
//   mask                    GGML_OP_TOP_K_MASK: the F16 mask of kept cells, -inf elsewhere (the QSA holes)
//   attn                    GGML_OP_FLASH_ATTN_EXT, F16 K/V as strided views of the cache, D 256, 16:2 heads, F32 Q
//   downstream              GGML_OP_MUL_MAT of the attention output with an F16 weight (the next op)
//
// EXECUTORS. cpu_today = the CPU backend as the model runs it (no use_ref, GGML_CPU_FA_F16_ROWS=1, the
// ple-replay thread counts); cpu_ref = the CPU in reference mode; gpu = the SYCL backend; gpu2 = a second
// identical gpu run (is the GPU deterministic?). Pairs: gpu~cpu_today is the question; gpu~cpu_ref says
// whether the GPU matches the reference when it does not match today's CPU; cpu_today~cpu_ref says whether
// today's CPU is itself the reference; gpu~gpu2 is the GPU's own repeatability.
// Two more checks: masked-column invariance (attn run again with other bits in every column that all rows
// mask, on each executor: the output must not move) and propagation (the CPU downstream op applied to the
// GPU attention output against the same op on the CPU one: do the attention bits reach the next op).
//
// SHAPES (F16, D 256, 16:2 heads, kpool 4): one prompt ubatch each at 512/1024/1536 columns, the 230-token
// tail at 1792 columns and one decode token at 1792. Production keeps every live pool (top_k 131072 is far
// above the pool count), so the holes there are causal ones and the incomplete tail. pp512_kv1536_sel adds a
// SYNTHETIC cut to a quarter of the pools so the selection itself is exercised; it is not a production shape.
// The ops run on contiguous graph inputs, so cache layout, graph replay and real activations are not covered.
//
// OUTPUT. One `K1_JSON {...}` line per (shape, stage, pair) and one `K1_VERDICT {...}` line per shape with the
// first stage that differs and the decision (decision table: docs/design/sycl-kv-commits-with-fill.md,
// "K1: GPU attention parity"). The process exits 0 when it ran to the end, whatever the decision: a NO-GO is
// a result, not a test failure. Exit 77: no device.
//
// MODES.   (none)       run the GPU comparison (SYCL build only; opens a device: lead only)
//          --self-test  host only: the comparator against planted differences; opens no backend
//          --cpu-pair   host only: gpu := a second CPU reference executor (plumbing control, real
//                       cpu_today~cpu_ref data)
//
// Built twice from this file: the SYCL binary, and with -DK1_NO_SYCL a host-only one (CPU backend only).

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#ifndef K1_NO_SYCL
#    include "ggml-sycl.h"
#    include "sycl-selector-fallback.hpp"
#    include "test-skip.h"
#else
#    define LLAMA_TEST_EXIT_SKIP 77
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------------------------------------
// Comparator (pure host code)
// ---------------------------------------------------------------------------------------------------------

static int g_failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                               \
        }                                                               \
    } while (0)

enum class verdict { BITEXACT, SIGNED_ZERO_ONLY, NEAR, NONFINITE_MISMATCH, DIFFERENT };

static const char * verdict_name(verdict v) {
    switch (v) {
        case verdict::BITEXACT:
            return "BITEXACT";
        case verdict::SIGNED_ZERO_ONLY:
            return "SIGNED_ZERO_ONLY";
        case verdict::NEAR:
            return "NEAR";
        case verdict::NONFINITE_MISMATCH:
            return "NONFINITE_MISMATCH";
        default:
            return "DIFFERENT";
    }
}

// NEAR is a report class, not a tolerance anyone signed: finite everywhere, at most this many ulp apart.
static constexpr uint64_t NEAR_MAX_ULP_F32 = 16;
static constexpr uint64_t NEAR_MAX_ULP_F16 = 1;

struct diff_report {
    verdict     v             = verdict::BITEXACT;
    size_t      n             = 0;
    size_t      n_diff        = 0;
    size_t      n_signed_zero = 0;
    size_t      n_nonfinite   = 0;   // one side NaN/Inf-vs-finite classes: NaN against a number
    size_t      n_nan_payload = 0;   // both NaN, different bits
    int64_t     first         = -1;  // element index of the first differing element
    uint32_t    first_a       = 0;
    uint32_t    first_b       = 0;
    uint64_t    max_ulp       = 0;
    int64_t     max_ulp_at    = -1;
    double      max_abs_diff  = 0;  // f32 only: largest |a-b| over finite pairs, and the largest |b| there,
    double      max_abs_ref   = 0;  // so a huge ulp gap on near-zero values can be told from a real error
    uint64_t    hash_a        = 0;
    uint64_t    hash_b        = 0;
    int64_t     ne0           = 1;
    std::string note;
};

static uint64_t fnv64(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t        h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

static uint32_t ordered_key(uint32_t bits, int width) {
    const uint32_t sign = width == 2 ? 0x8000u : 0x80000000u;
    const uint32_t full = width == 2 ? 0xffffu : 0xffffffffu;
    return (bits & sign) ? (~bits & full) : (bits | sign);
}

static bool bits_zero(uint32_t bits, int width) {
    return (bits & (width == 2 ? 0x7fffu : 0x7fffffffu)) == 0;
}

static bool bits_nan(uint32_t bits, int width) {
    return width == 2 ? ((bits & 0x7c00u) == 0x7c00u && (bits & 0x3ffu) != 0) :
                        ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x7fffffu) != 0);
}

static double bits_f32_value(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

static uint32_t load_bits(const uint8_t * p, int width) {
    uint32_t v = 0;
    std::memcpy(&v, p, (size_t) width);
    return v;
}

// Compare two element arrays by bits. width 2 = f16, 4 = f32, `is_int` makes any difference DIFFERENT.
static diff_report compare_bits(const void * a, const void * b, size_t n, int width, int64_t ne0, bool is_int = false) {
    diff_report r;
    r.n                = n;
    r.ne0              = ne0 > 0 ? ne0 : 1;
    r.hash_a           = fnv64(a, n * width);
    r.hash_b           = fnv64(b, n * width);
    const uint8_t * pa = (const uint8_t *) a;
    const uint8_t * pb = (const uint8_t *) b;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = load_bits(pa + i * width, width);
        const uint32_t y = load_bits(pb + i * width, width);
        if (width == 4 && !is_int && !bits_nan(y, 4) && (y & 0x7f800000u) != 0x7f800000u) {
            r.max_abs_ref = std::max(r.max_abs_ref, std::fabs(bits_f32_value(y)));
        }
        if (x == y) {
            continue;
        }
        ++r.n_diff;
        if (r.first < 0) {
            r.first   = (int64_t) i;
            r.first_a = x;
            r.first_b = y;
        }
        if (is_int) {
            continue;
        }
        if (bits_zero(x, width) && bits_zero(y, width)) {
            ++r.n_signed_zero;
        } else if (bits_nan(x, width) && bits_nan(y, width)) {
            ++r.n_nan_payload;
        } else if (bits_nan(x, width) || bits_nan(y, width)) {
            ++r.n_nonfinite;
        } else {
            if (width == 4) {
                const double fx = bits_f32_value(x), fy = bits_f32_value(y);
                r.max_abs_diff = std::max(r.max_abs_diff, std::fabs(fx - fy));
            }
            const uint32_t kx  = ordered_key(x, width);
            const uint32_t ky  = ordered_key(y, width);
            const uint64_t ulp = kx > ky ? kx - ky : ky - kx;
            if (ulp > r.max_ulp) {
                r.max_ulp    = ulp;
                r.max_ulp_at = (int64_t) i;
            }
        }
    }
    if (r.n_diff == 0) {
        r.v = verdict::BITEXACT;
    } else if (is_int) {
        r.v = verdict::DIFFERENT;
    } else if (r.n_nonfinite > 0) {
        r.v = verdict::NONFINITE_MISMATCH;
    } else if (r.n_diff == r.n_signed_zero + r.n_nan_payload) {
        r.v = r.n_nan_payload ? verdict::DIFFERENT : verdict::SIGNED_ZERO_ONLY;
    } else if (r.max_ulp <= (width == 2 ? NEAR_MAX_ULP_F16 : NEAR_MAX_ULP_F32)) {
        r.v = verdict::NEAR;
    } else {
        r.v = verdict::DIFFERENT;
    }
    return r;
}

// The F16 mask [n_kv, n_rows]: which cells each row keeps. Beyond the bits, a cell that one side masks (-inf)
// and the other keeps is the defect that changes the attended set.
struct mask_report {
    diff_report bits;
    size_t      n_neginf_mismatch = 0;
    int64_t     first_row         = -1;  // first cell whose -inf-ness differs
    int64_t     first_col         = -1;
    size_t      n_dead_cols_a     = 0;   // columns masked for every row
    size_t      n_dead_cols_b     = 0;
    size_t      n_dead_cols_diff  = 0;

    bool masked_equal() const { return n_neginf_mismatch == 0 && n_dead_cols_diff == 0; }
};

static bool f16_is_neginf(uint16_t h) {
    return h == 0xfc00u;
}

static mask_report compare_mask(const uint16_t * a, const uint16_t * b, int64_t n_kv, int64_t n_rows) {
    mask_report m;
    m.bits = compare_bits(a, b, (size_t) (n_kv * n_rows), 2, n_kv);
    std::vector<char> dead_a((size_t) n_kv, 1), dead_b((size_t) n_kv, 1);
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < n_kv; ++c) {
            const uint16_t x = a[r * n_kv + c], y = b[r * n_kv + c];
            if (!f16_is_neginf(x)) {
                dead_a[(size_t) c] = 0;
            }
            if (!f16_is_neginf(y)) {
                dead_b[(size_t) c] = 0;
            }
            if (f16_is_neginf(x) != f16_is_neginf(y)) {
                if (m.first_row < 0) {
                    m.first_row = r;
                    m.first_col = c;
                }
                ++m.n_neginf_mismatch;
            }
        }
    }
    for (int64_t c = 0; c < n_kv; ++c) {
        m.n_dead_cols_a += dead_a[(size_t) c];
        m.n_dead_cols_b += dead_b[(size_t) c];
        m.n_dead_cols_diff += dead_a[(size_t) c] != dead_b[(size_t) c];
    }
    return m;
}

enum class sel_verdict { EXACT, TIE_ONLY, DIFFERENT };

static const char * sel_name(sel_verdict v) {
    return v == sel_verdict::EXACT ? "EXACT" : v == sel_verdict::TIE_ONLY ? "TIE_ONLY" : "DIFFERENT";
}

struct sel_report {
    sel_verdict v           = sel_verdict::EXACT;
    int64_t     first_row   = -1;
    size_t      n_rows_diff = 0;
};

// Per row, the picks are an unordered list of pool ids. Only LIVE picks count (score above -inf: the same rule
// ggml_top_k_mask applies), compared as sets. A row whose sets differ only in picks that tie the row's boundary
// score is a tie flip (which of equal scores is kept is unspecified); it is reported apart.
static sel_report compare_selection(const int32_t * a,
                                    const int32_t * b,
                                    const float *   score,
                                    int64_t         n_top,
                                    int64_t         n_rows,
                                    int64_t         n_pool) {
    sel_report rep;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * s    = score + r * n_pool;
        auto          live = [&](const int32_t * p) {
            std::vector<int32_t> v;
            float                boundary = INFINITY;
            for (int64_t i = 0; i < n_top; ++i) {
                const int32_t id = p[r * n_top + i];
                if (id >= 0 && id < n_pool && s[id] > -INFINITY) {
                    v.push_back(id);
                    boundary = std::min(boundary, s[id]);
                }
            }
            std::sort(v.begin(), v.end());
            return std::make_pair(v, boundary);
        };
        auto la = live(a);
        auto lb = live(b);
        if (la.first == lb.first) {
            continue;
        }
        std::vector<int32_t> sym;
        std::set_symmetric_difference(la.first.begin(), la.first.end(), lb.first.begin(), lb.first.end(),
                                      std::back_inserter(sym));
        bool tie = true;
        for (int32_t id : sym) {
            const float bound = std::min(la.second, lb.second);
            tie               = tie && s[id] == bound;
        }
        ++rep.n_rows_diff;
        if (rep.first_row < 0) {
            rep.first_row = r;
        }
        if (!tie) {
            rep.v = sel_verdict::DIFFERENT;
        } else if (rep.v == sel_verdict::EXACT) {
            rep.v = sel_verdict::TIE_ONLY;
        }
    }
    return rep;
}

// ---------------------------------------------------------------------------------------------------------
// Decision table (pure host code; the doc has the same table)
// ---------------------------------------------------------------------------------------------------------

enum stage_id { ST_KV_K, ST_KV_V, ST_IDX, ST_TOPK, ST_MASK, ST_ATTN, ST_DOWN, ST_COUNT };

static const char * stage_name(int s) {
    static const char * n[] = { "kv_write_k", "kv_write_v", "idx_score", "topk", "mask", "attn", "downstream" };
    return n[s];
}

// verdict per stage and pair, reduced to a rank: 0 exact, 1 signed zero only, 2 near, 3 worse.
static int rank_of(verdict v) {
    switch (v) {
        case verdict::BITEXACT:
            return 0;
        case verdict::SIGNED_ZERO_ONLY:
            return 1;
        case verdict::NEAR:
            return 2;
        default:
            return 3;
    }
}

struct shape_result {
    bool   gpu_ran            = false;  // the gpu executor ran every stage
    int    gpu_cpu[ST_COUNT]  = {};     // rank, gpu~cpu_today
    int    gpu_ref[ST_COUNT]  = {};     // gpu~cpu_ref
    int    gpu_gpu2[ST_COUNT] = {};     // gpu~gpu2
    bool   inv_gpu_ok         = true;   // masked-column invariance, gpu
    int    propagated         = 0;      // rank of the CPU downstream op on the gpu vs cpu attention output
    double attn_gpu_cpu_abs   = 0;      // attention max |a-b|: gpu vs cpu_today
    double attn_cpu_ref_abs   = 0;      // attention max |a-b|: cpu_today vs cpu_ref (the cpu's own spread)
    bool   nan_free           = true;   // no gpu~cpu pair reported a NaN/Inf mismatch
};

struct decision {
    std::string verdict;
    std::string reason;
    int         first_stage = -1;
};

static decision decide(const shape_result & s) {
    decision d;
    if (!s.gpu_ran) {
        d.verdict = "INCONCLUSIVE";
        d.reason  = "the gpu executor did not run every stage (no device or an unsupported op)";
        return d;
    }
    for (int i = 0; i < ST_COUNT; ++i) {
        if (s.gpu_cpu[i] != 0 && d.first_stage < 0) {
            d.first_stage = i;
        }
    }
    for (int i = 0; i < ST_COUNT; ++i) {
        if (s.gpu_gpu2[i] != 0) {
            d.verdict = "NO-GO";
            d.reason  = std::string("the gpu is not repeatable at ") + stage_name(i);
            return d;
        }
    }
    if (!s.inv_gpu_ok) {
        d.verdict = "NO-GO";
        d.reason  = "gpu attention output depends on the bits of fully masked columns";
        return d;
    }
    if (d.first_stage < 0) {
        d.verdict = "SHADOW-WORTHY";
        d.reason  = "every stage bit-exact against the cpu the model uses today";
        return d;
    }
    if (d.first_stage < ST_ATTN) {
        d.verdict = "NO-GO";
        d.reason  = std::string("first drift before attention, at ") + stage_name(d.first_stage);
        return d;
    }
    bool matches_ref = true;
    for (int i = 0; i < ST_COUNT; ++i) {
        matches_ref = matches_ref && s.gpu_ref[i] == 0;
    }
    if (matches_ref) {
        d.verdict = "SHADOW-WORTHY";
        d.reason  = "gpu equals the cpu reference; today's cpu path differs from it (drift is on the cpu side)";
        return d;
    }
    // The two cpu paths already differ from each other in most attention elements (see the doc). A gpu that
    // differs from today's cpu by no more than the cpu paths differ from each other adds no new kind of drift.
    if (d.first_stage == ST_ATTN && s.nan_free && s.gpu_cpu[ST_ATTN] <= 2 && s.attn_cpu_ref_abs > 0 &&
        s.attn_gpu_cpu_abs <= 2.0 * s.attn_cpu_ref_abs) {
        d.verdict = "SHADOW-WORTHY";
        d.reason =
            "attention drift is inside the spread between the two cpu paths (rounding-order level, not bit-exact)";
        return d;
    }
    if (d.first_stage == ST_ATTN && s.gpu_cpu[ST_ATTN] == 1 && s.gpu_cpu[ST_DOWN] == 0 && s.propagated == 0) {
        d.verdict = "SHADOW-WORTHY";
        d.reason  = "attention differs only in zero signs and the next op absorbs them";
        return d;
    }
    d.verdict = "NO-GO";
    d.reason  = std::string("first drift at ") + stage_name(d.first_stage) + ", gpu matches neither cpu path";
    return d;
}

// ---------------------------------------------------------------------------------------------------------
// Self test: the comparator against planted differences
// ---------------------------------------------------------------------------------------------------------

static std::vector<float> ramp_f32(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = 0.001f * (float) (i % 977) - 0.4f;
    }
    return v;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static int run_self_test() {
    // identical: positive control
    {
        auto a = ramp_f32(4096);
        auto b = a;
        auto r = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.v == verdict::BITEXACT && r.first < 0 && r.n_diff == 0);
    }
    // one flipped low bit, one flipped exponent bit
    {
        auto a  = ramp_f32(4096);
        auto b  = a;
        b[1000] = bits_f32(f32_bits(b[1000]) ^ 1u);
        auto r  = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.v == verdict::NEAR && r.first == 1000 && r.n_diff == 1 && r.max_ulp == 1);
        CHECK(r.first_a != r.first_b && (r.first_a ^ r.first_b) == 1u);
        b[1000] = bits_f32(f32_bits(a[1000]) ^ (1u << 27));
        r       = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.v == verdict::DIFFERENT && r.first == 1000 && r.max_ulp > NEAR_MAX_ULP_F32);
    }
    // magnitude: a one-ulp flip on a value of 0.6 moves it by about 6e-8, and the largest reference is reported
    {
        auto a  = ramp_f32(4096);
        auto b  = a;
        b[1000] = bits_f32(f32_bits(b[1000]) ^ 1u);
        auto r  = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.max_abs_diff > 0 && r.max_abs_diff < 1e-6);
        CHECK(r.max_abs_ref > 0.5 && r.max_abs_ref < 0.6);
    }
    // a flipped bit in an f16 array is NEAR at 1 ulp and DIFFERENT at more
    {
        std::vector<uint16_t> a(512, 0x3c00u), b = a;
        b[7] ^= 1u;
        auto r = compare_bits(a.data(), b.data(), a.size(), 2, 64);
        CHECK(r.v == verdict::NEAR && r.first == 7);
        b[7] = a[7] ^ 0x10u;
        r    = compare_bits(a.data(), b.data(), a.size(), 2, 64);
        CHECK(r.v == verdict::DIFFERENT);
    }
    // signed zero only
    {
        auto a = ramp_f32(1024);
        a[5]   = 0.0f;
        auto b = a;
        b[5]   = -0.0f;
        auto r = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.v == verdict::SIGNED_ZERO_ONLY && r.first == 5 && r.n_signed_zero == 1);
        b[9] = bits_f32(f32_bits(b[9]) ^ 1u);  // a real difference on top turns it into NEAR
        r    = compare_bits(a.data(), b.data(), a.size(), 4, 256);
        CHECK(r.v == verdict::NEAR && r.first == 5);
    }
    // NaN against a number, and two NaNs with different payloads
    {
        auto a = ramp_f32(64);
        auto b = a;
        b[3]   = NAN;
        auto r = compare_bits(a.data(), b.data(), a.size(), 4, 8);
        CHECK(r.v == verdict::NONFINITE_MISMATCH && r.first == 3);
        a[3] = bits_f32(0x7fc00001u);
        b[3] = bits_f32(0x7fc00002u);
        r    = compare_bits(a.data(), b.data(), a.size(), 4, 8);
        CHECK(r.v == verdict::DIFFERENT && r.n_nan_payload == 1);
    }
    // integers: any difference counts
    {
        std::vector<int32_t> a(100, 3), b = a;
        b[40]  = 4;
        auto r = compare_bits(a.data(), b.data(), a.size(), 4, 10, true);
        CHECK(r.v == verdict::DIFFERENT && r.first == 40);
    }
    // masked columns: positive control, a wrong kept cell, a wrong masked cell, a dead column that is not
    {
        const int64_t         n_kv = 16, n_rows = 4;
        std::vector<uint16_t> a((size_t) (n_kv * n_rows), 0u);
        for (int64_t r = 0; r < n_rows; ++r) {
            a[(size_t) (r * n_kv + 9)] = 0xfc00u;  // column 9 is dead for every row
            for (int64_t c = 12; c < n_kv; ++c) {
                a[(size_t) (r * n_kv + c)] = 0xfc00u;
            }
        }
        auto b = a;
        auto m = compare_mask(a.data(), b.data(), n_kv, n_rows);
        CHECK(m.bits.v == verdict::BITEXACT && m.masked_equal() && m.n_dead_cols_a == 5);
        b[(size_t) (3 * n_kv + 7)] = 0xfc00u;  // one row masks a cell the reference keeps
        m                          = compare_mask(a.data(), b.data(), n_kv, n_rows);
        CHECK(!m.masked_equal() && m.first_row == 3 && m.first_col == 7 && m.n_neginf_mismatch == 1);
        CHECK(m.n_dead_cols_diff == 0);
        auto c = a;
        for (int64_t r = 0; r < n_rows; ++r) {
            c[(size_t) (r * n_kv + 9)] = 0u;  // the dead column comes alive for every row
        }
        m = compare_mask(a.data(), c.data(), n_kv, n_rows);
        CHECK(m.n_dead_cols_diff == 1 && m.first_row == 0 && m.first_col == 9 && m.n_neginf_mismatch == 4);
        auto d                     = a;
        d[(size_t) (1 * n_kv + 2)] = 0x8000u;  // -0 where the reference has +0
        m                          = compare_mask(a.data(), d.data(), n_kv, n_rows);
        CHECK(m.masked_equal() && m.bits.v == verdict::SIGNED_ZERO_ONLY && m.bits.first == n_kv + 2);
    }
    // selection: unordered positive control, swapped row, tie flip, dead picks
    {
        const int64_t      n_top = 4, n_rows = 3, n_pool = 8;
        std::vector<float> score((size_t) (n_pool * n_rows));
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t p = 0; p < n_pool; ++p) {
                score[(size_t) (r * n_pool + p)] = (float) ((p * 5 + r * 3) % 8) * 0.5f;  // distinct per row
            }
        }
        // row picks: the 4 highest scores of each row
        std::vector<int32_t> a((size_t) (n_top * n_rows));
        for (int64_t r = 0; r < n_rows; ++r) {
            std::vector<int32_t> ids(n_pool);
            for (int32_t p = 0; p < n_pool; ++p) {
                ids[p] = p;
            }
            std::sort(ids.begin(), ids.end(), [&](int32_t x, int32_t y) {
                return score[(size_t) (r * n_pool + x)] > score[(size_t) (r * n_pool + y)];
            });
            for (int64_t i = 0; i < n_top; ++i) {
                a[(size_t) (r * n_top + i)] = ids[(size_t) i];
            }
        }
        auto b = a;
        std::reverse(b.begin() + n_top, b.begin() + 2 * n_top);  // other order within row 1
        auto s = compare_selection(a.data(), b.data(), score.data(), n_top, n_rows, n_pool);
        CHECK(s.v == sel_verdict::EXACT);
        auto c = a;  // swapped indexer rows 0 and 2
        std::swap_ranges(c.begin(), c.begin() + n_top, c.begin() + 2 * n_top);
        s = compare_selection(a.data(), c.data(), score.data(), n_top, n_rows, n_pool);
        CHECK(s.v == sel_verdict::DIFFERENT && s.first_row == 0 && s.n_rows_diff == 2);
        // tie flip: make two picks tie at the boundary of row 0
        std::vector<float>   tied               = score;
        std::vector<int32_t> a2                 = a;
        tied[(size_t) a2[(size_t) (n_top - 1)]] = 1.0f;  // boundary pick of row 0
        int32_t other                           = -1;
        for (int32_t p = 0; p < n_pool; ++p) {
            if (std::find(a2.begin(), a2.begin() + n_top, p) == a2.begin() + n_top) {
                other = p;
                break;
            }
        }
        tied[(size_t) other]    = 1.0f;
        auto t                  = a2;
        t[(size_t) (n_top - 1)] = other;
        s                       = compare_selection(a2.data(), t.data(), tied.data(), n_top, n_rows, n_pool);
        CHECK(s.v == sel_verdict::TIE_ONLY && s.first_row == 0);
        // dead picks (-inf score) in different places do not count
        std::vector<float> dead = score;
        dead[(size_t) 0]        = -INFINITY;
        dead[(size_t) 1]        = -INFINITY;
        auto e                  = a;
        auto f                  = a;
        e[(size_t) 0]           = 0;  // the same slot holds a different dead pick in each list
        f[(size_t) 0]           = 1;
        s                       = compare_selection(e.data(), f.data(), dead.data(), n_top, n_rows, n_pool);
        CHECK(s.v == sel_verdict::EXACT);
    }
    // decision table
    {
        shape_result ok;
        ok.gpu_ran = true;
        CHECK(decide(ok).verdict == "SHADOW-WORTHY");
        shape_result nogpu;
        CHECK(decide(nogpu).verdict == "INCONCLUSIVE");
        shape_result up     = ok;
        up.gpu_cpu[ST_MASK] = 3;
        up.gpu_cpu[ST_ATTN] = 3;
        auto d              = decide(up);
        CHECK(d.verdict == "NO-GO" && d.first_stage == ST_MASK);
        shape_result at     = ok;
        at.gpu_cpu[ST_ATTN] = 2;
        at.gpu_cpu[ST_DOWN] = 2;
        at.gpu_ref[ST_ATTN] = 2;
        d                   = decide(at);
        CHECK(d.verdict == "NO-GO" && d.first_stage == ST_ATTN);
        shape_result rf = at;  // the gpu equals the reference: the drift is the cpu path
        for (int i = 0; i < ST_COUNT; ++i) {
            rf.gpu_ref[i] = 0;
        }
        CHECK(decide(rf).verdict == "SHADOW-WORTHY");
        shape_result sp     = at;  // gpu drift no larger than the cpu paths' own spread
        sp.attn_gpu_cpu_abs = 1.5e-7;
        sp.attn_cpu_ref_abs = 1.0e-7;
        CHECK(decide(sp).verdict == "SHADOW-WORTHY");
        sp.attn_gpu_cpu_abs = 5.0e-7;  // five times the spread
        CHECK(decide(sp).verdict == "NO-GO");
        sp.attn_gpu_cpu_abs = 1.5e-7;
        sp.nan_free         = false;
        CHECK(decide(sp).verdict == "NO-GO");
        shape_result sz     = ok;
        sz.gpu_cpu[ST_ATTN] = 1;
        sz.gpu_ref[ST_ATTN] = 1;
        CHECK(decide(sz).verdict == "SHADOW-WORTHY");
        sz.propagated = 2;
        CHECK(decide(sz).verdict == "NO-GO");
        shape_result nd      = ok;
        nd.gpu_gpu2[ST_ATTN] = 2;
        CHECK(decide(nd).verdict == "NO-GO");
        shape_result iv = ok;
        iv.inv_gpu_ok   = false;
        CHECK(decide(iv).verdict == "NO-GO");
    }
    std::printf("self-test: %s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------------------------------------

static constexpr int D       = 256;
static constexpr int H_Q     = 16;
static constexpr int H_KV    = 2;
static constexpr int KPOOL   = 4;
static constexpr int IDX_DIM = 128;
static constexpr int IDX_H   = 4;
static constexpr int N_OUT   = 1024;  // downstream weight columns: H_Q * D -> N_OUT

struct shape {
    const char * name;
    int          n_kv;
    int          ne01;
    int          pos0;
    int          threads;
    bool         cut;  // synthetic: keep a quarter of the pools
};

static const shape SHAPES[] = {
    { "pp512_kv512",      512,  512, 0,    16, false },
    { "pp512_kv1024",     1024, 512, 512,  16, false },
    { "pp512_kv1536",     1536, 512, 1024, 16, false },
    { "pp230_kv1792",     1792, 230, 1536, 16, false },
    { "dec1_kv1792",      1792, 1,   1766, 4,  false },
    { "pp512_kv1536_sel", 1536, 512, 1024, 16, true  },
};

static ggml_fp16_t h16(float f) {
    return ggml_fp32_to_fp16(f);
}

// F32 values with the cases that distinguish rounding paths: half-way points between two f16 values (ties to
// even), negative zero, and magnitudes below the f16 normal range.
static std::vector<float> gen_rows_f32(size_t n, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float>                    v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = u(rng);
        if (i % 7 == 3) {
            const uint16_t lo = (uint16_t) h16(x);
            const uint16_t hi = (uint16_t) (lo + 1);
            x                 = 0.5f * (ggml_fp16_to_fp32((ggml_fp16_t) lo) + ggml_fp16_to_fp32((ggml_fp16_t) hi));
        } else if (i % 31 == 5) {
            x = -0.0f;
        } else if (i % 53 == 11) {
            x = 3.0e-8f * x;
        }
        v[i] = x;
    }
    return v;
}

static std::vector<ggml_fp16_t> gen_f16(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<ggml_fp16_t>              v(n);
    for (auto & x : v) {
        x = h16(scale * u(rng));
    }
    return v;
}

static std::vector<float> gen_f32(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float>                    v(n);
    for (auto & x : v) {
        x = scale * u(rng);
    }
    return v;
}

using bytes = std::vector<uint8_t>;

template <typename T> static bytes to_bytes(const std::vector<T> & v) {
    bytes b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

struct graph_input {
    ggml_tensor * t;
    const bytes * data;
};

struct stage_run {
    bool        ok = false;
    std::string why;
    bytes       out;
};

using builder = std::function<ggml_tensor *(ggml_context *, std::vector<graph_input> &)>;

static stage_run run_stage(ggml_backend_t be, const builder & build) {
    stage_run                r;
    ggml_init_params         params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context *           ctx    = ggml_init(params);
    std::vector<graph_input> in;
    ggml_tensor *            out = build(ctx, in);
    if (!out) {
        r.why = "graph build failed";
        ggml_free(ctx);
        return r;
    }
    if (!ggml_is_contiguous(out)) {
        out = ggml_cont(ctx, out);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(be, n)) {
            r.why = std::string("unsupported op ") + ggml_op_name(n->op);
            ggml_free(ctx);
            return r;
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        r.why = "buffer allocation failed";
        ggml_free(ctx);
        return r;
    }
    for (const auto & gi : in) {
        ggml_backend_tensor_set(gi.t, gi.data->data(), 0, ggml_nbytes(gi.t));
    }
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        r.why = "compute failed";
    } else {
        ggml_backend_synchronize(be);
        r.out.resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, r.out.data(), 0, r.out.size());
        r.ok = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static ggml_tensor * add_in(ggml_context *             ctx,
                            std::vector<graph_input> & in,
                            const bytes &              data,
                            ggml_type                  type,
                            int64_t                    ne0,
                            int64_t                    ne1 = 1,
                            int64_t                    ne2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    in.push_back({ t, &data });
    return t;
}

struct inputs {
    bytes cache_k0, cache_v0;                 // F16 [H_KV*D, n_kv], stale and committed cells
    bytes rows_k, rows_v;                     // F32 [H_KV*D, ne01]
    bytes idxs;                               // I64 [ne01]
    bytes iq, ipooled, iweights, ipool_mask;  // indexer
    bytes keep, pool_idxs, tail_idxs;         // top_k_mask
    bytes q;                                  // F32 [D, ne01, H_Q]
    bytes wo;                                 // F16 [H_Q*D, N_OUT]
    int   n_pool = 0, n_top = 0;
};

static inputs make_inputs(const shape & s) {
    inputs    x;
    const int n_pool    = s.n_kv / KPOOL;
    const int filled    = s.pos0 + s.ne01;
    x.n_pool            = n_pool;
    x.n_top             = s.cut ? n_pool / 4 : n_pool;  // production: min(n_pool, top_k / kpool) = n_pool
    const uint32_t seed = 0x4b31u ^ (uint32_t) (s.n_kv * 2654435761u) ^ (uint32_t) (s.ne01 * 40503u);
    x.cache_k0          = to_bytes(gen_f16((size_t) H_KV * D * s.n_kv, seed + 1));
    x.cache_v0          = to_bytes(gen_f16((size_t) H_KV * D * s.n_kv, seed + 2));
    x.rows_k            = to_bytes(gen_rows_f32((size_t) H_KV * D * s.ne01, seed + 3));
    x.rows_v            = to_bytes(gen_rows_f32((size_t) H_KV * D * s.ne01, seed + 4));
    std::vector<int64_t> idx((size_t) s.ne01);
    for (int i = 0; i < s.ne01; ++i) {
        idx[(size_t) i] = s.pos0 + i;
    }
    x.idxs    = to_bytes(idx);
    x.iq      = to_bytes(gen_f32((size_t) IDX_DIM * IDX_H * s.ne01, seed + 5));
    x.ipooled = to_bytes(gen_f32((size_t) IDX_DIM * n_pool, seed + 6));
    std::vector<float> w((size_t) IDX_H * s.ne01, 1.0f / std::sqrt((float) IDX_DIM));
    x.iweights = to_bytes(w);
    std::vector<ggml_fp16_t> pm((size_t) n_pool * s.ne01, h16(-INFINITY));
    for (int i = 0; i < s.ne01; ++i) {
        for (int b = 0; b < n_pool; ++b) {
            if (KPOOL * b + KPOOL - 1 <= s.pos0 + i) {
                pm[(size_t) i * n_pool + b] = h16(0.0f);
            }
        }
    }
    x.ipool_mask = to_bytes(pm);
    x.keep       = to_bytes(std::vector<ggml_fp16_t>((size_t) s.n_kv, h16(0.0f)));
    std::vector<int32_t> pidx((size_t) KPOOL * n_pool, s.n_kv);
    for (int b = 0; b < n_pool; ++b) {
        if (KPOOL * b + KPOOL - 1 < filled) {
            for (int j = 0; j < KPOOL; ++j) {
                pidx[(size_t) b * KPOOL + j] = KPOOL * b + j;
            }
        }
    }
    x.pool_idxs = to_bytes(pidx);
    std::vector<int32_t> tidx((size_t) (KPOOL - 1) * s.ne01, s.n_kv);
    for (int i = 0; i < s.ne01; ++i) {
        const int p = s.pos0 + i, r = p % KPOOL;
        if (r < KPOOL - 1) {  // an open block: its members up to and including this token
            for (int j = 0; j <= r; ++j) {
                tidx[(size_t) i * (KPOOL - 1) + j] = p - r + j;
            }
        }
    }
    x.tail_idxs = to_bytes(tidx);
    x.q         = to_bytes(gen_f32((size_t) D * s.ne01 * H_Q, seed + 7, 1.0f));
    x.wo        = to_bytes(gen_f16((size_t) H_Q * D * N_OUT, seed + 8, 1.0f / 64.0f));
    return x;
}

// The attention graph over F16 cache views shaped like the model's K/V views: head-major strides into a
// [H_KV*D, n_kv] cache row per cell. The cache and mask are the inputs.
static ggml_tensor * build_attn(ggml_context *             ctx,
                                std::vector<graph_input> & in,
                                const shape &              s,
                                const inputs &             x,
                                const bytes &              cache_k,
                                const bytes &              cache_v,
                                const bytes &              mask) {
    ggml_tensor * ck  = add_in(ctx, in, cache_k, GGML_TYPE_F16, (int64_t) H_KV * D, s.n_kv);
    ggml_tensor * cv  = add_in(ctx, in, cache_v, GGML_TYPE_F16, (int64_t) H_KV * D, s.n_kv);
    ggml_tensor * q   = add_in(ctx, in, x.q, GGML_TYPE_F32, D, s.ne01, H_Q);
    ggml_tensor * m   = add_in(ctx, in, mask, GGML_TYPE_F16, s.n_kv, s.ne01);
    const size_t  nb1 = ck->nb[1], nb2 = (size_t) D * sizeof(ggml_fp16_t);
    ggml_tensor * k = ggml_view_3d(ctx, ck, D, s.n_kv, H_KV, nb1, nb2, 0);
    ggml_tensor * v = ggml_view_3d(ctx, cv, D, s.n_kv, H_KV, nb1, nb2, 0);
    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    if (!ggml_prec_set_acc(o, GGML_PREC_F32)) {
        return nullptr;
    }
    return o;
}

// executors
enum exec_id { EX_CPU_TODAY, EX_CPU_REF, EX_GPU, EX_GPU2, EX_COUNT };

struct executors {
    ggml_backend_t be[EX_COUNT] = {};
};

struct stage_outputs {
    stage_run run[EX_COUNT];
};

static void set_threads(const executors & ex, int n) {
    for (ggml_backend_t b : ex.be) {
        if (b && ggml_backend_is_cpu(b)) {
            ggml_backend_cpu_set_n_threads(b, n);
        }
    }
}

static stage_outputs run_all(const executors & ex, const builder & b) {
    stage_outputs o;
    for (int e = 0; e < EX_COUNT; ++e) {
        if (ex.be[e]) {
            o.run[e] = run_stage(ex.be[e], b);
        } else {
            o.run[e].why = "executor absent";
        }
    }
    return o;
}

static const char * pair_name(int p) {
    static const char * n[] = { "gpu_vs_cpu_today", "gpu_vs_cpu_ref", "cpu_today_vs_cpu_ref", "gpu_vs_gpu2" };
    return n[p];
}

static const int PAIR_A[] = { EX_GPU, EX_GPU, EX_CPU_TODAY, EX_GPU };
static const int PAIR_B[] = { EX_CPU_TODAY, EX_CPU_REF, EX_CPU_REF, EX_GPU2 };

static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
        }
        o += c;
    }
    return o;
}

static void print_first(const diff_report & r, int stage) {
    if (r.first < 0) {
        return;
    }
    const int64_t col = r.first % r.ne0, row = r.first / r.ne0;
    std::printf(",\"first\":{\"index\":%lld,\"col\":%lld,\"row\":%lld,\"a\":\"0x%x\",\"b\":\"0x%x\"",
                (long long) r.first, (long long) col, (long long) row, r.first_a, r.first_b);
    if (stage == ST_ATTN) {
        std::printf(",\"dim\":%lld,\"head\":%lld,\"token\":%lld", (long long) col, (long long) (row % H_Q),
                    (long long) (row / H_Q));
    } else if (stage == ST_KV_K || stage == ST_KV_V) {
        std::printf(",\"cell\":%lld,\"kv_head\":%lld,\"dim\":%lld", (long long) row, (long long) (col / D),
                    (long long) (col % D));
    }
    std::printf("}");
}

// Compare one stage across the pairs, print a K1_JSON line each, return the ranks.
struct stage_cmp {
    int     rank[4]     = { 3, 3, 3, 3 };
    bool    ran[4]      = {};
    verdict v[4]        = {};
    double  abs_diff[4] = {};
};

static stage_cmp compare_stage(const shape &         s,
                               int                   stage,
                               const stage_outputs & o,
                               const inputs &        x,
                               const bytes *         score_cpu) {
    stage_cmp c;
    for (int p = 0; p < 4; ++p) {
        const stage_run & a = o.run[PAIR_A[p]];
        const stage_run & b = o.run[PAIR_B[p]];
        if (!a.ok || !b.ok) {
            std::printf(
                "K1_JSON {\"shape\":\"%s\",\"stage\":\"%s\",\"pair\":\"%s\",\"verdict\":\"NOT_RUN\",\"why\":\"%s\"}\n",
                s.name, stage_name(stage), pair_name(p), json_escape(!a.ok ? a.why : b.why).c_str());
            continue;
        }
        c.ran[p] = true;
        if (a.out.size() != b.out.size()) {
            std::printf(
                "K1_JSON "
                "{\"shape\":\"%s\",\"stage\":\"%s\",\"pair\":\"%s\",\"verdict\":\"DIFFERENT\",\"why\":\"size\"}\n",
                s.name, stage_name(stage), pair_name(p));
            c.rank[p] = 3;
            continue;
        }
        diff_report r;
        std::string extra;
        switch (stage) {
            case ST_KV_K:
            case ST_KV_V:
                r = compare_bits(a.out.data(), b.out.data(), a.out.size() / 2, 2, (int64_t) H_KV * D);
                break;
            case ST_IDX:
                r = compare_bits(a.out.data(), b.out.data(), a.out.size() / 4, 4, x.n_pool);
                break;
            case ST_TOPK:
                {
                    const sel_report sr =
                        compare_selection((const int32_t *) a.out.data(), (const int32_t *) b.out.data(),
                                          (const float *) score_cpu->data(), x.n_top, s.ne01, x.n_pool);
                    r.v      = sr.v == sel_verdict::EXACT    ? verdict::BITEXACT :
                               sr.v == sel_verdict::TIE_ONLY ? verdict::NEAR :
                                                               verdict::DIFFERENT;
                    r.n      = (size_t) s.ne01;
                    r.n_diff = sr.n_rows_diff;
                    r.first  = sr.first_row;
                    r.ne0    = 1;
                    extra    = std::string(",\"selection\":\"") + sel_name(sr.v) + "\"";
                    break;
                }
            case ST_MASK:
                {
                    const mask_report mr =
                        compare_mask((const uint16_t *) a.out.data(), (const uint16_t *) b.out.data(), s.n_kv, s.ne01);
                    r = mr.bits;
                    if (!mr.masked_equal() && r.v != verdict::DIFFERENT) {
                        r.v = verdict::DIFFERENT;
                    }
                    char buf[200];
                    std::snprintf(buf, sizeof(buf),
                                  ",\"neginf_mismatch\":%zu,\"first_neginf_row\":%lld,\"first_neginf_col\":%lld,"
                                  "\"dead_cols_a\":%zu,\"dead_cols_b\":%zu",
                                  mr.n_neginf_mismatch, (long long) mr.first_row, (long long) mr.first_col,
                                  mr.n_dead_cols_a, mr.n_dead_cols_b);
                    extra = buf;
                    break;
                }
            case ST_ATTN:
                r = compare_bits(a.out.data(), b.out.data(), a.out.size() / 4, 4, D);
                break;
            default:
                r = compare_bits(a.out.data(), b.out.data(), a.out.size() / 4, 4, N_OUT);
                break;
        }
        c.rank[p]     = rank_of(r.v);
        c.v[p]        = r.v;
        c.abs_diff[p] = r.max_abs_diff;
        std::printf(
            "K1_JSON {\"shape\":\"%s\",\"stage\":\"%s\",\"pair\":\"%s\",\"verdict\":\"%s\",\"n\":%zu,"
            "\"n_diff\":%zu,\"n_signed_zero\":%zu,\"n_nonfinite\":%zu,\"max_ulp\":%llu,\"max_abs_diff\":%.9g,"
            "\"max_abs_ref\":%.9g,\"hash_a\":\"%016llx\",\"hash_b\":\"%016llx\"",
            s.name, stage_name(stage), pair_name(p), verdict_name(r.v), r.n, r.n_diff, r.n_signed_zero, r.n_nonfinite,
            (unsigned long long) r.max_ulp, r.max_abs_diff, r.max_abs_ref,
            (unsigned long long) fnv64(a.out.data(), a.out.size()),
            (unsigned long long) fnv64(b.out.data(), b.out.size()));
        print_first(r, stage);
        std::printf("%s}\n", extra.c_str());
    }
    return c;
}

static bool run_shape(const executors & ex, const shape & s) {
    set_threads(ex, s.threads);
    const inputs x = make_inputs(s);
    shape_result sr;
    sr.gpu_ran = true;
    stage_cmp     cmp[ST_COUNT];
    stage_outputs out[ST_COUNT];

    // kv writes
    for (int w = 0; w < 2; ++w) {
        const bytes & cache = w ? x.cache_v0 : x.cache_k0;
        const bytes & rows  = w ? x.rows_v : x.rows_k;
        auto          b     = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            ggml_tensor * c  = add_in(ctx, in, cache, GGML_TYPE_F16, (int64_t) H_KV * D, s.n_kv);
            ggml_tensor * r  = add_in(ctx, in, rows, GGML_TYPE_F32, (int64_t) H_KV * D, s.ne01);
            ggml_tensor * ix = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, s.ne01);
            in.push_back({ ix, &x.idxs });
            return ggml_set_rows(ctx, c, r, ix);
        };
        out[w ? ST_KV_V : ST_KV_K] = run_all(ex, b);
        cmp[w ? ST_KV_V : ST_KV_K] = compare_stage(s, w ? ST_KV_V : ST_KV_K, out[w ? ST_KV_V : ST_KV_K], x, nullptr);
    }
    // the cache every later stage reads: the cpu_today write
    const stage_run & kw = out[ST_KV_K].run[EX_CPU_TODAY];
    const stage_run & vw = out[ST_KV_V].run[EX_CPU_TODAY];

    // indexer score
    {
        auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            ggml_tensor * q = add_in(ctx, in, x.iq, GGML_TYPE_F32, IDX_DIM, IDX_H, s.ne01);
            ggml_tensor * k = add_in(ctx, in, x.ipooled, GGML_TYPE_F32, IDX_DIM, 1, x.n_pool);
            ggml_tensor * w = add_in(ctx, in, x.iweights, GGML_TYPE_F32, IDX_H, s.ne01);
            ggml_tensor * m = add_in(ctx, in, x.ipool_mask, GGML_TYPE_F16, x.n_pool, s.ne01);
            return ggml_lightning_indexer(ctx, q, k, w, m);
        };
        out[ST_IDX] = run_all(ex, b);
        cmp[ST_IDX] = compare_stage(s, ST_IDX, out[ST_IDX], x, nullptr);
    }
    const stage_run & sc = out[ST_IDX].run[EX_CPU_TODAY];

    // top_k
    if (sc.ok) {
        auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            ggml_tensor * sct = add_in(ctx, in, sc.out, GGML_TYPE_F32, x.n_pool, s.ne01);
            return ggml_top_k(ctx, sct, x.n_top);
        };
        out[ST_TOPK] = run_all(ex, b);
        cmp[ST_TOPK] = compare_stage(s, ST_TOPK, out[ST_TOPK], x, &sc.out);
    }
    const stage_run & tk = out[ST_TOPK].run[EX_CPU_TODAY];

    // top_k_mask
    if (sc.ok && tk.ok) {
        auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            ggml_tensor * keep = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.n_kv);
            in.push_back({ keep, &x.keep });
            ggml_tensor * top = add_in(ctx, in, tk.out, GGML_TYPE_I32, x.n_top, s.ne01);
            ggml_tensor * scr = add_in(ctx, in, sc.out, GGML_TYPE_F32, x.n_pool, s.ne01);
            ggml_tensor * blk = add_in(ctx, in, x.pool_idxs, GGML_TYPE_I32, KPOOL, x.n_pool);
            ggml_tensor * tl  = add_in(ctx, in, x.tail_idxs, GGML_TYPE_I32, KPOOL - 1, s.ne01);
            return ggml_top_k_mask(ctx, keep, top, scr, blk, tl);
        };
        out[ST_MASK] = run_all(ex, b);
        cmp[ST_MASK] = compare_stage(s, ST_MASK, out[ST_MASK], x, nullptr);
    }
    const stage_run & mk = out[ST_MASK].run[EX_CPU_TODAY];

    // attention, and the masked-column invariance run
    bool inv_gpu = true;
    if (kw.ok && vw.ok && mk.ok) {
        auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            return build_attn(ctx, in, s, x, kw.out, vw.out, mk.out);
        };
        out[ST_ATTN] = run_all(ex, b);
        cmp[ST_ATTN] = compare_stage(s, ST_ATTN, out[ST_ATTN], x, nullptr);

        // columns every row masks get other finite bits
        std::vector<char> dead((size_t) s.n_kv, 1);
        const uint16_t *  m16 = (const uint16_t *) mk.out.data();
        for (int r = 0; r < s.ne01; ++r) {
            for (int c = 0; c < s.n_kv; ++c) {
                if (!f16_is_neginf(m16[(size_t) r * s.n_kv + c])) {
                    dead[(size_t) c] = 0;
                }
            }
        }
        bytes  k2 = kw.out, v2 = vw.out;
        auto   junk   = gen_f16((size_t) H_KV * D, 0x777u);
        size_t n_dead = 0;
        for (int c = 0; c < s.n_kv; ++c) {
            if (dead[(size_t) c]) {
                ++n_dead;
                std::memcpy(k2.data() + (size_t) c * H_KV * D * 2, junk.data(), (size_t) H_KV * D * 2);
                std::memcpy(v2.data() + (size_t) c * H_KV * D * 2, junk.data(), (size_t) H_KV * D * 2);
            }
        }
        auto b2 = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            return build_attn(ctx, in, s, x, k2, v2, mk.out);
        };
        const stage_outputs alt = run_all(ex, b2);
        for (int e = 0; e < EX_COUNT; ++e) {
            const stage_run & a = out[ST_ATTN].run[e];
            const stage_run & c = alt.run[e];
            if (!a.ok || !c.ok) {
                continue;
            }
            const bool same = a.out == c.out;
            std::printf(
                "K1_JSON {\"shape\":\"%s\",\"stage\":\"attn\",\"pair\":\"masked_invariance_%s\",\"verdict\":\"%s\","
                "\"dead_columns\":%zu}\n",
                s.name,
                e == EX_CPU_TODAY ? "cpu_today" :
                e == EX_CPU_REF   ? "cpu_ref" :
                e == EX_GPU       ? "gpu" :
                                    "gpu2",
                same ? "BITEXACT" : "DIFFERENT", n_dead);
            if (!same && (e == EX_GPU || e == EX_GPU2)) {
                inv_gpu = false;
            }
        }
    }
    const stage_run & at = out[ST_ATTN].run[EX_CPU_TODAY];

    // downstream
    if (at.ok) {
        auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
            ggml_tensor * w = add_in(ctx, in, x.wo, GGML_TYPE_F16, (int64_t) H_Q * D, N_OUT);
            ggml_tensor * a = add_in(ctx, in, at.out, GGML_TYPE_F32, (int64_t) H_Q * D, s.ne01);
            return ggml_mul_mat(ctx, w, a);
        };
        out[ST_DOWN] = run_all(ex, b);
        cmp[ST_DOWN] = compare_stage(s, ST_DOWN, out[ST_DOWN], x, nullptr);
    }

    // propagation: the cpu downstream op on the gpu attention output against the cpu one
    int propagated = 0;
    {
        const stage_run & ga = out[ST_ATTN].run[EX_GPU];
        if (at.ok && ga.ok) {
            auto run_down = [&](const bytes & att) {
                auto b = [&](ggml_context * ctx, std::vector<graph_input> & in) {
                    ggml_tensor * w = add_in(ctx, in, x.wo, GGML_TYPE_F16, (int64_t) H_Q * D, N_OUT);
                    ggml_tensor * a = add_in(ctx, in, att, GGML_TYPE_F32, (int64_t) H_Q * D, s.ne01);
                    return ggml_mul_mat(ctx, w, a);
                };
                return run_stage(ex.be[EX_CPU_TODAY], b);
            };
            const stage_run d0 = run_down(at.out), d1 = run_down(ga.out);
            if (d0.ok && d1.ok) {
                const diff_report r = compare_bits(d0.out.data(), d1.out.data(), d0.out.size() / 4, 4, N_OUT);
                propagated          = rank_of(r.v);
                std::printf(
                    "K1_JSON "
                    "{\"shape\":\"%s\",\"stage\":\"downstream\",\"pair\":\"propagated_gpu_attn_through_cpu_mul_mat\","
                    "\"verdict\":\"%s\",\"n_diff\":%zu,\"max_ulp\":%llu}\n",
                    s.name, verdict_name(r.v), r.n_diff, (unsigned long long) r.max_ulp);
            }
        }
    }

    // the verdict line
    for (int st = 0; st < ST_COUNT; ++st) {
        if (!cmp[st].ran[0] || !cmp[st].ran[1] || !cmp[st].ran[3]) {
            sr.gpu_ran = false;
        }
        sr.gpu_cpu[st]  = cmp[st].rank[0];
        sr.gpu_ref[st]  = cmp[st].rank[1];
        sr.gpu_gpu2[st] = cmp[st].rank[3];
    }
    sr.attn_gpu_cpu_abs = cmp[ST_ATTN].abs_diff[0];
    sr.attn_cpu_ref_abs = cmp[ST_ATTN].abs_diff[2];
    for (int st = 0; st < ST_COUNT; ++st) {
        sr.nan_free = sr.nan_free && cmp[st].v[0] != verdict::NONFINITE_MISMATCH;
    }
    sr.inv_gpu_ok    = inv_gpu;
    sr.propagated    = propagated;
    const decision d = decide(sr);
    std::printf(
        "K1_VERDICT {\"shape\":\"%s\",\"n_kv\":%d,\"ne01\":%d,\"first_drift_stage\":\"%s\",\"decision\":\"%s\","
        "\"reason\":\"%s\",\"cpu_today_vs_cpu_ref_first\":\"",
        s.name, s.n_kv, s.ne01, d.first_stage >= 0 ? stage_name(d.first_stage) : "none", d.verdict.c_str(),
        json_escape(d.reason).c_str());
    int first_ref = -1;
    for (int st = 0; st < ST_COUNT && first_ref < 0; ++st) {
        if (cmp[st].ran[2] && cmp[st].rank[2] != 0) {
            first_ref = st;
        }
    }
    std::printf("%s\"}\n", first_ref >= 0 ? stage_name(first_ref) : "none");
    std::fflush(stdout);
    return sr.gpu_ran;
}

static void usage_env() {
    if (!std::getenv("GGML_CPU_FA_F16_ROWS")) {
        setenv("GGML_CPU_FA_F16_ROWS", "1", 1);
    }
    for (const char * n : { "GGML_CPU_FA_F16_ROWS", "LLAMA_KV_ROWS_DISABLE", "ONEAPI_DEVICE_SELECTOR" }) {
        const char * v = std::getenv(n);
        std::printf("env %s=%s\n", n, v ? v : "(unset)");
    }
}

int main(int argc, char ** argv) {
#ifndef K1_NO_SYCL
    // First statement: it may re-exec with the selector set (sycl-selector-fallback.hpp).
    sycl_test_selector_fallback(argv, "level_zero:0");
#endif
    const bool self_test = argc > 1 && std::strcmp(argv[1], "--self-test") == 0;
    const bool cpu_pair  = argc > 1 && std::strcmp(argv[1], "--cpu-pair") == 0;
    if (self_test) {
        return run_self_test();
    }
#ifdef K1_NO_SYCL
    if (!cpu_pair) {
        std::printf("host-only build: use --self-test or --cpu-pair\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
#endif
    setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    usage_env();

    executors ex;
    ex.be[EX_CPU_TODAY] = ggml_backend_cpu_init();
    ex.be[EX_CPU_REF]   = ggml_backend_cpu_init();
    ggml_backend_cpu_set_use_ref(ex.be[EX_CPU_REF], true);
    if (cpu_pair) {
        ex.be[EX_GPU]  = ggml_backend_cpu_init();
        ex.be[EX_GPU2] = ggml_backend_cpu_init();
        ggml_backend_cpu_set_use_ref(ex.be[EX_GPU], true);
        ggml_backend_cpu_set_use_ref(ex.be[EX_GPU2], true);
        std::printf("K1_MODE cpu-pair: gpu executors are cpu reference stand-ins\n");
    }
#ifndef K1_NO_SYCL
    else {
        if (ggml_backend_sycl_get_device_count() <= 0) {
            std::printf("SKIP: no SYCL GPU device available\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        ex.be[EX_GPU]  = ggml_backend_sycl_init(0);
        ex.be[EX_GPU2] = ggml_backend_sycl_init(0);
        if (!ex.be[EX_GPU] || !ex.be[EX_GPU2]) {
            std::printf("SKIP: no SYCL GPU device available\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        std::printf("K1_MODE gpu\n");
    }
#endif
    int n_ran = 0;
    for (const shape & s : SHAPES) {
        n_ran += run_shape(ex, s) ? 1 : 0;
    }
    std::printf("K1_DONE shapes=%zu gpu_complete=%d\n", sizeof(SHAPES) / sizeof(SHAPES[0]), n_ran);
    for (ggml_backend_t b : ex.be) {
        if (b) {
            ggml_backend_free(b);
        }
    }
    return 0;
}

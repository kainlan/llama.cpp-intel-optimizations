// Host-only check of the dense route record (dense-route.hpp, llama.cpp-17wy). today_route below states what the
// backend's readers decided before the record existed, in literal numbers and with the reader each rule comes from
// (ggml-sycl.cpp unless a file is named), and the sweep asks the record the same question over weight type, layout,
// rows, shape and device capability.
#include "dense-route.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            std::printf("FAIL line %d: %s: ", __LINE__, #cond); \
            std::printf(__VA_ARGS__);                           \
            std::printf("\n");                                  \
            if (++g_failures > 20) {                            \
                std::exit(1);                                   \
            }                                                   \
        }                                                       \
    } while (0)

constexpr uint32_t bit(ggml_sycl_dense_route r) {
    return 1u << r;
}

constexpr uint32_t INT4   = bit(GGML_SYCL_DENSE_ROUTE_INT4_ROWS);
constexpr uint32_t PINT8  = bit(GGML_SYCL_DENSE_ROUTE_PROMPT_INT8);
constexpr uint32_t PF16   = bit(GGML_SYCL_DENSE_ROUTE_PROMPT_F16);
constexpr uint32_t WOQ    = bit(GGML_SYCL_DENSE_ROUTE_WOQ_ROWS);
constexpr uint32_t MMVQ   = bit(GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS);
constexpr uint32_t F16ARM = bit(GGML_SYCL_DENSE_ROUTE_F16_ARM);

struct probe_t {
    uint32_t         serves_mask  = 0;
    int64_t          arm_floor    = 1;  // the f16 arm's batch floor, which the backend's probe reads from oneDNN PP
    ggml_layout_mode weight       = GGML_LAYOUT_AOS;
    bool             claim        = true;
    bool             ordinary     = false;
    int              layout_asked = 0;
    int              serves_asked = 0;

    bool serves(ggml_sycl_dense_route r, int64_t rows) {
        ++serves_asked;
        return (serves_mask >> r & 1u) && (r != GGML_SYCL_DENSE_ROUTE_F16_ARM || rows >= arm_floor);
    }

    ggml_layout_mode layout() {
        ++layout_asked;
        return weight;
    }

    bool f16_claim() { return claim; }

    bool ordinary_f16(int64_t rows) { return ordinary && rows > 1; }
};

// A plain dense MUL_MAT of F32 activations by a weight loaded whole on the device, on a recordable-free graph.
static ggml_sycl_dense_route_facts facts_of(ggml_type wtype, int64_t k, int64_t n, int64_t rows, const char * name) {
    ggml_sycl_dense_route_facts f;
    f.wtype             = wtype;
    f.k                 = k;
    f.n                 = n;
    f.rows              = rows;
    f.name              = name;
    f.dense_mul_mat     = true;
    f.plain_2d          = true;
    f.contiguous_weight = true;
    f.dense_operands    = true;
    f.whole_weight      = true;
    f.resident          = true;
    f.default_precision = true;
    f.one_scale         = true;
    f.mmvq_max_rows     = wtype == GGML_TYPE_Q4_0 || wtype == GGML_TYPE_Q4_K ? 15 : 0;
    return f;
}

// Today's choice. The device's and the switches' answers are probe.serves_mask.
static ggml_sycl_dense_route today_route(const ggml_sycl_dense_route_facts & f, const probe_t & p) {
    const bool        f32     = f.atype == GGML_TYPE_F32 && f.dtype == GGML_TYPE_F32;
    const std::string name    = f.name;
    const bool        ffn     = name.find(".ffn_") != std::string::npos;
    const bool        attn    = name.find(".attn_") != std::string::npos;
    const bool        ffn_shp = ffn && ((f.k == 6656 && f.n == 19968) || (f.k == 19968 && f.n == 6656));
    const bool        att_shp = attn && ((f.k == 6656 && (f.n == 4096 || f.n == 256)) || (f.k == 4096 && f.n == 6656));
    auto              may     = [&](uint32_t r) {
        return (p.serves_mask & r) && !(f.off & r);
    };
    // A kernel named by hand (GGML_SYCL_FORCE_KERNEL, GGML_SYCL_FORCE_MMQ) wins over both few-row rules.
    const bool forced = f.kernel_forced;

    // ggml_sycl_q4_int4_claims: Q4_K, 2 to 63 rows, K a multiple of 256, N of 16, one scale, AOS on the device.
    if (may(INT4) && f.wtype == GGML_TYPE_Q4_K && f32 && f.rows >= 2 && f.rows <= 63 && f.k % 256 == 0 &&
        f.n % 16 == 0 && f.dense_mul_mat && f.plain_2d && f.dense_operands && !f.has_scale && f.default_precision &&
        f.one_scale && f.whole_weight && f.resident && p.weight == GGML_LAYOUT_AOS) {
        return GGML_SYCL_DENSE_ROUTE_INT4_ROWS;
    }
    // ggml_sycl_q4_prompt_matmul_ok and ggml_sycl_q4_prompt_onednn_route: Qwen3.8-Flash-Next's FFN and attention
    // shapes at 64 to 512 rows. The 8-bit product is the FFN group's (ggml_sycl_q4_prompt_int8_enabled).
    const bool prompt = f.wtype == GGML_TYPE_Q4_K && f32 && f.rows >= 64 && f.rows <= 512 && f.dense_mul_mat &&
                        f.plain_2d && f.dense_operands && !f.has_scale && f.default_precision;
    if (may(PINT8) && prompt && ffn_shp) {
        return GGML_SYCL_DENSE_ROUTE_PROMPT_INT8;
    }
    if (may(PF16) && prompt && (ffn_shp || att_shp)) {
        return GGML_SYCL_DENSE_ROUTE_PROMPT_F16;
    }
    // zone_q8_0_woq_takes_rows (zone-sizing.hpp).
    if (may(WOQ) && !forced && f.wtype == GGML_TYPE_Q8_0 && f.rows > 1 && f.contiguous_weight && f.whole_weight &&
        f.atype == GGML_TYPE_F32 && f.default_precision && f.dense_mul_mat && !f.recordable_graph) {
        return GGML_SYCL_DENSE_ROUTE_WOQ_ROWS;
    }
    // ggml_sycl_mmvq_takes_rows: 2 to 15 rows of a Q4_0 weight stored SOA or a Q4_K weight stored AOS.
    if (may(MMVQ) && !forced &&
        ((f.wtype == GGML_TYPE_Q4_0 && p.weight == GGML_LAYOUT_SOA) ||
         (f.wtype == GGML_TYPE_Q4_K && p.weight == GGML_LAYOUT_AOS)) &&
        f32 && f.rows >= 2 && f.rows <= f.mmvq_max_rows && f.plain_2d && f.whole_weight && f.dense_mul_mat) {
        return GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS;
    }
    // ggml_sycl_dense_f16_arm_serves_pp: the listed MMQ types (unified-types.hpp).
    const bool f16_type = f.wtype == GGML_TYPE_Q4_1 || f.wtype == GGML_TYPE_Q5_0 || f.wtype == GGML_TYPE_Q5_1 ||
                          f.wtype == GGML_TYPE_Q2_K || f.wtype == GGML_TYPE_Q3_K || f.wtype == GGML_TYPE_Q4_K ||
                          f.wtype == GGML_TYPE_Q5_K || f.wtype == GGML_TYPE_Q6_K;
    if (may(F16ARM) && f16_type && f.default_precision && f.whole_weight && p.claim) {
        return GGML_SYCL_DENSE_ROUTE_F16_ARM;
    }
    return GGML_SYCL_DENSE_ROUTE_ORDINARY;
}

struct shape_t {
    int64_t      k;
    int64_t      n;
    const char * name;
};

static const shape_t shapes[] = {
    { 6656,  19968, "blk.0.ffn_gate.weight"    },
    { 6656,  19968, "blk.0.ffn_up.weight"      },
    { 19968, 6656,  "blk.0.ffn_down.weight"    },
    { 6656,  4096,  "blk.0.attn_q.weight"      },
    { 6656,  256,   "blk.0.attn_k.weight"      },
    { 4096,  6656,  "blk.0.attn_output.weight" },
    { 6656,  19968, "blk.0.attn_q.weight"      }, // FFN sizes under an attention name
    { 4096,  4096,  "blk.0.ffn_up.weight"      },
    { 2560,  10240, "blk.0.ffn_up.weight"      },
    { 2600,  10240, "blk.0.ffn_up.weight"      }, // K not a multiple of 256
    { 4096,  4104,  "blk.0.ffn_down.weight"    }, // N not a multiple of 16
};

static const ggml_type types[] = {
    GGML_TYPE_F32,  GGML_TYPE_F16,  GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4,
};

// What a device and the switches can serve. The host does not decide which card gets which; it walks each.
static const uint32_t capabilities[] = {
    INT4 | PINT8 | PF16 | WOQ | MMVQ | F16ARM,  // everything on (G31 with the int4 and prompt switches)
    INT4 | WOQ | MMVQ | F16ARM,                 // no prompt kernels (G21)
    PF16 | WOQ | MMVQ | F16ARM,                 // the 8-bit prompt FFN and the int4 route off (B70 defaults)
    MMVQ,                                       // a build without the f16 dequant arm, on a device without XMX
    0,
};

static std::string facts_text(const ggml_sycl_dense_route_facts & f, const probe_t & p) {
    char text[256];
    std::snprintf(text, sizeof(text), "type %d k %lld n %lld rows %lld %s layout %d serves 0x%x claim %d off 0x%x",
                  int(f.wtype), (long long) f.k, (long long) f.n, (long long) f.rows, f.name, int(p.weight),
                  p.serves_mask, int(p.claim), f.off);
    return text;
}

static void check_today(ggml_sycl_dense_route_facts f, probe_t p, long & walked) {
    const ggml_sycl_dense_route expected = today_route(f, p);
    const ggml_sycl_dense_route got      = ggml_sycl_dense_route_pick(f, p);
    ++walked;
    CHECK(got == expected, "%s: record says %s, today is %s", facts_text(f, p).c_str(), ggml_sycl_dense_route_name(got),
          ggml_sycl_dense_route_name(expected));
}

static void test_today_over_types_layouts_rows_and_devices() {
    long walked = 0;
    for (const ggml_type type : types) {
        for (const shape_t & s : shapes) {
            for (int rows = 1; rows <= 515; ++rows) {
                for (const uint32_t caps : capabilities) {
                    for (const ggml_layout_mode layout : { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA, GGML_LAYOUT_COALESCED }) {
                        probe_t p;
                        p.serves_mask = caps;
                        p.weight      = layout;
                        check_today(facts_of(type, s.k, s.n, rows, s.name), p, walked);
                    }
                }
            }
        }
    }
    CHECK(walked == 12l * 11 * 515 * 5 * 3, "walked %ld", walked);
}

// Each fact a route needs, taken away one at a time, at rows on both sides of every bound.
static void test_today_with_one_fact_changed() {
    using facts_t = ggml_sycl_dense_route_facts;
    // clang-format off
    void (*changes[])(facts_t &) = {
        [](facts_t & f) { f.atype = GGML_TYPE_F16; },
        [](facts_t & f) { f.dtype = GGML_TYPE_F16; },
        [](facts_t & f) { f.dense_mul_mat = false; },
        [](facts_t & f) { f.plain_2d = false; },
        [](facts_t & f) { f.contiguous_weight = false; },
        [](facts_t & f) { f.dense_operands = false; },
        [](facts_t & f) { f.whole_weight = false; },
        [](facts_t & f) { f.resident = false; },
        [](facts_t & f) { f.default_precision = false; },
        [](facts_t & f) { f.has_scale = true; },
        [](facts_t & f) { f.recordable_graph = true; },
        [](facts_t & f) { f.one_scale = false; },
        [](facts_t & f) { f.kernel_forced = true; },
        [](facts_t & f) { f.mmvq_max_rows = 4; },
        [](facts_t & f) { f.mmvq_max_rows = 100; },
        [](facts_t & f) { f.off = INT4; },
        [](facts_t & f) { f.off = PINT8; },
        [](facts_t & f) { f.off = PF16; },
        [](facts_t & f) { f.off = WOQ; },
        [](facts_t & f) { f.off = MMVQ; },
        [](facts_t & f) { f.off = F16ARM; },
        [](facts_t & f) { f.off = ~0u; },
    };
    // clang-format on
    long walked   = 0;
    for (auto change : changes) {
        for (const ggml_type type : types) {
            for (const shape_t & s : shapes) {
                for (const int rows : { 1, 2, 5, 15, 16, 63, 64, 100, 101, 512, 513 }) {
                    for (const bool claim : { true, false }) {
                        for (const ggml_layout_mode layout : { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA }) {
                            facts_t f = facts_of(type, s.k, s.n, rows, s.name);
                            change(f);
                            probe_t p;
                            p.serves_mask = capabilities[0];
                            p.weight      = layout;
                            p.claim       = claim;
                            check_today(f, p, walked);
                        }
                    }
                }
            }
        }
    }
    CHECK(walked == 22l * 12 * 11 * 11 * 2 * 2, "walked %ld", walked);
}

// The record answers a node the router takes without asking where the weight is or what the device serves.
static void test_questions_wait_for_the_cheap_facts() {
    probe_t p;
    p.serves_mask                         = capabilities[0];
    const ggml_sycl_dense_route_facts f32 = facts_of(GGML_TYPE_F32, 6656, 19968, 16, "blk.0.ffn_up.weight");
    CHECK(ggml_sycl_dense_route_pick(f32, p) == GGML_SYCL_DENSE_ROUTE_ORDINARY, "f32 weight");
    CHECK(p.layout_asked == 0 && p.serves_asked == 0, "layout %d serves %d", p.layout_asked, p.serves_asked);
}

static void test_route_table() {
    struct row_t {
        ggml_sycl_dense_route   route;
        const char *            name;
        bool                    int8;
        bool                    recordable;
        bool                    may_decline;
        ggml_sycl_dense_scratch scratch;
    };

    const row_t rows[] = {
        { GGML_SYCL_DENSE_ROUTE_INT4_ROWS,   "int4-rows",   true,  true,  true,  GGML_SYCL_DENSE_SCRATCH_Q8   },
        { GGML_SYCL_DENSE_ROUTE_PROMPT_INT8, "prompt-int8", true,  false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { GGML_SYCL_DENSE_ROUTE_PROMPT_F16,  "prompt-f16",  false, false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { GGML_SYCL_DENSE_ROUTE_WOQ_ROWS,    "woq-rows",    false, false, false, GGML_SYCL_DENSE_SCRATCH_NONE },
        { GGML_SYCL_DENSE_ROUTE_MMVQ_ROWS,   "mmvq-rows",   true,  true,  false, GGML_SYCL_DENSE_SCRATCH_Q8   },
        { GGML_SYCL_DENSE_ROUTE_F16_ARM,     "f16-arm",     false, false, true,  GGML_SYCL_DENSE_SCRATCH_F16  },
        { GGML_SYCL_DENSE_ROUTE_ORDINARY,    "ordinary",    true,  true,  false, GGML_SYCL_DENSE_SCRATCH_Q8   },
    };
    static_assert(sizeof(rows) / sizeof(rows[0]) == GGML_SYCL_DENSE_ROUTE_COUNT, "one row per route");
    for (const row_t & r : rows) {
        const ggml_sycl_dense_route_info & info = ggml_sycl_dense_route_info_of(r.route);
        CHECK(std::string(info.name) == r.name && info.int8_activations == r.int8 && info.recordable == r.recordable &&
                  info.may_decline == r.may_decline && info.scratch == r.scratch,
              "route %s", r.name);
    }
}

// The rows from which a weight may read the f16 dequant slots, along the routes that may decline.
static void test_f16_from_rows() {
    auto from = [](ggml_type type, const shape_t & s, uint32_t caps, ggml_layout_mode layout, bool claim, bool ordinary,
                   int64_t max_rows = 512, int64_t arm_floor = 1) {
        probe_t p;
        p.serves_mask = caps;
        p.arm_floor   = arm_floor;
        p.weight      = layout;
        p.claim       = claim;
        p.ordinary    = ordinary;
        return ggml_sycl_dense_route_f16_from_rows(facts_of(type, s.k, s.n, 0, s.name), p, max_rows);
    };
    const shape_t & up = shapes[1];
    CHECK(from(GGML_TYPE_Q4_K, up, F16ARM, GGML_LAYOUT_AOS, true, false) == 1, "arm alone");
    CHECK(from(GGML_TYPE_Q4_K, up, MMVQ | F16ARM, GGML_LAYOUT_AOS, true, false) == 1, "one row is not MMVQ's");
    // int4 may decline, so what is behind it counts: MMVQ at 2 to 15 rows, which cannot decline, then the router.
    CHECK(from(GGML_TYPE_Q4_K, up, INT4 | MMVQ, GGML_LAYOUT_AOS, true, true) == 16, "behind int4 and MMVQ");
    CHECK(from(GGML_TYPE_Q4_K, up, INT4, GGML_LAYOUT_AOS, true, true) == 2, "behind int4 alone");
    // Without the f16 arm, the prompt kernels are what reads the slots, from 64 rows.
    CHECK(from(GGML_TYPE_Q4_K, up, PF16 | MMVQ, GGML_LAYOUT_AOS, true, false) == 64, "prompt floor");
    CHECK(from(GGML_TYPE_Q4_K, up, PINT8 | MMVQ, GGML_LAYOUT_AOS, true, false) == 64, "prompt int8 floor");
    // A context whose micro-batch is below a route's floor cannot reach that route.
    CHECK(from(GGML_TYPE_Q4_K, up, PF16 | MMVQ, GGML_LAYOUT_AOS, true, false, 63) == 0, "micro-batch below prompt");
    CHECK(from(GGML_TYPE_Q4_K, up, F16ARM, GGML_LAYOUT_AOS, true, false, 15, 16) == 0, "micro-batch below arm");
    CHECK(from(GGML_TYPE_Q4_K, up, F16ARM, GGML_LAYOUT_AOS, true, false, 16, 16) == 16, "micro-batch at arm");
    // No route reads them: no claim, no prompt shape, and the router's own selection does not either.
    CHECK(from(GGML_TYPE_Q4_K, up, F16ARM, GGML_LAYOUT_AOS, false, false) == 0, "no claim");
    CHECK(from(GGML_TYPE_Q4_0, up, PF16 | PINT8 | F16ARM, GGML_LAYOUT_SOA, true, false) == 0, "Q4_0");
    CHECK(from(GGML_TYPE_Q8_0, up, WOQ, GGML_LAYOUT_AOS, true, true) == 0, "WOQ takes every row from 2");
    // The router's own f16 copy (Q4_0, MXFP4 oneDNN PP) counts.
    CHECK(from(GGML_TYPE_Q4_0, up, 0, GGML_LAYOUT_SOA, false, true) == 2, "ordinary f16");
    CHECK(from(GGML_TYPE_Q4_0, up, MMVQ, GGML_LAYOUT_SOA, false, true) == 16, "MMVQ takes 2 to 15");
}

// A route that may decline when it runs leaves the product to the pick without it, so that pick's scratch is planned
// too. Turning the declining route off is how the next pick is asked.
static void test_scratch_covers_a_decline() {
    long declines = 0;
    for (const ggml_type type : types) {
        for (const shape_t & s : shapes) {
            for (const int rows : { 1, 2, 15, 16, 63, 64, 512, 513 }) {
                for (const uint32_t caps : capabilities) {
                    for (const ggml_layout_mode layout : { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA }) {
                        probe_t p;
                        p.serves_mask                       = caps;
                        p.weight                            = layout;
                        p.ordinary                          = true;
                        ggml_sycl_dense_route_facts f       = facts_of(type, s.k, s.n, rows, s.name);
                        const uint32_t              planned = ggml_sycl_dense_route_scratch_bits(f, p);
                        for (ggml_sycl_dense_route r = ggml_sycl_dense_route_pick(f, p);;) {
                            const ggml_sycl_dense_route_info & info = ggml_sycl_dense_route_info_of(r);
                            const uint32_t need = info.scratch == GGML_SYCL_DENSE_SCRATCH_NONE ? 0 : 1u << info.scratch;
                            CHECK((planned & need) == need, "%s: %s needs 0x%x, planned 0x%x", facts_text(f, p).c_str(),
                                  info.name, need, planned);
                            if (r == GGML_SYCL_DENSE_ROUTE_ORDINARY && rows > 1) {
                                CHECK(planned >> GGML_SYCL_DENSE_SCRATCH_F16 & 1u, "%s: the router's f16",
                                      facts_text(f, p).c_str());
                            }
                            if (!info.may_decline) {
                                break;
                            }
                            ++declines;
                            f.off |= bit(r);
                            r = ggml_sycl_dense_route_pick(f, p);
                        }
                    }
                }
            }
        }
    }
    CHECK(declines > 0, "no route declined");
}

// The plan reserves the f16 dequant slots of a weight when one of the claims holds or a prompt route can serve it.
static void test_planned_f16() {
    for (const shape_t & shape : shapes) {
        for (const ggml_type wtype : types) {
            for (int bits = 0; bits < 16; ++bits) {
                ggml_sycl_dense_planned_weight w;
                w.wtype        = wtype;
                w.k            = shape.k;
                w.n            = shape.n;
                w.name         = shape.name;
                w.plain_2d     = (bits & 1) != 0;
                w.mmq_admitted = (bits & 2) != 0;
                w.f16_claim    = (bits & 4) != 0 && w.plain_2d;
                w.ordinary_f16 = (bits & 8) != 0;
                const bool arm =
                    w.mmq_admitted && w.f16_claim && ggml_sycl::dense_pp_route_prefers_f16_dequant_arm(wtype);
                const bool prompt_shape =
                    ggml_sycl_dense_prompt_shape_of(w.k, w.n, w.name) != GGML_SYCL_DENSE_PROMPT_NONE;
                const bool q4k  = wtype == GGML_TYPE_Q4_K && w.plain_2d && w.mmq_admitted && prompt_shape;
                const bool want = arm || q4k || w.ordinary_f16;
                CHECK((ggml_sycl_dense_planned_f16_from_rows(w, 512, 1) != 0) == want, "%s %lld x %lld bits %d",
                      ggml_type_name(wtype), (long long) w.k, (long long) w.n, bits);
            }
        }
    }

    ggml_sycl_dense_planned_weight w;
    w.wtype        = GGML_TYPE_Q4_K;
    w.k            = 6656;
    w.n            = 19968;
    w.name         = "blk.0.ffn_up.weight";
    w.plain_2d     = true;
    w.mmq_admitted = true;
    w.f16_claim    = true;
    // Rows from the oneDNN PP floor up read the slots, and none of a micro-batch below it does.
    CHECK(ggml_sycl_dense_planned_f16_from_rows(w, 512, 16) == 16, "arm floor");
    CHECK(ggml_sycl_dense_planned_f16_from_rows(w, 8, 16) == 0, "below the floor");
    // With the arm off only the prompt routes are left, and they start at 64 rows.
    w.off = F16ARM;
    CHECK(ggml_sycl_dense_planned_f16_from_rows(w, 512, 16) == 64, "prompt routes");
    CHECK(ggml_sycl_dense_planned_f16_from_rows(w, 32, 16) == 0, "prompt routes, small micro-batch");
    w.off = F16ARM | PF16 | PINT8;
    CHECK(ggml_sycl_dense_planned_f16_from_rows(w, 512, 16) == 0, "every f16 route off");
}

// Whatever the device and the switches answer for a product, the plan of its weight has the slots it may read. A route
// that needs the MMQ admission serves only where the planner was told of it.
static void test_planned_f16_covers_the_products() {
    for (const shape_t & shape : shapes) {
        for (const ggml_type wtype : types) {
            for (uint32_t mask = 0; mask < (1u << GGML_SYCL_DENSE_ROUTE_ORDINARY); ++mask) {
                for (int claim = 0; claim < 2; ++claim) {
                    ggml_sycl_dense_planned_weight w;
                    w.wtype         = wtype;
                    w.k             = shape.k;
                    w.n             = shape.n;
                    w.name          = shape.name;
                    w.plain_2d      = true;
                    w.mmq_admitted  = (mask & (PINT8 | PF16 | F16ARM)) != 0;
                    w.f16_claim     = claim != 0;
                    const bool kept = ggml_sycl_dense_planned_f16_from_rows(w, 512, 1) != 0;
                    probe_t    p;
                    p.serves_mask = mask;
                    p.claim       = w.f16_claim;
                    for (const int64_t rows : { 1, 2, 15, 16, 63, 64, 512 }) {
                        const ggml_sycl_dense_route_facts f    = facts_of(wtype, w.k, w.n, rows, w.name);
                        const uint32_t                    used = ggml_sycl_dense_route_scratch_bits(f, p);
                        CHECK(kept || !(used >> GGML_SYCL_DENSE_SCRATCH_F16 & 1u), "%s mask %u claim %d",
                              facts_text(f, p).c_str(), mask, claim);
                    }
                }
            }
        }
    }
}

static void test_describe() {
    probe_t p;
    p.serves_mask                         = INT4 | PF16 | MMVQ | F16ARM;
    const ggml_sycl_dense_route_facts up  = facts_of(GGML_TYPE_Q4_K, 6656, 19968, 0, "blk.0.ffn_up.weight");
    std::string                       got = ggml_sycl_dense_route_describe(up, p, 2048);
    CHECK(got == "1 f16-arm, 2-63 int4-rows, 64-512 prompt-f16, 513-2048 f16-arm", "%s", got.c_str());
    got = ggml_sycl_dense_route_describe(up, p, 512);
    CHECK(got == "1 f16-arm, 2-63 int4-rows, 64-512 prompt-f16", "%s", got.c_str());
    probe_t mmvq;
    mmvq.serves_mask = MMVQ;
    got              = ggml_sycl_dense_route_describe(up, mmvq, 512);
    CHECK(got == "1 ordinary, 2-15 mmvq-rows, 16-512 ordinary", "%s", got.c_str());
    probe_t none;
    got = ggml_sycl_dense_route_describe(up, none, 1);
    CHECK(got == "1 ordinary", "%s", got.c_str());
}

static void test_parse_off() {
    std::string bad;
    CHECK(ggml_sycl_dense_route_parse_off(nullptr, &bad) == 0 && bad.empty(), "unset");
    CHECK(ggml_sycl_dense_route_parse_off("", &bad) == 0 && bad.empty(), "empty");
    CHECK(ggml_sycl_dense_route_parse_off("int4-rows", &bad) == INT4 && bad.empty(), "one");
    CHECK(ggml_sycl_dense_route_parse_off("prompt-int8,,f16-arm,", &bad) == (PINT8 | F16ARM) && bad.empty(), "list");
    CHECK(ggml_sycl_dense_route_parse_off("mmvq-rows,ordinary,int4", &bad) == MMVQ, "unknown beside known");
    CHECK(bad == "ordinary,int4", "%s", bad.c_str());
}

static void test_planned_max_rows() {
    CHECK(ggml_sycl_dense_planned_max_rows(0) == 512, "an inventory that names no micro-batch");
    CHECK(ggml_sycl_dense_planned_max_rows(128) == 128, "below the default");
    CHECK(ggml_sycl_dense_planned_max_rows(2048) == 2048, "above the default");
}

int main() {
    test_today_over_types_layouts_rows_and_devices();
    test_today_with_one_fact_changed();
    test_questions_wait_for_the_cheap_facts();
    test_route_table();
    test_f16_from_rows();
    test_scratch_covers_a_decline();
    test_planned_f16();
    test_planned_f16_covers_the_products();
    test_describe();
    test_parse_off();
    test_planned_max_rows();
    if (g_failures) {
        return 1;
    }
    std::printf("test-sycl-dense-route: all checks passed\n");
    return 0;
}

// test-kv-room-cost: the KV context room's per-layer cost (kv-room-cost.hpp; llama.cpp-w013, llama.cpp-7fmt) on the
// shapes it was measured on. Host only: no device, no model, no SYCL.
//
// Each arm is one attention layer of a real model at a real context, weighed with the header's own functions and the
// shipped defaults, so a change to a constant, the split mapping, the expert-rate rule or the arithmetic moves a
// verdict or a printed term here. The verdicts the measurements fixed (ticket comments c-ncj4, c-plz8, 2026-10-18):
//   - GPT-OSS 20B on the B50 without -c refuses its room (holding it decoded 9.9 t/s against 23.5 refused);
//   - Qwen3.8 IQ3_XXS on the B70 without -c holds it (12.1 t/s held against 9.9 refused);
//   - both hold at -c 4096, where the room is small;
//   - and both keep those verdicts at the gate's real fill, 128 cells, as at the planner's assumed 50 %.
// Those four constraints admit a split cost s with 175 < s < 1495 us; the window edges are pinned below.
//
// The w013 formula (one 40 GB/s rate, no split term) holds GPT-OSS's default room; a per-type rate without the split
// term refuses GPT-OSS's -c 4096 room. Both fail here.
//
// Qwen3.8's seven routed-expert types were measured as one mix, so the table gives each the mix's 22 GB/s; the mix's
// byte shares are pinned below as the catalog row states them, and a mix with one of them replaced by an unmeasured
// type refuses its default room, naming that type.

#include "kv-room-cost.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace ggml_sycl;

namespace {

int g_cases    = 0;
int g_failures = 0;

// The planning n_ctx every arm's load planned with: the room is the context's KV beyond it.
constexpr uint32_t PLANNER_N_CTX = 512;

// The fill the GPT-OSS and Qwen gates actually reach: a short prompt plus a short answer.
constexpr uint32_t SHORT_FILL_CELLS = 128;

struct model_shape {
    const char * name;
    size_t       kv_bytes_per_cell;  // one attention layer's KV per cell, its indexer key cache included
    bool         has_indexer;
    uint32_t     n_ctx_default;      // the model's default context: n_ctx_train padded to 256
    int          n_experts;
    int          n_expert_used;
    // The device's routed-expert weight bytes by type (from the GGUF tensor infos, biases excluded as
    // infer_tensor_usage excludes them).
    std::vector<std::pair<ggml_type, size_t>> experts;
};

// GPT-OSS 20B MXFP4: 8 KV heads x 64 x f16 x (K + V) per full-attention layer, 4 of 32 experts per token.
const model_shape GPTOSS_20B = {
    "gpt-oss-20b", 2048, false, 131072, 32, 4, { { GGML_TYPE_MXFP4, 10152345600ull } },
};

// GPT-OSS 120B MXFP4: the same attention, 4 of 128 experts per token. Its verdicts are the model's prediction, not
// a measurement. The expert bytes are a placeholder: with one type the rate is that type's, whatever the bytes.
const model_shape GPTOSS_120B = {
    "gpt-oss-120b", 2048, false, 131072, 128, 4, { { GGML_TYPE_MXFP4, 60000000000ull } },
};

// Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS: 2304 bytes per cell per attention layer, an indexer key cache in each, 10 of
// 512 experts per token. The file named IQ3_XXS mixes seven expert types; the bytes are the file's.
const model_shape QWEN38 = {
    "qwen3.8-iq3_xxs",
    2304,
    true,
    262144,
    512,
    10,
    {
      { GGML_TYPE_IQ3_S, 9371648000ull },
      { GGML_TYPE_IQ4_NL, 8493465600ull },
      { GGML_TYPE_Q2_0, 7077888000ull },
      { GGML_TYPE_IQ2_S, 5373952000ull },
      { GGML_TYPE_IQ2_XS, 4849664000ull },
      { GGML_TYPE_IQ2_XXS, 3892838400ull },
      { GGML_TYPE_IQ3_XXS, 3853516800ull },
      },
};

// GPT-OSS 20B's attention with Q8_0 experts, a type the table does not measure.
const model_shape Q8_EXPERTS = {
    "q8_0-experts", 2048, false, 131072, 32, 4, { { GGML_TYPE_Q8_0, 10152345600ull } },
};

// Half MXFP4, half Q8_0 bytes: the harmonic mean of 5.6 and the 40 GB/s fallback.
const model_shape MIXED_EXPERTS = {
    "mxfp4+q8_0-experts",
    2048,
    false,
    131072,
    32,
    4,
    { { GGML_TYPE_MXFP4, 5000000000ull }, { GGML_TYPE_Q8_0, 5000000000ull } },
};

// A dense model: no routed experts, so its room displaces nothing.
const model_shape DENSE = { "dense", 2048, false, 131072, 0, 0, {} };

// Qwen3.8's mix with its iq2_xxs gate/up bytes in q4_K, a type the table does not measure.
const model_shape QWEN38_Q4K = {
    "qwen3.8-with-q4_K",
    2304,
    true,
    262144,
    512,
    10,
    {
      { GGML_TYPE_IQ3_S, 9371648000ull },
      { GGML_TYPE_IQ4_NL, 8493465600ull },
      { GGML_TYPE_Q2_0, 7077888000ull },
      { GGML_TYPE_IQ2_S, 5373952000ull },
      { GGML_TYPE_IQ2_XS, 4849664000ull },
      { GGML_TYPE_Q4_K, 3892838400ull },
      { GGML_TYPE_IQ3_XXS, 3853516800ull },
      },
};

// GPT-OSS 20B's attention with half its expert bytes in iq3_xxs: two measurements in one source field, and two
// rates whose harmonic and arithmetic means decide a room differently.
const model_shape TWO_SOURCES = {
    "mxfp4+iq3_xxs-experts",
    2048,
    false,
    131072,
    32,
    4,
    { { GGML_TYPE_MXFP4, 5000000000ull }, { GGML_TYPE_IQ3_XXS, 5000000000ull } },
};

// ggml_type_name's names for the types the shapes use; the header takes the function, so this test links no ggml.
const char * test_type_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return "q8_0";
        case GGML_TYPE_Q4_K:
            return "q4_K";
        case GGML_TYPE_IQ2_XXS:
            return "iq2_xxs";
        case GGML_TYPE_IQ2_XS:
            return "iq2_xs";
        case GGML_TYPE_IQ3_XXS:
            return "iq3_xxs";
        case GGML_TYPE_IQ4_NL:
            return "iq4_nl";
        case GGML_TYPE_IQ3_S:
            return "iq3_s";
        case GGML_TYPE_IQ2_S:
            return "iq2_s";
        case GGML_TYPE_MXFP4:
            return "mxfp4";
        case GGML_TYPE_Q2_0:
            return "q2_0";
        default:
            return "?";
    }
}

struct arm {
    uint32_t n_ctx_context;
    bool     is_default;  // the caller named no n_ctx
    double   fill_pct        = PLACEMENT_CTX_FILL_PCT_DEFAULT;
    double   host_split_us   = PLACEMENT_HOST_SPLIT_US_DEFAULT;
    double   cpu_expert_gbps = PLACEMENT_CPU_EXPERT_GBPS_DEFAULT;
    bool     cpu_expert_set  = false;  // GGML_SYCL_PLAN_CPU_EXPERT_GBPS was given
};

arm arm_default(const model_shape & m) {
    return { m.n_ctx_default, true };
}

arm arm_explicit(uint32_t n_ctx) {
    return { n_ctx, false };
}

arm arm_short_fill(const model_shape & m) {
    arm a      = arm_default(m);
    a.fill_pct = SHORT_FILL_CELLS * 100.0 / m.n_ctx_default;
    return a;
}

struct weighed {
    kv_room_expert_rate rate;
    kv_room_cost_terms  cost;
    uint32_t            n_splits;
};

// What the planner does for one layer: the device's expert rate, then the layer's A and B.
weighed weigh(const model_shape & m, const arm & a) {
    kv_room_expert_types types;
    for (const auto & e : m.experts) {
        types.add(e.first, e.second);
    }
    weighed w;
    w.rate     = kv_room_expert_rate_for(types, a.cpu_expert_gbps, a.cpu_expert_set, a.is_default);
    w.n_splits = placement_host_attn_splits(m.has_indexer);

    kv_room_cost_inputs in;
    in.host_read_bytes = m.kv_bytes_per_cell * kv_room_filled_cells(a.n_ctx_context, a.fill_pct);
    in.n_host_splits   = w.n_splits;
    in.room_bytes      = m.kv_bytes_per_cell * (a.n_ctx_context - PLANNER_N_CTX);
    in.n_experts       = m.n_experts;
    in.n_expert_used   = m.n_expert_used;
    in.host_attn_gbps  = PLACEMENT_HOST_ATTN_GBPS_DEFAULT;
    in.host_split_us   = a.host_split_us;
    in.cpu_expert_gbps = w.rate.gbps;
    in.priced          = w.rate.priced;
    w.cost             = kv_room_weigh(in);
    return w;
}

bool near(double got, double want, double tol) {
    return std::isfinite(got) && std::fabs(got - want) <= tol;
}

// One arm: its verdict, and A and B to the 0.1 us the room's line prints (a negative want skips that term).
void expect(const char * name, const model_shape & m, const arm & a, bool want_held, double want_a, double want_b) {
    ++g_cases;
    const weighed w  = weigh(m, a);
    const bool    ok = w.cost.held == want_held && (want_a < 0.0 || near(w.cost.host_attn_us, want_a, 0.05)) &&
                    (want_b < 0.0 || near(w.cost.expert_us, want_b, 0.05));
    std::printf(
        "%s %s (%s, n_ctx_context=%u%s, fill %.4g%%, split %.4g us): %s, want %s; A %.1f us/token "
        "(%.1f fill + %u split(s)), want %.1f; B %.1f us/token (cpu-expert %.4g GB/s%s), want %.1f\n",
        ok ? "ok  " : "FAIL", name, m.name, a.n_ctx_context, a.is_default ? " default" : "", a.fill_pct,
        a.host_split_us, w.cost.held ? "held" : "refused", want_held ? "held" : "refused", w.cost.host_attn_us,
        w.cost.fill_us, w.n_splits, want_a, w.cost.expert_us, w.rate.gbps, w.rate.priced ? "" : ", unpriced", want_b);
    g_failures += ok ? 0 : 1;
}

void expect_true(const char * name, bool cond) {
    ++g_cases;
    std::printf("%s %s\n", cond ? "ok  " : "FAIL", name);
    g_failures += cond ? 0 : 1;
}

void expect_text(const char * name, const std::string & got, const char * want) {
    ++g_cases;
    const bool ok = got == want;
    if (ok) {
        std::printf("ok   %s: \"%s\"\n", name, got.c_str());
    } else {
        std::printf("FAIL %s: \"%s\", want \"%s\"\n", name, got.c_str(), want);
    }
    g_failures += ok ? 0 : 1;
}

std::string rate_source(const model_shape & m, const arm & a) {
    return kv_room_rate_source(weigh(m, a).rate, test_type_name);
}

void test_measured_arms() {
    // The four arms at the planner's assumed fill, then the two default arms at the gate's real fill.
    expect("gpt-oss-20b without -c refuses its room", GPTOSS_20B, arm_default(GPTOSS_20B), false, 4723.9, 5968.5);
    expect("gpt-oss-20b at -c 4096 holds its room", GPTOSS_20B, arm_explicit(4096), true, 389.8, 163.8);
    expect("qwen3.8 without -c holds its room", QWEN38, arm_default(QWEN38), true, 10816.3, 535.2);
    expect("qwen3.8 at -c 4096 holds its room", QWEN38, arm_explicit(4096), true, 907.3, 7.3);
    expect("qwen3.8 without -c holds its room at the gate's fill", QWEN38, arm_short_fill(QWEN38), true, 759.8, 535.2);
    expect("gpt-oss-20b without -c refuses its room at the gate's fill", GPTOSS_20B, arm_short_fill(GPTOSS_20B), false,
           258.7, 5968.5);
}

void test_gptoss_120b() {
    // A quarter of the 20B's hit rate: the room is worth its experts at the assumed fill, not at a short one.
    expect("gpt-oss-120b without -c holds its room at fill 50", GPTOSS_120B, arm_default(GPTOSS_120B), true, 4723.9,
           1492.1);
    expect("gpt-oss-120b without -c refuses its room at the gate's fill", GPTOSS_120B, arm_short_fill(GPTOSS_120B),
           false, 258.7, 1492.1);
}

void test_split_window() {
    // The lower edge is Qwen's default room at the gate's fill (s > 175.11), the upper edge GPT-OSS 20B's default room
    // at fill 50 (s < 1494.53).
    arm a           = arm_short_fill(QWEN38);
    a.host_split_us = 174.0;
    expect("qwen3.8 at the gate's fill refuses below the window (s = 174)", QWEN38, a, false, 531.8, 535.2);
    a.host_split_us = 176.0;
    expect("qwen3.8 at the gate's fill holds inside the window (s = 176)", QWEN38, a, true, 537.8, 535.2);
    arm g           = arm_default(GPTOSS_20B);
    g.host_split_us = 1494.0;
    expect("gpt-oss-20b at fill 50 refuses inside the window (s = 1494)", GPTOSS_20B, g, false, 5967.9, 5968.5);
    g.host_split_us = 1496.0;
    expect("gpt-oss-20b at fill 50 holds above the window (s = 1496)", GPTOSS_20B, g, true, 5969.9, 5968.5);
    expect_true("the shipped split cost is inside the window",
                PLACEMENT_HOST_SPLIT_US_DEFAULT > 175.11 && PLACEMENT_HOST_SPLIT_US_DEFAULT < 1494.53);
}

void test_split_mapping() {
    expect_true("a layer with an indexer key cache pays 3 splits", placement_host_attn_splits(true) == 3);
    expect_true("any other layer with its own KV pays 1 split", placement_host_attn_splits(false) == 1);
}

void test_expert_rates() {
    const placement_cpu_expert_rate mxfp4 = placement_cpu_expert_rate_measured(GGML_TYPE_MXFP4);
    expect_true("mxfp4 is measured at 5.6 GB/s", mxfp4.gbps == 5.6);
    expect_text("mxfp4's rate names its measurement", mxfp4.source, "gpt-oss-20b 2026-10-18 (c-ncj4)");
    const ggml_type mix[] = { GGML_TYPE_IQ3_S,  GGML_TYPE_IQ4_NL,  GGML_TYPE_Q2_0,   GGML_TYPE_IQ2_S,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS };
    for (const ggml_type t : mix) {
        const placement_cpu_expert_rate r      = placement_cpu_expert_rate_measured(t);
        const std::string               type   = test_type_name(t);
        const std::string               rate   = type + " is the qwen3.8 mix's 22 GB/s";
        const std::string               source = type + "'s rate names the mix";
        expect_true(rate.c_str(), r.gbps == 22.0);
        expect_text(source.c_str(), r.source != nullptr ? r.source : "", "qwen38-gsq-rco-mix 2026-10-18 (c-plz8)");
    }
    const placement_cpu_expert_rate q8 = placement_cpu_expert_rate_measured(GGML_TYPE_Q8_0);
    expect_true("q8_0 is not measured and names no measurement", q8.gbps == 0.0 && q8.source == nullptr);
    const placement_cpu_expert_rate q4k = placement_cpu_expert_rate_measured(GGML_TYPE_Q4_K);
    expect_true("q4_K is not measured and names no measurement", q4k.gbps == 0.0 && q4k.source == nullptr);

    // The room's line prints each measurement after the types it priced, so an empty one would read "mxfp4 via ". The
    // constexpr check rejects a null or empty source at build time; this reads the table again without it.
    bool every_rate_named = true;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const placement_cpu_expert_rate r = placement_cpu_expert_rate_measured(static_cast<ggml_type>(t));
        every_rate_named = every_rate_named && (r.gbps == 0.0 || (r.source != nullptr && r.source[0] != '\0'));
    }
    expect_true("every measured rate names a non-empty measurement", every_rate_named);

    const weighed gptoss = weigh(GPTOSS_20B, arm_default(GPTOSS_20B));
    expect_true("gpt-oss-20b's experts are read at mxfp4's rate", near(gptoss.rate.gbps, 5.6, 1e-9));
    expect_true("gpt-oss-20b's experts are all measured",
                gptoss.rate.types.unmeasured_mask == 0 && gptoss.rate.types.measured_mask == (1ull << GGML_TYPE_MXFP4));

    const weighed qwen = weigh(QWEN38, arm_default(QWEN38));
    expect_true("qwen3.8's seven expert types are read at the measured 22 GB/s", near(qwen.rate.gbps, 22.0, 1e-9));
    expect_true("qwen3.8's expert types are all measured", qwen.rate.priced && qwen.rate.types.unmeasured_mask == 0);

    // Half the bytes at 5.6 and half at the 40 GB/s fallback: 1 / (0.5 / 5.6 + 0.5 / 40).
    const weighed mixed = weigh(MIXED_EXPERTS, arm_explicit(131072));
    expect_true("a mixed device's rate is the byte-weighted harmonic mean",
                near(mixed.rate.gbps, 1.0 / (0.5 / 5.6 + 0.5 / 40.0), 1e-9));

    // A room the two means decide differently. Half the bytes at 5.6 and half at 22 read at the harmonic mean,
    // 8.93 GB/s, and at a 30 % fill the default room is refused (A 2934.3 < B 3743.85); at the arithmetic mean,
    // 13.8 GB/s, B would be 2422.0 and the room held.
    arm thirty      = arm_default(TWO_SOURCES);
    thirty.fill_pct = 30.0;
    expect("two measured types at their harmonic mean refuse a room their arithmetic mean would hold", TWO_SOURCES,
           thirty, false, 2934.3, 3743.85);

    kv_room_expert_types untyped;
    untyped.add(GGML_TYPE_COUNT, 1000);
    expect_true("an untyped expert tensor counts as unmeasured",
                untyped.unmeasured_bytes == 1000 && untyped.unmeasured_mask.count() == 1 &&
                    untyped.unmeasured_mask[GGML_TYPE_COUNT]);
    untyped.add(GGML_TYPE_PTQ1_0, 100);
    expect_true("a high type ID does not alias untyped or a low type",
                untyped.unmeasured_mask.count() == 2 && untyped.unmeasured_mask[GGML_TYPE_PTQ1_0] &&
                    untyped.unmeasured_mask[GGML_TYPE_COUNT]);
}

void test_qwen_mix() {
    // The mix's byte shares, as the catalog row states them (GGUF tensor infos, biases excluded); the down weights are
    // iq4_nl and q2_0, the gate/up weights the other five.
    const double shares[] = { 21.8, 19.8, 16.5, 12.5, 11.3, 9.1, 9.0 };
    size_t       total    = 0;
    for (const auto & e : QWEN38.experts) {
        total += e.second;
    }
    for (size_t i = 0; i < QWEN38.experts.size(); ++i) {
        const double      share = 100.0 * static_cast<double>(QWEN38.experts[i].second) / static_cast<double>(total);
        const std::string name  = std::string(test_type_name(QWEN38.experts[i].first)) + " is " +
                                 std::to_string(shares[i]).substr(0, 4) + " % of the mix's bytes";
        expect_true(name.c_str(), std::fabs(share - shares[i]) < 0.05);
    }

    // The mix's harmonic mean is its measured rate, and the default room is held: A/B is 20.2 with the splits, 18.8
    // on the fill alone.
    const weighed qwen = weigh(QWEN38, arm_default(QWEN38));
    expect_true("the qwen3.8 mix is read at 22 GB/s", near(qwen.rate.gbps, 22.0, 1e-9));
    expect_true("the qwen3.8 mix holds its default room by A/B 20.2 (18.8 on the fill alone)",
                qwen.cost.held && near(qwen.cost.host_attn_us / qwen.cost.expert_us, 20.21, 0.01) &&
                    near(qwen.cost.fill_us / qwen.cost.expert_us, 18.81, 0.01));

    // One of the seven replaced by an unmeasured type: without -c the room is refused unweighed, and the WARN names
    // that type alone; a named context prices it at the fallback.
    const weighed q4k = weigh(QWEN38_Q4K, arm_default(QWEN38_Q4K));
    expect("without -c the mix with a q4_K tensor refuses its room", QWEN38_Q4K, arm_default(QWEN38_Q4K), false, -1.0,
           -1.0);
    expect_true("without -c the mix with a q4_K tensor is unpriced", !q4k.rate.priced);
    expect_text("the unpriced WARN names q4_K", kv_room_type_names(q4k.rate.types.unmeasured_mask, test_type_name),
                "q4_K");
    expect("at -c 4096 the mix with a q4_K tensor is priced and holds", QWEN38_Q4K, arm_explicit(4096), true, 907.3,
           -1.0);
}

void test_rate_source() {
    // The room line's source field: each measurement after the types it priced, in type order.
    expect_text("gpt-oss-20b's rate source", rate_source(GPTOSS_20B, arm_default(GPTOSS_20B)),
                "mxfp4 via gpt-oss-20b 2026-10-18 (c-ncj4)");
    expect_text("qwen3.8's rate source", rate_source(QWEN38, arm_default(QWEN38)),
                "iq2_xxs/iq2_xs/iq3_xxs/iq4_nl/iq3_s/iq2_s/q2_0 via qwen38-gsq-rco-mix 2026-10-18 (c-plz8)");
    expect_text("two measurements, each after its types", rate_source(TWO_SOURCES, arm_explicit(4096)),
                "iq3_xxs via qwen38-gsq-rco-mix 2026-10-18 (c-plz8); mxfp4 via gpt-oss-20b 2026-10-18 (c-ncj4)");
    expect_text("unmeasured types follow the measured ones", rate_source(QWEN38_Q4K, arm_explicit(4096)),
                "iq2_xs/iq3_xxs/iq4_nl/iq3_s/iq2_s/q2_0 via qwen38-gsq-rco-mix 2026-10-18 (c-plz8); unmeasured q4_K");
    expect_text("only unmeasured types", rate_source(Q8_EXPERTS, arm_explicit(4096)), "unmeasured q8_0");
    arm o            = arm_default(GPTOSS_20B);
    o.cpu_expert_set = true;
    expect_text("the override", rate_source(GPTOSS_20B, o), "override");
    expect_text("no routed experts", rate_source(DENSE, arm_default(DENSE)), "no routed experts");
    kv_room_expert_types untyped;
    untyped.add(GGML_TYPE_COUNT, 1000);
    expect_text("an untyped tensor's name", kv_room_type_names(untyped.unmeasured_mask, test_type_name), "untyped");
}

void test_unmeasured_type_rule() {
    // At the 40 GB/s fallback this room is worth holding (A 4723.9 > B 835.6), so a refusal is the rule's alone.
    const weighed dflt = weigh(Q8_EXPERTS, arm_default(Q8_EXPERTS));
    expect_true("without -c an unmeasured expert type leaves the room unpriced", !dflt.rate.priced);
    expect("without -c an unmeasured expert type refuses the room", Q8_EXPERTS, arm_default(Q8_EXPERTS), false, 4723.9,
           835.6);
    expect("at an explicit -c an unmeasured expert type is priced at the fallback", Q8_EXPERTS, arm_explicit(131072),
           true, 4723.9, 835.6);
    expect("without -c one unmeasured type among measured ones refuses the room", MIXED_EXPERTS,
           arm_default(MIXED_EXPERTS), false, -1.0, -1.0);
}

void test_override() {
    arm q8            = arm_default(Q8_EXPERTS);
    q8.cpu_expert_set = true;
    expect("the override prices an unmeasured type without -c", Q8_EXPERTS, q8, true, 4723.9, 835.6);
    arm g            = arm_default(GPTOSS_20B);
    g.cpu_expert_set = true;
    expect("the override prices a measured type too", GPTOSS_20B, g, true, 4723.9, 835.6);
    expect_true("the override is reported", weigh(GPTOSS_20B, g).rate.overridden);
    expect_true("no override is reported without it", !weigh(GPTOSS_20B, arm_default(GPTOSS_20B)).rate.overridden);
}

void test_dense() {
    arm a      = arm_default(DENSE);
    a.fill_pct = 0.0;
    expect("a dense model holds its room at any fill", DENSE, a, true, 250.0, 0.0);
    expect_true("a dense model's room is priced", weigh(DENSE, a).rate.priced);
}

// ---- llama.cpp-idar: the certified all-fit zero-cost case ---------------------------------------------------------

// One layer of the model at the arm, as hold_kv_context_room weighs it: its inputs, its room and today's price.
kv_room_layer_decision layer_for(const model_shape & m, const arm & a) {
    kv_room_expert_types types;
    for (const auto & e : m.experts) {
        types.add(e.first, e.second);
    }
    const kv_room_expert_rate rate = kv_room_expert_rate_for(types, a.cpu_expert_gbps, a.cpu_expert_set, a.is_default);
    kv_room_layer_decision    d;
    d.in.host_read_bytes = m.kv_bytes_per_cell * kv_room_filled_cells(a.n_ctx_context, a.fill_pct);
    d.in.n_host_splits   = placement_host_attn_splits(m.has_indexer);
    d.in.room_bytes      = m.kv_bytes_per_cell * (a.n_ctx_context - PLANNER_N_CTX);
    d.in.n_experts       = m.n_experts;
    d.in.n_expert_used   = m.n_expert_used;
    d.in.host_attn_gbps  = PLACEMENT_HOST_ATTN_GBPS_DEFAULT;
    d.in.host_split_us   = a.host_split_us;
    d.in.cpu_expert_gbps = rate.gbps;
    d.in.priced          = rate.priced;
    d.extra              = d.in.room_bytes;
    d.cost               = kv_room_weigh(d.in);
    return d;
}

size_t count_held(const std::vector<kv_room_layer_decision> & layers) {
    size_t n = 0;
    for (const auto & l : layers) {
        n += l.cost.held ? 1 : 0;
    }
    return n;
}

// GPT-OSS 20B without -c: today's price refuses each layer's room (A 4723.9 us, B 5968.5 us).
void test_certified_fit() {
    const kv_room_layer_decision base = layer_for(GPTOSS_20B, arm_default(GPTOSS_20B));
    expect_true("today refuses the default room", !base.cost.held && base.cost.expert_us > base.cost.host_attn_us);

    const size_t extra = base.extra;
    const size_t bound = 1000;
    {
        std::vector<kv_room_layer_decision> layers   = { base };
        const size_t                        credited = kv_room_credit_certified(layers, { true, bound }, bound + extra);
        expect_true("a certified fit credits the room", credited == 1);
        expect_true("a certified fit prices B at 0", layers[0].cost.expert_us == 0.0 && layers[0].cost.certified);
        expect_true("a certified fit holds the room (A > 0)", layers[0].cost.held);
        expect_true("a certified fit leaves A as it was", layers[0].cost.host_attn_us == base.cost.host_attn_us);
    }
    {
        std::vector<kv_room_layer_decision> layers = { base };
        const size_t credited = kv_room_credit_certified(layers, { true, bound }, bound + extra - 1);
        expect_true("one byte over keeps today's price", credited == 0 && !layers[0].cost.certified &&
                                                             layers[0].cost.expert_us == base.cost.expert_us &&
                                                             !layers[0].cost.held);
    }
    {
        // 100 budget, an 80-byte pack, a 30-byte room: 110 > 100, so the room is priced as before (c-obkk).
        std::vector<kv_room_layer_decision> layers = { base };
        layers[0].extra                            = 30;
        const size_t credited                      = kv_room_credit_certified(layers, { true, 80 }, 100);
        expect_true("100/80/30 keeps today's price",
                    credited == 0 && !layers[0].cost.held && layers[0].cost.expert_us == base.cost.expert_us);
    }
    {
        // 20 bytes of slack for a 20-byte room: the same arithmetic is a fit, so the boundary is exact.
        std::vector<kv_room_layer_decision> layers = { base };
        layers[0].extra                            = 20;
        expect_true("100/80/20 is a fit", kv_room_credit_certified(layers, { true, 80 }, 100) == 1);
    }
}

void test_shared_slack() {
    const kv_room_layer_decision        base  = layer_for(GPTOSS_20B, arm_default(GPTOSS_20B));
    const size_t                        e     = 1000;
    const size_t                        bound = 5000;
    std::vector<kv_room_layer_decision> layers(3, base);
    for (auto & l : layers) {
        l.extra = e;
    }
    // Room for two and a half: the first two are accepted, the third finds the slack spent.
    size_t credited = kv_room_credit_certified(layers, { true, bound }, bound + 2 * e + e / 2);
    expect_true("shared slack credits two of three rooms",
                credited == 2 && layers[0].cost.certified && layers[1].cost.certified && !layers[2].cost.certified);
    expect_true("the third room keeps today's price", layers[2].cost.expert_us == base.cost.expert_us);

    // A room today's price holds spends slack too, wherever it stands in the order: the held one is last here and
    // still counts before any credit.
    layers.assign(3, base);
    for (auto & l : layers) {
        l.extra = e;
    }
    layers[2].in.host_split_us = 1e6;  // a split cost that makes A beat B: held today
    layers[2].cost             = kv_room_weigh(layers[2].in);
    expect_true("one room is held today", layers[2].cost.held && !layers[2].cost.certified);
    credited = kv_room_credit_certified(layers, { true, bound }, bound + 2 * e);
    expect_true("a room held today consumes the slack once",
                credited == 1 && layers[0].cost.certified && !layers[1].cost.certified);
    expect_true("the room held today keeps its price",
                !layers[2].cost.certified && layers[2].cost.expert_us == base.cost.expert_us);
    expect_true("two rooms are held in all", count_held(layers) == 2);
}

void test_refused_room_consumes_nothing() {
    const kv_room_layer_decision        base  = layer_for(GPTOSS_20B, arm_default(GPTOSS_20B));
    const size_t                        bound = 5000;
    std::vector<kv_room_layer_decision> layers(3, base);
    layers[0].extra       = 10000;  // does not fit
    layers[1].extra       = 400;
    layers[2].extra       = 500;
    const size_t credited = kv_room_credit_certified(layers, { true, bound }, bound + 900);
    expect_true("a room that does not fit is not credited", !layers[0].cost.certified);
    expect_true("it spends nothing: the two small rooms after it fit together",
                credited == 2 && layers[1].cost.certified && layers[2].cost.certified);
}

void test_no_certificate() {
    const kv_room_layer_decision base = layer_for(GPTOSS_20B, arm_default(GPTOSS_20B));
    {
        std::vector<kv_room_layer_decision> layers(2, base);
        expect_true("an unknown term credits nothing",
                    kv_room_credit_certified(layers, { false, 0 }, SIZE_MAX) == 0 && !layers[0].cost.certified &&
                        layers[0].cost.expert_us == base.cost.expert_us && !layers[1].cost.held);
    }
    {
        std::vector<kv_room_layer_decision> layers(1, base);
        layers[0].extra = 1;
        expect_true("a bound of SIZE_MAX with a 1-byte room overflows: no credit",
                    kv_room_credit_certified(layers, { true, SIZE_MAX }, SIZE_MAX) == 0 && !layers[0].cost.held);
        expect_true("a checked add reports the overflow", [] {
            size_t out = 0;
            return !kv_room_checked_add(SIZE_MAX, 1, &out) && kv_room_checked_add(SIZE_MAX - 1, 1, &out) &&
                   out == SIZE_MAX;
        }());
    }
    {
        // The rooms today's price holds already overflow the sum: nothing is credited.
        std::vector<kv_room_layer_decision> layers(3, base);
        layers[0].extra            = SIZE_MAX;
        layers[1].extra            = SIZE_MAX;
        layers[0].in.host_split_us = layers[1].in.host_split_us = 1e6;
        layers[0].cost                                          = kv_room_weigh(layers[0].in);
        layers[1].cost                                          = kv_room_weigh(layers[1].in);
        expect_true("held rooms that overflow credit nothing",
                    kv_room_credit_certified(layers, { true, 0 }, SIZE_MAX) == 0 && !layers[2].cost.held);
    }
    {
        // With no certificate (unknown bound) every measured arm keeps today's verdict and terms.
        struct row {
            const model_shape * m;
            arm                 a;
        };

        const row rows[] = {
            { &GPTOSS_20B,    arm_default(GPTOSS_20B) },
            { &GPTOSS_20B,    arm_explicit(4096)      },
            { &QWEN38,        arm_default(QWEN38)     },
            { &QWEN38,        arm_explicit(4096)      },
            { &Q8_EXPERTS,    arm_default(Q8_EXPERTS) },
            { &DENSE,         arm_default(DENSE)      },
            { &MIXED_EXPERTS, arm_explicit(4096)      },
        };
        bool same = true;
        for (const row & r : rows) {
            std::vector<kv_room_layer_decision> layers = { layer_for(*r.m, r.a) };
            const kv_room_cost_terms            before = layers[0].cost;
            kv_room_credit_certified(layers, { false, 123 }, SIZE_MAX);
            same = same && layers[0].cost.held == before.held && layers[0].cost.expert_us == before.expert_us &&
                   layers[0].cost.host_attn_us == before.host_attn_us && !layers[0].cost.certified;
        }
        expect_true("no certificate: every arm is decided as today", same);
    }
}

void test_certificate_limits() {
    // The unmeasured guard does not move: a default context with an unmeasured expert type is refused unweighed,
    // and no certificate rescues it.
    const kv_room_layer_decision        q8     = layer_for(Q8_EXPERTS, arm_default(Q8_EXPERTS));
    std::vector<kv_room_layer_decision> layers = { q8 };
    expect_true("the unmeasured default room is refused unweighed", !q8.in.priced && !q8.cost.held);
    expect_true("a certificate does not credit an unpriced room",
                kv_room_credit_certified(layers, { true, 0 }, SIZE_MAX) == 0 && !layers[0].cost.held &&
                    !layers[0].cost.certified);

    // A room today's price holds is not touched, and a dense model has nothing to credit.
    const kv_room_layer_decision held    = layer_for(GPTOSS_20B, arm_explicit(4096));
    layers                               = { held, layer_for(DENSE, arm_default(DENSE)) };
    const kv_room_cost_terms held_before = layers[0].cost;
    expect_true("held and dense rooms are not credited",
                kv_room_credit_certified(layers, { true, 0 }, SIZE_MAX) == 0 && layers[0].cost.held &&
                    layers[0].cost.expert_us == held_before.expert_us && !layers[0].cost.certified);

    // The weighing alone never certifies: the flag comes only from the credit.
    expect_true("kv_room_weigh does not certify by itself", !kv_room_weigh(held.in).certified);

    // A credited room still needs A > 0 to be held: with no host cost the zero B does not hold it.
    kv_room_layer_decision free_attn = layer_for(GPTOSS_20B, arm_default(GPTOSS_20B));
    free_attn.in.host_split_us       = 0.0;
    free_attn.in.host_read_bytes     = 0;
    free_attn.cost                   = kv_room_weigh(free_attn.in);
    layers                           = { free_attn };
    expect_true("a zero A is still refused after the credit",
                kv_room_credit_certified(layers, { true, 0 }, SIZE_MAX) == 0 && !layers[0].cost.held);
}

// ---- llama.cpp-llci: Qwen4's whole-triplet loss for shallow fills ---------------------------------------------------

// Qwen4-35B-A3B Q8_0 on the B70: ten attention layers, K 1024 + V 1024 + indexer 512 B per cell, 8 of 256 experts per
// token, one routed triplet 3,342,336 B, 10,240 of them, 6,604 on the device (qwen4-b70-roofline.md).
constexpr size_t   Q4_TRIPLET         = 3342336;
constexpr size_t   Q4_DEVICE_TRIPLETS = 6604;
constexpr uint32_t Q4_CAPACITY        = 1048576;
const model_shape  QWEN4              = {
    "qwen4-q8_0", 2560, true, Q4_CAPACITY, 256, 8, { { GGML_TYPE_Q8_0, 10240 * Q4_TRIPLET } },
};
const kv_room_device_geometry Q4_GEOMETRY = { Q4_CAPACITY, 256, 1024, 1024, 512, 256 };

size_t q4_triplets_lost(uint32_t fill, uint32_t write, size_t layers, size_t slack, size_t scratch = 0) {
    return kv_room_triplets_lost(layers * kv_room_device_layer_bytes(Q4_GEOMETRY, fill, write, scratch), slack,
                                 Q4_TRIPLET);
}

void test_qwen4_unmeasured_q8() {
    // Q8_0 has no measured rate: the default room is refused unweighed, and a named context prices it at the fallback.
    expect("qwen4 without -c refuses its room on the unmeasured q8_0 rate", QWEN4, arm_default(QWEN4), false, -1.0,
           -1.0);
    expect_true(
        "qwen4 without -c is unpriced and names q8_0",
        !weigh(QWEN4, arm_default(QWEN4)).rate.priced &&
            kv_room_type_names(weigh(QWEN4, arm_default(QWEN4)).rate.types.unmeasured_mask, test_type_name) == "q8_0");
    expect_true("qwen4 at a named context reads q8_0 at the fallback",
                near(weigh(QWEN4, arm_explicit(131072)).rate.gbps, PLACEMENT_CPU_EXPERT_GBPS_DEFAULT, 1e-9));
    arm o             = arm_default(QWEN4);
    o.cpu_expert_set  = true;
    o.cpu_expert_gbps = 12.0;
    expect_true("the override prices q8_0 without -c at the override",
                weigh(QWEN4, o).rate.priced && near(weigh(QWEN4, o).rate.gbps, 12.0, 1e-9));

    // Sparse type sets: a measured type, q8_0, a high ID and an untyped tensor together. Each lands on its own bit.
    kv_room_expert_types t;
    t.add(GGML_TYPE_MXFP4, 1000);
    t.add(GGML_TYPE_Q8_0, 1000);
    t.add(GGML_TYPE_PTQ1_0, 1000);
    t.add(static_cast<ggml_type>(-1), 1000);
    expect_true("a sparse type set keeps one bit per type and counts the unmeasured bytes",
                t.measured_mask.count() == 1 && t.measured_mask[GGML_TYPE_MXFP4] && t.unmeasured_mask.count() == 3 &&
                    t.unmeasured_mask[GGML_TYPE_Q8_0] && t.unmeasured_mask[GGML_TYPE_PTQ1_0] &&
                    t.unmeasured_mask[GGML_TYPE_COUNT] && t.unmeasured_bytes == 3000 && t.bytes == 4000);
    // Mixed measured and unmeasured, with a named context: 1000 B at 5.6 and 3000 B at the 40 GB/s fallback.
    const kv_room_expert_rate r = kv_room_expert_rate_for(t, PLACEMENT_CPU_EXPERT_GBPS_DEFAULT, false, false);
    expect_true("a mixed set is read at the byte-weighted harmonic mean",
                r.priced && near(r.gbps, 4000.0 / (1000.0 / 5.6 + 3000.0 / 40.0), 1e-9));
    expect_true("a mixed set with an unmeasured type is unpriced without -c",
                !kv_room_expert_rate_for(t, PLACEMENT_CPU_EXPERT_GBPS_DEFAULT, false, true).priced);
}

void test_qwen4_triplet_loss() {
    const size_t mib   = 1048576;
    const size_t slack = 85900 * mib / 1000;  // the placement log's 85.9 MiB of KV headroom
    // Raw 2,560 B per cell hides pitch and the next write set: 1,792 cells + a decode write pad to 2,048 cells.
    expect_true("one layer at fill 1792 with one decode write is 2048 padded cells of K, V and indexer",
                kv_room_device_layer_bytes(Q4_GEOMETRY, 1792, 1, 0) == 2048 * 2560);
    expect_true("one layer at fill 1792 with the next 512-cell batch is 2304 padded cells",
                kv_room_device_layer_bytes(Q4_GEOMETRY, 1792, 512, 0) == 2304 * 2560);
    expect_true(
        "a padded read never covers more than the capacity",
        kv_room_device_layer_bytes(Q4_GEOMETRY, Q4_CAPACITY, 512, 0) == static_cast<size_t>(Q4_CAPACITY) * 2560);
    expect_true("scratch rounds up to the grain",
                kv_room_device_layer_bytes(Q4_GEOMETRY, 256, 0, 1) == 256 * 2560 + 256);

    const uint32_t fills[]       = { 512, 1024, 1536, 1792 };
    bool           free_in_slack = true;
    for (const uint32_t f : fills) {
        for (const size_t layers : { 1, 2, 5, 10 }) {
            free_in_slack = free_in_slack && q4_triplets_lost(f, 512, layers, slack) == 0;
        }
    }
    expect_true("with the 85.9 MiB headroom no shallow fill of 1 to 10 layers displaces a triplet", free_in_slack);
    // Without any slack the whole-triplet round-up is the loss: 10 layers x 2304 cells x 2560 B = 56.25 MiB.
    expect_true("without slack ten layers at 1792 (+512) lose 18 whole triplets",
                q4_triplets_lost(1792, 512, 10, 0) == 18);
    expect_true("without slack one layer at 512 loses 1 triplet, not a fraction",
                q4_triplets_lost(512, 512, 1, 0) == 1);
    expect_true("1.2 MiB of slack does not save a whole triplet at ten layers",
                q4_triplets_lost(1792, 512, 10, 1258291) == 18);
    expect_true("a decode write set pads to fewer cells than a prefill batch: 16 triplets",
                q4_triplets_lost(1792, 1, 10, 0) == 16);
    expect_true("a graph reserve of 64 MiB per layer raises the loss to 219 triplets",
                q4_triplets_lost(1792, 512, 10, 1258291, 64 * mib) == 219);
    expect_true("full capacity on ten layers loses more triplets than the device holds",
                q4_triplets_lost(Q4_CAPACITY, 1, 10, 1258291) > Q4_DEVICE_TRIPLETS);
    expect_true("triplet loss is 0 for a zero-byte triplet guard", kv_room_triplets_lost(100, 0, 0) == 0);

    // Break-even against the A2 ceilings, all ten layers (641.0 ms prompt over 4 batches at p 0.6544; 2,119.3 ms
    // decode over 127 tokens at p 8/256). The numbers are what the script prints for slack 0, fill 1792, 10 layers.
    const double p_prompt = (6723 + 6955 + 7342 + 5784) / 4.0 / 10240.0;
    const double be_p     = kv_room_break_even_gbps(18, Q4_TRIPLET, p_prompt, 4, 641.0);
    const double be_d     = kv_room_break_even_gbps(16, Q4_TRIPLET, 8.0 / 256.0, 127, 2119.3);
    expect_true("prompt break-even for 18 lost triplets is 0.246 GB/s", near(be_p, 0.246, 0.001));
    expect_true("decode break-even for 16 lost triplets is 0.100 GB/s", near(be_d, 0.100, 0.001));
    expect_true("no loss needs no rate", kv_room_break_even_gbps(0, Q4_TRIPLET, 1.0, 1.0, 0.0) == 0.0);
    expect_true("a loss with no gain never breaks even",
                std::isinf(kv_room_break_even_gbps(1, Q4_TRIPLET, 1.0, 1.0, 0.0)));
}

void test_rate_evidence_rejected() {
    kv_room_rate_evidence good;
    good.n_workers         = 16;
    good.copies_expected   = 12;
    good.copies_done       = 12;
    good.completed_wall_ms = 20.0;
    good.p_hit             = 0.03125;
    good.displaced_bytes   = 16 * Q4_TRIPLET;
    expect_true("complete evidence is accepted",
                kv_room_rate_evidence_check(good) == kv_room_evidence_verdict::ACCEPTED);
    expect_true("accepted evidence implies displaced bytes x p_hit over the wall",
                near(kv_room_rate_evidence_gbps(good), 16.0 * Q4_TRIPLET * 0.03125 / 20.0e6, 1e-12));

    kv_room_rate_evidence e = good;
    e.n_workers             = 0;
    expect_true(
        "evidence with no worker count is rejected",
        kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::NO_WORKERS && kv_room_rate_evidence_gbps(e) == 0.0);
    e             = good;
    e.copies_done = 11;
    expect_true("evidence with a copy missing is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::INCOMPLETE_COPIES &&
                    kv_room_rate_evidence_gbps(e) == 0.0);
    e.copies_done = 13;
    expect_true("evidence with more copies than expected is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::INCOMPLETE_COPIES);
    e.copies_expected = 0;
    e.copies_done     = 0;
    expect_true("evidence that counts no copies is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::NO_COPIES);
    e                   = good;
    e.completed_wall_ms = std::nan("");
    expect_true("evidence with a NaN wall is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::NO_WALL);
    e.completed_wall_ms = 0.0;
    expect_true("evidence with a zero wall is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::NO_WALL);
    e       = good;
    e.p_hit = 0.0;
    expect_true("evidence with no hit probability is rejected",
                kv_room_rate_evidence_check(e) == kv_room_evidence_verdict::BAD_HIT_RATE);
    // Rejected evidence reaches no rate: the table still holds nothing for q8_0.
    expect_true("rejected evidence leaves q8_0 unmeasured",
                placement_cpu_expert_rate_measured(GGML_TYPE_Q8_0).gbps == 0.0);
}

}  // namespace

int main() {
    test_measured_arms();
    test_gptoss_120b();
    test_split_window();
    test_split_mapping();
    test_expert_rates();
    test_qwen_mix();
    test_rate_source();
    test_unmeasured_type_rule();
    test_override();
    test_dense();
    test_certified_fit();
    test_shared_slack();
    test_refused_room_consumes_nothing();
    test_no_certificate();
    test_certificate_limits();
    test_qwen4_unmeasured_q8();
    test_qwen4_triplet_loss();
    test_rate_evidence_rejected();
    std::printf("test-kv-room-cost: %d case(s), %d failure(s)\n", g_cases, g_failures);
    return g_failures == 0 ? 0 : 1;
}

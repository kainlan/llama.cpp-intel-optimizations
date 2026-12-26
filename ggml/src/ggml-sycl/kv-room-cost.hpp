#pragma once

// The KV context room's cost (llama.cpp-w013, llama.cpp-7fmt) as plain values: hold_kv_context_room
// (unified-cache.cpp) weighs every layer's room with these, and test-kv-room-cost reaches them with no device. This
// header must stay free of SYCL and unified-cache includes; unified-cache.hpp includes it.

#include "ggml.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ggml_sycl {

// The defaults of the room's four cost parameters (placement_kv_info::ctx_fill_pct, host_attn_gbps, cpu_expert_gbps
// and host_split_us). docs/backend/sycl-env-vars.md gives the measurement behind each one and the variable that
// overrides it.
constexpr double PLACEMENT_CTX_FILL_PCT_DEFAULT    = 50.0;   // percent of the requested context expected to be filled
constexpr double PLACEMENT_HOST_ATTN_GBPS_DEFAULT  = 30.0;   // GB/s at which the CPU reads a host layer's KV
constexpr double PLACEMENT_CPU_EXPERT_GBPS_DEFAULT = 40.0;   // GB/s for a routed-expert type with no measured rate
constexpr double PLACEMENT_HOST_SPLIT_US_DEFAULT   = 250.0;  // us per CPU split a host layer adds to a decode token

// llama.cpp-7fmt: one measured CPU expert rate and the measurement it came from, which the room's line prints after
// the types it priced. A later measurement replaces both together.
struct placement_cpu_expert_rate {
    double       gbps;    // 0 = not measured
    const char * source;  // the measurement: model or mix, date, ticket comment; nullptr when not measured
};

// llama.cpp-7fmt: the effective rate, in GB/s, at which a decode token reads a host-resident routed expert of `type`:
// the room's bytes times p_hit over the decode time the displaced experts added, measured end to end (ms per token
// with the room held minus a control with the same experts on the device; ticket comments c-ncj4, c-plz8). It is not
// the CPU kernel's throughput: it folds in the device waiting on the CPU leg. The catalog row of
// GGML_SYCL_PLAN_CPU_EXPERT_GBPS records each entry's host, driver, date, load and thread count.
constexpr placement_cpu_expert_rate placement_cpu_expert_rate_measured(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4:
            return { 5.6, "gpt-oss-20b 2026-10-18 (c-ncj4)" };
        // Qwen3.8-Flash-Next GSQ-RCO's seven routed-expert types, measured on the B70 as one mix: its byte-weighted
        // harmonic mean is the measured rate, so each type gets the mix's rate. Another mix of them reads a rate no
        // measurement validated until per-type rates replace these entries (llama.cpp-073y).
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q2_0:
            return { 22.0, "qwen38-gsq-rco-mix 2026-10-18 (c-plz8)" };
        default:
            return { 0.0, nullptr };
    }
}

// llama.cpp-7fmt: the CPU splits a decode token pays for a layer whose KV the runtime demoted to the host, each a
// device drain plus synchronous scheduler copies. A layer with an indexer key cache runs SET_ROWS x3, TOP_K,
// FLASH_ATTN and a GET_ROWS on the CPU, interleaved with device ops: 3 splits (scheduler census: 36 CPU splits for
// Qwen3.8's 12 demoted attention layers). Any other layer with KV of its own runs its KV writes and FLASH_ATTN as one
// CPU run: 1 split (GPT-OSS 20B: 12 for 12 demoted layers).
constexpr uint32_t placement_host_attn_splits(bool has_indexer) {
    return has_indexer ? 3 : 1;
}

// Every rate the table holds is 0 (not measured) with no source, or finite and positive with the measurement it came
// from, since each divides and the room's line names it; a NaN, an inf or an unnamed entry fails the build. An empty
// source is as unnamed as a null one: the line would print "mxfp4 via " (llama.cpp-7fmt).
constexpr bool placement_cpu_expert_rates_valid() {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const placement_cpu_expert_rate r       = placement_cpu_expert_rate_measured(static_cast<ggml_type>(t));
        const bool                      unnamed = r.source == nullptr || r.source[0] == '\0';
        if (unnamed ? r.gbps != 0.0 : !(r.gbps > 0.0 && r.gbps <= std::numeric_limits<double>::max())) {
            return false;
        }
    }
    return true;
}

static_assert(placement_cpu_expert_rates_valid(),
              "a measured CPU expert rate must be finite and positive and name its measurement");
static_assert(PLACEMENT_HOST_SPLIT_US_DEFAULT > 0.0 && PLACEMENT_CPU_EXPERT_GBPS_DEFAULT > 0.0 &&
                  PLACEMENT_HOST_ATTN_GBPS_DEFAULT > 0.0,
              "the room's default costs must be positive");

// Type IDs are sparse (PTQ1_0 is 143). Keep a distinct final bit for an unknown type.
using kv_room_type_mask = std::bitset<GGML_TYPE_COUNT + 1>;

// llama.cpp-7fmt: the routed-expert weights a device's room would push to the host, by type. B's CPU rate is their
// byte-weighted harmonic mean. GGML_TYPE_COUNT stands for a tensor whose type is not known.
struct kv_room_expert_types {
    size_t   bytes            = 0;    // every routed-expert byte
    size_t   unmeasured_bytes = 0;    // the bytes of the types with no measured rate
    double   measured_us      = 0.0;  // the measured types' bytes, each over its rate, in microseconds
    kv_room_type_mask measured_mask{};      // bit t: type t is present and has a measured rate
    kv_room_type_mask unmeasured_mask{};    // bit t: type t (GGML_TYPE_COUNT: untyped) is present and has none

    void add(ggml_type type, size_t n_bytes) {
        const bool   typed = type >= 0 && type < GGML_TYPE_COUNT;
        const double gbps  = typed ? placement_cpu_expert_rate_measured(type).gbps : 0.0;
        const int    bit   = typed ? static_cast<int>(type) : static_cast<int>(GGML_TYPE_COUNT);
        bytes += n_bytes;
        if (gbps > 0.0) {
            measured_us += static_cast<double>(n_bytes) / (gbps * 1e3);
            measured_mask.set(bit);
        } else {
            unmeasured_bytes += n_bytes;
            unmeasured_mask.set(bit);
        }
    }
};

// llama.cpp-7fmt: the rate B is read at, and whether the room is weighed at all.
struct kv_room_expert_rate {
    double               gbps       = 0.0;    // what B divides by
    bool                 priced     = true;   // false: every layer's room is refused without being weighed
    bool                 overridden = false;  // the cpu-expert override priced every type
    kv_room_expert_types types;
};

// llama.cpp-7fmt: B's rate for a device's routed experts. The cpu-expert override, when set, prices every type. Without
// it the rate is the byte-weighted harmonic mean of the measured rates, a type with none counting at cpu_expert_gbps
// (the fallback) for a context the caller named, as before. For the model's default context (the caller named no
// n_ctx) a type with no measured rate is not priced at the fallback: the room is refused for every layer, which is
// the placement a load with no requested context makes. That is the only way n_ctx_context_is_default reaches the
// decision, and it can only refuse. A device with no routed experts keeps the fallback, which a dense model never
// reads.
static inline kv_room_expert_rate kv_room_expert_rate_for(const kv_room_expert_types & types,
                                                          double                       cpu_expert_gbps,
                                                          bool                         cpu_expert_gbps_set,
                                                          bool                         n_ctx_context_is_default) {
    kv_room_expert_rate rate;
    rate.types      = types;
    rate.gbps       = cpu_expert_gbps;
    rate.overridden = cpu_expert_gbps_set;
    if (cpu_expert_gbps_set || types.bytes == 0) {
        return rate;
    }
    if (types.unmeasured_mask.any() && n_ctx_context_is_default) {
        rate.priced = false;
        return rate;
    }
    const double read_us = types.measured_us + static_cast<double>(types.unmeasured_bytes) / (cpu_expert_gbps * 1e3);
    rate.gbps            = static_cast<double>(types.bytes) / (read_us * 1e3);
    return rate;
}

// llama.cpp-7fmt: a ggml type's name; ggml_type_name in the planner. This header calls nothing in ggml-base, so
// test-kv-room-cost links nothing.
typedef const char * (*kv_room_type_name_fn)(ggml_type type);

// The types a mask of kv_room_expert_types names, joined with "/"; GGML_TYPE_COUNT is "untyped". The unpriced room's
// WARN names the unmeasured types with it.
static inline std::string kv_room_type_names(const kv_room_type_mask & mask, kv_room_type_name_fn type_name) {
    std::string names;
    for (int t = 0; t <= GGML_TYPE_COUNT; ++t) {
        if (!mask[t]) {
            continue;
        }
        names += names.empty() ? "" : "/";
        names += t == GGML_TYPE_COUNT ? "untyped" : type_name(static_cast<ggml_type>(t));
    }
    return names;
}

// llama.cpp-7fmt: where B's rate came from, for the room's line: "override" when the cpu-expert override priced every
// type; otherwise each measurement after the types it priced, in type order ("iq2_xxs/iq3_xxs via qwen38-gsq-rco-mix
// 2026-10-18 (c-plz8)"), then, after "unmeasured", the types read at the fallback rate. Every measured type names its
// measurement (placement_cpu_expert_rates_valid).
static inline std::string kv_room_rate_source(const kv_room_expert_rate & rate, kv_room_type_name_fn type_name) {
    if (rate.overridden) {
        return "override";
    }
    if (rate.types.bytes == 0) {
        return "no routed experts";
    }
    std::string source;
    auto        left = rate.types.measured_mask;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (!left[t]) {
            continue;
        }
        const char * from = placement_cpu_expert_rate_measured(static_cast<ggml_type>(t)).source;
        kv_room_type_mask same{};  // the types left that the same measurement priced, t among them
        for (int u = t; u < GGML_TYPE_COUNT; ++u) {
            const char * other = placement_cpu_expert_rate_measured(static_cast<ggml_type>(u)).source;
            if (left[u] && std::strcmp(other, from) == 0) {
                same.set(u);
            }
        }
        left &= ~same;
        source += source.empty() ? "" : "; ";
        source += kv_room_type_names(same, type_name) + " via " + from;
    }
    if (rate.types.unmeasured_mask.any()) {
        source += source.empty() ? "unmeasured " : "; unmeasured ";
        source += kv_room_type_names(rate.types.unmeasured_mask, type_name);
    }
    return source;
}

// llama.cpp-w013: the cells a host layer's attention is expected to read per decode token, F = n_ctx_context x
// ctx_fill_pct / 100, the percent clamped to [0, 100].
static inline uint32_t kv_room_filled_cells(uint32_t n_ctx_context, double ctx_fill_pct) {
    return static_cast<uint32_t>(static_cast<double>(n_ctx_context) * std::clamp(ctx_fill_pct, 0.0, 100.0) / 100.0);
}

// llama.cpp-w013, llama.cpp-7fmt: one layer's room, per decode token. The caller has checked both rates finite and
// positive and the split cost finite and not negative.
struct kv_room_cost_inputs {
    size_t   host_read_bytes = 0;  // the layer's KV at the expected fill: what the host reads per token
    uint32_t n_host_splits   = 0;  // the CPU splits a token pays with the layer's KV on the host
    size_t   room_bytes      = 0;  // the layer's room: the routed-expert bytes it displaces
    int      n_experts       = 0;  // routed experts per layer; 0 for a dense model
    int      n_expert_used   = 0;  // of those, the ones a token uses
    double   host_attn_gbps  = 0.0;
    double   host_split_us   = 0.0;
    double   cpu_expert_gbps = 0.0;   // kv_room_expert_rate::gbps
    bool     priced          = true;  // kv_room_expert_rate::priced
    // llama.cpp-idar: the room is certified to displace no expert (kv_room_credit_certified), so B is 0. Never set by
    // the weighing itself.
    bool     zero_displacement = false;
};

struct kv_room_cost_terms {
    double fill_us      = 0.0;  // A's read of the layer's KV at the expected fill
    double host_attn_us = 0.0;  // A: fill_us plus the splits, each host_split_us
    double expert_us    = 0.0;  // B. It counts every room byte as a displaced expert byte, unless the room is
                                // certified to displace none (kv_room_credit_certified), when it is 0.
    bool   held         = false;
    bool   certified    = false;  // B was priced 0 by the certificate (llama.cpp-idar)
};

// One layer's room, weighed per decode token:
//   A = the host reads the layer's KV at the expected fill at host_attn_gbps, and the token pays the layer's CPU
//       splits, each host_split_us (llama.cpp-7fmt);
//   B = the room displaces as many bytes of routed experts, and a token reads each with probability
//       n_expert_used / n_expert, at the experts' CPU rate (kv_room_expert_rate_for). Uniform: first-fit displaces
//       the least popular triplets, so this is an upper bound on their hit rate.
// Held iff A > B, or always for a dense model, which displaces no expert; never for a room that is not priced. GB/s
// is 1e3 bytes per microsecond.
static inline kv_room_cost_terms kv_room_weigh(const kv_room_cost_inputs & in) {
    const bool   moe   = in.n_experts > 0 && in.n_expert_used > 0;
    const double p_hit = moe ? std::min(1.0, static_cast<double>(in.n_expert_used) / in.n_experts) : 0.0;

    kv_room_cost_terms cost;
    cost.fill_us      = static_cast<double>(in.host_read_bytes) / (in.host_attn_gbps * 1e3);
    cost.host_attn_us = cost.fill_us + static_cast<double>(in.n_host_splits) * in.host_split_us;
    cost.expert_us =
        in.zero_displacement ? 0.0 : static_cast<double>(in.room_bytes) * p_hit / (in.cpu_expert_gbps * 1e3);
    cost.certified    = in.zero_displacement;
    cost.held         = !moe || (in.priced && cost.host_attn_us > cost.expert_us);
    return cost;
}

// llama.cpp-idar: the certified all-fit zero-cost case. B prices every room byte as a displaced expert byte, which
// is wrong when the device has slack and nothing is displaced. It is priced 0 only when that is CERTAIN: an upper bound
// on everything the later pack can charge (the final layouts and slot recharges, the PP alternate charges, the
// micro-batch hold; the window ring's hold is 0 once every expert fits, since a ring is sized over host experts) plus
// every accepted room fits the budget, so the first-fit pack places every expert whatever the rooms. That is the
// whole certificate: a room that fits only in part is priced as before (no partial-slack pricing: 100 budget, an
// 80-byte group, a 30-byte room displaces the group). A term with no bound, or a sum that overflows, gives no credit.
struct kv_room_pack_bound {
    bool   known = false;  // false: some term has no sound upper bound, so no room is credited
    size_t bytes = 0;      // the upper bound
};

static inline bool kv_room_checked_add(size_t a, size_t b, size_t * out) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    *out = a + b;
    return true;
}

// True iff bound + accepted + extra <= budget, every sum checked: `accepted` is the rooms already accepted, `extra`
// the room asked for.
static inline bool kv_room_certified_fit(const kv_room_pack_bound & bound,
                                         size_t                     accepted,
                                         size_t                     extra,
                                         size_t                     budget) {
    size_t sum = 0;
    return bound.known && kv_room_checked_add(bound.bytes, accepted, &sum) && kv_room_checked_add(sum, extra, &sum) &&
           sum <= budget;
}

// One layer's room as the planner weighed it, in the runtime's demotion order.
struct kv_room_layer_decision {
    size_t              extra = 0;  // the layer's room in bytes
    kv_room_cost_inputs in;
    kv_room_cost_terms  cost;       // today's price; replaced by the certified one when credited
};

// Credits the layers today's price refuses and the certificate covers, in order, and returns how many. Slack is spent
// once and by accepted rooms only: the rooms today's price holds count first, whatever their place in the order (a
// later one must not break an earlier credit), then each refused room in order is credited iff the bound and every
// accepted room, itself included, fit `budget`. A refused room consumes nothing. A room that is not priced (the
// unmeasured guard), or a dense model's, is never credited: those decisions do not move. With no known bound nothing
// changes.
static inline size_t kv_room_credit_certified(std::vector<kv_room_layer_decision> & layers,
                                              const kv_room_pack_bound &            bound,
                                              size_t                                budget) {
    if (!bound.known) {
        return 0;
    }
    size_t accepted = 0;
    for (const kv_room_layer_decision & layer : layers) {
        if (layer.cost.held && !kv_room_checked_add(accepted, layer.extra, &accepted)) {
            return 0;
        }
    }
    size_t credited = 0;
    for (kv_room_layer_decision & layer : layers) {
        if (layer.cost.held || !layer.in.priced || !(layer.in.n_experts > 0 && layer.in.n_expert_used > 0)) {
            continue;
        }
        if (!kv_room_certified_fit(bound, accepted, layer.extra, budget)) {
            continue;
        }
        kv_room_cost_inputs zero      = layer.in;
        zero.zero_displacement        = true;
        const kv_room_cost_terms cost = kv_room_weigh(zero);
        if (!cost.held) {
            continue;
        }
        layer.cost = cost;
        accepted += layer.extra;  // cannot overflow: kv_room_certified_fit checked it
        credited++;
    }
    return credited;
}

// llama.cpp-llci: what a device KV region would cost in whole routed triplets, and the rates at which that loss is worth
// it. Bounds only: no rate here is measured, and none enters placement_cpu_expert_rate_measured (llama.cpp-073y owns it).
struct kv_room_device_geometry {
    uint32_t capacity_cells = 0;  // the context's cells; a padded read never covers more
    uint32_t pad_cells      = 1;  // cells a padded read covers: a multiple of this
    size_t   k_row_bytes    = 0;  // per cell; K, V and the indexer key cache are separate tensors on their own pitch
    size_t   v_row_bytes    = 0;
    size_t   idx_row_bytes  = 0;
    size_t   extent_align   = 1;  // each tensor's extent, and the scratch, round up to this (the TLSF grain)
};

static inline size_t kv_room_round_up(size_t x, size_t multiple) {
    return multiple <= 1 ? x : (x + multiple - 1) / multiple * multiple;
}

// One layer's device extent for a fill: the cells the next write set and a padded read cover, capped at the capacity,
// each tensor rounded to the grain, plus the layer's graph reserve and scratch.
static inline size_t kv_room_device_layer_bytes(const kv_room_device_geometry & g,
                                                uint32_t                        fill_cells,
                                                uint32_t                        next_write_cells,
                                                size_t                          scratch_bytes) {
    const size_t cells = std::min<size_t>(
        g.capacity_cells, kv_room_round_up(static_cast<size_t>(fill_cells) + next_write_cells, g.pad_cells));
    return kv_room_round_up(cells * g.k_row_bytes, g.extent_align) +
           kv_room_round_up(cells * g.v_row_bytes, g.extent_align) +
           kv_room_round_up(cells * g.idx_row_bytes, g.extent_align) + kv_room_round_up(scratch_bytes, g.extent_align);
}

// Whole triplets a need displaces after `slack_bytes` of free room: a triplet is moved whole or not at all.
static inline size_t kv_room_triplets_lost(size_t need_bytes, size_t slack_bytes, size_t triplet_bytes) {
    if (need_bytes <= slack_bytes || triplet_bytes == 0) {
        return 0;
    }
    return (need_bytes - slack_bytes + triplet_bytes - 1) / triplet_bytes;
}

// The rate, in GB/s, at or above which moving `triplets_lost` triplets to the CPU costs no more than `gain_ms`: each
// is read with probability p_hit in each of n_events (tokens or micro-batches). 0 when nothing is lost (no
// loss to repay); infinity when there is no gain to pay with. GB/s is bytes per nanosecond.
static inline double kv_room_break_even_gbps(size_t triplets_lost,
                                             size_t triplet_bytes,
                                             double p_hit,
                                             double n_events,
                                             double gain_ms) {
    if (triplets_lost == 0) {
        return 0.0;
    }
    if (!(gain_ms > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    return static_cast<double>(triplets_lost) * static_cast<double>(triplet_bytes) * p_hit * n_events / (gain_ms * 1e6);
}

// A candidate CPU expert rate is evidence only when it names the workers that ran and every copy completed: a rate
// from a run with no worker count, or with a copy missing, is a different measurement than it reads as.
enum class kv_room_evidence_verdict { ACCEPTED, NO_WORKERS, NO_COPIES, INCOMPLETE_COPIES, NO_WALL, BAD_HIT_RATE };

struct kv_room_rate_evidence {
    uint32_t n_workers         = 0;  // CPU threads that ran the expert jobs
    uint32_t copies_expected   = 0;
    uint32_t copies_done       = 0;
    double   completed_wall_ms = 0;  // wall of the completed jobs
    double   p_hit             = 0;  // probability a displaced expert is read per event
    size_t   displaced_bytes   = 0;
};

static inline kv_room_evidence_verdict kv_room_rate_evidence_check(const kv_room_rate_evidence & e) {
    if (e.n_workers == 0) {
        return kv_room_evidence_verdict::NO_WORKERS;
    }
    if (e.copies_expected == 0) {
        return kv_room_evidence_verdict::NO_COPIES;
    }
    if (e.copies_done != e.copies_expected) {
        return kv_room_evidence_verdict::INCOMPLETE_COPIES;
    }
    if (!(e.completed_wall_ms > 0.0) || !std::isfinite(e.completed_wall_ms) || e.displaced_bytes == 0) {
        return kv_room_evidence_verdict::NO_WALL;
    }
    if (!(e.p_hit > 0.0 && e.p_hit <= 1.0)) {
        return kv_room_evidence_verdict::BAD_HIT_RATE;
    }
    return kv_room_evidence_verdict::ACCEPTED;
}

// The effective rate in GB/s the accepted evidence implies: displaced bytes times p_hit over the completed wall. 0 for
// evidence that is not accepted.
static inline double kv_room_rate_evidence_gbps(const kv_room_rate_evidence & e) {
    if (kv_room_rate_evidence_check(e) != kv_room_evidence_verdict::ACCEPTED) {
        return 0.0;
    }
    return static_cast<double>(e.displaced_bytes) * e.p_hit / (e.completed_wall_ms * 1e6);
}

}  // namespace ggml_sycl

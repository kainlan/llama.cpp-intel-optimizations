// llama.cpp-xod7 (plan Task 7b of llama.cpp-36j0): the prompt phase's pure parts, the ones moe_stream_phase consults
// before it touches a queue. Host-only: hand-built plans, no queue, no device, and no SYCL object is constructed.
//
// The plan: 5 layers x 8 experts, Q4_0 gate/up/down, resident on device 0 unless noted.
//   layers 0-2: experts 1, 5 and 6 on the host;
//   layer 1:    also a fused host GATE_UP entry for expert 1, whose bytes are no whole number of its rows (the ring
//               cannot stage it);
//   layer 3:    no host expert (the phase skips it);
//   layer 4:    only a fused host GATE_UP for expert 2, whose bytes are no whole number of its rows (the ring cannot
//               stage it: one item, staged NONE).
//
// A second plan mixes in host experts of a type with no AOS->SOA reorder (IQ3_XXS).
//
// The ring serves the batched prompt executor only (W2 of docs/plans/2026-10-24-prefill-window-ring.md). A matrix whose
// weight the executor claims once its host experts are staged takes one AOS slot, which the executor's dequant kernel
// reads, and its entry names the executor as its consumer (llama.cpp-3460). A matrix the executor does not claim stages
// NONE, whatever the device's prompt kernels read: no kernel predicate is asked. The tests pass the claims as a
// predicate; the backend answers with ggml_sycl_moe_pp_onednn_batched_claims_staged_tensor.
//
// The phase stages a layer a window at a time: one executor phase of one role (moe_stream_window_items). The regions'
// read gates are kept by moe_stream_region_reads, keyed by the window each region holds, which the phase holds over
// sycl::event; the test drives it over int, in the order stage_window(), window_done() and reset_regions() call it.
//
// A short ring reserve asks for an expert loan (llama.cpp-3460, c-0tmn): the test plays ring_ready() over a reserve
// that refuses with a shortfall, with stub hooks for the backend's loan request and its boundary runner's REFUSED
// count, and drives the helper ring_ready() calls, moe_stream_loan_on_short_reserve.

#include "ggml-sycl/moe-mmvq-tables.hpp"
#include "ggml-sycl/moe-stream-plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using ggml_sycl::alloc_metadata;
using ggml_sycl::alloc_role;
using ggml_sycl::alloc_tier;
using ggml_sycl::expert_tensor_role;
using ggml_sycl::host_zone_id;
using ggml_sycl::moe_exec_choice;
using ggml_sycl::moe_exec_decision;
using ggml_sycl::moe_exec_policy;
using ggml_sycl::moe_exec_rates;
using ggml_sycl::moe_exec_regime;
using ggml_sycl::moe_stream_consumer;
using ggml_sycl::moe_stream_item;
using ggml_sycl::moe_stream_layer_info;
using ggml_sycl::moe_stream_plan_index;
using ggml_sycl::moe_stream_staging;
using ggml_sycl::placement_entry;
using ggml_sycl::placement_plan;
using ggml_sycl::placement_priority;

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

constexpr int     kLayers  = 5;
constexpr int     kExperts = 8;
constexpr int64_t kCols    = 256;  // 8 Q4_0 blocks per row
constexpr int64_t kRows    = 16;
constexpr size_t  kFused   = 8192;

const expert_tensor_role kRoles[3] = { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN };
const char *             kNames[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

size_t src_bytes() {
    return ggml_row_size(GGML_TYPE_Q4_0, kCols) * static_cast<size_t>(kRows);
}

size_t dst_bytes() {
    return src_bytes() + 256;
}

bool triplet_on_host(int layer, int expert) {
    return layer <= 2 && (expert == 1 || expert == 5 || expert == 6);
}

placement_entry entry(int                layer,
                      int                expert,
                      expert_tensor_role role,
                      const char *       name,
                      bool               host,
                      int                device,
                      size_t             src,
                      size_t             dst) {
    placement_entry e("blk." + std::to_string(layer) + "." + name + ".weight", src, dst, 0, placement_priority::MOE_UP,
                      layer, expert, role, !host, host ? -1 : device);
    e.type  = GGML_TYPE_Q4_0;
    e.ne[0] = kCols;
    e.ne[1] = kRows;
    e.ne[2] = kExperts;
    return e;
}

placement_plan make_plan() {
    placement_plan plan{};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            if (l == 4 && e == 2) {
                plan.entries.push_back(
                    entry(l, e, expert_tensor_role::GATE_UP, "ffn_gate_up_exps", true, 0, kFused, kFused));
                continue;
            }
            for (int r = 0; r < 3; ++r) {
                plan.entries.push_back(
                    entry(l, e, kRoles[r], kNames[r], triplet_on_host(l, e), 0, src_bytes(), dst_bytes()));
            }
        }
    }
    plan.entries.push_back(
        entry(1, 1, expert_tensor_role::GATE_UP, "ffn_gate_up_exps", true, 0, kFused, kFused));  // fused, layer 1
    // Never counted: a dense host tensor, and an expert resident on device 1.
    plan.entries.push_back(entry(1, -1, expert_tensor_role::UNKNOWN, "attn_q", true, 0, src_bytes(), dst_bytes()));
    plan.entries.push_back(entry(3, 0, expert_tensor_role::GATE, "ffn_gate_exps", false, 1, src_bytes(), 999));
    plan.build_index();
    return plan;
}

// Layer 0: experts 0 and 1 on the host as Q4_0 (streamable). Layer 1: experts 0-3 on the host as IQ3_XXS, which has no
// reorder, with a larger device size than any Q4_0 matrix. Experts 4-7 of both layers are resident Q4_0 on device 0.
placement_plan make_mixed_plan() {
    const size_t   iq_src = ggml_row_size(GGML_TYPE_IQ3_XXS, kCols) * static_cast<size_t>(kRows);
    placement_plan plan{};
    for (int e = 0; e < kExperts; ++e) {
        for (int r = 0; r < 3; ++r) {
            const bool q4_host = e < 2;
            plan.entries.push_back(entry(0, e, kRoles[r], kNames[r], q4_host, 0, src_bytes(), dst_bytes()));
            if (e < 4) {
                placement_entry iq = entry(1, e, kRoles[r], kNames[r], true, 0, iq_src, 4 * dst_bytes());
                iq.type            = GGML_TYPE_IQ3_XXS;
                plan.entries.push_back(iq);
            } else {
                plan.entries.push_back(entry(1, e, kRoles[r], kNames[r], false, 0, src_bytes(), dst_bytes()));
            }
        }
    }
    plan.build_index();
    return plan;
}

size_t iq_src_bytes() {
    return ggml_row_size(GGML_TYPE_IQ3_XXS, kCols) * static_cast<size_t>(kRows);
}

// A planned weight slot that holds every expert: the window is the most streamable items one role of a layer has.
const ggml_sycl::moe_stream_window_hints kWideWindow = { SIZE_MAX, 0 };

moe_stream_plan_index index_of(const placement_plan & plan, ggml_sycl::moe_stream_library_claims_fn claims) {
    return ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims, kWideWindow);
}

// The library executor's claims, handed to the index build through graph_ctx as the backend's call is.
struct claims_probe {
    int calls = 0;
};

// Claims layer 0's GATE weight and every weight of layer 2, counting its calls.
bool claims_l0_gate_l2(void * graph_ctx, int layer, expert_tensor_role role) {
    ++static_cast<claims_probe *>(graph_ctx)->calls;
    return (layer == 0 && role == expert_tensor_role::GATE) || layer == 2;
}

bool claims_all(void *, int, expert_tensor_role) {
    return true;
}

bool claims_none(void *, int, expert_tensor_role) {
    return false;
}

const moe_stream_layer_info * layer_info(const moe_stream_plan_index & idx, int layer) {
    const auto it = idx.layers.find(layer);
    return it == idx.layers.end() ? nullptr : &it->second;
}

// Every item of `li` stages `staging` for `consumer`.
bool items_all(const moe_stream_layer_info & li, moe_stream_staging staging, moe_stream_consumer consumer) {
    for (const moe_stream_item & it : li.items) {
        if (it.staging != staging || it.consumer != consumer) {
            return false;
        }
    }
    return true;
}

const char * fake_env_h2d(const char * name) {
    return std::strcmp(name, "GGML_SYCL_MOE_EXEC_H2D_GBPS") == 0 ? "31" : nullptr;
}

bool near(double a, double b) {
    return std::fabs(a - b) <= 1e-9 * std::fmax(1.0, std::fabs(b));
}

// The backend's side of a short reserve's loan, as the phase's hooks see it: the requests made, and each device's count
// of loans its boundary runner refused, which a case moves to play a REFUSED outcome. Every access goes through a fresh
// read of a volatile pointer, so the compiler cannot prove a check true from the stores before it.
struct loan_stub_state {
    int      requests        = 0;
    int      last_device     = -1;
    size_t   last_bytes      = 0;
    size_t   last_slot_bytes = 0;
    uint64_t refusals[2]     = { 0, 0 };
};

loan_stub_state g_loan;

loan_stub_state * volatile g_loan_at = &g_loan;

void stub_request_loan(int device, size_t bytes, size_t slot_bytes) {
    loan_stub_state & s = *g_loan_at;
    ++s.requests;
    s.last_device     = device;
    s.last_bytes      = bytes;
    s.last_slot_bytes = slot_bytes;
}

uint64_t stub_loan_refusals(int device) {
    return (*g_loan_at).refusals[device];
}

// moe_stream_ring::reserve on a WEIGHT zone `short_by` bytes short of the ring: it refuses and reports the shortfall.
bool stub_reserve_refuses(size_t short_by, size_t * bytes_short) {
    *bytes_short = short_by;
    return false;
}

// The ring's slot, which ring_ready() hands the loan step from its geometry so the loan is counted in slots
// (llama.cpp-9x8t): a matrix_bytes_max that is not a power of two, as a real model's largest host matrix is.
constexpr size_t kLoanSlotBytes = 921600;

// One micro-batch of a prompt whose ring the WEIGHT zone cannot give, as moe_stream_phase::ring_ready() runs it at each
// of `n_layers` staging layers: begin_ubatch cleared the reserve latch, the first layer's reserve refuses and sets it,
// and its reserve-failed branch takes the loan step; the later layers stop at the latch (c-i8rz).
ggml_sycl::moe_stream_loan_step run_short_ubatch(ggml_sycl::moe_stream_loan_latch & latch,
                                                 int                                device,
                                                 size_t                             short_by,
                                                 int                                n_layers) {
    ggml_sycl::moe_stream_loan_step step           = ggml_sycl::moe_stream_loan_step::NONE;
    bool                            reserve_failed = false;
    for (int l = 0; l < n_layers; ++l) {
        if (reserve_failed) {
            continue;
        }
        size_t bytes_short = 0;
        if (!stub_reserve_refuses(short_by, &bytes_short)) {
            reserve_failed = true;
            // No loan sizer: these cases drive the latch alone, so the request is the shortfall as reported. The
            // sizing from the plan a loan leaves is test-moe-stream-plan's.
            step           = ggml_sycl::moe_stream_loan_on_short_reserve(latch, device, bytes_short, kLoanSlotBytes,
                                                                         stub_request_loan, stub_loan_refusals, nullptr);
        }
    }
    return step;
}

// GGML_SYCL_MOE_EXEC_DECLINE_LAYER (llama.cpp-ny6i): begin_layer turns the knob's layer to CPU with reason DECLINED, so
// executor_claims answers false and the layer stays hybrid. The helper is true for that layer only, and never with the
// knob unset (-1).
void test_declined_layer(const moe_stream_layer_info & claimed, const ggml_sycl::moe_stream_ring_geometry & geo) {
    CHECK(ggml_sycl::moe_stream_layer_declined(3, 3));
    CHECK(!ggml_sycl::moe_stream_layer_declined(4, 3));
    CHECK(!ggml_sycl::moe_stream_layer_declined(3, -1));
    CHECK(ggml_sycl::moe_stream_layer_declined(0, 0));
    CHECK(!ggml_sycl::moe_stream_layer_declined(-1, -1));
    // The decline lives in the layer's decision (begin_layer), not in the geometry check: the claim test takes no
    // knob, so a layer it accepts stays accepted whatever the knob names.
    CHECK(ggml_sycl::moe_stream_executor_claims(claimed, geo));
}

// Which executor runs a prompt op of a layer decided for the CPU (moe_pp_cpu_split_choose). The counts are the plan's
// for one (layer, role) of 32 experts: found, host, on_device (any device), on_target (the op's device).
ggml_sycl::moe_pp_cpu_split_facts split_facts(int64_t found, int64_t host, int64_t on_device, int64_t on_target) {
    ggml_sycl::moe_pp_cpu_split_facts f;
    f.cpu_decided      = true;
    f.triplet_role     = true;
    f.island_runs_type = true;
    f.experts          = 32;
    f.counts.found     = found;
    f.counts.host      = host;
    f.counts.on_device = on_device;
    f.counts.on_target = on_target;
    return f;
}

void test_pp_cpu_split() {
    using ggml_sycl::moe_pp_cpu_split;
    using ggml_sycl::moe_pp_cpu_split_choose;
    using ggml_sycl::moe_pp_cpu_split_facts;
    // Every expert on the host: the island runs the op, whether or not the executor would take a device part.
    const moe_pp_cpu_split_facts all_host = split_facts(32, 32, 0, 0);
    CHECK(moe_pp_cpu_split_choose(all_host) == moe_pp_cpu_split::ISLAND);
    moe_pp_cpu_split_facts f = all_host;
    f.executor_takes_part    = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::ISLAND);
    // Each of the three gates alone keeps the op hybrid: no CPU decision, a role outside the triplet, a type the
    // island has no kernel for.
    f             = all_host;
    f.cpu_decided = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    f              = all_host;
    f.triplet_role = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    f                  = all_host;
    f.island_runs_type = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // A mixed op is split only when the executor takes its device experts.
    const moe_pp_cpu_split_facts mixed = split_facts(32, 12, 20, 20);
    CHECK(moe_pp_cpu_split_choose(mixed) == moe_pp_cpu_split::NONE);
    f                     = mixed;
    f.executor_takes_part = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::EXECUTOR_AND_ISLAND);
    f.cpu_decided = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // The role and type gates hold for the split too: the island must run the op's host experts either way.
    f                     = mixed;
    f.executor_takes_part = true;
    f.triplet_role        = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    f                     = mixed;
    f.executor_takes_part = true;
    f.island_runs_type    = false;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // An expert the plan has no entry for, on an all-host op and on a mixed one.
    CHECK(moe_pp_cpu_split_choose(split_facts(31, 31, 0, 0)) == moe_pp_cpu_split::NONE);
    f                     = split_facts(31, 11, 20, 20);
    f.executor_takes_part = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // An expert on a device other than the op's.
    f                     = split_facts(32, 12, 20, 19);
    f.executor_takes_part = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    f                     = split_facts(32, 31, 1, 0);
    f.executor_takes_part = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // No host expert: the op is resident, and the executor's resident claim owns it.
    f                     = split_facts(32, 0, 32, 32);
    f.executor_takes_part = true;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // No expert count. The counts are ones the plan cannot produce (a host expert among none found): they pass every
    // other gate, so the count gate alone answers.
    f         = split_facts(0, 1, 0, 0);
    f.experts = 0;
    CHECK(moe_pp_cpu_split_choose(f) == moe_pp_cpu_split::NONE);
    // The default facts choose nothing.
    CHECK(moe_pp_cpu_split_choose(moe_pp_cpu_split_facts()) == moe_pp_cpu_split::NONE);
}

// The decision log prints a declined layer through the change line's fixed format, with the reason "declined", which is
// the line the gate's Q_decline arm scores; the summary counts it as a cpu layer-ubatch and not as a forced one.
void capture_line(void * ctx, const char * line) {
    *static_cast<std::string *>(ctx) = line;
}

void test_declined_line() {
    CHECK(std::string(ggml_sycl::moe_exec_reason_name(ggml_sycl::moe_exec_reason::DECLINED)) == "declined");
    std::string                      line;
    ggml_sycl::moe_exec_decision_log log(capture_line, &line);
    moe_exec_decision                d;
    d.choice    = moe_exec_choice::CPU;
    d.reason    = ggml_sycl::moe_exec_reason::DECLINED;
    d.p_touch   = 0.98;
    d.t_cpu_us  = 52000.0;
    d.t_ring_us = 9000.0;
    log.note(0, 3, d);
    CHECK(line == "[MOE-EXEC] layer 3: cpu (p=0.98 t_cpu=52000 us t_ring=9000 us declined)");
    char summary[256] = {};
    CHECK(log.take_summary(summary, sizeof(summary)));
    CHECK(std::strstr(summary, "summary: 0 layer-ubatches ring, 1 cpu, 0 forced,") != nullptr);
}

// The per-window timing the phase keeps under GGML_SYCL_MOE_EXEC_TRACE=2, over int events. The file has no fake cache
// or ring to drive window_begin with, so the test drives the timeline the phase holds over sycl::event, in the order
// the phase feeds it: stage_window() marks a window before its first copy, reports each copy and marks the window again
// behind its last copy (window_begin of phase 0 stages its own exposed window, then prefetches phase 1), window_begin
// reports the window, the executor reports its launches, and the synchronize boundary flushes one line per window. The
// fake profiler answers a mark's or a read gate's device command_end in ns. The copies (events 1 to 9) have none, as
// copies on the unified cache's copy queue, which has no profiling, and the flush must never ask one.
bool fake_event_end(int ev, uint64_t * end_ns) {
    switch (ev) {
        case 10:  // window 0's read gate: the dequants of the window its region last held were done at 0.9 ms
            *end_ns = 900000;
            return true;
        case 11:  // window 1's read gate
            *end_ns = 2080000;
            return true;
        case 12:  // the read gate of a later stage of window 1, which the window's record does not keep
            *end_ns = 3200000;
            return true;
        case 20:  // window 0's free mark: every other dependency of its first copy was done at 0.5 ms
            *end_ns = 500000;
            return true;
        case 21:  // window 0's start mark: the gate released the first copy, which could start at 1.0 ms
            *end_ns = 1000000;
            return true;
        case 22:  // window 0's end mark, behind its last copy
            *end_ns = 2000000;
            return true;
        case 23:  // window 1's free mark: behind window 0's last copy, which held the in-order copy queue to 2.0 ms
            *end_ns = 2000000;
            return true;
        case 24:  // window 1's start mark
            *end_ns = 2100000;
            return true;
        case 28:  // the free and start marks of a later stage of window 1, which the window's record does not keep
            *end_ns = 3000000;
            return true;
        case 29:
            *end_ns = 3500000;
            return true;
        case 31:  // micro-batch 8's window 0: its start and end marks
            *end_ns = 400000;
            return true;
        case 32:
            *end_ns = 1000000;
            return true;
        case 34:  // the start and end marks of a window whose free mark (33) has no device times
            *end_ns = 2100000;
            return true;
        case 35:
            *end_ns = 2300000;
            return true;
        case 36:  // a free mark that ended after its gate (10, at 0.9 ms) had: the gate held the copy back not at all
            *end_ns = 3000000;
            return true;
        case 37:
            *end_ns = 3100000;
            return true;
        case 38:
            *end_ns = 3400000;
            return true;
        default:  // every other event, the copies (1 to 9) among them, has no device times
            return false;
    }
}

void test_window_timing_records_one_record_per_window_only_under_trace() {
    using timeline_t = ggml_sycl::moe_stream_window_timeline<int>;
    using gate_t     = std::optional<int>;
    std::vector<std::string> lines;
    std::vector<std::string> stages;
    const auto               sink = [&](const char * line) {
        if (std::string(line).find("[MOE-EXEC-TRACE] stage ") == 0) {
            stages.push_back(line);
        } else {
            lines.push_back(line);
        }
    };
    int        copy_queries = 0;  // the flush asks the marks and the read gates for times, never a copy
    const auto end_of       = [&](int ev, uint64_t * end_ns) {
        copy_queries += ev < 10 ? 1 : 0;
        return fake_event_end(ev, end_ns);
    };
    const uint32_t w0 = ggml_sycl::moe_stream_window_id(4, expert_tensor_role::UP, 0);
    const uint32_t w1 = ggml_sycl::moe_stream_window_id(4, expert_tensor_role::UP, 1);
    const uint64_t k0 = ggml_sycl::moe_stream_window_timing_key(7, w0);
    const uint64_t k1 = ggml_sycl::moe_stream_window_timing_key(7, w1);

    // Below trace level 2 the phase leaves the timeline disabled: nothing is recorded and the flush prints nothing.
    // As in the region-reads case, every use goes through a volatile pointer so -O3 cannot fold the checks away.
    timeline_t off;
    timeline_t * volatile off_at = &off;
    (*off_at).marked(k0, 20, 21, gate_t(10));
    (*off_at).copied(k0, 1, 1000);
    (*off_at).ended(k0, 22);
    (*off_at).begun(k0, 4, expert_tensor_role::UP, 0, true, 12.4);
    (*off_at).launched(k0, 3);
    (*off_at).produced(k0, 1.0, 2.0);
    CHECK((*off_at).records.empty());
    CHECK(!(*off_at).queue_tail.has_value());
    CHECK((*off_at).flush(0, end_of, sink) == 0);
    CHECK(lines.empty());

    timeline_t on;
    timeline_t * volatile on_at = &on;
    (*on_at).enabled            = true;
    // window_begin of phase 0: window 0 is not prefetched, so it is staged whole (exposed), then window 1 is prefetched
    // into the other region, behind its own read gate. Each stage marks before its first copy and behind its last.
    (*on_at).marked(k0, 20, 21, gate_t(10));
    (*on_at).copied(k0, 1, 1000);
    (*on_at).copied(k0, 2, 1000);
    (*on_at).ended(k0, 22);
    (*on_at).produced(k0, 1.25, 2.75);
    (*on_at).marked(k1, 23, 24, gate_t(11));
    (*on_at).copied(k1, 3, 500);
    (*on_at).copied(k1, 4, 500);
    (*on_at).ended(k1, 25);
    (*on_at).produced(k1, 7.5, 8.25);
    // Costs follow the staged key, not the call submitting the prefetch. A restage adds, not replaces.
    (*on_at).produced(k0, 2.0, 3.0);
    // The next free mark waits behind the latest copy, which holds the in-order copy queue until it is done.
    CHECK((*on_at).queue_tail == std::optional<int>(4));
    // A later stage of window 1 marks again: the record keeps the marks and the gate of the window's first copy.
    (*on_at).marked(k1, 28, 29, gate_t(12));
    (*on_at).begun(k0, 4, expert_tensor_role::UP, 0, true, 12.4);
    (*on_at).launched(k0, 3);  // two dequants and one GEMM group
    (*on_at).find(k0)->consumer_mark     = 21;  // 1 ms before the copy end
    (*on_at).find(k0)->consumer_ready    = 23;
    (*on_at).find(k0)->readers_submitted = true;
    // window_begin of phase 1: prefetched, so it copies nothing of its own.
    (*on_at).begun(k1, 4, expert_tensor_role::UP, 1, false, 3.6);
    (*on_at).launched(k1, 2);
    (*on_at).find(k1)->consumer_mark     = 28;
    (*on_at).find(k1)->consumer_ready    = 29;
    (*on_at).find(k1)->readers_submitted = true;
    // A prefetch whose window never began (the op fell back first) is recorded but prints no line.
    const uint64_t k_fell = ggml_sycl::moe_stream_window_timing_key(7, w1 + 1);
    (*on_at).marked(k_fell, 40, 41, gate_t());
    (*on_at).copied(k_fell, 9, 500);
    (*on_at).ended(k_fell, 42);
    CHECK((*on_at).records.size() == 3);

    CHECK((*on_at).flush(0, end_of, sink) == 2);
    CHECK(lines.size() == 2);
    CHECK(stages.size() == 2);
    CHECK(stages.size() > 0 &&
          stages[0] ==
              "[MOE-EXEC-TRACE] stage device 0 ubatch=7 layer 4 role up phase 0 copies=2 resolve_us=3.25 "
              "enqueue_us=5.75 copy_end_ns=2000000 consumer_ns=1000000 ready_ns=2000000 exposure_us=1000.00");
    CHECK(stages.size() > 1 &&
          stages[1] ==
              "[MOE-EXEC-TRACE] stage device 0 ubatch=7 layer 4 role up phase 1 copies=2 resolve_us=7.50 "
              "enqueue_us=8.25 copy_end_ns=0 consumer_ns=3000000 ready_ns=3500000 exposure_us=-1.00");
    stages.clear();
    // copy_us spans the start mark's end to the end mark's (1.0 ms). Every other dependency of the first copy was done
    // when the free mark ended (0.5 ms), so readers_wait_us is the gate's end after that (0.4 ms), and start_lag_us is
    // the start mark's end after the gate's (0.1 ms).
    CHECK(lines.size() > 0 &&
          lines[0] ==
              "[MOE-EXEC-TRACE] window device 0 layer 4 role up phase 0 bytes=2000 exposed=1 submit_us=12 "
              "copy_us=1000 readers_wait_us=400 start_lag_us=100 launches=3");
    // The end mark has no device times, so the copy span is unmeasured. Window 0's last copy held the copy queue until
    // 2.0 ms and the free mark waited behind it, so the gate's end (2.08 ms) cost 0.08 ms of waiting; the start mark
    // ended 0.02 ms after the gate. The later stage's marks and gate (3.0 to 3.5 ms) are never read.
    CHECK(lines.size() > 1 &&
          lines[1] ==
              "[MOE-EXEC-TRACE] window device 0 layer 4 role up phase 1 bytes=1000 exposed=0 submit_us=4 "
              "copy_us=-1 readers_wait_us=80 start_lag_us=20 launches=2");
    // The flush empties the timeline and keeps the queue's last copy: the next boundary prints only what came after
    // it, and the first free mark after it still waits behind that copy, the never-begun prefetch's, which may still be
    // in flight on the in-order copy queue.
    CHECK((*on_at).records.empty());
    CHECK((*on_at).queue_tail == std::optional<int>(9));
    CHECK((*on_at).flush(0, end_of, sink) == 0);

    // The same window in the next micro-batch is a record of its own: micro-batch 7's window 0, staged again after the
    // flush and never begun, prints nothing, and micro-batch 8's window 0 prints only its own bytes. A window that
    // copied nothing of its own measures neither span.
    const uint64_t k0_next = ggml_sycl::moe_stream_window_timing_key(8, w0);
    (*on_at).marked(k0, 20, 21, gate_t(10));
    (*on_at).copied(k0, 1, 1000);
    (*on_at).ended(k0, 22);
    (*on_at).marked(k0_next, 30, 31, gate_t());
    (*on_at).copied(k0_next, 2, 700);
    (*on_at).ended(k0_next, 32);
    CHECK((*on_at).records.size() == 2);
    (*on_at).begun(k0_next, 4, expert_tensor_role::UP, 0, true, 1.0);
    (*on_at).find(k0_next)->consumer_mark     = 28;  // copy done before consumer; no exposure
    (*on_at).find(k0_next)->consumer_ready    = 29;
    (*on_at).find(k0_next)->readers_submitted = true;
    (*on_at).begun(ggml_sycl::moe_stream_window_timing_key(8, w1), 4, expert_tensor_role::UP, 1, false, 1.0);
    lines.clear();
    CHECK((*on_at).flush(1, end_of, sink) == 2);
    CHECK(stages.size() == 1 &&
          stages[0].find("copy_end_ns=1000000 consumer_ns=3000000 ready_ns=3500000 exposure_us=0.00") !=
              std::string::npos);
    stages.clear();
    // No read gate (a region's first fill since the ring was reserved): neither the wait nor the lag is measured.
    CHECK(lines.size() > 0 &&
          lines[0] ==
              "[MOE-EXEC-TRACE] window device 1 layer 4 role up phase 0 bytes=700 exposed=1 submit_us=1 "
              "copy_us=600 readers_wait_us=-1 start_lag_us=-1 launches=0");
    CHECK(lines.size() > 1 &&
          lines[1] ==
              "[MOE-EXEC-TRACE] window device 1 layer 4 role up phase 1 bytes=0 exposed=0 submit_us=1 "
              "copy_us=-1 readers_wait_us=-1 start_lag_us=-1 launches=0");

    // A free mark without device times leaves the wait unmeasured; the copy span (0.2 ms) and the lag after the gate
    // (0.02 ms) do not use it and are still measured.
    const uint64_t k_b = ggml_sycl::moe_stream_window_timing_key(9, w1);
    (*on_at).marked(k_b, 33, 34, gate_t(11));
    (*on_at).copied(k_b, 3, 200);
    (*on_at).ended(k_b, 35);
    (*on_at).begun(k_b, 4, expert_tensor_role::UP, 1, false, 2.0);
    (*on_at).find(k_b)->consumer_mark = 21;  // fallback before window_done: no consumer to time
    lines.clear();
    CHECK((*on_at).flush(0, end_of, sink) == 1);
    CHECK(lines.size() > 0 &&
          lines[0] ==
              "[MOE-EXEC-TRACE] window device 0 layer 4 role up phase 1 bytes=200 exposed=0 submit_us=2 "
              "copy_us=200 readers_wait_us=-1 start_lag_us=20 launches=0");

    CHECK(stages.size() == 1 &&
          stages[0].find("copy_end_ns=2300000 consumer_ns=0 ready_ns=0 exposure_us=-1.00") != std::string::npos);

    // A gate that was done before the copy's other dependencies held the copy back not at all: the wait clamps at 0,
    // and the lag (2.2 ms) says what did hold it. A start mark without device times leaves all three spans unmeasured,
    // whatever the end mark and the gate say.
    const uint64_t k_c = ggml_sycl::moe_stream_window_timing_key(10, w1);
    const uint64_t k_d = ggml_sycl::moe_stream_window_timing_key(11, w1);
    (*on_at).marked(k_c, 36, 37, gate_t(10));
    (*on_at).copied(k_c, 5, 300);
    (*on_at).ended(k_c, 38);
    (*on_at).begun(k_c, 4, expert_tensor_role::UP, 1, false, 2.0);
    (*on_at).marked(k_d, 20, 39, gate_t(10));
    (*on_at).copied(k_d, 6, 50);
    (*on_at).ended(k_d, 22);
    (*on_at).begun(k_d, 4, expert_tensor_role::UP, 1, false, 2.0);
    (*on_at).find(k_d)->consumer_mark     = 21;
    (*on_at).find(k_d)->consumer_ready    = 11;
    (*on_at).find(k_d)->readers_submitted = true;
    (*on_at).find(k_c)->consumer_mark     = 28;
    (*on_at).find(k_c)->consumer_ready    = 37;
    (*on_at).find(k_c)->readers_submitted = true;
    stages.clear();
    lines.clear();
    CHECK((*on_at).flush(0, end_of, sink) == 2);
    CHECK(lines.size() > 0 &&
          lines[0] ==
              "[MOE-EXEC-TRACE] window device 0 layer 4 role up phase 1 bytes=300 exposed=0 submit_us=2 "
              "copy_us=300 readers_wait_us=0 start_lag_us=2200 launches=0");
    CHECK(lines.size() > 1 &&
          lines[1] ==
              "[MOE-EXEC-TRACE] window device 0 layer 4 role up phase 1 bytes=50 exposed=0 submit_us=2 "
              "copy_us=-1 readers_wait_us=-1 start_lag_us=-1 launches=0");
    // An independent, late producer mark cannot expose more than the bracket on the compute queue.
    CHECK(stages.size() == 2 && stages[0].find("ready_ns=3100000 exposure_us=100.00") != std::string::npos);
    // The end mark can answer even if the producer start mark was unreadable.
    CHECK(stages.size() == 2 &&
          stages[1].find("copy_end_ns=2000000 consumer_ns=1000000 ready_ns=2080000 exposure_us=1000.00") !=
              std::string::npos);
    // Neither a reversed producer clock nor a reversed consumer bracket proves zero exposure.
    for (bool reversed_producer : { false, true }) {
        (*on_at).marked(k0, 20, reversed_producer ? 28 : 21, gate_t());
        (*on_at).copied(k0, 1, 500);
        (*on_at).ended(k0, 22);
        (*on_at).begun(k0, 4, expert_tensor_role::UP, 0, false, 1.0);
        (*on_at).find(k0)->consumer_mark     = 21;
        (*on_at).find(k0)->consumer_ready    = reversed_producer ? 28 : 20;
        (*on_at).find(k0)->readers_submitted = true;
        stages.clear();
        CHECK((*on_at).flush(0, end_of, sink) == 1);
        CHECK(stages.size() == 1 && stages[0].find("exposure_us=-1.00") != std::string::npos);
    }
    CHECK(copy_queries == 0);
}

// A phase spans every active expert of the dispatch, device-resident and host, and its window stages only the phase's
// host matrices of one role. So the executor caps a phase at G_plan, the experts the f16 slot's phase holds
// (moe_stream_phase_experts), not at the region's slots, min(role_items_max, G_plan). With 3 host matrices per role and
// G_plan 8, the 8 active experts run as one phase, not three, and each of its windows still fits the region. With
// G_plan at or below the host matrices per role the region is G_plan, and the phases are what they always were.
void test_phase_holds_g_plan_not_the_region(const placement_plan & plan) {
    const size_t expert_f16 = static_cast<size_t>(kCols) * static_cast<size_t>(kRows) * 2;

    struct phase_case {
        size_t       fit;     // the f16 slot holds this many experts
        uint32_t     g_plan;  // fit >= 2 ? fit / 2 : fit
        uint32_t     region;  // min(role_items_max 3, G_plan)
        size_t       phases;  // ceil(8 active / phase experts)
        const char * name;
    };

    const phase_case cases[] = {
        { 16, 8, 3, 1, "G_plan above the host matrices per role: one phase of every active expert"       },
        { 4,  2, 2, 4, "G_plan below the host matrices per role: the region is G_plan, phases unchanged" },
    };
    const int32_t active[kExperts] = { 0, 1, 2, 3, 4, 5, 6, 7 };  // experts 1, 5 and 6 are on the host
    for (const phase_case & c : cases) {
        ggml_sycl::moe_stream_window_hints hints;
        hints.weight_slot_bytes = c.fit * expert_f16;
        // The index and the ring together, from the sizer prepare() calls, so the region is the one production sizes.
        // This plan's resident experts fund a ring of either case: 6 or 4 slots of 2304 bytes, under an eleventh of
        // the 230400 resident bytes.
        moe_stream_plan_index                     idx;
        const ggml_sycl::moe_stream_ring_geometry geo =
            ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &idx);
        CHECK(geo.n_slots != 0 && geo.region_slots == idx.window_slots);

        const uint32_t                  cap = ggml_sycl::moe_stream_phase_experts(idx, geo);
        const moe_pp_batched_f16_groups groups =
            moe_pp_batched_f16_plan_groups(c.fit * expert_f16, expert_f16, static_cast<size_t>(kExperts), 0);
        const size_t per = moe_pp_batched_phase_experts(groups.experts_per_group, cap);
        const size_t n   = moe_pp_batched_phase_count(static_cast<size_t>(kExperts), per);
        const bool   ok  = idx.role_items_max == 3 && idx.window_experts == c.g_plan && idx.window_slots == c.region &&
                        cap == c.g_plan && per == c.g_plan && n == c.phases;
        if (!ok) {
            std::fprintf(stderr,
                         "CHECK failed: %s: role_items_max %u G_plan %u window_slots %u cap %u phase experts %zu "
                         "phases %zu; want 3, %u, %u, %u, %u, %zu\n",
                         c.name, idx.role_items_max, idx.window_experts, idx.window_slots, cap, per, n, c.g_plan,
                         c.region, c.g_plan, c.g_plan, c.phases);
            ++failures;
        }
        // No ring geometry, no window: the phase holds nothing from the ring.
        CHECK(ggml_sycl::moe_stream_phase_experts(idx, ggml_sycl::moe_stream_ring_geometry()) == 0);

        // Every window of every phase fits its region: at most the phase's host matrices of one role.
        const moe_stream_layer_info * l0 = layer_info(idx, 0);
        CHECK(l0 != nullptr);
        for (size_t p = 0; l0 != nullptr && per != 0 && p < n; ++p) {
            const size_t begin = p * per;
            const size_t count = std::min(per, static_cast<size_t>(kExperts) - begin);
            for (expert_tensor_role role : kRoles) {
                const size_t items = ggml_sycl::moe_stream_window_items(*l0, role, active + begin, count).size();
                CHECK(items <= geo.region_slots);
                // The one phase of the first case holds every host matrix of the role: the region exactly.
                CHECK(c.phases != 1 || items == geo.region_slots);
            }
        }
    }
}

// A graph-local registry changes independently of the index. Reproduce the diagnostic's two views with
// the real index builder and boundary predicate; a fresh view must never repair the live index in place.
void test_graph_split_claims() {
    auto owner = std::make_shared<placement_plan>();
    auto & plan = *owner;
    plan.device_id = 0;
    plan.multi_device = false;
    for (int layer : { 0, 25, 38 }) {
        for (int e = 0; e < kExperts; ++e) {
            for (int r = 0; r < 3; ++r) {
                plan.entries.push_back(
                    entry(layer, e, kRoles[r], kNames[r], layer != 0 && e == 0, 0, src_bytes(), dst_bytes()));
            }
        }
    }
    plan.build_index();

    struct split {
        int                layer;
        expert_tensor_role missing;
    } graph = { 0, expert_tensor_role::UNKNOWN };

    const auto claims = [](void * ctx, int layer, expert_tensor_role role) {
        const auto & s = *static_cast<const split *>(ctx);
        return layer == s.layer && role != s.missing;
    };
    moe_stream_plan_index live;
    const auto            first = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, &graph, claims, kWideWindow, &live);
    CHECK(first.n_slots == 0 && live.layers.size() == 2 && !live.layers.count(0));
    CHECK(live.layers.at(25).items.size() == 3 && live.layers.at(25).n_streamable == 0);

    ggml_sycl::moe_stream_op op;
    op.graph_ctx      = &graph;
    op.library_claims = claims;
    op.window         = kWideWindow;
    op.n_tokens       = 512;
    op.request_loan   = stub_request_loan;
    auto candidate    = live;
    auto geo          = first;
    const auto planned = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, kWideWindow);
    CHECK(planned.n_slots == 2);
    plan.moe_stream_ring_reserve_bytes = planned.bytes;
    CHECK(!ggml_sycl::moe_stream_late_prepare(plan, 0, op, candidate, geo));  // off
    op.late_plan = owner;
    plan.moe_stream_ring_reserve_bytes = 0;
    CHECK(!ggml_sycl::moe_stream_late_prepare(plan, 0, op, candidate, geo));
    plan.moe_stream_ring_reserve_bytes = planned.bytes - 1;
    CHECK(!ggml_sycl::moe_stream_late_prepare(plan, 0, op, candidate, geo));  // partial room: no mutation
    CHECK(geo.n_slots == 0 && candidate.layers.at(25).n_streamable == 0);
    ++plan.moe_stream_ring_reserve_bytes;
    CHECK(!ggml_sycl::moe_stream_late_prepare(plan, 1, op, candidate, geo));
    op.policy = moe_exec_policy::CPU;
    CHECK(!ggml_sycl::moe_stream_late_prepare(plan, 0, op, candidate, geo));
    op.policy = moe_exec_policy::AUTO;
    CHECK(ggml_sycl::moe_stream_late_prepare(plan, 0, op, candidate, geo));
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(geo, planned));
    const auto valid = [&](int layer) {
        return ggml_sycl::moe_stream_late_claim(candidate.layers.at(layer), op);
    };
    CHECK(!valid(25));  // geometry alone never grants a layer
    graph = { 25, expert_tensor_role::DOWN };
    CHECK(!valid(25));
    graph.missing = expert_tensor_role::UNKNOWN;
    CHECK(valid(25) && !valid(38));
    graph = { 38, expert_tensor_role::UNKNOWN };
    CHECK(!valid(25) && valid(38));
    op.library_claims = nullptr;
    CHECK(!valid(38));
    op.library_claims = claims;
    // No loan or partial hold after a short late reserve, and no ring forced on the cheaper CPU tail.
    CHECK(ggml_sycl::moe_stream_reserve_loan(op, true) == nullptr);
    CHECK(ggml_sycl::moe_stream_reserve_loan(op, false) == stub_request_loan);
    ggml_sycl::moe_exec_layer_inputs in{};
    in.n_expert = kExperts;
    in.n_expert_used = 2;
    in.host_expert_bytes = candidate.layers.at(38).host_bytes;
    in.n_host_experts = 1;
    in.kn_per_expert = 3 * kCols * kRows;
    in.ring_bytes_free = geo.bytes / 2;
    in.stage_unit_bytes_max = geo.slot_bytes;
    const moe_exec_rates rates = { 10, 20, 1000, 100, 0, 20 };
    in.n_tokens = 512;
    CHECK(ggml_sycl::moe_exec_weigh(in, rates, moe_exec_policy::AUTO).choice == moe_exec_choice::RING);
    in.n_tokens = 230;
    CHECK(ggml_sycl::moe_exec_weigh(in, rates, moe_exec_policy::AUTO).choice == moe_exec_choice::CPU);

    graph = { 25, expert_tensor_role::DOWN };
    CHECK(!ggml_sycl::moe_stream_ubatch_starts(true, graph.layer, 0, 2, 1));
    const auto partial = ggml_sycl::moe_stream_plan_index_build(plan, 0, &graph, claims, kWideWindow);
    CHECK(partial.layers.at(25).n_streamable == 2 && !ggml_sycl::moe_stream_layer_claimed(partial.layers.at(25)));

    graph = { 38, expert_tensor_role::UNKNOWN };
    CHECK(!ggml_sycl::moe_stream_ubatch_starts(true, graph.layer, 25, 3, 2));
    const auto later = ggml_sycl::moe_stream_plan_index_build(plan, 0, &graph, claims, kWideWindow);
    CHECK(ggml_sycl::moe_stream_layer_claimed(later.layers.at(38)));
    CHECK(!ggml_sycl::moe_stream_layer_claimed(live.layers.at(38)));
    CHECK(ggml_sycl::moe_stream_ubatch_starts(true, graph.layer, 38, 4, 3));
    const auto next = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, &graph, claims, kWideWindow, &live);
    CHECK(ggml_sycl::moe_stream_executor_claims(live.layers.at(38), next));
    CHECK(!ggml_sycl::moe_stream_executor_claims(live.layers.at(25), next));
}

}  // namespace

static void test_hybrid_layer() {
    ggml_sycl::moe_stream_op op{};
    op.n_tokens      = 512;
    op.n_expert      = 256;
    op.n_expert_used = 8;
    ggml_sycl::moe_stream_layer_info li{};
    li.n_host_experts = 256;
    li.n_streamable   = 768;
    for (auto role : { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN }) {
        li.role_items[ggml_sycl::detail::moe_stream_role_slot(role)] = 256;
    }
    li.host_mix.emplace_back(GGML_TYPE_Q8_0, 1);
    const auto eligible = [&]() {
        return ggml_sycl::moe_stream_q8_hybrid_layer(li, op);
    };
    CHECK(!eligible());
    op.q8_hybrid = true;
    CHECK(eligible());
    op.policy = moe_exec_policy::CPU;
    CHECK(!eligible());
    op.policy = moe_exec_policy::RING;
    CHECK(!eligible());
    op.policy   = moe_exec_policy::AUTO;
    op.n_tokens = 230;
    CHECK(eligible());
    for (uint32_t tokens : { 1u, 127u, 128u, 511u, 513u }) {
        op.n_tokens = tokens;
        CHECK(eligible() == (tokens == 128 || tokens == 511));
    }
    op.n_tokens = 512;
    --li.n_host_experts;
    CHECK(!eligible());
    ++li.n_host_experts;
    --li.n_streamable;
    CHECK(!eligible());
    ++li.n_streamable;
    auto & down = li.role_items[ggml_sycl::detail::moe_stream_role_slot(expert_tensor_role::DOWN)];
    --down;
    CHECK(!eligible());
    ++down;
    li.host_mix.emplace_back(GGML_TYPE_Q4_0, 1);
    CHECK(!eligible());

    const int32_t                        ids[] = { 7, 12, 9 };
    ggml_sycl::moe_stream_window_request req{};
    req.experts = ids;
    req.n       = 2;
    CHECK(req.matches_prediction({}));
    CHECK(req.matches_prediction({ 7, 12 }));
    CHECK(!req.matches_prediction({ 7, 9 }));
    CHECK(!req.matches_prediction({ 7, 12, 9 }));
    req.n = 3;
    CHECK(!req.matches_prediction({ 7, 12 }));
}

// llama.cpp-csxv: GGML_SYCL_MOE_Q8_SPLIT_PCT, the striped GPU row share of the packed hybrid.
static std::vector<int32_t> q8_split_ids(uint32_t tokens, bool skewed) {
    std::vector<int32_t> ids;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t rank = 0; rank < 8; ++rank) {
            // Distinct within a token. Skewed: four hot experts on every token and the rest spread over the others.
            ids.push_back(skewed ? int32_t(rank < 4 ? rank : 4 + (t * 7 + rank * 31) % 252) :
                                   int32_t((t * 7 + rank * 31) % 256));
        }
    }
    return ids;
}

// The executor's table for `ids`: experts in descending row count, each slot's first packed row.
static std::vector<size_t> q8_split_slot_base_rows(const std::vector<int32_t> & ids) {
    std::vector<size_t> counts(256, 0);
    for (const int32_t id : ids) {
        ++counts[size_t(id)];
    }
    std::sort(counts.begin(), counts.end(), [](size_t a, size_t b) { return a > b; });
    std::vector<size_t> base;
    size_t              next = 0;
    for (const size_t c : counts) {
        if (c == 0) {
            break;
        }
        base.push_back(next);
        next += c;
    }
    return base;
}

static void test_q8_split_pct_parse() {
    using ggml_sycl::moe_stream_q8_pct_parse;
    CHECK(!moe_stream_q8_pct_parse(nullptr).malformed && moe_stream_q8_pct_parse(nullptr).pct.empty());
    CHECK(!moe_stream_q8_pct_parse("").malformed && moe_stream_q8_pct_parse("").pct.empty());
    const auto ok = moe_stream_q8_pct_parse("50,67,80");
    CHECK(!ok.malformed && ok.pct == (std::vector<unsigned>{ 50, 67, 80 }));
    CHECK(moe_stream_q8_pct_parse("10,90").pct.size() == 2);
    // Each of these is refused whole: the result is unset, flagged malformed.
    for (const char * bad :
         { "abc", "50", "50,50", "9,67", "50,91", "50,,67", "50,67,", ",50,67", "50, 67", "-5,60", "50,67x", "1e1,20",
           "0x32,67", "50;67", "50,67,80,50,60,70,80,90,55", "99999999999999,60" }) {
        const auto r = moe_stream_q8_pct_parse(bad);
        CHECK(r.malformed && r.pct.empty());
    }
}

static void test_q8_split_pct_rotation() {
    using ggml_sycl::moe_stream_q8_pct_for;
    using ggml_sycl::moe_stream_q8_pct_parse;
    const ggml_sycl::moe_stream_q8_pct_list unset;
    for (int layer = 0; layer < 40; ++layer) {
        for (uint64_t b = 0; b < 8; ++b) {
            CHECK(moe_stream_q8_pct_for(unset, layer, b) == 67);
        }
    }
    for (const char * text : { "50,67,80", "40,80", "20,30,40,50,60,70,80,90" }) {
        const auto   list = moe_stream_q8_pct_parse(text);
        const size_t n    = list.pct.size();
        for (int layer = 26; layer <= 38; ++layer) {  // every layer sees several values over n batches
            std::set<unsigned> seen;
            for (uint64_t b = 0; b < n; ++b) {
                seen.insert(moe_stream_q8_pct_for(list, layer, b));
            }
            CHECK(seen.size() == n);
        }
        for (uint64_t b = 0; b < 6; ++b) {  // every batch sees several values over the layers
            std::set<unsigned> seen;
            for (int layer = 26; layer <= 38; ++layer) {
                seen.insert(moe_stream_q8_pct_for(list, layer, b));
            }
            CHECK(seen.size() == n);
        }
        CHECK(moe_stream_q8_pct_for(list, 30, 4) == moe_stream_q8_pct_for(list, 30, 4));  // pure: gate, up, down agree
    }
    // Qwen4's prompt: a micro-batch is ten graphs, layers 0-2, 3-6, ..., 35-38, and gate, up and down each ask. The
    // ordinal is the micro-batch's, so a list of any length rotates on every layer.
    for (const char * text : { "50,67,80", "40,80" }) {
        const auto                             list = moe_stream_q8_pct_parse(text);
        ggml_sycl::moe_stream_q8_batch_counter c;
        std::map<int, std::set<unsigned>>      seen;
        uint64_t                               seq = 52;
        for (uint64_t b = 0; b < 4; ++b) {
            for (int first = -1; first <= 35; first += 4, seq += 5) {
                for (int layer = std::max(first, 0); layer < first + 4; ++layer) {
                    for (int role = 0; role < 3; ++role) {
                        CHECK(c.of(layer, seq) == b);
                    }
                    seen[layer].insert(moe_stream_q8_pct_for(list, layer, b));
                }
            }
        }
        CHECK(seen.size() == 39);
        for (const auto & entry : seen) {
            CHECK(entry.second.size() == list.pct.size());
        }
    }
    // One layer asked again in a new graph is a new micro-batch; the same graph is not.
    ggml_sycl::moe_stream_q8_batch_counter one;
    CHECK(one.of(7, 1) == 0 && one.of(7, 1) == 0 && one.of(7, 2) == 1);
}

static void test_q8_split_unset_is_todays_decision() {
    using ggml_sycl::moe_stream_q8_tail_split;
    // 67 is the shipped target, spelled out here so a change of the default fails this test.
    for (size_t rows : { size_t(1), size_t(100), size_t(1024), size_t(3999), size_t(4096) }) {
        CHECK(ggml_sycl::moe_stream_q8_gpu_target(rows) == (rows * 67 + 99) / 100);
    }
    for (const bool skewed : { false, true }) {
        for (const uint32_t tokens : { 128u, 230u, 511u }) {
            const auto ids = q8_split_ids(tokens, skewed);
            const auto a   = moe_stream_q8_tail_split(ids, tokens);
            const auto b   = moe_stream_q8_tail_split(ids, tokens, 67);
            CHECK(a.touched == b.touched && a.gpu_experts == b.gpu_experts && a.gpu_rows == b.gpu_rows);
            const auto base = q8_split_slot_base_rows(ids);
            CHECK(ggml_sycl::moe_stream_q8_executor_boundary(base, base.size(), ids.size(), 67) == a.gpu_experts);
        }
    }
}

static void test_q8_split_admission_and_executor_agree() {
    using ggml_sycl::moe_stream_q8_executor_boundary;
    using ggml_sycl::moe_stream_q8_tail_split;
    for (const bool skewed : { false, true }) {
        for (const uint32_t tokens : { 128u, 230u, 511u }) {
            const auto ids  = q8_split_ids(tokens, skewed);
            const auto base = q8_split_slot_base_rows(ids);
            size_t     prev = 0;
            for (const unsigned pct : { 10u, 33u, 50u, 67u, 80u, 90u }) {
                const auto   adm   = moe_stream_q8_tail_split(ids, tokens, pct);
                const size_t first = moe_stream_q8_executor_boundary(base, base.size(), ids.size(), pct);
                CHECK(first == adm.gpu_experts);
                CHECK(first > 0 && first < base.size());
                CHECK(base[first] == adm.gpu_rows);  // the executor's GPU rows are the admission's
                CHECK(adm.gpu_rows >= ggml_sycl::moe_stream_q8_gpu_target(ids.size(), pct));
                CHECK(adm.gpu_experts >= prev);      // a larger share never moves experts to the CPU
                prev = adm.gpu_experts;
            }
            // The percent changes the boundary: it is the one thing the diagnostic varies.
            CHECK(moe_stream_q8_tail_split(ids, tokens, 50).gpu_experts <
                  moe_stream_q8_tail_split(ids, tokens, 80).gpu_experts);
        }
    }
}

static void test_q8_split_line() {
    char                           line[256];
    ggml_sycl::moe_stream_q8_split adm;
    adm.gpu_experts = 26;
    adm.gpu_rows    = 688;
    ggml_sycl::moe_stream_q8_split_line(line, sizeof(line), 30, 4, 77, 128, 67, adm, 26, 688, 1024);
    CHECK(std::strcmp(line,
                      "[MOE-Q8-SPLIT] layer=30 batch=4 graph_seq=77 tokens=128 pct=67 adm_experts=26 adm_gpu_rows=688 "
                      "gpu_experts=26 gpu_rows=688 rows=1024\n") == 0);
}

static void test_hybrid_tail() {
    // 128 tokens: four experts on every token, four more alternating across 16 groups.
    std::vector<int32_t> ids;
    for (int t = 0; t < 128; ++t) {
        for (int rank = 0; rank < 8; ++rank) {
            ids.push_back(rank < 4 ? rank : rank + 4 * (t % 16));
        }
    }
    const auto split = ggml_sycl::moe_stream_q8_tail_split(ids, 128);
    CHECK(split.touched == 68);
    CHECK(split.gpu_experts == 26);
    CHECK(split.gpu_rows == 688);
    CHECK(!ggml_sycl::moe_stream_q8_tail_split(ids, 129).gpu_rows);
    auto bad = ids;
    bad[3]   = 256;
    CHECK(!ggml_sycl::moe_stream_q8_tail_split(bad, 128).gpu_rows);
    bad[3] = -1;
    CHECK(!ggml_sycl::moe_stream_q8_tail_split(bad, 128).gpu_rows);
    bad[3] = bad[2];
    CHECK(!ggml_sycl::moe_stream_q8_tail_split(bad, 128).gpu_rows);

    ggml_sycl::moe_exec_layer_inputs in{};
    in.n_tokens = 128;
    in.n_expert = in.n_host_experts = 256;
    in.n_expert_used                = 8;
    in.kn_per_expert                = 3 * 2048 * 512;
    in.stage_unit_bytes_max         = 2048 * 512 / 32 * 34;
    in.host_expert_bytes            = 3 * 256 * in.stage_unit_bytes_max;
    in.ring_bytes_free              = in.stage_unit_bytes_max;
    moe_exec_rates rates            = ggml_sycl::moe_exec_rates_seed({
        { GGML_TYPE_Q8_0, in.host_expert_bytes }
    });
    rates.h2d_gbps                  = 24;
    auto weigh                      = [&]() {
        return ggml_sycl::moe_stream_q8_tail_weigh(in, rates, split);
    };
    CHECK(weigh().choice == moe_exec_choice::RING);
    CHECK(weigh().regime == moe_exec_regime::ROUTED_ONLY);
    CHECK(weigh().p_touch == 68.0 / 256);
    CHECK(ggml_sycl::moe_stream_q8_tail_weigh(in, rates, {}).choice == moe_exec_choice::CPU);
    rates.h2d_gbps = 1;
    CHECK(weigh().choice == moe_exec_choice::CPU);
    rates.h2d_gbps     = 24;
    in.ring_bytes_free = in.stage_unit_bytes_max - 1;
    CHECK(weigh().choice == moe_exec_choice::CPU);
    CHECK(weigh().reason == ggml_sycl::moe_exec_reason::RING_UNAVAILABLE);
}

namespace ggml_sycl {

// ---- Split oracle (llama.cpp-d361, H1): offline, decides nothing --------------------------------------------------
// Prices every whole-expert prefix of one host-backed layer-batch, in the descending-reuse order the 67% rule already
// uses, as: serial preparation + max(device path, host path) + unhidden return and scatter. It lives in the test
// because no production path calls it: the archive cannot calibrate it. A rate that is zero, negative or not finite is
// unknown and the answer stays the 67% boundary. Every rate here is an input: which are measured, and which are
// assumed with what range, is in docs/backend/data/qwen4-b70-split-oracle.md.
struct moe_split_shape {
    uint32_t tokens        = 0;
    uint32_t n_expert_used = 8;
    uint32_t hidden        = 2048;  // gate/up input width, down output width
    uint32_t ff            = 512;   // gate/up output width, down input width
};

struct moe_split_rates {
    double   h2d_gbps          = 0;  // staging weights and returning CPU results, host to device
    double   d2h_gbps          = 0;  // CPU job inputs, device to host
    double   dev_gflops        = 0;  // device GEMM on padded rows
    double   dev_matrix_us     = 0;  // fixed device cost of one staged matrix (dispatch, dot launch)
    double   dev_fixed_us      = 0;  // per layer-batch, device side
    double   cpu_gflops_worker = 0;
    double   cpu_gbps_worker   = 0;
    uint32_t cpu_workers       = 0;     // real pool workers; a job's experts are packed onto them longest first
    double   cpu_job_us        = 0;     // fixed cost of one CPU job (three per layer-batch: gate, up, down)
    double   prep_us           = 0;     // serial preparation before either path starts
    double   scatter_us_row    = 0;     // host scatter per CPU row after the results land
    double   stage_hidden      = 0;     // fraction of staging time hidden under device compute, [0, 1]
    double   return_hidden     = 0;     // fraction of result return hidden under the device path, [0, 1]
    uint32_t row_pad           = 1;     // rows per expert are padded up to a multiple of this for the device GEMM
    bool     shared_copy_queue = true;  // staging, CPU inputs and CPU results serialize on one copy queue
};

enum class moe_split_reason : uint8_t {
    ORACLE,         // the oracle's pick stands
    BASELINE_KEPT,  // no boundary beats the 67% one by more than min_gain_us, or a tie
    UNKNOWN_RATES,  // a rate is unknown: the 67% plan
    BAD_ROUTES,     // invalid id, repeated expert in a token, wrong shape: no plan
    UNSUPPORTED,    // fewer than two touched experts, or the 67% prefix is not a hybrid boundary
};

struct moe_split_cost {
    double prep_us = 0, device_us = 0, host_us = 0, return_us = 0, finish_us = 0;
    double copy_queue_us = 0;
};

struct moe_split_result {
    moe_split_reason    reason      = moe_split_reason::UNSUPPORTED;
    size_t              touched     = 0;
    size_t              baseline    = 0;  // experts of the 67% prefix, 0 when none
    size_t              chosen      = 0;  // experts the caller should use; the baseline unless the oracle won
    size_t              best        = 0;  // cheapest boundary, whether or not it is chosen
    double              baseline_us = 0;
    double              best_us     = 0;
    std::vector<double> finish_us;  // finish_us[k - 1] for k = 1 .. touched - 1 experts on the device
};

static inline bool moe_split_rates_known(const moe_split_rates & r) {
    const auto ok = [](double v) {
        return std::isfinite(v) && v > 0;
    };
    const auto nn = [](double v) {
        return std::isfinite(v) && v >= 0;
    };
    return ok(r.h2d_gbps) && ok(r.d2h_gbps) && ok(r.dev_gflops) && ok(r.cpu_gflops_worker) && ok(r.cpu_gbps_worker) &&
           r.cpu_workers > 0 && r.row_pad > 0 && nn(r.dev_matrix_us) && nn(r.dev_fixed_us) && nn(r.cpu_job_us) &&
           nn(r.prep_us) && nn(r.scatter_us_row) && std::isfinite(r.stage_hidden) && r.stage_hidden >= 0 &&
           r.stage_hidden <= 1 && std::isfinite(r.return_hidden) && r.return_hidden >= 0 && r.return_hidden <= 1;
}

// Per-expert row counts of one layer-batch, descending, touched experts only. False for an id outside
// [0, n_expert), an expert repeated inside one token, or a shape that is not tokens * n_expert_used ids.
static inline bool moe_split_route_counts(const std::vector<int32_t> & ids,
                                          uint32_t                     tokens,
                                          uint32_t                     n_expert_used,
                                          uint32_t                     n_expert,
                                          std::vector<uint32_t> &      counts) {
    counts.clear();
    if (!tokens || !n_expert_used || !n_expert || ids.size() != size_t(tokens) * n_expert_used) {
        return false;
    }
    std::vector<uint32_t> per(n_expert, 0);
    std::vector<uint32_t> last(n_expert, 0);
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t token = 1 + uint32_t(i / n_expert_used);
        if (ids[i] < 0 || uint32_t(ids[i]) >= n_expert || last[ids[i]] == token) {
            return false;
        }
        last[ids[i]] = token;
        per[ids[i]]++;
    }
    for (const uint32_t c : per) {
        if (c) {
            counts.push_back(c);
        }
    }
    std::sort(counts.begin(), counts.end(), [](uint32_t a, uint32_t b) { return a > b; });
    return true;
}

// Experts of the existing 67% prefix over descending counts, as moe_stream_q8_tail_split counts them.
static inline size_t moe_split_baseline_experts(const std::vector<uint32_t> & counts) {
    size_t rows = 0;
    for (const uint32_t c : counts) {
        rows += c;
    }
    size_t g = 0, e = 0;
    while (e < counts.size() && g < moe_stream_q8_gpu_target(rows)) {
        g += counts[e++];
    }
    return e;
}

// Finish time with the first `k` experts of `counts` on the device and the rest on the host. Zero experts on either
// side is not a hybrid boundary; the caller keeps k inside [1, counts.size() - 1].
static inline moe_split_cost moe_split_finish(const std::vector<uint32_t> & counts,
                                              size_t                        k,
                                              const moe_split_shape &       sh,
                                              const moe_split_rates &       r) {
    const double matrix_bytes = double(sh.ff) * sh.hidden / 32.0 * 34.0;  // one Q8_0 gate, up or down matrix
    const double row_flops    = 3.0 * 2.0 * sh.ff * sh.hidden;            // gate + up + down, per routed row
    size_t       rows_cpu     = 0;
    for (size_t i = k; i < counts.size(); ++i) {
        rows_cpu += counts[i];
    }
    const double staged = 3.0 * double(k);  // unique matrices: each expert stages its three roles once
    double       padded = 0;
    for (size_t i = 0; i < k; ++i) {
        padded += double((counts[i] + r.row_pad - 1) / r.row_pad) * r.row_pad;
    }
    // Worker packing: longest expert first onto the least loaded worker.
    std::vector<double> load(r.cpu_workers, 0.0);
    for (size_t i = k; i < counts.size(); ++i) {
        const double t = std::max(3.0 * matrix_bytes / (r.cpu_gbps_worker * 1e3),
                                  counts[i] * row_flops / (r.cpu_gflops_worker * 1e3));
        *std::min_element(load.begin(), load.end()) += t;
    }
    const double cpu_us = *std::max_element(load.begin(), load.end());

    // Inputs: gate and up each read one row per token, down one per CPU row. Results: gate 512 + up 512 + down 2048.
    const double in_us     = 4.0 * (2.0 * sh.hidden * sh.tokens + double(sh.ff) * rows_cpu) / (r.d2h_gbps * 1e3);
    const double result_us = 4.0 * (2.0 * sh.ff + sh.hidden) * rows_cpu / (r.h2d_gbps * 1e3);
    const double stage_us  = staged * matrix_bytes / (r.h2d_gbps * 1e3);

    moe_split_cost c;
    c.prep_us   = r.prep_us;
    c.device_us = r.dev_fixed_us + stage_us * (1.0 - r.stage_hidden) + staged * r.dev_matrix_us +
                  padded * row_flops / (r.dev_gflops * 1e3) + (r.shared_copy_queue ? in_us : 0.0);
    c.host_us       = in_us + 3.0 * r.cpu_job_us + cpu_us;
    c.return_us     = (1.0 - r.return_hidden) * result_us + r.scatter_us_row * rows_cpu;
    c.copy_queue_us = stage_us + in_us + result_us;
    c.finish_us     = c.prep_us + std::max(c.device_us, c.host_us) + c.return_us;
    if (r.shared_copy_queue) {
        // One queue carries all three transfers: the layer cannot end before it has drained, counted once.
        c.finish_us = std::max(c.finish_us, c.prep_us + c.copy_queue_us + r.scatter_us_row * rows_cpu);
    }
    return c;
}

// Prices every boundary k = 1 .. touched - 1. The 67% boundary is kept unless another beats it by more than
// min_gain_us (strictly); a tie keeps the baseline, and between tied non-baseline minima the smaller k wins.
static inline moe_split_result moe_split_oracle(const std::vector<uint32_t> & counts,
                                                const moe_split_shape &       sh,
                                                const moe_split_rates &       r,
                                                double                        min_gain_us = 0) {
    moe_split_result out;
    out.touched = counts.size();
    size_t rows = 0;
    for (const uint32_t c : counts) {
        if (!c) {
            out.reason = moe_split_reason::BAD_ROUTES;
            return out;
        }
        rows += c;
    }
    if (rows != size_t(sh.tokens) * sh.n_expert_used || !sh.tokens || !sh.hidden || !sh.ff) {
        out.reason = moe_split_reason::BAD_ROUTES;
        return out;
    }
    for (size_t i = 1; i < counts.size(); ++i) {
        if (counts[i] > counts[i - 1]) {
            out.reason = moe_split_reason::BAD_ROUTES;
            return out;
        }
    }
    out.baseline = moe_split_baseline_experts(counts);
    if (counts.size() < 2 || out.baseline < 1 || out.baseline >= counts.size()) {
        out.baseline = 0;
        out.reason   = moe_split_reason::UNSUPPORTED;
        return out;
    }
    out.chosen = out.baseline;
    out.best   = out.baseline;
    if (!std::isfinite(min_gain_us) || min_gain_us < 0 || !moe_split_rates_known(r)) {
        out.reason = moe_split_reason::UNKNOWN_RATES;
        return out;
    }
    for (size_t k = 1; k < counts.size(); ++k) {
        out.finish_us.push_back(moe_split_finish(counts, k, sh, r).finish_us);
    }
    out.baseline_us = out.finish_us[out.baseline - 1];
    out.best_us     = out.baseline_us;
    for (size_t k = 1; k < counts.size(); ++k) {
        if (out.finish_us[k - 1] < out.best_us) {  // strict: a tie keeps the 67% boundary, then the smaller k
            out.best_us = out.finish_us[k - 1];
            out.best    = k;
        }
    }
    const bool wins = out.best != out.baseline && out.best_us < out.baseline_us - min_gain_us;
    out.chosen      = wins ? out.best : out.baseline;
    out.reason      = wins ? moe_split_reason::ORACLE : moe_split_reason::BASELINE_KEPT;
    return out;
}

}  // namespace ggml_sycl

// ---- the split oracle (llama.cpp-d361): offline pricing of every whole-expert prefix ----
namespace {

ggml_sycl::moe_split_rates split_rates() {
    ggml_sycl::moe_split_rates r;
    r.h2d_gbps          = 20;
    r.d2h_gbps          = 20;
    r.dev_gflops        = 5000;
    r.dev_matrix_us     = 100;
    r.cpu_gflops_worker = 30;
    r.cpu_gbps_worker   = 10;
    r.cpu_workers       = 16;
    r.cpu_job_us        = 50;
    r.prep_us           = 200;
    r.scatter_us_row    = 0.5;
    r.row_pad           = 8;
    return r;
}

// Distinct experts with a skewed histogram: expert i is hit by max(1, 2*(n - i)) tokens of tokens * 8 routes.
std::vector<int32_t> split_ids(uint32_t tokens, uint32_t n_expert = 256) {
    // Token t takes the eight experts (t*3 + j) mod n_expert squared away from a hot set: a deterministic skew.
    std::vector<int32_t> ids;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t spread = (t * 7 + j * 13) % 64;
            ids.push_back(int32_t(j < 4 ? (t + j) % 16 : 16 + (spread * spread + j) % (n_expert - 16)));
        }
    }
    // The skew can repeat an expert inside a token; the hot half is distinct and the cold half is repaired.
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t j = 4; j < 8; ++j) {
            for (uint32_t i = 4; i < j; ++i) {
                while (ids[t * 8 + j] == ids[t * 8 + i]) {
                    ids[t * 8 + j] = 16 + (ids[t * 8 + j] - 16 + 1) % (int32_t(n_expert) - 16);
                }
            }
        }
    }
    return ids;
}

}  // namespace

static void test_split_oracle_inputs() {
    using namespace ggml_sycl;
    std::vector<uint32_t> counts;
    // Invalid ids, a repeat inside one token and a wrong length are refused; a valid set is counted descending.
    std::vector<int32_t>  ids = split_ids(128);
    CHECK(moe_split_route_counts(ids, 128, 8, 256, counts));
    CHECK(std::is_sorted(counts.begin(), counts.end(), [](uint32_t a, uint32_t b) { return a > b; }));
    size_t rows = 0;
    for (const uint32_t c : counts) {
        rows += c;
    }
    CHECK(rows == 128 * 8);
    auto bad = ids;
    bad[5]   = -1;
    CHECK(!moe_split_route_counts(bad, 128, 8, 256, counts) && counts.empty());
    bad    = ids;
    bad[5] = 256;
    CHECK(!moe_split_route_counts(bad, 128, 8, 256, counts));
    bad    = ids;
    bad[9] = bad[8];  // the same expert twice for one token
    CHECK(!moe_split_route_counts(bad, 128, 8, 256, counts));
    bad = ids;
    bad.pop_back();
    CHECK(!moe_split_route_counts(bad, 128, 8, 256, counts));
    CHECK(!moe_split_route_counts(ids, 0, 8, 256, counts));

    // The oracle's own baseline is the plan's 67% prefix at every batch size the plan serves, 512 included.
    for (const uint32_t tokens : { 128u, 230u, 511u, 512u }) {
        const auto tid = split_ids(tokens);
        CHECK(moe_split_route_counts(tid, tokens, 8, 256, counts));
        moe_split_shape sh;
        sh.tokens      = tokens;
        const auto res = moe_split_oracle(counts, sh, split_rates());
        CHECK(res.baseline == moe_split_baseline_experts(counts));
        CHECK(res.reason == moe_split_reason::ORACLE || res.reason == moe_split_reason::BASELINE_KEPT);
        CHECK(res.finish_us.size() == counts.size() - 1);
        if (tokens != 512) {
            CHECK(res.baseline == moe_stream_q8_tail_split(tid, tokens).gpu_experts);
        }
        for (const double t : res.finish_us) {
            CHECK(std::isfinite(t) && t > 0);
        }
        CHECK(res.best_us <= res.baseline_us);
    }
}

static void test_split_oracle_unknown_and_malformed() {
    using namespace ggml_sycl;
    std::vector<uint32_t> counts;
    CHECK(moe_split_route_counts(split_ids(230), 230, 8, 256, counts));
    moe_split_shape sh;
    sh.tokens = 230;
    CHECK(moe_split_oracle(counts, sh, split_rates()).reason != moe_split_reason::UNKNOWN_RATES);
    // Each unknown input keeps the current 67% plan, whatever the other rates say.
    using rate_edit         = void (*)(moe_split_rates &);
    const rate_edit edits[] = {
        [](moe_split_rates & r) { r.h2d_gbps          = 0; },
        [](moe_split_rates & r) { r.d2h_gbps = 0; },
        [](moe_split_rates & r) { r.dev_gflops = 0; },
        [](moe_split_rates & r) { r.cpu_gflops_worker = 0; },
        [](moe_split_rates & r) { r.cpu_gbps_worker = 0; },
        [](moe_split_rates & r) { r.cpu_workers = 0; },
        [](moe_split_rates & r) { r.row_pad = 0; },
        [](moe_split_rates & r) { r.h2d_gbps = -1; },
        [](moe_split_rates & r) { r.cpu_job_us = std::nan(""); },
        [](moe_split_rates & r) { r.prep_us = std::numeric_limits<double>::infinity(); },
        [](moe_split_rates & r) { r.stage_hidden = 1.5; },
        [](moe_split_rates & r) { r.return_hidden = -0.1; },
        [](moe_split_rates & r) { r.dev_matrix_us = -1; },
    };
    for (const rate_edit edit : edits) {
        moe_split_rates r = split_rates();
        edit(r);
        const auto res = moe_split_oracle(counts, sh, r);
        CHECK(res.reason == moe_split_reason::UNKNOWN_RATES);
        CHECK(res.baseline > 0 && res.chosen == res.baseline && res.best == res.baseline);
        CHECK(res.finish_us.empty());
    }
    CHECK(moe_split_oracle(counts, sh, split_rates(), -1).reason == moe_split_reason::UNKNOWN_RATES);

    // Counts that are not one layer-batch's descending histogram of tokens * 8 routes have no plan.
    auto zero   = counts;
    zero.back() = 0;
    CHECK(moe_split_oracle(zero, sh, split_rates()).reason == moe_split_reason::BAD_ROUTES);
    auto asc = counts;
    std::swap(asc.front(), asc.back());
    CHECK(moe_split_oracle(asc, sh, split_rates()).reason == moe_split_reason::BAD_ROUTES);
    moe_split_shape wrong = sh;
    wrong.tokens          = 231;
    CHECK(moe_split_oracle(counts, wrong, split_rates()).reason == moe_split_reason::BAD_ROUTES);
    // One touched expert is no hybrid boundary.
    moe_split_shape one;
    one.tokens = 1;
    CHECK(moe_split_oracle({ 8 }, one, split_rates()).reason == moe_split_reason::UNSUPPORTED);
    CHECK(moe_split_oracle({}, one, split_rates()).reason == moe_split_reason::BAD_ROUTES);
}

static void test_split_oracle_terms() {
    using namespace ggml_sycl;
    const double                matrix = 512.0 * 2048 / 32 * 34;
    const double                row    = 6.0 * 512 * 2048;
    const std::vector<uint32_t> counts = { 40, 30, 20, 10, 5, 3, 2, 1 };  // 111 rows
    moe_split_shape             sh;
    sh.tokens = 111;  // 888 routes; the counts are a scale model, so price terms through moe_split_finish only
    moe_split_rates r;
    r.h2d_gbps          = 10;
    r.d2h_gbps          = 10;
    r.dev_gflops        = 1e12;
    r.cpu_gflops_worker = 1e12;
    r.cpu_gbps_worker   = 1e12;
    r.cpu_workers       = 1;
    r.shared_copy_queue = false;
    // Staging charges three unique matrices per expert on the device side, nothing else.
    for (size_t k = 1; k < counts.size(); ++k) {
        const auto c = moe_split_finish(counts, k, sh, r);
        CHECK(std::fabs(c.device_us - 3.0 * k * matrix / (10 * 1e3)) < 1e-6);
    }
    // Staging that is hidden under device compute is not charged.
    r.stage_hidden = 1;
    CHECK(moe_split_finish(counts, 3, sh, r).device_us < 1e-3);
    r.stage_hidden    = 0;
    // The padded GEMM charges each device expert up to the next multiple of row_pad.
    moe_split_rates g = r;
    g.h2d_gbps        = 1e12;
    g.dev_gflops      = 100;
    g.row_pad         = 16;
    CHECK(std::fabs(moe_split_finish(counts, 3, sh, g).device_us - (48.0 + 32 + 32) * row / (100 * 1e3)) < 1e-6);
    g.row_pad = 1;
    CHECK(std::fabs(moe_split_finish(counts, 3, sh, g).device_us - (40.0 + 30 + 20) * row / (100 * 1e3)) < 1e-6);
    // Real worker counts: the CPU suffix is packed longest first onto the pool.
    moe_split_rates c1      = r;
    c1.cpu_gflops_worker    = 100;
    const double one_worker = moe_split_finish(counts, 4, sh, c1).host_us;
    c1.cpu_workers          = 4;
    const double four       = moe_split_finish(counts, 4, sh, c1).host_us;
    // Same inputs either way, so the difference is the packing alone: all four experts summed against the longest.
    CHECK(std::fabs((one_worker - four) - (5 + 3 + 2 + 1 - 5) * row / (100 * 1e3)) < 1e-6);
    // A shared copy queue is counted once: with free compute the layer ends when the queue has drained.
    moe_split_rates q   = r;
    q.shared_copy_queue = true;
    q.prep_us           = 7;
    q.scatter_us_row    = 0.25;
    const auto sc       = moe_split_finish(counts, 4, sh, q);
    CHECK(sc.finish_us >= sc.prep_us + sc.copy_queue_us);
    CHECK(
        std::fabs(sc.copy_queue_us - (12.0 * matrix / (10 * 1e3) + 4.0 * (2.0 * 2048 * 111 + 512.0 * 11) / (10 * 1e3) +
                                      4.0 * 3072 * 11 / (10 * 1e3))) < 1e-6);
    moe_split_rates split_q   = q;
    split_q.shared_copy_queue = false;
    CHECK(moe_split_finish(counts, 4, sh, split_q).finish_us <= sc.finish_us);
}

static void test_split_oracle_matches_the_python_mirror() {
    using namespace ggml_sycl;
    // docs/backend/data/qwen4-b70-split-oracle.py --golden prints these, from the same formulas written separately.
    const std::vector<uint32_t> counts = { 40, 30, 20, 10, 5, 3, 2, 1 };
    const double    want[] = { 6818.78, 4685.124, 2563.636, 2313.711814, 2784.810944, 3258.343674, 3733.093203 };
    moe_split_shape sh;
    sh.tokens = 111;
    for (size_t k = 1; k < counts.size(); ++k) {
        CHECK(std::fabs(moe_split_finish(counts, k, sh, split_rates()).finish_us - want[k - 1]) < 1e-3);
    }
}

static void test_split_oracle_asymmetric_rates() {
    using namespace ggml_sycl;
    std::vector<uint32_t> counts;
    CHECK(moe_split_route_counts(split_ids(512), 512, 8, 256, counts));
    moe_split_shape sh;
    sh.tokens              = 512;
    // A cheap link and a slow CPU: the 67% boundary leaves too much on the host, so more experts should be staged.
    moe_split_rates link   = split_rates();
    link.h2d_gbps          = 200;
    link.d2h_gbps          = 200;
    link.cpu_gflops_worker = 2;
    link.stage_hidden      = 0.9;
    const auto more        = moe_split_oracle(counts, sh, link);
    CHECK(more.reason == moe_split_reason::ORACLE);
    CHECK(more.chosen > more.baseline && more.best_us < more.baseline_us);
    // A slow link and a fast CPU: the 67% boundary stages too much, so fewer experts should be staged.
    moe_split_rates cpu   = split_rates();
    cpu.h2d_gbps          = 2;
    cpu.d2h_gbps          = 20;
    cpu.cpu_gflops_worker = 2000;
    cpu.cpu_gbps_worker   = 500;
    const auto fewer      = moe_split_oracle(counts, sh, cpu);
    CHECK(fewer.reason == moe_split_reason::ORACLE);
    CHECK(fewer.chosen < fewer.baseline && fewer.best_us < fewer.baseline_us);
    // A required gain larger than the win keeps the 67% plan; the margin is strict.
    const auto kept = moe_split_oracle(counts, sh, link, more.baseline_us - more.best_us + 1);
    CHECK(kept.reason == moe_split_reason::BASELINE_KEPT && kept.chosen == kept.baseline && kept.best == more.best);
    CHECK(moe_split_oracle(counts, sh, link, more.baseline_us - more.best_us).chosen == more.baseline);
    CHECK(moe_split_oracle(counts, sh, link, more.baseline_us - more.best_us - 1e-6).chosen == more.best);
}

static void test_split_oracle_ties_prefer_the_plan() {
    using namespace ggml_sycl;
    std::vector<uint32_t> counts;
    CHECK(moe_split_route_counts(split_ids(230), 230, 8, 256, counts));
    moe_split_shape sh;
    sh.tokens              = 230;
    // A fixed device cost far above every other term makes every boundary cost the same.
    moe_split_rates flat   = split_rates();
    flat.dev_fixed_us      = 1e30;
    flat.shared_copy_queue = false;
    flat.return_hidden     = 1;
    flat.scatter_us_row    = 0;
    const auto res         = moe_split_oracle(counts, sh, flat);
    for (const double t : res.finish_us) {
        CHECK(t == res.finish_us.front());
    }
    CHECK(res.reason == moe_split_reason::BASELINE_KEPT && res.chosen == res.baseline && res.best == res.baseline);
    // Uniform counts: every boundary ties again, and the 67% prefix of 16 equal experts is 11.
    std::vector<uint32_t> uniform(16, 8);  // 128 rows over 16 experts, 67% prefix = 11 experts
    moe_split_shape       us;
    us.tokens         = 16;
    const auto flat_u = moe_split_oracle(uniform, us, flat);
    CHECK(flat_u.baseline == 11 && flat_u.chosen == 11 && flat_u.best == 11);
}

int main() {
    test_split_oracle_inputs();
    test_split_oracle_unknown_and_malformed();
    test_split_oracle_terms();
    test_split_oracle_matches_the_python_mirror();
    test_split_oracle_asymmetric_rates();
    test_split_oracle_ties_prefer_the_plan();
    test_q8_split_pct_parse();
    test_q8_split_pct_rotation();
    test_q8_split_unset_is_todays_decision();
    test_q8_split_admission_and_executor_agree();
    test_q8_split_line();
    test_hybrid_tail();
    test_hybrid_layer();
    test_graph_split_claims();
    // ---- the stage table's key: (layer << 32) | (expert << 8) | role ----
    const uint64_t k = ggml_sycl::moe_stream_table_key(1, 5, expert_tensor_role::UP);
    CHECK(k == ((1ull << 32) | (5ull << 8) | static_cast<uint64_t>(static_cast<uint8_t>(expert_tensor_role::UP))));
    CHECK(k != ggml_sycl::moe_stream_table_key(1, 5, expert_tensor_role::GATE));
    CHECK(k != ggml_sycl::moe_stream_table_key(1, 6, expert_tensor_role::UP));
    CHECK(k != ggml_sycl::moe_stream_table_key(2, 5, expert_tensor_role::UP));

    // ---- the per-micro-batch index: one scan of the plan, every weight claimed ----
    const placement_plan        plan = make_plan();
    const moe_stream_plan_index idx  = index_of(plan, claims_all);
    CHECK(idx.layers.size() == 4);
    CHECK(layer_info(idx, 3) == nullptr);  // no host expert: skipped, never weighed

    const moe_stream_layer_info * l0 = layer_info(idx, 0);
    CHECK(l0 != nullptr);
    if (l0) {
        CHECK(l0->items.size() == 9);
        const int exp_e[3] = { 1, 5, 6 };
        for (size_t i = 0; i < l0->items.size() && i < 9; ++i) {
            const moe_stream_item & it = l0->items[i];
            CHECK(it.layer == 0 && it.expert_id == exp_e[i / 3] && it.role == kRoles[i % 3]);
            CHECK(it.type == GGML_TYPE_Q4_0 && it.ncols == kCols && it.nrows == kRows);
            CHECK(it.src_bytes == src_bytes());
        }
        // One AOS slot per matrix, read in place by the executor: nothing reorders.
        CHECK(items_all(*l0, moe_stream_staging::AOS_ONLY, moe_stream_consumer::EXECUTOR));
        CHECK(l0->n_host_experts == 3 && l0->n_untriplet == 0 && l0->n_streamable == 9);
        CHECK(l0->role_items[0] == 3 && l0->role_items[1] == 3 && l0->role_items[2] == 3);
        CHECK(l0->host_bytes == 9 * src_bytes());
        CHECK(l0->matrix_bytes_max == src_bytes());  // the AOS bytes a slot holds, not the plan's device size
        CHECK(l0->K == kCols && l0->N == kRows);
        CHECK(l0->host_mix.size() == 1 && l0->host_mix[0].first == GGML_TYPE_Q4_0 &&
              l0->host_mix[0].second == 9 * src_bytes());
    }
    const moe_stream_layer_info * l1 = layer_info(idx, 1);
    CHECK(l1 != nullptr);
    if (l1) {
        CHECK(l1->items.size() == 10 && l1->n_untriplet == 0 && l1->n_streamable == 9);
        CHECK(l1->n_host_experts == 3);  // expert 1's fused entry is the same expert
        CHECK(l1->host_bytes == 9 * src_bytes() + kFused);
    }
    const moe_stream_layer_info * l4 = layer_info(idx, 4);
    CHECK(l4 != nullptr);
    if (l4) {
        CHECK(l4->items.size() == 1 && l4->items[0].staging == moe_stream_staging::NONE && l4->n_host_experts == 1 &&
              l4->n_untriplet == 0);
    }
    CHECK(idx.host_matrices_per_layer_max == 9);
    CHECK(idx.matrix_bytes_max == src_bytes());
    CHECK(idx.role_items_max == 3 && idx.window_slots == 3);
    // Resident on device 0: 24 triplet entries per layer for layers 3 and 4 minus the host ones, 15 for layers 0-2.
    const size_t resident_entries = 3 * (3 * 5) + 3 * 8 + 3 * 7;
    CHECK(idx.resident_expert_bytes == resident_entries * dst_bytes());

    // ---- an item the executor does not claim stages NONE, whatever the device's prompt kernels read (W2) ----
    {
        // No claim: every host item is still listed and the cost model still sees every host byte, but none takes a
        // slot, so no window and no ring.
        const moe_stream_plan_index   unclaimed = index_of(plan, nullptr);
        const moe_stream_layer_info * u0        = layer_info(unclaimed, 0);
        CHECK(u0 != nullptr);
        if (u0) {
            CHECK(u0->items.size() == 9 && u0->n_streamable == 0);
            CHECK(items_all(*u0, moe_stream_staging::NONE, moe_stream_consumer::ROUTE));
            CHECK(u0->n_host_experts == 3 && u0->host_bytes == 9 * src_bytes());
        }
        CHECK(unclaimed.host_matrices_per_layer_max == 0);
        CHECK(unclaimed.matrix_bytes_max == 0 && unclaimed.role_items_max == 0 && unclaimed.window_slots == 0);
        // A predicate that claims no weight builds the same index.
        const moe_stream_plan_index   refused = index_of(plan, claims_none);
        const moe_stream_layer_info * r0      = layer_info(refused, 0);
        CHECK(r0 != nullptr && items_all(*r0, moe_stream_staging::NONE, moe_stream_consumer::ROUTE));
        CHECK(refused.host_matrices_per_layer_max == 0 && refused.window_slots == 0);

        // The claim alone decides: a claimed IQ3_XXS matrix takes one AOS slot of its own bytes. Unclaimed it takes
        // none.
        const moe_stream_plan_index   iq_free    = index_of(make_mixed_plan(), nullptr);
        const moe_stream_plan_index   iq_claimed = index_of(make_mixed_plan(), claims_all);
        const moe_stream_layer_info * i1         = layer_info(iq_claimed, 1);
        const moe_stream_layer_info * f1         = layer_info(iq_free, 1);
        CHECK(i1 != nullptr && f1 != nullptr);
        if (i1 && f1) {
            CHECK(f1->items.size() == 12 && f1->n_streamable == 0);
            CHECK(i1->items.size() == 12 && i1->n_streamable == 12);
            CHECK(items_all(*i1, moe_stream_staging::AOS_ONLY, moe_stream_consumer::EXECUTOR));
            CHECK(f1->n_host_experts == 4 && f1->host_bytes > 0);
        }
        // A slot holds the largest claimed matrix's AOS bytes: the IQ3_XXS device size the plan carries plays no part.
        CHECK(iq_claimed.matrix_bytes_max == std::max(src_bytes(), iq_src_bytes()));
        CHECK(iq_claimed.host_matrices_per_layer_max == 12);
        CHECK(iq_free.host_matrices_per_layer_max == 0 && iq_free.matrix_bytes_max == 0);
    }

    // ---- the claim is asked once per (layer, role), and an unclaimed role of a layer stages NONE ----
    {
        // claims_l0_gate_l2: layer 0's GATE weight and every weight of layer 2. Host experts are 1, 5 and 6.
        claims_probe                probe;
        const moe_stream_plan_index claimed =
            ggml_sycl::moe_stream_plan_index_build(make_plan(), 0, &probe, claims_l0_gate_l2, kWideWindow);
        const moe_stream_layer_info * c0 = layer_info(claimed, 0);
        const moe_stream_layer_info * c1 = layer_info(claimed, 1);
        const moe_stream_layer_info * c2 = layer_info(claimed, 2);
        CHECK(c0 != nullptr && c1 != nullptr && c2 != nullptr);
        if (c0 && c1 && c2) {
            // Layer 1 also lists its fused GATE_UP entry (Task 29d), which no slot holds, so it stages NONE.
            CHECK(c0->items.size() == 9 && c1->items.size() == 10 && c2->items.size() == 9);
            for (const moe_stream_item & it : c0->items) {
                const bool gate = it.role == expert_tensor_role::GATE;
                CHECK(it.staging == (gate ? moe_stream_staging::AOS_ONLY : moe_stream_staging::NONE));
                CHECK(it.consumer == (gate ? moe_stream_consumer::EXECUTOR : moe_stream_consumer::ROUTE));
            }
            CHECK(items_all(*c1, moe_stream_staging::NONE, moe_stream_consumer::ROUTE));
            CHECK(items_all(*c2, moe_stream_staging::AOS_ONLY, moe_stream_consumer::EXECUTOR));
            // Layer 0: the three claimed gates, one slot each; layer 1: nothing; layer 2: all nine.
            CHECK(c0->n_streamable == 3);
            CHECK(c0->role_items[0] == 3 && c0->role_items[1] == 0 && c0->role_items[2] == 0);
            CHECK(c1->n_streamable == 0);
            CHECK(c2->n_streamable == 9);
        }
        CHECK(claimed.host_matrices_per_layer_max == 9 && claimed.role_items_max == 3);
        // Asked once per (layer, role) with a matrix one AOS slot holds, not once per expert: layers 0-2, three roles.
        CHECK(probe.calls == 9);

        // A claimed matrix one AOS slot cannot hold (a zeroed inventory shape) stays NONE, and the claim is not asked
        // for its weight.
        placement_plan zeroed = make_plan();
        for (placement_entry & e : zeroed.entries) {
            if (e.layer_id == 2) {
                e.ne[0] = 0;
            }
        }
        zeroed.build_index();
        claims_probe                zprobe;
        const moe_stream_plan_index z =
            ggml_sycl::moe_stream_plan_index_build(zeroed, 0, &zprobe, claims_l0_gate_l2, kWideWindow);
        const moe_stream_layer_info * z2 = layer_info(z, 2);
        CHECK(z2 != nullptr && z2->items.size() == 9 && z2->n_streamable == 0);
        if (z2) {
            CHECK(items_all(*z2, moe_stream_staging::NONE, moe_stream_consumer::ROUTE));
        }
        CHECK(zprobe.calls == 6);
    }

    // A positive ring geometry, and the default one (no ring).
    ggml_sycl::moe_stream_ring_geometry no_ring;
    ggml_sycl::moe_stream_ring_geometry ring_geo;
    ring_geo.slot_bytes   = 4096;
    ring_geo.region_slots = 3;
    ring_geo.n_slots      = 6;
    ring_geo.bytes        = 6 * 4096;
    claims_probe                partial_probe;
    // Layer 0 claims only its gates, layer 2 every weight (claims_l0_gate_l2).
    const moe_stream_plan_index partial =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, &partial_probe, claims_l0_gate_l2, kWideWindow);
    const moe_stream_plan_index unclaimed = index_of(plan, nullptr);

    // ---- the executor takes a layer's weights whole, or not at all (moe_stream_executor_claims) ----
    {
        const moe_stream_layer_info * c0 = layer_info(idx, 0);
        const moe_stream_layer_info * c1 = layer_info(idx, 1);
        const moe_stream_layer_info * c4 = layer_info(idx, 4);
        const moe_stream_layer_info * p0 = layer_info(partial, 0);
        const moe_stream_layer_info * p2 = layer_info(partial, 2);
        const moe_stream_layer_info * u0 = layer_info(unclaimed, 0);
        CHECK(c0 && c1 && c4 && p0 && p2 && u0);
        if (c0 && c1 && c4 && p0 && p2 && u0) {
            // Every host item claimed for the executor, no untriplet entry, and a ring that can exist.
            CHECK(ggml_sycl::moe_stream_executor_claims(*c0, ring_geo));
            CHECK(ggml_sycl::moe_stream_executor_claims(*p2, ring_geo));
            // No ring can exist: the claim is refused whatever the items say.
            CHECK(!ggml_sycl::moe_stream_executor_claims(*c0, no_ring));
            // A fused GATE_UP entry whose bytes are no whole number of its rows (the ring cannot stage it; layer 1's)
            // keeps the whole layer hybrid.
            CHECK(!ggml_sycl::moe_stream_executor_claims(*c1, ring_geo));
            // Host experts whose only item stages NONE (layer 4: only a fused entry the ring cannot stage).
            CHECK(!ggml_sycl::moe_stream_executor_claims(*c4, ring_geo));
            // One unclaimed role (layer 0's up and down) keeps the layer hybrid, and so does no claim at all.
            CHECK(!ggml_sycl::moe_stream_executor_claims(*p0, ring_geo));
            CHECK(!ggml_sycl::moe_stream_executor_claims(*u0, ring_geo));
            // The geometry-free half, which the ring-unavailable rule asks right after moe_stream_layer_mapped_only.
            CHECK(ggml_sycl::moe_stream_layer_claimed(*c0) && ggml_sycl::moe_stream_layer_claimed(*p2));
            CHECK(!ggml_sycl::moe_stream_layer_claimed(*c1) && !ggml_sycl::moe_stream_layer_claimed(*c4));
            CHECK(!ggml_sycl::moe_stream_layer_claimed(*p0) && !ggml_sycl::moe_stream_layer_claimed(*u0));
            // Each half of an item's claim fails the layer alone: an unstaged item the executor would read, and a
            // staged item the route would read.
            moe_stream_layer_info unstaged = *c0;
            unstaged.items.back().staging  = moe_stream_staging::NONE;
            CHECK(!ggml_sycl::moe_stream_layer_claimed(unstaged));
            moe_stream_layer_info routed = *c0;
            routed.items.back().consumer = moe_stream_consumer::ROUTE;
            CHECK(!ggml_sycl::moe_stream_layer_claimed(routed));
        }
    }

    // ---- GGML_SYCL_MOE_EXEC_DECLINE_LAYER: one layer forced off the executor (llama.cpp-ny6i) ----
    {
        const moe_stream_layer_info * c0 = layer_info(idx, 0);
        CHECK(c0 != nullptr);
        if (c0 != nullptr) {
            test_declined_layer(*c0, ring_geo);
        }
        test_declined_line();
    }

    // ---- which executor runs a prompt op of a layer decided for the CPU (moe_pp_cpu_split_choose) ----
    test_pp_cpu_split();

    // ---- why a layer answered RING_UNAVAILABLE: the first rule that holds, in a fixed order ----
    {
        const auto rule = [](const moe_stream_plan_index & ix, const moe_stream_layer_info * li,
                             const ggml_sycl::moe_stream_ring_geometry & g, bool in_order, bool refused) {
            if (li == nullptr) {
                return std::string("<no layer>");
            }
            return std::string(ggml_sycl::moe_stream_ring_unavailable_rule(ix, *li, g, in_order, refused));
        };
        // A layer the executor does not claim wins over every later rule, the ring and the queue included: no claim at
        // all, a host entry the ring cannot stage, host experts whose only item stages NONE, one role unclaimed.
        CHECK(rule(unclaimed, layer_info(unclaimed, 0), no_ring, false, true) == "executor does not claim");
        CHECK(rule(idx, layer_info(idx, 1), ring_geo, true, false) == "executor does not claim");
        CHECK(rule(idx, layer_info(idx, 4), ring_geo, true, false) == "executor does not claim");
        CHECK(rule(partial, layer_info(partial, 0), ring_geo, true, false) == "executor does not claim");
        // A claimed layer goes on to the index's rules, each reached with one field of a copy cleared.
        const moe_stream_layer_info * c0      = layer_info(idx, 0);
        moe_stream_plan_index         no_host = idx;
        no_host.host_matrices_per_layer_max   = 0;
        CHECK(rule(no_host, c0, no_ring, false, true) == "no host matrices of a streamable type");
        moe_stream_plan_index no_bytes = idx;
        no_bytes.matrix_bytes_max      = 0;
        CHECK(rule(no_bytes, c0, no_ring, true, false) == "no matrix bytes");
        // No executor window (no planned weight slot, or one that holds no expert) sizes no ring either.
        moe_stream_plan_index no_window = idx;
        no_window.window_slots          = 0;
        CHECK(rule(no_window, c0, no_ring, true, false) == "no executor window");
        CHECK(rule(idx, c0, no_ring, true, false) == "ring exceeds an eleventh of resident plus lent expert bytes");
        CHECK(rule(idx, c0, ring_geo, false, false) == "queue not in order");
        CHECK(rule(idx, c0, ring_geo, true, true) == "reserve refused");
        // A layer whose host experts the plan left in their mapping stages none of them, so the executor cannot claim
        // it: the rule names the plan's choice, the cause, ahead of the claim and of every later rule. A layer
        // unclaimed for another reason (layer 1's fused entry) and a claimed layer answer as before.
        placement_plan mapped_plan = make_plan();
        for (placement_entry & e : mapped_plan.entries) {
            if (e.layer_id == 0 && e.expert_id >= 0 && !e.on_device) {
                e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
            }
        }
        const moe_stream_plan_index mapped = index_of(mapped_plan, claims_all);
        CHECK(rule(mapped, layer_info(mapped, 0), ring_geo, true, false) == "host experts left mapped by the plan");
        CHECK(rule(mapped, layer_info(mapped, 0), no_ring, false, true) == "host experts left mapped by the plan");
        CHECK(rule(mapped, layer_info(mapped, 1), ring_geo, true, false) == "executor does not claim");
        CHECK(rule(mapped, layer_info(mapped, 2), ring_geo, true, false) ==
              "region smaller than the largest streamable matrix");
        // One mapped expert among pinned ones: the other two stage, and the plan is still the only cause.
        placement_plan one_mapped = make_plan();
        for (placement_entry & e : one_mapped.entries) {
            if (e.layer_id == 0 && e.expert_id == 5) {
                e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
            }
        }
        const moe_stream_plan_index one = index_of(one_mapped, claims_all);
        CHECK(rule(one, layer_info(one, 0), ring_geo, true, false) == "host experts left mapped by the plan");
        // Expert 5's three matrices are counted as mapped; experts 1 and 6 stage their six for the executor.
        const moe_stream_layer_info * one0 = layer_info(one, 0);
        CHECK(one0 != nullptr && one0->n_mapped_host == 3 && one0->n_streamable == 6);
        // The plan is named only when its backing alone keeps the layer from the executor. With no claim at all, or
        // with layer 0's up and down unclaimed (claims_l0_gate_l2), pinning the experts would not make the executor
        // take the layer, so the claim is the cause; only the matrices the executor would stage are counted.
        const moe_stream_plan_index   mapped_unclaimed = index_of(mapped_plan, nullptr);
        const moe_stream_layer_info * mu0              = layer_info(mapped_unclaimed, 0);
        CHECK(mu0 != nullptr && mu0->n_mapped_host == 0);
        CHECK(rule(mapped_unclaimed, mu0, ring_geo, true, false) == "executor does not claim");
        claims_probe                mapped_partial_probe;
        const moe_stream_plan_index mapped_partial = ggml_sycl::moe_stream_plan_index_build(
            mapped_plan, 0, &mapped_partial_probe, claims_l0_gate_l2, kWideWindow);
        // Asked once per (layer, role) with a matrix one AOS slot holds, mapped ones included: layers 0-2, three roles.
        CHECK(mapped_partial_probe.calls == 9);
        const moe_stream_layer_info * mp0 = layer_info(mapped_partial, 0);
        CHECK(mp0 != nullptr && mp0->n_mapped_host == 3);
        CHECK(rule(mapped_partial, mp0, ring_geo, true, false) == "executor does not claim");
        // A mapped matrix no AOS slot holds (a zeroed inventory shape) is never asked, so it is not counted: pinning
        // its expert would not let the ring stage it, and the claim is the cause.
        placement_plan mapped_unfit_plan = mapped_plan;
        for (placement_entry & e : mapped_unfit_plan.entries) {
            if (e.layer_id == 0 && e.expert_id == 5 && e.expert_role == expert_tensor_role::GATE) {
                e.ne[0] = 0;
            }
        }
        mapped_unfit_plan.build_index();
        const moe_stream_plan_index   mapped_unfit = index_of(mapped_unfit_plan, claims_all);
        const moe_stream_layer_info * mn0          = layer_info(mapped_unfit, 0);
        CHECK(mn0 != nullptr && mn0->items.size() == 9 && mn0->n_mapped_host == 8 && mn0->n_streamable == 0);
        CHECK(rule(mapped_unfit, mn0, ring_geo, true, false) == "executor does not claim");
        // A mapped layer with a fused entry: pinning its experts would still leave the entry the ring cannot stage.
        placement_plan mapped_fused_plan = make_plan();
        for (placement_entry & e : mapped_fused_plan.entries) {
            if (e.layer_id == 1 && e.expert_id >= 0 && !e.on_device) {
                e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
            }
        }
        const moe_stream_plan_index   mapped_fused = index_of(mapped_fused_plan, claims_all);
        const moe_stream_layer_info * mf1          = layer_info(mapped_fused, 1);
        CHECK(mf1 != nullptr && mf1->n_mapped_host == 9 && mf1->n_untriplet == 0);
        CHECK(rule(mapped_fused, mf1, ring_geo, true, false) == "executor does not claim");
        // The helper the rule asks first, directly: true only where the backing alone refuses the layer.
        const moe_stream_layer_info * m0 = layer_info(mapped, 0);
        const moe_stream_layer_info * o0 = layer_info(one, 0);
        const moe_stream_layer_info * m2 = layer_info(mapped, 2);
        CHECK(m0 != nullptr && ggml_sycl::moe_stream_layer_mapped_only(*m0));
        CHECK(o0 != nullptr && ggml_sycl::moe_stream_layer_mapped_only(*o0));
        CHECK(m2 != nullptr && !ggml_sycl::moe_stream_layer_mapped_only(*m2));
        CHECK(mu0 != nullptr && !ggml_sycl::moe_stream_layer_mapped_only(*mu0));
        CHECK(mp0 != nullptr && !ggml_sycl::moe_stream_layer_mapped_only(*mp0));
        CHECK(mf1 != nullptr && !ggml_sycl::moe_stream_layer_mapped_only(*mf1));
        // None of the eight: named anyway, so no ring-unavailable line goes unexplained.
        CHECK(rule(idx, c0, ring_geo, true, false) == "region smaller than the largest streamable matrix");
        CHECK(rule(partial, layer_info(partial, 2), ring_geo, true, false) ==
              "region smaller than the largest streamable matrix");
    }

    // ---- a window's items: one role's host items for the phase's experts, in the experts' order ----
    if (l0) {
        const expert_tensor_role up    = expert_tensor_role::UP;
        // Experts 0 and 7 are resident on device 0: they have no host item, so a window skips them.
        const int32_t            ex[4] = { 0, 1, 5, 7 };
        const auto               win   = ggml_sycl::moe_stream_window_items(*l0, up, ex, 4);
        CHECK(win.size() == 2);
        if (win.size() == 2) {
            CHECK(win[0].expert_id == 1 && win[0].role == up && win[0].layer == 0);
            CHECK(win[1].expert_id == 5 && win[1].role == up);
        }
        // The experts' order, not the plan's.
        const int32_t rev[2] = { 6, 1 };
        const auto    down   = ggml_sycl::moe_stream_window_items(*l0, expert_tensor_role::DOWN, rev, 2);
        CHECK(down.size() == 2 && down[0].expert_id == 6 && down[1].expert_id == 1);
        CHECK(down.size() == 2 && down[0].role == expert_tensor_role::DOWN);
        // A repeated expert is taken once: a window never stages one matrix into two slots.
        const int32_t dup[3] = { 5, 5, 5 };
        CHECK(ggml_sycl::moe_stream_window_items(*l0, up, dup, 3).size() == 1);
        // No experts, or a role with no host item, gives none.
        CHECK(ggml_sycl::moe_stream_window_items(*l0, up, nullptr, 0).empty());
        CHECK(ggml_sycl::moe_stream_window_items(*l0, expert_tensor_role::GATE_UP, ex, 4).empty());
        // An item the executor does not claim (staging NONE) is never in a window: layer 0's up weight is unclaimed
        // under claims_l0_gate_l2, its gate weight claimed.
        const moe_stream_layer_info * p0 = layer_info(partial, 0);
        CHECK(p0 != nullptr);
        if (p0) {
            CHECK(ggml_sycl::moe_stream_window_items(*p0, up, ex, 4).empty());
            CHECK(ggml_sycl::moe_stream_window_items(*p0, expert_tensor_role::GATE, ex, 4).size() == 2);
        }
    }

    // ---- which windows are exposed: copied with no earlier window of the layer to hide under ----
    {
        using ggml_sycl::moe_stream_window_exposed;
        // A layer's first window is exposed whatever its role or phase (GATE phase 0 in the dispatched order GATE, UP,
        // DOWN, or UP phase 0 in a model with no gate): no window prefetches across layers.
        CHECK(moe_stream_window_exposed(3, 2));
        // Every later window of the layer is prefetched under the one before it: the next phase of the role, or phase
        // 0 of the next role at the last phase. UP phase 0 is prefetched under GATE's last phase, so it is not exposed.
        CHECK(!moe_stream_window_exposed(3, 3));
        // A micro-batch's first window is exposed: begin_ubatch resets the last window's layer to -1.
        CHECK(moe_stream_window_exposed(0, -1));
    }

    // ---- a window's id: one per (layer, role, phase), never the no-window sentinel ----
    {
        using ggml_sycl::moe_stream_window_id;
        const expert_tensor_role     g = expert_tensor_role::GATE;
        const expert_tensor_role     u = expert_tensor_role::UP;
        const expert_tensor_role     d  = expert_tensor_role::DOWN;
        const expert_tensor_role     gu = expert_tensor_role::GATE_UP;
        std::unordered_set<uint32_t> ids_seen;
        size_t                       n_ids = 0;
        for (int l : { 0, 1, 47, 511 }) {
            for (expert_tensor_role r : { g, u, d, gu }) {
                for (size_t p : { size_t(0), size_t(1), size_t(4095) }) {
                    const uint32_t w = moe_stream_window_id(l, r, p);
                    CHECK(w != UINT32_MAX);
                    ids_seen.insert(w);
                    ++n_ids;
                }
            }
        }
        CHECK(ids_seen.size() == n_ids);
        CHECK(moe_stream_window_id(2, u, 0) != moe_stream_window_id(2, g, 0));
        CHECK(moe_stream_window_id(2, u, 1) != moe_stream_window_id(3, u, 1));
        CHECK(moe_stream_window_id(2, gu, 0) != moe_stream_window_id(2, d, 0));
    }

    // ---- an item one slot holds as AOS, read in place (c-hmey) ----
    moe_stream_item q{};
    q.type      = GGML_TYPE_Q4_0;
    q.ncols     = kCols;
    q.nrows     = kRows;
    q.src_bytes = src_bytes();
    CHECK(ggml_sycl::moe_stream_item_aos_fits(q, src_bytes()));  // the AOS bytes alone: no SOA side to hold
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(q, src_bytes() - 1));
    moe_stream_item bad = q;
    bad.type            = GGML_TYPE_COUNT;  // the plan's default type: none known
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(bad, 4096));
    moe_stream_item iq = q;
    iq.type            = GGML_TYPE_IQ3_XXS;
    iq.src_bytes       = iq_src_bytes();
    CHECK(ggml_sycl::moe_stream_item_aos_fits(iq, 4096));
    bad      = iq;
    bad.type = GGML_TYPE_COUNT;
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(bad, 4096));
    bad       = iq;
    bad.ncols = 100;  // not whole blocks
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(bad, 4096));
    bad           = iq;
    bad.src_bytes = iq_src_bytes() + 1;  // not the rows' bytes
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(bad, 4096));
    bad       = iq;
    bad.nrows = 0;
    CHECK(!ggml_sycl::moe_stream_item_aos_fits(bad, 4096));

    // ---- a host lease the ring may copy from directly (llama.cpp-9y0p) ----
    alloc_metadata owner{};
    owner.tier      = alloc_tier::HOST_PINNED;
    owner.role      = alloc_role::WEIGHT;
    owner.host_zone = host_zone_id::WEIGHT;
    owner.device    = 0;
    CHECK(ggml_sycl::moe_stream_owner_streamable(owner, 0));
    CHECK(!ggml_sycl::moe_stream_owner_streamable(owner, 1));  // another device's host zone
    alloc_metadata o = owner;
    o.tier           = alloc_tier::DEVICE_VRAM;
    CHECK(!ggml_sycl::moe_stream_owner_streamable(o, 0));
    o           = owner;
    o.host_zone = host_zone_id::COUNT;
    CHECK(!ggml_sycl::moe_stream_owner_streamable(o, 0));
    o      = owner;
    o.role = alloc_role::STAGING;
    CHECK(!ggml_sycl::moe_stream_owner_streamable(o, 0));

    // ---- the rates: seed, then the tuning-cache record where it measured, then the environment ----
    const std::vector<std::pair<ggml_type, size_t>> q4 = {
        { GGML_TYPE_Q4_0, 1000 }
    };
    const moe_exec_rates seed      = ggml_sycl::moe_exec_rates_seed(q4);
    const moe_exec_rates no_record = ggml_sycl::moe_stream_rates_assemble(q4, nullptr, 0.0, nullptr);
    CHECK(near(no_record.h2d_gbps, seed.h2d_gbps));
    CHECK(near(no_record.dev_gflops, seed.dev_gflops) && near(no_record.cpu_gbps, seed.cpu_gbps));
    ggml_sycl_moe_exec_rates_record rec{};
    rec.h2d_gbps                  = 25.0;
    rec.reorder_gbps              = 300.0;
    rec.n_types                   = 1;
    rec.types[0]                  = GGML_TYPE_Q4_0;
    rec.dev_gflops[0]             = 1260.0;
    const moe_exec_rates measured = ggml_sycl::moe_stream_rates_assemble(q4, &rec, 0.0, nullptr);
    CHECK(near(measured.h2d_gbps, 25.0) && near(measured.dev_gflops, 1260.0));
    const std::vector<std::pair<ggml_type, size_t>> mix = {
        { GGML_TYPE_Q4_0,  1000 },
        { GGML_TYPE_MXFP4, 1000 }
    };
    const moe_exec_rates mixed = ggml_sycl::moe_stream_rates_assemble(mix, &rec, 0.0, nullptr);
    CHECK(near(mixed.dev_gflops,
               2000.0 / (1000.0 / 1260.0 + 1000.0 / ggml_sycl::moe_exec_dev_gflops_seed(GGML_TYPE_MXFP4))));
    ggml_sycl_moe_exec_rates_record unmeasured = rec;
    unmeasured.h2d_gbps                        = 0.0;
    const moe_exec_rates fallback              = ggml_sycl::moe_stream_rates_assemble(q4, &unmeasured, 0.0, nullptr);
    CHECK(near(fallback.h2d_gbps, seed.h2d_gbps));
    CHECK(near(ggml_sycl::moe_stream_rates_assemble(q4, &rec, 0.0, fake_env_h2d).h2d_gbps, 31.0));

    // llama.cpp-kp1l: h2d is the record's, else the device's probed rate, else the seed; the override wins over all.
    // No record at all (the tuning cache disabled): the probed rate prices, not the seed.
    const moe_exec_rates probed_only = ggml_sycl::moe_stream_rates_assemble(q4, nullptr, 26.5, nullptr);
    CHECK(near(probed_only.h2d_gbps, 26.5));
    // A record that measured h2d wins over the probed rate.
    CHECK(near(ggml_sycl::moe_stream_rates_assemble(q4, &rec, 26.5, nullptr).h2d_gbps, 25.0));
    // A record without an h2d rate falls to the probed rate, then to the seed when that is not a rate either.
    CHECK(near(ggml_sycl::moe_stream_rates_assemble(q4, &unmeasured, 26.5, nullptr).h2d_gbps, 26.5));
    const double not_rates[] = { 0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity() };
    for (double bad : not_rates) {
        CHECK(near(ggml_sycl::moe_stream_rates_assemble(q4, nullptr, bad, nullptr).h2d_gbps, seed.h2d_gbps));
    }
    // The environment override is applied last: over the record and over the probed rate.
    CHECK(near(ggml_sycl::moe_stream_rates_assemble(q4, nullptr, 26.5, fake_env_h2d).h2d_gbps, 31.0));

    // The record's reorder_gbps is stored for the file format only: no rate moves with it.
    ggml_sycl_moe_exec_rates_record no_reorder = rec;
    no_reorder.reorder_gbps                    = 0.0;
    const moe_exec_rates no_reorder_rates      = ggml_sycl::moe_stream_rates_assemble(q4, &no_reorder, 0.0, nullptr);
    CHECK(near(no_reorder_rates.h2d_gbps, measured.h2d_gbps) && near(no_reorder_rates.cpu_gbps, measured.cpu_gbps) &&
          near(no_reorder_rates.dev_gflops, measured.dev_gflops) &&
          near(no_reorder_rates.cpu_gflops, measured.cpu_gflops));
    CHECK(ggml_sycl::moe_exec_rates_valid(measured) && ggml_sycl::moe_exec_rates_valid(fallback));

    // ---- the predicates begin_layer and executor_claims decide by ----
    // A micro-batch starts at the first op of a prompt, at a layer below the current one, or at the current layer in a
    // new graph. A new graph at a higher layer carries it on: a split micro-batch spans several graph_compute calls.
    CHECK(ggml_sycl::moe_stream_ubatch_starts(false, 3, 3, 7, 7));
    CHECK(ggml_sycl::moe_stream_ubatch_starts(true, 2, 3, 7, 7));
    CHECK(ggml_sycl::moe_stream_ubatch_starts(true, 0, 47, 8, 7));
    CHECK(ggml_sycl::moe_stream_ubatch_starts(true, 3, 3, 8, 7));
    // the layer's later ops
    CHECK(!ggml_sycl::moe_stream_ubatch_starts(true, 3, 3, 7, 7));
    // the next layer in the same graph
    CHECK(!ggml_sycl::moe_stream_ubatch_starts(true, 4, 3, 7, 7));
    // the next layer in the next graph of a split micro-batch
    CHECK(!ggml_sycl::moe_stream_ubatch_starts(true, 16, 15, 8, 7));

    // Bytes move when the layer's decision is RING under any policy but cpu: AUTO follows the cost model and ring
    // forces the choice in moe_exec_weigh (llama.cpp-3460, lifting lead ruling c-3skf).
    moe_exec_decision ring_all;
    ring_all.choice               = moe_exec_choice::RING;
    ring_all.regime               = moe_exec_regime::STREAM_ALL;
    moe_exec_decision ring_routed = ring_all;
    ring_routed.regime            = moe_exec_regime::ROUTED_ONLY;
    moe_exec_decision cpu_routed  = ring_routed;
    cpu_routed.choice             = moe_exec_choice::CPU;
    moe_exec_decision unconsulted;
    CHECK(ggml_sycl::moe_stream_stage_now(ring_all, moe_exec_policy::RING));
    CHECK(ggml_sycl::moe_stream_stage_now(ring_routed, moe_exec_policy::RING));
    CHECK(ggml_sycl::moe_stream_stage_now(ring_all, moe_exec_policy::AUTO));
    CHECK(ggml_sycl::moe_stream_stage_now(ring_routed, moe_exec_policy::AUTO));
    CHECK(!ggml_sycl::moe_stream_stage_now(ring_all, moe_exec_policy::CPU));
    CHECK(!ggml_sycl::moe_stream_stage_now(cpu_routed, moe_exec_policy::AUTO));
    CHECK(!ggml_sycl::moe_stream_stage_now(unconsulted, moe_exec_policy::AUTO));
    CHECK(!ggml_sycl::moe_stream_stage_now(cpu_routed, moe_exec_policy::RING));
    CHECK(!ggml_sycl::moe_stream_stage_now(unconsulted, moe_exec_policy::RING));

    // ---- the staged route's tally (llama.cpp-o9uw): served and refused lookups, and each refusal's cause and detail,
    // which end_prompt traces (plan Task 8: the trace says why) ----
    {
        using ggml_sycl::moe_staged_route_refusal;
        ggml_sycl::moe_staged_route_tally t;
        CHECK(t.served == 0 && t.handed_off == 0 && t.refused == 0 && t.refusals_text().empty());
        t.count(moe_staged_route_refusal::NONE, nullptr);
        t.count(moe_staged_route_refusal::LAYOUT, nullptr);
        t.count(moe_staged_route_refusal::UNSUPPORTED, "local-layout-unsupported");
        t.count(moe_staged_route_refusal::LAYOUT, nullptr);
        // The same detail at another address is the same refusal: details compare by text.
        const char same_reason[] = "local-layout-unsupported";
        t.count(moe_staged_route_refusal::UNSUPPORTED, same_reason);
        t.count(moe_staged_route_refusal::RECIPE, "RECIPE_MISMATCH");
        t.count(moe_staged_route_refusal::RECIPE, "RECIPE_MISSING");
        CHECK(t.served == 1 && t.refused == 6 && t.refusals.size() == 4);
        // An executor handoff (llama.cpp-3460) is neither served nor refused and names no cause: the executor reads
        // the slot itself, so the report's refusals and their WARN do not count it.
        CHECK(t.handed_off == 0);
        t.count_handoff();
        t.count_handoff();
        CHECK(t.handed_off == 2 && t.served == 1 && t.refused == 6 && t.refusals.size() == 4);
        CHECK(t.refusals_text() ==
              "layout=2 unsupported(local-layout-unsupported)=2 recipe(RECIPE_MISMATCH)=1 recipe(RECIPE_MISSING)=1");
        // Every cause has a name of its own.
        const moe_staged_route_refusal all[] = {
            moe_staged_route_refusal::NONE,   moe_staged_route_refusal::CLAIMED, moe_staged_route_refusal::UNSUPPORTED,
            moe_staged_route_refusal::KERNEL, moe_staged_route_refusal::VIEW,    moe_staged_route_refusal::LAYOUT,
            moe_staged_route_refusal::ROUTE,  moe_staged_route_refusal::RECIPE,
        };
        std::unordered_set<std::string> names;
        for (moe_staged_route_refusal r : all) {
            names.insert(ggml_sycl::moe_staged_route_refusal_name(r));
        }
        CHECK(names.size() == sizeof(all) / sizeof(all[0]) && names.count("unknown") == 0);
    }

    // ---- the regions' last uses, by window: what stage_window() refills, window_done() gates and reset_regions()
    // forgets ----
    {
        // The struct is inline and every input below is a constant, so at -O3 the compiler would prove each check true
        // and drop it: a check that cannot fail proves nothing. Every use goes through a fresh read of a volatile
        // pointer instead, so no store before one read is known at the next, and each check runs (its text is in the
        // binary).
        ggml_sycl::moe_stream_region_reads<int> reads;
        ggml_sycl::moe_stream_region_reads<int> * volatile reads_at = &reads;
        const auto rr = [&]() -> ggml_sycl::moe_stream_region_reads<int> & {
            return *reads_at;
        };
        CHECK(rr().window[0] == UINT32_MAX && rr().window[1] == UINT32_MAX);
        CHECK(!rr().read_gate[0] && !rr().read_gate[1]);
        // stage_window(): region 0 holds window 7, region 1 the next window, 8, prefetched; neither has a read gate
        // until the executor's dequants of its window are behind a barrier.
        rr().refill(0, 7);
        rr().refill(1, 8);
        CHECK(rr().window[0] == 7 && rr().window[1] == 8);
        CHECK(!rr().read_gate[0] && !rr().read_gate[1]);
        // window_done(): the executor's barrier behind window 7's dequants gates the region holding window 7.
        rr().window_done(7, 41);
        CHECK(rr().read_gate[0] && *rr().read_gate[0] == 41);
        CHECK(!rr().read_gate[1]);
        // A window no region holds records nothing.
        rr().window_done(9, 42);
        CHECK(rr().read_gate[0] && *rr().read_gate[0] == 41 && !rr().read_gate[1]);
        // Refilled with window 9, region 0 forgets window 7's gate; region 1 keeps its window and takes its own gate.
        rr().refill(0, 9);
        CHECK(rr().window[0] == 9 && !rr().read_gate[0]);
        rr().window_done(8, 43);
        CHECK(rr().read_gate[1] && *rr().read_gate[1] == 43 && !rr().read_gate[0]);
        // A late done of a window no region holds any more records nothing.
        rr().window_done(7, 44);
        CHECK(!rr().read_gate[0] && rr().read_gate[1] && *rr().read_gate[1] == 43);
        // reset_regions(), for a new ring or a torn-down one: no window and no read gate in either region, so a later
        // window_done of a window the old ring held gates nothing.
        rr().reset();
        CHECK(rr().window[0] == UINT32_MAX && rr().window[1] == UINT32_MAX);
        CHECK(!rr().read_gate[0] && !rr().read_gate[1]);
        rr().window_done(9, 45);
        CHECK(!rr().read_gate[0] && !rr().read_gate[1]);
    }

    // ---- a phase holds G_plan experts, its windows the region's slots ----
    test_phase_holds_g_plan_not_the_region(plan);

    // ---- the per-window timing under GGML_SYCL_MOE_EXEC_TRACE=2 ----
    test_window_timing_records_one_record_per_window_only_under_trace();

    // ---- a short reserve asks for a loan of its shortfall, once per micro-batch, until one comes back REFUSED ----
    {
        using ggml_sycl::moe_stream_loan_latch;
        using ggml_sycl::moe_stream_loan_step;
        moe_stream_loan_latch latch;
        moe_stream_loan_latch * volatile latch_at = &latch;

        const auto lt = [&]() -> moe_stream_loan_latch & {
            return *latch_at;
        };

        const size_t      short_by = 3 * 1024 * 1024 + 4096;  // what the WEIGHT zone is short of
        loan_stub_state & st       = *g_loan_at;
        // Micro-batch 1: its four staging layers reach the reserve once, and the one request names the device and the
        // shortfall, not the ring's bytes, and the ring's slot the shortfall is counted in.
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REQUEST);
        CHECK((*g_loan_at).requests == 1 && (*g_loan_at).last_device == 1 && (*g_loan_at).last_bytes == short_by);
        CHECK((*g_loan_at).last_slot_bytes == kLoanSlotBytes);
        // The boundary lent something but the ring is still short (ACCEPTED, the count did not move): micro-batch 2
        // asks again, once.
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REQUEST);
        CHECK((*g_loan_at).requests == 2);
        // The boundary answered BUSY (the runner re-posts it and counts no refusal): micro-batch 3 asks again.
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REQUEST);
        CHECK((*g_loan_at).requests == 3);
        // A refusal on another device is not this ring's.
        ++st.refusals[0];
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REQUEST);
        CHECK((*g_loan_at).requests == 4);
        // The boundary REFUSED the loan: the next micro-batch answers REFUSED once (the caller's one WARN) and asks
        // for none, and neither does any later micro-batch of the prompt.
        ++st.refusals[1];
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REFUSED);
        CHECK((*g_loan_at).requests == 4 && lt().refused);
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::NONE);
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::NONE);
        CHECK((*g_loan_at).requests == 4);
        // end_prompt clears the latch: the next prompt asks again, and a refusal counted before its first ask is not
        // its own.
        lt() = moe_stream_loan_latch();
        CHECK(run_short_ubatch(lt(), 1, short_by, 4) == moe_stream_loan_step::REQUEST);
        CHECK((*g_loan_at).requests == 5 && (*g_loan_at).last_bytes == short_by);
        // A reserve refused for another reason reports no shortfall: nothing to ask for, and the latch is untouched.
        lt() = moe_stream_loan_latch();
        CHECK(run_short_ubatch(lt(), 1, 0, 4) == moe_stream_loan_step::NONE);
        CHECK((*g_loan_at).requests == 5 && !lt().asked);
        // No request hook (a phase no backend op reached): nothing is asked.
        CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(lt(), 1, short_by, kLoanSlotBytes, nullptr,
                                                          stub_loan_refusals, nullptr) == moe_stream_loan_step::NONE);
        CHECK((*g_loan_at).requests == 5 && !lt().asked);
        // No refusal count: a loan is never seen refused, so every short micro-batch asks.
        for (int u = 0; u < 3; ++u) {
            CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(lt(), 0, short_by, 0, stub_request_loan, nullptr,
                                                              nullptr) == moe_stream_loan_step::REQUEST);
        }
        CHECK((*g_loan_at).requests == 8 && (*g_loan_at).last_device == 0);
        CHECK((*g_loan_at).last_slot_bytes == 0);  // a slot size of 0 reaches the backend as is: it counts bytes
    }

    if (failures) {
        std::fprintf(stderr, "test-moe-stream-phase: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-moe-stream-phase: OK\n");
    return 0;
}

// llama.cpp-36j0 Task 7a: the layer stream list is a pure function of the plan, the regime and the ids.
// Host-only: a hand-built 4-layer, 8-expert plan with 3 host experts per layer (1, 5, 6), no queue, no device.
// A test-only reference list is also compared with the production moe_stream_plan_index_build at the end of main.

#include "ggml-sycl/moe-stream-plan.hpp"

#include <cstdio>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using ggml_sycl::expert_tensor_role;
using ggml_sycl::moe_exec_regime;
using ggml_sycl::moe_stream_item;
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

constexpr int    kLayers  = 4;
constexpr int    kExperts = 8;
constexpr size_t kSrc     = 4096;
constexpr size_t kDst     = 4352;

bool is_host(int layer, int expert) {
    return layer != 3 && (expert == 1 || expert == 5 || expert == 6);  // layer 3 has none
}

placement_plan make_plan() {
    placement_plan           plan{};
    const expert_tensor_role roles[3] = { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN };
    const char *             names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            for (int r = 0; r < 3; ++r) {
                const bool host = is_host(l, e);
                plan.entries.push_back({ "blk." + std::to_string(l) + "." + names[r] + ".weight", kSrc, kDst, 0,
                                         placement_priority::MOE_UP, l, e, roles[r], !host, host ? -1 : 0 });
            }
        }
    }
    // Entries the 7a reference never lists: a dense host tensor (expert_id -1), which production does not list either,
    // and a fused host GATE_UP for expert 1, which production lists since Task 29d (see the comparison in main).
    plan.entries.push_back({ "blk.1.attn_q.weight", kSrc, kDst, 0, placement_priority::ATTENTION, 1, -1,
                             expert_tensor_role::UNKNOWN, false, -1 });
    plan.entries.push_back({ "blk.1.ffn_gate_up_exps.weight", kSrc, kDst, 0, placement_priority::MOE_UP, 1, 1,
                             expert_tensor_role::GATE_UP, false, -1 });
    plan.build_index();
    return plan;
}

// Test-only reference list (llama.cpp-8xdz M4): the runtime builds the same list inside moe_stream_plan_index_build,
// which also carries each entry's type, shape and staging. This one is the bare form Task 7a specified, kept here so
// the ordering and the host-only predicate stay testable on a hand-built plan with no device and no kernels.
//
// A gate/up/down entry of `layer` that is planned for the host. Fused GATE_UP host entries are listed by production
// since Task 29d and not by this 7a reference, which stays the bare triplet list; CHUNK_* entries are listed by
// neither. Host entries carry target_device -1 (the planner sets it at placement time), so they serve any device.
bool host_triplet_entry(const ggml_sycl::placement_entry & e, int layer) {
    if (e.expert_id < 0 || e.layer_id != layer || e.on_device) {
        return false;
    }
    return ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role);
}

bool id_listed(const int32_t * ids, size_t n_ids, int expert) {
    for (size_t i = 0; i < n_ids; ++i) {
        if (ids[i] == expert) {
            return true;
        }
    }
    return false;
}

// STREAM_ALL: every host-planned gate/up/down entry of `layer`, in plan.entries order, ids ignored.
// ROUTED_ONLY: the same entries restricted to the experts named in ids, still in plan.entries order.
// Any other regime lists nothing.
std::vector<moe_stream_item> plan_build(const placement_plan & plan,
                                        int                    layer,
                                        moe_exec_regime        regime,
                                        const int32_t *        ids,
                                        size_t                 n_ids) {
    std::vector<moe_stream_item> out;
    if (regime != moe_exec_regime::STREAM_ALL && regime != moe_exec_regime::ROUTED_ONLY) {
        return out;
    }
    for (const ggml_sycl::placement_entry & e : plan.entries) {
        if (!host_triplet_entry(e, layer)) {
            continue;
        }
        if (regime == moe_exec_regime::ROUTED_ONLY && !id_listed(ids, n_ids, e.expert_id)) {
            continue;
        }
        moe_stream_item item{};
        item.layer     = e.layer_id;
        item.expert_id = e.expert_id;
        item.role      = e.expert_role;
        item.src_bytes = e.src_size;
        out.push_back(item);
    }
    return out;
}

// Only gate/up/down triplets are considered (see host_triplet_entry): a layer whose host experts are fused GATE_UP or
// CHUNK_* entries has an empty want list and so answers true without anything staged.
// True iff every distinct id in ids that is host-planned in `layer` has gate, up and down in `staged`.
bool layer_fully_staged(const std::vector<moe_stream_item> & staged,
                        const placement_plan &               plan,
                        int                                  layer,
                        const int32_t *                      ids,
                        size_t                               n_ids) {
    const std::vector<moe_stream_item> want = plan_build(plan, layer, moe_exec_regime::ROUTED_ONLY, ids, n_ids);
    for (const moe_stream_item & w : want) {
        bool found = false;
        for (const moe_stream_item & s : staged) {
            if (s.layer == layer && s.expert_id == w.expert_id && s.role == w.role) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

// The make_plan() layout with each gate/up/down entry typed as one F16 matrix of kSrc bytes, so a claim can stage it
// (moe_stream_plan_index_build gives a matrix a slot only once its rows are whole blocks of src_bytes). F16 makes one
// expert's f16 bytes, ncols x nrows x 2 (one matrix), equal to its src bytes, so the window arithmetic below reads in
// kSrc units.
constexpr int64_t kTypedCols = 64;
constexpr int64_t kTypedRows = static_cast<int64_t>(kSrc) / (2 * kTypedCols);

// down_transposed gives the down entries the transposed shape, kTypedRows x kTypedCols, as a model's down matrix is
// [n_ff, n_embd] against gate/up's [n_embd, n_ff]: the same bytes, each dimension's maximum over the layer larger.
placement_plan make_typed_plan(bool down_transposed = false) {
    placement_plan plan = make_plan();
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.expert_id >= 0 && ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role)) {
            const bool t = down_transposed && e.expert_role == expert_tensor_role::DOWN;
            e.type       = GGML_TYPE_F16;
            e.ne[0]      = t ? kTypedRows : kTypedCols;
            e.ne[1]      = t ? kTypedCols : kTypedRows;
        }
    }
    return plan;
}

// The batched executor claims every weight: each host matrix stages AOS-only, one slot.
bool claims_all(void *, int, expert_tensor_role) {
    return true;
}

// The ring is sized to one executor window, min(role_items_max, G_plan), not to a whole layer's host matrices.
void test_window_sizing() {
    const placement_plan               plan = make_typed_plan();
    // fit = slot / (ncols x nrows x 2, one matrix), G_plan = fit >= 2 ? fit / 2 : fit (the executor's two-buffer
    // rule), capped by group_cap.
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 10 * kSrc;  // fit = 10 -> G_plan = 5
    hints.group_cap         = 0;
    auto idx                = ggml_sycl::moe_stream_plan_index_build(plan, /*device*/ 0, nullptr, claims_all, hints);
    CHECK(idx.host_matrices_per_layer_max == 9);  // a layer has 9 host matrices, one role of it 3
    CHECK(idx.role_items_max == 3);
    CHECK(idx.window_slots == 3);                 // min(3 host items per role, G_plan 5)
    hints.weight_slot_bytes = 4 * kSrc;           // fit = 4 -> G_plan = 2
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 2);
    hints.weight_slot_bytes = 1 * kSrc;  // fit = 1 -> G_plan = 1 (one buffer)
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 1);
    hints.weight_slot_bytes = kSrc - 1;  // fit = 0: the slot holds no expert
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 0);
    hints.weight_slot_bytes = 10 * kSrc;
    hints.group_cap         = 2;  // GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX caps G_plan
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 2);
    hints.group_cap         = 0;
    hints.weight_slot_bytes = 0;  // no planned slot (before the load publishes the inventory): no window, no ring
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 0);
    // Nothing staged (no claim, no prompt kernel): no streamable item, so no window whatever the slot holds.
    hints.weight_slot_bytes = 10 * kSrc;
    idx                     = ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, hints);
    CHECK(idx.role_items_max == 0);
    CHECK(idx.window_slots == 0);
    // The geometry is sized from the window: 2 regions x 3 slots x 4096 (already 256-aligned) = 24576 bytes, against
    // 2 x 9 slots for the whole-layer ring.
    ggml_sycl::moe_stream_plan_index gidx;
    const auto geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &gidx);
    CHECK(geo.region_slots == 3);
    CHECK(geo.n_slots == 6);
    CHECK(geo.bytes == 6 * kSrc);
    CHECK(gidx.window_slots == 3);
    // The per-layer matrix maximum the cost model now reads as its stage unit; layer 3 has no host expert.
    for (int l = 0; l < 3; ++l) {
        CHECK(gidx.layers.count(l) == 1 && gidx.layers.at(l).matrix_bytes_max == kSrc);
    }
    CHECK(gidx.layers.count(3) == 0);
    // The executor's unit is one matrix, ne0 x ne1 x 2 (moe_pp_batched_f16_plan_groups): a down matrix transposed
    // against gate/up is the same 4096 bytes, so fit stays 10 and the window 3. The product of the layer's
    // per-dimension maxima, 64 x 64 x 2, would make fit 5, G_plan 2 and the window 2.
    const placement_plan transposed = make_typed_plan(/*down_transposed*/ true);
    idx                             = ggml_sycl::moe_stream_plan_index_build(transposed, 0, nullptr, claims_all, hints);
    CHECK(idx.role_items_max == 3);
    CHECK(idx.window_slots == 3);
}

// The ring copies only from pinned memory, so a host expert the plan left mapped stages nothing: its layer is not
// claimed and takes no slot. A lent device triplet is read as before.
void test_mapped_host_experts_are_not_staged() {
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 10 * kSrc;

    placement_plan mapped = make_typed_plan();
    for (ggml_sycl::placement_entry & e : mapped.entries) {
        if (e.expert_id >= 0 && !e.on_device) {
            e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
        }
    }
    auto idx = ggml_sycl::moe_stream_plan_index_build(mapped, 0, nullptr, claims_all, hints);
    CHECK(idx.role_items_max == 0);
    CHECK(idx.window_slots == 0);
    CHECK(idx.layers.count(0) == 1 && !ggml_sycl::moe_stream_layer_claimed(idx.layers.at(0)));
    CHECK(ggml_sycl::moe_stream_plan_ring_geometry(mapped, 0, nullptr, claims_all, hints).bytes == 0);

    // A mapping load marks device entries FILE_MAPPED too (their staging source); a lent device triplet is still asked.
    for (ggml_sycl::placement_entry & e : mapped.entries) {
        if (e.on_device) {
            e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
        }
    }
    const std::unordered_set<uint64_t> lend = { ggml_sycl::moe_stream_table_key(3, 0, expert_tensor_role::UNKNOWN) };
    idx = ggml_sycl::moe_stream_plan_index_build(mapped, 0, nullptr, claims_all, hints, &lend);
    CHECK(idx.layers.count(3) == 1 && ggml_sycl::moe_stream_layer_claimed(idx.layers.at(3)));
    CHECK(idx.window_slots == 1);

    // One mapped expert in a pinned layer leaves the layer unclaimed, and the ring is sized over the others.
    placement_plan mixed = make_typed_plan();
    for (ggml_sycl::placement_entry & e : mixed.entries) {
        if (e.layer_id == 0 && e.expert_id == 1) {
            e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
        }
    }
    idx = ggml_sycl::moe_stream_plan_index_build(mixed, 0, nullptr, claims_all, hints);
    CHECK(!ggml_sycl::moe_stream_layer_claimed(idx.layers.at(0)));
    CHECK(ggml_sycl::moe_stream_layer_claimed(idx.layers.at(2)));
    CHECK(idx.window_slots == 3);  // layers 1 and 2's three items per role still size the window
    // The count is of items the executor would stage but for the mapping: claims_all claims each of expert 1's three
    // matrices in layer 0, and layer 2 has none left mapped.
    CHECK(idx.layers.at(0).n_mapped_host == 3);
    CHECK(idx.layers.at(2).n_mapped_host == 0);

    // The control: the same plan with every host expert pinned is claimed, as test_window_sizing sizes it.
    const placement_plan pinned = make_typed_plan();
    idx                         = ggml_sycl::moe_stream_plan_index_build(pinned, 0, nullptr, claims_all, hints);
    CHECK(idx.window_slots == 3);
    CHECK(ggml_sycl::moe_stream_layer_claimed(idx.layers.at(0)));
}

// The ring cap is loan-invariant (llama.cpp-7999, first half of llama.cpp-8p5x): a loan flips device triplets to host,
// so the index's resident bytes fall by the lent bytes L, and the caller hands L back through hints.lent_bytes. The
// geometry sized before the loan is then the geometry sized after it, even where the cap is tight.
void test_ring_cap_is_loan_invariant() {
    placement_plan                     plan = make_typed_plan();
    // A window of G_plan = 2 (fit = 4): every layer with host experts has 3 host items per role, so window_slots is
    // G_plan-capped at 2 and lending one more triplet into layer 0 (4 items per role) does not grow it. A loan that
    // grows window_slots is the second half of llama.cpp-8p5x and out of scope here.
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes     = 4 * kSrc;
    // The ring: 2 regions x 2 slots x 4096 = 16384 bytes. The cap is tight at R = 11 x 16384 = 180224 resident
    // bytes: the lendable triplet (layer 0, expert 0) carries 3 x kDst of them and one layer-3 entry the rest.
    constexpr size_t ring_bytes = 4 * kSrc;
    constexpr size_t resident   = 11 * ring_bytes;
    constexpr size_t lent       = 3 * kDst;
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.expert_id < 0 || !e.on_device) {
            continue;
        }
        const bool lendable = e.layer_id == 0 && e.expert_id == 0;
        const bool anchor   = e.layer_id == 3 && e.expert_id == 0 && e.expert_role == expert_tensor_role::GATE;
        e.dst_size          = lendable ? kDst : anchor ? resident - lent : 0;
    }
    ggml_sycl::moe_stream_plan_index idx;
    const auto before = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &idx);
    CHECK(idx.resident_expert_bytes == resident);
    CHECK(idx.window_slots == 2);
    CHECK(before.region_slots == 2 && before.n_slots == 4 && before.bytes == ring_bytes);

    // Tight: one resident byte fewer refuses the ring.
    placement_plan short_plan = plan;
    for (ggml_sycl::placement_entry & e : short_plan.entries) {
        if (e.layer_id == 3 && e.expert_id == 0 && e.expert_role == expert_tensor_role::GATE) {
            e.dst_size -= 1;
        }
    }
    CHECK(ggml_sycl::moe_stream_plan_ring_geometry(short_plan, 0, nullptr, claims_all, hints).bytes == 0);

    // A sentinel lent_bytes saturates rather than wraps: R + SIZE_MAX would wrap to R - 1 = 180223, and
    // 180223 / 11 = 16383 refuses the ring; clamped to SIZE_MAX the cap admits it.
    ggml_sycl::moe_stream_window_hints sentinel_hints = hints;
    sentinel_hints.lent_bytes                         = SIZE_MAX;
    CHECK(ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, sentinel_hints).bytes == ring_bytes);

    // The loan: the lendable triplet moves to the host (target_device -1, as the transaction's
    // update_expert_placement sets it) and its device bytes come back through hints.lent_bytes.
    placement_plan lent_plan = plan;
    for (ggml_sycl::placement_entry & e : lent_plan.entries) {
        if (e.layer_id == 0 && e.expert_id == 0) {
            e.on_device     = false;
            e.target_device = -1;
        }
    }
    ggml_sycl::moe_stream_window_hints lent_hints = hints;
    lent_hints.lent_bytes                         = lent;
    ggml_sycl::moe_stream_plan_index lidx;
    const auto after = ggml_sycl::moe_stream_plan_ring_geometry(lent_plan, 0, nullptr, claims_all, lent_hints, &lidx);
    CHECK(lidx.resident_expert_bytes == resident - lent);
    CHECK(lidx.role_items_max == 4);
    CHECK(lidx.window_slots == 2);
    CHECK(after.slot_bytes == before.slot_bytes);
    CHECK(after.region_slots == before.region_slots);
    CHECK(after.n_slots == before.n_slots);
    CHECK(after.bytes == before.bytes);
}

// A loan on a load that maps files. Every device entry there reads FILE_MAPPED, its staging source. The transaction
// copies a lent triplet into pinned memory and publishes it as a host entry with that backing, so the index stages it
// as it did when it sized the loan through as_host. Published still FILE_MAPPED, the index would stage nothing for it.
void test_a_lent_triplet_on_a_mapping_load_is_staged() {
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 10 * kSrc;  // fit = 10 -> G_plan = 5
    // The lent triplet's device bytes, counted back as resident as the loan's caller counts them.
    hints.lent_bytes        = 3 * kDst;

    // A ring of the sized window, 2 regions x 4 slots x kSrc, needs 11 times its bytes resident. The anchor, one
    // layer-3 entry, holds that alone, so each geometry below is a real ring and differs only by its window.
    constexpr size_t sized_ring_bytes = 8 * kSrc;
    placement_plan   plan             = make_typed_plan();
    plan.host_backing_maps_files      = true;
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.expert_id >= 0 && e.on_device) {
            e.host_backing = ggml_sycl::placement_host_backing::FILE_MAPPED;
        }
        if (e.layer_id == 3 && e.expert_id == 0 && e.expert_role == expert_tensor_role::GATE) {
            e.dst_size = 11 * sized_ring_bytes;
        }
    }
    const std::unordered_set<uint64_t> as_host{ ggml_sycl::moe_stream_table_key(0, 0, expert_tensor_role::UNKNOWN) };
    ggml_sycl::moe_stream_plan_index   sized;
    const auto                         sized_geo =
        ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &sized, &as_host);
    CHECK(sized.role_items_max == 4);  // layer 0: host experts 1, 5 and 6, and the lent expert 0
    CHECK(sized.window_slots == 4);
    CHECK(ggml_sycl::moe_stream_layer_claimed(sized.layers.at(0)));
    CHECK(sized_geo.bytes == sized_ring_bytes);

    const expert_tensor_role roles[3] = { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN };

    // The control: the flip alone publishes a mapped host triplet. Layer 0 is no longer claimed: the executor's claim
    // counts the triplet as left mapped and stages none of it, so the window falls to the other layers' three.
    placement_plan flipped = plan;
    for (expert_tensor_role role : roles) {
        CHECK(flipped.update_expert_placement(0, 0, role, false, -1));
    }
    ggml_sycl::moe_stream_plan_index unstaged;
    const auto                       unstaged_geo =
        ggml_sycl::moe_stream_plan_ring_geometry(flipped, 0, nullptr, claims_all, hints, &unstaged);
    CHECK(!ggml_sycl::moe_stream_layer_claimed(unstaged.layers.at(0)));
    CHECK(unstaged.layers.at(0).n_mapped_host == 3);
    CHECK(unstaged.window_slots == 3);
    CHECK(unstaged_geo.bytes == 6 * kSrc);

    // The transaction's two steps per member.
    for (expert_tensor_role role : roles) {
        CHECK(plan.update_expert_placement(0, 0, role, false, -1));
        CHECK(plan.set_expert_host_backing(0, 0, role, ggml_sycl::placement_host_backing::PINNED));
    }
    ggml_sycl::moe_stream_plan_index published;
    const auto                       published_geo =
        ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &published);
    CHECK(published.role_items_max == sized.role_items_max);
    CHECK(published.window_slots == sized.window_slots);
    CHECK(ggml_sycl::moe_stream_layer_claimed(published.layers.at(0)));
    CHECK(published_geo.bytes != 0 && published_geo.bytes == sized_geo.bytes);
}

// The loan request's stub hooks: what the phase's short reserve would post to the backend, and the backend's REFUSED
// count, which no case here moves.
struct loan_requests {
    int    n          = 0;
    size_t bytes      = 0;
    size_t slot_bytes = 0;
};

loan_requests g_requests;

void stub_request_loan(int, size_t bytes, size_t slot_bytes) {
    ++g_requests.n;
    g_requests.bytes      = bytes;
    g_requests.slot_bytes = slot_bytes;
}

uint64_t stub_loan_refusals(int) {
    return 0;
}

// The make_typed_plan() layout for the loan sizing. G_plan is 5 (a planned slot of 10 matrices), and
// each host layer has 3 host matrices per role, so the window is 3 and the ring 2 x 3 slots of kSrc = 24576 bytes.
// Every resident matrix charges kDst = 4352 bytes, one slot. The loan walk meets layer 3 first, which is whole on the
// device (bulk-staged, not lendable), then layer 2's resident experts 7, 4, 3, 2, 0: every triplet it lends lands in
// layer 2 and adds one host matrix to each of its roles, widening the window up to G_plan. `anchor_extra` adds device
// bytes to a layer-3 entry, so the cap admits the widest ring (2 x 5 slots = 40960 bytes, 11 x that resident) or, at 0,
// only the first one (300288 resident bytes: 24576 fits under an eleventh, 32768 does not).
constexpr size_t kAnchorExtra = 200000;

placement_plan make_loan_plan(size_t anchor_extra) {
    placement_plan plan = make_typed_plan();
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.layer_id == 3 && e.expert_id == 0 && e.expert_role == expert_tensor_role::GATE) {
            e.dst_size += anchor_extra;
        }
    }
    return plan;
}

ggml_sycl::moe_stream_window_hints loan_hints() {
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 10 * kSrc;  // fit = 10 -> G_plan = 5
    return hints;
}

ggml_sycl::moe_stream_loan_sizer loan_sizer(const placement_plan & plan) {
    ggml_sycl::moe_stream_loan_sizer sizer;
    sizer.plan           = &plan;
    sizer.device         = 0;
    sizer.library_claims = claims_all;
    sizer.hints          = loan_hints();
    sizer.geo            = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, sizer.hints);
    return sizer;
}

// The geometry of `plan` with the first `n_triplets` triplets of layer 2's loan walk flipped to the host, as the
// transaction's update_expert_placement flips them, and their device bytes counted as lent: the ring prepare() would
// rebuild after that loan.
ggml_sycl::moe_stream_ring_geometry geometry_after_loan(
    const placement_plan &                     plan,
    int                                        n_triplets,
    const ggml_sycl::moe_stream_window_hints & base = loan_hints()) {
    const int      walk[5]   = { 7, 4, 3, 2, 0 };
    placement_plan lent_plan = plan;
    size_t         lent      = 0;
    for (ggml_sycl::placement_entry & e : lent_plan.entries) {
        for (int t = 0; t < n_triplets; ++t) {
            if (e.layer_id == 2 && e.expert_id == walk[t] &&
                ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role)) {
                e.on_device     = false;
                e.target_device = -1;
                lent += e.dst_size;
            }
        }
    }
    ggml_sycl::moe_stream_window_hints hints = base;
    hints.lent_bytes                         = lent;
    return ggml_sycl::moe_stream_plan_ring_geometry(lent_plan, 0, nullptr, claims_all, hints);
}

// The loan is sized from the plan it leaves: lending widens the window, so the
// request sized for the reserve's geometry would leave the next micro-batch's ring short again. The request iterates
// to the geometry its own loan leaves.
void test_loan_converges_on_the_post_loan_ring() {
    const placement_plan                   plan  = make_loan_plan(kAnchorExtra);
    const ggml_sycl::moe_stream_loan_sizer sizer = loan_sizer(plan);
    CHECK(sizer.geo.region_slots == 3 && sizer.geo.n_slots == 6 && sizer.geo.slot_bytes == kSrc);

    // No slot held: the reserve is the whole ring short. Its 6 slots take layer 2's experts 7 and 4 (3 slots each),
    // which give layer 2 five host matrices per role: the window becomes G_plan, and the ring 10 slots. The first
    // request no longer funds the ring it leaves.
    CHECK(ggml_sycl::moe_expert_loan_select(plan, 0, 6 * kSrc, kSrc, nullptr).size() == 6);
    const auto first_post = geometry_after_loan(plan, 2);
    CHECK(first_post.region_slots == 5 && first_post.n_slots == 10 && first_post.bytes == 10 * kSrc);

    // Iterated: 10 slots take experts 7, 4, 3 and 2 (12 slots). Layer 2 then has 7 host matrices per role, and the
    // window stays at G_plan: the ring that loan leaves is the ring it was sized for.
    const ggml_sycl::moe_stream_loan_sizing whole = ggml_sycl::moe_stream_loan_size_post_loan(sizer, 6 * kSrc);
    CHECK(whole.converged);
    CHECK(whole.steps == 2);
    CHECK(whole.bytes == 10 * kSrc);
    CHECK(whole.n_triplets == 4);
    CHECK(whole.geo.region_slots == 5 && whole.geo.n_slots == 10 && whole.geo.slot_bytes == kSrc);
    // The overlay sizes what a really flipped plan sizes.
    const auto real_post = geometry_after_loan(plan, 4);
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(whole.geo, real_post));
    // The boundary's loan reselects the same four triplets from the same plan.
    CHECK(ggml_sycl::moe_expert_loan_select(plan, 0, whole.bytes, whole.geo.slot_bytes, nullptr).size() == 12);

    // Five of six slots held: one slot short takes expert 7 alone, which widens the window to 4 and the ring to 8
    // slots. The 5 held slots still count (same slot size), so the second request is 3 slots, which expert 7 funds:
    // the ring stays at 8.
    const ggml_sycl::moe_stream_loan_sizing held = ggml_sycl::moe_stream_loan_size_post_loan(sizer, kSrc);
    CHECK(held.converged);
    CHECK(held.steps == 2);
    CHECK(held.bytes == 3 * kSrc);
    CHECK(held.n_triplets == 1);
    CHECK(held.geo.region_slots == 4 && held.geo.n_slots == 8);
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(held.geo, geometry_after_loan(plan, 1)));

    // Through the short reserve's loan step: the converged request, counted in that geometry's slots.
    g_requests = loan_requests();
    ggml_sycl::moe_stream_loan_latch latch;
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, 6 * kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::REQUEST);
    CHECK(g_requests.n == 1 && g_requests.bytes == 10 * kSrc && g_requests.slot_bytes == kSrc);
    CHECK(latch.asked && !latch.refused && !latch.unconverged);

    // A loan that leaves the window where it was converges at once, with the reserve's own shortfall: G_plan is capped
    // at 2 before and after the loan, so the window cannot move.
    ggml_sycl::moe_stream_loan_sizer capped = sizer;
    capped.hints.weight_slot_bytes          = 4 * kSrc;  // fit = 4 -> G_plan = 2
    capped.geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, capped.hints);
    CHECK(capped.geo.n_slots == 4);
    const ggml_sycl::moe_stream_loan_sizing flat = ggml_sycl::moe_stream_loan_size_post_loan(capped, 2 * kSrc);
    CHECK(flat.converged && flat.steps == 1 && flat.bytes == 2 * kSrc && flat.n_triplets == 1);
}

// A loan can leave a SMALLER ring in the same slot size: a lent matrix whose f16 expert is larger than every host one
// lowers G_plan, and with it the window. That ring fits in the room the request frees, so the sizing converges at
// once and the request stays the one sized for the target; the geometry is the smaller ring prepare() reserves.
void test_loan_into_a_smaller_ring_is_covered() {
    placement_plan plan = make_loan_plan(kAnchorExtra);
    // Layer 2's expert 7, the walk's first lendable triplet, as Q4_0 matrices of 64 x 112: 2 blocks of 18 bytes a
    // row, 4032 source bytes, so one kSrc slot still holds it and the largest matrix stays kSrc; but 14336 f16 bytes,
    // so the planned slot of 10 x kSrc fits 2 of them and G_plan drops from 5 to 1 once it is a host matrix.
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.layer_id == 2 && e.expert_id == 7 && ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role)) {
            e.type     = GGML_TYPE_Q4_0;
            e.ne[0]    = 64;
            e.ne[1]    = 112;
            e.src_size = 112 * ggml_row_size(GGML_TYPE_Q4_0, 64);
        }
    }
    const ggml_sycl::moe_stream_loan_sizer sizer = loan_sizer(plan);
    CHECK(sizer.geo.region_slots == 3 && sizer.geo.n_slots == 6 && sizer.geo.slot_bytes == kSrc);
    CHECK(sizer.geo.bytes == 6 * kSrc);

    // The whole ring short: 6 slots take experts 7 and 4. Layer 2 then has 5 host matrices per role, but G_plan is 1,
    // so the ring the loan leaves is 2 slots of kSrc, smaller than the 6 it was sized for.
    const ggml_sycl::moe_stream_loan_sizing whole = ggml_sycl::moe_stream_loan_size_post_loan(sizer, 6 * kSrc);
    CHECK(whole.converged);
    CHECK(whole.steps == 1);
    CHECK(whole.bytes == sizer.geo.bytes);
    CHECK(whole.n_triplets == 2);
    CHECK(whole.geo.slot_bytes == kSrc && whole.geo.region_slots == 1 && whole.geo.n_slots == 2);
    CHECK(whole.geo.bytes == 2 * kSrc);
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(whole.geo, geometry_after_loan(plan, 2)));

    // Through the short reserve's loan step: the request is the target's, in its slot size.
    g_requests = loan_requests();
    ggml_sycl::moe_stream_loan_latch latch;
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, 6 * kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::REQUEST);
    CHECK(g_requests.n == 1 && g_requests.bytes == 6 * kSrc && g_requests.slot_bytes == kSrc);
    CHECK(latch.asked && !latch.refused && !latch.unconverged);
}

// A loan whose first triplet is larger than a slot moves the ring to a larger slot size. The reserve's held slots were
// cut in the old size, so they credit nothing in the new one: the next request is the whole new ring.
void test_loan_into_a_larger_slot_credits_no_held_slot() {
    placement_plan plan = make_loan_plan(1000000);  // resident room for the 8-slot ring of 2 x kSrc slots below
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.layer_id != 2 || !ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role) || !e.on_device) {
            continue;
        }
        // Each resident layer-2 matrix charges 2 x kDst = 8704 bytes: 2 slots of kSrc, 1 slot of 2 x kSrc.
        e.dst_size         = 2 * kDst;
        e.vram_charge_size = 2 * kDst;
        if (e.expert_id == 7) {
            // The walk's first lendable triplet as F16 matrices of 64 x 64: 2 x kSrc source and f16 bytes.
            e.ne[0]    = 64;
            e.ne[1]    = 64;
            e.src_size = 2 * kSrc;
        }
    }
    ggml_sycl::moe_stream_loan_sizer sizer = loan_sizer(plan);

    // A planned slot of 20 matrices of kSrc and a group cap of 4: G_plan is 4 before the loan (fit 20) and after it
    // (fit 10), so only the role counts and the slot size move the ring.
    sizer.hints.weight_slot_bytes = 20 * kSrc;
    sizer.hints.group_cap         = 4;
    sizer.geo                     = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, sizer.hints);
    CHECK(sizer.geo.region_slots == 3 && sizer.geo.n_slots == 6 && sizer.geo.slot_bytes == kSrc);

    // One slot short, five held. Step 1 asks for that one kSrc slot, which expert 7 funds alone (2 slots a matrix);
    // lent, it is a host matrix of 2 x kSrc, so the ring it leaves is 2 x 4 slots of 2 x kSrc. Step 2 asks for all 8
    // of them: the held slots are kSrc wide, not 2 x kSrc, and credit nothing. Experts 7, 4 and 3 (one slot a matrix)
    // fund that ring and leave the same one.
    const auto first_post = geometry_after_loan(plan, 1, sizer.hints);
    CHECK(first_post.slot_bytes == 2 * kSrc && first_post.region_slots == 4 && first_post.n_slots == 8);
    const ggml_sycl::moe_stream_loan_sizing held = ggml_sycl::moe_stream_loan_size_post_loan(sizer, kSrc);
    CHECK(held.converged);
    CHECK(held.steps == 2);
    CHECK(held.bytes == static_cast<size_t>(first_post.n_slots) * first_post.slot_bytes);
    CHECK(held.n_triplets == 3);
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(held.geo, first_post));
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(held.geo, geometry_after_loan(plan, 3, sizer.hints)));

    // Through the short reserve's loan step: the whole new ring, in its slot size.
    g_requests = loan_requests();
    ggml_sycl::moe_stream_loan_latch latch;
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::REQUEST);
    CHECK(g_requests.n == 1 && g_requests.bytes == 16 * kSrc && g_requests.slot_bytes == 2 * kSrc);
}

// A ring in another slot size is not comparable by bytes, so one that did not grow is refused, not covered: here the
// lent matrix is wider than a slot and, as Q8_0, its f16 expert is larger again, which drops G_plan to 2.
void test_loan_into_another_slot_size_that_does_not_grow_is_refused() {
    placement_plan plan = make_loan_plan(kAnchorExtra);
    for (ggml_sycl::placement_entry & e : plan.entries) {
        if (e.layer_id == 2 && e.expert_id == 7 && ggml_sycl::detail::moe_expert_role_is_triplet(e.expert_role)) {
            // Q8_0 matrices of 64 x 64: 2 blocks of 34 bytes a row, 4352 source bytes (one 4352-byte slot, 17 x the
            // 256-byte alignment), but 8192 f16 bytes, so the planned slot of 10 x kSrc fits 5 and G_plan is 2.
            e.type     = GGML_TYPE_Q8_0;
            e.ne[0]    = 64;
            e.ne[1]    = 64;
            e.src_size = 64 * ggml_row_size(GGML_TYPE_Q8_0, 64);
        }
    }
    const ggml_sycl::moe_stream_loan_sizer sizer = loan_sizer(plan);
    CHECK(sizer.geo.n_slots == 6 && sizer.geo.slot_bytes == kSrc && sizer.geo.bytes == 6 * kSrc);

    // The whole ring short takes experts 7 and 4: the ring they leave is 2 x 2 slots of 4352 bytes, smaller than the
    // 6 x kSrc target in bytes but in another slot size.
    const ggml_sycl::moe_stream_loan_sizing whole = ggml_sycl::moe_stream_loan_size_post_loan(sizer, 6 * kSrc);
    CHECK(!whole.converged);
    CHECK(whole.steps == 1);
    CHECK(whole.geo.slot_bytes == 4352 && whole.geo.n_slots == 4 && whole.geo.bytes == 4 * 4352);
    CHECK(ggml_sycl::moe_stream_ring_geometry_same(whole.geo, geometry_after_loan(plan, 2)));

    g_requests = loan_requests();
    ggml_sycl::moe_stream_loan_latch latch;
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, 6 * kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::REFUSED);
    CHECK(g_requests.n == 0);
    CHECK(latch.refused && latch.unconverged && !latch.asked);
    CHECK(latch.sizing_steps == 1 && latch.post_slots == 4 && latch.post_bytes == 4 * 4352);
}

// No loan converges when the ring it leaves exceeds the cap: the cap does not move with the loan (lent bytes count
// back as resident), but the ring widens. The sizing refuses, the short reserve's loan step answers REFUSED once and
// asks for nothing, and the latch holds for the prompt, as for a loan the boundary refused.
void test_loan_whose_post_loan_ring_exceeds_the_cap_is_refused() {
    const placement_plan                   plan  = make_loan_plan(0);
    const ggml_sycl::moe_stream_loan_sizer sizer = loan_sizer(plan);
    // 300288 resident bytes: the 24576-byte ring fits under an eleventh (27298), the 32768-byte one does not.
    CHECK(sizer.geo.n_slots == 6 && sizer.geo.bytes == 6 * kSrc);
    CHECK(geometry_after_loan(plan, 1).n_slots == 0);

    const ggml_sycl::moe_stream_loan_sizing whole = ggml_sycl::moe_stream_loan_size_post_loan(sizer, 6 * kSrc);
    CHECK(!whole.converged);
    CHECK(whole.steps == 1);
    CHECK(whole.geo.n_slots == 0);
    const ggml_sycl::moe_stream_loan_sizing held = ggml_sycl::moe_stream_loan_size_post_loan(sizer, kSrc);
    CHECK(!held.converged && held.steps == 1);

    g_requests = loan_requests();
    ggml_sycl::moe_stream_loan_latch latch;
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, 6 * kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::REFUSED);
    CHECK(g_requests.n == 0);
    CHECK(latch.refused && latch.unconverged && !latch.asked);
    // The reason the WARN prints: one step, and a post-loan ring of 0 slots, over the cap.
    CHECK(latch.sizing_steps == 1 && latch.post_slots == 0 && latch.post_bytes == 0);
    // Once per prompt: later short micro-batches ask nothing and answer NONE.
    CHECK(ggml_sycl::moe_stream_loan_on_short_reserve(latch, 0, 6 * kSrc, kSrc, stub_request_loan, stub_loan_refusals,
                                                      &sizer) == ggml_sycl::moe_stream_loan_step::NONE);
    CHECK(g_requests.n == 0);

    // Nothing to size (no plan, no ring, or nothing short) converges to nothing, before any step.
    ggml_sycl::moe_stream_loan_sizer no_plan = sizer;
    no_plan.plan                             = nullptr;

    const ggml_sycl::moe_stream_loan_sizing planless = ggml_sycl::moe_stream_loan_size_post_loan(no_plan, 6 * kSrc);
    CHECK(!planless.converged && planless.steps == 0);
    ggml_sycl::moe_stream_loan_sizer no_ring = sizer;
    no_ring.geo                              = {};

    const ggml_sycl::moe_stream_loan_sizing ringless = ggml_sycl::moe_stream_loan_size_post_loan(no_ring, 6 * kSrc);
    CHECK(!ringless.converged && ringless.steps == 0);
    const ggml_sycl::moe_stream_loan_sizing nothing_short = ggml_sycl::moe_stream_loan_size_post_loan(sizer, 0);
    CHECK(!nothing_short.converged && nothing_short.steps == 0);
}

// One routed-expert member planned on device 0 in `layout`, charged its own staged bytes as the planner first builds
// it.
ggml_sycl::placement_entry slot_member(int                layer,
                                       int                expert,
                                       expert_tensor_role role,
                                       ggml_type          type,
                                       int64_t            ncols,
                                       size_t             bytes,
                                       ggml_layout_mode   layout = GGML_LAYOUT_AOS) {
    ggml_sycl::placement_entry e("blk.0.ffn_exps.weight", bytes, bytes, 0, placement_priority::MOE_UP, layer, expert,
                                 role, true, 0);
    e.type              = type;
    e.ne[0]             = ncols;
    e.layout            = layout;
    const size_t staged = ggml_sycl::staged_expert_bytes(layout, type, ncols, bytes);
    e.vram_charge_size  = ggml_sycl::placement_vram_charge_bytes(staged != 0 ? staged : bytes);
    return e;
}

constexpr expert_tensor_role kGate = expert_tensor_role::GATE;
constexpr expert_tensor_role kUp   = expert_tensor_role::UP;
constexpr expert_tensor_role kDown = expert_tensor_role::DOWN;

// A 640 x 2560 IQ4_NL expert (gate and up 921600 bytes, down 921816 staged), a Q4_K gate and up beside a Q5_K down, and
// an IQ4_NL expert whose down is SOA.
ggml_sycl::placement_entry_store slot_triplets() {
    ggml_sycl::placement_entry_store entries;
    entries.push_back(slot_member(0, 0, kGate, GGML_TYPE_IQ4_NL, 2560, 921600));
    entries.push_back(slot_member(0, 0, kUp, GGML_TYPE_IQ4_NL, 2560, 921600));
    entries.push_back(slot_member(0, 0, kDown, GGML_TYPE_IQ4_NL, 640, 921600));
    entries.push_back(slot_member(0, 1, kGate, GGML_TYPE_Q4_K, 2048, 589824));
    entries.push_back(slot_member(0, 1, kUp, GGML_TYPE_Q4_K, 2048, 589824));
    entries.push_back(slot_member(0, 1, kDown, GGML_TYPE_Q5_K, 512, 720896));
    entries.push_back(slot_member(0, 2, kGate, GGML_TYPE_IQ4_NL, 2560, 921600));
    entries.push_back(slot_member(0, 2, kUp, GGML_TYPE_IQ4_NL, 2560, 921600));
    entries.push_back(slot_member(0, 2, kDown, GGML_TYPE_IQ4_NL, 640, 921600, GGML_LAYOUT_SOA));
    return entries;
}

// The planner charges each member of a triplet with a slot the slot, and leaves a triplet the slot would pad past 1/128
// (mixed quant types) or whose member does not stage as AOS at each member's own charge.
void test_charge_expert_slots_takes_the_slot_only_where_nearly_free() {
    ggml_sycl::placement_entry_store        entries = slot_triplets();
    std::vector<size_t>                     own;
    for (const ggml_sycl::placement_entry & e : entries) {
        own.push_back(e.vram_charge_size);
    }
    CHECK(own[0] == 921600 && own[2] == 921856);
    CHECK(ggml_sycl::placement_entries_charge_expert_slots(entries) == 1);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(entries[i].vram_charge_size == 921856);
    }
    for (size_t i = 3; i < entries.size(); ++i) {
        CHECK(entries[i].vram_charge_size == own[i]);
    }
}

// After a layout pass reset a member's charge to its own size (or left it 0, read as its dst_size's charge), the
// re-charge gives the triplet its slot again and reports each changed entry with its charge before and after.
void test_recharge_reports_each_changed_charge() {
    ggml_sycl::placement_entry_store entries = slot_triplets();
    ggml_sycl::placement_entries_charge_expert_slots(entries);
    entries[0].vram_charge_size = 921600;
    entries[1].vram_charge_size = 0;
    const std::vector<ggml_sycl::placement_charge_change> changes =
        ggml_sycl::placement_entries_recharge_expert_slots(entries);
    CHECK(changes.size() == 2);
    if (changes.size() == 2) {
        CHECK(changes[0].index == 0 && changes[0].old_charge == 921600 && changes[0].new_charge == 921856);
        CHECK(changes[1].index == 1 && changes[1].old_charge == 921600 && changes[1].new_charge == 921856);
    }
    CHECK(entries[0].vram_charge_size == 921856 && entries[1].vram_charge_size == 921856);
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots(entries).empty());
}

// One device's totals move by one charge change: a larger charge takes room (and past the budget still charges it,
// spends what is left and returns the excess), a smaller one gives room back, and no total wraps.
void test_charge_move() {
    size_t remaining = 1000;
    size_t device    = 5000;
    size_t weight    = 7000;
    size_t vram      = 9000;
    CHECK(ggml_sycl::placement_charge_move(100, 300, remaining, device, weight, vram) == 0);
    CHECK(remaining == 800 && device == 5200 && weight == 7200 && vram == 9200);
    CHECK(ggml_sycl::placement_charge_move(100, 1300, remaining, device, weight, vram) == 400);
    CHECK(remaining == 0 && device == 6400 && weight == 8400 && vram == 10400);
    CHECK(ggml_sycl::placement_charge_move(300, 100, remaining, device, weight, vram) == 0);
    CHECK(remaining == 200 && device == 6200 && weight == 8200 && vram == 10200);
    CHECK(ggml_sycl::placement_charge_move(500, 500, remaining, device, weight, vram) == 0);
    CHECK(remaining == 200 && device == 6200 && weight == 8200 && vram == 10200);
    size_t small_remaining = 0;
    size_t small_device    = 50;
    size_t small_weight    = 60;
    size_t small_vram      = 70;
    CHECK(ggml_sycl::placement_charge_move(200, 0, small_remaining, small_device, small_weight, small_vram) == 0);
    CHECK(small_remaining == 200 && small_device == 0 && small_weight == 0 && small_vram == 0);
}

// A layout pass moves a slotted triplet's gate out of AOS, charging it its new layout's size: the triplet has no slot
// now, so its AOS members go back to their own charge. The up member gives its slot back (921856 -> 921600); the down
// member's own charge rounds to the slot already, so it does not change. A second re-charge changes nothing.
void test_recharge_gives_back_a_lost_slot() {
    ggml_sycl::placement_entry_store entries = slot_triplets();
    ggml_sycl::placement_entries_charge_expert_slots(entries);
    CHECK(entries[1].vram_charge_size == 921856);
    entries[0].layout           = GGML_LAYOUT_SOA;
    entries[0].vram_charge_size = 950272;
    const std::vector<ggml_sycl::placement_charge_change> changes =
        ggml_sycl::placement_entries_recharge_expert_slots(entries);
    CHECK(changes.size() == 1);
    if (changes.size() == 1) {
        CHECK(changes[0].index == 1 && changes[0].old_charge == 921856 && changes[0].new_charge == 921600);
    }
    CHECK(entries[0].vram_charge_size == 950272 && entries[1].vram_charge_size == 921600);
    CHECK(entries[2].vram_charge_size == 921856);
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots(entries).empty());
}

// The accounted re-charge moves the totals of the device each changed entry is on, found by its target device among
// the devices given: a device with no per-device total (a single-device plan) still moves its remaining room and the
// plan's totals, and an entry on the host or on a device not given moves nothing.
void test_recharge_on_moves_the_target_devices_room() {
    ggml_sycl::placement_entry_store entries = slot_triplets();
    for (size_t i = 3; i < 6; ++i) {
        entries[i].target_device = 1;
    }
    for (size_t i = 6; i < 9; ++i) {
        entries[i].on_device = false;
    }
    ggml_sycl::placement_entry_store plus = slot_triplets();
    for (ggml_sycl::placement_entry & e : plus) {
        e.layer_id      = 1;
        e.target_device = 7;
    }
    for (const ggml_sycl::placement_entry & e : std::as_const(plus)) {
        entries.push_back(e);
    }
    entries[3].vram_charge_size = 1000000;  // the mixed triplet on device 1 was charged more than its own size
    entries[6].vram_charge_size = 1;        // a host member's charge moves no device total

    size_t remaining0 = 10000;
    size_t vram0      = 50000000;
    size_t remaining1 = 20000;
    size_t vram1      = 60000000;
    size_t weight     = 70000000;
    size_t vram       = 80000000;

    const std::vector<ggml_sycl::placement_recharge_device> devices = {
        { 1, &remaining1, &vram1  },
        { 0, &remaining0, nullptr },
    };
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots_on(entries, devices, weight, vram) == 0);
    // Device 0: gate and up take the slot, 256 bytes each.
    CHECK(remaining0 == 10000 - 512 && vram0 == 50000000);
    // Device 1: the mixed gate gives back what it was charged past its own size.
    CHECK(remaining1 == 20000 + (1000000 - 589824) && vram1 == 60000000 - (1000000 - 589824));
    CHECK(weight == 70000000 + 512 - (1000000 - 589824) && vram == 80000000 + 512 - (1000000 - 589824));
    // Device 7 is not given: its slotted triplet is charged the slot and moves no total.
    CHECK(entries[9].vram_charge_size == 921856 && entries[10].vram_charge_size == 921856);

    // Past a device's remaining room the slot is still charged, and the excess is returned.
    ggml_sycl::placement_entry_store        tight           = slot_triplets();
    size_t                                  remaining_tight = 300;
    size_t                                  weight_tight    = 0;
    size_t                                  vram_tight      = 0;

    const std::vector<ggml_sycl::placement_recharge_device> tight_devices = {
        { 0, &remaining_tight, nullptr },
    };
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots_on(tight, tight_devices, weight_tight, vram_tight) == 212);
    CHECK(remaining_tight == 0 && weight_tight == 512 && vram_tight == 512);
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots_on(tight, tight_devices, weight_tight, vram_tight) == 0);

    // A triplet that loses its slot gives the room back: its gate leaves AOS, and the up member's 256 bytes return.
    tight[0].layout           = GGML_LAYOUT_SOA;
    tight[0].vram_charge_size = 921856;
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots_on(tight, tight_devices, weight_tight, vram_tight) == 0);
    CHECK(remaining_tight == 256 && weight_tight == 256 && vram_tight == 256);
    CHECK(tight[1].vram_charge_size == 921600);
    CHECK(ggml_sycl::placement_entries_recharge_expert_slots_on(tight, tight_devices, weight_tight, vram_tight) == 0);
    CHECK(remaining_tight == 256);
}

// A role met twice in one (layer, expert) is resolved as the plan's index resolves it (find_expert_entry keeps the
// first): the triplet's slot is the first entries', and each of them is charged it. The load resolves a repeat by name
// too, so it stages the repeat as its member, with the member's layout and device. A repeat with its member's layout
// and device is charged what the load stages: here a later, smaller AOS gate is charged the slot. A repeat in another
// layout or on another device is a known gap: its charge stays on its own layout and device, and the planner warns
// for it (placement_entries_repeats_off_their_member). Here the first down is AOS with a tail, so the triplet has a
// slot, and a later SOA down keeps its own SOA charge although the load stages the AOS member at the slot.
void test_charge_expert_slots_resolves_a_duplicated_role_by_its_first_entry() {
    ggml_sycl::placement_entry_store entries = slot_triplets();
    entries.resize(3);
    entries.push_back(slot_member(0, 0, kDown, GGML_TYPE_IQ4_NL, 640, 921600, GGML_LAYOUT_SOA));
    entries.push_back(slot_member(0, 0, kGate, GGML_TYPE_IQ4_NL, 2560, 460800));
    entries.push_back(slot_member(0, 0, kUp, GGML_TYPE_IQ4_NL, 2560, 921600));
    entries.back().target_device = 1;

    const size_t soa_charge = entries[3].vram_charge_size;
    CHECK(entries[4].vram_charge_size == 460800);
    CHECK(ggml_sycl::placement_entries_charge_expert_slots(entries) == 1);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(entries[i].vram_charge_size == 921856);
    }
    CHECK(entries[4].vram_charge_size == 921856);
    // The known gap the planner warns for: the SOA repeat keeps its own charge.
    CHECK(entries[3].vram_charge_size == soa_charge);
    // The warning names each repeat off its member, by layout (the SOA down) or by device (the up on device 1), and
    // not the gate that matches its member.
    const auto off = ggml_sycl::placement_entries_repeats_off_their_member(entries);
    CHECK(off.size() == 2);
    CHECK(off.size() == 2 && off[0].member == &entries[2] && off[0].repeat == &entries[3]);
    CHECK(off.size() == 2 && off[1].member == &entries[1] && off[1].repeat == &entries[5]);
    // The load's own lookup agrees: the indexed plan gives the triplet the first entries' slot.
    placement_plan plan{};
    plan.entries = entries;
    plan.build_index();
    CHECK(ggml_sycl::moe_expert_triplet_slot_bytes(plan, 0, 0) == 921856);
}

const char * const kBulkNames[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                     "blk.0.ffn_down_exps.weight" };

// Four IQ4_NL experts of one layer, each a (gate, up, down) triplet named as a model's tensors are, planned AOS on
// `device`. A down of 640 columns carries a row-padding tail, so each triplet's slot (921856) passes its members'
// staged bytes; with 2560 columns none does, and the slot is each member's own size (921600). With `alternate`, each
// entry also carries one alternate of that layout on device 0.
placement_plan bulk_plan(int64_t          down_cols,
                         int              device,
                         bool             alternate        = false,
                         ggml_layout_mode alternate_layout = GGML_LAYOUT_AOS) {
    placement_plan           plan{};
    const expert_tensor_role roles[3] = { kGate, kUp, kDown };
    for (int e = 0; e < 4; ++e) {
        for (int r = 0; r < 3; ++r) {
            ggml_sycl::placement_entry m =
                slot_member(0, e, roles[r], GGML_TYPE_IQ4_NL, r == 2 ? down_cols : 2560, 921600);
            m.name          = kBulkNames[r];
            m.target_device = device;
            if (alternate) {
                ggml_sycl::placement_alternate_layout alt;
                alt.layout        = alternate_layout;
                alt.target_device = 0;
                m.alternate_layouts.push_back(alt);
            }
            plan.entries.push_back(m);
        }
    }
    plan.build_index();
    return plan;
}

// The load's bulk copy stages every expert of a tensor at one stride, its staged bytes, so it declines an AOS tensor
// whose triplets have a slot past that stride and stages it expert by expert, each at its slot: each such expert can
// be lent. The answer follows the layout the load stages, the alternate's for a tensor staged through its alternates.
void test_bulk_staged_mirrors_the_slot_stride_decline() {
    const placement_plan padded  = bulk_plan(640, 0);
    const placement_plan aligned = bulk_plan(2560, 0);
    const placement_plan alt_aos = bulk_plan(640, 1, true);
    const placement_plan alt_soa = bulk_plan(640, 1, true, GGML_LAYOUT_SOA);
    for (const char * name : kBulkNames) {
        CHECK(!ggml_sycl::detail::moe_loan_tensor_bulk_staged(padded, name, 0));
        CHECK(ggml_sycl::detail::moe_loan_tensor_bulk_staged(aligned, name, 0));
        CHECK(!ggml_sycl::detail::moe_loan_tensor_bulk_staged(alt_aos, name, 0));
        CHECK(ggml_sycl::detail::moe_loan_tensor_bulk_staged(alt_soa, name, 0));
    }
}

// A moved-from plan answers every lookup with "not found": the move takes the entries and the index together, and the
// plan reads a missing index as the empty one instead of dereferencing it.
void test_moved_from_plan_finds_nothing() {
    placement_plan source = make_plan();
    CHECK(source.find_expert_entry(1, 0, expert_tensor_role::GATE) != nullptr);
    CHECK(source.has_dense_entry("blk.1.attn_q.weight"));
    const placement_plan moved = std::move(source);
    CHECK(moved.find_expert_entry(1, 0, expert_tensor_role::GATE) != nullptr);
    CHECK(moved.find_dense_entry("blk.1.attn_q.weight") != nullptr);
    CHECK(source.entries.empty());
    CHECK(source.find_expert_entry(1, 0, expert_tensor_role::GATE) == nullptr);
    CHECK(source.find_expert_entry("blk.1.ffn_gate_exps.weight", 0) == nullptr);
    CHECK(!source.has_dense_entry("blk.1.attn_q.weight"));
    CHECK(source.find_dense_entry("blk.1.attn_q.weight") == nullptr);
    CHECK(!source.expert_on_device("blk.1.ffn_gate_exps.weight", 0));
    CHECK(source.summarize_expert_placements().planned == 0);
}

// Task 29a: the index records each role's matrix product (ne0 x ne1), and moe_stream_layer_kn_per_expert sums them, so
// the cost model counts a layer's own matrices. A gate/up/down layer sums three equal products; a fused gate_up layer
// (Inkling 2 Mini) sums its 2304 x 2304 gate_up and its 1152 x 2304 down, not three of the largest.
void test_kn_per_expert_sums_the_roles() {
    const ggml_sycl::moe_stream_plan_index typed = ggml_sycl::moe_stream_plan_index_build(
        make_typed_plan(), 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto t0 = typed.layers.find(0);
    CHECK(t0 != typed.layers.end() &&
          ggml_sycl::moe_stream_layer_kn_per_expert(t0->second) == 3 * kTypedCols * kTypedRows);

    // A gate/up/down layer whose dimensions differ, down stored transposed as a model's is: K and N are both the larger
    // dimension, so 3 x K x N (12288) overstates it by max/min; the roles' products give its real 6144.
    const ggml_sycl::moe_stream_plan_index transposed = ggml_sycl::moe_stream_plan_index_build(
        make_typed_plan(/*down_transposed*/ true), 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto x0 = transposed.layers.find(0);
    CHECK(x0 != transposed.layers.end());
    if (x0 != transposed.layers.end()) {
        CHECK(x0->second.K == kTypedCols && x0->second.N == kTypedCols &&
              ggml_sycl::moe_stream_layer_kn_per_expert(x0->second) == 3 * kTypedCols * kTypedRows);
    }

    placement_plan plan{};
    plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::GATE_UP, false, -1 });
    plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::DOWN, false, -1 });
    plan.entries[0].type  = GGML_TYPE_NVFP4;
    plan.entries[0].ne[0] = 2304;
    plan.entries[0].ne[1] = 2304;
    plan.entries[1].type  = GGML_TYPE_NVFP4;
    plan.entries[1].ne[0] = 1152;
    plan.entries[1].ne[1] = 2304;
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index idx =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto l0 = idx.layers.find(0);
    CHECK(l0 != idx.layers.end());
    if (l0 != idx.layers.end()) {
        CHECK(l0->second.K == 2304 && l0->second.N == 2304);
        CHECK(ggml_sycl::moe_stream_layer_kn_per_expert(l0->second) == 2304ll * 2304 + 1152ll * 2304);
    }

    // A host expert entry of no known role (index 0) widens K but adds nothing to the count; a CHUNK_GATE entry is a
    // role, so its product joins the sum.
    plan.entries.push_back({ "blk.0.ffn_unknown_exps.weight", 1, 1, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::UNKNOWN, false, -1 });
    plan.entries.back().type  = GGML_TYPE_NVFP4;
    plan.entries.back().ne[0] = 4096;
    plan.entries.back().ne[1] = 4096;
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index unknown =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto u0 = unknown.layers.find(0);
    CHECK(u0 != unknown.layers.end());
    if (u0 != unknown.layers.end()) {
        CHECK(u0->second.K == 4096);
        CHECK(ggml_sycl::moe_stream_layer_kn_per_expert(u0->second) == 2304ll * 2304 + 1152ll * 2304);
    }

    plan.entries.push_back({ "blk.0.ffn_gate_chexps.weight", 1, 1, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::CHUNK_GATE, false, -1 });
    plan.entries.back().type  = GGML_TYPE_NVFP4;
    plan.entries.back().ne[0] = 2304;
    plan.entries.back().ne[1] = 64;
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index chunk =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto c0 = chunk.layers.find(0);
    CHECK(c0 != chunk.layers.end());
    if (c0 != chunk.layers.end()) {
        CHECK(ggml_sycl::moe_stream_layer_kn_per_expert(c0->second) == 2304ll * 2304 + 1152ll * 2304 + 2304ll * 64);
    }
}

// Task 29d: a fused GATE_UP host matrix is a ring role. A claimed NVFP4 entry one AOS slot holds (2304 x 2304,
// 2,985,984 bytes) stages AOS_ONLY for the executor, counts under role_items[3], and the layer is claimed once its
// down is too.
void test_fused_gate_up_is_a_ring_role() {
    placement_plan plan{};
    for (int e = 0; e < 128; ++e) {
        plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::GATE_UP, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 2304;
        plan.entries.back().ne[1] = 2304;
        plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::DOWN, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 1152;
        plan.entries.back().ne[1] = 2304;
    }
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index idx =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, ggml_sycl::moe_stream_window_hints());
    const auto it = idx.layers.find(0);
    CHECK(it != idx.layers.end());
    if (it == idx.layers.end()) {
        return;
    }
    const ggml_sycl::moe_stream_layer_info & li = it->second;
    CHECK(li.n_untriplet == 0 && li.items.size() == 256 && li.n_streamable == 256);
    CHECK(li.role_items[0] == 0 && li.role_items[1] == 0 && li.role_items[2] == 128 && li.role_items[3] == 128);
    CHECK(li.items[0].role == expert_tensor_role::GATE_UP &&
          li.items[0].staging == ggml_sycl::moe_stream_staging::AOS_ONLY &&
          li.items[0].consumer == ggml_sycl::moe_stream_consumer::EXECUTOR);
    CHECK(li.matrix_bytes_max == 2985984 && idx.role_items_max == 128);
    CHECK(ggml_sycl::moe_stream_layer_claimed(li));
    // CHUNK_* stays a role the ring cannot stage.
    placement_plan chunk         = plan;
    chunk.entries[0].expert_role = expert_tensor_role::CHUNK_GATE;
    chunk.build_index();
    const auto ci =
        ggml_sycl::moe_stream_plan_index_build(chunk, 0, nullptr, claims_all, ggml_sycl::moe_stream_window_hints());
    CHECK(ci.layers.count(0) == 1 && ci.layers.at(0).n_untriplet == 1 &&
          !ggml_sycl::moe_stream_layer_claimed(ci.layers.at(0)));
    // The window bound counts the fourth role: with every down resident, GATE_UP alone sets role_items_max.
    placement_plan fused_only = plan;
    for (ggml_sycl::placement_entry & e : fused_only.entries) {
        if (e.expert_role == expert_tensor_role::DOWN) {
            e.on_device     = true;
            e.target_device = 0;
        }
    }
    fused_only.build_index();
    const auto fi = ggml_sycl::moe_stream_plan_index_build(fused_only, 0, nullptr, claims_all,
                                                           ggml_sycl::moe_stream_window_hints());
    CHECK(fi.layers.count(0) == 1 && fi.layers.at(0).role_items[2] == 0 && fi.layers.at(0).role_items[3] == 128 &&
          fi.role_items_max == 128);
}

// Inkling Task 29e (llama.cpp-bkc8): the window's per-expert unit is the executor arm's. NVFP4 on the WOQ arm takes
// align256(n*k/2) + align256((k/16)*n*2) bytes of the planned slot (src/llama-model.cpp, the WOQ slot), not n*k*2.
// Inkling's layer: 128 host experts of a 2304 x 2304 gate_up and a 1152 x 2304 down, the slot 128 x 3,317,760, and
// 8.6 GB resident.
void test_nvfp4_window_unit_is_its_woq_planes() {
    placement_plan plan{};
    for (int e = 0; e < 128; ++e) {
        plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::GATE_UP, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 2304;
        plan.entries.back().ne[1] = 2304;
        plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::DOWN, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 1152;
        plan.entries.back().ne[1] = 2304;
    }
    // The device's resident expert set the ring's cap reads: one entry standing for 8.6 GB.
    plan.entries.push_back({ "blk.1.ffn_down_exps.weight", 8600000000ull, 8600000000ull, 0, placement_priority::MOE_UP,
                             1, 0, expert_tensor_role::DOWN, true, 0 });
    plan.build_index();

    moe_stream_item gate_up{};
    gate_up.type  = GGML_TYPE_NVFP4;
    gate_up.ncols = 2304;
    gate_up.nrows = 2304;
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 128ull * 3317760ull;                               // 424,673,280
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(gate_up, hints) == 10616832);  // f16: 2304 x 2304 x 2
    hints.nvfp4_woq = true;
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(gate_up, hints) == 3317760);   // 2,654,208 + 663,552
    moe_stream_item q4 = gate_up;
    q4.type            = GGML_TYPE_Q4_0;
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(q4, hints) == 10616832);  // another type keeps the f16 arm's unit
    // Inkling's planes are already 256-aligned; a 128 x 5 matrix's are not: 320 nibble bytes round to 512 and 80 scale
    // bytes to 256, so each plane's rounding is checked (400 unrounded, 576 or 592 with one plane unrounded).
    moe_stream_item small = gate_up;
    small.ncols           = 128;
    small.nrows           = 5;
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(small, hints) == 768);

    hints.nvfp4_woq    = false;
    const auto f16_geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints);
    CHECK(f16_geo.slot_bytes == 2985984 && f16_geo.region_slots == 20 && f16_geo.bytes == 119439360);
    hints.nvfp4_woq = true;
    ggml_sycl::moe_stream_plan_index woq_idx;
    const auto woq_geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &woq_idx);
    CHECK(woq_idx.window_experts == 64 && woq_idx.window_slots == 64);
    CHECK(woq_geo.slot_bytes == 2985984 && woq_geo.region_slots == 64 && woq_geo.bytes == 382205952);
}

}  // namespace

int main() {
    const placement_plan plan      = make_plan();
    const int32_t        no_ids[1] = { 0 };

    // STREAM_ALL: 3 triplets in entries order, gate/up/down within each; ids ignored.
    const int32_t ignored[2] = { 0, 2 };
    const auto    all        = plan_build(plan, 1, moe_exec_regime::STREAM_ALL, nullptr, 0);
    CHECK(all.size() == 9);
    const int                exp_e[3] = { 1, 5, 6 };
    const expert_tensor_role exp_r[3] = { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN };
    for (size_t i = 0; i < all.size() && i < 9; ++i) {
        CHECK(all[i].layer == 1);
        CHECK(all[i].expert_id == exp_e[i / 3]);
        CHECK(all[i].role == exp_r[i % 3]);
        CHECK(all[i].src_bytes == kSrc);
        CHECK(all[i].type == 0 && all[i].ncols == 0 && all[i].nrows == 0);
    }

    // ROUTED_ONLY with ids {1, 1, 5, 7}: 1 and 5 are host, 7 is resident -> 2 triplets.
    const int32_t routed[4] = { 1, 1, 5, 7 };
    const auto    part      = plan_build(plan, 1, moe_exec_regime::ROUTED_ONLY, routed, 4);
    CHECK(part.size() == 6);
    for (size_t i = 0; i < part.size() && i < 6; ++i) {
        CHECK(part[i].expert_id == (i < 3 ? 1 : 5));
        CHECK(part[i].role == exp_r[i % 3]);
    }

    // Entries order, not ids order: {5, 1, 5, 7} still lists expert 1 before expert 5.
    const int32_t reordered[4] = { 5, 1, 5, 7 };
    const auto    ord          = plan_build(plan, 1, moe_exec_regime::ROUTED_ONLY, reordered, 4);
    CHECK(ord.size() == 6);
    for (size_t i = 0; i < ord.size() && i < 6; ++i) {
        CHECK(ord[i].expert_id == (i < 3 ? 1 : 5));
    }

    // A layer with no host experts lists nothing under either regime.
    CHECK(plan_build(plan, 3, moe_exec_regime::STREAM_ALL, no_ids, 1).empty());
    CHECK(plan_build(plan, 3, moe_exec_regime::ROUTED_ONLY, routed, 4).empty());
    CHECK(plan_build(plan, 1, moe_exec_regime::NONE, routed, 4).empty());

    // fully_staged: true for the STREAM_ALL list, false once one item is removed.
    CHECK(layer_fully_staged(all, plan, 1, routed, 4));
    CHECK(layer_fully_staged(all, plan, 1, ignored, 2));         // 0 and 2 are resident
    std::vector<moe_stream_item> short_list = all;
    short_list.erase(short_list.begin() + 4);                    // expert 5's up
    CHECK(!layer_fully_staged(short_list, plan, 1, routed, 4));
    CHECK(layer_fully_staged(short_list, plan, 1, ignored, 2));  // 5 is not asked for
    CHECK(!layer_fully_staged(std::vector<moe_stream_item>{}, plan, 1, routed, 4));
    CHECK(layer_fully_staged(std::vector<moe_stream_item>{}, plan, 3, routed, 4));

    // A staged item of another layer does not count.
    std::vector<moe_stream_item> wrong_layer = all;
    wrong_layer[4].layer                     = 2;
    CHECK(!layer_fully_staged(wrong_layer, plan, 1, routed, 4));

    // The reference above is checked against production: moe_stream_plan_index_build lists, for every layer with a
    // host expert, the same (expert_id, role) sequence as the STREAM_ALL reference, and omits layer 3 (no host
    // experts). The null library_claims makes the production staging NONE for every item, and the hand-built entries'
    // zeroed type and shape would force it too; only the list is compared. The comparison fails on a dropped role or a
    // reordered expert among the triplet items, and on a fused GATE_UP host entry not listed or listed out of place:
    // production lists layer 1's fused entry for expert 1 too (Task 29d), one item past the triplets, last.
    const ggml_sycl::moe_stream_plan_index idx =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    for (int l = 0; l < kLayers; ++l) {
        const auto ref = plan_build(plan, l, moe_exec_regime::STREAM_ALL, nullptr, 0);
        const auto it  = idx.layers.find(l);
        if (ref.empty()) {
            CHECK(it == idx.layers.end());
            continue;
        }
        CHECK(it != idx.layers.end());
        if (it == idx.layers.end()) {
            continue;
        }
        std::vector<moe_stream_item> triplet_items;
        for (const moe_stream_item & item : it->second.items) {
            if (ggml_sycl::detail::moe_expert_role_is_triplet(item.role)) {
                triplet_items.push_back(item);
            }
        }
        CHECK(triplet_items.size() == ref.size());
        for (size_t i = 0; i < ref.size() && i < triplet_items.size(); ++i) {
            CHECK(triplet_items[i].expert_id == ref[i].expert_id);
            CHECK(triplet_items[i].role == ref[i].role);
        }
        // Task 29d: production lists layer 1's fused GATE_UP host entry too, after its triplets (plan.entries order).
        const size_t fused = it->second.items.size() - triplet_items.size();
        CHECK(fused == (l == 1 ? 1u : 0u) && it->second.n_untriplet == 0);
        if (l == 1 && fused == 1) {
            CHECK(it->second.items.back().role == expert_tensor_role::GATE_UP &&
                  it->second.items.back().expert_id == 1);
        }
    }

    test_window_sizing();
    test_kn_per_expert_sums_the_roles();
    test_fused_gate_up_is_a_ring_role();
    test_nvfp4_window_unit_is_its_woq_planes();
    test_mapped_host_experts_are_not_staged();
    test_ring_cap_is_loan_invariant();
    test_a_lent_triplet_on_a_mapping_load_is_staged();
    test_loan_converges_on_the_post_loan_ring();
    test_loan_whose_post_loan_ring_exceeds_the_cap_is_refused();
    test_loan_into_a_smaller_ring_is_covered();
    test_loan_into_a_larger_slot_credits_no_held_slot();
    test_loan_into_another_slot_size_that_does_not_grow_is_refused();
    test_charge_expert_slots_takes_the_slot_only_where_nearly_free();
    test_recharge_reports_each_changed_charge();
    test_charge_move();
    test_recharge_gives_back_a_lost_slot();
    test_recharge_on_moves_the_target_devices_room();
    test_charge_expert_slots_resolves_a_duplicated_role_by_its_first_entry();
    test_bulk_staged_mirrors_the_slot_stride_decline();
    test_moved_from_plan_finds_nothing();

    if (failures) {
        std::fprintf(stderr, "test-moe-stream-plan: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-moe-stream-plan: OK\n");
    return 0;
}

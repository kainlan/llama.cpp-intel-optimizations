#pragma once

// What a prompt layer streams through the VRAM ring (llama.cpp-36j0, owner ruling 2026-10-19). The ring serves the
// batched prompt executor only, one executor window at a time (W1, W2 of docs/plans/2026-10-24-prefill-window-ring.md):
// a window's items are a pure function of the published plan, the executor's claims and the phase's experts, with no
// device and no queue. The enqueue that consumes them is moe_stream_phase (bodies in moe-stream-plan.cpp).

#include "expert-slot.hpp"
#include "moe-exec-cost.hpp"
#include "moe-exec-policy.hpp"
#include "moe-mmvq-tables.hpp"  // the window: moe_pp_batched_f16_window_experts, moe_pp_woq_nvfp4_expert_slot_bytes
#include "moe-stream-ring.hpp"
#include "moe-swap-driver.hpp"  // moe_swap_plan_view: what moe_swap_plan_view_build fills
#include "unified-cache.hpp"
#include "weight-row-padding.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ggml_sycl {

// How the ring stages one matrix (W2 of docs/plans/2026-10-24-prefill-window-ring.md). AOS_ONLY: one slot the copy
// lands in, read in place by the batched prompt executor's dequant kernel, for a weight the executor claims. NONE: no
// slot, and no window stages it. The ring serves the executor only, so there is no SOA staging: no reorder into a
// second slot for a prompt kernel.
enum class moe_stream_staging : uint8_t {
    NONE,
    AOS_ONLY,
};

// Who reads a staged matrix's slot (llama.cpp-3460), with a plain SYCL kernel on the in-order compute queue (c-las5);
// neither hands the slot to a library. EXECUTOR: the batched prompt executor (llama.cpp-348c), which dequantizes the
// AOS slot into its f16 weight slot and gives only that slot to oneDNN; the route leaves such an entry to the route
// core, as a handoff when the executor takes the layer whole. Every matrix the ring stages is the executor's (W2).
// ROUTE: the resolver's STAGED_RING route, served as MMVQ_COMPAT. The ring stages nothing for it: an item staging NONE
// keeps it, and the route's device test inserts such entries itself (test_insert_staged).
enum class moe_stream_consumer : uint8_t {
    ROUTE,
    EXECUTOR,
};

// True iff the prompt's library executor (the oneDNN batched one) claims `layer`'s `role` weight once the ring has
// staged its host experts (llama.cpp-3460). The ring then stages each of that weight's host matrices into one AOS slot
// whose consumer is the executor, and the staged route refuses the entry by that consumer: the index build asks the
// claim once, and the entry carries its answer (one fact, one source). A weight it does not claim stages nothing.
using moe_stream_library_claims_fn = bool (*)(void * graph_ctx, int layer, expert_tensor_role role);

// Records a request to borrow `bytes` of resident expert VRAM on `device` at its next graph boundary (llama.cpp-3460,
// c-0tmn), counted in ring slots of `slot_bytes` (llama.cpp-9x8t): the loan must free that many whole slots, not that
// many bytes, since a matrix smaller than a slot frees a hole no slot fits in. 0 counts bytes. The backend answers with
// ggml_sycl_request_expert_loan: lock-free, so the phase may call it while g_sycl_graph_compute_mutex is held, and the
// largest request since the last boundary wins.
using moe_stream_request_loan_fn = void (*)(int device, size_t bytes, size_t slot_bytes);

// How many loans the boundary runner has refused on `device` (REFUSED, never BUSY, which it re-posts itself); it only
// grows. The backend answers with ggml_sycl_expert_loan_refusals.
using moe_stream_loan_refusals_fn = uint64_t (*)(int device);

struct moe_stream_item {
    int                 layer;
    int                 expert_id;
    expert_tensor_role  role;
    size_t              src_bytes;  // the AOS size of the host copy
    ggml_type           type;       // from the plan entry (moe_stream_plan_index_build)
    int64_t             ncols, nrows;
    // From moe_stream_plan_index_build: AOS_ONLY for a weight the library executor claims, else NONE.
    moe_stream_staging  staging  = moe_stream_staging::NONE;
    // From moe_stream_plan_index_build: EXECUTOR for a weight the library executor claims once staged.
    moe_stream_consumer consumer = moe_stream_consumer::ROUTE;
};

namespace detail {

static inline bool moe_expert_role_is_triplet(expert_tensor_role r) {
    return r == expert_tensor_role::GATE || r == expert_tensor_role::UP || r == expert_tensor_role::DOWN;
}

// The roles the ring stages for the batched executor: gate, up, down and a fused gate_up (Task 29d), each one plain
// matrix per expert. CHUNK_* is not one. Loans move whole gate/up/down triplets and keep asking the triplet predicate.
static inline bool moe_expert_role_is_streamable(expert_tensor_role r) {
    return moe_expert_role_is_triplet(r) || r == expert_tensor_role::GATE_UP;
}

// The streamable roles moe_stream_role_slot numbers: the size of moe_stream_layer_info::role_items and the role factor
// of moe_stream_window_id.
static constexpr int MOE_STREAM_ROLE_SLOTS = 4;

// The index of a gate/up/down/gate_up role in moe_stream_layer_info::role_items. Only streamable items reach it.
static inline int moe_stream_role_slot(expert_tensor_role role) {
    switch (role) {
        case expert_tensor_role::GATE:
            return 0;
        case expert_tensor_role::UP:
            return 1;
        case expert_tensor_role::DOWN:
            return 2;
        case expert_tensor_role::GATE_UP:
            return 3;
        default:
            GGML_ABORT("moe_stream_role_slot: role %d is not gate, up, down or gate_up", static_cast<int>(role));
    }
}

}  // namespace detail

// One staged matrix: the slot its reader reads, the event after which that slot holds the matrix, and `layout`, the
// layout the slot really holds (ruling C, c-3bde), which the resolver's STAGED_RING route reads from here. Each slot is
// acquired with the layout written there (lead ruling c-o9uw-1), so the slice's own tag agrees, and the route refuses a
// slot where it does not. The ring stages AOS slots for the batched executor only (W2): `aos` is the slot, `ready` is
// the copy's event, `layout` is AOS and `consumer` is the item's, EXECUTOR (llama.cpp-3460), by which the route turns
// the entry away before it resolves the slot. `layout` defaults to MOE_STREAM_RING_SLOT_LAYOUT, the layout every ring
// slot holds.
struct moe_stream_staged {
    mem_handle          aos;
    sycl::event         ready;
    ggml_layout_mode    layout   = MOE_STREAM_RING_SLOT_LAYOUT;
    moe_stream_consumer consumer = moe_stream_consumer::ROUTE;
};

// ---- The prompt phase's pure parts (llama.cpp-xod7, plan Task 7b) ----------------------------------------------------
// moe_stream_phase consults these before it touches a queue; test-moe-stream-phase runs them on hand-built plans.

// The stage table's key: (layer << 32) | (expert << 8) | role. A role fits in 8 bits and an expert id in 24.
static inline uint64_t moe_stream_table_key(int layer, int expert_id, expert_tensor_role role) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
           (static_cast<uint64_t>(static_cast<uint32_t>(expert_id) & 0xffffffu) << 8) |
           static_cast<uint64_t>(static_cast<uint8_t>(role));
}

namespace detail {

// The bytes of `item`'s rows when its type is a known one with a block size, its rows are whole blocks and src_bytes is
// exactly those bytes; 0 otherwise (a zeroed inventory shape, a retired type). The one way of staging (AOS_ONLY) copies
// src_bytes and the executor's dequant then reads ncols x nrows of the type from the slot, so a mismatch is never
// staged.
static inline size_t moe_stream_item_rows_bytes(const moe_stream_item & item) {
    if (static_cast<int>(item.type) < 0 || static_cast<int>(item.type) >= GGML_TYPE_COUNT ||
        ggml_blck_size(item.type) <= 0 || item.ncols <= 0 || item.nrows <= 0 ||
        item.ncols % ggml_blck_size(item.type) != 0) {
        return 0;
    }
    const size_t row = ggml_row_size(item.type, item.ncols);
    if (row == 0 || static_cast<size_t>(item.nrows) > SIZE_MAX / row ||
        row * static_cast<size_t>(item.nrows) != item.src_bytes) {
        return 0;
    }
    return item.src_bytes;
}

}  // namespace detail

// True iff one ring slot of `slot_bytes` holds `item` as AOS, to be read in place (c-hmey): its rows are whole blocks,
// src_bytes is exactly its rows' bytes, and src_bytes fits. No SOA side is written.
static inline bool moe_stream_item_aos_fits(const moe_stream_item & item, size_t slot_bytes) {
    return detail::moe_stream_item_rows_bytes(item) != 0 && item.src_bytes <= slot_bytes;
}

// One layer's host expert entries, read in the one scan of the plan a micro-batch makes (c-7soh).
struct moe_stream_layer_info {
    std::vector<moe_stream_item>              items;     // host gate/up/down/gate_up entries, plan.entries order, typed
    std::vector<std::pair<ggml_type, size_t>> host_mix;  // (type, AOS bytes) over every host expert entry
    size_t  host_bytes       = 0;  // AOS bytes of every host expert entry of the layer, fused ones included
    int     n_host_experts   = 0;  // distinct expert ids with a host entry
    int     n_untriplet      = 0;  // host expert entries of a role the ring never stages (CHUNK_*)
    int     n_mapped_host    = 0;  // items the executor would stage but for the plan leaving them in their mapping
    int     n_streamable     = 0;  // items the ring gives slots, one each: staging AOS_ONLY
    size_t  matrix_bytes_max = 0;  // the largest one streamable matrix's slot bytes: the unit the ring stages
    int64_t K                = 0;  // the largest ne[0] over the host expert entries
    int64_t N                = 0;  // the largest ne[1] over the host expert entries
    // Streamable items per role, GATE, UP, DOWN, GATE_UP (detail::moe_stream_role_slot): one role is what an executor
    // window reads from, so the most items one role has bounds the window.
    int     role_items[detail::MOE_STREAM_ROLE_SLOTS]            = {};
    // The largest ne0 x ne1 of one host matrix per expert role, indexed by expert_tensor_role (UNKNOWN unused): what
    // moe_stream_layer_kn_per_expert sums for the cost model (Task 29a).
    int64_t role_kn[static_cast<int>(expert_tensor_role::COUNT)] = {};
};

// The multiply-adds one routed row costs across the layer's host matrices: the sum of role_kn over the roles. A
// gate/up/down layer gives 3 x n_embd x n_ff; a fused gate_up layer gives (2 x n_ff) x n_embd + n_ff x n_embd, the same
// total, which 3 x K x N over the largest dimensions overstates (Inkling 2 Mini: twice). A GroveMoE layer also sums its
// CHUNK_* trio, which its graph routes as a second FFN with min(k, n_chunk_expert) rows per token
// (src/models/grovemoe.cpp): exact while n_chunk_expert >= k, an upper bound otherwise.
static inline int64_t moe_stream_layer_kn_per_expert(const moe_stream_layer_info & li) {
    int64_t kn = 0;
    for (int r = 1; r < static_cast<int>(expert_tensor_role::COUNT); ++r) {
        kn += li.role_kn[r];
    }
    return kn;
}

// The plan as the phase reads it for one micro-batch, and the inputs of the ring's geometry (ruling B, c-3bde).
struct moe_stream_plan_index {
    // The most streamable items one layer has, one slot each. The ring is sized from window_slots, not from this; the
    // ring-unavailable WARN prints both.
    uint32_t host_matrices_per_layer_max = 0;
    // The largest streamable item's src bytes: the AOS bytes one slot holds.
    size_t   matrix_bytes_max            = 0;
    size_t   resident_expert_bytes       = 0;  // dst bytes of the expert entries resident on the device
    uint32_t role_items_max              = 0;  // the most streamable items one role of one layer has
    uint32_t window_experts              = 0;  // G_plan, the experts one phase holds (moe_stream_window_experts)
    uint32_t window_slots                = 0;  // min(role_items_max, G_plan): a region's size, one executor window

    // Only layers with a host expert entry: the rest are skipped, never weighed.
    std::unordered_map<int, moe_stream_layer_info> layers;
};

namespace detail {

static inline void moe_stream_mix_add(std::vector<std::pair<ggml_type, size_t>> & mix, ggml_type type, size_t bytes) {
    for (std::pair<ggml_type, size_t> & tb : mix) {
        if (tb.first == type) {
            tb.second += bytes;
            return;
        }
    }
    mix.push_back({ type, bytes });
}

static inline bool moe_stream_rate_measured(double rate) {
    return std::isfinite(rate) && rate > 0.0;
}

}  // namespace detail

// What the ring's sizing needs from the batched executor (W3 of docs/plans/2026-10-24-prefill-window-ring.md): the
// planned weight slot it dequantizes (f16 arm) or repacks (NVFP4's WOQ arm) a phase into, and the group cap it honours.
// A phase holds G_plan experts, the executor's own two-buffer rule and cap (moe_pp_batched_f16_window_experts) over the
// arm's per-expert unit (moe_stream_expert_unit_bytes). 0 slot bytes (a dense model, or before the load publishes the
// inventory globals) means no window and no ring.
struct moe_stream_window_hints {
    size_t weight_slot_bytes = 0;  // unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(device)
    size_t group_cap         = 0;  // ggml_sycl_moe_pp_f16_group_experts_max(); 0 = none
    // Device bytes of the triplets lent to the ring on this device, counted back as resident so the cap is
    // loan-invariant.
    size_t lent_bytes        = 0;
    // NVFP4 experts take the executor's WOQ arm (GGML_SYCL_MOE_PP_WOQ and GGML_SYCL_MOE_PP_WOQ_NVFP4 both on): their
    // unit in the planned slot is the dense WOQ planes, not f16 (moe_stream_expert_unit_bytes, Inkling Task 29e
    // (llama.cpp-bkc8)).
    bool   nvfp4_woq         = false;
};

// One expert's unit in the executor's planned weight slot for `item`'s matrix: the bytes one phase holds per expert.
// The f16 arm dequantizes ncols x nrows halves. NVFP4 on the WOQ arm repacks into a nibble plane and an f16 scale
// plane, each rounded to 256 bytes (moe_pp_woq_nvfp4_expert_slot_bytes), as the load plans the slot
// (src/llama-model.cpp, the WOQ branch) and the executor lays it out (moe_pp_woq_nvfp4_dense_planes).
static inline size_t moe_stream_expert_unit_bytes(const moe_stream_item & item, const moe_stream_window_hints & h) {
    const size_t k = static_cast<size_t>(item.ncols);
    const size_t n = static_cast<size_t>(item.nrows);
    if (h.nvfp4_woq && item.type == GGML_TYPE_NVFP4) {
        return moe_pp_woq_nvfp4_expert_slot_bytes(k, n);
    }
    return k * n * 2;
}

// The experts one executor phase holds for an expert of `expert_unit_bytes` (moe_stream_expert_unit_bytes): G_plan
// above, 0 when the slot holds none.
static inline uint32_t moe_stream_window_experts(const moe_stream_window_hints & h, size_t expert_unit_bytes) {
    const size_t g = moe_pp_batched_f16_window_experts(h.weight_slot_bytes, expert_unit_bytes, h.group_cap);
    return g > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(g);
}

// One scan of plan.entries. Host entries carry target_device -1 and serve any device;
// `device` selects only the resident bytes that bound the ring's size. The items take type and shape from the entry,
// which the planner copied from the tensor inventory (a zeroed shape stages NONE). The ring serves the batched prompt
// executor only (W2 of docs/plans/2026-10-24-prefill-window-ring.md): a matrix one AOS slot holds, which the plan does
// not leave in its mapping on the host and whose weight the library executor claims once staged, stages AOS_ONLY for
// the executor, whose own tables are the authority there (llama.cpp-3460), and every other item stages NONE. The claim
// is asked once per (layer, role). No prompt kernel reads the ring, so the device's prompt kernels are not asked.
// `hints` gives the executor's phase, which with the streamable items per role decides window_slots, the region the
// ring is sized to. `as_host`, when given, names (layer, expert) triplets, keyed moe_stream_table_key(layer, expert,
// UNKNOWN), whose gate/up/down entries resident on `device` are read as host entries: the plan as a loan of those
// triplets would leave it (the transaction flips on_device and the target, and publishes the backing of the pinned copy
// it made), without copying the plan (moe_stream_loan_size_post_loan).
static inline moe_stream_plan_index moe_stream_plan_index_build(
    const placement_plan &               plan,
    int                                  device,
    void *                               graph_ctx,
    moe_stream_library_claims_fn         library_claims,
    const moe_stream_window_hints &      hints,
    const std::unordered_set<uint64_t> * as_host = nullptr) {
    moe_stream_plan_index        idx;
    // The (layer, expert) keys with a host entry, keyed with role UNKNOWN: counts each layer's distinct host experts.
    std::unordered_set<uint64_t> host_experts;

    std::unordered_map<uint64_t, bool> claims;  // (layer, role) keyed with expert 0 -> the executor claims it staged
    // One expert's unit in the executor's planned slot, the arm's (moe_stream_expert_unit_bytes): one matrix, ne0 x ne1
    // x 2 on the f16 arm (the executor's f16_expert_bytes, fed to moe_pp_batched_f16_plan_groups), NVFP4's WOQ planes
    // on the WOQ arm, the largest over the streamable items. Never the product of a layer's per-dimension maxima:
    // gate/up and down are transposed shapes, and that product is not one matrix.
    size_t                             expert_unit_bytes = 0;
    for (const placement_entry & e : plan.entries) {
        if (e.expert_id < 0 || e.layer_id < 0) {
            continue;
        }
        const bool lent =
            as_host != nullptr && e.on_device && e.target_device == device &&
            detail::moe_expert_role_is_triplet(e.expert_role) &&
            as_host->count(moe_stream_table_key(e.layer_id, e.expert_id, expert_tensor_role::UNKNOWN)) != 0;
        if (e.on_device && !lent) {
            if (e.target_device == device) {
                idx.resident_expert_bytes += e.dst_size;
            }
            continue;
        }
        moe_stream_layer_info & li = idx.layers[e.layer_id];
        li.host_bytes += e.src_size;
        li.K = std::max(li.K, e.ne[0]);
        li.N = std::max(li.N, e.ne[1]);

        const int role_index = static_cast<int>(e.expert_role);
        if (role_index > 0 && role_index < static_cast<int>(expert_tensor_role::COUNT)) {
            li.role_kn[role_index] = std::max(li.role_kn[role_index], e.ne[0] * e.ne[1]);
        }
        detail::moe_stream_mix_add(li.host_mix, e.type, e.src_size);
        if (host_experts.insert(moe_stream_table_key(e.layer_id, e.expert_id, expert_tensor_role::UNKNOWN)).second) {
            ++li.n_host_experts;
        }
        if (!detail::moe_expert_role_is_streamable(e.expert_role)) {
            ++li.n_untriplet;
            continue;
        }
        moe_stream_item item{};
        item.layer     = e.layer_id;
        item.expert_id = e.expert_id;
        item.role      = e.expert_role;
        item.src_bytes = e.src_size;
        item.type      = e.type;
        item.ncols     = e.ne[0];
        item.nrows     = e.ne[1];
        // A weight the library executor claims once staged is read by the executor's dequant kernel from one AOS
        // slot (llama.cpp-3460, resolving llama.cpp-v7np): no reorder and no second slot, and the route refuses the
        // entry by its consumer. Any other matrix stages NONE (W2), and a matrix no AOS slot can hold does not ask
        // for its weight.
        // mapped_host is the plan-time mirror of moe_stream_owner_streamable, which admits only a pinned WEIGHT owner:
        // the index decides what the ring is sized for, the owner check guards each copy, and neither replaces the
        // other. The preload copies a host expert whose backing sizes the WEIGHT zone into pinned memory when it has
        // room, so the two agree except where the preload found none; there the owner check refuses the copy. A
        // host-planned expert whose backing holds no WEIGHT-zone block is read in place from its mapping, so it stages
        // NONE and its layer runs on the CPU. The claim is still asked for it, a pure predicate cached per
        // (layer, role): a mapped item the executor would claim is counted, so the ring-unavailable rule can tell a
        // layer only the plan's backing keeps from the executor from one the executor refuses. A device triplet read
        // through as_host stages as a pinned host item would: its backing is not read here, because the loan copies it
        // into pinned memory and publishes its entry PINNED.
        const bool mapped_host = !e.on_device && !placement_plan::host_backing_sizes_weight_zone(e.host_backing);
        bool       claimed     = false;
        if (library_claims != nullptr && moe_stream_item_aos_fits(item, SIZE_MAX)) {
            const uint64_t ck = moe_stream_table_key(item.layer, 0, item.role);
            auto           c  = claims.find(ck);
            if (c == claims.end()) {
                c = claims.emplace(ck, library_claims(graph_ctx, item.layer, item.role)).first;
            }
            claimed = c->second;
        }
        if (claimed && mapped_host) {
            ++li.n_mapped_host;
        } else if (claimed) {
            item.staging  = moe_stream_staging::AOS_ONLY;
            item.consumer = moe_stream_consumer::EXECUTOR;
        }
        li.items.push_back(item);
        // The ring is sized over the matrices it stages. Another one is still listed, so the layer's claim can see it
        // (moe_stream_layer_claimed), but it takes no slot and no window stages it.
        if (item.staging == moe_stream_staging::NONE) {
            continue;
        }
        ++li.n_streamable;
        li.role_items[detail::moe_stream_role_slot(item.role)] += 1;
        li.matrix_bytes_max  = std::max(li.matrix_bytes_max, e.src_size);
        idx.matrix_bytes_max = std::max(idx.matrix_bytes_max, e.src_size);
        // A streamable item has a non-zero shape (a zeroed one stages NONE), so this is never 0 where a window exists.
        expert_unit_bytes    = std::max(expert_unit_bytes, moe_stream_expert_unit_bytes(item, hints));
    }
    for (const auto & kv : idx.layers) {
        idx.host_matrices_per_layer_max =
            std::max(idx.host_matrices_per_layer_max, static_cast<uint32_t>(kv.second.n_streamable));
        for (int r = 0; r < detail::MOE_STREAM_ROLE_SLOTS; ++r) {
            idx.role_items_max = std::max(idx.role_items_max, static_cast<uint32_t>(kv.second.role_items[r]));
        }
    }
    idx.window_experts = moe_stream_window_experts(hints, expert_unit_bytes);
    idx.window_slots   = std::min(idx.role_items_max, idx.window_experts);
    return idx;
}

// The ring geometry for `plan` on `device`: the one scan of the plan and the sizing over it. The stream phase sizes its
// ring with it (moe_stream_phase::prepare) and the auto-ubatch fit sizes the ring it charges with it
// (ggml_sycl_hold_ring_uncovered), so the two cannot disagree: what sizes the ring (the staging hooks, the index's
// window) changes here once. `index_out`, when given, receives the index the geometry was sized over. The ring is
// sized to one executor window per region, window_slots slots of the largest streamable matrix, not to a whole layer:
// the executor reads a layer a phase at a time, and the 10% bound refused every whole-layer ring on this host
// (llama.cpp-bcre).
// A plan with no host expert has no layer and no region slot, so the sizing answers the default geometry. A null
// `library_claims` claims nothing, so every item stages NONE and the geometry is the default too: no ring. The
// auto-ubatch fit, a caller with no live graph scan, passes ggml_sycl_moe_stream_claims_every_weight, claiming every
// weight, so the ring it charges bounds the phase's from above, but for the two edges ggml_sycl_hold_ring_uncovered
// names. `as_host` sizes the plan a loan of those triplets would leave (moe_stream_plan_index_build); the caller then
// counts their device bytes in hints.lent_bytes, as the published ledger counts a loan that ran.
static inline moe_stream_ring_geometry moe_stream_plan_ring_geometry(
    const placement_plan &               plan,
    int                                  device,
    void *                               graph_ctx,
    moe_stream_library_claims_fn         library_claims,
    const moe_stream_window_hints &      hints,
    moe_stream_plan_index *              index_out = nullptr,
    const std::unordered_set<uint64_t> * as_host   = nullptr) {
    moe_stream_plan_index index = moe_stream_plan_index_build(plan, device, graph_ctx, library_claims, hints, as_host);
    // The cap reads the device's expert set with the ring's own loan counted back (llama.cpp-7999): a loan moves
    // hints.lent_bytes out of index.resident_expert_bytes, so the sum is the same before and after it. The add
    // saturates defensively: a real sum of device bytes cannot approach SIZE_MAX, so the clamp only keeps a corrupt
    // or sentinel lent_bytes from wrapping into a refusal.
    size_t                resident_with_lent = index.resident_expert_bytes + hints.lent_bytes;
    if (resident_with_lent < index.resident_expert_bytes) {
        resident_with_lent = SIZE_MAX;
    }
    const moe_stream_ring_geometry geo =
        moe_stream_ring_size(index.window_slots, index.matrix_bytes_max, resident_with_lent);
    if (index_out != nullptr) {
        *index_out = std::move(index);
    }
    return geo;
}

// True iff two geometries are one ring: the fields prepare() compares before it keeps a ring, and the loan sizing
// compares to tell a converged loan (moe_stream_loan_size_post_loan).
static inline bool moe_stream_ring_geometry_same(const moe_stream_ring_geometry & a,
                                                 const moe_stream_ring_geometry & b) {
    return a.slot_bytes == b.slot_bytes && a.n_slots == b.n_slots && a.bytes == b.bytes &&
           a.region_slots == b.region_slots;
}

// The slots of `ring` that `held` slots of `held_slot_bytes` still fund: all of them, up to the ring's own count, while
// the slot size is the same, and none in another size. prepare() gives the held slots back and reserves the new
// geometry, so each held slot leaves a hole one held slot wide, which a slot of the same size refills and a slot of
// another size is not sized for. The loan sizing credits a short reserve's held slots by it
// (moe_stream_loan_size_post_loan), and the auto-ubatch fit credits the planner's ring room by it
// (ggml_sycl_hold_ring_uncovered), so the two cannot credit held slots differently.
static inline uint32_t moe_stream_ring_slots_kept(const moe_stream_ring_geometry & ring,
                                                  size_t                           held_slot_bytes,
                                                  uint32_t                         held) {
    return ring.slot_bytes == held_slot_bytes ? std::min(held, ring.n_slots) : 0;
}

// True iff the batched executor takes every host matrix of the layer from the ring (W2): the layer has items, each one
// staged AOS_ONLY for the executor (the index build's record of the claim), and no host entry is one the ring cannot
// stage (CHUNK_*). The geometry-free half of moe_stream_executor_claims, which the ring-unavailable rule asks right
// after moe_stream_layer_mapped_only.
static inline bool moe_stream_layer_claimed(const moe_stream_layer_info & li) {
    if (li.n_untriplet != 0 || li.items.empty()) {
        return false;
    }
    for (const moe_stream_item & item : li.items) {
        if (item.staging == moe_stream_staging::NONE || item.consumer != moe_stream_consumer::EXECUTOR) {
            return false;
        }
    }
    return true;
}

// True iff only the plan's backing keeps the layer from the executor: every item the ring does not stage is one the
// plan left in its mapping and the executor would claim, and no host entry the ring cannot stage (CHUNK_*) refuses the
// layer, so pinning those experts would make moe_stream_layer_claimed true. A layer the executor refuses for another
// reason (a type or role it does not claim, a host entry the ring cannot stage) answers false even when it also has
// mapped items, since pinning would not cure it.
static inline bool moe_stream_layer_mapped_only(const moe_stream_layer_info & li) {
    return li.n_mapped_host != 0 && li.n_untriplet == 0 &&
           li.items.size() == static_cast<size_t>(li.n_streamable) + static_cast<size_t>(li.n_mapped_host);
}

// True iff GGML_SYCL_MOE_EXEC_DECLINE_LAYER (`knob`, -1 unset) names `layer`: begin_layer then turns the layer's
// decision to CPU with reason DECLINED, so executor_claims answers false and the layer stays hybrid (llama.cpp-ny6i).
// The claim itself (moe_stream_executor_claims) does not read the knob.
static inline bool moe_stream_layer_declined(int layer, int knob) {
    return knob >= 0 && knob == layer;
}

// True iff the batched executor takes the layer's weights whole from the ring: the layer is claimed
// (moe_stream_layer_claimed) and a ring of `geo` can exist. Anything less keeps the whole layer hybrid: the ring never
// serves some of a layer's host matrices while the rest stay on the hybrid path.
static inline bool moe_stream_executor_claims(const moe_stream_layer_info & li, const moe_stream_ring_geometry & geo) {
    return geo.n_slots != 0 && moe_stream_layer_claimed(li);
}

// Which executor runs one prompt op of a layer the cost model decided for the CPU. NONE leaves the op's route as it is.
// ISLAND sends the op to the retained per-expert path, whose CPU island runs the host experts grouped per expert.
// EXECUTOR_AND_ISLAND runs the op's device experts on the batched executor and its host experts on the island.
enum class moe_pp_cpu_split : uint8_t { NONE, ISLAND, EXECUTOR_AND_ISLAND };

// What moe_pp_cpu_split_choose reads about one prompt op. `counts` is the plan's for the op's (layer, role) over
// `experts`, asked for the op's device.
struct moe_pp_cpu_split_facts {
    bool                    cpu_decided         = false;  // the layer's decision is CPU
    bool                    triplet_role        = false;  // the weight is a GATE, UP or DOWN matrix
    bool                    island_runs_type    = false;  // the CPU island has a kernel for the weight's type
    bool                    executor_takes_part = false;  // the batched executor takes the op's device experts
    int64_t                 experts             = 0;      // the weight's expert count
    expert_residency_counts counts;
};

// The op leaves the hybrid route only when the island can run every host expert and nothing else is left over: each
// expert is planned, on the host or on the op's own device, and at least one is on the host. With no device expert
// the island runs the whole op. With some, the op is split only if the batched executor takes the device experts;
// otherwise it stays hybrid, since the retained per-expert path cannot read every device layout.
static inline moe_pp_cpu_split moe_pp_cpu_split_choose(const moe_pp_cpu_split_facts & f) {
    if (!f.cpu_decided || !f.triplet_role || !f.island_runs_type) {
        return moe_pp_cpu_split::NONE;
    }
    const expert_residency_counts & c = f.counts;
    if (f.experts <= 0 || c.found != f.experts || c.host <= 0 || c.on_device != c.on_target) {
        return moe_pp_cpu_split::NONE;
    }
    if (c.on_target == 0) {
        return moe_pp_cpu_split::ISLAND;
    }
    return f.executor_takes_part ? moe_pp_cpu_split::EXECUTOR_AND_ISLAND : moe_pp_cpu_split::NONE;
}

// Why a layer answered RING_UNAVAILABLE, for the phase's once-per-prompt WARN (lead ruling c-kcyf): the first rule that
// holds, in this order. A layer only the plan's backing keeps from the executor comes first
// (moe_stream_layer_mapped_only): the executor would claim it once its mapped experts were pinned, so the plan's choice
// is the cause to name. Any other layer the executor does not claim comes next, since the ring serves the executor only
// (W2). geo is what moe_stream_ring_size gave for idx; its all-zero answer past the index's first three rules is the
// cap, an eleventh of the resident plus lent expert bytes (llama.cpp-7999; its overflow guards refuse sizes far above
// any resident expert set too). A window of 0 slots is no planned executor slot (before the load publishes the
// inventory globals), or a slot that holds no expert. The last name is unreachable while the cost model's stage unit is
// one streamable matrix (moe_stream_layer_info::matrix_bytes_max), since a region of window_slots >= 1 slots holds the
// largest streamable matrix in each slot; it is there so that no ring-unavailable line goes unexplained.
static inline const char * moe_stream_ring_unavailable_rule(const moe_stream_plan_index &    idx,
                                                            const moe_stream_layer_info &    li,
                                                            const moe_stream_ring_geometry & geo,
                                                            bool                             in_order,
                                                            bool                             reserve_failed) {
    if (moe_stream_layer_mapped_only(li)) {
        return "host experts left mapped by the plan";
    }
    if (!moe_stream_layer_claimed(li)) {
        return "executor does not claim";
    }
    if (idx.host_matrices_per_layer_max == 0) {
        return "no host matrices of a streamable type";
    }
    if (idx.matrix_bytes_max == 0) {
        return "no matrix bytes";
    }
    if (idx.window_slots == 0) {
        return "no executor window";
    }
    if (geo.n_slots == 0) {
        return "ring exceeds an eleventh of resident plus lent expert bytes";
    }
    if (!in_order) {
        return "queue not in order";
    }
    if (reserve_failed) {
        return "reserve refused";
    }
    return "region smaller than the largest streamable matrix";
}

// The items of `li` one window stages: the layer's items of `role` whose expert is in `experts`, in the order of
// `experts`. An expert with no host item of that role (device-resident) has nothing to stage, an item the executor does
// not claim (staging NONE) is never staged, and an expert listed twice is staged once.
static inline std::vector<moe_stream_item> moe_stream_window_items(const moe_stream_layer_info & li,
                                                                   expert_tensor_role            role,
                                                                   const int32_t *               experts,
                                                                   size_t                        n) {
    std::vector<moe_stream_item> out;
    for (size_t i = 0; experts != nullptr && i < n; ++i) {
        bool listed = false;
        for (const moe_stream_item & taken : out) {
            listed = listed || taken.expert_id == experts[i];
        }
        for (size_t j = 0; !listed && j < li.items.size(); ++j) {
            const moe_stream_item & item = li.items[j];
            if (item.role == role && item.expert_id == experts[i] && item.staging != moe_stream_staging::NONE) {
                out.push_back(item);
                listed = true;
            }
        }
    }
    return out;
}

// The experts one executor phase holds on a layer that reads ring windows: G_plan (the index's window_experts), the
// phase the f16 slot holds, and 0 with no ring geometry. Not the region's slots: a phase spans every active expert of the
// dispatch, device-resident and host, while its window stages only the phase's host matrices of one role
// (moe_stream_window_items), at most min(G_plan, the role's host matrices) <= min(G_plan, role_items_max), which is
// window_slots, a region. A ring geometry exists only for window_slots >= 1, so G_plan >= 1 wherever this is not 0.
static inline uint32_t moe_stream_phase_experts(const moe_stream_plan_index &    idx,
                                                const moe_stream_ring_geometry & geo) {
    return geo.n_slots != 0 ? idx.window_experts : 0;
}

// True iff a window is exposed: staged with no earlier window of its layer to hide under, which is only the layer's
// first window in the micro-batch. Every later window has the window before it to hide under, which prefetches the
// next one (see moe_stream_window_request), and no window prefetches across layers. begin_ubatch resets the last
// window's layer, so a micro-batch's first window is exposed even when it is the layer the last micro-batch ended at.
// `prev_layer` is the layer of the window before this one, -1 for none. The window's role and phase play no part, so
// the predicate takes neither.
static inline bool moe_stream_window_exposed(int layer, int prev_layer) {
    return layer != prev_layer;
}

// The id moe_stream_region_reads keys a region's window by: one per (layer, role, phase), never UINT32_MAX. A role has
// fewer than 4096 phases, and MAX_LAYERS layers x 4 roles x 4096 phases fit 32 bits.
static inline uint32_t moe_stream_window_id(int layer, expert_tensor_role role, size_t phase) {
    constexpr uint32_t roles = static_cast<uint32_t>(detail::MOE_STREAM_ROLE_SLOTS);
    static_assert(static_cast<uint32_t>(moe_exec_decision_log::MAX_LAYERS) <= UINT32_MAX / (roles * 4096u),
                  "moe_stream_window_id: MAX_LAYERS x the role slots x 4096 phases must fit 32 bits");
    GGML_ASSERT(layer >= 0 && layer < moe_exec_decision_log::MAX_LAYERS && phase < 4096);
    return static_cast<uint32_t>(layer) * roles * 4096u +
           static_cast<uint32_t>(detail::moe_stream_role_slot(role)) * 4096u + static_cast<uint32_t>(phase);
}

// True iff a lease's retained owner lets the ring copy from it directly (llama.cpp-9y0p): a host-pinned WEIGHT
// allocation in one of this device's host zones, the shape mem-ops.cpp copies without a host bounce (a host zone of
// another device lives in another context). Any other lease would take the staged path, which the ring never does.
static inline bool moe_stream_owner_streamable(const alloc_metadata & owner, int device) {
    return owner.tier == alloc_tier::HOST_PINNED && owner.role == alloc_role::WEIGHT &&
           owner.host_zone != host_zone_id::COUNT && owner.device == device;
}

// A layer's rates, one source per fact (llama.cpp-kp1l). Each starts at the per-type seeds over the layer's host mix.
//   h2d:     the device's tuning-cache record where it measured, else `probed_h2d_gbps` (the device's own resolved rate
//            from ggml_sycl_measure_h2d_pinned: 0 when the probe has not measured or read one back), else the seed. A
//            run with the tuning cache disabled, or a record the store refused, still prices with the probed rate.
//   dev:     each type's recorded rate (the record's per-type slot, which has no writer yet), else its seed, as a
//            byte-weighted harmonic mean over the mix.
// A value is taken only when finite and positive. The environment overrides apply last and win over all of them. The
// record's reorder_gbps is not read: the ring reorders nothing.
static inline moe_exec_rates moe_stream_rates_assemble(const std::vector<std::pair<ggml_type, size_t>> & host_mix,
                                                       const ggml_sycl_moe_exec_rates_record *           record,
                                                       double             probed_h2d_gbps,
                                                       moe_exec_getenv_fn getenv_fn) {
    moe_exec_rates r = moe_exec_rates_seed(host_mix);
    if (record != nullptr && detail::moe_stream_rate_measured(record->h2d_gbps)) {
        r.h2d_gbps = record->h2d_gbps;
    } else if (detail::moe_stream_rate_measured(probed_h2d_gbps)) {
        r.h2d_gbps = probed_h2d_gbps;
    }
    if (record != nullptr) {
        // The device GEMM rate is the byte-weighted harmonic mean over the mix, as the seed's is, of each type's
        // recorded rate, else its seed.
        double bytes = 0.0;
        double us    = 0.0;
        for (const std::pair<ggml_type, size_t> & tb : host_mix) {
            double rate = moe_exec_dev_gflops_seed(tb.first);
            for (uint32_t i = 0; i < record->n_types && i < static_cast<uint32_t>(GGML_TYPE_COUNT); ++i) {
                if (record->types[i] == static_cast<int32_t>(tb.first) &&
                    detail::moe_stream_rate_measured(record->dev_gflops[i])) {
                    rate = record->dev_gflops[i];
                }
            }
            bytes += static_cast<double>(tb.second);
            us += static_cast<double>(tb.second) / rate;
        }
        if (bytes > 0.0) {
            r.dev_gflops = bytes / us;
        }
    }
    moe_exec_rates_apply_env(r, getenv_fn);
    return r;
}

// True iff a prompt MUL_MAT_ID of `layer` in graph `graph_seq` starts a micro-batch: none is live, the layer is below
// the current one, or it is the current layer again in a new graph. A new graph at a higher layer carries the
// micro-batch on, since a split micro-batch spans several graph_compute calls.
static inline bool moe_stream_ubatch_starts(bool     live,
                                            int      layer,
                                            int      cur_layer,
                                            uint64_t graph_seq,
                                            uint64_t cur_graph_seq) {
    return !live || layer < cur_layer || (layer == cur_layer && graph_seq != cur_graph_seq);
}

// True iff a layer's decision moves bytes: the decision is RING and GGML_SYCL_MOE_EXEC is not cpu. AUTO stages when the
// cost model chose the ring, and ring forces that choice in moe_exec_weigh (llama.cpp-3460, lifting lead ruling
// c-3skf). What the ring stages, the batched prompt executor (llama.cpp-3460) consumes (W2).
static inline bool moe_stream_stage_now(const moe_exec_decision & d, moe_exec_policy policy) {
    return d.choice == moe_exec_choice::RING && policy != moe_exec_policy::CPU;
}

// A prompt's loans for its short ring (llama.cpp-3460, c-0tmn). end_prompt resets it; a micro-batch does not.
struct moe_stream_loan_latch {
    bool     asked         = false;  // a loan was asked this prompt
    bool     refused       = false;  // one came back REFUSED, or none could be sized: ask for no other until end_prompt
    bool     unconverged   = false;  // the refusal was the sizing's: no ring of the plan a loan would leave fits
    uint64_t refusals_seen = 0;      // the device's REFUSED count at the last ask
    // When the sizing refused, why, for the once-per-prompt WARN: the post-loan geometries it computed and the last
    // post-loan ring. No step means no plan or no ring; after a step, 0 slots mean the ring exceeded the cap, and
    // otherwise it did not grow, or the bound was spent.
    uint32_t sizing_steps  = 0;
    uint32_t post_slots    = 0;
    size_t   post_bytes    = 0;
};

// What sizes a short ring's loan from the plan the loan would leave: the plan and the device the ring
// was sized for, the geometry its reserve was short of, and the same hooks and executor window that sized it
// (moe_stream_plan_ring_geometry). Plain data, read during one call: `plan` is the caller's for that call only.
struct moe_stream_loan_sizer {
    const placement_plan *       plan           = nullptr;
    int                          device         = -1;
    moe_stream_ring_geometry     geo            = {};
    void *                       graph_ctx      = nullptr;
    moe_stream_library_claims_fn library_claims = nullptr;
    moe_stream_window_hints      hints          = {};
};

// A loan sized from the plan it leaves (moe_stream_loan_size_post_loan).
struct moe_stream_loan_sizing {
    // The post-loan ring is the one the request was sized for, or a smaller one in its slot size (covered).
    bool                     converged  = false;
    size_t                   bytes      = 0;   // the request: the sized-for ring's slots not held, times its slot size
    moe_stream_ring_geometry geo        = {};  // the last post-loan ring: when converged, the one prepare() reserves
    uint32_t                 steps      = 0;   // post-loan geometries computed
    uint32_t                 n_triplets = 0;   // triplets the request selects
};

static inline moe_stream_loan_sizing moe_stream_loan_size_post_loan(const moe_stream_loan_sizer & sizer,
                                                                    size_t                        bytes_short);

enum class moe_stream_loan_step : uint8_t {
    NONE,     // nothing asked: no shortfall, no request hook, or a loan this prompt was refused
    REQUEST,  // a loan of the shortfall was asked for the next graph boundary
    REFUSED,  // the loan asked last came back REFUSED: the latch holds, and the caller WARNs once
};

// What a short ring reserve does about its shortfall (llama.cpp-3460, closing c-0tmn for production). ring_ready()
// calls this from its reserve-failed branch, so once per micro-batch (the reserve latch stops the later layers before
// the reserve, c-i8rz), with the bytes the WEIGHT zone was short of as moe_stream_ring::reserve reported them and the
// ring's slot size, which the loan counts them in (llama.cpp-9x8t). It asks for a loan at the next graph boundary
// (ggml_backend_sycl_synchronize runs it, c-tdra), and the next micro-batch's reserve tries again. A REFUSED count that
// moved since the last ask means that loan was refused: retrying would refuse again, so the latch holds until
// end_prompt. An ACCEPTED loan that still left the ring short, or a BUSY one, leaves the count alone, so the next short
// micro-batch asks again; a repeated request is harmless, since the largest since the last boundary wins.
// With a `sizer`, the loan is sized from the plan it leaves (moe_stream_loan_size_post_loan): lent triplets become host
// matrices, which can widen the window and so the ring the next micro-batch reserves. The request is that converged
// loan, in that geometry's slots. When no loan converges, none is asked: the latch holds as for a refused loan, and
// REFUSED is answered once. A null `sizer` has no plan to size against, and asks for the shortfall as reported, in
// `slot_bytes`.
static inline moe_stream_loan_step moe_stream_loan_on_short_reserve(moe_stream_loan_latch &       latch,
                                                                    int                           device,
                                                                    size_t                        bytes_short,
                                                                    size_t                        slot_bytes,
                                                                    moe_stream_request_loan_fn    request_loan,
                                                                    moe_stream_loan_refusals_fn   loan_refusals,
                                                                    const moe_stream_loan_sizer * sizer) {
    if (request_loan == nullptr || latch.refused || bytes_short == 0) {
        return moe_stream_loan_step::NONE;
    }
    const uint64_t refusals_now = loan_refusals != nullptr ? loan_refusals(device) : 0;
    if (latch.asked && refusals_now != latch.refusals_seen) {
        latch.refused = true;
        return moe_stream_loan_step::REFUSED;
    }
    size_t bytes = bytes_short;
    size_t slot  = slot_bytes;
    if (sizer != nullptr) {
        const moe_stream_loan_sizing sized = moe_stream_loan_size_post_loan(*sizer, bytes_short);
        if (!sized.converged) {
            latch.refused      = true;
            latch.unconverged  = true;
            latch.sizing_steps = sized.steps;
            latch.post_slots   = sized.geo.n_slots;
            latch.post_bytes   = sized.geo.bytes;
            return moe_stream_loan_step::REFUSED;
        }
        bytes = sized.bytes;
        slot  = sized.geo.slot_bytes;
    }
    latch.asked         = true;
    latch.refusals_seen = refusals_now;
    request_loan(device, bytes, slot);
    return moe_stream_loan_step::REQUEST;
}

// Only the packed hybrid uses this bound; the ordinary stream policy is unchanged.
static inline bool moe_stream_q8_batch(uint32_t tokens) {
    return tokens >= 128 && tokens <= 512;
}

static inline size_t moe_stream_q8_gpu_target(size_t rows) {
    return (rows * 67 + 99) / 100;
}

struct moe_stream_q8_split {
    size_t touched     = 0;
    size_t gpu_experts = 0;
    size_t gpu_rows    = 0;
};

// Count only the already captured ids. The stream decision never retains a pointer to the snapshot.
static inline moe_stream_q8_split moe_stream_q8_tail_split(const std::vector<int32_t> & ids, uint32_t tokens) {
    if (!moe_stream_q8_batch(tokens) || tokens == 512 || ids.size() != tokens * 8) {
        return {};
    }
    uint32_t            counts[256] = {};
    uint32_t            last[256]   = {};
    moe_stream_q8_split split;
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto     id    = static_cast<uint32_t>(ids[i]);
        const uint32_t token = 1 + i / 8;
        if (id >= 256 || last[id] == token) {
            return {};
        }
        last[id] = token;
        split.touched += counts[id]++ == 0;
    }
    std::sort(counts, counts + 256, [](uint32_t a, uint32_t b) { return a > b; });
    while (split.gpu_rows < moe_stream_q8_gpu_target(ids.size())) {
        split.gpu_rows += counts[split.gpu_experts++];
    }
    return split;
}

// Full-ring pricing charges every touched matrix to PCIe. A packed tail transfers only the
// prefix weights. Charge both input directions at the probed link rate, outside the overlap.
static inline moe_exec_decision moe_stream_q8_tail_weigh(const moe_exec_layer_inputs & in,
                                                         const moe_exec_rates &        rates,
                                                         const moe_stream_q8_split &   split) {
    auto d = moe_exec_weigh(in, rates, moe_exec_policy::AUTO);
    if (d.reason != moe_exec_reason::CHEAPER) {
        return d;
    }
    const size_t rows = size_t(in.n_tokens) * in.n_expert_used;
    if (!split.gpu_experts || split.gpu_experts >= split.touched || split.touched > size_t(in.n_expert) ||
        !split.gpu_rows || split.gpu_rows >= rows) {
        d.choice = moe_exec_choice::CPU;
        d.reason = moe_exec_reason::DECLINED;
        return d;
    }
    const double bytes = double(in.host_expert_bytes) / in.n_expert;
    const double ops   = moe_exec_layer_gflop(in) * 1e6 / rows;
    const auto   cpu   = [&](size_t experts, size_t n) {
        return std::max(bytes * experts / (rates.cpu_gbps * 1e3), ops * n / rates.cpu_gflops) + rates.cpu_fixed_us;
    };
    // Use the conservative per-row seed, not the much higher FP16 GEMM rate, for direct dots.
    const double link = rates.h2d_gbps * 1e3;
    const double gpu  = bytes * split.gpu_experts / link + rates.dev_fixed_us +
                       ops * split.gpu_rows / std::min(rates.dev_gflops, MOE_EXEC_DEV_GFLOPS_PER_ROW_SEED);
    const size_t suffix = rows - split.gpu_rows;
    // Gate and up each download one input per token; down downloads one per route.
    const size_t floats = 2 * 2048 * in.n_tokens + 512 * rows + (2 * 512 + 2048) * suffix;
    d.p_touch           = double(split.touched) / in.n_expert;
    d.regime            = moe_exec_regime::ROUTED_ONLY;
    d.t_cpu_us          = cpu(split.touched, rows);
    d.t_ring_us         = std::max(cpu(split.touched - split.gpu_experts, suffix), gpu) + floats * sizeof(float) / link;
    d.choice            = d.t_ring_us < d.t_cpu_us ? moe_exec_choice::RING : moe_exec_choice::CPU;
    return d;
}

// ---- Split oracle (llama.cpp-d361, H1): offline, decides nothing --------------------------------------------------
// Prices every whole-expert prefix of one host-backed layer-batch, in the descending-reuse order the 67% rule already
// uses, as: serial preparation + max(device path, host path) + unhidden return and scatter. Nothing calls it on an
// admission or execution path; H2 decides whether any caller may. A rate that is zero, negative or not finite is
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

// What begin_layer and window_begin need beyond their plan, cache and queue: the op's shape for the cost model, the
// backend's one policy and decision log (ggml_sycl_moe_exec_config(), ggml_sycl_moe_exec_log()), and two answers only
// the graph has, from the backend's MUL_MAT_ID scan: the host AOS lease of one of a layer's experts (keyed from that
// layer's weight tensor, as the hybrid path's host route keys it), and whether the library executor claims a layer's
// weight (llama.cpp-3460), which decides what the ring stages (W2).
struct moe_stream_op {
    uint32_t                n_tokens      = 0;  // ids->ne[1]
    int                     n_expert      = 0;  // src0->ne[2]
    int                     n_expert_used = 0;  // ids->ne[0]
    uint64_t                graph_seq     = 0;  // the context's graph_compute_seq
    moe_exec_policy         policy        = moe_exec_policy::AUTO;
    moe_exec_decision_log * log           = nullptr;
    void *                  graph_ctx     = nullptr;
    // The host lease of (layer, expert, role) and its bytes, or an invalid handle.
    mem_handle (*host_lease)(void * graph_ctx, int layer, int expert_id, expert_tensor_role role, size_t * bytes) =
        nullptr;
    // Unset, the library executor claims no weight and nothing stages for it (moe_stream_plan_index_build).
    moe_stream_library_claims_fn library_claims = nullptr;
    // Unset, a short ring reserve asks for no loan (moe_stream_loan_on_short_reserve).
    moe_stream_request_loan_fn   request_loan   = nullptr;
    // Unset, a requested loan is never seen refused, so every short micro-batch asks again.
    moe_stream_loan_refusals_fn  loan_refusals  = nullptr;
    // The layer GGML_SYCL_MOE_EXEC_DECLINE_LAYER forces off the executor (moe_stream_layer_declined); -1 is none.
    int                          decline_layer  = -1;

    // The executor's phase the ring is sized to: the device's planned f16 weight slot and the group cap, handed as is
    // to moe_stream_plan_ring_geometry. Unset (0 slot bytes), there is no window and no ring.
    moe_stream_window_hints window;
    // Opt-in only. The caller owns this immutable publication; never retain its graph or tensors.
    std::weak_ptr<const placement_plan> late_plan;
    bool q8_hybrid = false;  // automatic policy only; never override an explicit CPU or ring decision
    moe_stream_q8_split q8_tail;
};

// A partially resident layer needs its existing device GEMM grouping and CPU island.
// Require all three roles to be streamable, not just a host entry for each expert.
static inline bool moe_stream_q8_hybrid_layer(const moe_stream_layer_info & li, const moe_stream_op & op) {
    return op.q8_hybrid && op.policy == moe_exec_policy::AUTO && moe_stream_q8_batch(op.n_tokens) &&
           op.n_expert == 256 && op.n_expert_used == 8 && li.n_host_experts == op.n_expert &&
           li.n_streamable == 3 * op.n_expert &&
           li.role_items[detail::moe_stream_role_slot(expert_tensor_role::GATE)] == op.n_expert &&
           li.role_items[detail::moe_stream_role_slot(expert_tensor_role::UP)] == op.n_expert &&
           li.role_items[detail::moe_stream_role_slot(expert_tensor_role::DOWN)] == op.n_expert &&
           li.host_mix.size() == 1 && li.host_mix.front().first == GGML_TYPE_Q8_0;
}

// A device-first split saw no streamable weights. Size against the plan alone, but do not reserve here.
// This is an upper bound, not an executor claim. Reject a partial budget without changing either output.
static inline bool moe_stream_late_prepare(const placement_plan &     plan,
                                          int                        device,
                                          const moe_stream_op &      op,
                                          moe_stream_plan_index &    index,
                                          moe_stream_ring_geometry & geo) {
    if (op.late_plan.lock().get() != &plan || device < 0 || plan.device_id != device || plan.multi_device ||
        !plan.moe_stream_ring_reserve_bytes || index.host_matrices_per_layer_max != 0 || index.layers.empty() ||
        op.policy == moe_exec_policy::CPU || op.n_tokens <= 1 || !op.library_claims) {
        return false;
    }
    moe_stream_plan_index candidate;
    const auto all = [](void *, int, expert_tensor_role) { return true; };
    const auto sized = moe_stream_plan_ring_geometry(plan, device, nullptr, all, op.window, &candidate);
    if (sized.n_slots == 0 || sized.bytes > plan.moe_stream_ring_reserve_bytes) {
        return false;
    }
    index = std::move(candidate);
    geo   = sized;
    return true;
}

// Ask the live graph once per role, at this layer's first op. No partial grant survives a missing weight.
static inline bool moe_stream_late_claim(const moe_stream_layer_info & li, const moe_stream_op & op) {
    if (!op.graph_ctx || !op.library_claims || !moe_stream_layer_claimed(li)) {
        return false;
    }
    bool checked[detail::MOE_STREAM_ROLE_SLOTS] = {};
    for (const auto & item : li.items) {
        const int slot = detail::moe_stream_role_slot(item.role);
        if (!checked[slot] && !op.library_claims(op.graph_ctx, item.layer, item.role)) {
            return false;
        }
        checked[slot] = true;
    }
    return true;
}

// A short speculative reserve must release every acquired slot, never ask for a loan or keep a partial ring.
static inline moe_stream_request_loan_fn moe_stream_reserve_loan(const moe_stream_op & op, bool late) {
    return late ? nullptr : op.request_loan;
}

// Why the resolver refused a staged ring slot (llama.cpp-o9uw). The enumerators name the causes; the staged branch's
// lambda in ggml_sycl_build_moe_resolved_batch fixes the order they are asked in. RECIPE covers both the missing
// recipe, asked before the route, and the recipe validator's refusal, asked after it. NONE means served.
enum class moe_staged_route_refusal : uint8_t {
    NONE,
    CLAIMED,      // the entry's consumer is the batched prompt executor, which reads the slot itself
    UNSUPPORTED,  // the capability query answers no kernel for the type in the entry's layout
    KERNEL,       // it answers a kernel other than the plain MMVQ_COMPAT
    VIEW,         // the slot resolves to no device pointer
    LAYOUT,       // the slot's resolved layout is not the entry's
    ROUTE,        // validate_moe_batch_route refuses the route
    RECIPE,       // the recipe is missing, or validate_moe_execution_recipe refuses it
};

inline const char * moe_staged_route_refusal_name(moe_staged_route_refusal refusal) {
    switch (refusal) {
        case moe_staged_route_refusal::NONE:
            return "served";
        case moe_staged_route_refusal::CLAIMED:
            return "claimed";
        case moe_staged_route_refusal::UNSUPPORTED:
            return "unsupported";
        case moe_staged_route_refusal::KERNEL:
            return "kernel";
        case moe_staged_route_refusal::VIEW:
            return "view";
        case moe_staged_route_refusal::LAYOUT:
            return "layout";
        case moe_staged_route_refusal::ROUTE:
            return "route";
        case moe_staged_route_refusal::RECIPE:
            return "recipe";
    }
    return "unknown";
}

// The ring regions' last uses, as reusing a region needs them (lead ruling c-o9uw-1), keyed by window (W4 of
// docs/plans/2026-10-24-prefill-window-ring.md): per region, the window its last fill holds (moe_stream_window_id;
// UINT32_MAX: none since the ring was reserved) and that window's read gate once the executor records one, an event
// behind every dequant that read the window. A region turns over several times per layer, so the gate is the window's,
// never a layer's. stage_window() refills a region, window_done() records a window's read gate and reset() starts both
// regions over, for a new ring or a torn-down one, so a gate recorded for one fill is never taken for another.
// Templated on the event so test-moe-stream-phase drives it without a SYCL object; moe_stream_phase holds it over
// sycl::event.
template <typename event_t> struct moe_stream_region_reads {
    uint32_t               window[2] = { UINT32_MAX, UINT32_MAX };
    std::optional<event_t> read_gate[2];

    // A copy went into `region`: it now holds window `w`, with no read gate until w's readers record one.
    void refill(int region, uint32_t w) {
        window[region] = w;
        read_gate[region].reset();
    }

    // `readers_done` follows every dequant that read window `w`, so it is the read gate of the region holding w. A
    // region refilled since holds another window and takes nothing of w's, and the no-window id names no region.
    void window_done(uint32_t w, const event_t & readers_done) {
        for (int r = 0; r < 2 && w != UINT32_MAX; ++r) {
            if (window[r] == w) {
                read_gate[r] = readers_done;
            }
        }
    }

    void reset() {
        for (int r = 0; r < 2; ++r) {
            window[r] = UINT32_MAX;
            read_gate[r].reset();
        }
    }
};

// The key a window's timing record is kept under (moe_stream_window_timeline): the micro-batch's sequence number and
// the window's id, since a window id names the same (layer, role, phase) again in every micro-batch.
static inline uint64_t moe_stream_window_timing_key(uint64_t ubatch_seq, uint32_t window) {
    return (ubatch_seq << 32) | window;
}

// The per-window timing GGML_SYCL_MOE_EXEC_TRACE=2 prints, one record per window, kept by the phase over sycl::event
// and flushed at the synchronize boundary, where the host has already waited for the compute queue, so every mark of
// a begun window follows only finished work and reading its device times never waits on the compute path. Disabled
// (below trace level 2) it records nothing. Enabled, at() grows `records` on the submitting thread inside graph
// compute, a trace-only allocation path, and clear() keeps the vector's capacity, so later prompts of the same shape
// reuse it. The submitting thread is the only writer, so the records take no lock. Templated on the event so
// test-moe-stream-phase drives it without a SYCL object.
//
// The device times come from marks, never from the copies: the copy queue has no profiling (unified_cache's
// constructor), and no copy event is read for its times or asked for its status. The producer marks are empty kernels
// on the phase's timing queue (moe_stream_phase::timing_queue), submitted by stage_window: free and start
// just before the window's first copy, the end mark behind its last copy. The free mark waits on everything the first
// copy waits on except its read gate (the region's gate, the host entry's ready event and the copy queued before it
// on the in-order copy queue); the start mark on the same plus the read gate. Each figure and where it comes from:
//   bytes            the window's own copies' bytes: those staged for it, whichever window_begin call staged them
//                    (a prefetched window's copies go in during the window before it)
//   exposed          moe_stream_window_exposed: the layer's first window, which nothing staged ahead
//   submit_us        host time inside window_begin plus any delayed prefetch for the next window; excludes
//                    the reader submissions between them
//   copy_us          device time of the window's copies: the start mark's command_end to the end mark's command_end.
//                    The copy queue is in order, so the span covers every copy of the window (and any other
//                    submitter's work interleaved on that queue), plus the timing queue's own latency at both ends.
//                    -1 when the window copied nothing itself or a mark has no device times
//   readers_wait_us  how long the window's first copy waited FOR its read gate (the barrier behind the dequants, or
//                    the NVFP4 WOQ repack, of the window the region last held, or the compute-queue barrier that
//                    stands in for it): the gate's command_end minus the free mark's, the moment every other
//                    dependency of the copy was done. Clamped at 0. A large value means the copy queue sat waiting
//                    for the compute queue to release the region. -1 when the copies waited on no read gate, or the
//                    gate or a mark has no device times. Other submitters' work on the copy queue is not seen
//   start_lag_us     the start mark's command_end minus the read gate's, clamped at 0: how late the copy could begin
//                    after the gate released it. The start mark waits on the gate, so it never ends before it; a large
//                    value means another dependency (the copy queued before, the region's gate, the host entry) was
//                    still running, i.e. the gate was NOT what held the copy. -1 when the copies waited on no read
//                    gate, or the start mark or the gate has no device times
//   launches         the dequant kernels, or a windowed NVFP4 op's WOQ repack call (Inkling Task 29f2
//                    (llama.cpp-8rmg)), and the GEMM groups the executor submitted for the window
//
// The companion stage line follows the staged key, including prefetch or restaging, not the window_begin call.
// resolve_us covers successful host leases through slot acquisition and host.resolve; enqueue_us covers
// mem_copy_async (including its own endpoint checks) and retaining both handles, excluding the marker submits.
// consumer_ns and ready_ns bracket the actual staging barrier after deferred resolution on the in-order compute
// stream. exposure_us is the part of that interval before the independent copy end mark. This bounds potential
// delay, not measured idle time: both queues include marker latency, but a late end mark cannot extend the bracket.
// Missing timestamps print 0 and give exposure -1. Never subtract a host time from a device time.
template <typename event_t> struct moe_stream_window_timeline {
    struct record {
        uint64_t               key          = 0;
        bool                   begun        = false;  // window_begin named it; a prefetch never begun prints nothing
        int                    layer        = -1;
        expert_tensor_role     role         = expert_tensor_role::UNKNOWN;
        size_t                 phase        = 0;
        bool                   exposed      = false;
        double                 submit_us    = 0.0;
        double                 resolve_us   = 0.0;
        double                 enqueue_us   = 0.0;
        size_t                 bytes        = 0;
        uint32_t               launches     = 0;
        uint32_t               n_copies     = 0;
        bool                   start_marked = false;  // the free and start marks are the window's first copy's
        bool                   end_marked   = false;  // the end mark follows the window's last copy
        event_t                free_mark{};
        event_t                start_mark{};
        event_t                end_mark{};
        std::optional<event_t> reuse_gate;  // the read gate the window's copies waited on
        std::optional<event_t> consumer_mark;
        std::optional<event_t> consumer_ready;
        bool                   readers_submitted = false;
    };

    bool                   enabled = false;  // trace level 2
    std::vector<record>    records;
    std::optional<event_t> queue_tail;       // the latest copy recorded; a flush keeps it, the phase resets it

    void clear() { records.clear(); }

    // The latest record under `key`: a window's records are recent, so the search runs from the back.
    record * find(uint64_t key) {
        for (size_t i = records.size(); i-- > 0;) {
            if (records[i].key == key) {
                return &records[i];
            }
        }
        return nullptr;
    }

    record & at(uint64_t key) {
        record * r = find(key);
        if (r != nullptr) {
            return *r;
        }
        records.emplace_back();
        records.back().key = key;
        return records.back();
    }

    // stage_window() is about to submit the first copy of the window under `key`: `free_mark` and `start_mark` follow
    // that copy's dependencies without and with `gate`, its read gate. A later stage of the same window keeps them.
    void marked(uint64_t                       key,
                const event_t &                free_mark,
                const event_t &                start_mark,
                const std::optional<event_t> & gate) {
        if (!enabled) {
            return;
        }
        record & r = at(key);
        if (r.n_copies == 0 && !r.start_marked) {
            r.start_marked = true;
            r.free_mark    = free_mark;
            r.start_mark   = start_mark;
            r.reuse_gate   = gate;
        }
    }

    // stage_window() copied `bytes` for the window under `key`, as `copy`, which the next free mark waits behind.
    void copied(uint64_t key, const event_t & copy, size_t bytes) {
        if (!enabled) {
            return;
        }
        record & r = at(key);
        queue_tail = copy;
        ++r.n_copies;
        r.bytes += bytes;
    }

    // stage_window() submitted its last copy for the window under `key`, and `end_mark` follows it.
    void ended(uint64_t key, const event_t & end_mark) {
        if (!enabled) {
            return;
        }
        record & r   = at(key);
        r.end_marked = true;
        r.end_mark   = end_mark;
    }

    // A stage with copies already has a record. Do not allocate another one on the enqueue path.
    void produced(uint64_t key, double resolve_us, double enqueue_us) {
        if (!enabled) {
            return;
        }
        if (record * r = find(key)) {
            r->resolve_us += resolve_us;
            r->enqueue_us += enqueue_us;
        }
    }

    // window_begin() ran for the window under `key`.
    void begun(uint64_t key, int layer, expert_tensor_role role, size_t phase, bool exposed, double submit_us) {
        if (!enabled) {
            return;
        }
        record & r  = at(key);
        r.begun     = true;
        r.layer     = layer;
        r.role      = role;
        r.phase     = phase;
        r.exposed   = exposed;
        r.submit_us = submit_us;
    }

    // The executor submitted `n` more dequants or GEMM groups for the window under `key`.
    void launched(uint64_t key, uint32_t n) {
        if (!enabled) {
            return;
        }
        record * r = find(key);
        if (r != nullptr) {
            r->launches += n;
        }
    }

    // One window line per begun window plus a stage line if it copied anything. Return the number of windows.
    // end_of(ev, &end_ns) answers a mark's or read gate's device command_end, false when it has none.
    template <typename end_fn, typename sink_fn> size_t flush(int device, end_fn end_of, sink_fn sink) {
        size_t printed = 0;
        for (const record & r : records) {
            if (!r.begun) {
                continue;
            }
            double     copy_us         = -1.0;
            double     readers_wait_us = -1.0;
            double     start_lag_us    = -1.0;
            uint64_t   start_end       = 0;
            const bool start_timed     = r.n_copies != 0 && r.start_marked && end_of(r.start_mark, &start_end);
            uint64_t   stop_end        = 0;
            const bool stop_timed      = r.n_copies != 0 && r.end_marked && end_of(r.end_mark, &stop_end);
            if (start_timed && stop_timed && stop_end >= start_end) {
                copy_us = static_cast<double>(stop_end - start_end) / 1e3;
            }
            uint64_t   gate_end   = 0;
            const bool gate_timed = start_timed && r.reuse_gate && end_of(*r.reuse_gate, &gate_end);
            // The moment the first copy could have started without its gate: the free mark waits on every other
            // dependency of that copy.
            uint64_t   free_end   = 0;
            if (gate_timed && end_of(r.free_mark, &free_end)) {
                readers_wait_us = gate_end > free_end ? static_cast<double>(gate_end - free_end) / 1e3 : 0.0;
            }
            if (gate_timed) {
                start_lag_us = start_end > gate_end ? static_cast<double>(start_end - gate_end) / 1e3 : 0.0;
            }
            char line[384];
            std::snprintf(line, sizeof(line),
                          "[MOE-EXEC-TRACE] window device %d layer %d role %s phase %zu bytes=%zu exposed=%d "
                          "submit_us=%.0f copy_us=%.0f readers_wait_us=%.0f start_lag_us=%.0f launches=%u",
                          device, r.layer, expert_tensor_role_name(r.role), r.phase, r.bytes, r.exposed ? 1 : 0,
                          r.submit_us, copy_us, readers_wait_us, start_lag_us, r.launches);
            sink(line);
            if (r.n_copies != 0) {
                uint64_t   consumer_ns = 0;
                const bool consumer_timed =
                    r.readers_submitted && r.consumer_mark && end_of(*r.consumer_mark, &consumer_ns);
                uint64_t   ready_ns = 0;
                const bool ready_timed =
                    r.readers_submitted && r.consumer_ready && end_of(*r.consumer_ready, &ready_ns);
                double exposure_us = -1.0;
                // A missing producer start does not invalidate a measured end, but reversed marks do.
                if (stop_timed && (!start_timed || stop_end >= start_end) && consumer_timed && ready_timed &&
                    ready_ns >= consumer_ns) {
                    const uint64_t end_ns = std::min(stop_end, ready_ns);
                    exposure_us = end_ns > consumer_ns ? static_cast<double>(end_ns - consumer_ns) / 1e3 : 0.0;
                }
                std::snprintf(
                    line, sizeof(line),
                    "[MOE-EXEC-TRACE] stage device %d ubatch=%u layer %d role %s phase %zu copies=%u "
                    "resolve_us=%.2f enqueue_us=%.2f copy_end_ns=%llu consumer_ns=%llu ready_ns=%llu exposure_us=%.2f",
                    device, static_cast<unsigned>(r.key >> 32), r.layer, expert_tensor_role_name(r.role), r.phase,
                    r.n_copies, r.resolve_us, r.enqueue_us, static_cast<unsigned long long>(stop_timed ? stop_end : 0),
                    static_cast<unsigned long long>(consumer_timed ? consumer_ns : 0),
                    static_cast<unsigned long long>(ready_timed ? ready_ns : 0), exposure_us);
                sink(line);
            }
            ++printed;
        }
        clear();
        return printed;
    }
};

// What the batched prompt executor asks of the ring for one window (W1): one phase of one (layer, role), and the window
// to prefetch under it. The executor's phases split a role's active experts, and the graph dispatches a layer's roles
// in the order GATE, UP, DOWN (the gated activation takes the gate output as src[0]), so the window after a phase is
// the next phase of its role, or phase 0 of the next role at the role's last phase. There is no cross-layer prefetch.
struct moe_stream_window_request {
    int                layer     = -1;
    expert_tensor_role role      = expert_tensor_role::UNKNOWN;
    size_t             phase     = 0;        // this phase's index within the role (0 = first)
    const int32_t *    experts   = nullptr;  // the phase's active experts, host and device mixed
    size_t             n         = 0;
    // The role whose phase 0 is prefetched; UNKNOWN prefetches the next phase of `role`.
    expert_tensor_role next_role = expert_tensor_role::UNKNOWN;
    const int32_t *    next      = nullptr;  // the prefetched phase's experts; null: no prefetch
    size_t             n_next    = 0;

    // An empty prediction means the split cannot vary. Otherwise even a whole prefetch is
    // speculative: the next projection can refuse its CPU suffix and need more experts.
    bool matches_prediction(const std::vector<int32_t> & predicted) const {
        return predicted.empty() || (predicted.size() == n && std::equal(predicted.begin(), predicted.end(), experts));
    }
};

// The resolver's STAGED_RING lookups over one prompt (llama.cpp-o9uw): how many it served and refused, and the refusals
// by cause and detail, so the trace says why a staged slot went unserved (plan Task 8). A detail is a string with
// static storage (a capability reason, or moe_batch_reject_reason_name's), or null. An entry the batched prompt
// executor reads, on a weight it takes whole, is neither: the resolver hands it off (llama.cpp-3460), and handed_off
// counts it apart, so a refusal is always a slot nobody reads.
struct moe_staged_route_tally {
    struct refusal_count {
        moe_staged_route_refusal refusal = moe_staged_route_refusal::NONE;
        const char *             detail  = nullptr;
        size_t                   n       = 0;
    };

    size_t                     served     = 0;
    size_t                     handed_off = 0;
    size_t                     refused    = 0;
    std::vector<refusal_count> refusals;  // one per distinct (cause, detail), in the order first seen

    void        count(moe_staged_route_refusal refusal, const char * detail);
    void        count_handoff();
    // "cause(detail)=n", or "cause=n" with no detail, per distinct (cause, detail), space-separated; empty when none.
    std::string refusals_text() const;
};

// The prompt phase of one device context (ggml_backend_sycl_context::moe_stream): the VRAM ring, the stage table and
// the current micro-batch's per-layer decisions.
//
// The ring serves the batched prompt executor only, a window at a time (W1, W2 of
// docs/plans/2026-10-24-prefill-window-ring.md). begin_layer weighs and decides a layer and stages nothing. On a layer
// the executor claims whole (executor_claims), the executor asks window_begin before it dequantizes a phase, which
// copies the phase's missing host matrices into a region and prefetches the next window into the other one, and it
// calls window_done behind the phase's dequants.
//
// Ordering (ruling A, c-3bde): the device orders everything, the host never waits or asks. A copy waits for its ring
// region's gate, and a region closes on an event after its last copy. Every slot holds AOS and is read in place by the
// executor's dequant kernel on the in-order compute queue (c-las5), while the copy that rewrites it runs on the copy
// queue, which no queue order puts after the dequant. So a refill also waits for the region's read gate, the barrier
// the executor submits behind the dequants of the window the region last held (window_done). With no read gate
// recorded, a compute-queue barrier submitted at the refill stands in (see stage_window()). The ring is offered only on
// an in-order compute queue.
//
// Lifetime (ruling D, c-fjx1): the ring's bytes go back only after the device's last use of them, on every exit path
// (end_prompt, a change of geometry, the destructor).
class moe_stream_phase {
  public:
    moe_stream_phase();
    ~moe_stream_phase();

    // A new micro-batch: the table and the decisions start over, and a refused ring reserve may be tried again; the
    // ring and its regions carry on.
    void                      begin_ubatch(uint32_t n_tokens);
    // Called at every prompt MUL_MAT_ID of `layer`; the first one per micro-batch decides. The cost model weighs the
    // layer, and a RING decision stands only on a layer the executor claims whole (moe_stream_executor_claims) once the
    // ring reserves, at the first such layer; anything else is RING_UNAVAILABLE. The layer the op's decline_layer names
    // is CPU, DECLINED, whatever the cost model chose (moe_stream_layer_declined). Nothing is staged here, and no layer
    // is weighed ahead: the executor stages its windows (window_begin), whose experts and cache are their own. A layer
    // below the last one, or the same layer in a new graph, starts a micro-batch (moe_stream_ubatch_starts). Returns
    // the layer's decision.
    moe_exec_decision         begin_layer(int                    layer,
                                          const placement_plan & plan,
                                          int                    device,
                                          sycl::queue &          ccs,
                                          const moe_stream_op &  op);
    const moe_stream_staged * find(int layer, int expert_id, expert_tensor_role role) const;
    // True iff slots were taken from the ring's current region since it last flipped.
    bool                      region_open() const;
    // After `layer`'s down op: an open region closes on `down_done`, a device event behind that op (see
    // ggml_sycl_moe_stream_layer_done). The read gates are the windows' (window_done), not the layer's.
    void                      layer_done(int layer, sycl::event down_done);
    // The first decode graph after a prompt: the table, the decisions and the ring go.
    void                      end_prompt();
    // Whether the last prompt end_prompt ended kept a whole ring reservation at any point (ring_ready()): a prompt
    // whose ring never engaged used none of the expert loan its short reserves asked for, so the backend returns that
    // loan at once instead of a triplet per decode graph (llama.cpp-i4ny). take_prompt_ended() answers true once after
    // each end_prompt that ended a prompt, so the backend reads the flag once per prompt.
    bool                      last_prompt_ring_engaged() const;
    bool                      take_prompt_ended();
    // The resolver's STAGED_RING lookups this prompt (llama.cpp-o9uw): NONE for an entry it served, else why it
    // refused the entry and left it to the route core, with the detail (moe_staged_route_tally). end_prompt reports and
    // clears them, or the destructor for a prompt no end_prompt ended: on the trace, and at WARN under an explicit ring
    // when any was refused.
    void                      count_staged_route(moe_staged_route_refusal refusal, const char * detail);
    // An entry the resolver handed to the batched prompt executor (llama.cpp-3460): the executor claims the layer
    // (executor_claims), so it reads the slot, and the lookup is no refusal.
    void                      count_executor_handoff();

    // True iff the batched prompt executor takes `layer`'s weights whole from the ring: the layer's decision is RING,
    // which begin_layer gives only to a layer the executor claims (moe_stream_executor_claims, asked again here), and
    // the ring is reserved (ring_ready()). A refused reserve answers false, and the layer stays hybrid.
    bool     executor_claims(int layer);
    // True iff the decision begin_layer made for `layer` in the current micro-batch is CPU, for any reason; a layer
    // with no host entry answers false. Ask it only after begin_layer for this op's layer: begin_layer is where a new
    // micro-batch is detected and the last one's decisions dropped, so before it the answer may be the last
    // micro-batch's.
    bool     cpu_decided(int layer) const;
    // Before the executor dequantizes one phase of (layer, role), on a layer executor_claims answered true for: every
    // host matrix of the window that the ring can take is in the stage table after this returns. One not there yet is
    // copied now, with the rest of its window, into a region of its own, on the copy queue behind the region's read
    // gate. With late_prefetch the caller submits req.next after window_done instead of here. Returns the experts that
    // are staged after the call; *misses, when given, is how many of them were not staged ahead, 0 for an exposed
    // window (moe_stream_window_exposed), the count the decision log's window counters take.
    uint32_t window_begin(const moe_stream_window_request & req,
                          unified_cache &                   cache,
                          const moe_stream_op &             op,
                          uint32_t *                        misses,
                          bool                              late_prefetch);
    void prefetch_after_readers(const moe_stream_window_request & req, unified_cache & cache, const moe_stream_op & op);
    // Trace level 2 only: sample the compute stream immediately before and after its staged-weight barrier.
    void     mark_window_consumer(int layer, expert_tensor_role role, size_t phase, sycl::queue & stream, bool after);
    // `readers_done` follows every dequant that read the window (layer, role, phase): it becomes the read gate of the
    // region holding that window. It frees nothing: the region's next refill waits for it.
    void     window_done(int layer, expert_tensor_role role, size_t phase, sycl::event readers_done);
    // The executor submitted `n` dequant kernels and GEMM groups for the window (layer, role, phase), for the window's
    // timing line (moe_stream_window_timeline). Records nothing below GGML_SYCL_MOE_EXEC_TRACE=2.
    void     window_launched(int layer, expert_tensor_role role, size_t phase, uint32_t n);
    // At the synchronize boundary, after the queue wait: WARN window and stage lines since the last flush, under
    // GGML_SYCL_MOE_EXEC_TRACE=2 (moe_stream_window_timeline), then the records go. Reading the marks' device times
    // there never waits on the compute path. Prints nothing below trace level 2.
    void     flush_window_timing();

    // The experts one executor phase holds (moe_stream_phase_experts): G_plan, 0 with no ring geometry. prepare() sets
    // the index and the geometry together, so both describe one plan.
    uint32_t phase_experts() const { return moe_stream_phase_experts(index_, geo_); }

    size_t staged_routes_served() const { return staged_routes_.served; }

    size_t staged_routes_refused() const { return staged_routes_.refused; }

    size_t staged_routes_handed_off() const { return staged_routes_.handed_off; }

    // This prompt's refusals by cause and detail (moe_staged_route_tally::refusals_text).
    std::string staged_route_refusals() const { return staged_routes_.refusals_text(); }

    // The times the ring was given back (teardown). The backend nulls the slot pointers its pointer tables copied out
    // of the stage table when this moves (llama.cpp-o9uw).
    uint64_t ring_releases() const { return ring_releases_; }
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // Puts `entry` in the stage table under (layer, expert_id, role), as stage_window() does, for a device test of the
    // route.
    void       test_insert_staged(int layer, int expert_id, expert_tensor_role role, moe_stream_staged entry);
    // Reserves the ring with `geo` on `device`, its barriers on `ccs`, as prepare() and the first claimed layer's
    // ring_ready() do; test_acquire_slot takes a slot of it with `layout`, as stage_window() does. For a device test of
    // a staged slot's lifetime (llama.cpp-o9uw).
    bool       test_reserve_ring(int device, const moe_stream_ring_geometry & geo, sycl::queue & ccs);
    mem_handle test_acquire_slot(ggml_layout_mode layout);
#endif

  private:
    struct layer_state {
        moe_exec_decision decision;
        bool              decided = false;
    };

    // One window stage's matrices, each one expert's matrix of the window's role.
    struct stage_counts {
        int    staged    = 0;  // copied into a slot
        int    exhausted = 0;  // skipped: no slot left in the region
        size_t bytes     = 0;  // AOS bytes copied
    };

    void              prepare(const placement_plan & plan, int device, sycl::queue & ccs, const moe_stream_op & op);
    size_t            ring_bytes_free() const;
    moe_exec_decision weigh(const moe_stream_layer_info & li, const moe_stream_op & op) const;
    moe_exec_decision decision_of(int layer) const;
    size_t       prefetch_next(const moe_stream_window_request & req, unified_cache & cache, const moe_stream_op & op);
    stage_counts stage_or_abort(const std::vector<moe_stream_item> & items,
                                int                                  layer,
                                expert_tensor_role                   role,
                                size_t                               phase,
                                unified_cache &                      cache,
                                const moe_stream_op &                op);
    stage_counts      stage_window(const std::vector<moe_stream_item> & items,
                                   uint32_t                             window_id,
                                   unified_cache &                      cache,
                                   const moe_stream_op &                op);
    bool              ring_ready(const moe_stream_loan_sizer * sizer);
    void              close_region(sycl::event region_done);
    void              reset_regions();
    sycl::event       compute_barrier();
    void              teardown(sycl::event last_use);
    void              report(int layer, const layer_state & st) const;
    void              report_window(int layer, expert_tensor_role role, size_t phase, const stage_counts & n) const;
    void              report_staged_routes();
    sycl::queue &     timing_queue();
    void              warn_ring_unavailable(const moe_stream_op & op, const moe_stream_layer_info & li);
    void              warn_loan_refused(size_t bytes_short) const;
    void              warn_partial_released(uint32_t held) const;
    void              mark_window_start(uint64_t                           key,
                                        const std::vector<sycl::event> &   deps,
                                        const std::optional<sycl::event> & gate);
    void              mark_window_end(uint64_t key, const sycl::event & last_copy);
    void              drop_window_timing(const std::exception & e);

    std::unique_ptr<moe_stream_ring>                ring_;
    // A refused reserve's ring and the slots it got, for the next micro-batch's ring_ready() to continue from while a
    // loan can still fund it. Only ring_ready() takes or stores it, end_prompt() checks it, teardown() drops it, and
    // nothing stages into it.
    std::unique_ptr<moe_stream_ring>                pending_ring_;
    std::unordered_map<uint64_t, moe_stream_staged> table_;           // key = moe_stream_table_key(layer, expert, role)
    std::vector<uint64_t>                           region_keys_[2];  // the table keys whose slots each region holds
    int                                             cur_region_       = 0;      // flips with every epoch_boundary
    bool                                            region_submitted_ = false;  // a copy went into it since
    sycl::event                                     region_last_;  // its last copy's event (see stage_window())
    moe_stream_plan_index                           index_;
    std::weak_ptr<const placement_plan>             late_plan_;
    bool                                            late_claim_ = false;
    std::unordered_map<int, layer_state>            layers_;
    std::optional<sycl::queue>                      ccs_;     // the compute queue the readers and the barriers run on
    moe_stream_ring_geometry                        geo_;
    moe_stream_window_hints                         window_;  // the executor window prepare() sized geo_ with
    ggml_sycl_moe_exec_rates_record                 record_             = {};
    int                                             device_             = -1;
    int                                             cur_layer_          = -1;
    uint64_t                                        cur_graph_seq_      = 0;
    uint32_t                                        n_tokens_           = 0;
    bool                                            ubatch_live_        = false;
    bool                                            prepared_           = false;
    bool                                            in_order_           = false;
    bool                                            reserve_failed_     = false;
    bool                                            record_valid_       = false;
    bool                                            record_looked_up_   = false;
    bool                                            warned_unavailable_ = false;  // this prompt's diagnostic is out
    // Each region's last fill: its window and that window's read gate (stage_window(), window_done()).
    moe_stream_region_reads<sycl::event>            region_reads_;
    int      prev_window_layer_ = -1;          // the layer of this micro-batch's last window_begin, -1 for none
    uint32_t next_window_id_    = UINT32_MAX;  // the window the last window_begin prefetched, UINT32_MAX for none
    bool     next_window_whole_ = false;       // that prefetch staged every matrix of its window
    std::vector<int32_t> predicted_experts_;  // hybrid cross-role prefetch only; never retain a request pointer
    // The queue the window timing's marks go on under GGML_SYCL_MOE_EXEC_TRACE=2: built at the first mark
    // (timing_queue()), dropped when prepare() takes another compute queue, never built below trace level 2. Declared
    // ahead of the timeline, so the marks the records hold go before their queue does. Records may still hold marks
    // of a queue prepare() dropped: a SYCL event outlives its queue, so those marks stay valid and the next flush
    // reads them.
    std::optional<sycl::queue>              timing_queue_;
    // A timing mark, the timing queue or the records' growth failed (drop_window_timing()): window timing then stays
    // off for every later prompt in this backend context, which holds this phase; the per-prompt reset does not clear
    // this flag.
    bool                                    window_marks_failed_ = false;
    // A short reserve printed the WEIGHT zone's holders (moe_stream_ring_warn_weight_zone): once per backend context,
    // that is once per device per llama context on a multi-device split. Each llama context initializes its own SYCL
    // backend per device, whose context owns this phase until its destructor, so neither begin_ubatch nor end_prompt
    // clears the flag, and a new or recreated llama context has new phases.
    bool                                    weight_zone_warned_  = false;
    // The windows' timing under GGML_SYCL_MOE_EXEC_TRACE=2, keyed by micro-batch and window:
    // begin_layer enables it from the op's decision log, stage_window(), window_begin and window_launched() record,
    // and flush_window_timing() prints and clears it. Written by the submitting thread only, so it takes no lock.
    moe_stream_window_timeline<sycl::event> window_timing_;
    uint64_t                                ubatch_seq_    = 0;  // begin_ubatch counts micro-batches for the timing key
    // The last op's decision log and policy: report_staged_routes() reads both, from end_prompt and the destructor, and
    // window_begin feeds the log's window counters.
    moe_exec_decision_log *                 log_           = nullptr;
    moe_exec_policy                         policy_        = moe_exec_policy::AUTO;
    // The last op's loan hooks, which ring_ready() calls on a short reserve, and this prompt's loans (llama.cpp-3460).
    moe_stream_request_loan_fn              request_loan_  = nullptr;
    moe_stream_loan_refusals_fn             loan_refusals_ = nullptr;
    moe_stream_loan_latch                   loan_latch_;
    moe_staged_route_tally                  staged_routes_;
    uint64_t                                ring_releases_            = 0;
    // This prompt kept a whole reservation (ring_ready()); end_prompt copies it into last_prompt_ring_engaged_ and
    // marks the prompt ended for take_prompt_ended() (llama.cpp-i4ny).
    bool                                    ring_engaged_             = false;
    bool                                    last_prompt_ring_engaged_ = false;
    bool                                    prompt_ended_             = false;
};

// ---- Loan selection (llama.cpp-0zmf, plan Task 11a): which resident expert triplets a loan may take. -------------------
// Pure over the plan, like the stream list above: no device, no queue. The plan's build_index() must have run.

// The slot of (layer, expert) in an indexed plan, defined with the slot below: the bulk answer mirrors the load's
// decline of a slot its one stride cannot hold.
static inline size_t moe_expert_triplet_slot_bytes(const placement_plan & plan, int layer, int expert);

namespace detail {

// True iff a SOA-to-AOS inverse of the load fill's reorder (reorder_aos_to_soa_device, ggml-sycl.cpp) exists for
// `type`. None exists yet: the fill only runs AOS to SOA, so v1 lends AOS-layout entries only. Add a case here when an
// inverse kernel lands.
static inline bool moe_loan_soa_inverse_exists(ggml_type type) {
    (void) type;
    return false;
}

// AOS, or SOA with an inverse. The SOA arm stays dead until moe_loan_soa_inverse_exists has a case; no other layout has
// an inverse at all.
static inline bool moe_loan_layout_lendable(const placement_entry & e) {
    return e.layout == GGML_LAYOUT_AOS || (e.layout == GGML_LAYOUT_SOA && moe_loan_soa_inverse_exists(e.type));
}

// True iff the tensor `name` is bulk-staged on `device` at load, mirroring the per-expert loop of
// try_bulk_stage_moe_tensor (ggml-sycl.cpp) over the plan. Every expert must stage on `device` as one of:
//   (a) primary there (on_device and target_device == device) with no alternate resolving to `device`, or
//   (b) not primary there and carrying exactly one alternate that resolves to `device` (the "stage-alt-bulk" branch).
// An expert that is neither, and n_experts <= 1, mean the load path does not bulk-stage. A bulk tensor is views into ONE
// WEIGHT allocation, so no single expert can be handed back. The load path also compares layouts (after
// ggml_sycl_adjust_layout_for_tensor, which the plan cannot see); that comparison is not mirrored, so a disagreement
// still reads as bulk here: the fail-safe over-skip. Checks that need runtime state (tensor->data,
// GGML_SYCL_MOE_BULK_STAGE=0) are likewise not mirrored. Each can only make the load path not bulk where this says
// bulk, which skips more, never less. The AOS slot-stride decline is mirrored: the bulk copy stages every expert at one
// stride, its own bytes, with no room for a slot past them, so a tensor staged as AOS (the primary's layout, or the
// alternate's in the "stage-alt-bulk" branch) with an expert whose triplet's slot passes its staged bytes stages
// expert by expert, each at its slot, and reads as not bulk here. The load adjusts no AOS layout to another one, so an
// AOS layout here is the one it stages.
static inline bool moe_loan_tensor_bulk_staged(const placement_plan & plan, const std::string & name, int device) {
    int n_experts = 0;
    for (const placement_entry & e : plan.entries) {
        if (e.expert_id < 0 || e.name != name) {
            continue;
        }
        int              n_alt         = 0;
        ggml_layout_mode staged_layout = e.layout;
        for (const placement_alternate_layout & alt : e.alternate_layouts) {
            const int alt_target = alt.target_device >= 0 ? alt.target_device : e.target_device;
            if (alt_target == device) {
                ++n_alt;
                staged_layout = alt.layout;
            }
        }
        if (e.on_device && e.target_device == device) {
            if (n_alt != 0) {
                return false;
            }
        } else if (n_alt != 1) {
            return false;
        }
        if (staged_layout == GGML_LAYOUT_AOS) {
            const size_t stride = staged_expert_bytes(GGML_LAYOUT_AOS, e.type, e.ne[0], e.src_size);
            if (moe_expert_triplet_slot_bytes(plan, e.layer_id, e.expert_id) > stride) {
                return false;
            }
        }
        ++n_experts;
    }
    return n_experts > 1;
}

// gate, up, down map to slots 0, 1, 2.
static inline int moe_loan_role_slot(expert_tensor_role r) {
    return static_cast<int>(r) - 1;
}

static inline uint64_t moe_loan_triplet_key(int layer, int expert) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) | static_cast<uint32_t>(expert);
}

// The tensor name is fixed by (layer, role), so (layer, role, device) names one bulk answer.
static inline uint64_t moe_loan_bulk_memo_key(const placement_entry & e) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(e.layer_id)) << 16) |
           (static_cast<uint64_t>(moe_loan_role_slot(e.expert_role)) << 8) |
           static_cast<uint64_t>(e.target_device & 0xff);
}

// The three entries of (layer, expert), by role slot; null when one is missing.
struct moe_loan_triplet {
    const placement_entry * e[3] = { nullptr, nullptr, nullptr };

    bool complete() const { return e[0] && e[1] && e[2]; }
};

static inline moe_loan_triplet moe_loan_triplet_of(const placement_plan & plan, int layer, int expert) {
    moe_loan_triplet t;
    for (int r = 0; r < 3; ++r) {
        t.e[r] = plan.find_expert_entry(layer, expert, static_cast<expert_tensor_role>(r + 1));
    }
    return t;
}

static inline bool moe_loan_triplet_is_lendable(const moe_loan_triplet &             t,
                                                const placement_plan &               plan,
                                                std::unordered_map<uint64_t, bool> & bulk_memo) {
    if (!t.complete()) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        const placement_entry & e = *t.e[i];
        if (!e.on_device || !moe_loan_layout_lendable(e)) {
            return false;
        }
        const uint64_t key = moe_loan_bulk_memo_key(e);
        auto           it  = bulk_memo.find(key);
        if (it == bulk_memo.end()) {
            it = bulk_memo.emplace(key, moe_loan_tensor_bulk_staged(plan, e.name, e.target_device)).first;
        }
        if (it->second) {
            return false;
        }
    }
    return true;
}

}  // namespace detail

// ---- The WEIGHT-zone slot of a planned triplet (expert-slot.hpp). ---------------------------------------------------
// A planned expert member's staged bytes: what direct staging gives it in the plan's layout, from its own bytes per
// expert (src_size), its type and its row width. 0 for a layout that does not stage that way (only AOS does).
static inline size_t moe_expert_entry_staged_bytes(const placement_entry & e) {
    return staged_expert_bytes(e.layout, e.type, e.ne[0], e.src_size);
}

// The slot every member of the planned triplet `t` (gate, up, down) takes in a WEIGHT zone: expert_triplet_slot_bytes
// of its members' staged bytes. 0 when a member is missing or does not stage as AOS (such a triplet never moves
// between the host and the device), or when the slot would pad the triplet past 1/128: each member keeps its own size.
static inline size_t moe_expert_triplet_slot_bytes(const placement_entry * const (&t)[3]) {
    size_t staged[3] = { 0, 0, 0 };
    for (int r = 0; r < 3; ++r) {
        if (!t[r]) {
            return 0;
        }
        staged[r] = moe_expert_entry_staged_bytes(*t[r]);
    }
    return expert_triplet_slot_bytes(staged);
}

// The slot of (layer, expert) in an indexed plan (plan.build_index() has run).
static inline size_t moe_expert_triplet_slot_bytes(const placement_plan & plan, int layer, int expert) {
    return moe_expert_triplet_slot_bytes(detail::moe_loan_triplet_of(plan, layer, expert).e);
}

// Charges each entry of a complete triplet that stages as AOS what the load stages it at
// (ggml_sycl_expert_stage_bytes): the triplet's slot when it has one, the WEIGHT-zone room each member's device copy
// takes, so the plan and the zone agree on what one routed expert costs, and else its own staged bytes, so a member a
// layout pass left at a slot its triplet has lost gives the slot back. An entry that stages another way keeps the
// charge its layout pass gave it. The triplet is resolved as the plan's index resolves it (placement_plan::build_index,
// find_expert_entry): its members are the first entry of each role, and an entry with no layer is in no triplet. The
// load resolves an entry whose role was met before by name too, so it stages that repeat as its member, with the
// member's layout and device. A repeat with its member's layout and device is charged what the load stages, the
// members' slot when that is no smaller than its own staged bytes. A repeat in another layout or on another device is
// charged on its own layout and device, which does not follow what the load stages: a known gap the planner warns for
// (placement_entries_repeats_off_their_member). Pure over `entries` and needs no index: the planner runs it while it
// builds the plan, before an index exists. A triplet that misses a role is left alone. Returns the number of triplets
// charged a slot.
static inline size_t placement_entries_charge_expert_slots(placement_entry_store & entries) {
    struct triplet_entries {
        placement_entry *              members[3] = { nullptr, nullptr, nullptr };
        std::vector<placement_entry *> repeats;  // an entry of a role met before: staged, but no member
    };

    std::unordered_map<uint64_t, triplet_entries> triplets;
    for (placement_entry & e : entries) {
        if (e.expert_id < 0 || e.layer_id < 0 || !detail::moe_expert_role_is_triplet(e.expert_role)) {
            continue;
        }
        triplet_entries &  t      = triplets[detail::moe_loan_triplet_key(e.layer_id, e.expert_id)];
        placement_entry *& member = t.members[detail::moe_loan_role_slot(e.expert_role)];
        if (member) {
            t.repeats.push_back(&e);
        } else {
            member = &e;
        }
    }
    size_t charged = 0;
    for (auto & [key, t] : triplets) {
        GGML_UNUSED(key);
        const placement_entry * const members[3] = { t.members[0], t.members[1], t.members[2] };
        if (!members[0] || !members[1] || !members[2]) {
            continue;
        }
        const size_t slot_bytes = moe_expert_triplet_slot_bytes(members);
        const auto   charge     = [slot_bytes](placement_entry * e) {
            const size_t staged = moe_expert_entry_staged_bytes(*e);
            if (staged != 0) {
                e->vram_charge_size = placement_vram_charge_bytes(std::max(slot_bytes, staged));
            }
        };
        for (placement_entry * e : t.members) {
            charge(e);
        }
        for (placement_entry * e : t.repeats) {
            charge(e);
        }
        charged += slot_bytes != 0 ? 1 : 0;
    }
    return charged;
}

// A repeat of a triplet role (a later entry of a role in one (layer, expert)) whose layout or target device differs
// from its member's, the first entry of that role.
struct placement_repeat_off_member {
    const placement_entry * member = nullptr;
    const placement_entry * repeat = nullptr;
};

// Every repeat whose layout or target device differs from its member's, in entries order, resolved as
// placement_entries_charge_expert_slots resolves a triplet. The load stages such a repeat as its member while the plan
// charges it on its own layout and device, so its charge does not follow the slot the load stages it at.
static inline std::vector<placement_repeat_off_member> placement_entries_repeats_off_their_member(
    const placement_entry_store & entries) {
    struct triplet_members {
        const placement_entry * members[3] = { nullptr, nullptr, nullptr };
    };

    std::unordered_map<uint64_t, triplet_members> triplets;
    std::vector<placement_repeat_off_member>      off;
    for (const placement_entry & e : entries) {
        if (e.expert_id < 0 || e.layer_id < 0 || !detail::moe_expert_role_is_triplet(e.expert_role)) {
            continue;
        }
        triplet_members &        t      = triplets[detail::moe_loan_triplet_key(e.layer_id, e.expert_id)];
        const placement_entry *& member = t.members[detail::moe_loan_role_slot(e.expert_role)];
        if (!member) {
            member = &e;
        } else if (e.layout != member->layout || e.target_device != member->target_device) {
            off.push_back({ member, &e });
        }
    }
    return off;
}

// One entry whose charge a re-charge changed: its index in the entries, and its charge before and after.
struct placement_charge_change {
    size_t index      = 0;
    size_t old_charge = 0;
    size_t new_charge = 0;
};

// Charges the triplets again (placement_entries_charge_expert_slots) after a pass that re-laid out expert entries and
// charged each its own size: each member of a triplet with a slot the slot, and each AOS member of a triplet that lost
// its slot its own staged size. Returns every entry whose charge that changed, in entries order, with its charge before
// (a charge left 0 reads as its dst_size's) and after. The caller moves the plan's totals by each change
// (placement_charge_move), so the plan charges what the load stages.
static inline std::vector<placement_charge_change> placement_entries_recharge_expert_slots(
    placement_entry_store & entries) {
    std::vector<size_t> before(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const placement_entry & e = entries[i];
        before[i] = e.vram_charge_size != 0 ? e.vram_charge_size : placement_vram_charge_bytes(e.dst_size);
    }
    placement_entries_charge_expert_slots(entries);
    std::vector<placement_charge_change> changes;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].vram_charge_size != before[i]) {
            changes.push_back({ i, before[i], entries[i].vram_charge_size });
        }
    }
    return changes;
}

// Moves one device's plan totals by one entry's charge change: a larger charge takes the difference from `remaining`
// and adds it to the device's, the weights' and the plan's VRAM; a smaller one gives it back, no total going below 0.
// A larger charge than `remaining` holds is still charged in full, since the load stages it whatever the plan says:
// `remaining` is spent to 0 and the bytes past it are returned, 0 when the change fit.
static inline size_t placement_charge_move(size_t   old_charge,
                                           size_t   new_charge,
                                           size_t & remaining,
                                           size_t & device_vram,
                                           size_t & weight_vram,
                                           size_t & vram) {
    if (new_charge > old_charge) {
        const size_t extra = new_charge - old_charge;
        const size_t taken = std::min(extra, remaining);
        remaining -= taken;
        device_vram += extra;
        weight_vram += extra;
        vram += extra;
        return extra - taken;
    }
    const size_t freed = old_charge - new_charge;
    remaining += freed;
    device_vram = device_vram > freed ? device_vram - freed : 0;
    weight_vram = weight_vram > freed ? weight_vram - freed : 0;
    vram        = vram > freed ? vram - freed : 0;
    return 0;
}

// One device a re-charge accounts: its id, its remaining room, and its VRAM total in the plan, null where the plan
// keeps no total per device (a single-device plan).
struct placement_recharge_device {
    int      device_id   = -1;
    size_t * remaining   = nullptr;
    size_t * device_vram = nullptr;
};

// Re-charges the entries (placement_entries_recharge_expert_slots) and moves, for each changed entry on a device, the
// totals of the device in `devices` whose id is its target device by its change (placement_charge_move): its remaining
// room, its VRAM total when it has one, and the plan's weight and VRAM totals. A host entry's charge moves no total,
// nor does an entry on a device not in `devices`, which the caller's pass does not account. Returns the bytes charged
// past the devices' remaining room.
static inline size_t placement_entries_recharge_expert_slots_on(placement_entry_store &                        entries,
                                                                const std::vector<placement_recharge_device> & devices,
                                                                size_t & weight_vram,
                                                                size_t & vram) {
    size_t over = 0;
    for (const placement_charge_change & c : placement_entries_recharge_expert_slots(entries)) {
        const placement_entry & e = entries[c.index];
        if (!e.on_device) {
            continue;
        }
        for (const placement_recharge_device & d : devices) {
            if (d.device_id != e.target_device || !d.remaining) {
                continue;
            }
            size_t untracked = 0;
            over += placement_charge_move(c.old_charge, c.new_charge, *d.remaining,
                                          d.device_vram ? *d.device_vram : untracked, weight_vram, vram);
            break;
        }
    }
    return over;
}

// The lendable tail of the resident set on `device`: whole (gate, up, down) triplets, walking plan.entries in REVERSE
// (pack-group order, popularity rank when ranks exist, so the tail is the least popular), until what they free covers
// bytes_wanted or nothing lendable is left. A triplet is never split. Keys come out in the order the triplets are met,
// gate/up/down within each. *bytes_selected (when non-null) receives the summed vram_charge_size.
// *slots_selected (when non-null) receives the ring slots the selected triplets fund, the figure the walk counted:
// 0 when slot_bytes is 0. It is not bytes_selected / slot_bytes: each matrix's remainder below a slot is in the byte
// sum and funds nothing, so a caller that answers in slots (the auto-ubatch fit's probe) reads this count.
// With slot_bytes 0, what they free is the summed vram_charge_size. With a ring slot of slot_bytes, it is ring slots
// (llama.cpp-9x8t): the walk wants bytes_wanted / slot_bytes slots, rounded up, and each matrix frees
// vram_charge_size / slot_bytes of them. A lent matrix leaves one hole in the WEIGHT zone, and the floors of three
// holes can sum to less than the floor of their sum, so a byte count would over-count and send the ring back for
// another loan at another boundary. Adjacent holes may coalesce, so the floor is an under-count, the safe direction. A
// triplet that frees no slot is skipped, not lent: it would cost the model three resident matrices for nothing. One
// whose per-matrix floors sum to one is lent whole and counts one.
// Precondition: plan.build_index() has run; find_expert_entry returns nullptr on an un-indexed plan, so selection then
// returns nothing (fail-safe, no signal).
static inline std::vector<expert_placement_key> moe_expert_loan_select(const placement_plan & plan,
                                                                       int                    device,
                                                                       size_t                 bytes_wanted,
                                                                       size_t                 slot_bytes,
                                                                       size_t *               bytes_selected,
                                                                       size_t * slots_selected = nullptr) {
    std::vector<expert_placement_key>  out;
    size_t                             sum = 0;
    size_t                             slots = 0;
    const size_t                       slots_wanted =
        slot_bytes != 0 ? bytes_wanted / slot_bytes + (bytes_wanted % slot_bytes != 0 ? 1 : 0) : 0;
    std::unordered_map<uint64_t, bool> bulk_memo;
    std::unordered_set<uint64_t>       visited;
    for (size_t i = plan.entries.size(); i-- > 0 && (slot_bytes != 0 ? slots < slots_wanted : sum < bytes_wanted);) {
        const placement_entry & e = plan.entries[i];
        if (e.expert_id < 0 || !detail::moe_expert_role_is_triplet(e.expert_role) || !e.on_device ||
            e.target_device != device) {
            continue;
        }
        if (!visited.insert(detail::moe_loan_triplet_key(e.layer_id, e.expert_id)).second) {
            continue;
        }
        const detail::moe_loan_triplet t = detail::moe_loan_triplet_of(plan, e.layer_id, e.expert_id);
        if (!t.complete() || t.e[0]->target_device != device || t.e[1]->target_device != device ||
            t.e[2]->target_device != device || !detail::moe_loan_triplet_is_lendable(t, plan, bulk_memo)) {
            continue;
        }
        if (slot_bytes != 0) {
            size_t triplet_slots = 0;
            for (int r = 0; r < 3; ++r) {
                triplet_slots += t.e[r]->vram_charge_size / slot_bytes;
            }
            if (triplet_slots == 0) {
                continue;
            }
            slots += triplet_slots;
        }
        for (int r = 0; r < 3; ++r) {
            out.push_back({ e.layer_id, e.expert_id, static_cast<expert_tensor_role>(r + 1) });
            sum += t.e[r]->vram_charge_size;
        }
    }
    if (bytes_selected) {
        *bytes_selected = sum;
    }
    if (slots_selected) {
        *slots_selected = slots;
    }
    return out;
}

// A lent triplet's device bytes: its three entries' dst_size in `plan`, the bytes moe_stream_plan_index_build stops
// counting as resident on the device when the loan flips them to the host (the flip leaves dst_size as it is). One
// source for both readers: the backend's lent ledger, whose sum is the published lent_bytes, and the loan sizing,
// which adds what it would lend to lent_bytes. The sizing's fixed point is the ring prepare() rebuilds only while the
// two agree.
static inline size_t moe_expert_triplet_dst_bytes(const placement_plan & plan,
                                                  const expert_placement_key (&placed)[3]) {
    size_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const placement_entry * e = plan.find_expert_entry(placed[r].layer_id, placed[r].expert_id, placed[r].role);
        bytes += e ? e->dst_size : 0;
    }
    return bytes;
}

// ---- Named moves: the plan transaction's explicit lists. ------------------------------------------------------------
// A boundary driver names whole triplets to move: an evict list (device to host) and an admit list (host to device).
// What the published plan says of each is checked here, before anything is minted or moved. Pure over the plan; the
// plan's build_index() must have run. The cache checks the storage itself under its own locks, and its refusal is the
// authority on whether a copy can move: this check says only what the plan already rules out.

// The refusal the cache gives a move to the host whose device copy is not its entry's own whole allocation: a view
// into a bulk-staged tensor's shared allocation (unified_cache::loan_expert_triplet). Every expert of such a tensor is
// one, so the swap driver's caller reads it as a refusal every evict of the block would meet. One spelling, for the
// cache that gives it and the callers that classify it.
constexpr const char MOE_EXPERT_MOVE_SHARED_STORAGE[] = "shared storage";

// One named triplet: the (gate, up, down) entries of expert_id in layer_id.
struct moe_expert_triplet_ref {
    int layer_id  = -1;
    int expert_id = -1;
};

// The plan's verdict on named moves. evict and admit hold one reason per list entry, in list order: null when the
// triplet may move, else why it may not. A refusal refuses that triplet alone. net_by_layer is, for each layer with a
// movable triplet, the admits less the evicts there, sorted by layer: how the transaction would change the number of
// that block's experts resident on the device.
struct moe_expert_move_check {
    std::vector<const char *>        evict;
    std::vector<const char *>        admit;
    std::vector<std::pair<int, int>> net_by_layer;
};

namespace detail {

// The layouts an admit can stage from a host copy: AOS, whose device size and padded tail the transaction and the
// cache both take from staged_expert_bytes (weight-row-padding.hpp). A SOA device copy is the load's reorder of the AOS
// bytes, which an admit does not run yet; add the layout here when it does.
static inline bool moe_admit_layout_stageable(const placement_entry & e) {
    return e.layout == GGML_LAYOUT_AOS;
}

// The verdict on one named triplet of the list that moves it to the device (admit) or to the host (evict). `named`
// holds every triplet named so far, so a later naming of one is a duplicate whatever the first naming's verdict: the
// transaction moves a triplet at most once.
static inline const char * moe_expert_move_refusal(const placement_plan &         plan,
                                                   int                            device,
                                                   const moe_expert_triplet_ref & ref,
                                                   bool                           to_device,
                                                   std::unordered_set<uint64_t> & named) {
    if (ref.layer_id < 0 || ref.expert_id < 0) {
        return "incomplete triplet";
    }
    if (!named.insert(moe_loan_triplet_key(ref.layer_id, ref.expert_id)).second) {
        return "duplicate triplet";
    }
    const moe_loan_triplet t = moe_loan_triplet_of(plan, ref.layer_id, ref.expert_id);
    if (!t.complete()) {
        return "incomplete triplet";
    }
    for (int r = 0; r < 3; ++r) {
        const placement_entry & e = *t.e[r];
        if (e.on_device && e.target_device != device) {
            return "wrong device";
        }
        if (e.on_device == to_device) {
            return to_device ? "not on host" : "not on device";
        }
        if (to_device ? !moe_admit_layout_stageable(e) : !moe_loan_layout_lendable(e)) {
            return "layout";
        }
    }
    return nullptr;
}

}  // namespace detail

// Check named moves against `plan` for `device`: the evicts first, then the admits, as the transaction runs them.
// A triplet is refused for a member the plan does not have or an id no entry can carry ("incomplete triplet"), for a
// second naming in either list ("duplicate triplet"), for a member on another device ("wrong device"), for a member
// already where the list would move it ("not on host" for an admit, "not on device" for an evict, so a triplet split
// across the two is refused by both), or for a member in a layout that direction cannot copy ("layout"). Whether a
// device copy is a view into a bulk tensor's shared allocation is the cache's question, asked under its locks.
static inline moe_expert_move_check moe_expert_move_validate(const placement_plan &                      plan,
                                                             int                                         device,
                                                             const std::vector<moe_expert_triplet_ref> & evict,
                                                             const std::vector<moe_expert_triplet_ref> & admit) {
    moe_expert_move_check            out;
    std::unordered_set<uint64_t>     named;
    std::vector<std::pair<int, int>> moves;  // (layer, +1 for an admit, -1 for an evict), movable triplets only
    out.evict.reserve(evict.size());
    out.admit.reserve(admit.size());
    for (const moe_expert_triplet_ref & ref : evict) {
        out.evict.push_back(detail::moe_expert_move_refusal(plan, device, ref, /*to_device=*/false, named));
        if (!out.evict.back()) {
            moves.emplace_back(ref.layer_id, -1);
        }
    }
    for (const moe_expert_triplet_ref & ref : admit) {
        out.admit.push_back(detail::moe_expert_move_refusal(plan, device, ref, /*to_device=*/true, named));
        if (!out.admit.back()) {
            moves.emplace_back(ref.layer_id, +1);
        }
    }
    std::stable_sort(moves.begin(), moves.end(),
                     [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.first < b.first; });
    for (const std::pair<int, int> & m : moves) {
        if (out.net_by_layer.empty() || out.net_by_layer.back().first != m.first) {
            out.net_by_layer.emplace_back(m.first, 0);
        }
        out.net_by_layer.back().second += m.second;
    }
    return out;
}

// ---- Loan sizing: a short ring's loan, sized from the plan the loan leaves. ----------------------------------------
//
// A loan flips its triplets to the host, and a host matrix the executor claims takes a ring slot, so the ring the next
// micro-batch rebuilds from the published plan (prepare()) can be wider than the one the reserve was short of: the
// window, min(role_items_max, G_plan), grows with the heaviest role's host matrices. The cap does not move with a loan
// (the lent bytes count back as resident), so a wider ring can also exceed it.
//
// Each step sizes the request for a target geometry, selects the triplets that request takes (moe_expert_loan_select,
// the walk the boundary's loan repeats over the same plan), and sizes the ring of the plan with those triplets read as
// host (moe_stream_plan_ring_geometry's as_host) and their device bytes added to hints.lent_bytes, as the ledger counts
// them once lent. The request converges when that post-loan geometry is the target: it funds the ring the next
// micro-batch reserves. The request for a target is its slots not held, times its slot size. The reserve holds
// n_slots - ceil(bytes_short / slot_bytes) slots, and moe_stream_ring_slots_kept says how many of them a target keeps.
//
// A post-loan ring in the target's slot size that is no larger than the target is covered too: the loan frees at least
// the room the target's request names, and prepare() reserves the smaller ring inside it. That happens when a lent
// matrix's f16 expert is larger than every host one, which lowers G_plan and so the window. The request then stays the
// one sized for the target, and `geo` is the smaller ring the loan leaves.
// Otherwise lending more only adds host matrices, so a step that does not converge widens the ring, by a region slot or
// a larger slot, and the window stops at G_plan: within G_plan + 1 post-loan geometries the request converges, or none
// does. The sizing refuses (converged false) when the post-loan ring cannot exist (n_slots 0: over the cap), when a
// ring in another slot size does not grow (the two sizes are not comparable), when the bound is spent, and when it has
// nothing to size (no plan or no geometry). It reads the plan only: no device, no lock, nothing lent.
// The claims hook answers from its own plan, the pre-loan one (one fact, one source); a staged claim reads the layout
// of the weight's device experts, which a loan of AOS triplets leaves as it was. So the overlay claims what the
// post-loan plan claims only while each lent triplet comes from a (layer, role) that already has a host expert: the
// staged claim refuses a weight with none (ggml_sycl_moe_tensor_plan_staged_layout, counts.host == 0), so a matrix lent
// from an all-device weight stages NONE here although the published post-loan plan may claim it. Today such a weight is
// excluded only because it is bulk-staged at load, and a bulk tensor is not lendable (moe_loan_tensor_bulk_staged in
// moe_loan_triplet_is_lendable). That exclusion fails when a resident expert carries an alternate on the same device,
// since the tensor then does not bulk-stage. The fixed point is then not the ring prepare() rebuilds: the sizing
// under-counts the post-loan ring, and that prompt pays one more boundary round trip (the next short reserve asks
// again), or, when the real ring exceeds the cap, ring_ready() returns before any reserve on n_slots == 0 and the
// prompt runs without a ring.
static inline moe_stream_loan_sizing moe_stream_loan_size_post_loan(const moe_stream_loan_sizer & sizer,
                                                                    size_t                        bytes_short) {
    moe_stream_loan_sizing           out;
    const moe_stream_ring_geometry & geo = sizer.geo;
    if (sizer.plan == nullptr || geo.n_slots == 0 || geo.slot_bytes == 0 || bytes_short == 0) {
        return out;
    }
    // Rounded up, so a shortfall that is not whole slots credits fewer held slots, never more.
    const size_t   short_slots = bytes_short / geo.slot_bytes + (bytes_short % geo.slot_bytes != 0 ? 1 : 0);
    const uint32_t held        = short_slots >= geo.n_slots ? 0 : geo.n_slots - static_cast<uint32_t>(short_slots);

    moe_stream_ring_geometry     target = geo;
    std::unordered_set<uint64_t> as_host;
    for (uint32_t step = 1;; ++step) {
        const uint32_t credit = moe_stream_ring_slots_kept(target, geo.slot_bytes, held);
        const size_t   bytes  = static_cast<size_t>(target.n_slots - credit) * target.slot_bytes;
        const std::vector<expert_placement_key> keys =
            moe_expert_loan_select(*sizer.plan, sizer.device, bytes, target.slot_bytes, nullptr);
        as_host.clear();
        size_t lent = 0;
        // The selection returns whole triplets, gate/up/down in order, three keys each.
        for (size_t i = 0; i + 3 <= keys.size(); i += 3) {
            const expert_placement_key triplet[3] = { keys[i], keys[i + 1], keys[i + 2] };
            as_host.insert(
                moe_stream_table_key(triplet[0].layer_id, triplet[0].expert_id, expert_tensor_role::UNKNOWN));
            lent += moe_expert_triplet_dst_bytes(*sizer.plan, triplet);
        }
        moe_stream_window_hints hints = sizer.hints;
        hints.lent_bytes              = hints.lent_bytes + lent < hints.lent_bytes ? SIZE_MAX : hints.lent_bytes + lent;
        moe_stream_plan_index          idx;
        const moe_stream_ring_geometry post = moe_stream_plan_ring_geometry(
            *sizer.plan, sizer.device, sizer.graph_ctx, sizer.library_claims, hints, &idx, &as_host);
        out.steps      = step;
        out.bytes      = bytes;
        out.n_triplets = static_cast<uint32_t>(keys.size() / 3);
        out.geo        = post;
        if (moe_stream_ring_geometry_same(post, target)) {
            out.converged = true;
            return out;
        }
        if (post.n_slots == 0) {
            return out;
        }
        if (post.slot_bytes == target.slot_bytes && post.bytes <= target.bytes) {
            out.converged = true;  // covered: the smaller ring fits in the room the target's request frees
            return out;
        }
        if (post.bytes <= target.bytes || step > idx.window_experts) {
            return out;
        }
        target = post;
    }
}

// The swap driver's view of `plan` for `device`, over the route table's n_blocks x n_experts cells (block = blk.N, the
// plan's layer_id), into `out`. Per cell, resident: the whole triplet is on this card; admissible: the whole triplet
// is on the host in pinned storage the cache owns and in a layout an admit stages, so an admit can copy it (a
// file-mapped copy is not one: the admit refuses a host copy that is not pinned). Per block, eligible: every expert's
// triplet is whole on one side, at least one is resident, and each resident one is individually owned, so an evict
// can hand it back (a bulk-staged tensor is views into one allocation: moe_loan_triplet_is_lendable); a cell the plan
// has no triplet for, a split triplet, or one on another card makes the block not eligible. pair_bytes: the pinned
// host bytes an evict of one of the block's triplets takes, its three copies each aligned as the pinned pool aligns
// and one TLSF grain more, as the host zone's plan counts a block (tlsf_bound), so the room trim does not admit a pair
// the zone has no room for.
// admissible_count: each block's admissible cells, so a boundary need not read them. file_mapped counts the
// file-mapped host triplets of eligible blocks, the ones the driver passes over. device_held: a non-expert entry (or
// its alternate, or the multi-device layer map) holds this card, so a plan that moves every expert off the card still
// uses it. single_device: the plan does not span cards. `bulk_memo` keeps the bulk answers across builds of the same
// plan. Reads the plan only: no device, no lock, no state of its own.
static inline void moe_swap_plan_view_build(const placement_plan &               plan,
                                            int                                  device,
                                            int                                  n_blocks,
                                            int                                  n_experts,
                                            std::unordered_map<uint64_t, bool> & bulk_memo,
                                            moe_swap_plan_view &                 out) {
    const bool sized   = n_blocks > 0 && n_experts > 0;
    out.n_blocks       = sized ? n_blocks : 0;
    out.n_experts      = sized ? n_experts : 0;
    const size_t nb    = sized ? static_cast<size_t>(n_blocks) : 0;
    const size_t ne    = sized ? static_cast<size_t>(n_experts) : 0;
    const size_t cells = nb * ne;
    out.resident.assign(cells, 0);
    out.admissible.assign(cells, 0);
    out.eligible.assign(nb, 0);
    out.pair_bytes.assign(nb, 0);
    out.file_mapped   = 0;
    out.single_device = !plan.multi_device;
    out.device_held   = false;
    for (const placement_entry & e : plan.entries) {
        if (e.expert_id >= 0 && detail::moe_expert_role_is_triplet(e.expert_role)) {
            continue;
        }
        bool held = e.on_device && e.target_device == device;
        for (const placement_alternate_layout & alt : e.alternate_layouts) {
            held = held || (alt.target_device >= 0 ? alt.target_device : e.target_device) == device;
        }
        if (held) {
            out.device_held = true;
            break;
        }
    }
    for (const auto & ld : plan.layer_device) {
        out.device_held = out.device_held || ld.second == device;
    }

    for (size_t b = 0; b < nb; ++b) {
        bool     consistent = true;
        size_t   n_resident = 0;
        uint64_t mapped     = 0;
        for (size_t x = 0; x < ne; ++x) {
            const detail::moe_loan_triplet t =
                detail::moe_loan_triplet_of(plan, static_cast<int>(b), static_cast<int>(x));
            if (!t.complete()) {
                consistent = false;
                continue;
            }
            bool on_card = true;
            bool on_host = true;
            for (int r = 0; r < 3; ++r) {
                on_card = on_card && t.e[r]->on_device && t.e[r]->target_device == device;
                on_host = on_host && !t.e[r]->on_device;
            }
            if (out.pair_bytes[b] == 0) {
                size_t bytes = 0;
                for (int r = 0; r < 3; ++r) {
                    const size_t a = pinned_chunk_pool::DEFAULT_ALIGNMENT;
                    bytes += (t.e[r]->src_size + a - 1) / a * a + tlsf_allocator::block_grain;
                }
                out.pair_bytes[b] = bytes;
            }
            if (on_card) {
                out.resident[b * ne + x] = 1;
                ++n_resident;
                consistent = consistent && detail::moe_loan_triplet_is_lendable(t, plan, bulk_memo);
            } else if (on_host) {
                bool pinned    = true;
                bool stageable = true;
                bool file      = false;
                for (int r = 0; r < 3; ++r) {
                    pinned    = pinned && t.e[r]->host_backing == placement_host_backing::PINNED;
                    stageable = stageable && detail::moe_admit_layout_stageable(*t.e[r]);
                    file      = file || t.e[r]->host_backing == placement_host_backing::FILE_MAPPED;
                }
                if (pinned && stageable) {
                    out.admissible[b * ne + x] = 1;
                } else if (file) {
                    ++mapped;
                }
            } else {
                consistent = false;
            }
        }
        out.eligible[b] = consistent && n_resident > 0 ? 1 : 0;
        if (out.eligible[b] != 0) {
            out.file_mapped += mapped;
        }
    }
    moe_swap_plan_view_count_admissible(out);
}

}  // namespace ggml_sycl

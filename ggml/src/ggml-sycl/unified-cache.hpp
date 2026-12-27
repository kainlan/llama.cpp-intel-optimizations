//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_UNIFIED_CACHE_HPP
#define GGML_SYCL_UNIFIED_CACHE_HPP

#include "cow-chunked-vector.hpp"
#include "cpu-job-signal.hpp"
#include "device-pool.hpp"
#include "dpct/helper.hpp"
#include "file-mapping.hpp"
#include "ggml-sycl.h"
#include "host-budget.hpp"
#include "host-cpu-mapping.hpp"
#include "host-reserve-env.hpp"
#include "host-zone-kinds.hpp"
#include "host-zone-plan.hpp"
#include "kv-decode-room.hpp"
#include "kv-room-cost.hpp"
#include "kv-runtime-demotion.hpp"
#include "lazy-io-pool.hpp"
#include "mem-handle.hpp"
#include "model-lifecycle.hpp"
#include "moe-control-plan.hpp"
#include "moe-mmid-workspace.hpp"
#include "moe-scratch-admission.hpp"
#include "nvfp4-row.hpp"
#include "pinned-pool.hpp"
#include "residency-plan.hpp"
#include "tlsf-allocator.hpp"
#include "unified-cache-key.hpp"
#include "zone-raw-gate.hpp"
#include "zone-sizing.hpp"
#include "zone-tag-census.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if !defined(_WIN32) && !defined(__SYCL_DEVICE_ONLY__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

struct ggml_sycl_dense_planned_weight;

namespace ggml_sycl {

struct onednn_scratch_token;

// Forward declaration — needed by unified_cache::process_deferred_frees_public()
bool unified_cache_is_graph_compute_active();

// The host SCRATCH transaction's steps (§4.4, §M75), valued as the GGML_SYCL_HOST_SCRATCH_TRIAL_* constants the
// proc-table entry takes as a plain int.
enum class host_scratch_trial_op : int {
    OPEN           = 0,
    KEEP           = 1,
    RETURN         = 2,
    MARK           = 3,
    RETURN_TO_MARK = 4,
};

// Check if VRAM arena mode is enabled (GGML_SYCL_VRAM_ARENA=1).
bool vram_arena_enabled();

// llama.cpp-nphx: whether the SYCL auto micro-batch selection trial
// (llama_context, Task 4b) is enabled. Default ON: unset or "1" leaves it
// enabled; "0" disables it. Memoized, WARN-at-most-once-per-process -- see
// the definition next to nonfa_attn_scratch_mb_override() for why callers
// must go through this rather than reading the env var themselves. This
// task (4a) only wires the accessor; nothing calls it until Task 4b.
bool unified_cache_auto_ubatch_enabled();

// === VRAM Arena: zone-based sub-allocator for a single pre-allocated VRAM block ===
//
// Layout (within arena):
//   [KV (bump->) ...free... (<-bump WEIGHT)] [ONEDNN] [RUNTIME] [SCRATCH (bump->)]
//
// KV zone: bump-right, grows as context fills. Shared region with Weight.
// Weight zone: bump-LEFT from shared region end, with free-list for eviction reclaim.
// ONEDNN zone: persistent oneDNN scratchpad workspace.
// RUNTIME zone: persistent ggml compute buffers (allocated at context creation).
// SCRATCH zone: ephemeral pool_leg per-op scratch, reset between graph_compute calls.

enum class vram_zone_id : uint8_t {
    KV      = 0,  // KV cache, bump-right, grows with context
    WEIGHT  = 1,  // Weight cache, bump-left from end, free-list reclaim
    ONEDNN  = 2,  // oneDNN FP16 scratch, fixed region
    RUNTIME = 3,  // Runtime allocations (KV buffers, staging, MoE pools)
    SCRATCH = 4,  // Per-token scratch, bump-right, reset between tokens
    COUNT   = 5,
};

// What backs a device's zones. Fixed when the cache is constructed and never
// changes, so it is valid before any plan; whether the zones are backed yet is
// the separate fact ggml_sycl_device_has_zones() answers.
enum ggml_sycl_arena_backing_type {
    GGML_SYCL_ARENA_BACKING_TYPE_NONE = 0,  // GGML_SYCL_VRAM_ARENA=0: no arena exists
    GGML_SYCL_ARENA_BACKING_TYPE_USM  = 1,
    GGML_SYCL_ARENA_BACKING_TYPE_VM   = 2,
};

struct vram_zone {
    size_t              start = 0;  // Offset from arena base
    size_t              size  = 0;  // Total zone capacity
    std::atomic<size_t> used{ 0 };  // Bytes currently allocated (from TLSF)

    // TLSF sub-allocator for this zone: O(1) free, and O(1) allocation unless it
    // walks the request's own size class (see tlsf_allocator::allocate).
    // Nullptr for WEIGHT zone in single-chunk mode (delegates to KV allocator).
    std::unique_ptr<tlsf_allocator> allocator;
    std::mutex                      alloc_mutex;  // Serialize concurrent alloc/free
};

// vram_arena functionality is merged into unified_cache — see arena_* methods.

// === Priority-based static placement planner (P4) ===
//
// At model load time, assigns each weight to VRAM (device) or host based on
// priority.  Weights are sorted by (priority, layer_id, byte_size descending)
// and packed into VRAM greedily.  Weights that don't fit spill to host.
//
// Priority ordering (Unsloth-informed):
//   0 = NORM / EMBEDDING   — tiny, always fit, needed for every token
//   1 = ATTENTION           — Q/K/V/O projections, critical for quality
//   2 = FFN                 — feed-forward weights
//   3 = MOE_GATE            — routing gate (small but latency-sensitive)
//   4 = MOE_DOWN            — expert down projections (Unsloth: most impactful)
//   5 = MOE_UP              — expert up projections
//   6 = MOE_GATE_PROJ       — expert gate projections (least impactful per Unsloth)

enum class placement_priority : uint8_t {
    NORM_EMBED    = 0,  // Norms + embeddings (tiny, always on device)
    ATTENTION     = 1,  // Attention projections
    FFN           = 2,  // FFN weights (non-MoE)
    MOE_GATE      = 3,  // MoE routing gate
    MOE_DOWN      = 4,  // MoE expert down_proj (most impactful per Unsloth)
    MOE_UP        = 5,  // MoE expert up_proj
    MOE_GATE_PROJ = 6,  // MoE expert gate_proj (least impactful per Unsloth)
    COUNT         = 7,
};

// Roles a per-expert MoE weight can play.  GATE/UP/DOWN are the classic split
// trio.  GATE_UP is the FUSED gate+up tensor (`blk.N.ffn_gate_up_exps.weight`,
// ne[1] == n_ff * 2) that upstream added in b68d75165 (#19139) and that
// qwen3next / qwen35moe / cohere2moe / deepseek2 / deepseek2ocr / gemma4 use in
// preference to the split pair.  It is a role of its own on purpose: it must
// NOT be aliased onto GATE, because the gate<->up pairing logic
// (mxfp4_moe_gateup_role, maybe_upgrade_moe_gate_up_layouts_to_i8,
// moe_triplet_complete) looks for a matching partner entry that a fused tensor
// does not have.  Those sites exclude GATE_UP rather than half-matching it.
//
// CHUNK_GATE/CHUNK_UP/CHUNK_DOWN are grovemoe's chunked-expert trio
// (`blk.N.ffn_{gate,down,up}_chexps.weight`).  They are separate roles for a
// hard reason, not for tidiness: grovemoe carries the plain trio AND the
// chunked trio in the SAME layer, so aliasing chexps onto GATE/UP/DOWN would
// make `blk.0.ffn_gate_exps` expert 0 and `blk.0.ffn_gate_chexps` expert 0
// collide on the (layer, expert, role) key that build_index() and
// lookup_expert_placement() use.  build_index()'s emplace keeps the FIRST
// entry, so every chexps lookup would silently resolve to the plain tensor's
// device and layout -- a wrong answer instead of the current loud abort.
// The chunked trio also has FEWER experts than the plain one
// (n_chunk_expert = n_expert / n_group_experts).
enum class expert_tensor_role : uint8_t {
    UNKNOWN    = 0,
    GATE       = 1,
    UP         = 2,
    DOWN       = 3,
    GATE_UP    = 4,  // fused gate+up (ffn_gate_up_exps); has no partner entry
    CHUNK_GATE = 5,  // grovemoe ffn_gate_chexps
    CHUNK_UP   = 6,  // grovemoe ffn_up_chexps
    CHUNK_DOWN = 7,  // grovemoe ffn_down_chexps
    COUNT      = 8,
};

inline const char * expert_tensor_role_name(expert_tensor_role role) {
    switch (role) {
        case expert_tensor_role::GATE:
            return "gate";
        case expert_tensor_role::UP:
            return "up";
        case expert_tensor_role::DOWN:
            return "down";
        case expert_tensor_role::GATE_UP:
            return "gate_up";
        case expert_tensor_role::CHUNK_GATE:
            return "chunk_gate";
        case expert_tensor_role::CHUNK_UP:
            return "chunk_up";
        case expert_tensor_role::CHUNK_DOWN:
            return "chunk_down";
        case expert_tensor_role::UNKNOWN:
        default:
            return "unknown";
    }
}

inline expert_tensor_role expert_tensor_role_from_tensor_name(const char * name) {
    if (!name) {
        return expert_tensor_role::UNKNOWN;
    }
    // Must be tested before the split names.  "ffn_gate_up_exps" happens to
    // contain neither "ffn_gate_exps" nor "ffn_up_exps" today, so the order is
    // not load-bearing yet -- but it becomes load-bearing the moment anyone
    // loosens one of those literals, and getting it wrong classifies a fused
    // tensor as half a pair.
    if (std::strstr(name, "ffn_gate_up_exps")) {
        return expert_tensor_role::GATE_UP;
    }
    if (std::strstr(name, "ffn_gate_exps")) {
        return expert_tensor_role::GATE;
    }
    if (std::strstr(name, "ffn_up_exps")) {
        return expert_tensor_role::UP;
    }
    if (std::strstr(name, "ffn_down_exps")) {
        return expert_tensor_role::DOWN;
    }
    // grovemoe's chunked-expert trio.  None of these contain the literals
    // above ("chexps" has no underscore before "exps"), so order is not
    // load-bearing here -- but they must stay literal for the same reason the
    // ones above do.  Keep in sync with infer_tensor_usage() in common.hpp:
    // that function decides whether per-expert entries are built at all, this
    // one decides whether build_index() keeps them (UNKNOWN roles are dropped
    // from the placement index), and MUL_MAT_ID aborts unless BOTH agree.
    if (std::strstr(name, "ffn_gate_chexps")) {
        return expert_tensor_role::CHUNK_GATE;
    }
    if (std::strstr(name, "ffn_up_chexps")) {
        return expert_tensor_role::CHUNK_UP;
    }
    if (std::strstr(name, "ffn_down_chexps")) {
        return expert_tensor_role::CHUNK_DOWN;
    }
    return expert_tensor_role::UNKNOWN;
}

struct mxfp4_moe_single_gateup_layout_policy_input {
    const char *       env_value        = nullptr;
    ggml_type          type             = GGML_TYPE_COUNT;
    expert_tensor_role role             = expert_tensor_role::UNKNOWN;
    ggml_layout_mode   requested_layout = GGML_LAYOUT_AOS;
    bool               device_resident  = false;
    bool               xmx_int8_ok      = false;
    bool               shape_aligned    = false;
    size_t             pp_rows          = 0;
    bool               pp_supported     = false;
    bool               tg_supported     = false;
};

struct mxfp4_moe_single_gateup_layout_policy_result {
    bool             accepted               = false;
    bool             requires_soa_alternate = true;
    ggml_layout_mode layout                 = GGML_LAYOUT_SOA;
    const char *     reason                 = "env";
    const char *     route_label            = "fallback";
};

static inline const char * mxfp4_moe_single_gateup_route_label() {
    return "xmx-tiled-single-gateup";
}

static inline bool mxfp4_moe_single_gateup_layout_env_enabled(const char * env_value) {
    return env_value != nullptr && std::atoi(env_value) != 0;
}

// Deliberately EXCLUDES expert_tensor_role::GATE_UP.  This policy pairs a GATE
// entry with the matching UP entry of the same (layer, expert); a fused
// gate_up tensor is a single entry with no partner, so admitting it here would
// have it stand in as half a pair.  Fused tensors fall through to the ordinary
// SOA/AOS path instead.
static inline bool mxfp4_moe_gateup_role(expert_tensor_role role) {
    return role == expert_tensor_role::GATE || role == expert_tensor_role::UP;
}

static inline mxfp4_moe_single_gateup_layout_policy_result mxfp4_moe_single_gateup_layout_policy(
    const mxfp4_moe_single_gateup_layout_policy_input & in) {
    mxfp4_moe_single_gateup_layout_policy_result out{};
    if (!mxfp4_moe_single_gateup_layout_env_enabled(in.env_value)) {
        out.reason = "env";
        return out;
    }
    if (in.type != GGML_TYPE_MXFP4) {
        out.reason = "type";
        return out;
    }
    if (!mxfp4_moe_gateup_role(in.role)) {
        out.reason = "role";
        return out;
    }
    if (in.requested_layout != GGML_LAYOUT_XMX_TILED) {
        out.reason = "layout";
        return out;
    }
    if (!in.device_resident || !in.xmx_int8_ok) {
        out.reason = "device";
        return out;
    }
    if (!in.shape_aligned) {
        out.reason = "shape";
        return out;
    }
    if (in.pp_rows > 1 && !in.pp_supported) {
        out.reason = "pp";
        return out;
    }
    if (!in.tg_supported) {
        out.reason = "tg";
        return out;
    }
    out.accepted               = true;
    out.requires_soa_alternate = false;
    out.layout                 = GGML_LAYOUT_XMX_TILED;
    out.reason                 = "none";
    out.route_label            = mxfp4_moe_single_gateup_route_label();
    return out;
}

inline int expert_layer_from_tensor_name(const char * name) {
    if (!name) {
        return -1;
    }
    const char * blk = std::strstr(name, "blk.");
    if (!blk) {
        return -1;
    }
    return std::atoi(blk + 4);
}

struct expert_placement_key {
    int                layer_id  = -1;
    int                expert_id = -1;
    expert_tensor_role role      = expert_tensor_role::UNKNOWN;

    bool operator==(const expert_placement_key & other) const {
        return layer_id == other.layer_id && expert_id == other.expert_id && role == other.role;
    }
};

struct expert_placement_key_hash {
    size_t operator()(const expert_placement_key & key) const {
        size_t h = std::hash<int>()(key.layer_id);
        h ^= std::hash<int>()(key.expert_id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(static_cast<int>(key.role)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

enum class expert_placement_status : uint8_t {
    FOUND   = 0,
    MISSING = 1,
};

struct placement_alternate_layout {
    ggml_layout_mode layout           = GGML_LAYOUT_AOS;
    size_t           dst_size         = 0;
    size_t           vram_charge_size = 0;
    int              target_device    = -1;  // -1 means same device as the owning placement_entry
};

// Whose memory a planned weight's host bytes live in (design 5efe §4.4). For a host-executed entry it is the memory
// the CPU executes from; for a device-planned FILE_MAPPED entry it is the staging source. The plan keeps one byte term
// per meaning, so a backing decides which term an entry's bytes land in and whether host_bytes is charged.
enum class placement_host_backing : uint8_t {
    PINNED,       // copied into the cache's pinned host pool
    FILE_MAPPED,  // served from the model file's mapping; the page cache is not charged to host_bytes
    HOST_CPU,     // copied into a cache-owned pageable host allocation
    CPU_OWNED,    // copied by ggml-cpu outside the cache (CPU_REPACK); anonymous memory, charged
};

struct expert_placement_result {
    expert_placement_status                 status    = expert_placement_status::MISSING;
    int                                     layer_id  = -1;
    int                                     expert_id = -1;
    expert_tensor_role                      role      = expert_tensor_role::UNKNOWN;
    std::string                             tensor_name;
    bool                                    on_device        = false;
    // The plan's host backing for this expert. For a host-executed expert, a backing that sizes the WEIGHT zone means
    // the preload holds it there; FILE_MAPPED means the CPU reads the mapping in place.
    placement_host_backing                  host_backing     = placement_host_backing::PINNED;
    int                                     target_device    = -1;
    size_t                                  src_size         = 0;
    size_t                                  dst_size         = 0;
    size_t                                  vram_charge_size = 0;
    ggml_layout_mode                        layout           = GGML_LAYOUT_AOS;
    std::vector<placement_alternate_layout> alternate_layouts;
    placement_priority                      priority = placement_priority::COUNT;

    bool found() const { return status == expert_placement_status::FOUND; }
};

struct expert_placement_summary {
    size_t                                                             planned      = 0;
    size_t                                                             expected     = 0;
    size_t                                                             missing      = 0;
    size_t                                                             duplicates   = 0;
    size_t                                                             unclassified = 0;
    std::array<size_t, static_cast<size_t>(expert_tensor_role::COUNT)> role_counts{};
    std::unordered_map<int, size_t>                                    target_counts;
};

inline size_t placement_vram_charge_bytes(size_t bytes, size_t alignment = 256) {
    if (bytes == 0) {
        return 0;
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        alignment = 256;
    }
    size_t charged = ((bytes + alignment - 1) / alignment) * alignment;
    return std::max<size_t>(charged, 256);
}

// Which of an entry's sizes a group charge sums. The planner's host groups do not agree on one: the MoE host group
// charges the file bytes, the dense layer unit and the multi-device MoE group the materialized layout's bytes.
enum class placement_size_basis : uint8_t {
    SRC,  // placement_entry::src_size
    DST,  // placement_entry::dst_size
};

// Single entry in the placement plan: one weight tensor's placement decision.
struct placement_entry {
    std::string            name;  // Tensor name (for logging and S1-PRELOAD lookup)
    ggml_type              type              = GGML_TYPE_COUNT;
    int64_t                ne[GGML_MAX_DIMS] = {};
    // The loader's role, copied from placement_tensor_info: the weight is consumed only by a row gather (GET_ROWS) and
    // is never a MUL_MAT operand, so a question about its MUL_MAT kernel has no answer for it.
    bool                   get_rows_only     = false;
    size_t                 src_size          = 0;  // AOS source bytes
    size_t                 dst_size          = 0;  // Layout-converted destination bytes (SOA/COALESCED)
    // The layer's KV bytes, the sum over the KV slots it executes, on one anchor entry per layer (its attention entry
    // when it has one) and 0 on the rest. It is the cost, not the placement: kv_device[slot] says where each slot's KV
    // lives, which can differ from on_device.
    size_t                 kv_size           = 0;
    placement_priority     priority          = placement_priority::COUNT;  // Sort key
    int                    layer_id          = -1;  // Layer number (earlier = higher priority within same level)
    int                    expert_id         = -1;  // -1 for dense weights, >=0 for individual MoE experts
    expert_tensor_role     expert_role       = expert_tensor_role::UNKNOWN;  // gate/up/down for MoE expert tensors
    ggml_layout_mode       layout            = GGML_LAYOUT_AOS;  // Materialized device layout planned for this entry
    placement_host_backing host_backing = placement_host_backing::PINNED;  // which host term this entry's bytes reach
    // Two meanings, two fields (llama.cpp-21jd). alternate_layouts: layouts a device
    // holds as a REPLICA, materialized there instead of the primary (multi-device
    // and no-P2P candidates, MoE PP/i8 variants; readers filter per alternate by
    // target). extra_layouts: a dense layout held AS WELL as the on-device primary,
    // on the same device -- today only the oneDNN WOQ second copy. Folding the extra
    // copy into alternate_layouts once made S1-PRELOAD stage every primary as WOQ.
    std::vector<placement_alternate_layout> alternate_layouts;
    std::vector<placement_alternate_layout> extra_layouts;          // target_device always -1 (same device)
    bool                                    on_device     = false;  // true = VRAM (any device), false = host
    int                                     target_device = -1;     // Target GPU device_id (-1 = host/CPU)
    size_t vram_charge_size = 0;  // Bytes consumed by zone_alloc(WEIGHT) after allocator rounding

    placement_entry() = default;

    placement_entry(std::string        tensor_name,
                    size_t             source_size,
                    size_t             destination_size,
                    size_t             kv_bytes,
                    placement_priority placement_prio,
                    int                layer,
                    int                expert,
                    expert_tensor_role role,
                    bool               device_resident,
                    int                target) :
        name(std::move(tensor_name)),
        src_size(source_size),
        dst_size(destination_size),
        kv_size(kv_bytes),
        priority(placement_prio),
        layer_id(layer),
        expert_id(expert),
        expert_role(role),
        on_device(device_resident),
        target_device(target),
        vram_charge_size(placement_vram_charge_bytes(destination_size)) {}

    // Whether this entry is a routed expert the plan leaves on the host with `backing` as its host memory. A device
    // entry never is, although a load that maps files marks it FILE_MAPPED (its staging source) and one that maps
    // none leaves it PINNED.
    bool is_routed_host_expert(placement_host_backing backing) const {
        return expert_id >= 0 && !on_device && host_backing == backing;
    }
};

struct placement_tensor_info {
    std::string name;
    size_t      size              = 0;
    ggml_type   type              = GGML_TYPE_COUNT;
    int64_t     ne[GGML_MAX_DIMS] = {};
    // Declared capacities copied into the immutable inventory; never live values. The loader fills neither (a test
    // may): plan_moe_mmid_workspaces then takes the plan's own figure.
    uint32_t    planner_n_ubatch  = 0;
    uint32_t    planner_n_seq_max = 0;
    // The largest micro-batch the load names, for the dense route record alone
    // (ggml_sycl_dense_planned_f16_from_rows). Not planner_n_ubatch: plan_moe_mmid_workspaces takes that one before the
    // plan's own, which each runtime context transaction rewrites, so a load's value there would freeze the MMID pool.
    // A later context with a larger micro-batch is not in this figure: the load plans no slots for a route that only
    // such a context reaches, and the graph-entry walk sizes the buffers from the graph itself.
    uint32_t    dense_route_n_ubatch = 0;
    // The model loader's role for the tensor: consumed only by a row gather (GET_ROWS), so no MUL_MAT scratch is
    // planned for it (ggml_sycl_tensor_info::get_rows_only).
    bool        get_rows_only     = false;
    // Activation rows one token feeds the weight's MUL_MAT (ggml_sycl_tensor_info::rows_per_token); the zone
    // adapter multiplies the weight's per-token activation figures by it.
    uint32_t    rows_per_token    = 1;
    // Weights of this type and shape in the whole model (ggml_sycl_tensor_info::model_shape_count); 0 unknown.
    uint16_t    model_shape_count = 0;

    placement_tensor_info() = default;

    placement_tensor_info(std::string tensor_name, size_t tensor_size) :
        name(std::move(tensor_name)),
        size(tensor_size) {}

    bool has_shape() const { return type >= 0 && type < GGML_TYPE_COUNT && ne[0] > 0 && ne[1] > 0; }
};

// A lazy table, a distinct inventory class (th32 §4.1): its rows are read per ubatch, either from a locked HOST_CPU
// body or from the file (lazy_residency). It is never a placement entry and never a placement_tensor_info: a device
// tier is forbidden for it, so the planner cannot offer one, and it sits outside the tensor inventory, so
// max_tensor_bytes, max_staging_pair_bytes and every zone maximum that populate_host_zone_sizing() and
// unified_cache_adapt_zone_inventory() compute never see it (a 30 GiB table counted as max_tensor would make the host
// STAGING zone alone ~60 GiB). The planner decides its residency from these fields (§4.3 step 4).
struct placement_lazy_table_info {
    std::string name;
    ggml_type   type              = GGML_TYPE_COUNT;
    int64_t     ne[GGML_MAX_DIMS] = {};
    size_t      row_size          = 0;   // bytes of one row in the file's type, the unit a STORAGE cache holds
    uint32_t    rows_per_token    = 0;   // rows one token reads; sizes the cache floor
    int32_t     consumer_layer    = -1;  // the layer that reads it; orders the decision (ascending)
    // The table's byte range in the model's files, by value from the loader's per-file lazy-range record.
    uint32_t    file_index        = 0;
    size_t      file_offset       = 0;
    size_t      table_bytes       = 0;
    // libllama's answer for a table that is never held whole on the host: the planner places it STORAGE whatever room
    // the host has, and caps its row cache, index included, at min(2 GiB, the table's HOST body), or at its floor when
    // the floor alone is larger.
    bool        storage_only      = false;
};

// Adapt a placement inventory into the dependency-free descriptors that the
// structural zone classifier consumes (see zone-sizing.hpp). Two independent
// sites size zones from a maximum over an inventory — populate_host_zone_sizing
// and the tensor-inventory registration in ggml-sycl.cpp — and both must feed
// the classifier the SAME fields. An adapter that dropped type/ne/has_shape
// would put every tensor in its own group, classify nothing as a per-layer
// weight family, and silently collapse every maximum back to the global one,
// which is indistinguishable from the reclaim genuinely being zero. Shared so
// there is one place for that to be right.
std::vector<zone_tensor_desc> unified_cache_adapt_zone_inventory(const std::vector<placement_tensor_info> & inventory);

// What the dense route record (dense-route.hpp) is asked about a weight when its scratch is planned. False for a weight
// with no shape and for an expert stack, whose workspace is its own.
bool unified_cache_dense_planned_weight(const placement_tensor_info & item, ggml_sycl_dense_planned_weight & w);

// The routes GGML_SYCL_DENSE_ROUTE_OFF switches off, a bit per ggml_sycl_dense_route. The plan and the dispatch both
// read this, once per process.
uint32_t unified_cache_dense_routes_off();

// Per-device VRAM budget for multi-GPU placement planning.
struct device_budget {
    int    device_id       = 0;     // SYCL device index
    size_t vram_budget     = 0;     // Available VRAM bytes for weights on this device
    size_t total_vram      = 0;     // Total VRAM on this device (for proportional split)
    double dense_score     = 1.0;   // Queried dense-execution capability score
    bool   dense_supported = true;  // False when dense dispatch cannot run on this device
};

// Multi-GPU parallelism mode (GGML_SYCL_MULTI_GPU_MODE env var).
enum class multi_gpu_mode : uint8_t {
    LAYER  = 0,  // Pure layer parallelism (no cross-device expert sharing)
    EXPERT = 1,  // Pure expert parallelism (all layers replicated, experts split)
    HYBRID = 2,  // Layer parallelism for dense + expert parallelism for MoE (default)
};

// Bytes of one unpadded row of `n` elements in a K/V of `type` (a ggml_type): whole blocks for NVFP4, and the f16
// size for everything else, which is what the load plans with for any other -ctk/-ctv type.
inline size_t kv_row_bytes(int32_t type, int64_t n) {
    if (type == GGML_TYPE_NVFP4) {
        return static_cast<size_t>((n + nvfp4::BLOCK_VALUES - 1) / nvfp4::BLOCK_VALUES) * nvfp4::BLOCK_BYTES;
    }
    return static_cast<size_t>(n) * sizeof(ggml_fp16_t);
}

// llama.cpp-3aos: the ONE per-layer KV byte formula every SYCL KV-sizing path
// must share. Before this ticket, placement_kv_info::kv_bytes_per_swa_layer()
// (input-side estimation, used while a plan is being built) and
// placement_plan::kv_size_for_layer() (persisted-plan query, used at
// runtime-context-update and eviction time) each carried their own copy of
// "SWA cells = GGML_PAD(min(n_ctx, n_swa + n_ubatch), 256)" against a single
// GLOBAL (n_embd_k_gqa, n_embd_v_gqa) width pair and one SWA/non-SWA mask.
// That is exactly wrong for a heterogeneous model: Gemma 4 E4B's
// full-attention layers are WIDER than its SWA layers (1024 vs 512 on E4B),
// and a trailing block of layers has NO K/V of their own at all
// (llama_hparams::has_kv() == false -- they reuse an earlier layer's KV).
// Both call sites now go through this one function, parameterized by the
// PER-LAYER kind/width so they cannot independently drift out of sync again.
//
// llama.cpp-3aos: llama's iSWA cache is per-stream unless kv_unified, so
// SWA sizing has TWO modes. Derived from llama_context::llama_context()'s
// n_ctx_seq derivation and llama_kv_cache_iswa::llama_kv_cache_iswa()'s
// size_swa (both cited by function at the branch below), confirmed
// against a live GPU run's own printed shapes (n_ctx_seq/kv_unified log
// lines, and the exact overflow byte counts):
//   - kv_unified == false (llama-completion/llama-bench's default; also
//     llama-server unless overridden): the KV cache is split into n_seq_max
//     independent STREAMS, each of n_ctx_seq = GGML_PAD(n_ctx / n_seq_max, 256)
//     cells (llama-context.cpp's own derivation -- re-derived here from the
//     ALREADY-ADJUSTED n_ctx this function receives, which
//     llama_context::llama_context() guarantees equals n_ctx_seq * n_seq_max
//     exactly by construction, in that same constructor). Each stream's
//     SWA window is capped independently: n_swa + max(n_ubatch, 64) (one
//     sequence a stream). Total SWA cells across all streams = n_seq_max *
//     that per-stream cap.
//   - kv_unified == true: one stream of n_ctx_seq == n_ctx cells; ITS window
//     scales with n_seq_max -- the case the NAS box's server
//     (llama.cpp-3aos's original report) exercised. Each sequence also holds
//     the drafted rows it can take back (llama.cpp-t2kv), so the cap is
//     (n_swa + 64) * n_seq_max + n_ubatch; with n_seq_max == 1 it is the
//     per-stream cap above.
// llama_kv_cache_iswa_size_swa() (src/llama-kv-cache-iswa.h) is the original
// of this arithmetic and test-kv-size-mirror compares the two.
// Verified against the lead's GPU run (-c 4096 -np 4 -ub 512, kv_unified=
// false, n_ctx_seq=1024 printed by llama itself): Gemma 4 E4B (n_swa=512)
// size_swa_per_stream = PAD(min(1024, 512+512=1024), 256) = 1024,
// total_cells = 4*1024 = 4096, K bytes = 4096*512*2 = 4,194,304 -- exactly
// the overflow line's nbytes. GPT-OSS 20B (n_swa=128, same -np 4)
// size_swa_per_stream = PAD(min(1024, 128+512=640), 256) = 768,
// total_cells = 4*768 = 3072, K bytes = 3072*512*2 = 3,145,728 -- exactly
// its overflow line's nbytes too.
//
// llama.cpp-uajm: swa_full (llama_context_params::swa_full) is the THIRD
// input the SWA arithmetic depends on. llama_kv_cache_iswa::llama_kv_cache_iswa()
// (src/llama-kv-cache-iswa.cpp) computes the windowed size_swa above and
// then, `if (swa_full) { size_swa = size_base; }` -- size_base being
// kv_size = cparams.n_ctx_seq, the per-stream cell count of the non-SWA
// cache. An SWA layer under swa_full therefore holds n_ctx_seq * n_stream
// = n_ctx cells, byte-identical to the FULL branch below for the same
// width, so it falls through to that branch. Sizing it by the window
// regardless (what this function did before) planned 1,572,864 B for
// GPT-OSS 20B layer 0 at -c 4096 -ub 512 while llama allocated a
// 4096-cell K tensor of 4,194,304 B into it: "[KV-REMAP] ERROR: cache_k_l0
// overflows layer alloc! off_in_layer=0 + nbytes=4194304 > la.size=1572864"
// for every raw-API consumer keeping llama_context_default_params()'s
// swa_full=true (common's default is false, so no CLI tool ever hit it).
// The kind stays SWA for reporting; only the byte count changes.
inline size_t kv_layer_bytes_for_kind(uint8_t  kind,
                                      uint32_t k_width,
                                      uint32_t v_width,
                                      uint32_t n_ctx,
                                      uint32_t n_swa,
                                      uint32_t n_ubatch,
                                      uint32_t n_seq_max,
                                      bool     kv_unified,
                                      bool     swa_full,
                                      int32_t  type_k = GGML_TYPE_F16,
                                      int32_t  type_v = GGML_TYPE_F16) {
    // The cell arithmetic, and the K/V byte rule, are the one pair of functions
    // the region fit's slots use too (kv-runtime-demotion.hpp); this is the
    // load-time estimate, which has no context to ask: the context's K/V types, unpadded.
    static_assert(static_cast<int>(KV_CELLS_FULL) == static_cast<int>(GGML_SYCL_KV_LAYER_FULL) &&
                      static_cast<int>(KV_CELLS_SWA) == static_cast<int>(GGML_SYCL_KV_LAYER_SWA) &&
                      static_cast<int>(KV_CELLS_SHARED) == static_cast<int>(GGML_SYCL_KV_LAYER_SHARED),
                  "kv_cells_kind must mirror ggml_sycl_kv_layer_kind");
    kv_layer_desc layer;
    layer.n_embd_k_gqa = k_width;
    layer.n_embd_v_gqa = v_width;
    layer.has_kv       = 1;
    const size_t cells = kv_layer_cells(kind, n_ctx, n_ubatch, n_seq_max, kv_unified, swa_full, n_swa);
    // kv_row_bytes() restates ggml_row_size so this header needs no ggml-base;
    // test-sycl-kv-layer-sizing (f16) and test-sycl-kv-nvfp4-plan (NVFP4) sweep it.
    return kv_layer_tensor_bytes(layer, type_k, type_v, cells, /*pad_to=*/1, kv_row_bytes);
}

// The inventory supplies kind and both widths together, one entry per slot (including shared and host-only
// slots). Only that complete shape bounds KV. Zero means a legacy or incomplete shape: keep the uniform fallback.
inline size_t kv_shape_slot_count(const std::vector<uint8_t> &  kind,
                                  const std::vector<uint32_t> & k_width,
                                  const std::vector<uint32_t> & v_width) {
    return kind.size() == k_width.size() && kind.size() == v_width.size() ? kind.size() : 0;
}

// The KV cache slots that the weight layers [first_layer, last_layer] execute, ascending. `layer_phys` maps a slot to
// the weight layer (`blk.N`) that executes it (placement_kv_info::layer_phys). An empty map is the identity, so the
// slots are the layer ids themselves.
inline std::vector<int> kv_slots_of_layers(const std::vector<int32_t> & layer_phys, int first_layer, int last_layer) {
    std::vector<int> slots;
    if (layer_phys.empty()) {
        for (int layer = std::max(first_layer, 0); layer <= last_layer; ++layer) {
            slots.push_back(layer);
        }
        return slots;
    }
    for (size_t slot = 0; slot < layer_phys.size(); ++slot) {
        if (layer_phys[slot] >= first_layer && layer_phys[slot] <= last_layer) {
            slots.push_back(static_cast<int>(slot));
        }
    }
    return slots;
}

// True when every KV slot is its own layer: no map, or a map that names each slot's own id.
inline bool kv_layer_phys_is_identity(const std::vector<int32_t> & layer_phys) {
    for (size_t slot = 0; slot < layer_phys.size(); ++slot) {
        if (layer_phys[slot] != static_cast<int32_t>(slot)) {
            return false;
        }
    }
    return true;
}

// The micro-batch a load plans at when its inventory names none (n_ubatch 0): the loader's default.
constexpr uint32_t PLACEMENT_LOAD_N_UBATCH_DEFAULT = 512;

// The micro-batch a load plans at: the inventory's n_ubatch, or PLACEMENT_LOAD_N_UBATCH_DEFAULT when it names none. The
// one rule the stage's dense scratch, the lazy tables' cache floor and the MoE prompt ring all read.
inline uint32_t placement_load_n_ubatch(uint32_t n_ubatch) {
    return n_ubatch != 0 ? n_ubatch : PLACEMENT_LOAD_N_UBATCH_DEFAULT;
}

// Explicit planner inputs used for KV sizing and placement.
struct placement_kv_info {
    uint32_t              n_layer      = 0;
    uint32_t              n_embd_k_gqa = 0;  // FULL-attention width fallback (homogeneous models / no per-layer data)
    uint32_t              n_embd_v_gqa = 0;
    uint32_t              n_ctx        = 0;
    uint32_t              n_ubatch     = 512;  // Physical batch size (for SWA KV sizing)
    // llama.cpp-3aos: max active sequences (llama_context's n_seq_max /
    // --parallel). Scales the SWA cell count in kv_bytes_per_swa_layer()/
    // kv_bytes_for_layer() -- in a unified stream llama_kv_cache_iswa holds
    // a window for each of the n_seq_max sequences (kv_layer_cells() has the
    // formula). Default 1 preserves the single-sequence behavior when a
    // caller never sets this field.
    uint32_t              n_seq_max    = 1;
    // llama.cpp-3aos: mirrors llama_cparams::kv_unified (src/llama-context.cpp;
    // default false, matching llama's own default). Selects which of the
    // two SWA sizing modes kv_layer_bytes_for_kind() uses -- see that
    // function's own comment for the full derivation. This is a RUNTIME
    // property (like n_seq_max above), not told to a load; the runtime
    // transaction body (ggml_sycl_run_runtime_context_transaction(),
    // ggml-sycl.cpp) sets it, and so does a plan beside an announced draft
    // model (placement_open_target_context).
    bool                  kv_unified   = false;
    // The K and V element types of the context (-ctk/-ctv), ggml_type: at load from the caller's hints
    // (placement_kv_apply_hints), then the runtime transaction's. The indexer's cached keys are F16 whatever these say.
    ggml_type             type_k           = GGML_TYPE_F16;
    ggml_type             type_v           = GGML_TYPE_F16;
    // llama.cpp-uajm: mirrors llama_context_params::swa_full (include/llama.h).
    // When set, llama_kv_cache_iswa::llama_kv_cache_iswa()
    // (src/llama-kv-cache-iswa.cpp) allocates every SWA layer at size_base
    // (n_ctx_seq cells per stream) instead of the window, so an SWA layer
    // holds exactly as many bytes as a FULL layer of the same width --
    // kv_layer_bytes_for_kind() must size it so or the planned slab
    // overflows at context init. Default false matches common/common.h's
    // default (every CLI tool); llama_context_default_params() sets TRUE,
    // so raw-API consumers hit the other mode. Like kv_unified above this
    // is a RUNTIME property, set in the same two places.
    bool                  swa_full     = false;
    // llama.cpp-o3a0: max query-head count across all oneDNN-eligible layers
    // (0 if unknown/unset), split by attention window class -- see
    // ggml_sycl_tensor_inventory::n_head_ctx_max/n_head_swa_max
    // (ggml-sycl.h) for the full rationale. Feeds the window-aware oneDNN
    // Graph-scratch zone floor -- see
    // placement_plan::planner_n_head_ctx_max/planner_n_head_swa_max. The SWA
    // window itself is n_swa below, already carried by this struct.
    uint32_t          n_head_ctx_max   = 0;
    uint32_t          n_head_swa_max   = 0;
    // llama.cpp-rqak: max query-head count across ALL attention layers,
    // eligibility ignored -- feeds the non-FA batched mul_mat attention
    // guard (ggml_sycl_check_nonfa_attn_scratch(), ggml-sycl.cpp), which
    // runs on every attention layer regardless of oneDNN eligibility and so
    // cannot use the two per-class fields above (both can be 0 when every
    // layer is oneDNN-ineligible). See
    // ggml_sycl_tensor_inventory::n_head_all_max (ggml-sycl.h) for the full
    // rationale and placement_plan::planner_n_head_all_max below for where
    // this is threaded to next.
    uint32_t          n_head_all_max   = 0;
    bool              n_ctx_is_runtime = false;
    // llama.cpp-8ecj: the context the model opens with, from ggml_sycl_tensor_inventory::n_ctx_context: the caller's
    // request (llama.cpp-ak0p). n_ctx above stays the load's own planning shape; this one sizes the KV room the planner
    // holds ahead of the routed experts, and the plan's context shape (placement_plan::context_n_ctx), which the oneDNN
    // Graph scratch floor is sized for. 0 = no request reached the load: no room is held, and the floor takes n_ctx.
    uint32_t              n_ctx_context    = 0;
    // llama.cpp-7fmt: n_ctx_context is the model's default context (the training context, which a caller that names
    // no n_ctx creates) rather than one the caller named; from ggml_sycl_tensor_inventory::n_ctx_context_is_default.
    // The room's lines say so, and it enters the decision in one direction only: for the default context a routed-
    // expert type with no measured CPU rate refuses the room for every layer instead of being priced at
    // cpu_expert_gbps (kv_room_expert_rate_for, kv-room-cost.hpp). It never makes a room held.
    bool                  n_ctx_context_is_default = false;
    // The load's host-backing fact (design 5efe §4.3-4.4), which the staging proc derives once from libllama's resolved
    // inputs in ggml_sycl_tensor_inventory (use_mmap_resolved, use_mlock_resolved, host_weight_layout); the plan
    // copies it and is the store every reader asks. load_maps_files: libllama resolved use_mmap and this build has the
    // file-mapping tier, so a host-resident weight is FILE_MAPPED (a routed expert, token_embd, a dense weight read in
    // the file layout) or CPU_OWNED (a dense weight ggml-cpu repacks), and a device-planned weight's staging source is
    // the mapping. false keeps every backing PINNED, today's figures. load_locks_files: -lm mmap+mlock, so the mapped
    // bytes are locked and charged (§4.5). host_weight_layout: libllama's resolved GGML_SYCL_HOST_WEIGHT_LAYOUT, copied
    // unchanged (enum ggml_sycl_host_weight_layout). cpu, its default, is the one layout whose dense weights are
    // CPU_OWNED; cpu and plain put a host-planned dense weight of a load that maps no files outside the loader's
    // SYCL_Host buffer (placement_loader_holds_host_dense). Unstaged it is OFF, a zeroed inventory's value.
    bool                  load_maps_files          = false;
    bool                  load_locks_files         = false;
    uint8_t               host_weight_layout       = GGML_SYCL_HOST_WEIGHT_LAYOUT_OFF;
    // Whether the inventory the kv_info was filled from is unbound: it names every weight of the file, the ones the
    // loader will put outside SYCL buffers included. The load's early pass and the plan dry run plan such an
    // inventory (libllama's early builder walks weights_map); the late pass plans the one libllama builds once the
    // tensors are created, which keeps only the tensors on SYCL buffers. Set by the pass that fills the kv_info, not
    // from the inventory. Unstaged it is false: every entry is counted in the loader's buffer, the safe direction.
    bool                  load_inventory_unbound   = false;
    // Whether the loader binds the SYCL_Host buffer type for a SYCL layer's weights: the backend's
    // ggml_backend_sycl_weights_evictable(), the answer libllama's prefer_host_weights reads. With load_maps_files it
    // decides placement_loader_fact_for(). Unstaged it is false: no loader buffer is charged.
    bool                  load_weights_evictable   = false;
    // The device whose cache's pinned pool holds that buffer: the one device the backend scheduler sees, whose
    // SYCL_Host buffer type libllama binds for every SYCL layer, so every chunk of the buffer comes from that device's
    // cache. -1 when the scheduler sees more than one device: libllama then binds each layer's device's buffer type, so
    // the buffer is split across their pools by layer. Unstaged it is -1: no pool is known to hold it.
    int                   load_loader_device       = -1;
    // The SYCL_Host buffer type's chunk cap (GGML_SYCL_HOST_BUFFER_CHUNK_MB): the largest buffer it lets ggml-alloc
    // request before the WEIGHT zone bounds it (host_zone_buffer_max_size). The plan replays the loader's split of
    // its tensors into buffers with it. Unstaged it is 0: no cap beyond the zone's.
    size_t                load_loader_buffer_cap   = 0;
    // llama.cpp-w013, llama.cpp-7fmt: what the planner weighs a layer's room by (owner ruling 2026-10-10). The room
    // is held for a layer only when the attention it keeps on the device is worth more per decode token than the
    // routed experts it displaces: the host would read the layer's KV at ctx_fill_pct percent of n_ctx_context at
    // host_attn_gbps and pay host_split_us for each CPU split the layer adds, and the displaced experts would be read
    // at their type's measured CPU rate (cpu_expert_gbps for a type with none), each with probability
    // n_expert_used / n_expert (kv-room-cost.hpp). The backend fills these once, where it copies the inventory in, from
    // GGML_SYCL_PLAN_CTX_FILL_PCT, GGML_SYCL_PLAN_HOST_ATTN_GBPS, GGML_SYCL_PLAN_CPU_EXPERT_GBPS and
    // GGML_SYCL_PLAN_HOST_SPLIT_US; a test sets them directly. The two rates must be finite and > 0 and the split cost
    // finite and >= 0 (the planner asserts it, since the rates divide and the split cost adds); the fill is clamped
    // to [0, 100] where it is used.
    double                ctx_fill_pct             = PLACEMENT_CTX_FILL_PCT_DEFAULT;
    double                host_attn_gbps           = PLACEMENT_HOST_ATTN_GBPS_DEFAULT;
    double                cpu_expert_gbps          = PLACEMENT_CPU_EXPERT_GBPS_DEFAULT;
    double                host_split_us            = PLACEMENT_HOST_SPLIT_US_DEFAULT;
    // GGML_SYCL_PLAN_CPU_EXPERT_GBPS was given, so cpu_expert_gbps prices every routed-expert type (llama.cpp-7fmt).
    bool                  cpu_expert_gbps_set      = false;
    // What sizes the prompt phase's window ring at plan time, so the planner can hold the ring's room in the WEIGHT
    // zone before it packs the routed experts. moe_stream_staged_types has bit t set when the batched prompt
    // executor takes a host-staged expert of ggml_type t, which is the type half of its staged claim: only a claimed
    // matrix takes a ring slot. moe_stream_group_cap is the executor's group cap
    // (GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX, 0 = none), which bounds the ring's window. moe_stream_nvfp4_woq picks
    // the window's per-expert unit for NVFP4 (moe_stream_expert_unit_bytes). The backend fills all three where it
    // copies the inventory in; a test sets them directly. Mask 0 sizes no ring and holds no room.
    std::bitset<GGML_TYPE_COUNT> moe_stream_staged_types{};
    size_t                moe_stream_group_cap     = 0;
    // NVFP4's prompt experts take the WOQ arm, so the window ring's per-expert unit is its planes (Inkling Task 29e
    // (llama.cpp-bkc8)).
    bool                  moe_stream_nvfp4_woq     = false;
    // GGML_SYCL_MOE_SPREAD_PLACEMENT: the single-device planner walks the routed experts in the spread order when they
    // do not all fit; a multi-device plan ignores it and keeps the layer-first order. The backend fills it where it
    // copies the inventory in; a test sets it directly.
    bool                  moe_spread               = false;
    // The cells a layer the device room of the decode KV asks for (kv-decode-room.hpp); 0 = no room. The backend fills
    // it from GGML_SYCL_KV_DECODE_ROOM where it copies the inventory in; a test sets it directly.
    uint32_t                     decode_room_cells        = 0;
    // KV_DECODE_ROOM_HINT_* bits of the context the model opens with, copied from the inventory.
    uint8_t                      decode_room_hints        = 0;
    // MoE hyperparameters (0 for dense models)
    int               n_expert_used    = 0;  // Top-k experts selected per token
    // SWA (Sliding Window Attention) — 0 means all layers use full attention
    uint32_t          n_swa            = 0;
    uint32_t          n_swa_layers     = 0;
    // Per-layer SWA flag: swa_layer_mask[il] == true means layer il uses SWA.
    // Empty when n_swa_layers == 0 (all layers use full attention).
    std::vector<bool> swa_layer_mask;
    // llama.cpp-3aos: per-layer attention kind and KV width -- see
    // ggml_sycl_tensor_inventory::kv_layer_kind/kv_k_width_per_layer/
    // kv_v_width_per_layer (ggml-sycl.h) for the full rationale and the enum
    // values. Empty when not populated; kv_bytes_for_layer() then falls back
    // to swa_layer_mask plus the global n_embd_k_gqa/n_embd_v_gqa width (the
    // pre-existing, homogeneous-model-only behavior).
    std::vector<uint8_t>  layer_kind;     // enum ggml_sycl_kv_layer_kind per layer
    std::vector<uint32_t> layer_k_width;  // Per-layer K width (elements); 0 for SHARED layers
    std::vector<uint32_t> layer_v_width;  // Per-layer V width (elements); symmetric
    // llama.cpp-8ecj: ggml_sycl_tensor_inventory::kv_idx_k_width_per_layer, the key width of each layer's indexer
    // key cache (a second buffer over the layer's cells, K only); empty or 0 where a layer has none.
    std::vector<uint32_t> layer_idx_k_width;
    // The weight layer (`blk.N`) that executes each KV cache slot, from ggml_sycl_tensor_inventory::kv_layer_phys. A
    // looped model runs one weight layer for several slots. Empty means every slot is its own layer. Every array above
    // is indexed by slot. The planner keys KV by slot: a slot's KV lives where the layer that executes it lives, and
    // the layer is charged for each of its slots.
    std::vector<int32_t>  layer_phys;

    // The micro-batch the caller named, from ggml_sycl_tensor_inventory::n_ubatch_context; 0 = none named. n_ubatch
    // above stays the load's planning shape. When it is non-zero it is also the plan's context micro-batch
    // (placement_plan::context_n_ubatch, which the oneDNN Graph scratch floor is sized for), held to the context.
    uint32_t                           n_ubatch_context = 0;
    // llama.cpp-ufix: the micro-batch the KV at n_ctx_context is sized for, where the plan charges it as the context
    // opens it (placement_open_target_context); 0 = the planning n_ubatch. A window layer holds one beside its window.
    uint32_t                           kv_context_n_ubatch = 0;
    // The RUNTIME zone room the PP MoE oneDNN scratch ring of that micro-batch needs above the default ring's zone. The
    // backend fills it on the single-device path before each plan (unified_cache_explicit_ubatch_room()); it is invalid
    // when no micro-batch above n_ubatch was named, the model has no ring, or there is no arena. The planner weighs it
    // against the routed experts (placement_plan::explicit_ubatch).
    pp_moe_onednn_explicit_ubatch_room explicit_ubatch;

    // The lazy tables (th32 §4.1), copied from the inventory's lazy-table class; empty for a model with none, which
    // leaves every plan figure as it was. They never enter tensor_inventory, so no zone maximum sees them.
    std::vector<placement_lazy_table_info> lazy_tables;
    // MemAvailable from the load's one host-budget sample (host_ledger_mem_available()): P3's reading (§4.3 step 4,
    // MemAvailable_pre - expected_host - 5 >= 24 GiB), from the same sample as the budget. 0 = no sample: P3 cannot
    // hold, so a plan that carries lazy tables refuses.
    size_t                                 host_mem_available_pre = 0;
    // Whether the budget this plan is made against is GGML_SYCL_HOST_RESERVE_MB's override, from the same sample as
    // the budget (host_ledger_budget_overridden() for a load): the source the [HOST-PLAN] lazy line prints (§10).
    bool                                   host_budget_overridden = false;
    // Whether the budget this plan is made against is the refusal host-headroom-exhausted, with the MemTotal and the
    // headroom it compared, from the same sample as the budget (the stored values for a load, a dry run's own): the
    // reason the plan's would-refuse line names (design 5efe §4.5).
    bool                                   host_headroom_exhausted = false;
    size_t                                 host_mem_total          = 0;
    size_t                                 host_headroom           = 0;
    // The two limits of that sample that no MemAvailable raises the budget past (host_budget_result::share, ::cap):
    // the share term and GGML_SYCL_HOST_RESERVE_MB's cap, whether or not the cap is the budget. The context-refusal
    // WARN compares each with the host plan and the context's host-tier KV (llama.cpp-fqis).
    size_t                                 host_budget_share       = k_host_budget_uncapped;
    size_t                                 host_budget_cap         = k_host_budget_uncapped;
    // A cold expert class is selected (§4.3 step 4): the cold set is not implemented, so a plan that carries lazy
    // tables refuses it rather than plan a set it cannot hold.
    bool                                   cold_expert_class      = false;
    // The load transaction this plan is made for (g_sycl_plan_load_effect_txn at the stage), which the STORAGE decline
    // line names and which keys it, one line per table and load (§3.3, §10); 0 for a plan made outside a load, a dry
    // run's or a direct fixture's, which prints every decline.
    uint64_t                               lazy_load_txn           = 0;
    // That load's owner (g_sycl_plan_load_effect_owner), which the plan's per-context scratch terms are stored under;
    // empty for a plan made outside a load, whose terms no model owns.
    lifecycle::SlotToken                   load_owner{};
    // llama.cpp-wr5u: set by a planner that plans again with no room for the announced draft model, because the host
    // could not take the tables it had moved for that room.
    bool                                   no_draft_room           = false;

    bool valid() const { return n_layer > 0 && n_embd_k_gqa > 0 && n_embd_v_gqa > 0 && n_ctx > 0; }

    uint32_t idx_k_width(uint32_t il) const { return il < layer_idx_k_width.size() ? layer_idx_k_width[il] : 0; }

    bool has_per_layer_kv_truth(uint32_t il) const {
        return il < layer_kind.size() && il < layer_k_width.size() && il < layer_v_width.size();
    }

    uint32_t n_full_attn_layers() const { return n_layer > n_swa_layers ? n_layer - n_swa_layers : 0; }

    // Returns true if KV cache slot `slot` uses SWA. Falls back to false when
    // the per-slot mask is not populated.
    bool is_swa_layer(int slot) const {
        if (slot < 0 || swa_layer_mask.empty()) {
            return false;
        }
        if (static_cast<size_t>(slot) >= swa_layer_mask.size()) {
            return false;
        }
        return swa_layer_mask[slot];
    }

    size_t kv_bytes_per_layer() const { return kv_bytes_per_layer(n_ctx); }

    // A representative full-attention layer at a context of `ctx` tokens, at the global width. The uniform fallback
    // of kv_bytes_for_layer_at() forwards here, so this formula is the only one for it (llama.cpp-8ecj).
    size_t kv_bytes_per_layer(uint32_t ctx) const {
        if (!valid() || ctx == 0) {
            return 0;
        }
        // llama.cpp-3aos: routed through kv_layer_bytes_for_kind()'s FULL
        // branch (numerically identical -- that branch does not consult
        // n_swa/n_ubatch/n_seq_max/kv_unified/swa_full) so the arithmetic
        // lives in exactly one place, matching kv_bytes_per_swa_layer() below.
        return kv_layer_bytes_for_kind(GGML_SYCL_KV_LAYER_FULL, n_embd_k_gqa, n_embd_v_gqa, ctx, n_swa, n_ubatch,
                                       n_seq_max, kv_unified, swa_full, type_k, type_v);
    }

    size_t kv_bytes_per_swa_layer() const { return kv_bytes_per_swa_layer(n_ctx); }

    // A representative SWA layer at a context of `ctx` tokens; 0 when the model has no window.
    size_t kv_bytes_per_swa_layer(uint32_t ctx, uint32_t ubatch = 0) const {
        if (!valid() || ctx == 0 || n_swa == 0) {
            return 0;
        }
        // Must match the actual SWA KV size from llama_kv_cache_iswa, which is
        // kv_layer_cells() (llama.cpp-3aos, llama.cpp-uajm, llama.cpp-t2kv).
        // n_seq_max scales the window of a unified stream; it used to be
        // hardcoded to 1 here, which under-sized every SWA layer for any
        // --parallel > 1 context (llama.cpp-3aos). Uses the GLOBAL
        // fallback width (n_embd_k_gqa/n_embd_v_gqa, the model's
        // FULL-attention width): a model with a genuinely narrower SWA
        // width (Gemma 4 E4B) is instead sized per-layer by
        // kv_bytes_for_layer() below once layer_kind/layer_k_width/
        // layer_v_width are populated.
        // Tensor per layer: K=[n_embd_k_gqa, size_swa] + V=[n_embd_v_gqa, size_swa], of type_k and type_v.
        return kv_layer_bytes_for_kind(GGML_SYCL_KV_LAYER_SWA, n_embd_k_gqa, n_embd_v_gqa, ctx, n_swa,
                                       ubatch != 0 ? ubatch : n_ubatch, n_seq_max, kv_unified, swa_full, type_k,
                                       type_v);
    }

    // llama.cpp-3aos: the one per-layer source of truth -- both the
    // aggregate estimators above (kept for callers that want "a
    // representative full/SWA layer's bytes" rather than one specific
    // layer's) and every per-layer zone-sizing call site in this file must
    // derive from this so the planner cannot size one layer's zone from one
    // width while something else assumes another (the exact defect this
    // ticket fixes). Falls back to the legacy is_swa_layer()-based
    // aggregate split when layer_kind/layer_k_width/layer_v_width are not
    // populated (an inventory built before this ticket, or a homogeneous
    // model that never needed per-layer truth).
    // The argument is a KV cache slot; a weight layer's total over its slots is kv_bytes_for_phys_layer().
    size_t kv_bytes_for_layer(uint32_t slot) const { return kv_bytes_for_layer_at(slot, n_ctx); }

    // KV cache slot `slot`'s KV at a context of `ctx` tokens and a micro-batch of `ubatch` (0: n_ubatch), every other
    // input of the shape as this struct carries it. The planner sizes the KV room of the context the model opens with
    // from it (llama.cpp-8ecj), so that room and the per-slot charge above come from the same rule.
    size_t kv_bytes_for_layer_at(uint32_t slot, uint32_t ctx, uint32_t ubatch = 0) const {
        if (!valid() || ctx == 0) {
            return 0;
        }
        if (has_per_layer_kv_truth(slot)) {
            return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], ctx, n_swa,
                                           ubatch != 0 ? ubatch : n_ubatch, n_seq_max, kv_unified, swa_full, type_k,
                                           type_v) +
                   kv_idx_bytes_for_layer_at(slot, ctx, ubatch);
        }
        if (kv_shape_slot_count(layer_kind, layer_k_width, layer_v_width) != 0) {
            return 0;  // A weight outside the slot table has no KV, even under the identity map.
        }
        return is_swa_layer(static_cast<int>(slot)) ? kv_bytes_per_swa_layer(ctx, ubatch) : kv_bytes_per_layer(ctx);
    }

    // The indexer keys of layer `il` at `ctx` tokens: the same cells as the layer's K/V, K only. Part of
    // kv_bytes_for_layer_at(), which is what every budget charges. The allocator sizes the indexer buffer apart from
    // the K/V one through placement_plan::kv_idx_size_for_layer(), not through this helper (llama.cpp-8ecj).
    size_t kv_idx_bytes_for_layer_at(uint32_t il, uint32_t ctx, uint32_t ubatch = 0) const {
        if (!valid() || ctx == 0 || !has_per_layer_kv_truth(il) || idx_k_width(il) == 0) {
            return 0;
        }
        return kv_layer_bytes_for_kind(layer_kind[il], idx_k_width(il), 0, ctx, n_swa, ubatch != 0 ? ubatch : n_ubatch,
                                       n_seq_max, kv_unified, swa_full);
    }

    // What the context the model opens with needs on top of the KV charged at n_ctx for layer `il`: 0 when that
    // context is unknown or no larger.
    size_t kv_context_extra_bytes_for_layer(uint32_t il) const {
        const size_t at_context = kv_bytes_for_layer_at(il, n_ctx_context, kv_context_n_ubatch);
        const size_t charged    = kv_bytes_for_layer(il);
        return at_context > charged ? at_context - charged : 0;
    }

    // Weight layer `layer_id`'s KV: kv_bytes_for_layer() summed over the slots it executes. It is that one slot's
    // bytes when every slot is its own layer.
    size_t kv_bytes_for_phys_layer(int layer_id) const {
        size_t bytes = 0;
        for (const int slot : kv_slots_of_layers(layer_phys, layer_id, layer_id)) {
            bytes += kv_bytes_for_layer(static_cast<uint32_t>(slot));
        }
        return bytes;
    }
};

// What a load is told about its context's KV (ggml_sycl_tensor_inventory::kv_decode_room_hints): the decode room's
// bits, and the K and V types. A load told of no NVFP4 sizes both as F16. The runtime context transaction sets the
// context's own types later.
inline void placement_kv_apply_hints(placement_kv_info & kv, uint8_t hints) {
    kv.decode_room_hints = hints;
    kv.type_k            = (hints & KV_DECODE_ROOM_HINT_NVFP4) != 0 ? GGML_TYPE_NVFP4 : GGML_TYPE_F16;
    kv.type_v            = kv.type_k;
}

// The slot-to-layer map the planner keeps, from the one an inventory carries (its kv_layer_phys).
// The map is accepted only when it has one entry per KV slot (kv_layer_phys_count == kv_layer_count) and every entry is
// a weight layer id, in [0, kv_layer_count). A count of 0 is no map; a nonzero count with a null map is refused like a
// count mismatch. An identity map is kept empty, so a model whose slots are its layers plans exactly as it did with no
// map. A refused map is also kept empty, and the fields after `refused` say why.
struct placement_kv_layer_phys_intake {
    std::vector<int32_t> layer_phys;                   // empty: every slot is its own layer
    bool                 refused             = false;  // a map was given and does not fit the inventory
    bool                 map_missing         = false;  // a slot count was given with a null map
    uint32_t             kv_layer_phys_count = 0;      // the inventory's kv_layer_phys_count
    uint32_t             kv_layer_count      = 0;      // the inventory's kv_layer_count
    int                  bad_slot            = -1;     // the first slot whose entry is not a weight layer id, else -1
    int                  bad_layer           = -1;     // that slot's entry
};

placement_kv_layer_phys_intake placement_kv_layer_phys_from_inventory(const ggml_sycl_tensor_inventory & inventory);

struct moe_mmid_owner_workspace_plan {
    int                         owner_device = -1;
    uint32_t                    depth        = MOE_MMID_WORKSPACE_DEPTH;
    bool                        valid        = false;
    bool                        secondary_owner = false;
    // Exact canonical component-max geometry. It is not representable by one
    // source shape when different tensors contribute the K and N maxima.
    moe_mmid_workspace_geometry slot;
    size_t                      device_pool_bytes = 0;
    size_t                      host_pool_bytes   = 0;
};

// llama.cpp-5tdy: residency counts for one group of expert entries -- one
// (layer, role) of the semantic expert index, or one tensor name of the
// name-keyed fallback index -- so the per-op residency predicates read a count
// instead of sweeping every expert through lookup_expert_placement(). The plan
// stays the authority: placement_plan::build_index() derives the groups from
// the entries, and placement_plan::update_expert_placement() moves an entry
// between counts. Nothing else may change an indexed entry's on_device or
// target_device without calling build_index() again (the same contract the
// indexes themselves already carry).
struct expert_residency_group {
    int32_t                              n_entries   = 0;      // experts indexed in the group
    int32_t                              expert_span = 0;      // max expert_id + 1 over the group
    int32_t                              n_host      = 0;      // entries with on_device == false
    std::vector<std::pair<int, int32_t>> on_device_by_target;  // on_device entries per target_device

    int32_t n_on_device() const { return n_entries - n_host; }

    int32_t n_on_target(int target) const {
        for (const auto & [dev, count] : on_device_by_target) {
            if (dev == target) {
                return count;
            }
        }
        return 0;
    }

    void count_residency(bool on_device, int target, int32_t delta) {
        if (!on_device) {
            n_host += delta;
            return;
        }
        for (auto & [dev, count] : on_device_by_target) {
            if (dev == target) {
                count += delta;
                return;
            }
        }
        on_device_by_target.emplace_back(target, delta);
    }

    void add_entry(const placement_entry & e) {
        n_entries++;
        expert_span = std::max(expert_span, static_cast<int32_t>(e.expert_id) + 1);
        count_residency(e.on_device, e.target_device, 1);
    }
};

// Counts over experts [0, n) of one (layer, role), semantic index only.
struct expert_residency_counts {
    int64_t found     = 0;  // experts with a semantic entry
    int64_t host      = 0;  // found and on_device == false
    int64_t on_device = 0;  // found and on_device (any target)
    int64_t on_target = 0;  // found, on_device and target_device == the queried device
};

// The planner's decision on an explicit micro-batch's PP MoE oneDNN scratch ring (docs/backend/sycl-memory-design.md,
// "Explicit micro-batch placement"). The ring is planned in the RUNTIME zone for the micro-batch the caller named, and
// routed experts give up the device room it needs, as KV that does not fit is re-placed rather than refused. A load
// fact the runtime context transaction reads: PLACE announces the experts the room moved to the host tier, REFUSE
// refuses the context with the largest -ub that fits.
struct placement_explicit_ubatch {
    uint32_t                             n_ubatch                 = 0;  // the micro-batch decided for; 0 = no decision
    pp_moe_onednn_explicit_ubatch_action action                   = pp_moe_onednn_explicit_ubatch_action::NONE;
    size_t                               ring_bytes               = 0;  // the whole ring at n_ubatch
    size_t                               room_bytes               = 0;  // its RUNTIME zone over the default ring's
    size_t                               room_reserved_bytes      = 0;  // of that room, what the zone already holds
    // The device bytes left to the routed experts when the room was decided. They still count bytes the window ring's
    // room may later hold: that room is sized over the pack it predicts, so it is held last, once every group's
    // charge is final, and this room is decided before it.
    size_t                               expert_budget_bytes      = 0;
    // The stored bytes and count of the routed-expert triplets the pack put on the device, and of the ones the same
    // first-fit pack puts there with the held room added back (all 0 when nothing was held). The room moved the
    // difference. Counting instead the triplets that fit the second budget and not the real one over-states it, as
    // for the KV context room: the larger budget can take a larger triplet and then skip smaller ones the real pack
    // did place. The layers are the ones that keep fewer triplets on the device.
    size_t                               expert_bytes             = 0;
    size_t                               expert_groups            = 0;
    size_t                               expert_bytes_without     = 0;
    size_t                               expert_groups_without    = 0;
    size_t                               moved_layers             = 0;
    // REFUSE: the most the ring could have with every device-resident routed expert on the host tier, and the largest
    // micro-batch whose ring fits that.
    size_t                               max_ring_runtime_bytes   = 0;
    uint32_t                             largest_fitting_n_ubatch = 0;
    // The named hold on the routed-expert budget: what it is for, and the bytes the expert pack saw subtracted (the
    // whole room on PLACE and GROW_ZONE, 0 otherwise).
    const char *                         hold_reason              = nullptr;
    size_t                               hold_bytes               = 0;
    // Set on the plan the context that announced the placement at WARN published. Every later context's plan copies
    // it, so a load announces its placement once, whatever micro-batch each context runs.
    bool                                 announced                = false;

    size_t moved_bytes() const { return expert_bytes_without > expert_bytes ? expert_bytes_without - expert_bytes : 0; }
};

// The compute room the RUNTIME zone of a placed explicit micro-batch holds for that micro-batch's compute buffers, for
// the hold-spill fit to credit (zone_hold_fit_inputs): `compute_term`, the planned compute term the zone holds beside
// the micro-batch's ring and dense scratch, with xub.n_ubatch in *n_ubatch. Only PLACE sized the zone for the
// micro-batch. GROW_ZONE plans again and reads PLACE, a growth that failed plans with no decision, and REFUSE and NONE
// sized nothing, so each of those gives 0 with *n_ubatch 0.
size_t placement_explicit_ubatch_compute_room(const placement_explicit_ubatch & xub,
                                              size_t                            compute_term,
                                              uint32_t *                        n_ubatch);

struct placement_plan;

// The compute room the RUNTIME zone of `plan` holds on `device`, for the hold-spill fit to credit: `compute_term` at
// the micro-batch the zone was sized for, in *n_ubatch. A placed explicit micro-batch names its own. Otherwise, for a
// plan that named no micro-batch, the room is credited at the micro-batch the load measured the term at (the planning
// micro-batch only for an inventory that sent none), which the caller passes as `measured_n_ubatch`: the plan's
// planner_n_ubatch is the context's micro-batch, rewritten by every runtime context transaction, so it cannot say what
// the load measured. The fit credits that rung and the rungs below it (zone_hold_fit_rung_has_compute_room), except a
// rung whose own record is larger than the room, a rung without a record above the micro-batch the term was measured
// at, and the rung whose own buffer was held out. 0 with *n_ubatch 0 for a multi-device plan, another device, a
// measured micro-batch of 0 and a named micro-batch the plan did not place.
size_t placement_plan_compute_room(const placement_plan & plan,
                                   int                    device,
                                   size_t                 compute_term,
                                   uint32_t               measured_n_ubatch,
                                   uint32_t *             n_ubatch);

// Whether a context announces the load's explicit micro-batch placement at WARN: it is the first non-probe context
// since the load whose plan PLACED the micro-batch and whose room cost device bytes of routed experts. The bytes
// decide, not the count of triplets: with triplets of unequal size the device can keep as many triplets and still hold
// fewer bytes. The context's own micro-batch does not enter, because the line names the micro-batch the load placed,
// and a context whose micro-batch differs (llama-bench's -p below -ub) would otherwise leave a load that moved experts
// unannounced.
bool placement_explicit_ubatch_announces(const placement_explicit_ubatch & xub, bool probe_mode);

// The host bytes a plan commits, term by term, as configuring its host zones commits them (th32 §4.2: the plan's host
// figure is what the sizing code will commit, not a second estimate of it). The four zones are the sizes
// ggml_sycl_configure_host_zones_for_plan() hands configure_host_zones(), KV and SCRATCH at their floors; runtime is
// the RUNTIME pool it pre-allocates; rounding is what growing the pinned pool in whole chunks adds to both, each chunk
// with its header. loader_grown is what the pool grows while the loader allocates, for a buffer no chunk segment holds.
// total() is the pool's growth from an empty pool. placement_plan_host_zone_commit_terms() computes it, for the planner
// and for the configure step alike.
struct host_zone_commit_terms {
    size_t weight   = 0;  // host_zone_weight_bytes, its loader term as the zone bytes the loader's buffers take
    size_t kv       = 0;  // host_zone_kv_bytes, at least 64 MiB
    size_t staging  = 0;  // host_zone_staging_bytes
    size_t scratch  = 0;  // host_zone_scratch_bytes, at least live oneDNN scratch + max_copied_tensor_bytes + 32 MiB
    size_t runtime  = 0;  // the RUNTIME pool: the oneDNN scratchpad and the DMA staging pool
    size_t rounding = 0;  // the zones and the runtime bytes each grown to whole chunks, chunk headers included

    // The loader's SYCL_Host buffers (placement_loader_pool_footprint): loader_zone is inside weight, loader_grown is
    // outside the zones. Both are 0 for a plan that charges no loader term and on a card whose pool does not hold it.
    size_t loader_zone  = 0;
    size_t loader_grown = 0;

    // The inputs the terms were computed from, the live oneDNN scratch and the pool's chunk, so a re-plan re-records
    // from the record's inputs and never from the cache's state at the re-plan.
    size_t onednn_live = 0;
    size_t chunk       = 0;

    size_t zones() const { return weight + kv + staging + scratch; }

    size_t total() const { return zones() + runtime + rounding + loader_grown; }
};

// Defined with the lazy table's body below; the plan records each table's residency.
enum class lazy_residency : uint8_t;

// One lazy table's residency as the plan decided it (th32 §4.3 step 4), in the order the decision ran.
//   host_resident_bytes  the host bytes the table holds, each allocation counted at host_cpu_mapped_size: the mapped
//                        body for HOST, the cache slab chunks plus the index row for STORAGE (floor plus the yieldable
//                        share)
//   cache_slots          the STORAGE cache's slots (rows), floor plus yieldable; 0 for HOST
//   cache_floor_slots    the slots one double-buffered ubatch working set needs, 2 x n_ubatch x rows_per_token
//   consumer_device      the device that runs the consumer layer, -1 when the layer runs on the CPU
struct placement_lazy_table {
    std::string    name;
    lazy_residency residency{};
    int            consumer_device     = -1;
    size_t         table_bytes         = 0;
    size_t         host_resident_bytes = 0;
    size_t         cache_slots         = 0;
    size_t         cache_floor_slots   = 0;
};

// One immutable Q1_0/NVFP4 host expert recipe's shape: what its CPU workspace scales with. K is the input width, N the
// output width, q8_row_bytes one activation row in the recipe's vec-dot type.
struct moe_host_recipe_shape {
    int64_t K            = 0;
    int64_t N            = 0;
    size_t  q8_row_bytes = 0;
};

// The CPU workspace the immutable Q1_0/NVFP4 host recipes need for a micro-batch of n_tokens: the largest
// plan_moe_host_workspace() total over `shapes` at one row per token, the rows the executor's own request carries
// (ggml_sycl_build_moe_resolved_batch: count / slots_per_token). 0 for no shapes or no tokens. Returns false, and
// leaves *out untouched when it is not null, for a null `out`, for a shape whose K, N or q8_row_bytes is not positive
// (at any token count, 0 included) and on an overflow.
bool placement_moe_host_recipe_workspace_bytes_at(const std::vector<moe_host_recipe_shape> & shapes,
                                                  uint32_t                                   n_tokens,
                                                  size_t *                                   out);

// One MoE block's share of the device expert slots: of the block's `experts` routed experts, the pack put
// `device_slots` whole triplets on a device (any device of a multi-device plan). `ranked` says the block's experts
// carry popularity ranks, which the spread order follows in place of their indices.
struct placement_moe_block_slots {
    int    layer_id     = -1;
    size_t experts      = 0;
    size_t device_slots = 0;
    bool   ranked       = false;
};

// The plan's entries: chunks a copy of the plan shares, so an expert move's copy of the published plan clones only the
// chunks it writes (cow-chunked-vector.hpp states the single-writer rule and the reference hazard).
using placement_entry_store = cow_chunked_vector<placement_entry>;

// Complete placement plan for all model weights.
// Supports single-device (P4) and multi-device (P4.5) planning.
struct placement_plan {
    placement_entry_store        entries;            // All weights, sorted by priority
    size_t                       vram_bytes;         // Total planned bytes on device(s), including KV
    size_t                       host_bytes;         // Total planned bytes on host, including KV
    size_t                       weight_vram_bytes;  // Weight bytes on device(s)
    // The host weight terms by backing (design 5efe §4.4). Only charge_host_weight / uncharge_host_weight write the
    // first three, so no site adds host weight without testing the entry's backing.
    //   weight_host_bytes         host-executed PINNED / HOST_CPU entries; charged; sizes the host WEIGHT zone
    //   host_cpu_owned_bytes      CPU_OWNED entries; charged (anonymous memory); sizes nothing
    //   host_mapped_bytes         host-executed FILE_MAPPED entries; not charged (the page cache is not ours)
    //   host_mapped_source_bytes  device-planned FILE_MAPPED entries' file bytes, the staging sources; not charged
    size_t                       weight_host_bytes;
    size_t                       host_cpu_owned_bytes     = 0;
    size_t                       host_mapped_bytes        = 0;
    size_t                       host_mapped_source_bytes = 0;

    // The load's fact as the builder read it from placement_kv_info: host_backing_maps_files gives the entries their
    // §4.4 backings, and host_mapped_locked charges host_mapped_bytes as locked memory (§4.5).
    bool host_backing_maps_files = false;
    bool host_mapped_locked      = false;
    // The loader's SYCL_Host buffer as the plan's fact (placement_loader_fact_for, copied with the fact above).
    // loader_holds_weights: the loader binds the buffer for the weights the plan places. loader_device: the device
    // whose pinned pool holds it, -1 when no one pool does; the host WEIGHT zone charges the buffer as its
    // loader_residency term once, host-wide, when one does, and only that device's zone commits it.
    // loader_serves_host_experts: S1-PRELOAD serves each host-planned PINNED expert from that buffer in place, under
    // the buffer's owner, so such an expert takes no block of its own. loader_buffer_cap:
    // placement_kv_info::load_loader_buffer_cap, the buffer type's chunk cap. loader_holds_host_dense: the buffer holds
    // the plan's host-planned dense weights too (placement_loader_holds_host_dense);
    // placement_plan_loader_holds_entry() applies it to an entry.
    bool   loader_holds_weights       = false;
    int    loader_device              = -1;
    bool   loader_serves_host_experts = false;
    size_t loader_buffer_cap          = 0;
    bool   loader_holds_host_dense    = true;

    size_t                       kv_vram_bytes;      // KV bytes on device(s)
    size_t                       kv_host_bytes;      // KV bytes on host
    size_t                       vram_budget;        // VRAM budget used for planning (primary device)
    int                          device_id;          // Primary device (single-device) or -1 (multi-device)
    bool                         multi_device;       // True if plan spans multiple GPUs
    size_t                       kv_per_layer     = 0;
    size_t                       kv_per_swa_layer = 0;
    // llama.cpp-8ecj: device room the load plan held, after the dense weights and their KV and before the routed
    // experts, for the KV the context the model opens with adds on top of the KV charged at planner_n_ctx. Counted in
    // vram_bytes until the runtime context transaction re-derives the KV totals for its real shape.
    size_t                                     kv_context_reserve_bytes        = 0;
    // A dense load leaves this much of the shared zone free for the hold-spill fit, not allocated to
    // weights or KV. Persist across KV re-fits: this is a limit on capacity, not a second allocation.
    size_t                                     dense_hold_room_bytes           = 0;

    size_t kv_capacity_after_dense_hold(size_t available) const {
        return available > dense_hold_room_bytes ? available - dense_hold_room_bytes : 0;
    }

    // llama.cpp-wr5u: per device, the room of the shared zone this plan left free for the draft model the process was
    // started with (placement_plan_keep_draft_room). No entry and no KV is charged to it. Empty with none announced.
    std::map<int, size_t> draft_kept_bytes;
    // llama.cpp-ufix: per device, what the announcement asked of the card when the plan was made, also for a plan that
    // kept none of it.
    std::map<int, size_t> draft_wanted_bytes;
    // llama.cpp-ufix: per device, the plan's WARN line about that room. A plan made while the lines are held back
    // (draft_room_quiet_scope) logs none: unified_cache_plan_draft_scratch_cap logs the line of the trial it takes.
    std::map<int, std::string> draft_room_lines;
    // The planner's own facts behind planning again with no room (placement_plan_draft_room_refused_by_host): none is
    // to be kept, tables were moved to the host for it, and the host could not take the plan as first placed (over its
    // budget with the host-tier KV, or refused by a lazy table; read before a pin is withdrawn).
    bool                  no_draft_room      = false;
    bool                  draft_moved_tables = false;
    bool                  host_side_short    = false;

    size_t draft_kept_for(int device) const {
        const auto it = draft_kept_bytes.find(device);
        return it == draft_kept_bytes.end() ? 0 : it->second;
    }

    size_t draft_wanted_for(int device) const {
        const auto it = draft_wanted_bytes.find(device);
        return it == draft_wanted_bytes.end() ? 0 : it->second;
    }

    // llama.cpp-ufix: the bytes of this plan's model that the host holds and a token reads there: the weights it
    // computes with, and the KV of the context it opens with (kv_context_host_bytes). Weights can be on the host with
    // no KV beside them: the output tensor, a layer that holds no KV of its own. A gather-only table is left out: a
    // token copies a few rows of it, and the draft's room takes those first (placement_plan_keep_draft_room).
    // Routed experts are left out too: an expert on the host is a planned placement that the host executes, and a few
    // more of them on the card do not pay for smaller attention scratch where the draft gains nothing.
    // The KV part has the 6 MiB of padding a host slot is charged, and is 0 for a multi-device plan.
    size_t target_host_read_bytes() const {
        size_t bytes = kv_context_host_bytes;
        for (size_t i = 0; i < entries.size(); ++i) {
            const placement_entry & entry = entries[i];
            if (!entry.on_device && !entry.get_rows_only && entry.expert_id < 0) {
                bytes += entry.dst_size;
            }
        }
        return bytes;
    }

    // The device bytes of routed experts that room cost: the stored bytes a first-fit pack with the room added back
    // puts on the device, minus those the real pack put there (net). A load fact, for the log and the planner tests;
    // the runtime never promotes the experts back (fkpg).
    size_t                                     kv_context_room_displaced_bytes = 0;
    // llama.cpp-fqis: the host room the context the model opens with takes for its host-tier KV, at that context
    // (kv_info.n_ctx_context; the planning n_ctx when it is unknown). It is every slot the plan left on the host tier,
    // a slot it placed no KV for included (a host layer whose dense weights the late inventory leaves out; the runtime
    // creates that slot's KV on the host), plus the device slots whose KV at that context the device room this plan
    // leaves them (kv_vram_bytes, kv_context_reserve_bytes and the VRAM left free, dense WOQ copies included) cannot
    // take, demoted in the runtime's order (plan_device_kv_fit), each at kv_host_need_bytes() with its page-rounding
    // bound. A slot with no K/V of its own counts 0. SYCL_KV_Host allocates that KV on HOST_CPU when the context is
    // created, so no host zone holds it and host_planned_bytes leaves it out. The host plan leaves it its room: the
    // pin of the routed host experts is kept only beside it within the host budget, and the lazy STORAGE caches and a
    // spread plan's swap headroom are sized without its room (placement_plan_size_host_side, record_host_ledger_plan).
    // A load fact the runtime context transaction does not re-derive. 0 for a multi-device plan, whose builder does
    // not estimate it.
    size_t                                     kv_context_host_bytes           = 0;
    // llama.cpp-3f0i: what other live models held in the shared KV+weight zones this plan packed, and the room that
    // left for it (unified_cache_kv_weight_capacity), summed over the plan's devices. Both 0 with one model loaded.
    size_t                                     other_models_held_bytes         = 0;
    size_t                                     other_models_room_bytes         = 0;
    // A multi-device plan's parts of other_models_held_bytes, parallel to `devices`; empty for a single-device plan.
    std::vector<size_t>                        per_device_other_models_held;
    // The explicit micro-batch's PP MoE oneDNN scratch ring decision (single-device plans; see the struct).
    placement_explicit_ubatch                  explicit_ubatch;
    // Device room the load plan held in the WEIGHT zone, after the KV room and before the routed experts, for the
    // prompt phase's window ring: the bytes moe_stream_plan_ring_geometry gives for this plan, so the ring's first
    // reserve finds its slots there and the expert loan is only the fallback. Counted in vram_bytes, and kept there
    // when the runtime context transaction re-derives the KV totals, because the ring is reserved again at every
    // prompt. 0 when the plan stages nothing, has no host expert, or is a multi-device plan.
    size_t                                     moe_stream_ring_reserve_bytes = 0;
    // The device room of the decode KV (kv-decode-room.hpp), held before the routed experts, in vram_bytes and kept
    // there when the runtime context transaction re-derives the KV totals. No room unless the load asked for one.
    kv_decode_room                             decode_room;
    // Routed-expert triplets the decode room moved off the device: what the same first-fit pack with the room added
    // back puts there, less what the real pack put there.
    size_t                                     decode_room_displaced_triplets = 0;
    // The order the routed-expert pack walked the triplets in: true for the spread order, rank-major over every block,
    // which GGML_SYCL_MOE_SPREAD_PLACEMENT asks for and the single-device planner takes only when the experts do not
    // all fit; false for the layer-first order, which a multi-device plan always keeps. moe_block_device_slots is each
    // block's share of the device slots, in block order.
    bool                                       moe_spread                    = false;
    std::vector<placement_moe_block_slots>     moe_block_device_slots;
    // A spread plan's room in the host WEIGHT zone for swaps (host_weight_zone_terms::swap_headroom): this many extra
    // triplets, one per device expert slot unless the host plan cannot afford them, at these bytes. The ledger record
    // holds them after the lazy tables, so host_zone_weight_bytes and host_planned_bytes count them. 0 otherwise, and
    // 0 on a plan whose routed host experts stay mapped, where no swap can be issued. Like the HOST_COMPUTE reserve,
    // they are the figure planned at load, not a reservation: any role-WEIGHT host allocation takes from the same
    // room, a prompt-phase loan's host copies included, and the loan's republish of the plan does not update them.
    size_t                                     moe_swap_host_headroom_triplets = 0;
    size_t                                     moe_swap_host_headroom_bytes    = 0;
    std::vector<bool>            swa_layer_mask;  // swa_layer_mask[l] == true → SWA layer
    // llama.cpp-3aos: mirrors placement_kv_info::layer_kind/layer_k_width/
    // layer_v_width -- see that struct's field comments. Copied in at plan
    // build time (compute_placement_plan/compute_multi_device_plan) so
    // kv_size_for_layer() below can size a SPECIFIC layer's zone from the
    // same per-layer truth the planner used, instead of the uniform
    // kv_per_layer/kv_per_swa_layer split that assumes every layer of a
    // given class has the same width. Empty when kv_info never carried
    // per-layer truth (falls back to the legacy split).
    std::vector<uint8_t>                       layer_kind;
    std::vector<uint32_t>                      layer_k_width;
    std::vector<uint32_t>                      layer_v_width;
    // llama.cpp-8ecj: mirrors placement_kv_info::layer_idx_k_width, the indexer key cache's width per layer.
    std::vector<uint32_t>                      layer_idx_k_width;
    // Mirrors placement_kv_info::layer_phys: the weight layer that executes each KV slot, empty when every slot is its
    // own layer. The arrays above are indexed by slot.
    std::vector<int32_t>                       layer_phys;
    uint32_t                     planner_n_ctx            = 0;
    uint32_t                     planner_n_ubatch         = 0;
    // The context shape the per-context scratch is sized for: at load the context the model opens with (the one the
    // caller named, or the model's default) and the micro-batch the caller named, each else the planning shape above,
    // the micro-batch held to the context (unified_cache_plan_onednn_graph_scratch_shape(), the shape the oneDNN Graph
    // scratch floor is published with); at a context transaction the context's own (zone_plan_context_shape()).
    uint32_t                                   context_n_ctx            = 0;
    uint32_t                                   context_n_ubatch         = 0;
    uint32_t                     planner_n_seq_max        = 0;
    // llama.cpp-3aos: mirrors placement_kv_info::kv_unified -- see that
    // field's comment. Default false matches llama_cparams::kv_unified's
    // own default.
    bool                         planner_kv_unified       = false;
    // llama.cpp-uajm: mirrors placement_kv_info::swa_full -- see that
    // field's comment. Default false matches common's default.
    bool                         planner_swa_full         = false;
    // Mirrors placement_kv_info::type_k/type_v.
    ggml_type                                  planner_type_k           = GGML_TYPE_F16;
    ggml_type                                  planner_type_v           = GGML_TYPE_F16;
    bool                         planner_n_ctx_is_runtime = false;
    // llama.cpp-o3a0: max query-head count across all oneDNN-eligible layers,
    // split by attention window class and threaded from
    // placement_kv_info::n_head_ctx_max/n_head_swa_max, plus the SWA window
    // itself (planner_n_swa, from placement_kv_info::n_swa). Feeds
    // onednn_graph_scratch_zone_floor_bytes_swa().
    uint32_t                                   planner_n_head_ctx_max   = 0;
    uint32_t                                   planner_n_head_swa_max   = 0;
    uint32_t                                   planner_n_swa            = 0;
    // llama.cpp-rqak: max query-head count across ALL attention layers,
    // eligibility ignored, threaded from placement_kv_info::n_head_all_max.
    // This is a THIRD, distinct field from the two oneDNN-eligible-only
    // maxima above -- it feeds the non-FA batched mul_mat attention guard
    // (ggml_sycl_check_nonfa_attn_scratch(), ggml-sycl.cpp), which runs on
    // every attention layer and so cannot use planner_n_head_ctx_max/
    // planner_n_head_swa_max (both can be 0 when every layer is
    // oneDNN-ineligible).
    uint32_t                                   planner_n_head_all_max   = 0;
    // Component-wise maxima by actual device owner. Materialization consumes
    // these values later; allocation handles never belong in this plan.
    std::vector<moe_mmid_owner_workspace_plan> moe_mmid_workspaces;
    size_t                       moe_mmid_device_pool_bytes = 0;
    size_t                       moe_mmid_host_pool_bytes   = 0;
    bool                         moe_mmid_workspace_valid   = true;
    // True when XMX_TILED gate/up primaries were rewritten to PP-safe SOA
    // because the prompt path cannot consume tiled. Decode should then
    // rematerialize XMX_TILED through the phase-layout machinery.
    bool                         moe_pp_soa_promoted      = false;
    size_t                       host_zone_weight_bytes   = 0;
    size_t                       host_zone_kv_bytes       = 0;
    size_t                       host_zone_staging_bytes  = 0;
    size_t                       host_zone_scratch_bytes  = 0;
    size_t                       max_tensor_bytes         = 0;
    // Largest tensor that can be copied through a host zone: max_tensor_bytes, leaving out a gather-only tensor with at
    // least one plan entry, none on a device. The CPU reads such a table in place, so no staging, readback or fallback
    // copy of it exists to hold. A gather-only tensor with no entry stays counted.
    size_t                       max_copied_tensor_bytes  = 0;
    size_t                       max_staging_pair_bytes   = 0;
    // th32 §4.2: the ledger's stored budget when the plan was made, the host bytes the plan commits term by term (both
    // planner builders record them after populate_host_zone_sizing, and a re-plan that moves a zone term re-records
    // them through placement_plan_rerecord_host_zone_terms), and the plan's host figure. The zone terms are
    // host_planned_bytes less the lazy tables' terms below, so the zone configuration checks its pool growth against
    // host_zone_terms, never against the sum.
    size_t                                     host_budget                = 0;
    size_t                                     host_planned_bytes         = 0;
    host_zone_commit_terms                     host_zone_terms;
    // The loader_residency term inside host_zone_weight_bytes, which populate_host_zone_sizing records with it: the
    // bytes only loader_device's pool commits (placement_plan_host_zone_commit_terms_on_device).
    size_t                                     host_zone_loader_bytes = 0;
    // Recorded with it, empty when it is 0: the loader's tensors in the order the loader allocates them, each padded to
    // the loader's tensor alignment, which placement_loader_pool_footprint_for() splits into buffers as ggml-alloc
    // does.
    std::vector<size_t>                        loader_tensor_bytes;
    // th32 §3.3, §4.3 step 4: the lazy tables' residency and the block ring their STORAGE reads need. The ring is
    // sized after the residency pass over the tables that stayed STORAGE: block_ring_need = block_ring_qd x
    // block_ring_span_max, and block_ring_charge is its mapped size when the live ring the coverage pin reads is
    // smaller, 0 when it already holds the need. host_planned_bytes = host_zone_terms.total() + the tables'
    // host_resident_bytes + block_ring_charge. A refused decision leaves no table and no ring and names the reason
    // (lazy-table-ring-unpinned, lazy-table-ring-too-narrow, lazy-table-cache-below-floor, cold-set-not-implemented)
    // in lazy_refusal, with the figures in lazy_refusal_detail; the load's stage turns it into a typed rejection.
    size_t                                     block_ring_qd       = 0;
    size_t                                     block_ring_span_max = 0;
    size_t                                     block_ring_need     = 0;
    size_t                                     block_ring_charge   = 0;
    std::vector<placement_lazy_table>          lazy_tables;
    std::string                                lazy_refusal;
    std::string                                lazy_refusal_detail;

    // --- Inference memory categories (computed by populate_host_zone_sizing) ---
    // oneDNN reorder: one temp buffer reused per layer, sized to the largest
    // oneDNN-eligible tensor (see zone-sizing.hpp), not the largest in the model.
    size_t   onednn_reorder_bytes                = 0;  // Zone: SCRATCH (device VRAM)
    // CPU expert fallback act/out staging. EXPERT_STAGING HOST_COMPUTE uses
    // smart-handle scoped ownership and routes to host SCRATCH.
    size_t   moe_cpu_expert_staging_bytes        = 0;  // Zone: SCRATCH (host pinned)
    size_t   moe_host_recipe_workspace_bytes     = 0;  // Zone: SCRATCH (host pinned)

    // The immutable Q1_0/NVFP4 host recipes' distinct shapes, from the inventory. The load sets
    // moe_host_recipe_workspace_bytes to placement_moe_host_recipe_workspace_bytes_at() of these at its planning
    // micro-batch, or SIZE_MAX when that overflows. A context's runtime transaction re-sizes it at the context's
    // micro-batch and never lowers a finite figure, so in a published plan it is the largest figure the load or any
    // context of this model has asked for. The shapes stay on the plan so that the workspace can be sized by the same
    // rule at another micro-batch. Blank lines around it keep its longer type out of the size_t block's alignment
    // column.
    std::vector<moe_host_recipe_shape> moe_host_recipe_shapes;

    // The MoE batched MMVQ scratch the SCRATCH zone is sized to hold (zone_scratch_zone_plan): one operand per admitted
    // expert op, the routed slots a token, and the bound over every op at once at a micro-batch, with the micro-batch
    // it was computed at. The load computes it at the context's micro-batch (context_n_ubatch); a context's runtime
    // transaction re-sizes it at its own and never lowers it. The operands stay on the plan so that the bound can be
    // computed by the same rule at another micro-batch.
    std::vector<zone_moe_mmvq_operand> moe_mmvq_scratch_ops;

    int      moe_mmvq_scratch_n_expert_used = 0;
    size_t   moe_mmvq_scratch_bytes         = 0;  // Zone: SCRATCH (device VRAM)
    uint32_t moe_mmvq_scratch_n_ubatch      = 0;

    // Expert bias D2H copy: float bias tensors staged to host for gate computation.
    size_t   expert_bias_bytes                   = 0;  // Zone: STAGING (host pinned)
    // MoE routing: per-batch expert ID control buffer (n_expert * max_batch_tokens * sizeof(int32_t)).
    size_t   moe_routing_ids_bytes               = 0;  // Zone: HOST_CONTROL (shared-context host pinned)
    // MoE expert pointer tables: one void* per expert per EXPERT TENSOR, summed
    // over the tensors the descriptors actually name -- not MAX_EXPERTS per
    // layer. Derived from base_context_control_layout.tables_bytes below, which
    // is the single place that geometry is computed.
    size_t   moe_expert_ptrs_bytes               = 0;  // Zone: RUNTIME (device VRAM)
    // base_context_control_layout.total_bytes when that layout is valid (see the
    // declaration below the size_t run): the whole per-context CONTROL pool,
    // which the RUNTIME zone must hold. 0 for a dense model or when the layout
    // could not be computed.
    size_t   moe_control_pool_bytes              = 0;  // Zone: RUNTIME (device VRAM)
    // Combined VRAM RUNTIME reservation for MoE device routing buffers (expert_ptrs only;
    // routing IDs are HOST_CONTROL and are accounted in host pinned planning).
    // 0 when model has no MoE layers.
    size_t   moe_vram_runtime_bytes              = 0;  // Zone: RUNTIME (device VRAM)
    // DMA staging pool: device-resident double-buffer for host→device weight streaming.
    // Sized as k_dma_pipeline_depth (2 buffers) x the largest DMA-streamed tensor
    // (see zone-sizing.hpp). 0 when streaming disabled.
    // NOTE: "0 when streaming disabled" is intended, not actual — the assignment is
    // unconditional. See the NOTE in populate_host_zone_sizing and llama.cpp-iaqm.
    size_t   dma_staging_pool_bytes              = 0;  // Zone: RUNTIME (device VRAM)
    // oneDNN scratchpad: workspace for matmul weight reorder (weights) + activation buffer.
    // Sized as 2 x the largest oneDNN-eligible tensor (see zone-sizing.hpp).
    // Must fit within the ONEDNN zone (default 256 MB).
    size_t   onednn_scratchpad_bytes             = 0;  // Zone: ONEDNN (device VRAM)
    // PP pipeline scratch: double-buffered FP16 weight staging for prompt-processing
    // dequant prefetch. Computed from the largest quantized weight tensor as
    // 2 x (n_elements * sizeof(fp16)). Lives in the RUNTIME zone.
    size_t   pp_pipeline_scratch_bytes           = 0;  // Zone: RUNTIME (device VRAM)
    // PP MoE oneDNN scratch ring for the MXFP4 SOA prompt path. The current
    // prompt path serializes slot use, so the default plan budgets one reusable
    // slot; future pipelining must raise this only when it actually overlaps use.
    size_t   pp_moe_onednn_weight_slot_bytes     = 0;  // Zone: RUNTIME (device VRAM)
    size_t   pp_moe_onednn_activation_slot_bytes = 0;  // Zone: RUNTIME (device VRAM)
    size_t   pp_moe_onednn_output_slot_bytes     = 0;  // Zone: RUNTIME (device VRAM)
    size_t   pp_moe_onednn_scratch_bytes         = 0;  // Zone: RUNTIME (device VRAM)
    uint32_t pp_moe_onednn_ring_depth            = 0;
    // CPU quantization temp buffers: pre-allocated by T1 cpu_dispatch_buffers.
    size_t   cpu_quant_buffer_bytes              = 0;  // Zone: HOST (system heap)
    // Graph metadata: layer classification vectors and MoE routing tables.
    size_t   graph_metadata_bytes                = 0;  // Zone: HOST (system heap)

    // --- Tensor Parallelism buffer estimates (0 when TP is disabled) ---
    // Per-layer FFN compute buffers on secondary TP devices (device VRAM).
    // Sized from n_embd / n_ff heuristics derived from FFN tensor inventory.
    size_t tp_ffn_buffer_bytes     = 0;  // Zone: RUNTIME (device VRAM, per secondary device)
    // Per-layer attention compute buffers on secondary TP devices (device VRAM).
    size_t tp_attn_buffer_bytes    = 0;  // Zone: RUNTIME (device VRAM, per secondary device)
    // Host staging for TP input copies (D2H of activations before H2D to secondary device).
    size_t tp_staging_buffer_bytes = 0;  // Zone: STAGING (host pinned)
    // Combined VRAM RUNTIME estimate for all TP compute buffers (tp_ffn + tp_attn).
    // Folded into host_zone_scratch_bytes for zone budgeting; also available to
    // secondary-device planners as a sizing reference. 0 when TP is disabled.
    size_t tp_vram_runtime_bytes   = 0;  // Zone: RUNTIME (device VRAM)

    // Exact CONTROL pool geometry for this plan: the expert pointer tables plus
    // the routing ids, compaction table and missing-expert counter, at their
    // real offsets. `valid == false` means the geometry could not be computed
    // and the coarse fallback is in force for moe_expert_ptrs_bytes; see
    // populate_host_zone_sizing. Declared outside the size_t block above so its
    // longer type does not widen that block's alignment column.
    moe_context_control_layout base_context_control_layout;

    // Per-device VRAM usage (multi-device only, indexed by position in devices vector)
    std::vector<int>    devices;                  // Device IDs participating in this plan
    std::vector<size_t> per_device_vram;          // VRAM bytes used per device
    std::vector<size_t> per_device_vram_budgets;       // Immutable original budgets, same indexing
    std::vector<size_t> per_device_non_kv_mmid_vram;   // Final weights + other runtime charges

    // --- Multi-device runtime query maps (populated by compute_multi_device_plan) ---

    // device_layers[device_id] = {layer_start, layer_end} (inclusive range).
    // Dense layers in [start, end] are owned by this device.
    struct layer_range {
        int start = -1;
        int end   = -1;
    };

    // Contiguous transformer-layer block selected by the planner.  This is the
    // contract the multi-device executor consumes: complete layer ranges, their
    // dense/KV owner, and the MoE residency footprint that may require routed
    // expert dispatch inside the block.  `kv_device == -2` means the block has
    // mixed KV ownership.
    struct layer_block {
        int         start_layer             = -1;
        int         end_layer               = -1;
        int         execution_device        = -1;
        int         dense_device            = -1;
        int         kv_device               = -1;
        size_t      dense_weight_bytes      = 0;
        size_t      dense_vram_charge_bytes = 0;
        size_t      kv_bytes                = 0;
        size_t      moe_device_weight_bytes = 0;
        size_t      moe_host_weight_bytes   = 0;
        double      dense_score             = 0.0;
        bool        dense_on_fastest_device = false;
        std::string dense_policy_reason;

        // Estimated activation transfer required at contiguous layer-block
        // boundaries.  The executor still owns the actual smart-handle staging
        // allocations; these fields are planner cost/telemetry inputs.
        int      previous_execution_device      = -1;
        int      next_execution_device          = -1;
        size_t   boundary_from_prev_bytes       = 0;
        size_t   boundary_to_next_bytes         = 0;
        double   boundary_from_prev_est_us      = 0.0;
        double   boundary_to_next_est_us        = 0.0;
        bool     boundary_from_prev_direct      = false;
        bool     boundary_to_next_direct        = false;
        uint32_t boundary_batch_tokens          = 0;
        int64_t  boundary_activation_hidden_dim = 0;
    };

    std::unordered_map<int, layer_range> device_layers;
    std::vector<layer_block>             layer_blocks;
    std::vector<layer_block>             candidate_layer_blocks;
    std::string                          candidate_layer_blocks_reason;
    int                                  fastest_dense_device = -1;
    double                               fastest_dense_score  = 0.0;

    // kv_device[slot] = device_id (-1 = host tier) of each KV cache slot. A slot's KV lives on the device of the weight
    // layer that executes it (layer_phys), so a looped model's later slots go where their layer's weights are.
    std::unordered_map<int, int> kv_device;

    // kv_device as the load-time planner left it, captured by the first
    // runtime-context transaction. Every KV-shape change re-decides residency
    // from here, so a context that demoted KV at a large n_ctx does not leave
    // a later, smaller context on the host tier.
    std::unordered_map<int, int> load_kv_device;
    bool                         load_kv_device_valid = false;

    // layer_device[layer_id] = device_id (-1 = host/CPU) for the dense
    // execution unit of the layer. This is the authoritative placement for the
    // layer's shared dense weights; MoE experts remain separately placeable.
    std::unordered_map<int, int> layer_device;

    int get_kv_device(int slot) const {
        auto it = kv_device.find(slot);
        return it == kv_device.end() ? -1 : it->second;
    }

    int get_layer_device(int layer_id) const {
        auto it = layer_device.find(layer_id);
        return it == layer_device.end() ? -1 : it->second;
    }

    // Weight layer `layer_id`'s KV: kv_size_for_layer() summed over the slots it executes.
    size_t kv_size_for_phys_layer(int layer_id) const {
        size_t bytes = 0;
        for (const int slot : kv_slots_of_layers(layer_phys, layer_id, layer_id)) {
            bytes += kv_size_for_layer(static_cast<uint32_t>(slot));
        }
        return bytes;
    }

    // The KV owner of weight layers [start_layer, end_layer] (-2 = mixed, -1 = none): the owners of every slot those
    // layers execute, from the same per-slot KV bytes every other consumer sizes from. A slot with no KV does not vote.
    int layer_range_kv_device(int start_layer, int end_layer) const {
        std::vector<int>    owners;
        std::vector<size_t> bytes;
        for (const int slot : kv_slots_of_layers(layer_phys, start_layer, end_layer)) {
            owners.push_back(get_kv_device(slot));
            bytes.push_back(kv_size_for_layer(static_cast<uint32_t>(slot)));
        }
        return layer_block_kv_device(owners, bytes, 0, static_cast<int>(owners.size()) - 1);
    }

    // Sum of KV bytes placed on `device` -- the KV the runtime-context
    // transaction admitted there. Pairs with unified_cache_kv_vram_available().
    size_t device_kv_vram_bytes(int device) const {
        size_t total = 0;
        for (const auto & [layer, owner] : kv_device) {
            if (owner == device && layer >= 0) {
                total += kv_size_for_layer(static_cast<uint32_t>(layer));
            }
        }
        return total;
    }

    // Re-derive every block's KV owner after kv_device changed, so a block
    // whose KV was partly demoted reads as mixed and the block executor,
    // which requires kv_device == execution_device, declines it.
    void refresh_layer_block_kv_devices() {
        for (layer_block & block : layer_blocks) {
            block.kv_device = layer_range_kv_device(block.start_layer, block.end_layer);
        }
        for (layer_block & block : candidate_layer_blocks) {
            block.kv_device = layer_range_kv_device(block.start_layer, block.end_layer);
        }
    }

    // True when kv_size_for_layer(layer_id) answers from the per-layer truth
    // (kind + width) rather than the legacy uniform split. Mirrors
    // placement_kv_info::has_per_layer_kv_truth(); consumers that must know
    // WHICH answer they are getting (kv_tier_manager::configure_from_plan(),
    // llama.cpp-7yv9) ask this instead of re-deriving the predicate.
    bool has_per_layer_kv_truth(uint32_t layer_id) const {
        return layer_id < layer_kind.size() && layer_id < layer_k_width.size() && layer_id < layer_v_width.size();
    }

    // The argument is a KV cache slot; a weight layer's total over its slots is kv_size_for_phys_layer().
    size_t kv_size_for_layer(uint32_t slot) const {
        // llama.cpp-3aos: prefer the per-layer truth (kind + width) copied
        // in from placement_kv_info at plan-build time -- see
        // kv_layer_bytes_for_kind() for why the uniform split below is
        // wrong for a heterogeneous model. planner_n_ctx/planner_n_swa/
        // planner_n_ubatch/planner_n_seq_max/planner_kv_unified/
        // planner_swa_full are this plan's own runtime shape (kept current
        // by update_runtime_kv_sizes() and the transaction body that sets
        // the last three), so this stays correct across a runtime context
        // update without re-deriving anything from kv_info.
        if (has_per_layer_kv_truth(slot)) {
            return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], planner_n_ctx,
                                           planner_n_swa, planner_n_ubatch, planner_n_seq_max, planner_kv_unified,
                                           planner_swa_full, planner_type_k, planner_type_v) +
                   kv_idx_size_for_layer(slot);
        }
        if (kv_shape_slot_count(layer_kind, layer_k_width, layer_v_width) != 0) {
            return 0;
        }
        // Fallback: legacy uniform-per-class split (no per-layer truth populated).
        if (kv_per_swa_layer > 0 && slot < swa_layer_mask.size() && swa_layer_mask[slot]) {
            return kv_per_swa_layer;
        }
        return kv_per_layer;
    }

    // The slot's indexer keys (llama.cpp-8ecj): part of kv_size_for_layer(), the slot's KV every budget charges;
    // kv_tier_manager::configure_from_plan() sizes the indexer buffer from it alone.
    size_t kv_idx_size_for_layer(uint32_t slot) const {
        const uint32_t width = slot < layer_idx_k_width.size() ? layer_idx_k_width[slot] : 0;
        if (width == 0 || !has_per_layer_kv_truth(slot)) {
            return 0;
        }
        return kv_layer_bytes_for_kind(layer_kind[slot], width, 0, planner_n_ctx, planner_n_swa, planner_n_ubatch,
                                       planner_n_seq_max, planner_kv_unified, planner_swa_full);
    }

    // The slot's K/V buffer alone: its KV without the indexer keys, which llama allocates in a buffer of their own.
    size_t kv_main_size_for_layer(uint32_t slot) const { return kv_size_for_layer(slot) - kv_idx_size_for_layer(slot); }

    // What a layer asks of the tier that holds its KV, read by both runtime demotion sites so the printed host-KV
    // figure counts what the load pins. kv_size_for_layer() already charges the indexer keys cached beside the K/V
    // (kv_idx_size_for_layer(), from the per-layer width), so the demand is that one figure: a second sum here would
    // count the indexer twice.
    size_t kv_demand_for_layer(uint32_t slot) const { return kv_size_for_layer(slot); }

    // The early inventory can include weights past the last slot, and the late one can omit host layers.
    // Neither placement map defines the slot count when the model supplied it (llama.cpp-e2cg).
    size_t kv_layer_count() const {
        if (const size_t slots = kv_shape_slot_count(layer_kind, layer_k_width, layer_v_width)) {
            return slots;
        }
        size_t n = swa_layer_mask.size();
        for (const auto & [layer_id, _] : kv_device) {
            if (layer_id >= 0) {
                n = std::max(n, static_cast<size_t>(layer_id) + 1);
            }
        }
        for (const auto & [layer_id, _] : layer_device) {
            if (layer_id >= 0) {
                n = std::max(n, static_cast<size_t>(layer_id) + 1);
            }
        }
        return n;
    }

    // Whether a host-planned weight of this backing is charged to weight_host_bytes, and so holds a block in the host
    // WEIGHT zone. The charge helpers below and placement_plan_host_weight_zone_terms() all ask this one rule, so the
    // zone's walk and its running total cannot disagree on which entries they count.
    static constexpr bool host_backing_sizes_weight_zone(placement_host_backing backing) noexcept {
        switch (backing) {
            case placement_host_backing::PINNED:
            case placement_host_backing::HOST_CPU:
                return true;
            case placement_host_backing::FILE_MAPPED:
            case placement_host_backing::CPU_OWNED:
                return false;
        }
        return false;
    }

    // Adds a host-planned weight's bytes to its backing's term. FILE_MAPPED bytes stay out of host_bytes unless the
    // load locks the mapping (design 5efe §4.5): until then the page cache is not ours.
    void charge_host_weight(placement_host_backing backing, size_t bytes) noexcept {
        if (host_backing_sizes_weight_zone(backing)) {
            weight_host_bytes += bytes;
        } else if (backing == placement_host_backing::FILE_MAPPED) {
            host_mapped_bytes += bytes;
            if (!host_mapped_locked) {
                return;
            }
        } else {  // CPU_OWNED
            // Overcharged on a mapping load, and deferred: libllama keeps use_mmap there, so a CPU_OWNED weight that
            // ggml-cpu cannot repack lands in a from-host-ptr CPU buffer over the loader's mapping, while this charges
            // it as anonymous memory. Planning such a weight FILE_MAPPED, or clearing use_mmap for it, needs a
            // libllama change (design 5efe §4.3-4.4: in sycl-mmap-host-tier.md §4.4 "Which weights stay mapped, and
            // the planner's split", the CPU_OWNED row of the weights table and the host_cpu_owned_bytes plan term).
            host_cpu_owned_bytes += bytes;
        }
        host_bytes += bytes;
    }

    // The inverse of charge_host_weight, saturating at 0 per term.
    void uncharge_host_weight(placement_host_backing backing, size_t bytes) noexcept {
        if (host_backing_sizes_weight_zone(backing)) {
            saturating_sub(weight_host_bytes, bytes);
        } else if (backing == placement_host_backing::FILE_MAPPED) {
            saturating_sub(host_mapped_bytes, bytes);
            if (!host_mapped_locked) {
                return;
            }
        } else {  // CPU_OWNED
            saturating_sub(host_cpu_owned_bytes, bytes);
        }
        saturating_sub(host_bytes, bytes);
    }

    // Charges a host-planned group, each entry by its own backing, on one size basis; an out-of-range index is
    // skipped. host_bytes takes host_bytes_figure for the group's charged share instead of the per-entry sum, because
    // some sites charge a rounded figure; a group that mixes backings takes that figure pro rata, and a group whose
    // entries charge no bytes takes none of it.
    void charge_host_weight_entries(const std::vector<size_t> & indices,
                                    placement_size_basis        basis,
                                    size_t                      host_bytes_figure) {
        const size_t host_bytes_before = host_bytes;
        size_t       group_bytes       = 0;
        for (size_t idx : indices) {
            if (idx >= entries.size()) {
                continue;
            }
            const placement_entry & e     = std::as_const(entries)[idx];  // a read: no chunk is unshared
            const size_t            bytes = basis == placement_size_basis::SRC ? e.src_size : e.dst_size;
            charge_host_weight(e.host_backing, bytes);
            group_bytes += bytes;
        }
        const size_t charged_bytes = host_bytes - host_bytes_before;
        size_t       figure_share  = 0;
        if (charged_bytes != 0) {
            figure_share =
                charged_bytes == group_bytes ?
                    host_bytes_figure :
                    static_cast<size_t>(static_cast<long double>(host_bytes_figure) * charged_bytes / group_bytes);
        }
        host_bytes = host_bytes_before + figure_share;
    }

    // "Placed on host" (what the tiering verdict reads) and "charged" (what the ledger reads), design 5efe §4.4.
    size_t placed_host_weight_bytes() const noexcept {
        return weight_host_bytes + host_cpu_owned_bytes + host_mapped_bytes;
    }

    size_t charged_host_weight_bytes() const noexcept {
        return weight_host_bytes + host_cpu_owned_bytes + locked_mapped_weight_bytes();
    }

    // The mapped host weights' bytes the load locks, and so charges (design 5efe §4.5); 0 while the mapping is only
    // page cache.
    size_t locked_mapped_weight_bytes() const noexcept { return host_mapped_locked ? host_mapped_bytes : 0; }

    // Whether any entry is PINNED-backed: a host weight held in pinned memory, or a device weight whose staging source
    // is (design 5efe §4.4). The DMA staging pool exists to stream such a weight; a FILE_MAPPED source refuses
    // streaming (§5.3), so a plan with no PINNED backing sizes no pool. The census reads the backings the planner
    // derived from the load's fact, so a load that maps nothing (-lm none) keeps every entry PINNED and its pool.
    bool has_pinned_backing() const noexcept {
        for (const placement_entry & e : entries) {
            if (e.host_backing == placement_host_backing::PINNED) {
                return true;
            }
        }
        return false;
    }

    // Re-derives the staging sources from the entries instead of accumulating them, so no placement move can leave
    // the term stale: the file bytes of every device-planned FILE_MAPPED entry.
    void recount_host_mapped_source_bytes() noexcept {
        size_t bytes = 0;
        // Through a const view: a non-const iteration would clone every chunk a copy shares, and this is noexcept.
        for (const placement_entry & e : std::as_const(entries)) {
            if (e.on_device && e.host_backing == placement_host_backing::FILE_MAPPED) {
                bytes += e.src_size;
            }
        }
        host_mapped_source_bytes = bytes;
    }

    void refresh_kv_byte_totals() {
        kv_vram_bytes = 0;
        kv_host_bytes = 0;

        const size_t n_layers = kv_layer_count();
        for (uint32_t l = 0; l < n_layers; ++l) {
            const size_t kv_bytes = kv_size_for_layer(l);
            if (kv_bytes == 0) {
                continue;
            }
            if (get_kv_device(static_cast<int>(l)) >= 0) {
                kv_vram_bytes += kv_bytes;
            } else {
                kv_host_bytes += kv_bytes;
            }
        }

        // The KV of this shape replaces the room the load plan held for the context it expected.
        kv_context_reserve_bytes = 0;
        vram_bytes               = weight_vram_bytes + kv_vram_bytes;
        // Mapped weights are placed on host but not charged: the page cache is not ours until it is locked.
        host_bytes = weight_host_bytes + host_cpu_owned_bytes + kv_host_bytes + locked_mapped_weight_bytes();
        // The window ring's room is not KV: it stays held, since the ring is reserved again at every prompt. The decode
        // room's slots stay allocated whatever the context's shape.
        vram_bytes += moe_stream_ring_reserve_bytes;
        vram_bytes += decode_room.bytes;
        // Host-tier KV is not in the pinned KV zone (Inkling Task 31a): SYCL_KV_Host allocates it on HOST_CPU, which
        // the host ledger charges when the buffer is allocated, so kv_host_bytes and host_bytes carry it, like
        // host_cpu_owned_bytes, and host_zone_kv_bytes (the load's floor, placement_plan_host_zone_kv_size()) and the
        // plan's zone terms stay as recorded. The runtime-context transaction plans this room against the ledger
        // (Inkling Task 31b).
    }

    bool rebuild_runtime_per_device_vram() noexcept {
        if (!multi_device) return true;
        try {
            std::vector<std::pair<int, size_t>> kv_charges;
            kv_charges.reserve(kv_layer_count());
            for (uint32_t layer = 0; layer < kv_layer_count(); ++layer) {
                const int owner = get_kv_device(static_cast<int>(layer));
                if (owner >= 0) kv_charges.emplace_back(owner, kv_size_for_layer(layer));
            }
            return moe_mmid_rebuild_per_device_usage(per_device_non_kv_mmid_vram, kv_charges, {}, devices,
                                                      per_device_vram_budgets, &per_device_vram);
        } catch (...) {
            return false;
        }
    }

    void update_runtime_kv_sizes(uint32_t n_ctx, size_t full_kv_per_layer, size_t swa_kv_per_layer) {
        planner_n_ctx            = n_ctx;
        planner_n_ctx_is_runtime = true;
        kv_per_layer             = full_kv_per_layer;
        kv_per_swa_layer         = swa_kv_per_layer;
        refresh_kv_byte_totals();
    }

    // Non-copying view of one expert's planned entry, or nullptr when the
    // semantic index has none. Per-op callers use this (llama.cpp-5tdy):
    // lookup_expert_placement() below returns a copy, std::string and
    // std::vector included, and is kept for planner and diagnostic paths.
    const placement_entry * find_expert_entry(int layer_id, int expert_id, expert_tensor_role role) const {
        auto it = plan_index().expert_placement.find(expert_placement_key{ layer_id, expert_id, role });
        return it == plan_index().expert_placement.end() ? nullptr : &entries[it->second];
    }

    // Parses the tensor name on every call: a caller asking about several
    // experts of one tensor parses once and uses the 3-arg overload.
    const placement_entry * find_expert_entry(const char * tensor_name, int expert_id) const {
        return find_expert_entry(expert_layer_from_tensor_name(tensor_name), expert_id,
                                 expert_tensor_role_from_tensor_name(tensor_name));
    }

    expert_placement_result lookup_expert_placement(int layer_id, int expert_id, expert_tensor_role role) const {
        expert_placement_result result;
        result.layer_id  = layer_id;
        result.expert_id = expert_id;
        result.role      = role;

        const placement_entry * found = find_expert_entry(layer_id, expert_id, role);
        if (!found) {
            return result;
        }

        const auto & e           = *found;
        result.status            = expert_placement_status::FOUND;
        result.tensor_name       = e.name;
        result.on_device         = e.on_device;
        result.target_device     = e.target_device;
        result.src_size          = e.src_size;
        result.host_backing      = e.host_backing;
        result.dst_size          = e.dst_size;
        result.vram_charge_size  = e.vram_charge_size;
        result.layout            = e.layout;
        result.alternate_layouts = e.alternate_layouts;
        result.priority          = e.priority;
        return result;
    }

    expert_placement_result lookup_expert_placement(const std::string & tensor_name, int expert_id) const {
        const int                layer_id = expert_layer_from_tensor_name(tensor_name.c_str());
        const expert_tensor_role role     = expert_tensor_role_from_tensor_name(tensor_name.c_str());
        return lookup_expert_placement(layer_id, expert_id, role);
    }

    // Takes now the entry-chunk clone that update_expert_placement and set_expert_host_backing would take for this
    // expert, so their entry writes allocate nothing. A copy shares its source's chunks, and the expert move
    // transaction must flip every triplet the cache has moved, whatever followed: it calls this for each member before
    // the first move. update_expert_placement can still allocate in one place, its residency count's first pair for a
    // device a group had no device-resident expert on (expert_residency_group::count_residency): at most one small
    // append per group and device, which the transaction accepts (see its unshare loop). False when the plan has no
    // such entry.
    bool unshare_expert_entry(int layer_id, int expert_id, expert_tensor_role role) {
        auto it = plan_index().expert_placement.find(expert_placement_key{ layer_id, expert_id, role });
        if (it == plan_index().expert_placement.end()) {
            return false;
        }
        entries.unshare_at(it->second);
        return true;
    }

    bool update_expert_placement(int layer_id, int expert_id, expert_tensor_role role, bool on_device, int target) {
        const expert_placement_key key{ layer_id, expert_id, role };
        auto                       it = plan_index().expert_placement.find(key);
        if (it == plan_index().expert_placement.end()) {
            return false;
        }

        placement_entry & e = entries[it->second];
        if (e.on_device == on_device && e.target_device == target) {
            return true;
        }

        const size_t charge = e.vram_charge_size != 0 ? e.vram_charge_size : placement_vram_charge_bytes(e.dst_size);
        // A FILE_MAPPED entry's file bytes are a staging source exactly while it is device-planned. Only e changes
        // here, so moving its src_size in or out keeps host_mapped_source_bytes equal to a recount in O(1); the
        // expert loan/refill transaction calls this per move. The builders' recount before the Totals stays the
        // authority.
        const bool   mapped = e.host_backing == placement_host_backing::FILE_MAPPED;

        // The host terms take src_size, the file bytes the host executes, the same basis the MoE host group charges
        // the same entries on; the VRAM terms take the materialized layout through charge.
        if (e.on_device && !on_device) {
            saturating_sub(weight_vram_bytes, charge);
            saturating_sub(vram_bytes, charge + e.kv_size);
            charge_host_weight(e.host_backing, e.src_size);
            host_bytes += e.kv_size;
            if (mapped) {
                saturating_sub(host_mapped_source_bytes, e.src_size);
            }
        } else if (!e.on_device && on_device) {
            uncharge_host_weight(e.host_backing, e.src_size);
            saturating_sub(host_bytes, e.kv_size);
            weight_vram_bytes += charge;
            vram_bytes += charge + e.kv_size;
            if (mapped) {
                host_mapped_source_bytes += e.src_size;
            }
        }

        auto group_it = expert_groups_.find(expert_residency_group_key(layer_id, role));
        if (group_it != expert_groups_.end()) {
            group_it->second.count_residency(e.on_device, e.target_device, -1);
            group_it->second.count_residency(on_device, target, 1);
        }
        if (expert_fallback_entries_.count(it->second) != 0) {
            auto fallback_it = expert_fallback_groups_.find(e.name);
            if (fallback_it != expert_fallback_groups_.end()) {
                fallback_it->second.count_residency(e.on_device, e.target_device, -1);
                fallback_it->second.count_residency(on_device, target, 1);
            }
        }

        e.on_device     = on_device;
        e.target_device = target;
        return true;
    }

    // Says whose memory an expert's host bytes live in now, and moves its file bytes between the backings' terms so
    // each term stays equal to a recount in O(1). The loan transaction calls it beside update_expert_placement: a lent
    // expert's host copy is a pinned block the transaction minted, whatever backed the entry while it was on the
    // device, and a re-admitted one is staged from the load's own source again.
    bool set_expert_host_backing(int layer_id, int expert_id, expert_tensor_role role, placement_host_backing backing) {
        const expert_placement_key key{ layer_id, expert_id, role };
        auto                       it = plan_index().expert_placement.find(key);
        if (it == plan_index().expert_placement.end()) {
            return false;
        }

        placement_entry & e = entries[it->second];
        if (e.host_backing == backing) {
            return true;
        }
        if (e.on_device) {
            // A device-planned entry is charged to no host term. Its file bytes count as a mapped staging source
            // exactly while its backing is FILE_MAPPED.
            if (e.host_backing == placement_host_backing::FILE_MAPPED) {
                saturating_sub(host_mapped_source_bytes, e.src_size);
            }
            if (backing == placement_host_backing::FILE_MAPPED) {
                host_mapped_source_bytes += e.src_size;
            }
        } else {
            uncharge_host_weight(e.host_backing, e.src_size);
            charge_host_weight(backing, e.src_size);
        }
        e.host_backing = backing;
        return true;
    }

    bool demote_expert_placement_to_host(const std::string & tensor_name, int expert_id) {
        const int                layer_id = expert_layer_from_tensor_name(tensor_name.c_str());
        const expert_tensor_role role     = expert_tensor_role_from_tensor_name(tensor_name.c_str());
        return update_expert_placement(layer_id, expert_id, role, false, -1);
    }

    expert_placement_summary summarize_expert_placements(int expected_layers = -1, int expected_experts = -1) const {
        expert_placement_summary summary;
        summary.planned      = plan_index().expert_placement.size();
        summary.duplicates   = plan_index().duplicates;
        summary.unclassified = plan_index().unclassified;
        for (const auto & e : entries) {
            if (e.expert_id < 0) {
                continue;
            }
            const size_t role_idx = static_cast<size_t>(e.expert_role);
            if (role_idx < summary.role_counts.size()) {
                summary.role_counts[role_idx]++;
            }
            auto target_it = summary.target_counts.find(e.target_device);
            if (target_it == summary.target_counts.end()) {
                summary.target_counts.emplace(e.target_device, 1);
            } else {
                target_it->second++;
            }
        }

        if (expected_layers > 0 && expected_experts > 0) {
            // Roles per layer is NOT always 3.  A split-trio arch has
            // gate+up+down; a fused arch (ffn_gate_up_exps) has gate_up+down,
            // i.e. 2.  Hardcoding 3 reported a spurious `missing` count of
            // layers*experts for every fused arch, so derive it from the roles
            // actually observed and fall back to 3 only when nothing is
            // classified yet.
            //
            // The CHUNK_* roles are deliberately NOT counted here.  They exist
            // only alongside the plain trio (grovemoe), and their expert count
            // is n_expert / n_group_experts, not the `expected_experts` this
            // formula multiplies by -- so counting them would inflate
            // `expected` by a whole layer's worth of experts and report a
            // spurious `missing`.  Leaving them out makes `planned` exceed
            // `expected` instead, which saturates `missing` to 0.
            size_t roles_per_layer = 0;
            for (expert_tensor_role role : { expert_tensor_role::GATE, expert_tensor_role::UP, expert_tensor_role::DOWN,
                                             expert_tensor_role::GATE_UP }) {
                if (summary.role_counts[static_cast<size_t>(role)] > 0) {
                    roles_per_layer++;
                }
            }
            if (roles_per_layer == 0) {
                roles_per_layer = 3;
            }
            summary.expected =
                static_cast<size_t>(expected_layers) * static_cast<size_t>(expected_experts) * roles_per_layer;
        } else {
            summary.expected = summary.planned + summary.unclassified + summary.duplicates;
        }
        summary.missing = summary.expected > summary.planned ? summary.expected - summary.planned : 0;
        return summary;
    }

    // Quick lookup: is this tensor on any device?
    // Returns true if tensor with given name is planned for VRAM (any GPU).
    // For dense weights (expert_id == -1) only; MoE expert entries are not
    // indexed by name alone — use expert_on_device() for per-expert queries.
    bool is_on_device(const std::string & name) const {
        auto it = plan_index().name.find(name);
        return it != plan_index().name.end() && entries[it->second].on_device;
    }

    bool has_dense_entry(const std::string & name) const {
        return plan_index().name.find(name) != plan_index().name.end();
    }

    // The dense-weight entry for `name`, or nullptr. Same name index as has_dense_entry.
    const placement_entry * find_dense_entry(const std::string & name) const {
        auto it = plan_index().name.find(name);
        return it != plan_index().name.end() ? &entries[it->second] : nullptr;
    }

    // Multi-device query: is this tensor on a specific device?
    // Returns true if the tensor is assigned to device_id.
    bool is_on_device(const std::string & name, int dev_id) const {
        auto it = plan_index().name.find(name);
        if (it == plan_index().name.end()) {
            return false;
        }
        const auto & e = entries[it->second];
        return e.on_device && e.target_device == dev_id;
    }

    // Get the target device for a tensor (-1 if host or not found).
    int get_target_device(const std::string & name) const {
        auto it = plan_index().name.find(name);
        if (it == plan_index().name.end()) {
            return -1;
        }
        return entries[it->second].target_device;
    }

    bool dense_alternate_on_device(const std::string &          name,
                                   int                          dev_id,
                                   placement_alternate_layout * out = nullptr) const {
        auto it = plan_index().name.find(name);
        if (it == plan_index().name.end()) {
            return false;
        }
        const placement_entry & e = entries[it->second];
        if (e.expert_id >= 0 || dev_id < 0) {
            return false;
        }
        for (const placement_alternate_layout & alt : e.alternate_layouts) {
            const int alt_target = alt.target_device >= 0 ? alt.target_device : e.target_device;
            if (alt_target == dev_id) {
                if (out != nullptr) {
                    *out = alt;
                }
                return true;
            }
        }
        return false;
    }

    // VRAM the plan's dense extra copies take on `dev_id` (-1: every device).
    // Not part of weight_vram_bytes or vram_bytes: an extra copy is optional
    // and yields to runtime KV (unified_cache::yield_optional_layouts_begin()), so it
    // is accounted for on its own rather than as weight the plan must keep.
    size_t optional_layout_vram_bytes(int dev_id) const {
        size_t bytes = 0;
        for (const placement_entry & e : entries) {
            if (e.expert_id >= 0 || !e.on_device || (dev_id >= 0 && e.target_device != dev_id)) {
                continue;
            }
            for (const placement_alternate_layout & extra : e.extra_layouts) {
                bytes += extra.vram_charge_size;
            }
        }
        return bytes;
    }

    // Did the plan promise a dense extra (same-device, additional) copy in `layout`?
    bool dense_extra_layout_on_device(const std::string & name, int dev_id, ggml_layout_mode layout) const {
        auto it = plan_index().name.find(name);
        if (it == plan_index().name.end()) {
            return false;
        }
        const placement_entry & e = entries[it->second];
        if (e.expert_id >= 0 || !e.on_device || e.target_device != dev_id) {
            return false;
        }
        for (const placement_alternate_layout & extra : e.extra_layouts) {
            if (extra.layout == layout) {
                return true;
            }
        }
        return false;
    }

    // MoE expert query: is a specific expert of a tensor planned for VRAM?
    // tensor_name: the composite MoE tensor name (e.g. "blk.0.ffn_down_exps")
    // expert_id: individual expert index (0..n_experts-1)
    // device_id: if >= 0, checks assignment to a specific device; -1 checks any device
    bool expert_on_device(const char * tensor_name, int expert_id, int device_id = -1) const {
        const placement_entry * e = find_expert_entry(tensor_name, expert_id);
        if (!e) {
            // Missing/unclassified entries are explicit host/miss, never implicit device.
            e = find_fallback_expert_entry(tensor_name, expert_id);
        }
        return e && e->on_device && (device_id < 0 || e->target_device == device_id);
    }

    bool expert_on_device(const std::string & tensor_name, int expert_id, int device_id = -1) const {
        return expert_on_device(tensor_name.c_str(), expert_id, device_id);
    }

    // Counts over experts [0, n_experts) of one (layer, role), semantic index
    // only. O(1) when the range covers the group (n_experts >= the group's
    // expert span, which holds whenever n_experts is the tensor's expert count).
    expert_residency_counts count_planned_experts(int                layer_id,
                                                  expert_tensor_role role,
                                                  int64_t            n_experts,
                                                  int                device_id) const {
        expert_residency_counts        counts;
        const expert_residency_group * group = find_expert_group(layer_id, role);
        if (!group || n_experts <= 0) {
            return counts;
        }
        if (n_experts >= group->expert_span) {
            counts.found     = group->n_entries;
            counts.host      = group->n_host;
            counts.on_device = group->n_on_device();
            counts.on_target = group->n_on_target(device_id);
            return counts;
        }
        // A prefix of the group: walk it through the non-copying view.
        for (int64_t e = 0; e < n_experts; ++e) {
            const placement_entry * p = find_expert_entry(layer_id, static_cast<int>(e), role);
            if (!p) {
                continue;
            }
            counts.found++;
            if (!p->on_device) {
                counts.host++;
                continue;
            }
            counts.on_device++;
            if (p->target_device == device_id) {
                counts.on_target++;
            }
        }
        return counts;
    }

    expert_residency_counts count_planned_experts(const char * tensor_name, int64_t n_experts, int device_id) const {
        return count_planned_experts(expert_layer_from_tensor_name(tensor_name),
                                     expert_tensor_role_from_tensor_name(tensor_name), n_experts, device_id);
    }

    // True when every expert in [0, n_experts) has a semantic entry planned on
    // device_id. Same answer as looping lookup_expert_placement(tensor_name, e)
    // and requiring found && on_device && target_device == device_id.
    bool all_experts_on_device(const char * tensor_name, int64_t n_experts, int device_id) const {
        if (n_experts <= 0) {
            return true;
        }
        const expert_residency_counts counts =
            count_planned_experts(expert_layer_from_tensor_name(tensor_name),
                                  expert_tensor_role_from_tensor_name(tensor_name), n_experts, device_id);
        return counts.on_target == n_experts;
    }

    // How many experts in [0, n_experts) expert_on_device(tensor_name, e, device_id) holds for.
    int64_t count_experts_on_device(const char * tensor_name, int64_t n_experts, int device_id = -1) const {
        const int                     layer_id = expert_layer_from_tensor_name(tensor_name);
        const expert_tensor_role      role     = expert_tensor_role_from_tensor_name(tensor_name);
        const expert_residency_counts counts   = count_planned_experts(layer_id, role, n_experts, device_id);
        return (device_id >= 0 ? counts.on_target : counts.on_device) +
               count_fallback_experts_on_device(tensor_name, layer_id, role, n_experts, device_id);
    }

    // Returns true if any expert of the given MoE tensor is planned for host (not device).
    // Replaces the static plan_has_cpu_cache map in ggml_sycl_mul_mat_id. Reads the
    // per-(layer, role) residency summary that build_index() and
    // update_expert_placement() maintain, so it is O(1) per call (llama.cpp-5tdy).
    // device_id: if >= 0, checks residency for that specific device; -1 checks any device.
    bool has_host_experts(const char * tensor_name, int64_t n_experts, int device_id = -1) const {
        (void) device_id;
        const int                layer_id = expert_layer_from_tensor_name(tensor_name);
        const expert_tensor_role role     = expert_tensor_role_from_tensor_name(tensor_name);
        if (count_planned_experts(layer_id, role, n_experts, -1).host > 0) {
            return true;
        }
        return fallback_has_host_experts(tensor_name, layer_id, role, n_experts);
    }

    bool has_host_experts(const std::string & tensor_name, int64_t n_experts, int device_id = -1) const {
        return has_host_experts(tensor_name.c_str(), n_experts, device_id);
    }

    // Build the name->index lookup after entries are populated. The lookup is built whole and replaces the shared one:
    // a copy of this plan keeps the lookup it was copied with, so the plan it was copied from is never written.
    void build_index() {
        const auto & all   = entries;  // const: reading must not unshare a chunk another plan holds
        auto         index = std::make_shared<placement_plan_index>();
        index->name.reserve(all.size());
        index->expert.reserve(all.size());
        index->expert_placement.reserve(all.size());
        for (size_t i = 0; i < all.size(); ++i) {
            const auto & e = all[i];
            if (e.expert_id >= 0) {
                // MoE expert entry: index by "tensor_name:eN"
                const std::string key = e.name + ":e" + std::to_string(e.expert_id);
                index->expert[key]    = i;

                if (e.expert_role == expert_tensor_role::UNKNOWN || e.layer_id < 0) {
                    index->unclassified++;
                    continue;
                }

                const expert_placement_key semantic_key{ e.layer_id, e.expert_id, e.expert_role };
                auto                       inserted = index->expert_placement.emplace(semantic_key, i);
                if (!inserted.second) {
                    index->duplicates++;
                }
            } else {
                // Dense weight: index by name
                index->name[e.name] = i;
            }
        }
        index_ = std::move(index);

        // Residency summary (llama.cpp-5tdy). One group per (layer, role) of
        // the semantic index. The fallback groups hold the name-keyed entries
        // a by-name query falls back to: those whose own name does not reach a
        // semantic entry (unclassified roles, a layer the name does not carry).
        expert_groups_.clear();
        expert_fallback_groups_.clear();
        expert_fallback_entries_.clear();
        for (const auto & [key, index] : plan_index().expert_placement) {
            expert_groups_[expert_residency_group_key(key.layer_id, key.role)].add_entry(all[index]);
        }
        for (const auto & [key, index] : plan_index().expert) {
            const placement_entry & e = all[index];
            if (find_expert_entry(e.name.c_str(), e.expert_id)) {
                continue;
            }
            expert_fallback_groups_[e.name].add_entry(e);
            expert_fallback_entries_.insert(index);
        }
    }

  private:
    // The plan's byte terms are unsigned and never go below 0, so every un-charge subtracts through this.
    static void saturating_sub(size_t & value, size_t delta) noexcept { value = value > delta ? value - delta : 0; }

    // Computed in unsigned arithmetic: a name without "blk." parses to layer -1,
    // and left-shifting a negative signed value is undefined before C++20.
    static uint64_t expert_residency_group_key(int layer_id, expert_tensor_role role) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_id)) << 8) |
               static_cast<uint64_t>(static_cast<uint8_t>(role));
    }

    const expert_residency_group * find_expert_group(int layer_id, expert_tensor_role role) const {
        auto it = expert_groups_.find(expert_residency_group_key(layer_id, role));
        return it == expert_groups_.end() ? nullptr : &it->second;
    }

    // The name-keyed entry a by-name query falls back to when the semantic
    // index misses ("tensor_name:eN"). Such an entry is named tensor_name and
    // missed the semantic index when build_index() ran, so build_index() put it
    // in tensor_name's fallback group: without that group there is nothing to
    // find, and the key string is never built.
    const placement_entry * find_fallback_expert_entry(const char * tensor_name, int expert_id) const {
        if (plan_index().expert.empty() || !find_fallback_group(tensor_name)) {
            return nullptr;
        }
        const std::string key = std::string(tensor_name) + ":e" + std::to_string(expert_id);
        auto              it  = plan_index().expert.find(key);
        return it == plan_index().expert.end() ? nullptr : &entries[it->second];
    }

    const expert_residency_group * find_fallback_group(const char * tensor_name) const {
        if (expert_fallback_groups_.empty() || !tensor_name) {
            return nullptr;
        }
        auto it = expert_fallback_groups_.find(tensor_name);  // std::less<>: no std::string temporary
        return it == expert_fallback_groups_.end() ? nullptr : &it->second;
    }

    // The fallback half of has_host_experts(): an expert in [0, n_experts)
    // that the semantic index misses and whose name-keyed entry is on host.
    bool fallback_has_host_experts(const char *       tensor_name,
                                   int                layer_id,
                                   expert_tensor_role role,
                                   int64_t            n_experts) const {
        const expert_residency_group * group = find_fallback_group(tensor_name);
        if (!group || group->n_host == 0 || n_experts <= 0) {
            return false;
        }
        if (n_experts >= group->expert_span) {
            return true;
        }
        for (int64_t e = 0; e < n_experts; ++e) {
            if (find_expert_entry(layer_id, static_cast<int>(e), role)) {
                continue;
            }
            const placement_entry * p = find_fallback_expert_entry(tensor_name, static_cast<int>(e));
            if (p && !p->on_device) {
                return true;
            }
        }
        return false;
    }

    // The fallback half of count_experts_on_device().
    int64_t count_fallback_experts_on_device(const char *       tensor_name,
                                             int                layer_id,
                                             expert_tensor_role role,
                                             int64_t            n_experts,
                                             int                device_id) const {
        const expert_residency_group * group = find_fallback_group(tensor_name);
        if (!group || n_experts <= 0) {
            return 0;
        }
        if (n_experts >= group->expert_span) {
            return device_id >= 0 ? group->n_on_target(device_id) : group->n_on_device();
        }
        int64_t count = 0;
        for (int64_t e = 0; e < n_experts; ++e) {
            if (find_expert_entry(layer_id, static_cast<int>(e), role)) {
                continue;
            }
            const placement_entry * p = find_fallback_expert_entry(tensor_name, static_cast<int>(e));
            if (p && p->on_device && (device_id < 0 || p->target_device == device_id)) {
                count++;
            }
        }
        return count;
    }

    // The lookups build_index() makes, shared by every copy of the plan: a copy for a placement move changes entries'
    // fields, never their positions, so the lookups stay right for it and need no copy. Only build_index() replaces
    // them, whole.
    struct placement_plan_index {
        std::unordered_map<std::string, size_t> name;    // Dense weights: name -> index
        std::unordered_map<std::string, size_t> expert;  // MoE experts: "name:eN" -> index
        std::unordered_map<expert_placement_key, size_t, expert_placement_key_hash>
               expert_placement;                         // MoE experts: (layer, expert, role) -> index
        size_t duplicates   = 0;
        size_t unclassified = 0;
    };

    // The plan's index, read through here so a moved-from plan answers every lookup with "not found": the defaulted
    // move takes the shared pointer and leaves index_ null, and the moved-from entries are empty too.
    const placement_plan_index & plan_index() const {
        static const placement_plan_index empty;
        return index_ ? *index_ : empty;
    }

    std::shared_ptr<const placement_plan_index>                index_ = std::make_shared<const placement_plan_index>();
    std::unordered_map<uint64_t, expert_residency_group>       expert_groups_;  // (layer, role) -> residency
    // name -> fallback residency. An ordered map with a transparent comparator,
    // because unordered_map's heterogeneous find() is C++20: a by-name query
    // looks a const char * up here per op without building a std::string.
    std::map<std::string, expert_residency_group, std::less<>> expert_fallback_groups_;
    std::unordered_set<size_t>                                 expert_fallback_entries_;  // entries counted there
};

// The input of kv_decode_room_plan() for `plan` on `device_id`, after the KV phase and the KV context room: `remaining`
// is what the routed experts would get, `pack_bound` at most what they charge (SIZE_MAX = unknown). K and V rows are of
// the context's types (kv_info.type_k/type_v), the indexer keys' f16.
inline kv_decode_room_input placement_kv_decode_room_input(const placement_plan &    plan,
                                                           const placement_kv_info & kv_info,
                                                           int                       device_id,
                                                           size_t                    remaining,
                                                           size_t                    pack_bound) {
    kv_decode_room_input in;
    in.wanted_cells  = kv_info.decode_room_cells;
    in.hints         = kv_info.decode_room_hints;
    in.n_ctx_context = kv_info.n_ctx_context != 0 ? kv_info.n_ctx_context : kv_info.n_ctx;
    in.device        = device_id;
    in.kv_capacity   = plan.kv_vram_bytes + plan.kv_context_reserve_bytes;
    in.remaining     = remaining;
    in.pack_bound    = pack_bound;
    in.slots.resize(kv_info.layer_phys.empty() ? kv_info.n_layer : kv_info.layer_phys.size());
    for (size_t i = 0; i < in.slots.size(); ++i) {
        const int slot = static_cast<int>(i);
        if (plan.kv_device.count(slot) == 0) {
            continue;  // the KV phase placed no KV for this slot
        }
        kv_decode_room_slot_input & s     = in.slots[i];
        const bool                  shape = kv_info.has_per_layer_kv_truth(static_cast<uint32_t>(i));
        const int                   layer = kv_info.layer_phys.empty() ? slot : kv_info.layer_phys[i];
        s.executes_on_device              = plan.get_layer_device(layer) == device_id;
        s.swa                             = kv_info.is_swa_layer(slot);
        s.kv_bytes =
            kv_info.kv_bytes_for_layer_at(static_cast<uint32_t>(i), in.n_ctx_context, kv_info.kv_context_n_ubatch);
        s.kv_device                       = plan.get_kv_device(slot);
        s.k_row   = kv_row_bytes(kv_info.type_k, shape ? kv_info.layer_k_width[i] : kv_info.n_embd_k_gqa);
        s.v_row   = kv_row_bytes(kv_info.type_v, shape ? kv_info.layer_v_width[i] : kv_info.n_embd_v_gqa);
        s.idx_row = kv_row_bytes(GGML_TYPE_F16, shape ? kv_info.idx_k_width(static_cast<uint32_t>(i)) : 0);
    }
    return in;
}

// The host WEIGHT zone's size, term by term: the bytes the cache materializes for every host weight the zone holds,
// plus one named term for each real extra, never a ratio over the weights. A ratio is slack nobody can name, a second
// source for a fact the plan already knows, and over a large host-expert set it is more than the host budget holds.
// host_zone_weight_bytes is total(), written in two places: populate_host_zone_sizing(), which zeroes the swap headroom
// first and prints every other term on a [HOST-PLAN] line, and the ledger record's swap-headroom hold, which writes the
// zone again once it holds the room. swap_headroom is not on the [HOST-PLAN] line, which prints before it is held;
// the hold's own [PLACEMENT-MOE] line prints it. One writer moves the zone by a term's change instead of writing
// total(): the runtime MMID re-plan (replan_moe_mmid_workspaces_for_runtime) adds exactly the growth it gives
// mmid_host_pool. Its plan may hold entries that changed since the zone was configured (a prompt-phase loan
// republishes the plan), and a total() there would resize the zone by bytes the re-plan did not move.
//
// The model loader's SYCL_Host buffer is a term when the plan's loader holds weights in one device's pinned pool
// (placement_loader_fact_for: loader_device >= 0): on a load that does not map files, with evictable weights, the
// loader binds that buffer for every weight the plan places (role WEIGHT, lifetime MODEL), device-planned ones
// included, but for the host-planned dense weights the cpu and plain layouts put in a CPU-owned buffer
// (placement_plan_loader_holds_entry), and keeps it for the model's life. The term is charged once, host-wide,
// whichever builder made the plan; every card's zones are sized from the plan, and only loader_device's commits the
// term (placement_plan_host_zone_commit_terms_on_device). On a load that maps files the loader binds SYCL_Mapped
// instead, whose bytes are the file's pages outside every host zone, and the term is 0. It is 0 too when the scheduler
// sees more than one device (loader_device -1): the buffer is then split across their pools by layer, and no one pool
// holds it. A plan made for loader_device also serves its host-planned PINNED experts from that buffer in place, so
// those experts are counted once, inside loader_residency, and reported as loader_served instead of taking blocks.
struct host_weight_zone_terms {
    size_t host_weights         = 0;  // placement_entry_host_weight_bytes() over the entries that hold a block here
    size_t blocks               = 0;  // the pinned allocations those weights take: one per entry that holds a block
    size_t loader_residency     = 0;  // the loader's SYCL_Host buffer: each held entry's bytes and alignment bound
    size_t loader_served        = 0;  // the host weights served from that buffer in place: inside loader_residency
    size_t host_compute_reserve = 0;  // the runtime HOST_COMPUTE requests that also land in WEIGHT, unsized by the plan
    size_t layout_copies        = 0;  // converted copies of a host weight the plan keeps beside the first: none today
    size_t tlsf_bound           = 0;  // each block rounded up to the TLSF grain: blocks x grain
    size_t mmid_host_pool       = 0;  // the MMID workspace host pool, held past every graph: moe_mmid_host_pool_bytes
    size_t swap_headroom        = 0;  // a spread plan's room for swapped-out triplets: moe_swap_host_headroom_bytes

    size_t total() const {
        return host_weights + loader_residency + host_compute_reserve + layout_copies + tlsf_bound + mmid_host_pool +
               swap_headroom;
    }

    // Whether these terms count the same host weights the plan charged to weight_host_bytes: each charged weight
    // either holds a block or is served from the loader's buffer, never both and never neither.
    bool matches_charge(size_t weight_host_bytes) const { return host_weights + loader_served == weight_host_bytes; }
};

// The loader's SYCL_Host buffer as a plan fact, from the load's inputs (placement_kv_info::load_maps_files,
// load_weights_evictable and load_loader_device) and the builder's device, `plan_device` (-1 for the multi-device
// builder). The loader binds that buffer for a SYCL layer's weights only when weights are evictable and the load does
// not map files, and then it holds every weight the plan places but the ones placement_plan_loader_holds_entry leaves
// out, in loader_device's pool, or split across the scheduler's devices when that is -1. A host-planned expert is
// served from it in place only by a plan made for loader_device: a multi-device plan's experts are staged for every
// device, and a chunk is ring-streamable only on the device whose cache queue allocated it.
struct placement_loader_fact {
    bool holds_weights       = false;
    int  device              = -1;  // the device whose pinned pool holds the buffer; -1 when there is none or no one
    bool serves_host_experts = false;
};

static constexpr placement_loader_fact placement_loader_fact_for(bool maps_files,
                                                                 bool weights_evictable,
                                                                 int  loader_device,
                                                                 int  plan_device) noexcept {
    const bool holds  = !maps_files && weights_evictable;
    const int  device = holds ? loader_device : -1;
    return { holds, device, device >= 0 && plan_device == device };
}

// What the load's host weight layout, the inventory's one byte (enum ggml_sycl_host_weight_layout), says of a dense
// weight the plan places on the host. Every reader of the byte asks this one function.
//   known               the byte names a layout; any other byte is a malformed inventory, which every entry point
//                       refuses (ggml_sycl_inventory_malformed)
//   loader_holds_dense  the loader keeps the weight in its SYCL_Host buffer (off); under cpu and plain it puts the
//                       weight in a CPU-owned buffer instead
//   dense_cpu_owned     on a load that maps files, ggml-cpu repacks the weight into a buffer of its own (cpu)
//                       instead of reading the file's mapping (off, plain)
struct host_weight_layout_facts {
    bool known              = false;
    bool loader_holds_dense = false;
    bool dense_cpu_owned    = false;
};

static constexpr host_weight_layout_facts host_weight_layout_facts_of(uint8_t host_weight_layout) noexcept {
    // A byte above the last layout is unknown before it is cast: the enum has no fixed underlying type, so a byte
    // outside its values is undefined to cast to it. A new last layout moves this bound with it.
    if (host_weight_layout > GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN) {
        return { false, true, true };
    }
    switch (static_cast<ggml_sycl_host_weight_layout>(host_weight_layout)) {
        case GGML_SYCL_HOST_WEIGHT_LAYOUT_OFF:
            return { true, true, false };
        case GGML_SYCL_HOST_WEIGHT_LAYOUT_CPU:
            return { true, false, true };
        case GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN:
            return { true, false, false };
    }
    // No default case, so a new layout is a -Wswitch warning here. A byte no case names, here or above, is read on the
    // side that charges more (the loader's SYCL_Host buffer holds the weight, and ggml-cpu owns a buffer for it too),
    // for the entry points' refusal to name.
    return { false, true, true };
}

// Whether the loader's SYCL_Host buffer holds the host-planned dense weights of the inventory a plan was made from,
// given the load's GGML_SYCL_HOST_WEIGHT_LAYOUT (enum ggml_sycl_host_weight_layout) and whether that inventory is
// unbound (placement_kv_info::load_inventory_unbound). Under the cpu and plain layouts the loader puts a dense weight
// the plan places on the host, on a load that maps no files, in a CPU-owned buffer instead
// (llama-model-loader.cpp, the planned_target_device() == -1 branch), so that weight is not in the SYCL_Host buffer.
// Only an unbound inventory names such a weight: the early pass's and the dry run's, which hold every weight of the
// file (llama-model.cpp's early builder over weights_map). The late pass needs no rule: libllama builds its inventory
// once the tensors are created and keeps only those whose buffer type is SYCL (llama_model_buft_backend_is_sycl, in
// llama-model.cpp's late builder), and SYCL_Host is one, a CPU-owned buffer is not. So the late inventory holds
// exactly the loader's SYCL_Host contents and its plan counts every entry. The off layout leaves the weight in
// SYCL_Host. A user -ot override the plan does not see is outside this rule.
static constexpr bool placement_loader_holds_host_dense(uint8_t host_weight_layout, bool inventory_unbound) noexcept {
    return !inventory_unbound || host_weight_layout_facts_of(host_weight_layout).loader_holds_dense;
}

// Whether the loader's SYCL_Host buffer holds `entry`'s tensor, for a plan whose loader holds the weights: every entry
// but a host-planned dense weight the loader puts in a CPU-owned buffer (plan.loader_holds_host_dense false), which is
// not file-mapped. The loader_residency sum and the replay of the loader's buffers (placement_plan_loader_tensor_bytes)
// both ask it, so the term and the replay count the same tensors.
inline bool placement_plan_loader_holds_entry(const placement_plan & plan, const placement_entry & entry) {
    const bool host_dense =
        !entry.on_device && entry.expert_id < 0 && entry.host_backing != placement_host_backing::FILE_MAPPED;
    return plan.loader_holds_host_dense || !host_dense;
}

// The bytes S1-PRELOAD materializes for a host-resident entry. A host weight is copied once, in AOS, with no layout
// padding: a dense weight's copy is ggml_nbytes(tensor) and an expert's is tensor->nb[2], which are the entry's
// src_size (the inventory's size is ggml_nbytes, and an expert's is that over ne[2]), except an unshaped expert row
// whose own expert count is not the model-wide one (llama.cpp-y5x9).
size_t placement_entry_host_weight_bytes(const placement_entry & entry);

// The terms over the host-planned entries of `plan` whose backing placement_plan::host_backing_sizes_weight_zone()
// accepts, the entries charge_host_weight() charges to weight_host_bytes: a FILE_MAPPED entry is served from the
// file's mapping and a CPU_OWNED one is held by ggml-cpu, so neither takes a block here. Under the plan's
// loader_holds_weights, with a loader_device, the loader's buffer is the loader_residency term, and under
// loader_serves_host_experts a PINNED host expert is loader_served rather than a block. The one function both planner
// builders size the WEIGHT zone through, by way of populate_host_zone_sizing(), and the one place the host weights are
// summed.
host_weight_zone_terms placement_plan_host_weight_zone_terms(const placement_plan & plan);

// The loader's tensors for the commit terms' replay of its buffers in the pool (plan.loader_tensor_bytes): the tensors
// of `inventory` the loader's buffer holds (placement_plan_loader_holds_entry over the plan's entries), each at the
// loader's alignment as ggml-alloc pads it, in the inventory's order. Empty when the plan charges no loader term.
std::vector<size_t> placement_plan_loader_tensor_bytes(const placement_plan &                     plan,
                                                       const std::vector<placement_tensor_info> & inventory);

// What the WEIGHT-zone line says the loader_residency term is, from the plan's loader facts and `terms`, the terms
// placement_plan_host_weight_zone_terms() computed for it. The line says the buffer serves host experts in place only
// when the terms serve some (loader_served > 0): a plan made for loader_device whose host weights are all dense, a
// dense model's, serves none, though its fact would let it.
inline const char * placement_plan_loader_role(const placement_plan & plan, const host_weight_zone_terms & terms) {
    if (!plan.loader_holds_weights) {
        return "the loader binds no SYCL_Host buffer for weights";
    }
    if (plan.loader_device < 0) {
        return "the loader's SYCL_Host buffer, not charged: the scheduler sees more than one device, so the buffer is "
               "split across their pools by layer; the host weights are copied out of it";
    }
    if (terms.loader_served > 0) {
        return "the loader's SYCL_Host buffer, serving the host experts in place";
    }
    return "the loader's SYCL_Host buffer, charged once, in loader_device's pool; it serves no host weight in place";
}

// The loader's SYCL_Host buffers in a fresh pinned pool of `chunk`-byte chunks. ggml-alloc splits the loader's tensors
// into buffers of at most `max_size` bytes, next-fit in their order, and the pool serves each buffer from one chunk
// segment of the WEIGHT zone, the first with room, so a buffer never spans two segments.
//   buffers  the buffers ggml-alloc requests
//   chunks   the chunk segments those buffers take
//   zone     the WEIGHT zone bytes they need: every segment but the last whole, the last as far as it is filled
//   grown    the chunks the pool grows for buffers larger than a chunk, each with its header
struct placement_loader_pool_footprint {
    size_t buffers = 0;
    size_t chunks  = 0;
    size_t zone    = 0;
    size_t grown   = 0;
};

// The alignment a SYCL_Host buffer's allocation asks the pinned pool for: ggml_sycl_host_buft_alloc sets it on its
// request, and placement_loader_pool_footprint_for sizes each of the loader's buffers at it, so the replay and the
// pool size a buffer by one rule at one alignment.
inline constexpr size_t host_buft_alloc_alignment = pinned_chunk_pool::DEFAULT_ALIGNMENT;

inline placement_loader_pool_footprint placement_loader_pool_footprint_for(const std::vector<size_t> & tensor_bytes,
                                                                           size_t                      max_size,
                                                                           size_t                      chunk) {
    placement_loader_pool_footprint footprint;
    if (chunk == 0) {
        return footprint;
    }
    std::vector<size_t> filled;  // the bytes each chunk segment holds, in segment order
    const auto          place = [&](size_t buffer) {
        ++footprint.buffers;
        // The block zone_alloc's TLSF takes for the buffer, in a segment or in a chunk grown for it.
        const size_t bytes = pinned_chunk_pool::zone_grow_request(buffer, host_buft_alloc_alignment);
        if (bytes > chunk) {
            // no segment holds it: the pool grows one chunk for the block, by the pool's own rule
            footprint.grown += pinned_chunk_pool::chunk_footprint_for(chunk, bytes).backing;
            return;
        }
        for (size_t & used : filled) {
            if (chunk - used >= bytes) {
                used += bytes;
                return;
            }
        }
        filled.push_back(bytes);
    };
    // ggml_backend_buft_alloc_buffer_n_plan: a buffer is flushed when the next tensor would take it past max_size, so a
    // tensor larger than max_size is a buffer of its own
    size_t buffer = 0;
    for (const size_t bytes : tensor_bytes) {
        if (buffer > 0 && buffer + bytes > max_size) {
            place(buffer);
            buffer = 0;
        }
        buffer += bytes;
    }
    if (buffer > 0) {
        place(buffer);
    }
    footprint.chunks = filled.size();
    // A zone of that size has every segment but the last whole and the last as large as it is filled, so first fit
    // places each buffer where the replay did.
    footprint.zone   = filled.empty() ? 0 : (filled.size() - 1) * chunk + filled.back();
    return footprint;
}

// The largest buffer a SYCL host buffer type lets ggml-alloc request from a configured zone: its chunk cap, bounded by
// the zone's largest free block `largest_free` but never below the pool's default chunk, since the pool grows a chunk
// for a request no block holds. A cap of 0 is no cap. The host buffer types answer get_max_size with it
// (ggml_sycl_host_buft_max_size), and the commit terms replay the loader's split at it with an empty WEIGHT zone's
// largest block, one chunk.
inline size_t host_zone_buffer_max_size(size_t chunk_cap, size_t largest_free) {
    const size_t bound = std::max(largest_free, static_cast<size_t>(pinned_chunk_pool::CHUNK_SIZE));
    return chunk_cap == 0 ? bound : std::min(chunk_cap, bound);
}

// Sets `terms.rounding`: the pool aligns each zone to its default alignment and grows the zone chunks and the RUNTIME
// chunks apart, in whole chunks of terms.chunk, each backed by the chunk plus a header of that same alignment, and the
// rounding is what that commits beyond the zones and the RUNTIME bytes. terms.chunk is not 0.
inline void host_zone_commit_terms_round(host_zone_commit_terms & terms) {
    const size_t chunk_bytes = terms.chunk;
    const size_t align       = pinned_chunk_pool::DEFAULT_ALIGNMENT;
    const auto   align_up    = [align](size_t bytes) {
        return (bytes + align - 1) & ~(align - 1);
    };
    const auto chunks_for = [chunk_bytes](size_t bytes) {
        return (bytes + chunk_bytes - 1) / chunk_bytes;
    };
    const size_t zone_bytes =
        align_up(terms.weight) + align_up(terms.kv) + align_up(terms.staging) + align_up(terms.scratch);
    const size_t n_chunks  = chunks_for(zone_bytes) + (terms.runtime > 0 ? chunks_for(terms.runtime) : 0);
    const size_t committed = n_chunks * (chunk_bytes + align);
    terms.rounding         = committed - terms.zones() - terms.runtime;
}

// The pinned KV zone's floor: the least the configure step commits for it, whatever the plan records.
constexpr size_t host_zone_kv_min_bytes = 64ull * 1024ull * 1024ull;

// The pinned KV zone's size for `plan`, which the load's zone sizing records as host_zone_kv_bytes
// (populate_host_zone_sizing()): its 64 MiB floor, whatever host-tier KV `plan` has. Host-tier KV is on HOST_CPU
// (SYCL_KV_Host), never in the pinned KV zone, so a zone sized to it would be pinned memory nothing uses, and the
// runtime transaction's host room would take it off twice (host_ledger_room()). Only the GGML_SYCL_KV_HOST / KV_HOT
// debug overrides put KV in this zone, and the tier layout that honours them grows the zone itself.
inline size_t placement_plan_host_zone_kv_size(const placement_plan & plan) {
    (void) plan;
    return host_zone_kv_min_bytes;
}

// The host bytes configuring `plan`'s zones commits on a fresh pinned pool of `chunk_bytes` chunks, with
// `onednn_live_bytes` of oneDNN scratch already reserved (the SCRATCH zone's floor), and those two inputs. All zero but
// the inputs when the plan has no entries, as the configure step then configures nothing. Inline, as is the re-record
// below it, so tests that use the plan without libggml-sycl can call both.
inline host_zone_commit_terms placement_plan_host_zone_commit_terms(const placement_plan & plan,
                                                                    size_t                 onednn_live_bytes,
                                                                    size_t                 chunk_bytes) {
    constexpr size_t       k_scratch_headroom_bytes = 32ull * 1024ull * 1024ull;
    host_zone_commit_terms terms;
    terms.onednn_live = onednn_live_bytes;
    terms.chunk       = chunk_bytes;
    // configuring a plan with no entries commits nothing: the configure step returns before it sizes a zone
    if (plan.entries.empty() || chunk_bytes == 0) {
        return terms;
    }
    const auto sat_add = [](size_t a, size_t b) {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    // The loader's buffers are charged as the pool will hold them, not at their bytes. A plan within its budget then
    // configures a WEIGHT zone whose segments hold every loader buffer a chunk can hold, and the pool's only growth for
    // the others is loader_grown, which total() counts. A plan charged this term whose total exceeds its budget is
    // refused by name at plan time (placement_plan_loader_pool_refusal), so once the plan admits, no loader pool growth
    // fails, as long as the pool's own budget, which it computes when its cache is created, is at least the plan's host
    // budget. A plan whose record carries no tensors charges the bytes.
    terms.weight      = plan.host_zone_weight_bytes;
    terms.loader_zone = plan.host_zone_loader_bytes;
    if (plan.host_zone_loader_bytes > 0 && !plan.loader_tensor_bytes.empty()) {
        const placement_loader_pool_footprint footprint = placement_loader_pool_footprint_for(
            plan.loader_tensor_bytes, host_zone_buffer_max_size(plan.loader_buffer_cap, chunk_bytes), chunk_bytes);
        terms.loader_zone  = footprint.zone;
        terms.loader_grown = footprint.grown;
        // the rest of the record, taken no lower than zero: a hand-built plan can record less than its loader term
        terms.weight       = plan.host_zone_weight_bytes -
                       std::min(plan.host_zone_weight_bytes, plan.host_zone_loader_bytes) + terms.loader_zone;
    }
    terms.kv      = std::max(plan.host_zone_kv_bytes, host_zone_kv_min_bytes);
    terms.staging = plan.host_zone_staging_bytes;
    terms.scratch =
        std::max(plan.host_zone_scratch_bytes,
                 sat_add(sat_add(onednn_live_bytes, plan.max_copied_tensor_bytes), k_scratch_headroom_bytes));
    // The PP pipeline scratch and the PP MoE oneDNN ring are VRAM allocations, so neither host pool carries them
    // (§4.4 "The runtime pre-allocate stops carrying the same two terms").
    terms.runtime = plan.onednn_scratchpad_bytes + plan.dma_staging_pool_bytes;
    host_zone_commit_terms_round(terms);
    return terms;
}

// `plan`'s commit terms `terms` (placement_plan_host_zone_commit_terms(), or the plan's record of them) on `device`'s
// pinned pool. Every card's zones are configured from the one plan, and every card has its own pool, but the loader's
// SYCL_Host buffers are in one of them, plan.loader_device's. So on every other device the WEIGHT zone leaves out the
// loader_zone the plan charged for them, no chunk is grown for them (loader_grown), and the rounding is recomputed for
// the smaller zone. On the loader's device, and for a plan that charged no loader term, they are `terms`. The other
// terms stay whole-model on every device, the host weights among them, though each pool materializes only its own
// share.
inline host_zone_commit_terms placement_plan_host_zone_commit_terms_on_device(const placement_plan &         plan,
                                                                              const host_zone_commit_terms & terms,
                                                                              int                            device) {
    if (device == plan.loader_device || (terms.loader_zone == 0 && terms.loader_grown == 0) || terms.chunk == 0) {
        return terms;
    }
    host_zone_commit_terms on_device = terms;
    on_device.weight -= std::min(on_device.weight, terms.loader_zone);
    on_device.loader_zone  = 0;
    on_device.loader_grown = 0;
    host_zone_commit_terms_round(on_device);
    return on_device;
}

// The lazy tables' part of host_planned_bytes (th32 §4.3 step 4): each table's host_resident_bytes and the block ring's
// charge, the bytes the zone terms do not hold.
inline size_t placement_plan_lazy_host_bytes(const placement_plan & plan) {
    size_t bytes = 0;
    for (const placement_lazy_table & table : plan.lazy_tables) {
        bytes += table.host_resident_bytes;
    }
    return bytes + plan.block_ring_charge;
}

// host_planned_bytes (th32 §4.2): the zone terms and the lazy tables' part. The one sum: the planner's record and a
// re-record both set the figure through it.
inline size_t placement_plan_host_planned_bytes(const placement_plan & plan) {
    return plan.host_zone_terms.total() + placement_plan_lazy_host_bytes(plan);
}

// The refusal of a plan charged the loader term (the loader holds the weights in loader_device's pool) whose commit
// total, loader_grown included, exceeds its host budget: "loader-pool-over-budget" followed by total=, host_budget=,
// loader_zone=, loader_grown= and loader_device=, or empty when the plan admits. For the loader the total counts the
// replay's footprint (loader_zone, loader_grown), not loader_residency, which bounds an expert slice from above. A late
// plan replays exactly the tensors the loader places, so its footprint is exact and such a load would fail in
// grow_zone partway through. An early candidate's total can exceed what the pool receives (it also counts tensors the
// loader skips or puts in a CPU-owned buffer), so it can refuse a load that fits. Once a late plan admits, no loader
// pool growth fails where the pool's own budget is at least the plan's. Others keep the WARN check.
inline std::string placement_plan_loader_pool_refusal(const placement_plan & plan) {
    const bool charged = plan.loader_holds_weights && plan.loader_device >= 0 && plan.host_zone_loader_bytes > 0;
    if (!charged || !(plan.host_zone_terms.total() > plan.host_budget)) {
        return {};
    }
    const host_zone_commit_terms & terms = plan.host_zone_terms;
    return "loader-pool-over-budget total=" + std::to_string(terms.total()) +
           " host_budget=" + std::to_string(plan.host_budget) + " loader_zone=" + std::to_string(terms.loader_zone) +
           " loader_grown=" + std::to_string(terms.loader_grown) +
           " loader_device=" + std::to_string(plan.loader_device);
}

// What other live models held of `device`'s shared zone when `plan` was packed (llama.cpp-3f0i).
inline size_t placement_plan_other_models_held_on(const placement_plan & plan, int device) {
    if (!plan.multi_device) {
        return plan.other_models_held_bytes;
    }
    for (size_t i = 0; i < plan.devices.size() && i < plan.per_device_other_models_held.size(); ++i) {
        if (plan.devices[i] == device) {
            return plan.per_device_other_models_held[i];
        }
    }
    return 0;
}

// The refusal of a plan that neither side can hold (llama.cpp-3f0i): other live models hold part of the shared zone,
// so weights overflow to the host, and the host budget cannot take what the plan charges there (host_bytes: its host
// weights and host KV). host_planned_bytes is not that figure: it is what a fresh pinned pool would commit, several
// GiB with no weight on the host. Empty for any other plan: with one model loaded an over-budget host plan stays the
// host ledger's warning.
inline std::string placement_plan_other_models_refusal(const placement_plan & plan) {
    if (plan.other_models_held_bytes == 0 || !(plan.host_bytes > plan.host_budget)) {
        return {};
    }
    constexpr double MB = 1024.0 * 1024.0;
    char             text[320];
    std::snprintf(text, sizeof(text),
                  "this model needs %.1f MB for its weights and KV, the device has %.1f MB free for it and %.1f MB "
                  "is held by other models; the %.1f MB planned on the host exceed the host budget of %.1f MB",
                  (plan.vram_bytes + plan.host_bytes) / MB, plan.other_models_room_bytes / MB,
                  plan.other_models_held_bytes / MB, plan.host_bytes / MB, plan.host_budget / MB);
    return text;
}

// The loader pool's check once the host weights are placed: how far loader_device's WEIGHT zone grew, from `baseline`,
// its capacity when the load decided the card's host zones (configured them, or found them configured by an earlier
// load and kept them), to `capacity`, its capacity now, against the growth the plan recorded for the loader's buffers,
// `terms.loader_grown` (the plan's commit terms on that device). The window also holds the preload's host-weight
// blocks, which the plan's record holds beside the loader's buffers. It holds no upload buffers: the device reports
// async off while the load guard is set, so the loader takes none from SYCL_Host and uploads each tensor whole.
// Returns one "[HOST-PLAN-BUG]" line naming the device and the planned, actual and excess bytes when the zone grew
// past it, empty otherwise. A capacity at or below the baseline has not grown.
inline std::string host_zone_weight_growth_check(int                            device,
                                                 const host_zone_commit_terms & terms,
                                                 size_t                         baseline,
                                                 size_t                         capacity) {
    const size_t planned = baseline > SIZE_MAX - terms.loader_grown ? SIZE_MAX : baseline + terms.loader_grown;
    if (capacity <= planned) {
        return {};
    }
    return "[HOST-PLAN-BUG] device=" + std::to_string(device) +
           " the WEIGHT zone grew past the plan after this load decided its host zones: planned=" +
           std::to_string(planned) + " actual=" + std::to_string(capacity) +
           " excess=" + std::to_string(capacity - planned) + " baseline=" + std::to_string(baseline) +
           " loader_grown=" + std::to_string(terms.loader_grown) +
           "; the plan sized the zone to hold the loader's buffers as its replay places them, with the rest of its "
           "record beside them, so the pool grew for bytes the plan did not place";
}

// One lazy table's fields as every lazy line prints them (th32 §10), so the planner's [PLACEMENT] lazy lines and the
// dry run's [PLAN-DRY-RUN] LAZY lines name each alike: table=, resident=, cache_slots=, floor_slots= and
// consumer_device=, the consumer's device or CPU. Given the table's inventory record `info`, it appends what only that
// record holds: yieldable=, the STORAGE cache's bytes above its floor (0 for HOST), consumer_layer=, rows_per_token=,
// file= and off=.
std::string placement_lazy_table_fields(const placement_lazy_table & table, const placement_lazy_table_info * info);

// The plan's lazy refusal as every lazy line prints it: none, or the reason followed by the figures the planner
// recorded with it.
std::string placement_lazy_refusal_text(const placement_plan & plan);

// Re-records `plan`'s host figures after a re-plan moved one of its zone terms past the record (th32 §4.2): the commit
// terms, from the inputs the record took, and their total, host_planned_bytes. Each writer that moves a term after the
// record re-records what it moved: the runtime MMID re-plan when its host pool grows host_zone_weight_bytes. (The KV
// refresh moves no zone term: host-tier KV is on HOST_CPU.) Any other write after the record records nothing, so
// configuring that plan names the bytes it does not count (§10's zone check). A plan never recorded holds no chunk,
// so its terms stay empty. Nothing is logged: the would-refuse line is the planner pass's own, and the runtime
// transaction re-plans on every probe.
inline void placement_plan_rerecord_host_zone_terms(placement_plan & plan) {
    plan.host_zone_terms =
        placement_plan_host_zone_commit_terms(plan, plan.host_zone_terms.onednn_live, plan.host_zone_terms.chunk);
    plan.host_planned_bytes = placement_plan_host_planned_bytes(plan);
}

// The zone configuration's ledger check (th32 §4.2, §10): the pool grew from committed_before to committed_after while
// a plan counting planned_bytes was configured. Growth past the plan logs one [HOST-PLAN-BUG] naming the device, the
// planned bytes and the committed bytes, and returns false; growth within it returns true. Growth below the plan is no
// defect here, since a pool that already held chunks grows less; a pre-allocation that runs short is phase (b)'s check.
bool host_zone_commit_check(int device, size_t planned_bytes, size_t committed_before, size_t committed_after);

struct moe_mmid_queue_binding {
    int                       owner_device = -1;
    sycl::queue *             queue        = nullptr;
    uint64_t                  queue_cookie = 0;
    moe_mmid_queue_capability capability; // copied into authority construction when present
};

// `refusal`, when given, names the condition behind an INVALID or ALLOCATION_FAILED status (NONE otherwise).
moe_mmid_materialize_status unified_cache_materialize_moe_mmid_workspaces(
    const moe_mmid_model_token &                token,
    uint64_t                                    plan_identity,
    const placement_plan &                      plan,
    int                                         submit_device,
    const std::vector<moe_mmid_queue_binding> & bindings,
    moe_mmid_materialize_refusal *              refusal = nullptr) noexcept;
// Authoritative construction: the materialized pools retain this exact plan
// snapshot and private capabilities minted from the exact queue objects.
moe_mmid_materialize_status unified_cache_materialize_moe_mmid_workspaces(
    const moe_mmid_model_token &                           token,
    const std::shared_ptr<const lifecycle_plan_snapshot> & plan,
    int                                                    submit_device,
    const std::vector<moe_mmid_queue_binding> &            bindings,
    moe_mmid_materialize_refusal *                         refusal = nullptr) noexcept;
moe_mmid_registry_lease_result unified_cache_acquire_moe_mmid_workspace(
    const moe_mmid_model_token & token,
    uint64_t plan_identity,
    int submit_device,
    int owner_device,
    uint64_t queue_cookie) noexcept;
moe_mmid_queue_capability unified_cache_moe_mmid_exact_queue(
    const moe_mmid_model_token & token,
    const std::shared_ptr<const lifecycle_plan_snapshot> & plan,
    int submit_device,
    int owner_device,
    const void * queue_object) noexcept;
moe_mmid_admitted_result unified_cache_admit_moe_mmid_workspace(
    moe_mmid_authoritative_admission_request && request) noexcept;
size_t unified_cache_recover_moe_mmid_workspaces(const moe_mmid_model_token & token,
                                                  uint64_t plan_identity, bool wait) noexcept;
bool unified_cache_retire_moe_mmid_workspaces(const moe_mmid_model_token & token,
                                               uint64_t plan_identity = 0) noexcept;
// moe_mmid_reconcile_live_plan() on the cache's registry; the caller holds g_tensor_inventory_mutex.
moe_mmid_reconcile_outcome unified_cache_reconcile_moe_mmid_workspaces(
    const std::shared_ptr<const lifecycle_plan_snapshot> & published,
    const std::shared_ptr<const lifecycle_plan_snapshot> & live,
    uint64_t                                               live_identity,
    bool                                                   stable_geometry,
    const moe_mmid_follows_fn &                            follows) noexcept;
size_t unified_cache_moe_mmid_context_count_for_test() noexcept;

// Immutable lifecycle-owned plan snapshots. A null plan with
// explicit_no_plan=true is the published no_alloc/UNKNOWN outcome.
enum class lifecycle_plan_verdict : uint8_t { UNKNOWN, DEVICE, HOST, MIXED };

struct lifecycle_plan_snapshot {
    uint64_t                              model_id           = 0;
    uint64_t                              load_txn_id        = 0;
    uint32_t                              slot               = UINT32_MAX;
    uint64_t                              slot_generation    = 0;
    uint64_t                              version            = 0;
    // Placed on host (design 5efe §4.4): what the tiering verdict reads, mapped weights included.
    uint64_t                              planned_host_bytes = 0;
    // Charged on host: the placed bytes less the mapped ones, which the ledger does not own.
    uint64_t                              charged_host_bytes = 0;
    uint64_t                              actual_host_bytes  = 0;
    lifecycle_plan_verdict                verdict            = lifecycle_plan_verdict::UNKNOWN;
    bool                                  explicit_no_plan   = false;
    uint32_t                              model_n_layer      = 0;
    placement_kv_info                     kv_info;
    std::shared_ptr<const placement_plan> plan;
};

// Pointer identity is definitive: every participating cache receives the same
// shared owner as the process authority. Equal metadata on a different object
// is not a coherent publication.
inline bool lifecycle_plan_snapshot_matches(const std::shared_ptr<const lifecycle_plan_snapshot> & authority,
                                            const std::shared_ptr<const lifecycle_plan_snapshot> & cache) noexcept {
    return authority && cache && authority->plan && cache->plan && authority.get() == cache.get();
}

inline bool lifecycle_plan_snapshot_owned_by(const std::shared_ptr<const lifecycle_plan_snapshot> & authority,
                                             uint64_t model_id, uint64_t load_txn_id,
                                             uint32_t slot, uint64_t slot_generation) noexcept {
    return authority && authority->model_id == model_id && authority->load_txn_id == load_txn_id &&
           authority->slot == slot && authority->slot_generation == slot_generation;
}

class unified_cache;
enum class placement_cache_coherence : uint8_t { MATCH, GENUINE_NO_PLAN, TRANSIENT_MISMATCH };

// Single production ordering primitive: every participating cache is updated
// before the global authority callback. Host tests use this exact template so
// reversing either callback order is mutation-killed without a SYCL device.
template <typename CachePublish, typename GlobalPublish>
void publish_cache_first_global_last(int cache_count, CachePublish && publish_cache, GlobalPublish && publish_global) {
    for (int i = 0; i < cache_count; ++i) {
        publish_cache(i);
    }
    publish_global();
}

struct placement_cache_read {
    placement_cache_coherence             coherence = placement_cache_coherence::GENUINE_NO_PLAN;
    std::shared_ptr<const placement_plan> owner;
};
std::shared_ptr<const placement_plan> global_placement_plan_owner() noexcept;
// Policy readers retain immutable global authority during cache-first publication.
std::shared_ptr<const placement_plan> coherent_placement_plan_owner(const unified_cache * cache) noexcept;
// Cache-local readers require exact shared-owner identity and fail closed.
std::shared_ptr<const placement_plan> coherent_cache_placement_plan_owner(const unified_cache * cache) noexcept;
placement_cache_read                  cache_placement_coherence(const unified_cache * cache) noexcept;
uint64_t                              lifecycle_next_plan_publication_id() noexcept;

// The latest published plan of every model that has one, as one immutable value.  Rebuilt by every publish, replace
// and erase of a model's plan.  Null before the first publication, and if it could not be rebuilt; a reader then
// answers from the process publication.
struct lifecycle_model_plans {
    std::vector<std::shared_ptr<const lifecycle_plan_snapshot>> latest;  // one per model_id
};

std::shared_ptr<const lifecycle_model_plans> lifecycle_published_model_plans() noexcept;

// True while two or more models have a published plan.  One atomic load, so a lone model pays nothing more.
bool lifecycle_several_models_published() noexcept;

// "Where does this weight, layer or expert live" is a question about one model's plan (llama.cpp-7hcy).  While at
// most one model has a published plan both of these are global_placement_plan_owner().  With several, they answer
// from that model's plan; a model with none (a load not yet committed) is answered by this thread's bound candidate,
// else by an empty plan, never by another model's.
std::shared_ptr<const placement_plan> model_placement_plan_owner(uint64_t model_id) noexcept;
// The owner is the model_id the weight's wrapper records, through a view.
std::shared_ptr<const placement_plan> weight_placement_plan_owner(const ggml_tensor * tensor) noexcept;

// The one builder of a candidate-shaped snapshot (model_id 0, the load's transaction,
// version 0).  Staging calls it and stores the result; the load-time measure's plan
// override calls it and never stores.
std::shared_ptr<const lifecycle_plan_snapshot> lifecycle_make_candidate_snapshot(uint64_t                  load_txn_id,
                                                                                 placement_plan            plan,
                                                                                 const placement_kv_info & kv_info = {},
                                                                                 uint32_t model_n_layer            = 0);
// The (a)-stage probe placement's plan for a load: the plan the pack would emit if it demoted nothing, owned
// by the load until aborted, and read by no one outside the measure.
void                                           lifecycle_stage_probe_placement_plan(uint64_t                  load_txn_id,
                                                                                    placement_plan            plan,
                                                                                    const placement_kv_info & kv_info = {},
                                                                                    uint32_t                  model_n_layer = 0);
std::shared_ptr<const lifecycle_plan_snapshot> lifecycle_find_probe_placement_plan(uint64_t load_txn_id) noexcept;
void                                           lifecycle_abort_probe_placement_plan(uint64_t load_txn_id) noexcept;

// Stages the load's candidate (th32 §3.3). `lease` is the candidate's reference on the IO pool, given only when the
// plan has a STORAGE table; the record holds it, never the snapshot. The lease of the candidate this replaces is moved
// to *displaced_out for the caller to drop after its own locks, or dropped here after the unlock when that is null.
void lifecycle_stage_placement_plan(uint64_t                  load_txn_id,
                                    placement_plan            plan,
                                    const placement_kv_info & kv_info       = {},
                                    uint32_t                  model_n_layer = 0,
                                    ring_lease                lease         = ring_lease(),
                                    ring_lease *              displaced_out = nullptr);
// Stages an explicit no-plan candidate, which holds no lease; the replaced candidate's lease goes as above.
void lifecycle_stage_no_placement_plan(uint64_t                  load_txn_id,
                                       const placement_kv_info & kv_info       = {},
                                       uint32_t                  model_n_layer = 0,
                                       ring_lease *              displaced_out = nullptr);
// Aborts the load's candidate and its probe placement; the candidate's lease goes as the stage's does.
void lifecycle_abort_placement_plan(uint64_t load_txn_id, ring_lease * displaced_out = nullptr) noexcept;

std::shared_ptr<const lifecycle_plan_snapshot> lifecycle_find_candidate_placement_plan(uint64_t load_txn_id) noexcept;
bool lifecycle_publish_placement_plan(
    uint64_t                                         model_id,
    uint64_t                                         load_txn_id,
    uint32_t                                         slot,
    uint64_t                                         slot_generation,
    uint64_t                                         actual_host_bytes,
    uint64_t                                         actual_device_bytes,
    bool                                             have_actual,
    std::shared_ptr<const lifecycle_plan_snapshot> * published_out = nullptr) noexcept;
std::shared_ptr<const lifecycle_plan_snapshot> lifecycle_find_placement_plan(uint64_t model_id, uint64_t load_txn_id);
std::shared_ptr<const lifecycle_plan_snapshot> lifecycle_select_placement_plan(uint64_t model_id,
                                                                               uint64_t load_txn_id,
                                                                               uint32_t slot,
                                                                               uint64_t slot_generation) noexcept;
void   lifecycle_erase_placement_plan(uint64_t model_id, uint64_t load_txn_id) noexcept;
size_t lifecycle_published_placement_plan_count_for_test() noexcept;
// The shutdown drain's take (th32 §3.3): moves one held lease out of a published or staged record, leaving the record,
// and names its owner, model 0 for a staged candidate. An empty lease means no record holds one. The caller drops the
// lease after this returns, with no lock held.
ring_lease lifecycle_take_ring_lease(uint64_t * model_id, uint64_t * load_txn_id) noexcept;
bool   lifecycle_replace_placement_plan(const std::shared_ptr<const lifecycle_plan_snapshot> & expected,
                                        const std::shared_ptr<const lifecycle_plan_snapshot> & replacement) noexcept;
// Whether two plans plan the same MMID workspaces: the one answer to "can the pools materialized for `a` serve `b`".
// It compares the plan-level validity, and per owner the device, depth, validity, secondary role, pool bytes and
// the whole slot geometry (moe_mmid_same_workspace_geometry). The runtime transaction's stable_mmid, the plan CAS's
// in-place rebind, the context bind's reconcile and the expert loan's assert all ask it.
bool   moe_mmid_same_workspace_plan(const placement_plan & a, const placement_plan & b) noexcept;
#if defined(GGML_SYCL_PRIVATE_TESTING)
void lifecycle_set_next_plan_publication_id_for_test(uint64_t next) noexcept;

// Runs `fn(ctx)` holding g_lifecycle_plan_mutex: the plan records' half of the lazy lock witness's control (th32 §11).
void lifecycle_plan_run_locked_for_test(void (*fn)(void *), void * ctx);

// The staged and published records that hold a ring lease (th32 §3.3's drain).
size_t lifecycle_plan_lease_count_for_test();

// Drops every staged and published record as static destruction would: out of the maps under the lock, destroyed
// after the unlock.
void lifecycle_plan_clear_for_test();
#endif

// The opt-out of the single-device planner's pin of routed host experts on a load that maps files:
// GGML_SYCL_MOE_PIN_HOST_EXPERTS=0 keeps them mapped. placement_pin_host_experts_enabled() is its one reader. It reads
// the environment on every call, so a plan made after the variable changes sees it, and ggml_check_sycl reports the
// value through it.
static constexpr const char * MOE_PIN_HOST_EXPERTS_ENV = "GGML_SYCL_MOE_PIN_HOST_EXPERTS";
bool                          placement_pin_host_experts_enabled();

// The opt-in spread placement of routed experts, off by default: GGML_SYCL_MOE_SPREAD_PLACEMENT=1 has the single-device
// planner walk the expert triplets rank-major over every block when they do not all fit, and plan host WEIGHT room for
// swaps. Each block then gets an equal share of the device slots when every triplet charges the same; the pack is the
// same first fit by bytes, so a mixed-quant pack, or one type carrying a PP-SOA alternate charge, gives the blocks
// whose triplets charge less more slots. A multi-device plan keeps the layer-first order.
// placement_moe_spread_enabled() is its one reader and reads the environment once; the backend hands the value to the
// planner as placement_kv_info::moe_spread and ggml_check_sycl reports it.
static constexpr const char * MOE_SPREAD_PLACEMENT_ENV = "GGML_SYCL_MOE_SPREAD_PLACEMENT";
bool                          placement_moe_spread_enabled();

// Compute placement plan for all model weights given a VRAM budget.
// tensor_inventory: vector of (name, src_size) pairs from model header.
// vram_budget: available VRAM bytes for weights.
// device_id: target device (for layout size calculation).
// n_experts: experts per MoE layer (0 for dense models).  When > 0,
//            MoE tensors (identified by _exps suffix) are split into
//            per-expert entries so each expert competes individually
//            for VRAM placement.
// Sorts by (priority ASC, layer_id ASC, dst_size DESC, expert_id ASC)
// and greedily packs into VRAM.  The mapping from tensor_usage to
// placement_priority is in unified-cache.cpp (requires common.hpp types).
// `envelope` is the authoritative source of the four declared
// llama_model_params capacity inputs (n_ctx / n_ubatch / n_seq_max /
// flash_attn_type), populated by the llama layer at model load via
// ggml_backend_sycl_set_placement_envelope().  May be NULL when the
// caller never set an envelope (legacy / test paths); the planner then
// falls back to inventory-derived sizing through `kv_info` only.
// Numeric KV cost still flows through `kv_info`, but `envelope` lets the
// planner annotate its log output with explicit source attribution and
// is the entry point for future planner decisions that need the raw
// envelope (n_seq_max, flash_attn_type) rather than the derived snapshot.
// `host_budget` is the host ledger's budget the plan records and is weighed
// against (th32 §4.2): a load passes host_ledger_budget(), the value its
// transaction stored, and a caller planning against another budget passes
// that one. The planner never reads the stored budget itself.
// `coverage_pin` is the lazy tables' coverage pin (th32 §3.3), the lease the
// caller holds across the planning: the planner reads the live block ring's
// bytes through it to decide which tables may be STORAGE. Null makes none
// STORAGE-eligible, so every table takes the HOST test (§4.3 step 4).
placement_plan compute_placement_plan(const std::vector<std::pair<std::string, size_t>> & tensor_inventory,
                                      size_t                                              vram_budget,
                                      int                                                 device_id,
                                      const placement_kv_info &                           kv_info,
                                      const ggml_sycl_placement_envelope *                envelope,
                                      int                                                 n_experts,
                                      size_t                                              host_budget,
                                      const ring_lease *                                  coverage_pin = nullptr);
placement_plan compute_placement_plan(const std::vector<placement_tensor_info> & tensor_inventory,
                                      size_t                                     vram_budget,
                                      int                                        device_id,
                                      const placement_kv_info &                  kv_info,
                                      const ggml_sycl_placement_envelope *       envelope,
                                      int                                        n_experts,
                                      size_t                                     host_budget,
                                      const ring_lease *                         coverage_pin = nullptr);

// P4.5: Compute multi-device placement plan for hybrid parallelism.
// Dense layers use layer parallelism (contiguous ranges per device, proportional to VRAM).
// MoE experts use expert parallelism (distributed across devices by Unsloth priority).
// Falls back to single-device compute_placement_plan() when only 1 device is provided.
//
// device_budgets: per-device VRAM budgets, sorted by device_id.
// tensor_inventory: vector of (name, src_size) pairs from model header.
// n_layers: total number of transformer layers in the model.
// mode: parallelism strategy (LAYER, EXPERT, or HYBRID).
// n_experts: experts per MoE layer (0 for dense models).  When > 0,
//            MoE tensors are split into per-expert entries for fine-grained
//            per-expert device assignment.
// host_budget: the host ledger's budget the plan records, as for
//            compute_placement_plan() above (th32 §4.2).
// coverage_pin: the lazy tables' coverage pin, as for compute_placement_plan()
//            above (th32 §3.3); the one-device delegation forwards it.
placement_plan compute_multi_device_plan(const std::vector<device_budget> &                  device_budgets,
                                         const std::vector<std::pair<std::string, size_t>> & tensor_inventory,
                                         int                                                 n_layers,
                                         multi_gpu_mode                                      mode,
                                         const placement_kv_info &                           kv_info,
                                         const ggml_sycl_placement_envelope *                envelope,
                                         int                                                 n_experts,
                                         size_t                                              host_budget,
                                         const ring_lease *                                  coverage_pin = nullptr);
// Recomputes MMID demand against updated planner capacity. If every owner fits
// the immutable published pools, retains their exact geometry/accounting.
// Otherwise publishes exact new geometry and checked accounting in `plan`.
// `reason`, when non-null, receives why a refusal happened (or OK on success).
bool replan_moe_mmid_workspaces_for_runtime(placement_plan &                           plan,
                                            const std::vector<placement_tensor_info> & tensor_inventory,
                                            int                                        n_expert_used,
                                            moe_mmid_runtime_reason *                  reason = nullptr) noexcept;

placement_plan compute_multi_device_plan(const std::vector<device_budget> &         device_budgets,
                                         const std::vector<placement_tensor_info> & tensor_inventory,
                                         int                                        n_layers,
                                         multi_gpu_mode                             mode,
                                         const placement_kv_info &                  kv_info,
                                         const ggml_sycl_placement_envelope *       envelope,
                                         int                                        n_experts,
                                         size_t                                     host_budget,
                                         const ring_lease *                         coverage_pin = nullptr);

void   unified_cache_set_planned_pp_pipeline_scratch_bytes(int device_id, size_t bytes);
size_t unified_cache_get_planned_pp_pipeline_scratch_bytes(int device_id);
// llama.cpp-479i: plan the per-context dense MMQ/MMVQ Q8_1 src1 buffer from the inventory's
// bytes-per-token (zone_scoped_maxima().mmq_src1_bytes_per_token) at n_ubatch. Folded into
// unified_cache_get_planned_runtime_zone_requirement(). False on overflow or a refused owner.
// llama.cpp-45qo: the inputs are `owner`'s own contribution (its model slot and slot generation, canonical contract
// 12.4), replacing what that owner stored before; another model live on the device keeps its own, the published plan
// is sized from the merge of the owners' inputs, and an owner's inputs leave with it (unified_cache_drop_planned_load_
// terms). The figure is validated on that merge BEFORE anything is stored. A rejected one overwrites the owner's
// earlier input for the buffer with 0 and raises its flag, keeping its n_ubatch. The buffer is sized from the owners
// whose figure was accepted, so the rejected owner contributes nothing and another live model's plan stays valid
// (llama.cpp-kpjw); the plan is marked invalid only when the accepted inputs themselves cannot be sized.
bool     unified_cache_set_planned_mmq_src1_scratch(int                  device_id,
                                                    lifecycle::SlotToken owner,
                                                    size_t               bytes_per_token,
                                                    uint32_t             n_ubatch);
size_t unified_cache_get_planned_mmq_src1_scratch_bytes(int device_id);
// Plans the per-context dense f16 dequant buffers (src0 copy + src1 copy) from the inventory maxima
// (zone_scoped_maxima().dequant_f16_weight_bytes / _src1_bytes_per_token) at n_ubatch, so the RUNTIME zone is sized
// for them: folded into unified_cache_get_planned_runtime_zone_requirement(). False on overflow or a refused owner.
// Owner-keyed and validated like the Q8_1 plan above, so one model's figures neither replace nor invalidate another
// live model's. `inputs.pairs` are the weights the oneDNN PP scratch is planned to supply, one per activation row width
// (path_scoped_maxima::dequant_f16_pairs): kept with the owner, and each counted at the n_ubatch a reader asks about,
// not the load's, wherever the device's oneDNN PP admission refuses that pair there (zone_dequant_f16_planned_at). The
// admission is the one the dense plan table holds, not a read of the zone: the fit and the plan-at-n_ubatch query read
// the one the last settle took, and the re-plan reads it with the ones open zone sizings will store, by the owner rule
// of zone_dequant_f16_planned_for_owner. That equals the zone's own admission only while no sizing is open.
bool     unified_cache_set_planned_dequant_f16_scratch(int                             device_id,
                                                       lifecycle::SlotToken            owner,
                                                       const zone_dequant_f16_inputs & inputs,
                                                       uint32_t                        n_ubatch);
// Both buffers' bytes together (what the RUNTIME zone requirement folds in), and each alone: the graph walk
// ensures each buffer at max(its own plan, the graph's demand).
size_t unified_cache_get_planned_dequant_f16_scratch_bytes(int device_id);
size_t   unified_cache_get_planned_dequant_f16_buffer_bytes(int device_id, bool src1);

// The dense scratch one backend context draws and claims: its own model's plan (llama.cpp-5ozz). The getters above
// answer the device's figures, the largest of each input over the models there, which can pair one model's activation
// row with another's weight: a set larger than any context needs.
struct planned_dense_scratch_plan {
    size_t   q8_bytes       = 0;
    size_t   f16_src0_bytes = 0;
    size_t   f16_src1_bytes = 0;
    uint32_t q8_n_ubatch    = 0;
    uint32_t f16_n_ubatch   = 0;
};

// The plan of the model backend context `context` published its n_ubatch for on `device_id`, at that model's planned
// n_ubatch. The device's figures for a context the table does not know, and on a device with one model, where the two
// are the same.
planned_dense_scratch_plan unified_cache_get_planned_context_dense_scratch(int device_id, uint64_t context);

// The scratch every context of a model draws for itself on `device_id`, over all the contexts the loads counted: each
// model's own plan times its contexts, summed over the models. The RUNTIME zone holds that sum. The requirement counts
// the dense buffers by halves (zone_requirement_dense_halves), `dense_models` is their whole sum, which the zone sizing
// grows the zone for where it is more, and the other two are sums.
struct planned_scratch_totals {
    size_t   mmq_src1     = 0;
    size_t   dequant_f16  = 0;
    size_t   dense_models = 0;
    size_t   host_scatter = 0;
    size_t   qwen4_gdn    = 0;
    uint32_t contexts     = 0;
};

// One read of the owner table: it takes the table's leaf mutex. What a plan made outside a load stored for the host
// scatter and the recurrent-layer scratch counts once.
planned_scratch_totals unified_cache_get_planned_scratch_totals(int device_id);
// The set each context of `model` draws on `device_id`, and the contexts its load counted.
zone_model_scratch     unified_cache_get_planned_model_scratch(int device_id, lifecycle::SlotToken model);
// The set backend context `context` draws, its own model's. The dense buffers are 0 for a context the table does not
// know, which draws the device's figures (unified_cache_get_planned_context_dense_scratch).
zone_scratch_set       unified_cache_get_planned_context_scratch(int device_id, uint64_t context);

// What one backend context's scratch backings hold now.
struct planned_scratch_held {
    uint64_t         context = 0;
    zone_scratch_set set;
};

// What of those sums the `count` contexts in `held` have drawn from the zone, each context's backings against its own
// model's plan (zone_model_scratch_drawn). `held` leaves out the context that asks, one of `model`'s, so its model's
// other contexts account for one share less than the load counted.
zone_scratch_totals unified_cache_planned_scratch_drawn(int                          device_id,
                                                        lifecycle::SlotToken         model,
                                                        const planned_scratch_held * held,
                                                        size_t                       count);
// llama.cpp-kpjw: re-derive both dense scratch plans when backend context `context` (its minted planned-scratch id)
// publishes `n_ubatch`. The runtime-context transaction calls it with the runtime n_ubatch (auto-ubatch picks it after
// load). llama.cpp-45qo: from `owner`'s own inputs, at the owner's planned n_ubatch, the largest of the values its live
// contexts last published. The context's own earlier value is replaced, so the auto-ubatch ladder's settle lowers what
// a losing rung raised, and another live context of the model keeps its own. Another live model's contribution is left
// as it is. `owner_n_ubatch` (optional) receives the owner's planned n_ubatch. False when the owner planned nothing on
// the device, when the owner's own figure for either buffer was rejected (its inputs for that buffer read 0, so it
// refuses while it is live; another owner's rejection does not refuse it), when the model has no room for another
// context's value (unified_cache_planned_dense_scratch_context_room), or when a figure overflows. The f16 figures at
// that n_ubatch count the owner's pair inputs where the device's oneDNN PP admission refuses their pair: the admission
// as the table holds it (the one the last settle took, and the ones open zone sizings will store), not a read of the
// zone. While no sizing is open that is the admission the op arm and the graph-entry walk read from the zone, so each
// op at that n_ubatch is supplied by the scratch or held by the plan. Takes the table's leaf mutex alone and looks up
// no cache: not to be called with the leaf mutex held.
bool     unified_cache_replan_planned_dense_scratch(int                  device_id,
                                                    lifecycle::SlotToken owner,
                                                    uint64_t             context,
                                                    uint32_t             n_ubatch,
                                                    uint32_t *           owner_n_ubatch);
// Remove backend context `context`'s published n_ubatch on `device_id` (the context is destroyed, releasing its hold)
// and re-derive its model's plan, which may fall: to the largest of the model's remaining live contexts, or to the
// load's n_ubatch when none is left. True when the context had published one.
bool     unified_cache_release_planned_dense_scratch_context(int device_id, uint64_t context);
// Whether backend context `context` can record a published n_ubatch for `owner` on `device_id`: it has one already,
// the model has room for another (planned_context_capacity contexts per model per device), or the model holds nothing
// there. The runtime-context transaction refuses a context without room by name rather than leave it out of the plan.
bool     unified_cache_planned_dense_scratch_context_room(int device_id, lifecycle::SlotToken owner, uint64_t context);
// The n_ubatch one half of the published plan is sized at (f16 false: the Q8_1 src1 half; true: the f16 dequant half):
// the largest of the owners' on the device whose figure for that half was accepted. Each owner's own value is the
// largest of its live contexts' last published values, or the load's when none is live.
uint32_t unified_cache_get_planned_dense_scratch_n_ubatch(int device_id, bool f16);
// Whether `owner`'s own figure for either half of the dense scratch plan on `device_id` was rejected, and which (either
// out may be null). Such an owner has no dense scratch planned, so the runtime-context transaction refuses its context
// by name (llama.cpp-kpjw: an overflowing figure must not become a small plan). Another owner's rejection is not this
// owner's. False when the owner holds nothing on the device.
bool     unified_cache_planned_dense_scratch_owner_rejected(int                  device_id,
                                                            lifecycle::SlotToken owner,
                                                            bool *               q8_rejected,
                                                            bool *               f16_rejected);
// The plan's total bytes at `n_ubatch` without changing the published plan (a probe asks this): the f16 half is each
// model's plan at `n_ubatch`, its pairs counted where the admission the table holds for the device refuses them there,
// merged as the publish merges the models' figures, for every context the loads counted, as the RUNTIME requirement
// counts it (zone_requirement_dense_halves). With `model`, that model's plan alone, for its contexts; one the table
// does not hold answers the device's. It reads the held admission alone, not the ones open zone sizings will store, so
// it matches the re-plan's figures at the same n_ubatch only while no sizing is open. Takes the owner table's leaf
// mutex, never the cache lock.
bool     unified_cache_planned_dense_scratch_bytes_at(int                  device_id,
                                                      uint32_t             n_ubatch,
                                                      size_t *             out,
                                                      lifecycle::SlotToken model = lifecycle::SlotToken());
// The model backend context `context` published for on `device_id`, empty when it has not.
lifecycle::SlotToken unified_cache_get_planned_context_model(int device_id, uint64_t context);
// llama.cpp-p6i0: the load's planned compute term, the bytes the scheduler's compute buffer occupies in the RUNTIME
// zone (zone_compute_term_bytes over the probe measure's chunks), a named RUNTIME consumer folded into
// unified_cache_get_planned_runtime_zone_requirement() so the zone is sized for the buffer before the weight pack.
// It is measured at the context and micro-batch the caller told the load (the training context and the auto
// ladder's bottom rung where it told none), so it is the planned term for that shape, not for every context. moua L6
// retires it into the FIRST_CONTEXT head slot.
// Owner-keyed (llama.cpp-ihk6, canonical contract 12.4): `owner` is the model slot and slot generation of the load
// that measured it, and the setter replaces that owner's term on the device. The getter answers the merge, the largest
// term of the owners on the device. False, storing nothing, for a device out of range, an owner that is not a model
// slot (buffer_owner_slot, no_model_slot), generation 0, or an owner older than the slot's current one
// (planned_load_terms::set).
// `contexts` is how many contexts the load measured the term over (the target, and an MTP head's draft when counted).
// Each draws its own scratch, so the requirement, the hold and the rung readers hold one set of the model's for each.
// Beside an announced draft with terms on the device it is stored as 1: the draft model has the speculative context, so
// the head's never opens (common_speculative_init_result).
bool     unified_cache_set_planned_compute_term(int                  device_id,
                                                lifecycle::SlotToken owner,
                                                size_t               bytes,
                                                uint32_t             contexts    = 1,
                                                size_t               nextn_bytes = 0);
// llama.cpp-9gah: the device next-n rows of a load that announces an MTP head, at the zone's block grain, merged over
// the owners like the compute term. The target context draws them after both compute buffers, so the zone is sized for
// them and, while no such buffer exists, unified_cache_note_runtime_request() adds them to the hold it answers. 0 with
// none. The held figure is the planned one until a buffer is noted allocated, and again once each is noted freed.
size_t   unified_cache_get_planned_nextn_dev_bytes(int device_id);
size_t   unified_cache_get_planned_nextn_dev_held_bytes(int device_id);
void     unified_cache_note_planned_nextn_dev(int device_id, bool allocated);
// The scratch the models live on the device plan for the contexts their loads counted and nobody has opened yet, an MTP
// head's draft context among them. Held the same way: a context's own hold covers what it has not drawn itself, and
// this covers the contexts that have no hold of their own yet, at each publish and release of a context. While a
// runtime-context transaction of `model` pauses it, to place its pools in the zone as it drops its own context's hold,
// `model`'s share is left out and every other model's stays held. Each pause is ended by one call with `pause` false.
size_t   unified_cache_get_planned_unopened_held_bytes(int device_id);
void     unified_cache_pause_planned_unopened_hold(int device_id, lifecycle::SlotToken model, bool pause);
size_t   unified_cache_get_planned_compute_term_bytes(int device_id);
// The micro-batch the planned compute term was measured at on the device, for the hold-spill fit to credit the term
// at that rung and below (placement_plan_compute_room), and to bound the credit of a rung without a record of its own
// under a placed micro-batch (zone_hold_fit_inputs::compute_room_measured_n_ubatch). Each load records the micro-batch
// it measured the term at (ggml_sycl_tensor_inventory::n_ubatch_measure) through zone_compute_term_n_ubatch_store,
// which documents the rule; the setter WARNs once when a store turns the record off. The getter answers 0 for none,
// for a record turned off, and for a device out of range.
void             unified_cache_set_planned_compute_term_n_ubatch(int device_id, uint32_t n_ubatch);
uint32_t         unified_cache_get_planned_compute_term_n_ubatch(int device_id);
// llama.cpp-p6i0: the load's planned state term, the bytes the context memory the probe measure placed on the
// device's plain buffer type occupies in the RUNTIME zone (the recurrent state: the real context allocates it there,
// RUNTIME-first and outside the compute scope, before the compute buffer, so a compute term alone does not hold the
// buffer). Folded into unified_cache_get_planned_runtime_zone_requirement() beside the compute term, keyed by owner
// and merged the same way, with the same refusals.
bool             unified_cache_set_planned_state_term(int device_id, lifecycle::SlotToken owner, size_t bytes);
size_t           unified_cache_get_planned_state_term_bytes(int device_id);
// Drops `owner`'s compute and state terms on every device and republishes the merge; every other owner's stay
// (llama.cpp-ihk6). Called where the owner ends: its load's rollback and its slot's release. True when something was
// dropped. noexcept, so the rollback calls it outside any try stage and no failed stage before it can skip it: it
// takes one leaf mutex and stores atomics, and allocates nothing. std::mutex::lock() is not itself noexcept, so a lock
// failure here terminates; that is acceptable because a leaf lock, under which nothing is called, can fail only on a
// self-deadlock.
bool             unified_cache_drop_planned_load_terms(lifecycle::SlotToken owner) noexcept;
// Whether the dense scratch at `n_ubatch` fits the RUNTIME zone's CAPACITY beside the other n_ubatch-independent
// planned consumers. Capacity, not free space: free space depends on which compute buffers are live, capacity is
// the fact the plan can be held to. `largest_ubatch` (optional) receives n_ubatch when it fits, else the largest
// multiple of 32 below it that does (0 when none). Each micro-batch is judged with the f16 copies the oneDNN PP scratch
// refuses at that micro-batch (unified_cache_planned_dense_scratch_bytes_at), so the auto-ubatch ladder judges a rung
// with the copies its prompt graphs draw. `needed` / `capacity` are optional diagnostics.
// Locks: it takes the dense plan table's leaf mutex (g_planned_load_terms.mutex) for its snapshot and releases it, then
// looks the device's cache up, which takes g_cache_rw_mutex shared, or exclusive to create the cache. So the caller
// holds neither: not the leaf, and not g_cache_rw_mutex in either mode (taking a std::shared_mutex again on a thread
// that holds it is undefined, shared included).
// `owner` is the model of the context asking. What must fit is its own plan at `n_ubatch` for each context its load
// counted and, beside it, the set each context of the other models on the device holds at its model's planned n_ubatch
// (llama.cpp-5ozz). An owner the table does not hold asks for the device's merged figures.
bool             unified_cache_dense_scratch_runtime_fit(int                  device_id,
                                                         uint32_t             n_ubatch,
                                                         size_t *             needed,
                                                         size_t *             capacity,
                                                         uint32_t *           largest_ubatch,
                                                         lifecycle::SlotToken owner);
// RUNTIME-zone bytes a spill-capable allocation must leave free for the planned dense scratch
// (zone_planned_scratch_hold_bytes). Published by the backend context that owns the buffers; zero when every
// planned buffer holds its plan. Forbid-spill requests are the claimants and are never held back.
// The hold records WHICH backend context published it, as a monotonic context id (unified_cache_mint_planned_
// scratch_owner; never an address, which a later context can reuse). A context that goes away releases only its
// own part (unified_cache_release_planned_scratch_hold returns false and changes nothing for a context that set
// none and owns nothing), so the teardown of one context cannot drop the hold another live context still depends on.
// The (bytes, owner) pair moves as one unit behind a mutex.
// The device's hold is the SUM of what each context last set (llama.cpp-5ozz): every context holds its own set, so a
// second context's publish adds its bytes and takes over the owner, and a release gives back only that context's
// bytes. `bytes` is the setting context's own part, `owner` the context whose ledger the hold now is. While a draft is
// announced the hold also has the draft's set, a part no context owns (unified_cache_hold_announced_draft_scratch).
uint64_t unified_cache_mint_planned_scratch_owner();
void     unified_cache_set_planned_scratch_hold(int device_id, size_t bytes, uint64_t owner);
// The bytes `owner` itself last set, 0 with none.
size_t           unified_cache_get_planned_scratch_hold_part(int device_id, uint64_t owner);
size_t   unified_cache_get_planned_scratch_hold(int device_id);
// The part of the hold that is not `model`'s: what the other models' contexts last set, what those models have still to
// open, and the set of an announced draft, before the hold has its part as after. A rung of `model`'s moves its own
// part alone (ggml_sycl_hold_plan_at).
size_t   unified_cache_get_planned_scratch_hold_of_others(int device_id, lifecycle::SlotToken model);
// llama.cpp-5ozz: adds the announced draft's set on `device_id` to the hold, and takes it away again with no
// announcement. The recorded owner does not change. unified_cache_clear_draft_announcement() drops it on every device.
// `between_read_and_store` is for a host test: it runs once, after the figure is read and before it is stored.
void             unified_cache_hold_announced_draft_scratch(int device_id, void (*between_read_and_store)() = nullptr);
void     unified_cache_get_planned_scratch_hold_state(int device_id, size_t * bytes, uint64_t * owner);
bool     unified_cache_release_planned_scratch_hold(int device_id, uint64_t owner);
// The scheduler compute-buffer requests the device has been asked for, PER RUNG (per n_ubatch): the largest one made
// while that rung's plan was the published one. A held-back request spills WHOLE, so the most the hold can push
// outside the arena is the hold plus the largest such request (zone_hold_fit_demand). The record is per rung and
// survives a publish, so a rung's verdict depends on that rung's own measurement and not on which other rungs ran
// before it; it is dropped with the owner. Requests before the first publish are load-time ones and are not
// recorded. `note` is the allocator's single take of the hold state per request: it records `bytes` when `record`
// (a SCHEDULER COMPUTE request, spill-capable: never a state-class buffer such as the recurrent state, which goes
// through the same buffer type) and returns the hold the caller decides with.
size_t       unified_cache_note_runtime_request(int device_id, size_t bytes, bool record);
// The most per-rung compute-request records the hold keeps for one owner (a ladder plus a descent is a handful). A
// constant of the header so a caller that sizes a buffer for them can static_assert against it.
constexpr size_t kHoldRungRecordLimit = 32;
// The owner's per-rung records, at most `cap` of them; returns how many were written.
size_t unified_cache_get_hold_rung_requests(int device_id, uint64_t owner, zone_hold_rung_request * out, size_t cap);
// The same ledger as the hold-fit sees it: every raw device row held on the device, a row still RELEASING included
// (its physical free has not happened, so it is not free memory), and in `*compute_live` the LIVE ones that are
// scheduler compute buffers (rows made by a request flagged as one, by origin: the rung's own bytes, which the
// realized check credits back). One registry pass, so the two figures are consistent with each other.
size_t       unified_cache_raw_device_held_bytes(int device_id, size_t * compute_live);
// The figure the raw-allocation gates compare for a device (zone-raw-gate.hpp): the device total, the arena
// reservation, the raw rows above, and the bytes in use outside this process's accounting when the device's first
// cache was made.
zone_raw_gate_inputs unified_cache_raw_gate_inputs(int device, sycl::queue & queue);
// The card's free memory WITHOUT the rung's own compute buffers, from the ledger and never a driver read after a
// release. A window's baseline (the free memory with no raw cache allocation held: `driver_free_now` plus the raw
// bytes held) is the MAXIMUM reading taken since the owner's last publish (a driver's credit for a freed buffer lags,
// and a lag only lowers a reading), and a publish opens a new window. The result is that baseline less the raw bytes
// that stay held without the rung: every raw row, a RELEASING one included, except (when `rung_live`, the realized
// check) the LIVE scheduler compute rows, which are the rung's own. Identity is by origin, so a raw row made after
// the epoch began that is not a scheduler compute buffer (the recurrent state) is persistent.
// Everything the registry does not hold is invisible to the ledger and each such consumer errs toward ADMITTING
// (another tenant arriving mid-window, the driver's own graph/JIT/oneDNN allocations); a stale-low first reading errs
// toward refusing until a later one repairs it.
size_t unified_cache_hold_free_before(int device_id, uint64_t owner, size_t driver_free_now, bool rung_live);
// The epoch's KV room snapshot (zone_kv_room_for_compute at the publish), and the n_ubatch of the epoch; 0 when the
// owner has no epoch. The realized check asks the same function the publish did, over the same room.
bool   unified_cache_get_hold_epoch(int device_id, uint64_t owner, uint32_t * n_ubatch, size_t * kv_room);
// Replaces the epoch's KV room and nothing else. A pinned -ub publishes once, BEFORE the memory module (the KV cache,
// the recurrent state) exists, so the room its epoch began with predates both; the context re-reads it once they exist
// and before the compute buffers are reserved. A no-op for another owner or before the first publish.
void         unified_cache_refresh_hold_epoch_kv_room(int device_id, uint64_t owner, size_t kv_room);
// How many calls of unified_cache_note_runtime_request the per-rung record cap (kHoldRungRecordLimit) refused for this
// owner: a call count, not a rung count, read by the host test only (production reports the first refusal as a WARN).
size_t       unified_cache_hold_rung_record_refusals(int device_id, uint64_t owner);
// A spill-capable RUNTIME request that the hold kept out of the zone, counted per device by where the buffer landed:
// `in_arena` is a placement in the arena's KV zone (the compute-buffer path tries it first), otherwise raw device
// memory outside the arena, which is what eats the driver headroom. The first one of each kind since the last take
// is a WARN naming the requester `tag` and the bytes: a hold-induced spill was silent. The owning context takes
// (and so resets) the counts at teardown and reports them with its [SCRATCH-STATS] lines; a take by any other
// context leaves them alone.
void         unified_cache_note_planned_hold_spill(int          device_id,
                                                   const char * tag,
                                                   size_t       bytes,
                                                   size_t       hold,
                                                   size_t       available,
                                                   bool         in_arena);

struct planned_hold_spill_totals {
    uint64_t raw_count       = 0;  // outside the arena, kept out of the RUNTIME zone by the hold
    size_t   raw_bytes       = 0;
    uint64_t raw_full_count  = 0;  // outside the arena because neither the RUNTIME zone nor the KV zone had room
    size_t   raw_full_bytes  = 0;
    uint64_t arena_count     = 0;  // in the arena's KV zone, kept out of the RUNTIME zone by the hold
    size_t   arena_bytes     = 0;
    uint64_t zone_full_count = 0;  // in the arena's KV zone because the RUNTIME zone was simply full
    size_t   zone_full_bytes = 0;
};

void         unified_cache_take_planned_hold_spills(int device_id, uint64_t owner, planned_hold_spill_totals * out);
// A publish starts a new epoch for the owner at `n_ubatch`: the spill counters since the previous publish are forgotten
// (the once-only WARN latches and the per-rung request records are not). `kv_room` is the KV-zone room a compute buffer
// could count on at this publish, kept so the realized check judges with the inputs the publish did. The
// runtime-context transaction calls this when it publishes, so what the get below reports is what THIS plan's own
// reserves did (a losing auto-ubatch rung's spills do not decide the next rung), and the totals the owner's teardown
// take reports are the finished context's own. A call by anyone but the hold's owner changes nothing.
void         unified_cache_begin_planned_hold_epoch(int device_id, uint64_t owner, uint32_t n_ubatch, size_t kv_room);
// A compute buffer the RUNTIME zone did not serve for want of room (not because the hold kept it out) and the KV zone
// took instead of raw device memory: counted, and warned about once per context.
void unified_cache_note_zone_full_kv_placement(int device_id, const char * tag, size_t bytes, size_t runtime_free);
// A compute buffer neither zone had room for, made in raw device memory outside the arena and not because the hold kept
// it out: counted (the realized check charges its rung as for a raw hold spill), and warned about once per context.
void         unified_cache_note_zone_full_raw_placement(int          device_id,
                                                        const char * tag,
                                                        size_t       bytes,
                                                        size_t       runtime_free,
                                                        size_t       kv_free);
void unified_cache_get_recent_planned_hold_spills(int device_id, uint64_t owner, planned_hold_spill_totals * out);

void   unified_cache_set_planned_onednn_scratchpad_bytes(int device_id, size_t bytes);
// The same plan stated as its two halves (the largest dequantized per-layer weight, and the activations half), which
// also sets the stored sum to their total. The halves are what the first reservation is sized to (llama.cpp-8ony);
// the reserve's own upward rewrite of the sum leaves them alone.
void   unified_cache_set_planned_onednn_scratchpad_pair(int device_id, size_t weights_bytes, size_t activations_bytes);
// The primitive-API weights+activations pair's own planned requirement,
// WITHOUT the Graph-scratch allocator's additive floor (llama.cpp-gwno
// round 3, spec-review finding 3). Two getters exist because they answer
// different questions and must not be used interchangeably:
//   - unified_cache_get_planned_onednn_scratchpad_bytes() (with-floor):
//     "how big must the ONEDNN zone actually be" -- used to size the real
//     physical zone (unified-cache.cpp's zone-capacity-raise site) and to
//     predict it for a pre-arena diagnostic (the "will this fit" WARN in
//     the tensor-inventory plan). Both need the floor included, because the
//     zone genuinely has to hold both consumers.
//   - unified_cache_get_planned_onednn_scratchpad_bytes_stored() (bare):
//     "what does the primitive-API pair alone need" -- used by
//     reserve_onednn_scratch's growth guard, which compares against
//     total_needed (weights_size + activations_size, itself never includes
//     the floor). Comparing that against the WITH-FLOOR getter is a
//     latent bug: the floor pads every read by >= GGML_SYCL_ONEDNN_GRAPH_ZONE_MB,
//     so the guard can read "already big enough" even when the pair's own
//     stored requirement is stale and needs raising -- the floor silently
//     absorbs the pair's growth signal instead of the guard ever recording
//     it. Every future caller of either getter must say, in a comment,
//     which question it is asking.
size_t unified_cache_get_planned_onednn_scratchpad_bytes(int device_id);
size_t unified_cache_get_planned_onednn_scratchpad_bytes_stored(int device_id);

// The SDPA shape (max query-head count per attention
// window class, the SWA window itself, ubatch size, context length) recorded
// alongside the scratchpad bytes above, feeding
// onednn_graph_scratch_zone_floor_bytes_swa()'s shape-derived floor (see
// unified-cache.cpp) -- the Graph-scratch request is proportional to
// n_head x n_ubatch x n_ctx for non-SWA layers and n_head x n_ubatch x
// min(n_ctx, n_swa + n_ubatch) for SWA layers -- a ubatch of n_ubatch
// queries against an n_swa-key sliding window spans n_swa + n_ubatch keys
// in total, GPU-verified -- not a single n_head x n_ctx term for every
// layer (an earlier
// version of this fix assumed every oneDNN-served layer's window was
// n_ctx). All-zero means "never planned for this device".
struct onednn_graph_scratch_planned_shape {
    uint32_t n_head_ctx_max = 0;
    uint32_t n_head_swa_max = 0;
    uint32_t n_swa          = 0;
    uint32_t n_ubatch       = 0;
    uint32_t n_ctx          = 0;
};

void                               unified_cache_set_planned_onednn_graph_scratch_shape(int      device_id,
                                                                                        uint32_t n_head_ctx_max,
                                                                                        uint32_t n_head_swa_max,
                                                                                        uint32_t n_swa,
                                                                                        uint32_t n_ubatch,
                                                                                        uint32_t n_ctx);
onednn_graph_scratch_planned_shape unified_cache_get_planned_onednn_graph_scratch_shape(int device_id);

// The one definition of the Graph scratch shape a load plans: the heads and the window from `kv_info`, and the context
// shape zone_plan_context_shape_for_envelope() gives from `kv_info` and the envelope's micro-batch. The shape sizes the
// ONEDNN zone the plan packs weights against, so a single-device stage publishes it before it sizes the zones, and the
// plan publishes it again from the same inputs; both plan builders take their context fields from it.
onednn_graph_scratch_planned_shape unified_cache_plan_onednn_graph_scratch_shape(
    const placement_kv_info &            kv_info,
    const ggml_sycl_placement_envelope * envelope);
// Records unified_cache_plan_onednn_graph_scratch_shape(kv_info, envelope) for `device_id` and returns it. The backend
// writes the planned shape nowhere else but the dry run, which puts back the value it read before it planned; a test
// may call the setter directly to stage a shape.
onednn_graph_scratch_planned_shape unified_cache_publish_planned_onednn_graph_scratch_shape(
    int                                  device_id,
    const placement_kv_info &            kv_info,
    const ggml_sycl_placement_envelope * envelope);

// The one definition of the oneDNN PP scratch pair a load plans into the ONEDNN zone (zone_onednn_pp_pair_plan over
// `maxima`): its activations half is sized at the micro-batch of the Graph scratch shape above, the one the Graph floor
// that shares the zone is sized at (the load's planning micro-batch when that shape names none). Both formula sites
// call it: the inventory intake, whose pair is the one the arena sizes the zone from, and the plan's host zone sizing,
// which reports it, so the two cannot size the zone differently.
zone_onednn_pp_pair unified_cache_plan_onednn_pp_pair(const path_scoped_maxima &           maxima,
                                                      const placement_kv_info &            kv_info,
                                                      const ggml_sycl_placement_envelope * envelope);

// llama.cpp-oyfl: the non-flash-attention batched mul_mat scratch floor.
//
// When flash attention is off (or resolves off at runtime), each layer's
// attention runs through ggml_sycl_mul_mat_batched_sycl() (ggml-sycl.cpp)
// twice per layer: KQ = mul_mat(K, Q), then KQV = mul_mat(V, softmax(KQ)).
// Both calls stage their non-f16 operand into an f16 buffer via
// scoped_unified_queue_temp, a transient allocation shaped by
// ggml_sycl_transient_device_intent() (common.hpp): on the calling thread's
// COMPUTE path (not recording a command graph -- the common case for this
// dispatch), that constraint sets prefer_vram_zone = SCRATCH; while recording,
// it takes the GRAPH_TMP shape instead and does not name SCRATCH at all (see
// that function's own comment for why the two shapes must not be conflated).
// This formula models the COMPUTE-path demand. Unlike the oneDNN Graph-scratch
// floor above, this path is independent of
// GGML_SYCL_DNNL -- it is the native SYCL/oneMath batched path, so this
// declaration and its implementation are unconditional.
//
// The KQV call's staged operand is kq_soft_max, shaped
// [n_kv, n_ubatch, n_head] -- at long context this dominates the KQ call's
// staged Q operand ([head_dim, n_ubatch, n_head]), so the formula keeps only
// this term, accepting an under-count at a short context, where the Q operand
// can be the larger and both are small. n_ctx stands in for n_kv the same way the oneDNN floor above uses
// it for ne11: the planned/runtime context length is the worst-case n_kv a
// layer's attention will ever see, and it is what every call site has on
// hand. All-zero means "never planned for this device".
//
// llama.cpp-rqak: n_head here is the ALL-LAYERS query-head maximum
// (ggml_sycl_tensor_inventory::n_head_all_max / placement_plan::
// planner_n_head_all_max), eligibility ignored -- deliberately NOT the oneDNN
// sibling struct's per-window-class, oneDNN-ELIGIBLE-only maxima
// (onednn_graph_scratch_planned_shape::n_head_ctx_max/n_head_swa_max
// above). This path (ggml_sycl_mul_mat_batched_sycl(), the native
// SYCL/oneMath batched route) runs on EVERY attention layer when flash
// attention is off, regardless of whether that layer is eligible for the
// oneDNN SDPA route, so it needs the true all-layers maximum -- the two
// per-class fields can both be 0 for a model where every layer is
// oneDNN-ineligible (e.g. a DeepSeek-V3-class model, D=576), which would
// leave that model's non-FA scratch demand unguarded.
struct nonfa_attn_scratch_planned_shape {
    uint32_t n_head   = 0;
    uint32_t n_ubatch = 0;
    uint32_t n_ctx    = 0;
};

void                             unified_cache_set_planned_nonfa_attn_scratch_shape(int      device_id,
                                                                                    uint32_t n_head,
                                                                                    uint32_t n_ubatch,
                                                                                    uint32_t n_ctx);
nonfa_attn_scratch_planned_shape unified_cache_get_planned_nonfa_attn_scratch_shape(int device_id);

// Whether a load on the device said its context runs without flash attention (the placement envelope's DISABLED): its
// SCRATCH default is then zone_scratch_default_bytes' fitted zone. A load publishes true with its inventory, ahead of
// the ensure that sizes the zones, and never false, since a model still loaded may need it; a failed load and the last
// release put the earlier value back (load_published_terms).
void unified_cache_set_planned_flash_attn_off(int device_id, bool off);
bool unified_cache_get_planned_flash_attn_off(int device_id);

// The formula itself, exported (unlike onednn_graph_scratch_zone_floor_bytes()
// above, which is file-static and reached only through its test wrapper):
// ggml_backend_sycl_set_runtime_context() (ggml-sycl.cpp) calls this directly
// from a different translation unit to decide whether the SCRATCH zone the
// arena already reserved can hold a given (n_head, n_ubatch, n_ctx) shape's
// staging demand, so it cannot be a private helper the way the
// oneDNN sibling is. A host-only test calls it directly too -- no separate
// ggml_sycl_test_* wrapper is needed.
//
// GGML_SYCL_NONFA_ATTN_SCRATCH_MB overrides the formula the same way
// GGML_SYCL_ONEDNN_GRAPH_ZONE_MB overrides the oneDNN floor: an explicit
// non-negative value always wins.
//
// The c=3 concurrency factor is MEASURED from the llama.cpp-oyfl repro log's
// own SCRATCH_ZONE occupancy at the moment of failure -- not carried over by
// analogy from the oneDNN floor's c=1.5 (an earlier version of this formula
// did exactly that, and it under-covered the repro). It is inferred from
// ONE repro's zone-state snapshot, not fit to several independent hardware
// measurements the way the oneDNN c=1.5 was (five captures, llama.cpp-0oxf
// comment c-xcop). See the derivation comment on
// unified_cache_nonfa_attn_scratch_demand_bytes()'s definition
// (unified-cache.cpp) for the exact log lines and arithmetic, and for what
// moving this constant in either direction actually costs.
size_t unified_cache_nonfa_attn_scratch_demand_bytes(uint32_t n_head, uint32_t n_ubatch, uint32_t n_ctx);

// llama.cpp-pvjr: the empirical outside-arena reserve the runtime-context
// guard adds on top of the demand formula above before comparing against
// live device free memory (see unified_cache_nonfa_attn_scratch_fits_headroom()
// below). Decided from a two-round hardware bracketing sweep on both discrete
// cards -- see the derivation comment on this constant's definition
// (unified-cache.cpp) for the exact measured brackets. EMPIRICAL, not a
// modeled worst case: it absorbs the oneDNN scratch overflow, the batched-F16
// src1 staging buffer, and llama.cpp-k1ev's still-unexplained extra
// outside-arena consumption on the B50, over the measured range only.
size_t unified_cache_nonfa_attn_outside_arena_reserve_bytes();

// The guard's own fit/refuse predicate, pulled out as a pure function (no
// device access) so a host-only test can pin it directly: fits iff
// demand_bytes + the reserve <= free_bytes, where the reserve is
// zone_nonfa_outside_reserve_bytes() of the figure above and of the SCRATCH
// zone's capacity (llama.cpp-ni7y), computed without overflowing size_t (a demand_bytes so large
// that adding the reserve would wrap is treated as "does not fit" rather
// than silently wrapping to a small sum that would otherwise read as
// fitting).
bool unified_cache_nonfa_attn_scratch_fits_headroom(size_t demand_bytes, size_t free_bytes, size_t scratch_zone_bytes);

// The inverse of unified_cache_nonfa_attn_scratch_fits_headroom()'s
// own comparison: returns (free_bytes - reserve), clamped to 0, i.e.
// the largest demand that still fits when free_bytes >= reserve. Below
// the reserve the clamp also returns 0 even though NOTHING fits there,
// not even a zero-byte demand -- so a 0 capacity means "nothing fits"
// whenever free_bytes < reserve, and only at free_bytes == reserve
// does it mean "exactly a zero-byte demand fits" (unreachable from
// the real formula, whose demand is positive for any n_ctx >= 1). The
// two functions must move together -- a caller deriving this capacity
// by hand (free_bytes > reserve ? free_bytes - reserve : 0) instead
// of calling this function risks drifting from fits_headroom() if the
// reserve or the comparison ever changes; this function exists so there
// is exactly one place that can drift.
size_t unified_cache_nonfa_attn_scratch_headroom_capacity_bytes(size_t free_bytes, size_t scratch_zone_bytes);

// True when GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0 is set -- an explicit,
// deliberate "disable this guard entirely" request, distinct from an unset
// var (which falls through to the formula) and from any other override
// value (which replaces the formula's own demand but is still checked
// against headroom). The guard must return true (allow) as soon as this is
// true, before computing or comparing anything -- 0 + reserve compared
// against free would otherwise refuse any card with less than the reserve
// free, which is not what "disable" means. Exported as a thin wrapper (not
// the memoized env accessor itself, which is file-static in
// unified-cache.cpp) so ggml-sycl.cpp, a different translation unit, can
// call it.
bool unified_cache_nonfa_attn_scratch_guard_disabled();

// Inverse of the demand formula above: the largest n_ctx whose modeled
// demand still fits within `capacity_bytes`, rounded down to a multiple of
// 256 (same rounding convention as the KV-side
// ggml_sycl_largest_fitting_n_ctx()). Returns 0 when n_head or n_ubatch is 0
// (the formula is undefined -- avoids a division by zero rather than
// returning a meaningless large number). `capacity_bytes` is a plain byte
// budget, not necessarily a zone's own capacity -- llama.cpp-pvjr's caller
// passes (live free memory - the outside-arena reserve above), so the
// parameter is named generically rather than after any one caller's source.
uint32_t unified_cache_largest_fitting_n_ctx_for_nonfa_attn_scratch(size_t   capacity_bytes,
                                                                    uint32_t n_head,
                                                                    uint32_t n_ubatch);

#if GGML_SYCL_DNNL
// llama.cpp-0oxf: test-only hooks for onednn_graph_scratch_alloc()'s DIRECT
// allocation-exhausted path. Deliberately ALWAYS compiled (not gated behind a
// _TESTING build variant like GGML_SYCL_PRIVATE_TESTING or
// GGML_SYCL_RETAINED_PUBLICATION_TESTING) -- those require recompiling
// ggml-sycl as a separate object-library target (see the ggml-sycl-q1-route-
// test-objects/ggml-sycl-lifecycle-private-carrier pattern in
// ggml/src/ggml-sycl/CMakeLists.txt), which is out of scope for this fix. All
// three are single atomics consulted only inside the already-exceptional
// DIRECT-allocation-exhausted branch; every production run leaves them at
// their default ("off"), so the runtime cost is one relaxed/acquire atomic
// load in a path that should never execute at all.
//
// llama.cpp-0oxf: being always-compiled is not the same as being always-
// CALLABLE -- the two setters below are no-ops unless the calling process
// has GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS=1 set (checked
// once per process, see onednn_graph_scratch_test_hooks_enabled() in
// unified-cache.cpp), so nothing running in a production process can flip
// force_direct_alloc_fail or suppress_abort by calling these exported
// symbols. Only the GPU test's own ctest registration
// (tests/CMakeLists.txt) sets that env var, via ENVIRONMENT.
//
// Forces the next `count` DIRECT unified_alloc() attempts inside
// onednn_graph_scratch_alloc() to fail WITHOUT touching the GPU, so a test
// can drive the allocator to its abort decision deterministically instead of
// needing genuine VRAM exhaustion. Pass 2 to fail both the initial attempt
// and the drain-and-retry.
void ggml_sycl_test_onednn_graph_scratch_force_direct_alloc_fail(uint32_t count);
// While suppressed, the point that would otherwise call GGML_ABORT() instead
// logs the identical ERROR message, latches the "triggered" flag below, and
// returns nullptr -- letting a test observe "this would have aborted"
// without crashing the test process. Off by default: real production
// behaviour is to abort. Setting `suppress=true` also clears any latched
// "triggered" flag from a previous use.
void ggml_sycl_test_onednn_graph_scratch_suppress_abort(bool suppress);
// True if the abort path was reached since the last call to this function,
// which resets it to false (a single-shot latch, like a "consumed" event).
bool ggml_sycl_test_onednn_graph_scratch_abort_triggered();

// llama.cpp-c6ah: RED arm inside the GREEN binary. While forced,
// onednn_graph_scratch_free()'s park site SKIPS ARMING the marker-kernel
// completion flag for any entry parked while this is set (flag_slot stays
// -1), so onednn_graph_scratch_pool_entry_release_complete()'s
// flag_slot == -1 fallback runs its query against a genuinely UNWATCHED
// event -- which behaves like the real pre-fix code path: it blocks for
// real (a bare command_execution_status query on an unwatched
// device-kernel event blocks on a queue that carries profiling, confirmed
// on hardware, both cards; see event_complete()'s own comment). An earlier
// version of this hook instead short-circuited the completion CHECK to
// query release_event directly regardless of whether a flag had been
// armed; that design was abandoned because it queried a WATCHED event,
// and a later measurement traced the anomaly that made this hook's own
// evidence look contradictory back to the host_task-based watcher design
// itself, not to the bare query -- see onednn_graph_scratch_pool_entry::flag_slot's
// own comment for the full history. A test uses this hook to demonstrate
// what the fix replaced: with the hook forced (set before the park, i.e.
// before the onednn_graph_scratch_free() call that would otherwise arm
// the flag), requesting a size an in-flight entry occupies waits for that
// entry's release instead of skipping it; with the hook off (the
// default), it does not. Off by default, like every hook in this block; a
// no-op unless GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS=1 is set (see
// onednn_graph_scratch_test_hooks_enabled() in unified-cache.cpp).
void ggml_sycl_test_onednn_graph_scratch_force_blocking_pool_check(bool force);

// Host-testable wrapper around onednn_graph_scratch_zone_floor_bytes(), which
// has internal (file-static) linkage. Pure function, no device/backend state
// -- reads GGML_SYCL_ONEDNN_GRAPH_ZONE_MB the same way the real call site
// does, memoized on first call within the process (set the env var before
// the first call in a test). Backward-compat, no-SWA form: delegates to the
// 3-arg static overload (onednn_graph_scratch_zone_floor_bytes()), which
// itself delegates into the window-aware _swa formula with an empty SWA
// class -- not directly to the _swa wrapper below.
size_t ggml_sycl_test_onednn_graph_scratch_zone_floor_bytes(uint32_t n_head, uint32_t n_ubatch, uint32_t n_ctx);
// llama.cpp-o3a0: host-testable wrapper around the window-aware
// onednn_graph_scratch_zone_floor_bytes_swa(), same internal-linkage/
// memoization caveats as the wrapper above. `direct_cap` bounds the floor as the zone's own reading does; 0 is no
// cap known, the formula.
size_t ggml_sycl_test_onednn_graph_scratch_zone_floor_bytes_swa(uint32_t n_head_ctx_max,
                                                                uint32_t n_head_swa_max,
                                                                uint32_t n_swa,
                                                                uint32_t n_ubatch,
                                                                uint32_t n_ctx,
                                                                size_t   direct_cap);
#endif
void     unified_cache_set_planned_pp_moe_onednn_scratch(int      device_id,
                                                         size_t   weight_slot_bytes,
                                                         size_t   activation_slot_bytes,
                                                         size_t   output_slot_bytes,
                                                         uint32_t ring_depth);
size_t   unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(int device_id);
size_t   unified_cache_get_planned_pp_moe_onednn_activation_slot_bytes(int device_id);
size_t   unified_cache_get_planned_pp_moe_onednn_output_slot_bytes(int device_id);
size_t   unified_cache_get_planned_pp_moe_onednn_scratch_bytes(int device_id);
uint32_t unified_cache_get_planned_pp_moe_onednn_ring_depth(int device_id);

// llama.cpp-u1bb: which ubatch-scaled ring slots live in the shared KV zone,
// placed there by the runtime-context transaction because the RUNTIME zone could
// not also hold them. reserve_pp_moe_onednn_scratch() allocates each slot from
// its zone on every call, and the RUNTIME zone requirement counts only the
// slots that stay in RUNTIME. What the ring physically holds in the KV zone is
// unified_cache_get_pp_moe_onednn_kv_zone_bytes_held(), not these flags: a
// model load resets them while a previous context's ring may still exist.
void unified_cache_set_planned_pp_moe_onednn_kv_zone_slots(int device_id, bool activation, bool output);
bool unified_cache_get_planned_pp_moe_onednn_activation_in_kv_zone(int device_id);
bool unified_cache_get_planned_pp_moe_onednn_output_in_kv_zone(int device_id);

// Bytes of one activation and one output scratch row, and the expert counts,
// carried from the loader (src/llama-model.cpp's ggml_sycl_tensor_inventory)
// so the runtime-context transaction can re-plan the ring for the context's
// own micro-batch -- the load-time plan above is sized for the load's
// micro-batch, not whatever n_ubatch the context is actually created with.
// The slots hold the rows the packed scratch can need, which depend on the
// expert counts as well as the micro-batch. 0 = no MoE prompt ring planned (a
// dense model).
void     unified_cache_set_planned_pp_moe_onednn_row_bytes(int      device_id,
                                                           size_t   activation_bytes_per_row,
                                                           size_t   output_bytes_per_row,
                                                           uint32_t n_expert,
                                                           uint32_t n_expert_used);
size_t   unified_cache_get_planned_pp_moe_onednn_activation_bytes_per_row(int device_id);
size_t   unified_cache_get_planned_pp_moe_onednn_output_bytes_per_row(int device_id);
uint32_t unified_cache_get_planned_pp_moe_onednn_n_expert(int device_id);
uint32_t unified_cache_get_planned_pp_moe_onednn_n_expert_used(int device_id);

// The n_ubatch the CURRENTLY PLANNED activation/output slots above were sized
// for -- distinct from the loader's inventory.n_ubatch (always 512 today):
// this one tracks whatever the runtime-context transaction last re-planned
// the ring for, so a repeated transaction at the same n_ubatch can tell
// "already planned for this" from "must re-plan", making the re-plan
// idempotent.
void     unified_cache_set_planned_pp_moe_onednn_n_ubatch(int device_id, uint32_t n_ubatch);
uint32_t unified_cache_get_planned_pp_moe_onednn_n_ubatch(int device_id);

// The n_ubatch the LOAD sized the ring and its RUNTIME zone for: the load's planning micro-batch, or the explicit
// micro-batch it placed. The load's two ring publishes write it beside the planned n_ubatch above (the inventory intake
// and ggml_sycl_publish_load_ubatch_scratch), and no runtime context transaction does, so it still says what the zone
// was sized for after a context re-planned the ring. Every context no larger keeps that ring
// (pp_moe_onednn_context_ring_n_ubatch, moe-scratch-admission.hpp). A term of the ring's group in
// load_published_terms: a failed load puts it back, and the last release clears it to 0, which keeps every context's
// own micro-batch.
void     unified_cache_set_planned_pp_moe_onednn_load_n_ubatch(int device_id, uint32_t n_ubatch);
uint32_t unified_cache_get_planned_pp_moe_onednn_load_n_ubatch(int device_id);

// Slot sizes the ring needs for `n_ubatch`, from the per-row bytes and expert
// counts above: the slots `pp_moe_onednn_slots_at()` (moe-scratch-admission.hpp)
// gives, the helper the ring's admission and the explicit micro-batch's room
// size their slots with, so the three cannot size a slot differently. Returns
// false (leaving the output params untouched) when the per-row bytes are 0
// (dense model, no ring planned), the expert counts are 0, or the
// multiply/align would overflow.
bool unified_cache_pp_moe_onednn_slots_for_ubatch(int      device_id,
                                                  uint32_t n_ubatch,
                                                  size_t * activation_slot_bytes,
                                                  size_t * output_slot_bytes);

// Inverse of the sizing above: the largest n_ubatch, a multiple of 32 (llama's
// BLAS minimum), whose whole ring fits capacity_bytes: ring_depth times the
// weight slot plus the two slots `pp_moe_onednn_slots_at` gives for it. Found
// by bisection, which the slots' never shrinking with the micro-batch allows.
// Returns 0 when not even 32 rows fit, or the inputs are degenerate
// (ring_depth 0, both per-row terms 0, or no experts or none used).
uint32_t unified_cache_largest_fitting_n_ubatch_for_pp_moe_onednn(size_t   capacity_bytes,
                                                                  size_t   weight_slot_bytes,
                                                                  size_t   activation_bytes_per_row,
                                                                  size_t   output_bytes_per_row,
                                                                  uint32_t n_expert,
                                                                  uint32_t n_expert_used,
                                                                  uint32_t ring_depth);

// These four figures are a HARD CAP, not a starting size. Before asking the
// cache for scratch, run the request through `pp_moe_onednn_admit_scratch`
// (moe-scratch-admission.hpp) and refuse on rejection; never pass
// max(planned, required), which grows a zone the planner already budgeted.
// reserve_pp_moe_onednn_scratch enforces the same cap on its own entry.

// Per-device planned MoE CONTROL pool requirement. Unlike the scratch figures
// above -- which ggml-sycl.cpp publishes from the tensor inventory -- this one
// is published by populate_host_zone_sizing, so the geometry is computed in
// exactly one place. A second computation site is the failure mode the oneDNN
// scratchpad comment in ggml-sycl.cpp warns about: two sites sizing one zone
// that disagree silently when only one is changed.
void unified_cache_set_planned_moe_control_requirement(int device_id, const moe_control_requirement & requirement);
moe_control_requirement unified_cache_get_planned_moe_control_requirement(int device_id);

// llama.cpp-cre6: the per-context device scratch the host-expert MoE result scatter copies its compact block into
// before one kernel places the rows (moe_host_scatter_scratch_bytes: a decode gate/up pair's rows, capped at one
// kernel launch). Published by populate_host_zone_sizing beside the CONTROL requirement, folded into
// unified_cache_get_planned_runtime_zone_requirement(), and claimed whole when the runtime-context transaction
// publishes. It does not follow n_ubatch: a larger flush goes through it in chunks. `owner` is the load the plan is
// made for (placement_kv_info::load_owner): each of its contexts claims its own, a model live beside it keeps its term,
// and the term leaves with its owner (unified_cache_drop_planned_load_terms). With none, a plan made outside a load,
// the device keeps one value, which the next such plan replaces. The getter answers that owner's, or that value.
void   unified_cache_set_planned_moe_host_scatter_scratch_bytes(int                  device_id,
                                                                size_t               bytes,
                                                                lifecycle::SlotToken owner = lifecycle::SlotToken());
size_t unified_cache_get_planned_moe_host_scatter_scratch_bytes(int                  device_id,
                                                                lifecycle::SlotToken owner = lifecycle::SlotToken());

// llama.cpp-p1ia: the per-context device scratch of the fused Qwen4 recurrent-layer stages
// (qwen4_gdn::planned_scratch_bytes), 0 without such a layer on the device or with the fused decode switch off.
// Published by publish_qwen4_gdn_scratch_term with every plan, folded into
// unified_cache_get_planned_runtime_zone_requirement(), and claimed whole when the runtime-context transaction
// publishes; a recorded graph bakes in its address, so it never grows. Kept by `owner` like the scatter scratch.
void   unified_cache_set_planned_qwen4_gdn_scratch_bytes(int                  device_id,
                                                         size_t               bytes,
                                                         lifecycle::SlotToken owner = lifecycle::SlotToken());
size_t unified_cache_get_planned_qwen4_gdn_scratch_bytes(int                  device_id,
                                                         lifecycle::SlotToken owner = lifecycle::SlotToken());

// The MoE MMID workspace's device pools whose owner is the device, in bytes: the pools a context allocates from the
// RUNTIME zone and holds from its creation to its teardown. publish_moe_mmid_device_pool_term publishes them with every
// plan, from the pools the plan settled on (0 for a plan that holds none, rejected one, or put no owner on the device),
// and unified_cache_get_planned_runtime_zone_requirement() folds them in, so the zone the experts are packed beside
// already holds them. A plan publishes after it packs; the load's next pass sizes the zones before it packs again.
void   unified_cache_set_planned_moe_mmid_device_pool_bytes(int device_id, size_t bytes);
size_t unified_cache_get_planned_moe_mmid_device_pool_bytes(int device_id);

// The MoE batched MMVQ scratch bound the SCRATCH zone is sized to hold (zone_scratch_zone_plan): every expert op's Q8_1
// activations and ids at the context's micro-batch (placement_plan::moe_mmvq_scratch_bytes). populate_host_zone_sizing
// publishes it with every plan, 0 for a model with no admitted expert op or a bound that overflows. A context's runtime
// transaction raises it to its own micro-batch's figure and never lowers it (the raise answers the figure now
// published); the next ensure of the arena's zones reads it.
void   unified_cache_set_planned_moe_mmvq_scratch_bytes(int device_id, size_t bytes);
size_t unified_cache_raise_planned_moe_mmvq_scratch_bytes(int device_id, size_t bytes);
size_t unified_cache_get_planned_moe_mmvq_scratch_bytes(int device_id);

// The RUNTIME zone's requirement for one device: this function fills every zone_runtime_terms field from the terms as
// published now, and zone_runtime_requirement() adds them, each addition checked: a field left unfilled here adds 0.
// Returns false without writing *out when the device's MoE CONTROL requirement could not be computed or when the sum
// would wrap, so an unsizable plan never silently becomes a smaller RUNTIME zone.
bool unified_cache_get_planned_runtime_zone_requirement(int device_id, size_t * out);

// The terms the placement planners publish for a device while they compute a plan (populate_host_zone_sizing(),
// publish_moe_host_scatter_term(), publish_qwen4_gdn_scratch_term() and publish_moe_mmid_device_pool_term()): the MoE
// CONTROL requirement, the MoE host scatter scratch, the Qwen4 recurrent-layer scratch and the MoE MMID workspace's
// device pools, all in the RUNTIME zone's requirement, the oneDNN Graph
// and non-FA attention scratch shapes, which floor zones the same ensure sizes, and the MoE batched MMVQ scratch bound,
// which raises the SCRATCH zone. A plan that is computed and then discarded publishes nothing, so a caller that may
// discard one takes this snapshot before it plans and restores it when it does. Each setter stores what its getter
// reads, so the restore is exact. A term the planners start to publish is added here, not at a caller. It lives beside
// the getters and setters it calls, so a test that links the cache without the backend checks the restore against the
// cache's own state. `owner` is the load the plans are made for, whose own scatter and recurrent-layer terms these are
// (placement_kv_info::load_owner), none for plans made outside a load.
struct planner_published_terms {
    lifecycle::SlotToken               owner{};
    onednn_graph_scratch_planned_shape graph{};
    nonfa_attn_scratch_planned_shape   nonfa{};
    moe_control_requirement            control{};
    size_t                             scatter   = 0;
    size_t                             moe_mmvq  = 0;
    size_t                             mmid_pool = 0;
    size_t                             qwen4_gdn = 0;

    static planner_published_terms snapshot(int device, lifecycle::SlotToken owner = lifecycle::SlotToken());
    void                           restore(int device) const;
};

// The device-wide terms a model load publishes for a device as it plans, with the planners' (planner): the PP pipeline
// scratch; the PP MoE oneDNN ring's slots and depth, which of its slots the KV zone holds, and the row bytes, expert
// counts and micro-batch it is re-planned from; the oneDNN scratchpad pair with its stored sum, which the pair's
// reserve raises on its own; and the zone plan (the pair plan and the Graph floor the zone ensure stores on the
// device's cache, unified_cache::onednn_zone_plan_), which the pair bound and the Graph room
// a context check reads are derived from. Each model on the device plans with these, and every load overwrites them,
// so a load that fails puts back what it published (load_published_record). The terms keyed by the load's owner are
// not here (they leave with their owner, unified_cache_drop_planned_load_terms), nor is the compute term's
// micro-batch, which is sticky by design and which every load records at the same planning value, nor the DIRECT
// Graph-scratch cap's budget snapshot, which describes the arena as it stands: a failed load that rebuilt the arena
// leaves the rebuilt arena in place, and the snapshot it stored at that rebuild is the one that arena's cap is derived
// from. Each setter stores what its getter reads, so a restore is exact, but for the zone plan: it describes a
// zone the failed load may have changed, so it goes back as zone_onednn_plan_keep_short of the prior plan over the
// zone as it is then. The terms fall in groups (load_published_group), each the terms one publisher writes together,
// and a restore puts back whole groups, so no group holds part of one publisher's terms and part of another's.
enum load_published_group : uint32_t {
    LOAD_PUBLISHED_GROUP_PIPELINE    = 1u << 0,  // the PP pipeline scratch
    LOAD_PUBLISHED_GROUP_RING        = 1u << 1,  // the ring's slots and depth, its KV-zone slots and both micro-batches
    LOAD_PUBLISHED_GROUP_RING_ROWS   = 1u << 2,  // the row bytes and expert counts the ring is re-planned from
    LOAD_PUBLISHED_GROUP_ONEDNN_PAIR = 1u << 3,  // the oneDNN scratchpad pair's two halves
    LOAD_PUBLISHED_GROUP_ONEDNN_SUM  = 1u << 4,  // the pair's stored sum
    LOAD_PUBLISHED_GROUP_GRAPH       = 1u << 5,  // the planners' oneDNN Graph scratch shape
    LOAD_PUBLISHED_GROUP_NONFA       = 1u << 6,  // the planners' non-FA attention scratch shape
    LOAD_PUBLISHED_GROUP_CONTROL     = 1u << 7,  // the planners' MoE CONTROL requirement
    LOAD_PUBLISHED_GROUP_SCATTER     = 1u << 8,  // the planners' MoE host scatter scratch
    LOAD_PUBLISHED_GROUP_ZONE_PLAN   = 1u << 9,  // the plan the device's cache stores for its ONEDNN zone
    // the planners' MoE batched MMVQ scratch bound
    LOAD_PUBLISHED_GROUP_MOE_MMVQ    = 1u << 10,
    LOAD_PUBLISHED_GROUP_MOE_MMID    = 1u << 11,  // the planners' MoE MMID workspace device pools
    LOAD_PUBLISHED_GROUP_QWEN4_GDN   = 1u << 12,  // the planners' Qwen4 recurrent-layer scratch
    LOAD_PUBLISHED_GROUP_FLASH_ATTN  = 1u << 13,  // whether a load said flash attention is off
    LOAD_PUBLISHED_GROUP_ALL         = (1u << 14) - 1,
};

struct load_published_terms {
    size_t                  pp_pipeline           = 0;
    size_t                  ring_weight           = 0;
    size_t                  ring_activation       = 0;
    size_t                  ring_output           = 0;
    uint32_t                ring_depth            = 0;
    bool                    ring_activation_in_kv = false;
    bool                    ring_output_in_kv     = false;
    size_t                  ring_activation_row   = 0;
    size_t                  ring_output_row       = 0;
    uint32_t                ring_n_expert         = 0;
    uint32_t                ring_n_expert_used    = 0;
    uint32_t                ring_n_ubatch         = 0;
    uint32_t                ring_load_n_ubatch    = 0;
    size_t                  onednn_weights        = 0;
    size_t                  onednn_activations    = 0;
    size_t                  onednn_stored         = 0;
    bool                    flash_attn_off        = false;
    zone_onednn_plan        onednn_zone_plan{};
    planner_published_terms planner{};

    // `owner` as for planner_published_terms. The record of a failed load names none: what the load stored under its
    // own key leaves with that key.
    static load_published_terms snapshot(int device, lifecycle::SlotToken owner = lifecycle::SlotToken());
    // The groups whose terms differ between this and `other`.
    uint32_t                    differing(const load_published_terms & other) const;
    // Takes the terms of `groups` from `from`. Not named copy: a `.copy(` member call reads as a queue shortcut to the
    // window-path launch census.
    void                        take_groups(const load_published_terms & from, uint32_t groups);
    // Stores the terms of `groups` as the device's published terms, each group through its own setters: the one list
    // of what a load publishes. A failed load's record puts groups back through it, and the last release of a device
    // stores a default-constructed set through it, which is what a device no load has planned on reads. The zone plan
    // is stored as given, onto the device's existing cache; a caller that puts a plan back over a zone that may have
    // changed since leaves that group out and uses unified_cache::onednn_zone_plan_put_back.
    void                        restore(int device, uint32_t groups = LOAD_PUBLISHED_GROUP_ALL) const noexcept;
};

// One device's terms for one load transaction, kept so that a load that fails puts back what it published and nothing
// another publisher wrote since. A runtime context transaction of a live model publishes some of the same terms while
// the load runs (the ring when its micro-batch moves, the non-FA attention shape), and the oneDNN pair's reserve raises
// the stored sum. `prior` is what each group held before this load wrote it, or what another publisher left in it
// since; `written` is what each group held when this load last looked. note() takes one planner pass of the load: the
// terms when it started and when it ended, both read under the inventory lock that every publisher but the reserve
// holds, so only the pass wrote between them. restore() puts a group back only while it still holds `written`, the sum
// by compare-exchange, so a raise outside that lock is kept, and the zone plan by a test and store on the device's
// cache under that cache's zone-plan mutex (unified_cache::onednn_zone_plan_put_back), which the pair's reserve also
// writes through. A publisher that writes exactly what the load published cannot be told from the load, and its group
// goes back with the load's.
struct load_published_record {
    load_published_terms prior{};
    load_published_terms written{};

    load_published_record() = default;

    explicit load_published_record(const load_published_terms & now) : prior(now), written(now) {}

    void note(const load_published_terms & before, const load_published_terms & after);
    void restore(int device) const noexcept;
};

// The RUNTIME zone's floor: 512 MiB, or GGML_SYCL_RUNTIME_ARENA_MB when it is set. ensure_planned_arena_zones()
// reserves at least this, and an explicit micro-batch's room is measured against the same floor.
size_t unified_cache_runtime_zone_floor_bytes();

// The RUNTIME zone room the PP MoE oneDNN scratch ring of the explicit micro-batch `n_ubatch` needs on `device_id`
// above the zone the ring of the load's `n_ubatch_default` needs. Composed from the published plan: the ring geometry,
// the requirement less its ring and dense scratch parts, the dense scratch at both micro-batches, the floor, and the
// RUNTIME zone as the arena holds it now. Invalid when the device has no active arena or no ring, n_ubatch is not above
// n_ubatch_default, or a planned term is unanswerable.
pp_moe_onednn_explicit_ubatch_room unified_cache_explicit_ubatch_room(int      device_id,
                                                                      uint32_t n_ubatch,
                                                                      uint32_t n_ubatch_default);

// Parse GGML_SYCL_MULTI_GPU_MODE env var.
// Returns HYBRID for MoE models, LAYER for dense-only, unless overridden.
multi_gpu_mode get_multi_gpu_mode(bool is_moe);

namespace detail {

static constexpr uint64_t k_cache_guard_magic = 0xC0DECA5EC0DECA5EULL;

struct alignas(16) cache_guard_header {
    uint64_t magic        = k_cache_guard_magic;
    size_t   size         = 0;
    size_t   mapping_size = 0;
    void *   mapping_base = nullptr;
};

inline bool cache_guard_pages_enabled() {
    const char * env = std::getenv("GGML_SYCL_CACHE_GUARD_PAGES");
    if (!env || env[0] == '\0') {
        env = std::getenv("GGML_SYCL_UNIFIED_CACHE_GUARD_PAGES");
    }
    return env && std::atoi(env) != 0;
}

inline size_t cache_guard_page_size() {
#if !defined(_WIN32) && !defined(__SYCL_DEVICE_ONLY__)
    const long page_size_long = sysconf(_SC_PAGESIZE);
    return page_size_long > 0 ? static_cast<size_t>(page_size_long) : 4096;
#else
    return 4096;
#endif
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
// Kept at the allocator boundary so private fixtures exercise real map/control-block failures.
bool cache_guard_allocation_should_fail_for_test() noexcept;
#endif

template <typename T> struct cache_guard_allocator {
    using value_type = T;

    cache_guard_allocator() noexcept = default;

    template <typename U> cache_guard_allocator(const cache_guard_allocator<U> &) noexcept {}

    T * allocate(std::size_t n) {
#if defined(GGML_SYCL_PRIVATE_TESTING)
        if (cache_guard_allocation_should_fail_for_test()) throw std::bad_alloc();
#endif
        if (!cache_guard_pages_enabled()) {
            return std::allocator<T>{}.allocate(n);
        }

        const size_t size_bytes = n * sizeof(T);
        if (size_bytes == 0 || (size_bytes % alignof(T)) != 0) {
            return std::allocator<T>{}.allocate(n);
        }

#if !defined(_WIN32) && !defined(__SYCL_DEVICE_ONLY__)
        const size_t page_size    = cache_guard_page_size();
        const size_t usable       = ((sizeof(cache_guard_header) + size_bytes + page_size - 1) / page_size) * page_size;
        const size_t mapping_size = usable + page_size;
        void *       mapping = mmap(nullptr, mapping_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED || !mapping) {
            throw std::bad_alloc();
        }
        if (mprotect(static_cast<uint8_t *>(mapping) + usable, page_size, PROT_NONE) != 0) {
            munmap(mapping, mapping_size);
            throw std::bad_alloc();
        }

        uint8_t * data_end   = static_cast<uint8_t *>(mapping) + usable;
        uint8_t * data       = data_end - size_bytes;
        auto *    header     = reinterpret_cast<cache_guard_header *>(data - sizeof(cache_guard_header));
        header->magic        = k_cache_guard_magic;
        header->size         = size_bytes;
        header->mapping_size = mapping_size;
        header->mapping_base = mapping;

        return reinterpret_cast<T *>(data);
#else
        return std::allocator<T>{}.allocate(n);
#endif
    }

    void deallocate(T * ptr, std::size_t n) noexcept {
        if (!ptr) {
            return;
        }
        if (!cache_guard_pages_enabled()) {
            std::allocator<T>{}.deallocate(ptr, n);
            return;
        }

        auto * header =
            reinterpret_cast<cache_guard_header *>(reinterpret_cast<uint8_t *>(ptr) - sizeof(cache_guard_header));
        if (!header || header->magic != k_cache_guard_magic || header->mapping_size == 0) {
            std::allocator<T>{}.deallocate(ptr, n);
            return;
        }

#if !defined(_WIN32) && !defined(__SYCL_DEVICE_ONLY__)
        if (header->mapping_base && header->mapping_size > 0) {
            munmap(header->mapping_base, header->mapping_size);
        }
#else
        (void) header;
#endif
    }

    template <typename U> struct rebind {
        using other = cache_guard_allocator<U>;
    };
};

template <typename T, typename U>
inline bool operator==(const cache_guard_allocator<T> &, const cache_guard_allocator<U> &) noexcept {
    return true;
}

template <typename T, typename U>
inline bool operator!=(const cache_guard_allocator<T> &, const cache_guard_allocator<U> &) noexcept {
    return false;
}

}  // namespace detail

// Expert tensor group: cache keys for all 3 tensors (gate, up, down) of one expert.
// Built during moe_hybrid_init_once() and used for atomic staging/eviction.
struct expert_tensor_group {
    ggml_sycl_cache_id gate_key;  // cache key for ffn_gate_exps expert slice
    ggml_sycl_cache_id up_key;    // cache key for ffn_up_exps expert slice
    ggml_sycl_cache_id down_key;  // cache key for ffn_down_exps expert slice
    bool               has_gate = false;
    bool               has_up   = false;
    bool               has_down = false;
};

// Key helper: (block_id << 16) | expert_id -- supports up to 65536 experts/block
inline int64_t expert_group_key(int block_id, int expert_id) {
    return (static_cast<int64_t>(block_id) << 16) | static_cast<int64_t>(expert_id & 0xFFFF);
}

// Cache entry readiness
enum class cache_entry_state {
    READY,
    IN_PROGRESS,
    FAILED,
    EVICTING,  // Async D2H eviction in flight — VRAM still occupied, host copy pending
};

// Memory location for cached pointers/buffers
enum class cache_location {
    DEVICE,
    HOST_PINNED,
    HOST_MMAP,
    UNKNOWN,  // Sentinel: entry exists but location is unresolved (cache miss)
    // A lazy table's rows that stay in the file (llama.cpp-th32 T1). Reported only: there is no pointer to resolve,
    // nothing allocates against it, and expert_resolution_allowed refuses it like a miss.
    STORAGE,
};

// XMX layout metadata carried with cache entries/results
struct cache_layout_xmx_info {
    int64_t tile_n        = 0;
    int64_t tile_k        = 0;
    int64_t n_tile_groups = 0;
};

struct cache_ptr_view {
    void *                ptr             = nullptr;
    size_t                size            = 0;
    ggml_layout_mode      layout          = GGML_LAYOUT_AOS;
    int64_t               onednn_pack_m   = 0;
    cache_location        location        = cache_location::DEVICE;
    cache_entry_type      type            = cache_entry_type::DENSE_WEIGHT;
    int                   layer_id        = -1;
    int                   expert_id       = -1;
    cache_layout_xmx_info xmx_info        = {};
    bool                  has_ready_event = false;
    sycl::event           ready_event;
};

struct cache_layout_request;
using cache_layout_fill_fn = sycl::event (*)(sycl::queue &                    queue,
                                             void *                           dst,
                                             size_t                           dst_size,
                                             const void *                     src,
                                             size_t                           src_size,
                                             const void *                     ctx,
                                             const std::vector<sycl::event> & deps);

struct cache_layout_request {
    ggml_sycl_cache_id    key              = {};
    const void *          src_ptr          = nullptr;
    size_t                src_size         = 0;
    size_t                dst_size         = 0;
    cache_entry_type      type             = cache_entry_type::DENSE_WEIGHT;
    int                   layer_id         = -1;
    int                   expert_id        = -1;
    ggml_layout_mode      layout           = GGML_LAYOUT_AOS;
    int64_t               onednn_pack_m    = 0;
    bool                  validate_content = false;
    bool                  prefer_host      = false;
    bool                  force_pool = false;  // When true, use pool even in S1 mode (for S1-PRELOAD pinned weights)
    cache_layout_xmx_info xmx_info   = {};
    cache_layout_fill_fn  fill_fn    = nullptr;
    const void *          fill_ctx   = nullptr;
};

// --- Direct Staging API ---
// Simple structs for direct arena allocation + memcpy + reorder.
// No state machine, no IN_PROGRESS/READY transitions.

struct weight_entry {
    void *                      ptr             = nullptr;
    size_t                      size            = 0;
    ggml_layout_mode            layout          = GGML_LAYOUT_AOS;
    cache_location              location        = cache_location::DEVICE;
    bool                        has_ready_event = false;
    sycl::event                 ready_event;
    std::shared_ptr<mem_handle> handle;
    uint64_t                    pending_load_txn_id = 0;
    // Transient direct lookup mirror only. The handle is the canonical lifetime
    // token; ptr is a resolved mirror for diagnostics and legacy ABI boundaries.
};

struct direct_stage_result {
    void *      ptr = nullptr;        // Cache pointer: device VRAM or planned host-pinned
    sycl::event event;                // Completion event
    bool        ok          = false;
    bool        fill_failed = false;  // A submitted fill/copy/reorder threw; caller must not continue inference.
};

// Exact publication withdrawal result. DEFERRED means the entry is already
// undiscoverable, but a previously acquired lease or an incomplete write event
// still owns its storage, or a revivable retire keeps it. WITHDRAWN means no retired entry of
// the id and layout is left: each was released, its free done or queued behind device work.
enum class expert_retire_status : uint8_t {
    INVALID   = 0,
    NOT_FOUND = 1,
    WITHDRAWN = 2,
    DEFERRED  = 3,
};

// What an exact retire does with the device entry direct staging published for the key. NOT_REVIVABLE, the default,
// finalizes it at once when nothing holds it, and withdraws an earlier REVIVABLE retire's mark from it when something
// does. REVIVABLE keeps it, with its room and its identity, until a release of the entry (a drop, a model-scoped
// reclaim), a teardown or a KV or WEIGHT zone miss (reclaim_retired_room) takes the room; direct_stage_expert() for
// the same key and layout before then takes it back with no copy, and the bulk stage refuses it. Pass REVIVABLE only
// while the entry's bytes stay what a stage of the key would write: neither the revive nor the hit compares them
// again.
enum class expert_retire_revival : uint8_t {
    NOT_REVIVABLE = 0,
    REVIVABLE     = 1,
};

// What yield_optional_layouts_finish() did. `retired` copies are hidden from routing
// at once. `freed`/`freed_bytes` are the ones whose storage is back in its zone
// when the call returns; the rest (`retired - freed`, `pending_bytes`) are
// still held by a lease or an unfinished free and return later.
// `skipped_groups` are pick groups not released because one of their copies
// was no longer the yieldable copy the fit picked; `ungated_groups` are the
// ones not released because the barrier that gates their frees could not be
// submitted. `kv_layers` is how many of the requested layers the zone can
// place as the call returns, yield or not.
struct optional_layout_yield_result {
    size_t retired        = 0;
    size_t freed          = 0;
    size_t freed_bytes    = 0;
    size_t pending_bytes  = 0;
    size_t skipped_groups = 0;
    size_t ungated_groups = 0;
    size_t kv_layers      = 0;
};

// One optional layout copy a yield may release, as the fit read it: the
// entry's key and its replacement generation
// (unified_cache_entry::replacement_identity()), so a copy staged again since
// is not taken for the one the fit modelled.
struct optional_layout_pick {
    unified_cache_key key;
    uint64_t          generation = 0;
};

// Copies released whole or not at all (kv_optional_layout_yield::groups).
using optional_layout_pick_group = std::vector<optional_layout_pick>;

// A device's optional layout copies as its fit reads them
// (unified_cache::optional_layouts_snapshot()): the zone model the fit plans
// on, and picks[i] naming fit.copies[i].
struct optional_layout_snapshot {
    kv_optional_layouts               fit;
    std::vector<optional_layout_pick> picks;

    // The fit's groups (indices into fit.copies) as the yield's pick list.
    std::vector<optional_layout_pick_group> pick_groups(const kv_optional_layout_yield & yield) const {
        std::vector<optional_layout_pick_group> groups;
        for (const std::vector<size_t> & group : yield.groups) {
            groups.emplace_back();
            for (size_t i : group) {
                groups.back().push_back(picks[i]);
            }
        }
        return groups;
    }
};

// A yield split at its one wait, so a caller can hold an L1 lock through the
// decision and through none of the wait (canonical memory contract §12.5).
// yield_optional_layouts_begin() retires the picked copies and submits the
// barrier that gates their frees; it waits on nothing and drops no handle --
// the direct-stage mirror handles it withdraws, and a reference to each
// retired copy's allocation owner, move in here. Finishing waits on the
// barrier, reaps what still references those owners, returns the copies'
// storage to their zone and drops those handles, so it runs with no L1 lock
// held. A release dropped unfinished drops the handles in its destructor and
// leaves the frees to a later deferred-free pass. `result` holds `retired`,
// `skipped_groups` and `ungated_groups`; the rest is filled by the finish.
struct optional_layout_release {
    unified_cache *                          cache = nullptr;
    optional_layout_yield_result             result;
    std::vector<std::shared_ptr<mem_handle>> mirrors;
    std::vector<mem_handle>                  owners;  // each retired copy's direct_alloc_owner
    std::vector<size_t>                      sizes;   // same indexing as owners
    sycl::event                              readers_done;
    // Allocations the KV zone takes before the KV layers (kv_optional_layouts::ahead), for result.kv_layers.
    std::vector<size_t>                      ahead;
};

inline bool expert_retire_succeeded(expert_retire_status status) {
    return status == expert_retire_status::WITHDRAWN || status == expert_retire_status::DEFERRED ||
           status == expert_retire_status::NOT_FOUND;
}

// One member of an expert triplet moved between the device and pinned host storage: to the host by
// loan_expert_triplet(), lent for a prompt phase, or back to the device by refill_lent_triplet() or
// admit_host_triplet(). key is the cache id the member's AOS device entry is direct-staged under and its host copy is
// published under. host_keys are every id the host copy is published under, the set S1-PRELOAD registers a host-planned
// expert under, key first; the lease on key's entry is the one returned. owner is the destination storage, minted
// owner-first by the caller before it took any listed lock, so no allocation for the bytes runs under one: pinned host
// storage that holds logical_bytes for a move to the host, and WEIGHT zone storage on the device for a move to the
// device, exactly expert_triplet_member_bytes() of the three members' staged_expert_bytes() as AOS (from their type,
// ncols and logical_bytes): the triplet's slot when it has one, so every member of such a triplet takes one WEIGHT-zone
// size, else the member's own staged bytes.
// type, ncols and logical_bytes are the weight's type, row width and bytes per expert (nb[2]), which the caller
// resolves from its tensor. An expert's size is a fact of its tensor, never of a cache entry, whose storage may be
// padded: each direction copies logical_bytes from offset 0 of its source, so a padded device entry's tail never
// reaches the host, and a host copy's tail never reaches the device, where the tail is zero-filled instead.
struct expert_move_member {
    expert_placement_key            placement;
    ggml_sycl_cache_id              key;
    std::vector<ggml_sycl_cache_id> host_keys;
    mem_handle                      owner;
    ggml_type                       type          = GGML_TYPE_COUNT;
    int64_t                         ncols         = 0;
    size_t                          logical_bytes = 0;
};

// What one move of a triplet did. A refusal changes nothing: reason names why and every other field keeps its
// default. An accepted move carries device_bytes, the device storage its three device entries gave back (a move to
// the host: the entries' sizes, which can exceed the plan's charge by the quantized tail direct staging pads) or took
// (a move to the device: the staged sizes), and a lease on each member's new entry in handles[i], whose bytes are
// valid once copy_events[i] completes; the entry carries that event as its ready event, and on the device as its last
// write too, the copy or the zero fill of the padded tail behind it. A member a move to the host lends to the file
// mapping its device entry was staged from has no copy: its entry is ready at once (host_mapped, below). A move to the
// host also reports each device entry's retire status, DEFERRED because the storage goes back to its zone through a
// later deferred-free pass, after the entry's leases are gone and behind the entry's last write, the copy or, for a
// mapped member, the fill, and in device_keys[i] the key the device entry was retired under: the caller drops every
// view it holds on the entry by that key, since a retired entry refuses the resolve a view would otherwise be matched
// by once the cache generation moves. A move to the device leaves both at their defaults. An accepted move also reports
// the host time it spent, in microseconds, in its copy step (the submissions; a synchronous staged branch would show
// here as a wait) and in its handover (each id handed to the new copy and the old one retired, under the cache locks),
// for the move's summary line. An accepted move to the host hands the caller, in retired_leases[i], the lease that held
// each retired device entry in place: the entry's retire is left out of the eviction latch because the caller's
// publication bumps the exec-graph epoch, so the caller keeps the lease, and the deferred-free pass cannot reap the
// entry, until that bump has run or the caller has set the latch instead. A move to the device leaves them empty.
struct expert_move_record {
    bool                 accepted     = false;
    const char *         reason       = "none";
    size_t               device_bytes = 0;
    mem_handle           handles[3];
    sycl::event          copy_events[3];
    expert_retire_status retire_status[3] = { expert_retire_status::INVALID, expert_retire_status::INVALID,
                                              expert_retire_status::INVALID };
    unified_cache_key    device_keys[3]   = {};
    uint64_t             copy_us          = 0;
    uint64_t             remap_us         = 0;

    // The lease on each device entry a move to the host retired, for the caller to hold (above).
    std::shared_ptr<mem_handle> retired_leases[3];

    // Which members of an accepted move to the host kept no copy: the member's owner is the file mapping its device
    // entry was staged from, so handles[i] leases the mapping's bytes there, ready at once, copy_events[i] stays
    // empty, and the device entry keeps its own last write. False for every other member and every other move.
    bool host_mapped[3] = { false, false, false };
};

// Whole microseconds since `since`, for the expert move's timings.
inline uint64_t expert_move_us_since(std::chrono::steady_clock::time_point since) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - since).count());
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
// Deterministic publication/lifecycle controls exist only in private fixtures.
using expert_publication_test_hook = void (*)(void * context);
void unified_cache_set_expert_publication_test_hook(expert_publication_test_hook hook, void * context);
enum class expert_fault_phase : uint8_t {
    NONE, SINGLE_AFTER_ALLOC, SINGLE_BEFORE_COMMIT, BULK_AFTER_ALLOC, BULK_BEFORE_COMMIT,
    HOST_BEFORE_COMMIT, ABORT_BEFORE_RETIRE, GC_READY_EVENT, SHUTDOWN_BEFORE_ARENA_DESTROY,
};
void unified_cache_fail_next_expert_phase_for_test(expert_fault_phase phase) noexcept;
void unified_cache_fail_expert_allocation_after_for_test(size_t nth) noexcept;
#endif

enum class expert_resolve_device_policy : uint8_t {
    ANY            = 0,  // Accept any owning device or allowed host tier
    PREFER_CURRENT = 1,  // Prefer current_device, but do not reject other devices
    CURRENT_ONLY   = 2,  // Reject DEVICE entries not owned by current_device
    PREFERRED_ONLY = 3,  // Reject DEVICE entries not owned by preferred_device
};

enum class expert_resolve_tier : uint8_t {
    DEVICE_VRAM = 0,
    HOST_PINNED = 1,
    HOST_MMAP   = 2,
    UNAVAILABLE = 3,
    STORAGE     = 4,  // reported only (llama.cpp-th32 T1): the rows are in the file and no pointer exists
};

enum class expert_resolve_reason : uint8_t {
    FOUND                = 0,
    INVALID_REQUEST      = 1,
    NOT_FOUND            = 2,
    LAYOUT_MISMATCH      = 3,
    NOT_READY            = 4,
    DEVICE_MISMATCH      = 5,
    HOST_DISALLOWED      = 6,
    MMAP_HOST_DISALLOWED = 7,
};

struct expert_resolve_request {
    ggml_sycl_cache_id           key              = {};
    ggml_layout_mode             requested_layout = GGML_LAYOUT_AOS;
    int                          layer_id         = -1;
    int                          expert_id        = -1;
    int                          current_device   = -1;
    int                          preferred_device = -1;
    expert_resolve_device_policy device_policy    = expert_resolve_device_policy::ANY;
    bool                         allow_host       = true;
    bool                         allow_mmap_host  = true;
    bool                         require_ready    = false;
};

struct expert_resolve_result {
    void *                      ptr             = nullptr;
    size_t                      size            = 0;
    expert_resolve_tier         tier            = expert_resolve_tier::UNAVAILABLE;
    cache_location              location        = cache_location::UNKNOWN;
    int                         owning_device   = -1;
    ggml_layout_mode            actual_layout   = GGML_LAYOUT_AOS;
    bool                        cpu_accessible  = false;
    bool                        has_ready_event = false;
    sycl::event                 ready_event;
    expert_resolve_reason       reason = expert_resolve_reason::NOT_FOUND;
    std::unique_ptr<mem_handle> lifetime;

    explicit operator bool() const { return ptr != nullptr && reason == expert_resolve_reason::FOUND; }
};

// --- Expert Popularity Ranking ---
// Lightweight popularity tracking: the cache IS the placement.
// These functions replace the former ExpertPlacementTable.
// Residency is queried via is_expert_resident() / get_expert_device_ptr()
// which check the unified cache directly.

// Get popularity rank for a specific expert (0 = most popular, -1 = unranked).
// Keyed by block number; the placement planner orders expert triplets by it.
int get_expert_popularity_rank(int layer_id, int expert_id);

// Set popularity rank for a specific expert, keyed by block number.
void set_expert_popularity_rank(int layer_id, int expert_id, int rank);

// Returns true if any popularity ranks have been set.
bool is_expert_popularity_initialized();

// std::atomic<uint32_t> is non-copyable, but `unified_cache_entry` is used
// throughout the cache via copy-assignment into `entries_[key] = entry`.  Wrap
// the lease refcount in a copy-preserving adapter so the surrounding struct
// stays copyable.  The value of the counter is carried across copies (which
// only ever happen at fresh-insert sites where the count is 0).  Lock-free
// reads/updates use acquire/release so a writer racing with an evictor's
// `load()` from under the unique rw_mutex_ sees the reader's bump.
//
// Invariant (mem_handle lifetime): as long as any mem_handle's `leased_entry_`
// points at an entry, its `in_use_count > 0`.  Eviction paths MUST check
// `in_use_count.load(acquire) == 0` before erasing the entry; otherwise the
// handle's pointer dangles and subsequent resolve() / DNNL dispatch faults
// (llama.cpp-vtf7f / a7l5w crash signature).
struct copyable_atomic_u32 {
    std::atomic<uint32_t> v{ 0 };

    copyable_atomic_u32() = default;

    copyable_atomic_u32(const copyable_atomic_u32 & o) : v(o.v.load(std::memory_order_relaxed)) {}

    copyable_atomic_u32(copyable_atomic_u32 && o) noexcept : v(o.v.load(std::memory_order_relaxed)) {}

    copyable_atomic_u32 & operator=(const copyable_atomic_u32 & o) {
        v.store(o.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }

    copyable_atomic_u32 & operator=(copyable_atomic_u32 && o) noexcept {
        v.store(o.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }

    uint32_t fetch_add(uint32_t n) { return v.fetch_add(n, std::memory_order_acq_rel); }

    uint32_t fetch_sub(uint32_t n) { return v.fetch_sub(n, std::memory_order_acq_rel); }

    uint32_t load() const { return v.load(std::memory_order_acquire); }

    void store(uint32_t x) { v.store(x, std::memory_order_release); }
};

// Forward declarations needed by cache entry owner fields and friend function
// signatures inside unified_cache.
class alloc_handle;
struct alloc_request;

// Slot identifying one live llama_model to the backend (llama.cpp-0qlw).
// Ownership is a bitmask over slots, so at most 32 models can be attributed at
// once; beyond that a model gets NONE and its entries stay unattributed, which
// the reclaim paths treat conservatively (never freed while any model lives).
constexpr uint32_t MODEL_SLOT_NONE  = 0xFFFFFFFFu;
constexpr uint32_t MODEL_SLOT_COUNT = 32;

// Why weight entries are being reclaimed.  The two model-load call sites want
// opposite behaviour and a single predicate cannot serve both (llama.cpp-0qlw).
enum class weight_reclaim_mode {
    // ggml_backend_sycl_set_model_loading(true): ANOTHER model may be live.
    // Reclaim nothing a live model owns -- including its currently IDLE weights,
    // which read in_use_count == 0 between graphs.
    LOAD_BOUNDARY,
    // ggml_sycl_preload_model_weights(): inside ONE model's own load, dropping
    // that same load's earlier plan.  Keeps the pre-0qlw behaviour, because the
    // entries being freed were created moments earlier by this very load and
    // keeping them fragments the TLSF arena (see the call site's comment).
    MID_LOAD_REPLAN,
    // ggml_backend_sycl_model_unloaded(): one model died.  Drop its ownership
    // bit and reclaim -- unpinning first -- every entry no live model owns.
    MODEL_TEARDOWN,
    // unified_cache::yield_optional_layouts_begin(): runtime KV wants the VRAM an
    // optional layout copy holds.  Only a copy marked optional_layout is
    // reclaimable, and it is even while a live model or buffer owns its
    // tensor: that tensor's primary layout stays resident and its dispatch
    // reads the primary once the copy is gone.  A primary never is, and no
    // lease but the yield's own may be live.  Reclaimed only by the yield,
    // never by reclaim_weight_entries().
    OPTIONAL_LAYOUT_YIELD,
};

// Process-wide capability mint shared by runtime, arena and cache allocations.
// It never returns zero and never wraps: zero means permanent exhaustion.
uint64_t unified_cache_mint_retention_identity() noexcept;
#if defined(GGML_SYCL_PRIVATE_TESTING)
// Test-only, monotonic seam: may advance the default minter toward exhaustion,
// but can never rewind it or make an issued identity reusable.
void unified_cache_advance_retention_identity_counter_for_test(uint64_t next) noexcept;
void unified_cache_exhaust_retention_identities_for_test() noexcept;
#endif

// Metadata for a cached entry
struct unified_cache_entry {
    unified_cache_entry() noexcept;

    // Cache-owned, read-only capability identity.  Callers may observe it only
    // through a lease snapshot; they cannot write or renew it.
    uint64_t allocation_identity() const noexcept { return allocation_id_; }
    uint64_t replacement_identity() const noexcept { return replacement_generation_; }
    bool has_retention_identity() const noexcept {
        return allocation_id_ != 0 && replacement_generation_ != 0;
    }

    void *                device_ptr = nullptr;  // GPU memory pointer (or host memory if host_resident)
    const void *          src_ptr;          // Source data pointer (for change detection)
    uint64_t              content_hash;     // Simple hash of content (first/last bytes)
    size_t                size;             // Size in bytes
    cache_entry_type      type;             // Dense or MoE
    int                   layer_id;         // Layer ID
    int                   expert_id;        // Expert ID (-1 for dense)
    ggml_layout_mode      layout;           // Target layout for this entry
    int64_t               onednn_pack_m;    // M dimension used for ONEDNN_PACKED/ONEDNN_WOQ (0 when unused)
    cache_layout_xmx_info xmx_info;         // XMX metadata (when applicable)
    int64_t               last_access;      // Timestamp for recency
    bool                  pinned;           // Protected from eviction
    bool                  hot;              // Hot-set hint for MoE experts
    cache_entry_state     state;            // READY vs IN_PROGRESS
    bool                  has_ready_event;  // True if ready_event is valid
    sycl::event           ready_event;      // Completion event for IN_PROGRESS entries
    bool                  host_resident;    // Entry lives in host memory, not device (fallback when VRAM full)
    cache_location        location;         // DEVICE/HOST_PINNED/HOST_MMAP
    int                   owner_device = -1; // Cache/queue owner; callers cannot relabel this capability.
    // Set at allocate_slot, and only there, for an entry placed in a slot of the legacy layout_pool_ or in an exact
    // slot of the arena's WEIGHT zone. allocate_slot does not add such an entry's size to used_, and
    // cache_budget_charged starts false. Never cleared: a realloc in ensure_cached or ensure_cached_alloc
    // replaces the entry's storage and leaves the flag true. So a true flag says where the entry's first storage
    // came from, not who owns its storage now or how used_ accounts for it. The loan and the parity report count a
    // true flag as storage the entry does not own alone.
    // Every other path that builds an entry leaves it false.
    bool                  pool_allocated       = false;  // allocate_slot placed it in a pool or zone slot
    bool                  cache_budget_charged = false;  // True if this entry incremented cache used_
    bool                  retired              = false;  // Hidden from routing; erased after in_use_count reaches zero.
    sycl::event           last_write_event;              // Event from last fill/reorder that wrote to device_ptr
    bool                  has_write_event = false;       // Whether last_write_event is valid
    // Optional shared allocation owner for entries that are views into a
    // larger cache-owned allocation, such as tensor-bulk MoE materialization.
    // When non-null, individual entries must not free device_ptr directly; the
    // shared owner releases the allocation base after the last view is erased.
    std::shared_ptr<void> storage_owner;
    bool                  allocation_released_via_owner = false;
    bool                  non_owning_external_host      = false;
    // Optional allocation owner for single-entry direct materializations that
    // are not arena or pool suballocations.
    mem_handle            direct_alloc_owner;
    // Async eviction state (P7): set when state == EVICTING
    sycl::event           eviction_event;                // D2H copy completion event
    bool                  has_eviction_event = false;    // True if eviction_event is valid
    void *                eviction_host_ptr  = nullptr;  // Host-pinned destination for D2H copy
    // Lifetime refcount (llama.cpp-vtf7f): bumped by mem_handle lease,
    // decremented by mem_handle release.  Eviction paths skip entries with
    // `in_use_count > 0`.  The counter is reset to 0 when the entry is
    // overwritten at fresh-insert sites (always safe because those sites
    // replace a just-erased / never-existed key; any attempt to overwrite a
    // leased entry would be a bug, asserted separately in eviction paths).
    copyable_atomic_u32   in_use_count;
    // Model ownership (llama.cpp-0qlw), a SECOND lifetime independent of both
    // in_use_count and `pinned`.  Bit i is set while the live model holding slot
    // i can still resolve this weight.  `in_use_count` answers "is anybody
    // resolving this right now", which is zero for a live model's idle weights;
    // owner_mask answers "does anybody still own this", which is what reclaim
    // decisions actually need.  owner_tagged distinguishes "no owner left"
    // (reclaimable) from "never attributed to any model" (e.g. materialized at
    // runtime, outside a load) -- the latter is kept while any model is live.
    // A model load's end sets both; a copy an expert move publishes after it
    // takes them from the entry it replaces (inherit_entry_ownership).
    uint32_t              owner_mask            = 0;
    bool                  owner_tagged          = false;
    uint64_t              pending_load_txn_id   = 0;
    // An optional layout copy, held as well as the tensor's primary (a dense
    // oneDNN WOQ copy): it serves no op the primary cannot, so a live model's
    // ownership does not keep it resident against runtime KV
    // (weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD). Only
    // yield_optional_layouts_begin() acts on it, and only while no one but the
    // cache's own direct-stage mirror holds a lease. Never set on a primary.
    bool                  optional_layout       = false;

    // Retired by an expert move: loan_expert_triplet() sets it on the device entries it retires, and nowhere else; a
    // restore clears it. The move's publication bumps the exec-graph epoch, so its reap need not set has_evictions_
    // (see there). Any other retire of the same entry leaves it false, and its reap latches. A host copy needs no
    // mark, because the latch skips host-resident entries.
    bool                  retired_by_expert_move = false;
    // Retired by a revivable retire, which keeps this entry, its room and its identity: only
    // retire_expert_entry_exact() sets it, on the device entry a stage, refill or admit put under the direct-stage key.
    // A later default retire of the key clears it, and so does the direct stage that revives the entry.
    bool                  retired_revivable      = false;
    // Non-zero while a revivable retire's block is in the retired-room list: the sequence of its record there, which
    // holds the block's owner, so direct_alloc_owner is empty meanwhile. Written only under rw_mutex_. A zone miss
    // takes a record under retired_room_mutex_ alone, so the value says where to look, never that the record is still
    // there: with no record, the block went back to its zone and the entry holds nothing.
    uint64_t              retired_room_sequence  = 0;

    // The source direct staging copied this device entry's bytes from, held as an identity, never as an address
    // (src_ptr, the address the stage read, serves only change detection and the parity report). src_control_id is
    // the owner control id of the allocation the source lay in (mem_handle::owner_control_id(): minted once per control
    // and never reused, so it cannot name a later allocation at a recycled address), 0 for no record; src_offset is
    // where in that allocation the source began, meaningful only beside a non-zero id. The device publication of
    // direct_stage_expert() sets both from the owner its caller hands, only when that owner's allocation holds the
    // whole source; every other entry keeps 0. src_verbatim_bytes counts the entry's first bytes that are the source's
    // as they were: the source's size after a plain copy, 0 after a fill function and on every other entry. A hit or a
    // revive keeps all three with the bytes they describe.
    uint64_t              src_control_id        = 0;
    size_t                src_offset            = 0;
    size_t                src_verbatim_bytes    = 0;
    // Debug-only (llama.cpp-2wv5): which site most recently took a lease on this
    // entry -- a distinct string literal stamped at each of the ~16 sites that
    // bump in_use_count, whether directly or through acquire_entry_lease().
    // Overwritten on every acquisition: not a history, just "who holds the
    // current lease", which is enough to diagnose reclaim_weight_entries()'s
    // "preserving leased model weight" report, since a leaked entry there always
    // shows exactly one outstanding lease (in_use_count == 1).
    //
    // A literal, not the __builtin_return_address(0) an earlier revision used:
    // it needs no addr2line, survives inlining, and -- decisively -- the direct
    // fetch_add sites never reach acquire_entry_lease(), so a tag captured only
    // at that function's entry read null on every leaked entry and named nobody.
    // Static storage duration, never freed.
    const char *          debug_last_lease_site = nullptr;

    // Debug-only (llama.cpp-fzem): bounded ring of recent lease acquire/
    // release events, alongside debug_last_lease_site's "who holds it now"
    // summary above. debug_last_lease_site alone settled which SITE took the
    // last lease but not whether a second lease was ever released and
    // re-taken versus simply never released -- the fzem investigation needed
    // several rounds of single-bit "did this WARN fire" experiments to work
    // that ambiguity out one hypothesis at a time. The ring makes it directly
    // readable: a dump of a leaked entry's full acquire/release ledger. Fixed
    // 8 slots, oldest entry overwritten; the sequence number makes
    // wraparound and gaps in a dump visible instead of silently misleading.
    // record_lease_event() is a no-op unless GGML_SYCL_DEBUG is set, so a
    // normal run pays only the flag check at each of the sites that call it
    // -- all of which already touch/lock this entry, so the check itself
    // adds no new synchronization.
    static constexpr int kDebugLeaseRingSize = 8;

    struct debug_lease_event {
        uint64_t     seq     = 0;
        bool         acquire = false;  // true = lease taken, false = lease released
        const char * site    = nullptr;
    };

    debug_lease_event debug_lease_ring[kDebugLeaseRingSize]{};
    int               debug_lease_ring_next = 0;
    uint64_t          debug_lease_seq       = 0;

    void record_lease_event(bool acquire, const char * site);
    // NOTE: Reorder state is tracked in tensor->extra->optimized_feature, not here

  private:
    friend class unified_cache;
    friend class mem_handle;

    // Minted capabilities, never hashes of keys or pointers. Copies preserve
    // identity; only unified_cache may renew them while holding rw_mutex_.
    uint64_t allocation_id_          = 0;
    uint64_t replacement_generation_ = 0;
    bool renew_allocation_identity() noexcept;
    bool renew_replacement_generation() noexcept;
};

// Weight set for a transformer layer (for bulk pinning)
// Supports standard dense transformer architecture with attention + FFN blocks.
// For MoE models, use pin/unpin directly with expert_id.
struct layer_weight_set {
    ggml_sycl_cache_id attn_norm;                       // Attention layer norm
    ggml_sycl_cache_id q_proj, k_proj, v_proj, o_proj;  // Attention projections
    ggml_sycl_cache_id ffn_norm;                        // FFN layer norm
    ggml_sycl_cache_id gate_proj, up_proj, down_proj;   // FFN projections (SwiGLU)
    // Optional: Some architectures have additional weights
    ggml_sycl_cache_id attn_qkv_proj;     // Fused QKV for some models
    ggml_sycl_cache_id ffn_gate_up_proj;  // Fused gate+up for some models
};

// Prefetch priority for async layer prefetch queue.
// Defined locally to avoid circular dependency with unified-kernel.hpp.
enum class prefetch_priority { LOW, NORMAL, HIGH };

// Result of await_layer - contains device pointers to all layer weights.
// Populated by looking up each weight in the cache after prefetch completes.
struct layer_weight_pointers {
    void * attn_norm        = nullptr;
    void * q_proj           = nullptr;
    void * k_proj           = nullptr;
    void * v_proj           = nullptr;
    void * o_proj           = nullptr;
    void * ffn_norm         = nullptr;
    void * gate_proj        = nullptr;
    void * up_proj          = nullptr;
    void * down_proj        = nullptr;
    void * attn_qkv_proj    = nullptr;  // Fused QKV (optional)
    void * ffn_gate_up_proj = nullptr;  // Fused gate+up (optional)
};

// Why the release of the last model runs: the model's release, the abort of a load that failed, or the start of a
// load, which runs again a release the failed load's buffers held off. At an abort those buffers are still alive (they
// go with the model, after the abort), so what holds the arena then is no leak. At a start it may be either: before the
// failed model is freed its buffers hold the arena, after that a holder is a leak, so the start names the holders at
// WARN. Only the abort marks a release deferred.
enum class unified_cache_release_cause { MODEL_RELEASED, LOAD_ABORTED, LOAD_START };

// What unified_cache::release_for_no_live_model() did: EMPTIED when the cache holds nothing sized for a model (or held
// nothing), otherwise what kept it, and nothing after that was released.
enum class unified_cache_last_release {
    EMPTIED,
    MODEL_LIVE,        // a model is live, so nothing was released
    BARRIER_FAILED,    // the device work before the release could not be waited for
    RING_CLAIMED,      // a slot of the PP MoE oneDNN ring is claimed
    PAIR_HELD,         // the oneDNN scratchpad pair is reserved
    ARENA_HELD,        // something still holds the arena
    TEARDOWN_REFUSED,  // the arena's teardown refused
    FAILED,            // an exception ended the release
};

// Unified GPU cache for both dense weights and MoE experts
//
// Design principles:
// 1. Single memory budget - avoids OOM from competing caches
// 2. Type-aware eviction - dense weights and experts have equal priority
// 3. Automatic partitioning - no manual budget splitting needed
// 4. Tier-then-LRU eviction - evict_one takes the lowest eviction tier, then the least recently used entry
//
// Usage:
// - call ensure_cached() for any weight (dense or expert)
// - cache automatically evicts by tier, then least recent access, when full
// - for MoE: call with layer_id and expert_id
// - for dense: call with layer_id=-1, expert_id=-1
class unified_cache {
  public:
    // Initialize with SYCL queue and memory budget
    // budget_bytes: total GPU memory for caching (dense + MoE combined)
    // staging_size: pinned host staging buffer size (default 64MB)
    // device_total_vram: total VRAM bytes for the device, forwarded directly
    //   to arena_reserve() to compute the runtime headroom (see
    //   llama.cpp-w2ptt).  Passed in by the caller because
    //   `ggml_backend_sycl_get_device_memory()` dereferences
    //   `ggml_sycl_info()`, which deadlocks if invoked while the cache is
    //   being constructed mid `ggml_sycl_init()` static init.  Pass 0 to opt
    //   out of the headroom cap entirely (the arena will be reserved at the
    //   caller's full budget).  Not stored as a member: the value is only
    //   meaningful at arena-reservation time and storing it would silently
    //   capture a stale value if arena_reserve were ever called post-init.
    // budget_pct/external_headroom (llama.cpp-o3h1): the resolved
    // GGML_SYCL_VRAM_BUDGET_PCT and the composed external-headroom byte count
    // the budget authority (compute_vram_budget_authority(), unified-cache.cpp)
    // decided when producing budget_bytes. Stored (unlike device_total_vram
    // above) so budget_pct()/external_headroom() can answer "what did the
    // authority actually decide" without any caller re-deriving it -- the
    // single-authority invariant this ticket exists to establish. Defaulted so
    // every existing 2-arg test fixture construction keeps compiling unchanged.
    unified_cache(sycl::queue & queue,
                  size_t        budget_bytes,
                  size_t        staging_size       = 64 * 1024 * 1024,
                  size_t        dma_reserved_bytes = 0,
                  size_t        device_total_vram  = 0,
                  int           budget_pct         = 100,
                  size_t        external_headroom  = 0,
                  size_t        authority_base_mem = 0,
                  // llama.cpp-o3h1 quality review (final batch, F2): the
                  // caller should say whether it actually ran
                  // compute_vram_budget_authority() (true) or is passing
                  // through unresolved defaults (false, e.g. the
                  // set_unified_cache_budget() override path). C++ requires
                  // a default here since it follows already-defaulted
                  // parameters above -- `false` is the SAFE default: a call
                  // site that forgets to pass this explicitly fails toward
                  // "treat as unresolved, fall back to computing fresh"
                  // (ggml_sycl_device_budget_authority()) rather than toward
                  // "claim resolved when it wasn't."
                  bool          authority_resolved = false);
    ~unified_cache();
    bool shutdown_resources();

    // Non-copyable, non-movable
    unified_cache(const unified_cache &)             = delete;
    unified_cache & operator=(const unified_cache &) = delete;
    unified_cache(unified_cache &&)                  = delete;
    unified_cache & operator=(unified_cache &&)      = delete;

    // === Primary API ===

    // Result of a layout-agnostic weight pointer lookup.
    struct weight_ptr_result {
        void *           ptr             = nullptr;
        size_t           byte_size       = 0;
        ggml_layout_mode layout          = GGML_LAYOUT_AOS;
        bool             on_device       = false;
        bool             has_ready_event = false;
        sycl::event      ready_event;
        // Canonical cache/chunk authority for fallback users. A raw ptr result
        // without this token is forbidden.
        std::shared_ptr<mem_handle> retained_handle;

        explicit operator bool() const { return ptr != nullptr && retained_handle != nullptr; }
    };

    // Fast O(1) weight lookup.  Tries the entry for this key regardless of layout.
    // Returns the first READY entry found.  Does NOT create entries or trigger staging.
    weight_ptr_result get_weight_ptr(const ggml_sycl_cache_id & key);

    // Layout-agnostic weight pointer lookup that ALSO pins the lease refcount
    // on the underlying cache entry.  Returns entry pointer in `entry` for the
    // caller to release on destruction.  The caller MUST release
    // by calling `entry->in_use_count.fetch_sub(1)` exactly once — otherwise
    // the entry cannot be evicted, memory pressure will grow, and eviction
    // will start failing.  If the result is falsy (ptr == nullptr), no lease
    // was acquired and `entry == nullptr`.
    // See llama.cpp-vtf7f rootcause for the lifetime contract.
    //
    // ⚠️ This is NOT the entry point for mem_handle::resolve_slow(), despite
    // what this comment claimed until 2026-08-01.  resolve_slow() calls
    // acquire_entry_lease() directly (mem-handle.cpp:476).  acquire_weight_lease()
    // has exactly two callers, both on the DNNL host-pointer path
    // (cpu-dispatch.cpp:2620 and :2657).  The distinction matters: this function
    // resolves a wider key space than acquire_entry_lease(), which is plain
    // exact-match, so improvements here do NOT reach the mem_handle ownership
    // path.  The comment above the definition in unified-cache.cpp documents the
    // latent gap that leaves.
    struct weight_ptr_lease_result {
        void *                ptr             = nullptr;
        ggml_layout_mode      layout          = GGML_LAYOUT_AOS;
        bool                  on_device       = false;
        unified_cache_entry * entry           = nullptr;  // opaque handle for lease release
        std::shared_ptr<void> storage_owner;
        uint64_t              allocation_id          = 0;
        uint64_t              replacement_generation = 0;
        size_t                allocation_extent      = 0;
        size_t                byte_offset            = 0;
        size_t                byte_size              = 0;
        bool                  has_ready_event = false;
        sycl::event           ready_event;

        explicit operator bool() const { return ptr != nullptr; }
    };

    weight_ptr_lease_result acquire_weight_lease(const ggml_sycl_cache_id & key);
    weight_ptr_lease_result acquire_entry_lease(const unified_cache_key & key);

    // A leased handle on a dense weight's staged copy in exactly `layout`, for
    // a reader that holds it until its queued work completes
    // (retain_handles_until_event) -- so a copy that can be released at
    // runtime (an optional layout, yield_optional_layouts_begin()) is never freed
    // under a read. Resolves the same entry get_view() does; empty on a miss
    // or while the copy's fill is still in flight.
    mem_handle acquire_layout_handle(const ggml_sycl_cache_id & key, ggml_layout_mode layout, int device);

    // --- Decomposed cache operations (no queue ops during inference) ---

    // Allocate a VRAM slot for a cache entry. May evict LRU entries.
    // Returns device pointer or nullptr if VRAM is full.
    // NO queue operations. NO DMA. NO fill. Just memory management.
    // If entry already exists with matching layout, returns existing pointer.
    void * allocate_slot(const ggml_sycl_cache_id & key,
                         size_t                     size,
                         ggml_layout_mode           layout,
                         cache_entry_type           type      = cache_entry_type::DENSE_WEIGHT,
                         int                        layer_id  = -1,
                         int                        expert_id = -1);

    // Mark a previously allocated slot as READY.
    // After this call, lookup() will find the entry.
    // Pure metadata update — NO queue operations.
    void register_ready(const ggml_sycl_cache_id & key,
                        void *                     device_ptr,
                        ggml_layout_mode           layout,
                        size_t                     size,
                        cache_entry_type           type          = cache_entry_type::DENSE_WEIGHT,
                        int                        layer_id      = -1,
                        int                        expert_id     = -1,
                        const void *               src_ptr       = nullptr,
                        int64_t                    onednn_pack_m = 0);

    // Lock-free read lookup. Returns device pointer if entry is READY with
    // matching layout. Returns nullptr on miss.
    // NO allocation, NO fill, NO blocking. Same semantics as try_get_cached_fast.
    // NOTE: Excludes HOST_MMAP entries (raw mmap pointers, not GPU-accessible).
    //       Includes HOST_PINNED entries (sycl::malloc_host, GPU-accessible via PCIe).
    void * lookup(const ggml_sycl_cache_id & key, ggml_layout_mode layout);

    // Like lookup(), but only returns device-resident (VRAM) pointers.
    // Excludes both HOST_PINNED and HOST_MMAP entries.
    // Use when the pointer MUST be in device VRAM (e.g., for expert dispatch
    // where host-pinned zero-copy would be too slow or where the caller name
    // implies device residency).
    void * lookup_device_only(const ggml_sycl_cache_id & key, ggml_layout_mode layout);

    // --- DMA queue for cache operations (separate from compute) ---
    // tests/test-unified-cache-unpin-event.cpp depends on this queue staying
    // NON-profiling: every backend stream is created with `in_order`, and with
    // `enable_profiling` too when the queue-profiling resolver (queue-profiling.hpp) answers on, via
    // default_queue_properties() (it answers off unless a profiling diagnostic is requested or
    // GGML_SYCL_QUEUE_PROFILING=1; off removes this hazard), and on a profiling-enabled
    // queue the bare command_execution_status query in event_complete() BLOCKS
    // instead of polling -- confirmed on hardware
    // (tests/test-sycl-event-status-blocking-probe.cpp) to hold specifically
    // for a DEVICE-KERNEL-produced event; a host_task-produced event on a
    // profiling queue returned in ~0 ms on both discrete cards this fork
    // validates against, so a host_task-based reproduction of this claim
    // would not show it. dma_queue_ is in_order only, no profiling -- it is
    // the one queue where "released only after completion" is actually
    // observable. Adding enable_profiling here would silently destroy that
    // coverage.
    sycl::queue & get_dma_queue();

    // --- BCS queue for copy-only H2D transfers (targets copy engine) ---
    // Returns the BCS (copy-only) queue if available, otherwise falls back to
    // the DMA queue.  BCS targets queue group ordinal 1 (COPY engine) on Intel
    // GPUs, keeping H2D memcpy off the CCS (compute) engine so SOA reorder
    // kernels can run concurrently without monopolizing CCS preempt budget.
    sycl::queue & get_bcs_queue();

    // --- Event-watch queue: device-marker-kernel completion watcher (llama.cpp-c6ah) ---
    // Lazily created ON FIRST USE, torn down with the cache the same way
    // dma_queue_/bcs_queue_ are (default member destruction in
    // ~unified_cache()) -- but unlike those two, which are constructed
    // EAGERLY in the constructor (unified-cache.cpp, ~ctor body), this
    // queue is not needed at all until the first DIRECT pool entry is
    // parked, and most processes never touch that path. Deliberately
    // OUT-OF-ORDER (NOT in_order, unlike dma_queue_/bcs_queue_): every
    // submission on this queue is a single-task marker kernel depending on
    // exactly one release event and nothing else, so an in_order queue
    // would needlessly serialise a fast release's marker behind a slower
    // one still queued ahead of it -- there is no ordering relationship
    // between two unrelated markers to preserve. Deliberately NON-profiling
    // for the same reason event_complete() cannot be polled on a
    // profiling-enabled queue (see that function's comment above):
    // enable_profiling would not affect the marker kernel's own submission
    // cost meaningfully, but there is no reason to pay for counter-based
    // events on a queue whose device work is a one-instruction write, and
    // consistency with "profiling only where it is actually used" keeps
    // this queue's purpose legible. Never waited on for correctness -- the
    // host-USM flag_slot a marker kernel on this queue writes is what
    // callers actually read (unified_cache::onednn_graph_scratch_pool_entry_release_complete());
    // the queue only needs to exist long enough to run that one marker
    // kernel per pooled entry.
    //
    // llama.cpp-c6ah: a host_task was used here first and replaced after
    // being measured (both cards, 2026-09-09) to block the SUBMITTING
    // thread -- i.e. onednn_graph_scratch_free() itself, called from
    // oneDNN's free callback -- until the dependency
    // named by depends_on() completes, whenever that dependency comes from
    // ANOTHER queue (which the release event, submitted on the cache's own
    // compute queue, always is here). A host_task must never be submitted
    // on this queue again; see onednn_graph_scratch_pool_entry::flag_slot's
    // own comment for the full incident history.
    //
    // Returns nullptr if construction failed (logged once, at that point).
    // llama.cpp-c6ah: there is deliberately NO fallback to
    // another queue here. Falling back to queue_ (the main compute stream,
    // in_order) would inject this marker kernel into the SAME in-order
    // sequence as real GPU kernel submissions on that device, serialising
    // them behind it -- exactly the kind of allocation-path-into-compute-
    // path coupling this whole fix exists to avoid, not a harmless
    // degradation. A caller that gets nullptr must leave flag_slot at -1
    // rather than substitute a different queue;
    // onednn_graph_scratch_pool_entry_release_complete() then falls back to
    // the pre-fix (blocking, but correct for an unwatched event)
    // event_complete() query for that one entry.
    sycl::queue * get_event_watch_queue();

    // --- MoE join queue: the host-task joins of CPU expert jobs (llama.cpp-wfsl) ---
    // In-order and non-profiling, on queue_'s context and device, created on first use and drained with the
    // other queues. The hybrid MoE decode route joins each CPU expert job with a host task, submitted here
    // instead of on queue_. A host task's command has no queue of its own, so before posting it the SYCL
    // runtime queries the status of each device event it depends on, and the Level Zero driver answers a
    // query on an unsignaled event with a sched_yield on the submitting thread. On queue_ every join depended
    // that way on the device-expert kernel just submitted. Here a join's in-order predecessor is the previous
    // join, a host-task event with no native handle, which the runtime never queries. So this queue holds
    // joins only: a device command submitted here would become a join's predecessor. Returns nullptr if
    // construction failed (logged once); the joins then stay on queue_.
    sycl::queue * get_moe_join_queue();

    // The join queue, with the latest host task note_compute_host_task() recorded in *after (and *has_after
    // set) when there is one, which the join must depend on (llama.cpp-wfsl). A join on the join queue is
    // posted as soon as its predecessors complete, before its job's inputs are ready, and holds the runtime's
    // host-task thread until the job ends; a host task those inputs waited on that was posted after it could
    // never run. The latest one suffices: queue_ is in-order, so every earlier host task on it runs on the
    // worker before the latest, and a job's inputs are submitted before its join, so every host task they
    // reach was submitted, and recorded, before the join reads the record. The record is written on the
    // submitting thread right after each submit returns, so a later join on that thread cannot read a stale
    // event. Reached through unified_cache_moe_join_queue_for(), which checks that no host task is anywhere
    // else.
    sycl::queue * moe_join_queue_after(sycl::event * after, bool * has_after);

    // Records `e`, a host task just submitted on queue_ (llama.cpp-wfsl). Reached through
    // unified_cache_note_host_task().
    void note_compute_host_task(const sycl::event & e);

    // --- CPU expert job device signals (llama.cpp-qwn5) ---
    // The ring of host-signalled Level Zero events for the CPU expert jobs whose scatter goes on queue_, created on
    // queue_'s context on first use (see cpu-job-signal.hpp). Null when the ring cannot be made (logged once): the
    // jobs then keep their host-task joins. Shut down after the queues drain, abandoned with the other driver state
    // when SYCL is already gone. Reached through unified_cache_cpu_job_signal_acquire().
    std::shared_ptr<cpu_job_signal_ring> get_cpu_job_signal_ring();

    // The ring if one was made, else null; never makes one. For a host wait on queue_ that sleeps on the ring's gates
    // first (unified_cache_cpu_job_gates()), which must not create driver state as a side effect.
    std::shared_ptr<cpu_job_signal_ring> existing_cpu_job_signal_ring();

    // --- CPU expert job input markers (llama.cpp-42zj) ---
    // Arms *out on queue_ after `after` (see cpu_job_input_marker in cpu-job-signal.hpp). The host-pinned word is
    // made on first use; the serial is the next one, and the marker's device task is submitted under the same lock,
    // so on the in-order queue_ the word only advances. False, leaving *out unarmed and *why naming the reason, when
    // queue_ is not in order, the word cannot be made (tried once) or was let go at teardown, or the submit throws;
    // the word's creation and the first throw in the process are logged once the lock is released. Never waits.
    // Reached through unified_cache_cpu_job_input_marker_arm(). Only the submitter may take the optional event.
    bool arm_cpu_job_input_marker(const std::vector<sycl::event> & after,
                                  cpu_job_input_marker *           out,
                                  cpu_job_input_marker_refusal *   why,
                                  std::optional<sycl::event> *     submitted = nullptr);

    // Ensure a weight is cached, loading from src_ptr if needed
    // Returns device pointer, or nullptr if cache is full and eviction failed
    //
    // key: Stable identifier for cache lookup (no pointers, no layout)
    //   - For dense weights: GGUF data identity + tensor metadata (model_id scoped)
    //   - For MoE experts: model_id + aux_id (cache_uuid) + expert_id/layer_id
    // src_ptr: Source data to copy from (may change for same key)
    // If src_ptr differs from cached entry's src_ptr, data is re-uploaded
    //
    // For dense weights: layer_id=-1, expert_id=-1
    // For MoE experts: layer_id=N, expert_id=M
    void * ensure_cached(const ggml_sycl_cache_id & key,
                         const void *               src_ptr,
                         size_t                     size,
                         cache_entry_type           type,
                         int                        layer_id         = -1,
                         int                        expert_id        = -1,
                         ggml_layout_mode           layout           = GGML_LAYOUT_AOS,
                         bool                       validate_content = false);
    // === Direct Staging API ===
    // Simple arena allocate + fill + register.  No state machine.

    // Stage a dense weight: allocate from WEIGHT zone, fill (reorder or memcpy),
    // store in lookup table for inference-time resolution.
    // fill_fn: if non-null, called for AOS->SOA reorder; otherwise plain memcpy.
    // queue: BCS or CCS queue for the DMA/fill submission.
    direct_stage_result direct_stage_weight(ggml_sycl_cache_id   key,
                                            const void *         src_ptr,
                                            size_t               src_size,
                                            size_t               dst_size,
                                            ggml_layout_mode     layout,
                                            cache_layout_fill_fn fill_fn,
                                            const void *         fill_ctx,
                                            sycl::queue *        queue,
                                            mem_handle *         out_handle = nullptr);

    // Stage an expert tensor: same semantics as direct_stage_weight but uses
    // a separate lookup table for MoE experts.
    //
    // src_owner, when not empty, owns the allocation src_ptr lies in and is held by the caller for the call; an empty
    // handle records none. The entry the stage publishes records that allocation by identity, with src_ptr's offset in
    // it, when the allocation holds the whole source (unified_cache_entry::src_control_id); a hit or a revive keeps it.
    direct_stage_result direct_stage_expert(ggml_sycl_cache_id               key,
                                            const void *                     src_ptr,
                                            size_t                           src_size,
                                            size_t                           dst_size,
                                            ggml_layout_mode                 layout,
                                            cache_layout_fill_fn             fill_fn,
                                            const void *                     fill_ctx,
                                            sycl::queue *                    queue,
                                            mem_handle *                     out_handle = nullptr,
                                            const std::vector<sycl::event> & deps       = {},
                                            const mem_handle &               src_owner  = {});

    // Stage a contiguous run of experts from one MoE tensor into one
    // cache-owned WEIGHT allocation, then publish per-expert smart handles as
    // views into that allocation. This reduces model-load command count while
    // preserving per-expert resolution and refcount semantics.
    direct_stage_result direct_stage_expert_tensor(const std::vector<ggml_sycl_cache_id> & keys,
                                                   const void *                            src_ptr,
                                                   size_t                                  src_size,
                                                   size_t                                  expert_dst_size,
                                                   ggml_layout_mode                        layout,
                                                   cache_layout_fill_fn                    fill_fn,
                                                   const void *                            fill_ctx,
                                                   sycl::queue *                           queue,
                                                   std::vector<mem_handle> *               out_handles = nullptr);

    // Drop one cache-owned expert entry after all smart-handle leases have
    // been released. This is used for planner-owned PP/TG layout phase
    // switches; it refuses to free live handles and erases only transient raw
    // pointer mirrors after the canonical entry is gone.
    bool drop_expert_entry(ggml_sycl_cache_id key, const char * reason = nullptr);

    // Drop the given experts' entries whose materialized layout matches,
    // releasing the direct-table insert handles that pin them first.
    // Returns the number of cache entries dropped. Used by the phase-layout
    // swap to release the SOA residency after a successful XMX_TILED
    // rematerialization.
    size_t drop_expert_entries_for_tensor_layout(const std::vector<ggml_sycl_cache_id> & expert_keys,
                                                 ggml_layout_mode                        layout,
                                                 const char *                            reason = nullptr);

    // Withdraw one exact expert publication immediately, even when live leases
    // or an incomplete write prevent reclamation. New resolution fails as soon
    // as this returns; existing leases retain the allocation until release.
    // A REVIVABLE retire keeps the device entry direct staging published, and
    // finalizes nothing itself when it keeps one (see expert_retire_revival).
    expert_retire_status retire_expert_entry_exact(
        ggml_sycl_cache_id    key,
        ggml_layout_mode      layout,
        const char *          reason  = nullptr,
        expert_retire_revival revival = expert_retire_revival::NOT_REVIVABLE);

    // Lend one resident expert triplet to the host. Each member's device entry must own its storage exactly: an AOS
    // entry on the device, since only that layout keeps an expert's bytes contiguous from offset 0, not retired, whose
    // direct_alloc_owner is its whole allocation and not a view into a bulk tensor's shared one, not cache backing,
    // and held by nothing but the entry. What the host registration would refuse for is checked too, and a host id
    // that already has an entry, idle or not, refuses the triplet, as "host entry retiring" while that entry is
    // retired and waits for the deferred-free pass and as "host entry exists" while it is live: the registration never
    // replaces one, since a failed loan could not put a replaced entry back. One member that fails refuses the
    // triplet with a reason and leaves no state behind. Each member's device entry must hold its logical_bytes
    // ("device entry size" otherwise) and its owner must hold them too ("host storage too small"). Otherwise the
    // three D2H copies go on the DMA queue, each moving the member's logical_bytes from offset 0 of its device entry,
    // so a padded entry's tail stays behind, and each retaining its two owners until it completes; each device
    // entry's last write becomes its copy, so its storage is freed behind the copy; each member's id is handed to its
    // host copy's key and then its device entry is retired exactly, so no retire walks the cache for an entry to hand
    // the id to; then each host copy is registered at logical_bytes with register_host_expert_owned carrying its copy
    // as the ready event. A registration that fails anyway puts the device entries back. out.device_bytes is the device
    // entries' whole size, which the deferred-free pass gives back once each entry is reaped. Nothing here waits and
    // nothing asks an event's status. The caller holds the inventory mutex, forgets its own record of the device
    // lease, and flips the plan; it holds out.retired_leases until its publication bumps the exec-graph epoch or it
    // sets the eviction latch instead.
    //
    // Each member's owner is pinned host storage or the file mapping its device entry was staged from; an owner that
    // is neither pinned nor a file mapping refuses "host storage not pinned". A mapped member keeps no copy, since its
    // device entry holds the mapping's bytes: the entry must have recorded the owner's control id as its source's,
    // with the member's logical_bytes verbatim at an offset that lies inside the owner's allocation ("host storage not
    // the staging source" otherwise, checked with the rest before anything changes). No copy is submitted for it, its
    // device entry keeps its own last write, so its storage is freed behind the fill, and its host copy is registered
    // over the mapping's bytes at the recorded offset, holding the owner, with no ready event, as S1-PRELOAD registers
    // an expert it serves in place. out.host_mapped[i] names it.
    bool loan_expert_triplet(const expert_move_member members[3], expert_move_record & out);

    // Whether the cache holds the entry a move copies from, not retired: for a move to the host, the AOS device entry
    // direct staging filed under key; for a move to the device, the host copy published under key. The transaction
    // asks before it mints a member's storage, so a missing source stops it with the refusal the cache would give.
    // Only presence is asked: the storage is sized from the member's tensor, never from an entry, which may be padded.
    // Read under direct_stage_mutex_ and rw_mutex_, shared; the move checks again under its own locks, so an entry
    // that changes in between is refused there.
    bool has_expert_source(ggml_sycl_cache_id key, bool to_device) const;

    // Whether the AOS device entry direct staging filed under key, not retired and on the device, was staged from
    // `mapping`, a file mapping: the entry recorded `mapping`'s owner control id as its source's, its first `bytes` are
    // that source's verbatim, and the recorded offset with `bytes` from there lies inside the allocation `mapping`
    // owns. A loan of its triplet with that mapping as each member's owner then copies nothing for it, if the loan
    // accepts the triplet: shared or still-referenced storage, a short entry and an existing host entry are still
    // refused. It answers ahead of the loan, for a caller that chooses a member's storage from it. Read under
    // direct_stage_mutex_ and rw_mutex_, shared; the loan checks again under its own locks, so an entry that changes
    // in between is refused there ("host storage not the staging source").
    bool expert_device_staged_from(ggml_sycl_cache_id key, const mem_handle & mapping, size_t bytes) const;

    // Whether each device expert of the model in `slot` still holds the mapped file bytes a re-admit would read, the
    // precondition for dropping it to the mapping instead of writing it back. Off unless GGML_SYCL_EXPERT_MAPPED_PARITY
    // is 1 or flip (any other value is named once on stderr and leaves it off): 1 compares; flip also flips one byte of
    // the first read-back, so the compare must fail. Each compared expert is read back over the DMA queue and waited
    // on, so it runs only where nothing computes: the model's teardown calls it before any weight buffer is freed. It
    // prints one [EXPERT-MAPPED-PARITY] line to stderr, which partitions the model's device experts, and changes
    // nothing in the cache.
    void report_expert_mapped_parity(uint32_t slot);

    // Re-admit one lent triplet to the device, the inverse of loan_expert_triplet(). Each member's host copy must be
    // the one a loan published: a live AOS host-pinned entry under key whose direct_alloc_owner is its whole pinned
    // storage, which the direct mirror and the id mapping both name, with no device entry under the member's
    // direct-stage key (a withdrawn one the deferred-free pass has not reclaimed yet refuses as "device entry exists",
    // so a later boundary retries). A missing host copy refuses as "not lent", and one holding fewer than the member's
    // logical_bytes as "host copy size". Each member's owner must be exactly expert_triplet_member_bytes() of the
    // three members' staged_expert_bytes() as AOS (the triplet's slot when it has one, else the member's own staged
    // bytes), never less than logical_bytes ("device storage size").
    // One member that fails refuses the triplet with a reason and leaves no state behind. Otherwise the three H2D
    // copies go on the BCS queue behind the host copy's writes, each moving logical_bytes from offset 0 of the host
    // copy and retaining its two owners until it completes, so the pinned storage outlives the read whatever happens to
    // its entry; the tail past them is zero-filled on the same queue behind the copy, so the device entry, sized as its
    // storage and published behind the fill, reads as direct staging leaves an expert. Under direct_stage_mutex_ and
    // rw_mutex_, all three or none, each device entry is published IN_PROGRESS behind its last write and takes over
    // the direct mirror and the id mapping, then each host copy is retired exactly under every host id still naming
    // its storage; what follows the device entries' insertion allocates nothing. Nothing here waits and nothing asks
    // an event's status. The caller holds the inventory mutex, forgets its own record of the host lease, remembers the
    // device lease, and flips the plan.
    bool refill_lent_triplet(const expert_move_member members[3], expert_move_record & out);

    // Admit one host triplet to the device by name: refill_lent_triplet() with any pinned host copy as the source, not
    // only a loan's. Each member's host copy must be a live AOS entry under key whose direct_alloc_owner is its whole
    // pinned storage, the same base and the same size, so retiring the entry gives back exactly its bytes, and a slice
    // of a host zone, the provenance the copy path proves host USM by, so the copy is a direct DMA. Any other is
    // refused "host copy not pinned": an owner wider than its entry, or a copy that is no host-zone slice, such as one
    // served in place from a file mapping, which would bounce through a synchronous staged copy. A missing host copy
    // refuses as "not on host". The whole host entry is retired, its storage with it. The rest is the refill's: the
    // sizes, the same checks before anything is copied, all three or none, and nothing waits or asks an event's
    // status.
    bool admit_host_triplet(const expert_move_member members[3], expert_move_record & out);

    // Optional layout copies (unified_cache_entry::optional_layout).
    // mark_optional_layout() tags a dense weight's staged copy in `layout`.
    // A yield can release the device-resident, non-retired copies
    // weight_entry_reclaimable() accepts under OPTIONAL_LAYOUT_YIELD -- nobody
    // but the cache's own direct-stage mirror leases them.
    // optional_layouts_snapshot() is those copies as the fit reads them: a
    // copy of the zone KV is carved from, where each copy sits in it, and each
    // copy's pick. The fit (plan_runtime_kv_residency())
    // picks which to release, in groups; yield_optional_layouts_begin()
    // retires each group whole, if every copy in it is still the yieldable
    // copy the snapshot read, and skips it otherwise -- the refit then holds
    // the KV to what the zone places without it. The finish waits once for
    // every queue the cache orders frees against, reaps the retained handles
    // that still reference the copies' allocations (release_retained_referencing())
    // and returns their storage to its zone before it returns. A reader holds
    // its copy's lease until its work completes (acquire_layout_handle()), so a
    // copy being read is never yieldable; the wait is defence in depth.
    // Primaries are never touched. kv_layers_allocatable() is how many of
    // `layer_bytes` the zone can place now. Cold, context-admission-time
    // calls: not for a dispatch path.
    bool                         mark_optional_layout(ggml_sycl_cache_id key, ggml_layout_mode layout);
    optional_layout_snapshot     optional_layouts_snapshot();
    optional_layout_release      yield_optional_layouts_begin(const std::vector<optional_layout_pick_group> & groups);
    optional_layout_yield_result yield_optional_layouts_finish(optional_layout_release &   release,
                                                               const std::vector<size_t> & layer_bytes);
    size_t kv_layers_allocatable(const std::vector<size_t> & layer_bytes, const std::vector<size_t> & ahead = {});

    // Fast O(1) lookup for inference-time weight resolution.
    // Returns nullptr if not staged.  No allocation, no state machine.
    const weight_entry * lookup_weight(ggml_sycl_cache_id key) const;
    const weight_entry * lookup_expert(ggml_sycl_cache_id key) const;

    // Resolve an MoE expert tensor across both unified cache entries_ and
    // direct_expert_entries_.  The result gives callers explicit tier/device
    // metadata so dispatch code does not need SYCL pointer-type probes.
    expert_resolve_result resolve_expert(const expert_resolve_request & req);

    // Register a host-arena pointer directly as a HOST_PINNED expert entry.
    // ptr must be host-pinned memory (typically from host_zone_alloc(WEIGHT)).
    // No zone_alloc, no device copy.  Used by S1-PRELOAD for host-planned experts.
    bool register_host_expert(ggml_sycl_cache_id    key,
                              void *                ptr,
                              size_t                size,
                              ggml_layout_mode      layout,
                              mem_handle *          out_handle,
                              std::shared_ptr<void> allocation_owner);

    bool register_host_expert(ggml_sycl_cache_id key,
                              void *             ptr,
                              size_t             size,
                              ggml_layout_mode   layout,
                              mem_handle *       out_handle = nullptr) {
        return register_host_expert(key, ptr, size, layout, out_handle, {});
    }

    // Same, for host storage minted owner-first (unified_allocate_owner).  The
    // entry keeps allocation_owner as its direct_alloc_owner, so every lease on
    // it reports that allocation's provenance through owner_metadata(): the
    // copy path trusts a host source for a direct USM copy only on that
    // evidence (llama.cpp-36j0).  It also retains allocation_owner as the
    // entry's storage owner, so release is unchanged.  An invalid
    // allocation_owner registers ptr as unowned external storage.  A non-null
    // ready_event publishes the entry IN_PROGRESS behind it: a loan registers
    // its host copy while the D2H copy that fills it is still in flight.
    // replace_existing = false refuses when the key already has an entry, of
    // any state, instead of replacing an idle one with its storage: a loan
    // must be able to undo every registration it made (c-mwmr-3).
    // A non-null moved_from names the entry a move publishes this copy in
    // place of: a new entry takes that entry's model ownership, read under the
    // registration's locks, since the copy holds the same weight. The caller
    // keeps that entry in place until the registration returns; when it is
    // gone, the registration refuses with one WARN before anything changes.
    bool register_host_expert_owned(ggml_sycl_cache_id        key,
                                    void *                    ptr,
                                    size_t                    size,
                                    ggml_layout_mode          layout,
                                    mem_handle *              out_handle,
                                    const mem_handle &        allocation_owner,
                                    const sycl::event *       ready_event      = nullptr,
                                    bool                      replace_existing = true,
                                    const unified_cache_key * moved_from       = nullptr);

    // Register a host-arena pointer directly as a HOST_PINNED dense weight entry.
    // ptr must be host-pinned memory (typically from host_zone_alloc(WEIGHT)).
    // No zone_alloc, no device copy.  Used by S1-PRELOAD for host-planned dense weights.
    bool register_host_weight(ggml_sycl_cache_id    key,
                              void *                ptr,
                              size_t                size,
                              ggml_layout_mode      layout,
                              mem_handle *          out_handle,
                              std::shared_ptr<void> allocation_owner);

    bool register_host_weight(ggml_sycl_cache_id key,
                              void *             ptr,
                              size_t             size,
                              ggml_layout_mode   layout,
                              mem_handle *       out_handle = nullptr) {
        return register_host_weight(key, ptr, size, layout, out_handle, {});
    }

    // Placement-plan materialization authority.  In planned mode direct staging
    // and host registration are only legal while model load or an explicit
    // planner-owned migration holds this token; inference must resolve existing
    // mem_handles and route by their actual residency.
    void begin_planned_materialization(const char * reason);
    void end_planned_materialization();
    bool planned_materialization_active() const;

    // === Multi-Device Partial Row Loading ===

    // Load a contiguous row range of a weight tensor to this device with SOA reorder.
    // Used by 3-device tensor split: each device stores only its assigned rows.
    // The source data is AOS from host (mmap-backed), and the result is SOA on device.
    // Returns device pointer to the SOA-reordered partial tensor, or nullptr on failure.
    //
    // tensor_name: tensor name for cache key generation
    // src_host:    host pointer to the START of the row range (already offset by caller)
    // type:        quantized type (Q4_0, Q8_0, etc.)
    // ncols:       number of columns (ne[0]) in the tensor
    // row_start:   first row in the original full tensor
    // row_count:   number of rows in this partial range
    // device_idx:  resolved ggml SYCL device index
    void * load_partial_rows(const char *               tensor_name,
                             const ggml_sycl_cache_id & tensor_id,
                             const void *               src_host,
                             ggml_type                  type,
                             int64_t                    ncols,
                             int64_t                    row_start,
                             int64_t                    row_count,
                             int                        device_idx);

    // Look up a previously loaded partial weight for a given tensor/device/range.
    // Returns the device pointer, or nullptr if not loaded yet.
    void * get_split_weight_ptr(const char *               tensor_name,
                                const ggml_sycl_cache_id & tensor_id,
                                ggml_type                  type,
                                int64_t                    ncols,
                                int64_t                    row_start,
                                int64_t                    row_count,
                                int                        device_idx);

    // Free all partial row entries (called during cache shutdown or device cleanup).
    void free_partial_entries();

    // Check if entry is cached (without loading)
    bool is_cached(const ggml_sycl_cache_id & key, ggml_layout_mode layout) const;
    bool is_cached_any(const ggml_sycl_cache_id & key) const;

    // Get device pointer for cached entry (returns nullptr if not cached)
    void *         get(const ggml_sycl_cache_id & key, ggml_layout_mode layout);
    cache_ptr_view get_view(const ggml_sycl_cache_id & key, ggml_layout_mode layout);

    // Get device pointer, waiting for IN_PROGRESS entries to complete.
    // Fast path for cache lookup using shared_lock (reader-writer lock).
    // Returns device_ptr if entry exists, is READY, and layout matches.
    // Otherwise returns nullptr. Does not update the entry's last access.
    void * try_get_cached_fast(const ggml_sycl_cache_id & key_id, ggml_layout_mode layout);

    // Like try_get_cached_fast, but also returns device_ptr for IN_PROGRESS
    // entries whose fill is still running.  When the entry is IN_PROGRESS and
    // has a ready_event, *out_event is set and *out_has_event is true so the
    // caller can chain on it.
    // Returns nullptr only when the entry does not exist or layout mismatches.
    void * try_get_cached_with_event(const ggml_sycl_cache_id & key_id,
                                     ggml_layout_mode           layout,
                                     sycl::event *              out_event,
                                     bool *                     out_has_event);

    // get_by_data_ptr REMOVED — O(N) scan with zero callers (dead code)

    // Remove a cache entry (free device memory).
    void remove(const ggml_sycl_cache_id & key,
                cache_entry_type           type,
                int                        layer_id,
                int                        expert_id,
                ggml_layout_mode           layout);

    // NOTE: Reorder state is tracked in tensor->extra->optimized_feature, not in cache

    // === Pinning for Graphs ===

    // A pin is a flag, not a count: one unpin clears it whoever set it. pin() answers true only when this call set the
    // flag on an entry where it was clear; false for an entry already pinned, no entry, or an invalid key. A caller
    // that releases later should release only the pins it was answered true for.
    bool pin(const ggml_sycl_cache_id & key, ggml_layout_mode layout);
    void unpin(const ggml_sycl_cache_id &   key,
               ggml_layout_mode             layout,
               const placement_cache_read * retained_read = nullptr);
    void unpin_experts();
    void unpin_all();
    bool is_pinned(const ggml_sycl_cache_id & key, ggml_layout_mode layout) const;

    // === Bulk Pinning for Persistent Kernels ===
    // Pin all weights for a layer at once. Returns count of successfully pinned entries.
    // Only pins entries that exist in cache with matching layout.
    int pin_layer_weights(int layer_id, const layer_weight_set & weights, ggml_layout_mode layout);

    // Unpin all weights for a layer. Requires the same weight set used for pinning.
    void unpin_layer_weights(int layer_id, const layer_weight_set & weights, ggml_layout_mode layout);

    // Pin entire model weights (all layers). Returns total count of pinned entries.
    // layers: vector of layer_weight_set for each layer (index = layer_id)
    int pin_model_weights(int n_layers, const std::vector<layer_weight_set> & layers, ggml_layout_mode layout);

    // === Async Layer Prefetch for Persistent Kernels ===
    // Queue a layer for background prefetch (pins weights so they won't be evicted).
    // The prefetch worker thread will pin all weights for the layer and mark it ready.
    // Priority HIGH requests are placed at the front of the queue.
    void queue_layer_prefetch(int                      layer_id,
                              const layer_weight_set & weights,
                              ggml_layout_mode         layout,
                              prefetch_priority        priority = prefetch_priority::NORMAL);

    // Block until the specified layer is prefetched and ready.
    // Returns pointers to all cached weights for the layer.
    layer_weight_pointers await_layer(int layer_id);

    // Get the weight set (cache IDs) for a layer that has been prefetched.
    // Returns true and fills `out` if found, false otherwise.
    bool get_layer_weight_set(int layer_id, layer_weight_set & out) const;

    // Check if a layer has been prefetched and is ready (non-blocking).
    bool is_layer_ready(int layer_id) const;

    // Release a prefetched layer (unpins weights, allows eviction).
    void release_layer(int layer_id);

    // === Memory Management ===

    // Current memory used
    size_t used() const { return used_.load(); }

    // Total budget
    size_t budget() const { return budget_; }

    // Check if budget is exceeded (used > budget after eviction)
    bool is_budget_exceeded() const { return budget_exceeded_; }

    // Returns true if any weight has been evicted from device memory since the last
    // reclaim_weight_entries(); see has_evictions_ for what sets and clears it.
    // Used to disable graph replay and persistent TG with stale baked pointers.
    bool has_evictions() const { return has_evictions_.load(std::memory_order_acquire); }

    // Set the latch for device storage the cache released without setting it itself: an expert move's retires,
    // which finalize leaves out because the move's publication bumps the exec-graph epoch, when that publication
    // did not run (a lost plan swap, an exception). Without it those retired pointers would stay replayable.
    void latch_evictions() noexcept { has_evictions_.store(true, std::memory_order_release); }

    // Available memory
    size_t available() const {
        const size_t used = used_.load();
        return budget_ > used ? budget_ - used : 0;
    }

    // Fraction of budget currently used (0.0 to 1.0+)
    float budget_utilization() const {
        return budget_ > 0 ? static_cast<float>(used_.load(std::memory_order_relaxed)) / static_cast<float>(budget_) :
                             0.0f;
    }

    // Validate an optimized-path residency request against current WEIGHT-zone
    // capacity/fragmentation.  Rejection is structured and side-effect free:
    // no partial materialization, no forced eviction, and no forced free of live
    // handles.  Accepted plans retain any handles supplied by the request so
    // callers can attach the plan to descriptor/pointer-table lifetime.
    residency_plan reserve_residency(const residency_request & req);

    // Drain pending deferred frees at safe sync points (public accessor).
    // NEVER call during graph_compute — sycl::free() unmaps GPU page table
    // entries while in-flight kernels may still reference those addresses.
    // Call it only outside graph_compute_impl, after the queues that could
    // still read the freed memory have drained (for example after queue.wait()
    // in ggml_backend_sycl_synchronize()).
    // What a pass releases. DEFERRED_WALK, every pass but a teardown's: the ready deferred frees and the retired
    // entries nothing holds, except a revivable retire's room, which stays listed for a re-stage of its key or a zone
    // miss. ALL_READY, a cache teardown's: every listed room as well. Call it only after a device drain that
    // completed: on a queue with profiling only a drain lets the pass read a listed room's last write as done
    // (reclaim_event_ready_nonblocking). Which other commands may touch a listed block: retired_room_record.
    enum class reclaim_scope { DEFERRED_WALK, ALL_READY };
    void process_deferred_frees_public(reclaim_scope scope = reclaim_scope::DEFERRED_WALK);

    // Check if there are any pending deferred frees (device or host)
    bool has_pending_deferred_frees() const;

    // Raw VRAM budget before runtime reservations
    size_t base_budget() const { return base_budget_; }

    // llama.cpp-o3h1: the resolved GGML_SYCL_VRAM_BUDGET_PCT and the composed
    // external-headroom byte count the budget authority decided ONCE, at cache
    // construction (see unified-cache.cpp's compute_vram_budget_authority()).
    // Any code that needs "what budget_pct is this device using" or "how much
    // headroom did the arena leave outside itself" must read these, not
    // re-parse GGML_SYCL_VRAM_BUDGET_PCT or recompute headroom independently
    // -- that duplication is exactly the drift this ticket closed (six sites
    // disagreeing, two different hardcoded defaults for the same env var).
    int budget_pct() const { return budget_pct_; }

    size_t external_headroom() const { return external_headroom_; }

    // The raw, host-unified-adjusted device total the authority computed
    // budget_pct/external_headroom against (distinct from base_budget(),
    // which is the FINAL byte budget after both were applied).
    size_t authority_base_mem() const { return authority_base_mem_; }

    // llama.cpp-o3h1 quality review (final batch, F2): true only if
    // budget_pct()/external_headroom()/authority_base_mem() were actually
    // computed by compute_vram_budget_authority() -- false means this cache
    // was constructed via the set_unified_cache_budget() override path, and
    // those three getters are default-initialized fiction (100/0/0), not a
    // resolved authority. Check this before trusting them; prefer
    // ggml_sycl_device_budget_authority(device, ...) (unified-cache.hpp),
    // which does the check and falls back to computing fresh automatically.
    bool authority_resolved() const { return authority_resolved_; }

    // Bytes currently occupied by cached weights
    size_t weight_bytes() const { return used_.load(); }

    // Available VRAM for non-weight allocations (KV, compute, staging).
    // This is the budget headroom after weights + current runtime reservations.
    // Higher-level code uses this to size KV cache and compute buffers.
    size_t available_for_compute() const {
        return available();  // budget_ - used_, already accounts for reserved_
    }

    // Force eviction to free at least bytes_needed
    // Returns actual bytes freed
    size_t evict(size_t bytes_needed);

    // Evict cache entries and synchronously flush deferred frees so that
    // used_ is decremented and VRAM is truly released.  Unlike evict(),
    // which defers actual sycl::free behind barrier events, this method
    // waits on the queue and processes deferred frees before returning.
    // Used by unified_alloc() to make room for runtime allocations.
    size_t evict_and_flush(size_t bytes_needed);

    // --- Async DMA eviction (P7) ---

    // Poll in-flight D2H evictions and finalize completed ones.
    // Reclaims arena/device space, removes device entry.
    // Call at safe sync points
    // (between graph_compute calls, after queue drain).
    // Returns number of entries finalized.
    size_t finalize_evictions();
    size_t finalize_evictions_locked();  // Caller must hold rw_mutex_ (unique)

    // Re-promote a weight back to device VRAM.
    // With plan-driven placement, re-promotion is handled by the
    // normal ensure_cached path (re-reads from mmap).  Returns nullptr.
    void * promote_to_device(const unified_cache_key & key, size_t size);

    // === Stats ===

    size_t hits() const { return hits_.load(); }

    size_t misses() const { return misses_.load(); }

    float hit_rate() const {
        size_t total = hits_.load() + misses_.load();
        return total > 0 ? float(hits_.load()) / total : 0.0f;
    }

    size_t dense_count() const;
    size_t expert_count() const;
    size_t used_bytes(cache_entry_type type) const;

    // Number of entries in the cache (for diagnostics).
    size_t entry_count() const {
        std::shared_lock<std::shared_mutex> lock(rw_mutex_);
        return entries_.size();
    }

    // Returns total VRAM bytes used by weight entries for a specific layer.
    // Used by KV tier manager to co-locate KV with layer weights.
    size_t get_layer_vram_bytes(int layer_id) const;

    // Returns total VRAM bytes held by unpinned MoE expert entries that
    // could be evicted to make room for KV layer promotion.
    size_t evictable_expert_bytes() const;

    void print_stats() const;

    // Seal the layout pool to prevent new chunk allocations after S1-PRELOAD.
    // All dense weights are loaded by then; further layout requests (e.g. late
    // MoE experts) that don't fit in existing chunks will fall back to
    // individual allocations instead of wasting a full 256 MB chunk.
    // Pre-allocate device pool chunks for `total_bytes` of layout allocations.
    // Must be called BEFORE any BCS H2D copies to avoid sycl::malloc_device
    // stalling the BCS engine.  Returns number of new chunks allocated.
    // Charges each chunk incrementally to the VRAM budget so that
    // available-space queries reflect the reduced capacity.
    size_t pre_grow_layout_pool(size_t total_bytes) {
        if (!layout_pool_) {
            return 0;
        }
        const size_t chunk_size = layout_pool_->get_default_chunk_size();
        // Subtract existing free space in pool
        size_t       pool_free  = 0;
        {
            size_t total_chunk = layout_pool_->total_chunk_bytes();
            size_t total_used  = layout_pool_->total_used_bytes();
            pool_free          = (total_chunk > total_used) ? (total_chunk - total_used) : 0;
        }
        if (pool_free >= total_bytes) {
            return 0;
        }
        const size_t deficit       = total_bytes - pool_free;
        const size_t chunks_needed = (deficit + chunk_size - 1) / chunk_size;
        size_t       chunks_grown  = 0;
        for (size_t i = 0; i < chunks_needed; i++) {
            // Check budget before each chunk.
            size_t avail =
                (budget_ > used_.load(std::memory_order_relaxed)) ? budget_ - used_.load(std::memory_order_relaxed) : 0;
            if (chunk_size > avail) {
                GGML_LOG_WARN("[UNIFIED-CACHE] pre_grow: budget exhausted after %zu/%zu chunks\n", chunks_grown,
                              chunks_needed);
                break;
            }
            size_t physical = layout_pool_->grow_one_chunk();
            if (physical == 0) {
                break;
            }
            // Charge immediately so the next iteration sees reduced capacity.
            used_.fetch_add(physical, std::memory_order_relaxed);
            chunks_grown++;
        }
        if (chunks_grown > 0) {
            GGML_LOG_INFO("[DEVICE-POOL] pre_grow: %zu/%zu chunks (%.1f MB) for %.1f MB working set\n", chunks_grown,
                          chunks_needed, chunks_grown * chunk_size / (1024.0 * 1024.0),
                          total_bytes / (1024.0 * 1024.0));
        }
        return chunks_grown;
    }

    void seal_layout_pool() {
        if (layout_pool_) {
            layout_pool_->seal();
        }
    }

    // === Placement Plan (P4) ===
    // Priority-based static weight placement computed at model load time.
    // When active, S1-PRELOAD uses the plan to decide VRAM vs host placement
    // instead of first-come-first-served.  Gated by GGML_SYCL_VRAM_ARENA=1.

    // C++17 atomic shared_ptr publication. Readers must retain the returned
    // owner for the complete operation; no plan reference escapes a snapshot.
    void set_placement_plan_snapshot(std::shared_ptr<const lifecycle_plan_snapshot> snapshot) {
        std::atomic_store_explicit(&placement_plan_snapshot_, std::move(snapshot), std::memory_order_release);
    }

    std::shared_ptr<const lifecycle_plan_snapshot> get_placement_plan_snapshot() const {
        return std::atomic_load_explicit(&placement_plan_snapshot_, std::memory_order_acquire);
    }

    // A hint in front of the locked republish-into-empty: the key of the owning
    // load, bound to the plan publication epoch, for which a locked pass found this
    // cache is not one of the plan's devices (0: none).  It only lets a later call for
    // the same owner skip the inventory lock; the locked pass stays the authority, a
    // different owner never matches, and any later publication changes the epoch, so a
    // re-plan that adds this device cannot be hidden by it.  Written under
    // g_tensor_inventory_mutex.
    uint64_t into_empty_skip_key() const { return into_empty_skip_key_.load(std::memory_order_acquire); }

    void set_into_empty_skip_key(uint64_t key) { into_empty_skip_key_.store(key, std::memory_order_release); }

    // The owner a foreign-plan notice was last logged for, so it prints once per owner.
    uint64_t into_empty_foreign_key() const { return into_empty_foreign_key_.load(std::memory_order_acquire); }

    void set_into_empty_foreign_key(uint64_t key) { into_empty_foreign_key_.store(key, std::memory_order_release); }

    // The queue the cache was built on (queue_), which the cache's own allocations and copies use.
    sycl::queue & get_queue() { return queue_; }

    // Memset/memcpy operations that dispatch to GPU or CPU based on handle location.
    void memset(const mem_handle & h, int value, size_t size, sycl::queue & stream);
    void memcpy(const mem_handle & dst, const mem_handle & src, size_t size, sycl::queue & stream);

    // === Arena methods (merged from vram_arena) ===

    // Reserve VRAM arena using 1- or N-chunk allocation.  device_total_vram
    // is passed by the caller because the ctor may run inside ggml_sycl_init()
    // static init, where dereferencing ggml_sycl_info() to query total VRAM
    // would deadlock.  Pass 0 to fall back to "size by budget alone".
    bool arena_reserve(sycl::queue & queue,
                       size_t        budget_bytes,
                       size_t        max_alloc_size,
                       size_t        safe_max_alloc_size,
                       size_t        scratch_bytes,
                       size_t        onednn_bytes,
                       size_t        runtime_bytes,
                       size_t        device_total_vram);

    // Ensure the VRAM arena's fixed zones match the latest planner inputs.
    // If an early arena exists but has no live zone allocations or chunk
    // leases, it may be rebuilt with larger planned zones. Live arenas are
    // never force-reset or force-freed. False when the zones cannot be sized:
    // when `refusal` is given it is written with the reason and each zone's
    // need (the sizes this call decided on) and have (the arena's zones).
    // A rebuild whose teardown refuses is refused too, and no arena is
    // reserved after it. A teardown that refused before it freed a chunk left
    // the arena as it was, so a later call may try the rebuild again; while
    // one that refused after it freed a chunk has left the arena partly freed
    // and closed, every call refuses for it, whatever the zones hold.
    // A rebuild that live allocations block keeps the zones as they are when
    // the oneDNN Graph scratch floor is all they lack
    // (zone_arena_shortfall_is_reservation_only): the call returns true and
    // describes the ONEDNN zone by what it holds (zone_onednn_plan_keep_short),
    // unless `options` asks to release a PP MoE ring that alone holds the
    // arena first (zone_arena_ensure_options::ring_release_first).
    bool ensure_planned_arena_zones(zone_arena_refusal *              refusal = nullptr,
                                    const zone_arena_ensure_options & options = {});

    // Is arena active?
    bool arena_active() const { return zone_backed(); }

    // The zones have backing and zone routing applies.
    bool zone_backed() const { return arena_base_ != nullptr; }

    // The device's backing kind, fixed at construction.
    ggml_sycl_arena_backing_type arena_backing() const { return arena_backing_; }

    // Base pointer.
    void * arena_base() const { return arena_base_; }

    // Total arena size.
    size_t arena_total_size() const { return arena_size_; }

    // (zone_alloc / zone_free / zone_settle are private — use
    //  unified_cache_zone_alloc / unified_cache_zone_reclaim free functions)

    // Check if a pointer belongs to the VRAM arena.
    bool vram_owns(const void * ptr) const;

    // Check if a pointer belongs to a specific zone.
    bool zone_owns(vram_zone_id zone, const void * ptr) const;

    // Convert pointer to arena offset (SIZE_MAX if not owned).
    size_t ptr_to_offset(const void * ptr) const;

    // Convert arena offset to pointer.
    void * offset_to_ptr(size_t offset) const;

    // Zone capacity and usage.
    size_t zone_capacity(vram_zone_id zone) const;
    // The committed planned capacity only, never a bound load's view. Read off
    // a VM device it is a plan defect.
    size_t zone_capacity_committed(vram_zone_id zone) const;
    // The calling thread's bound load transaction's to-commit capacity. Read
    // off a VM device it is a plan defect.
    size_t zone_capacity_to_commit(vram_zone_id zone) const;
    size_t zone_used(vram_zone_id zone) const;
    size_t zone_available(vram_zone_id zone) const;
    size_t zone_largest_free(vram_zone_id zone) const;
    // The bytes of the oneDNN weights and activations scratch pair that lie inside the arena, which a kept ONEDNN zone
    // must go on holding, and which a failed load's restore of the zone's snapshot keeps room for. A buffer allocated
    // outside the arena takes none of the zone. Takes no lock.
    size_t arena_held_onednn_pair_bytes();
    // The plan this cache stored for its own ONEDNN zone (onednn_zone_plan_ below; the default plan while none is
    // stored). A reader that holds only a device id asks that device's existing cache. Takes onednn_zone_plan_mutex_
    // alone.
    zone_onednn_plan onednn_zone_plan_load() const;
    // A failed load's restore (load_published_record::restore); see the definition. Takes onednn_zone_plan_mutex_.
    void             onednn_zone_plan_put_back(const zone_onednn_plan & written, const zone_onednn_plan & prior);
    // Stores `plan` as the zone plan. Only two callers may: the ensure, for the zone it built from that plan, and the
    // published terms' restore (load_published_terms::restore), which stores it with the device's other terms. It is
    // public for the restore alone; any other caller would describe the zone by a plan it was not built from. Takes
    // onednn_zone_plan_mutex_ alone.
    void             onednn_zone_plan_store(const zone_onednn_plan & plan);
    // Both free-space figures of one zone, read together under its allocator group's mutex: the
    // allocators' figures are only coherent under it (zone_available and zone_largest_free read
    // them bare), with the zone's capacity and used bytes read at the same instant. For a zone with its
    // own allocator (RUNTIME, SCRATCH, ONEDNN: the zones the reports print) the four figures satisfy
    // used + available == capacity; WEIGHT in single-chunk mode takes its availability from the KV
    // allocator, so that identity is not promised for it. Takes the group mutex, so a caller already
    // inside the group (an allocation, a refusal) must not call it. False when no arena is active.
    bool   zone_free_figures(vram_zone_id zone,
                             size_t &     capacity,
                             size_t &     used,
                             size_t &     available,
                             size_t &     largest_free);
    // The size of every free block of the allocators `zone` draws on, read under its allocator group's mutex, in no
    // order: the free space zone_largest_free reports the top of, block by block. WEIGHT in single-chunk mode is the
    // KV allocator's blocks, so free KV room reads as WEIGHT room, as it is. Diagnostic: it walks every block, so a
    // caller asks it once, never per allocation. Takes the group mutex, so a caller already inside the group must not
    // call it. False, with `sizes` empty, when no arena is active.
    bool             zone_free_block_sizes(vram_zone_id zone, std::vector<size_t> & sizes);
    // A count that moves each time `zone` could have gained room: a block went back to an allocator it draws on, or
    // those allocators were made or reset. It never moves for an allocation or a refusal, so a request the zone
    // refused under one value is refused again while the value stands. It is kept per allocator group, the unit room
    // is shared in (KV and WEIGHT are one group), and not per cache: RUNTIME and SCRATCH give blocks back at every
    // graph, so a cache-wide count would move at every boundary and say nothing about WEIGHT. It starts at 0 with the
    // cache. Takes no lock.
    uint64_t         zone_room_epoch(vram_zone_id zone) const noexcept;
    void   dump_live_zone_allocations(vram_zone_id zone, const char * where, size_t max_entries = 32) const;

    // What the oneDNN PP scratch admits on this cache's ONEDNN zone when `plan` describes it: the plan's halves and its
    // pair bound over the zone's capacity (zone_onednn_pp_admission_of); none while the cache has no arena. Takes no
    // lock.
    zone_onednn_pp_admission         onednn_pp_admission_with(const zone_onednn_plan & plan) const;
    // What it admits now: onednn_pp_admission_with the stored plan. The op arm and the graph-entry walk read it
    // (unified_cache_get_onednn_pp_pair_bound). Takes onednn_zone_plan_mutex_ alone.
    zone_onednn_pp_admission         onednn_pp_admission() const;
    // What it admits now with the generation of the zone state it was read from (zone_onednn_pp_admission_stamped): the
    // plan and the generation together, the zone's capacity after them. Each zone sizing or restore of the plan settles
    // the dense scratch plan on it (zone_onednn_pp_admission_settle). Takes onednn_zone_plan_mutex_ alone.
    zone_onednn_pp_admission_stamped onednn_pp_admission_stamped() const;

    const vram_zone & get_zone(vram_zone_id zone) const { return arena_zones_[static_cast<int>(zone)]; }

    // Number of chunks.  Usually 1 (a single sycl::malloc_device covers the
    // budget); >1 only on systems where the runtime enforces a hard
    // per-allocation cap below the budget and the single-chunk attempt
    // fails (e.g. stock libze on smaller GPUs).
    int chunk_count() const { return static_cast<int>(arena_chunks_.size()); }

    // === Arena chunk lease API (llama.cpp-dyhdl) ===
    // Reference-count VRAM arena chunks while any mem_handle holds a raw
    // pointer derived from them.  Complementary to the vtf7f cache_entry
    // refcount: cache_entry prevents cache-layer invalidation; chunk lease
    // prevents sycl::free of the underlying VRAM allocation.
    //
    // Returns -1 when the pointer is not owned by the arena (safe no-op on
    // release).  Otherwise returns the chunk index (0..N-1).
    //
    // Each lease is also counted by the tag it was taken with, and its release
    // names the same tag, so the counts by tag sum to the chunks' leases and an
    // arena rebuild refused for leases can say who holds them. The count is one
    // relaxed atomic add on each side and takes no lock: the lease paths are
    // per-resolve hot paths and the count is read only for a diagnostic.
    // With GGML_SYCL_LEASE_HOLDERS=1 the tagged acquire also files the take's
    // call stack in the holder table, writes the holder slot into `tag` and
    // counts the lease there; the caller keeps that tag for the release. With
    // the knob off the tag is left as it came. The untagged acquire is for a
    // caller that keeps no tag: its lease counts as untagged, in holder slot 0.
    int      arena_find_chunk(const void * ptr) const;
    int      arena_acquire_chunk_lease(const void * ptr);
    int      arena_acquire_chunk_lease(const void * ptr, chunk_lease_tag & tag);
    // A mem_handle move hands its lease to a new keeper. With the knob on and the lease counted in a named slot, the
    // lease is counted again under the stack of the move whose address `tag.pc` recorded, keeping the take it came
    // from, and `tag.holder` is updated; otherwise nothing changes. Never throws.
    void     arena_move_chunk_lease_holder(chunk_lease_tag & tag) noexcept;
    void     arena_release_chunk_lease(int chunk_idx, const chunk_lease_tag & tag = chunk_lease_tag());
    bool     arena_chunk_has_leases(int chunk_idx) const;
    uint32_t arena_chunk_lease_count(int chunk_idx) const;
    uint32_t arena_chunk_lease_count_at(const chunk_lease_tag & tag) const;
    // The leases by site, each site apart from the copies of its handles, written into `out` (`size` bytes, always
    // NUL-terminated when `size` is not 0) as " site=N" for every count that is not zero, and empty when all are.
    // Returns the counts' sum. It writes only into the caller's buffer and allocates nothing, so a teardown can call it
    // after it has closed the arena.
    uint32_t arena_chunk_lease_census(char * out, size_t size) const noexcept;

    // Host pinned-pool chunk lease API (dyhdl) — routes through host_arena_.
    // Returns pinned_chunk_pool::INVALID_CHUNK_HANDLE (UINT64_MAX) on miss.
    // Safe to call even when host_arena_ is null (returns miss).
    uint64_t host_acquire_chunk_lease(const void * ptr);
    // noexcept: its one caller, mem_handle::release_lease_state, is. A drop that empties an orphaned SCRATCH chunk's
    // last lease releases the chunk through release_marked_chunk(), which allocates nothing.
    void     host_release_chunk_lease(uint64_t handle) noexcept;

    // Destroy arena (free all chunks). A refusal records its cause, which arena_teardown_refusal() reads. One that
    // refuses before it has freed a chunk puts the arena back as it was: each allocator group in the state it had, each
    // retired authority reopened at the generation its handles carry. One that could not free a chunk after it freed
    // another leaves the arena partly freed and closed, and frees no chunk a lease still holds.
    bool arena_destroy();

    // Why the last teardown of this cache's arena refused: NONE when none refused since the last one completed. A cause
    // zone_arena_teardown_left_closed() names left the arena partly freed and closed to new allocations, no arena may
    // be reserved over it, and a later refusal keeps that cause.
    zone_arena_teardown_refusal arena_teardown_refusal() const {
        return arena_teardown_refusal_.load(std::memory_order_acquire);
    }

    // The release of the last model: with no model live, it gives back what this cache sized for one, so the next load
    // plans and builds as a first load does. In order: it waits once for the device work submitted before it, releases
    // the PP MoE oneDNN ring, the oneDNN scratchpad pair and the pooled oneDNN Graph scratch, drains the queued frees,
    // then tears the arena down, which hands its memory back to the device. It stops at the first thing that holds on,
    // with an ERROR line that names it (a WARN for what a failed load's own buffers hold at its abort, and at a load's
    // start, LOAD_START, a WARN that names the holders, since one still there once the failed model is freed is a
    // leak), and releases nothing after it; nothing is reaped, evicted or reset over a live handle. An arena a failed
    // load's buffers hold at its abort (LOAD_ABORTED) marks the release deferred
    // (last_release_deferred); the start never sets that mark, and only a release that empties the cache clears it.
    // The next load's start reserves the arena of a cache it emptied again (reserve_released_arena). It reserves
    // nothing itself and never throws: an exception ends it with an ERROR naming `site`.
    unified_cache_last_release release_for_no_live_model(const char * site, unified_cache_release_cause cause) noexcept;

    // The start of a load: a cache whose arena the last release tore down reserves its early arena again from the
    // published terms, as the constructor did. True when there is nothing to reserve or the reserve succeeded; false
    // with `refusal` written when it failed, and the cache stays released, so the next load's start tries again.
    bool reserve_released_arena(zone_arena_refusal * refusal);

    // A failed load's buffers held this cache's arena at its abort's release, and no release has emptied the cache
    // since. The next load's start, before its reserve, runs that release again for a cache that answers true.
    bool last_release_deferred() const { return last_release_deferred_.load(std::memory_order_acquire); }
#ifdef GGML_SYCL_ALLOCATOR_TRANSACTION_TESTING
    void       test_zone_boundary_check(vram_zone_id zone) { zone_boundary_check(zone); }
    mem_handle test_scratch_pool_owner() const;
#endif
    bool resources_shutdown_ = false;
    bool drain_all_queues_noexcept() noexcept;

    // Abandon arena without freeing (for shutdown when SYCL context is invalid).
    void arena_abandon();

    // Each zone has an independent incarnation. Settling one zone cannot make
    // handles in an unrelated zone stale.
    uint64_t arena_generation(vram_zone_id zone = vram_zone_id::RUNTIME) const {
        return arena_generations_[static_cast<size_t>(zone)].load(std::memory_order_acquire);
    }
    std::shared_ptr<arena_authority> arena_authority_snapshot(vram_zone_id zone) const;

    // Register the compute queue so deferred frees wait for in-flight kernels.
    // Without this, evicted VRAM pointers can be freed while GPU kernels on the
    // compute queue still reference them → GPU page fault → DEVICE_LOST.
    void set_compute_queue(sycl::queue * q) { compute_queue_ = q; }

    // Called at the start of a new model load.  Model-load IDs are deliberately
    // unique, so stale direct/model weight entries from a previous load cannot
    // be resolved by the new graph and must not keep occupying the WEIGHT arena.
    //
    // `mode` is the discriminator, NOT in_use_count: the two call sites want
    // opposite behaviour (llama.cpp-0qlw).  The default keeps the safer of the
    // two for callers that have not stated a purpose.
    void reset_model_weight_entries(weight_reclaim_mode mode = weight_reclaim_mode::LOAD_BOUNDARY);

    // === Model lifetime (llama.cpp-0qlw) ===
    // Publish which model slots are currently live.  Reclaim paths never free an
    // entry a live slot owns.
    void set_live_model_mask(uint32_t mask);

    // A model's load has finished: claim every entry it can now resolve.  Called
    // after S1-PRELOAD, so it covers both what this load staged and anything it
    // reused from an earlier model (identical GGUF weights dedupe to one entry).
    void test_mark_all_entries_touched_by_load(uint64_t load_txn_id);
    bool     test_mark_entry_touched_by_load(ggml_sycl_cache_id key, ggml_layout_mode layout, uint64_t load_txn_id);
    uint64_t test_entry_pending_load_txn(ggml_sycl_cache_id key, ggml_layout_mode layout) const;
    // The lease count of the AOS device entry direct staging published for key, in *in_use; false when there is none
    // (erased, or never staged). A retired entry still answers until the deferred-free pass erases it.
    bool     test_expert_device_entry_in_use(ggml_sycl_cache_id key, uint32_t * in_use) const;
    // The lease count and retired flag of the host entry register_host_expert published for key, and, in *owner, the
    // allocation metadata of the owner it holds (empty without one); false when there is none. The owner's provenance
    // is what the copy path reads to decide whether a copy from the entry is direct (llama.cpp-sif1).
    bool     test_expert_host_entry_state(ggml_sycl_cache_id key,
                                          uint32_t *         in_use,
                                          bool *             retired,
                                          alloc_metadata *   owner = nullptr) const;
    // Retain a reference to a staged weight's allocation owner until `event`,
    // as a retained handle the context plan knows nothing of: what a yield
    // finds still referencing a copy after its reap.
    bool     test_retain_owner_until_event(ggml_sycl_cache_id key, ggml_layout_mode layout, sycl::event event);
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // Test-only: the last clears the eviction latch, which production code must never do outside a reclaim.
    // The walks of entries_ the id remap has made over the cache's life (id_remap_walks_).
    uint64_t test_id_remap_walks() const noexcept;
    // The entries the retired-entry finalize has visited over the cache's life (retired_entry_visits_).
    uint64_t test_retired_entry_visits() const noexcept;
    // The retired-key set names exactly the retired entries entries_ holds, as many as retired_pending_count_ counts
    // (unless an insert could not allocate). O(entries); only the tests use it.
    bool     test_retired_index_consistent() const;
    // An insert into the retired-key set failed and no finalize has rebuilt the set since.
    bool     test_retired_index_incomplete() const;
    // The key `id` maps to, in *out; false when the id maps to nothing.
    bool     test_id_mapping(ggml_sycl_cache_id id, unified_cache_key * out) const;
    // Whether the AOS device entry direct staging published for key is retired, in *retired, and kept by a revivable
    // retire, in *revivable; false when there is none.
    bool     test_expert_device_entry_retired(ggml_sycl_cache_id key, bool * retired, bool * revivable) const;
    // The source the AOS device entry direct staging published for key records: its owner control id, its offset and
    // its verbatim byte count (unified_cache_entry::src_control_id and the two after it); false when there is none.
    bool     test_expert_device_entry_source(ggml_sycl_cache_id key,
                                             uint64_t *         control_id,
                                             size_t *           offset,
                                             size_t *           verbatim_bytes) const;
    // Whether that entry's room is in the retired-room list, in *listed; false when there is no such entry.
    bool     test_expert_retired_room_listed(ggml_sycl_cache_id key, bool * listed) const;
    // Copies the owner of that entry's listed room into the retained store until `event`, as a fill's copy record
    // holds a block's owner until its copy's event and the store's drain; false when the entry has no listed room.
    bool     test_retain_retired_room_owner_until_event(ggml_sycl_cache_id key, sycl::event event);
    // Clear has_evictions_, as reclaim_weight_entries() does, so a case starts from a clean latch.
    void     test_reset_evictions_latch() noexcept;
#endif
    size_t   retired_pending_count_for_test() const noexcept {
        return retired_pending_count_.load(std::memory_order_acquire);
    }

    void test_fail_next_host_registration_insert() noexcept { fail_next_host_registration_insert_ = true; }

    // The next insert into the retired-key set throws std::bad_alloc, as an allocation failure would: the retire
    // still happens, the set is left incomplete, and the next finalize rebuilds it.
    void test_fail_next_retired_index_insert() noexcept { fail_next_retired_index_insert_ = true; }

    bool note_model_load_abort(uint64_t load_txn_id) noexcept;
    void note_model_load_end(uint32_t slot, uint64_t load_txn_id);

    // A model has been destroyed: drop its ownership bit, then UNPIN and reclaim
    // every entry no live model owns.  The unpin is load-bearing -- evict_one()
    // skips pinned entries and ggml_sycl_preload_model_weights() pins every dense
    // weight it caches, so without it a dead model's weights are unreachable by
    // LRU and this is the only reclaimer left.  Returns entries reclaimed.
    size_t release_model_slot(uint32_t slot);

    // === Buffer lifetime (universal provenance) ===
    // A SYCL backend buffer is the second minting occasion for weight
    // provenance, and its entries are an ownership class of their own -- NOT
    // "unattributed".  A live buffer's entries are never reclaimed; a dead
    // buffer's are reclaimable in every mode, and one still leased after its
    // buffer is gone is a leak and is reported as one.
    //
    // Buffer owners cannot be a bit in live_model_mask_ (32 slots, one buffer
    // per test case), so liveness is a set keyed by the tagged owner id that
    // ggml_sycl_cache_id::model_id already carries.
    void   note_buffer_owner_live(uint64_t owner_id);
    // Retire the owner and drop the entries it still holds. Returns the number
    // of entries erased; leased entries are preserved, not force-reaped.
    size_t note_buffer_owner_dead(uint64_t owner_id);
    bool   buffer_owner_live(uint64_t owner_id) const;

    // Diagnostics / tests.
    uint32_t live_model_mask() const;

    // The load boundary of a model (llama.cpp-3f0i). Publishes which other models are live, reaps the weights the
    // reclaim rule takes at a load boundary, and records what the live models then hold in the shared KV+weight zone,
    // which this load's planners leave to them. Called before the load allocates anything.
    void begin_model_load(uint32_t live_mask);

    // The end of that load, committed or not: the figure below was its own, so it is cleared.
    void end_model_load();

    // The shared-zone bytes the live models held when the load in progress began; 0 with no other model live and
    // outside a load. The load's own allocations are never in it, so every re-plan of the load reads the same figure.
    // The lifecycle registry refuses a model teardown while a load is active (Registry::prepare_teardown).
    size_t   other_models_held_bytes() const;
    size_t   owner_tagged_entry_count() const;

    void reset_stats();
    // Debug/testing helper: verify internal maps are consistent.
    bool validate() const;

    // Reserve non-cache runtime buffers (compute, KV, etc.)
    void update_reserved_bytes(size_t reserved_bytes);

    // Hot set control (MoE experts)
    void set_hot(const ggml_sycl_cache_id & key,
                 cache_entry_type           type,
                 int                        layer_id,
                 int                        expert_id,
                 ggml_layout_mode           layout,
                 bool                       hot);
    void clear_hot_experts(int layer_id);

    // Track cache entries pinned for in-flight kernels.
    // tests/test-unified-cache-unpin-event.cpp drives this directly on the
    // cache's dma_queue_, bypassing a real binbcast op, to observe the
    // released-only-after-completion property (see get_dma_queue()).
    void unpin_on_event(const ggml_sycl_cache_id & key, ggml_layout_mode layout, const sycl::event & event);

    // A slice function submits the slice's work on `queue` after `deps` and returns an event that completes only after
    // every read of `device_slice` it queued (a barrier or marker submitted last on `queue` does). stream_dma holds the
    // slot's owner until that event and no longer, so an earlier or default-constructed event frees the slot under it.
    using dma_stream_slice_fn = sycl::event (*)(sycl::queue &                    queue,
                                                void *                           device_slice,
                                                size_t                           slice_bytes,
                                                size_t                           offset_bytes,
                                                const void *                     ctx,
                                                const std::vector<sycl::event> & deps);
    using dma_stream_copy_fn  = sycl::event (*)(sycl::queue &                    queue,
                                               void *                           device_slice,
                                               size_t                           slice_bytes,
                                               size_t                           offset_bytes,
                                               const void *                     src_ptr,
                                               size_t                           src_size,
                                               const void *                     ctx,
                                               const std::vector<sycl::event> & deps);

    // A handout of the pool. `buffers` and `owners` are the handout's own copies, both taken under the pool's lock, so
    // `buffers[i]` and `owners[i]` name the same allocation for the handout's whole life, and a holder keeps its
    // buffers allocated across a resize, which queues the pool's own owners for a free.
    struct dma_staging_buffers {
        std::vector<void *>     buffers;
        size_t                  count       = 0;
        size_t                  slice_bytes = 0;
        std::vector<mem_handle> owners;
    };

    // Device-resident DMA staging buffer pool (for streaming).
    bool get_dma_staging_buffers(size_t slice_bytes, size_t count, dma_staging_buffers & out);

    struct dma_stream_result {
        // `event` remains as the compatibility spelling for terminal_event.
        sycl::event   event;
        sycl::event   terminal_event;
        sycl::queue * queue              = nullptr;
        bool          ok                 = false;
        bool          submitted          = false;
        bool          used_mmap_direct   = false;
        bool          mmap_direct_failed = false;
        // llama.cpp-5efe C4: the source is a file mapping (alloc_registry::is_file_mapped), which no device may read
        // (design 5efe §5.3, P3). A typed, counted refusal checked at entry, before copy_fn: it is deterministic, so a
        // caller never retries it at a smaller slice, and routes it to the CPU executor (a host-tier weight runs there).
        bool          refused_file_mapped = false;
        size_t        slices             = 0;
        size_t        slice_bytes        = 0;
        size_t        buffer_count       = 0;
        // llama.cpp-o3h1 final fix cycle (spec re-review, F2 residual,
        // c-53u5): captures e.what() from stream_dma()'s own
        // `catch (const std::exception & e)` when a slice submission
        // throws. The exception object itself does not survive past that
        // catch, so a caller (mmq.cpp) that needs to classify the failure
        // -- e.g. to route a driver resource-exhaustion signal through the
        // shared fallback ladder instead of aborting -- has only this text
        // to work from. Empty when stream_dma() never entered that catch
        // (including the ok=true case).
        std::string   failure_message;
    };

    dma_stream_result stream_dma(const cache_ptr_view &           src,
                                 size_t                           total_bytes,
                                 size_t                           slice_bytes,
                                 size_t                           buffer_count,
                                 dma_stream_slice_fn              slice_fn,
                                 const void *                     ctx,
                                 const std::vector<sycl::event> & deps,
                                 dma_stream_copy_fn               copy_fn     = nullptr,
                                 // The caller's own file and function, defaulted at the call site, name the
                                 // caller in the stream_dma_non_device_arrivals dump key (two callers in
                                 // one file, the mul_mat stream and the MoE expert stream, stay apart).
                                 // Pass nothing.
                                 const char *                     caller_file = __builtin_FILE(),
                                 const char *                     caller_func = __builtin_FUNCTION());
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // copy_to_device_async on the cache's queue, so the outside-materialization counter's device test reaches each
    // chokepoint the design names (docs/design/sycl-mmap-host-tier.md §5.3, §7 C4 test-sycl-file-mapped-bounce).
    sycl::event copy_to_device_async_for_testing(void * dst, const void * src, size_t size) {
        return copy_to_device_async(dst, src, size, {}, nullptr);
    }

    // Queues the DMA staging pool's buffers for a deferred free and empties the pool, as a resize does. A successful
    // resize always leaves a pool, and shutdown_unified_cache() refuses while an owner the pool holds is live, so a
    // test that builds a pool releases it with this.
    void release_dma_staging_buffers_for_testing();
#endif

    // Defer freeing host allocations until the associated event completes.
    void defer_host_free(void * ptr, size_t size, const sycl::event & event);

    // === OneDNN FP16 Scratch Buffers ===
    // Pre-allocated buffers for dequantized weights and converted activations.
    // These avoid per-op allocations that cause OOM with large KV caches.

    struct onednn_scratch_buffers {
        void * weights          = nullptr;  // Dequantized weights (N*K*2 bytes)
        void * activations      = nullptr;  // Converted activations (M*K*2 bytes)
        size_t weights_size     = 0;
        size_t activations_size = 0;
    };

    // Reserve scratch buffers for oneDNN FP16 path.
    // Called lazily during inference from the mul_mat dispatch path, sized for the
    // matmul at hand. The timing is load-bearing: by then the VRAM arena is active
    // with live weight leases, so ensure_planned_arena_zones() cannot rebuild it (its
    // live-lease refusal correctly blocks that, and forcing eviction is forbidden).
    // weights_size: max(N*K*2) across all layers (usually FFN down: 14336*4096*2)
    // activations_size: max(M*K*2) where M=max_batch, K=max_dim
    // So when the request exceeds the planned ONEDNN arena zone (a path-scoped
    // sizing predicate under-estimated for this model), the reservation grows
    // instead of failing: the planned zone size is raised and an arena re-plan is
    // attempted for the rare case where the arena is still empty, but the buffers
    // normally come from unified_alloc() outside the zone, under mem_handle
    // ownership.
    bool reserve_onednn_scratch(size_t weights_size, size_t activations_size);

    // Get scratch buffers. Returns false if not reserved or sizes exceed reserved.
    // Caller must hold onednn_scratch_mutex_ via lock_onednn_scratch().
    bool get_onednn_scratch(size_t weights_needed, size_t activations_needed, onednn_scratch_buffers & out);
    bool acquire_onednn_scratch_reservation(size_t                 weights_needed,
                                            size_t                 activations_needed,
                                            onednn_scratch_buffers & out,
                                            onednn_scratch_token * token);
    void release_onednn_scratch_reservation(onednn_scratch_token token);

    // Lock/unlock for scratch buffer access (RAII recommended)
    std::unique_lock<std::mutex> lock_onednn_scratch() { return std::unique_lock<std::mutex>(onednn_scratch_mutex_); }

    // Check if scratch is reserved
    bool has_onednn_scratch() const { return onednn_weights_scratch_ != nullptr; }

    bool onednn_scratch_from_arena() const {
        return arena_active() && onednn_weights_scratch_ && onednn_activations_scratch_ &&
               vram_owns(onednn_weights_scratch_) && vram_owns(onednn_activations_scratch_);
    }

    const char * onednn_scratch_source_name() const {
        if (has_onednn_scratch()) {
            return onednn_scratch_from_arena() ? "arena" : "direct-device";
        }
        return arena_active() ? "arena-lazy" : "direct-device-lazy";
    }

    // Get reserved sizes
    size_t onednn_weights_scratch_size() const { return onednn_weights_scratch_size_; }

    size_t onednn_activations_scratch_size() const { return onednn_activations_scratch_size_; }

#if GGML_SYCL_DNNL
    // oneDNN Graph SYCL allocator backing (llama.cpp-gwno / S4 root cause,
    // jmc5 c-uxch): the compiled SDPA partition's ~12 MiB scratch is allocated
    // by oneDNN itself on every dnnl::graph::sycl_interop::execute() unless
    // the engine is built with a dnnl::graph::allocator (see make_engine() in
    // common.hpp). These two serve that allocator's malloc/free callbacks
    // (onednn_graph_sycl_malloc/free, declared further below) from the SAME
    // ONEDNN VRAM zone reserve_onednn_scratch() already uses for the
    // primitive-API path, so a request is a host-side TLSF suballocation,
    // not a zeMemAllocDevice/xe_vm_bind round trip. Falls back to a real
    // mem_handle-owned allocation only if the zone has no room.
    void * onednn_graph_scratch_alloc(size_t size, size_t alignment, sycl::queue * q);
    // `event` is the completion event oneDNN hands back for the compiled
    // partition's submission (may be null in principle; oneDNN's SYCL interop
    // always supplies one for a real execute). See the .cpp definition for
    // the three reclaim branches this resolves to and why they are NOT
    // symmetric: ONEDNN-zone with TP inactive reclaims immediately
    // (in-order-queue safety), ONEDNN-zone with TP active defers via
    // enqueue_deferred_zone_free() (the in-order-queue argument does not
    // hold under TP), and DIRECT-fallback parks in the reuse pool (a real
    // release past the per-size depth goes through
    // retain_handles_until_event()). A parked DIRECT entry is reusable at
    // once under the same in-order-queue argument, and only after its
    // release completes otherwise (llama.cpp-jwjz; see
    // onednn_graph_scratch_in_order_reuse_allowed()).
    void   onednn_graph_scratch_free(void * ptr, const sycl::event * event);

    // Peak bytes concurrently outstanding across every onednn_graph_scratch_alloc()
    // call that had not yet been freed (zone-backed and DIRECT-fallback
    // combined), high-water rather than current -- lets the lead's teardown
    // log answer "did N MiB actually fit in the planned zone" for a run that
    // already finished. Zero if the allocator was never used this process.
    size_t onednn_graph_scratch_high_water_bytes() const { return onednn_graph_scratch_high_water_bytes_; }

    // llama.cpp-jwjz: the cap on outstanding DIRECT Graph-scratch bytes that
    // onednn_graph_scratch_alloc() enforces for this cache, read the same way
    // the allocator reads it. The oneDNN SDPA dispatcher sizes its query-row
    // chunks to half of it (fattn-onednn-chunk.hpp), so a full chunk's buffer
    // and the last chunk's buffer fit under it together.
    size_t onednn_graph_scratch_direct_cap() const;

    // llama.cpp-ufix: the cap under `ceiling` (0 none), and the ceiling the arena's zones were sized under
    // (zone_arena_ensure_options::graph_direct_cap_ceiling). The environment's cap takes none.
    size_t onednn_graph_scratch_direct_cap_under(size_t ceiling) const;

    size_t onednn_graph_direct_cap_ceiling() const {
        return onednn_graph_direct_cap_ceiling_bytes_.load(std::memory_order_acquire);
    }

    // llama.cpp-0oxf: how many times the DIRECT Graph-scratch path had to
    // wait for headroom to free up under the cap before it was allowed to
    // allocate -- polling until one of three exit conditions is met: a
    // same-size entry in the request's own bucket becomes USABLE and can be
    // reused with nothing evicted, the general eviction sweep frees enough
    // headroom by releasing pooled entries of any size, including this
    // one's, whose release events have completed, or the poll loop's own
    // total deadline (kOnednnGraphDirectWaitTotalTimeoutMs) elapses with
    // neither having happened. The counter increments before the loop
    // starts, so it also counts waits that timed out, not only waits that
    // resolved. A request larger than the cap on its own takes a separate
    // early-out that returns before this increment, so such a request is
    // never counted here at all. Exposed for tests and for the teardown log
    // line; see the private ledger this counts against in the member
    // declarations further below.
    // Unlocked read, same convention as onednn_graph_scratch_high_water_bytes()
    // just above -- advisory/diagnostic, not synchronized with the writer.
    size_t onednn_graph_scratch_direct_wait_count() const { return onednn_graph_scratch_direct_wait_count_; }

    // Current outstanding DIRECT (not-yet-confirmed-released) Graph-scratch
    // bytes. Exposed for tests: test-sycl-onednn-graph-scratch-direct.cpp's
    // parked-allocation setup reads this before and after one DIRECT
    // allocation and asserts the delta equals exactly the requested size --
    // proof the accessor tracks a real charge rather than staying inert,
    // without needing to allocate through the same private path being
    // tested to observe it.
    // Unlocked read, same convention as onednn_graph_scratch_high_water_bytes()
    // above -- advisory/diagnostic, not synchronized with the writer.
    size_t onednn_graph_scratch_direct_outstanding_bytes() const {
        return onednn_graph_scratch_direct_outstanding_bytes_;
    }

    // llama.cpp-0oxf: how many DIRECT allocations were served from the
    // size-bucketed reuse pool (onednn_graph_scratch_reuse_pool_) instead of
    // a fresh unified_alloc()/zeMemAllocDevice round trip. Exposed for tests
    // and diagnostics -- a healthy long run should show this climbing while
    // onednn_graph_scratch_direct_wait_count() and the DIRECT allocation
    // count stay flat once the pool has "warmed up" with one entry per
    // distinct in-flight shape.
    size_t onednn_graph_scratch_pool_hit_count() const { return onednn_graph_scratch_pool_hit_count_; }

    // See the private counters' own comments for what each answers. Exposed
    // for tests and for the teardown/context-reclaim summary line.
    size_t onednn_graph_scratch_pool_miss_count() const { return onednn_graph_scratch_pool_miss_count_; }

    size_t onednn_graph_scratch_pool_eviction_count() const { return onednn_graph_scratch_pool_eviction_count_; }

    size_t onednn_graph_scratch_pool_peak_bytes() const { return onednn_graph_scratch_pool_peak_bytes_; }

    // llama.cpp-c6ah: how many completion-flag slab slots have been
    // PERMANENTLY retired -- never returned to the free list -- because
    // onednn_graph_scratch_clear_pool_locked() removed their owning entry
    // while its marker kernel was still in flight (see that function's own
    // comment for why the slot cannot be reused). Monotonically
    // non-decreasing for the life of the process; a value approaching the
    // slab's fixed capacity (256) means parks are silently degrading to the
    // blocking event_complete() fallback one slot at a time, with only a
    // once-only WARN at full exhaustion to notice it by -- exposed here, and
    // in the DIRECT pool summary log line, so a long-running process does
    // not need to wait for that WARN to see it coming. Same unlocked-read
    // convention as the other counters on this page.
    size_t onednn_graph_scratch_flag_slot_retired_count() const {
        return onednn_graph_scratch_flag_slot_retired_count_;
    }

    // llama.cpp-c6ah: test-only instrumentation accessor -- true if ANY
    // entry currently parked in the
    // `size` bucket is release-complete per
    // onednn_graph_scratch_pool_entry_release_complete() (the same choke
    // point every real reader uses -- flag_slot's generation-tagged slab
    // read when armed, the event_complete() fallback otherwise; not the
    // pool's resolve/usability check, which also requires the entry to be
    // device-resident and correctly aligned). Locks onednn_graph_scratch_mutex_
    // itself (unlike the advisory unlocked counters above) because it walks
    // the live pool map rather than reading one already-atomic-adjacent
    // counter. Exists so a test can POLL a parked entry's completion
    // without itself allocating -- an allocation attempt would consume/
    // reuse the very entry being inspected, changing the thing it is
    // trying to observe. Returns false unconditionally (never touches the
    // pool) when GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS is not set, the same
    // gate every other hook in this file uses.
    bool onednn_graph_scratch_pool_entry_flag_true_for_test(size_t size);

    // llama.cpp-c6ah: test-only diagnostic accessors, gated the same way as
    // every other hook in this file -- return a sentinel (-1 / 0 / 0) when
    // GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS is not set. Each returns the FIRST
    // entry found in the `size` bucket's flag_slot/flag_generation, or -1/0
    // if that bucket is empty or does not exist -- exist so a test can
    // observe WHETHER a park was armed (flag_slot >= 0) and WHICH
    // generation it holds, without inferring it indirectly from timing.
    // Locks onednn_graph_scratch_mutex_ itself, same as
    // onednn_graph_scratch_pool_entry_flag_true_for_test() above.
    int32_t  onednn_graph_scratch_pool_entry_flag_slot_for_test(size_t size);
    uint32_t onednn_graph_scratch_pool_entry_flag_generation_for_test(size_t size);
    // The completion-flag slab's current free-list size -- lets a test
    // confirm exactly how many slots a reclaim call returned (or did not
    // return) to the free list, rather than inferring it from whether a
    // later park happened to get armed.
    size_t   onednn_graph_scratch_flag_slot_free_list_size_for_test();
    // llama.cpp-jwjz: makes this cache's DIRECT pool hand back only entries
    // whose release has completed, the policy it applies under TP, so a test
    // on a TP-less process can still exercise the skip-an-in-flight-entry
    // paths. A no-op unless GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS is set, like
    // every other hook in this file.
    void     onednn_graph_scratch_force_completion_gated_reuse_for_test(bool force);

    // Public, self-locking entry point: releases (for real) every pooled
    // DIRECT Graph-scratch buffer, then logs the pool summary -- clear
    // before log, same order as the body below and for the same reason
    // (logging first would under-report the summary by the pool's own live
    // contents at that moment). `context` names the call site for the log
    // line (e.g. "context reclaim", "runtime context update", "module
    // shutdown (pre-census)"). Called internally at arena_reserve()'s
    // context-reclaim branch; also called externally (via
    // unified_cache_reclaim_onednn_graph_scratch_pool() below) from
    // ggml_backend_sycl_set_runtime_context() -- a pooled buffer must not
    // survive a runtime n_ctx/n_ubatch change any more than it should
    // survive a full context/model teardown, since the shape it was sized
    // for may no longer be requested again -- and, as of llama.cpp-me60,
    // from shutdown_unified_cache() itself, once per live cache unless SYCL
    // is already shutting down (llama.cpp-5ot1) or that cache's queue
    // context is already invalid (llama.cpp-3lgu), BEFORE its pre-teardown
    // census (a parked DIRECT entry's own EXTERNAL_EXACT allocation control
    // would otherwise refuse that census). Genuine cache teardown ALSO
    // still routes through shutdown_resources() further down (which logs
    // its own teardown summary ahead of its own early-return paths and
    // clears the pool again -- a no-op by then): the pre-census call above
    // runs first and does the real work; the later call in
    // shutdown_resources() finds nothing left to reclaim.
    void onednn_graph_scratch_reclaim_pool(const char * context) {
        std::lock_guard<std::mutex> lock(onednn_graph_scratch_mutex_);
        // Clear BEFORE logging, not after: logging first would under-report
        // the summary by exactly the pool's live contents at that moment,
        // since clear_pool_locked()'s own eviction-count increments would
        // not have happened yet.
        onednn_graph_scratch_clear_pool_locked();
        onednn_graph_scratch_log_pool_summary_locked(context, /*at_teardown=*/false);
    }
#endif

    struct pp_moe_onednn_scratch_slot {
        uint32_t   slot            = std::numeric_limits<uint32_t>::max();
        uint64_t   generation      = 0;
        uint32_t   refcount        = 0;
        void *     weight          = nullptr;
        void *     activation      = nullptr;
        void *     output          = nullptr;
        size_t     weight_size     = 0;
        size_t     activation_size = 0;
        size_t     output_size     = 0;
        mem_handle weight_owner;
        mem_handle activation_owner;
        mem_handle output_owner;
        // Allocated from the arena's shared KV zone (the weight slot never is).
        bool       activation_in_kv_zone = false;
        bool       output_in_kv_zone     = false;
    };

    bool reserve_pp_moe_onednn_scratch(size_t   weight_slot_bytes,
                                       size_t   activation_slot_bytes,
                                       size_t   output_slot_bytes,
                                       uint32_t ring_depth);
    // llama.cpp-ibj0: explicit whole-ring release, distinct from
    // release_pp_moe_onednn_scratch_slot() below (which releases one CLAIMED
    // dispatch's lease, not the ring itself). reserve_pp_moe_onednn_scratch()'s
    // own "already sufficient, reuse without reallocating" fast path never
    // shrinks the physical ring, so a caller that needs the RUNTIME zone's
    // accounting to track a SMALLER re-plan exactly must release first. Fails
    // (returns false, ring left untouched) if any slot -- claimed or retired
    // -- is still in use; see the .cpp definition for the full contract.
    bool release_pp_moe_onednn_scratch_ring();
    // Bytes the physical ring -- current and retired slots -- holds in the
    // shared KV zone, read from the slots themselves.
    size_t pp_moe_onednn_kv_zone_bytes_held();
    bool claim_pp_moe_onednn_scratch_slot(uint32_t slot, pp_moe_onednn_scratch_slot & out);
    void release_pp_moe_onednn_scratch_slot(uint32_t slot, uint64_t generation);
    bool get_pp_moe_onednn_scratch_slot(uint32_t slot, pp_moe_onednn_scratch_slot & out);

    // === Persistent Scratch Buffers ===
    // Named scratch buffers for persistent kernels (TG optimization).
    // Unlike oneDNN scratch which is shared, these are dedicated per named buffer.
    // Used for: intermediate activations, work counters, temporary storage.

    // Reserve a persistent scratch buffer by name.
    // If buffer already exists with sufficient size, returns true without reallocating.
    // If buffer exists but is too small, it is freed and reallocated.
    // pin: if true, buffer is protected from eviction (default true)
    bool reserve_persistent_scratch(const std::string & buffer_name, size_t size_bytes, bool pin = true);

    // Get pointer to a persistent scratch buffer.
    // Returns nullptr if buffer doesn't exist.
    void * get_persistent_scratch(const std::string & buffer_name);

    // Release (free) a persistent scratch buffer.
    void release_persistent_scratch(const std::string & buffer_name);

    // Check if a persistent scratch buffer exists
    bool has_persistent_scratch(const std::string & buffer_name) const;

    // Get size of a persistent scratch buffer (0 if not found)
    size_t get_persistent_scratch_size(const std::string & buffer_name) const;

    // === Compute Arena ===
    // Pre-reserved VRAM region for compute scratch buffers.
    // Reserved BEFORE S1-PRELOAD so weights cannot consume all VRAM.
    // When the VRAM arena is active, arena_alloc()/arena_free()/arena_reset()
    // route through the SCRATCH TLSF zone. Outside arena mode, the legacy
    // bump allocator is still used as a fallback.
    // pool_leg does NOT cache arena pointers — they are ephemeral per graph.
    //
    // arena_bytes: total VRAM to reserve for compute scratch.
    // Returns true if reservation succeeded.
    bool reserve_compute_arena(size_t arena_bytes);

    // Try to sub-allocate from the compute arena (256-byte aligned).
    // Returns nullptr if arena is not reserved or has insufficient space.
    void * arena_alloc(size_t size);

    // Release a compute-arena allocation.
    // In VRAM arena mode, this returns the block to the SCRATCH TLSF zone.
    // Outside arena mode, the legacy bump allocator only supports LIFO reclaim.
    void arena_free(void * ptr, size_t size);

    // Reset compute scratch state between graph_compute invocations.
    void arena_reset();

    // Check if a pointer belongs to the compute arena.
    bool arena_owns(const void * ptr) const;

    // Current compute arena capacity and usage.
    size_t compute_arena_capacity() const;
    size_t compute_arena_used() const;

    // The bytes the zone plan says the SCRATCH zone must hold, which every graph start demands free
    // (zone_scratch_planned_next); 0 until an arena was planned.
    size_t scratch_zone_planned_bytes() const { return scratch_zone_planned_bytes_.load(std::memory_order_acquire); }

    // === Inference Scratch Pool (epoch-refcounted, llama.cpp-2757 / iiff Option C) ===
    // Pre-allocated VRAM pool for per-op temporaries (Q8_1, FP16 dequant, etc.),
    // split into a small ring of equal-sized regions. Call reserve_scratch_pool()
    // once at context creation with the max scratch size needed across all ops.
    // get_scratch()/return_scratch() are lock-free bump allocation/refcount
    // within the CURRENT region — zero malloc, zero free. scratch_pool_epoch_boundary()
    // (called once per graph_compute boundary) rewinds the current region when
    // its live count is back to zero, or rotates to the next region and leaves
    // a still-live one untouched; see scratch_pool_region below and the .cpp
    // for the full rotation policy.

    // Reserve the scratch pool.  Must be called before get_scratch().
    // Returns true if allocation succeeded (or pool already large enough).
    bool reserve_scratch_pool(size_t pool_bytes);

    // Get a scratch buffer from the current region.  Returns nullptr if that
    // region is exhausted (same failure contract as before regions existed).
    // The returned pointer is valid until return_scratch() or until
    // scratch_pool_epoch_boundary() rotates its region away while still live
    // (in which case the region -- and this pointer -- lingers rather than
    // being reused, so the pointer stays valid; it simply won't be rewound
    // until released).
    void * get_scratch(size_t size);

    // Release a scratch buffer.  Decrements its region's live (epoch) count --
    // this IS the reclaim signal scratch_pool_epoch_boundary() reads at the
    // next boundary; it does not itself move the bump offset.
    void return_scratch(void * ptr, size_t size);

    // Epoch boundary: rewind the current region if its live count is zero, or
    // rotate to the next ring region if not (never force-rewinding a live
    // region).  Call once between graph_compute invocations.
    //
    // Named for what it does, not "reset": every allocation from this pool
    // already returns its own epoch count via return_scratch() above, so by
    // the time this runs there is nothing left for it to force-reclaim
    // (iiff Option C step 1, llama.cpp-2757) -- it settles the epoch
    // boundary (rewind if clean, rotate if not, refuse if the whole ring is
    // still live); it does not perform a scheduled bulk reset. See
    // docs/backend/sycl-memory-design.md's "Epoch-refcounted transient
    // zones" section and its "Step 4" subsection (llama.cpp-37ba) for why
    // the epic's acceptance criterion is worded against this name.
    void scratch_pool_epoch_boundary();

    // Per-epoch scratch pool capacity (one region's usable bytes -- the
    // sizing contract callers plan against, e.g.
    // unified_cache_reserve_moe_q8_1_scratch()) and high-water mark.
    // scratch_pool_size_ is the larger, kScratchPoolRegionCount x TOTAL
    // footprint; deliberately not exposed here so a caller comparing its
    // planned demand against "capacity" gets the number that sizing
    // contract actually means.
    size_t scratch_pool_capacity() const { return scratch_pool_region_bytes_; }

    size_t scratch_pool_hwm() const {
        size_t hwm = 0;
        for (const auto & region : scratch_pool_regions_) {
            if (region.hwm > hwm) {
                hwm = region.hwm;
            }
        }
        return hwm;
    }

    // === Live VRAM Queries ===
    // Query actual free VRAM from Level Zero (not just budget accounting).
    // Includes a safety margin for driver internals.

    // Actual free VRAM on the device (L0 query minus safety margin).
    size_t available_device() const;

    // Budget headroom: budget_ - used_ (what the cache thinks is available).
    size_t available_budget() const { return available(); }

    void * host_pool_alloc(size_t size, size_t alignment = 64);
    void   host_pool_free(void * ptr, size_t size);

    // Split by semantics (iiff Phase 3 / llama.cpp-37ba), not by zone alone:
    // both share the same internal implementation (host_zone_settle(), below
    // the friend list) but the two callable names tell the truth about what
    // each caller gets, instead of one name ("reset") that lied for two of
    // three zones. Each asserts the zone it was written for; passing the
    // wrong one is a caller bug, not a valid alternate path.
    //
    // SCRATCH/STAGING: every allocation in these zones already frees itself
    // individually the instant its own mem_handle releases (iiff Option C
    // step 2, llama.cpp-lbm3) -- there is nothing left here to reclaim by the
    // time this runs. This is a liveness/audit checkpoint only: it refuses
    // loudly if something is unexpectedly still live, and does nothing
    // otherwise. It is NOT how these zones' memory gets freed.
    void host_zone_boundary_check(host_zone_id zone);

    // KV: not converted by this epic (context-lifetime, on-demand reclaim at
    // context-switch time -- see arena_reserve()) -- this is a REAL bulk
    // reclaim, refused only while the zone still holds a live allocation.
    void host_zone_reclaim(host_zone_id zone);

    void   host_zone_free(host_zone_id zone, void * ptr);
    size_t host_zone_used(host_zone_id zone) const;
    size_t host_zone_capacity(host_zone_id zone) const;
    size_t host_zone_reserved_capacity(host_zone_id zone) const;
    // The bytes `zone` can still hand out without growing: host_zone_no_growth_bound() less what it holds, or the
    // capacity less what it holds for a zone with no bound, never below zero. A request that forbids host-zone growth
    // is refused past it.
    size_t host_zone_no_growth_room(host_zone_id zone) const;
    // Largest single-chunk contiguous free block in `zone`. Used by callers
    // that must hand out a contiguous pointer (the SYCL host buffer type)
    // and therefore cannot consume a fragmented multi-segment allocation.
    size_t host_zone_largest_free_block(host_zone_id zone) const;
    // Grow the given host zone by `additional_bytes`. Returns false when the
    // phase gate or pool budget blocks growth. Callers should treat a false
    // return as a hard failure and fall back to non-pinned allocation.
    bool   host_zone_grow(host_zone_id zone, size_t additional_bytes);
    // Releases the device's empty marked SCRATCH chunks first. False only when a withdrawn chunk survives, so the pool
    // refused the rebuild by name (with GGML_SYCL_STRICT_LEASES=1 it aborts instead); a capacity shortfall returns
    // true with the zones unconfigured and the reserved figures zeroed, as before.
    bool   configure_host_zones(size_t weight_bytes, size_t kv_bytes, size_t staging_bytes, size_t scratch_bytes);
    bool   host_zones_configured() const;
    // One grow_zone(SCRATCH, request) call, the host SCRATCH demand ledger's only growth (§4.4 "Ensure capacity").
    // Prints `[HOST-ARENA] SCRATCH zone grown by %.1f MB for compute buffers` when it grows.
    bool   grow_scratch_zone(size_t request_bytes);
    // This cache's host SCRATCH demand ledger and the zone operations it ensures capacity with. `chunk_cap` is the
    // host buffer chunk cap the demands split at (GGML_SYCL_HOST_BUFFER_CHUNK_MB). False when host zones are not
    // configured, so there is no SCRATCH zone to ensure.
    bool   host_scratch_ledger_ops(size_t chunk_cap, host_scratch_ledger ** ledger, host_scratch_zone_ops * ops);

    // === The SCRATCH marked set (docs/design/sycl-mmap-host-tier.md §4.4) ===
    // The chunks a transaction returned: withdrawn from zone allocation and filed here, each with the owner whose
    // transaction returned it, until a release frees them. Every release goes through release_marked_chunk() or its
    // _locked core, which erases the chunk's entries in the same step. Lock order (canon §12.5): marked_set_mutex_
    // (L4, last) and then the pool's mutex_ (L5, first); no backing is released under either, and
    // tests/test-sycl-marked-set-lock-order-gate.py pins it.
    //
    // RETURN / RETURN_TO_MARK: withdraw and file `chunk_idxs`, and release at once each one already empty.
    size_t               host_scratch_return_chunks(const std::vector<size_t> & chunk_idxs, uint64_t owner);
    // The begin entry, right after a scheduler creation: release every empty marked chunk, whatever its owner. Only a
    // chunk of `owner` that is still in use is reported by name.
    size_t               host_scratch_begin_release(uint64_t owner);
    // The owner's end, before its backend context is deleted: release each of its empty chunks and mark the rest
    // orphaned, so the free that empties one, or its last lease's drop, releases it.
    size_t               host_scratch_owner_end(uint64_t owner);
    // The public form, for a caller holding neither lock: the orphaned chunk's emptying free and last lease's drop.
    pinned_chunk_release release_marked_chunk(size_t chunk_idx) noexcept;
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // Test accessors: the set's entries, and those for one chunk.
    size_t marked_entries() const;
    size_t marked_entries(size_t chunk_idx) const;

    // The cache's pinned pool, for the SCRATCH return's device REDs (§7 C4: "the fixture is the fixture cache's pinned
    // pool"); null when the cache has none.
    pinned_chunk_pool * host_arena_for_testing() const { return host_arena_.get(); }
#endif

    // === The SCRATCH transaction (docs/design/sycl-mmap-host-tier.md §4.4, §M75) ===
    // One transaction per context, keyed by `owner` (its backend context's host_zone_owner_id). While it is open, each
    // SCRATCH chunk this cache's zone grows on the transaction's own thread is recorded in it, by the ledger's ensure
    // and by the miss path alike. OPEN opens the auto-n_ubatch trial's transaction. MARK opens the reserve's own when
    // none is open, and records the chunk count. RETURN_TO_MARK files the chunks grown since the mark and keeps the
    // transaction open. KEEP closes it; its chunks stay ordinary capacity. RETURN closes it, drops the context's demand
    // and files every chunk. Filing is host_scratch_return_chunks(). Returns the chunks the step moved. The
    // transactions sit under host_scratch_txn_mutex_, a leaf held alone (canon §12.5); the filing runs after it drops.
    size_t host_scratch_trial(host_scratch_trial_op op, uint64_t owner, uint32_t n_ubatch);
    // The grow hook: `chunk_idx`, a chunk the SCRATCH zone just appended, is charged to the open transaction of the
    // calling thread, if any. Called with no lock held.
    void   host_scratch_trial_note_grow(size_t chunk_idx);
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // Test accessors: whether `owner` has an open transaction, and its chunk count (0 when none is open).
    bool   host_scratch_trial_active(uint64_t owner) const;
    size_t host_scratch_trial_chunks(uint64_t owner) const;
#endif

    size_t pinned_pool_budget() const { return host_arena_ ? host_arena_->budget() : 0; }

    size_t pinned_pool_committed() const { return host_arena_ ? host_arena_->allocated() : 0; }

    // The grain the plan's host bytes round to: GGML_SYCL_PINNED_CHUNK_MB, else the pool's 2 GiB default.
    size_t pinned_pool_chunk_size() const {
        return host_arena_ ? host_arena_->chunk_size() : pinned_chunk_pool::CHUNK_SIZE;
    }

    size_t pinned_pool_chunk_count() const { return host_arena_ ? host_arena_->chunk_count() : 0; }

    bool   contains_pinned(const void * ptr) const;
    bool   contains_pinned_backing_allocation(const void * ptr, size_t size) const;
    size_t pre_allocate_host_pool(size_t total_bytes);

    // TEST-ONLY SEAM — do not call from production code.  NOT deprecated.
    //
    // This carried [[deprecated("use unified_alloc()")]] until llama.cpp-og9dt,
    // and that advice was wrong: neither named alternative can replace it.
    //   - unified_alloc() creates NO cache entry, so is_cached()/get()/remove()/
    //     evict()/pin()/used() cannot observe the allocation at all.
    //   - ensure_cached() host-falls-back when eviction is impossible instead of
    //     failing, and host-resident entries do not charge used_ — so every
    //     "allocation refused under budget pressure" assertion inverts.  It also
    //     takes a single size, so src_size != alloc_size is inexpressible.
    //   - allocate_slot() prefers the arena, and arena-routed entries set
    //     cache_budget_charged = false; it has no budget gate at all.
    //
    // What is unique here, and what the cache fixtures need: entry-creating,
    // budget-gated (used_ + size > budget_ -> evict_one -> nullptr), device-only
    // and FAIL-CLOSED, caller-filled via needs_fill, with src_size independent
    // of alloc_size.  Allocating OUTSIDE the arena is deliberate — it is the
    // property under test, not a contract violation: the implementation lives
    // inside unified-cache.cpp, so the canonical contract's "all allocation
    // flows through unified-cache APIs" holds as written.
    //
    // Enforcement is the zero-production-caller state itself, and it is now
    // mechanical: tests/test-sycl-ensure-cached-alloc-policy.sh runs exactly the
    // grep below as a registered ctest gate (llama.cpp-kwwv), so a production
    // caller reddens a test run instead of merely contradicting this comment.
    // Before adding a caller, confirm you would be the first outside tests/:
    //
    //   grep -rnE 'ensure_cached_alloc\(' ggml/src src common tools examples \
    //        --include='*.cpp' --include='*.hpp' --exclude-dir=tests
    //
    // Expect EXACTLY TWO lines: this declaration, and the definition in
    // unified-cache.cpp.  A third line is the violation signature and it names
    // the offending file.  (Verified both ways: 2 today, 3 with an injected
    // caller.)  The pattern is deliberately literal, so read a third line rather
    // than trusting it — a production-side *comment* spelling the name with
    // parens would also show up.  --exclude-dir=tests drops both tests/ and
    // ggml/src/ggml-sycl/tests/, which are legitimate callers.
    //
    // Do NOT substitute a bare `grep -rn ensure_cached_alloc ggml/ src/ ...`:
    // that returns 14 lines — diagnostic strings, comments, this comment's own
    // text, and a historical planning doc — so it reads as a violation when
    // nothing is wrong.
    //
    // Full adjudication (34 call sites, all under tests/): llama.cpp-og9dt c-4lcs.
    void *           ensure_cached_alloc(const ggml_sycl_cache_id & key,
                                         const void *               src_ptr,
                                         size_t                     src_size,
                                         size_t                     alloc_size,
                                         cache_entry_type           type,
                                         int                        layer_id,
                                         int                        expert_id,
                                         ggml_layout_mode           layout,
                                         bool                       validate_content,
                                         bool *                     needs_fill);
    size_t           pre_allocate_all(size_t model_weight_bytes);
    size_t           pre_allocate_runtime_chunks(size_t total_bytes);
    // Host zone allocation (owned by unified_cache).
    segmented_buffer host_zone_alloc_segmented(host_zone_id zone, size_t size, size_t alignment = 64);
    void *           host_zone_alloc(host_zone_id zone, size_t size, size_t alignment = 64);

  private:
    std::atomic<bool> fail_next_host_registration_insert_{ false };
    std::atomic<bool> fail_next_retired_index_insert_{ false };

    // Sub-allocate from a zone. When allocation_id is non-zero, physical
    // allocation, exact authority registration, and token identity share the
    // same allocator-group transaction. A request the zone has no block for
    // reclaims kept rooms (reclaim_retired_room()) and is tried again.
    void * zone_alloc(
        vram_zone_id                         zone,
        size_t                               size,
        size_t                               align                                                   = 256,
        uint64_t                             allocation_id                                           = 0,
        arena_authority::allocation_record * exact                                                   = nullptr,
        bool (*registry_commit)(void *, const arena_authority::allocation_record &, void *) noexcept = nullptr,
        void *                      registry_context                                                 = nullptr,
        // who asked, for the zone's use line: by default the line of the call
        const zone_request_origin & origin = zone_request_origin{ nullptr, __builtin_FILE(), __builtin_LINE() });

    // A zone miss's reclaim for a request of `size` bytes: releases listed rooms whose record holds their owner alone
    // and whose last write reads done with no wait, oldest first, until the request's shortfall went back (the whole
    // request when the zone has the bytes but no block for them), and returns the bytes that went back. It takes none
    // when the free bytes and every such room together are short of the request: no reclaim can place it. Takes nothing
    // for a zone outside KV and WEIGHT's allocator group, or while a graph computes; both are checked first, so such a
    // miss costs a compare and at most two atomic loads. Takes retired_room_mutex_ alone; drops the owners after it.
    size_t reclaim_retired_room(vram_zone_id zone, size_t size);

    // Free a sub-allocation from a zone (TLSF O(1) free with coalescing).
    // ptr must have been returned by zone_alloc. No size parameter —
    // TLSF recovers block size from the inline block_header.
    // Returns false without unregistering or freeing when the exact allocation
    // still has an admitted authority lease.
    bool zone_free(vram_zone_id zone, void * ptr);

    // Shared implementation: refuse if the zone (or, for the shared
    // KV+WEIGHT arena, KV specifically) still holds a live allocation,
    // otherwise return all memory to the pool as a single free block. Every
    // vram_zone_id goes through the identical refuse-or-reclaim logic here;
    // what differs per zone is whether there is ever anything left to
    // reclaim by the time a caller reaches it -- that distinction lives in
    // the two callable names below, not in this function. Genuinely internal
    // (never called directly outside this class); callers use
    // zone_boundary_check() or zone_reclaim().
    void zone_settle(vram_zone_id zone);

    // Host-side twin of zone_settle(): the shared internal behind
    // host_zone_boundary_check() / host_zone_reclaim() above. Genuinely
    // internal; same refuse-or-reclaim logic, host pinned-chunk arena.
    void host_zone_settle(host_zone_id zone);

    // ONEDNN (iiff Option C step 3, llama.cpp-67c2) and SCRATCH (the
    // pool_leg compute-arena allocator, arena_alloc()/arena_free() --
    // already individually zone_free()s every allocation, never needed
    // conversion): liveness/audit checkpoint only. Nothing left to reclaim
    // by the time this runs; refuses loudly if that invariant is ever wrong.
    void zone_boundary_check(vram_zone_id zone);

    // KV and RUNTIME: context/session-lifetime zones, out of this epic's
    // scope (never in the Phase-0/Phase-1 audit inventory) -- a REAL bulk
    // reclaim, used on-demand at context-switch time (arena_reserve()) and
    // capacity pressure (the KV buffer-type allocation fallback).
    void zone_reclaim(vram_zone_id zone);

    // Friends: internal implementation functions that need zone access.
    // Consumer code must use unified_cache_zone_alloc / unified_allocate instead.
    friend bool   unified_alloc(const alloc_request & req_in, alloc_handle * out);
    friend void * unified_cache_arena_alloc_weight(int device_id, size_t size);
    friend void * unified_cache_kv_arena_alloc(int device_id, size_t size);
    friend void * unified_cache_zone_alloc(int device_id, vram_zone_id zone, size_t size, size_t align);
    friend bool   unified_cache_zone_free(int device_id, vram_zone_id zone, void * ptr);
    friend void   unified_cache_zone_reclaim(int device_id, vram_zone_id zone);
    friend void   unified_cache_zone_boundary_check(int device_id, vram_zone_id zone);
    friend void * device_pool_arena_alloc(unified_cache * cache, size_t size, size_t align);
    // Reads the allocator group's own allocation record under the group mutex, which is private to this class.
    friend bool   unified_cache_zone_tag_census(int device, vram_zone_id zone, zone_tag_census & out) noexcept;
    friend struct zero_alloc_snapshot;  // Trace the published oneDNN scratch pair to its zone records.

    // Evict lowest-scoring entry to make room for new_size bytes
    // Returns true if eviction succeeded, false if all entries are pinned
    size_t evict_one(size_t new_size);

    struct managed_alloc_ref {
        void *     ptr      = nullptr;
        size_t     size     = 0;
        int        device   = -1;
        uint64_t   alloc_id = 0;
        mem_handle owner;
    };

    struct deferred_free_entry {
        void *            ptr  = nullptr;
        size_t            size = 0;
        managed_alloc_ref handle{};
        bool              managed      = false;
        bool              zone_managed = false;
        vram_zone_id      zone         = vram_zone_id::COUNT;
        bool              has_event    = false;
        sycl::event       event;
        uint64_t          sequence = 0;  // enqueue order, unique per cache: its identity across a dropped lock
    };

    struct deferred_host_free_entry {
        void *            ptr  = nullptr;
        size_t            size = 0;
        managed_alloc_ref handle{};
        bool              managed   = false;
        bool              has_event = false;
        sycl::event       event;
    };

    using entry_map = std::unordered_map<
        unified_cache_key,
        unified_cache_entry,
        unified_cache_key_hash,
        std::equal_to<unified_cache_key>,
        detail::cache_guard_allocator<std::pair<const unified_cache_key, unified_cache_entry>>>;

    // Copy data from mmap to device via staging. Returns event for the last transfer.
    sycl::event copy_to_device(void * dst, const void * src, size_t size);
    sycl::event copy_to_device_async(void *                           dst,
                                     const void *                     src,
                                     size_t                           size,
                                     const std::vector<sycl::event> & deps,
                                     sycl::queue *                    override_q = nullptr);
    // The same copy over handles: mem_copy_async retains both until the copy's event, so an owning `dst` keeps its
    // allocation alive while the copy is in flight. The raw form wraps its pointers in non-owning views and keeps
    // neither allocation alive; stream_dma passes each staging buffer's owner to this form.
    sycl::event copy_to_device_async(const mem_handle &               dst,
                                     const mem_handle &               src,
                                     size_t                           size,
                                     const std::vector<sycl::event> & deps,
                                     sycl::queue *                    override_q = nullptr);
    // Queues every DMA staging buffer's owner for a deferred free with a complete event and empties the pool: each
    // slice holds its own slot's owner to its event. Requires dma_staging_mutex_.
    void        release_dma_staging_buffers_locked();

    // See this function's own comment at its definition in unified-cache.cpp
    // for the full BLOCKS-not-polls hazard on a queue that carries profiling,
    // and (llama.cpp-c6ah) a related but SEPARATE hazard in anything that
    // submits a host_task depending on one of these events:
    // that submit call itself blocks its calling thread until the event
    // completes, whenever the dependency comes from another queue
    // (measured on hardware, both cards).
    static bool event_complete(const sycl::event & evt);
    // Readiness for a reclaim, a retire or a free, with no host wait. event_complete() blocks on a queue that carries
    // profiling, so there an event reads as not ready, unless the caller has drained the device first: then every
    // event has completed and the query returns at once.
    static bool reclaim_event_ready_nonblocking(const sycl::event & evt, bool after_device_drain = false);

    sycl::event submit_barrier(const std::vector<sycl::event> & deps);
    sycl::event submit_barrier_all();
    // Both helpers require rw_mutex_ exclusively. The public drain acquires it;
    // internal cache mutations call the locked form to avoid recursive locking.
    void        process_deferred_frees_locked(reclaim_scope scope = reclaim_scope::DEFERRED_WALK);
    size_t      finalize_retired_entries_locked();

    // A revivable retire's room, kept for a re-stage of its key until a zone miss needs it. The record holds the
    // block's owner; the entry stays in entries_, retired, naming the record by retired_room_sequence.
    struct retired_room_record {
        mem_handle  owner;
        size_t      bytes = 0;
        // The entry's last write, the one event the record orders a release behind. The room is listed only once
        // nothing holds the entry, and only a revive, which takes the record out under retired_room_mutex_ first,
        // leases a retired entry again. A zone miss (reclaim_retired_room) releases a record behind this event alone,
        // with no drain, on one rule: every other command on the block is a reader that holds the entry until its
        // kernel's event. Three reads are outside it: a graph compute's read through a pointer resolved with no lease
        // (the miss's gate covers only the graph's host call), ggml_sycl_retain_expert_entry_leases_until_event, which
        // keeps only the leases that still resolve, and ggml_sycl_get_data_ptr_slow's lookup() arm, which keeps its
        // pointer with no lease. No caller may list a room until each is ordered against the miss. A teardown releases
        // a record only after a device drain that completed (reclaim_scope::ALL_READY).
        sycl::event last_write_event;
    };

    using retired_room_list = std::map<uint64_t, retired_room_record>;
    // The list's helpers. Each takes retired_room_mutex_ around the list alone and drops no owner under it.
    // A revivable retire's entry that nothing holds moves its block's owner into a record, when the block is its own
    // whole WEIGHT zone block and its last write is recorded; false leaves the entry as it was. rw_mutex_ held
    // exclusively.
    bool                list_retired_room_locked(unified_cache_entry & entry);
    // Whether the entry's record is still in the list. rw_mutex_ held.
    bool                retired_room_listed_locked(const unified_cache_entry & entry) const;
    // Gives a listed entry its block's owner back and answers true; or, when the record is gone, marks the entry as
    // holding nothing (allocation_released_via_owner) and answers false. Only for an entry that names a record
    // (retired_room_sequence != 0): each caller tests that first, and it asserts it. rw_mutex_ held exclusively.
    bool                take_back_retired_room_locked(unified_cache_entry & entry);
    // Releases every listed room: a teardown's, after its device drain. Answers whether it took a record, whose entry
    // then names a record that is gone. rw_mutex_ held exclusively.
    bool                release_retired_rooms_after_drain_locked();
    // Releases the owners of records already out of the list, with retired_room_mutex_ not held. It bumps the cache
    // generation first and leaves has_evictions_ alone: the one recording behind the latch that bakes an expert
    // pointer, a block graphlet, keeps a counted handle on its entry in its sink, which keeps the entry off the list;
    // a fill's copy record that still holds the owner makes a miss's pick skip the room; a teardown releases after its
    // device drain, with no model to replay. Returns the bytes that went back.
    size_t              release_retired_room_owners(retired_room_list & taken);
    bool        transition_to_retired_locked(const unified_cache_key & key, unified_cache_entry & entry) noexcept;
    // The inverse of transition_to_retired_locked(), with rw_mutex_ held exclusively: a retired entry is live again,
    // with no retire mark, uncounted and out of the retired-key set; a live entry is left as it is. It republishes
    // nothing: the mirror and the id mapping are the caller's.
    void                unretire_entry_locked(const unified_cache_key & key, unified_cache_entry & entry) noexcept;
    // Takes back an entry a revivable retire kept, when it still holds its block in `layout` on the device; false
    // otherwise. The caller holds direct_stage_mutex_ and rw_mutex_, both exclusively, and republishes the mirror and
    // the id mapping. A listed entry takes its block's owner back from the retired-room list; one whose record a zone
    // miss took is not revived.
    bool                revive_retired_entry_locked(entry_map::iterator it, ggml_layout_mode layout);
    void        complete_retired_index_locked() noexcept;
    entry_map::iterator erase_entry_locked(entry_map::iterator it) noexcept;
    size_t              erase_entry_locked(const unified_cache_key & key) noexcept;
    void        remap_or_erase_id_mapping_locked(const ggml_sycl_cache_id & id, const unified_cache_key & removed_key);

    // A deferred free waits on an event. The managed overload and the zone and host frees take it from their caller: an
    // entry's last write, the command that last used the block, a barrier on every queue in place of one, or a complete
    // event where nothing is in flight. enqueue_deferred_free_behind_all_queues submits that barrier itself, for an
    // owner-backed entry with no recorded write, whose readers may hold no lease. Only an event that cannot be queried,
    // or a barrier that cannot be submitted, leaves a free with none. Every free into deferred_frees_ names its owner
    // or its zone: there is no overload that queues a bare pointer.
    void        enqueue_deferred_free_behind_all_queues(const managed_alloc_ref & handle);
    void        enqueue_deferred_free(const managed_alloc_ref & handle, const sycl::event & event);
    void        enqueue_deferred_zone_free(vram_zone_id zone, void * ptr, size_t size, const sycl::event & event);
    void        enqueue_deferred_host_free(void * ptr, size_t size, const sycl::event & event);
    void release_entry_allocation_locked(unified_cache_entry & entry, vram_zone_id arena_zone = vram_zone_id::WEIGHT);

    // Saturating subtract from used_ to prevent underflow to SIZE_MAX.
    // Logs a warning if underflow is detected, then clamps to 0.
    void saturating_sub_used(size_t bytes) {
        size_t prev = used_.load(std::memory_order_relaxed);
        for (;;) {
            const size_t next = (prev >= bytes) ? (prev - bytes) : 0;
            if (used_.compare_exchange_weak(prev, next, std::memory_order_relaxed)) {
                if (prev < bytes) {
                    fprintf(stderr, "[UNIFIED-CACHE] used_ underflow prevented: prev=%zu sub=%zu clamped to 0\n", prev,
                            bytes);
                }
                return;
            }
        }
    }

    sycl::queue &                queue_;
    // queue_'s device as ggml_sycl_get_device_id_from_queue numbers it (the numbering the counter dump and the raw
    // exit share), resolved once at construction. The exit path passes this instead of looking the device up: it
    // runs in static destruction, after dpct::dev_mgr, a function-local static built during main, is gone.
    const int                    device_id_;
    sycl::queue *                compute_queue_ = nullptr;  // Inference compute queue (for deferred free barriers)
    std::unique_ptr<sycl::queue> dma_queue_;                // Separate in-order queue for cache DMA ops (CCS)
    std::unique_ptr<sycl::queue> bcs_queue_;                // Copy-only queue targeting BCS engine (ordinal 1)
    // llama.cpp-c6ah: host-USM slab backing every pooled entry's completion
    // flag_slot -- see onednn_graph_scratch_pool_entry::flag_slot's own
    // comment for the mechanism and onednn_graph_scratch_ensure_flag_slab_locked()'s
    // comment (unified-cache.cpp) for the allocation path and why this
    // slab is fixed-capacity and never reallocated. onednn_graph_scratch_flag_slab_owner_
    // is the sanctioned ownership handle (unified_cache_malloc_host_tracked()
    // + unified_cache_adopt_raw_host_allocation(), the same path
    // staging_'s own bootstrap allocation uses -- never a bare
    // sycl::malloc_host); onednn_graph_scratch_flag_slab_ is the resolved
    // raw pointer every park/read actually touches.
    //
    // Declared BEFORE event_watch_queue_ below so that member destruction
    // -- which runs in REVERSE declaration order -- destroys the QUEUE
    // first and this SLAB second. drain_all_queues_noexcept() (called
    // explicitly, before any member destructor runs, from
    // shutdown_resources()) is the guarantee that actually matters on the
    // NORMAL teardown path: it waits for every in-flight marker kernel,
    // including any still targeting this slab, before teardown proceeds --
    // see that function's own comment. This declaration order is
    // defense-in-depth on top of that drain, not a substitute for it: with
    // the queue destroyed first regardless, a marker kernel that somehow
    // outlived the drain would fail against an already-destroyed queue
    // rather than write through a freed host pointer.
    //
    // llama.cpp-me60 (F1): on the NORMAL path, this slab's owning
    // mem_handle (onednn_graph_scratch_flag_slab_owner_) is now released
    // explicitly by shutdown_resources() itself -- right after the
    // staging_owner_ release block, once that function's own
    // drain_all_queues_noexcept() call and onednn_graph_scratch_clear_pool_locked()
    // have both already run, so no marker kernel can still be targeting
    // the slab. It must be: the slab is adopted into the global
    // runtime-allocation registry as a bootstrap CACHE_BACKING control,
    // but unified_cache_shutdown_retryable_postconditions_clean()'s sweep
    // (shutdown_unified_cache(), after every cache's shutdown_resources()
    // has run) is CLASS-BLIND -- it accepts a row only via
    // contains_pinned()/contains_pinned_backing_allocation() against
    // host_arena_, never consulting allocation_control_class -- so a
    // still-live slab row (host USM outside the pinned pool) used to fail
    // that sweep regardless of being CACHE_BACKING, throwing "SYCL unified
    // cache arena release failed" out of module shutdown once any DIRECT
    // entry had ever been parked with a real event in the process.
    //
    // shutdown_resources() ALSO has two early-return paths that skip the
    // drain entirely -- the g_sycl_shutting_down branch and the "SYCL
    // context is already invalid" catch, both reached only when the SYCL
    // runtime itself is already gone (static destruction order, or
    // process exit). Those two now ALSO reset this owner to {}, for
    // symmetry with compute_arena_owner_, scratch_pool_owner_,
    // onednn_weights_scratch_owner_, onednn_activations_scratch_owner_ and
    // staging_owner_ (each already reset to {} on both paths) -- but that
    // reset changes nothing about what actually happens there, because the
    // physical release on those two paths is shutdown-guarded at its
    // source regardless of whether {} was assigned explicitly or the
    // handle destructs later from ~unified_cache()'s normal member
    // teardown: allocation_release_coordinator::retire()
    // (unified-cache.cpp) and mem_handle::release_lease_state()
    // (mem-handle.cpp) both check ggml_sycl_is_shutting_down() and ABANDON
    // the control instead of releasing it once that flag is set. No
    // marker kernel can write through freed memory on those two paths,
    // because the memory is never freed there at all; it is deliberately
    // leaked for the remainder of the process, the same way the pooled
    // reuse-pool entries' mem_handles are (see the llama.cpp-0oxf comments
    // on that field's own handling, at the end of each of those two
    // branches in unified-cache.cpp).
    //
    // No std::once_flag here (unlike event_watch_queue_ below): every real
    // caller of onednn_graph_scratch_ensure_flag_slab_locked() is already
    // inside onednn_graph_scratch_free()'s DIRECT branch, which holds
    // onednn_graph_scratch_mutex_ for its whole body, so a plain
    // already-allocated check is sufficient -- see that method's own
    // declaration comment. onednn_graph_scratch_flag_slot_free_list_ and
    // onednn_graph_scratch_flag_generation_counter_ are likewise accessed
    // only under that same lock, so neither needs to be atomic on its own.
    // The slab VALUES themselves are accessed through sycl::atomic_ref at
    // the actual read/write sites (system-scope, release on the device
    // write, acquire on the host read), not through these bookkeeping
    // members. The per-park generation tag does NOT provide atomicity on
    // its own -- it provides ABA safety: a slot handed to a different
    // entry after its previous occupant's marker already fired cannot be
    // misread as that later entry's own completion, because each park
    // compares against its OWN generation value, not a bare true/false.
    mem_handle                   onednn_graph_scratch_flag_slab_owner_;
    int32_t *                    onednn_graph_scratch_flag_slab_ = nullptr;
    std::vector<uint32_t>        onednn_graph_scratch_flag_slot_free_list_;
    uint32_t                     onednn_graph_scratch_flag_generation_counter_     = 0;
    bool                         onednn_graph_scratch_flag_slab_warned_            = false;
    bool                         onednn_graph_scratch_flag_slots_exhausted_warned_ = false;

    // llama.cpp-jwjz: the last marker kernel armed on each slab slot, sized
    // with the slab and cleared with it. In-order reuse can return a slot to
    // the free list while its marker is still pending, so the next marker on
    // that slot also depends on this one; see
    // onednn_graph_scratch_pool_entry::flag_slot. Accessed only under
    // onednn_graph_scratch_mutex_. std::optional, not a default-constructed
    // sycl::event for "no marker yet": that event is complete, but SYCL 2020
    // constructs it as if from a default-constructed queue, so it carries the
    // default device's default context, while the watch queue runs in this
    // cache queue's own context (ensure_single_device_context_queue() builds
    // queue_ on a fresh sycl::context(dev)). Depending on it would be a
    // cross-context dependency on a slot's first park.
    std::vector<std::optional<sycl::event>> onednn_graph_scratch_flag_slot_last_marker_;
    // llama.cpp-jwjz: set only through
    // onednn_graph_scratch_force_completion_gated_reuse_for_test().
    std::atomic<bool>                       onednn_graph_scratch_force_completion_gated_reuse_{ false };

    // llama.cpp-c6ah: see the public accessor's own comment above.
    // Incremented only in onednn_graph_scratch_clear_pool_locked(), the one
    // removal site that can retire an armed-but-incomplete entry's slot.
    size_t                       onednn_graph_scratch_flag_slot_retired_count_     = 0;
    // Device marker kernel only, never a host_task -- see
    // get_event_watch_queue().
    std::unique_ptr<sycl::queue> event_watch_queue_;
    std::once_flag               event_watch_queue_once_;
    // llama.cpp-wfsl: see get_moe_join_queue(). last_host_task_, last_host_task_valid_ and
    // moe_join_queue_announced_ are read and written only under moe_join_mutex_.
    std::unique_ptr<sycl::queue> moe_join_queue_;
    std::once_flag               moe_join_queue_once_;
    std::mutex                   moe_join_mutex_;
    sycl::event                  last_host_task_;
    bool                         last_host_task_valid_     = false;
    bool                         moe_join_queue_announced_ = false;
    // llama.cpp-qwn5: see get_cpu_job_signal_ring(). Both are read and written only under cpu_job_signal_mutex_,
    // because shutdown_resources() reads the ring on the tearing-down thread.
    std::mutex                           cpu_job_signal_mutex_;
    std::shared_ptr<cpu_job_signal_ring> cpu_job_signal_ring_;
    bool                                 cpu_job_signal_ring_tried_ = false;

    // llama.cpp-42zj: see arm_cpu_job_input_marker(). All four are read and written only under
    // cpu_job_input_marker_mutex_, because shutdown_resources() lets the word go on the tearing-down thread. The
    // owner is the word's allocation; the jobs share only cpu_job_input_marker_word_, never the owner.
    std::mutex                                 cpu_job_input_marker_mutex_;
    mem_handle                                 cpu_job_input_marker_owner_;
    std::shared_ptr<cpu_job_input_marker_word> cpu_job_input_marker_word_;
    uint32_t                                   cpu_job_input_marker_serial_ = 0;
    bool                                       cpu_job_input_marker_tried_  = false;

    size_t                       budget_;                   // Total GPU memory budget (after reservations)
    size_t                       base_budget_;              // Raw cache budget before reservations
    size_t                       reserved_;                 // Runtime reservation applied to budget_
    int                          budget_pct_ = 100;  // Resolved GGML_SYCL_VRAM_BUDGET_PCT (llama.cpp-o3h1 authority)
    size_t                       external_headroom_ = 0;  // Composed headroom the authority subtracted from budget_
    size_t               authority_base_mem_ = 0;  // Raw device total the authority computed pct/headroom against
    // llama.cpp-o3h1 quality review (final batch, F2): true only when the
    // three fields above were actually computed by compute_vram_budget_authority()
    // (the normal auto-calculate path, create_cache_for_device()'s
    // `budget == 0` branch). False when this cache was constructed via the
    // set_unified_cache_budget() override path, where budget_pct_/
    // external_headroom_/authority_base_mem_ never get assigned and silently
    // keep their default-initialized values (100/0/0) -- plausible-looking
    // numbers that are fiction, not a resolved authority. Every reader of
    // budget_pct()/external_headroom()/authority_base_mem() MUST check
    // authority_resolved() first (ggml_sycl_device_budget_authority() below
    // does this for you) rather than trusting a live cache pointer alone.
    bool                 authority_resolved_ = false;
    size_t               device_total_vram_  = 0;      // Total VRAM snapshot passed by backend init
    bool                 budget_exceeded_    = false;  // Set when used > budget after eviction
    std::atomic<size_t>  used_{ 0 };                   // Current usage
    std::atomic<int64_t> time_{ 0 };                   // Monotonic counter
    // P7: async DMA eviction state
    bool                 async_evict_enabled_ = false;  // Set during init from env var
    std::atomic<int>     evictions_in_flight_{ 0 };     // Count of EVICTING entries

    using id_map =
        std::unordered_map<ggml_sycl_cache_id,
                           unified_cache_key,
                           detail::cache_id_hash,
                           detail::cache_id_equal_fn,
                           detail::cache_guard_allocator<std::pair<const ggml_sycl_cache_id, unified_cache_key>>>;

    // Cache storage: (identity, type, layer/expert) -> entry
    entry_map entries_;
    id_map    id_to_key_;
    // How often remap_or_extract_id_mapping_locked() walked entries_ for an entry to hand an id to: a retire whose
    // id still named it. Each walk visits every entry under both locks, so a move hands its ids over before it
    // retires and makes none; the device tests read the count across one. The count is kept in every build, not only
    // under GGML_SYCL_PRIVATE_TESTING: one relaxed add costs nothing beside the walk it counts, and a member that one
    // build variant has and another lacks would give the class two layouts.
    std::atomic<uint64_t> id_remap_walks_{ 0 };
    // How many entries finalize_retired_entries_locked() has visited over the cache's life. The deferred-free pass
    // runs on every backend synchronize, several times per decoded token, so the device tests read the count across
    // one to pin that a pass with nothing retired visits no entry. Kept in every build, as id_remap_walks_ is.
    std::atomic<uint64_t> retired_entry_visits_{ 0 };

    // Slots held by llama_model objects that are still alive (llama.cpp-0qlw).
    // Guarded by rw_mutex_ like entries_, so a reclaim decision and the liveness
    // it is based on cannot disagree.
    uint32_t live_model_mask_ = 0;
    // begin_model_load()'s figure until end_model_load(), under rw_mutex_ (llama.cpp-3f0i).
    size_t   other_models_held_bytes_ = 0;

    // Live SYCL backend buffers, by tagged owner id. Guarded by rw_mutex_ for
    // the same reason live_model_mask_ is: a reclaim decision and the liveness
    // it rests on must be read under one lock.
    std::unordered_set<uint64_t> live_buffer_owners_;

    // The single reclaim loop behind reset_model_weight_entries() and
    // release_model_slot().  `slot` is meaningful only for MODEL_TEARDOWN.
    // Returns the number of entries erased.
    size_t reclaim_weight_entries(weight_reclaim_mode mode, uint32_t slot);
    // The walk's release of one deferred free, under rw_mutex_ and deferred_frees_mutex_. It reads no event (the
    // caller decided readiness) and returns true: the free leaves the queue. A free with no event is one whose probe
    // or barrier threw, and is released like any other.
    bool   release_deferred_free_entry_locked(deferred_free_entry & entry);
    // A model-scoped reclaim's same-call release. It waits; call it holding none of this cache's locks (a model free
    // holds g_cache_rw_mutex shared): reclaim_weight_entries, or a cache teardown that waited the device. It copies
    // (sequence, event) of each queued free with an event, waits each copy, and releases those still queued as copied.
    void   wait_then_release_queued_frees();

    // Layout pool: consolidates many individual layout allocations into
    // a few large contiguous chunks to reduce GPU TLB pressure.
    // All layout allocations are sub-allocated from this pool.
    // The pool is destroyed (freeing all chunks) in the unified_cache destructor.
    std::unique_ptr<ggml_sycl::sycl_device_pool>                 layout_pool_;
    std::array<size_t, static_cast<size_t>(host_zone_id::COUNT)> host_zone_reserved_bytes_{};
    // One demand per llama_context and per DEVICE holder on this device; its mutex is a leaf (canonical contract
    // §12.5).
    host_scratch_ledger                                          host_scratch_ledger_;

    // VRAM arena data members (merged from vram_arena class).
    // Single pre-allocated VRAM block with zone-based sub-allocation.
    // Gated by GGML_SYCL_VRAM_ARENA=1 env var.
    void * arena_base_ = nullptr;
    size_t arena_size_ = 0;

    // Set by the member initialiser, so it is fixed before the constructor body
    // reserves the arena and survives a failed reserve and arena_destroy().
    const ggml_sycl_arena_backing_type arena_backing_ =
        vram_arena_enabled() ? GGML_SYCL_ARENA_BACKING_TYPE_USM : GGML_SYCL_ARENA_BACKING_TYPE_NONE;

    struct arena_chunk {
        void *              ptr  = nullptr;
        size_t              size = 0;
        copyable_atomic_u32 lease_count;  // llama.cpp-dyhdl: live raw-ptr refs
    };

    // N-chunk arena: each chunk capped at the runtime's per-allocation limit
    // so the patched libze (~1.5 GB on Arc B580) does not reject the alloc.
    std::vector<arena_chunk> arena_chunks_;
    sycl::queue *            arena_queue_ = nullptr;

    // The leases on all chunks by the site that took them (chunk_lease_site) and whether a handle copy took them
    // (second index 1). Moved only beside a chunk's lease_count, so the cells sum to the chunks' leases up to a lease
    // in flight between the two adds. Relaxed: read only by the rebuild refusal's diagnostic, never to synchronize.
    mutable std::atomic<uint32_t> arena_chunk_leases_by_site_[static_cast<size_t>(chunk_lease_site::COUNT)][2] = {};

    // The cell a lease of `tag` moves. A site out of range counts as UNTAGGED, so a corrupt tag cannot index past the
    // array.
    std::atomic<uint32_t> & arena_chunk_leases_of(const chunk_lease_tag & tag) const {
        const size_t site = static_cast<size_t>(tag.site);
        return arena_chunk_leases_by_site_[site < static_cast<size_t>(chunk_lease_site::COUNT) ? site : 0]
                                          [tag.copy ? 1 : 0];
    }

    // GGML_SYCL_LEASE_HOLDERS, resolved once per process and kept here so a lease's take and release read a member.
    const bool                                     chunk_lease_holders_enabled_ = chunk_lease_holders_enabled();
    // The leases on all chunks by holder-table slot, moved only when chunk_lease_holders_enabled_ is set, beside the
    // counts by site. Slots 0 and 1 count the leases taken with no address and those whose holder found the table
    // full. Allocated (zeroed) only when the knob is on, so a run without it carries no 16 KB of counters in the cache.
    const std::unique_ptr<std::atomic<uint32_t>[]> arena_chunk_leases_by_holder_ =
        chunk_lease_holders_enabled_ ? std::make_unique<std::atomic<uint32_t>[]>(CHUNK_LEASE_HOLDER_SLOTS) : nullptr;

    // The cell a lease of `tag` moves by holder. A slot out of range counts in slot 0, as a lease with no address.
    // Called only behind chunk_lease_holders_enabled_, which is when the counters exist.
    std::atomic<uint32_t> & arena_chunk_lease_holder_of(const chunk_lease_tag & tag) const {
        return arena_chunk_leases_by_holder_[tag.holder < CHUNK_LEASE_HOLDER_SLOTS ? tag.holder : 0];
    }

    // Adds the cache's scratch buffers to `holders`: those whose pointer the arena owns, which keep it from a
    // rebuild, and those allocated outside it, which do not; of the first, the PP MoE ring's slot buffers; and the
    // allocations live in the zones other than those slot buffers, read from each allocator group's own record of its
    // allocations. Takes the PP MoE ring's lock, the persistent scratch lock, then each allocator group's lock, each
    // alone.
    void arena_count_scratch_holders(zone_arena_holders & holders);

    // What holds the arena now: each zone's live bytes, written into `live_zone_used` (one figure per vram_zone_id),
    // their sum, the chunk leases, and the cache's scratch buffers (arena_count_scratch_holders). A caller that decides
    // on these figures prints them, not a second reading, which could disagree with them under a concurrent release.
    zone_arena_holders arena_read_holders(size_t * live_zone_used);

    // Names who holds the arena on `dev_id`, from the figures arena_read_holders() read: one line at `level` with each
    // zone's live bytes, the queued frees those zones still count, the device's releases waiting for a retry, the
    // retired entries not yet finalized and the evictions in flight, which it also fills into `holders`; one line at
    // `level` with the chunk leases by site, then either a line per holder (GGML_SYCL_LEASE_HOLDERS=1) or, when a
    // lease is held, a line that names that knob; then each zone with live bytes lists its live allocations under
    // `site`.
    // `level` is ERROR where a holder refuses what the caller needs (a rebuild, a model's release) and WARN at a
    // load's start, where the holder may still be the failed model's buffers. It only reads: it drains, frees,
    // evicts, resets and allocates nothing.
    void arena_report_holders(int                  dev_id,
                              const size_t *       live_zone_used,
                              zone_arena_holders & holders,
                              const char *         site,
                              ggml_log_level       level);
    // One line at `level` per holder-table slot that holds a lease on this cache's chunks: the count, the site, and
    // the call stack that took it as module+offset frames, innermost first; then their sum beside `chunk_leases`,
    // the per-chunk total the caller read.
    void arena_report_chunk_lease_holders(int dev_id, ggml_log_level level, uint32_t chunk_leases) const;

    // The oneDNN scratchpad pair's release for the last model. False, with nothing released, while a reservation holds
    // the pair. The fields are emptied under onednn_scratch_mutex_ and the blocks freed after it is released, so no
    // other lock is taken under it. A caller first waits for the device work that read the pair.
    bool              release_onednn_scratch_pair();
    // Binds the compute arena to the SCRATCH zone, or unbinds it before the zones go.
    void              compute_arena_bind();
    void              compute_arena_unbind();
    // The last release tore this cache's arena down, and no load's start has reserved it since.
    std::atomic<bool> arena_released_{ false };
    // Set where a failed load's buffers hold the arena at its abort's release, cleared where a release empties the
    // cache (last_release_deferred).
    std::atomic<bool> last_release_deferred_{ false };

    // The load transaction whose keep of a short ONEDNN zone last warned on this device (zone_kept_onednn_warn_due). An
    // exchange, so two ensures of one load racing on the device warn once between them.
    std::atomic<uint64_t> onednn_zone_kept_warn_txn_{ 0 };
    // The same latch for the keep of a RUNTIME zone short of the compute term (llama.cpp-5ozz).
    std::atomic<uint64_t> runtime_zone_kept_warn_txn_{ 0 };

    // The largest SCRATCH figure a keep of a short SCRATCH zone has warned about on this device, 0 for none
    // (zone_scratch_warn_due). Raised by compare-exchange, so two ensures that keep the zone short of one figure
    // warn once between them.
    std::atomic<size_t> scratch_zone_kept_warn_bytes_{ 0 };

    // Logs the WARN of a call that kept the SCRATCH zone of `kept_bytes` short of `plan`, when one is due.
    void scratch_zone_kept_warn(int dev_id, const zone_scratch_plan & plan, size_t kept_bytes);

    // The largest MoE batched MMVQ bound a clamp of the SCRATCH zone has warned about on this device, 0 for none
    // (zone_scratch_warn_due), raised the same way.
    std::atomic<size_t> scratch_zone_clamp_warn_bytes_{ 0 };

    // Logs the WARN of a plan whose limit (plan.clamp: the budget quarter `budget_cap_bytes`, or the reserve's room
    // `room_bytes` above plan.required) held the planned SCRATCH zone below the bound of `bound_bytes`, when one is
    // due. The line is zone_scratch_clamp_text's; `reserve_accepts` says whether the reserve accepts plan.required.
    void scratch_zone_clamp_warn(int                       dev_id,
                                 const zone_scratch_plan & plan,
                                 size_t                    bound_bytes,
                                 size_t                    budget_cap_bytes,
                                 size_t                    room_bytes,
                                 bool                      reserve_accepts);

    // The plan this cache's ONEDNN zone was sized from (zone_onednn_plan says what it holds and why it is kept apart
    // from the planner's live figures). ensure_planned_arena_zones() writes it when it keeps or builds this cache's
    // zone, and onednn_zone_plan_put_back() when a failed load's restore puts it back. The pair reserve reads it, and
    // every reader of the pair bound reads it from the cache whose zone capacity it reads. It lives on the cache that
    // owns the zone, so a zone is never judged by a plan another cache stored: a second cache on one device (an arena
    // reserved by hand) has its own.
    //
    // No plan stored: a cache holds the default plan (every figure zero) until ensure_planned_arena_zones() sizes
    // its zone, and that stores a plan whenever it builds or keeps one, so a zone with no plan stored was reserved by a
    // direct arena_reserve() call, which only tests make. A pair in that zone is bounded by the zone's capacity alone
    // (zone_onednn_pp_pair_bound of a zero plan and a zero floor is the capacity, as for a stored plan with neither a
    // pair nor a floor), and its first reservation is the pair as asked (no planned pair for
    // zone_onednn_scratch_reserve_target). That is safe: nothing planned a Graph SDPA floor into the zone, so there is
    // no floor for the bound to keep free, and a Graph scratch the pair leaves no room for takes the DIRECT path under
    // its cap, as one that misses any full ONEDNN zone does.
    //
    // onednn_zone_plan_mutex_ guards the plan and its generation alone. Each of the seven accessors (the load, the
    // put-back, the store and the stamped admission declared above, the three below) takes it alone and calls only the
    // pure rules of zone-sizing.hpp and the generation count while it holds it, so it is a leaf: nothing is taken under
    // it, and it may be taken under any lock.
    mutable std::mutex onednn_zone_plan_mutex_;
    zone_onednn_plan   onednn_zone_plan_{};
    // The generation of the zone's state, which a settle reads with the admission (onednn_pp_admission_stamped) so it
    // never puts back an admission older than the one the table holds (zone_onednn_pp_admission_settle). Every write of
    // the plan takes the next one, and so does a teardown or reserve of the arena by the zone sizing that stores no
    // plan after it (onednn_zone_generation_bump), each after the zone changed. They come from one process-wide count,
    // and the cache takes one when it is built, so a device's next cache starts above every generation its last one
    // handed out.
    uint64_t           onednn_zone_generation_ = onednn_zone_generation_next();

    // The next generation of the process-wide count. Takes no lock.
    static uint64_t onednn_zone_generation_next();
    // The zone's state takes the next generation without a plan written: after a teardown or reserve of the arena that
    // stores no plan. Takes onednn_zone_plan_mutex_ alone.
    void            onednn_zone_generation_bump();

    // Keeps the larger plan (zone_onednn_plan_keep) as the zone plan, in ONE critical section: the zone was found
    // sufficient for `plan` and kept as built. Takes onednn_zone_plan_mutex_ alone.
    void onednn_zone_plan_keep_and_store(const zone_onednn_plan & plan);
    // Whether a rebuild that something live blocks is short of the oneDNN Graph floor alone, and when it is and `store`
    // is true, the keep of a short zone; see the definition. Takes onednn_zone_plan_mutex_ alone.
    bool onednn_zone_plan_keep_short_and_store(const zone_onednn_plan & live,
                                               const zone_arena_sizes & have,
                                               const zone_arena_sizes & need,
                                               size_t                   held_pair_bytes,
                                               bool                     store,
                                               zone_onednn_plan *       kept);

    // Per-physical-chunk TLSF allocators for the WEIGHT zone in N-chunk mode.
    // A weight tensor must not span a chunk boundary (each chunk is its own
    // sycl::malloc_device USM allocation), so we use one TLSF allocator per
    // weight-bearing chunk and try each in turn on alloc.
    //
    // Empty in single-chunk mode — WEIGHT then has no allocator of its own
    // and delegates to the KV allocator via the shared-zone pattern (see
    // zone_alloc()).
    //
    // Invariant: chunk_idx is always < arena_chunks_.size() - 1; the last
    // chunk holds tail zones (KV/ONEDNN/RUNTIME/SCRATCH), never WEIGHT.
    // chunk_idx is `int` to match arena_find_chunk()'s return type and the
    // arena lease API (which uses -1 as a not-owned sentinel).
    struct weight_chunk_alloc {
        int                             chunk_idx     = 0;  // index into arena_chunks_
        size_t                          logical_start = 0;  // cumulative offset of this chunk
        std::unique_ptr<tlsf_allocator> allocator;
    };

    std::vector<weight_chunk_alloc> weight_chunk_allocators_;
    vram_zone                       arena_zones_[static_cast<int>(vram_zone_id::COUNT)];

    // Physical allocator groups are distinct from logical zones. KV and
    // WEIGHT share group 0 in both single- and N-chunk modes; every TLSF
    // alloc/free/reset and lifecycle transition is serialized by this table.
    enum class allocator_group_state : uint8_t { CLOSED, OPEN, RESETTING, CLOSING };
    struct allocator_group_record {
        vram_zone_id zone          = vram_zone_id::COUNT;
        uint64_t     allocation_id = 0;
        size_t       offset        = 0;
        size_t       extent        = 0;
    };
    struct allocator_group {
        std::mutex                                         mutex;
        std::condition_variable                            lifecycle_cv;
        allocator_group_state                              state = allocator_group_state::CLOSED;
        uint64_t                                           lifecycle_epoch = 0;
        std::vector<std::shared_ptr<arena_authority>>       draining_authorities;
        std::unordered_map<void *, allocator_group_record> allocations;
        // Counts the times this group's allocators gained room (zone_room_epoch). Atomic: it is read with no lock.
        std::atomic<uint64_t>                               room_epoch{ 0 };
    };
    static constexpr size_t ARENA_ALLOCATOR_GROUP_COUNT = 4;
    std::array<allocator_group, ARENA_ALLOCATOR_GROUP_COUNT> arena_allocator_groups_{};

    // How the SCRATCH, RUNTIME and ONEDNN zones were used over this cache's life, indexed by vram_zone_id, logged at
    // teardown. Written by zone_alloc under the zone's group mutex, which that allocation already holds, and read under
    // it at teardown. The KV and WEIGHT entries stay empty.
    zone_use arena_zone_use_[static_cast<int>(vram_zone_id::COUNT)]{};

    // What the zone plan says the SCRATCH zone must hold (scratch_zone_planned_bytes()).
    std::atomic<size_t> scratch_zone_planned_bytes_{ 0 };

    std::mutex arena_destroy_mutex_;  // serializes retryable explicit destroy transactions
    static size_t arena_allocator_group_index(vram_zone_id zone) noexcept;

    // Allocator group `group` gained room: a block went back to one of its allocators, or they were made or reset.
    // The caller holds the group's mutex, or builds the arena before any other thread can allocate from it.
    void arena_note_room_grew(size_t group) noexcept;
    // arena_reserve() made every group's allocators.
    void arena_note_allocators_made() noexcept;

    std::mutex & arena_allocator_group_mutex(vram_zone_id zone) noexcept;
    // Calls visit(allocator) for each allocator `zone` draws on, the one place that choice is made: WEIGHT in
    // single-chunk mode the KV allocator, WEIGHT and KV in chunked mode the per-chunk allocators (KV its own tail
    // allocator first), any other zone its own. True when the zone is served that way, even with no allocator made
    // yet; false for a zone with no allocator outside those modes, whose room only its counters give. Takes no lock:
    // the caller holds the group's mutex, or reads the figures bare as zone_largest_free does. Defined in, and used
    // only by, unified-cache.cpp.
    template <typename F> bool arena_visit_zone_allocators(vram_zone_id zone, F && visit) const;

    // Written by arena_destroy() under arena_destroy_mutex_ on each refusal and cleared when a teardown completes; read
    // without that lock.
    std::atomic<zone_arena_teardown_refusal> arena_teardown_refusal_{ zone_arena_teardown_refusal::NONE };
    // A copy of the allocators KV is carved from (kv_zone_model), and where
    // each of `ptrs` sits in it when `blocks` is given.
    kv_zone_model kv_zone_snapshot(const std::vector<const void *> & ptrs, std::vector<kv_zone_block> * blocks);
    // May a yield release this entry now? Caller holds direct_stage_mutex_ and
    // rw_mutex_ (either mode).
    bool optional_layout_yieldable_locked(const unified_cache_key & key, const unified_cache_entry & entry) const;
    // yield_optional_layouts_finish() for a release that retired copies: wait
    // on its barrier, reap, free, and count what reached the zone. No L1 lock.
    void finish_optional_layout_release(optional_layout_release & release, optional_layout_yield_result & result);
    using zone_registry_commit_fn = bool (*)(void *, const arena_authority::allocation_record &, void *) noexcept;
    // Why zone_alloc_once() returned nullptr: NO_ROOM when the zone's allocators had no block for the request, the one
    // refusal a reclaim can turn into a placement; NONE for every other one (a closed zone, a failed registration).
    enum class zone_alloc_miss { NONE, NO_ROOM };
    // One placement attempt, zone_alloc()'s body, with the identity already minted. It writes only NO_ROOM to `*miss`,
    // and of a refusal records only its time, the zone's smallest largest-free block and the zone's miss note:
    // the refusal itself is zone_alloc()'s to record. `after_reclaim` marks the retry after a reclaim gave room back,
    // which the zone audit times as part of the call the first attempt counted.
    void * zone_alloc_once(vram_zone_id                         zone,
                           size_t                               size,
                           size_t                               align,
                           uint64_t                             allocation_id,
                           arena_authority::allocation_record * exact,
                           zone_registry_commit_fn              registry_commit,
                           void *                               registry_context,
                           const zone_request_origin &          origin,
                           zone_alloc_miss *                    miss,
                           bool                                 after_reclaim);
    bool arena_register_exact(vram_zone_id zone, uint64_t allocation_id, size_t offset, size_t extent) noexcept;
    void arena_unregister_exact(vram_zone_id zone, size_t offset) noexcept;
    bool arena_record_allocation_locked(vram_zone_id zone, void * ptr, uint64_t allocation_id,
                                        size_t offset, size_t extent,
                                        zone_registry_commit_fn registry_commit, void * registry_context) noexcept;
    // On success `record_zone` is the zone the block was charged to, read from its record, which a free must lower.
    bool arena_unregister_exact_if_unleased_locked(vram_zone_id zone, void * ptr, vram_zone_id & record_zone) noexcept;
    void arena_forget_allocation_locked(vram_zone_id zone, void * ptr, uint64_t allocation_id = 0) noexcept;

    // Zone incarnation table. The physical-group mutex above is the lifecycle
    // serializer for allocation/reset/destroy/publication. The
    // mirror mutex only protects lock-free handle-mint snapshots; authority
    // admission itself is checked under arena_authority::mutex.
    std::array<std::atomic<uint64_t>, static_cast<size_t>(vram_zone_id::COUNT)> arena_generations_{};
    mutable std::array<std::mutex, static_cast<size_t>(vram_zone_id::COUNT)> arena_authority_mutexes_;
    std::array<std::shared_ptr<arena_authority>, static_cast<size_t>(vram_zone_id::COUNT)> arena_authorities_;
    std::shared_ptr<arena_authority> arena_make_authority(vram_zone_id zone, uint64_t generation) const;
    void arena_publish_prebuilt(vram_zone_id zone, std::shared_ptr<arena_authority> authority) noexcept;
    void arena_publish_authority(vram_zone_id zone);
    void arena_publish_authorities();
    std::shared_ptr<arena_authority> arena_close_authority(vram_zone_id zone);
    bool arena_zone_open(vram_zone_id zone) const;

    // Empties the allocators of physical group `group` (KV and WEIGHT share group 0) and zeroes its zones' used
    // counters, as a settle does once every lease on the group has ended. The caller holds that group's lock and no
    // allocation is live in the group. It allocates nothing: a TLSF reset keeps its containers' capacity and rebuilds
    // its one free block in it.
    void arena_group_reset_allocators_locked(size_t group) noexcept;

    // Compute arena: pre-reserved VRAM for compute scratch buffers.
    // Single unified_alloc-owned device allocation made BEFORE S1-PRELOAD fills VRAM.
    // Bump-allocated during graph_compute, reset between invocations.
    void *              compute_arena_ptr_  = nullptr;
    size_t              compute_arena_size_ = 0;
    mem_handle          compute_arena_owner_;
    std::atomic<size_t> compute_arena_off_{ 0 };

    // Staging buffer for mmap -> device transfers
    void *     staging_      = nullptr;
    size_t     staging_size_ = 0;
    mem_handle staging_owner_;
    std::mutex staging_mutex_;

    // Device-resident DMA staging buffers (for streaming).
    std::vector<managed_alloc_ref> dma_staging_allocs_;
    std::vector<void *>            dma_staging_buffers_;
    size_t                         dma_slice_bytes_    = 0;
    size_t                         dma_buffer_count_   = 0;
    size_t                         dma_reserved_bytes_ = 0;
    std::mutex                     dma_staging_mutex_;

    // OneDNN FP16 scratch buffers for prompt processing.
    // Pre-allocated to avoid per-op allocations that cause OOM with large contexts.
    // weights_scratch_: holds dequantized weights (max N*K*2 bytes)
    // activations_scratch_: holds converted activations (max M*K*2 bytes)
    void *                  onednn_weights_scratch_          = nullptr;
    void *                  onednn_activations_scratch_      = nullptr;
    size_t                  onednn_weights_scratch_size_     = 0;
    size_t                  onednn_activations_scratch_size_ = 0;
    mem_handle              onednn_weights_scratch_owner_;
    mem_handle              onednn_activations_scratch_owner_;
    std::mutex              onednn_scratch_mutex_;
    std::condition_variable onednn_scratch_cv_;
    uint64_t                onednn_scratch_generation_ = 0;
    uint32_t                onednn_scratch_refcount_   = 0;

#if GGML_SYCL_DNNL
    // State for onednn_graph_scratch_alloc/free() (llama.cpp-gwno). Separate
    // mutex from onednn_scratch_mutex_ above: that one guards the
    // weights+activations PAIR reservation (locked for the whole duration of a
    // GEMM call via lock_onednn_scratch()); this one only ever guards a quick
    // map lookup/insert around a zone_alloc/zone_free call, and the two must
    // not become the same lock or a Graph SDPA call inside a locked GEMM
    // region (or vice versa) would self-deadlock.
    std::mutex onednn_graph_scratch_mutex_;

    // Pointers currently on loan to oneDNN's Graph allocator that came from a
    // DIRECT (non-arena) unified_alloc() fallback -- i.e. the ONEDNN zone had
    // no room when they were allocated. Absence from this map means the
    // pointer (if non-null and ours) came from the zone instead. Empty at
    // steady state; only ever populated if the zone is under-sized for this
    // model's concurrent within-ubatch Graph-scratch demand. owner/size are a
    // SINGLE map entry, not two parallel maps keyed by the same pointer: the
    // owner and its size are always populated together at every allocation
    // site, so free() finding one without the other used to be treated as a
    // possible (if unexpected) bookkeeping defect that free() then couldn't
    // fully recover from -- it had no size to decrement
    // onednn_graph_scratch_direct_outstanding_bytes_ by, so those bytes
    // stayed charged forever. A single map makes that state unreachable by
    // construction: an entry is found with its size or not found at all.
    //
    // in_order (llama.cpp-jwjz): the buffer was handed out to a request on
    // this cache's own queue while every consumer shared that in-order queue.
    // free() copies it onto the pool entry, and only such an entry may be
    // reused while its release is still pending, and only by a request that
    // satisfies the same condition (see onednn_graph_scratch_alloc()).
    struct onednn_graph_scratch_direct_entry {
        mem_handle owner;
        size_t     size     = 0;
        bool       in_order = false;
    };

    std::unordered_map<void *, onednn_graph_scratch_direct_entry> onednn_graph_scratch_direct_owners_;
    // Zone-backed pointers on loan: ptr -> requested size. The size is not
    // needed by zone_free() itself (TLSF recovers it from the block header)
    // -- it is tracked purely so free() can maintain the outstanding-bytes
    // counter below without oneDNN having to pass it back (its free callback
    // doesn't carry one).
    std::unordered_map<void *, size_t>                            onednn_graph_scratch_zone_sizes_;

    // Concurrently-outstanding bytes (zone-backed + DIRECT-fallback
    // combined) and its running peak, both updated under
    // onednn_graph_scratch_mutex_ in lock-step with the two maps above.
    // Exposed via onednn_graph_scratch_high_water_bytes() and logged once at
    // cache teardown (shutdown_resources()), at GGML_LOG_WARN specifically
    // (GGML_LOG_INFO is dropped at default verbosity in every tool -- see
    // CLAUDE.md's "llama-bench traps" section) so a normal run's log answers
    // "did the GGML_SYCL_ONEDNN_GRAPH_ZONE_MB floor actually cover the
    // concurrent demand" without a special env var or a live debugger.
    size_t onednn_graph_scratch_outstanding_bytes_ = 0;
    size_t onednn_graph_scratch_high_water_bytes_  = 0;

    // Callers must hold onednn_graph_scratch_mutex_.
    void note_onednn_graph_scratch_alloc_locked(size_t size);
    void note_onednn_graph_scratch_free_locked(size_t size);

    // llama.cpp-0oxf: bound on outstanding DIRECT (non-arena) Graph-scratch
    // bytes, closing the root cause of the B50 CAT-error/segfault under host
    // CPU contention. See onednn_graph_scratch_alloc()'s definition for the
    // full mechanism. Deliberately NOT the same population as
    // onednn_graph_scratch_direct_owners_ above: that map is cleared the
    // moment onednn_graph_scratch_free() is CALLED, which no longer means the
    // physical memory is released at all under the reuse pool below -- a
    // freed buffer's bytes stay charged here for as long as it sits in
    // onednn_graph_scratch_reuse_pool_, because it is still real resident
    // VRAM, just idle. Decremented only when a pool entry is actually torn
    // down (mem_handle destruction, e.g. at cache teardown).
    size_t onednn_graph_scratch_direct_outstanding_bytes_ = 0;

    // How many times onednn_graph_scratch_alloc() had to wait for the DIRECT
    // path to free up headroom under the cap (onednn_graph_scratch_direct_cap_bytes()
    // in the .cpp). Zero on a healthy run; logged once (WARN) on the first
    // wait and again with the final count at cache teardown, so a run's log
    // answers "did this ever engage" without a special env var.
    size_t onednn_graph_scratch_direct_wait_count_ = 0;

    // available_budget() snapshot taken the last time ensure_planned_arena_zones()
    // successfully (re)planned this device's arena. The DIRECT-path cap
    // defaults to a fraction of this rather than of live available_budget(),
    // so the cap doesn't shrink out from under the allocator as the arena's
    // own zones consume the budget it was planned against. 0 until the first
    // successful plan (compute_arena_zones_snapshot() below returns 0 for
    // "unset"). std::atomic, not a plain size_t guarded by
    // onednn_graph_scratch_mutex_ -- the WRITERS
    // (ensure_planned_arena_zones(), which is not itself synchronized with
    // onednn_graph_scratch_mutex_) and the READERS (onednn_graph_scratch_alloc()
    // and friends, always under that mutex) do not share a lock, so a plain
    // size_t here would be a data race.
    std::atomic<size_t> onednn_graph_scratch_direct_cap_plan_snapshot_bytes_{ 0 };

    // llama.cpp-ufix: the ceiling on the cap derived from it, 0 for none, as the arena's zones were sized.
    std::atomic<size_t> onednn_graph_direct_cap_ceiling_bytes_{ 0 };

    // Stores the snapshot above for zones kept as they are: the lower of the one held and available_budget() now, 0
    // being unset (zone_graph_direct_cap_snapshot_kept). The cap sizes the oneDNN Graph floor, so a snapshot that rose
    // across tenants while the arena is kept would grow the floor of a zone that already serves the shape (with the
    // DIRECT path) and ask for a rebuild. Only a rebuild stores the current budget outright.
    void onednn_graph_direct_cap_snapshot_keep();

    // llama.cpp-0oxf: these three were previously
    // function-local `static` variables inside their respective member
    // functions, which means ONE instance was shared across every
    // unified_cache object in the process -- on a multi-GPU host (this fork's
    // dev machine has a B70, a B50, and an iGPU) a second device's FIRST
    // request/wait/zone-miss went unlogged because the first device had
    // already flipped the process-wide latch. Per-instance members fix that;
    // onednn_graph_scratch_last_printed_request_size_ and
    // onednn_graph_scratch_first_wait_logged_ are only ever touched under
    // onednn_graph_scratch_mutex_, so a plain type is correct for them.
    // onednn_zone_clamp_warned_ stays atomic: ensure_planned_arena_zones() is
    // not synchronized with that mutex. onednn_graph_scratch_zone_miss_warned_
    // and onednn_graph_scratch_invalid_request_warned_ also stay atomic --
    // the latter is read/written from onednn_graph_scratch_alloc() BEFORE the
    // mutex is taken (the size==0/q==nullptr check happens ahead of the lock,
    // since there is nothing to lock for on an invalid request).
    // onednn_graph_scratch_oversized_request_logged_ and
    // onednn_graph_scratch_gave_up_waiting_logged_ (llama.cpp-pqgl) are the
    // same per-instance "log once" shape as
    // onednn_graph_scratch_first_wait_logged_ above, for
    // onednn_graph_scratch_wait_for_direct_headroom_locked()'s size>cap
    // early-out and onednn_graph_scratch_alloc_direct_locked()'s
    // gave-up-waiting ERROR respectively -- both only ever touched under
    // onednn_graph_scratch_mutex_, same as the other two.
    size_t            onednn_graph_scratch_last_printed_request_size_ = SIZE_MAX;
    bool              onednn_graph_scratch_first_wait_logged_         = false;
    bool              onednn_graph_scratch_oversized_request_logged_  = false;
    bool              onednn_graph_scratch_gave_up_waiting_logged_    = false;
    std::atomic<bool> onednn_graph_scratch_zone_miss_warned_{ false };
    std::atomic<bool> onednn_graph_scratch_invalid_request_warned_{ false };
    std::atomic<bool> onednn_zone_clamp_warned_{ false };
    // llama.cpp-oyfl: same per-instance "log once" shape as
    // onednn_zone_clamp_warned_ above and for the identical
    // reason -- ensure_planned_arena_zones() is a per-device member
    // function, so a function-local static here would again share one
    // latch across every device's unified_cache instance in the process.
    std::atomic<bool> nonfa_attn_scratch_clamp_warned_{ false };

    // llama.cpp-0oxf: sizes that have already had
    // their FIRST pool-hit debug line printed. The old gate
    // (print_this_request, "differs from the last size printed") is true
    // only for a size's very FIRST-EVER request, and a first request can
    // never be a pool hit (nothing has been freed into the pool for that
    // size yet) -- so gating the "reused from the DIRECT pool" print on it
    // made that line unreachable. Checked/inserted only under
    // onednn_graph_scratch_mutex_ (onednn_graph_scratch_alloc() holds it for
    // the whole function).
    std::unordered_set<size_t> onednn_graph_scratch_hit_sizes_printed_;

    // llama.cpp-0oxf, redesign after finding the ONEDNN zone cannot grow
    // post-load (arena_reserve()'s existing-arena branch ignores the zone
    // size arguments entirely once weights are resident -- see
    // onednn_graph_scratch_alloc()'s comment): a DIRECT buffer that
    // onednn_graph_scratch_free() releases is no longer hoisted back into
    // the general unified_alloc() pool via retain_handles_until_event(). It
    // is instead PARKED HERE, bucketed by its exact size and gated on its
    // release event (not under in-order reuse, llama.cpp-jwjz: see
    // onednn_graph_scratch_in_order_reuse_allowed()), so a future request of
    // the identical size (the common case across ubatches within one
    // generation, and across `-r N` reps of the same benchmark) is served
    // by reuse instead of a fresh
    // unified_alloc()/zeMemAllocDevice round trip. Implicitly bounded by
    // onednn_graph_scratch_direct_outstanding_bytes_'s cap: a pooled entry's
    // bytes stay charged against that cap (see the field's own comment
    // above), so the pool cannot grow without limit alongside fresh
    // allocations -- it competes with them for the same headroom.
    struct onednn_graph_scratch_pool_entry {
        mem_handle  owner;
        sycl::event release_event;
        // llama.cpp-c6ah: host-visible completion flag, written by a
        // DEVICE MARKER KERNEL (not a host_task -- see this struct's own
        // history below for why) submitted on get_event_watch_queue() at
        // park time, depending on release_event, once release_event
        // completes. When the backend streams carry profiling
        // (GGML_SYCL_QUEUE_PROFILING=1 or a requested profiling diagnostic),
        // release_event lives on a profiling-enabled stream, and
        // event_complete()'s own comment documents that the bare
        // command_execution_status query BLOCKS rather than polls on such a
        // queue -- so querying release_event directly here would
        // turn "skip an in-flight entry" into "wait for it", exactly the
        // bug this ticket closes. Pool lookups must go through
        // pool_entry_release_complete() rather than event_complete()
        // directly. flag_slot is -1 when no flag could be armed (the slab
        // failed to allocate, every slot was in use, the marker-kernel
        // submit threw, or the RED-arm test hook deliberately skipped
        // arming it; see onednn_graph_scratch_free()'s own comment) --
        // pool_entry_release_complete() falls back to the old (blocking,
        // but correct FOR AN UNWATCHED EVENT) event_complete() query in
        // that case, so a failed or skipped arm degrades to pre-fix
        // behaviour rather than misreporting readiness.
        //
        // Slot index into onednn_graph_scratch_flag_slab_, paired with
        // flag_generation so a slot COULD safely be handed to a different
        // entry even if that entry's own marker kernel were somehow still
        // pending when reused: the marker kernel writes flag_generation's
        // own value (not a bare 1/true) into the slot, and
        // pool_entry_release_complete() compares the slab's CURRENT value
        // against THIS entry's own generation, so a stale write carrying
        // an older generation cannot be misread as a newer entry's
        // completion. In-order reuse (llama.cpp-jwjz) does exercise that:
        // onednn_graph_scratch_try_reuse_pool_locked() can hand an entry
        // back while its marker is still pending, and returns the slot to
        // the free list then. The generation pairing alone is not enough
        // for that, because the out-of-order watch queue could run the
        // stale marker AFTER the next occupant's and leave the older value
        // in the slot. onednn_graph_scratch_flag_slot_last_marker_ closes
        // it: every marker on a slot also depends on that slot's previous
        // marker. Eviction returns a slot only once its entry is complete,
        // and onednn_graph_scratch_clear_pool_locked() still retires an
        // incomplete entry's slot rather than returning it.
        //
        // History: an earlier version of this design armed a
        // std::shared_ptr<std::atomic<bool>> flag via a host_task instead.
        // That was found (measured, both cards, 2026-09-09) to have a
        // fatal flaw invisible to every test that ran against it:
        // SUBMITTING a host_task whose depends_on() names an event from
        // ANOTHER queue blocks the submitting thread until that event
        // completes -- so onednn_graph_scratch_free() itself stalled for
        // the parked SDPA kernel's full duration on every single park,
        // worse than the blocking-query bug this ticket set out to fix.
        // An earlier "the bare query lies once a watcher exists" theory
        // was a misdiagnosis of this same effect: by the time submit()
        // returned, the kernel really was done, so the query, wait(), and
        // the flag all correctly reported complete -- there was no lying
        // query. A device kernel submitted the same way (depends_on()
        // naming a cross-queue event) does NOT block its submitting
        // thread (measured, both cards), which is why this design uses
        // one instead of a host_task.
        int32_t     flag_slot       = -1;
        uint32_t    flag_generation = 0;
        // llama.cpp-jwjz: copied from onednn_graph_scratch_direct_entry::in_order
        // at park time. False for a buffer last used on any other queue, which
        // then waits for its release like under TP.
        bool        in_order        = false;
    };

    std::unordered_map<size_t, std::vector<onednn_graph_scratch_pool_entry>> onednn_graph_scratch_reuse_pool_;

    // Together these two implement one invariant: every SUCCESSFUL DIRECT
    // request -- one that returns a real pointer -- is counted as exactly
    // one of hit or miss, never both and never neither. A request that does
    // NOT succeed (the genuine-exhaustion GGML_ABORT path, or its test-only
    // suppressed-abort return via g_onednn_graph_scratch_test_suppress_abort
    // in unified-cache.cpp) counts as neither: there is no pointer that was
    // either served from the pool (a hit) or freshly allocated (a miss).
    // See the public onednn_graph_scratch_pool_hit_count() accessor above.
    size_t onednn_graph_scratch_pool_hit_count_      = 0;
    // How many times a DIRECT request found no entry of its exact size in
    // the pool that onednn_graph_scratch_entry_usable_locked() reported
    // USABLE (reusable, device-resident, and correctly aligned -- not
    // merely reusable) -- the request then went through the
    // cap/eviction path and, ultimately, a real allocation. Logged at
    // teardown alongside the hit count so a run's log answers "how well is
    // the pool actually working" without extra instrumentation.
    size_t onednn_graph_scratch_pool_miss_count_     = 0;
    // How many pool entries were released for real rather than reused --
    // evicted under cap pressure (onednn_graph_scratch_evict_pool_until_fits_locked()),
    // released immediately because their size bucket was already at
    // onednn_graph_scratch_pool_depth_per_size()'s per-size depth limit
    // when onednn_graph_scratch_free() tried to park them, popped and
    // released immediately by onednn_graph_scratch_try_reuse_pool_locked()'s
    // own RESOLVE_FAILED branch (an entry whose event completed but whose
    // pointer could not be re-resolved -- should not happen for a still-
    // owned handle, but is a real release when it does), or released in
    // bulk by onednn_graph_scratch_clear_pool_locked() at one of its four
    // production reclaim points (cache teardown, arena_reserve()'s
    // context-reclaim branch, ggml_backend_sycl_set_runtime_context()'s
    // runtime-update reclaim, and shutdown_unified_cache()'s pre-census
    // pass), which counts every entry it clears as an eviction regardless
    // of the reason the pool is being reclaimed.
    size_t onednn_graph_scratch_pool_eviction_count_ = 0;
    // Running total of bytes currently sitting in the pool (across every
    // size bucket, reused or not yet), and its high-water mark. Distinct
    // from onednn_graph_scratch_direct_outstanding_bytes_, which also
    // includes bytes currently checked out to oneDNN.
    size_t onednn_graph_scratch_pool_bytes_          = 0;
    size_t onednn_graph_scratch_pool_peak_bytes_     = 0;

    // llama.cpp-c6ah: the ONE place that decides whether a pooled entry's
    // release is done, and the ONLY place in this class that may call
    // event_complete(entry.release_event) -- enforced by a source-gate test
    // (tests/test-sycl-onednn-graph-allocator-source.py). Prefers the
    // host-visible flag at entry.flag_slot (written by a device marker
    // kernel armed at park time -- see onednn_graph_scratch_pool_entry::flag_slot's
    // own comment for the full mechanism and history) over querying
    // entry.release_event directly, because, when the backend streams carry
    // profiling (GGML_SYCL_QUEUE_PROFILING=1 or a requested profiling
    // diagnostic), release_event lives on a profiling-enabled stream and
    // event_complete()'s own comment documents that a bare query BLOCKS
    // instead of polling there for an
    // UNWATCHED device-kernel event -- so entry.flag_slot, once armed
    // (>= 0), is the predicate this entry's completion is actually checked
    // through; this function only falls through to
    // event_complete(entry.release_event) when flag_slot is -1, i.e. no
    // flag could be armed for this entry, the one case where a direct
    // query is both correct and (still) blocking. Not `static`: reading
    // the slab requires instance state (onednn_graph_scratch_flag_slab_).
    // Every reader of a pool entry's completion --
    // onednn_graph_scratch_entry_usable_locked(),
    // onednn_graph_scratch_evict_pool_until_fits_locked(), and
    // onednn_graph_scratch_clear_pool_locked() -- must call this instead of
    // event_complete() directly, so the pool's "skip in-flight entries, do
    // not wait for them" design is actually non-blocking end to end. The
    // RED-arm test hook
    // (ggml_sycl_test_onednn_graph_scratch_force_blocking_pool_check) does
    // not branch inside this function at all -- it instead makes
    // onednn_graph_scratch_free()'s park site skip arming flag_slot in the
    // first place (see that hook's own declaration comment for why a
    // branch here is the wrong place). This function's flag_slot == -1
    // fallback is what the RED arm actually exercises. `const`: it only
    // READS onednn_graph_scratch_flag_slab_ through the entry's own
    // flag_slot/flag_generation and calls the static event_complete() --
    // both const-compatible -- and several callers (e.g.
    // onednn_graph_scratch_entry_usable_locked()) are themselves const
    // member functions, which cannot call a non-const one on `this`.
    bool onednn_graph_scratch_pool_entry_release_complete(const onednn_graph_scratch_pool_entry & entry) const;

    // llama.cpp-jwjz: true when every consumer of a Graph-scratch buffer
    // submits on this cache's own queue_ and queue_ is in-order: TP is
    // inactive for this device, and queue_ carries the in_order property.
    // The queue a device's kernels go to is
    // ggml_sycl_execution_queue_for_device() (common.hpp), which
    // ggml_backend_sycl_context::stream() caches: the TP shared-context queue
    // when TP is enabled, else this cache's queue_. A buffer freed with a
    // pending release event can then go to the next request at once, because
    // the next consumer's kernels queue behind the previous consumer's. The
    // ONEDNN zone free and the DIRECT pool's reuse both read this one
    // predicate.
    bool onednn_graph_scratch_consumers_in_order() const;

    // llama.cpp-jwjz: whether the DIRECT pool may hand back an entry whose
    // release has not completed. It is onednn_graph_scratch_consumers_in_order(),
    // unless a test forced completion-gated reuse
    // (onednn_graph_scratch_force_completion_gated_reuse_for_test()).
    // onednn_graph_scratch_alloc() evaluates it once per request and also
    // requires the request to be on this cache's queue; the result is the
    // `requester_in_order` the pool lookups below take. Only
    // REUSE relaxes. A real release (eviction under the cap, the per-size
    // depth overflow, the pool clear) still waits for completion, because it
    // returns the bytes to the general allocator, whose next owner may run
    // on any queue.
    bool onednn_graph_scratch_in_order_reuse_allowed() const;

    // llama.cpp-c6ah: lazily allocates
    // onednn_graph_scratch_flag_slab_ (a plain already-allocated check, NOT
    // std::call_once like get_event_watch_queue()'s own lazy pattern --
    // see this class's own onednn_graph_scratch_flag_slab_ member comment
    // for why that is sufficient here) via the sanctioned
    // unified_cache_malloc_host_tracked()/unified_cache_adopt_raw_host_allocation()
    // path -- the same one staging_'s own bootstrap allocation uses --
    // never a bare sycl::malloc_host. Fixed capacity, never reallocated: a
    // marker kernel already in flight can hold a raw pointer into a
    // specific slot's address, and growing the slab (freeing the old
    // buffer) while that kernel is still pending would leave it writing
    // through a dangling host pointer. Returns whether the slab is usable
    // (already allocated, or successfully allocated just now) -- callers
    // must still check onednn_graph_scratch_flag_slot_free_list_ is
    // non-empty before claiming a slot, since a usable slab can still be
    // fully checked out. Must be called with onednn_graph_scratch_mutex_
    // already held (every real caller is inside onednn_graph_scratch_free()'s
    // DIRECT branch, which takes that lock for its whole body).
    bool onednn_graph_scratch_ensure_flag_slab_locked();

    // Outcome of testing one pool entry against a request's `alignment` and
    // `device_id` -- see onednn_graph_scratch_entry_usable_locked() below.
    // Kept as a 4-way enum (not a bool) specifically so a caller can
    // distinguish EVENT_PENDING ("not ready yet, try the next entry, no
    // resolve() was even attempted") from RESOLVE_FAILED ("ready, but its
    // owner would not resolve -- an anomaly worth a hard stop") without a
    // second, redundant event_complete() query -- see the function's own
    // comment.
    //
    // "Reusable" below means the release completed, or in-order reuse is
    // allowed (onednn_graph_scratch_in_order_reuse_allowed()), in which case
    // the completion query is skipped and EVENT_PENDING is never returned.
    enum class onednn_graph_scratch_entry_fit {
        USABLE,              // reusable, resolves on device, and aligned -- ready to reuse
        EVENT_PENDING,       // release_event has not completed yet (resolve() was not attempted)
        RESOLVE_FAILED,      // reusable, but owner.resolve() did not return a device-resident pointer
        ALIGNMENT_MISMATCH,  // reusable and resolved fine, but not at the requested alignment
    };

    // Tests pool entry `entry` against a request of `alignment` bytes on
    // `device_id` right now. Shared by onednn_graph_scratch_try_reuse_pool_locked()
    // (which pops and reuses a USABLE entry) and
    // onednn_graph_scratch_pool_size_ready_locked() (which only peeks for
    // USABLE) -- both MUST agree on this definition, because a laxer peek
    // than the real reuse attempt would let onednn_graph_scratch_wait_for_direct_headroom_locked()'s
    // wait loop believe a same-size entry is ready when the post-wait
    // re-check still misses it (event-complete but misaligned), skipping
    // the eviction sweep that was supposed to make the request actually fit
    // under the cap -- a silent fail-open of the DIRECT cap. `out_resolved`,
    // if non-null, receives the resolve() result whenever a resolve is
    // actually attempted (every outcome except EVENT_PENDING), so a caller
    // that needs the resolved pointer on a USABLE result, or needs to tell
    // RESOLVE_FAILED apart from ALIGNMENT_MISMATCH for its own branching,
    // does not have to resolve() a second time. This single call already
    // performs the one completion query (via
    // onednn_graph_scratch_pool_entry_release_complete(), llama.cpp-c6ah --
    // NOT a direct event_complete() query, which blocks rather than polls
    // on a queue that carries profiling: GGML_SYCL_QUEUE_PROFILING=1 or a
    // requested profiling diagnostic) and, if
    // that passes, the one resolve() query this entry needs for this
    // request -- a caller must NOT query completion on the same entry
    // itself first; doubling the query here would double that cost per
    // candidate entry for no benefit, since EVENT_PENDING already reports
    // exactly that outcome. It makes no completion query at all when both
    // `requester_in_order` and entry.in_order hold (llama.cpp-jwjz): the
    // entry's previous consumer and this request then share the cache's
    // in-order queue, which orders them. Callers must hold
    // onednn_graph_scratch_mutex_.
    onednn_graph_scratch_entry_fit onednn_graph_scratch_entry_usable_locked(
        const onednn_graph_scratch_pool_entry & entry,
        size_t                                  alignment,
        int                                     device_id,
        bool                                    requester_in_order,
        resolved_ptr *                          out_resolved = nullptr) const;

    // Try to serve `size` bytes from onednn_graph_scratch_reuse_pool_: if a
    // bucket for that exact size holds an entry onednn_graph_scratch_entry_usable_locked()
    // reports USABLE for `alignment`/`device_id`, pops it and returns true
    // with *out_owner/*out_ptr set. Does NOT touch
    // onednn_graph_scratch_direct_outstanding_bytes_ (a pooled entry's bytes
    // were never removed from it) or note_onednn_graph_scratch_alloc_locked()
    // (the caller does that, same as for a fresh allocation) -- this helper
    // only does the pool lookup/resolve. The pool is keyed on size alone, so
    // a size match does not guarantee an alignment match -- an
    // ALIGNMENT_MISMATCH entry is skipped (left pooled for a future request
    // it does satisfy) rather than handed back misaligned; a RESOLVE_FAILED
    // entry is treated as a hard failure for this call (see the function
    // body) rather than skipped, since a resolve failure on a still-owned
    // handle indicates a bug, not an ordinary cache miss. Callers must hold
    // onednn_graph_scratch_mutex_.
    bool onednn_graph_scratch_try_reuse_pool_locked(size_t       size,
                                                    size_t       alignment,
                                                    int          device_id,
                                                    bool         requester_in_order,
                                                    mem_handle * out_owner,
                                                    void **      out_ptr);

    // True if onednn_graph_scratch_reuse_pool_ already holds an entry of
    // exactly `size` that onednn_graph_scratch_entry_usable_locked() reports
    // USABLE for `alignment`/`device_id` -- a peek, not a pop (does not
    // touch ownership or any counter). Used by
    // onednn_graph_scratch_wait_for_direct_headroom_locked()'s wait loop to
    // recognise "the exact size (and alignment, and device) this request
    // needs just became available" and skip the general cap-eviction sweep
    // for that iteration, so a request does not evict OTHER sizes' pool
    // entries when its own size is already sitting there ready. Must apply
    // the identical usability test as
    // onednn_graph_scratch_try_reuse_pool_locked()'s own pop (both go
    // through onednn_graph_scratch_entry_usable_locked()) -- see that
    // function's comment for why a laxer peek is a silent fail-open of the
    // DIRECT cap. Callers must hold onednn_graph_scratch_mutex_.
    bool onednn_graph_scratch_pool_size_ready_locked(size_t size,
                                                     size_t alignment,
                                                     int    device_id,
                                                     bool   requester_in_order) const;

    // Single entry point for a DIRECT request's pool lookup: looks up
    // `size`/`alignment` for `device_id` via onednn_graph_scratch_try_reuse_pool_locked()
    // and, on a hit, records ownership, the hit counter, and the
    // once-per-size debug print -- returning the resolved pointer directly,
    // so every call site reads as `if (void * p =
    // onednn_graph_scratch_try_pool_locked(...)) return p;`. Factored out
    // (rather than inlined at each call site) because
    // onednn_graph_scratch_alloc_direct_locked() re-checks the pool at more
    // than one point (a lock drop between checks can let a concurrent
    // free() park the requested size). Returns nullptr on a miss, with NO
    // side effect for the miss (no counter touched here): the pool is
    // checked at up to three points for one DIRECT request (before ever
    // waiting, after wait_for_direct_headroom_locked()'s poll loop, and
    // after the drain-and-retry), and only the request's FINAL outcome --
    // was it ever served from the pool, or did it ultimately fall through
    // to a fresh unified_alloc() -- should count as exactly one hit or one
    // miss. Miss accounting lives at
    // onednn_graph_scratch_alloc_direct_locked()'s own tail, past every
    // re-check, not here. Callers must hold onednn_graph_scratch_mutex_.
    void * onednn_graph_scratch_try_pool_locked(size_t size, size_t alignment, int device_id, bool requester_in_order);

    // The DIRECT (non-arena) allocation tail of onednn_graph_scratch_alloc()
    // -- request setup, the forced-fail test hook, the unlock/drain/relock/
    // retry-once on a failed unified_alloc(), the loud ERROR+ABORT on
    // genuine exhaustion, and the resolve-to-device-pointer check. `lock` is
    // held on entry but may be dropped and reacquired internally (both
    // wait_for_direct_headroom_locked() and the drain-and-retry can block).
    // Reached only once neither the ONEDNN zone nor the reuse pool could
    // serve the request.
    void * onednn_graph_scratch_alloc_direct_locked(size_t                         size,
                                                    size_t                         alignment,
                                                    sycl::queue *                  q,
                                                    int                            device_id,
                                                    bool                           requester_in_order,
                                                    std::unique_lock<std::mutex> & lock);

    // Evict completed (onednn_graph_scratch_pool_entry_release_complete()
    // true) reuse-pool entries -- real release, destructing the owned
    // mem_handle -- stopping as soon as
    // outstanding DIRECT bytes + `size` fits under `cap`, so as much of the
    // pool survives as possible. A size bucket that empties out during
    // eviction is erased from onednn_graph_scratch_reuse_pool_ entirely
    // rather than left behind as a permanent empty-vector map entry.
    // Returns whether it fits after
    // evicting (which may already have been true before evicting anything).
    // Callers must hold onednn_graph_scratch_mutex_.
    bool onednn_graph_scratch_evict_pool_until_fits_locked(size_t size, size_t cap);

    // Block (bounded) until outstanding DIRECT bytes + `size` fits under the
    // cap, or the total wait timeout expires (by polling for pool entries to
    // complete and evicting them via onednn_graph_scratch_evict_pool_until_fits_locked()
    // above). Drops `lock` while waiting -- holding it would only block
    // onednn_graph_scratch_free() (called from oneDNN's free callback,
    // possibly on a different thread) from parking a newly-freed entry this
    // wait might otherwise evict on its very next poll -- and re-acquires it
    // before returning. Returns false if the timeout expired without
    // fitting; the caller still attempts the allocation afterward and aborts
    // loudly on failure rather than refusing pre-emptively on what may be a
    // one-off spike. `alignment`/`device_id` are threaded through to
    // onednn_graph_scratch_pool_size_ready_locked()'s per-iteration peek --
    // see that function's comment for why a peek that ignored them could
    // report "ready" for an entry the post-wait re-check would still miss.
    // `requester_in_order` is threaded the same way (llama.cpp-jwjz).
    // `out_was_oversized` is set true only when the returned false came from
    // the size>cap early-out (no wait was attempted -- that branch already
    // logs its own latched WARN), false in every other case including a
    // genuine timed-out wait; lets the caller avoid logging its own
    // "gave up waiting" ERROR for a call that never actually waited
    // (llama.cpp-pqgl).
    bool onednn_graph_scratch_wait_for_direct_headroom_locked(size_t                         size,
                                                              size_t                         alignment,
                                                              int                            device_id,
                                                              bool                           requester_in_order,
                                                              std::unique_lock<std::mutex> & lock,
                                                              bool &                         out_was_oversized);

    // Releases every entry in onednn_graph_scratch_reuse_pool_ (real release
    // for an entry whose release_event has already completed; handed to
    // retain_handles_until_event() for one still in flight -- destructing an
    // in-flight entry here unconditionally would return its VRAM to the
    // general unified_alloc() pool while a queued SDPA kernel might still be
    // reading it, the exact fault class this ticket exists to close),
    // decrementing
    // onednn_graph_scratch_direct_outstanding_bytes_/onednn_graph_scratch_pool_bytes_
    // and counting each as an eviction regardless of which path released it.
    // Called at cache teardown (shutdown_resources()), at the same point
    // arena_reserve() reclaims the KV/RUNTIME zones for a new context, and
    // from ggml_backend_sycl_set_runtime_context() (ggml-sycl.cpp) on every
    // successful runtime n_ctx/n_ubatch update via the free-function wrapper
    // unified_cache_reclaim_onednn_graph_scratch_pool() -- a pooled DIRECT
    // buffer must not outlive the context it was allocated for. Callers must
    // hold onednn_graph_scratch_mutex_. Only the teardown call site
    // (shutdown_resources()) takes it explicitly, since it is not already
    // inside an onednn_graph_scratch_* entry point; the context-reclaim and
    // runtime-update call sites both go through
    // onednn_graph_scratch_reclaim_pool() above, which acquires the lock
    // itself before calling this.
    void onednn_graph_scratch_clear_pool_locked();

    // Logs the pool hit/miss/eviction counts and peak pooled bytes -- silent
    // if the pool was never used (matches the "silent unless interesting"
    // convention used elsewhere in this file for exactly this kind of
    // summary). The counters are CUMULATIVE for the process's lifetime (not
    // reset per call), which the log line itself says explicitly so a run
    // with several context-reclaim/runtime-update summaries is not misread
    // as each one reporting only what happened since the previous summary.
    // `at_teardown` selects the log level: WARN for the once-per-process
    // cache-teardown summary, INFO for the routine context-reclaim/runtime-
    // context-update summaries that fire on every model switch or context
    // resize (a WARN per model switch at default verbosity would be too
    // noisy for a routine event). Callers must hold onednn_graph_scratch_mutex_.
    void onednn_graph_scratch_log_pool_summary_locked(const char * context, bool at_teardown) const;
#endif

    std::vector<pp_moe_onednn_scratch_slot> pp_moe_onednn_scratch_slots_;
    std::vector<pp_moe_onednn_scratch_slot> pp_moe_onednn_retired_slots_;
    size_t                                  pp_moe_onednn_weight_slot_size_     = 0;
    size_t                                  pp_moe_onednn_activation_slot_size_ = 0;
    size_t                                  pp_moe_onednn_output_slot_size_     = 0;
    uint32_t                                pp_moe_onednn_ring_depth_           = 0;
    uint64_t                                pp_moe_onednn_next_generation_      = 1;
    std::mutex                              pp_moe_onednn_scratch_mutex_;

    // Persistent scratch buffers for TG optimization (persistent kernels).
    // Keyed by name for flexibility (e.g., "activations", "work_counter", "temp").
    struct persistent_scratch_entry {
        void *     device_ptr = nullptr;
        size_t     size       = 0;
        bool       pinned     = true;
        mem_handle owner;
    };

    std::unordered_map<std::string, persistent_scratch_entry> persistent_scratches_;
    mutable std::mutex                                        persistent_scratch_mutex_;

    // === Inference Scratch Pool (epoch-refcounted, llama.cpp-2757 / iiff Option C) ===
    // Pre-allocated VRAM block for per-op temporaries, split into a ring of
    // equal-sized regions. get_scratch() bump-allocates within the CURRENT
    // region and increments its live count; return_scratch() decrements it --
    // the epoch refcount that replaces the pool's former unconditional-reset
    // "stack discipline" no-op. scratch_pool_epoch_boundary() rewinds the
    // current region to offset 0 once its live count is back to zero (the
    // same instant the old unconditional reset used to fire); if the region
    // is still live at that boundary it is left untouched -- any pointer
    // handed out from it must stay valid -- and the ring rotates to the next
    // region instead. See unified_cache::scratch_pool_epoch_boundary() for
    // the full policy, including the "every region still live" refusal.
    struct scratch_pool_region {
        std::atomic<size_t>  off{ 0 };   // Bump offset within this region
        std::atomic<int64_t> live{ 0 };  // Outstanding get_scratch() allocations (the epoch refcount)
        size_t               hwm = 0;    // High-water mark for diagnostics
    };

    static constexpr int kScratchPoolRegionCount = 2;  // Minimum viable per llama.cpp-2757: current + linger

    void *     scratch_pool_ptr_  = nullptr;           // Base pointer (device VRAM), spans all regions
    size_t     scratch_pool_size_ = 0;                 // Total pool bytes across all regions
    // Canonical owner for either allocation path. Arena reservations retain
    // the exact allocation-time id/generation/zone/offset/extent capability;
    // direct reservations retain the owning unified_alloc handle.
    mem_handle              scratch_pool_owner_;
    mutable std::mutex      scratch_pool_mutex_;
    std::condition_variable scratch_pool_cv_;
    // A published pool owner is released outside scratch_pool_mutex_, because
    // its destruction may run arbitrary allocation teardown. This flag keeps
    // reserve and shutdown transactions from observing the owner in transit.
    // Two kinds of owner are still dropped under the mutex, both inside
    // reserve_scratch_pool(): a block the reserve has not published (a failed
    // admission's zone_free, a failed resolve's reset), and the kept rooms of
    // retired experts that a WEIGHT zone miss there takes. Each kept room is
    // one WEIGHT zone block whose handle holds no entry or chunk lease, so
    // dropping it runs nothing but that block's free: g_cache_rw_mutex shared,
    // g_runtime_alloc_mutex and the allocator group's mutex, which the reserve
    // already takes under this mutex, and leaf locks.
    bool                    scratch_pool_release_in_progress_ = false;

    std::array<scratch_pool_region, kScratchPoolRegionCount> scratch_pool_regions_;
    // Per-region (one-epoch) capacity, i.e. the reserve_scratch_pool(pool_bytes)
    // sizing contract: scratch_pool_size_ == scratch_pool_region_bytes_ *
    // kScratchPoolRegionCount, not the other way around -- see the sizing
    // comment at the top of reserve_scratch_pool().
    size_t                                                   scratch_pool_region_bytes_ = 0;
    // Index of the region get_scratch()/scratch_pool_epoch_boundary()
    // currently target. Atomic even though scratch_pool_epoch_boundary() is
    // documented as never concurrent with in-graph get_scratch()/return_scratch() (the same
    // assumption the old single scratch_pool_off_ relied on) -- relaxed
    // ordering costs nothing on the fast path and removes the UB if that
    // assumption is ever violated by a path CLAUDE.md documents as
    // overlapping (e.g. persistent-TG/deferred-copy submission).
    std::atomic<int>                                         scratch_pool_current_{ 0 };

    // Reset every region to its just-(re)reserved empty state (off=0, live=0,
    // hwm=0) and point scratch_pool_current_ back at region 0. Called from
    // reserve_scratch_pool() (new/regrown pool) and shutdown teardown.
    void scratch_pool_reset_regions();

    // Map a pointer previously returned by get_scratch() back to its region
    // index, or -1 if it does not belong to this pool. The ring is small and
    // fixed-size, so a direct address-range check per region is cheap enough
    // to need no separate registry (unlike unified_free_record()'s general
    // mem_handle-keyed routing).
    int scratch_pool_region_of(const void * ptr) const;

    // Safety margin subtracted from L0-reported free VRAM to avoid driver OOM.
    static constexpr size_t VRAM_SAFETY_MARGIN = 128 * 1024 * 1024;  // 128 MB

    // Deferred frees to avoid releasing buffers while in flight. The vectors
    // have their own mutex because enqueue can run outside rw_mutex_. Retired
    // entry state remains protected by rw_mutex_; the atomic count lets an
    // ordinary backend synchronize notice final-lease work without touching an
    // entry or a potentially destroyed cache from mem_handle's destructor.
    mutable std::mutex                    deferred_frees_mutex_;
    std::vector<deferred_free_entry>      deferred_frees_;
    uint64_t                              deferred_free_sequence_ = 0;  // guarded by deferred_frees_mutex_
    std::vector<deferred_host_free_entry> deferred_host_frees_;
    std::atomic<size_t>                   retired_pending_count_{ 0 };
    // The keys of the retired entries entries_ still holds: what finalize_retired_entries_locked() walks, so the
    // deferred-free pass on every synchronize costs what is retired, not the size of the cache (tens of thousands of
    // expert entries on a MoE model). Guarded by rw_mutex_, with entries_. transition_to_retired_locked() adds a key,
    // and a restore, unretire_entry_locked() and erase_entry_locked() take it out: the set and retired_pending_count_
    // name the same entries. A retired entry still leased stays in the set until the pass that finds its last lease
    // gone erases it.
    // Retirement must not fail once withdrawal has begun, so an insert that cannot allocate only sets
    // retired_index_incomplete_, and the next finalize walks every entry once to put the missing keys back. The set
    // takes the standard allocator, not cache_guard_allocator: the private fixtures' allocation-failure countdown counts
    // the cache's map allocations, and an index insert must not take the failure a fixture aimed at one of them.
    using retired_key_set = std::unordered_set<unified_cache_key, unified_cache_key_hash>;
    retired_key_set retired_keys_;
    bool            retired_index_incomplete_ = false;
    // Keys the finalize found naming no retired entry, a bookkeeping slip it repairs; it warns on the 1st, 2nd, 4th, ...
    // so a recurring slip stays visible without flooding the log. Guarded by rw_mutex_.
    uint64_t        retired_index_stale_keys_ = 0;
    // The retired-room list: the rooms revivable retires keep, by sequence, oldest first, which is the order a zone
    // miss takes them in. A listed entry stays retired and counted in retired_pending_count_ and retired_keys_, and the
    // finalize leaves it. retired_room_mutex_ guards the list alone and is a leaf below every other cache lock: it is
    // taken under rw_mutex_ (and direct_stage_mutex_), with no cache lock, or by a KV or WEIGHT zone miss after
    // zone_alloc_once() let its allocator group's mutex go, under whatever lock the allocation's caller holds. Under it
    // only a record handle's spin lock (a leaf: a use count, a test's copy) and the SYCL runtime's event status query
    // run, and no owner is dropped. The miss drops the owners it took after letting it go, still under the caller's
    // lock: scratch_pool_mutex_ (reserve_scratch_pool()), rw_mutex_ and the layout pool's mutex (allocate_slot()),
    // partial_mutex_ (load_partial_rows()), and outside this class g_tensor_inventory_mutex (ggml-sycl.cpp, a
    // context's ring re-plan), g_tp_dev1_kv_cache_mutex (ggml-sycl.cpp), g_packed_k_sidecar_mutex (fattn.cpp) and
    // vram_pool's mutex. A miss while a graph computes reaches neither this lock nor a drop, whatever its caller holds.
    // A drop takes g_cache_rw_mutex shared and g_runtime_alloc_mutex, one at a time, then the allocator group's mutex
    // with the arena authority's mutex and g_runtime_alloc_mutex under it: the allocation each of those callers makes
    // under its lock already takes all of them. The sequence is written only under rw_mutex_ held exclusively, where
    // every listing happens.
    retired_room_list  retired_rooms_;
    uint64_t           retired_room_sequence_ = 0;
    mutable std::mutex retired_room_mutex_;

    struct inflight_unpin_entry {
        ggml_sycl_cache_id key       = {};
        ggml_layout_mode   layout    = GGML_LAYOUT_AOS;
        bool               has_event = false;
        sycl::event        event;
    };

    // Entries pinned for in-flight kernels.
    std::list<inflight_unpin_entry> inflight_unpins_;

    // === Async Layer Prefetch State ===
    // Background worker thread pins layer weights ahead of kernel execution.

    struct prefetch_request {
        int               layer_id;
        layer_weight_set  weights;
        ggml_layout_mode  layout;
        prefetch_priority priority;
    };

    // Prefetch queue and worker thread
    std::deque<prefetch_request> prefetch_queue_;
    std::mutex                   prefetch_mutex_;
    std::condition_variable      prefetch_cv_;
    std::thread                  prefetch_worker_;
    std::atomic<bool>            prefetch_shutdown_{ false };
    std::atomic<bool>            prefetch_started_{ false };
    std::mutex                   prefetch_lifecycle_mutex_;  // Guards start/stop of prefetch_worker_

    // Start the background prefetch worker thread (called lazily on first queue_layer_prefetch).
    void start_prefetch_worker();

    // Stop the background prefetch worker thread (called from destructor).
    void stop_prefetch_worker();

    // Per-layer ready tracking
    // Guarded by layer_state_mutex_
    std::unordered_map<int, bool>             layer_ready_;    // layer_id -> ready
    std::unordered_map<int, layer_weight_set> layer_weights_;  // for release_layer unpin
    std::unordered_map<int, ggml_layout_mode> layer_layouts_;  // layout used for pinning
    mutable std::mutex                        layer_state_mutex_;
    std::condition_variable                   layer_ready_cv_;

    // The prefetch worker loop (runs on background thread)
    void prefetch_worker_loop();

    // === Direct Staging Lookup Mirrors ===
    // Non-owning mirrors for legacy/raw-pointer call sites and diagnostics.
    // Canonical allocation lifetime is entries_ + mem_handle leases; these maps
    // must not be treated as independent caches or ownership roots.
    // Keyed by full ggml_sycl_cache_id (uses proven detail::cache_id_hash/equal_fn).
    // Thread-safe via direct_stage_mutex_ (shared for reads, exclusive for writes).
    using direct_entry_map = std::unordered_map<
        ggml_sycl_cache_id,
        weight_entry,
        detail::cache_id_hash,
        detail::cache_id_equal_fn,
        detail::cache_guard_allocator<std::pair<const ggml_sycl_cache_id, weight_entry>>>;
    direct_entry_map direct_weight_entries_;
    direct_entry_map direct_expert_entries_;
    mutable std::shared_mutex direct_stage_mutex_;

    // Set to true when a cached weight's device allocation is released -- eviction
    // to host, drop, or async evict.  Used by graph replay / persistent TG to know
    // that baked pointers may reference freed device memory.
    //
    // Three releases leave it alone, each because something else already drops
    // or holds every recorded pointer to the storage (finalize_retired_entries_locked):
    //   - an optional layout copy (a WOQ copy): only yield_optional_layouts_begin()
    //     releases one, and that transaction bumps the exec-graph epoch, and
    //     persistent TG never reads a WOQ copy;
    //   - an expert move's retire (retired_by_expert_move): the move's publication
    //     bumps the exec-graph epoch, so each context drops the exec graphs it
    //     recorded before its next replay, and persistent TG refuses any graph
    //     with a MUL_MAT_ID, so it holds no expert pointer. A move whose
    //     publication did not run sets the latch through latch_evictions().
    //   - a kept room a zone miss takes (release_retired_room_owners), and the
    //     erase of an entry whose room went back in a zone miss or in a
    //     teardown's release behind its drain (allocation_released_via_owner):
    //     a block graphlet, the one recording behind the latch that bakes an
    //     expert pointer, keeps a counted handle on the entry, which keeps it
    //     off the retired-room list, and a fill's copy record that still holds
    //     the owner makes a miss's pick skip the room.
    // A pressure eviction, a drop or an async evict of the same entry latches.
    //
    // It is a latch, but NOT a process-lifetime one: reclaim_weight_entries()
    // clears it, so the flag is scoped to the current weight population rather
    // than to the cache object.  That clear is sound because every reclaim mode is
    // a model load/unload boundary -- entries it frees belong to a model whose
    // graphs are gone, and entries it preserves keep their device pointers.
    // (llama.cpp-jx51: the clear is unconditional even when entries were
    // preserved, so a live model that suffered an eviction BEFORE another model's
    // reclaim has its replay gate re-armed to false while its own baked pointers
    // are still stale.  Narrow -- it needs two loaded models -- and left as-is;
    // see the ticket.)
    std::atomic<bool> has_evictions_{ false };

    // === Multi-Device Partial Row Cache ===
    // Stores SOA-reordered partial weight tensors for multi-device tensor split.
    // Key: stable tensor cache identity + device + source row range.
    // Value: device pointer + metadata.
    struct partial_rows_key {
        ggml_sycl_cache_id tensor_id;
        int                device_idx;
        ggml_type          type;
        int64_t            ncols;
        int64_t            row_start;
        int64_t            row_count;

        bool operator==(const partial_rows_key & other) const {
            return device_idx == other.device_idx && type == other.type && ncols == other.ncols &&
                   row_start == other.row_start && row_count == other.row_count &&
                   detail::cache_id_equal(tensor_id, other.tensor_id);
        }
    };

    struct partial_rows_key_hash {
        size_t operator()(const partial_rows_key & key) const {
            size_t h = detail::cache_id_hash{}(key.tensor_id);
            h        = detail::cache_hash_combine(h, std::hash<int>()(key.device_idx));
            h        = detail::cache_hash_combine(h, std::hash<int>()((int) key.type));
            h        = detail::cache_hash_combine(h, std::hash<int64_t>()(key.ncols));
            h        = detail::cache_hash_combine(h, std::hash<int64_t>()(key.row_start));
            h        = detail::cache_hash_combine(h, std::hash<int64_t>()(key.row_count));
            return h;
        }
    };

    struct partial_entry {
        void *     ptr;
        int        device_idx;
        ggml_type  type;
        int64_t    ncols;
        int64_t    row_start;
        int64_t    row_count;
        size_t     bytes;
        mem_handle owner;
    };

    std::unordered_map<partial_rows_key, partial_entry, partial_rows_key_hash> partial_cache_;
    std::mutex                                                                 partial_mutex_;

    // === Placement Plan (P4) ===
    mutable std::shared_ptr<const lifecycle_plan_snapshot> placement_plan_snapshot_;
    std::atomic<uint64_t>                                  into_empty_skip_key_{ 0 };
    std::atomic<uint64_t>                                  into_empty_foreign_key_{ 0 };
    std::atomic<int>                                       planned_materialization_depth_{ 0 };

    bool planned_materialization_allowed(const char *                 op,
                                         const ggml_sycl_cache_id &   key,
                                         ggml_layout_mode             layout,
                                         const char *                 caller,
                                         const placement_cache_read * retained_read = nullptr) const;

    // The body of register_host_expert() and register_host_expert_owned():
    // storage_owner keeps the storage alive, typed_owner (when valid) becomes
    // the entry's direct_alloc_owner. A non-null ready_event publishes the
    // entry IN_PROGRESS behind that event (the copy still filling it).
    // replace_existing = false refuses any key that already has an entry.
    // A non-null moved_from gives a new entry that entry's model ownership,
    // and refuses the registration when that entry is gone.
    bool register_host_expert(ggml_sycl_cache_id        key,
                              void *                    ptr,
                              size_t                    size,
                              ggml_layout_mode          layout,
                              mem_handle *              out_handle,
                              std::shared_ptr<void>     storage_owner,
                              const mem_handle &        typed_owner,
                              const sycl::event *       ready_event      = nullptr,
                              bool                      replace_existing = true,
                              const unified_cache_key * moved_from       = nullptr);

    // What retire_expert_entry_at_locked() takes out of the lookup maps, kept as the maps' own nodes, so that
    // restore_expert_entry_at_locked() puts them back without building new ones and a loan's rollback allocates no
    // node (llama.cpp-mwmr). Either may be empty: the mirror when it named other storage, the mapping when the id was
    // mapped to another entry or handed to one.
    struct expert_retire_nodes {
        direct_entry_map::node_type mirror;
        id_map::node_type           mapping;
    };

    // remap_or_erase_id_mapping_locked(), except that a mapping it would erase moves to *erased instead.
    void remap_or_extract_id_mapping_locked(const ggml_sycl_cache_id & id,
                                            const unified_cache_key &  removed_key,
                                            id_map::node_type *        erased);

    // Retire exactly the entry at `exact`, never another entry under the same id. The direct mirror goes only when it
    // names that entry's storage, and the id mapping only when it names that entry and no other entry takes the id
    // over. Each moves to *released as its node, for the caller to drop with no lock held or to hand back to
    // restore_expert_entry_at_locked(). Allocates nothing. Callers hold direct_stage_mutex_ and rw_mutex_.
    expert_retire_status retire_expert_entry_at_locked(const unified_cache_key & exact, expert_retire_nodes * released);

    // The body refill_lent_triplet() and admit_host_triplet() share: one set of checks, sizes, copies and publication,
    // so the two cannot drift apart. `admit` widens the source from a loan's host copy to any pinned host copy in a
    // host zone, sized exactly as its entry; it never loosens the refill.
    bool copy_host_triplet_to_device(const expert_move_member members[3], bool admit, expert_move_record & out);

    // Undo retire_expert_entry_at_locked() for an entry the caller still holds a lease on: live again, counted out of
    // the retired entries, and each node retire took re-inserted unless another entry has published its own under the
    // id since. Re-inserting a node allocates no node; it can grow a map's bucket array only when the map holds more
    // entries than it did when the node came out. Callers hold direct_stage_mutex_ and rw_mutex_; a node not taken
    // stays with the caller.
    void restore_expert_entry_at_locked(const unified_cache_key & exact, expert_retire_nodes & released);

    // Stats
    mutable std::atomic<size_t> hits_{ 0 };
    mutable std::atomic<size_t> misses_{ 0 };

    mutable std::shared_mutex           rw_mutex_;
    mutable std::condition_variable_any entry_cv_;

    // The SCRATCH marked set's entries, and the walk's record of a chunk it could not release.
    struct marked_chunk_entry {
        size_t   chunk_idx;
        uint64_t owner;
    };

    struct marked_chunk_refusal {
        size_t               chunk_idx;
        pinned_chunk_release status;
    };

    // The core, called with marked_set_mutex_ held: release_zone_chunk(), and on DONE erase the chunk's entries and
    // hand over its carrier. The vector form appends to a vector its caller reserved; the single-slot form is the
    // public form's, and allocates nothing.
    pinned_chunk_release release_marked_chunk_locked(size_t                                           chunk_idx,
                                                     std::vector<pinned_chunk_pool::released_chunk> & out,
                                                     bool                                             orphan_if_live);
    pinned_chunk_release release_marked_chunk_locked(size_t chunk_idx, pinned_chunk_pool::released_chunk & out);
    // A walk's candidates: one per chunk, in set order, owned by `owner` when any of the chunk's entries is.
    static void          marked_candidate_note(std::vector<marked_chunk_entry> & candidates,
                                               const marked_chunk_entry &        entry,
                                               uint64_t                          owner);
    // The `released` and `return refused` lines, printed after both locks have dropped.
    void                 print_marked_released(size_t n_released, size_t released_bytes);
    void                 print_marked_refusals(const std::vector<marked_chunk_refusal> & refusals);

    mutable std::mutex              marked_set_mutex_;
    std::vector<marked_chunk_entry> marked_set_;

    // One context's open SCRATCH transaction: its thread (the one whose grows it records), whether it is the trial's
    // (OPEN) or the reserve's own (MARK), the n_ubatch it opened at, which the witness names, the chunk count at its
    // MARK, and the chunks it grew, in order.
    struct host_scratch_txn {
        uint64_t            owner = 0;
        std::thread::id     thread;
        bool                trial    = false;
        uint32_t            n_ubatch = 0;
        size_t              mark     = 0;
        std::vector<size_t> chunks;
    };

    // What a closing or truncating step took out of a transaction under host_scratch_txn_mutex_, acted on after it
    // drops: whether the owner had one open, whose it was, and the chunks it gives up.
    struct host_scratch_txn_taken {
        bool                found    = false;
        bool                trial    = false;
        uint32_t            n_ubatch = 0;
        std::vector<size_t> chunks;
    };

    // OPEN and MARK, each under host_scratch_txn_mutex_ alone. They move no chunk and return 0.
    size_t                 host_scratch_trial_open(uint64_t owner, uint32_t n_ubatch);
    size_t                 host_scratch_trial_mark(uint64_t owner, uint32_t n_ubatch);
    // KEEP and RETURN take every chunk and close the transaction; RETURN_TO_MARK (`to_mark`) takes the chunks grown
    // since the mark and leaves it open.
    host_scratch_txn_taken host_scratch_trial_take(uint64_t owner, bool to_mark);
    // RETURN and RETURN_TO_MARK: the witness, the filing, and the withdrawn bytes given back to the ledger.
    size_t host_scratch_trial_file(uint64_t owner, const host_scratch_txn_taken & taken, const char * txn);
    // The SCRATCH bytes of `chunks` still counted in the zone (each chunk's zone share; a withdrawn or released chunk
    // counts 0).
    size_t host_scratch_counted_bytes(const std::vector<size_t> & chunks) const;
    // `[HOST-ARENA] SCRATCH <txn> dev=%d n_ubatch=%u kept|returned %.1f MB (%zu chunk(s))`, only when chunks moved.
    void   host_scratch_trial_witness(const char * txn,
                                      uint32_t     n_ubatch,
                                      const char * verb,
                                      size_t       bytes,
                                      size_t       n_chunks);

    mutable std::mutex            host_scratch_txn_mutex_;
    std::vector<host_scratch_txn> host_scratch_txns_;

    // Host memory arena (pinned_chunk_pool).
    // Bypasses Intel Level Zero's ~11GB per-allocation limit via 2GB chunks.
    // Initialized with capped budget (128 GB) to prevent unbounded growth.
    std::unique_ptr<pinned_chunk_pool> host_arena_;
};

class scoped_planned_materialization {
  public:
    scoped_planned_materialization(unified_cache * cache, const char * reason) : cache_(cache) {
        if (cache_) {
            cache_->begin_planned_materialization(reason);
        }
    }

    ~scoped_planned_materialization() {
        if (cache_) {
            cache_->end_planned_materialization();
        }
    }

    scoped_planned_materialization(const scoped_planned_materialization &)             = delete;
    scoped_planned_materialization & operator=(const scoped_planned_materialization &) = delete;

    scoped_planned_materialization(scoped_planned_materialization && other) noexcept : cache_(other.cache_) {
        other.cache_ = nullptr;
    }

    scoped_planned_materialization & operator=(scoped_planned_materialization && other) noexcept {
        if (this != &other) {
            if (cache_) {
                cache_->end_planned_materialization();
            }
            cache_       = other.cache_;
            other.cache_ = nullptr;
        }
        return *this;
    }

  private:
    unified_cache * cache_ = nullptr;
};

// === Cache Mode ===
// Controls whether cache is shared globally or per-device

enum class unified_cache_mode {
    GLOBAL,      // Single cache on primary device (default for single-GPU)
    PER_DEVICE,  // Separate cache per device (better for multi-GPU)
    AUTO         // Auto-detect: per_device if multiple GPUs, global otherwise
};

// Get current cache mode: GGML_SYCL_UNIFIED_CACHE_MODE (read once per process) when it names one, else the value
// set_unified_cache_mode() set (AUTO by default).
unified_cache_mode get_unified_cache_mode();

// Set cache mode (call before first cache access). Has no effect while GGML_SYCL_UNIFIED_CACHE_MODE names a mode, or
// once the cache has locked the mode.
void set_unified_cache_mode(unified_cache_mode mode);

// Set the scheduler-filtered device count (call from ggml_sycl_init after device map filtering)
void set_scheduler_device_count(int count);

// Set the total physical GPU count before cache pre-initialization
// (call from ggml_sycl_init BEFORE get_unified_cache_for_device to avoid
// ggml_sycl_info() re-entry deadlock on the static init guard)
void set_total_gpu_count(int count);

// === Shared-Context Queue Pool ===
//
// On Level Zero, cross-device SYCL events (depends_on, USM transfers) REQUIRE
// matching ze_context_handle_t.  Device default queues (dpct::dev_mgr) each
// have their OWN context.
//
// PRIOR DESIGN (broken): shared device 0's context across all secondary queues.
// This created a multi-device Level Zero context, triggering DEVICE_LOST on
// compute-runtime 26.x (intel/compute-runtime#916, #921).
//
// CURRENT DESIGN: Each secondary queue uses its own single-device SYCL context.
// Cross-device data moves via host-staged memcpy (no shared USM).  Each context
// is isolated — no cross-device depends_on() or USM access.

sycl::queue * get_shared_context_queue(int device);
void          init_shared_context_queues(int total_gpus);

// === Global API ===

// Get unified cache for the device associated with the given queue
// In GLOBAL mode: returns same cache for all devices
// In PER_DEVICE mode: returns device-specific cache
unified_cache * get_unified_cache(sycl::queue & queue);

// Get unified cache for a specific device ID
// Useful when device ID is known but queue isn't available
unified_cache * get_unified_cache_for_device(int device_id);

// Lookup an already-created unified cache without constructing one.
// Use from destructors and shutdown paths where creating a new cache would
// re-enter allocator/static teardown.
unified_cache * get_existing_unified_cache_for_device(int device_id);

// Whether compute_multi_device_plan subtracts the arena's SCRATCH, ONEDNN and RUNTIME reservations from the budget of
// physical device `device_id`: the VRAM arena is enabled, the cache mode is not GLOBAL (one physical arena, which the
// planner never lends to every device), and the device's existing cache has an active arena. The planner and the plan
// dry run's caveat ask the same rule. Reads the existing cache and creates none.
bool multi_device_plan_subtracts_arena(int device_id);

// The MoE join queue for a CPU expert job whose scatter goes on `stream`, or nullptr to join on `stream`
// (llama.cpp-wfsl); see unified_cache::get_moe_join_queue() and moe_join_queue_after() for *after. It is used
// only while every host task of the process has been submitted on one cache's queue_, so that the latest one
// recorded covers them all. A join or host task on any other queue, or on a second cache's queue_, refuses it
// for the rest of the process. Creates no cache.
sycl::queue * unified_cache_moe_join_queue_for(sycl::queue & stream, sycl::event * after, bool * has_after);

// Records `e`, a host task just submitted on `q`, for the join queue's guard (llama.cpp-wfsl). Every host task
// the backend submits, other than the joins on the join queue, is recorded here.
void unified_cache_note_host_task(sycl::queue & q, const sycl::event & e);

// --- CPU expert job device signals (llama.cpp-qwn5); see cpu-job-signal.hpp ---
// Takes an entry of the ring of the cache whose queue_ is `stream`: *job is the half the job signals, *ref the half
// the pending scatter keeps. False, leaving both empty, when `stream` is not a cache's queue_ (logged once), the ring
// cannot be made, or it is full; the job is then joined by a host task. Never blocks on the device. Creates no cache.
bool unified_cache_cpu_job_signal_acquire(sycl::queue & stream, cpu_job_signal * job, cpu_job_signal_ref * ref);

// Makes a fresh sycl::event wrapping the entry's native event, for the flush's device commands to depend on, and
// records in `mark` the flush that waits on it: the first wrap of a flush sets mark's ring and serial, and a later
// one must name the same ring. On success *ref is consumed. A fresh wrapper per use is required: the SYCL runtime
// caches a completed status on an event, so a wrapper kept across a recycle would read complete for the next job.
// So the wrapper must never be stored past the flush that submits its commands. False leaves *ref unchanged, and the
// caller joins the job with a host task instead.
bool cpu_job_signal_wrap(cpu_job_signal_ref & ref, cpu_job_signal_mark & mark, sycl::event * out);

// Frees the entries the device waited on in flushes up to mark's serial, resetting their native events, drops the
// ring's gates up to mark's gate_serial, and clears `mark`. Call it only after the host has waited an event of mark's
// flush on the ring's stream: on that in-order stream it completes after every command that waited on those entries.
void cpu_job_signal_recycle(cpu_job_signal_mark & mark) noexcept;

// The flush makes the device wait on the job whose future is `gate` (cpu_job_gate_list): adds it to the gates of
// mark's ring and records its serial in mark.gate_serial. Only after a cpu_job_signal_wrap() set `mark`, for the job
// it wrapped; with an empty mark it keeps nothing. Never waits.
void cpu_job_signal_gate_push(cpu_job_signal_mark & mark, std::shared_future<void> gate);

// The gates of mark's ring, or null for a mark without one. The pointer shares the ring's ownership.
std::shared_ptr<cpu_job_gate_list> cpu_job_signal_gates(const cpu_job_signal_mark & mark);

// The gates of the ring of the cache whose queue_ is `stream`, or null when `stream` is not a cache's queue_ or that
// cache made no ring. Creates no ring and no cache, and holds no lock once it returns.
std::shared_ptr<cpu_job_gate_list> unified_cache_cpu_job_gates(sycl::queue & stream);

// Arms a CPU expert job's input marker on `stream` after `after` (llama.cpp-42zj), through the cache whose queue_ is
// `stream`; see unified_cache::arm_cpu_job_input_marker(). False, with *out unarmed and *why naming the reason, when
// `stream` is not a cache's queue_ or that cache refuses; the caller then waits `after` itself. Never waits. Creates
// no cache. On success only, `submitted` can receive the actual marker event for a dependent trace mark.
bool unified_cache_cpu_job_input_marker_arm(sycl::queue &                    stream,
                                            const std::vector<sycl::event> & after,
                                            cpu_job_input_marker *           out,
                                            cpu_job_input_marker_refusal *   why,
                                            std::optional<sycl::event> *     submitted = nullptr);

#if defined(GGML_SYCL_PRIVATE_TESTING)
// A ring on `q`'s context outside any cache, for the device test; null when the ring cannot be made.
std::shared_ptr<cpu_job_signal_ring> cpu_job_signal_ring_create_for_testing(sycl::queue & q);
bool                        cpu_job_signal_acquire_for_testing(const std::shared_ptr<cpu_job_signal_ring> & ring,
                                                               cpu_job_signal *                             job,
                                                               cpu_job_signal_ref *                         ref);
cpu_job_signal_book::counts cpu_job_signal_ring_counts_for_testing(const std::shared_ptr<cpu_job_signal_ring> & ring);
void                        cpu_job_signal_ring_shutdown_for_testing(const std::shared_ptr<cpu_job_signal_ring> & ring);

// Arms *out on `q` after `after` with `serial`, against `word`, a word the test made and keeps alive past every wait,
// through the device task the cache's arm submits. The cache, its lock and its word are not used. False when the
// submit throws.
bool cpu_job_input_marker_arm_for_testing(sycl::queue &                                      q,
                                          const std::shared_ptr<cpu_job_input_marker_word> & word,
                                          uint32_t                                           serial,
                                          const std::vector<sycl::event> &                   after,
                                          cpu_job_input_marker *                             out);
#endif

#if GGML_SYCL_DNNL
// oneDNN Graph SYCL allocator callbacks (llama.cpp-gwno). Free functions, not
// unified_cache members: dnnl_graph_sycl_interop_allocator_create() takes only
// two bare function pointers -- no user-data slot to carry a `this` -- so
// these resolve the owning unified_cache themselves (via the device oneDNN
// hands back) and forward to unified_cache::onednn_graph_scratch_alloc/free().
// Signatures match dnnl_graph_sycl_allocate_f / dnnl_graph_sycl_deallocate_f
// (oneapi/dnnl/dnnl_graph_sycl.h) exactly; declared with the raw signature
// here so this header does not need to include the dnnl Graph headers itself
// -- only common.hpp, where they are actually passed to
// dnnl::graph::sycl_interop::make_allocator(), needs those.
void * onednn_graph_sycl_malloc(size_t size, size_t alignment, const void * dev, const void * ctx);
void   onednn_graph_sycl_free(void * buf, const void * dev, const void * ctx, void * event);

// GGML_SYCL_ONEDNN_CACHE_ALLOCATOR opt-out (default enabled). Checked once and
// cached; see unified-cache.cpp for the env parse.
bool onednn_graph_allocator_enabled();
#endif

// Overload with device memory hints — avoids ggml_sycl_info() reentry
// deadlock when called from within ggml_sycl_init() static initialization.
unified_cache * get_unified_cache_for_device(int    device_id,
                                             size_t free_mem,
                                             size_t total_mem,
                                             size_t free_vram_at_init);

// S1 preload runs during model load and materializes unified-cache weight
// handles. Keep the default serialized: current Level Zero stacks can wedge
// waiting on later host-pinned H2D events when many CPU-reordered expert
// copies are outstanding. Wider windows remain a diagnostic opt-in.
static constexpr size_t GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_DEFAULT = 1;
static constexpr size_t GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MIN     = 1;
static constexpr size_t GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MAX     = 64;

inline size_t s1_preload_max_in_flight_limit() {
    size_t value = GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_DEFAULT;
    if (const char * env = std::getenv("GGML_SYCL_S1_MAX_IN_FLIGHT")) {
        value = static_cast<size_t>(std::atoi(env));
    }
    if (value < GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MIN) {
        value = GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MIN;
    }
    if (value > GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MAX) {
        value = GGML_SYCL_S1_PRELOAD_MAX_IN_FLIGHT_MAX;
    }
    return value;
}

// Set unified cache budget (call before first use)
// In PER_DEVICE mode, this sets budget per device
void set_unified_cache_budget(size_t bytes);
// Set unified cache budget as percentage of free VRAM (call before first use)
void set_unified_cache_budget_pct(int pct);
// Set unified host cache budget as percentage of total system RAM (call before first use)
void set_unified_cache_host_budget_pct(int pct);

// Classification of VRAM allocations for budget tracking and diagnostics
enum class alloc_hint : uint8_t {
    WEIGHT     = 0,  // Evictable model weights (managed by cache LRU)
    COMPUTE    = 1,  // Per-inference scratch (compute buffers, activation staging)
    EPHEMERAL  = 2,  // Per-graph temporaries (freed within graph_compute)
    PERSISTENT = 3,  // Context-lifetime buffers (persistent kernel state, DAG arrays)
    DEBUG      = 4,  // Debug/profiling allocations (env-gated, not production)
};

// runtime_category, alloc_role and host_zone_id live in host-zone-kinds.hpp, SYCL-free, so the host zone routing
// and its host-only tests share them (host-zone-plan.hpp).

// Unified runtime allocation API.
// Managed runtime allocations must flow through this API so budget accounting,
// placement policy, and pointer registry stay consistent.
enum class alloc_tier : uint8_t {
    DEVICE_VRAM  = 0,
    HOST_PINNED  = 1,
    // Not an allocation: the query result for a pointer the registry does not know (llama.cpp-5efe C2). Nobody may
    // allocate it; a file mapping is not this either, it has its own owner.
    UNREGISTERED = 2,
    // One PROT_NONE reservation with a model file's segments mapped over it, made by the cache and read by the CPU
    // only (llama.cpp-5efe C2). Not charged to the host ledger unless locked. Every census and test keys on names,
    // never on this value.
    FILE_MAPPED  = 3,
    // Host memory only the CPU reads: one anonymous mapping, MADV_HUGEPAGE, mlocked in full, never mapped into a
    // device (llama.cpp-th32 T1). Requested only through alloc_constraints::must_host_cpu; nothing falls into it and
    // nothing falls out of it. host_accessible() is true for it and device_mappable() is false.
    HOST_CPU     = 4,
};

// Where the planner puts a lazy table's rows (llama.cpp-th32 T1). Not an allocation tier: no byte is allocated "in"
// STORAGE, so an allocatable enum value would be a latent path to request it. A lazy_table carries this beside its
// body; cache_location::STORAGE and expert_resolve_tier::STORAGE report the same state and nothing allocates against
// them.
enum class lazy_residency : uint8_t {
    HOST,     // the rows are loaded, locked, into a HOST_CPU body
    STORAGE,  // the rows stay in the file and are read per ubatch
};

// Location-transparent descriptor for any managed allocation.
// Returned by query_location() — gives callers the current pointer, tier,
// layout, and arena zone without SYCL pointer-type queries at runtime.
// Immutable during inference (allocations do not migrate mid-token).
struct memory_location {
    void *           ptr        = nullptr;  // Current data pointer (device or host)
    alloc_tier       tier       = alloc_tier::UNREGISTERED;
    ggml_layout_mode layout     = GGML_LAYOUT_AOS;
    alloc_role       role       = alloc_role::OTHER;
    vram_zone_id     zone       = vram_zone_id::COUNT;  // COUNT = not in arena
    int              device     = -1;                   // Owning device (-1 = host)
    bool             from_arena = false;                // True if sub-allocated from VRAM arena

    explicit operator bool() const { return ptr != nullptr; }

    bool on_device() const { return tier == alloc_tier::DEVICE_VRAM; }

    bool host_accessible() const { return tier != alloc_tier::DEVICE_VRAM; }

    // May a device be handed this pointer? host_accessible() stays true for a file mapping and for a HOST_CPU
    // allocation because the CPU reads them; a device read of either is at best a slow driver-staged copy and at
    // worst a device loss. Every path that hands a host-accessible pointer to a device checks this instead.
    bool device_mappable() const { return tier == alloc_tier::DEVICE_VRAM || tier == alloc_tier::HOST_PINNED; }
};

// Query only registered allocations, preserving registry authority even when
// a driver pointer probe would report `unknown` for an arena suballocation.
// Returns false for external/unregistered pointers.
bool query_registered_location(const void * ptr, memory_location * out);

// Query current location of any pointer.  Uses alloc_registry for tier
// classification and arena zone ownership detection.  O(1) via binary search.
// Does NOT acquire SYCL runtime locks — safe to call at graph build time.
memory_location query_location(const void * ptr, int device_hint = -1);

// Query KV cache location for a specific layer.  Returns tier (DEVICE_VRAM
// or HOST_PINNED) based on kv_tier_manager placement decisions.
// O(1) lookup — safe at graph build time.
memory_location query_kv_location(int layer_id, int device);

enum class offload_buffer_role : uint8_t {
    STAGING_SRC0       = 0,
    STAGING_SRC1       = 1,
    STAGING_DST        = 2,
    RETAINED_SCRATCH   = 3,
    SET_TENSOR_STAGE   = 4,
    SET_TENSOR_REORDER = 5,
    OTHER              = 6,
};

// Caller-writable routing constraints. Deliberately cannot express physical
// cache/pool backing: such a field would let any caller mint the CACHE_BACKING
// ownership class, which shutdown exempts from destructive-teardown refusal.
// That provenance is minted privately (see allocation-provenance.hpp), so a
// public must_host_pinned + require_host_usm_base request is EXTERNAL_EXACT.
struct alloc_constraints {
    bool         must_device                = false;
    bool         must_host_pinned           = false;
    // HOST_CPU (llama.cpp-th32 T1): host memory only the CPU reads, locked. Selects the tier and nothing else: the
    // owner entry refuses it beside a routing constraint (must_device, must_host_pinned, prefer_same_tier_as_cohort,
    // use_pinned_pool, forbid_host_zone_growth, require_host_usm_base, a prefer_vram_zone), charges the host ledger
    // for it (th32 §4.2), and no tier falls into or out of it.
    bool         must_host_cpu              = false;
    bool         prefer_same_tier_as_cohort = false;
    bool         use_pinned_pool            = false;
    // Refuse dynamic host-zone growth for planner-bounded staging pools. A
    // miss should become back-pressure/reuse instead of expanding the pinned
    // host arena beyond the plan's reservation.
    bool         forbid_host_zone_growth    = false;
    // Require a standalone sycl::malloc_host allocation instead of a pinned-pool
    // slice.  Some Level Zero copy paths need the host pointer to be a
    // driver-visible USM allocation base, not an interior TLSF suballocation.
    bool         require_host_usm_base      = false;
    // The allocation's owner outlives every graph: it is released at model or cache teardown, never by the graph that
    // first asked for it. A host-zone request carrying it goes to the WEIGHT host zone, which no graph boundary checks
    // and host_zone_settle() never settles. It must carry neither role KV nor role EXPERT_STAGING (nor be a KV spill):
    // those choose the KV and SCRATCH zones before WEIGHT is considered, so select_zone() asserts against the
    // combination. The host STAGING and SCRATCH zones must be empty at every graph boundary, so one row that lives
    // for the process there makes every boundary check refuse (llama.cpp-nqbe). Role alone cannot say this: CONTROL
    // also names scoped host transients, which belong in STAGING so a leaked one is still caught at the boundary. Set
    // on such a transient, the flag would hide exactly that leak, so its setters are pinned
    // (tests/test-sycl-host-zone-boundary-owner-source.py).
    bool         persistent_owner           = false;
    // When arena is active and prefer_vram_zone != COUNT, unified_alloc routes
    // through that VRAM zone (zone_alloc) instead of raw device malloc.
    // unified_free then calls zone_free(vram_zone, ptr) for explicit TLSF reclaim.
    vram_zone_id prefer_vram_zone           = vram_zone_id::COUNT;
    // llama.cpp-ibj0 spec round 5 F13: paired with prefer_vram_zone. When
    // the preferred zone cannot satisfy the request, unified_alloc's
    // default behavior is to fall through to a raw sycl::malloc_device
    // OUTSIDE the arena -- fine for a caller with no fixed budget, but
    // silent VRAM overcommit for one whose sizing (and refusal arithmetic)
    // assumes the request stays inside the zone. Setting this makes that
    // fallthrough FAIL the allocation instead of spilling: the PP MoE
    // oneDNN scratch ring's reservations (unified-cache.cpp,
    // reserve_pp_moe_onednn_scratch()) set it, because a ring too big for
    // the RUNTIME zone "succeeding" by escaping into raw device memory
    // consumed the outside-arena headroom the oneMath gemm path needs and
    // crashed mid-prefill with UR_RESULT_ERROR_OUT_OF_RESOURCES instead of
    // refusing at context init.
    bool         forbid_vram_zone_spill     = false;
    // Miss classes of the zone chokepoint (unified_cache_zone_refusal). Both are
    // request parameters, never inferred from the calling function: the request
    // says whether its refusal has a declared next path in the caller.
    //   cascade_step        the request's next path is planned (a later step of
    //                       the same chain, or the caller's own fallback), so a
    //                       refusal is a counted cascade miss, not a plan bug.
    //   unconverted_ticket  a literal naming the ticket whose exact term still
    //                       owns this row's capacity; a refusal is an
    //                       interim-floor miss reported against that ticket.
    bool         cascade_step               = false;
    const char * unconverted_ticket         = nullptr;
    // llama.cpp-kpjw: a compute buffer (the scheduler's backend buffers) that the RUNTIME zone will not serve --
    // held back by the planned dense scratch's hold, or larger than the zone's free bytes -- is placed in the arena's
    // KV zone first, and falls to raw device memory outside the arena only when that has no room. Raw spill eats the
    // driver headroom the arena expects the card to keep outside itself; the KV zone is the in-arena home for the
    // request class (it was the caller's own fallback, reached only when the allocator refused outright). Set by
    // the buffer allocator alone; every other request class keeps the pre-existing spill path.
    bool         spill_to_kv_zone_before_raw = false;
    // llama.cpp-9gah: the planned bytes this request draws from the planned hold (the next-n rows' share). The hold
    // does not keep the request out of the room planned for it. 0 for every other request.
    size_t       draws_planned_hold_bytes    = 0;
};

// Construction-site label. Each type a site builds and hands to an allocator
// carries the file and line of that construction as default member
// initialisers, so the raw-exit trace and the chokepoint name the row that asked.
// The initialisers evaluate where the object is brace-initialised (`T x{}`, a
// designated initialiser, a helper's default arguments); a braceless `T x;`
// reports the class definition, so every such declaration is written `T x{}`.
// An allocator reads the site of the object it receives, never the nested
// `intent`'s, and a wrapper that builds one request type from another copies
// the site explicitly.
struct alloc_intent {
    alloc_role        role      = alloc_role::OTHER;
    runtime_category  category  = runtime_category::OTHER;
    const char *      cohort_id = nullptr;
    alloc_constraints constraints;
    const char *      site_file = __builtin_FILE();
    int               site_line = __builtin_LINE();
    // How long the owner keeps the allocation, and who that owner is (docs/design/sycl-mmap-host-tier.md §4.4
    // "Lifetimes"). select_zone() reads the lifetime (UNOWNED goes to WEIGHT), the graph-boundary check counts only
    // GRAPH rows, and each other lifetime is checked at its owner's boundary. Stamped on the registry row at
    // registration. Declared last so every positional initialiser of the fields above keeps its meaning.
    alloc_lifetime    lifetime  = alloc_lifetime::GRAPH;
    alloc_owner_ref   owner{};
};

// Why unified_alloc()'s host-pinned pool path handed out no pointer.
enum class host_zone_alloc_miss : uint8_t {
    NONE,                  // no miss on the pinned pool path (or the request never took it)
    ZONES_NOT_CONFIGURED,  // no zones yet, and the unzoned pinned pool had no room
    OVER_NO_GROWTH_BOUND,  // a request that may not grow the zone would fill it past host_zone_no_growth_bound()
    NO_CONTIGUOUS_BLOCK,   // within that bound, but no chunk of the zone has the room, and the request may not grow it
    GROWTH_FAILED,         // no chunk had the room, and growing the zone for it failed
};

// Stable, distinct, never-null name for logs.
const char * host_zone_alloc_miss_name(host_zone_alloc_miss miss) noexcept;

// How full a request that may not grow its host zone (alloc_constraints::forbid_host_zone_growth) may bring the zone,
// given the zone's planned reservation and its current capacity; 0 means no bound. The reservation is the planner's
// room for the tenants it sized. That holds for STAGING, SCRATCH and KV, so their bound is the reservation even after
// a growth-allowed request grew them. WEIGHT also holds tenants no plan sizes, the host weights the model load places
// through the SYCL host buffer type, and the load grows the zone for them by design; its used bytes then exceed the
// reservation while the zone has room, so its bound is its capacity, and the request still never grows it.
size_t host_zone_no_growth_bound(host_zone_id zone, size_t reserved, size_t capacity) noexcept;

// The MMID workspace refusal that names the host-zone condition the host pool's allocation missed on;
// HOST_POOL_ALLOCATION_FAILED for a miss with no condition.
moe_mmid_materialize_refusal moe_mmid_host_pool_refusal(host_zone_alloc_miss miss) noexcept;

struct alloc_request {
    sycl::queue *          queue                = nullptr;
    int                    device               = -1;
    size_t                 size                 = 0;
    size_t                 alignment            = 0;      // 0 = allocator default; otherwise power-of-two
    bool                   suppress_failure_log = false;  // Caller handles nullptr locally (e.g. back-pressure/reuse).
    alloc_intent           intent;
    // Optional: where unified_alloc() writes why its host-pinned pool path handed out no pointer (NONE otherwise),
    // for a caller that names the condition in its own refusal.
    host_zone_alloc_miss * host_zone_miss = nullptr;
    const char *           site_file      = __builtin_FILE();
    int                    site_line      = __builtin_LINE();
    // The host ledger's charge entry (th32 §4.2): only a HOST_CPU request charges. may_yield stays false everywhere
    // but the loader-thread sites that hold no lock; load_txn_id is that load's transaction, which a yield skips.
    bool                   may_yield      = false;
    uint64_t               load_txn_id    = 0;
    // Names the request on its zone's use line when the cohort does not say who asked. Read by nothing else.
    const char *           zone_purpose   = nullptr;
};

// Copyable, non-owning exact allocation identity and geometry. Registry rows,
// lookup results and diagnostics use this type; copying it never transfers or
// duplicates release responsibility.
struct alloc_metadata {
    void * ptr    = nullptr;
    size_t size   = 0;
    int    device = -1;
    union {
        alloc_tier kind = alloc_tier::DEVICE_VRAM;
        alloc_tier tier; // compatibility spelling while callers migrate
    };
    alloc_role       role     = alloc_role::OTHER;
    runtime_category category = runtime_category::OTHER;
    union {
        uint64_t id = 0;
        uint64_t alloc_id; // compatibility spelling
    };
    union {
        uint64_t generation = 0;
        uint64_t arena_generation; // compatibility spelling
    };
    union {
        vram_zone_id zone = vram_zone_id::COUNT;
        vram_zone_id vram_zone; // compatibility spelling
    };
    union {
        size_t offset = 0;
        size_t arena_offset; // compatibility spelling
    };
    union {
        size_t extent = 0;
        size_t arena_extent; // compatibility spelling
    };

    uint64_t     epoch_id     = 0;
    bool         zone_managed = false;
    bool         cache_backing = false;  // Lifecycle annotation; not part of the exact release key.
    host_zone_id host_zone    = host_zone_id::COUNT;
    // The request's alloc_intent::lifetime and owner, stamped at registration: lifecycle annotations, not part of
    // the exact release key.
    alloc_lifetime  lifetime      = alloc_lifetime::GRAPH;
    alloc_owner_ref owner{};

    struct exact_key {
        void *           ptr;
        int              device;
        alloc_tier       kind;
        alloc_role       role;
        runtime_category category;
        uint64_t         id;
        uint64_t         generation;
        vram_zone_id     zone;
        size_t           offset;
        size_t           extent;
        size_t           size;
        host_zone_id     host_zone;

        friend bool operator==(const exact_key & lhs, const exact_key & rhs) noexcept {
            return std::tie(lhs.ptr, lhs.device, lhs.kind, lhs.role, lhs.category, lhs.id, lhs.generation, lhs.zone,
                            lhs.offset, lhs.extent, lhs.size, lhs.host_zone) ==
                   std::tie(rhs.ptr, rhs.device, rhs.kind, rhs.role, rhs.category, rhs.id, rhs.generation, rhs.zone,
                            rhs.offset, rhs.extent, rhs.size, rhs.host_zone);
        }
    };

    // Canonical exact allocation identity and geometry. epoch_id,
    // zone_managed and cache_backing are lifecycle/routing annotations, not
    // release-key fields.
    exact_key key() const noexcept {
        return { ptr, device, kind, role, category, id, generation, zone, offset, extent, size, host_zone };
    }

    friend bool operator==(const alloc_metadata & lhs, const alloc_metadata & rhs) { return lhs.key() == rhs.key(); }
    friend bool operator!=(const alloc_metadata & lhs, const alloc_metadata & rhs) { return !(lhs == rhs); }
};

static_assert(std::is_copy_constructible<alloc_metadata>::value, "allocation metadata must be copyable");
static_assert(std::is_copy_assignable<alloc_metadata>::value, "allocation metadata must be copy assignable");

enum class release_attempt_status : uint8_t {
    RELEASED = 0,
    RETAINED,
    RETRY_SCHEDULED,
    INVALID,
};

struct release_attempt {
    release_attempt_status status = release_attempt_status::INVALID;

    bool released() const noexcept { return status == release_attempt_status::RELEASED; }
    bool retry_scheduled() const noexcept { return status == release_attempt_status::RETRY_SCHEDULED; }
};

class allocation_release_coordinator;

// Physical relationship between an intrusive owner and cache storage. This is
// fixed before coordinator admission; shutdown must never infer it later from
// pointer containment after caches may already have changed.
enum class allocation_control_class : uint8_t {
    CACHE_BACKING = 0,
    CACHE_SUBALLOCATION,
    EXTERNAL_EXACT,
};

// Preallocated, intrusive allocation ownership state. The control is created
// before physical allocation, then becomes the sole source of published
// metadata. Its retry link is embedded so a refused final release can be
// queued without allocating memory.
class alloc_owner_control final {
  public:
    const alloc_metadata & metadata() const noexcept { return metadata_; }
    allocation_control_class ownership_class() const noexcept { return ownership_class_; }
    uint32_t use_count() const noexcept { return refs_.load(std::memory_order_acquire); }
    // Minted once per control from a process-wide counter: never 0, never
    // reused, so it cannot name a later control at a recycled address.
    uint64_t                 control_id() const noexcept { return control_id_; }

    // The context-tenant cohort this allocation was tagged with by the carve
    // (null: not a tenant).  Set once, by alloc_owner::set_tenant_cohort, which
    // aborts on a second set; written before the owner is shared and read
    // thereafter.
    const char * tenant_cohort() const noexcept { return tenant_cohort_.load(std::memory_order_acquire); }

  private:
    friend class alloc_owner;
    friend class shared_alloc_owner;
    friend class allocation_release_coordinator;
    friend struct allocation_owner_internal_access;

    explicit alloc_owner_control(std::shared_ptr<allocation_release_coordinator> coordinator,
                                 allocation_control_class ownership_class) noexcept;
    ~alloc_owner_control() = default;

    void retain() noexcept;
    release_attempt release_ref() noexcept;
    bool publish(const alloc_metadata & metadata) noexcept;
    void abandon() noexcept;

    std::atomic<uint32_t> refs_{ 1 };
    std::atomic<const char *>                       tenant_cohort_{ nullptr };
    uint64_t control_id_ = 0;
    alloc_metadata metadata_{};
    allocation_control_class ownership_class_ = allocation_control_class::EXTERNAL_EXACT;
    std::shared_ptr<allocation_release_coordinator> coordinator_;
    alloc_owner_control * retry_next_ = nullptr;
    bool published_ = false;
};

#if defined(GGML_SYCL_PRIVATE_TESTING)
using allocation_release_test_backend = release_attempt (*)(const alloc_metadata &, void *) noexcept;
#endif

struct allocation_control_snapshot {
    alloc_metadata metadata{};
    allocation_control_class ownership_class = allocation_control_class::EXTERNAL_EXACT;
    uint32_t       refs  = 0;
    bool           retry = false;
};

class allocation_release_coordinator : public std::enable_shared_from_this<allocation_release_coordinator> {
  public:
    explicit allocation_release_coordinator(int device) noexcept : device_(device) {}
#if defined(GGML_SYCL_PRIVATE_TESTING)
    allocation_release_coordinator(int device, allocation_release_test_backend backend, void * context) noexcept :
        device_(device), test_backend_(backend), test_backend_context_(context) {}
#endif

    int device() const noexcept { return device_; }
    size_t live_controls() const noexcept { return live_controls_.load(std::memory_order_acquire); }
    size_t retry_count() const noexcept { return retry_count_.load(std::memory_order_acquire); }
    bool can_detach() const noexcept;
    bool accepting() const noexcept;
    size_t process_retries() noexcept;
    // Internal lifecycle diagnostics. The snapshot is observational: it never
    // changes ownership or waives a live control.
    std::vector<allocation_control_snapshot> snapshot_controls() const;
    // Internal lifecycle gate used by detach/shutdown and private fixtures.
    void close() noexcept;

  private:
    friend class alloc_owner_control;
    friend struct allocation_owner_internal_access;
    release_attempt retire(alloc_owner_control * control) noexcept;
    release_attempt release_physical(alloc_owner_control * control) noexcept;
    bool publish_control(alloc_owner_control * control, const alloc_metadata & metadata) noexcept;
    void unregister_control(alloc_owner_control * control) noexcept;
    void abandon_control(alloc_owner_control * control) noexcept;

    enum class admission_state : uint8_t { OPEN = 0, CLOSING };
    int device_ = -1;
    mutable std::mutex admission_mutex_;
    admission_state admission_state_ = admission_state::OPEN;
    std::vector<alloc_owner_control *> controls_;
    mutable std::mutex retry_mutex_;
    alloc_owner_control * retry_head_ = nullptr;
    std::atomic<size_t> live_controls_{ 0 };
    std::atomic<size_t> retry_count_{ 0 };
#if defined(GGML_SYCL_PRIVATE_TESTING)
    allocation_release_test_backend test_backend_ = nullptr;
    void * test_backend_context_ = nullptr;
#endif
};

static_assert(!std::is_copy_constructible<alloc_owner>::value, "alloc_owner must be move-only");
static_assert(!std::is_copy_assignable<alloc_owner>::value, "alloc_owner must be move-only");
static_assert(std::is_nothrow_move_constructible<alloc_owner>::value, "alloc_owner moves must not throw");
static_assert(std::is_copy_constructible<shared_alloc_owner>::value, "shared_alloc_owner must be copyable");

// Temporary copyable legacy owner token. Metadata is composed privately, so a
// lookup result cannot be converted into (or used to construct) an owner. The
// public aliases are const observation-only compatibility views.
class alloc_handle final {
  public:
    alloc_handle() noexcept :
        ptr(metadata_.ptr), size(metadata_.size), device(metadata_.device), kind(metadata_.kind), tier(metadata_.tier),
        role(metadata_.role), category(metadata_.category), id(metadata_.id), alloc_id(metadata_.alloc_id),
        generation(metadata_.generation), arena_generation(metadata_.arena_generation), zone(metadata_.zone),
        vram_zone(metadata_.vram_zone), offset(metadata_.offset), arena_offset(metadata_.arena_offset),
        extent(metadata_.extent), arena_extent(metadata_.arena_extent), epoch_id(metadata_.epoch_id),
        zone_managed(metadata_.zone_managed), host_zone(metadata_.host_zone) {}
    alloc_handle(const alloc_handle & other) : alloc_handle() {
        metadata_ = other.metadata_;
        all_segments_ = other.all_segments_;
    }
    alloc_handle(alloc_handle && other) noexcept : alloc_handle() {
        metadata_ = other.metadata_;
        all_segments_ = std::move(other.all_segments_);
        other.metadata_ = {};
    }
    alloc_handle & operator=(const alloc_handle & other) {
        if (this != &other) {
            metadata_ = other.metadata_;
            all_segments_ = other.all_segments_;
        }
        return *this;
    }
    alloc_handle & operator=(alloc_handle && other) noexcept {
        if (this != &other) {
            metadata_ = other.metadata_;
            all_segments_ = std::move(other.all_segments_);
            other.metadata_ = {};
        }
        return *this;
    }

    void * const & ptr;
    const size_t & size;
    const int & device;
    const alloc_tier & kind;
    const alloc_tier & tier;
    const alloc_role & role;
    const runtime_category & category;
    const uint64_t & id;
    const uint64_t & alloc_id;
    const uint64_t & generation;
    const uint64_t & arena_generation;
    const vram_zone_id & zone;
    const vram_zone_id & vram_zone;
    const size_t & offset;
    const size_t & arena_offset;
    const size_t & extent;
    const size_t & arena_extent;
    const uint64_t & epoch_id;
    const bool & zone_managed;
    const host_zone_id & host_zone;

    const alloc_metadata & metadata() const noexcept { return metadata_; }
    const std::vector<buffer_segment> & segments() const noexcept { return all_segments_; }

    // Returns a DIRECT mem_handle view over this allocation. The view is
    // non-owning; the alloc_handle owner remains responsible for unified_free().
    mem_handle as_mem_handle() const;

  private:
    friend struct allocation_owner_internal_access;
    alloc_metadata metadata_{};
    std::vector<buffer_segment> all_segments_;
};

static_assert(!std::is_base_of<alloc_metadata, alloc_handle>::value, "alloc_handle must use composition");
static_assert(!std::is_constructible<alloc_handle, alloc_metadata>::value,
              "metadata must never mint an allocation owner");
static_assert(!std::is_convertible<alloc_handle *, alloc_metadata *>::value,
              "owner pointers must not convert to metadata pointers");

struct offload_buffer_request {
    sycl::queue *       queue     = nullptr;
    int                 device    = -1;
    size_t              size      = 0;
    size_t              alignment = 64;
    offload_buffer_role role      = offload_buffer_role::OTHER;
    alloc_intent        intent{};
    const char *        site_file = __builtin_FILE();
    int                 site_line = __builtin_LINE();
};

struct offload_buffer_lease {
    alloc_handle handle{};
    uint64_t     lease_id = 0;
    bool         valid    = false;
};

enum class registered_release_status : uint8_t {
    RELEASED = 0,
    BUSY,
    NOT_FOUND,
    KEY_MISMATCH,
    OWNERSHIP_MISMATCH,
    LEASE_REFUSED,
};

enum class registered_release_mode : uint8_t {
    LEGACY = 0,
    INTRUSIVE,
};

enum class allocation_error : uint8_t {
    NONE = 0,
    INVALID_REQUEST,
    CONTROL_ALLOCATION_FAILED,
    PHYSICAL_ALLOCATION_FAILED,
    METADATA_PUBLICATION_FAILED,
    LEGACY_OWNERSHIP_MISMATCH,
    RELEASE_RETAINED,
};

struct allocation_result {
    alloc_owner      owner{};
    allocation_error error = allocation_error::INVALID_REQUEST;

    explicit operator bool() const noexcept { return error == allocation_error::NONE && static_cast<bool>(owner); }
};

// Whether the registry still holds the exact row `metadata` names (found by ptr, compared by key()): GONE when no row
// has that pointer or the row there is another allocation, else the row's own state. It takes g_runtime_alloc_mutex
// alone and writes nothing. The pinned pool's released-chunk carrier and its stranded reconcile read it to move the
// footprint only when the memory is gone (docs/design/sycl-mmap-host-tier.md §4.4, §M92, §M97).
enum allocation_registered_state {
    ALLOCATION_REGISTERED_GONE,
    ALLOCATION_REGISTERED_LIVE,
    ALLOCATION_REGISTERED_RELEASING,
};

allocation_registered_state unified_allocation_registered_exact(const alloc_metadata & metadata) noexcept;

#if defined(GGML_SYCL_PRIVATE_TESTING)
struct allocation_owner_test_fixture {
    allocation_result result{};
    std::shared_ptr<allocation_release_coordinator> coordinator;
};

// Host-only deterministic factory. It mints the same private intrusive control
// used by unified_allocate_owner while replacing physical release with an
// injected backend. Failure injection happens after coordinator creation so
// live-control accounting can be checked without a SYCL device.
allocation_owner_test_fixture allocation_owner_test_create(
    const alloc_metadata & metadata,
    allocation_release_test_backend backend,
    void * context,
    allocation_error injected_failure = allocation_error::NONE) noexcept;
allocation_result allocation_owner_test_create_on_coordinator(
    const alloc_metadata & metadata,
    const std::shared_ptr<allocation_release_coordinator> & coordinator) noexcept;

// Fail only the next N alloc_owner_control allocations. Unlike overriding the
// process-wide operator new, this scoped seam is deterministic under TSAN and
// cannot perturb the runtime, standard library, or unrelated test threads.
void allocation_owner_test_fail_next_control_allocations(uint32_t count) noexcept;
void allocation_owner_test_pause_control_publication(bool pause) noexcept;
bool allocation_owner_test_control_publication_reached() noexcept;

// Deterministic host-only seams for the coordinator admission and registry
// ownership protocols. They perform no physical allocation or release.
std::shared_ptr<allocation_release_coordinator> allocation_coordinator_test_lookup(int device);
void allocation_coordinator_test_close_all() noexcept;
void allocation_coordinator_test_close(
    const std::shared_ptr<allocation_release_coordinator> & coordinator) noexcept;
size_t allocation_coordinator_test_count() noexcept;
bool allocation_coordinator_test_try_register(
    const std::shared_ptr<allocation_release_coordinator> & coordinator) noexcept;
bool allocation_registry_test_publish(const alloc_metadata & metadata, bool intrusive) noexcept;
allocation_result allocation_registry_test_promote(
    const alloc_metadata & metadata,
    const std::shared_ptr<allocation_release_coordinator> & coordinator) noexcept;
bool allocation_registry_test_contains(void * ptr) noexcept;
// llama.cpp-ii25: the registry's containment index holds exactly the rows that qualify, with their geometry
// (runtime_registry_index_consistent_locked()). O(n).
bool allocation_registry_test_index_consistent() noexcept;
// llama.cpp-ii25: replace-or-insert a host-only LIVE device-VRAM row (what the adopt_raw_* paths do); true when published.
bool allocation_registry_test_assign_raw(void * ptr, int device, size_t bytes) noexcept;
// llama.cpp-rriv: what host_zone_settle() / zone_settle() ask of the registry, without a device or an arena.
//   publish_host / assign_host: a host-pinned row of `bytes` in `zone` (LIVE or RELEASING / replace-or-insert).
//   publish_irregular: a row whose KEY is not the base the index holds it at (`handle_ptr` differs from `key`, may be
//   null, and `bytes` may be 0); true when published.
//   host_zone_rows / host_zone_live: the per-host-zone live-row counter, and the question host_zone_settle() asks.
//   span_live: "does any row's key fall in [lo, hi)", the question zone_settle() asks; span_irregular_rows: how many rows
//   make it fall back to scanning the registry.
//   rows_scanned: registry rows those questions have visited since the last reset (0 on every clean, regular path).
bool   allocation_registry_test_publish_host(void *       ptr,
                                             int          device,
                                             size_t       bytes,
                                             host_zone_id zone,
                                             bool         releasing) noexcept;
bool   allocation_registry_test_assign_host(void * ptr, int device, size_t bytes, host_zone_id zone) noexcept;
bool   allocation_registry_test_publish_irregular(void * key, void * handle_ptr, size_t bytes) noexcept;
size_t allocation_registry_test_host_zone_rows(host_zone_id zone) noexcept;
bool   allocation_registry_test_host_zone_live(host_zone_id zone) noexcept;
bool   allocation_registry_test_span_live(uintptr_t lo, uintptr_t hi) noexcept;
size_t allocation_registry_test_span_irregular_rows() noexcept;
size_t allocation_registry_test_rows_scanned() noexcept;
void   allocation_registry_test_reset_rows_scanned() noexcept;

// llama.cpp-nqbe: what `refusals` successive refusals of one host zone report, from a fresh count, through the helper
// host_zone_settle() takes each refusal's report from: how many name their rows, print the WARN and enumerate the
// registry, and the zone's count after them.
struct host_zone_refusal_census {
    size_t refusals_named    = 0;
    size_t refusals_warning  = 0;
    size_t refusals_scanning = 0;
    int    count             = 0;
};

host_zone_refusal_census allocation_registry_test_host_zone_refusals(int refusals, bool audit_active) noexcept;

// llama.cpp-ii25: rewrite a registered row's size behind the index's back (the next lookup inside that range must abort).
bool allocation_registry_test_corrupt_row_size(void * ptr, size_t bytes) noexcept;
bool allocation_registry_test_cleanup_pending(void * ptr) noexcept;
size_t allocation_registry_test_size() noexcept;
bool allocation_registry_test_acquire_exact_lease(const alloc_metadata & metadata) noexcept;
bool allocation_registry_test_release_exact_lease(const alloc_metadata & metadata) noexcept;
// Hold a registered row's physical release (§M88 (1)): set its test_no_physical_release and take one exact test lease,
// so its release is refused and the row returns to LIVE with a retry scheduled. unhold drops that lease and clears the
// flag. Each is true when the row of `metadata` was found with the matching key.
bool                      allocation_registry_test_hold_physical_release(const alloc_metadata & metadata) noexcept;
bool                      allocation_registry_test_unhold_physical_release(const alloc_metadata & metadata) noexcept;
size_t allocation_registry_test_process_promotion_retries(int device) noexcept;
// What the cache teardown asks before it dismantles: is any registry row on `device` (any device when negative) still
// waiting for its promotion cleanup.
bool                      allocation_registry_test_has_promotion_cleanup_pending(int device) noexcept;
// The `nth` insert into the promotion-cleanup row set from now (1 = the next) throws std::bad_alloc, as an allocation
// failure would; 0 disarms. A failed insert from a pending-flag write leaves the flag set and the set incomplete; one
// from the rebuild leaves the set incomplete for the next question to retry.
void                      allocation_registry_test_fail_promotion_index_insert_at(size_t nth) noexcept;
bool                      allocation_registry_test_promotion_index_incomplete() noexcept;
registered_release_status allocation_registry_test_release_exact(
    const alloc_metadata & metadata, registered_release_mode mode) noexcept;
registered_release_status allocation_registry_test_claim(const alloc_metadata & metadata, bool intrusive) noexcept;
void allocation_registry_test_pause_claim(bool pause) noexcept;
bool allocation_registry_test_claim_reached() noexcept;
// Claim `ptr` for a new registry row: true when no row is there or the row is a stale RELEASING one
// (erased); false for a LIVE row (llama.cpp-93tw).
bool                      allocation_registry_test_claim_ptr(void * ptr) noexcept;
void allocation_registry_test_erase(void * ptr) noexcept;
// llama.cpp-kpjw: a host-only registry row for the hold-fit ledger tests (tests/test-hold-ledger.cpp): a raw
// device-VRAM row of `bytes` on `device`, LIVE or RELEASING, optionally flagged as a scheduler compute buffer or as an
// arena sub-allocation. No physical allocation, no physical release. False if `ptr` already has a row.
bool                      allocation_registry_test_publish_raw(void * ptr,
                                                               int    device,
                                                               size_t bytes,
                                                               bool   scheduler_compute,
                                                               bool   from_arena,
                                                               bool   releasing) noexcept;
#endif

// ---- the process-global host ledger (th32 §4.2, §11 T2) ----
//
// One budget for the host bytes th32's own consumers hold: every HOST_CPU allocation charges it at the top of
// unified_allocate_owner, before any allocator lock, and the free credits it. Three lock-free atomics hold it (the
// committed bytes, the stored budget and the yieldable bytes), so a charge or a credit is legal at any lock depth and
// the ledger has no mutex. Only a yield needs a caller that holds no lock (may_yield below).
//
// The budget is stored once per load transaction, by the first host_budget_pass_scope of that transaction, and every
// later reader loads the stored value, so the early plan, the late plan and every device's plan read one number. It
// starts at 0: before the first store the ledger API refuses every charge by name, which fails closed. Phase (a) of
// th32 T2 charges with warn_only at its one charge site, the owner entry, so there a charge before the first store
// logs its would-refuse WARN and is made.

// The budget's inputs, read into a local before any lock is taken (th32 §4.2). The pinned share looks each cache up by
// device index, holding the cache lock shared for each lookup alone, and reads each pool under that pool's own mutex
// with no other lock held.
struct host_budget_sample {
    detail::host_reserve_parse_result reserve{};              // GGML_SYCL_HOST_RESERVE_MB through its strict parser
    size_t                            total_bytes     = 0;    // the host's RAM; 0 when detection failed
    size_t                            available_bytes = 0;    // MemAvailable; 0 when the read failed
    int                               budget_pct      = 100;  // the host-budget percentage, clamped to 1..100 when used
    size_t                            pinned_bytes    = 0;    // the sum of pinned_pool_committed() over the caches
};

// Reads the inputs. Takes no allocator lock and creates no cache: the pinned share is summed over the caches that
// exist. It runs before any lock is taken, and the lock witness aborts it when one is held other than the replan token.
host_budget_sample host_ledger_sample();

// The budget for `sample` with `committed` bytes already charged: host_budget_compute (host-budget.hpp, design 5efe
// §4.5). Saturating: a pinned share above the percentage cap, or an available reading at or below
// host_headroom(total), the refusal host-headroom-exhausted, gives a budget at or below `committed`, which refuses
// the next charge by name. An accepted GGML_SYCL_HOST_RESERVE_MB caps the budget and never raises it. `result`, when
// given, receives the whole result: its override_binds is whether the override is the budget, its status and headroom
// whether the budget is the headroom refusal.
size_t host_ledger_compute_budget(const host_budget_sample & sample,
                                  size_t                     committed,
                                  host_budget_result *       result = nullptr);

// Computes against the live committed bytes and stores the result, and beside it the sample's MemAvailable, MemTotal,
// pinned share (host_ledger_room() takes off the pinned growth since it) and the headroom the budget left, whether that
// budget is the refusal host-headroom-exhausted (design 5efe §4.5), and whether GGML_SYCL_HOST_RESERVE_MB's override
// set it. The one writer of the stored budget besides the test setter, which clears the refusal flag and leaves the
// sample's figures and the override flag as they were; it counts its stores, the setter does not.
size_t host_ledger_store_budget(const host_budget_sample & sample);

size_t host_ledger_budget();           // one atomic load of the stored budget
size_t host_ledger_mem_available();    // one atomic load of the stored budget's sample MemAvailable (0: none stored)
size_t host_ledger_committed();        // one atomic load of the committed bytes
size_t host_ledger_yieldable_bytes();  // one atomic load of the yieldable bytes

// The room a HOST_CPU charge that does not yield has now: the stored budget less the committed bytes, less the growth
// of the pinned share since the budget's sample, each step saturating at 0 (0 before the first store). The pinned
// pools charge no ledger bytes and the budget took off only the share its sample read, so a zone committed later (the
// plan's host zones) would otherwise count as room; a share below the sample's raises nothing. It charges, reserves
// and stores nothing. It reads the pinned share, which takes the cache lock and each pool's mutex as
// host_ledger_sample() does, so call it with no lock held but the replan token: the lock witness aborts it when another
// is held (the transaction reads it before its inventory lock). The yieldable bytes are not room, since such a charge
// never yields. The runtime-context transaction plans the demoted KV (SYCL_KV_Host, a may_yield = false HOST_CPU
// charge) against it before any KV buffer is allocated (Inkling Task 31b).
size_t host_ledger_room();

// One atomic load: whether the stored budget is GGML_SYCL_HOST_RESERVE_MB's override (false: computed, or none stored).
bool host_ledger_budget_overridden();

// One atomic load each, of the stored budget's sample (design 5efe §4.5): whether that budget is the refusal
// host-headroom-exhausted, its MemTotal, and the headroom it compared (false and 0: none stored).
bool   host_ledger_headroom_exhausted();
size_t host_ledger_mem_total();
size_t host_ledger_headroom();

// One atomic load each, of the stored budget's two limits no MemAvailable raises it past (host_budget_result::share,
// ::cap): the share term (k_host_budget_uncapped: none stored, MemTotal unknown, or a seeded budget) and
// GGML_SYCL_HOST_RESERVE_MB's cap (k_host_budget_uncapped: none stored, no override, or a seeded budget).
size_t host_ledger_budget_share();
size_t host_ledger_budget_cap();

// A cache's yieldable chunk appears (add) or goes (sub). One call is one chunk: a yield makes at most one round per
// chunk counted at its first shortfall.
void host_ledger_yieldable_add(size_t bytes);
void host_ledger_yieldable_sub(size_t bytes);

struct host_ledger_charge_request {
    size_t   bytes       = 0;
    // True only at a loader-thread site that holds no lock (th32 §4.2: the ring ensure and the HOST body load). A
    // shortfall with false refuses at once, whatever the yielders hold.
    bool     may_yield   = false;
    // The caller's load transaction: a yielder never gives back a chunk of the same nonzero id. 0 is no transaction.
    uint64_t load_txn_id = 0;
    // Phase (a) of th32 T2: a refusal is logged as a would-refuse WARN carrying each term, and the bytes are charged
    // anyway, saturating.
    bool     warn_only   = false;
};

struct host_ledger_charge_result {
    bool     charged         = false;  // the ask is in the committed bytes
    bool     over_budget     = false;  // charged by warn_only past a refusal
    size_t   ask             = 0;
    size_t   committed       = 0;      // the committed bytes the last attempt saw
    size_t   budget          = 0;      // the stored budget the call loaded
    size_t   deficit         = 0;      // the bytes the last attempt was short; 0 when it fit
    size_t   yieldable_bytes = 0;
    uint32_t retries         = 0;      // yield rounds made
};

// A CAS loop on the committed bytes against one load of the budget: it adds the ask only when committed <= budget
// and ask <= budget - committed, the form that cannot overflow. On a shortfall it yields when the request allows it
// and no yield is running on this thread, and otherwise refuses, logging host-budget-exceeded with each term.
host_ledger_charge_result host_ledger_try_charge(const host_ledger_charge_request & req);

// An atomic subtract, saturating at 0. A credit above the committed bytes is a [HOST-PLAN-BUG].
void host_ledger_credit(size_t bytes);

// The yielder interface (th32 §4.2): a cache registers one callback, which frees up to `deficit` bytes of its
// yieldable chunks, skips the chunks of `load_txn_id` when it is nonzero, credits the ledger for each free, and
// returns the bytes it freed. A charge the callback makes never yields. It does not throw: a yield runs inside a
// charge, which has no failure path for an exception to take. A using alias, not a typedef: the static-storage audit's
// declaration parser rejects a function-pointer typedef that carries noexcept.
using host_ledger_yield_fn = size_t (*)(void * ctx, size_t deficit, uint64_t load_txn_id) noexcept;

// Returns the slot, or -1 after logging host-yielder-slots-exhausted when every slot is taken; that cache then runs
// unregistered, with no yieldable bytes.
int  host_ledger_register_yielder(host_ledger_yield_fn fn, void * ctx);
// The only unregister, from the cache's destructor: stores null, then waits until no yield that loaded the callback is
// still running. The caller holds no cache, shard or registry lock, since a running callback may wait on one.
void host_ledger_unregister_yielder(int slot);
#if defined(GGML_SYCL_PRIVATE_TESTING)
// The yielder slots claimed now, so a test can watch a cache register and, at its last reference, unregister.
int host_ledger_yielder_slots_claimed_for_testing();

// One yield round over the registered yielders with `deficit` asked, as a charge runs it (th32 §3.3's yield entry).
size_t host_ledger_test_yield_round(size_t deficit, uint64_t load_txn_id);
#endif

// Foundation owner path. The intrusive control is allocated before any physical
// allocation. The legacy alloc_handle adapter remains inside the allocator;
// broad caller migration is intentionally deferred.
allocation_result unified_allocate_owner(const alloc_request & req) noexcept;

// The owner-first front door of the FILE_MAPPED tier (llama.cpp-5efe C2). One owner and one registry record per
// reservation: ptr = the reservation's base, size = its length; the segments are not separate records. The owner
// class is EXTERNAL_EXACT: exact, independently released, never a slice of cache backing. The intrusive control is
// minted before anything is mapped, and the last reference unmaps the whole reservation in one munmap.
struct file_mapping_request {
    int                         device    = -1;  // the owning device's cache; the mapping is read by the CPU only
    int                         fd        = -1;  // the loader's open file: the owner dups it, the caller keeps its own
    uint64_t                    file_size = 0;   // the size the loader recorded (register_file_identity)
    file_map_range              reservation;     // the file range the reservation stands for
    std::vector<file_map_range> segments;        // page aligned, inside the reservation, not overlapping
    alloc_role                  role      = alloc_role::WEIGHT;
    const char *                cohort_id = nullptr;
};

allocation_result unified_allocate_file_mapping(const file_mapping_request & req) noexcept;

// The host-ledger charge the live HOST_CPU registry row of `meta`'s exact allocation holds: host_cpu_mapped_size of its
// request, the ledger's figure and never the handle's requested size. 0 when no live row has that exact key or the row
// is not HOST_CPU. A lazy table's activation check sums it over the table's records (th32 §10).
size_t unified_alloc_host_cpu_charged_bytes(const alloc_metadata & meta);

#if defined(GGML_SYCL_PRIVATE_TESTING)
// The registry's host-pinned and file-mapped byte sums: the figures unified_alloc_validate_registry compares with the
// host ledger and reports beside it. A file mapping is in the second and never in the first.
void unified_alloc_registry_sums_for_test(size_t * host, size_t * file_mapped) noexcept;

// The registry's HOST_CPU byte sum (llama.cpp-th32 T1b): the requested bytes of the live HOST_CPU allocations. It is
// in neither of the two sums above, so the host-pinned figure the validator compares with the host ledger never
// carries a locked CPU-only mapping.
void unified_alloc_registry_host_cpu_sum_for_test(size_t * host_cpu) noexcept;

// The pointers of the live HOST_CPU registry rows, so a test can find the row an allocation left behind.
std::vector<void *> unified_alloc_registry_host_cpu_ptrs_for_test();

// Configures `cache`'s host zones for `plan` as a model load does (ggml-sycl.cpp), so a test can measure the pool's
// growth against the plan's host bytes.
void configure_host_zones_for_plan_for_testing(unified_cache * cache, int device, const placement_plan & plan);

// The intent SYCL_KV_Host's alloc_buffer allocates with, and the request it hands the owner entry, from the backend's
// own builders (ggml-sycl.cpp), so test-sycl-host-cpu-tier reads what the buft sends and not a copy of it.
alloc_intent  kv_host_buft_intent_for_testing();
alloc_request kv_host_buft_request_for_testing(int device, size_t size, uint64_t owner_id);

// How often unified_free_record reached ::free and sycl::free, so a test can tell a file mapping that was
// unmapped from one that fell through to another branch.
void unified_cache_test_free_branch_counts(uint64_t * malloc_free, uint64_t * sycl_free) noexcept;

// Releases raw USM through unified_free_record, as a registry row with no zone, pool or arena behind it is released:
// the allocation at `ptr`, or, when `segments` is not empty, each of the segments.
bool unified_cache_test_free_raw_record(void *                      ptr,
                                        size_t                      size,
                                        const sycl::queue &         queue,
                                        const std::vector<void *> & segments);

// How many times a model-scoped reclaim has copied the queued frees it then waits and releases, so a test can tell
// that the copy is taken.
uint64_t unified_cache_test_model_release_snapshots() noexcept;

// How many zone frees the exact-record lookup has refused (no record at the pointer, or a leased one), so a test can
// tell a pointer freed twice.
uint64_t unified_cache_test_zone_free_refusals() noexcept;

// How many times submit_barrier_all() has run, process-wide, so a test can tell that a step submitted no barrier on
// every queue.
uint64_t unified_cache_test_barrier_all_submissions() noexcept;
#endif
namespace detail {
// Narrow compatibility bridge for allocation sites still returning alloc_handle.
// Atomically promotes the exact legacy registry row to intrusive ownership.
// Failure is typed and consumes the legacy authority: the exact LEGACY row is
// released, durably queued after lease refusal, or left untouched when another
// token already claimed it.
allocation_result promote_legacy_alloc_owner(alloc_handle && handle) noexcept;
}
std::shared_ptr<allocation_release_coordinator> unified_allocation_release_coordinator(int device);
bool unified_allocation_release_coordinator_detach(int device) noexcept;

bool       unified_alloc(const alloc_request & req, alloc_handle * out);
// Compatibility smart-handle path. Existing callers migrate incrementally.
mem_handle unified_allocate(const alloc_request & req);
bool       unified_free(const alloc_handle & handle);
bool       unified_free_ptr(void * ptr, int expected_device = -1);
// Full-handle release: every canonical alloc_metadata::key() field must match.
// The row is RELEASING while detached release adjuncts are in use; refusal
// restores LIVE only when the exact row and claim generation still match.
registered_release_status release_registered_allocation_exact(
    const alloc_metadata & exact_key, registered_release_mode mode);
// Compatibility spelling is exact legacy release; it never infers wildcards
// from zero-valued metadata fields.
registered_release_status release_registered_allocation(const alloc_metadata & exact_key);
// Explicit raw-deallocator facade. Only ptr and an optional device are checked;
// metadata-bearing callers must use release_registered_allocation_exact().
registered_release_status release_registered_pointer(void * ptr, int expected_device = -1);
bool       unified_lookup(void * ptr, alloc_metadata * out);
// The registered allocation that contains `ptr` (any byte of [handle.ptr, handle.ptr + handle.size)), not only one that
// starts there. O(log n) through the registry's containment index (range-index.hpp).
//
// PRECEDENCE: ranges nest (a cache or arena chunk is registered alongside the suballocations carved from it), so several
// rows can contain `ptr`. The answer is the INNERMOST: the row with the greatest base, which is the smallest enclosing
// range in a properly nested family. Every caller wants the allocation that is the authority for its pointer (its tier,
// device, queue and the extent a view may address), and a containing chunk is physical lifetime ownership, not authority
// over a suballocation inside it. It is deterministic; the scan this replaced returned whichever row unordered_map
// iteration reached first. A row that is RELEASING is still a row here, as before.
bool       unified_lookup_runtime_allocation(const void * ptr, alloc_metadata * out, sycl::queue ** queue_out = nullptr);
alloc_tier unified_select_tier(const alloc_request & req);
bool       unified_alloc_validate_registry(int device = -1, const char * where = nullptr);
bool       unified_alloc_strict_mode();

// ============================================================================
// Simplified allocation API — the ONE function all subsystems should call.
//
// Maps alloc_category to the underlying alloc_role / runtime_category / constraints,
// then delegates to unified_alloc().  Provides host fallback for eligible categories.
// ============================================================================

enum class alloc_category : uint8_t {
    WEIGHT          = 0,  // Permanent model weights, highest VRAM priority
    KV_CACHE        = 1,  // Permanent KV cache, high priority
    COMPUTE_SCRATCH = 2,  // Ephemeral per-op scratch, can fall back to host
    STAGING         = 3,  // Small transfer staging buffers, can fall back to host
    CONTROL         = 4,  // Tiny CPU-produced control buffers, host-pinned and device-readable
    EXPERT_CACHE    = 5,  // MoE expert data, evictable from device
};

// Returns eviction priority: lower number = higher VRAM priority (less likely to evict).
// 0 = compute scratch (pre-reserved arena, must stay in VRAM for FP16 attention)
// 1 = KV cache (hot tokens, latency-critical)
// 2 = attention weights / control buffers (used every token)
// 3 = MoE expert cache (evicted before weights; within a tier, least recently used first)
// 4 = staging buffers (always host-ok)
int alloc_category_priority(alloc_category cat);

struct unified_alloc_result {
    void *         ptr  = nullptr;
    alloc_tier     tier = alloc_tier::DEVICE_VRAM;
    size_t         size = 0;
    alloc_metadata metadata{};
};

// Allocate memory through the unified cache budget system.
// Returns {nullptr} on failure.  Host fallback is attempted for
// COMPUTE_SCRATCH and STAGING categories when VRAM is insufficient.
unified_alloc_result unified_cache_allocate(int device, size_t size, alloc_category category, sycl::queue & queue);

// Free memory previously obtained from unified_cache_allocate().
// Updates budget counters and removes from alloc_registry.
void unified_cache_deallocate(void * ptr, int device);

bool acquire_offload_buffer(const offload_buffer_request & req, offload_buffer_lease * out);
bool release_offload_buffer(const offload_buffer_lease & lease);
void offload_buffer_pool_trim(int device = -1);
bool offload_buffer_pool_shutdown();

struct offload_stats_snapshot {
    uint64_t wait_count                                = 0;
    uint64_t wait_count_forced                         = 0;
    uint64_t wait_count_fallback                       = 0;
    uint64_t alloc_count_host                          = 0;
    uint64_t alloc_count_device                        = 0;
    uint64_t alloc_count_shared                        = 0;
    uint64_t alloc_count_file_mapped                   = 0;
    uint64_t alloc_count_host_cpu                      = 0;
    uint64_t pool_hit_count                            = 0;
    uint64_t pool_miss_count                           = 0;
    uint64_t cross_domain_transfer_count               = 0;
    uint64_t cross_domain_transfer_count_pp            = 0;
    uint64_t cross_domain_transfer_count_tg            = 0;
    uint64_t transfer_bytes_h2d                        = 0;
    uint64_t transfer_bytes_d2h                        = 0;
    uint64_t transfer_bytes_h2d_pp                     = 0;
    uint64_t transfer_bytes_h2d_tg                     = 0;
    uint64_t transfer_bytes_d2h_pp                     = 0;
    uint64_t transfer_bytes_d2h_tg                     = 0;
    uint64_t dispatch_count_cpu                        = 0;
    uint64_t dispatch_count_gpu                        = 0;
    uint64_t dispatch_count_gpu_island                 = 0;
    uint64_t dispatch_count_cpu_pp                     = 0;
    uint64_t dispatch_count_cpu_tg                     = 0;
    uint64_t dispatch_count_gpu_pp                     = 0;
    uint64_t dispatch_count_gpu_tg                     = 0;
    uint64_t dispatch_count_gpu_island_pp              = 0;
    uint64_t dispatch_count_gpu_island_tg              = 0;
    uint64_t transition_wait_count                     = 0;
    uint64_t transition_wait_count_pp                  = 0;
    uint64_t transition_wait_count_tg                  = 0;
    uint64_t transition_wait_elided_count              = 0;
    uint64_t transition_wait_elided_count_pp           = 0;
    uint64_t transition_wait_elided_count_tg           = 0;
    uint64_t host_alloc_call_count                     = 0;
    uint64_t host_alloc_bytes                          = 0;
    uint64_t host_alloc_calls_unified_alloc_host       = 0;
    uint64_t host_alloc_bytes_unified_alloc_host       = 0;
    uint64_t host_alloc_calls_unified_cache_host_chunk = 0;
    uint64_t host_alloc_bytes_unified_cache_host_chunk = 0;
    uint64_t host_alloc_calls_host_malloc              = 0;
    uint64_t host_alloc_bytes_host_malloc              = 0;
    uint64_t host_alloc_calls_other                    = 0;
    uint64_t host_alloc_bytes_other                    = 0;
    uint64_t raw_device_alloc_call_count               = 0;
    uint64_t raw_device_alloc_bytes                    = 0;
    uint64_t host_fallback_attempt_count               = 0;
    uint64_t host_fallback_attempt_bytes               = 0;
};

enum class offload_phase : uint8_t {
    UNKNOWN = 0,
    LOAD    = 1,
    WARMUP  = 2,
    PP      = 3,
    TG      = 4,
};

// Pure phase-transition-aware baseline tracker backing zero_alloc_check
// (llama.cpp-dcx6). Deliberately holds no SYCL/device state so it can be
// driven and unit-tested with plain (phase, bytes) sequences.
//
// A phase change resets the baseline to the bytes observed on entry to the
// new phase and never warns for that call: entering PP or TG is expected to
// step the non-weight arena footprint once (KV/graph buffer warm-up, a
// lazily-created persistent-TG buffer, etc.), and that one-time step must
// not be reported as a leak on every subsequent call in the new phase. A
// call within an unchanged phase compares against the baseline that phase
// already established, so a real allocation appearing mid-phase still
// raises `delta` on the very next call.
//
// NOT thread-safe on its own: observe() is a compound read-last_phase/write-
// all-three-fields operation, so a caller with multiple threads reaching the
// same instance must hold one lock across BOTH the observe() call and any
// subsequent read of `baseline` (e.g. for logging) -- two separately-locked
// accesses can race and report a torn/inconsistent baseline even though each
// individual access was "safe".
//
// One instance tracks exactly one timeline of (phase, bytes) observations.
// It has no device field and does not compare across callers, so a caller
// whose `bytes` values are per-device (as zero_alloc_check's are) MUST hold
// one instance per device rather than sharing a single instance across
// devices -- sharing one instance across devices reintroduces the same
// "compared against a foreign baseline" failure this tracker exists to fix,
// just triggered by a device switch instead of a never-rebaselined phase
// (llama.cpp-pip4, rev-final follow-up A). This cuts both ways: a device
// whose bytes sit ABOVE the foreign baseline false-warns forever (the
// symptom that surfaces the bug), but a device whose bytes sit BELOW the
// foreign baseline is silently masked -- it never warns even on genuine
// mid-phase growth, until that growth crosses the foreign baseline it is
// being wrongly compared against. Per-device instances fix both directions
// at once: false warns and hidden real growth are the same root cause.
struct zero_alloc_baseline_tracker {
    offload_phase last_phase    = offload_phase::UNKNOWN;
    size_t        baseline      = 0;
    bool          have_baseline = false;

    // Returns true and sets `delta` (bytes over baseline) when `bytes`
    // exceeds the current phase's baseline. Resets and returns false on the
    // first observation ever, and on every phase transition.
    bool observe(offload_phase phase, size_t bytes, size_t & delta) {
        if (!have_baseline || phase != last_phase) {
            baseline      = bytes;
            last_phase    = phase;
            have_baseline = true;
            return false;
        }
        if (bytes > baseline) {
            delta = bytes - baseline;
            return true;
        }
        return false;
    }
};

bool                   offload_stats_enabled();
void                   offload_stats_reset();
void                   offload_stats_set_phase(offload_phase phase);
offload_phase          offload_stats_phase();
const char *           offload_phase_name(offload_phase phase);
void                   offload_stats_note_wait(bool fallback = false);
void                   offload_stats_note_alloc(alloc_tier tier);
void                   offload_stats_note_pool_hit();
void                   offload_stats_note_pool_miss();
void                   offload_stats_note_transfer(bool h2d, size_t bytes);
void                   offload_stats_note_cross_domain_transfer(size_t bytes);
void                   offload_stats_note_dispatch(bool cpu, bool gpu_island = false);
void                   offload_stats_note_transition_wait(bool waited);
void                   offload_stats_note_host_alloc(const char * tag, size_t bytes);
void                   offload_stats_note_raw_device_alloc(size_t bytes);
void                   offload_stats_note_host_fallback_attempt(size_t bytes);
offload_stats_snapshot offload_stats_get();
void                   offload_stats_log_summary(const char * tag, int device);
void                   zero_alloc_check(const char * tag, int device);

// ---------------------------------------------------------------------------
// L0, the process-global re-plan transaction mutex, and the always-compiled
// witness (llama.cpp-moua's L0 token, defined in this file's companion unified-cache.cpp).
//
// Declared here, beside offload_stats_phase(), because pinned-pool.cpp sits
// below ggml-sycl.cpp in the layering and reaches this header through
// common.hpp.  Defined in unified-cache.cpp, together with g_replan_txn_mutex
// and the thread-local held state.  The token's constructor and destructor are
// the only writers of that state: there is no setter and no hook, so nothing can
// mark a thread as holding L0 without locking it.
// ---------------------------------------------------------------------------

// The outermost token's kind.  ANY is a query value only: an acquire names a
// concrete kind.  The pool phase gates ask for TRANSACTION, the preload's check
// asks for LOAD, and a caller that only needs to know whether L0 is held asks ANY.
enum ggml_sycl_replan_kind : int {
    GGML_SYCL_REPLAN_KIND_ANY         = 0,
    GGML_SYCL_REPLAN_KIND_TRANSACTION = 1,  // a context's own planned transaction
    GGML_SYCL_REPLAN_KIND_LOAD        = 2,  // load_begin, stage_load_inventory_plan, load_end
    GGML_SYCL_REPLAN_KIND_LIFECYCLE   = 3,  // every other holder
};

const char * ggml_sycl_replan_kind_name(ggml_sycl_replan_kind kind);

// True when this thread holds L0 and, unless `kind` is ANY, the OUTERMOST token
// has that kind.  The one accessor: no second flag exists.
bool ggml_sycl_replan_token_held(ggml_sycl_replan_kind kind = GGML_SYCL_REPLAN_KIND_ANY);

struct ggml_sycl_replan_outermost_only_t {
    explicit ggml_sycl_replan_outermost_only_t() = default;
};

constexpr ggml_sycl_replan_outermost_only_t ggml_sycl_replan_outermost_only{};

// RAII holder of L0.  An acquire on a thread that already holds L0 is a nested
// hold: it does not lock and never changes the outermost kind.  An acquire on
// another thread blocks.  The outermost token unlocks.
class ggml_sycl_replan_token {
  public:
    // Blocking form.
    explicit ggml_sycl_replan_token(ggml_sycl_replan_kind kind);
    // Try-lock form (can_unload): owns() is false, and nothing was changed, when
    // another thread holds L0.
    ggml_sycl_replan_token(ggml_sycl_replan_kind kind, std::try_to_lock_t);
    // Outermost-only form (the teardown release proc): entered with L0 already
    // held on this thread it fails the witness `[REPLAN-TOKEN] release proc
    // entered with L0 held`, where a nested acquire would not deadlock.
    ggml_sycl_replan_token(ggml_sycl_replan_kind kind, ggml_sycl_replan_outermost_only_t);

    ~ggml_sycl_replan_token();

    ggml_sycl_replan_token(const ggml_sycl_replan_token &)             = delete;
    ggml_sycl_replan_token & operator=(const ggml_sycl_replan_token &) = delete;

    bool owns() const { return owns_; }

  private:
    void acquire(ggml_sycl_replan_kind kind, bool try_only);

    bool owns_ = false;
};

// A watchdog for a wait that has no timeout of its own (a queue wait, the L0
// acquire).  It never abandons or forces anything: after the interval it logs a
// WARN naming the wait now in progress, and again each further interval, while
// the wait itself carries on; under GGML_SYCL_STRICT_LEASES=1 it aborts at the first
// interval instead.  The interval is 60 s, or GGML_SYCL_REPLAN_WAIT_WARN_MS.
// site() names the wait that follows (a string literal, or storage that outlives
// the watch).  One watch covers a whole sequence of waits, so a rare path pays
// for one thread, not one per wait.
uint32_t ggml_sycl_replan_wait_warn_ms();

class ggml_sycl_wait_watch {
  public:
    explicit ggml_sycl_wait_watch(const char * what);
    ~ggml_sycl_wait_watch();

    ggml_sycl_wait_watch(const ggml_sycl_wait_watch &)             = delete;
    ggml_sycl_wait_watch & operator=(const ggml_sycl_wait_watch &) = delete;

    void site(const char * where) { site_.store(where, std::memory_order_release); }

    // How many warnings have been logged: a test reads it.
    uint32_t warnings() const { return warnings_.load(std::memory_order_acquire); }

  private:
    const char *              what_;
    std::atomic<const char *> site_{ "" };
    std::atomic<uint32_t>     warnings_{ 0 };
    std::mutex                mutex_;
    std::condition_variable   cv_;
    bool                      done_ = false;
    std::thread               thread_;
};

// GGML_SYCL_WITNESS(cond, message): a check that is compiled in every build and
// does not depend on NDEBUG (the tests build Release, where an assert compiles
// out and a test that relies on one passes on the mutant it exists to catch).
// It is evaluated in a GGML_SYCL_PRIVATE_TESTING build unless the environment
// sets GGML_SYCL_WITNESS_CHECKS=0, and in any other build only when it sets
// GGML_SYCL_WITNESS_CHECKS=1.  A failure aborts with `message`, so a death arm
// scores by message.  The switch is a namespace-scope const bool initialised
// once at library load and tested before `cond` is evaluated: a disabled check
// is one plain load and one predictable branch.
extern const bool g_sycl_witness_enabled;

[[noreturn]] void ggml_sycl_witness_failed(const char * message);

#define GGML_SYCL_WITNESS(cond, message)                      \
    do {                                                      \
        if (::ggml_sycl::g_sycl_witness_enabled && !(cond)) { \
            ::ggml_sycl::ggml_sycl_witness_failed(message);   \
        }                                                     \
    } while (0)

bool arena_pp_profile_enabled();
bool arena_pp_profile_active();
bool arena_pp_profile_begin(int device, bool is_prompt_phase);
void arena_pp_profile_end(const char * tag, int device);
void arena_pp_profile_note_onednn_reserve(size_t weights_size,
                                          size_t activations_size,
                                          bool   reused,
                                          bool   arena_attempted,
                                          bool   arena_success,
                                          bool   direct_attempted,
                                          bool   ok,
                                          double elapsed_us);
void arena_pp_profile_note_onednn_get(size_t weights_needed, size_t activations_needed, bool ok, double elapsed_us);

class scoped_unified_alloc {
  public:
    scoped_unified_alloc() = default;

    explicit scoped_unified_alloc(const alloc_request & req) { allocate(req); }

    ~scoped_unified_alloc() { reset(); }

    scoped_unified_alloc(const scoped_unified_alloc &)             = delete;
    scoped_unified_alloc & operator=(const scoped_unified_alloc &) = delete;

    scoped_unified_alloc(scoped_unified_alloc && other) noexcept : handle_(other.release()) {}

    scoped_unified_alloc & operator=(scoped_unified_alloc && other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.release();
        }
        return *this;
    }

    bool allocate(const alloc_request & req) {
        reset();
        return unified_alloc(req, &handle_);
    }

    void reset() {
        if (handle_.ptr != nullptr) {
            (void) unified_free(handle_);
            handle_ = {};
        }
    }

    void * get() const { return handle_.ptr; }

    const alloc_handle & handle() const { return handle_; }

    // Returns a mem_handle view over the current allocation.
    // The returned handle is DIRECT (stable within the current graph).
    mem_handle as_mem_handle() const;

    alloc_handle release() {
        alloc_handle out = handle_;
        handle_          = {};
        return out;
    }

    explicit operator bool() const { return handle_.ptr != nullptr; }

  private:
    alloc_handle handle_{};
};

// Graph compute eviction guard — prevents expert cache eviction during inference
void unified_cache_set_graph_compute_active(bool active);
bool unified_cache_is_graph_compute_active();

// Check if any device has pending deferred frees (cheap pre-flight for flush)
bool unified_cache_has_pending_deferred_frees(int device);

// Query total runtime (non-weight) VRAM usage on a device via arena zones.
size_t unified_cache_get_runtime_bytes(int device);

// Query runtime bytes for a specific category on a device.
size_t unified_cache_get_runtime_bytes_by_category(int device, runtime_category cat);

void   unified_cache_add_runtime_host_bytes(size_t bytes);
void   unified_cache_sub_runtime_host_bytes(size_t bytes);
size_t unified_cache_get_runtime_host_bytes();

// Query available VRAM for non-weight allocations (KV, compute, staging).
size_t unified_cache_available_for_compute(int device);

// Total VRAM committed across BOTH budget channels (weights + runtime).
// This is the single authoritative number for "how much VRAM are we using?"
//   = runtime_reserved_bytes[device] + cache->used() (weight layout bytes)
size_t unified_cache_total_committed_bytes(int device);

// Total VRAM still allocatable = base_budget - total_committed.
// This is the single authoritative number for "how much VRAM can we still use?"
size_t unified_cache_total_available_bytes(int device);

// Raw VRAM budget before reservations (= free VRAM * budget_pct at init)
size_t unified_cache_total_managed(int device);

// Current weight bytes on device
size_t unified_cache_weight_bytes(int device);

// Returns total VRAM bytes used by weight entries for a specific layer on a device.
// Used by KV tier manager to co-locate KV with layer weights.
size_t unified_cache_get_layer_vram_bytes(int device, int layer_id);

// Returns total VRAM bytes held by unpinned MoE expert entries that could be
// evicted to make room for other allocations (e.g., KV layer promotion).
size_t unified_cache_evictable_expert_bytes(int device);

// Log budget summary (weights, runtime, available) for diagnostics
void unified_cache_log_budget_summary(int device);

// Seal the layout pool to prevent new chunk allocations after S1-PRELOAD.
void unified_cache_seal_layout_pool(int device);

// Check if the cache budget is exceeded (eviction exhausted but used > budget)
bool unified_cache_is_budget_exceeded(int device);

// Returns true if any unified cache instance has evicted weights from device memory.
// Thread-safe. One-way flag (once true, never resets).
bool unified_cache_has_evictions();

// Budget information exported for external consumers (e.g., llama_params_fit)
struct unified_budget_info {
    int    device_id;
    size_t total_vram;             // Total device memory
    size_t budget_bytes;           // Managed budget (total * pct - headroom)
    size_t weight_bytes;           // Current weight cache usage
    size_t runtime_bytes;          // KV + compute + staging + graph
    size_t total_committed;        // weight_bytes + runtime_bytes (single VRAM ledger)
    size_t available_for_weights;  // budget - runtime (what can hold weights)
    size_t total_available;        // budget - total_committed (what can still be allocated)
    int    budget_pct;             // GGML_SYCL_VRAM_BUDGET_PCT value used
    // model_exceeds_vram removed — unified non-blocking cache handles all model sizes
    // MoE expert breakdown (non-zero only for MoE models)
    size_t expert_weight_bytes;  // Total bytes for ALL expert tensors
    size_t active_expert_bytes;  // Estimated bytes for active experts only
    int    n_expert_total;       // Total experts per layer (e.g., 8, 128)
    int    n_expert_used;        // Experts per token (e.g., 2, 4)
};

// Get budget info for a device (thread-safe snapshot)
unified_budget_info unified_cache_get_budget_info(int device);

// Get margin in bytes for llama_params_fit (how much free space after weights + runtime)
// Returns 0 if budget is exceeded
size_t unified_cache_get_margin_bytes(int device);

// Check if KV cache should be offloaded to host pinned memory.
// Returns true when VRAM is too tight to hold both weights and KV cache,
// or when GGML_SYCL_HOST_COMPUTE=1 (KV on host avoids GPU island transitions).
// Override: GGML_SYCL_KV_HOST=1 forces host, GGML_SYCL_KV_HOST=0 forces device.
// kv_estimate_bytes: estimated KV cache size (0 = skip margin check)
bool unified_cache_should_offload_kv(int device, size_t kv_estimate_bytes = 0);

// Calculate effective weight bytes accounting for MoE expert sparsity.
// For an 8-expert top-2 model, only ~37.5% (1.5x active ratio) of expert weights are needed.
size_t compute_moe_effective_weight_bytes(size_t total_weight_bytes,
                                          size_t expert_total_bytes,
                                          int    n_expert,
                                          int    n_expert_used);

// === OneDNN FP16 Scratch Buffer API ===
// Reserve pre-allocated scratch buffers for oneDNN FP16 prompt processing.
// This avoids per-op allocations that cause OOM when KV cache is large.
//
// Call during model load with:
//   weights_size: max(N*K*2) across all matmuls (typically FFN: 14336*4096*2 = 117MB)
//   activations_size: max_batch * max_K * 2 (e.g., 512*14336*2 = 14.6MB)
//
// The buffers are reserved from the unified cache budget and reused across all matmuls.
bool unified_cache_reserve_onednn_scratch(int device_id, size_t weights_size, size_t activations_size);

// llama.cpp-8ony: the most an op's oneDNN PP scratch pair may be for the ONEDNN zone on `device_id` to count it as
// planned (zone_onednn_pp_pair_bound over the zone's capacity and the zone plan ensure_planned_arena_zones stored on
// the same cache: the pair's plan and the Graph SDPA floor the zone was sized from, as one figure; see
// unified_cache::onednn_zone_plan_). `planned_weights` and `planned_activations` receive the two halves of that same
// stored plan, from the one read the bound is computed from, so an admission never pairs one plan's bound with another
// plan's halves. Each out-pointer may be null. False (and every out untouched) when there is no cache or no active
// arena, i.e. no zone exists to plan against. This is the one source for "does an op's pair fit what was planned"
// (zone_onednn_pp_scratch_planned).
bool unified_cache_get_onednn_pp_pair_bound(int      device_id,
                                            size_t * bound,
                                            size_t * planned_weights,
                                            size_t * planned_activations);

// The ONEDNN zone's oneDNN Graph room on `device_id`: the part of the zone no other planned consumer may take, the
// capacity less unified_cache_get_onednn_pp_pair_bound()'s bound over that same capacity. Both come from ONE capacity
// read, so an ensure that rebuilds the zone between two reads cannot pair one capacity with another's bound, and the
// plan comes from the cache whose capacity is read. False (and *room untouched) when there is no cache or no active
// arena, as for the bound.
bool unified_cache_get_onednn_graph_room(int device_id, size_t * room);

// llama.cpp-8ony: whether the oneDNN PP scratch may supply a dense op's f16 copies for a weight of `type`
// (GGML_SYCL_ONEDNN_PP_UNIFIED_SCRATCH, and the default type set when it is unset). ONE answer for the op arm,
// the graph-entry walk and the zone-inventory adapter that sizes the dequant plan for the ops the scratch does not
// supply; the backend must not keep a copy.
bool onednn_pp_unified_scratch_enabled(ggml_type type);

struct pp_moe_onednn_scratch_result {
    uint32_t   slot            = std::numeric_limits<uint32_t>::max();
    uint64_t   generation      = 0;
    void *     weight          = nullptr;
    void *     activation      = nullptr;
    void *     output          = nullptr;
    size_t     weight_size     = 0;
    size_t     activation_size = 0;
    size_t     output_size     = 0;
    mem_handle weight_owner;
    mem_handle activation_owner;
    mem_handle output_owner;
    bool       ok = false;
};

bool                         unified_cache_reserve_pp_moe_onednn_scratch(int      device_id,
                                                                         size_t   weight_slot_bytes,
                                                                         size_t   activation_slot_bytes,
                                                                         size_t   output_slot_bytes,
                                                                         uint32_t ring_depth);
// llama.cpp-ibj0: free-function wrapper for unified_cache::release_pp_moe_onednn_scratch_ring(),
// matching the reserve wrapper immediately above. False (no-op) when the
// device has no cache yet, or the ring is still in use.
bool                         unified_cache_release_pp_moe_onednn_scratch_ring(int device_id);
// llama.cpp-u1bb: unified_cache::pp_moe_onednn_kv_zone_bytes_held() on the
// device's existing cache (never creates one); 0 when there is none.
size_t                       unified_cache_get_pp_moe_onednn_kv_zone_bytes_held(int device_id);
pp_moe_onednn_scratch_result unified_cache_get_pp_moe_onednn_scratch_slot(int device_id, uint32_t slot);

// Get scratch buffers for oneDNN FP16 path. Returns pointers plus a logical
// reservation token. Caller must release that token when done.
// Returns false if scratch not reserved or sizes exceed reserved.
struct onednn_scratch_token {
    uint64_t generation = 0;
    bool     active     = false;
};

struct onednn_scratch_result {
    void *               weights     = nullptr;
    void *               activations = nullptr;
    onednn_scratch_token token{};
    bool                 ok = false;
};

onednn_scratch_result unified_cache_get_onednn_scratch(int device_id, size_t weights_needed, size_t activations_needed);

// Release a logical scratch reservation for other threads.
void unified_cache_release_onednn_scratch(int device_id, onednn_scratch_token token);

// Check if scratch buffers are reserved
bool unified_cache_has_onednn_scratch(int device_id);

// Persistent scratch buffer public API
bool   unified_cache_reserve_persistent_scratch(int device_id, const char * buffer_name, size_t size_bytes, bool pin);
void * unified_cache_get_persistent_scratch(int device_id, const char * buffer_name);
void   unified_cache_release_persistent_scratch(int device_id, const char * buffer_name);
bool   unified_cache_has_persistent_scratch(int device_id, const char * buffer_name);
size_t unified_cache_get_persistent_scratch_size(int device_id, const char * buffer_name);

// === Bulk Weight Pinning API ===
// Pin/unpin all weights for a layer or entire model at once.
// Used by persistent kernels to ensure weights are not evicted during kernel lifetime.

// Pin all weights in a layer_weight_set. Returns count of successfully pinned entries.
// weights: pointer to layer_weight_set (opaque in C API, cast to layer_weight_set* internally)
int unified_cache_pin_layer_weights(int device_id, int layer_id, const layer_weight_set * weights, int layout);

// Unpin all weights in a layer_weight_set.
void unified_cache_unpin_layer_weights(int device_id, int layer_id, const layer_weight_set * weights, int layout);

// Pin entire model weights. Returns total count of pinned entries.
// layers: array of layer_weight_set, n_layers elements
int unified_cache_pin_model_weights(int device_id, int n_layers, const layer_weight_set * layers, int layout);

// Unpin entire model weights.
void unified_cache_unpin_model_weights(int device_id, int n_layers, const layer_weight_set * layers, int layout);

// === MoE Cache Helpers ===
// Unpin all experts
void unpin_all_experts();

// === Routing-Aware Expert Pre-staging ===
// These functions use routing indices from argsort to pre-stage only needed experts

// Exact cache representation pinned by prestage. This receipt, rather than
// routing inputs, is the sole authority for the matching unpin.
struct routed_expert_pin {
    ggml_sycl_cache_id key{};
    ggml_layout_mode   layout = GGML_LAYOUT_AOS;
};

// Result of pre-staging operation
struct prestage_result {
    int                                         n_unique = 0;
    bool                                        success  = false;
    std::vector<sycl::event>                    staging_events;
    int                                         n_gpu  = 0;
    int                                         n_cpu  = 0;
    int                                         n_miss = 0;
    std::unordered_map<int32_t, cache_location> expert_locations;
    std::vector<routed_expert_pin>              pins;
};

// Pre-stage only the experts identified by routing indices.
// Deduplicates expert IDs, resolves them from the preloaded placement state, and pins
// device-resident entries needed by the current dispatch.
//
// Parameters:
//   queue:           SYCL queue for the device (sycl::queue*)
//   expert_ids:      Routing indices from argsort [n_expert_used * n_tokens]
//   n_expert_used:   Experts per token (typically 4)
//   n_tokens:        Batch size
//   weight_base_ptr: mmap base pointer for expert weights
//   expert_stride:   Bytes between consecutive experts
//   expert_size:     Size of each expert in bytes
//   layer_id:        Layer ID for cache key
//   n_experts_total: Total experts for bounds checking (e.g., 128)
//   device_id:       Device ID for cache lookup
//
// Returns: prestage_result with counts and success status.
// `n_gpu` counts device-ready experts found in cache; `n_cpu` counts host-ready
// experts found in the host expert registry.
prestage_result prestage_routed_experts(void *          queue,
                                        const int32_t * expert_ids,
                                        int             n_expert_used,
                                        int             n_tokens,
                                        const void *    weight_base_ptr,
                                        size_t          expert_stride,
                                        size_t          expert_size,
                                        int             layer_id,
                                        int             n_experts_total,
                                        int                         device_id,
                                        const ggml_sycl_cache_id * canonical_keys);

// Unpin routed experts after MoE computation completes.
// Call this after the MoE kernel finishes to allow eviction of these experts.
//
// Parameters:
//   expert_ids:      Same routing indices used in prestage_routed_experts
//   n_expert_used:   Experts per token
//   n_tokens:        Batch size
//   weight_base_ptr: mmap base pointer for expert weights
//   expert_stride:   Bytes between consecutive experts
//   layer_id:        Layer ID for cache key
//   n_experts_total: Total experts for bounds checking
//   device_id:       Device ID for cache lookup
void unpin_routed_experts(int device_id, const std::vector<routed_expert_pin> & pins);

// === Multi-Device Partial Row API (free-standing wrappers) ===

// Load a contiguous row range to a device with SOA reorder.
// Automatically routes to the correct unified_cache instance for the target device.
void * unified_cache_load_partial_rows(const char *               tensor_name,
                                       const ggml_sycl_cache_id & tensor_id,
                                       const void *               src_host,
                                       ggml_type                  type,
                                       int64_t                    ncols,
                                       int64_t                    row_start,
                                       int64_t                    row_count,
                                       int                        target_device);

// Look up a previously loaded partial weight on a specific device/range.
void * unified_cache_get_split_weight_ptr(const char *               tensor_name,
                                          const ggml_sycl_cache_id & tensor_id,
                                          ggml_type                  type,
                                          int64_t                    ncols,
                                          int64_t                    row_start,
                                          int64_t                    row_count,
                                          int                        device);

// Free all partial row entries on a device.
void unified_cache_free_partial_entries(int device);

// Register a unified cache for a device using an externally-managed queue.
// Used by tensor split to create a cache for a secondary GPU which has
// no llama.cpp backend and thus cannot use create_cache_for_device().
// Returns the cache pointer, or nullptr on failure.
unified_cache * unified_cache_register_for_queue(int device_id, sycl::queue & queue);

// Fill an existing unified-cache allocation by copying a host-pinned pattern
// buffer through mem_handle operands.  This avoids post-load raw device memset
// commands while preserving allocation/chunk leases for the destination.
bool unified_cache_fill_with_host_copy(int           device_id,
                                       void *        dst,
                                       size_t        size,
                                       uint8_t       value,
                                       sycl::queue & queue,
                                       const char *  tag = nullptr);

// Copy a host payload into an existing unified-cache allocation by first
// staging the payload in host-pinned memory and then copying through
// mem_handle operands.  The returned event retains the source staging handle
// and destination chunk lease until the copy completes.
bool unified_cache_copy_from_host_async(int                              device_id,
                                        void *                           dst,
                                        const void *                     src,
                                        size_t                           size,
                                        sycl::queue &                    queue,
                                        const std::vector<sycl::event> & deps,
                                        sycl::event *                    out_event,
                                        const char *                     tag = nullptr);

// Reserve the compute arena (pre-reserved VRAM for compute scratch).
// Must be called BEFORE S1-PRELOAD to guarantee VRAM availability.
bool unified_cache_reserve_compute_arena(int device_id, size_t arena_bytes);
// unified_cache::ensure_planned_arena_zones() on the device's cache; a device with no cache is a NO_CACHE refusal.
bool unified_cache_ensure_planned_arena_zones(int                               device_id,
                                              zone_arena_refusal *              refusal = nullptr,
                                              const zone_arena_ensure_options & options = {});
// llama.cpp-ufix: an announced draft that does not fit beside the attention scratch the target's load takes without it
// gets smaller scratch where that keeps more of the two models on the card, the target first
// (zone_draft_scratch_cap): the arena, which nothing points into yet, is rebuilt for the smaller cap and the load
// planned again by `replan`. `plan` is the load's plan at the cap in force and `published_before` the terms as they were
// before it was made. A WARN line names a smaller cap, what more of the target it keeps and what the draft does not get.
// A rebuild whose teardown refused before it freed anything ends the step: the arena and its cap are as
// they were, `plan` is made for them, and the load goes on. False when a rebuild left no arena to load into, `refusal`
// filled, which refuses the load.
bool unified_cache_plan_draft_scratch_cap(int                                     device_id,
                                          placement_plan &                        plan,
                                          const planner_published_terms &         published_before,
                                          const zone_arena_ensure_options &       load_options,
                                          const std::function<placement_plan()> & replan,
                                          zone_arena_refusal *                    refusal);

#if GGML_SYCL_DNNL
// llama.cpp-0oxf: external entry point for reclaiming (real release) every
// pooled DIRECT Graph-scratch buffer -- used by
// ggml_backend_sycl_set_runtime_context() (ggml-sycl.cpp) on a successful
// runtime n_ctx/n_ubatch update, since a pooled buffer's shape may no longer
// be requested once the context's shape has changed. No-op if there is no
// cache for `device_id` yet.
void unified_cache_reclaim_onednn_graph_scratch_pool(int device_id, const char * context);
#endif

// Try to sub-allocate from the compute arena.
// Returns nullptr if arena is not reserved or has insufficient space.
[[deprecated("use unified_allocate() with prefer_vram_zone=SCRATCH instead")]] void * unified_cache_arena_alloc(
    int    device_id,
    size_t size);

// Release a compute-arena allocation.
void unified_cache_arena_free(int device_id, void * ptr, size_t size);

// Sub-allocate from the weight zone (persistent, NOT reset between tokens).
// Use for kernel infrastructure that persists for model lifetime.
void * unified_cache_arena_alloc_weight(int device_id, size_t size);

// Reset compute scratch state (call between graph_compute invocations).
void unified_cache_arena_reset(int device_id);

// Check if a pointer belongs to the compute arena.
bool unified_cache_arena_owns(int device_id, const void * ptr);

// Query compute arena capacity and usage.
size_t unified_cache_compute_arena_capacity(int device_id);
size_t unified_cache_compute_arena_used(int device_id);

// Query KV arena zone capacity and usage.
size_t unified_cache_kv_arena_capacity(int device_id);
size_t unified_cache_kv_arena_used(int device_id);

// Two different questions about the shared KV+weight zone, answered by two
// functions on purpose:
//
// unified_cache_kv_weight_capacity(): how many bytes of weights plus KV the
// load in progress can put on the device -- kv_weight_capacity() of its budget
// and the zone, less what other live models hold in the zone
// (unified_cache::other_models_held_bytes(), also written to
// *other_models_held), less `kept_for_draft`, the room a plan already made
// left free for a draft model (placement_plan::draft_kept_for). It is a
// before-materialization question, so the planners pack weights against it.
// `multi_device` mirrors the multi-device planner, which does not read a
// per-device zone out of the single GLOBAL cache.
//
// unified_cache_kv_vram_available(): how many bytes of KV fit on the device
// NOW -- the zone's live free space after every weight actually materialized
// and every zone grew. The planned weight bytes under-count that
// (llama.cpp-jehw), so KV is never admitted against the capacity above: the
// runtime-context transaction, its non-publishing probe and the tiered KV
// allocator all admit against this one number. `multi_device` is the same
// flag: a multi-device plan in GLOBAL mode has no per-device zone to read
// (kv_reads_device_arena()), so it gets the budget-based headroom -- which in
// GLOBAL mode is cache 0's for every device, so that combination has no
// per-device KV headroom and is unsupported (see kv_reads_device_arena()).
size_t unified_cache_kv_weight_capacity(int      device_id,
                                        size_t   vram_budget,
                                        bool     multi_device,
                                        size_t * other_models_held = nullptr,
                                        size_t   kept_for_draft    = 0);
// llama.cpp-wr5u: the bytes of the shared zone the draft model the process was started with needs on `device_id` (its
// weights and its context), announced before the target model is loaded and taken back after its first context
// (ggml_backend_sycl_announce_draft_model). A plan made while it stands leaves that room as
// placement_plan_keep_draft_room says. Reading it consumes nothing, so every plan of the load sees the same figure.
void   unified_cache_announce_draft_model(int device_id, size_t bytes);
void   unified_cache_clear_draft_announcement();
size_t unified_cache_draft_model_bytes(int device_id);
// llama.cpp-ufix: the announced draft model's weight bytes, those in its "blk." layers and how many layers it has, for
// the choice of its attention scratch cap and the line that says how many have their weights on the CPU. Gone with the
// announcement.
void   unified_cache_announce_draft_layers(size_t weight_bytes, size_t layer_weight_bytes, uint32_t n_layer);

// llama.cpp-ufix: holds back the lines on the draft model's room while one lives, for plans that are not the load's in
// the end: a trial of unified_cache_plan_draft_scratch_cap, and a load's early pass, which its late pass plans again
// with the compute buffer measured. They nest.
struct draft_room_quiet_scope {
    draft_room_quiet_scope();
    ~draft_room_quiet_scope();
    draft_room_quiet_scope(const draft_room_quiet_scope &)             = delete;
    draft_room_quiet_scope & operator=(const draft_room_quiet_scope &) = delete;
};

// llama.cpp-ufix: the sequences and the unified and full-window flags the target's context will open with, as the
// program that announces the draft knows them. While a draft is announced a plan charges its KV at these; n_seq_max 0
// leaves a plan as it is. unified_cache_clear_draft_announcement() forgets them.
void                 unified_cache_announce_target_kv_shape(uint32_t n_seq_max, bool kv_unified, bool swa_full);
// llama.cpp-5ozz: what the announced draft's own load will ask of the zones. The target's zones cannot be rebuilt
// once it is live, so they are sized to hold both: the draft's dense scratch inputs are stored in the owner table
// under unified_cache_draft_terms_owner(), and its oneDNN pair and Graph shape here. All are dropped by
// unified_cache_clear_draft_announcement().
lifecycle::SlotToken unified_cache_draft_terms_owner();
void                 unified_cache_announce_draft_onednn(int                                        device_id,
                                                         const zone_onednn_pp_pair &                pair,
                                                         const onednn_graph_scratch_planned_shape & graph);
size_t unified_cache_kv_vram_available(int device_id, bool multi_device);
// Whether the effective cache mode (AUTO resolved) is GLOBAL, so the runtime-
// context transaction can warn that a multi-device plan is unsupported there.
bool   unified_cache_mode_is_global();

// Optional layout copies yield to runtime KV (see
// unified_cache_entry::optional_layout). S1-PRELOAD marks each copy it stages
// as well as a primary; the runtime-context transaction hands its fit each
// device's unified_cache_optional_layouts_snapshot(), and before it demotes
// any KV layer releases the copies the fit picked: it begins the yield under
// its inventory lock and finishes it after releasing that lock
// (optional_layout_release), and the finish says how many of the device's KV
// layers its zone can place. `multi_device` reads the device's cache as
// unified_cache_kv_vram_available() does, so the numbers come from the same
// zone.
optional_layout_snapshot unified_cache_optional_layouts_snapshot(int device_id, bool multi_device);
optional_layout_release  unified_cache_yield_optional_layouts_begin(
     int                                             device_id,
     bool                                            multi_device,
     const std::vector<optional_layout_pick_group> & groups);
optional_layout_yield_result unified_cache_yield_optional_layouts_finish(optional_layout_release &   release,
                                                                         const std::vector<size_t> & layer_bytes);

// Sum of zone_used(KV) + zone_used(ONEDNN) + zone_used(RUNTIME) + zone_used(SCRATCH).
// Returns 0 when arena is inactive.
size_t unified_cache_arena_non_weight_used(int device);

// Diagnostic only: log live unified_alloc records in a VRAM zone without
// reclaiming anything. Use this to find leaked mem_handle owners before
// changing lifetime logic.
void unified_cache_dump_live_zone_allocations(int          device,
                                              vram_zone_id zone,
                                              const char * where,
                                              size_t       max_entries = 32);

// Diagnostic only: `zone`'s capacity, free bytes and largest free block on `device`'s existing cache, and every
// allocation its allocator group records at an address `zone` owns, summed by tag. The group records every
// zone_alloc(), registry row or not, so the count is complete. A tag is the registry row's cohort_id ("(none)" without
// one), a slash and its alloc_role; an allocation with no row matching its allocation id is "(no registry row)/" and
// the zone it was made for. Bytes are each allocation's extent.
// WEIGHT and KV share one allocator group, so a WEIGHT census can carry KV-role tags; that is expected, not a census
// defect. In single-chunk mode WEIGHT and KV share one address range and one allocator: every KV allocation is
// counted, and the figures cover that same range. In N-chunk mode WEIGHT is the weight chunks: a KV allocation that
// fell through to a weight chunk is counted, and the KV zone's own tail allocator in the last chunk is outside both
// the figures and the census. A KV census is not coherent in N-chunk mode: KV's free figures sum its tail and every
// weight chunk while the zone's address range is the tail alone, so used reads 0 and unattributed reads minus the
// attributed bytes; census KV only in single-chunk mode.
// Three acquisitions in order, never two at once: g_cache_rw_mutex (L4), shared, for the cache lookup, released; the
// zone's allocator group mutex (L5) for the figures and the record set, released; then g_runtime_alloc_mutex (L5)
// alone for the tags. The figures and the tags are therefore two instants, not one snapshot. The caller must hold no
// L4 or L5 lock. Host containers only; no address outlives the call and none is dereferenced. Never throws. False, with
// `out` empty, when `zone` is not a zone of the arena's table, the device has no cache or no active arena, or the
// census could not allocate its host containers. Never creates a cache.
bool unified_cache_zone_tag_census(int device, vram_zone_id zone, zone_tag_census & out) noexcept;

// ---------------------------------------------------------------------------
// Zone-reset escape audit (GGML_SYCL_ZONE_RESET_AUDIT)
// ---------------------------------------------------------------------------
// Phase 0 of the "retire zone reset" epic (llama.cpp-iiff): enumerate every
// allocation that is still live at a reset site, with the alloc_id / cohort /
// role / category attribution the allocation already carries, so each escape can
// be FIXED before the reset that currently hides it is deleted. Deleting a reset
// before its escapes are fixed converts a loud abort into silent unbounded
// growth, which is strictly worse.
//
// The attribution is READ, never re-derived. It became trustworthy with
// llama.cpp-f9tg (85eb63dcb / 810ae7fef), which replaced the process-global
// recording predicate that had been shaping per-thread allocations with the two
// per-thread intent builders in common.hpp. A capture taken before that fix
// mislabels COMPUTE/CONTROL allocations as GRAPH.
//
// Default OFF. With the variable unset every entry point below is one function
// static load on a cold branch and behaviour is byte-identical.
//
//   GGML_SYCL_ZONE_RESET_AUDIT=1  Report at every reset site, uncapped and
//                                 aggregated; reset behaviour UNCHANGED.
//                                 Note the VRAM and host reset sites already
//                                 REFUSE to reset whenever anything is live, so
//                                 for exactly the cases this audit exists to
//                                 find, the reset does not happen at =1 either.
//                                 What =1 adds is a complete inventory: today's
//                                 refusal dump is capped at 4 refusals x 8 lines
//                                 per zone. Safe across the whole gate set.
//   GGML_SYCL_ZONE_RESET_AUDIT=2  Additionally SUPPRESS the reset even when the
//                                 zone is clean -- the literal "report-only"
//                                 mode. Host SCRATCH/STAGING allocations are
//                                 reset-only by design (never individually
//                                 freed), so memory grows without bound here.
//                                 Bounded diagnostic runs only.
bool zone_reset_audit_enabled();
bool zone_reset_audit_suppresses_reset();

// Bumped once per graph boundary by the backend so per-graph counters can be
// attributed. No-op when the audit is off.
void zone_reset_audit_begin_graph(int device);

// Emit the accumulated inventory: per site, the cohort x size cross-tab, the
// size histogram and distinct-size count, per-graph allocation counts, the
// zone_largest_free trend, and time spent in zone alloc/free. Emitted
// periodically during a run (so a run that dies still leaves data) and once at
// process exit.
//
// ⚠ EVERY AUDIT LINE IS WRITTEN TWICE in the normal case, and a naive
// `grep -c` therefore DOUBLE-COUNTS. Each line goes out at WARN level *and* as
// a raw stderr copy. The raw copy exists because GGML_LOG_INFO is dropped at
// default verbosity in every tool, so an INFO-level line yields an empty capture
// indistinguishable from "no escapes found" -- but WARN is not dropped, so both
// copies normally survive. Three regimes:
//
//   x2  every tool that calls common_init() -- llama-cli, llama-completion, and
//       the test binaries including test-thread-safety and test-llama-archs.
//       common_init() enables the log prefix, so the two copies ARE
//       distinguishable: the WARN copy is preceded by a timestamp and a `W `
//       marker, the raw copy starts at column 0. `grep '^\[ZONE-RESET-AUDIT\]'`
//       selects exactly the raw copy.
//   x1  llama-bench without -v, which installs a null log callback: the WARN
//       copy is discarded and only the raw copy survives.
//   x2  any binary left on ggml's default log sink, which is itself a bare
//       fputs to stderr. The two copies are then byte-identical and there is NO
//       discriminator -- expect exactly x2 and halve.
//
// The two writes are separate calls and common_log is asynchronous, so their
// relative order is not guaranteed and they can interleave with other output.
void zone_reset_audit_report(const char * where);

// Sub-allocate from the arena's KV zone for per-layer KV cache placement.
// Returns nullptr if arena is inactive or KV zone is exhausted.
// The returned pointer is VRAM (device-local) and must NOT be freed individually —
// it is owned by the arena and released when the arena is destroyed.
void * unified_cache_kv_arena_alloc(int device_id, size_t size);

// llama.cpp-5efe C4: how many times stream_dma refused a file-mapped source (design 5efe §5.3). A refusal means
// dispatch routed a host-tier weight to a device kernel, so a correct build reads 0.
uint64_t unified_cache_stream_dma_file_mapped_refusals() noexcept;

// How many host registrations (register_host_expert, register_host_weight) were refused for a pointer no registry
// names (design 5efe §4.8, §7 C6). A refusal on a real load means a caller registered memory with no owner, so a
// correct build reads 0 after one.
uint64_t unified_cache_unregistered_host_registration_refusals() noexcept;

// How many expert host fallbacks were refused because the only way left was to publish a source the cache does not own
// in place. A correct planned run reads 0.
uint64_t unified_cache_direct_stage_in_place_refusals() noexcept;

// A device-bound copy of file-mapped bytes outside a load transaction or a cache materialization
// (docs/design/sycl-mmap-host-tier.md §5.3 "Gates"). It is noted at the instrumented chokepoints only, once per copy:
// mem_copy and mem_copy_async (both reach mem_copy_submit, as unified_cache::copy_to_device_async and stream_dma's
// default copy do), mem_copy_ptr_async, mem_copy_from_file_mapping_staged_async (which mem_copy_from_file_mapping_async
// calls only once it has its stage), and stream_dma's custom copy_fn. A copy through any other path is not counted.
// `src` is the copy's source. `device_dst` is null when the caller has established that the destination is a device;
// otherwise the note asks the registry whether it is one, after its cheaper checks. A correct load reads 0.
void     unified_cache_file_mapped_device_copy_note(const void * src, const void * device_dst = nullptr);
uint64_t unified_cache_file_mapped_device_copies_outside_materialization() noexcept;

// The load transaction's span, process-wide: from a successful ggml_backend_sycl_model_load_begin to the end of the
// model_load_end call that finishes it. Copies inside it are the load's own and are not counted.
void unified_cache_file_mapped_load_enter() noexcept;
void unified_cache_file_mapped_load_leave() noexcept;

// `[FILE-MAPPED] counters: stream_dma_refusals=%llu device_copies_outside_materialization=%llu`, at WARN, so it
// survives llama-completion's default log threshold (§5.3 "Where the lead reads both counters").
void unified_cache_file_mapped_counters_log();

// The mode GGML_SYCL_EXPERT_MAPPED_PARITY asks unified_cache::report_expert_mapped_parity for ("1", "flip"), or null
// when it is unset, empty, 0 or any other value (named once on stderr). Read once per process and nothing else, so the
// model teardown hook asks it before it touches a cache, and the report asks the same function, so the two cannot
// disagree on whether it is on.
const char * unified_cache_expert_mapped_parity_mode();

// The parity report of the model in `slot`, on every device cache that exists: one [EXPERT-MAPPED-PARITY] line each.
// Off unless GGML_SYCL_EXPERT_MAPPED_PARITY is 1 or flip, at the cost of reading a value cached once per process.
void unified_cache_report_expert_mapped_parity(uint32_t slot);

// A cache materialization on this thread: direct_stage_weight, the expert stages and the fills they run. Its copies of
// mapped bytes are the materialization itself, not a device read of the file, so they are not counted. Thread-local:
// another thread's copy during the materialization is still counted.
class file_mapped_materialization_scope {
  public:
    file_mapped_materialization_scope() noexcept;
    ~file_mapped_materialization_scope();
    file_mapped_materialization_scope(const file_mapped_materialization_scope &)             = delete;
    file_mapped_materialization_scope & operator=(const file_mapped_materialization_scope &) = delete;
};

// Reserve the inference scratch pool on a device.
bool unified_cache_reserve_scratch_pool(int device_id, size_t pool_bytes);

// Get/return scratch from the pool.
void * unified_cache_get_scratch(int device_id, size_t size);
void   unified_cache_return_scratch(int device_id, void * ptr, size_t size);

// Epoch boundary for the pool -- liveness checkpoint, not a scheduled reset;
// see unified_cache::scratch_pool_epoch_boundary()'s doc comment.
void unified_cache_scratch_pool_epoch_boundary(int device_id);

// MoE graph Q8_1 scratch demand derived from the selected MMVQ layout and
// activation shape.  This is a planning contract: graph callers allocate one
// owned unified-cache handle, then slice stable graph buffers from it.
struct moe_q8_1_scratch_shape {
    ggml_type        weight_type    = GGML_TYPE_COUNT;
    ggml_layout_mode layout         = GGML_LAYOUT_AOS;
    int64_t          input_cols     = 0;
    int64_t          input_rows     = 0;
    int              graph_op_count = 0;
    int              device_id      = -1;
    int              segment_id     = -1;
    int              layer_id       = -1;
    int              n_experts      = 0;
    int              n_expert_used  = 0;
};

struct moe_q8_1_scratch_demand {
    bool             supported                = false;
    ggml_type        weight_type              = GGML_TYPE_COUNT;
    ggml_layout_mode layout                   = GGML_LAYOUT_AOS;
    int64_t          input_cols               = 0;
    int64_t          input_cols_padded        = 0;
    int64_t          input_rows               = 0;
    int              buffer_count             = 0;
    int              device_id                = -1;
    int              segment_id               = -1;
    int              layer_id                 = -1;
    int              n_experts                = 0;
    int              n_expert_used            = 0;
    size_t           bytes_per_buffer         = 0;
    size_t           aligned_bytes_per_buffer = 0;
    size_t           total_bytes              = 0;
};

moe_q8_1_scratch_demand unified_cache_plan_moe_q8_1_scratch(const moe_q8_1_scratch_shape & shape);
bool                    unified_cache_reserve_moe_q8_1_scratch(int device_id, const moe_q8_1_scratch_demand & demand);
bool                    unified_cache_allocate_moe_q8_1_graph_scratch(int                             device_id,
                                                                      const moe_q8_1_scratch_demand & demand,
                                                                      alloc_handle *                  out);

// The host SCRATCH demand ledger of `device`'s cache (§4.4 "What the SYCL side does with it"). Every demand ensures
// capacity, a high-water mark, never an additive grow: the target is the plan's SCRATCH plus the sum of the live
// demands, and only a deficit grows the zone. A context's demand and the DEVICE holders' demands are driven through
// the ledger unified_cache_host_scratch_ledger hands out (host-zone-plan.hpp).
//   drop:    the context's demand, at its owner boundary, on every device; capacity is never returned.
void unified_cache_host_scratch_drop_context(uint64_t context_key);
// The ledger and zone operations of `device`'s cache, for callers that drive the ledger through host-zone-plan.hpp.
// `chunk_cap` is the host buffer chunk cap. False when the device has no cache or no host zones.
bool unified_cache_host_scratch_ledger(int                     device,
                                       size_t                  chunk_cap,
                                       host_scratch_ledger **  ledger,
                                       host_scratch_zone_ops * ops);

// The begin entry's release of `device`'s marked SCRATCH chunks for `owner`
// (unified_cache::host_scratch_begin_release). Returns the chunks released; 0 when the device has no cache.
size_t unified_cache_host_scratch_begin_release(int device, uint64_t owner);

// One step of `owner`'s SCRATCH transaction on `device`'s cache (unified_cache::host_scratch_trial). Returns the chunks
// the step moved; 0 when the device has no cache.
size_t unified_cache_host_scratch_trial(int device, host_scratch_trial_op op, uint64_t owner, uint32_t n_ubatch);

// The owner's end on `device`, before its backend context is deleted (§4.4 "Every withdrawn chunk has an owner and a
// bounded release"): a transaction the owner left open is returned first, then unified_cache::host_scratch_owner_end
// releases its empty marked chunks and orphans the rest. Returns the chunks released; 0 when the device has no cache.
size_t unified_cache_host_scratch_owner_end(int device, uint64_t owner);

// The owner-boundary check (§4.4 "Each lifetime keeps a leak check at its owner's boundary", §M57 (b)): every live
// registry row with this lifetime and owner prints `[HOST-ZONE] leaked <lifetime> record: ...` at WARN, and under
// GGML_SYCL_STRICT_LEASES=1 the check aborts once every line has printed. The rows are copied under the registry
// mutex and reported after it is released. Returns the number of leaked rows.
size_t unified_cache_host_zone_owner_check(alloc_lifetime lifetime, alloc_owner_ref owner);

[[deprecated("use unified_allocate() with must_host_pinned + use_pinned_pool instead")]] void *
     unified_cache_host_zone_alloc(host_zone_id zone, size_t size, size_t alignment = 64);

// Split by semantics, mirroring unified_cache::host_zone_boundary_check() /
// host_zone_reclaim() — see those doc comments. SCRATCH/STAGING (liveness
// checkpoint, real reclaim already happened per-allocation) vs. KV (real
// bulk reclaim, out of this epic's scope).
void unified_cache_host_zone_boundary_check(host_zone_id zone);
void unified_cache_host_zone_reclaim(host_zone_id zone);

// Sub-allocate from a VRAM zone (ONEDNN, RUNTIME, KV scratchpads).
// Returns nullptr if the zone is full or the arena is inactive.
void * unified_cache_zone_alloc(int device_id, vram_zone_id zone, size_t size, size_t align = 256);
// Owning exact-handle variant. Unlike the compatibility raw API above, this
// registers the allocation for unified_free() and returns its allocator-minted
// id/generation/zone/offset/extent atomically.
bool unified_cache_zone_allocate(int device_id, vram_zone_id zone, size_t size, alloc_handle * out,
                                 size_t align = 256);
// Intrusive counterpart for owner-first callers. The control and exact
// registry identity exist before the zone pointer can escape.
// `purpose` names the request on the zone's use line (alloc_request::zone_purpose).
allocation_result unified_cache_zone_allocate_owner(int          device_id,
                                                    vram_zone_id zone,
                                                    size_t       size,
                                                    size_t       align   = 256,
                                                    const char * purpose = nullptr) noexcept;

// Free a sub-allocation from a VRAM zone (TLSF reclaim). Returns false when
// exact allocation authority still has an independently admitted lease.
bool unified_cache_zone_free(int device_id, vram_zone_id zone, void * ptr);

// Real bulk reclaim of a VRAM zone (TLSF coalescing — all sub-allocations
// become free), used on-demand for KV/RUNTIME (out of this epic's scope).
// See unified_cache::zone_reclaim()'s doc comment.
void unified_cache_zone_reclaim(int device_id, vram_zone_id zone);

// Liveness/audit checkpoint for ONEDNN/SCRATCH -- see
// unified_cache::zone_boundary_check()'s doc comment. Reserved for tests and
// any future external caller that needs to check a zone without asserting
// which one in advance; production code today calls the member directly
// from inside reserve_onednn_scratch() / arena_reset().
void   unified_cache_zone_boundary_check(int device_id, vram_zone_id zone);
void   unified_cache_reset_model_weight_entries(int                 device_id,
                                                weight_reclaim_mode mode = weight_reclaim_mode::LOAD_BOUNDARY);
// Model lifetime fan-out over every device's cache (llama.cpp-0qlw).
void   unified_cache_set_live_model_mask(uint32_t mask);
bool   unified_cache_note_model_load_abort(uint64_t load_txn_id) noexcept;
void   unified_cache_note_model_load_end(uint32_t slot, uint64_t load_txn_id);
size_t unified_cache_release_model_slot(uint32_t slot);
size_t unified_cache_host_zone_used(host_zone_id zone);
size_t unified_cache_host_zone_capacity(host_zone_id zone);
size_t unified_cache_host_zone_largest_free_block(host_zone_id zone);

// Query actual L0 free VRAM (with safety margin).
size_t unified_cache_available_device(int device_id);

// Query budget headroom (budget_ - used_).
size_t unified_cache_available_budget(int device_id);

// === Phase 4: Pre-allocated MoE Inference Buffers ===
// Pre-allocate device buffers for MoE dispatch at model/context init time
// instead of on-demand during inference.  This eliminates malloc_device calls
// during graph_compute_impl, preventing DEVICE_LOST from OOM.

// Model parameters needed to size MoE buffers.
struct moe_buffer_params {
    int     n_experts     = 0;    // Total experts per layer (e.g. 128)
    int     n_expert_used = 0;    // Experts selected per token (e.g. 4)
    int     max_batch     = 512;  // Max tokens per batch (PP max)
    int     n_moe_layers  = 0;    // Number of MoE layers (for sizing)
    int     n_moe_tensors = 0;    // MoE tensors per layer (gate/up/down = 3)
    int64_t n_embd        = 0;    // Embedding dimension (for IDs sizing)
};

// Pre-allocated MoE inference buffers for a single device.
// All stored memory state is held by mem_handles; getters resolve raw pointers
// only for immediate kernel/memcpy ABI use.
struct moe_inference_buffers {
    // Expert pointer tables: one per MoE tensor (gate/up/down * n_layers).
    // Each table is n_experts * sizeof(void*) bytes.
    std::shared_ptr<mem_handle> expert_ptr_tables_handle;
    int                         n_tables         = 0;  // n_moe_layers * n_moe_tensors
    size_t                      table_bytes      = 0;  // Bytes per table (n_experts * sizeof(void*))
    bool                        tables_on_device = false;

    // MoE IDs device staging buffer.
    // Size: max(n_expert_used * max_batch * sizeof(int32_t)) across all layers.
    // A single shared buffer is sufficient because MoE layers execute sequentially.
    std::shared_ptr<mem_handle> ids_staging_handle;
    size_t                      ids_staging_bytes = 0;
    bool                        ids_on_device     = false;

    // Compact selected-row pointer list for MoE MMVQ dispatch.
    // Size: max(n_expert_used * max_batch * sizeof(void*)).
    // A single shared buffer is sufficient because MoE layers execute
    // sequentially on a device queue.
    std::shared_ptr<mem_handle> compact_ptrs_handle;
    size_t                      compact_ptrs_bytes = 0;
    bool                        compact_on_device  = false;

    // Optional device-side missing flag used by validation/fallback builders.
    std::shared_ptr<mem_handle> compact_missing_handle;
    size_t                      compact_missing_bytes     = 0;
    bool                        compact_missing_on_device = false;

    // True if buffers have been allocated.
    bool initialized = false;
};

// Pre-allocate MoE inference buffers for a device.
// Call during moe_hybrid_init_once() with the params the plan's MoE CONTROL layout gives.
// The buffers are the RUNTIME zone's planned CONTROL term: each comes from unified_alloc with the CONTROL role as a
// device request in the RUNTIME zone that a miss refuses by name (never the host, never outside the zones), and a
// refusal is not retried elsewhere. Returns false only when device_id is out of range or the expert pointer tables
// cannot be allocated: an IDs-staging, compact-pointer or compact-missing-flag buffer that cannot be allocated is
// logged and left unset, and the call still returns true.
bool moe_preallocate_inference_buffers(int device_id, const moe_buffer_params & params);

// Get the pre-allocated MoE buffers for a device.
// Returns nullptr if not initialized.
const moe_inference_buffers * moe_get_inference_buffers(int device_id);

// Get a specific expert pointer table by index.
// Returns the device pointer for table[table_index], or nullptr if invalid.
void * moe_get_expert_ptr_table(int device_id, int table_index);

// Get the shared MoE IDs staging buffer.
// Returns nullptr if not pre-allocated or if needed_bytes exceeds the pre-allocated size.
void * moe_get_ids_staging(int device_id, size_t needed_bytes);

// Get the shared compact selected-row pointer list.
// Returns nullptr if not pre-allocated or if needed_bytes exceeds capacity.
void * moe_get_compact_ptrs(int device_id, size_t needed_bytes);

// Get the shared compact-list missing flag.
int * moe_get_compact_missing_flag(int device_id);

// Free all pre-allocated MoE buffers for a device. The cache's release of the last model calls it once no model is
// live and the device work is done; a zoned block kept past that point would hold the arena.
void moe_free_inference_buffers(int device_id);

// === Direct Staging API — Free-Standing Wrappers ===
// Route to the unified_cache for the given device.

direct_stage_result unified_cache_direct_stage_weight(int                  device_id,
                                                      ggml_sycl_cache_id   key,
                                                      const void *         src,
                                                      size_t               src_size,
                                                      size_t               dst_size,
                                                      ggml_layout_mode     layout,
                                                      cache_layout_fill_fn fill_fn,
                                                      const void *         fill_ctx,
                                                      sycl::queue *        queue,
                                                      mem_handle *         out_handle = nullptr);

direct_stage_result unified_cache_direct_stage_expert(int                  device_id,
                                                      ggml_sycl_cache_id   key,
                                                      const void *         src,
                                                      size_t               src_size,
                                                      size_t               dst_size,
                                                      ggml_layout_mode     layout,
                                                      cache_layout_fill_fn fill_fn,
                                                      const void *         fill_ctx,
                                                      sycl::queue *        queue,
                                                      mem_handle *         out_handle = nullptr,
                                                      const mem_handle &   src_owner  = {});

direct_stage_result unified_cache_direct_stage_expert_tensor(int                                     device_id,
                                                             const std::vector<ggml_sycl_cache_id> & keys,
                                                             const void *                            src,
                                                             size_t                                  src_size,
                                                             size_t                                  expert_dst_size,
                                                             ggml_layout_mode                        layout,
                                                             cache_layout_fill_fn                    fill_fn,
                                                             const void *                            fill_ctx,
                                                             sycl::queue *                           queue,
                                                             std::vector<mem_handle> * out_handles = nullptr);

const weight_entry * unified_cache_lookup_weight(int device_id, ggml_sycl_cache_id key);

const weight_entry * unified_cache_lookup_expert(int device_id, ggml_sycl_cache_id key);

// The external headroom that unified_cache_get_budget_info() / the budget
// authority below withhold, on top of a device's raw total VRAM, before
// any caller-supplied budget percentage is applied (llama.cpp-o3h1). NOT
// something unified_cache::arena_reserve() separately applies or mirrors
// -- corrected by the quality review (final batch, F3): arena_reserve()
// no longer computes any external-headroom composition of its own at all
// (see its own comment on its budget_bytes parameter); the whole point of
// this function is that headroom is baked into budget_bytes by
// compute_vram_budget_authority() below, ONCE, before arena_reserve() ever
// runs. Composes arena_default_external_headroom()'s own term with the
// oneDNN batched-pipeline-aware floor from vram-headroom.hpp, honoring the
// GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB env override -- not just the
// first term, which under-estimates on large devices where the pipeline-
// aware 6% term (uncapped) exceeds the other term's 2 GiB cap. The pipeline
// flag is conservatively assumed true (this function runs before that flag
// is decided for the current model), which can only raise, never lower, the
// result.
//
// Used by compute_vram_budget_authority() below (the single budget authority)
// so the maximum withholding is baked into budget_bytes before any caller
// ever sees it -- a high GGML_SYCL_VRAM_BUDGET_PCT can no longer tell the
// placement planner it may pack weights/experts closer to the device's
// edge than this leaves room for (llama.cpp-o3h1).
size_t unified_cache_max_external_headroom(size_t device_total_vram);

// llama.cpp-o3h1: THE single source of truth for GGML_SYCL_VRAM_BUDGET_PCT and
// external-headroom arithmetic. See compute_vram_budget_authority()'s doc
// comment in unified-cache.cpp for the full rationale and the six sites this
// consolidates. Most callers should prefer reading the published result off
// an existing device's unified_cache instance (budget_pct()/base_budget()/
// external_headroom()/authority_base_mem()) over calling this function fresh
// -- but be aware a cache CAN exist with those getters unresolved (default
// values, never actually computed by this function) if it was constructed
// via the set_unified_cache_budget() override path rather than the normal
// auto-calculate one; check unified_cache::authority_resolved() before
// trusting them, or prefer ggml_sycl_device_budget_authority(device, ...)
// below, which does that check and falls back to calling this function
// fresh automatically (quality review final batch, F2/F4).
struct vram_budget_authority {
    int    budget_pct        = 100;  // resolved GGML_SYCL_VRAM_BUDGET_PCT
    size_t base_mem          = 0;    // host-unified-adjusted device total
    size_t external_headroom = 0;    // unified_cache_max_external_headroom(base_mem)
    size_t budget_bytes      = 0;    // min(base_mem*pct/100, free_floored) - external_headroom, floored at 0
    // The free reading that caps the budget, rounded down to a 64 MiB grid so that run-to-run jitter of the driver's
    // figure does not move the plan; a reading below one step is kept as it is, and 0 means no reading (no cap).
    // Set by compute_vram_budget_authority() only: a budget read off a live cache leaves it 0.
    size_t free_floored      = 0;
    // The reading free_floored was taken from: the hint's reading at init when it has one, else the caller's free
    // figure. Set with free_floored, so the log states the figure that was rounded, whichever caller supplied it.
    size_t free_reading      = 0;
};

// llama.cpp-o3h1 quality review (final batch, F2/F4): the shared entry
// point every reader of a device's VRAM budget should call, instead of
// each duplicating "does a cache exist for this device, and was its
// authority actually resolved? read it : else compute fresh" (four sites
// did before this extraction: ggml-sycl.cpp's compute_vram_budget_for_plan,
// its multi-GPU placement path, ggml_backend_sycl_device_get_memory, and
// this file's unified_cache_get_budget_info -- they also disagreed on
// default_pct, which stays a parameter here rather than a hardcoded
// default so that disagreement remains visible and each caller's own
// intent is preserved, not silently unified). `total_mem`/`free_mem` are
// deliberately caller-supplied, not queried internally: every existing
// call site already queries device memory for its own purposes before
// reaching this point, and querying it a second time here would be
// redundant. Does not log -- callers that want a WARN on the "no resolved
// authority" fallback (some do, some deliberately don't, see each call
// site) log it themselves before calling this.
vram_budget_authority ggml_sycl_device_budget_authority(int device, size_t total_mem, size_t free_mem,
                                                         int default_pct);

// The same answer as ggml_sycl_device_budget_authority() above, but never
// constructs a cache: a device with none yet (e.g. a hidden GPU the planner
// did not register) gets the fresh computation. For callers that only need
// to READ a device's budget identity, where creating a cache as a side
// effect would be wrong.
vram_budget_authority ggml_sycl_device_budget_authority_existing(int    device,
                                                                 size_t total_mem,
                                                                 size_t free_mem,
                                                                 int    default_pct);

vram_budget_authority compute_vram_budget_authority(bool   host_unified,
                                                    size_t total_mem_in,
                                                    size_t free_mem_in,
                                                    size_t free_vram_at_init_in,
                                                    int    default_pct);

// === Raw allocation primitives (unified-cache.cpp owns all sycl::malloc/free calls) ===
// These are the ONLY functions allowed to call sycl::malloc_device/host or sycl::free.
// All other code must route through these or the higher-level unified_alloc/unified_cache_allocate.
void * unified_cache_raw_malloc_device(size_t size, const sycl::queue & queue);
void * unified_cache_raw_malloc_host(size_t size, const sycl::queue & queue);
void * unified_cache_raw_malloc_host(size_t size, const sycl::context & ctx);
bool   unified_cache_raw_free_device(void * ptr, const sycl::queue & queue);

// === Counter dump (GGML_SYCL_COUNTER_DUMP=1) ===
//
// Every counter below counts whether or not the dump is armed, and the table,
// the printer and every registration compile into the ggml-sycl library with
// no GGML_SYCL_PRIVATE_TESTING gate: that macro is defined only on test
// targets, so a counter behind it would never print in llama-cli,
// llama-completion, llama-server or llama-bench. An increment may sit under a
// build switch (the onednn_* counters' under GGML_SYCL_DNNL); a registration
// never does. scripts/check-sycl-counter-dump.py gates both facts.
//
// The two lists are the dump's fixed field list and snapshot list, in print
// order. A field prints on every tree from the step that registered it, zeros
// included, until its retiring step; the gate carries each entry's lands and
// retired step. Add a new entry here and in the gate together.
//
// A keyed counter (a cohort, a site, a ticket) prints its unlabelled total in
// the fixed list and one `name=<counter>{<key>}` line per key that has counted.
//
// moe_table_reach_zero_gpu_expert is the one counter whose total is a SUM OF NOTES: a reach is noted at
// the callee's ensure site and again at each caller above it, so the total double-counts a reach that
// came through a caller. Its reach count is the `ensure:` keys (one per ensure_moe_ptr_table call site);
// the `update:` and `upload:` keys say which caller it came through. It also evaluates only in an armed
// run, so it prints not_captured unless the report flag read armed.
#define GGML_SYCL_DUMP_COUNTERS(X)            \
    X(ext_alloc_count)                        \
    X(ext_alloc_arena)                        \
    X(zone_cascade_miss)                      \
    X(zone_unconverted_miss)                  \
    X(zone_plan_refusal)                      \
    X(refusal_unattributed)                   \
    X(refusal_late)                           \
    X(onednn_scratchpad_over_plan_declined)   \
    X(late_term_shrink_admitted)              \
    X(arena_policy_refusal)                   \
    X(stream_dma_non_device_arrivals)         \
    X(onednn_pp_record_mode_acquires)         \
    X(set_rows_stage_arrivals)                \
    X(set_rows_stage_record_mode_acquires)    \
    X(load_row_op_time_arrivals)              \
    X(onednn_sdpa_admitted)                   \
    X(onednn_sdpa_executed)                   \
    X(onednn_sdpa_fallback_after_admit)       \
    X(moe_table_reach_zero_gpu_expert)        \
    X(onednn_graph_compile_live_draws)        \
    X(onednn_graph_callback_unmarked_mallocs) \
    X(onednn_fa_plan_calls)                   \
    X(onednn_graph_mask_declined)             \
    X(onednn_graph_route_declined)            \
    X(onednn_graph_decline_at_entry)          \
    X(onednn_graph_scratch_barrier_failed)

// A byte figure an arm scores that is not a counter: captured at a named point
// and printed at exit after the key lines as `name=<figure>@<point>`. An entry
// whose point was never reached prints the value `not_captured`.
//   first_decode  the entry of the device's first graph_compute whose batch is
//                 one token, captured once
//   context_txn   the commit of the device's last context transaction
//   last_load_end the end of the device's last model load, one entry per live
//                 model keyed load_1 and load_2 by load order
#define GGML_SYCL_DUMP_SNAPSHOTS(X)                                                            \
    X(zone_available_weight_first_decode, "zone_available{WEIGHT}@first_decode")               \
    X(zone_largest_free_weight_first_decode, "zone_largest_free{WEIGHT}@first_decode")         \
    X(zone_available_runtime_context_txn, "zone_available{RUNTIME}@context_txn")               \
    X(zone_largest_free_runtime_context_txn, "zone_largest_free{RUNTIME}@context_txn")         \
    X(zone_capacity_onednn_context_txn, "zone_capacity{ONEDNN}@context_txn")                   \
    X(onednn_pp_a_bytes_context_txn, "onednn_pp_a_bytes@context_txn")                          \
    X(weight_host_tiered_bytes_load_1, "weight_host_tiered_bytes{load_1}@last_load_end")       \
    X(weight_host_tiered_bytes_load_2, "weight_host_tiered_bytes{load_2}@last_load_end")       \
    X(weight_planned_device_bytes_load_1, "weight_planned_device_bytes{load_1}@last_load_end") \
    X(weight_planned_device_bytes_load_2, "weight_planned_device_bytes{load_2}@last_load_end") \
    X(weight_live_bytes_last_load_end, "weight_live_bytes@last_load_end")

// The enumerator lists are one object-like macro each, defined and undefined OUTSIDE the braces, so the enum body is a
// single identifier: the static-storage audit's parser proves that shape, and fails closed on a macro call (or a
// directive) between the braces (llama.cpp-y8w5).
#define GGML_SYCL_DUMP_COUNTER_ENUM(name)  name,
#define GGML_SYCL_DUMP_COUNTER_ENUMERATORS GGML_SYCL_DUMP_COUNTERS(GGML_SYCL_DUMP_COUNTER_ENUM) COUNT
enum class dump_counter : uint8_t { GGML_SYCL_DUMP_COUNTER_ENUMERATORS };
#undef GGML_SYCL_DUMP_COUNTER_ENUMERATORS
#undef GGML_SYCL_DUMP_COUNTER_ENUM

#define GGML_SYCL_DUMP_SNAPSHOT_ENUM(id, printed) id,
#define GGML_SYCL_DUMP_SNAPSHOT_ENUMERATORS       GGML_SYCL_DUMP_SNAPSHOTS(GGML_SYCL_DUMP_SNAPSHOT_ENUM) COUNT
enum class dump_snapshot : uint8_t { GGML_SYCL_DUMP_SNAPSHOT_ENUMERATORS };
#undef GGML_SYCL_DUMP_SNAPSHOT_ENUMERATORS
#undef GGML_SYCL_DUMP_SNAPSHOT_ENUM

// Lock-free, relaxed; safe under any caller's lock. `dev` is the in-process
// index after ONEAPI_DEVICE_SELECTOR filtering; an index outside the table is
// ignored. add_key also adds to the total, so the two cannot drift.
void unified_cache_dump_counter_add(dump_counter counter, int dev, uint64_t n = 1) noexcept;
void unified_cache_dump_counter_add_key(dump_counter counter, int dev, const char * key, uint64_t n = 1) noexcept;
void unified_cache_dump_snapshot_set(dump_snapshot snapshot, int dev, uint64_t value) noexcept;
// Captures only the first time per device (the first_decode point).
void unified_cache_dump_snapshot_set_once(dump_snapshot snapshot, int dev, uint64_t value) noexcept;
// Back to not_captured: a point that no longer holds (load_2 once only one model is live).
void unified_cache_dump_snapshot_clear(dump_snapshot snapshot, int dev) noexcept;
// True until set_once has claimed the entry on `dev`, so a once-only capture can skip its reads.
bool unified_cache_dump_snapshot_pending(dump_snapshot snapshot, int dev) noexcept;

// The points a zone figure is captured at. FIRST_DECODE: the entry of the device's first graph_compute
// whose batch is one token (WEIGHT free and largest-free, captured once). CONTEXT_TXN: the commit of a
// context transaction (RUNTIME free and largest-free, ONEDNN capacity, overwritten at each commit).
// Nothing is captured while the device has no arena, so the entry stays not_captured rather than 0.
enum class dump_point : uint8_t { FIRST_DECODE, CONTEXT_TXN };
void unified_cache_dump_capture_zone_figures(int dev, dump_point point) noexcept;

// Recorded once by the report sites' per-process armed flag (ggml_sycl_dump_report_armed) when it first
// reads the environment. A counter evaluated only in an armed run (moe_table_reach_zero_gpu_expert, whose
// zero test walks the plan per call) prints value=not_captured unless that flag read armed, so a 0 from a
// process that never evaluated it cannot read as a measured 0.
void unified_cache_dump_note_armed(bool armed) noexcept;

// Draws the oneDNN Graph allocator callback has made and not yet freed, process-wide. The SDPA compile
// brackets it so a draw that outlives compile() is counted (onednn_graph_compile_live_draws).
int64_t unified_cache_onednn_graph_live_draws() noexcept;

#if GGML_SYCL_DNNL
// llama.cpp-jwjz: unified_cache::onednn_graph_scratch_direct_cap() for the cache the oneDNN Graph
// allocator callback resolves for `device_id`. A device with no cache yet reports the allocator's
// unplanned default.
size_t unified_cache_onednn_graph_scratch_direct_cap_bytes(int device_id);
#endif

// === G0 report lines (GGML_SYCL_COUNTER_DUMP=1) ===
//
// A figure G0 reads that is a line at its instant rather than a counter or a snapshot entry. Each
// prints as `[SYCL-REPORT] <kind> key=value ...` on stderr, only while the dump is armed, and never
// takes part in the counter table or its gate. The kinds, and where each is produced:
//   landing         ggml_backend_sycl_buffer_publish: one per backend buffer, with the path that took it
//   zone_figures    capacity, used, free and largest-free of one zone, read under its group mutex: the
//                   RUNTIME and SCRATCH rooms after each backend buffer, the ONEDNN room after each load
//   row73_own_alloc ggml_sycl_ensure_moe_ptr_table's own-allocation fallback, with the table_index
//   arm_a_kernel    ggml_sycl_dispatch_mul_mat_kernel: the kernel the selector chose for the LM head
//                   (output.weight), with its type and ne11, the layout the operand was MATERIALIZED in
//                   (src0_layout, from its handle) beside the layout the kernel consumes
//                   (kernel_layout), and layout_mismatch=1 when the two differ (the l9i1 shape); once
//                   per distinct reading
//   planned_host    unified_cache_dump_capture_load_end: the plan's own weight_host_bytes, once per load
//                   (host-tiered bytes are plan-wide, never credited to each device)
//   moe_zero_gpu_expert_tensors
//                   unified_cache_dump_capture_load_end: per device, the plan's MoE tensors and how many
//                   of them have zero GPU-executed experts there (G0's VOID test for the preload arm)
bool unified_cache_dump_report_enabled() noexcept;
void unified_cache_dump_report(const char * text) noexcept;
// Prints `text` the first time `key` is seen on this process, nothing after; false once the table of
// 64 keys is full, so a flood of distinct readings is bounded rather than silent: the first key refused
// prints one `[SYCL-REPORT] (report-once-full)` line while the dump is armed.
bool unified_cache_dump_report_once(const char * key, const char * text) noexcept;
void unified_cache_dump_report_zone_figures(int dev, const char * point, vram_zone_id zone) noexcept;
// Recorded once by ggml_sycl_init, the post-selector count; the printer's loop
// and its `end` line read it, never a query at exit.
void unified_cache_dump_set_device_count(int device_count) noexcept;
// Registered with std::atexit; prints only when GGML_SYCL_COUNTER_DUMP=1.
void unified_cache_test_counter_dump();

// The raw exit's accounting, split out of unified_cache_raw_malloc_device so a host test can run it
// without a device. Counts ext_alloc_count, and ext_alloc_arena while the device's arena is active;
// under GGML_SYCL_EXT_ALLOC_TRACE=1 also prints the [EXT-ALLOC] line.
void unified_cache_note_raw_exit(int dev, size_t size) noexcept;
// Sets the arena-active mirror the raw exit reads, without an arena, for a host test.
void unified_cache_dump_arena_active_for_testing(int dev, bool active) noexcept;

uint64_t unified_cache_dump_counter_for_testing(dump_counter counter, int dev) noexcept;
uint64_t unified_cache_ext_alloc_count_for_testing(int dev) noexcept;
uint64_t unified_cache_ext_alloc_arena_count_for_testing(int dev) noexcept;
uint64_t unified_cache_zone_cascade_miss_count_for_testing(int dev) noexcept;
uint64_t unified_cache_zone_unconverted_miss_count_for_testing(int dev) noexcept;
uint64_t unified_cache_zone_plan_refusal_count_for_testing(int dev) noexcept;

// The one chokepoint for a forbid refusal: called where unified_alloc refuses a
// request whose preferred zone could not hold it. It classifies the miss by the
// request alone (cascade_step, unconverted_ticket, else terminal), counts it,
// and prints its line under GGML_SYCL_EXT_ALLOC_TRACE=1 only; it changes no
// outcome -- the caller still returns its own refusal. It takes only a counter
// table's leaf spin lock, and under the trace the dedupe table's; it reads the
// zone's atomic `used` and fixed capacity through `cache` (null prints no
// figures), never the allocator's free-space figures, which need the zone's
// group mutex that a refusal does not hold.
void unified_cache_zone_refusal(const alloc_request & req,
                                vram_zone_id          zone,
                                size_t                bytes,
                                const unified_cache * cache) noexcept;

// === Shutdown API ===

// Shutdown the unified cache system before SYCL runtime destruction
// Call this during ggml_backend_sycl_free() to avoid static destruction order issues
// After calling this, the cache destructors will skip sycl::free() calls
bool shutdown_unified_cache();
bool unified_cache_shutdown_state_clean() noexcept;
bool unified_cache_shutdown_owner_census_for_test(uint64_t out[4]) noexcept;
bool unified_cache_shutdown_runtime_alloc_census_for_test(uint64_t out[8]) noexcept;
bool unified_cache_shutdown_allocation_control_census_for_test(uint64_t out[3]) noexcept;
// The live bytes the runtime-allocation registry holds under `role` on `device` (llama.cpp-th32 T1b), written to
// *out. Unconditional like the census accessors beside it, so a vehicle test that links libllama can read it through
// ggml_backend_sycl_role_bytes_for_testing. Returns false, with *out zero, when the device has no cache or the
// arguments are invalid: the reading is VOID, never a zero that could be mistaken for "nothing allocated".
bool unified_cache_role_bytes_for_testing(int device, alloc_role role, uint64_t * out) noexcept;
#if defined(GGML_SYCL_PRIVATE_TESTING)
// The free hook: a teardown reads one free as refused by the device, the free it tries once it has freed exactly
// `freed_chunks` of its chunks (0 fails the first free, before any chunk is freed, and 1 fails the free after the first
// chunk was freed). The teardown that tries that free consumes the hook. One that stops before it, at a refusal before
// the free loop or at a leased chunk before any chunk is freed, leaves it armed.
void unified_cache_test_fail_next_arena_free(size_t freed_chunks);
// The drain hook: the next teardown that reaches its wait for the leases on its retired authorities reads that wait as
// timed out, and consumes the hook. A teardown that refuses before it closes the arena never reaches the wait and
// leaves the hook armed.
void unified_cache_test_fail_next_arena_drain();
// Disarms both hooks above. A test that arms one calls this when it is done, so a hook no teardown reached cannot fire
// in a later teardown or in the cache's destructor.
void unified_cache_test_disarm_arena_teardown_failures();
void unified_cache_test_fail_next_shutdown_clean();
// How long a settle waits for its drains, and a teardown for the leases on its retired authorities and on each chunk
// (5000 ms unless set). A test that sets it puts it back when it is done.
void unified_cache_test_set_arena_drain_timeout_ms(uint32_t timeout_ms);
void unified_cache_test_pause_zone_settle(bool pause);
bool unified_cache_test_zone_settle_reached();
bool unified_cache_test_arena_destroy_closing_reached();
// Whether the per-device cache map holds an entry for the device; creates nothing.
bool unified_cache_test_cache_exists(int device);
// Sets the device total the raw-allocation gates read for `device`; 0 reads the driver's figure again.
void unified_cache_test_set_raw_gate_device_total(int device, size_t bytes);

// How often a raw-allocation gate read its figure for `device`, which walks the runtime registry each time; 0 for a
// device out of range.
uint64_t unified_cache_test_raw_gate_reads(int device);
// Called from cache destruction once arena_destroy() has returned, with the
// members the cache still holds then. Pass nullptr to remove it.
using unified_cache_test_destroy_observer = void (*)(int device, ggml_sycl_arena_backing_type backing,
                                                     bool zone_backed);
void unified_cache_test_set_destroy_observer(unified_cache_test_destroy_observer observer);
// Plants the STORAGE decline record's mutant (th32 §3.3): with `on`, every plan prints its declines, as with no record.
void unified_cache_test_lazy_decline_every_plan(bool on);
#endif
#ifdef GGML_SYCL_ALLOCATOR_TRANSACTION_TESTING
// Private direct-source fixture seam; never compiled into the ordinary backend DSO.
void unified_cache_test_fail_next_arena_registry_commit();
void unified_cache_test_pause_arena_registry_commit(bool pause);
bool unified_cache_test_arena_registry_commit_reached();
#endif
void prepare_unified_cache_for_module_use() noexcept;
void rollback_unified_cache_module_use() noexcept;

// Returns true if SYCL runtime teardown has begun (atexit handler fired).
// Used by ExpertCache/ExpertPrefetcher to skip sycl::free() during static destruction.
bool ggml_sycl_is_shutting_down();

// GGML_SYCL_STRICT_LEASES=1, read once: the one switch that turns an
// ownership, lifetime or plan defect -- a leaked lease, a [CONTEXT-PLAN-BUG]
// -- into an abort instead of a WARN. Each family keeps its own log tag.
bool ggml_sycl_strict_enabled();

// The device's backing kind. Resolves the cache through the creating getter, so
// the value exists before any plan; a device with no cache is a plan defect
// (NONE, or an abort under strict).
ggml_sycl_arena_backing_type ggml_sycl_arena_backing(int device);

// The device's zones have backing and zone routing applies. Never creates a
// cache: a device with none has no zones.
bool ggml_sycl_device_has_zones(int device);

// The device's compute-arena size: the one source for what the model load
// reserves in the SCRATCH zone and for what the load-time probe (stage (a))
// sizes the compute chunks against.  k_zone_scratch_unplanned_bytes (128 MB), or GGML_SYCL_COMPUTE_ARENA_MB
// (0 turns the reservation off).  It is what every SCRATCH zone holds; the zone ensure plans more for a load without
// flash attention (zone_scratch_default_bytes).  `named`, when given, says whether the variable
// named the size.  A second reader of that variable is a second source for one
// fact; gate 36 pins that there is none.  moua's accessor of this
// name replaces this definition.
size_t ggml_sycl_compute_arena_bytes(int device, bool * named = nullptr);

// (ExpertPlacementTable removed — the cache IS the placement.
//  Use is_expert_resident() / get_expert_device_ptr() for residency,
//  get_expert_popularity_rank() for the planner's expert order.)

}  // namespace ggml_sycl

// === Cross-module Budget Queries ===
// These functions are defined in ggml-sycl.cpp but called from unified-cache.cpp
// to query tensor inventory state for budget calculations.

// Get the total model size from tensor inventory (for budget calculations)
size_t ggml_sycl_get_model_size();

// Get MoE expert memory breakdown (for budget calculations)
void ggml_sycl_get_moe_info(size_t * expert_total_bytes, int * n_expert, int * n_expert_used);

#endif  // GGML_SYCL_UNIFIED_CACHE_HPP

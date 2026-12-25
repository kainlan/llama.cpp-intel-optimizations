//
// Planner-owned admission for the PP MoE oneDNN device scratch ring.
//
// The planner publishes per-slot byte sizes and a ring depth for the PP MoE
// oneDNN staging ring, and the RUNTIME zone is sized from exactly those
// numbers. Until this module existed the executor asked the unified cache for
// `max(planned, required)` -- so a batch wider than the plan silently enlarged
// a zone that had already been budgeted, and the plan stopped being a cap at
// the first shape nobody predicted. On GPT-OSS layer 0 that is one 15.8 MiB
// FP16 expert matrix planned against a 32-expert request of 506.25 MiB.
//
// Planned dimensions are HARD CEILINGS. An over-plan request is REFUSED with a
// stable typed reason; it is never clamped, never rounded down, and never
// satisfied by growing the reservation. The caller's job on refusal is to pick
// an already-planned route, which is why every reason has a name that reaches
// a log.
//
// This header is deliberately dependency-free, for the same reason
// moe-control-plan.hpp and zone-sizing.hpp are: the policy is pure, so it can
// be unit-tested on a host with no GPU, no SYCL runtime and no backend library
// (see tests/test-moe-scratch-admission.cpp). unified-cache.hpp includes it so
// the backend and the executor share one definition of the cap.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ggml_sycl {

// Why a scratch request was refused. The names are part of the contract: they
// are what `reject_batched` reports and what the source-contract gate keys off,
// so a refusal is always attributable to one predicate rather than to "the
// batch did not run".
enum class pp_moe_onednn_scratch_admission_reason : uint8_t {
    ALLOWED = 0,
    MISSING_PLAN,     // the planner published nothing for this device
    INVALID_REQUEST,  // a zero dimension, or a size that cannot be aligned
    WEIGHT_CAP,
    ACTIVATION_CAP,
    OUTPUT_CAP,
    RING_CAP,
};

struct pp_moe_onednn_scratch_shape {
    size_t   weight_slot_bytes     = 0;
    size_t   activation_slot_bytes = 0;
    size_t   output_slot_bytes     = 0;
    uint32_t ring_depth            = 0;
};

// `allowed == false` defaults to MISSING_PLAN rather than ALLOWED so a caller
// that forgets to run the preflight and reads the struct anyway gets a refusal,
// not an admission.
struct pp_moe_onednn_scratch_admission {
    bool                                   allowed = false;
    pp_moe_onednn_scratch_admission_reason reason  = pp_moe_onednn_scratch_admission_reason::MISSING_PLAN;
};

// Slot sizes are rounded up to this granularity before the ring is built, so it
// is also the unit the cap is expressed in: a request that overruns the plan by
// one byte overruns it by one slot. `reserve_pp_moe_onednn_scratch` allocates
// the shape this module hands back, so the two cannot drift apart.
static constexpr size_t PP_MOE_ONEDNN_SCRATCH_SLOT_ALIGNMENT = 256;

// Round up to the slot alignment with the addition checked. Returns false and
// leaves *out untouched on overflow, so a caller that ignores the result cannot
// pick up a wrapped -- and therefore admissible-looking -- size.
bool pp_moe_onednn_checked_align_slot_bytes(size_t value, size_t * out);

// Rows the batched prompt executor's activation or output scratch can need for a micro-batch of `n_ubatch` rows,
// once it is laid out per GEMM group (moe-pp-pack.hpp). With used = min(n_expert_used, n_expert) and
// active = min(n_expert, n_ubatch * used), the experts that can hold a row:
//
//     min(2 * n_ubatch * used + 63 * active,  align64(n_ubatch) * active)
//
// First term: a group's members have at least half its head's rows, so padding to the head at most doubles a member,
// and rounding a slot up to 64 rows adds at most 63 per expert. Second term: the rectangle, every active expert
// padded to the busiest one, which is smaller for very few rows. Both terms rise with n_ubatch, so the bound never
// falls as the micro-batch grows and a largest fitting micro-batch can be searched for. It assumes what MUL_MAT_ID
// routing gives: a row's picks are distinct experts. Returns false, leaving *rows untouched, for a null output or
// for a micro-batch with no experts or none used; n_ubatch 0 needs 0 rows.
bool pp_moe_onednn_packed_rows_at(uint32_t n_ubatch, uint32_t n_expert, uint32_t n_expert_used, size_t * rows);

// The ring's activation and output slots at `n_ubatch` rows: the rows the packed scratch can need
// (pp_moe_onednn_packed_rows_at) times the bytes of one scratch row, rounded up to the slot alignment, every multiply
// and rounding checked. `activation_bytes_per_row` is one activation row of the widest expert (its input width in
// half floats); `output_bytes_per_row` one output row (its output width in floats). Returns false, leaving both
// outputs untouched, on overflow or when a non-empty micro-batch has no experts or none used. n_ubatch 0 sizes two
// empty slots. The ring's admission, the explicit micro-batch's room, the load-time publish and the cache's re-plan
// all size the slots here, so no two of them can size a slot differently.
bool pp_moe_onednn_slots_at(uint32_t n_ubatch,
                            uint32_t n_expert,
                            uint32_t n_expert_used,
                            size_t   activation_bytes_per_row,
                            size_t   output_bytes_per_row,
                            size_t * activation_slot_bytes,
                            size_t * output_slot_bytes);

// Aligns every byte dimension of `shape` into *out. Returns false on overflow.
bool pp_moe_onednn_align_scratch_shape(const pp_moe_onednn_scratch_shape & shape, pp_moe_onednn_scratch_shape * out);

// The full policy. `aligned_required` receives the shape that must actually be
// allocated when the answer is ALLOWED; it is untouched otherwise.
//
// BOTH shapes are aligned before they are compared, and the aligned PLAN is the
// ceiling. That is a deliberate correction to the branch this was salvaged
// from, which compared the aligned request against the RAW plan: because the
// ring physically allocates aligned slots, an unaligned planned size made
// `reserve_pp_moe_onednn_scratch` refuse its own plan -- the cap rejecting the
// shape it exists to authorise, which fails the whole PP MoE oneDNN path
// closed for a rounding artifact. `admit(planned, planned)` is ALLOWED for
// every non-degenerate plan, aligned or not, and the host test pins that.
pp_moe_onednn_scratch_admission pp_moe_onednn_preflight_scratch(const pp_moe_onednn_scratch_shape & planned,
                                                                const pp_moe_onednn_scratch_shape & required,
                                                                pp_moe_onednn_scratch_shape *       aligned_required);

// The same policy for callers that only need the verdict.
pp_moe_onednn_scratch_admission pp_moe_onednn_admit_scratch(const pp_moe_onednn_scratch_shape & planned,
                                                            const pp_moe_onednn_scratch_shape & required);

// The same cap for a node that stages no weight: the BF16 grouped prompt arm of MUL_MAT_ID (Inkling 2 Mini plan Task
// 24) reads each expert where it is loaded and uses only one ring slot's activation and output planes. The plan must
// still be whole (MISSING_PLAN otherwise), because the ring the arm claims is the one the plan sized, weight plane
// included; the request is the two byte counts, each nonzero (INVALID_REQUEST otherwise) and within its aligned plane
// (ACTIVATION_CAP, OUTPUT_CAP). pp_moe_onednn_preflight_scratch refuses a zero weight request, which is right for a
// node that dequantizes into the weight plane and wrong for one that stages none, so this entry point exists rather
// than a fake weight size.
pp_moe_onednn_scratch_admission pp_moe_onednn_admit_weightless_scratch(const pp_moe_onednn_scratch_shape & planned,
                                                                       size_t activation_bytes,
                                                                       size_t output_bytes);

const char * pp_moe_onednn_scratch_admission_reason_name(pp_moe_onednn_scratch_admission_reason reason);

// One-shot gate for the unconditional refusal warning.
//
// A refusal silently downgrades routing from the batched oneDNN fast path to a
// slower one, so it has to be visible at DEFAULT verbosity -- GGML_LOG_INFO is
// dropped below the default threshold, which is why the warning is WARN. But a
// misconfigured plan refuses on every dispatch of every layer of every token,
// so an unlatched WARN would bury the run in its own diagnostic. Each call site
// owns a function-local static latch: the first refusal is reported in full and
// the rest are silent, while the debug-gated per-dispatch traces still carry the
// detailed view.
class pp_moe_onednn_scratch_refusal_latch {
  public:
    pp_moe_onednn_scratch_refusal_latch()                                                        = default;
    pp_moe_onednn_scratch_refusal_latch(const pp_moe_onednn_scratch_refusal_latch &)             = delete;
    pp_moe_onednn_scratch_refusal_latch & operator=(const pp_moe_onednn_scratch_refusal_latch &) = delete;

    // True for the first caller only. Relaxed is sufficient: this orders
    // nothing but itself, and the exchange is already atomic.
    bool claim() { return !reported_.exchange(true, std::memory_order_relaxed); }

  private:
    std::atomic<bool> reported_{ false };
};

// Whether THIS refusal should be reported at WARN. The short circuit is the
// load-bearing part: an ADMITTED request must not touch the latch, or the first
// successful dispatch burns it and the first real refusal -- the one anybody
// needs to see -- goes unreported.
inline bool pp_moe_onednn_should_report_refusal(const pp_moe_onednn_scratch_admission & admission,
                                                pp_moe_onednn_scratch_refusal_latch &   latch) {
    return !admission.allowed && latch.claim();
}

// BEHAVIORAL CONTROL SEAM -- TEST-ONLY BY DESIGN. DO NOT DELETE AS DEAD CODE.
//
// Production runs the preflight straight-line at the top of
// unified_cache::reserve_pp_moe_onednn_scratch and at both executor call sites,
// which is what tests/test-sycl-pp-moe-scratch-admission-contract.py gates by
// source order. Source order proves where the call sits; it cannot prove that a
// REFUSAL reaches no lock and no allocator. This seam is how that is proven
// behaviorally: `on_admitted` stands in for every side effect the real
// reservation performs, and a refused shape must leave its counter at zero.
template <typename OnAdmitted>
inline bool pp_moe_onednn_reserve_if_admitted(const pp_moe_onednn_scratch_shape & planned,
                                              const pp_moe_onednn_scratch_shape & requested,
                                              pp_moe_onednn_scratch_admission &   admission,
                                              OnAdmitted &&                       on_admitted) {
    pp_moe_onednn_scratch_shape aligned_required;
    admission = pp_moe_onednn_preflight_scratch(planned, requested, &aligned_required);
    if (!admission.allowed) {
        return false;
    }
    return on_admitted(aligned_required);
}

// Where the ring for a runtime n_ubatch goes, and whether it is admitted. The
// runtime-context transaction decides this after it has admitted KV.
//
// The weight slot(s) stay in the RUNTIME zone. Each ubatch-scaled slot kind
// (activation, output; ring_depth copies of each) stays in the RUNTIME zone if
// it still fits there, larger kind first, and otherwise goes to the shared
// KV/weight zone. The KV-zone part is admitted only against what the zone has
// left once the admitted KV is placed, less a compute-buffer reserve. KV is
// admitted before this runs and nothing here moves it, so a larger micro-batch
// can never be the reason KV leaves VRAM.
//
// The reserve stands in for runtime consumers of the KV zone that no plan
// counts yet: compute buffers that land there at graph_reserve, which runs
// after the transaction (a RUNTIME miss tries raw device memory first, and
// reaches the KV zone only when that is refused; llama.cpp-23mk), and the
// flash-attention K/V conversion buffers. It applies only when some of the ring goes to the KV zone; a ring
// that fits the RUNTIME zone competes with none of them.
//
// Each KV-zone slot is one allocation, so free space in pieces cannot hold it.
// The whole KV-zone part must fit the zone's largest free block. The allocator
// reports that block's exact size, and the slots fit it together whenever their
// sum does: each is a multiple of the allocator's grain, a slot placed in that
// block is carved from its front and leaves the rest whole behind it, and a slot
// placed elsewhere leaves it untouched. The check is still not a guarantee,
// because the zone can change between the read and the reserve: another KV-zone
// tenant can allocate in between, and the read is not taken under the zone's
// allocator lock. A failed reserve refuses the ring, which the automatic -ub
// ladder treats as its ceiling, keeping its last accepted size.
//
// The KV-zone part is charged to the plan's VRAM, so it must also fit what the
// plan's VRAM budget leaves on the device once KV and the MMID pools are
// charged. The RUNTIME slots are not charged there and need no budget room.
struct pp_moe_onednn_ring_admission_inputs {
    size_t   kv_zone_available_bytes       = 0;  // KV bytes the device can still hold (live allocator figure)
    size_t   kv_admitted_bytes             = 0;  // KV the transaction admitted on this device
    size_t   compute_reserve_bytes_per_row = 0;  // KV-zone bytes held back per n_ubatch row
    size_t   runtime_available_bytes       = 0;  // RUNTIME zone free once the old ring is released
    size_t   kv_zone_largest_block_bytes   = std::numeric_limits<size_t>::max();  // largest free KV-zone block
    size_t   vram_budget_room_bytes        = std::numeric_limits<size_t>::max();  // budget left after KV + MMID
    size_t   weight_slot_bytes             = 0;
    // Bytes of one activation and of one output scratch row, and the expert counts the packed scratch's rows depend
    // on (pp_moe_onednn_slots_at).
    size_t   activation_bytes_per_row      = 0;
    size_t   output_bytes_per_row          = 0;
    uint32_t n_expert                      = 0;  // experts per layer
    uint32_t n_expert_used                 = 0;  // experts a row routes to
    uint32_t ring_depth                    = 0;
    uint32_t n_ubatch                      = 0;
};

struct pp_moe_onednn_ring_admission {
    bool     admit                    = false;
    bool     activation_in_kv_zone    = false;
    bool     output_in_kv_zone        = false;
    size_t   activation_slot_bytes    = 0;  // pp_moe_onednn_slots_at(n_ubatch, ...)'s activation slot
    size_t   output_slot_bytes        = 0;  // pp_moe_onednn_slots_at(n_ubatch, ...)'s output slot
    size_t   kv_zone_bytes            = 0;  // ring bytes placed in the KV zone; 0 when it all fits RUNTIME
    size_t   kv_zone_headroom_bytes   = 0;  // available - admitted, clamped at 0
    size_t   compute_reserve_bytes    = 0;  // n_ubatch * compute_reserve_bytes_per_row, saturating
    // n_ubatch when admitted; otherwise the largest multiple of 32 below it
    // that would be, or 0 when none would (the weight slot alone does not fit
    // the RUNTIME zone, or the inputs are degenerate).
    uint32_t largest_fitting_n_ubatch = 0;
};

// Pure: every input is passed in. Not admitted on degenerate input (ring_depth
// or n_ubatch 0, both per-row terms 0, or no experts or none used) or when a
// slot size overflows size_t.
pp_moe_onednn_ring_admission pp_moe_onednn_admit_ring(const pp_moe_onednn_ring_admission_inputs & in);

// llama.cpp-wr5u: the room kept of the KV zone for a draft model that is not loaded yet may cost the target speed, never
// a context. Here `in.kv_zone_available_bytes` is the capacity with nothing kept, and `draft_kept_bytes` what the plan
// keeps of it. The ring is admitted beside the kept room. A ring refused that way, where the caller may use the room (a
// publish, not a probe), is admitted once more with the room free. It then takes from the room what it holds in the KV
// zone and the reserve it was admitted with, so that a later read of what is still kept admits the same ring.
struct pp_moe_onednn_ring_beside_draft {
    pp_moe_onednn_ring_admission ring;                         // the try that decided: a refusal's figures are its own
    size_t                       kv_zone_available_bytes = 0;  // the KV capacity that try read
    size_t                       draft_kept_bytes        = 0;  // the room still kept for the draft
};

pp_moe_onednn_ring_beside_draft pp_moe_onednn_admit_ring_beside_draft(pp_moe_onednn_ring_admission_inputs in,
                                                                      size_t draft_kept_bytes,
                                                                      bool   may_use_draft_room);

// The micro-batch a runtime context transaction re-plans the ring for: `load_n_ubatch`, the micro-batch the load sized
// the ring and its RUNTIME zone for, when the context's own `n_ubatch` is no larger, else the context's own. The load
// decided the ring's size, and a smaller ring derived from a context would be a second source for that fact. The
// RUNTIME zone keeps the bytes a smaller ring would free, and no other tenant is planned into them, while the ring the
// context released would have to be admitted again by the next context of the same load, into a zone with no slack
// beyond its terms, where any byte the terms do not name refuses it. A context at 0 names no micro-batch, so it keeps
// its own and the re-plan reports it; a load that recorded none (0) keeps every context's own.
uint32_t pp_moe_onednn_context_ring_n_ubatch(uint32_t load_n_ubatch, uint32_t n_ubatch);

// An explicit micro-batch (-ub N) whose ring the RUNTIME zone planned for the load's own micro-batch cannot hold is
// placed, not refused: the load plans the RUNTIME zone for N and the routed experts give up the room, moving from the
// device WEIGHT tier to the host tier. These two functions are that decision's arithmetic; the planner supplies the
// device bytes its routed experts are packed into.
//
// The RUNTIME zone is sized as the arena sizes it: the larger of its floor and the planned requirement, rounded up to
// 256 bytes. The requirement splits into the ring, the dense scratch (both scale with the micro-batch) and a fixed
// rest. The room is what the zone for N needs beyond the zone for the default micro-batch. Zones never shrink, so a
// zone already grown (by an earlier stage of the same load, or by an earlier load in the process) may hold part or all
// of it.
struct pp_moe_onednn_explicit_ubatch_inputs {
    uint32_t n_ubatch                    = 0;  // the explicit micro-batch; 0 = none
    uint32_t n_ubatch_default            = 0;  // the load's own planning micro-batch
    size_t   weight_slot_bytes           = 0;
    size_t   activation_bytes_per_row    = 0;  // bytes of one activation scratch row
    size_t   output_bytes_per_row        = 0;  // bytes of one output scratch row
    uint32_t n_expert                    = 0;  // experts per layer
    uint32_t n_expert_used               = 0;  // experts a row routes to
    uint32_t ring_depth                  = 0;
    size_t   runtime_fixed_bytes         = 0;  // RUNTIME requirement apart from the ring and the dense scratch
    size_t   dense_scratch_default_bytes = 0;  // the dense scratch at n_ubatch_default
    size_t   dense_scratch_bytes         = 0;  // the dense scratch at n_ubatch
    size_t   runtime_floor_bytes         = 0;  // the RUNTIME zone's floor
    size_t   runtime_zone_bytes          = 0;  // the RUNTIME zone as it is reserved now
};

struct pp_moe_onednn_explicit_ubatch_room {
    // An explicit micro-batch above the default, and a ring to size (a model with routed experts).
    bool                                 valid = false;
    pp_moe_onednn_explicit_ubatch_inputs in;
    size_t                               ring_bytes          = 0;  // the ring at in.n_ubatch; SIZE_MAX on overflow
    size_t                               zone_default_bytes  = 0;  // the RUNTIME zone the default micro-batch needs
    size_t                               zone_bytes          = 0;  // the one in.n_ubatch needs; SIZE_MAX on overflow
    size_t                               room_bytes          = 0;  // zone_bytes - zone_default_bytes, or 0
    size_t                               room_reserved_bytes = 0;  // the part of room_bytes the zone already holds
};

enum class pp_moe_onednn_explicit_ubatch_action : uint8_t {
    NONE = 0,   // no explicit micro-batch above the default, or the default zone already holds its ring
    PLACE,      // the zone holds the room, and the experts were packed beside it
    GROW_ZONE,  // the experts can give the room up, but the zone must grow by it first, then the plan is re-made
    REFUSE,     // moving every device-resident routed expert to the host tier would not free the room
};

struct pp_moe_onednn_explicit_ubatch_decision {
    pp_moe_onednn_explicit_ubatch_action action                   = pp_moe_onednn_explicit_ubatch_action::NONE;
    // REFUSE: the RUNTIME bytes the ring could have with every device-resident routed expert moved to the host tier,
    // and the largest multiple of 32 whose ring fits them, from pp_moe_onednn_admit_ring()'s slot arithmetic (0 when
    // even the weight slot does not fit).
    size_t                               max_ring_runtime_bytes   = 0;
    uint32_t                             largest_fitting_n_ubatch = 0;
};

// Pure: the room an explicit micro-batch needs. Not valid when in.n_ubatch does not exceed in.n_ubatch_default, the
// default is 0, or there is no ring (weight slot 0, ring_depth 0, both per-row terms 0, or no experts or none used).
pp_moe_onednn_explicit_ubatch_room pp_moe_onednn_explicit_ubatch_plan_room(
    const pp_moe_onednn_explicit_ubatch_inputs & in);

// Pure: the decision, given the device bytes the routed experts are packed into once the dense weights, their KV and
// the KV context room are placed (`expert_budget_bytes`, with the zone as it is now). The planner asks before it holds
// the window ring's room, the last term before the expert pack, so the figure still counts bytes that room may later
// hold. It cannot see them: the window ring's room is sized over the pack it predicts, so it is held last, once every
// group's charge is final, and this room is decided before that.
pp_moe_onednn_explicit_ubatch_decision pp_moe_onednn_explicit_ubatch_decide(
    const pp_moe_onednn_explicit_ubatch_room & room,
    size_t                                     expert_budget_bytes);

const char * pp_moe_onednn_explicit_ubatch_action_name(pp_moe_onednn_explicit_ubatch_action action);

}  // namespace ggml_sycl

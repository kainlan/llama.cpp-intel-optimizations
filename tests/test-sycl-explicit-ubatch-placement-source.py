"""Source contract for explicit micro-batch placement: an explicit -ub whose PP MoE oneDNN scratch ring does not fit
the RUNTIME zone planned for the load's own micro-batch is placed, not refused.

Host-only: reads sources, builds nothing, loads no model and touches no device.

The defect (B70, Qwen3.8, `llama-bench -ub 2048 -p 2048 -n 0 -fa 1`): the load planned the ring for n_ubatch 512, the
context asked for 2048, the ring re-plan could not fit the four times larger activation and output slots, and the
context was refused with "[SYCL-PLAN] runtime context update rejected: PP MoE oneDNN scratch ring for n_ubatch=2048
needs ...", so the arm produced no row. KV that does not fit is re-placed to the host tier rather than refused; the ring
now follows the same rule.

What this gate pins:
- the transport: the micro-batch the caller names reaches the planner (llama_model_params::n_ubatch_hint, then
  ggml_sycl_tensor_inventory::n_ubatch_context, then placement_kv_info::n_ubatch_context), and both callers name none
  (0) when the backend picks the micro-batch itself, so the auto-ubatch trial never places;
- the planner holds the ring's RUNTIME room as a named term on the routed-expert budget, inside the MoE block after the
  dense weights, their KV and the KV context room, so only routed experts give it up; the hold is the whole room before
  and after the zone grows, the pack predicate is the budget less it, and what it moved is net, as for the KV context
  room: the device bytes a first-fit pack with the hold added back places beyond the real pack's, from the layers that
  keep fewer triplets on the device;
- the load grows the RUNTIME zone for that micro-batch before the plan it keeps, and falls back to the load's planning
  shape, planned without the room, when the arena cannot grow;
- before its first plan, a load whose zone already holds the room (grown by an earlier stage of the load or an earlier
  load in the process) re-publishes the micro-batch's ring and dense scratch, asking the planner's own decision with no
  expert budget, and publishes the planning shape again when that publish fails;
- a load announces the placement in ONE WARN line, with the bytes and layers moved and both packs' triplets, at the
  first non-probe context since the load whose room cost device bytes, whatever that context's micro-batch; the plan
  that context publishes carries a mark every later context's plan copies, so no later context repeats it;
- the fallback refusal names the largest -ub that fits, from the ring admission's own slot arithmetic;
- every context whose own micro-batch is no larger than the one the load sized the ring for (the explicit micro-batch
  it placed, else its planning micro-batch) keeps that ring: the transaction re-plans the ring for
  pp_moe_onednn_context_ring_n_ubatch()'s answer over the load's record of that micro-batch, which only the load's two
  ring publishes write (the inventory intake and ggml_sycl_publish_load_ubatch_scratch), never the transaction or the
  re-plan, so the re-plan's idempotent return keeps the load's ring instead of releasing it for a smaller one the next
  context must re-admit (the Inkling B50 `llama-bench -p 512 -n 128` refusal, Task 29i, llama.cpp-0c4a);
- the hold-spill fit credits the planned compute term at the micro-batch the published single-device plan PLACED on
  the device, or, for a plan that named none, at the micro-batch the load measured the term at (the planning
  micro-batch only for an inventory that sent none), read before the demand on both sides of the term's bytes (a rung
  that changed between the two reads credits nothing), and at every rung below it: a rung's own record no larger than
  the term, whole or nothing, and a rung without a record of its own only at or below the micro-batch the term was
  measured at (told to the fit only when there is a room); the hold epoch's rung that held a request out is charged,
  and every rung above the room's rung is judged as before. The measured micro-batch is the load's own record, taken
  at the inventory stage and turned off when two live loads disagree (with one WARN, on the compare-exchange store
  that turns it off) and replaced by the next load once no load holds a compute term, never the plan's
  planner_n_ubatch, which every runtime context transaction rewrites: the measure's params read the resolved shape,
  the inventory carries the same resolver's micro-batch, and the backend records that (the planning micro-batch only
  for a libllama that sent none, which is the auto ladder's bottom rung as the shape's fallback is);
- a load whose plan was packed against a RUNTIME zone an earlier load in the process grew says so in ONE WARN after
  its late plan, only when the live zone is larger than the zone the arena reserves for that plan, so the first load
  of a process never prints it;
- the RUNTIME zone is one reservation: the arena's reserve, the zone the cache plans, the explicit micro-batch's room,
  the check for a grown zone and its WARN all ask zone_runtime_reserved_bytes() (the larger of the floor and the
  requirement, rounded up to the arena's 256-byte grain, checked), so none of them can round apart from the others,
  and the SCRATCH zone's room counts the RUNTIME zone in its tail through the same helper, as the reserve rounds it;
  the cache asserts that grain is the zone allocator's block grain, so the two spellings cannot drift.

Every claim is checked on COMMENT-STRIPPED, whitespace-normalized text with adjacent string literals joined, and has a
mutant that must make it fail.

Pytest-style (module-level test_* functions): register with llama_test_pytest.
"""

import re

import pytest

from sycl_gate import body, norm, ordered, read

SYCL_CPP = read("ggml/src/ggml-sycl/ggml-sycl.cpp")
CACHE_CPP = read("ggml/src/ggml-sycl/unified-cache.cpp")
CACHE_HPP = read("ggml/src/ggml-sycl/unified-cache.hpp")
ADMISSION_CPP = read("ggml/src/ggml-sycl/moe-scratch-admission.cpp")
ADMISSION_HPP = read("ggml/src/ggml-sycl/moe-scratch-admission.hpp")
ZONE_CPP = read("ggml/src/ggml-sycl/zone-sizing.cpp")
ZONE_HPP = read("ggml/src/ggml-sycl/zone-sizing.hpp")
LLAMA_H = read("include/llama.h")
SYCL_H = read("ggml/include/ggml-sycl.h")
MODEL_CPP = read("src/llama-model.cpp")
AUTO_UBATCH_H = read("src/llama-auto-ubatch.h")
MEASURE_H = read("src/llama-load-measure.h")
COMMON_CPP = read("common/common.cpp")
BENCH_CPP = read("tools/llama-bench/llama-bench.cpp")


def struct_text(text: str, head: str) -> str:
    """The text of the first struct starting with `head`, up to its closing `};` (a struct of plain fields, which holds
    no nested braces). Empty when there is none."""
    at = text.find(head)
    if at < 0:
        return ""
    end = text.find("};", at)
    return text[at:end] if end >= 0 else ""


TXN_SIG = "static ggml_sycl_txn_result ggml_sycl_run_runtime_context_transaction("
STORE_SIG = "static bool compute_and_store_plan_for_inventory("
PLANNER_SIG = "placement_plan compute_placement_plan(const std::vector<placement_tensor_info> & tensor_inventory,"
DECIDE_SIG = "pp_moe_onednn_explicit_ubatch_decision pp_moe_onednn_explicit_ubatch_decide("
POPULATE_SIG = "static void llama_model_sycl_populate_inventory("
BENCH_HINT_SIG = "uint32_t n_ubatch_hint() const"

# The decision line: one WARN per load, at the first non-probe context since the load when the room cost device bytes.
WARN_LITERAL = ('GGML_LOG_WARN("[SYCL-PLAN] PP MoE oneDNN scratch ring for n_ubatch=%u needs %.1f MB: it re-placed '
                '%.1f MB of routed experts to the host tier, from %zu layers: %zu triplets on the device, against %zu '
                'without its room, on device %d\\n", xub.n_ubatch, xub.ring_bytes / mb, xub.moved_bytes() / mb, '
                'xub.moved_layers, xub.expert_groups, xub.expert_groups_without, ctx->device);')
WARN_GATE = "if (warn) {"
INFO_GATE = "} else if (xub.n_ubatch == next_kv_info.n_ubatch) {"
ANNOUNCE_DEF = "auto announce_explicit_ubatch_placement = [&](const ggml_sycl::placement_plan & final_plan, bool warn)"
ANNOUNCE_FOR = "if (xub.action != ggml_sycl::pp_moe_onednn_explicit_ubatch_action::PLACE) { return; }"
ANNOUNCE_PROBE = ("announce_kv_host_demotions(next_plan); "
                  "announce_explicit_ubatch_placement(next_plan, warn_explicit_ubatch);")
ANNOUNCE_COMMIT = ("announce_kv_host_demotions(*immutable->plan); "
                   "announce_explicit_ubatch_placement(*immutable->plan, warn_explicit_ubatch);")
# The mark: decided once on the final plan, set on next_plan before it is published, and carried by the two whole-plan
# copies a context makes (the load's or previous context's plan, and the KV demotion's working copy).
PLAN_COPY = "auto next_plan = ggml_sycl::placement_plan(*current->plan);"
DEMOTED_COPY = "ggml_sycl::placement_plan demoted_plan = next_plan;"
DEMOTED_BACK = "next_plan = std::move(demoted_plan);"
WARN_DECIDE = ("const bool warn_explicit_ubatch = "
               "ggml_sycl::placement_explicit_ubatch_announces(next_plan.explicit_ubatch, probe_mode);")
WARN_MARK = "if (warn_explicit_ubatch) { next_plan.explicit_ubatch.announced = true; }"
PROBE_BRANCH = "if (probe_mode) { const bool rollback_ok ="
PUBLISH = "next->plan = std::make_shared<const ggml_sycl::placement_plan>(std::move(next_plan));"
ANNOUNCES_SIG = "bool placement_explicit_ubatch_announces(const placement_explicit_ubatch & xub, bool probe_mode)"
ANNOUNCES_RULE = ("return !probe_mode && xub.action == pp_moe_onednn_explicit_ubatch_action::PLACE && "
                  "xub.moved_bytes() > 0 && !xub.announced;")
XUB_STRUCT = "struct placement_explicit_ubatch {"
XUB_MARK_FIELD = "bool announced = false;"

# The fallback refusal, by name, with the largest -ub that fits.
REFUSE_FOR = ("if (xub.action == ggml_sycl::pp_moe_onednn_explicit_ubatch_action::REFUSE && "
              "xub.n_ubatch == next_kv_info.n_ubatch) {")
FITS = 'std::snprintf(fits, sizeof(fits), "; the largest -ub that fits is %u", xub.largest_fitting_n_ubatch);'
REFUSE_LITERAL = ('"[SYCL-PLAN] runtime context update rejected: PP MoE oneDNN scratch ring for n_ubatch=%u needs '
                  '%.1f MB, more than the RUNTIME zone can hold with every device-resident expert re-placed to the '
                  'host tier (%.1f MB)%s (device=%d)\\n", xub.n_ubatch, xub.ring_bytes / mb, '
                  'xub.max_ring_runtime_bytes / mb, fits, ctx->device);')
RING_REPLAN = "ggml_sycl_replan_pp_moe_onednn_ring(ctx->device, ring_n_ubatch, probe_mode, &ring_kv_zone, &ring_draft_left);"
# The ring a context re-plans for: the one the load sized the ring for when the context's own is no larger. The load's
# record of it is written by the load's two ring publishes only, so no context's re-plan moves it.
RING_N_UBATCH = ("const uint32_t ring_n_ubatch = ggml_sycl::pp_moe_onednn_context_ring_n_ubatch("
                 "ggml_sycl::unified_cache_get_planned_pp_moe_onednn_load_n_ubatch(ctx->device), "
                 "next_kv_info.n_ubatch);")
RING_HELPER_SIG = "uint32_t pp_moe_onednn_context_ring_n_ubatch(uint32_t load_n_ubatch, uint32_t n_ubatch)"
RING_HELPER_RULE = "return n_ubatch != 0 && n_ubatch <= load_n_ubatch ? load_n_ubatch : n_ubatch;"
LOAD_RECORD_SETTER = "unified_cache_set_planned_pp_moe_onednn_load_n_ubatch("
POPULATE_GLOBALS_SIG = ("static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
                        "const ggml_sycl_tensor_inventory * inventory) {")
INTAKE_RING_N_UBATCH = ("ggml_sycl::unified_cache_set_planned_pp_moe_onednn_n_ubatch(ctx->device, "
                        "ggml_sycl::placement_load_n_ubatch(inventory->n_ubatch));")
INTAKE_LOAD_RECORD = ("ggml_sycl::unified_cache_set_planned_pp_moe_onednn_load_n_ubatch(ctx->device, "
                      "ggml_sycl::placement_load_n_ubatch(inventory->n_ubatch));")
PUBLISH_SIG = "static bool ggml_sycl_publish_load_ubatch_scratch(int device, uint32_t n_ubatch) {"
PUBLISH_RING_N_UBATCH = "ggml_sycl::unified_cache_set_planned_pp_moe_onednn_n_ubatch(device, n_ubatch);"
PUBLISH_LOAD_RECORD = "ggml_sycl::unified_cache_set_planned_pp_moe_onednn_load_n_ubatch(device, n_ubatch);"
# The re-plan's idempotent return, the one place a context finds the ring already planned.
REPLAN_IDEMPOTENT = ("if (n_ubatch == ggml_sycl::unified_cache_get_planned_pp_moe_onednn_n_ubatch(device) && "
                     "!(kv_zone && kv_zone->readmit)) {")
LARGEST_FIT = "decision.largest_fitting_n_ubatch = pp_moe_onednn_admit_ring(fit).largest_fitting_n_ubatch;"
FIT_INPUTS = (
    "fit.runtime_available_bytes = decision.max_ring_runtime_bytes;",
    "fit.weight_slot_bytes = in.weight_slot_bytes;",
    "fit.activation_bytes_per_row = in.activation_bytes_per_row;",
    "fit.output_bytes_per_row = in.output_bytes_per_row;",
    "fit.n_expert = in.n_expert;",
    "fit.n_expert_used = in.n_expert_used;",
    "fit.ring_depth = in.ring_depth;",
    "fit.n_ubatch = in.n_ubatch;",
)

# The hold-spill fit credits the planned compute term at the explicit micro-batch the published plan placed on the
# device: the room comes from the placement's own helper (PLACE only), each field is assigned once, before the demand.
FIT_SIG = "static bool ggml_sycl_hold_spill_fit(const ggml_sycl_hold_fit_query & q, ggml_sycl_hold_fit_answer * answer)"
FIT_PLAN = "const auto room_plan = ggml_sycl_global_plan_owner();"
# The realized check charges a rung that recorded a request held outside the arena; the read resets nothing.
FIT_HELD_OUT = ("bool held_out = false; if (q.rung_live) { ggml_sycl::planned_hold_spill_totals totals; "
                "ggml_sycl::unified_cache_get_recent_planned_hold_spills(q.device, q.owner, &totals); "
                "held_out = totals.raw_count != 0 || totals.raw_full_count != 0; }")
# The micro-batch the load measured the term at: it places a plan's room and bounds the no-record credit. The record
# can be replaced by the next load once no load holds a term, so the fit reads the rung, then the term's bytes, then
# the rung again, and a rung that changed between the two reads credits nothing: 0 term bytes into the room, rung 0.
FIT_MEASURED = ("const uint32_t measured_first = "
                "ggml_sycl::unified_cache_get_planned_compute_term_n_ubatch(q.device);")
FIT_TERM_BYTES = "const size_t term_bytes = ggml_sycl::unified_cache_get_planned_compute_term_bytes(q.device);"
FIT_RUNG_AGAIN = ("const bool rung_unchanged = "
                  "ggml_sycl::unified_cache_get_planned_compute_term_n_ubatch(q.device) == measured_first;")
FIT_WITHHOLD = "const uint32_t measured_n_ubatch = rung_unchanged ? measured_first : 0;"
FIT_ROOM = ("const size_t room_bytes = ggml_sycl::placement_plan_compute_room(*room_plan, q.device, "
            "rung_unchanged ? term_bytes : 0, measured_n_ubatch, &room_n_ubatch);")
# The plan's room: the single-device plan's own device, a placed explicit micro-batch's answer first, else the
# micro-batch the load measured the term at, which the caller passes for a plan that named none. Never the plan's
# planner_n_ubatch: every runtime context transaction rewrites it with the context's micro-batch.
PLAN_ROOM_SIG = "size_t placement_plan_compute_room(const placement_plan & plan,"
PLAN_ROOM_GATE = "if (!plan.multi_device && plan.device_id == device) {"
PLAN_ROOM_EXPLICIT = "room = placement_explicit_ubatch_compute_room(plan.explicit_ubatch, compute_term, &n);"
PLAN_ROOM_MEASURED = ("if (n == 0 && plan.explicit_ubatch.action == pp_moe_onednn_explicit_ubatch_action::NONE && "
                      "measured_n_ubatch != 0) { n = measured_n_ubatch; room = compute_term; }")
# The load's planning micro-batch is recorded at each inventory intake, in the inventory stage (STAGE_SIG), under the
# inventory mutex, through the store rule that turns the record off when a load disagrees with one still holding a
# compute term on the device, and lets the load's value replace the record when none holds one (`term_live`, read
# once from the merged term); a load's early plan and late intake carry the same inventory, and the rule keeps an
# equal value, so the repeat changes nothing. The getter reads the record.
PLANNING_SET = ("ggml_sycl::unified_cache_set_planned_compute_term_n_ubatch(ctx->device, "
                "ggml_sycl_inventory_measure_n_ubatch(inventory));")
PLANNING_SETTER_SIG = "void unified_cache_set_planned_compute_term_n_ubatch(int device_id, uint32_t n_ubatch)"
PLANNING_SETTER_RULE = "uint32_t next = zone_compute_term_n_ubatch_store(stored, n_ubatch, term_live);"
# Whether a load still holds a term is read from the device's merged compute term, once, before the rule: a constant
# would let the last load win while two are live (false), or keep a record turned off after every load is gone (true).
PLANNING_TERM_LIVE = ("const bool term_live = g_planned_compute_term_bytes[device_id].load(std::memory_order_acquire) "
                      "!= 0;")
# The setter updates through a compare-exchange loop on the device's slot, so exactly one store sees the transition
# to the mark, and WARNs only when that store is the one zone_compute_term_n_ubatch_turns_off() names.
PLANNING_CAS_LOOP = ("while (next != stored && !g_planned_compute_term_n_ubatch[device_id].compare_exchange_weak("
                     "stored, next, std::memory_order_acq_rel)) { next = zone_compute_term_n_ubatch_store(stored, "
                     "n_ubatch, term_live); }")
PLANNING_WARN_GUARD = "if (zone_compute_term_n_ubatch_turns_off(stored, next)) { GGML_LOG_WARN("
PLANNING_WARN_TEXT = '"[LOAD-PLAN] device %d: this load plans its compute term at n_ubatch=%u where an earlier load'
PLANNING_GETTER_SIG = "uint32_t unified_cache_get_planned_compute_term_n_ubatch(int device_id)"
PLANNING_GETTER_RULE = ("return zone_compute_term_n_ubatch_read("
                        "g_planned_compute_term_n_ubatch[device_id].load(std::memory_order_acquire));")
# The micro-batch the term was measured at: the measure's params read the resolved shape, whose fallback is the auto
# ladder's bottom rung; the inventory carries the same resolver's micro-batch and the backend records it, falling back
# to the inventory's planning shape, the same rung, for a libllama that sent none.
INVENTORY_N_UBATCH_RE = re.compile(r"\binventory\.n_ubatch\s*=\s*(\d+)\s*;")
LADDER_RE = re.compile(r"llama_auto_ubatch_ladder\[\]\s*=\s*\{\s*(\d+)\s*,")
MEASURE_SIG = "inline llama_context_params llama_load_measure_context_params(const llama_load_measure_shape & shape)"
MEASURE_N_UBATCH = "params.n_ubatch = shape.n_ubatch;"
SHAPE_SIG = "inline llama_load_measure_shape llama_load_measure_shape_resolve(uint32_t n_ctx_hint,"
SHAPE_FALLBACK = "const uint32_t n_ubatch = n_ubatch_hint != 0 ? n_ubatch_hint : llama_auto_ubatch_ladder[0];"
INVENTORY_MEASURE = ("inventory.n_ubatch_measure = llama_load_measure_shape_resolve(n_ctx_hint, n_ubatch_hint, "
                     "hparams.n_ctx_train).n_ubatch;")
MEASURE_READER = ("static uint32_t ggml_sycl_inventory_measure_n_ubatch(const ggml_sycl_tensor_inventory * inventory) "
                  "{ return inventory->n_ubatch_measure != 0 ? inventory->n_ubatch_measure : inventory->n_ubatch; }")
# The measured rung is told only with a room; the hold epoch's rung, whose spills the counters are, is the held-out
# rung the fit charges alone (the asked rung only when the owner has no epoch).
FIT_FIELDS = ("in.compute_room_n_ubatch = room_n_ubatch; in.compute_room_bytes = room_bytes; "
              "in.compute_room_measured_n_ubatch = room_bytes != 0 ? measured_n_ubatch : 0; "
              "in.held_out_n_ubatch = held_out ? (have_epoch ? epoch_n_ubatch : q.n_ubatch) : 0;")
FIT_DEMAND = "a.terms = ggml_sycl::zone_hold_fit_terms_at(in, q.n_ubatch);"
FIT_DEMAND_FROM_TERMS = "a.demand = a.terms.demand;"
FIT_FITS = "const bool fits = ggml_sycl::zone_hold_fit(in, q.n_ubatch);"
ROOM_HELPER_SIG = "size_t placement_explicit_ubatch_compute_room(const placement_explicit_ubatch & xub,"
ROOM_HELPER_RULE = ("const bool placed = xub.action == pp_moe_onednn_explicit_ubatch_action::PLACE && xub.n_ubatch != 0; "
                    "if (n_ubatch != nullptr) { *n_ubatch = placed ? xub.n_ubatch : 0; } "
                    "return placed ? compute_term : 0;")
# The room serves its rung and every rung below it, never the held-out rung or a rung above: a rung's own record whole
# or nothing, a rung without one only at or below the rung the term was measured at.
CREDIT_SIG = ("bool zone_hold_fit_rung_has_compute_room(const zone_hold_fit_inputs & in, uint32_t n_ubatch, "
              "size_t request, bool own_record)")
CREDIT_RULE = ("if (n_ubatch == 0 || in.compute_room_n_ubatch == 0 || n_ubatch > in.compute_room_n_ubatch || "
               "n_ubatch == in.held_out_n_ubatch) { return false; } "
               "if (own_record) { return request <= in.compute_room_bytes; } "
               "return in.compute_room_measured_n_ubatch != 0 && n_ubatch <= in.compute_room_measured_n_ubatch;")
# The two hold-spill refusals print the room's rung and the rung the term was measured at, which differ under a placed
# micro-batch (the B50 gate's room read 404.0 MB at 1024 with the term measured at 512); the fit's answer carries both.
ANSWER_SIG = "struct ggml_sycl_hold_fit_answer {"
ANSWER_MEASURED = "uint32_t compute_room_measured_n_ubatch = 0;"
FIT_ANSWER_MEASURED = "a.compute_room_measured_n_ubatch = in.compute_room_measured_n_ubatch;"
REFUSAL_HEADROOM_SIG = ("static bool ggml_sycl_check_hold_spill_headroom(const ggml_sycl_hold_fit_query & q, "
                        "bool probe_mode)")
REFUSAL_REALIZED_SIG = "static bool ggml_sycl_check_hold_spill_realized(int device,"
ROOM_FORMAT = "compute_room=%.1f MB@%u (measured@%u)\\n"
ROOM_FORMAT_OLD = "compute_room=%.1f MB@%u\\n"
ROOM_ARGS = "a.compute_room_bytes / mb, a.compute_room_n_ubatch, a.compute_room_measured_n_ubatch);"

# The demand's one arithmetic lives in zone_hold_fit_terms_at, so the terms a refusal prints are the demand's;
# zone_hold_fit_demand (and so zone_hold_fit) only reads it.
DEMAND_SIG = "zone_hold_fit_terms zone_hold_fit_terms_at(const zone_hold_fit_inputs & in, uint32_t n_ubatch)"
DEMAND_CREDIT = ("t.request = zone_hold_fit_request(in, n_ubatch); "
                 "t.request_credited = zone_hold_fit_rung_has_compute_room(in, n_ubatch, t.request, "
                 "zone_hold_fit_rung_has_record(in, n_ubatch));")
DEMAND_BOUND = ("zone_hold_spill_raw_demand(zone_hold_spill_bound(t.plan, t.request_credited ? 0 : t.request, "
                "n_ubatch, n_ubatch), in.kv_room);")
DEMAND_READER_SIG = "size_t zone_hold_fit_demand(const zone_hold_fit_inputs & in, uint32_t n_ubatch)"
DEMAND_READER = "{ return zone_hold_fit_terms_at(in, n_ubatch).demand; }"

# A RUNTIME zone an earlier load grew: one WARN after the late plan, gated by the predicate on the zone the plan sizes.
SET_INV_SIG = ("static std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> ggml_sycl_set_tensor_inventory_impl("
               "ggml_backend_t backend, const ggml_sycl_tensor_inventory * inventory, bool * plan_refused, "
               "ggml_sycl_inventory_effects & effects)")
# The late plan, which returns before the WARN when the arena's zones cannot hold it.
LATE_REFUSE = ("if (!compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)) { "
               "if (plan_refused != nullptr) { *plan_refused = true; } return {}; }")
LATE_PLAN = LATE_REFUSE + " ggml_sycl_warn_runtime_zone_kept_from_earlier_load(ctx->device);"
KEPT_SIG = "static void ggml_sycl_warn_runtime_zone_kept_from_earlier_load(int device)"
KEPT_READS = ("if (cache == nullptr || !cache->arena_active() || "
              "!ggml_sycl::unified_cache_get_planned_runtime_zone_requirement(device, &requirement)) { return; }")
KEPT_LIVE = "const size_t live = cache->zone_capacity(ggml_sycl::vram_zone_id::RUNTIME);"
KEPT_FLOOR = "const size_t floor = ggml_sycl::unified_cache_runtime_zone_floor_bytes();"
KEPT_GATE = ("if (!ggml_sycl::zone_runtime_kept_above_plan(live, floor, requirement) || "
             "!ggml_sycl::zone_runtime_reserved_bytes(floor, requirement, &reserved)) { return; }")
KEPT_WARN = ('GGML_LOG_WARN("[SYCL-PLAN] RUNTIME zone on device %d holds %.1f MB where this plan requires %.1f MB: an '
             'earlier load in this process grew it, and the routed experts are planned against the grown zone\\n", '
             'device, live / mb, reserved / mb);')
KEPT_RULE_SIG = "bool zone_runtime_kept_above_plan(size_t live_zone_bytes, size_t floor_bytes, size_t requirement)"
KEPT_RULE = ("size_t reserved = 0; "
             "return zone_runtime_reserved_bytes(floor_bytes, requirement, &reserved) && live_zone_bytes > reserved;")

# The RUNTIME zone as the arena reserves it: one checked helper, asked by every site that sizes, plans against or
# compares with that zone.
ARENA_ALIGNMENT = "constexpr size_t k_zone_arena_alignment = 256;"
# The grain is a second spelling of the zone allocator's block grain, so the cache asserts the two are equal.
ARENA_GRAIN_ASSERT = "static_assert(k_zone_arena_alignment == tlsf_allocator::block_grain,"
RESERVED_SIG = "inline bool zone_runtime_reserved_bytes(size_t floor_bytes, size_t requirement, size_t * out)"
RESERVED_RULE = ("const size_t planned = requirement > floor_bytes ? requirement : floor_bytes; "
                 "if (planned > SIZE_MAX - (k_zone_arena_alignment - 1)) { return false; } "
                 "*out = (planned + k_zone_arena_alignment - 1) & ~(k_zone_arena_alignment - 1); return true;")
ARENA_RESERVE_SIG = "bool unified_cache::arena_reserve(sycl::queue & queue,"
ARENA_RESERVE_CALL = "if (!zone_runtime_reserved_bytes(0, runtime_bytes, &runtime_bytes)) {"
ENSURE_SIG = ("bool unified_cache::ensure_planned_arena_zones(zone_arena_refusal * refusal, "
              "const zone_arena_ensure_options & options)")
ENSURE_CALL = ("if (!unified_cache_get_planned_runtime_zone_requirement(dev_id, &planned_runtime_scratch) || "
               "!zone_runtime_reserved_bytes(runtime_floor, planned_runtime_scratch, &runtime_zone)) {")
# The RUNTIME zone as arena_reserve rounds it (no floor), in the tail the SCRATCH zone's room is computed beside.
ENSURE_ROOM_CALL = "if (zone_runtime_reserved_bytes(0, runtime_zone, &scratch_other_tail) &&"
# The sum of the models' own dense scratch sets, rounded as the reserve rounds, floors the zone the ensure plans.
ENSURE_SUM_CALL = "zone_runtime_reserved_bytes(runtime_floor, unspillable, &reserved) && reserved > runtime_zone) {"
ROOM_ZONE_SIG = "static bool pp_moe_onednn_runtime_zone_bytes(const pp_moe_onednn_explicit_ubatch_inputs & in,"
ROOM_ZONE_CALL = ("return zone_runtime_reserved_bytes(in.runtime_floor_bytes, "
                  "in.runtime_fixed_bytes + dense_bytes + ring_bytes, out);")

# The planner: a named hold on the expert budget, after the KV context room and before the pack's stats (where a
# second hold term composes); the pack predicate is the budget less the hold; what it moved is the difference between
# the pack with the hold added back and the real one, as the KV context room counts its cost.
KV_ROOM = "room = hold_kv_context_room(plan, kv_info, device_id, n_experts, room_expert_rate, remaining, [&]() { return planner_kv_room_pack_bound(plan, moe_indices, device_id, kv_info, envelope, tensor_inventory); });"
HOLD_CALL = "const size_t ubatch_hold_bytes = hold_explicit_ubatch_room(plan, kv_info, remaining);"
STATS_DECL = "moe_triplet_pack_stats stats;"
WITHOUT_ROOM = "size_t without_ubatch_room = remaining + ubatch_hold_bytes;"
PACK_PREDICATE = "const bool on_device = group.charge_bytes <= remaining;"
MOVED = ("if (ubatch_hold_bytes > 0) { if (group.charge_bytes <= without_ubatch_room) { without_ubatch_room -= "
         "group.charge_bytes; plan.explicit_ubatch.expert_bytes_without += group.bytes; "
         "plan.explicit_ubatch.expert_groups_without++; ubatch_layer_drop[group.layer_id]++; } "
         "if (on_device) { plan.explicit_ubatch.expert_bytes += group.bytes; plan.explicit_ubatch.expert_groups++; "
         "ubatch_layer_drop[group.layer_id]--; } }")
MOVED_LAYERS = ("for (const auto & [layer_id, drop] : ubatch_layer_drop) { GGML_UNUSED(layer_id); "
                "plan.explicit_ubatch.moved_layers += drop > 0; }")
MOVED_NET = ("size_t moved_bytes() const { return expert_bytes_without > expert_bytes ? "
             "expert_bytes_without - expert_bytes : 0; }")
HOLD_SIG = ("static size_t hold_explicit_ubatch_room(placement_plan & plan, const placement_kv_info & kv_info, "
            "size_t & remaining)")
DECIDE = "pp_moe_onednn_explicit_ubatch_decide(room, remaining);"
HOLD_REASON = 'xub.hold_reason = "PP MoE oneDNN scratch ring RUNTIME room";'
HOLD_GATE = ("if (decision.action == pp_moe_onednn_explicit_ubatch_action::PLACE || "
             "decision.action == pp_moe_onednn_explicit_ubatch_action::GROW_ZONE) {")
HOLD_STEPS = ("remaining += room.room_reserved_bytes; xub.hold_bytes = room.room_bytes; "
              "remaining -= xub.hold_bytes;")

# The load: plan with the room, grow the zone for the micro-batch, plan again, and fall back to the planning shape
# planned without the room.
LAMBDA_ROOM = ("if (with_room) { ggml_sycl_fill_explicit_ubatch_room(ctx->device); } else { "
               "g_placement_kv_info.explicit_ubatch = {}; } return ggml_sycl::compute_placement_plan(")
FIRST_PLAN = "plan_candidate = plan_single_device(true);"
GROW_BRANCH = "if (plan_candidate.explicit_ubatch.action == ggml_sycl::pp_moe_onednn_explicit_ubatch_action::GROW_ZONE) {"
GROW_PUBLISH = ("bool placed = ggml_sycl_publish_load_ubatch_scratch(ctx->device, explicit_n_ubatch) && "
                "ggml_sycl::unified_cache_ensure_planned_arena_zones(ctx->device, nullptr, "
                "ggml_sycl_load_arena_options());")
GROW_REPLAN = ("if (placed) { plan_candidate = plan_single_device(true); placed = "
               "plan_candidate.explicit_ubatch.action == ggml_sycl::pp_moe_onednn_explicit_ubatch_action::PLACE; }")
GROW_FALLBACK = ("if (!placed) { "
                 "(void) ggml_sycl_publish_load_ubatch_scratch(ctx->device, g_placement_kv_info.n_ubatch);")
FALLBACK_PLAN = "plan_candidate = plan_single_device(false);"
# The one other plan without the room: a dropped PP MoE ring has no micro-batch room to hold (the ring-drop contract,
# test-sycl-moe-ring-drop-source, pins where it runs).
# llama.cpp-ufix: with the variable the later plans read, set here, not the literal
RING_DROP_PLAN = ("case ggml_sycl_stage_ring_drop::DROPPED: candidate_with_room = false; "
                  "plan_candidate = plan_single_device(candidate_with_room);")
# The fallback says so at every verbosity: the user named a micro-batch and the load did not place it.
REVERT_WARN = ('GGML_LOG_WARN("[SYCL-PLAN] PP MoE oneDNN scratch ring for n_ubatch=%u needs %.1f MB more RUNTIME zone, '
               'which the arena could not reserve on device %d; the ring is re-planned when the context opens\\n", '
               'explicit_n_ubatch, room_short / (1024.0 * 1024.0), ctx->device);')

# Before the first plan: a zone that already holds the room gets the micro-batch's ring and dense scratch back, by the
# planner's decision with no expert budget, and a publish that fails part-way gets the planning shape back.
PRE_FILL = ("const uint32_t explicit_n_ubatch = g_placement_kv_info.n_ubatch_context; "
            "ggml_sycl_fill_explicit_ubatch_room(ctx->device);")
PRE_DECIDE = ("ggml_sycl::pp_moe_onednn_explicit_ubatch_decide(g_placement_kv_info.explicit_ubatch, 0).action == "
              "ggml_sycl::pp_moe_onednn_explicit_ubatch_action::PLACE")
PRE_GATE = ("if (" + PRE_DECIDE + " && !ggml_sycl_publish_load_ubatch_scratch(ctx->device, explicit_n_ubatch)) { "
            "(void) ggml_sycl_publish_load_ubatch_scratch(ctx->device, g_placement_kv_info.n_ubatch); }")

# The transport.
PARAM_FIELD = "uint32_t n_ctx_hint; uint32_t n_ubatch_hint; uint32_t n_rs_seq_hint; uint32_t n_batch_hint; uint32_t n_seq_max_hint; uint32_t kv_hint; enum llama_flash_attn_type flash_attn_type_hint; enum llama_context_type ctx_type_hint; };"
# The default is the last positional initializer, labelled by a comment, so it is matched on the raw text.
MODEL_DEFAULT_RE = re.compile(r"/\*\.n_ctx_hint\s*=\*/\s*0,\s*/\*\.n_ubatch_hint\s*=\*/\s*0,\s*"
                              r"/\*\.n_rs_seq_hint\s*=\*/\s*0,\s*/\*\.n_batch_hint\s*=\*/\s*0,\s*"
                              r"/\*\.n_seq_max_hint\s*=\*/\s*0,\s*/\*\.kv_hint\s*=\*/\s*0,\s*/\*\.flash_attn_type_hint\s*=\*/\s*LLAMA_FLASH_ATTN_TYPE_AUTO,\s*"
                              r"/\*\.ctx_type_hint\s*=\*/\s*LLAMA_CONTEXT_TYPE_DEFAULT,\s*\};")
INVENTORY_SET = "inventory.n_ubatch_context = n_ubatch_hint;"
CALLER_PASSES = "hparams, model.get_n_ctx_hint(), model.get_n_ubatch_hint(), llama_model_sycl_kv_hints(model));"
# The backend copies the inventory into its KV inputs through the one KV intake the plan dry run also uses
# (llama.cpp-4zup), written over the KV inputs it is handed; the stage hands it g_placement_kv_info.
STAGE_SIG = ("static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
             "const ggml_sycl_tensor_inventory * inventory)")
INTAKE_SIG = ("static void ggml_sycl_inventory_fill_kv_info(ggml_sycl::placement_kv_info & kv, "
              "const ggml_sycl_tensor_inventory * inventory)")
INTAKE_CALL = "ggml_sycl_inventory_fill_kv_info(g_placement_kv_info, inventory);"
BACKEND_COPY = "kv.n_ubatch_context = inventory->n_ubatch_context;"
OFFSET_PIN = "static_assert(offsetof(ggml_sycl_tensor_inventory, n_ubatch_context) == 188,"
# The header's own pins, compiled by both sides of the dlopen boundary (libllama fills the struct, libggml-sycl reads it).
# The lazy tables and the measured micro-batch appended after the micro-batch, then the slot-to-layer map after them,
# grew the struct to 224 bytes; the micro-batch did not move.
HEADER_SIZE_PIN = ('static_assert(sizeof(ggml_sycl_tensor_inventory) == 224, '
                   '"ggml_sycl_tensor_inventory layout changed");')
HEADER_OFFSET_PIN = ('static_assert(offsetof(ggml_sycl_tensor_inventory, n_ubatch_context) == 188, '
                     '"n_ubatch_context moved");')
COMMON_NONE = "mparams.n_ubatch_hint = 0; if (!params.n_ubatch_auto && params.n_batch > 0) {"
BENCH_NONE = 'if (n_ubatch < 0 || n_batch <= 0 || ggml_backend_reg_by_name("SYCL") == nullptr) { return 0; }'
# Read from -b and -ub alone, so the prompt and generation tests of one pair name the same micro-batch.
BENCH_RETURN = "return n_ubatch > 0 ? std::min((uint32_t) n_batch, (uint32_t) n_ubatch) : (uint32_t) n_batch;"
BENCH_SET = "mparams.n_ubatch_hint = n_ubatch_hint();"
BENCH_EQUAL = "n_ubatch_hint() == other.n_ubatch_hint() &&"


def claim_placement_is_one_warn_line(sycl_cpp: str, cache_cpp: str, cache_hpp: str) -> bool:
    """A load announces the placement once, at WARN, with the experts, layers and bytes the room moved: at the first
    non-probe context since the load whose plan PLACED the micro-batch and moved experts, whatever that context's own
    micro-batch (nothing before the WARN reads it; only the INFO line is filtered by it). The decision is made once on
    the final plan, before the probe branch, and the context that announces marks next_plan before it is published.
    The mark rides the two whole-plan copies a context makes, and nothing else in the transaction writes it, so every
    later context's plan carries it. Both announce sites pass the decision, each right after the KV demotions' line."""
    txn = body(norm(sycl_cpp), TXN_SIG)
    announce = body(txn, ANNOUNCE_DEF)
    before_warn = announce.split(WARN_GATE, 1)[0] if WARN_GATE in announce else ""
    return (bool(announce) and ordered(announce, ANNOUNCE_FOR, WARN_GATE, WARN_LITERAL, INFO_GATE)
            and announce.count("GGML_LOG_WARN(") == 1
            and "next_kv_info" not in before_warn and "current->" not in before_warn
            and txn.count(PLAN_COPY) == 1 and txn.count(DEMOTED_COPY) == 1 and txn.count(DEMOTED_BACK) == 1
            and ordered(txn, PLAN_COPY, DEMOTED_COPY, DEMOTED_BACK, WARN_DECIDE, WARN_MARK, PROBE_BRANCH, PUBLISH)
            and txn.count(WARN_DECIDE) == 1 and txn.count(".announced") == 1
            and re.search(r"\.explicit_ubatch\s*=[^=]", txn) is None
            and txn.count(ANNOUNCE_PROBE) == 1 and txn.count(ANNOUNCE_COMMIT) == 1
            and txn.count("announce_explicit_ubatch_placement(") == 2
            and ANNOUNCES_RULE in body(norm(cache_cpp), ANNOUNCES_SIG)
            and XUB_MARK_FIELD in struct_text(norm(cache_hpp), XUB_STRUCT))


def claim_refusal_names_the_largest_fit(sycl_cpp: str, admission_cpp: str) -> bool:
    """The fallback refusal is for the micro-batch the load decided for, names the largest -ub that fits, and comes
    before the ring re-plan; the figure is the ring admission's binary search over the ring's own geometry."""
    txn = body(norm(sycl_cpp), TXN_SIG)
    decide = body(norm(admission_cpp), DECIDE_SIG)
    return (bool(txn) and ordered(txn, REFUSE_FOR, FITS, REFUSE_LITERAL, RING_REPLAN)
            and bool(decide) and LARGEST_FIT in decide and all(f in decide for f in FIT_INPUTS))


def claim_load_ring_is_kept_for_smaller_contexts(sycl_cpp: str, admission_cpp: str, admission_hpp: str) -> bool:
    """The transaction re-plans the ring for the helper's answer over the load's record, computed once after the
    fallback refusal, and never for the context's own micro-batch directly. The helper keeps the load's micro-batch
    only for a context naming a micro-batch no larger; anything else re-plans for the context's own. The record is
    written beside the ring's planned micro-batch by the load's two ring publishes, the inventory intake and the
    load's micro-batch publish, and by nothing else in the backend (two calls in all), so neither the transaction nor
    the re-plan moves it."""
    n = norm(sycl_cpp)
    txn = body(n, TXN_SIG)
    return (bool(txn) and txn.count(RING_N_UBATCH) == 1 and txn.count(RING_REPLAN) == 1
            and ordered(txn, REFUSE_LITERAL, RING_N_UBATCH, RING_REPLAN)
            and "ggml_sycl_replan_pp_moe_onednn_ring(ctx->device, next_kv_info.n_ubatch" not in txn
            and RING_HELPER_RULE in body(norm(admission_cpp), RING_HELPER_SIG)
            and RING_HELPER_SIG + ";" in norm(admission_hpp)
            and ordered(body(n, POPULATE_GLOBALS_SIG), INTAKE_RING_N_UBATCH, INTAKE_LOAD_RECORD)
            and ordered(body(n, PUBLISH_SIG), PUBLISH_RING_N_UBATCH, PUBLISH_LOAD_RECORD)
            and n.count(LOAD_RECORD_SETTER) == 2)


def claim_fit_credits_the_placed_compute_room(sycl_cpp: str, zone_cpp: str, cache_cpp: str) -> bool:
    """The hold-spill fit credits the planned compute term at the micro-batch the published single-device plan sized
    the device's RUNTIME zone for, read before the demand is asked: the explicit micro-batch it PLACED, else the
    micro-batch the load measured the term at for a plan that named none. At that rung and every rung below it a
    request credited by the room adds nothing to the bound (a rung's own record whole or nothing, a rung without one
    only at or below the rung the term was measured at, told only with a room), the plan stays in it, the hold epoch's
    rung that held a request out is charged, and every rung above the room's rung is judged as before."""
    fit = body(norm(sycl_cpp), FIT_SIG)
    zone = norm(zone_cpp)
    cache = norm(cache_cpp)
    demand = body(zone, DEMAND_SIG)
    plan_room = body(cache, PLAN_ROOM_SIG)
    return (bool(fit)
            and ordered(fit, FIT_PLAN, FIT_HELD_OUT, FIT_MEASURED, FIT_ROOM, FIT_FIELDS, FIT_DEMAND,
                        FIT_DEMAND_FROM_TERMS, FIT_FITS)
            and fit.count("in.compute_room_n_ubatch =") == 1 and fit.count("in.compute_room_bytes =") == 1
            and fit.count("in.compute_room_measured_n_ubatch =") == 1 and fit.count("in.held_out_n_ubatch =") == 1
            and fit.count("unified_cache_get_planned_compute_term_n_ubatch(") == 2
            and ROOM_HELPER_RULE in body(cache, ROOM_HELPER_SIG)
            and bool(plan_room) and ordered(plan_room, PLAN_ROOM_GATE, PLAN_ROOM_EXPLICIT, PLAN_ROOM_MEASURED)
            and "planner_n_ubatch" not in plan_room and "planner_n_ubatch" not in fit
            and CREDIT_RULE in body(zone, CREDIT_SIG)
            and bool(demand) and ordered(demand, DEMAND_CREDIT, DEMAND_BOUND)
            and body(zone, DEMAND_READER_SIG) == DEMAND_READER)


def claim_fit_reads_the_rung_around_the_bytes(sycl_cpp: str) -> bool:
    """The fit reads the measured rung, then the term's bytes, then the rung again, in that order, before the room is
    asked. A rung that changed between the two reads withholds both: 0 term bytes into the room and rung 0. Each getter
    is read where the order says and nowhere else in the fit, and the first rung and the bytes reach the room only
    through the guard, so a mismatch can remove a credit and never grant one."""
    fit = body(norm(sycl_cpp), FIT_SIG)
    return (bool(fit)
            and ordered(fit, FIT_MEASURED, FIT_TERM_BYTES, FIT_RUNG_AGAIN, FIT_WITHHOLD, FIT_ROOM)
            and fit.count("unified_cache_get_planned_compute_term_n_ubatch(") == 2
            and fit.count("unified_cache_get_planned_compute_term_bytes(") == 1
            and len(re.findall(r"\bterm_bytes\b", fit)) == 2 and len(re.findall(r"\bmeasured_first\b", fit)) == 3
            and len(re.findall(r"\brung_unchanged\b", fit)) == 3)


def claim_refusals_print_the_measured_rung(sycl_cpp: str) -> bool:
    """Both hold-spill refusals print the room as its bytes, its rung and the rung the term was measured at, from the
    fit's answer, which copies the measured rung from the fit's inputs once; the old format, which named the room's
    rung alone, is printed nowhere."""
    sycl = norm(sycl_cpp)
    answer = struct_text(sycl, ANSWER_SIG)
    fit = body(sycl, FIT_SIG)
    sites = (body(sycl, REFUSAL_HEADROOM_SIG), body(sycl, REFUSAL_REALIZED_SIG))
    return (ANSWER_MEASURED in answer and bool(fit) and fit.count(FIT_ANSWER_MEASURED) == 1
            and all(bool(site) and site.count(ROOM_FORMAT) == 1 and site.count(ROOM_ARGS) == 1 for site in sites)
            and ROOM_FORMAT_OLD not in sycl)


def claim_fit_reads_the_load_planning_micro_batch(sycl_cpp: str, cache_cpp: str) -> bool:
    """The planning micro-batch the fit credits at is the load's, recorded at the inventory intake through the store
    rule and read through its getter. The runtime context transaction, which rewrites the plan's planner_n_ubatch with
    the context's micro-batch, records nothing, and the record has no other writer."""
    sycl = norm(sycl_cpp)
    cache = norm(cache_cpp)
    populate = body(sycl, STAGE_SIG)
    txn = body(sycl, TXN_SIG)
    return (bool(populate) and PLANNING_SET in populate
            and sycl.count("unified_cache_set_planned_compute_term_n_ubatch(") == 1
            and bool(txn) and "unified_cache_set_planned_compute_term_n_ubatch(" not in txn
            and PLANNING_SETTER_RULE in body(cache, PLANNING_SETTER_SIG)
            and PLANNING_GETTER_RULE in body(cache, PLANNING_GETTER_SIG)
            and cache.count("g_planned_compute_term_n_ubatch[device_id]") == 3)


def claim_planning_record_warns_once(cache_cpp: str) -> bool:
    """The setter reads whether a load holds a term from the device's merged compute term before the store rule,
    moves the record through a compare-exchange loop, never a plain store, and WARNs only behind
    zone_compute_term_n_ubatch_turns_off(), so the one store that turns the record off is the one that WARNs; the WARN
    is written nowhere else."""
    cache = norm(cache_cpp)
    setter = body(cache, PLANNING_SETTER_SIG)
    return (bool(setter) and ordered(setter, PLANNING_TERM_LIVE, PLANNING_SETTER_RULE, PLANNING_CAS_LOOP,
                                     PLANNING_WARN_GUARD, PLANNING_WARN_TEXT)
            and ".store(" not in setter
            and cache.count(PLANNING_WARN_TEXT) == 1)


def claim_planning_micro_batch_is_the_measure_shape(model_cpp: str, ladder_h: str, measure_h: str,
                                                    sycl_cpp: str = "") -> bool:
    """The recorded micro-batch is the one the compute term was measured at: the measure's params read the shape,
    the shape falls back to the auto ladder's bottom rung, the inventory carries the same resolver's answer, and the
    backend records it (the planning micro-batch only for a libllama that sent none). The inventory's own planning
    micro-batch is still the ladder's bottom rung, the fallback both sides use."""
    inv = INVENTORY_N_UBATCH_RE.findall(model_cpp)
    ladder = LADDER_RE.findall(ladder_h)
    measure = body(norm(measure_h), MEASURE_SIG)
    shape = body(norm(measure_h), SHAPE_SIG)
    return (len(inv) == 1 and len(ladder) == 1 and inv[0] == ladder[0]
            and bool(measure) and MEASURE_N_UBATCH in measure
            and bool(shape) and norm(SHAPE_FALLBACK) in shape
            and norm(INVENTORY_MEASURE) in norm(model_cpp)
            and (not sycl_cpp or norm(MEASURE_READER) in norm(sycl_cpp)))


def claim_grown_zone_is_announced(sycl_cpp: str, zone_cpp: str, zone_hpp: str = ZONE_HPP) -> bool:
    """A load whose plan was packed against a RUNTIME zone an earlier load grew says so in ONE WARN after its late
    plan, and only when the live zone is larger than the zone the arena reserves for the plan (the larger of the floor
    and the requirement, rounded up to the arena's grain): the first load of a process, whose zone is its own plan's,
    never prints it."""
    sycl = norm(sycl_cpp)
    late = body(sycl, SET_INV_SIG)
    kept = body(sycl, KEPT_SIG)
    return (bool(late) and late.count(LATE_PLAN) == 1
            and sycl.count("ggml_sycl_warn_runtime_zone_kept_from_earlier_load(") == 2
            and bool(kept) and ordered(kept, KEPT_READS, KEPT_LIVE, KEPT_FLOOR, KEPT_GATE, KEPT_WARN)
            and kept.count("GGML_LOG_") == 1
            and KEPT_RULE in body(norm(zone_cpp), KEPT_RULE_SIG)
            and RESERVED_RULE in body(norm(zone_hpp), RESERVED_SIG))


def claim_runtime_zone_is_one_reservation(zone_hpp: str, zone_cpp: str, cache_cpp: str, admission_cpp: str,
                                          sycl_cpp: str) -> bool:
    """The RUNTIME zone is reserved, planned, planned against and compared through one checked helper: the arena's
    reserve, the zone ensure_planned_arena_zones() plans, the explicit micro-batch's room, the grown-zone rule and its
    WARN each call zone_runtime_reserved_bytes(), and none of them rounds the zone itself. The ensure asks it twice
    more: for the sum of the models' own dense scratch sets, which floors the zone it plans, and for the RUNTIME zone
    as the reserve rounds it, which the SCRATCH zone's room counts in the tail. The helper
    takes the larger of the floor and the requirement and rounds it up to the arena's named grain with the addition
    checked, and the cache asserts the grain is the zone allocator's block grain."""
    hpp = norm(zone_hpp)
    cache = norm(cache_cpp)
    reserve = body(cache, ARENA_RESERVE_SIG)
    ensure = body(cache, ENSURE_SIG)
    room = body(norm(admission_cpp), ROOM_ZONE_SIG)
    rule = body(norm(zone_cpp), KEPT_RULE_SIG)
    kept = body(norm(sycl_cpp), KEPT_SIG)
    sites = (reserve, room, rule, kept)
    return (ARENA_ALIGNMENT in hpp and cache.count(ARENA_GRAIN_ASSERT) == 1
            and RESERVED_RULE in body(hpp, RESERVED_SIG)
            and all(site.count("zone_runtime_reserved_bytes(") == 1 for site in sites)
            and ensure.count("zone_runtime_reserved_bytes(") == 3 and ENSURE_ROOM_CALL in ensure
            and ENSURE_SUM_CALL in ensure
            and ARENA_RESERVE_CALL in reserve and "runtime_bytes = (runtime_bytes +" not in reserve
            and ENSURE_CALL in ensure and "runtime_zone = planned_runtime_scratch;" not in ensure
            and ROOM_ZONE_CALL in room and "align" not in room
            and KEPT_RULE in rule and "std::max(" not in rule
            and KEPT_GATE in kept and KEPT_WARN in kept and "std::max(" not in kept)


def claim_planner_moves_only_experts(cache_cpp: str, cache_hpp: str = CACHE_HPP) -> bool:
    """The room is a named hold on the routed-expert budget, taken after the KV context room and before the pack's
    stats, against what the dense weights, their KV and that room left, so it never moves a dense layer or KV. The
    pack predicate is the budget less the hold. What it moved is net, as the KV context room counts its cost: both
    packs' device triplets are counted, the bytes moved are the difference, and the layers are the ones the real pack
    keeps fewer triplets in. Counting the triplets that fit the larger budget and not the real one over-states it,
    because that budget can take a larger triplet and skip smaller ones the real pack placed. The hold is the whole
    room on PLACE and GROW_ZONE alike, with the part the zone already holds returned first, so the plan the load grows
    the zone for is the plan it keeps."""
    cache = norm(cache_cpp)
    planner = body(cache, PLANNER_SIG)
    hold = body(cache, HOLD_SIG)
    return (bool(planner)
            and ordered(planner, KV_ROOM, HOLD_CALL, STATS_DECL, WITHOUT_ROOM, PACK_PREDICATE, MOVED, MOVED_LAYERS)
            and planner.count(PACK_PREDICATE) == 1 and planner.count("plan.explicit_ubatch.moved_layers") == 1
            and MOVED_NET in struct_text(norm(cache_hpp), XUB_STRUCT)
            and bool(hold) and ordered(hold, DECIDE, HOLD_REASON, HOLD_GATE, HOLD_STEPS))


def claim_load_grows_the_zone_before_the_plan(sycl_cpp: str) -> bool:
    """A room the experts can give grows the RUNTIME zone for the micro-batch, and the plan the load keeps is made
    again with the room held. A zone that cannot grow gets the load's planning shape back and is planned without the
    room, so no expert leaves the device for a zone that did not grow: the load's planning-shape plan."""
    store = body(norm(sycl_cpp), STORE_SIG)
    return (bool(store)
            and ordered(store, LAMBDA_ROOM, FIRST_PLAN, GROW_BRANCH, GROW_PUBLISH, GROW_REPLAN, GROW_FALLBACK,
                        FALLBACK_PLAN)
            and store.count("plan_single_device(false)") == 1 and store.count(RING_DROP_PLAN) == 1)


def claim_held_room_is_republished_before_the_plan(sycl_cpp: str) -> bool:
    """Before the first plan, the room is filled from the plan as published and, when the planner's decision with no
    expert budget is PLACE (the zone already holds the room: an earlier stage of the load or an earlier load in the
    process grew it), the micro-batch's ring and dense scratch are published again so the plan reads them; a publish
    that fails part-way publishes the planning shape again, as the fallback does. The predicate is the decision, not a
    copy of its rule."""
    store = body(norm(sycl_cpp), STORE_SIG)
    return (bool(store) and ordered(store, PRE_FILL, PRE_GATE, FIRST_PLAN, GROW_BRANCH)
            and store.count(PRE_GATE) == 1 and "room_reserved_bytes >=" not in store)


def claim_failed_growth_warns(sycl_cpp: str) -> bool:
    """A zone that could not grow is said once, at WARN, after the fallback plan: the micro-batch the user named is not
    placed, and the line names the RUNTIME bytes the arena could not reserve."""
    store = body(norm(sycl_cpp), STORE_SIG)
    return bool(store) and ordered(store, GROW_FALLBACK, FALLBACK_PLAN, REVERT_WARN) and store.count(REVERT_WARN) == 1


def claim_transport_names_no_micro_batch_for_auto(llama_h: str, model_cpp: str, sycl_cpp: str, common_cpp: str,
                                                  bench_cpp: str, sycl_h: str = SYCL_H) -> bool:
    """The micro-batch the caller names reaches the planner, and neither caller names one when the backend picks the
    micro-batch itself, so the auto-ubatch trial's rungs never match a placed micro-batch. llama-bench reloads the
    model when the named micro-batch changes."""
    model = norm(model_cpp)
    sycl = norm(sycl_cpp)
    bench = norm(bench_cpp)
    bench_hint = body(bench, BENCH_HINT_SIG)
    return (PARAM_FIELD in norm(llama_h) and len(MODEL_DEFAULT_RE.findall(model_cpp)) == 1
            and INVENTORY_SET in body(model, POPULATE_SIG) and model.count(CALLER_PASSES) == 2
            and BACKEND_COPY in body(sycl, INTAKE_SIG) and INTAKE_CALL in body(sycl, STAGE_SIG) and OFFSET_PIN in sycl
            and HEADER_SIZE_PIN in norm(sycl_h) and HEADER_OFFSET_PIN in norm(sycl_h)
            and COMMON_NONE in norm(common_cpp)
            and bool(bench_hint) and bench_hint.lstrip("{ ").startswith(BENCH_NONE)
            and BENCH_SET in bench and BENCH_EQUAL in bench)


def claim_bench_reloads_only_on_a_micro_batch_change(bench_cpp: str) -> bool:
    """llama-bench reloads the model when the named micro-batch changes and at no other test boundary: the hint reads
    -b and -ub and nothing sized by the context, so `-ub 512 -p 512 -n 128` loads once, and "-ub auto" and a build
    without the SYCL backend name none, so they never reload on it."""
    bench_hint = body(norm(bench_cpp), BENCH_HINT_SIG)
    return (bool(bench_hint) and bench_hint.lstrip("{ ").startswith(BENCH_NONE)
            and bench_hint.count("return ") == 2 and BENCH_RETURN in bench_hint
            and "n_ctx" not in bench_hint and "n_prompt" not in bench_hint and "n_gen" not in bench_hint)


def test_placement_is_one_warn_line():
    assert claim_placement_is_one_warn_line(SYCL_CPP, CACHE_CPP, CACHE_HPP)


def test_refusal_names_the_largest_fit():
    assert claim_refusal_names_the_largest_fit(SYCL_CPP, ADMISSION_CPP)


def test_load_ring_is_kept_for_smaller_contexts():
    assert claim_load_ring_is_kept_for_smaller_contexts(SYCL_CPP, ADMISSION_CPP, ADMISSION_HPP)


def test_fit_credits_the_placed_compute_room():
    assert claim_fit_credits_the_placed_compute_room(SYCL_CPP, ZONE_CPP, CACHE_CPP)


def test_fit_reads_the_rung_around_the_bytes():
    assert claim_fit_reads_the_rung_around_the_bytes(SYCL_CPP)


def test_refusals_print_the_measured_rung():
    assert claim_refusals_print_the_measured_rung(SYCL_CPP)


def test_mutant_refusal_prints_the_room_rung_alone_fails():
    """The old format: a log reader cannot tell the placed rung from the one the term was measured at."""
    n = norm(SYCL_CPP)
    assert n.count(ROOM_FORMAT) == 2
    assert not claim_refusals_print_the_measured_rung(n.replace(ROOM_FORMAT, ROOM_FORMAT_OLD, 1))


def test_mutant_refusal_prints_the_room_rung_twice_fails():
    n = norm(SYCL_CPP)
    assert n.count(ROOM_ARGS) == 2
    assert not claim_refusals_print_the_measured_rung(
        n.replace(ROOM_ARGS, ROOM_ARGS.replace("a.compute_room_measured_n_ubatch", "a.compute_room_n_ubatch"), 1))


def test_mutant_answer_never_carries_the_measured_rung_fails():
    assert not claim_refusals_print_the_measured_rung(_once(SYCL_CPP, FIT_ANSWER_MEASURED, ""))


def test_fit_reads_the_load_planning_micro_batch():
    assert claim_fit_reads_the_load_planning_micro_batch(SYCL_CPP, CACHE_CPP)


def test_planning_record_warns_once():
    assert claim_planning_record_warns_once(CACHE_CPP)


def test_planning_micro_batch_is_the_measure_shape():
    assert claim_planning_micro_batch_is_the_measure_shape(MODEL_CPP, AUTO_UBATCH_H, MEASURE_H, SYCL_CPP)


def test_grown_zone_is_announced():
    assert claim_grown_zone_is_announced(SYCL_CPP, ZONE_CPP)


def test_runtime_zone_is_one_reservation():
    assert claim_runtime_zone_is_one_reservation(ZONE_HPP, ZONE_CPP, CACHE_CPP, ADMISSION_CPP, SYCL_CPP)


def test_planner_moves_only_experts():
    assert claim_planner_moves_only_experts(CACHE_CPP)


def test_load_grows_the_zone_before_the_plan():
    assert claim_load_grows_the_zone_before_the_plan(SYCL_CPP)


def test_bench_reloads_only_on_a_micro_batch_change():
    assert claim_bench_reloads_only_on_a_micro_batch_change(BENCH_CPP)


def test_failed_growth_warns():
    assert claim_failed_growth_warns(SYCL_CPP)


def test_held_room_is_republished_before_the_plan():
    assert claim_held_room_is_republished_before_the_plan(SYCL_CPP)


def test_transport_names_no_micro_batch_for_auto():
    assert claim_transport_names_no_micro_batch_for_auto(LLAMA_H, MODEL_CPP, SYCL_CPP, COMMON_CPP, BENCH_CPP)


# ---- mutants: each must turn its claim red --------------------------------------------------------------------------


def _once(text: str, old: str, new: str) -> str:
    """`text` normalized, with the one occurrence of `old` (matched on normalized text) replaced by `new`."""
    n = norm(text)
    assert n.count(old) == 1, f"mutant anchor must match exactly once: {old!r} x{n.count(old)}"
    return n.replace(old, new, 1)


def _one_warn(sycl_cpp: str = None, cache_cpp: str = None, cache_hpp: str = None) -> bool:
    return claim_placement_is_one_warn_line(sycl_cpp if sycl_cpp is not None else SYCL_CPP,
                                            cache_cpp if cache_cpp is not None else CACHE_CPP,
                                            cache_hpp if cache_hpp is not None else CACHE_HPP)


def test_mutant_decision_line_at_info_fails():
    """Below default verbosity the decision is invisible, which is how the refusal it replaces read as no row."""
    assert not _one_warn(_once(SYCL_CPP, WARN_LITERAL, WARN_LITERAL.replace("GGML_LOG_WARN(", "GGML_LOG_INFO(", 1)))


def test_mutant_decision_line_without_the_bytes_moved_fails():
    assert not _one_warn(
        _once(SYCL_CPP, WARN_LITERAL,
              WARN_LITERAL.replace("it re-placed %.1f MB of routed experts", "it re-placed routed experts", 1)
              .replace(" xub.moved_bytes() / mb,", "", 1)))


def test_mutant_decision_line_every_context_fails():
    """Without the mark in the rule every later context would print it again: llama-bench opens one context per
    instance on one model, so a -d or -fa list printed it twice with no expert moving."""
    assert not _one_warn(cache_cpp=_once(CACHE_CPP, ANNOUNCES_RULE, ANNOUNCES_RULE.replace(" && !xub.announced", "", 1)))


def test_mutant_decision_line_for_a_probe_fails():
    """A probe places nothing; the auto-ubatch trial runs in probe mode."""
    assert not _one_warn(cache_cpp=_once(CACHE_CPP, ANNOUNCES_RULE, ANNOUNCES_RULE.replace("!probe_mode && ", "", 1)))


def test_mutant_decision_line_for_a_room_that_moved_nothing_fails():
    """A room the weight zone's slack held moved no expert, so there is nothing to announce at WARN."""
    assert not _one_warn(
        cache_cpp=_once(CACHE_CPP, ANNOUNCES_RULE, ANNOUNCES_RULE.replace(" && xub.moved_bytes() > 0", "", 1)))


def test_mutant_decision_line_keyed_on_the_triplet_count_fails():
    """With triplets of unequal size the device can keep as many triplets and still hold fewer bytes, so a rule that
    reads the count leaves a room that cost device bytes unannounced."""
    assert not _one_warn(
        cache_cpp=_once(CACHE_CPP, ANNOUNCES_RULE,
                        ANNOUNCES_RULE.replace("xub.moved_bytes() > 0", "xub.expert_groups_without > xub.expert_groups",
                                               1)))


def test_mutant_commit_site_not_announced_fails():
    assert not _one_warn(_once(SYCL_CPP, ANNOUNCE_COMMIT, "announce_kv_host_demotions(*immutable->plan);"))


def test_mutant_mark_never_set_fails():
    """The announcing context publishes no mark, so every later context announces again."""
    assert not _one_warn(_once(SYCL_CPP, WARN_MARK, ""))


def test_mutant_mark_set_after_publish_fails():
    """A mark set once next_plan has been moved into the published snapshot never reaches it."""
    n = _once(SYCL_CPP, WARN_MARK, "")
    assert n.count(PUBLISH) == 1
    assert not _one_warn(n.replace(PUBLISH, PUBLISH + " " + WARN_MARK, 1))


def test_mutant_mark_reset_after_the_plan_copy_fails():
    """The previous context's mark is dropped from the copy, so this context announces again."""
    assert not _one_warn(_once(SYCL_CPP, PLAN_COPY, PLAN_COPY + " next_plan.explicit_ubatch.announced = false;"))


def test_mutant_demoted_plan_drops_the_mark_fails():
    """The KV demotion's working copy comes back without the decision, and with it the mark."""
    assert not _one_warn(_once(SYCL_CPP, DEMOTED_COPY, DEMOTED_COPY + " demoted_plan.explicit_ubatch = {};"))


def test_mutant_warn_gated_on_the_previous_micro_batch_fails():
    """The old gate: any context of another micro-batch reset it, so the named micro-batch's next context printed it
    again with no expert moving."""
    assert not _one_warn(
        _once(SYCL_CPP, WARN_GATE, "if (warn && current->kv_info.n_ubatch != next_kv_info.n_ubatch) {"))


def test_mutant_warn_filtered_by_the_context_micro_batch_fails():
    """With -p below -ub every context resolves a micro-batch other than the placed one, so a load that moved experts
    announced nothing at default verbosity."""
    assert not _one_warn(
        _once(SYCL_CPP, ANNOUNCE_FOR,
              "if (xub.action != ggml_sycl::pp_moe_onednn_explicit_ubatch_action::PLACE || "
              "xub.n_ubatch != next_kv_info.n_ubatch) { return; }"))


def test_mutant_mark_field_without_a_default_fails():
    """A load's fresh plan must start unmarked, or its first context never announces."""
    assert not _one_warn(cache_hpp=_once(CACHE_HPP, XUB_MARK_FIELD, "bool announced;"))


def test_mutant_refusal_without_the_largest_fit_fails():
    """The figure is what the user needs to retry with, and only a refusal has a retry to name."""
    assert not claim_refusal_names_the_largest_fit(_once(SYCL_CPP, FITS, ""), ADMISSION_CPP)


def test_mutant_refusal_literal_reworded_fails():
    assert not claim_refusal_names_the_largest_fit(
        _once(SYCL_CPP, REFUSE_LITERAL, REFUSE_LITERAL.replace("re-placed to the host tier", "evicted", 1)),
        ADMISSION_CPP)


def test_mutant_refusal_after_the_ring_replan_fails():
    """After the re-plan the legacy refusal (no largest fit) would answer first."""
    n = _once(SYCL_CPP, RING_REPLAN, "")
    at = n.find(REFUSE_FOR)
    assert at >= 0
    assert not claim_refusal_names_the_largest_fit(n[:at] + RING_REPLAN + " " + n[at:], ADMISSION_CPP)


def test_mutant_largest_fit_not_from_the_ring_arithmetic_fails():
    assert not claim_refusal_names_the_largest_fit(
        SYCL_CPP, _once(ADMISSION_CPP, LARGEST_FIT, "decision.largest_fitting_n_ubatch = in.n_ubatch_default;"))


def _ring_kept(sycl_cpp: str = None, admission_cpp: str = None) -> bool:
    return claim_load_ring_is_kept_for_smaller_contexts(
        sycl_cpp if sycl_cpp is not None else SYCL_CPP,
        admission_cpp if admission_cpp is not None else ADMISSION_CPP, ADMISSION_HPP)


def test_mutant_ring_replanned_for_the_context_micro_batch_fails():
    """The depth-sweep refusal: a -n 128 context shrank the placed ring, and the next -p 512 context could not regrow
    it in a zone with no slack beyond its terms."""
    assert not _ring_kept(sycl_cpp=_once(SYCL_CPP, RING_REPLAN,
                                         RING_REPLAN.replace("ring_n_ubatch", "next_kv_info.n_ubatch", 1)))


def test_mutant_ring_kept_from_the_live_ring_fails():
    """The live ring's micro-batch is what the last context re-planned it for: a ring a larger context grew would be
    kept for every smaller context after it, holding room no context of the load asked for."""
    assert not _ring_kept(sycl_cpp=_once(
        SYCL_CPP, RING_N_UBATCH,
        RING_N_UBATCH.replace("get_planned_pp_moe_onednn_load_n_ubatch", "get_planned_pp_moe_onednn_n_ubatch", 1)))


def test_mutant_ring_kept_only_for_a_placed_micro_batch_fails():
    """The Inkling B50 refusal (Task 29i, llama.cpp-0c4a): the ring kept only for a PLACED explicit micro-batch, so
    the default plan's tg128 context released the load's 512 ring and could not admit a 128 one beside bytes no term
    names (llama.cpp-tyol)."""
    assert not _ring_kept(admission_cpp=_once(
        ADMISSION_CPP, RING_HELPER_RULE, "return n_ubatch;"))


def test_mutant_ring_kept_for_a_larger_context_fails():
    """A context above the load's micro-batch would dispatch more rows than the kept ring's slots hold."""
    assert not _ring_kept(admission_cpp=_once(ADMISSION_CPP, RING_HELPER_RULE,
                                              RING_HELPER_RULE.replace(" && n_ubatch <= load_n_ubatch", "", 1)))


def test_mutant_ring_kept_for_a_context_naming_no_micro_batch_fails():
    """A context at 0 names no micro-batch: the re-plan reports it rather than answer for it."""
    assert not _ring_kept(admission_cpp=_once(ADMISSION_CPP, RING_HELPER_RULE,
                                              RING_HELPER_RULE.replace("n_ubatch != 0 && ", "", 1)))


def test_mutant_load_record_not_written_by_the_intake_fails():
    """Without the intake's write, a load that never re-publishes its micro-batch keeps the previous load's record."""
    assert not _ring_kept(sycl_cpp=_once(SYCL_CPP, INTAKE_LOAD_RECORD, ""))


def test_mutant_load_record_not_written_by_the_micro_batch_publish_fails():
    """A placed explicit micro-batch and a fallback to the planning shape publish through
    ggml_sycl_publish_load_ubatch_scratch: without its write the record names a ring the zone was not sized for."""
    assert not _ring_kept(sycl_cpp=_once(SYCL_CPP, PUBLISH_LOAD_RECORD, ""))


def test_mutant_load_record_written_by_the_replan_fails():
    """A re-plan that wrote the record would make the live ring the load's, as the live-ring mutant does."""
    assert not _ring_kept(sycl_cpp=_once(
        SYCL_CPP, REPLAN_IDEMPOTENT,
        REPLAN_IDEMPOTENT + " ggml_sycl::unified_cache_set_planned_pp_moe_onednn_load_n_ubatch(device, n_ubatch);"))


def test_mutant_fit_credits_an_unplaced_room_fails():
    """A GROW_ZONE or REFUSE decision did not size the zone for the micro-batch, so there is no room to credit."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, ZONE_CPP,
        _once(CACHE_CPP, ROOM_HELPER_RULE,
              ROOM_HELPER_RULE.replace("xub.action == pp_moe_onednn_explicit_ubatch_action::PLACE && ", "", 1)))


def test_mutant_fit_room_without_the_helper_fails():
    """The term read straight from the getter credits a rung no PLACE decision sized the zone for."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_ROOM,
              "const size_t room_bytes = ggml_sycl::unified_cache_get_planned_compute_term_bytes(q.device); "
              "room_n_ubatch = room_plan->explicit_ubatch.n_ubatch;"), ZONE_CPP, CACHE_CPP)


def test_mutant_fit_credits_another_device_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, ZONE_CPP,
        _once(CACHE_CPP, PLAN_ROOM_GATE, PLAN_ROOM_GATE.replace(" && plan.device_id == device", "", 1)))


def test_mutant_fit_planning_micro_batch_from_the_published_plan_fails():
    """The published plan's planner_n_ubatch is the context's rung, so the credit would follow every rung."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_MEASURED,
              FIT_MEASURED.replace("ggml_sycl::unified_cache_get_planned_compute_term_n_ubatch(q.device)",
                                   "room_plan->planner_n_ubatch", 1)), ZONE_CPP, CACHE_CPP)


def test_mutant_fit_never_reads_the_rung_again_fails():
    """One read of each cannot tell a rung that the next load replaced after the bytes were read."""
    assert not claim_fit_reads_the_rung_around_the_bytes(
        _once(SYCL_CPP, FIT_RUNG_AGAIN, "const bool rung_unchanged = true;"))


def test_mutant_fit_passes_the_bytes_through_a_mismatch_fails():
    """The mismatch ignored: the term's bytes reach the room whatever the second read said."""
    assert not claim_fit_reads_the_rung_around_the_bytes(
        _once(SYCL_CPP, FIT_ROOM, FIT_ROOM.replace("rung_unchanged ? term_bytes : 0", "term_bytes", 1)))


def test_mutant_fit_keeps_the_rung_through_a_mismatch_fails():
    """The mismatch ignored for the rung: a no-record rung would be credited against a replaced record."""
    assert not claim_fit_reads_the_rung_around_the_bytes(
        _once(SYCL_CPP, FIT_WITHHOLD, "const uint32_t measured_n_ubatch = measured_first;"))


def test_mutant_fit_reads_the_rung_again_before_the_bytes_fails():
    """Both rung reads before the bytes prove nothing about the bytes."""
    n = _once(SYCL_CPP, FIT_RUNG_AGAIN, "")
    assert n.count(FIT_TERM_BYTES) == 1
    assert not claim_fit_reads_the_rung_around_the_bytes(
        n.replace(FIT_TERM_BYTES, FIT_RUNG_AGAIN + " " + FIT_TERM_BYTES, 1))


def test_mutant_fit_reads_the_bytes_a_second_time_fails():
    """A second bytes read after the guard could belong to a later load than the rung."""
    assert not claim_fit_reads_the_rung_around_the_bytes(
        _once(SYCL_CPP, FIT_ROOM,
              FIT_ROOM.replace("rung_unchanged ? term_bytes : 0",
                               "rung_unchanged ? ggml_sycl::unified_cache_get_planned_compute_term_bytes(q.device) : 0",
                               1)))


def test_mutant_plan_room_reads_the_plan_field_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, ZONE_CPP,
        _once(CACHE_CPP, PLAN_ROOM_MEASURED,
              PLAN_ROOM_MEASURED.replace("measured_n_ubatch", "plan.planner_n_ubatch")))


def test_mutant_plan_room_credits_a_named_micro_batch_it_did_not_place_fails():
    """A grow-zone or refused micro-batch sized no room at the planning shape either."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, ZONE_CPP,
        _once(CACHE_CPP, PLAN_ROOM_MEASURED,
              PLAN_ROOM_MEASURED.replace(
                  "plan.explicit_ubatch.action == pp_moe_onednn_explicit_ubatch_action::NONE && ", "", 1)))


def test_mutant_credit_given_to_the_held_out_rung_fails():
    """The rung whose own buffer the hold kept out was not served by the zone, so it cannot be credited."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, _once(ZONE_CPP, CREDIT_RULE, CREDIT_RULE.replace(" || n_ubatch == in.held_out_n_ubatch", "", 1)),
        CACHE_CPP)


def test_mutant_fit_never_names_the_held_out_rung_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, "in.held_out_n_ubatch = held_out ? (have_epoch ? epoch_n_ubatch : q.n_ubatch) : 0;",
              "in.held_out_n_ubatch = 0;"), ZONE_CPP, CACHE_CPP)


def test_mutant_fit_charges_the_asked_rung_for_the_epoch_spills_fails():
    """A settle check asks a smaller rung after a losing one: the losing rung's spills would charge the asked one."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, "(have_epoch ? epoch_n_ubatch : q.n_ubatch)", "q.n_ubatch"), ZONE_CPP, CACHE_CPP)


def test_mutant_credit_without_the_measured_rung_bound_fails():
    """A rung between the measured rung and a larger placed micro-batch would be credited a term measured smaller."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP,
        _once(ZONE_CPP, CREDIT_RULE,
              CREDIT_RULE.replace(" && n_ubatch <= in.compute_room_measured_n_ubatch", "", 1)), CACHE_CPP)


def test_mutant_fit_tells_a_measured_rung_without_a_room_fails():
    """A measured rung beside a 0-byte room would credit rungs without a record against nothing."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, "room_bytes != 0 ? measured_n_ubatch : 0;", "measured_n_ubatch;"), ZONE_CPP, CACHE_CPP)


def test_mutant_fit_holds_out_every_rung_fails():
    """A held-out record that switches the room off names a width below one the zone was planned to serve."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, "in.compute_room_bytes = room_bytes;", "in.compute_room_bytes = held_out ? 0 : room_bytes;"),
        ZONE_CPP, CACHE_CPP)


def test_mutant_fit_never_reads_the_held_out_record_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_HELD_OUT,
              FIT_HELD_OUT.replace("held_out = totals.raw_count != 0 || totals.raw_full_count != 0;",
                                   "held_out = false;")),
        ZONE_CPP, CACHE_CPP)


def test_mutant_fit_blind_to_a_raw_placement_of_a_full_zone_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_HELD_OUT, FIT_HELD_OUT.replace(" || totals.raw_full_count != 0", "")),
        ZONE_CPP, CACHE_CPP)


def test_mutant_fit_consumes_the_held_out_record_fails():
    """A take resets the counters the realized refusal then reports."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_HELD_OUT,
              FIT_HELD_OUT.replace("unified_cache_get_recent_planned_hold_spills(",
                                   "unified_cache_take_planned_hold_spills(")), ZONE_CPP, CACHE_CPP)


def test_mutant_planning_micro_batch_recorded_by_the_transaction_fails():
    """The transaction would record the context's rung, the value the published plan already carries."""
    txn = body(norm(SYCL_CPP), TXN_SIG)
    assert txn
    n = _once(SYCL_CPP, PLANNING_SET, "")
    n = n.replace(txn, txn[:-1] + " " + PLANNING_SET.replace("ggml_sycl_inventory_measure_n_ubatch(inventory)",
                                                             "next_kv_info.n_ubatch") + " }", 1)
    assert not claim_fit_reads_the_load_planning_micro_batch(n, CACHE_CPP)


def test_mutant_planning_micro_batch_never_recorded_fails():
    assert not claim_fit_reads_the_load_planning_micro_batch(_once(SYCL_CPP, PLANNING_SET, ""), CACHE_CPP)


def test_mutant_planning_record_skips_the_store_rule_fails():
    """A plain store would let the last load win where two loads disagree, a credit at the wrong shape."""
    assert not claim_fit_reads_the_load_planning_micro_batch(
        SYCL_CPP, _once(CACHE_CPP, PLANNING_SETTER_RULE, "uint32_t next = n_ubatch;"))


def test_mutant_planning_warn_on_any_mark_fails():
    """A WARN on any store that leaves the mark would repeat on every later disagreeing load."""
    assert not claim_planning_record_warns_once(
        _once(CACHE_CPP, "if (zone_compute_term_n_ubatch_turns_off(stored, next)) {",
              "if (next == k_zone_compute_term_n_ubatch_disagreed) {"))


@pytest.mark.parametrize("constant", ["false", "true"])
def test_mutant_planning_record_term_live_constant_fails(constant):
    """A liveness that is not read from the merged term: false lets the last load win while two loads are live, a
    credit at the wrong shape; true keeps a record turned off after every load that held a term is gone."""
    assert not claim_planning_record_warns_once(
        _once(CACHE_CPP, PLANNING_TERM_LIVE, f"const bool term_live = {constant};"))


def test_mutant_planning_record_plain_store_fails():
    """A plain store lets two racing loads both see the transition, and both WARN."""
    assert not claim_planning_record_warns_once(
        _once(CACHE_CPP, PLANNING_CAS_LOOP,
              "g_planned_compute_term_n_ubatch[device_id].store(next, std::memory_order_release);"))


def test_mutant_planning_getter_reads_the_disagreement_mark_fails():
    assert not claim_fit_reads_the_load_planning_micro_batch(
        SYCL_CPP,
        _once(CACHE_CPP, PLANNING_GETTER_RULE,
              "return g_planned_compute_term_n_ubatch[device_id].load(std::memory_order_acquire);"))


@pytest.mark.parametrize("where", ["inventory", "ladder", "measure"])
def test_mutant_planning_micro_batch_moves_apart_from_the_measure_fails(where):
    """Moving any one of the three makes the recorded micro-batch a shape the term was not measured at."""
    model, ladder, measure = MODEL_CPP, AUTO_UBATCH_H, MEASURE_H
    if where == "inventory":
        m = INVENTORY_N_UBATCH_RE.search(model)
        assert m
        model = model[:m.start(1)] + str(int(m.group(1)) * 2) + model[m.end(1):]
    elif where == "ladder":
        m = LADDER_RE.search(ladder)
        assert m
        ladder = ladder[:m.start(1)] + str(int(m.group(1)) // 2) + ladder[m.end(1):]
    else:
        measure = re.sub(r"n_ubatch_hint(\s*):(\s*)llama_auto_ubatch_ladder\[0\];",
                         r"n_ubatch_hint\1:\2llama_auto_ubatch_ladder[1];", measure, count=1)
        assert measure != MEASURE_H
    assert not claim_planning_micro_batch_is_the_measure_shape(model, ladder, measure)


@pytest.mark.parametrize("where", ["params", "inventory", "reader"])
def test_mutant_recorded_micro_batch_not_the_measured_one_fails(where):
    """The measure back at a fixed rung, the inventory sending the planning rung, or the backend reading the planning
    rung over the field: each records a micro-batch the term was not measured at."""
    model, measure, sycl = MODEL_CPP, MEASURE_H, SYCL_CPP
    if where == "params":
        measure = _once(MEASURE_H, MEASURE_N_UBATCH, "params.n_ubatch = llama_auto_ubatch_ladder[0];")
    elif where == "inventory":
        model = _once(MODEL_CPP, INVENTORY_MEASURE, "inventory.n_ubatch_measure = inventory.n_ubatch;")
    else:
        sycl = _once(SYCL_CPP, MEASURE_READER, MEASURE_READER.replace(
            "inventory->n_ubatch_measure != 0 ? inventory->n_ubatch_measure : inventory->n_ubatch",
            "inventory->n_ubatch"))
    assert not claim_planning_micro_batch_is_the_measure_shape(model, AUTO_UBATCH_H, measure, sycl)


def test_mutant_fit_credit_after_the_demand_fails():
    """A demand asked before the room is read is the capacity-blind bound that refused the placed context."""
    n = _once(SYCL_CPP, FIT_DEMAND, "")
    at = n.find(FIT_PLAN)
    assert at >= 0
    assert not claim_fit_credits_the_placed_compute_room(n[:at] + FIT_DEMAND + " " + n[at:], ZONE_CPP, CACHE_CPP)


def test_mutant_credit_takes_part_of_a_larger_request_fails():
    """Whole or nothing: a rung's own request above the room is held back whole and spills whole."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP,
        _once(ZONE_CPP, CREDIT_RULE,
              CREDIT_RULE.replace("if (own_record) { return request <= in.compute_room_bytes; }",
                                  "if (own_record) { return true; }", 1)),
        CACHE_CPP)


def test_mutant_credit_ignores_the_own_record_fails():
    """Every request would be judged as a scaled estimate, so a rung's own record above the room would be credited."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP,
        _once(ZONE_CPP, DEMAND_CREDIT,
              DEMAND_CREDIT.replace("zone_hold_fit_rung_has_record(in, n_ubatch)", "false", 1)), CACHE_CPP)


def test_mutant_credit_ignores_the_rung_fails():
    """Every rung above the room's would borrow a room sized for smaller buffers, the auto trial's larger rungs
    included."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, _once(ZONE_CPP, CREDIT_RULE, CREDIT_RULE.replace(" || n_ubatch > in.compute_room_n_ubatch", "", 1)),
        CACHE_CPP)


def test_mutant_grown_zone_rule_drops_the_comparison_fails():
    """Every load with a RUNTIME zone would print it, the first load of a process included."""
    assert not claim_grown_zone_is_announced(
        SYCL_CPP,
        _once(ZONE_CPP, KEPT_RULE, KEPT_RULE.replace("live_zone_bytes > reserved", "live_zone_bytes != 0", 1)))


def test_mutant_grown_zone_warn_ungated_fails():
    assert not claim_grown_zone_is_announced(_once(SYCL_CPP, KEPT_GATE, ""), ZONE_CPP)


def test_mutant_grown_zone_rule_without_the_slack_fails():
    """A first load whose requirement is not a multiple of 256 bytes would print it for the arena's own rounding."""
    rounding = "*out = (planned + k_zone_arena_alignment - 1) & ~(k_zone_arena_alignment - 1);"
    assert not claim_grown_zone_is_announced(SYCL_CPP, ZONE_CPP, _once(ZONE_HPP, rounding, "*out = planned;"))


def test_mutant_grown_zone_rule_ignores_the_floor_fails():
    """A first load whose zone the floor sized would print it."""
    assert not claim_grown_zone_is_announced(
        SYCL_CPP, _once(ZONE_CPP, KEPT_RULE, KEPT_RULE.replace("(floor_bytes, requirement,", "(0, requirement,", 1)))


def test_mutant_grown_zone_warn_prints_the_unrounded_plan_fails():
    """The WARN would name a zone the arena never reserved, up to 255 bytes short of the one it holds."""
    assert not claim_grown_zone_is_announced(
        _once(SYCL_CPP, KEPT_WARN, KEPT_WARN.replace("reserved / mb", "std::max(floor, requirement) / mb", 1)),
        ZONE_CPP)


# Each mutant re-inlines the RUNTIME zone's rounding at one of the five sites, the drift the one helper exists to stop.
def test_mutant_arena_reserve_rounds_the_runtime_zone_itself_fails():
    inlined = "runtime_bytes = (runtime_bytes + 255) & ~size_t(255); if (false) {"
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP, _once(CACHE_CPP, ARENA_RESERVE_CALL, inlined), ADMISSION_CPP, SYCL_CPP)


def test_mutant_ensure_plans_the_unrounded_requirement_fails():
    inlined = ("if (!unified_cache_get_planned_runtime_zone_requirement(dev_id, &planned_runtime_scratch)) {")
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP, _once(CACHE_CPP, ENSURE_CALL, inlined), ADMISSION_CPP, SYCL_CPP)


def test_mutant_scratch_room_rounds_the_runtime_zone_itself_fails():
    inlined = "if ((scratch_other_tail = (runtime_zone + 255) & ~size_t(255), true) &&"
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP, _once(CACHE_CPP, ENSURE_ROOM_CALL, inlined), ADMISSION_CPP, SYCL_CPP)


def test_mutant_room_rounds_the_zone_itself_fails():
    inlined = ("const size_t requirement = in.runtime_fixed_bytes + dense_bytes + ring_bytes; "
               "return pp_moe_onednn_checked_align_slot_bytes("
               "requirement > in.runtime_floor_bytes ? requirement : in.runtime_floor_bytes, out);")
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP, CACHE_CPP, _once(ADMISSION_CPP, ROOM_ZONE_CALL, inlined), SYCL_CPP)


def test_mutant_kept_rule_rounds_the_plan_itself_fails():
    inlined = ("const size_t planned = std::max(floor_bytes, requirement); "
               "return live_zone_bytes > planned && live_zone_bytes - planned > 255;")
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, _once(ZONE_CPP, KEPT_RULE, inlined), CACHE_CPP, ADMISSION_CPP, SYCL_CPP)


def test_mutant_kept_warn_prints_its_own_plan_fails():
    inlined = KEPT_WARN.replace("reserved / mb", "std::max(floor, requirement) / mb", 1)
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP, CACHE_CPP, ADMISSION_CPP, _once(SYCL_CPP, KEPT_WARN, inlined))


def test_mutant_reservation_ignores_the_floor_fails():
    assert not claim_runtime_zone_is_one_reservation(
        _once(ZONE_HPP, "const size_t planned = requirement > floor_bytes ? requirement : floor_bytes;",
              "const size_t planned = requirement;"),
        ZONE_CPP, CACHE_CPP, ADMISSION_CPP, SYCL_CPP)


def test_mutant_reservation_rounding_unchecked_fails():
    assert not claim_runtime_zone_is_one_reservation(
        _once(ZONE_HPP, "if (planned > SIZE_MAX - (k_zone_arena_alignment - 1)) { return false; }", ""),
        ZONE_CPP, CACHE_CPP, ADMISSION_CPP, SYCL_CPP)


def test_mutant_reservation_grain_unnamed_fails():
    assert not claim_runtime_zone_is_one_reservation(
        _once(ZONE_HPP, ARENA_ALIGNMENT, "constexpr size_t k_zone_arena_grain = 256;"),
        ZONE_CPP, CACHE_CPP, ADMISSION_CPP, SYCL_CPP)


def test_mutant_reservation_grain_not_the_allocator_grain_fails():
    """Without the assert, the arena's grain and the zone allocator's block grain are two sources free to drift."""
    assert not claim_runtime_zone_is_one_reservation(
        ZONE_HPP, ZONE_CPP,
        _once(CACHE_CPP, ARENA_GRAIN_ASSERT, "static_assert(k_zone_arena_alignment >= 1,"),
        ADMISSION_CPP, SYCL_CPP)


def test_mutant_grown_zone_warn_at_info_fails():
    assert not claim_grown_zone_is_announced(
        _once(SYCL_CPP, KEPT_WARN, KEPT_WARN.replace("GGML_LOG_WARN(", "GGML_LOG_INFO(", 1)), ZONE_CPP)


def test_mutant_grown_zone_warn_before_the_plan_fails():
    """Asked before the late plan, the requirement is the previous stage's, not this plan's."""
    assert not claim_grown_zone_is_announced(
        _once(SYCL_CPP, LATE_PLAN, "ggml_sycl_warn_runtime_zone_kept_from_earlier_load(ctx->device); " + LATE_REFUSE),
        ZONE_CPP)


def test_mutant_grown_zone_warn_from_the_early_plan_too_fails():
    """Asked from the early plan as well, one load prints it twice."""
    early = ("compute_vram_budget_for_plan(ctx, vram_budget, budget_pct, base_mem, free_mem); "
             "if (!compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)) { "
             "if (plan_refused != nullptr) { *plan_refused = true; } return -1; } return ctx->device; }")
    n = norm(SYCL_CPP)
    assert n.count(early) == 1
    n = n.replace(early, early[:-len("return ctx->device; }")] +
                  "ggml_sycl_warn_runtime_zone_kept_from_earlier_load(ctx->device); return ctx->device; }", 1)
    assert not claim_grown_zone_is_announced(n, ZONE_CPP)


def test_mutant_credit_drops_the_plan_fails():
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP,
        _once(ZONE_CPP, DEMAND_BOUND,
              DEMAND_BOUND.replace("zone_hold_spill_bound(t.plan, ", "zone_hold_spill_bound(0, ", 1)),
        CACHE_CPP)


def test_mutant_demand_with_its_own_arithmetic_fails():
    """A demand that computes its own sum can drift from the terms the refusal prints beside it."""
    assert not claim_fit_credits_the_placed_compute_room(
        SYCL_CPP, _once(ZONE_CPP, DEMAND_READER, "{ return zone_hold_fit_terms_at(in, n_ubatch).plan; }"), CACHE_CPP)


def test_mutant_printed_demand_not_the_terms_fails():
    """A printed demand read apart from the terms can disagree with the terms printed beside it."""
    assert not claim_fit_credits_the_placed_compute_room(
        _once(SYCL_CPP, FIT_DEMAND_FROM_TERMS, "a.demand = ggml_sycl::zone_hold_fit_demand(in, q.n_ubatch);"),
        ZONE_CPP, CACHE_CPP)


def test_mutant_room_dips_into_the_kv_room_fails():
    """Held before the KV context room, the ring would take the device bytes the opening context's KV holds."""
    n = _once(CACHE_CPP, HOLD_CALL, "")
    at = n.find(KV_ROOM)
    assert at >= 0
    assert not claim_planner_moves_only_experts(n[:at] + HOLD_CALL + " " + n[at:])


def test_mutant_hold_only_on_place_fails():
    """Holding nothing on GROW_ZONE packs the experts into the bytes the zone is about to take: the plan the load grows
    the zone for would not be the plan it keeps."""
    assert not claim_planner_moves_only_experts(
        _once(CACHE_CPP, HOLD_GATE, "if (decision.action == pp_moe_onednn_explicit_ubatch_action::PLACE) {"))


def test_mutant_hold_without_returning_the_grown_zone_fails():
    """After the zone grew, its part of the room already left the weight capacity; holding it again double-counts."""
    assert not claim_planner_moves_only_experts(
        _once(CACHE_CPP, HOLD_STEPS, HOLD_STEPS.replace("remaining += room.room_reserved_bytes; ", "", 1)))


def test_mutant_pack_predicate_ignores_the_hold_fails():
    assert not claim_planner_moves_only_experts(
        _once(CACHE_CPP, PACK_PREDICATE,
              "const bool on_device = group.charge_bytes <= remaining + ubatch_hold_bytes;"))


def test_mutant_moved_counts_device_experts_fails():
    """The real pack's own triplets counted as the second pack's: the room would seem to cost nothing."""
    assert not claim_planner_moves_only_experts(
        _once(CACHE_CPP, MOVED, MOVED.replace("if (on_device) {", "if (group.charge_bytes <= without_ubatch_room) {", 1)))


def test_mutant_moved_is_the_gross_count_fails():
    """The gross count: a triplet the second pack places is counted only when the real pack does not, which credits
    the larger triplet it took and none of the smaller ones the real pack placed instead."""
    gross = MOVED.replace("plan.explicit_ubatch.expert_bytes_without += group.bytes; "
                          "plan.explicit_ubatch.expert_groups_without++; ",
                          "if (!on_device) { plan.explicit_ubatch.expert_bytes_without += group.bytes; "
                          "plan.explicit_ubatch.expert_groups_without++; } ", 1)
    assert gross != MOVED
    assert not claim_planner_moves_only_experts(_once(CACHE_CPP, MOVED, gross))


def test_mutant_moved_layers_count_any_change_fails():
    """A layer the room let keep more triplets is not one it moved experts out of."""
    assert not claim_planner_moves_only_experts(
        _once(CACHE_CPP, MOVED_LAYERS, MOVED_LAYERS.replace("drop > 0", "drop != 0", 1)))


def test_mutant_moved_bytes_gross_fails():
    """The second pack's whole device bytes, not the difference, is the room's cost only when the real pack placed
    nothing."""
    assert not claim_planner_moves_only_experts(
        CACHE_CPP,
        _once(CACHE_HPP, MOVED_NET,
              "size_t moved_bytes() const { return expert_bytes_without; }"))


def test_mutant_grown_zone_not_replanned_fails():
    """Growing the zone without planning again keeps a plan packed into weight capacity the zone now holds."""
    assert not claim_load_grows_the_zone_before_the_plan(_once(SYCL_CPP, GROW_REPLAN, "if (placed) { }"))


def test_mutant_failed_growth_keeps_the_micro_batch_fails():
    assert not claim_load_grows_the_zone_before_the_plan(_once(SYCL_CPP, GROW_FALLBACK, "if (!placed) {"))


def test_mutant_held_room_not_republished_fails():
    """Without it, a later stage of the load, or a later load, plans against the grown zone with the ring published at
    the planning shape, so the room it holds is never charged to the routed experts."""
    assert not claim_held_room_is_republished_before_the_plan(_once(SYCL_CPP, PRE_GATE, ""))


def test_mutant_held_room_predicate_rederived_fails():
    """A copy of the decision's rule is a second source for one fact, free to drift from the planner's."""
    rederived = ("g_placement_kv_info.explicit_ubatch.valid && g_placement_kv_info.explicit_ubatch.room_bytes > 0 && "
                 "g_placement_kv_info.explicit_ubatch.room_reserved_bytes >= "
                 "g_placement_kv_info.explicit_ubatch.room_bytes")
    assert not claim_held_room_is_republished_before_the_plan(
        _once(SYCL_CPP, PRE_GATE, PRE_GATE.replace(PRE_DECIDE, rederived, 1)))


def test_mutant_held_room_failed_publish_left_half_done_fails():
    assert not claim_held_room_is_republished_before_the_plan(
        _once(SYCL_CPP, PRE_GATE,
              "if (" + PRE_DECIDE + ") { "
              "(void) ggml_sycl_publish_load_ubatch_scratch(ctx->device, explicit_n_ubatch); }"))


def test_mutant_held_room_republished_after_the_plan_fails():
    """Published after the first plan, the plan has already read the planning-shape ring."""
    moved = _once(SYCL_CPP, PRE_GATE + " " + FIRST_PLAN, FIRST_PLAN + " " + PRE_GATE)
    assert not claim_held_room_is_republished_before_the_plan(moved)


def test_mutant_held_room_read_before_the_fill_fails():
    """Without the fill the decision reads the room an earlier plan left in placement_kv_info."""
    assert not claim_held_room_is_republished_before_the_plan(
        _once(SYCL_CPP, PRE_FILL, "const uint32_t explicit_n_ubatch = g_placement_kv_info.n_ubatch_context;"))


def test_mutant_failed_growth_plans_with_the_room_fails():
    """Planned with the room after the zone failed to grow, the fill reads GROW_ZONE again and the hold moves experts
    to the host tier for a ring the zone cannot hold: worse than the load's planning-shape plan."""
    assert not claim_load_grows_the_zone_before_the_plan(
        _once(SYCL_CPP, FALLBACK_PLAN + " GGML_LOG_WARN(", "plan_candidate = plan_single_device(true); GGML_LOG_WARN("))


def test_mutant_failed_growth_at_info_fails():
    """At INFO the line is dropped at default verbosity, and the user is not told the micro-batch was not placed."""
    assert not claim_failed_growth_warns(
        _once(SYCL_CPP, REVERT_WARN, REVERT_WARN.replace("GGML_LOG_WARN(", "GGML_LOG_INFO(", 1)))


def test_mutant_failed_growth_reworded_fails():
    assert not claim_failed_growth_warns(
        _once(SYCL_CPP, REVERT_WARN, REVERT_WARN.replace("; the ring is re-planned when the context opens", "", 1)))


def test_mutant_failed_growth_silent_fails():
    assert not claim_failed_growth_warns(_once(SYCL_CPP, REVERT_WARN, ""))


def test_mutant_plan_without_room_keeps_the_room_fails():
    assert not claim_load_grows_the_zone_before_the_plan(
        _once(SYCL_CPP, LAMBDA_ROOM, LAMBDA_ROOM.replace(" g_placement_kv_info.explicit_ubatch = {};", "", 1)))


def test_mutant_common_names_the_auto_micro_batch_fails():
    """Naming the trial's micro-batch would let a rung place experts; the trial must stay unchanged."""
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP, SYCL_CPP,
        _once(COMMON_CPP, COMMON_NONE, "mparams.n_ubatch_hint = 0; if (params.n_batch > 0) {"), BENCH_CPP)


def test_mutant_bench_names_the_auto_micro_batch_fails():
    mutant = _once(BENCH_CPP, BENCH_NONE, BENCH_NONE.replace("n_ubatch < 0 || ", "", 1))
    assert not claim_transport_names_no_micro_batch_for_auto(LLAMA_H, MODEL_CPP, SYCL_CPP, COMMON_CPP, mutant)
    assert not claim_bench_reloads_only_on_a_micro_batch_change(mutant)


def test_mutant_bench_names_a_micro_batch_without_sycl_fails():
    """Without the SYCL backend nothing reads the hint, so naming one there would only make a -ub sweep reload."""
    mutant = _once(BENCH_CPP, BENCH_NONE, BENCH_NONE.replace(' || ggml_backend_reg_by_name("SYCL") == nullptr', "", 1))
    assert not claim_bench_reloads_only_on_a_micro_batch_change(mutant)


def test_mutant_bench_hint_clamped_by_the_context_fails():
    """Clamped by the context, pp512 and tg128 of `-ub 512` name 512 and 128 and the model reloads between them."""
    clamped = "std::min(std::min((uint32_t) n_batch, n_ctx()), (uint32_t) n_ubatch)"
    mutant = _once(BENCH_CPP, BENCH_RETURN,
                   BENCH_RETURN.replace("std::min((uint32_t) n_batch, (uint32_t) n_ubatch)", clamped, 1))
    assert not claim_bench_reloads_only_on_a_micro_batch_change(mutant)


def test_mutant_bench_reuses_the_model_across_micro_batches_fails():
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP, SYCL_CPP, COMMON_CPP, _once(BENCH_CPP, BENCH_EQUAL, ""))


def test_mutant_header_layout_unpinned_fails():
    """Without the header's pin, libllama could write the field where libggml-sycl does not read it."""
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP, SYCL_CPP, COMMON_CPP, BENCH_CPP, _once(SYCL_H, HEADER_OFFSET_PIN, ""))


def test_mutant_backend_ignores_the_field_fails():
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP, _once(SYCL_CPP, BACKEND_COPY, ""), COMMON_CPP, BENCH_CPP)


def test_mutant_stage_skips_the_intake_fails():
    """The stage stops handing g_placement_kv_info to the intake: the copy still exists, and reaches no KV input."""
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP, _once(SYCL_CPP, INTAKE_CALL, ""), COMMON_CPP, BENCH_CPP)


def test_mutant_default_hint_dropped_fails():
    """A positional initializer list one short leaves the field zero-initialized, but a reordered one would not be."""
    assert not claim_transport_names_no_micro_batch_for_auto(
        LLAMA_H, MODEL_CPP.replace("/*.n_ubatch_hint               =*/ 0,", "", 1), SYCL_CPP, COMMON_CPP, BENCH_CPP)


def test_mutant_one_loader_stage_drops_the_hint_fails():
    """Mutated on the raw text: the default's initializer labels are comments, which normalizing strips, so a mutant
    built from normalized text fails the claim whether or not the caller passes the hint."""
    anchor = r"model\.get_n_ubatch_hint\(\),(\s*llama_model_sycl_kv_hints\(model\)\);)"
    assert len(re.findall(anchor, MODEL_CPP)) == 2
    assert claim_transport_names_no_micro_batch_for_auto(LLAMA_H, MODEL_CPP, SYCL_CPP, COMMON_CPP, BENCH_CPP)
    dropped = re.sub(anchor, r"0,\1", MODEL_CPP, count=1)
    assert not claim_transport_names_no_micro_batch_for_auto(LLAMA_H, dropped, SYCL_CPP, COMMON_CPP, BENCH_CPP)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

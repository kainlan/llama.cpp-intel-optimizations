//
// llama.cpp-kpjw: the hold-fit ledger, driven through the real allocation registry.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// The hold-spill fit (zone_hold_fit) is a pure function of its inputs; what it is given is not. Its free memory is
// the cache's own ledger (unified_cache_hold_free_before): a baseline taken from the driver, less the raw bytes that
// stay live without the rung's own buffers. That is state in the allocation registry, so it is tested here against
// registry rows, not against the arithmetic alone (tests/test-zone-sizing.cpp Cases 26-30 cover that). No device is
// touched: the rows are host-only test rows (allocation_registry_test_publish_raw) and the free-memory reading a
// caller would take from the driver is passed in by the test.
//
// What each case pins, in the reviewer's words (r7):
//   I3  a raw allocation that is not the rung's own scheduler compute buffer is persistent however late it came
//       (the recurrent state, made after a pinned -ub's one publish, was credited back as "the rung's own");
//   I2  the baseline is the maximum reading within a window and a publish opens a new window; a row in RELEASING
//       is still held, so its bytes are not credited before the physical free;
//   M4  an owner takeover leaves no epoch of the previous owner behind;
//   M5  the per-rung records are bounded, and the bound is loud, not a silent truncation.

#include "../unified-cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace ggml_sycl;

namespace {

constexpr size_t MiB = 1024ull * 1024ull;

[[noreturn]] void fail(const char * message) {
    fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
}

void check(bool condition, const char * message) {
    if (!condition) {
        fail(message);
    }
}

void * fake(uintptr_t n) {
    return reinterpret_cast<void *>(0x100000 + n * 0x1000);
}

struct hold_owner {
    int      device;
    uint64_t owner;

    explicit hold_owner(int d) : device(d), owner(unified_cache_mint_planned_scratch_owner()) {
        unified_cache_set_planned_scratch_hold(device, 76 * MiB, owner);
    }

    ~hold_owner() { unified_cache_release_planned_scratch_hold(device, owner); }
};

}  // namespace

int main() {
    const int dev = 0;

    // ---- the baseline is the maximum reading of a window; a publish opens a new window ----------------------------
    {
        hold_owner o(dev);
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 512, 100 * MiB);
        check(unified_cache_hold_free_before(dev, o.owner, 800 * MiB, false) == 800 * MiB,
              "the first reading of a window is the baseline");
        check(unified_cache_hold_free_before(dev, o.owner, 300 * MiB, false) == 800 * MiB,
              "a later lagged reading does not lower it (a baseline re-taken every call would read 300)");
        check(unified_cache_hold_free_before(dev, o.owner, 900 * MiB, false) == 900 * MiB,
              "a later healthier reading raises it");
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 1024, 100 * MiB);
        check(unified_cache_hold_free_before(dev, o.owner, 300 * MiB, false) == 300 * MiB,
              "a publish opens a new window: the old maximum is forgotten (another tenant may have arrived)");
    }

    // ---- I3: what is credited back is the rung's own SCHEDULER COMPUTE rows, never a row that merely came later ----
    {
        hold_owner o(dev);
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 1024, 100 * MiB);
        // After the epoch began (a pinned -ub publishes once, before the memory module exists): the 461 MB recurrent
        // state, a raw row nobody flagged as a scheduler compute buffer, then the rung's own 495 MB compute buffer.
        check(allocation_registry_test_publish_raw(fake(1), dev, 461 * MiB, false, false, false), "state row");
        check(allocation_registry_test_publish_raw(fake(2), dev, 495 * MiB, true, false, false), "compute row");
        // The driver shows 600 MB free with both live; cold = 600 + 956.
        check(unified_cache_hold_free_before(dev, o.owner, 600 * MiB, true) == 1095 * MiB,
              "a live rung: its own compute row is credited back, the state allocated after the epoch is NOT "
              "(credited as the rung's own it reads 1556)");
        check(unified_cache_hold_free_before(dev, o.owner, 600 * MiB, false) == 600 * MiB,
              "a transaction (no live rung): every raw row is persistent, the driver's reading");
        // The rung's compute row is released (the settle, the next rung): the ledger is not asked the driver again, and
        // the verdict for the same rung is the one it had live.
        allocation_registry_test_erase(fake(2));
        check(unified_cache_hold_free_before(dev, o.owner, 600 * MiB, true) == 1095 * MiB,
              "release-then-evaluate: the baseline stands (a lagged driver reading is not used) and the rung's bytes "
              "are simply no longer live");
        check(unified_cache_hold_free_before(dev, o.owner, 600 * MiB, false) == 1095 * MiB,
              "and a transaction sees the same card");
        allocation_registry_test_erase(fake(1));
    }

    // ---- I2: a row that is RELEASING is still held until its physical free happened ------------------------------
    {
        hold_owner o(dev);
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 512, 100 * MiB);
        check(allocation_registry_test_publish_raw(fake(3), dev, 461 * MiB, false, false, false), "state row");
        check(allocation_registry_test_publish_raw(fake(4), dev, 200 * MiB, false, false, false), "other row");
        check(unified_cache_hold_free_before(dev, o.owner, 700 * MiB, false) == 700 * MiB,
              "window baseline, both live");
        // The 200 MB row starts its release; the driver has not credited it yet.
        allocation_registry_test_erase(fake(4));
        check(allocation_registry_test_publish_raw(fake(4), dev, 200 * MiB, false, false, true), "releasing row");
        check(unified_cache_hold_free_before(dev, o.owner, 700 * MiB, false) == 700 * MiB,
              "RELEASING is still held: its bytes are not credited before the physical free (excluded it reads 900)");
        // Its free lands: the row is gone and the driver now shows the bytes.
        allocation_registry_test_erase(fake(4));
        check(unified_cache_hold_free_before(dev, o.owner, 900 * MiB, false) == 900 * MiB,
              "after the free: the card's reading");
        allocation_registry_test_erase(fake(3));
    }

    // ---- an arena sub-allocation and another device's row are not this device's raw bytes -------------------------
    {
        hold_owner o(dev);
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 512, 100 * MiB);
        check(allocation_registry_test_publish_raw(fake(5), dev, 300 * MiB, false, true, false), "arena row");
        check(allocation_registry_test_publish_raw(fake(6), dev + 1, 300 * MiB, false, false, false),
              "other device row");
        size_t compute_live = 1;
        check(unified_cache_raw_device_held_bytes(dev, &compute_live) == 0 && compute_live == 0,
              "neither counts as raw device memory on this device");
        check(unified_cache_hold_free_before(dev, o.owner, 500 * MiB, false) == 500 * MiB,
              "the ledger reads the driver");
        allocation_registry_test_erase(fake(5));
        allocation_registry_test_erase(fake(6));
    }

    // ---- the epoch carries the KV room it began with, and a refresh replaces only the room ------------------------
    {
        hold_owner o(dev);
        uint32_t   n_ubatch = 0;
        size_t     kv_room  = 0;
        check(!unified_cache_get_hold_epoch(dev, o.owner, &n_ubatch, &kv_room), "no epoch before the first publish");
        unified_cache_begin_planned_hold_epoch(dev, o.owner, 512, 123 * MiB);
        check(
            unified_cache_get_hold_epoch(dev, o.owner, &n_ubatch, &kv_room) && n_ubatch == 512 && kv_room == 123 * MiB,
            "the epoch is the n_ubatch and the room it began with");
        unified_cache_refresh_hold_epoch_kv_room(dev, o.owner, 40 * MiB);
        check(unified_cache_get_hold_epoch(dev, o.owner, &n_ubatch, &kv_room) && n_ubatch == 512 && kv_room == 40 * MiB,
              "a refresh replaces the room and nothing else (a pinned -ub's room, re-read once the memory module "
              "exists)");
        unified_cache_refresh_hold_epoch_kv_room(dev, o.owner + 1, 7 * MiB);
        check(unified_cache_get_hold_epoch(dev, o.owner, &n_ubatch, &kv_room) && kv_room == 40 * MiB,
              "another owner's refresh changes nothing");
    }

    // ---- M4: an owner takeover leaves no epoch of the previous owner behind ----------------------------------------
    {
        hold_owner a(dev);
        unified_cache_begin_planned_hold_epoch(dev, a.owner, 1024, 100 * MiB);
        (void) unified_cache_note_runtime_request(dev, 990 * MiB, true);
        const uint64_t b = unified_cache_mint_planned_scratch_owner();
        unified_cache_set_planned_scratch_hold(dev, 50 * MiB, b);
        uint32_t n_ubatch = 0;
        size_t   kv_room  = 0;
        check(!unified_cache_get_hold_epoch(dev, b, &n_ubatch, &kv_room),
              "the new owner has no epoch until its own first publish");
        (void) unified_cache_note_runtime_request(dev, 500 * MiB, true);
        zone_hold_rung_request recs[4];
        check(unified_cache_get_hold_rung_requests(dev, b, recs, 4) == 0,
              "a request before the new owner's first publish is a load-time one: recorded under nobody's n_ubatch");
        unified_cache_release_planned_scratch_hold(dev, b);
    }

    // ---- M5: the per-rung records are bounded and say so -----------------------------------------------------------
    {
        hold_owner o(dev);
        for (uint32_t i = 1; i <= 40; ++i) {
            unified_cache_begin_planned_hold_epoch(dev, o.owner, 32 * i, 100 * MiB);
            (void) unified_cache_note_runtime_request(dev, i * MiB, true);
        }
        zone_hold_rung_request recs[64];
        const size_t           n = unified_cache_get_hold_rung_requests(dev, o.owner, recs, 64);
        check(n == kHoldRungRecordLimit, "the records are capped at the documented limit");
        check(unified_cache_hold_rung_record_refusals(dev, o.owner) == 40 - n,
              "every call the cap refused is counted, so the truncation is never silent");
    }

    // ---- the next-n rows of an MTP head are held until their buffer exists (llama.cpp-9gah) ---------------------------
    {
        hold_owner                 o(dev);
        const lifecycle::SlotToken load{ 0, 1 };
        check(unified_cache_set_planned_compute_term(dev, load, 0, 2, 64 * MiB + 1), "the next-n term is stored");
        const size_t share = unified_cache_get_planned_nextn_dev_bytes(dev);
        check(share >= 64 * MiB + 1, "planned at the zone's block grain, never less than asked");
        check(unified_cache_note_runtime_request(dev, MiB, false) == 76 * MiB + share,
              "no buffer yet: the hold keeps the rows' share beside the published figure");
        unified_cache_note_planned_nextn_dev(dev, true);
        check(unified_cache_note_runtime_request(dev, MiB, false) == 76 * MiB,
              "the buffer exists: its share leaves the hold");
        unified_cache_note_planned_nextn_dev(dev, false);
        check(unified_cache_note_runtime_request(dev, MiB, false) == 76 * MiB + share,
              "the buffer is freed: the share is held again");
        check(unified_cache_set_planned_compute_term(dev, load, 0, 1, 0), "the term is cleared");
        check(unified_cache_note_runtime_request(dev, MiB, false) == 76 * MiB, "no term, no share: a plain load");
        check(unified_cache_drop_planned_load_terms(load), "the load's terms leave with it");
    }

    // ---- the scratch each context draws: every model's plan for every context its load counted (llama.cpp-8873) -----
    {
        struct model_plan {
            size_t q8_row;
            size_t f16_weight;
            size_t f16_row;
            size_t scatter;
            size_t gdn;
            size_t dense;  // the three dense buffers at 512 rows
        };

        // Qwen4 and the Glimmer target. Neither has the larger figure of every buffer.
        const model_plan qwen4   = { 9216, 33554432, 16384, 65792, 74752, 4718848 + 33554432 + 8388608 };
        const model_plan glimmer = { 22464, 265814016, 39936, 0, 0, 22464 * 512 + 256 + 265814016 + 39936 * 512 };
        const lifecycle::SlotToken a{ 1, 1 };
        const lifecycle::SlotToken b{ 2, 1 };
        const auto                 plan_dense = [&](lifecycle::SlotToken owner, const model_plan & m) {
            zone_dequant_f16_inputs f16;
            f16.weight_bytes         = m.f16_weight;
            f16.src1_bytes_per_token = m.f16_row;
            check(unified_cache_set_planned_mmq_src1_scratch(dev, owner, m.q8_row, 512) &&
                      unified_cache_set_planned_dequant_f16_scratch(dev, owner, f16, 512),
                  "the load plans its dense scratch");
        };
        const auto load = [&](lifecycle::SlotToken owner, const model_plan & m, uint32_t contexts) {
            check(unified_cache_set_planned_compute_term(dev, owner, 0, contexts), "the load counts its contexts");
            plan_dense(owner, m);
            unified_cache_set_planned_moe_host_scatter_scratch_bytes(dev, m.scatter, owner);
            unified_cache_set_planned_qwen4_gdn_scratch_bytes(dev, m.gdn, owner);
        };
        // The RUNTIME bytes the zone sizing asks for: the requirement, or every set together where that is more.
        const auto zone = [&]() {
            const planned_scratch_totals t           = unified_cache_get_planned_scratch_totals(dev);
            size_t                       requirement = 0;
            size_t                       together    = 0;
            check(unified_cache_get_planned_runtime_zone_requirement(dev, &requirement) &&
                      zone_runtime_unspillable_bytes(requirement, 0, t.mmq_src1 + t.dequant_f16, t.dense_models,
                                                     &together),
                  "the requirement is answerable");
            return together > requirement ? together : requirement;
        };

        load(a, qwen4, 1);
        const size_t one = qwen4.dense + qwen4.scatter + qwen4.gdn;
        check(zone() == one, "one model with one context: its three dense buffers and the two other scratches");
        load(a, qwen4, 2);
        check(zone() == 2 * one, "one model with two contexts: all of them twice");
        load(a, qwen4, 1);
        load(b, glimmer, 1);
        check(zone() == one + glimmer.dense, "two models with one context each: their sum");
        load(a, qwen4, 2);
        check(zone() == 2 * one + glimmer.dense, "two models, one with two contexts: that one twice");
        check(unified_cache_get_planned_scratch_totals(dev).contexts == 3, "three contexts are counted");

        // A scratch term a model's load stored under its key is not one of the device's start values: putting those
        // back leaves it alone, and a snapshot taken for the model puts it back.
        const load_published_terms before = load_published_terms::snapshot(dev, a);
        unified_cache_set_planned_qwen4_gdn_scratch_bytes(dev, 4096, a);
        load_published_terms{}.restore(dev);
        check(load_published_terms::snapshot(dev, a).differing(before) == LOAD_PUBLISHED_GROUP_QWEN4_GDN &&
                  unified_cache_get_planned_qwen4_gdn_scratch_bytes(dev, a) == 4096,
              "the start values are not the model's own term");
        before.restore(dev);
        check(load_published_terms::snapshot(dev, a).differing(before) == 0 &&
                  unified_cache_get_planned_qwen4_gdn_scratch_bytes(dev, a) == qwen4.gdn &&
                  unified_cache_get_planned_qwen4_gdn_scratch_bytes(dev) == 0,
              "the model's snapshot puts it back, and gives the device none");

        // The draft context an open model still has to open is held for it, whoever published last.
        check(unified_cache_get_planned_unopened_held_bytes(dev) == 0, "no context is open, nothing is held yet");
        const uint64_t a_target = unified_cache_mint_planned_scratch_owner();
        const uint64_t a_draft  = unified_cache_mint_planned_scratch_owner();
        const uint64_t b_target = unified_cache_mint_planned_scratch_owner();
        check(unified_cache_replan_planned_dense_scratch(dev, a, a_target, 512, nullptr), "the first context opens");
        check(unified_cache_get_planned_unopened_held_bytes(dev) == one, "the draft context's whole set is held");
        check(unified_cache_replan_planned_dense_scratch(dev, b, b_target, 512, nullptr), "the other model's opens");
        check(unified_cache_get_planned_unopened_held_bytes(dev) == one, "which is no context of the first model's");
        unified_cache_set_planned_scratch_hold(dev, 7 * MiB, a_target);
        unified_cache_set_planned_scratch_hold(dev, 5 * MiB, b_target);
        check(unified_cache_note_runtime_request(dev, MiB, false) == 12 * MiB + one,
              "a request leaves both contexts' parts and the unopened one's");
        check(unified_cache_get_planned_scratch_hold_of_others(dev, a) == 5 * MiB &&
                  unified_cache_get_planned_scratch_hold_of_others(dev, b) == 7 * MiB + one,
              "each model's rung leaves the other's part where it is");
        // A runtime-context transaction places its pools past what its own model has still to open, never past what
        // another model has.
        const auto pause = [&](lifecycle::SlotToken model, bool on) {
            unified_cache_pause_planned_unopened_hold(dev, model, on);
            return unified_cache_note_runtime_request(dev, MiB, false);
        };
        check(pause(a, true) == 12 * MiB, "a transaction places its pools past its own model's draft");
        check(unified_cache_replan_planned_dense_scratch(dev, a, a_target, 512, nullptr) &&
                  unified_cache_note_runtime_request(dev, MiB, false) == 12 * MiB,
              "and the re-plan inside it does not hold the draft again");
        check(pause(a, false) == 12 * MiB + one, "which is held again when it ends");
        check(pause(b, true) == 12 * MiB + one, "the other model's transaction leaves the draft's whole set held");
        check(unified_cache_replan_planned_dense_scratch(dev, b, b_target, 512, nullptr) &&
                  unified_cache_note_runtime_request(dev, MiB, false) == 12 * MiB + one,
              "through its own re-plan");
        check(pause(a, true) == 12 * MiB, "with both open the draft is left out");
        check(pause(b, false) == 12 * MiB, "until its own model's ends, not the other's");
        check(pause(a, true) == 12 * MiB && pause(a, false) == 12 * MiB, "nor one of two of its own");
        check(pause(a, false) == 12 * MiB + one, "the last one's end holds it again");
        // Each model with a draft to open: a transaction leaves out one set and leaves the other.
        load(b, glimmer, 2);
        check(pause(a, true) == 12 * MiB + glimmer.dense, "one model's transaction, the other's set is held");
        check(pause(a, false) == 12 * MiB + one + glimmer.dense, "both are held between transactions");
        check(pause(b, true) == 12 * MiB + one, "and the other way round");
        check(pause(b, false) == 12 * MiB + one + glimmer.dense, "both again");
        load(b, glimmer, 1);
        check(unified_cache_replan_planned_dense_scratch(dev, a, a_draft, 512, nullptr), "the draft context opens");
        check(unified_cache_get_planned_unopened_held_bytes(dev) == 0, "and holds its own from then on");

        // A context draws its own model's set, and only its own model's contexts can have drawn a share of it.
        const planned_dense_scratch_plan a_plan = unified_cache_get_planned_context_dense_scratch(dev, a_draft);
        const zone_scratch_set           a_set  = unified_cache_get_planned_context_scratch(dev, a_draft);
        const zone_scratch_set           b_set  = unified_cache_get_planned_context_scratch(dev, b_target);
        check(a_plan.q8_bytes + a_plan.f16_src0_bytes + a_plan.f16_src1_bytes == qwen4.dense &&
                  a_set.host_scatter == qwen4.scatter && a_set.qwen4_gdn == qwen4.gdn,
              "the first model's context draws that model's set");
        check(b_set.mmq_src1 + b_set.dequant_f16_src0 + b_set.dequant_f16_src1 == glimmer.dense &&
                  b_set.host_scatter == 0 && b_set.qwen4_gdn == 0,
              "the other model's draws its own");
        planned_scratch_held held[] = {
            { a_target, a_set },
            { b_target, {}    }
        };
        zone_scratch_totals drawn = unified_cache_planned_scratch_drawn(dev, a, held, 2);
        check(drawn.dense == qwen4.dense && drawn.host_scatter == qwen4.scatter && drawn.qwen4_gdn == qwen4.gdn,
              "the draft context finds its target's set drawn");
        held[1].set = b_set;
        drawn       = unified_cache_planned_scratch_drawn(dev, a, held, 2);
        check(drawn.dense == qwen4.dense + glimmer.dense, "and the other model's, as that model's");
        held[0].set = {};
        drawn       = unified_cache_planned_scratch_drawn(dev, a, held, 2);
        check(drawn.dense == glimmer.dense && drawn.host_scatter == 0,
              "a larger buffer of the other model's is no share of this one's");

        // Each part and each plan leaves with its own.
        check(unified_cache_release_planned_scratch_hold(dev, b_target) &&
                  unified_cache_release_planned_scratch_hold(dev, a_target),
              "both contexts give their parts back");
        for (const uint64_t context : { a_target, a_draft, b_target }) {
            check(unified_cache_release_planned_dense_scratch_context(dev, context), "the context goes");
        }
        check(unified_cache_drop_planned_load_terms(b) && zone() == 2 * one, "one model unloads, the other's stay");
        check(unified_cache_drop_planned_load_terms(a) && zone() == 0, "and nothing is left behind");

        // A draft announced before its target loads is held once, from the terms its announcement stored, until it is
        // withdrawn; the draft's own load and context then hold the same set.
        const lifecycle::SlotToken target{ 3, 1 };
        const lifecycle::SlotToken draft{ 4, 1 };
        const uint64_t             target_context = unified_cache_mint_planned_scratch_owner();
        const uint64_t             draft_context  = unified_cache_mint_planned_scratch_owner();
        const uint64_t             a_context      = unified_cache_mint_planned_scratch_owner();
        const auto                 held_back      = [&]() {
            return unified_cache_note_runtime_request(dev, MiB, false);
        };
        const auto beside = [&](lifecycle::SlotToken model) {
            return unified_cache_get_planned_scratch_hold_of_others(dev, model);
        };
        plan_dense(unified_cache_draft_terms_owner(), glimmer);
        check(zone() == glimmer.dense, "an announced draft alone: its one set is in the zone");
        check(held_back() == 0 && beside(target) == glimmer.dense,
              "a rung is told of it before a publish has set the part of the hold");
        unified_cache_hold_announced_draft_scratch(dev);
        check(held_back() == glimmer.dense && beside(target) == glimmer.dense, "and of the same figure after");

        // Its target has an MTP head of its own, whose context the announced draft takes the place of.
        load(target, qwen4, 2);
        check(zone() == one + glimmer.dense, "a target loaded beside it: one set of each");
        check(unified_cache_replan_planned_dense_scratch(dev, target, target_context, 512, nullptr),
              "the target's context opens");
        unified_cache_set_planned_scratch_hold(dev, 7 * MiB, target_context);
        unified_cache_hold_announced_draft_scratch(dev);
        check(unified_cache_get_planned_unopened_held_bytes(dev) == 0 && held_back() == 7 * MiB + glimmer.dense &&
                  beside(target) == glimmer.dense,
              "the draft's set is held once and the head's not at all");
        // As ggml_sycl_dense_scratch_txn_guard does it: the context's own part goes with the pause.
        unified_cache_set_planned_scratch_hold(dev, 0, target_context);
        check(pause(target, true) == glimmer.dense, "the target's transaction leaves the announced draft its room");
        check(unified_cache_replan_planned_dense_scratch(dev, target, target_context, 512, nullptr) &&
                  held_back() == glimmer.dense,
              "through its own re-plan");
        unified_cache_set_planned_scratch_hold(dev, 7 * MiB, target_context);
        check(pause(target, false) == 7 * MiB + glimmer.dense, "and after it");

        const size_t with_draft = zone();
        unified_cache_clear_draft_announcement();
        check(zone() == one && held_back() == 7 * MiB && beside(target) == 0,
              "withdrawn: the draft's set is nowhere, and the target's head has not come back");
        load(draft, glimmer, 1);
        check(zone() == with_draft, "the loaded draft asks for the zone the announced one was sized for");
        check(held_back() == 7 * MiB && beside(target) == 0, "nothing is held for it until its context opens");
        check(unified_cache_replan_planned_dense_scratch(dev, draft, draft_context, 512, nullptr),
              "the draft's context opens");
        unified_cache_set_planned_scratch_hold(dev, 5 * MiB, draft_context);
        check(held_back() == 12 * MiB && beside(target) == 5 * MiB && beside(draft) == 7 * MiB,
              "from then on each model is told of the other's part");

        // A model that was live before an announcement keeps the context its own head has still to open.
        load(a, qwen4, 2);
        check(unified_cache_replan_planned_dense_scratch(dev, a, a_context, 512, nullptr) &&
                  unified_cache_get_planned_unopened_held_bytes(dev) == one,
              "with no draft announced a head's context is counted, and held once its target's is open");
        plan_dense(unified_cache_draft_terms_owner(), glimmer);
        unified_cache_hold_announced_draft_scratch(dev);
        check(held_back() == 12 * MiB + one + glimmer.dense && beside(target) == 5 * MiB + one + glimmer.dense,
              "a draft announced later is held beside that context, not in its place");
        unified_cache_clear_draft_announcement();
        check(held_back() == 12 * MiB + one, "which stays when the announcement goes");

        for (const uint64_t context : { target_context, draft_context, a_context }) {
            (void) unified_cache_release_planned_scratch_hold(dev, context);
            check(unified_cache_release_planned_dense_scratch_context(dev, context), "the context goes");
        }
        for (const lifecycle::SlotToken owner : { target, draft, a }) {
            check(unified_cache_drop_planned_load_terms(owner), "the model unloads");
        }
        check(zone() == 0 && held_back() == 0, "and nothing is left behind");
    }

    printf("PASS: hold ledger\n");
    return 0;
}

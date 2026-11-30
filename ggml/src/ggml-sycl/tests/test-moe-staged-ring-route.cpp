// Device test of the STAGED_RING route (llama.cpp-o9uw, Task 8 of
// docs/plans/2026-10-19-moe-executor-cost-model-prefill-ring.md).
//
// The backend's stream phase is given stage-table entries whose slots are ring
// slots this test filled, and the resolver runs on the backend's own device and
// queue, as a prompt MUL_MAT_ID runs it, over a Q4_0 expert tensor with no
// cache entry (so the route core can only answer "unavailable"):
// 1. A prompt build (rows > 1) of an expert with an AOS entry is served: one
//    PRIMARY_DEVICE operand per occurrence, transfer STAGED_RING, layout AOS,
//    kernel MMVQ_COMPAT, carrying the entry's ready event; its lease resolves on
//    the device at the slot, and the bytes read back through it are the fill's.
//    The executor choice is PRIMARY_DEVICE, and the phase counts one served
//    lookup (the resolver memoizes per expert).
// 2. A decode build (rows == 1) never consults the entry: the route core
//    answers and the counts do not move.
// 3. An expert with no entry falls through to the route core, uncounted.
// 4. Each slot resolves with the layout it was acquired for (lead ruling
//    c-o9uw-1), and the route refuses an entry whose slot's tag is not the
//    entry's layout. Every entry's slot is its AOS slot (the ring stages AOS
//    only). A MXFP4 entry naming layout SOA over the AOS-tagged slot, which the
//    capability query would serve (MXFP4 is the one type a prompt kernel reads
//    as SOA, MMVQ_COMPAT, and no plan is published, so nothing claims it), is
//    refused by the tag check and counted. So is a Q4_0 AOS entry over the
//    SOA-tagged slot, which the capability query alone would serve. A Q4_0 SOA
//    entry over the SOA-tagged slot agrees with its tag but is refused all the
//    same: the only prompt kernel that reads Q4_0 as SOA is the oneDNN batched
//    prompt executor (llama.cpp-348c), and a staged slot is served only with
//    MMVQ_COMPAT (c-las5), so the staged route refuses the kernel, which it
//    asks before the tag whatever the slot. The phase's refusals name each
//    cause, as the trace prints them: two layout refusals and one kernel
//    refusal, with the query's reason (plan Task 8). A Q4_0 AOS entry over the
//    AOS slot whose consumer is the batched prompt executor (llama.cpp-3460) is
//    one the route would serve in every other respect, as case 1 shows, so only
//    the entry's consumer refuses it, as claimed, before any slot is resolved,
//    and the build falls through to the route core; in a prompt that core
//    answers HOST, and the executor reads the slot itself. The weight has no
//    index entry, so the executor does not take it whole and the entry counts
//    as a refusal, not a handoff.
// 5. Two micro-batches: after begin_ubatch the first entry is gone, and an
//    entry for the same expert in another slot is served from that slot, whose
//    bytes differ from the first one's by construction.
// 6. end_prompt clears the counts and the refusals.
// 7. A staged slot's pointer goes with its ring (c-8jtz). The backend's phase
//    reserves a ring of its own and a staged batch over one of its slots
//    uploads its pointer table, as a prompt MUL_MAT_ID does, for a weight with
//    an extra: the payload slot holds the slot's pointer and no handle, the
//    device table holds it too, no active lease is the slot, and the backend
//    holds one record for the weight, counted on its extra. end_prompt gives the
//    ring back: the payload slot is null, the device table is invalid (the
//    table pointer answers null), and no record is left, so releasing the extra
//    passes release_extra_gpu's assert.
// 8. An NVFP4 expert copied from a pinned WEIGHT host owner into an AOS ring
//    slot repacks to the same WOQ planes as the same bytes copied to the
//    device (Inkling Task 29f2 (llama.cpp-8rmg)): a windowed NVFP4 op's WOQ
//    repack reads the ring slot, and its planes are the resident arm's. The
//    nibble plane and the scale plane must each change from the sentinel.
// 9. Two NVFP4 experts repacked as a windowed op's phases repack them, one
//    call at begin 0 and one at begin 1 into the dense planes, are bit-exact
//    to one call over both (Inkling Task 29f2 (llama.cpp-8rmg)): expert 0 a
//    device copy, expert 1 staged in the ring slot, their bytes different.
//
// A test may wait on events; nothing here status-queries one.

#include "../common.hpp"
#include "../convert.hpp"
#include "../ggml-sycl-test.hpp"
#include "../mem-handle.hpp"
#include "../mem-ops.hpp"
#include "../moe-mmvq-tables.hpp"
#include "../moe-resolved-batch.hpp"
#include "../moe-stream-ring.hpp"
#include "../unified-cache.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-test-skip.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

using namespace ggml_sycl;

static int g_failures = 0;

#define CHECK(cond, ...)                       \
    do {                                       \
        if (cond) {                            \
            std::printf("PASS: " __VA_ARGS__); \
        } else {                               \
            std::printf("FAIL: " __VA_ARGS__); \
            ++g_failures;                      \
        }                                      \
        std::printf("\n");                     \
    } while (0)

static constexpr int     kLayer  = 3;
static constexpr int32_t kExpert = 5;
static constexpr size_t  kSlot   = 1024 * 1024;

// Every byte of `n` at `ptr` equals `want`, read back behind `dep`.
static bool slot_holds(sycl::queue & q, const void * ptr, size_t n, uint8_t want, const sycl::event & dep) {
    if (ptr == nullptr) {
        return false;
    }
    std::vector<uint8_t> host(n, 0);
    mem_copy_ptr_async(host.data(), ptr, n, q, { dep }).wait();
    for (uint8_t b : host) {
        if (b != want) {
            return false;
        }
    }
    return true;
}

// The bytes of host[begin, end) that differ from `sentinel`.
static size_t changed_bytes(const std::vector<uint8_t> & host, size_t begin, size_t end, uint8_t sentinel) {
    size_t n = 0;
    for (size_t i = begin; i < end && i < host.size(); ++i) {
        n += host[i] != sentinel ? 1 : 0;
    }
    return n;
}

// A bytes-long device buffer in the RUNTIME zone of cq's device, as test-mem-ops.cpp's make_runtime_dst makes it.
static mem_handle make_runtime_device(sycl::queue & cq, int device, size_t bytes) {
    alloc_request dev_req{};
    dev_req.queue                                     = &cq;
    dev_req.device                                    = device;
    dev_req.size                                      = bytes;
    dev_req.intent.role                               = alloc_role::STAGING;
    dev_req.intent.category                           = runtime_category::STAGING;
    dev_req.intent.constraints.must_device            = true;
    dev_req.intent.constraints.prefer_vram_zone       = vram_zone_id::RUNTIME;
    dev_req.intent.constraints.forbid_vram_zone_spill = true;
    return unified_allocate(dev_req);
}

static void counts(ggml_backend_t backend, size_t * served, size_t * refused) {
    *served  = SIZE_MAX;
    *refused = SIZE_MAX;
    (void) test_moe_stream_staged_route_counts(backend, served, refused);
}

// The phase's executor handoffs (llama.cpp-3460), or SIZE_MAX with no phase.
static size_t handed_off(ggml_backend_t backend) {
    size_t n = SIZE_MAX;
    (void) test_moe_stream_staged_route_handed_off(backend, &n);
    return n;
}

// The phase's refusals as the trace prints them, or "(no phase)".
static std::string refusals(ggml_backend_t backend) {
    std::string text = "(no phase)";
    (void) test_moe_stream_staged_route_refusals(backend, &text);
    return text;
}

// A served build of `expert` from `slot`, whose entry holds `layout`: every check of case 1, against the fill byte
// `want`.
static void check_served(sycl::queue &                     q,
                         int                               device,
                         const moe_resolved_batch_result & r,
                         int32_t                           expert,
                         ggml_layout_mode                  layout,
                         const mem_handle &                slot,
                         const sycl::event &               ready,
                         uint8_t                           want,
                         const char *                      what) {
    CHECK(r, "%s: the prompt build is admitted (reject %s)", what, moe_batch_reject_reason_name(r.reject));
    if (!r) {
        return;
    }
    CHECK(r.batch.operands.size() == 2, "%s: one operand per occurrence (got %zu)", what, r.batch.operands.size());
    const void * slot_ptr = slot.resolve(device).ptr;
    for (const moe_resolved_operand & op : r.batch.operands) {
        CHECK(op.expert_id == expert && op.residency() == moe_batch_residency::PRIMARY_DEVICE,
              "%s: the staged expert is a PRIMARY_DEVICE operand", what);
        CHECK(op.recipe().transfer == moe_recipe_transfer::STAGED_RING, "%s: the recipe's transfer is STAGED_RING",
              what);
        CHECK(op.recipe().layout == layout && op.actual_layout() == layout,
              "%s: the recipe's layout is the entry's, %s", what, layout == GGML_LAYOUT_SOA ? "SOA" : "AOS");
        CHECK(op.recipe().kernel == moe_route_kernel::MMVQ_COMPAT, "%s: the kernel is the plain MMVQ_COMPAT", what);
        CHECK(op.has_ready_event() && op.ready_event() == ready, "%s: the operand carries the entry's ready event",
              what);
        const resolved_ptr view = op.lease().resolve(device);
        CHECK(view.ptr != nullptr && view.on_device && view.ptr == slot_ptr,
              "%s: the lease resolves on the device at the slot (got %p, want %p)", what, view.ptr, slot_ptr);
        const moe_batch_executor_choice choice = choose_moe_batch_executor(op, device, false, 0);
        CHECK(choice && choice.executor == moe_batch_executor::PRIMARY_DEVICE,
              "%s: the executor choice is PRIMARY_DEVICE (reject %s)", what,
              moe_batch_reject_reason_name(choice.reject));
    }
    CHECK(slot_holds(q, r.batch.operands[0].lease().resolve(device).ptr, kSlot, want, ready),
          "%s: the bytes read through the lease are the fill's 0x%02x", what, want);
}

int main() {
    std::optional<sycl::device> dev_opt = sycl_test_require_gpu("the STAGED_RING route");
    if (!dev_opt) {
        return SYCL_TEST_SKIP;
    }
    const auto & sycl_info = ggml_sycl_info();
    if (sycl_info.total_gpu_count <= 0) {
        sycl_test_print_skip("the STAGED_RING route backend owner selection");
        return SYCL_TEST_SKIP;
    }
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (backend == nullptr) {
        std::printf("FAIL: ggml_backend_sycl_init(0) returned null\n");
        return 1;
    }
    // The backend owner's device and context, as test-moe-stream-ring does; the slots' copies run on this queue and
    // the resolver's barrier on the backend's queue waits for them.
    auto &        owner       = ggml_sycl_get_gpu_device(0);
    sycl::queue & owner_queue = owner.default_queue();
    sycl::queue   q(owner_queue.get_context(), owner_queue.get_device(), sycl::property::queue::in_order{});
    const int     device = ggml_sycl_get_device_id_from_queue(q);
    std::printf("Device: %s (logical %d)\n", q.get_device().get_info<sycl::info::device::name>().c_str(), device);
    if (device != 0) {
        std::printf("FAIL: backend owner queue did not round-trip to logical GPU 0\n");
        ggml_backend_free(backend);
        return 1;
    }
    (void) get_unified_cache_for_device(device);

    // A Q4_0 expert tensor of the stream phase's layer and role, with no data and no cache entry, and a MXFP4 one of
    // the same layer, role and shape for the SOA-tag case.
    ggml_init_params params  = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   tctx    = ggml_init(params);
    ggml_tensor *    src0    = ggml_new_tensor_3d(tctx, GGML_TYPE_Q4_0, 256, 64, 8);
    ggml_tensor *    src0_mx = ggml_new_tensor_3d(tctx, GGML_TYPE_MXFP4, 256, 64, 8);
    ggml_set_name(src0, "blk.3.ffn_gate_exps.weight");
    ggml_set_name(src0_mx, "blk.3.ffn_gate_exps.weight");
    const expert_tensor_role role = expert_tensor_role::GATE;

    {
        // Two regions of two 1 MiB slots: A and S in the first, B in the second.
        moe_stream_ring          ring;
        moe_stream_ring_geometry geo;
        geo.slot_bytes      = kSlot;
        geo.n_slots         = 4;
        geo.bytes           = 4 * kSlot;
        geo.region_slots    = 2;
        const bool reserved = ring.reserve(device, geo);
        CHECK(reserved, "reserve(4 slots x %zu bytes) on device %d", kSlot, device);
        if (!reserved) {
            ggml_free(tctx);
            ggml_backend_free(backend);
            std::printf("FAILED: %d case(s)\n", g_failures);
            return 1;
        }
        mem_handle        slot_a = ring.acquire_slot(GGML_LAYOUT_AOS);
        mem_handle        slot_s = ring.acquire_slot(GGML_LAYOUT_SOA);
        const sycl::event fill_a = mem_fill_async(slot_a, 0x11, kSlot, q, { ring.current_region_gate() });
        const sycl::event fill_s = mem_fill_async(slot_s, 0x33, kSlot, q, { ring.current_region_gate() });
        ring.epoch_boundary(fill_s);
        mem_handle        slot_b = ring.acquire_slot(GGML_LAYOUT_AOS);
        const sycl::event fill_b = mem_fill_async(slot_b, 0x22, kSlot, q, { ring.current_region_gate() });

        const int32_t prompt_ids[]  = { kExpert, kExpert };  // two tokens, one slot each: rows == 2
        const int32_t decode_ids[]  = { kExpert };           // one token: rows == 1
        const int32_t miss_ids[]    = { 6, 6 };
        const int32_t tag_ids[]     = { 7, 7 };
        const int32_t soa_tag_ids[] = { 2, 2 };
        const int32_t soa_q4_ids[]  = { 4, 4 };
        const int32_t claimed_ids[] = { 1, 1 };
        size_t        served = 0, refused = 0;

        // The build results hold slot leases; they all go before the ring is released below.
        {
            // Case 1: served. The insert makes the backend's phase.
            CHECK(test_moe_stream_insert_staged(backend, kLayer, kExpert, role, slot_a, fill_a, GGML_LAYOUT_AOS),
                  "an AOS entry goes into the backend's stage table");
            const moe_resolved_batch_result first =
                test_moe_staged_ring_build(backend, src0, prompt_ids, 2, 1, GGML_LAYOUT_AOS);
            check_served(q, device, first, kExpert, GGML_LAYOUT_AOS, slot_a, fill_a, 0x11, "micro-batch 1");
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 0, "one served lookup for one unique expert (served %zu, refused %zu)",
                  served, refused);

            // Case 2: decode never consults the entry.
            const moe_resolved_batch_result decode =
                test_moe_staged_ring_build(backend, src0, decode_ids, 1, 1, GGML_LAYOUT_AOS);
            CHECK(!decode && decode.reject == moe_batch_reject_reason::ROUTE_UNAVAILABLE,
                  "rows == 1: the route core answers, not the entry (reject %s)",
                  moe_batch_reject_reason_name(decode.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 0, "rows == 1: the counts do not move (served %zu, refused %zu)", served,
                  refused);

            // Case 3: a miss falls through, uncounted.
            const moe_resolved_batch_result miss =
                test_moe_staged_ring_build(backend, src0, miss_ids, 2, 1, GGML_LAYOUT_AOS);
            CHECK(!miss && miss.reject == moe_batch_reject_reason::ROUTE_UNAVAILABLE,
                  "an expert with no entry falls through to the route core (reject %s)",
                  moe_batch_reject_reason_name(miss.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 0, "a miss is not counted (served %zu, refused %zu)", served, refused);

            // Case 4: the slots carry the layouts they were acquired for.
            CHECK(slot_a.resolve(device).layout == GGML_LAYOUT_AOS && slot_s.resolve(device).layout == GGML_LAYOUT_SOA,
                  "slot A resolves as AOS and slot S as SOA, the layouts they were acquired for");
            // A MXFP4 entry naming layout SOA over the AOS-tagged slot: the capability query serves MXFP4 as SOA and
            // nothing claims the weight, so only the tag check can refuse it.
            CHECK(test_moe_stream_insert_staged(backend, kLayer, 2, role, slot_a, fill_a, GGML_LAYOUT_SOA),
                  "a SOA entry over an AOS-tagged slot goes into the stage table");
            const moe_resolved_batch_result soa_mistagged =
                test_moe_staged_ring_build(backend, src0_mx, soa_tag_ids, 2, 1, GGML_LAYOUT_SOA);
            CHECK(!soa_mistagged, "a SOA entry whose slot carries AOS is refused and falls through (reject %s)",
                  moe_batch_reject_reason_name(soa_mistagged.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 1, "the SOA tag refusal is counted (served %zu, refused %zu)", served,
                  refused);
            // An AOS entry over the SOA-tagged slot: the query would serve Q4_0 as AOS, the tag check refuses it.
            CHECK(test_moe_stream_insert_staged(backend, kLayer, 7, role, slot_s, fill_s, GGML_LAYOUT_AOS),
                  "an AOS entry over a SOA-tagged slot goes into the stage table");
            const moe_resolved_batch_result mistagged =
                test_moe_staged_ring_build(backend, src0, tag_ids, 2, 1, GGML_LAYOUT_AOS);
            CHECK(!mistagged && mistagged.reject == moe_batch_reject_reason::ROUTE_UNAVAILABLE,
                  "an entry whose slot carries another layout is refused and falls through (reject %s)",
                  moe_batch_reject_reason_name(mistagged.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 2, "the tag refusal is counted (served %zu, refused %zu)", served, refused);
            // A Q4_0 SOA entry over the SOA-tagged slot: the tags agree, but the only prompt kernel that reads Q4_0 as
            // SOA is the oneDNN batched executor (ONEDNN_BATCHED_PROMPT, llama.cpp-348c), and a staged slot is served
            // only with MMVQ_COMPAT, so the staged route refuses the kernel before the tag is looked at.
            CHECK(test_moe_stream_insert_staged(backend, kLayer, 4, role, slot_s, fill_s, GGML_LAYOUT_SOA),
                  "a Q4_0 SOA entry over the SOA-tagged slot goes into the stage table");
            const moe_resolved_batch_result soa_q4 =
                test_moe_staged_ring_build(backend, src0, soa_q4_ids, 2, 1, GGML_LAYOUT_SOA);
            CHECK(!soa_q4, "a Q4_0 SOA entry is refused and falls through (reject %s)",
                  moe_batch_reject_reason_name(soa_q4.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 3, "the Q4_0 SOA refusal is counted (served %zu, refused %zu)", served,
                  refused);
            // A Q4_0 AOS entry over the AOS slot, as case 1's, that the batched executor consumes: only the consumer
            // refuses it.
            CHECK(test_moe_stream_insert_staged(backend, kLayer, 1, role, slot_a, fill_a, GGML_LAYOUT_AOS,
                                                /*executor_consumer=*/true),
                  "an AOS entry the batched executor consumes goes into the stage table");
            const moe_resolved_batch_result claimed =
                test_moe_staged_ring_build(backend, src0, claimed_ids, 2, 1, GGML_LAYOUT_AOS);
            CHECK(!claimed && claimed.reject == moe_batch_reject_reason::ROUTE_UNAVAILABLE,
                  "an entry the executor consumes is refused and falls through to the route core (reject %s)",
                  moe_batch_reject_reason_name(claimed.reject));
            counts(backend, &served, &refused);
            CHECK(served == 1 && refused == 4, "the consumer refusal is counted (served %zu, refused %zu)", served,
                  refused);
            // The phase has no index entry for the weight, so the executor does not take it whole: the entry is a
            // refusal, not a handoff.
            const size_t n_handed_off = handed_off(backend);
            CHECK(n_handed_off == 0, "an executor entry on a weight the executor does not take is no handoff (%zu)",
                  n_handed_off);
            const std::string causes = refusals(backend);
            CHECK(causes == "layout=2 kernel(local-onednn-batched-prompt)=1 claimed=1",
                  "the refusals name their causes: two layout, one kernel with the query's reason, one claimed "
                  "(got \"%s\")",
                  causes.c_str());

            // Case 5: the next micro-batch starts with an empty table and reads its own slot.
            CHECK(test_moe_stream_begin_ubatch(backend, 2), "the next micro-batch begins");
            const moe_resolved_batch_result stale =
                test_moe_staged_ring_build(backend, src0, prompt_ids, 2, 1, GGML_LAYOUT_AOS);
            CHECK(!stale && stale.reject == moe_batch_reject_reason::ROUTE_UNAVAILABLE,
                  "after begin_ubatch the first micro-batch's entry is gone (reject %s)",
                  moe_batch_reject_reason_name(stale.reject));
            (void) test_moe_stream_insert_staged(backend, kLayer, kExpert, role, slot_b, fill_b, GGML_LAYOUT_AOS);
            const moe_resolved_batch_result second =
                test_moe_staged_ring_build(backend, src0, prompt_ids, 2, 1, GGML_LAYOUT_AOS);
            check_served(q, device, second, kExpert, GGML_LAYOUT_AOS, slot_b, fill_b, 0x22, "micro-batch 2");
            if (second && first) {
                CHECK(second.batch.operands[0].lease().resolve(device).ptr !=
                          first.batch.operands[0].lease().resolve(device).ptr,
                      "the second micro-batch's lease is not the first one's slot");
            }

            // Case 6: end_prompt clears the counts and the refusals.
            CHECK(test_moe_stream_end_prompt(backend), "end_prompt runs");
            counts(backend, &served, &refused);
            CHECK(served == 0 && refused == 0, "end_prompt clears the counts (served %zu, refused %zu)", served,
                  refused);
            const std::string cleared = refusals(backend);
            CHECK(cleared.empty(), "end_prompt clears the refusals (got \"%s\")", cleared.c_str());
        }

        q.wait();
        ggml_backend_synchronize(backend);
        slot_a = mem_handle();
        slot_s = mem_handle();
        slot_b = mem_handle();
        ring.release();
    }

    {
        // Case 7: the phase's own ring, one slot per region, and an extra for the weight, which the upload needs.
        CHECK(test_moe_stream_reserve_ring(backend, kSlot, 2), "the backend's phase reserves a ring of 2 x %zu bytes",
              kSlot);
        mem_handle        slot     = test_moe_stream_acquire_slot(backend, GGML_LAYOUT_AOS);
        const void *      slot_ptr = slot.resolve(device).ptr;
        const sycl::event fill     = slot.valid() ? mem_fill_async(slot, 0x44, kSlot, q) : sycl::event();
        CHECK(slot.valid() && slot_ptr != nullptr && slot.resolve(device).layout == GGML_LAYOUT_AOS,
              "a slot of the phase's ring, acquired as AOS");
        auto * extra    = new ggml_tensor_extra_gpu();
        src0->extra     = extra;
        const int32_t n = static_cast<int32_t>(src0->ne[2]);
        {
            const int32_t prompt_ids[] = { kExpert, kExpert };
            CHECK(test_moe_stream_insert_staged(backend, kLayer, kExpert, role, slot, fill, GGML_LAYOUT_AOS),
                  "an AOS entry over the phase's slot goes into the stage table");
            const moe_resolved_batch_result r =
                test_moe_staged_ring_build(backend, src0, prompt_ids, 2, 1, GGML_LAYOUT_AOS);
            CHECK(r, "the staged build is admitted (reject %s)", moe_batch_reject_reason_name(r.reject));
            const void * const * table =
                r ? test_moe_staged_ring_upload(backend, src0, r.batch, GGML_LAYOUT_AOS) : nullptr;
            CHECK(table != nullptr, "the staged batch's pointer table uploads");
            const std::vector<void *> &     payload = extra->weight().moe_expert_ptr_payload[device];
            const std::vector<mem_handle> & handles = extra->weight().moe_expert_handles[device];
            CHECK(payload.size() == static_cast<size_t>(n) && payload[kExpert] == slot_ptr,
                  "the payload slot holds the staged slot's pointer (got %p, want %p)",
                  payload.size() > static_cast<size_t>(kExpert) ? payload[kExpert] : nullptr, slot_ptr);
            CHECK(handles.size() == static_cast<size_t>(n) && !handles[kExpert].valid(),
                  "the payload slot's handle entry is empty: the slot is not the expert's storage");
            bool lease_is_slot = false;
            for (const mem_handle & lease : extra->weight().moe_expert_ptrs_leases[device]) {
                lease_is_slot = lease_is_slot || lease.resolve(device).ptr == slot_ptr;
            }
            CHECK(!lease_is_slot, "no active lease of the table is the staged slot");
            const uint32_t records_extra   = extra->weight().moe_stream_payload_records.load();
            const size_t   records_backend = test_moe_stream_payload_records(backend);
            CHECK(records_extra == 1 && records_backend == 1,
                  "one record for the weight, counted on its extra (extra %u, backend %zu)", records_extra,
                  records_backend);
            CHECK(extra->weight().moe_device_table_valid[device] && extra->moe_ptrs_ptr(device) == table,
                  "the device table is valid and is the one the upload returned");
            ggml_backend_synchronize(backend);
            std::vector<void *> device_table(static_cast<size_t>(n), nullptr);
            if (table != nullptr) {
                mem_copy_ptr_async(device_table.data(), table, device_table.size() * sizeof(void *), q).wait();
            }
            CHECK(device_table[kExpert] == slot_ptr, "the device table holds the staged slot's pointer (got %p)",
                  device_table[kExpert]);
        }

        // end_prompt gives the phase's ring back, so the recorded pointer goes.
        q.wait();
        ggml_backend_synchronize(backend);
        CHECK(test_moe_stream_end_prompt(backend), "end_prompt gives the phase's ring back");
        const std::vector<void *> & payload = extra->weight().moe_expert_ptr_payload[device];
        CHECK(payload.size() == static_cast<size_t>(n) && payload[kExpert] == nullptr,
              "the recorded payload slot is null once the ring is given back");
        CHECK(!extra->weight().moe_device_table_valid[device] && extra->moe_ptrs_ptr(device) == nullptr,
              "the device table is invalid, so the table pointer answers null until the next upload");
        CHECK(extra->weight().moe_stream_payload_records.load() == 0 && test_moe_stream_payload_records(backend) == 0,
              "no record is left (extra %u, backend %zu)", extra->weight().moe_stream_payload_records.load(),
              test_moe_stream_payload_records(backend));
        slot        = mem_handle();
        src0->extra = nullptr;
        release_extra_gpu(extra);  // asserts that no record names the extra
    }

    {
        // Inkling Task 29f2 (llama.cpp-8rmg): an NVFP4 expert copied from a pinned WEIGHT host owner into an AOS ring
        // slot repacks to the same WOQ planes as the same bytes copied to the device, the resident arm's source. K 256,
        // N 128: 18,432 AOS bytes; the planes are 16,384 nibble bytes and 2,048 f16 scales. Every output is prefilled
        // with a sentinel, so a repack that writes nothing fails (the positive control).
        constexpr int    kK          = 256;
        constexpr int    kN          = 128;
        constexpr size_t kAos        = static_cast<size_t>(kN) * (kK / QK_NVFP4) * sizeof(block_nvfp4);
        constexpr size_t kNib        = static_cast<size_t>(kN) * (kK / 2);
        constexpr size_t kHalves     = static_cast<size_t>(kK / QK_NVFP4_SUB) * kN;
        constexpr size_t kScaleBytes = kHalves * sizeof(sycl::half);
        constexpr size_t kPlanes     = kNib + kScaleBytes;
        static_assert(kAos == 18432, "K 256 x N 128 NVFP4 is 18,432 AOS bytes");

        unified_cache * cache = get_unified_cache_for_device(device);
        CHECK(cache != nullptr, "the NVFP4 case has the device's unified cache");
        if (cache != nullptr && !cache->host_zones_configured()) {
            // A pinned WEIGHT owner lives in a host zone, which no model load configured here (as test-mem-ops does).
            cache->configure_host_zones(2 * kSlot, 2 * kSlot, 4 * kSlot, 2 * kSlot);
        }
        CHECK(cache != nullptr && cache->host_zones_configured(), "the NVFP4 case's host zones are configured");
        sycl::queue & cq = cache != nullptr ? cache->get_queue() : q;

        alloc_request host_req{};
        host_req.queue                               = &cq;
        host_req.device                              = device;
        host_req.size                                = kAos;
        host_req.intent.role                         = alloc_role::WEIGHT;
        host_req.intent.category                     = runtime_category::OTHER;
        host_req.intent.constraints.must_host_pinned = true;
        host_req.intent.constraints.use_pinned_pool  = true;
        mem_handle         host                      = unified_allocate(host_req);
        const resolved_ptr host_view                 = host.valid() ? host.resolve() : resolved_ptr{};
        CHECK(host.valid() && host_view.ptr != nullptr && !host_view.on_device,
              "a pinned WEIGHT host owner of %zu bytes resolves to host memory", kAos);

        moe_stream_ring          ring;
        moe_stream_ring_geometry geo;
        geo.slot_bytes      = kSlot;
        geo.n_slots         = 2;
        geo.bytes           = 2 * kSlot;
        geo.region_slots    = 1;
        const bool reserved = ring.reserve(device, geo);
        CHECK(reserved, "reserve(2 slots x %zu bytes) for the NVFP4 case", kSlot);
        mem_handle staged_slot = reserved ? ring.acquire_slot(GGML_LAYOUT_AOS) : mem_handle();
        // The device copy and both outputs: RUNTIME-zone device handles.
        mem_handle resident    = make_runtime_device(cq, device, kAos);
        mem_handle out_a       = make_runtime_device(cq, device, kPlanes);
        mem_handle out_b       = make_runtime_device(cq, device, kPlanes);
        CHECK(staged_slot.valid() && resident.valid() && out_a.valid() && out_b.valid(),
              "the NVFP4 case's ring slot, device copy and two %zu-byte outputs are allocated", kPlanes);
        if (host_view.ptr != nullptr && !host_view.on_device && staged_slot.valid() && resident.valid() &&
            out_a.valid() && out_b.valid()) {
            auto * h = static_cast<uint8_t *>(host_view.ptr);
            for (size_t i = 0; i < kAos; ++i) {
                h[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
            }
            const sycl::event fa = mem_fill_async(out_a, 0xA5, kPlanes, q);
            const sycl::event fb = mem_fill_async(out_b, 0xA5, kPlanes, q);
            const sycl::event c1 = mem_copy_async(staged_slot, host, kAos, q, { ring.current_region_gate() });
            const sycl::event c2 = mem_copy_async(resident, host, kAos, q);
            q.ext_oneapi_submit_barrier({ fa, fb, c1, c2 });
            const void * src_a = staged_slot.resolve(device).ptr;
            const void * src_b = resident.resolve(device).ptr;
            auto *       nib_a = static_cast<uint8_t *>(out_a.resolve(device).ptr);
            auto *       nib_b = static_cast<uint8_t *>(out_b.resolve(device).ptr);
            repack_nvfp4_to_woq_nk_batched(&src_a, 1, nib_a, reinterpret_cast<sycl::half *>(nib_a + kNib), kK, kN, &q,
                                           device);
            repack_nvfp4_to_woq_nk_batched(&src_b, 1, nib_b, reinterpret_cast<sycl::half *>(nib_b + kNib), kK, kN, &q,
                                           device);
            std::vector<uint8_t> a(kPlanes), b(kPlanes);
            mem_copy_ptr_async(a.data(), nib_a, kPlanes, q).wait();
            mem_copy_ptr_async(b.data(), nib_b, kPlanes, q).wait();
            const size_t written = changed_bytes(a, 0, kPlanes, 0xA5);
            CHECK(written > kPlanes / 2, "the staged repack wrote its planes (%zu of %zu bytes changed)", written,
                  kPlanes);
            // Each plane on its own: a repack that wrote its nibbles and dropped every scale write still changes more
            // than half the planes' bytes.
            const size_t nib_written   = changed_bytes(a, 0, kNib, 0xA5);
            const size_t scale_written = changed_bytes(a, kNib, kPlanes, 0xA5);
            CHECK(nib_written > kNib / 2, "the staged repack changed its nibble plane (%zu of %zu bytes)", nib_written,
                  kNib);
            CHECK(scale_written > kScaleBytes / 2, "the staged repack changed its scale plane (%zu of %zu bytes)",
                  scale_written, kScaleBytes);
            CHECK(a == b, "an NVFP4 expert staged from pinned memory repacks bit-exact to its device copy");
        }

        // Case 9 (Inkling Task 29f2 (llama.cpp-8rmg)): two NVFP4 experts repacked as a windowed op's two phases repack
        // them, one call at begin 0 and one at begin 1 into the dense planes (moe_pp_woq_nvfp4_dense_planes), are
        // bit-exact to one call over both, as a windowless op repacks them. Expert 0 is a device copy, the resident
        // arm's source; expert 1 is staged into the ring slot, as a phase's host expert is. The two experts' bytes
        // differ, so a plane written from the wrong expert or at the wrong offset fails, and every output is
        // prefilled with the sentinel.
        moe_pp_woq_nvfp4_planes planes{};
        const bool              planned = moe_pp_woq_nvfp4_dense_planes(kK, kN, 2, &planes);
        CHECK(planned && planes.nibble_bytes == kNib && planes.scale_halves == kHalves,
              "the dense planes of two K %d x N %d NVFP4 experts are planned (%zu bytes)", kK, kN,
              planned ? planes.used_bytes : static_cast<size_t>(0));
        alloc_request two_req      = host_req;
        two_req.size               = 2 * kAos;
        mem_handle         host2   = unified_allocate(two_req);
        const resolved_ptr h2_view = host2.valid() ? host2.resolve() : resolved_ptr{};
        mem_handle         out_p   = planned ? make_runtime_device(cq, device, planes.used_bytes) : mem_handle();
        mem_handle         out_w   = planned ? make_runtime_device(cq, device, planes.used_bytes) : mem_handle();
        CHECK(h2_view.ptr != nullptr && !h2_view.on_device && out_p.valid() && out_w.valid(),
              "the two-expert case's pinned owner of %zu bytes and its two plane buffers are allocated", 2 * kAos);
        if (planned && h2_view.ptr != nullptr && !h2_view.on_device && staged_slot.valid() && resident.valid() &&
            out_p.valid() && out_w.valid()) {
            auto * h = static_cast<uint8_t *>(h2_view.ptr);
            for (size_t i = 0; i < 2 * kAos; ++i) {
                h[i] = static_cast<uint8_t>((i * 37u + 11u + (i / kAos) * 0x5Bu) & 0xffu);
            }
            const size_t      used = planes.used_bytes;
            const sycl::event fp   = mem_fill_async(out_p, 0xA5, used, q);
            const sycl::event fw   = mem_fill_async(out_w, 0xA5, used, q);
            const sycl::event c0   = mem_copy_async(resident, 0, host2, 0, kAos, q);
            const sycl::event c1 = mem_copy_async(staged_slot, 0, host2, kAos, kAos, q, { ring.current_region_gate() });
            q.ext_oneapi_submit_barrier({ fp, fw, c0, c1 });
            const void * srcs[2] = { resident.resolve(device).ptr, staged_slot.resolve(device).ptr };
            auto *       nib_p   = static_cast<uint8_t *>(out_p.resolve(device).ptr);
            auto *       nib_w   = static_cast<uint8_t *>(out_w.resolve(device).ptr);
            auto *       sc_p    = reinterpret_cast<sycl::half *>(nib_p + planes.scale_offset_bytes);
            auto *       sc_w    = reinterpret_cast<sycl::half *>(nib_w + planes.scale_offset_bytes);
            // The executor's per-phase call: phase `begin` repacks its one expert at begin x nibble_bytes and
            // begin x scale_halves.
            for (size_t begin = 0; begin < 2; ++begin) {
                repack_nvfp4_to_woq_nk_batched(&srcs[begin], 1, nib_p + begin * planes.nibble_bytes,
                                               sc_p + begin * planes.scale_halves, kK, kN, &q, device);
            }
            repack_nvfp4_to_woq_nk_batched(srcs, 2, nib_w, sc_w, kK, kN, &q, device);
            std::vector<uint8_t> p(used), w(used);
            mem_copy_ptr_async(p.data(), nib_p, used, q).wait();
            mem_copy_ptr_async(w.data(), nib_w, used, q).wait();
            for (size_t e = 0; e < 2; ++e) {
                const size_t nib_at   = e * planes.nibble_bytes;
                const size_t scale_at = planes.scale_offset_bytes + e * kScaleBytes;
                const size_t nib_n    = changed_bytes(p, nib_at, nib_at + kNib, 0xA5);
                const size_t scale_n  = changed_bytes(p, scale_at, scale_at + kScaleBytes, 0xA5);
                CHECK(nib_n > kNib / 2, "the two-phase repack changed expert %zu's nibble plane (%zu of %zu bytes)", e,
                      nib_n, kNib);
                CHECK(scale_n > kScaleBytes / 2,
                      "the two-phase repack changed expert %zu's scale plane (%zu of %zu bytes)", e, scale_n,
                      kScaleBytes);
            }
            CHECK(!std::equal(w.begin(), w.begin() + kNib, w.begin() + kNib),
                  "the two experts' nibble planes differ, so a plane repacked from the wrong expert fails");
            CHECK(p == w, "a two-phase NVFP4 repack at begin 0 and begin 1 is bit-exact to one call over both experts");
        }
        q.wait();
        out_w       = mem_handle();
        out_p       = mem_handle();
        host2       = mem_handle();
        out_b       = mem_handle();
        out_a       = mem_handle();
        resident    = mem_handle();
        staged_slot = mem_handle();
        if (reserved) {
            ring.release();
        }
        host = mem_handle();
    }

    ggml_free(tctx);
    ggml_backend_free(backend);
    CHECK(drain_retained_handles(true), "the final retained-handle drain completes");

    if (g_failures != 0) {
        std::printf("FAILED: %d case(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}

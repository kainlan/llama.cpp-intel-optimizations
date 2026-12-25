// Host-side decisions of the batch-1 (decode) MUL_MAT_ID path (llama.cpp-yx28).
// ggml-sycl/moe-decode-hostpath.hpp is SYCL-free, so these run without a device.
#include "ggml-sycl/moe-decode-hostpath.hpp"

#include <cstdio>
#include <vector>

#define CHECK(cond, msg)                      \
    do {                                      \
        if (!(cond)) {                        \
            std::printf("FAILED: %s\n", msg); \
            return 1;                         \
        }                                     \
    } while (0)

static ggml_sycl::moe_decode_direct_request decode_request() {
    ggml_sycl::moe_decode_direct_request r;
    r.src1_tokens  = 1;
    r.ids_tokens   = 1;
    r.ids_selected = 10;
    return r;
}

static int test_direct_request() {
    using ggml_sycl::moe_decode_direct_request_admissible;
    ggml_sycl::moe_decode_direct_request r = decode_request();
    CHECK(moe_decode_direct_request_admissible(r), "a batch-1 decode op is admissible");

    r             = decode_request();
    r.src1_tokens = 2;
    CHECK(!moe_decode_direct_request_admissible(r), "a prompt batch never takes the decode direct route");
    r            = decode_request();
    r.ids_tokens = 4;
    CHECK(!moe_decode_direct_request_admissible(r), "more than one routed token is not decode");
    r              = decode_request();
    r.ids_selected = 0;
    CHECK(!moe_decode_direct_request_admissible(r), "no selected experts means nothing to dispatch");
    r                 = decode_request();
    r.graph_recording = true;
    CHECK(!moe_decode_direct_request_admissible(r), "graph recording keeps its own MoE handling");
    r                 = decode_request();
    r.layout_override = true;
    CHECK(!moe_decode_direct_request_admissible(r), "a diagnostic layout override keeps the retained route");
    r                        = decode_request();
    r.dedicated_decode_route = true;
    CHECK(!moe_decode_direct_request_admissible(r), "types with their own decode executor are not rerouted");
    return 0;
}

static int test_direct_stamp() {
    using ggml_sycl::moe_decode_direct_stamp_current;
    ggml_sycl::moe_decode_direct_stamp s{};
    CHECK(!moe_decode_direct_stamp_current(s, 1, 1, 10), "a never-evaluated tensor must be evaluated");

    ggml_sycl::moe_decode_direct_stamp_record(s, 3, 7, 10, /*layout=*/2, /*eligible=*/true);
    CHECK(moe_decode_direct_stamp_current(s, 3, 7, 10), "same generations and rows reuse the decision");
    CHECK(s.eligible && s.layout == 2, "the recorded decision and layout are kept");
    CHECK(!moe_decode_direct_stamp_current(s, 4, 7, 10), "a replan must re-evaluate residency");
    CHECK(!moe_decode_direct_stamp_current(s, 3, 8, 10), "an expert storage rewrite must re-evaluate");
    CHECK(!moe_decode_direct_stamp_current(s, 3, 7, 8), "a different selected-row count must re-evaluate");

    // An ineligible decision is cached too: a tensor with host experts is not
    // re-probed on every decode op of the same generation.
    ggml_sycl::moe_decode_direct_stamp_record(s, 3, 9, 10, /*layout=*/0, /*eligible=*/false);
    CHECK(moe_decode_direct_stamp_current(s, 3, 9, 10) && !s.eligible, "an ineligible decision is cached");

    // Settling: a refusal is a decision, a failed attempt is not.
    using ggml_sycl::moe_decode_direct_stamp_settle;
    ggml_sycl::moe_decode_direct_stamp t{};
    moe_decode_direct_stamp_settle(t, 3, 7, 10, /*layout=*/2, ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_ELIGIBLE);
    CHECK(moe_decode_direct_stamp_current(t, 3, 7, 10) && t.eligible && t.layout == 2, "eligible is remembered");
    moe_decode_direct_stamp_settle(t, 3, 8, 10, /*layout=*/0, ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_REFUSED);
    CHECK(moe_decode_direct_stamp_current(t, 3, 8, 10) && !t.eligible, "a structural refusal is remembered");
    moe_decode_direct_stamp_settle(t, 3, 9, 10, /*layout=*/2, ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_RETRY);
    CHECK(!moe_decode_direct_stamp_current(t, 3, 9, 10), "a transient failure is not remembered as ineligible");
    CHECK(!moe_decode_direct_stamp_current(t, 3, 8, 10), "a transient failure voids the earlier decision");
    return 0;
}

// A marked check batch of 2 to 4 rows takes the decode routes; no other multi-row op does.
static int test_direct_request_check_batch() {
    using ggml_sycl::moe_decode_direct_request_admissible;
    for (int64_t rows = 0; rows <= 5; ++rows) {
        for (int marked = 0; marked <= 1; ++marked) {
            ggml_sycl::moe_decode_direct_request r = decode_request();
            r.src1_tokens                          = rows;
            r.ids_tokens                           = rows;
            r.check_batch                          = marked != 0;
            const bool want                        = rows == 1 || (marked != 0 && rows >= 2 && rows <= 4);
            if (moe_decode_direct_request_admissible(r) != want) {
                std::printf("FAILED: %d rows, %s: want %s\n", static_cast<int>(rows),
                            marked ? "marked a check batch" : "not marked", want ? "admitted" : "refused");
                return 1;
            }
        }
    }

    ggml_sycl::moe_decode_direct_request r = decode_request();
    r.check_batch                          = true;
    r.src1_tokens                          = 3;
    r.ids_tokens                           = 2;
    CHECK(!moe_decode_direct_request_admissible(r), "activation rows and routed rows must agree");

    r              = decode_request();
    r.check_batch  = true;
    r.src1_tokens  = 3;
    r.ids_tokens   = 3;
    r.ids_selected = 0;
    CHECK(!moe_decode_direct_request_admissible(r), "no selected experts means nothing to dispatch");
    r.ids_selected    = 10;
    r.graph_recording = true;
    CHECK(!moe_decode_direct_request_admissible(r), "graph recording keeps its own MoE handling for a check batch");
    r.graph_recording = false;
    r.layout_override = true;
    CHECK(!moe_decode_direct_request_admissible(r), "a layout override keeps the retained route for a check batch");
    r.layout_override        = false;
    r.dedicated_decode_route = true;
    CHECK(!moe_decode_direct_request_admissible(r), "types with their own decode executor keep it for a check batch");
    return 0;
}

// The rows of a check batch that routed to one host expert are one CPU job's work: the grouped list keeps them
// together, in row order.
static int test_host_slots_group_by_expert() {
    using ggml_sycl::moe_host_slot;
    int                        w[2]      = {};
    const void * const         host_w[4] = { &w[0], nullptr, &w[1], nullptr };
    const int32_t              ids[8]    = { 2, 0, 1, 2, 0, 3, 2, 0 };  // 4 rows of 2
    int32_t                    flags[8]  = {};
    std::vector<moe_host_slot> slots;
    CHECK(ggml_sycl::moe_host_slots_from_ids(ids, 8, host_w, 4, flags, slots), "in-range ids are accepted");
    ggml_sycl::moe_host_slots_group_by_expert(slots);

    CHECK(slots.size() == 6, "grouping neither drops nor adds a host slot");
    for (size_t i = 0; i < slots.size(); ++i) {
        CHECK(slots[i].slot >= 0 && slots[i].slot < 8 && slots[i].expert == ids[slots[i].slot] &&
                  flags[slots[i].slot] == 1,
              "each entry still names a flagged slot and the expert that slot routed to");
    }
    int runs = 1;
    for (size_t i = 1; i < slots.size(); ++i) {
        if (slots[i].expert != slots[i - 1].expert) {
            ++runs;
        } else {
            CHECK(slots[i].slot > slots[i - 1].slot, "one expert's rows stay in row order");
        }
    }
    CHECK(runs == 2, "each host expert's slots are adjacent");
    return 0;
}

// Stand-ins for graph nodes: only their identity matters.
static const int k_gate_dst  = 0;
static const int k_up_dst    = 0;
static const int k_src1      = 0;
static const int k_next_src1 = 0;
static const int k_down_dst  = 0;
static const int k_ids       = 0;
static const int k_next_ids  = 0;

static int test_direct_retry_cap() {
    using ggml_sycl::moe_decode_direct_stamp_current;
    using ggml_sycl::moe_decode_direct_stamp_settle;
    const uint32_t limit = ggml_sycl::moe_decode_direct_retry_limit;
    const auto     retry = ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_RETRY;

    ggml_sycl::moe_decode_direct_stamp s{};
    for (uint32_t i = 1; i < limit; ++i) {
        CHECK(moe_decode_direct_stamp_settle(s, 3, 7, 10, 0, retry) == retry, "a retry below the cap stays a retry");
        CHECK(!moe_decode_direct_stamp_current(s, 3, 7, 10), "a retry below the cap is not remembered");
    }
    CHECK(moe_decode_direct_stamp_settle(s, 3, 7, 10, 0, retry) == ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_REFUSED,
          "the retry that reaches the cap settles as a refusal");
    CHECK(moe_decode_direct_stamp_current(s, 3, 7, 10) && !s.eligible, "the capped refusal is remembered");

    // A generation bump starts a new count: the new storage gets its own tries.
    ggml_sycl::moe_decode_direct_stamp t{};
    for (uint32_t i = 1; i < limit; ++i) {
        moe_decode_direct_stamp_settle(t, 3, 7, 10, 0, retry);
    }
    for (uint32_t i = 1; i < limit; ++i) {
        CHECK(moe_decode_direct_stamp_settle(t, 3, 8, 10, 0, retry) == retry,
              "a storage generation bump resets the retry count");
    }
    CHECK(moe_decode_direct_stamp_settle(t, 3, 8, 10, 0, retry) == ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_REFUSED,
          "the reset count reaches the cap again for the new generation");

    // A decision in between also starts a new count.
    ggml_sycl::moe_decode_direct_stamp u{};
    for (uint32_t i = 1; i < limit; ++i) {
        moe_decode_direct_stamp_settle(u, 3, 7, 10, 0, retry);
    }
    moe_decode_direct_stamp_settle(u, 3, 7, 10, 0, ggml_sycl::MOE_DECODE_DIRECT_OUTCOME_ELIGIBLE);
    CHECK(moe_decode_direct_stamp_settle(u, 3, 7, 10, 0, retry) == retry,
          "an eligible decision resets the retry count");
    return 0;
}

static int test_shared_act_sibling() {
    using ggml_sycl::moe_shared_act_sibling_of;
    ggml_sycl::moe_gate_up_nodes pair;
    pair.gate_dst  = &k_gate_dst;
    pair.gate_src1 = &k_src1;
    pair.up_dst    = &k_up_dst;
    pair.up_src1   = &k_src1;
    CHECK(moe_shared_act_sibling_of(&pair, &k_gate_dst, &k_src1) == &k_up_dst, "gate's sibling is up");
    CHECK(moe_shared_act_sibling_of(&pair, &k_up_dst, &k_src1) == &k_gate_dst, "up's sibling is gate");

    ggml_sycl::moe_gate_up_nodes split = pair;
    split.up_src1                      = &k_next_src1;
    CHECK(moe_shared_act_sibling_of(&split, &k_gate_dst, &k_src1) == nullptr,
          "gate and up reading different src1 nodes are not siblings");
    CHECK(moe_shared_act_sibling_of(&pair, &k_gate_dst, &k_next_src1) == nullptr,
          "an op reading another src1 than the scanned pair has no sibling");

    ggml_sycl::moe_gate_up_nodes fused;  // one gate_up node: the scan files it as gate
    fused.gate_dst  = &k_gate_dst;
    fused.gate_src1 = &k_src1;
    CHECK(moe_shared_act_sibling_of(&fused, &k_gate_dst, &k_src1) == nullptr, "a fused gate_up op has no sibling");

    CHECK(moe_shared_act_sibling_of(&pair, &k_down_dst, &k_src1) == nullptr, "down has no sibling");
    CHECK(moe_shared_act_sibling_of(&pair, &k_next_src1, &k_src1) == nullptr,
          "an op that is not a scanned node has no sibling");
    CHECK(moe_shared_act_sibling_of(nullptr, &k_gate_dst, &k_src1) == nullptr,
          "a layer missing from the scan has no sibling");
    CHECK(moe_shared_act_sibling_of(&pair, nullptr, &k_src1) == nullptr, "no op, no sibling");
    return 0;
}

static int test_direct_layout() {
    using ggml_sycl::moe_decode_direct_layout_from_materialized;
    int layout = -1;
    CHECK(!moe_decode_direct_layout_from_materialized({}, &layout),
          "an expert with no record on the device has no layout");
    CHECK(moe_decode_direct_layout_from_materialized({ 3 }, &layout) && layout == 3,
          "the one materialized layout is the route's layout");
    layout = -1;
    CHECK(moe_decode_direct_layout_from_materialized({ 3, 3 }, &layout) && layout == 3,
          "repeated records of one layout still name that layout");
    CHECK(!moe_decode_direct_layout_from_materialized({ 1, 3 }, &layout),
          "two kernel-readable materialized layouts name no single one");
    return 0;
}

static int test_pool_ring() {
    using ggml_sycl::moe_pool_reserve_first;
    using ggml_sycl::moe_pool_spans_disjoint;
    // A 20-entry pool serving top-10 ops alternates halves: gate, up, down.
    CHECK(moe_pool_reserve_first(0, 10, 20) == 0, "the first reservation starts at the cursor");
    CHECK(moe_pool_reserve_first(10, 10, 20) == 10, "a reservation that fits stays at the cursor");
    CHECK(moe_pool_reserve_first(0, 10, 10) == 0, "a pool of exactly one op restarts every op");
    CHECK(moe_pool_reserve_first(15, 10, 20) == 0, "a reservation past the end restarts at entry 0");
    CHECK(moe_pool_spans_disjoint(0, 10, 10, 10), "adjacent spans are disjoint");
    CHECK(!moe_pool_spans_disjoint(0, 10, 9, 10), "an overlapping span is not disjoint");
    CHECK(!moe_pool_spans_disjoint(5, 10, 0, 10), "overlap is detected in either order");
    return 0;
}

static int test_gather_runs() {
    std::vector<ggml_sycl::moe_gather_run> runs;
    // Down projection, all ten slots on the CPU: one contiguous [640, 10] block.
    std::vector<size_t>                    src;
    for (size_t i = 0; i < 10; ++i) {
        src.push_back(4096 + i * 2560);
    }
    ggml_sycl::moe_gather_runs_build(src, 7680, 2560, runs);
    CHECK(runs.size() == 1, "ten contiguous rows gather in one copy");
    CHECK(runs[0].src_offset == 4096 && runs[0].dst_offset == 7680 && runs[0].bytes == 25600,
          "the single run covers every row");

    // A hole in the source (slot 3 ran on a GPU) splits the gather.
    src = { 0, 2560, 5120, 10240, 12800 };
    ggml_sycl::moe_gather_runs_build(src, 0, 2560, runs);
    CHECK(runs.size() == 2, "a source gap starts a new run");
    CHECK(runs[1].src_offset == 10240 && runs[1].dst_offset == 7680 && runs[1].bytes == 5120,
          "the second run lands right after the first in the destination");

    // Rows out of source order never merge backwards.
    src = { 2560, 0 };
    ggml_sycl::moe_gather_runs_build(src, 0, 2560, runs);
    CHECK(runs.size() == 2, "descending sources are copied row by row");

    src.clear();
    ggml_sycl::moe_gather_runs_build(src, 0, 2560, runs);
    CHECK(runs.empty(), "no rows, no copies");
    return 0;
}

// Gate made the copy of its src1 row; up is the one sibling allowed to reuse it.
static ggml_sycl::moe_shared_act_record act_record() {
    ggml_sycl::moe_shared_act_record r;
    r.src1_tensor    = &k_src1;
    r.sibling_dst    = &k_up_dst;
    r.graph_epoch    = 2;
    r.serial         = 4;
    r.scatter_serial = 9;
    r.view_offset    = 128;
    r.bytes          = 10240;
    r.device         = 0;
    r.valid          = true;
    return r;
}

static ggml_sycl::moe_shared_act_query up_query() {
    ggml_sycl::moe_shared_act_query q;
    q.src1_tensor    = &k_src1;
    q.op_dst         = &k_up_dst;
    q.same_source    = true;
    q.graph_epoch    = 2;
    q.scatter_serial = 9;
    q.view_offset    = 128;
    q.bytes          = 10240;
    q.device         = 0;
    return q;
}

static int test_shared_activation() {
    using ggml_sycl::moe_shared_act_reusable;
    const ggml_sycl::moe_shared_act_record r = act_record();
    ggml_sycl::moe_shared_act_query        q = up_query();
    CHECK(moe_shared_act_reusable(r, q), "up reuses its sibling gate's copy of the same src1 tensor");

    // The storage location alone proves nothing: ggml-alloc puts the next
    // layer's ffn input at the same compute-buffer offset.
    q             = up_query();
    q.src1_tensor = &k_next_src1;
    CHECK(!moe_shared_act_reusable(r, q), "the same location holding a different tensor is not the copied row");
    q        = up_query();
    q.op_dst = &k_gate_dst;
    CHECK(!moe_shared_act_reusable(r, q), "the op that made the copy is not its sibling");
    q        = up_query();
    q.op_dst = &k_down_dst;
    CHECK(!moe_shared_act_reusable(r, q), "an op that is not the recorded sibling never reuses the copy");
    ggml_sycl::moe_shared_act_record unpaired = r;
    unpaired.sibling_dst                      = nullptr;
    q                                         = up_query();
    q.op_dst                                  = nullptr;
    CHECK(!moe_shared_act_reusable(unpaired, q), "a copy made by an op with no gate/up sibling is never reused");
    q             = up_query();
    q.graph_epoch = 3;
    CHECK(!moe_shared_act_reusable(r, q), "a copy from an earlier graph compute is stale");

    q             = up_query();
    q.same_source = false;
    CHECK(!moe_shared_act_reusable(r, q), "a different src1 storage needs its own copy");
    q                = up_query();
    q.scatter_serial = 10;
    CHECK(!moe_shared_act_reusable(r, q),
          "a scatter enqueued after the copy breaks the pool ordering the copy's wait provided");
    q             = up_query();
    q.view_offset = 0;
    CHECK(!moe_shared_act_reusable(r, q), "another view of the buffer is another row");
    q       = up_query();
    q.bytes = 8192;
    CHECK(!moe_shared_act_reusable(r, q), "a different row size is a different copy");
    q        = up_query();
    q.device = 1;
    CHECK(!moe_shared_act_reusable(r, q), "another device has its own staging");
    ggml_sycl::moe_shared_act_record cleared = r;
    cleared.valid                            = false;
    CHECK(!moe_shared_act_reusable(cleared, up_query()), "a cleared record is never reused");
    return 0;
}

// Gate copied the layer's routed ids once; up and down may share that copy.
static ggml_sycl::moe_shared_ids_record ids_record() {
    ggml_sycl::moe_shared_ids_record r;
    r.ids_tensor     = &k_ids;
    r.graph_epoch    = 2;
    r.serial         = 7;
    r.scatter_serial = 9;
    r.view_offset    = 64;
    r.bytes          = 32;
    r.count          = 8;
    r.device         = 0;
    r.valid          = true;
    return r;
}

static ggml_sycl::moe_shared_ids_query ids_query() {
    ggml_sycl::moe_shared_ids_query q;
    q.ids_tensor     = &k_ids;
    q.same_source    = true;
    q.graph_epoch    = 2;
    q.staging_serial = 7;
    q.scatter_serial = 9;
    q.view_offset    = 64;
    q.bytes          = 32;
    q.count          = 8;
    q.device         = 0;
    return q;
}

static int test_shared_ids() {
    using ggml_sycl::moe_shared_ids_reusable;
    const ggml_sycl::moe_shared_ids_record r = ids_record();
    ggml_sycl::moe_shared_ids_query        q = ids_query();
    CHECK(moe_shared_ids_reusable(r, q), "up reuses the ids gate copied when no scatter came between");

    q                          = ids_query();
    q.scatter_serial           = 10;
    q.own_input_after_scatters = true;
    CHECK(moe_shared_ids_reusable(r, q), "down reuses them past its own flush: its activation copy is the later wait");

    q            = ids_query();
    q.ids_tensor = &k_next_ids;
    CHECK(!moe_shared_ids_reusable(r, q), "the same location holding another layer's ids is not the copied ids");
    q             = ids_query();
    q.same_source = false;
    CHECK(!moe_shared_ids_reusable(r, q), "a different ids storage needs its own copy");
    q             = ids_query();
    q.view_offset = 0;
    CHECK(!moe_shared_ids_reusable(r, q), "another view of the buffer is another set of ids");
    q       = ids_query();
    q.bytes = 16;
    CHECK(!moe_shared_ids_reusable(r, q), "a different byte size is a different copy");
    q       = ids_query();
    q.count = 4;
    CHECK(!moe_shared_ids_reusable(r, q), "a different id count is a different copy");
    q             = ids_query();
    q.graph_epoch = 3;
    CHECK(!moe_shared_ids_reusable(r, q), "ids from an earlier graph compute are stale");
    q        = ids_query();
    q.device = 1;
    CHECK(!moe_shared_ids_reusable(r, q), "another device has its own staging");
    q                = ids_query();
    q.scatter_serial = 10;
    CHECK(!moe_shared_ids_reusable(r, q),
          "a scatter after the copy breaks the pool ordering unless the op has a later input copy");
    q                = ids_query();
    q.staging_serial = 8;
    CHECK(!moe_shared_ids_reusable(r, q), "a refill of the staging voids the copy the record names");
    q                          = ids_query();
    q.staging_serial           = 8;
    q.own_input_after_scatters = true;
    CHECK(!moe_shared_ids_reusable(r, q), "a later input copy never revives a refilled staging");
    ggml_sycl::moe_shared_ids_record cleared = r;
    cleared.valid                            = false;
    CHECK(!moe_shared_ids_reusable(cleared, ids_query()), "a cleared record is never reused");
    ggml_sycl::moe_shared_ids_record unset = r;
    unset.ids_tensor                       = nullptr;
    q                                      = ids_query();
    q.ids_tensor                           = nullptr;
    CHECK(!moe_shared_ids_reusable(unset, q), "a record with no source is never reused");
    return 0;
}

static ggml_sycl::moe_sibling_pending_request sibling_request() {
    ggml_sycl::moe_sibling_pending_request r;
    r.pending_active     = true;
    r.sibling_slot_free  = true;
    r.reuses_activation  = true;
    r.pending_act_serial = 4;
    r.current_act_serial = 4;
    r.pending_from_pool  = true;
    r.op_from_pool       = true;
    r.pending_first      = 0;
    r.pending_count      = 10;
    r.op_first           = 10;
    r.op_count           = 10;
    r.same_row_geometry  = true;
    return r;
}

static int test_sibling_pending() {
    using ggml_sycl::moe_sibling_pending_keep;
    ggml_sycl::moe_sibling_pending_request r = sibling_request();
    CHECK(moe_sibling_pending_keep(r), "gate stays pending while up is issued into the other pool half");

    r                = sibling_request();
    r.pending_active = false;
    CHECK(!moe_sibling_pending_keep(r), "nothing pending, nothing to keep");
    r                   = sibling_request();
    r.sibling_slot_free = false;
    CHECK(!moe_sibling_pending_keep(r), "two pending jobs already fill both slots");
    r                   = sibling_request();
    r.reuses_activation = false;
    CHECK(!moe_sibling_pending_keep(r), "a new activation copy would rewrite what the pending job reads");
    r                    = sibling_request();
    r.current_act_serial = 5;
    CHECK(!moe_sibling_pending_keep(r), "the staging was rewritten since the pending job read it");
    r          = sibling_request();
    r.op_first = 0;
    CHECK(!moe_sibling_pending_keep(r), "an overlapping reservation would overwrite the pending output");
    r          = sibling_request();
    r.op_count = 0;
    CHECK(!moe_sibling_pending_keep(r), "an op with no CPU rows has nothing to overlap");
    r                   = sibling_request();
    r.same_row_geometry = false;
    CHECK(!moe_sibling_pending_keep(r), "entry spans of different row sizes cannot be compared");
    r                   = sibling_request();
    r.op_first          = 0;
    r.pending_from_pool = false;
    CHECK(moe_sibling_pending_keep(r), "a pending job with its own buffers shares no pool entries");
    return 0;
}

// The residency callback for the GLU walk tests: ctx is the one weight that executes on the host.
static bool weight_is(const ggml_tensor * w, void * ctx) {
    return w == static_cast<const ggml_tensor *>(ctx);
}

// GLU placement: only a host MUL_MAT producer is host-produced; a MUL_MAT_ID is device-produced
// and ends the walk (llama.cpp-z4kd).  Plain tensors, no context: the walk reads op and src only.
static int test_glu_input_host_produced() {
    using ggml_sycl::moe_glu_input_host_produced;
    ggml_tensor host_w{};
    ggml_tensor dev_w{};
    ggml_tensor act{};
    act.op         = GGML_OP_NONE;
    void * on_host = &host_w;

    // A dense FFN whose gate/up weights are on the host: GLU follows its producers.
    ggml_tensor gate{};
    gate.op     = GGML_OP_MUL_MAT;
    gate.src[0] = &host_w;
    gate.src[1] = &act;
    ggml_tensor glu{};
    glu.op     = GGML_OP_GLU;
    glu.src[0] = &gate;
    CHECK(moe_glu_input_host_produced(&glu, weight_is, on_host), "a GLU fed by a host MUL_MAT is host-produced");

    // The same with device weights.
    gate.src[0] = &dev_w;
    CHECK(!moe_glu_input_host_produced(&glu, weight_is, on_host), "a GLU fed by a device MUL_MAT is not host-produced");

    // A MoE layer whose experts are on the host: the MUL_MAT_ID writes device memory.
    ggml_tensor mmid{};
    mmid.op     = GGML_OP_MUL_MAT_ID;
    mmid.src[0] = &host_w;
    mmid.src[1] = &act;
    glu.src[0]  = &mmid;
    CHECK(!moe_glu_input_host_produced(&glu, weight_is, on_host),
          "a GLU fed by a host-expert MUL_MAT_ID is not host-produced");

    // A host MUL_MAT upstream of the MUL_MAT_ID's activation is behind it, so it does not count.
    ggml_tensor up_proj{};
    up_proj.op     = GGML_OP_MUL_MAT;
    up_proj.src[0] = &host_w;
    up_proj.src[1] = &act;
    mmid.src[0]    = &dev_w;
    mmid.src[1]    = &up_proj;
    CHECK(!moe_glu_input_host_produced(&glu, weight_is, on_host), "the walk does not descend through a MUL_MAT_ID");

    // Through an elementwise op, a host MUL_MAT still counts (the dense case keeps its reach).
    ggml_tensor scale{};
    scale.op     = GGML_OP_MUL;
    scale.src[0] = &up_proj;
    scale.src[1] = &act;
    glu.src[0]   = &scale;
    CHECK(moe_glu_input_host_produced(&glu, weight_is, on_host), "a host MUL_MAT behind an elementwise op counts");

    // GPT-OSS shape: the GLU reads an expert bias add (ADD_ID) over a host-expert MUL_MAT_ID.
    mmid.src[0] = &host_w;
    mmid.src[1] = &act;
    ggml_tensor bias_add{};
    bias_add.op     = GGML_OP_ADD_ID;
    bias_add.src[0] = &mmid;
    bias_add.src[1] = &act;
    glu.src[0]      = &bias_add;
    CHECK(!moe_glu_input_host_produced(&glu, weight_is, on_host),
          "a GLU fed by a bias add over a host-expert MUL_MAT_ID is not host-produced");

    // The depth bound: a host MUL_MAT 8 levels below the GLU counts, one level deeper it does not.  The
    // literal 8 is the documented reach ("within 8 levels"), so a change to MOE_GLU_INPUT_WALK_MAX_DEPTH
    // must change this test too.  The chain is elementwise ops, so only the bound decides.
    {
        constexpr int      max_depth = 8;
        static ggml_tensor chain[max_depth];
        ggml_tensor        deep{};
        deep.op     = GGML_OP_MUL_MAT;
        deep.src[0] = &host_w;
        deep.src[1] = &act;
        ggml_tensor top{};
        top.op = GGML_OP_GLU;
        // n elementwise nodes between the GLU (depth 0) and the MUL_MAT put the MUL_MAT at depth n + 1.
        for (int n = max_depth - 1; n <= max_depth; ++n) {
            for (int i = 0; i < n; ++i) {
                chain[i]        = ggml_tensor{};
                chain[i].op     = GGML_OP_ADD;
                chain[i].src[0] = i + 1 < n ? &chain[i + 1] : &deep;
                chain[i].src[1] = &act;
            }
            top.src[0]          = &chain[0];
            const bool found    = moe_glu_input_host_produced(&top, weight_is, on_host);
            const bool expected = n + 1 <= max_depth;
            CHECK(found == expected, expected ? "a host MUL_MAT at the depth bound counts" :
                                                "a host MUL_MAT one level past the depth bound does not count");
        }
    }

    // A walk that would need more than MOE_GLU_INPUT_WALK_MAX_VISITED nodes gives up as device-produced:
    // three levels of ten-way fan-out (1 + 10 + 100 + 1000 nodes), the host MUL_MAT reachable only last.
    static ggml_tensor fan1[10];
    static ggml_tensor fan2[100];
    static ggml_tensor fan3[1000];
    ggml_tensor        wide{};
    wide.op = GGML_OP_GLU;
    for (int i = 0; i < 10; ++i) {
        fan1[i]     = ggml_tensor{};
        fan1[i].op  = GGML_OP_ADD;
        wide.src[i] = &fan1[i];
        for (int j = 0; j < 10; ++j) {
            ggml_tensor & m = fan2[i * 10 + j];
            m               = ggml_tensor{};
            m.op            = GGML_OP_ADD;
            fan1[i].src[j]  = &m;
            for (int k = 0; k < 10; ++k) {
                ggml_tensor & l = fan3[(i * 10 + j) * 10 + k];
                l               = ggml_tensor{};
                l.op            = GGML_OP_NONE;
                m.src[k]        = &l;
            }
        }
    }
    ggml_tensor & last = fan3[999];
    last.op            = GGML_OP_MUL_MAT;
    last.src[0]        = &host_w;
    last.src[1]        = &act;
    CHECK(!moe_glu_input_host_produced(&wide, weight_is, on_host),
          "a walk past the visited capacity ends as device-produced");
    fan3[0].op     = GGML_OP_MUL_MAT;
    fan3[0].src[0] = &host_w;
    fan3[0].src[1] = &act;
    CHECK(moe_glu_input_host_produced(&wide, weight_is, on_host), "a host MUL_MAT within the capacity still counts");
    return 0;
}

// The submitting-thread wait census (llama.cpp-z4kd): which class a wait is counted under.
static int test_wait_census_classes() {
    using namespace ggml_sycl;
    CHECK(moe_hostpath_join_class("ffn_moe_down-29") == MOE_WAIT_B5, "a down job join is B5");
    CHECK(moe_hostpath_join_class("ffn_moe_gate-29") == MOE_WAIT_B3, "a gate job join is B3");
    CHECK(moe_hostpath_join_class("ffn_moe_up-29") == MOE_WAIT_B3, "an up job join is B3");
    CHECK(moe_hostpath_join_class(nullptr) == MOE_WAIT_B3, "an unnamed job join is B3");

    const int none = MOE_WAIT_NONE;
    CHECK(none != MOE_WAIT_JOIN && none < 0 && MOE_WAIT_JOIN < 0, "neither marker is a class");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B1, nullptr, none) == MOE_WAIT_B1, "a readback is B1");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B6, nullptr, none) == MOE_WAIT_B6, "a scatter wait is B6");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_JOIN, "ffn_moe_down-3", none) == MOE_WAIT_B5,
          "a join is classified by the joined op's name");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_JOIN, "ffn_moe_gate-3", none) == MOE_WAIT_B3,
          "a gate join outside any flush context is B3");

    // Inside the graph-boundary flush every wait is B7.
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B1, nullptr, MOE_WAIT_B7) == MOE_WAIT_B7, "boundary: a readback is B7");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B6, nullptr, MOE_WAIT_B7) == MOE_WAIT_B7, "boundary: a scatter is B7");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_JOIN, "ffn_moe_down-3", MOE_WAIT_B7) == MOE_WAIT_B7,
          "boundary: a join is B7");

    // Inside the hot-group flush a job join is B4b; other waits keep their class.
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_JOIN, "ffn_moe_down-3", MOE_WAIT_B4B) == MOE_WAIT_B4B,
          "hot group: a down join is B4b");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_JOIN, "ffn_moe_gate-3", MOE_WAIT_B4B) == MOE_WAIT_B4B,
          "hot group: a gate/up join (prefill) is B4b");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B6, nullptr, MOE_WAIT_B4B) == MOE_WAIT_B6,
          "hot group: a scatter wait stays B6");
    CHECK(moe_hostpath_wait_classify(MOE_WAIT_B2, nullptr, MOE_WAIT_B4B) == MOE_WAIT_B2,
          "hot group: an activation wait stays B2");
    return 0;
}

// A CPU job writes its pool span on the pool worker, after the submitting thread
// has moved on (llama.cpp-z4kd). Nothing on the submitting thread waits for an
// earlier scatter's H2D any more, so the job itself must not write entries that
// H2D has yet to read. Its activation copy completing proves every scatter
// enqueued before the copy has run (in-order queue); a scatter enqueued after
// the copy is covered only by waiting for it, unless it reads other entries.
static ggml_sycl::moe_cpu_job_order_request job_request() {
    ggml_sycl::moe_cpu_job_order_request r;
    r.op_from_pool           = true;
    r.op_first               = 10;
    r.op_count               = 10;
    r.row_k                  = 2560;
    r.row_n                  = 640;
    r.has_activation_copy    = true;
    r.copy_scatter_serial    = 7;
    r.current_scatter_serial = 7;
    r.flush_from_pool        = true;
    r.flush_first            = 0;
    r.flush_count            = 10;
    r.flush_row_k            = 2560;
    r.flush_row_n            = 640;
    return r;
}

static int test_cpu_job_order() {
    using ggml_sycl::moe_cpu_job_order_decide;
    using ggml_sycl::moe_cpu_job_order_waits;
    ggml_sycl::moe_cpu_job_order_request r = job_request();
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_BY_COPY,
          "gate after its own copy: the copy completing orders every earlier scatter");
    CHECK(!moe_cpu_job_order_waits(moe_cpu_job_order_decide(r)), "an order proven by the copy needs no extra wait");

    // up reuses gate's copy; gate was flushed after it (the yx28 keep refused).
    r                        = job_request();
    r.current_scatter_serial = 8;
    r.op_first               = 0;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_WAIT_LAST_FLUSH,
          "up writing gate's entries after gate's flush waits that flush's H2D");
    CHECK(moe_cpu_job_order_waits(moe_cpu_job_order_decide(r)), "waiting the flush is a wait");

    // cold after hot: one reservation, so the spans are disjoint.
    r                        = job_request();
    r.current_scatter_serial = 8;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_DISJOINT,
          "cold after hot's flush writes entries hot's H2D does not read");
    CHECK(!moe_cpu_job_order_waits(moe_cpu_job_order_decide(r)), "disjoint spans need no wait");

    r                        = job_request();
    r.current_scatter_serial = 8;
    r.flush_row_n            = 2560;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_WAIT_LAST_FLUSH,
          "entry spans of different row sizes cannot be compared, so the flush is waited");

    r                        = job_request();
    r.current_scatter_serial = 8;
    r.op_first               = 0;
    r.flush_from_pool        = false;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_DISJOINT,
          "a flush from managed buffers reads no pool entry");

    r                        = job_request();
    r.current_scatter_serial = 9;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_WAIT_QUEUE,
          "two flushes since the copy: only the last one's events are kept, so wait the queue");
    CHECK(moe_cpu_job_order_waits(moe_cpu_job_order_decide(r)), "a queue barrier is a wait");

    r                        = job_request();
    r.current_scatter_serial = 6;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_WAIT_QUEUE,
          "a serial behind the copy is not a proof of anything");

    r                     = job_request();
    r.has_activation_copy = false;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_WAIT_QUEUE,
          "a pool job with no activation copy has nothing ordering it");

    r                        = job_request();
    r.op_from_pool           = false;
    r.current_scatter_serial = 9;
    r.has_activation_copy    = false;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_OWN_BUFFERS,
          "a job off the pool writes fresh buffers no scatter reads");
    CHECK(!moe_cpu_job_order_waits(moe_cpu_job_order_decide(r)), "own buffers need no wait");

    r                        = job_request();
    r.op_count               = 0;
    r.current_scatter_serial = 8;
    r.op_first               = 0;
    CHECK(moe_cpu_job_order_decide(r) == ggml_sycl::MOE_CPU_JOB_ORDER_DISJOINT,
          "a job that writes no entries overlaps nothing");
    return 0;
}

// The event-chained hybrid decode route (llama.cpp-7pvo): the CPU job, not the submitting thread, reads the op's
// expert ids and decides which slots are the host's. Each host slot gets a flag of 1 and a task; every other slot
// keeps the device's row.
static int test_host_slots_from_ids() {
    using ggml_sycl::moe_host_slots_from_ids;
    int                                   w[4]       = {};
    const void * const                    host_w[6]  = { nullptr, &w[0], nullptr, &w[1], &w[2], nullptr };
    const int32_t                         ids[5]     = { 3, 0, 1, 5, 4 };
    int32_t                               flags[5]   = { 7, 7, 7, 7, 7 };
    std::vector<ggml_sycl::moe_host_slot> host_slots = {
        { 99, 99 }
    };
    CHECK(moe_host_slots_from_ids(ids, 5, host_w, 6, flags, host_slots), "in-range ids are accepted");
    CHECK(flags[0] == 1 && flags[1] == 0 && flags[2] == 1 && flags[3] == 0 && flags[4] == 1,
          "a slot is flagged exactly when its expert has a host weight");
    CHECK(host_slots.size() == 3 && host_slots[0].slot == 0 && host_slots[1].slot == 2 && host_slots[2].slot == 4,
          "host slots are listed in slot order, and the list is rebuilt, not appended to");
    CHECK(host_slots[0].expert == 3 && host_slots[1].expert == 1 && host_slots[2].expert == 4,
          "each host slot carries its expert, which the job needs to build the slot's task");

    int32_t in_place[5] = { 3, 0, 1, 5, 4 };
    CHECK(moe_host_slots_from_ids(in_place, 5, host_w, 6, in_place, host_slots), "the flags may overwrite the ids");
    CHECK(in_place[0] == 1 && in_place[1] == 0 && in_place[2] == 1 && in_place[3] == 0 && in_place[4] == 1,
          "in place, each id is read before its flag is written");
    CHECK(host_slots.size() == 3 && host_slots[2].slot == 4 && host_slots[0].expert == 3 && host_slots[2].expert == 4,
          "in place, the experts survive the ids being overwritten by the flags");

    const int32_t device_only[2] = { 0, 2 };
    int32_t       none[2]        = { 7, 7 };
    CHECK(moe_host_slots_from_ids(device_only, 2, host_w, 6, none, host_slots) && host_slots.empty() && none[0] == 0 &&
              none[1] == 0,
          "a token routed only to device experts gives the job no task and flags nothing");

    const int32_t bad[3]       = { 1, 6, -1 };
    int32_t       bad_flags[3] = { 7, 7, 7 };
    CHECK(!moe_host_slots_from_ids(bad, 3, host_w, 6, bad_flags, host_slots),
          "an id outside [0, n_as) is refused, so the job can stop instead of reading past the table");
    CHECK(bad_flags[0] == 1 && bad_flags[1] == 0 && bad_flags[2] == 0 && host_slots.size() == 1 &&
              host_slots[0].slot == 0 && host_slots[0].expert == 1,
          "a refused id is flagged 0 and gets no task; the valid slots are still decided");
    return 0;
}

int main() {
    if (test_direct_request() != 0 || test_direct_stamp() != 0 || test_direct_layout() != 0 ||
        test_direct_retry_cap() != 0 || test_pool_ring() != 0 || test_gather_runs() != 0 ||
        test_shared_activation() != 0 || test_shared_ids() != 0 || test_shared_act_sibling() != 0 ||
        test_sibling_pending() != 0 || test_glu_input_host_produced() != 0 || test_wait_census_classes() != 0 ||
        test_cpu_job_order() != 0 || test_host_slots_from_ids() != 0 || test_direct_request_check_batch() != 0 ||
        test_host_slots_group_by_expert() != 0) {
        return 1;
    }
    std::printf("OK: moe decode host path decisions\n");
    return 0;
}

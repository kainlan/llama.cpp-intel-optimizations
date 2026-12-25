#pragma once

// Host-side decisions of the decode MUL_MAT_ID path (llama.cpp-yx28): one token, or a check batch of 2 to 4.
//
// A decode op whose experts are all resident on the executing device can run
// from a device-resident full-coverage expert pointer table and the device ids
// tensor, with no ids readback, no per-op table upload and no host batch-ids
// upload. Deciding that eligibility walks the placement plan and every
// expert's storage, so the decision is cached per tensor and per device. The
// stamp holds what can change it: the replan epoch (a MID_LOAD_REPLAN bumps
// it), the expert storage generation (a storage rewrite bumps it) and the
// selected-row count the decision was made for. The per-op request check
// below reads only tensor shapes and flags already in hand.
//
// SYCL-free on purpose so tests/test-sycl-moe-decode-hostpath.cpp can run it
// without a device.

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_sycl {

struct moe_decode_direct_stamp {
    uint64_t plan_generation           = 0;
    uint64_t expert_storage_generation = 0;
    int64_t  selected_rows             = 0;
    int      layout                    = 0;
    bool     valid                     = false;
    bool     eligible                  = false;
    uint32_t retries                   = 0;  // RETRY outcomes in a row for these inputs
};

inline bool moe_decode_direct_stamp_current(const moe_decode_direct_stamp & s,
                                            uint64_t                        plan_generation,
                                            uint64_t                        expert_storage_generation,
                                            int64_t                         selected_rows) {
    return s.valid && s.plan_generation == plan_generation &&
           s.expert_storage_generation == expert_storage_generation && s.selected_rows == selected_rows;
}

inline void moe_decode_direct_stamp_record(moe_decode_direct_stamp & s,
                                           uint64_t                  plan_generation,
                                           uint64_t                  expert_storage_generation,
                                           int64_t                   selected_rows,
                                           int                       layout,
                                           bool                      eligible) {
    s.plan_generation           = plan_generation;
    s.expert_storage_generation = expert_storage_generation;
    s.selected_rows             = selected_rows;
    s.layout                    = layout;
    s.valid                     = true;
    s.eligible                  = eligible;
}

// How one eligibility decision ended. A refusal follows from the tensor, the
// device or the materialized storage, so it holds until the stamp's inputs
// change. A retry is a failure of the attempt itself (the table upload could
// not allocate), so the next op decides again, up to
// moe_decode_direct_retry_limit times in a row for the same inputs. The retry
// that reaches the limit settles as a refusal, so a failure that never clears
// stops costing a full decision per op. New inputs (a replan or a storage
// rewrite) start a new count.
enum moe_decode_direct_outcome {
    MOE_DECODE_DIRECT_OUTCOME_ELIGIBLE,
    MOE_DECODE_DIRECT_OUTCOME_REFUSED,
    MOE_DECODE_DIRECT_OUTCOME_RETRY,
};

constexpr uint32_t moe_decode_direct_retry_limit = 8;

inline moe_decode_direct_outcome moe_decode_direct_stamp_settle(moe_decode_direct_stamp & s,
                                                                uint64_t                  plan_generation,
                                                                uint64_t                  expert_storage_generation,
                                                                int64_t                   selected_rows,
                                                                int                       layout,
                                                                moe_decode_direct_outcome outcome) {
    if (outcome == MOE_DECODE_DIRECT_OUTCOME_RETRY) {
        const bool same_inputs = s.plan_generation == plan_generation &&
                                 s.expert_storage_generation == expert_storage_generation &&
                                 s.selected_rows == selected_rows;
        const uint32_t retries = same_inputs ? s.retries + 1 : 1;
        if (retries >= moe_decode_direct_retry_limit) {
            moe_decode_direct_stamp_record(s, plan_generation, expert_storage_generation, selected_rows, layout,
                                           /*eligible=*/false);
            s.retries = retries;
            return MOE_DECODE_DIRECT_OUTCOME_REFUSED;
        }
        s.plan_generation           = plan_generation;
        s.expert_storage_generation = expert_storage_generation;
        s.selected_rows             = selected_rows;
        s.valid                     = false;
        s.retries                   = retries;
        return outcome;
    }
    moe_decode_direct_stamp_record(s, plan_generation, expert_storage_generation, selected_rows, layout,
                                   outcome == MOE_DECODE_DIRECT_OUTCOME_ELIGIBLE);
    s.retries = 0;
    return outcome;
}

// The route's layout is the one expert 0 is materialized in on the device:
// what the unified cache loaded, not what a policy would pick. `layouts` lists
// the layouts of expert 0's records on that device that the batched kernel
// reads; a copy held for another executor (a prompt-processing alternate, say)
// is not in it. Exactly one distinct layout is the answer; none, or more than
// one, leaves the route without one.
inline bool moe_decode_direct_layout_from_materialized(const std::vector<int> & layouts, int * layout) {
    if (layouts.empty() || !layout) {
        return false;
    }
    for (int candidate : layouts) {
        if (candidate != layouts.front()) {
            return false;
        }
    }
    *layout = layouts.front();
    return true;
}

struct moe_decode_direct_request {
    int64_t src1_tokens            = 0;      // src1->ne[2]
    int64_t ids_tokens             = 0;      // ids->ne[1]
    int64_t ids_selected           = 0;      // ids->ne[0]
    bool    graph_recording        = false;
    bool    layout_override        = false;  // diagnostic GGML_SYCL layout override active
    bool    dedicated_decode_route = false;  // MXFP4 / Q1_0 / NVFP4 own their decode executors
    bool    check_batch            = false;  // the caller marked this graph as a check batch
};

// Both decode routes take one token, or the 2 to 4 tokens of a marked check batch: every routed slot then reads its
// own token's activation row. An unmarked multi-row op is a prompt, whatever its size.
constexpr int64_t moe_check_batch_max_rows = 4;

inline bool moe_decode_direct_request_admissible(const moe_decode_direct_request & r) {
    const bool rows_admitted =
        r.src1_tokens == r.ids_tokens &&
        (r.ids_tokens == 1 || (r.check_batch && r.ids_tokens >= 2 && r.ids_tokens <= moe_check_batch_max_rows));
    return rows_admitted && r.ids_selected > 0 && !r.graph_recording && !r.layout_override && !r.dedicated_decode_route;
}

// ---------------------------------------------------------------------------
// CPU-expert decode ops (llama.cpp-yx28 stage 2): host-tiered experts run on
// the CPU from PinnedBufferPool staging, and the results scatter back H2D.
// ---------------------------------------------------------------------------

// The PinnedBufferPool ring: the first entry reserve(n) hands out from
// `cursor` in a pool of `capacity` entries. PinnedBufferPool::reserve() and
// the sibling decision below, which predicts a reservation, share it.
inline size_t moe_pool_reserve_first(size_t cursor, size_t n, size_t capacity) {
    return cursor + n > capacity ? 0 : cursor;
}

inline bool moe_pool_spans_disjoint(size_t a_first, size_t a_count, size_t b_first, size_t b_count) {
    return a_first + a_count <= b_first || b_first + b_count <= a_first;
}

// One copy per run of rows whose sources are contiguous. Destination row i
// lands at dst_base + i * row_bytes, so destinations are always contiguous.
struct moe_gather_run {
    size_t src_offset = 0;
    size_t dst_offset = 0;
    size_t bytes      = 0;
};

inline void moe_gather_runs_build(const std::vector<size_t> &   src_offsets,
                                  size_t                        dst_base,
                                  size_t                        row_bytes,
                                  std::vector<moe_gather_run> & runs) {
    runs.clear();
    for (size_t i = 0; i < src_offsets.size(); ++i) {
        const size_t dst = dst_base + i * row_bytes;
        if (!runs.empty()) {
            moe_gather_run & last = runs.back();
            if (last.src_offset + last.bytes == src_offsets[i] && last.dst_offset + last.bytes == dst) {
                last.bytes += row_bytes;
                continue;
            }
        }
        moe_gather_run run;
        run.src_offset = src_offsets[i];
        run.dst_offset = dst;
        run.bytes      = row_bytes;
        runs.push_back(run);
    }
}

// What the shared activation staging (one src1 row, read by every host
// expert of gate and of up) currently holds.
struct moe_shared_act_record {
    const void * src1_tensor    = nullptr;  // graph node the row was copied from
    const void * sibling_dst    = nullptr;  // the one op that may reuse it
    uint64_t     graph_epoch    = 0;
    uint64_t     serial         = 0;        // never repeats: one value per rewrite of the staging
    uint64_t     scatter_serial = 0;        // CPU scatter flushes enqueued before the copy
    size_t       view_offset    = 0;
    size_t       bytes          = 0;
    int          device         = -1;
    bool         valid          = false;
};

// A layer's gate and up MUL_MAT_ID nodes as the graph scan found them, with
// the src1 node each reads. Identities only; nothing is dereferenced.
struct moe_gate_up_nodes {
    const void * gate_dst  = nullptr;
    const void * gate_src1 = nullptr;
    const void * up_dst    = nullptr;
    const void * up_src1   = nullptr;
};

// The one op that may reuse the activation row `dst` copies to host: the
// other half of its layer's gate/up pair, and only when gate, up and `dst`
// all read the same src1 node. Anything else -- down, a fused gate_up (the
// scan finds no up), an op the scan did not find, a layer it has no pair for
// (`pair` null) -- has no sibling and makes its own copy.
inline const void * moe_shared_act_sibling_of(const moe_gate_up_nodes * pair, const void * dst, const void * dst_src1) {
    if (!pair || !dst || !dst_src1 || !pair->gate_dst || !pair->up_dst || pair->gate_src1 != dst_src1 ||
        pair->up_src1 != dst_src1) {
        return nullptr;
    }
    if (dst == pair->gate_dst) {
        return pair->up_dst;
    }
    return dst == pair->up_dst ? pair->gate_dst : nullptr;
}

struct moe_shared_act_query {
    const void * src1_tensor    = nullptr;
    const void * op_dst         = nullptr;
    bool         same_source    = false;  // src1's storage handle has the recorded identity
    uint64_t     graph_epoch    = 0;
    uint64_t     scatter_serial = 0;
    size_t       view_offset    = 0;
    size_t       bytes          = 0;
    int          device         = -1;
};

// An op may skip its own activation copy when the staging already holds its
// src1 row. The storage location alone does not say that: the compute buffer
// reuses offsets, so the next layer's input can sit where this one's did. The
// row is this op's only if it was copied from the same src1 node, for this
// op's gate/up sibling, within the same graph compute. The scatter serial
// matters because the copy's completion is what orders every earlier scatter
// H2D ahead of this op's writes to its pool entries; a scatter enqueued after
// the copy is not covered by it.
inline bool moe_shared_act_reusable(const moe_shared_act_record & r, const moe_shared_act_query & q) {
    return r.valid && r.src1_tensor != nullptr && r.src1_tensor == q.src1_tensor && r.sibling_dst != nullptr &&
           r.sibling_dst == q.op_dst && r.graph_epoch == q.graph_epoch && q.same_source &&
           r.scatter_serial == q.scatter_serial && r.view_offset == q.view_offset && r.bytes == q.bytes &&
           r.device == q.device;
}

// What the shared routed-expert id staging (one layer's ids, read by the host
// experts of gate, up and down) currently holds.
struct moe_shared_ids_record {
    const void * ids_tensor     = nullptr;  // graph node the ids were copied from
    uint64_t     graph_epoch    = 0;
    uint64_t     serial         = 0;        // never repeats: one value per rewrite of the staging
    uint64_t     scatter_serial = 0;        // CPU scatter flushes enqueued before the copy
    size_t       view_offset    = 0;
    size_t       bytes          = 0;
    int          count          = 0;  // ids per token times tokens
    int          device         = -1;
    bool         valid          = false;
};

struct moe_shared_ids_query {
    const void * ids_tensor               = nullptr;
    bool         same_source              = false;  // the ids storage handle has the recorded identity
    uint64_t     graph_epoch              = 0;
    uint64_t     staging_serial           = 0;      // the staging's own rewrite counter now
    uint64_t     scatter_serial           = 0;
    size_t       view_offset              = 0;
    size_t       bytes                    = 0;
    int          count                    = 0;
    int          device                   = -1;
    // This op waits on an input copy it enqueued after the last scatter
    // flush, so the job's pool writes follow every earlier scatter H2D even
    // though no scatter serial matches.
    bool         own_input_after_scatters = false;
};

// An op may skip its own routed-id copy when the staging already holds its
// ids. Same rule as the activation row, with one more way to be ordered: the
// recorded copy's completion orders every earlier scatter H2D ahead of this
// job's pool writes only while no scatter was enqueued after it, unless this
// op has an input copy of its own enqueued after those scatters (down's
// activation gather) whose completion the job also waits for.
inline bool moe_shared_ids_reusable(const moe_shared_ids_record & r, const moe_shared_ids_query & q) {
    return r.valid && r.ids_tensor != nullptr && r.ids_tensor == q.ids_tensor && q.same_source &&
           r.graph_epoch == q.graph_epoch && r.serial == q.staging_serial && r.view_offset == q.view_offset &&
           r.bytes == q.bytes && r.count == q.count && r.device == q.device &&
           (r.scatter_serial == q.scatter_serial || q.own_input_after_scatters);
}

// May this op's CPU job be issued while the pending job (gate, typically) is
// still running, instead of joining and scattering it first? Each condition
// guards a resource the two jobs would otherwise share.
struct moe_sibling_pending_request {
    bool     pending_active     = false;  // a CPU job is pending in the primary slot
    bool     sibling_slot_free  = false;  // the second slot can hold it
    bool     reuses_activation  = false;  // this op reads the pending job's activation copy, making none
    uint64_t pending_act_serial = 0;      // staging contents the pending job reads
    uint64_t current_act_serial = 0;      // staging contents now
    bool     pending_from_pool  = false;
    bool     op_from_pool       = false;
    size_t   pending_first      = 0;      // pool entries the pending job writes and its scatter reads
    size_t   pending_count      = 0;
    size_t   op_first           = 0;      // this op's predicted reservation
    size_t   op_count           = 0;
    bool     same_row_geometry  = false;  // equal K and N, so entry spans compare
};

inline bool moe_sibling_pending_keep(const moe_sibling_pending_request & r) {
    if (!r.pending_active || !r.sibling_slot_free || !r.reuses_activation || r.op_count == 0 ||
        r.pending_act_serial != r.current_act_serial) {
        return false;
    }
    if (!r.pending_from_pool || !r.op_from_pool) {
        return true;  // one side owns separate buffers
    }
    return r.same_row_geometry && moe_pool_spans_disjoint(r.pending_first, r.pending_count, r.op_first, r.op_count);
}

// Where a GLU runs follows where its input was produced.  The input is
// host-produced when, within 8 levels, it comes from a MUL_MAT whose weight
// executes on the host: that MUL_MAT runs on the CPU backend, so the GLU stays
// there with it.  A MUL_MAT_ID ends the walk and counts as device-produced, host
// experts or not: this backend always admits it and writes its output to device
// memory (the host experts' rows arrive by the scatter H2D).  Counting it as a
// host producer moved the GLU of every host-expert layer to the CPU backend,
// which costs two scheduler copies and two split boundaries per layer.  The
// split also starts the down projection in a new graph_compute, whose entry
// clears the per-layer ids cache, so down read the expert ids back a second
// time (llama.cpp-z4kd).
//
// The residency question is a callback (function pointer plus context) so the
// walk runs without a device.  The walk descends at most
// MOE_GLU_INPUT_WALK_MAX_DEPTH producer levels below the GLU and remembers up to
// MOE_GLU_INPUT_WALK_MAX_VISITED nodes; a graph that needs more ends the walk as
// device-produced, which keeps the GLU on SYCL and costs at most a copy.
//
// A MUL_MAT whose weight is on the device does not end the walk yet, so the walk
// can reach an earlier layer's host MUL_MAT through it (llama.cpp-p8p0).
typedef bool (*moe_weight_on_host_fn)(const ggml_tensor * weight, void * ctx);

constexpr int MOE_GLU_INPUT_WALK_MAX_DEPTH   = 8;
constexpr int MOE_GLU_INPUT_WALK_MAX_VISITED = 256;

struct moe_glu_input_walk_state {
    moe_weight_on_host_fn weight_on_host;
    void *                ctx;
    const ggml_tensor *   visited[MOE_GLU_INPUT_WALK_MAX_VISITED];
    int                   n_visited;
};

inline bool moe_glu_input_walk(const ggml_tensor * t, moe_glu_input_walk_state & st, int depth) {
    if (!t || depth > MOE_GLU_INPUT_WALK_MAX_DEPTH) {
        return false;
    }
    for (int i = 0; i < st.n_visited; ++i) {
        if (st.visited[i] == t) {
            return false;
        }
    }
    if (st.n_visited == MOE_GLU_INPUT_WALK_MAX_VISITED) {
        return false;
    }
    st.visited[st.n_visited++] = t;
    if (t->op == GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr && st.weight_on_host(t->src[0], st.ctx)) {
        return true;
    }
    for (int s = 0; s < GGML_MAX_SRC && t->src[s] != nullptr; ++s) {
        if (moe_glu_input_walk(t->src[s], st, depth + 1)) {
            return true;
        }
    }
    return false;
}

inline bool moe_glu_input_host_produced(const ggml_tensor * op, moe_weight_on_host_fn weight_on_host, void * ctx) {
    moe_glu_input_walk_state st;
    st.weight_on_host = weight_on_host;
    st.ctx            = ctx;
    st.n_visited      = 0;
    return moe_glu_input_walk(op, st, 0);
}

// Wait classes of the host-expert MoE decode path's submitting-thread census
// (llama.cpp-z4kd), printed under GGML_SYCL_MOE_IDS_COPY_TRACE:
//   B1  expert-id readback (synchronous D2H)
//   B2  activation copy and host-lease producer waits before a CPU job
//   B3  join of a gate/up CPU job at a flush
//   B4  down-projection activation gather
//   B4b join of the hot down group right after issuing it
//   B5  join of a down CPU job at a flush
//   B6  wait for an earlier scatter H2D (flush prologue, sibling join)
//   B7  any of the above inside the graph-boundary flush or drain
//   B8  the backend's synchronize: its sleep on the CPU expert jobs' gates and
//       its stream wait (llama.cpp-qwn5), on the thread that synchronizes
//   B9  the whole-queue waits of the backend's graph code (ggml_sycl_trace_queue_wait:
//       the periodic drain, the graph-compute exit wait and the rest): their sleep on
//       the gates and the queue wait (llama.cpp-qwn5)
// B1..B7 are the waits the path paid before its CPU jobs were event-chained
// (llama.cpp-z4kd).  Only B1 and the graph-boundary B7 still wait on the
// submitting thread, and B2 for a CPU job whose input marker was not armed:
// that thread then waits the job's inputs itself (llama.cpp-42zj), so B2 reads 0
// while every marker is armed.  B3..B6 read 0, and a change that brings one of
// those waits back shows in its class.
// MOE_WAIT_NONE and MOE_WAIT_JOIN are not classes.  MOE_WAIT_NONE is the flush
// context outside any flush that forces a class.  MOE_WAIT_JOIN is an input the
// classifier keeps for a CPU job join, whose class (B3 or B5) it reads from the
// joined op's name.  No live wait passes it since the joins left the submitting
// thread (llama.cpp-z4kd); test-sycl-moe-decode-hostpath covers its classification.
enum moe_hostpath_wait_class : int {
    MOE_WAIT_NONE = -2,
    MOE_WAIT_JOIN = -1,
    MOE_WAIT_B1,
    MOE_WAIT_B2,
    MOE_WAIT_B3,
    MOE_WAIT_B4,
    MOE_WAIT_B4B,
    MOE_WAIT_B5,
    MOE_WAIT_B6,
    MOE_WAIT_B7,
    MOE_WAIT_B8,
    MOE_WAIT_B9,
    MOE_WAIT_COUNT,
};

// A CPU job join is B5 for a down projection and B3 otherwise.
inline int moe_hostpath_join_class(const char * joined_name) {
    return joined_name && strstr(joined_name, "down") ? MOE_WAIT_B5 : MOE_WAIT_B3;
}

// The class one wait is counted under.  `context` is the class an enclosing
// flush forces (MOE_WAIT_NONE for none): inside the graph-boundary flush every wait is B7;
// inside the hot-group flush a job join (B3 or B5) is B4b and other waits keep
// their own class.
inline int moe_hostpath_wait_classify(int natural, const char * joined_name, int context) {
    const int cls = natural == MOE_WAIT_JOIN ? moe_hostpath_join_class(joined_name) : natural;
    if (context == MOE_WAIT_B7) {
        return MOE_WAIT_B7;
    }
    if (context == MOE_WAIT_B4B && (cls == MOE_WAIT_B3 || cls == MOE_WAIT_B5)) {
        return MOE_WAIT_B4B;
    }
    return cls;
}

// What a CPU job must wait for, on the pool worker, before it writes its pool
// span (llama.cpp-z4kd). The submitting thread no longer waits for a job or for
// a scatter, so a job can be issued while an earlier scatter H2D that reads the
// same pool entries is still queued (the pool is disjoint only within one op).
// The job's activation copy completing proves every scatter enqueued before the
// copy has run, because the copy and the scatters share one in-order queue. A
// scatter flushed after the copy needs its own wait unless it reads entries this
// job does not write. Only the most recent flush's H2D events are kept, so two
// or more flushes since the copy are covered by a barrier on the queue instead.
enum moe_cpu_job_order {
    MOE_CPU_JOB_ORDER_BY_COPY,          // the activation copy orders every earlier scatter
    MOE_CPU_JOB_ORDER_DISJOINT,         // the one later scatter reads other entries
    MOE_CPU_JOB_ORDER_OWN_BUFFERS,      // off the pool: fresh buffers no scatter reads
    MOE_CPU_JOB_ORDER_WAIT_LAST_FLUSH,  // wait the H2D events of the one later flush
    MOE_CPU_JOB_ORDER_WAIT_QUEUE,       // wait a barrier submitted on the queue now
};

struct moe_cpu_job_order_request {
    bool     op_from_pool           = false;
    size_t   op_first               = 0;  // pool entries this job writes
    size_t   op_count               = 0;
    int64_t  row_k                  = 0;
    int64_t  row_n                  = 0;
    bool     has_activation_copy    = false;  // the job reads rows a queued D2H copied
    uint64_t copy_scatter_serial    = 0;      // scatter flushes enqueued before that copy
    uint64_t current_scatter_serial = 0;      // scatter flushes enqueued now
    bool     flush_from_pool        = false;  // the most recent flush read pool entries ...
    size_t   flush_first            = 0;      // ... these
    size_t   flush_count            = 0;
    int64_t  flush_row_k            = 0;
    int64_t  flush_row_n            = 0;
};

inline moe_cpu_job_order moe_cpu_job_order_decide(const moe_cpu_job_order_request & r) {
    if (!r.op_from_pool) {
        return MOE_CPU_JOB_ORDER_OWN_BUFFERS;
    }
    if (!r.has_activation_copy || r.current_scatter_serial < r.copy_scatter_serial) {
        return MOE_CPU_JOB_ORDER_WAIT_QUEUE;
    }
    if (r.current_scatter_serial == r.copy_scatter_serial) {
        return MOE_CPU_JOB_ORDER_BY_COPY;
    }
    if (r.current_scatter_serial - r.copy_scatter_serial > 1) {
        return MOE_CPU_JOB_ORDER_WAIT_QUEUE;
    }
    if (!r.flush_from_pool) {
        return MOE_CPU_JOB_ORDER_DISJOINT;
    }
    const bool same_geometry = r.row_k == r.flush_row_k && r.row_n == r.flush_row_n;
    if (same_geometry && moe_pool_spans_disjoint(r.flush_first, r.flush_count, r.op_first, r.op_count)) {
        return MOE_CPU_JOB_ORDER_DISJOINT;
    }
    return MOE_CPU_JOB_ORDER_WAIT_LAST_FLUSH;
}

inline bool moe_cpu_job_order_waits(moe_cpu_job_order o) {
    return o == MOE_CPU_JOB_ORDER_WAIT_LAST_FLUSH || o == MOE_CPU_JOB_ORDER_WAIT_QUEUE;
}

// ---------------------------------------------------------------------------
// The event-chained hybrid decode route (llama.cpp-7pvo). A decode op whose
// experts split between the device and the host no longer reads its expert ids
// on the submitting thread: the ids are copied asynchronously into pinned
// staging, and the CPU job, once that copy has landed, decides which slots are
// the host's. The device kernel computes every slot from a pointer table whose
// host slots name a device expert, and the scatter overwrites the slots this
// decision flags.
// ---------------------------------------------------------------------------

// One host slot of a decode op: the slot, and the expert its id named. The
// expert is kept because the flags may overwrite the ids it was read from.
struct moe_host_slot {
    int32_t slot   = -1;
    int32_t expert = -1;
};

// host_weight[e] is expert e's host weight, nullptr when e runs on the device.
// flags[k] becomes 1 for a host slot and 0 otherwise, and host_slots is rebuilt
// as the host slots in slot order, each with its expert. flags may be ids
// itself: each id is read before its flag is written. Returns false when an id
// lies outside [0, n_as); that slot is flagged 0 and listed nowhere, and the
// caller must stop: no expert computes that slot's row, and when the record
// has a device half its kernel read the table at that id too.
inline bool moe_host_slots_from_ids(const int32_t *              ids,
                                    size_t                       n_ids,
                                    const void * const *         host_weight,
                                    size_t                       n_as,
                                    int32_t *                    flags,
                                    std::vector<moe_host_slot> & host_slots) {
    host_slots.clear();
    bool in_range = true;
    for (size_t k = 0; k < n_ids; ++k) {
        const int32_t e    = ids[k];
        const bool    ok   = e >= 0 && static_cast<size_t>(e) < n_as;
        const bool    host = ok && host_weight[e] != nullptr;
        in_range           = in_range && ok;
        flags[k]           = host ? 1 : 0;
        if (host) {
            moe_host_slot hs;
            hs.slot   = static_cast<int32_t>(k);
            hs.expert = e;
            host_slots.push_back(hs);
        }
    }
    return in_range;
}

// A check batch routes several tokens, so one host expert can hold several slots. Grouped by expert, the rows that
// share an expert are adjacent in the CPU job's task list and reach it as one group (one job, weights read once where
// the CPU path groups them). Slot order holds within an expert.
inline void moe_host_slots_group_by_expert(std::vector<moe_host_slot> & host_slots) {
    std::stable_sort(host_slots.begin(), host_slots.end(),
                     [](const moe_host_slot & a, const moe_host_slot & b) { return a.expert < b.expert; });
}

}  // namespace ggml_sycl

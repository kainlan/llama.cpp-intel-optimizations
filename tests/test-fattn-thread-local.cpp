// Device test: FlashAttention's device buffers belong to the backend context.
//
// The operand-staging slots (the sinks, the mask, and the rel bias table and positions) are members of the backend
// context. This test reserves them on a context from a worker thread and checks, for each group of buffers it lists,
// that
//   - the allocations are still held after that thread has exited (a thread's end releases nothing),
//   - a second reserve of the same size reuses every buffer,
//   - a larger reserve replaces every buffer, one given up for one allocated,
//   - a reserve on another queue replaces every buffer, so none stays on the queue the context left, and
//   - freeing the backend releases all of them, on a thread that stays alive.
// It reads the counters the buffers' release keeps and the allocator ids of their handles, which are never reused.
// It does not read the device arena.
//
// Then, for the operand-staging slots (llama.cpp-0194):
//   - a slot replaced because it grew, or because the context moved to another queue, is not released while a command
//     submitted before the replacement may still read it: the test holds the queue behind a host task, queues a copy
//     out of each old slot behind it, replaces the slots, and reads the use count of each old allocation's owner
//     through a copy of its handle. Something besides the test's copy must still hold it. Once the queue has run, the
//     retention store must have let it go. The replacement must not wait for the queue: a host wait there would stall
//     on the held queue, and the host task gives up after HOLD_SECONDS and says so.
//   - a slot replaced while this thread records a command graph is not released: a barrier would be a node of the
//     graph. When the slots' queue records too, as it does for a recorder, the replaced slots go to the recording's
//     sink, which holds them for the graph's life. When only the thread records, they stay with the context until a
//     reserve that does not record, and the sink holds the slot the recording's staging copy wrote. The test sets the
//     thread's recording state as a recorder does, and records the queue into a graph it never runs.
//   - a staging allocation that fails refuses by name (ggml_sycl_fallback_error) and never hands back the host memory
//     it was asked to stage: a kernel would read host memory through it. The slot is left as it was. Without the
//     forced failure the same request returns a device copy of the bytes, the positive control.
// The file name is the one its registration and the test inventory carry.
//
// Usage:
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-fattn-thread-local

#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/mem-handle.hpp"
#include "ggml-sycl/unified-cache.hpp"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>

#if !defined(GGML_USE_SYCL)
int main() {
    fprintf(stderr, "GGML_USE_SYCL not enabled; skipping test.\n");
    return LLAMA_TEST_EXIT_SKIP;
}
#else

extern "C" {
int           ggml_sycl_test_fattn_operand_stage_allocs();
bool          ggml_sycl_test_fattn_operand_stage_touch(ggml_backend_t backend, size_t bytes, sycl::queue * stream);
size_t        ggml_sycl_test_fattn_operand_stage_ids(ggml_backend_t backend, uint64_t * ids, size_t capacity);
sycl::queue * ggml_sycl_test_fattn_context_stream(ggml_backend_t backend);
size_t ggml_sycl_test_fattn_operand_stage_owners(ggml_backend_t backend, ggml_sycl::mem_handle * out, size_t capacity);
void   ggml_sycl_test_fattn_operand_stage_fail_next_alloc(bool on);
int    ggml_sycl_test_fattn_operand_stage_copy(ggml_backend_t backend,
                                               const void *   src,
                                               size_t         bytes,
                                               const void **  out,
                                               const char **  reason);
}

// This thread's command-graph recording flag (ggml-sycl.cpp). The recording cases set it as a recorder does.
extern thread_local bool g_ggml_sycl_graph_recording;

namespace sycl_ex = sycl::ext::oneapi::experimental;

static const size_t MAX_PER_CONTEXT = 5;
static const size_t SMALL_BYTES     = 64 * sizeof(float);
static const size_t LARGE_BYTES     = 16 * SMALL_BYTES;
// How long the host task that holds a queue waits for the test to let it go. A replacement that waits for the queue
// would stall this long; a correct one returns at once.
static const int    HOLD_SECONDS    = 20;

// One group of context-owned buffers: how to reserve it (a null stream is the context's own queue), how to count
// what is live, how to read the allocator ids of what the context holds, and how many buffers the group has.
struct buffer_group {
    const char * name;
    bool (*touch)(ggml_backend_t backend, size_t bytes, sycl::queue * stream);
    int (*live)();
    size_t (*ids)(ggml_backend_t backend, uint64_t * ids, size_t capacity);
    size_t per_context;
};

static const buffer_group BUFFER_GROUPS[] = {
    { "operand-staging slots", ggml_sycl_test_fattn_operand_stage_touch, ggml_sycl_test_fattn_operand_stage_allocs,
     ggml_sycl_test_fattn_operand_stage_ids, 5 },
};

static const size_t N_BUFFER_GROUPS = sizeof(BUFFER_GROUPS) / sizeof(BUFFER_GROUPS[0]);

struct buffer_ids {
    uint64_t id[MAX_PER_CONTEXT] = {};
};

// Reads the ids of the group's buffers. False, with its own message, when the group has another number of buffers
// than the table says or when one of them has no id: the checks below could not tell reused from replaced.
static bool buffer_ids_read(const buffer_group & group, ggml_backend_t backend, buffer_ids & out) {
    const size_t n = group.ids(backend, out.id, MAX_PER_CONTEXT);
    if (n != group.per_context) {
        fprintf(stderr, "The context reports %zu %s, expected %zu\n", n, group.name, group.per_context);
        return false;
    }
    for (size_t i = 0; i < group.per_context; ++i) {
        if (out.id[i] == 0) {
            fprintf(stderr, "Buffer %zu of the context's %s has no allocator id\n", i, group.name);
            return false;
        }
    }
    return true;
}

// Reserves `bytes` in every buffer of the group on `stream` and reads the ids back. False, with its own message,
// when the reserve fails or an id cannot be read.
static bool buffer_group_touch(const buffer_group & group,
                               ggml_backend_t       backend,
                               size_t               bytes,
                               sycl::queue *        stream,
                               buffer_ids &         out) {
    if (!group.touch(backend, bytes, stream)) {
        fprintf(stderr, "Failed to reserve %zu bytes in the context's %s\n", bytes, group.name);
        return false;
    }
    return buffer_ids_read(group, backend, out);
}

// How many of the group's buffers are the same allocation in both readings.
static size_t buffer_ids_kept(const buffer_group & group, const buffer_ids & a, const buffer_ids & b) {
    size_t kept = 0;
    for (size_t i = 0; i < group.per_context; ++i) {
        kept += a.id[i] == b.id[i] ? 1 : 0;
    }
    return kept;
}

// Whether the context still allocates on `home`. The reuse check below means something only then: a context whose
// queue changed between two touches is right to replace every buffer. False with its own message.
static bool context_queue_is(ggml_backend_t backend, const sycl::queue * home, const char * when) {
    if (ggml_sycl_test_fattn_context_stream(backend) != home) {
        fprintf(stderr, "The context's queue changed between touches (%s)\n", when);
        return false;
    }
    return true;
}

// Runs the checks that need a live context on one group. `before` is the group's live count before the context
// allocated anything, `home` is the queue the context allocates on, and `other` is a second queue on the same
// SYCL context and device.
static bool buffer_group_check(const buffer_group & group,
                               ggml_backend_t       backend,
                               int                  before,
                               const sycl::queue *  home,
                               sycl::queue &        other) {
    const int expected = before + static_cast<int>(group.per_context);

    bool        touched = false;
    std::thread worker([&]() { touched = group.touch(backend, SMALL_BYTES, nullptr); });
    worker.join();
    if (!touched) {
        fprintf(stderr, "Failed to allocate the context's %s in the worker thread\n", group.name);
        return false;
    }
    if (!context_queue_is(backend, home, "after the first")) {
        return false;
    }

    // The worker has exited. The allocations are the context's, so they are still held.
    if (group.live() != expected) {
        fprintf(stderr, "The %s did not outlive the thread that allocated them (before=%d after=%d)\n", group.name,
                before, group.live());
        return false;
    }
    buffer_ids first;
    if (!buffer_ids_read(group, backend, first)) {
        return false;
    }

    // The same size again: every buffer is found, none is allocated.
    buffer_ids again;
    if (!buffer_group_touch(group, backend, SMALL_BYTES, nullptr, again) ||
        !context_queue_is(backend, home, "after the second")) {
        return false;
    }
    if (group.live() != expected || buffer_ids_kept(group, first, again) != group.per_context) {
        fprintf(stderr, "A second touch did not reuse the context's %s (count=%d, expected %d, kept %zu of %zu)\n",
                group.name, group.live(), expected, buffer_ids_kept(group, first, again), group.per_context);
        return false;
    }

    // A larger size: every buffer is replaced, and each replacement frees the buffer it replaces.
    buffer_ids grown;
    if (!buffer_group_touch(group, backend, LARGE_BYTES, nullptr, grown)) {
        return false;
    }
    if (group.live() != expected || buffer_ids_kept(group, again, grown) != 0) {
        fprintf(stderr, "Growing the context's %s did not replace each one for one (count=%d, expected %d, kept %zu)\n",
                group.name, group.live(), expected, buffer_ids_kept(group, again, grown));
        return false;
    }

    // Another queue, the size unchanged: the whole group moves, although no buffer is too small. A buffer that
    // stayed would be read through a queue it was not allocated on.
    buffer_ids moved;
    if (!buffer_group_touch(group, backend, LARGE_BYTES, &other, moved)) {
        return false;
    }
    if (group.live() != expected || buffer_ids_kept(group, grown, moved) != 0) {
        fprintf(stderr,
                "A touch on another queue left the context's %s on the queue they came from (count=%d, expected %d, "
                "kept %zu)\n",
                group.name, group.live(), expected, buffer_ids_kept(group, grown, moved));
        return false;
    }

    return true;
}

// Holds a queue: a host task that finishes only when release() lets it, or after HOLD_SECONDS, when it says it gave
// up. A command that names `held` as a dependency runs after it, and so does a barrier submitted to the queue after
// it. The destructor lets it go and waits for the queue, so nothing queued behind it outlives what the caller declared
// before the hold.
struct queue_hold {
    sycl::queue &                      q;
    std::promise<void>                 go;
    std::shared_ptr<std::atomic<bool>> gave_up  = std::make_shared<std::atomic<bool>>(false);
    bool                               released = false;
    sycl::event                        held;

    explicit queue_hold(sycl::queue & queue) : q(queue) {
        std::shared_future<void>           ready = go.get_future().share();
        std::shared_ptr<std::atomic<bool>> flag  = gave_up;
        held                                     = q.submit([&](sycl::handler & h) {
            h.host_task([ready, flag]() {
                if (ready.wait_for(std::chrono::seconds(HOLD_SECONDS)) != std::future_status::ready) {
                    flag->store(true);
                }
            });
        });
    }

    void release() {
        if (!released) {
            released = true;
            go.set_value();
        }
    }

    ~queue_hold() {
        release();
        q.wait();
    }
};

// How many of the test's handle copies share their owner with something else: a slot, or the retention store.
static size_t owners_held_elsewhere(const ggml_sycl::mem_handle * held, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        count += held[i].owner_use_count() > 1 ? 1 : 0;
    }
    return count;
}

// Replaces every operand-staging slot while a copy out of each one is queued on `home` behind a hold, and checks that
// the old allocations outlive the replacement until the queue has run, and no longer. `bytes` and `to` are the
// replacement: a larger size on `home` (`to` null), or the same size on another queue. The slots must be on `home`.
// `expected` is the group's live count while the context holds its five slots.
static bool operand_stage_check_retained(ggml_backend_t backend,
                                         int            device,
                                         int            expected,
                                         sycl::queue &  home,
                                         size_t         bytes,
                                         sycl::queue *  to,
                                         const char *   what) {
    const buffer_group & group = BUFFER_GROUPS[0];
    buffer_ids           before;
    if (!buffer_ids_read(group, backend, before)) {
        return false;
    }
    ggml_sycl::mem_handle held[MAX_PER_CONTEXT];
    if (ggml_sycl_test_fattn_operand_stage_owners(backend, held, MAX_PER_CONTEXT) != group.per_context) {
        fprintf(stderr, "Could not copy the handles of the context's %s (%s)\n", group.name, what);
        return false;
    }
    // Where the queued copies land. Declared before the hold, whose destructor waits for them.
    std::vector<uint8_t>               landed(SMALL_BYTES * group.per_context);
    std::shared_ptr<std::atomic<bool>> gave_up;
    {
        queue_hold hold(home);
        gave_up = hold.gave_up;
        for (size_t i = 0; i < group.per_context; ++i) {
            const auto old = held[i].resolve(device);
            if (!old.ptr) {
                fprintf(stderr, "Slot %zu of the context's %s does not resolve (%s)\n", i, group.name, what);
                return false;
            }
            home.memcpy(landed.data() + i * SMALL_BYTES, old.ptr, SMALL_BYTES, hold.held);
        }

        buffer_ids after;
        if (!buffer_group_touch(group, backend, bytes, to, after)) {
            return false;
        }
        const size_t kept       = buffer_ids_kept(group, before, after);
        const int    live       = group.live();
        // Read while the copies are still queued: nothing the replacement released may be read by them.
        const size_t still_held = owners_held_elsewhere(held, group.per_context);
        hold.release();
        if (kept != 0 || live != expected) {
            fprintf(stderr,
                    "The touch did not replace each of the context's %s one for one (%s: kept %zu, count=%d, "
                    "expected %d)\n",
                    group.name, what, kept, live, expected);
            return false;
        }
        if (still_held != group.per_context) {
            fprintf(stderr, "%zu of %zu old %s were released while a copy out of them was still queued (%s)\n",
                    group.per_context - still_held, group.per_context, group.name, what);
            return false;
        }
    }
    if (gave_up->load()) {
        fprintf(stderr, "The replacement waited for the queue it was replacing on: the hold gave up after %d s (%s)\n",
                HOLD_SECONDS, what);
        return false;
    }
    // The queue has run the copies and whatever the replacement queued behind them. The retention store lets the old
    // allocations go once it has seen that; nothing but the test's copies may hold them after it drains.
    if (!ggml_sycl::drain_retained_handles(true)) {
        fprintf(stderr, "The retention store did not drain (%s)\n", what);
        return false;
    }
    const size_t leaked = owners_held_elsewhere(held, group.per_context);
    if (leaked != 0) {
        fprintf(stderr, "%zu of %zu old %s are still held after the queue ran and the store drained (%s)\n", leaked,
                group.per_context, group.name, what);
        return false;
    }
    printf("PASS: %s: the old %s stayed held while copies out of them were queued, and were let go after\n", what,
           group.name);
    return true;
}

// A host-pinned allocation from the unified cache, where an operand that is not device USM lives. The staging copy
// finds its source's extent in the runtime allocation registry, which holds such an allocation and no plain host
// buffer. An invalid handle when the allocation fails.
static ggml_sycl::mem_handle host_pinned_source(sycl::queue & q, int device, size_t bytes) {
    ggml_sycl::alloc_request req{};
    req.queue                                    = &q;
    req.device                                   = device;
    req.size                                     = bytes;
    req.intent.role                              = ggml_sycl::alloc_role::EXPERT_STAGING;
    req.intent.category                          = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                         = "test_fattn_operand_source";
    req.intent.constraints.must_host_pinned      = true;
    req.intent.constraints.use_pinned_pool       = true;
    req.intent.constraints.require_host_usm_base = true;
    ggml_sycl::allocation_result allocation      = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return {};
    }
    return ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
}

// This thread's recording state, as a recorder sets it: the flag, the sink the recorded commands' handles go to, and,
// when `graph` is given, `queue` recording into it. Without a graph the queue does not record, and what is submitted
// to it runs at once. The destructor ends all of it, on every exit.
struct recording_scope {
    sycl_ex::command_graph<sycl_ex::graph_state::modifiable> * graph;
    sycl::queue &                                              queue;

    recording_scope(std::vector<ggml_sycl::mem_handle> &                       sink,
                    sycl_ex::command_graph<sycl_ex::graph_state::modifiable> * recorder,
                    sycl::queue &                                              q) :
        graph(recorder),
        queue(q) {
        if (graph) {
            graph->begin_recording(queue);
        }
        g_ggml_sycl_graph_recording = true;
        ggml_sycl::set_graph_retained_handle_sink(&sink);
    }

    ~recording_scope() {
        ggml_sycl::set_graph_retained_handle_sink(nullptr);
        g_ggml_sycl_graph_recording = false;
        if (graph) {
            try {
                graph->end_recording(queue);
            } catch (const sycl::exception & error) {
                fprintf(stderr, "Could not end the recording: %s\n", error.what());
            }
        }
    }
};

// Replaces every operand-staging slot while this thread records a command graph that staged into the sinks slot. A
// barrier there would be a node of that graph, whose event could not be waited.
//   - `record_queue`: the queue the slots are on records into the graph, as it does for a recorder. The replaced
//     allocations go to the recording's sink, which holds them for the graph's life, and go when the sink is cleared,
//     as a dropped graph clears it.
//   - otherwise only this thread records: a barrier on the slots' queue would run at once, but this thread's handles
//     go to the sink. The replaced allocations stay with the context until a reserve that does not record hands them
//     on, and the store lets them go once the queue has run; the sink holds only the slot its staging copy wrote.
// The slots must be on `home`, larger than SMALL_BYTES.
static bool operand_stage_check_recording(ggml_backend_t backend,
                                          int            device,
                                          int            expected,
                                          sycl::queue &  home,
                                          size_t         bytes,
                                          bool           record_queue) {
    const char *         what  = record_queue ? "recording the slots' queue" : "recording another queue";
    const buffer_group & group = BUFFER_GROUPS[0];
    buffer_ids           before;
    if (!buffer_ids_read(group, backend, before)) {
        return false;
    }
    ggml_sycl::mem_handle held[MAX_PER_CONTEXT];
    if (ggml_sycl_test_fattn_operand_stage_owners(backend, held, MAX_PER_CONTEXT) != group.per_context) {
        fprintf(stderr, "Could not copy the handles of the context's %s (%s)\n", group.name, what);
        return false;
    }
    const ggml_sycl::mem_handle source = host_pinned_source(home, device, SMALL_BYTES);
    const auto                  pinned = source.resolve();
    if (!pinned.ptr || pinned.on_device) {
        fprintf(stderr, "Could not allocate %zu bytes of host-pinned memory to stage from (%s)\n", SMALL_BYTES, what);
        return false;
    }
    std::memset(pinned.ptr, 0x5a, SMALL_BYTES);

    // Declared before the graph and the scope, so it outlives both.
    std::vector<ggml_sycl::mem_handle>                                        sink;
    std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::modifiable>> graph;
    if (record_queue) {
        graph = std::make_unique<sycl_ex::command_graph<sycl_ex::graph_state::modifiable>>(home.get_context(),
                                                                                           home.get_device());
    }
    size_t still_held = 0;
    size_t kept       = 0;
    int    live       = 0;
    {
        recording_scope recording(sink, graph.get(), home);
        const void *    out    = nullptr;
        const char *    reason = nullptr;
        if (ggml_sycl_test_fattn_operand_stage_copy(backend, pinned.ptr, SMALL_BYTES, &out, &reason) != 1 ||
            out != held[0].resolve(device).ptr) {
            fprintf(stderr, "Staging into the sinks slot it fits did not return that slot (%s)\n", what);
            return false;
        }
        buffer_ids after;
        if (!buffer_group_touch(group, backend, bytes, nullptr, after)) {
            return false;
        }
        kept       = buffer_ids_kept(group, before, after);
        live       = group.live();
        still_held = owners_held_elsewhere(held, group.per_context);
    }
    if (kept != 0 || live != expected) {
        fprintf(stderr,
                "The touch did not replace each of the context's %s one for one (%s: kept %zu, count=%d, "
                "expected %d)\n",
                group.name, what, kept, live, expected);
        return false;
    }
    if (still_held != group.per_context) {
        fprintf(stderr, "%zu of %zu replaced %s were released while this thread recorded (%s)\n",
                group.per_context - still_held, group.per_context, group.name, what);
        return false;
    }

    // Not recording: a reserve that needs no allocation hands on what the stage still keeps, and the store lets it go
    // once the queue has run.
    buffer_ids settled;
    if (!buffer_group_touch(group, backend, bytes, nullptr, settled)) {
        return false;
    }
    home.wait();
    if (!ggml_sycl::drain_retained_handles(true)) {
        fprintf(stderr, "The retention store did not drain (%s)\n", what);
        return false;
    }
    // What the recording's sink must hold now: every replaced slot when the queue recorded, else the slot the
    // recording's staging copy wrote.
    const size_t in_sink = record_queue ? group.per_context : 1;
    if (owners_held_elsewhere(held, in_sink) != in_sink) {
        fprintf(stderr, "The recording's sink does not hold %s (%s)\n",
                record_queue ? "every replaced slot" : "the sinks slot its staging copy wrote", what);
        return false;
    }
    if (owners_held_elsewhere(held + in_sink, group.per_context - in_sink) != 0) {
        fprintf(stderr,
                "A replaced %s the recording never wrote is still held after a reserve that does not record "
                "and a drained store (%s)\n",
                group.name, what);
        return false;
    }
    sink.clear();
    if (owners_held_elsewhere(held, group.per_context) != 0) {
        fprintf(stderr, "A replaced %s is still held after the recording's sink was cleared (%s)\n", group.name, what);
        return false;
    }
    if (record_queue) {
        printf(
            "PASS: %s: the replaced %s went to the recording's sink, held for the graph's life, and were let go "
            "when it was cleared\n",
            what, group.name);
    } else {
        printf(
            "PASS: %s: the replaced %s stayed with the context until a reserve that does not record, and the "
            "recording's sink held the slot its staging copy wrote\n",
            what, group.name);
    }
    return true;
}

// A staging allocation that fails must refuse by name and hand back no host memory, and must leave the slots as they
// were. The same request without the forced failure is the positive control: it returns a device copy of the bytes.
// The slots must be on the context's queue `home`.
static bool operand_stage_check_refusal(ggml_backend_t backend, int device, int expected, sycl::queue & home) {
    const buffer_group & group = BUFFER_GROUPS[0];
    buffer_ids           before;
    if (!buffer_ids_read(group, backend, before)) {
        return false;
    }
    // Larger than any slot holds (the recording cases left them at 8 * LARGE_BYTES), so the request must allocate, and
    // the forced failure is consumed by it.
    const size_t                bytes  = 16 * LARGE_BYTES;
    const ggml_sycl::mem_handle source = host_pinned_source(home, device, bytes);
    const auto                  pinned = source.resolve();
    if (!pinned.ptr || pinned.on_device) {
        fprintf(stderr, "Could not allocate %zu bytes of host-pinned memory to stage from\n", bytes);
        return false;
    }
    uint8_t * host = static_cast<uint8_t *>(pinned.ptr);
    for (size_t i = 0; i < bytes; ++i) {
        host[i] = static_cast<uint8_t>(i * 7 + 3);
    }

    const void * out    = nullptr;
    const char * reason = nullptr;
    ggml_sycl_test_fattn_operand_stage_fail_next_alloc(true);
    const int refused = ggml_sycl_test_fattn_operand_stage_copy(backend, host, bytes, &out, &reason);
    ggml_sycl_test_fattn_operand_stage_fail_next_alloc(false);
    if (refused == 1 && out == host) {
        fprintf(stderr, "A failed staging allocation handed back the host memory it was asked to stage\n");
        return false;
    }
    if (refused != -1) {
        fprintf(stderr, "A failed staging allocation did not refuse (result %d, pointer %p)\n", refused, out);
        return false;
    }
    if (!reason || !strstr(reason, "operand staging")) {
        fprintf(stderr, "The refusal does not name operand staging: %s\n", reason ? reason : "(null)");
        return false;
    }
    buffer_ids after;
    if (!buffer_ids_read(group, backend, after)) {
        return false;
    }
    if (buffer_ids_kept(group, before, after) != group.per_context || group.live() != expected) {
        fprintf(stderr, "A refused staging changed the context's %s (kept %zu of %zu, count=%d, expected %d)\n",
                group.name, buffer_ids_kept(group, before, after), group.per_context, group.live(), expected);
        return false;
    }
    printf("PASS: a failed staging allocation refused by name (%s) and handed back no host memory\n", reason);

    // The positive control: the same request stages.
    const int staged = ggml_sycl_test_fattn_operand_stage_copy(backend, host, bytes, &out, &reason);
    if (staged != 1 || !out || out == host) {
        fprintf(stderr, "Staging without the forced failure did not return a staged pointer (result %d, pointer %p)\n",
                staged, out);
        return false;
    }
    if (sycl::get_pointer_type(out, home.get_context()) != sycl::usm::alloc::device) {
        fprintf(stderr, "Staging returned a pointer that is not device USM\n");
        return false;
    }
    // The staging copy was submitted on `home`; the read-back must come after it whatever the queue's order.
    home.wait();
    std::vector<uint8_t> back(bytes);
    home.memcpy(back.data(), out, bytes).wait();
    if (std::memcmp(back.data(), host, bytes) != 0) {
        fprintf(stderr, "The staged copy does not hold the bytes it was asked to stage\n");
        return false;
    }
    printf("PASS: without the forced failure the same request returned a device copy of the bytes\n");
    return true;
}

int main(int, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:0");

    if (ggml_backend_sycl_get_device_count() <= 0) {
        fprintf(stderr, "SKIP: no usable SYCL GPU\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    const int      device  = 0;
    ggml_backend_t backend = ggml_backend_sycl_init(device);
    if (!backend) {
        fprintf(stderr, "ggml_backend_sycl_init(%d) returned null\n", device);
        return 1;
    }

    // The context allocates on the queue of its device's unified cache, and answers the device's default queue until
    // that cache exists. A loaded model has created the cache before any op runs. This test loads none, so it creates
    // the cache here: otherwise the first touch would create it, and the context would be on another queue for the
    // second touch.
    if (!ggml_sycl::get_unified_cache_for_device(device)) {
        fprintf(stderr, "Could not create the unified cache of device %d\n", device);
        ggml_backend_free(backend);
        return 1;
    }

    sycl::queue * home = ggml_sycl_test_fattn_context_stream(backend);
    if (!home) {
        fprintf(stderr, "The backend context has no queue\n");
        ggml_backend_free(backend);
        return 1;
    }
    // A second queue on the SYCL context and device of `home`, the cache's queue: the last check is a change of
    // queue on one device. It is declared here so that it outlives the backend: the buffers that check leaves on it
    // are released by ggml_backend_free().
    sycl::queue other(home->get_context(), home->get_device());

    int before[N_BUFFER_GROUPS];
    for (size_t g = 0; g < N_BUFFER_GROUPS; ++g) {
        before[g] = BUFFER_GROUPS[g].live();
    }

    for (size_t g = 0; g < N_BUFFER_GROUPS; ++g) {
        if (!buffer_group_check(BUFFER_GROUPS[g], backend, before[g], home, other)) {
            ggml_backend_free(backend);
            return 1;
        }
    }

    // The operand-staging slots' replacement and refusal. The group checks left the slots on `other`: a touch on the
    // context's own queue brings them back to `home` first, and another after the queue-change case. Each case runs
    // whether or not the one before it passed, and says FAIL when it fails.
    const buffer_group & stage    = BUFFER_GROUPS[0];
    const int            expected = before[0] + static_cast<int>(stage.per_context);
    buffer_ids           settled;
    int                  failed = 0;
    if (!buffer_group_touch(stage, backend, LARGE_BYTES, nullptr, settled)) {
        ggml_backend_free(backend);
        return 1;
    }
    if (!operand_stage_check_retained(backend, device, expected, *home, 2 * LARGE_BYTES, nullptr, "grow")) {
        fprintf(stderr, "FAIL: grow: an old operand-staging slot was not held until the queue ran\n");
        ++failed;
    }
    if (!operand_stage_check_retained(backend, device, expected, *home, 2 * LARGE_BYTES, &other, "queue change")) {
        fprintf(stderr, "FAIL: queue change: an old operand-staging slot was not held until the queue ran\n");
        ++failed;
    }
    if (!buffer_group_touch(stage, backend, 2 * LARGE_BYTES, nullptr, settled)) {
        ggml_backend_free(backend);
        return 1;
    }
    if (!operand_stage_check_recording(backend, device, expected, *home, 4 * LARGE_BYTES, false)) {
        fprintf(stderr,
                "FAIL: recording another queue: a replaced operand-staging slot was released while this "
                "thread recorded, or held after\n");
        ++failed;
    }
    if (!operand_stage_check_recording(backend, device, expected, *home, 8 * LARGE_BYTES, true)) {
        fprintf(stderr,
                "FAIL: recording the slots' queue: a replaced operand-staging slot was not held for the "
                "recording's life\n");
        ++failed;
    }
    if (!operand_stage_check_refusal(backend, device, expected, *home)) {
        fprintf(stderr, "FAIL: refusal: a failed staging allocation did not refuse by name with the slots unchanged\n");
        ++failed;
    }
    if (failed != 0) {
        ggml_backend_free(backend);
        return 1;
    }

    // The context's end is their end: this thread does not exit, and nothing else releases them.
    ggml_backend_free(backend);

    for (size_t g = 0; g < N_BUFFER_GROUPS; ++g) {
        const int after_free = BUFFER_GROUPS[g].live();
        if (after_free != before[g]) {
            fprintf(stderr, "Freeing the backend left %s allocated (before=%d after=%d)\n", BUFFER_GROUPS[g].name,
                    before[g], after_free);
            return 1;
        }
    }

    printf("Context-owned operand-staging slots released with the backend\n");
    return 0;
}

#endif

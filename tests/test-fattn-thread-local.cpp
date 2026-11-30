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
//     submitted before the replacement may still read it: the test fills each old slot with a byte of its own, keeps
//     the queue busy with a device kernel (busy_gate), queues a copy out of each old slot behind it, replaces the
//     slots, gives the retention store's worker BUSY_SETTLE_MS to release what it may, and reads the use count of each
//     old allocation's owner through a copy of its handle. Something besides the test's copy must still hold it. The
//     copies land in host-pinned memory: read after the probe, it shows that no copy had run yet, so the probe means
//     something, and a replacement that waited for the queue fails there; read once the queue has run, it shows that
//     every copy ran. Then the retention store must have let the old slots go.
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
#include "sycl-spin-kernel.hpp"
#include "test-skip.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// This thread's command-graph recording flag and the queue it records into (ggml-sycl.cpp). The recording cases set
// them as a recorder does.
extern thread_local bool          g_ggml_sycl_graph_recording;
extern thread_local sycl::queue * g_recording_queue_ptr;

namespace sycl_ex = sycl::ext::oneapi::experimental;

static const size_t MAX_PER_CONTEXT = 5;
static const size_t SMALL_BYTES     = 64 * sizeof(float);
static const size_t LARGE_BYTES     = 16 * SMALL_BYTES;

// The busy gate's size (busy_gate_calibrate()): a run of about BUSY_TARGET_MS, far longer than a replacement, the
// BUSY_SETTLE_MS the retention store's worker is given after it, and the probe take. It is found by doubling from
// BUSY_CAL_ITERS iterations until a run takes BUSY_CAL_MIN_MS, long enough that the run's fixed cost (the submission
// and the wake from the wait, several ms on a loaded host) is a small part of it, and that cost, measured on a
// one-iteration run, is taken off before scaling. It is never more than BUSY_MAX_ITERS. Bounded work: an unbounded
// kernel risks the driver's hang detector.
static const double    BUSY_TARGET_MS  = 500.0;
static const double    BUSY_SETTLE_MS  = 100.0;
static const double    BUSY_CAL_MIN_MS = 50.0;
static const long long BUSY_CAL_ITERS  = 1LL << 12;
static const long long BUSY_MAX_ITERS  = 1LL << 34;

// What the retention cases' landing memory holds before a copy writes it. Old slot `i` holds slot_byte(i), never this.
static const uint8_t LANDED_UNWRITTEN = 0x00;

static uint8_t slot_byte(size_t i) {
    return static_cast<uint8_t>(0xa0 + i);
}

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

// A host-pinned allocation from the unified cache, where an operand that is not device USM lives. The staging copy
// finds its source's extent in the runtime allocation registry, which holds such an allocation and no plain host
// buffer. The retention cases land their copies in one too. An invalid handle when the allocation fails.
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

// A device allocation from the unified cache, for the busy gate's cell. An invalid handle when the allocation fails.
static ggml_sycl::mem_handle device_scratch(sycl::queue & q, int device, size_t bytes) {
    ggml_sycl::alloc_request req{};
    req.queue                               = &q;
    req.device                              = device;
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::STAGING;
    req.intent.category                     = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                    = "test_fattn_busy_gate";
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;
    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return {};
    }
    return ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
}

// The gate the retention cases queue their copies behind: one work item spinning on a device cell
// (submit_spin_kernel()) for `iters` iterations, which keep its queue busy for about `ms`. It is device work, not a
// host task that the test lets go. A command behind a host task makes the SYCL runtime spin, with its command-graph
// lock held, while another thread waits for that command, as the retention store's worker waits for a replaced slot's
// barrier; every submission of the test's thread then stalls until the host task ends, which only the test's thread
// can make it do.
struct busy_gate {
    ggml_sycl::mem_handle cell;
    int *                 ptr   = nullptr;
    long long             iters = 0;
    double                ms    = 0.0;
};

// How long one run of the gate's kernel with `iters` iterations takes on `q`, waited for.
static double busy_gate_run_ms(sycl::queue & q, int * cell, long long iters) {
    const auto start = std::chrono::steady_clock::now();
    submit_spin_kernel(q, cell, iters).wait();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Sizes the gate for `q`. The first run pays for the kernel's compilation, and a second one-iteration run measures the
// fixed cost of a run; then the iterations double until a run takes BUSY_CAL_MIN_MS, and scale to BUSY_TARGET_MS on
// that run's time less the fixed cost (all of it when the difference is under 1 ms). False, with its own message, when
// the cell cannot be allocated or no size up to BUSY_MAX_ITERS takes that long.
static bool busy_gate_calibrate(sycl::queue & q, int device, busy_gate & gate) {
    gate.cell       = device_scratch(q, device, sizeof(int));
    const auto cell = gate.cell.resolve(device);
    if (!cell.ptr || !cell.on_device) {
        fprintf(stderr, "Could not allocate the busy gate's device cell\n");
        return false;
    }
    gate.ptr = static_cast<int *>(cell.ptr);
    q.memset(gate.ptr, 0, sizeof(int)).wait();
    busy_gate_run_ms(q, gate.ptr, 1);
    const double floor_ms = busy_gate_run_ms(q, gate.ptr, 1);
    long long    iters    = BUSY_CAL_ITERS;
    double       ms       = busy_gate_run_ms(q, gate.ptr, iters);
    while (ms < BUSY_CAL_MIN_MS && iters <= BUSY_MAX_ITERS / 2) {
        iters *= 2;
        ms = busy_gate_run_ms(q, gate.ptr, iters);
    }
    if (ms < BUSY_CAL_MIN_MS) {
        fprintf(stderr, "The busy gate's kernel took %.3f ms at %lld iterations, short of %.1f ms\n", ms, iters,
                BUSY_CAL_MIN_MS);
        return false;
    }
    const double net    = ms - floor_ms > 1.0 ? ms - floor_ms : ms;
    const double scaled = static_cast<double>(iters) * (BUSY_TARGET_MS / net);
    const double most   = static_cast<double>(BUSY_MAX_ITERS);
    gate.iters          = scaled < most ? static_cast<long long>(scaled) : BUSY_MAX_ITERS;
    gate.ms             = net * static_cast<double>(gate.iters) / static_cast<double>(iters);
    return true;
}

// Waits for a queue when it goes out of scope, on every exit: commands queued there that write into memory declared
// before it finish before that memory is released.
struct queue_wait_at_exit {
    sycl::queue & q;

    ~queue_wait_at_exit() {
        try {
            q.wait();
        } catch (const sycl::exception & error) {
            fprintf(stderr, "Could not wait for the queue: %s\n", error.what());
        }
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

// How many of the `n` copies into `landed` have written anything yet. Copy `i` writes SMALL_BYTES at i * SMALL_BYTES.
static size_t landed_copies_started(const volatile uint8_t * landed, size_t n) {
    size_t started = 0;
    for (size_t i = 0; i < n; ++i) {
        bool written = false;
        for (size_t b = 0; b < SMALL_BYTES && !written; ++b) {
            written = landed[i * SMALL_BYTES + b] != LANDED_UNWRITTEN;
        }
        started += written ? 1 : 0;
    }
    return started;
}

// How many of the `n` copies into `landed` wrote exactly the byte their old slot was filled with.
static size_t landed_copies_whole(const volatile uint8_t * landed, size_t n) {
    size_t whole = 0;
    for (size_t i = 0; i < n; ++i) {
        bool same = true;
        for (size_t b = 0; b < SMALL_BYTES && same; ++b) {
            same = landed[i * SMALL_BYTES + b] == slot_byte(i);
        }
        whole += same ? 1 : 0;
    }
    return whole;
}

// Replaces every operand-staging slot while a copy out of each one is queued on `home` behind the busy gate, and checks
// that the old allocations outlive the replacement until the copies have run, and no longer. Each old slot is filled
// with slot_byte(i) first, and each copy lands in host-pinned memory filled with LANDED_UNWRITTEN. Read after the
// probe, that memory shows that no copy had run when the probe read the slots: otherwise the probe proves nothing, and
// the message says whether the replacement waited for the queue. Read once the queue has run, it shows that every copy
// ran. `bytes` and `to` are the replacement: a larger size on `home` (`to` null), or the same size on another queue.
// The slots must be on `home`, at least SMALL_BYTES. `expected` is the group's live count while the context holds its
// five slots.
static bool operand_stage_check_retained(ggml_backend_t    backend,
                                         int               device,
                                         int               expected,
                                         sycl::queue &     home,
                                         const busy_gate & gate,
                                         size_t            bytes,
                                         sycl::queue *     to,
                                         const char *      what) {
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
    void * old[MAX_PER_CONTEXT] = {};
    for (size_t i = 0; i < group.per_context; ++i) {
        old[i] = held[i].resolve(device).ptr;
        if (!old[i]) {
            fprintf(stderr, "Slot %zu of the context's %s does not resolve (%s)\n", i, group.name, what);
            return false;
        }
    }
    const size_t                landed_bytes = SMALL_BYTES * group.per_context;
    const ggml_sycl::mem_handle landed_owner = host_pinned_source(home, device, landed_bytes);
    const auto                  landed_view  = landed_owner.resolve();
    if (!landed_view.ptr || landed_view.on_device) {
        fprintf(stderr, "Could not allocate %zu bytes of host-pinned memory to copy into (%s)\n", landed_bytes, what);
        return false;
    }
    uint8_t * const          landed_ptr = static_cast<uint8_t *>(landed_view.ptr);
    const volatile uint8_t * landed     = landed_ptr;
    std::memset(landed_ptr, LANDED_UNWRITTEN, landed_bytes);
    for (size_t i = 0; i < group.per_context; ++i) {
        home.memset(old[i], slot_byte(i), SMALL_BYTES);
    }
    home.wait();

    size_t kept          = 0;
    int    live          = 0;
    size_t still_held    = 0;
    size_t landed_before = 0;
    double touch_ms      = 0.0;
    {
        // Every exit from here waits for the queue first: the copies write into `landed_owner`.
        queue_wait_at_exit drain{ home };
        const sycl::event  busy = submit_spin_kernel(home, gate.ptr, gate.iters);
        for (size_t i = 0; i < group.per_context; ++i) {
            home.memcpy(landed_ptr + i * SMALL_BYTES, old[i], SMALL_BYTES, busy);
        }

        const auto touch_start = std::chrono::steady_clock::now();
        buffer_ids after;
        if (!buffer_group_touch(group, backend, bytes, to, after)) {
            return false;
        }
        touch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - touch_start).count();
        kept     = buffer_ids_kept(group, before, after);
        live     = group.live();
        // The retention store's worker gets BUSY_SETTLE_MS to release what it already may: an old slot handed on with
        // an event that does not cover the copies goes now, while the gate still holds them.
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(BUSY_SETTLE_MS));
        // Read while the copies are still queued: nothing the replacement released may be read by them.
        still_held    = owners_held_elsewhere(held, group.per_context);
        // Read after the probe: a copy that has written nothing yet had not finished reading its slot at the probe.
        landed_before = landed_copies_started(landed, group.per_context);
    }
    if (kept != 0 || live != expected) {
        fprintf(stderr,
                "The touch did not replace each of the context's %s one for one (%s: kept %zu, count=%d, "
                "expected %d)\n",
                group.name, what, kept, live, expected);
        return false;
    }
    if (landed_before != 0) {
        fprintf(stderr,
                "%zu of %zu copies out of the old %s had run before the probe read them, so it proves nothing (%s): "
                "the touch took %.1f ms behind a gate of about %.1f ms, so %s\n",
                landed_before, group.per_context, group.name, what, touch_ms, gate.ms,
                touch_ms >= gate.ms / 2 ? "the replacement waited for the queue" : "the gate was too short");
        return false;
    }
    if (still_held != group.per_context) {
        fprintf(stderr, "%zu of %zu old %s were released while a copy out of them was still queued (%s)\n",
                group.per_context - still_held, group.per_context, group.name, what);
        return false;
    }
    const size_t whole = landed_copies_whole(landed, group.per_context);
    if (whole != group.per_context) {
        fprintf(stderr, "%zu of %zu copies out of the old %s did not land their slot's bytes once the queue ran (%s)\n",
                group.per_context - whole, group.per_context, group.name, what);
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

// This thread's recording state, as a recorder sets it: the flag, the sink the recorded commands' handles go to, and,
// when `graph` is given, `queue` recording into it and named as the queue this thread records. Without a graph the
// queue does not record, what is submitted to it runs at once, and this thread names no queue: it records one that
// is not `queue`. The destructor ends all of it, on every exit.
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
        g_recording_queue_ptr       = graph ? &queue : nullptr;
        ggml_sycl::set_graph_retained_handle_sink(&sink);
    }

    ~recording_scope() {
        ggml_sycl::set_graph_retained_handle_sink(nullptr);
        g_recording_queue_ptr       = nullptr;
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
    {
        busy_gate gate;
        if (!busy_gate_calibrate(*home, device, gate)) {
            fprintf(stderr, "FAIL: grow and queue change: no busy gate to queue the copies behind\n");
            failed += 2;
        } else {
            if (!operand_stage_check_retained(backend, device, expected, *home, gate, 2 * LARGE_BYTES, nullptr,
                                              "grow")) {
                fprintf(stderr, "FAIL: grow: an old operand-staging slot was not held until the queue ran\n");
                ++failed;
            }
            if (!operand_stage_check_retained(backend, device, expected, *home, gate, 2 * LARGE_BYTES, &other,
                                              "queue change")) {
                fprintf(stderr, "FAIL: queue change: an old operand-staging slot was not held until the queue ran\n");
                ++failed;
            }
        }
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

// Smart handle implementation for SYCL unified memory manager.
// See mem-handle.hpp for design and docs/smart-handle-design.md for architecture.

#include "mem-handle.hpp"

#include <chrono>

#include "common.hpp"
#include "moe-graph-retention.hpp"
#include "pinned-pool.hpp"    // pinned_chunk_pool chunk-lease API (dyhdl)
#include "unified-cache.hpp"  // get_unified_cache_for_device, unified_cache

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <dlfcn.h>  // llama.cpp-dkw0: dladdr() for caller-site diagnostics
#include <exception>
#include <iterator>
#include <mutex>
#include <new>
#include <string>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ggml_sycl {

// === Global generation counter ===
// File-scoped static — same pattern as g_graph_compute_active in unified-cache.cpp.
// Relaxed ordering: bumps happen under rw_mutex_; resolve_slow acquires the lock
// and sees the consistent cache state regardless of generation ordering.
static std::atomic<uint64_t> g_cache_generation{ 0 };

uint64_t cache_generation() {
    return g_cache_generation.load(std::memory_order_relaxed);
}

void cache_generation_bump() {
    g_cache_generation.fetch_add(1, std::memory_order_relaxed);
}

namespace {

bool valid_cache_device_id(int device) {
    return device >= 0 && device < GGML_SYCL_MAX_DEVICES;
}

struct retained_handle_record {
    std::vector<mem_handle>                        handles;
    sycl::event                                    event;
    // handles[i].owner_control_id(), read when the record is published, so a
    // reap matches under the store mutex without asking any handle.
    std::vector<uint64_t>                          ids;
    // The futures of every CPU expert job a device command may still wait on, from
    // every live ring when the record is published (cpu_job_signal_gates_outstanding,
    // llama.cpp-42zj). The drain worker sleeps on them before its driver wait on the
    // event, because a host wait on an event behind a job that has not started can
    // keep the job from starting. A record behind none of those jobs sleeps on them
    // too, by design: its handles are released later, never earlier, so lifetime
    // stays safe and only memory is held a little longer.
    std::vector<std::shared_future<void>>          gates;
    std::shared_ptr<const std::vector<mem_handle>> shared_handles;
};

struct retained_handle_state {
    std::mutex                                                  mutex;
    std::condition_variable                                     cv;
    std::deque<retained_handle_record>                          queue;
    std::vector<mem_handle>                                     graph_unwaitable;
    std::vector<uint64_t>                                       graph_unwaitable_ids;  // same indexing as graph_unwaitable
    std::vector<std::shared_ptr<const std::vector<mem_handle>>> graph_unwaitable_shared;
    size_t                                                      active     = 0;
    size_t                                                      publishers = 0;
    // The record the drain worker has popped and not finished with, as the
    // reap sees it: its owner-control identities and a copy of its event,
    // published at the pop. in_hand_valid clears in the critical section that
    // parks the record's handles in graph_unwaitable, or in the one that
    // decrements `active` after they are dropped -- so once it is clear the
    // handles are either gone or visible in graph_unwaitable. in_hand_seq
    // numbers the pops, so a reaper can tell the same record from the next.
    std::vector<uint64_t>                                       in_hand_ids;
    std::shared_ptr<const std::vector<mem_handle>>              in_hand_shared_handles;
    sycl::event                                                 in_hand_event;
    bool                                                        in_hand_valid = false;
    uint64_t                                                    in_hand_seq   = 0;
};

// The detached drain worker can still be waiting while process shutdown tears down
// static objects.  Keep the synchronization state alive until process exit.
retained_handle_state *                g_retained_handles_state = new retained_handle_state();
std::once_flag                         g_retained_drain_worker_once;
#ifdef GGML_SYCL_RETAINED_PUBLICATION_TESTING
std::atomic<bool> g_fail_next_retained_handle_publication{ false };
#endif
#if defined(GGML_SYCL_PRIVATE_TESTING)
std::atomic<size_t>   g_retained_reap_backstop_incomplete{ 0 };
std::atomic<uint8_t>  g_retained_drain_test_hold{ 0 };
std::atomic<bool>     g_retained_drain_test_parked{ false };
std::atomic<uint64_t> g_retained_drain_test_parks{ 0 };
std::atomic<uint64_t> g_retained_drain_test_releases{ 0 };
std::atomic<uint8_t>  g_retained_drain_test_fail_wait{ 0 };  // retained_drain_test_wait_failure
std::atomic<bool>     g_retained_reap_test_query_throws{ false };
std::atomic<size_t>   g_retained_reap_test_yielding{ 0 };
std::atomic<bool>     g_retained_reap_test_hold{ false };
std::atomic<bool>     g_retained_reap_test_parked{ false };
thread_local int      g_retained_store_lock_depth = 0;

// Held while the hold names `point`, until the hold moves or one
// retained_drain_test_release_once() lets this pause go.
void retained_drain_test_pause_at(uint8_t point) {
    if (g_retained_drain_test_hold.load() != point) {
        return;
    }
    const uint64_t releases = g_retained_drain_test_releases.load();
    g_retained_drain_test_parked.store(true);
    ++g_retained_drain_test_parks;
    while (g_retained_drain_test_hold.load() == point && g_retained_drain_test_releases.load() == releases) {
        std::this_thread::yield();
    }
    g_retained_drain_test_parked.store(false);
}
#endif

// The retained-store mutex, held (canonical memory contract §12.5: last in
// L5). Moving a handle into or out of the store under it takes that handle's
// spinlock; releasing one under it is forbidden -- a final handle is dropped
// only after it is released. Tests check that through
// retained_store_mutex_held().
struct retained_store_lock {
    std::unique_lock<std::mutex> lock;

    explicit retained_store_lock(retained_handle_state & state) : lock(state.mutex) {
#if defined(GGML_SYCL_PRIVATE_TESTING)
        ++g_retained_store_lock_depth;
#endif
    }

    ~retained_store_lock() {
#if defined(GGML_SYCL_PRIVATE_TESTING)
        --g_retained_store_lock_depth;
#endif
    }
};

struct graph_recording_sink_state {
    std::vector<mem_handle> * sink     = nullptr;
    uint64_t                  epoch_id = 0;
    uint64_t                  token    = 0;  // process-unique per attachment; 0 while detached
    mem_handle                scratch;       // graph_recording_scratch_slot()
};

std::atomic<uint64_t>                   g_graph_retention_token_counter{ 0 };
thread_local graph_recording_sink_state g_graph_recording_sink;

// The drain worker's waits for the trace (retained_handle_drain_census): counted once the trace turned the census on,
// taken and zeroed by the thread that prints the trace's waits line (llama.cpp-qwn5).
std::atomic<bool>     g_retained_drain_census_on{ false };
std::atomic<uint64_t> g_retained_drain_census_records{ 0 };
std::atomic<uint64_t> g_retained_drain_census_gates{ 0 };
std::atomic<uint64_t> g_retained_drain_census_gate_sleep_ns{ 0 };
std::atomic<uint64_t> g_retained_drain_census_driver_ns{ 0 };

// Times one record's wait for the census: from the timer to the end of the gate sleep, and from there to the end of
// the event wait. Reads no clock while the census is off; a wait that throws is not counted.
struct retained_drain_wait_timer {
    using clock = std::chrono::steady_clock;

    bool              on      = g_retained_drain_census_on.load(std::memory_order_relaxed);
    clock::time_point t_begin = on ? clock::now() : clock::time_point{};
    clock::time_point t_slept;
    uint64_t          gates = 0;

    void slept(size_t n) {
        if (on) {
            t_slept = clock::now();
            gates   = n;
        }
    }

    void waited() const {
        if (!on) {
            return;
        }
        const clock::time_point t_end = clock::now();
        g_retained_drain_census_records.fetch_add(1, std::memory_order_relaxed);
        g_retained_drain_census_gates.fetch_add(gates, std::memory_order_relaxed);
        g_retained_drain_census_gate_sleep_ns.fetch_add(
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_slept - t_begin).count(),
            std::memory_order_relaxed);
        g_retained_drain_census_driver_ns.fetch_add(
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_slept).count(),
            std::memory_order_relaxed);
    }
};
// Compatibility alias used only inside this translation unit; epoch identity is
// always checked by terminal_retention_ticket before publication.
#define g_graph_retained_handle_sink g_graph_recording_sink.sink

// Whether THIS thread's retained handles belong to a command graph.
//
// Deliberately narrower than ggml_sycl_graph_recording_active() (common.hpp),
// which is true whenever *any* thread is recording -- the depth counter is a
// process-global counter while g_ggml_sycl_graph_recording is thread_local.
// The wide predicate is right for "may I emit a memcpy node?", a conservative
// process-wide constraint. It is the wrong question for "who owns this handle's
// release?", because the sink it selects (g_graph_retained_handle_sink) is
// thread_local: a thread that is not itself recording has no sink, so every
// handle it retains falls through to the process-global graph_unwaitable list.
// That list is one drain_retained_handles() deliberately does not wait on, and
// only a graph invalidation on some other context ever clears it.
//
// Two consequences, both observed in test-thread-safety (llama.cpp-oze0):
//   * transient scratch (get_rows:seq_device in VRAM SCRATCH,
//     get_rows_indices_small_host in host STAGING) stays live for as long as any
//     other context keeps recording, so the next graph boundary's zone reset is
//     correctly refused and graph launch aborts;
//   * release_graph_retained_handles() then drops those handles from whichever
//     context next invalidates its graph, not from the one whose work still
//     depends on them.
//
// A non-recording thread's event is a real, waitable event, so the normal
// event-bound path releases it naturally. If that turns out to be a recorded
// event after all, its wait fails and the drain worker parks it in
// graph_unwaitable anyway -- so this narrowing fails safe.
bool graph_lifetime_retention_active() {
    return g_graph_retained_handle_sink != nullptr || g_ggml_sycl_graph_recording;
}

// Each handle's owner_control_id(), 0 for one without an owner control.
std::vector<uint64_t> owner_control_ids(const std::vector<mem_handle> & handles) {
    std::vector<uint64_t> ids;
    ids.reserve(handles.size());
    for (const mem_handle & handle : handles) {
        ids.push_back(handle.owner_control_id());
    }
    return ids;
}

// A range insert of mem_handles leaves the source handles whole when it throws only because no move can throw.
static_assert(
    std::is_nothrow_move_constructible<mem_handle>::value,
    "the graph-lifetime retention keeps the caller's handles on a throw only if a mem_handle cannot throw on a move");

// Makes room for `extra` more elements and keeps the growth geometric. A reserve to exactly size() + extra on every
// retaining node would reallocate and move the whole vector each time, which is quadratic over the nodes of a graph.
template <typename T> void retained_vector_make_room(std::vector<T> & vec, size_t extra) {
    const size_t needed = vec.size() + extra;
    if (needed > vec.capacity()) {
        vec.reserve(std::max(needed, 2 * vec.capacity()));
    }
}

// Moves every handle into the store's unwaitable list with its owner id, under the store's lock. The two store vectors
// are kept parallel, so both grow before either insert, after which neither insert allocates. On a throw `handles` and
// both vectors are as they were: a second growth that throws has changed only the first vector's capacity.
void retained_park_unwaitable(std::vector<mem_handle> & handles) {
    const std::vector<uint64_t> ids   = owner_control_ids(handles);
    auto &                      state = *g_retained_handles_state;
    retained_store_lock         lock(state);
    retained_vector_make_room(state.graph_unwaitable, handles.size());
    retained_vector_make_room(state.graph_unwaitable_ids, ids.size());
    state.graph_unwaitable.insert(state.graph_unwaitable.end(), std::make_move_iterator(handles.begin()),
                                  std::make_move_iterator(handles.end()));
    state.graph_unwaitable_ids.insert(state.graph_unwaitable_ids.end(), ids.begin(), ids.end());
    handles.clear();
}

void retained_park_unwaitable_shared(std::shared_ptr<const std::vector<mem_handle>> & bundle) {
    if (!bundle || bundle->empty()) {
        bundle.reset();
        return;
    }
    auto &              state = *g_retained_handles_state;
    retained_store_lock lock(state);
    retained_vector_make_room(state.graph_unwaitable_shared, size_t{ 1 });
    state.graph_unwaitable_shared.push_back(std::move(bundle));
}

// Takes every handle out of `handles` on success. On a throw `handles` and every store vector are as they were.
// The sink is one vector: a range insert at its end has no effects when its allocation throws, and it moves the
// handles only after that allocation, so it needs no reserve of its own. Without a sink the handles are parked.
void retain_handles_for_current_graph(std::vector<mem_handle> & handles) {
    if (handles.empty()) {
        return;
    }

    if (g_graph_retained_handle_sink) {
        g_graph_retained_handle_sink->insert(g_graph_retained_handle_sink->end(),
                                             std::make_move_iterator(handles.begin()),
                                             std::make_move_iterator(handles.end()));
        handles.clear();
        return;
    }
    retained_park_unwaitable(handles);
}

void retain_shared_handles_for_current_graph(std::shared_ptr<const std::vector<mem_handle>> & bundle) {
    if (!bundle || bundle->empty()) {
        bundle.reset();
        return;
    }

    if (g_graph_retained_handle_sink) {
        retained_vector_make_room(*g_graph_retained_handle_sink, bundle->size());
        g_graph_retained_handle_sink->insert(g_graph_retained_handle_sink->end(), bundle->begin(), bundle->end());
        bundle.reset();
        return;
    }
    retained_park_unwaitable_shared(bundle);
}

void retained_handle_drain_loop() {
    for (;;) {
        retained_handle_record record;
        {
            auto &              state = *g_retained_handles_state;
            retained_store_lock lock(state);
            state.cv.wait(lock.lock, [&state] { return !state.queue.empty(); });
            record = std::move(state.queue.front());
            state.queue.pop_front();
            ++state.active;
            state.in_hand_ids            = record.ids;
            state.in_hand_shared_handles = record.shared_handles;
            state.in_hand_event          = record.event;
            state.in_hand_valid          = true;
            ++state.in_hand_seq;
        }
#if defined(GGML_SYCL_PRIVATE_TESTING)
        retained_drain_test_pause_at(RETAINED_DRAIN_TEST_POINT_AFTER_POP);
#endif

        sycl::event                                    done_event;
        std::shared_ptr<const std::vector<mem_handle>> done_shared_handles;
        const char *                                   failure = nullptr;
        std::string                                    failure_text;
        try {
            struct event_wait_watchdog_guard {
                event_wait_watchdog_guard() {
                    ggml_sycl_watchdog_start();
                    ggml_sycl_watchdog_heartbeat();
                    ggml_sycl_watchdog_non_graph_begin();
                }

                ~event_wait_watchdog_guard() { ggml_sycl_watchdog_non_graph_end(); }
            } watchdog_guard;

            // Asleep on the jobs first, then in the driver only for the device work after them (llama.cpp-qwn5).
            retained_drain_wait_timer wait_timer;
            for (const std::shared_future<void> & gate : record.gates) {
                if (gate.valid()) {
                    gate.wait();
                }
            }
            wait_timer.slept(record.gates.size());
            record.event.wait_and_throw();
            wait_timer.waited();
#if defined(GGML_SYCL_PRIVATE_TESTING)
            switch (g_retained_drain_test_fail_wait.exchange(RETAINED_DRAIN_TEST_WAIT_OK)) {
                case RETAINED_DRAIN_TEST_WAIT_COMMAND_GRAPH:
                    throw std::runtime_error("event is not waitable: it belongs to a command graph (test)");
                case RETAINED_DRAIN_TEST_WAIT_DEVICE_ERROR:
                    throw std::runtime_error("device lost (test)");
                default:
                    break;
            }
#endif
        } catch (const std::exception & e) {
            failure_text = e.what();
            failure      = failure_text.c_str();
        } catch (...) {
            failure = "unknown exception";
        }
        if (failure) {
            // The wait did not show the record's work complete -- a recorded
            // command graph's event cannot be waited on, nor can a lost
            // device's -- so its handles are kept for graph lifetime, never
            // freed early. What the exception says is not read: the record
            // was retained as event-bound, and a failed wait parks it
            // whatever the reason.
            const size_t failed_count =
                record.ids.size() + (record.shared_handles ? record.shared_handles->size() : 0);
            size_t parked = 0;
            {
                auto &              state = *g_retained_handles_state;
                retained_store_lock lock(state);
                retained_vector_make_room(state.graph_unwaitable, record.handles.size());
                retained_vector_make_room(state.graph_unwaitable_ids, record.ids.size());
                if (record.shared_handles) {
                    retained_vector_make_room(state.graph_unwaitable_shared, size_t{ 1 });
                }
                state.graph_unwaitable.insert(state.graph_unwaitable.end(),
                                              std::make_move_iterator(record.handles.begin()),
                                              std::make_move_iterator(record.handles.end()));
                state.graph_unwaitable_ids.insert(state.graph_unwaitable_ids.end(), record.ids.begin(),
                                                  record.ids.end());
                if (record.shared_handles) {
                    state.graph_unwaitable_shared.push_back(std::move(record.shared_handles));
                }
                record.handles.clear();
                // Parked and no longer in hand, in one critical section: a
                // reaper that sees in_hand_valid clear finds them here.
                state.in_hand_valid = false;
                std::swap(done_event, state.in_hand_event);
                std::swap(done_shared_handles, state.in_hand_shared_handles);
                parked = state.graph_unwaitable.size();
                for (const auto & bundle : state.graph_unwaitable_shared) {
                    if (bundle) {
                        parked += bundle->size();
                    }
                }
            }
            // Logged after unlock: the log callback is arbitrary code, and the
            // store mutex is the last lock in the §12.5 order.
            GGML_LOG_WARN(
                "[MEM-HANDLE] event-bound lease wait failed (%s); its %zu leases are kept for graph lifetime "
                "(%zu parked) rather than freed early\n",
                failure, failed_count, parked);
        }
        record.handles.clear();
        record.shared_handles.reset();
        done_shared_handles.reset();
#if defined(GGML_SYCL_PRIVATE_TESTING)
        retained_drain_test_pause_at(RETAINED_DRAIN_TEST_POINT_AFTER_DROP);
#endif

        {
            auto &              state = *g_retained_handles_state;
            retained_store_lock lock(state);
            --state.active;
            if (state.in_hand_valid) {
                state.in_hand_valid = false;
                std::swap(done_event, state.in_hand_event);
                std::swap(done_shared_handles, state.in_hand_shared_handles);
            }
        }
        g_retained_handles_state->cv.notify_all();
    }
}

void start_retained_handle_drain_worker() {
    std::thread(retained_handle_drain_loop).detach();
}

}  // namespace

namespace {

bool arena_range_contains(const std::vector<std::pair<size_t, size_t>> & ranges,
                          size_t offset, size_t extent) {
    if (extent == 0 || offset > SIZE_MAX - extent) return false;
    for (const auto & range : ranges) {
        if (range.first <= offset && range.second <= SIZE_MAX - range.first &&
            offset - range.first <= range.second && extent <= range.second - (offset - range.first)) {
            return true;
        }
    }
    return false;
}

bool arena_locate_offset(const std::vector<std::pair<void *, size_t>> & chunks,
                         size_t offset, size_t extent, size_t & chunk_index, void *& ptr) {
    size_t logical = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto & chunk = chunks[i];
        if (offset >= logical && offset - logical < chunk.second) {
            const size_t in_chunk = offset - logical;
            if (extent > chunk.second - in_chunk) return false;
            chunk_index = i;
            ptr = static_cast<unsigned char *>(chunk.first) + in_chunk;
            return ptr != nullptr;
        }
        if (chunk.second > SIZE_MAX - logical) return false;
        logical += chunk.second;
    }
    return false;
}

} // namespace

bool arena_authority::register_allocation(int allocation_zone, uint64_t allocation_id,
                                          size_t offset, size_t extent) {
    std::lock_guard<std::mutex> guard(mutex);
    if (!alive || !admission_open || allocation_id == 0 || generation == 0 ||
        !arena_range_contains(allowed_ranges, offset, extent)) return false;
    for (const auto & record : allocations) {
        if (record.allocation_id == allocation_id || record.offset == offset) return false;
    }
    allocations.push_back({ allocation_id, allocation_zone, offset, extent, generation });
    return true;
}

bool arena_authority::unregister_allocation(int allocation_zone, size_t offset) {
    std::lock_guard<std::mutex> guard(mutex);
    const auto it = std::find_if(allocations.begin(), allocations.end(), [&](const allocation_record & record) {
        return record.zone_id == allocation_zone && record.offset == offset;
    });
    if (it == allocations.end()) return false;
    allocations.erase(it);
    return true;
}

bool arena_authority::unregister_allocation_if_unleased(int allocation_zone, uint64_t allocation_id,
                                                         size_t offset) {
    std::lock_guard<std::mutex> guard(mutex);
    const auto it = std::find_if(allocations.begin(), allocations.end(), [&](const allocation_record & record) {
        return record.zone_id == allocation_zone && record.allocation_id == allocation_id && record.offset == offset;
    });
    if (it == allocations.end() || it->lease_count != 0) return false;
    allocations.erase(it);
    return true;
}

arena_authority::admission arena_authority::acquire_allocation(int allocation_zone, uint64_t expected,
                                                               uint64_t expected_id, size_t offset, size_t extent) {
    std::lock_guard<std::mutex> guard(mutex);
    if (!alive || !admission_open || generation != expected) return {};
    const auto it = std::find_if(allocations.begin(), allocations.end(), [&](const allocation_record & record) {
        return record.zone_id == allocation_zone && record.generation == expected && record.offset == offset &&
               record.extent == extent && (expected_id == 0 || record.allocation_id == expected_id);
    });
    if (it == allocations.end()) return {};
    size_t chunk_index = 0;
    void * ptr = nullptr;
    if (!arena_locate_offset(chunks, offset, extent, chunk_index, ptr)) return {};
    if (lease_counts.size() != chunks.size()) lease_counts.resize(chunks.size(), 0);
    if (lease_counts[chunk_index] == UINT32_MAX || it->lease_count == UINT32_MAX) return {};

    auto self = shared_from_this();
    const uint64_t allocation_id = it->allocation_id;
    std::shared_ptr<void> lease(ptr, [self = std::move(self), chunk_index, allocation_id](void *) {
        self->release_lease(chunk_index, allocation_id);
    });
    ++lease_counts[chunk_index];
    ++it->lease_count;
    return { ptr, std::move(lease), *it };
}

void * arena_authority::resolve_allocation(int allocation_zone, uint64_t expected, uint64_t allocation_id,
                                           size_t offset, size_t extent) const {
    std::lock_guard<std::mutex> guard(mutex);
    if (!alive || generation != expected || allocation_id == 0) return nullptr;
    const auto it = std::find_if(allocations.begin(), allocations.end(), [&](const allocation_record & record) {
        return record.zone_id == allocation_zone && record.allocation_id == allocation_id &&
               record.generation == expected && record.offset == offset && record.extent == extent;
    });
    if (it == allocations.end()) return nullptr;
    size_t chunk_index = 0;
    void * ptr = nullptr;
    return arena_locate_offset(chunks, offset, extent, chunk_index, ptr) ? ptr : nullptr;
}

void arena_authority::release_lease(size_t chunk_index, uint64_t allocation_id) {
    std::lock_guard<std::mutex> guard(mutex);
    if (chunk_index >= lease_counts.size() || lease_counts[chunk_index] == 0) return;
    --lease_counts[chunk_index];
    const auto allocation = std::find_if(allocations.begin(), allocations.end(), [&](allocation_record & record) {
        return record.allocation_id == allocation_id;
    });
    if (allocation != allocations.end() && allocation->lease_count != 0) --allocation->lease_count;
    if (std::all_of(lease_counts.begin(), lease_counts.end(), [](uint32_t count) { return count == 0; })) {
        leases_drained.notify_all();
    }
}

void arena_authority::close_and_invalidate(uint64_t next) noexcept {
    std::lock_guard<std::mutex> guard(mutex);
    admission_open = false;
    alive = false;
    generation = next;
}

void arena_authority::reopen(uint64_t restored_generation) noexcept {
    std::lock_guard<std::mutex> guard(mutex);
    generation     = restored_generation;
    alive          = true;
    admission_open = true;
}

bool arena_authority::wait_for_terminal_leases(uint32_t timeout_ms) const {
    std::unique_lock<std::mutex> lock(mutex);
    return leases_drained.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] {
        return std::all_of(lease_counts.begin(), lease_counts.end(), [](uint32_t count) { return count == 0; });
    });
}

void arena_authority::bump_generation(uint64_t next) {
    std::lock_guard<std::mutex> g(mutex);
    admission_open = false;
    alive = false;
    generation = next;
}

bool arena_authority::accepts(uint64_t expected) const {
    std::lock_guard<std::mutex> guard(mutex);
    return alive && admission_open && generation == expected;
}

size_t arena_authority::terminal_lease_count() const {
    std::lock_guard<std::mutex> guard(mutex);
    size_t total = 0;
    for (uint32_t count : lease_counts) total += count;
    return total;
}

static size_t mem_handle_hash_combine(size_t seed, size_t value) {
    return detail::cache_hash_combine(seed, value);
}

static bool mem_handle_cache_identity_equal(const mem_handle & a, const mem_handle & b) {
    if (a.kind() != b.kind() || a.device() != b.device()) {
        return false;
    }

    if (a.is_weight()) {
        return a.stable_identity_equal(b);
    }

    if (a.is_arena() || a.kind() == mem_handle_kind::CHUNK_LEASE) {
        return a.zone_id() == b.zone_id() && a.offset() == b.offset() && a.size() == b.size() &&
               a.generation() == b.generation();
    }

    return false;
}

// === mem_handle factory methods ===

mem_handle mem_handle::from_weight(const unified_cache_key & key, int device) {
    mem_handle h;
    h.kind_   = mem_handle_kind::WEIGHT;
    h.device_ = device;
    h.key_    = key;
    h.gen_            = 0;  // Stale — first resolve() will query the cache
    h.size_           = key.id.nbytes;
    h.backing_extent_ = key.id.nbytes;
    h.cached_         = {};
    return h;
}

// llama.cpp-vtf7f: package a pre-acquired lease into a mem_handle.  The
// caller has already incremented entry->in_use_count via
// unified_cache::acquire_weight_lease — ownership of that increment is
// transferred to the new handle, whose dtor will release exactly once.
mem_handle mem_handle::from_weight_lease_locked(const ggml_sycl_cache_id & key_id,
                                                int                        device,
                                                void *                     ptr,
                                                ggml_layout_mode           layout,
                                                bool                       on_device,
                                                unified_cache_entry *      entry) {
    unified_cache_key key;
    key.type      = cache_entry_type::DENSE_WEIGHT;
    key.id        = key_id;
    key.layer_id  = -1;
    key.expert_id = -1;
    return from_weight_lease_locked(key, device, ptr, layout, on_device, entry);
}

mem_handle mem_handle::from_weight_lease_snapshot(const ggml_sycl_cache_id & key_id,
                                                  int                        device,
                                                  void *                     ptr,
                                                  ggml_layout_mode           layout,
                                                  bool                       on_device,
                                                  unified_cache_entry *      entry,
                                                  std::shared_ptr<void>      storage_owner,
                                                  bool                       has_ready_event,
                                                  const sycl::event &        ready_event) {
    unified_cache_key key{ cache_entry_type::DENSE_WEIGHT, key_id, -1, -1 };
    return from_weight_lease_snapshot(key, device, ptr, layout, on_device, entry, std::move(storage_owner),
                                      has_ready_event, ready_event);
}

mem_handle mem_handle::from_weight_lease_locked(const unified_cache_key & key,
                                                int                       device,
                                                void *                    ptr,
                                                ggml_layout_mode          layout,
                                                bool                      on_device,
                                                unified_cache_entry *     entry) {
    const auto        owner     = entry ? entry->storage_owner : std::shared_ptr<void>{};
    const bool        has_event = entry && entry->has_ready_event;
    const sycl::event event     = has_event ? entry->ready_event : sycl::event{};
    return from_weight_lease_snapshot(key, device, ptr, layout, on_device, entry, owner, has_event, event);
}

mem_handle mem_handle::from_weight_lease_snapshot(const unified_cache_key & key,
                                                  int                       device,
                                                  void *                    ptr,
                                                  ggml_layout_mode          layout,
                                                  bool                      on_device,
                                                  unified_cache_entry *     entry,
                                                  std::shared_ptr<void>     storage_owner,
                                                  bool                      has_ready_event,
                                                  const sycl::event &       ready_event) {
    // llama.cpp-dkw0: second WEIGHT-kind mint choke point -- the lease-snapshot
    // family (from_weight_lease_locked/from_weight_lease_by_id both delegate
    // here), distinct from from_cache_id's fresh-construction path. Catches
    // register_host_weight() and any acquire_weight_lease()-adjacent caller
    // that already holds a resolved (ptr, entry) pair and wraps it -- if THAT
    // wrap ever receives a mismatched key vs (ptr, entry) pair for our two
    // target tensors, this is where it would show.
    static const char * dkw0_lease_snapshot_check_env = std::getenv("GGML_SYCL_DKW0_PTR_CHECK");
    const bool           dkw0_is_target_id = key.id.file_offs == 3065622336ULL || key.id.file_offs == 70888256ULL;
    if (dkw0_is_target_id && dkw0_lease_snapshot_check_env && std::atoi(dkw0_lease_snapshot_check_env) != 0) {
        static std::atomic<int> dkw0_lease_snapshot_count{ 0 };
        if (dkw0_lease_snapshot_count.fetch_add(1, std::memory_order_relaxed) < 32) {
            // llama.cpp-dkw0: caller identification, per lead's request -- two
            // calls fire per weight and only one is accounted for by the
            // matching BIND, so name each call's SITE to find where the
            // second one's returned handle actually goes.
            void *       ret_addr    = __builtin_return_address(0);
            Dl_info      dl_info{};
            const char * caller_name = "?";
            ptrdiff_t    caller_off  = 0;
            if (dladdr(ret_addr, &dl_info) && dl_info.dli_sname) {
                caller_name = dl_info.dli_sname;
                caller_off  = static_cast<const char *>(ret_addr) - static_cast<const char *>(dl_info.dli_saddr);
            }
            fprintf(stderr,
                    "[DKW0-MINT-CHECK] FROM_WEIGHT_LEASE_SNAPSHOT file_offs=%llu key_nbytes=%llu ptr=%p "
                    "entry=%p entry_ptr=%p device=%d on_device=%d caller=%s+0x%tx ret_addr=%p\n",
                    (unsigned long long) key.id.file_offs, (unsigned long long) key.id.nbytes, ptr,
                    (const void *) entry, entry ? entry->device_ptr : nullptr, device, on_device ? 1 : 0,
                    caller_name, caller_off, ret_addr);
        }
    }
    mem_handle h;
    h.kind_   = mem_handle_kind::WEIGHT;
    // A leased entry, not the caller, is authoritative for owning device.
    h.device_ = entry ? entry->owner_device : device;
    h.key_    = key;
    h.gen_    = cache_generation();  // Fresh — no slow-path re-query
    const size_t snapshot_extent = entry ? entry->size : key.id.nbytes;
    h.cached_ = { ptr, snapshot_extent, layout, on_device };
    if (has_ready_event) {
        h.cached_.has_ready_event = true;
        h.cached_.ready_event     = ready_event;
    }
    // A cache entry is the authority for both backing and capability. Refuse
    // attempts to attach its identity to an arbitrary pointer/layout/device
    // tuple. A live lease prevents cache mutation while this snapshot is read.
    if (entry && (ptr != entry->device_ptr || layout != entry->layout ||
                  on_device != (entry->location == cache_location::DEVICE) ||
                  !entry->has_retention_identity() ||
                  (entry->location == cache_location::DEVICE && entry->owner_device < 0))) {
        entry->in_use_count.fetch_sub(1);
        return {};
    }
    h.leased_entry_         = entry;  // ownership of the refcount bump transferred
    h.leased_storage_owner_ = std::move(storage_owner);
    h.leased_alloc_owner_   = leased_entry_alloc_owner(entry);
    if (entry) {
        h.canonical_allocation_id_ = entry->allocation_identity();
        h.canonical_generation_    = entry->replacement_identity();
        h.canonical_extent_        = entry->size;
        h.offset_                  = 0;
        h.size_                    = entry->size;
        h.backing_extent_          = entry->size;
    } else {
        h.offset_         = 0;
        h.size_           = snapshot_extent;
        h.backing_extent_ = snapshot_extent;
    }

    if (ptr != nullptr && valid_cache_device_id(device)) {
        unified_cache * cache = get_existing_unified_cache_for_device(device);
        if (cache) {
            // The acquire writes the holder slot into the tag, so the handle keeps the tag after it.
            chunk_lease_tag lease_tag{ chunk_lease_site::WEIGHT_SNAPSHOT, false, __builtin_return_address(0) };
            const int       vram_idx = cache->arena_acquire_chunk_lease(ptr, lease_tag);
            if (vram_idx >= 0) {
                h.chunk_source_      = 2;
                h.chunk_tag_         = lease_tag;
                h.chunk_device_      = device;
                h.vram_chunk_idx_    = vram_idx;
                h.host_chunk_handle_ = UINT64_MAX;
            } else {
                const uint64_t host_handle = cache->host_acquire_chunk_lease(ptr);
                if (host_handle != pinned_chunk_pool::INVALID_CHUNK_HANDLE) {
                    h.chunk_source_      = 1;
                    h.chunk_device_      = device;
                    h.host_chunk_handle_ = host_handle;
                    h.vram_chunk_idx_    = -1;
                }
            }
        }
    }
    return h;
}

mem_handle mem_handle::from_cache_id(const ggml_sycl_cache_id & id, int device) {
    // llama.cpp-dkw0: single choke point for every WEIGHT-kind handle mint
    // (S1-PRELOAD's direct-stage path AND layer_weight_handles::from_weight_set()
    // both funnel through here) -- catches whichever caller mints a handle for
    // token_embd.weight's or per_layer_token_embd.weight's identity, regardless
    // of which of the many call sites in ggml-sycl.cpp/mem-handle.cpp it comes
    // from. Logs id.file_offs (the identity that determines resolve()'s target
    // entry) and the resulting handle's device/kind so the mis-mint can be
    // caught at its actual construction site instead of guessed at.
    static const char * dkw0_from_cache_id_check_env = std::getenv("GGML_SYCL_DKW0_PTR_CHECK");
    const bool           dkw0_is_target_id = id.file_offs == 3065622336ULL || id.file_offs == 70888256ULL;
    if (dkw0_is_target_id && dkw0_from_cache_id_check_env && std::atoi(dkw0_from_cache_id_check_env) != 0) {
        static std::atomic<int> dkw0_from_cache_id_count{ 0 };
        if (dkw0_from_cache_id_count.fetch_add(1, std::memory_order_relaxed) < 32) {
            fprintf(stderr,
                    "[DKW0-MINT-CHECK] FROM_CACHE_ID file_offs=%llu nbytes=%llu name_hash=%llu device=%d\n",
                    (unsigned long long) id.file_offs, (unsigned long long) id.nbytes,
                    (unsigned long long) id.name_hash, device);
        }
    }
    unified_cache_key key;
    key.type      = cache_entry_type::DENSE_WEIGHT;
    key.id        = id;
    key.layer_id  = -1;
    key.expert_id = -1;
    return from_weight(key, device);
}

mem_handle mem_handle::from_direct(void * ptr,
                                   ggml_layout_mode layout,
                                   bool on_device,
                                   int device,
                                   size_t extent) {
    mem_handle h;
    h.kind_           = mem_handle_kind::DIRECT;
    h.device_         = device;
    h.key_            = {};
    h.gen_            = 0;
    h.offset_         = 0;
    h.size_           = extent;
    h.backing_extent_ = extent;
    h.cached_         = { ptr, extent, layout, on_device };
    return h;
}

mem_handle mem_handle::from_arena_zone(int      zone_id,
                                       size_t   offset,
                                       size_t   size,
                                       int      device,
                                       uint64_t generation,
                                       uint64_t allocation_id,
                                       size_t   allocation_extent,
                                       std::shared_ptr<arena_authority> authority) {
    // Exact arena capabilities are never wildcard queries. ID zero used to be
    // accepted by some fixture paths and could bind a pointer by geometry alone.
    if (allocation_id == 0 || generation == 0 || allocation_extent == 0) return {};
    mem_handle h;
    // Map zone_id to the appropriate arena handle kind.
    // vram_zone_id: KV=0, WEIGHT=1, ONEDNN=2, RUNTIME=3, SCRATCH=4
    switch (zone_id) {
        case static_cast<int>(vram_zone_id::RUNTIME):
            h.kind_ = mem_handle_kind::ARENA_RUNTIME;
            break;
        case static_cast<int>(vram_zone_id::SCRATCH):
            h.kind_ = mem_handle_kind::ARENA_SCRATCH;
            break;
        case static_cast<int>(vram_zone_id::ONEDNN):
            h.kind_ = mem_handle_kind::ARENA_ONEDNN;
            break;
        case static_cast<int>(vram_zone_id::KV):
        case static_cast<int>(vram_zone_id::WEIGHT):
            // KV and WEIGHT are ordinary arena zones with no dedicated kind.
            // The generic arena kind is correct for them: zone_id_ below keeps
            // the real zone, and resolution is driven by zone_id_, not kind_.
            h.kind_ = mem_handle_kind::ARENA_RUNTIME;
            break;
        default:
            GGML_LOG_WARN("[MEM-HANDLE] from_arena_zone: unexpected zone_id %d, defaulting to ARENA_RUNTIME\n",
                          zone_id);
            h.kind_ = mem_handle_kind::ARENA_RUNTIME;
            break;
    }
    h.device_    = device;
    h.zone_id_   = zone_id;
    // `offset` is a physical arena coordinate. Canonical view offsets are
    // allocation-relative and therefore start at zero for the minted root.
    h.backing_offset_ = offset;
    h.offset_         = 0;
    h.size_           = size;
    h.backing_extent_ = size;
    h.arena_gen_               = generation;
    h.arena_authority_         = std::move(authority);
    h.canonical_allocation_id_ = allocation_id;
    h.canonical_generation_    = generation;
    h.canonical_extent_ = allocation_extent;
    h.gen_                = 0;  // Force first resolve
    h.cached_    = {};
    unified_cache * cache = !h.arena_authority_ && valid_cache_device_id(device) ?
                              get_existing_unified_cache_for_device(device) : nullptr;
    if (cache && zone_id >= 0 && zone_id < static_cast<int>(vram_zone_id::COUNT)) {
        h.arena_authority_ = cache->arena_authority_snapshot(static_cast<vram_zone_id>(zone_id));
    }
    if (h.arena_authority_) {
        auto admitted = h.arena_authority_->acquire_allocation(zone_id, generation, allocation_id, offset, size);
        if (!admitted) {
            h.arena_authority_.reset();
            return h;
        }
        // Canonical identity always comes from the allocator record. The
        // caller-supplied values are only exact-match filters and cannot widen
        // the admitted extent or substitute a sibling zone.
        h.canonical_allocation_id_ = admitted.allocation.allocation_id;
        h.canonical_generation_    = admitted.allocation.generation;
        h.canonical_extent_        = admitted.allocation.extent;
        h.cached_                  = { admitted.ptr, size, GGML_LAYOUT_AOS, true };
        h.arena_lease_             = std::move(admitted.lease);
    }
    return h;
}

// Compatibility/test bridge: wrap a raw pointer in a handle that refcounts the
// owning arena chunk for the lifetime of the returned mem_handle. Production
// allocation paths should keep the mem_handle they received when allocating.
mem_handle mem_handle::from_chunk_ptr(void *           ptr,
                                      int              device,
                                      ggml_layout_mode layout,
                                      bool             on_device,
                                      chunk_lease_site site) {
    mem_handle h;
    h.device_ = device;
    h.cached_ = { ptr, 0, layout, on_device };
    h.gen_    = 0;

    if (ptr == nullptr) {
        h.kind_ = mem_handle_kind::DIRECT;
        return h;
    }

    // Only the runtime allocation registry may mint a range for this legacy
    // bridge. A containing arena chunk is physical lifetime ownership, not
    // authority over unrelated suballocations in that chunk.
    alloc_metadata allocation{};
    if (unified_lookup_runtime_allocation(ptr, &allocation, nullptr) && allocation.ptr && allocation.size != 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t base = reinterpret_cast<uintptr_t>(allocation.ptr);
        if (addr >= base && addr - base < allocation.size) {
            const size_t allocation_offset = static_cast<size_t>(addr - base);
            h.offset_                   = allocation_offset;
            h.size_                     = allocation.size - allocation_offset;
            h.backing_extent_           = h.size_;
            h.cached_.extent            = h.size_;
            h.canonical_allocation_id_  = allocation.alloc_id;
            h.canonical_generation_     = allocation.epoch_id ? allocation.epoch_id : 1;
            h.canonical_extent_         = allocation.size;
        }
    }

    unified_cache * cache = valid_cache_device_id(device) ? get_existing_unified_cache_for_device(device) : nullptr;
    if (cache) {
        // Priority 1: VRAM arena (pointer is device-resident).
        // The tag records this call's return address: the code that asked for the view, which a holders report
        // names. The acquire writes the holder slot into the tag, so the handle keeps the tag after it.
        chunk_lease_tag lease_tag{ site, false, __builtin_return_address(0) };
        const int       vram_idx = cache->arena_acquire_chunk_lease(ptr, lease_tag);
        if (vram_idx >= 0) {
            h.kind_              = mem_handle_kind::CHUNK_LEASE;
            h.chunk_source_      = 2;
            h.chunk_tag_         = lease_tag;
            h.chunk_device_      = device;
            h.vram_chunk_idx_    = vram_idx;
            h.host_chunk_handle_ = UINT64_MAX;
            return h;
        }

        // Priority 2: host pinned_chunk_pool.
        const uint64_t host_handle = cache->host_acquire_chunk_lease(ptr);
        if (host_handle != pinned_chunk_pool::INVALID_CHUNK_HANDLE) {
            h.kind_              = mem_handle_kind::CHUNK_LEASE;
            h.chunk_source_      = 1;
            h.chunk_device_      = device;
            h.host_chunk_handle_ = host_handle;
            h.vram_chunk_idx_    = -1;
            return h;
        }
    }

    // Not in any known arena — downgrade to raw DIRECT.  This is correct:
    // the pointer belongs to an allocation whose lifetime we don't manage
    // (mmap, external malloc, etc.), so there's nothing to refcount.
    h.kind_ = mem_handle_kind::DIRECT;
    return h;
}

mem_handle mem_handle::from_owned_alloc(alloc_owner && owner, ggml_layout_mode layout) {
    if (!owner) return {};
    const alloc_metadata metadata = owner.metadata();
    if (!metadata.ptr || metadata.size == 0) return {};

    const bool on_device = metadata.tier == alloc_tier::DEVICE_VRAM;
    mem_handle h;
    if (on_device && metadata.zone_managed && metadata.vram_zone != vram_zone_id::COUNT &&
        valid_cache_device_id(metadata.device)) {
        if (unified_cache * cache = get_existing_unified_cache_for_device(metadata.device)) {
            if (metadata.alloc_id != 0 && metadata.arena_generation != 0 && metadata.arena_extent != 0) {
                h = from_arena_zone(static_cast<int>(metadata.vram_zone), metadata.arena_offset, metadata.size,
                                    metadata.device, metadata.arena_generation, metadata.alloc_id,
                                    metadata.arena_extent, cache->arena_authority_snapshot(metadata.vram_zone));
            }
        }
        if (!h.valid()) return {};
    } else {
        h = from_direct(metadata.ptr, layout, on_device,
                        on_device ? metadata.device : HOST_DEVICE, metadata.size);
    }
    h.offset_                   = 0;
    h.size_                     = metadata.size;
    h.backing_extent_           = metadata.size;
    h.canonical_allocation_id_ = metadata.alloc_id;
    if (!h.is_arena()) {
        h.canonical_generation_ = metadata.epoch_id ? metadata.epoch_id : 1;
        h.canonical_extent_     = metadata.size;
    }
    h.owned_alloc_ = std::move(owner).into_shared();
    return h;
}

mem_handle detail::from_legacy_owned_alloc(alloc_handle && handle, ggml_layout_mode layout) {
    allocation_result promotion = promote_legacy_alloc_owner(std::move(handle));
    return promotion ? mem_handle::from_owned_alloc(std::move(promotion.owner), layout) : mem_handle{};
}

uint32_t mem_handle::owner_use_count() const noexcept {
    // Taken for the reason owns_allocation() takes it: copy- and move-assignment replace
    // owned_alloc_ under lock_, so an unlocked read would race an assignment into this object.
    mem_handle_lock_guard g(lock_);
    return owned_alloc_.use_count();
}

bool mem_handle::owner_metadata(alloc_metadata * out) const {
    // Under lock_ for the reason owner_use_count() takes it: assignment replaces
    // owned_alloc_ under lock_.
    mem_handle_lock_guard g(lock_);
    if (!out) {
        return false;
    }
    if (owned_alloc_) {
        *out = owned_alloc_.metadata();
        return true;
    }
    if (leased_alloc_owner_) {
        *out = leased_alloc_owner_.metadata();
        return true;
    }
    return false;
}

mem_handle mem_handle::slice(size_t byte_offset, size_t byte_size) const {
    // An ownerless DIRECT may derive a view only when its creator explicitly
    // minted a finite extent. This is bounded address authority, not lifetime
    // ownership: callers must still keep the external allocation alive.
    if (!owned_alloc_ && kind_ == mem_handle_kind::DIRECT) {
        mem_handle_lock_guard g(lock_);
        if (backing_extent_ == 0) return {};
    } else if (!owned_alloc_ && kind_ != mem_handle_kind::WEIGHT && !is_arena() &&
               kind_ != mem_handle_kind::CHUNK_LEASE) {
        return {};
    }

    // Unresolved key-only weights learn their logical storage range through
    // the normal generation-checked resolver before deriving a view.
    if (kind_ == mem_handle_kind::WEIGHT && size() == 0 && !resolve()) {
        return {};
    }

    size_t parent_size = 0;
    size_t parent_offset = 0;
    size_t parent_slice_offset = 0;
    {
        mem_handle_lock_guard g(lock_);
        parent_size         = size_;
        parent_offset       = offset_;
        parent_slice_offset = slice_offset_;
    }

    // Unknown extent is not authority. In particular a compatibility chunk
    // root may not let its first slice manufacture an allocation bound.
    if (parent_size == 0 || byte_offset > parent_size || byte_size > parent_size - byte_offset ||
        byte_offset > SIZE_MAX - parent_slice_offset || byte_offset > SIZE_MAX - parent_offset) {
        return {};
    }

    mem_handle h = *this;
    {
        mem_handle_lock_guard g(h.lock_);
        h.slice_offset_ = parent_slice_offset + byte_offset;
        h.offset_       = parent_offset + byte_offset;
        h.size_         = byte_size;
        h.is_slice_     = true;
    }
    return h;
}

mem_handle mem_handle::slice(size_t byte_offset, size_t byte_size, ggml_layout_mode layout) const {
    // Only an owner names what its bytes hold (lead ruling c-o9uw-1). Refused
    // before anything else, so a weight lease is never resolved on the way.
    if (!owned_alloc_) {
        return {};
    }
    // A refused range is the default handle, which owns nothing. (Not valid():
    // an arena handle not yet resolved has no cached pointer.)
    mem_handle h = slice(byte_offset, byte_size);
    if (!h.owned_alloc_) {
        return {};
    }
    {
        mem_handle_lock_guard g(h.lock_);
        h.view_layout_ = layout;
    }
    return h;
}

resolved_ptr mem_handle::resolved_view_locked() const {
    resolved_ptr view = cached_;
    if (!view.ptr) {
        return view;
    }
    // A tagged slice's layout replaces the backing resolver's, on every
    // resolve: an arena resolve rewrites cached_ as AOS.
    if (view_layout_) {
        view.layout = *view_layout_;
    }
    if (!is_slice_) {
        view.extent = size_;
        return view;
    }
    if ((backing_extent_ != 0 &&
         (slice_offset_ > backing_extent_ || size_ > backing_extent_ - slice_offset_)) ||
        slice_offset_ > UINTPTR_MAX - reinterpret_cast<uintptr_t>(view.ptr)) {
        return {};
    }
    view.ptr    = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(view.ptr) + slice_offset_);
    view.extent = size_;
    return view;
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
void mem_handle::set_canonical_identity_for_test(uint64_t allocation_id, uint64_t generation, size_t extent,
                                                 size_t offset, size_t size) noexcept {
    mem_handle_lock_guard guard(lock_);
    canonical_allocation_id_ = allocation_id;
    canonical_generation_ = generation ? generation : 1;
    canonical_extent_ = extent;
    offset_ = offset;
    size_ = size;
}
#endif

// Every read below is a field load, an atomic spin lock or a noexcept owner
// query, so the test cannot throw and needs no catch of its own.
std::optional<moe::canonical_allocation_identity> moe::canonical_allocation_integration::exact_identity(
    const mem_handle & handle) noexcept {
    canonical_allocation_identity exact;
    {
        mem_handle_lock_guard guard(handle.lock_);
        if (!handle.cached_.ptr) {
            return std::nullopt;
        }
        exact.device        = handle.owned_alloc_ ? handle.owned_alloc_.metadata().device : handle.device_;
        exact.allocation_id = handle.canonical_allocation_id_;
        exact.generation    = handle.canonical_generation_;
        exact.extent        = handle.canonical_extent_;
        if (handle.kind_ == mem_handle_kind::WEIGHT && exact.allocation_id == 0) {
            // Cache-entry minted IDs/replacement generations are not yet
            // propagated by unified-cache. Never substitute a key hash.
            return std::nullopt;
        }
        if (!handle.owned_alloc_ && !handle.is_arena() && handle.kind_ != mem_handle_kind::WEIGHT) {
            // Non-owning DIRECT and compatibility CHUNK_LEASE handles do
            // not carry an exact allocation identity/range.
            return std::nullopt;
        }
    }
    if (exact.allocation_id == 0 || exact.generation == 0 || exact.device < 0 ||
        exact.device >= static_cast<int>(execution::max_devices) || exact.extent == 0) {
        return std::nullopt;
    }
    return exact;
}

std::optional<moe::retained_allocation_owner> moe::canonical_allocation_integration::retain(
    const mem_handle & handle) noexcept {
    try {
        const auto identity = exact_identity(handle);
        if (!identity) {
            return std::nullopt;
        }
        auto retained_handle = std::make_shared<mem_handle>(handle);
        std::shared_ptr<const void> owner = retained_handle;
        return retained_allocation_owner(identity->allocation_id, identity->generation, identity->device,
                                         identity->extent, std::move(owner));
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<moe::mmid_batch_binding> moe::canonical_allocation_integration::bind(
    const mem_handle & handle, uint64_t layout_id, uint32_t occurrence) noexcept {
    if (layout_id == 0) {
        return std::nullopt;
    }
    auto owner = retain(handle);
    if (!owner) {
        return std::nullopt;
    }
    size_t byte_offset = 0;
    size_t byte_size   = 0;
    {
        mem_handle_lock_guard guard(handle.lock_);
        byte_offset = handle.offset_;
        byte_size   = handle.size_;
    }
    if (byte_size == 0 || byte_offset > owner->extent() || byte_size > owner->extent() - byte_offset) {
        return std::nullopt;
    }
    return mmid_batch_binding{ { owner->allocation_id(), owner->generation(), layout_id, owner->device(), byte_offset,
                                 byte_size, occurrence },
                               std::move(*owner) };
}

void mem_handle::set_ready_event(const sycl::event & event) {
    mem_handle_lock_guard g(lock_);
    cached_.has_ready_event = true;
    cached_.ready_event     = event;
    // A producer recorded with an earlier event does not describe this one (llama.cpp-wfsl).
    cached_.has_ready_queue = false;
    cached_.ready_queue     = 0;
}

void mem_handle::set_ready_event(const sycl::event & event, const sycl::queue & producer) {
    size_t                identity = 0;
    const bool            known    = ready_queue_identity(producer, &identity);
    mem_handle_lock_guard g(lock_);
    cached_.has_ready_event = true;
    cached_.ready_event     = event;
    cached_.has_ready_queue = known;
    cached_.ready_queue     = identity;
}

void mem_handle::clear_ready_event() {
    mem_handle_lock_guard g(lock_);
    cached_.has_ready_event = false;
    cached_.ready_event     = {};
    cached_.has_ready_queue = false;
    cached_.ready_queue     = 0;
}

// === resolve ===

resolved_ptr mem_handle::resolve() const {
    // Fast path under the handle lock.  The copy of `cached_` made here is what
    // used to race: resolved_ptr carries a sycl::event, i.e. a shared_ptr, so a
    // concurrent resolve_slow() rewriting cached_ turned this copy into a
    // refcount operation on a freed control block — a SIGSEGV inside resolve()
    // itself, which is exactly where llama.cpp-c48l lands.  The lock is dropped
    // before any slow path so it is never held across a unified_cache call.
    {
        mem_handle_lock_guard g(lock_);

        // DIRECT and CHUNK_LEASE handles are never stale — they wrap a raw
        // pointer that is kept alive by either the caller's lifetime (DIRECT)
        // or by the chunk lease refcount (CHUNK_LEASE, dyhdl).
        if (kind_ == mem_handle_kind::DIRECT || kind_ == mem_handle_kind::CHUNK_LEASE) {
            return resolved_view_locked();
        }

        // Arena handles deliberately have no handle-local fast path. The arena
        // owner's current generation is authoritative and must be checked on
        // every resolve, including after this handle cached a pointer.
        if (!(kind_ >= mem_handle_kind::ARENA_RUNTIME && kind_ <= mem_handle_kind::ARENA_ONEDNN)) {
            // WEIGHT handle: compare cached generation against global.
            if (gen_ == cache_generation() && cached_.ptr != nullptr) {
                return resolved_view_locked();
            }
        }
    }

    if (kind_ >= mem_handle_kind::ARENA_RUNTIME && kind_ <= mem_handle_kind::ARENA_ONEDNN) {
        return resolve_arena();
    }

    return resolve_slow();
}

// === resolve(device_id) — dispatch-device overload ===
// Resolves the pointer first, then rejects device-resident pointers whose
// allocator owner is not the caller's device. Host-pinned pointers are
// device-agnostic from the dispatcher's perspective; a file mapping and a HOST_CPU
// allocation are not: they are read by the CPU, in place, and never handed to a device. device_ remains the
// cache owner used for re-resolution and cleanup.

resolved_ptr mem_handle::resolve(int device_id) const {
    resolved_ptr r = resolve();
    if (!r.ptr) {
        return r;
    }
    if (!r.on_device) {
        // Only a host pointer can be a file mapping or a locked CPU-only mapping (from_owned_alloc marks nothing but
        // DEVICE_VRAM on_device), so the dispatched device weights, the hot case, take no second lock round. A slice
        // shares its owner.
        mem_handle_lock_guard g(lock_);
        if (owned_alloc_) {
            const alloc_tier tier = owned_alloc_.metadata().tier;
            if (tier == alloc_tier::FILE_MAPPED || tier == alloc_tier::HOST_CPU) {
                return {};
            }
        }
        return r;
    }
    if (device_ != HOST_DEVICE && device_ != device_id) {
        GGML_LOG_WARN(
            "mem_handle::resolve(device_id=%d): wrong-device access — handle owns "
            "device %d (kind=%d). Returning null.\n",
            device_id, device_, static_cast<int>(kind_));
        return {};
    }
    return r;
}

// === resolve_slow ===
// Re-query the unified cache and acquire a lease on the resolved entry.
// Called ~0-3 times per inference run (only on generation mismatch, which
// means an eviction/promotion just happened) — or on the first resolve of
// a newly-constructed handle.
//
// Lifetime contract (llama.cpp-vtf7f): while this handle is alive and holds
// a lease (leased_entry_ != nullptr), the backing cache entry cannot be
// evicted or freed.  On generation mismatch we MUST release the old lease
// before acquiring a new one — otherwise two handles exist on the same
// entry instance, and leak tracking breaks.

resolved_ptr mem_handle::resolve_slow() const {
    // Two threads resolving the SAME shared handle both land here (a generation
    // bump invalidates every handle at once).  The old code released the lease
    // in place before re-acquiring, so both threads decremented the one lease
    // that was held: in_use_count fell below the number of live references and
    // the evictor was free to free an entry still in use.
    //
    // Instead: detach the current lease under the lock, acquire a fresh one
    // OUTSIDE the lock, then publish.  Each thread releases exactly what it
    // detached, so every acquire is matched by exactly one release and a
    // resolve that loses the publish race releases its own lease rather than
    // leaking it.
    if (!valid_cache_device_id(device_)) {
        lease_state stale;
        {
            mem_handle_lock_guard g(lock_);
            stale   = take_lease_state_locked();
            cached_ = {};
            gen_    = cache_generation();
        }
        release_lease_state(stale);
        return {};
    }

    unified_cache * cache = get_unified_cache_for_device(device_);
    if (!cache) {
        return {};
    }

    // Acquire under shared_lock; visible to any future evictor via acq_rel
    // ordering on the in_use_count atomic.  Done with the handle lock dropped:
    // the handle lock must never be held across a unified_cache call.
    auto result = cache->acquire_entry_lease(key_);
    if (!result) {
        // No cache hit; leave handle unpinned.
        lease_state stale;
        {
            mem_handle_lock_guard g(lock_);
            stale   = take_lease_state_locked();
            cached_ = {};
            gen_    = cache_generation();
        }
        release_lease_state(stale);
        return {};
    }

    resolved_ptr resolved = { result.ptr, result.byte_size, result.layout, result.on_device };
    if (result.has_ready_event) {
        resolved.has_ready_event = true;
        resolved.ready_event     = result.ready_event;
    }

    lease_state fresh;
    fresh.entry         = result.entry;  // may be nullptr for S1-PRELOAD direct entries
    fresh.storage_owner = std::move(result.storage_owner);
    fresh.leased_owner  = leased_entry_alloc_owner(result.entry);

    // llama.cpp-dyhdl: also pin the underlying arena chunk.  Belt + suspenders
    // alongside the cache_entry lease: entry refcount prevents cache-layer
    // eviction, chunk refcount prevents arena-layer munmap.  If the resolved
    // ptr is not in any known arena (e.g. mmap-backed S1-PRELOAD direct
    // entries), chunk_source stays 0 and release is a no-op.
    chunk_lease_tag lease_tag{ chunk_lease_site::WEIGHT_RESOLVE, false, __builtin_return_address(0) };
    const int       vram_idx = cache->arena_acquire_chunk_lease(resolved.ptr, lease_tag);
    if (vram_idx >= 0) {
        fresh.chunk_source      = 2;
        fresh.chunk_tag         = lease_tag;
        fresh.chunk_device      = device_;
        fresh.vram_chunk_idx    = vram_idx;
        fresh.host_chunk_handle = UINT64_MAX;
    } else {
        const uint64_t host_handle = cache->host_acquire_chunk_lease(resolved.ptr);
        if (host_handle != pinned_chunk_pool::INVALID_CHUNK_HANDLE) {
            fresh.chunk_source      = 1;
            fresh.chunk_device      = device_;
            fresh.host_chunk_handle = host_handle;
            fresh.vram_chunk_idx    = -1;
        }
    }

    lease_state stale;
    resolved_ptr view;
    {
        mem_handle_lock_guard g(lock_);
        stale = take_lease_state_locked();
        store_lease_state_locked(fresh);
        cached_                   = resolved;
        canonical_allocation_id_ = result.allocation_id;
        canonical_generation_    = result.replacement_generation;
        canonical_extent_        = result.allocation_extent;
        backing_extent_          = result.byte_size;
        if (is_slice_) {
            // Preserve the derived range across cache generation changes. The
            // cache resolver supplies the current logical-storage base/range;
            // the view is valid only when it still fits that replacement.
            if (slice_offset_ <= result.byte_size && size_ <= result.byte_size - slice_offset_ &&
                slice_offset_ <= SIZE_MAX - result.byte_offset) {
                offset_ = result.byte_offset + slice_offset_;
            } else {
                cached_ = {};
            }
        } else {
            offset_ = result.byte_offset;
            size_   = result.byte_size;
        }
        gen_ = cache_generation();
        view = resolved_view_locked();
    }
    release_lease_state(stale);

    return view;
}

// === lease_state helpers ===

shared_alloc_owner mem_handle::leased_entry_alloc_owner(const unified_cache_entry * entry) {
    // The entry's typed owner is the provenance of the storage a lease on it
    // reads; the copy path trusts a host source only on that evidence
    // (llama.cpp-36j0). Only a host-pinned owner is retained: the host-endpoint
    // check is the one consumer, and retaining a device entry's owner would
    // cost every copy of its lease an atomic for nothing. The caller's lease
    // keeps entry from being erased, and the read takes the owner handle's own
    // lock_ because assignment replaces owned_alloc_ under it.
    if (!entry) {
        return {};
    }
    mem_handle_lock_guard      g(entry->direct_alloc_owner.lock_);
    const shared_alloc_owner & owner = entry->direct_alloc_owner.owned_alloc_;
    if (!owner || owner.metadata().tier != alloc_tier::HOST_PINNED) {
        return {};
    }
    return owner;
}

mem_handle::lease_state mem_handle::take_lease_state_locked() const {
    lease_state state;
    state.entry             = leased_entry_;
    state.chunk_source      = chunk_source_;
    state.chunk_tag         = chunk_tag_;
    state.host_chunk_handle = host_chunk_handle_;
    state.vram_chunk_idx    = vram_chunk_idx_;
    state.chunk_device      = chunk_device_;
    state.storage_owner     = std::move(leased_storage_owner_);
    state.leased_owner      = std::move(leased_alloc_owner_);

    leased_entry_      = nullptr;
    chunk_source_      = 0;
    chunk_tag_         = {};
    host_chunk_handle_ = UINT64_MAX;  // pinned_chunk_pool::INVALID_CHUNK_HANDLE
    vram_chunk_idx_    = -1;
    chunk_device_      = -1;
    leased_storage_owner_.reset();

    return state;
}

void mem_handle::store_lease_state_locked(const lease_state & state) const {
    leased_entry_      = state.entry;
    chunk_source_      = state.chunk_source;
    host_chunk_handle_ = state.host_chunk_handle;
    vram_chunk_idx_    = state.vram_chunk_idx;
    chunk_device_      = state.chunk_device;
    leased_storage_owner_ = state.storage_owner;
    leased_alloc_owner_   = state.leased_owner;
    chunk_tag_            = state.chunk_tag;
}

void mem_handle::release_lease_state(const lease_state & state) noexcept {
    // llama.cpp-vfd4: `state.entry` points into a unified_cache's entry map and
    // the chunk branch below reaches a cache object. Once the shutdown flag is
    // set, neither is guaranteed to still exist -- a handle owned by a
    // file-static container is destroyed from __cxa_finalize, after the caches
    // it borrows from may already have been torn down, so the decrement below
    // would be a write through a dangling pointer. Abandon instead: the process
    // is exiting and the OS reclaims the storage, so there is nothing to
    // account for. This mirrors CpuExpertPool::~CpuExpertPool (cpu-expert-pool.cpp),
    // which already skips its own cleanup for exactly this reason.
    if (ggml_sycl_is_shutting_down()) {
        return;
    }
    if (state.entry) {
        // llama.cpp-fzem: record the release BEFORE the decrement below, not
        // after -- once in_use_count drops the entry may be evicted, and the
        // comment on the next line is explicit that this call must never
        // dereference `entry` again past that point. No caller-site context
        // is available here (this is the single release path shared by the
        // destructor, move-assign detach, and copy-assign's stale release),
        // so every event is tagged with this function's own name; the
        // acquire-side tags (recorded at the copy ctor/assign call sites)
        // carry the specific site.
        state.entry->record_lease_event(false, "mem_handle/release_lease_state");
        // fetch_sub on copyable_atomic_u32::v.  The entry is guaranteed to
        // still exist (this lease held it); after this decrement the entry
        // may be evicted, but we never dereference the pointer again.
        state.entry->in_use_count.fetch_sub(1);
    }

    // llama.cpp-dyhdl: release chunk-level lease if held.  Chunk leases are
    // orthogonal to cache_entry leases — a WEIGHT handle may hold both
    // (cache_entry + its backing arena chunk), a CHUNK_LEASE handle holds
    // only the chunk.
    if (state.chunk_source != 0 && state.chunk_device >= 0) {
        unified_cache * cache = valid_cache_device_id(state.chunk_device) ?
                                    get_existing_unified_cache_for_device(state.chunk_device) :
                                    nullptr;
        if (cache) {
            if (state.chunk_source == 1) {
                cache->host_release_chunk_lease(state.host_chunk_handle);
            } else if (state.chunk_source == 2) {
                cache->arena_release_chunk_lease(state.vram_chunk_idx, state.chunk_tag);
            }
        }
    }
}

// === release_lease ===
// Decrement the backing entry's in_use_count if we're currently leasing one.
// Safe to call from any context; no lock acquired.  After this call,
// leased_entry_ is nulled so the dtor / next release is idempotent.

void mem_handle::release_lease() noexcept {
    // Detach under the lock, release outside it: release_lease_state() calls
    // into unified_cache, and the handle lock must never be held across such a
    // call.  Detaching first also makes concurrent releases exactly-once —
    // whichever caller wins the swap owns the decrement, the loser sees a null
    // state and does nothing.
    lease_state state;
    {
        mem_handle_lock_guard g(lock_);
        state = take_lease_state_locked();
    }
    release_lease_state(state);
}

bool mem_handle::operator==(const mem_handle & other) const {
    resolved_ptr a = resolve();
    resolved_ptr b = other.resolve();

    if (a.ptr != nullptr || b.ptr != nullptr) {
        return a.ptr != nullptr && a.ptr == b.ptr;
    }

    return mem_handle_cache_identity_equal(*this, other);
}

size_t mem_handle::hash() const {
    resolved_ptr r = resolve();
    if (r.ptr != nullptr) {
        return std::hash<void *>()(r.ptr);
    }

    size_t h = 0;
    h        = mem_handle_hash_combine(h, std::hash<int>()(static_cast<int>(kind_)));
    h        = mem_handle_hash_combine(h, std::hash<int>()(device_));

    if (is_weight()) {
        h = mem_handle_hash_combine(h, unified_cache_key_hash{}(key_));
        mem_handle_lock_guard g(lock_);
        if (is_slice_) {
            h = mem_handle_hash_combine(h, std::hash<size_t>()(offset_));
            h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
        }
    } else if (is_arena() || kind_ == mem_handle_kind::CHUNK_LEASE) {
        h = mem_handle_hash_combine(h, std::hash<int>()(zone_id_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(offset_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(arena_gen_));
    }

    return h;
}

size_t mem_handle::stable_identity_hash() const {
    mem_handle_lock_guard g(lock_);
    return stable_identity_hash_locked();
}

size_t mem_handle::stable_identity_hash_locked() const {
    size_t h = 0;
    h        = mem_handle_hash_combine(h, std::hash<int>()(static_cast<int>(kind_)));
    h        = mem_handle_hash_combine(h, std::hash<int>()(device_));

    if (is_weight()) {
        h = mem_handle_hash_combine(h, unified_cache_key_hash{}(key_));
        if (is_slice_) {
            h = mem_handle_hash_combine(h, std::hash<size_t>()(offset_));
            h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
        }
    } else if (is_arena()) {
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(canonical_allocation_id_));
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(canonical_generation_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(canonical_extent_));
        h = mem_handle_hash_combine(h, std::hash<int>()(zone_id_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(offset_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(arena_gen_));
    } else if (kind_ == mem_handle_kind::CHUNK_LEASE) {
        h = mem_handle_hash_combine(h, std::hash<int>()(chunk_device_));
        h = mem_handle_hash_combine(h, std::hash<uint8_t>()(chunk_source_));
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(host_chunk_handle_));
        h = mem_handle_hash_combine(h, std::hash<int32_t>()(vram_chunk_idx_));
        uintptr_t absolute = reinterpret_cast<uintptr_t>(cached_.ptr);
        if (slice_offset_ <= UINTPTR_MAX - absolute) {
            absolute += slice_offset_;
        } else {
            absolute = 0;
        }
        h = mem_handle_hash_combine(h, std::hash<uintptr_t>()(absolute));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
    } else if (owned_alloc_) {
        h = mem_handle_hash_combine(h, std::hash<uint64_t>()(owned_alloc_.metadata().alloc_id));
        h = mem_handle_hash_combine(h, std::hash<int>()(owned_alloc_.metadata().device));
        h = mem_handle_hash_combine(h, std::hash<int>()(static_cast<int>(owned_alloc_.metadata().tier)));
        h = mem_handle_hash_combine(h, std::hash<int>()(static_cast<int>(owned_alloc_.metadata().role)));
        h = mem_handle_hash_combine(h, std::hash<int>()(static_cast<int>(owned_alloc_.metadata().category)));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(owned_alloc_.metadata().size));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(offset_));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
    } else {
        h = mem_handle_hash_combine(h, std::hash<void *>()(cached_.ptr));
        h = mem_handle_hash_combine(h, std::hash<size_t>()(size_));
    }

    return h;
}

bool mem_handle::stable_identity_equal(const mem_handle & other) const {
    if (kind_ != other.kind_ || device_ != other.device_) {
        return false;
    }

    if (is_weight()) {
        if (!(key_ == other.key_)) {
            return false;
        }
        struct weight_view_identity {
            bool   sliced;
            size_t offset;
            size_t size;
        };
        auto snapshot_weight = [](const mem_handle & h) {
            mem_handle_lock_guard g(h.lock_);
            return weight_view_identity{ h.is_slice_, h.offset_, h.size_ };
        };
        const auto self   = snapshot_weight(*this);
        const auto theirs = snapshot_weight(other);
        return (!self.sliced && !theirs.sliced) ||
               (self.sliced && theirs.sliced && self.offset == theirs.offset && self.size == theirs.size);
    }

    if (is_arena()) {
        return canonical_allocation_id_ == other.canonical_allocation_id_ &&
               canonical_generation_ == other.canonical_generation_ && canonical_extent_ == other.canonical_extent_ &&
               zone_id_ == other.zone_id_ && offset_ == other.offset_ && size_ == other.size_ &&
               arena_gen_ == other.arena_gen_;
    }

    // The remaining branches read mutable state on BOTH handles.  Snapshot each
    // side under its own lock rather than holding two locks at once — there is
    // no lock order between two arbitrary handles.
    struct identity_snapshot {
        uintptr_t absolute_ptr         = 0;
        size_t    extent               = 0;
        uint8_t   chunk_source         = 0;
        uint64_t  host_chunk_handle    = UINT64_MAX;
        int32_t   vram_chunk_idx       = -1;
        int       chunk_device         = -1;
    };

    auto snapshot = [](const mem_handle & h) {
        mem_handle_lock_guard g(h.lock_);
        identity_snapshot     s;
        s.absolute_ptr = reinterpret_cast<uintptr_t>(h.cached_.ptr);
        if (h.slice_offset_ <= UINTPTR_MAX - s.absolute_ptr) {
            s.absolute_ptr += h.slice_offset_;
        } else {
            s.absolute_ptr = 0;
        }
        s.extent            = h.size_;
        s.chunk_source      = h.chunk_source_;
        s.host_chunk_handle = h.host_chunk_handle_;
        s.vram_chunk_idx    = h.vram_chunk_idx_;
        s.chunk_device      = h.chunk_device_;
        return s;
    };
    const identity_snapshot self   = snapshot(*this);
    const identity_snapshot theirs = snapshot(other);

    if (kind_ == mem_handle_kind::CHUNK_LEASE) {
        return self.chunk_device == theirs.chunk_device && self.chunk_source == theirs.chunk_source &&
               self.host_chunk_handle == theirs.host_chunk_handle && self.vram_chunk_idx == theirs.vram_chunk_idx &&
               self.absolute_ptr == theirs.absolute_ptr && self.extent == theirs.extent;
    }

    if (owned_alloc_ || other.owned_alloc_) {
        return owned_alloc_ && other.owned_alloc_ && owned_alloc_.metadata().alloc_id == other.owned_alloc_.metadata().alloc_id &&
               owned_alloc_.metadata().device == other.owned_alloc_.metadata().device && owned_alloc_.metadata().tier == other.owned_alloc_.metadata().tier &&
               owned_alloc_.metadata().role == other.owned_alloc_.metadata().role &&
               owned_alloc_.metadata().category == other.owned_alloc_.metadata().category && owned_alloc_.metadata().size == other.owned_alloc_.metadata().size &&
               offset_ == other.offset_ && size_ == other.size_;
    }

    return self.absolute_ptr == theirs.absolute_ptr && self.extent == theirs.extent;
}

uint64_t mem_handle::owner_control_id() const {
    mem_handle_lock_guard g(lock_);
    return owned_alloc_.control_id();
}

release_attempt mem_handle::reset_owned_allocation() noexcept {
    shared_alloc_owner owner;
    {
        mem_handle_lock_guard g(lock_);
        owner = std::move(owned_alloc_);
    }
    // The rest of the handle goes first, as in the destructor: an arena
    // allocation's release is refused while its authority lease is held.
    *this = mem_handle{};
    return owner.reset();
}

bool mem_handle::has_stable_owner_identity() const {
    return is_weight() || is_arena() || kind_ == mem_handle_kind::CHUNK_LEASE || static_cast<bool>(owned_alloc_);
}

mem_handle_identity mem_handle::identity() const {
    mem_handle_lock_guard g(lock_);
    mem_handle_identity   id;
    // A weight's canonical id stays 0 (cache WEIGHT constructors do not
    // populate it), so a weight is "no identity" rather than a key-derived one.
    id.allocation_id = canonical_allocation_id_;
    id.generation    = canonical_generation_;
    id.slice_offset  = offset_;
    id.size          = size_;
    if (id.allocation_id == 0) {
        return mem_handle_identity{};
    }
    return id;
}

bool mem_handle::identity_equal(const mem_handle_identity & id) const {
    return id == identity();
}

const char * mem_handle::tenant_cohort() const {
    mem_handle_lock_guard g(lock_);
    return owned_alloc_ ? owned_alloc_.tenant_cohort() : nullptr;
}

void mem_handle::set_debug_owner(const char * owner_tag) {
    debug_owner_tag_ = owner_tag ? owner_tag : "";
}

void mem_handle::tag_persistent_lease_site(const char * site) const {
    if (!site) {
        return;
    }
    // Mirrors the copy-ctor/copy-assign write of debug_last_lease_site: no
    // cache lock required, this is a plain pointer write to a debug-only
    // field on the cache entry (llama.cpp-2wv5's precedent).
    mem_handle_lock_guard g(lock_);
    if (leased_entry_) {
        leased_entry_->debug_last_lease_site = site;
    }
}

mem_handle_debug_info mem_handle::debug_info() const {
    mem_handle_debug_info info;
    info.kind                = kind_;
    info.device              = device_;
    info.zone_id             = zone_id_;
    info.generation          = arena_gen_;
    info.has_stable_identity = has_stable_owner_identity();
    info.owner_tag           = debug_owner_tag_ ? debug_owner_tag_ : "";

    // One critical section for every mutable field: valid() and
    // stable_identity_hash() each take the lock, and the spinlock is not
    // recursive, so use the *_locked form here.
    mem_handle_lock_guard g(lock_);
    info.valid                   = cached_.ptr != nullptr;
    info.offset                  = offset_;
    info.size                    = size_;
    info.canonical_allocation_id = canonical_allocation_id_;
    info.canonical_generation    = canonical_generation_;
    info.canonical_extent        = canonical_extent_;
    info.has_ready_event         = cached_.has_ready_event;
    info.stable_identity_hash    = stable_identity_hash_locked();
    return info;
}

// === destructor / copy / move ===

mem_handle::~mem_handle() {
    release_lease();
    // For arena-backed owned_alloc_ handles, unified_free() now refuses while
    // this exact authority lease exists. Drop the allocation-specific lease
    // before the alloc_handle deleter attempts zone_free(). Copies share both
    // control blocks, so only the final owner reaches either terminal action.
    arena_lease_.reset();
    owned_alloc_.reset();
}

// llama.cpp-dyhdl helper: re-acquire a chunk lease when a handle is copied.
// Acquires via the pool API rather than bumping the atomic directly — keeps
// all count mutations behind the pool's API and correctly handles the case
// where the pool has been destroyed between the original acquisition and
// the copy (returns a null handle, chunk_source_ gets zeroed below).  `tag` is
// the copy's own: its source's site, marked as a copy, and its copier's
// address; the acquire writes the holder slot into it.
static void bump_chunk_lease_for_copy(uint8_t           chunk_source,
                                      int               chunk_device,
                                      const void *      ptr,
                                      chunk_lease_tag & tag,
                                      uint64_t &        out_host_handle,
                                      int32_t &         out_vram_idx) {
    if (chunk_source == 0 || chunk_device < 0 || ptr == nullptr) {
        out_host_handle = UINT64_MAX;
        out_vram_idx    = -1;
        return;
    }
    unified_cache * cache =
        valid_cache_device_id(chunk_device) ? get_existing_unified_cache_for_device(chunk_device) : nullptr;
    if (!cache) {
        out_host_handle = UINT64_MAX;
        out_vram_idx    = -1;
        return;
    }
    if (chunk_source == 1) {
        out_host_handle = cache->host_acquire_chunk_lease(ptr);
        out_vram_idx    = -1;
    } else if (chunk_source == 2) {
        out_host_handle = UINT64_MAX;
        out_vram_idx    = cache->arena_acquire_chunk_lease(ptr, tag);
    } else {
        out_host_handle = UINT64_MAX;
        out_vram_idx    = -1;
    }
}

// A move hands the lease to a new keeper. With GGML_SYCL_LEASE_HOLDERS=1 a lease the cache counts in a named holder
// slot records the mover's address `pc` and is counted again under the mover's stack, so a held arena names the code
// that keeps the lease now, beside the take it came from. With the knob off the slot is always 0 and this is one
// compare. Called with no handle lock held: it calls into unified_cache.
static void note_chunk_lease_move(uint8_t           chunk_source,
                                  int               chunk_device,
                                  chunk_lease_tag & tag,
                                  const void *      pc) noexcept {
    if (tag.holder < CHUNK_LEASE_HOLDER_FIRST || chunk_source != 2) {
        return;
    }
    // Reached only with the knob on. The lookup and the re-count take leaf locks and throw nothing short of a failed
    // lock, which ends the process as it would in any noexcept move.
    unified_cache * cache =
        valid_cache_device_id(chunk_device) ? get_existing_unified_cache_for_device(chunk_device) : nullptr;
    if (cache) {
        tag.pc = pc;
        cache->arena_move_chunk_lease_holder(tag);
    }
}

// Copying a handle that another thread is concurrently resolving is legitimate:
// ggml_tensor_extra_gpu::data_handle[] entries are handed out as copies while
// other contexts resolve them.  So the copy reads the source's mutable state
// under the SOURCE's lock, then finishes (chunk lease, publish) with no handle
// lock held — bump_chunk_lease_for_copy() calls into unified_cache.
mem_handle::mem_handle(const mem_handle & other) {
    {
        // Snapshot identity, range, owner, and resolved state in one critical
        // section.  A canonical capability is valid only as that complete tuple;
        // publishing an owner with zero/stale identity would create a forged view.
        mem_handle_lock_guard g(other.lock_);
        kind_                    = other.kind_;
        device_                  = other.device_;
        key_                     = other.key_;
        zone_id_                 = other.zone_id_;
        offset_                  = other.offset_;
        size_                    = other.size_;
        backing_extent_          = other.backing_extent_;
        backing_offset_          = other.backing_offset_;
        slice_offset_            = other.slice_offset_;
        is_slice_                = other.is_slice_;
        view_layout_             = other.view_layout_;
        arena_gen_               = other.arena_gen_;
        arena_authority_         = other.arena_authority_;
        arena_lease_             = other.arena_lease_;
        canonical_allocation_id_ = other.canonical_allocation_id_;
        canonical_generation_    = other.canonical_generation_;
        canonical_extent_        = other.canonical_extent_;
        owned_alloc_             = other.owned_alloc_;
        debug_owner_tag_         = other.debug_owner_tag_;
        gen_                     = other.gen_;
        cached_                  = other.cached_;
        leased_entry_            = other.leased_entry_;
        leased_storage_owner_    = other.leased_storage_owner_;
        leased_alloc_owner_      = other.leased_alloc_owner_;
        chunk_source_            = other.chunk_source_;
        chunk_device_            = other.chunk_device_;
        // The copy's own address, not its source's: the code that made this copy is the code that keeps its lease.
        chunk_tag_               = chunk_lease_tag{ other.chunk_tag_.site, true, __builtin_return_address(0) };
        if (leased_entry_) {
            leased_entry_->in_use_count.fetch_add(1);
            // llama.cpp-2wv5: a copy takes its own lease, so it -- not whoever
            // acquired the original -- is the site that owes the release.  Like
            // the fetch_add above, this writes to the CACHE ENTRY rather than to
            // handle state and takes no cache lock, so it is equally safe inside
            // this critical section.
            leased_entry_->debug_last_lease_site = "mem_handle/copy-ctor";
            leased_entry_->record_lease_event(true, "mem_handle/copy-ctor");
        }
    }
    // llama.cpp-dyhdl: independently acquire a chunk lease for the copy.  This
    // calls into unified_cache, so it runs with both handle locks dropped.
    bump_chunk_lease_for_copy(chunk_source_, chunk_device_, cached_.ptr, chunk_tag_, host_chunk_handle_,
                              vram_chunk_idx_);
    if (chunk_source_ == 1 && host_chunk_handle_ == UINT64_MAX) {
        chunk_source_ = 0;
        chunk_device_ = -1;
    }
    if (chunk_source_ == 2 && vram_chunk_idx_ < 0) {
        chunk_source_ = 0;
        chunk_device_ = -1;
    }
}

mem_handle::mem_handle(mem_handle && other) noexcept {
    // Transfer the complete capability under one lock, then leave `other` as a
    // normal invalid handle.  In particular it must not retain a canonical ID
    // or cached pointer after its allocation owner has moved away.
    {
        mem_handle_lock_guard g(other.lock_);
        kind_                    = other.kind_;
        device_                  = other.device_;
        key_                     = other.key_;
        zone_id_                 = other.zone_id_;
        offset_                  = other.offset_;
        size_                    = other.size_;
        backing_extent_          = other.backing_extent_;
        backing_offset_          = other.backing_offset_;
        slice_offset_            = other.slice_offset_;
        is_slice_                = other.is_slice_;
        view_layout_             = other.view_layout_;
        arena_gen_               = other.arena_gen_;
        arena_authority_         = std::move(other.arena_authority_);
        arena_lease_             = std::move(other.arena_lease_);
        canonical_allocation_id_ = other.canonical_allocation_id_;
        canonical_generation_    = other.canonical_generation_;
        canonical_extent_        = other.canonical_extent_;
        owned_alloc_             = std::move(other.owned_alloc_);
        debug_owner_tag_         = other.debug_owner_tag_;
        gen_                     = other.gen_;
        cached_                  = std::move(other.cached_);
        const lease_state st     = other.take_lease_state_locked();
        leased_entry_            = st.entry;
        leased_storage_owner_    = std::move(st.storage_owner);
        leased_alloc_owner_      = std::move(st.leased_owner);
        chunk_source_            = st.chunk_source;
        chunk_tag_               = st.chunk_tag;
        host_chunk_handle_       = st.host_chunk_handle;
        vram_chunk_idx_          = st.vram_chunk_idx;
        chunk_device_            = st.chunk_device;

        other.kind_           = mem_handle_kind::DIRECT;
        other.device_         = HOST_DEVICE;
        other.key_            = {};
        other.zone_id_        = 0;
        other.offset_         = 0;
        other.size_           = 0;
        other.backing_extent_ = 0;
        other.backing_offset_ = 0;
        other.slice_offset_   = 0;
        other.is_slice_       = false;
        other.view_layout_.reset();
        other.arena_gen_ = 0;
        other.arena_authority_.reset();
        other.arena_lease_.reset();
        other.canonical_allocation_id_ = 0;
        other.canonical_generation_    = 0;
        other.canonical_extent_        = 0;
        other.debug_owner_tag_         = "";
        other.gen_                     = 0;
        other.cached_                  = {};
    }
    // The lease's new keeper is this move's caller; with the knob on the cache counts it there.
    note_chunk_lease_move(chunk_source_, chunk_device_, chunk_tag_, __builtin_return_address(0));
}

mem_handle & mem_handle::operator=(const mem_handle & other) {
    if (this == &other) {
        return *this;
    }

    // 1. Snapshot the source under ITS lock and take our own entry lease.
    resolved_ptr          new_cached;
    uint64_t              new_gen                    = 0;
    mem_handle_kind       new_kind                   = mem_handle_kind::DIRECT;
    int                   new_device                 = HOST_DEVICE;
    unified_cache_key     new_key                    = {};
    int                   new_zone_id                = 0;
    size_t                new_offset                 = 0;
    size_t                new_size                   = 0;
    size_t                new_backing_extent         = 0;
    size_t                new_backing_offset         = 0;
    size_t                new_slice_offset           = 0;
    bool                  new_is_slice               = false;
    std::optional<ggml_layout_mode>  new_view_layout;
    uint64_t              new_arena_gen              = 0;
    std::shared_ptr<arena_authority> new_arena_authority;
    std::shared_ptr<void>            new_arena_lease;
    uint64_t              new_canonical_allocation_id = 0;
    uint64_t              new_canonical_generation   = 0;
    size_t                new_canonical_extent       = 0;
    shared_alloc_owner new_owned_alloc;
    const char *          new_debug_owner_tag        = "";
    unified_cache_entry * new_entry                  = nullptr;
    uint8_t               new_chunk_source           = 0;
    int                   new_chunk_device           = -1;
    std::shared_ptr<void> new_storage_owner;
    shared_alloc_owner               new_alloc_owner;

    chunk_lease_tag new_chunk_tag;  // the source's site, marked as a copy, and this copier's address
    {
        mem_handle_lock_guard g(other.lock_);
        new_kind                    = other.kind_;
        new_device                  = other.device_;
        new_key                     = other.key_;
        new_zone_id                 = other.zone_id_;
        new_offset                  = other.offset_;
        new_size                    = other.size_;
        new_backing_extent          = other.backing_extent_;
        new_backing_offset          = other.backing_offset_;
        new_slice_offset            = other.slice_offset_;
        new_is_slice                = other.is_slice_;
        new_view_layout             = other.view_layout_;
        new_arena_gen               = other.arena_gen_;
        new_canonical_allocation_id = other.canonical_allocation_id_;
        new_canonical_generation    = other.canonical_generation_;
        new_canonical_extent        = other.canonical_extent_;
        new_arena_authority         = other.arena_authority_;
        new_arena_lease             = other.arena_lease_;
        new_owned_alloc             = other.owned_alloc_;
        new_debug_owner_tag         = other.debug_owner_tag_;
        new_gen                     = other.gen_;
        new_cached                  = other.cached_;
        new_entry                   = other.leased_entry_;
        new_chunk_source            = other.chunk_source_;
        new_chunk_device            = other.chunk_device_;
        // The copy's own address, not its source's (see the copy ctor).
        new_chunk_tag               = chunk_lease_tag{ other.chunk_tag_.site, true, __builtin_return_address(0) };
        new_storage_owner           = other.leased_storage_owner_;
        new_alloc_owner             = other.leased_alloc_owner_;
        if (new_entry) {
            new_entry->in_use_count.fetch_add(1);
            // llama.cpp-2wv5: see the copy ctor -- the copy holds the lease it
            // just took, so it is the site that owes the release.
            new_entry->debug_last_lease_site = "mem_handle/copy-assign";
            new_entry->record_lease_event(true, "mem_handle/copy-assign");
        }
    }

    // 2. Acquire our own chunk lease with no handle lock held.
    uint64_t new_host_chunk_handle = UINT64_MAX;
    int32_t  new_vram_chunk_idx    = -1;
    bump_chunk_lease_for_copy(new_chunk_source, new_chunk_device, new_cached.ptr, new_chunk_tag, new_host_chunk_handle,
                              new_vram_chunk_idx);
    if (new_chunk_source == 1 && new_host_chunk_handle == UINT64_MAX) {
        new_chunk_source = 0;
        new_chunk_device = -1;
    }
    if (new_chunk_source == 2 && new_vram_chunk_idx < 0) {
        new_chunk_source = 0;
        new_chunk_device = -1;
    }

    // 3. Publish, detaching every releasable owner we are dropping. Moving
    // owned_alloc_ out first is essential: its deleter calls unified_free(),
    // which may re-enter handle/cache code and must never run under this leaf lock.
    lease_state           stale;
    std::shared_ptr<void> stale_arena_lease;
    shared_alloc_owner    stale_owned_alloc;
    {
        mem_handle_lock_guard g(lock_);
        stale                    = take_lease_state_locked();
        stale_arena_lease        = std::move(arena_lease_);
        stale_owned_alloc        = std::move(owned_alloc_);
        kind_                    = new_kind;
        device_                  = new_device;
        key_                     = new_key;
        zone_id_                 = new_zone_id;
        offset_                  = new_offset;
        size_                    = new_size;
        backing_extent_          = new_backing_extent;
        backing_offset_          = new_backing_offset;
        slice_offset_            = new_slice_offset;
        is_slice_                = new_is_slice;
        view_layout_             = new_view_layout;
        arena_gen_               = new_arena_gen;
        canonical_allocation_id_ = new_canonical_allocation_id;
        canonical_generation_    = new_canonical_generation;
        canonical_extent_        = new_canonical_extent;
        arena_authority_         = std::move(new_arena_authority);
        arena_lease_             = std::move(new_arena_lease);
        owned_alloc_             = std::move(new_owned_alloc);
        debug_owner_tag_         = new_debug_owner_tag;
        gen_                     = new_gen;
        cached_                  = new_cached;
        lease_state fresh;
        fresh.entry             = new_entry;
        fresh.chunk_source      = new_chunk_source;
        fresh.chunk_tag         = new_chunk_tag;
        fresh.host_chunk_handle = new_host_chunk_handle;
        fresh.vram_chunk_idx    = new_vram_chunk_idx;
        fresh.chunk_device      = new_chunk_device;
        fresh.storage_owner     = std::move(new_storage_owner);
        fresh.leased_owner      = std::move(new_alloc_owner);
        store_lease_state_locked(fresh);
    }

    // 4. Release the old leases and allocation owner outside the lock.
    release_lease_state(stale);
    stale_arena_lease.reset();
    (void) stale_owned_alloc.reset();
    return *this;
}

mem_handle & mem_handle::operator=(mem_handle && other) noexcept {
    if (this == &other) {
        return *this;
    }

    resolved_ptr          new_cached;
    uint64_t              new_gen                     = 0;
    mem_handle_kind       new_kind                    = mem_handle_kind::DIRECT;
    int                   new_device                  = HOST_DEVICE;
    unified_cache_key     new_key                     = {};
    int                   new_zone_id                 = 0;
    size_t                new_offset                  = 0;
    size_t                new_size                    = 0;
    size_t                new_backing_extent          = 0;
    size_t                new_backing_offset          = 0;
    size_t                new_slice_offset            = 0;
    bool                  new_is_slice                = false;
    std::optional<ggml_layout_mode>  new_view_layout;
    uint64_t              new_arena_gen               = 0;
    std::shared_ptr<arena_authority> new_arena_authority;
    std::shared_ptr<void>            new_arena_lease;
    uint64_t              new_canonical_allocation_id = 0;
    uint64_t              new_canonical_generation    = 0;
    size_t                new_canonical_extent        = 0;
    shared_alloc_owner new_owned_alloc;
    const char *          new_debug_owner_tag = "";
    lease_state           fresh;
    {
        mem_handle_lock_guard g(other.lock_);
        new_kind                    = other.kind_;
        new_device                  = other.device_;
        new_key                     = other.key_;
        new_zone_id                 = other.zone_id_;
        new_offset                  = other.offset_;
        new_size                    = other.size_;
        new_backing_extent          = other.backing_extent_;
        new_backing_offset          = other.backing_offset_;
        new_slice_offset            = other.slice_offset_;
        new_is_slice                = other.is_slice_;
        new_view_layout             = other.view_layout_;
        new_arena_gen               = other.arena_gen_;
        new_canonical_allocation_id = other.canonical_allocation_id_;
        new_canonical_generation    = other.canonical_generation_;
        new_canonical_extent        = other.canonical_extent_;
        new_arena_authority         = std::move(other.arena_authority_);
        new_arena_lease             = std::move(other.arena_lease_);
        new_owned_alloc             = std::move(other.owned_alloc_);
        new_debug_owner_tag         = other.debug_owner_tag_;
        new_gen                     = other.gen_;
        new_cached                  = std::move(other.cached_);
        fresh                      = other.take_lease_state_locked();

        other.kind_                    = mem_handle_kind::DIRECT;
        other.device_                  = HOST_DEVICE;
        other.key_                     = {};
        other.zone_id_                 = 0;
        other.offset_                  = 0;
        other.size_                    = 0;
        other.backing_extent_          = 0;
        other.backing_offset_          = 0;
        other.slice_offset_            = 0;
        other.is_slice_                = false;
        other.view_layout_.reset();
        other.arena_gen_               = 0;
        other.arena_authority_.reset();
        other.arena_lease_.reset();
        other.canonical_allocation_id_ = 0;
        other.canonical_generation_    = 0;
        other.canonical_extent_        = 0;
        other.debug_owner_tag_         = "";
        other.gen_                     = 0;
        other.cached_                  = {};
    }
    // The lease's new keeper is this move's caller; with the knob on the cache counts it there.
    note_chunk_lease_move(fresh.chunk_source, fresh.chunk_device, fresh.chunk_tag, __builtin_return_address(0));

    lease_state           stale;
    std::shared_ptr<void> stale_arena_lease;
    shared_alloc_owner    stale_owned_alloc;
    {
        mem_handle_lock_guard g(lock_);
        stale                    = take_lease_state_locked();
        stale_arena_lease        = std::move(arena_lease_);
        stale_owned_alloc        = std::move(owned_alloc_);
        kind_                    = new_kind;
        device_                  = new_device;
        key_                     = new_key;
        zone_id_                 = new_zone_id;
        offset_                  = new_offset;
        size_                    = new_size;
        backing_extent_          = new_backing_extent;
        backing_offset_          = new_backing_offset;
        slice_offset_            = new_slice_offset;
        is_slice_                = new_is_slice;
        view_layout_             = new_view_layout;
        arena_gen_               = new_arena_gen;
        canonical_allocation_id_ = new_canonical_allocation_id;
        canonical_generation_    = new_canonical_generation;
        canonical_extent_        = new_canonical_extent;
        arena_authority_         = std::move(new_arena_authority);
        arena_lease_             = std::move(new_arena_lease);
        owned_alloc_             = std::move(new_owned_alloc);
        debug_owner_tag_         = new_debug_owner_tag;
        gen_                     = new_gen;
        cached_                  = std::move(new_cached);
        store_lease_state_locked(fresh);
    }

    release_lease_state(stale);
    stale_arena_lease.reset();
    (void) stale_owned_alloc.reset();
    return *this;
}

// === resolve_arena ===
// Resolve an arena handle by querying the arena base pointer from unified_cache,
// then adding the zone start + offset.  Returns nullptr if the arena has been
// recreated (generation mismatch).

resolved_ptr mem_handle::resolve_arena() const {
    const auto authority = arena_authority_;
    if (!authority) return {};

    // Resolve the original arena allocation, not a manufactured slice pointer;
    // resolved_view_locked() applies the derived offset after the generation
    // check on every call.
    size_t backing_offset = 0;
    {
        mem_handle_lock_guard g(lock_);
        if (slice_offset_ > offset_ ||
            (backing_extent_ != 0 &&
             (slice_offset_ > backing_extent_ || size_ > backing_extent_ - slice_offset_))) {
            return {};
        }
        backing_offset = backing_offset_;
    }
    void * ptr = authority->resolve_allocation(zone_id_, arena_gen_, canonical_allocation_id_,
                                               backing_offset, backing_extent_);
    if (!ptr) {
        return {};
    }

    // Cache the unsliced backing pointer. Arena handles are always on-device
    // with AOS layout (arena zones hold raw allocations, not managed weights).
    const resolved_ptr resolved = { ptr, backing_extent_, GGML_LAYOUT_AOS, true };
    resolved_ptr       view;
    {
        mem_handle_lock_guard g(lock_);
        cached_ = resolved;
        gen_    = arena_gen_;
        view    = resolved_view_locked();
    }
    return view;
}

// === layer_weight_handles ===

bool layer_weight_handles::resolve_all(layer_weight_pointers & out) const {
    auto r_attn_norm = attn_norm.resolve();
    auto r_q_proj    = q_proj.resolve();
    auto r_k_proj    = k_proj.resolve();
    auto r_v_proj    = v_proj.resolve();
    auto r_o_proj    = o_proj.resolve();
    auto r_ffn_norm  = ffn_norm.resolve();
    auto r_gate_proj = gate_proj.resolve();
    auto r_up_proj   = up_proj.resolve();
    auto r_down_proj = down_proj.resolve();

    if (!r_attn_norm || !r_q_proj || !r_k_proj || !r_v_proj || !r_o_proj || !r_ffn_norm || !r_gate_proj || !r_up_proj ||
        !r_down_proj) {
        return false;
    }

    out.attn_norm = r_attn_norm.ptr;
    out.q_proj    = r_q_proj.ptr;
    out.k_proj    = r_k_proj.ptr;
    out.v_proj    = r_v_proj.ptr;
    out.o_proj    = r_o_proj.ptr;
    out.ffn_norm  = r_ffn_norm.ptr;
    out.gate_proj = r_gate_proj.ptr;
    out.up_proj   = r_up_proj.ptr;
    out.down_proj = r_down_proj.ptr;

    // Optional fused weights — resolve if handle is valid
    auto r_qkv           = attn_qkv_proj.resolve();
    auto r_gate_up       = ffn_gate_up_proj.resolve();
    out.attn_qkv_proj    = r_qkv ? r_qkv.ptr : nullptr;
    out.ffn_gate_up_proj = r_gate_up ? r_gate_up.ptr : nullptr;

    return true;
}

layer_weight_handles layer_weight_handles::from_weight_set(const layer_weight_set & ws, int device) {
    layer_weight_handles h;
    h.attn_norm = mem_handle::from_cache_id(ws.attn_norm, device);
    h.q_proj    = mem_handle::from_cache_id(ws.q_proj, device);
    h.k_proj    = mem_handle::from_cache_id(ws.k_proj, device);
    h.v_proj    = mem_handle::from_cache_id(ws.v_proj, device);
    h.o_proj    = mem_handle::from_cache_id(ws.o_proj, device);
    h.ffn_norm  = mem_handle::from_cache_id(ws.ffn_norm, device);
    h.gate_proj = mem_handle::from_cache_id(ws.gate_proj, device);
    h.up_proj   = mem_handle::from_cache_id(ws.up_proj, device);
    h.down_proj = mem_handle::from_cache_id(ws.down_proj, device);

    // Optional fused weights
    if (ws.attn_qkv_proj.valid) {
        h.attn_qkv_proj = mem_handle::from_cache_id(ws.attn_qkv_proj, device);
    }
    if (ws.ffn_gate_up_proj.valid) {
        h.ffn_gate_up_proj = mem_handle::from_cache_id(ws.ffn_gate_up_proj, device);
    }

    return h;
}

// === build_layer_handles ===

bool build_layer_handles(int device, int layer_id, layer_weight_handles & out) {
    unified_cache * cache = get_unified_cache_for_device(device);
    if (!cache) {
        return false;
    }

    layer_weight_set ws;
    if (!cache->get_layer_weight_set(layer_id, ws)) {
        return false;
    }

    out = layer_weight_handles::from_weight_set(ws, device);
    return true;
}

retained_handle_publish_ticket begin_retained_handle_publish() {
    auto &              state = *g_retained_handles_state;
    retained_store_lock lock(state);
    ++state.publishers;
    return retained_handle_publish_ticket(true);
}

terminal_retention_ticket terminal_retention_ticket::prepare(std::initializer_list<resolved_ptr> resolved,
                                                               std::vector<mem_handle> owners) {
    size_t count = owners.size();
    for (const auto & ptr : resolved) count += ptr.retention ? 1 : 0;
    owners.reserve(count);
    for (const auto & ptr : resolved) {
        if (ptr.retention) owners.push_back(*ptr.retention);
    }

    terminal_retention_ticket ticket;
    ticket.owners_     = std::move(owners);
    ticket.publication_ = ticket.owners_; // failure-cleanup escrow remains independently owned
    ticket.graph_sink_  = g_graph_retained_handle_sink;
    ticket.graph_epoch_ = g_graph_recording_sink.epoch_id;
    if (ticket.graph_sink_) {
        // The later move-insert is allocation-free for this recording attempt: the sink's capacity is now at least its
        // size plus the publication, grown geometrically, so a ticket per node does not reallocate the sink each time.
        retained_vector_make_room(*ticket.graph_sink_, ticket.publication_.size());
    }
    if (!ticket.publication_.empty()) ticket.publisher_ = begin_retained_handle_publish();
    ticket.state_ = state::PREPARED;
    return ticket;
}

terminal_retention_ticket::terminal_retention_ticket(terminal_retention_ticket && other) noexcept :
    state_(std::exchange(other.state_, state::EMPTY)), owners_(std::move(other.owners_)),
    publication_(std::move(other.publication_)), publisher_(std::move(other.publisher_)),
    queue_(std::exchange(other.queue_, nullptr)), graph_sink_(std::exchange(other.graph_sink_, nullptr)),
    graph_epoch_(std::exchange(other.graph_epoch_, 0)) {}

terminal_retention_ticket & terminal_retention_ticket::operator=(terminal_retention_ticket && other) noexcept {
    if (this != &other) {
        if (state_ == state::SUBMITTED) drain_submitted_noexcept();
        state_       = std::exchange(other.state_, state::EMPTY);
        owners_      = std::move(other.owners_);
        publication_ = std::move(other.publication_);
        publisher_   = std::move(other.publisher_);
        queue_       = std::exchange(other.queue_, nullptr);
        graph_sink_  = std::exchange(other.graph_sink_, nullptr);
        graph_epoch_ = std::exchange(other.graph_epoch_, 0);
    }
    return *this;
}

terminal_retention_ticket::~terminal_retention_ticket() noexcept {
    if (state_ == state::SUBMITTED) drain_submitted_noexcept();
}

void terminal_retention_ticket::mark_submitted(sycl::queue & queue) noexcept {
    // Launchers may report every successful submit; only the first transition
    // owns the PREPARED -> SUBMITTED edge.
    if (state_ == state::SUBMITTED) {
        GGML_ASSERT(queue_ == &queue);
        return;
    }
    GGML_ASSERT(state_ == state::PREPARED);
    queue_ = &queue;
    state_ = state::SUBMITTED;
}

void terminal_retention_ticket::drain_submitted_noexcept() noexcept {
    if (state_ != state::SUBMITTED) return;
    if (queue_ && !graph_sink_) {
        try { queue_->wait_and_throw(); } catch (...) {}
    }
    publication_.clear();
    owners_.clear();
    publisher_ = {};
    state_ = state::DRAINED;
}

void terminal_retention_ticket::commit(sycl::event terminal_event) {
    GGML_ASSERT(state_ == state::SUBMITTED);
    try {
#ifdef GGML_SYCL_RETAINED_PUBLICATION_TESTING
        if (g_fail_next_retained_handle_publication.exchange(false, std::memory_order_acq_rel)) {
            throw std::bad_alloc();
        }
#endif
        if (graph_sink_) {
            if (g_graph_retained_handle_sink != graph_sink_ ||
                g_graph_recording_sink.epoch_id != graph_epoch_) {
                throw std::runtime_error("terminal retention graph epoch changed before commit");
            }
            graph_sink_->insert(graph_sink_->end(), std::make_move_iterator(publication_.begin()),
                                std::make_move_iterator(publication_.end()));
            publication_.clear();
            publisher_ = {};
        } else if (!publication_.empty()) {
            // The private failpoint was consumed above; use the transactional
            // publisher while owners_ remains the failure escrow.
            retain_handles_until_event_transactional(std::move(publication_), terminal_event, publisher_);
        }
        owners_.clear();
        queue_ = nullptr;
        state_ = state::COMMITTED;
    } catch (...) {
        const std::exception_ptr failure = std::current_exception();
        if (!graph_sink_) {
            try { terminal_event.wait_and_throw(); } catch (...) {}
        }
        drain_submitted_noexcept();
        std::rethrow_exception(failure);
    }
}

retained_handle_publish_ticket::retained_handle_publish_ticket(retained_handle_publish_ticket && other) noexcept :
    active_(std::exchange(other.active_, false)) {}

retained_handle_publish_ticket & retained_handle_publish_ticket::operator=(retained_handle_publish_ticket && other) noexcept {
    if (this != &other) {
        reset();
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

retained_handle_publish_ticket::~retained_handle_publish_ticket() {
    reset();
}

void retained_handle_publish_ticket::reset() noexcept {
    if (!active_) {
        return;
    }

    active_ = false;
    auto & state = *g_retained_handles_state;
    {
        retained_store_lock lock(state);
        GGML_ASSERT(state.publishers > 0);
        --state.publishers;
    }
    state.cv.notify_all();
}

bool drain_retained_handles(bool wait_all, uint32_t timeout_ms) {
    if (!wait_all) {
        // Retained handles are released by the background drain worker.  Avoid
        // get_info(command_execution_status) polling on inference threads:
        // that Level Zero query can block on in-flight events.
        return true;
    }

    auto &              state = *g_retained_handles_state;
    retained_store_lock lock(state);
    return state.cv.wait_for(lock.lock, std::chrono::milliseconds(timeout_ms),
                             [&state] { return state.queue.empty() && state.active == 0 && state.publishers == 0; });
}

size_t graph_retained_handle_count() {
    auto &              state = *g_retained_handles_state;
    retained_store_lock lock(state);
    size_t              total = state.graph_unwaitable.size();
    for (const auto & bundle : state.graph_unwaitable_shared) {
        if (bundle) {
            total += bundle->size();
        }
    }
    return total;
}

void release_graph_retained_handles() {
    std::vector<mem_handle>                                     released;
    std::vector<std::shared_ptr<const std::vector<mem_handle>>> released_shared;
    size_t                                                      n = 0;
    {
        auto &              state = *g_retained_handles_state;
        retained_store_lock lock(state);
        n = state.graph_unwaitable.size();
        for (const auto & bundle : state.graph_unwaitable_shared) {
            if (bundle) {
                n += bundle->size();
            }
        }
        released.swap(state.graph_unwaitable);
        released_shared.swap(state.graph_unwaitable_shared);
        state.graph_unwaitable_ids.clear();
    }
    GGML_SYCL_DEBUG("[MEM-HANDLE] released %zu command-graph retained leases\n", n);
}

namespace {

// Whether an event-bound record's event is known complete, without waiting
// on it. Queued and in-hand records are event-bound (a graph-lifetime entry
// is in graph_unwaitable and is never queried), so a status query that
// throws means only "not known complete": the record is treated as still
// running, never as one that may be dropped without a wait.
bool retained_event_complete(const sycl::event & event) {
    try {
#if defined(GGML_SYCL_PRIVATE_TESTING)
        if (g_retained_reap_test_query_throws.exchange(false)) {
            throw std::runtime_error("status query failed (test)");
        }
#endif
        return event.get_info<sycl::info::event::command_execution_status>() ==
               sycl::info::event_command_status::complete;
    } catch (...) {
        return false;
    }
}

std::atomic<size_t> g_retained_reap_backstops{ 0 };

// The COMPLETE caller said every matching event was complete, and this one is
// not: a queue that reaches the owners is missing from its synchronize. The
// entry is waited on, never freed early.
void report_retained_reap_backstop(const char * reason, const char * entry) {
    const size_t count = g_retained_reap_backstops.fetch_add(1, std::memory_order_relaxed) + 1;
#if defined(GGML_SYCL_PRIVATE_TESTING)
    g_retained_reap_backstop_incomplete.fetch_add(1, std::memory_order_relaxed);
#endif
    if (ggml_sycl_strict_enabled()) {
        GGML_ABORT(
            "[CONTEXT-PLAN-BUG] retained-reap backstop: %s %s event incomplete after the caller's "
            "synchronize (GGML_SYCL_STRICT_LEASES=1)",
            reason, entry);
    }
    GGML_LOG_WARN(
        "[CONTEXT-PLAN-BUG] retained-reap backstop: %s %s event incomplete after the caller's synchronize; "
        "waiting on it rather than freeing early (backstop count %zu): a queue that reaches these owners is missing "
        "from the synchronize\n",
        reason, entry, count);
}

// An owner with no owner control (an arena, WEIGHT or ownerless DIRECT
// handle): nothing the store holds of it can be matched, so the reap cannot
// say it is clean.
void report_retained_reap_ownerless(const char * reason, size_t owner) {
    if (ggml_sycl_strict_enabled()) {
        GGML_ABORT(
            "[CONTEXT-PLAN-BUG] retained-reap %s: owner %zu has no owner control, so what the retained store holds "
            "of it cannot be found (GGML_SYCL_STRICT_LEASES=1)",
            reason, owner);
    }
    GGML_LOG_WARN(
        "[CONTEXT-PLAN-BUG] retained-reap %s: owner %zu has no owner control, so what the retained store holds of it "
        "cannot be found; it is reported pending, never clean\n",
        reason, owner);
}

// Which owners `ids` names; true if any. `marks` (optional) gets each one set.
bool retained_ids_match(const std::vector<uint64_t> & owner_ids,
                        const std::vector<uint64_t> & ids,
                        std::vector<uint8_t> *        marks) {
    bool any = false;
    for (size_t i = 0; i < owner_ids.size(); ++i) {
        if (owner_ids[i] != 0 && std::find(ids.begin(), ids.end(), owner_ids[i]) != ids.end()) {
            any = true;
            if (!marks) {
                return true;
            }
            (*marks)[i] = 1;
        }
    }
    return any;
}

bool retained_handles_match(const std::vector<uint64_t> &   owner_ids,
                            const std::vector<mem_handle> * handles,
                            std::vector<uint8_t> *          marks) {
    if (!handles) {
        return false;
    }
    bool any = false;
    for (const mem_handle & h : *handles) {
        const uint64_t id = h.owner_control_id();
        if (id == 0) {
            continue;
        }
        for (size_t i = 0; i < owner_ids.size(); ++i) {
            if (owner_ids[i] == id) {
                any = true;
                if (!marks) {
                    return true;
                }
                (*marks)[i] = 1;
            }
        }
    }
    return any;
}

bool retained_record_matches(const std::vector<uint64_t> &  owner_ids,
                             const retained_handle_record & record,
                             std::vector<uint8_t> *         marks) {
    const bool id_match     = retained_ids_match(owner_ids, record.ids, marks);
    const bool shared_match = retained_handles_match(owner_ids, record.shared_handles.get(), marks);
    return id_match || shared_match;
}

}  // namespace

retained_reap_result release_retained_referencing(const retained_reap_request & request) {
    retained_reap_result  result;
    const bool            complete = request.pre == RETAINED_REAP_EVENTS_COMPLETE_BY_CALLER;
    const char *          reason   = request.reason ? request.reason : "";
    std::vector<uint64_t> owner_ids(request.n_owners, 0);
    std::vector<uint8_t>  pending(request.n_owners, 0);
    bool                  any_owner = false;
    for (size_t i = 0; i < request.n_owners; ++i) {
        owner_ids[i] = request.owners[i].owner_control_id();
        any_owner    = any_owner || owner_ids[i] != 0;
        if (owner_ids[i] == 0) {
            report_retained_reap_ownerless(reason, i);
            pending[i] = 1;
        }
    }
    // Each owner still pending, with the size of each distinct one: an owner
    // with no owner control is its own, since id 0 names none.
    auto report_pending = [&request, &owner_ids, &pending, &result] {
        std::vector<uint64_t> counted;
        for (size_t i = 0; i < request.n_owners; ++i) {
            if (request.owner_pending) {
                request.owner_pending[i] = pending[i] != 0;
            }
            if (pending[i] &&
                (owner_ids[i] == 0 || std::find(counted.begin(), counted.end(), owner_ids[i]) == counted.end())) {
                counted.push_back(owner_ids[i]);
                result.pending_bytes += request.owners[i].size();
            }
        }
    };

    auto &                                                      state = *g_retained_handles_state;
    std::vector<retained_handle_record>                         matched;
    std::vector<mem_handle>                                     unwaitable;
    std::vector<std::shared_ptr<const std::vector<mem_handle>>> unwaitable_shared;
    std::vector<uint64_t>                                       in_hand_ids;
    std::shared_ptr<const std::vector<mem_handle>>              in_hand_shared_handles;
    sycl::event                                                 in_hand_event;
    uint64_t                                                    in_hand_seq   = 0;
    bool                                                        in_hand_match = false;
    if (any_owner) {
        retained_store_lock lock(state);
        for (auto it = state.queue.begin(); it != state.queue.end();) {
            if (retained_record_matches(owner_ids, *it, nullptr)) {
                matched.push_back(std::move(*it));
                it = state.queue.erase(it);
            } else {
                ++it;
            }
        }
        if (state.in_hand_valid &&
            (retained_ids_match(owner_ids, state.in_hand_ids, nullptr) ||
             retained_handles_match(owner_ids, state.in_hand_shared_handles.get(), nullptr))) {
            in_hand_match          = true;
            in_hand_ids            = state.in_hand_ids;
            in_hand_shared_handles = state.in_hand_shared_handles;
            in_hand_event          = state.in_hand_event;
            in_hand_seq            = state.in_hand_seq;
        }
        // Records out of the queue in this call's hands are still retained:
        // hold drain_retained_handles(true) waiters until they are dropped or
        // back in the queue.
        ++state.publishers;
    }
    if (!any_owner) {
        report_pending();
        return result;
    }

    // Queried with the mutex released: a Level Zero status query can block.
    // Queued and in-hand records are event-bound, so one not known complete
    // is still running: QUERY keeps it, COMPLETE reports the backstop and
    // waits for it. Only graph_unwaitable entries go unwaited.
    std::vector<retained_handle_record> kept;
    std::vector<uint8_t>                keep(matched.size(), 0);
    for (size_t r = 0; r < matched.size(); ++r) {
        const bool done = retained_event_complete(matched[r].event);
        if (!complete && !done) {
            (void) retained_record_matches(owner_ids, matched[r], &pending);
            keep[r] = 1;
            kept.push_back(std::move(matched[r]));
            ++result.entries_pending;
        } else if (complete && !done) {
            report_retained_reap_backstop(reason, "queued record");
        }
    }

    bool yield_in_hand = false;
    if (in_hand_match) {
        const bool done = retained_event_complete(in_hand_event);
        if (complete && !done) {
            report_retained_reap_backstop(reason, "in-hand record");
        }
        // A QUERY caller does not wait on device work: an in-hand record not
        // known complete stays pending. One queried complete is waited for --
        // only the worker's drop is left. A COMPLETE caller waits for the
        // worker whatever the event: it drops the record, or parks it in
        // graph_unwaitable if its wait fails, where the scan below finds it.
        yield_in_hand = complete || done;
    }
    in_hand_event = sycl::event{};
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // REAPER_AFTER_SNAPSHOT: the in-hand record is snapshotted and queried,
    // and the mutex is not yet taken again.
    if (g_retained_reap_test_hold.load()) {
        g_retained_reap_test_parked.store(true);
        while (g_retained_reap_test_hold.load()) {
            std::this_thread::yield();
        }
        g_retained_reap_test_parked.store(false);
    }
#endif

    {
        retained_store_lock lock(state);
        auto                still_in_hand = [&state, in_hand_seq] {
            return state.in_hand_valid && state.in_hand_seq == in_hand_seq;
        };
        if (in_hand_match && yield_in_hand) {
#if defined(GGML_SYCL_PRIVATE_TESTING)
            ++g_retained_reap_test_yielding;
#endif
            state.cv.wait(lock.lock, [&still_in_hand] { return !still_in_hand(); });
#if defined(GGML_SYCL_PRIVATE_TESTING)
            --g_retained_reap_test_yielding;
#endif
            ++result.in_hand_yields;
        } else if (in_hand_match && still_in_hand()) {
            (void) retained_ids_match(owner_ids, in_hand_ids, &pending);
            (void) retained_handles_match(owner_ids, in_hand_shared_handles.get(), &pending);
            ++result.entries_pending;
        }
        // After the yield: a record the worker parked is in graph_unwaitable.
        for (size_t h = 0; h < state.graph_unwaitable.size();) {
            const std::vector<uint64_t> ids{ state.graph_unwaitable_ids[h] };
            if (!retained_ids_match(owner_ids, ids, complete ? nullptr : &pending)) {
                ++h;
            } else if (complete) {
                unwaitable.push_back(std::move(state.graph_unwaitable[h]));
                state.graph_unwaitable.erase(state.graph_unwaitable.begin() + (std::ptrdiff_t) h);
                state.graph_unwaitable_ids.erase(state.graph_unwaitable_ids.begin() + (std::ptrdiff_t) h);
            } else {
                ++result.entries_pending;
                ++h;
            }
        }
        for (size_t s = 0; s < state.graph_unwaitable_shared.size();) {
            if (!retained_handles_match(owner_ids, state.graph_unwaitable_shared[s].get(),
                                        complete ? nullptr : &pending)) {
                ++s;
            } else if (complete) {
                unwaitable_shared.push_back(std::move(state.graph_unwaitable_shared[s]));
                state.graph_unwaitable_shared.erase(state.graph_unwaitable_shared.begin() + (std::ptrdiff_t) s);
            } else {
                ++result.entries_pending;
                ++s;
            }
        }
        for (retained_handle_record & record : kept) {
            state.queue.push_back(std::move(record));
        }
    }
    in_hand_shared_handles.reset();
    if (!kept.empty()) {
        state.cv.notify_all();
    }

    // Wait (COMPLETE's backstop) and drop, with the mutex released: a dropped
    // handle's destructor may free memory or publish retention of its own.
    // A COMPLETE caller has synchronized every queue that reaches these
    // owners and destroyed its own graphs, so a wait that fails after the
    // backstop is reported is not a reason to keep the record.
    for (size_t r = 0; r < matched.size(); ++r) {
        retained_handle_record & record = matched[r];
        if (keep[r]) {
            continue;
        }
        if (complete) {
            try {
                record.event.wait_and_throw();
            } catch (const std::exception & e) {
                GGML_LOG_ERROR("[MEM-HANDLE] retained-reap %s: event-bound lease wait failed: %s\n", reason, e.what());
            } catch (...) {
                GGML_LOG_ERROR("[MEM-HANDLE] retained-reap %s: event-bound lease wait failed\n", reason);
            }
        }
        record.handles.clear();
        record.shared_handles.reset();
        ++result.entries_dropped;
    }
    result.entries_dropped += unwaitable.size() + unwaitable_shared.size();
    result.unwaitable_dropped += unwaitable.size() + unwaitable_shared.size();
    matched.clear();
    unwaitable.clear();
    unwaitable_shared.clear();
    {
        retained_store_lock lock(state);
        GGML_ASSERT(state.publishers > 0);
        --state.publishers;
    }
    state.cv.notify_all();

    report_pending();
    return result;
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
size_t retained_reap_backstop_incomplete() {
    return g_retained_reap_backstop_incomplete.load(std::memory_order_relaxed);
}

void retained_drain_test_hold(retained_drain_test_point point) {
    g_retained_drain_test_hold.store(static_cast<uint8_t>(point));
}

bool retained_drain_test_parked() {
    return g_retained_drain_test_parked.load();
}

void retained_drain_test_release_once() {
    ++g_retained_drain_test_releases;
}

uint64_t retained_drain_test_parks() {
    return g_retained_drain_test_parks.load();
}

void retained_drain_test_fail_next_wait(retained_drain_test_wait_failure failure) {
    g_retained_drain_test_fail_wait.store(static_cast<uint8_t>(failure));
}

void retained_drain_test_fail_next_wait_as_command_graph() {
    retained_drain_test_fail_next_wait(RETAINED_DRAIN_TEST_WAIT_COMMAND_GRAPH);
}

void retained_reap_test_fail_next_query() {
    g_retained_reap_test_query_throws.store(true);
}

void retained_reap_test_hold_after_snapshot(bool hold) {
    g_retained_reap_test_hold.store(hold);
}

bool retained_reap_test_parked() {
    return g_retained_reap_test_parked.load();
}

size_t retained_reap_test_yielding() {
    return g_retained_reap_test_yielding.load();
}

bool retained_store_mutex_held() {
    return g_retained_store_lock_depth > 0;
}
#endif

// Takes every handle out of `handles` (and/or `shared_bundle`) on success. On a throw both are as they were: the
// record enters the store with empty containers and takes them by swap that cannot throw, so a caller that still owns
// submitted work can drain it before the handles go.
static void publish_handles_until_event(std::vector<mem_handle> &                        handles,
                                        sycl::event                                    event,
                                        std::shared_ptr<const std::vector<mem_handle>> * shared_bundle = nullptr) {
    const bool has_shared = shared_bundle != nullptr && *shared_bundle && !(*shared_bundle)->empty();
    if (handles.empty() && !has_shared) {
        return;
    }

#ifdef GGML_SYCL_RETAINED_PUBLICATION_TESTING
    if (g_fail_next_retained_handle_publication.exchange(false, std::memory_order_acq_rel)) {
        throw std::bad_alloc();
    }
#endif

    if (graph_lifetime_retention_active()) {
        if (has_shared) {
            retain_shared_handles_for_current_graph(*shared_bundle);
        }
        retain_handles_for_current_graph(handles);
        return;
    }

    std::call_once(g_retained_drain_worker_once, start_retained_handle_drain_worker);

    std::vector<uint64_t> ids = handles.empty() ? std::vector<uint64_t>{} : owner_control_ids(handles);

    // Every record takes the gates of every CPU expert job a device command may still wait on, whether or not its
    // own event stands behind one: the drain worker must not reach a driver wait in front of a job that has not
    // started (llama.cpp-42zj). Taken before the store lock, under which it never runs.
    std::vector<std::shared_future<void>> gates = cpu_job_signal_gates_outstanding();
    {
        auto &              state = *g_retained_handles_state;
        retained_store_lock lock(state);
        state.queue.push_back({ {}, std::move(event), std::move(ids), std::move(gates), {} });
        state.queue.back().handles.swap(handles);
        if (has_shared) {
            state.queue.back().shared_handles.swap(*shared_bundle);
        }
    }
    g_retained_handles_state->cv.notify_one();
}

void retained_handle_drain_census_enable() noexcept {
    g_retained_drain_census_on.store(true, std::memory_order_relaxed);
}

retained_handle_drain_census retained_handle_drain_census_take() noexcept {
    retained_handle_drain_census c;
    c.records       = g_retained_drain_census_records.exchange(0, std::memory_order_relaxed);
    c.gate_waits    = g_retained_drain_census_gates.exchange(0, std::memory_order_relaxed);
    c.gate_sleep_us = (double) g_retained_drain_census_gate_sleep_ns.exchange(0, std::memory_order_relaxed) / 1000.0;
    c.driver_us     = (double) g_retained_drain_census_driver_ns.exchange(0, std::memory_order_relaxed) / 1000.0;
    return c;
}

void retain_handles_until_event(std::vector<mem_handle> handles, sycl::event event) {
    publish_handles_until_event(handles, std::move(event));
}

void retain_handles_until_event(std::vector<mem_handle> handles, sycl::event event,
                                retained_handle_publish_ticket ticket) {
    publish_handles_until_event(handles, std::move(event));
    GGML_UNUSED(ticket);
}

void retain_handles_until_event_transactional(std::vector<mem_handle> handles, sycl::event event,
                                              retained_handle_publish_ticket & ticket) {
    publish_handles_until_event(handles, std::move(event));
    ticket.reset();
}

void retain_handles_until_event_or_keep(std::vector<mem_handle> & handles, sycl::event event) {
    publish_handles_until_event(handles, std::move(event));
}

void retain_shared_handles_until_event_or_keep(std::shared_ptr<const std::vector<mem_handle>> bundle, sycl::event event) {
    if (!bundle || bundle->empty()) {
        return;
    }
    std::vector<mem_handle> empty;
    publish_handles_until_event(empty, std::move(event), &bundle);
}

bool keep_handles_after_failed_wait(std::vector<mem_handle> & handles) noexcept {
    if (handles.empty()) {
        return true;
    }
    try {
        retained_park_unwaitable(handles);
        return true;
    } catch (...) {
        // Every throw of the parking leaves `handles` as it was: the owner ids, the store's lock and both reserves come
        // before the first move, and the inserts after them do not allocate. So whatever it threw (no memory, the
        // lock's system_error, a reserve's length_error) the handles can still be leaked below, and nothing reaches
        // this function's noexcept.
    }
    // They could not be parked: leak them, so nothing the unfinished work may read is freed under it. A failed nothrow
    // allocation constructs nothing, so `handles` is still whole when this returns false.
    if (new (std::nothrow) std::vector<mem_handle>(std::move(handles)) != nullptr) {
        GGML_LOG_ERROR("[MEM-HANDLE] could not park handles after a failed wait; they are leaked, never released\n");
        return true;
    }
    return false;
}

bool keep_shared_handles_after_failed_wait(std::shared_ptr<const std::vector<mem_handle>> & bundle) noexcept {
    if (!bundle || bundle->empty()) {
        bundle.reset();
        return true;
    }
    try {
        retained_park_unwaitable_shared(bundle);
        return true;
    } catch (...) {
    }
    if (new (std::nothrow) std::shared_ptr<const std::vector<mem_handle>>(std::move(bundle)) != nullptr) {
        GGML_LOG_ERROR(
            "[MEM-HANDLE] could not park shared bundle after a failed wait; it is leaked, never released\n");
        return true;
    }
    return false;
}

void record_terminal_retention(sycl::event event,
                               std::initializer_list<resolved_ptr> resolved,
                               std::vector<mem_handle> owners) {
    size_t retained = owners.size();
    for (const auto & ptr : resolved) retained += ptr.retention ? 1 : 0;
    owners.reserve(retained);
    for (const auto & ptr : resolved) {
        if (ptr.retention) owners.push_back(*ptr.retention);
    }
    if (!owners.empty()) {
        retain_handles_until_event(std::move(owners), std::move(event));
    }
}

#ifdef GGML_SYCL_RETAINED_PUBLICATION_TESTING
void fail_next_retained_handle_publication_for_test() {
    g_fail_next_retained_handle_publication.store(true, std::memory_order_release);
}
#endif

void set_graph_retained_handle_sink(std::vector<mem_handle> * sink) {
    // Increment on every attach and detach. A vector address may be reused by a
    // later recording attempt; pointer equality alone must never admit an old
    // ticket into that new graph lifetime.
    ++g_graph_recording_sink.epoch_id;
    if (g_graph_recording_sink.epoch_id == 0) ++g_graph_recording_sink.epoch_id;
    g_graph_recording_sink.token =
        sink ? g_graph_retention_token_counter.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    g_graph_retained_handle_sink   = sink;
    g_graph_recording_sink.scratch = {};
}

mem_handle * graph_recording_scratch_slot() {
    return g_graph_retained_handle_sink ? &g_graph_recording_sink.scratch : nullptr;
}

uint64_t graph_retention_token() {
    return g_graph_recording_sink.token;
}

}  // namespace ggml_sycl

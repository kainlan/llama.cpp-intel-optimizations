// Host probe for the reclaim cases: a real unified_cache on the OpenCL CPU device, registered through
// unified_cache_register_for_queue() with a one-chunk arena, as test-sycl-zone-exact-alloc builds it. It answers
// whether an expert staged into that cache can be retired, held retired by an event-bound lease whose event a host_task
// keeps incomplete, and finalized once the event completes, with its room back in the WEIGHT zone; and where an expert
// staged into a full WEIGHT zone lands. Nothing here touches a GPU (the registration pins the selector to the CPU
// device).
//
// Usage:
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-lazy-reclaim-mock
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu GGML_SYCL_HOST_RESERVE_MB=8 GGML_SYCL_PINNED_CHUNK_MB=4 \
//       ./build/bin/test-sycl-lazy-reclaim-mock --pinned-refusal

#include "alloc-registry.hpp"
#include "ggml-sycl-test.hpp"
#include "ggml.h"
#include "mem-handle.hpp"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"
#include "unified-cache.hpp"

#include <CL/cl.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>

using namespace ggml_sycl;

namespace {

constexpr size_t MOCK_BUDGET  = 320ULL * 1024 * 1024;
constexpr int    MOCK_DEVICE  = 0;
constexpr size_t GRAIN        = tlsf_allocator::block_grain;
constexpr size_t EXPERT_BYTES = 64 * 1024;

int    g_failures     = 0;
size_t g_weight_start = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

#define CHECK_EQ(got, want, msg)                                                                                       \
    do {                                                                                                               \
        const long long got_v_  = (long long) (got);                                                                   \
        const long long want_v_ = (long long) (want);                                                                  \
        if (got_v_ != want_v_) {                                                                                       \
            std::fprintf(stderr, "FAIL: %s:%d: %s (got %lld, want %lld)\n", __FILE__, __LINE__, msg, got_v_, want_v_); \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

// Drains the retained store, waiting for every record. Case teardown only (run_case calls it): a case reads each
// figure right after the step it measures, never after a drain, so a drain cannot hide where the room came back.
void settle() {
    CHECK(drain_retained_handles(true), "settle: the retained store did not drain");
}

// A host_task that runs until open() is called; its event is the incomplete event a lease is bound to. The destructor
// opens it, so no path out of a case leaves the host_task spinning. Every barrier the cache submits on the queue the
// gate runs on waits for the gate while it is closed. A retire's free waits on its entry's last write, not on such a
// barrier, but an owner-backed entry with no recorded write, the optional-layout yield and the oneDNN scratch frees
// still submit one, so a case that needs one of those released while a lease is held must put its gate on a second
// queue.
struct event_gate {
    std::atomic<bool> is_open{ false };
    sycl::event       event;

    explicit event_gate(sycl::queue & queue) {
        event = queue.submit([this](sycl::handler & h) {
            h.host_task([this] {
                while (!is_open.load()) {
                    std::this_thread::yield();
                }
            });
        });
    }

    void open() {
        is_open.store(true);
        event.wait();
    }

    ~event_gate() {
        if (!is_open.load()) {
            open();
        }
    }
};

// The mock's environment, set before anything reads it. A 1 MiB compute and runtime arena keep the zone tail small
// enough for the budget. get_unified_cache_mode() latches GGML_SYCL_UNIFIED_CACHE_MODE on its first call, so a setenv
// after any cache lookup is ignored.
void set_mock_environment() {
    setenv("GGML_SYCL_UNIFIED_CACHE_MODE", "per_device", 1);
    setenv("GGML_SYCL_COMPUTE_ARENA_MB", "1", 1);
    setenv("GGML_SYCL_RUNTIME_ARENA_MB", "1", 1);
    unsetenv("GGML_SYCL_NONFA_ATTN_SCRATCH_MB");
    unsetenv("GGML_SYCL_STRICT_LEASES");
    set_unified_cache_budget(MOCK_BUDGET);
}

// A mock whose arena is one chunk, or an exit that says the precondition did not hold (VOID, never FAIL).
unified_cache * make_mock(sycl::queue & q) {
    const size_t max_alloc = q.get_device().get_info<sycl::info::device::max_mem_alloc_size>();
    if (max_alloc / 100 * 95 < MOCK_BUDGET) {
        std::fprintf(stderr, "VOID: max_mem_alloc_size %zu is below the single-chunk precondition\n", max_alloc);
        std::exit(LLAMA_TEST_EXIT_SKIP);
    }
    unified_cache * cache = unified_cache_register_for_queue(MOCK_DEVICE, q);
    if (cache == nullptr || !cache->arena_active() || cache->zone_capacity(vram_zone_id::WEIGHT) == 0) {
        std::fprintf(stderr, "VOID: the mock cache has no WEIGHT arena, so no reclaim case can be measured\n");
        std::exit(LLAMA_TEST_EXIT_SKIP);
    }
    return cache;
}

ggml_sycl_cache_id make_id(uint64_t aux_id, size_t nbytes) {
    ggml_sycl_cache_id id = {};
    id.valid              = true;
    id.model_id           = 4242;
    id.aux_id             = aux_id;
    id.nbytes             = nbytes;
    id.name_hash          = 4242 ^ aux_id;
    id.type               = GGML_TYPE_F32;
    id.tp_world_size      = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        id.ne[i]          = (i == 0) ? static_cast<int64_t>(nbytes / sizeof(float)) : 1;
        id.tp_local_ne[i] = id.ne[i];
    }
    return id;
}

// A key no earlier case used, so a case never meets another case's published or retired entry.
ggml_sycl_cache_id next_key() {
    static uint64_t next_aux_id = 1;
    return make_id(next_aux_id++, EXPERT_BYTES);
}

// The direct stage every case makes: one EXPERT_BYTES expert in the AOS layout, a plain copy, on `q`.
direct_stage_result stage_expert(unified_cache *            cache,
                                 sycl::queue &              q,
                                 const ggml_sycl_cache_id & key,
                                 const void *               src,
                                 mem_handle *               lease) {
    return cache->direct_stage_expert(key, src, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS, nullptr, nullptr, &q,
                                      lease);
}

// An unregistered EXPERT_BYTES source from sycl::malloc_host, filled with `fill`, freed on every path out of a case.
struct host_source {
    sycl::queue & queue;
    void *        ptr = nullptr;

    host_source(sycl::queue & q, int fill) : queue(q), ptr(sycl::malloc_host(EXPERT_BYTES, q)) {
        if (ptr != nullptr) {
            std::memset(ptr, fill, EXPERT_BYTES);
        }
    }

    ~host_source() {
        if (ptr != nullptr) {
            sycl::free(ptr, queue);
        }
    }

    host_source(const host_source &)             = delete;
    host_source & operator=(const host_source &) = delete;
};

// Fills the WEIGHT zone with zone-exact owners, largest block first, until it has no free byte; `full` says whether it
// got there. The destructor releases every owner.
struct zone_fill {
    std::vector<alloc_owner> owners;
    bool                     full = false;

    explicit zone_fill(unified_cache * cache) {
        while (cache->zone_available(vram_zone_id::WEIGHT) != 0) {
            const size_t want = cache->zone_largest_free(vram_zone_id::WEIGHT) / GRAIN * GRAIN;
            if (want == 0) {
                break;
            }
            allocation_result filler =
                unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, want, GRAIN);
            if (!filler) {
                break;
            }
            owners.push_back(std::move(filler.owner));
        }
        full = cache->zone_available(vram_zone_id::WEIGHT) == 0;
    }

    ~zone_fill() {
        for (alloc_owner & owner : owners) {
            (void) owner.reset();
        }
    }

    zone_fill(const zone_fill &)             = delete;
    zone_fill & operator=(const zone_fill &) = delete;
};

using case_fn = void (*)(unified_cache *, sycl::queue &);

// Runs one case, then settles and checks that it left nothing behind: no retired entry pending, every WEIGHT byte back
// and an empty retained store.
void run_case(const char * name, case_fn fn, unified_cache * cache, sycl::queue & q) {
    char msg[256];
    fn(cache, q);
    settle();
    std::printf("  settled: pending=%zu zone_available=%zu graph-retained handles=%zu\n",
                cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT),
                graph_retained_handle_count());
    std::snprintf(msg, sizeof(msg), "%s: left a retired entry pending", name);
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, msg);
    std::snprintf(msg, sizeof(msg), "%s: did not give every WEIGHT byte back", name);
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), g_weight_start, msg);
    std::snprintf(msg, sizeof(msg), "%s: left a graph-retained handle", name);
    CHECK_EQ(graph_retained_handle_count(), 0, msg);
}

// Brings the deferred-free queue to a known-empty state: waits the queue, runs one deferred-free pass and checks that
// nothing is pending. A case that counts what a pass or a model-scoped reclaim returns calls it first, so it does not
// depend on the case before it having drained the queue.
void drain_deferred_frees(unified_cache * cache, sycl::queue & q, const char * name) {
    q.wait();
    cache->process_deferred_frees_public();
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: a free queued before the case survived a wait and a pass", name);
    CHECK(!cache->has_pending_deferred_frees(), msg);
}

// Stage, hold a lease on an incomplete event, retire, pass, open, drain, pass. The zone's free bytes are printed at
// every step, so the run shows which step gives the room back.
void probe_retired_entry_waits_for_its_lease_event(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert retired under an event-bound lease stays until the event completes:\n");
    host_source src(q, 0x5A);
    CHECK(src.ptr != nullptr, "probe: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }

    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const uint64_t           raw_before   = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
    const ggml_sycl_cache_id key          = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, &lease);
    CHECK(staged.ok && lease.valid(), "probe: direct_stage_expert did not publish a lease");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    const uint64_t raw     = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE) - raw_before;
    const bool     in_zone = cache->vram_owns(staged.ptr);
    std::printf("  staged ptr=%p in_arena=%d zone_available %zu -> %zu raw_device_allocations=%llu\n", staged.ptr,
                in_zone ? 1 : 0, avail_before, cache->zone_available(vram_zone_id::WEIGHT),
                static_cast<unsigned long long>(raw));
    CHECK(in_zone, "probe: the expert was not placed in the arena");
    CHECK_EQ(raw, 0, "probe: the stage made a raw device allocation");

    {
        event_gate g(q);
        retain_handles_until_event({ lease }, g.event);
        lease = {};

        const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "probe");
        std::printf("  retire under a lease on an incomplete event: status=%d pending=%zu\n", static_cast<int>(status),
                    cache->retired_pending_count_for_test());
        CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::DEFERRED),
                 "probe: a retire under a live lease did not defer");
        CHECK_EQ(cache->retired_pending_count_for_test(), 1, "probe: the retire did not count one pending entry");
        cache->process_deferred_frees_public();
        std::printf("  pass under the incomplete event: pending=%zu zone_available=%zu\n",
                    cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT));
        CHECK_EQ(cache->retired_pending_count_for_test(), 1, "probe: a pass reclaimed under an incomplete lease event");
        CHECK(cache->test_retired_index_consistent(), "probe: the retired-key set disagrees with the retired entries");
        CHECK(cache->lookup_expert(key) == nullptr, "probe: the retired entry is still published");
        g.open();
    }
    CHECK(drain_retained_handles(true), "probe: the retained lease did not drain after its event");
    std::printf("  event complete, lease drained, before a pass: pending=%zu zone_available=%zu\n",
                cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT));
    // In this probe only an explicit pass and shutdown run the deferred-free walk (no background thread, and no other
    // cache call the probe makes). So the drain alone gives nothing back: the entry is pending, the room still taken.
    CHECK_EQ(cache->retired_pending_count_for_test(), 1, "probe: the drain finalized the entry without a pass");
    if (in_zone) {
        CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before - EXPERT_BYTES,
                 "probe: the drain gave the room back without a pass");
    }
    // The room comes back in the pass that finalizes the entry: read right after it, with no drain in between.
    cache->process_deferred_frees_public();
    std::printf("  after one pass, no drain: pending=%zu zone_available=%zu\n", cache->retired_pending_count_for_test(),
                cache->zone_available(vram_zone_id::WEIGHT));
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "probe: the pass did not finalize the entry after its event");
    if (in_zone) {
        CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
                 "probe: the pass that finalized the entry did not give its room back");
    }
    CHECK(cache->lookup_expert(key) == nullptr, "probe: the finalized entry is still published");
    CHECK(cache->test_retired_index_consistent(), "probe: the retired-key set disagrees after the finalize");
}

// With the WEIGHT zone held full, an expert stage misses the zone. The probe records which branch served it: a raw
// device allocation outside the arena, the host fallback, or a refusal.
void probe_full_zone_stage(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert staged into a full WEIGHT zone:\n");
    zone_fill fill(cache);
    std::printf("  fill: %zu owners, zone_available=%zu\n", fill.owners.size(),
                cache->zone_available(vram_zone_id::WEIGHT));
    CHECK(fill.full, "full zone: the WEIGHT zone could not be filled");

    host_source src(q, 0x3C);
    CHECK(src.ptr != nullptr, "full zone: malloc_host for the source failed");
    if (!fill.full || !src.ptr) {
        return;
    }
    const uint64_t           raw_before = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
    const ggml_sycl_cache_id key        = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, &lease);
    if (staged.ok) {
        staged.event.wait_and_throw();
    }
    const uint64_t       raw   = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE) - raw_before;
    const weight_entry * entry = cache->lookup_expert(key);
    std::printf(
        "  staged ok=%d ptr=%p vram_owns=%d host_zones_configured=%d raw_device_allocations=%llu "
        "entry_location=%d lease_on_device=%d\n",
        staged.ok ? 1 : 0, staged.ptr, cache->vram_owns(staged.ptr) ? 1 : 0, cache->host_zones_configured() ? 1 : 0,
        static_cast<unsigned long long>(raw), entry ? static_cast<int>(entry->location) : -1,
        lease.valid() && lease.resolve().on_device ? 1 : 0);
    CHECK(staged.ok, "full zone: the stage was refused");
    CHECK(entry != nullptr, "full zone: the stage published no entry");
    lease = {};
    if (!staged.ok) {
        return;
    }
    // With no lease the retire withdraws the entry and finalizes it inside the retire call.
    const expert_retire_status status       = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "probe");
    const size_t               after_retire = cache->retired_pending_count_for_test();
    cache->process_deferred_frees_public();
    std::printf("  retire with no lease: status=%d pending=%zu\n", static_cast<int>(status), after_retire);
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "full zone: a retire with no lease did not withdraw the entry");
    CHECK(cache->lookup_expert(key) == nullptr, "full zone: the retired entry is still published");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "full zone: the retired entry did not finalize");
}

// The raw-allocation gates read the arena's size as the device's whole memory while this lives, so they see no room
// outside the arena and refuse, as a GPU whose memory the arena already holds would. The destructor gives the gates
// the driver's figure back on every path out of a case: it writes 0, not the value it found, because the seam has no
// getter. One per case; do not nest.
struct raw_gate_closed {
    explicit raw_gate_closed(size_t arena_bytes) {
        unified_cache_test_set_raw_gate_device_total(MOCK_DEVICE, arena_bytes);
    }

    ~raw_gate_closed() { unified_cache_test_set_raw_gate_device_total(MOCK_DEVICE, 0); }

    raw_gate_closed(const raw_gate_closed &)             = delete;
    raw_gate_closed & operator=(const raw_gate_closed &) = delete;
};

// The tier the runtime registry gives a pointer, as the stage's source check reads it: the exact lookup first, then
// the row that contains the pointer.
int registry_tier(const void * ptr, alloc_metadata * row) {
    *row                  = alloc_metadata{};
    const alloc_tier tier = query_location(ptr, MOCK_DEVICE).tier;
    if (tier != alloc_tier::UNREGISTERED) {
        (void) unified_lookup_runtime_allocation(ptr, row);
        return static_cast<int>(tier);
    }
    if (unified_lookup_runtime_allocation(ptr, row)) {
        return static_cast<int>(row->tier);
    }
    return static_cast<int>(alloc_tier::UNREGISTERED);
}

// The request the host-fallback cases make for a registered host-pinned source of EXPERT_BYTES: the pinned pool's
// block, with a runtime registry row the stage's source check reads as HOST_PINNED.
alloc_request pinned_source_request(sycl::queue & q) {
    alloc_request req{};
    req.queue                               = &q;
    req.device                              = MOCK_DEVICE;
    req.size                                = EXPERT_BYTES;
    req.alignment                           = 256;
    req.intent.role                         = alloc_role::WEIGHT;
    req.intent.category                     = runtime_category::EXPERT_CACHE;
    req.intent.cohort_id                    = "lazy_reclaim_mock_source";
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    return req;
}

// Stages `src` into the full WEIGHT zone with the raw gate closed, prints where the host fallback put it,
// then retires it with no lease and runs one deferred-free pass. Whatever its tier, the source is copied into a pinned
// block the entry owns: the entry is never the source itself.
void stage_host_fallback(unified_cache * cache, sycl::queue & q, const void * src, const char * what) {
    alloc_metadata src_row;
    const int      src_tier = registry_tier(src, &src_row);
    std::printf("  source %s: ptr=%p tier=%d registry_row=%p+%zu\n", what, src, src_tier, src_row.ptr, src_row.size);

    const uint64_t           raw_before = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
    const ggml_sycl_cache_id key        = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src, &lease);
    const uint64_t           raw    = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE) - raw_before;
    CHECK(staged.ok, "host fallback: the stage was refused");
    if (!staged.ok) {
        std::printf("  staged ok=0 raw_device_allocations=%llu\n", static_cast<unsigned long long>(raw));
        return;
    }
    alloc_metadata       staged_row;
    const int            staged_tier = registry_tier(staged.ptr, &staged_row);
    const weight_entry * entry       = cache->lookup_expert(key);
    uint32_t             in_use      = 0;
    const bool           has_entry   = cache->test_expert_device_entry_in_use(key, &in_use);
    std::printf(
        "  staged ok=1 ptr=%p in_place=%d vram_owns=%d raw_device_allocations=%llu entry_location=%d "
        "staged_tier=%d staged_registry_row=%p+%zu in_use=%u lease_on_device=%d\n",
        staged.ptr, staged.ptr == src ? 1 : 0, cache->vram_owns(staged.ptr) ? 1 : 0,
        static_cast<unsigned long long>(raw), entry ? static_cast<int>(entry->location) : -1, staged_tier,
        staged_row.ptr, staged_row.size, has_entry ? in_use : 0u, lease.valid() && lease.resolve().on_device ? 1 : 0);
    CHECK_EQ(raw, 0, "host fallback: a raw device allocation was made with the gate closed");
    CHECK(!cache->vram_owns(staged.ptr), "host fallback: the expert is in the arena");
    CHECK(entry != nullptr, "host fallback: the stage published no entry");
    CHECK(staged.ptr != src, "host fallback: the entry is the source's own block (in_place=1), not a copy it owns");
    CHECK(entry != nullptr && entry->location == cache_location::HOST_PINNED,
          "host fallback: the entry is not a host-pinned block");

    lease = {};

    // With no lease the retire withdraws the entry and finalizes it inside the retire call, so nothing is pending
    // right after it.
    const expert_retire_status status       = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "probe");
    const size_t               after_retire = cache->retired_pending_count_for_test();
    CHECK_EQ(after_retire, 0, "host fallback: the retire with no lease left the entry pending");
    cache->process_deferred_frees_public();
    const size_t   after_pass = cache->retired_pending_count_for_test();
    const bool     published  = cache->lookup_expert(key) != nullptr;
    alloc_metadata src_after;
    const int      src_tier_after = registry_tier(src, &src_after);
    std::printf(
        "  retire with no lease: status=%d pending=%zu; one pass: pending=%zu published=%d; source tier after=%d "
        "registry_row=%p+%zu\n",
        static_cast<int>(status), after_retire, after_pass, published ? 1 : 0, src_tier_after, src_after.ptr,
        src_after.size);
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "host fallback: a retire with no lease did not withdraw the entry");
    CHECK(!published, "host fallback: the retired entry is still published");
    CHECK_EQ(after_pass, 0, "host fallback: the retired entry did not finalize");
}

// With the WEIGHT zone full and the raw gate closed, an expert stage reaches the host fallback. Two sources, one the
// registry does not know and one it registered as host-pinned, are each copied into a pinned block the entry owns.
void probe_host_fallback_stage(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert staged into a full WEIGHT zone with the raw gate closed:\n");
    zone_fill fill(cache);
    std::printf("  fill: %zu owners, zone_available=%zu host_zones_configured=%d\n", fill.owners.size(),
                cache->zone_available(vram_zone_id::WEIGHT), cache->host_zones_configured() ? 1 : 0);
    CHECK(fill.full, "host fallback: the WEIGHT zone could not be filled");

    host_source plain(q, 0x2D);
    CHECK(plain.ptr != nullptr, "host fallback: malloc_host for the source failed");

    alloc_request     req            = pinned_source_request(q);
    allocation_result registered     = unified_allocate_owner(req);
    void *            registered_ptr = registered ? registered.owner.metadata().ptr : nullptr;
    CHECK(registered_ptr != nullptr, "host fallback: the registered host-pinned source was refused");
    // A second block of the same request, held to the end, as the control for the request made after the entry's
    // release: it shows such a request is served while the source's owner lives, and holding it keeps its
    // block out of the later answer.
    allocation_result control     = unified_allocate_owner(req);
    void *            control_ptr = control ? control.owner.metadata().ptr : nullptr;
    std::printf("  control host-pinned request before any stage: ptr=%p error=%d\n", control_ptr,
                static_cast<int>(control.error));
    CHECK(control_ptr != nullptr, "host fallback: the control host-pinned request was refused");

    if (fill.full) {
        raw_gate_closed closed(cache->arena_total_size());
        if (plain.ptr) {
            stage_host_fallback(cache, q, plain.ptr, "malloc_host");
            // Between the two stages, not inside stage_host_fallback: the next stage must not meet this stage's owner
            // still in the store, and no drain may stand between the entry's release and the reads below.
            CHECK(drain_retained_handles(true), "host fallback: the retained store did not drain after the stage");
        }
        if (registered_ptr) {
            std::memset(registered_ptr, 0x1E, EXPERT_BYTES);
            stage_host_fallback(cache, q, registered_ptr, "registered host-pinned");
        }
    }
    if (registered_ptr) {
        // With the source owner still live: the same owner request the control was served by succeeds, and the pool
        // asked for a block of that size does not return the source's, because the entry copied the source and never
        // released the source's block.
        host_zone_alloc_miss miss   = host_zone_alloc_miss::NONE;
        req.host_zone_miss          = &miss;
        allocation_result probe     = unified_allocate_owner(req);
        void *            probe_ptr = probe ? probe.owner.metadata().ptr : nullptr;
        std::printf("  owner request after the entry's release, source owner live: ptr=%p error=%d miss=%s\n",
                    probe_ptr, static_cast<int>(probe.error), host_zone_alloc_miss_name(miss));
        void * pooled = cache->host_pool_alloc(EXPERT_BYTES, 64);
        std::printf("  pinned pool asked for the source's size, source owner live: ptr=%p is_source_block=%d\n", pooled,
                    pooled == registered_ptr ? 1 : 0);
        CHECK(probe_ptr != nullptr && probe.error == allocation_error::NONE,
              "host fallback: the owner request that worked before the stage failed after the entry's release");
        CHECK(pooled != registered_ptr, "host fallback: the entry's release gave the source's block to the pool");
        // The source's block is its owner's alone, so the owner's reset below frees it once, whatever block the pool
        // returned here; a block the pool returned is freed back.
        CHECK(pooled != nullptr, "host fallback: the pinned pool refused a 64 KiB request from an almost empty chunk");
        if (pooled != nullptr && pooled != registered_ptr) {
            cache->host_pool_free(pooled, EXPERT_BYTES);
        }
        (void) probe.owner.reset();
        (void) registered.owner.reset();
    }
    (void) control.owner.reset();
}

// A registered host-pinned source staged through the host fallback loses its owner while the entry lives. The next
// request of the source's size may be served the source's block and writes over it; the entry must still read the
// source's bytes, which only a block of its own can hold.
void host_fallback_entry_keeps_its_bytes_after_the_source_owner_goes(unified_cache * cache, sycl::queue & q) {
    std::printf("a host-fallback entry keeps its bytes after its host-pinned source's owner goes:\n");
    zone_fill fill(cache);
    CHECK(fill.full, "keeps its bytes: the WEIGHT zone could not be filled");

    const alloc_request req        = pinned_source_request(q);
    allocation_result   source     = unified_allocate_owner(req);
    void *              source_ptr = source ? source.owner.metadata().ptr : nullptr;
    CHECK(source_ptr != nullptr, "keeps its bytes: the registered host-pinned source was refused");
    if (!fill.full || source_ptr == nullptr) {
        return;
    }
    std::memset(source_ptr, 0x1E, EXPERT_BYTES);

    raw_gate_closed          closed(cache->arena_total_size());
    const ggml_sycl_cache_id key = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, source_ptr, &lease);
    CHECK(staged.ok, "keeps its bytes: the stage was refused");
    if (!staged.ok) {
        (void) source.owner.reset();
        return;
    }

    // The source's owner goes first, while the entry and its lease live. A pass lets its release land, so the next
    // request of the source's size can be served the source's block.
    (void) source.owner.reset();
    q.wait();
    cache->process_deferred_frees_public();
    allocation_result next     = unified_allocate_owner(req);
    void *            next_ptr = next ? next.owner.metadata().ptr : nullptr;
    if (next_ptr != nullptr) {
        std::memset(next_ptr, 0x77, EXPERT_BYTES);
    }
    const auto * bytes = static_cast<const unsigned char *>(staged.ptr);
    size_t       kept  = 0;
    for (size_t i = 0; i < EXPERT_BYTES; ++i) {
        kept += bytes[i] == 0x1E ? 1 : 0;
    }
    std::printf(
        "  staged ptr=%p in_place=%d; the next request of the source's size: ptr=%p is_source_block=%d; entry bytes "
        "still 0x1E: %zu of %zu\n",
        staged.ptr, staged.ptr == source_ptr ? 1 : 0, next_ptr, next_ptr == source_ptr ? 1 : 0, kept, EXPERT_BYTES);
    CHECK_EQ(kept, EXPERT_BYTES, "keeps its bytes: the entry's bytes changed after its source's owner went");

    lease = {};

    const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "keeps its bytes");
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "keeps its bytes: a retire with no lease did not withdraw the entry");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "keeps its bytes: the retire left the entry pending");
    (void) next.owner.reset();
}

// A source published by an event the caller passes in deps: the stage's copy must read the source only after that
// event, so the entry holds the bytes the event wrote and not the bytes the source held when the stage was called. The
// event is a gate on a second queue, opened by a thread that first writes the source, since the copy blocks the
// calling thread until it completes. A correct copy cannot read the old bytes here; a copy that ignores deps reads them
// only if it runs within the writer's 200 ms head start, so on a loaded host it can pass. The source contract's deps
// mutant is the check that does not depend on time.
void host_fallback_copy_waits_for_the_source_ready_event(unified_cache * cache, sycl::queue & q) {
    std::printf("a host-fallback copy reads its source only after the source's ready event:\n");
    zone_fill fill(cache);
    CHECK(fill.full, "ready event: the WEIGHT zone could not be filled");

    const alloc_request req        = pinned_source_request(q);
    allocation_result   source     = unified_allocate_owner(req);
    void *              source_ptr = source ? source.owner.metadata().ptr : nullptr;
    CHECK(source_ptr != nullptr, "ready event: the registered host-pinned source was refused");
    if (!fill.full || source_ptr == nullptr) {
        return;
    }
    std::memset(source_ptr, 0x11, EXPERT_BYTES);

    sycl::queue publisher(q.get_context(), q.get_device());
    event_gate  ready(publisher);
    std::thread writer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::memset(source_ptr, 0x3C, EXPERT_BYTES);
        ready.open();
    });

    raw_gate_closed          closed(cache->arena_total_size());
    const ggml_sycl_cache_id key    = next_key();
    direct_stage_result      staged = cache->direct_stage_expert(
        key, source_ptr, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS, nullptr, nullptr, &q, nullptr, { ready.event });
    writer.join();
    ready.event.wait();
    CHECK(staged.ok, "ready event: the stage was refused");
    size_t written = 0;
    if (staged.ok) {
        const auto * bytes = static_cast<const unsigned char *>(staged.ptr);
        for (size_t i = 0; i < EXPERT_BYTES; ++i) {
            written += bytes[i] == 0x3C ? 1 : 0;
        }
    }
    std::printf("  staged ok=%d ptr=%p in_place=%d; entry bytes the ready event wrote (0x3C): %zu of %zu\n",
                staged.ok ? 1 : 0, staged.ptr, staged.ptr == source_ptr ? 1 : 0, written, EXPERT_BYTES);
    CHECK_EQ(written, EXPERT_BYTES, "ready event: the copy read the source before the source's ready event");

    if (staged.ok) {
        const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "ready event");
        CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
                 "ready event: a retire with no lease did not withdraw the entry");
    }
    (void) source.owner.reset();
}

// The case the device runtime-alloc test runs: a host-fallback entry dropped by its tensor layout, with nothing after
// the drop. The drop queues the copy's owner as a deferred free and nothing here runs a pass, so the module shutdown
// at the end of main must release it before it judges what is still live.
void host_fallback_entry_dropped_by_its_layout_leaves_its_free_to_the_shutdown(unified_cache * cache, sycl::queue & q) {
    std::printf("a host-fallback entry dropped by its layout leaves its queued free to the shutdown:\n");
    zone_fill fill(cache);
    CHECK(fill.full, "dropped entry: the WEIGHT zone could not be filled");
    host_source src(q, 0x4B);
    CHECK(src.ptr != nullptr, "dropped entry: malloc_host for the source failed");
    if (!fill.full || src.ptr == nullptr) {
        return;
    }
    raw_gate_closed          closed(cache->arena_total_size());
    const ggml_sycl_cache_id key    = next_key();
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, nullptr);
    const size_t dropped = cache->drop_expert_entries_for_tensor_layout(std::vector<ggml_sycl_cache_id>{ key },
                                                                        GGML_LAYOUT_AOS, "test-sycl-lazy-reclaim-mock");
    std::printf("  staged ok=%d in_place=%d; entries dropped=%zu\n", staged.ok ? 1 : 0, staged.ptr == src.ptr ? 1 : 0,
                dropped);
    CHECK(staged.ok && staged.ptr != src.ptr, "dropped entry: the stage did not copy the source into its own block");
    CHECK_EQ(dropped, 1, "dropped entry: the layout drop did not drop the entry");
}

constexpr size_t PINNED_REFUSAL_POOL_MB = 8;  // GGML_SYCL_HOST_RESERVE_MB in the registration

// With the pinned pool exhausted for the copy, a registered host-pinned source is refused by name, not published in
// place. It runs only under --pinned-refusal, whose registration caps the pinned pool at PINNED_REFUSAL_POOL_MB in
// 4 MiB chunks, so exhausting the pool pins no more than that.
void case_host_fallback_refuses_a_pinned_source_by_name(unified_cache * cache, sycl::queue & q) {
    std::printf("a registered host-pinned source, with the pinned pool exhausted, is refused by name:\n");
    zone_fill  fill(cache);
    const bool full = fill.full;
    CHECK(full, "pinned refusal: the WEIGHT zone could not be filled");

    const alloc_request req            = pinned_source_request(q);
    allocation_result   registered     = unified_allocate_owner(req);
    void *              registered_ptr = registered ? registered.owner.metadata().ptr : nullptr;
    CHECK(registered_ptr != nullptr, "pinned refusal: the registered host-pinned source was refused");

    // Exhaust the pool for the copy. The cap is the most blocks the capped pool can hold, plus one: a pool that has not
    // run out by then is not the capped pool, and the case stops rather than pin more.
    const size_t        cap = PINNED_REFUSAL_POOL_MB * 1024 * 1024 / EXPERT_BYTES + 1;
    std::vector<void *> held;
    bool                exhausted = false;
    while (held.size() < cap) {
        void * p = cache->host_pool_alloc(EXPERT_BYTES, 64);
        if (p == nullptr) {
            exhausted = true;
            break;
        }
        held.push_back(p);
    }
    std::printf("  pinned pool: %zu blocks of %zu bytes held, exhausted=%d\n", held.size(), EXPERT_BYTES,
                exhausted ? 1 : 0);
    CHECK(exhausted, "pinned refusal: the pinned pool did not run out within its capped budget");

    if (full && registered_ptr != nullptr && exhausted) {
        raw_gate_closed closed(cache->arena_total_size());
        std::memset(registered_ptr, 0x4B, EXPERT_BYTES);
        const uint64_t           refusals_before = unified_cache_direct_stage_in_place_refusals();
        const ggml_sycl_cache_id key             = next_key();
        mem_handle               lease;
        direct_stage_result      staged  = stage_expert(cache, q, key, registered_ptr, &lease);
        const uint64_t           refused = unified_cache_direct_stage_in_place_refusals() - refusals_before;
        std::printf("  staged ok=%d ptr=%p in_place=%d in-place refusals counted=%llu\n", staged.ok ? 1 : 0, staged.ptr,
                    staged.ptr == registered_ptr ? 1 : 0, static_cast<unsigned long long>(refused));
        CHECK(!staged.ok, "pinned refusal: the stage was not refused");
        CHECK_EQ(refused, 1, "pinned refusal: the refusal was not counted");
        CHECK(cache->lookup_expert(key) == nullptr, "pinned refusal: an entry was published");
        if (staged.ok) {
            lease = {};
            (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "pinned refusal");
            cache->process_deferred_frees_public();
        }
    }
    for (void * p : held) {
        cache->host_pool_free(p, EXPERT_BYTES);
    }
    (void) registered.owner.reset();
}

// A row of the pointer registry (alloc_registry) over a block the case owns, removed on every path out of the case.
struct pointer_registry_row {
    const void * ptr;

    pointer_registry_row(const void * p, size_t size, alloc_type type) : ptr(p) {
        alloc_registry::instance().register_alloc(p, size, -1, type);
    }

    ~pointer_registry_row() { alloc_registry::instance().unregister_alloc(ptr); }

    pointer_registry_row(const pointer_registry_row &)             = delete;
    pointer_registry_row & operator=(const pointer_registry_row &) = delete;
};

// An incomplete event the cache can be made to depend on, for a case in which the cache submits a barrier behind it.
// event_gate cannot be used there: submitting a barrier whose dependencies reach a host_task event blocks the
// submitting thread until that event completes, so the case would hold itself. This is an OpenCL user event (the mock's
// device is OpenCL), imported as a SYCL event: a backend event the case completes with open(). The two OpenCL entry
// points are looked up in the loader the SYCL OpenCL adapter already loaded, which keeps it loaded. The case does not
// release the user event: the import hands it to the SYCL event. The destructor opens it.
struct user_event_gate {
    using create_fn = cl_event (*)(cl_context, cl_int *);
    using status_fn = cl_int (*)(cl_event, cl_int);

    cl_event    native     = nullptr;
    status_fn   set_status = nullptr;
    bool        is_open    = false;
    sycl::event event;

    explicit user_event_gate(sycl::queue & queue) {
        void * loader = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (loader == nullptr || queue.get_backend() != sycl::backend::opencl) {
            return;
        }
        auto create = reinterpret_cast<create_fn>(dlsym(loader, "clCreateUserEvent"));
        set_status  = reinterpret_cast<status_fn>(dlsym(loader, "clSetUserEventStatus"));
        dlclose(loader);
        if (create == nullptr || set_status == nullptr) {
            return;
        }
        const sycl::context context = queue.get_context();
        cl_int              err     = CL_SUCCESS;

        native = create(sycl::get_native<sycl::backend::opencl>(context), &err);
        if (native == nullptr || err != CL_SUCCESS) {
            native = nullptr;
            return;
        }
        // sycl::make_event<backend::opencl> takes a vector of events in this DPC++ and does not compile for one; this
        // is the exported function it forwards to.
        event = sycl::detail::make_event(reinterpret_cast<ur_native_handle_t>(native), context, sycl::backend::opencl);
    }

    bool valid() const { return native != nullptr; }

    void open() {
        if (native != nullptr && !is_open) {
            is_open = true;
            (void) set_status(native, CL_COMPLETE);
            event.wait();
        }
    }

    ~user_event_gate() { open(); }

    user_event_gate(const user_event_gate &)             = delete;
    user_event_gate & operator=(const user_event_gate &) = delete;
};

// The compute half of a DMA stream's slice: here it only orders behind the slice's copy.
sycl::event dma_slice_after_copy(sycl::queue & queue,
                                 void *,
                                 size_t,
                                 size_t,
                                 const void *,
                                 const std::vector<sycl::event> & deps) {
    return queue.ext_oneapi_submit_barrier(deps);
}

// Whether allocation `alloc_id` still has its runtime registry row at `ptr`. The release that follows the owner's last
// reference erases the row, so this reads the owner's liveness without holding a reference to it.
bool registry_row_live(const void * ptr, uint64_t alloc_id) {
    alloc_metadata row{};
    return unified_lookup_runtime_allocation(ptr, &row) && row.alloc_id == alloc_id;
}

// How many sycl::free calls unified_free_record has made in this process; it counts each one before it makes it.
uint64_t sycl_free_count() {
    uint64_t malloc_frees = 0;
    uint64_t sycl_frees   = 0;
    unified_cache_test_free_branch_counts(&malloc_frees, &sycl_frees);
    return sycl_frees;
}

// A DMA stream's slice copy is held behind a gate while a larger request resizes the one-slot staging pool, which
// queues the old buffer's free, and a deferred-free pass runs. The old buffer the copy writes must keep its owner until
// the copy completes, and lose it once the copy is done.
//
// The mock's staging buffer is a raw device allocation, and the OpenCL CPU runtime's sycl::free of a buffer a pending
// command uses waits for that command. So a pass that drops the last owner while the copy is gated would block on the
// gate this thread holds. The pass runs on a second thread instead, and this thread watches the sycl::free count:
// unified_free_record counts a sycl::free before it calls it, so a count that moves while the copy is gated is the old
// buffer's owner dying (nothing else is queued: the pool has one slot, and the case flushes earlier frees first), and
// a pass that returns with the count unmoved released no owner. Neither outcome depends on timing.
void probe_dma_slice_keeps_its_staging_owner_across_a_resize(unified_cache * cache, sycl::queue & q) {
    std::printf("a DMA slice copy holds its staging buffer's owner across a resize of the pool:\n");
    drain_deferred_frees(cache, q, "dma resize");
    constexpr size_t SLOTS = 1;
    // The source must be one the copy reads directly: an endpoint mem-ops cannot show to be host USM takes its staged
    // copy, which waits on the copy's dependencies on this thread before it submits, so the gate below would hold the
    // case itself, not the copy. A pinned-pool block has a runtime row (the source view's extent) but no row in the
    // pointer registry, and with no host zones its owner does not vouch for it; the case gives it the pointer
    // registry's HOST_PINNED row a tracked pinned allocation carries.
    alloc_request    req{};
    req.queue                               = &q;
    req.device                              = MOCK_DEVICE;
    req.size                                = EXPERT_BYTES;
    req.alignment                           = 256;
    req.intent.role                         = alloc_role::WEIGHT;
    req.intent.category                     = runtime_category::EXPERT_CACHE;
    req.intent.cohort_id                    = "lazy_reclaim_mock_dma_source";
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    allocation_result src                   = unified_allocate_owner(req);
    void *            src_ptr               = src ? src.owner.metadata().ptr : nullptr;
    CHECK(src_ptr != nullptr, "dma resize: the host-pinned source was refused");
    if (!src_ptr) {
        return;
    }
    std::memset(src_ptr, 0x4B, EXPERT_BYTES);
    const pointer_registry_row src_row(src_ptr, EXPERT_BYTES, alloc_type::HOST_PINNED);

    // The slot the stream's slice copies into. The pool's handout is dropped at the end of the block, so the case
    // itself holds no reference to the buffer.
    void *         old_slot = nullptr;
    alloc_metadata old_row{};
    {
        unified_cache::dma_staging_buffers pool{};
        CHECK(cache->get_dma_staging_buffers(EXPERT_BYTES, SLOTS, pool), "dma resize: the staging pool was refused");
        old_slot = pool.count > 0 ? pool.buffers[0] : nullptr;
    }
    const bool registered = old_slot != nullptr && unified_lookup_runtime_allocation(old_slot, &old_row);
    CHECK(registered, "dma resize: the staging buffer has no registry row");
    if (!registered) {
        return;
    }
    cache->process_deferred_frees_public();

    user_event_gate g(q);
    CHECK(g.valid(), "dma resize: no OpenCL user event for the gate");
    if (!g.valid()) {
        return;
    }

    cache_ptr_view view{};
    view.ptr      = src_ptr;
    view.size     = EXPERT_BYTES;
    view.location = cache_location::HOST_PINNED;
    unified_cache::dma_stream_result streamed =
        cache->stream_dma(view, EXPERT_BYTES, EXPERT_BYTES, SLOTS, dma_slice_after_copy, nullptr, { g.event });
    CHECK(streamed.ok && streamed.slices == 1, "dma resize: the stream did not submit its one slice");

    // The new pool's slot: the case releases the pool at its end, because shutdown_unified_cache() refuses while
    // an owner the pool holds is live. The handout is dropped at the end of the block, as above.
    void *         new_slot = nullptr;
    alloc_metadata new_row{};
    bool           resized = false;
    {
        unified_cache::dma_staging_buffers bigger{};
        resized = cache->get_dma_staging_buffers(2 * EXPERT_BYTES, SLOTS, bigger) &&
                  bigger.slice_bytes == 2 * EXPERT_BYTES && bigger.count > 0;
        new_slot = resized ? bigger.buffers[0] : nullptr;
    }
    CHECK(resized, "dma resize: the larger staging pool was refused");
    CHECK(new_slot != nullptr && unified_lookup_runtime_allocation(new_slot, &new_row),
          "dma resize: the larger staging buffer has no registry row");

    const uint64_t    frees_before = sycl_free_count();
    std::atomic<bool> pass_done{ false };
    std::thread       pass([&] {
        cache->process_deferred_frees_public();
        pass_done.store(true);
    });
    while (!pass_done.load() && sycl_free_count() == frees_before) {
        std::this_thread::yield();
    }
    const uint64_t frees_in_pass     = sycl_free_count() - frees_before;
    const bool     freed_while_gated = frees_in_pass != 0;
    if (freed_while_gated) {
        g.open();  // the blocked free waits for the copy
    }
    pass.join();
    const bool live_while_gated = !freed_while_gated && registry_row_live(old_slot, old_row.alloc_id);
    std::printf(
        "  old slot %p alloc_id=%llu: resized=%d, a pass with the copy gated: sycl::free calls %llu, owner live=%d\n",
        old_slot, static_cast<unsigned long long>(old_row.alloc_id), resized ? 1 : 0,
        static_cast<unsigned long long>(frees_in_pass), live_while_gated ? 1 : 0);
    CHECK(live_while_gated, "dma resize: the old staging buffer's owner died while its slice copy was gated");

    g.open();
    if (streamed.ok) {
        streamed.event.wait_and_throw();
    }
    CHECK(drain_retained_handles(true), "dma resize: the retained store did not drain after the copy");
    cache->process_deferred_frees_public();
    const bool live_after = registry_row_live(old_slot, old_row.alloc_id);
    std::printf("  after the copy, a drain and a pass: owner live=%d\n", live_after ? 1 : 0);
    CHECK(!live_after, "dma resize: the old staging buffer's owner outlived its copy");

    // The release queues the pool's free with a complete event (each slice holds its own slot), so a pass drops it.
    cache->release_dma_staging_buffers_for_testing();
    q.wait();
    cache->process_deferred_frees_public();
    CHECK(!registry_row_live(new_slot, new_row.alloc_id), "dma resize: the released staging pool is still live");
}

// What the slice-after-resize case's copy half and compute half share through stream_dma's ctx: the copy half
// resizes the pool and records the new slot, and the compute half waits on the gate.
struct dma_resize_in_copy {
    unified_cache *        cache = nullptr;
    sycl::event            gate;
    mutable void *         new_slot = nullptr;
    mutable alloc_metadata new_row{};
    mutable bool           resized = false;
};

// The copy half for the slice-after-resize case. Before it copies it asks for one slot of twice the slice: the first
// slice's call resizes the two-slot pool, and a later call is handed the resized pool. So every slot it writes is the
// old pool's, whose free the resize queued before any compute half was submitted. It writes the slot through the raw
// pointer, as a caller's copy_fn does.
sycl::event dma_copy_after_a_resize(sycl::queue &                    queue,
                                    void *                           device_slice,
                                    size_t                           slice_bytes,
                                    size_t                           offset_bytes,
                                    const void *                     src_ptr,
                                    size_t                           src_size,
                                    const void *                     ctx,
                                    const std::vector<sycl::event> & deps) {
    CHECK(offset_bytes + slice_bytes <= src_size, "slice after resize: the slice runs past its source");
    const auto * shared = static_cast<const dma_resize_in_copy *>(ctx);
    {
        unified_cache::dma_staging_buffers bigger{};
        shared->resized  = shared->cache->get_dma_staging_buffers(2 * slice_bytes, 1, bigger) && bigger.count == 1;
        shared->new_slot = shared->resized ? bigger.buffers[0] : nullptr;
    }
    if (shared->new_slot != nullptr) {
        (void) unified_lookup_runtime_allocation(shared->new_slot, &shared->new_row);
    }
    return queue.memcpy(device_slice, static_cast<const char *>(src_ptr) + offset_bytes, slice_bytes, deps);
}

// The compute half for the slice-after-resize case: it waits on the gate, so it is still pending when stream_dma
// returns.
sycl::event dma_slice_behind_the_gate(sycl::queue & queue,
                                      void *,
                                      size_t,
                                      size_t,
                                      const void *                     ctx,
                                      const std::vector<sycl::event> & deps) {
    std::vector<sycl::event> gated = deps;
    gated.push_back(static_cast<const dma_resize_in_copy *>(ctx)->gate);
    return queue.ext_oneapi_submit_barrier(gated);
}

// DMA slices whose compute halves are submitted after a resize of the pool has queued the old pool's free. The resize
// runs inside the first slice's copy half, between the stream's handout and its compute submit, where a resize on
// another thread can land. The stream has two slots and two slices, so a slice that held any slot's owner but its own
// would leave the other slot without one. Each compute half waits on the gate, so both are still pending when
// stream_dma returns and its handout's owners go: each old buffer must keep an owner until its slice completes, and
// lose it once it has.
//
// As in the resize case above, a pass that frees a buffer while the gate is closed may block on the OpenCL CPU
// runtime, so the pass runs on a second thread and this thread watches the sycl::free count.
void dma_slice_submitted_after_a_resize_keeps_its_staging_owner(unified_cache * cache, sycl::queue & q) {
    std::printf(
        "a DMA slice submitted after a resize of the pool holds its staging buffer's owner to its own event:\n");
    drain_deferred_frees(cache, q, "slice after resize");
    constexpr size_t SLOTS = 2;
    constexpr size_t SLICE = EXPERT_BYTES / SLOTS;
    host_source      src(q, 0x5A);
    CHECK(src.ptr != nullptr, "slice after resize: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    cache->process_deferred_frees_public();  // nothing queued before the case, so a free in the pass is this case's

    void *         old_slots[SLOTS] = {};
    alloc_metadata old_rows[SLOTS]  = {};
    {
        unified_cache::dma_staging_buffers pool{};
        CHECK(cache->get_dma_staging_buffers(SLICE, SLOTS, pool) && pool.count == SLOTS,
              "slice after resize: the staging pool was refused");
        for (size_t i = 0; i < pool.count && i < SLOTS; ++i) {
            old_slots[i] = pool.buffers[i];
        }
    }
    bool registered = true;
    for (size_t i = 0; i < SLOTS; ++i) {
        registered =
            registered && old_slots[i] != nullptr && unified_lookup_runtime_allocation(old_slots[i], &old_rows[i]);
    }
    CHECK(registered, "slice after resize: the staging buffer has no registry row");
    if (!registered) {
        return;
    }

    user_event_gate g(q);
    CHECK(g.valid(), "slice after resize: no OpenCL user event for the gate");
    if (!g.valid()) {
        return;
    }
    dma_resize_in_copy shared{};
    shared.cache = cache;
    shared.gate  = g.event;
    cache_ptr_view view{};
    view.ptr                                  = src.ptr;
    view.size                                 = EXPERT_BYTES;
    view.location                             = cache_location::HOST_PINNED;
    unified_cache::dma_stream_result streamed = cache->stream_dma(
        view, EXPERT_BYTES, SLICE, SLOTS, dma_slice_behind_the_gate, &shared, {}, dma_copy_after_a_resize);
    CHECK(streamed.ok && streamed.slices == SLOTS, "slice after resize: the stream did not submit one slice per slot");
    CHECK(shared.resized && shared.new_slot != nullptr && shared.new_slot != old_slots[0] &&
              shared.new_slot != old_slots[1],
          "slice after resize: the resize inside the copy half was refused");

    const uint64_t    frees_before = sycl_free_count();
    std::atomic<bool> pass_done{ false };
    std::thread       pass([&] {
        cache->process_deferred_frees_public();
        pass_done.store(true);
    });
    while (!pass_done.load() && sycl_free_count() == frees_before) {
        std::this_thread::yield();
    }
    const uint64_t frees_in_pass     = sycl_free_count() - frees_before;
    const bool     freed_while_gated = frees_in_pass != 0;
    if (freed_while_gated) {
        g.open();  // a blocked free waits for the slice
    }
    pass.join();
    const bool slot_live[SLOTS] = { registry_row_live(old_slots[0], old_rows[0].alloc_id),
                                    registry_row_live(old_slots[1], old_rows[1].alloc_id) };
    const bool live_while_gated = !freed_while_gated && slot_live[0] && slot_live[1];
    std::printf("  old slots %p %p, a pass with the slices gated: sycl::free calls %llu, owners live=%d %d\n",
                old_slots[0], old_slots[1], static_cast<unsigned long long>(frees_in_pass), slot_live[0] ? 1 : 0,
                slot_live[1] ? 1 : 0);
    CHECK(live_while_gated,
          "slice after resize: the old staging buffer's owner died while a slice submitted after the resize was "
          "pending");

    g.open();
    if (streamed.ok) {
        streamed.event.wait_and_throw();
    }
    CHECK(drain_retained_handles(true), "slice after resize: the retained store did not drain after the slice");
    cache->process_deferred_frees_public();
    const bool live_after =
        registry_row_live(old_slots[0], old_rows[0].alloc_id) || registry_row_live(old_slots[1], old_rows[1].alloc_id);
    std::printf("  after the slices, a drain and a pass: an owner live=%d\n", live_after ? 1 : 0);
    CHECK(!live_after, "slice after resize: the old staging buffer's owner outlived its slice");

    cache->release_dma_staging_buffers_for_testing();
    q.wait();
    cache->process_deferred_frees_public();
    CHECK(shared.new_slot == nullptr || !registry_row_live(shared.new_slot, shared.new_row.alloc_id),
          "slice after resize: the released staging pool is still live");
}

// A handout of the staging pool is held while a larger request resizes the one-slot pool. The pointer the handout
// gives for its slot must stay the buffer its own owner holds, not become the resized pool's buffer: a holder reads
// the pointer (a slice kernel's input) while its copy holds the owner, so the two must name one allocation.
void probe_dma_handout_keeps_its_buffers_across_a_resize(unified_cache * cache, sycl::queue & q) {
    std::printf("a DMA staging handout keeps its own buffer pointers across a resize of the pool:\n");
    constexpr size_t SLOTS = 1;
    cache->process_deferred_frees_public();

    void *         held_slot  = nullptr;
    void *         held_owned = nullptr;
    void *         new_slot   = nullptr;
    alloc_metadata held_row{};
    alloc_metadata new_row{};
    {
        unified_cache::dma_staging_buffers held{};
        const bool got = cache->get_dma_staging_buffers(EXPERT_BYTES, SLOTS, held) && held.count == SLOTS &&
                         held.owners.size() == SLOTS && held.owners[0].valid();
        CHECK(got, "dma handout: the staging pool was refused or handed out no owner");
        if (!got) {
            return;
        }
        held_owned = held.owners[0].resolve().ptr;
        CHECK(held_owned != nullptr && unified_lookup_runtime_allocation(held_owned, &held_row),
              "dma handout: the held owner's buffer has no registry row");

        unified_cache::dma_staging_buffers bigger{};

        const bool resized = cache->get_dma_staging_buffers(2 * EXPERT_BYTES, SLOTS, bigger) &&
                             bigger.slice_bytes == 2 * EXPERT_BYTES && bigger.count == SLOTS;
        CHECK(resized, "dma handout: the larger staging pool was refused");
        new_slot = resized ? bigger.buffers[0] : nullptr;
        CHECK(new_slot != nullptr && unified_lookup_runtime_allocation(new_slot, &new_row),
              "dma handout: the larger staging buffer has no registry row");

        held_slot = held.buffers[0];
        std::printf("  held handout: buffers[0]=%p, owners[0] holds %p; resized pool's slot 0 %p\n", held_slot,
                    held_owned, new_slot);
        CHECK(held_slot == held_owned, "dma handout: the held handout's pointer is not the buffer its owner holds");
        CHECK(held_slot != new_slot, "dma handout: the held handout's pointer moved to the resized pool's buffer");
    }

    // Both handouts are gone: a pass drops the old buffer, whose free the resize queued, and the release queues the
    // new pool's free with a complete event, so the pass after it drops that one too.
    q.wait();
    cache->process_deferred_frees_public();
    CHECK(held_owned == nullptr || !registry_row_live(held_owned, held_row.alloc_id),
          "dma handout: the old staging buffer outlived its handout");
    cache->release_dma_staging_buffers_for_testing();
    q.wait();
    cache->process_deferred_frees_public();
    CHECK(new_slot == nullptr || !registry_row_live(new_slot, new_row.alloc_id),
          "dma handout: the released staging pool is still live");
}

// A lease-bag replacement whose publication throws keeps every lease in the bag. Through the private seam, the
// pointer-table lease setter fills a bare extra's bag with two old leases, then replaces them with two new ones: once
// as a control, with no throw, which leaves the new leases alone in the bag; once with the publication of the old
// leases armed to throw, which must leave the old and the new leases in the bag. Each lease owns one WEIGHT block.
void case_lease_bag_replacement_keeps_both_sets_on_a_throw(unified_cache * cache, sycl::queue & q) {
    std::printf("a lease-bag replacement whose publication throws keeps the old and the new leases:\n");
    (void) cache;
    const auto make_lease = []() -> mem_handle {
        allocation_result block = unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, GRAIN, GRAIN);
        return block ? mem_handle::from_owned_alloc(std::move(block.owner)) : mem_handle{};
    };
    const auto holds = [](const std::vector<mem_handle> & bag, const mem_handle & lease) {
        for (const mem_handle & held : bag) {
            if (held.stable_identity_equal(lease)) {
                return true;
            }
        }
        return false;
    };
    for (const bool fail : { false, true }) {
        const std::vector<mem_handle> old_leases = { make_lease(), make_lease() };
        const std::vector<mem_handle> new_leases = { make_lease(), make_lease() };
        bool                          made       = true;
        for (const std::vector<mem_handle> * set : { &old_leases, &new_leases }) {
            for (const mem_handle & lease : *set) {
                made = made && lease.valid();
            }
        }
        CHECK(made, "lease bag: a WEIGHT block for a lease could not be allocated");
        if (!made) {
            return;
        }
        std::vector<mem_handle> bag;
        const bool              threw = test_moe_ptr_table_replace_leases(old_leases, new_leases, q, fail, &bag);
        std::printf("  publication %s: threw=%d bag=%zu\n", fail ? "armed to throw" : "not armed", threw ? 1 : 0,
                    bag.size());
        CHECK_EQ(threw ? 1 : 0, fail ? 1 : 0, "lease bag: the replacement threw unless its publication was armed");
        for (const mem_handle & lease : new_leases) {
            CHECK(holds(bag, lease), "lease bag: a new lease is not in the bag after the replacement");
        }
        for (const mem_handle & lease : old_leases) {
            CHECK(holds(bag, lease) == fail, fail ? "lease bag: an old lease left the bag when its publication threw" :
                                                    "lease bag: an old lease stayed in the bag after the replacement");
        }
        CHECK_EQ(bag.size(), fail ? 4 : 2, "lease bag: the bag's size after the replacement");
    }
}

// Stages one zone-served expert with no lease, waits for its fill and retires it. The finalize inside the retire
// queues the block's owner as a deferred free behind the fill's event, and no pass runs, so the room stays taken.
// Returns the WEIGHT zone's free bytes before the stage, or SIZE_MAX when the setup failed.
size_t queue_a_retired_experts_zone_free(unified_cache * cache, sycl::queue & q, const char * arm) {
    char        msg[192];
    host_source src(q, 0x2D);
    std::snprintf(msg, sizeof(msg), "lazy reclaim %s: malloc_host for the source failed", arm);
    CHECK(src.ptr != nullptr, msg);
    if (!src.ptr) {
        return SIZE_MAX;
    }
    const size_t             before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key    = next_key();
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, nullptr);
    std::snprintf(msg, sizeof(msg), "lazy reclaim %s: the expert was not staged into the WEIGHT zone", arm);
    CHECK(staged.ok && cache->vram_owns(staged.ptr), msg);
    if (!staged.ok) {
        return SIZE_MAX;
    }
    staged.event.wait_and_throw();
    const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, arm);
    std::snprintf(msg, sizeof(msg), "lazy reclaim %s: the retire with no lease did not withdraw the entry", arm);
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN), msg);
    std::snprintf(msg, sizeof(msg), "lazy reclaim %s: the retire gave the room back before the reclaim", arm);
    CHECK(cache->zone_available(vram_zone_id::WEIGHT) < before, msg);
    std::snprintf(msg, sizeof(msg), "lazy reclaim %s: the retire queued no free", arm);
    CHECK(cache->has_pending_deferred_frees(), msg);
    return before;
}

// The three model-scoped reclaims, one per mode.
void reclaim_at_a_model_teardown(unified_cache * cache) {
    (void) cache->release_model_slot(0);
}

void reclaim_at_a_load_boundary(unified_cache * cache) {
    cache->set_live_model_mask(0);  // a dead model's room
    cache->reset_model_weight_entries(weight_reclaim_mode::LOAD_BOUNDARY);
}

void reclaim_at_a_mid_load_replan(unified_cache * cache) {
    cache->reset_model_weight_entries(weight_reclaim_mode::MID_LOAD_REPLAN);
}

// A model-scoped reclaim returns the room queued when it is called, in the same call, in each of its three modes: a
// retired expert's zone free is queued before the call, and no pass runs in between.
void lazy_model_reclaim_returns_its_zone_frees(unified_cache * cache, sycl::queue & q) {
    std::printf("a model-scoped reclaim returns the zone frees queued when it is called, in the same call:\n");
    drain_deferred_frees(cache, q, "lazy reclaim");

    struct reclaim_arm {
        const char * name;
        void (*call)(unified_cache *);
    };

    const reclaim_arm arms[] = {
        { "model-teardown",  reclaim_at_a_model_teardown  },
        { "load-boundary",   reclaim_at_a_load_boundary   },
        { "mid-load-replan", reclaim_at_a_mid_load_replan },
    };
    for (const reclaim_arm & arm : arms) {
        const size_t before = queue_a_retired_experts_zone_free(cache, q, arm.name);
        if (before == SIZE_MAX) {
            continue;
        }
        arm.call(cache);
        const size_t after = cache->zone_available(vram_zone_id::WEIGHT);
        std::printf("  %s: WEIGHT available before the stage %zu, when the call returns %zu\n", arm.name, before,
                    after);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "lazy reclaim %s: the call did not return the zone free queued before it",
                      arm.name);
        CHECK_EQ(after, before, msg);
        cache->process_deferred_frees_public();  // a failed arm leaves its free to this pass, not to the next arm
    }
}

// A direct-staged entry that a model-scoped reclaim erases is released once, through its owner. A copied owner test
// that omitted direct_alloc_owner sent its pointer to a second zone_free after the erase had returned the block.
//
// A direct stage's mirror row holds one lease on its entry, and a load boundary drops the rows only after its scan,
// which refuses a leased entry. So the case first runs a teardown, which drops the rows before its scan and keeps the
// entry (untagged: the mock has no load transaction), and then the load boundary, which erases it.
void model_reclaim_releases_a_direct_staged_block_once(unified_cache * cache, sycl::queue & q) {
    std::printf("a model-scoped reclaim releases a direct-staged expert's block once:\n");
    drain_deferred_frees(cache, q, "release once");
    host_source src(q, 0x3C);
    CHECK(src.ptr != nullptr, "release once: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    direct_stage_result      staged       = stage_expert(cache, q, key, src.ptr, nullptr);
    CHECK(staged.ok && cache->vram_owns(staged.ptr), "release once: the expert was not staged into the WEIGHT zone");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    (void) cache->release_model_slot(0);
    uint32_t in_use = 0;
    CHECK(cache->test_expert_device_entry_in_use(key, &in_use) && in_use == 0,
          "release once: the teardown did not leave the entry unleased in the cache");
    cache->set_live_model_mask(0);
    const uint64_t refusals_before = unified_cache_test_zone_free_refusals();
    cache->reset_model_weight_entries(weight_reclaim_mode::LOAD_BOUNDARY);
    const uint64_t refusals = unified_cache_test_zone_free_refusals() - refusals_before;
    std::printf("  load boundary: zone free refusals %llu, entry kept %d, free queued %d, WEIGHT available %zu (%zu)\n",
                static_cast<unsigned long long>(refusals), cache->test_expert_device_entry_in_use(key, &in_use) ? 1 : 0,
                cache->has_pending_deferred_frees() ? 1 : 0, cache->zone_available(vram_zone_id::WEIGHT), avail_before);
    CHECK_EQ(refusals, 0, "release once: a zone free named the erased entry's pointer after its owner had returned it");
    CHECK(!cache->test_expert_device_entry_in_use(key, &in_use), "release once: the load boundary kept the entry");
    CHECK(!cache->has_pending_deferred_frees(), "release once: a free of the erased entry is still queued");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "release once: the room is not back");
}

// An owner-backed entry that records no write still frees behind a barrier on every queue: ensure_cached's entries
// record their copy only in ready_event, and graph kernels take their pointer through lookup() with no lease, so the
// barrier is their readers' only cover. ensure_cached_alloc, a test seam, publishes such an entry (an owner, no write
// event, no copy). A model-scoped reclaim erases it and returns its owner in the same call, after that barrier.
void model_reclaim_frees_an_entry_with_no_write_behind_a_barrier(unified_cache * cache, sycl::queue & q) {
    std::printf("an owner-backed entry with no recorded write is freed behind a barrier by a model-scoped reclaim:\n");
    drain_deferred_frees(cache, q, "no-write barrier");
    host_source src(q, 0x5A);
    CHECK(src.ptr != nullptr, "no-write barrier: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const ggml_sycl_cache_id key        = next_key();
    bool                     needs_fill = false;
    void * ptr = cache->ensure_cached_alloc(key, src.ptr, EXPERT_BYTES, EXPERT_BYTES, cache_entry_type::DENSE_WEIGHT,
                                            -1, -1, GGML_LAYOUT_AOS, false, &needs_fill);
    CHECK(ptr != nullptr && cache->lookup(key, GGML_LAYOUT_AOS) == ptr,
          "no-write barrier: ensure_cached_alloc published no entry");
    if (!ptr) {
        return;
    }
    const uint64_t before = unified_cache_test_barrier_all_submissions();
    reclaim_at_a_load_boundary(cache);
    const uint64_t barriers = unified_cache_test_barrier_all_submissions() - before;
    const bool     kept     = cache->lookup(key, GGML_LAYOUT_AOS) != nullptr;
    const bool     queued   = cache->has_pending_deferred_frees();
    std::printf("  load boundary: barrier-all submissions %llu, entry kept %d, free queued %d\n",
                static_cast<unsigned long long>(barriers), kept ? 1 : 0, queued ? 1 : 0);
    CHECK(!kept, "no-write barrier: the load boundary kept the entry");
    CHECK_EQ(barriers, 1, "no-write barrier: the erase did not queue the owner behind a barrier on every queue");
    CHECK(!queued, "no-write barrier: the owner, queued behind its barrier, is still queued after the call");
}

// A retire of an expert whose last write is done frees behind no barrier on every queue. The host fallback's owned
// pinned copy is such an expert: the stage waits for its copy, so its entry records a complete write event.
void retire_of_a_host_fallback_expert_submits_no_barrier(unified_cache * cache, sycl::queue & q) {
    std::printf("a retire of an expert with no outstanding write submits no barrier on every queue:\n");
    drain_deferred_frees(cache, q, "no barrier");
    zone_fill   fill(cache);  // hold the WEIGHT zone full so the stage misses it
    host_source src(q, 0x6E);
    CHECK(fill.full, "no barrier: the WEIGHT zone could not be filled");
    CHECK(src.ptr != nullptr, "no barrier: malloc_host for the source failed");
    if (!fill.full || !src.ptr) {
        return;
    }
    const ggml_sycl_cache_id key = next_key();
    direct_stage_result      staged;
    {
        raw_gate_closed closed(cache->arena_total_size());  // else the mock serves the miss from a raw device block
        staged = stage_expert(cache, q, key, src.ptr, nullptr);
    }
    CHECK(staged.ok && !cache->vram_owns(staged.ptr) && staged.ptr != src.ptr,
          "no barrier: the stage did not take the host fallback's owned pinned copy");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    const uint64_t             before = unified_cache_test_barrier_all_submissions();
    const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "no barrier");
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "no barrier: the retire with no lease did not withdraw the entry");
    const bool queued_by_retire = cache->has_pending_deferred_frees();
    cache->process_deferred_frees_public();
    const uint64_t barriers          = unified_cache_test_barrier_all_submissions() - before;
    const bool     queued_after_pass = cache->has_pending_deferred_frees();
    std::printf("  retire and one pass: barrier-all submissions %llu, queued after the retire %d, after the pass %d\n",
                static_cast<unsigned long long>(barriers), queued_by_retire ? 1 : 0, queued_after_pass ? 1 : 0);
    CHECK_EQ(barriers, 0, "no barrier: the retire queued its free behind a barrier on every queue");
    CHECK(queued_by_retire, "no barrier: the retire queued no free, so its barrier count measured no release");
    CHECK(!queued_after_pass, "no barrier: one pass left the retire's free queued: its event did not read complete");
}

// Stages one zone-served expert with no lease, waits for its fill and drains the retained store. The fill's copy
// retains its destination handle, which holds the block's owner, until the background drain worker reaps it after
// the copy's event; a deferred-free pass does not drain that store. Without the drain, the room a pass returns would
// depend on when the worker ran. Returns the expert's pointer, or nullptr when the setup failed (the CHECK names it).
void * stage_a_zone_expert(unified_cache *            cache,
                           sycl::queue &              q,
                           const ggml_sycl_cache_id & key,
                           const void *               src,
                           const char *               name) {
    char                msg[192];
    direct_stage_result staged = stage_expert(cache, q, key, src, nullptr);
    std::snprintf(msg, sizeof(msg), "%s: the expert was not staged into the WEIGHT zone", name);
    CHECK(staged.ok && cache->vram_owns(staged.ptr), msg);
    if (!staged.ok || !cache->vram_owns(staged.ptr)) {
        return nullptr;
    }
    staged.event.wait_and_throw();
    const bool drained = drain_retained_handles(true);
    std::snprintf(msg, sizeof(msg), "%s: the fill's retained handles did not drain", name);
    CHECK(drained, msg);
    return drained ? staged.ptr : nullptr;
}

// A revivable retire withdraws the expert from lookup and keeps its entry, its room and its identity: no finalize, no
// generation bump. A deferred-free pass keeps them too. A default retire of the key and the pass after it release the
// entry, give the room back and bump the generation.
void lazy_revivable_retire_keeps_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a revivable retire keeps its entry and its room through a deferred-free pass:\n");
    drain_deferred_frees(cache, q, "keep");
    host_source src(q, 0x41);
    CHECK(src.ptr != nullptr, "keep: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    if (stage_a_zone_expert(cache, q, key, src.ptr, "keep") == nullptr) {
        return;
    }
    const size_t               avail_staged = cache->zone_available(vram_zone_id::WEIGHT);
    const uint64_t             gen_staged   = cache_generation();
    const expert_retire_status status =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "keep", expert_retire_revival::REVIVABLE);
    bool       retired   = false;
    bool       revivable = false;
    const bool present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf(
        "  revivable retire: status=%d present=%d retired=%d revivable=%d pending=%zu zone_available=%zu "
        "(staged %zu) generation moved=%d\n",
        static_cast<int>(status), present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0,
        cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT), avail_staged,
        cache_generation() != gen_staged ? 1 : 0);
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::DEFERRED),
             "keep: the revivable retire did not keep its entry");
    CHECK(present && retired && revivable, "keep: the kept entry is not there, retired and revivable");
    CHECK_EQ(cache->retired_pending_count_for_test(), 1, "keep: the kept entry is not counted pending");
    CHECK(cache->test_retired_index_consistent(), "keep: the retired-key set disagrees with the kept entry");
    CHECK(cache->lookup_expert(key) == nullptr, "keep: the kept entry is still published");
    CHECK(!cache->test_id_mapping(key, nullptr), "keep: the kept entry's id still maps to it");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_staged,
             "keep: the revivable retire gave its room back");
    CHECK(cache_generation() == gen_staged, "keep: the revivable retire bumped the generation");
    CHECK(cache->has_pending_deferred_frees(), "keep: a kept entry does not read as a pass owed");

    // A pass keeps the room: the entry's block is listed for a re-stage of its key or a zone miss, not released.
    cache->process_deferred_frees_public();
    retired                       = false;
    revivable                     = false;
    const bool present_after_pass = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf(
        "  one pass: present=%d retired=%d revivable=%d pending=%zu zone_available=%zu (staged %zu) generation "
        "moved=%d\n",
        present_after_pass ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0, cache->retired_pending_count_for_test(),
        cache->zone_available(vram_zone_id::WEIGHT), avail_staged, cache_generation() != gen_staged ? 1 : 0);
    CHECK(present_after_pass && retired && revivable, "keep: a pass released the kept entry");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_staged, "keep: a pass gave the kept room back");
    CHECK(cache_generation() == gen_staged, "keep: a pass bumped the generation over a kept entry");

    // A default retire of the key withdraws the mark and takes the block back from the list. Its finalize queues the
    // block's free behind the entry's last write, and one pass gives the room back and bumps the generation.
    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "keep");
    cache->process_deferred_frees_public();
    const bool kept_after_default = cache->test_expert_device_entry_in_use(key, nullptr);
    std::printf(
        "  default retire and one pass: entry kept %d, pending=%zu zone_available=%zu (before the stage %zu) "
        "generation moved=%d\n",
        kept_after_default ? 1 : 0, cache->retired_pending_count_for_test(),
        cache->zone_available(vram_zone_id::WEIGHT), avail_before, cache_generation() != gen_staged ? 1 : 0);
    CHECK(!kept_after_default, "keep: the default retire and a pass did not release the kept entry");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "keep: the release left the entry counted pending");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "keep: the default retire and a pass did not give the room back");
    CHECK(cache_generation() != gen_staged, "keep: the release of the kept entry did not bump the generation");
}

// Another key's retire runs a finalize, which releases each retired entry nothing holds; a kept entry's room is not
// one of them. The pass after it gives back the other key's room only.
void lazy_listed_room_survives_another_keys_retire(unified_cache * cache, sycl::queue & q) {
    std::printf("a kept entry's room survives another key's default retire:\n");
    drain_deferred_frees(cache, q, "another key");
    host_source kept_src(q, 0x45);
    host_source other_src(q, 0x46);
    CHECK(kept_src.ptr != nullptr && other_src.ptr != nullptr, "another key: malloc_host for a source failed");
    if (!kept_src.ptr || !other_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    const ggml_sycl_cache_id other_key    = next_key();
    if (stage_a_zone_expert(cache, q, kept_key, kept_src.ptr, "another key") == nullptr ||
        stage_a_zone_expert(cache, q, other_key, other_src.ptr, "another key") == nullptr) {
        return;
    }
    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "another key", expert_retire_revival::REVIVABLE);
    const size_t               avail_kept = cache->zone_available(vram_zone_id::WEIGHT);
    const expert_retire_status other_status =
        cache->retire_expert_entry_exact(other_key, GGML_LAYOUT_AOS, "another key");
    bool       retired   = false;
    bool       revivable = false;
    const bool present   = cache->test_expert_device_entry_retired(kept_key, &retired, &revivable);
    std::printf("  other key's retire: status=%d, kept entry present=%d retired=%d revivable=%d pending=%zu\n",
                static_cast<int>(other_status), present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0,
                cache->retired_pending_count_for_test());
    CHECK_EQ(static_cast<int>(other_status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "another key: the other key's retire did not withdraw its entry");
    CHECK(present && retired && revivable, "another key: the other key's retire released the kept entry");
    CHECK_EQ(cache->retired_pending_count_for_test(), 1, "another key: the kept entry is not the one entry pending");

    cache->process_deferred_frees_public();
    const size_t avail_pass = cache->zone_available(vram_zone_id::WEIGHT);
    std::printf("  one pass: zone_available=%zu (kept %zu, before the stages %zu)\n", avail_pass, avail_kept,
                avail_before);
    CHECK(avail_pass > avail_kept, "another key: the pass did not give the other key's room back");
    CHECK(avail_pass < avail_before, "another key: the pass gave the kept room back");

    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "another key");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "another key: the default retire and a pass did not give the kept room back");
}

// A second revivable retire of a kept key keeps it. The entry is retired already, so this retire marks nothing, and
// the finalize it runs does not release a listed room: it answers DEFERRED, as the first one did.
void lazy_second_revivable_retire_keeps_the_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a second revivable retire of a kept key keeps its entry and its room:\n");
    drain_deferred_frees(cache, q, "second");
    host_source src(q, 0x48);
    CHECK(src.ptr != nullptr, "second: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    if (stage_a_zone_expert(cache, q, key, src.ptr, "second") == nullptr) {
        return;
    }
    const expert_retire_status first =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "second", expert_retire_revival::REVIVABLE);
    const size_t               avail_kept = cache->zone_available(vram_zone_id::WEIGHT);
    const expert_retire_status again =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "second", expert_retire_revival::REVIVABLE);
    bool       retired   = false;
    bool       revivable = false;
    const bool present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf(
        "  second revivable retire: status=%d (first %d) present=%d retired=%d revivable=%d pending=%zu "
        "zone_available=%zu (kept %zu)\n",
        static_cast<int>(again), static_cast<int>(first), present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0,
        cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT), avail_kept);
    CHECK_EQ(static_cast<int>(first), static_cast<int>(expert_retire_status::DEFERRED),
             "second: the first revivable retire did not keep its entry");
    CHECK_EQ(static_cast<int>(again), static_cast<int>(expert_retire_status::DEFERRED),
             "second: the second revivable retire did not answer DEFERRED");
    CHECK(present && retired && revivable, "second: the second revivable retire released the kept entry");
    CHECK(cache->test_retired_index_consistent(), "second: the retired-key set disagrees after the second retire");

    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "second");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "second: the default retire and a pass did not give the room back");
}

// A revivable retire keeps only a device entry. The host fallback's owned pinned copy, published under the same key,
// is finalized inside the retire as a default retire finalizes it.
void lazy_revivable_retire_does_not_keep_a_host_copy(unified_cache * cache, sycl::queue & q) {
    std::printf("a revivable retire of the host fallback's copy finalizes it at once:\n");
    drain_deferred_frees(cache, q, "host copy");
    zone_fill   fill(cache);  // hold the WEIGHT zone full so the stage misses it
    host_source src(q, 0x43);
    CHECK(fill.full, "host copy: the WEIGHT zone could not be filled");
    CHECK(src.ptr != nullptr, "host copy: malloc_host for the source failed");
    if (!fill.full || !src.ptr) {
        return;
    }
    const ggml_sycl_cache_id key = next_key();
    direct_stage_result      staged;
    {
        raw_gate_closed closed(cache->arena_total_size());  // else the mock serves the miss from a raw device block
        staged = stage_expert(cache, q, key, src.ptr, nullptr);
    }
    CHECK(staged.ok && !cache->vram_owns(staged.ptr) && staged.ptr != src.ptr,
          "host copy: the stage did not take the host fallback's owned pinned copy");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    const expert_retire_status status =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "host copy", expert_retire_revival::REVIVABLE);
    const bool kept = cache->test_expert_device_entry_in_use(key, nullptr);
    std::printf("  revivable retire: status=%d entry kept %d pending=%zu\n", static_cast<int>(status), kept ? 1 : 0,
                cache->retired_pending_count_for_test());
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::WITHDRAWN),
             "host copy: the revivable retire did not withdraw the host copy");
    CHECK(!kept, "host copy: the revivable retire kept the host copy");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "host copy: the host copy is still counted pending");
    cache->process_deferred_frees_public();  // its owner goes back now, not at a later case's pass
}

// A model-scoped reclaim meets a kept entry as it meets any retired one. A teardown keeps it (untagged: the mock has
// no load transaction). A load boundary with no live model, or a mid-load replan, erases it, releases its block once
// through its owner and gives the room back in the same call, with the pending count and the retired-key set in step.
void lazy_model_reclaim_releases_a_kept_entry_once(unified_cache * cache, sycl::queue & q) {
    std::printf("a model-scoped reclaim releases a kept entry once:\n");
    drain_deferred_frees(cache, q, "kept reclaim");

    struct reclaim_arm {
        const char * name;
        void (*call)(unified_cache *);
    };

    const reclaim_arm arms[] = {
        { "load-boundary",   reclaim_at_a_load_boundary   },
        { "mid-load-replan", reclaim_at_a_mid_load_replan },
    };
    for (const reclaim_arm & arm : arms) {
        char        msg[192];
        host_source src(q, 0x44);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: malloc_host for the source failed", arm.name);
        CHECK(src.ptr != nullptr, msg);
        if (!src.ptr) {
            continue;
        }
        const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
        const ggml_sycl_cache_id key          = next_key();
        if (stage_a_zone_expert(cache, q, key, src.ptr, arm.name) == nullptr) {
            continue;
        }
        (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, arm.name, expert_retire_revival::REVIVABLE);
        bool retired   = false;
        bool revivable = false;
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the revivable retire did not keep its entry", arm.name);
        CHECK(cache->test_expert_device_entry_retired(key, &retired, &revivable) && retired && revivable, msg);

        reclaim_at_a_model_teardown(cache);
        retired                   = false;
        revivable                 = false;
        const bool kept_teardown  = cache->test_expert_device_entry_retired(key, &retired, &revivable);
        const bool index_teardown = cache->test_retired_index_consistent();
        std::printf("  %s: after a teardown kept %d retired %d revivable %d pending=%zu index consistent %d\n",
                    arm.name, kept_teardown ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0,
                    cache->retired_pending_count_for_test(), index_teardown ? 1 : 0);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the teardown did not keep the untagged kept entry", arm.name);
        CHECK(kept_teardown && retired && revivable, msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the retired-key set disagrees after the teardown", arm.name);
        CHECK(index_teardown, msg);

        const uint64_t refusals_before = unified_cache_test_zone_free_refusals();
        arm.call(cache);
        const uint64_t refusals = unified_cache_test_zone_free_refusals() - refusals_before;
        const bool     kept     = cache->test_expert_device_entry_in_use(key, nullptr);
        const bool     queued   = cache->has_pending_deferred_frees();
        std::printf(
            "  %s: zone free refusals %llu, entry kept %d, pending=%zu, free queued %d, WEIGHT available %zu "
            "(%zu)\n",
            arm.name, static_cast<unsigned long long>(refusals), kept ? 1 : 0, cache->retired_pending_count_for_test(),
            queued ? 1 : 0, cache->zone_available(vram_zone_id::WEIGHT), avail_before);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the reclaim kept the entry", arm.name);
        CHECK(!kept, msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the erase left the entry counted pending", arm.name);
        CHECK_EQ(cache->retired_pending_count_for_test(), 0, msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the retired-key set disagrees after the erase", arm.name);
        CHECK(cache->test_retired_index_consistent(), msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: a zone free named the block after its owner returned it",
                      arm.name);
        CHECK_EQ(refusals, 0, msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: a free of the erased entry is still queued", arm.name);
        CHECK(!queued, msg);
        std::snprintf(msg, sizeof(msg), "kept reclaim %s: the room did not come back in the call", arm.name);
        CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, msg);
    }
}

// A re-stage of a kept key takes the kept entry back with no copy: the same block, still holding the first stage's
// bytes although the re-stage's source holds others, no new room and no generation bump. The entry is live again,
// with its id mapping, its mirror and the mirror's lease back, and the re-stage's lease on it.
void lazy_rehit_revives_without_copy(unified_cache * cache, sycl::queue & q) {
    std::printf("a re-stage of a kept key revives it with no copy:\n");
    drain_deferred_frees(cache, q, "revive");
    host_source first(q, 0x51);
    host_source second(q, 0x52);  // other bytes: a copy would show them
    CHECK(first.ptr != nullptr && second.ptr != nullptr, "revive: malloc_host for a source failed");
    if (!first.ptr || !second.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    void *                   kept_ptr     = stage_a_zone_expert(cache, q, key, first.ptr, "revive");
    if (kept_ptr == nullptr) {
        return;
    }
    unified_cache_key staged_mapping = {};
    CHECK(cache->test_id_mapping(key, &staged_mapping), "revive: the stage did not map the expert's id");
    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "revive", expert_retire_revival::REVIVABLE);
    const size_t   avail_kept = cache->zone_available(vram_zone_id::WEIGHT);
    const uint64_t gen_kept   = cache_generation();

    mem_handle          lease;
    direct_stage_result again = stage_expert(cache, q, key, second.ptr, &lease);
    unsigned char       byte  = 0;
    if (again.ok) {
        again.event.wait_and_throw();
        q.memcpy(&byte, again.ptr, 1).wait();
    }
    bool                 retired     = true;
    bool                 revivable   = true;
    const bool           present     = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    uint32_t             in_use      = 0;
    const bool           counted     = cache->test_expert_device_entry_in_use(key, &in_use);
    unified_cache_key    mapped      = {};
    const bool           has_mapping = cache->test_id_mapping(key, &mapped);
    const weight_entry * mirror      = cache->lookup_expert(key);
    std::printf(
        "  re-stage: ok=%d same block=%d first byte=0x%02x zone_available=%zu (kept %zu) generation moved=%d "
        "present=%d retired=%d in_use=%u mapped=%d mirrored=%d pending=%zu\n",
        again.ok ? 1 : 0, again.ptr == kept_ptr ? 1 : 0, byte, cache->zone_available(vram_zone_id::WEIGHT), avail_kept,
        cache_generation() != gen_kept ? 1 : 0, present ? 1 : 0, retired ? 1 : 0, in_use, has_mapping ? 1 : 0,
        mirror != nullptr ? 1 : 0, cache->retired_pending_count_for_test());
    CHECK(again.ok && again.ptr == kept_ptr, "revive: the re-stage was not served by the kept entry");
    CHECK(!again.ok || byte == 0x51, "revive: the kept block was written again");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_kept, "revive: the re-stage took new room");
    CHECK(cache_generation() == gen_kept, "revive: the revive bumped the generation");
    CHECK(present && !retired && !revivable,
          "revive: the revived entry is missing, still retired or still marked revivable");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "revive: the revived entry is still counted pending");
    CHECK(cache->test_retired_index_consistent(), "revive: the retired-key set disagrees after the revive");
    CHECK(has_mapping && mapped == staged_mapping,
          "revive: the revived entry's id does not map, or maps to another key than the stage's");
    CHECK(mirror != nullptr && mirror->ptr == kept_ptr, "revive: the revived entry has no mirror naming its block");
    CHECK(counted && in_use == 2, "revive: the revived entry does not hold its mirror's lease and the re-stage's");
    // The revive took the room off the list: a teardown's pass, which releases every listed room, leaves its block.
    q.wait();
    cache->process_deferred_frees_public(unified_cache::reclaim_scope::ALL_READY);
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_kept,
             "revive: a teardown pass released the revived entry's block");

    // The default retire and one pass give the room back, whichever state the re-stage left. A re-stage that copied
    // keeps its block's owner in the retained store until the store drains, and a pass does not drain it.
    lease = {};
    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "revive");
    q.wait();
    CHECK(drain_retained_handles(true), "revive: the re-stage's retained copy did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "revive: the default retire and a pass did not give the room back");
}

// Only a revivable retire is revived. A default retire held by a lease keeps its entry retired, and a re-stage of the
// key is not served by it: it is refused at the publication.
void lazy_restage_does_not_revive_a_default_retire(unified_cache * cache, sycl::queue & q) {
    std::printf("a re-stage does not revive a default-retired entry:\n");
    drain_deferred_frees(cache, q, "no revive");
    host_source src(q, 0x53);
    CHECK(src.ptr != nullptr, "no revive: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, &lease);
    CHECK(staged.ok && lease.valid() && cache->vram_owns(staged.ptr),
          "no revive: the expert was not staged into the WEIGHT zone with a lease");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "no revive");
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::DEFERRED),
             "no revive: a default retire under a lease did not defer");
    direct_stage_result again = stage_expert(cache, q, key, src.ptr, nullptr);
    if (again.ok) {
        again.event.wait_and_throw();
    }
    bool       retired   = false;
    bool       revivable = true;
    const bool present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf("  re-stage: ok=%d same block=%d present=%d retired=%d revivable=%d\n", again.ok ? 1 : 0,
                again.ptr == staged.ptr ? 1 : 0, present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0);
    CHECK(!again.ok, "no revive: a re-stage was served while a default-retired entry sat under its key");
    CHECK(present && retired && !revivable,
          "no revive: the default-retired entry is no longer retired, or is marked revivable");
    lease = {};
    q.wait();
    // Both stages copied, and each copy keeps its block's owner in the retained store, which a pass does not drain.
    CHECK(drain_retained_handles(true), "no revive: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "no revive: a pass did not give the room back");
}

// A teardown's pass releases a kept room its own finalize lists. A revivable retire under a lease keeps its entry
// without listing it; the lease goes with no pass after it, so the teardown pass's finalize is the one that lists the
// room, and the same pass must still give it back and erase the entry.
void lazy_teardown_pass_releases_a_room_its_own_finalize_lists(unified_cache * cache, sycl::queue & q) {
    std::printf("a teardown pass releases a kept room its own finalize lists:\n");
    drain_deferred_frees(cache, q, "teardown pass");
    host_source src(q, 0x55);
    CHECK(src.ptr != nullptr, "teardown pass: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, &lease);
    CHECK(staged.ok && lease.valid() && cache->vram_owns(staged.ptr),
          "teardown pass: the expert was not staged into the WEIGHT zone with a lease");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();
    const expert_retire_status status =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "teardown pass", expert_retire_revival::REVIVABLE);
    CHECK_EQ(static_cast<int>(status), static_cast<int>(expert_retire_status::DEFERRED),
             "teardown pass: the revivable retire under a lease did not defer");

    lease = {};
    q.wait();
    // The stage copied, and the copy keeps its block's owner in the retained store, which a pass does not drain.
    CHECK(drain_retained_handles(true), "teardown pass: the stage's retained copy did not drain");
    // The lease kept the room off the list until now, so the listing below is the teardown pass's own.
    bool listed_before = true;
    CHECK(cache->test_expert_retired_room_listed(key, &listed_before) && !listed_before,
          "teardown pass: the room was listed before the teardown pass");
    cache->process_deferred_frees_public(unified_cache::reclaim_scope::ALL_READY);
    const bool kept_after_pass = cache->test_expert_device_entry_in_use(key, nullptr);
    std::printf("  teardown pass: entry kept %d, pending=%zu zone_available=%zu (before the stage %zu)\n",
                kept_after_pass ? 1 : 0, cache->retired_pending_count_for_test(),
                cache->zone_available(vram_zone_id::WEIGHT), avail_before);
    CHECK(!kept_after_pass, "teardown pass: the pass left the kept entry");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "teardown pass: the pass left the entry counted pending");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "teardown pass: the pass did not give the kept room back");
}

// No re-stage takes back an entry a default retire has withdrawn. A default retire of an entry a revivable retire
// kept, while a lease holds it, withdraws the mark: with the lease gone, a re-stage is refused at the publication, and
// one pass releases the entry and gives the room back.
void lazy_default_retire_unmarks_a_kept_entry(unified_cache * cache, sycl::queue & q) {
    std::printf("a default retire of a kept entry under a lease withdraws its revivable mark:\n");
    drain_deferred_frees(cache, q, "un-mark");
    host_source src(q, 0x54);
    CHECK(src.ptr != nullptr, "un-mark: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id key          = next_key();
    mem_handle               lease;
    direct_stage_result      staged = stage_expert(cache, q, key, src.ptr, &lease);
    CHECK(staged.ok && lease.valid() && cache->vram_owns(staged.ptr),
          "un-mark: the expert was not staged into the WEIGHT zone with a lease");
    if (!staged.ok) {
        return;
    }
    staged.event.wait_and_throw();

    const expert_retire_status kept_status =
        cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "un-mark", expert_retire_revival::REVIVABLE);
    bool retired   = false;
    bool revivable = false;
    bool present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf("  revivable retire: status=%d present=%d retired=%d revivable=%d\n", static_cast<int>(kept_status),
                present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0);
    CHECK_EQ(static_cast<int>(kept_status), static_cast<int>(expert_retire_status::DEFERRED),
             "un-mark: the revivable retire under a lease did not defer");
    CHECK(present && retired && revivable, "un-mark: the revivable retire did not keep its entry");

    // A second retire of the same key, with the default: the lease still holds the entry, so its finalize skips it.
    const expert_retire_status default_status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "un-mark");

    retired   = false;
    revivable = true;
    present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf("  default retire: status=%d present=%d retired=%d revivable=%d\n", static_cast<int>(default_status),
                present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0);
    CHECK_EQ(static_cast<int>(default_status), static_cast<int>(expert_retire_status::DEFERRED),
             "un-mark: a default retire under the lease did not defer");
    CHECK(present && retired, "un-mark: the default retire under the lease did not keep the entry retired");
    CHECK(!revivable, "un-mark: the default retire left the entry marked revivable");

    lease                     = {};
    direct_stage_result again = stage_expert(cache, q, key, src.ptr, nullptr);
    if (again.ok) {
        again.event.wait_and_throw();
    }
    retired   = false;
    revivable = true;
    present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf("  lease dropped, re-stage: ok=%d same block=%d present=%d retired=%d revivable=%d\n", again.ok ? 1 : 0,
                again.ptr == staged.ptr ? 1 : 0, present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0);
    CHECK(!again.ok, "un-mark: a re-stage revived an entry whose last retire was a default one");
    CHECK(present && retired, "un-mark: the refused re-stage left the entry not retired");

    q.wait();
    // Both stages copied, and each copy keeps its block's owner in the retained store, which a pass does not drain.
    CHECK(drain_retained_handles(true), "un-mark: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    const bool kept_after_pass = cache->test_expert_device_entry_in_use(key, nullptr);
    std::printf("  one pass: entry kept %d, pending=%zu zone_available=%zu (before the stage %zu)\n",
                kept_after_pass ? 1 : 0, cache->retired_pending_count_for_test(),
                cache->zone_available(vram_zone_id::WEIGHT), avail_before);
    CHECK(!kept_after_pass, "un-mark: the pass did not release the entry");
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "un-mark: the pass left the entry counted pending");
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "un-mark: the pass did not give the room back");
}

// A fill function that writes the source's bytes as a plain copy would. The stage cannot know what a fill function
// wrote, so it must record none of an entry this fills as the source's bytes.
sycl::event copy_as_a_fill(sycl::queue &                    queue,
                           void *                           dst,
                           size_t                           dst_size,
                           const void *                     src,
                           size_t                           src_size,
                           const void *                     ctx,
                           const std::vector<sycl::event> & deps) {
    (void) ctx;
    return queue.memcpy(dst, src, src_size < dst_size ? src_size : dst_size, deps);
}

// A device entry direct staging publishes records its source by identity: the owner control id of the allocation the
// owner its caller hands holds, where in that allocation the source begins, and how many of the entry's bytes are the
// source's as they were. One expert is staged from a host-pinned allocation of two experts and a lead, SOURCE_LEAD
// bytes past its first expert, and its record read back. The controls: a stage handed no owner records no owner, a
// stage whose fill function wrote the bytes records none of them as verbatim, and a stage handed an owner whose
// allocation does not hold the source records no owner. A re-stage of the first key from another source that the
// same owner holds, handed that owner as S1-PRELOAD hands its mapping, once as a hit and once as a revive, keeps the
// first stage's record, since neither writes the entry's bytes.
void direct_stage_records_its_source_by_identity(unified_cache * cache, sycl::queue & q) {
    std::printf("a direct-staged device entry records its source's owner, offset and verbatim bytes:\n");
    drain_deferred_frees(cache, q, "source record");
    // GGUF aligns tensor data to 32 bytes, so a production source's offset in its owner is no page multiple: the
    // second expert starts this far past EXPERT_BYTES, where an offset a page or a segment rounded would show.
    constexpr size_t SOURCE_LEAD  = 96;
    constexpr size_t SOURCE_BYTES = 2 * EXPERT_BYTES + SOURCE_LEAD;
    alloc_request    req          = pinned_source_request(q);
    req.size                      = SOURCE_BYTES;
    allocation_result block       = unified_allocate_owner(req);
    CHECK(block, "source record: the two-expert host-pinned source was refused");
    if (!block) {
        return;
    }
    const mem_handle owner = mem_handle::from_owned_alloc(std::move(block.owner));
    const uint64_t   id    = owner.owner_control_id();
    alloc_metadata   md{};
    const bool       have_source = id != 0 && owner.owner_metadata(&md) && md.ptr != nullptr && md.size >= SOURCE_BYTES;
    CHECK(have_source, "source record: the source's owner has no control id or no allocation of two experts");
    host_source elsewhere(q, 0x62);
    CHECK(elsewhere.ptr != nullptr, "source record: malloc_host for the other source failed");
    if (!have_source || elsewhere.ptr == nullptr) {
        return;
    }
    std::memset(md.ptr, 0x61, SOURCE_BYTES);
    const unsigned char * const second = static_cast<const unsigned char *>(md.ptr) + EXPERT_BYTES + SOURCE_LEAD;

    // Stages key from src as stage_expert() does, handed src_owner as the source's owner (an empty handle for none)
    // and fill as its fill, and waits for the fill. True when the entry landed in the WEIGHT zone.
    auto stage_from = [&](const ggml_sycl_cache_id & key, const void * src, const mem_handle & src_owner,
                          cache_layout_fill_fn fill) {
        direct_stage_result staged = cache->direct_stage_expert(key, src, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS,
                                                                fill, nullptr, &q, nullptr, {}, src_owner);
        if (staged.ok) {
            staged.event.wait_and_throw();
        }
        return staged.ok && cache->vram_owns(staged.ptr);
    };

    struct source_record {
        bool     present  = false;
        uint64_t id       = 0;
        size_t   offset   = 0;
        size_t   verbatim = 0;
    };

    auto record_of = [&](const char * what, const ggml_sycl_cache_id & key) {
        source_record r;
        r.present = cache->test_expert_device_entry_source(key, &r.id, &r.offset, &r.verbatim);
        std::printf("  %s: present=%d owner=%s offset=%zu verbatim=%zu\n", what, r.present ? 1 : 0,
                    r.id == 0 ? "none" : (r.id == id ? "the source's" : "another"), r.offset, r.verbatim);
        return r;
    };

    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id owned        = next_key();
    const ggml_sycl_cache_id ownerless    = next_key();
    const ggml_sycl_cache_id filled       = next_key();
    const ggml_sycl_cache_id outside      = next_key();
    // One CHECK per stage, so a refused stage is named and the stages after it still run.
    CHECK(stage_from(owned, second, owner, nullptr),
          "source record: the stage from the owner's second expert was refused or missed the WEIGHT zone");
    CHECK(stage_from(ownerless, second, mem_handle(), nullptr),
          "source record: the stage handed no owner was refused or missed the WEIGHT zone");
    CHECK(stage_from(filled, second, owner, copy_as_a_fill),
          "source record: the stage through a fill function was refused or missed the WEIGHT zone");
    CHECK(stage_from(outside, elsewhere.ptr, owner, nullptr),
          "source record: the stage from outside the owner was refused or missed the WEIGHT zone");

    const source_record r_owned = record_of("owner's second expert", owned);
    CHECK(r_owned.present && r_owned.id == id && r_owned.offset == EXPERT_BYTES + SOURCE_LEAD &&
              r_owned.verbatim == EXPERT_BYTES,
          "source record: the stage from the owner's second expert did not record that owner, that offset and every "
          "byte as verbatim");
    const source_record r_ownerless = record_of("no owner", ownerless);
    CHECK(r_ownerless.present && r_ownerless.id == 0 && r_ownerless.offset == 0 && r_ownerless.verbatim == EXPERT_BYTES,
          "source record: a stage handed no owner recorded one, or did not record its plain copy as verbatim");
    const source_record r_filled = record_of("fill function", filled);
    CHECK(r_filled.present && r_filled.id == id && r_filled.offset == EXPERT_BYTES + SOURCE_LEAD &&
              r_filled.verbatim == 0,
          "source record: a stage whose fill function wrote the bytes did not record its owner, or recorded the bytes "
          "as verbatim");
    const source_record r_outside = record_of("owner not holding the source", outside);
    CHECK(r_outside.present && r_outside.id == 0 && r_outside.offset == 0,
          "source record: a stage handed an owner that does not hold the source recorded that owner");

    // The hit: the entry and its bytes stay, and so does what they were copied from. The re-stage hands the owner
    // with a source it holds at another offset (its first bytes), so a hit that recorded its own source would show.
    CHECK(stage_from(owned, md.ptr, owner, nullptr), "source record: the re-stage of a live entry was refused");
    const source_record r_hit = record_of("after a hit from another source", owned);
    CHECK(
        r_hit.present && r_hit.id == id && r_hit.offset == EXPERT_BYTES + SOURCE_LEAD && r_hit.verbatim == EXPERT_BYTES,
        "source record: a hit from another source did not keep the entry's record");

    // The revive: a revivable retire keeps the entry, and the re-stage takes it back with no copy.
    (void) cache->retire_expert_entry_exact(owned, GGML_LAYOUT_AOS, "source record", expert_retire_revival::REVIVABLE);
    CHECK(stage_from(owned, md.ptr, owner, nullptr), "source record: the re-stage of a kept entry was refused");
    bool retired   = true;
    bool revivable = true;
    CHECK(cache->test_expert_device_entry_retired(owned, &retired, &revivable) && !retired && !revivable,
          "source record: the re-stage of a kept entry did not revive it");
    const source_record r_revived = record_of("after a revive from another source", owned);
    CHECK(r_revived.present && r_revived.id == id && r_revived.offset == EXPERT_BYTES + SOURCE_LEAD &&
              r_revived.verbatim == EXPERT_BYTES,
          "source record: a revive from another source did not keep the entry's record");

    // The first four stages copied (the hit and the revive copied nothing), and each copy keeps its block's owner in
    // the retained store, which a pass does not drain.
    for (const ggml_sycl_cache_id & key : { owned, ownerless, filled, outside }) {
        (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "source record");
    }
    q.wait();
    CHECK(drain_retained_handles(true), "source record: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
             "source record: the retires and a pass did not give the room back");
}

// Stages one zone expert and keeps it with a revivable retire, its room listed. False when the setup failed (the CHECK
// names it).
bool stage_a_kept_room(unified_cache *            cache,
                       sycl::queue &              q,
                       const ggml_sycl_cache_id & key,
                       const void *               src,
                       const char *               name) {
    char msg[192];
    if (stage_a_zone_expert(cache, q, key, src, name) == nullptr) {
        return false;
    }
    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, name, expert_retire_revival::REVIVABLE);
    bool listed = false;
    std::snprintf(msg, sizeof(msg), "%s: the revivable retire did not list the kept room", name);
    CHECK(cache->test_expert_retired_room_listed(key, &listed) && listed, msg);
    return listed;
}

// A WEIGHT zone miss takes a kept entry's listed room, which nothing holds, and the stage lands in the zone in the same
// call. The kept entry then holds nothing: a re-stage of its key copies its source afresh into a new block.
void lazy_weight_miss_reclaims_a_kept_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss reclaims a kept entry's room:\n");
    drain_deferred_frees(cache, q, "miss");
    host_source kept_src(q, 0x61);
    host_source new_src(q, 0x62);
    host_source again_src(q, 0x63);  // not the kept block's bytes: a revive would read 0x61
    CHECK(kept_src.ptr != nullptr && new_src.ptr != nullptr && again_src.ptr != nullptr,
          "miss: malloc_host for a source failed");
    if (!kept_src.ptr || !new_src.ptr || !again_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    const ggml_sycl_cache_id new_key      = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "miss")) {
        return;
    }
    {
        // The kept room is the only WEIGHT room a stage can get, and with the raw gate closed the mock cannot serve the
        // miss from a raw device block.
        zone_fill fill(cache);
        CHECK(fill.full, "miss: the WEIGHT zone could not be filled");
        raw_gate_closed     closed(cache->arena_total_size());
        direct_stage_result staged = stage_expert(cache, q, new_key, new_src.ptr, nullptr);
        if (staged.ok) {
            staged.event.wait_and_throw();
        }
        bool listed = true;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        std::printf("  full zone: stage ok=%d in WEIGHT=%d, kept room still listed %d\n", staged.ok ? 1 : 0,
                    staged.ok && cache->vram_owns(staged.ptr) ? 1 : 0, listed ? 1 : 0);
        CHECK(staged.ok && cache->vram_owns(staged.ptr), "miss: the stage did not land in the WEIGHT zone");
        CHECK(!listed, "miss: the kept room is still listed after the miss");
    }

    direct_stage_result again = stage_expert(cache, q, kept_key, again_src.ptr, nullptr);
    unsigned char       byte  = 0;
    if (again.ok) {
        again.event.wait_and_throw();
        q.memcpy(&byte, again.ptr, 1).wait();
    }
    std::printf("  re-stage of the reclaimed key: ok=%d first byte=0x%02x\n", again.ok ? 1 : 0, byte);
    CHECK(again.ok && byte == 0x63, "miss: the re-stage of the reclaimed key did not copy its source afresh");

    (void) cache->retire_expert_entry_exact(new_key, GGML_LAYOUT_AOS, "miss");
    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "miss");
    q.wait();
    CHECK(drain_retained_handles(true), "miss: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "miss: the room did not all come back");
}

// A miss takes only a room whose owner its record holds alone. While a copy record in the retained store holds it
// too, as a fill's does until the store drains it after its copy's event, dropping the record's reference would free
// nothing: the miss leaves the room listed, and the stage takes the path a full zone takes. Once the event completes
// and the store drains, the next miss takes the room.
void lazy_weight_miss_skips_a_shared_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss skips a kept room whose owner another holder shares:\n");
    drain_deferred_frees(cache, q, "shared");
    host_source kept_src(q, 0x64);
    host_source first_src(q, 0x65);
    host_source second_src(q, 0x66);
    CHECK(kept_src.ptr != nullptr && first_src.ptr != nullptr && second_src.ptr != nullptr,
          "shared: malloc_host for a source failed");
    if (!kept_src.ptr || !first_src.ptr || !second_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    const ggml_sycl_cache_id first_key    = next_key();
    const ggml_sycl_cache_id second_key   = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "shared")) {
        return;
    }
    sycl::queue gate_queue(q.get_context(), q.get_device());  // no barrier the cache submits on q waits for the gate
    event_gate  gate(gate_queue);
    CHECK(cache->test_retain_retired_room_owner_until_event(kept_key, gate.event),
          "shared: the kept room's owner could not be retained");
    {
        zone_fill fill(cache);
        CHECK(fill.full, "shared: the WEIGHT zone could not be filled");
        raw_gate_closed     closed(cache->arena_total_size());
        direct_stage_result first = stage_expert(cache, q, first_key, first_src.ptr, nullptr);
        if (first.ok) {
            first.event.wait_and_throw();
        }
        bool listed_shared = false;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed_shared);
        gate.open();
        CHECK(drain_retained_handles(true), "shared: the retained owner did not drain");
        direct_stage_result second = stage_expert(cache, q, second_key, second_src.ptr, nullptr);
        if (second.ok) {
            second.event.wait_and_throw();
        }
        bool listed_after = true;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed_after);
        std::printf(
            "  shared owner: stage in WEIGHT=%d, room listed %d; after the drain: stage in WEIGHT=%d, room listed %d\n",
            first.ok && cache->vram_owns(first.ptr) ? 1 : 0, listed_shared ? 1 : 0,
            second.ok && cache->vram_owns(second.ptr) ? 1 : 0, listed_after ? 1 : 0);
        CHECK(!(first.ok && cache->vram_owns(first.ptr)), "shared: a stage took a room whose owner is shared");
        CHECK(listed_shared, "shared: the miss unlisted a room whose owner is shared");
        CHECK(second.ok && cache->vram_owns(second.ptr), "shared: the miss after the drain did not take the room");
        CHECK(!listed_after, "shared: the room is still listed after the miss that should take it");
    }

    (void) cache->retire_expert_entry_exact(first_key, GGML_LAYOUT_AOS, "shared");
    (void) cache->retire_expert_entry_exact(second_key, GGML_LAYOUT_AOS, "shared");
    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "shared");
    q.wait();
    CHECK(drain_retained_handles(true), "shared: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "shared: the room did not all come back");
}

// KV and WEIGHT share an allocator group, so a KV miss takes a kept WEIGHT room as a WEIGHT miss does. The next pass
// erases what the miss left of the kept entry, with nothing to release, while the KV allocation still holds the room.
void lazy_kv_miss_reclaims_a_kept_weight_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a KV zone miss reclaims a kept WEIGHT room:\n");
    drain_deferred_frees(cache, q, "kv miss");
    host_source kept_src(q, 0x67);
    CHECK(kept_src.ptr != nullptr, "kv miss: malloc_host for the source failed");
    if (!kept_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "kv miss")) {
        return;
    }
    {
        zone_fill fill(cache);
        CHECK(fill.full, "kv miss: the WEIGHT zone could not be filled");
        allocation_result kv = unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::KV, EXPERT_BYTES, GRAIN);
        bool              listed = true;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        std::printf("  full zone: KV allocation ok=%d, kept room still listed %d\n", kv ? 1 : 0, listed ? 1 : 0);
        CHECK(static_cast<bool>(kv), "kv miss: the KV allocation was refused with a kept room listed");
        CHECK(!listed, "kv miss: the kept room is still listed after the KV miss");

        // The pass erases what the miss left of the kept entry and releases nothing: the KV allocation may own the
        // entry's old block now, and a release of the entry would free it under its new owner.
        const size_t avail_full = cache->zone_available(vram_zone_id::WEIGHT);
        cache->process_deferred_frees_public();
        const size_t pending_after_pass = cache->retired_pending_count_for_test();
        const bool   room_unchanged     = cache->zone_available(vram_zone_id::WEIGHT) == avail_full;
        std::printf("  one pass, the KV allocation held: pending=%zu, WEIGHT room unchanged %d\n", pending_after_pass,
                    room_unchanged ? 1 : 0);
        CHECK_EQ(pending_after_pass, 0, "kv miss: the pass did not erase the reclaimed entry");
        CHECK(room_unchanged, "kv miss: the pass gave back room the KV allocation holds");
        if (kv) {
            (void) kv.owner.reset();
        }
    }

    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "kv miss");  // un-marks it if the miss did not
    q.wait();
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "kv miss: the room did not all come back");
}

// Until graph compute orders its own reads against a reclaim, a miss while a graph computes takes no room: a graph may
// read a block through a pointer it resolved with no lease. A guard: it holds before and after the reclaim lands.
void lazy_miss_under_graph_compute_takes_no_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a zone miss while a graph computes takes no kept room:\n");
    drain_deferred_frees(cache, q, "graph");
    host_source kept_src(q, 0x68);
    CHECK(kept_src.ptr != nullptr, "graph: malloc_host for the source failed");
    if (!kept_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "graph")) {
        return;
    }
    {
        zone_fill fill(cache);
        CHECK(fill.full, "graph: the WEIGHT zone could not be filled");
        unified_cache_set_graph_compute_active(true);
        allocation_result weight =
            unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, EXPERT_BYTES, GRAIN);
        unified_cache_set_graph_compute_active(false);
        bool listed = false;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        std::printf("  under graph compute: WEIGHT allocation ok=%d, kept room still listed %d\n", weight ? 1 : 0,
                    listed ? 1 : 0);
        CHECK(!weight, "graph: a WEIGHT allocation under graph compute got a kept room");
        CHECK(listed, "graph: a miss under graph compute took the kept room");
        if (weight) {
            (void) weight.owner.reset();
        }
    }
    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "graph");
    q.wait();
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "graph: the room did not all come back");
}

// Only a KV or WEIGHT miss takes a kept room: they share the allocator group a kept block goes back to. A RUNTIME miss
// with a kept WEIGHT room listed takes nothing, and a re-stage of the room's key still revives it with no copy. A
// guard: it holds before and after the reclaim lands, and it is the negative control of the miss's group check.
void lazy_runtime_miss_leaves_a_kept_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a RUNTIME zone miss leaves a kept WEIGHT room listed:\n");
    drain_deferred_frees(cache, q, "runtime miss");
    host_source kept_src(q, 0x69);
    host_source again_src(q, 0x6a);  // other bytes: a copy would show them
    CHECK(kept_src.ptr != nullptr && again_src.ptr != nullptr, "runtime miss: malloc_host for a source failed");
    if (!kept_src.ptr || !again_src.ptr) {
        return;
    }
    const size_t runtime_capacity = cache->zone_capacity(vram_zone_id::RUNTIME);
    CHECK(runtime_capacity != 0, "runtime miss: the mock has no RUNTIME zone, so no RUNTIME miss reaches the reclaim");
    if (runtime_capacity == 0) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "runtime miss")) {
        return;
    }
    const size_t avail_kept = cache->zone_available(vram_zone_id::WEIGHT);
    {
        // One room more than the zone's free bytes, so no block of it fits, while the free bytes and the kept room
        // together cover it: the miss a reclaim would answer in KV or WEIGHT, whatever the RUNTIME zone holds. Sized
        // from the capacity, the request passes the fit test only while the RUNTIME zone is wholly free.
        allocation_result runtime = unified_cache_zone_allocate_owner(
            MOCK_DEVICE, vram_zone_id::RUNTIME, cache->zone_available(vram_zone_id::RUNTIME) + EXPERT_BYTES, GRAIN);
        bool listed = false;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        const bool unchanged = cache->zone_available(vram_zone_id::WEIGHT) == avail_kept;
        std::printf("  RUNTIME miss: allocation ok=%d, kept room still listed %d, WEIGHT room unchanged %d\n",
                    runtime ? 1 : 0, listed ? 1 : 0, unchanged ? 1 : 0);
        CHECK(!runtime, "runtime miss: a RUNTIME request larger than its zone was placed");
        CHECK(listed, "runtime miss: a RUNTIME miss took the kept WEIGHT room");
        CHECK(unchanged, "runtime miss: a RUNTIME miss gave WEIGHT room back");
        if (runtime) {
            (void) runtime.owner.reset();
        }
    }

    direct_stage_result again = stage_expert(cache, q, kept_key, again_src.ptr, nullptr);
    unsigned char       byte  = 0;
    if (again.ok) {
        again.event.wait_and_throw();
        q.memcpy(&byte, again.ptr, 1).wait();
    }
    std::printf("  re-stage of the kept key: ok=%d first byte=0x%02x\n", again.ok ? 1 : 0, byte);
    CHECK(again.ok && byte == 0x69, "runtime miss: the re-stage of the kept key did not revive it");

    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "runtime miss");
    q.wait();
    CHECK(drain_retained_handles(true), "runtime miss: the stage's retained copy did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "runtime miss: the room did not all come back");
}

// A miss the free bytes and every ready kept room together cannot cover takes no room: it would give the rooms back
// to the zone and still fail, and each kept entry would lose its revive. A guard: it holds before the reclaim lands
// and after, and it is the negative control of the miss's fit test.
void lazy_miss_too_large_to_fit_takes_no_room(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss no kept room can make fit takes none:\n");
    drain_deferred_frees(cache, q, "too large");
    host_source kept_src(q, 0x6b);
    host_source again_src(q, 0x6c);  // other bytes: a copy would show them
    CHECK(kept_src.ptr != nullptr && again_src.ptr != nullptr, "too large: malloc_host for a source failed");
    if (!kept_src.ptr || !again_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id kept_key     = next_key();
    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "too large")) {
        return;
    }
    const size_t avail_kept = cache->zone_available(vram_zone_id::WEIGHT);
    {
        // Larger than the whole arena: neither the free bytes nor the kept room can make it fit.
        allocation_result weight = unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT,
                                                                     cache->arena_total_size() + EXPERT_BYTES, GRAIN);
        bool              listed = false;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        const bool unchanged = cache->zone_available(vram_zone_id::WEIGHT) == avail_kept;
        std::printf("  too large: WEIGHT allocation ok=%d, kept room still listed %d, WEIGHT room unchanged %d\n",
                    weight ? 1 : 0, listed ? 1 : 0, unchanged ? 1 : 0);
        CHECK(!weight, "too large: a WEIGHT request larger than the arena was placed");
        CHECK(listed, "too large: a miss that cannot fit took the kept room");
        CHECK(unchanged, "too large: a miss that cannot fit gave WEIGHT room back");
        if (weight) {
            (void) weight.owner.reset();
        }
    }

    direct_stage_result again = stage_expert(cache, q, kept_key, again_src.ptr, nullptr);
    unsigned char       byte  = 0;
    if (again.ok) {
        again.event.wait_and_throw();
        q.memcpy(&byte, again.ptr, 1).wait();
    }
    std::printf("  too large, re-stage of the kept key: ok=%d first byte=0x%02x\n", again.ok ? 1 : 0, byte);
    CHECK(again.ok && byte == 0x6b, "too large: the re-stage of the kept key did not revive it");

    (void) cache->retire_expert_entry_exact(kept_key, GGML_LAYOUT_AOS, "too large");
    q.wait();
    CHECK(drain_retained_handles(true), "too large: the stage's retained copy did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "too large: the room did not all come back");
}

// A miss takes the oldest ready kept rooms, and only as many as its shortfall needs: with two rooms listed and the zone
// full, a miss of one room's size takes the older room alone. The newer one stays listed, and a re-stage of its key
// revives it with no copy; a re-stage of the older key copies its source afresh. Taking every ready room, or the
// newest first, fails here.
void lazy_miss_takes_the_oldest_room_it_needs(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss takes the oldest kept room and no more:\n");
    drain_deferred_frees(cache, q, "oldest");
    host_source older_src(q, 0x6d);
    host_source newer_src(q, 0x6e);
    host_source new_src(q, 0x6f);
    host_source older_again_src(q, 0x70);  // not the older block's bytes: a revive would read 0x6d
    host_source newer_again_src(q, 0x71);  // other bytes: a copy would show them
    CHECK(older_src.ptr != nullptr && newer_src.ptr != nullptr && new_src.ptr != nullptr &&
              older_again_src.ptr != nullptr && newer_again_src.ptr != nullptr,
          "oldest: malloc_host for a source failed");
    if (!older_src.ptr || !newer_src.ptr || !new_src.ptr || !older_again_src.ptr || !newer_again_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id older_key    = next_key();
    const ggml_sycl_cache_id newer_key    = next_key();
    const ggml_sycl_cache_id new_key      = next_key();
    // Listed in this order, so the older room has the lower sequence.
    if (!stage_a_kept_room(cache, q, older_key, older_src.ptr, "oldest") ||
        !stage_a_kept_room(cache, q, newer_key, newer_src.ptr, "oldest")) {
        return;
    }
    {
        zone_fill fill(cache);
        CHECK(fill.full, "oldest: the WEIGHT zone could not be filled");
        raw_gate_closed     closed(cache->arena_total_size());
        direct_stage_result staged = stage_expert(cache, q, new_key, new_src.ptr, nullptr);
        if (staged.ok) {
            staged.event.wait_and_throw();
        }
        bool older_listed = true;
        bool newer_listed = false;
        (void) cache->test_expert_retired_room_listed(older_key, &older_listed);
        (void) cache->test_expert_retired_room_listed(newer_key, &newer_listed);
        std::printf("  full zone, two kept rooms: stage in WEIGHT=%d, older room listed %d, newer room listed %d\n",
                    staged.ok && cache->vram_owns(staged.ptr) ? 1 : 0, older_listed ? 1 : 0, newer_listed ? 1 : 0);
        CHECK(staged.ok && cache->vram_owns(staged.ptr), "oldest: the stage did not land in the WEIGHT zone");
        CHECK(!older_listed, "oldest: the miss did not take the older kept room");
        CHECK(newer_listed, "oldest: the miss took the newer kept room, which its shortfall did not need");
    }

    direct_stage_result newer_again = stage_expert(cache, q, newer_key, newer_again_src.ptr, nullptr);
    unsigned char       newer_byte  = 0;
    if (newer_again.ok) {
        newer_again.event.wait_and_throw();
        q.memcpy(&newer_byte, newer_again.ptr, 1).wait();
    }
    direct_stage_result older_again = stage_expert(cache, q, older_key, older_again_src.ptr, nullptr);
    unsigned char       older_byte  = 0;
    if (older_again.ok) {
        older_again.event.wait_and_throw();
        q.memcpy(&older_byte, older_again.ptr, 1).wait();
    }
    std::printf("  re-stage of the newer key: ok=%d first byte=0x%02x; of the older key: ok=%d first byte=0x%02x\n",
                newer_again.ok ? 1 : 0, newer_byte, older_again.ok ? 1 : 0, older_byte);
    CHECK(newer_again.ok && newer_byte == 0x6e, "oldest: the re-stage of the newer key did not revive it");
    CHECK(older_again.ok && older_byte == 0x70, "oldest: the re-stage of the older key did not copy its source afresh");

    for (const ggml_sycl_cache_id & key : { new_key, newer_key, older_key }) {
        (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "oldest");
    }
    q.wait();
    CHECK(drain_retained_handles(true), "oldest: the stages' retained copies did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "oldest: the room did not all come back");
}

// A miss whose zone already has part of the request free takes only the rest: with a pad of free bytes right after the
// older of two kept rooms and nothing else free, a request of one room plus the pad takes the older room alone, which
// joins the pad into one block the request fits. A miss that wants the whole request (want = size) takes the newer room
// too, and fails here.
void lazy_miss_takes_only_its_shortfall(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss with free bytes present takes only its shortfall:\n");
    drain_deferred_frees(cache, q, "shortfall");
    host_source older_src(q, 0x75);
    host_source newer_src(q, 0x76);
    CHECK(older_src.ptr != nullptr && newer_src.ptr != nullptr, "shortfall: malloc_host for a source failed");
    if (!older_src.ptr || !newer_src.ptr) {
        return;
    }
    constexpr size_t         PAD_BYTES    = EXPERT_BYTES / 2;  // a whole number of grains, short of one room
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id older_key    = next_key();
    const ggml_sycl_cache_id newer_key    = next_key();
    // The older room, the pad right after it, then the newer room, staged in that order so the older room is listed
    // first.
    char * older_ptr = static_cast<char *>(stage_a_zone_expert(cache, q, older_key, older_src.ptr, "shortfall"));
    if (older_ptr == nullptr) {
        return;
    }
    allocation_result pad = unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, PAD_BYTES, GRAIN);
    CHECK(static_cast<bool>(pad), "shortfall: the pad was refused");
    if (!pad) {
        return;
    }
    const bool pad_adjacent = static_cast<char *>(pad.owner.metadata().ptr) == older_ptr + EXPERT_BYTES;
    CHECK(pad_adjacent, "shortfall: the pad is not right after the older room, so no block can hold the request");
    if (!pad_adjacent || stage_a_zone_expert(cache, q, newer_key, newer_src.ptr, "shortfall") == nullptr) {
        (void) pad.owner.reset();
        (void) cache->retire_expert_entry_exact(older_key, GGML_LAYOUT_AOS, "shortfall");
        q.wait();
        cache->process_deferred_frees_public();
        return;
    }
    (void) cache->retire_expert_entry_exact(older_key, GGML_LAYOUT_AOS, "shortfall", expert_retire_revival::REVIVABLE);
    (void) cache->retire_expert_entry_exact(newer_key, GGML_LAYOUT_AOS, "shortfall", expert_retire_revival::REVIVABLE);
    bool older_listed = false;
    bool newer_listed = false;
    CHECK(cache->test_expert_retired_room_listed(older_key, &older_listed) && older_listed &&
              cache->test_expert_retired_room_listed(newer_key, &newer_listed) && newer_listed,
          "shortfall: the revivable retires did not list both rooms");
    {
        zone_fill fill(cache);
        CHECK(fill.full, "shortfall: the WEIGHT zone could not be filled");
        (void) pad.owner.reset();
        cache->process_deferred_frees_public();  // the listed rooms stay listed through a pass
        const size_t free_bytes = cache->zone_available(vram_zone_id::WEIGHT);
        CHECK_EQ(free_bytes, PAD_BYTES, "shortfall: the pad is not the zone's only free room");
        raw_gate_closed   closed(cache->arena_total_size());
        allocation_result weight =
            unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, EXPERT_BYTES + PAD_BYTES, GRAIN);
        (void) cache->test_expert_retired_room_listed(older_key, &older_listed);
        (void) cache->test_expert_retired_room_listed(newer_key, &newer_listed);
        std::printf("  %zu bytes free, a request of one room plus them: ok=%d, older listed %d, newer listed %d\n",
                    free_bytes, weight ? 1 : 0, older_listed ? 1 : 0, newer_listed ? 1 : 0);
        CHECK(static_cast<bool>(weight), "shortfall: the request was refused with its shortfall listed");
        CHECK(!older_listed, "shortfall: the miss did not take the older kept room");
        CHECK(newer_listed, "shortfall: the miss took the newer kept room, which the free bytes made it not need");
        if (weight) {
            (void) weight.owner.reset();
        }
    }

    for (const ggml_sycl_cache_id & key : { older_key, newer_key }) {
        (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "shortfall");  // un-marks a room still listed
    }
    q.wait();
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "shortfall: the room did not all come back");
}

// A miss that takes a kept room leaves the eviction latch alone, and so does the pass that erases the entry whose room
// it took: no recording names a listed block, so the latch would only turn graph replay and persistent TG off for the
// process at the first miss. The control: a default retire of a zone expert, which the pass releases, still latches.
void lazy_miss_leaves_the_eviction_latch(unified_cache * cache, sycl::queue & q) {
    std::printf("a WEIGHT zone miss that takes a kept room leaves the eviction latch alone:\n");
    drain_deferred_frees(cache, q, "latch");
    host_source control_src(q, 0x72);
    host_source kept_src(q, 0x73);
    host_source new_src(q, 0x74);
    CHECK(control_src.ptr != nullptr && kept_src.ptr != nullptr && new_src.ptr != nullptr,
          "latch: malloc_host for a source failed");
    if (!control_src.ptr || !kept_src.ptr || !new_src.ptr) {
        return;
    }
    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const ggml_sycl_cache_id control_key  = next_key();
    const ggml_sycl_cache_id kept_key     = next_key();
    const ggml_sycl_cache_id new_key      = next_key();
    if (stage_a_zone_expert(cache, q, control_key, control_src.ptr, "latch") == nullptr) {
        return;
    }
    cache->test_reset_evictions_latch();
    (void) cache->retire_expert_entry_exact(control_key, GGML_LAYOUT_AOS, "latch");
    cache->process_deferred_frees_public();
    const bool control_latched = cache->has_evictions();
    std::printf("  control, a default retire and its pass: latched=%d\n", control_latched ? 1 : 0);
    CHECK(control_latched, "latch: a zone expert's release did not latch, so the case cannot see the latch");

    if (!stage_a_kept_room(cache, q, kept_key, kept_src.ptr, "latch")) {
        return;
    }
    cache->test_reset_evictions_latch();
    {
        zone_fill fill(cache);
        CHECK(fill.full, "latch: the WEIGHT zone could not be filled");
        raw_gate_closed     closed(cache->arena_total_size());
        direct_stage_result staged = stage_expert(cache, q, new_key, new_src.ptr, nullptr);
        if (staged.ok) {
            staged.event.wait_and_throw();
        }
        bool listed = true;
        (void) cache->test_expert_retired_room_listed(kept_key, &listed);
        const bool latched = cache->has_evictions();
        std::printf("  full zone: stage in WEIGHT=%d, kept room still listed %d, latched=%d\n",
                    staged.ok && cache->vram_owns(staged.ptr) ? 1 : 0, listed ? 1 : 0, latched ? 1 : 0);
        CHECK(staged.ok && cache->vram_owns(staged.ptr) && !listed, "latch: the miss did not take the kept room");
        CHECK(!latched, "latch: the miss that took a kept room latched has_evictions_");
    }

    // The pass erases the kept entry, whose room the miss took, and releases nothing.
    cache->test_reset_evictions_latch();
    const size_t pending_before = cache->retired_pending_count_for_test();
    cache->process_deferred_frees_public();
    const bool latched_after_pass = cache->has_evictions();
    std::printf("  pass after the miss: pending %zu -> %zu, latched=%d\n", pending_before,
                cache->retired_pending_count_for_test(), latched_after_pass ? 1 : 0);
    CHECK_EQ(cache->retired_pending_count_for_test(), pending_before - 1,
             "latch: the pass did not erase the entry whose room the miss took");
    CHECK(!latched_after_pass, "latch: the erase of the entry whose room a miss took latched has_evictions_");

    (void) cache->retire_expert_entry_exact(new_key, GGML_LAYOUT_AOS, "latch");
    q.wait();
    CHECK(drain_retained_handles(true), "latch: the stage's retained copy did not drain");
    cache->process_deferred_frees_public();
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before, "latch: the room did not all come back");
    cache->test_reset_evictions_latch();
}

// Leaves one kept entry, its room held, for the shutdown, which must release it while the arena is still there, as
// any retired entry's room is released there. Not a run_case case: it leaves the room on purpose.
void leave_a_kept_room_for_the_shutdown(unified_cache * cache, sycl::queue & q) {
    std::printf("a kept entry's room left for the shutdown:\n");
    host_source src(q, 0x49);
    CHECK(src.ptr != nullptr, "shutdown room: malloc_host for the source failed");
    if (!src.ptr) {
        return;
    }
    const ggml_sycl_cache_id key = next_key();
    if (stage_a_zone_expert(cache, q, key, src.ptr, "shutdown room") == nullptr) {
        return;
    }
    // No pass: it would release the frees the cases above leave for the shutdown's own pass.
    (void) cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "shutdown room", expert_retire_revival::REVIVABLE);
    bool       retired   = false;
    bool       revivable = false;
    const bool present   = cache->test_expert_device_entry_retired(key, &retired, &revivable);
    std::printf("  kept for the shutdown: present=%d retired=%d revivable=%d zone_available=%zu (start %zu)\n",
                present ? 1 : 0, retired ? 1 : 0, revivable ? 1 : 0, cache->zone_available(vram_zone_id::WEIGHT),
                g_weight_start);
    CHECK(present && retired && revivable, "shutdown room: the revivable retire did not keep its entry");
}

}  // namespace

int main(int argc, char ** argv) {
    // A bare run must not reach a GPU: a plain setenv() here is too late (oneCCL makes libsycl memoize the selector
    // before main()), so this re-execs; under ctest the registration already sets it.
    sycl_test_selector_fallback(argv, "opencl:cpu");
    // Line-buffered under a pipe too (ctest), so each reading lands next to any FAIL line and survives an abort.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::optional<sycl::queue> cpu_queue;
    try {
        cpu_queue.emplace(sycl::cpu_selector_v);
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "SKIP: no OpenCL CPU device (%s)\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    }
    sycl::queue & q = *cpu_queue;

    set_mock_environment();
    unified_cache * cache = make_mock(q);
    std::printf("mock: arena %zu bytes, WEIGHT capacity %zu, available %zu\n", cache->arena_total_size(),
                cache->zone_capacity(vram_zone_id::WEIGHT), cache->zone_available(vram_zone_id::WEIGHT));
    g_weight_start = cache->zone_available(vram_zone_id::WEIGHT);

    // The capped pinned pool this mode's registration sets up serves this case alone.
    if (argc > 1 && std::strcmp(argv[1], "--pinned-refusal") == 0) {
        run_case("pinned refusal", case_host_fallback_refuses_a_pinned_source_by_name, cache, q);
        CHECK(shutdown_unified_cache(), "the cache did not shut down");
        if (g_failures != 0) {
            std::fprintf(stderr, "test-sycl-lazy-reclaim-mock --pinned-refusal: %d failure(s)\n", g_failures);
            return 1;
        }
        std::printf("test-sycl-lazy-reclaim-mock --pinned-refusal: all ok\n");
        return 0;
    }

    run_case("lease event", probe_retired_entry_waits_for_its_lease_event, cache, q);
    run_case("full zone", probe_full_zone_stage, cache, q);
    run_case("dma resize", probe_dma_slice_keeps_its_staging_owner_across_a_resize, cache, q);
    run_case("dma handout", probe_dma_handout_keeps_its_buffers_across_a_resize, cache, q);
    run_case("dma slice after resize", dma_slice_submitted_after_a_resize_keeps_its_staging_owner, cache, q);
    run_case("lazy model reclaim", lazy_model_reclaim_returns_its_zone_frees, cache, q);
    run_case("release once", model_reclaim_releases_a_direct_staged_block_once, cache, q);
    run_case("no-write barrier", model_reclaim_frees_an_entry_with_no_write_behind_a_barrier, cache, q);
    run_case("no barrier", retire_of_a_host_fallback_expert_submits_no_barrier, cache, q);
    // The fallback copies every source into an owned pinned block, so this case releases only what it owns. It runs a
    // deferred-free pass, so it stays above the last case.
    run_case("host fallback", probe_host_fallback_stage, cache, q);
    run_case("host fallback keeps its bytes", host_fallback_entry_keeps_its_bytes_after_the_source_owner_goes, cache,
             q);
    run_case("host fallback ready event", host_fallback_copy_waits_for_the_source_ready_event, cache, q);
    run_case("lease bag", case_lease_bag_replacement_keeps_both_sets_on_a_throw, cache, q);
    // Each runs a deferred-free pass or a model-scoped reclaim, so they stay above the last case.
    run_case("revivable keep", lazy_revivable_retire_keeps_room, cache, q);
    run_case("kept room and another key", lazy_listed_room_survives_another_keys_retire, cache, q);
    run_case("second revivable retire", lazy_second_revivable_retire_keeps_the_room, cache, q);
    run_case("revivable host copy", lazy_revivable_retire_does_not_keep_a_host_copy, cache, q);
    run_case("revivable model reclaim", lazy_model_reclaim_releases_a_kept_entry_once, cache, q);
    run_case("revive", lazy_rehit_revives_without_copy, cache, q);
    run_case("no revive", lazy_restage_does_not_revive_a_default_retire, cache, q);
    run_case("teardown pass lists and releases", lazy_teardown_pass_releases_a_room_its_own_finalize_lists, cache, q);
    run_case("default retire un-marks", lazy_default_retire_unmarks_a_kept_entry, cache, q);
    run_case("source record", direct_stage_records_its_source_by_identity, cache, q);
    run_case("WEIGHT miss reclaims", lazy_weight_miss_reclaims_a_kept_room, cache, q);
    run_case("WEIGHT miss skips a shared room", lazy_weight_miss_skips_a_shared_room, cache, q);
    run_case("KV miss reclaims", lazy_kv_miss_reclaims_a_kept_weight_room, cache, q);
    run_case("miss under graph compute", lazy_miss_under_graph_compute_takes_no_room, cache, q);
    run_case("RUNTIME miss leaves a kept room", lazy_runtime_miss_leaves_a_kept_room, cache, q);
    run_case("too large a miss takes no room", lazy_miss_too_large_to_fit_takes_no_room, cache, q);
    run_case("a miss takes the oldest room it needs", lazy_miss_takes_the_oldest_room_it_needs, cache, q);
    run_case("a miss takes only its shortfall", lazy_miss_takes_only_its_shortfall, cache, q);
    run_case("a miss leaves the eviction latch", lazy_miss_leaves_the_eviction_latch, cache, q);
    // Last: a later case's deferred-free pass would release the queued frees the cases above leave for the shutdown.
    run_case("host fallback dropped", host_fallback_entry_dropped_by_its_layout_leaves_its_free_to_the_shutdown, cache,
             q);
    std::printf("end: WEIGHT available %zu (start %zu), retired pending %zu, graph-retained handles %zu\n",
                cache->zone_available(vram_zone_id::WEIGHT), g_weight_start, cache->retired_pending_count_for_test(),
                graph_retained_handle_count());
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), g_weight_start,
             "end: the WEIGHT zone did not get every byte back");

    // The cases above leave queued frees and no pass runs after them, so the shutdown's pre-census pass must release
    // them before its census; with none queued here, that pass would go unexercised.
    CHECK(cache->has_pending_deferred_frees(),
          "end: no queued free reaches the shutdown, so its pre-census pass is not exercised");
    // After the end figure, which it would lower, and after the check above, which a kept entry would pass on its own
    // (it counts as a pass owed): the shutdown below must release this room before its arena goes.
    leave_a_kept_room_for_the_shutdown(cache, q);
    const bool shut  = shutdown_unified_cache();
    const bool clean = unified_cache_shutdown_state_clean();
    uint64_t   census[4];
    const bool census_ok = unified_cache_shutdown_owner_census_for_test(census);
    std::printf(
        "shutdown: returned %d, state clean %d, census ok %d: caches %llu, active arenas %llu, live arena chunks %llu, "
        "shared-context queues %llu\n",
        shut ? 1 : 0, clean ? 1 : 0, census_ok ? 1 : 0, static_cast<unsigned long long>(census[0]),
        static_cast<unsigned long long>(census[1]), static_cast<unsigned long long>(census[2]),
        static_cast<unsigned long long>(census[3]));
    CHECK(shut, "the cache did not shut down");

    if (g_failures != 0) {
        std::fprintf(stderr, "test-sycl-lazy-reclaim-mock: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-sycl-lazy-reclaim-mock: all ok\n");
    return 0;
}

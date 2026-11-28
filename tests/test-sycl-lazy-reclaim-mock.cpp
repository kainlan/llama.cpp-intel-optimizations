// Host probe for the reclaim cases: a real unified_cache on the OpenCL CPU device, registered through
// unified_cache_register_for_queue() with a one-chunk arena, as test-sycl-zone-exact-alloc builds it. It answers
// whether an expert staged into that cache can be retired, held retired by an event-bound lease whose event a host_task
// keeps incomplete, and finalized once the event completes, with its room back in the WEIGHT zone; and where an expert
// staged into a full WEIGHT zone lands. Nothing here touches a GPU (the registration pins the selector to the CPU
// device).
//
// Usage:
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-lazy-reclaim-mock

#include "ggml.h"
#include "mem-handle.hpp"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"
#include "unified-cache.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>

using namespace ggml_sycl;

namespace {

constexpr size_t MOCK_BUDGET  = 320ULL * 1024 * 1024;
constexpr int    MOCK_DEVICE  = 0;
constexpr size_t GRAIN        = tlsf_allocator::block_grain;
constexpr size_t EXPERT_BYTES = 64 * 1024;

int g_failures = 0;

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

// A freed zone block can be held by a retained reference until the drain worker sees it; settle that before a
// figure is read, so a check reads the zone and not the worker's timing.
void settle() {
    (void) drain_retained_handles(true);
}

// A host_task on the CPU device that runs until open() is called. The destructor opens it, so no path out of a case
// leaves the host_task spinning.
struct gate {
    sycl::queue &     queue;
    std::atomic<bool> is_open{ false };
    sycl::event       event;

    explicit gate(sycl::queue & q) : queue(q) {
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

    ~gate() {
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

// Stage, hold a lease on an incomplete event, retire, pass, open, drain, pass. The zone's free bytes are printed at
// every step, so the run shows which step gives the room back.
void probe_retired_entry_waits_for_its_lease_event(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert retired under an event-bound lease stays until the event completes:\n");
    void * src = sycl::malloc_host(EXPERT_BYTES, q);
    CHECK(src != nullptr, "probe: malloc_host for the source failed");
    if (!src) {
        return;
    }
    std::memset(src, 0x5A, EXPERT_BYTES);

    const size_t             avail_before = cache->zone_available(vram_zone_id::WEIGHT);
    const uint64_t           raw_before   = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
    const ggml_sycl_cache_id key          = make_id(1, EXPERT_BYTES);
    mem_handle               lease;
    direct_stage_result      staged =
        cache->direct_stage_expert(key, src, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS, nullptr, nullptr, &q, &lease);
    CHECK(staged.ok && lease.valid(), "probe: direct_stage_expert did not publish a lease");
    if (!staged.ok) {
        sycl::free(src, q);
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
        gate g(q);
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

        // A drain that does not wait leaves the lease in the store while its event is incomplete, so the next pass
        // still finds the entry leased.
        (void) drain_retained_handles(false);
        cache->process_deferred_frees_public();
        std::printf("  non-waiting drain and a pass under the incomplete event: pending=%zu zone_available=%zu\n",
                    cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT));
        CHECK_EQ(cache->retired_pending_count_for_test(), 1,
                 "probe: a non-waiting drain released a lease whose event is incomplete");
        g.open();
    }
    CHECK(drain_retained_handles(true), "probe: the retained lease did not drain after its event");
    std::printf("  event complete, lease drained, before a pass: pending=%zu zone_available=%zu\n",
                cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT));
    cache->process_deferred_frees_public();
    std::printf("  after one pass, no drain: pending=%zu zone_available=%zu\n", cache->retired_pending_count_for_test(),
                cache->zone_available(vram_zone_id::WEIGHT));
    settle();
    std::printf("  after a further drain: pending=%zu zone_available=%zu (before stage %zu)\n",
                cache->retired_pending_count_for_test(), cache->zone_available(vram_zone_id::WEIGHT), avail_before);
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "probe: the retired entry did not finalize after its event");
    CHECK(cache->lookup_expert(key) == nullptr, "probe: the finalized entry is still published");
    CHECK(cache->test_retired_index_consistent(), "probe: the retired-key set disagrees after the finalize");
    if (in_zone) {
        CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), avail_before,
                 "probe: the zone did not get its room back");
    }
    sycl::free(src, q);
}

// Fills the WEIGHT zone with zone-exact owners, largest block first, until it has no free byte. False when the zone
// cannot be brought to that state.
bool fill_zone(unified_cache * cache, std::vector<alloc_owner> * fill) {
    while (cache->zone_available(vram_zone_id::WEIGHT) != 0) {
        const size_t want = cache->zone_largest_free(vram_zone_id::WEIGHT) / GRAIN * GRAIN;
        if (want == 0) {
            break;
        }
        allocation_result filler = unified_cache_zone_allocate_owner(MOCK_DEVICE, vram_zone_id::WEIGHT, want, GRAIN);
        if (!filler) {
            break;
        }
        fill->push_back(std::move(filler.owner));
    }
    return cache->zone_available(vram_zone_id::WEIGHT) == 0;
}

// With the WEIGHT zone held full, an expert stage misses the zone. The probe records which branch served it: a raw
// device allocation outside the arena, the host fallback, or a refusal.
void probe_full_zone_stage(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert staged into a full WEIGHT zone:\n");
    std::vector<alloc_owner> fill;
    const bool               full = fill_zone(cache, &fill);
    std::printf("  fill: %zu owners, zone_available=%zu\n", fill.size(), cache->zone_available(vram_zone_id::WEIGHT));
    CHECK(full, "full zone: the WEIGHT zone could not be filled");

    void * src = sycl::malloc_host(EXPERT_BYTES, q);
    CHECK(src != nullptr, "full zone: malloc_host for the source failed");
    if (full && src) {
        std::memset(src, 0x3C, EXPERT_BYTES);
        const uint64_t           raw_before = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
        const ggml_sycl_cache_id key        = make_id(2, EXPERT_BYTES);
        mem_handle               lease;
        direct_stage_result staged = cache->direct_stage_expert(key, src, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS,
                                                                nullptr, nullptr, &q, &lease);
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
        lease = {};
        if (staged.ok) {
            const expert_retire_status status = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "probe");
            cache->process_deferred_frees_public();
            settle();
            std::printf("  retire with no lease: status=%d pending=%zu\n", static_cast<int>(status),
                        cache->retired_pending_count_for_test());
            CHECK_EQ(cache->retired_pending_count_for_test(), 0, "full zone: the retired entry did not finalize");
        }
    }
    for (alloc_owner & owner : fill) {
        (void) owner.reset();
    }
    fill.clear();
    settle();
    if (src) {
        sycl::free(src, q);
    }
}

// The raw-allocation gates read the arena's size as the device's whole memory while this lives, so they see no room
// outside the arena and refuse, as a GPU whose memory the arena already holds would. The destructor gives the gates
// the driver's figure back on every path out of a case.
struct raw_gate_closed {
    explicit raw_gate_closed(size_t arena_bytes) {
        unified_cache_test_set_raw_gate_device_total(MOCK_DEVICE, arena_bytes);
    }

    ~raw_gate_closed() { unified_cache_test_set_raw_gate_device_total(MOCK_DEVICE, 0); }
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

// Stages `src` into the full WEIGHT zone with the raw gate closed, prints which branch of the host fallback served it,
// then retires it with no lease and runs one deferred-free pass.
void stage_host_fallback(unified_cache * cache, sycl::queue & q, uint64_t aux_id, const void * src, const char * what) {
    alloc_metadata src_row;
    const int      src_tier = registry_tier(src, &src_row);
    std::printf("  source %s: ptr=%p tier=%d registry_row=%p+%zu\n", what, src, src_tier, src_row.ptr, src_row.size);

    const uint64_t           raw_before = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE);
    const ggml_sycl_cache_id key        = make_id(aux_id, EXPERT_BYTES);
    mem_handle               lease;
    direct_stage_result      staged =
        cache->direct_stage_expert(key, src, EXPERT_BYTES, EXPERT_BYTES, GGML_LAYOUT_AOS, nullptr, nullptr, &q, &lease);
    const uint64_t raw = unified_cache_ext_alloc_count_for_testing(MOCK_DEVICE) - raw_before;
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

    lease = {};

    const expert_retire_status status       = cache->retire_expert_entry_exact(key, GGML_LAYOUT_AOS, "probe");
    const size_t               after_retire = cache->retired_pending_count_for_test();
    cache->process_deferred_frees_public();
    const size_t after_pass = cache->retired_pending_count_for_test();
    settle();
    alloc_metadata src_after;
    const int      src_tier_after = registry_tier(src, &src_after);
    std::printf(
        "  retire with no lease: status=%d pending=%zu; one pass: pending=%zu published=%d; source tier after=%d "
        "registry_row=%p+%zu\n",
        static_cast<int>(status), after_retire, after_pass, cache->lookup_expert(key) != nullptr ? 1 : 0,
        src_tier_after, src_after.ptr, src_after.size);
    CHECK_EQ(cache->retired_pending_count_for_test(), 0, "host fallback: the retired entry did not finalize");
}

// With the WEIGHT zone full and the raw gate closed, an expert stage reaches the host fallback. Two sources, one the
// registry does not know and one it registered as host-pinned, show the fallback's two branches.
void probe_host_fallback_stage(unified_cache * cache, sycl::queue & q) {
    std::printf("an expert staged into a full WEIGHT zone with the raw gate closed:\n");
    std::vector<alloc_owner> fill;
    const bool               full = fill_zone(cache, &fill);
    std::printf("  fill: %zu owners, zone_available=%zu host_zones_configured=%d\n", fill.size(),
                cache->zone_available(vram_zone_id::WEIGHT), cache->host_zones_configured() ? 1 : 0);
    CHECK(full, "host fallback: the WEIGHT zone could not be filled");

    void * plain = sycl::malloc_host(EXPERT_BYTES, q);
    CHECK(plain != nullptr, "host fallback: malloc_host for the source failed");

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
    allocation_result registered            = unified_allocate_owner(req);
    void *            registered_ptr        = registered ? registered.owner.metadata().ptr : nullptr;
    CHECK(registered_ptr != nullptr, "host fallback: the registered host-pinned source was refused");
    // A second block of the same request, held to the end, as the control for the request made after the in-place
    // entry's release: it shows such a request is served while the source's owner lives, and holding it keeps its
    // block out of the later answer.
    allocation_result control     = unified_allocate_owner(req);
    void *            control_ptr = control ? control.owner.metadata().ptr : nullptr;
    std::printf("  control host-pinned request before any stage: ptr=%p error=%d\n", control_ptr,
                static_cast<int>(control.error));
    CHECK(control_ptr != nullptr, "host fallback: the control host-pinned request was refused");

    if (full) {
        raw_gate_closed closed(cache->arena_total_size());
        if (plain) {
            std::memset(plain, 0x2D, EXPERT_BYTES);
            stage_host_fallback(cache, q, 3, plain, "malloc_host");
        }
        if (registered_ptr) {
            std::memset(registered_ptr, 0x1E, EXPERT_BYTES);
            stage_host_fallback(cache, q, 4, registered_ptr, "registered host-pinned");
        }
    }
    if (registered_ptr) {
        // Whether the in-place entry's release gave the source's block back to the pinned pool while the source's
        // owner still holds it. Two reads: the same owner request the control was served by, and the pool asked
        // directly for a block of that size. This records what happens; it asserts neither answer.
        host_zone_alloc_miss miss   = host_zone_alloc_miss::NONE;
        req.host_zone_miss          = &miss;
        allocation_result probe     = unified_allocate_owner(req);
        void *            probe_ptr = probe ? probe.owner.metadata().ptr : nullptr;
        std::printf("  owner request after the in-place release, source owner live: ptr=%p error=%d miss=%s\n",
                    probe_ptr, static_cast<int>(probe.error), host_zone_alloc_miss_name(miss));
        void * pooled = cache->host_pool_alloc(EXPERT_BYTES, 64);
        std::printf("  pinned pool asked for the source's size, source owner live: ptr=%p is_source_block=%d\n", pooled,
                    pooled == registered_ptr ? 1 : 0);
        // The pool's books balance here only because the pool hands back the source's own block: the in-place
        // entry's release freed it, the failed owner request took it and gave it back, host_pool_alloc takes it
        // again, and the source owner's reset below frees it once. If the defect remains and the pool picks another
        // block, that reset frees the source's block a second time, and unified_cache_shutdown_state_clean() would
        // not see a corrupted pool free list. So this case runs last in the binary until the in-place release is
        // fixed: a case added after it would run on a pool it may have corrupted.
        if (pooled != nullptr && pooled != registered_ptr) {
            cache->host_pool_free(pooled, EXPERT_BYTES);
        }
        (void) probe.owner.reset();
        (void) registered.owner.reset();
    }
    (void) control.owner.reset();
    for (alloc_owner & owner : fill) {
        (void) owner.reset();
    }
    fill.clear();
    settle();
    if (plain) {
        sycl::free(plain, q);
    }
}

}  // namespace

int main(int, char ** argv) {
    // A bare run must not reach a GPU: a plain setenv() here is too late (oneCCL makes libsycl memoize the selector
    // before main()), so this re-execs; under ctest the registration already sets it.
    sycl_test_selector_fallback(argv, "opencl:cpu");
    sycl::queue q{ sycl::cpu_selector_v };

    set_mock_environment();
    unified_cache * cache = make_mock(q);
    std::printf("mock: arena %zu bytes, WEIGHT capacity %zu, available %zu\n", cache->arena_total_size(),
                cache->zone_capacity(vram_zone_id::WEIGHT), cache->zone_available(vram_zone_id::WEIGHT));
    const size_t weight_start = cache->zone_available(vram_zone_id::WEIGHT);

    probe_retired_entry_waits_for_its_lease_event(cache, q);
    probe_full_zone_stage(cache, q);
    // Last: its cleanup can leave the pinned pool's free list corrupted while the in-place release is defective.
    probe_host_fallback_stage(cache, q);
    settle();
    std::printf("end: WEIGHT available %zu (start %zu), retired pending %zu, graph-retained handles %zu\n",
                cache->zone_available(vram_zone_id::WEIGHT), weight_start, cache->retired_pending_count_for_test(),
                graph_retained_handle_count());
    CHECK_EQ(cache->zone_available(vram_zone_id::WEIGHT), weight_start,
             "end: the WEIGHT zone did not get every byte back");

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

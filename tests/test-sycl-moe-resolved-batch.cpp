// Retained MoE route-batch contracts. The allocator and execution cases require a device.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml-sycl/cpu-traits-support.hpp"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml-sycl/moe-resolved-batch.hpp"
#include "ggml-sycl/unified-cache.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#if !defined(_WIN32)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

struct cpu_moe_host_aos_task {
    ggml_sycl::moe_execution_recipe recipe;
    size_t                          admitted_recipe_signature = 0;
    ggml_sycl::mem_handle           weight_lease;
    const float *                   activations = nullptr;
    float *                         output = nullptr;
    void *                          workspace = nullptr;
    size_t                          workspace_bytes = 0;
    ggml_sycl::mem_handle           workspace_lease;
    size_t                          execution_rows = 0;
};

bool ggml_sycl_cpu_moe_host_aos_execute(const cpu_moe_host_aos_task & task,
                                        ggml_sycl::moe_batch_reject_reason * reject = nullptr);
bool ggml_sycl_cpu_moe_host_aos_check(const cpu_moe_host_aos_task &        task,
                                      ggml_sycl::moe_batch_reject_reason * reject = nullptr);
bool ggml_sycl_cpu_moe_host_aos_execute_batch(const cpu_moe_host_aos_task *        tasks,
                                              size_t                               n_tasks,
                                              void *                               q8,
                                              size_t                               q8_bytes,
                                              ggml_sycl::moe_batch_reject_reason * reject      = nullptr,
                                              size_t *                             failed_task = nullptr,
                                              const std::atomic<bool> *            let_go      = nullptr);

#define CHECK(c)                                                 \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL:%d: %s\n", __LINE__, #c); \
            return false;                                        \
        }                                                        \
    } while (0)

namespace ggml_sycl {

// Test-target-only stable lease. This friend-backed definition deliberately
// does not exist in libggml-sycl and never probes device/cache state.
mem_handle test_make_stable_weight_lease(const ggml_sycl_cache_id & key_id,
                                         int                        device,
                                         void *                     ptr,
                                         ggml_layout_mode           layout,
                                         bool                       on_device,
                                         std::shared_ptr<void>      storage_owner) {
    mem_handle h;
    h.kind_                 = mem_handle_kind::WEIGHT;
    h.device_               = device;
    h.key_                  = { cache_entry_type::DENSE_WEIGHT, key_id, -1, -1 };
    h.gen_                  = cache_generation();
    h.cached_                  = { ptr, sizeof(int), layout, on_device, false, sycl::event{} };
#ifdef GGML_SYCL_RETENTION_IDENTITY_TESTING
    h.set_canonical_identity_for_test(key_id.aux_id, h.gen_, 4096, 64, 256);
#else
    h.size_ = sizeof(int);
#endif
    h.leased_storage_owner_    = std::move(storage_owner);
    return h;
}

}  // namespace ggml_sycl

static ggml_sycl_cache_id key_for(int id) {
    // Synthetic logical identity: deliberately independent of the backing
    // pointer so the test cannot accidentally bless pointer-derived identity.
    ggml_sycl_cache_id key{};
    key.valid     = true;
    key.model_id  = 0x4d4f4500;
    key.name_hash = static_cast<uint64_t>(id);
    key.aux_id    = static_cast<uint64_t>(id);
    return key;
}

static ggml_sycl::mem_handle weight_handle(void *           ptr,
                                           int              owner,
                                           ggml_layout_mode layout,
                                           int              identity,
                                           bool             on_device) {
    return ggml_sycl::test_make_stable_weight_lease(key_for(identity), owner, ptr, layout, on_device,
                                                    std::make_shared<int>(identity));
}

static ggml_sycl::moe_batch_route route_for(void *                         ptr,
                                            int                            owner,
                                            ggml_sycl::moe_batch_residency residency,
                                            ggml_layout_mode               requested,
                                            ggml_layout_mode               actual,
                                            int                            identity) {
    ggml_sycl::moe_batch_route route;
    route.residency         = residency;
    route.transient_ptr     = ptr;
    route.owning_device     = owner;
    route.requested_layout  = requested;
    route.actual_layout     = actual;
    route.plan_found        = true;
    route.planned_on_device = residency != ggml_sycl::moe_batch_residency::HOST;
    route.planned_device    = route.planned_on_device ? owner : ggml_sycl::mem_handle::HOST_DEVICE;
    route.lease =
        weight_handle(ptr, owner < 0 ? 0 : owner, actual, identity, residency != ggml_sycl::moe_batch_residency::HOST);
    route.recipe.valid        = true;
    route.recipe.request      = { ggml_sycl::moe_route_phase::DECODE, 32, 32, 1, GGML_TYPE_Q4_0, 0 };
    route.recipe.layout       = actual;
    route.recipe.owner_device = owner;
    route.recipe.kind =
        residency == ggml_sycl::moe_batch_residency::HOST           ? ggml_sycl::moe_batch_executor::HOST_CPU :
        residency == ggml_sycl::moe_batch_residency::PRIMARY_DEVICE ? ggml_sycl::moe_batch_executor::PRIMARY_DEVICE :
                                                                      ggml_sycl::moe_batch_executor::SECONDARY_DEVICE;
    route.recipe.kernel   = residency == ggml_sycl::moe_batch_residency::HOST ? ggml_sycl::moe_route_kernel::HOST_CPU :
                                                                                ggml_sycl::moe_route_kernel::MMVQ_COMPAT;
    route.recipe.queue    = residency == ggml_sycl::moe_batch_residency::SECONDARY_DEVICE ?
                                ggml_sycl::moe_recipe_queue::OWNER :
                                ggml_sycl::moe_recipe_queue::SUBMIT;
    route.recipe.transfer = residency == ggml_sycl::moe_batch_residency::HOST ?
                                ggml_sycl::moe_recipe_transfer::HOST_ACTIVATION :
                                ggml_sycl::moe_recipe_transfer::NONE;
    route.recipe_reason = residency == ggml_sycl::moe_batch_residency::HOST ? "test-host-recipe" :
                                                                               "test-device-recipe";
    return route;
}

static bool test_host_primary_secondary_mixed_and_occurrences() {
    int           primary = 1, secondary = 2, host = 3;
    const int32_t ids[]  = { 1, 2, 1, 3 };
    int           calls  = 0;
    auto          result = ggml_sycl::build_moe_resolved_batch(ids, 4, 2, 0, [&](int32_t id) {
        ++calls;
        if (id == 1) {
            return route_for(&primary, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA,
                                      GGML_LAYOUT_XMX_TILED, 1);
        }
        if (id == 2) {
            return route_for(&secondary, 1, ggml_sycl::moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_SOA,
                                      GGML_LAYOUT_SOA, 2);
        }
        return route_for(&host, -1, ggml_sycl::moe_batch_residency::HOST, GGML_LAYOUT_SOA, GGML_LAYOUT_AOS, 3);
    });
    CHECK(result);
    // llama.cpp-iikr (memo_hit fix, design note c-2cc8): was `calls == 4`,
    // encoding a per-OCCURRENCE resolver-call contract this expectation
    // never actually matched production -- 0c24bd91f (llama.cpp-e3xj, an
    // earlier, unrelated commit) already deduped resolver calls to once per
    // UNIQUE expert_id, which this test's own resolver lambda's ++calls
    // should have caught at the time. ids={1,2,1,3} has 3 unique experts
    // (1, 2, 3), so 3 calls is correct: the resolver's production signature
    // (ggml_sycl_resolve_moe_expert_route_for_dispatch, ggml-sycl.cpp) takes
    // (weight, device, expert_id, layout) with no occurrence/token_index/
    // slot_index parameter at all -- it is structurally incapable of having
    // a per-occurrence side effect a repeat could depend on, so calling it
    // once per unique expert and sharing the result (this fix's whole
    // point) is unconditionally correct, not merely permitted by this test.
    CHECK(calls == 3);
    CHECK(result.batch.expert_ids == std::vector<int32_t>({ 1, 2, 1, 3 }));
    CHECK(result.batch.operands.size() == 4);
    CHECK(result.batch.operands[0].occurrence == 0 && result.batch.operands[2].occurrence == 2);
    CHECK(result.batch.operands[1].token_index == 0 && result.batch.operands[1].slot_index == 1);
    CHECK(result.batch.operands[2].token_index == 1 && result.batch.operands[2].slot_index == 0);
    CHECK(result.batch.operands[3].token_index == 1 && result.batch.operands[3].slot_index == 1);
    CHECK(result.batch.operands[0].requested_layout() == GGML_LAYOUT_SOA);
    CHECK(result.batch.operands[0].actual_layout() == GGML_LAYOUT_XMX_TILED);
    CHECK(result.batch.operands[1].residency() == ggml_sycl::moe_batch_residency::SECONDARY_DEVICE);
    CHECK(result.batch.operands[3].residency() == ggml_sycl::moe_batch_residency::HOST);
    CHECK(result.batch.operands[0].lease().stable_identity_equal(result.batch.operands[2].lease()));
    return true;
}

static bool test_explicit_planned_alternate_on_submit_device() {
    // The positive path crosses the canonical production normalizer and an
    // actual placement_plan entry; this generic route cannot self-authorize.
    int alternate = 6;
    CHECK(ggml_sycl::test_moe_resolved_batch_accepts_actual_planned_alternate(
        weight_handle(&alternate, 0, GGML_LAYOUT_SOA, 6, true)));

    const int32_t ids[] = { 6 };
    auto          unproved =
        route_for(&alternate, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA, 6);
    unproved.planned_device = 1;
    CHECK(!ggml_sycl::build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return unproved; }));
    return true;
}

static bool test_canonical_bind_is_zero_based_and_exact() {
    int storage = 0;
    auto handle = weight_handle(&storage, 0, GGML_LAYOUT_AOS, 321, true);
    auto first = ggml_sycl::moe::canonical_allocation_integration::bind(handle, GGML_LAYOUT_AOS + 1, 0);
    CHECK(first && first->identity.occurrence == 0);
    CHECK(first->identity.allocation_id == key_for(321).aux_id && first->identity.generation != 0);
    CHECK(first->identity.byte_offset == 64 && first->identity.byte_size == 256);
    const auto expected = handle.debug_info();
    auto check_copy = [&](const ggml_sycl::mem_handle & copy, uint32_t occurrence) {
        const auto info = copy.debug_info();
        CHECK(info.canonical_allocation_id == expected.canonical_allocation_id);
        CHECK(info.canonical_generation == expected.canonical_generation);
        CHECK(info.canonical_extent == expected.canonical_extent);
        CHECK(info.offset == expected.offset && info.size == expected.size);
        auto binding = ggml_sycl::moe::canonical_allocation_integration::bind(
            copy, GGML_LAYOUT_AOS + 1, occurrence);
        CHECK(binding && binding->identity.allocation_id == expected.canonical_allocation_id);
        CHECK(binding->identity.generation == expected.canonical_generation);
        CHECK(binding->owner.extent() == expected.canonical_extent);
        CHECK(binding->identity.byte_offset == expected.offset && binding->identity.byte_size == expected.size);
        CHECK(binding->identity.occurrence == occurrence);
        return true;
    };

    ggml_sycl::mem_handle copy_constructed(handle);
    CHECK(check_copy(copy_constructed, 1));
    ggml_sycl::mem_handle copy_assigned;
    copy_assigned = handle;
    CHECK(check_copy(copy_assigned, 2));
    ggml_sycl::mem_handle nested_copy(copy_assigned);
    CHECK(check_copy(nested_copy, 3));
    ggml_sycl::mem_handle move_constructed(std::move(copy_constructed));
    CHECK(check_copy(move_constructed, 4));
    CHECK(!copy_constructed.valid() && !copy_constructed.has_stable_owner_identity());
    ggml_sycl::mem_handle move_assigned;
    move_assigned = std::move(copy_assigned);
    CHECK(check_copy(move_assigned, 5));
    CHECK(!copy_assigned.valid() && !copy_assigned.has_stable_owner_identity());
    return true;
}

static bool test_identity_sharing_and_ready_event() {
    int           shared = 4;
    const int32_t ids[]  = { 4, 5 };
    auto          result = ggml_sycl::build_moe_resolved_batch(ids, 2, 1, 0, [&](int32_t) {
        auto route =
            route_for(&shared, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 9);
        route.has_ready_event = true;
        route.ready_event     = sycl::event{};
        return route;
    });
    CHECK(result);
    CHECK(result.batch.operands[0].expert_id == 4 && result.batch.operands[1].expert_id == 5);
    CHECK(result.batch.operands[0].lease().stable_identity_equal(result.batch.operands[1].lease()));
    CHECK(result.batch.operands[0].has_ready_event() && result.batch.operands[1].has_ready_event());
    CHECK(result.batch.operands[0].lease().valid() && result.batch.operands[1].lease().valid());
    CHECK(result.batch.operands[0].lease().resolve().ptr == &shared);

    int  same_pointer = 5;
    int  identity     = 11;
    auto distinct     = ggml_sycl::build_moe_resolved_batch(ids, 2, 1, 0, [&](int32_t) {
        return route_for(&same_pointer, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS,
                             GGML_LAYOUT_AOS, identity++);
    });
    CHECK(distinct);
    CHECK(!distinct.batch.operands[0].lease().stable_identity_equal(distinct.batch.operands[1].lease()));
    CHECK(distinct.batch.operands[0].lease().resolve().ptr == distinct.batch.operands[1].lease().resolve().ptr);
    return true;
}

static bool check_lease_lookup(const std::vector<ggml_sycl::moe_batch_route> & routes,
                               ggml_sycl::moe_batch_reject_reason expected = ggml_sycl::moe_batch_reject_reason::NONE) {
    using namespace ggml_sycl;
    // Interleave memo hits: the first operand index is not the unique-expert ordinal.
    std::vector<int32_t> ids;
    for (size_t i = 0; i < routes.size(); ++i) {
        ids.push_back(static_cast<int32_t>(i));
        ids.push_back(0);
    }
    auto resolve = [&](int32_t id) { return routes.at(id); };
    auto control = detail::build_moe_resolved_batch_impl(ids.data(), ids.size(), 2, 0, resolve, nullptr);
    CHECK(control.reject == expected);
    if (control) {
        CHECK(control.batch.operands.size() == ids.size());
    }
    for (bool collide : { false, true }) {
        size_t probes = 0, calls = 0;
        auto hash = [&](const mem_handle & lease) {
            ++probes;
            return collide ? size_t{0} : lease.stable_identity_hash();
        };
        auto counted = [&](int32_t id) { ++calls; return resolve(id); };
        auto result = detail::build_moe_resolved_batch_impl(ids.data(), ids.size(), 2, 0, counted, hash);
        CHECK(result.reject == expected && result.occurrence == control.occurrence);
        CHECK(result.expert_id == control.expert_id && result.source_reason == control.source_reason);
        CHECK(result.recipe_reason == control.recipe_reason && result.batch.expert_ids == ids);
        CHECK(calls == (control ? routes.size() : control.occurrence / 2 + 1));
        CHECK(probes == (control || expected == moe_batch_reject_reason::RECIPE_MISSING ? calls : calls - 1));
        if (!control) {
            CHECK(result.batch.operands.empty() && control.batch.operands.empty());
            continue;
        }
        CHECK(result.batch.operands.size() == ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto & a = control.batch.operands[i];
            const auto & b = result.batch.operands[i];
            CHECK(b.occurrence == i && b.token_index == i / 2 && b.slot_index == i % 2 && b.expert_id == ids[i]);
            CHECK(b.canonical == result.batch.operands[2 * ids[i]].canonical);
            CHECK(a.residency() == b.residency() && a.owning_device() == b.owning_device());
            CHECK(a.plan_found() == b.plan_found() && a.planned_device() == b.planned_device());
            CHECK(a.requested_layout() == b.requested_layout() && a.actual_layout() == b.actual_layout());
            CHECK(a.byte_offset() == b.byte_offset() && a.has_ready_event() == b.has_ready_event());
            CHECK(!b.has_ready_event() || a.ready_event() == b.ready_event());
            CHECK(a.recipe_reason() == b.recipe_reason() && a.admitted_recipe_signature() == b.admitted_recipe_signature());
            CHECK(make_moe_admitted_recipe_ticket(b).valid());
            CHECK(a.lease().stable_identity_equal(b.lease()) && a.lease().resolve().ptr == b.lease().resolve().ptr);
            const auto & route = routes[ids[i]];
            auto first = std::find_if(routes.begin(), routes.end(), [&](const moe_batch_route & prior) {
                return prior.lease.stable_identity_equal(route.lease);
            });
            CHECK(first != routes.end() && b.lease().debug_info().owner_tag == first->lease.debug_info().owner_tag);
            CHECK(b.lease().resolve().ptr == first->transient_ptr);
            CHECK(b.byte_offset() == route.byte_offset && b.has_ready_event() == route.has_ready_event);
            CHECK(!route.has_ready_event || b.ready_event() == route.ready_event);
        }
    }
    return true;
}

static bool test_indexed_lease_contract() {
    using namespace ggml_sycl;
    CHECK(!detail::use_indexed_moe_leases(8, 2));
    CHECK(!detail::use_indexed_moe_leases(16, 16));
    alignas(64) int storage[8]{};
    std::vector<moe_batch_route> routes;
    auto append = [&](mem_handle lease, const char * tag) {
        auto route = route_for(lease.resolve().ptr, 0, moe_batch_residency::PRIMARY_DEVICE,
                               GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 1);
        lease.set_debug_owner(tag);
        route.lease = std::move(lease);
        route.byte_offset = routes.size();
        route.has_ready_event = routes.size() % 2 != 0;
        routes.push_back(std::move(route));
    };
    auto weight = weight_handle(storage, 0, GGML_LAYOUT_AOS, 1, true);
    append(weight, "first");
    append(weight_handle(storage, 0, GGML_LAYOUT_AOS, 2, true), "same-address");
    append(weight.slice(0, 2), "weight-slice");
    append(weight.slice(2, 2), "sibling");
    append(weight.slice(0, 2), "weight-alias");
    append(weight_handle(storage + 1, 0, GGML_LAYOUT_AOS, 1, true), "different-backing");
    std::shared_ptr<arena_authority> authority;
    mem_handle previous;
    for (uint64_t generation : { 11, 12 }) {
        authority = std::make_shared<arena_authority>();
        authority->generation = generation;
        authority->zone_id = static_cast<int>(vram_zone_id::RUNTIME);
        authority->chunks = { { storage, sizeof(storage) } };
        authority->allowed_ranges = { { 0, sizeof(storage) } };
        CHECK(authority->register_allocation(authority->zone_id, 101, 0, sizeof(storage)));
        auto arena = mem_handle::from_arena_zone(authority->zone_id, 0, sizeof(storage), 0, generation, 101,
                                                 sizeof(storage), authority);
        // Same address, allocation ID and range, but a new generation.
        if (generation == 12) {
            CHECK(!arena.stable_identity_equal(previous));
        }
        previous = arena;
        append(arena, generation == 11 ? "old" : "new");
        append(arena.slice(4, 8), "arena-slice");
        append(arena.slice(2, 12).slice(2, 8), "nested");
    }
    CHECK(check_lease_lookup(routes));
    auto invalid = routes;
    invalid[5].source_reason = 17;
    invalid[5].recipe.valid = false;
    invalid[6].transient_ptr = nullptr;
    CHECK(check_lease_lookup(invalid, moe_batch_reject_reason::RECIPE_MISSING));
    invalid[5].transient_ptr = storage;
    CHECK(check_lease_lookup(invalid, moe_batch_reject_reason::POINTER_MISMATCH));
    invalid[5].lease = {};
    CHECK(check_lease_lookup(invalid, moe_batch_reject_reason::MISSING_HANDLE));
    invalid[5].lease = mem_handle::from_direct(storage, GGML_LAYOUT_AOS, true);
    CHECK(check_lease_lookup(invalid, moe_batch_reject_reason::RAW_COMPAT_HANDLE));
    authority->close_and_invalidate(13);
    CHECK(check_lease_lookup(routes, moe_batch_reject_reason::STALE_HANDLE));
    return true;
}

static bool test_executor_choice_is_residency_and_capability_driven() {
    int  value = 12;
    auto host  = route_for(&value, -1, ggml_sycl::moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 12);
    auto primary =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA, 13);
    auto secondary =
        route_for(&value, 1, ggml_sycl::moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA, 14);
    const int32_t ids[]     = { 12 };
    auto          build_one = [&](ggml_sycl::moe_batch_route route) {
        return ggml_sycl::build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return route; });
    };

    auto host_batch = build_one(host);
    CHECK(host_batch);
    auto choice = ggml_sycl::choose_moe_batch_executor(host_batch.batch.operands[0], 0,
                                                       /*owning_queue_available=*/false, 0);
    CHECK(choice && choice.executor == ggml_sycl::moe_batch_executor::HOST_CPU);

    auto primary_batch = build_one(primary);
    CHECK(primary_batch);
    choice = ggml_sycl::choose_moe_batch_executor(primary_batch.batch.operands[0], 0, true, 0);
    CHECK(choice && choice.executor == ggml_sycl::moe_batch_executor::PRIMARY_DEVICE);

    auto secondary_batch = build_one(secondary);
    CHECK(secondary_batch);
    choice = ggml_sycl::choose_moe_batch_executor(secondary_batch.batch.operands[0], 0, false, 0);
    CHECK(!choice && choice.reject == ggml_sycl::moe_batch_reject_reason::WRONG_QUEUE);
    choice = ggml_sycl::choose_moe_batch_executor(secondary_batch.batch.operands[0], 0, true, 0);
    CHECK(choice && choice.executor == ggml_sycl::moe_batch_executor::SECONDARY_DEVICE);
    return true;
}

static bool test_owned_direct_slice_route_acceptance() {
    std::vector<sycl::device> devices;
    try { devices = sycl::device::get_devices(); } catch (...) { return true; }
    if (devices.empty()) return true;
    sycl::queue q(devices.front());
    ggml_sycl::alloc_request req{};
    req.queue = &q;
    req.device = 0;
    req.size = 512;
    req.intent.role = ggml_sycl::alloc_role::WEIGHT;
    req.intent.constraints.must_device = true;
    ggml_sycl::alloc_handle allocation{};
    CHECK(ggml_sycl::unified_alloc(req, &allocation));
    auto owner = ggml_sycl::detail::from_legacy_owned_alloc(std::move(allocation), GGML_LAYOUT_AOS);

    // Every special member must preserve the allocator-minted capability as one
    // tuple with the owner and range.  This is deliberately a real unified_alloc
    // handle: synthetic pointer/key identity would not exercise direct binding.
    const auto expected = owner.debug_info();
    CHECK(expected.canonical_allocation_id != 0 && expected.canonical_generation != 0 &&
          expected.canonical_extent == req.size && expected.offset == 0 && expected.size == req.size);
    auto check_identity = [&](const ggml_sycl::mem_handle & handle, size_t offset, size_t size) {
        const auto info = handle.debug_info();
        CHECK(info.canonical_allocation_id == expected.canonical_allocation_id);
        CHECK(info.canonical_generation == expected.canonical_generation);
        CHECK(info.canonical_extent == expected.canonical_extent);
        CHECK(info.offset == offset && info.size == size && handle.has_stable_owner_identity());
        auto binding = ggml_sycl::moe::canonical_allocation_integration::bind(handle, 0xabc, 7);
        CHECK(binding && binding->identity.allocation_id == expected.canonical_allocation_id);
        CHECK(binding->identity.generation == expected.canonical_generation);
        CHECK(binding->owner.extent() == expected.canonical_extent);
        CHECK(binding->identity.byte_offset == offset && binding->identity.byte_size == size);
        CHECK(binding->identity.occurrence == 7);
        return true;
    };

    ggml_sycl::mem_handle copy_constructed(owner);
    CHECK(check_identity(copy_constructed, 0, 512));
    ggml_sycl::mem_handle copy_assigned;
    copy_assigned = owner;
    CHECK(check_identity(copy_assigned, 0, 512));
    ggml_sycl::mem_handle nested_copy(copy_assigned);
    CHECK(check_identity(nested_copy, 0, 512));

    ggml_sycl::mem_handle move_source(owner);
    ggml_sycl::mem_handle move_constructed(std::move(move_source));
    CHECK(check_identity(move_constructed, 0, 512));
    CHECK(!move_source.valid() && !move_source.has_stable_owner_identity());
    ggml_sycl::mem_handle move_assign_source(owner);
    ggml_sycl::mem_handle move_assigned = ggml_sycl::mem_handle::from_direct(&req, GGML_LAYOUT_AOS, false);
    move_assigned = std::move(move_assign_source);
    CHECK(check_identity(move_assigned, 0, 512));
    CHECK(!move_assign_source.valid() && !move_assign_source.has_stable_owner_identity());

    auto slice = nested_copy.slice(128, 256);
    auto nested_slice = slice.slice(32, 64);
    CHECK(check_identity(slice, 128, 256));
    CHECK(check_identity(nested_slice, 160, 64));
    ggml_sycl::mem_handle slice_copy = nested_slice;
    CHECK(check_identity(slice_copy, 160, 64));

    const auto resolved = slice.resolve(0);
    CHECK(slice.kind() == ggml_sycl::mem_handle_kind::DIRECT);
    CHECK(slice.has_stable_owner_identity() && resolved.ptr && resolved.on_device);
    auto route = route_for(resolved.ptr, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE,
                           GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 1);
    route.lease = slice;
    const int32_t ids[] = { 1 };
    auto accepted = ggml_sycl::build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return route; });
    CHECK(accepted);
    CHECK(accepted.batch.operands[0].lease().stable_identity_equal(slice));

    // A pool-backed host allocation exercises actual chunk lease acquisition
    // and release. Keep the exact allocation alive through all borrowed views.
    ggml_sycl::alloc_request host_req{};
    host_req.queue                               = &q;
    host_req.device                              = 0;
    host_req.size                                = 512;
    host_req.intent.role                         = ggml_sycl::alloc_role::WEIGHT;
    host_req.intent.constraints.must_host_pinned = true;
    host_req.intent.constraints.use_pinned_pool  = true;
    auto host = ggml_sycl::unified_allocate(host_req);
    const auto pinned = host.resolve();
    CHECK(pinned.ptr && !pinned.on_device);
    auto chunk = ggml_sycl::mem_handle::from_chunk_ptr(pinned.ptr, 0, GGML_LAYOUT_AOS, false);
    CHECK(chunk.kind() == ggml_sycl::mem_handle_kind::CHUNK_LEASE);
    CHECK(chunk.resolve().extent >= host_req.size);

    std::vector<ggml_sycl::moe_batch_route> routes;
    auto add = [&](ggml_sycl::mem_handle view, const char * tag) {
        const auto r = view.resolve();
        auto entry = route_for(r.ptr, r.on_device ? 0 : ggml_sycl::mem_handle::HOST_DEVICE,
                               r.on_device ? ggml_sycl::moe_batch_residency::PRIMARY_DEVICE :
                                             ggml_sycl::moe_batch_residency::HOST,
                               GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 1);
        view.set_debug_owner(tag);
        entry.lease = std::move(view);
        routes.push_back(std::move(entry));
    };
    add(slice, "direct");
    add(nested_slice, "first-direct");
    add(owner.slice(160, 32), "shorter");
    add(owner.slice(192, 64), "sibling");
    add(owner.slice(160, 64), "alias-direct");
    add(chunk, "chunk");
    add(chunk.slice(0, 64), "shorter-chunk");
    add(chunk.slice(64, 64), "first-chunk");
    add(chunk.slice(0, 128).slice(64, 64), "alias-chunk");
    CHECK(check_lease_lookup(routes));
    std::puts("PASS: indexed lease DIRECT and CHUNK_LEASE controls");

    int raw = 0;
    auto ownerless = ggml_sycl::mem_handle::from_direct(&raw, GGML_LAYOUT_AOS, false);
    CHECK(!ownerless.has_stable_owner_identity());
    CHECK(!ggml_sycl::moe::canonical_allocation_integration::bind(ownerless, 0xabc, 0));
    return true;
}

static bool test_fail_closed_contract() {
    int           value = 7;
    const int32_t ids[] = { 7 };
    auto          run   = [&](ggml_sycl::moe_batch_route route) {
        return ggml_sycl::build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return route; });
    };

    auto missing =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    missing.lease = {};
    CHECK(run(missing).reject == ggml_sycl::moe_batch_reject_reason::MISSING_HANDLE);

    auto raw =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    raw.lease = ggml_sycl::mem_handle::from_direct(&value, GGML_LAYOUT_AOS, true, 0);
    CHECK(run(raw).reject == ggml_sycl::moe_batch_reject_reason::RAW_COMPAT_HANDLE);

    auto wrong_device =
        route_for(&value, 1, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    CHECK(run(wrong_device).reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);

    auto wrong_secondary =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    CHECK(run(wrong_secondary).reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);

    auto primary_lease_mismatch =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    primary_lease_mismatch.lease = weight_handle(&value, 1, GGML_LAYOUT_AOS, 7, true);
    CHECK(run(primary_lease_mismatch).reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);

    auto secondary_lease_mismatch =
        route_for(&value, 1, ggml_sycl::moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    secondary_lease_mismatch.lease = weight_handle(&value, 2, GGML_LAYOUT_AOS, 7, true);
    CHECK(run(secondary_lease_mismatch).reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);

    auto wrong_host = route_for(&value, -1, ggml_sycl::moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    wrong_host.owning_device = 0;
    CHECK(run(wrong_host).reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);

    auto wrong_layout =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    wrong_layout.actual_layout = GGML_LAYOUT_SOA;
    CHECK(run(wrong_layout).reject == ggml_sycl::moe_batch_reject_reason::LAYOUT_MISMATCH);

    auto unavailable =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    unavailable.residency = ggml_sycl::moe_batch_residency::UNAVAILABLE;
    CHECK(run(unavailable).reject == ggml_sycl::moe_batch_reject_reason::ROUTE_UNAVAILABLE);

    auto wrong_plan =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    wrong_plan.planned_device = 1;
    CHECK(run(wrong_plan).reject == ggml_sycl::moe_batch_reject_reason::PLAN_MISMATCH);

    auto pointer_mismatch =
        route_for(&value, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 7);
    int other                      = 8;
    pointer_mismatch.transient_ptr = &other;
    CHECK(run(pointer_mismatch).reject == ggml_sycl::moe_batch_reject_reason::POINTER_MISMATCH);

    CHECK(ggml_sycl::build_moe_resolved_batch(nullptr, 1, 1, 0, [&](int32_t) { return missing; }).reject ==
          ggml_sycl::moe_batch_reject_reason::INVALID_REQUEST);
    CHECK(ggml_sycl::build_moe_resolved_batch(ids, 1, 0, 0, [&](int32_t) { return missing; }).reject ==
          ggml_sycl::moe_batch_reject_reason::INVALID_REQUEST);
    return true;
}

static bool test_prompt_local_view_uses_exact_retained_handles() {
    int           first  = 21;
    int           second = 22;
    const int32_t ids[]  = { 3, 3, 4, 3 };
    auto          result = ggml_sycl::build_moe_resolved_batch(ids, 4, 2, 0, [&](int32_t id) {
        return route_for(id == 3 ? &first : &second, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA,
                         GGML_LAYOUT_SOA, id);
    });
    CHECK(result);
    CHECK(result.batch.occurrence(0, 0) == &result.batch.operands[0]);
    CHECK(result.batch.occurrence(1, 1) == &result.batch.operands[3]);
    CHECK(result.batch.occurrence(2, 0) == nullptr);

    auto view = ggml_sycl::make_moe_batch_local_view(result.batch, GGML_LAYOUT_SOA);
    CHECK(view);
    CHECK(view.expert_ids == std::vector<int32_t>({ 3, 4 }));
    CHECK(view.expert_ptrs == std::vector<void *>({ &first, &second }));
    CHECK(view.leases.size() == 2);
    CHECK(view.leases[0].stable_identity_equal(result.batch.operands[0].lease()));
    CHECK(view.leases[1].stable_identity_equal(result.batch.operands[2].lease()));
    // llama.cpp-iikr (spec review fix cycle, F3): moe_batch_role_admissible's
    // one positive case -- same already-proven-admissible batch as `view`
    // above, so a trivial "always returns false" defect in the new function
    // would be caught here, not just by the reject-path extensions below.
    CHECK(ggml_sycl::moe_batch_role_admissible(result.batch, GGML_LAYOUT_SOA));

    auto wrong_layout = ggml_sycl::make_moe_batch_local_view(result.batch, GGML_LAYOUT_AOS);
    CHECK(!wrong_layout && wrong_layout.reject == ggml_sycl::moe_batch_reject_reason::LAYOUT_MISMATCH);
    CHECK(!ggml_sycl::moe_batch_role_admissible(result.batch, GGML_LAYOUT_AOS));

    // llama.cpp-iikr (memo_hit fix, design note c-2cc8, team-lead's full-rigor
    // classification): this used to construct the conflict by relying on
    // build_moe_resolved_batch calling the resolver once per OCCURRENCE, so
    // repeat occurrences of expert 3 would each get a fresh `identity++` and
    // therefore a genuinely different lease identity. That premise died with
    // f4aca4f26 (llama.cpp-e3xj, predates this session) -- its own comment on
    // make_moe_batch_local_view explains why: build_moe_resolved_batch's
    // memoized construction guarantees "a repeat can never diverge from its
    // first occurrence's outcome", so ALL repeat occurrences of one expert
    // share the identical resolved lease by construction, whether that
    // sharing is a full-value copy (pre-canonical-restructure) or a shared
    // canonical payload (ba987da15). POINTER_MISMATCH is therefore
    // unreachable via build_moe_resolved_batch's own output -- but the guard
    // itself must still refuse a batch that reaches it some OTHER way (an
    // externally assembled or malformed moe_resolved_batch is always
    // possible; moe_resolved_batch::operands is a plain public vector). Prove
    // that by hand-assembling one: two INDEPENDENTLY resolved operands for
    // the same expert_id, bypassing build_moe_resolved_batch's memoization
    // entirely, so they genuinely have different lease identities.
    int           identity       = 30;
    const int32_t single_id[]    = { 3 };
    auto          first_resolve  = ggml_sycl::build_moe_resolved_batch(single_id, 1, 1, 0, [&](int32_t) {
        return route_for(&first, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA,
                                   identity++);
    });
    auto          second_resolve = ggml_sycl::build_moe_resolved_batch(single_id, 1, 1, 0, [&](int32_t) {
        return route_for(&first, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA,
                                  identity++);
    });
    CHECK(first_resolve && second_resolve);
    CHECK(!first_resolve.batch.operands[0].lease().stable_identity_equal(second_resolve.batch.operands[0].lease()));

    ggml_sycl::moe_resolved_batch conflicting_batch;
    conflicting_batch.submit_device   = 0;
    conflicting_batch.slots_per_token = 2;
    conflicting_batch.expert_ids      = { 3, 3 };
    conflicting_batch.operands.push_back(first_resolve.batch.operands[0]);
    conflicting_batch.operands.push_back(second_resolve.batch.operands[0]);
    conflicting_batch.operands[1].occurrence  = 1;
    conflicting_batch.operands[1].token_index = 0;
    conflicting_batch.operands[1].slot_index  = 1;

    auto conflict_view = ggml_sycl::make_moe_batch_local_view(conflicting_batch, GGML_LAYOUT_SOA);
    CHECK(!conflict_view && conflict_view.reject == ggml_sycl::moe_batch_reject_reason::POINTER_MISMATCH);
    // llama.cpp-iikr (spec review fix cycle, F3): moe_batch_role_admissible
    // must refuse the identical genuinely-divergent-lease conflict
    // make_moe_batch_local_view just refused above -- same positive control
    // (the first_resolve/second_resolve stable_identity_equal CHECK above)
    // already proves the two leases actually differ before this assertion.
    CHECK(!ggml_sycl::moe_batch_role_admissible(conflicting_batch, GGML_LAYOUT_SOA));

    // A stale same-size external/cache array cannot overwrite the admitted ID snapshot.
    int32_t mutable_ids[] = { 6, 7 };
    auto    snapshot      = ggml_sycl::build_moe_resolved_batch(mutable_ids, 2, 2, 0, [&](int32_t id) {
        return route_for(id == 6 ? &first : &second, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA,
                         GGML_LAYOUT_SOA, id);
    });
    CHECK(snapshot);
    mutable_ids[0] = 7;
    mutable_ids[1] = 6;
    CHECK(snapshot.batch.expert_ids == std::vector<int32_t>({ 6, 7 }));
    CHECK(snapshot.batch.occurrence(0, 0)->expert_id == 6);
    CHECK(snapshot.batch.occurrence(0, 1)->expert_id == 7);
    return true;
}

static bool test_planned_prompt_hybrid_identity_readiness_and_layout_miss() {
    int           primary = 31, secondary = 32, host = 33;
    const int32_t ids[] = { 1, 2, 3 };
    auto          batch = ggml_sycl::build_moe_resolved_batch(ids, 3, 3, 0, [&](int32_t id) {
        ggml_sycl::moe_batch_route route;
        if (id == 1) {
            route = route_for(&primary, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS,
                                       GGML_LAYOUT_AOS, 31);
        } else if (id == 2) {
            route = route_for(&secondary, 1, ggml_sycl::moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_AOS,
                                       GGML_LAYOUT_AOS, 32);
        } else {
            route = route_for(&host, -1, ggml_sycl::moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 33);
        }
        route.has_ready_event = true;
        route.ready_event     = sycl::event{};
        return route;
    });
    CHECK(batch);
    CHECK(batch.batch.operands.size() == 3);
    for (const auto & operand : batch.batch.operands) {
        CHECK(operand.has_ready_event());
    }
    // The all-local fast path rejects this mixed batch. The hybrid fallback must
    // still partition every exact occurrence instead of publishing an empty dst.
    auto fast_reject = ggml_sycl::make_moe_batch_local_view(batch.batch, GGML_LAYOUT_AOS);
    CHECK(!fast_reject && fast_reject.reject == ggml_sycl::moe_batch_reject_reason::WRONG_DEVICE);
    // llama.cpp-iikr (spec review fix cycle, F3): mixed primary/secondary/
    // host batch -- moe_batch_role_admissible must refuse it too (secondary
    // and host operands fail its residency-must-be-PRIMARY_DEVICE check).
    CHECK(!ggml_sycl::moe_batch_role_admissible(batch.batch, GGML_LAYOUT_AOS));
    size_t primary_count = 0, secondary_count = 0, host_count = 0;
    for (size_t slot = 0; slot < 3; ++slot) {
        const auto * operand = batch.batch.occurrence(0, slot);
        CHECK(operand);
        const auto choice = ggml_sycl::choose_moe_batch_executor(*operand, 0, true, 0);
        CHECK(choice);
        primary_count += choice.executor == ggml_sycl::moe_batch_executor::PRIMARY_DEVICE;
        secondary_count += choice.executor == ggml_sycl::moe_batch_executor::SECONDARY_DEVICE;
        host_count += choice.executor == ggml_sycl::moe_batch_executor::HOST_CPU;
    }
    CHECK(primary_count == 1 && secondary_count == 1 && host_count == 1);

    // A selected local fast path must fail preflight when the admitted layout differs.
    auto layout_miss = ggml_sycl::make_moe_batch_local_view(batch.batch, GGML_LAYOUT_SOA);
    CHECK(!layout_miss && layout_miss.reject == ggml_sycl::moe_batch_reject_reason::LAYOUT_MISMATCH);
    // llama.cpp-iikr (spec review fix cycle, F3): same admitted-layout
    // mismatch, moe_batch_role_admissible side.
    CHECK(!ggml_sycl::moe_batch_role_admissible(batch.batch, GGML_LAYOUT_SOA));

    // Same expert ID with a changed stable identity is not groupable.
    // llama.cpp-iikr (memo_hit fix, design note c-2cc8, team-lead's full-rigor
    // classification -- same species as the :461 fixture fixed in 390d4f376):
    // this used to rely on build_moe_resolved_batch calling its resolver once
    // per OCCURRENCE, so the two occurrences of expert 5 would each get a
    // fresh `identity++` and a genuinely different lease identity. That
    // premise died with f4aca4f26 (llama.cpp-e3xj, predates this session) --
    // repeats of one expert now always share the first occurrence's
    // identical resolved lease by construction, so POINTER_MISMATCH is
    // unreachable via build_moe_resolved_batch's own output. Same fix:
    // bypass the memoization by resolving each operand through its own
    // build_moe_resolved_batch call (genuinely independent identities,
    // verified below), then hand-assemble a batch make_moe_batch_local_view
    // still correctly refuses.
    const int32_t single_drift_id[] = { 5 };
    int           drift_identity    = 50;
    auto          drift_first       = ggml_sycl::build_moe_resolved_batch(single_drift_id, 1, 1, 0, [&](int32_t) {
        return route_for(&primary, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS,
                                        drift_identity++);
    });
    auto          drift_second      = ggml_sycl::build_moe_resolved_batch(single_drift_id, 1, 1, 0, [&](int32_t) {
        return route_for(&primary, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS,
                                       drift_identity++);
    });
    CHECK(drift_first && drift_second);
    CHECK(!drift_first.batch.operands[0].lease().stable_identity_equal(drift_second.batch.operands[0].lease()));

    ggml_sycl::moe_resolved_batch drift_batch;
    drift_batch.submit_device   = 0;
    drift_batch.slots_per_token = 2;
    drift_batch.expert_ids      = { 5, 5 };
    drift_batch.operands.push_back(drift_first.batch.operands[0]);
    drift_batch.operands.push_back(drift_second.batch.operands[0]);
    drift_batch.operands[1].occurrence  = 1;
    drift_batch.operands[1].token_index = 0;
    drift_batch.operands[1].slot_index  = 1;

    auto drift_view = ggml_sycl::make_moe_batch_local_view(drift_batch, GGML_LAYOUT_AOS);
    CHECK(!drift_view && drift_view.reject == ggml_sycl::moe_batch_reject_reason::POINTER_MISMATCH);
    // llama.cpp-iikr (spec review fix cycle, F3): same species as the
    // conflict_view fixture above, moe_batch_role_admissible side -- the
    // positive control (the drift_first/drift_second stable_identity_equal
    // CHECK above) already proves the two leases genuinely differ before
    // this assertion.
    CHECK(!ggml_sycl::moe_batch_role_admissible(drift_batch, GGML_LAYOUT_AOS));
    return true;
}

static bool test_retained_role_alignment_and_terminal_transaction() {
    int           gate_a = 61, gate_b = 62, up_a = 71, up_b = 72, down_a = 81, down_b = 82;
    const int32_t ids[] = { 4, 4, 9, 4 };
    auto          build = [&](ggml_sycl::moe_batch_role role) {
        const ggml_layout_mode layout = role == ggml_sycl::moe_batch_role::GATE ? GGML_LAYOUT_SOA :
                                                 role == ggml_sycl::moe_batch_role::UP   ? GGML_LAYOUT_XMX_TILED :
                                                                                           GGML_LAYOUT_AOS;
        return ggml_sycl::build_moe_resolved_batch(ids, 4, 2, 0, [&](int32_t id) {
            int * ptr      = nullptr;
            int   identity = 0;
            if (role == ggml_sycl::moe_batch_role::GATE) {
                ptr      = id == 4 ? &gate_a : &gate_b;
                identity = id == 4 ? 61 : 62;
            } else if (role == ggml_sycl::moe_batch_role::UP) {
                ptr      = id == 4 ? &up_a : &up_b;
                identity = id == 4 ? 71 : 72;
            } else {
                ptr      = id == 4 ? &down_a : &down_b;
                identity = id == 4 ? 81 : 82;
            }
            return route_for(ptr, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, layout, layout, identity);
        });
    };
    auto gate = build(ggml_sycl::moe_batch_role::GATE);
    auto up   = build(ggml_sycl::moe_batch_role::UP);
    auto down = build(ggml_sycl::moe_batch_role::DOWN);
    CHECK(gate && up && down);

    ggml_sycl::moe_retained_role_bundle_result absent_pair;
    CHECK(!absent_pair && absent_pair.reject == ggml_sycl::moe_batch_reject_reason::MISSING_ROLE);
    auto missing_gate = ggml_sycl::align_moe_retained_role_batches(
        { ggml_sycl::moe_batch_role::GATE, nullptr, {} }, { ggml_sycl::moe_batch_role::UP, nullptr, up.batch },
        { ggml_sycl::moe_batch_role::DOWN, nullptr, down.batch });
    auto missing_up = ggml_sycl::align_moe_retained_role_batches(
        { ggml_sycl::moe_batch_role::GATE, nullptr, gate.batch }, { ggml_sycl::moe_batch_role::UP, nullptr, {} },
        { ggml_sycl::moe_batch_role::DOWN, nullptr, down.batch });
    auto missing_down = ggml_sycl::align_moe_retained_role_batches(
        { ggml_sycl::moe_batch_role::GATE, nullptr, gate.batch }, { ggml_sycl::moe_batch_role::UP, nullptr, up.batch },
        { ggml_sycl::moe_batch_role::DOWN, nullptr, {} });
    CHECK(!missing_gate && missing_gate.role == ggml_sycl::moe_batch_role::GATE);
    CHECK(!missing_up && missing_up.role == ggml_sycl::moe_batch_role::UP);
    CHECK(!missing_down && missing_down.role == ggml_sycl::moe_batch_role::DOWN);

    auto aligned = ggml_sycl::align_moe_retained_role_batches(
        { ggml_sycl::moe_batch_role::GATE, reinterpret_cast<const ggml_tensor *>(1), gate.batch },
        { ggml_sycl::moe_batch_role::UP, reinterpret_cast<const ggml_tensor *>(2), up.batch },
        { ggml_sycl::moe_batch_role::DOWN, reinterpret_cast<const ggml_tensor *>(3), down.batch });
    CHECK(aligned);
    CHECK(aligned.bundle.retained_lease_count() == 12);
    CHECK(aligned.bundle.gate.weight_identity != aligned.bundle.up.weight_identity);
    CHECK(aligned.bundle.gate.batch.operands[0].actual_layout() == GGML_LAYOUT_SOA);
    CHECK(aligned.bundle.up.batch.operands[0].actual_layout() == GGML_LAYOUT_XMX_TILED);
    CHECK(aligned.bundle.down.batch.operands[0].actual_layout() == GGML_LAYOUT_AOS);

    // Duplicate occurrences are valid, but any role-local ID/token/slot drift is not.
    auto drift_up                   = up.batch;
    drift_up.operands[2].slot_index = 1;
    auto drift =
        ggml_sycl::align_moe_retained_role_batches({ ggml_sycl::moe_batch_role::GATE, nullptr, gate.batch },
                                                   { ggml_sycl::moe_batch_role::UP, nullptr, std::move(drift_up) },
                                                   { ggml_sycl::moe_batch_role::DOWN, nullptr, down.batch });
    CHECK(!drift && drift.reject == ggml_sycl::moe_batch_reject_reason::ROLE_ALIGNMENT_MISMATCH);
    CHECK(drift.role == ggml_sycl::moe_batch_role::UP && drift.occurrence == 2);

    ggml_sycl::moe_retained_pointer_table down_table;
    down_table.table_handle = weight_handle(&down_a, 0, GGML_LAYOUT_AOS, 180, true);
    for (const auto & operand : down.batch.operands) {
        down_table.role_leases.push_back(operand.lease());
    }
    down_table.has_ready_event = true;
    CHECK(down_table.valid() && down_table.role_leases.size() == 4);

    ggml_sycl::moe_retained_terminal_bundle terminal;
    terminal.roles = aligned.bundle;
    terminal.tables.push_back(std::move(down_table));
    terminal.intermediates.push_back(gate.batch.operands.front().lease());
    terminal.terminal_submitted = true;
    CHECK(terminal.retained_handle_count() == 18);
    return true;
}

static bool test_recipe_matrix_workspace_and_immutability() {
    using namespace ggml_sycl;
    for (ggml_type type : { GGML_TYPE_Q1_0, GGML_TYPE_NVFP4 }) {
        for (moe_route_phase phase : { moe_route_phase::DECODE, moe_route_phase::PROMPT }) {
            const size_t         rows = phase == moe_route_phase::DECODE ? 1 : 7;
            moe_route_request    request{ phase, 256, 96, rows, type, 0 };
            moe_workspace_recipe ws;
            CHECK(plan_moe_host_workspace(request, 272, 4 * sizeof(size_t), &ws));
            CHECK(ws.activation_f32_bytes == rows * 256 * sizeof(float));
            CHECK(ws.activation_q8_bytes == rows * 272);
            CHECK(ws.output_f32_bytes == rows * 96 * sizeof(float));
            CHECK(ws.descriptor_bytes == rows * 4 * sizeof(size_t));
            CHECK(ws.total_bytes >=
                  ws.activation_f32_bytes + ws.activation_q8_bytes + ws.output_f32_bytes + ws.descriptor_bytes);

            int  value = 90;
            auto host  = route_for(&value, -1, moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 90);
            host.recipe.request    = request;
            host.recipe.workspace  = ws;
            const int32_t ids[]    = { 9 };
            auto          admitted = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return host; });
            CHECK(admitted);
            const auto & admitted_operand = admitted.batch.operands[0];
            CHECK(admitted_operand.recipe_reason() == host.recipe_reason);
            CHECK(admitted_operand.admitted_recipe_signature() ==
                  moe_admitted_recipe_signature(admitted_operand.recipe(), admitted_operand.lease()));
            CHECK(make_moe_admitted_recipe_ticket(admitted_operand).valid());
            // llama.cpp-iikr (memo_hit fix, operand-representation migration):
            // a plain `auto x = admitted_operand;` copy now shares the SAME
            // canonical payload (that is the whole point of the fix -- see
            // moe_resolved_operand_canonical's own comment). A test that wants
            // an independently-mutable variant must clone the canonical value
            // explicitly and attach a fresh shared_ptr, rather than mutate the
            // copy's fields in place (which would either fail to compile,
            // since the accessors return const references, or -- had they
            // not -- would have silently corrupted admitted_operand's own
            // shared payload).
            auto substituted_lease           = admitted_operand;
            auto substituted_lease_canonical = std::make_shared<moe_resolved_operand_canonical>(substituted_lease.c());
            substituted_lease_canonical->lease = weight_handle(&value, 0, GGML_LAYOUT_AOS, 990, false);
            substituted_lease.canonical        = substituted_lease_canonical;
            CHECK(!make_moe_admitted_recipe_ticket(substituted_lease).valid());
            CHECK(choose_moe_batch_executor(admitted_operand, 0, false, ws.total_bytes));
            auto mutated           = admitted.batch.operands[0];
            auto mutated_canonical = std::make_shared<moe_resolved_operand_canonical>(mutated.c());
            mutated_canonical->recipe.request.rows++;
            mutated.canonical = mutated_canonical;
            auto choice       = choose_moe_batch_executor(mutated, 0, false, ws.total_bytes);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::RECIPE_MISMATCH);
            choice = choose_moe_batch_executor(admitted.batch.operands[0], 0, false, ws.total_bytes - 1);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::WORKSPACE_UNDERSIZED);

            // On the card these types run through the MMVQ id kernel the capability query answers for any MMVQ id
            // type: an MMVQ_COMPAT recipe carries no workspace, and the choice takes it as it takes Q4_0's.
            auto compat =
                route_for(&value, 0, moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 93);
            compat.recipe.request = request;
            auto compat_batch     = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return compat; });
            CHECK(compat_batch);
            choice = choose_moe_batch_executor(compat_batch.batch.operands[0], 0, true, 0);
            CHECK(choice && choice.executor == moe_batch_executor::PRIMARY_DEVICE);

            // The direct kernel's recipe is checked by its kernel: it binds its bounded workspace exactly.
            auto device =
                route_for(&value, 0, moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 91);
            device.recipe.request = request;
            device.recipe.kernel = moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS;
            CHECK(plan_moe_q1_nvfp4_device_workspace(request, 272, 4, &device.recipe.workspace));
            auto device_batch = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return device; });
            CHECK(device_batch);
            choice = choose_moe_batch_executor(device_batch.batch.operands[0], 0, true,
                                               device.recipe.workspace.total_bytes);
            CHECK(choice && choice.executor == moe_batch_executor::PRIMARY_DEVICE);
            choice = choose_moe_batch_executor(device_batch.batch.operands[0], 0, true,
                                               device.recipe.workspace.total_bytes - 1);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::WORKSPACE_UNDERSIZED);

            // A direct recipe whose workspace is not the one its plan gives is refused, although it was admitted.
            auto resized = device;
            resized.recipe.workspace.output_f32_bytes += resized.recipe.workspace.alignment;
            resized.recipe.workspace.total_bytes += resized.recipe.workspace.alignment;
            auto resized_batch = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return resized; });
            CHECK(resized_batch);
            choice = choose_moe_batch_executor(resized_batch.batch.operands[0], 0, true,
                                               resized.recipe.workspace.total_bytes);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::RECIPE_MISMATCH);

            // The direct kernel stays bound to its types without a type test of the choice: its plan refuses Q4_0.
            auto q4_direct =
                route_for(&value, 0, moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 94);
            q4_direct.recipe.kernel    = moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS;
            q4_direct.recipe.workspace = device.recipe.workspace;
            auto q4_direct_batch       = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return q4_direct; });
            CHECK(q4_direct_batch);
            choice = choose_moe_batch_executor(q4_direct_batch.batch.operands[0], 0, true,
                                               q4_direct.recipe.workspace.total_bytes);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::RECIPE_MISMATCH);

            // Validator coverage only: no route produces a second-card direct-kernel recipe.
            auto secondary =
                route_for(&value, 1, moe_batch_residency::SECONDARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 92);
            secondary.recipe.request = request;
            secondary.recipe.kind = moe_batch_executor::SECONDARY_DEVICE;
            secondary.recipe.kernel = moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS;
            secondary.recipe.queue = moe_recipe_queue::OWNER;
            secondary.recipe.transfer = moe_recipe_transfer::HOST_BOUNCE;
            secondary.recipe.owner_device = 1;
            secondary.recipe.workspace = device.recipe.workspace;
            auto secondary_batch = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return secondary; });
            CHECK(secondary_batch);
            choice = choose_moe_batch_executor(secondary_batch.batch.operands[0], 0, true,
                                               secondary.recipe.workspace.total_bytes);
            CHECK(choice && choice.executor == moe_batch_executor::SECONDARY_DEVICE);
            choice = choose_moe_batch_executor(secondary_batch.batch.operands[0], 0, false,
                                               secondary.recipe.workspace.total_bytes);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::WRONG_QUEUE);

            auto soa                                 = device_batch.batch.operands[0];
            auto soa_canonical                       = std::make_shared<moe_resolved_operand_canonical>(soa.c());
            soa_canonical->recipe.layout             = GGML_LAYOUT_SOA;
            soa_canonical->admitted_recipe_signature = moe_execution_recipe_signature(soa_canonical->recipe);
            soa.canonical                            = soa_canonical;
            choice = choose_moe_batch_executor(soa, 0, true, soa.recipe().workspace.total_bytes);
            CHECK(!choice && choice.reject == moe_batch_reject_reason::RECIPE_MISMATCH);
        }
    }
    moe_workspace_recipe overflow;
    CHECK(!plan_moe_host_workspace({ moe_route_phase::PROMPT, INT64_MAX, INT64_MAX, SIZE_MAX, GGML_TYPE_Q1_0, 0 },
                                   SIZE_MAX, SIZE_MAX, &overflow));
    return true;
}

// One output of the host executor, from ggml-base alone: the weight row dequantized, against the activation row rounded
// through Q8_0 as the executor rounds it, summed in double. It reads none of ggml-cpu's lookup tables, so it holds in a
// process that never initialized the CPU backend, which is how this test runs.
static float host_executor_reference(ggml_type       type,
                                     const uint8_t * weight_row,
                                     const float *   activation_row,
                                     int64_t         K) {
    const auto *         weight_traits = ggml_get_type_traits(type);
    const auto *         q8_traits     = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float>   weight(static_cast<size_t>(K)), activation(static_cast<size_t>(K));
    std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, K));
    weight_traits->to_float(weight_row, weight.data(), K);
    q8_traits->from_float_ref(activation_row, q8.data(), K);
    q8_traits->to_float(q8.data(), activation.data(), K);
    double sum = 0.0;
    for (size_t k = 0; k < weight.size(); ++k) {
        sum += static_cast<double>(weight[k]) * activation[k];
    }
    return static_cast<float>(sum);
}

static bool host_executor_output_matches(float got, float expected) {
    return std::isfinite(got) && std::fabs(got - expected) <= 1e-2f * (1.0f + std::fabs(expected));
}

static bool test_recipe_workspace_follows_the_planned_micro_batch() {
    using namespace ggml_sycl;
    const auto * traits = ggml_sycl_get_type_traits_cpu(GGML_TYPE_NVFP4);
    CHECK(traits && traits->vec_dot);
    const size_t q8_row_bytes = ggml_row_size(traits->vec_dot_type, 64);

    // The planner: one NVFP4 routed expert tensor. The workspace is one micro-batch of tokens, the micro-batch the
    // plan is built for, never top-k times a fixed 512.
    std::vector<placement_tensor_info> inventory;
    placement_tensor_info              item;
    item.name  = "blk.0.ffn_up_exps.weight";
    item.type  = GGML_TYPE_NVFP4;
    item.ne[0] = 64;
    item.ne[1] = 64;
    item.ne[2] = 1;
    item.ne[3] = 1;
    item.size  = ggml_row_size(GGML_TYPE_NVFP4, item.ne[0]) * static_cast<size_t>(item.ne[1]);
    inventory.push_back(item);
    const std::vector<device_budget> devices = {
        { 0, 1, 1 }
    };
    size_t previous = 0;
    for (uint32_t n_ubatch : { 512u, 2048u }) {
        placement_kv_info kv{};
        kv.n_ctx                  = 4096;
        kv.n_ubatch               = n_ubatch;
        kv.n_expert_used          = 8;
        const placement_plan plan = compute_multi_device_plan(devices, inventory, 1, multi_gpu_mode::HYBRID, kv,
                                                              nullptr, 1, host_ledger_budget());
        moe_route_request    request{ moe_route_phase::PROMPT, 64, 64, n_ubatch, GGML_TYPE_NVFP4, 0 };
        moe_workspace_recipe expected;
        CHECK(plan_moe_host_workspace(request, q8_row_bytes, sizeof(size_t) * 4, &expected));
        CHECK(plan.moe_host_recipe_workspace_bytes == expected.total_bytes);
        CHECK(plan.moe_host_recipe_workspace_bytes > previous);
        previous = plan.moe_host_recipe_workspace_bytes;
    }

    // The rule: one row per token, the largest shape wins in either order, nothing for no tokens or no shapes, and
    // an overflow is refused without writing the answer.
    const std::vector<moe_host_recipe_shape> wide_last = {
        { 64, 64,  q8_row_bytes },
        { 64, 128, q8_row_bytes }
    };
    const std::vector<moe_host_recipe_shape> wide_first = {
        { 64, 128, q8_row_bytes },
        { 64, 64,  q8_row_bytes }
    };
    size_t bytes = 1;
    CHECK(placement_moe_host_recipe_workspace_bytes_at(wide_last, 0, &bytes) && bytes == 0);
    bytes = 1;
    CHECK(placement_moe_host_recipe_workspace_bytes_at({}, 512, &bytes) && bytes == 0);
    for (uint32_t n_tokens : { 1u, 512u, 513u, 2048u, 4096u }) {
        moe_route_request    wide_request{ moe_route_phase::PROMPT, 64, 128, n_tokens, GGML_TYPE_NVFP4, 0 };
        moe_workspace_recipe wide;
        CHECK(plan_moe_host_workspace(wide_request, q8_row_bytes, sizeof(size_t) * 4, &wide));
        CHECK(placement_moe_host_recipe_workspace_bytes_at(wide_last, n_tokens, &bytes));
        CHECK(bytes == wide.total_bytes);
        size_t bytes_wide_first = 0;
        CHECK(placement_moe_host_recipe_workspace_bytes_at(wide_first, n_tokens, &bytes_wide_first));
        CHECK(bytes_wide_first == wide.total_bytes);
    }

    // One figure built by hand, not by plan_moe_host_workspace(): a 64x64 shape at 512 tokens. NVFP4's vec-dot type
    // is Q8_0, 34 bytes per 32 values, so one 64-wide activation row is 68 bytes. The regions, each starting on a
    // 64-byte boundary: f32 activations 512 x 64 x 4 = 131072, Q8_0 activations 512 x 68 = 34816 (ends at 165888 =
    // 2592 x 64), f32 output 512 x 64 x 4 = 131072 (ends at 296960 = 4640 x 64), descriptors 512 x 4 x 8 = 16384.
    // No padding is needed, so the total is 313344.
    const std::vector<moe_host_recipe_shape> square = {
        { 64, 64, q8_row_bytes }
    };
    CHECK(q8_row_bytes == 68);
    CHECK(placement_moe_host_recipe_workspace_bytes_at(square, 512, &bytes) && bytes == 313344);
    size_t bytes_1024 = 0;
    CHECK(placement_moe_host_recipe_workspace_bytes_at(square, 1024, &bytes_1024) && bytes_1024 > bytes);

    const std::vector<moe_host_recipe_shape> huge = {
        { INT64_MAX / 2, 64, q8_row_bytes }
    };
    bytes = 7;
    CHECK(!placement_moe_host_recipe_workspace_bytes_at(huge, 4096, &bytes) && bytes == 7);

    // A bad input is refused at every token count, 0 included, and leaves the answer unwritten.
    CHECK(!placement_moe_host_recipe_workspace_bytes_at(square, 512, nullptr));
    CHECK(!placement_moe_host_recipe_workspace_bytes_at(square, 0, nullptr));
    const std::vector<moe_host_recipe_shape> bad_shapes[] = {
        { { 0, 64, q8_row_bytes } },
        { { 64, -1, q8_row_bytes } },
        { { 64, 64, 0 } },
        { { 64, 64, q8_row_bytes }, { -64, 64, q8_row_bytes } },
    };
    for (const std::vector<moe_host_recipe_shape> & bad : bad_shapes) {
        for (uint32_t n_tokens : { 0u, 1u, 512u }) {
            bytes = 7;
            CHECK(!placement_moe_host_recipe_workspace_bytes_at(bad, n_tokens, &bytes) && bytes == 7);
        }
    }
    return true;
}

static bool test_numerical_q1_nvfp4_host_executor() {
    using namespace ggml_sycl;
    int identity = 200;
    for (ggml_type type : { GGML_TYPE_Q1_0, GGML_TYPE_NVFP4 }) {
        const int64_t K = type == GGML_TYPE_Q1_0 ? 128 : 64;
        const int64_t N = 2;
        const auto * traits = ggml_sycl_get_type_traits_cpu(type);
        CHECK(traits && traits->vec_dot);
        const auto * base_traits = ggml_get_type_traits(type);
        CHECK(base_traits && base_traits->from_float_ref && base_traits->to_float);
        const size_t row_size = ggml_row_size(type, K);
        for (moe_route_phase phase : { moe_route_phase::DECODE, moe_route_phase::PROMPT }) {
            const size_t rows = phase == moe_route_phase::DECODE ? 1 : 3;
            // Weight row n is the activations' pattern scaled by n + 1, so the first output is a sum of squares, far
            // from zero: an executor that reads a zero block scale returns exactly 0 there and fails.
            std::vector<uint8_t> weights(row_size * N, 0);
            std::vector<float>   weight_values(static_cast<size_t>(K));
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t k = 0; k < K; ++k) {
                    weight_values[static_cast<size_t>(k)] = float(n + 1) * float(int(k % 13) - 6) / 7.0f;
                }
                base_traits->from_float_ref(weight_values.data(), weights.data() + static_cast<size_t>(n) * row_size,
                                            K);
            }
            std::vector<float> activations(rows * K);
            for (size_t i = 0; i < activations.size(); ++i) activations[i] = float(int(i % 13) - 6) / 7.0f;
            std::vector<float> expected(rows * N);
            for (size_t m = 0; m < rows; ++m) {
                for (int64_t n = 0; n < N; ++n) {
                    expected[m * N + n] =
                        host_executor_reference(type, weights.data() + n * row_size, activations.data() + m * K, K);
                }
            }
            // Positive control: the reference itself is not near zero where the zero-scale defect would hide.
            CHECK(std::fabs(expected[0]) > 1.0f);
            std::vector<float> output(rows * N, 99.0f);
            auto route = route_for(weights.data(), -1, moe_batch_residency::HOST, GGML_LAYOUT_AOS,
                                   GGML_LAYOUT_AOS, identity++);
            route.recipe.request = { phase, K, N, rows, type, 0 };
            CHECK(plan_moe_host_workspace(route.recipe.request, ggml_row_size(traits->vec_dot_type, K),
                                          sizeof(size_t) * 4, &route.recipe.workspace));
            const int32_t ids[] = { 1 };
            auto admitted = build_moe_resolved_batch(ids, 1, 1, 0, [&](int32_t) { return route; });
            CHECK(admitted);
            const size_t bytes = route.recipe.workspace.total_bytes;
            std::vector<uint8_t> storage(bytes + 128);
            void * raw = storage.data();
            size_t available = storage.size();
            void * aligned = std::align(route.recipe.workspace.alignment, bytes, raw, available);
            CHECK(aligned);
            cpu_moe_host_aos_task task;
            task.recipe                    = admitted.batch.operands[0].recipe();
            task.admitted_recipe_signature = admitted.batch.operands[0].admitted_recipe_signature();
            task.weight_lease              = admitted.batch.operands[0].lease();
            task.activations = activations.data();
            task.output = output.data();
            task.workspace = aligned;
            task.workspace_bytes = bytes;
            task.workspace_lease = weight_handle(aligned, 0, GGML_LAYOUT_AOS, identity++, false);
            moe_batch_reject_reason reject;
            CHECK(ggml_sycl_cpu_moe_host_aos_execute(task, &reject));
            for (size_t i = 0; i < output.size(); ++i) {
                if (!host_executor_output_matches(output[i], expected[i])) {
                    std::fprintf(stderr, "FAIL: %s host executor output %zu: got %f, expected %f\n",
                                 ggml_type_name(type), i, output[i], expected[i]);
                    return false;
                }
            }
            task.workspace_bytes = bytes - 1;
            CHECK(!ggml_sycl_cpu_moe_host_aos_execute(task, &reject) &&
                  reject == moe_batch_reject_reason::WORKSPACE_UNDERSIZED);
            task.workspace_bytes = bytes;
            task.workspace = static_cast<uint8_t *>(aligned) + 1;
            task.workspace_lease = weight_handle(task.workspace, 0, GGML_LAYOUT_AOS, identity++, false);
            CHECK(!ggml_sycl_cpu_moe_host_aos_execute(task, &reject));

#if !defined(_WIN32)
            if (phase == moe_route_phase::PROMPT) {
                const long page_size = sysconf(_SC_PAGESIZE);
                CHECK(page_size > 0 && static_cast<size_t>(page_size) >= static_cast<size_t>(K) * sizeof(float));
                void * mapping = mmap(nullptr, static_cast<size_t>(page_size) * 2, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                CHECK(mapping != MAP_FAILED);
                CHECK(mprotect(static_cast<uint8_t *>(mapping) + page_size, static_cast<size_t>(page_size),
                               PROT_NONE) == 0);
                float * one_row = reinterpret_cast<float *>(static_cast<uint8_t *>(mapping) + page_size -
                                                            static_cast<size_t>(K) * sizeof(float));
                for (int64_t k = 0; k < K; ++k) {
                    one_row[k] = float(k % 11) / 5.0f;
                }
                std::vector<float> one_output(N, 7.0f);
                task.activations     = one_row;
                task.output          = one_output.data();
                task.execution_rows  = 1;
                task.workspace       = aligned;
                task.workspace_bytes = bytes;
                task.workspace_lease = weight_handle(aligned, 0, GGML_LAYOUT_AOS, identity++, false);
                CHECK(ggml_sycl_cpu_moe_host_aos_execute(task, &reject));
                for (int64_t n = 0; n < N; ++n) {
                    const float one_expected = host_executor_reference(type, weights.data() + n * row_size, one_row, K);
                    CHECK(host_executor_output_matches(one_output[static_cast<size_t>(n)], one_expected));
                }
                CHECK(munmap(mapping, static_cast<size_t>(page_size) * 2) == 0);
            }
#endif
        }
    }
    return true;
}

// The direct route's host leg runs its tasks as one batch (llama.cpp-lj12, plan Task 27). One-row tasks over ids, each
// expert's tasks far apart in task order: every output row is bit-identical to the single-task executor's on the same
// task, a refusal writes nothing, and an empty batch is a no-op. N = 96 leaves the second 64-row block partial.
static bool test_host_aos_execute_batch_case(ggml_type type, const std::vector<int32_t> & ids, int & identity) {
    using namespace ggml_sycl;
    constexpr int64_t K = 256, N = 96;
    const size_t      n_tasks   = ids.size();
    const size_t      n_experts = size_t(*std::max_element(ids.begin(), ids.end())) + 1;
    const auto *      traits    = ggml_sycl_get_type_traits_cpu(type);
    CHECK(traits && traits->vec_dot);
    const auto * base_traits = ggml_get_type_traits(type);
    CHECK(base_traits && base_traits->from_float_ref);
    const size_t row_size = ggml_row_size(type, K);
    const size_t qrow     = ggml_row_size(traits->vec_dot_type, K);

    std::vector<std::vector<uint8_t>> weights(n_experts, std::vector<uint8_t>(row_size * N, 0));
    std::vector<float>                values(static_cast<size_t>(K));
    for (size_t e = 0; e < n_experts; ++e) {
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                values[static_cast<size_t>(k)] = float(int((k * 5 + n * 3 + int64_t(e) * 11) % 17) - 8) / float(5 + e);
            }
            base_traits->from_float_ref(values.data(), weights[e].data() + static_cast<size_t>(n) * row_size, K);
        }
    }
    // PROMPT recipes admitted for n_tasks rows, so a task that asks for 2 rows passes the shared check and only
    // the batch's one-row rule refuses it.
    std::vector<moe_batch_route> routes;
    for (size_t e = 0; e < n_experts; ++e) {
        auto route =
            route_for(weights[e].data(), -1, moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, identity++);
        route.recipe.request = { moe_route_phase::PROMPT, K, N, n_tasks, type, 0 };
        CHECK(plan_moe_host_workspace(route.recipe.request, qrow, sizeof(size_t) * 4, &route.recipe.workspace));
        routes.push_back(route);
    }
    auto admitted = build_moe_resolved_batch(ids.data(), n_tasks, 1, 0, [&](int32_t id) { return routes[id]; });
    CHECK(admitted && admitted.batch.operands.size() == n_tasks);
    const size_t         bytes = routes[0].recipe.workspace.total_bytes;
    std::vector<uint8_t> storage(bytes + 128);
    void *               raw       = storage.data();
    size_t               available = storage.size();
    void *               aligned   = std::align(routes[0].recipe.workspace.alignment, bytes, raw, available);
    CHECK(aligned);
    const mem_handle workspace_lease = weight_handle(aligned, 0, GGML_LAYOUT_AOS, identity++, false);

    std::vector<float> activations(n_tasks * K);
    for (size_t t = 0; t < n_tasks; ++t) {
        for (int64_t k = 0; k < K; ++k) {
            activations[t * K + static_cast<size_t>(k)] = float((k * 7 + int64_t(t) * 3) % 13) / 4.0f - 1.5f;
        }
    }
    std::vector<float>                 expected(n_tasks * N, 0.0f), output(n_tasks * N, 99.0f);
    std::vector<cpu_moe_host_aos_task> tasks(n_tasks);
    for (size_t t = 0; t < n_tasks; ++t) {
        tasks[t].recipe                    = admitted.batch.operands[t].recipe();
        tasks[t].admitted_recipe_signature = admitted.batch.operands[t].admitted_recipe_signature();
        tasks[t].weight_lease              = admitted.batch.operands[t].lease();
        tasks[t].activations               = activations.data() + t * K;
        tasks[t].output                    = output.data() + t * N;
        tasks[t].workspace                 = aligned;
        tasks[t].workspace_bytes           = bytes;
        tasks[t].workspace_lease           = workspace_lease;
        tasks[t].execution_rows            = 1;
    }
    // Expected: the single-task executor on each task in turn, each into its own row.
    moe_batch_reject_reason reject = moe_batch_reject_reason::NONE;
    for (size_t t = 0; t < n_tasks; ++t) {
        cpu_moe_host_aos_task one = tasks[t];
        one.output                = expected.data() + t * N;
        CHECK(ggml_sycl_cpu_moe_host_aos_execute(one, &reject));
    }
    // Positive control: the reference rows are not zero (a zero block scale returns exactly 0) and two tasks of one
    // expert get different rows, so a batch that hands one task's row to another fails the comparison.
    bool nonzero = false;
    for (float v : expected) {
        nonzero = nonzero || v != 0.0f;
    }
    CHECK(nonzero);
    const size_t twin = size_t(std::find(ids.begin() + 1, ids.end(), ids[0]) - ids.begin());
    CHECK(twin < n_tasks);
    CHECK(std::memcmp(expected.data(), expected.data() + twin * N, N * sizeof(float)) != 0);
    auto untouched = [&]() {
        for (float v : output) {
            if (v != 99.0f) {
                return false;
            }
        }
        return true;
    };
    auto rows_match = [&](size_t t) {
        if (std::memcmp(output.data() + t * N, expected.data() + t * N, N * sizeof(float)) == 0) {
            return true;
        }
        std::fprintf(stderr, "FAIL: %s batch row %zu differs from the single-task executor's\n", ggml_type_name(type),
                     t);
        return false;
    };

    // The batch neither reads nor writes the recipe workspace: a sentinel fill of its storage survives the batch.
    std::fill(storage.begin(), storage.end(), uint8_t(0xA5));
    const std::vector<uint8_t> sentinel = storage;
    std::vector<uint8_t>       q8(n_tasks * qrow);
    size_t                     failed = SIZE_MAX;
    reject                            = moe_batch_reject_reason::RECIPE_MISSING;
    CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::NONE);
    for (size_t t = 0; t < n_tasks; ++t) {
        CHECK(rows_match(t));
    }
    CHECK(storage == sentinel);

    // A let_go that is not set changes nothing; one already set starts no item, writes no row and returns false
    // with no reason and no task named.
    std::atomic<bool> let_go{ false };
    std::fill(output.begin(), output.end(), 99.0f);
    CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed,
                                                   &let_go));
    for (size_t t = 0; t < n_tasks; ++t) {
        CHECK(rows_match(t));
    }
    std::fill(output.begin(), output.end(), 99.0f);
    let_go.store(true);
    failed = SIZE_MAX;
    reject = moe_batch_reject_reason::RECIPE_MISSING;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed,
                                                    &let_go));
    CHECK(reject == moe_batch_reject_reason::NONE && failed == n_tasks && untouched());

    // A q8 buffer one byte short, or none, is refused before anything is written.
    std::fill(output.begin(), output.end(), 99.0f);
    failed = SIZE_MAX;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size() - 1, &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::WORKSPACE_UNDERSIZED && failed == 0 && untouched());
    failed = SIZE_MAX;
    reject = moe_batch_reject_reason::NONE;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, nullptr, q8.size(), &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::WORKSPACE_UNDERSIZED && failed == 0 && untouched());

    // A task of two rows passes the shared check but not the batch's one-row rule: refused by name, nothing
    // written, the task named.
    tasks[4].execution_rows = 2;
    CHECK(ggml_sycl_cpu_moe_host_aos_check(tasks[4], &reject));
    failed = SIZE_MAX;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::RECIPE_MISMATCH && failed == 4 && untouched());
    tasks[4].execution_rows = 1;

    // A task the shared check refuses keeps the check's reason: task 2 with no activations is an invalid request.
    tasks[2].activations = nullptr;
    failed               = SIZE_MAX;
    reject               = moe_batch_reject_reason::NONE;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::INVALID_REQUEST && failed == 2 && untouched());
    tasks[2].activations = activations.data() + 2 * K;

    // Task 3's workspace lease, four ways the check refuses by name: one that resolves to another pointer than the
    // task's workspace, an empty one, one that resolves on a device (a lease made on_device at HOST_DEVICE), and one
    // owned by a real device, which resolves to nothing at HOST_DEVICE.
    std::vector<uint8_t> elsewhere(storage.size());

    struct lease_case {
        mem_handle              lease;
        moe_batch_reject_reason why;
    };

    const lease_case lease_cases[] = {
        { weight_handle(elsewhere.data(), 0, GGML_LAYOUT_AOS, identity++, false),
         moe_batch_reject_reason::POINTER_MISMATCH },
        { mem_handle{}, moe_batch_reject_reason::WORKSPACE_LEASE_MISSING },
        { weight_handle(aligned, mem_handle::HOST_DEVICE, GGML_LAYOUT_AOS, identity++, true),
         moe_batch_reject_reason::WRONG_DEVICE },
        // A lease owned by a real device is a different path: resolve(HOST_DEVICE) of a device-owned handle is null,
        // so the check finds no workspace lease rather than one on the wrong device.
        { weight_handle(aligned, 0, GGML_LAYOUT_AOS, identity++, true),
         moe_batch_reject_reason::WORKSPACE_LEASE_MISSING },
    };
    for (const lease_case & c : lease_cases) {
        tasks[3].workspace_lease = c.lease;
        failed                   = SIZE_MAX;
        reject                   = moe_batch_reject_reason::NONE;
        CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), n_tasks, q8.data(), q8.size(), &reject, &failed));
        CHECK(reject == c.why && failed == 3 && untouched());
    }
    tasks[3].workspace_lease = workspace_lease;

    // No task array for a non-empty batch is an invalid request, and nothing is written.
    failed = SIZE_MAX;
    CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(nullptr, n_tasks, q8.data(), q8.size(), &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::INVALID_REQUEST && failed == 0 && untouched());

    // No tasks: true, nothing written.
    reject = moe_batch_reject_reason::RECIPE_MISSING;
    CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(nullptr, 0, nullptr, 0, &reject, &failed));
    CHECK(reject == moe_batch_reject_reason::NONE && untouched());

    // One task alone, a group of one: its row matches, and no other row is written.
    CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(&tasks[3], 1, q8.data(), qrow, &reject, &failed));
    CHECK(rows_match(3));
    std::fill(output.begin() + 3 * N, output.begin() + 4 * N, 99.0f);
    CHECK(untouched());

    // One task of another shape or type, on its own admitted route and plan, writing its own output.
    auto variant = [&](ggml_type vtype, int64_t vK, int64_t vN, void * weight, float * out,
                       cpu_moe_host_aos_task * task) -> bool {
        const auto * vtraits = ggml_sycl_get_type_traits_cpu(vtype);
        CHECK(vtraits && vtraits->vec_dot);
        auto route = route_for(weight, -1, moe_batch_residency::HOST, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, identity++);
        route.recipe.request = { moe_route_phase::PROMPT, vK, vN, n_tasks, vtype, 0 };
        CHECK(plan_moe_host_workspace(route.recipe.request, ggml_row_size(vtraits->vec_dot_type, vK),
                                      sizeof(size_t) * 4, &route.recipe.workspace));
        CHECK(route.recipe.workspace.total_bytes <= bytes &&
              route.recipe.workspace.alignment == routes[0].recipe.workspace.alignment);
        const int32_t one[]        = { 1 };
        auto          admitted_one = build_moe_resolved_batch(one, 1, 1, 0, [&](int32_t) { return route; });
        CHECK(admitted_one && admitted_one.batch.operands.size() == 1);
        *task                           = tasks[0];
        task->recipe                    = admitted_one.batch.operands[0].recipe();
        task->admitted_recipe_signature = admitted_one.batch.operands[0].admitted_recipe_signature();
        task->weight_lease              = admitted_one.batch.operands[0].lease();
        task->workspace_bytes           = route.recipe.workspace.total_bytes;
        task->output                    = out;
        return true;
    };

    // A narrower shape: N = 40 is one item, so a task of it alone runs the serial item path.
    constexpr int64_t     N_small = 40;
    std::vector<float>    small_expected(N_small, 0.0f), small_output(N_small, 99.0f);
    cpu_moe_host_aos_task small;
    CHECK(variant(type, K, N_small, weights[1].data(), small_expected.data(), &small));
    CHECK(ggml_sycl_cpu_moe_host_aos_execute(small, &reject));
    small.output = small_output.data();
    CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(&small, 1, q8.data(), qrow, &reject, &failed));
    CHECK(std::memcmp(small_output.data(), small_expected.data(), N_small * sizeof(float)) == 0);

    // A task whose N, K or type differs from task 0's passes the shared check, and the batch refuses it by name as a
    // recipe mismatch before anything is written: N = 40, K = 128, and the other of NVFP4 and Q1_0.
    const ggml_type other_type = type == GGML_TYPE_NVFP4 ? GGML_TYPE_Q1_0 : GGML_TYPE_NVFP4;
    const auto *    other_base = ggml_get_type_traits(other_type);
    CHECK(other_base && other_base->from_float_ref);
    const size_t         other_row = ggml_row_size(other_type, K);
    std::vector<uint8_t> other_weight(other_row * N, 0);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            values[static_cast<size_t>(k)] = float(int((k * 3 + n * 7) % 11) - 5) / 4.0f;
        }
        other_base->from_float_ref(values.data(), other_weight.data() + static_cast<size_t>(n) * other_row, K);
    }
    std::vector<float>    narrow_output(N, 99.0f), typed_output(N, 99.0f);
    cpu_moe_host_aos_task narrow, typed;
    CHECK(variant(type, 128, N, weights[1].data(), narrow_output.data(), &narrow));
    CHECK(variant(other_type, K, N, other_weight.data(), typed_output.data(), &typed));

    // Controls: each variant alone is a batch of one that matches the single-task executor bit-exactly, with rows
    // that are not all zero. K = 128 reads the first half of each weight row as written, whole blocks of both types.
    for (cpu_moe_host_aos_task * solo : { &narrow, &typed }) {
        std::vector<float> solo_expected(N, 0.0f), solo_output(N, 99.0f);
        float * const      kept = solo->output;
        solo->output            = solo_expected.data();
        CHECK(ggml_sycl_cpu_moe_host_aos_execute(*solo, &reject));
        solo->output = solo_output.data();
        CHECK(ggml_sycl_cpu_moe_host_aos_execute_batch(solo, 1, q8.data(), q8.size(), &reject, &failed));
        CHECK(std::memcmp(solo_output.data(), solo_expected.data(), N * sizeof(float)) == 0);
        CHECK(std::any_of(solo_expected.begin(), solo_expected.end(), [](float v) { return v != 0.0f; }));
        solo->output = kept;
    }
    std::fill(small_output.begin(), small_output.end(), 99.0f);
    for (const cpu_moe_host_aos_task * odd : { &small, &narrow, &typed }) {
        CHECK(ggml_sycl_cpu_moe_host_aos_check(*odd, &reject));
        const cpu_moe_host_aos_task mixed[] = { tasks[0], tasks[1], *odd };
        failed                              = SIZE_MAX;
        reject                              = moe_batch_reject_reason::NONE;
        CHECK(!ggml_sycl_cpu_moe_host_aos_execute_batch(mixed, 3, q8.data(), q8.size(), &reject, &failed));
        CHECK(reject == moe_batch_reject_reason::RECIPE_MISMATCH && failed == 2 && untouched());
    }
    for (const std::vector<float> * out : { &small_output, &narrow_output, &typed_output }) {
        for (float v : *out) {
            CHECK(v == 99.0f);
        }
    }
    return true;
}

// Seven tasks quantize their activations serially; thirteen tasks over four experts are more than the batch's
// quantize grain of 8, so under TBB they quantize in the CPU arena's parallel_for.
static bool test_host_aos_execute_batch() {
    int                        identity = 300;
    const std::vector<int32_t> seven    = { 0, 1, 0, 2, 1, 0, 2 };
    const std::vector<int32_t> thirteen = { 0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0, 2 };
    for (ggml_type type : { GGML_TYPE_NVFP4, GGML_TYPE_Q1_0 }) {
        for (const std::vector<int32_t> * ids : { &seven, &thirteen }) {
            CHECK(test_host_aos_execute_batch_case(type, *ids, identity));
        }
    }
    return true;
}

static bool test_decode_admission_is_route_mode_independent() {
    int           local = 13;
    const int32_t ids[] = { 2, 2 };

    // An all-local placement plan still admits every occurrence into one batch.
    int  planned_calls  = 0;
    auto all_local_plan = ggml_sycl::build_moe_resolved_batch(ids, 2, 2, 0, [&](int32_t) {
        ++planned_calls;
        return route_for(&local, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS,
                         13);
    });
    CHECK(all_local_plan);
    // llama.cpp-iikr (memo_hit fix, design note c-2cc8): was `planned_calls
    // == 2` -- same superseded per-occurrence contract as the calls==3 fix
    // above (0c24bd91f/llama.cpp-e3xj). ids={2,2} is 1 unique expert, so the
    // resolver is called once, not twice; the batch itself still admits
    // both occurrences (checked immediately below).
    CHECK(planned_calls == 1);
    CHECK(all_local_plan.batch.operands.size() == 2);
    for (const auto & operand : all_local_plan.batch.operands) {
        auto choice = ggml_sycl::choose_moe_batch_executor(operand, 0, true, 0);
        CHECK(choice && choice.executor == ggml_sycl::moe_batch_executor::PRIMARY_DEVICE);
    }

    // No placement plan/nonhybrid residency follows the same retained contract.
    int  unplanned_calls = 0;
    auto no_plan         = ggml_sycl::build_moe_resolved_batch(ids, 2, 2, 0, [&](int32_t) {
        ++unplanned_calls;
        auto route =
            route_for(&local, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 13);
        route.plan_found = false;
        return route;
    });
    CHECK(no_plan);
    // Same fix as planned_calls above: 1 unique expert, 1 resolver call.
    CHECK(unplanned_calls == 1);
    CHECK(no_plan.batch.expert_ids == std::vector<int32_t>({ 2, 2 }));
    return true;
}

// STAGED_RING (llama.cpp-o9uw): a plan-host expert answers PRIMARY_DEVICE only as a staged ring slot. The route
// matches the plan only under that transfer, and the recipe validator admits it only as PRIMARY_DEVICE on the submit
// device and queue with a ready event.
static ggml_sycl::moe_batch_route staged_route_for(void * ptr, int identity) {
    auto route =
        route_for(ptr, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_SOA, GGML_LAYOUT_AOS, identity);
    route.planned_on_device    = false;
    route.planned_device       = ggml_sycl::mem_handle::HOST_DEVICE;
    route.has_ready_event      = true;
    route.ready_event          = sycl::event{};
    route.recipe.request.phase = ggml_sycl::moe_route_phase::PROMPT;
    route.recipe.request.rows  = 2;
    route.recipe.transfer      = ggml_sycl::moe_recipe_transfer::STAGED_RING;
    route.recipe_reason        = "staged-ring";
    return route;
}

// A two-token prompt build: expert 5 resolves to `staged`, expert 7 to `resident`.
static ggml_sycl::moe_resolved_batch_result build_staged_pair(const ggml_sycl::moe_batch_route & staged,
                                                              const ggml_sycl::moe_batch_route & resident) {
    const int32_t ids[] = { 5, 7 };
    return ggml_sycl::build_moe_resolved_batch(ids, 2, 1, 0, [&](int32_t id) { return id == 5 ? staged : resident; });
}

static bool test_staged_ring_route_contract() {
    int  staged = 21, resident = 22;
    auto resident_route =
        route_for(&resident, 0, ggml_sycl::moe_batch_residency::PRIMARY_DEVICE, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, 22);
    resident_route.recipe.request.phase = ggml_sycl::moe_route_phase::PROMPT;
    resident_route.recipe.request.rows  = 2;

    // Served: the staged expert is a PRIMARY_DEVICE operand with its ready event; the helpers name it alone.
    auto served = build_staged_pair(staged_route_for(&staged, 21), resident_route);
    CHECK(served);
    CHECK(served.batch.operands.size() == 2);
    const auto & op = served.batch.operands[0];
    CHECK(op.expert_id == 5 && op.residency() == ggml_sycl::moe_batch_residency::PRIMARY_DEVICE);
    CHECK(op.recipe().transfer == ggml_sycl::moe_recipe_transfer::STAGED_RING && op.has_ready_event());
    auto choice = ggml_sycl::choose_moe_batch_executor(op, 0, false, 0);
    CHECK(choice && choice.executor == ggml_sycl::moe_batch_executor::PRIMARY_DEVICE);
    std::vector<sycl::event> ready;
    CHECK(ggml_sycl::moe_batch_staged_ring_experts(served.batch, &ready) == std::vector<int32_t>({ 5 }));
    CHECK(ready.size() == 1);
    CHECK(ggml_sycl::moe_batch_names_staged_ring(served.batch));

    // A batch with no staged operand names none.
    auto plain = build_staged_pair(resident_route, resident_route);
    CHECK(plain && ggml_sycl::moe_batch_staged_ring_experts(plain.batch).empty());
    CHECK(!ggml_sycl::moe_batch_names_staged_ring(plain.batch));

    // A plan-host expert claiming PRIMARY_DEVICE under any other transfer is a plan mismatch.
    auto unstaged            = staged_route_for(&staged, 21);
    unstaged.recipe.transfer = ggml_sycl::moe_recipe_transfer::NONE;
    CHECK(build_staged_pair(unstaged, resident_route).reject == ggml_sycl::moe_batch_reject_reason::PLAN_MISMATCH);

    // The recipe validator refuses a staged slot without its ready event, on another executor, queue or owner.
    auto refused_choice = [&](void (*spoil)(ggml_sycl::moe_batch_route &)) {
        auto route = staged_route_for(&staged, 21);
        spoil(route);
        auto result = build_staged_pair(route, resident_route);
        if (!result) {
            return ggml_sycl::moe_batch_reject_reason::NONE;
        }
        return ggml_sycl::choose_moe_batch_executor(result.batch.operands[0], 0, true, 0).reject;
    };
    CHECK(refused_choice([](ggml_sycl::moe_batch_route & r) { r.has_ready_event = false; }) ==
          ggml_sycl::moe_batch_reject_reason::RECIPE_MISMATCH);
    CHECK(refused_choice([](ggml_sycl::moe_batch_route & r) {
              r.recipe.kind = ggml_sycl::moe_batch_executor::SECONDARY_DEVICE;
          }) == ggml_sycl::moe_batch_reject_reason::RECIPE_MISMATCH);
    CHECK(refused_choice([](ggml_sycl::moe_batch_route & r) { r.recipe.queue = ggml_sycl::moe_recipe_queue::OWNER; }) ==
          ggml_sycl::moe_batch_reject_reason::RECIPE_MISMATCH);
    CHECK(refused_choice([](ggml_sycl::moe_batch_route & r) { r.recipe.owner_device = 1; }) ==
          ggml_sycl::moe_batch_reject_reason::RECIPE_MISMATCH);
    return true;
}

// The prompt admission cache's reuse predicate (llama.cpp-o9uw): a bundle naming a staged ring slot answers only in the
// graph that built it, since the next micro-batch's copies overwrite its slots; any other entry answers as before,
// whatever the graph.
static bool test_admission_entry_reuse_is_graph_keyed_for_staged_bundles() {
    CHECK(ggml_sycl::test_moe_admission_entry_reusable(true, false, 1, 2));
    CHECK(ggml_sycl::test_moe_admission_entry_reusable(true, true, 7, 7));
    CHECK(!ggml_sycl::test_moe_admission_entry_reusable(true, true, 7, 8));
    CHECK(!ggml_sycl::test_moe_admission_entry_reusable(false, false, 1, 1));
    CHECK(!ggml_sycl::test_moe_admission_entry_reusable(false, true, 3, 3));
    return true;
}

// The graph-local ID snapshot a layer's roles share (g_moe_ids_d2h_cache). Its key is the ids tensor's identity, device
// and view offset, and a held entry answers when the element count matches; shape, stride, contents, the replan epoch,
// the queue and a replay are not in the key, so the graph boundary is what drops a snapshot. A copy is counted by what
// the snapshot reads back: the host ids buffer is rewritten between calls, so a call handed the old values was handed a
// reused snapshot, and one handed the new values copied. The replan epoch, the queue and a replay have no host seam
// here: the snapshot waits for its copy before it returns and holds no queue or event past the call.
static bool test_ids_snapshot_is_shared_by_roles_and_dropped_at_the_graph_boundary() {
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: no SYCL device for the ID snapshot case\n");
        return true;
    }
    ggml_init_params params{};
    params.mem_size   = 1 << 16;
    params.no_alloc   = true;
    ggml_context * ctx = ggml_init(params);
    ggml_tensor *  ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 3);
    ggml_tensor *  other = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 3);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }
    auto put = [](ggml_tensor * t, int32_t base) {
        auto * d = static_cast<int32_t *>(t->data);
        for (int i = 0; i < 12; ++i) {
            d[i] = base + i;
        }
    };
    auto first = [&](ggml_tensor * t) {
        std::vector<int32_t> v;
        return ggml_sycl::test_moe_ids_snapshot(backend, t, &v) ? v : std::vector<int32_t>{ -1 };
    };
    auto seq = [](int32_t base, int n) {
        std::vector<int32_t> v;
        for (int i = 0; i < n; ++i) {
            v.push_back(base + i);
        }
        return v;
    };
    // Two ids per token in a packed [2 x 3] view of a [4 x 3] buffer, so a stride change can keep the element count.
    for (ggml_tensor * t : { ids, other }) {
        t->ne[0] = 2;
        t->nb[1] = 2 * sizeof(int32_t);
    }
    ggml_sycl::test_moe_ids_snapshot_new_graph();
    put(ids, 10);
    put(other, 50);

    bool ok = true;
    // Role reuse: gate copies, up and down are handed the same snapshot even though the buffer changed under it.
    ok = ok && first(ids) == seq(10, 6);
    put(ids, 20);
    ok = ok && first(ids) == seq(10, 6) && first(ids) == seq(10, 6);
    // A different ids tensor has its own key and its own copy; the first one's snapshot is untouched.
    ok = ok && first(other) == seq(50, 6) && first(ids) == seq(10, 6);
    // Changed shape under the same identity: the element count differs, so the held snapshot is dropped and copied again.
    ids->ne[1] = 2;
    ok = ok && first(ids) == seq(20, 4);
    ids->ne[1] = 3;
    // The graph boundary (a prompt to decode switch, a replan or the next graph) drops every snapshot: new contents at
    // the same address are read back, and so is a stride change that keeps the element count.
    ggml_sycl::test_moe_ids_snapshot_new_graph();
    put(ids, 30);
    ok = ok && first(ids) == seq(30, 6);
    ggml_sycl::test_moe_ids_snapshot_new_graph();
    ids->ne[1] = 1;
    ok = ok && first(ids) == seq(30, 2);
    ggml_sycl::test_moe_ids_snapshot_new_graph();
    ids->ne[1] = 3;
    ids->nb[1] = 4 * sizeof(int32_t);
    ok = ok && first(ids) == std::vector<int32_t>({ 30, 31, 34, 35, 38, 39 });
    ggml_sycl::test_moe_ids_snapshot_new_graph();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    CHECK(ok);
    return true;
}

int main() {
    if (!test_host_primary_secondary_mixed_and_occurrences() || !test_explicit_planned_alternate_on_submit_device() ||
        !test_canonical_bind_is_zero_based_and_exact() || !test_identity_sharing_and_ready_event() || !test_executor_choice_is_residency_and_capability_driven() ||
        !test_indexed_lease_contract() || !test_owned_direct_slice_route_acceptance() || !test_fail_closed_contract() ||
        !test_prompt_local_view_uses_exact_retained_handles() ||
        !test_planned_prompt_hybrid_identity_readiness_and_layout_miss() ||
        !test_retained_role_alignment_and_terminal_transaction() || !test_recipe_matrix_workspace_and_immutability() ||
        !test_recipe_workspace_follows_the_planned_micro_batch() || !test_numerical_q1_nvfp4_host_executor() ||
        !test_host_aos_execute_batch() || !test_decode_admission_is_route_mode_independent()) {
        return 1;
    }
    if (!test_staged_ring_route_contract() || !test_admission_entry_reuse_is_graph_keyed_for_staged_bundles() ||
        !test_ids_snapshot_is_shared_by_roles_and_dropped_at_the_graph_boundary()) {
        return 1;
    }
    std::puts("PASS: retained MoE route-batch host contract");
    return 0;
}

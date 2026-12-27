// llama.cpp-8vq2: a context CLAIMS its planned dense scratch when it publishes its plan; holding the bytes is not enough.
//
// B70, Muse Glimmer 1.5 30B Q4_K with its drafter: the RUNTIME zone (698.9 MB) had 301.8 MB free when the target's
// graph asked for the 253.5 MB f16 weight copy, and no piece of the free bytes was that large. The hold is a byte count,
// so it admitted the target's 220 MB compute buffer (301.8 MB stayed free, more than the 282.8 MB held), and the free
// bytes were then the 155 MB hole the smaller buffer had left and a 146.7 MB tail. Every prompt failed.
//
// The same refusal without a drafter: Qwen3.8-27B Q4_K_M with its image projector, a 851.2 MB zone, 267.7 MB free and
// no piece of the 170.0 MB weight copy. There the recurrent state and the projector's compute buffer share the zone, and
// the target's compute buffer, given back and reserved again at one size, lands in the larger tail and not in its hole.
//
// Both runs' allocations are replayed with their sizes, the claims as ggml_sycl_run_runtime_context_transaction()
// makes them and the other buffers as unified_alloc serves them, each twice:
//
//   publish     claims the whole dense plan: every planned buffer is there. A compute buffer that no free piece holds
//               takes the KV zone, also where the free bytes are more than it (it went to raw device memory).
//   control     claims the Q8_1 buffer alone, as the publish did before: the f16 weight copy is refused with the run's
//               free bytes. Without it, a green publish arm would also be what a sequence that cannot fragment looks like.
//
// And
//
//   the claim   follows a smaller plan down (a rung of the micro-batch ladder that lost), leaves a buffer an in-op growth
//               took past an unchanged plan, and reports a plan the zone cannot meet.
//
// The cache is a real unified_cache on the OpenCL CPU device, registered through unified_cache_register_for_queue(): no
// GPU. No allocation's bytes are written.
//
// Usage:
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-dense-scratch-claim

#include "common.hpp"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <cstdio>
#include <cstdlib>

// The retire marker of the claim cases, a kernel name of this binary's own. The library has kernels of the context's
// marker names too, and the runtime may build its image for one, which records a build option the CPU compiler rejects.
struct claim_case_retire_marker;

namespace {

using ggml_sycl::alloc_handle;
using ggml_sycl::alloc_request;
using ggml_sycl::planned_dense_scratch_plan;
using ggml_sycl::unified_cache;
using ggml_sycl::vram_zone_id;

using q8_scratch  = ggml_backend_sycl_context::mmvq_q8_activation_cache_t;
using f16_scratch = ggml_backend_sycl_context::dequant_f16_scratch_t;

constexpr size_t MiB         = 1024 * 1024;
constexpr size_t MOCK_BUDGET = 1800 * MiB;
constexpr int    MOCK_DEVICE = 0;
// The mock's RUNTIME zone, sized for the larger run; a run with a smaller one holds the difference back first.
constexpr size_t RUNTIME_MB  = 852;

// The drafted run's zone, and its compute buffers: the target's, the drafter's, and the target's second reservation.
constexpr size_t DRAFTED_ZONE         = 6989 * MiB / 10;
constexpr size_t TARGET_COMPUTE       = 155 * MiB;
constexpr size_t DRAFT_COMPUTE        = 14788 * MiB / 100;
constexpr size_t TARGET_COMPUTE_GROWN = 220 * MiB;

// The projector run's zone, recurrent state, target compute buffer and the projector's compute chunk in that zone.
constexpr size_t PROJECTOR_ZONE    = 8512 * MiB / 10;
constexpr size_t RECURRENT_STATE   = 1496 * MiB / 10;
constexpr size_t QWEN_COMPUTE      = 122 * MiB;
constexpr size_t PROJECTOR_COMPUTE = 2853 * MiB / 10;

int g_failures = 0;

void check(bool ok, const char * what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) {
        g_failures++;
    }
}

double mib(size_t bytes) {
    return static_cast<double>(bytes) / MiB;
}

// The run's plans at n_ubatch 512: the target's and the drafter's.
planned_dense_scratch_plan target_plan() {
    planned_dense_scratch_plan plan;
    plan.q8_bytes       = 22464 * 512;
    plan.f16_src0_bytes = 2535 * MiB / 10;
    plan.f16_src1_bytes = 39936 * 512;
    return plan;
}

planned_dense_scratch_plan draft_plan() {
    planned_dense_scratch_plan plan;
    plan.q8_bytes       = 37440 * 512;
    plan.f16_src0_bytes = 32 * MiB / 10;
    plan.f16_src1_bytes = 13312 * 512;
    return plan;
}

planned_dense_scratch_plan projector_run_plan() {
    planned_dense_scratch_plan plan;
    plan.q8_bytes       = 96 * MiB / 10;
    plan.f16_src0_bytes = 170 * MiB;
    plan.f16_src1_bytes = 17 * MiB;
    return plan;
}

// One backend context's dense scratch and its part of the device's hold.
struct dense_scratch {
    q8_scratch     q8;
    f16_scratch    src0{ "mul-mat-dequant-f16-src0" };
    f16_scratch    src1{ "mul-mat-dequant-f16-src1" };
    const uint64_t owner = ggml_sycl::unified_cache_mint_planned_scratch_owner();

    // As ggml_sycl_planned_scratch_hold_refresh() publishes it.
    void hold(const planned_dense_scratch_plan & plan) {
        const ggml_sycl::zone_planned_buffer buffers[] = {
            { plan.q8_bytes,       q8.capacity(MOCK_DEVICE)   },
            { plan.f16_src0_bytes, src0.capacity(MOCK_DEVICE) },
            { plan.f16_src1_bytes, src1.capacity(MOCK_DEVICE) },
        };
        size_t bytes = 0;
        if (!ggml_sycl::zone_planned_scratch_hold_bytes(buffers, 3, &bytes)) {
            check(false, "the hold's bytes can be summed");
        }
        ggml_sycl::unified_cache_set_planned_scratch_hold(MOCK_DEVICE, bytes, owner);
    }

    // A context's publish: what it claims, then its hold.
    void publish(const planned_dense_scratch_plan & plan, bool claim_all, sycl::queue & q) {
        if (claim_all) {
            const ggml_sycl_dense_scratch_claim held =
                ggml_sycl_claim_planned_dense_scratch(q8, src0, src1, plan, MOCK_DEVICE, q);
            check(held.q8 && held.src0 && held.src1, "the publish claimed every buffer of its plan");
        } else {
            check(ggml_sycl_planned_scratch_claim(q8, plan.q8_bytes, MOCK_DEVICE, q),
                  "the publish claimed its Q8_1 buffer");
        }
        hold(plan);
    }

    ~dense_scratch() { ggml_sycl::unified_cache_release_planned_scratch_hold(MOCK_DEVICE, owner); }
};

// A request in the RUNTIME zone. As `compute`, the scheduler's compute buffer: the KV zone before raw device memory.
alloc_handle runtime_buffer(sycl::queue & q, size_t size, bool compute) {
    alloc_request req{};
    req.queue                                          = &q;
    req.device                                         = MOCK_DEVICE;
    req.size                                           = size;
    req.alignment                                      = 64;
    req.intent.role                                    = ggml_sycl::alloc_role::COMPUTE;
    req.intent.category                                = ggml_sycl::runtime_category::COMPUTE;
    req.intent.cohort_id                               = "8vq2_compute";
    req.intent.constraints.must_device                 = true;
    req.intent.constraints.prefer_vram_zone            = vram_zone_id::RUNTIME;
    req.intent.constraints.spill_to_kv_zone_before_raw = compute;
    alloc_handle handle;
    check(ggml_sycl::unified_alloc(req, &handle) && handle.ptr != nullptr, "the buffer was served");
    return handle;
}

const char * arm_name(bool claim_all) {
    return claim_all ? "publish claims the whole plan" : "control: publish claims the Q8_1 buffer alone";
}

void run_the_drafted_sequence(unified_cache * cache, sycl::queue & q, bool claim_all) {
    printf("drafted run, %s:\n", arm_name(claim_all));
    alloc_handle rest_of_zone = runtime_buffer(q, cache->zone_capacity(vram_zone_id::RUNTIME) - DRAFTED_ZONE, false);
    const planned_dense_scratch_plan tp = target_plan();
    const planned_dense_scratch_plan dp = draft_plan();

    dense_scratch target;
    dense_scratch draft;

    // The load announced the drafter: its set is held until its context publishes.
    draft.hold(dp);
    target.publish(tp, claim_all, q);
    alloc_handle target_compute = runtime_buffer(q, TARGET_COMPUTE, true);
    draft.publish(dp, claim_all, q);
    alloc_handle draft_compute = runtime_buffer(q, DRAFT_COMPUTE, true);
    // The target's context reserves its compute buffer again, larger.
    check(ggml_sycl::unified_free(target_compute), "the first compute buffer was given back");
    alloc_handle grown = runtime_buffer(q, TARGET_COMPUTE_GROWN, true);

    const size_t free_bytes = cache->zone_available(vram_zone_id::RUNTIME);
    const size_t largest    = cache->zone_largest_free(vram_zone_id::RUNTIME);
    printf("  RUNTIME zone: %.1f MiB free, largest piece %.1f MiB, grown compute buffer in zone %d\n", mib(free_bytes),
           mib(largest), static_cast<int>(grown.vram_zone));

    // What the two contexts' graphs draw.
    const bool target_src0 = target.src0.ensure_buffer(tp.f16_src0_bytes, MOCK_DEVICE, q) != nullptr;
    if (claim_all) {
        check(grown.vram_zone == vram_zone_id::KV,
              "the grown compute buffer found no room in the RUNTIME zone and took the KV zone");
        const bool rest = target.src1.ensure_buffer(tp.f16_src1_bytes, MOCK_DEVICE, q) != nullptr &&
                          target.q8.ensure_buffer(tp.q8_bytes, MOCK_DEVICE, q) != nullptr &&
                          draft.src0.ensure_buffer(dp.f16_src0_bytes, MOCK_DEVICE, q) != nullptr &&
                          draft.src1.ensure_buffer(dp.f16_src1_bytes, MOCK_DEVICE, q) != nullptr &&
                          draft.q8.ensure_buffer(dp.q8_bytes, MOCK_DEVICE, q) != nullptr;
        check(target_src0, "the target's f16 weight copy is there");
        check(rest, "every other planned buffer of both contexts is there");
        check(target.src0.stats(MOCK_DEVICE).allocs == 1 && draft.src0.stats(MOCK_DEVICE).allocs == 1,
              "each was allocated once, at its context's publish");
    } else {
        check(grown.vram_zone == vram_zone_id::RUNTIME, "the hold admitted the grown compute buffer");
        check(free_bytes > 301 * MiB && free_bytes < 303 * MiB, "the zone has the run's 301.8 MB free");
        check(largest < tp.f16_src0_bytes, "and no piece of it holds the f16 weight copy");
        check(!target_src0, "the f16 weight copy is refused, as in the run");
    }

    check(ggml_sycl::unified_free(draft_compute) && ggml_sycl::unified_free(grown) &&
              ggml_sycl::unified_free(rest_of_zone),
          "the buffers went back");
}

void run_the_projector_sequence(unified_cache * cache, sycl::queue & q, bool claim_all) {
    printf("projector run, %s:\n", arm_name(claim_all));
    alloc_handle rest_of_zone = runtime_buffer(q, cache->zone_capacity(vram_zone_id::RUNTIME) - PROJECTOR_ZONE, false);
    const planned_dense_scratch_plan plan = projector_run_plan();

    dense_scratch target;

    target.publish(plan, claim_all, q);
    alloc_handle state   = runtime_buffer(q, RECURRENT_STATE, false);
    alloc_handle compute = runtime_buffer(q, QWEN_COMPUTE, true);
    // The warm-up graph draws the activation copy alone.
    check(target.src1.ensure_buffer(plan.f16_src1_bytes, MOCK_DEVICE, q) != nullptr, "the warm-up has its f16 copy");
    target.hold(plan);
    alloc_handle projector = runtime_buffer(q, PROJECTOR_COMPUTE, true);
    check(ggml_sycl::unified_free(compute), "the first compute buffer was given back");
    alloc_handle again = runtime_buffer(q, QWEN_COMPUTE, true);

    const size_t free_bytes = cache->zone_available(vram_zone_id::RUNTIME);
    const size_t largest    = cache->zone_largest_free(vram_zone_id::RUNTIME);
    printf("  RUNTIME zone: %.1f MiB free, largest piece %.1f MiB\n", mib(free_bytes), mib(largest));
    check(state.vram_zone == vram_zone_id::RUNTIME && projector.vram_zone == vram_zone_id::RUNTIME &&
              again.vram_zone == vram_zone_id::RUNTIME,
          "the state and the compute buffers are in the RUNTIME zone");

    const bool src0 = target.src0.ensure_buffer(plan.f16_src0_bytes, MOCK_DEVICE, q) != nullptr;
    if (claim_all) {
        check(src0 && target.src0.stats(MOCK_DEVICE).allocs == 1, "the f16 weight copy is there since the publish");
    } else {
        check(free_bytes > 267 * MiB && free_bytes < 269 * MiB, "the zone has the run's 267.7 MB free");
        check(largest < plan.f16_src0_bytes && !src0, "and the f16 weight copy is refused, as in the run");
    }

    check(ggml_sycl::unified_free(state) && ggml_sycl::unified_free(projector) && ggml_sycl::unified_free(again) &&
              ggml_sycl::unified_free(rest_of_zone),
          "the buffers went back");
}

void run_the_claim_cases(unified_cache * cache, sycl::queue & q) {
    printf("the claim:\n");
    const size_t base = cache->zone_used(vram_zone_id::RUNTIME);
    ggml_backend_sycl_context::planned_runtime_scratch_t<claim_case_retire_marker> buffer{ "8vq2_claim_case" };

    const auto claim = [&](size_t planned) {
        return ggml_sycl_planned_scratch_claim(buffer, planned, MOCK_DEVICE, q);
    };
    const auto capacity = [&]() {
        return buffer.capacity(MOCK_DEVICE);
    };

    bool claimed = claim(200 * MiB);
    check(claimed && capacity() >= 200 * MiB, "a claim leaves the buffer holding its plan");
    check(buffer.ensure_buffer(220 * MiB, MOCK_DEVICE, q) != nullptr, "an op grows the buffer past the plan");
    claimed = claim(200 * MiB);
    check(claimed && capacity() >= 220 * MiB, "a claim of the unchanged plan leaves the grown buffer");
    claimed = claim(100 * MiB);
    check(claimed && capacity() >= 100 * MiB && capacity() < 200 * MiB,
          "a claim of a smaller plan gives the larger buffer back");
    q.wait();
    (void) ggml_sycl::drain_retained_handles(true);
    check(cache->zone_used(vram_zone_id::RUNTIME) - base < 101 * MiB, "and the zone holds the smaller one alone");

    const size_t held = capacity();
    claimed           = claim((RUNTIME_MB + 1) * MiB);
    check(!claimed, "a plan the zone cannot meet is reported");
    check(capacity() == held, "and the buffer keeps what it held");
}

}  // namespace

int main(int, char ** argv) {
    // A bare run must not reach a GPU. A plain setenv() here is too late (oneCCL makes libsycl memoize the selector
    // before main()), so this re-execs; under ctest the registration already sets it.
    sycl_test_selector_fallback(argv, "opencl:cpu");

    setenv("GGML_SYCL_UNIFIED_CACHE_MODE", "per_device", 1);
    setenv("GGML_SYCL_COMPUTE_ARENA_MB", "1", 1);
    setenv("GGML_SYCL_RUNTIME_ARENA_MB", "852", 1);
    unsetenv("GGML_SYCL_NONFA_ATTN_SCRATCH_MB");
    unsetenv("GGML_SYCL_STRICT_LEASES");
    ggml_sycl::set_unified_cache_budget(MOCK_BUDGET);

    sycl::queue     q{ sycl::cpu_selector_v, sycl::property::queue::in_order{} };
    unified_cache * cache = ggml_sycl::unified_cache_register_for_queue(MOCK_DEVICE, q);
    if (cache == nullptr || !cache->arena_active()) {
        fprintf(stderr, "VOID: the mock cache has no arena\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    const size_t runtime_cap = cache->zone_capacity(vram_zone_id::RUNTIME);
    printf("mock: RUNTIME zone %.1f MiB, KV zone %.1f MiB available\n", mib(runtime_cap),
           mib(cache->zone_available(vram_zone_id::KV)));
    check(runtime_cap >= RUNTIME_MB * MiB && runtime_cap < (RUNTIME_MB + 1) * MiB,
          "the RUNTIME zone has the size asked for (required: the sequences are sized against it)");
    check(cache->zone_available(vram_zone_id::KV) >= 2 * TARGET_COMPUTE_GROWN,
          "the KV zone has room for a compute buffer (required)");

    if (g_failures == 0) {
        const size_t runtime_base = cache->zone_used(vram_zone_id::RUNTIME);
        const size_t kv_base      = cache->zone_used(vram_zone_id::KV);
        for (const auto sequence : { run_the_drafted_sequence, run_the_projector_sequence }) {
            for (const bool claim_all : { true, false }) {
                sequence(cache, q, claim_all);
                q.wait();
                (void) ggml_sycl::drain_retained_handles(true);
                check(cache->zone_used(vram_zone_id::RUNTIME) == runtime_base &&
                          cache->zone_used(vram_zone_id::KV) == kv_base,
                      "releasing the contexts left both zones as they were");
            }
        }
        run_the_claim_cases(cache, q);
        q.wait();
        (void) ggml_sycl::drain_retained_handles(true);
    }

    check(ggml_sycl::shutdown_unified_cache(), "the cache shut down");

    if (g_failures != 0) {
        printf("FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test-sycl-dense-scratch-claim: all ok\n");
    return 0;
}

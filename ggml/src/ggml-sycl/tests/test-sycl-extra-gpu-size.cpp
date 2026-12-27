// Host-only, no GPU required: right-sizes ggml_tensor_extra_gpu (llama.cpp-h9uv).
//
// RED on master (measured via a standalone `icpx -fsycl` compile of
// common.hpp + a sizeof probe, 2026-09-07, no build/ needed):
//   sizeof(ggml_tensor_extra_gpu) = 277,712 B
// GGML_SYCL_MAX_DEVICES=48 (ggml-sycl.h) sizes 33 device-indexed arrays on
// this one struct. A Mistral pp1024 decode allocates/releases 838 such
// extras per graph rebuild -- 838 x 277,712 B = ~222 MB of host RSS churned
// through glibc's brk heap every rebuild, fragmenting it (llama.cpp-dfo0/L1,
// llama.cpp-asdt c-871e). The single biggest contributor is
// moe_grouped_scratch[48] (5 mem_handle + 5 size_t per device, and
// sizeof(ggml_sycl::mem_handle) is 488 B, not a few words) at 119,040 B --
// 43% of the whole struct -- behind exactly one external call site.
//
// GREEN: the events/XMX/MoE cluster -- confirmed by grep audit (see
// llama.cpp-h9uv ticket comment c-9rhk) to be touched ONLY by weight/MoE
// tensor code paths, never by an activation or KV-view extra -- moves into a
// separate, lazily-allocated ggml_tensor_extra_gpu_weight_ext. An activation
// extra's weight_ext stays null for its entire life, so it only ever pays
// for the core struct.
//
// llama.cpp-02gg: what was left of the core struct was one value per device of pointers, sizes and 488 B memory
// handles, ~25 KB cleared for every tensor of every graph rebuild. Those members are ggml_sycl_per_device slots
// now (device-slots.hpp); the slot rules are run here with a stand-in value that records its releases.
//
// This test intentionally avoids constructing a ggml_tensor_extra_gpu (that
// needs mem-handle.cpp/unified-cache.cpp linked in, like the sibling
// test-sycl-runtime-alloc/test-mem-handle-* targets do, for a much heavier
// build); every check below is a compile-time static_assert over common.hpp
// alone or a run of the header-only slot template, so this binary links against
// ggml-base (for GGML_ABORT) and the SYCL runtime only and builds in seconds. Real construction/destruction of these
// extras is already exercised by test-sycl-compute-buffer-extra-reuse and
// test-sycl-kv-view-extra-reuse (GPU-gated).
#include "common.hpp"

#include <cstdio>
#include <thread>
#include <type_traits>
#include <vector>

// The activation-only budget. An activation or view extra lives on one device, so its core struct holds one memory
// handle (488 B) and small fields. A second inline handle would not fit, and neither would one value per device.
#define GGML_TENSOR_EXTRA_GPU_ACTIVATION_BUDGET_BYTES 1024

static_assert(sizeof(ggml_tensor_extra_gpu) <= GGML_TENSOR_EXTRA_GPU_ACTIVATION_BUDGET_BYTES,
              "ggml_tensor_extra_gpu grew past its activation-only budget: a per-device member belongs in "
              "ggml_sycl_device_slots (llama.cpp-02gg), and events/xmx_*/moe_* belong on "
              "ggml_tensor_extra_gpu_weight_ext (llama.cpp-h9uv)");

// This is the actual gate: a >= 10x reduction from the measured RED baseline
// (see the header comment). Written against the literal RED number rather
// than a re-derived one so a future change to GGML_SYCL_MAX_DEVICES or
// mem_handle's size does not silently move this goalpost.
static_assert(sizeof(ggml_tensor_extra_gpu) * 10 <= 277712,
              "ggml_tensor_extra_gpu no longer clears the >= 10x reduction "
              "llama.cpp-h9uv's acceptance criterion (the per-reset MB probe, "
              "GGML_SYCL_EXTRA_LEAK_PROBE=1) requires");

// The weight-only cluster must have moved, not been deleted: the extension
// struct should still carry (most of) the original footprint.
static_assert(sizeof(ggml_tensor_extra_gpu_weight_ext) >= 200 * 1024,
              "ggml_tensor_extra_gpu_weight_ext lost its MoE/XMX footprint -- "
              "the weight-only cluster must be relocated, not deleted");

// weight_ext must be a small, lazily-allocated handle (e.g. std::unique_ptr),
// never inline storage -- otherwise every activation extra pays for the
// extension again and the split accomplishes nothing.
static_assert(sizeof(decltype(ggml_tensor_extra_gpu::weight_ext)) <= 16,
              "ggml_tensor_extra_gpu::weight_ext must stay a small pointer-like "
              "handle, not inline storage");

// L2 (llama.cpp-dfo0) and L2b (llama.cpp-asdt) fields gate graph-reuse-vs-
// rebuild detection and the KV-view leak counter on the hot activation/view
// path; they must stay on the CORE struct (never behind weight_ext) with
// their original types, surviving this refactor untouched.
static_assert(std::is_same<decltype(ggml_tensor_extra_gpu::alloc_generation), uint64_t>::value,
              "alloc_generation (L2) must stay a uint64_t on the core struct");
static_assert(std::is_same<decltype(ggml_tensor_extra_gpu::debug_is_kv_view_extra), bool>::value,
              "debug_is_kv_view_extra (L2b) must stay a bool on the core struct");

// llama.cpp-lre8: a compute buffer hands the extra of an old tensor to a new one through reset_extra_gpu(), which
// destroys it and constructs it afresh, so every member starts clean. What a destructor cannot do is undo an entry
// elsewhere. A structured binding names each member exactly once, so adding or removing one fails to compile here:
// decide what the reset must do for it, then update this list.
[[maybe_unused]] static void census_extra_members(ggml_tensor_extra_gpu & e) {
    [[maybe_unused]] auto & [refcount,                // asserted 1 (the caller's reference), then 1 again
                             cache_uuid,              // default: 0
                             model_id,                // default: 0, so provenance publishes the new tensor's row
                             data_device,             // default; the new tensor's path sets it
                             data_handle,             // destroyed: ends the old arena lease
                             data_device_size,        // default: 0
                             alloc_generation,        // default; init_tensor stamps it
                             runtime_minted,          // default: false
                             debug_is_kv_view_extra,  // asserted false (never set on a compute extra)
                             q4_int4_scan,            // default: not judged, so the int4 few-row route refuses it
                             resolved_ptr,            // default: the old pointer cache is gone
                             resolved_gen,            // default: 0
                             optimized_feature,       // unregistered from the reorder registry, then default
                             layout,                  // default; a compute extra owns no layout memory
                             layout_dirty,            // default
                             own_data_layout,         // default
                             tp_type,                 // default
                             tp_type_cached,          // default
                             tp_sharded,              // default
                             tp_usm_host,             // default
                             tp_original_ne,          // default
                             tp_local_ne,             // default
                             tp_offset_ne,            // default
                             tp_rank,                 // default
                             tp_world_size,           // default
                             moe_expert_id,           // default
                             weight_ext               // asserted null (a weight's extra is never recycled)
    ] = e;
}

// A stand-in for a memory handle: moving it leaves the source empty, and it records its value when it lets go of it.
static std::vector<int> g_released;

struct probe {
    int value = 0;

    probe() = default;

    explicit probe(int v) : value(v) {}

    probe(probe && other) noexcept : value(other.value) { other.value = 0; }

    probe & operator=(probe && other) noexcept {
        if (this != &other) {
            release();
            value       = other.value;
            other.value = 0;
        }
        return *this;
    }

    ~probe() { release(); }

    void release() {
        if (value != 0) {
            g_released.push_back(value);
            value = 0;
        }
    }
};

using probe_slots = ggml_sycl_per_device<probe, 8>;

static int g_failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "[test-sycl-extra-gpu-size] line %d: %s\n", __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

static void unwritten_device_reads_empty_and_gets_no_slot() {
    probe_slots slots;
    for (int dev : { -1, 0, 7, 8 }) {
        CHECK(slots[dev].value == 0);
        CHECK(slots.find(dev) == nullptr);
    }
    slots.reset(0);
    slots.reset_all();
    CHECK(slots.find(0) == nullptr);
}

static void one_written_device_leaves_the_others_without_a_slot() {
    probe_slots slots;
    slots.slot(3) = probe(30);
    CHECK(slots[3].value == 30);
    CHECK(&slots.slot(3) == slots.find(3));
    CHECK(slots[0].value == 0);
    CHECK(slots.find(0) == nullptr);
    CHECK(slots[-1].value == 0);
    CHECK(slots[8].value == 0);
}

static void a_second_device_keeps_the_first_value_where_it_was() {
    probe_slots slots;
    slots.slot(3)      = probe(30);
    const probe * held = slots.find(3);
    slots.slot(1)      = probe(10);
    CHECK(slots.find(3) == held);
    CHECK(slots[3].value == 30);
    CHECK(slots[1].value == 10);
    CHECK(slots[0].value == 0);
}

static void reset_releases_one_device() {
    probe_slots slots;
    slots.slot(3) = probe(30);
    slots.slot(1) = probe(10);
    g_released.clear();
    slots.reset(1);
    CHECK(g_released == std::vector<int>({ 10 }));
    CHECK(slots[1].value == 0);
    CHECK(slots[3].value == 30);
}

static void reset_all_empties_the_only_slot() {
    probe_slots slots;
    slots.slot(5) = probe(50);
    g_released.clear();
    slots.reset_all();
    CHECK(g_released == std::vector<int>({ 50 }));
    CHECK(slots[5].value == 0);
}

static void reset_all_releases_in_device_order() {
    probe_slots slots;
    slots.slot(5) = probe(50);
    slots.slot(2) = probe(20);
    slots.slot(7) = probe(70);
    g_released.clear();
    slots.reset_all();
    CHECK(g_released == std::vector<int>({ 20, 50, 70 }));
}

static void destruction_releases_from_the_highest_device_down() {
    g_released.clear();
    {
        probe_slots slots;
        slots.slot(2) = probe(20);
        slots.slot(5) = probe(50);
        slots.slot(0) = probe(5);
        g_released.clear();
    }
    CHECK(g_released == std::vector<int>({ 50, 20, 5 }));
}

// The first writes of different devices run side by side: no value may be lost to another device's claim of the
// inline slot or to another thread's table.
static void concurrent_first_writes_keep_every_device() {
    constexpr int devices = 4;
    for (int round = 0; round < 2000; ++round) {
        ggml_sycl_per_device<int, devices> slots;
        std::atomic<int>                   waiting{ devices };
        std::vector<std::thread>           threads;
        for (int dev = 0; dev < devices; ++dev) {
            threads.emplace_back([&, dev] {
                waiting.fetch_sub(1);
                while (waiting.load() != 0) {
                }
                slots.slot(dev) = dev + 1;
            });
        }
        for (std::thread & thread : threads) {
            thread.join();
        }
        for (int dev = 0; dev < devices; ++dev) {
            if (slots[dev] != dev + 1) {
                CHECK(slots[dev] == dev + 1);
                return;
            }
        }
    }
}

int main() {
    unwritten_device_reads_empty_and_gets_no_slot();
    one_written_device_leaves_the_others_without_a_slot();
    a_second_device_keeps_the_first_value_where_it_was();
    reset_releases_one_device();
    reset_all_empties_the_only_slot();
    reset_all_releases_in_device_order();
    destruction_releases_from_the_highest_device_down();
    concurrent_first_writes_keep_every_device();

    printf("[test-sycl-extra-gpu-size] sizeof(ggml_tensor_extra_gpu) = %zu bytes (budget %d, RED baseline 277712)\n",
           sizeof(ggml_tensor_extra_gpu), GGML_TENSOR_EXTRA_GPU_ACTIVATION_BUDGET_BYTES);
    printf("[test-sycl-extra-gpu-size] sizeof(ggml_tensor_extra_gpu_weight_ext) = %zu bytes\n",
           sizeof(ggml_tensor_extra_gpu_weight_ext));
    printf("[test-sycl-extra-gpu-size] sizeof(ggml_tensor_extra_gpu::weight_ext) = %zu bytes\n",
           sizeof(decltype(ggml_tensor_extra_gpu::weight_ext)));
    printf("[test-sycl-extra-gpu-size] %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}

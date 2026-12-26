//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "common.hpp"

#include "ccl-comm.hpp"
#include "exit-settle.hpp"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "moe-exec-policy.hpp"
#include "queue-profiling.hpp"
#include "unified-cache.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#    include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

static bool ggml_sycl_layout_ptr_stats_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_SYCL_LAYOUT_PTR_DEBUG");
        return env && std::string(env) == "1";
    }();
    return enabled;
}

static std::atomic<uint64_t> g_layout_ptr_host_arena_target_hit{ 0 };
static std::atomic<uint64_t> g_layout_ptr_host_arena_aos_hit{ 0 };
static std::atomic<uint64_t> g_layout_ptr_host_arena_layout_fallback{ 0 };
static std::atomic<uint64_t> g_layout_ptr_host_arena_data_fallback{ 0 };
static std::atomic<uint64_t> g_layout_ptr_host_arena_miss{ 0 };

static std::mutex                                   g_opt_feature_registry_mutex;
static std::unordered_set<const optimize_feature *> g_opt_feature_registry;

// Both helpers forward their caller's site to mem_ops (GGML_SYCL_MEMCPY_SITE_CENSUS, llama.cpp-th86).
static sycl::event ggml_sycl_common_mem_copy_async(sycl::queue &                    queue,
                                                   void *                           dst,
                                                   const void *                     src,
                                                   size_t                           bytes,
                                                   const std::vector<sycl::event> & deps     = {},
                                                   const char *                     file     = __builtin_FILE(),
                                                   int                              line     = __builtin_LINE(),
                                                   const char *                     function = __builtin_FUNCTION()) {
    const int queue_device = ggml_sycl_get_device_id_from_queue(queue);
    auto      dst_handle   = ggml_sycl_memcpy_handle_for_raw_ptr(dst, queue_device);
    auto      src_handle   = ggml_sycl_memcpy_handle_for_raw_ptr(src, queue_device);
    return ggml_sycl::mem_copy_async(dst_handle, src_handle, bytes, queue, deps, file, line, function);
}

static void ggml_sycl_common_mem_copy(sycl::queue & queue,
                                      void *        dst,
                                      const void *  src,
                                      size_t        bytes,
                                      const char *  file     = __builtin_FILE(),
                                      int           line     = __builtin_LINE(),
                                      const char *  function = __builtin_FUNCTION()) {
    const int queue_device = ggml_sycl_get_device_id_from_queue(queue);
    auto      dst_handle   = ggml_sycl_memcpy_handle_for_raw_ptr(dst, queue_device);
    auto      src_handle   = ggml_sycl_memcpy_handle_for_raw_ptr(src, queue_device);
    ggml_sycl::mem_copy(dst_handle, src_handle, bytes, queue, {}, file, line, function);
}

bool ggml_sycl_is_optimize_feature_live(const optimize_feature * feature) {
    if (!feature) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_opt_feature_registry_mutex);
    return g_opt_feature_registry.find(feature) != g_opt_feature_registry.end();
}

void ggml_sycl_register_optimize_feature(optimize_feature * feature) {
    if (!feature) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_opt_feature_registry_mutex);
    g_opt_feature_registry.insert(feature);
}

void ggml_sycl_unregister_optimize_feature(optimize_feature * feature) {
    if (!feature) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_opt_feature_registry_mutex);
    g_opt_feature_registry.erase(feature);
}

void ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event event) {
    if (!ggml_sycl_layout_ptr_stats_enabled()) {
        return;
    }

    switch (event) {
        case ggml_sycl_layout_ptr_event::HOST_CACHE_TARGET_HIT:
            g_layout_ptr_host_arena_target_hit.fetch_add(1, std::memory_order_relaxed);
            break;
        case ggml_sycl_layout_ptr_event::HOST_CACHE_AOS_HIT:
            g_layout_ptr_host_arena_aos_hit.fetch_add(1, std::memory_order_relaxed);
            break;
        case ggml_sycl_layout_ptr_event::HOST_CACHE_LAYOUT_FALLBACK:
            g_layout_ptr_host_arena_layout_fallback.fetch_add(1, std::memory_order_relaxed);
            break;
        case ggml_sycl_layout_ptr_event::HOST_CACHE_DATA_FALLBACK:
            g_layout_ptr_host_arena_data_fallback.fetch_add(1, std::memory_order_relaxed);
            break;
        case ggml_sycl_layout_ptr_event::HOST_CACHE_MISS:
            g_layout_ptr_host_arena_miss.fetch_add(1, std::memory_order_relaxed);
            break;
    }
}

void ggml_sycl_layout_ptr_stats_dump() {
    if (!ggml_sycl_layout_ptr_stats_enabled()) {
        return;
    }

    fprintf(stderr,
            "[LAYOUT-PTR] host_arena target_hit=%llu aos_hit=%llu layout_fallback=%llu data_fallback=%llu miss=%llu\n",
            static_cast<unsigned long long>(g_layout_ptr_host_arena_target_hit.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_layout_ptr_host_arena_aos_hit.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_layout_ptr_host_arena_layout_fallback.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_layout_ptr_host_arena_data_fallback.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_layout_ptr_host_arena_miss.load(std::memory_order_relaxed)));
}

// Thread-local copy of dpct's selected device (upstream a0ad695cb): get_current_device_id() runs on every
// ggml_sycl_set_device(), and dpct's own lookup takes the device manager's mutex and searches its thread map.
thread_local int g_sycl_current_device_id = -1;

int get_current_device_id() {
    if (g_sycl_current_device_id >= 0) {
        return g_sycl_current_device_id;
    }
    g_sycl_current_device_id = static_cast<int>(dpct::dev_mgr::instance().current_device_id());
    return g_sycl_current_device_id;
}

// Cached queues for TP mode (use platform default context — all L0 GPUs share it)
static sycl::queue * g_tp_shared_queues[GGML_SYCL_MAX_DEVICES] = { nullptr };
static std::mutex    g_tp_context_mutex;

// Initialize queues for TP mode using the platform default context
static void ggml_sycl_init_tp_shared_queues() {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return;
    }

    // In multi-process mode: only 1 device is locally visible per process
    int num_local_devices = g_sycl_tp_config.is_multiprocess ? 1 : g_sycl_tp_config.world_size;

    // Create queues for each local TP device using the platform default context
    for (int i = 0; i < num_local_devices; i++) {
        int          dev_id = g_sycl_tp_config.devices[i];
        sycl::device dev    = ggml_sycl_get_device(dev_id);
        if (g_tp_shared_queues[dev_id] == nullptr) {
            g_tp_shared_queues[dev_id] = new sycl::queue(ggml_sycl_make_queue(dev, dev_id, default_queue_properties()));
            GGML_SYCL_DEBUG("SYCL TP: Created queue for device %d at %p (platform default context)\n", dev_id,
                            (void *) g_tp_shared_queues[dev_id]);
        }
    }
    GGML_SYCL_DEBUG("SYCL TP: Initialized queues for %d local devices (world_size=%d, platform default context)\n",
                    num_local_devices, g_sycl_tp_config.world_size);
}

// Get the platform default context for TP mode
// Returns nullptr if not in TP mode or no queues initialized
sycl::context * ggml_sycl_get_tp_context() {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_tp_context_mutex);

    // Initialize queues if needed
    ggml_sycl_init_tp_shared_queues();

    // Return the platform default context from the first initialized queue
    int num_local_devices = g_sycl_tp_config.is_multiprocess ? 1 : g_sycl_tp_config.world_size;
    for (int i = 0; i < num_local_devices; i++) {
        int dev_id = g_sycl_tp_config.devices[i];
        if (g_tp_shared_queues[dev_id] != nullptr) {
            static sycl::context ctx = g_tp_shared_queues[dev_id]->get_context();
            return &ctx;
        }
    }
    return nullptr;
}

// Get shared-context queue for a device
// Returns nullptr if not  or device not part of TP
sycl::queue * ggml_sycl_get_tp_queue(int device) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_tp_context_mutex);

    // Initialize queues if needed
    ggml_sycl_init_tp_shared_queues();

    // Check if device is part of local TP devices
    // In multi-process mode: only 1 device is locally visible
    int num_local_devices = g_sycl_tp_config.is_multiprocess ? 1 : g_sycl_tp_config.world_size;
    for (int i = 0; i < num_local_devices; i++) {
        if (g_sycl_tp_config.devices[i] == device) {
            return g_tp_shared_queues[device];
        }
    }
    return nullptr;
}

// =============================================================================
// Device mapping helpers (logical -> actual dpct device id)
// =============================================================================

static std::array<int, GGML_SYCL_MAX_DEVICES> g_sycl_device_map       = {};
static int                                    g_sycl_device_map_count = -1;  // -1 = identity mapping

int ggml_sycl_map_device_id(int device) {
    if (g_sycl_device_map_count <= 0) {
        return device;
    }
    if (device < 0 || device >= g_sycl_device_map_count) {
        return device;
    }
    return g_sycl_device_map[device];
}

void ggml_sycl_set_device_map(const int * device_ids, int device_count) {
    if (!device_ids || device_count <= 0) {
        g_sycl_device_map_count = -1;
        return;
    }
    const int count = std::min(device_count, GGML_SYCL_MAX_DEVICES);
    for (int i = 0; i < count; ++i) {
        g_sycl_device_map[i] = device_ids[i];
    }
    g_sycl_device_map_count = count;
}

int ggml_sycl_get_device_id_from_device(const sycl::device & dev) {
    try {
        const int dpct_count = static_cast<int>(dpct::dev_mgr::instance().device_count());
        if (g_sycl_device_map_count > 0) {
            for (int i = 0; i < g_sycl_device_map_count && i < GGML_SYCL_MAX_DEVICES; ++i) {
                const int dpct_id = g_sycl_device_map[i];
                if (dpct_id >= 0 && dpct_id < dpct_count && dpct::dev_mgr::instance().get_device(dpct_id) == dev) {
                    return i;
                }
            }
        }

        for (int i = 0; i < dpct_count; ++i) {
            const int dpct_id = ggml_sycl_map_device_id(i);
            if (dpct_id >= 0 && dpct_id < dpct_count && dpct::dev_mgr::instance().get_device(dpct_id) == dev) {
                return i;
            }
        }
    } catch (...) {
    }
    return dpct::dev_mgr::instance().current_device_id();
}

int ggml_sycl_get_device_id_from_queue(sycl::queue & queue) {
    try {
        return ggml_sycl_get_device_id_from_device(queue.get_device());
    } catch (...) {
    }
    return dpct::dev_mgr::instance().current_device_id();
}

// ============================================================================
// TP Staging Cache: Stages mmap'd tensor data to device memory per-device
// Since Intel Arc lacks P2P, we duplicate to each device's local memory
// ============================================================================
#include <unordered_map>
#include <vector>

// llama.cpp-1df8: no cached raw void* fields here. A pointer alone carries no
// lifetime/ownership signal back to this cache, and this cache is what frees
// entries on resize -- caching the ABI view separately from the owning
// mem_handle is exactly how the UAF happened. Resolve the handle at the point
// of use instead (ggml_sycl::mem_handle::resolve()).
struct StagedBuffer {
    ggml_sycl::mem_handle device_handles[GGML_SYCL_MAX_DEVICES];  // Per-device managed allocations
    size_t                size;
};

struct staging_cache_key {
    ggml_sycl_cache_id id{};
    const void *       legacy_src = nullptr;

    bool operator==(const staging_cache_key & other) const {
        if (id.valid || other.id.valid) {
            return id.valid && other.id.valid && ggml_sycl::detail::cache_id_equal(id, other.id);
        }
        return legacy_src == other.legacy_src;
    }
};

struct staging_cache_key_hash {
    size_t operator()(const staging_cache_key & key) const {
        if (key.id.valid) {
            return ggml_sycl::detail::cache_id_hash{}(key.id);
        }
        return std::hash<const void *>()(key.legacy_src);
    }
};

// llama.cpp-1df8: keying on a raw address (legacy_src) is only reachable when
// the caller has no ggml_sycl_cache_id at all -- every current call site
// (ggml_sycl_get_data_ptr_slow, ggml_sycl_ensure_weight_on_device,
// graph_prestage_leaf_tensors, all in ggml-sycl.cpp) already mints one via
// ggml_backend_sycl_get_tensor_cache_key(), so this fallback is exercised
// only through the address-less two-/one-argument overloads below, which
// have no callers in this tree today but remain part of the public API.
// Minting a cache_id from within this file is not feasible -- it needs the
// caller's tensor/model identity -- so the fallback stays, gated by a
// warn-once so a future caller of the bare-pointer overloads is visible
// instead of silently keying on an address.
static void warn_legacy_staging_key_once(const void * src) {
    static std::atomic<bool> warned{ false };
    bool                     expected = false;
    if (warned.compare_exchange_strong(expected, true)) {
        GGML_LOG_WARN(
            "[STAGING] no ggml_sycl_cache_id for src=%p -- keying the staging cache on a raw pointer address. "
            "Prefer the ggml_sycl_get_staged_ptr_device() overload that takes a ggml_sycl_cache_id "
            "(llama.cpp-1df8).\n",
            src);
    }
}

static staging_cache_key make_staging_cache_key(const void * src, ggml_sycl_cache_id cache_id) {
    if (!cache_id.valid) {
        warn_legacy_staging_key_once(src);
    }
    staging_cache_key key{};
    key.id         = cache_id;
    key.legacy_src = cache_id.valid ? nullptr : src;
    return key;
}

static std::unordered_map<staging_cache_key, StagedBuffer, staging_cache_key_hash> g_tp_staging_cache;
static std::mutex                                                                 g_tp_staging_mutex;
// llama.cpp-1df8: handles retired by a concurrent resize (see the resize
// branch below) rather than dropped in place. The raw pointer this cache
// hands out carries no completion signal back to the cache, so an in-place
// drop can free memory a caller is still reading/writing through. Draining
// happens in ggml_sycl_clear_staging_cache(), which runs at the start of the
// next graph_compute only after the preceding graph's async staging/CPU work
// has already been drained (see the WEDGE-48330 / skgik comments at the
// graph_compute_impl prologue in ggml-sycl.cpp) -- so retiring here defers
// the physical free to that existing synchronization point instead of an
// arbitrary concurrent moment. This narrows the window; it does not replace
// priority-1 of llama.cpp-1df8 (callers holding the handle themselves), which
// is required for full closure and needs the ggml-sycl.cpp call sites
// migrated to ggml_sycl_get_staged_handle_device().
static std::vector<ggml_sycl::mem_handle> g_tp_staging_retired;

// Runtime staging cache for single-GPU mode (non-weight data like positions, masks)
struct RuntimeStagedData {
    size_t                size;
    ggml_sycl::mem_handle handle;
};

static std::unordered_map<staging_cache_key, RuntimeStagedData, staging_cache_key_hash> g_runtime_staging_cache;
static std::mutex                                                                      g_runtime_staging_mutex;
// See g_tp_staging_retired above; same rationale, runtime-cache resize path.
static std::vector<ggml_sycl::mem_handle> g_runtime_staging_retired;

static size_t runtime_staging_min_bytes() {
    static size_t min_bytes = []() -> size_t {
        const char * env = std::getenv("GGML_SYCL_RUNTIME_STAGING_MIN_BYTES");
        if (!env || env[0] == '\0') {
            return 256ull * 1024ull;
        }
        char *             end    = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end == env) {
            return 256ull * 1024ull;
        }
        return static_cast<size_t>(parsed);
    }();
    return min_bytes;
}

// Get or create a staged copy of mmap'd data for a specific device.
// Works in both TP mode and single-GPU mode (via host cache pinned memory).
//
// Returns the owning mem_handle (llama.cpp-1df8 priority 1): the caller must
// keep the returned handle alive for at least the duration of the consuming
// copy/kernel. Holding the handle is what makes this safe under a concurrent
// resize on the same key -- the resize below retires rather than frees the
// superseded allocation, but only a caller-held handle guarantees the buffer
// survives for as long as the caller is actually using it. An
// invalid/default-constructed handle (check with .valid()) means failure or
// a cache-bypass (e.g. payload below runtime_staging_min_bytes()).
ggml_sycl::mem_handle ggml_sycl_get_staged_handle_device(const void *       src,
                                                         size_t             size,
                                                         int                device,
                                                         ggml_sycl_cache_id cache_id) {
    if (src == nullptr || size == 0) {
        return {};
    }
    const staging_cache_key key = make_staging_cache_key(src, cache_id);

    // Single-GPU mode: Stage through host cache's pinned memory pool
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        // Avoid creating large pinned chunks for tiny runtime buffers.
        // Small payloads are copied directly and do not benefit from
        // persistent pinned staging.
        if (size < runtime_staging_min_bytes()) {
            return {};
        }
        std::lock_guard<std::mutex> lock(g_runtime_staging_mutex);
        auto                        it = g_runtime_staging_cache.find(key);
        if (it != g_runtime_staging_cache.end() && it->second.size >= size) {
            // Runtime tensors are mutable; the cache owns reusable staging
            // storage, not immutable content.
            auto resolved = it->second.handle.resolve(device);
            if (!resolved.ptr) {
                return {};
            }
            std::memcpy(resolved.ptr, src, size);
            return it->second.handle;
        }
        if (it != g_runtime_staging_cache.end()) {
            // Retire, do not drop in place -- another thread may still be
            // reading/writing through a handle it already holds for this
            // stale entry. See g_runtime_staging_retired above.
            g_runtime_staging_retired.push_back(std::move(it->second.handle));
            g_runtime_staging_cache.erase(it);
        }
        auto &                   q = ggml_sycl_get_device(device).default_queue();
        ggml_sycl::alloc_request req{};
        req.queue                               = &q;
        req.device                              = device;
        req.size                                = size;
        req.intent.role                         = ggml_sycl::alloc_role::STAGING;
        req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
        req.intent.cohort_id                    = "runtime_staging_cache";
        // A file-scope holder no backend context owns yet: the interim UNOWNED, which select_zone sends to WEIGHT,
        // where it landed before routing by role (docs/design/sycl-mmap-host-tier.md §4.4 site table).
        req.intent.lifetime                     = ggml_sycl::alloc_lifetime::UNOWNED;
        req.intent.constraints.must_host_pinned = true;
        req.intent.constraints.use_pinned_pool  = true;
        ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
        if (!allocation) {
            return {};
        }
        ggml_sycl::mem_handle dst_handle =
            ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
        auto staged = dst_handle.resolve(device);
        if (!staged.ptr || staged.on_device) {
            return {};
        }
        ggml_sycl::mem_handle src_handle =
            ggml_sycl::mem_handle::from_direct(const_cast<void *>(src), GGML_LAYOUT_AOS,
                                               /*on_device=*/false, ggml_sycl::mem_handle::HOST_DEVICE, size);
        ggml_sycl::mem_copy(dst_handle, src_handle, size, q);
        ggml_sycl::mem_handle ret    = dst_handle;
        g_runtime_staging_cache[key] = { size, std::move(dst_handle) };
        return ret;
    }
    // Multi-process mode: No cross-device staging needed (each process has its own data)
    if (g_sycl_tp_config.is_multiprocess) {
        return {};
    }

    std::lock_guard<std::mutex> lock(g_tp_staging_mutex);

    // Check if already staged for this device
    auto it = g_tp_staging_cache.find(key);
    if (it != g_tp_staging_cache.end()) {
        if (it->second.size >= size && it->second.device_handles[device].valid()) {
            return it->second.device_handles[device];
        }
        // Size mismatch or device not staged - need to re-allocate
        if (it->second.size < size) {
            GGML_SYCL_DEBUG("[STAGING] Size mismatch for %p: cached=%zu, requested=%zu, reallocating\n", src,
                            it->second.size, size);
            // Retire (not drop) the superseded handles via unified-cache
            // (mubmt.9). See g_tp_staging_retired above: another thread may
            // already hold one of these handles for in-flight work.
            int num_local_devices = g_sycl_tp_config.is_multiprocess ? 1 : g_sycl_tp_config.world_size;
            for (int i = 0; i < num_local_devices; i++) {
                int dev_id = g_sycl_tp_config.devices[i];
                g_tp_staging_retired.push_back(std::move(it->second.device_handles[dev_id]));
            }
            g_tp_staging_cache.erase(it);
            it = g_tp_staging_cache.end();
        }
    }

    // Ensure TP queues are initialized
    {
        std::lock_guard<std::mutex> ctx_lock(g_tp_context_mutex);
        ggml_sycl_init_tp_shared_queues();
    }

    // Get or create staging entry
    StagedBuffer * entry;
    if (it == g_tp_staging_cache.end()) {
        g_tp_staging_cache[key] = {};
        entry                   = &g_tp_staging_cache[key];
        entry->size             = size;
    } else {
        entry = &it->second;
    }

    // Allocate on the requested device if not already done
    if (!entry->device_handles[device].valid()) {
        sycl::queue * tp_queue = g_tp_shared_queues[device];
        if (tp_queue == nullptr) {
            GGML_LOG_ERROR("[STAGING] TP queue not initialized for device %d\n", device);
            return {};
        }

        try {
            GGML_SYCL_DEBUG("[STAGING] Allocating %zu bytes on device %d using tp_queue=%p...\n", size, device,
                            (void *) tp_queue);

            // Allocate device staging via unified-cache lease (mubmt.9)
            ggml_sycl::alloc_request req{};
            req.queue                          = tp_queue;
            req.device                         = device;
            req.size                           = size;
            req.intent.role                    = ggml_sycl::alloc_role::STAGING;
            req.intent.category                = ggml_sycl::runtime_category::STAGING;
            req.intent.constraints.must_device = true;

            ggml_sycl::mem_handle device_handle = ggml_sycl::unified_allocate(req);
            auto                  device_res    = device_handle.resolve(device);
            if (!device_res || !device_res.on_device || !device_res.ptr) {
                GGML_LOG_ERROR("[STAGING] unified_alloc failed for %zu bytes on device %d\n", size, device);
                return {};
            }
            void * staged                 = device_res.ptr;
            entry->device_handles[device] = std::move(device_handle);
            GGML_SYCL_DEBUG("[STAGING] Allocated at %p via unified-cache, copying from %p via host staging...\n",
                            staged, src);

            // Two-stage copy: mmap'd -> host (pinned) -> device
            // The shared-context queue cannot access non-USM mmap'd memory directly
            // Use pinned host memory for staging via unified-cache pool
            ggml_sycl::alloc_request host_req{};
            host_req.queue                               = tp_queue;
            host_req.device                              = device;
            host_req.size                                = size;
            host_req.intent.role                         = ggml_sycl::alloc_role::STAGING;
            host_req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
            host_req.intent.constraints.must_host_pinned = true;
            host_req.intent.constraints.use_pinned_pool  = true;
            ggml_sycl::mem_handle host_handle = ggml_sycl::unified_allocate(host_req);
            auto                  host_res    = host_handle.resolve(device);
            if (!host_res || host_res.on_device || host_res.ptr == nullptr) {
                GGML_LOG_ERROR("[STAGING] failed to allocate pinned host staging buffer for %zu bytes\n", size);
                entry->device_handles[device] = {};
                return {};
            }
            GGML_SYCL_DEBUG("[STAGING] Host buffer at %p, copying through mem_handle helpers...\n", host_res.ptr);

            // Copy mmap'd -> host-pinned -> device through mem_handle helpers.
            ggml_sycl::mem_handle src_handle = ggml_sycl::mem_handle::from_direct(
                const_cast<void *>(src), GGML_LAYOUT_AOS, /*on_device=*/false, ggml_sycl::mem_handle::HOST_DEVICE, size);
            ggml_sycl::mem_copy(host_handle, src_handle, size, *tp_queue);
            GGML_SYCL_DEBUG("[STAGING] host copy done, submitting mem_handle copy to device...\n");

            // Block until copy completes since caller expects staged data to be ready.
            ggml_sycl::mem_copy(entry->device_handles[device], host_handle, size, *tp_queue);
            GGML_SYCL_DEBUG("[STAGING] mem_handle copy done\n");

            GGML_SYCL_DEBUG("[STAGING] Staged %zu bytes from %p to device %d: %p (handle=%p)\n", size, src, device,
                            staged, entry->device_handles[device].resolve(device).ptr);
        } catch (const sycl::exception & e) {
            GGML_LOG_ERROR("[STAGING] Failed to allocate/copy %zu bytes on device %d: %s (code=%d)\n", size, device,
                           e.what(), static_cast<int>(e.code().value()));
            entry->device_handles[device] = {};
            return {};
        }
    }

    return entry->device_handles[device];
}

// Legacy raw-pointer API (kept for the existing ggml-sycl.cpp call sites --
// llama.cpp-1df8 leaves those untouched pending sequencing). Resolves the
// handle immediately and hands back only the ABI view; the returned pointer
// carries none of the lifetime guarantee ggml_sycl_get_staged_handle_device()
// provides, so it remains exposed to the same class of race until callers
// migrate to the handle-returning form.
void * ggml_sycl_get_staged_ptr_device(const void * src, size_t size, int device, ggml_sycl_cache_id cache_id) {
    ggml_sycl::mem_handle handle = ggml_sycl_get_staged_handle_device(src, size, device, cache_id);
    if (!handle.valid()) {
        return nullptr;
    }
    return handle.resolve(device).ptr;
}

void * ggml_sycl_get_staged_ptr_device(const void * src, size_t size, int device) {
    return ggml_sycl_get_staged_ptr_device(src, size, device, ggml_sycl_cache_id{});
}

// Legacy function for backwards compatibility - returns device 0's staging
void * ggml_sycl_get_staged_ptr(const void * src, size_t size) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return nullptr;
    }
    return ggml_sycl_get_staged_ptr_device(src, size, g_sycl_tp_config.devices[0]);
}

// Clear all staging buffers (call at end of graph compute)
void ggml_sycl_clear_staging_cache() {
    {
        std::lock_guard<std::mutex> lock(g_runtime_staging_mutex);
        for (auto & entry : g_runtime_staging_cache) {
            entry.second.handle = {};
        }
        g_runtime_staging_cache.clear();
        // Release entries retired by a concurrent resize since the last
        // clear -- see g_runtime_staging_retired above.
        g_runtime_staging_retired.clear();
    }

    std::lock_guard<std::mutex> lock(g_tp_staging_mutex);

    // Release entries retired by a concurrent resize since the last clear --
    // see g_tp_staging_retired above. Must happen even when the live cache
    // below is already empty.
    g_tp_staging_retired.clear();

    if (g_tp_staging_cache.empty()) {
        return;
    }

    GGML_SYCL_DEBUG("[STAGING] Clearing %zu staged buffers\n", g_tp_staging_cache.size());

    // Free per-device handles via unified-cache (mubmt.9)
    // In multi-process mode: only 1 device is locally accessible, use local device count
    int num_local_devices = g_sycl_tp_config.is_multiprocess ? 1 : g_sycl_tp_config.world_size;
    for (auto & entry : g_tp_staging_cache) {
        for (int i = 0; i < num_local_devices; i++) {
            int dev_id                          = g_sycl_tp_config.devices[i];
            entry.second.device_handles[dev_id] = {};
        }
    }
    g_tp_staging_cache.clear();
}

static void ggml_sycl_cleanup_host_allocations() {
    // Legacy raw host-USM tracking was removed. Live SYCL host allocations are
    // owned by unified-cache alloc_handles or pool owners and release there.
}

// ============================================================================
// Application-level SYCL submission timeout watchdog.
//
// The xe kernel driver resets the GT engine after ~10s of job inactivity.
// A few consecutive resets leave Level Zero in an unrecoverable state that
// requires a reboot. This watchdog fires *before* the driver's cascade:
// callers sprinkle ggml_sycl_watchdog_heartbeat() at natural progress points
// (graph_compute exit, every whole-queue wait of the graph code that returns,
// every CPU expert batch and host-recipe batch, per-layer weight preload loops,
// persistent TG dispatch), a polling thread checks elapsed time since the last
// heartbeat, and if it exceeds GGML_SYCL_OP_TIMEOUT_MS the process is _Exit(1)'d
// with a diagnostic.
//
// Heartbeat cost is one relaxed atomic store (~1ns). The polling thread wakes
// every 500ms so detection latency is bounded by a half-second on top of the
// configured timeout.
//
// Environment:
//   GGML_SYCL_OP_TIMEOUT_MS=<N>  timeout in milliseconds (default 30000)
//   GGML_SYCL_OP_TIMEOUT_MS=0    disable the watchdog (long weight preload, debug)
// ============================================================================

// Default timeout: ~3x the xe driver's 10s GT-reset window so we fire
// well before the first driver-level reset would kick in.
static constexpr int64_t watchdog_default_timeout_ms = 30000;

// Poll cadence: 500ms keeps wakeup overhead negligible (two wakes/sec)
// while bounding detection latency to (timeout + ~500ms).
static constexpr int64_t watchdog_poll_ms = 500;

// Nanoseconds per millisecond — used for ms<->ns conversions below.
static constexpr int64_t watchdog_ns_per_ms = 1000000;

static std::atomic<int64_t> g_watchdog_last_tick_ns{ 0 };
static std::atomic<bool>    g_watchdog_active{ false };
static std::atomic<int>     g_watchdog_non_graph_inflight{ 0 };
static std::thread          g_watchdog_thread;
static std::mutex           g_watchdog_thread_mutex;

struct watchdog_shutdown_guard {
    ~watchdog_shutdown_guard() { ggml_sycl_watchdog_stop(); }
};

static watchdog_shutdown_guard g_watchdog_shutdown_guard;

static inline int64_t ggml_sycl_watchdog_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void ggml_sycl_watchdog_heartbeat() {
    g_watchdog_last_tick_ns.store(ggml_sycl_watchdog_now_ns(), std::memory_order_relaxed);
}

void ggml_sycl_watchdog_non_graph_begin() {
    g_watchdog_non_graph_inflight.fetch_add(1, std::memory_order_acq_rel);
}

void ggml_sycl_watchdog_non_graph_end() {
    g_watchdog_non_graph_inflight.fetch_sub(1, std::memory_order_acq_rel);
    ggml_sycl_watchdog_heartbeat();
}

static void watchdog_thread_fn(int64_t timeout_ms) {
    const int64_t timeout_ns = timeout_ms * watchdog_ns_per_ms;
    while (g_watchdog_active.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(watchdog_poll_ms));
        if (!g_watchdog_active.load(std::memory_order_acquire)) {
            break;
        }
        if (ggml_sycl_graph_inflight_count() <= 0 &&
            g_watchdog_non_graph_inflight.load(std::memory_order_acquire) <= 0) {
            ggml_sycl_watchdog_heartbeat();
            continue;
        }
        const int64_t last    = g_watchdog_last_tick_ns.load(std::memory_order_relaxed);
        const int64_t now     = ggml_sycl_watchdog_now_ns();
        const int64_t elapsed = now - last;
        if (elapsed > timeout_ns) {
            const long long elapsed_ms = (long long) (elapsed / watchdog_ns_per_ms);
            int             n_devices  = 0;
            try {
                n_devices = dpct::dev_mgr::instance().device_count();
            } catch (...) {
                n_devices = -1;
            }
            fprintf(stderr,
                    "[SYCL-WATCHDOG] No GPU progress for %lld ms (timeout %lld ms, %d devices known).\n"
                    "[SYCL-WATCHDOG] No queue wait of the graph code returned and no CPU expert matmul finished\n"
                    "[SYCL-WATCHDOG] in that time: a hung submit, or one command or graph segment slower than\n"
                    "[SYCL-WATCHDOG] the timeout. Forcing cleanup + _Exit(1).\n"
                    "[SYCL-WATCHDOG] Set GGML_SYCL_OP_TIMEOUT_MS=0 to disable, or raise the value for\n"
                    "[SYCL-WATCHDOG] known-slow workloads (large model weight preload, cold warmup).\n",
                    elapsed_ms, (long long) timeout_ms, n_devices);
            fflush(stderr);
            // llama.cpp-qwn5: _Exit runs no destructor, so a CPU expert job's event would stay unsignalled and a
            // device command parked on it would outlive the process; the xe job timeout does not end such a wait.
            ggml_sycl::cpu_job_signal_signal_all();
            ggml_sycl_cleanup_host_allocations();
            // _Exit bypasses atexit, so the zone-reset audit's exit report would
            // never run on exactly the runs most worth auditing. Flush it here.
            // No-op unless GGML_SYCL_ZONE_RESET_AUDIT is set.
            ggml_sycl::zone_reset_audit_report("sycl-watchdog-exit");
            // _Exit bypasses atexit/destructors which might deadlock on stuck threads
            // The CPU-job release above comes first so the released commands can drain inside the wait, as in the fatal
            // exit. The cost: the stalled thread can run on for the length of the wait, on CPU-job outputs that were
            // never computed, so anything the process prints after the watchdog's lines is void.
            ggml_sycl::exit_settle();
            std::_Exit(1);
        }
    }
}

bool ggml_sycl_what_is_device_lost(const char * what) noexcept {
    return what != nullptr && std::strstr(what, "UR_RESULT_ERROR_DEVICE_LOST") != nullptr;
}

int ggml_sycl_fatal_exit_code(const char * what) noexcept {
    return ggml_sycl_what_is_device_lost(what) ? GGML_SYCL_EXIT_DEVICE_LOST : 1;
}

#if defined(__linux__)
// Copies /proc/self/<name> to `to`, which must not exist yet. Returns nullptr when every byte was copied, or why not,
// and then removes the partial copy. errno is read at the call that failed, before a close can change it.
static const char * ggml_sycl_fatal_capture_copy(const char * name, const char * to) noexcept {
    char from[64];
    std::snprintf(from, sizeof(from), "/proc/self/%s", name);
    const int in = open(from, O_RDONLY | O_CLOEXEC);
    if (in < 0) {
        return std::strerror(errno);
    }
    // Owner-only: the kernel lets only a ptrace-capable reader open /proc/<pid>/maps and smaps, and the copy must not
    // widen that while the process may still run.
    const int out = open(to, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (out < 0) {
        const int err = errno;
        close(in);
        return std::strerror(err);
    }
    const char * why = nullptr;
    char         buf[65536];
    for (;;) {
        const ssize_t n = read(in, buf, sizeof(buf));
        if (n == 0) {
            break;
        }
        if (n < 0) {
            why = std::strerror(errno);
            break;
        }
        // A write that runs out of space or quota returns a short count first and the error only on the next call;
        // the loop makes that call, so the line can give the error.
        size_t off = 0;
        while (off < static_cast<size_t>(n)) {
            const ssize_t w = write(out, buf + off, static_cast<size_t>(n) - off);
            if (w <= 0) {
                why = w < 0 ? std::strerror(errno) : "short write";
                break;
            }
            off += static_cast<size_t>(w);
        }
        if (why != nullptr) {
            break;
        }
    }
    close(in);
    close(out);
    if (why != nullptr) {
        // Reached only when this call created the file (O_EXCL), so a file an earlier process left is never removed.
        // A partial copy under the final name would read as a complete one once the log is gone.
        unlink(to);
    }
    return why;
}
#endif

// GGML_SYCL_FATAL_CAPTURE_DIR=<dir>: copy this process's memory map, its per-mapping detail and its status into <dir>,
// once. The kernel's GPU fault record names an address, and only a map taken while the process still exists can say
// which mapping held it. <dir> must already exist; nothing but the three files is created, each private to the user.
// The capture line is printed only when all three files were written, so it always means a complete capture; a file
// that was not written in full is named on a "capture failed" line with the reason instead, and its partial copy is
// removed.
static void ggml_sycl_fatal_capture() noexcept {
#if defined(__linux__)
    static std::atomic<bool> done{ false };
    const char *             dir = std::getenv("GGML_SYCL_FATAL_CAPTURE_DIR");
    if (dir == nullptr || dir[0] == '\0' || done.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    const long pid = static_cast<long>(getpid());
    char       base[1024];
    const int  base_len  = std::snprintf(base, sizeof(base), "%s/sycl-fatal-%ld", dir, pid);
    const bool base_fits = base_len >= 0 && static_cast<size_t>(base_len) < sizeof(base);

    static const char * const names[]     = { "maps", "smaps", "status" };
    bool                      all_written = true;
    for (const char * name : names) {
        char      to[1100];
        const int to_len = base_fits ? std::snprintf(to, sizeof(to), "%s.%s", base, name) : -1;
        if (to_len < 0 || static_cast<size_t>(to_len) >= sizeof(to)) {
            std::fprintf(stderr, "[SYCL-FATAL] capture failed: %s/sycl-fatal-%ld.%s: path too long\n", dir, pid, name);
            all_written = false;
            continue;
        }
        const char * why = ggml_sycl_fatal_capture_copy(name, to);
        if (why != nullptr) {
            std::fprintf(stderr, "[SYCL-FATAL] capture failed: %s: %s\n", to, why);
            all_written = false;
        }
    }
    if (all_written) {
        std::fprintf(stderr, "[SYCL-FATAL] capture: %s\n", base);
    }
    std::fflush(stderr);
#endif
}

void ggml_sycl_fatal_exit(int code, const char * message) noexcept {
    std::fprintf(stderr, "[SYCL-FATAL] %s: ending the process with _Exit(%d), no teardown\n",
                 message ? message : "(no message)", code);
    ggml_sycl_fatal_capture();
    std::fflush(stdout);
    std::fflush(stderr);
    // The watchdog's order: release every device command parked on a CPU expert job, then print the zone-reset
    // audit an exit handler would have printed (nothing unless GGML_SYCL_ZONE_RESET_AUDIT is set).
    ggml_sycl::cpu_job_signal_signal_all();
    ggml_sycl::zone_reset_audit_report("sycl-fatal-exit");
    ggml_sycl::exit_settle();
    std::_Exit(code);
}

static std::atomic<bool> g_sycl_device_lost_latched{ false };

static void ggml_sycl_device_lost_at_exit() {
    // A normal exit would have flushed every open C stdio stream; the fast exit flushes only stdout and stderr.
    std::fflush(nullptr);
    ggml_sycl_fatal_exit(GGML_SYCL_EXIT_DEVICE_LOST, "process exit after a device loss");
}

void ggml_sycl_note_exception(const char * what) noexcept {
    if (!ggml_sycl_what_is_device_lost(what)) {
        return;
    }
    if (!g_sycl_device_lost_latched.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "[SYCL-FATAL] device lost: %s\n"
                     "[SYCL-FATAL] the process leaves through _Exit(%d) at its next failed SYCL check (SYCL_CHECK) "
                     "or when it exits, without running exit handlers\n",
                     what, GGML_SYCL_EXIT_DEVICE_LOST);
        std::fflush(stderr);
        // Here and not at the exit: the process may run on for a while after the loss, and a map taken later no longer
        // shows what was mapped when the device faulted.
        ggml_sycl_fatal_capture();
        if (std::atexit(ggml_sycl_device_lost_at_exit) != 0) {
            std::fprintf(stderr, "[SYCL-FATAL] could not register the exit handler; a normal exit runs teardown\n");
            std::fflush(stderr);
        }
    }
}

bool ggml_sycl_device_lost_latched() noexcept {
    return g_sycl_device_lost_latched.load(std::memory_order_acquire);
}

static std::atomic<ggml_abort_callback_t> g_sycl_abort_settle_previous{ nullptr };
static std::atomic<bool>                  g_sycl_abort_settle_installed{ false };

static void ggml_sycl_abort_settle_callback(const char * message) {
    const ggml_abort_callback_t previous = g_sycl_abort_settle_previous.load(std::memory_order_acquire);
    if (previous) {
        previous(message);
    } else {
        std::fprintf(stderr, "%s\n", message);
        ggml_print_backtrace();
    }
    std::fflush(stderr);
    ggml_sycl::exit_settle();
}

void ggml_sycl_abort_settle_install() noexcept {
    if (g_sycl_abort_settle_installed.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    g_sycl_abort_settle_previous.store(ggml_set_abort_callback(ggml_sycl_abort_settle_callback),
                                       std::memory_order_release);
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
void ggml_sycl_test_inject_device_lost(const char * site) {
    struct request {
        std::string site;
        long long   n = 0;
    };

    static const request req = [] {
        request      r;
        const char * value = std::getenv("GGML_SYCL_TEST_INJECT_DEVICE_LOST");
        const char * colon = value != nullptr ? std::strchr(value, ':') : nullptr;
        if (colon != nullptr) {
            r.site.assign(value, colon);
            r.n = std::atoll(colon + 1);
        }
        return r;
    }();
    if (req.n <= 0 || site == nullptr || req.site != site) {
        return;
    }
    static std::atomic<long long> calls{ 0 };
    if (calls.fetch_add(1, std::memory_order_relaxed) + 1 >= req.n) {
        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                              "injected test fault: level_zero backend failed with error: 20 "
                              "(UR_RESULT_ERROR_DEVICE_LOST)");
    }
}
#endif

// Parse GGML_SYCL_OP_TIMEOUT_MS. Returns the parsed non-negative value, or
// watchdog_default_timeout_ms when the value is missing, empty, negative, or
// not a valid integer. An explicit "0" is preserved and disables the watchdog.
static int64_t ggml_sycl_parse_op_timeout_ms() {
    const char * env = std::getenv("GGML_SYCL_OP_TIMEOUT_MS");
    if (env == nullptr || env[0] == '\0') {
        return watchdog_default_timeout_ms;
    }
    char *          end     = nullptr;
    const long long value   = std::strtoll(env, &end, 10);
    // Invalid if strtoll consumed nothing, or trailing non-whitespace remains.
    bool            invalid = (end == env);
    if (!invalid) {
        for (const char * p = end; *p != '\0'; ++p) {
            if (*p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
                invalid = true;
                break;
            }
        }
    }
    if (invalid) {
        GGML_LOG_WARN(
            "[SYCL] GGML_SYCL_OP_TIMEOUT_MS=\"%s\" is not a valid integer; "
            "using default %lld ms\n",
            env, (long long) watchdog_default_timeout_ms);
        return watchdog_default_timeout_ms;
    }
    if (value < 0) {
        GGML_LOG_WARN(
            "[SYCL] GGML_SYCL_OP_TIMEOUT_MS=%lld is negative; "
            "using default %lld ms (set to 0 to explicitly disable)\n",
            value, (long long) watchdog_default_timeout_ms);
        return watchdog_default_timeout_ms;
    }
    return (int64_t) value;
}

void ggml_sycl_watchdog_start() {
    std::lock_guard<std::mutex> lock(g_watchdog_thread_mutex);
    if (g_watchdog_active.load(std::memory_order_acquire)) {
        return;
    }
    const int64_t timeout_ms = ggml_sycl_parse_op_timeout_ms();
    if (timeout_ms == 0) {
        GGML_LOG_INFO("[SYCL] Watchdog disabled (GGML_SYCL_OP_TIMEOUT_MS=0)\n");
        return;
    }
    GGML_LOG_INFO("[SYCL] Watchdog started (GGML_SYCL_OP_TIMEOUT_MS=%lld, poll=%lld ms)\n", (long long) timeout_ms,
                  (long long) watchdog_poll_ms);
    g_watchdog_last_tick_ns.store(ggml_sycl_watchdog_now_ns(), std::memory_order_relaxed);
    g_watchdog_active.store(true, std::memory_order_release);
    g_watchdog_thread = std::thread(watchdog_thread_fn, timeout_ms);
}

void ggml_sycl_watchdog_stop() {
    std::thread worker;
    {
        std::lock_guard<std::mutex> lock(g_watchdog_thread_mutex);
        g_watchdog_active.store(false, std::memory_order_release);
        if (g_watchdog_thread.joinable()) {
            worker = std::move(g_watchdog_thread);
        }
    }
    if (worker.joinable()) {
        worker.join();
    }
}

bool ggml_sycl_device_query_host_unified(const sycl::device & dev, bool & known) {
    try {
        const bool host_unified = dev.get_info<sycl::info::device::host_unified_memory>();
        known                   = true;
        return host_unified;
    } catch (const ggml_sycl_fallback_error &) {
        throw;
    } catch (...) {
        known = false;
        return false;
    }
}

bool ggml_sycl_device_is_host_unified(const sycl::device & dev) {
    bool known = false;
    return ggml_sycl_device_query_host_unified(dev, known);
}

// Moved here (from a file-local static in unified-cache.cpp) so both the
// unified-cache VRAM-arena budget path and ggml-sycl.cpp's placement-plan
// budget path can share one implementation instead of drifting apart.
size_t ggml_sycl_get_total_system_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return static_cast<size_t>(status.ullTotalPhys);
    }
    return 0;
#else
    long pages     = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || page_size <= 0) {
        return 0;
    }
    return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
#endif
}

size_t ggml_sycl_get_available_system_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return static_cast<size_t>(status.ullAvailPhys);
    }
    return 0;
#else
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char               key[64]  = {};
        char               unit[32] = {};
        unsigned long long value_kb = 0;
        while (std::fscanf(f, "%63s %llu %31s", key, &value_kb, unit) == 3) {
            if (std::strcmp(key, "MemAvailable:") == 0) {
                std::fclose(f);
                return static_cast<size_t>(value_kb) * 1024ULL;
            }
        }
        std::fclose(f);
    }
#    ifdef _SC_AVPHYS_PAGES
    long pages     = sysconf(_SC_AVPHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
    }
#    endif
    return 0;
#endif
}

size_t ggml_sycl_vram_budget_base_mem(bool host_unified, size_t raw_total_mem) {
    if (!host_unified) {
        return raw_total_mem;  // Discrete GPU: unchanged -- this function is a no-op.
    }

    // Integrated GPUs report system RAM as "global memory" (see
    // llama.cpp-403s). A flat PERCENTAGE of that number is not a real fix:
    // it still scales with host RAM, so on a big-RAM box it can exceed a
    // real discrete card's dedicated VRAM outright (measured: 25% of this
    // host's ~211 GB available gave the iGPU a 53 GB arena against the
    // B70's 31.9 GB and the B50's 15.9 GB -- the device least likely to do
    // useful work would hold the largest reservation on the machine, and a
    // bigger machine makes that worse, not better).
    //
    // Use a small, fixed absolute cap instead. "An integrated GPU gets a
    // fixed modest arena because its memory is the host's memory" is a
    // story that holds on any machine; a percentage dressed up to look
    // bounded is not. The available-RAM fraction below is kept ONLY as a
    // second, tighter ceiling so a small machine (e.g. 8 GB total) degrades
    // further still rather than reserving the full absolute cap outright.
    constexpr size_t kIntegratedGpuAbsoluteCapBytes  = 6ull * 1024ull * 1024ull * 1024ull;  // 6 GiB
    constexpr double kIntegratedGpuAvailableFraction = 0.25;

    const size_t available = ggml_sycl_get_available_system_memory_bytes();
    size_t       cap       = kIntegratedGpuAbsoluteCapBytes;
    if (available > 0) {
        cap = std::min(cap, static_cast<size_t>(available * kIntegratedGpuAvailableFraction));
    } else {
        // Detection failed. Keep the absolute cap rather than falling back
        // to the raw (unbounded) device total -- an unconditional fallback
        // here would silently reintroduce the exact bug this function
        // exists to close on any host where /proc/meminfo is unreadable.
        GGML_LOG_WARN(
            "[SYCL] host-unified device: available system memory query failed; "
            "using the %.1f MB absolute cap without a RAM-based second ceiling. "
            "Set GGML_SYCL_VRAM_BUDGET_PCT to constrain this further if needed.\n",
            kIntegratedGpuAbsoluteCapBytes / (1024.0 * 1024.0));
    }

    const size_t base_mem = std::min(raw_total_mem, cap);
    if (base_mem < raw_total_mem) {
        GGML_LOG_WARN(
            "[SYCL] device is host-unified; VRAM budget capped at %.1f MB "
            "(reported global_mem %.1f MB, %.1f MB currently available system RAM)\n",
            base_mem / (1024.0 * 1024.0), raw_total_mem / (1024.0 * 1024.0), available / (1024.0 * 1024.0));
    }
    return base_mem;
}

bool gpu_has_xmx(sycl::device & dev) {
    return dev.has(sycl::aspect::ext_intel_matrix);
}

namespace {

enum class mxfp4_gateup_ksplit_mode { EXPLICIT, AUTO };

struct mxfp4_gateup_ksplit_config {
    mxfp4_gateup_ksplit_mode mode           = mxfp4_gateup_ksplit_mode::EXPLICIT;
    int                      explicit_value = 1;
};

// Read once per process (llama.cpp-lis9, plan Task G2): every other
// GGML_SYCL_* accessor in this fork follows this same
// static-const-immediately-invoked-lambda idiom (e.g.
// mxfp4_moe_gateup_m2_tg1_index_enabled, mmvq.cpp), and the numerics test
// for this accessor (tests/test-sycl-mxfp4-gateup-ksplit-numerics.cpp)
// relies on that: it forks a fresh process per S value specifically because
// a second setenv() within one process would be silently ignored here.
mxfp4_gateup_ksplit_config mxfp4_gateup_ksplit_parse_env() {
    mxfp4_gateup_ksplit_config cfg;
    const char *               env = std::getenv("GGML_SYCL_MXFP4_GATEUP_KSPLIT");
    if (!env || env[0] == '\0') {
        return cfg;
    }
    if (std::strcmp(env, "auto") == 0) {
        cfg.mode = mxfp4_gateup_ksplit_mode::AUTO;
        return cfg;
    }
    // llama.cpp-lis9 quality round 1 (nits 5, 6): use the fork's
    // invalid-env-value convention (GGML_LOG_WARN, e.g.
    // mmvq_parse_env_mb_value at mmvq.cpp:~22322) instead of a raw fprintf,
    // and detect strtol overflow via errno -- strtol saturates to
    // LONG_MIN/LONG_MAX on overflow WITHOUT failing the endptr check below
    // (it still consumes every digit), so an overflowing value would
    // otherwise reach `static_cast<int>(parsed)` below with `parsed` outside
    // int's range: an out-of-range integer conversion, UB pre-C++20 and
    // implementation-defined after. Reset errno first -- strtol does not
    // clear a stale value from an earlier call.
    errno              = 0;
    char *     end     = nullptr;
    const long parsed  = std::strtol(env, &end, 10);
    const bool garbage = (end == env) || (*end != '\0');
    if (garbage) {
        GGML_LOG_WARN(
            "[SYCL] unknown GGML_SYCL_MXFP4_GATEUP_KSPLIT=%s (expected \"auto\" or an integer), falling "
            "back to 1\n",
            env);
        return cfg;
    }
    if (errno == ERANGE) {
        // Clamp on the `long` value's sign, never on a truncated int: casting
        // an out-of-int-range `long` to `int` first (then clamping that) is
        // exactly the UB this branch exists to avoid.
        GGML_LOG_WARN("[SYCL] GGML_SYCL_MXFP4_GATEUP_KSPLIT=%s is out of range; clamping to [1, 4]\n", env);
        cfg.explicit_value = parsed > 0 ? 4 : 1;
        return cfg;
    }
    cfg.explicit_value = static_cast<int>(parsed);
    return cfg;
}

int clamp_ksplit(int value) {
    if (value < 1) {
        return 1;
    }
    if (value > 4) {
        return 4;
    }
    return value;
}

// Memoized once, shared by both accessors below (llama.cpp-lis9 spec round 1,
// nit 7's fix reuses this rather than each accessor keeping its own copy of
// the env parse).
const mxfp4_gateup_ksplit_config & mxfp4_gateup_ksplit_cfg() {
    static const mxfp4_gateup_ksplit_config cfg = mxfp4_gateup_ksplit_parse_env();
    return cfg;
}

}  // namespace

bool ggml_sycl_mxfp4_gateup_ksplit_is_auto() {
    return mxfp4_gateup_ksplit_cfg().mode == mxfp4_gateup_ksplit_mode::AUTO;
}

int ggml_sycl_mxfp4_gateup_ksplit(int device) {
    const mxfp4_gateup_ksplit_config & cfg = mxfp4_gateup_ksplit_cfg();

    if (cfg.mode == mxfp4_gateup_ksplit_mode::EXPLICIT) {
        // `device` is unused on this branch by design -- see
        // ggml_sycl_mxfp4_gateup_ksplit_is_auto()'s doc comment (common.hpp):
        // callers on the hot (non-auto) path pass -1 here specifically to
        // avoid a device-id lookup they do not need.
        return clamp_ksplit(cfg.explicit_value);
    }

    // "auto": clamp(compute_units / 128, 1, 4). A 128-CU card (the B50)
    // resolves to compute_units/128 == 1 exactly, so this formula alone
    // -- with no separate compute_units <= 128 special case -- already gives
    // S=1 there; a query failure (device out of range, or the capability
    // query itself failing at common.cpp's query_xmx_capabilities) defaults
    // compute_units to 0, which also resolves to S=1, the safe unmodified
    // path.
    uint32_t compute_units = 0;
    if (device >= 0 && device < ggml_sycl_info().device_count) {
        compute_units = ggml_sycl_info().devices[device].xmx_caps.compute_units;
    }
    const int scaled = compute_units > 0 ? static_cast<int>(compute_units / 128) : 1;
    return clamp_ksplit(scaled);
}

XMXCapabilities query_xmx_capabilities(sycl::device & dev) {
    XMXCapabilities caps;

    try {
        caps.compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    } catch (...) {
    }
    try {
        caps.global_mem_size = dev.get_info<sycl::info::device::global_mem_size>();
    } catch (...) {
    }
    try {
        caps.max_mem_alloc_size = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    } catch (...) {
    }
    try {
        caps.max_work_group_size = dev.get_info<sycl::info::device::max_work_group_size>();
    } catch (...) {
    }
    try {
        caps.slm_size = dev.get_info<sycl::info::device::local_mem_size>();
    } catch (...) {
    }
    try {
        const auto sizes          = dev.get_info<sycl::info::device::sub_group_sizes>();
        caps.sub_group_size_count = std::min(sizes.size(), XMXCapabilities::MAX_RECORDED_SUB_GROUP_SIZES);
        for (size_t i = 0; i < caps.sub_group_size_count; ++i) {
            caps.sub_group_sizes[i] = sizes[i];
            caps.max_sub_group_size = std::max(caps.max_sub_group_size, sizes[i]);
            if (sizes[i] == 32) {
                caps.preferred_sub_group_size = 32;
            }
        }
        if (caps.preferred_sub_group_size == 0) {
            caps.preferred_sub_group_size = caps.max_sub_group_size;
        }
    } catch (...) {
    }
    caps.supports_usm_device = dev.has(sycl::aspect::usm_device_allocations);
    caps.supports_usm_shared = dev.has(sycl::aspect::usm_shared_allocations);
    caps.supports_usm_host   = dev.has(sycl::aspect::usm_host_allocations);
    caps.supports_fp16_type  = dev.has(sycl::aspect::fp16);

    if (!dev.has(sycl::aspect::ext_intel_matrix)) {
        return caps;
    }
    caps.supported = true;

#if defined(SYCL_EXT_ONEAPI_MATRIX_VERSION) && SYCL_EXT_ONEAPI_MATRIX_VERSION >= 1
    using namespace sycl::ext::oneapi::experimental;

    try {
        auto combinations = dev.get_info<info::device::matrix_combinations>();

        for (const auto & combo : combinations) {
            // Find int8 configuration (for Q8_0)
            if (combo.atype == matrix_type::sint8 && combo.btype == matrix_type::sint8) {
                caps.supports_int8 = true;
                caps.M             = combo.msize;
                caps.N             = combo.nsize;
                caps.K             = combo.ksize;

                GGML_SYCL_DEBUG("[XMX] int8: M=%zu, N=%zu, K=%zu\n", caps.M, caps.N, caps.K);
            }

            if (combo.atype == matrix_type::fp16 && combo.btype == matrix_type::fp16) {
                caps.supports_fp16 = true;
            }
        }
    } catch (const sycl::exception & e) {
        GGML_SYCL_DEBUG("[XMX] Query failed: %s\n", e.what());
    }
#else
    // Fallback: assume Intel Arc defaults
    caps.supports_int8 = true;
    caps.supports_fp16 = true;
    caps.M             = 8;
    caps.N             = 16;
    caps.K             = 32;
    GGML_SYCL_DEBUG("[XMX] Using default config: M=8, N=16, K=32\n");
#endif

    // The current MXFP4 MoE XMX kernels execute selected-expert decode as a
    // single useful DPAS N column. Aggregating multiple N tiles into one layout
    // group lowers the group count, but each work item still consumes only the
    // first result column and pays extra weight-load/packing cost. Keep one
    // queried hardware N tile for this layout until we have a batching-aware
    // kernel that fills the additional N columns.
    bool slm_calculation_success = false;

    if (caps.M > 0 && caps.N > 0 && caps.K > 0 && caps.slm_size > 0) {
        // SLM reservation for LUT (MXFP4->INT8 lookup table)
        constexpr size_t LUT_BYTES = 16;

        // SLM reservation for token tile (M × K × sizeof(int8))
        // Each work-group needs token data for the queried XMX M tile.
        size_t token_tile_bytes = caps.M * caps.K * sizeof(int8_t);

        // Remaining SLM budget after reserving LUT and tokens.
        const size_t reserved_slm    = LUT_BYTES + token_tile_bytes;
        size_t       slm_for_weights = caps.slm_size > reserved_slm ? caps.slm_size - reserved_slm : 0;

        // Calculate weight tile size for MXFP4 (4-bit quantization)
        // Per tile in N dimension: XMX_N * XMX_K / 2 bytes
        size_t weight_tile_bytes = caps.N * caps.K / 2;

        // Max tiles_n that fit in available SLM (conservative: 50% of remaining budget).
        // The current singleton selected-expert executor only consumes one useful
        // DPAS N tile. Larger layout groups fit in SLM, but measured neutral/slower
        // on GPT-OSS until a grouped/batched kernel fills the extra N columns.
        if (weight_tile_bytes > 0 && slm_for_weights > 0) {
            constexpr int singleton_supported_tiles_n = 1;
            int           max_tiles_from_slm          = static_cast<int>((slm_for_weights / 2) / weight_tile_bytes);
            caps.optimal_tiles_n    = std::max(1, std::min(singleton_supported_tiles_n, max_tiles_from_slm));
            slm_calculation_success = true;

            GGML_LOG_INFO(
                "[XMX] decode-aware optimal_tiles_n=%d (SLM=%zuKB, max_slm_tiles_n=%d, weight_tile=%zuB, "
                "token_tile=%zuB)\n",
                caps.optimal_tiles_n, caps.slm_size / 1024, max_tiles_from_slm, weight_tile_bytes, token_tile_bytes);
        }
    }

    // Fallback to default calculation if SLM info unavailable or calculation failed
    if (!slm_calculation_success && caps.M > 0 && caps.N > 0) {
        caps.optimal_tiles_m = std::min(4, static_cast<int>(32 / caps.M));
        caps.optimal_tiles_n = 1;
    }

    return caps;
}

int64_t downsample_sycl_global_range(int64_t accumulate_block_num, int64_t block_size) {
    const int64_t max_range          = std::numeric_limits<int>::max();
    int64_t       sycl_down_blk_size = block_size;
    int64_t       global_range       = accumulate_block_num * sycl_down_blk_size;
    while (global_range > max_range) {
        sycl_down_blk_size /= 2;
        global_range = accumulate_block_num * sycl_down_blk_size;
    }
    return sycl_down_blk_size;
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
std::atomic<size_t> g_sycl_debug_live_kv_view_extra_count{ 0 };
#endif

void retain_extra_gpu(ggml_tensor_extra_gpu * extra) {
    if (!extra) {
        return;
    }
    extra->refcount.fetch_add(1, std::memory_order_relaxed);
}

void release_extra_gpu(ggml_tensor_extra_gpu * extra, std::vector<queue_ptr> streams) {
    if (!extra) {
        return;
    }
    const int prev = extra->refcount.fetch_sub(1, std::memory_order_acq_rel);
    GGML_ASSERT(prev > 0);
    if (prev > 1) {
        return;
    }
    // No backend context's staged-ring payload record names this extra any more (llama.cpp-o9uw): each holds the extra
    // without a reference, and the contexts that run a model go before its weights.
    GGML_ASSERT(extra->weight_ext == nullptr ||
                extra->weight_ext->moe_stream_payload_records.load(std::memory_order_acquire) == 0);

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        // llama.cpp-h9uv: events/xmx/moe live behind the lazily-allocated
        // weight_ext extension now. This sweep runs for EVERY extra release
        // (activation, KV-view, and weight alike -- see
        // ggml_backend_sycl_buffer_reset's COMPUTE branch and
        // ~ggml_backend_sycl_buffer_context() above), so it must null-check
        // weight_ext rather than call weight() -- the lazy allocator would
        // force-construct the ~250 KB extension on every one of the 838-per-
        // rebuild activation releases, exactly reintroducing the churn this
        // struct split exists to remove. An activation/view extra never has
        // weight_ext set (nothing on that path ever touches it), so this
        // sweep is a no-op for them, same as before the split. Hoisted into
        // one local rather than re-testing extra->weight_ext at each of the
        // two blocks below that need it.
        const bool has_weight_ext = extra->weight_ext != nullptr;
        if (has_weight_ext) {
            for (int64_t is = 0; is < GGML_SYCL_MAX_STREAMS; ++is) {
                if (extra->weight_ext->events[i][is] != nullptr) {
                    SYCL_CHECK(CHECK_TRY_ERROR(dpct::destroy_event(extra->weight_ext->events[i][is])));
                }
            }
        }
        if (extra->data_device_ptr(i) != nullptr && streams.size() > 0) {
            ggml_sycl_set_device(i);
            // Owning tensor storage is released by clearing data_handle.
            if (extra->data_handle[i].valid()) {
                extra->data_handle[i] = {};
            } else {
                // Check if this is a pool allocation (via alloc_registry)
                const auto * reg = ggml_sycl::alloc_registry::instance().lookup(extra->data_device[i]);
                if (reg && reg->type == ggml_sycl::alloc_type::HOST_PINNED) {
                    // Pool allocation - return to pool via unified_cache
                    auto * ucache = ggml_sycl::get_unified_cache_for_device(i);
                    if (ucache && extra->data_device_size[i] > 0) {
                        ucache->host_pool_free(extra->data_device[i], extra->data_device_size[i]);
                    }
                } else if (extra->data_device_size[i] > 0) {
                    GGML_ASSERT(false && "data_device release without unified allocation handle");
                }
            }
            extra->data_device[i]      = nullptr;
            extra->data_handle[i]      = ggml_sycl::mem_handle{};
            extra->data_device_size[i] = 0;
        }
        // Free XMX MXFP4 tiled cache. The tensor layout is a non-owning view of
        // the smart handle, so clear any alias before releasing the handle.
        void * xmx_tiled = extra->xmx_tiled_ptr(i);
        if (xmx_tiled != nullptr && streams.size() > 0) {
            const bool layout_alias =
                (extra->layout.mode == GGML_LAYOUT_XMX_TILED && extra->layout.data_ptr == xmx_tiled);
            if (layout_alias) {
                extra->layout.data_ptr    = nullptr;
                extra->layout.owns_memory = false;
            }
            ggml_sycl_set_device(i);
            // xmx_tiled_ptr(i) resolved non-null above, so weight_ext is set.
            extra->weight_ext->xmx_mxfp4_tiled_handle[i] = {};
        }
        if (extra->xmx_staging_ptr(i) != nullptr && streams.size() > 0) {
            ggml_sycl_set_device(i);
            // xmx_staging_ptr(i) resolved non-null above, so weight_ext is set.
            extra->weight_ext->xmx_mxfp4_tiled_aos_staging_handle[i] = {};
            extra->weight_ext->xmx_mxfp4_tiled_aos_staging_size[i]   = 0;
        }

        if (has_weight_ext) {
            std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> dropped_bundle;
            ggml_sycl::mem_handle                                   old_ptrs_handle;
            std::vector<ggml_sycl::mem_handle>                        old_expert_handles;
            std::vector<ggml_sycl::mem_handle>                        old_leases;
            ggml_sycl::mem_handle                                   old_compact_handle;
            ggml_sycl::mem_handle                                   old_missing_handle;
            {
                std::lock_guard<std::mutex> lock(extra->weight_ext->moe_ptr_table_bundle_mutex[i]);
                dropped_bundle  = extra->weight_ext->invalidate_moe_ptr_table_cached_bundle_locked(i);
                old_ptrs_handle = std::move(extra->weight_ext->moe_expert_ptrs_handle[i]);
                extra->weight_ext->moe_expert_ptrs_size[i]          = 0;
                extra->weight_ext->moe_expert_ptrs_from_prealloc[i] = false;
                extra->weight_ext->moe_device_table_valid[i]        = false;
                old_expert_handles.swap(extra->weight_ext->moe_expert_handles[i]);
                old_leases = extra->weight_ext->moe_expert_ptrs_leases[i].take_all();
                extra->weight_ext->moe_hybrid_decode_stamp[i] = {};

                old_compact_handle = std::move(extra->weight_ext->moe_expert_ptrs_compact_handle[i]);
                extra->weight_ext->moe_expert_ptrs_compact_size[i]          = 0;
                extra->weight_ext->moe_expert_ptrs_compact_capacity[i]      = 0;
                extra->weight_ext->moe_expert_ptrs_compact_from_prealloc[i] = false;
                old_missing_handle = std::move(extra->weight_ext->moe_expert_ptrs_missing_handle[i]);
                extra->weight_ext->moe_expert_ptrs_missing_from_prealloc[i] = false;
            }
            dropped_bundle.reset();
            extra->weight_ext->moe_hybrid_decode[i].reset();
            old_leases.clear();
            old_expert_handles.clear();
            old_ptrs_handle    = {};
            old_compact_handle = {};
            old_missing_handle = {};
        }
    }

    // Release unified layout-managed memory (handles SOA, COALESCED, XMX_TILED buffers)
    if (extra->layout.owns_memory && extra->layout.data_ptr && streams.size() > 0) {
        int dev = extra->layout.device_id;
        if (dev >= 0 && dev < static_cast<int>(streams.size())) {
            ggml_sycl_set_device(dev);
            ggml_sycl_release_layout(extra->layout, *(streams[dev]));
        }
    }

    ggml_sycl_unregister_optimize_feature(&extra->optimized_feature);
    extra->clear_moe_storage_handles();
#if defined(GGML_SYCL_PRIVATE_TESTING)
    // llama.cpp-asdt (plan task L2b, jemalloc-profile bug fix): this is the
    // one place release_extra_gpu() deletes `extra` (every early return
    // above means the refcount did not reach zero; a second, unrelated
    // `delete extra` exists in ggml_backend_sycl_register_host_weight_tensor
    // (ggml-sycl.cpp) for an extra that failed device-id resolution
    // immediately after its own allocation, in the same function, which a
    // KV-view extra can never reach). Attribute the deletion to the
    // live-KV-view counter regardless of which call site's release brought
    // it here -- see g_sycl_debug_live_kv_view_extra_count's declaration.
    if (extra->debug_is_kv_view_extra) {
        g_sycl_debug_live_kv_view_extra_count.fetch_sub(1, std::memory_order_relaxed);
    }
#endif
    delete extra;
}

// A compute buffer hands the extra of an old tensor to a new one (llama.cpp-lre8). Destroying and constructing it in
// place leaves no member of the old tensor's, and reuses its storage. Anything release_extra_gpu() does for a compute
// extra beyond the destructor belongs here too.
void reset_extra_gpu(ggml_tensor_extra_gpu * extra) {
    GGML_ASSERT(extra->refcount.load(std::memory_order_acquire) == 1 && extra->weight_ext == nullptr &&
                !extra->debug_is_kv_view_extra);
    ggml_sycl_unregister_optimize_feature(&extra->optimized_feature);
    extra->~ggml_tensor_extra_gpu();
    ::new (extra) ggml_tensor_extra_gpu{};
}

// ============================================================================
// FFN Norm Cache for Tensor Parallelism
// ============================================================================
// The GGML backend scheduler may reuse the FFN norm buffer before TP can
// access it for device 1's computation. We cache FFN norm output immediately
// after the MUL operation to prevent stale data issues.

std::unordered_map<int, ffn_norm_cache_entry> g_tp_ffn_norm_cache;
std::mutex                                    g_tp_ffn_norm_cache_mutex;
int                                           g_tp_current_pass_id = 0;
bool                                          g_tp_enabled         = false;

void ggml_sycl_tp_cache_ffn_norm(int          layer,
                                 const void * data,
                                 int64_t      ne0,
                                 int64_t      ne1,
                                 size_t       size,
                                 queue_ptr    stream) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return;
    }

    // Multi-process mode: Skip caching - each process has only one device
    // and CCL handles cross-process communication
    if (g_sycl_tp_config.is_multiprocess) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_tp_ffn_norm_cache_mutex);

    ffn_norm_cache_entry & entry = g_tp_ffn_norm_cache[layer];

    // Reallocate if size changed
    if (entry.size != size) {
        if (entry.data != nullptr) {
            if (g_ggml_sycl_tp_debug) {
                fprintf(stderr, "TP DEBUG FFN_NORM_CACHE layer %d: freeing old cache at %p\n", layer, entry.data);
            }
            entry.data_handle = {};
            entry.data        = nullptr;
        }
        if (entry.data_dev1 != nullptr) {
            int dev1 = g_sycl_tp_config.devices[1];
            ggml_sycl_set_device(dev1);
            entry.data_dev1_handle = {};
            entry.data_dev1        = nullptr;
            ggml_sycl_set_device(g_sycl_tp_config.devices[0]);
        }
        // Allocate new buffers
        ggml_sycl::alloc_request req{};
        req.queue                          = stream;
        req.device                         = g_sycl_tp_config.devices[0];
        req.size                           = size;
        req.intent.role                    = ggml_sycl::alloc_role::TP_TMP;
        req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
        req.intent.constraints.must_device = true;
        entry.data_handle = ggml_sycl::unified_allocate(req);
        entry.data = entry.data_ptr();
        int dev1   = g_sycl_tp_config.devices[1];
        ggml_sycl_set_device(dev1);
        queue_ptr stream1 = &ggml_sycl_get_device(dev1).default_queue();
        req.queue         = stream1;
        req.device        = dev1;
        entry.data_dev1_handle = ggml_sycl::unified_allocate(req);
        entry.data_dev1 = entry.data_dev1_ptr();
        ggml_sycl_set_device(g_sycl_tp_config.devices[0]);
        if (!entry.data || !entry.data_dev1) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate FFN norm cache buffers for layer %d\n", layer);
            entry.data_handle      = {};
            entry.data_dev1_handle = {};
            entry.data             = nullptr;
            entry.data_dev1        = nullptr;
            ggml_sycl_set_device(g_sycl_tp_config.devices[0]);
            entry.size = 0;
            return;
        }
    }

    // Copy current FFN norm output to cache through smart handles.
    ggml_sycl_common_mem_copy(*stream, entry.data, data, size);

    // Also copy to device 1's buffer (via host staging).
    // D2H on stream (in-order, depends on prior memcpy above).
    // Must wait for D2H before H2D on stream1 (cross-device).
    ggml_sycl::alloc_request host_req{};
    host_req.queue                               = stream;
    host_req.device                              = g_sycl_tp_config.devices[0];
    host_req.size                                = size;
    host_req.intent.role                         = ggml_sycl::alloc_role::TP_TMP;
    host_req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
    host_req.intent.constraints.must_host_pinned = true;
    host_req.intent.constraints.use_pinned_pool  = true;
    ggml_sycl::mem_handle host_handle = ggml_sycl::unified_allocate(host_req);
    auto                  host_res    = host_handle.resolve(g_sycl_tp_config.devices[0]);
    if (!host_res || host_res.on_device || host_res.ptr == nullptr) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate host staging for FFN norm cache (%zu bytes)\n", size);
        return;
    }
    auto data_handle = ggml_sycl_memcpy_handle_for_raw_ptr(data, g_sycl_tp_config.devices[0]);
    ggml_sycl::mem_copy(host_handle, data_handle, size, *stream);
    int dev1 = g_sycl_tp_config.devices[1];
    ggml_sycl_set_device(dev1);
    queue_ptr stream1 = &ggml_sycl_get_device(dev1).default_queue();
    ggml_sycl::mem_copy(entry.data_dev1_handle, host_handle, size, *stream1);
    ggml_sycl_set_device(g_sycl_tp_config.devices[0]);

    entry.ne0     = ne0;
    entry.ne1     = ne1;
    entry.size    = size;
    entry.pass_id = g_tp_current_pass_id;
}

void * ggml_sycl_tp_get_cached_ffn_norm(int layer, int device) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_tp_ffn_norm_cache_mutex);

    auto it = g_tp_ffn_norm_cache.find(layer);
    if (it == g_tp_ffn_norm_cache.end()) {
        return nullptr;
    }

    const ffn_norm_cache_entry & entry = it->second;

    // NOTE: We do NOT check pass_id for staleness anymore.
    // The cache is updated whenever device 0 runs the MUL for ffn_norm.
    // On generation passes, device 1's backend may be called instead of device 0's,
    // but the cached values from device 0's last run are still valid since the
    // FFN norm computation depends only on the current input token embedding,
    // which is correctly handled by the compute graph.
    //
    // The key insight: FFN norm values change per-pass because the input changes.
    // But if device 1 is running the pass, device 0 also runs the same pass
    // (just the SYCL scheduler may call device 1's backend first).
    // So when device 0's backend runs, it will update the cache.
    //
    // For now, we'll return the cached data regardless of pass_id.
    // This may cause issues if device 0's backend doesn't run at all on a pass,
    // but that would be a scheduler bug.

    // Return appropriate buffer for device
    int main_device = g_sycl_tp_config.devices[0];
    if (device == main_device) {
        return entry.data_ptr();
    } else {
        return entry.data_dev1_ptr();
    }
}

void ggml_sycl_tp_clear_ffn_norm_cache(int layer) {
    std::lock_guard<std::mutex> lock(g_tp_ffn_norm_cache_mutex);

    auto it = g_tp_ffn_norm_cache.find(layer);
    if (it != g_tp_ffn_norm_cache.end()) {
        it->second.data_handle      = {};
        it->second.data_dev1_handle = {};
        g_tp_ffn_norm_cache.erase(it);
    }
}

void ggml_sycl_tp_new_pass() {
    g_tp_current_pass_id++;
}

// ============================================================================
// Global TP Config and Function Implementations
// ============================================================================

// Global TP config definition
ggml_sycl_tp_config g_sycl_tp_config = {};

// Shared reduce buffer for ALL_REDUCE
static float *               g_tp_shared_reduce_buf      = nullptr;
static size_t                g_tp_shared_reduce_buf_size = 0;
static std::mutex            g_tp_shared_reduce_mutex;
static ggml_sycl::mem_handle g_tp_shared_reduce_handle;

// Persistent host buffers for CPU-based ALL_REDUCE (avoids per-call malloc/free)
static float *               g_tp_host_buf0     = nullptr;  // Buffer for device 0 data
static float *               g_tp_host_buf1     = nullptr;  // Buffer for device 1 data
static size_t                g_tp_host_buf_size = 0;
static ggml_sycl::mem_handle g_tp_host_buf0_handle;
static ggml_sycl::mem_handle g_tp_host_buf1_handle;

void ggml_sycl_tp_init(const int * device_ids, int num_devices) {
    if (num_devices < 1 || num_devices > GGML_SYCL_MAX_DEVICES) {
        GGML_LOG_ERROR("SYCL TP: Invalid number of devices: %d\n", num_devices);
        return;
    }

    g_sycl_tp_config.enabled    = true;
    g_sycl_tp_config.world_size = num_devices;
    g_sycl_tp_config.rank       = 0;  // Default rank
    for (int i = 0; i < num_devices; i++) {
        g_sycl_tp_config.devices[i] = device_ids[i];
    }

    // Check for multi-process mode (MPI)
    const char * pmi_rank = std::getenv("PMI_RANK");
    const char * pmi_size = std::getenv("PMI_SIZE");
    if (pmi_rank && pmi_size) {
        g_sycl_tp_config.is_multiprocess = true;
        g_sycl_tp_config.mpi_rank        = std::atoi(pmi_rank);
        g_sycl_tp_config.mpi_world_size  = std::atoi(pmi_size);
        g_sycl_tp_config.rank            = g_sycl_tp_config.mpi_rank;
        g_sycl_tp_config.world_size      = g_sycl_tp_config.mpi_world_size;
        GGML_LOG_INFO("SYCL TP: Multi-process mode enabled, rank=%d/%d\n", g_sycl_tp_config.mpi_rank,
                      g_sycl_tp_config.mpi_world_size);

        // Initialize oneCCL for multi-process communication
        // In multi-process mode, each process has only ONE device visible (level_zero:$RANK)
        // Get the queue for device 0 (the only locally visible device)
        int       local_device = device_ids[0];
        queue_ptr local_queue  = &(ggml_sycl_get_device(local_device).default_queue());
        ggml_sycl_ccl_init_multiprocess(g_sycl_tp_config.mpi_rank, g_sycl_tp_config.mpi_world_size, local_queue);
    }

    GGML_SYCL_DEBUG("SYCL TP: Initialized with %d devices\n", num_devices);

    // Pre-allocate quantized comm buffers if Flash Communication is enabled
    if (ggml_sycl_quant_allreduce_enabled()) {
        // Default initial size: 16M elements (covers most FFN/attention outputs)
        // This is ~16MB for INT8 buffers, ~64MB for FP32 result buffer
        ggml_sycl_tp_init_quant_comm_buffers(16 * 1024 * 1024);
    }
}

// =============================================================================
// Persistent FFN Compute Buffers for TP Mode
// =============================================================================

std::unordered_map<int, tp_ffn_compute_buffers> g_tp_ffn_buffers;
std::mutex                                      g_tp_ffn_buffers_mutex;

std::unordered_map<int, tp_attn_compute_buffers> g_tp_attn_buffers;
std::mutex                                       g_tp_attn_buffers_mutex;

tp_host_staging_buffer g_tp_host_staging = { nullptr, 0, 0 };
std::mutex             g_tp_host_staging_mutex;

template <typename T>
static bool tp_alloc_device_buffer(ggml_sycl::alloc_request & req,
                                   size_t                     size,
                                   ggml_sycl::mem_handle &    handle,
                                   T *&                       ptr) {
    req.size = size;
    handle   = {};
    ptr      = nullptr;
    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return false;
    }
    ggml_sycl::mem_handle candidate =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    auto resolved = candidate.resolve(req.device);
    if (!resolved.ptr || !resolved.on_device) {
        return false;
    }
    handle = std::move(candidate);
    ptr    = static_cast<T *>(handle.resolve(req.device).ptr);
    return ptr != nullptr;
}

static void tp_ffn_reset_handles(tp_ffn_compute_buffers & bufs) {
    bufs.input_q8_handle    = {};
    bufs.gate_out_handle    = {};
    bufs.up_out_handle      = {};
    bufs.hidden_out_handle  = {};
    bufs.hidden_q8_handle   = {};
    bufs.partial_out_handle = {};
    bufs.input_q8_dev       = nullptr;
    bufs.gate_out           = nullptr;
    bufs.up_out             = nullptr;
    bufs.hidden_out         = nullptr;
    bufs.hidden_q8_dev      = nullptr;
    bufs.partial_out        = nullptr;
    bufs.allocated          = false;
}

tp_ffn_compute_buffers * ggml_sycl_tp_ensure_ffn_buffers(int       layer,
                                                         int       device,
                                                         queue_ptr stream,
                                                         int64_t   K_full_padded,
                                                         int64_t   N_hidden_shard_padded,
                                                         int64_t   batch,
                                                         int64_t   N_out) {
    std::lock_guard<std::mutex> lock(g_tp_ffn_buffers_mutex);

    auto                     it   = g_tp_ffn_buffers.find(layer);
    tp_ffn_compute_buffers * bufs = nullptr;

    if (it == g_tp_ffn_buffers.end()) {
        // Initialize empty entry
        g_tp_ffn_buffers[layer] = {};
        bufs                    = &g_tp_ffn_buffers[layer];
    } else {
        bufs = &it->second;
    }

    // Check if we need to allocate or resize
    bool needs_alloc  = !bufs->allocated;
    bool needs_resize = bufs->allocated &&
                        (K_full_padded > bufs->K_full_padded || N_hidden_shard_padded > bufs->N_hidden_shard_padded ||
                         batch > bufs->batch_max || N_out > bufs->N_out);

    if (!needs_alloc && !needs_resize) {
        return bufs;  // Existing buffers are sufficient
    }

    // Free old buffers if resizing
    if (needs_resize && bufs->allocated) {
        tp_ffn_reset_handles(*bufs);
    }

    // Use max of current and new dimensions (with headroom for batch)
    int64_t new_batch_max       = std::max(batch, bufs->batch_max) + 16;  // Headroom for varying batch sizes
    int64_t new_K_padded        = std::max(K_full_padded, bufs->K_full_padded);
    int64_t new_N_hidden_padded = std::max(N_hidden_shard_padded, bufs->N_hidden_shard_padded);
    int64_t new_N_out           = std::max(N_out, bufs->N_out);

    // Calculate buffer sizes
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    size_t input_q8_size  = new_batch_max * new_K_padded * q8_1_ts / q8_1_bs;
    size_t hidden_size    = new_N_hidden_padded * new_batch_max * sizeof(float);
    size_t hidden_q8_size = new_batch_max * new_N_hidden_padded * q8_1_ts / q8_1_bs;
    size_t partial_size   = new_N_out * new_batch_max * sizeof(float);

    // Allocate all buffers via unified-cache with explicit handles (mubmt.9).
    ggml_sycl::alloc_request req{};
    req.queue                          = stream;
    req.device                         = device;
    req.intent.role                    = ggml_sycl::alloc_role::TP_TMP;
    req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
    req.intent.constraints.must_device = true;

    if (!tp_alloc_device_buffer(req, input_q8_size, bufs->input_q8_handle, bufs->input_q8_dev)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate input_q8_dev for layer %d\n", layer);
        *bufs = {};
        return nullptr;
    }

    if (!tp_alloc_device_buffer(req, hidden_size, bufs->gate_out_handle, bufs->gate_out)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate gate_out for layer %d\n", layer);
        tp_ffn_reset_handles(*bufs);
        *bufs = {};
        return nullptr;
    }

    if (!tp_alloc_device_buffer(req, hidden_size, bufs->up_out_handle, bufs->up_out)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate up_out for layer %d\n", layer);
        tp_ffn_reset_handles(*bufs);
        *bufs = {};
        return nullptr;
    }

    if (!tp_alloc_device_buffer(req, hidden_size, bufs->hidden_out_handle, bufs->hidden_out)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate hidden_out for layer %d\n", layer);
        tp_ffn_reset_handles(*bufs);
        *bufs = {};
        return nullptr;
    }

    if (!tp_alloc_device_buffer(req, hidden_q8_size, bufs->hidden_q8_handle, bufs->hidden_q8_dev)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate hidden_q8_dev for layer %d\n", layer);
        tp_ffn_reset_handles(*bufs);
        *bufs = {};
        return nullptr;
    }

    if (!tp_alloc_device_buffer(req, partial_size, bufs->partial_out_handle, bufs->partial_out)) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate partial_out for layer %d\n", layer);
        tp_ffn_reset_handles(*bufs);
        *bufs = {};
        return nullptr;
    }

    // Record sizes and dimensions
    bufs->input_q8_size         = input_q8_size;
    bufs->hidden_size           = hidden_size;
    bufs->hidden_q8_size        = hidden_q8_size;
    bufs->partial_size          = partial_size;
    bufs->K_full_padded         = new_K_padded;
    bufs->N_hidden_shard_padded = new_N_hidden_padded;
    bufs->batch_max             = new_batch_max;
    bufs->N_out                 = new_N_out;
    bufs->allocated             = true;
    bufs->device_id             = device;

    GGML_SYCL_DEBUG("SYCL TP: Allocated persistent FFN buffers for layer %d (K=%lld, N_hidden=%lld, batch_max=%lld)\n",
                    layer, (long long) new_K_padded, (long long) new_N_hidden_padded, (long long) new_batch_max);

    return bufs;
}

void ggml_sycl_tp_free_ffn_buffers() {
    std::lock_guard<std::mutex> lock(g_tp_ffn_buffers_mutex);

    for (auto & [layer, bufs] : g_tp_ffn_buffers) {
        if (bufs.allocated) {
            tp_ffn_reset_handles(bufs);
        }
    }
    g_tp_ffn_buffers.clear();
    GGML_SYCL_DEBUG("SYCL TP: Freed all persistent FFN buffers via unified-cache handles\n");
}

// Helper: free all allocated handles in a tp_attn_compute_buffers struct
static void tp_attn_free_handles(tp_attn_compute_buffers & bufs) {
    bufs.input_q8_handle    = {};
    bufs.q_out_handle       = {};
    bufs.k_out_handle       = {};
    bufs.v_out_handle       = {};
    bufs.attn_out_handle    = {};
    bufs.attn_q8_handle     = {};
    bufs.partial_out_handle = {};
    bufs.attn_scores_handle = {};
    bufs.input_q8_dev       = nullptr;
    bufs.q_out              = nullptr;
    bufs.k_out              = nullptr;
    bufs.v_out              = nullptr;
    bufs.attn_out           = nullptr;
    bufs.attn_q8_dev        = nullptr;
    bufs.partial_out        = nullptr;
    bufs.attn_scores        = nullptr;
    bufs.allocated          = false;
}

tp_attn_compute_buffers * ggml_sycl_tp_ensure_attn_buffers(int       layer,
                                                           int       device,
                                                           queue_ptr stream,
                                                           int64_t   n_embd,
                                                           int64_t   n_embd_q_shard,
                                                           int64_t   n_embd_k_shard,
                                                           int64_t   n_embd_v_shard,
                                                           int64_t   N_out,
                                                           int64_t   batch,
                                                           int64_t   kv_seq_len) {
    std::lock_guard<std::mutex> lock(g_tp_attn_buffers_mutex);

    auto                      it   = g_tp_attn_buffers.find(layer);
    tp_attn_compute_buffers * bufs = nullptr;

    if (it == g_tp_attn_buffers.end()) {
        g_tp_attn_buffers[layer] = {};
        bufs                     = &g_tp_attn_buffers[layer];
    } else {
        bufs = &it->second;
    }

    // Compute padded dimensions
    const int64_t q8_1_ts             = sizeof(block_q8_1);
    const int64_t q8_1_bs             = QK8_1;
    const int64_t new_n_embd_padded   = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const int64_t new_n_embd_q_padded = GGML_PAD(n_embd_q_shard, MATRIX_ROW_PADDING);

    // Determine max batch with headroom
    const int64_t new_batch_max = std::max(batch, bufs->batch_max) + 16;

    // Check if we need to allocate or resize fixed buffers.
    // Resize triggers when any dimension that affects buffer sizes grows.
    bool needs_alloc  = !bufs->allocated;
    bool needs_resize = bufs->allocated &&
                        (new_n_embd_padded > bufs->n_embd_padded || new_n_embd_q_padded > bufs->n_embd_q_shard_padded ||
                         n_embd_k_shard > bufs->n_embd_k_shard || n_embd_v_shard > bufs->n_embd_v_shard ||
                         N_out > bufs->N_out || batch > bufs->batch_max);

    if (needs_resize && bufs->allocated) {
        tp_attn_free_handles(*bufs);
    }

    if (needs_alloc || needs_resize) {
        // Use max of current and new (with headroom for batch)
        const int64_t eff_n_embd_padded = std::max(new_n_embd_padded, bufs->n_embd_padded);
        const int64_t eff_q_padded      = std::max(new_n_embd_q_padded, bufs->n_embd_q_shard_padded);
        const int64_t eff_k_shard       = std::max(n_embd_k_shard, bufs->n_embd_k_shard);
        const int64_t eff_v_shard       = std::max(n_embd_v_shard, bufs->n_embd_v_shard);
        const int64_t eff_N_out         = std::max(N_out, bufs->N_out);
        const int64_t eff_q_shard       = std::max(n_embd_q_shard, bufs->n_embd_q_shard);

        const size_t input_q8_size = (size_t) new_batch_max * eff_n_embd_padded * q8_1_ts / q8_1_bs;
        const size_t q_out_size    = (size_t) eff_q_shard * new_batch_max * sizeof(float);
        const size_t k_out_size    = (size_t) eff_k_shard * new_batch_max * sizeof(float);
        const size_t v_out_size    = (size_t) eff_v_shard * new_batch_max * sizeof(float);
        const size_t attn_q8_size  = (size_t) new_batch_max * eff_q_padded * q8_1_ts / q8_1_bs;
        const size_t partial_size  = (size_t) eff_N_out * new_batch_max * sizeof(float);

        ggml_sycl::alloc_request req{};
        req.queue                          = stream;
        req.device                         = device;
        req.intent.role                    = ggml_sycl::alloc_role::TP_TMP;
        req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
        req.intent.constraints.must_device = true;

        if (!tp_alloc_device_buffer(req, input_q8_size, bufs->input_q8_handle, bufs->input_q8_dev)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn input_q8_dev for layer %d\n", layer);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, q_out_size, bufs->q_out_handle, bufs->q_out)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn q_out for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, k_out_size, bufs->k_out_handle, bufs->k_out)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn k_out for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, v_out_size, bufs->v_out_handle, bufs->v_out)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn v_out for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, q_out_size, bufs->attn_out_handle, bufs->attn_out)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn attn_out for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, attn_q8_size, bufs->attn_q8_handle, bufs->attn_q8_dev)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn attn_q8_dev for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        if (!tp_alloc_device_buffer(req, partial_size, bufs->partial_out_handle, bufs->partial_out)) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate attn partial_out for layer %d\n", layer);
            tp_attn_free_handles(*bufs);
            *bufs = {};
            return nullptr;
        }

        // Record dimensions
        bufs->input_q8_size         = input_q8_size;
        bufs->q_out_size            = q_out_size;
        bufs->k_out_size            = k_out_size;
        bufs->v_out_size            = v_out_size;
        bufs->attn_out_size         = q_out_size;
        bufs->attn_q8_size          = attn_q8_size;
        bufs->partial_size          = partial_size;
        bufs->n_embd_padded         = eff_n_embd_padded;
        bufs->n_embd_q_shard_padded = eff_q_padded;
        bufs->n_embd_q_shard        = eff_q_shard;
        bufs->n_embd_k_shard        = eff_k_shard;
        bufs->n_embd_v_shard        = eff_v_shard;
        bufs->N_out                 = eff_N_out;
        bufs->batch_max             = new_batch_max;
        bufs->allocated             = true;
        bufs->device_id             = device;

        GGML_SYCL_DEBUG(
            "SYCL TP: Allocated persistent attn buffers for layer %d "
            "(n_embd=%lld, q_shard=%lld, batch_max=%lld)\n",
            layer, (long long) eff_n_embd_padded, (long long) eff_q_shard, (long long) new_batch_max);
    }

    // Grow attn_scores buffer on demand (kv_seq_len increases every token).
    // n_heads_q = n_embd_q_shard / head_dim; for simplicity use n_embd_q_shard / 128.
    // We don't know n_heads_q here, so size by: n_embd_q_shard * batch * kv_seq_len * sizeof(float) / head_dim.
    // But head_dim is model-specific — compute scores_size using the caller's kv_seq_len and batch.
    // The caller knows n_heads_q; pass kv_seq_len and batch and let them compute the size check themselves.
    // Here we track capacity so the caller can request growth via kv_seq_len.
    if (kv_seq_len > 0) {
        // n_heads_q derived from q_shard / head_dim (128 hardcoded for Mistral; use q_shard as proxy)
        // Actual scores size = n_heads_q * batch * kv_seq_len * sizeof(float)
        // n_heads_q = n_embd_q_shard / 128
        const int64_t n_heads_q = bufs->n_embd_q_shard / 128;
        const size_t  scores_needed =
            (size_t) n_heads_q * (size_t) bufs->batch_max * (size_t) kv_seq_len * sizeof(float);

        if (scores_needed > bufs->attn_scores_size) {
            // Grow with 25% headroom over the requested kv_seq_len
            const int64_t grow_kv = kv_seq_len + kv_seq_len / 4;
            const size_t  new_cap = (size_t) n_heads_q * (size_t) bufs->batch_max * (size_t) grow_kv * sizeof(float);

            bufs->attn_scores_handle = {};
            bufs->attn_scores        = nullptr;
            bufs->attn_scores_size   = 0;

            ggml_sycl::alloc_request scores_req{};
            scores_req.queue                          = stream;
            scores_req.device                         = device;
            scores_req.intent.role                    = ggml_sycl::alloc_role::TP_TMP;
            scores_req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
            scores_req.intent.constraints.must_device = true;

            if (!tp_alloc_device_buffer(scores_req, new_cap, bufs->attn_scores_handle, bufs->attn_scores)) {
                GGML_LOG_ERROR("SYCL TP: Failed to grow attn_scores for layer %d (kv_seq_len=%lld)\n", layer,
                               (long long) kv_seq_len);
                // Non-fatal: return bufs with attn_scores == nullptr; caller handles fallback
            } else {
                bufs->attn_scores_size = new_cap;
                GGML_SYCL_DEBUG("SYCL TP: Grew attn_scores for layer %d to kv=%lld (%zu bytes)\n", layer,
                                (long long) grow_kv, new_cap);
            }
        }
    }

    return bufs;
}

void ggml_sycl_tp_free_attn_buffers() {
    std::lock_guard<std::mutex> lock(g_tp_attn_buffers_mutex);

    for (auto & [layer, bufs] : g_tp_attn_buffers) {
        tp_attn_free_handles(bufs);
    }
    g_tp_attn_buffers.clear();
    GGML_SYCL_DEBUG("SYCL TP: Freed all persistent attention buffers\n");
}

float * ggml_sycl_tp_ensure_host_staging(size_t size, queue_ptr stream) {
    std::lock_guard<std::mutex> lock(g_tp_host_staging_mutex);

    if (g_tp_host_staging.capacity >= size && g_tp_host_staging.buf != nullptr) {
        g_tp_host_staging.size = size;
        return g_tp_host_staging.buf;
    }

    // Free old buffer
    if (g_tp_host_staging.buf != nullptr) {
        g_tp_host_staging.handle = {};
        g_tp_host_staging.buf    = nullptr;
    }

    // Allocate with headroom
    size_t                   new_capacity = size + (size / 4);  // 25% headroom
    ggml_sycl::alloc_request req{};
    req.queue                               = stream;
    req.device                              = g_sycl_tp_config.devices[0];
    req.size                                = new_capacity;
    req.intent.role                         = ggml_sycl::alloc_role::TP_TMP;
    req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
    // A file-scope holder no backend context owns yet: the interim UNOWNED, which select_zone sends to WEIGHT, where it
    // landed before routing by role (docs/design/sycl-mmap-host-tier.md §4.4 site table).
    req.intent.cohort_id                    = "tp_host_staging";
    req.intent.lifetime                     = ggml_sycl::alloc_lifetime::UNOWNED;
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (allocation) {
        ggml_sycl::mem_handle candidate =
            ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
        auto resolved = candidate.resolve(req.device);
        if (resolved.ptr && !resolved.on_device) {
            g_tp_host_staging.handle = std::move(candidate);
            g_tp_host_staging.buf = static_cast<float *>(g_tp_host_staging.handle.resolve(req.device).ptr);
        }
    }
    g_tp_host_staging.capacity = new_capacity;
    g_tp_host_staging.size     = size;
    if (!g_tp_host_staging.buf) {
        g_tp_host_staging.handle   = {};
        g_tp_host_staging.capacity = 0;
        g_tp_host_staging.size     = 0;
    }

    GGML_SYCL_DEBUG("SYCL TP: Allocated persistent host staging buffer (%zu bytes)\n", new_capacity);
    return g_tp_host_staging.buf_ptr();
}

void ggml_sycl_tp_free_host_staging() {
    std::lock_guard<std::mutex> lock(g_tp_host_staging_mutex);

    if (g_tp_host_staging.buf != nullptr) {
        g_tp_host_staging.handle   = {};
        g_tp_host_staging.buf      = nullptr;
        g_tp_host_staging.capacity = 0;
        g_tp_host_staging.size     = 0;
    }
}

// =============================================================================
// Quantized Communication Buffers (Flash Communication)
// =============================================================================

static ggml_sycl_tp_quant_comm_buffers g_tp_quant_comm_bufs = {};
static std::mutex                      g_tp_quant_comm_mutex;

bool ggml_sycl_quant_allreduce_enabled() {
    static std::atomic<int> enabled{ -1 };
    int                     val = enabled.load(std::memory_order_acquire);
    if (val < 0) {
        const char * env     = getenv("GGML_SYCL_QUANT_ALLREDUCE");
        // Enable by default for TP mode (33% bandwidth reduction)
        // Disable with GGML_SYCL_QUANT_ALLREDUCE=0
        int          new_val = (env != nullptr) ? atoi(env) : 1;

        // Only one thread will successfully CAS from -1
        if (enabled.compare_exchange_strong(val, new_val, std::memory_order_release, std::memory_order_acquire)) {
            if (new_val != 0) {
                GGML_LOG_INFO("SYCL TP: INT16 Quantized AllReduce enabled (33%% bandwidth reduction)\n");
            }
        }
        val = enabled.load(std::memory_order_acquire);
    }
    return val != 0;
}

// Get the minimum tensor size threshold for quantized allreduce
// Returns threshold from GGML_SYCL_QUANT_THRESHOLD env var, or default
static size_t get_quant_allreduce_threshold() {
    // Use atomic with sentinel value (SIZE_MAX) for uninitialized state
    static std::atomic<size_t> threshold{ SIZE_MAX };
    size_t                     val = threshold.load(std::memory_order_acquire);
    if (val == SIZE_MAX) {
        const char * env     = getenv("GGML_SYCL_QUANT_THRESHOLD");
        // Default: 65536 elements (256KB FP32)
        // Benchmarks show quant overhead hurts small tensors (tg128: 8.1 -> 6.3 t/s)
        // but helps or is neutral for larger tensors (pp512: ~same performance)
        // Crossover is around 32K-64K elements
        size_t       new_val = (env != nullptr) ? (size_t) atol(env) : 65536;
        // Only one thread will successfully CAS from SIZE_MAX
        if (threshold.compare_exchange_strong(val, new_val, std::memory_order_release, std::memory_order_acquire)) {
            if (ggml_sycl_quant_allreduce_enabled()) {
                GGML_LOG_INFO("SYCL TP: Quant AllReduce threshold = %zu elements (%.1f KB FP32)\n", new_val,
                              (float) (new_val * sizeof(float)) / 1024.0f);
            }
        }
        val = threshold.load(std::memory_order_acquire);
    }
    return val;
}

bool ggml_sycl_should_use_quant_allreduce(size_t n_elements) {
    // Must be enabled globally
    if (!ggml_sycl_quant_allreduce_enabled()) {
        return false;
    }
    // Use FP32 for small tensors (lower overhead beats bandwidth savings)
    // Use INT16 quant for large tensors (bandwidth savings outweigh overhead)
    return n_elements >= get_quant_allreduce_threshold();
}

static void ggml_sycl_tp_init_quant_comm_buffers_locked(size_t initial_size) {
    if (g_tp_quant_comm_bufs.allocated) {
        return;
    }

    // Pre-allocate with 25% headroom
    size_t alloc_size = initial_size + (initial_size / 4);

    GGML_SYCL_DEBUG("SYCL TP: Pre-allocating INT16 quant comm buffers for %zu elements\n", alloc_size);

    auto &                   q = dpct::get_in_order_queue();
    ggml_sycl::alloc_request host_req{};
    host_req.queue                               = &q;
    host_req.device                              = dpct::dev_mgr::instance().current_device_id();
    host_req.intent.role                         = ggml_sycl::alloc_role::TP_TMP;
    host_req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
    // A file-scope holder no backend context owns yet: the interim UNOWNED, which select_zone sends to WEIGHT, where it
    // landed before routing by role (docs/design/sycl-mmap-host-tier.md §4.4 site table).
    host_req.intent.cohort_id                    = "tp_quant_comm_bufs";
    host_req.intent.lifetime                     = ggml_sycl::alloc_lifetime::UNOWNED;
    host_req.intent.constraints.must_host_pinned = true;
    host_req.intent.constraints.use_pinned_pool  = true;

    host_req.size = alloc_size * sizeof(int16_t);
    ggml_sycl::alloc_handle host_q0_owner{};
    if (ggml_sycl::unified_alloc(host_req, &host_q0_owner) && host_q0_owner.ptr) {
        g_tp_quant_comm_bufs.host_q0_handle =
            ggml_sycl::detail::from_legacy_owned_alloc(std::move(host_q0_owner), GGML_LAYOUT_AOS);
        auto resolved                = g_tp_quant_comm_bufs.host_q0_handle.resolve(host_req.device);
        g_tp_quant_comm_bufs.host_q0 = resolved ? static_cast<int16_t *>(resolved.ptr) : nullptr;
    }
    ggml_sycl::alloc_handle host_q1_owner{};
    if (ggml_sycl::unified_alloc(host_req, &host_q1_owner) && host_q1_owner.ptr) {
        g_tp_quant_comm_bufs.host_q1_handle =
            ggml_sycl::detail::from_legacy_owned_alloc(std::move(host_q1_owner), GGML_LAYOUT_AOS);
        auto resolved                = g_tp_quant_comm_bufs.host_q1_handle.resolve(host_req.device);
        g_tp_quant_comm_bufs.host_q1 = resolved ? static_cast<int16_t *>(resolved.ptr) : nullptr;
    }
    host_req.size = alloc_size * sizeof(float);
    ggml_sycl::alloc_handle host_result_owner{};
    if (ggml_sycl::unified_alloc(host_req, &host_result_owner) && host_result_owner.ptr) {
        g_tp_quant_comm_bufs.host_result_handle =
            ggml_sycl::detail::from_legacy_owned_alloc(std::move(host_result_owner), GGML_LAYOUT_AOS);
        auto resolved                    = g_tp_quant_comm_bufs.host_result_handle.resolve(host_req.device);
        g_tp_quant_comm_bufs.host_result = resolved ? static_cast<float *>(resolved.ptr) : nullptr;
    }

    if (!g_tp_quant_comm_bufs.host_q0 || !g_tp_quant_comm_bufs.host_q1 || !g_tp_quant_comm_bufs.host_result) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate quant comm host buffers\n");
        g_tp_quant_comm_bufs = {};
        return;
    }

    // Initialize all device buffer pointers to nullptr
    for (int i = 0; i < GGML_SYCL_MAX_DEVICES; i++) {
        g_tp_quant_comm_bufs.dev_q[i]      = nullptr;
        g_tp_quant_comm_bufs.dev_minmax[i] = nullptr;
    }

    // Allocate device buffers on each TP device
    for (int i = 0; i < g_sycl_tp_config.world_size && i < 2; i++) {
        int dev = g_sycl_tp_config.devices[i];
        ggml_sycl_set_device(dev);
        auto & q = dpct::get_in_order_queue();

        // INT16 = 2 bytes per element (mubmt.12)
        ggml_sycl::alloc_request req{};
        req.queue       = &q;
        req.device      = dev;
        req.size        = alloc_size * sizeof(int16_t);
        req.intent.role = ggml_sycl::alloc_role::STAGING;
        ggml_sycl::alloc_handle dev_q_owner{};
        if (ggml_sycl::unified_alloc(req, &dev_q_owner) && dev_q_owner.ptr) {
            g_tp_quant_comm_bufs.dev_q_handle[i] =
                ggml_sycl::detail::from_legacy_owned_alloc(std::move(dev_q_owner), GGML_LAYOUT_AOS);
            auto resolved                 = g_tp_quant_comm_bufs.dev_q_handle[i].resolve(dev);
            g_tp_quant_comm_bufs.dev_q[i] = resolved ? static_cast<int16_t *>(resolved.ptr) : nullptr;
        }

        req.size = 2 * sizeof(float);
        ggml_sycl::alloc_handle dev_minmax_owner{};
        if (ggml_sycl::unified_alloc(req, &dev_minmax_owner) && dev_minmax_owner.ptr) {
            g_tp_quant_comm_bufs.dev_minmax_handle[i] =
                ggml_sycl::detail::from_legacy_owned_alloc(std::move(dev_minmax_owner), GGML_LAYOUT_AOS);
            auto resolved                      = g_tp_quant_comm_bufs.dev_minmax_handle[i].resolve(dev);
            g_tp_quant_comm_bufs.dev_minmax[i] = resolved ? static_cast<float *>(resolved.ptr) : nullptr;
        }

        if (!g_tp_quant_comm_bufs.dev_q[i] || !g_tp_quant_comm_bufs.dev_minmax[i]) {
            GGML_LOG_ERROR("SYCL TP: Failed to allocate quant comm device buffers on device %d\n", dev);
            g_tp_quant_comm_bufs = {};
            return;
        }
    }

    g_tp_quant_comm_bufs.capacity  = alloc_size;
    g_tp_quant_comm_bufs.allocated = true;

    GGML_SYCL_DEBUG("SYCL TP: Pre-allocated INT16 quant comm buffers: %zu elements (%zu MB INT16, %zu MB FP32)\n",
                    alloc_size, (alloc_size * sizeof(int16_t)) / (1024 * 1024),
                    (alloc_size * sizeof(float)) / (1024 * 1024));
}

void ggml_sycl_tp_init_quant_comm_buffers(size_t initial_size) {
    std::lock_guard<std::mutex> lock(g_tp_quant_comm_mutex);
    ggml_sycl_tp_init_quant_comm_buffers_locked(initial_size);
}

void ggml_sycl_tp_ensure_quant_comm_buffers(size_t n_elements) {
    std::lock_guard<std::mutex> lock(g_tp_quant_comm_mutex);

    if (g_tp_quant_comm_bufs.allocated && g_tp_quant_comm_bufs.capacity >= n_elements) {
        return;  // Existing buffers are sufficient
    }

    // Need to resize - free old and allocate new
    if (g_tp_quant_comm_bufs.allocated) {
        GGML_SYCL_DEBUG("SYCL TP: Resizing quant comm buffers from %zu to %zu elements\n",
                        g_tp_quant_comm_bufs.capacity, n_elements);
        g_tp_quant_comm_bufs = {};
    }

    ggml_sycl_tp_init_quant_comm_buffers_locked(n_elements);
}

ggml_sycl_tp_quant_comm_buffers * ggml_sycl_tp_get_quant_comm_buffers() {
    return g_tp_quant_comm_bufs.allocated ? &g_tp_quant_comm_bufs : nullptr;
}

void ggml_sycl_tp_free_quant_comm_buffers() {
    std::lock_guard<std::mutex> lock(g_tp_quant_comm_mutex);

    if (!g_tp_quant_comm_bufs.allocated) {
        return;
    }

    GGML_SYCL_DEBUG("SYCL TP: Freeing quant comm buffers\n");
    g_tp_quant_comm_bufs = {};
}

void ggml_sycl_tp_free() {
    // NOTE: Do NOT free resources that need to persist across backend lifetimes!
    // The "fitting params to device memory" step creates temporary backends that
    // get freed before model loading. Resources like CCL and quant comm buffers
    // must persist for actual inference.
    //
    // NOT freed here (persist across backends):
    // - CCL resources (cleanup via atexit in ggml_sycl_ccl_init_multiprocess)
    // - Quant comm buffers (pre-allocated for TP allreduce performance)

    // Free persistent FFN and attention buffers first (use their own mutexes)
    ggml_sycl_tp_free_ffn_buffers();
    ggml_sycl_tp_free_attn_buffers();
    ggml_sycl_tp_free_host_staging();
    // NOTE: Do NOT free quant comm buffers - they persist across backend lifetimes

    std::lock_guard<std::mutex> lock(g_tp_shared_reduce_mutex);
    if (g_tp_shared_reduce_buf != nullptr) {
        g_tp_shared_reduce_handle   = {};
        g_tp_shared_reduce_buf      = nullptr;
        g_tp_shared_reduce_buf_size = 0;
    }
    // Free persistent host buffers
    g_tp_host_buf0_handle = {};
    g_tp_host_buf1_handle = {};
    g_tp_host_buf0        = nullptr;
    g_tp_host_buf1        = nullptr;
    g_tp_host_buf_size    = 0;

    // NOTE: Do NOT reset g_sycl_tp_config here!
    // The TP configuration (enabled, world_size, devices) must persist across
    // backend creations/destructions. The "fitting params to device memory" step
    // creates temporary backends that get freed before model loading, and if we
    // reset the config here, model loading will see world_size=1 instead of the
    // correct value, causing weight sharding to fail.
    // The TP config is set once during initialization and should remain valid
    // for the entire process lifetime.
}

int ggml_sycl_tp_world_size() {
    // For graph building, return 1 in multi-process mode
    // (each process builds the full graph, just with different data)
    if (g_sycl_tp_config.is_multiprocess) {
        return 1;
    }
    return g_sycl_tp_config.enabled ? g_sycl_tp_config.world_size : 1;
}

int ggml_sycl_tp_world_size_internal() {
    // Returns true world_size even in multi-process mode
    return g_sycl_tp_config.enabled ? g_sycl_tp_config.world_size : 1;
}

float * ggml_sycl_tp_ensure_shared_reduce_buffer(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_tp_shared_reduce_mutex);

    if (g_tp_shared_reduce_buf_size >= bytes && g_tp_shared_reduce_buf != nullptr) {
        return g_tp_shared_reduce_buf;
    }

    // Free old buffer
    if (g_tp_shared_reduce_buf != nullptr) {
        g_tp_shared_reduce_handle = {};
        g_tp_shared_reduce_buf    = nullptr;
    }

    // The cross-device shared-buffer kernel path is currently disabled, so keep
    // this buffer under unified-cache-managed pinned host storage instead of
    // helper-owned shared USM.
    auto &                   q = dpct::get_in_order_queue();
    ggml_sycl::alloc_request req{};
    req.queue                               = &q;
    req.device                              = dpct::dev_mgr::instance().current_device_id();
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::TP_TMP;
    req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
    // A file-scope holder no backend context owns yet: the interim UNOWNED, which select_zone sends to WEIGHT, where it
    // landed before routing by role (docs/design/sycl-mmap-host-tier.md §4.4 site table).
    req.intent.cohort_id                    = "tp_shared_reduce";
    req.intent.lifetime                     = ggml_sycl::alloc_lifetime::UNOWNED;
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    ggml_sycl::alloc_handle shared_reduce_owner{};
    if (ggml_sycl::unified_alloc(req, &shared_reduce_owner) && shared_reduce_owner.ptr) {
        g_tp_shared_reduce_handle =
            ggml_sycl::detail::from_legacy_owned_alloc(std::move(shared_reduce_owner), GGML_LAYOUT_AOS);
        auto resolved          = g_tp_shared_reduce_handle.resolve(req.device);
        g_tp_shared_reduce_buf = resolved ? static_cast<float *>(resolved.ptr) : nullptr;
    } else {
        g_tp_shared_reduce_buf = nullptr;
    }
    g_tp_shared_reduce_buf_size = bytes;
    if (!g_tp_shared_reduce_buf) {
        g_tp_shared_reduce_handle   = {};
        g_tp_shared_reduce_buf_size = 0;
    }

    GGML_SYCL_DEBUG("SYCL TP: Allocated %zu bytes for shared reduce buffer\n", bytes);
    return g_tp_shared_reduce_buf;
}

void ggml_sycl_tp_get_host_reduce_buffers(size_t bytes, float ** buf0, float ** buf1) {
    std::lock_guard<std::mutex> lock(g_tp_shared_reduce_mutex);

    if (g_tp_host_buf_size >= bytes && g_tp_host_buf0 != nullptr && g_tp_host_buf1 != nullptr) {
        *buf0 = g_tp_host_buf0;
        *buf1 = g_tp_host_buf1;
        return;
    }

    // Free old buffers if they exist
    if (g_tp_host_buf0 != nullptr) {
        g_tp_host_buf0_handle = {};
        g_tp_host_buf0        = nullptr;
    }
    if (g_tp_host_buf1 != nullptr) {
        g_tp_host_buf1_handle = {};
        g_tp_host_buf1        = nullptr;
    }

    // Allocate new buffers (with some headroom to avoid frequent reallocs)
    size_t                   alloc_size = bytes + (bytes / 4);  // 25% headroom
    auto &                   q          = dpct::get_in_order_queue();
    ggml_sycl::alloc_request req{};
    req.queue                               = &q;
    req.device                              = dpct::dev_mgr::instance().current_device_id();
    req.size                                = alloc_size;
    req.intent.role                         = ggml_sycl::alloc_role::TP_TMP;
    req.intent.category                     = ggml_sycl::runtime_category::HOST_COMPUTE;
    // A file-scope holder no backend context owns yet: the interim UNOWNED, which select_zone sends to WEIGHT, where it
    // landed before routing by role (docs/design/sycl-mmap-host-tier.md §4.4 site table).
    req.intent.cohort_id                    = "tp_host_bufs";
    req.intent.lifetime                     = ggml_sycl::alloc_lifetime::UNOWNED;
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    ggml_sycl::alloc_handle alloc0{};
    if (ggml_sycl::unified_alloc(req, &alloc0) && alloc0.ptr) {
        g_tp_host_buf0_handle = ggml_sycl::detail::from_legacy_owned_alloc(std::move(alloc0), GGML_LAYOUT_AOS);
        auto resolved         = g_tp_host_buf0_handle.resolve(req.device);
        g_tp_host_buf0        = resolved ? static_cast<float *>(resolved.ptr) : nullptr;
    }
    ggml_sycl::alloc_handle alloc1{};
    if (ggml_sycl::unified_alloc(req, &alloc1) && alloc1.ptr) {
        g_tp_host_buf1_handle = ggml_sycl::detail::from_legacy_owned_alloc(std::move(alloc1), GGML_LAYOUT_AOS);
        auto resolved         = g_tp_host_buf1_handle.resolve(req.device);
        g_tp_host_buf1        = resolved ? static_cast<float *>(resolved.ptr) : nullptr;
    }
    g_tp_host_buf_size = alloc_size;

    if (g_tp_host_buf0 == nullptr || g_tp_host_buf1 == nullptr) {
        GGML_LOG_ERROR("SYCL TP: Failed to allocate %zu bytes for persistent host reduce buffers\n", alloc_size);
        g_tp_host_buf0_handle = {};
        g_tp_host_buf1_handle = {};
        g_tp_host_buf0        = nullptr;
        g_tp_host_buf1        = nullptr;
        g_tp_host_buf_size    = 0;
        *buf0                 = nullptr;
        *buf1                 = nullptr;
        return;
    }

    GGML_SYCL_DEBUG("SYCL TP: Allocated %zu bytes for persistent host reduce buffers\n", alloc_size);

    *buf0 = g_tp_host_buf0;
    *buf1 = g_tp_host_buf1;
}

int ggml_sycl_tp_get_rank(int device) {
    if (!g_sycl_tp_config.enabled) {
        return 0;
    }
    for (int i = 0; i < g_sycl_tp_config.world_size; i++) {
        if (g_sycl_tp_config.devices[i] == device) {
            return i;
        }
    }
    return 0;
}

bool ggml_sycl_tp_enabled() {
    return g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1;
}

void ggml_sycl_tp_get_slice(int64_t total_size, int rank, int world_size, int64_t * offset, int64_t * size) {
    int64_t slice_size = total_size / world_size;
    *offset            = rank * slice_size;
    *size              = (rank == world_size - 1) ? (total_size - *offset) : slice_size;
}

tp_layer_type ggml_sycl_tp_get_layer_type(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->extra == nullptr) {
        return tp_layer_type::TP_NONE;
    }

    auto * extra = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
    if (extra->tp_type_cached) {
        return extra->tp_type;
    }

    // Determine type by name pattern
    tp_layer_type tp_type = tp_layer_type::TP_NONE;
    if (tensor->name) {
        // Column-parallel: output dimension is sharded (Q, K, V, gate, up)
        if (strstr(tensor->name, "attn_q") || strstr(tensor->name, "attn_k") || strstr(tensor->name, "attn_v") ||
            strstr(tensor->name, "ffn_gate") || strstr(tensor->name, "ffn_up")) {
            tp_type = tp_layer_type::TP_COLUMN_PARALLEL;
        }
        // Row-parallel: input dimension is sharded (O, down)
        else if (strstr(tensor->name, "attn_output") || strstr(tensor->name, "ffn_down")) {
            tp_type = tp_layer_type::TP_ROW_PARALLEL;
        }
    }

    extra->tp_type        = tp_type;
    extra->tp_type_cached = true;
    return tp_type;
}

bool ggml_sycl_tp_needs_allreduce(const ggml_tensor * tensor) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return false;
    }

    tp_layer_type tp_type = ggml_sycl_tp_get_layer_type(tensor);
    return (tp_type == tp_layer_type::TP_ROW_PARALLEL);
}

void ggml_sycl_tp_get_sharded_dims(const ggml_tensor * tensor,
                                   int                 rank,
                                   int                 world_size,
                                   int64_t *           local_ne0,
                                   int64_t *           local_ne1,
                                   int64_t *           offset_ne0,
                                   int64_t *           offset_ne1) {
    tp_layer_type tp_type = ggml_sycl_tp_get_layer_type(tensor);

    *local_ne0  = tensor->ne[0];
    *local_ne1  = tensor->ne[1];
    *offset_ne0 = 0;
    *offset_ne1 = 0;

    if (tp_type == tp_layer_type::TP_COLUMN_PARALLEL) {
        *local_ne1  = tensor->ne[1] / world_size;
        *offset_ne1 = rank * (*local_ne1);
    } else if (tp_type == tp_layer_type::TP_ROW_PARALLEL) {
        *local_ne0  = tensor->ne[0] / world_size;
        *offset_ne0 = rank * (*local_ne0);
    }
}

bool ggml_sycl_tp_should_shard(const ggml_tensor * tensor) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return false;
    }

    tp_layer_type tp_type = ggml_sycl_tp_get_layer_type(tensor);
    return (tp_type == tp_layer_type::TP_COLUMN_PARALLEL || tp_type == tp_layer_type::TP_ROW_PARALLEL);
}

void ggml_sycl_tp_copy_weight_shard(void *              dst_device,
                                    const void *        src_host,
                                    const ggml_tensor * tensor,
                                    int                 rank,
                                    int                 world_size,
                                    queue_ptr           stream) {
    tp_layer_type tp_type = ggml_sycl_tp_get_layer_type(tensor);

    int64_t ne0 = tensor->ne[0];
    int64_t ne1 = tensor->ne[1];

    if (tp_type == tp_layer_type::TP_COLUMN_PARALLEL) {
        // Shard ne1 dimension — contiguous source region, single H2D copy
        int64_t shard_ne1  = ne1 / world_size;
        int64_t offset_ne1 = rank * shard_ne1;

        size_t row_size   = ggml_row_size(tensor->type, ne0);
        size_t shard_size = row_size * shard_ne1;

        const char * src = static_cast<const char *>(src_host) + offset_ne1 * row_size;
        ggml_sycl_common_mem_copy(*stream, dst_device, src, shard_size);
    } else if (tp_type == tp_layer_type::TP_ROW_PARALLEL) {
        // Shard ne0 dimension - more complex due to quantization blocks.
        // Submit all row copies to the in-order queue, then wait once at the end
        // instead of blocking the CPU on every single row copy.
        int64_t shard_ne0  = ne0 / world_size;
        int64_t offset_ne0 = rank * shard_ne0;

        size_t full_row_size  = ggml_row_size(tensor->type, ne0);
        size_t shard_row_size = ggml_row_size(tensor->type, shard_ne0);

        char *       dst = static_cast<char *>(dst_device);
        const char * src = static_cast<const char *>(src_host);

        for (int64_t row = 0; row < ne1; row++) {
            size_t src_offset = row * full_row_size + ggml_row_size(tensor->type, offset_ne0);
            (void) ggml_sycl_common_mem_copy_async(*stream, dst + row * shard_row_size, src + src_offset,
                                                   shard_row_size);
        }
        // Single wait after all row copies are submitted
        stream->wait_and_throw();
    } else {
        // Full copy for non-sharded tensors
        size_t size = ggml_nbytes(tensor);
        ggml_sycl_common_mem_copy(*stream, dst_device, src_host, size);
    }
}

size_t ggml_sycl_tp_get_shard_size(const ggml_tensor * tensor, int rank, int world_size) {
    tp_layer_type tp_type = ggml_sycl_tp_get_layer_type(tensor);

    int64_t ne0 = tensor->ne[0];
    int64_t ne1 = tensor->ne[1];
    int64_t ne2 = tensor->ne[2];
    int64_t ne3 = tensor->ne[3];

    if (tp_type == tp_layer_type::TP_COLUMN_PARALLEL) {
        ne1 = ne1 / world_size;
    } else if (tp_type == tp_layer_type::TP_ROW_PARALLEL) {
        ne0 = ne0 / world_size;
    }

    GGML_UNUSED(rank);
    return ggml_row_size(tensor->type, ne0) * ne1 * ne2 * ne3;
}

// ALL_REDUCE sum implementation
void ggml_sycl_all_reduce_sum(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (!g_sycl_tp_config.enabled || g_sycl_tp_config.world_size <= 1) {
        return;
    }

    // Multi-process mode: use CCL (ccl-comm.hpp provides stubs when CCL not available)
    if (g_sycl_tp_config.is_multiprocess && ggml_sycl_ccl_is_initialized()) {
        // The MUL_MAT result (partial sum) is in src[0], not dst
        // We need to allreduce src[0]->data and store result in dst->data
        ggml_tensor * src = dst->src[0];
        if (src == nullptr) {
            GGML_LOG_ERROR("SYCL CCL ALL_REDUCE: src[0] is null!\n");
            return;
        }

        float * src_data = static_cast<float *>(ggml_sycl_resolve_or_host_tensor_ptr(src, ctx.device));
        float * dst_data = static_cast<float *>(ggml_sycl_resolve_or_host_tensor_ptr(dst, ctx.device));
        if (!src_data || !dst_data) {
            GGML_LOG_ERROR("SYCL CCL ALL_REDUCE: failed to resolve src/dst pointers\n");
            return;
        }
        size_t count = ggml_nelements(dst);

        // CCL allreduce: src_data -> dst_data with sum
        // Use the two-buffer overload: (send_buf, recv_buf, count, device)
        ggml_sycl_ccl_allreduce_sum_f32(src_data, dst_data, count, ctx.device);
        return;
    }

    // Single-process multi-device mode with quantized AllReduce:
    // The FFN/attention callbacks did the AllReduce using quantized_allreduce()
    // and wrote the combined result to src (node_24). But we still need to copy
    // from src to dst (attn_out-0) so downstream ops get the data.
    // (The quantized path writes to the MUL_MAT dst, not the ALL_REDUCE_SUM dst)
    if (ggml_sycl_quant_allreduce_enabled()) {
        if (g_ggml_sycl_tp_debug) {
            fprintf(stderr, "ALL_REDUCE_SUM (quant): Still need to copy src->dst\n");
        }
        // Fall through to do the copy
    }

    // Single-process multi-device mode:
    // The MUL_MAT FALLBACK path already does ALL_REDUCE internally and writes
    // the result to dst->src[0] (the MUL_MAT output tensor).
    // We just need to COPY from src[0] to dst so downstream ops get the data.
    //
    // Graph structure:
    //   MUL_MAT -> dst->src[0] (e.g., "node_24")
    //   ALL_REDUCE_SUM -> dst (e.g., "attn_out-0")
    //   ADD reads from dst
    //
    // The FALLBACK wrote to dst->src[0], but ADD expects data in dst.

    ggml_tensor * src = dst->src[0];
    if (src == nullptr) {
        GGML_LOG_ERROR("SYCL TP ALL_REDUCE_SUM: src[0] is null!\n");
        return;
    }

    size_t dst_size    = ggml_nbytes(dst);
    int    main_device = ctx.device;

    // Get source data pointer (where MUL_MAT FALLBACK wrote the result)
    void * src_ptr = ggml_sycl_get_data_ptr(src, main_device);
    // Get destination data pointer (where downstream ops expect the data)
    void * dst_ptr = ggml_sycl_get_data_ptr(dst, main_device);

    if (g_ggml_sycl_tp_debug) {
        fprintf(stderr, "ALL_REDUCE_SUM: Copying from src=%s (%p) to dst=%s (%p), size=%zu\n",
                src->name ? src->name : "(null)", src_ptr, dst->name ? dst->name : "(null)", dst_ptr, dst_size);
    }

    // If src and dst point to same memory, nothing to do
    if (src_ptr == dst_ptr) {
        GGML_SYCL_DEBUG("ALL_REDUCE_SUM: src_ptr == dst_ptr, skipping copy\n");
        return;
    }

    // Copy from src to dst
    ggml_sycl_set_device(main_device);
    queue_ptr stream = &ggml_sycl_get_device(main_device).default_queue();
    ggml_sycl_common_mem_copy(*stream, dst_ptr, src_ptr, dst_size);

    if (g_ggml_sycl_tp_debug) {
        // Verify the copy
        float verify[4];
        ggml_sycl_common_mem_copy(*stream, verify, dst_ptr, std::min(dst_size, 4 * sizeof(float)));
        fprintf(stderr, "ALL_REDUCE_SUM: VERIFY dst[0..3]=[%.4f,%.4f,%.4f,%.4f]\n", verify[0], verify[1], verify[2],
                verify[3]);
    }

    GGML_UNUSED(ctx);
}

// ============================================================================
// Global PP Config and Function Implementations
// Pipeline Parallelism (vLLM-style layer split across devices)
// ============================================================================

// Global PP config definition
ggml_sycl_pp_config g_sycl_pp_config = {};

// Debug level for PP operations (set via GGML_SYCL_PP_DEBUG env var)
int g_ggml_sycl_pp_debug = 0;

// Static init flag
static bool g_pp_debug_initialized = false;

static void pp_init_debug() {
    if (!g_pp_debug_initialized) {
        const char * debug_env = std::getenv("GGML_SYCL_PP_DEBUG");
        if (debug_env) {
            g_ggml_sycl_pp_debug = std::atoi(debug_env);
        }
        g_pp_debug_initialized = true;
    }
}

#define PP_DEBUG(fmt, ...)                              \
    do {                                                \
        if (g_ggml_sycl_pp_debug >= 1)                  \
            GGML_LOG_DEBUG("[PP] " fmt, ##__VA_ARGS__); \
    } while (0)

#define PP_DEBUG_VERBOSE(fmt, ...)                        \
    do {                                                  \
        if (g_ggml_sycl_pp_debug >= 2)                    \
            GGML_LOG_DEBUG("[PP-V] " fmt, ##__VA_ARGS__); \
    } while (0)

void ggml_sycl_pp_init(const int * device_ids, int num_devices, int total_layers, const int * layers_per_stage) {
    pp_init_debug();

    if (num_devices < 1 || num_devices > GGML_SYCL_MAX_DEVICES) {
        GGML_LOG_ERROR("SYCL PP: Invalid number of devices: %d (max: %d)\n", num_devices, GGML_SYCL_MAX_DEVICES);
        return;
    }

    if (total_layers < 1 || total_layers > GGML_SYCL_PP_MAX_LAYERS) {
        GGML_LOG_ERROR("SYCL PP: Invalid number of layers: %d (max: %d)\n", total_layers, GGML_SYCL_PP_MAX_LAYERS);
        return;
    }

    // Clear any previous config
    ggml_sycl_pp_free();

    g_sycl_pp_config.enabled    = true;
    g_sycl_pp_config.num_stages = num_devices;

    // Copy device IDs
    for (int i = 0; i < num_devices; i++) {
        g_sycl_pp_config.devices[i] = device_ids[i];
    }

    // Calculate or copy layer distribution
    if (layers_per_stage != nullptr) {
        // Use provided distribution
        int total = 0;
        for (int i = 0; i < num_devices; i++) {
            g_sycl_pp_config.layers_per_stage[i] = layers_per_stage[i];
            total += layers_per_stage[i];
        }
        if (total != total_layers) {
            GGML_LOG_WARN("SYCL PP: layers_per_stage sum (%d) != total_layers (%d)\n", total, total_layers);
        }
    } else {
        // Distribute layers evenly
        int base_layers = total_layers / num_devices;
        int remainder   = total_layers % num_devices;

        for (int i = 0; i < num_devices; i++) {
            // Give extra layers to earlier stages (handles remainder)
            g_sycl_pp_config.layers_per_stage[i] = base_layers + (i < remainder ? 1 : 0);
        }
    }

    // Build layer-to-device lookup table
    int layer = 0;
    for (int stage = 0; stage < num_devices; stage++) {
        for (int l = 0; l < g_sycl_pp_config.layers_per_stage[stage]; l++) {
            if (layer < GGML_SYCL_PP_MAX_LAYERS) {
                g_sycl_pp_config.layer_to_device[layer] = g_sycl_pp_config.devices[stage];
                layer++;
            }
        }
    }

    // Log configuration
    PP_DEBUG("Initialized PP with %d stages, %d layers\n", num_devices, total_layers);
    for (int i = 0; i < num_devices; i++) {
        int start_layer, end_layer;
        ggml_sycl_pp_get_stage_layers(i, &start_layer, &end_layer);
        PP_DEBUG("  Stage %d: device %d, layers %d-%d (%d layers)\n", i, g_sycl_pp_config.devices[i], start_layer,
                 end_layer - 1, g_sycl_pp_config.layers_per_stage[i]);
    }
}

void ggml_sycl_pp_free() {
    // Free stage output buffers.
    for (int i = 0; i < GGML_SYCL_MAX_DEVICES; i++) {
        g_sycl_pp_config.stage_output_handle[i] = {};
        g_sycl_pp_config.stage_output_size[i]   = 0;
    }

    // Reset config
    g_sycl_pp_config = {};
}

int ggml_sycl_pp_get_device_for_layer(int layer) {
    if (!g_sycl_pp_config.enabled) {
        return 0;  // Default device when PP disabled
    }

    if (layer < 0 || layer >= GGML_SYCL_PP_MAX_LAYERS) {
        GGML_LOG_WARN("SYCL PP: layer %d out of range\n", layer);
        return 0;
    }

    return g_sycl_pp_config.layer_to_device[layer];
}

void * ggml_sycl_pp_ensure_stage_buffer(int stage, size_t size) {
    if (stage < 0 || stage >= g_sycl_pp_config.num_stages) {
        GGML_LOG_ERROR("SYCL PP: Invalid stage %d\n", stage);
        return nullptr;
    }

    auto resolve_stage_output = [&](int s) -> void * {
        auto resolved = g_sycl_pp_config.stage_output_handle[s].resolve(g_sycl_pp_config.devices[s]);
        return resolved.ptr;
    };

    // Check if existing buffer is large enough.
    if (g_sycl_pp_config.stage_output_handle[stage].valid() && g_sycl_pp_config.stage_output_size[stage] >= size) {
        return resolve_stage_output(stage);
    }

    // Allocate host-pinned staging for inter-stage transfer. Intel Arc systems
    // without proven P2P need an explicit host-bounce buffer owned by unified_alloc.
    auto &                   q      = dpct::get_in_order_queue();
    int                      dev_id = ggml_sycl_get_device_id_from_queue(q);
    ggml_sycl::alloc_request req{};
    req.queue                                      = &q;
    req.device                                     = dev_id;
    req.size                                       = size;
    req.intent.role                                = ggml_sycl::alloc_role::STAGING;
    req.intent.category                            = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                           = "sycl-pp-stage";
    req.intent.constraints.must_host_pinned        = true;
    req.intent.constraints.require_host_usm_base   = true;
    req.intent.constraints.forbid_host_zone_growth = true;
    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        GGML_LOG_ERROR("SYCL PP: Failed to allocate stage output buffer\n");
        return nullptr;
    }
    ggml_sycl::mem_handle replacement =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const auto resolved = replacement.resolve(dev_id);
    if (!resolved.ptr || resolved.on_device) {
        GGML_LOG_ERROR("SYCL PP: Failed to resolve host-pinned stage output buffer\n");
        return nullptr;
    }
    g_sycl_pp_config.stage_output_handle[stage] = std::move(replacement);
    g_sycl_pp_config.stage_output_size[stage]   = size;
    void * stage_output = resolved.ptr;

    PP_DEBUG("Allocated stage %d host-pinned staging buffer: %zu bytes\n", stage, size);

    return stage_output;
}

sycl::event ggml_sycl_pp_stage_transfer(int          src_device,
                                        int          dst_device,
                                        const void * src,
                                        size_t       size,
                                        queue_ptr    src_queue,
                                        queue_ptr    dst_queue) {
    if (!g_sycl_pp_config.enabled) {
        return sycl::event();
    }

    // Find the stage index for src_device
    int src_stage = ggml_sycl_pp_get_stage_for_layer(0);  // Will find by device
    for (int i = 0; i < g_sycl_pp_config.num_stages; i++) {
        if (g_sycl_pp_config.devices[i] == src_device) {
            src_stage = i;
            break;
        }
    }

    // Ensure we have a stage buffer
    void * stage_buf = ggml_sycl_pp_ensure_stage_buffer(src_stage, size);
    if (stage_buf == nullptr) {
        GGML_LOG_ERROR("SYCL PP: Failed to allocate stage buffer\n");
        return sycl::event();
    }

    // Copy from source device to shared staging buffer through smart handles.
    sycl::event copy_event = ggml_sycl_common_mem_copy_async(*src_queue, stage_buf, src, size);

    // Record the completion event
    g_sycl_pp_config.stage_complete[src_stage] = copy_event;
    g_sycl_pp_config.total_stage_transfers++;

    PP_DEBUG_VERBOSE("Stage transfer: device %d -> staging (%zu bytes)\n", src_device, size);

    GGML_UNUSED(dst_device);
    GGML_UNUSED(dst_queue);
    return copy_event;
}

bool ggml_sycl_pp_enabled() {
    return g_sycl_pp_config.enabled && g_sycl_pp_config.num_stages > 1;
}

int ggml_sycl_pp_num_stages() {
    return g_sycl_pp_config.enabled ? g_sycl_pp_config.num_stages : 1;
}

void ggml_sycl_pp_get_stage_layers(int stage, int * start_layer, int * end_layer) {
    if (!g_sycl_pp_config.enabled || stage < 0 || stage >= g_sycl_pp_config.num_stages) {
        *start_layer = 0;
        *end_layer   = 0;
        return;
    }

    // Calculate start layer by summing previous stages
    int start = 0;
    for (int i = 0; i < stage; i++) {
        start += g_sycl_pp_config.layers_per_stage[i];
    }

    *start_layer = start;
    *end_layer   = start + g_sycl_pp_config.layers_per_stage[stage];
}

int ggml_sycl_pp_get_stage_for_layer(int layer) {
    if (!g_sycl_pp_config.enabled) {
        return 0;
    }

    int target_device = g_sycl_pp_config.layer_to_device[layer];

    for (int i = 0; i < g_sycl_pp_config.num_stages; i++) {
        if (g_sycl_pp_config.devices[i] == target_device) {
            return i;
        }
    }

    return 0;
}

void ggml_sycl_pp_set_chunked_prefill(int32_t chunk_size, bool enabled) {
    g_sycl_pp_config.chunk_size              = chunk_size;
    g_sycl_pp_config.chunked_prefill_enabled = enabled;

    PP_DEBUG("Chunked prefill: %s (chunk_size=%d)\n", enabled ? "enabled" : "disabled", chunk_size);
}

// Get the staging buffer for reading (after transfer is complete)
void * ggml_sycl_pp_get_stage_buffer(int stage) {
    if (stage < 0 || stage >= g_sycl_pp_config.num_stages) {
        return nullptr;
    }
    auto resolved = g_sycl_pp_config.stage_output_handle[stage].resolve(g_sycl_pp_config.devices[stage]);
    return resolved.ptr;
}

// Get statistics for debugging/profiling
void ggml_sycl_pp_get_stats(int64_t * transfers, int64_t * syncs) {
    if (transfers) {
        *transfers = g_sycl_pp_config.total_stage_transfers;
    }
    if (syncs) {
        *syncs = g_sycl_pp_config.total_sync_waits;
    }
}

void ggml_sycl_pp_reset_stats() {
    g_sycl_pp_config.total_stage_transfers = 0;
    g_sycl_pp_config.total_sync_waits      = 0;
}

// GGML_SYCL_CHAIN_SAME_QUEUE_SKIP, read once (llama.cpp-wfsl): unset or non-zero lets an op skip the source ready
// events its own in-order stream produced (the per-op source chain and ggml_sycl_chain_ready_event_if_needed's callers
// that pass their queue's identity), 0 queries every one as before.
bool ggml_sycl_chain_same_queue_skip_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_CHAIN_SAME_QUEUE_SKIP");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// One census per thread (llama.cpp-wfsl): a query is counted where it was asked, and only the submitting thread
// prints and resets its own.
ggml_sycl_ready_query_census & ggml_sycl_ready_query_census_this_thread() {
    static thread_local ggml_sycl_ready_query_census census;
    return census;
}

// --- Scratchpad decline seam (llama.cpp-23mk S3-3) ---
namespace {
const char * const g_scratchpad_site_names[GGML_SYCL_SCRATCHPAD_SITE_COUNT] = {
    "dnnl_softmax",    "dnnl_eltwise",         "dnnl_binary_row",      "dnnl_gemm", "dnnl_woq_q8_0", "dnnl_woq_q4_0",
    "dnnl_gemm_batch", "dnnl_woq_mxfp4_batch", "dnnl_woq_nvfp4_batch",
};

#if defined(GGML_SYCL_PRIVATE_TESTING)
struct scratchpad_site_state {
    std::atomic<int32_t>  after_n{ 0 };  // 0 = disarmed: decline on the call that makes calls == after_n
    std::atomic<uint64_t> calls{ 0 };
    std::atomic<uint64_t> declined{ 0 };
    std::atomic<uint64_t> engaged{ 0 };
};
scratchpad_site_state g_scratchpad_sites[GGML_SYCL_SCRATCHPAD_SITE_COUNT];

scratchpad_site_state * scratchpad_site_find(const char * site) {
    for (int i = 0; site && i < GGML_SYCL_SCRATCHPAD_SITE_COUNT; ++i) {
        if (strcmp(site, g_scratchpad_site_names[i]) == 0) {
            return &g_scratchpad_sites[i];
        }
    }
    return nullptr;
}
#endif
}  // namespace

void ggml_sycl_dnnl_note_engaged(ggml_sycl_scratchpad_site site) {
#if defined(GGML_SYCL_PRIVATE_TESTING)
    g_scratchpad_sites[site].engaged.fetch_add(1, std::memory_order_relaxed);
#endif
    if (g_ggml_sycl_debug_forced_off.load(std::memory_order_relaxed) || !g_ggml_sycl_debug) {
        return;
    }
    static std::atomic<unsigned> reported{ 0 };
    const unsigned               bit = 1u << site;
    if (reported.fetch_or(bit, std::memory_order_relaxed) & bit) {
        return;
    }
    GGML_LOG_WARN("[ONEDNN][%s] wrapper engaged: the oneDNN primitive was submitted (first call in this process)\n",
                  g_scratchpad_site_names[site]);
}

#if defined(GGML_SYCL_PRIVATE_TESTING)
bool ggml_sycl_scratchpad_site_hook(ggml_sycl_scratchpad_site site) {
    scratchpad_site_state & s = g_scratchpad_sites[site];
    const uint64_t          n = s.calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const int32_t           a = s.after_n.load(std::memory_order_relaxed);
    if (a > 0 && n == (uint64_t) a) {
        s.declined.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

GGML_BACKEND_API bool ggml_sycl_test_inject_scratchpad_decline(const char * site, int32_t after_n) {
    scratchpad_site_state * s = scratchpad_site_find(site);
    if (!s || after_n < 0) {
        return false;
    }
    s->calls.store(0, std::memory_order_relaxed);
    s->after_n.store(after_n, std::memory_order_relaxed);
    return true;
}

GGML_BACKEND_API void ggml_sycl_test_scratchpad_sites_reset(void) {
    for (scratchpad_site_state & s : g_scratchpad_sites) {
        s.after_n.store(0, std::memory_order_relaxed);
        s.calls.store(0, std::memory_order_relaxed);
        s.declined.store(0, std::memory_order_relaxed);
        s.engaged.store(0, std::memory_order_relaxed);
    }
}

GGML_BACKEND_API bool ggml_sycl_test_scratchpad_site_counts(const char * site, uint64_t * calls, uint64_t * declined,
                                                            uint64_t * engaged) {
    scratchpad_site_state * s = scratchpad_site_find(site);
    if (!s) {
        return false;
    }
    *calls    = s->calls.load(std::memory_order_relaxed);
    *declined = s->declined.load(std::memory_order_relaxed);
    *engaged  = s->engaged.load(std::memory_order_relaxed);
    return true;
}
#endif

// ---------------------------------------------------------------------------
// Asynchronous SYCL failure latch (async-failure.hpp)
// ---------------------------------------------------------------------------
namespace {
constexpr int    k_async_failure_slots       = GGML_SYCL_MAX_DEVICES + 1;
constexpr size_t k_async_failure_message_len = 256;

struct async_failure_slot {
    std::atomic<uint64_t> count{ 0 };
    std::atomic<int>      message_state{ 0 };  // 0 empty, 1 being written, 2 readable
    char                  message[k_async_failure_message_len] = {};
};

// Namespace scope, constant-initialized and trivially destructible: a queue drained during static destruction can still
// deliver an error here.
async_failure_slot g_async_failure[k_async_failure_slots];

int async_failure_clamp(int slot) noexcept {
    return slot >= 0 && slot < GGML_SYCL_MAX_DEVICES ? slot : GGML_SYCL_ASYNC_FAILURE_SLOT_SHARED;
}
}  // namespace

void ggml_sycl_async_failure_record(int slot, const char * what) noexcept {
    async_failure_slot & s        = g_async_failure[async_failure_clamp(slot)];
    int                  expected = 0;
    if (s.message_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        const char * text = what ? what : "(no message)";
        size_t       n    = 0;
        for (; n + 1 < k_async_failure_message_len && text[n] != '\0'; ++n) {
            s.message[n] = text[n];
        }
        s.message[n] = '\0';
        s.message_state.store(2, std::memory_order_release);
    }
    s.count.fetch_add(1, std::memory_order_acq_rel);
}

uint64_t ggml_sycl_async_failure_count(int slot) noexcept {
    return g_async_failure[async_failure_clamp(slot)].count.load(std::memory_order_acquire);
}

const char * ggml_sycl_async_failure_first_message(int slot) noexcept {
    const async_failure_slot & s = g_async_failure[async_failure_clamp(slot)];
    return s.message_state.load(std::memory_order_acquire) == 2 ? s.message : nullptr;
}

ggml_sycl_async_failure_cursor ggml_sycl_async_failure_snapshot(int device) noexcept {
    return { device, ggml_sycl_async_failure_count(device),
             ggml_sycl_async_failure_count(GGML_SYCL_ASYNC_FAILURE_SLOT_SHARED) };
}

bool ggml_sycl_async_failure_since(const ggml_sycl_async_failure_cursor & cursor) noexcept {
    return ggml_sycl_async_failure_count(cursor.device) != cursor.device_count ||
           ggml_sycl_async_failure_count(GGML_SYCL_ASYNC_FAILURE_SLOT_SHARED) != cursor.shared_count;
}

sycl::async_handler ggml_sycl_async_handler(int slot) {
    const int bound = async_failure_clamp(slot);
    // Record only. Rethrowing would surface the error from whichever wait_and_throw delivers it, including ones in
    // noexcept code and in host tasks; the graph boundaries read the latch instead.
    return [bound](sycl::exception_list errors) noexcept {
        for (const std::exception_ptr & error : errors) {
            try {
                std::rethrow_exception(error);
            } catch (const std::exception & e) {
                ggml_sycl_async_failure_record(bound, e.what());
            } catch (...) {
                ggml_sycl_async_failure_record(bound, "non-standard exception");
            }
        }
    };
}

sycl::context ggml_sycl_make_context(const sycl::device & dev, int slot) {
    return sycl::context(dev, ggml_sycl_async_handler(slot));
}

sycl::queue ggml_sycl_make_queue(const sycl::context &       ctx,
                                 const sycl::device &        dev,
                                 int                         slot,
                                 const sycl::property_list & props) {
    return sycl::queue(ctx, dev, ggml_sycl_async_handler(slot), props);
}

sycl::queue ggml_sycl_make_queue(const sycl::device & dev, int slot, const sycl::property_list & props) {
    return sycl::queue(dev, ggml_sycl_async_handler(slot), props);
}

ggml_sycl_queue_profiling_decision ggml_sycl_queue_profiling_decide(const char * knob_value,
                                                                    const char * requested_diagnostic) {
    const bool requested = requested_diagnostic != nullptr;
    if (knob_value != nullptr) {
        if (std::strcmp(knob_value, "1") == 0) {
            return { true, ggml_sycl_queue_profiling_reason::KNOB_ON };
        }
        if (std::strcmp(knob_value, "0") == 0) {
            return { false, ggml_sycl_queue_profiling_reason::KNOB_OFF };
        }
        return { requested, requested ? ggml_sycl_queue_profiling_reason::BAD_VALUE_DIAGNOSTIC :
                                        ggml_sycl_queue_profiling_reason::BAD_VALUE_OFF };
    }
    return { requested,
             requested ? ggml_sycl_queue_profiling_reason::DIAGNOSTIC : ggml_sycl_queue_profiling_reason::DEFAULT_OFF };
}

// Whether the diagnostic `name` asks for itself, by the diagnostic's own parse of its own variable. The helpers are
// the ones the diagnostics call (queue-profiling.hpp). A name without a branch here counts as requested when its
// variable is set, non-empty and not exactly "0": the resolver errs towards on, never towards a diagnostic that is
// enabled while the queues carry no profiling.
static bool ggml_sycl_queue_profiling_diagnostic_requested(const char * name,
                                                           const char * (*getenv_fn)(const char *) ) {
    const char * value = getenv_fn(name);
    if (std::strcmp(name, "GGML_SYCL_KERNEL_PROFILE") == 0) {
        return ggml_sycl_profile_env_flag(value, false);
    }
    if (std::strcmp(name, "GGML_SYCL_MXFP4_TG_PROFILE") == 0 || std::strcmp(name, "GGML_SYCL_MXFP4_PP_PROFILE") == 0) {
        return ggml_sycl_profile_env_nonzero(value);
    }
    if (std::strcmp(name, "GGML_SYCL_ATTN_SYNC_PROFILE") == 0) {
        return ggml_sycl_profile_env_set(value);
    }
    if (std::strcmp(name, "GGML_SYCL_MOE_IDS_COPY_TRACE") == 0) {
        return value && std::atoi(value) >= 4;  // levels 1-3 are host-only (moe_hostpath_trace_level)
    }
    if (std::strcmp(name, "GGML_SYCL_MOE_EXEC_TRACE") == 0) {
        // Only level 2 times the ring windows from device events (moe_stream_phase); level 1 prints host lines.
        return ggml_sycl::moe_exec_config_parse(getenv_fn).trace >= 2;
    }
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

const char * ggml_sycl_queue_profiling_requested_diagnostic(const char * (*getenv_fn)(const char * name)) {
    for (size_t i = 0; i < ggml_sycl_queue_profiling_diagnostic_count; ++i) {
        const char * name = ggml_sycl_queue_profiling_diagnostics[i];
        if (ggml_sycl_queue_profiling_diagnostic_requested(name, getenv_fn)) {
            return name;
        }
    }
    return nullptr;
}

static const char * ggml_sycl_queue_profiling_process_getenv(const char * name) {
    return std::getenv(name);
}

// The one resolution of the knob. A function-local static runs once per process, on the first query, which is usually
// the first queue the backend builds but can be a reader's guard before any queue exists: the knob and the diagnostics'
// variables are read here and nowhere else, and the WARN lines that describe the answer print here, so each prints at
// most once.
static const ggml_sycl_queue_profiling_decision & ggml_sycl_queue_profiling_state() {
    static const ggml_sycl_queue_profiling_decision state = [] {
        const char * knob = std::getenv("GGML_SYCL_QUEUE_PROFILING");
        const char * requested =
            ggml_sycl_queue_profiling_requested_diagnostic(ggml_sycl_queue_profiling_process_getenv);
        const ggml_sycl_queue_profiling_decision decision = ggml_sycl_queue_profiling_decide(knob, requested);
        if (decision.reason == ggml_sycl_queue_profiling_reason::BAD_VALUE_OFF ||
            decision.reason == ggml_sycl_queue_profiling_reason::BAD_VALUE_DIAGNOSTIC) {
            GGML_LOG_WARN("[SYCL] GGML_SYCL_QUEUE_PROFILING=%s is neither 0 nor 1; treating it as unset.\n", knob);
        }
        if (decision.reason == ggml_sycl_queue_profiling_reason::DIAGNOSTIC ||
            decision.reason == ggml_sycl_queue_profiling_reason::BAD_VALUE_DIAGNOSTIC) {
            GGML_LOG_WARN(
                "[SYCL] %s is set, so the backend's queues carry event profiling and every command reads a device "
                "timestamp: this run is slower than an unprofiled one "
                "(unprofiled decode was up to 26 %% faster, measured on GPT-OSS 20B) and its figures "
                "include that cost. GGML_SYCL_QUEUE_PROFILING=0 refuses profiling.\n",
                requested);
        }
        return decision;
    }();
    return state;
}

bool ggml_sycl_queue_profiling_enabled() {
    return ggml_sycl_queue_profiling_state().enabled;
}

ggml_sycl_queue_profiling_reason ggml_sycl_queue_profiling_resolved_reason() {
    return ggml_sycl_queue_profiling_state().reason;
}

void ggml_sycl_queue_profiling_warn_unavailable(const char * diagnostic) {
    static std::mutex                      warned_mutex;
    static std::unordered_set<std::string> warned;
    const std::string                      name = diagnostic != nullptr ? diagnostic : "a profiling diagnostic";
    {
        std::lock_guard<std::mutex> lock(warned_mutex);
        if (!warned.insert(name).second) {
            return;
        }
    }
    if (ggml_sycl_queue_profiling_resolved_reason() == ggml_sycl_queue_profiling_reason::KNOB_OFF) {
        GGML_LOG_WARN(
            "[SYCL] %s reads event profiling and the backend's queues do not carry it: GGML_SYCL_QUEUE_PROFILING=0. "
            "It reports no figure. Set GGML_SYCL_QUEUE_PROFILING=1 to read it.\n",
            name.c_str());
        return;
    }
    // Not the knob: the one resolution did not see this diagnostic. Its variable was set after the process started, or
    // it was enabled without its variable (a test hook, or a trace level the variable does not name).
    GGML_LOG_WARN(
        "[SYCL] %s reads event profiling and the backend's queues do not carry it. "
        "The knob resolved off before %s asked for profiling "
        "(set after the process started, or enabled without its variable). "
        "It reports no figure. Set %s before the process starts, or set GGML_SYCL_QUEUE_PROFILING=1.\n",
        name.c_str(), name.c_str(), name.c_str());
}

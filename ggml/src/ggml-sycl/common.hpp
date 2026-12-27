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

#ifndef GGML_SYCL_COMMON_HPP
#define GGML_SYCL_COMMON_HPP

#include "alloc-registry.hpp"
#include "async-failure.hpp"
#include "cpu-dispatch-buffers.hpp"
#include "device-slots.hpp"
#include "dpct/helper.hpp"
#include "fallback-error.hpp"
#include "ggml-sycl.h"
#include "graph-prestage-decline-memo.hpp"
#include "graph-prologue-memo.hpp"
#include "graph-safe-memcpy-width.hpp"
#include "graph-segment-cache.hpp"
#include "graph-unrecordable-error.hpp"
#include "kv-offload.hpp"
#include "layer-streaming.hpp"
#include "mem-handle.hpp"
#include "mem-ops.hpp"
#include "moe-decode-hostpath.hpp"
#include "moe-graph-preload-stamp.hpp"
#include "moe-graph-retention.hpp"
#include "moe-host-scatter.hpp"
#include "moe-layer-plan.hpp"
#include "moe-route-table.hpp"
#include "moe-storage-change-log.hpp"
#include "orchestrator.hpp"
#include "presets.hpp"
#include "q4-int4-plan.hpp"
#include "q8-dense-layout-rule.hpp"
#include "queue-profiling.hpp"
#include "qwen4-decode-gdn.hpp"
#include "soa-reorder-types.hpp"
#include "sycl-kernel-profiler.hpp"
#include "sycl_hw.hpp"
#include "tensor-types.hpp"
#include "unified-cache.hpp"
#include "unified-types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <sycl/sycl.hpp>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_backend_sycl_context;
bool ggml_sycl_retire_moe_graph_epoch(ggml_backend_sycl_context * ctx) noexcept;
// Drains the queue, then destroys every per-split segment slot (llama.cpp-7pm2); the drain also covers the
// one-slot segment and MoE dispatch graphs invalidate_moe_segments destroys next. False when the drain failed:
// the slots are kept, since their graphs may still be running, and the caller keeps its graphs too.
bool ggml_sycl_retire_moe_segment_slots(ggml_backend_sycl_context * ctx) noexcept;

namespace ggml_sycl {
class L2PrefetchManager;  // Forward declaration for l2-prefetch.hpp
class UnifiedKernel;      // Forward declaration for unified-kernel.hpp

// Custom deleters - defined in ggml-sycl.cpp where types are complete
struct L2PrefetchManagerDeleter {
    void operator()(L2PrefetchManager * ptr) const;
};

struct UnifiedKernelDeleter {
    void operator()(UnifiedKernel * ptr) const;
};

struct SdpaCacheDeleter {
    void operator()(void * ptr) const;
};

class moe_stream_phase;  // moe-stream-plan.hpp: the prompt's layer-ahead expert stream (llama.cpp-xod7)
struct moe_gate_probe;   // ggml-sycl.cpp: trace-only observer, never passed to pool workers

// Defined in moe-stream-plan.cpp, where the type is complete.
struct moe_stream_phase_deleter {
    void operator()(moe_stream_phase * ptr) const;
};
}  // namespace ggml_sycl

struct ggml_sycl_fa_graph_snapshot {
    const void * q_ptr                  = nullptr;
    const void * k_ptr                  = nullptr;
    const void * v_ptr                  = nullptr;
    const void * mask_ptr               = nullptr;
    const void * sinks_ptr              = nullptr;
    const void * dst_ptr                = nullptr;
    const void * block_table            = nullptr;
    const void * seq_lens               = nullptr;
    int64_t      q_ne[GGML_MAX_DIMS]    = { 0 };
    int64_t      k_ne[GGML_MAX_DIMS]    = { 0 };
    int64_t      mask_ne[GGML_MAX_DIMS] = { 0 };
    int32_t      use_paged_layout       = 0;
    int32_t      use_paged_attn         = 0;
    int32_t      block_size             = 0;
    int32_t      max_blocks_per_seq     = 0;
};

// ggml_sycl_fallback_error lives in fallback-error.hpp, SYCL-free, so the fail-closed helper can throw it.

bool ggml_sycl_cpu_fallback_graph(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const char * reason);

// llama.cpp-o3h1: identifies the narrow class of SYCL/UR error codes that
// mean "driver-internal kernel-submission resource exhaustion" -- the
// trigger for ggml_sycl_compute_forward's CPU-fallback recovery path
// (ggml-sycl.cpp): recompute the failing op via ggml_sycl_cpu_fallback_graph()
// instead of aborting the process. Deliberately narrow (these two codes
// only) so a genuine correctness or driver bug elsewhere is never silently
// treated as "handled". Kept as its own pure, header-testable function --
// not inlined at the catch site -- so the exact code set is unit-tested
// without needing a live sycl::exception to construct.
inline bool ggml_sycl_is_resource_exhaustion_error_code(int code) {
    return code == 39 /* UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY */ || code == 40 /* UR_RESULT_ERROR_OUT_OF_RESOURCES */;
}

// llama.cpp-o3h1 commit 4: ggml_sycl_is_resource_exhaustion_error_code()
// above was validated only against synthetic ints
// (tests/test-sycl-layout-choice.cpp) -- never against what code().value()
// actually returns for a REAL Level Zero backend exception. Commit 3's
// hardware exercise (ticket log b50-catch-exercise-756be1d6f.log:1470)
// found the predicate never matched a genuine driver resource-exhaustion
// exception: DPC++ maps Level Zero backend errors through sycl::errc, not
// the raw UR result code, so code().value() does not reliably carry 39/40.
// The one place the real discriminator does survive intact is as TEXT
// inside what(), in the plugin's own message format, e.g.:
//   "level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)"
// This is the second, independently-reliable axis -- a narrow, exact
// literal set (same narrowness discipline as the numeric predicate above,
// so an unrelated exception message is never misclassified as
// recoverable), matching either the UR result name or the plugin's
// numeric "error: NN" text form.
//
// The numeric needles are ANCHORED with a trailing " (" -- a bare
// "error: 39"/"error: 40" substring also matches "error: 390",
// "error: 400", "error: 403", ... (any longer error number sharing that
// two-digit prefix), which would silently misclassify an unrelated error
// as recoverable and CPU-fallback a genuine bug behind "graceful"
// recovery. The real L0 plugin message always parenthesizes the UR result
// name immediately after the number (see the captured line above), so
// requiring " (" right after the digits is a safe, exact anchor, not a
// guess -- it is the actual format, not a narrower approximation of it.
inline bool ggml_sycl_is_resource_exhaustion_message(const char * what_message) {
    if (!what_message) {
        return false;
    }
    static const char * const needles[] = {
        "UR_RESULT_ERROR_OUT_OF_RESOURCES",
        "UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        "error: 39 (",
        "error: 40 (",
    };
    for (const char * needle : needles) {
        if (std::strstr(what_message, needle) != nullptr) {
            return true;
        }
    }
    return false;
}

// Single entry point combining BOTH axes -- the numeric code().value()
// check (kept in case some path or driver version DOES surface a real UR
// value there) and the what()-substring check (the one observed to
// actually fire on real Level Zero backend exceptions). This is a union,
// not an intersection: either axis matching is sufficient, so neither
// becomes a silent regression if the other axis's assumption changes
// again in some future driver.
inline bool ggml_sycl_is_resource_exhaustion_exception(const sycl::exception & e) {
    return ggml_sycl_is_resource_exhaustion_error_code(e.code().value()) ||
           ggml_sycl_is_resource_exhaustion_message(e.what());
}

// llama.cpp-o3h1 commit 6 (spec review F2, c-53u5): the shared clean-failure
// ladder for a driver-internal kernel-submission resource-exhaustion
// exception -- graph-recording rethrow, the predicate above, CPU fallback
// via ggml_sycl_cpu_fallback_graph(), clean failure via
// ggml_sycl_fallback_error. Defined (not `static`, so every dispatch-path
// translation unit can link against the ONE implementation -- no per-TU
// copy) in ggml-sycl.cpp, right after ggml_sycl_cpu_fallback_graph(). The
// commit-3 census only reached catch sites inside ggml-sycl.cpp itself;
// the spec review found this same defect class in mmq.cpp (17 sites) and
// cpy.cpp (1 site), both of which are separate translation units and could
// not see a `static` helper -- hence the external linkage. See the
// definition's own comment in ggml-sycl.cpp for the full design rationale.
// Two overloads for the same reason as before: sycl::exception is-a
// std::exception, so a broad `catch (const std::exception &)` boundary
// must route through this too, not just a sycl::exception-typed one.
bool ggml_sycl_try_dispatch_resource_exhaustion_fallback(ggml_backend_sycl_context & ctx,
                                                         ggml_tensor *               dst,
                                                         const sycl::exception &     e);
bool ggml_sycl_try_dispatch_resource_exhaustion_fallback(ggml_backend_sycl_context & ctx,
                                                         ggml_tensor *               dst,
                                                         const std::exception &      e);

// llama.cpp-o3h1 final fix cycle (spec re-review, F2 residual, c-53u5):
// third entry point for call sites where the original exception was
// already fully consumed by an inner catch before this seam is reached
// (unified_cache::stream_dma()'s MMQ DMA-streaming path, mmq.cpp -- see
// its call site and the definition's own comment in ggml-sycl.cpp for the
// full rationale, including why graph-recording handling differs here).
// Classifies from a captured message string via
// ggml_sycl_is_resource_exhaustion_message() instead of a live exception
// object.
bool ggml_sycl_try_dispatch_resource_exhaustion_fallback_from_message(ggml_backend_sycl_context & ctx,
                                                                      ggml_tensor *               dst,
                                                                      const char *                what_message);

struct ggml_sycl_device_info;
const ggml_sycl_device_info & ggml_sycl_info();

#if GGML_SYCL_DNNL
#    include "dnnl.hpp"
#    include "dnnl_sycl.hpp"
// Graph API + its SYCL interop -- needed here (not only in fattn-onednn.hpp)
// because make_engine() below builds the engine with a dnnl::graph::allocator
// so the SDPA compiled partition's per-execute scratch comes from the unified
// cache instead of the SYCL runtime (llama.cpp-gwno). Both headers guard
// their own re-inclusion, so fattn-onednn.hpp including them again is fine.
#    include "oneapi/dnnl/dnnl_graph.hpp"
#    include "oneapi/dnnl/dnnl_graph_sycl.hpp"
#endif

// Helper macro for deprecated get_pointer() -> get_multi_ptr() migration
// SYCL 2020 deprecates local_accessor::get_pointer() in favor of get_multi_ptr()
#define SYCL_LOCAL_ACC_PTR(acc) ((acc).template get_multi_ptr<sycl::access::decorated::no>().get())

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
/* suppress warning spam */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnested-anon-types"
#include "ggml-common.h"
#pragma clang diagnostic pop
#include "ggml-impl.h"

// MoE token mapping is two int32s (original_idx + expert_idx).
// Keep the size here to avoid a common.hpp <-> moe-sort.hpp include cycle.
constexpr size_t kMoETokenMappingBytes = sizeof(int32_t) * 2;

// Get shared-context queue for TP mode (returns nullptr if not in TP mode)
sycl::queue * ggml_sycl_get_tp_queue(int device);

// Get platform default context for TP mode (returns nullptr if not in TP mode)
sycl::context * ggml_sycl_get_tp_context();

// Upstream's XMX dequant-GEMM (fused-gemm.cpp, fused-gemm-esimd.cpp; upstream 847f447c3, 418fe97b5, 18c5a95e2). In this
// fork only the device-built MUL_MAT_ID schedule reaches it (GGML_SYCL_MMID_SCHED, default 0). The names, values and
// defaults are upstream's; the globals are defined in mmid-sched.cpp.
extern int g_ggml_sycl_enable_esimd;
extern int g_ggml_sycl_mmid_esimd;

// Which quantized weight formats may take the XMX dequant-GEMM paths. A bitmask rather than one
// flag per path, so a format can be enabled or measured on its own and adding a format is one bit.
enum ggml_sycl_xmx_gather_type {
    GGML_SYCL_XMX_GATHER_IQ4_NL   = 1 << 0,
    GGML_SYCL_XMX_GATHER_IQ3_S    = 1 << 1,
    GGML_SYCL_XMX_GATHER_IQ4_XS   = 1 << 2,
    GGML_SYCL_XMX_GATHER_IQ3_XXS  = 1 << 3,
    GGML_SYCL_XMX_GATHER_IQ2_XXS  = 1 << 4,
    GGML_SYCL_XMX_GATHER_IQ2_XS   = 1 << 5,
    GGML_SYCL_XMX_GATHER_IQ2_S    = 1 << 6,
    GGML_SYCL_XMX_GATHER_IQ1_S    = 1 << 7,
    GGML_SYCL_XMX_GATHER_IQ1_M    = 1 << 8,
    GGML_SYCL_XMX_GATHER_Q8_0     = 1 << 9,
    GGML_SYCL_XMX_GATHER_Q4_K     = 1 << 10,
    GGML_SYCL_XMX_GATHER_Q5_K     = 1 << 11,
    GGML_SYCL_XMX_GATHER_Q6_K     = 1 << 12,
    GGML_SYCL_XMX_GATHER_Q2_K     = 1 << 13,
    GGML_SYCL_XMX_GATHER_Q3_K     = 1 << 14,
};
static constexpr int GGML_SYCL_XMX_GATHER_TYPES_DEFAULT = ~0;
extern int g_ggml_sycl_xmx_gather_types;

enum ggml_sycl_mmid_sched_bit {
    GGML_SYCL_MMID_SCHED_DEVICE    = 1 << 0,
    GGML_SYCL_MMID_SCHED_UNBOUNDED = 1 << 1,
};
extern int g_ggml_sycl_mmid_sched;
// Which joint_matrix combinations the XMX dequant-GEMM paths may use, one bit each (see fused-gemm.cpp).
// GGML_SYCL_DYNAMIC_PRECISION picks the operand type, this mask the combinations of that type.
static constexpr int GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT = 0xff;
extern int g_ggml_sycl_xmx_gather_shapes;

// GGML_SYCL_XMX_EMULATED_HW: architectures whose XMX combinations a GGML_SYCL_XMX_EMULATION build offers next to
// the device's own, one bit each; GGML_SYCL_XMX_GATHER_SHAPES then chooses among all of them
enum {
    GGML_SYCL_XMX_EMULATED_HW_XEHPG = 1 << 0,  // Arc A-series, ARL-H: the sub-group 8 combinations
    GGML_SYCL_XMX_EMULATED_HW_XE2   = 1 << 1,  // Xe2, Xe3, Xe-HPC: the sub-group 16 combinations
};
extern int g_ggml_sycl_xmx_emulated_hw;

// Operand type of the XMX dequant-GEMM paths (upstream's GGML_SYCL_DYNAMIC_PRECISION). F32 turns them off. A src1
// precision request of an op [TAG_GGML_PREC] is always met.
enum ggml_sycl_dynamic_precision {
    GGML_SYCL_DYNAMIC_PRECISION_F16,
    GGML_SYCL_DYNAMIC_PRECISION_BF16,
    GGML_SYCL_DYNAMIC_PRECISION_TF32,
    GGML_SYCL_DYNAMIC_PRECISION_F32,
};
#ifdef GGML_SYCL_F16
static constexpr int GGML_SYCL_DYNAMIC_PRECISION_DEFAULT = GGML_SYCL_DYNAMIC_PRECISION_F16;
#else
static constexpr int GGML_SYCL_DYNAMIC_PRECISION_DEFAULT = GGML_SYCL_DYNAMIC_PRECISION_F32;
#endif
extern int g_ggml_sycl_dynamic_precision;
// The XMX type an F32 src1 request may run on instead of f32 (upstream's GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: TF32,
// or BF16 which also allows tf32). F32: none. F16: src1 requests are ignored.
extern int g_ggml_sycl_dynamic_required_precision;

// [TAG_GGML_PREC] src1 precision request of the MUL_MAT/MUL_MAT_ID op dst
static inline int32_t ggml_sycl_src1_prec(const ggml_tensor * dst) {
    return g_ggml_sycl_dynamic_required_precision == GGML_SYCL_DYNAMIC_PRECISION_F16 ? GGML_PREC_UNDEFINED :
                                                                                       ggml_prec_get_src(dst, 1);
}

// TP staging cache: stages mmap'd data to USM memory for shared-context access
// Per-device staging: each device gets its own device-local copy
void * ggml_sycl_get_staged_ptr_device(const void * src, size_t size, int device, ggml_sycl_cache_id cache_id);
void * ggml_sycl_get_staged_ptr_device(const void * src, size_t size, int device);
void * ggml_sycl_get_staged_ptr(const void * src, size_t size);  // Legacy: returns device 0's pointer

// Preferred entry point (llama.cpp-1df8): same lookup/allocate as
// ggml_sycl_get_staged_ptr_device(), but returns the owning mem_handle
// instead of a bare pointer. Hold the returned handle for at least the
// duration of the consuming copy/kernel -- a live handle keeps the physical
// allocation alive no matter what a concurrent resize does to this cache's
// map entry. Empty/invalid handle on failure (check via .resolve(device)).
ggml_sycl::mem_handle ggml_sycl_get_staged_handle_device(const void *       src,
                                                         size_t             size,
                                                         int                device,
                                                         ggml_sycl_cache_id cache_id = ggml_sycl_cache_id{});
void                  ggml_sycl_clear_staging_cache();

enum class ggml_sycl_layout_ptr_event : uint8_t {
    HOST_CACHE_TARGET_HIT,
    HOST_CACHE_AOS_HIT,
    HOST_CACHE_LAYOUT_FALLBACK,
    HOST_CACHE_DATA_FALLBACK,
    HOST_CACHE_MISS,
};

void ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event event);
void ggml_sycl_layout_ptr_stats_dump();

extern int               g_ggml_sycl_debug;
extern int               g_ggml_sycl_debug_sync;
extern int               g_ggml_sycl_handle_strict;
extern int               g_ggml_sycl_tp_debug;  // Tensor Parallelism debug output
extern int               g_ggml_sycl_prioritize_dmmv;
extern std::atomic<bool> g_ggml_sycl_debug_forced_off;

// The get_scratchpad_mem call sites that decide a declined scratchpad themselves (llama.cpp-23mk S3-3, S3-4): the
// three oneDNN wrappers in dnnl-ops.hpp and the DnnlGemmWrapper consumers in gemm.hpp. The PRIVATE_TESTING seam counts
// the calls that carry a site and can force a decline on the Nth (ggml_sycl_test_inject_scratchpad_decline,
// ggml-sycl.h); the ordinary build compiles the hook to false.
enum ggml_sycl_scratchpad_site : int {
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_SOFTMAX = 0,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_ELTWISE,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_BINARY_ROW,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_GEMM,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_WOQ_Q8_0,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_WOQ_Q4_0,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_GEMM_BATCH,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_WOQ_MXFP4_BATCH,
    GGML_SYCL_SCRATCHPAD_SITE_DNNL_WOQ_NVFP4_BATCH,
    GGML_SYCL_SCRATCHPAD_SITE_COUNT,
};
#if defined(GGML_SYCL_PRIVATE_TESTING)
bool ggml_sycl_scratchpad_site_hook(ggml_sycl_scratchpad_site site);
#else
constexpr bool ggml_sycl_scratchpad_site_hook(ggml_sycl_scratchpad_site) {
    return false;
}
#endif
#if defined(GGML_SYCL_PRIVATE_TESTING)
// GGML_SYCL_TEST_INJECT_DEVICE_LOST=<site>:<n> throws, from the nth call at `site` onward, the exception a lost
// device throws. It keeps throwing because a lost device stays lost: graph recording rethrows the first one and
// runs the graph again directly.
void ggml_sycl_test_inject_device_lost(const char * site);
#else
inline void ggml_sycl_test_inject_device_lost(const char *) {}
#endif
// Called by a wrapper once it has decided not to decline: it counts under the seam and, once per site per process,
// says so at WARN when the SYCL debug switch is on (GGML_BACKEND_DEBUG=sycl), since INFO is dropped by default.
void ggml_sycl_dnnl_note_engaged(ggml_sycl_scratchpad_site site);

// Track when SYCL graph recording is active
extern thread_local bool g_ggml_sycl_graph_recording;
extern thread_local bool g_moe_descriptor_dispatch_graph_recording_active;
extern std::atomic<int>  g_ggml_sycl_graph_recording_depth;
extern std::atomic<int>  g_sycl_submit_count_during_recording;        // DIAG: operation dispatches during recording
extern std::atomic<int>  g_sycl_extra_submit_count_during_recording;  // DIAG: extra markers/events during recording
void                     ggml_sycl_trace_memcpy_during_recording(const char * caller, size_t bytes);
int                      ggml_sycl_graph_inflight_count();
int                      ggml_sycl_get_device_id_from_queue(sycl::queue & queue);

// The queue this thread records into while g_ggml_sycl_graph_recording is set, null when it records none. Every
// recorder sets the two together (ggml-sycl.cpp), and the pointer exists in every build, graphs enabled or not.
extern thread_local sycl::queue * g_recording_queue_ptr;

inline ggml_sycl::mem_handle ggml_sycl_memcpy_handle_for_raw_ptr(void *           ptr,
                                                                 int              fallback_device,
                                                                 ggml_layout_mode layout             = GGML_LAYOUT_AOS,
                                                                 bool             fallback_on_device = false,
                                                                 bool             fallback_unknown   = false,
                                                                 size_t           trusted_extent     = 0) {
    size_t registered_remaining = 0;
    if (const auto info = ggml_sycl::alloc_registry::instance().lookup_copy(ptr)) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        // Subtraction form is overflow-safe even for malformed registry input.
        if (addr >= info->base && addr - info->base < info->size) {
            registered_remaining = info->size - static_cast<size_t>(addr - info->base);
        }
    }
    const size_t authority_extent = registered_remaining != 0 ? registered_remaining : trusted_extent;

    ggml_sycl::memory_location loc = ggml_sycl::query_location(ptr, fallback_device);
    if (loc.on_device()) {
        const int owner = loc.device >= 0 ? loc.device : fallback_device;
        auto handle = ggml_sycl::mem_handle::from_chunk_ptr(ptr, owner, layout, true);
        if (authority_extent != 0) {
            auto exact = handle.slice(0, authority_extent);
            if (exact.valid()) return exact;
        }
        if (handle.resolve().extent != 0) return handle;
        return ggml_sycl::mem_handle::from_direct(ptr, layout, true, owner, authority_extent);
    }
    if (loc.tier == ggml_sycl::alloc_tier::HOST_PINNED && fallback_device >= 0) {
        auto handle = ggml_sycl::mem_handle::from_chunk_ptr(ptr, fallback_device, layout, false);
        if (authority_extent != 0) {
            auto exact = handle.slice(0, authority_extent);
            if (exact.valid()) return exact;
        }
        if (handle.resolve().extent != 0) return handle;
        return ggml_sycl::mem_handle::from_direct(
            ptr, layout, false, ggml_sycl::mem_handle::HOST_DEVICE, authority_extent);
    }
    if (fallback_device >= 0 && fallback_unknown) {
        auto handle = ggml_sycl::mem_handle::from_chunk_ptr(ptr, fallback_device, layout, fallback_on_device);
        if (authority_extent != 0) {
            auto exact = handle.slice(0, authority_extent);
            if (exact.valid()) return exact;
        }
        if (handle.resolve().extent != 0) return handle;
        return ggml_sycl::mem_handle::from_direct(
            ptr, layout, fallback_on_device,
            fallback_on_device ? fallback_device : ggml_sycl::mem_handle::HOST_DEVICE, authority_extent);
    }
    return ggml_sycl::mem_handle::from_direct(
        ptr, layout, false, ggml_sycl::mem_handle::HOST_DEVICE, authority_extent);
}

inline ggml_sycl::mem_handle ggml_sycl_memcpy_handle_for_raw_ptr(const void *     ptr,
                                                                 int              fallback_device,
                                                                 ggml_layout_mode layout             = GGML_LAYOUT_AOS,
                                                                 bool             fallback_on_device = false,
                                                                 bool             fallback_unknown   = false,
                                                                 size_t           trusted_extent     = 0) {
    return ggml_sycl_memcpy_handle_for_raw_ptr(const_cast<void *>(ptr), fallback_device, layout, fallback_on_device,
                                               fallback_unknown, trusted_extent);
}

inline bool ggml_sycl_mem_handle_has_identity(const ggml_sycl::mem_handle & handle) {
    return handle.valid() || handle.is_weight();
}

// Graph-safe memcpy: uses kernel-based copy during SYCL graph recording
// to avoid memcpy nodes that L0 Mutable Command List cannot update.
// Outside recording, use canonical mem_handle copy submission.
// ALL queue memcpy calls in op dispatch code should use this instead of raw queue.memcpy.
// file/line/function default-capture the caller and are forwarded to mem_copy_async, so the copy census
// (GGML_SYCL_MEMCPY_SITE_CENSUS) names the op that asked for the copy rather than this helper.
inline sycl::event ggml_sycl_graph_safe_memcpy(sycl::queue & q,
                                               void *        dst,
                                               const void *  src,
                                               size_t        nbytes,
                                               const char *  file     = __builtin_FILE(),
                                               int           line     = __builtin_LINE(),
                                               const char *  function = __builtin_FUNCTION()) {
    if (nbytes == 0) {
        return sycl::event{};
    }

#ifdef GGML_SYCL_GRAPH
    if (g_ggml_sycl_graph_recording) {
        const bool profile_enabled = ggml_sycl_kernel_profile_enabled();

        ggml_sycl_profile_label profile_label{};
        if (profile_enabled) {
            profile_label.name       = "sycl.memcpy.graph_safe";
            profile_label.category   = "memory";
            profile_label.queue_kind = "compute";
            profile_label.metadata   = "graph_recording=1";
            profile_label.device     = ggml_sycl_get_device_id_from_queue(q);
        }

        // One kernel at the widest element every operand allows. dst and src come from callers that place copies at
        // arbitrary byte offsets (dim==3 CONCAT puts the second copy at dst + src0 bytes), so alignment is a property
        // of the operands, not of nbytes, and an int32 body with a byte tail would misalign the body.
        const size_t width = ggml_sycl_graph_safe_memcpy_width(dst, src, nbytes);
        sycl::event  copy_event;
        if (width == 4) {
            auto *       d = static_cast<int32_t *>(dst);
            const auto * s = static_cast<const int32_t *>(src);
            copy_event     = q.parallel_for(sycl::range<1>(nbytes / 4), [=](sycl::id<1> i) { d[i] = s[i]; });
        } else if (width == 2) {
            auto *       d = static_cast<int16_t *>(dst);
            const auto * s = static_cast<const int16_t *>(src);
            copy_event     = q.parallel_for(sycl::range<1>(nbytes / 2), [=](sycl::id<1> i) { d[i] = s[i]; });
        } else {
            auto *       d = static_cast<char *>(dst);
            const auto * s = static_cast<const char *>(src);
            copy_event     = q.parallel_for(sycl::range<1>(nbytes), [=](sycl::id<1> i) { d[i] = s[i]; });
        }
        if (profile_enabled) {
            profile_label.bytes = nbytes;
            ggml_sycl_kernel_profile_record_event(profile_label, copy_event);
        }
        return sycl::event{};
    }
#endif

    // Outside recording this goes through mem_copy_async. For same-device USM operands that is a plain queue
    // memcpy with no host wait, which is what op code relies on (CONCAT dim==3 drops its wait on that basis).
    // It is NOT wait-free in general: a non-USM host operand or a cross-device copy stages through a path that
    // does wait_and_throw, so a caller that may see such operands must not read "no host wait" off this helper.
    const int             queue_device = ggml_sycl_get_device_id_from_queue(q);
    // This raw-pointer API's nbytes contract is the authority for this one
    // operation; generic mem_handle consumers still reject unknown extents.
    ggml_sycl::mem_handle dst_handle =
        ggml_sycl_memcpy_handle_for_raw_ptr(dst, queue_device, GGML_LAYOUT_AOS, false, false, nbytes);
    ggml_sycl::mem_handle src_handle =
        ggml_sycl_memcpy_handle_for_raw_ptr(src, queue_device, GGML_LAYOUT_AOS, false, false, nbytes);

    ggml_sycl_profile_label profile_label{};
    profile_label.name       = "sycl.memcpy.graph_safe";
    profile_label.category   = "memory";
    profile_label.queue_kind = "compute";
    profile_label.metadata   = "graph_recording=0";
    profile_label.device     = queue_device;
    profile_label.bytes      = nbytes;
    return ggml_sycl_profile_record_returned_event(
        profile_label, ggml_sycl::mem_copy_async(dst_handle, src_handle, nbytes, q, {}, file, line, function));
}

// Is ANY thread currently recording a command graph?
//
// PROCESS-WIDE by design: g_ggml_sycl_graph_recording_depth is a global counter, so this is
// true on threads that are not themselves recording. That is correct for conservative
// submission constraints -- "may I emit a memcpy node?", and the host-USM-base requirement on
// the shared staging payload path (ggml_sycl_copy_payload_to_handle_async) -- where
// over-applying the restriction is safe.
//
// ⚠️ Do NOT use it to decide the SHAPE of an allocation made by the calling thread -- its role,
// category, cohort, arena zone, or allocator path (llama.cpp-f9tg). Use
// ggml_sycl_graph_recording_this_thread() below, or better the two intent builders next to it,
// which hold the whole mapping in one place and carry the reasoning.
//
// ⚠️ Do NOT use it to decide who OWNS a thread_local resource's release. Such a decision
// selects a per-thread sink, so a non-recording thread takes the graph-lifetime branch and
// finds no sink of its own. MEASURED in llama.cpp-oze0: transient scratch stayed live in the
// shared SCRATCH/STAGING zones until some unrelated context invalidated its graph, so the next
// graph boundary's zone reset was correctly refused and launch aborted. Use
// graph_lifetime_retention_active() (mem-handle.cpp) for that question -- it is deliberately
// narrower, and the asymmetry is the fix, not an inconsistency to tidy away.
//
// Those stranded handles are then freed by whichever context clears a graph next, which is
// ANALYSED as a cross-context use-after-free in llama.cpp-mhyw -- suspected, not yet measured.
inline bool ggml_sycl_graph_recording_active() {
    return g_ggml_sycl_graph_recording || g_ggml_sycl_graph_recording_depth.load(std::memory_order_acquire) > 0;
}

// Is THIS thread recording a command graph?
//
// The per-thread counterpart of ggml_sycl_graph_recording_active() above, and deliberately
// narrower. Use it for any question scoped to the calling thread -- "will the allocation I am
// about to make be captured into a graph?", "who owns this handle's release?" -- where the wide
// predicate answers a different question ("is ANY thread recording?") and is therefore true on
// threads that have no graph at all. The asymmetry is the point, not an inconsistency to tidy
// away: see llama.cpp-oze0 (ownership) and llama.cpp-f9tg (allocation shape).
//
// It deliberately does NOT also test g_graph_retained_handle_sink, which
// graph_lifetime_retention_active() (mem-handle.cpp) does. That predicate governs RELEASE and
// must stay true across the short window in which recording has been turned off but the sink is
// not yet detached (ggml-sycl.cpp does clear them in that order at several graph-teardown
// sites), because a handle released in that window still belongs to the graph. An allocation
// made in the same window does not -- recording is already off, so no node will capture it.
inline bool ggml_sycl_graph_recording_this_thread() {
    return g_ggml_sycl_graph_recording;
}

// Allocation shape for a scoped device-VRAM transient -- the scoped_unified_device_temp and
// scoped_unified_queue_temp templates in ggml-sycl.cpp, which are byte-identical here.
//
// The whole decision lives in this one function, predicate included, for two reasons. It is the
// only copy of the mapping, so the two templates cannot drift apart. And it can be called with
// no device, no queue and no unified cache, which is what
// tests/test-sycl-transient-alloc-intent-scope.cpp does: the allocation itself is NOT reachable
// device-free (unified_alloc -> get_unified_cache_for_device -> the SYCL device manager, which
// aborts "No SYCL devices available"), so the decision is separated from it deliberately.
//
// The predicate is THIS thread's recording state, not the process-wide one (llama.cpp-f9tg). A
// transient allocated by a thread that is not recording is captured by no graph: it is an
// ordinary COMPUTE transient and belongs in the reset-scoped SCRATCH zone.
//
// Reading it from ggml_sycl_graph_recording_active() instead is ANALYSED as harmless for
// correctness, from the definitions alone -- that predicate is a superset of this one, so it can
// only over-apply graph treatment, never withhold it. No run could have refuted that, which is
// precisely why the defect announced itself nowhere. The damage is to attribution, and that part
// is MEASURED: all seven shape fields across the three templates flipped on a non-recording
// thread whenever any other context was recording (COMPUTE/CONTROL -> GRAPH, SCRATCH zone
// dropped, pinned pool skipped for a standalone USM base), and those are exactly the fields
// llama.cpp-iiff Phase 0's inventory is built from.
// tests/test-sycl-transient-alloc-intent-scope.cpp reproduces all seven against the pre-fix
// predicate. The wide predicate also disagreed with the release side, which has routed on the
// calling thread since llama.cpp-oze0.
inline ggml_sycl::alloc_intent ggml_sycl_transient_device_intent(const char * cohort_id,
                                                                 const char * site_file = __builtin_FILE(),
                                                                 int          site_line = __builtin_LINE()) {
    const bool graph_lifetime = ggml_sycl_graph_recording_this_thread();

    ggml_sycl::alloc_intent intent{};
    intent.site_file = site_file;
    intent.site_line = site_line;
    intent.role      = graph_lifetime ? ggml_sycl::alloc_role::GRAPH_TMP : ggml_sycl::alloc_role::COMPUTE;
    intent.category  = graph_lifetime ? ggml_sycl::runtime_category::GRAPH : ggml_sycl::runtime_category::COMPUTE;
    intent.cohort_id = cohort_id;
    intent.constraints.must_device = true;
    if (!graph_lifetime) {
        // SCRATCH is reset at every graph boundary, so a transient that must outlive the
        // recorded graph cannot be a slice of it.
        intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::SCRATCH;
    }
    return intent;
}

// Allocation shape for a scoped host-pinned transient -- scoped_unified_host_queue_temp in
// ggml-sycl.cpp. Same per-thread predicate as the device form above, but a different question
// hangs off it, so it is a separate function rather than a flag on one.
//
// Beyond role/category this pair also picks the ALLOCATOR PATH: a graph-recorded host payload
// needs a driver-visible USM base (a pinned-pool slice is an interior TLSF suballocation, and
// the pool is reset-scoped), while an ordinary CONTROL transient wants the cheap pooled slice.
// Over-applying that is safe -- ggml_sycl_graph_recording_active() is still the right question
// on the shared staging payload path it names -- but safe is not free: here a non-recording
// thread was paying for a standalone sycl::malloc_host, and skipping the pool, to satisfy a
// graph it has no part in. Correctness is unchanged either way; this is the allocator-path half
// of llama.cpp-f9tg.
inline ggml_sycl::alloc_intent ggml_sycl_transient_host_pinned_intent(const char * cohort_id,
                                                                      const char * site_file = __builtin_FILE(),
                                                                      int          site_line = __builtin_LINE()) {
    const bool graph_lifetime = ggml_sycl_graph_recording_this_thread();

    ggml_sycl::alloc_intent intent{};
    intent.site_file = site_file;
    intent.site_line = site_line;
    intent.role      = graph_lifetime ? ggml_sycl::alloc_role::GRAPH_TMP : ggml_sycl::alloc_role::CONTROL;
    intent.category  = graph_lifetime ? ggml_sycl::runtime_category::GRAPH : ggml_sycl::runtime_category::CONTROL;
    intent.cohort_id = cohort_id;
    intent.constraints.must_host_pinned      = true;
    intent.constraints.use_pinned_pool       = !graph_lifetime;
    intent.constraints.require_host_usm_base = graph_lifetime;
    return intent;
}

// GGML_SYCL_CHAIN_SAME_QUEUE_SKIP, read once (common.cpp, llama.cpp-wfsl).
bool ggml_sycl_chain_same_queue_skip_enabled();

// GGML_SYCL_MOE_IDS_COPY_TRACE is on (cpu-dispatch.cpp). Declared here as well, since cpu-dispatch.hpp includes this
// header.
bool ggml_sycl_cpu_expert_trace_enabled();

// The caller of a ready-event status query (ggml_sycl_should_add_dependency), for the trace's count of queries per
// site on the [MOE-HOSTPATH-WAITS] line (llama.cpp-wfsl). PER_OP_CHAIN is the per-op source chain, which that line
// reports as ready_queries= instead.
enum ggml_sycl_ready_query_site {
    GGML_SYCL_READY_QUERY_SITE_OTHER = 0,
    GGML_SYCL_READY_QUERY_SITE_PER_OP_CHAIN,
    GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC0,
    GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC1,
    GGML_SYCL_READY_QUERY_SITE_MMVQ_MOE_WEIGHT,
    GGML_SYCL_READY_QUERY_SITE_MMVQ_WEIGHT,
    GGML_SYCL_READY_QUERY_SITE_MUL_MAT_WEIGHT,
    GGML_SYCL_READY_QUERY_SITE_ADD_ID,
    GGML_SYCL_READY_QUERY_SITE_FATTN_SET_ROWS,
    GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_ZERO,
    GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_PREV,
    GGML_SYCL_READY_QUERY_SITE_FATTN_PREV_USE,
    GGML_SYCL_READY_QUERY_SITE_FATTN_XMX_PACKED_K,
    GGML_SYCL_READY_QUERY_SITE_MOE_SORT,
    GGML_SYCL_READY_QUERY_SITE_MOE_XMX,
    GGML_SYCL_READY_QUERY_SITE_CPU_DISPATCH,
    GGML_SYCL_READY_QUERY_SITE_MUL_MAT_F32_BATCHED,
    GGML_SYCL_READY_QUERY_SITE_MUL_MAT_F32_SMALL_GEMV,
    GGML_SYCL_READY_QUERY_SITE_Q4_BINDING,
    GGML_SYCL_READY_QUERY_SITE_COUNT,
};

// The site's name on the [MOE-HOSTPATH-WAITS] line.
inline const char * ggml_sycl_ready_query_site_name(ggml_sycl_ready_query_site site) {
    switch (site) {
        case GGML_SYCL_READY_QUERY_SITE_PER_OP_CHAIN:
            return "per_op_chain";
        case GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC0:
            return "binbcast_src0";
        case GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC1:
            return "binbcast_src1";
        case GGML_SYCL_READY_QUERY_SITE_MMVQ_MOE_WEIGHT:
            return "mmvq_moe_weight";
        case GGML_SYCL_READY_QUERY_SITE_MMVQ_WEIGHT:
            return "mmvq_weight";
        case GGML_SYCL_READY_QUERY_SITE_MUL_MAT_WEIGHT:
            return "mul_mat_weight";
        case GGML_SYCL_READY_QUERY_SITE_ADD_ID:
            return "add_id";
        case GGML_SYCL_READY_QUERY_SITE_FATTN_SET_ROWS:
            return "fattn_set_rows";
        case GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_ZERO:
            return "fattn_packed_zero";
        case GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_PREV:
            return "fattn_packed_prev";
        case GGML_SYCL_READY_QUERY_SITE_FATTN_PREV_USE:
            return "fattn_prev_use";
        case GGML_SYCL_READY_QUERY_SITE_FATTN_XMX_PACKED_K:
            return "fattn_xmx_packed_k";
        case GGML_SYCL_READY_QUERY_SITE_MOE_SORT:
            return "moe_sort";
        case GGML_SYCL_READY_QUERY_SITE_MOE_XMX:
            return "moe_xmx";
        case GGML_SYCL_READY_QUERY_SITE_CPU_DISPATCH:
            return "cpu_dispatch";
        case GGML_SYCL_READY_QUERY_SITE_MUL_MAT_F32_BATCHED:
            return "mul_mat_f32_batched";
        case GGML_SYCL_READY_QUERY_SITE_MUL_MAT_F32_SMALL_GEMV:
            return "mul_mat_f32_small_gemv";
        case GGML_SYCL_READY_QUERY_SITE_Q4_BINDING:
            return "q4_binding";
        case GGML_SYCL_READY_QUERY_SITE_OTHER:
        case GGML_SYCL_READY_QUERY_SITE_COUNT:
            break;
    }
    return "other";
}

// The calling thread's ready-event status queries while ggml_sycl_cpu_expert_trace_enabled() (llama.cpp-wfsl): how
// many each site asked, and the summed wall time of the queries that found their event unfinished. The submitting
// thread prints its own on each [MOE-HOSTPATH-WAITS] line and then resets it.
struct ggml_sycl_ready_query_census {
    uint64_t count[GGML_SYCL_READY_QUERY_SITE_COUNT] = {};
    double   pending_us                              = 0.0;
};

ggml_sycl_ready_query_census & ggml_sycl_ready_query_census_this_thread();

// Helper to check if we should add an event dependency.
// During graph recording, we MUST always add depends_on() to capture the dependency edge.
// Event status queries are unreliable during recording (events haven't executed yet).
// Outside graph recording, we only add the dependency if the event is not complete.
// `site` names the caller in the trace's query census (llama.cpp-wfsl); with the trace off the census costs one
// cached flag test and reads no clock.
inline bool ggml_sycl_should_add_dependency(const sycl::event &        dep_event,
                                            ggml_sycl_ready_query_site site = GGML_SYCL_READY_QUERY_SITE_OTHER) {
    const bool traced = ggml_sycl_cpu_expert_trace_enabled();
    if (traced) {
        ggml_sycl_ready_query_census_this_thread().count[site] += 1;
    }
    if (ggml_sycl_graph_recording_active()) {
        // During graph recording, avoid depending on already-complete events (e.g., default/ready events),
        // but preserve dependencies for in-flight events to capture correct graph edges.
        try {
            auto status = dep_event.get_info<sycl::info::event::command_execution_status>();
            if (status == sycl::info::event_command_status::complete) {
                return false;
            }
        } catch (...) {
            // If status query fails (e.g., event not yet available), keep the dependency.
        }
        return true;
    }
    // Outside graph recording, check if event is already complete
    if (!traced) {
        return dep_event.get_info<sycl::info::event::command_execution_status>() !=
               sycl::info::event_command_status::complete;
    }
    // On a profiling queue the driver can answer the query for an unfinished kernel by busy-waiting on the kernel's
    // timestamp packet, so the census sums the time of the queries that found their event unfinished.
    const auto t0 = std::chrono::steady_clock::now();
    const bool pending =
        dep_event.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete;
    if (pending) {
        ggml_sycl_ready_query_census_this_thread().pending_us +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return pending;
}

// Was `resolved`'s ready event produced by the queue whose identity `same_queue` holds (llama.cpp-wfsl)? Null
// `same_queue` means skipping does not apply; see ggml_sycl_chain_same_queue_identity().
inline bool ggml_sycl_ready_event_from_queue(const ggml_sycl::resolved_ptr & resolved, const size_t * same_queue) {
    return same_queue && resolved.has_ready_queue && resolved.ready_queue == *same_queue;
}

// Fills `identity` with `q`'s and returns it when an event `q` itself produced may go unqueried and unchained before
// a command on `q` (llama.cpp-wfsl): GGML_SYCL_CHAIN_SAME_QUEUE_SKIP is on, no command graph records, and `q` is
// in-order, so everything later submitted on `q` starts after that command ends. Otherwise returns null. Never while a
// graph records: a recorded command's dependencies become edges of a graph that replays wherever it is submitted, not
// where this queue's order stands now.
inline const size_t * ggml_sycl_chain_same_queue_identity(const sycl::queue & q, size_t * identity) {
    if (ggml_sycl_chain_same_queue_skip_enabled() && !ggml_sycl_graph_recording_active() &&
        ggml_sycl::ready_queue_identity(q, identity)) {
        return identity;
    }
    return nullptr;
}

// Makes `q` wait for `resolved`'s ready event when that event is unfinished. `same_queue`, when not null, is `q`'s
// identity from ggml_sycl_chain_same_queue_identity(): an event `q` itself produced is then neither queried nor
// chained (llama.cpp-wfsl). An event from another queue, from a host task or with no recorded producer is not ordered
// by `q`'s submission order, so it is queried and chained as before. `site` names the caller in the trace's query
// census.
inline void ggml_sycl_chain_ready_event_if_needed(sycl::queue &                   q,
                                                  const ggml_sycl::resolved_ptr & resolved,
                                                  const size_t *                  same_queue = nullptr,
                                                  ggml_sycl_ready_query_site site = GGML_SYCL_READY_QUERY_SITE_OTHER) {
    if (!resolved.has_ready_event || ggml_sycl_ready_event_from_queue(resolved, same_queue)) {
        return;
    }
    if (ggml_sycl_should_add_dependency(resolved.ready_event, site)) {
        q.ext_oneapi_submit_barrier({ resolved.ready_event });
    }
}

// Submit a lightweight marker event without ext_oneapi_submit_barrier on in-order queues.
// This avoids Level Zero barrier event corruption seen on some drivers.
template <typename MarkerKernel>
inline sycl::event ggml_sycl_submit_marker(sycl::queue & q, const std::vector<sycl::event> & deps = {}) {
    if (g_ggml_sycl_graph_recording) {
        g_sycl_extra_submit_count_during_recording.fetch_add(1, std::memory_order_relaxed);
    }
    if (q.has_property<sycl::property::queue::in_order>()) {
        return q.submit([&](sycl::handler & cgh) {
            if (!deps.empty()) {
                cgh.depends_on(deps);
            }
            cgh.single_task<MarkerKernel>([] {});
        });
    }
    return deps.empty() ? q.ext_oneapi_submit_barrier() : q.ext_oneapi_submit_barrier(deps);
}

// Tiered cache state for memory placement optimization
extern std::atomic<bool> g_tiered_enabled;

// Get cached tensor pointer for tiered dispatch
// Returns nullptr if not in tiered mode or tensor not cached
void * get_cached_tensor_ptr(const char * tensor_name, ggml_sycl::memory_tier * tier_out, bool * found_in_inventory);

// Resolve cached tensor pointer and sync extra state with tiered cache location.
void * ggml_sycl_get_cached_tensor_ptr_for(const ggml_tensor *      tensor,
                                           int                      device,
                                           ggml_sycl::memory_tier * tier_out,
                                           bool *                   found_in_inventory,
                                           sycl::usm::alloc *       alloc_out);

#if defined(__clang__) && __has_builtin(__builtin_expect)
// Hint the optimizer to pipeline the more likely following instruction in branches
#    define LIKELY(expr)   __builtin_expect(expr, true)
#    define UNLIKELY(expr) __builtin_expect(expr, false)
#else
#    define LIKELY(expr)   (expr)
#    define UNLIKELY(expr) (expr)
#endif

#define GGML_SYCL_DEBUG(...)                                                                              \
    do {                                                                                                  \
        if (UNLIKELY(!g_ggml_sycl_debug_forced_off.load(std::memory_order_relaxed) && g_ggml_sycl_debug)) \
            fprintf(stderr, __VA_ARGS__);                                                                 \
    } while (0)

// Tensor Parallelism debug output - controlled by GGML_SYCL_TP_DEBUG env var
#define GGML_SYCL_TP_DEBUG(...)             \
    do {                                    \
        if (UNLIKELY(g_ggml_sycl_tp_debug)) \
            fprintf(stderr, __VA_ARGS__);   \
    } while (0)

// Kernel trace - compile-time toggle for tracing kernel execution flow
// Enable by uncommenting the define below or adding -DGGML_SYCL_KERNEL_TRACE=1
// #define GGML_SYCL_KERNEL_TRACE 1

#ifdef GGML_SYCL_KERNEL_TRACE
#    define GGML_SYCL_KTRACE(kernel_name, ...)           \
        do {                                             \
            fprintf(stderr, "[KTRACE] %s", kernel_name); \
            fprintf(stderr, __VA_ARGS__);                \
            fprintf(stderr, "\n");                       \
            fflush(stderr);                              \
        } while (0)
#else
#    define GGML_SYCL_KTRACE(kernel_name, ...) ((void) 0)
#endif

// The exit status of a process the backend ended because a device was lost. It differs from 1, which a failed test,
// the watchdog and every other fatal op error use, so a script can tell a lost device from a wrong result.
constexpr int GGML_SYCL_EXIT_DEVICE_LOST = 69;

// True when an exception's text names a lost device, as the Level Zero adapter prints it:
// "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)".
bool ggml_sycl_what_is_device_lost(const char * what) noexcept;

// GGML_SYCL_EXIT_DEVICE_LOST for a lost device's exception text, 1 for any other.
int ggml_sycl_fatal_exit_code(const char * what) noexcept;

// Ends the process at once after a failure it cannot recover from. Prints `message` on one [SYCL-FATAL] line and
// flushes stdout and stderr. Then it releases every device command parked on a CPU expert job, and prints the
// zone-reset audit when GGML_SYCL_ZONE_RESET_AUDIT is set. Then it waits GGML_SYCL_FATAL_EXIT_SETTLE_MS (200 ms by
// default, 0 disables) so the GPU driver can stop its idle submission rings: a process that ends sooner can leave an
// engine parked on memory the kernel has released. Last it leaves through std::_Exit, so no exit handler and no static
// destructor runs: after a device loss the Level Zero library's destructor does not return, and std::exit would run
// it.
// The caller prints its own diagnostic first, with fprintf(stderr) or std::cerr and not GGML_LOG_*: the tools route
// ggml logs into a queue that a worker thread prints, and std::_Exit drops whatever is still queued.
// Not async-signal-safe (it uses stdio, the audit's mutex and the job registry's timed mutex): never call it from a
// signal handler.
[[noreturn]] void ggml_sycl_fatal_exit(int code, const char * message) noexcept;

// Makes GGML_ABORT and GGML_ASSERT wait like the fatal exit before abort() ends the process. Installs an abort
// callback once; it runs the callback that was installed before it, or prints the message and the backtrace when
// there was none, and then waits. A callback the application installs later replaces it. Safe to call from every
// registration.
// The callback is never removed: ggml's loader pins the backend module and a static build has nothing to unload, so
// its address stays valid after a logical unload. It must be installed before a CPU expert job ring installs its own
// abort callback, or the two could end up as each other's previous; that holds because a ring is made only for a
// cache's compute stream, which the backend reaches only through its registration.
void ggml_sycl_abort_settle_install() noexcept;

// Records a device loss when `what` names one. The first loss prints "[SYCL-FATAL] device lost:" and registers an
// exit handler that ends the process through ggml_sycl_fatal_exit. A path that reports the failure to its caller
// instead of ending the process still does so.
//
// What this does to a normal exit, once a loss is recorded:
// - Every later normal exit ends through _Exit(69). The 69 replaces whatever main returned or exit() was given. This
//   holds also when the loss was seen only by a start-up probe and the run then finished on another card or on the
//   CPU.
// - Exit handlers and static destructors registered before the loss are skipped, the application's and the
//   backend's own: the CPU worker shutdown and the end-of-run dumps such as the counter dump, the alloc-trace dump
//   and the mem-copy census.
// - Log lines still queued in an application's logger are lost.
// - All open C stdio streams (FILE *) are flushed first. A C++ file stream that is still open loses what its buffer
//   holds.
//
// The order: on glibc the handler runs before every exit handler and static destructor registered before the loss,
// and before the libraries' own unload destructors, the Level Zero library's among them, whose teardown can hang on
// a lost card. Exit handlers and static objects registered after the loss run before it. A loss recorded after
// exit() has finished running its handlers cannot register one. The registration is tied to this library's handle,
// so the order rests on the backend library staying loaded until the process exits; ggml pins backend libraries
// (ggml-backend.h, ggml_backend_unload_checked; dl_pin_library in ggml-backend-dl.cpp).
void ggml_sycl_note_exception(const char * what) noexcept;

// True once any thread has recorded a device loss.
bool ggml_sycl_device_lost_latched() noexcept;

#define CHECK_TRY_ERROR(expr)                                                                           \
    [&]() {                                                                                             \
        try {                                                                                           \
            expr;                                                                                       \
            return dpct::success;                                                                       \
        } catch (std::exception const & e) {                                                            \
            std::cerr << e.what() << "\nException caught at file:" << __FILE__ << ", line:" << __LINE__ \
                      << ", func:" << __func__ << std::endl;                                            \
            ggml_sycl_note_exception(e.what());                                                         \
            return dpct::default_error;                                                                 \
        }                                                                                               \
    }()

#define __SYCL_ARCH__ DPCT_COMPATIBILITY_TEMP
#define VER_4VEC      610                 // todo for hardward optimize.
#define VER_GEN9      700                 // todo for hardward optimize.
#define VER_GEN12     1000000             // todo for hardward optimize.
#define VER_GEN13     (VER_GEN12 + 1030)  // todo for hardward optimize.
#define VER_XE2       2000

#define GGML_SYCL_MAX_NODES 8192  // TODO: adapt to hardwares

// define for XMX in Intel GPU
// TODO: currently, it's not used for XMX really.
#if !defined(GGML_SYCL_FORCE_MMQ)
#    define SYCL_USE_XMX
#endif

// max batch size to use MMQ kernels when tensor cores are available
// MMQ ESIMD is optimal for small batches. Dequantize path is 2-3x faster for large batches.
#define MMQ_MAX_BATCH_SIZE 2048

// dmmv = dequantize_mul_mat_vec
#ifndef GGML_SYCL_DMMV_X
#    define GGML_SYCL_DMMV_X 32
#endif
#ifndef GGML_SYCL_MMV_Y
#    define GGML_SYCL_MMV_Y 1
#endif
#ifndef GGML_SYCL_MOE_MMV_Y
#    define GGML_SYCL_MOE_MMV_Y 4
#endif
#ifndef GGML_SYCL_MOE_PAIR_GLU_MMV_Y
#    define GGML_SYCL_MOE_PAIR_GLU_MMV_Y 2
#endif

typedef sycl::queue * queue_ptr;

enum ggml_sycl_backend_gpu_mode { SYCL_UNSET_GPU_MODE = -1, SYCL_SINGLE_GPU_MODE = 0, SYCL_MUL_GPU_MODE };

static_assert(sizeof(sycl::half) == sizeof(ggml_fp16_t), "wrong fp16 size");

// SYCL-compatible E8M0 to FP32 conversion (halved for MXFP4).
// This must match GGML_E8M0_TO_FP32_HALF, including e=255 where raw
// E8M0 would be inf but the halved scale is finite max.
static __dpct_inline__ float sycl_e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = static_cast<uint32_t>(e - 1) << 23;
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

[[noreturn]] static void ggml_sycl_error(const char * stmt,
                                         const char * func,
                                         const char * file,
                                         const int    line,
                                         const char * msg) {
    fprintf(stderr, "SYCL error: %s: %s\n", stmt, msg);
    fprintf(stderr, "  in function %s at %s:%d\n", func, file, line);
    if (ggml_sycl_device_lost_latched()) {
        // After a recorded loss any failed check ends the process at once, whichever card or call failed: the abort
        // path's backtrace (gdb attaches to this process) and the core dump after it keep the process, and the card's
        // memory, alive for as long as they take. The "SYCL error:" line and the exception line above it still name
        // the failing call, and the loss has its own "[SYCL-FATAL] device lost:" line earlier in the log.
        ggml_sycl_fatal_exit(GGML_SYCL_EXIT_DEVICE_LOST, "SYCL_CHECK failed after a device loss");
    }
    GGML_ABORT("SYCL error");
}

#define SYCL_CHECK(err)                                                                                    \
    do {                                                                                                   \
        auto err_ = (err);                                                                                 \
        if (err_ != 0)                                                                                     \
            ggml_sycl_error(#err, __func__, __FILE__, __LINE__, "Exception caught in this line of code."); \
    } while (0)

#if DPCT_COMPAT_RT_VERSION >= 11100
#    define GGML_SYCL_ASSUME(x) __builtin_assume(x)
#else
#    define GGML_SYCL_ASSUME(x)
#endif  // DPCT_COMPAT_RT_VERSION >= 11100

#ifdef GGML_SYCL_F16
typedef sycl::half  dfloat;  // dequantize float
typedef sycl::half2 dfloat2;
#else
typedef float        dfloat;  // dequantize float
typedef sycl::float2 dfloat2;
#endif  // GGML_SYCL_F16

#ifdef GGML_SYCL_F16
typedef sycl::half  afloat;  // attention float (Q input, SLM tiles, per-lane accumulators)
typedef sycl::half2 afloat2;
#    define GGML_SYCL_FATTN_Q_TYPE GGML_TYPE_F16
#else
typedef float        afloat;
typedef sycl::float2 afloat2;
#    define GGML_SYCL_FATTN_Q_TYPE GGML_TYPE_F32
#endif  // GGML_SYCL_F16

#define MMVQ_MAX_BATCH_SIZE 8

// Multi-row MMVQ kernel configuration
// Processes multiple output rows per work-group, sharing Y-vector in SLM
// This amortizes Y-vector loading across rows, reducing memory bandwidth
#define MMVQ_NROWS_PER_WG 4  // Rows per work-group (tune: 4, 8, or 16)

// SLM sizes for Y-vector caching in multi-row MMVQ
// Q8_1 block: 32 bytes quants (int8[32]) + 4 bytes ds (half2) = 36 bytes
// For Mistral 7B: ncols=4096, blocks_per_row = 4096/32 = 128 blocks
// SLM needed: 128 * 36 = 4.5KB per Y-vector (fits easily in 128KB SLM)
// We store qs as ints for aligned access: 8 ints per block (32 bytes)
// Plus ds as half2: 4 bytes per block
// Add +1 padding to avoid bank conflicts on 32-bank SLM
constexpr int MMVQ_SLM_Y_QS_STRIDE = 9;    // 8 ints + 1 padding to avoid bank conflicts
constexpr int MMVQ_SLM_MAX_BLOCKS  = 256;  // Max blocks per row (ncols=8192, qk=32)
constexpr int MMVQ_SLM_Y_QS_SIZE   = MMVQ_SLM_MAX_BLOCKS * MMVQ_SLM_Y_QS_STRIDE;  // ~9KB ints
constexpr int MMVQ_SLM_Y_DS_SIZE   = MMVQ_SLM_MAX_BLOCKS + 1;                     // half2 array + padding

// Warp-coalesced MMVQ configuration
// Reorganizes weight data so consecutive threads load consecutive bytes
// This achieves 100% cache line utilization (vs 50% with strided access)
constexpr int MMVQ_COALESCED_TILE_BLOCKS      = WARP_SIZE;  // Blocks per warp tile (match WARP_SIZE for 1 thread/block)
constexpr int MMVQ_COALESCED_TILE_BYTES_Q4_0  = MMVQ_COALESCED_TILE_BLOCKS * 16;  // Q4_0: 16 bytes/block
constexpr int MMVQ_COALESCED_TILE_BYTES_Q8_0  = MMVQ_COALESCED_TILE_BLOCKS * 32;  // Q8_0: 32 bytes/block
constexpr int MMVQ_COALESCED_TILE_BYTES_MXFP4 = MMVQ_COALESCED_TILE_BLOCKS * 16;  // MXFP4: 16 bytes/block
// Legacy alias for Q4_0
constexpr int MMVQ_COALESCED_TILE_BYTES       = MMVQ_COALESCED_TILE_BYTES_Q4_0;

static inline int ggml_sycl_coalesced_fixed_tile_count(int blocks_per_row) {
    return (blocks_per_row + MMVQ_COALESCED_TILE_BLOCKS - 1) / MMVQ_COALESCED_TILE_BLOCKS;
}

static inline size_t ggml_sycl_q8_0_coalesced_row_quants_bytes(int blocks_per_row) {
    return static_cast<size_t>(ggml_sycl_coalesced_fixed_tile_count(blocks_per_row)) *
           static_cast<size_t>(MMVQ_COALESCED_TILE_BYTES_Q8_0);
}

// llama.cpp-pktr: ggml_sycl_q8_0_coalesced_tile_aligned() -- the Q8_0
// dense-weight coalesced/SOA tile-alignment predicate -- lives in
// q8-dense-layout-rule.hpp (included above) so a host-only unit test can
// exercise it without a SYCL toolchain (same pattern as q8-scale-plane.hpp
// for the nz1k scale-plane index math). That header keeps its own local
// copies of QK8_0 and MMVQ_COALESCED_TILE_BLOCKS to stay free of ggml/SYCL
// includes; assert here, where both the canonical values and the header are
// visible, that they have not drifted apart.
static_assert(GGML_SYCL_Q8_DENSE_LAYOUT_RULE_QK == QK8_0,
              "q8-dense-layout-rule.hpp's local QK copy no longer matches QK8_0");
static_assert(GGML_SYCL_Q8_DENSE_LAYOUT_RULE_TILE_BLOCKS == MMVQ_COALESCED_TILE_BLOCKS,
              "q8-dense-layout-rule.hpp's local tile-blocks copy no longer matches MMVQ_COALESCED_TILE_BLOCKS");

// Variable tile decomposition helpers (power-of-2, largest first, max 32)
// Used for Q6_K coalesced layout to support arbitrary block counts
inline int tile_count(int blocks) {
    int count = 0;
    while (blocks > 0) {
        int tile_size = 1;
        while (tile_size * 2 <= blocks && tile_size < 32) {
            tile_size *= 2;
        }
        count++;
        blocks -= tile_size;
    }
    return count;
}

inline int tile_size_at(int blocks, int tile_idx) {
    int idx = 0;
    while (blocks > 0) {
        int tile_size = 1;
        while (tile_size * 2 <= blocks && tile_size < 32) {
            tile_size *= 2;
        }
        if (idx == tile_idx) {
            return tile_size;
        }
        blocks -= tile_size;
        idx++;
    }
    return 0;
}

inline int tile_offset_at(int blocks, int tile_idx) {
    int idx = 0, offset = 0;
    while (blocks > 0 && idx < tile_idx) {
        int tile_size = 1;
        while (tile_size * 2 <= blocks && tile_size < 32) {
            tile_size *= 2;
        }
        offset += tile_size;
        blocks -= tile_size;
        idx++;
    }
    return offset;
}

static int  g_all_sycl_device_count                     = -1;
static bool g_ggml_backend_sycl_buffer_type_initialized = false;

static ggml_sycl_backend_gpu_mode g_ggml_sycl_backend_gpu_mode = SYCL_UNSET_GPU_MODE;

static void * g_scratch_buffer = nullptr;
static size_t g_scratch_size   = 0;  // disabled by default
static size_t g_scratch_offset = 0;

[[noreturn]] static inline void bad_arch(const sycl::stream & stream_ct1) {
    stream_ct1 << "ERROR: ggml-sycl was compiled without support for the "
                  "current GPU architecture.\n";
    // __trap();
    std::exit(1);

    (void) bad_arch;  // suppress unused function warning
}

int  get_current_device_id();
// dispatch.hpp carries a matching redeclaration of ggml_sycl_map_device_id so
// it can resolve a device without including this header. Change the signature
// here and that one has to change with it — every TU that sees both will fail
// to compile until it does, but the sycl-kernel-bench and unified-dispatch
// test TUs see only one of the two.
int  ggml_sycl_map_device_id(int device);
void ggml_sycl_set_device_map(const int * device_ids, int device_count);
// Thread-local copy of dpct's per-thread selected device (upstream a0ad695cb), -1 until first read. Every switch goes
// through ggml_sycl_set_device() or ggml_sycl_select_dpct_device(), which keep the copy in step with dpct.
extern thread_local int g_sycl_current_device_id;

inline int ggml_sycl_get_device() {
    return get_current_device_id();
}

inline dpct::device_ext & ggml_sycl_get_device(int device) {
    return dpct::dev_mgr::instance().get_device(ggml_sycl_map_device_id(device));
}

int ggml_sycl_get_device_id_from_queue(sycl::queue & queue);

// Same lookup as ggml_sycl_get_device_id_from_queue(), but from a bare
// sycl::device -- for call sites that only have the device (e.g. the oneDNN
// Graph SYCL allocator callbacks in unified-cache.cpp/hpp, which receive
// `const void * dev` pointing at oneDNN's own copy of the sycl::device, not
// one of ours, so only value equality -- not a queue lookup -- is available).
int ggml_sycl_get_device_id_from_device(const sycl::device & dev);

// GGML_SYCL_MXFP4_GATEUP_KSPLIT: split the gate/up decode DPAS kernel's K
// reduction (mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl, mmvq.cpp) across S
// work-items per M-tile-pair, combined by a second small reduction kernel,
// to raise occupancy on high-CU cards (llama.cpp-30ak7 lever 2,
// llama.cpp-lis9; llama.cpp-ulp9 found the B70 launch flat from k=1 to k=8
// experts, elbow between k=8 and k=16). Default 1 = today's single-thread-
// per-tile-pair behaviour, byte-for-byte unchanged (no combine kernel runs,
// no scratch is allocated). "auto" = clamp(compute_units / 128, 1, 4); a
// 128-CU card (the B50) resolves to exactly 1, so the unmodified path is
// also what "auto" selects there -- llama.cpp-ulp9 found the B50 launch
// already near its own occupancy elbow, so splitting it further would only
// add combine overhead. Explicit integer values are clamped into [1, 4],
// the only range the kernel's K-tile partition (mmvq.cpp) is exercised at.
// Pass device=-1 when ggml_sycl_mxfp4_gateup_ksplit_is_auto() is false: the
// EXPLICIT branch never reads `device`, so -1 is safe and lets the caller
// skip a device-id lookup entirely on that (overwhelmingly common, default)
// path (llama.cpp-lis9 spec round 1, nit 7).
int ggml_sycl_mxfp4_gateup_ksplit(int device);

// True only for GGML_SYCL_MXFP4_GATEUP_KSPLIT=auto -- the one mode whose
// resolution actually depends on which device is asked. Check this BEFORE
// looking up a device id for ggml_sycl_mxfp4_gateup_ksplit(); every other
// mode (unset, or an explicit integer) resolves identically regardless of
// device, so a caller on that path can pass -1 and skip the lookup.
bool ggml_sycl_mxfp4_gateup_ksplit_is_auto();

inline dpct::err0 ggml_sycl_set_device(const int device) try {
    int current_device_id;
    SYCL_CHECK(CHECK_TRY_ERROR(current_device_id = get_current_device_id()));

    // GGML_SYCL_DEBUG("ggml_sycl_set_device device_id=%d,
    // current_device_id=%d\n", device, current_device);
    const int mapped_device = ggml_sycl_map_device_id(device);
    if (mapped_device == current_device_id) {
        return 0;
    }

    const dpct::err0 err = CHECK_TRY_ERROR(dpct::select_device(mapped_device));
    if (err == dpct::success) {
        g_sycl_current_device_id = mapped_device;
    }
    return err;
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    ggml_sycl_fatal_exit(ggml_sycl_fatal_exit_code(exc.what()), "ggml_sycl_set_device");
}

// Selects dpct device `dpct_device` as it is (no ggml_sycl_map_device_id) and keeps g_sycl_current_device_id in step.
// For the places that restore a device id read from get_current_device_id(); a bare dpct::select_device() would leave
// the cached copy stale and make the next ggml_sycl_set_device() skip a switch it needs.
inline void ggml_sycl_select_dpct_device(int dpct_device) {
    dpct::select_device(static_cast<unsigned int>(dpct_device));
    g_sycl_current_device_id = dpct_device;
}

//////////////////////
enum class reorder_mode : uint8_t {
    NONE           = 0,  // Original AoS layout (Array of Structures)
    SOA            = 1,  // SoA layout: all qs bytes contiguous, then all d values
    COALESCED      = 2,  // Tile-based layout for MMVQ (word-major interleaved, requires SOA first)
    XMX_COALESCED  = 3,  // XMX-optimized layout for MoE GEMM (K_TILE=32 aligned rows)
    XMX_GEMM_TILED = 4,  // XMX GEMM tiled layout for quant weights
};

// =============================================================================
// Unified Tensor Layout System (replaces scattered layout tracking)
// =============================================================================

using layout_mode = ggml_layout_mode;

enum class tensor_usage : uint8_t {
    UNKNOWN = 0,
    ATTENTION_WEIGHT,   // Q, K, V, O projections
    FFN_WEIGHT,         // feed-forward non-MoE
    MOE_EXPERT_WEIGHT,  // MoE expert gate/up/down
    MOE_GATE,           // MoE routing gate
    MOE_INTERMEDIATE,   // MoE intermediate tensors (probs, indices, etc.)
    EMBEDDING,          // token embeddings
    OUTPUT_WEIGHT,      // lm-head/output projection
    NORM,               // RMS/LayerNorm weights
};

using tensor_layout_info = ggml_tensor_layout;

static inline void ggml_sycl_release_layout(tensor_layout_info & layout, sycl::queue & q) {
    GGML_UNUSED(q);
    if (layout.owns_memory && layout.data_ptr) {
        ggml_sycl::alloc_metadata metadata{};
        if (ggml_sycl::unified_lookup(layout.data_ptr, &metadata)) {
            if (ggml_sycl::release_registered_allocation(metadata) !=
                ggml_sycl::registered_release_status::RELEASED) {
                GGML_LOG_ERROR("[LAYOUT] unified free failed ptr=%p size=%zu device=%d\n", layout.data_ptr, layout.size,
                               layout.device_id);
            }
        } else {
            GGML_LOG_ERROR("[LAYOUT] owned layout missing unified owner ptr=%p size=%zu device=%d\n", layout.data_ptr,
                           layout.size, layout.device_id);
            GGML_ASSERT(false && "owned layout missing unified allocation handle");
        }
        layout.data_ptr    = nullptr;
        layout.owns_memory = false;
    }
}

// XMX hardware capabilities queried at runtime
// Moved here so layout_policy can reference ggml_sycl_info()
struct XMXCapabilities {
    bool supported = false;

    // Tile dimensions (queried from hardware)
    size_t M = 0;  // Expected: 8
    size_t N = 0;  // Expected: 16
    size_t K = 0;  // Expected: 32

    // Supported types
    bool supports_int8 = false;
    bool supports_fp16 = false;

    // Device memory info
    size_t   slm_size                 = 0;  // Shared local memory per work-group
    uint32_t compute_units            = 0;
    size_t   global_mem_size          = 0;
    size_t   max_mem_alloc_size       = 0;
    size_t   max_work_group_size      = 0;
    size_t   max_sub_group_size       = 0;
    size_t   preferred_sub_group_size = 0;
    bool     supports_usm_device      = false;
    bool     supports_usm_shared      = false;
    bool     supports_usm_host        = false;
    bool     supports_fp16_type       = false;

    static constexpr size_t                          MAX_RECORDED_SUB_GROUP_SIZES = 8;
    std::array<size_t, MAX_RECORDED_SUB_GROUP_SIZES> sub_group_sizes              = {};
    size_t                                           sub_group_size_count         = 0;

    // Derived optimal config
    int optimal_tiles_m = 1;
    int optimal_tiles_n = 1;
};

static constexpr size_t GGML_SYCL_MXFP4_MOE_XMX_M  = 8;
static constexpr size_t GGML_SYCL_MXFP4_MOE_XMX_N  = 16;
static constexpr size_t GGML_SYCL_MXFP4_MOE_XMX_K  = 32;
static constexpr size_t GGML_SYCL_MXFP4_MOE_XMX_SG = 16;

static inline bool xmx_capabilities_support_sub_group(const XMXCapabilities & caps, size_t required_size) {
    if (required_size == 0) {
        return false;
    }
    for (size_t i = 0; i < caps.sub_group_size_count; ++i) {
        if (caps.sub_group_sizes[i] == required_size) {
            return true;
        }
    }
    return caps.sub_group_size_count == 0 &&
           (caps.preferred_sub_group_size == required_size || caps.max_sub_group_size == required_size);
}

static inline bool xmx_capabilities_match_int8_tile(const XMXCapabilities & caps,
                                                    size_t                  required_m,
                                                    size_t                  required_n,
                                                    size_t                  required_k) {
    return caps.supported && caps.supports_int8 && caps.M == required_m && caps.N == required_n && caps.K == required_k;
}

struct mxfp4_moe_layout_decision {
    layout_mode  layout         = GGML_LAYOUT_AOS;
    const char * reason         = "unset";
    bool         tiled_eligible = false;
    bool         tiled_selected = false;
    int64_t      tile_n_total   = 0;
    int64_t      tile_k         = 0;
    size_t       required_sg    = GGML_SYCL_MXFP4_MOE_XMX_SG;
    size_t       required_slm   = 0;
};

struct mxfp4_grouped_dpas_decision {
    bool         shape_eligible = false;
    bool         layout_ready   = false;
    const char * reason         = "not-evaluated";
    size_t       rows           = 0;
    size_t       row_tile       = 0;
    size_t       n_tile_repeat  = 1;
    size_t       caps_m         = 0;
    size_t       caps_n         = 0;
    size_t       caps_k         = 0;
    size_t       required_sg    = 0;
};

struct mxfp4_grouped_dpas_occupancy_decision {
    bool         dispatch_ready = false;
    const char * reason         = "not-evaluated";
    size_t       row_tile       = 0;
    size_t       active_groups  = 0;
    size_t       total_rows     = 0;
    size_t       padded_rows    = 0;
    size_t       max_rows       = 0;
    size_t       max_total_rows = 0;
    size_t       chunks         = 0;
    size_t       min_util_num   = 2;
    size_t       min_util_den   = 3;
};

static inline bool ggml_sycl_mxfp4_moe_coalesced_shape_ok(int64_t in_dim) {
    return in_dim > 0 && (in_dim % QK_MXFP4) == 0 && ((in_dim / QK_MXFP4) % MMVQ_COALESCED_TILE_BLOCKS) == 0;
}

// Measured 2026-08-17 (llama.cpp-e3xj): the old default of 16 (256-row chunks)
// forces ~23 chunks/layer on GPT-OSS pp512, and each chunk re-reads expert
// weight tiles. 256 is worth +7.5% pp512 on B50 (136.4->146.7, interleaved
// r=2 pairs) and ~+30% on B70 (356->471-493). Override with env var
// GGML_SYCL_MXFP4_GROUPED_DPAS_ROW_LIST_TILES.
static constexpr size_t GGML_SYCL_MXFP4_GROUPED_DPAS_ROW_LIST_TILES = 256;

static inline size_t ggml_sycl_mxfp4_grouped_dpas_row_list_limit(const XMXCapabilities & caps) {
    if (caps.N == 0) {
        return 0;
    }
    static const size_t row_list_tiles = []() {
        const char * env = std::getenv("GGML_SYCL_MXFP4_GROUPED_DPAS_ROW_LIST_TILES");
        if (!env || env[0] == '\0') {
            return GGML_SYCL_MXFP4_GROUPED_DPAS_ROW_LIST_TILES;
        }
        const int v = std::atoi(env);
        return v > 0 ? static_cast<size_t>(v) : GGML_SYCL_MXFP4_GROUPED_DPAS_ROW_LIST_TILES;
    }();
    return caps.N * row_list_tiles;
}

static inline bool ggml_sycl_mxfp4_grouped_dpas_can_chunk_row_limit(const XMXCapabilities & caps) {
    const size_t row_limit = ggml_sycl_mxfp4_grouped_dpas_row_list_limit(caps);
    return row_limit >= GGML_SYCL_MXFP4_MOE_XMX_N &&
           xmx_capabilities_match_int8_tile(caps, GGML_SYCL_MXFP4_MOE_XMX_M, GGML_SYCL_MXFP4_MOE_XMX_N,
                                            GGML_SYCL_MXFP4_MOE_XMX_K) &&
           xmx_capabilities_support_sub_group(caps, GGML_SYCL_MXFP4_MOE_XMX_SG);
}

static inline mxfp4_grouped_dpas_occupancy_decision ggml_sycl_select_mxfp4_grouped_dpas_occupancy(
    const XMXCapabilities & caps,
    const int32_t *         rows_per_group,
    size_t                  n_groups,
    size_t                  max_total_rows = 0) {
    mxfp4_grouped_dpas_occupancy_decision d{};
    d.row_tile       = caps.N;
    d.max_total_rows = max_total_rows;

    if (caps.N == 0) {
        d.reason = "capability";
        return d;
    }
    if (!rows_per_group || n_groups == 0) {
        d.reason = "groups";
        return d;
    }

    for (size_t i = 0; i < n_groups; ++i) {
        const int32_t rows_i = rows_per_group[i];
        if (rows_i <= 0) {
            continue;
        }
        const size_t rows = static_cast<size_t>(rows_i);
        d.active_groups++;
        d.total_rows += rows;
        d.max_rows          = std::max(d.max_rows, rows);
        const size_t chunks = (rows + caps.N - 1) / caps.N;
        d.chunks += chunks;
        d.padded_rows += chunks * caps.N;
    }

    if (d.active_groups == 0 || d.total_rows == 0) {
        d.reason = "groups";
        return d;
    }
    if (max_total_rows > 0 && d.total_rows > max_total_rows) {
        d.reason = "kernel-row-limit";
        return d;
    }
    if (d.max_rows < caps.N) {
        d.reason = "rows-per-expert";
        return d;
    }
    if (d.padded_rows * d.min_util_num > d.total_rows * d.min_util_den) {
        d.reason = "occupancy";
        return d;
    }

    d.dispatch_ready = true;
    d.reason         = "ok";
    return d;
}

static inline mxfp4_grouped_dpas_decision ggml_sycl_select_mxfp4_grouped_dpas(const XMXCapabilities & caps,
                                                                              int64_t                 in_dim,
                                                                              int64_t                 out_dim,
                                                                              size_t                  grouped_rows,
                                                                              layout_mode             layout,
                                                                              bool local_device_resident) {
    mxfp4_grouped_dpas_decision d{};
    d.rows        = grouped_rows;
    d.required_sg = GGML_SYCL_MXFP4_MOE_XMX_SG;
    d.caps_m      = caps.M;
    d.caps_n      = caps.N;
    d.caps_k      = caps.K;
    d.row_tile    = caps.N;

    if (!local_device_resident) {
        d.reason = "residency";
        return d;
    }
    if (in_dim <= 0 || out_dim <= 0 || caps.M == 0 || caps.N == 0 || caps.K == 0) {
        d.reason = "shape";
        return d;
    }
    if ((in_dim % static_cast<int64_t>(caps.K)) != 0 || (out_dim % static_cast<int64_t>(caps.M)) != 0) {
        d.reason = "shape";
        return d;
    }
    if (!xmx_capabilities_match_int8_tile(caps, GGML_SYCL_MXFP4_MOE_XMX_M, GGML_SYCL_MXFP4_MOE_XMX_N,
                                          GGML_SYCL_MXFP4_MOE_XMX_K)) {
        d.reason = "capability";
        return d;
    }
    if (!xmx_capabilities_support_sub_group(caps, GGML_SYCL_MXFP4_MOE_XMX_SG)) {
        d.reason = "subgroup";
        return d;
    }
    if (grouped_rows < caps.N) {
        d.reason = "rows";
        return d;
    }

    d.shape_eligible = true;
    d.n_tile_repeat  = grouped_rows >= 4 * caps.N ? 2 : 1;
    d.reason         = "layout-not-materialized";
    if (layout == GGML_LAYOUT_MXFP4_DPAS || layout == GGML_LAYOUT_XMX_TILED ||
        layout == GGML_LAYOUT_XMX_TILED_BUNDLE4 || layout == GGML_LAYOUT_MXFP4_I8) {
        d.layout_ready = true;
        d.reason       = layout == GGML_LAYOUT_MXFP4_DPAS            ? "layout-ready" :
                         layout == GGML_LAYOUT_XMX_TILED            ? "layout-ready-xmx-tiled" :
                         layout == GGML_LAYOUT_XMX_TILED_BUNDLE4    ? "layout-ready-xmx-tiled-bundle4" :
                                                                       "layout-ready-i8";
    }
    return d;
}

// llama.cpp-dboi: first-class route policy for the oneDNN-batched MoE PP
// executor (try_pp_onednn_f16_batched, ggml-sycl.cpp). When selected,
// three things follow from this one predicate: (a) the layout chokepoint below
// keeps MXFP4 MoE weights on SOA instead of promoting to XMX_TILED, so the
// single planned layout is one the batched executor can consume (the
// graph-layout selector's XMX_TILED completeness probes then fail on their own
// and demote to SOA without a second policy site); (b) the fused pair-GLU PP
// executor declines admission so dispatch reaches the batched call site; (c)
// the batched executor itself is enabled.
//
// llama.cpp-iikr: OWNER RULING (2026-08-25, ticket comment c-mnd7) FLIPPED
// this to default-ON on BOTH cards. The interleaved per-card A/B this
// comment used to say was pending is done: the o3h1 chain
// (llama.cpp-o3h1, 9c16dc878..4f3b70d75) made a genuinely clean-host
// certification possible for the first time, and on a clean host the
// DEFAULT (non-batched) arm collapses to ~130 pp512 (B50) / ~515 (B70) --
// the old ~894/~1415 baselines this decision used to compare against were
// themselves measured with codescout's embedder secretly resident on the
// B50 (the exact masking bug class o3h1 fixed, recurring one layer up;
// default-route collapse filed separately as llama.cpp-9klr, P2, NOT
// fixed by this flip). Against that same clean host, the batched arm
// certifies B50 pp512=871.43±15.59 tg128=33.68±0.16 (best-ever tg) and
// B70 pp512=1730.68±31.40 tg128=40.85±1.15 -- a 6.7x win over today's
// actual (collapsed) default, on both cards, not just one. There is no
// longer a per-card split to thread a device identity through.
// GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED=0 opts out (matches this file's
// other default-ON flags, e.g. ggml_sycl_onednn_pp_enabled() in
// ggml-sycl.cpp); any other value, or the var unset, stays on the batched
// route.
static inline bool ggml_sycl_moe_pp_onednn_batched_route_selected() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// GGML_SYCL_MOE_PP_ONEDNN_F16=0 turns the batched executor off, both its arms, and the MXFP4 per-expert f16 staging
// fallback with it; unset or any other value keeps them on. It used to be read inside the dispatch alone, so with it at
// 0 the claim predicate still took ops the executor then declined. The executor's support helper now asks it as well
// (ggml_sycl_moe_pp_batched_takes_layout), so the claim and the capability query both see the executor off
// (llama.cpp-348c).
static inline bool ggml_sycl_moe_pp_onednn_f16_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_MOE_PP_ONEDNN_F16");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// llama.cpp-348c: the batched executor's f16 arm takes every expert type with an AOS dequant-to-f16 kernel
// (moe_pp_batched_f16_supports_layout, moe-mmvq-tables.hpp), not only MXFP4. GGML_SYCL_MOE_PP_F16_BATCHED_AOS=0
// restricts it to MXFP4 again, at the claim and at dispatch; unset or any other value keeps it on. Read once, like
// the route knob above. The name is spelled once, here: the accessor reads it and its sycl_env_settings[] row in
// ggml_check_sycl() names it, so the non-default settings report can name the knob.
static constexpr const char * GGML_SYCL_MOE_PP_F16_BATCHED_AOS_ENV = "GGML_SYCL_MOE_PP_F16_BATCHED_AOS";

static inline bool ggml_sycl_moe_pp_f16_batched_aos_enabled() {
    static const bool aos_enabled = [] {
        const char * env = std::getenv(GGML_SYCL_MOE_PP_F16_BATCHED_AOS_ENV);
        return env == nullptr || std::atoi(env) != 0;
    }();
    return aos_enabled;
}

// llama.cpp-348c: a debugging cap on the experts one group of the batched executor's f16 arm dequantizes into its
// buffer of the planned weight slot (moe_pp_batched_f16_plan_groups, moe-mmvq-tables.hpp). Unset or 0 leaves the
// slot's own fit. A count from 1 to 1024 caps each group at that many experts, so a test can force several groups on
// a shape whose slot holds more. Anything else warns once and is ignored. Read once; spelled once, here, for the
// accessor and its sycl_env_settings[] row.
static constexpr const char * GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX_ENV = "GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX";

static inline size_t ggml_sycl_moe_pp_f16_group_experts_max() {
    static const size_t group_max = [] {
        const char * env = std::getenv(GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX_ENV);
        if (env == nullptr || env[0] == '\0') {
            return size_t(0);
        }
        char *     end   = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || (value != 0 && (value < 1 || value > 1024))) {
            GGML_LOG_WARN("[PP-MOE] %s=%s is not a count from 1 to 1024; ignoring it\n",
                          GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX_ENV, env);
            return size_t(0);
        }
        return static_cast<size_t>(value);
    }();
    return group_max;
}

// llama.cpp-ny6i: a debugging knob that forces one prompt layer off the batched executor, so a gate can prove the
// hybrid fallback on a layer the executor would claim. The stream phase's begin_layer turns that layer's decision to
// CPU with reason "declined" (moe_stream_layer_declined, moe-stream-plan.hpp); executor_claims then answers false and
// the layer runs the hybrid path. Unset or empty is -1, no layer. A layer from 0 to
// GGML_SYCL_MOE_EXEC_DECLINE_LAYER_MAX is that layer. Anything else warns once and is ignored. Read once; spelled
// once, here, for the accessor and its sycl_env_settings[] row.
static constexpr const char * GGML_SYCL_MOE_EXEC_DECLINE_LAYER_ENV = "GGML_SYCL_MOE_EXEC_DECLINE_LAYER";
// The highest layer the decision log can record: moe_exec_decision_log::MAX_LAYERS - 1 (moe-exec-policy.hpp), which
// moe-stream-plan.cpp, a TU that sees both, static_asserts.
static constexpr int          GGML_SYCL_MOE_EXEC_DECLINE_LAYER_MAX = 511;

static inline int ggml_sycl_moe_exec_decline_layer() {
    static const int decline_layer = [] {
        const char * env = std::getenv(GGML_SYCL_MOE_EXEC_DECLINE_LAYER_ENV);
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        char *     end   = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || value < 0 || value > GGML_SYCL_MOE_EXEC_DECLINE_LAYER_MAX) {
            GGML_LOG_WARN("[MOE-EXEC] %s=%s is not a layer from 0 to %d; ignoring it\n",
                          GGML_SYCL_MOE_EXEC_DECLINE_LAYER_ENV, env, GGML_SYCL_MOE_EXEC_DECLINE_LAYER_MAX);
            return -1;
        }
        return static_cast<int>(value);
    }();
    return decline_layer;
}

static inline mxfp4_moe_layout_decision ggml_sycl_select_mxfp4_moe_layout(const XMXCapabilities & caps,
                                                                          int64_t                 in_dim,
                                                                          int64_t                 out_dim,
                                                                          int64_t                 n_experts,
                                                                          bool                    device_resident,
                                                                          bool tiled_kernel_validated) {
    mxfp4_moe_layout_decision d{};
    d.layout = GGML_LAYOUT_AOS;

    if (in_dim <= 0 || out_dim <= 0 || n_experts <= 0) {
        d.reason = "shape-empty";
        return d;
    }
    if ((in_dim % QK_MXFP4) != 0) {
        d.reason = "mxfp4-block-alignment";
        return d;
    }
    if (!device_resident) {
        d.reason = "host-resident-aos";
        return d;
    }

    const bool coalesced_ok = ggml_sycl_mxfp4_moe_coalesced_shape_ok(in_dim);
    d.layout                = coalesced_ok ? GGML_LAYOUT_COALESCED : GGML_LAYOUT_SOA;

    if (!caps.supported || !caps.supports_int8) {
        d.reason = coalesced_ok ? "no-xmx-coalesced" : "no-xmx-soa";
        return d;
    }
    if (!xmx_capabilities_match_int8_tile(caps, GGML_SYCL_MXFP4_MOE_XMX_M, GGML_SYCL_MXFP4_MOE_XMX_N,
                                          GGML_SYCL_MXFP4_MOE_XMX_K)) {
        d.reason = "kernel-tile-shape";
        return d;
    }
    if (!xmx_capabilities_support_sub_group(caps, GGML_SYCL_MXFP4_MOE_XMX_SG)) {
        d.reason = "subgroup";
        return d;
    }
    if (caps.optimal_tiles_n <= 0) {
        d.reason = "tile-config";
        return d;
    }

    const size_t tile_n_total       = caps.N * static_cast<size_t>(caps.optimal_tiles_n);
    const size_t token_tile_bytes   = caps.M * caps.K * sizeof(int8_t);
    const size_t weight_q_bytes     = tile_n_total * caps.K / 2;
    const size_t weight_scale_bytes = tile_n_total;
    d.required_slm                  = 16 + token_tile_bytes + weight_q_bytes + weight_scale_bytes;
    if (caps.slm_size > 0 && d.required_slm > caps.slm_size) {
        d.reason = "slm-budget";
        return d;
    }

    d.tiled_eligible = true;
    d.tile_n_total   = static_cast<int64_t>(tile_n_total);
    d.tile_k         = static_cast<int64_t>(caps.K);

    if (!tiled_kernel_validated) {
        d.layout = GGML_LAYOUT_SOA;
        d.reason = "xmx-tiled-not-validated-shared-soa";
        return d;
    }

    // llama.cpp-1tjn (Option T, perf-recovery track B, 2026-08-21): this
    // chokepoint is a single per-weight, planning-time decision shared by PP
    // and decode ("one layout per weight") -- it has no caller/ne12 identity
    // to scope a demotion to PP only. The llama.cpp-dboi policy used to hold
    // gate/up on SOA here whenever its route policy was selected, so the PP
    // batched executor could consume SOA primaries; measured 2026-08-21, that
    // left decode's XMX_TILED-only DPAS kernel structurally unreachable
    // (used_xmx_tiled_dpas, mmvq.cpp) -- gate/up+GLU regressed from 12.26 to
    // 18.3+ ms/token. The one SOA-native alternative (used_direct_xmx,
    // mmvq.cpp, wired via moe_layer_direct_xmx_check_role in ggml-sycl.cpp)
    // was measured as a 2x regression on its own (25.8 ms/token) -- dead by
    // measurement, not a fix. Gate/up therefore returns to the default
    // XMX_TILED materialization unconditionally; the policy no longer touches
    // this decision. The policy predicate itself (ggml_sycl_moe_pp_onednn_
    // batched_route_selected()) remains live for PP dispatch steering and the
    // unified-cache down-i8 early-out (down stays SOA under the policy --
    // deliberate, its decode delta is ~1 ms/token, tracked separately). The
    // PP-batched executor temporarily loses its SOA gate/up primaries until
    // track C's tiled-to-WOQ repack lands; that regression window is accepted
    // and tracked there, not reopened here.
    d.layout         = GGML_LAYOUT_XMX_TILED;
    d.reason         = "xmx-tiled-capability-shape-residency";
    d.tiled_selected = true;
    return d;
}

struct moe_device_policy {
    int    device_id           = -1;
    size_t total_vram          = 0;
    size_t free_vram_at_init   = 0;
    size_t max_alloc_size      = 0;
    size_t safe_max_alloc_size = 0;
    size_t vram_budget         = 0;
    size_t weight_budget       = 0;
    size_t arena_total         = 0;
    size_t arena_scratch       = 0;
    size_t arena_runtime       = 0;
    size_t arena_onednn        = 0;

    XMXCapabilities caps{};

    bool xmx_int8_candidate   = false;
    bool xmx_fp16_candidate   = false;
    bool onednn_candidate     = false;
    bool cpu_island_candidate = false;
    bool direct_xmx_candidate = false;

    mxfp4_moe_layout_decision mxfp4_device_layout{};
    const char *              device_executor = "unavailable";
    const char *              executor_reason = "unset";
    const char *              host_executor   = "unavailable";
    const char *              host_reason     = "unset";
};

static inline moe_device_policy ggml_sycl_make_moe_device_policy(const XMXCapabilities & caps,
                                                                 int                     device_id,
                                                                 size_t                  total_vram,
                                                                 size_t                  free_vram_at_init,
                                                                 size_t                  max_alloc_size,
                                                                 size_t                  safe_max_alloc_size,
                                                                 size_t                  vram_budget,
                                                                 size_t                  weight_budget,
                                                                 size_t                  arena_total,
                                                                 size_t                  arena_scratch,
                                                                 size_t                  arena_runtime,
                                                                 size_t                  arena_onednn,
                                                                 int64_t                 in_dim,
                                                                 int64_t                 out_dim,
                                                                 int64_t                 n_experts,
                                                                 bool                    device_resident,
                                                                 bool                    tiled_kernel_validated) {
    moe_device_policy p{};
    p.device_id           = device_id;
    p.total_vram          = total_vram;
    p.free_vram_at_init   = free_vram_at_init;
    p.max_alloc_size      = max_alloc_size;
    p.safe_max_alloc_size = safe_max_alloc_size;
    p.vram_budget         = vram_budget;
    p.weight_budget       = weight_budget;
    p.arena_total         = arena_total;
    p.arena_scratch       = arena_scratch;
    p.arena_runtime       = arena_runtime;
    p.arena_onednn        = arena_onednn;
    p.caps                = caps;

    p.xmx_int8_candidate = xmx_capabilities_match_int8_tile(caps, GGML_SYCL_MXFP4_MOE_XMX_M, GGML_SYCL_MXFP4_MOE_XMX_N,
                                                            GGML_SYCL_MXFP4_MOE_XMX_K) &&
                           xmx_capabilities_support_sub_group(caps, GGML_SYCL_MXFP4_MOE_XMX_SG);
    p.xmx_fp16_candidate   = caps.supported && caps.supports_fp16 && caps.supports_fp16_type;
    p.onednn_candidate     = caps.supports_usm_device && caps.supports_fp16_type;
    p.cpu_island_candidate = caps.supports_usm_host;

    p.mxfp4_device_layout =
        ggml_sycl_select_mxfp4_moe_layout(caps, in_dim, out_dim, n_experts, device_resident, tiled_kernel_validated);
    p.direct_xmx_candidate = p.mxfp4_device_layout.tiled_eligible || p.xmx_int8_candidate;

    const bool shape_known = in_dim > 0 && out_dim > 0 && n_experts > 0;
    if (!shape_known) {
        p.device_executor = p.xmx_int8_candidate ? "shape-deferred-xmx" : "shape-deferred";
        p.executor_reason = "shape-deferred";
    } else if (!device_resident) {
        p.device_executor = "cpu-island";
        p.executor_reason = "host-resident";
    } else if (p.mxfp4_device_layout.layout == GGML_LAYOUT_XMX_TILED) {
        p.device_executor = "xmx-tiled";
        p.executor_reason = p.mxfp4_device_layout.reason;
    } else if (p.xmx_int8_candidate && (p.mxfp4_device_layout.layout == GGML_LAYOUT_SOA ||
                                        p.mxfp4_device_layout.layout == GGML_LAYOUT_COALESCED)) {
        p.device_executor = "xmx-mmvq";
        p.executor_reason = p.mxfp4_device_layout.reason;
    } else if (p.mxfp4_device_layout.layout == GGML_LAYOUT_SOA ||
               p.mxfp4_device_layout.layout == GGML_LAYOUT_COALESCED) {
        p.device_executor = "mmvq";
        p.executor_reason = p.mxfp4_device_layout.reason;
    } else if (p.cpu_island_candidate) {
        p.device_executor = "cpu-island";
        p.executor_reason = p.mxfp4_device_layout.reason;
    } else {
        p.device_executor = "unavailable";
        p.executor_reason = p.mxfp4_device_layout.reason;
    }

    if (p.cpu_island_candidate) {
        p.host_executor = "cpu-island";
        p.host_reason   = "usm-host";
    } else {
        p.host_executor = "unavailable";
        p.host_reason   = "no-usm-host";
    }

    return p;
}

XMXCapabilities query_xmx_capabilities(sycl::device & dev);

struct sycl_device_info {
    int             cc;   // compute capability
    int             nsm;  // number of streaming multiprocessors (CUDA) maps to the maximum
                          // number of compute units on a SYCL device.
    // size_t  smpb;               // max. shared memory per block
    size_t          smpbo;                // max. shared memory per block (with opt-in)
    bool            vmm;                  // virtual memory support
    size_t          total_vram;
    size_t          free_vram_at_init;    // free VRAM before alloc probe (L0 pool-clean)
    size_t          max_alloc_size;       // device-reported max allocation size
    size_t          safe_max_alloc_size;  // probed safe allocation size
    //sycl_hw_info hw_info;     \\ device id and aarch, currently not used
    // Integrated GPU: `global_mem_size` reports the SAME physical RAM the
    // host and every other allocator on the box use, not dedicated VRAM
    // (see llama.cpp-403s: an Arrow Lake-S iGPU reporting 231.7 GB of
    // "global memory" drove a ~180 GB TTM-shmem arena reservation for a
    // 19 MB model). Budget computations must consult this before taking a
    // percentage of `total_vram`/`global_mem_size` for such a device.
    bool            host_unified_memory  = false;
    // True only when the host_unified_memory query above returned. A device
    // whose query throws is "not known", not "discrete": mmap_support (the
    // caps restore of llama.cpp-5efe C1) requires it, so an iGPU whose query
    // throws does not advertise mmap. The VRAM budget keeps reading
    // host_unified_memory alone, with its existing treat-as-discrete default.
    bool            host_unified_known   = false;
    bool            supports_soa_reorder = false;  // Device capability: can use SoA weight layout
    XMXCapabilities xmx_caps;                      // XMX matrix engine capabilities (queried at init)
    char            device_name[256] = { 0 };      // Device name for GPU family detection
    // llama.cpp-7n6n: SYCL driver version string, queried at the same init
    // site as device_name above but previously only printed
    // (print_device_detail()'s startup table) and discarded. Stored here so
    // the persisted auto n_ubatch tuning cache can compose a device key that
    // invalidates itself across a driver upgrade (sanitize_device_name(name)
    // + "@" + driver_version -- no PCI id, which moves across boots on this
    // host).
    char            driver_version[64] = { 0 };
    // llama.cpp-zujy: the pinned host-to-device rate, GB/s, that ggml_sycl_measure_h2d_pinned fills once per device (a
    // probe, the tuning cache, or the seed). 0 means "not resolved yet"; h2d_probed is true for a measured or stored
    // rate and false for the seed. The three H2D fields are written at a load's outermost exit, and
    // moe_stream_phase::weigh reads two of them (h2d_pinned_gbps, h2d_probed) on any computing thread, so all three
    // are only touched under g_sycl_h2d_pinned_mutex (ggml-sycl.cpp): read the rate through ggml_sycl_h2d_probed_gbps,
    // never directly (llama.cpp-kp1l).
    double          h2d_pinned_gbps    = 0.0;
    bool            h2d_probed         = false;
    // The retry outcomes the H2D probe has already logged for this device, one bit per h2d_probe_outcome, so a device
    // that stays unresolved (zones not configured yet) logs each reason once per process, not at every load.
    uint32_t        h2d_retry_logged   = 0;
};

struct sycl_peer_link_info {
    bool     valid                   = false;
    int      src_device              = -1;
    int      dst_device              = -1;
    bool     same_device             = false;
    bool     same_backend            = false;
    bool     same_platform           = false;
    bool     same_sycl_context       = false;
    bool     level_zero              = false;
    bool     l0_peer_query_supported = false;
    bool     l0_can_access_peer      = false;
    uint32_t l0_p2p_flags            = 0;
    bool     host_bounce_measured    = false;
    bool     direct_copy_measured    = false;
    size_t   measured_bytes          = 0;
    double   host_bounce_us          = 0.0;
    double   host_bounce_gbps        = 0.0;
    double   host_bounce_d2h_us      = 0.0;
    double   host_bounce_h2d_us      = 0.0;
    double   direct_copy_us          = 0.0;
    double   direct_copy_gbps        = 0.0;
    char     preferred_transfer[32]  = { 0 };
    char     unsupported_reason[64]  = { 0 };
};

struct ggml_sycl_device_info {
    int device_count    = 0;  // GPUs visible to scheduler (may be reduced to 1)
    int total_gpu_count = 0;  // Total physical GPUs (before scheduler hiding)

    sycl_device_info    devices[GGML_SYCL_MAX_DEVICES]                           = {};
    sycl_peer_link_info peer_links[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_DEVICES] = {};

    std::array<float, GGML_SYCL_MAX_DEVICES> default_tensor_split = {};

    int max_work_group_sizes[GGML_SYCL_MAX_DEVICES] = { 0 };

    // Full GPU-to-dpct index map (saved BEFORE scheduler hiding).
    // gpu_dpct_ids[i] = dpct device index for logical GPU i.
    // When scheduler hiding reduces device_map to [0], secondary GPUs
    // are still accessible via dpct::dev_mgr::instance().get_device(gpu_dpct_ids[i]).
    int gpu_dpct_ids[GGML_SYCL_MAX_DEVICES] = { 0 };

    // Host pinned memory limit (probed at init, driver has per-allocation limit)
    size_t host_max_alloc_size = 0;

    // CPU device for data-local compute (host-tier weight layers)
    bool          has_cpu_device = false;
    sycl::queue * cpu_queue      = nullptr;  // OpenCL CPU queue (owned, allocated with new)
};

const ggml_sycl_device_info & ggml_sycl_info();
// The device's probed pinned H2D rate in GB/s, 0 while unresolved or when it keeps the seed. Thread-safe against the
// load-time probe that writes it (llama.cpp-kp1l).
double                        ggml_sycl_h2d_probed_gbps(int device);
size_t                        ggml_sycl_get_safe_max_alloc_size(int device);
size_t                        ggml_sycl_get_free_vram_at_init(int device);
size_t                        ggml_sycl_get_host_max_alloc_size();
const sycl_peer_link_info *   ggml_sycl_get_peer_link_info(int src_device, int dst_device);
void                          ggml_sycl_dump_peer_link_info();
// Whether the placement plan for the registered model spans every physical GPU. Same predicate the planner asks.
bool                          ggml_sycl_multi_device_plan_for_loaded_model();

#if defined(GGML_SYCL_PRIVATE_TESTING)
namespace ggml_sycl {
bool test_sycl_info_override_active();
}
#endif

// Access a device by logical GPU index using the full (pre-scheduler-hiding) map.
// ggml_sycl_get_device() uses the same full map for GPU logical IDs; this helper
// is useful during initialization and in paths that need the saved map explicitly.
inline dpct::device_ext & ggml_sycl_get_gpu_device(int gpu_index) {
    const auto & info = ggml_sycl_info();
    GGML_ASSERT(gpu_index >= 0 && gpu_index < info.total_gpu_count);
    return dpct::dev_mgr::instance().get_device(info.gpu_dpct_ids[gpu_index]);
}

// CPU offload: route host-resident tensor compute to a CPU SYCL device.
// Off by default; set GGML_SYCL_CPU_OFFLOAD=1 to enable.
inline bool ggml_sycl_cpu_offload_enabled() {
    static bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_CPU_OFFLOAD");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return enabled;
}

inline bool ggml_sycl_cpu_offload_async_enabled() {
    static bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_CPU_OFFLOAD_ASYNC");
        if (!env) {
            return true;
        }
        return std::atoi(env) != 0;
    }();
    return enabled;
}

inline bool ggml_sycl_host_task_stable_for_queue(const sycl::queue & q) {
    const auto & info = ggml_sycl_info();
    if (!info.cpu_queue) {
        return true;
    }
    try {
        const sycl::backend queue_backend = q.get_backend();
        const sycl::backend cpu_backend   = info.cpu_queue->get_backend();
        // Mixed L0 (GPU) + OpenCL (CPU) can crash in host_task scheduler cleanup.
        if (queue_backend == sycl::backend::ext_oneapi_level_zero && cpu_backend == sycl::backend::opencl) {
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

// CPU offload: query whether CPU SYCL device is available for data-local compute
bool          ggml_sycl_cpu_offload_available();
sycl::queue * ggml_sycl_get_cpu_queue();

// CPU dispatch buffer pool: pre-allocated quantization buffers to eliminate per-token resize()
// struct cpu_dispatch_buffers lives in cpu-dispatch-buffers.hpp (pure std, host-testable).

// Per-thread buffer pool for CPU dispatch quantization
// Declared here, defined in cpu-dispatch.cpp to avoid ODR violations
extern thread_local cpu_dispatch_buffers g_cpu_dispatch_buffers;

// Initialize CPU dispatch buffers at model load time
void ggml_sycl_cpu_dispatch_buffers_init();

// Forward declaration — defined later in this header after MoE helpers.
inline bool is_coalesced_supported(ggml_type type);

struct layout_policy {
    static layout_mode get_optimal(ggml_type qtype, tensor_usage usage, int device_id = -1) {
        bool xmx_supported = true;
        if (device_id >= 0 && device_id < ggml_sycl_info().device_count) {
            const auto & caps = ggml_sycl_info().devices[device_id].xmx_caps;
            xmx_supported     = caps.supported && caps.supports_int8;
        }

        // MoE experts: pick the layout required by the preferred kernel.
        if (usage == tensor_usage::MOE_EXPERT_WEIGHT) {
            if (xmx_supported && (qtype == GGML_TYPE_Q8_0 || qtype == GGML_TYPE_MXFP4)) {
                // SOA is the conservative GPU MoE layout: it is accepted by
                // the XMX fused path and by the MMVQ fallback. XMX_TILED is
                // selected only by the tensor-aware planner once the tiled
                // execution path is validated for that shape/device.
                return GGML_LAYOUT_SOA;
            }
            if (qtype == GGML_TYPE_MXFP4) {
                return GGML_LAYOUT_COALESCED;
            }
            // Without XMX, Q4_0 and Q8_0 experts are AoS. Q4_0's MMVQ _id kernel is AoS-only; Q8_0 has an
            // SOA one too (the branch above relies on it), so its AoS here is a placement choice, not a kernel limit.
            if (qtype == GGML_TYPE_Q4_0 || qtype == GGML_TYPE_Q8_0) {
                return GGML_LAYOUT_AOS;
            }
        }

        // Q4_K kernels are AoS-only today (MMQ), so keep AoS canonical.
        if (qtype == GGML_TYPE_Q4_K) {
            return GGML_LAYOUT_AOS;
        }

        // Attention/FFN weights: COALESCED for best TG performance (tile-based warp-aligned access),
        // except Q8_0, whose default is SOA (q8-dense-layout-rule.hpp).
        // Types that don't support coalesced fall through to the default path below (SOA when the type has
        // an AOS->SOA reorder, AOS otherwise).
        //
        // Phase E (XMX-RESIZE): when GGML_SYCL_SKIP_ONEDNN_Q4_0=1 is set, Q4_0 PP
        // is routed through the unified XMX kernel which expects SOA or AOS weights
        // (no COALESCED support). Force SOA for Q4_0 ATTENTION/FFN weights so the
        // unified kernel dispatch guard at ggml-sycl.cpp:31236 does not skip them.
        // TG path still works via MMVQ/DMMV SOA kernels (~77 t/s, slightly under
        // COALESCED's 81 t/s — acceptable cost for unlocking unified XMX PP).
        // This reads GGML_SYCL_SKIP_ONEDNN_Q4_0 for a LAYOUT question and is not the PP admission's term: the
        // admission (ggml_sycl_onednn_pp_type_admitted, ggml-sycl.cpp) is "enabled && !skip", this is the knob alone,
        // so with GGML_SYCL_ONEDNN_PP=0 and no skip the admission refuses and the layout is untouched. The opt-in
        // stays one variable parsed the same way at both sites (non-zero integer).
        static int skip_onednn_q4_0_cached = -1;
        if (skip_onednn_q4_0_cached < 0) {
            const char * env        = std::getenv("GGML_SYCL_SKIP_ONEDNN_Q4_0");
            skip_onednn_q4_0_cached = (env && std::atoi(env) != 0) ? 1 : 0;
        }
        // llama.cpp-e3xj (2026-08-19): Q8_0 dense projections (ATTENTION/FFN/
        // OUTPUT weights) were unconditionally COALESCED, but
        // pick_kernel_for_layout's COALESCED case (ggml-sycl.cpp) has no
        // oneDNN arm -- a COALESCED batch always lands on MMQ_COALESCED
        // (measured ~3 TFLOPS) instead of the oneDNN jit:gemm arm that AOS
        // batches unlock for PP (~3x faster; see pick_kernel_for_layout's
        // ONEDNN_AOS comment). Route Q8_0 dense weights AOS instead so PP
        // reaches that arm; TG moves from DMMV/MMVQ_COALESCED to MMVQ_AOS.
        // The owner single-layout rule means this one layout must serve both
        // axes. MEASURED 2026-08-20 (llama.cpp-e3xj C25/C26): AOS is worth
        // +38% B70 pp512 (847->1160) but COSTS -34% B50 tg128 (32.1->21.3) --
        // MMVQ_AOS at batch=1 is far slower than the coalesced TG kernel, so
        // AOS FAILS the all-consumers rule and the default is OFF. Set
        // GGML_SYCL_Q8_DENSE_AOS=1 only for PP-dominated workloads that
        // accept the TG loss. The layout-neutral way to recapture the PP win
        // is an oneDNN arm that dequants from COALESCED (tracked on e3xj).
        static int q8_dense_aos_cached = -1;
        if (q8_dense_aos_cached < 0) {
            const char * env    = std::getenv("GGML_SYCL_Q8_DENSE_AOS");
            q8_dense_aos_cached = (env && std::atoi(env) != 0) ? 1 : 0;  // Default OFF (TG regression)
        }
        // Q8_0 dense projections (ATTENTION/FFN/OUTPUT) are SOA at every row width
        // unless GGML_SYCL_Q8_DENSE_LAYOUT=coalesced (q8-dense-layout-rule.hpp): the
        // oneDNN WoQ-int8 PP arm reads the stored int8 plane, and TG runs the
        // DMMV/MMVQ q8_0_soa kernels, so one layout serves both. This function has
        // no row width; the opt-out's demotion of a misaligned row happens in the
        // callers. GGML_SYCL_Q8_DENSE_AOS=1 is checked first and wins.
        const bool q8_dense_soa = ggml_sycl_q8_dense_soa_default();
        if (usage == tensor_usage::ATTENTION_WEIGHT || usage == tensor_usage::FFN_WEIGHT) {
            if (skip_onednn_q4_0_cached && qtype == GGML_TYPE_Q4_0) {
                return GGML_LAYOUT_SOA;
            }
            if (qtype == GGML_TYPE_Q8_0 && q8_dense_aos_cached) {
                return GGML_LAYOUT_AOS;
            }
            if (qtype == GGML_TYPE_Q8_0 && q8_dense_soa) {
                return GGML_LAYOUT_SOA;
            }
            if (is_coalesced_supported(qtype)) {
                return GGML_LAYOUT_COALESCED;
            }
        }

        // Output projection weights are consumed by MUL_MAT in decode; keep
        // them on matmul-optimized layouts instead of embedding-safe layouts.
        if (usage == tensor_usage::OUTPUT_WEIGHT) {
            if (qtype == GGML_TYPE_Q8_0 && q8_dense_aos_cached) {
                return GGML_LAYOUT_AOS;
            }
            if (qtype == GGML_TYPE_Q8_0 && q8_dense_soa) {
                return GGML_LAYOUT_SOA;
            }
            if (qtype == GGML_TYPE_Q8_0 && is_coalesced_supported(qtype)) {
                return GGML_LAYOUT_COALESCED;
            }
            // SOA only where the fill has a reorder for the type (soa-reorder-types.hpp); the runtime
            // clamps every other quantized type to AOS, so planning SOA for it plans a layout nothing
            // materializes (llama.cpp-76os).
            if (ggml_is_quantized(qtype)) {
                return ggml_sycl_soa_reorder_supported_type(qtype) ? GGML_LAYOUT_SOA : GGML_LAYOUT_AOS;
            }
        }

        // Embedding weights are consumed by GET_ROWS row gather, and getrows.cpp
        // has a dedicated gather kernel per layout for Q8_0
        // (get_rows_sycl_reorder for SOA, get_rows_q8_0_coalesced_sycl for
        // COALESCED), so AOS is no longer a GET_ROWS requirement for Q8_0.
        //
        // llama.cpp-os8k: forcing AOS here was a silent floor on a TIED output
        // head -- gemma4's output projection is the same "token_embd.weight"
        // tensor, and a name-keyed classifier resolves it EMBEDDING at the
        // MUL_MAT call site too. Measured on a B70 (gemma4-E4B-it Q8_0, tg64):
        // that head ran mulmat.mmvq.q8_0_aos at 3.49x its bandwidth floor while
        // every other Q8_0 weight ran COALESCED at floor. Route Q8_0 EMBEDDING
        // through the same is_coalesced_supported() gate the other branches use.
        //
        // SCOPE: this rule keys on (usage, type), not on tiedness -- EVERY
        // Q8_0 model's token_embd.weight leaves AOS under it (Mistral Q8_0's
        // K=4096 table lands COALESCED; gemma4's K=2560 head lands SOA via the
        // tile-alignment net in ggml_sycl_adjust_layout_for_tensor). Other
        // EMBEDDING-classified names (per_layer_token_embd) are pinned back to
        // AOS at that adjust site by ggml_sycl_is_canonical_tied_embedding_name.
        // Q4_0/Q6_K embedding tables keep their prior AOS behavior pending the
        // same kind of measurement this one got.
        if (usage == tensor_usage::EMBEDDING) {
            if (qtype == GGML_TYPE_Q8_0 && q8_dense_aos_cached) {
                return GGML_LAYOUT_AOS;
            }
            if (qtype == GGML_TYPE_Q8_0 && is_coalesced_supported(qtype)) {
                return GGML_LAYOUT_COALESCED;
            }
            if (ggml_is_quantized(qtype)) {
                return GGML_LAYOUT_AOS;
            }
        }

        if (!ggml_is_quantized(qtype)) {
            return GGML_LAYOUT_AOS;
        }

        // Default: SOA where the type has an AOS->SOA reorder, AOS otherwise. This default used to say
        // "SOA is safe for all quantized types", which planned SOA for IQ*/Q2_0 expert weights while
        // ggml_sycl_adjust_layout_for_tensor clamped them to AOS (llama.cpp-76os).
        return ggml_sycl_soa_reorder_supported_type(qtype) ? GGML_LAYOUT_SOA : GGML_LAYOUT_AOS;
    }

    static layout_mode get_with_override(ggml_type qtype, tensor_usage usage, int device_id = -1) {
        // Unified kernel requires AoS layout for supported types (Q4_0 today).
        // It performs reordering internally, so pre-reordering here would
        // double-transform the weights and corrupt results.
        // However, GGML_SYCL_UNIFIED_SOA=1 allows pre-reordering for DMMV SoA path.
        static int unified_dispatch_enabled  = -1;
        static int unified_soa_enabled       = -1;
        static int persistent_tg_soa_enabled = -1;
        if (unified_dispatch_enabled < 0) {
            const char * env         = std::getenv("GGML_SYCL_UNIFIED_DISPATCH");
            // Default unified dispatch to ON unless explicitly disabled.
            unified_dispatch_enabled = (env == nullptr || std::atoi(env) != 0) ? 1 : 0;
        }
        if (unified_soa_enabled < 0) {
            const char * env    = std::getenv("GGML_SYCL_UNIFIED_SOA");
            unified_soa_enabled = (env && std::atoi(env) == 0) ? 0 : 1;  // Default ON
        }
        if (persistent_tg_soa_enabled < 0) {
            const char * persistent_tg = std::getenv("GGML_SYCL_PERSISTENT_TG");
            // Default ON — set =0 to disable
            const bool   persistent_on = (persistent_tg == nullptr || std::atoi(persistent_tg) != 0);
            const char * prefer_soa    = std::getenv("GGML_SYCL_PERSISTENT_TG_PREFER_SOA");
            const bool   prefer_on     = (prefer_soa == nullptr || std::atoi(prefer_soa) != 0);
            persistent_tg_soa_enabled  = (persistent_on && prefer_on) ? 1 : 0;
        }
        // When GGML_SYCL_UNIFIED_SOA=1, allow SoA layout for Q4_0 to enable
        // the DMMV SoA kernel path which has better memory bandwidth.
        // Persistent TG can also opt into SoA without requiring global UNIFIED_SOA.
        if (unified_dispatch_enabled != 0 && qtype == GGML_TYPE_Q4_0 && !unified_soa_enabled &&
            !persistent_tg_soa_enabled) {
            return GGML_LAYOUT_AOS;
        }
        return get_optimal(qtype, usage, device_id);
    }
};

// The one tensor name whose EMBEDDING classification also carries a MUL_MAT
// role (a tied output head). infer_tensor_usage() matches EMBEDDING with a bare
// strstr(name, "token_embd"), which also covers gemma3n/gemma4's much larger
// GET_ROWS-only "per_layer_token_embd.weight"; the two call sites that widen a
// Q8_0 EMBEDDING tensor's layout beyond AOS (ggml_sycl_adjust_layout_for_tensor
// in ggml-sycl.cpp and planner_default_device_layout in unified-cache.cpp)
// must agree on this exact name, so it lives here once. Extend here, never at
// a call site, if another architecture ties its head under a different name.
inline bool ggml_sycl_is_canonical_tied_embedding_name(const char * name) {
    return name != nullptr && std::strcmp(name, "token_embd.weight") == 0;
}

// An expert family's per-expert scale: "<family>.scale", ".scales" or ".input_scale", {n_expert} (or {1}) F32
// metadata beside an NVFP4 or FP8 expert matrix, or a view of one ("... .scale (reshaped)" is the name the REPEAT in
// build_lora_mm_id reads). It is a small dense tensor, not an expert matrix. The name rule (infer_tensor_usage) and
// the weight-usage registry (ggml_backend_sycl_try_register_weight_usage) both ask this one predicate: the planner
// reads the first and gives the scale a dense entry with its layer, the S1 preload reads the second and stages that
// dense entry, so the two must agree. Meaningful only for a name already in an expert family.
inline bool ggml_sycl_moe_expert_scale_name(const char * name) {
    return name != nullptr && (strstr(name, "exps.scale") != nullptr || strstr(name, "exps.input_scale") != nullptr);
}

inline tensor_usage infer_tensor_usage(const char * name) {
    if (!name) {
        return tensor_usage::UNKNOWN;
    }

    // MoE expert weights (highest priority - check first).  Bias and scale
    // tensors (ggml_sycl_moe_expert_scale_name) share the same ffn_*_exps
    // prefix but are separate small tensors; treating them as per-expert
    // weights duplicates the planner's semantic (layer, expert, role) entries
    // and leaves them without the dense entry that stages them with their layer.
    // "ffn_gate_up_exps" is the FUSED gate+up expert tensor and contains
    // neither "ffn_gate_exps" nor "ffn_up_exps", so it needs its own literal.
    // Omitting it made the planner treat the whole fused tensor as ONE dense
    // weight (expert_id = -1), which left every per-expert placement entry
    // unbuilt and aborted MUL_MAT_ID with "[MOE-ROUTE] unresolved planner
    // expert ... plan_missing=1".  Keep this list in sync with
    // expert_tensor_role_from_tensor_name() in unified-cache.hpp.
    //
    // The "_chexps" trio is grovemoe's chunked-expert family
    // (LLM_TENSOR_FFN_{GATE,DOWN,UP}_CHEXPS in src/llama-arch.cpp).  Those are
    // 3D per-expert weights handed to build_moe_ffn() exactly like the plain
    // trio, so MUL_MAT_ID routes them and they need per-expert entries; the
    // planner's split is gated on this function returning MOE_EXPERT_WEIGHT.
    // "ffn_gate_chexps" contains neither "ffn_gate_exps" nor "_exps", so like
    // the fused name it needs its own literal, and grovemoe aborted the same
    // way until it got one.
    //
    // Do NOT collapse this list to a bare "exps" substring.  "ffn_norm_exps"
    // (arctic) is a 1D {n_embd} norm consumed by build_norm, not a routed
    // expert weight, and the "ffn_*_shexp" trio is the DENSE shared-expert FFN
    // that goes through ordinary MUL_MAT.  Both would be swept up.
    const bool moe_exps_name = strstr(name, "ffn_gate_exps") || strstr(name, "ffn_up_exps") ||
                               strstr(name, "ffn_down_exps") || strstr(name, "ffn_gate_up_exps") ||
                               strstr(name, "ffn_gate_chexps") || strstr(name, "ffn_up_chexps") ||
                               strstr(name, "ffn_down_chexps");
    if (moe_exps_name && !strstr(name, ".bias") && !ggml_sycl_moe_expert_scale_name(name)) {
        return tensor_usage::MOE_EXPERT_WEIGHT;
    }
    if (moe_exps_name) {
        return tensor_usage::MOE_INTERMEDIATE;
    }

    // MoE routing gate
    if (strstr(name, "ffn_gate_inp")) {
        return tensor_usage::MOE_GATE;
    }

    // MoE intermediate tensors (probs, indices, expert selection)
    if (strstr(name, "ffn_moe_probs") || strstr(name, "ffn_moe_") || strstr(name, "expert_ids") ||
        strstr(name, "expert_weights")) {
        return tensor_usage::MOE_INTERMEDIATE;
    }

    // Attention weights
    if (strstr(name, "attn_q") || strstr(name, "attn_k") || strstr(name, "attn_v") || strstr(name, "attn_output") ||
        strstr(name, "attn_sinks")) {
        return tensor_usage::ATTENTION_WEIGHT;
    }

    // FFN weights (non-MoE)
    if (strstr(name, "ffn_gate.") || strstr(name, "ffn_up.") || strstr(name, "ffn_down.")) {
        return tensor_usage::FFN_WEIGHT;
    }

    // Standalone lm-head/output projection.  Do not classify this as an
    // embedding: it is a MUL_MAT hot path during decode.
    if (strcmp(name, "output.weight") == 0 || strstr(name, ".output.weight")) {
        return tensor_usage::OUTPUT_WEIGHT;
    }

    // gemma3n/gemma4 per-layer-embedding projection (model.per_layer_model_proj,
    // GGUF name "per_layer_model_proj.weight", no "blk." prefix since it is a
    // single tensor shared across all layers).  It is tiny (~100-200MB f32
    // total for typical gemma3n/gemma4 sizes) but sits in front of every
    // layer, every token: project_per_layer_inputs() runs it once before the
    // per-layer loop, so the whole per-layer-embedding subgraph rides on
    // wherever this one weight lands.  Left unclassified it falls through to
    // UNKNOWN -> FFN placement priority and competes for VRAM with the bulk
    // of the model's real per-layer FFN/MoE weights instead of getting the
    // "tiny, always fits" guarantee its size actually warrants -- classify it
    // like a norm, same precedent as MOE_INTERMEDIATE above.  The name is
    // unique to this tensor family (no other architecture uses it), so an
    // exact substring match carries no collision risk.
    if (strstr(name, "per_layer_model_proj")) {
        return tensor_usage::NORM;
    }

    // Embeddings
    if (strstr(name, "token_embd")) {
        return tensor_usage::EMBEDDING;
    }

    // Norms
    if (strstr(name, "_norm")) {
        return tensor_usage::NORM;
    }

    return tensor_usage::UNKNOWN;
}

// The LM head as the f16 dequant arm's planner and router both see it: the output weight by usage, or a tied
// embedding that is also the head. The zone planner's adapter leaves its f16 copy out of the plan and the router keeps
// it on MMQ, so the two must ask the same function (llama.cpp-h9c8).
inline bool ggml_sycl_weight_is_output_head(const char * name) {
    return infer_tensor_usage(name) == tensor_usage::OUTPUT_WEIGHT || ggml_sycl_is_canonical_tied_embedding_name(name);
}

// Resolve usage from registered metadata (if available), else fall back to name inference.
tensor_usage ggml_sycl_get_tensor_usage(const ggml_tensor * tensor);
struct ggml_tensor_extra_gpu;
layout_mode ggml_sycl_adjust_layout_for_tensor(const ggml_tensor * tensor, layout_mode target, int device);
layout_mode ggml_sycl_select_moe_mmvq_layout(const ggml_tensor * src0, int device, bool host_weights);
void *      ggml_sycl_get_weight_layout_ptr(const ggml_tensor * tensor, int device, layout_mode target);
void * ggml_sycl_get_weight_layout_ptr(const ggml_tensor * tensor, int device, layout_mode target, bool prefer_host);
enum class moe_ptr_table_coverage {
    SELECTED_IDS,
    FULL_TABLE,
    AUTO_RESOLVED_VIEW,
};
bool ggml_sycl_update_moe_ptr_table(ggml_backend_sycl_context &  ctx,
                                    const ggml_tensor *          src0,
                                    const ggml_tensor *          ids,
                                    layout_mode                  layout,
                                    sycl::event *                out_event,
                                    moe_ptr_table_coverage       coverage = moe_ptr_table_coverage::SELECTED_IDS,
                                    const std::vector<int32_t> * ids_host_override       = nullptr,
                                    bool                         skip_device_copy        = false,
                                    bool                         force_cache_aos         = false,
                                    bool                         skip_cpu_routed_experts = false,
                                    bool                         exact_layout_required   = false);
bool ggml_sycl_moe_prepare_compact_list(ggml_backend_sycl_context & ctx,
                                        const ggml_tensor *         src0,
                                        int64_t                     total_batches,
                                        bool                        allow_alloc);
// Whether a dispatch bundle snapshot leaves out a handle whose allocation it already holds. The bag holds the leases of
// the slots the table's latest upload was given, not of every slot the table names (the cached bundle,
// ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle, adds the slots' own handles for that). A route takes those leases
// as they are (NONE) and skips comparing every handle with every other, O(n^2) per node. NONE changes no lifetime and
// keeps the handles BY_IDENTITY would:
// each lease is a different expert's slice, and a slice's identity includes its offset and size, so no two leases
// compare equal even when every slice is of one buffer. The one handle NONE takes twice is the table's own, which
// ggml_sycl_set_moe_ptr_table_leases adds to the leases and the snapshot appends again after them: one extra
// reference, to what the first already keeps alive.
enum class moe_dispatch_bundle_dedup : uint8_t {
    BY_IDENTITY,  // compare each handle's stable identity with every handle taken before it
    NONE,         // take every handle that has an identity
};
std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(
    const ggml_tensor_extra_gpu * extra,
    int                           device,
    bool                          include_compact = false,
    bool                          include_missing = false,
    moe_dispatch_bundle_dedup     dedup           = moe_dispatch_bundle_dedup::BY_IDENTITY);
std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(
    const ggml_tensor_extra_gpu * extra,
    int                           device);

// What a pointer-table reader's kernel reads through the extra's table: the table's cached dispatch bundle (the bag's
// leases, the table's own handle and every slot's handle). A layout release drops the bag and clears the slots with no
// barrier, so a reader takes the bundle after the last write of its table's slots and before its first read of the
// table, while it still names every expert the kernel will read, and holds it until the kernel is done:
// hold_until(event) publishes it until the dispatch's event, or a barrier on the stream. The destructor holds it to a
// barrier on any exit that has not held it, above all an exception or a refusal that leaves after work reading the
// table was queued, and lets nothing escape. The publication gets a copy and leaves the bundle as it was when it
// throws, so when the barrier or the publication throws the bundle is kept (keep_shared_handles_after_failed_wait parks
// it, or leaks it when it cannot be parked); only when that fails too is it released with this object, which the
// handler reports at ERROR. The bundle is null only for an extra with no weight extension; hold_until and the
// destructor take a null or empty bundle as nothing to hold. Nothing here waits. Its readers are in ggml-sycl.cpp (the
// decode routes and the planned prompt batch) and in mmvq.cpp (the prompt MMVQ entry), so it lives beside the getter.
struct moe_ptr_table_bundle_hold {
    sycl::queue &                                             queue;
    std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> bundle;
    bool                                                      held = false;

    moe_ptr_table_bundle_hold(const ggml_tensor * weight, int device, sycl::queue & submit_queue) :
        queue(submit_queue),
        bundle(ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(
            static_cast<const ggml_tensor_extra_gpu *>(weight->extra),
            device)) {}

    moe_ptr_table_bundle_hold(const moe_ptr_table_bundle_hold &)             = delete;
    moe_ptr_table_bundle_hold & operator=(const moe_ptr_table_bundle_hold &) = delete;

    ~moe_ptr_table_bundle_hold() {
        if (held) {
            return;
        }
        try {
            hold_until(queue.ext_oneapi_submit_barrier());
        } catch (...) {
            // A destructor cannot rethrow without terminating, and keeping the bundle is noexcept.
            const size_t count = bundle ? bundle->size() : 0;
            const bool   kept  = ggml_sycl::keep_shared_handles_after_failed_wait(bundle);
            if (count > 0) {
                GGML_LOG_ERROR(
                    "[MoE] pointer-table reader: a table's %zu bundle handles could not be held until a barrier; "
                    "they are %s\n",
                    count, kept ? "kept, not released" : "released: no memory was left to keep them");
            }
        }
    }

    void hold_until(const sycl::event & until) {
        if (held) {
            return;
        }
        // A copy, not a move: when the publication throws, this object still owns the bundle for its destructor.
        ggml_sycl::retain_shared_handles_until_event_or_keep(bundle, until);
        held = true;
    }
};

void ggml_sycl_retain_moe_ptr_table_leases_until_event(ggml_tensor_extra_gpu * extra, int device, sycl::event event);
const int32_t * ggml_sycl_get_moe_ids_device_ptr(ggml_backend_sycl_context & ctx,
                                                 const ggml_tensor *         ids,
                                                 sycl::event *               out_event,
                                                 int64_t *                   out_nb0,
                                                 int64_t *                   out_nb1,
                                                 bool                        allow_async = false);

// Check if weight reordering is enabled.
bool ggml_sycl_reorder_enabled();

// Check if a tensor type supports coalesced memory layout conversion
// Add new types here as coalesced kernels are implemented
inline bool is_coalesced_supported(ggml_type type) {
    // The one list lives in unified-types.hpp: the zone planner asks its complement.
    return ggml_sycl::coalesced_capable_type(type);
}

// =============================================================================
// UNIFIED REORDER API - The ONLY way to change tensor reorder state
// =============================================================================
// These functions atomically perform BOTH:
//   1. Data transformation (AoS→SoA, SoA→COALESCED)
//   2. Flag update (reorder_mode state)
//
// CRITICAL: Never expose set_reorder_mode_() or any direct flag setter!
// The flag MUST always reflect actual data layout. Any desync causes garbage output.
//
// reorder_tensor_to_soa:      Defined in ggml-sycl.cpp (SOA transform code there)
// convert_tensor_to_coalesced: Defined in mmvq.cpp (COALESCED transform code there)
//
// For MoE cached experts (data already transformed by unified cache layout fills):
//   Use the explicit constructor: optimize_feature(reorder_mode::SOA)
//   This creates a new instance with the mode set - no mutation after creation.
// =============================================================================
struct ggml_tensor;
struct optimize_feature;
bool reorder_tensor_to_soa(const ggml_tensor * tensor, dpct::queue_ptr stream, const char * caller);
bool convert_tensor_to_coalesced(const ggml_tensor * tensor, dpct::queue_ptr stream, const char * caller);

// Reorder a raw device buffer from AOS to SOA layout for a given quantized type.
// Operates on partial row ranges (ncols x nrows). The device buffer must already
// contain AOS data and will be transformed in-place. This boolean API is
// synchronous: true means the destination reorder is complete and publishable.
// Used by unified cache for partial-row loading in multi-device tensor split.
bool reorder_rows_to_soa(uint8_t *       data_device,
                         ggml_type       type,
                         int64_t         ncols,
                         int64_t         nrows,
                         size_t          size,
                         dpct::queue_ptr stream);

// Host-only contract hooks for raw reorder validation tests.
void ggml_sycl_set_async_mem_for_test(bool enabled);
bool ggml_sycl_reorder_expected_size_for_test(ggml_type type, int64_t ncols, int64_t nrows, size_t * size);
bool ggml_sycl_reorder_geometry_valid_for_test(ggml_type type, int64_t ncols, int64_t nrows, size_t size);
bool ggml_sycl_reorder_pointer_contract_for_test(bool                  registered,
                                                 ggml_sycl::alloc_tier registered_tier,
                                                 int                   registered_device,
                                                 sycl::usm::alloc      external_type,
                                                 int                   external_device,
                                                 int                   queue_device);
bool ggml_sycl_is_optimize_feature_live(const optimize_feature * feature);
void ggml_sycl_register_optimize_feature(optimize_feature * feature);
void ggml_sycl_unregister_optimize_feature(optimize_feature * feature);

struct optimize_feature {
    // ==========================================================================
    // INVARIANT: reorder_ flag MUST always match actual data layout.
    // NEVER add a public setter for reorder_! The friend functions below are
    // the ONLY authorized way to change state because they ensure the data
    // transformation happens atomically with the flag update.
    //
    // For pre-transformed cached data (MoE experts), use the explicit constructor
    // to create a new instance with the correct mode already set.
    // ==========================================================================
    friend bool reorder_tensor_to_soa(const ggml_tensor *, dpct::queue_ptr, const char *);
    friend bool convert_tensor_to_coalesced(const ggml_tensor *, dpct::queue_ptr, const char *);

    // Default: NONE (original AoS layout)
    optimize_feature() = default;

    // Explicit constructor for pre-transformed cached data (MoE experts)
    // Use this ONLY when the data is already in the specified layout.
    explicit optimize_feature(reorder_mode mode) : reorder_(mode) {}

  private:
    reorder_mode reorder_ = reorder_mode::NONE;

    // For view tensors: pointer to the data owner's optimize_feature.
    // Views share data with their parent, so reorder state comes from there.
    // nullptr means this tensor owns its own data (not a view).
    optimize_feature * data_owner_ = nullptr;

    // PRIVATE: Only callable by friend functions!
    // This ONLY sets the flag - does NOT transform data.
    // The friend functions MUST transform data BEFORE calling this.
    //
    // Layout transition state machine:
    //
    // States (reorder_mode):
    //   NONE           - Original AoS tensor layout
    //   SOA            - SoA layout for MMVQ kernels
    //   COALESCED      - Coalesced SoA layout for MMVQ kernels
    //   XMX_COALESCED  - XMX optimized layout for MoE expert weights
    //   XMX_GEMM_TILED - XMX GEMM tiled layout for quant weights
    //   ONEDNN_PACKED  - oneDNN packed layout for matmul weights
    //
    // Valid transitions (upgrade-only):
    //   NONE -> SOA
    //   SOA  -> COALESCED
    //   NONE -> XMX_COALESCED
    //   NONE -> XMX_GEMM_TILED
    //
    // Invalid transitions (warned):
    //   SOA -> NONE, COALESCED -> SOA/NONE, XMX_COALESCED -> *
    //
    // Rationale:
    // - Downgrading requires re-reading original AoS data from host/mmap.
    // - Redundant conversions waste bandwidth and can thrash cache state.
    //
    // Expected callers:
    // - reorder_tensor_to_soa() and convert_tensor_to_coalesced() for MMVQ paths
    // - MoE XMX conversion path for XMX_COALESCED layouts
    void set_reorder_mode_(reorder_mode new_mode, const char * tensor_name, const char * caller) {
        if (new_mode == reorder_) {
            return;  // No change
        }

        bool valid = false;
        if (reorder_ == reorder_mode::NONE && new_mode == reorder_mode::SOA) {
            valid = true;  // NONE → SOA
        } else if (reorder_ == reorder_mode::SOA && new_mode == reorder_mode::COALESCED) {
            valid = true;  // SOA → COALESCED
        } else if (reorder_ == reorder_mode::NONE && new_mode == reorder_mode::XMX_COALESCED) {
            valid = true;  // NONE → XMX_COALESCED (direct conversion for MoE expert weights)
        } else if (reorder_ == reorder_mode::NONE && new_mode == reorder_mode::XMX_GEMM_TILED) {
            valid = true;  // NONE → XMX_GEMM_TILED (direct conversion for XMX GEMM weights)
        }

        if (!valid) {
            fprintf(stderr,
                    "[SYCL WARNING] Invalid reorder transition %d → %d for tensor '%s'. "
                    "Valid: NONE→SOA, SOA→COALESCED, NONE→XMX_COALESCED, NONE→XMX_GEMM_TILED\n",
                    (int) reorder_, (int) new_mode, tensor_name ? tensor_name : "?");
        }

        reorder_ = new_mode;
    }

  public:
    // Reset reorder mode to NONE when new AoS data is written to the tensor
    // This is called by set_tensor to invalidate any prior reordering
    void reset_reorder(const char * tensor_name) {
        if (reorder_ != reorder_mode::NONE) {
            fprintf(stderr, "[REORDER-RESET] %d → 0 for '%s' (data overwritten)\n", (int) reorder_,
                    tensor_name ? tensor_name : "?");
            reorder_ = reorder_mode::NONE;
        }
    }

    // Mark as SoA when data was transformed on CPU before upload (faster than GPU transform)
    // ONLY call this when the data in device memory is already in SoA layout!
    void mark_soa_pretransformed(const char * tensor_name) {
        reorder_ = reorder_mode::SOA;
        GGML_UNUSED(tensor_name);
    }

    // Mark as Coalesced when data was transformed on CPU before upload
    // ONLY call this when the data in device memory is already in Coalesced layout!
    void mark_coalesced_pretransformed(const char * tensor_name) {
        reorder_ = reorder_mode::COALESCED;
        GGML_UNUSED(tensor_name);
    }

    // Mark as XMX Coalesced when MoE expert weights have been converted to XMX-optimized layout
    // ONLY call this when the data has been transformed to XMX coalesced format!
    void mark_xmx_coalesced_pretransformed(const char * tensor_name) {
        reorder_ = reorder_mode::XMX_COALESCED;
        GGML_UNUSED(tensor_name);
    }

    // Mark as XMX GEMM tiled when weights have been converted to XMX GEMM layout
    // ONLY call this when the data has been transformed to XMX GEMM tiled format!
    void mark_xmx_gemm_tiled_pretransformed(const char * tensor_name) {
        reorder_ = reorder_mode::XMX_GEMM_TILED;
        GGML_UNUSED(tensor_name);
    }

    // Set the data owner for view tensors. Call this when creating a view.
    void set_data_owner(optimize_feature * owner) { data_owner_ = owner; }

    // Exact mode checks - use these for kernel dispatch
    bool is_none() const { return get_reorder() == reorder_mode::NONE; }

    bool is_soa() const { return get_reorder() == reorder_mode::SOA; }

    bool is_coalesced() const { return get_reorder() == reorder_mode::COALESCED; }

    bool is_xmx_coalesced() const { return get_reorder() == reorder_mode::XMX_COALESCED; }

    bool is_xmx_gemm_tiled() const { return get_reorder() == reorder_mode::XMX_GEMM_TILED; }

    // Check if ANY reorder was applied - use for "skip if already reordered" logic
    bool is_reordered() const { return get_reorder() != reorder_mode::NONE; }

    // Get current mode - for views, returns the data owner's mode
    reorder_mode get_reorder() const {
        if (data_owner_ != nullptr) {
            if (!ggml_sycl_is_optimize_feature_live(data_owner_)) {
                return reorder_;
            }
            return data_owner_->get_reorder();
        }
        return reorder_;
    }
};

// Tensor Parallelism configuration
// Implements Megatron-LM style column/row parallel for multi-GPU inference
enum class tp_layer_type {
    TP_NONE,             // No tensor parallelism
    TP_COLUMN_PARALLEL,  // Split output features: Q, K, V, gate, up projections
    TP_ROW_PARALLEL,     // Split input features: out_proj, down projections (needs all-reduce)
};

struct ggml_sycl_tp_config {
    bool enabled                        = false;  // Whether tensor parallelism is active
    int  world_size                     = 1;      // Number of GPUs in TP group
    int  rank                           = 0;      // This GPU's rank (0 to world_size-1)
    int  devices[GGML_SYCL_MAX_DEVICES] = { 0 };  // Device IDs in TP group

    // Buffers for all-reduce operations (allocated lazily)
    void * allreduce_buffer[GGML_SYCL_MAX_DEVICES] = { nullptr };
    size_t allreduce_buffer_size                   = 0;

    // Multi-process mode (one GPU per process, coordinated via MPI/CCL)
    bool is_multiprocess = false;  // True if running with mpirun
    int  mpi_rank        = -1;     // MPI rank (process ID)
    int  mpi_world_size  = 0;      // MPI world size (number of processes)
};

// Global TP config (set during init)
extern ggml_sycl_tp_config g_sycl_tp_config;

// Initialize tensor parallelism with specified devices
void ggml_sycl_tp_init(const int * device_ids, int num_devices);

// Clean up tensor parallelism resources
void ggml_sycl_tp_free();

// Perform all-reduce sum across TP group
// buf must be device memory on the calling device
void ggml_sycl_tp_allreduce_sum(float * buf, size_t count, int device, queue_ptr stream);

// Perform all-reduce sum with explicit buffers for each device
void ggml_sycl_tp_allreduce_sum_multi(float ** buf_per_device, size_t count, queue_ptr * streams, int num_devices);

// Get/ensure host-pinned buffer for optimized ALL_REDUCE.
float * ggml_sycl_tp_ensure_shared_reduce_buffer(size_t bytes);

// Get persistent host buffers for CPU-based ALL_REDUCE (avoids per-call malloc/free)
// Returns two host buffers: one for dev0 data, one for dev1 data
// Grows buffers as needed, reuses across calls
void ggml_sycl_tp_get_host_reduce_buffers(size_t bytes, float ** buf0, float ** buf1);

// Get the TP rank for a given device
int ggml_sycl_tp_get_rank(int device);

// Check if TP is enabled
bool ggml_sycl_tp_enabled();

// Get TP world size (for graph building)
// In multi-process mode, returns 1 to build full graph
int ggml_sycl_tp_world_size();

// Get actual TP world size (internal use, for ALL_REDUCE)
// Returns true world_size even in multi-process mode
int ggml_sycl_tp_world_size_internal();

// Calculate the slice of a tensor for a given TP rank
void ggml_sycl_tp_get_slice(int64_t total_size, int rank, int world_size, int64_t * offset, int64_t * size);

// Get TP layer type for a tensor (uses cached value if available)
// First call does string matching, subsequent calls just return cached enum
tp_layer_type ggml_sycl_tp_get_layer_type(const ggml_tensor * tensor);

// Check if a tensor requires all-reduce after matmul
bool ggml_sycl_tp_needs_allreduce(const ggml_tensor * tensor);

// Weight sharding functions for tensor parallelism
// Get the sharded dimensions for a TP tensor
void ggml_sycl_tp_get_sharded_dims(const ggml_tensor * tensor,
                                   int                 rank,
                                   int                 world_size,
                                   int64_t *           local_ne0,
                                   int64_t *           local_ne1,
                                   int64_t *           offset_ne0,
                                   int64_t *           offset_ne1);

// Check if a tensor should be sharded for TP
bool ggml_sycl_tp_should_shard(const ggml_tensor * tensor);

// Copy sharded weight data from host to device
void ggml_sycl_tp_copy_weight_shard(void *              dst_device,
                                    const void *        src_host,
                                    const ggml_tensor * tensor,
                                    int                 rank,
                                    int                 world_size,
                                    queue_ptr           stream);

// Get the size in bytes of a sharded tensor for this rank
size_t ggml_sycl_tp_get_shard_size(const ggml_tensor * tensor, int rank, int world_size);

// =============================================================================
// Quantized Communication Buffers (Flash Communication)
// Pre-allocated buffers for INT16 quantized AllReduce - 33% bandwidth reduction
// INT16 has 65536 levels vs INT8's 256 → 0.0015% max error vs 0.4%
// Total bandwidth: 8N bytes (2N×2 INT16 + 4N FP32 result) vs 12N standard
// =============================================================================

struct ggml_sycl_tp_quant_comm_buffers {
    int16_t *             dev_q[GGML_SYCL_MAX_DEVICES];       // INT16 device buffers (2 bytes per element)
    float *               dev_minmax[GGML_SYCL_MAX_DEVICES];  // [min, max] per device
    int16_t *             host_q0;                            // Host buffer for device 0 INT16
    int16_t *             host_q1;                            // Host buffer for device 1 INT16
    float *               host_result;                        // Host buffer for FP32 result
    size_t                capacity;                           // Current allocation size (elements)
    bool                  allocated;
    // Raw pointers above are cached ABI views; mem_handles own allocation lifetime.
    ggml_sycl::mem_handle dev_q_handle[GGML_SYCL_MAX_DEVICES];
    ggml_sycl::mem_handle dev_minmax_handle[GGML_SYCL_MAX_DEVICES];
    ggml_sycl::mem_handle host_q0_handle;
    ggml_sycl::mem_handle host_q1_handle;
    ggml_sycl::mem_handle host_result_handle;
};

// Check if quantized AllReduce is enabled via GGML_SYCL_QUANT_ALLREDUCE env var
bool ggml_sycl_quant_allreduce_enabled();

// Check if quantized AllReduce should be used for a given tensor size
// Returns true if enabled AND tensor is large enough to benefit from bandwidth reduction
// Uses GGML_SYCL_QUANT_THRESHOLD env var (default 65536 elements = 256KB FP32)
// Below threshold, FP32 allreduce is faster due to lower kernel overhead
bool ggml_sycl_should_use_quant_allreduce(size_t n_elements);

// Pre-allocate quantized comm buffers (called from ggml_sycl_tp_init)
void ggml_sycl_tp_init_quant_comm_buffers(size_t initial_size);

// Ensure buffers are large enough (resize if needed, called during forward pass)
void ggml_sycl_tp_ensure_quant_comm_buffers(size_t n_elements);

// Get buffer pointers (returns nullptr if not allocated)
ggml_sycl_tp_quant_comm_buffers * ggml_sycl_tp_get_quant_comm_buffers();

// Free quantized comm buffers
void ggml_sycl_tp_free_quant_comm_buffers();

// =============================================================================
// Pipeline Parallelism (PP) configuration
// Implements vLLM-style pipeline parallelism with layer-based device distribution
// =============================================================================

#define GGML_SYCL_PP_MAX_LAYERS 256

struct ggml_sycl_pp_config {
    bool enabled                                  = false;  // Whether pipeline parallelism is active
    int  num_stages                               = 0;      // Number of pipeline stages (typically = num_devices)
    int  layers_per_stage[GGML_SYCL_MAX_DEVICES]  = { 0 };  // Layers per stage (for uneven distribution)
    int  layer_to_device[GGML_SYCL_PP_MAX_LAYERS] = { 0 };  // Quick lookup: layer_id -> device_id
    int  devices[GGML_SYCL_MAX_DEVICES]           = { 0 };  // Device IDs in PP order

    // Inter-stage host-pinned staging buffers for Intel Arc without P2P. Raw
    // pointers are resolved only as final copy/consumer ABI views; ownership is
    // retained by the smart handle.
    ggml_sycl::mem_handle stage_output_handle[GGML_SYCL_MAX_DEVICES];
    size_t                stage_output_size[GGML_SYCL_MAX_DEVICES] = { 0 };

    // Synchronization events for pipelining
    sycl::event stage_complete[GGML_SYCL_MAX_DEVICES];

    // Chunked prefill state
    int32_t chunk_size              = 0;      // Max tokens per prefill chunk (0 = disabled)
    bool    chunked_prefill_enabled = false;  // Whether chunked prefill is active

    // Statistics
    int64_t total_stage_transfers = 0;
    int64_t total_sync_waits      = 0;
};

// Global PP config (set during init)
extern ggml_sycl_pp_config g_sycl_pp_config;

// PP debug output - controlled by GGML_SYCL_PP_DEBUG env var
extern int g_ggml_sycl_pp_debug;

#define GGML_SYCL_PP_DEBUG(...)             \
    do {                                    \
        if (UNLIKELY(g_ggml_sycl_pp_debug)) \
            fprintf(stderr, __VA_ARGS__);   \
    } while (0)

// Initialize pipeline parallelism with specified devices and layer distribution
// If layers_per_stage is nullptr, layers are distributed evenly
void ggml_sycl_pp_init(const int * device_ids,
                       int         num_devices,
                       int         total_layers,
                       const int * layers_per_stage = nullptr);

// Clean up pipeline parallelism resources
void ggml_sycl_pp_free();

// Get the device ID for a given layer
int ggml_sycl_pp_get_device_for_layer(int layer);

// Allocate/ensure inter-stage buffer for given size
// Uses host-pinned staging for Intel Arc (no P2P support)
void * ggml_sycl_pp_ensure_stage_buffer(int stage, size_t size);

// Transfer layer output from one stage to the next
// src_device: device that produced the output
// dst_device: device that will consume it
// Returns event that signals transfer completion
sycl::event ggml_sycl_pp_stage_transfer(int          src_device,
                                        int          dst_device,
                                        const void * src,
                                        size_t       size,
                                        queue_ptr    src_queue,
                                        queue_ptr    dst_queue);

// llama.cpp-21jd: shared with the planner (unified-cache.cpp) so "does this
// dense tensor get an unbudgeted oneDNN WOQ second copy" has one
// implementation instead of a copy on each side of the TU boundary that can
// drift apart. Definitions live in ggml-sycl.cpp; see
// ggml_sycl_dense_woq_alternate_eligible's own comment for the history.
bool   ggml_sycl_dense_woq_alternate_eligible(ggml_type type, bool is_contiguous);

// llama.cpp-8ony: the environment-level terms of the oneDNN PP admission for a weight of `type` (GGML_SYCL_ONEDNN_PP
// and GGML_SYCL_SKIP_ONEDNN_Q4_0). Defined next to ggml_sycl_onednn_pp_candidate, which asks the same two gates; the
// planner calls it because it cannot see that TU's statics.
bool   ggml_sycl_onednn_pp_type_admitted(ggml_type type);
// Null when the oneDNN WoQ int8 arm serves a dense Q8_0 weight of this name, shape (ne[0..3]) and layout, else why not.
// zone_q8_0_woq_decline (zone-sizing.hpp) with this build's and this process's facts filled in: the load planner, the
// graph-entry walk and the dispatch arm ask it, so the f16 weight copy is planned, counted and drawn by one rule.
const char * ggml_sycl_q8_0_woq_decline(const char * name, const int64_t * ne, bool layout_soa);
// Whether a dense Q4_0 matrix of this name and row length (ne[0]) is certain to be stored in SOA, for a planner that
// has no tensor yet; false where it may not be. An op asks the layout the weight is in, not this.
bool         ggml_sycl_q4_0_certain_soa(const char * name, int64_t ne0);
// True, with the layout, when GGML_SYCL_LAYOUT_OVERRIDE (or the PRIVATE_TESTING override) names one. The loader applies
// it where the tensor's kernel can use it, so it is one input of the layout a weight is loaded in. Read once.
bool         ggml_sycl_layout_override_active(layout_mode & override_layout);
// llama.cpp-h9c8: the plan-time admission of the MMQ types the f16 dequant arm serves at PP batch
// (GGML_SYCL_ONEDNN_PP_MMQ_TYPES AND the admission above). Defined beside it; the router's helper reads the same knob.
bool   ggml_sycl_onednn_pp_mmq_types_admitted(ggml_type type);
// llama.cpp-84ck: whether this build can execute the MoE MMID direct route at all. Defined in ggml-sycl.cpp from the
// same constants the admission gate reads; the planner charges and re-plans the MMID workspace pools only when it holds,
// and then only for the Q1_0/NVFP4 experts the route admits.
bool   ggml_sycl_moe_mmid_route_reachable_in_build();
// Same predicate, with placement safety judged for `plan` rather than the current global
// plan -- the planner's form, since the plan it is building is not global yet.
bool   ggml_sycl_dense_woq_alternate_eligible_for_plan(ggml_type                         type,
                                                       bool                              is_contiguous,
                                                       const ggml_sycl::placement_plan & plan);
size_t ggml_sycl_layout_bytes_onednn_woq_for_dims(ggml_type type, int64_t ncols, int64_t nrows);

// Check if PP is enabled
bool ggml_sycl_pp_enabled();

// Get number of pipeline stages
int ggml_sycl_pp_num_stages();

// Get layer range for a stage: [start_layer, end_layer)
void ggml_sycl_pp_get_stage_layers(int stage, int * start_layer, int * end_layer);

// Get stage for a given layer
int ggml_sycl_pp_get_stage_for_layer(int layer);

// Set chunked prefill configuration
void ggml_sycl_pp_set_chunked_prefill(int32_t chunk_size, bool enabled);

// Get staging buffer for reading (after stage transfer is complete)
void * ggml_sycl_pp_get_stage_buffer(int stage);

// Get PP statistics (transfers and sync waits)
void ggml_sycl_pp_get_stats(int64_t * transfers, int64_t * syncs);

// Reset PP statistics
void ggml_sycl_pp_reset_stats();

// FFN norm cache for TP: stores FFN norm output immediately after MUL to prevent buffer aliasing
// The GGML scheduler may reuse the FFN norm buffer before TP can use it on device 1
struct ffn_norm_cache_entry {
    // Raw pointers are cached ABI views; mem_handles own allocation lifetime.
    void *                data      = nullptr;
    void *                data_dev1 = nullptr;
    int64_t               ne0       = 0;  // Dimensions
    int64_t               ne1       = 0;
    size_t                size      = 0;  // Buffer size in bytes
    int                   pass_id   = 0;  // Which compute pass this cache is for (to detect staleness)
    ggml_sycl::mem_handle data_handle;
    ggml_sycl::mem_handle data_dev1_handle;

    void * data_ptr() const {
        auto resolved = data_handle.resolve(g_sycl_tp_config.devices[0]);
        return resolved.ptr ? resolved.ptr : data;
    }

    void * data_dev1_ptr() const {
        auto resolved = data_dev1_handle.resolve(g_sycl_tp_config.devices[1]);
        return resolved.ptr ? resolved.ptr : data_dev1;
    }
};

// Global FFN norm cache indexed by layer number
extern std::unordered_map<int, ffn_norm_cache_entry> g_tp_ffn_norm_cache;
extern std::mutex                                    g_tp_ffn_norm_cache_mutex;
extern int                                           g_tp_current_pass_id;  // Incremented each forward pass
extern bool                                          g_tp_enabled;          // Whether TP mode is enabled

// Store FFN norm output for TP (call after MUL that creates ffn_norm)
void ggml_sycl_tp_cache_ffn_norm(int layer, const void * data, int64_t ne0, int64_t ne1, size_t size, queue_ptr stream);

// Get cached FFN norm for a layer (returns nullptr if not cached or stale)
void * ggml_sycl_tp_get_cached_ffn_norm(int layer, int device);

// Clear FFN norm cache for a layer
void ggml_sycl_tp_clear_ffn_norm_cache(int layer);

// Increment pass ID (call at start of each forward pass)
void ggml_sycl_tp_new_pass();

// FFN input storage: stores the input to FFN column-parallel layers on device 1
// This is needed so that row-parallel (ffn_down) can compute device 1's contribution
struct ffn_input_storage {
    // Raw pointer is a cached ABI view; data_handle owns allocation lifetime.
    void *                data = nullptr;
    int64_t               ne0  = 0;
    int64_t               ne1  = 0;
    size_t                size = 0;
    ggml_sycl::mem_handle data_handle;

    void * data_ptr() const {
        auto resolved = data_handle.resolve(g_sycl_tp_config.devices[1]);
        return resolved.ptr ? resolved.ptr : data;
    }
};

extern std::unordered_map<int, ffn_input_storage> g_tp_ffn_inputs;  // Key: layer number
extern std::mutex                                 g_tp_ffn_input_mutex;

// FFN weight storage: stores references to FFN weight tensors for device 1 computation
struct ffn_weight_refs {
    const ggml_tensor * gate;  // ffn_gate weight tensor
    const ggml_tensor * up;    // ffn_up weight tensor
    const ggml_tensor * down;  // ffn_down weight tensor
};

extern std::unordered_map<int, ffn_weight_refs> g_tp_ffn_weights;  // Key: layer number
extern std::mutex                               g_tp_ffn_weight_mutex;

// Attention input storage: stores the input to attention column-parallel layers on device 1
struct attn_input_storage {
    // Raw pointer is a cached ABI view; data_handle owns allocation lifetime.
    void *                data = nullptr;
    int64_t               ne0  = 0;
    int64_t               ne1  = 0;
    size_t                size = 0;
    ggml_sycl::mem_handle data_handle;

    void * data_ptr() const {
        auto resolved = data_handle.resolve(g_sycl_tp_config.devices[1]);
        return resolved.ptr ? resolved.ptr : data;
    }
};

extern std::unordered_map<int, attn_input_storage> g_tp_attn_inputs;  // Key: layer number
extern std::mutex                                  g_tp_attn_input_mutex;

// Attention weight storage: stores references to attention weight tensors
struct attn_weight_refs {
    const ggml_tensor * q;  // attn_q weight tensor
    const ggml_tensor * k;  // attn_k weight tensor
    const ggml_tensor * v;  // attn_v weight tensor
    const ggml_tensor * o;  // attn_output weight tensor
};

extern std::unordered_map<int, attn_weight_refs> g_tp_attn_weights;  // Key: layer number
extern std::mutex                                g_tp_attn_weight_mutex;

// Async FFN job structure: tracks an in-flight FFN computation on device 1
// This allows device 1 to compute while device 0 continues with other work
struct tp_async_ffn_job {
    int                   layer;             // Layer number
    sycl::event           completion_event;  // Event signaling computation complete
    float *               result_buf;        // Cached host-pinned result pointer; ownership is result_handle
    int64_t               ne0, ne1;          // Output dimensions [N_out, batch]
    size_t                result_size;       // Result buffer size in bytes
    bool                  valid;             // Job is valid and pending
    ggml_sycl::mem_handle result_handle;

    float * result_ptr() const {
        auto resolved = result_handle.resolve();
        return resolved.ptr ? static_cast<float *>(resolved.ptr) : result_buf;
    }
};

extern std::unordered_map<int, tp_async_ffn_job> g_tp_async_ffn_jobs;  // Key: layer number
extern std::mutex                                g_tp_async_ffn_mutex;

// Async attention job structure: tracks an in-flight attention computation on device 1
struct tp_async_attn_job {
    int                   layer;             // Layer number
    sycl::event           completion_event;  // Event signaling computation complete
    float *               result_buf;        // Cached host-pinned result pointer; ownership is result_handle
    int64_t               ne0, ne1;          // Output dimensions
    size_t                result_size;       // Result buffer size in bytes
    bool                  valid;             // Job is valid and pending
    ggml_sycl::mem_handle result_handle;

    float * result_ptr() const {
        auto resolved = result_handle.resolve();
        return resolved.ptr ? static_cast<float *>(resolved.ptr) : result_buf;
    }
};

extern std::unordered_map<int, tp_async_attn_job> g_tp_async_attn_jobs;  // Key: layer number
extern std::mutex                                 g_tp_async_attn_mutex;

// Extract layer number from tensor name (e.g., "blk.0.ffn_gate" -> 0)
int ggml_sycl_tp_extract_layer_number(const char * name);

// =============================================================================
// Thread-based pipelining for device 1 FFN computation
// Uses a dedicated worker thread instead of SYCL async events (which don't work
// with in-order queues that have multiple wait() calls).
// =============================================================================

// FFN work item: describes an FFN computation to be performed on device 1
struct tp_ffn_work_item {
    int             layer;       // Layer number
    float *         input_dev1;  // Input pointer on device 1 (already copied)
    int64_t         K_full;      // Input dimension
    int64_t         batch;       // Batch size
    ffn_weight_refs weights;     // Weight tensor references

    // Output info (filled in by caller for result allocation)
    int64_t N_out;        // Output dimension
    size_t  result_size;  // Expected result size in bytes
};

// FFN result: result of a completed FFN computation
struct tp_ffn_result {
    int                   layer;        // Layer number
    float *               result_buf;   // Cached host-pinned result pointer; ownership is result_handle
    int64_t               ne0, ne1;     // Output dimensions
    size_t                result_size;  // Result size in bytes
    bool                  valid;        // Result is valid and ready to consume
    ggml_sycl::mem_handle result_handle;

    float * result_ptr() const {
        auto resolved = result_handle.resolve();
        return resolved.ptr ? static_cast<float *>(resolved.ptr) : result_buf;
    }
};

// Device 1 worker thread: processes FFN jobs independently from main thread
struct tp_device1_worker {
    std::thread worker_thread;

    // Work queue: main thread submits, worker thread processes
    std::queue<tp_ffn_work_item> work_queue;
    std::mutex                   work_mutex;
    std::condition_variable      work_cv;

    // Results: worker thread produces, main thread consumes
    std::unordered_map<int, tp_ffn_result> results;  // Key: layer number
    std::mutex                             result_mutex;
    std::condition_variable                result_cv;

    // Control
    std::atomic<bool> shutdown{ false };
    std::atomic<bool> initialized{ false };

    // Context pointer (set during init)
    void * ctx;  // ggml_backend_sycl_context *
};

// Global worker instance
extern tp_device1_worker g_tp_device1_worker;

// Global flag to enable/disable thread-based pipelining
extern int g_ggml_sycl_tp_threaded_ffn;  // 0 = disabled, 1 = enabled

// Thread-based pipelining functions
void            ggml_sycl_tp_worker_init(void * ctx);                         // Initialize worker thread
void            ggml_sycl_tp_worker_shutdown();                               // Shutdown worker thread
void            ggml_sycl_tp_submit_ffn_work(const tp_ffn_work_item & work);  // Submit work to queue
tp_ffn_result * ggml_sycl_tp_get_ffn_result(int layer, bool wait);            // Get result (optional wait)
void            ggml_sycl_tp_release_ffn_result(int layer);                   // Release result memory

// =============================================================================
// Persistent FFN compute buffers for TP mode
// Pre-allocate all FFN buffers once per layer to eliminate 535K+ malloc/free calls
// =============================================================================

struct tp_ffn_compute_buffers {
    // Input quantization buffer
    char * input_q8_dev;
    size_t input_q8_size;

    // Intermediate float buffers (gate, up, hidden outputs)
    float * gate_out;
    float * up_out;
    float * hidden_out;
    size_t  hidden_size;  // Size of gate_out, up_out, hidden_out

    // Hidden quantization buffer for down matmul
    char * hidden_q8_dev;
    size_t hidden_q8_size;

    // Output buffer for partial result
    float * partial_out;
    size_t  partial_size;

    // Track allocated sizes (for resize detection)
    int64_t K_full_padded;
    int64_t N_hidden_shard_padded;
    int64_t batch_max;
    int64_t N_out;

    // Flag indicating if buffers are allocated
    bool allocated;

    // Device ID these buffers are allocated on
    int device_id;

    // Raw pointers above are cached ABI views; mem_handles own allocation lifetime.
    ggml_sycl::mem_handle input_q8_handle;
    ggml_sycl::mem_handle gate_out_handle;
    ggml_sycl::mem_handle up_out_handle;
    ggml_sycl::mem_handle hidden_out_handle;
    ggml_sycl::mem_handle hidden_q8_handle;
    ggml_sycl::mem_handle partial_out_handle;
};

// Global map of persistent FFN buffers indexed by layer
extern std::unordered_map<int, tp_ffn_compute_buffers> g_tp_ffn_buffers;
extern std::mutex                                      g_tp_ffn_buffers_mutex;

// Ensure persistent FFN buffers are allocated for a layer
// Returns pointer to buffers, allocates if needed, resizes if dimensions changed
tp_ffn_compute_buffers * ggml_sycl_tp_ensure_ffn_buffers(int       layer,
                                                         int       device,
                                                         queue_ptr stream,
                                                         int64_t   K_full_padded,
                                                         int64_t   N_hidden_shard_padded,
                                                         int64_t   batch,
                                                         int64_t   N_out);

// Free all persistent FFN buffers (called during cleanup)
void ggml_sycl_tp_free_ffn_buffers();

// =============================================================================
// Persistent attention compute buffers for TP mode
// Pre-allocate fixed-dimension buffers once per layer.
// attn_scores grows on demand (kv_seq_len expands each token).
// =============================================================================

struct tp_attn_compute_buffers {
    // Input quantization buffer: [batch, n_embd_padded] in Q8_1
    char * input_q8_dev;
    size_t input_q8_size;

    // Q/K/V projection outputs (float)
    float * q_out;
    float * k_out;
    float * v_out;
    size_t  q_out_size;  // n_embd_q_shard * batch_max * sizeof(float)
    size_t  k_out_size;  // n_embd_k_shard * batch_max * sizeof(float)
    size_t  v_out_size;  // n_embd_v_shard * batch_max * sizeof(float)

    // Attention output: [batch, n_embd_q_shard] (float) — same layout as q_out
    float * attn_out;
    size_t  attn_out_size;

    // Attention output quantization buffer for O projection
    char * attn_q8_dev;
    size_t attn_q8_size;

    // O projection partial output
    float * partial_out;
    size_t  partial_size;

    // Attention scores [n_heads_q, batch, kv_seq_len] — grows with context
    float * attn_scores;
    size_t  attn_scores_size;  // current capacity in bytes

    // Track allocated dimensions (for resize detection)
    int64_t n_embd_padded;
    int64_t n_embd_q_shard_padded;
    int64_t n_embd_q_shard;
    int64_t n_embd_k_shard;
    int64_t n_embd_v_shard;
    int64_t N_out;
    int64_t batch_max;

    // Flag indicating if fixed buffers are allocated
    bool allocated;

    // Device ID
    int device_id;

    // Raw pointers above are cached ABI views; mem_handles own allocation lifetime.
    ggml_sycl::mem_handle input_q8_handle;
    ggml_sycl::mem_handle q_out_handle;
    ggml_sycl::mem_handle k_out_handle;
    ggml_sycl::mem_handle v_out_handle;
    ggml_sycl::mem_handle attn_out_handle;
    ggml_sycl::mem_handle attn_q8_handle;
    ggml_sycl::mem_handle partial_out_handle;
    ggml_sycl::mem_handle attn_scores_handle;  // grow-on-demand
};

// Global map of persistent attention buffers indexed by layer
extern std::unordered_map<int, tp_attn_compute_buffers> g_tp_attn_buffers;
extern std::mutex                                       g_tp_attn_buffers_mutex;

// Ensure persistent attention buffers are allocated for a layer.
// Fixed buffers: input_q8, q_out, k_out, v_out, attn_out, attn_q8, partial_out.
// attn_scores: grows when kv_seq_len exceeds current capacity.
// Returns pointer to buffers, nullptr on allocation failure.
tp_attn_compute_buffers * ggml_sycl_tp_ensure_attn_buffers(int       layer,
                                                           int       device,
                                                           queue_ptr stream,
                                                           int64_t   n_embd,
                                                           int64_t   n_embd_q_shard,
                                                           int64_t   n_embd_k_shard,
                                                           int64_t   n_embd_v_shard,
                                                           int64_t   N_out,
                                                           int64_t   batch,
                                                           int64_t   kv_seq_len);

// Free all persistent attention buffers (called during cleanup)
void ggml_sycl_tp_free_attn_buffers();

// =============================================================================
// Persistent host staging buffer for TP input copies
// =============================================================================

struct tp_host_staging_buffer {
    // Raw pointer is a cached ABI view; handle owns allocation lifetime.
    float *               buf;
    size_t                size;
    size_t                capacity;
    ggml_sycl::mem_handle handle;

    float * buf_ptr() const { return buf; }
};

extern tp_host_staging_buffer g_tp_host_staging;
extern std::mutex             g_tp_host_staging_mutex;

// Ensure host staging buffer has at least the given capacity
float * ggml_sycl_tp_ensure_host_staging(size_t size, queue_ptr stream);

// Free host staging buffer
void ggml_sycl_tp_free_host_staging();

struct ggml_sycl_pool {
    virtual ~ggml_sycl_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void   free(void * ptr, size_t size)            = 0;

    virtual void release_graph_retained() {}

    // Scratch freed under graph recording that this pool retains; a range
    // graph moves what it freed into its own retained handles.
    virtual size_t graph_retained_count() { return 0; }

    virtual size_t take_graph_retained_since(size_t baseline, std::vector<ggml_sycl::mem_handle> & out) {
        (void) baseline;
        (void) out;
        return 0;
    }
};

// Allocation tracing (optional). Enable with GGML_SYCL_ALLOC_TRACE=1.
bool ggml_sycl_alloc_trace_enabled();
void ggml_sycl_alloc_trace_dump(const char * reason);
void ggml_sycl_alloc_trace_record(const char * kind, size_t size, const char * tag);
// Diagnostics for legacy direct allocations that bypass unified_cache.
// GGML_SYCL_DIRECT_ALLOC_GUARD=1 warns once per (api, tag, phase), =2 aborts.
void ggml_sycl_note_direct_allocation(const char * api, size_t size, const char * tag = nullptr);

// Query pointer allocation type via internal registry (no driver round-trip).
// Replaces sycl::get_pointer_type() which is slow (~0.7ms) and broken on multi-device.
// Returns sycl::usm::alloc for compatibility with existing code.
inline sycl::usm::alloc ggml_sycl_get_alloc_type(const void * ptr) {
    const auto * info = ggml_sycl::alloc_registry::instance().lookup(ptr);
    if (info == nullptr) {
        return sycl::usm::alloc::unknown;  // Not registered = unknown (mmap, external, etc.)
    }
    switch (info->type) {
        case ggml_sycl::alloc_type::DEVICE:
            return sycl::usm::alloc::device;
        case ggml_sycl::alloc_type::HOST_PINNED:
            return sycl::usm::alloc::host;
        case ggml_sycl::alloc_type::SHARED:
            return sycl::usm::alloc::shared;
        case ggml_sycl::alloc_type::HOST_MALLOC:
        case ggml_sycl::alloc_type::HOST_OWNED_ELSEWHERE:
        case ggml_sycl::alloc_type::FILE_MAPPED:
        case ggml_sycl::alloc_type::HOST_CPU:
            return sycl::usm::alloc::unknown;  // Not USM — needs staging for GPU access
        case ggml_sycl::alloc_type::UNKNOWN:
            return sycl::usm::alloc::unknown;
    }
    return sycl::usm::alloc::unknown;
}

inline sycl::usm::alloc ggml_sycl_probe_alloc_type_any_context(const void * ptr) {
    sycl::usm::alloc alloc_type = ggml_sycl_get_alloc_type(ptr);
    if (alloc_type != sycl::usm::alloc::unknown || ptr == nullptr) {
        return alloc_type;
    }
#if defined(GGML_SYCL_PRIVATE_TESTING)
    if (ggml_sycl::test_sycl_info_override_active()) {
        return sycl::usm::alloc::unknown;
    }
#endif

    const auto & info         = ggml_sycl_info();
    const int    device_count = std::min(std::max(info.device_count, info.total_gpu_count), GGML_SYCL_MAX_DEVICES);
    for (int d = 0; d < device_count; ++d) {
        try {
            sycl::context ctx = ggml_sycl_get_device(d).default_queue().get_context();
            alloc_type        = sycl::get_pointer_type(ptr, ctx);
            if (alloc_type != sycl::usm::alloc::unknown) {
                return alloc_type;
            }
        } catch (...) {
            alloc_type = sycl::usm::alloc::unknown;
        }
    }

    return sycl::usm::alloc::unknown;
}

// Check if a pointer is device-allocated via the internal registry.
inline bool ggml_sycl_is_device_ptr(const void * ptr) {
    return ggml_sycl::alloc_registry::instance().is_device(ptr);
}

// --------------------------------------------------------------------------
// staging_buffer_pool: reuses pinned host buffers to avoid repeated
// sycl::malloc_host / sycl::free calls during SOA weight conversion.
// Thread-safe.  Buffers are pinned host memory (sycl::malloc_host) and are
// GPU DMA-accessible.  The pool grows on demand and never shrinks until
// shutdown/destruction.  During async S1 preload the pool can grow to the
// in-flight copy window so staging does not block on every pending DMA event.
// --------------------------------------------------------------------------
struct staging_buffer_pool {
    struct slot {
        void *                       ptr       = nullptr;
        size_t                       size      = 0;
        int                          device_id = -1;
        std::optional<sycl::context> context;
        bool                         in_use            = false;
        bool                         has_pending_event = false;
        bool                         trimming          = false;
        sycl::event                  pending_event;
        bool                         from_pinned_pool = false;  // true = from pinned_chunk_pool, don't sycl::free
        ggml_sycl::mem_handle        unified_handle;
    };

    ~staging_buffer_pool() {
        // The pool is a Meyers singleton; its destructor runs during static
        // destruction. Normal cleanup happens via shutdown() called from
        // ggml_backend_sycl_free(). The OS reclaims all process memory at exit.
    }

    // Acquire a pinned host buffer of at least `needed` bytes.
    // Returns an existing free slot whose size >= needed, or allocates a new one.
    void * acquire(size_t needed, sycl::queue & queue) {
        const int           queue_device       = ggml_sycl_get_device_id_from_queue(queue);
        const sycl::context queue_context      = queue.get_context();
        auto                slot_matches_queue = [&](const slot & s) -> bool {
            return s.device_id == queue_device && s.context.has_value() && *s.context == queue_context;
        };
        auto slot_matches_device = [&](const slot & s) -> bool { return s.device_id == queue_device; };

        auto allocate_new_slot = [&]() -> void * {
            // No suitable ready slot: allocate from the configured unified-cache
            // host STAGING zone. Once zones are configured, a miss must surface
            // as back-pressure/reuse below rather than silently escaping to a
            // separate runtime pinned allocation path.
            void *                  ptr       = nullptr;
            bool                    from_pool = false;
            ggml_sycl::mem_handle   unified_handle{};
            {
                auto * ucache = ggml_sycl::get_unified_cache_for_device(queue_device);
                if (ucache) {
                    if (ucache->host_zones_configured()) {
                        ggml_sycl::alloc_request _stg_req{};
                        _stg_req.queue                                      = &queue;
                        _stg_req.device                                     = queue_device;
                        _stg_req.size                                       = needed;
                        _stg_req.suppress_failure_log                       = true;
                        _stg_req.intent.role                                = ggml_sycl::alloc_role::STAGING;
                        _stg_req.intent.category                            = ggml_sycl::runtime_category::STAGING;
                        _stg_req.intent.cohort_id                           = "staging_buffer_pool";
                        _stg_req.intent.constraints.must_host_pinned        = true;
                        _stg_req.intent.constraints.use_pinned_pool         = true;
                        _stg_req.intent.constraints.forbid_host_zone_growth = true;
                        ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(_stg_req);
                        if (allocation) {
                            ggml_sycl::mem_handle candidate = ggml_sycl::mem_handle::from_owned_alloc(
                                std::move(allocation.owner), GGML_LAYOUT_AOS);
                            auto resolved = candidate.resolve(queue_device);
                            if (resolved.ptr && !resolved.on_device) {
                                unified_handle = std::move(candidate);
                                ptr = unified_handle.resolve(queue_device).ptr;
                            }
                        }
                        if (!ptr) {
                            GGML_SYCL_DEBUG("[STAGING] zone allocation miss for %zu bytes; will try pending slots\n",
                                            needed);
                        } else {
                            from_pool = true;
                        }
                    } else {
                        ptr       = ucache->host_pool_alloc(needed, 64);
                        from_pool = (ptr != nullptr);
                    }
                }
            }
            if (!ptr) {
                return nullptr;
            }

            ggml_sycl::alloc_registry::instance().register_alloc(ptr, needed, -1, ggml_sycl::alloc_type::HOST_PINNED);
            slot new_slot{};
            new_slot.ptr              = ptr;
            new_slot.size             = needed;
            new_slot.device_id        = queue_device;
            new_slot.context          = queue_context;
            new_slot.in_use           = true;
            new_slot.from_pinned_pool = from_pool;
            new_slot.unified_handle   = std::move(unified_handle);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                slots_.push_back(std::move(new_slot));
            }
            total_bytes_.fetch_add(needed, std::memory_order_relaxed);
            return ptr;
        };

        auto device_slot_bytes = [&]() -> size_t {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t                      bytes = 0;
            for (const auto & s : slots_) {
                if (slot_matches_device(s)) {
                    bytes += s.size;
                }
            }
            return bytes;
        };

        auto growth_cap_bytes = [&]() -> size_t {
            auto * ucache = ggml_sycl::get_unified_cache_for_device(queue_device);
            if (!ucache || !ucache->host_zones_configured()) {
                return SIZE_MAX;
            }
            const size_t reserved = ucache->host_zone_reserved_capacity(ggml_sycl::host_zone_id::STAGING);
            return reserved > 0 ? reserved : ucache->host_zone_capacity(ggml_sycl::host_zone_id::STAGING);
        };

        auto trim_ready_idle_slots = [&]() -> size_t {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t                      released = 0;
            for (auto it = slots_.begin(); it != slots_.end();) {
                if (slot_matches_device(*it) && !it->in_use && !it->trimming && !it->has_pending_event &&
                    it->size < needed) {
                    released += it->size;
                    release_slot_owner_locked(*it);
                    it = slots_.erase(it);
                } else {
                    ++it;
                }
            }
            if (released > 0) {
                total_bytes_.fetch_sub(released, std::memory_order_relaxed);
                GGML_SYCL_DEBUG("[staging_buffer_pool] trimmed %.1f MB of idle slots before allocating %zu bytes\n",
                                released / (1024.0 * 1024.0), needed);
            }
            return released;
        };

        auto trim_pending_idle_slots = [&]() -> size_t {
            size_t released = 0;
            for (;;) {
                void *      trim_ptr  = nullptr;
                sycl::event trim_event;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (auto & s : slots_) {
                        if (slot_matches_device(s) && !s.in_use && !s.trimming && s.has_pending_event &&
                            s.size < needed) {
                            s.trimming = true;
                            trim_ptr   = s.ptr;
                            trim_event = s.pending_event;
                            break;
                        }
                    }
                }
                if (!trim_ptr) {
                    break;
                }

                try {
                    trim_event.wait_and_throw();
                } catch (...) {
                }

                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = slots_.begin(); it != slots_.end(); ++it) {
                    if (it->ptr == trim_ptr && it->trimming) {
                        released += it->size;
                        release_slot_owner_locked(*it);
                        slots_.erase(it);
                        break;
                    }
                }
            }
            if (released > 0) {
                total_bytes_.fetch_sub(released, std::memory_order_relaxed);
                GGML_SYCL_DEBUG(
                    "[staging_buffer_pool] waited and trimmed %.1f MB of pending idle slots before allocating %zu "
                    "bytes\n",
                    released / (1024.0 * 1024.0), needed);
            }
            return released;
        };

        auto log_exhausted = [&]() {
            size_t slot_total = 0;
            size_t idle_ready = 0;
            size_t idle_pending = 0;
            size_t live = 0;
            size_t largest_idle_ready = 0;
            size_t total_bytes = 0;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                slot_total = slots_.size();
                for (const auto & s : slots_) {
                    total_bytes += s.size;
                    if (s.in_use) {
                        live += s.size;
                    } else if (s.has_pending_event) {
                        idle_pending += s.size;
                    } else {
                        idle_ready += s.size;
                        largest_idle_ready = std::max(largest_idle_ready, s.size);
                    }
                }
            }
            size_t zone_used = 0;
            size_t zone_cap = 0;
            size_t zone_largest = 0;
            if (auto * ucache = ggml_sycl::get_unified_cache_for_device(queue_device)) {
                zone_used    = ucache->host_zone_used(ggml_sycl::host_zone_id::STAGING);
                zone_cap     = ucache->host_zone_capacity(ggml_sycl::host_zone_id::STAGING);
                zone_largest = ucache->host_zone_largest_free_block(ggml_sycl::host_zone_id::STAGING);
            }
            GGML_LOG_ERROR(
                "[staging_buffer_pool] staging allocation exhausted, cannot allocate %zu bytes "
                "(no runtime sycl::malloc_host fallback; slots=%zu pooled=%.1f MB live=%.1f MB idle=%.1f MB "
                "pending=%.1f MB largest_idle=%.1f MB zone_used=%.1f MB zone_cap=%.1f MB zone_largest=%.1f MB)\n",
                needed, slot_total, total_bytes / (1024.0 * 1024.0), live / (1024.0 * 1024.0),
                idle_ready / (1024.0 * 1024.0), idle_pending / (1024.0 * 1024.0),
                largest_idle_ready / (1024.0 * 1024.0), zone_used / (1024.0 * 1024.0),
                zone_cap / (1024.0 * 1024.0), zone_largest / (1024.0 * 1024.0));
        };

        // First pass: find the smallest ready free slot that fits. Pending DMA
        // slots are not polled here: Level Zero event-status queries can enter
        // driver synchronization. Growth is bounded by the planner-sized
        // unified-cache STAGING zone, and pending-slot reuse only happens if
        // that real zone is exhausted.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t                      best_idx  = SIZE_MAX;
            size_t                      best_size = SIZE_MAX;
            for (size_t i = 0; i < slots_.size(); ++i) {
                auto & s = slots_[i];
                if (!slot_matches_queue(s)) {
                    continue;
                }
                if (!s.in_use && !s.trimming && !s.has_pending_event && s.size >= needed && s.size < best_size) {
                    best_idx  = i;
                    best_size = s.size;
                }
            }
            if (best_idx != SIZE_MAX) {
                auto & best = slots_[best_idx];
                best.in_use = true;
                return best.ptr;
            }
        }

        const size_t cap = growth_cap_bytes();
        if (cap == SIZE_MAX || device_slot_bytes() + needed <= cap) {
            if (void * ptr = allocate_new_slot()) {
                return ptr;
            }
        }
        if (trim_ready_idle_slots() > 0) {
            if (void * ptr = allocate_new_slot()) {
                return ptr;
            }
        }
        if (trim_pending_idle_slots() > 0) {
            if (void * ptr = allocate_new_slot()) {
                return ptr;
            }
        }

        // Last resort: the unified-cache staging zone could not grow, so reuse
        // the best pending slot after its DMA completes. Mark it in-use before
        // dropping the mutex so another caller cannot select the same slot.
        sycl::event wait_event;
        void *      wait_ptr    = nullptr;
        bool        wait_needed = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t                      best_idx  = SIZE_MAX;
            size_t                      best_size = SIZE_MAX;
            for (size_t i = 0; i < slots_.size(); ++i) {
                auto & s = slots_[i];
                if (!slot_matches_queue(s)) {
                    continue;
                }
                if (!s.in_use && !s.trimming && s.size >= needed && s.size < best_size) {
                    best_idx  = i;
                    best_size = s.size;
                }
            }
            if (best_idx != SIZE_MAX) {
                auto & best = slots_[best_idx];
                wait_ptr    = best.ptr;
                if (best.has_pending_event) {
                    wait_event             = best.pending_event;
                    best.has_pending_event = false;
                    wait_needed            = true;
                }
                best.in_use = true;
            }
        }
        if (wait_ptr) {
            if (wait_needed) {
                try {
                    wait_event.wait_and_throw();
                } catch (...) {
                    // Event may be invalid after device reset — safe to ignore.
                }
            }
            return wait_ptr;
        }

        // The staging zone/pool is exhausted and no reusable slot exists.
        log_exhausted();
        return nullptr;
    }

    // Mark a previously acquired buffer as available for reuse.
    void release(void * ptr) {
        if (!ptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & s : slots_) {
            if (s.ptr == ptr) {
                s.in_use = false;
                return;
            }
        }
        // ptr not found — should not happen; log but don't crash.
        GGML_LOG_WARN("[staging_buffer_pool] release called with unknown ptr %p\n", ptr);
    }

    // Mark buffer as available for reuse with a pending async event.
    // acquire() prefers ready slots and new unified-cache-owned staging slots;
    // if it must reuse this exact slot, it waits before returning the buffer so
    // the async copy completes before the contents are overwritten.
    void release(void * ptr, sycl::event evt) {
        if (!ptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & s : slots_) {
            if (s.ptr == ptr) {
                s.in_use            = false;
                s.has_pending_event = true;
                s.pending_event     = std::move(evt);
                return;
            }
        }
        GGML_LOG_WARN("[staging_buffer_pool] release called with unknown ptr %p\n", ptr);
    }

    // Free all pooled buffers.  Must be called while no acquire is in flight.
    // Slots from the pinned_chunk_pool are NOT freed individually; the pool
    // owns their lifetime and reclaims them on destruction.
    void shutdown(sycl::queue & queue) {
        GGML_UNUSED(queue);
        release_all_idle("shutdown");
    }

    // Release all idle cached slots before recycling the host STAGING zone.
    // These handles are owned by the pool; freeing them here is normal owner
    // cleanup, not reset-side reclamation. A still in-use slot means a caller kept
    // a borrowed staging pointer across the graph boundary.
    bool release_all_idle(const char * reason) {
        // Drain pending BCS DMA events without holding the mutex, to avoid
        // deadlock with concurrent release() calls.
        drain_all();

        std::lock_guard<std::mutex> lock(mutex_);
        bool                        ok = true;
        for (const auto & s : slots_) {
            if (s.in_use) {
                GGML_LOG_ERROR(
                    "[staging_buffer_pool] live slot at release_all_idle reason=%s ptr=%p size=%zu device=%d "
                    "pending=%d trimming=%d owner=%d\n",
                    reason ? reason : "?", s.ptr, s.size, s.device_id, s.has_pending_event ? 1 : 0,
                    s.trimming ? 1 : 0, s.unified_handle.valid() ? 1 : 0);
                ok = false;
            }
        }
        if (!ok) {
            if (ggml_sycl::unified_alloc_strict_mode()) {
                GGML_ASSERT(false && "staging_buffer_pool release_all_idle found live slot");
            }
            return false;
        }

        for (auto & s : slots_) {
            if (!s.ptr) {
                continue;
            }
            release_slot_owner_locked(s);
        }
        slots_.clear();
        total_bytes_.store(0, std::memory_order_relaxed);
        return true;
    }

    // Wait for all pending async DMA events before a zone boundary check can
    // safely observe the underlying memory as reclaimed.  Must be called
    // before host_zone_boundary_check().
    //
    // IMPORTANT: releases the mutex before each event.wait() to avoid
    // deadlocking with release() calls from concurrent CPU worker threads.
    void drain_all() {
        for (;;) {
            sycl::event ev;
            bool        found = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto & s : slots_) {
                    if (s.has_pending_event) {
                        ev                  = s.pending_event;
                        s.has_pending_event = false;
                        found               = true;
                        break;
                    }
                }
            }
            if (!found) {
                break;
            }
            try {
                ev.wait_and_throw();
            } catch (...) {
            }
        }
    }

    size_t total_bytes() const { return total_bytes_.load(std::memory_order_relaxed); }

    size_t slot_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return slots_.size();
    }

  private:
    static void release_slot_owner_locked(slot & s) {
        ggml_sycl::alloc_registry::instance().unregister_alloc(s.ptr);
        if (s.unified_handle.valid()) {
            s.unified_handle = {};
        } else if (!s.from_pinned_pool) {
            GGML_ASSERT(false && "staging_buffer_pool slot without unified owner or pinned-pool owner");
        }
        // Pool-allocated slots: ownership stays with pinned_chunk_pool.
        s.ptr               = nullptr;
        s.size              = 0;
        s.device_id         = -1;
        s.context.reset();
        s.in_use            = false;
        s.has_pending_event = false;
        s.trimming          = false;
        s.from_pinned_pool  = false;
    }

    std::vector<slot>   slots_;
    mutable std::mutex  mutex_;
    std::atomic<size_t> total_bytes_{ 0 };
};

// Global staging buffer pool for SOA weight conversion in fill_reordered_host.
// Lives for the process lifetime; freed on shutdown or at exit.
staging_buffer_pool & ggml_sycl_staging_pool();

template <typename T> struct ggml_sycl_pool_alloc {
    ggml_sycl_pool * pool        = nullptr;
    T *              ptr         = nullptr;
    size_t           actual_size = 0;

    explicit ggml_sycl_pool_alloc(ggml_sycl_pool & pool) : pool(&pool) {}

    ggml_sycl_pool_alloc(ggml_sycl_pool & pool, size_t size) : pool(&pool) { alloc(size); }

    ~ggml_sycl_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    T * realloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        if (ptr) {
            pool->free(ptr, actual_size);
            ptr = nullptr;
        }
        return alloc(size);
    }

    // size is in number of elements. Null when the pool has no device memory for it: only for a caller that has another
    // route then.
    T * try_alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    // As try_alloc(), but refuses by name where it returns null: graph_compute catches the refusal and fails the compute.
    T * alloc(size_t size) {
        if (try_alloc(size) == nullptr && size != 0) {
            throw ggml_sycl_fallback_error("op temp pool: no device memory in the SCRATCH zone or outside the arena");
        }
        return ptr;
    }

    T * alloc(ggml_sycl_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() { return ptr; }

    ggml_sycl_pool_alloc()                                         = default;
    ggml_sycl_pool_alloc(const ggml_sycl_pool_alloc &)             = delete;
    ggml_sycl_pool_alloc(ggml_sycl_pool_alloc &&)                  = delete;
    ggml_sycl_pool_alloc & operator=(const ggml_sycl_pool_alloc &) = delete;
    ggml_sycl_pool_alloc & operator=(ggml_sycl_pool_alloc &&)      = delete;
};

// backend interface

// Bounds check for the per-device members below (data_device[],
// data_handle[], the xmx tiling handles, the MoE pointer tables).  Every device
// id that reaches those accessors today comes from get_current_device_id(),
// main_device, or a loop bounded by the live device count, so an out-of-range
// value is a caller bug rather than a runtime condition -- but the array is
// indexed on entry, before anything downstream could notice, so each accessor
// checks first.  One compare against a compile-time constant.
//
// THE RULE: every member of ggml_tensor_extra_gpu that subscripts a
// [GGML_SYCL_MAX_DEVICES] array or a ggml_sycl_device_slots member must bounds-check the index first -- via this
// helper, which is the canonical form.  As of llama.cpp-uc7s it is the ONLY
// form: this function body is the single place in this file that spells the
// bound out, both inside the struct and outside it.  A hand-written
// `d >= 0 && d < GGML_SYCL_MAX_DEVICES` reappearing anywhere else is a
// regression to collapse, not a style choice.  The other surviving mentions of
// GGML_SYCL_MAX_DEVICES here are array declarations, the slot alias, a
// full-range `for` loop bound, a clamp, and log-message text -- none of them
// guards.
//
// ENFORCEMENT: scripts/check-sycl-device-index-guard.sh, run by
// tests/test-sycl-device-index-policy.sh.  It discovers the per-device arrays
// from this struct rather than from a list, so a member or array added later is
// covered without editing anything, and it prints its own inventory -- ask the
// script for the counts instead of trusting a number written here, which is
// exactly what went stale before.  Note the script deliberately still ACCEPTS
// the inline-literal form: that kept it green while the copies were being
// collapsed, and a member looping over the full range needs it.  So the script
// enforces "guarded", not "collapsed"; the paragraph above is what enforces
// "collapsed", and only a reader does.
//
// The rule is stated rather than tallied because the tally was reported wrong
// three times, every time from one cause: a sweep keyed on how the guard was
// SPELLED.  A regex matching [dev]/[device] cannot match [owner_device]; one
// matching a single line cannot match the guard clang-format wrapped across
// two; one matching `d >= 0 && d < MAX` cannot match the negated early-return
// `d < 0 || d >= MAX`.  Each re-run returned the same wrong answer with the
// same confidence, because the blind spot was inside the check.  Key on the
// array names -- a fixed vocabulary -- never on the index spelling or the
// guard's shape.  Note this class of miss fails CLOSED: it under-reports, so
// the gap it leaves looks exactly like completed coverage.
static inline bool ggml_sycl_valid_device_index(int dev) {
    return dev >= 0 && dev < GGML_SYCL_MAX_DEVICES;
}

// Lazily-allocated weight-only extension of ggml_tensor_extra_gpu
// (llama.cpp-h9uv, right-sizing the 277,712 B struct GGML_SYCL_MAX_DEVICES=48
// produced). Holds state that applies ONLY to WEIGHT tensors: MoE expert
// pointer tables/storage, XMX MXFP4 tiled dequant caching, and the row-split
// TP synchronization events used by ggml_backend_sycl_split_buffer_set_tensor.
// None of this is ever touched for an activation or KV-view extra in a
// production code path (grep audit: every external site lives inside a MoE-
// or XMX-specific function, or in release_extra_gpu()'s generic sweep, which
// is null-guarded rather than lazily allocating -- see below). Moving it
// behind a lazily-constructed std::unique_ptr means the ~250 KB this struct
// carries is paid only by tensors that actually use it, not by the 838
// activation/view extras a single graph rebuild allocates and releases
// (llama.cpp-dfo0 plan task L1/L2 hardware evidence).
// Defined in ggml-sycl.cpp with the route that builds it (llama.cpp-7pvo).
struct moe_hybrid_decode_record;

// The NVFP4 resident decode route's memoized plan answer for one weight on one device: whether the plan puts every
// expert of the weight on the device at AOS. Walking the plan's experts is the costly part of the route's per-node
// question, and the answer changes only with the plan object, a mid-load replan (which keeps the object and bumps the
// epoch) or the weight's expert storage; those three are the key. The node's shapes, strides and ids are not in the
// key and are asked of every node.
struct ggml_sycl_moe_resident_decode_plan_memo {
    std::weak_ptr<const ggml_sycl::placement_plan> plan;
    uint64_t                                       replan_epoch       = 0;
    uint64_t                                       storage_generation = 0;
    bool                                           valid              = false;
    bool                                           all_aos            = false;
};

struct ggml_tensor_extra_gpu_weight_ext {
    dpct::event_ptr  events[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_STREAMS];  // events for synchronizing multiple GPUs

    // XMX tile-aligned MXFP4 layout (cached at first use). The layout record is
    // a non-owning view; this handle owns the allocation lifetime.
    size_t                xmx_mxfp4_tiled_size = 0;
    ggml_sycl::mem_handle xmx_mxfp4_tiled_handle[GGML_SYCL_MAX_DEVICES];

    // Temporary AoS staging for MXFP4 tiled conversion (host -> device).
    size_t                xmx_mxfp4_tiled_aos_staging_size[GGML_SYCL_MAX_DEVICES] = { 0 };
    ggml_sycl::mem_handle xmx_mxfp4_tiled_aos_staging_handle[GGML_SYCL_MAX_DEVICES];

    // Track async tile conversion completion for graph compatibility
    sycl::event xmx_mxfp4_tiled_conversion_evt[GGML_SYCL_MAX_DEVICES];
    bool        xmx_mxfp4_tiled_conversion_complete[GGML_SYCL_MAX_DEVICES] = { false };
    std::mutex  xmx_tiled_conversion_mutex[GGML_SYCL_MAX_DEVICES];  // Protect concurrent access

    // Accessor: resolve xmx_mxfp4_tiled through its owning smart handle.
    // An out-of-range dev returns nullptr, matching data_device_ptr() and the
    // "no usable pointer for this device" contract every caller already checks.
    void * xmx_tiled_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        auto resolved = xmx_mxfp4_tiled_handle[dev].resolve(dev);
        return resolved.ptr;
    }

    // Accessor: resolve xmx_mxfp4_tiled_aos_staging through its owning smart handle.
    void * xmx_staging_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        auto resolved = xmx_mxfp4_tiled_aos_staging_handle[dev].resolve(dev);
        return resolved.ptr;
    }

    // Raw accessor: resolves the underlying pointer-table handle regardless of validity.
    // Only use this inside ensure_moe_ptr_table for allocation lifecycle checks.
    void * moe_ptrs_ptr_raw(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        auto resolved = moe_expert_ptrs_handle[dev].resolve(dev);
        return resolved.ptr;
    }

    // Accessor: resolve the active pointer-table handle.
    // Returns nullptr when the device table is marked stale (host-only mode was active on the
    // last update_moe_ptr_table call) — prevents GPU kernels from reading evicted pointers.
    // Checked here rather than delegated: moe_device_table_valid[dev] is read
    // before moe_ptrs_ptr_raw() could report anything.
    void * moe_ptrs_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        if (!moe_device_table_valid[dev]) {
            return nullptr;
        }
        return moe_ptrs_ptr_raw(dev);
    }

    std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> invalidate_moe_ptr_table_cached_bundle_locked(int dev) {
        if (!ggml_sycl_valid_device_index(dev)) {
            return {};
        }
        ++moe_ptr_table_bundle_generation[dev];
        return std::move(moe_ptr_table_cached_bundle[dev]);
    }

    void invalidate_moe_ptr_table_cached_bundle(int dev) {
        if (!ggml_sycl_valid_device_index(dev)) {
            return;
        }
        std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> dropped;
        {
            std::lock_guard<std::mutex> lock(moe_ptr_table_bundle_mutex[dev]);
            dropped = invalidate_moe_ptr_table_cached_bundle_locked(dev);
        }
        dropped.reset();
    }

    std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> mark_moe_device_table_stale_locked(int dev) {
        if (!ggml_sycl_valid_device_index(dev)) {
            return {};
        }
        moe_device_table_valid[dev]          = false;
        moe_full_local_probe_generation[dev] = 0;
        moe_full_local_probe_layout[dev]     = GGML_LAYOUT_AOS;
        moe_full_local_probe_ok[dev]         = false;
        return invalidate_moe_ptr_table_cached_bundle_locked(dev);
    }

    // Marks `dev`'s device pointer table stale and forgets its full-local probe, so moe_ptrs_ptr() answers nullptr and
    // the next MUL_MAT_ID or preload rebuilds the table instead of trusting a pointer to an expert it no longer holds.
    void mark_moe_device_table_stale(int dev) {
        if (!ggml_sycl_valid_device_index(dev)) {
            return;
        }
        moe_device_table_valid[dev]          = false;
        moe_full_local_probe_generation[dev] = 0;
        moe_full_local_probe_layout[dev]     = GGML_LAYOUT_AOS;
        moe_full_local_probe_ok[dev]         = false;
        invalidate_moe_ptr_table_cached_bundle(dev);
    }

    bool build_moe_ptr_payload_from_handles(int                   dev,
                                            size_t                count,
                                            std::vector<void *> & payload,
                                            bool                  require_all    = false,
                                            bool                  require_device = false) const {
        payload.clear();
        if (!ggml_sycl_valid_device_index(dev)) {
            return false;
        }
        const auto & handles = moe_expert_handles[dev];
        if (handles.size() < count) {
            return false;
        }
        payload.assign(count, nullptr);
        size_t populated = 0;
        for (size_t i = 0; i < count; ++i) {
            const ggml_sycl::mem_handle & handle = handles[i];
            if (!ggml_sycl_mem_handle_has_identity(handle)) {
                if (require_all) {
                    return false;
                }
                continue;
            }
            auto resolved = handle.resolve(dev);
            if (!resolved.ptr) {
                if (require_all) {
                    return false;
                }
                continue;
            }
            if (require_device && !resolved.on_device) {
                return false;
            }
            payload[i] = resolved.ptr;
            ++populated;
        }
        return count == 0 || populated != 0;
    }

    // Layout-qualified payloads require an explicit logical extent. Keeping this
    // as a separate API makes layout validation without byte authority impossible.
    bool build_moe_layout_ptr_payload_from_handles(int                   dev,
                                                   size_t                count,
                                                   std::vector<void *> & payload,
                                                   bool                  require_all,
                                                   bool                  require_device,
                                                   ggml_layout_mode      layout,
                                                   size_t                expected_expert_bytes) const {
        payload.clear();
        if (!ggml_sycl_valid_device_index(dev) || expected_expert_bytes == 0) {
            return false;
        }
        const auto & handles = moe_expert_handles[dev];
        if (handles.size() < count) {
            return false;
        }
        payload.assign(count, nullptr);
        size_t populated = 0;
        for (size_t i = 0; i < count; ++i) {
            resolved_moe_expert_storage_record logical{};
            if (!resolve_moe_storage_record(static_cast<int>(i), layout, dev, expected_expert_bytes, &logical)) {
                if (require_all) {
                    return false;
                }
                continue;
            }
            auto resolved = logical.logical_handle.resolve(dev);
            if (!resolved.ptr || resolved.layout != layout) {
                if (require_all) {
                    return false;
                }
                continue;
            }
            if (require_device && !resolved.on_device) {
                return false;
            }
            payload[i] = logical.ptr;
            ++populated;
        }
        return count == 0 || populated != 0;
    }

    // MoE expert storage handles are the persistent ownership view for experts
    // returned by unified-cache allocation/registration. The key is
    // (layout, expert_id); each key may have multiple handles when the planner
    // intentionally materializes replicas on different devices. Device/location
    // are properties of each mem_handle, not of the container key. Pointer tables
    // below are transient kernel ABI payloads rebuilt from these handles or
    // route-local handles.
    static uint64_t moe_storage_handle_key(int expert_id, ggml_layout_mode layout) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layout)) << 32) | static_cast<uint32_t>(expert_id);
    }

    struct moe_expert_storage_record {
        ggml_sycl::mem_handle handle;
        // Producer-minted logical payload within handle's retained allocation
        // view. This is explicit because quantized AoS allocations may include
        // alignment padding that is not part of the expert tensor.
        size_t                logical_offset  = 0;
        size_t                logical_bytes   = 0;
        bool                  has_ready_event = false;
        sycl::event           ready_event;
    };

    bool remember_moe_storage_handle(int                   expert_id,
                                     ggml_layout_mode      layout,
                                     ggml_sycl::mem_handle h,
                                     const sycl::event *   ready_event,
                                     size_t                logical_offset,
                                     size_t                logical_bytes) {
        auto resolved = h.resolve();
        if (expert_id < 0 || !resolved.ptr || resolved.layout != layout || logical_bytes == 0 ||
            logical_offset > h.size() || logical_bytes > h.size() - logical_offset) {
            return false;
        }
        moe_expert_storage_record record;
        record.handle         = std::move(h);
        record.logical_offset = logical_offset;
        record.logical_bytes  = logical_bytes;
        if (ready_event) {
            record.has_ready_event = true;
            record.ready_event     = *ready_event;
        }
        auto &    records   = moe_expert_storage_handles[moe_storage_handle_key(expert_id, layout)];
        const int new_owner = resolved.on_device ? record.handle.device() : ggml_sycl::mem_handle::HOST_DEVICE;
        for (moe_expert_storage_record & existing : records) {
            const auto existing_resolved = existing.handle.resolve();
            const int  existing_owner = existing_resolved.on_device ? existing.handle.device() :
                                                                    ggml_sycl::mem_handle::HOST_DEVICE;
            if (existing_owner == new_owner) {
                existing = std::move(record);
                note_moe_storage_change(expert_id);
                return true;
            }
        }
        records.push_back(std::move(record));
        note_moe_storage_change(expert_id);
        return true;
    }

    struct resolved_moe_expert_storage_record {
        ggml_sycl::mem_handle logical_handle;
        void *                ptr           = nullptr;
        size_t                logical_bytes = 0;
        bool                  on_device     = false;
        bool                  has_ready_event = false;
        sycl::event           ready_event;

        explicit operator bool() const { return ptr != nullptr && logical_bytes != 0; }
    };

    // The only resolver for published logical expert records. It validates the
    // allocation generation via resolve(), exact owner/layout, and the producer-
    // minted logical range before returning a bounded slice. Consumers must use
    // ptr/logical_handle from this result rather than resolving the record base.
    bool resolve_moe_storage_record(int                                  expert_id,
                                    ggml_layout_mode                     layout,
                                    int                                  owner_device,
                                    size_t                               expected_bytes,
                                    resolved_moe_expert_storage_record * out) const {
        if (!out) {
            return false;
        }
        *out = {};
        const moe_expert_storage_record * record =
            find_moe_storage_handle_on_device(expert_id, layout, owner_device);
        if (!record || expected_bytes == 0 || record->logical_bytes != expected_bytes ||
            !record->handle.has_stable_owner_identity() ||
            record->logical_offset > record->handle.size() ||
            record->logical_bytes > record->handle.size() - record->logical_offset) {
            return false;
        }
        const auto base = record->handle.resolve(owner_device);
        if (!base.ptr || base.layout != layout ||
            (owner_device == ggml_sycl::mem_handle::HOST_DEVICE ? base.on_device :
             (!base.on_device || record->handle.device() != owner_device))) {
            return false;
        }
        ggml_sycl::mem_handle logical = record->handle.slice(record->logical_offset, record->logical_bytes);
        const auto            resolved = logical.resolve(owner_device);
        if (!resolved.ptr || resolved.layout != layout || resolved.on_device != base.on_device ||
            resolved.ptr != static_cast<uint8_t *>(base.ptr) + record->logical_offset) {
            return false;
        }
        out->logical_handle = std::move(logical);
        out->ptr            = resolved.ptr;
        out->logical_bytes  = record->logical_bytes;
        out->on_device      = resolved.on_device;
        out->has_ready_event = record->has_ready_event;
        if (record->has_ready_event) {
            out->ready_event = record->ready_event;
        }
        return true;
    }

    const moe_expert_storage_record * find_moe_storage_handle(int expert_id, ggml_layout_mode layout) const {
        if (expert_id < 0) {
            return nullptr;
        }
        auto it = moe_expert_storage_handles.find(moe_storage_handle_key(expert_id, layout));
        if (it == moe_expert_storage_handles.end() || it->second.empty()) {
            return nullptr;
        }
        return &it->second.front();
    }

    const moe_expert_storage_record * find_moe_storage_handle_on_device(int              expert_id,
                                                                        ggml_layout_mode layout,
                                                                        int              owner_device) const {
        if (expert_id < 0) {
            return nullptr;
        }
        auto it = moe_expert_storage_handles.find(moe_storage_handle_key(expert_id, layout));
        if (it == moe_expert_storage_handles.end()) {
            return nullptr;
        }
        for (const moe_expert_storage_record & record : it->second) {
            const auto resolved = record.handle.resolve();
            const int  owner = resolved.on_device ? record.handle.device() : ggml_sycl::mem_handle::HOST_DEVICE;
            if (owner == owner_device) {
                return &record;
            }
        }
        return nullptr;
    }

    // Every layout expert_id has a published record in on owner_device: what
    // the unified cache materialized, read from the records themselves.
    void moe_storage_layouts_on_device(int expert_id, int owner_device, std::vector<int> & layouts) const {
        layouts.clear();
        if (expert_id < 0) {
            return;
        }
        for (const auto & kv : moe_expert_storage_handles) {
            if (static_cast<uint32_t>(kv.first) != static_cast<uint32_t>(expert_id)) {
                continue;
            }
            for (const moe_expert_storage_record & record : kv.second) {
                const auto resolved = record.handle.resolve();
                const int  owner    = resolved.on_device ? record.handle.device() : ggml_sycl::mem_handle::HOST_DEVICE;
                if (owner == owner_device) {
                    layouts.push_back(static_cast<int>(kv.first >> 32));
                    break;
                }
            }
        }
    }

    bool forget_moe_storage_handle_on_device(int expert_id, ggml_layout_mode layout, int owner_device) {
        if (expert_id < 0) {
            return false;
        }

        bool erased = false;
        auto it     = moe_expert_storage_handles.find(moe_storage_handle_key(expert_id, layout));
        if (it != moe_expert_storage_handles.end()) {
            auto &       records = it->second;
            const size_t before  = records.size();
            records.erase(std::remove_if(records.begin(), records.end(),
                                         [&](const moe_expert_storage_record & record) {
                                             const auto resolved = record.handle.resolve();
                                             const int owner = resolved.on_device ? record.handle.device() :
                                                                                   ggml_sycl::mem_handle::HOST_DEVICE;
                                             return owner == owner_device;
                                         }),
                          records.end());
            erased = records.size() != before;
            if (records.empty()) {
                moe_expert_storage_handles.erase(it);
            }
        }

        if (ggml_sycl_valid_device_index(owner_device)) {
            const size_t slot = static_cast<size_t>(expert_id);
            if (slot < moe_expert_handles[owner_device].size()) {
                ggml_sycl::mem_handle table_handle = moe_expert_handles[owner_device][slot];
                auto                  resolved     = table_handle.resolve(owner_device);
                if (resolved.ptr && resolved.layout == layout && table_handle.device() == owner_device) {
                    moe_expert_handles[owner_device][slot] = ggml_sycl::mem_handle{};
                    if (slot < moe_expert_ptr_payload[owner_device].size()) {
                        moe_expert_ptr_payload[owner_device][slot] = nullptr;
                    }
                    mark_moe_device_table_stale(owner_device);
                    erased = true;
                }
            }
        }

        if (erased) {
            note_moe_storage_change(expert_id);
        }
        return erased;
    }

    bool take_moe_storage_handle_on_device(int                         expert_id,
                                           ggml_layout_mode            layout,
                                           int                         owner_device,
                                           moe_expert_storage_record * out_record) {
        if (expert_id < 0 || !out_record) {
            return false;
        }

        auto it = moe_expert_storage_handles.find(moe_storage_handle_key(expert_id, layout));
        if (it == moe_expert_storage_handles.end()) {
            return false;
        }

        auto & records = it->second;
        auto   rec_it  = std::find_if(records.begin(), records.end(), [&](const moe_expert_storage_record & record) {
            const auto resolved = record.handle.resolve();
            const int owner = resolved.on_device ? record.handle.device() : ggml_sycl::mem_handle::HOST_DEVICE;
            return owner == owner_device;
        });
        if (rec_it == records.end()) {
            return false;
        }

        *out_record = std::move(*rec_it);
        records.erase(rec_it);
        if (records.empty()) {
            moe_expert_storage_handles.erase(it);
        }

        if (ggml_sycl_valid_device_index(owner_device)) {
            const size_t slot = static_cast<size_t>(expert_id);
            if (slot < moe_expert_handles[owner_device].size()) {
                ggml_sycl::mem_handle table_handle = moe_expert_handles[owner_device][slot];
                auto                  resolved     = table_handle.resolve(owner_device);
                if (resolved.ptr && resolved.layout == layout && table_handle.device() == owner_device) {
                    moe_expert_handles[owner_device][slot] = ggml_sycl::mem_handle{};
                    if (slot < moe_expert_ptr_payload[owner_device].size()) {
                        moe_expert_ptr_payload[owner_device][slot] = nullptr;
                    }
                    mark_moe_device_table_stale(owner_device);
                }
            }
        }

        note_moe_storage_change(expert_id);
        return true;
    }

    void clear_moe_storage_handles() {
        moe_expert_storage_handles.clear();
        note_moe_storage_change(ggml_sycl::moe_storage_change_log::ALL);
    }

    void clear_moe_storage_handles_for_owner(int owner_device) {
        bool erased = false;
        for (auto it = moe_expert_storage_handles.begin(); it != moe_expert_storage_handles.end();) {
            auto &       records = it->second;
            const size_t before  = records.size();
            records.erase(std::remove_if(records.begin(), records.end(),
                                         [&](const moe_expert_storage_record & record) {
                                             const auto resolved = record.handle.resolve();
                                             const int owner = resolved.on_device ? record.handle.device() :
                                                                                   ggml_sycl::mem_handle::HOST_DEVICE;
                                             return owner == owner_device;
                                         }),
                          records.end());
            if (records.size() != before) {
                erased = true;
            }
            if (records.empty()) {
                it = moe_expert_storage_handles.erase(it);
                continue;
            }
            ++it;
        }
        if (erased) {
            note_moe_storage_change(ggml_sycl::moe_storage_change_log::ALL);
        }
    }

    // Moves the expert storage generation and logs the expert the move changed: moe_storage_change_log::ALL when it
    // changed every expert (a cleared store).
    void note_moe_storage_change(int32_t expert_id) {
        ++moe_expert_storage_generation;
        moe_expert_storage_changes.note(moe_expert_storage_generation, expert_id);
    }

    // MoE expert pointer table for per-expert layout access.
    // moe_expert_handles is the canonical table view and lifetime source.
    // moe_expert_ptr_payload is only the resolved raw-pointer kernel ABI payload
    // uploaded to the device table; it must not own or outlive the handles.
    // moe_expert_ptrs_leases covers the active transient table payload so graph
    // replay/direct dispatch retains the underlying mem_handles. It is keyed by
    // the cache entry each lease holds, so an expert move takes the leases on
    // the entry it retired without walking the table's leases.
    ggml_sycl::mem_handle moe_expert_ptrs_handle[GGML_SYCL_MAX_DEVICES];
    size_t                moe_expert_ptrs_size[GGML_SYCL_MAX_DEVICES]          = { 0 };
    bool                  moe_expert_ptrs_from_prealloc[GGML_SYCL_MAX_DEVICES] = { false };
    // Validity flag: set false when host-only pointer table mode is active (skip_device_copy=true).
    // Prevents stale device table from a prior token being used when VRAM was sufficient.
    bool                  moe_device_table_valid[GGML_SYCL_MAX_DEVICES]        = { false };
    // Backend contexts' moe_stream_payload records naming this weight (llama.cpp-o9uw). Each record holds a non-owning
    // pointer to the extra, so release_extra_gpu asserts none is left when the extra goes.
    std::atomic<uint32_t> moe_stream_payload_records{ 0 };
    std::unordered_map<uint64_t, std::vector<moe_expert_storage_record>> moe_expert_storage_handles;
    uint64_t                                                             moe_expert_storage_generation = 1;
    // Which expert each recent generation move changed, so a decision made at an older generation can re-check only
    // those experts (the hybrid decode record). Every move calls note_moe_storage_change(), so the log sees each.
    ggml_sycl::moe_storage_change_log                                    moe_expert_storage_changes;
    uint64_t                           moe_full_local_probe_generation[GGML_SYCL_MAX_DEVICES]          = {};
    ggml_layout_mode                   moe_full_local_probe_layout[GGML_SYCL_MAX_DEVICES]              = {};
    bool                               moe_full_local_probe_ok[GGML_SYCL_MAX_DEVICES]                  = {};
    // The NVFP4 resident decode route's plan answer per device, and per device a bit for each reason the route has
    // declined this weight under GGML_SYCL_MOE_ROUTE_LOG, so the route log names each reason once.
    ggml_sycl_moe_resident_decode_plan_memo         moe_resident_decode_plan[GGML_SYCL_MAX_DEVICES];
    uint32_t                                        moe_resident_decode_declines_logged[GGML_SYCL_MAX_DEVICES]  = {};
    // Per device, the expert storage generation at which the direct routes' publish of this weight's AOS slices from
    // its own buffer, with the table build after it, last left the full-local table unbuilt (0: never; the generation
    // starts at 1). A node at that generation does not publish again (ggml_sycl_moe_direct_ensure_aos_table).
    uint64_t                                        moe_direct_publish_failed_generation[GGML_SYCL_MAX_DEVICES] = {};
    // Batch-1 decode direct-dispatch eligibility and layout, per device; see
    // moe-decode-hostpath.hpp (llama.cpp-yx28).
    ggml_sycl::moe_decode_direct_stamp moe_decode_direct[GGML_SYCL_MAX_DEVICES];
    // The event-chained hybrid decode route's per-device record of every expert's executor and weight view, and the
    // stamp of the decision that built it (llama.cpp-7pvo). The record holds every expert's lease, as
    // moe_expert_handles holds the device experts', and is dropped where they are.
    ggml_sycl::moe_decode_direct_stamp              moe_hybrid_decode_stamp[GGML_SYCL_MAX_DEVICES];
    std::shared_ptr<const moe_hybrid_decode_record> moe_hybrid_decode[GGML_SYCL_MAX_DEVICES];
    uint64_t                           moe_planned_layout_generation[GGML_SYCL_MAX_DEVICES][2][2]      = {};
    ggml_layout_mode                   moe_planned_layout_cache[GGML_SYCL_MAX_DEVICES][2][2]           = {};
    bool                               moe_planned_layout_valid[GGML_SYCL_MAX_DEVICES][2][2]           = {};
    // Outcome of the MoE graph preload for this tensor, per device; see moe-graph-preload-stamp.hpp.
    ggml_sycl::moe_graph_preload_stamp moe_graph_preload[GGML_SYCL_MAX_DEVICES];
    // Prompt epoch whose post-prompt work this tensor has done, per device: the down-layout preparation before
    // decode, and the PP->TG refresh. See moe_post_prompt_work_due().
    uint64_t                           moe_post_prompt_prepared_epoch[GGML_SYCL_MAX_DEVICES]  = {};
    uint64_t                           moe_post_prompt_refreshed_epoch[GGML_SYCL_MAX_DEVICES] = {};
    // Per-device cached MoE expert route table (perf-recovery epic, track B,
    // llama.cpp-1tjn). Built once per (plan_generation, expert_storage_generation)
    // pair and consumed read-only by decode dispatch instead of re-resolving
    // every expert's route per token; see moe-route-table.hpp.
    ggml_sycl::moe_route_table         moe_route_tables[GGML_SYCL_MAX_DEVICES];
    std::vector<ggml_sycl::mem_handle> moe_expert_handles[GGML_SYCL_MAX_DEVICES];
    std::vector<void *>                moe_expert_ptr_payload[GGML_SYCL_MAX_DEVICES];
    ggml_sycl::moe_lease_bag           moe_expert_ptrs_leases[GGML_SYCL_MAX_DEVICES];
    mutable std::mutex                 moe_ptr_table_bundle_mutex[GGML_SYCL_MAX_DEVICES];
    mutable std::shared_ptr<const std::vector<ggml_sycl::mem_handle>>
                     moe_ptr_table_cached_bundle[GGML_SYCL_MAX_DEVICES];
    mutable uint64_t moe_ptr_table_bundle_generation[GGML_SYCL_MAX_DEVICES] = { 0 };

    // MoE compact pointer list (row-major by id) and missing flag.
    ggml_sycl::mem_handle moe_expert_ptrs_compact_handle[GGML_SYCL_MAX_DEVICES];
    size_t                moe_expert_ptrs_compact_size[GGML_SYCL_MAX_DEVICES]          = { 0 };
    size_t                moe_expert_ptrs_compact_capacity[GGML_SYCL_MAX_DEVICES]      = { 0 };
    bool                  moe_expert_ptrs_compact_from_prealloc[GGML_SYCL_MAX_DEVICES] = { false };
    bool                  moe_expert_ptrs_missing_from_prealloc[GGML_SYCL_MAX_DEVICES] = { false };
    ggml_sycl::mem_handle moe_expert_ptrs_missing_handle[GGML_SYCL_MAX_DEVICES];

    // Persistent per-tensor scratch for MXFP4 XMX-tiled grouped-decode
    // dispatch metadata (llama.cpp-b2yb). Content is rebuilt on every
    // dispatch -- routing is token-dependent -- but the underlying device
    // allocation's SIZE is a pure function of (topk, num_tokens, n_experts)
    // and does not vary call to call for a fixed batch shape, so only the
    // allocation is cached. Must be requested from a non-SCRATCH zone (see
    // mmvq_alloc_device_scratch's persistent= parameter) -- a bulk SCRATCH
    // reset does not preserve slices, and a cached handle in that zone would
    // dangle across the next reset.
    struct moe_grouped_scratch_slot {
        ggml_sycl::mem_handle experts_handle;
        ggml_sycl::mem_handle offsets_handle;
        ggml_sycl::mem_handle rows_handle;
        ggml_sycl::mem_handle chunk_groups_handle;
        ggml_sycl::mem_handle chunk_starts_handle;
        size_t                experts_capacity      = 0;
        size_t                offsets_capacity      = 0;
        size_t                rows_capacity         = 0;
        size_t                chunk_groups_capacity = 0;
        size_t                chunk_starts_capacity = 0;
    };

    moe_grouped_scratch_slot moe_grouped_scratch[GGML_SYCL_MAX_DEVICES];

    // Read accessors: nullptr on an out-of-range dev, as elsewhere in this struct.
    void * moe_compact_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        auto resolved = moe_expert_ptrs_compact_handle[dev].resolve(dev);
        return resolved.ptr;
    }

    int * moe_compact_missing_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        auto resolved = moe_expert_ptrs_missing_handle[dev].resolve(dev);
        return static_cast<int *>(resolved.ptr);
    }

    // MoE expert hotness tracking (per layer)
    std::vector<float> moe_expert_scores;
};

// Per-device state of an extra: one slot inside the struct, a table only when a second device is written
// (device-slots.hpp). Almost every tensor lives on one device.
template <typename T> using ggml_sycl_device_slots = ggml_sycl_per_device<T, GGML_SYCL_MAX_DEVICES>;

struct ggml_tensor_extra_gpu {
    std::atomic<int>                              refcount{ 1 };
    uint64_t                                      cache_uuid = 0;    // Monotonic cache identity for weights
    uint64_t                                      model_id   = 0;    // Model identifier for cache keys
    ggml_sycl_device_slots<void *>                data_device;       // 1 pointer for each device for split
                                                                     // tensors (legacy — use data_handle)
    ggml_sycl_device_slots<ggml_sycl::mem_handle> data_handle;       // Smart handles (P12 migration)
    ggml_sycl_device_slots<size_t>                data_device_size;  // Allocation sizes for data_device

    // Stamped by ggml_backend_sycl_buffer_init_tensor() from the owning compute
    // buffer's ggml_backend_sycl_buffer_context::alloc_generation (llama.cpp-dfo0,
    // plan task L2). Lets buffer_reset() tell a graph REUSE (extra stamped with
    // the current generation) from a graph REBUILD (extra stamped two
    // generations back, whose ggml_tensor struct has since been re-initialised
    // over the same ggml_init mem_buffer) without ever dereferencing the stale
    // tensor pointer. Meaningless for WEIGHTS-usage extras, which never go
    // through buffer_reset's COMPUTE branch.
    // Moved past the refcount/cache_uuid/.../data_device_size block (rather than
    // sitting inside it) so this single field's declaration doesn't split that
    // block's clang-format alignment group (llama.cpp-dfo0 plan task L2, quality
    // review c-z4cf #10).
    uint64_t alloc_generation = 0;

    // Set when the backend minted this extra for a root that had none
    // (ensure_root_extra), so the root lies outside every SYCL device buffer and
    // the extra is released only with its backend context.  The persistent
    // publishers must never leave a tenant-tagged handle in one, which would
    // outlive its graph.
    bool runtime_minted = false;

    // llama.cpp-asdt (plan task L2b, jemalloc-profile bug fix): set once, at
    // creation, by tiered_kv_buffer_init_tensor's view branch. Lets
    // release_extra_gpu() attribute an actual deletion to the KV-view live
    // counter (g_sycl_debug_live_kv_view_extra_count, common.cpp) regardless
    // of which code path's release call is the one that drops this extra's
    // refcount to zero -- a container-membership count (view_extras.size())
    // cannot see an extra that was popped from that container but leaked
    // because a release call was missing (exactly the bug this field's
    // counter caught: a shared entry's refcount was 1 + share_count, but the
    // eviction path released only once).
    //
    // Deliberately UNCONDITIONAL, not guarded by GGML_SYCL_PRIVATE_TESTING
    // (spec review round 1, c-hh2r #2; enumeration corrected in round 2,
    // c-p2eh #3): this struct is defined once in common.hpp and included by
    // every SYCL backend TU, but three ctest targets (test-mem-handle-wrong-
    // device, test-mem-handle-byte-contract, test-sycl-runtime-alloc; see
    // ggml/src/ggml-sycl/CMakeLists.txt) compile the SYCL TUs they need
    // directly WITH GGML_SYCL_PRIVATE_TESTING=1 and link the ordinary
    // (non-testing) libggml-sycl -- naming a fixed pair of TUs here would
    // rot the moment a target's source list changes, since the set is not
    // even identical across the three targets (e.g. test-sycl-runtime-alloc
    // compiles unified-cache.cpp but not mem-handle.cpp). A conditional
    // member here would make this one class have two different
    // layouts/sizes across TUs linked into the same binary -- an ODR
    // violation that is silently latent today (no member of this struct
    // happens to be touched from any of those directly-compiled TUs) and
    // would become memory corruption the moment one is. A bare `bool` costs
    // nothing next to the rest of this struct (the CORE struct, not the
    // events/XMX/MoE cluster llama.cpp-h9uv moved into
    // ggml_tensor_extra_gpu_weight_ext), so there is no reason to take the
    // risk for it. Only the counter and
    // its accessors stay guarded
    // below -- they are free functions, not part of this struct's layout,
    // so guarding them cannot cause an ODR mismatch.
    bool debug_is_kv_view_extra = false;

    // Weights only: whether every block of a Q4_K weight has one scale and one minimum for all its sub-blocks, decided
    // from the host bytes as they are uploaded (q4-int4-plan.hpp). Not fed when the route is off
    // (GGML_SYCL_Q4_K_INT4_ROWS=0, int4-rows in GGML_SYCL_DENSE_ROUTE_OFF, or a forced kernel); the int4 few-row route
    // takes a weight only when this says uniform. Unconditional, like the member above.
    ggml_sycl_q4_int4_scan q4_int4_scan;

    // Compatibility shim: resolve data_handle if set, else fall back to raw data_device.
    // Use this instead of data_device[dev] directly for incremental migration.
    // An out-of-range dev returns nullptr like any other "no usable pointer for
    // this device" case, so the ~60 call sites that already null-check need no
    // change; without it the very first statement below reads past the end of
    // data_handle[].
    void * data_device_ptr(int dev) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            return nullptr;
        }
        const auto & handle = data_handle[dev];
        if (handle.device() == dev || handle.device() == ggml_sycl::mem_handle::HOST_DEVICE) {
            auto resolved = handle.resolve(dev);
            if (resolved) {
                if (data_device[dev] != nullptr && data_device[dev] != resolved.ptr) {
                    static std::atomic<int> stale_raw_warns{ 0 };
                    if ((g_ggml_sycl_debug || g_ggml_sycl_handle_strict) &&
                        stale_raw_warns.fetch_add(1, std::memory_order_relaxed) < 16) {
                        GGML_LOG_WARN(
                            "[SYCL] extra data_handle/raw pointer mismatch dev=%d handle=%p raw=%p; "
                            "using mem_handle\n",
                            dev, resolved.ptr, data_device[dev]);
                    }
                }
                return resolved.ptr;
            }
        }
        void * ptr = data_device[dev];
        if (!ptr) {
            return nullptr;
        }
        const auto * info = ggml_sycl::alloc_registry::instance().lookup(ptr);
        if (info && info->type == ggml_sycl::alloc_type::DEVICE) {
            return info->device_id == dev ? ptr : nullptr;
        }
        if (info && (info->type == ggml_sycl::alloc_type::HOST_PINNED || info->type == ggml_sycl::alloc_type::SHARED)) {
            return ptr;
        }
        return nullptr;
    }

    // Checked form of data_device_ptr().  data_device_ptr() returns nullptr when
    // the legacy fallback finds a DEVICE allocation registered to a different
    // device; callers that skip the null check then do pointer arithmetic on it
    // and fault inside a device memcpy.  Prefer this at every dereference site.
    // An out-of-range dev is reported here rather than delegated: data_device_ptr()
    // indexes data_handle[dev] on entry, and the diagnostic below indexes all three
    // per-device arrays, so both would read out of bounds before this could report
    // anything.
    void * data_device_ptr_checked(int dev, const char * caller) const {
        if (!ggml_sycl_valid_device_index(dev)) {
            GGML_LOG_ERROR("[SYCL] %s: device index out of range: dev=%d (valid 0..%d)\n", caller ? caller : "?", dev,
                           GGML_SYCL_MAX_DEVICES - 1);
            GGML_ABORT("data_device_ptr_checked: device index out of range");
        }
        void * ptr = data_device_ptr(dev);
        if (ptr == nullptr) {
            GGML_LOG_ERROR(
                "[SYCL] %s: no usable device pointer for dev=%d "
                "(handle_dev=%d raw=%p size=%zu)\n",
                caller ? caller : "?", dev, data_handle[dev].device(), data_device[dev], data_device_size[dev]);
            GGML_ABORT("data_device_ptr_checked: no usable device pointer");
        }
        return ptr;
    }

    // Set data pointer for a device.  Updates both legacy data_device and the
    // smart handle.  Device pointers must go through the chunk-aware bridge so
    // arena-backed runtime storage is leased by the handle instead of being
    // cached as an unowned raw pointer.
    // An out-of-range dev aborts rather than being ignored.  There is no
    // sentinel to return, and dropping the write would leave the tensor with no
    // storage authority on that device -- the symptom would then surface far
    // away as a null pointer or a wrong result, which is the failure mode this
    // guard exists to prevent.  Same shape as data_device_ptr_checked().
    void set_data_device(int dev, void * ptr, ggml_layout_mode layout = GGML_LAYOUT_AOS, bool on_device = true) {
        if (!ggml_sycl_valid_device_index(dev)) {
            GGML_LOG_ERROR("[SYCL] set_data_device: device index out of range: dev=%d (valid 0..%d)\n", dev,
                           GGML_SYCL_MAX_DEVICES - 1);
            GGML_ABORT("set_data_device: device index out of range");
        }
        if (ptr) {
            data_device.slot(dev) = ptr;
            data_handle.slot(dev) = ggml_sycl::mem_handle::from_chunk_ptr(ptr, dev, layout, on_device,
                                                                          ggml_sycl::chunk_lease_site::TENSOR_EXTRA);
        } else {
            data_device.reset(dev);
            data_handle.reset(dev);
        }
    }

    // Handle-taking sibling of set_data_device() (llama.cpp-1df8). The raw-pointer
    // overload above always reconstructs a handle via from_chunk_ptr(), which is
    // correct ONLY when `ptr` resolves to an arena chunk lease -- for a pointer
    // backed by an EXTERNAL_EXACT allocation (e.g. the TP/runtime staging cache's
    // device buffer; see ggml_sycl_get_data_ptr_slow's staged_handle comment)
    // from_chunk_ptr() cannot find a chunk and silently downgrades to an
    // unprotected DIRECT handle with nothing keeping the allocation alive. Call
    // this instead when the caller already holds the OWNING handle so data_handle
    // shares that ownership directly, with no raw-pointer reconstruction step.
    // Not a general replacement for set_data_device(): only use it where the
    // caller's handle is itself the allocation's owner (or a share of it).
    void set_data_device_handle(int dev, ggml_sycl::mem_handle handle) {
        if (!ggml_sycl_valid_device_index(dev)) {
            GGML_LOG_ERROR("[SYCL] set_data_device_handle: device index out of range: dev=%d (valid 0..%d)\n", dev,
                           GGML_SYCL_MAX_DEVICES - 1);
            GGML_ABORT("set_data_device_handle: device index out of range");
        }
        auto resolved = handle.resolve(dev);
        if (!resolved.ptr) {
            data_device.reset(dev);
            data_handle.reset(dev);
            return;
        }
        data_device.slot(dev) = resolved.ptr;
        data_handle.slot(dev) = std::move(handle);
    }

    bool set_owned_data_device(int                     dev,
                               ggml_sycl::alloc_handle owner,
                               size_t                  bytes,
                               ggml_layout_mode        layout = GGML_LAYOUT_AOS) {
        // Aborts rather than returning false: `false` here already means "the
        // owner is not usable, fall back", a recoverable condition callers
        // handle.  Reusing it for an out-of-range dev would hide a caller bug
        // behind a plausible fallback path.
        if (!ggml_sycl_valid_device_index(dev)) {
            GGML_LOG_ERROR("[SYCL] set_owned_data_device: device index out of range: dev=%d (valid 0..%d)\n", dev,
                           GGML_SYCL_MAX_DEVICES - 1);
            GGML_ABORT("set_owned_data_device: device index out of range");
        }
        data_device.reset(dev);
        data_handle.reset(dev);
        data_device_size.reset(dev);
        if (!owner.ptr) {
            return false;
        }

        data_handle.slot(dev) = ggml_sycl::detail::from_legacy_owned_alloc(std::move(owner), layout);
        auto resolved         = data_handle[dev].resolve(dev);
        if (!resolved) {
            data_handle.reset(dev);
            return false;
        }
        data_device.slot(dev)      = resolved.ptr;
        data_device_size.slot(dev) = bytes;
        return true;
    }

    // Clear only tensor-storage authority. Backend metadata such as TP state,
    // layout policy, graph/MoE tables, and events is intentionally preserved.
    void clear_data_authority() {
        data_device.reset_all();
        data_handle.reset_all();
        data_device_size.reset_all();
        resolved_ptr.reset_all();
        resolved_gen.reset_all();
    }

    // Install storage for a synthetic direct slice/view tensor. The caller may
    // provide the source handle that resolved to ptr; when it matches, the
    // temporary tensor keeps the same lifetime/refcount authority. Otherwise we
    // fall back to a DIRECT handle and emit a bounded debug warning.
    void install_direct_slice_storage(int                           dev,
                                      void *                        ptr,
                                      size_t                        bytes,
                                      ggml_layout_mode              storage_layout = GGML_LAYOUT_AOS,
                                      bool                          on_device      = true,
                                      const ggml_sycl::mem_handle * source_handle  = nullptr) {
        // Checked before clear_data_authority() so a bad index cannot drop the
        // existing storage authority on the way to failing.  Aborts for the
        // same reason as set_data_device(): void return, no sentinel, and a
        // skipped install surfaces only much later.
        if (!ggml_sycl_valid_device_index(dev)) {
            GGML_LOG_ERROR("[SYCL] install_direct_slice_storage: device index out of range: dev=%d (valid 0..%d)\n",
                           dev, GGML_SYCL_MAX_DEVICES - 1);
            GGML_ABORT("install_direct_slice_storage: device index out of range");
        }

        clear_data_authority();

        data_device.slot(dev)      = ptr;
        data_device_size.slot(dev) = bytes;

        bool installed_source_handle = false;
        if (source_handle != nullptr && source_handle->valid()) {
            auto resolved = source_handle->resolve(dev);
            if (resolved.ptr == ptr) {
                data_handle.slot(dev)   = *source_handle;
                installed_source_handle = true;
            } else {
                static std::atomic<int> mismatch_warns{ 0 };
                if ((g_ggml_sycl_debug || g_ggml_sycl_handle_strict) &&
                    mismatch_warns.fetch_add(1, std::memory_order_relaxed) < 16) {
                    GGML_LOG_WARN(
                        "[SYCL] direct slice source handle mismatch dev=%d handle=%p slice=%p; "
                        "using direct handle\n",
                        dev, resolved.ptr, ptr);
                }
            }
        }

        if (!installed_source_handle) {
            data_handle.slot(dev) =
                on_device ?
                    ggml_sycl::mem_handle::from_chunk_ptr(ptr, dev, storage_layout, true,
                                                          ggml_sycl::chunk_lease_site::TENSOR_EXTRA) :
                    ggml_sycl::mem_handle::from_direct(ptr, storage_layout, false, ggml_sycl::mem_handle::HOST_DEVICE);
        }

        layout.mode        = storage_layout;
        layout.size        = bytes;
        layout.owns_memory = false;
        layout.device_id   = on_device ? dev : ggml_sycl::mem_handle::HOST_DEVICE;
        layout.data_ptr    = ptr;
    }

    // Cached layout pointer resolution — avoids repeated string hashing, mutex
    // acquisition, and hash map lookups in get_layout_ptr_impl() on the hot path.
    // Populated on first resolve; invalidated by setting resolved_gen to 0 on eviction.
    ggml_sycl_device_slots<void *>   resolved_ptr;
    ggml_sycl_device_slots<uint32_t> resolved_gen;  // generation counter
    optimize_feature optimized_feature = {};        // Must have = {} to ensure default member initializers apply

    // Unified layout descriptor (new system - coexists with optimize_feature during migration)
    tensor_layout_info layout;
    bool               layout_dirty = false;                // Weight data overwritten; layout must be re-materialized

    // The order of the bytes in the tensor's own range (tensor->data). It is written only by code that writes those
    // bytes (ggml_backend_sycl_buffer_set_tensor, ggml_backend_sycl_set_tensor_async when its write went to the own
    // range, a whole-tensor ggml_backend_sycl_buffer_cpy_tensor, which takes the source's, and the in-place reorders
    // reorder_tensor_to_soa and convert_tensor_to_coalesced); a cache-side copy in another layout never changes it.
    // optimized_feature and layout record what a kernel last resolved, which may be such a copy.
    // ggml_backend_sycl_buffer_get_tensor decides from this field of the root tensor's extra alone. It is not
    // complete. These writers of the own range do not keep it right: the destination of
    // ggml_backend_sycl_cpy_tensor_async (not wired: the backend interface's cpy_tensor_async slot is NULL), of a
    // cpy_tensor into a view, and a partial ggml_backend_sycl_buffer_memset_tensor do not write it; a partial
    // ggml_backend_sycl_buffer_set_tensor or ggml_backend_sycl_set_tensor_async records AOS for the whole range; a
    // write through a view records on the view's own extra (tensor->extra; init_tensor gives a view in a SYCL buffer
    // its own extra), or nowhere when the view has none, while the reader decides from the root's; tied-weight
    // aliases share one extra and so one record. ggml_backend_sycl_get_tensor_async does not consult it and returns
    // the stored bytes.
    ggml_layout_mode own_data_layout = GGML_LAYOUT_AOS;

    tp_layer_type tp_type        = tp_layer_type::TP_NONE;  // Cached TP type (set once, avoids string compare)
    bool          tp_type_cached = false;                   // Whether tp_type has been computed

    // Tensor Parallelism sharding info
    // When TP is enabled, this tensor may hold only a shard of the full weight
    bool    tp_sharded        = false;  // True if this tensor holds a shard
    bool    tp_usm_host       = false;  // True if allocated with malloc_host (cross-device accessible)
    int64_t tp_original_ne[4] = { 0 };  // Original (full) dimensions before sharding
    int64_t tp_local_ne[4]    = { 0 };  // Local dimensions of the shard
    int64_t tp_offset_ne[4]   = { 0 };  // Offset into the original tensor
    int     tp_rank           = 0;      // Which rank this shard belongs to
    int     tp_world_size     = 1;      // Total number of ranks

    // MoE expert ID for per-expert slice tensors dispatched by mul_mat_id.
    // Set to >= 0 when this extra belongs to a per-expert slice; -1 otherwise.
    // Used by ggml_backend_sycl_get_weight_cache_key to generate the correct
    // expert-specific cache key (with ":eN" suffix) matching registration keys.
    int moe_expert_id = -1;

    // Weight-only extension (llama.cpp-h9uv): MoE expert tables, XMX MXFP4
    // tiled dequant cache, and split-buffer TP events. Lazily constructed by
    // weight()/weight()-forwarding methods on first touch from a weight-only
    // code path; stays null for every activation/view extra, which is the
    // entire point of the split -- see the comment on
    // ggml_tensor_extra_gpu_weight_ext above. Kept public like every other
    // member of this struct; prefer the forwarding methods below over poking
    // at it directly outside common.hpp so a missing entry point isn't
    // reinvented at a new call site.
    std::unique_ptr<ggml_tensor_extra_gpu_weight_ext> weight_ext;

    // Lazily default-constructs weight_ext if absent and returns a reference.
    // Only call this from a code path that legitimately deals with a weight
    // tensor (MoE dispatch, XMX tiling, split-buffer TP setup) -- calling it
    // from a generic per-extra sweep (like release_extra_gpu) would force-
    // allocate the ~250 KB extension for every activation extra too, exactly
    // undoing the point of this split. release_extra_gpu() therefore never
    // calls this; it null-checks weight_ext directly instead.
    ggml_tensor_extra_gpu_weight_ext & weight() {
        if (!weight_ext) {
            weight_ext = std::make_unique<ggml_tensor_extra_gpu_weight_ext>();
        }
        return *weight_ext;
    }

    // Nested-type aliases so `ggml_tensor_extra_gpu::moe_expert_storage_record`
    // and `ggml_tensor_extra_gpu::resolved_moe_expert_storage_record` (used as
    // qualified type names at ~17 call sites in ggml-sycl.cpp) keep resolving
    // after the underlying definitions moved into ggml_tensor_extra_gpu_weight_ext.
    using moe_expert_storage_record          = ggml_tensor_extra_gpu_weight_ext::moe_expert_storage_record;
    using resolved_moe_expert_storage_record = ggml_tensor_extra_gpu_weight_ext::resolved_moe_expert_storage_record;

    // Same reason as the type aliases above: `ggml_tensor_extra_gpu::
    // moe_storage_handle_key(...)` is called qualified at a couple of sites
    // (it needs no instance -- it is a pure key encoder), so it keeps a
    // static forwarder here rather than only existing on the extension.
    static uint64_t moe_storage_handle_key(int expert_id, ggml_layout_mode layout) {
        return ggml_tensor_extra_gpu_weight_ext::moe_storage_handle_key(expert_id, layout);
    }

    // Thin forwarders to the weight-only extension. Signatures are IDENTICAL
    // to the pre-split methods so every existing call site is unchanged.
    // Read-only accessors return the "not present" default (nullptr/false/
    // cleared-and-false) without allocating weight_ext; mutators lazily
    // create it via weight() since they only run for a tensor that is, by
    // construction, already being treated as a weight/MoE tensor.
    void * xmx_tiled_ptr(int dev) const { return weight_ext ? weight_ext->xmx_tiled_ptr(dev) : nullptr; }

    void * xmx_staging_ptr(int dev) const { return weight_ext ? weight_ext->xmx_staging_ptr(dev) : nullptr; }

    void * moe_ptrs_ptr_raw(int dev) const { return weight_ext ? weight_ext->moe_ptrs_ptr_raw(dev) : nullptr; }

    void * moe_ptrs_ptr(int dev) const { return weight_ext ? weight_ext->moe_ptrs_ptr(dev) : nullptr; }

    void * moe_compact_ptr(int dev) const { return weight_ext ? weight_ext->moe_compact_ptr(dev) : nullptr; }

    int * moe_compact_missing_ptr(int dev) const {
        return weight_ext ? weight_ext->moe_compact_missing_ptr(dev) : nullptr;
    }

    bool build_moe_ptr_payload_from_handles(int                   dev,
                                            size_t                count,
                                            std::vector<void *> & payload,
                                            bool                  require_all    = false,
                                            bool                  require_device = false) const {
        payload.clear();
        if (weight_ext) {
            return weight_ext->build_moe_ptr_payload_from_handles(dev, count, payload, require_all, require_device);
        }
        return count == 0 && ggml_sycl_valid_device_index(dev);
    }

    bool build_moe_layout_ptr_payload_from_handles(int                   dev,
                                                   size_t                count,
                                                   std::vector<void *> & payload,
                                                   bool                  require_all,
                                                   bool                  require_device,
                                                   ggml_layout_mode      layout,
                                                   size_t                expected_expert_bytes) const {
        payload.clear();
        if (weight_ext) {
            return weight_ext->build_moe_layout_ptr_payload_from_handles(dev, count, payload, require_all,
                                                                         require_device, layout, expected_expert_bytes);
        }
        return count == 0 && ggml_sycl_valid_device_index(dev) && expected_expert_bytes != 0;
    }

    bool remember_moe_storage_handle(int                   expert_id,
                                     ggml_layout_mode      layout,
                                     ggml_sycl::mem_handle h,
                                     const sycl::event *   ready_event,
                                     size_t                logical_offset,
                                     size_t                logical_bytes) {
        return weight().remember_moe_storage_handle(expert_id, layout, std::move(h), ready_event, logical_offset,
                                                    logical_bytes);
    }

    bool resolve_moe_storage_record(int                                  expert_id,
                                    ggml_layout_mode                     layout,
                                    int                                  owner_device,
                                    size_t                               expected_bytes,
                                    resolved_moe_expert_storage_record * out) const {
        if (weight_ext) {
            return weight_ext->resolve_moe_storage_record(expert_id, layout, owner_device, expected_bytes, out);
        }
        if (out) {
            *out = {};
        }
        return false;
    }

    const moe_expert_storage_record * find_moe_storage_handle(int expert_id, ggml_layout_mode layout) const {
        return weight_ext ? weight_ext->find_moe_storage_handle(expert_id, layout) : nullptr;
    }

    const moe_expert_storage_record * find_moe_storage_handle_on_device(int              expert_id,
                                                                        ggml_layout_mode layout,
                                                                        int              owner_device) const {
        return weight_ext ? weight_ext->find_moe_storage_handle_on_device(expert_id, layout, owner_device) : nullptr;
    }

    void moe_storage_layouts_on_device(int expert_id, int owner_device, std::vector<int> & layouts) const {
        if (weight_ext) {
            weight_ext->moe_storage_layouts_on_device(expert_id, owner_device, layouts);
        } else {
            layouts.clear();
        }
    }

    bool forget_moe_storage_handle_on_device(int expert_id, ggml_layout_mode layout, int owner_device) {
        return weight_ext && weight_ext->forget_moe_storage_handle_on_device(expert_id, layout, owner_device);
    }

    bool take_moe_storage_handle_on_device(int                         expert_id,
                                           ggml_layout_mode            layout,
                                           int                         owner_device,
                                           moe_expert_storage_record * out_record) {
        return weight_ext && weight_ext->take_moe_storage_handle_on_device(expert_id, layout, owner_device, out_record);
    }

    void clear_moe_storage_handles() {
        if (weight_ext) {
            weight_ext->clear_moe_storage_handles();
        }
    }

    void clear_moe_storage_handles_for_owner(int owner_device) {
        if (weight_ext) {
            weight_ext->clear_moe_storage_handles_for_owner(owner_device);
        }
    }
};

void retain_extra_gpu(ggml_tensor_extra_gpu * extra);
void release_extra_gpu(ggml_tensor_extra_gpu * extra, std::vector<queue_ptr> streams = {});
void reset_extra_gpu(ggml_tensor_extra_gpu * extra);  // to the state of a new one; the caller holds the only reference

#if defined(GGML_SYCL_PRIVATE_TESTING)
// llama.cpp-asdt (plan task L2b, jemalloc-profile bug fix): counts extras
// currently marked debug_is_kv_view_extra that have NOT yet actually been
// deleted -- release_extra_gpu() decrements it exactly where it deletes such
// an extra, regardless of which call site's release was the one that
// dropped the refcount to zero. Unlike a container-membership count
// (ctx->view_extras.size()), this cannot be fooled by an entry that was
// popped from tracking but never actually freed. Single-threaded test use
// only, like every other GGML_SYCL_PRIVATE_TESTING debug counter here.
extern std::atomic<size_t> g_sycl_debug_live_kv_view_extra_count;
#endif

// =============================================================================
// Helper: Get effective reorder_mode from unified layout.mode or legacy path
// =============================================================================
static inline layout_mode get_effective_layout_mode(const ggml_tensor_extra_gpu * extra) {
    if (!extra) {
        return GGML_LAYOUT_AOS;
    }

    if (extra->layout.mode != GGML_LAYOUT_AOS) {
        return extra->layout.mode;
    }

    switch (extra->optimized_feature.get_reorder()) {
        case reorder_mode::SOA:
            return GGML_LAYOUT_SOA;
        case reorder_mode::COALESCED:
            return GGML_LAYOUT_COALESCED;
        default:
            return GGML_LAYOUT_AOS;
    }
}

static inline reorder_mode get_effective_reorder_mode(const ggml_tensor_extra_gpu * extra) {
    const layout_mode mode = get_effective_layout_mode(extra);

    switch (mode) {
        case GGML_LAYOUT_SOA:
            return reorder_mode::SOA;
        case GGML_LAYOUT_COALESCED:
            return reorder_mode::COALESCED;
        case GGML_LAYOUT_MXFP4_I8:
        case GGML_LAYOUT_MXFP4_DPAS:
        case GGML_LAYOUT_XMX_TILED:
        case GGML_LAYOUT_XMX_TILED_BUNDLE4:
        case GGML_LAYOUT_XMX_GEMM_TILED:
        case GGML_LAYOUT_ONEDNN_PACKED:
        case GGML_LAYOUT_ONEDNN_WOQ:
            return reorder_mode::NONE;  // Specialized layouts use separate dispatch
        default:
            return reorder_mode::NONE;
    }
}

static inline bool ggml_sycl_layout_is_soa(const ggml_tensor_extra_gpu * extra) {
    return get_effective_layout_mode(extra) == GGML_LAYOUT_SOA;
}

static inline bool ggml_sycl_layout_is_coalesced(const ggml_tensor_extra_gpu * extra) {
    return get_effective_layout_mode(extra) == GGML_LAYOUT_COALESCED;
}

static inline bool ggml_sycl_layout_is_tiled(const ggml_tensor_extra_gpu * extra) {
    const layout_mode mode = get_effective_layout_mode(extra);
    return mode == GGML_LAYOUT_XMX_TILED || mode == GGML_LAYOUT_XMX_TILED_BUNDLE4;
}

static inline bool ggml_sycl_layout_is_reordered(const ggml_tensor_extra_gpu * extra) {
    return get_effective_layout_mode(extra) != GGML_LAYOUT_AOS;
}

static inline bool ggml_sycl_layout_is_soa_or_coalesced(const ggml_tensor_extra_gpu * extra) {
    const layout_mode mode = get_effective_layout_mode(extra);
    return mode == GGML_LAYOUT_SOA || mode == GGML_LAYOUT_COALESCED;
}

// Check if a tensor's dimensions support COALESCED layout.
// Q8_0 supports a padded tail tile; older fixed-tile formats still require
// an exact tile multiple until their consumers use padded row strides too.
static inline bool ggml_sycl_layout_supports_coalesced(const ggml_tensor * tensor) {
    if (!tensor || !is_coalesced_supported(tensor->type)) {
        return false;
    }
    const int64_t ncols      = tensor->ne[0];
    int           block_size = 0;

    switch (tensor->type) {
        case GGML_TYPE_Q4_0:
            block_size = QK4_0;
            break;
        case GGML_TYPE_Q8_0:
            block_size = QK8_0;
            break;
        case GGML_TYPE_Q6_K:
            block_size = QK_K;
            break;
        case GGML_TYPE_MXFP4:
            block_size = QK_MXFP4;
            break;
        default:
            return false;
    }
    if (block_size == 0) {
        return false;
    }
    if ((ncols % block_size) != 0) {
        return false;
    }
    const int64_t blocks_per_row = ncols / block_size;
    if (tensor->type == GGML_TYPE_Q8_0) {
        return blocks_per_row > 0;
    }
    return (blocks_per_row % MMVQ_COALESCED_TILE_BLOCKS) == 0;
}

// Accessors for backend-managed layout metadata
inline const ggml_tensor_layout * ggml_sycl_get_layout_info(const ggml_tensor * tensor) {
    return tensor ? tensor->layout : nullptr;
}

// Get the correct data pointer for a tensor on a specific device
// For TP buffers, returns device-specific pointer; otherwise returns tensor->data
// In TP mode, if returning tensor->data, stages it to USM memory first
inline void ggml_sycl_refresh_cached_input_ptr(void *       dst,
                                               const void * src,
                                               size_t       bytes,
                                               int          device,
                                               const char * file     = __builtin_FILE(),
                                               int          line     = __builtin_LINE(),
                                               const char * function = __builtin_FUNCTION()) {
    if (dst == nullptr || src == nullptr || bytes == 0) {
        return;
    }
    // During graph recording, do NOT submit memcpy to refresh INPUT data.
    // graph_prestage_leaf_tensors already copied the data before recording
    // started, and submitting queue.memcpy() during recording creates a
    // memcpy node in the SYCL graph which exec_graph->update() rejects
    // ("memcpy nodes are not supported for update").
    if (ggml_sycl_graph_recording_active()) {
        return;
    }
    sycl::queue &    q     = ggml_sycl_get_device(device).default_queue();
    sycl::usm::alloc alloc = ggml_sycl_get_alloc_type(dst);
    if (alloc == sycl::usm::alloc::device) {
        const bool            avoid_wait = ggml_sycl_graph_inflight_count() > 0;
        ggml_sycl::mem_handle dst_handle = ggml_sycl_memcpy_handle_for_raw_ptr(dst, device);
        ggml_sycl::mem_handle src_handle = ggml_sycl_memcpy_handle_for_raw_ptr(const_cast<void *>(src), device);
        if (avoid_wait) {
            (void) ggml_sycl::mem_copy_async(dst_handle, src_handle, bytes, q, {}, file, line, function);
        } else {
            ggml_sycl::mem_copy(dst_handle, src_handle, bytes, q, {}, file, line, function);
        }
        return;
    }
    // Host/shared/unknown: use CPU memcpy
    std::memcpy(dst, src, bytes);
}

// Cold path: full resolution chain (tiered cache, get_pointer_type, staging).
// Defined in ggml-sycl.cpp to avoid inlining a 100-line function.
void * ggml_sycl_get_data_ptr_slow(const ggml_tensor * tensor, int device);

// Bytes of `tensor` that ordinary device kernels read from host memory in place,
// or 0: weights, control-vector storage, device USM, flagged INPUT tensors and
// anything in the KV-host buft count 0. A COPY source counts, and so does a
// host-resident op output, which the prestage stages as an INPUT when another
// split produced it but which only staging-aware consumers read from there
// (ggml_sycl_prestage_reports_bytes in prestage-class.hpp). `src_buft` is the
// buffer type the tensor lives in. The resolver counter below and the GRAPH-STAGE
// cohort read this predicate; the prestage reads the same class rule.
size_t ggml_sycl_prestage_needs_device_copy(const ggml_tensor *        tensor,
                                            ggml_backend_buffer_type_t src_buft,
                                            int                        device);

// Depth of device-graph dispatch on this thread. A resolver return is only a
// zero-copy read of a staged source while a device kernel is being dispatched.
extern thread_local int g_ggml_sycl_device_dispatch_depth;

// Opened at the entry of ggml_backend_sycl_graph_compute_unchecked, so every
// device kernel that call dispatches runs inside it.
struct ggml_sycl_device_dispatch_region {
    ggml_sycl_device_dispatch_region() { ++g_ggml_sycl_device_dispatch_depth; }

    ~ggml_sycl_device_dispatch_region() { --g_ggml_sycl_device_dispatch_depth; }

    ggml_sycl_device_dispatch_region(const ggml_sycl_device_dispatch_region &)             = delete;
    ggml_sycl_device_dispatch_region & operator=(const ggml_sycl_device_dispatch_region &) = delete;
};

// Closes the device-dispatch region for its scope. A host executor resolves the
// pointers of tensors it reads and writes itself on the dispatching thread;
// those resolutions are not device kernels reading a staged source.
struct ggml_sycl_host_executor_region {
    ggml_sycl_host_executor_region() : saved_depth(g_ggml_sycl_device_dispatch_depth) {
        g_ggml_sycl_device_dispatch_depth = 0;
    }

    ~ggml_sycl_host_executor_region() { g_ggml_sycl_device_dispatch_depth = saved_depth; }

    ggml_sycl_host_executor_region(const ggml_sycl_host_executor_region &)             = delete;
    ggml_sycl_host_executor_region & operator=(const ggml_sycl_host_executor_region &) = delete;

  private:
    const int saved_depth;
};

// Called from a resolver branch that is about to hand a HOST_PINNED/SHARED
// pointer to a device kernel. Counts the resolution, in the bucket of the
// current offload phase, when the calling thread is inside the device-dispatch
// region and `tensor`, or the root it views, is a source the prestage copies.
// The branches that call it are the host-returning ones of the inline resolver,
// the slow resolver (its per-graph cache hit included) and the persistent
// builder's get_tensor_ptr_fast. A pointer taken from an extra's data_device
// or the tiered cache is not examined, so the count is a lower bound.
void ggml_sycl_resolver_count_host_return(const ggml_tensor * tensor, int device);

// The count `ggml_sycl_resolver_count_host_return` accumulated in the bucket
// `phase` falls in: PP, TG, or every other phase.
uint64_t ggml_sycl_resolver_host_returns_to_device(ggml_sycl::offload_phase phase);

inline bool ggml_sycl_checked_size_add(size_t a, size_t b, size_t & out) {
    if (b > SIZE_MAX - a) return false;
    out = a + b;
    return true;
}

inline bool ggml_sycl_checked_size_mul(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

inline const ggml_tensor * ggml_sycl_view_root_and_offset(const ggml_tensor * tensor, size_t & view_offs) {
    constexpr size_t       max_view_depth = 64;
    const ggml_tensor *    visited[max_view_depth]{};
    size_t                 depth = 0;
    view_offs                    = 0;
    const ggml_tensor * cur      = tensor;
    size_t              next     = 0;
    while (cur && cur->view_src) {
        if (depth == max_view_depth) {
            view_offs = 0;
            return nullptr;
        }
        for (size_t i = 0; i < depth; ++i) {
            if (visited[i] == cur) {
                view_offs = 0;
                return nullptr;
            }
        }
        visited[depth++] = cur;
        if (!ggml_sycl_checked_size_add(view_offs, cur->view_offs, next)) {
            view_offs = 0;
            return nullptr;
        }
        view_offs = next;
        cur = cur->view_src;
    }
    return cur;
}

// Compute the maximum byte reachable through tensor strides, including the
// complete element/block at that address. False means malformed shape or
// arithmetic overflow; callers must reject rather than treating it as empty.
// This common helper is shared by the core backend and bounded binbcast submit.
inline bool ggml_sycl_checked_tensor_span_bytes(const ggml_tensor * tensor, size_t & span) {
    span = 0;
    if (!tensor) return false;
    size_t max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) return false;
        size_t term = 0;
        if (!ggml_sycl_checked_size_mul(static_cast<size_t>(tensor->ne[i] - 1), tensor->nb[i], term) ||
            !ggml_sycl_checked_size_add(max_offset, term, max_offset)) {
            span = 0;
            return false;
        }
    }
    return ggml_sycl_checked_size_add(max_offset, ggml_type_size(tensor->type), span);
}

// llama.cpp-2gag M3: may a tensor's cached DIRECT-kind handle -- and its raw
// data_device[] twin, which set_data_device() writes together with it -- be
// trusted without re-validation? A DIRECT handle by contract skips the
// generation check and returns its cached pointer forever (mem-handle.hpp),
// which is sound only for tensors whose owner re-publishes a fresh handle
// before every use. GGML_TENSOR_FLAG_INPUT tensors qualify (stable
// malloc_host addresses, refreshed in place by set_tensor). A DIRECT handle
// on anything else can have been minted from a transient staging
// allocation whose TLSF pool later re-dealt the address to a foreign tenant
// -- the proven llama.cpp-2gag corruption -- and no consult site can detect
// that: the alloc_registry raw-pointer fallback is NOT fail-closed either,
// because a freed pool suballocation still lies inside its live registered
// chunk, so interior lookup happily blesses the stale address. Legitimate
// long-lived handles are WEIGHT/CHUNK_LEASE/ARENA_* kinds (register_host_
// weight returns from_weight_lease_locked; arena-backed pointers get chunk
// leases from from_chunk_ptr), so refusing DIRECT here does not touch them.
// Callers that fail this test must fall through to re-deriving resolution
// (tiered cache / staging / tensor->data), never consult
// extra->data_device_ptr() for the tensor.
//
// rev-2gag F2: kind() DEFAULTS to DIRECT on an empty (never-populated)
// handle, so without the valid() check this predicate also untrusted every
// unpopulated data_handle[device] slot across the ~20 write sites that rely
// on the unenforced "leave it default-constructed until first use"
// convention. Benign today (an untrusted empty handle still correctly falls
// through, since resolve() on it returns nothing either way), but the
// predicate should say what it means: an empty handle isn't a stale DIRECT
// handle, it's simply not populated yet.
inline bool ggml_sycl_direct_handle_trust_ok(const ggml_tensor * tensor, const ggml_sycl::mem_handle & handle) {
    // rev-2gag (post-c-1p1o nit): kind() first -- a plain member read that
    // short-circuits before valid()'s per-handle spin lock, sparing every
    // WEIGHT/ARENA/CHUNK_LEASE handle (the overwhelming majority of resolves)
    // an atomic RMW they don't need. Semantically identical to checking
    // valid() first; only the hot-path cost changes.
    //
    // An OWNING DIRECT handle (from_owned_alloc) is trusted too: the 2gag hazard
    // is a raw alias whose allocation was released and re-dealt, and an owning
    // handle holds its allocation until the last copy dies. Refusing it made
    // every cross-device routed op (simple consumer route: activations staged
    // onto the weight-owning device) resolve to null there and fault the GPU.
    return handle.kind() != ggml_sycl::mem_handle_kind::DIRECT || !handle.valid() ||
           (tensor->flags & GGML_TENSOR_FLAG_INPUT) != 0 || handle.owns_allocation();
}

// Hot path: 2 dereferences + 1 null check for common case (model fits in VRAM)
// Input tensor refresh is handled by set_tensor (scheduler) and graph_refresh_input_tensors (replay),
// NOT here — calling refresh here would add get_pointer_type() driver round-trips to every resolution.
inline void * ggml_sycl_get_data_ptr(const ggml_tensor * tensor, int device) {
    if (tensor == nullptr) {
        return nullptr;
    }
    // Views must resolve through their root tensor for the requested device
    // before trusting the view's own cached direct handle. A view direct handle
    // can reflect an earlier host/main-device storage value.
    if (tensor->view_src != nullptr) {
        size_t              view_offs = 0;
        const ggml_tensor * base      = ggml_sycl_view_root_and_offset(tensor, view_offs);
        if (!base) return nullptr;

        void * base_ptr             = nullptr;
        bool   base_on_device       = false;
        bool   base_owned_elsewhere = false;

        if (base->extra != nullptr && ggml_sycl_valid_device_index(device)) {
            auto *       base_extra = static_cast<ggml_tensor_extra_gpu *>(base->extra);
            const auto & handle     = base_extra->data_handle[device];
            if (handle.device() == device || handle.device() == ggml_sycl::mem_handle::HOST_DEVICE) {
                auto resolved = handle.resolve(device);
                if (resolved) {
                    base_ptr       = resolved.ptr;
                    base_on_device = resolved.on_device;
                }
            }
            if (base_ptr == nullptr && base_extra->data_device[device] != nullptr) {
                const auto * info = ggml_sycl::alloc_registry::instance().lookup(base_extra->data_device[device]);
                if (info && info->type == ggml_sycl::alloc_type::DEVICE && info->device_id == device) {
                    base_ptr       = base_extra->data_device[device];
                    base_on_device = true;
                } else if (info && (info->type == ggml_sycl::alloc_type::HOST_PINNED ||
                                    info->type == ggml_sycl::alloc_type::SHARED)) {
                    base_ptr       = base_extra->data_device[device];
                    base_on_device = false;
                }
            }
            for (int d = 0; d < GGML_SYCL_MAX_DEVICES && base_ptr == nullptr; ++d) {
                if (d == device) {
                    continue;
                }
                if (base_extra->data_handle[d].valid() && base_extra->data_handle[d].device() == d) {
                    auto other = base_extra->data_handle[d].resolve(d);
                    if (other && other.on_device) {
                        base_owned_elsewhere = true;
                        break;
                    }
                }
                if (base_extra->data_device[d] != nullptr) {
                    const auto * info = ggml_sycl::alloc_registry::instance().lookup(base_extra->data_device[d]);
                    if (info && info->type == ggml_sycl::alloc_type::DEVICE && info->device_id == d) {
                        base_owned_elsewhere = true;
                        break;
                    }
                }
            }
        }

        if (base_ptr == nullptr && base->data != nullptr) {
            const auto * info = ggml_sycl::alloc_registry::instance().lookup(base->data);
            if (info && info->type == ggml_sycl::alloc_type::DEVICE && info->device_id == device) {
                base_ptr       = base->data;
                base_on_device = true;
            } else if (info && (info->type == ggml_sycl::alloc_type::HOST_PINNED ||
                                info->type == ggml_sycl::alloc_type::SHARED)) {
                base_ptr       = base->data;
                base_on_device = false;
            }
        }

        if (base_ptr == nullptr && base_owned_elsewhere) {
            return nullptr;
        }

        if (base_ptr != nullptr) {
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_ptr);
            if (view_offs > UINTPTR_MAX - base_addr) {
                return nullptr;
            }
            void * ptr = reinterpret_cast<void *>(base_addr + view_offs);
            if (tensor->extra != nullptr && ggml_sycl_valid_device_index(device)) {
                auto * extra = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
                extra->set_data_device(device, ptr, GGML_LAYOUT_AOS, base_on_device);
            }
            if (!base_on_device) {
                ggml_sycl_resolver_count_host_return(tensor, device);
            }
            return ptr;
        }
        return ggml_sycl_get_data_ptr_slow(tensor, device);
    }
    // Fast path 1: extra->data_device (set by weight buffer init_tensor and KV init_tensor)
    // Uses data_device_ptr() which resolves smart handle or falls back to raw pointer.
    // Gated (llama.cpp-2gag M3): a distrusted DIRECT handle must skip this consult
    // ENTIRELY -- data_device_ptr()'s raw fallback is set together with the handle
    // and is equally stale, and its alloc_registry check cannot fail closed for a
    // freed pool suballocation (see ggml_sycl_direct_handle_trust_ok).
    if (tensor->extra != nullptr) {
        auto * extra = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
        if (!ggml_sycl_valid_device_index(device) ||
            ggml_sycl_direct_handle_trust_ok(tensor, extra->data_handle[device])) {
            void * ptr = extra->data_device_ptr(device);
            if (ptr != nullptr) {
                return ptr;
            }
        }
    }
    // Fast path 2: for tensors with tensor->data that's already a USM pointer
    // (compute buffers in the VRAM arena), return it directly.  The ggml allocator
    // sets tensor->data to a device pointer via ggml_backend_tensor_alloc_offset()
    // which calls get_base() + offset.  Arena-backed buffers always have stable bases.
    // INPUT tensors use stable malloc_host addresses — no staging redirect needed.
    if (tensor->data != nullptr) {
        const auto * info = ggml_sycl::alloc_registry::instance().lookup(tensor->data);
        if (info && ((info->type == ggml_sycl::alloc_type::DEVICE && info->device_id == device) ||
                     info->type == ggml_sycl::alloc_type::HOST_PINNED || info->type == ggml_sycl::alloc_type::SHARED)) {
            if (info->type != ggml_sycl::alloc_type::DEVICE) {
                ggml_sycl_resolver_count_host_return(tensor, device);
            }
            return tensor->data;
        }
    }
    return ggml_sycl_get_data_ptr_slow(tensor, device);
}

inline bool ggml_sycl_tensor_is_weight(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer) {
        return false;
    }
    if (UNLIKELY(!ggml_backend_buffer_is_valid(tensor->buffer))) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_WARN("[SYCL] tensor=%s has invalid buffer pointer=%p\n", tensor->name, (void *) tensor->buffer);
        }
        return false;
    }
    return ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// Internal: slow-path weight resolution used by resolve_tensor_ptr (defined below).
// Do not call directly — use ggml_sycl_resolve_tensor_ptr() instead.
inline void * ggml_sycl_get_layout_ptr_impl(const ggml_tensor * tensor, int device);

// Unified tensor pointer resolution.  Handles ALL tensor types:
//   - Weight tensors: layout resolution (SOA/COALESCED/AOS from unified cache)
//   - KV cache tensors: data_device or alloc_registry (per-layer allocations)
//   - Activations/dst: data_ptr (pool allocations)
// Callers should use this instead of choosing between get_data_ptr/get_layout_ptr.
inline void * ggml_sycl_resolve_tensor_ptr(const ggml_tensor * tensor, int device) {
    if (tensor == nullptr) {
        return nullptr;
    }
    // Fast path: smart handle resolve.  data_handle is populated during
    // S1-PRELOAD (weights via from_cache_id) and set_data_device (non-weights
    // via from_direct/from_chunk_ptr's untracked-pointer fallback).  resolve()
    // checks a generation counter in ~3ns -- EXCEPT for a DIRECT-kind handle,
    // which by contract (mem-handle.hpp: "used for scratch/KV/staging buffers
    // that are never moved by the cache") skips generation checking entirely
    // and returns its cached pointer forever.
    //
    // llama.cpp-2gag M3: that contract holds for tensors whose owning dispatch
    // re-publishes a fresh handle every use (activations, KV, GGML_TENSOR_FLAG_INPUT
    // tensors) but not for a non-weight, non-input tensor resolved once and then
    // read unchanged across many tokens -- e.g. a MoE per-expert bias vector
    // reached via a standalone ADD_ID or a declined mul_mat+add fusion. If such a
    // tensor's DIRECT handle was ever minted from a transient/staging allocation,
    // the backing TLSF pool can re-deal that address to an unrelated tenant
    // between resolves, and this fast path has no way to notice: it would keep
    // returning the same now-foreign pointer forever (proven by address
    // arithmetic in llama.cpp-2gag's fix). Gate the fast-path trust of a cached
    // DIRECT handle to the tensor classes the contract actually covers (see
    // ggml_sycl_direct_handle_trust_ok -- deliberately NO is_weight exemption:
    // legitimate weight handles are WEIGHT-kind, so a weight carrying a DIRECT
    // handle is itself the anomaly, and a distrusted weight falls through to
    // get_layout_ptr_impl's own generation-checked memo, not to a cold path);
    // every other tensor with a DIRECT handle here falls through to the slow,
    // re-validating resolution below instead of trusting a handle whose
    // staleness this fast path cannot detect.
    if (tensor->view_src == nullptr && tensor->extra != nullptr && ggml_sycl_valid_device_index(device)) {
        auto *       extra  = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
        const auto & handle = extra->data_handle[device];
        if (ggml_sycl_direct_handle_trust_ok(tensor, handle)) {
            auto resolved = handle.resolve(device);
            if (resolved) {
                return resolved.ptr;
            }
        }
    }
    // Slow path: full resolution chain (alloc_registry, cache lookup, staging).
    if (!ggml_sycl_tensor_is_weight(tensor)) {
        return ggml_sycl_get_data_ptr(tensor, device);
    }
    return ggml_sycl_get_layout_ptr_impl(tensor, device);
}

// raw-ok: centralized host-side access to the ggml_tensor storage field for
// CPU fallbacks, debug traces, and buffer-management code that must reason
// about original host storage rather than resolved device pointers.
inline const void * ggml_sycl_host_data(const ggml_tensor * tensor) {
    return tensor ? tensor->data : nullptr;
}

// llama.cpp-kmeq / llama.cpp-9qjy: pure predicate, no allocation -- the weight half of
// the native BF16 route (ggml_sycl_bf16_weight_native_route_available, in ggml-sycl.cpp,
// adds the kernel's shape contract, the buffer-class decline and the placement checks).
// True iff this tensor is a named, contiguous BF16 weight. It deliberately does NOT look
// at tensor->data: the executor reads the device copy the planner materialized, never the
// host mapping, so a weight whose host bytes are gone (or never mapped) is still runnable.
// Whether the device bytes exist is the placement checks' and the executor's question.
// ggml_backend_sycl_device_supports_op() calls it and must never allocate or mutate
// cache state from inside it.
//
// Declared inline here (not `static` in ggml-sycl.cpp) specifically so a
// host-side test can call the SAME function production dispatch uses,
// mirroring the fattn.hpp pattern (declare in a header, define once,
// production and tests both link the one definition) rather than a test
// re-implementing the predicate's logic and drifting from it. See
// tests/test-sycl-tensor-usage.cpp for the coverage.
//
// Requires ggml_is_contiguous(): the native kernel (mul-mat-bf16.hpp) indexes the
// weight as M packed rows of K BF16 values. A permuted or viewed BF16 weight would
// silently read wrong strides -- a wrong answer, not a decline --
// so decline it here and let it fall back to CPU exactly as an
// unclassified BF16 weight did before this fix existed. No supported
// architecture currently creates a non-contiguous BF16 weight tensor, so
// this narrows nothing reachable today; it only removes a latent trap for
// one that might.
inline bool ggml_sycl_bf16_weight_dispatch_available(const ggml_tensor * tensor, int device) {
    return tensor && tensor->type == GGML_TYPE_BF16 && device >= 0 && ggml_sycl_tensor_is_weight(tensor) &&
           tensor->name[0] != '\0' && ggml_is_contiguous(tensor);
}

// A file mapping is never a pointer a device or a kernel ABI may be handed: a mapped page is not USM, and a
// host-tier weight runs on the CPU (docs/design/sycl-mmap-host-tier.md §5.3, P3). Reaching it here is a routing
// defect, not a fallback, so it aborts naming the tensor instead of returning the mapped page. `info` is the
// registry's record of the pointer about to be returned, from either branch of the resolver below.
inline void ggml_sycl_resolve_or_host_refuse_mapped(const ggml_tensor *                          tensor,
                                                    const std::optional<ggml_sycl::alloc_info> & info) {
    if (info && info->type == ggml_sycl::alloc_type::FILE_MAPPED) {
        GGML_ABORT("[FILE-MAPPED] resolve_or_host on mapped weight %s", tensor->name);
    }
}

inline void * ggml_sycl_resolve_or_host_tensor_ptr(const ggml_tensor * tensor, int device) {
    const auto & registry = ggml_sycl::alloc_registry::instance();
    void *       resolved = ggml_sycl_resolve_tensor_ptr(tensor, device);
    if (resolved != nullptr) {
        ggml_sycl_resolve_or_host_refuse_mapped(tensor, registry.lookup_copy(resolved));
        return resolved;
    }
    void * raw = const_cast<void *>(ggml_sycl_host_data(tensor));
    if (raw == nullptr) {
        return nullptr;
    }
    // One lookup serves the mapped check and the type checks below.
    const auto info = registry.lookup_copy(raw);
    ggml_sycl_resolve_or_host_refuse_mapped(tensor, info);
    if (info && info->type == ggml_sycl::alloc_type::DEVICE) {
        return nullptr;
    }
    if (info && (info->type == ggml_sycl::alloc_type::HOST_PINNED || info->type == ggml_sycl::alloc_type::SHARED)) {
        return raw;
    }

    const sycl::usm::alloc alloc_type = ggml_sycl_probe_alloc_type_any_context(raw);
    if (alloc_type == sycl::usm::alloc::device) {
        return nullptr;
    }
    return raw;
}

// raw-ok: CPU fallback and staging infrastructure intentionally swap the
// ggml tensor storage field while preserving the original pointer elsewhere.
inline void ggml_sycl_assign_tensor_storage(ggml_tensor * tensor, void * data) {
    if (tensor != nullptr) {
        tensor->data = data;
    }
}

// raw-ok: mutable variant for host-side fallback code that temporarily swaps
// tensor storage while invoking ggml CPU kernels.
inline void * ggml_sycl_host_data(ggml_tensor * tensor) {
    return tensor ? tensor->data : nullptr;
}

const void * ggml_sycl_lookup_host_weight_ptr_by_name(const char * name);
bool         ggml_sycl_lookup_moe_expert_source_by_name(const char *  name,
                                                        int           expert_idx,
                                                        const void ** ptr,
                                                        size_t *      bytes);

// raw-ok: centralized setter for host-side fallback code that needs to
// redirect tensor storage temporarily.
inline void ggml_sycl_set_host_data(ggml_tensor * tensor, void * ptr) {
    if (tensor) {
        tensor->data = ptr;
    }
}

// Internal: layout resolution for weight tensors.  Use ggml_sycl_resolve_tensor_ptr
// instead of calling this directly.
// Global generation counter — incremented on cache eviction or layout change.
// Compared against extra->resolved_gen to detect stale cached pointers.
inline std::atomic<uint32_t> & ggml_sycl_resolve_generation() {
    static std::atomic<uint32_t> gen{ 1 };  // starts at 1 so 0 means "never resolved"
    return gen;
}

inline void ggml_sycl_invalidate_resolve_cache() {
    ggml_sycl_resolve_generation().fetch_add(1, std::memory_order_release);
}

inline void * ggml_sycl_get_layout_ptr_impl(const ggml_tensor * tensor, int device) {
    if (tensor == nullptr) {
        return nullptr;
    }

    // Fast path: return cached resolved pointer if still valid.
    // This avoids all string hashing, mutex locks, and hash map lookups
    // on the hot path (every weight tensor, every op, every token).
    if (tensor->extra != nullptr && ggml_sycl_valid_device_index(device)) {
        auto *   extra       = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
        uint32_t current_gen = ggml_sycl_resolve_generation().load(std::memory_order_acquire);
        if (extra->resolved_ptr[device] != nullptr && extra->resolved_gen[device] == current_gen) {
            return extra->resolved_ptr[device];
        }
    }

    if (const char * dbg = std::getenv("GGML_SYCL_LAYOUT_PTR_DEBUG")) {
        if (std::string(dbg) == "1") {
            static std::atomic<int> dbg_left{ 8 };
            int                     remaining = dbg_left.fetch_sub(1);
            if (remaining > 0) {
                const bool   is_weight = ggml_sycl_tensor_is_weight(tensor);
                const bool   host_buf  = tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer);
                const int    usage     = tensor->buffer ? (int) ggml_backend_buffer_get_usage(tensor->buffer) : -1;
                const char * buft_name =
                    tensor->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer)) : "null";
                GGML_LOG_INFO("[LAYOUT-PTR-DBG] tensor=%s is_weight=%d weights_evictable=%d host=%d usage=%d buft=%s\n",
                              tensor->name, is_weight ? 1 : 0, ggml_backend_sycl_weights_evictable() ? 1 : 0,
                              host_buf ? 1 : 0, usage, buft_name);
            }
        }
    }

    layout_mode target = GGML_LAYOUT_AOS;

    if (ggml_sycl_tensor_is_weight(tensor)) {
        // Use the resolved layout from the unified cache (single source of truth).
        auto * cache = ggml_sycl::get_unified_cache_for_device(device);
        if (cache) {
            ggml_sycl_cache_id key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
            if (key.valid) {
                auto wpr = cache->get_weight_ptr(key);
                if (wpr) {
                    target = wpr.layout;
                }
            }
        }
    }

    // Helper: cache the resolved pointer on extra before returning.
    auto cache_and_return = [&](void * ptr) -> void * {
        if (ptr && tensor->extra && ggml_sycl_valid_device_index(device)) {
            auto * extra = static_cast<ggml_tensor_extra_gpu *>(const_cast<ggml_tensor *>(tensor)->extra);
            extra->resolved_ptr.slot(device) = ptr;
            extra->resolved_gen.slot(device) = ggml_sycl_resolve_generation().load(std::memory_order_acquire);
        }
        return ptr;
    };

    const bool host_weights =
        ggml_sycl_tensor_is_weight(tensor) && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer);
    const bool device_weights =
        ggml_sycl_tensor_is_weight(tensor) && tensor->buffer && ggml_backend_buffer_is_sycl(tensor->buffer);
    const bool cache_weights =
        host_weights || (device_weights && (target != GGML_LAYOUT_AOS || ggml_backend_sycl_weights_evictable()));
    if (cache_weights) {
        // Fast path: try direct cache lookup first (O(1) hash lookup, no locks/ensure).
        // Fast O(1) lookup avoids per-MUL_MAT staging overhead.
        if (auto * cache = ggml_sycl::get_unified_cache_for_device(device)) {
            ggml_sycl_cache_id key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
            if (key.valid) {
                void * fast_ptr = cache->lookup(key, target);
                if (fast_ptr) {
                    if (host_weights) {
                        ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event::HOST_CACHE_TARGET_HIT);
                    }
                    return cache_and_return(fast_ptr);
                }
            }
        }
        if (host_weights) {
            // Check layer stream manager first
            if (ggml_sycl::layer_streaming_active(device)) {
                void * streamed = ggml_sycl::layer_streaming_get_weight_ptr(device, tensor->name);
                if (streamed) {
                    ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event::HOST_CACHE_DATA_FALLBACK);
                    return cache_and_return(streamed);
                }
            }
            const ggml_tensor_layout * layout = ggml_sycl_get_layout_info(tensor);
            if (layout != nullptr && layout->data_ptr != nullptr) {
                if (layout->device_id < 0 || layout->device_id == device) {
                    if (auto * cache = ggml_sycl::get_unified_cache_for_device(device)) {
                        ggml_sycl_cache_id cache_key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
                        if (cache_key.valid && cache->is_cached(cache_key, layout->mode)) {
                            ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event::HOST_CACHE_LAYOUT_FALLBACK);
                            return cache_and_return(ggml_tensor_get_layout_ptr(tensor));
                        }
                    }
                }
            }
            ggml_sycl_layout_ptr_stat(ggml_sycl_layout_ptr_event::HOST_CACHE_DATA_FALLBACK);
            return cache_and_return(ggml_sycl_get_data_ptr(tensor, device));
        }
    }

    const ggml_tensor_layout * layout        = ggml_sycl_get_layout_info(tensor);
    bool                       layout_cached = true;
    if (layout != nullptr && layout->data_ptr != nullptr && ggml_sycl_tensor_is_weight(tensor)) {
        if (auto * cache = ggml_sycl::get_unified_cache_for_device(device)) {
            ggml_sycl_cache_id cache_key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
            layout_cached                = cache_key.valid && cache->is_cached(cache_key, layout->mode);
        }
    }
    if (layout != nullptr && layout->data_ptr != nullptr && layout_cached) {
        if ((layout->device_id < 0 || layout->device_id == device) &&
            (!ggml_sycl_tensor_is_weight(tensor) || layout->mode == target)) {
            return cache_and_return(ggml_tensor_get_layout_ptr(tensor));
        }
    }

    return cache_and_return(ggml_sycl_get_data_ptr(tensor, device));
}

#include "sycl-tensor.hpp"

// GGML_SYCL_HANDLE_TRACE, read once per process: its readers sit on per-op
// resolve and route paths (llama.cpp-5tdy measured getenv at 0.7% of the
// submitting thread in Qwen3.8 decode).
inline bool ggml_sycl_handle_trace_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_HANDLE_TRACE");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return enabled;
}

// Resolve a weight layout pointer for a specific target layout.
// Returns nullptr if the requested layout cannot be satisfied.
inline bool ggml_sycl_unified_dispatch_env_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * env = std::getenv("GGML_SYCL_UNIFIED_DISPATCH");
        // Keep this helper consistent with ggml_sycl_unified_dispatch_enabled().
        enabled          = (env == nullptr || std::atoi(env) != 0) ? 1 : 0;
    }
    return enabled != 0;
}

// Forward declaration of unified resolve (defined below).
inline ggml_sycl::resolved_ptr ggml_sycl_resolve(const ggml_tensor * tensor, int device);

// The order of the bytes in the own range (tensor->data) of a tensor: ggml_tensor_extra_gpu::own_data_layout of the
// root's extra. The answer is for the root: part of an SOA root is no SOA plane of the view's own shape. See that
// field's comment for the writers it does not follow.
inline ggml_layout_mode ggml_sycl_own_range_layout(const ggml_tensor * tensor) {
    const ggml_tensor *           root  = tensor->view_src ? tensor->view_src : tensor;
    const ggml_tensor_extra_gpu * extra = static_cast<const ggml_tensor_extra_gpu *>(root->extra);
    return extra ? extra->own_data_layout : GGML_LAYOUT_AOS;
}

// === Unified tensor resolution (P13) ===
// Single entry point for ALL tensor types: weights, KV cache, activations, dst.
// Returns resolved_ptr with pointer, layout mode, and device/host flag.
//   - Weights: O(1) via data_handle smart pointer (generation-checked),
//              falls back to cache lookup only if handle is empty
//   - Non-weights: data_device_ptr fast path + alloc_registry lookup
// O(1) hot path ONLY for the smart-handle fast paths above (data_handle's
// resolve(), ~3ns, genuinely lock-free). The fallback branches below --
// get_weight_ptr() for weights, and try_get_cached_with_event() for
// non-weights (added by llama.cpp-38jl) -- both take
// unified_cache::rw_mutex_ under an exclusive std::unique_lock and are NOT
// lock-free; "no SYCL runtime locks" was never true for those branches.
// Verified against the implementation, not assumed from this comment --
// the same one-level-down mistake this line itself used to make is
// corrected in get_data_ptr_slow()'s lookup() comment (ggml-sycl.cpp).
inline ggml_sycl::resolved_ptr ggml_sycl_resolve(const ggml_tensor * tensor, int device) {
    ggml_sycl::resolved_ptr result{};
    if (!tensor) {
        return result;
    }

    const bool is_weight = ggml_sycl_tensor_is_weight(tensor);
    if (!is_weight && tensor->view_src == nullptr && tensor->extra != nullptr && ggml_sycl_valid_device_index(device)) {
        auto *       extra  = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
        const auto & handle = extra->data_handle[device];
        // llama.cpp-2gag M2/M3: same DIRECT-handle staleness hazard as
        // ggml_sycl_resolve_tensor_ptr's fast path above -- see that function's
        // comment for the mechanism. This is the branch binbcast.cpp's generic
        // ADD/MUL/DIV/SUB dispatch reaches via ggml_sycl_resolve(), so a bias
        // tensor read through an unfused GGML_OP_ADD (e.g. when a mul_mat+add
        // fusion declines) hits this exact code, not just resolve_tensor_ptr's.
        if (ggml_sycl_direct_handle_trust_ok(tensor, handle) &&
            (handle.device() == device || handle.device() == ggml_sycl::mem_handle::HOST_DEVICE)) {
            auto resolved = handle.resolve(device);
            if (resolved) {
                return resolved;
            }
        }
    }

    // Weight tensors: try smart handle first (O(1) fast path), then cache lookup fallback
    if (is_weight) {
        // Fast path: resolve the handle for the requested execution device.
        // data_handle is set as a WEIGHT handle during S1-PRELOAD (from_cache_id),
        // or as a DIRECT handle by set_data_device() for non-weight init paths.
        // The WEIGHT handle's resolve(device) compares cached generation vs global and
        // returns the cached pointer without any hash map lookup (~3 ns hot path).
        if (tensor->extra != nullptr && ggml_sycl_valid_device_index(device)) {
            auto *       extra  = static_cast<ggml_tensor_extra_gpu *>(tensor->extra);
            const auto & handle = extra->data_handle[device];
            if (ggml_sycl_handle_trace_enabled()) {
                fprintf(stderr,
                        "[HANDLE-RESOLVE] tensor=%s request_device=%d handle_valid=%d handle_kind=%d "
                        "handle_device=%d\n",
                        tensor->name ? tensor->name : "?", device, handle.valid() ? 1 : 0,
                        static_cast<int>(handle.kind()), handle.device());
            }
            if (handle.device() != device && handle.device() != ggml_sycl::mem_handle::HOST_DEVICE) {
                GGML_SYCL_DEBUG("[RESOLVE] skipping foreign handle tensor=%s request_device=%d handle_device=%d\n",
                                tensor->name ? tensor->name : "?", device, handle.device());
            } else if (!ggml_sycl_direct_handle_trust_ok(tensor, handle)) {
                // rev-2gag F1: this is_weight branch's own consult was the gap the
                // trust gate missed -- a bias tensor is weights-usage (is_weight()
                // true), so it never reaches the !is_weight fast path above that
                // already gated this same hazard. Distrusting here falls through
                // to the cache lookup below, exactly like a genuinely empty
                // data_handle already does two lines down.
                GGML_SYCL_DEBUG(
                    "[RESOLVE] distrusted DIRECT handle for weight-usage tensor '%s' device %d, "
                    "falling through to cache lookup\n",
                    tensor->name ? tensor->name : "?", device);
            } else {
                auto resolved = handle.resolve(device);
                if (resolved) {
                    // Validate COALESCED compatibility — some tensors have dimension
                    // constraints that prevent COALESCED layout usage.
                    if (resolved.layout == GGML_LAYOUT_COALESCED && !ggml_sycl_layout_supports_coalesced(tensor)) {
                        // Fall through to slow path for SOA fallback lookup
                        GGML_SYCL_DEBUG(
                            "[RESOLVE] handle returned COALESCED but tensor '%s' incompatible, "
                            "falling through to cache lookup\n",
                            tensor->name ? tensor->name : "?");
                    } else {
                        return resolved;
                    }
                } else {
                    GGML_SYCL_DEBUG(
                        "[RESOLVE] data_handle empty for weight tensor '%s' device %d, "
                        "falling through to cache lookup\n",
                        tensor->name ? tensor->name : "?", device);
                }
            }
        }

        // Slow path fallback: full cache lookup (string hashing + hash map).
        // This path is hit when:
        //   1. data_handle was never populated (tensor missed S1-PRELOAD)
        //   2. COALESCED layout incompatible, need SOA fallback lookup
        //   3. extra is null (shouldn't happen for weight tensors)
        auto * cache = ggml_sycl::get_unified_cache_for_device(device);
        if (cache) {
            ggml_sycl_cache_id key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
            if (key.valid) {
                auto wpr = cache->get_weight_ptr(key);
                if (wpr) {
                    // Validate COALESCED compatibility
                    if (wpr.layout == GGML_LAYOUT_COALESCED && !ggml_sycl_layout_supports_coalesced(tensor)) {
                        // A differently laid-out raw cache pointer has no
                        // matching retained authority. Do not return it; fall
                        // through to another owned/materialized route.
                    } else {
                        result.ptr       = wpr.ptr;
                        result.extent    = wpr.byte_size;
                        result.layout    = wpr.layout;
                        result.on_device = wpr.on_device;
                        result.retention = std::move(wpr.retained_handle);
                        if (wpr.has_ready_event) {
                            result.has_ready_event = true;
                            result.ready_event     = wpr.ready_event;
                        }
                        return result;
                    }
                }
            }

            const char * tensor_name = tensor->name ? tensor->name : "";
            // "exps.weight", not "_exps.weight": grovemoe's chunked-expert
            // tensors are named "...ffn_gate_chexps.weight", which has no
            // underscore before "exps".  With the stricter literal the refusal
            // below never fired for them, so a placement-planned composite
            // chexps tensor could still be materialized whole -- the exact
            // thing this guard exists to prevent.  The MOE_EXPERT_WEIGHT and
            // ne[2] > 1 clauses below already pin the set; the name test is
            // only a cheap pre-filter.
            const bool   is_composite_moe_weight = tensor->ne[2] > 1 &&
                                                 std::strstr(tensor_name, "exps.weight") != nullptr &&
                                                 std::strstr(tensor_name, ".bias") == nullptr &&
                                                 ggml_sycl_get_tensor_usage(tensor) == tensor_usage::MOE_EXPERT_WEIGHT;
            if (is_composite_moe_weight && (ggml_sycl::coherent_placement_plan_owner(cache)->entries.size() != 0 ||
                                            !ggml_sycl::weight_placement_plan_owner(tensor)->entries.empty())) {
                GGML_SYCL_DEBUG(
                    "[RESOLVE] refusing composite MoE expert tensor materialization for placement-planned '%s' "
                    "device %d\n",
                    tensor_name[0] ? tensor_name : "?", device);
                return result;
            }
        }
    }

    // llama.cpp-38jl: for non-weight tensors, graph_prestage_leaf_tensors()
    // may already have staged this exact tensor into the unified cache
    // (keyed identically to ggml_backend_sycl_get_tensor_cache_key()) before
    // recording began. try_get_cached_with_event() -- not a READY-only
    // lookup -- is required: a recomputed intermediate (e.g. an SSM_SCAN
    // output like nemotron_h's node_66) triggers ensure_cached()'s
    // content-changed re-upload path every decode step, which leaves the
    // entry IN_PROGRESS with a pending ready_event rather than READY.
    // Mirrors the WEIGHT branch above (get_weight_ptr()/has_ready_event) so
    // ggml_sycl_chain_ready_event_if_needed() at each caller's dispatch site
    // (already present, e.g. binbcast.cpp:773-777) chains on it -- no host
    // wait, no new event-chaining code, reuses existing infrastructure.
    // Same exclusive-lock/mutation profile as try_get_cached_fast (not
    // lock-free); this is try_get_cached_with_event()'s first live caller,
    // previously declared but unused. Freshness dependency: same as
    // get_data_ptr_slow()'s equivalent check in ggml-sycl.cpp -- safe only
    // because graph_prestage_leaf_tensors() content-validates every
    // node->src[] for THIS recorded graph before recording begins.
    if (!is_weight) {
        // This branch's precondition is "any non-weight tensor", which can
        // be an INPUT tensor whose host bytes changed since prestage
        // populated this cache entry -- the same staleness get_data_ptr_slow's
        // sibling branch (ggml-sycl.cpp) already guards against. Derived the
        // same way get_data_ptr_slow does: is_input_tensor isn't threaded
        // into resolve(), both underlying facts (tensor->flags, the
        // process-global TP config) are directly available here.
        const bool is_input_tensor = (tensor->flags & GGML_TENSOR_FLAG_INPUT) != 0;
        const bool tp_enabled      = g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1;
        if (auto * cache = ggml_sycl::get_existing_unified_cache_for_device(device)) {
            ggml_sycl_cache_id key = ggml_backend_sycl_get_tensor_cache_key(tensor, device);
            if (key.valid) {
                sycl::event event;
                bool        has_event = false;
                void *      cached    = cache->try_get_cached_with_event(key, GGML_LAYOUT_AOS, &event, &has_event);
                // Require has_event before trusting `cached`. try_get_cached_with_event()
                // (unified-cache.cpp) returns a non-null device_ptr for an
                // IN_PROGRESS entry even when has_ready_event is false --
                // allocate_slot() (unified-cache.cpp:7258-7273) publishes exactly
                // that shape (device_ptr set, state=IN_PROGRESS, has_ready_event
                // still false) before the fill is submitted and the event is
                // attached. try_get_cached_with_event() has had zero live callers
                // until this branch, so that window has never actually been
                // observed through this primitive -- but this branch is now its
                // first live caller and would otherwise inherit the hazard
                // silently: trusting an eventless IN_PROGRESS pointer here would
                // resurrect the same "unstaged/not-yet-written pointer reaches a
                // graph-recording op" class of bug this ticket exists to fix.
                // A cached-but-eventless READY entry (e.g. the synchronous
                // host-fallback memcpy path, unified-cache.cpp:4512-4524) is
                // safe to trust but is indistinguishable from the IN_PROGRESS
                // case at this call site, so it falls through to the slower,
                // already-correct resolution paths below instead -- strictly
                // conservative, never incorrect.
                if (cached != nullptr && has_event) {
                    if (is_input_tensor && !tp_enabled && tensor->data) {
                        ggml_sycl_refresh_cached_input_ptr(cached, tensor->data, ggml_nbytes(tensor), device);
                    }
                    result.ptr             = cached;
                    result.extent          = ggml_nbytes(tensor);
                    result.layout          = GGML_LAYOUT_AOS;
                    result.on_device       = true;
                    result.has_ready_event = true;
                    result.ready_event     = event;
                    return result;
                }
            }
        }
    }

    // Non-weight tensors OR weight fallback: raw data pointer. The tensor's own range may have been reordered in place
    // (set_tensor on a device buffer), so report the order it is in; a pointer elsewhere is a staged AOS copy.
    result.ptr    = ggml_sycl_get_data_ptr(tensor, device);
    result.extent = result.ptr ? ggml_nbytes(tensor) : 0;
    result.layout = result.ptr && result.ptr == tensor->data ? ggml_sycl_own_range_layout(tensor) : GGML_LAYOUT_AOS;
    if (result.ptr) {
        result.on_device = (ggml_sycl_get_alloc_type(result.ptr) == sycl::usm::alloc::device);
    }
    return result;
}

// Non-materializing probe for schedulers and route planners.  This mirrors the
// smart-handle/cache portions of ggml_sycl_resolve(), but deliberately never
// falls through to ggml_sycl_get_data_ptr_slow(), which may allocate and copy.
inline ggml_sycl::resolved_ptr ggml_sycl_resolve_no_materialize(const ggml_tensor * tensor, int device) {
    ggml_sycl::resolved_ptr result{};
    if (!tensor || !ggml_sycl_valid_device_index(device)) {
        return result;
    }

    size_t              view_offset = 0;
    const ggml_tensor * root        = ggml_sycl_view_root_and_offset(tensor, view_offset);
    if (!root) {
        return result;
    }

    auto set_registered_ptr = [&](void * ptr, layout_mode layout, size_t offset, size_t logical_extent) -> bool {
        if (!ptr || logical_extent == 0) return false;
        ggml_sycl::alloc_metadata allocation{};
        if (!ggml_sycl::unified_lookup_runtime_allocation(ptr, &allocation, nullptr) || !allocation.ptr ||
            allocation.size == 0) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t base = reinterpret_cast<uintptr_t>(allocation.ptr);
        if (addr < base || addr - base > allocation.size || offset > allocation.size - (addr - base) ||
            logical_extent > allocation.size - (addr - base) - offset) return false;
        const bool on_device = allocation.tier == ggml_sycl::alloc_tier::DEVICE_VRAM && allocation.device == device;
        const bool host_accessible = allocation.tier == ggml_sycl::alloc_tier::HOST_PINNED;
        if (!on_device && !host_accessible) return false;
        result.ptr = static_cast<char *>(ptr) + offset;
        result.extent = logical_extent;
        result.layout = layout;
        result.on_device = on_device;
        return true;
    };

    auto resolve_extra = [&](const ggml_tensor * candidate, size_t offset, size_t logical_extent) -> bool {
        if (!candidate || !candidate->extra) {
            return false;
        }
        auto *       extra  = static_cast<ggml_tensor_extra_gpu *>(candidate->extra);
        const auto & handle = extra->data_handle[device];
        if (handle.device() == device || handle.device() == ggml_sycl::mem_handle::HOST_DEVICE) {
            auto resolved = handle.resolve(device);
            if (resolved) {
                if (logical_extent == 0 || offset > resolved.extent || logical_extent > resolved.extent - offset)
                    return false;
                result = resolved;
                result.ptr = static_cast<char *>(resolved.ptr) + offset;
                result.extent = logical_extent;
                return true;
            }
        }
        return set_registered_ptr(extra->data_device[device], get_effective_layout_mode(extra), offset, logical_extent);
    };

    const size_t tensor_extent = ggml_nbytes(tensor);
    if (resolve_extra(root, view_offset, tensor_extent)) return result;
    if (root != tensor && resolve_extra(tensor, 0, tensor_extent)) return result;
    if (set_registered_ptr(root->data, ggml_sycl_own_range_layout(root), view_offset, tensor_extent)) {
        return result;
    }

    const ggml_tensor * weight_tensor = ggml_sycl_tensor_is_weight(root) ? root : tensor;
    if (ggml_sycl_tensor_is_weight(weight_tensor)) {
        auto * cache = ggml_sycl::get_unified_cache_for_device(device);
        if (cache) {
            ggml_sycl_cache_id key = ggml_backend_sycl_get_weight_cache_key(weight_tensor, device);
            if (key.valid) {
                auto wpr = cache->get_weight_ptr(key);
                if (wpr && view_offset <= wpr.byte_size && tensor_extent <= wpr.byte_size - view_offset) {
                    result.ptr       = static_cast<char *>(wpr.ptr) + view_offset;
                    result.extent    = tensor_extent;
                    result.layout    = wpr.layout;
                    result.on_device = wpr.on_device;
                    result.retention = std::move(wpr.retained_handle);
                    if (wpr.has_ready_event) {
                        result.has_ready_event = true;
                        result.ready_event     = wpr.ready_event;
                    }
                    return result;
                }
            }
        }
    }

    return result;
}

// One op's source ready events, as ggml_sycl_chain_source_ready_events_if_needed() met them (llama.cpp-wfsl).
struct ggml_sycl_chain_ready_counts {
    uint64_t queries = 0;  // events whose status was queried, and chained if unfinished, as before
    uint64_t skipped = 0;  // events the consuming in-order queue produced itself: neither queried nor chained
};

// `same_queue`, when not null, is the identity of `q`, an in-order queue; `counts`, when not null, receives one
// count per ready event met.
inline void ggml_sycl_chain_tensor_ready_event_if_needed(sycl::queue &                  q,
                                                         const ggml_tensor *            tensor,
                                                         int                            device,
                                                         const size_t *                 same_queue = nullptr,
                                                         ggml_sycl_chain_ready_counts * counts     = nullptr) {
    const ggml_tensor * cur = tensor;
    for (int depth = 0; cur != nullptr && depth < GGML_MAX_SRC; ++depth) {
        auto resolved = ggml_sycl_resolve(cur, device);
        if (resolved.has_ready_event) {
            if (ggml_sycl_ready_event_from_queue(resolved, same_queue)) {
                // The event's command was submitted on `q`, and `q` is in-order, so everything submitted on `q`
                // from now on starts after that command ends: the dependency already holds. The status query is
                // not free: on a profiling queue the driver answers it for an unfinished kernel by busy-waiting
                // on the kernel's timestamp packet. An event from another queue, from a host task or with no
                // recorded producer is not ordered by `q`'s submission order, so it is queried and chained below.
                if (counts) {
                    counts->skipped += 1;
                }
            } else {
                if (counts) {
                    counts->queries += 1;
                }
                ggml_sycl_chain_ready_event_if_needed(q, resolved, nullptr, GGML_SYCL_READY_QUERY_SITE_PER_OP_CHAIN);
            }
        }
        cur = cur->view_src;
    }
}

// Before `dst` is computed on `q`, makes `q` wait for each source's unfinished ready event, skipping the events `q`
// itself produced when ggml_sycl_chain_same_queue_identity() hands out `q`'s identity (llama.cpp-wfsl): the knob is
// on, no command graph records, and `q` is in-order. `counts`, when not null, receives the op's counts.
inline void ggml_sycl_chain_source_ready_events_if_needed(sycl::queue &                  q,
                                                          const ggml_tensor *            dst,
                                                          int                            device,
                                                          ggml_sycl_chain_ready_counts * counts = nullptr) {
    if (!dst) {
        return;
    }
    size_t         q_identity = 0;
    const size_t * same       = ggml_sycl_chain_same_queue_identity(q, &q_identity);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            ggml_sycl_chain_tensor_ready_event_if_needed(q, dst->src[i], device, same, counts);
        }
    }
}

// Sets `tensor`'s ready event on `device`. Pass `producer`, the queue `event`'s command was submitted on, when it
// is known (llama.cpp-wfsl): an op later submitted on that same in-order queue then neither queries nor chains it.
inline void ggml_sycl_set_tensor_ready_event(ggml_tensor *       tensor,
                                             int                 device,
                                             const sycl::event & event,
                                             const sycl::queue * producer = nullptr) {
    if (!tensor || !ggml_sycl_valid_device_index(device)) {
        return;
    }
    ggml_tensor * cur = tensor;
    for (int depth = 0; cur->view_src != nullptr && depth < GGML_MAX_SRC; ++depth) {
        cur = cur->view_src;
    }
    if (cur->extra == nullptr) {
        return;
    }
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(cur->extra);
    auto * slot  = extra->data_handle.find(device);
    if (slot == nullptr) {
        return;
    }
    auto & handle = *slot;
    if (handle.valid()) {
        if (producer) {
            handle.set_ready_event(event, *producer);
        } else {
            handle.set_ready_event(event);
        }
    }
}

// Location-transparent allocation query for ANY tensor (weights, KV, activations).
// Returns memory_location with tier, layout, arena zone, and device info.
// Uses ggml_sycl_resolve internally for pointer + layout resolution.
// O(1) — no SYCL runtime locks.  Safe at graph build time.
inline ggml_sycl::memory_location resolve_allocation(const ggml_tensor * tensor, int device) {
    ggml_sycl::memory_location loc{};
    if (!tensor) {
        return loc;
    }

    auto resolved = ggml_sycl_resolve(tensor, device);
    if (resolved) {
        loc        = ggml_sycl::query_location(resolved.ptr, device);
        loc.layout = resolved.layout;
        if (ggml_sycl_tensor_is_weight(tensor)) {
            loc.role = ggml_sycl::alloc_role::WEIGHT;
        }
    }
    return loc;
}

enum class ggml_sycl_planned_weight_residency : uint8_t {
    UNKNOWN = 0,
    DEVICE  = 1,
    HOST    = 2,
};

// True for the buffer types this backend makes: their names all start with "SYCL".
inline bool ggml_sycl_buft_is_ours(ggml_backend_buffer_type_t buft) {
    return std::strncmp(ggml_backend_buft_name(buft), "SYCL", 4) == 0;
}

// True for a tensor another backend holds in host memory, such as a ggml-cpu buffer.  The CPU_REPACK buffer type has
// no is_host, so its device answers too.
inline bool ggml_sycl_tensor_in_foreign_host_buffer(const ggml_tensor * tensor) {
    while (tensor && tensor->view_src) {
        tensor = tensor->view_src;
    }
    if (!tensor || !tensor->buffer) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tensor->buffer);
    if (ggml_sycl_buft_is_ours(buft)) {
        return false;
    }
    if (ggml_backend_buft_is_host(buft)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
                   ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL);
}

inline ggml_sycl_planned_weight_residency ggml_sycl_get_planned_weight_residency(const ggml_tensor * tensor,
                                                                                 int                 device) {
    if (!tensor || !ggml_sycl_tensor_is_weight(tensor) || tensor->name[0] == '\0') {
        return ggml_sycl_planned_weight_residency::UNKNOWN;
    }

    // Such a weight records no model id, so with several models published no plan can be asked about it.  Its buffer
    // already says where it is; reading that off the storage instead would allocate a pinned copy of it.
    if (ggml_sycl::lifecycle_several_models_published() && ggml_sycl_tensor_in_foreign_host_buffer(tensor)) {
        return ggml_sycl_planned_weight_residency::HOST;
    }

    const auto plan_owner = ggml_sycl::weight_placement_plan_owner(tensor);
    if (plan_owner->entries.empty()) {
        return ggml_sycl_planned_weight_residency::UNKNOWN;
    }

    const auto & plan     = *plan_owner;
    const int    layer_id = ggml_sycl::extract_layer_id(tensor->name);
    if (layer_id >= 0) {
        auto it = plan.layer_device.find(layer_id);
        if (it != plan.layer_device.end()) {
            if (it->second < 0) {
                return ggml_sycl_planned_weight_residency::HOST;
            }
            if (!plan.multi_device || it->second == device) {
                return ggml_sycl_planned_weight_residency::DEVICE;
            }
            return ggml_sycl_planned_weight_residency::UNKNOWN;
        }
    }

    const std::string name(tensor->name);
    if (!plan.has_dense_entry(name)) {
        return ggml_sycl_planned_weight_residency::UNKNOWN;
    }

    if (!plan.multi_device) {
        return plan.is_on_device(name) ? ggml_sycl_planned_weight_residency::DEVICE :
                                         ggml_sycl_planned_weight_residency::HOST;
    }

    const int target = plan.get_target_device(name);
    if (target < 0) {
        return ggml_sycl_planned_weight_residency::HOST;
    }
    if (target == device) {
        return ggml_sycl_planned_weight_residency::DEVICE;
    }
    return ggml_sycl_planned_weight_residency::UNKNOWN;
}

inline bool ggml_sycl_weight_is_planned_on_host(const ggml_tensor * tensor, int device) {
    return ggml_sycl_get_planned_weight_residency(tensor, device) == ggml_sycl_planned_weight_residency::HOST;
}

inline bool ggml_sycl_weight_is_planned_on_device(const ggml_tensor * tensor, int device) {
    return ggml_sycl_get_planned_weight_residency(tensor, device) == ggml_sycl_planned_weight_residency::DEVICE;
}

// The layout the placement plan materialises a dense weight in. False when the tensor is not a planned dense
// weight (no plan, no entry), in which case it is read as stored. Layout follows residency: an op's supports_op
// asks this before it admits a (type, layout) pair, so a pair no kernel covers is declined before placement
// routes it.
inline bool ggml_sycl_get_planned_weight_layout(const ggml_tensor * tensor, int device, ggml_layout_mode * layout) {
    if (tensor && tensor->view_src) {
        tensor = tensor->view_src;
    }
    if (!tensor || !layout || !ggml_sycl_tensor_is_weight(tensor) || tensor->name[0] == '\0' ||
        !ggml_sycl_valid_device_index(device)) {
        return false;
    }
    const auto plan_owner = ggml_sycl::weight_placement_plan_owner(tensor);
    if (plan_owner->entries.empty()) {
        return false;
    }
    const auto * entry = plan_owner->find_dense_entry(std::string(tensor->name));
    if (entry == nullptr) {
        return false;
    }
    *layout = entry->layout;
    return true;
}

// True when a multi-device plan places this dense weight on a DIFFERENT device.
// Placement decides the executor: `device` never executes that weight (the
// dense weight-owner route runs the op on the owner), so no path may stream,
// stage, or materialize a copy of it for `device`.
inline bool ggml_sycl_weight_is_planned_on_other_device(const ggml_tensor * tensor, int device) {
    if (!tensor || tensor->name[0] == '\0' || !ggml_sycl_tensor_is_weight(tensor) ||
        !ggml_sycl_valid_device_index(device)) {
        return false;
    }
    const auto plan_owner = ggml_sycl::weight_placement_plan_owner(tensor);
    if (!plan_owner->multi_device) {
        return false;
    }
    const std::string name(tensor->name);
    if (!plan_owner->has_dense_entry(name)) {
        return false;
    }
    const int target = plan_owner->get_target_device(name);
    return target >= 0 && target != device;
}

// Full range check for the same reason as
// ggml_sycl_weight_is_currently_device_resident() below, and by the same
// mechanism: the `device < 0` half that stood here delegated its upper bound to
// get_unified_cache_for_device(), which in GLOBAL mode folds any device id to 0
// BEFORE applying its own bound check.  An out-of-range device therefore got
// device 0's cache and reported device 0's placement plan as its own.  Never an
// out-of-bounds read -- this function subscripts nothing -- just an answer about
// a device that does not exist.
inline bool ggml_sycl_planner_authoritative_residency_active(int device) {
    if (!ggml_sycl_valid_device_index(device)) {
        return false;
    }

    auto * cache = ggml_sycl::get_unified_cache_for_device(device);
    return !ggml_sycl::coherent_placement_plan_owner(cache)->entries.empty();
}

// Returns true if `tensor` is a weight AND currently VRAM-resident on
// `device`.  Queries the smart-pointer resolve path (generation-checked
// WEIGHT handle → unified cache fallback) — does NOT allocate, promote,
// or trigger any cache load.  Safe on both graph-build and per-op
// dispatch paths.
//
// This is the "smart pointer at dispatch time" query that the dispatcher
// consults to decide whether the weight's current residency permits GPU
// dispatch, overriding any host-routed placement *policy* when the bytes
// are in fact in VRAM.
//
// The device guard is the full range check, not the `device < 0` half that
// stood here: the asymmetry was not inert.  This function never subscripts a
// per-device array itself, so it was never an out-of-bounds read -- but in
// GLOBAL unified-cache mode (what AUTO resolves to whenever a single GPU is
// visible, i.e. every single-GPU gate run on this machine) an out-of-range
// device produced a wrong ANSWER, not a rejected one.  Two independent folds
// conspire: get_unified_cache_for_device() maps any device id to 0 in GLOBAL
// mode, and ggml_backend_sycl_get_weight_cache_key() ignores its device
// argument entirely.  A VRAM-resident weight therefore reported `true` for a
// device that does not exist.  No caller passes one today; the point is that
// the half guard read as complete while delegating a bound nobody enforced.
inline bool ggml_sycl_weight_is_currently_device_resident(const ggml_tensor * tensor, int device) {
    if (!tensor || !ggml_sycl_valid_device_index(device) || !ggml_sycl_tensor_is_weight(tensor)) {
        return false;
    }
    auto resolved = ggml_sycl_resolve(tensor, device);
    return resolved.ptr != nullptr && resolved.on_device;
}

namespace sycl_ex = sycl::ext::oneapi::experimental;

// The queue kernels for `device` are submitted to once the backend is running:
// the TP shared-context queue when TP is enabled, else the device's
// unified-cache owner queue (so resolved mem_handles, scratch and graph staging
// share one SYCL context). nullptr before either exists. This is the single
// source for that order: ggml_backend_sycl_context::stream() caches its answer,
// and route planning probes USM ownership against the same context.
inline sycl::queue * ggml_sycl_execution_queue_for_device(int device) {
    if (sycl::queue * tp_queue = ggml_sycl_get_tp_queue(device)) {
        return tp_queue;
    }
    if (ggml_sycl::unified_cache * cache = ggml_sycl::get_existing_unified_cache_for_device(device)) {
        return &cache->get_queue();
    }
    return nullptr;
}

// Kernel name for the marker that retires a grown MMVQ Q8 activation backing.
struct ggml_sycl_mmvq_q8_retire_marker_kernel;

// Kernel name for the marker that retires a grown dense f16 dequant backing.
struct ggml_sycl_dequant_f16_retire_marker_kernel;

// Kernel name for the marker that retires a grown host-expert MoE scatter scratch backing (llama.cpp-cre6).
struct ggml_sycl_moe_host_scatter_retire_marker_kernel;

// Kernel name for the marker that retires a grown fused Qwen4 recurrent-layer scratch block (qwen4-decode-gdn.hpp).
struct ggml_sycl_qwen4_gdn_retire_marker_kernel;

// Counters for one planned RUNTIME-zone scratch slot (llama.cpp-479i). They exist so a normal run can PROVE the
// planned buffer was used, at WARN level (INFO is invisible at default verbosity): a perplexity that is the same
// with the arm on and off proves nothing about whether the arm ran.
struct planned_scratch_stats {
    uint64_t uses        = 0;      // acquisitions by an op (cache hits do not count)
    uint32_t allocs      = 0;      // backing allocations, the first one included, graph-entry or in-op
    uint32_t op_growths  = 0;      // growths forced by an op: the graph-entry prediction was short
    size_t   peak_demand = 0;      // largest single request seen
    bool     warned      = false;  // the in-op growth WARN (ggml_sycl_planned_scratch_acquire) was emitted

    // A decline WARN of the BF16 oneDNN route (ggml_sycl_mul_mat_bf16_onednn) was emitted for this slot. Apart from
    // `warned`, so a route decline does not silence the growth WARN of an f16 op sharing the slot, nor the reverse.
    bool route_declined_warned = false;

    // The recording attachment (graph_retention_token) and the backing (owner_control_id) this slot last pinned into
    // a graph's retention, so a recording pins a backing once rather than once per op.
    uint64_t pinned_token   = 0;
    uint64_t pinned_backing = 0;

    void note_use(size_t required) {
        uses++;
        if (required > peak_demand) {
            peak_demand = required;
        }
    }
};

// ONE allocator for every planned RUNTIME-zone scratch buffer (the dense MMQ/MMVQ Q8_1 src1 buffer and the two
// dense f16 dequant buffers). `backing` / `capacity` are the slot's state; returns the device pointer of a backing
// holding at least `required_size` bytes, growing it if it is short, or nullptr when the RUNTIME zone cannot.
// `grew` (optional) reports whether a new backing was installed.
//
// The destination is the RUNTIME zone, sized for it by unified_cache_get_planned_runtime_zone_requirement(), and
// the spill to a raw device malloc is FORBIDDEN: a buffer that can fall out of the arena is an unplanned byte, and
// 122 such spills (508.5 MB) ran a B50 out of driver headroom.
//
// This used to prefer the WEIGHT zone (2026-06-09, driver 26.22 era) on the claim that "tiny MMVQ Q8 activation
// buffers allocated from arena tail zones can return pointers that fail on first submit". That zone was 99.8%
// committed to weights, so the buffer spilled outside the arena instead. The claim is NOT re-verified here (the
// loaded driver is 26.31): the RUNTIME zone's backing is already resident from startup (the 2026-10-01 EXT_ALLOC
// trace shows it as the first external allocation), so this draws no new headroom, and fattn, the dense scheduler
// and convert already submit from the RUNTIME/SCRATCH tail zones on the B50, which the B50 acceptance runs
// confirmed. If a future driver fails on first submit, report it; do not fall back to WEIGHT.
//
// A buffer shared across ops is race-free only on an in-order queue, where op N+1's producer is ordered after op
// N's consumer. ctx.stream(device, idx) returns one in-order queue for every idx, so this holds for every path
// that reaches here; the assertion turns a future out-of-order queue into a stop instead of a data race.
//
// `cascade_step` is the request's intent constraint of that name: the caller has a next path for a refusal.
template <typename MarkerKernel>
inline void * ggml_sycl_runtime_scratch_ensure(ggml_sycl::mem_handle & backing,
                                               size_t &                capacity,
                                               size_t                  required_size,
                                               int                     device,
                                               sycl::queue &           queue,
                                               const char *            cohort,
                                               bool *                  grew         = nullptr,
                                               bool                    cascade_step = false) {
    if (grew) {
        *grew = false;
    }
    if (required_size == 0) {
        return nullptr;
    }
    GGML_ASSERT(queue.has_property<sycl::property::queue::in_order>() &&
                "a shared planned scratch buffer requires an in-order queue");
    if (backing.valid() && capacity >= required_size) {
        auto resolved = backing.resolve(device);
        return resolved ? resolved.ptr : nullptr;
    }

    ggml_sycl::alloc_request req{};
    req.queue                                     = &queue;
    req.device                                    = device;
    req.size                                      = required_size;
    req.intent.role                               = ggml_sycl::alloc_role::STAGING;
    req.intent.category                           = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                          = cohort;
    req.intent.constraints.must_device            = true;
    req.intent.constraints.cascade_step           = cascade_step;
    req.intent.constraints.prefer_vram_zone       = ggml_sycl::vram_zone_id::RUNTIME;
    req.intent.constraints.forbid_vram_zone_spill = true;
    ggml_sycl::allocation_result allocation       = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return nullptr;
    }
    const size_t          allocation_size = allocation.owner.metadata().size;
    ggml_sycl::mem_handle replacement =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const auto resolved = replacement.resolve(device);
    if (!resolved.ptr || !resolved.on_device) {
        return nullptr;
    }
    if (backing.valid()) {
        // Growth: kernels already queued on this device may still read the old backing, so it lives until the
        // queue passes this marker. A recorded graph that baked the old pointer holds its own handle (the
        // caller pins it while recording), so this retirement does not free memory such a graph replays against.
        ggml_sycl::retain_handles_until_event({ std::move(backing) }, ggml_sycl_submit_marker<MarkerKernel>(queue));
    }
    backing  = std::move(replacement);
    capacity = allocation_size;
    if (grew) {
        *grew = true;
    }
    return resolved.ptr;
}

// Moves a planned scratch buffer to a new block of `planned` bytes, fewer than it holds, and gives the old one back
// behind the queue's marker. The new block is taken first, so nothing waits for that marker: a retired block is free only
// once its marker has passed and the drain has run. False, with the old block kept, when no piece of the zone holds the
// new one beside it. A plan of 0 gives the block back and takes none.
template <typename Scratch>
inline bool ggml_sycl_planned_scratch_replace(Scratch & buffer, size_t planned, int device, sycl::queue & queue) {
    if (planned == 0) {
        buffer.retire(device, queue);
        return true;
    }
    auto &                slot          = buffer.slot(device);
    const size_t          kept_capacity = slot.backing_capacity;
    ggml_sycl::mem_handle kept          = std::move(slot.backing_handle);
    slot.backing_handle                 = {};
    slot.backing_capacity               = 0;
    if (buffer.ensure_buffer(planned, device, queue) == nullptr) {
        slot.backing_handle   = std::move(kept);
        slot.backing_capacity = kept_capacity;
        return false;
    }
    if (kept.valid()) {
        ggml_sycl::retain_handles_until_event({ std::move(kept) },
                                              ggml_sycl_submit_marker<typename Scratch::retire_marker>(queue));
    }
    return true;
}

// llama.cpp-g6yk, llama.cpp-8vq2: a planned RUNTIME-zone scratch buffer is CLAIMED when its plan is published, before
// any graph and before the compute buffers are placed. A buffer that exists only once an op asks for it is counted and
// not reserved: the zone's free bytes can be in pieces by then (B70, Glimmer Q4_K with its drafter: 301.8 MB free and
// no piece of the planned 253.5 MB). After a claim the buffer holds its plan. A claim a larger plan made (a rung of the
// micro-batch ladder that lost) gives way to a block of the smaller plan, or stays where the zone has no piece for that
// block beside it; a buffer an in-op growth took past an unchanged plan stays.
template <typename Scratch>
inline bool ggml_sycl_planned_scratch_claim(Scratch & buffer, size_t planned, int device, sycl::queue & queue) {
    if (buffer.slot(device).claimed > planned && !ggml_sycl_planned_scratch_replace(buffer, planned, device, queue)) {
        return true;  // the larger block serves the smaller plan; `claimed` stays, so a later publish tries again
    }
    if (planned > buffer.capacity(device) && buffer.ensure_buffer(planned, device, queue) == nullptr) {
        return false;
    }
    buffer.slot(device).claimed = planned;
    return true;
}

// The buffers of the dense plan, each true when it holds its plan.
struct ggml_sycl_dense_scratch_claim {
    bool q8   = false;  // the dense MMQ/MMVQ Q8_1 src1 buffer
    bool src0 = false;  // the dense f16 dequant weight copy
    bool src1 = false;  // the dense f16 dequant activation copy
};

// Claims one context's dense plan, the largest buffer first so that the piece it needs is taken while there is one.
template <typename Q8Scratch, typename F16Scratch>
inline ggml_sycl_dense_scratch_claim ggml_sycl_claim_planned_dense_scratch(
    Q8Scratch &                                   q8,
    F16Scratch &                                  src0,
    F16Scratch &                                  src1,
    const ggml_sycl::planned_dense_scratch_plan & plan,
    int                                           device,
    sycl::queue &                                 queue) {
    ggml_sycl_dense_scratch_claim held;
    held.src0 = ggml_sycl_planned_scratch_claim(src0, plan.f16_src0_bytes, device, queue);
    held.src1 = ggml_sycl_planned_scratch_claim(src1, plan.f16_src1_bytes, device, queue);
    held.q8   = ggml_sycl_planned_scratch_claim(q8, plan.q8_bytes, device, queue);
    return held;
}

// Kernel name of the marker that gates the release of a staging buffer a size change displaced.
struct graph_input_staging_retire_marker {};

// The decode prologue memo a backend context keeps (graph-prologue-memo.hpp).
using graph_prologue_memo = ggml_sycl::graph_prologue_memo::memo<ggml_tensor, ggml_backend_buffer_t>;

// One routed row of a MUL_MAT_ID: slot i1 of token i2.
struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

// One BN-wide tile of a grouped MUL_MAT_ID GEMM: rows [n0, n1) of expert `expert` (fused-gemm.cpp).
struct ggml_sycl_grouped_gemm_tile {
    int32_t expert;
    int32_t n0;
    int32_t n1;
};

// The CPU-offload classification of each layer of the model one backend context executes: seeded from that model's
// plan, and filled for the layers the plan does not name as their weights are first dispatched.  Per context, not per
// process: two loaded models have two different layer 7s (llama.cpp-7hcy).
struct ggml_sycl_layer_map {
    std::vector<bool>     on_cpu;
    std::vector<bool>     plan_forced;           // on_cpu came from the plan, not from where a weight resolved
    std::vector<bool>     classified;
    std::atomic<uint64_t> load_generation{ 0 };  // the load boundary it was seeded after; 0 = never

    // `n_layers` is the tensor inventory's count, which is the last loaded model's: the map also holds every layer
    // this context's plan names.
    void reset_to_plan(size_t n_layers, const ggml_sycl::placement_plan & plan) {
        for (const auto & [layer_id, target_device] : plan.layer_device) {
            n_layers = std::max(n_layers, static_cast<size_t>(std::max(layer_id, -1) + 1));
        }
        on_cpu.assign(n_layers, false);
        plan_forced.assign(n_layers, false);
        classified.assign(n_layers, false);
        if (plan.entries.empty()) {
            return;
        }
        for (const auto & [layer_id, target_device] : plan.layer_device) {
            if (layer_id < 0 || static_cast<size_t>(layer_id) >= n_layers) {
                continue;
            }
            on_cpu[layer_id]      = target_device < 0;
            plan_forced[layer_id] = true;
            classified[layer_id]  = true;
        }
    }
};

struct ggml_backend_sycl_context {
    // Retained by MMID queue capabilities so an exact queue binding cannot
    // outlive the backend context that selected it.
    std::shared_ptr<const void> backend_queue_lifetime = std::make_shared<const uint8_t>(0);
    int                                  device;
    std::string                          name;
    mutable std::mutex                   execution_state_mutex;
    uint64_t                             execution_context_id = 0;
    int                                  execution_participant_id = -1;
    uint64_t                             execution_session_id = 0;
    uint64_t                             execution_reset_epoch = 0;
    uint64_t                             execution_graph_epoch = 0;
    uint64_t                             execution_invocation_id = 0;
    bool                                 execution_graph_sealed = false;
    // Dispatch scopes (ggml_sycl_execution_dispatch_scope) holding the tracked graph open on this backend. Ending or
    // clearing the graph while this is nonzero is a contract violation, reported once per invocation through
    // execution_tripwire_invocation. Both guarded by execution_state_mutex.
    int                                  execution_dispatch_depth      = 0;
    uint64_t                             execution_tripwire_invocation = 0;
    std::vector<int>                     execution_aggregate_devices;
    ggml_sycl_layer_map                  layer_map;  // ggml_sycl_context_layer_map() seeds and returns it
    uint64_t                             execution_root_model_id = 0;
    uint64_t                             execution_root_load_txn_id = 0;
    uint32_t                             execution_root_slot = GGML_SYCL_MODEL_SLOT_NONE;
    uint64_t                             execution_root_slot_generation = 0;
    // The context's K and V types (ggml_type), which llama names before its first
    // runtime-context publish. The KV planner sizes NVFP4 in blocks and every
    // other type as f16. A context's types never change.
    int32_t                              kv_type_k                      = GGML_TYPE_F16;
    int32_t                              kv_type_v                      = GGML_TYPE_F16;
    // Set once this context's runtime-context transaction published: its KV
    // was admitted (and is then allocated), so a later same-shape republish
    // keeps the published residency (kv_residency_needs_refit).
    bool                                 runtime_kv_admitted = false;
    // Identity of this context for the planned dense scratch hold (unified_cache_set_planned_scratch_hold): a
    // monotonic id minted at construction, never an address, so a later context that reuses this one's address is
    // not mistaken for it.
    uint64_t                             planned_scratch_owner = ggml_sycl::unified_cache_mint_planned_scratch_owner();
    // Device capability: does this device support SoA weight layout optimization?
    // This is NOT tensor state - it's a static capability of the GPU.
    // Tensor state is tracked per-tensor in ggml_tensor_extra_gpu::optimized_feature
    bool                                 supports_soa_reorder;
    ggml_sycl::UnifiedMatmulOrchestrator matmul_orchestrator;
    uint64_t                             exec_graph_hash = 0;
    int                                  moe_layer_count = 0;

    struct moe_ids_cache_entry {
        uint64_t              hash = 0;
        std::vector<int32_t>  host_ids;
        void *                device_ids   = nullptr;  // Cached ABI view derived from device_handle.
        size_t                device_bytes = 0;
        ggml_sycl::mem_handle device_handle;
        bool                  from_prealloc = false;  // true if device_ids came from Phase 4 pre-allocation

        void * device_ids_ptr(int device) const {
            auto resolved = device_handle.resolve(device);
            return resolved.ptr ? resolved.ptr : device_ids;
        }
    };

    // The key names its source by a non-owning mem_handle_identity, never by a
    // mem_handle: the cache compares a source and never dereferences it, so it
    // must not keep the activation's slice alive past its graph.  The context member and both thread_local
    // maps keyed by this type convert with this one change.
    struct moe_ids_cache_key {
        ggml_sycl_cache_id             id{};
        ggml_sycl::mem_handle_identity handle{};
        const ggml_tensor *            tensor     = nullptr;
        int                            device     = -1;
        size_t                         view_offs  = 0;
        bool                           use_handle = false;
        bool                           use_tensor = false;

        bool operator==(const moe_ids_cache_key & other) const {
            if (device != other.device || view_offs != other.view_offs || use_handle != other.use_handle ||
                use_tensor != other.use_tensor) {
                return false;
            }
            if (use_tensor) {
                return tensor == other.tensor;
            }
            if (use_handle) {
                return handle == other.handle;
            }
            return ggml_sycl::detail::cache_id_equal(id, other.id);
        }
    };

    struct moe_ids_cache_key_hash {
        size_t operator()(const moe_ids_cache_key & key) const {
            size_t h = key.use_tensor ? std::hash<const ggml_tensor *>()(key.tensor) :
                       key.use_handle ? key.handle.hash() :
                                        ggml_sycl::detail::cache_id_hash{}(key.id);
            h        = ggml_sycl::detail::cache_hash_combine(h, std::hash<int>()(key.device));
            h        = ggml_sycl::detail::cache_hash_combine(h, std::hash<size_t>()(key.view_offs));
            h        = ggml_sycl::detail::cache_hash_combine(h, std::hash<bool>()(key.use_handle));
            h        = ggml_sycl::detail::cache_hash_combine(h, std::hash<bool>()(key.use_tensor));
            return h;
        }
    };

    std::unordered_map<moe_ids_cache_key, moe_ids_cache_entry, moe_ids_cache_key_hash> moe_ids_cache;
    std::mutex                                                   graph_mutex;

    struct control_host_alloc {
        void *                ptr  = nullptr;
        size_t                size = 0;
        ggml_sycl::mem_handle owner;
    };

    // Shared-context host-pinned control tensors allocated outside individual
    // ggml buffer spans. They are owned by the backend context so command graph
    // objects can be destroyed before the underlying USM pointers are retired.
    std::vector<control_host_alloc> control_host_allocs;
    std::mutex                      control_host_allocs_mutex;

    // Runtime-created tensor metadata for graph intermediates that need to
    // publish smart handles after cross-device execution. The tensors
    // themselves are owned by ggml_context, so the destructor only releases the
    // extra payloads.
    std::vector<std::pair<ggml_tensor *, ggml_tensor_extra_gpu *>> runtime_tensor_extras;
    std::vector<ggml_sycl::mem_handle>                             graph_retained_handles;

    // L2 prefetch manager for TG optimization (owned by this context)
    // Uses custom deleter to allow incomplete type in header
    std::unique_ptr<ggml_sycl::L2PrefetchManager, ggml_sycl::L2PrefetchManagerDeleter> l2_prefetch_manager;

    // Persistent TG kernel instance (cached across graph_compute calls)
    // Lazy-initialized on first persistent dispatch to avoid allocation when unused
    std::unique_ptr<ggml_sycl::UnifiedKernel, ggml_sycl::UnifiedKernelDeleter> unified_kernel;

    // oneDNN graph SDPA compiled_partition cache (Phase 3 — fattn-onednn.cpp).
    // Opaque pointer (sdpa_partition_cache*) to avoid pulling graph headers here.
    std::unique_ptr<void, ggml_sycl::SdpaCacheDeleter> sdpa_cache;

    // The prompt's layer-ahead expert stream through a VRAM ring (llama.cpp-xod7): made at the first prompt
    // MUL_MAT_ID of a published plan, emptied at the first decode graph, reset in the destructor once the queues have
    // drained.
    std::unique_ptr<ggml_sycl::moe_stream_phase, ggml_sycl::moe_stream_phase_deleter> moe_stream;
    std::shared_ptr<ggml_sycl::moe_gate_probe>                                        gate_probe;

    // One weight whose persistent payload a pointer-table upload gave staged ring slot pointers (llama.cpp-o9uw): the
    // extra, only to reach that payload, and per expert slot whether it took one. No device pointer is kept.
    struct moe_stream_payload_record {
        ggml_tensor_extra_gpu * extra = nullptr;
        std::vector<uint8_t>    staged;
    };

    // The weights whose payload slots took a staged ring slot's pointer since the ring was last given back, keyed by
    // the extra's cache identity (cache_uuid), and moe_stream->ring_releases() when they were last nulled: the slots
    // are nulled and the records dropped once the ring that held them is given back
    // (ggml_sycl_moe_stream_release_payload), which is at end_prompt, at a new ring geometry and in this destructor.
    // Lifetime precondition: a record's extra outlives the record. A model's weights are freed only after every
    // context that runs it, and the map is empty by then; each record is counted on its extra
    // (moe_stream_payload_records), and release_extra_gpu asserts that count is zero, so a weight freed under a live
    // record aborts instead of leaving a dangling extra here.
    std::unordered_map<uint64_t, moe_stream_payload_record> moe_stream_payload;
    uint64_t                                                moe_stream_payload_releases = 0;

    // XMX-v2 flash-attention per-context cache (Phase 4 — fattn-xmx-f16-v2.hpp).
    // Opaque pointer (fattn_xmx_v2_device_cache*); stores the matrix_combinations
    // picker result + local_mem_size fit check. Freed via fattn_xmx_v2_cache_destroy()
    // in the destructor.
    void * fattn_xmx_v2_cache = nullptr;

    // FlashAttention's device buffers that live from one op to the next (fattn.cpp fills and grows them). They are
    // members so they end with the context: a llama_context frees its backends before its model is freed, so nothing
    // here is still allocated when the last model's release asks whether the arena is empty. A holder with a thread's
    // lifetime would outlive every model on an inference thread that never exits. The destructor releases them through
    // ggml_sycl_fattn_release_context_buffers once its queues are drained. Each raw pointer is a cached ABI view of the
    // handle beside it and is valid only while that handle is; `alloc_queue` is the stream a group was allocated on,
    // and a group is allocated again when the context's stream is no longer that one: auto-V2 releases its old
    // buffers there, and the operand-staging group retires them (below, llama.cpp-0194).

    // The identity block table, the sequence lengths and the partition scratch of auto-V2 (GGML_SYCL_PAGED_V2).
    struct fattn_v2_auto_buffers {
        int32_t *             block_table          = nullptr;  // [num_seqs, max_blocks]
        int32_t *             seq_lens             = nullptr;  // [num_seqs]
        size_t                block_table_capacity = 0;        // elements
        size_t                seq_lens_capacity    = 0;        // elements
        ggml_sycl::mem_handle block_table_owner;
        ggml_sycl::mem_handle seq_lens_owner;
        void *                temp_buf          = nullptr;  // [exp_sums | max_logits | tmp_out]
        size_t                temp_buf_capacity = 0;        // bytes
        ggml_sycl::mem_handle temp_buf_owner;
        sycl::queue *         alloc_queue = nullptr;
    };

    // Device copies of the operands that resolve to memory that is not device USM: the sinks, a mask that is not a
    // staged graph input, and the rel bias table and positions when they are not device USM. One slot per operand,
    // reused by every FlashAttention op of the context.
    //
    // A command already submitted may still read the allocation a slot gives up when it grows or its stream changes,
    // so this group does not release it there: the slot retires it to `retired`, with the queue it was allocated on,
    // and fattn.cpp hands it to the retention store behind a barrier on that queue, or to the sink of the graph this
    // thread records on that queue (llama.cpp-0194).
    struct fattn_operand_stage {
        struct slot {
            void *                dev      = nullptr;
            size_t                capacity = 0;  // bytes
            ggml_sycl::mem_handle owner;
        };

        // An allocation a slot gave up, and the queue whose submitted commands may still read it. The queue is held by
        // value, a reference-counted handle: an entry can wait across many reserves, and the context's stream may be
        // replaced meanwhile.
        struct retired_slot {
            ggml_sycl::mem_handle owner;
            sycl::queue           queue;
        };

        slot                      sinks;
        slot                      mask;
        // A second mask slot: a graph_compute holds up to two distinct masks (full and sliding-window attention),
        // and each is staged once for the compute, not once per op. mask_reuse[i] names the tensor and the staged
        // address slot i was filled with in graph_compute `mask_seq`; a tensor pointer is a key only inside that one
        // compute, so a new compute clears them.
        slot mask_alt;
        struct mask_reuse_entry {
            const ggml_tensor * tensor = nullptr;
            const void *        dev    = nullptr;
        };
        mask_reuse_entry mask_reuse[2];
        uint64_t         mask_seq = 0;
        // The causal-tile verdicts of the same compute: whether a mask tensor read as the start-0 causal mask.
        struct causal_verdict {
            const ggml_tensor * tensor = nullptr;
            bool                causal = false;
        };
        causal_verdict            causal_verdicts[2];
        int                       causal_next = 0;
        uint64_t                  causal_seq  = 0;
        slot                      rel_table;
        slot                      rel_q_pos;
        slot                      rel_kv_pos;
        std::vector<retired_slot> retired;
        sycl::queue *             alloc_queue = nullptr;
    };

    struct fattn_context_buffers {
        fattn_v2_auto_buffers v2_auto;
        fattn_operand_stage   operand_stage;
    } fattn_buffers;

    // Reusable per-context Q8_1 scratch slot for NVFP4 resident decode on the context's in-order stream.
    // Still retained per-node until kernel completion so destruction or growth cannot free an in-flight buffer.
    ggml_sycl::mem_handle resident_decode_q8_scratch;
    size_t                resident_decode_q8_scratch_bytes  = 0;
    int                   resident_decode_q8_scratch_device = -1;
    sycl::queue *         resident_decode_q8_scratch_queue  = nullptr;

    queue_ptr qptrs[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_STREAMS] = { { nullptr } };

    // The asynchronous-failure counts when this context was created. Once either moves, this context's graph boundaries
    // fail for the rest of its life: a failed command does not cancel its dependents, so its outputs and the KV rows it
    // wrote may come from work that never ran, and the handler cannot tell whose command failed on a queue every
    // context of the device shares. A context created later starts from the counts at its creation. The two flags are
    // separate facts: `reported` means the [SYCL-ASYNC-FAILURE] line was logged, by whichever boundary saw the failure
    // first; `cleaned` means synchronize's failure branch ran the boundary cleanup for what the context submitted before
    // the failure was seen. graph_compute's refusal never cleans up, because it refuses before any submission. A cleanup
    // run by an exception catch (graph_compute's or synchronize's own) does not set the flag, so the next synchronize may
    // run the cleanup a second time, which finds nothing to release.
    ggml_sycl_async_failure_cursor async_failure_cursor;
    bool                           async_failure_reported = false;
    bool                           async_failure_cleaned  = false;

    explicit ggml_backend_sycl_context(int device) :
        device(device),
        name(GGML_SYCL_NAME + std::to_string(device)),
        supports_soa_reorder(ggml_sycl_info().devices[device].supports_soa_reorder),
        matmul_orchestrator(*this) {
        async_failure_cursor = ggml_sycl_async_failure_snapshot(device);
    }

    ~ggml_backend_sycl_context();

    // Non-movable: UnifiedMatmulOrchestrator has reference member, context created once per backend
    ggml_backend_sycl_context(ggml_backend_sycl_context &&)             = delete;
    ggml_backend_sycl_context & operator=(ggml_backend_sycl_context &&) = delete;

    // Non-copyable (owns resources)
    ggml_backend_sycl_context(const ggml_backend_sycl_context &)             = delete;
    ggml_backend_sycl_context & operator=(const ggml_backend_sycl_context &) = delete;

    queue_ptr stream(int device, int stream) {
        // Re-evaluated every call: TP may be enabled, and the unified cache
        // created, after queues were first accessed.
        if (sycl::queue * execution_queue = ggml_sycl_execution_queue_for_device(device)) {
            if (qptrs[device][stream] != execution_queue) {
                qptrs[device][stream] = execution_queue;
                GGML_SYCL_DEBUG("Using execution queue for device %d stream %d\n", device, stream);
            }
            return execution_queue;
        }
        // Before cache creation, fall back to the device default queue.
        if (qptrs[device][stream] == nullptr) {
            qptrs[device][stream] = &(ggml_sycl_get_device(device).default_queue());
        }
        return qptrs[device][stream];
    }

    queue_ptr stream() { return stream(device, 0); }

#if GGML_SYCL_DNNL
    // llama.cpp-gwno (S4 root cause, jmc5 c-uxch): without a dnnl::graph
    // allocator, a compiled SDPA partition's ~12 MiB scratch is allocated by
    // oneDNN's default SYCL allocator on EVERY dnnl::graph::sycl_interop::execute()
    // (35x/ubatch on the B70 pp512, ~2.7 ms host block each -- a real
    // zeMemAllocDevice/xe_vm_bind round trip the unified cache never sees).
    // dnnl::graph::engine is literally `= dnnl::engine` (dnnl_graph.hpp), so
    // the SAME engine object returned here backs both the primitive API
    // (dnnl::sycl_interop::make_stream, gemm.hpp) and the Graph API
    // (fattn-onednn.cpp's compile()/execute()) -- one make_engine() change
    // reaches both call sites make_engine()/engine_dnnl() ultimately serve.
    dnnl::engine make_engine(sycl::queue * q) {
        // Get the device associated with the queue
        sycl::device  dev = q->get_device();
        // Get the context associated with the queue
        sycl::context ctx = q->get_context();

        if (ggml_sycl::onednn_graph_allocator_enabled()) {
            try {
                dnnl::graph::allocator alloc = dnnl::graph::sycl_interop::make_allocator(
                    ggml_sycl::onednn_graph_sycl_malloc, ggml_sycl::onednn_graph_sycl_free);
                return dnnl::graph::sycl_interop::make_engine_with_allocator(dev, ctx, alloc);
            } catch (const dnnl::error & e) {
                GGML_LOG_WARN(
                    "[SYCL] oneDNN Graph allocator engine construction failed (%s); falling back to oneDNN's "
                    "default allocator -- GGML_SYCL_ONEDNN_CACHE_ALLOCATOR=0 silences this by opting out\n",
                    e.what());
            } catch (...) {
                // Not every failure mode here throws dnnl::error -- a
                // sycl::exception or std::bad_alloc from inside the C API
                // call is equally possible and must reach the same fallback,
                // not propagate out of make_engine() uncaught.
                GGML_LOG_WARN(
                    "[SYCL] oneDNN Graph allocator engine construction failed (non-dnnl exception); falling back "
                    "to oneDNN's default allocator -- GGML_SYCL_ONEDNN_CACHE_ALLOCATOR=0 silences this by opting "
                    "out\n");
            }
        }
        return dnnl::sycl_interop::make_engine(dev, ctx);
    }

    std::unordered_map<sycl::queue *, dnnl::stream> stream_map;
    std::unordered_map<sycl::queue *, dnnl::engine> engine_map;
    std::mutex                                      dnnl_mutex;

    struct dnnl_scratchpad_entry {
        std::vector<ggml_sycl::mem_handle> buffers;
        size_t                             current_index = static_cast<size_t>(-1);
        size_t                             current_size  = 0;
    };

    std::optional<ggml_sycl::mem_handle> allocate_onednn_scratchpad(size_t          size,
                                                                    const queue_ptr q,
                                                                    const char *    cohort_id,
                                                                    const char *    warn_prefix) {
        ggml_sycl::alloc_request req{};
        req.queue                               = q;
        req.device                              = device;
        req.size                                = size;
        req.intent.role                         = ggml_sycl::alloc_role::COMPUTE;
        req.intent.category                     = ggml_sycl::runtime_category::COMPUTE;
        req.intent.cohort_id                    = cohort_id;
        req.intent.constraints.must_device      = true;
        req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::ONEDNN;
        req.suppress_failure_log                = true;

        ggml_sycl::alloc_handle scratchpad_owner{};
        if (!ggml_sycl::unified_alloc(req, &scratchpad_owner) || scratchpad_owner.ptr == nullptr) {
            GGML_LOG_WARN("%s allocation failed (%zu bytes) — falling back to non-oneDNN path\n", warn_prefix, size);
            return std::nullopt;
        }

        ggml_sycl::mem_handle handle =
            ggml_sycl::detail::from_legacy_owned_alloc(std::move(scratchpad_owner), GGML_LAYOUT_AOS);
        auto resolved = handle.resolve(device);
        if (!resolved.ptr || !resolved.on_device) {
            GGML_LOG_WARN("%s allocation resolved off-device (%zu bytes) — falling back to non-oneDNN path\n",
                          warn_prefix, size);
            return std::nullopt;
        }

        return std::move(handle);
    }

    dnnl::stream stream_dnnl(int device, int _stream) {
        auto q = stream(device, _stream);
        return stream_dnnl(q);
    }

    dnnl::engine engine_dnnl_unlocked(sycl::queue * qptr) {
        auto it = engine_map.find(qptr);
        if (it == engine_map.end()) {
            auto eng         = make_engine(qptr);
            engine_map[qptr] = eng;
            return eng;
        }
        return it->second;
    }

    dnnl::engine engine_dnnl(sycl::queue * qptr) {
        std::lock_guard<std::mutex> lock(dnnl_mutex);
        return engine_dnnl_unlocked(qptr);
    }

    dnnl::stream stream_dnnl(sycl::queue * qptr) {
        std::lock_guard<std::mutex> lock(dnnl_mutex);
        auto                        it = stream_map.find(qptr);
        if (it == stream_map.end()) {
            auto eng         = engine_dnnl_unlocked(qptr);
            auto stream      = dnnl::sycl_interop::make_stream(eng, *qptr);
            stream_map[qptr] = stream;
            return stream;
        }
        return it->second;
    }

    dnnl::stream stream_dnnl() { return stream_dnnl(device, 0); }

    // An empty memory is the answer for a 0 B descriptor (nothing to bind) and also what a failed allocation or an
    // unresolved buffer returns; the consumer tells them apart with ggml_sycl_scratchpad_declined (dnnl-ops.hpp), which
    // reads the descriptor's size. The caller must decide that before its first write to the op's output
    // (llama.cpp-23mk S3-4). The zero-size return precedes the lock, so a consumer that asks unconditionally takes no
    // lock for a 0 B descriptor.
    [[nodiscard]] dnnl::memory get_scratchpad_mem(const dnnl::memory::desc & scratchpad_md,
                                                  const dnnl::engine &       eng,
                                                  const queue_ptr            q) {
        size_t scratchpad_size = scratchpad_md.get_size();
        if (scratchpad_size == 0) {
            return dnnl::memory();
        }
        std::lock_guard<std::mutex> lock(dnnl_mutex);

        auto & entry = scratchpad_map[q];

        // Keep old buffers alive for the context lifetime so in-flight oneDNN
        // work can finish after a larger scratchpad replaces the current one.
        if (entry.current_index == static_cast<size_t>(-1) || scratchpad_size > entry.current_size ||
            !entry.buffers[entry.current_index].valid()) {
            auto handle =
                allocate_onednn_scratchpad(scratchpad_size, q, "onednn_scratchpad", "[SYCL] oneDNN scratchpad");
            if (!handle) {
                return dnnl::memory();
            }
            entry.buffers.push_back(std::move(*handle));
            entry.current_index = entry.buffers.size() - 1;
            entry.current_size  = scratchpad_size;
        }

        auto resolved = entry.buffers[entry.current_index].resolve(device);
        if (!resolved.ptr || !resolved.on_device) {
            GGML_LOG_WARN("[SYCL] oneDNN scratchpad resolve failed (%zu bytes) — falling back to non-oneDNN path\n",
                          scratchpad_size);
            return dnnl::memory();
        }

        return dnnl::memory(scratchpad_md, eng, resolved.ptr);
    }

    // Pre-allocate scratchpad pool to a given size
    // Used before graph recording to avoid realloc during recording
    void pre_allocate_scratchpad(size_t size, const queue_ptr q) {
        if (size == 0) {
            return;
        }

        std::lock_guard<std::mutex> lock(dnnl_mutex);

        auto & entry = scratchpad_map[q];

        if (entry.current_index == static_cast<size_t>(-1) || size > entry.current_size ||
            !entry.buffers[entry.current_index].valid()) {
            GGML_SYCL_DEBUG("[SYCL-GRAPH] Pre-allocating scratchpad pool: %zu bytes\n", size);
            auto handle = allocate_onednn_scratchpad(size, q, "onednn_scratchpad_prealloc",
                                                     "[SYCL-GRAPH] oneDNN scratchpad pre-allocation");
            if (!handle) {
                return;
            }
            entry.buffers.push_back(std::move(*handle));
            entry.current_index = entry.buffers.size() - 1;
            entry.current_size  = size;
        }
    }
#endif

    // pool
    std::unique_ptr<ggml_sycl_pool>                                pools[GGML_SYCL_MAX_DEVICES];
    queue_ptr                                                      pool_qptrs[GGML_SYCL_MAX_DEVICES] = { nullptr };
    std::unordered_map<queue_ptr, std::unique_ptr<ggml_sycl_pool>> routed_pools[GGML_SYCL_MAX_DEVICES];
#if GGML_SYCL_DNNL
    std::unordered_map<sycl::queue *, dnnl_scratchpad_entry> scratchpad_map;
#endif

    std::unique_ptr<ggml_sycl_pool>                                host_pools[GGML_SYCL_MAX_DEVICES];
    queue_ptr                                                      host_pool_qptrs[GGML_SYCL_MAX_DEVICES] = { nullptr };
    std::unordered_map<queue_ptr, std::unique_ptr<ggml_sycl_pool>> routed_host_pools[GGML_SYCL_MAX_DEVICES];

    static std::unique_ptr<ggml_sycl_pool> new_pool_for_device(queue_ptr qptr, int device);

    static std::unique_ptr<ggml_sycl_pool> new_pool_for_host(queue_ptr qptr, int device);

    ggml_sycl_pool & pool(int device) {
        queue_ptr active_qptr = stream(device, 0);
        if (pools[device] == nullptr) {
            pools[device]      = new_pool_for_device(active_qptr, device);
            pool_qptrs[device] = active_qptr;
        }
        if (pool_qptrs[device] != active_qptr) {
            auto & routed = routed_pools[device][active_qptr];
            if (routed == nullptr) {
                routed = new_pool_for_device(active_qptr, device);
            }
            return *routed;
        }
        return *pools[device];
    }

    ggml_sycl_pool & pool() { return pool(device); }

#ifdef GGML_SYCL_GRAPH
    struct sycl_exec_graph_key {
        uint64_t graph_hash = 0;
        int      n_nodes    = 0;
        int      device     = -1;
        bool     is_decode  = false;

        bool operator==(const sycl_exec_graph_key & other) const {
            return graph_hash == other.graph_hash && n_nodes == other.n_nodes && device == other.device &&
                   is_decode == other.is_decode;
        }
    };

    // First vertical slice of the server-grade graph-cache model.  The active
    // executable graph still lives in exec_graph, but its identity is now an
    // explicit key instead of scattered n_nodes/phase/hash checks.  Future cache
    // entries should retain mem_handle operands here rather than graph-local raw
    // pointer pins; mem_handle copy/refcounting owns memory lifetime.
    struct sycl_exec_graph_replay_state {
        sycl_exec_graph_key key;
        bool                valid = false;
        // llama.cpp-dkw0 (defect #4, hypothesis: graph_hash collision between two
        // distinct splits that share topology+shape but not tensor identity):
        // identity of the first node recorded into this slot's executable graph,
        // captured at record time so a later "match" decision can be checked
        // against the CURRENT call's first node under GGML_SYCL_DKW0_PTR_CHECK.
        // Empty/zero until the first real record (see sycl_exec_graph_mark_active).
        char        dkw0_node0_name[64] = {};
        int         dkw0_node0_op       = -1;
        char        dkw0_src0_name[64]  = {};
        const void * dkw0_src0_data     = nullptr;
    };

    std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec_graph = nullptr;
    sycl_exec_graph_replay_state                                              active_exec_graph;
    int      exec_graph_n_nodes       = 0;      // Track graph size for cache invalidation
    bool     exec_graph_is_decode     = false;  // Track which phase the cached graph was recorded for
    int      warmup_decode_n_nodes    = 0;      // Track which decode graph has been warmed up
    int      warmup_prompt_n_nodes    = 0;      // Track which prompt graph has been warmed up
    bool     graphs_disabled          = false;  // Set when graph recording fails; disables graphs for this context
    // The optional-layout epoch this context's recorded graphs were checked
    // against (ggml_sycl_optional_layouts_retired() in ggml-sycl.cpp).
    uint64_t optional_layout_epoch          = 0;
    // llama.cpp-dkw0 (defect #4 closing fix): one exec_graph slot per context but
    // partial-offload graphs fragment a token's compute into many small,
    // differently-shaped splits that all cycle through that single slot. The
    // slot then invalidates+re-records almost every eligible call and never
    // gets to replay -- all the cost and unsoundness of command-graph capture
    // (record-mode execution of fragmented splits was bisected as the actual
    // garbage-output mechanism), none of the benefit. This counts consecutive
    // RECORDS whose signature differs from the previously recorded one --
    // observed at the two actual record sites, not at the slot-state check --
    // and permanently falls back to direct dispatch for the context once it
    // trips, leaving the whole-graph regime (single split, stable shape, real
    // reuse -- ngl=99 Mistral/GPT-OSS) untouched: it records once, then every
    // later call is a genuine replay match and the counter never grows past 0.
    // exec_graph_last_recorded_hash/exec_graph_has_recorded deliberately
    // persist across sycl_exec_graph_clear_active(): the slot going empty
    // between eligible calls is exactly the symptom being measured, so the
    // observation point must not itself depend on the slot being populated.
    int      exec_graph_consecutive_misses  = 0;
    bool     exec_graph_replay_futile       = false;
    uint64_t exec_graph_last_recorded_hash  = 0;
    bool     exec_graph_has_recorded        = false;
    // llama.cpp-dkw0 (N9 fix-round-2): the preventive '#'-name scan lives on
    // the SHARED path (before the record/replay branch decision), not inside
    // a specific record branch -- a branch-local placement (tried and
    // reverted) missed fragmentation on at least one path the actual records
    // flowed through, and proving branch-local coverage requires enumerating
    // every path that can reach a record, which the shared path does not
    // need. Memoized against graph_hash so the healthy whole-graph regime
    // (one shape, forever) scans once instead of every call.
    uint64_t exec_graph_last_scanned_hash   = 0;
    bool     exec_graph_has_scanned         = false;
    bool     moe_graphs_disabled      = false;  // Set when a MoE graph epoch retire fails; quarantines graph replay
    bool     moe_graphs_disabled_once = false;  // Set when we skip graphs for a single run
    bool     moe_graph_rerecord       = false;  // Once set, never cleared — MoE models always re-record per token
    bool     graph_recording_dispatch = false;  // Context-scoped guard while compute_impl records a command graph

    // Set per graph_compute call: the MoE preload of THIS split was refused under its tensors' current expert
    // residency (moe-graph-preload-stamp.hpp), so this split runs direct. A residency change re-opens it.
    bool moe_graph_preload_refused = false;

    // Phase of the last split this context classified. A split with no matmul has no batch evidence and keeps it
    // (graph-phase.hpp). Atomic because the classification runs before graph_mutex is taken.
    std::atomic<bool> graph_phase_is_decode{ false };

    // llama's mark for the graphs of a check batch (ggml_backend_sycl_set_check_batch): 2 to 4 rows of one sequence
    // of a model with experts, which take the decode route (graph-phase.hpp). An MTP draft context's calls of 1 to 4
    // tokens carry it too. Read on the thread that computes the graph.
    std::atomic<bool> check_batch{ false };

    // Set per graph_compute call under graph_mutex, before the graph-entry walks: this split may go into a command
    // graph (ggml_sycl_split_may_be_recorded). A product of few Q8_0 rows then keeps MMVQ (llama.cpp-jn7l).
    bool graph_may_be_recorded = false;

    // Under graph_mutex: what ggml_sycl_q8_0_woq_serves_node answered in this graph_compute call, by weight, product
    // rows, device and output stride (llama.cpp-jn7l).
    std::map<std::tuple<const ggml_tensor *, int64_t, int, int64_t>, bool> woq_served_this_graph;

    // The decode graph_compute calls this context has run, and that count when its graph boundary last ran the expert
    // refill: the refill runs only once the first has moved past the second, so one decode graph re-admits at most
    // GGML_SYCL_MOE_REFILL_PER_GRAPH triplets however often the context synchronizes (llama.cpp-sif1).
    std::atomic<uint64_t> decode_graph_count{ 0 };
    std::atomic<uint64_t> refill_decode_graph{ 0 };

    // The expert swap driver's marks (GGML_SYCL_MOE_SWAP=1), read and written only by this context's synchronize:
    // graph_compute_seq at the last boundary it counted, run or not, and decode_graph_count and graph_compute_seq
    // when it last ran, so a boundary stands for every graph since then and a graph that was not a decode one says a
    // prompt pass ran.
    uint64_t swap_seen_seq     = 0;
    uint64_t swap_decode_graph = 0;
    uint64_t swap_graph_seq    = 0;

    uint64_t test_graph_replay_count  = 0;

    // One published retention epoch owns every MMID graphlet currently cached
    // by this backend context. Re-recording publishes a replacement only after
    // the previous exact epoch has drained and retired.
    ggml_sycl::moe::graph_owner_key       moe_retention_epoch{};
    ggml_sycl::moe::published_graph_token moe_retention_token{};
    std::map<int, std::shared_ptr<ggml_sycl::moe::device_terminal>> moe_retention_terminals;

    // === Segmented graph replay for MoE models ===
    // Instead of re-recording the entire graph every token (expensive), we split
    // the compute graph into segments of consecutive non-MoE ops and record each
    // segment as a separate executable graph.  On subsequent tokens:
    //   1. Replay segment 0 (attention/norms before first MoE)
    //   2. Dispatch MoE op 0 individually
    //   3. Replay segment 1 (ops between MoE 0 and MoE 1)
    //   ... and so on
    // This eliminates the per-token re-record overhead (~2024 nodes) while keeping
    // MoE dispatch dynamic (routing changes every token).
    struct moe_graph_segment {
        int start_node;  // Inclusive start index in cgraph->nodes[]
        int end_node;    // Exclusive end index in cgraph->nodes[]
        std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec_graph;
    };

    // One decode split's recorded segments (llama.cpp-7pm2), owned by moe_segment_slots under that split's key.
    // retained_handles is declared first so it is destroyed last: every allocation a segment graph baked a pointer
    // to (sink retentions, pool scratch freed while recording, Q8 scratch, weight handles) outlives the graphs, and
    // the graphs are destroyed only after a queue drain (ggml_sycl_retire_moe_segment_slots).
    struct moe_segment_slot {
        std::vector<ggml_sycl::mem_handle> retained_handles;
        // Per input_refs entry: the staging copy the recording read (graph_input_staging), or an invalid handle when
        // the input is read in place. Holding it keeps the buffer alive past a staging clear; a replay checks that
        // each input still stages to the same allocation, since staging is keyed by tensor struct, not by this key.
        std::vector<ggml_sycl::mem_handle> input_staging;
        std::vector<moe_graph_segment>     segments;
        std::vector<int>                   boundary_nodes;  // dispatched directly between segments
        std::vector<int32_t>               input_refs;      // graph inputs: leaf i as i, node n src j as -(n*S+j)-1
        int                                graphed_segments = 0;
        uint64_t                           plan_epoch        = 0;  // replan epoch at the plan
        // The graph holds a Qwen4 MoE block, whose place in the plan follows its experts: a replan retires the slot.
        bool                               plan_by_residency = false;
    };

    struct moe_graph_moe_dispatch {
        int      node_idx;      // Fused MoE dispatch boundary in cgraph->nodes[]
        uint64_t graph_hash;    // Structural cgraph signature at record time
        uint64_t                           identity_hash;  // Smart-handle operand/descriptor signature at record time
        std::vector<ggml_sycl::mem_handle> retained_handles;
        std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec_graph;
    };

    struct moe_graph_block {
        int      start_node;  // Inclusive start index in cgraph->nodes[]
        int      end_node;    // Exclusive end index in cgraph->nodes[]
        uint64_t graph_hash;
        uint64_t mode_hash;
        uint64_t                           identity_hash;
        // Fused MoE dispatch nodes captured by this recorded safe subrange.
        // The subrange may also contain non-MoE ops, or be a non-MoE range
        // recorded to amortize direct dispatch around GET_ROWS/FA gaps.
        std::vector<int>      moe_nodes;
        std::vector<uint64_t> dispatch_identities;
        std::vector<ggml_sycl::mem_handle> retained_handles;
        std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec_graph;
    };

    struct moe_sequence_graph {
        int      node_idx      = -1;  // Fused MoE dispatch boundary in cgraph->nodes[]
        uint64_t graph_hash    = 0;
        uint64_t identity_hash = 0;
        uint64_t mode_hash     = 0;
        std::vector<ggml_sycl::mem_handle> retained_handles;
        std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec_graph;
    };

    struct moe_sequence_graph_reject_key {
        int      node_idx      = -1;
        uint64_t graph_hash    = 0;
        uint64_t identity_hash = 0;
        uint64_t mode_hash     = 0;

        bool operator==(const moe_sequence_graph_reject_key & other) const {
            return node_idx == other.node_idx && graph_hash == other.graph_hash &&
                   identity_hash == other.identity_hash && mode_hash == other.mode_hash;
        }
    };

    std::vector<moe_graph_segment>      moe_segments;
    std::vector<moe_graph_moe_dispatch> moe_dispatch_graphs;
    std::vector<int>                    moe_node_indices;                       // Indices of MUL_MAT_ID nodes
    int                                 moe_segments_n_nodes              = 0;  // n_nodes when segments were recorded
    bool                                moe_segments_is_decode            = false;
    bool                                moe_segments_valid                = false;
    bool                                moe_fa_post_prompt_record_pending = false;
    int                                 moe_segments_failed_n_nodes       = 0;
    uint64_t                            moe_segments_failed_hash          = 0;
    bool                                moe_segments_failed_is_decode     = false;
    bool                                moe_segments_failed_valid         = false;
    bool                                moe_segments_failed_logged        = false;
    // Decode splits' segments, one slot per split key (llama.cpp-7pm2). Replaces moe_segments for decode.
    ggml_sycl::graph_segment_cache::slot_cache<moe_segment_slot> moe_segment_slots;
    // The decode MUL_MAT_ID splits of a replay-futile context that have had their one try at segmented MoE mode.
    ggml_sycl::graph_segment_cache::probe_memo                   moe_segment_keyed_probes;

    // Direct decode graphlets cache only the fused MoE descriptor dispatches.
    // They are independent from segmented non-MoE graph replay and are safe to
    // drop without changing weight ownership: mem_handles/unified cache retain
    // all underlying allocations.
    std::vector<moe_graph_moe_dispatch> moe_direct_dispatch_graphs;
    int                                 moe_direct_dispatch_graphs_n_nodes   = 0;
    uint64_t                            moe_direct_dispatch_graphs_hash      = 0;
    bool                                moe_direct_dispatch_graphs_is_decode = false;
    bool                                moe_direct_dispatch_graphs_disabled  = false;

    std::vector<moe_graph_block> moe_block_graphs;
    int                          moe_block_graphs_n_nodes    = 0;
    uint64_t                     moe_block_graphs_hash       = 0;
    uint64_t                     moe_block_graphs_mode_hash  = 0;
    bool                         moe_block_graphs_is_decode  = false;
    int                          moe_block_graphs_block_size = 0;
    bool                         moe_block_graphs_valid      = false;
    bool                         moe_block_graphs_disabled   = false;
    std::vector<uint64_t>        moe_block_graphs_dispatch_identities;

    std::vector<moe_sequence_graph>            moe_sequence_graphs;
    std::vector<int>                           moe_sequence_graph_failed_nodes;
    std::vector<moe_sequence_graph_reject_key> moe_sequence_graph_ineligible_nodes;
    int                             moe_sequence_graphs_n_nodes   = 0;
    uint64_t                        moe_sequence_graphs_hash      = 0;
    uint64_t                        moe_sequence_graphs_mode_hash = 0;
    bool                            moe_sequence_graphs_is_decode = false;
    bool                            moe_sequence_graphs_valid     = false;
    bool                            moe_sequence_graphs_disabled  = false;
    const char *                    moe_aggregation_last_decision  = nullptr;
    const char *                    moe_aggregation_last_reject    = nullptr;
    bool                            moe_default_fast_path_quarantined = false;
    const char *                    moe_default_fast_path_quarantine_reason = nullptr;

    // Each retire below reports whether it retired the epoch. A failure leaves the recorded graphs valid, so the
    // caller (the staging-swap gateway) must not trust them and declines; the failure also sets the disabled flag.
    //
    // Cost: this retires the keyed decode slots along with the one-slot segment graphs, and when either holds a
    // recorded graph it waits for the queue before destroying them (no exec graph is destroyed while a replay may
    // still run it). The prompt path calls it before every one-slot record and on its decline paths, so a prompt
    // that records segments costs one queue wait if graphs exist, and the next decode token re-warms and re-records
    // each keyed split. Sparing the keyed slots at the prompt-path calls would save the re-record only where no
    // phase-change clear_active retires them anyway; that needs a measurement before it is worth the extra state.
    bool invalidate_moe_segments() {
        // Every retire of recorded work drops the decode prologue memo as well, before a failure below can return.
        prologue_memo.clear();
        if (!ggml_sycl_retire_moe_graph_epoch(this)) {
            moe_graphs_disabled = true;
            return false;
        }
        if (!ggml_sycl_retire_moe_segment_slots(this)) {
            moe_graphs_disabled = true;
            return false;
        }
        moe_segments.clear();
        moe_dispatch_graphs.clear();
        moe_node_indices.clear();
        moe_segments_n_nodes = 0;
        moe_segments_valid   = false;
        return true;
    }

    bool invalidate_moe_direct_dispatch_graphs() {
        if (!ggml_sycl_retire_moe_graph_epoch(this)) {
            moe_direct_dispatch_graphs_disabled = true;
            return false;
        }
        moe_direct_dispatch_graphs.clear();
        moe_direct_dispatch_graphs_n_nodes   = 0;
        moe_direct_dispatch_graphs_hash      = 0;
        moe_direct_dispatch_graphs_is_decode = false;
        moe_direct_dispatch_graphs_disabled  = false;
        return true;
    }

    bool invalidate_moe_block_graphs() {
        if (!ggml_sycl_retire_moe_graph_epoch(this)) {
            moe_block_graphs_disabled = true;
            return false;
        }
        moe_block_graphs.clear();
        moe_block_graphs_n_nodes    = 0;
        moe_block_graphs_hash       = 0;
        moe_block_graphs_mode_hash  = 0;
        moe_block_graphs_is_decode  = false;
        moe_block_graphs_block_size = 0;
        moe_block_graphs_valid      = false;
        moe_block_graphs_dispatch_identities.clear();
        return true;
    }

    bool invalidate_moe_sequence_graphs() {
        if (!ggml_sycl_retire_moe_graph_epoch(this)) {
            moe_sequence_graphs_disabled = true;
            return false;
        }
        moe_sequence_graphs.clear();
        moe_sequence_graph_failed_nodes.clear();
        moe_sequence_graph_ineligible_nodes.clear();
        moe_sequence_graphs_n_nodes   = 0;
        moe_sequence_graphs_hash      = 0;
        moe_sequence_graphs_mode_hash = 0;
        moe_sequence_graphs_is_decode = false;
        moe_sequence_graphs_valid     = false;
        return true;
    }

    // === Cached per-graph computations (reset when n_nodes changes) ===
    int      cached_persistent_n_nodes = -1;     // n_nodes when persistent check was cached
    uint64_t cached_persistent_sig     = 0;      // graph signature when persistent check was cached
    bool     cached_persistent_result  = false;  // cached should_use_persistent_tg result
    bool     cached_is_decode_phase    = false;  // cached phase detection result

    // MoE phase layouts are persistent unified-cache allocations. Once a graph
    // phase has verified/materialized the planner-selected expert layouts,
    // repeated TG calls do not need to re-resolve every expert handle.
    int  moe_phase_layout_cache_key       = -1;
    bool moe_phase_layout_cache_is_decode = false;
    bool moe_phase_layout_cache_valid     = false;
    bool moe_phase_layout_cache_missing   = true;

    void invalidate_moe_phase_layout_cache() {
        moe_phase_layout_cache_key       = -1;
        moe_phase_layout_cache_is_decode = false;
        moe_phase_layout_cache_valid     = false;
        moe_phase_layout_cache_missing   = true;
    }

    uint64_t cached_graph_sig         = 0;   // cached graph signature hash
    int      cached_graph_sig_n_nodes = -1;  // n_nodes when hash was cached

    // Pre-cached input tensor set for graph_refresh (populated during recording)
    std::vector<ggml_tensor *> cached_input_tensors;
    bool                       input_tensors_cached = false;

    // Stable device staging for graph replay INPUT tensors.
    // The ggml allocator may reassign tensor->data between iterations, but L0 graph
    // replay bakes USM pointers at finalize time. The staging allocation is owned by
    // a mem_handle so lifetime/refcount/free still flow through unified_alloc().
    //
    // Key: llama.cpp-dyi3 -- previously keyed on tensor NAME alone. gemma4's
    // build_attn_inp_kv_iswa() builds a base (global) mask and a SWA (local)
    // mask via the same helper, which unconditionally names every mask
    // tensor "attn_inp_kq_mask" (llama-graph.cpp). Both are genuinely
    // per-token-varying INPUT leaves that are NOT sycl::usm::alloc::device
    // in some configurations (contrary to this task's earlier round-1
    // assumption -- confirmed live via GGML_SYCL_GRAPH_DIAG:
    // "[GRAPH-PRESTAGE] INPUT staged ... attn_inp_kq_mask (data=0x...203840)
    // -> dev 0x...a600000" followed by a SECOND, different-source-address
    // mask staged to the SAME dev slot), so both DID take this staging path
    // and collided under the old name-only key: last writer wins, so one
    // layer class silently replayed the OTHER layer class's mask every
    // token. The tensor's own struct pointer (NOT tensor->data, which the
    // comment above already documents as unstable across iterations) is
    // stable for as long as the owning ggml_cgraph is reused (llama_context's
    // own "graphs reused" contract) and is naturally distinct per logical
    // input regardless of a shared name, so it is the correct identity to
    // key on. Value: {handle, capacity}.
    struct graph_input_staging_entry {
        ggml_sycl::mem_handle handle{};
        size_t                capacity = 0;
    };

    std::unordered_map<const ggml_tensor *, graph_input_staging_entry> graph_input_staging;
    // Bumped whenever an entry is created, replaced, dropped or written
    // through the functions below, so a caller that remembers what it last
    // copied into an input's entry, and looks the entry up again to copy
    // into it itself, can tell it is still the same entry and still holds
    // those bytes.
    uint64_t                                                           graph_input_staging_generation = 0;
    // Set when a size change displaced a live staging handle (graph_input_stage). A recorded graph (exec graph, MoE
    // segments, block graphlets, dense range graphs) bakes the staging POINTER, so graph_prestage_or_decline consumes
    // the flag and retires every recorder that may hold the old one. The displaced handle itself is retained on a
    // marker event at the swap, not freed, so a replay from the previous token may finish reading it. Whether a
    // recorded graph also keeps its own copy of the handle depends on the consumer (GET_ROWS indices do, through
    // terminal_retention_ticket::prepare; a consumer that takes the raw pointer does not), and the map cannot know
    // which consumers baked it.
    bool                               graph_input_staging_swapped = false;

    bool graph_input_stage_lookup(const ggml_tensor *     owner,
                                  size_t                  nbytes,
                                  int                     dev_id,
                                  ggml_sycl::mem_handle * out_handle,
                                  void **                 out_device_ptr) {
        if (!owner || nbytes == 0) {
            return false;
        }
        auto it = graph_input_staging.find(owner);
        if (it == graph_input_staging.end() || it->second.capacity < nbytes || !it->second.handle.valid()) {
            return false;
        }
        auto resolved = it->second.handle.resolve(dev_id);
        if (!resolved.ptr || !resolved.on_device) {
            return false;
        }
        if (out_handle) {
            *out_handle = it->second.handle;
        }
        if (out_device_ptr) {
            *out_device_ptr = resolved.ptr;
        }
        return true;
    }

    // Look up or create a stable device staging buffer for an INPUT tensor.
    // Returns a device pointer that persists across graph iterations.
    // `owner` is the tensor's own struct pointer -- the staging identity;
    // `host_data` is `owner->data`, the current (possibly reassigned since
    // last call) source bytes to copy from.
    void * graph_input_stage(const ggml_tensor * owner, const void * host_data, size_t nbytes, sycl::queue & q) {
        if (!owner) {
            return nullptr;
        }
        int dev_id = -1;
        try {
            dev_id = ggml_sycl_get_device_id_from_queue(q);
        } catch (...) {
        }

        auto it = graph_input_staging.find(owner);
        if (it != graph_input_staging.end() && it->second.capacity >= nbytes) {
            auto resolved = it->second.handle.resolve(dev_id);
            if (resolved.ptr && resolved.on_device) {
                // Reuse existing buffer through the smart copy helper so host
                // staging and pointer ownership stay centralized.
                ggml_sycl::mem_handle src_handle = ggml_sycl::mem_handle::from_direct(
                    const_cast<void *>(host_data), GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, nbytes);
                ggml_sycl::mem_copy(it->second.handle, src_handle, nbytes, q);
                graph_input_staging_generation++;
                return resolved.ptr;
            }
        }

        // The replacement is built into locals and published as the last act, after every failure return. A failure
        // here leaves the old entry live (and whatever recorded graph baked it valid).
        ggml_sycl::alloc_request req{};
        req.queue                          = &q;
        req.device                         = dev_id;
        req.size                           = nbytes;
        req.intent.role                    = ggml_sycl::alloc_role::STAGING;
        req.intent.category                = ggml_sycl::runtime_category::STAGING;
        req.intent.constraints.must_device = true;

        ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
        if (!allocation) {
            return nullptr;
        }

        ggml_sycl::mem_handle handle =
            ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
        auto resolved = handle.resolve(dev_id);
        if (!resolved.ptr || !resolved.on_device) {
            return nullptr;
        }

        // Sync copy to ensure data is ready before recording.
        ggml_sycl::mem_handle src_handle = ggml_sycl::mem_handle::from_direct(
            const_cast<void *>(host_data), GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, nbytes);
        ggml_sycl::mem_copy(handle, src_handle, nbytes, q);
        graph_input_staging_entry & slot = graph_input_staging[owner];
        if (slot.handle.valid()) {
            // A replay from the previous token may still read the displaced buffer: hold it until the last work
            // submitted on this queue completes (an event, not a host wait). The event is taken BEFORE the handle
            // is touched and retain gets a COPY, so a throwing submit or retain leaves the old entry intact (the
            // assignment below then drops the map's own reference). The event comes from the marker helper that
            // avoids the Level Zero barrier-event corruption. The recorders that baked the pointer are retired by
            // the gateway, which consumes the flag.
            sycl::event retire = ggml_sycl_submit_marker<graph_input_staging_retire_marker>(q);
            graph_input_staging_swapped = true;
            ggml_sycl::retain_handles_until_event({ slot.handle }, retire);
        }
        slot.handle   = std::move(handle);
        slot.capacity = nbytes;
        graph_input_staging_generation++;
        return slot.handle.resolve(dev_id).ptr;
    }

    bool graph_input_refresh(const ggml_tensor * owner, const void * host_data, size_t nbytes, sycl::queue & q) {
        int dev_id = -1;
        try {
            dev_id = ggml_sycl_get_device_id_from_queue(q);
        } catch (...) {
        }

        ggml_sycl::mem_handle dst_handle{};
        void *                dst_ptr = nullptr;
        if (!graph_input_stage_lookup(owner, nbytes, dev_id, &dst_handle, &dst_ptr) || !dst_ptr || !host_data) {
            return false;
        }

        ggml_sycl::mem_handle src_handle = ggml_sycl::mem_handle::from_direct(
            const_cast<void *>(host_data), GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, nbytes);
        (void) ggml_sycl::mem_copy_async(dst_handle, src_handle, nbytes, q);
        graph_input_staging_generation++;
        return true;
    }

    // llama.cpp-dyi3: was previously defined but never called anywhere --
    // graph_input_staging accumulated entries for the process lifetime with
    // no reset across exec_graph re-records/invalidations. Now wired into
    // sycl_exec_graph_clear_active() alongside the other per-generation
    // input caches it already resets (cached_input_tensors, moe phase
    // layout cache) -- a rare phase-boundary event, not a hot path, per
    // that function's own comment.
    void graph_input_staging_clear(sycl::queue & q) {
        GGML_UNUSED(q);
        graph_input_staging.clear();
        graph_input_staging_swapped = false;
        graph_input_staging_generation++;
    }

    // Once an entry's storage is a slice of a tenant
    // cohort's slot, an owning handle parked here past the graph is a holder
    // the re-plan reap would have to name.  An EAGER graph_compute drops those
    // entries on every return path, so no owning tenant handle survives the
    // exit; the staging is re-claimed from the slot on the next graph.  An entry
    // that is the context's own allocation (no tenant tag, which is every entry
    // until a tenant cohort owns this staging) is kept: it is the reuse this map
    // exists for.  Returns the number of entries dropped.
    size_t graph_input_staging_release_tenants() {
        size_t dropped = 0;
        for (auto it = graph_input_staging.begin(); it != graph_input_staging.end();) {
            if (it->second.handle.tenant_cohort() != nullptr) {
                it = graph_input_staging.erase(it);
                ++dropped;
            } else {
                ++it;
            }
        }
        if (dropped != 0) {
            graph_input_staging_generation++;
        }
        return dropped;
    }

    // How many entries are tenant slices, by the same tag the release above tests.  A
    // recording or replaying call parks such entries past its exit (the graph has their
    // addresses baked in), so the re-plan's recorded-state predicate asks has_tenants to
    // name them.
    size_t graph_input_staging_tenant_count() const {
        size_t n = 0;
        for (const auto & entry : graph_input_staging) {
            n += entry.second.handle.tenant_cohort() != nullptr ? 1 : 0;
        }
        return n;
    }

    bool graph_input_staging_has_tenants() const { return graph_input_staging_tenant_count() != 0; }

#    if defined(GGML_SYCL_PRIVATE_TESTING)
    // Parks an entry the production staging path did not build, for a test that needs a tenant
    // slice in the map.  A writer like the others: it bumps the generation.
    void graph_input_staging_adopt_for_test(const ggml_tensor * owner, ggml_sycl::mem_handle && handle, size_t nbytes) {
        graph_input_staging[owner] = { std::move(handle), nbytes };
        graph_input_staging_generation++;
    }
#    endif

    // Pre-allocated buffers for MoE graph recording
    // MUL_MAT_ID needs Q8_1 quantization buffers which cannot be allocated during graph recording
    struct moe_graph_buffers {
        // Q8_1 quantization buffers (one per MUL_MAT_ID in decode phase)
        std::vector<void *> q8_1_buffers;
        std::vector<size_t> q8_1_sizes;

        // Owned persistent graph scratch block. q8_1_buffers are slices of this
        // allocation and remain valid across scratch-pool reset/growth.
        ggml_sycl::mem_handle q8_1_owner;
        void *                q8_1_base  = nullptr;
        size_t                q8_1_bytes = 0;

        // Buffer usage tracking
        int  current_buffer_idx = 0;
        bool initialized        = false;

        // Max dimensions seen (for reallocation check)
        int64_t max_ne10      = 0;  // Max input dimension
        int64_t max_src1_rows = 0;  // Max (ne11 × ne12)

        void reset_usage() { current_buffer_idx = 0; }

        void * get_next_buffer(size_t required_size) {
            if (current_buffer_idx >= (int) q8_1_buffers.size()) {
                return nullptr;  // Fall back to pool alloc
            }
            if (required_size > q8_1_sizes[current_buffer_idx]) {
                return nullptr;  // Buffer too small
            }
            return q8_1_buffers[current_buffer_idx++];
        }

        void free_buffers(queue_ptr /*stream*/) {
            q8_1_owner = {};
            q8_1_buffers.clear();
            q8_1_sizes.clear();
            q8_1_base          = nullptr;
            q8_1_bytes         = 0;
            initialized        = false;
            current_buffer_idx = 0;
            max_ne10           = 0;
            max_src1_rows      = 0;
        }
    } moe_buffers;

    // Pre-allocated buffers for SoA MMVQ graph recording
    // MUL_MAT with SoA reorder flag needs Q8_1 quantization buffers which cannot be
    // allocated from pool during graph recording (pointer would change on replay)
    struct mmvq_soa_buffers_t {
        // Q8_1 quantization buffers (one per SoA MUL_MAT in decode phase)
        std::vector<void *> src1_ddq_buffers;
        std::vector<size_t> src1_ddq_sizes;

        // Bulk allocation (single contiguous block for all sub-buffers)
        void *                bulk_ptr  = nullptr;
        size_t                bulk_size = 0;
        ggml_sycl::mem_handle bulk_owner;

        // Buffer usage tracking
        int  current_buffer_idx = 0;
        bool initialized        = false;
        int  owner_device       = -1;

        // Max dimensions seen (for reallocation check)
        int64_t max_ne10  = 0;  // Max input dimension
        int64_t max_nrows = 0;  // Max rows

        void reset_usage() { current_buffer_idx = 0; }

        bool usable_on_device(int device) const { return initialized && owner_device == device; }

        void * get_next_buffer(size_t                  required_size,
                               int                     device,
                               ggml_sycl::mem_handle * out_handle = nullptr,
                               size_t *                out_offset = nullptr) {
            if (!usable_on_device(device)) {
                return nullptr;
            }
            if (current_buffer_idx >= (int) src1_ddq_buffers.size()) {
                return nullptr;  // Fall back to pool alloc
            }
            if (required_size > src1_ddq_sizes[current_buffer_idx]) {
                return nullptr;  // Buffer too small
            }
            void * ptr = src1_ddq_buffers[current_buffer_idx++];
            if (out_handle) {
                *out_handle = bulk_owner;
            }
            if (out_offset) {
                *out_offset = static_cast<size_t>(static_cast<char *>(ptr) - static_cast<char *>(bulk_ptr));
            }
            return ptr;
        }

        void free_buffers(queue_ptr stream) {
            GGML_UNUSED(stream);
            if (bulk_owner.valid()) {
                bulk_owner = {};
            } else if (bulk_ptr || !src1_ddq_buffers.empty()) {
                GGML_ASSERT(false &&
                            "mmvq_soa_buffers: legacy raw free path reached; bulk_owner should own the allocation");
            }
            bulk_ptr  = nullptr;
            bulk_size = 0;
            src1_ddq_buffers.clear();
            src1_ddq_sizes.clear();
            initialized        = false;
            current_buffer_idx = 0;
            owner_device       = -1;
            max_ne10           = 0;
            max_nrows          = 0;
        }
    } mmvq_soa_buffers;

    // Per-context Q8_1 activation cache for repeated MMVQ inputs.
    // This is scratch reuse, not weight ownership: unified cache owns the
    // backing allocation and the mem_handle is the stable identity.
    // One backing and one cached entry per device: a dense split runs MMVQ on
    // several devices in one graph (llama.cpp-tf8m), and a single backing was
    // reallocated at every device switch, so its pointer never stayed put.
    struct mmvq_q8_activation_cache_t {
        using retire_marker = ggml_sycl_mmvq_q8_retire_marker_kernel;

        struct slot_t {
            ggml_sycl::mem_handle backing_handle;
            size_t                backing_capacity = 0;
            size_t claimed = 0;  // the plan the last claim brought it to (ggml_sycl_planned_scratch_claim)
            planned_scratch_stats stats;

            // The source is named by a non-owning identity, never held: this cache
            // only compares it, so it must not keep an activation slice alive
            // past its graph.
            void *                         cached_q8_1       = nullptr;
            const ggml_tensor *            cached_tensor     = nullptr;
            ggml_sycl::mem_handle_identity cached_src        = {};
            size_t                         cached_src_offset = 0;
            int64_t                        cached_ne10       = 0;
            int64_t                        cached_rows       = 0;
            int64_t                        cached_padded     = 0;
            size_t                         cached_size       = 0;
            bool                           cached_soa_y      = false;
            bool                           valid             = false;

            void invalidate() {
                cached_tensor     = nullptr;
                cached_src        = {};
                cached_src_offset = 0;
                cached_ne10       = 0;
                cached_rows       = 0;
                cached_padded     = 0;
                cached_size       = 0;
                cached_soa_y      = false;
                valid             = false;
            }
        };

        std::array<slot_t, GGML_SYCL_MAX_DEVICES> slots;

        slot_t & slot(int device) {
            GGML_ASSERT(device >= 0 && device < GGML_SYCL_MAX_DEVICES);
            return slots[device];
        }

        const slot_t & slot(int device) const {
            GGML_ASSERT(device >= 0 && device < GGML_SYCL_MAX_DEVICES);
            return slots[device];
        }

        void invalidate() {
            for (slot_t & s : slots) {
                s.invalidate();
            }
        }

        void release() {
            for (slot_t & s : slots) {
                s.invalidate();
                s.cached_q8_1      = nullptr;
                s.backing_handle   = {};
                s.backing_capacity = 0;
                s.claimed          = 0;
            }
        }

        // Gives the device's backing back once the queue has passed what it holds now (and once no recorded graph
        // holds it).
        void retire(int device, sycl::queue & queue) {
            slot_t & s = slot(device);
            if (s.backing_handle.valid()) {
                ggml_sycl::retain_handles_until_event(
                    { std::move(s.backing_handle) },
                    ggml_sycl_submit_marker<ggml_sycl_mmvq_q8_retire_marker_kernel>(queue));
            }
            s.invalidate();
            s.cached_q8_1      = nullptr;
            s.backing_handle   = {};
            s.backing_capacity = 0;
            s.claimed          = 0;
        }

        void * ensure_buffer(size_t required_size, int device, sycl::queue & queue) {
            slot_t & s    = slot(device);
            bool     grew = false;
            void *   ptr  = ggml_sycl_runtime_scratch_ensure<ggml_sycl_mmvq_q8_retire_marker_kernel>(
                s.backing_handle, s.backing_capacity, required_size, device, queue, "mmq-src1-q8", &grew);
            if (grew) {
                // The cached entry described the retired backing.
                s.invalidate();
                s.cached_q8_1 = nullptr;
                s.stats.allocs++;
            }
            return ptr;
        }

        planned_scratch_stats & stats(int device) { return slot(device).stats; }

        ggml_sycl::mem_handle handle(int device) const { return slot(device).backing_handle; }

        // Bytes the device's backing holds; zero before the first ensure_buffer().
        size_t capacity(int device) const { return slot(device).backing_capacity; }

        void * cached_q8_1(int device) const { return slot(device).cached_q8_1; }

        bool matches(int                           device,
                     const ggml_tensor *           tensor,
                     const ggml_sycl::mem_handle & src_handle,
                     size_t                        src_offset,
                     int64_t                       ne10,
                     int64_t                       rows,
                     int64_t                       padded,
                     size_t                        size,
                     bool                          soa_y) const {
            if (!src_handle.valid()) {
                return false;
            }
            const slot_t & s = slot(device);
            return s.valid && s.cached_tensor == tensor && src_handle.identity_equal(s.cached_src) &&
                   s.cached_src_offset == src_offset && s.cached_ne10 == ne10 && s.cached_rows == rows &&
                   s.cached_padded == padded && s.cached_size >= size && s.cached_soa_y == soa_y;
        }

        void store(int                           device,
                   const ggml_tensor *           tensor,
                   const ggml_sycl::mem_handle & src_handle,
                   size_t                        src_offset,
                   void *                        q8_1,
                   int64_t                       ne10,
                   int64_t                       rows,
                   int64_t                       padded,
                   size_t                        size,
                   bool                          soa_y) {
            slot_t & s = slot(device);
            // A source with no allocator identity is not cached: a miss.
            const ggml_sycl::mem_handle_identity src_id =
                src_handle.valid() ? src_handle.identity() : ggml_sycl::mem_handle_identity{};
            if (!src_id.valid()) {
                s.invalidate();
                s.cached_q8_1 = nullptr;
                return;
            }
            s.cached_tensor       = tensor;
            s.cached_src          = src_id;
            s.cached_src_offset   = src_offset;
            s.cached_q8_1         = q8_1;
            s.cached_ne10         = ne10;
            s.cached_rows         = rows;
            s.cached_padded       = padded;
            s.cached_size         = size;
            s.cached_soa_y        = soa_y;
            s.valid               = q8_1 != nullptr;
        }
    } mmvq_q8_activation_cache;

    // One planned RUNTIME-zone scratch cohort, one backing per device: the unified cache owns the backing, the
    // mem_handle is the identity, the RUNTIME zone is the planned home and the raw-malloc spill is forbidden (see
    // ggml_sycl_runtime_scratch_ensure). The marker kernel names the work that retires a grown backing. It serves
    // the two dense f16 dequant buffers and the host-expert MoE scatter scratch below.
    template <typename RetireMarkerKernel> struct planned_runtime_scratch_t {
        using retire_marker = RetireMarkerKernel;

        explicit planned_runtime_scratch_t(const char * cohort) : cohort_id(cohort) {}

        const char * cohort_id;

        struct slot_t {
            ggml_sycl::mem_handle backing_handle;
            size_t                backing_capacity = 0;
            size_t claimed = 0;  // the plan the last claim brought it to (ggml_sycl_planned_scratch_claim)
            planned_scratch_stats stats;
        };

        std::array<slot_t, GGML_SYCL_MAX_DEVICES> slots;

        slot_t & slot(int device) {
            GGML_ASSERT(device >= 0 && device < GGML_SYCL_MAX_DEVICES);
            return slots[device];
        }

        const slot_t & slot(int device) const {
            GGML_ASSERT(device >= 0 && device < GGML_SYCL_MAX_DEVICES);
            return slots[device];
        }

        void release() {
            for (slot_t & s : slots) {
                s.backing_handle   = {};
                s.backing_capacity = 0;
                s.claimed          = 0;
            }
        }

        // Gives the device's backing back once the queue has passed what it holds now (and once no recorded graph
        // holds it).
        void retire(int device, sycl::queue & queue) {
            slot_t & s = slot(device);
            if (s.backing_handle.valid()) {
                ggml_sycl::retain_handles_until_event({ std::move(s.backing_handle) },
                                                      ggml_sycl_submit_marker<RetireMarkerKernel>(queue));
            }
            s.backing_handle   = {};
            s.backing_capacity = 0;
            s.claimed          = 0;
        }

        // Bytes the device's backing holds; zero before the first ensure_buffer().
        size_t capacity(int device) const { return slot(device).backing_capacity; }

        ggml_sycl::mem_handle handle(int device) const { return slot(device).backing_handle; }

        planned_scratch_stats & stats(int device) { return slot(device).stats; }

        void * ensure_buffer(size_t required_size, int device, sycl::queue & queue, bool cascade_step = false) {
            slot_t & s    = slot(device);
            bool     grew = false;
            void *   ptr  = ggml_sycl_runtime_scratch_ensure<RetireMarkerKernel>(
                s.backing_handle, s.backing_capacity, required_size, device, queue, cohort_id, &grew, cascade_step);
            if (grew) {
                s.stats.allocs++;
            }
            return ptr;
        }
    };

    // Per-context, per-device dense f16 dequant scratch (llama.cpp-479i): one buffer for the f16 copy of src0 and
    // one for the f16 copy of src1 in the f16 arm of ggml_sycl_op_mul_mat_sycl, which used to take both from the
    // SCRATCH pool per op. NOT the oneDNN PP reorder scratch (the ONEDNN zone, acquire_onednn_pp_scratch): that one
    // is only used when ggml_sycl_onednn_pp_candidate() holds, and this is what the same arm falls back to when it
    // does not, so the two zones never share a consumer's sizing facts.
    //
    // They are two buffers, not one with two regions, because the src0 copy is needed only when the oneDNN WoQ arm
    // declines and is acquired lazily after src1 is already converted: growing a shared backing at that point
    // would strand the converted src1 in the retired one. Same ownership story as the Q8_1 buffer above.
    using dequant_f16_scratch_t = planned_runtime_scratch_t<ggml_sycl_dequant_f16_retire_marker_kernel>;
    dequant_f16_scratch_t dequant_f16_src0_scratch{ "mul-mat-dequant-f16-src0" },
        dequant_f16_src1_scratch{ "mul-mat-dequant-f16-src1" };

    // Per-context, per-device scratch the host-expert MoE result scatter stages through (llama.cpp-cre6): the CPU's
    // compact result block is copied here, and one kernel places each row at its slot of dst. Sized by
    // unified_cache_get_planned_moe_host_scatter_scratch_bytes() and claimed whole when the runtime-context
    // transaction publishes (ggml_sycl_moe_host_scatter_claim_plan); the scatter itself never allocates it, so a
    // flush larger than the plan goes through in chunks rather than growing it.
    planned_runtime_scratch_t<ggml_sycl_moe_host_scatter_retire_marker_kernel> moe_host_scatter_scratch{
        "moe-host-scatter"
    };

    // Per-context, per-device scratch of the two fused Qwen4 recurrent-layer stages (qwen4-decode-gdn.hpp), recorded
    // and eager alike: a recorded graph keeps its address, so the block is claimed whole, at
    // unified_cache_get_planned_qwen4_gdn_scratch_bytes(), when the runtime-context transaction publishes
    // (ggml_sycl_qwen4_gdn_claim_plan). The stages share it because the context's stream is in order, a graph's
    // launches are chained and a replay is submitted to that stream. A context with no plan for it claims it at the
    // first stage.
    planned_runtime_scratch_t<ggml_sycl_qwen4_gdn_retire_marker_kernel> qwen4_gdn_scratch{ "qwen4-gdn-decode" };

    // What those stages did in this context, logged as one line when it ends.
    ggml_sycl::qwen4_gdn::stage_counts qwen4_gdn_counts;

    // A stage was refused the block: the context does not ask again (the claim at plan publish still may).
    bool qwen4_gdn_scratch_refused = false;

    // One WARN-level line per planned scratch cohort and device that was used (uses, allocs, capacity against the
    // plan, peak demand). Emitted once, at teardown, so a normal run proves the planned buffers were exercised.
    void log_planned_scratch_stats();

    // Pre-allocated buffers for XMX MoE graph recording
    // XMX MoE needs various temporary buffers that can't be allocated during graph recording
    struct xmx_moe_buffers_t {
        // Token sorting buffers (persistent across graph executions)
        sycl::half * tokens_f16_input = nullptr;  // F32->F16 converted tokens [n_input_rows * in_dim]
        sycl::half * tokens_sorted    = nullptr;  // Sorted tokens [total_pairs * in_dim]
        void *       token_map        = nullptr;  // Token mapping for scatter-back [total_pairs] (MoETokenMapping*)
        int32_t *    expert_counts    = nullptr;  // Per-expert token counts [n_experts]
        int32_t *    expert_offsets   = nullptr;  // Prefix sum offsets [n_experts + 1]
        int32_t *    expert_write_pos = nullptr;  // Atomic write positions [n_experts]
        sycl::half * sorted_output    = nullptr;  // XMX output [total_pairs * out_dim]

        // Q8 quantization buffers
        int8_t *     q_tokens     = nullptr;  // Quantized tokens [total_pairs * in_dim]
        sycl::half * token_scales = nullptr;  // Token scales [total_pairs * (in_dim / QK8_0)]

        // Sorted token IDs for fused path
        int32_t * sorted_token_ids = nullptr;  // [total_pairs]

        // Tile mapping buffers for fused XMX MoE kernel
        // Pre-allocated for graph recording (fixed addresses required)
        int32_t * expert_tile_offsets = nullptr;  // [MAX_EXPERTS + 1] prefix sum of tiles per expert
        int32_t * total_tiles         = nullptr;  // [1] scalar: total work tiles across all experts

        // Owning handles for unified-cache allocation. Raw typed pointers above
        // are resolved views used only by kernel/copy ABIs.
        ggml_sycl::mem_handle tokens_f16_input_handle{};
        ggml_sycl::mem_handle tokens_sorted_handle{};
        ggml_sycl::mem_handle token_map_handle{};
        ggml_sycl::mem_handle expert_counts_handle{};
        ggml_sycl::mem_handle expert_offsets_handle{};
        ggml_sycl::mem_handle expert_write_pos_handle{};
        ggml_sycl::mem_handle sorted_output_handle{};
        ggml_sycl::mem_handle q_tokens_handle{};
        ggml_sycl::mem_handle token_scales_handle{};
        ggml_sycl::mem_handle sorted_token_ids_handle{};
        ggml_sycl::mem_handle tile_mapping_handle[2] = {};

        // Maximum supported experts for pre-allocation.
        // Must be >= n_expert for the model (GPT-OSS 120B has 128).
        static constexpr int MAX_EXPERTS = 256;

        // Buffer dimensions (for reallocation check)
        int64_t max_total_pairs  = 0;
        int64_t max_in_dim       = 0;
        int64_t max_out_dim      = 0;
        int64_t max_n_experts    = 0;
        int64_t max_n_input_rows = 0;

        bool initialized = false;

        void reset_usage() {
            // No per-call reset needed - buffers are persistent
        }

        size_t bytes_tokens_f16_input() const {
            return static_cast<size_t>(max_n_input_rows) * static_cast<size_t>(max_in_dim) * sizeof(sycl::half);
        }

        size_t bytes_tokens_sorted() const {
            return static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_in_dim) * sizeof(sycl::half);
        }

        size_t bytes_token_map() const { return static_cast<size_t>(max_total_pairs) * kMoETokenMappingBytes; }

        size_t bytes_expert_counts() const { return static_cast<size_t>(max_n_experts) * sizeof(int32_t); }

        size_t bytes_expert_offsets() const { return static_cast<size_t>(max_n_experts + 1) * sizeof(int32_t); }

        size_t bytes_expert_write_pos() const { return static_cast<size_t>(max_n_experts) * sizeof(int32_t); }

        size_t bytes_sorted_output() const {
            return static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_out_dim) * sizeof(sycl::half);
        }

        size_t bytes_q_tokens() const {
            return static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_in_dim) * sizeof(int8_t);
        }

        size_t bytes_token_scales() const {
            const size_t blocks = static_cast<size_t>(max_in_dim / QK8_0);
            return static_cast<size_t>(max_total_pairs) * blocks * sizeof(sycl::half);
        }

        size_t bytes_sorted_token_ids() const { return static_cast<size_t>(max_total_pairs) * sizeof(int32_t); }

        template <typename T>
        bool allocate_buffer(T **                    ptr,
                             ggml_sycl::mem_handle & handle,
                             sycl::queue &           q,
                             size_t                  count,
                             const char *            cohort_id) {
            if (!ptr || count == 0) {
                return false;
            }
            const size_t             bytes = count * sizeof(T);
            ggml_sycl::alloc_request req{};
            req.queue                               = &q;
            req.device                              = ggml_sycl_get_device_id_from_queue(q);
            req.size                                = bytes;
            req.suppress_failure_log                = true;
            req.intent.role                         = ggml_sycl::alloc_role::GRAPH_TMP;
            req.intent.category                     = ggml_sycl::runtime_category::GRAPH;
            req.intent.cohort_id                    = cohort_id;
            req.intent.constraints.must_device      = true;
            req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;
            ggml_sycl::alloc_handle buffer_owner{};
            if (!ggml_sycl::unified_alloc(req, &buffer_owner) || !buffer_owner.ptr) {
                return false;
            }
            handle        = ggml_sycl::detail::from_legacy_owned_alloc(std::move(buffer_owner));
            auto resolved = handle.resolve(req.device);
            if (!resolved || !resolved.on_device) {
                handle = {};
                return false;
            }
            *ptr = static_cast<T *>(resolved.ptr);
            return true;
        }

        bool allocate_buffer(void **                 ptr,
                             ggml_sycl::mem_handle & handle,
                             sycl::queue &           q,
                             size_t                  bytes,
                             const char *            cohort_id) {
            if (!ptr || bytes == 0) {
                return false;
            }
            ggml_sycl::alloc_request req{};
            req.queue                               = &q;
            req.device                              = ggml_sycl_get_device_id_from_queue(q);
            req.size                                = bytes;
            req.suppress_failure_log                = true;
            req.intent.role                         = ggml_sycl::alloc_role::GRAPH_TMP;
            req.intent.category                     = ggml_sycl::runtime_category::GRAPH;
            req.intent.cohort_id                    = cohort_id;
            req.intent.constraints.must_device      = true;
            req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;
            ggml_sycl::alloc_handle buffer_owner{};
            if (!ggml_sycl::unified_alloc(req, &buffer_owner) || !buffer_owner.ptr) {
                return false;
            }
            handle        = ggml_sycl::detail::from_legacy_owned_alloc(std::move(buffer_owner));
            auto resolved = handle.resolve(req.device);
            if (!resolved || !resolved.on_device) {
                handle = {};
                return false;
            }
            *ptr = resolved.ptr;
            return true;
        }

        template <typename T> void release_buffer(T *& ptr, ggml_sycl::mem_handle & handle, queue_ptr stream) {
            GGML_UNUSED(stream);
            if (handle.valid()) {
                handle = {};
            } else if (ptr) {
                GGML_ASSERT(false && "xmx_moe_buffers: raw pointer without mem_handle owner");
            }
            ptr = nullptr;
        }

        bool allocate_buffers(queue_ptr    stream,
                              int64_t      total_pairs,
                              int64_t      in_dim,
                              int64_t      out_dim,
                              int64_t      n_experts,
                              int64_t      n_input_rows,
                              const char * cohort_prefix) {
            if (!stream || total_pairs <= 0 || in_dim <= 0 || out_dim <= 0 || n_experts <= 0 || n_input_rows <= 0) {
                return false;
            }
            if (in_dim / QK8_0 <= 0) {
                return false;
            }
            max_total_pairs  = total_pairs;
            max_in_dim       = in_dim;
            max_out_dim      = out_dim;
            max_n_experts    = n_experts;
            max_n_input_rows = n_input_rows;

            sycl::queue & q = *stream;
            const bool    ok =
                allocate_buffer(&tokens_f16_input, tokens_f16_input_handle, q,
                                static_cast<size_t>(max_n_input_rows) * static_cast<size_t>(max_in_dim),
                                cohort_prefix) &&
                allocate_buffer(&tokens_sorted, tokens_sorted_handle, q,
                                static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_in_dim),
                                cohort_prefix) &&
                allocate_buffer(&token_map, token_map_handle, q, bytes_token_map(), cohort_prefix) &&
                allocate_buffer(&expert_counts, expert_counts_handle, q, static_cast<size_t>(max_n_experts),
                                cohort_prefix) &&
                allocate_buffer(&expert_offsets, expert_offsets_handle, q, static_cast<size_t>(max_n_experts + 1),
                                cohort_prefix) &&
                allocate_buffer(&expert_write_pos, expert_write_pos_handle, q, static_cast<size_t>(max_n_experts),
                                cohort_prefix) &&
                allocate_buffer(&sorted_output, sorted_output_handle, q,
                                static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_out_dim),
                                cohort_prefix) &&
                allocate_buffer(&q_tokens, q_tokens_handle, q,
                                static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_in_dim),
                                cohort_prefix) &&
                allocate_buffer(&token_scales, token_scales_handle, q,
                                static_cast<size_t>(max_total_pairs) * static_cast<size_t>(max_in_dim / QK8_0),
                                cohort_prefix) &&
                allocate_buffer(&sorted_token_ids, sorted_token_ids_handle, q, static_cast<size_t>(max_total_pairs),
                                cohort_prefix);

            if (!ok) {
                free_buffers(stream);
                return false;
            }
            if (max_n_experts <= MAX_EXPERTS) {
                allocate_tile_mapping(q);
            }
            initialized = true;
            return true;
        }

        // Allocate tile mapping buffers for fused XMX MoE kernel
        // Called once during initialization - enables graph recording with fixed addresses
        void allocate_tile_mapping(sycl::queue & q) {
            if (!expert_tile_offsets) {
                allocate_buffer(&expert_tile_offsets, tile_mapping_handle[0], q, static_cast<size_t>(MAX_EXPERTS + 1),
                                "xmx_moe_tile_offsets");
                allocate_buffer(&total_tiles, tile_mapping_handle[1], q, static_cast<size_t>(1), "xmx_moe_total_tiles");
            }
        }

        // Free tile mapping buffers
        void free_tile_mapping(sycl::queue & q) {
            GGML_UNUSED(q);
            queue_ptr null_stream{};
            release_buffer(expert_tile_offsets, tile_mapping_handle[0], null_stream);
            release_buffer(total_tiles, tile_mapping_handle[1], null_stream);
        }

        void free_buffers(queue_ptr stream) {
            release_buffer(tokens_f16_input, tokens_f16_input_handle, stream);
            release_buffer(tokens_sorted, tokens_sorted_handle, stream);
            release_buffer(token_map, token_map_handle, stream);
            release_buffer(expert_counts, expert_counts_handle, stream);
            release_buffer(expert_offsets, expert_offsets_handle, stream);
            release_buffer(expert_write_pos, expert_write_pos_handle, stream);
            release_buffer(sorted_output, sorted_output_handle, stream);
            release_buffer(q_tokens, q_tokens_handle, stream);
            release_buffer(token_scales, token_scales_handle, stream);
            release_buffer(sorted_token_ids, sorted_token_ids_handle, stream);
            release_buffer(expert_tile_offsets, tile_mapping_handle[0], stream);
            release_buffer(total_tiles, tile_mapping_handle[1], stream);

            max_total_pairs  = 0;
            max_in_dim       = 0;
            max_out_dim      = 0;
            max_n_experts    = 0;
            max_n_input_rows = 0;
            initialized      = false;
        }
    } xmx_moe_buffers;

    // Q8_1 quantization cache for MoE: avoids re-quantizing same input across gate/up/down
    // In MoE layers, the same input is used for all projections - caching saves 3x quantization
    struct moe_quant_cache {
        // The source is a non-owning identity, never a held handle: this cache
        // only compares it, so it must not keep the activation alive past its graph.
        void *                         cached_q8_1 = nullptr;  // Cached Q8_1 quantized data
        ggml_sycl::mem_handle_identity cached_src  = {};       // Source allocation identity
        int64_t                        cached_ne10 = 0;        // Input row width
        int64_t                        cached_rows = 0;        // Number of rows quantized
        size_t                         cached_size = 0;        // Buffer size
        bool                           valid       = false;    // Cache entry is valid

        void invalidate() {
            cached_src  = {};
            cached_ne10 = 0;
            cached_rows = 0;
            valid       = false;
            // Note: don't free cached_q8_1 - it's pool memory that gets reused
        }

        // Check if cache matches current request
        bool matches(const ggml_sycl::mem_handle & src_handle, int64_t ne10, int64_t rows) const {
            if (!valid || !src_handle.valid() || !cached_src.valid()) {
                return false;
            }
            return src_handle.identity_equal(cached_src) && cached_ne10 == ne10 && cached_rows == rows;
        }

        void store(const ggml_sycl::mem_handle & src_handle, void * q8_1, int64_t ne10, int64_t rows, size_t size) {
            const ggml_sycl::mem_handle_identity src_id =
                src_handle.valid() ? src_handle.identity() : ggml_sycl::mem_handle_identity{};
            if (!src_id.valid() || q8_1 == nullptr) {
                invalidate();
                cached_q8_1 = nullptr;
                return;
            }
            cached_src  = src_id;
            cached_q8_1 = q8_1;
            cached_ne10 = ne10;
            cached_rows = rows;
            cached_size = size;
            valid       = true;
        }
    } moe_q8_cache;
#endif

    // Barrier event for cross-ubatch synchronization
    // This provides lighter-weight sync than full queue wait
    std::optional<sycl::event> barrier_event;
    bool                       has_pending_barrier = false;
    std::optional<sycl::event> last_graph_event;
    bool                       last_graph_event_deferred_decode = false;

    // Persistent staging buffer for get_tensor_async readback.
    // Avoids per-call USM host alloc/free overhead for logits readback (~128KB/token).
    // Raw pointer is a cached ABI view; readback_staging_handle owns lifetime.
    void *                readback_staging      = nullptr;
    size_t                readback_staging_size = 0;
    ggml_sycl::mem_handle readback_staging_handle;

    // This backend context's owner serial (docs/design/sycl-mmap-host-tier.md §4.4 "Lifetimes"): the owner its member
    // allocations carry (CONTEXT lifetime, checked after `delete` in ggml_backend_sycl_free), and the key of its host
    // SCRATCH demand and its host holder plan. Never 0.
    uint64_t host_zone_owner_id = ggml_sycl::host_zone_owner_next_id();

    // Persistent host-pinned staging buffer for MMVQ/DMMV/MMQ weight streaming.
    // Eliminates per-token sycl::malloc_host in the mmap-source scatter-gather path.
    // Shared across all three kernel paths (only one runs at a time per context).
    // Grows on first use (or when a larger slice is needed), then stays persistent.
    void *                mmvq_host_staging      = nullptr;
    size_t                mmvq_host_staging_size = 0;
    ggml_sycl::mem_handle mmvq_host_staging_handle;

    // Ensure mmvq_host_staging is at least `needed` bytes.
    // Allocates on first call, grows if needed (rare after warmup).
    // Returns the staging pointer, or nullptr on allocation failure.
    void * ensure_mmvq_host_staging(size_t needed, sycl::queue & queue);

    // Ensure readback_staging is at least `needed` bytes.
    // Persistent host-pinned buffer for D2H readback (get_tensor, logits).
    // Avoids per-call scoped_unified_alloc overhead on the inference path.
    // Grows if needed; stabilizes after warmup.
    void * ensure_readback_staging(size_t needed, sycl::queue & queue);

    // Drop host-pinned staging owners before recycling reset-scoped host zones.
    void release_host_staging_buffers();

    // Reusable device buffer for BLAS fallback (MXFP4 -> F16 dequantization).
    // Allocated lazily on first BLAS fallback, registered with unified cache budget.
    void *                staging_buffer_        = nullptr;
    size_t                staging_buffer_size_   = 0;
    int                   staging_buffer_device_ = -1;
    ggml_sycl::mem_handle staging_buffer_handle_;

    // Get or allocate staging buffer for BLAS fallback.
    // Returns {pointer, size} or {nullptr, 0} if allocation fails.
    std::pair<void *, size_t> get_staging_buffer(size_t needed_bytes, sycl::queue & queue);
    // Free staging buffer and release budget reservation.
    void                      free_staging_buffer();

    ggml_sycl_pool & host_pool(int device) {
        queue_ptr active_qptr = stream(device, 0);
        if (host_pools[device] == nullptr) {
            host_pools[device]      = new_pool_for_host(active_qptr, device);
            host_pool_qptrs[device] = active_qptr;
        }
        if (host_pool_qptrs[device] != active_qptr) {
            auto & routed = routed_host_pools[device][active_qptr];
            if (routed == nullptr) {
                routed = new_pool_for_host(active_qptr, device);
            }
            return *routed;
        }
        return *host_pools[device];
    }

    ggml_sycl_pool & host_pool() { return host_pool(device); }

    // llama.cpp-dyi3/86a7: OBSERVED (not predicted) FA-kernel-family
    // selection for decode-shape (ne01<=1) FLASH_ATTN_EXT dispatches,
    // updated by the real dispatcher in fattn.cpp every time it selects a
    // kernel (ggml_sycl_flash_attn_ext_dispatch_ncols's dispatch_debug_kernel
    // lambda for D<=256; the D==512 branch's own dispatch exit points
    // for D=512). The SYCL-graph gate reads this instead of re-deriving
    // eligibility from tensor shape in a second, independently-maintained
    // classifier -- "one check, one authority" (see the file's own dkw0/
    // one-check-cannot-serve-two-authorities lesson). Monotonic and never
    // reset: once any kernel outside the verified-safe set below is
    // observed for a decode-shape FA op, auto-engagement stays disabled for
    // the rest of this context's life (fail closed).
    //
    // llama.cpp-86a7: this is a POSITIVE ALLOWLIST of individually-verified
    // kernel families, not a threshold or a count of exceptions. Adding a
    // newly-verified kernel means adding an enumerator here and a
    // classification case in classify() below -- an unrecognized kernel
    // name (a real future kernel this task never looked at, or a typo)
    // falls to OTHER and correctly keeps AUTO disabled, the same
    // fail-closed default as before either family existed in this set.
    struct fa_decode_kernel_observation {
        enum class kernel_family : uint8_t {
            // Native ESIMD kernel (fattn_esimd_f16<D,...>/launch_fattn_esimd_f16_optimized<D,...>,
            // fattn-esimd-f16.hpp), D<=256 decode -- llama.cpp-dyi3's original verified route.
            // llama.cpp-zwsj (plan Task P3) also observes D=512 decode dispatches
            // (GGML_SYCL_FA_D512_DECODE_ESIMD, fattn.cpp's D==512 branch) into this SAME
            // bucket rather than a new one, unlike D512_TILE below: it is not a distinct
            // kernel that merely resembles this one, it is a literal new template
            // instantiation of launch_fattn_esimd_f16_optimized -- same source, same
            // graph-safe launch idiom (no wait()/malloc at submission, pointer resolution
            // via the shared graph-input-staging mechanism) -- so the clearance genuinely
            // transfers instead of needing independent re-verification the way D512_TILE did.
            ESIMD_PARTITIONED,
            // Native tile_d512 kernel, D=512 decode (gemma4 global-attention layers) -- llama.cpp-86a7:
            // same graph-safe launch idiom as ESIMD_PARTITIONED (no wait()/malloc at submission, pointer
            // resolution via the shared graph-input-staging mechanism in fattn.cpp), verified individually
            // rather than inherited from D<=256's clearance.
            D512_TILE,
            // The row-list kernel (FLASH_ATTN_EXT with src[5], fattn-qsa-rows.cpp), llama.cpp-i7kf. It meets the
            // same conditions: one submit with no wait() or allocation, operands (the list and its mask included) at
            // fixed addresses or in pre-staged input copies, and graph_fa_ptrs_match compares their pointers and
            // shapes, so a moved or resized one is recorded again. A list or mask that a device op writes keeps its
            // address and is read in place; the recorded op that writes it runs first in every replay.
            QSA_ROWS,
            // Anything else (oneDNN SDPA, VEC safe-decode, XMX, ...): unverified, keeps auto-engagement
            // disabled.
            OTHER,
        };

        uint64_t esimd_partitioned_count = 0;
        uint64_t d512_tile_count         = 0;
        uint64_t qsa_rows_count          = 0;
        uint64_t other_kernel_count      = 0;

        static kernel_family classify(const char * kernel) {
            if (std::strcmp(kernel, "esimd_f16") == 0) {
                return kernel_family::ESIMD_PARTITIONED;
            }
            if (std::strcmp(kernel, "d512_tile") == 0) {
                return kernel_family::D512_TILE;
            }
            if (std::strcmp(kernel, "qsa_rows") == 0) {
                return kernel_family::QSA_ROWS;
            }
            return kernel_family::OTHER;
        }

        // Classify and record in one call so every observation site shares
        // exactly one classifier -- see the "one check, one authority" note
        // above.
        void observe(const char * kernel) {
            switch (classify(kernel)) {
                case kernel_family::ESIMD_PARTITIONED:
                    esimd_partitioned_count++;
                    break;
                case kernel_family::D512_TILE:
                    d512_tile_count++;
                    break;
                case kernel_family::QSA_ROWS:
                    qsa_rows_count++;
                    break;
                case kernel_family::OTHER:
                    other_kernel_count++;
                    break;
            }
        }

        // True once at least one decode-shape FA dispatch has been observed
        // and every one of them reached a kernel in the verified-safe
        // allowlist above.
        bool all_verified_safe() const {
            return (esimd_partitioned_count + d512_tile_count + qsa_rows_count) > 0 && other_kernel_count == 0;
        }
    };
    fa_decode_kernel_observation fa_decode_kernel_obs;

    // Graph signatures this context declined to record because their inputs could not all be staged onto the
    // device (graph_prestage_or_decline). Per context so it dies with it; see graph-prestage-decline-memo.hpp.
    graph_prestage_decline_memo prestage_decline_memo;
    // Bumped once per ggml_backend_sycl_graph_compute call; the decline memo counts a token once by it.
    uint64_t                    graph_compute_seq = 0;
    // The signature, slot key and prestage effect list of the keyed decode graph this context last computed, served
    // again while llama hands it the same graph (GGML_SYCL_GRAPH_PROLOGUE_MEMO). A member, so it dies with the
    // context; invalidate_moe_segments() clears it.
    graph_prologue_memo         prologue_memo;

    // Flag to disable graphs when weight streaming is active
    bool                                                    weight_streaming_graphs_disabled = false;
    std::vector<ggml_sycl::mem_handle>                      graph_weight_leases;
    std::vector<ggml_sycl::mem_handle>                      graph_moe_expert_leases;
    std::vector<ggml_sycl::moe_layer_persistent_descriptor> persistent_moe_descriptors;
    bool                                                    persistent_moe_descriptors_static_valid = false;

    struct fa_graph_ptr_snapshot {
        const void * q                       = nullptr;
        const void * k                       = nullptr;
        const void * v                       = nullptr;
        const void * dst                     = nullptr;
        const void * mask                    = nullptr;
        const void * sinks                   = nullptr;
        int64_t      q_ne[GGML_MAX_DIMS]     = { 0, 0, 0, 0 };
        int64_t      k_ne[GGML_MAX_DIMS]     = { 0, 0, 0, 0 };
        int64_t      v_ne[GGML_MAX_DIMS]     = { 0, 0, 0, 0 };
        int64_t      dst_ne[GGML_MAX_DIMS]   = { 0, 0, 0, 0 };
        // llama.cpp-dyi3: mask/sinks were pointer-checked only -- a shape
        // change on either (e.g. gemma4's base vs SWA mask, which differ in
        // ne[0]==n_kv) at the same pointer would silently replay stale
        // extents. Tracked alongside q/k/v/dst so graph_fa_ptrs_match can
        // catch it and force a re-record instead.
        int64_t      mask_ne[GGML_MAX_DIMS]  = { 0, 0, 0, 0 };
        int64_t      sinks_ne[GGML_MAX_DIMS] = { 0, 0, 0, 0 };

        // Inkling Task 30f (llama.cpp-vuw7): the rel bias table and positions (src[6..8]). q_pos's shape follows Q's.
        const void * rel_table                    = nullptr;
        const void * rel_q_pos                    = nullptr;
        const void * rel_kv_pos                   = nullptr;
        int64_t      rel_table_ne[GGML_MAX_DIMS]  = { 0, 0, 0, 0 };
        int64_t      rel_kv_pos_ne[GGML_MAX_DIMS] = { 0, 0, 0, 0 };

        // the K/V row list (src[5]): a replay reads the list it recorded, not the one the op has now
        const void * rows                   = nullptr;
        int64_t      rows_ne[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    };

    std::vector<fa_graph_ptr_snapshot> fa_graph_ptrs;
    bool                               fa_graph_ptrs_valid     = false;
    bool                               fa_graph_ptrs_recording = false;

    // KV offload manager for long context support (initialized lazily when enabled)
    std::unique_ptr<ggml_sycl::kv_offload_manager> kv_offload_mgr_;

    // Initialize KV offload manager with given configuration
    void init_kv_offload(const ggml_sycl::kv_offload_config & config);

    // Check if KV offload is initialized
    bool has_kv_offload() const { return kv_offload_mgr_ != nullptr; }

    // Get the KV offload manager (must be initialized first)
    ggml_sycl::kv_offload_manager * kv_offload() { return kv_offload_mgr_.get(); }
};

// GGML_OP_ALL_REDUCE_SUM handler for SYCL backend
// For single-device execution, this is a copy operation
// For multi-device TP, this will perform actual all-reduce across devices
void ggml_sycl_all_reduce_sum(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Async FFN computation for Tensor Parallelism pipelining
// Launches FFN computation on device 1 asynchronously (returns immediately)
void ggml_sycl_tp_launch_async_ffn(ggml_backend_sycl_context & ctx,
                                   int                         layer,
                                   const float *               input_dev1,  // Input on device 1
                                   int64_t                     K_full,      // Full model dimension
                                   int64_t                     batch,       // Batch size
                                   const ffn_weight_refs &     weights      // Weight tensor references
);

// Wait for and retrieve async FFN result (blocks until done)
float * ggml_sycl_tp_wait_async_ffn(int layer, int64_t * out_ne0, int64_t * out_ne1, size_t * out_size);

// Async attention computation for Tensor Parallelism pipelining
void ggml_sycl_tp_launch_async_attn(ggml_backend_sycl_context & ctx,
                                    int                         layer,
                                    const float *               input_dev1,  // Input on device 1
                                    int64_t                     K_full,      // Full model dimension
                                    int64_t                     batch,       // Batch size
                                    const attn_weight_refs &    weights      // Weight tensor references
);

// Wait for and retrieve async attention result
float * ggml_sycl_tp_wait_async_attn(int layer, int64_t * out_ne0, int64_t * out_ne1, size_t * out_size);

// common device functions

static __dpct_inline__ float warp_reduce_sum(float x, const sycl::nd_item<3> & item_ct1) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        x += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), x, mask);
    }
    return x;
}

static __dpct_inline__ sycl::float2 warp_reduce_sum(sycl::float2 a, const sycl::nd_item<3> & item_ct1) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        a.x() += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), a.x(), mask);
        a.y() += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), a.y(), mask);
    }
    return a;
}

template <int width = WARP_SIZE> static __dpct_inline__ int warp_reduce_sum(int x) {
    return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), x, sycl::plus<>());
}

template <int width = WARP_SIZE> static __dpct_inline__ float warp_reduce_sum(float x) {
    // Use optimized subgroup reduce for full WARP_SIZE (common case)
    if constexpr (width == WARP_SIZE) {
        return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), x, sycl::plus<float>());
    } else {
        // Fallback for partial subgroup reductions
#pragma unroll
        for (int offset = width / 2; offset > 0; offset >>= 1) {
            x += dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), x, offset, width);
        }
        return x;
    }
}

template <int width = WARP_SIZE> static __dpct_inline__ sycl::float2 warp_reduce_sum(sycl::float2 a) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        a.x() +=
            dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), a.x(), offset, width);
        a.y() +=
            dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), a.y(), offset, width);
    }
    return a;
}

template <int width = WARP_SIZE> static __dpct_inline__ sycl::half2 warp_reduce_sum(sycl::half2 a) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        a = a + dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), a, offset, width);
    }
    return a;
}

static constexpr int ggml_sycl_get_physical_warp_size() {
    // todo: for old iGPU + dGPU case, need to be changed.
    return WARP_SIZE;
}

template <int width = WARP_SIZE> static __dpct_inline__ float warp_reduce_max(float x) {
    // Use optimized subgroup reduce for full WARP_SIZE (common case)
    if constexpr (width == WARP_SIZE) {
        return sycl::reduce_over_group(sycl::ext::oneapi::this_work_item::get_sub_group(), x, sycl::maximum<float>());
    } else {
        // Fallback for partial subgroup reductions
#pragma unroll
        for (int offset = width / 2; offset > 0; offset >>= 1) {
            x = sycl::fmax(x, dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), x,
                                                             offset, width));
        }
        return x;
    }
}

static __dpct_inline__ float warp_reduce_max(float x, const sycl::nd_item<3> & item_ct1) {
    // Use optimized subgroup reduce
    return sycl::reduce_over_group(item_ct1.get_sub_group(), x, sycl::maximum<float>());
}

/* Helper for Computing the linear offset of a ggml_tensor given
per-dimension sizes, strides, and indices */
template <int N>
__dpct_inline__ size_t calculate_offset(const std::array<int, N> & strides, const std::array<int, N> & indices) {
    size_t offset = 0;
#pragma unroll
    for (int i = 0; i < N; i++) {
        auto index_i = indices[i];
        offset += strides[i] * index_i;
    }
    return offset;
}

// Helper for vec loading aligned data
template <typename Tp, int n> inline sycl::vec<Tp, n> vec_aligned_load(const Tp * aligned_ptr) {
    return *reinterpret_cast<const sycl::vec<Tp, n> *>(aligned_ptr);
}

// Helper for accessing pointers with no warnings
template <typename Tp, int dim> static __dpct_inline__ Tp * get_pointer(sycl::local_accessor<Tp, dim> acc) {
    return acc.template get_multi_ptr<sycl::access::decorated::no>().get();
}

int64_t downsample_sycl_global_range(int64_t accumulate_block_num, int64_t block_size);

constexpr size_t ceil_div(const size_t m, const size_t n) {
    return (m + n - 1) / n;
}

bool gpu_has_xmx(sycl::device & dev);

// XMXCapabilities struct and query_xmx_capabilities() declaration
// moved to line ~487 so sycl_device_info can include xmx_caps as a member

// Direct SYCL query for sycl::info::device::host_unified_memory, bypassing
// ggml_sycl_info(). Safe to call from paths that may run during
// ggml_sycl_info()'s own static initialization (mirrors the constraint on
// query_device_memory_no_info() in unified-cache.cpp: dereferencing
// ggml_sycl_info() there can deadlock). Returns false (i.e. "treat as
// discrete") if the query throws.
bool ggml_sycl_device_is_host_unified(const sycl::device & dev);

// The same query, reporting whether it returned: `known` is set true only when
// get_info succeeded, and false when it threw (the return is then false too).
bool ggml_sycl_device_query_host_unified(const sycl::device & dev, bool & known);

// Portable (non-SYCL) queries of total/available system RAM in bytes.
// Returns 0 if detection fails. Used to size VRAM budgets for host-unified
// (integrated) GPUs, whose "global memory" is backed by this same RAM --
// see ggml_sycl_vram_budget_base_mem() below.
size_t ggml_sycl_get_total_system_memory_bytes();
size_t ggml_sycl_get_available_system_memory_bytes();

// Adjusts a raw device memory total for VRAM-budget purposes (see
// llama.cpp-403s). Host-unified (integrated) GPUs report system RAM as
// "global memory" -- an Arrow Lake-S iGPU reporting 231.7 GB drove a
// single-chunk VRAM-arena reservation of nearly the same size, landing
// entirely in TTM shmem (system RAM) backing, for a 19 MB model. Taking a
// raw percentage of that number budgets against memory the host and every
// other allocator on the box need too.
//
// For host-unified devices, returns min(raw_total_mem, a small fixed
// absolute cap, further tightened by a fraction of *currently available*
// system RAM on small machines). A flat PERCENTAGE of raw_total_mem was
// tried first and rejected: on a big-RAM host it can still exceed a real
// discrete card's dedicated VRAM (measured: 25% of ~211 GB available gave
// an integrated GPU a 53 GB arena against the B70's 31.9 GB), so the cap
// must not scale with host RAM. For discrete devices (the common case),
// returns raw_total_mem unchanged: this is a no-op on the existing,
// documented-correct `min(total*pct, free_at_init floored to 64 MiB)`
// discrete-GPU budget path, and GGML_SYCL_VRAM_BUDGET_PCT continues to
// apply (by both call sites, unchanged) on top of whatever this function
// returns.
size_t ggml_sycl_vram_budget_base_mem(bool host_unified, size_t raw_total_mem);

template <int N, class T> std::string debug_get_array_str(const std::string & prefix, const T array[N]) {
    if (LIKELY(!g_ggml_sycl_debug)) {
        return "";
    }
    std::stringstream ss;
    ss << prefix << "=[";
    for (std::size_t i = 0; i < N - 1; ++i) {
        ss << array[i] << ", ";
    }
    if constexpr (N > 0) {
        ss << array[N - 1];
    }
    ss << "]";
    return ss.str();
}

inline std::string debug_get_tensor_str(const std::string & prefix,
                                        const ggml_tensor * tensor,
                                        const std::string & suffix = "") {
    std::stringstream ss;
    if (LIKELY(!g_ggml_sycl_debug)) {
        return ss.str();
    }
    ss << prefix.c_str() << "=";
    if (tensor) {
        ss << "'" << tensor->name << "':type=" << ggml_type_name(tensor->type);
        ss << debug_get_array_str<GGML_MAX_DIMS>(";ne", tensor->ne);
        ss << debug_get_array_str<GGML_MAX_DIMS>(";nb", tensor->nb);

        if (!ggml_is_contiguous(tensor)) {
            ss << ";strided";
        }
        if (ggml_is_permuted(tensor)) {
            ss << ";permuted";
        }
    } else {
        ss << "nullptr";
    }
    ss << suffix;
    return ss.str();
}

inline void debug_check_tensor_ptr(const ggml_tensor * tensor, const char * tag) {
    if (LIKELY(!g_ggml_sycl_debug) || tensor == nullptr || tensor->buffer == nullptr || tensor->data == nullptr) {
        return;
    }

    void * base = ggml_backend_buffer_get_base(tensor->buffer);
    size_t size = ggml_backend_buffer_get_size(tensor->buffer);
    if (base == nullptr || size == 0) {
        return;
    }

    const size_t alloc    = ggml_backend_buffer_get_alloc_size(tensor->buffer, tensor);
    char *       begin    = static_cast<char *>(base);
    char *       end      = begin + size;
    char *       data     = static_cast<char *>(tensor->data);
    const bool   in_range = (data >= begin) && (data + alloc <= end);
    if (!in_range) {
        GGML_LOG_ERROR("[SYCL][PTR] %s tensor=%s data=%p alloc=%zu base=%p size=%zu end=%p\n", tag, tensor->name,
                       tensor->data, alloc, base, size, end);
    } else if (g_ggml_sycl_debug >= 2) {
        GGML_SYCL_DEBUG("[SYCL][PTR] %s tensor=%s data=%p alloc=%zu base=%p size=%zu\n", tag, tensor->name,
                        tensor->data, alloc, base, size);
    }
}

// Use scope_op_debug_print to log operations coming from running a model
struct scope_op_debug_print {
    // Use string_views to avoid the cost of creating a string and concatenating them
    // string_views must be alive for as long as the object is alive
    // scope_op_debug_print are used with string literals in practice which are stored in constant space so always accessible
    scope_op_debug_print(const std::string_view & func,
                         const std::string_view & func_suffix,
                         const ggml_tensor *      dst,
                         std::size_t              num_src,
                         const std::string_view & suffix = "") :
        func(func),
        func_suffix(func_suffix) {
        if (LIKELY(!g_ggml_sycl_debug)) {
            return;
        }
        GGML_SYCL_DEBUG("[SYCL][OP] call %s%s:", func.data(), func_suffix.data());
        GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" dst", dst).c_str());
        debug_check_tensor_ptr(dst, "dst");
        if (dst) {
            for (std::size_t i = 0; i < num_src; ++i) {
                GGML_SYCL_DEBUG("%s", debug_get_tensor_str("\tsrc" + std::to_string(i), dst->src[i]).c_str());
                debug_check_tensor_ptr(dst->src[i], ("src" + std::to_string(i)).c_str());
            }
        }
        GGML_SYCL_DEBUG("%s\n", suffix.data());
    }

    scope_op_debug_print(const std::string_view & func,
                         const ggml_tensor *      dst,
                         std::size_t              num_src,
                         const std::string_view & suffix = "") :
        scope_op_debug_print(func, "", dst, num_src, suffix) {}

    ~scope_op_debug_print() { GGML_SYCL_DEBUG("[SYCL][OP] call %s%s done\n", func.data(), func_suffix.data()); }

  private:
    std::string_view func;
    std::string_view func_suffix;
};

static __dpct_inline__ float get_alibi_slope(const float    max_bias,
                                             const uint32_t h,
                                             const uint32_t n_head_log2,
                                             const float    m0,
                                             const float    m1) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2 * (h - n_head_log2) + 1;

    return dpct::pow(base, exph);
}

static const sycl::uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    const uint32_t d = (uint32_t) d_64;

    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    return sycl::uint3(mp, L, d);
}

static constexpr int ggml_sycl_get_max_cpy_bytes() {
    return 16;
}

template <int nbytes, int alignment = 0> static __dpct_inline__ void ggml_sycl_memcpy_1(void * dst, const void * src) {
    if constexpr (alignment != 0) {
        static_assert(nbytes % alignment == 0, "bad alignment");
    }
    constexpr int nb_per_cpy = alignment == 0 ? nbytes : alignment;

#pragma unroll
    for (int i = 0; i < nbytes / nb_per_cpy; ++i) {
        if constexpr (nb_per_cpy == 1) {
            ((char *) dst)[i] = ((const char *) src)[i];
        } else if constexpr (nb_per_cpy == 2) {
            ((short *) dst)[i] = ((const short *) src)[i];
        } else if constexpr (nb_per_cpy == 4) {
            ((int *) dst)[i] = ((const int *) src)[i];
        } else if constexpr (nb_per_cpy == 8) {
            ((sycl::int2 *) dst)[i] = ((const sycl::int2 *) src)[i];
        } else if constexpr (nb_per_cpy == 16) {
            ((sycl::int4 *) dst)[i] = ((const sycl::int4 *) src)[i];
        } else {
            static_assert(nbytes == 0 && nbytes == -1, "bad nbytes");
        }
    }
}

static __dpct_inline__ uint32_t fastdiv(uint32_t n, const sycl::uint3 fastdiv_values) {
    const uint32_t hi = sycl::mul_hi<unsigned>(n, fastdiv_values.x());
    return (hi + n) >> fastdiv_values.y();
}

static __dpct_inline__ uint32_t fastmodulo(uint32_t n, const sycl::uint3 fastdiv_values) {
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z();
}

static __dpct_inline__ sycl::uint2 fast_div_modulo(uint32_t n, const sycl::uint3 fastdiv_values) {
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    const uint32_t mod_val = n - div_val * fastdiv_values.z();
    return sycl::uint2(div_val, mod_val);
}

template <int n> struct ggml_sycl_unroll {
    template <typename Func, typename... Args> void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        ggml_sycl_unroll<n - 1>{}(f, args...);
    }
};

template <> struct ggml_sycl_unroll<1> {
    template <typename Func, typename... Args> void operator()(const Func & f, Args... args) const { f(0, args...); }
};

static constexpr bool fast_fp16_available(const int cc) {
    GGML_UNUSED(cc);
    return true;
}

static __dpct_inline__ int ggml_sycl_dp4a(const int a, const int b, int c) {
    return dpct::dp4a(a, b, c);
}

static __dpct_inline__ float ggml_sycl_e8m0_to_fp32(uint8_t x) {
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
}

static __dpct_inline__ float ggml_sycl_ue4m3_to_fp32(uint8_t x) {
    // Half the format's value, because kvalues_mxfp4 holds the E2M1 values doubled.
    // exp > 0: (1 + man/8) * 2^(exp - 8), written as its bits. exp == 0: man * 2^-10. 0x7f and 0xff read as 0.
    const uint32_t exp  = (x >> 3) & 0xfu;
    const uint32_t man  = x & 0x7u;
    const uint32_t bits = ((exp + 119u) << 23) | (man << 20);
    float          normal;
    memcpy(&normal, &bits, sizeof(float));
    const float small = (float) man * 0x1p-10f;
    const float value = exp == 0 ? small : normal;
    return (x & 0x7fu) == 0x7fu ? 0.0f : value;
}

// The SYCL backend has no FP8 E4M3 KV cache path, and this stub keeps it that way: it returns false even for
// GGML_TYPE_F8_E4M3, so supports_op declines FLASH_ATTN_EXT over FP8 K/V (fattn.cpp,
// ggml_sycl_flash_attn_ext_supported) and SET_ROWS into an FP8 dst (ggml-sycl.cpp). Every FP8 branch the FA
// dispatch and kernels carry is unreachable behind it (llama.cpp-ol6a). Returning true for GGML_TYPE_F8_E4M3 needs
// all of these first, or FP8 bytes are read as half:
//   - the xmx_v2 ladder in ggml_sycl_flash_attn_ext_dispatch_ncols: DISPATCH_NCOLS_CTX_ACC and the force ladder
//     never instantiate launch_fattn_xmx_v2_f16<..., kv_is_fp8 = true>, so every ncols arm reads K/V as half;
//   - an FP8 reader in the tile kernels (fattn-tile.hpp casts K and V to half2);
//   - an FP8 case in ggml_sycl_op_set_rows' dst-type switch (its kernel, set_rows_sycl_fp8, has no caller);
//   - test-backend-ops FLASH_ATTN_EXT cases with F8_E4M3 K/V at D=64 and D=128 and nb >= 8, which are the RED.
// The VEC, ESIMD, D=64 PP, oneDNN and xmx v1 routes decline FP8 on their own.
static inline bool ggml_sycl_type_is_fp8_e4m3(ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

// Application-level SYCL submission timeout watchdog.
// Heartbeat is a single relaxed atomic store (~1ns). A polling thread wakes
// every 500 ms; if time since the last heartbeat exceeds GGML_SYCL_OP_TIMEOUT_MS
// (default 30000, 0 disables) the process is _Exit(1)'d with a diagnostic log,
// pre-empting the xe driver's 10s-reset-and-accumulate cascade.
void ggml_sycl_watchdog_start();
void ggml_sycl_watchdog_stop();
void ggml_sycl_watchdog_heartbeat();
void ggml_sycl_watchdog_non_graph_begin();
void ggml_sycl_watchdog_non_graph_end();

// Standard property list for all directly-created GPU in-order queues.
// Includes enable_profiling only when ggml_sycl_queue_profiling_enabled() answers on: GGML_SYCL_QUEUE_PROFILING=1, or
// the knob unset while a profiling diagnostic is requested (queue-profiling.hpp). On the Level Zero v2 adapter a
// profiling queue reads a device timestamp for every command it submits, and only the diagnostics read the result;
// without the property GPT-OSS 20B decode measured 12 to 26 % faster and a Qwen prefill 34 % faster, nothing slower
// (driver 26.44, 2026-11-24).
// Use this for every `new sycl::queue(...)` call that targets a GPU device.
inline sycl::property_list default_queue_properties() {
    if (ggml_sycl_queue_profiling_enabled()) {
        return sycl::property_list{ sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} };
    }
    return sycl::property_list{ sycl::property::queue::in_order{} };
}

// Combined pin/unpin skip guard: returns true when per-op pin/unpin should be
// skipped because the placement planner is authoritative AND the eviction guard
// is active (SYCL graph compute in progress).  Combining both conditions into
// one helper ensures ggml-sycl.cpp and binbcast.cpp stay in sync.
inline bool ggml_sycl_should_skip_pin_unpin(int device) {
    return g_ggml_sycl_graph_recording || (ggml_sycl_planner_authoritative_residency_active(device) &&
                                           ggml_sycl::unified_cache_is_graph_compute_active());
}

#endif  // GGML_SYCL_COMMON_HPP

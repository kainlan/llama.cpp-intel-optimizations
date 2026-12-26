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

#include "getrows.hpp"

#include "common.hpp"
#include "dequantize.hpp"
#include "get-rows-kquant.hpp"
#include "getrows-dma-retry.hpp"
#include "ggml-backend.h"
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/ops.h"
#include "ggml-impl.h"
#include "mem-ops.hpp"
#include "q8-scale-plane.hpp"
#include "sycl-kernel-profiler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

struct ggml_sycl_get_rows_marker_kernel;

static ggml_sycl_profile_label make_get_rows_profile_label(sycl::queue & queue,
                                                           const char *  name,
                                                           const char *  metadata,
                                                           size_t        bytes = 0) {
    ggml_sycl_profile_label label{};
    label.name       = name;
    label.category   = "memory";
    label.queue_kind = "compute";
    label.metadata   = metadata;
    label.device     = ggml_sycl_get_device_id_from_queue(queue);
    label.bytes      = bytes;
    return label;
}

template <typename MarkerKernel>
static sycl::event ggml_sycl_get_rows_profile_marker(sycl::queue &                    queue,
                                                     const std::vector<sycl::event> & deps,
                                                     const char *                     name,
                                                     const char *                     metadata,
                                                     size_t                           bytes    = 0,
                                                     const char *                     file     = __builtin_FILE(),
                                                     int                              line     = __builtin_LINE(),
                                                     const char *                     function = __builtin_FUNCTION()) {
    // GET_ROWS markers submit real marker/barrier commands, so record_returned_event
    // would lose the host submit bracket and callsite required for node-context attribution.
    if (!ggml_sycl_kernel_profile_enabled()) {
        return ggml_sycl_submit_marker<MarkerKernel>(queue, deps);
    }

    ggml_sycl_profile_label label = make_get_rows_profile_label(queue, name, metadata, bytes);
    return ggml_sycl_profile_submit(queue, label, [&](sycl::queue & profiled_queue) {
        return ggml_sycl_submit_marker<MarkerKernel>(profiled_queue, deps);
    }, file, line, function);
}

static const ggml_tensor * get_storage_tensor(const ggml_tensor * t) {
    const ggml_tensor * current = t;
    while (current && current->view_src != nullptr) {
        current = current->view_src;
    }
    return current;
}

static size_t get_view_byte_offset(const ggml_tensor * t) {
    size_t              offset  = 0;
    const ggml_tensor * current = t;
    while (current && current->view_src != nullptr) {
        offset += current->view_offs;
        current = current->view_src;
    }
    return offset;
}

static int64_t get_view_row_offset(const ggml_tensor * t) {
    int64_t             offset  = 0;
    const ggml_tensor * current = t;
    while (current && current->view_src != nullptr) {
        if (current->nb[1] > 0) {
            offset += static_cast<int64_t>(current->view_offs / current->nb[1]);
        }
        current = current->view_src;
    }
    return offset;
}

static inline ggml_sycl::mem_handle ggml_sycl_get_rows_host_handle(void * ptr, size_t extent) {
    return ggml_sycl::mem_handle::from_direct(
        ptr, GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, extent);
}

static void ggml_sycl_get_rows_debug_copy_to_host(ggml_backend_sycl_context & ctx,
                                                  void *                      host_dst,
                                                  const void *                src,
                                                  size_t                      bytes) {
    if (!ctx.stream() || !host_dst || !src || bytes == 0) {
        return;
    }

    const ggml_sycl::memory_location loc           = ggml_sycl::query_location(src, ctx.device);
    const bool                       src_on_device = loc.on_device();
    const int                        src_device    = src_on_device && loc.device >= 0 ?
                                                         loc.device :
                                                         (src_on_device ? ctx.device : ggml_sycl::mem_handle::HOST_DEVICE);
    ggml_sycl::mem_handle            dst_handle    = ggml_sycl_get_rows_host_handle(host_dst, bytes);
    ggml_sycl::mem_handle            src_handle =
        ggml_sycl::mem_handle::from_direct(const_cast<void *>(src), GGML_LAYOUT_AOS, src_on_device, src_device, bytes);
    ggml_sycl::mem_copy(dst_handle, src_handle, bytes, *ctx.stream());
}

static bool ggml_sycl_debug_getrows_tokens_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * env = std::getenv("GGML_SYCL_DEBUG_GET_ROWS_TOKENS");
        enabled          = (env && std::atoi(env) != 0) ? 1 : 0;
    }
    return enabled != 0;
}

static const char * ggml_sycl_layout_mode_name_local(layout_mode mode) {
    switch (mode) {
        case GGML_LAYOUT_AOS:
            return "aos";
        case GGML_LAYOUT_SOA:
            return "soa";
        case GGML_LAYOUT_COALESCED:
            return "coalesced";
        case GGML_LAYOUT_XMX_TILED:
            return "xmx_tiled";
        case GGML_LAYOUT_XMX_GEMM_TILED:
            return "xmx_gemm_tiled";
        case GGML_LAYOUT_ONEDNN_PACKED:
            return "onednn_packed";
        default:
            return "unknown";
    }
}

static const char * ggml_sycl_usm_alloc_name(sycl::usm::alloc alloc) {
    switch (alloc) {
        case sycl::usm::alloc::host:
            return "host";
        case sycl::usm::alloc::shared:
            return "shared";
        case sycl::usm::alloc::device:
            return "device";
        default:
            return "unknown";
    }
}

static bool ggml_sycl_get_rows_alloc_host_stage(size_t                  bytes,
                                                sycl::queue &           queue,
                                                int                     device,
                                                const char *            cohort_id,
                                                ggml_sycl::mem_handle & owner) {
    owner = {};
    if (bytes == 0) {
        return true;
    }

    ggml_sycl::alloc_request req{};
    req.queue                               = &queue;
    req.device                              = device;
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::STAGING;
    req.intent.category                     = ggml_sycl::runtime_category::STAGING;
    req.intent.cohort_id                    = cohort_id;
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    req.suppress_failure_log                = true;

    owner = ggml_sycl::unified_allocate(req);
    if (!owner.valid()) {
        return false;
    }

    auto resolved = owner.resolve(device);
    if (!resolved || !resolved.ptr || resolved.on_device) {
        owner = {};
        return false;
    }
    return true;
}

template <typename T> struct ggml_sycl_get_rows_device_temp {
    ggml_sycl::mem_handle                     handle{};
    ggml_sycl::terminal_retention_ticket       retention_ticket{};
    T *                                       ptr    = nullptr;
    sycl::queue *                             queue  = nullptr;
    int                                       device = -1;

    ~ggml_sycl_get_rows_device_temp() { release(); }

    ggml_sycl_get_rows_device_temp()                                                   = default;
    ggml_sycl_get_rows_device_temp(const ggml_sycl_get_rows_device_temp &)             = delete;
    ggml_sycl_get_rows_device_temp & operator=(const ggml_sycl_get_rows_device_temp &) = delete;

    T * alloc(sycl::queue & q, int target, size_t count, const char * cohort_id) {
        release();
        ptr    = nullptr;
        queue  = nullptr;
        device = -1;
        if (count == 0 || target < 0) {
            return nullptr;
        }

        ggml_sycl::alloc_request req{};
        req.queue                               = &q;
        req.device                              = target;
        req.size                                = count * sizeof(T);
        req.intent.role                         = ggml_sycl::alloc_role::STAGING;
        req.intent.category                     = ggml_sycl::runtime_category::STAGING;
        req.intent.cohort_id                    = cohort_id;
        req.intent.constraints.must_device      = true;
        req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::SCRATCH;
        req.suppress_failure_log                = true;

        handle = ggml_sycl::unified_allocate(req);
        if (!handle.valid()) {
            return nullptr;
        }

        auto resolved = handle.resolve(target);
        if (!resolved || !resolved.ptr || !resolved.on_device) {
            handle = {};
            return nullptr;
        }

        retention_ticket = ggml_sycl::terminal_retention_ticket::prepare({}, { handle });
        ptr              = static_cast<T *>(resolved.ptr);
        queue          = &q;
        device         = target;
        return ptr;
    }

    void release() {
        if (!handle.valid()) {
            ptr    = nullptr;
            queue  = nullptr;
            device = -1;
            return;
        }

        auto ticket = std::move(retention_ticket);
        if (queue) {
            try {
                ticket.mark_submitted(*queue);
                sycl::event done = ggml_sycl_submit_marker<ggml_sycl_get_rows_marker_kernel>(*queue);
                ticket.commit(std::move(done));
            } catch (...) {
                try {
                    queue->wait_and_throw();
                } catch (...) {
                }
                handle = {};
            }
        } else {
            handle = {};
        }

        ptr    = nullptr;
        queue  = nullptr;
        device = -1;
    }
};

static bool ggml_sycl_cpu_get_rows_direct(ggml_backend_sycl_context & ctx,
                                          ggml_tensor *               dst,
                                          const void *                src0_override,
                                          const char *                reason) {
#ifdef GGML_BACKEND_DL
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(src0_override);
    throw ggml_sycl_fallback_error(reason);
#else
    if (!dst || !dst->src[0] || !dst->src[1]) {
        return false;
    }

    auto * stream = ctx.stream();
    if (!stream) {
        return false;
    }

    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    auto ptr_is_device = [&](const void * ptr) -> bool {
        if (!ptr) {
            return false;
        }
        try {
            return ggml_sycl_get_alloc_type(const_cast<void *>(ptr)) == sycl::usm::alloc::device;
        } catch (...) {
            return false;
        }
    };

    void * src0_orig = ggml_sycl_host_data(src0);
    void * src1_orig = ggml_sycl_host_data(src1);
    void * dst_orig  = ggml_sycl_host_data(dst);

    std::vector<uint8_t>  src0_host;
    std::vector<uint8_t>  src1_host;
    std::vector<uint8_t>  dst_host;
    void *                src0_host_ptr = nullptr;
    void *                src1_host_ptr = nullptr;
    void *                dst_host_ptr  = nullptr;
    ggml_sycl::mem_handle src0_host_owner;
    ggml_sycl::mem_handle src1_host_owner;
    ggml_sycl::mem_handle dst_host_owner;
    const size_t          src0_bytes = ggml_nbytes(src0);
    const size_t          src1_bytes = ggml_nbytes(src1);
    const size_t          dst_bytes  = ggml_nbytes(dst);

    auto alloc_cpu_stage = [&](size_t bytes, const char * cohort_id, ggml_sycl::mem_handle & owner) -> void * {
        if (!ggml_sycl_get_rows_alloc_host_stage(bytes, *stream, ctx.device, cohort_id, owner)) {
            return nullptr;
        }
        auto resolved = owner.resolve(ctx.device);
        if (!resolved || !resolved.ptr || resolved.on_device) {
            owner = {};
            return nullptr;
        }
        return resolved.ptr;
    };

    auto host_stage_handle = [](void * ptr, ggml_sycl::mem_handle & owner, size_t extent) -> ggml_sycl::mem_handle {
        return owner.valid() ? owner : ggml_sycl_get_rows_host_handle(ptr, extent);
    };

    const int queue_device = ggml_sycl_get_device_id_from_queue(*stream);

    bool ok = false;
    try {
        if (src0_override) {
            ggml_sycl_set_host_data(src0, const_cast<void *>(src0_override));
        } else if (ptr_is_device(src0_orig)) {
            src0_host_ptr = alloc_cpu_stage(src0_bytes, "get_rows_cpu_src0", src0_host_owner);
            if (!src0_host_ptr) {
                src0_host.resize(src0_bytes);
                src0_host_ptr = src0_host.data();
            }
            // Category C: synchronous wait required — CPU fallback reads src0 on host immediately.
            auto src0_device_handle =
                ggml_sycl::mem_handle::from_chunk_ptr(src0_orig, queue_device, GGML_LAYOUT_AOS, /*on_device=*/true);
            GGML_ASSERT(src0_device_handle.valid());
            ggml_sycl::mem_copy(host_stage_handle(src0_host_ptr, src0_host_owner, src0_bytes), 0, src0_device_handle, 0, src0_bytes,
                                *stream);
            ggml_sycl_set_host_data(src0, src0_host_ptr);
        }

        if (ptr_is_device(src1_orig)) {
            src1_host_ptr = alloc_cpu_stage(src1_bytes, "get_rows_cpu_src1", src1_host_owner);
            if (!src1_host_ptr) {
                src1_host.resize(src1_bytes);
                src1_host_ptr = src1_host.data();
            }
            // Category C: synchronous wait required — CPU fallback reads src1 on host immediately.
            auto src1_device_handle =
                ggml_sycl::mem_handle::from_chunk_ptr(src1_orig, queue_device, GGML_LAYOUT_AOS, /*on_device=*/true);
            GGML_ASSERT(src1_device_handle.valid());
            ggml_sycl::mem_copy(host_stage_handle(src1_host_ptr, src1_host_owner, src1_bytes), 0, src1_device_handle, 0, src1_bytes,
                                *stream);
            ggml_sycl_set_host_data(src1, src1_host_ptr);
        }

        if (ptr_is_device(dst_orig)) {
            dst_host_ptr = alloc_cpu_stage(dst_bytes, "get_rows_cpu_dst", dst_host_owner);
            if (!dst_host_ptr) {
                dst_host.resize(dst_bytes);
                dst_host_ptr = dst_host.data();
            }
            ggml_sycl_set_host_data(dst, dst_host_ptr);
        }

        ggml_compute_params params = {};
        params.ith                 = 0;
        params.nth                 = 1;
        params.wsize               = 0;
        params.wdata               = nullptr;
        params.threadpool          = nullptr;

        GGML_LOG_WARN("[SYCL] CPU direct get_rows (%s)\n", reason ? reason : "unknown");
        ggml_compute_forward_get_rows(&params, dst);

        if (ptr_is_device(dst_orig)) {
            // Category C: synchronous wait required — must complete H2D copy-back
            // before restoring original tensor pointers below.
            auto dst_device_handle =
                ggml_sycl::mem_handle::from_chunk_ptr(dst_orig, queue_device, GGML_LAYOUT_AOS, /*on_device=*/true);
            GGML_ASSERT(dst_device_handle.valid());
            ggml_sycl::mem_copy(dst_device_handle, 0, host_stage_handle(ggml_sycl_host_data(dst), dst_host_owner, dst_bytes), 0,
                                dst_bytes, *stream);
        }
        ok = true;
    } catch (const sycl::exception & e) {
        GGML_LOG_WARN("[SYCL] CPU direct get_rows failed (%s): %s\n", reason ? reason : "unknown", e.what());
    } catch (...) {
        GGML_LOG_WARN("[SYCL] CPU direct get_rows failed (%s)\n", reason ? reason : "unknown");
    }

    ggml_sycl_set_host_data(src0, src0_orig);
    ggml_sycl_set_host_data(src1, src1_orig);
    ggml_sycl_set_host_data(dst, dst_orig);
    src0_host_owner = {};
    src1_host_owner = {};
    dst_host_owner  = {};

    return ok;
#endif
}

static bool ggml_sycl_wait_after_get_rows_q6_k_soa() {
    static int cached = -1;
    if (cached < 0) {
        const char * env = std::getenv("GGML_SYCL_WAIT_AFTER_GET_ROWS_Q6K");
        cached           = (env && std::strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached == 1;
}

static bool ggml_sycl_get_rows_trace_enabled() {
    static int enabled = -1;
    if (enabled >= 0) {
        return enabled != 0;
    }
    const char * env = std::getenv("GGML_SYCL_GET_ROWS_TRACE");
    enabled          = (env && std::atoi(env) != 0) ? 1 : 0;
    return enabled != 0;
}

static void ggml_sycl_get_rows_tracef(const char * fmt, ...) {
    if (!ggml_sycl_get_rows_trace_enabled()) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "[GET_ROWS] ");
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    va_end(args);
}

static bool ggml_sycl_get_rows_trace_access_enabled() {
    static int enabled = -1;
    if (enabled >= 0) {
        return enabled != 0;
    }
    const char * env = std::getenv("GGML_SYCL_GET_ROWS_TRACE_ACCESS");
    enabled          = (env && std::atoi(env) != 0) ? 1 : 0;
    return enabled != 0;
}

static size_t ggml_sycl_get_rows_index_span_bytes(const ggml_tensor * src1) {
    if (!src1 || src1->type != GGML_TYPE_I32 || src1->ne[0] <= 0 || src1->ne[1] <= 0 || src1->ne[2] <= 0 ||
        src1->ne[3] <= 0) {
        return 0;
    }

    size_t max_offset = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (src1->ne[d] <= 1) {
            continue;
        }
        max_offset += static_cast<size_t>(src1->ne[d] - 1) * static_cast<size_t>(src1->nb[d]);
    }
    return max_offset + sizeof(int32_t);
}

static bool ggml_sycl_stage_get_rows_indices(ggml_backend_sycl_context &              ctx,
                                             const ggml_tensor *                      src1,
                                             const int32_t *                          src,
                                             ggml_sycl::mem_handle &                  out_handle,
                                             ggml_sycl::terminal_retention_ticket & out_publish_ticket,
                                             const int32_t *&                         out_device_ptr) {
    out_handle         = {};
    out_publish_ticket = {};
    out_device_ptr     = src;
    const size_t bytes = ggml_sycl_get_rows_index_span_bytes(src1);
    if (!src || bytes == 0 || !ctx.stream()) {
        return false;
    }

    const sycl::usm::alloc src_alloc = ggml_sycl_get_alloc_type(const_cast<int32_t *>(src));
    if (src_alloc == sycl::usm::alloc::device) {
        return true;
    }
    if ((src_alloc == sycl::usm::alloc::host || src_alloc == sycl::usm::alloc::shared) && bytes <= 4096) {
        return true;
    }

    if (ggml_sycl_graph_recording_active() && src1 && src1->name && src1->name[0] != '\0') {
        void * staged_ptr = nullptr;
        // llama.cpp-dyi3: keyed on tensor identity, not name -- see the
        // comment on graph_input_staging in common.hpp.
        if (ctx.graph_input_stage_lookup(src1, bytes, ctx.device, &out_handle, &staged_ptr) && staged_ptr) {
            out_publish_ticket = ggml_sycl::terminal_retention_ticket::prepare({}, { out_handle });
            out_device_ptr     = static_cast<const int32_t *>(staged_ptr);
            if (ggml_sycl_get_rows_trace_enabled()) {
                GGML_LOG_INFO("[GET_ROWS] using pre-staged graph input indices: tensor=%s bytes=%zu dst=%p\n",
                              src1->name, bytes, staged_ptr);
            }
            return true;
        }
        GGML_LOG_WARN("[GET_ROWS] graph recording needs pre-staged input indices for tensor=%s bytes=%zu\n", src1->name,
                      bytes);
        return false;
    }

    if (bytes <= 4096) {
        ggml_sycl_get_rows_tracef("small CPU index staging begin: tensor=%s bytes=%zu src_alloc=%d",
                                  src1 && src1->name ? src1->name : "?", bytes, (int) src_alloc);
        ggml_sycl::mem_handle host_handle;
        if (!ggml_sycl_get_rows_alloc_host_stage(bytes, *ctx.stream(), ctx.device, "get_rows_indices_small_host",
                                                 host_handle)) {
            GGML_LOG_WARN("[GET_ROWS] small host index staging allocation failed (tensor=%s bytes=%zu)\n",
                          src1 && src1->name ? src1->name : "?", bytes);
            return false;
        }
        auto host_resolved = host_handle.resolve(ctx.device);
        if (!host_resolved || !host_resolved.ptr || host_resolved.on_device) {
            GGML_LOG_WARN("[GET_ROWS] small host index staging resolve failed (tensor=%s bytes=%zu)\n",
                          src1 && src1->name ? src1->name : "?", bytes);
            return false;
        }
        std::memcpy(host_resolved.ptr, src, bytes);
        out_publish_ticket = ggml_sycl::terminal_retention_ticket::prepare({}, { host_handle });
        out_device_ptr     = static_cast<const int32_t *>(host_resolved.ptr);
        out_handle         = std::move(host_handle);
        if (ggml_sycl_get_rows_trace_enabled()) {
            GGML_LOG_INFO("[GET_ROWS] staged small CPU indices to host USM: tensor=%s bytes=%zu src_alloc=%d dst=%p\n",
                          src1 && src1->name ? src1->name : "?", bytes, (int) src_alloc, host_resolved.ptr);
        }
        return true;
    }

    ggml_sycl::alloc_request req{};
    req.queue                               = ctx.stream();
    req.device                              = ctx.device;
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::CONTROL;
    req.intent.category                     = ggml_sycl::runtime_category::CONTROL;
    req.intent.cohort_id                    = "get_rows_indices";
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::SCRATCH;

    ggml_sycl::mem_handle handle = ggml_sycl::unified_allocate(req);
    if (!handle.valid()) {
        GGML_LOG_WARN("[GET_ROWS] device index staging allocation failed (tensor=%s bytes=%zu)\n",
                      src1 && src1->name ? src1->name : "?", bytes);
        return false;
    }

    auto r = handle.resolve(ctx.device);
    if (!r || !r.ptr || !r.on_device) {
        GGML_LOG_WARN("[GET_ROWS] device index staging resolve failed (tensor=%s bytes=%zu)\n",
                      src1 && src1->name ? src1->name : "?", bytes);
        return false;
    }

    ggml_sycl::alloc_request host_req{};
    host_req.queue                               = ctx.stream();
    host_req.device                              = ctx.device;
    host_req.size                                = bytes;
    host_req.intent.role                         = ggml_sycl::alloc_role::CONTROL;
    host_req.intent.category                     = ggml_sycl::runtime_category::CONTROL;
    host_req.intent.cohort_id                    = "get_rows_indices_host";
    host_req.intent.constraints.must_host_pinned = true;
    ggml_sycl::mem_handle host_stage_handle = ggml_sycl::unified_allocate(host_req);
    auto                  host_stage        = host_stage_handle.resolve(ctx.device);
    if (!host_stage.ptr || host_stage.on_device) {
        GGML_LOG_WARN("[GET_ROWS] host index staging allocation failed (tensor=%s bytes=%zu)\n",
                      src1 && src1->name ? src1->name : "?", bytes);
        return false;
    }
    std::memcpy(host_stage.ptr, src, bytes);

    sycl::event copy_event = ggml_sycl::mem_copy_async(handle, host_stage_handle, bytes, *ctx.stream());
    copy_event.wait_and_throw();

    out_publish_ticket = ggml_sycl::terminal_retention_ticket::prepare({}, { handle });
    out_device_ptr     = static_cast<const int32_t *>(r.ptr);
    out_handle         = std::move(handle);
    if (ggml_sycl_get_rows_trace_enabled()) {
        GGML_LOG_INFO(
            "[GET_ROWS] staged host indices to device: tensor=%s bytes=%zu src_alloc=%d dst=%p "
            "ne=[%lld,%lld,%lld,%lld] "
            "nb=[%zu,%zu,%zu,%zu]\n",
            src1 && src1->name ? src1->name : "?", bytes, (int) src_alloc, r.ptr, src1 ? (long long) src1->ne[0] : -1,
            src1 ? (long long) src1->ne[1] : -1, src1 ? (long long) src1->ne[2] : -1,
            src1 ? (long long) src1->ne[3] : -1, src1 ? static_cast<size_t>(src1->nb[0]) : 0,
            src1 ? static_cast<size_t>(src1->nb[1]) : 0, src1 ? static_cast<size_t>(src1->nb[2]) : 0,
            src1 ? static_cast<size_t>(src1->nb[3]) : 0);
    }
    return true;
}

static void ggml_sycl_trace_q8_0_aos_get_rows_access(ggml_backend_sycl_context & ctx,
                                                     const ggml_tensor *         src0,
                                                     const ggml_tensor *         src1,
                                                     const ggml_tensor *         dst,
                                                     const void *                src0_d,
                                                     const int32_t *             src1_i32,
                                                     float *                     dst_d) {
    if (!ggml_sycl_get_rows_trace_access_enabled() || !ctx.stream() || !src0 || !src1 || !dst || !src0_d || !src1_i32 ||
        !dst_d || src0->type != GGML_TYPE_Q8_0) {
        return;
    }
    if (!src0->name || std::strstr(src0->name, "token_embd.weight") == nullptr || src1->ne[0] <= 0) {
        return;
    }

    static int trace_left = 4;
    if (trace_left-- <= 0) {
        return;
    }

    auto copy_to_host = [&](void * host_dst, const void * src, size_t bytes) {
        const ggml_sycl::memory_location loc           = ggml_sycl::query_location(src, ctx.device);
        const bool                       src_on_device = loc.on_device();
        const int                        src_device    = src_on_device && loc.device >= 0 ?
                                                             loc.device :
                                                             (src_on_device ? ctx.device : ggml_sycl::mem_handle::HOST_DEVICE);
        ggml_sycl::mem_handle            dst_handle =
            ggml_sycl::mem_handle::from_direct(host_dst, GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, bytes);
        ggml_sycl::mem_handle src_handle =
            ggml_sycl::mem_handle::from_direct(const_cast<void *>(src), GGML_LAYOUT_AOS, src_on_device, src_device, bytes);
        ggml_sycl::mem_copy(dst_handle, src_handle, bytes, *ctx.stream());
    };

    int32_t staged_id = -1;
    try {
        copy_to_host(&staged_id, src1_i32, sizeof(staged_id));
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("[GET_ROWS-DIAG] staged index D2H failed tensor=%s ptr=%p: %s\n",
                       src0->name ? src0->name : "unknown", (const void *) src1_i32, e.what());
        throw;
    }

    if (staged_id < 0 || staged_id >= src0->ne[1]) {
        GGML_LOG_WARN("[GET_ROWS-DIAG] staged index out of range tensor=%s id=%d rows=%lld\n",
                      src0->name ? src0->name : "unknown", staged_id, (long long) src0->ne[1]);
        return;
    }

    const size_t row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    const char * row_ptr   = static_cast<const char *>(src0_d) + static_cast<size_t>(staged_id) * src0->nb[1];
    block_q8_0   first_block{};
    try {
        copy_to_host(&first_block, row_ptr, sizeof(first_block));
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR(
            "[GET_ROWS-DIAG] source row D2H failed tensor=%s id=%d row_ptr=%p nb01=%zu row_bytes=%zu src_alloc=%d: "
            "%s\n",
            src0->name ? src0->name : "unknown", staged_id, (const void *) row_ptr, (size_t) src0->nb[1], row_bytes,
            (int) ggml_sycl_get_alloc_type(const_cast<void *>(src0_d)), e.what());
        throw;
    }

    const size_t dst_probe = std::min<size_t>(ggml_nbytes(dst), 64);
    try {
        const ggml_sycl::memory_location dst_loc       = ggml_sycl::query_location(dst_d, ctx.device);
        const bool                       dst_on_device = dst_loc.on_device();
        const int                        dst_device    = dst_on_device && dst_loc.device >= 0 ?
                                                             dst_loc.device :
                                                             (dst_on_device ? ctx.device : ggml_sycl::mem_handle::HOST_DEVICE);
        ggml_sycl::mem_handle            dst_handle =
            ggml_sycl::mem_handle::from_direct(dst_d, GGML_LAYOUT_AOS, dst_on_device, dst_device, dst_probe);
        ggml_sycl::mem_fill(dst_handle, 0, dst_probe, *ctx.stream());
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("[GET_ROWS-DIAG] dst memset failed tensor=%s dst=%p bytes=%zu dst_alloc=%d: %s\n",
                       src0->name ? src0->name : "unknown", (void *) dst_d, dst_probe,
                       (int) ggml_sycl_get_alloc_type(dst_d), e.what());
        throw;
    }

    try {
        ggml_sycl_submit_marker<class ggml_sycl_get_rows_diag_marker_kernel>(*ctx.stream()).wait_and_throw();
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("[GET_ROWS-DIAG] marker kernel failed tensor=%s dst=%p src=%p: %s\n",
                       src0->name ? src0->name : "unknown", (void *) dst_d, src0_d, e.what());
        throw;
    }

    GGML_LOG_INFO(
        "[GET_ROWS-DIAG] q8_0_aos tensor=%s id=%d src=%p row=%p nb01=%zu row_bytes=%zu dst=%p d=%.6f qs0=%d "
        "marker=ok\n",
        src0->name ? src0->name : "unknown", staged_id, src0_d, (const void *) row_ptr, (size_t) src0->nb[1], row_bytes,
        (void *) dst_d, (float) first_block.d, (int) first_block.qs[0]);
}

// One part of a row's bytes. A segment of run_count > 1 is the Q8_0 SOA scale plane: bytes_per_row is the row's
// scales in all, and run kb (bytes_per_row / run_count bytes) of every row lies at element kb * plane_rows + row,
// so the scales of one row are run_count runs apart (q8-scale-plane.hpp).
struct get_rows_stream_segment {
    size_t src_base      = 0;
    size_t bytes_per_row = 0;
    size_t run_count     = 1;
};

struct get_rows_stream_ctx {
    ggml_backend_sycl_context * backend_ctx     = nullptr;
    const ggml_tensor *         src0            = nullptr;
    ggml_tensor *               dst             = nullptr;
    const int32_t *             row_indices     = nullptr;
    size_t                      row_count       = 0;
    int64_t                     row_base        = 0;
    int64_t                     plane_rows      = 0;  // rows of one matrix of the source buffer (scale-plane runs)
    layout_mode                 layout          = GGML_LAYOUT_AOS;
    const uint8_t *             src_base        = nullptr;
    size_t                      row_total_bytes = 0;
    int                         segment_count   = 0;
    get_rows_stream_segment     segments[4]     = {};
    int                         device_id       = -1;
    const int32_t *             seq_device      = nullptr;
    size_t                      seq_count       = 0;
    float *                     dst_base        = nullptr;
    int64_t                     dst_row_stride  = 0;
};

static bool get_rows_parse_env_mb_value(const char * name, size_t & out_mb) {
    const char * env = std::getenv(name);
    if (!env || env[0] == '\0') {
        return false;
    }
    char * end = nullptr;
    long   mb  = std::strtol(env, &end, 10);
    if (end == env || mb < 0) {
        GGML_LOG_WARN("[GET_ROWS] Invalid %s='%s'\n", name, env);
        return false;
    }
    out_mb = static_cast<size_t>(mb);
    return true;
}

static bool get_rows_parse_env_count_value(const char * name, size_t & out_count) {
    const char * env = std::getenv(name);
    if (!env || env[0] == '\0') {
        return false;
    }
    char * end   = nullptr;
    long   count = std::strtol(env, &end, 10);
    if (end == env || count < 0) {
        GGML_LOG_WARN("[GET_ROWS] Invalid %s='%s'\n", name, env);
        return false;
    }
    out_count = static_cast<size_t>(count);
    return true;
}

static bool get_rows_is_device_oom(const sycl::exception & e) {
    const char * msg = e.what();
    if (!msg) {
        return false;
    }
    return std::strstr(msg, "OUT_OF_DEVICE_MEMORY") != nullptr || std::strstr(msg, "OUT_OF_RESOURCES") != nullptr;
}

static size_t get_rows_min_slice_bytes(size_t row_bytes) {
    size_t min_mb = 0;
    if (!get_rows_parse_env_mb_value("GGML_SYCL_GET_ROWS_MIN_SLICE_MB", min_mb)) {
        min_mb = 4;
    }
    size_t bytes = min_mb * 1024ULL * 1024ULL;
    if (row_bytes > 0) {
        size_t rows = bytes / row_bytes;
        if (rows < 1) {
            rows = 1;
        }
        bytes = rows * row_bytes;
    }
    return bytes;
}

static void get_rows_resolve_dma_params(size_t row_bytes, size_t & slice_bytes, size_t & buffer_count) {
    size_t slice_mb        = 1024;
    size_t buffers         = 2;
    size_t env_val         = 0;
    bool   slice_env_set   = false;
    bool   buffers_env_set = false;

    slice_env_set = get_rows_parse_env_mb_value("GGML_SYCL_DMA_SLICE_MB", env_val);
    if (slice_env_set) {
        slice_mb = env_val;
    }
    buffers_env_set = get_rows_parse_env_count_value("GGML_SYCL_DMA_BUFFERS", env_val) ||
                      get_rows_parse_env_count_value("GGML_SYCL_DMA_SLICES", env_val);
    if (buffers_env_set) {
        buffers = env_val;
    }
    if (!slice_env_set && !buffers_env_set && ggml_backend_sycl_weights_evictable()) {
        // Use smaller defaults for evictable weights to reduce staging OOM risk.
        slice_mb = std::min<size_t>(slice_mb, 32);
        buffers  = std::min<size_t>(buffers, 1);
    }

    if (slice_bytes == 0) {
        slice_bytes = slice_mb * 1024ULL * 1024ULL;
    }
    if (buffer_count == 0) {
        buffer_count = buffers;
    }
    if (row_bytes > 0) {
        size_t rows_per_slice = slice_bytes / row_bytes;
        if (rows_per_slice < 1) {
            rows_per_slice = 1;
        }
        slice_bytes = rows_per_slice * row_bytes;
    }
}

static size_t get_rows_q6_k_coalesced_row_quants_bytes(int blocks_per_row) {
    size_t row_quants_bytes = 0;
    int    remaining        = blocks_per_row;
    while (remaining > 0) {
        int ts = 1;
        while (ts * 2 <= remaining && ts < 32) {
            ts *= 2;
        }
        row_quants_bytes += static_cast<size_t>(ts) * (128 + 64 + 16);
        remaining -= ts;
    }
    return row_quants_bytes;
}

static bool get_rows_build_stream_segments(const ggml_tensor *   src0,
                                           layout_mode           layout,
                                           int64_t               ncols,
                                           int64_t               total_rows,
                                           int64_t               matrix_rows,
                                           get_rows_stream_ctx & ctx) {
    ctx.segment_count   = 0;
    ctx.row_total_bytes = 0;
    ctx.plane_rows      = matrix_rows;

    const auto add_segment = [&](size_t bytes_per_row, size_t run_count = 1) {
        GGML_ASSERT(ctx.segment_count < 4);
        ctx.segments[ctx.segment_count].src_base      = 0;
        ctx.segments[ctx.segment_count].bytes_per_row = bytes_per_row;
        ctx.segments[ctx.segment_count].run_count     = run_count;
        ctx.segment_count++;
        ctx.row_total_bytes += bytes_per_row;
    };

    if (layout == GGML_LAYOUT_AOS) {
        const size_t row_bytes = ggml_row_size(src0->type, ncols);
        add_segment(row_bytes);
        return true;
    }

    const size_t blocks_per_row = static_cast<size_t>(ncols) / ggml_blck_size(src0->type);
    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            {
                const size_t q_bytes = static_cast<size_t>(ncols) / 2;
                const size_t d_bytes = blocks_per_row * sizeof(ggml_half);
                add_segment(q_bytes);
                add_segment(d_bytes);
            }
            break;
        case GGML_TYPE_Q8_0:
            {
                const size_t q_bytes = static_cast<size_t>(ncols);
                const size_t d_bytes = blocks_per_row * sizeof(ggml_half);
                add_segment(q_bytes);
                // SOA: the scale plane is blocks_per_row runs; COALESCED keeps a row-major plane.
                add_segment(d_bytes, layout == GGML_LAYOUT_SOA ? blocks_per_row : 1);
            }
            break;
        case GGML_TYPE_Q6_K:
            {
                if (layout == GGML_LAYOUT_COALESCED) {
                    const size_t q_bytes = get_rows_q6_k_coalesced_row_quants_bytes(static_cast<int>(blocks_per_row));
                    const size_t d_bytes = blocks_per_row * sizeof(ggml_half);
                    add_segment(q_bytes);
                    add_segment(d_bytes);
                } else {
                    const size_t ql_bytes     = blocks_per_row * (QK_K / 2);
                    const size_t qh_bytes     = blocks_per_row * (QK_K / 4);
                    const size_t scales_bytes = blocks_per_row * (QK_K / 16);
                    const size_t d_bytes      = blocks_per_row * sizeof(ggml_half);
                    add_segment(ql_bytes);
                    add_segment(qh_bytes);
                    add_segment(scales_bytes);
                    add_segment(d_bytes);
                }
            }
            break;
        default:
            GGML_ABORT("GET_ROWS streaming: unsupported layout/type");
    }

    // Fix src_base offsets for non-AoS segments.
    size_t src_base = 0;
    for (int i = 0; i < ctx.segment_count; ++i) {
        ctx.segments[i].src_base = src_base;
        src_base += static_cast<size_t>(total_rows) * ctx.segments[i].bytes_per_row;
    }
    return true;
}

// A launch's global range must fit in int (SYCL ids are int by default), so a launcher splits it along ne10 into
// launches of at most this many rows (upstream 6dfe9daa38). A position-bias table gathers ne10 = n_ctx * n_batch
// rows, which passes INT_MAX work-items at a 16k context. A launch that fits is one launch, as before.
static int64_t get_rows_rows_per_launch(int64_t ne1112, int64_t block_num_x, int64_t block_size) {
    const int64_t per_row = ne1112 * block_num_x * block_size;
    GGML_ASSERT(per_row <= std::numeric_limits<int>::max());
    return std::numeric_limits<int>::max() / per_row;
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void k_get_rows(const void *                            src0,
                       const int32_t *                         src1,
                       dst_t *                                 dst,
                       int64_t                                 ne00, /*int64_t ne01, int64_t ne02, int64_t ne03,*/
                       /*int64_t ne10, int64_t ne11,*/ int64_t ne12, /*int64_t ne13,*/
                       /*size_t s0,*/ size_t                   s1,
                       size_t                                  s2,
                       size_t                                  s3,
                       /*size_t nb00,*/ size_t                 nb01,
                       size_t                                  nb02,
                       size_t                                  nb03,
                       size_t                                  s10,
                       size_t                                  s11,
                       size_t                                  s12,
                       int64_t                                 i10_0,
                       const sycl::nd_item<3> &                item_ct1 /*, size_t s13*/) {
    const int     i00 = (item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2)) * 2;
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];

    dst_t *      dst_row  = dst + i10 * s1 + i11 * s2 + i12 * s3;
    const void * src0_row = (const char *) src0 + i01 * nb01 + i11 * nb02 + i12 * nb03;

    const int ib       = i00 / qk;         // block index
    const int iqs      = (i00 % qk) / qr;  // quant index
    const int iybs     = i00 - i00 % qk;   // dst block start index
    const int y_offset = qr == 1 ? 1 : qk / 2;

    // dequantize
    dfloat2 v;
    dequantize_kernel(src0_row, ib, iqs, v);

    dst_row[iybs + iqs + 0]        = v.x();
    dst_row[iybs + iqs + y_offset] = v.y();
}

// SoA (Structure of Arrays) version of k_get_rows for reordered quantized tensors
// In SoA layout: all qs bytes come first, then all d (scale) bytes
// This requires computing separate pointers for qs and d data
// Q4_0 keeps its scales in block order. kbn_plane marks the Q8_0 scale plane, stored [blocks_per_row][plane_rows]
// per matrix (q8-scale-plane.hpp); plane_rows is the row count of one matrix of the buffer and is unused otherwise.
template <int qk, int qr, bool kbn_plane, dequantize_kernel_t_reorder dequantize_kernel_reorder, typename dst_t>
static void k_get_rows_reorder(const void *             src0,
                               const int32_t *          src1,
                               dst_t *                  dst,
                               int64_t                  ne00,
                               int64_t                  ne01,
                               int64_t                  ne12,
                               size_t                   s1,
                               size_t                   s2,
                               size_t                   s3,
                               size_t                   nb01,
                               size_t                   nb02,
                               size_t                   nb03,
                               size_t                   s10,
                               size_t                   s11,
                               size_t                   s12,
                               int64_t                  row_offset,
                               int64_t                  d_offset,
                               int64_t                  plane_rows,
                               int64_t                  i10_0,
                               const sycl::nd_item<3> & item_ct1) {
    const int     i00 = (item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2)) * 2;
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]) + row_offset;

    dst_t * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    // For SoA layout, compute block index within the full tensor
    const int64_t blocks_per_row = ne00 / qk;
    const int     ib_local       = i00 / qk;                         // block index within row
    const int64_t ib_global      = i01 * blocks_per_row + ib_local;  // global block index

    const int iqs      = (i00 % qk) / qr;                            // quant index within block
    const int iybs     = i00 - i00 % qk;                             // dst block start index
    const int y_offset = qr == 1 ? 1 : qk / 2;

    // In SoA layout:
    // - qs data is contiguous from start: offset = row * bytes_per_row + block_offset + elem_offset
    // - d data starts at d_offset: block order (Q4_0), offset = d_offset + global_block_index * sizeof(half); the
    //   Q8_0 plane of a matrix is [blocks_per_row][plane_rows], and i01 counts the rows of every matrix in order
    // Byte sizes depend on quantization type:
    //   Q4_0 (qr=2): 4 bits/elem → ne00/2 bytes/row, qk/2 bytes/block
    //   Q8_0 (qr=1): 8 bits/elem → ne00 bytes/row, qk bytes/block
    const size_t bytes_per_row   = ne00 / qr;
    const size_t bytes_per_block = qk / qr;
    const void * d_ptr           = (const char *) src0 + d_offset;
    const void * qs_ptr          = (const char *) src0 + i01 * bytes_per_row + ib_local * bytes_per_block + iqs;

    // dequantize using SoA kernel
    int64_t d_index = ib_global;
    if constexpr (kbn_plane) {
        d_index = ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(i01, ib_local, plane_rows, blocks_per_row);
    }
    dfloat2 v;
    dequantize_kernel_reorder(d_ptr, d_index, qs_ptr, 0, v);

    dst_row[iybs + iqs + 0]        = v.x();
    dst_row[iybs + iqs + y_offset] = v.y();
}

// Specialized Q6_K AoS kernel for GET_ROWS (standard block layout)
template <typename dst_t>
static void k_get_rows_q6_k_aos(const void *             src0,
                                const int32_t *          src1,
                                dst_t *                  dst,
                                int64_t                  ne00,
                                int64_t                  ne01,
                                int64_t                  ne12,
                                size_t                   s1,
                                size_t                   s2,
                                size_t                   s3,
                                size_t                   nb01,
                                size_t                   nb02,
                                size_t                   nb03,
                                size_t                   s10,
                                size_t                   s11,
                                size_t                   s12,
                                int64_t                  i10_0,
                                const sycl::nd_item<3> & item_ct1) {
    // Each thread processes 4 values (Q6_K block structure)
    // Thread layout: tid = ip * 32 + il, where ip in {0,1}, il in {0..31}
    const int     tid = item_ct1.get_local_id(2);
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    // Block index within row (each block has QK_K=256 elements)
    const int     block_in_row   = item_ct1.get_group(2);
    const int64_t blocks_per_row = ne00 / QK_K;

    if (block_in_row >= blocks_per_row) {
        return;
    }

    const int i01     = src1[i10 * s10 + i11 * s11 + i12 * s12];  // Row index
    dst_t *   dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    // Get pointer to the Q6_K block (AoS layout)
    const block_q6_K * x  = (const block_q6_K *) ((const char *) src0 + i01 * nb01 + i11 * nb02 + i12 * nb03);
    const block_q6_K * bx = x + block_in_row;

    // Thread decomposition: ip (0 or 1), il (0..31)
    const int ip = tid / 32;
    const int il = tid % 32;
    const int is = 8 * ip + il / 16;

    // Destination position for this thread's 4 values
    dst_t * y = dst_row + block_in_row * QK_K + 128 * ip + il;

    // Read data for this thread from AoS block
    const uint8_t * ql = bx->ql + 64 * ip + il;
    const uint8_t   qh = bx->qh[32 * ip + il];
    const int8_t *  sc = bx->scales + is;
    const float     d  = static_cast<float>(bx->d);

    // Dequantize 4 values
    y[0]  = d * sc[0] * ((int8_t) ((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    y[32] = d * sc[2] * ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    y[64] = d * sc[4] * ((int8_t) ((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
    y[96] = d * sc[6] * ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// Dispatch function for Q6_K AoS GET_ROWS
static void get_rows_q6_k_aos_sycl(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor *         src0,
                                   const ggml_tensor *         src1,
                                   ggml_tensor *               dst,
                                   const void *                src0_dd,
                                   const int32_t *             src1_dd,
                                   float *                     dst_dd,
                                   queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // Q6_K uses 64 threads (2 phases * 32 threads) per block
    const sycl::range<3> block_dims(1, 1, 64);
    // One work-group per Q6_K block in each row
    const int64_t        blocks_per_row = ne00 / QK_K;

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, blocks_per_row, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), blocks_per_row);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q6_k_aos<float>(src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02, nb03,
                                               s10, s11, s12, i10_0, item_ct1);
                });
        });
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// Q4_K AoS kernel for GET_ROWS (llama.cpp-qhfp). One work-item per output element along dim 0, decoded through
// ggml_sycl_get_rows_q4_k_elem (get-rows-kquant.hpp), the function tests/test-get-rows-q4-k.cpp checks against
// ggml's own dequantize_row_q4_K. Embedding tables are materialised AoS (the layout policy's EMBEDDING rule), so
// this is the only layout the kernel reads; the op refuses any other before launching.
template <typename dst_t>
static void k_get_rows_q4_k_aos(const void *             src0,
                                const int32_t *          src1,
                                dst_t *                  dst,
                                int64_t                  ne00,
                                int64_t                  ne12,
                                size_t                   s1,
                                size_t                   s2,
                                size_t                   s3,
                                size_t                   nb01,
                                size_t                   nb02,
                                size_t                   nb03,
                                size_t                   s10,
                                size_t                   s11,
                                size_t                   s12,
                                int64_t                  i10_0,
                                const sycl::nd_item<3> & item_ct1) {
    const int     i00 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];

    dst_t *            dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;
    const block_q4_K * row     = (const block_q4_K *) ((const char *) src0 + i01 * nb01 + i11 * nb02 + i12 * nb03);
    const block_q4_K & blk     = row[i00 / QK_K];

    const sycl::half2 dm = blk.dm;
    dst_row[i00] = ggml_sycl_get_rows_q4_k_elem(static_cast<float>(dm[0]), static_cast<float>(dm[1]), blk.scales,
                                                blk.qs, i00 % QK_K);
}

static void get_rows_q4_k_aos_sycl(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor *         src0,
                                   const ggml_tensor *         src1,
                                   ggml_tensor *               dst,
                                   const void *                src0_dd,
                                   const int32_t *             src1_dd,
                                   float *                     dst_dd,
                                   queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(ne00 % QK_K == 0);

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + SYCL_GET_ROWS_BLOCK_SIZE - 1) / SYCL_GET_ROWS_BLOCK_SIZE;

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q4_k_aos<float>(src0_dd, src1_dd, dst_dd, ne00, ne12, s1, s2, s3, nb01, nb02, nb03, s10,
                                               s11, s12, i10_0, item_ct1);
                });
        });
    }

    GGML_UNUSED(ctx);
}

// Specialized Q6_K SoA kernel for GET_ROWS
// Q6_K has 4 sections: [all ql (n*128)][all qh (n*64)][all scales (n*16)][all d (n*2)]
template <typename dst_t>
static void k_get_rows_q6_k_soa(const void *             src0,
                                const int32_t *          src1,
                                dst_t *                  dst,
                                int64_t                  ne00,
                                int64_t                  ne01,
                                int64_t                  ne12,
                                size_t                   s1,
                                size_t                   s2,
                                size_t                   s3,
                                size_t                   nb01,
                                size_t                   nb02,
                                size_t                   nb03,
                                size_t                   s10,
                                size_t                   s11,
                                size_t                   s12,
                                int64_t                  row_offset,
                                int64_t                  total_nrows,
                                int64_t                  i10_0,
                                const sycl::nd_item<3> & item_ct1) {
    // Each thread processes 4 values (Q6_K block structure)
    // Thread layout: tid = ip * 32 + il, where ip in {0,1}, il in {0..31}
    const int     tid = item_ct1.get_local_id(2);
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    // Block index within row (each block has QK_K=256 elements)
    const int     block_in_row   = item_ct1.get_group(2);
    const int64_t blocks_per_row = ne00 / QK_K;

    if (block_in_row >= blocks_per_row) {
        return;
    }

    const int64_t i01     = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]) + row_offset;  // Row index
    dst_t *       dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    // Global block index for SoA offset calculation
    const int64_t n_blocks  = total_nrows * blocks_per_row;  // Total blocks in tensor
    const int64_t ib_global = i01 * blocks_per_row + block_in_row;

    // Thread decomposition: ip (0 or 1), il (0..31)
    const int ip = tid / 32;
    const int il = tid % 32;
    const int is = 8 * ip + il / 16;

    // SoA layout offsets
    const uint8_t * base_ptr      = static_cast<const uint8_t *>(src0);
    const int64_t   ql_offset     = ib_global * (QK_K / 2);  // 128 bytes per block
    const int64_t   qh_offset     = (QK_K / 2) * n_blocks + (QK_K / 4) * ib_global;
    const int64_t   scales_offset = (QK_K / 2) * n_blocks + (QK_K / 4) * n_blocks + (QK_K / 16) * ib_global;
    const int64_t   d_offset      = ((QK_K / 2) + (QK_K / 4) + (QK_K / 16)) * n_blocks;

    const uint8_t *    ql_ptr     = base_ptr + ql_offset;
    const uint8_t *    qh_ptr     = base_ptr + qh_offset;
    const uint8_t *    scales_ptr = base_ptr + scales_offset;
    const sycl::half * d_ptr      = (const sycl::half *) (base_ptr + d_offset) + ib_global;

    // Destination position for this thread's 4 values
    dst_t * y = dst_row + block_in_row * QK_K + 128 * ip + il;

    // Read data for this thread
    const uint8_t * ql = ql_ptr + 64 * ip + il;
    const uint8_t   qh = *(qh_ptr + 32 * ip + il);
    const int8_t *  sc = reinterpret_cast<const int8_t *>(scales_ptr + is);
    const float     d  = *d_ptr;

    // Dequantize 4 values
    y[0]  = d * sc[0] * ((int8_t) ((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    y[32] = d * sc[2] * ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    y[64] = d * sc[4] * ((int8_t) ((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
    y[96] = d * sc[6] * ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// Dispatch function for Q6_K SoA GET_ROWS
static void get_rows_q6_k_soa_sycl(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor *         src0,
                                   const ggml_tensor *         src1,
                                   ggml_tensor *               dst,
                                   const void *                src0_dd,
                                   const int32_t *             src1_dd,
                                   float *                     dst_dd,
                                   int64_t                     row_offset,
                                   int64_t                     total_nrows,
                                   queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // Q6_K uses 64 threads (2 phases * 32 threads) per block
    const sycl::range<3> block_dims(1, 1, 64);
    // One work-group per Q6_K block in each row
    const int64_t        blocks_per_row = ne00 / QK_K;

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    sycl::event   evt;
    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, blocks_per_row, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), blocks_per_row);
        evt = ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q6_k_soa<float>(src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02, nb03,
                                               s10, s11, s12, row_offset, total_nrows, i10_0, item_ct1);
                });
        });
    }
    if (ggml_sycl_wait_after_get_rows_q6_k_soa()) {
        evt.wait_and_throw();
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// Q6_K Coalesced layout kernel for GET_ROWS
// Coalesced layout: variable tile decomposition with word-major ordering
//   - Variable power-of-2 tiles (max 32 blocks), e.g., 56 blocks = 32 + 16 + 8
//   - Within each tile: word-major ordering for memory coalescing
//   - D values follow all quant tiles contiguously
template <typename dst_t>
static void k_get_rows_q6_k_coalesced(const void *             src0,
                                      const int32_t *          src1,
                                      dst_t *                  dst,
                                      int64_t                  ne00,
                                      int64_t                  ne01,
                                      int64_t                  ne12,
                                      size_t                   s1,
                                      size_t                   s2,
                                      size_t                   s3,
                                      size_t                   nb01,
                                      size_t                   nb02,
                                      size_t                   nb03,
                                      size_t                   s10,
                                      size_t                   s11,
                                      size_t                   s12,
                                      int64_t                  row_offset,
                                      int64_t                  d_offset,
                                      int64_t                  row_quants_bytes,
                                      int64_t                  i10_0,
                                      const sycl::nd_item<3> & item_ct1) {
    // Thread layout: same as Q6_K SoA (64 threads: 2 phases x 32 threads)
    const int tid = item_ct1.get_local_id(2);
    const int ip  = tid / 32;
    const int il  = tid % 32;
    const int is  = 8 * ip + il / 16;

    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    // Block index within row (each block has QK_K=256 elements)
    const int     block_in_row   = item_ct1.get_group(2);
    const int64_t blocks_per_row = ne00 / QK_K;

    if (block_in_row >= blocks_per_row) {
        return;
    }

    const int64_t i01     = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]) + row_offset;  // Row index
    dst_t *       dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    // Global block index
    const int64_t ib_global = i01 * blocks_per_row + block_in_row;

    // === Variable tile decomposition (matches CPU reorder) ===
    // Find which tile contains this block and where within the tile
    int tile_size        = 0;
    int tile_byte_offset = 0;
    int block_in_tile    = 0;
    {
        int remaining = blocks_per_row;
        int block_idx = 0;
        while (remaining > 0) {
            // Find largest power-of-2 tile size <= remaining, max 32
            int ts = 1;
            while (ts * 2 <= remaining && ts < 32) {
                ts *= 2;
            }
            // Check if block_in_row is in this tile
            if (block_in_row < block_idx + ts) {
                tile_size     = ts;
                block_in_tile = block_in_row - block_idx;
                break;
            }
            // Advance to next tile
            tile_byte_offset += ts * (128 + 64 + 16);  // ql + qh + scales per block
            block_idx += ts;
            remaining -= ts;
        }
    }

    // Word plane stride for this tile
    const int word_plane_stride = tile_size * 4;

    // Base pointer
    const uint8_t *    base_ptr = static_cast<const uint8_t *>(src0);
    const sycl::half * d_ptr    = (const sycl::half *) (base_ptr + d_offset) + ib_global;

    // Destination position
    dst_t * y = dst_row + block_in_row * QK_K + 128 * ip + il;

    // Tile base for this row
    const int64_t row_base  = i01 * row_quants_bytes;
    const int64_t tile_base = row_base + tile_byte_offset;

    // Component offsets within this tile
    const int64_t ql_tile_base = tile_base;
    const int64_t qh_tile_base = tile_base + tile_size * 128;         // After ql
    const int64_t sc_tile_base = tile_base + tile_size * (128 + 64);  // After ql + qh

    // === Read two ql bytes ===
    const int     ql_pos0    = 64 * ip + il;
    const int     ql_pos1    = ql_pos0 + 32;
    const int     ql_word0   = ql_pos0 / 4;
    const int     ql_byte0   = ql_pos0 % 4;
    const int     ql_word1   = ql_pos1 / 4;
    const int     ql_byte1   = ql_pos1 % 4;
    const int64_t ql_offset0 = ql_tile_base + ql_word0 * word_plane_stride + block_in_tile * 4 + ql_byte0;
    const int64_t ql_offset1 = ql_tile_base + ql_word1 * word_plane_stride + block_in_tile * 4 + ql_byte1;
    const uint8_t ql0        = base_ptr[ql_offset0];
    const uint8_t ql1        = base_ptr[ql_offset1];

    // === Read qh byte ===
    const int     qh_pos    = 32 * ip + il;
    const int     qh_word   = qh_pos / 4;
    const int     qh_byte   = qh_pos % 4;
    const int64_t qh_offset = qh_tile_base + qh_word * word_plane_stride + block_in_tile * 4 + qh_byte;
    const uint8_t qh        = base_ptr[qh_offset];

    // === Read scales ===
    const int     sc_idx0    = is + 0;
    const int     sc_idx2    = is + 2;
    const int     sc_idx4    = is + 4;
    const int     sc_idx6    = is + 6;
    const int     sc_word0   = sc_idx0 / 4;
    const int     sc_byte0   = sc_idx0 % 4;
    const int     sc_word2   = sc_idx2 / 4;
    const int     sc_byte2   = sc_idx2 % 4;
    const int     sc_word4   = sc_idx4 / 4;
    const int     sc_byte4   = sc_idx4 % 4;
    const int     sc_word6   = sc_idx6 / 4;
    const int     sc_byte6   = sc_idx6 % 4;
    const int64_t sc_offset0 = sc_tile_base + sc_word0 * word_plane_stride + block_in_tile * 4 + sc_byte0;
    const int64_t sc_offset2 = sc_tile_base + sc_word2 * word_plane_stride + block_in_tile * 4 + sc_byte2;
    const int64_t sc_offset4 = sc_tile_base + sc_word4 * word_plane_stride + block_in_tile * 4 + sc_byte4;
    const int64_t sc_offset6 = sc_tile_base + sc_word6 * word_plane_stride + block_in_tile * 4 + sc_byte6;
    const int8_t  sc0        = static_cast<int8_t>(base_ptr[sc_offset0]);
    const int8_t  sc2        = static_cast<int8_t>(base_ptr[sc_offset2]);
    const int8_t  sc4        = static_cast<int8_t>(base_ptr[sc_offset4]);
    const int8_t  sc6        = static_cast<int8_t>(base_ptr[sc_offset6]);
    const float   d          = *d_ptr;

    // Dequantize (same logic as SoA)
    y[0]  = d * sc0 * ((int8_t) ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    y[32] = d * sc2 * ((int8_t) ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    y[64] = d * sc4 * ((int8_t) ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
    y[96] = d * sc6 * ((int8_t) ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// Dispatch function for Q6_K Coalesced GET_ROWS (legacy - uses inline tile computation)
static void get_rows_q6_k_coalesced_sycl(ggml_backend_sycl_context & ctx,
                                         const ggml_tensor *         src0,
                                         const ggml_tensor *         src1,
                                         ggml_tensor *               dst,
                                         const void *                src0_dd,
                                         const int32_t *             src1_dd,
                                         float *                     dst_dd,
                                         int64_t                     row_offset,
                                         int64_t                     d_offset,
                                         int64_t                     row_quants_bytes,
                                         queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // Q6_K uses 64 threads (2 phases x 32 threads) per block
    const sycl::range<3> block_dims(1, 1, 64);
    const int64_t        blocks_per_row = ne00 / QK_K;

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, blocks_per_row, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), blocks_per_row);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q6_k_coalesced<float>(src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02,
                                                     nb03, s10, s11, s12, row_offset, d_offset, row_quants_bytes, i10_0,
                                                     item_ct1);
                });
        });
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// =============================================================================
// Q6_K VARIABLE TILE GET_ROWS KERNEL
// Handles arbitrary block counts using power-of-2 tile decomposition
// Each work-group processes one Q6_K block, computing its tile membership
// Matches the layout used by mul_mat_vec_q6_k_variable_tile
// =============================================================================
template <typename dst_t>
static void k_get_rows_q6_k_coalesced_variable(const void * __restrict__ x,
                                               const int32_t * __restrict__ indices,
                                               dst_t * __restrict__ dst,
                                               const int64_t            blocks_per_row,
                                               const int64_t            row_quants_bytes,
                                               const int64_t            total_nrows,
                                               const int64_t            row_offset,
                                               const sycl::nd_item<3> & item) {
    // Thread layout: 64 threads (2 phases x 32 threads) per Q6_K block
    const int tid = item.get_local_id(2);
    const int ip  = tid / 32;                // Phase: 0 or 1
    const int il  = tid % 32;                // Lane within phase
    const int is  = 8 * ip + il / 16;        // Scale index base

    const int row_idx  = item.get_group(2);  // Which row (from indices)
    const int block_id = item.get_group(1);  // Which block in the row

    const int64_t src_row = static_cast<int64_t>(indices[row_idx]) + row_offset;

    // === Variable tile decomposition ===
    // Find which tile this block belongs to
    int tile_size        = 0;
    int tile_byte_offset = 0;
    int block_in_tile    = 0;
    {
        int remaining = blocks_per_row;
        int block_idx = 0;
        while (remaining > 0) {
            // Find largest power-of-2 tile size <= remaining, max 32
            int ts = 1;
            while (ts * 2 <= remaining && ts < 32) {
                ts *= 2;
            }
            // Check if block_id is in this tile
            if (block_id < block_idx + ts) {
                tile_size     = ts;
                block_in_tile = block_id - block_idx;
                break;
            }
            // Advance to next tile
            tile_byte_offset += ts * (128 + 64 + 16);  // ql + qh + scales per tile
            block_idx += ts;
            remaining -= ts;
        }
    }

    // Word plane stride for this tile
    const int word_plane_stride = tile_size * 4;

    // Base pointers
    const uint8_t * x_base = (const uint8_t *) x;

    // D values at end of tensor (after all rows' quant data)
    const ggml_half * x_d = (const ggml_half *) (x_base + total_nrows * row_quants_bytes);
    const float       d   = x_d[src_row * blocks_per_row + block_id];

    // Tile base for this row
    const int64_t row_base  = src_row * row_quants_bytes;
    const int64_t tile_base = row_base + tile_byte_offset;

    // Component offsets within this tile
    const uint8_t * tile_ql = x_base + tile_base;
    const uint8_t * tile_qh = tile_ql + tile_size * 128;                    // After ql
    const int8_t *  tile_sc = (const int8_t *) (tile_qh + tile_size * 64);  // After ql + qh

    // === Read two ql bytes ===
    const int     ql_pos0    = 64 * ip + il;
    const int     ql_pos1    = ql_pos0 + 32;
    const int     ql_word0   = ql_pos0 / 4;
    const int     ql_byte0   = ql_pos0 % 4;
    const int     ql_word1   = ql_pos1 / 4;
    const int     ql_byte1   = ql_pos1 % 4;
    const int64_t ql_offset0 = ql_word0 * word_plane_stride + block_in_tile * 4 + ql_byte0;
    const int64_t ql_offset1 = ql_word1 * word_plane_stride + block_in_tile * 4 + ql_byte1;
    const uint8_t ql0        = tile_ql[ql_offset0];
    const uint8_t ql1        = tile_ql[ql_offset1];

    // === Read qh byte ===
    const int     qh_pos    = 32 * ip + il;
    const int     qh_word   = qh_pos / 4;
    const int     qh_byte   = qh_pos % 4;
    const int64_t qh_offset = qh_word * word_plane_stride + block_in_tile * 4 + qh_byte;
    const uint8_t qh        = tile_qh[qh_offset];

    // === Read scales (word-major access) ===
    const int     sc_idx0    = is + 0;
    const int     sc_idx2    = is + 2;
    const int     sc_idx4    = is + 4;
    const int     sc_idx6    = is + 6;
    const int     sc_word0   = sc_idx0 / 4;
    const int     sc_byte0   = sc_idx0 % 4;
    const int     sc_word2   = sc_idx2 / 4;
    const int     sc_byte2   = sc_idx2 % 4;
    const int     sc_word4   = sc_idx4 / 4;
    const int     sc_byte4   = sc_idx4 % 4;
    const int     sc_word6   = sc_idx6 / 4;
    const int     sc_byte6   = sc_idx6 % 4;
    const int64_t sc_offset0 = sc_word0 * word_plane_stride + block_in_tile * 4 + sc_byte0;
    const int64_t sc_offset2 = sc_word2 * word_plane_stride + block_in_tile * 4 + sc_byte2;
    const int64_t sc_offset4 = sc_word4 * word_plane_stride + block_in_tile * 4 + sc_byte4;
    const int64_t sc_offset6 = sc_word6 * word_plane_stride + block_in_tile * 4 + sc_byte6;
    const int8_t  sc0        = tile_sc[sc_offset0];
    const int8_t  sc2        = tile_sc[sc_offset2];
    const int8_t  sc4        = tile_sc[sc_offset4];
    const int8_t  sc6        = tile_sc[sc_offset6];

    // Destination position for this thread's 4 values
    dst_t * out = dst + row_idx * blocks_per_row * QK_K + block_id * QK_K + 128 * ip + il;

    // Dequantize 4 values (same logic as SoA/AoS kernels)
    out[0]  = d * sc0 * ((int8_t) ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    out[32] = d * sc2 * ((int8_t) ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    out[64] = d * sc4 * ((int8_t) ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
    out[96] = d * sc6 * ((int8_t) ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// Dispatch function for Q6_K Variable Tile GET_ROWS
// Uses power-of-2 tile decomposition matching MMVQ variable tile kernel
template <typename dst_t>
static void get_rows_q6_k_coalesced_variable_sycl(ggml_backend_sycl_context & ctx,
                                                  const ggml_tensor *         src0,
                                                  const ggml_tensor *         src1,
                                                  ggml_tensor *               dst,
                                                  const void *                src0_dd,
                                                  const int32_t *             src1_dd,
                                                  dst_t *                     dst_dd,
                                                  int64_t                     row_offset,
                                                  int64_t                     total_nrows,
                                                  dpct::queue_ptr             stream) {
    const int64_t blocks_per_row = src0->ne[0] / QK_K;
    const int64_t nrows          = src1->ne[0];

    // Compute variable row_quants_bytes using tile decomposition
    // This matches the MMVQ variable tile kernel calculation
    int64_t row_quants_bytes = 0;
    {
        int remaining = blocks_per_row;
        while (remaining > 0) {
            int ts = 1;
            while (ts * 2 <= remaining && ts < 32) {
                ts *= 2;
            }
            row_quants_bytes += ts * (128 + 64 + 16);  // ql + qh + scales per tile
            remaining -= ts;
        }
    }

    // Grid: one work-group per (row, block) pair
    // 64 threads per work-group (2 phases x 32 threads for Q6_K block structure)
    sycl::range<3> grid(1, blocks_per_row, nrows);
    sycl::range<3> block(1, 1, 64);

    ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
        return stream->parallel_for(sycl::nd_range<3>(grid * block, block), [=](sycl::nd_item<3> item) {
            k_get_rows_q6_k_coalesced_variable<dst_t>(src0_dd, src1_dd, dst_dd, blocks_per_row, row_quants_bytes,
                                                      total_nrows, row_offset, item);
        });
    });

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// Q4_0 Coalesced layout kernel for GET_ROWS
// Coalesced layout: word-major within tiles
//   - For word w of block b in tile: offset = tile_base + w*stride + b*4
//   - Word plane stride = TILE_BLOCKS * 4 bytes
//   - Scales (d values) follow all quant tiles contiguously
template <typename dst_t>
static void k_get_rows_q4_0_coalesced(const void *             src0,
                                      const int32_t *          src1,
                                      dst_t *                  dst,
                                      int64_t                  ne00,
                                      int64_t                  ne01,
                                      int64_t                  ne12,
                                      size_t                   s1,
                                      size_t                   s2,
                                      size_t                   s3,
                                      size_t                   nb01,
                                      size_t                   nb02,
                                      size_t                   nb03,
                                      size_t                   s10,
                                      size_t                   s11,
                                      size_t                   s12,
                                      int64_t                  row_offset,
                                      int64_t                  d_offset,
                                      int64_t                  i10_0,
                                      const sycl::nd_item<3> & item_ct1) {
    constexpr int TILE_BLOCKS       = MMVQ_COALESCED_TILE_BLOCKS;
    constexpr int BYTES_PER_BLOCK   = QK4_0 / 2;        // 16 bytes of quants per block
    constexpr int WORD_PLANE_STRIDE = TILE_BLOCKS * 4;  // bytes between word planes

    // Each thread dequantizes 2 values (like k_get_rows)
    const int     i00 = (item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2)) * 2;
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]) + row_offset;

    dst_t * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    // Calculate block/element positions
    const int64_t blocks_per_row = ne00 / QK4_0;
    const int     ib_local       = i00 / QK4_0;                      // Block index within row
    const int64_t ib_global      = i01 * blocks_per_row + ib_local;  // Global block index

    const int iqs      = (i00 % QK4_0) / 2;                          // Quant index within block (0-15)
    const int iybs     = i00 - i00 % QK4_0;                          // Dst block start index
    const int y_offset = QK4_0 / 2;                                  // 16

    // Calculate coalesced layout positions
    const int64_t tile          = ib_local / TILE_BLOCKS;
    const int     block_in_tile = ib_local % TILE_BLOCKS;

    // Which word contains our quant byte?
    const int word_idx     = iqs / 4;  // Which of 4 words (0-3)
    const int byte_in_word = iqs % 4;  // Byte within word (0-3)

    // Row's quant section base
    const int64_t row_quants_bytes = ne00 / 2;  // bytes per row of quants
    const int64_t row_base         = i01 * row_quants_bytes;

    // Tile base within row
    const int64_t tile_base = row_base + tile * (TILE_BLOCKS * BYTES_PER_BLOCK);

    // Coalesced offset: word-major within tile
    const int64_t qs_offset = tile_base + word_idx * WORD_PLANE_STRIDE + block_in_tile * 4 + byte_in_word;

    // Read the quant byte from coalesced layout
    const uint8_t * qs_ptr  = (const uint8_t *) src0 + qs_offset;
    const uint8_t   qs_byte = *qs_ptr;

    // Read scale from contiguous d array after all quants
    const sycl::half * d_ptr = (const sycl::half *) ((const char *) src0 + d_offset) + ib_global;
    const float        d     = (float) (*d_ptr);

    // Dequantize: Q4_0 stores 2 values per byte (low 4 bits, high 4 bits)
    const int vl = (qs_byte & 0xF) - 8;
    const int vh = (qs_byte >> 4) - 8;

    dst_row[iybs + iqs + 0]        = d * vl;
    dst_row[iybs + iqs + y_offset] = d * vh;
}

// Dispatch function for Q4_0 Coalesced GET_ROWS
static void get_rows_q4_0_coalesced_sycl(ggml_backend_sycl_context & ctx,
                                         const ggml_tensor *         src0,
                                         const ggml_tensor *         src1,
                                         ggml_tensor *               dst,
                                         const void *                src0_dd,
                                         const int32_t *             src1_dd,
                                         float *                     dst_dd,
                                         int64_t                     row_offset,
                                         int64_t                     d_offset,
                                         queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE);

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % 2 == 0);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q4_0_coalesced<float>(src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02,
                                                     nb03, s10, s11, s12, row_offset, d_offset, i10_0, item_ct1);
                });
        });
    }

    // DEBUG: avoid queue waits during graph recording

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// Q8_0 Coalesced layout kernel for GET_ROWS
// Specialized Q8_0 AoS kernel for row-contiguous embedding/table gathers.
// The generic quantized gather uses the shared dfloat2 dequant helper.  This
// scalar path keeps Q8_0 row addressing explicit, adds row bounds protection,
// and avoids device kernels dereferencing host/shared control indices.
template <typename dst_t>
static void k_get_rows_q8_0_aos(const void *             src0,
                                const int32_t *          src1,
                                dst_t *                  dst,
                                int64_t                  ne00,
                                int64_t                  ne10,
                                int64_t                  ne11,
                                int64_t                  ne01,
                                int64_t                  ne12,
                                size_t                   s1,
                                size_t                   s2,
                                size_t                   s3,
                                size_t                   nb01,
                                size_t                   nb02,
                                size_t                   nb03,
                                size_t                   s10,
                                size_t                   s11,
                                size_t                   s12,
                                int64_t                  i10_0,
                                const sycl::nd_item<3> & item_ct1) {
    const int64_t i00 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i10 = i10_0 + item_ct1.get_group(1);
    const int64_t i11 = item_ct1.get_group(0) / ne12;
    const int64_t i12 = item_ct1.get_group(0) % ne12;

    if (i00 >= ne00 || i10 >= ne10 || i11 >= ne11) {
        return;
    }

    dst_t * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    const int64_t i01 = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]);
    if (i01 < 0 || i01 >= ne01) {
        dst_row[i00] = static_cast<dst_t>(0);
        return;
    }

    const char * src0_row = static_cast<const char *>(src0) + i01 * nb01 + i11 * nb02 + i12 * nb03;
    const int    ib       = i00 / QK8_0;
    const int    iqs      = i00 % QK8_0;
    const char * block    = src0_row + static_cast<size_t>(ib) * sizeof(block_q8_0);
    const auto   d        = *reinterpret_cast<const sycl::half *>(block);
    const int8_t q        = *reinterpret_cast<const int8_t *>(block + sizeof(sycl::half) + iqs);
    dst_row[i00]          = static_cast<dst_t>(static_cast<float>(d) * static_cast<float>(q));
}

static void get_rows_q8_0_aos_sycl(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor *         src0,
                                   const ggml_tensor *         src1,
                                   ggml_tensor *               dst,
                                   const void *                src0_dd,
                                   const int32_t *             src1_dd,
                                   float *                     dst_dd,
                                   queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + SYCL_GET_ROWS_BLOCK_SIZE - 1) / SYCL_GET_ROWS_BLOCK_SIZE;

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % QK8_0 == 0);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q8_0_aos<float>(src0_dd, src1_dd, dst_dd, ne00, ne10, ne11, ne01, ne12, s1, s2, s3, nb01,
                                               nb02, nb03, s10, s11, s12, i10_0, item_ct1);
                });
        });
    }

    GGML_UNUSED(ctx);
}

// llama.cpp-go37: HYGIENE change, verified perf-neutral -- not a throughput
// fix. k_get_rows_q8_0_aos above is scalar (1 elem/thread, hand-rolled
// dequant math) because it was written to add the i01 row-bounds guard that
// the shared k_get_rows()/dequantize_kernel_t machinery (used by every OTHER
// quantized AoS type here -- Q4_0/Q4_1/Q5_0/Q5_1) does not have. This kernel
// keeps that exact guard but otherwise matches k_get_rows's 2-elements/thread
// launch geometry and calls the shared dequantize_q8_0() primitive instead of
// reimplementing d*q inline, so Q8_0 AoS GET_ROWS is no longer the one
// quantized type in this file with a bespoke dequant path.
//
// Precision consequence, intentional: reusing dequantize_q8_0() means this
// path now follows the dfloat/dfloat2 typedef -- sycl::half under the
// default -DGGML_SYCL_F16=ON build, float otherwise -- exactly like its
// Q4_0/Q4_1/Q5_0/Q5_1 AoS siblings via k_get_rows(). k_get_rows_q8_0_aos
// above hard-coded f32 math (d and q both promoted to float before
// multiplying); it was the one quantized GET_ROWS type NOT following the
// shared half-precision convention. This convergence is verified, not
// incidental: the L2 scan (joined=1120, diverging=0) and identical digit
// gates in c-m6hd cover exactly this precision path.
//
// The originating ticket suspected this kernel of costing real PP time
// (OP_TIMING drain-mode attributed 25.2%/15.55ms-per-call to it). An
// interleaved A/B on both cards (tracker llama.cpp-go37, comment c-m6hd)
// measured NO throughput change on any axis -- the OP_TIMING share was
// drain-relative wall time, not recoverable time; GET_ROWS hides behind
// MUL_MAT in the pipelined graph. Do not re-derive a perf task from this
// kernel's shape without a fresh A/B or device-event confirmation.
// Toggle: GGML_SYCL_GETROWS_Q8_OPT=0 restores the scalar kernel above.
static void k_get_rows_q8_0_aos_pair(const void *             src0,
                                     const int32_t *          src1,
                                     float *                  dst,
                                     int64_t                  ne00,
                                     int64_t                  ne10,
                                     int64_t                  ne11,
                                     int64_t                  ne01,
                                     int64_t                  ne12,
                                     size_t                   s1,
                                     size_t                   s2,
                                     size_t                   s3,
                                     size_t                   nb01,
                                     size_t                   nb02,
                                     size_t                   nb03,
                                     size_t                   s10,
                                     size_t                   s11,
                                     size_t                   s12,
                                     int64_t                  i10_0,
                                     const sycl::nd_item<3> & item_ct1) {
    const int64_t i00 = (item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2)) * 2;
    const int64_t i10 = i10_0 + item_ct1.get_group(1);
    const int64_t i11 = item_ct1.get_group(0) / ne12;
    const int64_t i12 = item_ct1.get_group(0) % ne12;

    if (i00 >= ne00 || i10 >= ne10 || i11 >= ne11) {
        return;
    }

    float * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    const int64_t i01 = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]);
    if (q8_0_aos_pair_row_out_of_range(i01, ne01)) {
        dst_row[i00]     = 0.0f;
        dst_row[i00 + 1] = 0.0f;
        return;
    }

    const char * src0_row = static_cast<const char *>(src0) + i01 * nb01 + i11 * nb02 + i12 * nb03;
    int          ib;
    int          iqs;
    q8_0_aos_pair_block_index(i00, ib, iqs);

    dfloat2 v;
    dequantize_q8_0(src0_row, ib, iqs, v);

    dst_row[i00]     = static_cast<float>(v.x());
    dst_row[i00 + 1] = static_cast<float>(v.y());
}

static void get_rows_q8_0_aos_pair_sycl(ggml_backend_sycl_context & ctx,
                                        const ggml_tensor *         src0,
                                        const ggml_tensor *         src1,
                                        ggml_tensor *               dst,
                                        const void *                src0_dd,
                                        const int32_t *             src1_dd,
                                        float *                     dst_dd,
                                        queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // QK8_0 (32) is itself even, so this implies ne00 % 2 == 0 -- no separate
    // assert needed for the 2-elements/thread pairing below.
    GGML_ASSERT(ne00 % QK8_0 == 0);

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE);

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q8_0_aos_pair(src0_dd, src1_dd, dst_dd, ne00, ne10, ne11, ne01, ne12, s1, s2, s3, nb01,
                                             nb02, nb03, s10, s11, s12, i10_0, item_ct1);
                });
        });
    }

    GGML_UNUSED(ctx);
}

static bool ggml_sycl_getrows_q8_0_opt_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * env = std::getenv("GGML_SYCL_GETROWS_Q8_OPT");
        cached           = (env && std::atoi(env) == 0) ? 0 : 1;  // default ON
    }
    return cached != 0;
}

// Q8_0 Coalesced layout kernel for GET_ROWS
// Coalesced layout: word-major within tiles
//   - For word w of block b in tile: offset = tile_base + w*stride + b*4
//   - Word plane stride = TILE_BLOCKS * 4 bytes
//   - Scales (d values) follow all quant tiles contiguously
template <typename dst_t>
static void k_get_rows_q8_0_coalesced(const void *             src0,
                                      const int32_t *          src1,
                                      dst_t *                  dst,
                                      int64_t                  ne00,
                                      int64_t                  ne01,
                                      int64_t                  ne12,
                                      size_t                   s1,
                                      size_t                   s2,
                                      size_t                   s3,
                                      size_t                   nb01,
                                      size_t                   nb02,
                                      size_t                   nb03,
                                      size_t                   s10,
                                      size_t                   s11,
                                      size_t                   s12,
                                      int64_t                  row_offset,
                                      int64_t                  d_offset,
                                      int64_t                  i10_0,
                                      const sycl::nd_item<3> & item_ct1) {
    constexpr int TILE_BLOCKS       = MMVQ_COALESCED_TILE_BLOCKS;
    constexpr int WORD_PLANE_STRIDE = TILE_BLOCKS * 4;

    const int     i00 = (item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2)) * 2;
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = static_cast<int64_t>(src1[i10 * s10 + i11 * s11 + i12 * s12]) + row_offset;

    dst_t * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;

    const int64_t blocks_per_row = ne00 / QK8_0;
    const int     ib_local       = i00 / QK8_0;
    const int64_t ib_global      = i01 * blocks_per_row + ib_local;

    const int iqs  = i00 % QK8_0;
    const int iybs = i00 - i00 % QK8_0;

    const int64_t tile          = ib_local / TILE_BLOCKS;
    const int     block_in_tile = ib_local % TILE_BLOCKS;

    const int word_idx0     = iqs / 4;
    const int byte_in_word0 = iqs % 4;
    const int word_idx1     = (iqs + 1) / 4;
    const int byte_in_word1 = (iqs + 1) % 4;

    const int64_t row_quants_bytes =
        static_cast<int64_t>(ggml_sycl_q8_0_coalesced_row_quants_bytes(static_cast<int>(blocks_per_row)));
    const int64_t row_base  = i01 * row_quants_bytes;
    const int64_t tile_base = row_base + tile * (TILE_BLOCKS * QK8_0);

    const int64_t qs_offset0 = tile_base + word_idx0 * WORD_PLANE_STRIDE + block_in_tile * 4 + byte_in_word0;
    const int64_t qs_offset1 = tile_base + word_idx1 * WORD_PLANE_STRIDE + block_in_tile * 4 + byte_in_word1;

    const int8_t q0 = (int8_t) *((const uint8_t *) src0 + qs_offset0);
    const int8_t q1 = (int8_t) *((const uint8_t *) src0 + qs_offset1);

    const sycl::half * d_ptr = (const sycl::half *) ((const char *) src0 + d_offset) + ib_global;
    const float        d     = (float) (*d_ptr);

    dst_row[iybs + iqs + 0] = d * (float) q0;
    dst_row[iybs + iqs + 1] = d * (float) q1;
}

// Dispatch function for Q8_0 Coalesced GET_ROWS
static void get_rows_q8_0_coalesced_sycl(ggml_backend_sycl_context & ctx,
                                         const ggml_tensor *         src0,
                                         const ggml_tensor *         src1,
                                         ggml_tensor *               dst,
                                         const void *                src0_dd,
                                         const int32_t *             src1_dd,
                                         float *                     dst_dd,
                                         int64_t                     row_offset,
                                         int64_t                     d_offset,
                                         queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE);

    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % 2 == 0);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_get_rows_q8_0_coalesced<float>(src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02,
                                                     nb03, s10, s11, s12, row_offset, d_offset, i10_0, item_ct1);
                });
        });
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// SoA dispatch function for reordered Q4_0/Q8_0 tensors. plane_rows: rows of one matrix of the buffer (see
// k_get_rows_reorder); read only when kbn_plane is set.
template <int qk, int qr, bool kbn_plane, dequantize_kernel_t_reorder dq_reorder>
static void get_rows_sycl_reorder(ggml_backend_sycl_context & ctx,
                                  const ggml_tensor *         src0,
                                  const ggml_tensor *         src1,
                                  ggml_tensor *               dst,
                                  const void *                src0_dd,
                                  const int32_t *             src1_dd,
                                  float *                     dst_dd,
                                  int64_t                     row_offset,
                                  int64_t                     d_offset,
                                  int64_t                     plane_rows,
                                  queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if constexpr (kbn_plane) {
        GGML_ASSERT(plane_rows > 0);
    }

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE);

    // strides in elements
    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % 2 == 0);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                                        [=](sycl::nd_item<3> item_ct1) {
                                            k_get_rows_reorder<qk, qr, kbn_plane, dq_reorder, float>(
                                                src0_dd, src1_dd, dst_dd, ne00, ne01, ne12, s1, s2, s3, nb01, nb02,
                                                nb03, s10, s11, s12, row_offset, d_offset, plane_rows, i10_0, item_ct1);
                                        });
        });
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

template <typename src0_t, typename dst_t>
static void k_get_rows_float(const src0_t *                          src0,
                             const int32_t *                         src1,
                             dst_t *                                 dst,
                             int64_t                                 ne00, /*int64_t ne01, int64_t ne02, int64_t ne03,*/
                             /*int64_t ne10, int64_t ne11,*/ int64_t ne12, /*int64_t ne13,*/
                             /*size_t s0,*/ size_t                   s1,
                             size_t                                  s2,
                             size_t                                  s3,
                             /*size_t nb00,*/ size_t                 nb01,
                             size_t                                  nb02,
                             size_t                                  nb03,
                             size_t                                  s10,
                             size_t                                  s11,
                             size_t                                  s12,
                             int64_t                                 i10_0,
                             const sycl::nd_item<3> &                item_ct1 /*, size_t s13*/) {
    const int     i00 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i10 = i10_0 + item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int     i11 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) / ne12;
    const int     i12 = (item_ct1.get_group(0) * item_ct1.get_local_range(0) + item_ct1.get_local_id(0)) % ne12;

    if (i00 >= ne00) {
        return;
    }

    const int i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];

    dst_t *        dst_row  = dst + i10 * s1 + i11 * s2 + i12 * s3;
    const src0_t * src0_row = (const src0_t *) ((const char *) src0 + i01 * nb01 + i11 * nb02 + i12 * nb03);

    dst_row[i00] = src0_row[i00];
}

template <int qk, int qr, dequantize_kernel_t dq>
static void get_rows_sycl(ggml_backend_sycl_context & ctx,
                          const ggml_tensor *         src0,
                          const ggml_tensor *         src1,
                          ggml_tensor *               dst,
                          const void *                src0_dd,
                          const int32_t *             src1_dd,
                          float *                     dst_dd,
                          queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE);

    // strides in elements
    //const size_t s0 = nb0 / ggml_element_size(dst);
    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);
    //const size_t s13 = nb13 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % 2 == 0);

    const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
    for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
        const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
        ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
            return stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                                        [=](sycl::nd_item<3> item_ct1) {
                                            k_get_rows<qk, qr, dq>(src0_dd, src1_dd, dst_dd, ne00, ne12, s1, s2, s3,
                                                                   nb01, nb02, nb03, s10, s11, s12, i10_0, item_ct1);
                                        });
        });
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// src0_t rows widened or copied into dst_t: float for the float sources, int32_t for I32 (token ids).
template <typename src0_t, typename dst_t>
static void get_rows_sycl_float(ggml_backend_sycl_context & ctx,
                                const ggml_tensor *         src0,
                                const ggml_tensor *         src1,
                                ggml_tensor *               dst,
                                const src0_t *              src0_dd,
                                const int32_t *             src1_dd,
                                dst_t *                     dst_dd,
                                queue_ptr                   stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const sycl::range<3> block_dims(1, 1, SYCL_GET_ROWS_BLOCK_SIZE);
    const int            block_num_x = (ne00 + SYCL_GET_ROWS_BLOCK_SIZE - 1) / SYCL_GET_ROWS_BLOCK_SIZE;

    // strides in elements
    //const size_t s0 = nb0 / ggml_element_size(dst);
    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);
    //const size_t s13 = nb13 / ggml_element_size(src1);

    {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        const int64_t rows_per_launch = get_rows_rows_per_launch(ne11 * ne12, block_num_x, block_dims[2]);
        for (int64_t i10_0 = 0; i10_0 < ne10; i10_0 += rows_per_launch) {
            const sycl::range<3> block_nums(ne11 * ne12, std::min(rows_per_launch, ne10 - i10_0), block_num_x);
            ggml_sycl_profile_op(*stream, "sycl.getrows", [&] {
                return stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                                            [=](sycl::nd_item<3> item_ct1) {
                                                k_get_rows_float(src0_dd, src1_dd, dst_dd, ne00, ne12, s1, s2, s3, nb01,
                                                                 nb02, nb03, s10, s11, s12, i10_0, item_ct1);
                                            });
            });
        }
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(ctx);
}

// A host-resident weight reached device GET_ROWS, which does not stream host weights: placement decides the executor
// (a host-resident weight runs on the CPU) and supports_op declines weights planned on host. What gets here is a
// weight the cache tiered to host AFTER placement (weights-evictable mode, under pressure). The refusal is the
// right shape -- a missing executor path is a support gap, not a reason to stream -- but it has to say so.
[[noreturn]] static void get_rows_host_weight_unsupported(const ggml_tensor * src0) {
    GGML_LOG_ERROR(
        "%s: %s (%s) was tiered to host after placement; device GET_ROWS cannot stream host weights "
        "(placement decides the executor); see llama.cpp-iqzl\n",
        __func__, src0->name[0] != '\0' ? src0->name : "(unnamed)", ggml_type_name(src0->type));
    GGML_ABORT("GET_ROWS: weight tiered to host after placement");
}

static void ggml_sycl_get_rows_dispatch_slice(ggml_backend_sycl_context & ctx,
                                              const ggml_tensor *         src0,
                                              const ggml_tensor *         src1,
                                              ggml_tensor *               dst,
                                              const void *                src0_dd,
                                              const int32_t *             src1_dd,
                                              float *                     dst_dd,
                                              layout_mode                 layout,
                                              int64_t                     row_offset,
                                              int64_t                     storage_rows,
                                              dpct::queue_ptr             stream) {
    switch (src0->type) {
        case GGML_TYPE_F16:
            get_rows_sycl_float(ctx, src0, src1, dst, (const sycl::half *) src0_dd, src1_dd, dst_dd, stream);
            break;
        case GGML_TYPE_BF16:
            get_rows_sycl_float(ctx, src0, src1, dst, (const sycl::ext::oneapi::bfloat16 *) src0_dd, src1_dd, dst_dd,
                                stream);
            break;
        case GGML_TYPE_F32:
            get_rows_sycl_float(ctx, src0, src1, dst, (const float *) src0_dd, src1_dd, dst_dd, stream);
            break;
        case GGML_TYPE_I32:
            get_rows_sycl_float(ctx, src0, src1, dst, (const int32_t *) src0_dd, src1_dd,
                                reinterpret_cast<int32_t *>(dst_dd), stream);
            break;
        case GGML_TYPE_Q4_0:
            {
                const int64_t ne00     = src0->ne[0];
                const int64_t d_offset = storage_rows * ne00 / 2;
                if (layout == GGML_LAYOUT_SOA) {
                    get_rows_sycl_reorder<QK4_0, QR4_0, false, dequantize_q4_0_reorder>(
                        ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset, d_offset, 0, stream);
                } else if (layout == GGML_LAYOUT_COALESCED) {
                    get_rows_q4_0_coalesced_sycl(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset, d_offset,
                                                 stream);
                } else {
                    get_rows_sycl<QK4_0, QR4_0, dequantize_q4_0>(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd,
                                                                 stream);
                }
            }
            break;
        case GGML_TYPE_Q4_1:
            get_rows_sycl<QK4_1, QR4_1, dequantize_q4_1>(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, stream);
            break;
        case GGML_TYPE_Q5_0:
            get_rows_sycl<QK5_0, QR5_0, dequantize_q5_0>(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, stream);
            break;
        case GGML_TYPE_Q5_1:
            get_rows_sycl<QK5_1, QR5_1, dequantize_q5_1>(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, stream);
            break;
        case GGML_TYPE_Q8_0:
            {
                const int64_t ne00 = src0->ne[0];
                const int64_t d_offset =
                    layout == GGML_LAYOUT_COALESCED ?
                        storage_rows * static_cast<int64_t>(
                                           ggml_sycl_q8_0_coalesced_row_quants_bytes(static_cast<int>(ne00 / QK8_0))) :
                        storage_rows * ne00;
                if (layout == GGML_LAYOUT_SOA) {
                    // The slice is a compact buffer of storage_rows rows (the gathered rows): one matrix, so its
                    // scale plane has storage_rows rows.
                    get_rows_sycl_reorder<QK8_0, QR8_0, true, dequantize_q8_0_reorder_kbn>(
                        ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset, d_offset, storage_rows, stream);
                } else if (layout == GGML_LAYOUT_COALESCED) {
                    get_rows_q8_0_coalesced_sycl(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset, d_offset,
                                                 stream);
                } else {
                    get_rows_q8_0_aos_sycl(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, stream);
                }
            }
            break;
        case GGML_TYPE_Q6_K:
            if (layout == GGML_LAYOUT_COALESCED) {
                get_rows_q6_k_coalesced_variable_sycl<float>(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset,
                                                             storage_rows, stream);
            } else if (layout == GGML_LAYOUT_SOA) {
                get_rows_q6_k_soa_sycl(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, row_offset, storage_rows,
                                       stream);
            } else {
                get_rows_q6_k_aos_sycl(ctx, src0, src1, dst, src0_dd, src1_dd, dst_dd, stream);
            }
            break;
        // No Q4_K arm: this dispatcher serves the host-resident DMA path, and supports_op declines host-planned
        // weights (placement decides the executor), so Q4_K never streams. The abort below is the backstop.
        default:
            get_rows_host_weight_unsupported(src0);
    }
}

// Byte offset, from the start of the source buffer, of run `run` of source row `row` (a row of the whole storage
// tensor) of a segment. A one-run segment is the row's contiguous bytes. The runs of a scale plane are
// blocks_per_row single scales; the plane of each matrix follows the previous one, so `row` counts the rows of
// every matrix and is split at plane_rows.
static size_t get_rows_stream_src_offset(const get_rows_stream_ctx &     ctx,
                                         const get_rows_stream_segment & seg,
                                         int64_t                         row,
                                         size_t                          run) {
    const size_t run_bytes = seg.bytes_per_row / seg.run_count;
    if (seg.run_count == 1) {
        return seg.src_base + static_cast<size_t>(row) * seg.bytes_per_row;
    }
    return seg.src_base + static_cast<size_t>(ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(
                              row, static_cast<int64_t>(run), ctx.plane_rows, static_cast<int64_t>(seg.run_count))) *
                              run_bytes;
}

static sycl::event get_rows_stream_copy(sycl::queue &                    queue,
                                        void *                           device_slice,
                                        size_t                           slice_bytes,
                                        size_t                           offset_bytes,
                                        const void *                     src_ptr,
                                        size_t                           src_size,
                                        const void *                     ctx_void,
                                        const std::vector<sycl::event> & deps) {
    GGML_UNUSED(src_ptr);
    GGML_UNUSED(src_size);
    const auto * ctx = static_cast<const get_rows_stream_ctx *>(ctx_void);
    if (!ctx || ctx->row_total_bytes == 0 || ctx->segment_count == 0) {
        return ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
            queue, {}, "sycl.get_rows.marker", "role=get_rows;kind=marker");
    }

    GGML_ASSERT(offset_bytes % ctx->row_total_bytes == 0);
    GGML_ASSERT(slice_bytes % ctx->row_total_bytes == 0);

    const size_t row_start = offset_bytes / ctx->row_total_bytes;
    const size_t row_count = slice_bytes / ctx->row_total_bytes;

    const sycl::usm::alloc src_alloc = ggml_sycl_get_alloc_type(ctx->src_base);
    if (src_alloc != sycl::usm::alloc::device) {
        const int             device = ggml_sycl_get_device_id_from_queue(queue);
        ggml_sycl::mem_handle host_stage_handle;
        if (!ggml_sycl_get_rows_alloc_host_stage(slice_bytes, queue, device, "get_rows:host_stage",
                                                 host_stage_handle)) {
            throw sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation),
                                  "GET_ROWS stream: host staging allocation failed");
        }
        const auto host_stage = host_stage_handle.resolve(device);
        if (!host_stage || !host_stage.ptr || host_stage.on_device) {
            throw sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation),
                                  "GET_ROWS stream: host staging resolve failed");
        }
        uint8_t * host_slice         = static_cast<uint8_t *>(host_stage.ptr);
        size_t    dst_segment_offset = 0;
        for (int seg_idx = 0; seg_idx < ctx->segment_count; ++seg_idx) {
            const auto & seg       = ctx->segments[seg_idx];
            const size_t run_bytes = seg.bytes_per_row / seg.run_count;
            for (size_t i = 0; i < row_count; ++i) {
                const int32_t row_idx = ctx->row_indices[row_start + i] + static_cast<int32_t>(ctx->row_base);
                for (size_t run = 0; run < seg.run_count; ++run) {
                    const uint8_t * src     = ctx->src_base + get_rows_stream_src_offset(*ctx, seg, row_idx, run);
                    // The slice is a compact buffer of row_count rows: its runs follow each other.
                    const size_t    dst_run = ggml_sycl_soa_stream_run_offset_bytes(run, i, row_count, run_bytes);
                    void *          dst     = host_slice + dst_segment_offset + dst_run;
                    std::memcpy(dst, src, run_bytes);
                }
            }
            dst_segment_offset += row_count * seg.bytes_per_row;
        }
        GGML_ASSERT(dst_segment_offset == slice_bytes);
        sycl::event evt;
        try {
            auto dst_handle =
                ggml_sycl::mem_handle::from_chunk_ptr(device_slice, device, GGML_LAYOUT_AOS, /*on_device=*/true);
            GGML_ASSERT(dst_handle.valid() && host_stage_handle.valid());
            evt = ggml_sycl::mem_copy_async(dst_handle, host_stage_handle, slice_bytes, queue, deps);
        } catch (const sycl::exception & e) {
            GGML_LOG_ERROR("[GET_ROWS] stream copy enqueue failed: %s\n", e.what());
            throw;
        }
        return evt;
    }

    size_t                   dst_segment_offset = 0;
    std::vector<sycl::event> cur_deps           = deps;
    sycl::event              last_evt;
    const int                device = ggml_sycl_get_device_id_from_queue(queue);
    auto src_handle = ggml_sycl::mem_handle::from_chunk_ptr(const_cast<uint8_t *>(ctx->src_base), device,
                                                            GGML_LAYOUT_AOS, /*on_device=*/true);
    auto dst_handle = ggml_sycl::mem_handle::from_chunk_ptr(device_slice, device, GGML_LAYOUT_AOS, /*on_device=*/true);
    GGML_ASSERT(src_handle.valid() && dst_handle.valid());

    for (int seg_idx = 0; seg_idx < ctx->segment_count; ++seg_idx) {
        const auto & seg       = ctx->segments[seg_idx];
        const size_t run_bytes = seg.bytes_per_row / seg.run_count;
        for (size_t i = 0; i < row_count; ++i) {
            const int32_t row_idx = ctx->row_indices[row_start + i] + static_cast<int32_t>(ctx->row_base);
            for (size_t run = 0; run < seg.run_count; ++run) {
                const size_t src_offset = get_rows_stream_src_offset(*ctx, seg, row_idx, run);
                const size_t dst_offset =
                    dst_segment_offset + ggml_sycl_soa_stream_run_offset_bytes(run, i, row_count, run_bytes);
                try {
                    last_evt = ggml_sycl::mem_copy_async(dst_handle, dst_offset, src_handle, src_offset, run_bytes,
                                                         queue, cur_deps);
                } catch (const sycl::exception & e) {
                    GGML_LOG_ERROR("[GET_ROWS] stream copy enqueue failed: %s\n", e.what());
                    throw;
                }
                cur_deps.assign(1, last_evt);
            }
        }
        dst_segment_offset += row_count * seg.bytes_per_row;
    }

    return last_evt;
}

static sycl::event get_rows_stream_slice(sycl::queue &                    queue,
                                         void *                           device_slice,
                                         size_t                           slice_bytes,
                                         size_t                           offset_bytes,
                                         const void *                     ctx_void,
                                         const std::vector<sycl::event> & deps) {
    const auto * ctx = static_cast<const get_rows_stream_ctx *>(ctx_void);
    if (!ctx || ctx->row_total_bytes == 0) {
        return ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
            queue, {}, "sycl.get_rows.marker", "role=get_rows;kind=marker");
    }

    if (!deps.empty()) {
        sycl::event dep_evt = ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
            queue, deps, "sycl.get_rows.marker", "role=get_rows;kind=marker;path=deps");
        // llama.cpp-dyi3: NOT wired to the bisect wrapper -- this gate exists
        // to skip an illegal-during-recording dep_evt.wait() below; bypassing
        // it would call wait() on an event from a queue a real command-graph
        // recording is still capturing.
        if (!queue.has_property<sycl::property::queue::in_order>() && !ggml_sycl_graph_recording_active()) {
            // Category C: synchronous wait required — out-of-order queue needs
            // explicit drain to honour deps before launching the slice kernel.
            dep_evt.wait();
        }
    }

    GGML_ASSERT(offset_bytes % ctx->row_total_bytes == 0);
    GGML_ASSERT(slice_bytes % ctx->row_total_bytes == 0);

    const size_t row_start = offset_bytes / ctx->row_total_bytes;
    const size_t row_count = slice_bytes / ctx->row_total_bytes;
    GGML_ASSERT(row_count <= ctx->seq_count);

    ggml_tensor src1_fake{};
    src1_fake.type  = GGML_TYPE_I32;
    src1_fake.ne[0] = static_cast<int64_t>(row_count);
    src1_fake.ne[1] = 1;
    src1_fake.ne[2] = 1;
    src1_fake.ne[3] = 1;
    src1_fake.nb[0] = sizeof(int32_t);
    src1_fake.nb[1] = src1_fake.nb[0] * src1_fake.ne[0];
    src1_fake.nb[2] = src1_fake.nb[1];
    src1_fake.nb[3] = src1_fake.nb[2];

    float * dst_ptr = ctx->dst_base + static_cast<int64_t>(row_start) * ctx->dst_row_stride;

    try {
        ggml_sycl_get_rows_dispatch_slice(*ctx->backend_ctx, ctx->src0, &src1_fake, ctx->dst, device_slice,
                                          ctx->seq_device, dst_ptr, ctx->layout, 0, static_cast<int64_t>(row_count),
                                          &queue);
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("[GET_ROWS] stream kernel enqueue failed: %s\n", e.what());
        throw;
    }

    return ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
        queue, {}, "sycl.get_rows.slice", "role=get_rows;kind=stream_slice", slice_bytes);
}

void ggml_sycl_op_get_rows(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor tensor) {
    ggml_tensor * dst = const_cast<ggml_tensor *>(tensor.raw());
    ggml_sycl_get_rows_tracef("entry: dst=%s src0=%s src1=%s device=%d", dst && dst->name ? dst->name : "?",
                              dst && dst->src[0] && dst->src[0]->name ? dst->src[0]->name : "?",
                              dst && dst->src[1] && dst->src[1]->name ? dst->src[1]->name : "?", ctx.device);

    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_I32);
    // ggml_get_rows gives an I32 result for an I32 table and an F32 result for every other one
    GGML_ASSERT(dst->type == (dst->src[0]->type == GGML_TYPE_I32 ? GGML_TYPE_I32 : GGML_TYPE_F32));

    GGML_ASSERT(dst->src[0]->nb[0] == ggml_type_size(dst->src[0]->type));
    GGML_ASSERT(dst->src[1]->nb[0] == ggml_type_size(dst->src[1]->type));
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    // Use device-specific pointers for TP mode (KV cache is allocated per-device)
    const int           device       = ctx.device;
    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * storage      = get_storage_tensor(src0);
    const int64_t       storage_rows = ggml_nrows(storage);
    const int64_t       row_offset   = get_view_row_offset(src0);
    const size_t        view_offset  = get_view_byte_offset(src0);
    const void *        aos_base     = nullptr;
    const void *        src0_d       = nullptr;
    const int32_t *     src1_i32     = nullptr;
    float *             dst_d        = nullptr;

    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) src0->extra;
    const layout_mode       mode  = get_effective_layout_mode(extra);
    const bool              layout_ok =
        (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q6_K);
    layout_mode layout = GGML_LAYOUT_AOS;
    if (layout_ok && (mode == GGML_LAYOUT_SOA || mode == GGML_LAYOUT_COALESCED)) {
        layout = mode;
    }
    const void * layout_base = nullptr;
    auto         resolved    = ggml_sycl_resolve(storage, device);
    if (resolved && (resolved.layout == GGML_LAYOUT_SOA || resolved.layout == GGML_LAYOUT_COALESCED)) {
        layout      = resolved.layout;
        layout_base = resolved.ptr;
    } else {
        layout   = GGML_LAYOUT_AOS;
        aos_base = resolved ? resolved.ptr : nullptr;
        if (!aos_base) {
            if (ggml_backend_sycl_weights_evictable() && storage->buffer &&
                ggml_backend_buffer_is_host(storage->buffer)) {
                aos_base = ggml_sycl_host_data(storage);
            } else {
                aos_base = ggml_sycl_resolve_tensor_ptr(storage, device);
            }
        }
        src0_d = aos_base ? (const char *) aos_base + view_offset : nullptr;
    }

    ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache(*ctx.stream());
    ggml_sycl_cache_id cache_key = cache ? ggml_backend_sycl_get_weight_cache_key(src0, device) : ggml_sycl_cache_id{};
    ggml_sycl::cache_ptr_view cache_view{};
    bool                      cache_view_valid = false;

    if (cache && cache_key.valid && ggml_sycl_tensor_is_weight(src0)) {
        cache_view = cache->get_view(cache_key, layout);

        // llama.cpp-dkw0: pointer-resolution discriminator (see mmvq.cpp's
        // twin hook at the MUL_MAT-side get_view() call). The cache-id
        // hunt proved GET_ROWS and MUL_MAT compute an IDENTICAL cache_key
        // for token_embd.weight, yet read different device bytes -- so the
        // divergence must be in what get_view() actually returns per call,
        // or in the per-consumer fallback (base_ptr below) that fires when
        // it returns empty.
        if (src0->name && std::strcmp(src0->name, "token_embd.weight") == 0) {
            static const char * dkw0_ptr_check_env = std::getenv("GGML_SYCL_DKW0_PTR_CHECK");
            if (dkw0_ptr_check_env && std::atoi(dkw0_ptr_check_env) != 0) {
                static std::atomic<int> dkw0_ptr_check_count{ 0 };
                if (dkw0_ptr_check_count.fetch_add(1, std::memory_order_relaxed) < 8) {
                    fprintf(stderr,
                            "[DKW0-PTR-CHECK] GET_ROWS tensor=%p cache_view.ptr=%p (from_cache=%d) "
                            "aos_base=%p layout_base=%p layout=%d file_offs=%llu\n",
                            (const void *) src0, cache_view.ptr, cache_view.ptr != nullptr ? 1 : 0, aos_base,
                            layout_base, (int) layout, (unsigned long long) cache_key.file_offs);
                }
            }
        }

        // llama.cpp-dkw0 defect #4: node_2071's output projection is now
        // exonerated under replay (always fresh, never itself recorded, per
        // RECTRACE) -- garbage enters inside the replayed layer-0 subgraph.
        // node_1's GET_ROWS(per_layer_token_embd.weight) is one of the two
        // most identity-fragile layer-0 ops (per_layer_token_embd.weight was
        // the extra-aliasing bug's OTHER party). Tagged with
        // g_ggml_sycl_graph_recording so a recording=1 line shows exactly
        // what got baked at record time for this op, comparable against
        // every later fresh (recording=0) resolve of the same tensor.
        if (src0->name && std::strcmp(src0->name, "per_layer_token_embd.weight") == 0) {
            static const char * dkw0_layer0_check_env = std::getenv("GGML_SYCL_DKW0_PTR_CHECK");
            if (dkw0_layer0_check_env && std::atoi(dkw0_layer0_check_env) != 0) {
                static std::atomic<int> dkw0_layer0_check_count{ 0 };
                const int              idx = dkw0_layer0_check_count.fetch_add(1, std::memory_order_relaxed);
                if (idx < 40) {
                    fprintf(stderr,
                            "[DKW0-LAYER0-CHECK] #%d GET_ROWS(per_layer_token_embd) tensor=%p extra=%p "
                            "cache_view.ptr=%p (from_cache=%d) aos_base=%p layout_base=%p layout=%d "
                            "file_offs=%llu recording=%d\n",
                            idx, (const void *) src0, (const void *) src0->extra, cache_view.ptr,
                            cache_view.ptr != nullptr ? 1 : 0, aos_base, layout_base, (int) layout,
                            (unsigned long long) cache_key.file_offs, g_ggml_sycl_graph_recording ? 1 : 0);
                }
            }
        }

        const void * base_ptr = (layout == GGML_LAYOUT_AOS) ? aos_base : layout_base;
        if (!cache_view.ptr && base_ptr) {
            cache_view.ptr               = const_cast<void *>(base_ptr);
            cache_view.size              = ggml_row_size(src0->type, src0->ne[0]) * static_cast<size_t>(storage_rows);
            cache_view.layout            = layout;
            cache_view.type              = ggml_sycl::cache_entry_type::DENSE_WEIGHT;
            const sycl::usm::alloc alloc = ggml_sycl_get_alloc_type(cache_view.ptr);
            if (alloc == sycl::usm::alloc::device) {
                cache_view.location = ggml_sycl::cache_location::DEVICE;
            } else if (alloc == sycl::usm::alloc::host || alloc == sycl::usm::alloc::shared) {
                cache_view.location = ggml_sycl::cache_location::HOST_PINNED;
            } else {
                cache_view.location = ggml_sycl::cache_location::HOST_MMAP;
            }
        }
        cache_view_valid = cache_view.ptr != nullptr;
        if (cache_view_valid && cache_view.location == ggml_sycl::cache_location::HOST_MMAP &&
            ggml_backend_sycl_weights_evictable()) {
            GGML_LOG_WARN("[GET_ROWS] host-mmap weights; using streamed get_rows\n");
        }
    }

    if (cache_view_valid && cache_view.location == ggml_sycl::cache_location::DEVICE && cache_view.ptr != nullptr) {
        if (layout == GGML_LAYOUT_AOS) {
            aos_base = cache_view.ptr;
            src0_d   = (const char *) aos_base + view_offset;
        } else {
            layout_base = cache_view.ptr;
        }
    }

    // Q4_K has no streaming path (the kernel reads AoS blocks from the device). A Q4_K weight the cache has tiered
    // to host since placement is refused here, with the reason, before any stream segment is built and before the
    // kernel could read host memory through a stale pointer.
    if (src0->type == GGML_TYPE_Q4_K && cache_view_valid && cache_view.location != ggml_sycl::cache_location::DEVICE) {
        get_rows_host_weight_unsupported(src0);
    }

    src1_i32 = (const int32_t *) ggml_sycl_resolve_tensor_ptr(dst->src[1], device);
    dst_d    = (float *) ggml_sycl_resolve_tensor_ptr(dst, device);

    if (ggml_sycl_get_rows_trace_enabled()) {
        size_t free_mem  = 0;
        size_t total_mem = 0;
        ggml_backend_sycl_get_device_memory(device, &free_mem, &total_mem);
        const sycl::context & sycl_ctx        = ctx.stream()->get_context();
        sycl::usm::alloc      src0_alloc      = sycl::usm::alloc::unknown;
        sycl::usm::alloc      src0_exec_alloc = sycl::usm::alloc::unknown;
        if (ggml_sycl_host_data(src0) != nullptr) {
            src0_alloc = ggml_sycl_get_alloc_type(ggml_sycl_host_data(src0));
        }
        const void * src0_exec_ptr = (layout == GGML_LAYOUT_AOS) ? src0_d : layout_base;
        if (src0_exec_ptr != nullptr) {
            src0_exec_alloc = ggml_sycl_get_alloc_type(const_cast<void *>(src0_exec_ptr));
        }
        const sycl::usm::alloc src1_alloc = ggml_sycl_get_alloc_type(src1_i32);
        const sycl::usm::alloc dst_alloc  = ggml_sycl_get_alloc_type(dst_d);
        GGML_LOG_INFO(
            "[GET_ROWS] entry: tensor=%s type=%s mode=%d layout=%d rows=%lld ncols=%lld src0_alloc=%d src1_alloc=%d "
            "dst_alloc=%d src0_exec=%p src0_exec_alloc=%d free=%.1fMB total=%.1fMB\n",
            src0->name ? src0->name : "unknown", ggml_type_name(src0->type), (int) mode, (int) layout,
            (long long) ggml_nrows(storage), (long long) src0->ne[0], (int) src0_alloc, (int) src1_alloc,
            (int) dst_alloc, src0_exec_ptr, (int) src0_exec_alloc, free_mem / (1024.0 * 1024.0),
            total_mem / (1024.0 * 1024.0));
    }

    const int64_t n_rows_total = dst->src[1]->ne[0];
    const bool    index_is_1d  = (dst->src[1]->ne[1] == 1 && dst->src[1]->ne[2] == 1 && dst->src[1]->ne[3] == 1);

    if (ggml_sycl_debug_getrows_tokens_enabled() && src0->name &&
        std::strstr(src0->name, "token_embd.weight") != nullptr && index_is_1d && n_rows_total > 0) {
        static int dbg_left = 8;
        if (dbg_left > 0) {
            int32_t       host_ids[4]   = { -1, -1, -1, -1 };
            int32_t       direct_ids[4] = { -1, -1, -1, -1 };
            const int64_t n_copy        = std::min<int64_t>(n_rows_total, 4);
            bool          copied        = false;
            const char *  buft_name     = "(no-buft)";
            if (dst->src[1] && dst->src[1]->buffer) {
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(dst->src[1]->buffer);
                if (buft) {
                    buft_name = ggml_backend_buft_name(buft);
                }
            }
            const char * alloc_name = "unknown";
            if (ctx.stream()) {
                const sycl::context &  sycl_ctx = ctx.stream()->get_context();
                const sycl::usm::alloc alloc    = ggml_sycl_get_alloc_type(src1_i32);
                alloc_name                      = ggml_sycl_usm_alloc_name(alloc);
                if (alloc != sycl::usm::alloc::unknown) {
                    // Category C: synchronous wait required — CPU inspects row indices
                    // immediately after to decide dispatch strategy.
                    ggml_sycl_get_rows_debug_copy_to_host(ctx, host_ids, src1_i32, sizeof(int32_t) * (size_t) n_copy);
                    copied = true;
                    if (alloc == sycl::usm::alloc::host || alloc == sycl::usm::alloc::shared) {
                        for (int64_t i = 0; i < n_copy; ++i) {
                            direct_ids[(size_t) i] = src1_i32[i];
                        }
                    }
                }
            }
            if (!copied) {
                for (int64_t i = 0; i < n_copy; ++i) {
                    host_ids[(size_t) i]   = src1_i32[i];
                    direct_ids[(size_t) i] = src1_i32[i];
                }
            }
            GGML_LOG_INFO(
                "[GET_ROWS] token_embd: buft=%s alloc=%s layout=%s mode=%s rows=%lld ids=[%d,%d,%d,%d] "
                "direct=[%d,%d,%d,%d] ptr=%p\n",
                buft_name, alloc_name, ggml_sycl_layout_mode_name_local(layout), ggml_sycl_layout_mode_name_local(mode),
                (long long) n_rows_total, host_ids[0], host_ids[1], host_ids[2], host_ids[3], direct_ids[0],
                direct_ids[1], direct_ids[2], direct_ids[3], (const void *) src1_i32);
            dbg_left--;
        }
    }

    if (cache_view_valid && index_is_1d && n_rows_total > 0) {
        if (ggml_sycl_get_rows_trace_enabled()) {
            GGML_LOG_INFO("[GET_ROWS] cache view: tensor=%s layout=%d ptr=%p loc=%d size=%zu\n",
                          src0->name ? src0->name : "unknown", (int) layout, cache_view.ptr, (int) cache_view.location,
                          cache_view.size);
        }

        if (cache_view.ptr && cache_view.location != ggml_sycl::cache_location::DEVICE) {
            const bool          weights_evictable = ggml_backend_sycl_weights_evictable();
            get_rows_stream_ctx stream_ctx{};
            const bool          segments_ok =
                get_rows_build_stream_segments(src0, layout, src0->ne[0], storage_rows, storage->ne[1], stream_ctx);
            bool streamed = false;
            if (ggml_sycl_get_rows_trace_enabled()) {
                GGML_LOG_INFO("[GET_ROWS] stream setup: segments_ok=%d row_bytes=%zu layout=%d tensor=%s\n",
                              segments_ok ? 1 : 0, stream_ctx.row_total_bytes, (int) layout,
                              src0->name ? src0->name : "unknown");
            }
            if (segments_ok && stream_ctx.row_total_bytes > 0) {
                try {
                    std::vector<int32_t>   row_indices(n_rows_total);
                    const sycl::usm::alloc idx_alloc = ggml_sycl_get_alloc_type(src1_i32);
                    if (idx_alloc == sycl::usm::alloc::device) {
                        // llama.cpp-dyi3: NOT wired to the bisect wrapper --
                        // this refusal exists precisely because the
                        // alternative (below) is a synchronous host readback,
                        // illegal while a real recording is open. Bypassing
                        // it would attempt that readback during an actual
                        // recording session instead of just warning.
                        if (ggml_sycl_graph_recording_active()) {
                            ctx.graphs_disabled = true;
                            throw sycl::exception(sycl::make_error_code(sycl::errc::invalid),
                                                  "GET_ROWS requires host indices; disabling graphs");
                        }
                        // Category C: synchronous wait required — CPU reads row_indices
                        // immediately to build DMA stream schedule and segment layout.
                        ggml_sycl_get_rows_debug_copy_to_host(ctx, row_indices.data(), src1_i32,
                                                              n_rows_total * sizeof(int32_t));
                    } else {
                        std::memcpy(row_indices.data(), src1_i32, n_rows_total * sizeof(int32_t));
                    }

                    if (ggml_sycl_get_rows_trace_enabled() && n_rows_total > 0) {
                        int32_t min_idx = row_indices[0];
                        int32_t max_idx = row_indices[0];
                        for (int64_t i = 1; i < n_rows_total; ++i) {
                            min_idx = std::min(min_idx, row_indices[static_cast<size_t>(i)]);
                            max_idx = std::max(max_idx, row_indices[static_cast<size_t>(i)]);
                        }
                        GGML_LOG_INFO("[GET_ROWS] indices: rows=%lld min=%d max=%d\n", (long long) n_rows_total,
                                      min_idx, max_idx);
                    }

                    size_t slice_bytes  = 0;
                    size_t buffer_count = 0;
                    get_rows_resolve_dma_params(stream_ctx.row_total_bytes, slice_bytes, buffer_count);
                    const size_t rows_per_slice = slice_bytes / stream_ctx.row_total_bytes;
                    if (ggml_sycl_get_rows_trace_enabled()) {
                        size_t free_mem  = 0;
                        size_t total_mem = 0;
                        ggml_backend_sycl_get_device_memory(device, &free_mem, &total_mem);
                        GGML_LOG_INFO(
                            "[GET_ROWS] stream: tensor=%s layout=%d loc=%d rows=%lld row_bytes=%zu total_bytes=%zu "
                            "slice=%zu buffers=%zu rows_per_slice=%zu free=%.1fMB total=%.1fMB\n",
                            src0->name ? src0->name : "unknown", (int) layout, (int) cache_view.location,
                            (long long) n_rows_total, stream_ctx.row_total_bytes,
                            stream_ctx.row_total_bytes * static_cast<size_t>(n_rows_total), slice_bytes, buffer_count,
                            rows_per_slice, free_mem / (1024.0 * 1024.0), total_mem / (1024.0 * 1024.0));
                    }

                    ggml_sycl_get_rows_device_temp<int32_t> seq_device_alloc;
                    int32_t *                               seq_device =
                        seq_device_alloc.alloc(*ctx.stream(), device, rows_per_slice, "get_rows:seq_device");
                    if (!seq_device) {
                        GGML_LOG_WARN("[GET_ROWS] DMA index staging allocation failed (rows=%zu)\n", rows_per_slice);
                        if (weights_evictable) {
                            GGML_LOG_WARN("[GET_ROWS] Falling back to CPU get_rows (DMA index staging failed)\n");
                            if (ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows seq staging")) {
                                return;
                            }
                        }
                    } else {
                        const size_t          seq_bytes = rows_per_slice * sizeof(int32_t);
                        ggml_sycl::mem_handle seq_host_handle;
                        int32_t *             seq_host = nullptr;
                        if (ggml_sycl_get_rows_alloc_host_stage(seq_bytes, *ctx.stream(), device, "get_rows:seq_host",
                                                                seq_host_handle)) {
                            auto resolved = seq_host_handle.resolve(device);
                            if (resolved && resolved.ptr && !resolved.on_device) {
                                seq_host = static_cast<int32_t *>(resolved.ptr);
                            }
                        }
                        if (!seq_host) {
                            GGML_LOG_WARN("[GET_ROWS] DMA host index staging allocation failed (rows=%zu)\n",
                                          rows_per_slice);
                            if (weights_evictable) {
                                GGML_LOG_WARN(
                                    "[GET_ROWS] Falling back to CPU get_rows (DMA host index staging failed)\n");
                                if (ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows seq host staging")) {
                                    return;
                                }
                            }
                        } else {
                            for (size_t i = 0; i < rows_per_slice; ++i) {
                                seq_host[i] = static_cast<int32_t>(i);
                            }
                        }
                        if (!seq_host) {
                            GGML_ABORT("GET_ROWS DMA host index staging allocation failed");
                        }

                        sycl::event seq_evt = ggml_sycl::mem_copy_async(seq_device_alloc.handle, seq_host_handle,
                                                                        seq_bytes, *ctx.stream());
                        // Use event dependency instead of synchronous wait.
                        // The in-order queue already serializes, but passing
                        // the event to stream_dma makes the dependency explicit
                        // and avoids a full queue drain.
                        std::vector<sycl::event> stream_deps;
                        stream_deps.push_back(seq_evt);

                        stream_ctx.backend_ctx    = &ctx;
                        stream_ctx.src0           = src0;
                        stream_ctx.dst            = dst;
                        stream_ctx.row_indices    = row_indices.data();
                        stream_ctx.row_count      = static_cast<size_t>(n_rows_total);
                        stream_ctx.row_base       = row_offset;
                        stream_ctx.layout         = layout;
                        stream_ctx.src_base       = static_cast<const uint8_t *>(cache_view.ptr);
                        stream_ctx.device_id      = device;
                        stream_ctx.seq_device     = seq_device;
                        stream_ctx.seq_count      = rows_per_slice;
                        stream_ctx.dst_base       = dst_d;
                        stream_ctx.dst_row_stride = dst->nb[1] / sizeof(float);

                        const size_t total_bytes = stream_ctx.row_total_bytes * static_cast<size_t>(n_rows_total);
                        cache->pin(cache_key, layout);
                        ggml_sycl::unified_cache::dma_stream_result result{};
                        const size_t min_slice_bytes = get_rows_min_slice_bytes(stream_ctx.row_total_bytes);
                        size_t       try_slice_bytes = slice_bytes;
                        size_t       try_buffers     = buffer_count;
                        size_t       retry_limit     = 2;
                        (void) get_rows_parse_env_count_value("GGML_SYCL_GET_ROWS_DMA_RETRIES", retry_limit);
                        auto clamp_slice = [&](size_t bytes) {
                            if (bytes < min_slice_bytes) {
                                bytes = min_slice_bytes;
                            }
                            if (stream_ctx.row_total_bytes > 0) {
                                size_t rows = bytes / stream_ctx.row_total_bytes;
                                if (rows < 1) {
                                    rows = 1;
                                }
                                bytes = rows * stream_ctx.row_total_bytes;
                            }
                            return bytes;
                        };
                        try_slice_bytes  = clamp_slice(try_slice_bytes);
                        // llama.cpp-5efe C4: the slice loop is the shared get_rows_dma_retry (getrows-dma-retry.hpp), which
                        // ends on a stream_dma refusal of a file-mapped source before its retry test: a refusal is
                        // deterministic, so halving the slice would only repeat it (and log it) log2(slice / min) times.
                        const ggml_sycl::get_rows_dma_outcome outcome = ggml_sycl::get_rows_dma_retry(
                            try_slice_bytes, try_buffers, min_slice_bytes, retry_limit,
                            [&](size_t slice, size_t buffers) {
                                ggml_sycl::get_rows_dma_attempt attempt;
                                try {
                                    result = cache->stream_dma(cache_view, total_bytes, slice, buffers,
                                                               get_rows_stream_slice, &stream_ctx, stream_deps,
                                                               get_rows_stream_copy);
                                } catch (const sycl::exception & e) {
                                    if (get_rows_is_device_oom(e) && slice > min_slice_bytes) {
                                        return attempt;  // did not stream: a smaller slice may cure it
                                    }
                                    cache->unpin(cache_key, layout);
                                    throw;
                                }
                                attempt.ok                  = result.ok;
                                attempt.refused_file_mapped = result.refused_file_mapped;
                                return attempt;
                            },
                            clamp_slice,
                            [&](size_t slice, size_t next_slice, size_t buffers) {
                                GGML_LOG_WARN("[GET_ROWS] DMA retry: slice %.1f MB -> %.1f MB (buffers=%zu)\n",
                                              slice / (1024.0 * 1024.0), next_slice / (1024.0 * 1024.0), buffers);
                            });
                        const bool streamed_ok = outcome.streamed_ok;
                        if (streamed_ok) {
                            std::vector<sycl::event> done_deps{ result.event };
                            result.event = ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
                                *ctx.stream(), done_deps, "sycl.get_rows.marker",
                                "role=get_rows;kind=marker;path=stream_done", total_bytes);
                            cache->unpin_on_event(cache_key, layout, result.event);
                        } else {
                            cache->unpin(cache_key, layout);
                        }
                        if (!streamed_ok) {
                            bool fallback_ok = false;
                            if (outcome.refused_file_mapped) {
                                // The source is a file mapping: a host-tier weight executes on the CPU and never
                                // streams to a device. Terminal, not an mmap_direct_failed.
                                GGML_LOG_WARN(
                                    "[GET_ROWS] stream_dma refused a file-mapped weight, running on the CPU (%s)\n",
                                    dst->name ? dst->name : "unknown");
                                if (ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows streaming refused")) {
                                    return;
                                }
                                GGML_ABORT(
                                    "GET_ROWS streaming refused a file-mapped weight and the CPU fallback failed");
                            }
                            if (result.mmap_direct_failed) {
                                GGML_LOG_WARN("[GET_ROWS] DMA from mmap failed, falling back to CPU (%s)\n",
                                              dst->name ? dst->name : "unknown");
                                fallback_ok = ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows streaming");
                            }
                            if (!fallback_ok && weights_evictable) {
                                GGML_LOG_WARN("[GET_ROWS] DMA streaming failed, falling back to CPU (%s)\n",
                                              dst->name ? dst->name : "unknown");
                                fallback_ok = ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows streaming");
                            }
                            if (!fallback_ok && !weights_evictable) {
                                GGML_LOG_WARN("[GET_ROWS] DMA streaming failed, falling back to CPU (%s)\n",
                                              dst->name ? dst->name : "unknown");
                                fallback_ok = ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows streaming");
                            }
                            if (fallback_ok) {
                                return;
                            }
                            GGML_ABORT("GET_ROWS streaming failed");
                        }
                        GGML_UNUSED(src0_d);
                        GGML_UNUSED(src1_i32);
                        streamed = true;
                        return;
                    }
                } catch (const sycl::exception & e) {
                    GGML_LOG_WARN("[GET_ROWS] streaming threw (%s), falling back to CPU\n", e.what());
                    if (ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows streaming exception")) {
                        return;
                    }
                    GGML_ABORT("GET_ROWS streaming exception");
                }
            }
            if (!segments_ok || stream_ctx.row_total_bytes == 0) {
                if (ggml_sycl_get_rows_trace_enabled()) {
                    GGML_LOG_WARN(
                        "[GET_ROWS] streaming unavailable: segments_ok=%d row_bytes=%zu layout=%d tensor=%s\n",
                        segments_ok ? 1 : 0, stream_ctx.row_total_bytes, (int) layout,
                        src0->name ? src0->name : "unknown");
                }
                GGML_LOG_WARN("[GET_ROWS] Falling back to CPU get_rows (streaming unavailable)\n");
                if (ggml_sycl_cpu_fallback_graph(ctx, dst, "get_rows no stream")) {
                    return;
                }
            }
            GGML_UNUSED(streamed);
            GGML_ABORT("GET_ROWS host/mmap weights path did not stream or CPU-fallback");
        }
    }

    // TP DEBUG (controlled by GGML_SYCL_TP_DEBUG environment variable)
    bool       is_tok_embd    = dst->src[0]->name && strstr(dst->src[0]->name, "token_embd");
    int64_t    n_rows         = dst->src[1]->ne[0];  // Number of rows to fetch
    static int getrows_b1_dbg = 0;
    if (g_ggml_sycl_tp_debug && is_tok_embd && n_rows == 1 && getrows_b1_dbg++ < 5) {
        // Read token ID
        int32_t tok_id;
        ggml_sycl_get_rows_debug_copy_to_host(ctx, &tok_id, src1_i32, sizeof(tok_id));
        fprintf(stderr, "TP DEBUG GET_ROWS tok_embd batch=1: device=%d, tok_id=%d, src0_d=%p, src1_i32=%p, dst_d=%p\n",
                device, tok_id, src0_d, (void *) src1_i32, (void *) dst_d);

        // Check if embedding table has per-device pointers (extra->data_device)
        ggml_tensor *           emb_tensor = dst->src[0];
        ggml_tensor_extra_gpu * extra      = (ggml_tensor_extra_gpu *) emb_tensor->extra;
        if (extra) {
            fprintf(stderr, "TP DEBUG GET_ROWS: emb extra=%p, data_device[0]=%p, data_device[1]=%p\n", extra,
                    extra->data_device[0], extra->data_device[1]);
        } else {
            fprintf(stderr, "TP DEBUG GET_ROWS: emb extra=NULL (no per-device pointers)\n");
        }

        // Check embedding table values at tok_id position
        // Embedding table has shape [vocab_size, n_embd] = [32000, 4096]
        // For F32: row_offset = tok_id * n_embd * sizeof(float)
        // For F16: row_offset = tok_id * n_embd * sizeof(sycl::half)
        int64_t n_embd     = dst->src[0]->ne[0];
        size_t  elem_size  = ggml_type_size(dst->src[0]->type);
        size_t  row_offset = tok_id * n_embd * elem_size;

        fprintf(stderr,
                "TP DEBUG GET_ROWS embd table: ne[0]=%lld (n_embd), ne[1]=%lld (vocab), type=%s, elem_size=%zu\n",
                (long long) dst->src[0]->ne[0], (long long) dst->src[0]->ne[1], ggml_type_name(dst->src[0]->type),
                elem_size);

        // Read Q4_0 block at tok_id row (first block)
        // Q4_0 block: 2 bytes scale (fp16) + 16 bytes quants (32 4-bit values)
        // Block offset = tok_id * blocks_per_row * block_size = tok_id * (4096/32) * 18
        struct block_q4_0_t {
            sycl::half d;
            uint8_t    qs[16];
        };

        int64_t blocks_per_row = n_embd / 32;  // 4096/32 = 128 blocks per row
        size_t  q4_row_offset  = tok_id * blocks_per_row * sizeof(block_q4_0_t);

        block_q4_0_t blk;
        const char * q4_ptr = (const char *) src0_d + q4_row_offset;
        ggml_sycl_get_rows_debug_copy_to_host(ctx, &blk, q4_ptr, sizeof(blk));

        float d_val = (float) blk.d;
        // Dequantize first 4 values
        int   v0    = (blk.qs[0] & 0xF) - 8;
        int   v1    = (blk.qs[0] >> 4) - 8;
        int   v2    = (blk.qs[1] & 0xF) - 8;
        int   v3    = (blk.qs[1] >> 4) - 8;
        fprintf(stderr,
                "TP DEBUG GET_ROWS Q4_0[tok=%d]: ptr=%p, d=%.6f, qs[0-1]=0x%02x%02x, deq=[%.6f,%.6f,%.6f,%.6f]\n",
                tok_id, q4_ptr, d_val, blk.qs[0], blk.qs[1], v0 * d_val, v1 * d_val, v2 * d_val, v3 * d_val);

        // Also check token 0 and token 1 to verify embedding table has data
        block_q4_0_t blk0, blk1;
        ggml_sycl_get_rows_debug_copy_to_host(ctx, &blk0, src0_d, sizeof(blk0));  // Token 0, block 0
        ggml_sycl_get_rows_debug_copy_to_host(ctx, &blk1, (const char *) src0_d + blocks_per_row * sizeof(block_q4_0_t),
                                              sizeof(blk1));                      // Token 1, block 0
        fprintf(stderr, "TP DEBUG GET_ROWS tok0: d=%.6f, qs[0]=0x%02x | tok1: d=%.6f, qs[0]=0x%02x\n", (float) blk0.d,
                blk0.qs[0], (float) blk1.d, blk1.qs[0]);

        // Check which device the queue is actually on
        sycl::device queue_dev = ctx.stream()->get_device();
        fprintf(stderr, "TP DEBUG GET_ROWS: ctx.device=%d, queue_device='%s'\n", device,
                queue_dev.get_info<sycl::info::device::name>().c_str());

        // Also check the raw host field vs resolved pointer
        fprintf(stderr, "TP DEBUG GET_ROWS: tensor_data=%p, resolved src0_d=%p (match=%d)\n",
                ggml_sycl_host_data(dst->src[0]), src0_d, (ggml_sycl_host_data(dst->src[0]) == src0_d));
    }

    // DEBUG: Check F32 get_rows for inp_out_ids reduction (attention output to FFN)
    // This is triggered when src0 is F32 and batch reduces from >1 to 1
    // Controlled by GGML_SYCL_TP_DEBUG environment variable
    static int f32_getrows_dbg = 0;
    bool       is_f32          = dst->src[0]->type == GGML_TYPE_F32;
    bool       is_reduction    = dst->src[0]->ne[1] > 1 && n_rows == 1;  // Batch >1 reduced to 1
    if (g_ggml_sycl_tp_debug && is_f32 && is_reduction && f32_getrows_dbg++ < 10) {
        const char * name = dst->src[0]->name ? dst->src[0]->name : "?";
        int32_t      row_idx;
        ggml_sycl_get_rows_debug_copy_to_host(ctx, &row_idx, src1_i32, sizeof(row_idx));

        // Read values at the row being extracted
        int64_t       ne0             = dst->src[0]->ne[0];  // Row width
        size_t        row_byte_offset = row_idx * ne0 * sizeof(float);
        float         src_vals[4];
        const float * row_ptr = (const float *) ((const char *) src0_d + row_byte_offset);
        ggml_sycl_get_rows_debug_copy_to_host(ctx, src_vals, row_ptr, sizeof(src_vals));

        fprintf(stderr,
                "TP DEBUG GET_ROWS F32 reduction: src0=%s ne=[%lldx%lld], extracting row %d, values=[%f,%f,%f,%f]\n",
                name, (long long) ne0, (long long) dst->src[0]->ne[1], row_idx, src_vals[0], src_vals[1], src_vals[2],
                src_vals[3]);

        // Check if any values are NaN
        bool has_nan = false;
        for (int i = 0; i < 4; i++) {
            if (std::isnan(src_vals[i])) {
                has_nan = true;
            }
        }
        if (has_nan) {
            fprintf(stderr, "TP DEBUG GET_ROWS F32: WARNING - NaN found in source row %d!\n", row_idx);
        }
    }

    ggml_sycl::mem_handle                     staged_indices_handle;
    ggml_sycl::terminal_retention_ticket       staged_indices_publish_ticket;
    const int32_t *                           staged_src1_i32 = src1_i32;
    const sycl::usm::alloc index_alloc =
        src1_i32 ? ggml_sycl_get_alloc_type(const_cast<int32_t *>(src1_i32)) : sycl::usm::alloc::unknown;
    const bool indices_need_device_stage = src1_i32 && n_rows_total > 0 && index_alloc != sycl::usm::alloc::device;
    const bool indices_ready = ggml_sycl_stage_get_rows_indices(ctx, dst->src[1], src1_i32, staged_indices_handle,
                                                                staged_indices_publish_ticket, staged_src1_i32);
    ggml_sycl_get_rows_tracef("indices staged: ready=%d handle=%d ptr=%p", indices_ready ? 1 : 0,
                              staged_indices_handle.valid() ? 1 : 0, (const void *) staged_src1_i32);
    if (indices_ready && staged_src1_i32) {
        src1_i32 = staged_src1_i32;
    } else if (indices_need_device_stage) {
        GGML_LOG_WARN("[GET_ROWS] Falling back to CPU get_rows (device index staging failed)\n");
        if (ggml_sycl_cpu_get_rows_direct(ctx, dst, nullptr, "get_rows index staging")) {
            return;
        }
        GGML_ABORT("GET_ROWS index staging failed");
    }

    if (layout == GGML_LAYOUT_AOS) {
        ggml_sycl_trace_q8_0_aos_get_rows_access(ctx, src0, dst->src[1], dst, src0_d, src1_i32, dst_d);
    }

    /* TODO: Refactor and remove duplicates */
    switch (dst->src[0]->type) {
        case GGML_TYPE_F16:
            get_rows_sycl_float(ctx, dst->src[0], dst->src[1], dst, (const sycl::half *) src0_d, src1_i32, dst_d,
                                ctx.stream());
            break;
        case GGML_TYPE_BF16:
            get_rows_sycl_float(ctx, dst->src[0], dst->src[1], dst, (const sycl::ext::oneapi::bfloat16 *) src0_d,
                                src1_i32, dst_d, ctx.stream());
            break;
        case GGML_TYPE_F32:
            get_rows_sycl_float(ctx, dst->src[0], dst->src[1], dst, (const float *) src0_d, src1_i32, dst_d,
                                ctx.stream());
            break;
        case GGML_TYPE_I32:
            get_rows_sycl_float(ctx, dst->src[0], dst->src[1], dst, (const int32_t *) src0_d, src1_i32,
                                reinterpret_cast<int32_t *>(dst_d), ctx.stream());
            break;
        case GGML_TYPE_Q4_0:
            {
                if (layout == GGML_LAYOUT_SOA && layout_base) {
                    // SoA layout: all qs first, then all d
                    // d_offset = total qs bytes = storage_rows * ne00 / 2 (for Q4_0: 16 bytes qs per 32 values)
                    const int64_t ne00     = src0->ne[0];
                    const int64_t d_offset = storage_rows * ne00 / 2;
                    get_rows_sycl_reorder<QK4_0, QR4_0, false, dequantize_q4_0_reorder>(
                        ctx, src0, dst->src[1], dst, layout_base, src1_i32, dst_d, row_offset, d_offset, 0,
                        ctx.stream());
                } else if (layout == GGML_LAYOUT_COALESCED && layout_base) {
                    // Coalesced layout: word-major within tiles
                    // d_offset = total qs bytes = storage_rows * ne00 / 2 (for Q4_0: 16 bytes qs per 32 values)
                    const int64_t ne00     = src0->ne[0];
                    const int64_t d_offset = storage_rows * ne00 / 2;
                    get_rows_q4_0_coalesced_sycl(ctx, src0, dst->src[1], dst, layout_base, src1_i32, dst_d, row_offset,
                                                 d_offset, ctx.stream());
                } else {
                    // AoS (original) layout
                    get_rows_sycl<QK4_0, QR4_0, dequantize_q4_0>(ctx, src0, dst->src[1], dst, (const float *) src0_d,
                                                                 src1_i32, dst_d, ctx.stream());
                }
            }
            break;
        case GGML_TYPE_Q4_1:
            get_rows_sycl<QK4_1, QR4_1, dequantize_q4_1>(ctx, dst->src[0], dst->src[1], dst, (const float *) src0_d,
                                                         src1_i32, dst_d, ctx.stream());
            break;
        case GGML_TYPE_Q5_0:
            get_rows_sycl<QK5_0, QR5_0, dequantize_q5_0>(ctx, dst->src[0], dst->src[1], dst, (const float *) src0_d,
                                                         src1_i32, dst_d, ctx.stream());
            break;
        case GGML_TYPE_Q5_1:
            get_rows_sycl<QK5_1, QR5_1, dequantize_q5_1>(ctx, dst->src[0], dst->src[1], dst, (const float *) src0_d,
                                                         src1_i32, dst_d, ctx.stream());
            break;
        case GGML_TYPE_Q8_0:
            {
                if (layout == GGML_LAYOUT_SOA && layout_base) {
                    // SoA layout: all qs first, then one scale plane per matrix
                    // d_offset = total qs bytes = storage_rows * ne00 (for Q8_0: 32 bytes qs per 32 values)
                    const int64_t ne00     = src0->ne[0];
                    const int64_t d_offset = storage_rows * ne00;
                    get_rows_sycl_reorder<QK8_0, QR8_0, true, dequantize_q8_0_reorder_kbn>(
                        ctx, src0, dst->src[1], dst, layout_base, src1_i32, dst_d, row_offset, d_offset, storage->ne[1],
                        ctx.stream());
                } else if (layout == GGML_LAYOUT_COALESCED && layout_base) {
                    // Coalesced layout: word-major within padded fixed-size tiles.
                    const int64_t ne00           = src0->ne[0];
                    const int64_t blocks_per_row = ne00 / QK8_0;
                    const int64_t d_offset =
                        storage_rows * static_cast<int64_t>(
                                           ggml_sycl_q8_0_coalesced_row_quants_bytes(static_cast<int>(blocks_per_row)));
                    get_rows_q8_0_coalesced_sycl(ctx, src0, dst->src[1], dst, layout_base, src1_i32, dst_d, row_offset,
                                                 d_offset, ctx.stream());
                } else {
                    ggml_sycl_get_rows_tracef("launch q8_0 aos: dst=%s rows=%lld ne00=%lld src0=%p src1=%p dst=%p",
                                              dst->name ? dst->name : "?", (long long) n_rows_total,
                                              (long long) src0->ne[0], src0_d, (const void *) src1_i32, dst_d);
                    if (ggml_sycl_getrows_q8_0_opt_enabled()) {
                        get_rows_q8_0_aos_pair_sycl(ctx, src0, dst->src[1], dst, src0_d, src1_i32, dst_d, ctx.stream());
                    } else {
                        get_rows_q8_0_aos_sycl(ctx, src0, dst->src[1], dst, src0_d, src1_i32, dst_d, ctx.stream());
                    }
                }
            }
            break;
        case GGML_TYPE_Q6_K:
            {
                if (layout == GGML_LAYOUT_COALESCED && layout_base) {
                    // Coalesced layout: variable tile decomposition with word-major ordering
                    GGML_SYCL_DEBUG("Calling get_rows_q6_k_coalesced_variable_sycl\n");
                    get_rows_q6_k_coalesced_variable_sycl<float>(ctx, src0, dst->src[1], dst, layout_base, src1_i32,
                                                                 dst_d, row_offset, storage_rows, ctx.stream());
                } else if (layout == GGML_LAYOUT_SOA && layout_base) {
                    // Standard SoA layout: [all ql (n*128)][all qh (n*64)][all scales (n*16)][all d (n*2)]
                    get_rows_q6_k_soa_sycl(ctx, src0, dst->src[1], dst, layout_base, src1_i32, dst_d, row_offset,
                                           storage_rows, ctx.stream());
                } else {
                    // AoS (original) layout - uses specialized kernel due to Q6_K block complexity
                    get_rows_q6_k_aos_sycl(ctx, src0, dst->src[1], dst, src0_d, src1_i32, dst_d, ctx.stream());
                }
            }
            break;
        case GGML_TYPE_Q4_K:
            {
                // The kernel reads AoS blocks, the one layout the planner materialises for Q4_K. supports_op
                // declines any other (type, layout) pair before placement routes it, so this is a backstop that
                // should never run; it refuses rather than decode reordered bytes as AoS blocks.
                if (!ggml_sycl_get_rows_layout_supported(GGML_TYPE_Q4_K, layout)) {
                    GGML_LOG_ERROR("%s: Q4_K GET_ROWS has no kernel for layout %d (tensor %s)\n", __func__,
                                   (int) layout, src0->name ? src0->name : "?");
                    GGML_ABORT("fatal error");
                }
                get_rows_q4_k_aos_sycl(ctx, src0, dst->src[1], dst, src0_d, src1_i32, dst_d, ctx.stream());
            }
            break;
        default:
            // TODO: other k-quants (Q2_K, Q3_K, Q5_K)
            GGML_LOG_ERROR("%s: unsupported type: %s\n", __func__, ggml_type_name(dst->src[0]->type));
            GGML_ABORT("fatal error");
    }

    if (staged_indices_handle.valid()) {
        staged_indices_publish_ticket.mark_submitted(*ctx.stream());
        sycl::event done = ggml_sycl_get_rows_profile_marker<ggml_sycl_get_rows_marker_kernel>(
            *ctx.stream(), {}, "sycl.get_rows.marker", "role=get_rows;kind=marker;path=indices_release");
        staged_indices_publish_ticket.commit(std::move(done));
    }

    // DEBUG: Check output after kernel for token embedding batch=1
    // Controlled by GGML_SYCL_TP_DEBUG environment variable
    static int getrows_out_dbg = 0;
    bool       is_tok_embd_out = dst->src[0]->name && strstr(dst->src[0]->name, "token_embd");
    int64_t    n_rows_out      = dst->src[1]->ne[0];
    if (g_ggml_sycl_tp_debug && is_tok_embd_out && n_rows_out == 1 && getrows_out_dbg++ < 5) {
        ctx.stream()->wait();
        float        out_vals[8] = {};
        const size_t out_bytes   = std::min((size_t) 8 * sizeof(float), dst->ne[0] * sizeof(float));
        ggml_sycl_get_rows_debug_copy_to_host(ctx, out_vals, dst_d, out_bytes);

        // Check for zeros
        int zero_count = 0;
        for (int i = 0; i < 8; i++) {
            if (out_vals[i] == 0.0f) {
                zero_count++;
            }
        }

        fprintf(stderr,
                "TP DEBUG GET_ROWS tok_embd OUTPUT batch=1: device=%d, "
                "dst[0..7]=%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f zeros=%d/8\n",
                device, out_vals[0], out_vals[1], out_vals[2], out_vals[3], out_vals[4], out_vals[5], out_vals[6],
                out_vals[7], zero_count);
    }

    // Optional numeric spot-check for AoS Q4_0 GET_ROWS correctness.
    // Enable with GGML_SYCL_GET_ROWS_COMPARE=1 and optionally filter by name with
    // GGML_SYCL_GET_ROWS_COMPARE_TENSOR=<substring>.
    static int compare_enabled = -1;
    if (compare_enabled < 0) {
        const char * env = std::getenv("GGML_SYCL_GET_ROWS_COMPARE");
        compare_enabled  = (env && std::atoi(env) != 0) ? 1 : 0;
    }
    if (compare_enabled && layout == GGML_LAYOUT_AOS && src0->type == GGML_TYPE_Q4_0 && src0_d && src1_i32 && dst_d) {
        const char * tensor_filter = std::getenv("GGML_SYCL_GET_ROWS_COMPARE_TENSOR");
        const bool   filter_ok = !tensor_filter || (src0->name && std::strstr(src0->name, tensor_filter) != nullptr);
        static std::atomic<int> compare_remaining{ 1 };
        if (filter_ok) {
            const int remaining = compare_remaining.fetch_sub(1);
            if (remaining > 0) {
                ctx.stream()->wait();

                const int64_t sample_rows = std::min<int64_t>(n_rows_total, 2);
                const int64_t sample_cols = std::min<int64_t>(dst->ne[0], 64);
                if (sample_rows > 0 && sample_cols > 0) {
                    std::vector<int32_t> indices_host(static_cast<size_t>(n_rows_total));
                    ggml_sycl_get_rows_debug_copy_to_host(ctx, indices_host.data(), src1_i32,
                                                          n_rows_total * sizeof(int32_t));

                    const int64_t ncols          = src0->ne[0];
                    const size_t  row_size       = ggml_row_size(src0->type, ncols);
                    const int64_t blocks_per_row = ncols / QK4_0;

                    std::vector<float> out_host(static_cast<size_t>(sample_rows * sample_cols), 0.0f);
                    for (int64_t r = 0; r < sample_rows; ++r) {
                        const size_t dst_offset = static_cast<size_t>(r) * (dst->nb[1] / sizeof(float));
                        ggml_sycl_get_rows_debug_copy_to_host(ctx, &out_host[static_cast<size_t>(r * sample_cols)],
                                                              dst_d + dst_offset,
                                                              static_cast<size_t>(sample_cols) * sizeof(float));
                    }

                    float max_abs_err = 0.0f;
                    for (int64_t r = 0; r < sample_rows; ++r) {
                        const int32_t row_idx = indices_host[static_cast<size_t>(r)];
                        if (row_idx < 0 || row_idx >= storage_rows) {
                            continue;
                        }
                        const uint8_t * row_ptr =
                            static_cast<const uint8_t *>(src0_d) + static_cast<size_t>(row_idx) * src0->nb[1];
                        std::vector<uint8_t> row_host(row_size);
                        ggml_sycl_get_rows_debug_copy_to_host(ctx, row_host.data(), row_ptr, row_size);
                        const auto * row_blocks = reinterpret_cast<const block_q4_0 *>(row_host.data());

                        for (int64_t c = 0; c < sample_cols; ++c) {
                            const int64_t      block_idx    = c / QK4_0;
                            const int          idx_in_block = static_cast<int>(c % QK4_0);
                            const block_q4_0 & block        = row_blocks[block_idx];
                            const float        d            = static_cast<float>(block.d);
                            const int          qs_val       = (idx_in_block < 16) ? (block.qs[idx_in_block] & 0x0F) :
                                                                                    (block.qs[idx_in_block - 16] >> 4);
                            const float        ref          = static_cast<float>(qs_val - 8) * d;
                            const float        got          = out_host[static_cast<size_t>(r * sample_cols + c)];
                            max_abs_err                     = std::max(max_abs_err, std::fabs(got - ref));
                        }
                    }

                    GGML_LOG_INFO("[GET_ROWS-COMPARE] tensor=%s rows=%lld cols=%lld max_abs_err=%.6g\n",
                                  src0->name ? src0->name : "unknown", (long long) sample_rows, (long long) sample_cols,
                                  max_abs_err);
                }
            }
        }
    }
}

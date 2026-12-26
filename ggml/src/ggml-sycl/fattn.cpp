//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#include "fattn.hpp"

#include "common.hpp"
#include "e2e-profile.hpp"
#include "fattn-causal-tile.hpp"
#include "fattn-debug.hpp"
#include "fattn-dpas.hpp"
#include "fattn-esimd-f16.hpp"
#include "fattn-mma.hpp"
#include "fattn-onednn.hpp"
#include "fattn-qsa-rows-kernel.hpp"
#include "fattn-tile-f16.hpp"
#include "fattn-tile.hpp"
#include "fattn-v2-esimd.hpp"
#include "fattn-v2-partition.hpp"
#include "fattn-vec-f16.hpp"
#include "fattn-vec.hpp"
#include "fattn-xmx-f16-v2.hpp"
#include "fattn-xmx-f16.hpp"
#include "gpu-arch.hpp"
#include "kv-cache-quant.hpp"
#include "l144i-probe.hpp"
#include "mem-ops.hpp"
#include "sycl-kernel-profiler.hpp"
#include "sycl-profiling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#if defined(GGML_SYCL_PRIVATE_TESTING)
// The test hooks reach a backend's context through the backend struct.
#    include "ggml-backend-impl.h"
#endif

// Non-inline forwarder — ggml-sycl.cpp's ~ggml_backend_sycl_context() calls this
// without including fattn-xmx-f16-v2.hpp (which drags the SYCL matrix extension).
void ggml_sycl_fattn_xmx_v2_cache_destroy(void * ptr) {
    fattn_xmx_v2_cache_destroy_inline(ptr);
}

static_assert(GGML_SYCL_FATTN_XMX_PACKED_K_D == 64, "Packed-K materializer currently supports D=64 decode K");
static_assert(GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS == XMX_V2_DECODE_BATCH_KV,
              "Packed-K materializer block size must match XMX-v2 decode");
static_assert(GGML_SYCL_FATTN_XMX_PACKED_K_TN == XMX_V2_DECODE_TN,
              "Packed-K materializer N stride must match XMX-v2 decode");
static_assert(GGML_SYCL_FATTN_XMX_PACKED_K_ACTIVE_LANES == XMX_V2_DECODE_ACTIVE_LANES,
              "Packed-K materializer lane compaction must match XMX-v2 decode");
static_assert(GGML_SYCL_FATTN_XMX_PACKED_K_HALFS_PER_BLOCK == fattn_v2_decode_gqa_slm<64>::K_PACKED_ELEMS,
              "Packed-K materializer byte count must match the proven ext_intel_packed ABI");

#if defined(GGML_SYCL_PRIVATE_TESTING)
static std::atomic<uint64_t> g_packed_k_profile_error_after_submit_count{ 0 };

void ggml_sycl_fattn_xmx_test_profile_error_after_submit(const char * checkpoint) {
    const char * selected = std::getenv("GGML_SYCL_TEST_PACKED_K_PROFILE_ERROR_AFTER_SUBMIT");
    if (selected != nullptr && checkpoint != nullptr && std::strcmp(selected, checkpoint) == 0) {
        g_packed_k_profile_error_after_submit_count.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc{};
    }
}

uint64_t ggml_sycl_fattn_xmx_test_profile_error_after_submit_count() {
    return g_packed_k_profile_error_after_submit_count.load(std::memory_order_relaxed);
}

void ggml_sycl_fattn_xmx_test_failpoint(const char * checkpoint) {
    const char * selected = std::getenv("GGML_SYCL_TEST_PACKED_K_FAIL_AFTER");
    if (selected != nullptr && checkpoint != nullptr && std::strcmp(selected, checkpoint) == 0) {
        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "packed-K partial-submit test failpoint");
    }
}
#endif

ggml_sycl_fattn_xmx_packed_k::~ggml_sycl_fattn_xmx_packed_k() {
    reset();
}

ggml_sycl_fattn_xmx_packed_k::ggml_sycl_fattn_xmx_packed_k(ggml_sycl_fattn_xmx_packed_k && other) noexcept {
    *this = std::move(other);
}

ggml_sycl_fattn_xmx_packed_k & ggml_sycl_fattn_xmx_packed_k::operator=(ggml_sycl_fattn_xmx_packed_k && other) noexcept {
    if (this == &other) {
        return *this;
    }
    reset();

    handle      = std::move(other.handle);
    ready_event = std::move(other.ready_event);
    ptr         = other.ptr;
    device      = other.device;
    D           = other.D;
    n_kv        = other.n_kv;
    H_kv        = other.H_kv;
    batch       = other.batch;
    n_blocks    = other.n_blocks;
    total_bytes = other.total_bytes;

    other.handle      = {};
    other.ready_event = {};
    other.ptr         = nullptr;
    other.device      = -1;
    other.D           = 0;
    other.n_kv        = 0;
    other.H_kv        = 0;
    other.batch       = 0;
    other.n_blocks    = 0;
    other.total_bytes = 0;
    return *this;
}

void ggml_sycl_fattn_xmx_packed_k::reset() {
    if (handle.valid()) {
        try {
            ready_event.wait();
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("[SYCL] packed-K materializer event wait failed before free: %s\n", e.what());
        }
    }

    handle      = {};
    ready_event = {};
    ptr         = nullptr;
    device      = -1;
    D           = 0;
    n_kv        = 0;
    H_kv        = 0;
    batch       = 0;
    n_blocks    = 0;
    total_bytes = 0;
}

namespace {

struct ggml_sycl_fattn_xmx_packed_k_sidecar_entry {
    const void *                 k_base  = nullptr;
    size_t                       k_bytes = 0;
    ggml_sycl::mem_handle        k_handle{};
    size_t                       k_handle_hash = 0;
    ggml_sycl_fattn_xmx_packed_k packed;
};

std::mutex                                                               g_packed_k_sidecar_mutex;
std::vector<std::unique_ptr<ggml_sycl_fattn_xmx_packed_k_sidecar_entry>> g_packed_k_sidecars;

// The FA environment knobs, each read once per process (llama.cpp-5tdy). They
// are plain functions, not statics inside the templated dispatcher, so every
// instantiation of ggml_sycl_flash_attn_ext_dispatch_ncols and the sidecar
// check share one read. The dispatcher runs for every attention op and the
// sidecar check for every K-cache set_rows.

// GGML_SYCL_FA_FORCE_PATH, or nullptr when unset. The value is copied, so a
// later setenv cannot leave the returned pointer dangling.
static const char * ggml_sycl_fattn_force_path() {
    static const std::pair<bool, std::string> force_path = [] {
        const char * env = std::getenv("GGML_SYCL_FA_FORCE_PATH");
        return std::make_pair(env != nullptr, std::string(env ? env : ""));
    }();
    return force_path.first ? force_path.second.c_str() : nullptr;
}

static bool ggml_sycl_fattn_dispatch_debug_env() {
    static const bool enabled = std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG") != nullptr;
    return enabled;
}

static int ggml_sycl_fattn_dispatch_debug_limit() {
    static const int limit = [] {
        const char * env = std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT");
        return env ? std::atoi(env) : 32;
    }();
    return limit;
}

static bool ggml_sycl_fattn_xmx_sidecar_enabled() {
    static const bool enabled = [] {
        if (std::getenv("GGML_SYCL_PACKED_K_SIDECAR") != nullptr) {
            return true;
        }
        const char * force = ggml_sycl_fattn_force_path();
        return force && std::strstr(force, "split-packed") != nullptr;
    }();
    return enabled;
}

// Prefix-only on purpose: tagged caches such as "cache_idx_k_l<N>" are excluded because the sidecar is scoped to
// the main attention K cache.
static bool ggml_sycl_fattn_xmx_is_cache_k_tensor(const ggml_tensor * tensor) {
    return tensor && strncmp(tensor->name, "cache_k_l", 9) == 0;
}

static const ggml_tensor * ggml_sycl_fattn_xmx_root_tensor(const ggml_tensor * tensor, size_t * view_offs) {
    if (view_offs) {
        *view_offs = tensor && tensor->view_src ? tensor->view_offs : 0;
    }
    if (!tensor) {
        return nullptr;
    }
    const ggml_tensor * root = tensor;
    while (root->view_src) {
        root = root->view_src;
    }
    return root;
}

static ggml_sycl::mem_handle ggml_sycl_fattn_xmx_root_data_handle(const ggml_tensor * root, int target_device) {
    if (!root || target_device < 0) {
        return {};
    }
    if (root->extra != nullptr && target_device < GGML_SYCL_MAX_DEVICES) {
        auto *       extra = static_cast<ggml_tensor_extra_gpu *>(root->extra);
        const auto & h     = extra->data_handle[target_device];
        if (h.is_weight()) {
            return {};
        }
        auto r = h.resolve(target_device);
        if (r) {
            return ggml_sycl::mem_handle::from_chunk_ptr(r.ptr, target_device, r.layout, r.on_device);
        }
    }
    if (root->data == nullptr) {
        return {};
    }
    const auto * info = ggml_sycl::alloc_registry::instance().lookup(root->data);
    if (info && info->type == ggml_sycl::alloc_type::DEVICE) {
        if (info->device_id != target_device) {
            return {};
        }
        return ggml_sycl::mem_handle::from_chunk_ptr(root->data, info->device_id, GGML_LAYOUT_AOS, true);
    }
    if (info && (info->type == ggml_sycl::alloc_type::HOST_PINNED || info->type == ggml_sycl::alloc_type::SHARED)) {
        return ggml_sycl::mem_handle::from_chunk_ptr(root->data, target_device, GGML_LAYOUT_AOS, false);
    }
    return {};
}

static bool ggml_sycl_fattn_xmx_compute_packed_k_bytes(int      n_kv,
                                                       int      H_kv,
                                                       int      batch,
                                                       int *    n_blocks,
                                                       size_t * total_bytes) {
    if (n_blocks) {
        *n_blocks = 0;
    }
    if (total_bytes) {
        *total_bytes = 0;
    }
    if (n_kv <= 0 || H_kv <= 0 || batch <= 0) {
        return false;
    }
    const int    blocks  = ggml_sycl_fattn_xmx_packed_k_n_blocks(n_kv);
    const size_t sbatch  = static_cast<size_t>(batch);
    const size_t sheads  = static_cast<size_t>(H_kv);
    const size_t sblocks = static_cast<size_t>(blocks);
    if (sbatch > std::numeric_limits<size_t>::max() / sheads) {
        return false;
    }
    const size_t batch_heads = sbatch * sheads;
    if (sblocks != 0 && batch_heads > std::numeric_limits<size_t>::max() / sblocks) {
        return false;
    }
    const size_t total_blocks = batch_heads * sblocks;
    if (total_blocks > std::numeric_limits<size_t>::max() / GGML_SYCL_FATTN_XMX_PACKED_K_BYTES_PER_BLOCK) {
        return false;
    }
    if (n_blocks) {
        *n_blocks = blocks;
    }
    if (total_bytes) {
        *total_bytes = total_blocks * GGML_SYCL_FATTN_XMX_PACKED_K_BYTES_PER_BLOCK;
    }
    return true;
}

template <typename TIdx> class fattn_xmx_pack_k_set_rows_kernel;

template <typename TIdx>
static sycl::event ggml_sycl_fattn_xmx_submit_set_rows_update(const ggml_tensor * src0,
                                                              const ggml_tensor * src1,
                                                              const void *        src0_ptr,
                                                              const void *        index_ptr,
                                                              int                 row_offset,
                                                              int                 n_kv,
                                                              int                 H_kv,
                                                              int                 batch,
                                                              int                 n_blocks,
                                                              int                 heads_per_i02,
                                                              sycl::half *        packed_ptr,
                                                              dpct::queue_ptr     stream,
                                                              const sycl::event & set_rows_event,
                                                              const sycl::event & zero_event,
                                                              const sycl::event & previous_sidecar_event,
                                                              bool                add_zero_dep,
                                                              bool                add_prev_dep,
                                                              sycl::event *       accepted_event) {
    const char * src0_base  = static_cast<const char *>(src0_ptr);
    const char * index_base = static_cast<const char *>(index_ptr);

    const int64_t ne00     = src0->ne[0];
    const int64_t ne01     = src0->ne[1];
    const int64_t ne02     = src0->ne[2];
    const int64_t ne03     = src0->ne[3];
    const int64_t idx_ne11 = src1->ne[1] > 0 ? src1->ne[1] : 1;
    const int64_t idx_ne12 = src1->ne[2] > 0 ? src1->ne[2] : 1;

    const int64_t nb01 = src0->nb[1];
    const int64_t nb02 = src0->nb[2];
    const int64_t nb03 = src0->nb[3];
    const int64_t nb10 = src1->nb[0];
    const int64_t nb11 = src1->nb[1];
    const int64_t nb12 = src1->nb[2];

    const int64_t total_elements = ne00 * ne01 * ne02 * ne03;
    constexpr int block_size     = 64;
    const int64_t grid_size      = (total_elements + block_size - 1) / block_size;

    const bool add_set_rows_dep =
        ggml_sycl_should_add_dependency(set_rows_event, GGML_SYCL_READY_QUERY_SITE_FATTN_SET_ROWS);

    ggml_sycl_profile_label profile_label{};
    profile_label.name       = "fattn.xmx_pack_k_set_rows";
    profile_label.category   = "fattn";
    profile_label.queue_kind = "compute";
    profile_label.metadata   = "role=packed_k_set_rows";
    profile_label.device     = ggml_sycl_get_device_id_from_queue(*stream);
    profile_label.bytes      = static_cast<size_t>(total_elements) * sizeof(float);

    const bool profile_enabled = ggml_sycl_kernel_profile_enabled();
    const uint64_t host_submit_begin_us =
        profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now().time_since_epoch())
                                                    .count()) :
                          0;
    const ggml_sycl::sycl_timeline_callsite callsite{
        __builtin_FILE(), __builtin_LINE(), __builtin_FUNCTION()
    };
    sycl::event event = stream->submit([&](sycl::handler & cgh) {
        if (add_set_rows_dep) {
            cgh.depends_on(set_rows_event);
        }
        if (add_zero_dep) {
            cgh.depends_on(zero_event);
        }
        if (add_prev_dep) {
            cgh.depends_on(previous_sidecar_event);
        }
        cgh.parallel_for<fattn_xmx_pack_k_set_rows_kernel<TIdx>>(
            sycl::nd_range<1>(grid_size * block_size, block_size), [=](sycl::nd_item<1> item) {
                const int64_t i = item.get_global_linear_id();
                if (i >= total_elements) {
                    return;
                }

                const int64_t i03 = i / (ne00 * ne01 * ne02);
                const int64_t i02 = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
                const int64_t i01 = (i - i03 * ne00 * ne01 * ne02 - i02 * ne00 * ne01) / ne00;
                const int64_t i00 = i - i03 * ne00 * ne01 * ne02 - i02 * ne00 * ne01 - i01 * ne00;

                const int head =
                    static_cast<int>(i02) * heads_per_i02 + static_cast<int>(i00 / GGML_SYCL_FATTN_XMX_PACKED_K_D);
                const int d = static_cast<int>(i00 % GGML_SYCL_FATTN_XMX_PACKED_K_D);

                if (head >= H_kv || i03 >= batch) {
                    return;
                }

                const int64_t i12      = i03 % idx_ne12;
                const int64_t i11      = i02 % idx_ne11;
                const int64_t i10      = i01;
                const int64_t idx_off  = i10 * nb10 + i11 * nb11 + i12 * nb12;
                const int64_t dst_row  = static_cast<int64_t>(*reinterpret_cast<const TIdx *>(index_base + idx_off));
                const int64_t kv_abs64 = static_cast<int64_t>(row_offset) + dst_row;
                if (kv_abs64 < 0 || kv_abs64 >= n_kv) {
                    return;
                }

                const int kv_abs   = static_cast<int>(kv_abs64);
                const int block    = kv_abs / GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS;
                const int kv_local = kv_abs - block * GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS;
                if (block < 0 || block >= n_blocks) {
                    return;
                }

                const float src_val = *reinterpret_cast<const float *>(
                    src0_base + i01 * nb01 + i02 * nb02 + i03 * nb03 + i00 * static_cast<int64_t>(sizeof(float)));
                const size_t block_base_half =
                    (((static_cast<size_t>(i03) * static_cast<size_t>(H_kv) + static_cast<size_t>(head)) *
                          static_cast<size_t>(n_blocks) +
                      static_cast<size_t>(block)) *
                     GGML_SYCL_FATTN_XMX_PACKED_K_BYTES_PER_BLOCK) /
                    sizeof(sycl::half);
                const size_t elem_off_half = ggml_sycl_fattn_xmx_packed_k_element_offset_half(kv_local, d);
                if (elem_off_half != SIZE_MAX) {
                    packed_ptr[block_base_half + elem_off_half] = sycl::half(src_val);
                }
            });
    });
    // Publish accepted work to the owner before optional bookkeeping can throw.
    if (accepted_event != nullptr) {
        *accepted_event = event;
    }
    const uint64_t host_submit_end_us =
        profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now().time_since_epoch())
                                                    .count()) :
                          0;
    try {
        GGML_SYCL_FATTN_PRIVATE_PROFILE_ERROR("sidecar-update");
        if (profile_enabled) {
            ggml_sycl_kernel_profile_record_event(
                profile_label, event, callsite, host_submit_begin_us, host_submit_end_us);
        }
    } catch (...) {
        GGML_LOG_WARN("[SYCL] packed-K sidecar profiler bookkeeping failed after accepted update submit\n");
    }
    return event;
}

}  // namespace

ggml_sycl_fattn_xmx_packed_k * ggml_sycl_fattn_xmx_find_packed_k_sidecar(const fattn_params & params,
                                                                         int                  target_device) {
    if (params.K == nullptr || target_device < 0 || params.ne10 != GGML_SYCL_FATTN_XMX_PACKED_K_D || params.ne11 <= 0 ||
        params.ne12 <= 0 || params.ne13 <= 0 || !params.K_handle_valid || params.K_view_offs != 0) {
        return nullptr;
    }
    const int n_partitions = ggml_sycl_fattn_xmx_packed_k_n_blocks(params.ne11);

    std::lock_guard<std::mutex> lock(g_packed_k_sidecar_mutex);
    for (const auto & entry : g_packed_k_sidecars) {
        const auto & packed = entry->packed;
        if (entry->k_handle.valid() && entry->k_handle_hash == params.K_handle_hash && packed.device == target_device &&
            packed.D == params.ne10 && packed.n_kv >= params.ne11 && packed.H_kv == params.ne12 &&
            packed.batch == params.ne13 && packed.n_blocks >= n_partitions && packed.handle.valid()) {
            return &entry->packed;
        }
    }
    return nullptr;
}

bool ggml_sycl_fattn_xmx_find_packed_k_sidecar_snapshot(const fattn_params &                       params,
                                                        int                                        target_device,
                                                        ggml_sycl_fattn_xmx_packed_k_snapshot * out) {
    if (out != nullptr) {
        *out = {};
    }
    if (out == nullptr || params.K == nullptr || target_device < 0 || params.ne10 != GGML_SYCL_FATTN_XMX_PACKED_K_D ||
        params.ne11 <= 0 || params.ne12 <= 0 || params.ne13 <= 0 || !params.K_handle_valid || params.K_view_offs != 0) {
        return false;
    }
    const int n_partitions = ggml_sycl_fattn_xmx_packed_k_n_blocks(params.ne11);

    std::lock_guard<std::mutex> lock(g_packed_k_sidecar_mutex);
    for (const auto & entry : g_packed_k_sidecars) {
        const auto & packed = entry->packed;
        if (entry->k_handle.valid() && entry->k_handle_hash == params.K_handle_hash && packed.device == target_device &&
            packed.D == params.ne10 && packed.n_kv >= params.ne11 && packed.H_kv == params.ne12 &&
            packed.batch == params.ne13 && packed.n_blocks >= n_partitions && packed.handle.valid() &&
            packed.ptr != nullptr) {
            out->handle      = packed.handle;
            out->ready_event = packed.ready_event;
            out->ptr         = packed.ptr;
            out->device      = packed.device;
            out->D           = packed.D;
            out->n_kv        = packed.n_kv;
            out->H_kv        = packed.H_kv;
            out->batch       = packed.batch;
            out->n_blocks    = packed.n_blocks;
            out->total_bytes = packed.total_bytes;
            return true;
        }
    }
    return false;
}

bool ggml_sycl_fattn_xmx_update_packed_k_from_set_rows(const ggml_tensor * dst,
                                                       const ggml_tensor * src0,
                                                       const ggml_tensor * src1,
                                                       int                 target_device,
                                                       const void *        src0_ptr,
                                                       const void *        index_ptr,
                                                       dpct::queue_ptr     stream,
                                                       const sycl::event & set_rows_event,
                                                       sycl::event *       out_event) {
    if (out_event) {
        *out_event = {};
    }
    if (!ggml_sycl_fattn_xmx_sidecar_enabled()) {
        return false;
    }
    auto debug_reject = [&](const char * reason, const ggml_tensor * root = nullptr) {
        if (std::getenv("GGML_SYCL_PACKED_K_DEBUG") || std::getenv("GGML_SYCL_FA_DISPATCH_DEBUG")) {
            static std::atomic<int> count{ 0 };
            const int               limit = std::getenv("GGML_SYCL_PACKED_K_DEBUG_LIMIT") ?
                                                std::atoi(std::getenv("GGML_SYCL_PACKED_K_DEBUG_LIMIT")) :
                                                32;
            const int               idx   = count.fetch_add(1, std::memory_order_relaxed);
            if (idx < limit) {
                fprintf(stderr,
                        "[SYCL] packed-K SET_ROWS sidecar reject[%d/%d]: %s dst=%s root=%s "
                        "dst_type=%d src0_type=%d src1_type=%d target=%d\n",
                        idx + 1, limit, reason, dst ? dst->name : "(null)", root ? root->name : "(null)",
                        dst ? (int) dst->type : -1, src0 ? (int) src0->type : -1, src1 ? (int) src1->type : -1,
                        target_device);
            }
        }
        return false;
    };
    if (!dst || !src0 || !src1 || !src0_ptr || !index_ptr || !stream || target_device < 0) {
        return debug_reject("missing-input");
    }
    if (dst->type != GGML_TYPE_F16 || src0->type != GGML_TYPE_F32 ||
        (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32)) {
        return debug_reject("unsupported-types");
    }

    size_t              view_offs = 0;
    const ggml_tensor * root      = ggml_sycl_fattn_xmx_root_tensor(dst, &view_offs);
    if (!ggml_sycl_fattn_xmx_is_cache_k_tensor(root) || root->type != GGML_TYPE_F16 || src0->ne[0] <= 0 ||
        src0->ne[0] % GGML_SYCL_FATTN_XMX_PACKED_K_D != 0 || dst->ne[0] != src0->ne[0] || dst->ne[1] <= 0 ||
        src0->ne[2] <= 0 || dst->ne[3] <= 0) {
        return debug_reject("not-cache-k-d64", root);
    }

    const int heads_per_i02 = static_cast<int>(src0->ne[0] / GGML_SYCL_FATTN_XMX_PACKED_K_D);
    const int packed_H_kv   = static_cast<int>(src0->ne[2]) * heads_per_i02;
    if (packed_H_kv <= 0 || src0->ne[3] > dst->ne[3]) {
        return debug_reject("src-shape-exceeds-k-cache", root);
    }

    int row_offset = 0;
    if (root != dst) {
        if (root->nb[1] <= 0 || view_offs % static_cast<size_t>(root->nb[1]) != 0) {
            return debug_reject("bad-view-row-alignment", root);
        }
        row_offset = static_cast<int>(view_offs / static_cast<size_t>(root->nb[1]));
        if (row_offset < 0 || row_offset >= dst->ne[1]) {
            return debug_reject("bad-view-row-offset", root);
        }
    }

    const auto * info = ggml_sycl::alloc_registry::instance().lookup(root->data);
    if (!info || info->type != ggml_sycl::alloc_type::DEVICE || info->device_id != target_device) {
        return debug_reject("k-cache-not-device-resident", root);
    }
    ggml_sycl::mem_handle root_handle = ggml_sycl_fattn_xmx_root_data_handle(root, target_device);
    if (!root_handle.valid()) {
        return debug_reject("missing-k-cache-handle", root);
    }
    const size_t root_handle_hash = root_handle.stable_identity_hash();

    const int n_kv        = static_cast<int>(dst->ne[1]);
    const int H_kv        = packed_H_kv;
    const int batch       = static_cast<int>(dst->ne[3]);
    int       n_blocks    = 0;
    size_t    total_bytes = 0;
    if (!ggml_sycl_fattn_xmx_compute_packed_k_bytes(n_kv, H_kv, batch, &n_blocks, &total_bytes)) {
        return debug_reject("packed-size-overflow", root);
    }

    ggml_sycl_fattn_xmx_packed_k_sidecar_entry * entry = nullptr;
    sycl::event                                  zero_event;
    bool                                         add_zero_dep = false;
    bool                                         add_prev_dep = false;
    {
        std::lock_guard<std::mutex> lock(g_packed_k_sidecar_mutex);
        for (const auto & candidate : g_packed_k_sidecars) {
            if (candidate->k_handle.valid() && candidate->k_handle_hash == root_handle_hash &&
                candidate->packed.device == target_device) {
                entry = candidate.get();
                break;
            }
        }
        if (entry == nullptr) {
            auto owned           = std::make_unique<ggml_sycl_fattn_xmx_packed_k_sidecar_entry>();
            owned->k_base        = root->data;
            owned->k_bytes       = ggml_nbytes(root);
            owned->k_handle      = root_handle;
            owned->k_handle_hash = root_handle_hash;
            entry                = owned.get();
            g_packed_k_sidecars.push_back(std::move(owned));
        }
        entry->k_base        = root->data;
        entry->k_bytes       = ggml_nbytes(root);
        entry->k_handle      = root_handle;
        entry->k_handle_hash = root_handle_hash;

        ggml_sycl_fattn_xmx_packed_k & packed = entry->packed;
        const bool reuse_alloc = packed.handle.valid() && packed.ptr != nullptr && packed.device == target_device &&
                                 packed.D == GGML_SYCL_FATTN_XMX_PACKED_K_D && packed.H_kv == H_kv &&
                                 packed.batch == batch && packed.n_kv >= n_kv && packed.n_blocks >= n_blocks &&
                                 packed.total_bytes >= total_bytes;
        if (!reuse_alloc) {
            ggml_sycl::alloc_request req{};
            req.queue                               = stream;
            req.device                              = target_device;
            req.size                                = total_bytes;
            req.intent.role                         = ggml_sycl::alloc_role::KV;
            req.intent.category                     = ggml_sycl::runtime_category::KV_CACHE;
            req.intent.cohort_id                    = "fattn_xmx_packed_k_sidecar";
            req.intent.constraints.must_device      = true;
            req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::KV;
            ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
            if (!allocation || allocation.owner.metadata().tier != ggml_sycl::alloc_tier::DEVICE_VRAM) {
                return debug_reject("sidecar-alloc-failed", root);
            }
            ggml_sycl::mem_handle handle =
                ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
            const auto resolved = handle.resolve(target_device);
            if (!resolved.ptr || !resolved.on_device) {
                return debug_reject("sidecar-handle-invalid", root);
            }
            packed.reset();
            packed.handle = std::move(handle);
            packed.ptr    = resolved.ptr;
            try {
                GGML_SYCL_FATTN_PRIVATE_FAILPOINT("sidecar-before-initial-fill");
                zero_event = ggml_sycl::mem_fill_async(packed.handle, 0, total_bytes, *stream);
            } catch (const sycl::exception & e) {
                GGML_LOG_WARN("[SYCL] packed-K sidecar initial fill submit failed: %s\n", e.what());
                for (auto it = g_packed_k_sidecars.begin(); it != g_packed_k_sidecars.end(); ++it) {
                    if (it->get() == entry) {
                        g_packed_k_sidecars.erase(it);
                        break;
                    }
                }
                return false;
            }
            packed.ready_event = zero_event;

            // Publish every field used by retry lookup/reuse before the injected throw. The ready-event checkpoint
            // remains immediately adjacent to the accepted fill, so retry can safely depend on and reuse this owner.
            packed.device      = target_device;
            packed.D           = GGML_SYCL_FATTN_XMX_PACKED_K_D;
            packed.n_kv        = n_kv;
            packed.H_kv        = H_kv;
            packed.batch       = batch;
            packed.n_blocks    = n_blocks;
            packed.total_bytes = total_bytes;
            GGML_SYCL_FATTN_PRIVATE_FAILPOINT("sidecar-zero-to-update");
            add_zero_dep = ggml_sycl_should_add_dependency(zero_event, GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_ZERO);
        } else {
            try {
                add_prev_dep =
                    ggml_sycl_should_add_dependency(packed.ready_event, GGML_SYCL_READY_QUERY_SITE_FATTN_PACKED_PREV);
            } catch (...) {
                add_prev_dep = true;
            }
        }

        packed.device      = target_device;
        packed.D           = GGML_SYCL_FATTN_XMX_PACKED_K_D;
        packed.n_kv        = n_kv;
        packed.H_kv        = H_kv;
        packed.batch       = batch;
        packed.n_blocks    = n_blocks;
        packed.total_bytes = std::max(packed.total_bytes, total_bytes);

        try {
            sycl::event update_event =
                src1->type == GGML_TYPE_I64 ?
                    ggml_sycl_fattn_xmx_submit_set_rows_update<int64_t>(
                        src0, src1, src0_ptr, index_ptr, row_offset, n_kv, H_kv, batch, n_blocks, heads_per_i02,
                        static_cast<sycl::half *>(packed.ptr), stream, set_rows_event, zero_event, packed.ready_event,
                        add_zero_dep, add_prev_dep, &packed.ready_event) :
                    ggml_sycl_fattn_xmx_submit_set_rows_update<int32_t>(
                        src0, src1, src0_ptr, index_ptr, row_offset, n_kv, H_kv, batch, n_blocks, heads_per_i02,
                        static_cast<sycl::half *>(packed.ptr), stream, set_rows_event, zero_event, packed.ready_event,
                        add_zero_dep, add_prev_dep, &packed.ready_event);
            try {
                if (ggml_sycl::e2e_tg_profile_enabled()) {
                    ggml_sycl::e2e_tg_profile_record(ggml_sycl::e2e_tg_stage::KV, "packed_k_sidecar", 0.0, 0.0,
                                                     total_bytes, 1);
                }
            } catch (...) {
                GGML_LOG_WARN("[SYCL] packed-K sidecar E2E bookkeeping failed after accepted update submit\n");
            }
            if (out_event) {
                *out_event = update_event;
            }
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("[SYCL] packed-K SET_ROWS sidecar update submit failed: %s\n", e.what());
            if (!reuse_alloc) {
                packed.reset();
            }
            return false;
        }
    }

    return true;
}

void ggml_sycl_fattn_xmx_unregister_packed_k_range(const void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return;
    }
    const uintptr_t             begin = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(g_packed_k_sidecar_mutex);
    auto                        it = g_packed_k_sidecars.begin();
    while (it != g_packed_k_sidecars.end()) {
        const uintptr_t k = reinterpret_cast<uintptr_t>((*it)->k_base);
        if (ggml_sycl_fattn_xmx_range_contains_address(begin, size, k)) {
            it = g_packed_k_sidecars.erase(it);
        } else {
            ++it;
        }
    }
}

// Kernel names for VTune profiling
class fattn_v2_fill_block_table_kernel;
class fattn_v2_fill_block_table_runtime_kernel;
class fattn_v2_fill_seq_lens_kernel;

// =============================================================================
// V2 Partitioned Attention Compile-Time Switch
// =============================================================================
// When enabled (1), V2 multi-partition algorithm is available for sequences > 512
// When disabled (0), always uses standard XMX flash attention
// Can also be set via cmake: -DGGML_SYCL_FA_V2_ENABLED=OFF
//
// NOTE: V2 kernel now uses stride-based addressing (nb11, nb12, nb21, nb22)
// matching the XMX kernel pattern for compatibility with llama.cpp's KV cache layout.
#ifndef GGML_SYCL_FA_V2_ENABLED
#    define GGML_SYCL_FA_V2_ENABLED 1  // Enabled: stride-based addressing implemented
#endif

// =============================================================================
// Paged Attention V2 Configuration
// =============================================================================
// V2 uses multi-partition algorithm for long sequences (>512 tokens)
// This enables O(n) memory complexity for O(n²) attention
//
// Enable with environment variable: GGML_SYCL_PAGED_V2=1
//
// V2 modes:
// 1. With paged KV layout: Uses actual block tables for logical->physical mapping
// 2. With contiguous KV layout (auto-V2): Generates identity block table with block_size=1
//
// Auto-V2 allows V2 partitioning benefits without requiring paged KV cache changes

#if GGML_SYCL_FA_V2_ENABLED

static bool g_sycl_paged_v2_enabled     = false;
static bool g_sycl_paged_v2_initialized = false;

// Live operand-staging slots, over every backend context: the allocations the slots hold. An allocation a slot gave up
// leaves the count when it leaves the slot, though the stage or the retention store may hold it a while longer (see
// ggml_sycl_fattn_operand_stage_retire()). The device test reads it through the hooks below.
static std::atomic<int> g_fattn_operand_stage_allocs{ 0 };

#    if defined(GGML_SYCL_PRIVATE_TESTING)
// Set by the device test: the next operand-staging allocation the reserve attempts fails as a full zone would.
static std::atomic<bool> g_fattn_operand_stage_fail_next_alloc{ false };
#    endif

static bool ggml_sycl_fattn_alloc_device_owner(size_t                      bytes,
                                               sycl::queue *               stream,
                                               ggml_sycl::alloc_role       role,
                                               ggml_sycl::runtime_category category,
                                               const char *                cohort_id,
                                               void **                     ptr,
                                               ggml_sycl::mem_handle &     owner) {
    if (!stream || !ptr || bytes == 0) {
        return false;
    }

    ggml_sycl::alloc_request req{};
    req.queue                               = stream;
    req.device                              = ggml_sycl_get_device_id_from_queue(*stream);
    req.size                                = bytes;
    req.intent.role                         = role;
    req.intent.category                     = category;
    req.intent.cohort_id                    = cohort_id;
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;
    req.suppress_failure_log                = true;

    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation || allocation.owner.metadata().tier != ggml_sycl::alloc_tier::DEVICE_VRAM) {
        return false;
    }

    ggml_sycl::mem_handle handle =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const auto resolved = handle.resolve(req.device);
    if (!resolved.ptr || !resolved.on_device) {
        handle = {};
        return false;
    }

    owner = std::move(handle);
    *ptr  = resolved.ptr;
    return true;
}

template <typename T>
static bool ggml_sycl_fattn_alloc_device_owner_t(size_t                      count,
                                                 sycl::queue *               stream,
                                                 ggml_sycl::alloc_role       role,
                                                 ggml_sycl::runtime_category category,
                                                 const char *                cohort_id,
                                                 T *&                        ptr,
                                                 ggml_sycl::mem_handle &     owner) {
    void * raw = nullptr;
    if (!ggml_sycl_fattn_alloc_device_owner(count * sizeof(T), stream, role, category, cohort_id, &raw, owner)) {
        ptr = nullptr;
        return false;
    }
    ptr = static_cast<T *>(raw);
    return true;
}

// Drops the buffer: the handle's destructor is the release, and the cached view goes with it.
template <typename T>
static void ggml_sycl_fattn_release_owner(T *& ptr, size_t & capacity, ggml_sycl::mem_handle & owner) {
    owner    = {};
    ptr      = nullptr;
    capacity = 0;
}

// Drops a buffer of a counted group: `live` goes down when the handle held an allocation, and the handle is reset
// whatever it held.
template <typename T>
static void ggml_sycl_fattn_counted_free(std::atomic<int> &      live,
                                         T *&                    ptr,
                                         size_t &                bytes,
                                         ggml_sycl::mem_handle & owner) {
    if (owner.valid()) {
        live.fetch_sub(1);
    }
    ggml_sycl_fattn_release_owner(ptr, bytes, owner);
}

static void init_paged_v2_config() {
    if (g_sycl_paged_v2_initialized) {
        return;
    }
    g_sycl_paged_v2_initialized = true;

    const char * env = std::getenv("GGML_SYCL_PAGED_V2");
    if (env && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0)) {
        g_sycl_paged_v2_enabled = true;
        fprintf(stderr, "[SYCL] Paged Attention V2 enabled for long sequences (>512 tokens)\n");
        fprintf(stderr, "[SYCL]   Auto-V2 mode: identity block table with block_size=1\n");
    }
}

// =============================================================================
// Auto-V2: identity block table (contiguous KV mode)
// =============================================================================
// When V2 is enabled but paged KV is not active, we generate an identity block
// table where block_table[i] = i and block_size = 1. This allows V2 partitioning
// to work with the existing contiguous 3D KV cache layout. The table, the
// sequence lengths and the partition scratch are the backend context's
// fattn_buffers.v2_auto.
static void ggml_sycl_fattn_v2_auto_free_all(ggml_backend_sycl_context::fattn_v2_auto_buffers & buffers) {
    ggml_sycl_fattn_release_owner(buffers.block_table, buffers.block_table_capacity, buffers.block_table_owner);
    ggml_sycl_fattn_release_owner(buffers.seq_lens, buffers.seq_lens_capacity, buffers.seq_lens_owner);
    ggml_sycl_fattn_release_owner(buffers.temp_buf, buffers.temp_buf_capacity, buffers.temp_buf_owner);
    buffers.alloc_queue = nullptr;
}

// =============================================================================
// llama.cpp-15li2 CRIT-1: per-op staging for FA weight sources (attn_sinks).
// =============================================================================
// GPT-OSS adds a per-layer `attn_sinks` weight tensor
// (src/llama-model.cpp:8082) that flows into FLASH_ATTN_EXT as src[4].  When
// the placement planner puts a GPT-OSS layer's dense weights on host (e.g.
// GGML_SYCL_VRAM_BUDGET_PCT=30), `attn_sinks` is host-resident.  The FA
// dispatch (below) resolves src[4] via ggml_sycl_resolve_tensor_ptr and
// passes the pointer straight to the XMX kernel as `params.sinks`.
//
// Host-pinned USM (sycl::malloc_host, which is what the host arena uses for
// weights) is GPU-addressable via PCIe zero-copy, so the invariant usually
// holds.  But a future change that puts any FA weight source in non-USM
// memory (e.g. a plain malloc fallback) would crash the kernel with a GPU
// page fault, and the layer-plan-based dispatch cannot see it.
//
// The fix: at FA kernel submission time, if any weight-rooted src pointer
// resolves to something other than `sycl::usm::alloc::device`, stage a device
// copy and hand the kernel that copy.  Host-pinned USM (alloc::host) is
// GPU-addressable via PCIe, but the kernel never reads host memory (placement
// decides the executor, ruling 2026-08-16): when the copy cannot be
// allocated, the op refuses by name and graph_compute fails the graph
// (ggml_sycl_fattn_operand_stage_copy()).
//
// Implementation: a reusable device staging slot per operand, owned by the
// backend context (fattn_buffers.operand_stage), so it ends with the context
// and before the model the context ran.  Memcpy happens on the inference
// stream, so it is correctly ordered before the FA kernel that reads it
// (in-order queue) without an explicit barrier.
//
// A slot that grows, or a stage whose stream changes, gives up an allocation
// that commands already submitted may still read: the FA kernel of an earlier
// op, or a replay of a command graph that baked its address.  The slot
// retires it rather than releasing it (ggml_sycl_fattn_operand_stage_retire()),
// and the retention store releases it after a barrier on the queue it was
// allocated on, or, while a graph records on that queue, holds it in the
// graph's sink (ggml_sycl_fattn_operand_stage_publish_retired()).  A graph
// recorded with a slot holds that slot for its life: the staging copy retains
// its destination, and while a graph records, that retention goes to the
// graph's sink.
//
// The slots are allocated in ggml_sycl_fattn_operand_stage_reserve() and
// nowhere else.

// Releases every slot and every retired allocation. Only the context's end calls it, once its queues are drained and
// its executable graph is gone, so no command still reads them.
static void ggml_sycl_fattn_operand_stage_free_all(ggml_backend_sycl_context::fattn_operand_stage & stage) {
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.sinks.dev, stage.sinks.capacity,
                                 stage.sinks.owner);
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.mask.dev, stage.mask.capacity, stage.mask.owner);
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.mask_alt.dev, stage.mask_alt.capacity,
                                 stage.mask_alt.owner);
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.rel_table.dev, stage.rel_table.capacity,
                                 stage.rel_table.owner);
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.rel_q_pos.dev, stage.rel_q_pos.capacity,
                                 stage.rel_q_pos.owner);
    ggml_sycl_fattn_counted_free(g_fattn_operand_stage_allocs, stage.rel_kv_pos.dev, stage.rel_kv_pos.capacity,
                                 stage.rel_kv_pos.owner);
    stage.retired.clear();
    stage.alloc_queue = nullptr;
}

// Takes `slot`'s allocation out of the slot and keeps it in `stage.retired`, with a copy of the queue it was allocated
// on (the stage's alloc_queue): a command submitted there before now may still read it. It leaves the count here, as
// it leaves the slot. The entry's room is made before the handle moves, doubling a full vector, so a failed allocation
// leaves the slot as it was, and the move leaves the slot's handle empty.
static void ggml_sycl_fattn_operand_stage_retire(ggml_backend_sycl_context::fattn_operand_stage &       stage,
                                                 ggml_backend_sycl_context::fattn_operand_stage::slot & slot) {
    if (slot.owner.valid()) {
        if (stage.retired.size() == stage.retired.capacity()) {
            stage.retired.reserve(std::max<size_t>(8, 2 * stage.retired.capacity()));
        }
        stage.retired.push_back({ std::move(slot.owner), *stage.alloc_queue });
        g_fattn_operand_stage_allocs.fetch_sub(1);
    }
    slot.dev      = nullptr;
    slot.capacity = 0;
}

static void ggml_sycl_fattn_operand_stage_retire_all(ggml_backend_sycl_context::fattn_operand_stage & stage) {
    ggml_sycl_fattn_operand_stage_retire(stage, stage.sinks);
    ggml_sycl_fattn_operand_stage_retire(stage, stage.mask);
    ggml_sycl_fattn_operand_stage_retire(stage, stage.mask_alt);
    stage.mask_reuse[0] = stage.mask_reuse[1] = {};
    ggml_sycl_fattn_operand_stage_retire(stage, stage.rel_table);
    ggml_sycl_fattn_operand_stage_retire(stage, stage.rel_q_pos);
    ggml_sycl_fattn_operand_stage_retire(stage, stage.rel_kv_pos);
}

// Hands the retired allocations to the retention store. Outside a recording the store releases one once a barrier
// submitted now on its queue has completed. A barrier with no wait list completes after every command submitted to its
// queue before it, in-order queue or not: the staging copies into the slot, the FA kernels that read it, and the runs
// of a command graph that baked its address. So the allocation outlives its last reader, and no host thread waits.
//
// While a command graph records, a barrier would be a node of that graph, and its event could not be waited; and while
// this thread records, the store routes every handle it is given to the recording's sink, which holds it for the
// graph's life. So an allocation is handed on only when its queue and this thread agree:
//   - neither records: a barrier on the queue, as above;
//   - both record (a recorder's own queue): to the sink, with no barrier. Its readers are the recording's nodes, which
//     run when the graph runs, and the commands submitted to the queue before the recording, which run before the
//     graph. A graph that ran is cleared only after a wait for its last run on that queue. A recording that fails drops
//     its sink at once, with no wait: its nodes never ran, and the segment and keyed-slot recorders wait for the queue
//     before they begin (moe_graph_segment_record_drain()), as the whole-graph recorder's input copies do when it has
//     an input to copy (each copy blocks, on an in-order queue), so no earlier command still reads the allocation. The
//     dense range recorder's first recording, the MoE block recorder and a whole-graph recording with no input to copy
//     do not wait first (llama.cpp-9nc0): a failed recording of theirs can release an allocation an earlier command
//     still reads. A reuse on that in-order queue is still ordered after that command; a reuse on another queue is not.
//   - otherwise (another thread records the queue, or this thread records another queue): the allocation stays
//     retired until a later reserve where they agree. A slot left behind by a change of stream at the start of a
//     recording is the one case, and the next reserve that does not record hands it on.
// A graph recorded meanwhile holds the slots it staged into through its sink (ggml_sycl_fattn_operand_stage_copy()).
static void ggml_sycl_fattn_operand_stage_publish_retired(ggml_backend_sycl_context::fattn_operand_stage & stage) {
    const bool recording = ggml_sycl_graph_recording_this_thread();
    // One publication for each run of entries on one queue. The store takes copies of the handles, and a run leaves
    // `retired` only once it is published, so when a submission or a publication throws, every entry not yet handed on
    // is still retired, and a later reserve hands it on.
    for (size_t first = 0; first < stage.retired.size();) {
        sycl::queue queue = stage.retired[first].queue;
        size_t      last  = first + 1;
        while (last < stage.retired.size() && stage.retired[last].queue == queue) {
            ++last;
        }
        const bool both    = recording && g_recording_queue_ptr && queue == *g_recording_queue_ptr;
        const bool neither = !recording && queue.ext_oneapi_get_state() != sycl_ex::queue_state::recording;
        if (!both && !neither) {
            first = last;
            continue;
        }
        std::vector<ggml_sycl::mem_handle> handles;
        handles.reserve(last - first);
        for (size_t i = first; i < last; ++i) {
            handles.push_back(stage.retired[i].owner);
        }
        sycl::event done = recording ? sycl::event{} : queue.ext_oneapi_submit_barrier();
        ggml_sycl::retain_handles_until_event(std::move(handles), std::move(done));
        stage.retired.erase(stage.retired.begin() + first, stage.retired.begin() + last);
    }
}

// Makes `slot` hold at least `bytes` on `stream`. A stream other than the one the stage last allocated on retires
// every slot first. A slot that is too small is allocated again, twice as large, or as large as the request when that
// is more or when twice cannot be had: an operand that grows a little at a time (the rel operands follow n_q and n_kv)
// is then reallocated a logarithmic number of times, and the doubling never turns a request that fits into a refusal.
// The new allocation is made before the old one is retired, so a failure leaves the slot as it was, unless the stream
// changed, which has already retired every slot. Every call then hands the retired allocations on. False when the
// allocation fails.
static bool ggml_sycl_fattn_operand_stage_reserve(ggml_backend_sycl_context::fattn_operand_stage &       stage,
                                                  ggml_backend_sycl_context::fattn_operand_stage::slot & slot,
                                                  size_t                                                 bytes,
                                                  sycl::queue *                                          stream) {
    if (stage.alloc_queue && stage.alloc_queue != stream) {
        ggml_sycl_fattn_operand_stage_retire_all(stage);
    }
    stage.alloc_queue = stream;

    bool fits = bytes <= slot.capacity;
    if (!fits) {
        bool refused = false;
#    if defined(GGML_SYCL_PRIVATE_TESTING)
        refused = g_fattn_operand_stage_fail_next_alloc.exchange(false);
#    endif
        size_t                want = std::max(bytes, slot.capacity <= SIZE_MAX / 2 ? 2 * slot.capacity : bytes);
        void *                dev  = nullptr;
        ggml_sycl::mem_handle owner;
        auto                  alloc = [&](size_t n) {
            return !refused && ggml_sycl_fattn_alloc_device_owner(n, stream, ggml_sycl::alloc_role::STAGING,
                                                                                   ggml_sycl::runtime_category::STAGING,
                                                                                   "fattn_weight_stage", &dev, owner);
        };
        fits = alloc(want);
        if (!fits && !refused && want != bytes) {
            want = bytes;
            fits = alloc(want);
        }
        if (fits) {
            ggml_sycl_fattn_operand_stage_retire(stage, slot);
            slot.owner    = std::move(owner);
            slot.dev      = dev;
            slot.capacity = want;
            g_fattn_operand_stage_allocs.fetch_add(1);
        }
    }
    ggml_sycl_fattn_operand_stage_publish_retired(stage);
    return fits;
}

// Copies `bytes` from `src`, memory that is not device USM, into `slot`, the operand's staging slot in `stage`
// (growing it if needed), on `stream`, and returns the staged pointer. `src_kind` is what the USM query said `src` is
// (host-pinned or unknown); it, `role` and `name` label the log lines.
//
// When the slot cannot be allocated it refuses: it names the operand at ERROR and throws ggml_sycl_fallback_error, and
// graph_compute fails the graph. It never hands back `src`, which the kernel would read across PCIe: no GPU reads of
// host memory, and no other route of the op reads the operand from anywhere else. Earlier ops of the graph have been
// submitted by now, so this is a named failure, not a decline (the rule of ruling R7, 2026-11-24,
// docs/backend/data/inkling2/t21-lead-rulings.md, applied here: a failure after the graph's first submission throws
// with a named reason).
//
// The copy's retention holds `slot.owner` until the copy completes, or, while a command graph records, for the graph's
// life: a graph that baked the slot's address holds the slot.
static const char * ggml_sycl_fattn_operand_stage_copy(ggml_backend_sycl_context::fattn_operand_stage &       stage,
                                                       ggml_backend_sycl_context::fattn_operand_stage::slot & slot,
                                                       const void *                                           src,
                                                       sycl::usm::alloc                                       src_kind,
                                                       size_t                                                 bytes,
                                                       int                                                    device,
                                                       sycl::queue *                                          stream,
                                                       const char *                                           role,
                                                       const char *                                           name) {
    // Stage: grow the slot if needed, then memcpy on the inference stream.
    if (!ggml_sycl_fattn_operand_stage_reserve(stage, slot, bytes, stream)) {
        GGML_LOG_ERROR(
            "[SYCL] fattn operand staging: no device slot of %zu bytes for '%s' (%s), which is not device "
            "USM; the op refuses rather than have the kernel read host memory\n",
            bytes, name, role);
        throw ggml_sycl_fallback_error(
            "FLASH_ATTN_EXT operand staging: no device slot for an operand that is not device USM");
    }

    // In-order queue ensures this memcpy completes before the FA kernel
    // submission that follows.  Tiny copy (attn_sinks is n_head * f32 =
    // 256 B for GPT-OSS 20B), so cost is dominated by submission overhead
    // not bandwidth.
    ggml_sycl::mem_handle src_handle =
        ggml_sycl::mem_handle::from_chunk_ptr(const_cast<void *>(src), device, GGML_LAYOUT_AOS, false);
    (void) ggml_sycl::mem_copy_async(slot.owner, src_handle, bytes, *stream);

    static std::atomic<int> staged_log_left{ 8 };
    if (staged_log_left.fetch_sub(1) > 0) {
        GGML_LOG_INFO("[SYCL] fattn operand staging: '%s' (%s, %zu B) from alloc_kind=%d to device\n", name, role,
                      bytes, static_cast<int>(src_kind));
    }
    return static_cast<const char *>(slot.dev);
}

// Returns a device-addressable pointer for `src` on `stream`.  If the
// resolved pointer is already sycl::usm::alloc::device, returns it as-is.
// Otherwise copies the tensor's bytes into `slot`, the operand's staging
// slot in `stage` (growing it if needed), and returns the staged pointer;
// when the slot cannot be allocated, the copy throws, and this function
// never returns host memory for the kernel to read.
//
// Returns nullptr when `src` does not resolve, and the resolved pointer when
// the tensor has zero bytes, of which the kernel reads none.
static const char * ggml_sycl_fattn_operand_stage_src(ggml_backend_sycl_context::fattn_operand_stage &       stage,
                                                      ggml_backend_sycl_context::fattn_operand_stage::slot & slot,
                                                      const ggml_tensor *                                    src,
                                                      int                                                    device,
                                                      sycl::queue *                                          stream,
                                                      const char *                                           role) {
    if (!src || !stream) {
        return nullptr;
    }
    void * resolved = ggml_sycl_resolve_tensor_ptr(const_cast<ggml_tensor *>(src), device);
    if (!resolved) {
        return nullptr;
    }
    // Fast path: already on device — pass through.
    sycl::usm::alloc alloc_kind = sycl::usm::alloc::unknown;
    try {
        alloc_kind = ggml_sycl_get_alloc_type(resolved);
    } catch (...) {
        // Query failure: treat as unknown; fall through to staging.
    }
    if (alloc_kind == sycl::usm::alloc::device) {
        return static_cast<const char *>(resolved);
    }

    const size_t bytes = static_cast<size_t>(ggml_nbytes(src));
    if (bytes == 0) {
        return static_cast<const char *>(resolved);
    }
    return ggml_sycl_fattn_operand_stage_copy(stage, slot, resolved, alloc_kind, bytes, device, stream, role,
                                              src->name[0] ? src->name : "?");
}

// The FlashAttention mask paths trace under GGML_SYCL_FA_DISPATCH_DEBUG, limited by GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT
// (default 32 lines; raise it to see every op of a prompt). One line per decision, so a log proves which path ran:
//   "[SYCL] fattn: mask staged"  the op copied its mask to the device
//   "[SYCL] fattn: mask reused"  the op reused the copy an earlier op of the same graph_compute made
//   "[SYCL] fattn: causal tile verdict"  the mask was read and judged (causal=1: tiles are allowed)
// and the oneDNN route ends its DIRECT line with "chunks=4 rows=128 tail=128 tiled=1" when it ran the op as tiles.
static std::atomic<uint64_t> g_fattn_mask_staged{ 0 };
static std::atomic<uint64_t> g_fattn_mask_reused{ 0 };

static bool ggml_sycl_fattn_mask_trace() {
    static std::atomic<int> lines{ 0 };
    return ggml_sycl_fattn_dispatch_debug_env() &&
           lines.fetch_add(1, std::memory_order_relaxed) < ggml_sycl_fattn_dispatch_debug_limit();
}

// Stages `mask` into one of the stage's two mask slots, once per distinct mask tensor of one graph_compute instead of
// once per FlashAttention op. The slots own their allocations through the stage's mem_handles, like every other slot.
// A slot is reused only when it was filled in this graph_compute_seq from this tensor and still sits at the address it
// was filled at (a slot that grew or retired has moved). The tensor pointer is a key only inside that one compute: the
// scheduler writes a graph input before the compute that reads it, and nothing in a compute writes it, so the staged
// bytes cannot go stale within one graph_compute; the next compute starts from empty keys. Returns nullptr to decline
// (the caller stages through the single-slot path) while a command graph records, since a recording bakes the address,
// and for a mask that needs no copy (device-resident).
static const char * ggml_sycl_fattn_mask_stage_once(ggml_backend_sycl_context & ctx,
                                                    const ggml_tensor *         mask,
                                                    int                         device,
                                                    sycl::queue *               stream) {
    if (!mask || !stream || ggml_sycl_graph_recording_this_thread()) {
        return nullptr;
    }
    auto & stage = ctx.fattn_buffers.operand_stage;
    ggml_backend_sycl_context::fattn_operand_stage::slot * slots[2] = { &stage.mask, &stage.mask_alt };
    if (stage.mask_seq != ctx.graph_compute_seq) {
        stage.mask_reuse[0] = stage.mask_reuse[1] = {};
        stage.mask_seq                            = ctx.graph_compute_seq;
    }
    int pick = -1;
    for (int i = 0; i < 2; ++i) {
        const auto & e = stage.mask_reuse[i];
        if (e.tensor == mask && slots[i]->dev && e.dev == slots[i]->dev) {
            const uint64_t n = g_fattn_mask_reused.fetch_add(1, std::memory_order_relaxed) + 1;
            if (ggml_sycl_fattn_mask_trace()) {
                fprintf(stderr, "[SYCL] fattn: mask reused mask=%s slot=%d reused=%llu staged=%llu\n", mask->name, i,
                        (unsigned long long) n, (unsigned long long) g_fattn_mask_staged.load());
            }
            return static_cast<const char *>(slots[i]->dev);
        }
        if (pick < 0 && !e.tensor) {
            pick = i;
        }
    }
    if (pick < 0) {
        pick = 0;
    }
    const char * dev = ggml_sycl_fattn_operand_stage_src(stage, *slots[pick], mask, device, stream, "mask");
    if (dev && dev == static_cast<const char *>(slots[pick]->dev)) {
        stage.mask_reuse[pick] = { mask, dev };
        const uint64_t n       = g_fattn_mask_staged.fetch_add(1, std::memory_order_relaxed) + 1;
        if (ggml_sycl_fattn_mask_trace()) {
            fprintf(stderr, "[SYCL] fattn: mask staged mask=%s slot=%d staged=%llu reused=%llu\n", mask->name, pick,
                    (unsigned long long) n, (unsigned long long) g_fattn_mask_reused.load());
        }
    } else {
        stage.mask_reuse[pick] = {};  // device-resident, or no slot: nothing to reuse
    }
    return dev;
}

// Returns the row-tile size the oneDNN route may run this op with, each tile against its own K/V prefix, or 0 to
// decline. The head dimension of Q and V must be the measured one (fattn-causal-tile.hpp). The decision reads the mask:
// it must be host-readable, f16, 512 x 512 and equal bit for bit to the start-0 causal mask (fattn-causal-tile.hpp),
// so a tile of rows [t0, t1) attends the columns [0, t1) only. A mask that cannot
// be read (device-resident) declines: the proof is never assumed. The verdict is kept per mask tensor and
// graph_compute_seq in the stage, never across computes, and nothing is written here. A recording declines.
static int ggml_sycl_fattn_causal_tile_rows(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, int device) {
    if (ggml_sycl_graph_recording_this_thread()) {
        return 0;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!mask || dst->src[4] || !ggml_sycl::fattn_causal_head_dim_ok(Q->ne[0]) ||
        !ggml_sycl::fattn_causal_head_dim_ok(V->ne[0]) || Q->ne[1] != ggml_sycl::FATTN_CAUSAL_ROWS || Q->ne[3] != 1 ||
        K->ne[1] != ggml_sycl::FATTN_CAUSAL_N_KV || K->ne[3] != 1 ||
        !ggml_sycl::fattn_causal_mask_layout_ok(mask->type == GGML_TYPE_F16, mask->ne[0], mask->ne[1], mask->ne[2],
                                                mask->ne[3], mask->nb[0], mask->nb[1])) {
        return 0;
    }
    auto & stage = ctx.fattn_buffers.operand_stage;
    if (stage.causal_seq != ctx.graph_compute_seq) {
        stage.causal_verdicts[0] = stage.causal_verdicts[1] = {};
        stage.causal_next                                   = 0;
        stage.causal_seq                                    = ctx.graph_compute_seq;
    }
    for (const auto & v : stage.causal_verdicts) {
        if (v.tensor == mask) {
            return v.causal ? ggml_sycl::FATTN_CAUSAL_TILE_ROWS : 0;
        }
    }
    bool   causal   = false;
    void * resolved = ggml_sycl_resolve_tensor_ptr(const_cast<ggml_tensor *>(mask), device);
    // The registry does not know the scheduler's input copies, so ask the driver. A pointer it does not know either is
    // readable only when it is the tensor's own data in a host buffer. A null pointer reads as device: not readable.
    const sycl::usm::alloc kind =
        resolved ? ggml_sycl_probe_alloc_type_any_context(resolved) : sycl::usm::alloc::device;
    const bool             readable = kind == sycl::usm::alloc::host ||
                          (kind == sycl::usm::alloc::unknown && resolved == mask->data && mask->buffer &&
                           ggml_backend_buffer_is_host(mask->buffer));
    if (readable) {
        causal = ggml_sycl::fattn_causal_mask_is_start0(static_cast<const uint16_t *>(resolved), mask->nb[1] / 2);
    }
    if (ggml_sycl_fattn_mask_trace()) {
        fprintf(stderr, "[SYCL] fattn: causal tile verdict mask=%s kind=%d readable=%d causal=%d\n", mask->name,
                (int) kind, (int) readable, (int) causal);
    }
    stage.causal_verdicts[stage.causal_next] = { mask, causal };
    stage.causal_next                        = (stage.causal_next + 1) % 2;
    return causal ? ggml_sycl::FATTN_CAUSAL_TILE_ROWS : 0;
}

// Releases every FlashAttention buffer the context owns. The context's destructor calls it once its queues are
// drained and its executable graph is gone, so no queued kernel and no recorded graph still reads them.
void ggml_sycl_fattn_release_context_buffers(ggml_backend_sycl_context & ctx) {
    ggml_sycl_fattn_v2_auto_free_all(ctx.fattn_buffers.v2_auto);
    ggml_sycl_fattn_operand_stage_free_all(ctx.fattn_buffers.operand_stage);
}

#    if defined(GGML_SYCL_PRIVATE_TESTING)
// Test hooks for the counted group (the operand-staging slots): the number of live allocations over every context, a
// way to reserve the group on a context without a graph, and the allocator ids of what the context holds, which tell
// a reused buffer from a reallocated one.
static ggml_backend_sycl_context * ggml_sycl_test_fattn_context(ggml_backend_t backend) {
    return backend ? static_cast<ggml_backend_sycl_context *>(backend->context) : nullptr;
}

// The handles of the six operand-staging slots, in the order the ids and owners hooks report them.
static std::array<const ggml_sycl::mem_handle *, 6> ggml_sycl_test_fattn_operand_stage_owner_ptrs(
    const ggml_backend_sycl_context::fattn_operand_stage & stage) {
    return { &stage.sinks.owner,     &stage.mask.owner,      &stage.mask_alt.owner,
             &stage.rel_table.owner, &stage.rel_q_pos.owner, &stage.rel_kv_pos.owner };
}

static size_t ggml_sycl_test_fattn_owner_ids(const std::array<const ggml_sycl::mem_handle *, 6> & owners,
                                             uint64_t *                                           ids,
                                             size_t                                               capacity) {
    size_t n = 0;
    for (const ggml_sycl::mem_handle * owner : owners) {
        if (ids && n < capacity) {
            ids[n] = owner->identity().allocation_id;
        }
        ++n;
    }
    return n;
}

extern "C" int ggml_sycl_test_fattn_operand_stage_allocs() {
    return g_fattn_operand_stage_allocs.load();
}

// Reserves `bytes` in every operand-staging slot of the context, with no tensor behind them.
extern "C" bool ggml_sycl_test_fattn_operand_stage_touch(ggml_backend_t backend, size_t bytes, sycl::queue * stream) {
    ggml_backend_sycl_context * ctx = ggml_sycl_test_fattn_context(backend);
    if (!ctx) {
        return false;
    }
    auto &        stage  = ctx->fattn_buffers.operand_stage;
    sycl::queue * target = stream ? stream : ctx->stream();
    return ggml_sycl_fattn_operand_stage_reserve(stage, stage.sinks, bytes, target) &&
           ggml_sycl_fattn_operand_stage_reserve(stage, stage.mask, bytes, target) &&
           ggml_sycl_fattn_operand_stage_reserve(stage, stage.mask_alt, bytes, target) &&
           ggml_sycl_fattn_operand_stage_reserve(stage, stage.rel_table, bytes, target) &&
           ggml_sycl_fattn_operand_stage_reserve(stage, stage.rel_q_pos, bytes, target) &&
           ggml_sycl_fattn_operand_stage_reserve(stage, stage.rel_kv_pos, bytes, target);
}

// The queue the context allocates on when a touch names none. The test builds its second queue on this one's device.
extern "C" sycl::queue * ggml_sycl_test_fattn_context_stream(ggml_backend_t backend) {
    ggml_backend_sycl_context * ctx = ggml_sycl_test_fattn_context(backend);
    return ctx ? ctx->stream() : nullptr;
}

// Writes the allocator ids of the operand-staging slots to `ids` (0 for a slot that is not allocated) and returns how
// many slots the group has.
extern "C" size_t ggml_sycl_test_fattn_operand_stage_ids(ggml_backend_t backend, uint64_t * ids, size_t capacity) {
    ggml_backend_sycl_context * ctx = ggml_sycl_test_fattn_context(backend);
    if (!ctx) {
        return 0;
    }
    const auto owners = ggml_sycl_test_fattn_operand_stage_owner_ptrs(ctx->fattn_buffers.operand_stage);
    return ggml_sycl_test_fattn_owner_ids(owners, ids, capacity);
}

// Copies the handles of the operand-staging slots to `out`, in the order the ids hook writes them, and returns how
// many slots the group has. A copy holds the allocation as a slot does, so the test can read its owner's use count
// after the slot has let it go.
extern "C" size_t ggml_sycl_test_fattn_operand_stage_owners(ggml_backend_t          backend,
                                                            ggml_sycl::mem_handle * out,
                                                            size_t                  capacity) {
    ggml_backend_sycl_context * ctx = ggml_sycl_test_fattn_context(backend);
    if (!ctx) {
        return 0;
    }
    const auto owners = ggml_sycl_test_fattn_operand_stage_owner_ptrs(ctx->fattn_buffers.operand_stage);
    for (size_t i = 0; out && i < owners.size() && i < capacity; ++i) {
        out[i] = *owners[i];
    }
    return owners.size();
}

// Makes the next operand-staging allocation fail (`on`), or takes that back.
extern "C" void ggml_sycl_test_fattn_operand_stage_fail_next_alloc(bool on) {
    g_fattn_operand_stage_fail_next_alloc.store(on);
}

// Stages `bytes` of `src`, host memory, through the context's sinks slot on the context's queue, as the op stages an
// operand that is not device USM. Returns 1 with the pointer the kernel would be handed in `*out`, -1 when staging
// refused by name, with the reason in `*reason` (a string literal), or 0 when the backend or an argument is missing.
extern "C" int ggml_sycl_test_fattn_operand_stage_copy(ggml_backend_t backend,
                                                       const void *   src,
                                                       size_t         bytes,
                                                       const void **  out,
                                                       const char **  reason) {
    ggml_backend_sycl_context * ctx = ggml_sycl_test_fattn_context(backend);
    if (!ctx || !src || bytes == 0 || !out || !reason) {
        return 0;
    }
    *out    = nullptr;
    *reason = nullptr;

    auto & stage = ctx->fattn_buffers.operand_stage;
    try {
        *out = ggml_sycl_fattn_operand_stage_copy(stage, stage.sinks, src, sycl::usm::alloc::host, bytes, ctx->device,
                                                  ctx->stream(), "test_operand", "test_operand");
    } catch (const ggml_sycl_fallback_error & error) {
        *reason = error.what();
        return -1;
    }
    return 1;
}
#    endif

// Pre-allocate V2 buffers before SYCL graph recording starts.
// This ensures V2 dispatch works during graph recording (malloc/free forbidden during recording).
// Called from ggml-sycl.cpp before graph recording.
//
// Parameters are estimated from cgraph FLASH_ATTN_EXT ops - we allocate for the maximum
// expected context length found in the graph.
void ggml_sycl_v2_pre_allocate_buffers(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph) {
    // Initialize V2 config if not already done
    init_paged_v2_config();

    // Skip if V2 is not enabled
    if (!g_sycl_paged_v2_enabled) {
        return;
    }

    // Find maximum context length from FLASH_ATTN_EXT ops in graph
    int max_context_len  = 0;
    int max_num_heads    = 0;
    int max_num_kv_heads = 0;
    int max_head_dim     = 0;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        // K tensor has shape [D, n_kv, n_kv_heads] where n_kv is context length
        const ggml_tensor * K = node->src[1];
        if (!K) {
            continue;
        }

        const int ctx_len      = (int) K->ne[1];  // n_kv (current KV cache length)
        const int num_kv_heads = (int) K->ne[2];
        const int head_dim     = (int) K->ne[0];

        // Q tensor has shape [D, n_q, n_heads]
        const ggml_tensor * Q         = node->src[0];
        const int           num_heads = Q ? (int) Q->ne[2] : num_kv_heads;

        if (ctx_len > max_context_len) {
            max_context_len = ctx_len;
        }
        if (num_heads > max_num_heads) {
            max_num_heads = num_heads;
        }
        if (num_kv_heads > max_num_kv_heads) {
            max_num_kv_heads = num_kv_heads;
        }
        if (head_dim > max_head_dim) {
            max_head_dim = head_dim;
        }
    }

    // No FLASH_ATTN_EXT ops found, nothing to pre-allocate
    if (max_context_len == 0) {
        return;
    }

    // Only pre-allocate if context is long enough to use V2
    // V2 threshold is 512 tokens (from should_use_paged_attention_v2)
    if (max_context_len <= 512) {
        return;
    }

    // Calculate buffer sizes for auto-V2 mode
    // For auto-V2: block_size = 1, so max_blocks_per_seq = max_context_len
    const int num_seqs         = 1;  // Decode mode typically has 1 query per sequence
    const int block_table_size = num_seqs * max_context_len;
    const int seq_lens_size    = num_seqs;

    // Calculate temp buffer size
    const size_t temp_size = paged_attention_v2_temp_size(num_seqs, max_num_heads, max_context_len, max_head_dim);

    auto & v2_auto = ctx.fattn_buffers.v2_auto;

    // Pre-allocate block_table if needed
    if (!v2_auto.block_table || v2_auto.alloc_queue != ctx.stream() ||
        v2_auto.block_table_capacity < (size_t) block_table_size) {
        if (v2_auto.block_table) {
            ggml_sycl_fattn_release_owner(v2_auto.block_table, v2_auto.block_table_capacity, v2_auto.block_table_owner);
        }
        if (!ggml_sycl_fattn_alloc_device_owner_t(block_table_size, ctx.stream(), ggml_sycl::alloc_role::GRAPH_TMP,
                                                  ggml_sycl::runtime_category::GRAPH, "fattn_block_table",
                                                  v2_auto.block_table, v2_auto.block_table_owner)) {
            return;
        }
        v2_auto.block_table_capacity = block_table_size;
        GGML_SYCL_DEBUG("[V2-PREALLOC] block_table allocated: %d elements\n", block_table_size);
    }

    // Pre-allocate seq_lens if needed
    if (!v2_auto.seq_lens || v2_auto.alloc_queue != ctx.stream() ||
        v2_auto.seq_lens_capacity < (size_t) seq_lens_size) {
        if (v2_auto.seq_lens) {
            ggml_sycl_fattn_release_owner(v2_auto.seq_lens, v2_auto.seq_lens_capacity, v2_auto.seq_lens_owner);
        }
        if (!ggml_sycl_fattn_alloc_device_owner_t(seq_lens_size, ctx.stream(), ggml_sycl::alloc_role::GRAPH_TMP,
                                                  ggml_sycl::runtime_category::GRAPH, "fattn_seq_lens",
                                                  v2_auto.seq_lens, v2_auto.seq_lens_owner)) {
            return;
        }
        v2_auto.seq_lens_capacity = seq_lens_size;
        GGML_SYCL_DEBUG("[V2-PREALLOC] seq_lens allocated: %d elements\n", seq_lens_size);
    }

    // Pre-allocate temp buffer if needed
    if (!v2_auto.temp_buf || v2_auto.alloc_queue != ctx.stream() || v2_auto.temp_buf_capacity < temp_size) {
        if (v2_auto.temp_buf) {
            ggml_sycl_fattn_release_owner(v2_auto.temp_buf, v2_auto.temp_buf_capacity, v2_auto.temp_buf_owner);
        }
        if (!ggml_sycl_fattn_alloc_device_owner(temp_size, ctx.stream(), ggml_sycl::alloc_role::GRAPH_TMP,
                                                ggml_sycl::runtime_category::GRAPH, "fattn_temp", &v2_auto.temp_buf,
                                                v2_auto.temp_buf_owner)) {
            return;
        }
        v2_auto.temp_buf_capacity = temp_size;
        GGML_SYCL_DEBUG("[V2-PREALLOC] temp_buf allocated: %zu bytes\n", temp_size);
    }

    // Update alloc_queue
    v2_auto.alloc_queue = ctx.stream();

    // Pre-fill identity block table (needed for graph recording)
    // This is a kernel launch, which is fine during graph recording prep
    ggml_sycl_profile_op(*ctx.stream(), "sycl.fattn_setup", [&] {
        return ctx.stream()->parallel_for<class fattn_v2_fill_block_table_kernel>(
            sycl::range<1>(block_table_size), [block_table_ptr = v2_auto.block_table](sycl::id<1> idx) {
                block_table_ptr[idx] = static_cast<int32_t>(idx[0]);
            });
    });

    // Wait for pre-allocation to complete before graph recording starts
    ctx.stream()->wait();

    fprintf(stderr, "[SYCL] V2 buffers pre-allocated for graph recording (ctx=%d, heads=%d, D=%d)\n", max_context_len,
            max_num_heads, max_head_dim);
}

#else   // GGML_SYCL_FA_V2_ENABLED == 0

// Stub when V2 is disabled
void ggml_sycl_v2_pre_allocate_buffers(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph) {
    (void) ctx;
    (void) cgraph;
    // V2 disabled at compile time, nothing to pre-allocate
}

#endif  // GGML_SYCL_FA_V2_ENABLED

// =============================================================================
// ESIMD Flash Attention Configuration
// =============================================================================
// ESIMD uses explicit SIMD operations for potentially better decode performance
// compared to XMX joint_matrix operations.
//
// Enabled by default. Disable with: GGML_SYCL_FA_ESIMD=0

static bool g_sycl_fa_esimd_enabled           = false;
static bool g_sycl_fa_esimd_initialized       = false;
static bool g_sycl_fa_safe_decode_initialized = false;
static bool g_sycl_fa_safe_decode_enabled     = true;
static bool g_sycl_fa_safe_decode_forced      = false;

static void init_fa_esimd_config() {
    if (g_sycl_fa_esimd_initialized) {
        return;
    }
    g_sycl_fa_esimd_initialized = true;

    // ESIMD FA is enabled by default when available (7-8% decode speedup)
    // Disable with GGML_SYCL_FA_ESIMD=0
    const char * env          = std::getenv("GGML_SYCL_FA_ESIMD");
    bool         enable_esimd = true;  // Default to enabled
    if (env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0)) {
        enable_esimd = false;
    }

    if (enable_esimd && fattn_esimd_f16_available()) {
        g_sycl_fa_esimd_enabled = true;
        GGML_SYCL_DEBUG("[SYCL] ESIMD Flash Attention enabled for decode\n");
    }
}

// =============================================================================
// oneDNN graph SDPA path configuration (Phase 3)
// =============================================================================
// Routes eligible models (no sinks, no softcap, f16 KV) through oneDNN graph SDPA.
// Enabled by default. Disable with: GGML_SYCL_FA_ONEDNN=0
#if GGML_SYCL_DNNL
static bool g_sycl_fa_onednn_enabled     = true;
static bool g_sycl_fa_onednn_initialized = false;

static void init_fa_onednn_config() {
    if (g_sycl_fa_onednn_initialized) {
        return;
    }
    g_sycl_fa_onednn_initialized = true;
    const char * env             = std::getenv("GGML_SYCL_FA_ONEDNN");
    if (env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0)) {
        g_sycl_fa_onednn_enabled = false;
        fprintf(stderr, "[SYCL] oneDNN SDPA path disabled (GGML_SYCL_FA_ONEDNN=0)\n");
    }
    // FA_NO_XMX=1 is an ergonomic escape hatch users reach for when XMX
    // produces wrong output (e.g. during an XMX-kernel correctness regression).
    // oneDNN's fused SDPA internally dispatches to DPAS / XMX on Xe2, so
    // leaving it enabled defeats the user's intent. Force-disable oneDNN
    // whenever FA_NO_XMX is set, independent of the FA_ONEDNN gate so the
    // user doesn't have to unset two env vars for one behaviour.
    const char * no_xmx_env = std::getenv("GGML_SYCL_FA_NO_XMX");
    if (g_sycl_fa_onednn_enabled && no_xmx_env && std::atoi(no_xmx_env) != 0) {
        g_sycl_fa_onednn_enabled = false;
        fprintf(stderr, "[SYCL] oneDNN SDPA path disabled (GGML_SYCL_FA_NO_XMX=1 implies oneDNN-off)\n");
    }
}
#endif  // GGML_SYCL_DNNL

static void init_fa_safe_decode_config() {
    if (g_sycl_fa_safe_decode_initialized) {
        return;
    }
    g_sycl_fa_safe_decode_initialized = true;
    const char * env                  = std::getenv("GGML_SYCL_FA_SAFE_DECODE");
    if (env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0)) {
        g_sycl_fa_safe_decode_enabled = false;
    } else if (env && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0)) {
        g_sycl_fa_safe_decode_enabled = true;
        g_sycl_fa_safe_decode_forced  = true;
    }
}

ggml_sycl_fattn_decode_policy ggml_sycl_fattn_fast_decode_policy(const fattn_params & params, int D) {
    if (params.ne01 > 1) {
        return { false, ggml_sycl_fattn_decode_policy_reason::NOT_SINGLE_QUERY };
    }
    if (params.kv_is_fp8) {
        return { false, ggml_sycl_fattn_decode_policy_reason::FP8_KV_UNSUPPORTED };
    }
    // The ESIMD f16 decode kernel implements the stateless attention modifiers
    // directly: attention sinks after the KV loop, optional logit softcap, and
    // ALiBi slope scaling. Keep routing descriptors below conservative because
    // they alter KV addressing or sequence ownership and need separate proof.
    if (params.use_paged_attn || params.use_paged_layout || params.block_table != nullptr ||
        params.seq_lens != nullptr) {
        return { false, ggml_sycl_fattn_decode_policy_reason::PAGED_UNSUPPORTED };
    }
    if (params.n_seqs > 1 || params.seq_q_offsets != nullptr || params.seq_kv_offsets != nullptr) {
        return { false, ggml_sycl_fattn_decode_policy_reason::MULTI_SEQ_UNSUPPORTED };
    }
    if (params.q_seq_ids != nullptr || params.kv_seq_ids != nullptr) {
        return { false, ggml_sycl_fattn_decode_policy_reason::SEQ_IDS_UNSUPPORTED };
    }
    if (params.multi_token_decode || params.q_positions != nullptr) {
        return { false, ggml_sycl_fattn_decode_policy_reason::MULTI_TOKEN_DECODE_UNSUPPORTED };
    }
    if (!fattn_vec_supports_head_dim(D)) {
        return { false, ggml_sycl_fattn_decode_policy_reason::HEAD_DIM_UNSUPPORTED };
    }
    if (params.ne12 <= 0 || params.ne02 <= 0 || params.ne02 % params.ne12 != 0) {
        return { false, ggml_sycl_fattn_decode_policy_reason::HEAD_RATIO_UNSUPPORTED };
    }
    if (params.Q_type != GGML_TYPE_F16 && params.Q_type != GGML_TYPE_F32) {
        return { false, ggml_sycl_fattn_decode_policy_reason::Q_TYPE_UNSUPPORTED };
    }
    if (params.K_type != GGML_TYPE_F16) {
        return { false, ggml_sycl_fattn_decode_policy_reason::K_TYPE_UNSUPPORTED };
    }
    if (params.V_type != GGML_TYPE_F16) {
        return { false, ggml_sycl_fattn_decode_policy_reason::V_TYPE_UNSUPPORTED };
    }
    return { true, ggml_sycl_fattn_decode_policy_reason::OK };
}

static ggml_sycl_fattn_xmx_decode_kv_layout_plan ggml_sycl_fattn_xmx_decode_kv_reject(
    const fattn_params &                        params,
    int                                         D,
    ggml_sycl_fattn_xmx_decode_kv_layout_reason reason) {
    return {
        ggml_sycl_fattn_xmx_decode_kv_layout_kind::REJECT, reason, D, params.ne02, params.ne12, 0, 0, 0, 0, 0, 0, 0, 0
    };
}

ggml_sycl_fattn_xmx_decode_kv_layout_plan ggml_sycl_fattn_xmx_decode_kv_layout_plan_from_caps(
    const fattn_params &                       params,
    int                                        D,
    const ggml_sycl_fattn_xmx_decode_kv_caps & caps) {
    if (params.ne01 != 1) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::NOT_SINGLE_QUERY);
    }
    if (params.kv_is_fp8) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::FP8_KV_UNSUPPORTED);
    }
    if (params.use_paged_attn || params.use_paged_layout || params.block_table != nullptr ||
        params.seq_lens != nullptr) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::PAGED_UNSUPPORTED);
    }
    if (params.n_seqs > 1 || params.seq_q_offsets != nullptr || params.seq_kv_offsets != nullptr ||
        params.q_seq_ids != nullptr || params.kv_seq_ids != nullptr) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::MULTI_SEQ_UNSUPPORTED);
    }
    if (params.multi_token_decode || params.q_positions != nullptr) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(
            params, D, ggml_sycl_fattn_xmx_decode_kv_layout_reason::MULTI_TOKEN_DECODE_UNSUPPORTED);
    }
    if (D != 64) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::HEAD_DIM_UNSUPPORTED);
    }
    if (params.ne12 <= 0 || params.ne02 <= 0 || params.ne02 % params.ne12 != 0) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(
            params, D, ggml_sycl_fattn_xmx_decode_kv_layout_reason::HEAD_RATIO_UNSUPPORTED);
    }
    const int n_rep = params.ne02 / params.ne12;
    if (n_rep <= 0 || n_rep > XMX_V2_DECODE_GQA_MAX) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::GQA_RATIO_UNSUPPORTED);
    }
    if (params.Q_type != GGML_TYPE_F16 && params.Q_type != GGML_TYPE_F32) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::Q_TYPE_UNSUPPORTED);
    }
    if (params.K_type != GGML_TYPE_F16) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::K_TYPE_UNSUPPORTED);
    }
    if (params.V_type != GGML_TYPE_F16) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(params, D,
                                                    ggml_sycl_fattn_xmx_decode_kv_layout_reason::V_TYPE_UNSUPPORTED);
    }
    if (!caps.k_device_resident || !caps.v_device_resident) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(
            params, D, ggml_sycl_fattn_xmx_decode_kv_layout_reason::KV_NOT_DEVICE_RESIDENT);
    }
    if (!caps.m1n64_k16_supported) {
        return ggml_sycl_fattn_xmx_decode_kv_reject(
            params, D, ggml_sycl_fattn_xmx_decode_kv_layout_reason::DEVICE_XMX_M1N64_UNSUPPORTED);
    }

    const size_t required_slm_bytes       = fattn_v2_decode_gqa_slm<64>::TOTAL * sizeof(sycl::half);
    const size_t source_k_bytes_per_block = XMX_V2_DECODE_BATCH_KV * D * sizeof(sycl::half);
    const size_t packed_k_bytes_per_block = fattn_v2_decode_gqa_slm<64>::K_PACKED_ELEMS * sizeof(sycl::half);
    const int    preferred_tk             = caps.m1n64_k32_supported ? 32 : 16;
    const int    alternate_tk             = preferred_tk == 32 ? 16 : (caps.m1n64_k32_supported ? 32 : 0);
    if (caps.local_mem_size < required_slm_bytes) {
        return { ggml_sycl_fattn_xmx_decode_kv_layout_kind::REJECT,
                 ggml_sycl_fattn_xmx_decode_kv_layout_reason::LOCAL_MEM_UNSUPPORTED,
                 D,
                 params.ne02,
                 params.ne12,
                 n_rep,
                 0,
                 alternate_tk,
                 XMX_V2_DECODE_BATCH_KV,
                 required_slm_bytes,
                 source_k_bytes_per_block,
                 packed_k_bytes_per_block,
                 packed_k_bytes_per_block - source_k_bytes_per_block };
    }

    return { ggml_sycl_fattn_xmx_decode_kv_layout_kind::PACKED_K_MEM_HANDLE,
             ggml_sycl_fattn_xmx_decode_kv_layout_reason::OK,
             D,
             params.ne02,
             params.ne12,
             n_rep,
             preferred_tk,
             alternate_tk,
             XMX_V2_DECODE_BATCH_KV,
             required_slm_bytes,
             source_k_bytes_per_block,
             packed_k_bytes_per_block,
             packed_k_bytes_per_block - source_k_bytes_per_block };
}

ggml_sycl_fattn_xmx_decode_kv_layout_plan ggml_sycl_flash_attn_ext_xmx_decode_kv_layout_plan(
    const fattn_params & params,
    int                  D,
    const sycl::device & dev,
    bool                 k_device_resident,
    bool                 v_device_resident) {
    ggml_sycl_fattn_xmx_decode_kv_caps caps;
    caps.m1n64_k16_supported = fattn_xmx_v2_decode_m1n64_supported(dev, 16);
    caps.m1n64_k32_supported = fattn_xmx_v2_decode_m1n64_supported(dev, 32);
    caps.local_mem_size      = dev.get_info<sycl::info::device::local_mem_size>();
    caps.k_device_resident   = k_device_resident;
    caps.v_device_resident   = v_device_resident;
    return ggml_sycl_fattn_xmx_decode_kv_layout_plan_from_caps(params, D, caps);
}

bool ggml_sycl_fattn_xmx_packed_k_materialization_desc_from_plan(
    const fattn_params &                                params,
    const ggml_sycl_fattn_xmx_decode_kv_layout_plan &   plan,
    int                                                 target_device,
    ggml_sycl_fattn_xmx_packed_k_materialization_desc * out) {
    if (out == nullptr) {
        return false;
    }
    *out = {};

    if (target_device < 0 || plan.kind != ggml_sycl_fattn_xmx_decode_kv_layout_kind::PACKED_K_MEM_HANDLE ||
        plan.reason != ggml_sycl_fattn_xmx_decode_kv_layout_reason::OK) {
        return false;
    }
    if (params.K_type != GGML_TYPE_F16 || plan.D != GGML_SYCL_FATTN_XMX_PACKED_K_D ||
        params.ne10 != GGML_SYCL_FATTN_XMX_PACKED_K_D || plan.kv_block_tokens != GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS ||
        plan.packed_k_bytes_per_block != GGML_SYCL_FATTN_XMX_PACKED_K_BYTES_PER_BLOCK) {
        return false;
    }
    if (params.ne11 <= 0 || params.ne12 <= 0 || params.ne13 <= 0 || params.nb11 <= 0 || params.nb12 <= 0 ||
        params.nb13 <= 0) {
        return false;
    }

    const int n_blocks = ggml_sycl_fattn_xmx_packed_k_n_blocks(params.ne11);
    const size_t seq_count   = static_cast<size_t>(params.ne13);
    const size_t head_count  = static_cast<size_t>(params.ne12);
    const size_t block_count = static_cast<size_t>(n_blocks);
    if (seq_count > std::numeric_limits<size_t>::max() / head_count) {
        return false;
    }
    const size_t seq_heads = seq_count * head_count;
    if (block_count != 0 && seq_heads > std::numeric_limits<size_t>::max() / block_count) {
        return false;
    }
    const size_t total_blocks = seq_heads * block_count;
    if (total_blocks > std::numeric_limits<size_t>::max() / plan.packed_k_bytes_per_block) {
        return false;
    }
    const size_t int64_max = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    if (plan.packed_k_bytes_per_block > int64_max ||
        block_count > int64_max / plan.packed_k_bytes_per_block) {
        return false;
    }
    const int64_t packed_block_stride = static_cast<int64_t>(plan.packed_k_bytes_per_block);
    const int64_t packed_head_stride  = static_cast<int64_t>(block_count * plan.packed_k_bytes_per_block);
    if (head_count > int64_max / static_cast<size_t>(packed_head_stride)) {
        return false;
    }
    const int64_t packed_batch_stride = static_cast<int64_t>(head_count) * packed_head_stride;

    out->required                    = true;
    out->target_device               = target_device;
    out->D                           = plan.D;
    out->n_kv                        = params.ne11;
    out->H_kv                        = params.ne12;
    out->batch                       = params.ne13;
    out->preferred_tk                = plan.preferred_tk;
    out->alternate_tk                = plan.alternate_tk;
    out->block_tokens                = plan.kv_block_tokens;
    out->n_blocks                    = n_blocks;
    out->source_k_bytes_per_block    = plan.source_k_bytes_per_block;
    out->packed_k_bytes_per_block    = plan.packed_k_bytes_per_block;
    out->packed_k_overhead_per_block = plan.packed_k_overhead_per_block;
    out->total_blocks                = total_blocks;
    out->total_packed_bytes          = total_blocks * plan.packed_k_bytes_per_block;
    out->k_src_nb1                   = params.nb11;
    out->k_src_nb2                   = params.nb12;
    out->k_src_nb3                   = params.nb13;
    out->packed_block_stride         = packed_block_stride;
    out->packed_head_stride          = packed_head_stride;
    out->packed_batch_stride         = packed_batch_stride;
    return true;
}

size_t ggml_sycl_fattn_xmx_packed_k_block_offset_bytes(const ggml_sycl_fattn_xmx_packed_k_materialization_desc & desc,
                                                       int sequence,
                                                       int kv_head,
                                                       int block) {
    if (!desc.required || sequence < 0 || sequence >= desc.batch || kv_head < 0 || kv_head >= desc.H_kv || block < 0 ||
        block >= desc.n_blocks) {
        return SIZE_MAX;
    }
    return static_cast<size_t>(sequence) * static_cast<size_t>(desc.packed_batch_stride) +
           static_cast<size_t>(kv_head) * static_cast<size_t>(desc.packed_head_stride) +
           static_cast<size_t>(block) * static_cast<size_t>(desc.packed_block_stride);
}

class fattn_xmx_pack_k_materializer_kernel;

bool ggml_sycl_fattn_xmx_materialize_packed_k(const fattn_params &                              params,
                                              const ggml_sycl_fattn_xmx_decode_kv_layout_plan & plan,
                                              int                                               target_device,
                                              dpct::queue_ptr                                   stream,
                                              ggml_sycl_fattn_xmx_packed_k *                    out) {
    if (stream == nullptr || out == nullptr) {
        return false;
    }

    ggml_sycl_fattn_xmx_packed_k_materialization_desc desc;
    if (!ggml_sycl_fattn_xmx_packed_k_materialization_desc_from_plan(params, plan, target_device, &desc)) {
        return false;
    }
    if (params.K == nullptr) {
        return false;
    }

    const int stream_device = ggml_sycl_get_device_id_from_queue(*stream);
    if (stream_device >= 0 && stream_device != target_device) {
        return false;
    }

    const bool reuse_alloc = out->handle.valid() && out->ptr != nullptr && out->device == target_device &&
                             out->D == desc.D && out->H_kv == desc.H_kv && out->batch == desc.batch &&
                             out->total_bytes >= desc.total_packed_bytes;
    if (!reuse_alloc) {
        ggml_sycl::alloc_request req{};
        req.queue                               = stream;
        req.device                              = target_device;
        req.size                                = desc.total_packed_bytes;
        req.intent.role                         = ggml_sycl::alloc_role::KV;
        req.intent.category                     = ggml_sycl::runtime_category::KV_CACHE;
        req.intent.cohort_id                    = "fattn_xmx_packed_k";
        req.intent.constraints.must_device      = true;
        req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::KV;

        ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
        if (!allocation || allocation.owner.metadata().tier != ggml_sycl::alloc_tier::DEVICE_VRAM) {
            return false;
        }
        ggml_sycl::mem_handle handle =
            ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
        const auto resolved = handle.resolve(target_device);
        if (!resolved.ptr || !resolved.on_device) {
            return false;
        }
        out->reset();
        out->handle      = std::move(handle);
        out->ptr         = resolved.ptr;
        out->total_bytes = desc.total_packed_bytes;
    }

    // Publish every field used by retry reuse before any submission can throw.
    // If the zero fill is accepted but packing is interrupted, the same object
    // retains its owner and the next attempt chains from ready_event.
    out->device      = target_device;
    out->D           = desc.D;
    out->n_kv        = desc.n_kv;
    out->H_kv        = desc.H_kv;
    out->batch       = desc.batch;
    out->n_blocks    = desc.n_blocks;
    out->total_bytes = std::max(out->total_bytes, desc.total_packed_bytes);

    sycl::half *      packed_ptr   = static_cast<sycl::half *>(out->ptr);
    void *            packed_void  = out->ptr;
    const sycl::event previous_use = out->ready_event;
    bool              add_prev_dep = false;
    if (reuse_alloc) {
        try {
            add_prev_dep = ggml_sycl_should_add_dependency(previous_use, GGML_SYCL_READY_QUERY_SITE_FATTN_PREV_USE);
        } catch (...) {
            add_prev_dep = true;
        }
    }
    const char * K_base     = params.K;
    const size_t total_work = desc.total_blocks * static_cast<size_t>(desc.block_tokens) * static_cast<size_t>(desc.D);

    sycl::event zero_event;
    sycl::event pack_event;
    bool        zero_published = false;
    try {
        std::vector<sycl::event> zero_deps;
        if (add_prev_dep) {
            zero_deps.push_back(previous_use);
        }
        zero_event       = ggml_sycl::mem_fill_async(out->handle, 0, desc.total_packed_bytes, *stream, zero_deps);
        out->ready_event = zero_event;
        zero_published   = true;
        GGML_SYCL_FATTN_PRIVATE_FAILPOINT("materializer-zero-to-pack");
        ggml_sycl_profile_label profile_label{};
        profile_label.name       = "fattn.pack";
        profile_label.category   = "fattn";
        profile_label.queue_kind = "compute";
        profile_label.metadata   = "role=pack";
        profile_label.device     = ggml_sycl_get_device_id_from_queue(*stream);
        profile_label.bytes      = 0;
        const bool pack_profile_enabled = ggml_sycl_kernel_profile_enabled();
        const uint64_t host_submit_begin_us =
            pack_profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                              std::chrono::steady_clock::now().time_since_epoch())
                                                              .count()) :
                                   0;
        // Publish the accepted event before optional profiler bookkeeping.
        // Recording may allocate and throw (notably std::bad_alloc); that must
        // never turn an accepted pack into an unpublished lifetime hole.
        pack_event = stream->submit([&](sycl::handler & cgh) {
            cgh.depends_on(zero_event);
            cgh.parallel_for<fattn_xmx_pack_k_materializer_kernel>(sycl::range<1>(total_work), [=](sycl::id<1> item) {
                const size_t linear   = item[0];
                const int    d        = static_cast<int>(linear % static_cast<size_t>(GGML_SYCL_FATTN_XMX_PACKED_K_D));
                size_t       t        = linear / static_cast<size_t>(GGML_SYCL_FATTN_XMX_PACKED_K_D);
                const int    kv_local = static_cast<int>(t % static_cast<size_t>(GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS));
                t /= static_cast<size_t>(GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS);
                const int block = static_cast<int>(t % static_cast<size_t>(desc.n_blocks));
                t /= static_cast<size_t>(desc.n_blocks);
                const int kv_head  = static_cast<int>(t % static_cast<size_t>(desc.H_kv));
                const int sequence = static_cast<int>(t / static_cast<size_t>(desc.H_kv));

                const int kv_abs = block * GGML_SYCL_FATTN_XMX_PACKED_K_TOKENS + kv_local;
                if (kv_abs >= desc.n_kv) {
                    return;
                }

                const sycl::half k_val = reinterpret_cast<const sycl::half *>(
                    K_base + static_cast<int64_t>(sequence) * desc.k_src_nb3 +
                    static_cast<int64_t>(kv_head) * desc.k_src_nb2 + static_cast<int64_t>(kv_abs) * desc.k_src_nb1)[d];

                const size_t block_base_bytes =
                    static_cast<size_t>(sequence) * static_cast<size_t>(desc.packed_batch_stride) +
                    static_cast<size_t>(kv_head) * static_cast<size_t>(desc.packed_head_stride) +
                    static_cast<size_t>(block) * static_cast<size_t>(desc.packed_block_stride);
                const size_t block_base_half = block_base_bytes / sizeof(sycl::half);
                const size_t elem_off_half   = ggml_sycl_fattn_xmx_packed_k_element_offset_half(kv_local, d);
                packed_ptr[block_base_half + elem_off_half] = k_val;
            });
        });
        const uint64_t host_submit_end_us =
            pack_profile_enabled ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                              std::chrono::steady_clock::now().time_since_epoch())
                                                              .count()) :
                                   0;
        out->ready_event = pack_event;
        try {
            GGML_SYCL_FATTN_PRIVATE_PROFILE_ERROR("materializer-pack");
            if (pack_profile_enabled) {
                ggml_sycl_kernel_profile_record_event(
                    profile_label, pack_event,
                    ggml_sycl::sycl_timeline_callsite{ __builtin_FILE(), __builtin_LINE(), __builtin_FUNCTION() },
                    host_submit_begin_us, host_submit_end_us);
            }
        } catch (...) {
            GGML_LOG_WARN("[SYCL] packed-K profiler bookkeeping failed after accepted pack submit\n");
        }
    } catch (const sycl::exception & e) {
        GGML_LOG_WARN("[SYCL] packed-K materializer submit failed: %s\n", e.what());
        // A throw after the fill was accepted must retain both the owner and
        // its published event: the caller can retry the same object and chain
        // the next fill after this one.  A fill submission that itself failed
        // accepted no work, so a newly-created owner is still discarded.
        if (!reuse_alloc && !zero_published) {
            out->reset();
        }
        return false;
    }

    out->ready_event = pack_event;
    out->device      = target_device;
    out->D           = desc.D;
    out->n_kv        = desc.n_kv;
    out->H_kv        = desc.H_kv;
    out->batch       = desc.batch;
    out->n_blocks    = desc.n_blocks;
    out->total_bytes = std::max(out->total_bytes, desc.total_packed_bytes);
    return true;
}

static void ggml_sycl_fattn_xmx_v2_free_split_workspace(fattn_xmx_v2_device_cache & cache) {
    cache.split_partial_max_handle = {};
    cache.split_partial_sum_handle = {};
    cache.split_partial_out_handle = {};
    cache.split_partial_elems      = 0;
    cache.split_partial_out_elems  = 0;
    cache.split_partial_device     = -1;
}

static bool ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(dpct::queue_ptr         stream,
                                                                int                     device,
                                                                size_t                  bytes,
                                                                const char *            cohort_id,
                                                                ggml_sycl::mem_handle * out) {
    ggml_sycl::alloc_request req{};
    req.queue                               = stream;
    req.device                              = device;
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::COMPUTE;
    req.intent.category                     = ggml_sycl::runtime_category::COMPUTE;
    req.intent.cohort_id                    = cohort_id;
    req.intent.constraints.must_device      = true;
    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;
    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation || allocation.owner.metadata().tier != ggml_sycl::alloc_tier::DEVICE_VRAM) {
        return false;
    }
    ggml_sycl::mem_handle handle =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const auto resolved = handle.resolve(device);
    if (!resolved.ptr || !resolved.on_device) {
        return false;
    }
    *out = std::move(handle);
    return true;
}

static bool ggml_sycl_fattn_xmx_v2_ensure_split_workspace(ggml_backend_sycl_context & ctx,
                                                          const fattn_params &        params,
                                                          int                         D,
                                                          int                         n_partitions,
                                                          dpct::queue_ptr             stream,
                                                          float **                    partial_max,
                                                          float **                    partial_sum,
                                                          float **                    partial_out) {
    if (!partial_max || !partial_sum || !partial_out || n_partitions <= 0 || params.ne01 <= 0 || params.ne02 <= 0 ||
        params.ne03 <= 0 || D <= 0) {
        return false;
    }
    size_t partial_elems = 0;
    if ((size_t) params.ne03 > std::numeric_limits<size_t>::max() / (size_t) params.ne02) {
        return false;
    }
    partial_elems = (size_t) params.ne03 * (size_t) params.ne02;
    if (partial_elems > std::numeric_limits<size_t>::max() / (size_t) params.ne01) {
        return false;
    }
    partial_elems *= (size_t) params.ne01;
    if (partial_elems > std::numeric_limits<size_t>::max() / (size_t) n_partitions) {
        return false;
    }
    partial_elems *= (size_t) n_partitions;
    if (partial_elems == 0 || partial_elems > std::numeric_limits<size_t>::max() / (size_t) D) {
        return false;
    }
    const size_t partial_out_elems = partial_elems * (size_t) D;
    if (partial_elems > std::numeric_limits<size_t>::max() / sizeof(float) ||
        partial_out_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    fattn_xmx_v2_device_cache * cache = fattn_xmx_v2_get_or_create_cache(ctx);
    const bool need_alloc = cache->split_partial_device != ctx.device || cache->split_partial_elems < partial_elems ||
                            cache->split_partial_out_elems < partial_out_elems ||
                            !cache->split_partial_max_handle.valid() || !cache->split_partial_sum_handle.valid() ||
                            !cache->split_partial_out_handle.valid();
    if (need_alloc) {
        if (cache->split_partial_max_handle.valid() || cache->split_partial_sum_handle.valid() ||
            cache->split_partial_out_handle.valid()) {
            try {
                stream->wait_and_throw();
            } catch (const sycl::exception & e) {
                GGML_LOG_WARN("[SYCL] XMX split workspace wait before resize failed: %s\n", e.what());
                return false;
            }
        }
        ggml_sycl_fattn_xmx_v2_free_split_workspace(*cache);

        const size_t partial_bytes     = partial_elems * sizeof(float);
        const size_t partial_out_bytes = partial_out_elems * sizeof(float);
        if (!ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(
                stream, ctx.device, partial_bytes, "fattn_xmx_split_partial_max", &cache->split_partial_max_handle) ||
            !ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(
                stream, ctx.device, partial_bytes, "fattn_xmx_split_partial_sum", &cache->split_partial_sum_handle) ||
            !ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(stream, ctx.device, partial_out_bytes,
                                                                 "fattn_xmx_split_partial_out",
                                                                 &cache->split_partial_out_handle)) {
            ggml_sycl_fattn_xmx_v2_free_split_workspace(*cache);
            return false;
        }
        cache->split_partial_elems     = partial_elems;
        cache->split_partial_out_elems = partial_out_elems;
        cache->split_partial_device    = ctx.device;
    }

    auto max_resolved = cache->split_partial_max_handle.resolve(ctx.device);
    auto sum_resolved = cache->split_partial_sum_handle.resolve(ctx.device);
    auto out_resolved = cache->split_partial_out_handle.resolve(ctx.device);
    if (!max_resolved.ptr || !sum_resolved.ptr || !out_resolved.ptr) {
        return false;
    }

    *partial_max = static_cast<float *>(max_resolved.ptr);
    *partial_sum = static_cast<float *>(sum_resolved.ptr);
    *partial_out = static_cast<float *>(out_resolved.ptr);
    return true;
}

// ============================================================================
// Multi-sequence boundary detection from mask
// ============================================================================
// In continuous batching with unified KV cache, each query token belongs to a
// sequence, and can only attend to KV positions from its own sequence.
// The mask encodes this: 0 = allow attention, -INF = block attention.
//
// This function scans the F32 mask (before F16 cast) to detect sequence
// boundaries, which allows the kernel to skip cross-sequence computation.
//
// Returns true if sequences were detected, with seq_q_offsets and seq_kv_offsets
// populated. Returns false if single-sequence or detection failed.
//
static bool detect_sequence_boundaries_from_mask(
    const ggml_tensor *    mask_f16,        // The F16 mask tensor (may be a cast of F32)
    int                    device,
    int                    n_queries,       // Number of query tokens
    int                    n_kv,            // Number of KV positions
    std::vector<int32_t> & seq_q_offsets,   // Output: [n_seqs + 1]
    std::vector<int32_t> & seq_kv_offsets)  // Output: [n_seqs + 1]
{
    if (!mask_f16) {
        return false;
    }

    // Try to get the original F32 mask from the cast/copy operation's source
    // ggml_cast uses GGML_OP_CPY with src[0] = source tensor, src[1] = result
    const ggml_tensor * mask_f32 = nullptr;

    if (mask_f16->op == GGML_OP_CPY && mask_f16->src[0] && mask_f16->src[0]->type == GGML_TYPE_F32) {
        mask_f32 = mask_f16->src[0];
    }

    // Need host-accessible F32 mask data
    // NOTE: In SYCL backend, even input tensors are typically in GPU buffers
    // by the time we reach here. Future work: scan mask in kernel using
    // a dedicated work-group, or pass sequence info through ggml graph.
    if (!mask_f32) {
        return false;
    }
    if (!ggml_backend_buffer_is_host(mask_f32->buffer)) {
        return false;
    }

    const float * mask_data = static_cast<const float *>(ggml_sycl_resolve_tensor_ptr(mask_f32, device));
    if (!mask_data) {
        mask_data = static_cast<const float *>(ggml_sycl_host_data(mask_f32));
    }
    if (!mask_data) {
        return false;
    }
    const int64_t mask_stride = mask_f32->nb[1] / sizeof(float);  // Stride between query rows

    // Scan the mask to find sequence boundaries
    // For each query, find the first and last valid (non-INF) KV position
    // Sequence boundaries occur where there's a discontinuity in valid KV ranges

    seq_q_offsets.clear();
    seq_kv_offsets.clear();
    seq_q_offsets.push_back(0);

    int prev_kv_start = -1;
    int prev_kv_end   = -1;

    for (int q = 0; q < n_queries; ++q) {
        const float * row = mask_data + q * mask_stride;

        // Find first valid KV position (value > -1e30)
        int kv_start = -1;
        for (int k = 0; k < n_kv; ++k) {
            if (row[k] > -1e30f) {
                kv_start = k;
                break;
            }
        }

        if (kv_start < 0) {
            // This query has no valid KV positions - shouldn't happen
            // Treat as continuing previous sequence
            continue;
        }

        // Find last valid KV position
        int kv_end = kv_start;
        for (int k = n_kv - 1; k >= kv_start; --k) {
            if (row[k] > -1e30f) {
                kv_end = k + 1;  // End is exclusive
                break;
            }
        }

        // Check if this is a new sequence
        // New sequence if: KV range doesn't overlap with previous, OR
        // KV start is before previous KV start (new sequence started earlier)
        bool new_seq = false;
        if (prev_kv_start < 0) {
            // First query - start first sequence
            new_seq = true;
        } else if (kv_start < prev_kv_start) {
            // KV range starts earlier than previous - definitely new sequence
            new_seq = true;
        } else if (kv_end <= prev_kv_start || kv_start >= prev_kv_end) {
            // Non-overlapping ranges - new sequence
            new_seq = true;
        }

        if (new_seq && q > 0) {
            // End previous sequence, start new one
            seq_q_offsets.push_back(q);
            seq_kv_offsets.push_back(prev_kv_end);
        }

        if (new_seq) {
            // Record this sequence's KV start
            if (seq_kv_offsets.empty()) {
                seq_kv_offsets.push_back(kv_start);
            }
        }

        prev_kv_start = (prev_kv_start < 0) ? kv_start : std::min(prev_kv_start, kv_start);
        prev_kv_end   = std::max(prev_kv_end, kv_end);
    }

    // Close the last sequence
    seq_q_offsets.push_back(n_queries);
    if (prev_kv_end > 0) {
        seq_kv_offsets.push_back(prev_kv_end);
    } else {
        seq_kv_offsets.push_back(n_kv);
    }

    // Only enable multi-sequence optimization if we detected multiple sequences
    int n_seqs = (int) seq_q_offsets.size() - 1;
    if (n_seqs <= 1) {
        seq_q_offsets.clear();
        seq_kv_offsets.clear();
        return false;
    }

    return true;
}

// Kernel selection is now done at runtime based on GPU capabilities.
// XMX kernel (3) is used on Intel GPUs with matrix extension support (Arc, etc.)
// MMA F16 kernel (2) is used on other SYCL devices.
// Kernel IDs:
// 0 = VEC kernel (simpler, one K/V position at a time)
// 1 = MMA kernel (tiled scalar, processes BATCH_KV positions at a time)
// 2 = MMA F16 kernel (scalar with SG_SIZE=16, named MMA but not using joint_matrix)
// 3 = XMX F16 kernel (using joint_matrix for Q@K^T acceleration)

#if GGML_SYCL_DNNL
// Shared parse for GGML_SYCL_FA_ONEDNN_D512 (llama.cpp-jahv). Declared in
// fattn.hpp and used from three places that used to each hand-roll this same
// getenv/strcmp pair (spec review llama.cpp-jahv/c-362a, optional nit): the
// admissibility helper and the dispatch branch below, plus the host-only
// test suite (test-sycl-fattn-onednn-gates.cpp). Deliberately NOT itself
// cached in a static -- the two production call sites each cache the result
// in their own function-local `static const bool`, matching every other
// env-var gate in this file (g_sycl_fa_onednn_enabled, onednn_min_ncols,
// etc.); the test suite instead wants the LIVE value on every call, to stay
// state-aware the way its GGML_SYCL_FA_ONEDNN_MATERIALIZE-tracking cases
// already are.
bool ggml_sycl_fa_onednn_d512_enabled() {
    const char * env = std::getenv("GGML_SYCL_FA_ONEDNN_D512");
    return !(env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0));
}

// The D=512 routes and DPAS have no arm for a K/V row list (src[5], ggml_flash_attn_ext_rows), for Inkling's
// relative-position bias (src[6..8], ggml_flash_attn_ext_set_rel_bias) or for the paged layout (op_params[5],
// ggml_flash_attn_ext_set_paged_layout). All three decline through this one screen. src[5..8] presence is a fact of
// the graph's structure, fixed when the op is built.
static bool ggml_sycl_fattn_has_rows_rel_or_paged_sources(const ggml_tensor * dst) {
    for (int i = 5; i <= 8; ++i) {
        if (dst->src[i] != nullptr) {
            return true;
        }
    }
    return ((const int32_t *) dst->op_params)[5] != 0;
}

// D=512 (llama.cpp-jahv, e.g. gemma-3n's 7 global-attention layers) has no
// native SYCL FA kernel in this fork -- fattn_vec_supports_head_dim() caps
// at 256, and fattn-tile.hpp's D=512/576 config-table rows have no live
// caller (out of scope for this pass, tracked as follow-up). The ONLY way
// this backend can execute a D=512 FLASH_ATTN_EXT is the oneDNN SDPA path
// (fattn-onednn.cpp), which is D-generic already (its own D check is
// `ne00 > 512` -> reject, so D==512 has always been within its range).
//
// This function reproduces ggml_sycl_flash_attn_ext_onednn_plan()'s own
// predicate from graph-structural metadata alone (no resolved device
// pointers, no allocation), plus the two other static/global gates the real
// dispatch-time D==512 branch (below) checks before calling that planner
// (GGML_SYCL_FA_ONEDNN_D512, g_sycl_fa_onednn_enabled/paged-v2) -- see the
// accepted-op-with-unsupported-src-buft-gets-silent-copies lesson: a backend
// must never accept an op it cannot actually run.
//
// ⚠️ This is NOT a complete predictor of dispatch-time success (spec review
// llama.cpp-jahv/c-c3y6, A2). ggml_sycl_flash_attn_ext_onednn()'s own execute
// path can still decline for reasons genuinely invisible here -- SYCL command
// graph recording in progress, Q/K/V being host-pinned (a real state under
// this fork's placement-decides-the-executor architecture: GGML_SYCL_KV_HOST,
// host-resident weight streaming, warmup), or a materialization
// allocation/repack failure. D<=256 tolerates every one of those by falling
// through to a native kernel; D=512 has none, so the dispatch branch below
// has no choice but to GGML_ABORT when they occur -- there is no ggml_backend
// contract for "accepted this op, then declined it after all" once compute
// has started. This function narrows how often that abort can fire; it
// cannot eliminate it. GGML_SYCL_FA_ONEDNN_D512=0 is the operator escape
// hatch if it does.
//
// Whether a node carries K/V rows (src[5]), the rel bias (src[6..8]) or the paged layout (op_params[5]) is an exact
// graph-structural fact -- decided once by the model's graph-builder and unchanged call to call -- so declining
// outright whenever any of src[5..8] is present is exact. It costs nothing today (no D=512 model exercises those
// sources). The planner's `multi_seq` input is false here as at dispatch: no op carries sequence ids (Inkling Task
// 30b-2, llama.cpp-qb76).
//
// llama.cpp-p0f5 DECISION (documented here because this function has no scale
// screen of its own -- it delegates entirely to
// ggml_sycl_flash_attn_ext_onednn_plan()): that shared plan function's
// SCALE_UNSUPPORTED gate was generalized from "must equal 1/sqrt(D)" to "must
// be finite and nonzero" to unblock pre-scaled-Q models at D<=256 (gemma4's
// SWA layers, the hardware-evidence case). D=512 was deliberately EXCLUDED
// from that relaxation BY DEFAULT (see the "CONSERVATIVE SCOPE, D > 256"
// comment in ggml_sycl_flash_attn_ext_onednn_plan) and still requires the
// exact historical 1/sqrt(D) scale, so this function's admissibility for
// D=512 gemma-3n-like inputs (kq_scale=1.0) is UNCHANGED in the default
// state -- it still declines, and dispatch still falls through to tile-d512
// (llama.cpp-dtpk), which was just verified as gemma's D=512 route.
//
// llama.cpp-bn5k item 2 added GGML_SYCL_FA_ONEDNN_D512_SCALE as a measurement
// hatch on that same shared plan function -- default OFF, so this function's
// behavior is unchanged unless a caller has deliberately set it for an A/B.
// This admissibility helper needed no code change to pick that up: it calls
// the plan function unmodified and just reflects whatever it returns.
static bool ggml_sycl_fattn_d512_onednn_admissible(const ggml_tensor * dst) {
    static const bool d512_onednn_enabled = ggml_sycl_fa_onednn_d512_enabled();
    if (!d512_onednn_enabled) {
        return false;
    }
    init_fa_onednn_config();
    if (!g_sycl_fa_onednn_enabled) {
        return false;
    }
#    if GGML_SYCL_FA_V2_ENABLED
    init_paged_v2_config();
#    endif
    if (g_sycl_paged_v2_enabled) {
        // Matches the pre-existing D<=256 oneDNN site's own guard
        // (ggml_sycl_flash_attn_ext_dispatch_ncols, `!g_sycl_paged_v2_enabled`)
        // -- paged-v2 mode lays K/V out as [D, block_size, n_blocks], which the
        // oneDNN graph's contiguous [D, n_kv] expectation cannot represent.
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // See the function comment: these are declined outright, not planned.
    if (ggml_sycl_fattn_has_rows_rel_or_paged_sources(dst)) {
        return false;
    }

    fattn_params params{};
    params.Q_type    = Q->type;
    params.K_type    = K->type;
    params.V_type    = V->type;
    params.mask_type = mask ? mask->type : GGML_TYPE_F32;
    // Presence only -- the planner never dereferences params.mask/sinks, it
    // only tests them for null (see ggml_sycl_flash_attn_ext_onednn_plan).
    params.mask      = mask ? reinterpret_cast<const char *>(1) : nullptr;
    params.sinks     = sinks ? reinterpret_cast<const char *>(1) : nullptr;

    memcpy(&params.scale, (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&params.max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&params.logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (params.logit_softcap != 0.0f) {
        params.scale /= params.logit_softcap;
    }
    params.use_paged_attn   = false;  // src[5..8] and op_params[5] declined above
    params.use_paged_layout = false;  // excluded above

    params.ne00 = Q->ne[0];
    params.ne01 = Q->ne[1];
    params.ne02 = Q->ne[2];
    params.ne03 = Q->ne[3];
    params.ne10 = K->ne[0];
    params.ne11 = K->ne[1];
    params.ne12 = K->ne[2];
    params.ne13 = K->ne[3];
    params.nb11 = K->nb[1];
    params.nb21 = V->nb[1];
    if (mask) {
        params.ne30 = mask->ne[0];
        params.ne31 = mask->ne[1];
        params.ne32 = mask->ne[2];
        params.ne33 = mask->ne[3];
    }
    params.kv_is_fp8 = (ggml_sycl_type_is_fp8_e4m3(K->type) && ggml_sycl_type_is_fp8_e4m3(V->type));
    params.n_seqs    = 0;  // one sequence per op

    const ggml_sycl_onednn_fa_layout_plan plan =
        ggml_sycl_flash_attn_ext_onednn_plan(params, params.ne02, params.ne12, params.kv_is_fp8, /*multi_seq=*/false);
    return plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT ||
           plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED;
}
#else
static bool ggml_sycl_fattn_d512_onednn_admissible(const ggml_tensor *) {
    return false;
}
#endif  // GGML_SYCL_DNNL

// Shared parse for GGML_SYCL_FA_TILE_D512 (llama.cpp-dtpk), declared in
// fattn.hpp -- mirrors ggml_sycl_fa_onednn_d512_enabled()'s shape exactly.
// Used by the admissibility helper below and the host-only test suite
// (spec review rev-dtpk-qual, F2: the test file previously hand-rolled its
// own copy of this exact parse, a dual-parse drift risk).
bool ggml_sycl_fa_tile_d512_enabled() {
    const char * env = std::getenv("GGML_SYCL_FA_TILE_D512");
    return !(env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0));
}

// Shared parse for GGML_SYCL_FA_D512_DECODE_ESIMD (llama.cpp-zwsj), declared
// in fattn.hpp -- mirrors ggml_sycl_fa_tile_d512_enabled()'s shape exactly.
bool ggml_sycl_fa_d512_decode_esimd_enabled() {
    const char * env = std::getenv("GGML_SYCL_FA_D512_DECODE_ESIMD");
    return !(env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0));
}

// D=512 tile-path admissibility (llama.cpp-dtpk) -- the gemma-viable route.
// Unlike oneDNN's compiled-partition-baked sqrt(D) divisor,
// fattn-tile.hpp's flash_attn_tile<> takes scale as a runtime value, so it
// serves any scale (including gemma's kq_scale=1.0 that SCALE_UNSUPPORTED-
// rejects the oneDNN route above), and unlike oneDNN's floor of 2 query rows
// (GGML_SYCL_FA_ONEDNN_MIN_NCOLS) it also serves decode (ne01=1). Metadata-only, mirrors the oneDNN helper's shape
// (graph-structural facts only, no resolved pointers) so supports_op and
// dispatch-time reality can't disagree.
//
// Declined outright rather than planned (same rationale as the oneDNN
// helper's src[5..8] exclusion): K/V rows, the rel bias and the paged layout,
// none of which the D=512 launcher (submit_fattn_tile_d512, fattn-tile.hpp)
// implements -- can be
// relaxed in a follow-up if a shape needs it. A non-integer GQA ratio is
// also declined here rather than left to submit_fattn_tile_d512's own
// GGML_ASSERT(ne02 % ne12 == 0) -- decline, not assert, for anything
// supports_op can see structurally, matching this file's convention.
//
// Q dtype: the launcher requires F32 Q (flash_attn_tile has no Q_type
// template, unlike every sibling kernel family). llama-graph.cpp's
// build_attn_mha() skips the blanket GGML_SYCL_FATTN_Q_TYPE(=F16) cast
// specifically for D=512, so Q should already be F32 for any real op that
// reaches here -- checked anyway as a defensive backstop.
//
// Three more screens (spec review rev-dtpk-spec, F1), each currently
// unreachable by any real op but latent -- the kernel would rather decline
// than silently mis-execute if one of these assumptions were ever violated
// by a future caller:
//  (a) logit_softcap != 0: flash_attn_tile's own early-out (fattn-tile.hpp,
//      `use_logit_softcap && !(DV == 128 || DV == 256)`) returns WITHOUT
//      writing dst for any DV outside {128,256} -- exactly this kernel's
//      DV=512 -- so a softcapped D=512 op would silently produce a stale/
//      garbage dst if admitted. Same failure class as the dead-macro
//      finding, through a different door.
//  (b) K/V type: flash_attn_tile hardcodes `(const sycl::half2 *)` C-style
//      casts for K and V (fattn-tile.hpp, K_h2/V_h2). The generic
//      supports_op check (ggml_sycl_flash_attn_ext_supported) admits F16
//      K/V today and is written to admit FP8 E4M3 too, the day
//      ggml_sycl_type_is_fp8_e4m3() (common.hpp) stops returning false;
//      do not inherit FP8 safety from that stub (this function's contract
//      must hold on its own, not depend on another admission path staying
//      broken/absent) -- require F16 explicitly.
//  (c) V->ne[0] (DV) == 512: this function is only reached when
//      Q->ne[0] (D/DKQ) == 512, but DKQ and DV are logically independent
//      (the config table's 576/512 rows exist for exactly this split) and
//      nothing upstream of here pins DV. The launcher hardcodes
//      submit_fattn_tile_d512<512, 512, ...> -- an op with DKQ==512 but
//      DV!=512 would silently read/write the wrong number of V elements.
static bool ggml_sycl_fattn_d512_tile_admissible(const ggml_tensor * dst) {
    static const bool tile_d512_enabled = ggml_sycl_fa_tile_d512_enabled();
    if (!tile_d512_enabled) {
        return false;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_sycl_fattn_has_rows_rel_or_paged_sources(dst)) {
        return false;
    }

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        return false;
    }

    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }

    if (V->ne[0] != 512) {
        return false;
    }

    if (Q->type != GGML_TYPE_F32) {
        return false;
    }

    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }

    // Not screened, and worth naming rather than leaving implicit (spec
    // review rev-dtpk-qual, F4): this route ignores ggml_flash_attn_ext_
    // get_prec(dst)/params.prec entirely -- submit_fattn_tile_d512 never
    // reads it, and flash_attn_tile<>'s VKQ accumulator is always
    // sycl::half2 under SYCL_FAST_FP16 (always true in this build), with no
    // float-accumulator specialization the way the XMX-v2 dispatcher has
    // for GGML_PREC_F32. A GGML_PREC_F32 D=512 op is reachable here (the
    // ALiBi max_bias>0 case forces the ncols2==1 fallback, which does not
    // otherwise exclude a precision hint) and would get half2 accumulation
    // silently. Not a regression -- no SYCL D=512 path existed before this
    // ticket for a PREC_F32 request to reach -- but a documented gap, not
    // an oversight.
    return true;
}

// =============================================================================
// q4_0 / q8_0 KV: Torchit1's DPAS kernel (fattn-dpas.cpp)
// =============================================================================

// GGML_SYCL_FA_DPAS=1 (default OFF) admits FLASH_ATTN_EXT over a q4_0 / q8_0 KV cache to the DPAS kernel; without it
// such an op is declined here and runs on ggml-cpu. Read once. ggml_sycl_flash_attn_ext_supported() takes only the op,
// so supports_op cannot ask which device would run it: the route opens only when every SYCL GPU this process sees is a
// Battlemage card, and stays closed, said once at WARN, when any other GPU (the Arrow Lake iGPU, an Alchemist card) is
// visible. The walk is over total_gpu_count, every GPU the selector left: the scheduler collapses device_count to 1
// when several GPUs are visible, which would hide the iGPU from this check.
static bool ggml_sycl_fa_dpas_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_SYCL_FA_DPAS");
        if (env == nullptr || std::atoi(env) == 0) {
            return false;
        }
#ifdef GGML_SYCL_FA_DPAS_NO_KERNELS
        GGML_LOG_WARN("[SYCL] GGML_SYCL_FA_DPAS=1 ignored: this build compiled the DPAS flash-attention kernels out\n");
        return false;
#else
        const int n_gpus = std::min(ggml_sycl_info().total_gpu_count, GGML_SYCL_MAX_DEVICES);
        if (n_gpus <= 0) {
            GGML_LOG_WARN("[SYCL] GGML_SYCL_FA_DPAS=1 ignored: no SYCL GPU is visible\n");
            return false;
        }
        for (int i = 0; i < n_gpus; ++i) {
            const sycl::device & dev = ggml_sycl_get_device(i);
            if (ggml_sycl::family_from_device(dev) != ggml_sycl::sycl_gpu_family::ARC_BATTLEMAGE) {
                GGML_LOG_WARN(
                    "[SYCL] GGML_SYCL_FA_DPAS=1 ignored: SYCL GPU %d (%s) is not a Battlemage card, and supports_op "
                    "cannot tell which device would run the op\n",
                    i, dev.get_info<sycl::info::device::name>().c_str());
                return false;
            }
        }
        GGML_LOG_WARN(
            "[SYCL] GGML_SYCL_FA_DPAS=1: flash attention over a q4_0 / q8_0 KV runs on the DPAS kernel (%d Battlemage "
            "GPU(s))\n",
            n_gpus);
        return true;
#endif
    }();
    return enabled;
}

// Names the clause that declined a q4_0 / q8_0 op, under GGML_SYCL_FA_DISPATCH_DEBUG. A declined op runs on ggml-cpu,
// where a quantized KV meets this build's f16 Q and aborts, so the line tells that abort from a kernel fault. It
// returns false, for the predicate to return.
static bool ggml_sycl_fattn_dpas_decline(const ggml_tensor * dst, const char * clause) {
    static std::atomic<int> decline_debug_count{ 0 };
    if (ggml_sycl_fattn_dispatch_debug_env()) {
        const int n     = decline_debug_count.fetch_add(1, std::memory_order_relaxed) + 1;
        const int limit = ggml_sycl_fattn_dispatch_debug_limit();
        if (n <= limit) {
            fprintf(stderr, "[SYCL] fattn DPAS declined [%d/%d] %s: %s (kv=%s D=%lld ne01=%lld ne02=%lld ne12=%lld)\n",
                    n, limit, dst->name, clause, ggml_type_name(dst->src[1]->type), (long long) dst->src[0]->ne[0],
                    (long long) dst->src[0]->ne[1], (long long) dst->src[0]->ne[2], (long long) dst->src[1]->ne[2]);
        }
    }
    return false;
}

// The ops the DPAS kernel runs, from metadata alone. It is placement-blind: supports_op settles a host-tier KV before
// asking (declined, or under GGML_SYCL_ATTN_HOST_DISPATCH sent to the host dispatcher), and its capability count asks
// the same question with placement declines off. There is no query-row cap,
// because an op declined here runs on ggml-cpu, whose flash attention takes only an F32 Q while this build casts Q to
// f16; so prefill runs on the kernel too. Past the knob and the K type, every refusal names its clause.
static bool ggml_sycl_fattn_dpas_supported(const ggml_tensor * dst) {
    if (!ggml_sycl_fa_dpas_enabled()) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (Q == nullptr || K == nullptr || V == nullptr) {
        return false;
    }
    // only a q4_0 / q8_0 K makes this a DPAS op; any other K was never a candidate, so nothing is named
    if (K->type != GGML_TYPE_Q4_0 && K->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (V->type != K->type) {
        return ggml_sycl_fattn_dpas_decline(dst, "V type differs from K");
    }
    // GGML_SYCL_F16 builds cast Q to f16 for every head size but 512 (llama-graph.cpp)
    if (Q->type != GGML_TYPE_F32 && Q->type != GGML_TYPE_F16) {
        return ggml_sycl_fattn_dpas_decline(dst, "Q is neither F32 nor F16");
    }
    if (Q->nb[0] != ggml_type_size(Q->type) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return ggml_sycl_fattn_dpas_decline(dst, "Q elements not packed, or dst not a contiguous F32");
    }
    if (sinks != nullptr && sinks->type != GGML_TYPE_F32) {
        return ggml_sycl_fattn_dpas_decline(dst, "sinks not F32");
    }
    if (!ggml_sycl_fattn_dpas_head_ok(K->ne[0]) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return ggml_sycl_fattn_dpas_decline(dst, "no kernel for this head size, or Q/K/V head sizes differ");
    }
    if (Q->ne[1] < 1 || K->ne[1] < 1 || V->ne[1] != K->ne[1]) {
        return ggml_sycl_fattn_dpas_decline(dst, "no query or key rows, or K/V lengths differ");
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
        Q->ne[2] / K->ne[2] > GGML_SYCL_FATTN_DPAS_MAX_G) {
        return ggml_sycl_fattn_dpas_decline(dst, "GQA ratio not whole, or above GGML_SYCL_FATTN_DPAS_MAX_G");
    }
    if (Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3]) {
        return ggml_sycl_fattn_dpas_decline(dst, "Q/K/V sequence counts differ");
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return ggml_sycl_fattn_dpas_decline(dst, "ALiBi or logit softcap");
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(sycl::half))) {
        return ggml_sycl_fattn_dpas_decline(dst, "mask not a single-plane F16");
    }
    if (ggml_sycl_fattn_has_rows_rel_or_paged_sources(dst)) {
        return ggml_sycl_fattn_dpas_decline(dst, "K/V rows, rel bias or paged layout");
    }
    // q4_0 / q8_0 rows are read as dwords from the dword at or before the row start, so rows must start on 2-byte
    // bounds (head sizes with an odd block count, e.g. 96, put every other head 2 bytes into a dword). The dispatch
    // checks the resolved pointers too.
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 2 != 0 || t->nb[2] % 2 != 0 || t->nb[3] % 2 != 0 ||
            t->view_offs % 2 != 0) {
            return ggml_sycl_fattn_dpas_decline(dst, "K/V row not on a 2-byte bound");
        }
    }
    return true;
}

#ifdef GGML_SYCL_FA_DPAS_NO_KERNELS
// With the kernels compiled out the dispatch only aborts; its first declaration tells the compiler so.
[[noreturn]] static void ggml_sycl_fattn_dpas_dispatch(ggml_backend_sycl_context & ctx,
                                                       const fattn_params &        params,
                                                       const ggml_tensor *         dst);
#endif

// Runs an op ggml_sycl_fattn_dpas_supported() admitted. The split-K workspace is sized once per context to the bound
// every launch fits (ggml_sycl_fattn_dpas_parts_capacity), so it is never resized and nothing waits for a launch in
// flight; each split launch retains it until its event. A failed allocation leaves the keys unsplit, said once.
static void ggml_sycl_fattn_dpas_dispatch(ggml_backend_sycl_context & ctx,
                                          const fattn_params &        params,
                                          const ggml_tensor *         dst) {
#ifdef GGML_SYCL_FA_DPAS_NO_KERNELS
    GGML_UNUSED(ctx);
    GGML_UNUSED(params);
    GGML_ABORT("[SYCL] fattn DPAS: %s was admitted, but this build compiled the DPAS kernels out", dst->name);
#else
    // supports_op screened the strides and view offsets from metadata; the resolved rows must start on 2-byte bounds
    // too, or the kernel reads the wrong dwords
    if (params.Q == nullptr || params.K == nullptr || params.V == nullptr || params.dst == nullptr ||
        (((uintptr_t) params.K | (uintptr_t) params.V) & 1) != 0) {
        GGML_ABORT("[SYCL] fattn DPAS: %s has an unresolved or odd-addressed operand that supports_op admitted",
                   dst->name);
    }
    dpct::queue_ptr stream   = ctx.stream();
    // this fork's nsm is the compute-unit count, 8 per Xe2 core
    const int       xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm / 8);

    fattn_xmx_v2_device_cache * cache = fattn_xmx_v2_get_or_create_cache(ctx);
    if (cache->dpas_workspace_state == 0) {
        const size_t parts_elems = ggml_sycl_fattn_dpas_parts_capacity(xe_cores);
        const size_t meta_elems  = ggml_sycl_fattn_dpas_meta_capacity(xe_cores);
        if (ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(stream, ctx.device, parts_elems * sizeof(float),
                                                                "fattn_dpas_split_parts", &cache->dpas_parts_handle) &&
            ggml_sycl_fattn_xmx_v2_alloc_split_workspace_buffer(stream, ctx.device, meta_elems * sizeof(sycl::float2),
                                                                "fattn_dpas_split_meta", &cache->dpas_meta_handle)) {
            cache->dpas_parts_elems     = parts_elems;
            cache->dpas_meta_elems      = meta_elems;
            cache->dpas_workspace_state = 1;
        } else {
            cache->dpas_parts_handle    = {};
            cache->dpas_meta_handle     = {};
            cache->dpas_workspace_state = -1;
            GGML_LOG_WARN("[SYCL] fattn DPAS: split-K workspace allocation failed on device %d; keys run unsplit\n",
                          ctx.device);
        }
    }
    float *        parts = nullptr;
    sycl::float2 * meta  = nullptr;
    if (cache->dpas_workspace_state == 1) {
        parts = static_cast<float *>(cache->dpas_parts_handle.resolve(ctx.device).ptr);
        meta  = static_cast<sycl::float2 *>(cache->dpas_meta_handle.resolve(ctx.device).ptr);
    }

    const size_t parts_capacity = parts ? cache->dpas_parts_elems : 0;
    const size_t meta_capacity  = meta ? cache->dpas_meta_elems : 0;

    ggml_sycl_fattn_dpas_launch_info info{};
    const sycl::event ev = ggml_sycl_fattn_dpas_launch(stream, ctx.device, params, parts, meta, parts_capacity,
                                                       meta_capacity, xe_cores, &info);
    if (info.nsplit > 1) {
        ggml_sycl::retain_handles_until_event({ cache->dpas_parts_handle, cache->dpas_meta_handle }, ev);
    }

    // decode-shape observation for the SYCL-graph gate: "dpas" is not on its verified allowlist, so it classifies
    // OTHER and keeps graph AUTO off for this context
    if (params.ne01 <= 1) {
        ctx.fa_decode_kernel_obs.observe("dpas");
    }
    static std::atomic<int> dpas_debug_count{ 0 };
    if (ggml_sycl_fattn_dispatch_debug_env()) {
        const int n     = dpas_debug_count.fetch_add(1, std::memory_order_relaxed) + 1;
        const int limit = ggml_sycl_fattn_dispatch_debug_limit();
        if (n <= limit) {
            fprintf(stderr,
                    "[SYCL] fattn selected [%d/%d] DPAS kv=%s D=%d ne01=%d ne11=%d ne02=%d ne12=%d G=%d q=%s "
                    "mask=%d sinks=%d nsplit=%d nr16=%d st=%d lg=%d\n",
                    n, limit, ggml_type_name(params.K_type), params.ne00, params.ne01, params.ne11, params.ne02,
                    params.ne12, params.ne02 / params.ne12, ggml_type_name(params.Q_type),
                    (int) (params.mask != nullptr), (int) (params.sinks != nullptr), info.nsplit, info.nr16, info.st,
                    (int) info.lg);
        }
    }
    if (ggml_sycl::e2e_tg_profile_enabled()) {
        ggml_sycl::e2e_tg_profile_record(ggml_sycl::e2e_tg_stage::ATTENTION, "dpas", 0.0, 0.0, 0, 1);
    }
#endif
}

// The routes that add Inkling's rel bias (ggml_flash_attn_ext_set_rel_bias). Each arm task widened it: Inkling Task 30f
// (llama.cpp-vuw7) none, Inkling Task 30g-1 (llama.cpp-j0tt) single-query F16 K/V at D <= 256 (ESIMD decode and VEC),
// Inkling Task 30h-2 (llama.cpp-baft) every route this check admits. A route that does not add the bias is closed to a
// rel op at dispatch, or its launcher refuses one.
static bool ggml_sycl_fattn_rel_routes_ready(const ggml_tensor * dst) {
    // Inkling Task 30h-2 (llama.cpp-baft): every route the supports check admits adds the bias. ESIMD decode, VEC, the
    // XMX-v2 prompt leaf and tile add it, and so do the forced XMX-v2 decode kernels under the forced names
    // (ggml_sycl_fattn_force_path_takes_rel). oneDNN, ESIMD batched, XMX-v1 and paged/auto-V2 are closed to a rel op at
    // dispatch, and DPAS and the D=512 routes decline it in ggml_sycl_flash_attn_ext_supported, through
    // ggml_sycl_fattn_has_rows_rel_or_paged_sources (llama.cpp-7bwl).
    GGML_UNUSED(dst);
    return true;
}

// Check if flash attention is supported for the given operation
bool ggml_sycl_flash_attn_ext_supported(const ggml_tensor * dst) {
    // Enabled by default; allow explicit disable for debugging/regressions.
    static const bool fa_ext_enabled = []() {
        const char * env = std::getenv("GGML_SYCL_FLASH_ATTN_EXT");
        if (!env) {
            return true;
        }
        return !(strcmp(env, "0") == 0 || strcmp(env, "false") == 0);
    }();
    if (!fa_ext_enabled) {
        return false;
    }

    // Upstream's ggml_flash_attn_ext_rows puts a K/V row list in src[5]. ggml_sycl_fattn_rows() runs such an op, and
    // make_plan() is the one answer for both: the executor aborts on an op it declines. Where the K/V may sit is a
    // placement question, asked by supports_op. The kernel takes a few query rows, not a prompt's, and the scheduler
    // would run a declined op on the CPU. resolve_fused_ops() (src/llama-context.cpp) asks at both sizes and reads a
    // decline as a capability gap: where the device runs plain flash attention it switches fused_kv_rows off and
    // attends over the whole unified cache with its mask. k-pool models (Qwen4) keep their lists, and so does a context
    // whose attention layers all have K/V in host memory.
    if (dst->src[5] != nullptr) {
        return ggml_sycl::qsa_rows::make_plan(dst).accepted;
    }

    // Upstream's compact bias (ggml_flash_attn_ext_set_bias: src[6] bias, src[7] optional bias rows, no src[8]) has no
    // route here; the rel bias below is told apart from it by src[8].
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    // Inkling's rel bias: only on the routes that add it. DPAS declines it through
    // ggml_sycl_fattn_has_rows_rel_or_paged_sources.
    if (ggml_flash_attn_ext_has_rel_bias(dst) && !ggml_sycl_fattn_rel_routes_ready(dst)) {
        return false;
    }

    // q4_0 / q8_0 K/V: admitted only through the DPAS route, which carries its own type, shape and device screen
    if (ggml_sycl_fattn_dpas_supported(dst)) {
        return true;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // Check Q type - must be F32 or F16
    if (Q->type != GGML_TYPE_F32 && Q->type != GGML_TYPE_F16) {
        return false;
    }

    // Check K/V types - F16 or FP8 E4M3 (for memory savings)
    const bool kv_is_fp8 = (ggml_sycl_type_is_fp8_e4m3(K->type) && ggml_sycl_type_is_fp8_e4m3(V->type));
    const bool kv_is_f16 = (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16);
    if (!kv_is_f16 && !kv_is_fp8) {
        return false;
    }

    // Check destination type
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    // Masked flash attention is supported; keep the gate in place via GGML_SYCL_FLASH_ATTN_EXT if needed.

    // Check head dimension. {64,128,256} always have a native kernel below.
    // D=512 is admitted when EITHER the oneDNN SDPA path (llama.cpp-jahv) or
    // the tile path (llama.cpp-dtpk) can run it -- there is no other kernel
    // for it, so ggml_sycl_flash_attn_ext() must never see a D=512 op this
    // function declined both routes for, nor accept one neither route is.
    const int D = Q->ne[0];
    if (!fattn_vec_supports_head_dim(D) &&
        !(D == 512 && (ggml_sycl_fattn_d512_onednn_admissible(dst) || ggml_sycl_fattn_d512_tile_admissible(dst)))) {
        return false;
    }

    // No flash-attention route in this backend is written for a value head size that differs from the key head size:
    // the vec and tile kernels index V with D, which leaves part of each dst row unwritten (DV > D) or writes past
    // dst (DV < D). The D=512 tile route checks DV itself, the D=512 oneDNN route does not, so the decline holds for
    // every D.
    if (V->ne[0] != D) {
        return false;
    }

    // MMA kernel handles high head counts (>32), vec kernel handles <=32
    // Both are now supported

    // Check that tensors are contiguous
    if (Q->nb[0] != ggml_type_size(Q->type)) {
        return false;
    }
    // K/V stride depends on type: 2 bytes for F16, 1 byte for FP8
    const size_t kv_elem_size = kv_is_fp8 ? sizeof(uint8_t) : sizeof(sycl::half);
    if (K->nb[0] != kv_elem_size) {
        return false;
    }
    if (V->nb[0] != kv_elem_size) {
        return false;
    }
    if (mask && mask->nb[0] != sizeof(sycl::half)) {
        return false;
    }

    return true;
}

// =============================================================================
// Shape-aware FA dispatch table (5edo8.5)
// =============================================================================

// The GGML_SYCL_FA_FORCE_PATH names whose kernels add Inkling's rel bias. A listed XMX-v2 name (decode or leaf) whose
// kernel declines the shape falls back to tile, which adds the bias too. A forced rel op with any other name takes the
// normal dispatch. "onednn" and "xmx-v1" never join (llama.cpp-7bwl). Inkling Task 30g-2 (llama.cpp-bd21) added the
// decode names, Inkling Task 30h-1 (llama.cpp-ork9) the XMX-v2 leaf names "xmx-v2", "xmx-v2-tm16" and "xmx-v2-tm8", and
// Inkling Task 30h-2 (llama.cpp-baft) "tile".
static bool ggml_sycl_fattn_force_path_takes_rel(const char * force) {
    const char * const names[] = {
        "vec",
        "esimd",
        "xmx-v2-decode",
        "xmx-v2-m1n64",
        "xmx-v2-decode-gqa",
        "xmx-v2-gqa",
        "xmx-v2-decode-gqa-split-packed",
        "xmx-v2-decode-gqa-split-packed-k32",
        "xmx-v2-decode-gqa-split-packed-k16",
        "xmx-v2-gqa-split-packed",
        "xmx-v2-gqa-split-packed-k32",
        "xmx-v2-gqa-split-packed-k16",
        "xmx-v2",
        "xmx-v2-tm16",
        "xmx-v2-tm8",
        "tile",
    };
    for (const char * n : names) {
        if (strcmp(force, n) == 0) {
            return true;
        }
    }
    return false;
}

// Dispatcher that selects appropriate kernel based on head dimension and GPU capabilities
template <int D, typename Q_type>
static void ggml_sycl_flash_attn_ext_dispatch_ncols(ggml_backend_sycl_context & ctx, const fattn_params & params) {
    dpct::queue_ptr stream = ctx.stream();

    // Select ncols based on batch size (ne01 = number of queries)
    const int ne01          = params.ne01;
    float     logit_softcap = params.logit_softcap;

    // Runtime kernel selection based on GPU capabilities
    // Check if the device has XMX (Intel matrix extension) support
    sycl::device dev                = stream->get_device();
    bool         use_xmx            = gpu_has_xmx(dev);
    const auto   fast_decode_policy = ggml_sycl_fattn_fast_decode_policy(params, D);
    const bool   fast_esimd_decode =
        fast_decode_policy.fast_esimd_safe && g_sycl_fa_esimd_enabled && fattn_esimd_f16_available();
    const bool safe_decode =
        g_sycl_fa_safe_decode_enabled && ne01 <= 1 && (g_sycl_fa_safe_decode_forced || !fast_esimd_decode);
    if (safe_decode) {
        use_xmx = false;
    }
    {
        static const bool force_no_xmx = []() {
            const char * env = std::getenv("GGML_SYCL_FA_NO_XMX");
            return env && std::atoi(env) != 0;
        }();
        if (force_no_xmx) {
            use_xmx = false;
        }
    }

    // Helper macro to dispatch softcap — defined here so FA_FORCE_PATH can use it.
    // v2 variant: dispatcher takes `ctx` first and returns bool (XMX-v2 pattern).
#define DISPATCH_NCOLS(NCOLS, LAUNCHER)                    \
    if (logit_softcap == 0.0f) {                           \
        LAUNCHER<D, NCOLS, false, Q_type>(params, stream); \
    } else {                                               \
        LAUNCHER<D, NCOLS, true, Q_type>(params, stream);  \
    }

#define DISPATCH_NCOLS_BATCH_KV(NCOLS, BATCH_KV, LAUNCHER)           \
    if (logit_softcap == 0.0f) {                                     \
        LAUNCHER<D, NCOLS, false, Q_type, BATCH_KV>(params, stream); \
    } else {                                                         \
        LAUNCHER<D, NCOLS, true, Q_type, BATCH_KV>(params, stream);  \
    }

// Same but launcher takes `ctx` first and returns bool (XMX-v2 pattern).
#define DISPATCH_NCOLS_CTX_ACC(NCOLS, LAUNCHER, ACC_T)                                 \
    if (logit_softcap == 0.0f) {                                                       \
        v2_dispatched = LAUNCHER<D, NCOLS, false, Q_type, ACC_T>(ctx, params, stream); \
    } else {                                                                           \
        v2_dispatched = LAUNCHER<D, NCOLS, true, Q_type, ACC_T>(ctx, params, stream);  \
    }

#define DISPATCH_NCOLS_CTX_ACC_VARIANT(NCOLS, LAUNCHER, ACC_T, VARIANT)                         \
    if (logit_softcap == 0.0f) {                                                                \
        v2_dispatched = LAUNCHER<D, NCOLS, false, Q_type, ACC_T>(ctx, params, stream, VARIANT); \
    } else {                                                                                    \
        v2_dispatched = LAUNCHER<D, NCOLS, true, Q_type, ACC_T>(ctx, params, stream, VARIANT);  \
    }

    // ---- Debug trace: gated by GGML_SYCL_FA_DISPATCH_DEBUG, limited by GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT ----
    // Both variables are read once per process by the accessors above.
    static std::atomic<int> fattn_dispatch_debug_count = 0;
    const bool              fattn_dispatch_debug_env   = ggml_sycl_fattn_dispatch_debug_env();

    int        dispatch_debug_counter = fattn_dispatch_debug_count.fetch_add(1, std::memory_order_relaxed) + 1;
    int        debug_limit            = ggml_sycl_fattn_dispatch_debug_limit();
    const bool dispatch_debug_enabled = fattn_dispatch_debug_env && dispatch_debug_counter <= debug_limit;

    auto dispatch_debug_kernel = [&](const char * kernel) {
        // llama.cpp-dyi3: OBSERVE (not predict) which kernel family a
        // decode-shape (ne01<=1) FA op actually reached. This is the
        // dispatcher's own choke point (every exit path in this function
        // calls it), so recording here -- unconditionally, not gated by
        // dispatch_debug_enabled -- is the single authority the SYCL-graph
        // gate (ggml-sycl.cpp) reads instead of maintaining a second,
        // independently-derived eligibility classifier that could drift
        // from this dispatcher's real decisions.
        if (ne01 <= 1) {
            ctx.fa_decode_kernel_obs.observe(kernel);
        }
        if (dispatch_debug_enabled) {
            // ne11 (KV length) and the mask extents are the shape terms that
            // actually bound the kernels' KV loops; without them a "selected"
            // line cannot distinguish a correct dispatch from one handed an
            // absurd loop bound. Cheap to print, and only under the env gate.
            fprintf(stderr,
                    "[SYCL] fattn selected [%d/%d] %s D=%d ne01=%d ne11=%d ne02=%d ne12=%d "
                    "mask=%d ne30=%d ne31=%d ne32=%d ne33=%d nb31=%d softcap=%.6g n_seqs=%d "
                    "safe_decode=%d fast_esimd_safe=%d\n",
                    dispatch_debug_counter, debug_limit, kernel, D, ne01, params.ne11, params.ne02, params.ne12,
                    (int) (params.mask != nullptr), params.ne30, params.ne31, params.ne32, params.ne33, params.nb31,
                    params.logit_softcap, params.n_seqs, (int) safe_decode,
                    (int) fast_decode_policy.fast_esimd_safe);
        }
        if (ggml_sycl::e2e_tg_profile_enabled()) {
            ggml_sycl::e2e_tg_profile_record(ggml_sycl::e2e_tg_stage::ATTENTION, kernel, 0.0, 0.0, 0, 1);
        }
    };
    if (dispatch_debug_enabled) {
        const char * selected = safe_decode ? "(safe)" :
                                ne01 <= 1   ? "ne1=1" :
                                ne01 <= 2   ? "ne1<=2" :
                                ne01 <= 4   ? "ne1<=4" :
                                ne01 <= 16  ? "ne1<=16" :
                                              "ne1>16";
        fprintf(stderr,
                "[SYCL] fattn dispatch [%d/%d] D=%d %s xmx=%d safe_decode=%d fast_esimd_safe=%d forced_safe=%d\n",
                dispatch_debug_counter, debug_limit, D, selected, (int) use_xmx, (int) safe_decode,
                (int) fast_decode_policy.fast_esimd_safe, (int) g_sycl_fa_safe_decode_forced);
    }

    auto can_use_esimd_batched_pp = [&](bool ignore_safe_decode) -> bool {
        if constexpr (D != 64) {
            return false;
        } else {
            if (params.rel.table) {
                return false;  // no rel bias arm (llama.cpp-7bwl)
            }
            if (!ignore_safe_decode && safe_decode) {
                return false;
            }
            if (ne01 <= 1 || !g_sycl_fa_esimd_enabled || !fattn_esimd_f16_available()) {
                return false;
            }
            if (params.kv_is_fp8 || params.K_type != GGML_TYPE_F16 || params.V_type != GGML_TYPE_F16) {
                return false;
            }
            if (params.Q_type != GGML_TYPE_F16 && params.Q_type != GGML_TYPE_F32) {
                return false;
            }
            if (params.mask != nullptr && params.mask_type != GGML_TYPE_F16) {
                return false;
            }
            if (params.max_bias != 0.0f) {
                return false;
            }
            if (params.use_paged_attn || params.use_paged_layout || params.block_table != nullptr ||
                params.seq_lens != nullptr) {
                return false;
            }
            if (params.n_seqs > 1 || params.seq_q_offsets != nullptr || params.seq_kv_offsets != nullptr ||
                params.q_seq_ids != nullptr || params.kv_seq_ids != nullptr) {
                return false;
            }
            if (params.multi_token_decode || params.q_positions != nullptr) {
                return false;
            }
            if (params.ne12 <= 0 || params.ne02 <= 0 || params.ne02 % params.ne12 != 0) {
                return false;
            }

            const size_t local_mem_size = (size_t) dev.get_info<sycl::info::device::local_mem_size>();
            return local_mem_size >= fattn_esimd_batched_slm_bytes<D>();
        }
    };

    auto can_use_xmx_v2_d64_batched_pp = [&]() -> bool {
        if constexpr (D != 64) {
            return false;
        } else {
            // XMX-v2 is currently proven for real PP batches. Tiny multi-query
            // batches stay on ESIMD until separately measured.
            if (!use_xmx || safe_decode || ne01 < 64 || !fattn_xmx_v2_f16_available()) {
                return false;
            }
            if (params.kv_is_fp8 || params.K_type != GGML_TYPE_F16 || params.V_type != GGML_TYPE_F16) {
                return false;
            }
            if (params.Q_type != GGML_TYPE_F16 && params.Q_type != GGML_TYPE_F32) {
                return false;
            }
            if (params.mask != nullptr && params.mask_type != GGML_TYPE_F16) {
                return false;
            }
            if (params.max_bias != 0.0f) {
                return false;
            }
            if (params.use_paged_attn || params.use_paged_layout || params.block_table != nullptr ||
                params.seq_lens != nullptr) {
                return false;
            }
            if (params.n_seqs > 1 || params.seq_q_offsets != nullptr || params.seq_kv_offsets != nullptr ||
                params.q_seq_ids != nullptr || params.kv_seq_ids != nullptr) {
                return false;
            }
            if (params.multi_token_decode || params.q_positions != nullptr) {
                return false;
            }
            return params.ne12 > 0 && params.ne02 > 0 && params.ne02 % params.ne12 == 0;
        }
    };

    auto can_use_xmx_v1_runtime = [&]() -> bool {
        // XMX-v1 is the old diagnostic kernel.  It still has measurable drift
        // on GPT-OSS sink+softcap shapes and D128 ragged query tails, so only
        // allow it for the simple full-8-query D=128 PP shape family it was
        // historically used for. Everything else must use v2 or a later proven
        // path.
        if constexpr (D != 128) {
            return false;
        } else {
            // no rel bias arm (llama.cpp-7bwl)
            return params.rel.table == nullptr && ne01 >= 8 && ne01 % 8 == 0 && params.sinks == nullptr &&
                   params.logit_softcap == 0.0f && !params.kv_is_fp8 && !params.use_paged_attn &&
                   !params.use_paged_layout && params.block_table == nullptr && params.seq_lens == nullptr &&
                   params.n_seqs <= 1 && params.seq_q_offsets == nullptr && params.seq_kv_offsets == nullptr &&
                   params.q_seq_ids == nullptr && params.kv_seq_ids == nullptr && !params.multi_token_decode &&
                   params.q_positions == nullptr;
        }
    };

#if GGML_SYCL_DNNL
    auto onednn_layout_reason_name = [](ggml_sycl_onednn_fa_layout_reason reason) {
        switch (reason) {
            case ggml_sycl_onednn_fa_layout_reason::OK:
                return "ok";
            case ggml_sycl_onednn_fa_layout_reason::BELOW_MIN_NCOLS:
                return "below-min-ncols";
            case ggml_sycl_onednn_fa_layout_reason::SINKS_UNSUPPORTED:
                return "sinks-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::SOFTCAP_UNSUPPORTED:
                return "softcap-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::MAX_BIAS_UNSUPPORTED:
                return "max-bias-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::FP8_KV_UNSUPPORTED:
                return "fp8-kv-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::MULTI_SEQ_UNSUPPORTED:
                return "multi-seq-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::BATCH_UNSUPPORTED:
                return "batch-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::PAGED_UNSUPPORTED:
                return "paged-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::UNSUPPORTED_D:
                return "unsupported-D";
            case ggml_sycl_onednn_fa_layout_reason::EMPTY_KV:
                return "empty-kv";
            case ggml_sycl_onednn_fa_layout_reason::KV_NC_STRIDE_MISMATCH:
                return "kv-nc-stride-mismatch";
            case ggml_sycl_onednn_fa_layout_reason::HEAD_RATIO_UNSUPPORTED:
                return "head-ratio-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::Q_TYPE_UNSUPPORTED:
                return "q-type-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::K_TYPE_UNSUPPORTED:
                return "k-type-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::V_TYPE_UNSUPPORTED:
                return "v-type-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::MASK_TYPE_UNSUPPORTED:
                return "mask-type-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::MASK_PER_HEAD_UNSUPPORTED:
                return "mask-per-head-unsupported";
            case ggml_sycl_onednn_fa_layout_reason::SCALE_UNSUPPORTED:
                return "scale-not-inv-sqrt-d";
        }
        return "unknown";
    };
#endif

    // ---- GGML_SYCL_FA_FORCE_PATH: override all shape-based kernel selection ----
    {
        const char * force = ggml_sycl_fattn_force_path();  // read once per process
        // a rel op takes only the forced names whose kernels add the bias; any other name takes the normal dispatch
        if (force && (params.rel.table == nullptr || ggml_sycl_fattn_force_path_takes_rel(force))) {
            bool force_known = false;

            if (strcmp(force, "vec") == 0) {
                force_known = true;
                if (!params.kv_is_fp8 && ne01 <= 1 && D <= 256) {
                    GGML_SYCL_KTRACE("fattn FORCE=vec", " D=%d ncols=1 ne01=%d", D, ne01);
                    dispatch_debug_kernel("force_vec_f16");
                    DISPATCH_NCOLS(1, launch_fattn_vec_f16);
                    return;
                }
                if (dispatch_debug_enabled) {
                    fprintf(stderr,
                            "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=vec deferred; requires f16/f32 single-query "
                            "decode with D<=256 (ne01=%d D=%d kv_fp8=%d)\n",
                            ne01, D, (int) params.kv_is_fp8);
                }
            }
#if GGML_SYCL_DNNL
            if (strcmp(force, "onednn") == 0 && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled) {
                force_known                                     = true;
                const bool                            multi_seq = (params.n_seqs > 1);
                const ggml_sycl_onednn_fa_layout_plan plan =
                    ggml_sycl_flash_attn_ext_onednn_plan(params, params.ne02, params.ne12, params.kv_is_fp8, multi_seq);
                if (plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT ||
                    plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {
                    GGML_SYCL_KTRACE("fattn FORCE=onednn", " D=%d ne01=%d ne11=%d materialize=%d", D, ne01, params.ne11,
                                     (int) (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED));
                    if (ggml_sycl_flash_attn_ext_onednn(ctx, params)) {
                        dispatch_debug_kernel("force_onednn");
                        return;
                    }
                    if (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {
                        fprintf(stderr,
                                "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=onednn MATERIALIZE_REQUIRED_BUT_UNAVAILABLE "
                                "reason=%s\n",
                                onednn_layout_reason_name(plan.reason));
                    }
                } else {
                    fprintf(
                        stderr,
                        "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=onednn REJECTED unsupported layout: kind=%d reason=%s\n",
                        (int) plan.kind, onednn_layout_reason_name(plan.reason));
                }
            }
#endif
            if (strcmp(force, "xmx-v1") == 0) {
                // v1 kernel — kept for A/B comparison only — use GGML_SYCL_FA_XMX_V1 instead
                force_known = true;
                if (can_use_xmx_v1_runtime()) {
                    GGML_SYCL_KTRACE("fattn FORCE=xmx-v1", " D=%d ncols=%d ne01=%d", D, 8, ne01);
                    dispatch_debug_kernel("force_xmx_v1_f16");
                    DISPATCH_NCOLS(8, launch_fattn_xmx_f16);
                    return;
                }
                if (dispatch_debug_enabled) {
                    fprintf(stderr,
                            "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=xmx-v1 rejected for D=%d ne01=%d sinks=%d "
                            "softcap=%.6g fp8=%d; falling through\n",
                            D, ne01, params.sinks != nullptr, params.logit_softcap, (int) params.kv_is_fp8);
                }
            }
            if (strcmp(force, "xmx-v2-decode") == 0 || strcmp(force, "xmx-v2-m1n64") == 0) {
                force_known      = true;
                bool decode_sent = false;
                if constexpr (D == 64) {
                    if (ne01 <= 1 && !safe_decode) {
                        GGML_SYCL_KTRACE("fattn FORCE=xmx-v2-decode", " D=%d ne01=%d", D, ne01);
                        if (logit_softcap == 0.0f) {
                            decode_sent = launch_fattn_xmx_v2_decode_m1n64<D, false, Q_type>(ctx, params, stream);
                        } else {
                            decode_sent = launch_fattn_xmx_v2_decode_m1n64<D, true, Q_type>(ctx, params, stream);
                        }
                    }
                }
                dispatch_debug_kernel(decode_sent ? "force_xmx_v2_decode_m1n64" : "force_xmx_v2_decode_m1n64_rejected");
                if (decode_sent) {
                    return;
                }
                if (ne01 <= 1) {
                    DISPATCH_NCOLS(1, launch_fattn_tile_f16);
                    return;
                }
            }
            if (strcmp(force, "xmx-v2-decode-gqa") == 0 || strcmp(force, "xmx-v2-gqa") == 0) {
                force_known      = true;
                bool decode_sent = false;
                if constexpr (D == 64) {
                    if (ne01 <= 1 && !safe_decode) {
                        GGML_SYCL_KTRACE("fattn FORCE=xmx-v2-decode-gqa", " D=%d ne01=%d", D, ne01);
                        if (logit_softcap == 0.0f) {
                            decode_sent = launch_fattn_xmx_v2_decode_gqa<D, false, Q_type>(ctx, params, stream);
                        } else {
                            decode_sent = launch_fattn_xmx_v2_decode_gqa<D, true, Q_type>(ctx, params, stream);
                        }
                    }
                }
                dispatch_debug_kernel(decode_sent ? "force_xmx_v2_decode_gqa" : "force_xmx_v2_decode_gqa_rejected");
                if (decode_sent) {
                    return;
                }
                if (ne01 <= 1) {
                    DISPATCH_NCOLS(1, launch_fattn_tile_f16);
                    return;
                }
            }
            if (strcmp(force, "xmx-v2-decode-gqa-split-packed") == 0 ||
                strcmp(force, "xmx-v2-decode-gqa-split-packed-k32") == 0 ||
                strcmp(force, "xmx-v2-decode-gqa-split-packed-k16") == 0 ||
                strcmp(force, "xmx-v2-gqa-split-packed") == 0 || strcmp(force, "xmx-v2-gqa-split-packed-k32") == 0 ||
                strcmp(force, "xmx-v2-gqa-split-packed-k16") == 0) {
                force_known      = true;
                bool decode_sent = false;
                if constexpr (D == 64) {
                    if (ne01 <= 1 && !safe_decode) {
                        const bool force_tk16 = strstr(force, "k16") != nullptr;
                        const bool force_tk32 = strstr(force, "k32") != nullptr;
                        const bool k_device_resident =
                            ggml_sycl_is_device_ptr(params.K) ||
                            ggml_sycl_probe_alloc_type_any_context(params.K) == sycl::usm::alloc::device;
                        const bool v_device_resident =
                            ggml_sycl_is_device_ptr(params.V) ||
                            ggml_sycl_probe_alloc_type_any_context(params.V) == sycl::usm::alloc::device;
                        const ggml_sycl_fattn_xmx_decode_kv_layout_plan plan =
                            ggml_sycl_flash_attn_ext_xmx_decode_kv_layout_plan(params, D, dev, k_device_resident,
                                                                               v_device_resident);
                        if (plan.kind == ggml_sycl_fattn_xmx_decode_kv_layout_kind::PACKED_K_MEM_HANDLE) {
                            fattn_xmx_v2_device_cache * cache = fattn_xmx_v2_get_or_create_cache(ctx);
                            const int n_partitions = ggml_sycl_fattn_xmx_packed_k_n_blocks(params.ne11);
                            const int selected_tk = force_tk16 ? 16 : force_tk32 ? 32 : plan.preferred_tk;
                            float *   partial_max = nullptr;
                            float *   partial_sum = nullptr;
                            float *   partial_out = nullptr;
                            ggml_sycl_fattn_xmx_packed_k_snapshot sidecar_snapshot{};
                            const bool used_sidecar =
                                ggml_sycl_fattn_xmx_find_packed_k_sidecar_snapshot(params, ctx.device, &sidecar_snapshot);
                            ggml_sycl_fattn_xmx_packed_k * packed_k = nullptr;
                            if (!used_sidecar &&
                                ggml_sycl_fattn_xmx_materialize_packed_k(params, plan, ctx.device, stream,
                                                                         &cache->forced_split_packed_k)) {
                                packed_k = &cache->forced_split_packed_k;
                            }
                            if ((used_sidecar || packed_k != nullptr) &&
                                ggml_sycl_fattn_xmx_v2_ensure_split_workspace(
                                    ctx, params, D, n_partitions, stream, &partial_max, &partial_sum, &partial_out)) {
                                if (dispatch_debug_enabled) {
                                    fprintf(stderr,
                                            "[SYCL] fattn packed-K force path: tk=%d sidecar=%d k_view_offs=%zu "
                                            "n_partitions=%d\n",
                                            selected_tk, (int) used_sidecar, params.K_view_offs, n_partitions);
                                }
                                GGML_SYCL_KTRACE("fattn FORCE=xmx-v2-gqa-split-packed",
                                                 " D=%d ne01=%d tk=%d sidecar=%d", D, ne01, selected_tk,
                                                 used_sidecar ? 1 : 0);
                                if (logit_softcap == 0.0f) {
                                    decode_sent = selected_tk == 16 ?
                                                      (used_sidecar ?
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, false, Q_type, 16>(
                                                               ctx, params, stream, &sidecar_snapshot, partial_max,
                                                               partial_sum, partial_out, n_partitions) :
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, false, Q_type, 16>(
                                                               ctx, params, stream, packed_k, partial_max, partial_sum,
                                                               partial_out, n_partitions)) :
                                                      (used_sidecar ?
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, false, Q_type, 32>(
                                                               ctx, params, stream, &sidecar_snapshot, partial_max,
                                                               partial_sum, partial_out, n_partitions) :
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, false, Q_type, 32>(
                                                               ctx, params, stream, packed_k, partial_max, partial_sum,
                                                               partial_out, n_partitions));
                                } else {
                                    decode_sent = selected_tk == 16 ?
                                                      (used_sidecar ?
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, true, Q_type, 16>(
                                                               ctx, params, stream, &sidecar_snapshot, partial_max,
                                                               partial_sum, partial_out, n_partitions) :
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, true, Q_type, 16>(
                                                               ctx, params, stream, packed_k, partial_max, partial_sum,
                                                               partial_out, n_partitions)) :
                                                      (used_sidecar ?
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, true, Q_type, 32>(
                                                               ctx, params, stream, &sidecar_snapshot, partial_max,
                                                               partial_sum, partial_out, n_partitions) :
                                                           launch_fattn_xmx_v2_decode_gqa_split_packed_tk<D, true, Q_type, 32>(
                                                               ctx, params, stream, packed_k, partial_max, partial_sum,
                                                               partial_out, n_partitions));
                                }
                                if (decode_sent && used_sidecar && sidecar_snapshot.handle.valid()) {
                                    ggml_sycl::retain_handles_until_event({ sidecar_snapshot.handle },
                                                                          sidecar_snapshot.ready_event);
                                }
                            }
                        } else if (dispatch_debug_enabled) {
                            fprintf(stderr,
                                    "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=%s rejected packed-K plan kind=%d reason=%d "
                                    "k_device=%d v_device=%d\n",
                                    force, (int) plan.kind, (int) plan.reason, (int) k_device_resident,
                                    (int) v_device_resident);
                        }
                    }
                }
                dispatch_debug_kernel(decode_sent ? "force_xmx_v2_decode_gqa_split_packed" :
                                                    "force_xmx_v2_decode_gqa_split_packed_rejected");
                if (decode_sent) {
                    return;
                }
                if (ne01 <= 1) {
                    DISPATCH_NCOLS(1, launch_fattn_tile_f16);
                    return;
                }
            }
            if (strcmp(force, "xmx-v2") == 0 || strcmp(force, "xmx-v2-tm16") == 0 || strcmp(force, "xmx-v2-tm8") == 0) {
                force_known               = true;
                const int  forced_variant = strcmp(force, "xmx-v2-tm16") == 0 ? 1 :
                                            strcmp(force, "xmx-v2-tm8") == 0  ? 0 :
                                                                                -1;
                const bool use_f32_acc    = (params.prec == GGML_PREC_F32 || params.max_bias != 0.0f);
                bool       v2_dispatched  = false;

                if (ne01 <= 1) {
                    GGML_SYCL_KTRACE("fattn FORCE=xmx-v2", " D=%d ncols=1 ne01=%d variant=%d", D, ne01, forced_variant);
                    if (use_f32_acc) {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(1, launch_fattn_xmx_v2_f16_variant, float, forced_variant);
                    } else {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(1, launch_fattn_xmx_v2_f16_variant, afloat, forced_variant);
                    }
                    dispatch_debug_kernel(v2_dispatched ? "force_xmx_v2_f16_ncols1" :
                                                          "force_xmx_v2_f16_ncols1_rejected");
                    if (!v2_dispatched) {
                        DISPATCH_NCOLS(1, launch_fattn_tile_f16);
                    }
                } else if (ne01 <= 2) {
                    GGML_SYCL_KTRACE("fattn FORCE=xmx-v2", " D=%d ncols=2 ne01=%d variant=%d", D, ne01, forced_variant);
                    if (use_f32_acc) {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(2, launch_fattn_xmx_v2_f16_variant, float, forced_variant);
                    } else {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(2, launch_fattn_xmx_v2_f16_variant, afloat, forced_variant);
                    }
                    dispatch_debug_kernel(v2_dispatched ? "force_xmx_v2_f16_ncols2" :
                                                          "force_xmx_v2_f16_ncols2_rejected");
                    if (!v2_dispatched) {
                        DISPATCH_NCOLS(2, launch_fattn_tile_f16);
                    }
                } else if (ne01 <= 4) {
                    GGML_SYCL_KTRACE("fattn FORCE=xmx-v2", " D=%d ncols=8 ne01=%d variant=%d", D, ne01, forced_variant);
                    if (use_f32_acc) {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(8, launch_fattn_xmx_v2_f16_variant, float, forced_variant);
                    } else {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(8, launch_fattn_xmx_v2_f16_variant, afloat, forced_variant);
                    }
                    dispatch_debug_kernel(v2_dispatched ? "force_xmx_v2_f16_ncols8" :
                                                          "force_xmx_v2_f16_ncols8_rejected");
                    if (!v2_dispatched) {
                        DISPATCH_NCOLS(4, launch_fattn_tile_f16);
                    }
                } else {
                    GGML_SYCL_KTRACE("fattn FORCE=xmx-v2", " D=%d ncols=16 ne01=%d variant=%d", D, ne01,
                                     forced_variant);
                    if (use_f32_acc) {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(16, launch_fattn_xmx_v2_f16_variant, float, forced_variant);
                    } else {
                        DISPATCH_NCOLS_CTX_ACC_VARIANT(16, launch_fattn_xmx_v2_f16_variant, afloat, forced_variant);
                    }
                    dispatch_debug_kernel(v2_dispatched ? "force_xmx_v2_f16_ncols16" :
                                                          "force_xmx_v2_f16_ncols16_rejected");
                    if (!v2_dispatched) {
                        DISPATCH_NCOLS(8, launch_fattn_tile_f16);
                    }
                }
                return;
            }
            if (strcmp(force, "esimd") == 0) {
                force_known = true;
                if (g_sycl_fa_esimd_enabled && fattn_esimd_f16_available()) {
                    if (ne01 <= 1) {
                        GGML_SYCL_KTRACE("fattn FORCE=esimd", " D=%d ne01=%d", D, ne01);
                        dispatch_debug_kernel("force_esimd_f16");
                        fattn_esimd_f16<D, Q_type>(params, *stream);
                        return;
                    }
                    if (can_use_esimd_batched_pp(true)) {
                        GGML_SYCL_KTRACE("fattn FORCE=esimd_batched", " D=%d ne01=%d", D, ne01);
                        dispatch_debug_kernel("force_esimd_f16_batched");
                        fattn_esimd_f16_batched<D, Q_type>(params, *stream);
                        return;
                    }
                }
                if (dispatch_debug_enabled) {
                    fprintf(stderr,
                            "[SYCL] fattn: GGML_SYCL_FA_FORCE_PATH=esimd unavailable for D=%d ne01=%d; falling "
                            "through\n",
                            D, ne01);
                }
            }
            if (strcmp(force, "tile") == 0) {
                force_known = true;
                GGML_SYCL_KTRACE("fattn FORCE=tile", " D=%d ncols=%d ne01=%d", D, 8, ne01);
                dispatch_debug_kernel("force_tile_f16");
                DISPATCH_NCOLS(8, launch_fattn_tile_f16);
                return;
            }
            if (!force_known) {
                fprintf(stderr, "[SYCL] fattn: unknown GGML_SYCL_FA_FORCE_PATH=%s, falling through\n", force);
            }
        }
    }

    // ---- ESIMD decode dispatch (uses explicit SIMD operations) ----
    // Single query (ne01 <= 1): +7% speedup for decode on Mistral 7B.
    // Batched D=64 PP is selected below after oneDNN has had first refusal.
    if (!safe_decode && fast_esimd_decode) {
        if (ne01 <= 1) {
            // Partitioned kernel: each thread processes disjoint KV ranges
            GGML_SYCL_KTRACE("fattn_esimd_f16", " D=%d ne01=%d", D, ne01);
            dispatch_debug_kernel("esimd_f16");
            fattn_esimd_f16<D, Q_type>(params, *stream);
            return;
        }
    }

    // VEC path: deterministic-by-construction TG fast path (zero SLM, register-only).
    // ncols == 1 covers TG; D <= 256 covers gpt-oss-20b (D=64), Mistral/Llama (D=128), Gemma (D=256).
    // This path IS the deterministic default for TG — safe_decode uses the scalar MMA fallback
    // only when GGML_SYCL_FA_SAFE_DECODE is explicitly left at default (true).
    // VEC replaces BOTH the racy XMX (ne01=1 wastes 7/8 tile) and the safe_decode scalar default.
    if (!params.kv_is_fp8 && ne01 <= 1 && D <= 256) {
        GGML_SYCL_KTRACE("fattn_vec_f16", " D=%d ncols=1 ne01=%d", D, ne01);
        dispatch_debug_kernel("vec_f16");
        DISPATCH_NCOLS(1, launch_fattn_vec_f16);
        return;
    }

#if GGML_SYCL_DNNL
    // oneDNN graph SDPA path: fused MatMul→Divide→Add→SoftMax→MatMul on Xe2.
    // Eligible for non-GQA and nc==D shapes DIRECTly.  Mistral-like GQA (nc≠D)
    // is NOT retired: oneDNN's 4-D strided layout cannot represent
    // non-contiguous nc-D K planes, so the planner returns MATERIALIZE_REQUIRED
    // (fattn-onednn.cpp) and a unified-cache-backed materializer builds dense
    // f16 K/V first -- the accepted plan kinds below are DIRECT *and*
    // MATERIALIZE_REQUIRED.  Verified live on Mistral Q4_0: 32 dispatches per
    // generation, "oneDNN MATERIALIZED D=128 ne01=16 ne11=256 H_q=32 H_kv=8",
    // completion gate correct.  Disabling the path (GGML_SYCL_FA_ONEDNN=0)
    // costs ~39% of pp512 on the B50.
    //
    // Historical note: an earlier revision retired GQA here outright and gated
    // re-entry behind GGML_SYCL_FA_ONEDNN_ALLOW, because the pre-materializer
    // direct path corrupted Mistral completions.  That getenv was removed in
    // 3c8f296fd and the materializer landed in 16a241dd1; the variable no
    // longer exists anywhere, so do not reintroduce it as a "safety" switch.
    // Other eligibility: no sinks, no softcap, f16 KV, D ≤ 512, not multi-
    // seq, not paged-v2, not safe_decode. The paged-v2 block layout stores
    // K/V as [D, block_size, n_blocks] rather than the contiguous [D, n_kv]
    // that the oneDNN graph expects. Paged-v2 keeps its own dispatch path
    // below and must win before the oneDNN branch considers the op.
    // Ineligible: gpt-oss-20b (sinks+softcap), Gemma-2 (softcap), FP8 KV.
    // Falls back to kernel path if oneDNN compile fails or during graph recording.
    // no rel bias arm (llama.cpp-7bwl)
    if (!safe_decode && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled && params.rel.table == nullptr) {
        const bool                            multi_seq = (params.n_seqs > 1);
        const ggml_sycl_onednn_fa_layout_plan plan      = ggml_sycl_flash_attn_ext_onednn_plan(params,
                                                                                               params.ne02,  // H_q
                                                                                               params.ne12,  // H_kv
                                                                                               params.kv_is_fp8, multi_seq);
        if (plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT ||
            plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {
            GGML_SYCL_KTRACE("fattn_onednn", " D=%d ne01=%d ne11=%d H_q=%d H_kv=%d materialize=%d", D, ne01,
                             params.ne11, params.ne02, params.ne12,
                             (int) (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED));
            if (ggml_sycl_flash_attn_ext_onednn(ctx, params)) {
                dispatch_debug_kernel("onednn");
                return;
            }
            if (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED && fattn_dispatch_debug_env &&
                dispatch_debug_counter <= debug_limit) {
                fprintf(
                    stderr,
                    "[SYCL] fattn: oneDNN MATERIALIZE_REQUIRED_BUT_UNAVAILABLE; falling back to native FA: reason=%s\n",
                    onednn_layout_reason_name(plan.reason));
            }
        }
    }
#endif  // GGML_SYCL_DNNL

    // Batched D=64 PP: XMX-v2 is the default when the shape/capability guards
    // match. B50 GPT-OSS profiling in llama.cpp-v90xn.32.6 measured the v2
    // kernel ahead of ESIMD for PP, while decode/TG stayed faster on ESIMD/VEC.
    // The v2 launcher still owns the per-device matrix/SLM fit check; rejection
    // falls through to ESIMD without requiring an environment override.
    // can_use_xmx_v2_d64_batched_pp is false for any D but 64, and the constexpr
    // keeps the D=128 and D=256 ncols=32 leaves, which nothing runs, out of the
    // build. Inkling Task 30h-1b (llama.cpp-ldk4)
    if constexpr (D == 64) {
        if (can_use_xmx_v2_d64_batched_pp()) {
            bool v2_dispatched = false;
            // D=64 batched PP is bandwidth/occupancy limited on Xe.  Microbenchmarks
            // for GPT-OSS-like sinks/softcap shapes show the build-time afloat
            // accumulator keeps public-layout error below 2e-4.  NCOLS=32 reuses
            // each K/V tile across a wider query block and cuts pp512+sinks+softcap
            // latency from ~7.8 ms/layer (f32,ncols16) to ~1.9 ms/layer.
            GGML_SYCL_KTRACE("fattn_xmx_v2_f16_pp", " D=%d ncols=32 ne01=%d prec=%d acc=afloat", D, ne01,
                             (int) params.prec);
            DISPATCH_NCOLS_CTX_ACC(32, launch_fattn_xmx_v2_f16, afloat);
            dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_pp_ncols32" : "xmx_v2_f16_pp_ncols32_rejected");
            if (v2_dispatched) {
                return;
            }
        }
    }

    // Batched ESIMD D=64 PP fallback. This remains the proven fallback for
    // devices without XMX-v2 support or shapes rejected by the v2 launcher.
    if (can_use_esimd_batched_pp(false)) {
        GGML_SYCL_KTRACE("fattn_esimd_f16_batched", " D=%d ne01=%d slm=%zu", D, ne01,
                         fattn_esimd_batched_slm_bytes<D>());
        dispatch_debug_kernel("esimd_f16_batched");
        fattn_esimd_f16_batched<D, Q_type>(params, *stream);
        return;
    }

    if constexpr (D == 128) {
        // B580 driver timeouts were reproduced on the Mistral warmup shape
        // D=128/ne01=2 through XMX-v2. Keep the small ragged multi-query batches
        // that oneDNN declines on TILE; the ones it takes returned above, and TG
        // ne01=1 uses VEC.
        if (use_xmx && !params.kv_is_fp8 && ne01 > 1 && ne01 < 8) {
            use_xmx = false;
            dispatch_debug_kernel("tile_guard_d128_small_multiquery");
        }
    }

    // Dispatch remaining shapes based on GPU capabilities.
    // XMX-v2 (fattn-xmx-f16-v2.hpp) has no SLM aliasing and is the XMX-capable
    // path for every shape not claimed by the proven fast paths above,
    // including simple D=128 PP. XMX-v1 gives non-deterministic, intermittently
    // wrong output there (bit-identical inputs produce a different dst on every
    // call; llama.cpp-b1ov), so it runs only behind the A/B opt-ins below:
    //   GGML_SYCL_FA_XMX_V1=1     any shape can_use_xmx_v1_runtime() accepts
    //   GGML_SYCL_FA_XMX_V1_PP=1  simple D=128 PP
    if (use_xmx) {
        static const bool force_xmx_v1 = ggml_sycl_fattn_xmx_v1_force_enabled(std::getenv("GGML_SYCL_FA_XMX_V1"));
        static const bool simple_pp_xmx_v1_requested =
            ggml_sycl_fattn_xmx_v1_simple_pp_requested(std::getenv("GGML_SYCL_FA_XMX_V1_PP"));
        const bool xmx_v1_supported = can_use_xmx_v1_runtime();
        const bool simple_pp_xmx_v1 =
            ggml_sycl_fattn_xmx_v1_select_simple_pp(simple_pp_xmx_v1_requested, xmx_v1_supported);
        const bool use_xmx_v1_path = xmx_v1_supported && (force_xmx_v1 || simple_pp_xmx_v1);
        if (force_xmx_v1 && !xmx_v1_supported && dispatch_debug_enabled) {
            fprintf(stderr,
                    "[SYCL] fattn: GGML_SYCL_FA_XMX_V1=1 rejected for D=%d ne01=%d sinks=%d softcap=%.6g fp8=%d; "
                    "using v2/fallback\n",
                    D, ne01, params.sinks != nullptr, params.logit_softcap, (int) params.kv_is_fp8);
        }

        if (use_xmx_v1_path) {
            // v1 kernel — A/B comparison only. It is faster than v2 on simple
            // D=128 PP but its output is not deterministic (llama.cpp-b1ov), so
            // it is never the default. can_use_xmx_v1_runtime() admits only
            // D=128 with ne01 >= 8 and a multiple of 8 (no ragged tail), and no
            // sinks, softcap, FP8, paged or multi-seq layout, or multi-token
            // decode, so no decode shape reaches v1. Under that gate the ncols
            // 1/2/4 branches are unreachable and the `ne01 % 8` test below is
            // always true (its ragged-tail arm is dead); removing them is
            // llama.cpp-n94g.
            if (ne01 <= 1) {
                GGML_SYCL_KTRACE("fattn_xmx_v1_f16", " D=%d ncols=1 ne01=%d", D, ne01);
                dispatch_debug_kernel("xmx_v1_f16_ncols1");
                DISPATCH_NCOLS(1, launch_fattn_xmx_f16);
            } else if (ne01 <= 2) {
                GGML_SYCL_KTRACE("fattn_xmx_v1_f16", " D=%d ncols=2 ne01=%d", D, ne01);
                dispatch_debug_kernel("xmx_v1_f16_ncols2");
                DISPATCH_NCOLS(2, launch_fattn_xmx_f16);
            } else if (ne01 <= 4) {
                GGML_SYCL_KTRACE("fattn_xmx_v1_f16", " D=%d ncols=4 ne01=%d", D, ne01);
                dispatch_debug_kernel("xmx_v1_f16_ncols4");
                DISPATCH_NCOLS(4, launch_fattn_xmx_f16);
            } else {
                const size_t local_mem_size = (size_t) dev.get_info<sycl::info::device::local_mem_size>();
                const int    batch_kv       = ggml_sycl_fattn_xmx_v1_select_batch_kv(D, 8, local_mem_size);
                GGML_SYCL_KTRACE("fattn_xmx_v1_f16", " D=%d ncols=8 ne01=%d batch_kv=%d local_mem=%zu", D, ne01,
                                 batch_kv, local_mem_size);
                // The large-KV v1 tile is only validated for complete 8-query
                // blocks. Ragged query tails (for example nb=35 in
                // test-backend-ops) can drift above the FA NMSE gate; keep the
                // regular v1 path for those shapes until the large-KV tail path
                // is fixed (unreachable under the gate above; see
                // llama.cpp-n94g).
                if (batch_kv == XMX_BATCH_KV_LARGE && ne01 % 8 == 0) {
                    dispatch_debug_kernel("xmx_v1_f16_ncols8_large_kv");
                    DISPATCH_NCOLS_BATCH_KV(8, XMX_BATCH_KV_LARGE, launch_fattn_xmx_f16);
                } else {
                    dispatch_debug_kernel("xmx_v1_f16_ncols8");
                    DISPATCH_NCOLS(8, launch_fattn_xmx_f16);
                }
            }
        } else {
            // v2 kernel — structurally correct, no SLM aliasing, deterministic.
            // Returns false if the fallback leaf's worst-case SLM exceeds the
            // device's local_mem_size; we flip use_xmx so the TILE block below
            // picks up the dispatch. The block below is gated on `!use_xmx`.
            //
            // Prec-hint dispatch (llama.cpp-0kpp3): PREC_F32 forces a float
            // accumulator (matches test-backend-ops's tight NMSE gate and
            // llama-graph.cpp's unconditional PREC_F32 pin). PREC_DEFAULT picks
            // up the build-time `afloat` typedef — half under GGML_SYCL_F16,
            // float otherwise. Mirrors CUDA's pattern at
            // ggml/src/ggml-cuda/fattn-wmma-f16.cu:541. PREC_F32 constrains the
            // accumulator, not the operand types (ggml.h), so for ne01 > 16 the
            // float leaf takes P to the matrix engine as a half (f32_sv); the
            // smaller arms keep the scalar S@V float leaf.
            bool       v2_dispatched = false;
            const bool use_f32_acc   = (params.prec == GGML_PREC_F32 || params.max_bias != 0.0f);
            if (ne01 <= 1) {
                GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=1 ne01=%d prec=%d", D, ne01, (int) params.prec);
                if (use_f32_acc) {
                    DISPATCH_NCOLS_CTX_ACC(1, launch_fattn_xmx_v2_f16, float);
                } else {
                    DISPATCH_NCOLS_CTX_ACC(1, launch_fattn_xmx_v2_f16, afloat);
                }
                dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols1" : "xmx_v2_f16_ncols1_rejected");
            } else if (ne01 <= 2) {
                GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=2 ne01=%d prec=%d", D, ne01, (int) params.prec);
                if (use_f32_acc) {
                    DISPATCH_NCOLS_CTX_ACC(2, launch_fattn_xmx_v2_f16, float);
                } else {
                    DISPATCH_NCOLS_CTX_ACC(2, launch_fattn_xmx_v2_f16, afloat);
                }
                dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols2" : "xmx_v2_f16_ncols2_rejected");
            } else if (ne01 <= 4) {
                GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=8 ne01=%d prec=%d", D, ne01, (int) params.prec);
                if (use_f32_acc) {
                    DISPATCH_NCOLS_CTX_ACC(8, launch_fattn_xmx_v2_f16, float);
                } else {
                    DISPATCH_NCOLS_CTX_ACC(8, launch_fattn_xmx_v2_f16, afloat);
                }
                dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols8" : "xmx_v2_f16_ncols8_rejected");
            } else if (ne01 <= 16) {
                GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=16 ne01=%d prec=%d", D, ne01, (int) params.prec);
                if (use_f32_acc) {
                    DISPATCH_NCOLS_CTX_ACC(16, launch_fattn_xmx_v2_f16, float);
                } else {
                    DISPATCH_NCOLS_CTX_ACC(16, launch_fattn_xmx_v2_f16, afloat);
                }
                dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols16" : "xmx_v2_f16_ncols16_rejected");
            } else {
                if (use_f32_acc && fattn_xmx_v2_f32sv_leaf_runs(dev, D, 32, ne01)) {
                    // Prompt micro-batches: the float leaf with S@V on the matrix
                    // engine (P as a half, float accumulator, float softmax state;
                    // see the f32_sv kernel leaf), 32 query rows per work-group
                    // (four sub-groups share each K/V batch in SLM) and a
                    // half-sized S region. The ne01 <= 16 arms above and the
                    // forced path keep the scalar-S@V float leaf. When every K
                    // and V row starts on a 16-byte bound the leaf copies them
                    // to SLM in 16-byte vectors and prefetches the next batch
                    // (kv_v8, suffix _v8); otherwise it takes the scalar copy.
                    GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=32 ne01=%d prec=%d", D, ne01, (int) params.prec);
                    const bool kv_v8 = fattn_xmx_v2_kv_rows_v8(params);
                    DISPATCH_NCOLS_CTX_ACC(32, launch_fattn_xmx_v2_f16_f32sv, float);
                    dispatch_debug_kernel(!v2_dispatched ? "xmx_v2_f16_ncols32_large_f32sv_rejected" :
                                          kv_v8          ? "xmx_v2_f16_ncols32_large_f32sv_v8" :
                                                           "xmx_v2_f16_ncols32_large_f32sv");
                } else if (use_f32_acc) {
                    // GGML_SYCL_FA_XMX_V2_VARIANT=tm16: the TM=16 leaf has no
                    // f32_sv body, and it keeps ncols=16, the single-sub-group
                    // geometry of the hang it reproduces.
                    GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=16 ne01=%d prec=%d", D, ne01, (int) params.prec);
                    DISPATCH_NCOLS_CTX_ACC(16, launch_fattn_xmx_v2_f16, float);
                    dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols16_large" :
                                                          "xmx_v2_f16_ncols16_large_rejected");
                } else {
                    GGML_SYCL_KTRACE("fattn_xmx_v2_f16", " D=%d ncols=16 ne01=%d prec=%d", D, ne01, (int) params.prec);
                    DISPATCH_NCOLS_CTX_ACC(16, launch_fattn_xmx_v2_f16, afloat);
                    dispatch_debug_kernel(v2_dispatched ? "xmx_v2_f16_ncols16_large" :
                                                          "xmx_v2_f16_ncols16_large_rejected");
                }
            }
            if (!v2_dispatched) {
                use_xmx = false;
            }
        }
    }
    if (!use_xmx) {
        // TILE F16 kernel - scalar-SLM-tile fallback for safe_decode / non-XMX GPUs
        //                  / v2 SLM-fit failure (see v2_dispatched flip above).
        if (ne01 <= 1) {
            GGML_SYCL_KTRACE("fattn_tile_f16", " D=%d ncols=1 ne01=%d", D, ne01);
            dispatch_debug_kernel("tile_f16_ncols1");
            DISPATCH_NCOLS(1, launch_fattn_tile_f16);
        } else if (ne01 <= 2) {
            GGML_SYCL_KTRACE("fattn_tile_f16", " D=%d ncols=2 ne01=%d", D, ne01);
            dispatch_debug_kernel("tile_f16_ncols2");
            DISPATCH_NCOLS(2, launch_fattn_tile_f16);
        } else if (ne01 <= 4) {
            GGML_SYCL_KTRACE("fattn_tile_f16", " D=%d ncols=4 ne01=%d", D, ne01);
            dispatch_debug_kernel("tile_f16_ncols4");
            DISPATCH_NCOLS(4, launch_fattn_tile_f16);
        } else {
            GGML_SYCL_KTRACE("fattn_tile_f16", " D=%d ncols=8 ne01=%d", D, ne01);
            dispatch_debug_kernel("tile_f16_ncols8");
            DISPATCH_NCOLS(8, launch_fattn_tile_f16);
        }
    }

#undef DISPATCH_NCOLS
#undef DISPATCH_NCOLS_CTX_ACC
#undef DISPATCH_NCOLS_CTX_ACC_VARIANT
}

// The staged device copy of a graph input while a command graph records, nullptr otherwise.
static const char * ggml_sycl_fattn_graph_input_ptr(ggml_backend_sycl_context & ctx,
                                                    const ggml_tensor *         tensor,
                                                    int                         device) {
    if (!ggml_sycl_graph_recording_this_thread() || !tensor || !(tensor->flags & GGML_TENSOR_FLAG_INPUT) ||
        !tensor->name[0]) {
        return nullptr;
    }
    void * staged_ptr = nullptr;
    // llama.cpp-dyi3: keyed on tensor identity, not name -- see the
    // comment on graph_input_staging in common.hpp.
    if (ctx.graph_input_stage_lookup(tensor, ggml_nbytes(tensor), device, nullptr, &staged_ptr) && staged_ptr) {
        return static_cast<const char *>(staged_ptr);
    }
    return nullptr;
}

// FLASH_ATTN_EXT over a K/V row list (src[5]), see fattn-qsa-rows.hpp. supports_op admits src[5] only where
// make_plan() accepts, so an op the plan declines here was sent past supports_op: a caller error.
static void ggml_sycl_fattn_rows(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor safe_dst) {
    namespace qsa = ggml_sycl::qsa_rows;

    const ggml_tensor * dst  = safe_dst.raw();
    const qsa::plan     plan = qsa::make_plan(dst);
    if (!plan.accepted) {
        GGML_ABORT("SYCL flash attention over K/V rows declines this op: %s\n", qsa::reason_name(plan.why));
    }

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    const int           device  = ctx.device;
    sycl::queue *       stream  = ctx.stream();
    auto &              stage   = ctx.fattn_buffers.operand_stage;

    // mask and row list are host graph inputs: the kernel reads device copies
    const char * mask_ptr = ggml_sycl_fattn_graph_input_ptr(ctx, mask, device);
    if (!mask_ptr) {
        mask_ptr = ggml_sycl_fattn_mask_stage_once(ctx, mask, device, stream);
    }
    if (!mask_ptr) {
        // this writes the first mask slot, which mask_reuse[0] names: a later op must not reuse it
        stage.mask_reuse[0] = {};
        mask_ptr            = ggml_sycl_fattn_operand_stage_src(stage, stage.mask, mask, device, stream, "mask");
    }
    const char * rows_ptr = ggml_sycl_fattn_graph_input_ptr(ctx, kv_rows, device);
    if (!rows_ptr) {
        // the rel_q_pos slot: an op has a row list or a rel bias, never both
        rows_ptr = ggml_sycl_fattn_operand_stage_src(stage, stage.rel_q_pos, kv_rows, device, stream, "kv_rows");
    }

    auto q = safe_dst.src(0);
    auto k = safe_dst.src(1);
    auto v = safe_dst.src(2);

    qsa::args args{};
    args.q     = static_cast<const char *>(q.resolve_ptr());
    args.qnb1  = q.raw()->nb[1];
    args.qnb2  = q.raw()->nb[2];
    args.qnb3  = q.raw()->nb[3];
    args.q_f16 = q.raw()->type == GGML_TYPE_F16;
    args.k     = static_cast<const char *>(k.resolve_ptr());
    args.knb1  = k.raw()->nb[1];
    args.knb2  = k.raw()->nb[2];
    args.v     = static_cast<const char *>(v.resolve_ptr());
    args.vnb1  = v.raw()->nb[1];
    args.vnb2  = v.raw()->nb[2];
    args.mask  = mask_ptr;
    args.mnb1  = mask->nb[1];
    args.mnb2  = mask->nb[2];
    args.mnb3  = mask->nb[3];
    args.mne2  = mask->ne[2];
    args.mne3  = mask->ne[3];
    args.rows  = rows_ptr;
    args.rnb1  = kv_rows->nb[1];
    args.n_kv  = k.raw()->ne[1];
    args.dst   = safe_dst.resolve_as<float>();
    memcpy(&args.scale, (const float *) dst->op_params + 0, sizeof(float));
    GGML_ASSERT(args.q && args.k && args.v && args.dst && (plan.n_cells == 0 || (args.mask && args.rows)));

    // Graph replay compares these with the op's operands, the list and mask included, and re-records on a change.
    if (ggml_sycl_graph_recording_this_thread() && ctx.fa_graph_ptrs_recording) {
        ggml_backend_sycl_context::fa_graph_ptr_snapshot snap;
        snap.q    = args.q;
        snap.k    = args.k;
        snap.v    = args.v;
        snap.dst  = args.dst;
        snap.mask = mask_ptr;
        snap.rows = rows_ptr;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            snap.q_ne[i]    = q.raw()->ne[i];
            snap.k_ne[i]    = k.raw()->ne[i];
            snap.v_ne[i]    = v.raw()->ne[i];
            snap.dst_ne[i]  = dst->ne[i];
            snap.mask_ne[i] = mask->ne[i];
            snap.rows_ne[i] = kv_rows->ne[i];
        }
        ctx.fa_graph_ptrs.push_back(snap);
    }
    // Verified replay-safe (fa_decode_kernel_observation); like every family there, counted on a decode shape only.
    if (q.raw()->ne[1] <= 1) {
        ctx.fa_decode_kernel_obs.observe("qsa_rows");
    }

    qsa::launch(*stream, plan, args);
}

// Main flash attention entry point
void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor safe_dst) {
    GGML_SYCL_PROFILE_SCOPE_FA("flash_attn");
    ggml_sycl::e2e_tg_scope e2e_scope(ggml_sycl::e2e_tg_stage::ATTENTION, "flash_attn_ext",
                                      ggml_sycl::e2e_tg_profile_enabled());
// Initialize configuration on first call
#if GGML_SYCL_FA_V2_ENABLED
#endif
    init_fa_esimd_config();
    init_fa_safe_decode_config();
#if GGML_SYCL_DNNL
    init_fa_onednn_config();
#endif

    // One-shot build-flag announcement — independent of oneDNN so builds with
    // GGML_SYCL_F16=ON + GGML_SYCL_DNN=OFF still see it.
#ifdef GGML_SYCL_F16
    {
        static bool s_f16_banner_logged = false;
        if (!s_f16_banner_logged) {
            s_f16_banner_logged = true;
            fprintf(stderr, "[SYCL] GGML_SYCL_F16 build: attention Q/accumulators are f16\n");
        }
    }
#endif

    const ggml_tensor * dst = safe_dst.raw();
    if (dst->src[5]) {
        ggml_sycl_fattn_rows(ctx, safe_dst);
        return;
    }
    auto                Q_t = safe_dst.src(0);
    auto                K_t = safe_dst.src(1);
    auto                V_t = safe_dst.src(2);
    const ggml_tensor * Q   = Q_t.raw();
    const ggml_tensor * K   = K_t.raw();
    const ggml_tensor * V   = V_t.raw();
    // Flash attention uses activation tensors (Q/K/V + KV cache). No weight tensors
    // are expected here, so unified-cache streaming is intentionally skipped.
    GGML_ASSERT(!ggml_sycl_tensor_is_weight(Q));
    GGML_ASSERT(!ggml_sycl_tensor_is_weight(K));
    GGML_ASSERT(!ggml_sycl_tensor_is_weight(V));

    // Check tiered dispatch for K/V cache tensors
    if (g_tiered_enabled.load(std::memory_order_relaxed)) {
        // Check K tensor (name[0] checks if name is non-empty)
        if (K && K->name[0]) {
            ggml_sycl::memory_tier tier;
            bool                   found = false;
            void *                 ptr   = get_cached_tensor_ptr(K->name, &tier, &found);
            if (ptr) {
                GGML_SYCL_DEBUG("[SYCL] fattn K tiered hit: %s (tier=%d)\n", K->name, static_cast<int>(tier));
            } else if (found) {
                GGML_SYCL_DEBUG("[SYCL] fattn K tiered pending: %s\n", K->name);
            }
        }

        // Check V tensor (name[0] checks if name is non-empty)
        if (V && V->name[0]) {
            ggml_sycl::memory_tier tier;
            bool                   found = false;
            void *                 ptr   = get_cached_tensor_ptr(V->name, &tier, &found);
            if (ptr) {
                GGML_SYCL_DEBUG("[SYCL] fattn V tiered hit: %s (tier=%d)\n", V->name, static_cast<int>(tier));
            } else if (found) {
                GGML_SYCL_DEBUG("[SYCL] fattn V tiered pending: %s\n", V->name);
            }
        }
    }

    // Event-based synchronization moved to ubatch level (llama-context.cpp)
    // This flash_attn no longer waits on individual events - the wait happens
    // at the START of each ubatch before any kernels are submitted.
    // This ensures all previous ubatch's KV writes complete before this ubatch starts.
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];  // Attention sinks tensor (may be null)

    // l144i probe: stage all inputs to fattn and log their hashes to isolate race.
    // Proved (2026-04-20): Q/K/V/mask/sinks are bit-identical across runs; fattn
    // OUTPUT differs.  Non-determinism is INSIDE the XMX kernel (not input staging).
    if (::ggml_sycl::l144i::enabled() && ctx.stream() && dst && dst->name[0]) {
        auto probe = [&](const char * site, const ggml_tensor * t) {
            if (!t) {
                return;
            }
            void * ptr = ggml_sycl_resolve_tensor_ptr(const_cast<ggml_tensor *>(t), ctx.device);
            if (!ptr) {
                return;
            }
            const std::size_t bytes = static_cast<std::size_t>(ggml_nbytes(t));
            if (bytes == 0 || bytes > 16u * 1024u * 1024u) {
                return;
            }
            std::vector<char> buf(bytes);
            fattn_debug_copy_to_host(ctx.stream(), buf.data(), ptr, bytes);
            if (t->type == GGML_TYPE_F32) {
                GGML_SYCL_L144I_PROBE_FLOATS(site, t->name[0] ? t->name : "?", -1, -1,
                                             reinterpret_cast<const float *>(buf.data()), bytes / sizeof(float));
            } else {
                GGML_SYCL_L144I_PROBE_BYTES(site, t->name[0] ? t->name : "?", -1, -1, buf.data(), bytes);
            }
        };
        probe("fa/src0_Q", Q);
        probe("fa/src1_K", K);
        probe("fa/src2_V", V);
        probe("fa/src3_mask", mask);
        probe("fa/src4_sinks", sinks);
    }

    // a q4_0 / q8_0 KV reaches this function only through the DPAS route, on the predicate supports_op admitted it by
    const bool use_dpas = ggml_sycl_fattn_dpas_supported(dst);

    GGML_ASSERT(Q->type == GGML_TYPE_F32 || Q->type == GGML_TYPE_F16);
    GGML_ASSERT(use_dpas || K->type == GGML_TYPE_F16 || ggml_sycl_type_is_fp8_e4m3(K->type));  // FP16 or FP8 KV cache
    GGML_ASSERT(use_dpas || V->type == GGML_TYPE_F16 || ggml_sycl_type_is_fp8_e4m3(V->type));  // FP16 or FP8 KV cache
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // Extract scale, max_bias, and logit_softcap from op_params
    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // Read use_paged_layout from op_params[5] (set by ggml_flash_attn_ext_set_paged_layout)
    // op_params layout: [0-2]=float scale/max_bias/logit_softcap, [3]=prec, [4]=n_kv_max
    // (sparse hint; ignored here, the mask alone is exact), [5]=use_paged_layout
    const int32_t use_paged_layout_i32 = ((const int32_t *) dst->op_params)[5];
    const bool    use_paged_layout     = (use_paged_layout_i32 != 0);

    // If using logit_softcap, adjust scale
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    // Calculate ALiBi parameters
    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // Build the params structure
    fattn_params params;

    // Use device-specific pointers for TP mode (KV cache is allocated per-device)
    const int device = ctx.device;
    params.Q         = static_cast<const char *>(Q_t.resolve_ptr());
    params.K         = static_cast<const char *>(K_t.resolve_ptr());
    {
        size_t              k_view_offs = 0;
        const ggml_tensor * k_root      = ggml_sycl_fattn_xmx_root_tensor(K, &k_view_offs);
        auto                k_handle    = ggml_sycl_fattn_xmx_root_data_handle(k_root, device);
        params.K_handle_valid           = k_handle.valid();
        params.K_handle_hash            = params.K_handle_valid ? k_handle.stable_identity_hash() : 0;
        params.K_view_offs              = k_view_offs;
    }
    params.V                    = static_cast<const char *>(V_t.resolve_ptr());
    auto graph_input_device_ptr = [&](const ggml_tensor * tensor) -> const char * {
        return ggml_sycl_fattn_graph_input_ptr(ctx, tensor, device);
    };
    // llama.cpp-15li2 CRIT-1: FA's src[4] (`sinks`) is a per-layer WEIGHT
    // for GPT-OSS; with host-planned layers it resolves to host-pinned
    // USM.  Stage to device if the resolved pointer is not
    // sycl::usm::alloc::device.  `mask` is defensively staged as well
    // even though today it is always a per-batch activation — if a
    // future model makes its mask weight-planned, this will keep working.
    // When an operand's slot cannot be allocated the staging throws, and
    // the kernel is never handed host memory.
    sycl::queue * stream_ptr = ctx.stream();
    const char *  graph_mask = graph_input_device_ptr(mask);
    auto &        operand_stage = ctx.fattn_buffers.operand_stage;
    const char * once_mask = graph_mask ? nullptr : ggml_sycl_fattn_mask_stage_once(ctx, mask, device, stream_ptr);
    if (mask && !graph_mask && !once_mask) {
        // The fallback below writes the first mask slot, which mask_reuse[0] names: a later op must not reuse it.
        operand_stage.mask_reuse[0] = {};
    }
    params.mask =
        graph_mask ? graph_mask :
        once_mask  ? once_mask :
        mask ? ggml_sycl_fattn_operand_stage_src(operand_stage, operand_stage.mask, mask, device, stream_ptr, "mask") :
               nullptr;
    params.sinks = sinks ? ggml_sycl_fattn_operand_stage_src(operand_stage, operand_stage.sinks, sinks, device,
                                                             stream_ptr, "attn_sinks") :
                           nullptr;
    // Inkling's rel bias (src[6..8], ggml_flash_attn_ext_set_rel_bias). Each operand resolves like the mask: a staged
    // graph input first, then device USM as is, then a staged copy. The table is an activation, already device USM.
    const bool          has_rel    = ggml_flash_attn_ext_has_rel_bias(dst);
    const ggml_tensor * rel_table  = has_rel ? dst->src[6] : nullptr;
    const ggml_tensor * rel_q_pos  = has_rel ? dst->src[7] : nullptr;
    const ggml_tensor * rel_kv_pos = has_rel ? dst->src[8] : nullptr;
    if (rel_table) {
        auto rel_src = [&](const ggml_tensor * t, ggml_backend_sycl_context::fattn_operand_stage::slot & slot,
                           const char * role) -> const char * {
            const char * graph_ptr = graph_input_device_ptr(t);
            return graph_ptr ? graph_ptr :
                               ggml_sycl_fattn_operand_stage_src(operand_stage, slot, t, device, stream_ptr, role);
        };
        params.rel.table = reinterpret_cast<const float *>(rel_src(rel_table, operand_stage.rel_table, "rel_table"));
        params.rel.q_pos = reinterpret_cast<const int32_t *>(rel_src(rel_q_pos, operand_stage.rel_q_pos, "rel_q_pos"));
        params.rel.kv_pos =
            reinterpret_cast<const int32_t *>(rel_src(rel_kv_pos, operand_stage.rel_kv_pos, "rel_kv_pos"));
        params.rel.n_bucket = (int32_t) rel_table->ne[0];
        params.rel.n_head   = (int32_t) rel_table->ne[1];
        params.rel.n_q      = (int32_t) rel_table->ne[2];
        params.rel.n_kv     = (int32_t) rel_kv_pos->ne[0];
        // Null only for an operand that does not resolve: staging refuses by throwing, never with null or host memory.
        GGML_ASSERT(params.rel.table && params.rel.q_pos && params.rel.kv_pos);
    }
    params.dst               = safe_dst.resolve_as<float>();

    // Source tensor types — consumers (e.g. oneDNN SDPA) need these to size byte
    // strides correctly and to build logical tensors with the right data_type.
    params.Q_type    = Q->type;
    params.K_type    = K->type;
    params.V_type    = V->type;
    params.mask_type = mask ? mask->type : GGML_TYPE_F32;

    params.scale         = scale;
    params.max_bias      = max_bias;
    params.m0            = m0;
    params.m1            = m1;
    params.n_head_log2   = n_head_log2;
    params.logit_softcap = logit_softcap;

    // Per-op accumulator precision, set with ggml_prec_set_acc. llama-graph's
    // attention builder pins PREC_F32 on every flash-attention op. The XMX-v2
    // dispatcher reads this to force a float-accumulator specialization on
    // PREC_F32; the spec names the accumulator only, so a leaf may still feed
    // the matrix engine half operands (the ne01 > 16 f32_sv leaf does).
    params.prec = ggml_flash_attn_ext_get_prec(dst);

    params.causal_tile_rows = ggml_sycl_fattn_causal_tile_rows(ctx, dst, device);

    // Q dimensions: [batch, n_heads, n_queries, head_dim]
    params.ne00 = Q->ne[0];  // head_dim
    params.ne01 = Q->ne[1];  // n_queries
    params.ne02 = Q->ne[2];  // n_heads
    params.ne03 = Q->ne[3];  // batch

    params.nb01 = Q->nb[1];
    params.nb02 = Q->nb[2];
    params.nb03 = Q->nb[3];

    // K dimensions: [batch, n_kv_heads, n_kv, head_dim]
    params.ne10 = K->ne[0];  // head_dim
    params.ne11 = K->ne[1];  // n_kv (sequence length)
    params.ne12 = K->ne[2];  // n_kv_heads
    params.ne13 = K->ne[3];  // batch

    params.nb11 = K->nb[1];
    params.nb12 = K->nb[2];
    params.nb13 = K->nb[3];

    // V strides
    params.nb21 = V->nb[1];
    params.nb22 = V->nb[2];
    params.nb23 = V->nb[3];

    // Mask dimensions and strides (if present)
    // mask layout: [ne3, ne2, ne1, ne0] = [batch, heads, n_tokens_padded, n_kv]
    if (mask) {
        params.ne30 = mask->ne[0];  // n_kv
        params.ne31 = mask->ne[1];  // n_tokens_padded
        params.ne32 = mask->ne[2];  // heads
        params.ne33 = mask->ne[3];  // batch
        params.nb31 = mask->nb[1];
        params.nb32 = mask->nb[2];
        params.nb33 = mask->nb[3];

        // Assertion: ne11 (K seq len) should equal ne30 (mask's first dim)
        GGML_ASSERT(params.ne11 == params.ne30 && "K sequence length must match mask dimension");
    } else {
        params.ne30 = 0;
        params.ne31 = 0;
        params.ne32 = 0;
        params.ne33 = 0;
        params.nb31 = 0;
        params.nb32 = 0;
        params.nb33 = 0;
    }

    dpct::queue_ptr stream = ctx.stream();

    // One sequence per op: the kernels' multi-sequence fields stay off (removing them is llama.cpp-wvqk).
    params.n_seqs         = 0;
    params.seq_q_offsets  = nullptr;
    params.seq_kv_offsets = nullptr;
    params.q_seq_ids      = nullptr;
    params.kv_seq_ids     = nullptr;

    // No graph sets a block table or sequence lengths: src[6..8] carry Inkling's rel bias
    // (ggml_flash_attn_ext_set_rel_bias). The kernels' paged fields stay off; removing them is llama.cpp-wvqk.
    params.use_paged_attn     = false;
    params.block_size         = 16;
    params.max_blocks_per_seq = 0;
    params.block_table        = nullptr;
    params.seq_lens           = nullptr;

    // Set paged layout flag (read from op_params[5], set via ggml_flash_attn_ext_set_paged_layout)
    params.use_paged_layout = use_paged_layout;

    if (ggml_sycl_graph_recording_this_thread() && ctx.fa_graph_ptrs_recording) {
        ggml_backend_sycl_context::fa_graph_ptr_snapshot snap;
        snap.q     = params.Q;
        snap.k     = params.K;
        snap.v     = params.V;
        snap.dst   = params.dst;
        snap.mask  = params.mask;
        snap.sinks = params.sinks;

        // Inkling Task 30f (llama.cpp-vuw7): the rel bias operands, so a replay cannot read a stale table or positions
        snap.rel_table  = params.rel.table;
        snap.rel_q_pos  = params.rel.q_pos;
        snap.rel_kv_pos = params.rel.kv_pos;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            snap.q_ne[i]     = Q ? Q->ne[i] : 0;
            snap.k_ne[i]     = K ? K->ne[i] : 0;
            snap.v_ne[i]     = V ? V->ne[i] : 0;
            snap.dst_ne[i]   = dst ? dst->ne[i] : 0;
            // llama.cpp-dyi3: mask/sinks shape, so a base-vs-SWA mask swap
            // (same pointer slot family, different n_kv) at the same
            // resolved address cannot silently replay against the wrong
            // extents -- see graph_fa_ptrs_match's dims_match calls.
            snap.mask_ne[i]  = mask ? mask->ne[i] : 0;
            snap.sinks_ne[i] = sinks ? sinks->ne[i] : 0;

            snap.rel_table_ne[i]  = rel_table ? rel_table->ne[i] : 0;
            snap.rel_kv_pos_ne[i] = rel_kv_pos ? rel_kv_pos->ne[i] : 0;
        }
        ctx.fa_graph_ptrs.push_back(snap);
    }

    // Set FP8 KV cache flag - enables on-the-fly dequantization in flash attention kernel
    params.kv_is_fp8 = (ggml_sycl_type_is_fp8_e4m3(K->type) && ggml_sycl_type_is_fp8_e4m3(V->type));

    // Multi-token decode support - disabled by default
    // Will be enabled when q_positions array is provided via thread-local storage
    params.multi_token_decode = false;
    params.q_positions        = nullptr;
    params.kv_base_pos        = 0;

    const int D = Q->ne[0];

    // q4_0 / q8_0 KV: Torchit1's DPAS kernel (fattn-dpas.cpp). It comes before every route below, none of which
    // reads a block-quantized row, and is chosen from the operand types alone, so it never competes with them.
    if (use_dpas) {
        ggml_sycl_fattn_dpas_dispatch(ctx, params, dst);
        return;
    }

    // ==========================================================================
    // D=512 route: oneDNN-if-admissible, else ESIMD-decode-tier-if-admissible
    // (ne01==1 only -- see the finding-A note below, llama.cpp-zwsj), else
    // TILE-if-admissible, else abort
    // (llama.cpp-jahv + llama.cpp-dtpk). D has no PREFILL vec/XMX kernel at
    // 512 in this fork -- llama.cpp-zwsj added a decode-shaped ESIMD
    // instantiation (fattn_esimd_f16<512, float>, below), but it is reached
    // only through this D==512 branch, never through
    // ggml_sycl_flash_attn_ext_dispatch_ncols<D,...>'s ESIMD arm, which is
    // still never instantiated for D=512. This branch must come before the
    // paged-V2 and Standard Dispatch switches below: neither has a `case 512` (paged-V2's
    // scalar switch GGML_ABORTs on an unhandled D, the Standard Dispatch
    // switches do too), and dispatch_ncols<D,...> is never instantiated for
    // D=512 (no vec kernel body to instantiate it against).
    //
    // Route composition rationale (llama.cpp-dtpk design note): oneDNN is a
    // vendor-tuned GEMM-based SDPA, plausibly faster for standard-scale
    // prefill than a hand-rolled kernel, so it's tried first for the
    // audience it targets. Tile serves what oneDNN structurally cannot --
    // non-standard scale (gemma's kq_scale=1.0, SCALE_UNSUPPORTED-rejected
    // by oneDNN's baked sqrt(D) divisor) and decode (ne01=1, below oneDNN's
    // floor of 2 query rows) -- via a kernel that takes scale as a runtime
    // value and has no ne01 floor.
    //
    // ggml_sycl_flash_attn_ext_supported() only accepts a D=512 op when
    // EITHER ggml_sycl_fattn_d512_onednn_admissible() or
    // ggml_sycl_fattn_d512_tile_admissible() -- each a metadata-only replica
    // of what its own route can actually run -- already agrees. Neither
    // replica is a complete predictor of dispatch-time reality for oneDNN
    // (spec review llama.cpp-jahv/c-c3y6, finding A2): its own execute path
    // can still decline for reasons only visible at dispatch time from
    // resolved pointers and live global state -- SYCL command graph
    // recording in progress, Q/K/V being host-pinned (a real state under
    // this fork's placement-decides-the-executor architecture:
    // GGML_SYCL_KV_HOST, host-resident weight streaming, warmup), or a
    // materialization allocation/repack failure. D<=256 tolerates every one
    // of these by falling through to a native kernel; D=512's oneDNN route
    // alone has none -- but unlike jahv's original wiring, that case no
    // longer aborts unconditionally here: it falls through to the tile
    // route below, which has no such execute-time-only declines (it's this
    // fork's own kernel, using the same pointer-resolution path as every
    // other native FA kernel, not an external library with graph-
    // recording/host-pinned exclusions). The abort at the end of this
    // branch is now reserved for the case neither route actually ran an op
    // supports_op admitted -- a genuine predicate disagreement in one of
    // the two admissibility helpers.
    if (D == 512) {
        // no rel bias arm (llama.cpp-7bwl); the supports screen declines a rel op here
        GGML_ASSERT(params.rel.table == nullptr && "D=512: no rel bias arm (llama.cpp-7bwl)");
        // llama.cpp-dyi3 ROUND 2 FIX / llama.cpp-86a7: this whole D=512
        // branch (gemma4's global-attention layers) is a SEPARATE code path from
        // ggml_sycl_flash_attn_ext_dispatch_ncols<D,...> -- ncols<D> is
        // never instantiated for D=512 -- so it previously never went
        // through dispatch_debug_kernel's observation, leaving
        // ctx.fa_decode_kernel_obs blind to it. Round 2 closed that blind
        // spot with an unconditional "record other_kernel_count++
        // regardless of which route runs" -- correct for its original
        // purpose (stop AUTO from trusting an unseen route based on the
        // SWA D=256 layers alone; the oracle failure that motivated it is
        // root-caused now, dyi3 round 6, and was unrelated to D=512), but
        // too coarse to ever let D=512 into the allowlist.
        //
        // llama.cpp-86a7 replaces it with a route-AWARE observation,
        // recorded AFTER dispatch at each of this branch's successful
        // exit points below, classified by fa_decode_kernel_observation::
        // observe() the same way dispatch_debug_kernel already does for
        // D<=256. tile_d512 is a native kernel using the identical
        // graph-safe launch idiom already trusted for esimd_partitioned (no
        // wait()/malloc at submission, pointer resolution via the shared
        // graph-input-staging mechanism above), verified individually and
        // added to the allowlist by name ("d512_tile"). The oneDNN exit
        // stays classified as OTHER (unverified) even though it structurally
        // cannot be reached at ne01<=1 today -- fattn-onednn.cpp rejects any
        // decode-shape dispatch via BELOW_MIN_NCOLS before its own
        // g_ggml_sycl_graph_recording self-exclusion is even reached -- because
        // GGML_SYCL_FA_ONEDNN_MIN_NCOLS=0 can lift that floor, and oneDNN's
        // decode/recording interaction has not been individually verified;
        // an unknown future path through it must still exclude, not
        // silently inherit tile_d512's clearance.
        const bool        d512_observe                = params.ne01 <= 1;
        // Latched once per process rather than a fresh getenv() on every
        // D=512 dispatch (spec review rev-dtpk-qual, F7: this branch is a
        // genuine hot path -- every D=512 layer of every token -- unlike
        // the debug prints elsewhere in this file that fire once per
        // graph_compute; mirrors the debug_limit-style latching at the top
        // of ggml_sycl_flash_attn_ext_dispatch_ncols). Shared by both the
        // oneDNN and tile debug prints below.
        static const bool d512_dispatch_debug_enabled = ggml_sycl_fattn_dispatch_debug_env();
#if GGML_SYCL_DNNL
        static const bool d512_onednn_enabled = ggml_sycl_fa_onednn_d512_enabled();
        if (d512_onednn_enabled && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled) {
            const bool                            multi_seq = (params.n_seqs > 1);
            const ggml_sycl_onednn_fa_layout_plan plan      = ggml_sycl_flash_attn_ext_onednn_plan(
                params, params.ne02 /* H_q */, params.ne12 /* H_kv */, params.kv_is_fp8, multi_seq);
            if (plan.kind == ggml_sycl_onednn_fa_layout_kind::DIRECT ||
                plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {
                if (ggml_sycl_flash_attn_ext_onednn(ctx, params)) {
                    if (d512_observe) {
                        ctx.fa_decode_kernel_obs.observe("onednn_d512");
                    }
                    if (d512_dispatch_debug_enabled) {
                        fprintf(stderr,
                                "[SYCL] fattn selected [d512] onednn D=%d ne01=%d ne11=%d H_q=%d H_kv=%d "
                                "materialize=%d\n",
                                D, params.ne01, params.ne11, params.ne02, params.ne12,
                                (int) (plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED));
                    }
                    return;
                }
                // The plan accepted this shape; the execute call declined it
                // anyway (the A2 case documented above). Fall through to the
                // tile route below instead of aborting -- do not return or
                // break, the tile-admissibility check still needs to run.
            }
        }
#endif  // GGML_SYCL_DNNL

        // llama.cpp-zwsj (plan Task P3, part 2 of llama.cpp-ebxw): decode-
        // shaped (ne01==1 ONLY -- see the note below) D=512 ESIMD tier. The
        // spike (GGML_SYCL_KERNEL_PROFILE captures of gemma4's
        // fattn.decode.tile_d512, both cards) found the tile route's decode
        // cost FLAT in n_kv -- a fixed per-launch cost of one work-group
        // doing the whole D=512 reduction serially, not per-key work -- so
        // a split-KV tier inside the tile kernel cannot help a short decode
        // call; there is nothing to split. This reuses fattn_esimd_f16<D,
        // Q_type>() (fattn-esimd-f16.hpp), the SAME partitioned decode
        // kernel already production-verified at D<=256 ("esimd_f16" in the
        // allowlist below) -- its "optimized" launcher has no D<=256-
        // specific branching (checked: the D==128 special-casing in that
        // header belongs to the separate BATCHED prefill kernel, never
        // called at ne01<=1/decode), so D=512 is a template instantiation,
        // not a new algorithm.
        //
        // ne01 GATE, NARROWED FROM <=8 TO ==1 (lead hardware finding,
        // llama.cpp-zwsj/c-1ha7, finding A): the plan's own ne01<=8
        // engagement range was FALSIFIED on hardware -- the lead's guard
        // run found launch_fattn_esimd_f16_optimized<512,...> returns
        // garbage (max_diff 1.59, 94% of elements wrong) for a real,
        // masked ne01=4 op, while the SAME shape through the tile kernel
        // and the SAME reference agree to ~3.6e-3 (the tile kernel's own
        // known f16 precision floor, not a defect). ne01==1 (this file's
        // own guard's now-added mask=1 cases) measured correct on
        // hardware. Root cause is NOT established -- it is unknown
        // whether the multi-query mask path is broken specifically at
        // D=512 or is a latent bug shared with the D<=256 ESIMD family
        // that nothing has exercised before (no production caller reaches
        // this kernel with ne01>1 either; launch_fattn_esimd_f16_batched
        // is the D<=256 family's OWN multi-query answer, and this ticket
        // did not touch it). Rather than ship a blind kernel patch with no
        // hardware to verify it, this narrows engagement to the ONE shape
        // measured correct -- ne01==1, which is also gemma4's actual
        // production decode shape (llama always decodes one token at a
        // time outside speculative decoding). ne01 in 2..8 now falls
        // through to the tile route unconditionally, regardless of the
        // toggle -- see the guard's ne01=4 case, which now asserts the
        // REFUSAL, not the tier's multi-query correctness. Root-cause
        // follow-up (a D=256 ne01=4 mask=1 control to decide shared-kernel
        // vs D=512-specific, to decide whether this gate can re-widen)
        // tracked as llama.cpp-wais.
        //
        // Reuses ggml_sycl_fattn_d512_tile_admissible()'s screen rather
        // than a second copy: it already requires exactly what this route
        // also needs (F16 K/V, F32 Q, DV=512, integer GQA ratio, no paged/
        // multi-seq sources, no softcap), and ADMITTING is unchanged either
        // way -- supports_op() never asks which of the two decode kernels
        // will run, only whether the op is servable at all.
        // Toggle checked FIRST (a cached bool, no function call) so that
        // GGML_SYCL_FA_D512_DECODE_ESIMD=0 short-circuits before the
        // ggml_sycl_fattn_d512_tile_admissible(dst) call below -- that
        // predicate is evaluated again, unconditionally, by the tile branch
        // a few lines down, so ordering it after the toggle avoids running
        // it twice per dispatch in the (default-off-of-tile, i.e. toggle=0)
        // state, a genuine hot path (every D=512 layer of every token).
        static const bool d512_decode_esimd_enabled = ggml_sycl_fa_d512_decode_esimd_enabled();
        if (d512_decode_esimd_enabled && params.ne01 == 1 && ggml_sycl_fattn_d512_tile_admissible(dst)) {
            // g_sycl_fa_esimd_enabled/fattn_esimd_f16_available(): the same
            // ESIMD-availability guard the D<=256 decode path checks before
            // calling this exact function (fattn.cpp:2525/2630/3038) --
            // fattn_esimd_f16<D,...>'s non-ESIMD stub GGML_ASSERTs rather
            // than declining, so skipping this guard would abort instead of
            // falling back to tile on a build/device without ESIMD.
            if (g_sycl_fa_esimd_enabled && fattn_esimd_f16_available()) {
                // ggml_sycl_fattn_d512_tile_admissible() already guarantees
                // Q->type == GGML_TYPE_F32 (fattn.cpp, same reasoning as the
                // tile route's own defensive backstop: build_attn_mha()
                // skips the F16 Q cast specifically for D==512).
                fattn_esimd_f16<512, float>(params, *stream);
                // d512_observe (== params.ne01 <= 1) is a tautology here --
                // this arm is already gated on params.ne01 == 1 above -- but
                // the check is kept for symmetry with this branch's other
                // two observe() exits (onednn_d512, d512_tile), which are
                // not similarly narrowed and do need the runtime test.
                if (d512_observe) {
                    // Same allowlist bucket as the D<=256 decode path -- see
                    // fa_decode_kernel_observation::classify() (common.hpp):
                    // it matches on kernel NAME, not D, and this genuinely
                    // is the identical verified graph-safe launch idiom
                    // (no wait()/malloc at submission, pointer resolution
                    // via the shared graph-input-staging mechanism), just a
                    // new template instantiation of the same function.
                    ctx.fa_decode_kernel_obs.observe("esimd_f16");
                }
                if (d512_dispatch_debug_enabled) {
                    fprintf(stderr,
                            "[SYCL] fattn selected [d512] esimd_partitioned D=%d ne01=%d ne11=%d H_q=%d H_kv=%d\n", D,
                            params.ne01, params.ne11, params.ne02, params.ne12);
                }
                return;
            }
            // Toggle is on but this build/device has no ESIMD (rare): fall
            // through to the tile route below at any ne01, including this
            // decode-shaped one.
        }
        // GGML_SYCL_FA_D512_DECODE_ESIMD=0 (the toggle above is false), or
        // ne01!=1 (prefill, OR the ne01 in 2..8 multi-query shapes finding A
        // above refuses -- see that note), or the shape fails
        // ggml_sycl_fattn_d512_tile_admissible(): the tile route below is
        // reached at any ne01 -- =0 is a full opt-out, not just a "prefer
        // tile when both fit" hint.

        if (ggml_sycl_fattn_d512_tile_admissible(dst)) {
            // Correction of record (spec review rev-dtpk-qual, F1): the
            // previous version of this branch kept a `<true>` (softcap)
            // launch arm here with a comment claiming it "fails by
            // launching the CORRECT (softcap-aware) kernel variant". That
            // was factually backwards, and 81fa31626's commit message
            // repeated the same wrong claim -- see this commit's message
            // for the correction of record. flash_attn_tile<>'s own
            // early-out (fattn-tile.hpp, `use_logit_softcap && !(DV == 128
            // || DV == 256)`) returns WITHOUT writing dst for any DV
            // outside {128,256}, exactly this kernel's DV=512. A `<true>`
            // launch here would be a SILENT NO-OP, not a softcap-aware
            // fallback -- the same failure class as the dead-macro finding
            // earlier in this ticket, through yet another door.
            //
            // ggml_sycl_fattn_d512_tile_admissible()'s logit_softcap != 0
            // screen (F1(a), previous round) guarantees params.logit_softcap
            // == 0.0f whenever this branch is reached through supports_op,
            // so the check below is unreachable while that screen holds.
            // Matching this file's convention for a genuine supports_op/
            // dispatch predicate disagreement (see the GGML_ABORT a few
            // lines below, and jahv's identical treatment of the oneDNN
            // route's own predicate-disagreement case): abort loudly with
            // an honest message if it is ever hit, rather than silently
            // launching a kernel that would leave dst stale.
            if (params.logit_softcap != 0.0f) {
                GGML_ABORT(
                    "D=512 tile flash attention: logit_softcap=%.6f but "
                    "ggml_sycl_fattn_d512_tile_admissible() should have declined this op -- its "
                    "logit_softcap != 0 screen exists for exactly this reason, since flash_attn_tile<>'s "
                    "DV=512 has no softcap-capable kernel variant, only a silent early-out that leaves dst "
                    "unwritten. This is a genuine supports_op/dispatch predicate disagreement in "
                    "ggml_sycl_fattn_d512_tile_admissible() -- please file it as a bug.",
                    (double) params.logit_softcap);
            }
            launch_fattn_tile_d512<false>(params, stream);
            if (d512_observe) {
                ctx.fa_decode_kernel_obs.observe("d512_tile");
            }
            if (d512_dispatch_debug_enabled) {
                fprintf(stderr, "[SYCL] fattn selected [d512] tile_d512 D=%d ne01=%d ne11=%d H_q=%d H_kv=%d\n", D,
                        params.ne01, params.ne11, params.ne02, params.ne12);
            }
            return;
        }

        // Neither route executed this op, despite
        // ggml_sycl_flash_attn_ext_supported() admitting it via one of
        // ggml_sycl_fattn_d512_onednn_admissible()/
        // ggml_sycl_fattn_d512_tile_admissible(). This is a genuine
        // supports_op/dispatch predicate disagreement in whichever helper
        // over-admitted -- please file it as a bug. (oneDNN's
        // accepted-then-declined-at-execute case, A2 above, falls through
        // to the tile check rather than reaching here, so it is not what
        // this abort reports.)
        GGML_ABORT(
            "D=512 flash attention: neither the oneDNN SDPA route (llama.cpp-jahv) nor the tile route "
            "(llama.cpp-dtpk) executed this op, despite ggml_sycl_flash_attn_ext_supported() admitting it. Set "
            "GGML_SYCL_FA_DISPATCH_DEBUG=1 and re-run to see which admissibility checks disagreed with dispatch-"
            "time reality; GGML_SYCL_FA_ONEDNN_D512=0 / GGML_SYCL_FA_TILE_D512=0 force either route off "
            "individually if you need to isolate one.");
    }

#if GGML_SYCL_FA_V2_ENABLED
    // ==========================================================================
    // Paged Attention V2 Dispatch (for long sequences with paged KV layout)
    // ==========================================================================
    // V2 uses multi-partition algorithm when:
    // 1. Paged attention is enabled with block tables
    // 2. GGML_SYCL_PAGED_V2=1 environment variable is set
    // 3. Max sequence length exceeds V2_PARTITION_SIZE (512)
    //
    // NOTE: V2 requires K/V to be stored in paged format:
    //   K/V: [num_blocks, num_kv_heads, block_size, head_dim]
    // This is not yet supported in the current llama.cpp KV cache layout.
    // V2 dispatch is prepared for future paged KV cache implementation.

    const int max_context_len = params.ne11;  // n_kv = sequence length
    bool      use_v2_dispatch = false;
    bool      use_auto_v2     = false;        // Auto-V2: identity block table for contiguous KV

    // Check if V2 dispatch should be used:
    // V2 has two modes:
    // 1. Paged V2: Uses actual block tables from paged KV cache
    // 2. Auto-V2: Generates identity block table for contiguous 3D KV cache
    //
    // Auto-V2 allows using V2's partitioned algorithm benefits (O(n) memory for softmax)
    // without requiring paged KV cache infrastructure changes.
    //
    // NOTE: V2 dispatch is NOW compatible with SYCL command graphs because:
    // 1. Temp buffers are persistent (the context's fattn_buffers.v2_auto.temp_buf) - no malloc/free during dispatch
    // 2. No wait() calls after kernel launch
    // 3. All allocations happen on first use/resize only
    // no rel bias arm (llama.cpp-7bwl)
    if (g_sycl_paged_v2_enabled && should_use_paged_attention_v2(max_context_len) && params.rel.table == nullptr) {
        if (params.use_paged_attn && params.block_table) {
            // Paged V2: Use actual block tables
            use_v2_dispatch = true;
            use_auto_v2     = false;
        } else {
            // Auto-V2: Generate identity block table for contiguous KV
            use_v2_dispatch                = true;
            use_auto_v2                    = true;
            static bool auto_v2_info_shown = false;
            if (!auto_v2_info_shown) {
                fprintf(stderr, "[SYCL] V2 Auto-Mode: Using identity block table for long sequences\n");
                auto_v2_info_shown = true;
            }
        }
    }

    // V2 dispatch: partition-based attention for long sequences
    // NOTE: V2 is designed for vLLM-style continuous batching where each "seq" in the batch
    // is a separate request with its own KV cache. In llama.cpp's single-sequence mode,
    // all query tokens share the same sequence's KV cache, so we need to check compatibility.

    // One sequence per op: no graph carries sequence lengths (src[8] is the rel bias's cell positions).
    const int actual_n_seqs    = 1;
    const int num_query_tokens = params.ne01;  // Number of query tokens in batch

    // V2 only works correctly when:
    // 1. We have continuous batching with multiple sequences (actual_n_seqs == num_query_tokens), OR
    // 2. Single sequence mode with one query token per call (num_query_tokens == 1)
    // For prefill (single sequence with many query tokens), fall back to standard kernel
    const bool v2_compatible = (actual_n_seqs == num_query_tokens) || (num_query_tokens == 1);

    if (use_v2_dispatch && !v2_compatible) {
        // Prefill mode: single sequence with multiple query tokens - V2 not designed for this
        // Fall back to standard kernel
        static bool v2_fallback_warned = false;
        if (!v2_fallback_warned) {
            fprintf(stderr, "[SYCL] V2 skipped: prefill mode (n_seqs=%d, n_query=%d) not supported\n", actual_n_seqs,
                    num_query_tokens);
            fprintf(stderr, "[SYCL]   V2 requires continuous batching (n_seqs==n_query) or single-token decode\n");
            v2_fallback_warned = true;
        }
        use_v2_dispatch = false;
    }

    if (use_v2_dispatch) {
        auto &    v2_auto      = ctx.fattn_buffers.v2_auto;
        const int num_seqs     = actual_n_seqs;  // Use actual sequence count, not query token count
        const int num_heads    = Q->ne[2];       // Number of query heads
        const int num_kv_heads = K->ne[2];       // Number of KV heads

        // For auto-V2: block_size = 1 (each "block" is one token)
        // For paged V2: use actual block_size from params
        const int block_size         = use_auto_v2 ? 1 : params.block_size;
        const int max_blocks_per_seq = use_auto_v2 ? max_context_len : params.max_blocks_per_seq;

        // Get pointers to block_table and seq_lens
        const int32_t * v2_block_table = nullptr;
        const int32_t * v2_seq_lens    = nullptr;

        if (use_auto_v2) {
            // Auto-V2: Generate identity block table and seq_lens on device
            // block_table[seq][block] = block (identity mapping)
            // seq_lens[seq] = max_context_len (all seqs have same context)
            const size_t block_table_size = num_seqs * max_blocks_per_seq;
            const size_t seq_lens_size    = num_seqs;

            // Reallocate device buffers if needed
            // NOTE: Skip reallocation during SYCL graph recording (malloc/free forbidden)
            // This assumes buffers were allocated in prior decode steps before graph recording
            bool needs_realloc_block =
                !g_ggml_sycl_graph_recording &&
                (v2_auto.alloc_queue != ctx.stream() || v2_auto.block_table_capacity < block_table_size);
            bool needs_realloc_seq = !g_ggml_sycl_graph_recording &&
                                     (v2_auto.alloc_queue != ctx.stream() || v2_auto.seq_lens_capacity < seq_lens_size);

            if (needs_realloc_block) {
                if (v2_auto.block_table) {
                    ggml_sycl_fattn_release_owner(v2_auto.block_table, v2_auto.block_table_capacity,
                                                  v2_auto.block_table_owner);
                }
                if (!ggml_sycl_fattn_alloc_device_owner_t(block_table_size, ctx.stream(),
                                                          ggml_sycl::alloc_role::GRAPH_TMP,
                                                          ggml_sycl::runtime_category::GRAPH, "fattn_block_table",
                                                          v2_auto.block_table, v2_auto.block_table_owner)) {
                    use_v2_dispatch = false;
                } else {
                    v2_auto.block_table_capacity = block_table_size;
                }
            }
            if (needs_realloc_seq) {
                if (v2_auto.seq_lens) {
                    ggml_sycl_fattn_release_owner(v2_auto.seq_lens, v2_auto.seq_lens_capacity, v2_auto.seq_lens_owner);
                }
                if (!ggml_sycl_fattn_alloc_device_owner_t(seq_lens_size, ctx.stream(), ggml_sycl::alloc_role::GRAPH_TMP,
                                                          ggml_sycl::runtime_category::GRAPH, "fattn_seq_lens",
                                                          v2_auto.seq_lens, v2_auto.seq_lens_owner)) {
                    use_v2_dispatch = false;
                } else {
                    v2_auto.seq_lens_capacity = seq_lens_size;
                }
            }
            if (needs_realloc_block || needs_realloc_seq) {
                v2_auto.alloc_queue = ctx.stream();
            }

            if (use_v2_dispatch && v2_auto.block_table && v2_auto.seq_lens) {
                // Fill identity block table: block_table[i] = i
                // Use a kernel for efficiency (parallel fill)
                ggml_sycl_profile_op(*ctx.stream(), "sycl.fattn_setup", [&] {
                    return ctx.stream()->parallel_for<class fattn_v2_fill_block_table_runtime_kernel>(
                        sycl::range<1>(block_table_size), [block_table_ptr = v2_auto.block_table](sycl::id<1> idx) {
                            block_table_ptr[idx] = static_cast<int32_t>(idx[0]);
                        });
                });

                // Fill seq_lens: all sequences have the same context length
                ggml_sycl_profile_op(*ctx.stream(), "sycl.fattn_setup", [&] {
                    return ctx.stream()->parallel_for<class fattn_v2_fill_seq_lens_kernel>(
                        sycl::range<1>(seq_lens_size), [seq_lens_ptr = v2_auto.seq_lens, ctx_len = max_context_len](
                                                           sycl::id<1> idx) { seq_lens_ptr[idx] = ctx_len; });
                });

                // Note: In-order queue ensures parallel_for fills complete before V2 kernel

                v2_block_table = v2_auto.block_table;
                v2_seq_lens    = v2_auto.seq_lens;
            }
        } else {
            // Paged V2: Use provided block_table and seq_lens
            v2_block_table = params.block_table;
            v2_seq_lens    = params.seq_lens;
        }

        // Get temporary buffer sizes
        const size_t temp_size = paged_attention_v2_temp_size(num_seqs, num_heads, max_context_len, D);

        // Use persistent temp buffer (avoids malloc/free during SYCL graph recording)
        // Reallocate if needed (buffer grows but never shrinks)
        // NOTE: Skip reallocation during SYCL graph recording (malloc/free forbidden)
        bool needs_realloc_temp = !g_ggml_sycl_graph_recording &&
                                  (v2_auto.alloc_queue != ctx.stream() || v2_auto.temp_buf_capacity < temp_size);
        if (needs_realloc_temp) {
            if (v2_auto.temp_buf) {
                ggml_sycl_fattn_release_owner(v2_auto.temp_buf, v2_auto.temp_buf_capacity, v2_auto.temp_buf_owner);
            }
            if (!ggml_sycl_fattn_alloc_device_owner(temp_size, ctx.stream(), ggml_sycl::alloc_role::GRAPH_TMP,
                                                    ggml_sycl::runtime_category::GRAPH, "fattn_temp", &v2_auto.temp_buf,
                                                    v2_auto.temp_buf_owner)) {
                use_v2_dispatch = false;
            } else {
                v2_auto.temp_buf_capacity = temp_size;
            }
            v2_auto.alloc_queue = ctx.stream();
        }

        // If we're graph recording and buffers don't exist, we can't proceed
        // This shouldn't happen if the first decode step ran before graph recording
        if (!v2_auto.temp_buf) {
            // Fall back to standard dispatch path
            static bool v2_graph_warning = false;
            if (!v2_graph_warning) {
                fprintf(stderr,
                        "[SYCL] WARNING: V2 temp buffer not allocated during graph recording, "
                        "falling back to standard FA\n");
                v2_graph_warning = true;
            }
            use_v2_dispatch = false;
        }

        // If V2 dispatch was disabled (e.g., no temp buffer during graph recording),
        // we'll fall through to standard dispatch after the #endif

        if (use_v2_dispatch) {
            // Use device pointers from params (obtained via ggml_sycl_get_data_ptr)
            float *            out   = params.dst;
            const sycl::half * Q_dev = (const sycl::half *) params.Q;
            const char *       K_dev = params.K;
            const char *       V_dev = params.V;

#    if SYCL_V2_ESIMD_AVAILABLE
            // ESIMD V2 kernel: optimized single-kernel version with SIMD vectorization
            // Preferred over scalar V2 when ESIMD is available (25-45% faster)
            // Uses element-index addressing (same as working ESIMD kernel)
            if (g_sycl_fa_esimd_enabled && v2_esimd_available()) {
                GGML_SYCL_DEBUG(
                    "[SYCL] V2 ESIMD dispatch: num_seqs=%d num_heads=%d num_kv_heads=%d D=%d "
                    "max_context=%d block_size=%d auto_v2=%d\n",
                    num_seqs, num_heads, num_kv_heads, D, max_context_len, block_size, use_auto_v2 ? 1 : 0);

                static bool v2_esimd_info_shown = false;
                if (!v2_esimd_info_shown) {
                    fprintf(stderr, "[SYCL] Using ESIMD-optimized V2 attention kernel\n");
                    v2_esimd_info_shown = true;
                }

                // Dispatch ESIMD V2 kernel based on head dimension and Q type
                // Q can be F32 (decode mode) or F16 (some models) - need correct template parameter
                // New signature uses params struct for proper element-index addressing
                if (Q->type == GGML_TYPE_F32) {
                    switch (D) {
                        case 64:
                            launch_v2_esimd_attention<64, float>(params, v2_block_table, v2_seq_lens, num_seqs,
                                                                 max_blocks_per_seq, max_context_len, block_size,
                                                                 ctx.stream());
                            break;
                        case 128:
                            launch_v2_esimd_attention<128, float>(params, v2_block_table, v2_seq_lens, num_seqs,
                                                                  max_blocks_per_seq, max_context_len, block_size,
                                                                  ctx.stream());
                            break;
                        default:
                            // D=256 not yet implemented in ESIMD V2, fall through to scalar V2
                            goto scalar_v2_dispatch;
                    }
                } else {
                    // Q is F16
                    switch (D) {
                        case 64:
                            launch_v2_esimd_attention<64, sycl::half>(params, v2_block_table, v2_seq_lens, num_seqs,
                                                                      max_blocks_per_seq, max_context_len, block_size,
                                                                      ctx.stream());
                            break;
                        case 128:
                            launch_v2_esimd_attention<128, sycl::half>(params, v2_block_table, v2_seq_lens, num_seqs,
                                                                       max_blocks_per_seq, max_context_len, block_size,
                                                                       ctx.stream());
                            break;
                        default:
                            // D=256 not yet implemented in ESIMD V2, fall through to scalar V2
                            goto scalar_v2_dispatch;
                    }
                }

                return;  // ESIMD V2 dispatch complete
            }
scalar_v2_dispatch:
#    endif  // SYCL_V2_ESIMD_AVAILABLE

            // Scalar V2 kernel: fallback when ESIMD is not available
            void * temp_buf = v2_auto.temp_buf;

            const int    max_num_partitions = (max_context_len + V2_PARTITION_SIZE - 1) / V2_PARTITION_SIZE;
            const size_t exp_sums_size      = num_seqs * num_heads * max_num_partitions * sizeof(float);

            float * exp_sums   = (float *) temp_buf;
            float * max_logits = exp_sums + num_seqs * num_heads * max_num_partitions;
            float * tmp_out    = max_logits + num_seqs * num_heads * max_num_partitions;

            GGML_SYCL_DEBUG(
                "[SYCL] V2 scalar dispatch: num_seqs=%d num_heads=%d num_kv_heads=%d D=%d "
                "max_context=%d partitions=%d block_size=%d auto_v2=%d\n",
                num_seqs, num_heads, num_kv_heads, D, max_context_len, max_num_partitions, block_size,
                use_auto_v2 ? 1 : 0);

            // Dispatch scalar V2 kernel based on head dimension
            switch (D) {
                case 64:
                    launch_paged_attention_v2<64>(out, exp_sums, max_logits, tmp_out, Q_dev, K_dev, V_dev, params.scale,
                                                  v2_block_table, v2_seq_lens, num_seqs, num_heads, num_kv_heads,
                                                  max_blocks_per_seq, max_context_len, block_size, params.nb11,
                                                  params.nb12, params.nb21, params.nb22, ctx.stream());
                    break;
                case 128:
                    launch_paged_attention_v2<128>(out, exp_sums, max_logits, tmp_out, Q_dev, K_dev, V_dev,
                                                   params.scale, v2_block_table, v2_seq_lens, num_seqs, num_heads,
                                                   num_kv_heads, max_blocks_per_seq, max_context_len, block_size,
                                                   params.nb11, params.nb12, params.nb21, params.nb22, ctx.stream());
                    break;
                case 256:
                    launch_paged_attention_v2<256>(out, exp_sums, max_logits, tmp_out, Q_dev, K_dev, V_dev,
                                                   params.scale, v2_block_table, v2_seq_lens, num_seqs, num_heads,
                                                   num_kv_heads, max_blocks_per_seq, max_context_len, block_size,
                                                   params.nb11, params.nb12, params.nb21, params.nb22, ctx.stream());
                    break;
                default:
                    GGML_ABORT("Unsupported head dimension for V2 attention: %d", D);
            }

            // Note: No wait() or free() here - temp buffer is persistent (v2_auto.temp_buf)
            // This allows V2 dispatch to work with SYCL command graphs

            return;  // V2 dispatch complete
        }  // if (use_v2_dispatch) - inner check after potential fallback
    }  // if (use_v2_dispatch) - main V2 execution block (line 893)
#endif  // GGML_SYCL_FA_V2_ENABLED

    // ==========================================================================
    // Standard Dispatch (XMX or MMA-F16 kernels)
    // ==========================================================================

    if (Q->type == GGML_TYPE_F32) {
        switch (D) {
            case 64:
                ggml_sycl_flash_attn_ext_dispatch_ncols<64, float>(ctx, params);
                break;
            case 128:
                ggml_sycl_flash_attn_ext_dispatch_ncols<128, float>(ctx, params);
                break;
            case 256:
                ggml_sycl_flash_attn_ext_dispatch_ncols<256, float>(ctx, params);
                break;
            default:
                GGML_ABORT("Unsupported head dimension for SYCL flash attention: %d", D);
        }
    } else if (Q->type == GGML_TYPE_F16) {
        switch (D) {
            case 64:
                ggml_sycl_flash_attn_ext_dispatch_ncols<64, sycl::half>(ctx, params);
                break;
            case 128:
                ggml_sycl_flash_attn_ext_dispatch_ncols<128, sycl::half>(ctx, params);
                break;
            case 256:
                ggml_sycl_flash_attn_ext_dispatch_ncols<256, sycl::half>(ctx, params);
                break;
            default:
                GGML_ABORT("Unsupported head dimension for SYCL flash attention: %d", D);
        }
    } else {
        GGML_ABORT("Unsupported Q type for SYCL flash attention");
    }

    // Buffer aliasing debug: trace flash attention output pointer and values
    // This helps identify if FA writes to expected buffer vs what MUL_MAT reads
    // NOTE: Only enabled when graphs are disabled (wait() is incompatible with graph recording)
    {
        static bool fa_buf_debug    = getenv("GGML_SYCL_BUFFER_ALIAS_DEBUG") != nullptr;
        static bool graphs_disabled = getenv("GGML_SYCL_DISABLE_GRAPH") != nullptr;
        if (fa_buf_debug && graphs_disabled) {
            static int fa_trace_count = 0;
            fa_trace_count++;
            if (fa_trace_count <= 10) {
                auto * stream = ctx.stream();
                stream->wait();  // Ensure kernel completes

                // Read first 4 floats from dst
                float  host_vals[4]   = { 0 };
                size_t total_elements = params.ne01 * params.ne02 * D;  // n_queries * n_heads * head_dim
                if (total_elements >= 4) {
                    fattn_debug_copy_to_host(stream, host_vals, params.dst, sizeof(host_vals));
                }

                bool is_zeros =
                    (host_vals[0] == 0.0f && host_vals[1] == 0.0f && host_vals[2] == 0.0f && host_vals[3] == 0.0f);

                fprintf(stderr,
                        "[FA_OUTPUT] %s dst=%p first4=[%.4f, %.4f, %.4f, %.4f] is_zeros=%d "
                        "ne01=%lld ne02=%lld D=%d\n",
                        dst->name, (void *) params.dst, host_vals[0], host_vals[1], host_vals[2], host_vals[3],
                        is_zeros ? 1 : 0, (long long) params.ne01, (long long) params.ne02, D);
            }
        }
    }

    // Debug dumping controlled by GGML_SYCL_FA_DEBUG environment variable
    // Level 1: Basic inputs/outputs for first few heads
    // Level 2: Verbose mode with all heads and intermediate values
    if (fattn_debug_level() > 0) {
        // Wait for kernel to complete
        stream->wait();

        // Track call count
        static int fa_call_count = 0;
        fa_call_count++;

        // Only dump first N calls
        const int max_dumps = 20;
        if (fa_call_count <= max_dumps) {
            auto & dbg     = get_fattn_debug_ctx();
            dbg.call_id    = fa_call_count;
            dbg.n_queries  = params.ne01;
            dbg.n_heads    = params.ne02;
            dbg.n_kv_heads = params.ne12;
            dbg.n_kv       = params.ne11;
            dbg.D          = D;
            dbg.scale      = params.scale;
            dbg.is_fa_on   = true;

            dbg.open_file("on");

            int Q_type_size = (Q->type == GGML_TYPE_F32) ? sizeof(float) : sizeof(sycl::half);
            fattn_debug_dump_Q(stream, params.Q, Q_type_size, D, params.ne01, params.ne02, params.nb01, params.nb02,
                               params.scale);
            fattn_debug_dump_K(stream, params.K, D, params.ne11, params.ne12, params.nb11, params.nb12);
            fattn_debug_dump_V(stream, params.V, D, params.ne11, params.ne12, params.nb21, params.nb22);
            fattn_debug_dump_mask(stream, params.mask, params.ne30, params.ne01, params.nb31, params.ne30);
            fattn_debug_dump_output(stream, params.dst, D, params.ne01, params.ne02);

            dbg.close_file();

            fprintf(stderr, "[FA-DEBUG] FA_ON call %d: ne01=%d, ne02=%d, ne12=%d, D=%d, n_kv=%d, scale=%.4f\n",
                    fa_call_count, params.ne01, params.ne02, params.ne12, D, params.ne11, params.scale);
        }
    }
}

#include "binbcast.hpp"

#include "convert.hpp"
#include "dnnl-ops.hpp"
#include "ggml.h"
#include "graph-input-staged.hpp"
#include "mem-ops.hpp"
#include "sycl-kernel-profiler.hpp"

#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

// bf16 support is decided per translation unit, as convert.cpp decides it. The type chain in
// ggml_sycl_op_bin_bcast and ggml_sycl_bin_bcast_types_supported read this one definition, so they cannot disagree.
#if defined(__INTEL_LLVM_COMPILER) && __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
#    include <sycl/ext/oneapi/bfloat16.hpp>
#    ifndef GGML_SYCL_HAS_BF16
#        define GGML_SYCL_HAS_BF16
#    endif
#endif

// How the completion event handed to the binbcast post-op consumers is obtained.
//
// BARRIER / SAFE both *manufacture* an event with an extra submission (a queue
// barrier, or an empty `single_task` marker).  REUSE instead returns the
// binbcast kernel's own event, which carries the identical completion guarantee
// for both consumers -- dst readiness publication and the weight-cache pin
// release -- without adding a submission.  Default (`REUSE` when unset, empty,
// or unrecognized); opt-out via `GGML_SYCL_BINBCAST_EVENT_MODE=barrier|safe`.
enum class ggml_sycl_binbcast_event_mode {
    BARRIER,
    SAFE,
    REUSE,
};

static ggml_sycl::mem_handle ggml_sycl_binbcast_copy_handle_for_raw_ptr(
    void * ptr, int fallback_device, size_t extent) {
    ggml_sycl::memory_location loc = ggml_sycl::query_location(ptr, fallback_device);
    if (loc.on_device()) {
        const int owner = loc.device >= 0 ? loc.device : fallback_device;
        return ggml_sycl::mem_handle::from_chunk_ptr(ptr, owner, GGML_LAYOUT_AOS, true);
    }
    if (loc.tier == ggml_sycl::alloc_tier::HOST_PINNED && fallback_device >= 0) {
        return ggml_sycl::mem_handle::from_chunk_ptr(ptr, fallback_device, GGML_LAYOUT_AOS, false);
    }
    return ggml_sycl::mem_handle::from_direct(
        ptr, GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, extent);
}

static void ggml_sycl_binbcast_debug_read_f32(sycl::queue & queue,
                                              int           device,
                                              float *       dst,
                                              const void *  src,
                                              size_t        count) {
    ggml_sycl::mem_handle dst_handle =
        ggml_sycl::mem_handle::from_direct(dst, GGML_LAYOUT_AOS, false, ggml_sycl::mem_handle::HOST_DEVICE, 0 + count * sizeof(float));
    ggml_sycl::mem_handle src_handle = ggml_sycl_binbcast_copy_handle_for_raw_ptr(const_cast<void *>(src), device, count * sizeof(float));
    ggml_sycl::mem_copy(dst_handle, 0, src_handle, 0, count * sizeof(float), queue);
}

static const char * ggml_sycl_binbcast_event_mode_name(ggml_sycl_binbcast_event_mode mode) {
    switch (mode) {
        case ggml_sycl_binbcast_event_mode::BARRIER:
            return "barrier";
        case ggml_sycl_binbcast_event_mode::SAFE:
            return "safe";
        case ggml_sycl_binbcast_event_mode::REUSE:
            return "reuse";
        default:
            return "unknown";
    }
}

static bool ggml_sycl_binbcast_trace_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_SYCL_BINBCAST_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

static void ggml_sycl_binbcast_tracef(const char * fmt, ...) {
    if (!ggml_sycl_binbcast_trace_enabled()) {
        return;
    }
    std::fprintf(stderr, "[BINBCAST] ");
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, "\n");
}

static ggml_sycl_binbcast_event_mode ggml_sycl_get_binbcast_event_mode() {
    const char * env = std::getenv("GGML_SYCL_BINBCAST_EVENT_MODE");
    if (!env || env[0] == '\0') {
        return ggml_sycl_binbcast_event_mode::REUSE;
    }
    if (std::strcmp(env, "safe") == 0) {
        return ggml_sycl_binbcast_event_mode::SAFE;
    }
    if (std::strcmp(env, "barrier") == 0) {
        return ggml_sycl_binbcast_event_mode::BARRIER;
    }
    if (std::strcmp(env, "reuse") == 0) {
        return ggml_sycl_binbcast_event_mode::REUSE;
    }
    return ggml_sycl_binbcast_event_mode::REUSE;
}

// Where the completion event handed to the binbcast post-op consumers comes from.
// There is deliberately no "none": both consumers -- dst readiness publication and
// the weight-cache pin release -- must receive a real completion event.
enum class ggml_sycl_binbcast_event_source {
    KERNEL,      // the binbcast kernel's own submission event
    SUBMISSION,  // a manufactured event (queue barrier, or an empty marker kernel)
};

static const char * ggml_sycl_binbcast_event_source_name(ggml_sycl_binbcast_event_source source) {
    switch (source) {
        case ggml_sycl_binbcast_event_source::KERNEL:
            return "kernel";
        case ggml_sycl_binbcast_event_source::SUBMISSION:
            return "submission";
        default:
            return "unknown";
    }
}

// The single policy decision behind the completion event.  REUSE is the only mode
// that can take the kernel's event, and only when one was actually captured: a
// mode of REUSE with no kernel event still has to manufacture a real one, because
// a default-constructed sycl::event reads as ALREADY COMPLETE and would release a
// weight-cache pin while the GPU is still reading the weight.
static ggml_sycl_binbcast_event_source ggml_sycl_binbcast_resolve_event_source(ggml_sycl_binbcast_event_mode mode,
                                                                               bool kernel_event_valid) {
    if (mode == ggml_sycl_binbcast_event_mode::REUSE && kernel_event_valid) {
        return ggml_sycl_binbcast_event_source::KERNEL;
    }
    return ggml_sycl_binbcast_event_source::SUBMISSION;
}

// Test hooks (tests/test-unified-cache-unpin-event.cpp).  They resolve the mode
// from GGML_SYCL_BINBCAST_EVENT_MODE through the same parser and the same policy
// function the op path uses, so the test gates the real decision.
const char * ggml_sycl_test_binbcast_event_mode_name() {
    return ggml_sycl_binbcast_event_mode_name(ggml_sycl_get_binbcast_event_mode());
}

const char * ggml_sycl_test_binbcast_event_source_name(bool kernel_event_valid) {
    return ggml_sycl_binbcast_event_source_name(
        ggml_sycl_binbcast_resolve_event_source(ggml_sycl_get_binbcast_event_mode(), kernel_event_valid));
}

struct ggml_sycl_binbcast_unpin_event_kernel;

static sycl::event ggml_sycl_submit_binbcast_event(sycl::queue &                 q,
                                                   ggml_sycl_binbcast_event_mode mode,
                                                   const char *                  file     = __builtin_FILE(),
                                                   int                           line     = __builtin_LINE(),
                                                   const char *                  function = __builtin_FUNCTION()) {
    if (g_ggml_sycl_graph_recording) {
        g_sycl_extra_submit_count_during_recording.fetch_add(1, std::memory_order_relaxed);
    }
    if (mode == ggml_sycl_binbcast_event_mode::BARRIER && q.has_property<sycl::property::queue::in_order>()) {
        mode = ggml_sycl_binbcast_event_mode::SAFE;
    }
    // REUSE is resolved by the caller, which returns the kernel's own event and
    // never reaches here.  Arriving with it means no kernel event was captured,
    // so fall back to a real submission -- the weight-cache pin release polls
    // this event, and an empty `sycl::event` reads as already complete.
    if (mode == ggml_sycl_binbcast_event_mode::REUSE) {
        mode = ggml_sycl_binbcast_event_mode::SAFE;
    }

    ggml_sycl_profile_label label{};
    label.name       = "sycl.binbcast.event";
    label.category   = "binbcast";
    label.queue_kind = "compute";
    label.metadata   = mode == ggml_sycl_binbcast_event_mode::BARRIER ? "role=binbcast;mode=marker;event_mode=barrier" :
                                                                        "role=binbcast;mode=kernel;event_mode=safe";
    label.device     = ggml_sycl_kernel_profile_enabled() ? ggml_sycl_get_device_id_from_queue(q) : -1;
    label.bytes      = 0;

    if (mode == ggml_sycl_binbcast_event_mode::BARRIER) {
        return ggml_sycl_profile_submit(q, label,
                                        [](sycl::queue & profiled_queue) {
                                            return profiled_queue.ext_oneapi_submit_barrier();
                                        },
                                        file, line, function);
    }
    return ggml_sycl_profile_submit(
        q, label,
        [&](sycl::queue & profiled_queue) {
            return profiled_queue.submit(
                [&](sycl::handler & cgh) { cgh.single_task<ggml_sycl_binbcast_unpin_event_kernel>([] {}); });
        },
        file, line, function);
}

template <float (*bin_op)(const float, const float)>
static const char * ggml_sycl_binbcast_kernel_profile_name() {
    if (bin_op == op_add) {
        return "sycl.binbcast.add";
    }
    if (bin_op == op_mul) {
        return "sycl.binbcast.mul";
    }
    if (bin_op == op_sub) {
        return "sycl.binbcast.sub";
    }
    if (bin_op == op_div) {
        return "sycl.binbcast.div";
    }
    if (bin_op == op_repeat) {
        return "sycl.binbcast.repeat";
    }
    return "sycl.binbcast.kernel";
}

enum class ggml_sycl_binbcast_kernel_variant {
    UNRAVEL,
    ND,
};

template <float (*bin_op)(const float, const float)>
static const char * ggml_sycl_binbcast_kernel_profile_metadata(ggml_sycl_binbcast_kernel_variant variant) {
    if (variant == ggml_sycl_binbcast_kernel_variant::UNRAVEL) {
        if (bin_op == op_add) {
            return "role=binbcast;mode=kernel;op=add;variant=unravel";
        }
        if (bin_op == op_mul) {
            return "role=binbcast;mode=kernel;op=mul;variant=unravel";
        }
        if (bin_op == op_sub) {
            return "role=binbcast;mode=kernel;op=sub;variant=unravel";
        }
        if (bin_op == op_div) {
            return "role=binbcast;mode=kernel;op=div;variant=unravel";
        }
        if (bin_op == op_repeat) {
            return "role=binbcast;mode=kernel;op=repeat;variant=unravel";
        }
        return "role=binbcast;mode=kernel;op=kernel;variant=unravel";
    }
    if (bin_op == op_add) {
        return "role=binbcast;mode=kernel;op=add;variant=nd";
    }
    if (bin_op == op_mul) {
        return "role=binbcast;mode=kernel;op=mul;variant=nd";
    }
    if (bin_op == op_sub) {
        return "role=binbcast;mode=kernel;op=sub;variant=nd";
    }
    if (bin_op == op_div) {
        return "role=binbcast;mode=kernel;op=div;variant=nd";
    }
    if (bin_op == op_repeat) {
        return "role=binbcast;mode=kernel;op=repeat;variant=nd";
    }
    return "role=binbcast;mode=kernel;op=kernel;variant=nd";
}

template <typename SubmitFn>
static sycl::event ggml_sycl_submit_binbcast_kernel(sycl::queue & q,
                                                    const char *  name,
                                                    const char *  metadata,
                                                    SubmitFn &&   submit_fn,
                                                    const char *  file     = __builtin_FILE(),
                                                    int           line     = __builtin_LINE(),
                                                    const char *  function = __builtin_FUNCTION()) {
    ggml_sycl_profile_label label{};
    label.name       = name;
    label.category   = "binbcast";
    label.queue_kind = "compute";
    label.metadata   = metadata;
    label.device     = ggml_sycl_kernel_profile_enabled() ? ggml_sycl_get_device_id_from_queue(q) : -1;
    label.bytes      = 0;

    return ggml_sycl_profile_submit(q, label, static_cast<SubmitFn &&>(submit_fn), file, line, function);
}

static inline const char * ggml_sycl_layout_mode_name(ggml_layout_mode mode) {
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

static inline size_t ggml_sycl_max_end_bytes(int64_t ne0,
                                             int64_t ne1,
                                             int64_t ne2,
                                             int64_t ne3,
                                             size_t  nb0,
                                             size_t  nb1,
                                             size_t  nb2,
                                             size_t  nb3) {
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
        return 0;
    }
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    const size_t  nb[4] = { nb0, nb1, nb2, nb3 };
    size_t max_offset = 0;
    for (int i = 0; i < 4; ++i) {
        size_t term = 0;
        if (!ggml_sycl_checked_size_mul(static_cast<size_t>(ne[i] - 1), nb[i], term) ||
            !ggml_sycl_checked_size_add(max_offset, term, max_offset)) {
            return 0;
        }
    }
    size_t end = 0;
    return ggml_sycl_checked_size_add(max_offset, nb0, end) ? end : 0;
}

static inline size_t ggml_sycl_available_bytes(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    size_t              view_offset = 0;
    const ggml_tensor * root        = ggml_sycl_view_root_and_offset(t, view_offset);
    if (!root) return 0;

    size_t root_span = 0;
    if (!ggml_sycl_checked_tensor_span_bytes(root, root_span)) return 0;

    // Prefer the registered backing-allocation extent: arena roots are often
    // padded beyond their logical tensor span and views may legally address
    // that padding. Fall back to the checked logical root span.
    const void * root_data = ggml_sycl_host_data(root);
    ggml_sycl::alloc_metadata allocation{};
    size_t total = root_span;
    if (root_data && ggml_sycl::unified_lookup_runtime_allocation(root_data, &allocation, nullptr) &&
        allocation.ptr && allocation.size != 0) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(allocation.ptr);
        const uintptr_t cur  = reinterpret_cast<uintptr_t>(root_data);
        if (cur < base || cur - base > allocation.size) return 0;
        total = allocation.size - static_cast<size_t>(cur - base);
    }
    return view_offset <= total ? total - view_offset : 0;
}

static void ggml_sycl_debug_dump_tensor(const char * tag, const ggml_tensor * t) {
    if (t == nullptr) {
        fprintf(stderr, "[SYCL-ADD-DBG] %s: null tensor\n", tag);
        return;
    }
    const char * layout_mode = "none";
    const void * layout_ptr  = nullptr;
    size_t       layout_size = 0;
    if (t->layout) {
        layout_mode = ggml_sycl_layout_mode_name(t->layout->mode);
        layout_ptr  = t->layout->data_ptr;
        layout_size = t->layout->size;
    }
    fprintf(stderr,
            "[SYCL-ADD-DBG] %s: name=%s type=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] contig=%d "
            "data=%p view_src=%s view_offs=%zu layout_mode=%s layout_ptr=%p layout_size=%zu\n",
            tag, t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
            (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3], ggml_is_contiguous(t),
            const_cast<void *>(ggml_sycl_host_data(t)), t->view_src ? t->view_src->name : "none", t->view_offs,
            layout_mode, layout_ptr, layout_size);
}

static void ggml_sycl_debug_check_tensor_ptr(const char * tag, const ggml_tensor * t) {
    const void * tensor_data = t ? ggml_sycl_host_data(t) : nullptr;
    if (!t || !t->buffer || !tensor_data) {
        return;
    }
    void * base = ggml_backend_buffer_get_base(t->buffer);
    size_t size = ggml_backend_buffer_get_size(t->buffer);
    if (!base || size == 0) {
        return;
    }
    const uintptr_t base_u   = reinterpret_cast<uintptr_t>(base);
    const uintptr_t data_u   = reinterpret_cast<uintptr_t>(tensor_data);
    const size_t    need     = ggml_nbytes(t);
    const bool      in_range = data_u >= base_u && (data_u + need) <= (base_u + size);
    if (!in_range) {
        const char * buft = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
        fprintf(stderr, "[SYCL-ADD-DBG] %s pointer out of range: data=%p need=%zu base=%p size=%zu buft=%s\n", tag,
                tensor_data, need, base, size, buft ? buft : "(null)");
    }
}

static bool ggml_sycl_binbcast_needs_raw_host_staging(const ggml_tensor * tensor, const void * resolved_ptr, int) {
    if (tensor == nullptr || resolved_ptr == nullptr) {
        return false;
    }
    const void * raw_ptr = ggml_sycl_host_data(tensor);
    if (resolved_ptr != raw_ptr) {
        return false;
    }

    const auto * info = ggml_sycl::alloc_registry::instance().lookup(resolved_ptr);
    if (info != nullptr) {
        if (info->type == ggml_sycl::alloc_type::DEVICE) {
            return false;
        }
        if (g_ggml_sycl_graph_recording &&
            (info->type == ggml_sycl::alloc_type::HOST_PINNED || info->type == ggml_sycl::alloc_type::SHARED)) {
            return false;
        }
    }

    return true;
}

bool ggml_sycl_test_binbcast_needs_raw_host_staging(const ggml_tensor * tensor, const void * resolved_ptr, int device) {
    return ggml_sycl_binbcast_needs_raw_host_staging(tensor, resolved_ptr, device);
}

void * ggml_sycl_test_binbcast_graph_input_staged_ptr(ggml_backend_sycl_context & ctx,
                                                      const ggml_tensor *         tensor,
                                                      size_t                      span_bytes,
                                                      int                         device) {
    ggml_sycl::mem_handle handle;
    return ggml_sycl_graph_input_staged_ptr(ctx, tensor, span_bytes, device, &handle);
}

template <float (*bin_op)(const float, const float), typename src0_t, typename src1_t, typename dst_t>
static void k_bin_bcast(const src0_t *           src0,
                        const src1_t *           src1,
                        dst_t *                  dst,
                        int                      ne0,
                        int                      ne1,
                        int                      ne2,
                        int                      ne3,
                        const sycl::uint3        ne10_fd,
                        int                      ne11,
                        int                      ne12,
                        int                      ne13,
                        /*int s0, */ int         s1,
                        int                      s2,
                        int                      s3,
                        /*int s00,*/ int         s01,
                        int                      s02,
                        int                      s03,
                        /*int s10,*/ int         s11,
                        int                      s12,
                        int                      s13,
                        const sycl::nd_item<3> & item_ct1) {
    const int i0s = item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2);
    const int i1  = (item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1));
    const int i2  = (item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0)) / ne3;
    const int i3  = (item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0)) % ne3;

    if (i0s >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int i11 = i1 % ne11;
    const int i12 = i2 % ne12;
    const int i13 = i3 % ne13;

    const size_t i_src0 = i3 * s03 + i2 * s02 + i1 * s01;
    const size_t i_src1 = i13 * s13 + i12 * s12 + i11 * s11;
    const size_t i_dst  = i3 * s3 + i2 * s2 + i1 * s1;

    const src0_t * src0_row = src0 + i_src0;
    const src1_t * src1_row = src1 + i_src1;
    dst_t *        dst_row  = dst + i_dst;

    for (int i0 = i0s; i0 < ne0; i0 += item_ct1.get_local_range(2) * item_ct1.get_group_range(2)) {
        const int i10 = (int) fast_div_modulo((uint32_t) i0, ne10_fd).y();
        const float a = src0 ? ggml_sycl_cast<float>(src0_row[i0]) : 0.0f;
        const float b = ggml_sycl_cast<float>(src1_row[i10]);
        dst_row[i0]   = ggml_sycl_cast<dst_t>(bin_op(a, b));
    }
}

template <float (*bin_op)(const float, const float), typename src0_t, typename src1_t, typename dst_t>
static void k_bin_bcast_unravel(const src0_t *           src0,
                                const src1_t *           src1,
                                dst_t *                  dst,
                                int                      ne0,
                                int                      ne1,
                                int                      ne2,
                                int                      ne3,
                                const sycl::uint3        ne10_fd,
                                int                      ne11,
                                int                      ne12,
                                int                      ne13,
                                /*int s0, */ int         s1,
                                int                      s2,
                                int                      s3,
                                /*int s00,*/ int         s01,
                                int                      s02,
                                int                      s03,
                                /*int s10,*/ int         s11,
                                int                      s12,
                                int                      s13,
                                const sycl::nd_item<3> & item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    const int i3 = i / (ne2 * ne1 * ne0);
    const int i2 = (i / (ne1 * ne0)) % ne2;
    const int i1 = (i / ne0) % ne1;
    const int i0 = i % ne0;

    if (i0 >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int i11 = i1 % ne11;
    const int i12 = i2 % ne12;
    const int i13 = i3 % ne13;

    const size_t i_src0 = i3 * s03 + i2 * s02 + i1 * s01;
    const size_t i_src1 = i13 * s13 + i12 * s12 + i11 * s11;
    const size_t i_dst  = i3 * s3 + i2 * s2 + i1 * s1;

    const src0_t * src0_row = src0 + i_src0;
    const src1_t * src1_row = src1 + i_src1;
    dst_t *        dst_row  = dst + i_dst;

    const int i10 = (int) fast_div_modulo((uint32_t) i0, ne10_fd).y();
    const float a = src0 ? ggml_sycl_cast<float>(src0_row[i0]) : 0.0f;
    const float b = ggml_sycl_cast<float>(src1_row[i10]);
    dst_row[i0]   = ggml_sycl_cast<dst_t>(bin_op(a, b));
}

template <float (*bin_op)(const float, const float)> struct bin_bcast_sycl {
    // Returns the submitted kernel's event.  `ggml_sycl_op_bin_bcast` hands it to
    // the post-op consumers under `GGML_SYCL_BINBCAST_EVENT_MODE=reuse` instead of
    // manufacturing a second event with an empty marker kernel.
    template <typename src0_t, typename src1_t, typename dst_t>
    sycl::event operator()(const src0_t * src0_dd,
                           const src1_t * src1_dd,
                           dst_t *        dst_dd,
                           const int64_t  ne00,
                           const int64_t  ne01,
                           const int64_t  ne02,
                           const int64_t  ne03,
                           const int64_t  ne10,
                           const int64_t  ne11,
                           const int64_t  ne12,
                           const int64_t  ne13,
                           const int64_t  ne0,
                           const int64_t  ne1,
                           const int64_t  ne2,
                           const int64_t  ne3,
                           const size_t   nb00,
                           const size_t   nb01,
                           const size_t   nb02,
                           const size_t   nb03,
                           const size_t   nb10,
                           const size_t   nb11,
                           const size_t   nb12,
                           const size_t   nb13,
                           const size_t   nb0,
                           const size_t   nb1,
                           const size_t   nb2,
                           const size_t   nb3,
                           const bool     src0_is_contiguous,
                           const bool     src1_is_contiguous,
                           const bool     dst_is_contiguous,
                           queue_ptr      stream,
                           const char *   file     = __builtin_FILE(),
                           int            line     = __builtin_LINE(),
                           const char *   function = __builtin_FUNCTION()) {
        // Exactly one of the two submission sites below runs, and each yields a
        // real submission event, so this is never returned default-constructed.
        sycl::event kernel_event;

        int nr0 = ne10 / ne0;
        int nr1 = ne11 / ne1;
        int nr2 = ne12 / ne2;
        int nr3 = ne13 / ne3;

        int nr[4] = { nr0, nr1, nr2, nr3 };

        // collapse dimensions until first broadcast dimension
        int64_t cne[]    = { ne0, ne1, ne2, ne3 };
        int64_t cne0[]   = { ne00, ne01, ne02, ne03 };
        int64_t cne1[]   = { ne10, ne11, ne12, ne13 };
        size_t  cnb[]    = { nb0, nb1, nb2, nb3 };
        size_t  cnb0[]   = { nb00, nb01, nb02, nb03 };
        size_t  cnb1[]   = { nb10, nb11, nb12, nb13 };
        auto    collapse = [](int64_t cne[]) {
            cne[0] *= cne[1];
            cne[1] = cne[2];
            cne[2] = cne[3];
            cne[3] = 1;
        };

        auto collapse_nb = [](size_t cnb[], int64_t cne[]) {
            cnb[1] *= cne[1];
            cnb[2] *= cne[2];
            cnb[3] *= cne[3];
        };

        if (src0_is_contiguous && src1_is_contiguous && dst_is_contiguous) {
            for (int i = 0; i < 4; i++) {
                if (nr[i] != 1) {
                    break;
                }
                if (i > 0) {
                    collapse_nb(cnb, cne);
                    collapse_nb(cnb0, cne0);
                    collapse_nb(cnb1, cne1);
                    collapse(cne);
                    collapse(cne0);
                    collapse(cne1);
                }
            }
        }
        {
            int64_t ne0 = cne[0];
            int64_t ne1 = cne[1];
            int64_t ne2 = cne[2];
            int64_t ne3 = cne[3];

            // fast division for the per-element i0 % ne10; init_fastdiv_values rejects a divisor past 32 bits
            const sycl::uint3 ne10_fd = init_fastdiv_values((uint64_t) cne1[0]);

            int64_t ne11 = cne1[1];
            int64_t ne12 = cne1[2];
            int64_t ne13 = cne1[3];

            size_t nb0 = cnb[0];
            size_t nb1 = cnb[1];
            size_t nb2 = cnb[2];
            size_t nb3 = cnb[3];

            size_t nb00 = cnb0[0];
            size_t nb01 = cnb0[1];
            size_t nb02 = cnb0[2];
            size_t nb03 = cnb0[3];

            size_t nb10 = cnb1[0];
            size_t nb11 = cnb1[1];
            size_t nb12 = cnb1[2];
            size_t nb13 = cnb1[3];

            size_t s0 = nb0 / sizeof(dst_t);
            size_t s1 = nb1 / sizeof(dst_t);
            size_t s2 = nb2 / sizeof(dst_t);
            size_t s3 = nb3 / sizeof(dst_t);

            size_t s10 = nb10 / sizeof(src1_t);
            size_t s11 = nb11 / sizeof(src1_t);
            size_t s12 = nb12 / sizeof(src1_t);
            size_t s13 = nb13 / sizeof(src1_t);

            size_t s00 = nb00 / sizeof(src0_t);
            size_t s01 = nb01 / sizeof(src0_t);
            size_t s02 = nb02 / sizeof(src0_t);
            size_t s03 = nb03 / sizeof(src0_t);

            GGML_UNUSED(s00);

            GGML_ASSERT(nb0 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb1 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb2 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb3 % sizeof(dst_t) == 0);

            GGML_ASSERT(nb00 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb01 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb02 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb03 % sizeof(src0_t) == 0);

            GGML_ASSERT(nb10 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb11 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb12 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb13 % sizeof(src1_t) == 0);

            GGML_ASSERT(s0 == 1);
            GGML_ASSERT(s10 == 1);

            const int block_size = 128;

            int64_t hne0 = std::max(ne0 / 2LL, 1LL);

            sycl::range<3> block_dims(1, 1, 1);
            block_dims[2] = std::min<unsigned int>(hne0, block_size);
            block_dims[1] = std::min<unsigned int>(ne1, block_size / (unsigned int) block_dims[2]);
            block_dims[0] = std::min(std::min<unsigned int>(ne2 * ne3, block_size / (unsigned int) block_dims[2] /
                                                                           (unsigned int) block_dims[1]),
                                     64U);

            sycl::range<3> block_nums((ne2 * ne3 + block_dims[0] - 1) / block_dims[0],
                                      (ne1 + block_dims[1] - 1) / block_dims[1],
                                      (hne0 + block_dims[2] - 1) / block_dims[2]);

            if (block_nums[0] > 65535) {
                // this is the maximum number of blocks in z direction, fallback to 1D grid kernel
                int block_num = (ne0 * ne1 * ne2 * ne3 + block_size - 1) / block_size;
                {
                    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

                    kernel_event = ggml_sycl_submit_binbcast_kernel(
                        *stream, ggml_sycl_binbcast_kernel_profile_name<bin_op>(),
                        ggml_sycl_binbcast_kernel_profile_metadata<bin_op>(ggml_sycl_binbcast_kernel_variant::UNRAVEL),
                        [&](sycl::queue & profiled_queue) {
                            return profiled_queue.parallel_for(
                                sycl::nd_range<3>(sycl::range<3>(1, 1, block_num) * sycl::range<3>(1, 1, block_size),
                                                  sycl::range<3>(1, 1, block_size)),
                                [=](sycl::nd_item<3> item_ct1) {
                                    k_bin_bcast_unravel<bin_op>(src0_dd, src1_dd, dst_dd, ne0, ne1, ne2, ne3, ne10_fd,
                                                                ne11, ne12, ne13, s1, s2, s3, s01, s02, s03, s11, s12,
                                                                s13, item_ct1);
                                });
                        },
                        file, line, function);
                }
            } else {
                /*
                DPCT1049:16: The work-group size passed to the SYCL kernel may
                exceed the limit. To get the device limit, query
                info::device::max_work_group_size. Adjust the work-group size if
                needed.
                */
                dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

                kernel_event = ggml_sycl_submit_binbcast_kernel(
                    *stream, ggml_sycl_binbcast_kernel_profile_name<bin_op>(),
                    ggml_sycl_binbcast_kernel_profile_metadata<bin_op>(ggml_sycl_binbcast_kernel_variant::ND),
                    [&](sycl::queue & profiled_queue) {
                        return profiled_queue.parallel_for(
                            sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                                k_bin_bcast<bin_op>(src0_dd, src1_dd, dst_dd, ne0, ne1, ne2, ne3, ne10_fd, ne11, ne12,
                                                    ne13, s1, s2, s3, s01, s02, s03, s11, s12, s13, item_ct1);
                            });
                    },
                    file, line, function);
            }
        }

        return kernel_event;
    }
};

// The (src0, src1, dst) type triples ggml_sycl_op_bin_bcast has a kernel for. It lists exactly the arms of that
// function's type chain, under the same #ifdef: supports_op asks it, so an op it admits cannot reach the chain's abort.
bool ggml_sycl_bin_bcast_types_supported(ggml_type src0, ggml_type src1, ggml_type dst) {
    struct type_triple {
        ggml_type src0;
        ggml_type src1;
        ggml_type dst;
    };

    static constexpr type_triple supported[] = {
        { GGML_TYPE_F32,  GGML_TYPE_F32,  GGML_TYPE_F32  },
        { GGML_TYPE_F16,  GGML_TYPE_F16,  GGML_TYPE_F16  },
        { GGML_TYPE_F16,  GGML_TYPE_F32,  GGML_TYPE_F16  },
        { GGML_TYPE_I32,  GGML_TYPE_I32,  GGML_TYPE_I32  },
        { GGML_TYPE_I16,  GGML_TYPE_I16,  GGML_TYPE_I16  },
        { GGML_TYPE_F8_E4M3, GGML_TYPE_F32, GGML_TYPE_F8_E4M3 },
#ifdef GGML_SYCL_HAS_BF16
        { GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16 },
        { GGML_TYPE_BF16, GGML_TYPE_F32,  GGML_TYPE_BF16 },
#endif
    };

    for (const type_triple & t : supported) {
        if (t.src0 == src0 && t.src1 == src1 && t.dst == dst) {
            return true;
        }
    }
    return false;
}

template <class op>
inline void ggml_sycl_op_bin_bcast(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor *         src0,
                                   const ggml_tensor *         src1,
                                   ggml_tensor *               dst,
                                   const char *                file     = __builtin_FILE(),
                                   int                         line     = __builtin_LINE(),
                                   const char *                function = __builtin_FUNCTION()) {
    dpct::queue_ptr main_stream = ctx.stream();
    GGML_TENSOR_BINARY_OP_LOCALS

    auto max_end_bytes = [](int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb0, size_t nb1, size_t nb2,
                            size_t nb3) -> size_t {
        return ggml_sycl_max_end_bytes(ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3);
    };

    auto available_bytes = [](const ggml_tensor * t) -> size_t {
        return ggml_sycl_available_bytes(t);
    };

    if (g_ggml_sycl_debug) {
        const size_t src0_need  = max_end_bytes(ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03);
        const size_t src1_need  = max_end_bytes(ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13);
        const size_t dst_need   = max_end_bytes(ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3);
        const size_t src0_avail = available_bytes(src0);
        const size_t src1_avail = available_bytes(src1);
        const size_t dst_avail  = available_bytes(dst);

        if (src0_need > src0_avail || src1_need > src1_avail || dst_need > dst_avail) {
            GGML_LOG_ERROR(
                "[SYCL-BINBCAST] OOB access detected: src0=%s need=%zu avail=%zu view_src=%s, "
                "src1=%s need=%zu avail=%zu view_src=%s, dst=%s need=%zu avail=%zu view_src=%s\n",
                src0->name, src0_need, src0_avail, src0->view_src ? src0->view_src->name : "none", src1->name,
                src1_need, src1_avail, src1->view_src ? src1->view_src->name : "none", dst->name, dst_need, dst_avail,
                dst->view_src ? dst->view_src->name : "none");
            GGML_ABORT("SYCL binbcast OOB bounds");
        }
    }

    // Use device-specific data pointers for TP support
    const int device        = ctx.device;
    auto      src0_resolved = ggml_sycl_resolve(src0, device);
    auto      src1_resolved = ggml_sycl_resolve(src1, device);
    void *    src0_d        = src0_resolved ? src0_resolved.ptr : ggml_sycl_resolve_tensor_ptr(src0, device);
    void *    src1_d        = src1_resolved ? src1_resolved.ptr : ggml_sycl_resolve_tensor_ptr(src1, device);
    void *    dst_d         = ggml_sycl_resolve_tensor_ptr(dst, device);
    // A source event main_stream itself produced (a MUL's, an ADD_ID's) is neither queried nor chained
    // (llama.cpp-wfsl).
    size_t    main_stream_identity = 0;
    if (src0_resolved && src0_resolved.has_ready_event) {
        ggml_sycl_chain_ready_event_if_needed(*main_stream, src0_resolved,
                                              ggml_sycl_chain_same_queue_identity(*main_stream, &main_stream_identity),
                                              GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC0);
    }
    if (src1_resolved && src1_resolved.has_ready_event) {
        ggml_sycl_chain_ready_event_if_needed(*main_stream, src1_resolved,
                                              ggml_sycl_chain_same_queue_identity(*main_stream, &main_stream_identity),
                                              GGML_SYCL_READY_QUERY_SITE_BINBCAST_SRC1);
    }

    ggml_sycl_binbcast_tracef("entry op=%s device=%d dst=%s src0=%s src1=%s src0_d=%p src1_d=%p dst_d=%p",
                              dst ? ggml_op_name(dst->op) : "(null)", device, dst ? dst->name : "(null)",
                              src0 ? src0->name : "(null)", src1 ? src1->name : "(null)", src0_d, src1_d, dst_d);

    ggml_sycl::mem_handle src0_stage;
    ggml_sycl::mem_handle src1_stage;
    ggml_sycl::mem_handle src0_weight_stage;
    ggml_sycl::mem_handle src1_weight_stage;
    bool                  staged_raw_host = false;

    auto stage_raw_host_source = [&](const ggml_tensor * tensor, void * resolved_ptr, size_t span_bytes,
                                     ggml_sycl::mem_handle & stage, ggml_sycl::mem_handle & weight_stage) -> void * {
        void * source_ptr = resolved_ptr;
        if (source_ptr == nullptr) {
            source_ptr = ggml_sycl_resolve_or_host_tensor_ptr(tensor, device);
            ggml_sycl_binbcast_tracef("fallback tensor=%s resolved=%p source=%p span=%zu",
                                      tensor ? tensor->name : "(null)", resolved_ptr, source_ptr, span_bytes);
        }
        if (!ggml_sycl_binbcast_needs_raw_host_staging(tensor, source_ptr, device)) {
            ggml_sycl_binbcast_tracef("no-stage tensor=%s ptr=%p span=%zu", tensor ? tensor->name : "(null)",
                                      source_ptr, span_bytes);
            return source_ptr;
        }
        if (span_bytes == 0) {
            ggml_sycl_binbcast_tracef("zero-stage tensor=%s ptr=%p", tensor ? tensor->name : "(null)", source_ptr);
            return source_ptr;
        }

        // A recorded kernel bakes this pointer. The handle joins the op's terminal owners, which a recording keeps
        // for the graph's lifetime; a size change that replaces the staging buffer also retires every recorder that
        // baked the old pointer (graph_input_staging_swapped in common.hpp). No wait follows: the pre-stage's copy is
        // ordered ahead on the same stream.
        ggml_sycl::mem_handle graph_input_handle;
        if (void * staged = ggml_sycl_graph_input_staged_ptr(ctx, tensor, span_bytes, device, &graph_input_handle)) {
            ggml_sycl_binbcast_tracef("graph-input-staged tensor=%s bytes=%zu device=%d src=%p dst=%p", tensor->name,
                                      span_bytes, device, source_ptr, staged);
            stage = std::move(graph_input_handle);
            return staged;
        }
        if (ggml_sycl_graph_recording_this_thread()) {
            ggml_sycl_binbcast_tracef("graph-input-miss tensor=%s bytes=%zu device=%d flags=0x%x",
                                      tensor ? tensor->name : "(null)", span_bytes, device,
                                      tensor ? (unsigned) tensor->flags : 0u);
            // Raw host staging needs a blocking copy, which a recording cannot hold. The throw comes ahead of the
            // weight branch, the weight cache stage and the staging allocation, so every source that misses here
            // reaches it, a failing recording takes no staging block from this lambda (resolving the other source may
            // already have staged that one), and a failed allocation cannot hand the recording the host pointer.
            throw ggml_sycl_graph_unrecordable_error(std::string(ggml_op_name(dst->op)) + ": source " +
                                                     (tensor ? tensor->name : "(null)") +
                                                     " is host memory with no staged copy, so it is not "
                                                     "graph-recordable");
        }

        if (ggml_sycl_tensor_is_weight(tensor) && span_bytes <= 1024ull * 1024ull) {
            ggml_sycl_cache_id cache_key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
            ggml_sycl_binbcast_tracef(
                "cache-stage-try tensor=%s bytes=%zu device=%d src=%p key_valid=%d model=%llu name_hash=0x%llx",
                tensor ? tensor->name : "(null)", span_bytes, device, source_ptr, cache_key.valid ? 1 : 0,
                (unsigned long long) cache_key.model_id, (unsigned long long) cache_key.name_hash);
            if (cache_key.valid) {
                ggml_sycl::mem_handle handle;
                auto   result = ggml_sycl::unified_cache_direct_stage_weight(device, cache_key, source_ptr, span_bytes,
                                                                             span_bytes, GGML_LAYOUT_AOS, nullptr,
                                                                             nullptr, main_stream, &handle);
                void * handle_ptr = handle.valid() ? handle.resolve(device).ptr : nullptr;
                ggml_sycl_binbcast_tracef(
                    "cache-stage-result tensor=%s ok=%d fill_failed=%d ptr=%p handle_valid=%d handle_ptr=%p",
                    tensor ? tensor->name : "(null)", result.ok ? 1 : 0, result.fill_failed ? 1 : 0, result.ptr,
                    handle.valid() ? 1 : 0, handle_ptr);
                if (result.ok && result.ptr && handle.valid()) {
                    if (result.event != sycl::event{}) {
                        result.event.wait_and_throw();
                    }
                    weight_stage    = std::move(handle);
                    staged_raw_host = true;
                    ggml_sycl_binbcast_tracef("cache-stage tensor=%s bytes=%zu device=%d src=%p dst=%p",
                                              tensor ? tensor->name : "(null)", span_bytes, device, source_ptr,
                                              result.ptr);
                    return result.ptr;
                }
            }
        }

        ggml_sycl::alloc_request req{};
        req.queue                          = main_stream;
        req.device                         = device;
        req.size                           = span_bytes;
        req.intent.role                    = ggml_sycl::alloc_role::STAGING;
        req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
        req.intent.constraints.must_device = true;
        stage                              = ggml_sycl::unified_allocate(req);
        auto staged_result                 = stage.resolve(device);
        if (!staged_result || !staged_result.on_device || staged_result.ptr == nullptr) {
            GGML_LOG_ERROR("[SYCL-BINBCAST] failed to stage raw host tensor=%s bytes=%zu device=%d\n",
                           tensor ? tensor->name : "(null)", span_bytes, device);
            stage = {};
            return resolved_ptr;
        }

        ggml_sycl_binbcast_tracef("stage tensor=%s bytes=%zu device=%d src=%p dst=%p", tensor ? tensor->name : "(null)",
                                  span_bytes, device, source_ptr, staged_result.ptr);
        GGML_SYCL_DEBUG("[SYCL-BINBCAST] staging raw host tensor=%s bytes=%zu device=%d src=%p dst=%p\n",
                        tensor ? tensor->name : "(null)", span_bytes, device, source_ptr, staged_result.ptr);
        ggml_sycl_graph_safe_memcpy(*main_stream, staged_result.ptr, source_ptr, span_bytes).wait();
        ggml_sycl_binbcast_tracef("stage-copied tensor=%s dst=%p", tensor ? tensor->name : "(null)", staged_result.ptr);
        staged_raw_host = true;
        return staged_result.ptr;
    };

    const size_t src0_need = max_end_bytes(ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03);
    const size_t src1_need = max_end_bytes(ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13);
    src0_d                 = stage_raw_host_source(src0, src0_d, src0_need, src0_stage, src0_weight_stage);
    src1_d                 = stage_raw_host_source(src1, src1_d, src1_need, src1_stage, src1_weight_stage);

    GGML_SYCL_DEBUG("[BINBCAST-PTR] src0=%s src0_host=%p src0_d=%p\n", src0 ? src0->name : "(null)",
                    src0 ? const_cast<void *>(ggml_sycl_host_data(src0)) : nullptr, src0_d);
    GGML_SYCL_DEBUG("[BINBCAST-PTR] src1=%s src1_host=%p src1_d=%p\n", src1 ? src1->name : "(null)",
                    src1 ? const_cast<void *>(ggml_sycl_host_data(src1)) : nullptr, src1_d);
    ggml_sycl_binbcast_tracef("launch op=%s dst=%s src0_d=%p src1_d=%p dst_d=%p types=%s/%s/%s",
                              dst ? ggml_op_name(dst->op) : "(null)", dst ? dst->name : "(null)", src0_d, src1_d, dst_d,
                              src0 ? ggml_type_name(src0->type) : "(null)",
                              src1 ? ggml_type_name(src1->type) : "(null)", dst ? ggml_type_name(dst->type) : "(null)");

    ggml_sycl::unified_cache * cache = nullptr;

    struct inflight_pin {
        ggml_sycl_cache_id key;
        ggml_layout_mode   layout;
        bool               keep_pinned;
    };

    inflight_pin pins[2]   = {};
    int          pin_count = 0;

    auto is_graph_pinned_ptr = [&](const void * ptr, ggml_layout_mode layout) -> bool {
        if (!ptr || ctx.graph_weight_leases.empty()) {
            return false;
        }
        for (const auto & handle : ctx.graph_weight_leases) {
            auto resolved = handle.resolve(device);
            if (resolved.ptr == ptr && resolved.layout == layout) {
                return true;
            }
        }
        return false;
    };

    auto maybe_pin_cached = [&](const ggml_tensor * tensor) {
        if (!tensor || g_ggml_sycl_graph_recording) {
            return;
        }
        const ggml_tensor_layout * layout = ggml_sycl_get_layout_info(tensor);
        if (!layout || !layout->data_ptr) {
            return;
        }
        if (!cache) {
            cache = ggml_sycl::get_unified_cache(*main_stream);
            if (!cache) {
                return;
            }
        }
        ggml_sycl_cache_id key = ggml_backend_sycl_get_weight_cache_key(tensor, device);
        if (!key.valid || !cache->is_cached(key, layout->mode)) {
            return;
        }
        cache->pin(key, layout->mode);
        GGML_SYCL_DEBUG("[SYCL-BINBCAST] pin tensor=%s model=%llu name_hash=0x%llx layout=%d\n", tensor->name,
                        (unsigned long long) key.model_id, (unsigned long long) key.name_hash, (int) layout->mode);
        if (pin_count < 2) {
            pins[pin_count++] = { key, layout->mode, is_graph_pinned_ptr(layout->data_ptr, layout->mode) };
        }
    };

    // Skip per-op pin/unpin when the planner is authoritative and the eviction
    // guard is active, or during graph recording (pin ops are not graph-safe).
    const bool skip_pin = ggml_sycl_should_skip_pin_unpin(device);
    if (!skip_pin) {
        maybe_pin_cached(src0);
        maybe_pin_cached(src1);
    }

    // The binbcast kernel's own event.  Under GGML_SYCL_BINBCAST_EVENT_MODE=reuse it
    // IS the completion event handed to the post-op consumers, which is why validity
    // is tracked separately: an unset event must never reach them.
    sycl::event kernel_event;
    bool        kernel_event_valid = false;
    std::vector<ggml_sycl::mem_handle> terminal_owners;
    if (src0_stage.valid()) terminal_owners.push_back(src0_stage);
    if (src1_stage.valid()) terminal_owners.push_back(src1_stage);
    if (src0_weight_stage.valid()) terminal_owners.push_back(src0_weight_stage);
    if (src1_weight_stage.valid()) terminal_owners.push_back(src1_weight_stage);
    auto terminal_ticket = ggml_sycl::terminal_retention_ticket::prepare(
        { src0_resolved, src1_resolved }, std::move(terminal_owners));

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        kernel_event = op()((const float *) src0_d, (const float *) src1_d, (float *) dst_d, ne00, ne01, ne02, ne03,
                            ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13,
                            nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        kernel_event = op()((const sycl::half *) src0_d, (const sycl::half *) src1_d, (sycl::half *) dst_d, ne00, ne01,
                            ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10, nb11,
                            nb12, nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        kernel_event = op()((const sycl::half *) src0_d, (const float *) src1_d, (sycl::half *) dst_d, ne00, ne01, ne02,
                            ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                            nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32) {
        kernel_event = op()((const int32_t *) src0_d, (const int32_t *) src1_d, (int32_t *) dst_d, ne00, ne01, ne02,
                            ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                            nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16 && dst->type == GGML_TYPE_I16) {
        kernel_event = op()((const int16_t *) src0_d, (const int16_t *) src1_d, (int16_t *) dst_d, ne00, ne01, ne02,
                            ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12,
                            nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F8_E4M3) {
        kernel_event = op()((const ggml_fp8_e4m3_t *) src0_d, (const float *) src1_d, (ggml_fp8_e4m3_t *) dst_d, ne00,
                            ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3, nb00, nb01, nb02, nb03, nb10,
                            nb11, nb12, nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0), ggml_is_contiguous(src1),
                            ggml_is_contiguous(dst), main_stream, file, line, function);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        kernel_event =
            op()((const sycl::ext::oneapi::bfloat16 *) src0_d, (const sycl::ext::oneapi::bfloat16 *) src1_d,
                 (sycl::ext::oneapi::bfloat16 *) dst_d, ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2,
                 ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0),
                 ggml_is_contiguous(src1), ggml_is_contiguous(dst), main_stream, file, line, function);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
        kernel_event =
            op()((const sycl::ext::oneapi::bfloat16 *) src0_d, (const float *) src1_d,
                 (sycl::ext::oneapi::bfloat16 *) dst_d, ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2,
                 ne3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0),
                 ggml_is_contiguous(src1), ggml_is_contiguous(dst), main_stream, file, line, function);
#endif
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__, ggml_type_name(dst->type),
                ggml_type_name(src0->type), ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }

    // Set ONCE here rather than in each branch above, so no branch can mark an
    // unassigned event valid -- the direction that would release a weight-cache
    // pin early.  This is sound only because the chain's trailing `else` ends in
    // GGML_ABORT, which is GGML_NORETURN (`[[noreturn]]` under C++, ggml.h:293)
    // via ggml_abort (ggml.h:368): reaching this line therefore implies one of
    // the op() branches ran and assigned `kernel_event`.  If ggml_abort ever
    // loses noreturn, move this back into the branches -- do not just reorder it.
    kernel_event_valid = true;
    terminal_ticket.mark_submitted(*main_stream);

    // The ONE site that decides where the post-op completion event comes from.
    // Every consumer goes through here, so none of them can be handed a
    // default-constructed (already-complete) event.
    sycl::event done_event;
    bool        done_event_set    = false;
    auto        ensure_done_event = [&]() -> sycl::event {
        if (!done_event_set) {
            const auto mode   = ggml_sycl_get_binbcast_event_mode();
            const auto source = ggml_sycl_binbcast_resolve_event_source(mode, kernel_event_valid);
            if (source == ggml_sycl_binbcast_event_source::KERNEL) {
                done_event = kernel_event;
            } else {
                done_event = ggml_sycl_submit_binbcast_event(*main_stream, mode);
            }
            done_event_set = true;
        }
        return done_event;
    };

    terminal_ticket.commit(ensure_done_event());

    if (dst && dst->op == GGML_OP_MUL && !g_ggml_sycl_graph_recording) {
        try {
            ggml_sycl_set_tensor_ready_event(dst, device, ensure_done_event(), main_stream);
        } catch (...) {
            // The op itself has already been submitted.  If event publication
            // fails, leave the tensor without an async ready edge rather than
            // converting a diagnostic synchronization aid into a hard failure.
        }
    }

    if (pin_count > 0 && cache) {
        try {
            if (g_ggml_sycl_debug) {
                const auto mode = ggml_sycl_get_binbcast_event_mode();
                // `source` distinguishes a configured `reuse` from one that actually
                // took effect; a reuse run that fell back still shows submission.
                // Wording asserted on by tests/test-unified-cache-unpin-event.cpp --
                // keep the key names ("mode=", "source=", "pins=") stable.
                GGML_LOG_INFO("[SYCL-BINBCAST] unpin event mode=%s source=%s pins=%d\n",
                              ggml_sycl_binbcast_event_mode_name(mode),
                              ggml_sycl_binbcast_event_source_name(
                                  ggml_sycl_binbcast_resolve_event_source(mode, kernel_event_valid)),
                              pin_count);
            }
            const sycl::event unpin_event = ensure_done_event();
            for (int i = 0; i < pin_count; ++i) {
                if (!pins[i].keep_pinned) {
                    cache->unpin_on_event(pins[i].key, pins[i].layout, unpin_event);
                }
            }
        } catch (...) {
            for (int i = 0; i < pin_count; ++i) {
                if (!pins[i].keep_pinned) {
                    cache->unpin(pins[i].key, pins[i].layout);
                }
            }
        }
    }

    if (staged_raw_host) {
        main_stream->wait_and_throw();
    }
}

inline void ggml_sycl_op_add(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    if (g_ggml_sycl_debug) {
        const ggml_tensor * src0    = dst.src(0).raw();
        const ggml_tensor * src1    = dst.src(1).raw();
        const ggml_tensor * raw_dst = dst.raw();
        const ggml_tensor * dst     = raw_dst;  // NOLINT: shadows param; needed by GGML_TENSOR_BINARY_OP_LOCALS
        GGML_TENSOR_BINARY_OP_LOCALS
        ggml_sycl_debug_dump_tensor("ADD src0", src0);
        ggml_sycl_debug_dump_tensor("ADD src1", src1);
        ggml_sycl_debug_dump_tensor("ADD dst", raw_dst);
        ggml_sycl_debug_check_tensor_ptr("ADD src0", src0);
        ggml_sycl_debug_check_tensor_ptr("ADD src1", src1);
        ggml_sycl_debug_check_tensor_ptr("ADD dst", raw_dst);
        const size_t src0_need  = ggml_sycl_max_end_bytes(ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03);
        const size_t src1_need  = ggml_sycl_max_end_bytes(ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13);
        const size_t dst_need   = ggml_sycl_max_end_bytes(ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3);
        const size_t src0_avail = ggml_sycl_available_bytes(src0);
        const size_t src1_avail = ggml_sycl_available_bytes(src1);
        const size_t dst_avail  = ggml_sycl_available_bytes(raw_dst);
        if (src0_need > src0_avail || src1_need > src1_avail || dst_need > dst_avail) {
            GGML_LOG_ERROR(
                "[SYCL-ADD-DBG] OOB access detected: src0=%s need=%zu avail=%zu, src1=%s need=%zu avail=%zu, "
                "dst=%s need=%zu avail=%zu\n",
                src0->name, src0_need, src0_avail, src1->name, src1_need, src1_avail, raw_dst->name, dst_need,
                dst_avail);
            GGML_ABORT("SYCL ADD OOB bounds");
        }
    }
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_add>>(ctx, dst.src(0).raw(), dst.src(1).raw(),
                                                   const_cast<ggml_tensor *>(dst.raw()));
}

inline void ggml_sycl_op_sub(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_sub>>(ctx, dst.src(0).raw(), dst.src(1).raw(),
                                                   const_cast<ggml_tensor *>(dst.raw()));
}

inline void ggml_sycl_op_mul(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_mul>>(ctx, dst.src(0).raw(), dst.src(1).raw(),
                                                   const_cast<ggml_tensor *>(dst.raw()));
}

inline void ggml_sycl_op_div(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_div>>(ctx, dst.src(0).raw(), dst.src(1).raw(),
                                                   const_cast<ggml_tensor *>(dst.raw()));
}

inline void ggml_sycl_op_repeat(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_repeat>>(ctx, dst.raw(), dst.src(0).raw(),
                                                      const_cast<ggml_tensor *>(dst.raw()));
}

void ggml_sycl_add(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);
    ggml_sycl_op_add(ctx, dst);
}

void ggml_sycl_sub(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);
    ggml_sycl_op_sub(ctx, dst);
}

void ggml_sycl_mul(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);
    const ggml_tensor *  raw_dst = dst.raw();

    if (g_ggml_sycl_debug) {
        const ggml_tensor * src0           = raw_dst ? raw_dst->src[0] : nullptr;
        const ggml_tensor * src1           = raw_dst ? raw_dst->src[1] : nullptr;
        const bool          is_result_norm = raw_dst && strcmp(raw_dst->name, "result_norm") == 0;
        const bool          is_output_norm = src1 && strcmp(src1->name, "output_norm.weight") == 0;

        if (is_result_norm || is_output_norm) {
            const int    device      = ctx.device;
            void *       src0_ptr    = src0 ? ggml_sycl_resolve_tensor_ptr(src0, device) : nullptr;
            void *       src1_ptr    = src1 ? ggml_sycl_resolve_tensor_ptr(src1, device) : nullptr;
            void *       dst_ptr     = raw_dst ? ggml_sycl_get_data_ptr(raw_dst, device) : nullptr;
            const char * src0_layout = (src0 && src0->layout) ? ggml_sycl_layout_mode_name(src0->layout->mode) : "none";
            const char * src1_layout = (src1 && src1->layout) ? ggml_sycl_layout_mode_name(src1->layout->mode) : "none";

            fprintf(stderr,
                    "[SYCL-MUL-DBG] device=%d graph_recording=%d dst=%s src0=%s src1=%s src0_ptr=%p src1_ptr=%p "
                    "dst_ptr=%p src0_layout=%s src1_layout=%s last_graph_event=%d has_barrier=%d",
                    device, g_ggml_sycl_graph_recording ? 1 : 0, raw_dst ? raw_dst->name : "null",
                    src0 ? src0->name : "null", src1 ? src1->name : "null", src0_ptr, src1_ptr, dst_ptr, src0_layout,
                    src1_layout, ctx.last_graph_event.has_value() ? 1 : 0,
                    (ctx.has_pending_barrier && ctx.barrier_event.has_value()) ? 1 : 0);
#ifdef GGML_SYCL_GRAPH
            fprintf(stderr, " exec_graph=%d graph_nodes=%d graph_decode=%d\n", ctx.exec_graph ? 1 : 0,
                    ctx.exec_graph_n_nodes, ctx.exec_graph_is_decode ? 1 : 0);
#else
            fprintf(stderr, " exec_graph=0\n");
#endif
        }
    }

    // oneDNN path for PP row-broadcast MUL — disabled by default.
    // oneDNN's after_exec_hook syncs GPU after each execute(), costing
    // 0.134ms/call vs 0.059ms for the SYCL kernel (2.3x overhead from sync).
    // Enable with GGML_SYCL_ONEDNN_MUL=1 for testing.
    static const bool use_dnnl_mul = [] {
        const char * env = getenv("GGML_SYCL_ONEDNN_MUL");
        return env != nullptr && std::string(env) != "0";
    }();

#if GGML_SYCL_DNNL
    if (use_dnnl_mul && !g_ggml_sycl_graph_recording) {
        const auto & src0 = dst.src(0);
        const auto & src1 = dst.src(1);

        const bool    is_f32     = src0.type() == GGML_TYPE_F32 && src1.type() == GGML_TYPE_F32;
        const bool    contiguous = src0.nb(0) == sizeof(float) && src1.nb(0) == sizeof(float);
        const bool    row_bcast  = src1.ne(1) == 1 && src1.ne(2) == 1 && src1.ne(3) == 1 && src0.ne(0) == src1.ne(0);
        const int64_t batch      = src0.ne(1) * src0.ne(2) * src0.ne(3);

        if (is_f32 && contiguous && row_bcast && batch >= 128) {
            const float * src0_ptr = src0.resolve_as<const float>();
            const float * src1_ptr = src1.resolve_as<const float>();
            float *       dst_ptr  = dst.resolve_as<float>();
            auto          q        = ctx.stream();

            // A declined scratchpad wrote nothing to dst: fall through to ggml_sycl_op_mul below.
            if (DnnlBinaryWrapper::binary_broadcast_row(ctx, DnnlBinaryWrapper::op::MUL, src0_ptr, src1_ptr, dst_ptr, batch,
                                                        src0.ne(0), DnnlBinaryWrapper::dt::f32, q)) {
                return;
            }
        }
    }
#else
    (void) use_dnnl_mul;
#endif

    ggml_sycl_op_mul(ctx, dst);

    // Cache FFN norm output for TP: the GGML scheduler may reuse this buffer
    // before device 1 can access it. Cache immediately after MUL completes.
    if (g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1 && strncmp(raw_dst->name, "ffn_norm-", 9) == 0) {
        int        layer      = atoi(raw_dst->name + 9);
        size_t     size       = ggml_nbytes(raw_dst);
        // IMPORTANT: Use device-specific pointer for TP mode!
        void *     dst_ptr    = ggml_sycl_get_data_ptr(raw_dst, ctx.device);
        // DEBUG: Check if MUL runs for batch=1
        static int mul_b1_dbg = 0;
        if (g_ggml_sycl_tp_debug && raw_dst->ne[1] == 1 && layer == 0 && mul_b1_dbg++ < 5) {
            ctx.stream()->wait();
            float check[4];
            ggml_sycl_binbcast_debug_read_f32(*ctx.stream(), ctx.device, check, dst_ptr, 4);
            fprintf(stderr, "TP DEBUG MUL ffn_norm-0 batch=1: caching dst_ptr=%p dst[0..3]=[%f,%f,%f,%f]\n", dst_ptr,
                    check[0], check[1], check[2], check[3]);
        }
        ggml_sycl_tp_cache_ffn_norm(layer, dst_ptr, raw_dst->ne[0], raw_dst->ne[1], size, ctx.stream());
    }
}

void ggml_sycl_div(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);
    ggml_sycl_op_div(ctx, dst);
}

void ggml_sycl_repeat(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/1);
    ggml_sycl_op_repeat(ctx, dst);
}

// Specialized ADD1 kernel: dst[i] = src0[i] + scalar
// Much more efficient than generic broadcast for single-scalar addition
template <typename T>
static void k_add1(const T * __restrict__ src0,
                   const T scalar,
                   T * __restrict__ dst,
                   const int64_t            n,
                   const sycl::nd_item<3> & item) {
    const int64_t i = item.get_global_id(2);
    if (i >= n) {
        return;
    }

    dst[i] = src0[i] + scalar;
}

// ADD1 operation: add a single scalar to all elements
// Optimized path when src1 has exactly 1 element
void ggml_sycl_add1(ggml_backend_sycl_context & ctx, ggml_sycl::sycl_tensor dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst.raw(), /*num_src=*/2);

    const ggml_tensor * src0    = dst.src(0).raw();
    const ggml_tensor * src1    = dst.src(1).raw();
    const ggml_tensor * raw_dst = dst.raw();

    GGML_ASSERT(ggml_nelements(src1) == 1);

    const int       device = ctx.device;
    dpct::queue_ptr stream = ctx.stream();

    const int64_t n = ggml_nelements(src0);

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && raw_dst->type == GGML_TYPE_F32) {
        const float * src0_d = (const float *) ggml_sycl_get_data_ptr(src0, device);
        float *       dst_d  = (float *) ggml_sycl_get_data_ptr(raw_dst, device);

        // Category C: synchronous wait required — CPU reads scalar from device
        // to pass as a captured kernel argument in the parallel_for below.
        float scalar;
        ggml_sycl_graph_safe_memcpy(*stream, &scalar, ggml_sycl_get_data_ptr(src1, device), sizeof(float));
        if (!g_ggml_sycl_graph_recording) {
            stream->wait();
        }

        const int block_size = 256;
        const int num_blocks = (n + block_size - 1) / block_size;

        ggml_sycl_submit_binbcast_kernel(
            *stream, "sycl.binbcast.add1", "role=binbcast;mode=kernel;op=add1;type=f32",
            [&](sycl::queue & profiled_queue) {
                return profiled_queue.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks * block_size), sycl::range<3>(1, 1, block_size)),
                    [=](sycl::nd_item<3> item) { k_add1(src0_d, scalar, dst_d, n, item); });
            });
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && raw_dst->type == GGML_TYPE_F16) {
        const sycl::half * src0_d = (const sycl::half *) ggml_sycl_get_data_ptr(src0, device);
        sycl::half *       dst_d  = (sycl::half *) ggml_sycl_get_data_ptr(raw_dst, device);

        // Category C: synchronous wait required — CPU reads scalar from device
        // to pass as a captured kernel argument in the parallel_for below.
        float scalar_f32;
        ggml_sycl_graph_safe_memcpy(*stream, &scalar_f32, ggml_sycl_get_data_ptr(src1, device), sizeof(float));
        if (!g_ggml_sycl_graph_recording) {
            stream->wait();
        }
        sycl::half scalar = sycl::half(scalar_f32);

        const int block_size = 256;
        const int num_blocks = (n + block_size - 1) / block_size;

        ggml_sycl_submit_binbcast_kernel(
            *stream, "sycl.binbcast.add1", "role=binbcast;mode=kernel;op=add1;type=f16_from_f32",
            [&](sycl::queue & profiled_queue) {
                return profiled_queue.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks * block_size), sycl::range<3>(1, 1, block_size)),
                    [=](sycl::nd_item<3> item) { k_add1(src0_d, scalar, dst_d, n, item); });
            });
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && raw_dst->type == GGML_TYPE_F16) {
        const sycl::half * src0_d = (const sycl::half *) ggml_sycl_get_data_ptr(src0, device);
        sycl::half *       dst_d  = (sycl::half *) ggml_sycl_get_data_ptr(raw_dst, device);

        // Category C: synchronous wait required — CPU reads scalar from device
        // to pass as a captured kernel argument in the parallel_for below.
        sycl::half scalar;
        ggml_sycl_graph_safe_memcpy(*stream, &scalar, ggml_sycl_get_data_ptr(src1, device), sizeof(sycl::half));
        if (!g_ggml_sycl_graph_recording) {
            stream->wait();
        }

        const int block_size = 256;
        const int num_blocks = (n + block_size - 1) / block_size;

        ggml_sycl_submit_binbcast_kernel(
            *stream, "sycl.binbcast.add1", "role=binbcast;mode=kernel;op=add1;type=f16",
            [&](sycl::queue & profiled_queue) {
                return profiled_queue.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks * block_size), sycl::range<3>(1, 1, block_size)),
                    [=](sycl::nd_item<3> item) { k_add1(src0_d, scalar, dst_d, n, item); });
            });
    } else {
        // Fallback to generic broadcast for unsupported types
        ggml_sycl_op_add(ctx, dst);
    }
}

// Fused MUL + ADD kernel: dst = x * scale + bias
// Optimized for the common scale+bias pattern in normalization
// No __restrict__: the fusion alias gate (fusion-alias.hpp) admits dst identical to x, scale or bias, and each
// element is read and written by one work-item, which restrict would make formally undefined.
template <typename T>
static void k_mul_add_fused(const T *                x,
                            const T *                scale,
                            const T *                bias,
                            T *                      dst,
                            const int64_t            ne0,
                            const int64_t            ne1,
                            const int64_t            ne_scale0,
                            const int64_t            ne_bias0,
                            const sycl::nd_item<3> & item) {
    const int64_t i0 = item.get_global_id(2);
    const int64_t i1 = item.get_global_id(1);

    if (i0 >= ne0 || i1 >= ne1) {
        return;
    }

    const int64_t idx       = i1 * ne0 + i0;
    const int64_t scale_idx = i0 % ne_scale0;
    const int64_t bias_idx  = i0 % ne_bias0;

    dst[idx] = x[idx] * scale[scale_idx] + bias[bias_idx];
}

// Fused MUL + ADD operation
// Pattern: mul_node = x * scale, add_node = mul_node + bias
// Fused: dst = x * scale + bias
void ggml_sycl_op_mul_add_fused(ggml_backend_sycl_context & ctx, ggml_tensor * mul_node, ggml_tensor * add_node) {
    GGML_ASSERT(mul_node->op == GGML_OP_MUL);
    GGML_ASSERT(add_node->op == GGML_OP_ADD);

    // Get input tensors
    // MUL: src[0] = x, src[1] = scale
    // ADD: src[0] = mul_result, src[1] = bias
    ggml_tensor * x     = mul_node->src[0];
    ggml_tensor * scale = mul_node->src[1];
    ggml_tensor * bias  = add_node->src[1];

    // Handle case where scale/bias might be swapped
    if (ggml_nelements(x) < ggml_nelements(scale)) {
        std::swap(x, scale);
    }
    if (add_node->src[0] != mul_node && add_node->src[1] == mul_node) {
        // ADD has form: bias + mul_result, swap to get mul_result + bias
        bias = add_node->src[0];
    }

    // Verify types
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(bias->type == GGML_TYPE_F32);
    GGML_ASSERT(add_node->type == GGML_TYPE_F32);

    // Get data pointers
    const int     device  = ctx.device;
    const float * x_d     = (const float *) ggml_sycl_get_data_ptr(x, device);
    const float * scale_d = (const float *) ggml_sycl_get_data_ptr(scale, device);
    const float * bias_d  = (const float *) ggml_sycl_get_data_ptr(bias, device);
    float *       dst_d   = (float *) ggml_sycl_get_data_ptr(add_node, device);

    dpct::queue_ptr stream = ctx.stream();

    const int64_t ne0       = x->ne[0];
    const int64_t ne1       = ggml_nrows(x);
    const int64_t ne_scale0 = scale->ne[0];
    const int64_t ne_bias0  = bias->ne[0];

    // Launch kernel
    const int block_size = 256;
    const int grid_x     = (ne0 + block_size - 1) / block_size;
    const int grid_y     = ne1;

    sycl::range<3> block_dims(1, 1, block_size);
    sycl::range<3> grid_dims(1, grid_y, grid_x * block_size);

    ggml_sycl_submit_binbcast_kernel(
        *stream, "sycl.binbcast.mul_add_fused", "role=binbcast;mode=kernel;op=mul_add_fused",
        [&](sycl::queue & profiled_queue) {
            return profiled_queue.parallel_for(sycl::nd_range<3>(grid_dims, block_dims), [=](sycl::nd_item<3> item) {
                k_mul_add_fused(x_d, scale_d, bias_d, dst_d, ne0, ne1, ne_scale0, ne_bias0, item);
            });
        });
}

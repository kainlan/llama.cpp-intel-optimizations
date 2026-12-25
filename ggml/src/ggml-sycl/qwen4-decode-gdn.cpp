// SPDX-License-Identifier: MIT AND Apache-2.0
//
// The kernels and the launches of the two ends of a resident Qwen4 recurrent layer; the plan is in
// qwen4-decode-gdn.hpp.
//
// Running the parts of a decode layer in a few launches with no host step between them follows Intel's
// vllm-xpu-kernels (Apache-2.0, PR 755, commit af275eb899); see licenses/LICENSE-vllm-xpu-kernels. Only that
// structure is taken. The kernels below are written against this backend's Q8_0 layout, quantizer and unary ops.
//
// Each stage is two launches on one in-order queue, and no kernel waits between work-groups.
//   CONV_TO_GDN  conv: per row, the depthwise convolution and SiLU (q and k to scratch, v to its place) and the
//                beta/alpha input quantized to Q8_1;
//                norm: one sub-group per q head, k head, beta value and gate value of a row.
//   GDN_TO_OUT   norm: one work-group per (row, head): RMS norm, weight, sigmoid gate, quantized to Q8_1;
//                out: one sub-group per (row, output) of the output MUL_MAT.
#include "qwen4-decode-gdn.hpp"

#include "common.hpp"
#include "presets.hpp"
#include "quants.hpp"
#include "sycl-kernel-profiler.hpp"
#include "unary-op-kernels.hpp"
#include "unified-cache.hpp"
#include "vecdotq.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <utility>

bool ggml_sycl_qwen4_decode_gdn_enabled() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_SYCL_QWEN4_FUSED_DECODE");
        return value != nullptr && std::strcmp(value, "2") == 0;
    }();
    return on;
}

namespace ggml_sycl::qwen4_gdn {
namespace {

constexpr int SG          = WARP_SIZE;
constexpr int QK_CHANNELS = kernel::QK_CHANNELS;
static_assert(SG == kernel::LANES, "the shared arithmetic strides a head by the sub-group size");

// The activations of the kernels: the backend's unary ops, so a fused value matches the op it replaces.
struct device_math {
    static float silu(const float x) { return ggml_sycl_unary::op_silu(x); }

    static float sigmoid(const float x) { return ggml_sycl_unary::op_sigmoid(x); }

    static float softplus(const float x) { return ggml_sycl_unary::op_softplus(x); }

    static float rsqrt(const float x) { return sycl::rsqrt(x); }
};

// One row's scratch of CONV_TO_GDN: q and k before their norms, then the beta/alpha input as Q8_1. A Q8_1 vector is
// its quants followed by one half2 (scale, sum) per block.
constexpr size_t OFF_QK         = 0;
constexpr size_t OFF_CUR        = OFF_QK + QK_CHANNELS * sizeof(float);
constexpr size_t CONV_ROW_BYTES = OFF_CUR + N_EMBD + N_EMBD / QK8_1 * sizeof(sycl::half2);
// One row's scratch of GDN_TO_OUT: the normed and gated heads as Q8_1.
constexpr size_t OUT_ROW_BYTES  = OUT_IN + OUT_IN / QK8_1 * sizeof(sycl::half2);
static_assert(CONV_ROW_BYTES % sizeof(float) == 0 && OUT_ROW_BYTES % sizeof(float) == 0, "rows must stay aligned");

constexpr int HEAD_SGS = HEAD_DIM / SG;  // sub-groups that cover one head
static_assert(HEAD_DIM % SG == 0, "a head must be a whole number of sub-groups");

// The kernel profiler's label for one launch of this file, `name` being a string literal.
ggml_sycl_profile_label launch_label(sycl::queue & q, const char * name) {
    ggml_sycl_profile_label label{};
    label.name       = name;
    label.category   = "op";
    label.queue_kind = "compute";
    if (ggml_sycl_kernel_profile_enabled()) {
        label.device = ggml_sycl_get_device_id_from_queue(q);
    }
    return label;
}

// Quantizes 32 floats to block `block` of a Q8_1 vector of `length` quants, one lane of the sub-group per value. The
// arithmetic is quantize_q8_1_impl()'s, so the activations are rounded as the separate MUL_MATs round them.
__dpct_inline__ void quantize_block(const float             value,
                                    int8_t *                vector,
                                    const int               length,
                                    const int               block,
                                    const sycl::sub_group & sg) {
    const int   lane = sg.get_local_linear_id();
    const float sum  = sycl::reduce_over_group(sg, value, sycl::plus<float>());
    const float amax = sycl::reduce_over_group(sg, sycl::fabs(value), sycl::maximum<float>());
    const float d    = amax == 0 ? 1 : amax / 127;

    vector[block * QK8_1 + lane] = static_cast<int8_t>(sycl::round(value / d));
    if (lane == 0) {
        auto * ds = reinterpret_cast<sycl::half2 *>(vector + length);
        ds[block] = sycl::half2(sycl::half(amax == 0 ? 0 : d), sycl::half(sum));
    }
}

// This lane's share of the dot of row `row` of a Q8_0 SOA matrix (nrows x ncols) with a Q8_1 vector of ncols values.
// Summed over a sub-group of 32 lanes it is the whole dot.
__dpct_inline__ float dot_q8_row(const void *   matrix,
                                 const int      nrows,
                                 const int      ncols,
                                 const int      row,
                                 const int8_t * vector,
                                 const int      lane) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q8_0>;
    using block_traits = block_type::traits;

    constexpr int lanes_per_block = block_traits::qi / block_traits::vdr_mmvq;
    constexpr int blocks_per_sg   = SG / lanes_per_block;
    static_assert(SG % lanes_per_block == 0, "a sub-group must cover whole blocks");

    const int    blocks_per_row = ncols / block_traits::qk;
    const int    nblocks        = nrows * blocks_per_row;
    const int    iqs            = block_traits::vdr_mmvq * (lane % lanes_per_block);
    const auto * scales         = reinterpret_cast<const sycl::half2 *>(vector + ncols);

    float partial = 0.0f;
    for (int kb = lane / lanes_per_block; kb < blocks_per_row; kb += blocks_per_sg) {
        partial += reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>()(
            matrix, block_type::get_block_offset(row * blocks_per_row + kb, nblocks),
            block_type::get_d_offset_kbn(nrows, ncols, row, kb), vector + kb * QK8_1, scales + kb, iqs);
    }
    return partial;
}

// The sub-group's sum of the squares of one head.
__dpct_inline__ float head_sum_of_squares(const float * head, const sycl::sub_group & sg) {
    return sycl::reduce_over_group(sg, kernel::head_squares(head, sg.get_local_linear_id()), sycl::plus<float>());
}

sycl::event launch_conv(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const float * in      = a.conv_input;
    const float * conv_w  = a.conv_w;
    const float * cur     = a.cur;
    float *       silu    = a.silu;
    char *        scratch = static_cast<char *>(a.scratch);
    const int     tokens  = a.seq_tokens;

    constexpr size_t local      = 8 * SG;
    constexpr int    conv_items = N_CHANNELS / local;  // groups of a row that convolve
    constexpr int    cur_items  = N_EMBD / local;      // groups of a row that quantize cur
    constexpr int    row_groups = conv_items + cur_items;
    static_assert(N_CHANNELS % local == 0 && N_EMBD % local == 0, "the work-groups must cover whole rows");
    static_assert(local <= REQUIRED_WORK_GROUP, "decide() must refuse a card that cannot hold this group");
    const size_t groups = static_cast<size_t>(a.rows) * row_groups;

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_gdn_decode_conv");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.depends_on(a.depends);
            cgh.parallel_for(
                sycl::nd_range<1>(groups * local, local), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const int group = it.get_group(0);
                    const int row   = group / row_groups;
                    const int part  = group % row_groups;
                    char *    mine  = scratch + row * CONV_ROW_BYTES;

                    if (part < conv_items) {
                        // One channel per item.
                        const int channel = part * static_cast<int>(local) + it.get_local_id(0);
                        kernel::conv_channel<device_math>(in, conv_w, tokens, row, channel,
                                                          reinterpret_cast<float *>(mine + OFF_QK), silu);
                    } else {
                        const auto sg    = it.get_sub_group();
                        const int  block = sg.get_group_linear_id() +
                                          (part - conv_items) * static_cast<int>(sg.get_group_linear_range());
                        quantize_block(cur[row * N_EMBD + block * QK8_1 + sg.get_local_linear_id()],
                                       reinterpret_cast<int8_t *>(mine + OFF_CUR), N_EMBD, block, sg);
                    }
                });
        });
    });
}

sycl::event launch_norm(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const void *  ba_w    = a.ba_w;
    const float * dt      = a.dt;
    const float * alpha   = a.a;
    float *       q_out   = a.q;
    float *       k_out   = a.k;
    float *       gate    = a.gate;
    float *       beta    = a.beta;
    const char *  scratch = static_cast<const char *>(a.scratch);
    const float   eps_q   = a.eps_q;
    const float   eps_k   = a.eps_k;
    const float   scale_q = a.scale_q;
    const float   scale_k = a.scale_k;

    constexpr int row_sgs = 2 * KQ_HEADS + BA_OUT;  // q heads, k heads, then the beta and alpha values
    const size_t  groups  = static_cast<size_t>(a.rows) * row_sgs;

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_gdn_decode_norm");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>(groups * SG, SG),  // one sub-group per (row, head or value)
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                 const auto   sg    = it.get_sub_group();
                                 const int    lane  = sg.get_local_linear_id();
                                 const int    group = it.get_group(0);
                                 const int    row   = group / row_sgs;
                                 const int    index = group % row_sgs;
                                 const char * mine  = scratch + row * CONV_ROW_BYTES;

                                 if (index < 2 * KQ_HEADS) {
                                     const bool    is_q = index < KQ_HEADS;
                                     const float * qk    = reinterpret_cast<const float *>(mine + OFF_QK);
                                     const float   sum   = head_sum_of_squares(qk + index * HEAD_DIM, sg);
                                     const float   scale = kernel::rms_scale<device_math>(sum, is_q ? eps_q : eps_k);
                                     kernel::qk_store(qk, row, index, lane, scale, is_q ? scale_q : scale_k, q_out,
                                                      k_out);
                                     return;
                                 }

                                 const int      o   = index - 2 * KQ_HEADS;
                                 const int8_t * cur = reinterpret_cast<const int8_t *>(mine + OFF_CUR);
                                 const float    sum = sycl::reduce_over_group(
                                     sg, dot_q8_row(ba_w, BA_OUT, N_EMBD, o, cur, lane), sycl::plus<float>());
                                 if (lane == 0) {
                                     kernel::gate_store<device_math>(sum, row, o, dt, alpha, beta, gate);
                                 }
                             });
        });
    });
}

sycl::event launch_out_norm(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const float * gdn_out  = a.gdn_out;
    const float * z        = a.z;
    const float * norm_w   = a.norm_w;
    char *        scratch  = static_cast<char *>(a.scratch);
    const size_t  z_stride = a.z_stride;
    const float   eps      = a.eps;
    const size_t  groups   = static_cast<size_t>(a.rows) * V_HEADS;

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_gdn_decode_out_norm");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.depends_on(a.depends);
            cgh.parallel_for(sycl::nd_range<1>(groups * SG, SG),  // one sub-group per (row, head)
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                 const auto sg    = it.get_sub_group();
                                 const int  lane  = sg.get_local_linear_id();
                                 const int  group = it.get_group(0);
                                 const int  row   = group / V_HEADS;
                                 const int  hd    = group % V_HEADS;

                                 const float * head  = gdn_out + kernel::out_head(row, hd);
                                 const float * gate  = z + kernel::z_head(row, hd, z_stride);
                                 const float   sum   = head_sum_of_squares(head, sg);
                                 const float   scale = kernel::rms_scale<device_math>(sum, eps);
                                 int8_t *      out_q = reinterpret_cast<int8_t *>(scratch + row * OUT_ROW_BYTES);

                                 for (int n = 0; n < HEAD_SGS; n++) {
                                     const int   c = lane + n * SG;
                                     const float value = kernel::out_value<device_math>(head, gate, norm_w, scale, c);
                                     quantize_block(value, out_q, OUT_IN, hd * HEAD_SGS + n, sg);
                                 }
                             });
        });
    });
}

sycl::event launch_out_mul_mat(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const void * out_w   = a.out_w;
    float *      out     = a.out;
    const char * scratch = static_cast<const char *>(a.scratch);

    constexpr size_t local  = 16 * SG;
    const size_t     groups = static_cast<size_t>(a.rows) * N_EMBD / 16;
    static_assert(local <= REQUIRED_WORK_GROUP, "decide() must refuse a card that cannot hold this group");

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_gdn_decode_out_mul_mat");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>(groups * local, local),  // one sub-group per (row, output)
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                 const auto sg   = it.get_sub_group();
                                 const int  lane = sg.get_local_linear_id();
                                 const int  index =
                                     it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id();
                                 const int row = index / N_EMBD;
                                 const int o   = index % N_EMBD;

                                 const int8_t * in  = reinterpret_cast<const int8_t *>(scratch + row * OUT_ROW_BYTES);
                                 const float    sum = sycl::reduce_over_group(
                                     sg, dot_q8_row(out_w, N_EMBD, OUT_IN, o, in, lane), sycl::plus<float>());
                                 if (lane == 0) {
                                     out[row * N_EMBD + o] = sum;
                                 }
                             });
        });
    });
}

// The first tensor a stage could not bind, and the check that refused it.
struct refusal {
    const ggml_tensor * tensor = nullptr;
    const char *        why    = nullptr;

    void note(const ggml_tensor * t, const char * reason) {
        if (why == nullptr) {
            tensor = t;
            why    = reason != nullptr ? reason : "not bindable";
        }
    }
};

// Once for each decline and refusing check: the checks are string literals, so their number is bounded.
void warn_decline(const decline why, const refusal & refused = {}) {
    static std::mutex                             mutex;
    static std::set<std::pair<int, const char *>> seen;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!seen.emplace(static_cast<int>(why), refused.why).second) {
            return;
        }
    }
    if (refused.why == nullptr) {
        GGML_LOG_WARN("[QWEN4-GDN] fused decode declined: %s (each reason is reported once)\n", decline_name(why));
        return;
    }
    GGML_LOG_WARN("[QWEN4-GDN] fused decode declined: %s: %s: %s (each reason is reported once)\n", decline_name(why),
                  refused.tensor != nullptr ? refused.tensor->name : "?", refused.why);
}

}  // namespace

size_t scratch_bytes(const stage st, const int rows) {
    return static_cast<size_t>(rows) * (st == stage::CONV_TO_GDN ? CONV_ROW_BYTES : OUT_ROW_BYTES);
}

sycl::event launch(const launch_args & args) {
    const bool  conv = args.st == stage::CONV_TO_GDN;
    launch_args a    = args;
    // The queue is in order, so the second launch sees the first; only the first needs the caller's events.
    conv ? launch_conv(a) : launch_out_norm(a);
    a.depends.clear();
    try {
        return conv ? launch_norm(a) : launch_out_mul_mat(a);
    } catch (const sycl::exception &) {
        // A queued launch still reads the caller's buffers and the caller drops its leases on the way out: drain first.
        try {
            a.queue->wait();
        } catch (const sycl::exception &) {  // the launch's own error is the one to report
        }
        throw;
    }
}

namespace {

// Device memory for the launches of a recording command graph: they run again after this dispatch is gone, so the
// scratch is a graph temporary in the RUNTIME zone. The eager path's SCRATCH slice is reset between tokens. The stages
// of one recording share it: the stream is in order (decide() declines otherwise), so no two of them run at once, in a
// replay either.
ggml_sycl::mem_handle recorded_scratch_handle(ggml_backend_sycl_context & ctx,
                                              sycl::queue *               stream,
                                              const size_t                bytes) {
    ggml_sycl::mem_handle * const shared = ggml_sycl::graph_recording_scratch_slot();
    if (shared != nullptr && shared->valid() && shared->size() >= bytes) {
        return *shared;
    }

    ggml_sycl::alloc_request req{};
    req.queue                                     = stream;
    req.device                                    = ctx.device;
    req.size                                      = bytes;
    req.suppress_failure_log                      = true;
    req.intent.role                               = ggml_sycl::alloc_role::GRAPH_TMP;
    req.intent.category                           = ggml_sycl::runtime_category::GRAPH;
    req.intent.cohort_id                          = "qwen4_gdn_decode";
    req.intent.constraints.must_device            = true;
    req.intent.constraints.prefer_vram_zone       = ggml_sycl::vram_zone_id::RUNTIME;
    req.intent.constraints.forbid_vram_zone_spill = true;
    req.intent.constraints.cascade_step           = true;  // a refusal declines the stage to the ordinary kernels

    ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return {};
    }
    ggml_sycl::mem_handle handle =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const ggml_sycl::resolved_ptr ptr = handle.resolve(ctx.device);
    if (!ptr || !ptr.on_device) {
        return {};
    }
    if (shared != nullptr) {
        *shared = handle;
    }
    return handle;
}

// A dense Q8_0 weight in its device SOA copy. The lease moves into `owners`, and a pending upload into `depends`.
const void * bind_dense_soa(const ggml_tensor *                  w,
                            const int                            device,
                            std::vector<ggml_sycl::mem_handle> & owners,
                            std::vector<sycl::event> &           depends) {
    ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache_for_device(device);
    if (!cache) {
        return nullptr;
    }
    auto found = cache->get_weight_ptr(ggml_backend_sycl_get_weight_cache_key(w, device));
    if (!found || !found.on_device || found.layout != GGML_LAYOUT_SOA || found.byte_size < ggml_nbytes(w) ||
        !found.retained_handle->is_weight() || found.retained_handle->device() != device) {
        return nullptr;
    }
    if (found.has_ready_event) {
        depends.push_back(found.ready_event);
    }
    owners.push_back(std::move(*found.retained_handle));
    return found.ptr;
}

// Where `t`'s data is on the device, through the buffer it is a view of. Null where that buffer has no dense one.
float * bind_tensor(const ggml_sycl_qwen4_moe_hooks & hooks, const ggml_tensor * t, refusal & refused) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    if (root->buffer != t->buffer || t->view_offs % sizeof(float) != 0 ||
        static_cast<const char *>(t->data) != static_cast<const char *>(root->data) + t->view_offs) {
        refused.note(t, "view does not lie where its source says");
        return nullptr;
    }
    float * base = hooks.compute(hooks.self, root);
    if (base == nullptr) {
        refused.note(t, hooks.why != nullptr ? hooks.why(hooks.self) : nullptr);
        return nullptr;
    }
    return base + t->view_offs / sizeof(float);
}

// Resolves the operands and weights the launches use into `args` and states what it found in `f`.
void bind_stage(ggml_backend_sycl_context &       ctx,
                const block &                     b,
                const ggml_sycl_qwen4_moe_hooks & hooks,
                facts &                           f,
                launch_args &                     args,
                refusal &                         refused) {
    const auto aos = [&](const int role) {
        const void * ptr = hooks.weight_aos(hooks.self, b.weights[role]);
        if (ptr != nullptr) {
            f.weights[role].layout  = weight_layout::AOS;
            f.weights[role].on_card = true;
        } else {
            refused.note(b.weights[role], hooks.why != nullptr ? hooks.why(hooks.self) : nullptr);
        }
        return static_cast<const float *>(ptr);
    };
    const auto soa = [&](const int role) {
        const void * ptr = bind_dense_soa(b.weights[role], ctx.device, *hooks.owners, args.depends);
        if (ptr != nullptr) {
            f.weights[role].layout  = weight_layout::SOA;
            f.weights[role].on_card = true;
        } else {
            refused.note(b.weights[role], "no resident SOA copy on the card");
        }
        return ptr;
    };
    const auto operand = [&](const ggml_tensor * t) {
        float * ptr      = bind_tensor(hooks, t, refused);
        f.operands_ready = f.operands_ready && ptr != nullptr;
        return ptr;
    };

    if (b.st == stage::CONV_TO_GDN) {
        args.conv_input = operand(b.conv_input);
        args.cur        = operand(b.cur);
        args.silu       = operand(b.silu);
        args.q          = operand(b.q);
        args.k          = operand(b.k);
        args.gate       = operand(b.gate);
        args.beta       = operand(b.beta);
        if (f.operands_ready &&
            !conv_outputs_apart(b, args.conv_input, args.cur, args.silu, args.q, args.k, args.gate, args.beta)) {
            refused.note(b.silu, "the convolution's outputs overlap an operand");
            f.operands_ready = false;
        }
        args.conv_w     = aos(W_CONV);
        args.ba_w       = soa(W_BA);
        args.dt         = aos(W_DT);
        args.a          = aos(W_A);
    } else {
        args.gdn_out = operand(b.gdn_out);
        args.z       = operand(b.z);
        args.out     = operand(b.out);
        args.norm_w  = aos(W_NORM);
        args.out_w   = soa(W_OUT);
    }
}

}  // namespace

}  // namespace ggml_sycl::qwen4_gdn

int ggml_sycl_qwen4_decode_gdn_try(ggml_backend_sycl_context &         ctx,
                                   ggml_cgraph *                       cgraph,
                                   const ggml_sycl::qwen4_gdn::block & b,
                                   const ggml_sycl_qwen4_moe_hooks &   hooks) {
    using namespace ggml_sycl::qwen4_gdn;

    facts f = facts_of(cgraph, b);

    const int     device = ctx.device;
    sycl::queue * stream = ctx.stream();
    f.observers          = stream == nullptr || !stream->is_in_order();
    f.max_work_group     = ggml_sycl_info().max_work_group_sizes[device];

    launch_args args;
    args.queue = stream;
    args.st    = b.st;
    args.rows  = static_cast<int>(f.rows);
    if (b.st == stage::CONV_TO_GDN) {
        args.seq_tokens = static_cast<int>(b.gate->ne[1]);
        args.eps_q      = b.eps_q;
        args.eps_k      = b.eps_k;
        args.scale_q    = b.scale_q;
        args.scale_k    = b.scale_k;
    } else {
        args.z_stride = b.z->nb[2] / sizeof(float);
        args.eps      = b.eps;
    }

    std::vector<ggml_sycl::mem_handle> & owners = *hooks.owners;
    refusal                              refused;
    if (!f.observers && !f.ple_layer && f.rows >= 1 && f.rows <= MAX_ROWS) {
        bind_stage(ctx, b, hooks, f, args, refused);
    }

    const decline why = decide(f);
    if (why != decline::NONE) {
        warn_decline(why, refused);
        return 0;
    }

    const bool                  recording = ggml_sycl_graph_recording_this_thread();
    const size_t                bytes     = scratch_bytes(b.st, args.rows);
    const ggml_sycl::mem_handle scratch   = recording ? recorded_scratch_handle(ctx, stream, bytes) :
                                                        ggml_sycl::qwen4_moe::scratch_handle(ctx, stream, bytes);
    if (!scratch.valid()) {
        warn_decline(decline::SCRATCH);
        return 0;
    }
    args.scratch = scratch.resolve(device).ptr;
    owners.push_back(scratch);

    // A recorded launch cannot depend on an event from outside its graph: a pending weight upload is waited for here.
    if (recording) {
        for (sycl::event & e : args.depends) {
            e.wait_and_throw();
        }
        args.depends.clear();
    }

    const sycl::event done = launch(args);

    // While a graph records, the leases go to the recording's sink and the events are the graph's own.
    ggml_sycl::retain_handles_until_event_or_keep(owners, done);
    if (!recording) {
        if (b.st == stage::CONV_TO_GDN) {
            for (ggml_tensor * t : { b.silu, b.q, b.k, b.gate, b.beta }) {
                ggml_sycl_set_tensor_ready_event(t, device, done, stream);
            }
        } else {
            ggml_sycl_set_tensor_ready_event(b.out, device, done, stream);
        }
    }

    static std::atomic<uint32_t> first{ 0 };
    const uint32_t               bit = recording ? 2u : 1u;
    if ((first.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
        GGML_LOG_WARN("[QWEN4-GDN] fused recurrent layer stage runs in 2 launches (%d rows, %s)\n", args.rows,
                      recording ? "recorded" : "eager");
    }
    return b.consumed();
}

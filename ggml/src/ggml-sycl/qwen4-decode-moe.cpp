// SPDX-License-Identifier: MIT AND Apache-2.0
//
// The kernels and the launch of the fused Qwen4 MoE decode block; the plan is in qwen4-decode-moe.hpp.
//
// Running a whole MoE decode block in a few launches that read the router ids on the device follows Intel's
// vllm-xpu-kernels (Apache-2.0, PR 755, commit af275eb899); see licenses/LICENSE-vllm-xpu-kernels. Only that
// structure is taken. The kernels below are written against this backend's Q8_0 layout, sort and quantizer.
//
// Three launches on one in-order queue, none of which waits between work-groups:
//   router  one work-group per row: softmax, top 8 (the sort network of the ARGSORT kernel, so ties keep their order),
//           the normalized weights, the shared expert's sigmoid gate and the input quantized to Q8_1;
//   gate_up one work-group per (row, expert or shared, 32 outputs): gate and up rows, SiLU(gate) * up, quantized;
//   down    one sub-group per (row, output): nine down rows, weighted and summed.
#include "qwen4-decode-moe.hpp"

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

bool ggml_sycl_qwen4_decode_moe_enabled() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_SYCL_QWEN4_FUSED_DECODE");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return on;
}

namespace ggml_sycl::qwen4_moe {
namespace {

constexpr int SG        = WARP_SIZE;
constexpr int Q8_BLOCKS = N_EMBD / QK8_1;  // blocks of the quantized input
constexpr int V_BLOCKS  = N_FF / QK8_1;    // blocks of one quantized gate * up result
constexpr int PAIRS     = TOP_K + 1;       // the eight experts, then the shared one

// One row's scratch: router results, the input as Q8_1, then PAIRS gate * up results as Q8_1. A Q8_1 vector is its
// quants followed by one half2 (scale, sum) per block.
constexpr size_t OFF_IDS    = 0;
constexpr size_t OFF_WEIGHT = OFF_IDS + TOP_K * sizeof(int32_t);
constexpr size_t OFF_SIG    = OFF_WEIGHT + TOP_K * sizeof(float);
constexpr size_t OFF_X      = 128;
constexpr size_t OFF_PAIRS  = OFF_X + N_EMBD + Q8_BLOCKS * sizeof(sycl::half2);
constexpr size_t PAIR_BYTES = N_FF + V_BLOCKS * sizeof(sycl::half2);
constexpr size_t ROW_BYTES  = 7680;
static_assert(OFF_SIG + sizeof(float) <= OFF_X, "the router results must end before the quantized input");
static_assert(OFF_PAIRS + PAIRS * PAIR_BYTES <= ROW_BYTES, "a row's scratch must hold every pair result");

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

sycl::event launch_router(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const float * logits       = a.logits;
    const float * x            = a.x;
    const float * gate_inp_sh  = a.gate_inp_sh;
    char *        scratch      = static_cast<char *>(a.scratch);
    const float   weight_scale = a.weight_scale;
    const float   clamp_min    = a.clamp_min;
    const size_t  groups       = static_cast<size_t>(a.rows);

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_moe_decode_router");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.depends_on(a.depends);
            sycl::local_accessor<float, 1> prob_slm{ sycl::range<1>(N_EXPERTS), cgh };
            sycl::local_accessor<int, 1>   order_slm{ sycl::range<1>(N_EXPERTS), cgh };
            cgh.parallel_for(sycl::nd_range<1>(groups * N_EXPERTS, N_EXPERTS),  // one group per row
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                 const auto group = it.get_group();
                                 const int  row   = it.get_group(0);
                                 const int  lid   = it.get_local_id(0);
                                 char *     mine  = scratch + row * ROW_BYTES;

                                 float * prob  = prob_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                                 int *   order = order_slm.get_multi_ptr<sycl::access::decorated::no>().get();

                                 // Softmax, one column per item, as the SOFT_MAX kernel computes it.
                                 const float logit = logits[row * N_EXPERTS + lid];
                                 const float top   = sycl::reduce_over_group(group, logit, sycl::maximum<float>());
                                 const float e     = sycl::exp(logit - top);
                                 const float sum   = sycl::reduce_over_group(group, e, sycl::plus<float>());
                                 prob[lid]         = e * (1.0f / sum);

                                 // The DESC network of k_argsort_f32_i32 with 256 columns: the same comparisons in
                                 // the same order, so equal probabilities come out in the graph ARGSORT's order.
                                 order[lid] = lid;
                                 sycl::group_barrier(it.get_group());
                                 for (int k = 2; k <= N_EXPERTS; k *= 2) {
                                     for (int j = k / 2; j > 0; j /= 2) {
                                         const int other = lid ^ j;
                                         if (other > lid) {
                                             const float here  = prob[order[lid]];
                                             const float there = prob[order[other]];
                                             if ((lid & k) == 0 ? here < there : here > there) {
                                                 const int tmp = order[lid];
                                                 order[lid]    = order[other];
                                                 order[other]  = tmp;
                                             }
                                         }
                                         sycl::group_barrier(it.get_group());
                                     }
                                 }
                                 if (lid == 0) {
                                     int32_t * ids     = reinterpret_cast<int32_t *>(mine + OFF_IDS);
                                     float *   weights = reinterpret_cast<float *>(mine + OFF_WEIGHT);
                                     float     total   = 0.0f;
                                     for (int i = 0; i < TOP_K; i++) {
                                         ids[i] = order[i];
                                         total += prob[order[i]];
                                     }
                                     const float denom = sycl::max(total, clamp_min);
                                     for (int i = 0; i < TOP_K; i++) {
                                         weights[i] = (prob[order[i]] / denom) * weight_scale;
                                     }
                                 }

                                 // The shared expert's gate: sigmoid(gate_inp_shexp . x).
                                 float acc = 0.0f;
                                 for (int c = lid; c < N_EMBD; c += N_EXPERTS) {
                                     acc += gate_inp_sh[c] * x[row * N_EMBD + c];
                                 }
                                 const float s = sycl::reduce_over_group(group, acc, sycl::plus<float>());
                                 if (lid == 0) {
                                     *reinterpret_cast<float *>(mine + OFF_SIG) = ggml_sycl_unary::op_sigmoid(s);
                                 }

                                 // x as Q8_1, a block per sub-group.
                                 const auto sg = it.get_sub_group();
                                 for (int block = sg.get_group_linear_id(); block < Q8_BLOCKS;
                                      block += sg.get_group_linear_range()) {
                                     quantize_block(x[row * N_EMBD + block * QK8_1 + sg.get_local_linear_id()],
                                                    reinterpret_cast<int8_t *>(mine + OFF_X), N_EMBD, block, sg);
                                 }
                             });
        });
    });
}

sycl::event launch_gate_up(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const void * const * gate_table = a.gate_table;
    const void * const * up_table   = a.up_table;
    const void *         gate_sh    = a.gate_sh;
    const void *         up_sh      = a.up_sh;
    char *               scratch    = static_cast<char *>(a.scratch);

    constexpr int    out_blocks = V_BLOCKS;
    constexpr size_t local      = REQUIRED_WORK_GROUP;  // 16 sub-groups, two outputs each
    const size_t     groups     = static_cast<size_t>(a.rows) * PAIRS * out_blocks;

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_moe_decode_gate_up");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> value_slm{ sycl::range<1>(QK8_1), cgh };
            cgh.parallel_for(sycl::nd_range<1>(groups * local, local),  // one group per (row, pair, output block)
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                 const int group = it.get_group(0);
                                 const int block = group % out_blocks;
                                 const int pair  = (group / out_blocks) % PAIRS;
                                 const int row   = group / (out_blocks * PAIRS);
                                 char *    mine  = scratch + row * ROW_BYTES;

                                 const void * gate = gate_sh;
                                 const void * up   = up_sh;
                                 if (pair < TOP_K) {
                                     const int id = reinterpret_cast<const int32_t *>(mine + OFF_IDS)[pair];
                                     gate         = gate_table[id];
                                     up           = up_table[id];
                                 }
                                 const int8_t * x_q = reinterpret_cast<const int8_t *>(mine + OFF_X);

                                 const auto sg       = it.get_sub_group();
                                 const int  lane     = sg.get_local_linear_id();
                                 float *    value    = value_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                                 const int  sg_id    = sg.get_group_linear_id();
                                 const int  sg_count = sg.get_group_linear_range();
                                 for (int j = sg_id; j < QK8_1; j += sg_count) {
                                     const int   out = block * QK8_1 + j;
                                     const float g   = sycl::reduce_over_group(
                                         sg, dot_q8_row(gate, N_FF, N_EMBD, out, x_q, lane), sycl::plus<float>());
                                     const float u = sycl::reduce_over_group(
                                         sg, dot_q8_row(up, N_FF, N_EMBD, out, x_q, lane), sycl::plus<float>());
                                     if (lane == 0) {
                                         value[j] = ggml_sycl_unary::op_silu(g) * u;
                                     }
                                 }
                                 sycl::group_barrier(it.get_group());
                                 if (sg_id == 0) {
                                     int8_t * v = reinterpret_cast<int8_t *>(mine + OFF_PAIRS + pair * PAIR_BYTES);
                                     quantize_block(value[lane], v, N_FF, block, sg);
                                 }
                             });
        });
    });
}

sycl::event launch_down(const launch_args & a) {
    sycl::queue & q = *a.queue;

    const void * const * down_table = a.down_table;
    const void *         down_sh    = a.down_sh;
    float *              out        = a.out;
    const char *         scratch    = static_cast<const char *>(a.scratch);

    constexpr size_t local  = 16 * SG;
    const size_t     groups = static_cast<size_t>(a.rows) * N_EMBD / 16;

    const ggml_sycl_profile_label label = launch_label(q, "sycl.qwen4_moe_decode_down");
    return ggml_sycl_profile_submit(q, label, [&](sycl::queue & pq) {
        return pq.submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(groups * local, local),  // one sub-group per (row, output)
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const auto sg    = it.get_sub_group();
                    const int  lane  = sg.get_local_linear_id();
                    const int  index = it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id();
                    const int  row   = index / N_EMBD;
                    const int  o     = index % N_EMBD;

                    const char *    mine    = scratch + row * ROW_BYTES;
                    const int32_t * ids     = reinterpret_cast<const int32_t *>(mine + OFF_IDS);
                    const float *   weights = reinterpret_cast<const float *>(mine + OFF_WEIGHT);
                    const float     sig     = *reinterpret_cast<const float *>(mine + OFF_SIG);

                    float partial = 0.0f;
                    for (int pair = 0; pair < PAIRS; pair++) {
                        const bool     shared = pair == TOP_K;
                        const void *   down   = shared ? down_sh : down_table[ids[pair]];
                        const float    weight = shared ? sig : weights[pair];
                        const int8_t * v      = reinterpret_cast<const int8_t *>(mine + OFF_PAIRS + pair * PAIR_BYTES);
                        partial += weight * dot_q8_row(down, N_EMBD, N_FF, o, v, lane);
                    }
                    const float sum = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
                    if (lane == 0) {
                        out[row * N_EMBD + o] = sum;
                    }
                });
        });
    });
}

void warn_decline(const decline why) {
    static std::atomic<uint32_t> seen{ 0 };
    const uint32_t               bit = 1u << static_cast<int>(why);
    if ((seen.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
        GGML_LOG_WARN("[QWEN4-MOE] fused decode declined: %s (each reason is reported once)\n", decline_name(why));
    }
}

}  // namespace

size_t scratch_bytes(const int rows) {
    return static_cast<size_t>(rows) * ROW_BYTES;
}

const int32_t * scratch_ids(const void * scratch, const int row) {
    return reinterpret_cast<const int32_t *>(static_cast<const char *>(scratch) + row * ROW_BYTES + OFF_IDS);
}

sycl::event launch(const launch_args & args) {
    launch_args a = args;
    // The queue is in order, so each launch sees the one before it; only the first needs the caller's events.
    launch_router(a);
    a.depends.clear();
    try {
        launch_gate_up(a);
        return launch_down(a);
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

// The slice of the context's SCRATCH zone the three launches share, reused while it is large enough and on this queue.
// The slot is the one the resident decode MUL_MAT_ID uses: on one in-order queue its kernels and these cannot overlap.
ggml_sycl::mem_handle scratch_handle(ggml_backend_sycl_context & ctx, sycl::queue * stream, const size_t bytes) {
    if (ctx.resident_decode_q8_scratch.valid() && ctx.resident_decode_q8_scratch_device == ctx.device &&
        ctx.resident_decode_q8_scratch_queue == stream && ctx.resident_decode_q8_scratch_bytes >= bytes) {
        return ctx.resident_decode_q8_scratch;
    }
    ggml_sycl::alloc_request req{};
    req.queue                                     = stream;
    req.device                                    = ctx.device;
    req.size                                      = bytes;
    req.intent.role                               = ggml_sycl::alloc_role::COMPUTE;
    req.intent.category                           = ggml_sycl::runtime_category::COMPUTE;
    req.intent.cohort_id                          = "qwen4_moe_decode";
    req.intent.constraints.must_device            = true;
    req.intent.constraints.prefer_vram_zone       = ggml_sycl::vram_zone_id::SCRATCH;
    req.intent.constraints.forbid_vram_zone_spill = true;
    req.intent.constraints.cascade_step           = true;
    ggml_sycl::allocation_result allocation       = ggml_sycl::unified_allocate_owner(req);
    if (!allocation) {
        return {};
    }
    ggml_sycl::mem_handle handle =
        ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
    const ggml_sycl::resolved_ptr ptr = handle.resolve(ctx.device);
    if (!ptr || !ptr.on_device) {
        return {};
    }
    ctx.resident_decode_q8_scratch        = handle;
    ctx.resident_decode_q8_scratch_bytes  = bytes;
    ctx.resident_decode_q8_scratch_device = ctx.device;
    ctx.resident_decode_q8_scratch_queue  = stream;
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

// Resolves the weights the launches read into `args` and states what it found in `f`. A weight that does not
// resolve stays off the card in `f`.
void bind_weights(ggml_backend_sycl_context &       ctx,
                  const block &                     b,
                  const ggml_sycl_qwen4_moe_hooks & hooks,
                  facts &                           f,
                  launch_args &                     args) {
    const auto as_layout = [](const ggml_layout_mode layout) {
        return layout == GGML_LAYOUT_SOA ? weight_layout::SOA :
               layout == GGML_LAYOUT_AOS ? weight_layout::AOS :
                                           weight_layout::OTHER;
    };
    const auto dense = [&](const int role, const void *& ptr) {
        ptr = bind_dense_soa(b.weights[role], ctx.device, *hooks.owners, args.depends);
        if (ptr != nullptr) {
            f.weights[role].layout  = weight_layout::SOA;
            f.weights[role].on_card = true;
        }
    };
    const auto expert = [&](const int role, const void * const *& table) {
        ggml_layout_mode layout = GGML_LAYOUT_AOS;
        // Keyed by the top-K, not the rows, as the MUL_MAT_ID direct route keys it: the table is the same for any row
        // count, and a key that follows the rows decides again for every expert when the count changes.
        table                   = hooks.expert_table(ctx, b.weights[role], TOP_K, &layout);
        if (table != nullptr) {
            f.weights[role].layout          = as_layout(layout);
            f.weights[role].on_card         = true;
            f.weights[role].experts_on_card = N_EXPERTS;
        }
    };

    args.gate_inp_sh = static_cast<const float *>(hooks.weight_aos(hooks.self, b.weights[W_GATE_INP_SH]));
    if (args.gate_inp_sh != nullptr) {
        f.weights[W_GATE_INP_SH].layout  = weight_layout::AOS;
        f.weights[W_GATE_INP_SH].on_card = true;
    }
    dense(W_GATE_SH, args.gate_sh);
    dense(W_UP_SH, args.up_sh);
    dense(W_DOWN_SH, args.down_sh);
    expert(W_GATE_EXPS, args.gate_table);
    expert(W_UP_EXPS, args.up_table);
    expert(W_DOWN_EXPS, args.down_table);
}

}  // namespace

}  // namespace ggml_sycl::qwen4_moe

bool ggml_sycl_qwen4_decode_moe_resident(ggml_backend_sycl_context &         ctx,
                                         const ggml_cgraph *                 cgraph,
                                         const ggml_sycl::qwen4_moe::block & b,
                                         const ggml_sycl_qwen4_moe_hooks &   hooks) {
    using namespace ggml_sycl::qwen4_moe;

    facts f = facts_of(cgraph, b);
    if (f.rows < 1 || f.rows > MAX_ROWS) {
        return false;
    }
    launch_args args;
    bind_weights(ctx, b, hooks, f, args);
    return decide_weights(f) == decline::NONE;
}

int ggml_sycl_qwen4_decode_moe_try(ggml_backend_sycl_context &       ctx,
                                   ggml_cgraph *                     cgraph,
                                   const int                         i,
                                   const int                         end,
                                   const ggml_sycl_qwen4_moe_hooks & hooks) {
    using namespace ggml_sycl::qwen4_moe;

    block b;
    if (!ggml_sycl_qwen4_decode_moe_enabled() || !walk(cgraph, i, b) || b.first != i || i + b.consumed() > end) {
        return 0;
    }
    facts f = facts_of(cgraph, b);

    const int     device = ctx.device;
    sycl::queue * stream = ctx.stream();
    f.observers          = stream == nullptr || !stream->is_in_order();
    f.max_work_group     = ggml_sycl_info().max_work_group_sizes[device];

    launch_args args;
    args.queue        = stream;
    args.rows         = static_cast<int>(f.rows);
    args.weight_scale = b.weight_scale;
    args.clamp_min    = b.clamp_min;

    std::vector<ggml_sycl::mem_handle> & owners = *hooks.owners;
    if (!f.observers && f.rows >= 1 && f.rows <= MAX_ROWS) {
        args.x           = hooks.compute(hooks.self, b.x);
        args.logits      = hooks.compute(hooks.self, b.logits);
        args.out         = hooks.compute(hooks.self, b.out);
        f.operands_ready = args.x != nullptr && args.logits != nullptr && args.out != nullptr;

        bind_weights(ctx, b, hooks, f, args);
    }

    const decline why = decide(f);
    if (why != decline::NONE) {
        warn_decline(why);
        return 0;
    }

    const ggml_sycl::mem_handle scratch = scratch_handle(ctx, stream, scratch_bytes(args.rows));
    if (!scratch.valid()) {
        warn_decline(decline::SCRATCH);
        return 0;
    }
    args.scratch = scratch.resolve(device).ptr;
    owners.push_back(scratch);

    // The expert tables' handles stay leased until the launches that read them are done.
    moe_ptr_table_bundle_hold hold_gate(b.weights[W_GATE_EXPS], ctx.device, *ctx.stream());
    moe_ptr_table_bundle_hold hold_up(b.weights[W_UP_EXPS], ctx.device, *ctx.stream());
    moe_ptr_table_bundle_hold hold_down(b.weights[W_DOWN_EXPS], ctx.device, *ctx.stream());

    const sycl::event done = launch(args);

    hold_gate.hold_until(done);
    hold_up.hold_until(done);
    hold_down.hold_until(done);
    ggml_sycl::retain_handles_until_event_or_keep(owners, done);
    ggml_sycl_set_tensor_ready_event(b.out, device, done, stream);
    // The MUL_MAT_ID direct route turns graph recording off for the run; this launch stands in for that route.
    ctx.moe_graphs_disabled_once = true;

    static std::atomic<bool> first{ false };
    if (!first.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[QWEN4-MOE] fused decode block runs in 3 launches (%d rows)\n", args.rows);
    }
    return b.consumed();
}

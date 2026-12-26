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

#ifndef GGML_SYCL_MMVQ_HPP
#define GGML_SYCL_MMVQ_HPP

#if defined(GGML_SYCL_MMVQ_VALIDATION_STANDALONE)
#    include <cstdint>
#else
#    include "common.hpp"
#    include "moe-fused-transaction.hpp"
#endif

inline bool mmvq_q1_nvfp4_aos_id_batch_shape_valid(int total_batches, int n_ids, int n_tokens) {
    if (total_batches <= 0 || n_ids <= 0 || n_tokens <= 0) {
        return false;
    }
    const int64_t expected_batches = static_cast<int64_t>(n_ids) * static_cast<int64_t>(n_tokens);
    return static_cast<int64_t>(total_batches) == expected_batches;
}

#if !defined(GGML_SYCL_MMVQ_VALIDATION_STANDALONE)

// Optional companion in the same Q8_1 scratch slot, one record per K256.
// Each plane is contiguous for the 16 lanes consuming a block. Indices 0..3
// hold the packed activation words, 4..5 the half scale and signed lane sum.
struct ggml_sycl_q4_rhs {
    uint32_t plane[6][16];
};

#    ifdef GGML_SYCL_GRAPH
struct ggml_sycl_q4_projection {
    const block_q4_K * weight;
    float *            dst;
    int                rows;
};

bool ggml_sycl_q4_g31(const sycl::queue & queue);

void ggml_sycl_mmvq_q4_projections(sycl::queue &                   queue,
                                   const block_q8_1 *              activation,
                                   int                             blocks,
                                   const ggml_sycl_q4_projection * projections,
                                   int                             count,
                                   const ggml_sycl_q4_rhs *        rhs = nullptr);
#    endif

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context & ctx,
                                const ggml_tensor *         src0,
                                const ggml_tensor *         src1,
                                ggml_tensor *               dst,
                                const char *                src0_dd_i,
                                const float *               src1_ddf_i,
                                const char *                src1_ddq_i,
                                float *                     dst_dd_i,
                                const int64_t               row_low,
                                const int64_t               row_high,
                                const int64_t               src1_ncols,
                                const int64_t               src1_padded_row_size,
                                const dpct::queue_ptr &     stream);

struct ggml_sycl_mmvq_fused_add {
    const float * data = nullptr;
    int64_t       ne0  = 0;
    int64_t       nb0  = sizeof(float);

    bool active() const { return data != nullptr && ne0 > 0 && nb0 > 0; }
};

void ggml_sycl_mmvq_set_fused_add(const ggml_sycl_mmvq_fused_add & add);
void ggml_sycl_mmvq_clear_fused_add();

// Builds a layout-qualified transient expert-pointer payload using the tensor's
// authoritative logical per-expert extent. Missing layout byte authority fails closed.
bool ggml_sycl_build_moe_layout_ptr_payload(const ggml_tensor *             tensor,
                                             const ggml_tensor_extra_gpu *   extra,
                                             int                             device,
                                             size_t                          count,
                                             std::vector<void *> &           payload,
                                             ggml_layout_mode                required_layout,
                                             bool                            require_all,
                                             bool                            require_device);

// MoE-aware MUL_MAT_ID dispatch: GPU-side expert routing without host sync
// This is compatible with SYCL command graph recording
// Returns true if the operation was handled, false to fall back to host-side routing
bool ggml_sycl_mul_mat_id_vec_q(ggml_backend_sycl_context & ctx,
                                const ggml_tensor *         src0,
                                const ggml_tensor *         src1,
                                const ggml_tensor *         ids,
                                ggml_tensor *               dst,
                                const layout_mode *         forced_layout        = nullptr,
                                const void * const *        retained_expert_ptrs = nullptr,
                                const sycl::event *         retained_table_event = nullptr);

#ifdef GGML_SYCL_GRAPH
// Pre-allocate Q8_1 buffers for MoE graph recording
// Must be called before graph recording starts (during decode phase)
void ggml_sycl_moe_pre_allocate_buffers(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph);
#endif

// Batched MMVQ dispatch for MoE hybrid GPU path.
// Replaces per-expert ggml_sycl_mul_mat() loop with a single kernel submission.
// expert_ptrs_device: device pointer table (expert_id -> device weight ptr)
// n_experts: total number of experts in the model
// gpu_expert_ids: host array of expert IDs that have cached device pointers
// gpu_iid1s: host array of token indices (parallel to gpu_expert_ids)
// gpu_ids: host array of expert slot indices (parallel to gpu_expert_ids)
// n_gpu_entries: number of GPU-dispatched entries
// Returns true if handled, false to fall back to per-expert loop.
// reject_reason, reject_bytes: on a false return, the cause (a string literal) and, for a scratch allocation that
// failed, the bytes it requested (0 for any other cause). Both are cleared on entry.
bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &      ctx,
                               const ggml_tensor *              src0,
                               const ggml_tensor *              src1,
                               ggml_tensor *                    dst,
                               const void * const *             expert_ptrs_device,
                               const int32_t *                  gpu_expert_ids,
                               const int64_t *                  gpu_iid1s,
                               const int64_t *                  gpu_ids,
                               int                              n_gpu_entries,
                               int                              n_experts,
                               int64_t                          n_ids,
                               layout_mode                      layout               = GGML_LAYOUT_AOS,
                               const int32_t *                  direct_ids_device    = nullptr,
                               int64_t                          direct_ids_nb0       = 0,
                               int64_t                          direct_ids_nb1       = 0,
                               const int32_t *                  ids_host             = nullptr,
                               int64_t                          ids_host_count       = 0,
                               sycl::event *                    completion_event     = nullptr,
                               bool *                           completion_event_set = nullptr,
                               const std::vector<sycl::event> * deps                 = nullptr,
                               const char **                    reject_reason        = nullptr,
                               size_t *                         reject_bytes         = nullptr);

bool mmvq_moe_batched_dispatch_pair_mxfp4_soa(ggml_backend_sycl_context & ctx,
                                              const ggml_tensor *         src0_a,
                                              const ggml_tensor *         src0_b,
                                              const ggml_tensor *         src1,
                                              ggml_tensor *               dst_a,
                                              ggml_tensor *               dst_b,
                                              const void * const *        expert_ptrs_a_device,
                                              const void * const *        expert_ptrs_b_device,
                                              const int32_t *             ids_device,
                                              int                         n_gpu_entries,
                                              int64_t                     n_ids,
                                              int64_t                     ids_nb0,
                                              int64_t                     ids_nb1);

// One-shot admission receipt for retained prompt gate/up -> GLU -> cached-Q8 down.
// A successful receipt owns the exact cache allocation used first for activation
// Q8 and then for the GLU Q8 artifact. All validation and allocation happens
// before SubmitRecorder::mark_write_started(); consumers must not grow it.
struct mxfp4_moe_prompt_q8_preflight {
    ggml_sycl::mem_handle q8_owner;
    size_t                activation_q8_bytes = 0;
    size_t                glu_q8_bytes        = 0;
    size_t                reserved_bytes      = 0;
    int                   device              = -1;
    int                   layer               = -1;
    int64_t               activation_ne0      = 0;
    int64_t               activation_rows     = 0;
    int64_t               glu_ne0             = 0;
    int64_t               glu_rows            = 0;

    bool valid() const { return q8_owner.valid() && reserved_bytes != 0; }
};

bool mmvq_moe_prompt_q8_preflight(ggml_backend_sycl_context &     ctx,
                                  const ggml_tensor *             gate_weight,
                                  const ggml_tensor *             up_weight,
                                  const ggml_tensor *             src1,
                                  const ggml_tensor *             glu_dst,
                                  const ggml_tensor *             down_weight,
                                  const ggml_tensor *             down_dst,
                                  int64_t                         n_ids,
                                  int64_t                         selected_entries,
                                  int64_t                         ids_nb0,
                                  int64_t                         ids_nb1,
                                  ggml_layout_mode                gate_layout,
                                  ggml_layout_mode                down_layout,
                                  const ggml_sycl::mem_handle *   glu_dst_handle,
                                  mxfp4_moe_prompt_q8_preflight * out);

// The MXFP4 MoE decode GLU-Q8 reuse store (g_mxfp4_moe_tg_reuse in mmvq.cpp) is graph-local: its validity check keys
// on device, layer, role, shape and pointer identity, and a layer's glu_dst tensor sits at the same device address
// every decode token, so a store left from an earlier graph would read as valid. new_graph clears it at a graph's
// start, from the per-graph invalidation point in ggml_backend_sycl_graph_compute_impl beside its siblings
// (ggml_sycl_moe_precomputed_skip_new_graph). end_graph is its partner.
void ggml_sycl_mxfp4_moe_tg_reuse_new_graph();

// Clears the same graph-local state when a graph compute call ends, from ggml_backend_sycl_graph_compute_unchecked,
// where every route starts, the segmented paths that bypass compute_impl included. Its copy of the GLU output's
// mem_handle holds an arena chunk lease, which must not outlive the graph into the model's release.
void ggml_sycl_mxfp4_moe_tg_reuse_end_graph();

bool mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(ggml_backend_sycl_context &   ctx,
                                                  const ggml_tensor *           gate_weight,
                                                  const ggml_tensor *           up_weight,
                                                  const ggml_tensor *           src1,
                                                  ggml_tensor *                 glu_dst,
                                                  const void * const *          gate_ptrs_device,
                                                  const void * const *          up_ptrs_device,
                                                  const int32_t *               ids_device,
                                                  const float *                 gate_bias_device,
                                                  const float *                 up_bias_device,
                                                  int64_t                       gate_bias_nb1,
                                                  int64_t                       up_bias_nb1,
                                                  int                           n_gpu_entries,
                                                  int64_t                       n_ids,
                                                  int64_t                       ids_nb0,
                                                  int64_t                       ids_nb1,
                                                  int                           glu_op,
                                                  float                         alpha,
                                                  float                         limit,
                                                  ggml_layout_mode              weight_layout,
                                                  const ggml_sycl::mem_handle * glu_dst_handle_override      = nullptr,
                                                  bool                          direct_xmx_eligible          = false,
                                                  bool                          xmx_tiled_grouped_eligible   = false,
                                                  ggml_tensor *                 gate_tmp                     = nullptr,
                                                  ggml_tensor *                 up_tmp                       = nullptr,
                                                  const int32_t *               ids_host                     = nullptr,
                                                  int64_t                       ids_host_count               = 0,
                                                  sycl::event *                 completion_event             = nullptr,
                                                  bool *                        completion_event_set         = nullptr,
                                                  ggml_sycl::moe_fused::SubmitRecorder * write_recorder      = nullptr,
                                                  const std::vector<sycl::event> *       deps                = nullptr,
                                                  const mxfp4_moe_prompt_q8_preflight *  prompt_q8_preflight = nullptr,
                                                  bool                                   rows_decode         = false);

// Fast all-local decode down projection that consumes the Q8_1 GLU artifact
// published by mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa().  When ids_device
// is null, down_ptrs_device is a selected pointer table in batch order. Ownership
// of weight/output/control memory stays with mem_handles; pointers here are
// transient launch ABI values resolved by the caller from those handles.  The
// XMX_TILED variant is opt-in at the layout planner level and uses the same
// handle-owned expert pointer table; this function only consumes transient ABI
// pointers and never owns allocation state.
bool mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(ggml_backend_sycl_context &      ctx,
                                                         const ggml_tensor *              down_weight,
                                                         const ggml_tensor *              glu_src,
                                                         ggml_tensor *                    down_dst,
                                                         const void * const *             down_ptrs_device,
                                                         const int32_t *                  ids_device,
                                                         int                              n_gpu_entries,
                                                         int64_t                          n_ids,
                                                         int64_t                          ids_nb0,
                                                         int64_t                          ids_nb1,
                                                         ggml_layout_mode                 down_layout,
                                                         const ggml_sycl::mem_handle *    glu_src_handle_override,
                                                         const ggml_sycl::mem_handle *    down_dst_handle_override,
                                                         const int32_t *                  ids_host         = nullptr,
                                                         int64_t                          ids_host_count   = 0,
                                                         const std::vector<sycl::event> * deps             = nullptr,
                                                         sycl::event *                    completion_event = nullptr,
                                                         bool * completion_event_set                       = nullptr,
                                                         bool   rows_decode                                = false);

struct mxfp4_moe_direct_final_metadata {
    const int32_t * expert_ids_device          = nullptr;
    int64_t         expert_ids_nb0             = 0;
    int64_t         expert_ids_nb1             = 0;
    const int32_t * expert_ids_host            = nullptr;
    int64_t         entries                    = 0;
    int64_t         expected_entries           = 0;
    bool            token_major_deterministic  = false;
    bool            route_weights_device_valid = false;
};

namespace ggml_sycl {

class moe_gateup_prepack_scratch_descriptor;

enum class mxfp4_moe_gateup_prepack_status : uint8_t {
    OK = 0,
    ENV_DISABLED,
    INVALID_ARGUMENT,
    INVALID_DESCRIPTOR,
    INVALID_SHAPE,
    INVALID_SELECTION,
    SCRATCH_TOO_SMALL,
    LAYOUT_OVERFLOW,
};

enum class mxfp4_moe_gateup_prepack_source_kind : uint8_t {
    BASE_ARRAY           = 0,
    EXPERT_POINTER_TABLE = 1,
};

const char * mxfp4_moe_gateup_prepack_status_name(mxfp4_moe_gateup_prepack_status status);
bool         mxfp4_moe_gateup_prepack_enabled_from_env(const char * env);
const char * mxfp4_moe_gateup_prepack_route_label();

struct mxfp4_moe_gateup_prepack_runtime_policy_input {
    const char * env                            = nullptr;
    int64_t      ne12                           = 0;
    int          layer                          = -1;
    int64_t      selected_entries               = 0;
    int64_t      selected_batches               = 0;
    bool         metadata_complete              = false;
    bool         metadata_deterministic         = false;
    bool         gate_handle_valid              = false;
    bool         gate_handle_device             = false;
    bool         up_handle_valid                = false;
    bool         up_handle_device               = false;
    bool         source_handle_valid            = false;
    bool         source_handle_device           = false;
    bool         route_metadata_handle_valid    = false;
    bool         route_metadata_handle_device   = false;
    bool         scratch_handle_valid           = false;
    bool         scratch_handle_device          = false;
    size_t       scratch_required_bytes         = 0;
    size_t       scratch_capacity_bytes         = 0;
    bool         graph_recording                = false;
    bool         direct_down_sum_compatible     = false;
    bool         runtime_pointer_table_source   = false;
    bool         pointer_table_source_available = false;
    bool         prepack_supported              = false;
    bool         compute_supported              = false;
};

struct mxfp4_moe_gateup_prepack_runtime_policy_result {
    bool         accepted       = false;
    const char * reason         = "env";
    const char * selected_route = "fallback";
};

mxfp4_moe_gateup_prepack_runtime_policy_result mxfp4_moe_gateup_prepack_runtime_policy(
    const mxfp4_moe_gateup_prepack_runtime_policy_input & in);

struct mxfp4_moe_gateup_prepack_layout {
    int64_t selected_count           = 0;
    int64_t nrows_per_expert         = 0;
    int64_t ncols                    = 0;
    int64_t k_tiles                  = 0;
    int64_t tile_groups_n            = 0;
    size_t  group_bytes              = 0;
    size_t  single_expert_role_bytes = 0;
    size_t  entry_bytes              = 0;
    size_t  total_bytes              = 0;
};

struct mxfp4_moe_gateup_prepack_key {
    int      layer                    = -1;
    int      submit_device            = -1;
    uint64_t route_metadata_signature = 0;
    size_t   gate_identity_hash       = 0;
    size_t   up_identity_hash         = 0;
    size_t   scratch_identity_hash    = 0;
    int64_t  n_experts                = 0;
    int64_t  nrows_per_expert         = 0;
    int64_t  ncols                    = 0;
    int64_t  selected_count           = 0;
    uint64_t selected_experts_hash    = 0;

    size_t stable_hash() const;
};

struct mxfp4_moe_gateup_prepack_request {
    const moe_gateup_prepack_scratch_descriptor * descriptor  = nullptr;
    mxfp4_moe_gateup_prepack_source_kind          source_kind = mxfp4_moe_gateup_prepack_source_kind::BASE_ARRAY;
    const uint8_t *                               gate_base   = nullptr;
    const uint8_t *                               up_base     = nullptr;
    const uint8_t * const *                       gate_ptrs   = nullptr;
    const uint8_t * const *                       up_ptrs     = nullptr;
    bool                                          expert_ptrs_on_device        = false;
    uint8_t *                                     scratch                      = nullptr;
    size_t                                        scratch_bytes                = 0;
    const int32_t *                               selected_experts             = nullptr;
    const int32_t *                               selected_experts_host        = nullptr;
    uint64_t                                      selected_experts_hash        = 0;
    int64_t                                       selected_count               = 0;
    int64_t                                       n_experts                    = 0;
    int64_t                                       nrows_per_expert             = 0;
    int64_t                                       ncols                        = 0;
    int                                           layer                        = -1;
    int                                           submit_device                = -1;
    uint64_t                                      route_metadata_signature     = 0;
    size_t                                        gate_identity_hash           = 0;
    size_t                                        up_identity_hash             = 0;
    size_t                                        gate_ptr_table_identity_hash = 0;
    size_t                                        up_ptr_table_identity_hash   = 0;
    size_t                                        scratch_identity_hash        = 0;
    bool                                          env_enabled                  = false;
};

struct mxfp4_moe_gateup_prepack_result {
    mxfp4_moe_gateup_prepack_status status = mxfp4_moe_gateup_prepack_status::INVALID_ARGUMENT;
    mxfp4_moe_gateup_prepack_layout layout;
    mxfp4_moe_gateup_prepack_key    key;
    sycl::event                     event;
    bool                            event_set = false;

    bool ok() const { return status == mxfp4_moe_gateup_prepack_status::OK; }
};

mxfp4_moe_gateup_prepack_status mxfp4_moe_gateup_prepack_layout_for_shape(int64_t selected_count,
                                                                          int64_t nrows_per_expert,
                                                                          int64_t ncols,
                                                                          mxfp4_moe_gateup_prepack_layout * layout);

mxfp4_moe_gateup_prepack_result mxfp4_moe_gateup_prepack_selected_rows_reference(
    const mxfp4_moe_gateup_prepack_request & request);

mxfp4_moe_gateup_prepack_result mxfp4_moe_gateup_prepack_selected_rows_submit(
    sycl::queue &                            queue,
    const mxfp4_moe_gateup_prepack_request & request,
    const std::vector<sycl::event> *         deps = nullptr);

}  // namespace ggml_sycl

// Prototype fused down projection + router weighted reduce.  Consumes the cached
// Q8 GLU artifact and writes the final MoE output directly, avoiding the
// normal down_dst + ADD_ID/MUL/ADD reduction chain.  SOA can write final
// directly; XMX_TILED uses down_tmp as a weighted projection scratch followed by
// a small top-k reduce.
int          ggml_sycl_moe_down_sum_q8_soa_tg_rows_per_group_from_env(const char * env);
int          ggml_sycl_moe_down_sum_q8_soa_tg_active_rows_per_group_from_env(const char * env,
                                                                             bool         is_down_role,
                                                                             int64_t      n_tokens);
const char * ggml_sycl_moe_down_sum_q8_soa_tg_variant_label(int rows_per_group);
int          ggml_sycl_moe_down_cached_q8_soa_tg_variant_from_env(const char * env);
int          ggml_sycl_moe_down_cached_q8_soa_tg_active_variant_from_env(const char * env,
                                                                         bool         is_down_role,
                                                                         bool         is_soa_layout,
                                                                         int64_t      n_tokens);
const char * ggml_sycl_moe_down_cached_q8_soa_tg_variant_label(int variant);
bool         ggml_sycl_moe_down_cached_q8_soa_tg_variant_vector_qs_load(int variant);
bool         ggml_sycl_moe_down_cached_q8_soa_tg_variant_cache_y_local(int variant);

bool mmvq_moe_batched_dispatch_down_sum_from_cached_q8_mxfp4(
    ggml_backend_sycl_context &             ctx,
    const ggml_tensor *                     down_weight,
    const ggml_tensor *                     glu_src,
    ggml_tensor *                           final_dst,
    ggml_tensor *                           down_tmp,
    const void * const *                    down_ptrs_device,
    const int32_t *                         ids_device,
    const ggml_tensor *                     moe_weights,
    const ggml_tensor *                     down_bias,
    int                                     n_gpu_entries,
    int64_t                                 n_ids,
    int64_t                                 ids_nb0,
    int64_t                                 ids_nb1,
    ggml_layout_mode                        down_layout,
    const ggml_sycl::mem_handle *           glu_src_handle_override,
    const ggml_sycl::mem_handle *           final_dst_handle_override,
    const ggml_sycl::mem_handle *           down_tmp_handle_override = nullptr,
    const int32_t *                         ids_host                 = nullptr,
    int64_t                                 ids_host_count           = 0,
    const mxfp4_moe_direct_final_metadata * direct_final_metadata    = nullptr,
    const std::vector<sycl::event> *        deps                     = nullptr,
    sycl::event *                           completion_event         = nullptr,
    bool *                                  completion_event_set     = nullptr);

bool ggml_sycl_moe_down_sum_cached_q8_capacity_ok(const ggml_tensor *           down_weight,
                                                  const ggml_sycl::mem_handle & glu_handle,
                                                  int                           device,
                                                  int64_t                       ncols_y,
                                                  int64_t                       total_batches);

bool ggml_sycl_moe_down_sum_xmx_direct_final_mxfp4(const ggml_tensor *              src0,
                                                   const ggml_tensor *              src1,
                                                   ggml_tensor *                    dst,
                                                   const void * const *             expert_ptrs,
                                                   const void *                     q8_rows,
                                                   float *                          dst_data,
                                                   const int32_t *                  token_ids,
                                                   const int32_t *                  expert_ids,
                                                   const int32_t *                  expert_ids_host,
                                                   const float *                    weights,
                                                   const float *                    bias,
                                                   int64_t                          entries,
                                                   int64_t                          n_ids,
                                                   int64_t                          n_tokens,
                                                   int64_t                          ids_nb0,
                                                   int64_t                          ids_nb1,
                                                   int64_t                          q8_nb11,
                                                   int64_t                          q8_nb12,
                                                   int64_t                          weights_nb1,
                                                   int64_t                          weights_nb2,
                                                   int64_t                          bias_nb1,
                                                   int64_t                          dst_token_stride,
                                                   ggml_layout_mode                 down_layout,
                                                   const std::vector<sycl::event> * deps,
                                                   sycl::event *                    completion_event,
                                                   sycl::queue &                    queue,
                                                   int                              device);

struct mmvq_moe_dispatch_timing {
    double activation_quant_us = 0.0;
    double batch_id_us         = 0.0;
    double kernel_submit_us    = 0.0;
    int    calls               = 0;
    int    entries             = 0;
};

void                     mmvq_moe_dispatch_timing_reset();
mmvq_moe_dispatch_timing mmvq_moe_dispatch_timing_consume();

// Convert reordered tensor to coalesced layout for better memory bandwidth
// Call this AFTER reorder_qw and BEFORE graph recording (at model load time)
// Returns true if conversion was performed, false if not enabled or wrong type
bool ggml_sycl_convert_to_coalesced_q4_0(const ggml_tensor * tensor, dpct::queue_ptr stream);
bool ggml_sycl_convert_to_coalesced_q8_0(const ggml_tensor * tensor, dpct::queue_ptr stream);
bool ggml_sycl_convert_to_coalesced_q6_k(const ggml_tensor * tensor, dpct::queue_ptr stream);
bool ggml_sycl_convert_to_coalesced_mxfp4(const ggml_tensor * tensor, dpct::queue_ptr stream);

// =============================================================================
// Direct MMVQ kernel submission for persistent TG micro-graph
// =============================================================================
// These wrappers submit standalone MMVQ kernels to a queue without requiring
// ggml_tensor metadata.  They are used by the micro-graph persistent TG path
// to replace the generic dp4a compute_matmul_tile with the optimized MMVQ
// kernels that use pre-quantized Q8_1 activations.
//
// Weights must be in SOA (Structure-of-Arrays) layout.
// Activations (vy) must be in SOA Q8_1 format (quants at [0,K), ds at [K,...)).
// Use quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa> to produce vy.

// Q4_0 SOA MMVQ: weights in SOA layout, activations in SOA Q8_1
sycl::event mmvq_submit_q4_0_soa(sycl::queue &                    q,
                                 const void *                     weights_soa,
                                 const void *                     y_q8_soa,
                                 float *                          dst,
                                 int                              ncols,
                                 int                              nrows,
                                 int                              total_nrows,
                                 int                              row_low,
                                 const std::vector<sycl::event> * deps = nullptr);

// Q6_K SOA MMVQ: weights in SOA layout, activations in SOA Q8_1
sycl::event mmvq_submit_q6_k_soa(sycl::queue &                    q,
                                 const void *                     weights_soa,
                                 const void *                     y_q8_soa,
                                 float *                          dst,
                                 int                              ncols,
                                 int                              nrows,
                                 int                              total_nrows,
                                 int                              row_low,
                                 const std::vector<sycl::event> * deps = nullptr);

sycl::event mmvq_submit_mxfp4_soa(sycl::queue &                    q,
                                  const void *                     weights_soa,
                                  const void *                     y_q8_soa,
                                  float *                          dst,
                                  int                              ncols,
                                  int                              nrows,
                                  int                              total_nrows,
                                  int                              row_low,
                                  const std::vector<sycl::event> * deps = nullptr);

// Direct AoS primitives for Q1_0/NVFP4. These are intentionally not wired into
// the backend capability/router policy: callers own all pointers and lifetime,
// and must pass GGML_LAYOUT_AOS. Returns false without submitting for an
// unsupported type/layout/shape. All input/output buffers must remain alive and
// accessible to q through completion of the event written to event_out. If
// event_out is null, the caller must wait/synchronize q before releasing them.
//
// The admitted-buffer wrapper below is the allocation-free executor boundary.
// Its two writable ranges must be exact subranges of a retained MMID workspace
// lease; it never invokes unified_alloc, scratch allocation, or a staging ring.
struct mmvq_q1_nvfp4_admitted_buffers {
    void *  activation_q8       = nullptr;
    size_t  activation_q8_bytes = 0;
    float * output_f32          = nullptr;
    size_t  output_f32_bytes    = 0;
};

// Deferred central-router hook. ggml-sycl.cpp must call this only after it has
// converted its exact gate/up/down retained role batches into bundle metadata
// and an executor which owns independent role tables/layouts/readiness events.
// This function is the sole MMVQ entry to transactional prompt fusion.
ggml_sycl::moe_fused::PromptFusionResult mmvq_submit_retained_prompt_fusion(
    const ggml_sycl::moe_fused::PromptFusionBundle & bundle,
    ggml_sycl::moe_fused::PromptFusionExecutor &     executor,
    ggml_sycl::moe_fused::PublicationStore &         publication,
    std::uint64_t                                    base_generation,
    bool                                             inject_publication_failure = false) noexcept;

bool mmvq_submit_q1_nvfp4_aos(sycl::queue &                    q,
                              ggml_type                        weight_type,
                              ggml_layout_mode                 weight_layout,
                              const void *                     weights,
                              const void *                     y_q8_1,
                              float *                          dst,
                              int                              ncols,
                              int                              nrows,
                              int                              total_nrows,
                              int                              row_low,
                              const std::vector<sycl::event> * deps      = nullptr,
                              sycl::event *                    event_out = nullptr);

// MMVQ-ID counterpart. expert_ptrs_device is indexed by ids_device values, or
// by linear batch when ids_device is null. Every ID must be a valid pointer-table
// index and every selected table target must be non-null. ids uses byte strides
// [id][token]. Q8 rows use [id % ne11][token], and output uses [id][token] byte
// strides. The table, its targets, IDs, Q8 input, and output must remain alive
// and accessible to q through completion. If event_out is null, the caller must
// wait/synchronize q before releasing them.
bool mmvq_submit_q1_nvfp4_aos_id(sycl::queue &                    q,
                                 ggml_type                        weight_type,
                                 ggml_layout_mode                 weight_layout,
                                 const void * const *             expert_ptrs_device,
                                 const void *                     y_q8_1,
                                 const int32_t *                  ids_device,
                                 float *                          dst,
                                 int                              ncols,
                                 int                              nrows_per_expert,
                                 int                              total_batches,
                                 int                              n_ids,
                                 int                              n_tokens,
                                 int                              ne11,
                                 int64_t                          ids_nb0,
                                 int64_t                          ids_nb1,
                                 int64_t                          q8_nb11,
                                 int64_t                          q8_nb12,
                                 int64_t                          dst_nb1,
                                 int64_t                          dst_nb2,
                                 const std::vector<sycl::event> * deps      = nullptr,
                                 sycl::event *                    event_out = nullptr);

// Allocation-free single-dependency overload used by admitted executors. Unlike the overload above, the table may hold
// fewer than every selected expert: n_expert_slots is its length, and an id outside [0, n_expert_slots) or a null slot
// is written as a quiet NaN row without reading through the slot (a negative id as a zero row). A mixed card-and-host
// batch leaves its host experts' slots null and writes those rows afterwards.
bool mmvq_submit_q1_nvfp4_aos_id(sycl::queue &        q,
                                 ggml_type            weight_type,
                                 ggml_layout_mode     weight_layout,
                                 const void * const * expert_ptrs_device,
                                 const void *         y_q8_1,
                                 const int32_t *      ids_device,
                                 float *              dst,
                                 int                  ncols,
                                 int                  nrows_per_expert,
                                 int                  total_batches,
                                 int                  n_ids,
                                 int                  n_tokens,
                                 int                  ne11,
                                 int64_t              ids_nb0,
                                 int64_t              ids_nb1,
                                 int64_t              q8_nb11,
                                 int64_t              q8_nb12,
                                 int64_t              dst_nb1,
                                 int64_t              dst_nb2,
                                 int                  n_expert_slots,
                                 const sycl::event &  dependency,
                                 sycl::event *        event_out = nullptr);

// Batched MoE AoS submit for the quantized types whose _id coverage was added
// for llama.cpp-gx30: Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q2_K, Q3_K -- every
// type that has a generic mul_mat_vec_q<> instantiation to transcribe -- plus
// IQ4_NL (llama.cpp-s36q), whose dense kernel is that generic body with
// vec_dot_iq4_nl_q8_1, IQ3_XXS / IQ3_S (s36q phase 2) and IQ2_XXS / IQ2_XS / IQ2_S
// (phase 3). Those five dense kernels share the tuple (QK_K, QI3_x / 2 or QI2_x / 2,
// vdr 1). Four of their vec_dots take grid tables as extra arguments, so each goes
// through a generic-signature adaptor over the same grid tables the dense kernels
// read; IQ2_S's vec_dot already has the generic signature and is passed directly. The
// rest of the iq* family (IQ4_XS, IQ1_S, IQ1_M) stays refused only because no tuple
// and, where its vec_dot takes grid tables, no adaptor has been written for it yet.
// Each dispatches the same generic
// mmvq_submit_aos_id_impl<> that Q1_0/NVFP4 use; the per-type template
// tuple is transcribed verbatim from the already-shipped non-indexed launcher
// (mul_mat_vec_<t>_q8_1_sycl), because the two kernels share identical block
// math and differ only in where the weight pointer and y offset come from.
// Returns false rather than submitting for any shape the kernel cannot serve,
// so the capability query can decline before submit instead of after.
bool mmvq_submit_quant_aos_id(sycl::queue &                    q,
                              ggml_type                        weight_type,
                              ggml_layout_mode                 weight_layout,
                              const void * const *             expert_ptrs_device,
                              const void *                     y_q8_1,
                              const int32_t *                  ids_device,
                              float *                          dst,
                              int                              ncols,
                              int                              nrows_per_expert,
                              int                              total_batches,
                              int                              n_ids,
                              int                              n_tokens,
                              int                              ne11,
                              int64_t                          ids_nb0,
                              int64_t                          ids_nb1,
                              int64_t                          q8_nb11,
                              int64_t                          q8_nb12,
                              int64_t                          dst_nb1,
                              int64_t                          dst_nb2,
                              const std::vector<sycl::event> * deps      = nullptr,
                              sycl::event *                    event_out = nullptr);

// Composition over caller-supplied admitted workspace slices, for one decode
// token or a prompt's n_tokens alike. activation_f32 is contiguous
// [token][ne11][K]. ids_device is the ids tensor's own device storage, read in
// place with its strides (ids_nb0 between slots, which must be adjacent, and
// ids_nb1 between tokens, which may leave a view's other columns between
// them); the adapter never writes it, since an op must not write its input.
// ids_host is the packed snapshot [token][top_k] the caller read from that
// same storage: the adapter range-checks it before it submits anything and
// does not read it after returning. The wrapper quantizes into
// buffers.activation_q8 after dependency, writes [token][top_k][N] to
// buffers.output_f32, and returns the actual terminal kernel event. No
// destination scatter is implied. The table holds n_experts slots, and a slot
// may be null (an expert not on this card): that occurrence's rows are written
// as quiet NaN without reading through the slot, for the caller to overwrite.
// `device` is q's device index: the entry reads that card's half support from the capabilities the backend asked
// for at init.
bool mmvq_submit_q1_nvfp4_aos_id_admitted(sycl::queue &                          q,
                                          int                                    device,
                                          ggml_type                              weight_type,
                                          ggml_layout_mode                       weight_layout,
                                          const void * const *                   expert_ptrs_device,
                                          const float *                          activation_f32,
                                          const int32_t *                        ids_device,
                                          const int32_t *                        ids_host,
                                          int                                    n_experts,
                                          int                                    ncols,
                                          int                                    nrows_per_expert,
                                          int                                    top_k,
                                          int                                    n_tokens,
                                          int                                    ne11,
                                          int64_t                                ids_nb0,
                                          int64_t                                ids_nb1,
                                          const mmvq_q1_nvfp4_admitted_buffers & buffers,
                                          const sycl::event *                    dependency = nullptr,
                                          sycl::event *                          event_out  = nullptr);

// The sizes and strides one Q1_0/NVFP4 MMVQ-ID dispatch of the checked kernel needs, from its shape alone: both entries
// that launch it (the admitted one above and the resident one below) take them from mmvq_q1_nvfp4_id_geometry_of, so
// the two cannot size the same node differently.
struct mmvq_q1_nvfp4_id_geometry {
    size_t occurrences    = 0;  // top_k * n_tokens: the kernel's batches, one per (token, slot)
    size_t quant_blocks   = 0;  // Q8_1 blocks of the quantized input
    size_t q8_row_bytes   = 0;  // one quantized input row
    size_t q8_bytes       = 0;  // the whole quantized input: n_tokens * ne11 rows
    size_t q8_nb12        = 0;  // one token's quantized rows
    size_t output_bytes   = 0;  // the [token][top_k][N] float output
    size_t dst_nb1        = 0;  // one output row
    size_t dst_nb2        = 0;  // one token's output rows
    size_t kernel_items   = 0;  // the kernel's global range
    size_t quantize_items = 0;  // the quantize kernel's global range
};

// What mmvq_q1_nvfp4_id_geometry_of finds for a node. LAUNCH_PAST_INT is a node the kernels take whose kernel or
// quantize range passes INT_MAX work-items: DPC++ throws at the submit of such a range, so no entry submits it.
enum class mmvq_q1_nvfp4_id_fit : uint8_t {
    FITS,             // the kernels take the node and both launches fit an int
    NO_KERNEL,        // a type, shape or ids view the kernel does not take, or a size that overflows
    LAUNCH_PAST_INT,  // the kernels take the node, and a launch range passes INT_MAX
};

// Sizes a Q1_0 or NVFP4 weight of ncols x nrows_per_expert per expert, top_k slots per token, n_tokens tokens and ne11
// input rows per token (1, or one per slot), with ids strides ids_nb0 and ids_nb1 in bytes. *out is filled for FITS and
// for LAUNCH_PAST_INT, and unspecified for NO_KERNEL. Both entries refuse anything but FITS.
mmvq_q1_nvfp4_id_fit mmvq_q1_nvfp4_id_geometry_of(ggml_type                   weight_type,
                                                  int                         ncols,
                                                  int                         nrows_per_expert,
                                                  int                         top_k,
                                                  int                         n_tokens,
                                                  int                         ne11,
                                                  int64_t                     ids_nb0,
                                                  int64_t                     ids_nb1,
                                                  mmvq_q1_nvfp4_id_geometry * out);

// The resident decode form: every expert is on this card, so the kernel reads the ids where they are with no host
// snapshot and the table's slot checks stand for the range check. activation_f32 is contiguous [token][ne11][K];
// activation_q8 is the caller's Q8_1 slice of exactly the geometry's q8_bytes, and dst the node's own [token][top_k][N]
// output of exactly its output_bytes. Quantization is its own submission and profiler row, ordered on q after
// whatever q already holds; the kernel follows it, and *event_out is the kernel's event. Nothing is allocated, waited
// on or read on the host. An id below zero writes a zero row, and an id past n_experts or a null slot a quiet NaN row.
// `device` is q's device index, as for the admitted entry.
bool mmvq_submit_q1_nvfp4_aos_id_resident(sycl::queue &        q,
                                          int                  device,
                                          ggml_type            weight_type,
                                          ggml_layout_mode     weight_layout,
                                          const void * const * expert_ptrs_device,
                                          int                  n_experts,
                                          const float *        activation_f32,
                                          const int32_t *      ids_device,
                                          int                  ncols,
                                          int                  nrows_per_expert,
                                          int                  top_k,
                                          int                  n_tokens,
                                          int                  ne11,
                                          int64_t              ids_nb0,
                                          int64_t              ids_nb1,
                                          void *               activation_q8,
                                          size_t               activation_q8_bytes,
                                          float *              dst,
                                          size_t               dst_bytes,
                                          sycl::event *        event_out);

sycl::event mmvq_submit_mxfp4_soa_batched(sycl::queue &                    q,
                                          const void * const *             expert_ptrs_device,
                                          const void *                     y_q8_soa,
                                          const int32_t *                  ids_device,
                                          float *                          dst,
                                          int                              ncols,
                                          int                              nrows,
                                          int                              total_batches,
                                          int64_t                          q8_row_stride,
                                          int64_t                          dst_row_stride,
                                          const std::vector<sycl::event> * deps = nullptr);

sycl::event mmvq_submit_mxfp4_soa_pair_glu_batched(sycl::queue &                    q,
                                                   const void * const *             gate_ptrs_device,
                                                   const void * const *             up_ptrs_device,
                                                   const void *                     y_q8_soa,
                                                   const int32_t *                  ids_device,
                                                   const float *                    gate_bias_device,
                                                   const float *                    up_bias_device,
                                                   float *                          dst_glu,
                                                   int                              ncols,
                                                   int                              nrows,
                                                   int                              total_batches,
                                                   int64_t                          q8_row_stride,
                                                   int64_t                          dst_row_stride,
                                                   int64_t                          gate_bias_nb1,
                                                   int64_t                          up_bias_nb1,
                                                   int                              glu_op,
                                                   float                            alpha,
                                                   float                            limit,
                                                   const std::vector<sycl::event> * deps = nullptr);

// Coalesced MXFP4 MMVQ kernel submission
// vx: coalesced-layout weights (quants tiled word-major, then exponents)
// vy: SOA Q8_1 activations (quants[ncols] then ds[ncols/QK8_1])
// total_nrows/row_low describe the slice, as for mmvq_submit_mxfp4_soa above.
// The coalesced kernel only supports the unsliced case and aborts otherwise
// (llama.cpp-4wkt); pass total_nrows == nrows and row_low == 0.
void mmvq_submit_mxfp4_coalesced(sycl::queue & q,
                                 const void *  vx,
                                 const void *  vy,
                                 float *       dst,
                                 int           ncols,
                                 int           nrows,
                                 int           total_nrows,
                                 int           row_low);

#    if defined(GGML_SYCL_PRIVATE_TESTING)
// Runs the Q8_0 matvec launcher of one layout (SOA when !coalesced) as the dispatcher does, with `compute_units` in
// place of the card's count: 0 keeps the row form, the card's count lets the shape pick the column-split form
// (mmvq_column_split_chunks in mmvq-launch-geometry.hpp). vx is the whole tensor in that layout, vy SOA Q8_1 of ncols
// (mmvq_q8_1_soa_size), dst has nrows floats for rows [row_low, row_low + nrows), fused_add (may be null) has
// fused_add_ne0 contiguous floats indexed by fused_add_row_base + row. Coalesced takes no slice: nrows ==
// total_nrows, row_low == 0. Submits to q without waiting; returns the chunks launched, 1 for the row form.
int mmvq_test_q8_0_launch(sycl::queue & q,
                          bool          coalesced,
                          const void *  vx,
                          const void *  vy,
                          float *       dst,
                          int           ncols,
                          int           nrows,
                          int           total_nrows,
                          int           row_low,
                          int           compute_units,
                          const float * fused_add,
                          int64_t       fused_add_ne0,
                          int64_t       fused_add_row_base);
#    endif

// Float-to-Q8_1 SOA quantization kernel submission for micro-graph
// Input:  x[ncols] float activations
// Output: y_q8[ncols + ncols/QK8_1 * 4] SOA Q8_1
sycl::event mmvq_submit_quantize_q8_1_soa(sycl::queue &                    q,
                                          const float *                    x,
                                          void *                           y_q8_soa,
                                          int                              ncols,
                                          const std::vector<sycl::event> * deps = nullptr);

// Compute SOA Q8_1 buffer size in bytes for a given K dimension
inline size_t mmvq_q8_1_soa_size(int K) {
    // quants: K bytes, ds: (K/QK8_1) * sizeof(half2) = K/32 * 4
    // Q6_K SOA kernel reads ds[iby + bq8_offset + 2*i] with max index = K/QK8_1 + 7
    // Add 8 half2 entries of overflow padding to prevent out-of-bounds read
    constexpr size_t Q6K_DS_OVERFLOW_PAD = 8 * sizeof(sycl::half2);  // 32 bytes
    return static_cast<size_t>(K) + (K / QK8_1) * sizeof(sycl::half2) + Q6K_DS_OVERFLOW_PAD;
}

#if defined(XMX_TEST_STANDALONE)
namespace ggml_sycl {
inline void test_moe_down_sum_direct_final_reduce_reference(const float * weighted_tmp,
                                                            float *       dst,
                                                            int           nrows,
                                                            int           n_ids,
                                                            int           n_tokens,
                                                            int64_t       tmp_nb1,
                                                            int64_t       tmp_nb2,
                                                            int64_t       dst_token_stride) {
    for (int token = 0; token < n_tokens; ++token) {
        for (int row = 0; row < nrows; ++row) {
            float acc = 0.0f;
            for (int id = 0; id < n_ids; ++id) {
                const float * src = reinterpret_cast<const float *>(reinterpret_cast<const char *>(weighted_tmp) +
                                                                    static_cast<int64_t>(id) * tmp_nb1 +
                                                                    static_cast<int64_t>(token) * tmp_nb2);
                acc += src[row];
            }
            *reinterpret_cast<float *>(reinterpret_cast<char *>(dst) + static_cast<int64_t>(row) * sizeof(float) +
                                       static_cast<int64_t>(token) * dst_token_stride) = acc;
        }
    }
}
}  // namespace ggml_sycl
#    endif

#endif  // !GGML_SYCL_MMVQ_VALIDATION_STANDALONE

#endif  // GGML_SYCL_MMVQ_HPP

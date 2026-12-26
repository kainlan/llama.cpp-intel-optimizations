//
//  MIT license
//  Copyright (C) 2024 Intel Corporation
//  SPDX-License-Identifier: MIT
//

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#define GGML_SYCL_NAME        "SYCL"
#define GGML_SYCL_MAX_DEVICES 48

// Attention Q/accumulator dtype for the SYCL FLASH_ATTN_EXT path.
// Mirrors the `afloat`/`afloat2` typedef block in ggml/src/ggml-sycl/common.hpp:
// when the SYCL backend is built with GGML_SYCL_F16 the attention path expects
// an f16 Q input; otherwise it expects f32. Exposed here (pure C header) so
// src/llama-graph.cpp can cast Q at graph-build time without pulling a SYCL
// translation unit header.
#ifdef GGML_SYCL_F16
#    define GGML_SYCL_FATTN_Q_TYPE GGML_TYPE_F16
#else
#    define GGML_SYCL_FATTN_Q_TYPE GGML_TYPE_F32
#endif

#ifdef __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_sycl_init(int device);

GGML_BACKEND_API bool ggml_backend_is_sycl(ggml_backend_t backend);

// Copy the native UUID of this exact SYCL backend device. Returns false when
// device/uuid is null, device is not owned by this backend, or the compiler or
// runtime does not expose the 16-byte Intel device UUID extension.
GGML_BACKEND_API bool ggml_backend_sycl_get_device_uuid(ggml_backend_dev_t device, uint8_t uuid[16]);

// devide buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(int device);

// KV cache buffer type (enforces safe per-allocation cap for chunking)
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_kv_buffer_type(int device);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_split_buffer_type(int main_device, const float * tensor_split);

// tensor parallel buffer type (Megatron-style column/row parallel with all-reduce)
// Initializes TP system on first call. Pass device_ids=NULL for auto-detection.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_tp_buffer_type(int n_devices, const int * device_ids);

// Get the TP world size (number of devices in TP group, 1 if TP not enabled)
GGML_BACKEND_API int ggml_backend_sycl_get_tp_world_size(void);

// Get the TP rank for this process (0 if TP not enabled or single-process mode)
GGML_BACKEND_API int ggml_backend_sycl_get_tp_rank(void);

// Check if running in multi-process TP mode
GGML_BACKEND_API bool ggml_backend_sycl_is_multiprocess_tp(void);
// Dynamic registry unload gate. False means exact LIVE model owners still need
// this module's teardown procedures and devices.
GGML_BACKEND_API bool ggml_backend_sycl_can_unload(void);
// Cancel a successful unload reservation if the generic loader cannot proceed.
GGML_BACKEND_API void ggml_backend_sycl_cancel_unload(void);
// Drain module-owned threads, queues and caches before ggml_backend_unload().
GGML_BACKEND_API void ggml_backend_sycl_shutdown(void);

// llama.cpp-wr5u: the draft model a program was started with, announced before the target model is loaded so that the
// target's plan leaves it room. bytes[i] is what the draft's weights and context (not its compute buffers) take on
// devs[i]; a device that is not SYCL is ignored. n_kv_layers and n_weights are the draft's layers and weight tensors:
// each device named with bytes also gets the KV fit's slack for the layers and one allocator block a weight. The call
// replaces any earlier announcement, and n_devs == 0 takes it back. Also reachable through
// ggml_backend_reg_get_proc_address. The room is kept on the devices named, so with two cards a caller that measures
// the draft by a no-alloc load can name a card the draft does not load on (llama.cpp-1gu7).
//
// llama.cpp-5ozz: the target's zones cannot be rebuilt once it is live, so they are also sized for what the draft's
// own load will ask of them (the oneDNN pair and Graph floor, the dense scratch in RUNTIME). Those come from the
// draft's inventory: a caller opens a draft measure, measures the draft by a no-alloc load (libllama reports its
// inventory with ggml_backend_sycl_record_draft_measure, which records it only while one is open), and announces. The
// announcement applies what was recorded to each device it gives bytes and forgets it, as a new open does. A measure
// that records nothing leaves the zones sized for the target alone.
//
// llama.cpp-ufix: `target` is the part of the target context's shape that its load is not told, or NULL. While the
// draft is announced the target's plan charges its KV at it; planned at one sequence, the window KV of a context with
// more came out of the room kept for the draft.
struct ggml_sycl_target_kv_shape {
    uint32_t n_seq_max;
    bool     kv_unified;
    bool     swa_full;
};

GGML_BACKEND_API void ggml_backend_sycl_announce_draft_model(const ggml_backend_dev_t *               devs,
                                                             const size_t *                           bytes,
                                                             size_t                                   n_devs,
                                                             size_t                                   n_kv_layers,
                                                             size_t                                   n_weights,
                                                             const struct ggml_sycl_target_kv_shape * target);
GGML_BACKEND_API void ggml_backend_sycl_open_draft_measure(void);
GGML_BACKEND_API void ggml_backend_sycl_record_draft_measure(const struct ggml_sycl_tensor_inventory *   inventory,
                                                             const struct ggml_sycl_placement_envelope * envelope);

// KV buffer type for a backend device (falls back to default buffer type if not SYCL)
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_kv_buffer_type_from_dev(ggml_backend_dev_t device);

// The buffer type over the device room of the decode KV that `dev` holds (GGML_SYCL_KV_DECODE_ROOM), with the cells
// each layer's slot takes in *n_cells.  Null and 0 when no room is held. One buffer takes one layer's whole slot and
// holds that layer's K, V and indexer rows; a request no free slot fits is refused, never served from elsewhere.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_kv_room_buffer_type_from_dev(ggml_backend_dev_t dev,
                                                                                           uint32_t *         n_cells);

// Copies size bytes at offset of src to the same offset of dst.  One tensor is in a buffer of the room type above, the
// other in a host buffer.  Queued on the queue the room device's graphs run on, after the work queued before it, with no
// host wait; both buffers have to outlive it.  False: nothing was queued, among other causes when the device has latched
// a failure since the room's slot was lent.
// Proc name: "ggml_backend_sycl_kv_room_copy".
GGML_BACKEND_API bool ggml_backend_sycl_kv_room_copy(const ggml_tensor * src,
                                                     ggml_tensor *       dst,
                                                     size_t              offset,
                                                     size_t              size);

// Waits for the copies and graphs queued on the queue of the room buffer's device.  False: some of them may not have
// run, so neither side of a copy can be trusted to hold the other's bytes.
// Proc name: "ggml_backend_sycl_kv_room_wait".
GGML_BACKEND_API bool ggml_backend_sycl_kv_room_wait(ggml_backend_buffer_t buffer);

// The command graphs the calling thread has submitted so far, replays included.
// Proc name: "ggml_backend_sycl_graph_exec_submits".
GGML_BACKEND_API uint64_t ggml_backend_sycl_graph_exec_submits(void);

// Whether layer `il`'s KV currently lives on-device per the active placement
// plan. Returns true (today's tiered-device behavior) when no plan is active.
GGML_BACKEND_API bool ggml_backend_sycl_kv_layer_on_device_from_dev(ggml_backend_dev_t dev, int32_t il);

// Whether the active placement plan leaves any part of the graph for the CPU to
// execute: a host-planned dense layer, host-planned KV, a dense weight whose type
// has no device MUL_MAT kernel (supports_op refuses that MUL_MAT wherever the
// weight sits), a dense weight host-planned by supports_op's own residency rule
// (including weights outside any layer, such as token_embd or output), or an
// expert tensor with no expert on a device. False
// when no plan is active. llama-context reads it to decide whether the CPU
// backend's compute buffer needs the dedicated activation buffer type above; it
// must be read AFTER the last placement re-plan, and the plan is process-global
// (a later model's publish is visible to an earlier context's re-reserve).
GGML_BACKEND_API bool ggml_backend_sycl_plan_has_cpu_work(ggml_backend_dev_t dev);

// Get the byte offset for reading this rank's shard from GGUF file
// For column-parallel tensors, this is the offset into the tensor data
// For row-parallel tensors, returns 0 (requires special handling due to interleaved data)
// tensor_name: the tensor name to check TP layer type
// tensor_ne: original tensor dimensions [ne0, ne1, ne2, ne3]
// tensor_type: ggml_type of the tensor
GGML_BACKEND_API size_t ggml_backend_sycl_get_tp_data_offset(const char *    tensor_name,
                                                             const int64_t * tensor_ne,
                                                             enum ggml_type  tensor_type);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type(void);
// Exact current-registry host buffer type for a specific SYCL device. Returns
// NULL for foreign/stale devices; never falls back to a default device.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_for_device(ggml_backend_dev_t dev);

// The mapped host buffer type for a SYCL device (design 5efe §4.3), named "SYCL_Mapped". A weight in it lives in the
// model file's mapping: is_host is true so the CPU backend executes ops on it, it is read-only (set_tensor and
// memset_tensor abort naming the tensor, clear naming the buffer's size), and its buffers come only from
// ggml_backend_sycl_mapped_buffer_from_file.
// NULL for a device that is not a current SYCL device.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_mapped_buffer_type_for_device(ggml_backend_dev_t dev);

// A weight tensor's byte range in a model file, as the loader read it from the GGUF.
struct ggml_sycl_mapped_tensor_range {
    const char * name;
    uint64_t     file_offset;
    uint64_t     size;
};

// A range of a model file, [file_offset, file_offset + length).
struct ggml_sycl_file_range {
    uint64_t file_offset;
    uint64_t length;
};

// Maps one model file's slice for a SYCL_Mapped context through the unified cache's file-mapping tier
// (design 5efe §4.3, §5.1). The reservation spans the tensors' ranges; the mapped segments are their page-aligned
// union with every lazy range left out (lazy_ranges is the loader's excluded_for_file(file_idx)), and a tensor that
// overlaps a lazy range is refused. Host-executed tensors are advised WILLNEED, the lazy edges RANDOM, and under
// -lm mmap+mlock the host-executed segments are locked; a lock failure refuses the load, naming errno, the bytes and
// RLIMIT_MEMLOCK. fd is the loader's descriptor, which the tier duplicates. The buffer's base is the address of file
// offset *out_base_file_offset (the reservation's first page), so a tensor at file offset offs lives at
// base + (offs - *out_base_file_offset). NULL when the build has no tier, the bound load's staged plan does not map
// files, or the mapping is refused (the reason is logged).
GGML_BACKEND_API ggml_backend_buffer_t
ggml_backend_sycl_mapped_buffer_from_file(ggml_backend_dev_t                           dev,
                                          uint32_t                                     file_idx,
                                          int                                          fd,
                                          uint64_t                                     file_size,
                                          const struct ggml_sycl_mapped_tensor_range * tensor_ranges,
                                          size_t                                       n_tensor_ranges,
                                          const struct ggml_sycl_file_range *          lazy_ranges,
                                          size_t                                       n_lazy_ranges,
                                          uint64_t *                                   out_base_file_offset);

// Dedicated host buffer type for runtime-demoted KV layers (distinct
// identity/name "SYCL_KV_Host" from the generic host buft above, so the
// structural residency decline and diagnostics key on exactly this buft
// without perturbing other pinned-host consumers). Only the CPU executes
// ops on it, so its memory is the CPU-only HOST_CPU tier, not pinned USM.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_kv_host_buffer_type(void);

// Compute-buffer type for the CPU backend: the same pinned host memory as the
// generic host buft, with its own identity ("SYCL_CpuActivation") that SYCL
// never reports as supported. The scheduler therefore copies every CPU-produced
// activation into the SYCL backend's device compute buffer before a SYCL split
// consumes it, instead of the SYCL op reading pinned host memory in place.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_cpu_activation_buffer_type(void);

// Host compute buffer type - uses SYCL host memory (malloc_host) with SYCL buffer interface
// This is used for TP compute buffers to allow cross-device data sharing.
// Unlike host_buffer_type, this uses the SYCL buffer interface so it works with SYCL kernels.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_host_compute_buffer_type(int device);

// CPU-offload compute buffer: host-pinned memory with SYCL interface and is_host=true.
// Eliminates staging overhead for CPU-dispatched layers in cpu-dispatch.cpp.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_cpu_offload_compute_buffer_type(int device);
GGML_BACKEND_API bool                       ggml_backend_sycl_cpu_offload_available(void);

// Weight residency policy: true when dense weights should remain host-backed and streamed via unified cache.
GGML_BACKEND_API bool ggml_backend_sycl_weights_evictable(void);

// Set unified cache budget as a percentage of free VRAM (clamped 1..100).
GGML_BACKEND_API void ggml_backend_sycl_set_unified_cache_budget_pct(int pct);
// Set unified host cache budget as a percentage of total system RAM (clamped 1..100).
GGML_BACKEND_API void ggml_backend_sycl_set_unified_cache_host_budget_pct(int pct);

// Set per-tensor oneDNN pack M dimension for ONEDNN_PACKED/ONEDNN_WOQ layouts.
// pack_m <= 0 clears the override (falls back to GGML_SYCL_ONEDNN_PACK_M).
GGML_BACKEND_API void ggml_backend_sycl_set_onednn_pack_m(struct ggml_tensor * tensor, int64_t pack_m);

// Register a host-backed weight tensor for SYCL layout metadata/accessors.
GGML_BACKEND_API void ggml_backend_sycl_register_host_weight_tensor(ggml_backend_dev_t   dev,
                                                                    struct ggml_tensor * tensor);

// Cache identity for weights and MoE experts (no pointers, layout handled separately).
// load_scoped: when true, the complete model load/slot owner is part of identity
// model_id/load_txn_id/model_slot/slot_generation: exact lifecycle owner
// has_gguf/file_id/file_idx/file_offs/nbytes: GGUF-backed weights
// name_hash/type/ne: non-GGUF weights (fallback identity)
// aux_id: reserved for non-GGUF/MoE uniqueness (e.g., cache_uuid)
//
// A GGUF-backed weight is identified by WHERE ITS BYTES LIVE, not by which model
// or graph node happens to name them: (file_id, file_offs, nbytes, type, ne) is
// the whole identity, and model_id/name_hash are deliberately excluded from
// equality for such keys.  Two tensors over the same bytes -- a tied embedding
// and output head, or the same file opened by two models -- are one cache entry.
//
// file_idx is only a split index WITHIN one model, so it cannot separate models
// on its own; file_id is the whole-file identity that does, published through
// ggml_backend_sycl_register_gguf_file_identity().  A weight without GGUF
// identity keeps every logical field in its key and never shares.
struct ggml_sycl_cache_id {
    bool           valid;
    bool           load_scoped;
    uint64_t       model_id;
    uint64_t       load_txn_id;
    uint32_t       model_slot;
    uint64_t       slot_generation;
    bool           has_gguf;
    uint64_t       file_id;
    uint16_t       file_idx;
    size_t         file_offs;
    size_t         nbytes;
    uint64_t       name_hash;
    enum ggml_type type;
    int64_t        ne[GGML_MAX_DIMS];
    bool           tp_sharded;
    int            tp_rank;
    int            tp_world_size;
    int64_t        tp_local_ne[GGML_MAX_DIMS];
    int64_t        tp_offset_ne[GGML_MAX_DIMS];
    uint64_t       aux_id;
};

// Publish the physical identity of one GGUF split file, so that weight
// identities registered for that split carry a file identity that is unique
// across models rather than a per-model split index.  Call it for a split
// before registering its tensors.
// file_idx: GGUF split index, as passed to ggml_backend_sycl_register_weight_identity
// path: the split's file path ("" or NULL when the model was loaded from a
//       already-open handle and has no path)
// file_size: the split's byte size
// A split that is never published still gets a file identity, derived from the
// model instead: weights then never collide across models, but two models over
// the same file no longer share one cached copy.
GGML_BACKEND_API void ggml_backend_sycl_register_gguf_file_identity(uint16_t     file_idx,
                                                                    const char * path,
                                                                    uint64_t     file_size);

// Register GGUF metadata for stable weight identity in the unified cache.
// tensor: GGUF tensor
// model_id: unique per model load
// file_idx: GGUF split index
// file_offs: byte offset in the GGUF file
// tensor_nbytes: GGUF tensor byte size
//
// Normally called from inside a model load transaction, which supplies the
// owning model/load identity and makes model_id==0 the usual argument.  Outside
// one there is no lifecycle owner to attribute the registration to, so the
// caller MUST declare a non-zero model_id; the registration is then readable
// only while the process still has no model loaded.
GGML_BACKEND_API void ggml_backend_sycl_register_weight_identity(const struct ggml_tensor * tensor,
                                                                 uint16_t                   file_idx,
                                                                 size_t                     file_offs,
                                                                 size_t                     tensor_nbytes,
                                                                 uint64_t                   model_id);

// Weight usage categories for layout selection.
enum ggml_backend_sycl_tensor_usage {
    GGML_SYCL_TENSOR_USAGE_UNKNOWN = 0,
    GGML_SYCL_TENSOR_USAGE_ATTENTION_WEIGHT,
    GGML_SYCL_TENSOR_USAGE_FFN_WEIGHT,
    GGML_SYCL_TENSOR_USAGE_MOE_EXPERT_WEIGHT,
    GGML_SYCL_TENSOR_USAGE_MOE_GATE,
    GGML_SYCL_TENSOR_USAGE_EMBEDDING,
    GGML_SYCL_TENSOR_USAGE_NORM,
};

// ABI-compatible registration entry point. The original API returned void.
GGML_BACKEND_API void ggml_backend_sycl_register_weight_usage(const char *                        tensor_name,
                                                              enum ggml_backend_sycl_tensor_usage usage);
// Status-bearing extension for callers that need transactional admission.
GGML_BACKEND_API bool ggml_backend_sycl_try_register_weight_usage(const char *                        tensor_name,
                                                                  enum ggml_backend_sycl_tensor_usage usage);

// Tensor inventory for tiered memory placement
struct ggml_sycl_tensor_info {
    const char *   name;
    size_t         size;
    enum ggml_type type;
    // llama.cpp-8ony: true when the model loader's role for this tensor is a row gather (GET_ROWS: the token /
    // position embedding lookup, a DFlash-2 selector table) and nothing else, so no MUL_MAT scratch is planned for
    // it. False is the default and means "a MUL_MAT operand or unknown", which is what a producer that never writes
    // the byte has always implied. Kept in the 4 bytes of padding after `type` so the array stride libllama and
    // libggml-sycl both index by does not move; rebuild both together all the same.
    bool           get_rows_only;
    // llama.cpp-1bx9: activation rows one token feeds this weight's MUL_MAT. A draft-state projection gets one row
    // per stream (the loader knows: n_embd_nextn / n_embd), and the planner's per-token activation figures count
    // them. 0 (a producer that never writes it) and 1 mean one row. It takes the padding byte left after
    // get_rows_only, so the stride stays.
    uint8_t        rows_per_token;
    // llama.cpp-5ozz: how many weights of this type and shape the whole model holds. The planner sizes its zones
    // from per-layer families, counted by shape, and the late inventory carries the GPU's tensors alone: blocks on
    // the CPU would otherwise shrink a family under the threshold and turn its weights into standing RUNTIME
    // copies. 0 (a producer that never writes it) leaves the planner counting the inventory. It takes the last two
    // bytes of the same padding, so the stride stays.
    uint16_t       model_shape_count;
    int64_t        ne[GGML_MAX_DIMS];
};

// A lazy table (th32 §4.1): a row table read per ubatch, either from a locked host body or from the file, which the
// planner places by its own rule and never as a tensor. It is carried apart from ggml_sycl_tensor_info, so no zone
// maximum the tensors size ever counts it. row_size is one row's bytes in the file's type; rows_per_token the rows one
// token reads; consumer_layer the layer that reads it (-1 = unknown); file_index, file_offset and size the table's byte
// range in the model's files.
struct ggml_sycl_lazy_table_info {
    const char *   name;
    enum ggml_type type;
    uint32_t       rows_per_token;
    int64_t        ne[GGML_MAX_DIMS];
    size_t         row_size;
    int32_t        consumer_layer;
    uint32_t       file_index;
    size_t         file_offset;
    size_t         size;
    // Set by libllama for a table it never wants held whole on the host: the planner never places it HOST (it is
    // STORAGE, or the plan refuses) and caps its row cache (unified-cache.cpp, placement_plan_decide_lazy_residency).
    // The array of these is indexed by sizeof on the libggml-sycl side, so libllama and libggml-sycl must be rebuilt
    // together.
    bool           storage_only;
};

// llama.cpp-3aos: per-layer attention/KV kind, carried by
// ggml_sycl_tensor_inventory::kv_layer_kind[] below. SHARED covers layers
// with no K/V tensors of their own (Gemma 4/3n's reuse pattern,
// llama_hparams::has_kv() == false); the planner must charge them 0 bytes
// instead of the SWA or FULL formula. Since llama.cpp-8ecj it also covers a
// layer the memory's KV cache does not hold (a hybrid model's recurrent
// layers, every layer of a recurrent model).
enum ggml_sycl_kv_layer_kind {
    GGML_SYCL_KV_LAYER_FULL   = 0,  // full n_ctx-window attention, has its own K/V
    GGML_SYCL_KV_LAYER_SWA    = 1,  // sliding-window attention, has its own K/V
    GGML_SYCL_KV_LAYER_SHARED = 2,  // no K/V of its own -- reuses an earlier layer's, or the KV cache holds none
};

// The host weight layout libllama resolved GGML_SYCL_HOST_WEIGHT_LAYOUT to, as ggml_sycl_tensor_inventory carries it
// in one byte. OFF is 0, a zeroed inventory's value, and CPU keeps the 1 the byte held when it was a bool for cpu.
enum ggml_sycl_host_weight_layout {
    GGML_SYCL_HOST_WEIGHT_LAYOUT_OFF   = 0,  // the loader binds its usual buffer types for a planner-host weight
    GGML_SYCL_HOST_WEIGHT_LAYOUT_CPU   = 1,  // a CPU-owned buffer, repacked where ggml-cpu repacks (the default)
    GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN = 2,  // a CPU-owned buffer in the file layout
};

// ggml_sycl_tensor_inventory::kv_decode_room_hints
#define GGML_SYCL_KV_HINT_SPLIT_STREAMS 1  // more than one KV stream
#define GGML_SYCL_KV_HINT_NO_FLASH_ATTN 2  // flash attention off
#define GGML_SYCL_KV_HINT_NOT_F16       4  // K or V is not F16
#define GGML_SYCL_KV_HINT_NVFP4         8  // K and V are both NVFP4

struct ggml_sycl_tensor_inventory {
    struct ggml_sycl_tensor_info * tensors;
    size_t                         count;
    size_t                         total_size;
    // Double-buffered FP16 weight staging needed by the PP dequant prefetch pipeline.
    // Computed from the largest quantized weight tensor as 2 x (n_elements * sizeof(fp16)).
    size_t                         pp_pipeline_scratch_bytes;
    // Ring-backed PP MoE oneDNN staging planned from the model inventory.
    // The weight slot is sized for every expert in the GEMM's weight form: the WOQ repack (4-bit values and e8m0
    // scales, or f16 scales for NVFP4) by default, or the f16 dequant when GGML_SYCL_MOE_PP_WOQ=0 at load. A type on
    // the executor's f16 arm stages as many experts in f16 as the slot holds. The activation slot holds f16 input rows
    // and the output slot f32 output rows.
    // The current PP path serializes slot use, so the default plan reserves one reusable slot.
    size_t                         pp_moe_onednn_weight_slot_bytes;
    // Unused: the loader writes 0 to both, and they stay because the layout static_asserts after this struct pin its
    // size and offsets. The backend sizes the activation and output slots (pp_moe_onednn_slots_at) from the per-row
    // bytes and the expert counts below, for the micro-batch a context runs.
    size_t                         pp_moe_onednn_activation_slot_bytes;
    size_t                         pp_moe_onednn_output_slot_bytes;
    // Unread by the backend, which sizes the whole ring itself. The loader writes ring_depth * weight slot.
    size_t                         pp_moe_onednn_scratch_bytes;
    // Bytes of one activation scratch row (the widest expert's input width in half floats) and of one output scratch
    // row (its output width in floats). The backend multiplies them by the rows the packed scratch can need at the
    // context's micro-batch, which depend on n_expert and n_expert_used below. 0 for a dense model (no MoE PP ring).
    size_t                         pp_moe_onednn_activation_bytes_per_row;
    size_t                         pp_moe_onednn_output_bytes_per_row;
    uint32_t                       pp_moe_onednn_ring_depth;
    int                            n_expert;       // Total experts per layer (0 for dense models)
    int                            n_expert_used;  // Experts activated per token (0 for dense models)
    // Model hparams for KV cache size estimation (used by VRAM budget coordination)
    uint32_t                       n_layer;       // Number of transformer layers
    uint32_t                       n_embd_k_gqa;  // Key embedding dim (GQA-adjusted) of FULL-attention layers
    uint32_t                       n_embd_v_gqa;  // Value embedding dim (GQA-adjusted) of FULL-attention layers
    uint32_t                       n_ctx;         // Context size (tokens)
    uint32_t                       n_ubatch;      // Physical batch size (for SWA KV sizing)
    // SWA (Sliding Window Attention) info for models with heterogeneous attention
    uint32_t                       n_swa;                 // Sliding window size (0 = no SWA)
    uint32_t                       n_swa_layers;          // Number of SWA layers (0 = all full-attn)
    const bool *                   swa_layer_mask;        // Per-layer SWA flag [n_layer], NULL if no SWA
    uint32_t                       swa_layer_mask_count;  // Length of swa_layer_mask (must == n_layer)
    // llama.cpp-o3a0: max query-head count across all layers ELIGIBLE for the
    // oneDNN SDPA route, split by attention window class -- non-SWA layers
    // (effective KV window == n_ctx) vs SWA layers (effective KV window ==
    // min(n_ctx, n_swa + n_ubatch), the span a ubatch of n_ubatch queries
    // scans over the n_swa-key sliding window above, GPU-verified). Feeds
    // the window-aware oneDNN Graph-scratch zone floor (unified-cache.cpp's
    // onednn_graph_scratch_zone_floor_bytes_swa()), replacing the single
    // n_head_max (llama.cpp-0oxf) that assumed every oneDNN-served layer's
    // window was n_ctx -- wrong for SWA models: gemma4 E4B (real GGUF
    // attention.sliding_window=512, n_ubatch=512, n_ctx=8192) computes
    // 24 MiB raw, clamped to 64 MiB, vs. the 192 MB the flat formula
    // predicted. The ticket's original "window=1024" figure was
    // numerically right at n_ubatch=512 (512 + 512 == 1024) and wrong
    // only about WHY -- the true window is n_swa + n_ubatch, not the raw
    // sliding_window value alone. "Eligible" mirrors
    // ggml_sycl_flash_attn_ext_onednn_plan()'s D-based gate
    // (fattn-onednn.cpp) as closely as a llama-layer file can: see
    // llama_model_sycl_onednn_head_dim_eligible() in llama-model.cpp, which
    // cannot include that SYCL-only source and so replicates the rule (kept
    // in sync by test-sycl-onednn-graph-floor-eligibility-source.py). 0 if no
    // eligible layer of that class exists. Added at the end of the struct
    // (not inserted among the existing fields) so every existing
    // `ggml_sycl_tensor_inventory x = {};` zero-init call site stays correct
    // without being touched.
    uint32_t                       n_head_ctx_max;
    uint32_t                       n_head_swa_max;
    // llama.cpp-rqak: max query-head count across ALL attention layers,
    // eligibility ignored -- unlike n_head_ctx_max/n_head_swa_max above,
    // which only cover layers ELIGIBLE for the oneDNN SDPA route. This is
    // the non-FA batched mul_mat attention guard's input
    // (ggml_sycl_check_nonfa_attn_scratch() in ggml-sycl.cpp): that path
    // runs on every attention layer regardless of oneDNN eligibility, so
    // its demand model needs the true all-layers maximum -- the two
    // per-class fields above can both be 0 for a model where every layer
    // is oneDNN-ineligible (e.g. a DeepSeek-V3-class model, D=576), which
    // would leave that model's non-FA scratch demand unguarded.
    uint32_t                       n_head_all_max;
    // llama.cpp-3aos: per-layer attention kind and KV width, populated
    // alongside swa_layer_mask above. A single global (n_embd_k_gqa,
    // n_embd_v_gqa) pair plus one SWA/non-SWA mask cannot express a
    // heterogeneous model like Gemma 4 E4B, where full-attention layers are
    // WIDER than SWA layers (1024 vs 512 on E4B) and a trailing block of
    // layers has NO K/V of its own (llama_hparams::has_kv() == false; they
    // reuse an earlier layer's KV entirely). NULL/0 = not populated;
    // consumers fall back to the aggregate n_embd_k_gqa/n_embd_v_gqa and
    // swa_layer_mask fields above (homogeneous models, or an inventory built
    // before this ticket). Added at the end of the struct, same reason as
    // n_head_ctx_max/n_head_swa_max/n_head_all_max above: every zero-init
    // `ggml_sycl_tensor_inventory x = {};` call site stays correct.
    const uint32_t *               kv_k_width_per_layer;  // Per-layer K width (elements) [kv_layer_count]; 0 for SHARED
    const uint32_t *               kv_v_width_per_layer;  // Per-layer V width (elements) [kv_layer_count]; symmetric
    const uint8_t *                kv_layer_kind;         // Per-layer enum ggml_sycl_kv_layer_kind [kv_layer_count]
    uint32_t                       kv_layer_count;        // Length of the three arrays above (0 = not populated)
    // llama.cpp-8ecj: the context the model opens with, whose KV room the planner holds on the device ahead of the
    // routed experts and which the oneDNN Graph scratch floor is sized for; n_ctx above stays the load's own planning
    // shape. llama.cpp-ak0p: libllama fills it with the context the caller is about to create
    // (llama_model_params::n_ctx_hint), padded as llama_context pads n_ctx for a single sequence; a caller that names
    // no n_ctx asks for the model's default context, n_ctx_train (n_ctx_context_is_default, llama.cpp-7fmt). 0 = no
    // request reached the load: no room is held, and the floor takes the planning shape's n_ctx. libllama and
    // libggml-sycl must be rebuilt together for the planner to see it (see n_ctx_context_is_default for the layout).
    uint32_t                       n_ctx_context;
    // llama.cpp-8ecj: the key width of each layer's indexer key cache (llama_memory_hybrid_idx, qwen4exp: one key head
    // of indexer_head_size, no V) [kv_layer_count]; 0 where a layer has none. NULL and an all-zero array both mean no
    // indexer cache: libllama always passes the array, zero for every memory without one.
    // It is a second KV buffer over the same cells as the layer's K/V, kept apart from kv_k_width_per_layer so every
    // budget adds both while the allocator sizes each buffer from its own cache. Appended: the struct grew from 176
    // to 184 bytes, which ggml-sycl.cpp pins with static_asserts. The struct carries no size field, so a libllama
    // built before this field passes a 176-byte object: libggml-sycl then reads these 8 bytes past the end of the
    // caller's object, and with kv_layer_count > 0 dereferences whatever lies there as an array of kv_layer_count
    // widths. libllama and libggml-sycl must be rebuilt together.
    const uint32_t *               kv_idx_k_width_per_layer;
    // llama.cpp-7fmt: n_ctx_context above is the model's default context (the training context, which a caller that
    // names no n_ctx creates) rather than one the caller named. libllama resolves the hint. The backend says so in the
    // KV context room line, and the decision uses it in one direction only: for the default context a routed-expert
    // type with no measured CPU rate refuses the room instead of being priced at the fallback rate. It never makes a
    // room held. false is a named context, so a zero-initialised inventory keeps the line's wording and the fallback
    // rate. Appended: the struct grew from 176 to 184 bytes with kv_idx_k_width_per_layer (llama.cpp-8ecj) and from
    // 184 to 192 with this field (llama.cpp-7fmt), which ggml-sycl.cpp pins with static_asserts. A libllama built
    // before this field passes a 184-byte object, and libggml-sycl would read this byte past its end. libllama and
    // libggml-sycl must be rebuilt together.
    bool                           n_ctx_context_is_default;
    // What only libllama knows about this load's storage (design 5efe §4.3), as libllama resolved it: these are inputs,
    // not the load's host-backing fact. use_mmap_resolved: libllama's use_mmap after -lm and the device caps (an iGPU
    // in the device set forces it off). use_mlock_resolved: -lm mlock or mmap+mlock. The staging proc derives the fact
    // from them once, load_maps_files = use_mmap_resolved && the file-mapping tier exists in this build, and the plan
    // holds it.
    // host_weight_layout: the value libllama resolved GGML_SYCL_HOST_WEIGHT_LAYOUT to (enum
    // ggml_sycl_host_weight_layout), from its three-valued resolver, host_weight_layout() in llama-model-loader.cpp,
    // which is that variable's only reader, so the planner takes libllama's answer instead of reading the environment a
    // second time. The planner reads all three values. cpu, the default, is the one layout whose planner-host dense
    // weights ggml-cpu repacks into a buffer of its own, the state the planner backs CPU_OWNED on a load that maps
    // files (§4.4). cpu and plain both put a planner-host dense weight of a load that maps no files in a CPU-owned
    // buffer, not the loader's SYCL_Host buffer, which the loader term counts; off leaves it in SYCL_Host. A zeroed
    // inventory carries off, and a reader compares the byte with a named value, never tests it as a bool.
    // The three sit in the padding after n_ctx_context_is_default (offsets 185-187), so they add no bytes to it. A
    // libllama built before them leaves those bytes unspecified, which is safe only because the staging proc that reads
    // them is exported under a new name (ggml_backend_sycl_stage_load_inventory_plan): such a libllama resolves the old
    // name, whose stub refuses the load, and never reaches a reader of these bytes. libllama and libggml-sycl must be
    // rebuilt together.
    bool                           use_mmap_resolved;
    bool                           use_mlock_resolved;
    uint8_t                        host_weight_layout;
    // The micro-batch the caller named for the context it is about to create (llama_model_params::n_ubatch_hint);
    // 0 = none named, which includes a micro-batch the backend picks itself. When it is above n_ubatch, the planner
    // plans the PP MoE oneDNN scratch ring in the RUNTIME zone for it and moves routed experts from the device to the
    // host tier for the room, as it re-places KV that does not fit. The oneDNN Graph scratch floor is sized for it and
    // n_ctx_context; when it is 0, for the planning micro-batch (the placement envelope's n_ubatch when the envelope
    // names one, else n_ubatch). It sits in the padding after the bools, so it adds
    // no bytes (the size is pinned below and in ggml-sycl.cpp). A libllama built before this field leaves the padding
    // as the caller's object holds it: zero for every `= {}` inventory libllama builds. libllama and libggml-sycl must
    // still be rebuilt together for the planner to see it.
    uint32_t                       n_ubatch_context;
    // th32 §4.1: the lazy tables [lazy_table_count], an inventory class of their own: the planner decides each one's
    // residency (§4.3 step 4) and none enters `tensors`, so max_tensor and every zone maximum leave them out. NULL with
    // a count of 0 is a model with none, which every `= {}` inventory libllama builds reads as. A nonzero count with
    // NULL is refused as a null `tensors` is: the stage and the dry run return GGML_SYCL_LIFECYCLE_NULL_OUTPUT, and the
    // two direct entries plan nothing. Appended: the struct grew from 192 to 208 bytes, which the static_asserts below
    // and ggml-sycl.cpp pin. The struct carries no size field, so a libllama built before these fields passes a
    // 192-byte object: libggml-sycl then reads these 16 bytes past the end of the caller's object, and with a nonzero
    // count dereferences whatever lies there as an array of tables. libllama and libggml-sycl must be rebuilt together.
    const struct ggml_sycl_lazy_table_info * lazy_tables;
    uint32_t                                 lazy_table_count;
    // The micro-batch the load measured its compute term at (libllama's llama_load_measure_shape_resolve over the
    // caller's hints), which the backend credits the term at. It sits in the padding after lazy_table_count, so it
    // added no bytes. libllama and libggml-sycl are rebuilt together. When the field is 0 the backend reads n_ubatch
    // instead.
    uint32_t                                 n_ubatch_measure;
    // The weight layer (`blk.N`) that executes each KV cache slot [kv_layer_phys_count]. A looped model runs one weight
    // layer for several slots, and the planner puts each slot's KV where the layer that executes it has its weights.
    // The backend accepts the map only when kv_layer_phys_count == kv_layer_count and every entry is valid, that is in
    // range [0, kv_layer_count); otherwise, a nonzero count with a NULL map included, it plans every slot as its own
    // layer and says so at WARN. A count of 0 and an identity map both mean every slot is its own layer. Appended: the
    // struct grew from 208 to 224 bytes, pinned below and in ggml-sycl.cpp. The struct carries no size field, so a
    // libllama built before these fields passes a 208-byte object, and libggml-sycl reads the 16 bytes past its end as
    // a pointer and a count: this layout does not protect a stale producer. libllama and libggml-sycl must be rebuilt
    // together.
    const int32_t *                          kv_layer_phys;
    uint32_t                                 kv_layer_phys_count;
    // The model's architecture builds a decode KV room (llama_kv_room_arch), so the backend may reserve device memory
    // for one unless GGML_SYCL_KV_DECODE_ROOM=0. It sits in the padding after kv_layer_phys_count, so it added no bytes
    // and nothing at run time tells an older libllama apart: libllama and libggml-sycl must be rebuilt together. false
    // asks for no room.
    bool                                     kv_decode_room_arch;
    // GGML_SYCL_KV_HINT_* bits of the context the model opens with (llama_model_params::kv_hint, and flash attention off
    // from flash_attn_type_hint): each names why that context builds no KV room, so the planner holds none. In the
    // padding too, under the same rebuild rule. A clear bit is "not known".
    uint8_t                                  kv_decode_room_hints;
};

#if defined(__cplusplus) && UINTPTR_MAX == UINT64_MAX
// Both sides of the dlopen boundary compile the inventory's layout and each lazy table's from here: libllama, which
// fills them, and libggml-sycl, which reads them (ggml-sycl.cpp pins the same figures). A field that moves fails both
// builds instead of being read from the wrong place.
static_assert(sizeof(ggml_sycl_tensor_inventory) == 224, "ggml_sycl_tensor_inventory layout changed");
static_assert(offsetof(ggml_sycl_tensor_inventory, n_ubatch_context) == 188, "n_ubatch_context moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, lazy_tables) == 192, "lazy_tables moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, lazy_table_count) == 200, "lazy_table_count moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, n_ubatch_measure) == 204, "n_ubatch_measure moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, kv_layer_phys) == 208, "kv_layer_phys moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, kv_layer_phys_count) == 216, "kv_layer_phys_count moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, kv_decode_room_arch) == 220, "kv_decode_room_arch left the padding");
static_assert(offsetof(ggml_sycl_tensor_inventory, kv_decode_room_hints) == 221,
              "kv_decode_room_hints left the padding");
static_assert(sizeof(ggml_sycl_lazy_table_info) == 88, "ggml_sycl_lazy_table_info layout changed");
static_assert(offsetof(ggml_sycl_lazy_table_info, name) == 0, "lazy table name moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, type) == 8, "lazy table type moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, rows_per_token) == 12, "lazy table rows_per_token moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, ne) == 16, "lazy table ne moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, row_size) == 48, "lazy table row_size moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, consumer_layer) == 56, "lazy table consumer_layer moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, file_index) == 60, "lazy table file_index moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, file_offset) == 64, "lazy table file_offset moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, size) == 72, "lazy table size moved");
static_assert(offsetof(ggml_sycl_lazy_table_info, storage_only) == 80, "lazy table storage_only moved");
static_assert(offsetof(ggml_sycl_tensor_inventory, use_mmap_resolved) == 185, "use_mmap_resolved left the padding");
static_assert(offsetof(ggml_sycl_tensor_inventory, use_mlock_resolved) == 186, "use_mlock_resolved left the padding");
static_assert(offsetof(ggml_sycl_tensor_inventory, host_weight_layout) == 187, "host_weight_layout left the padding");
#endif

// SYCL-side projection of the four placement-envelope fields the llama
// layer carries on llama_model_params.  Populated by the llama layer at
// model load and snapshotted into a SYCL file-static; the planner reads
// it directly so the envelope's source attribution is explicit (no
// derivation through the inventory snapshot).  flash_attn_type mirrors
// the llama_flash_attn_type enum as a stable int32 to keep this header
// free of cross-layer includes.
struct ggml_sycl_placement_envelope {
    uint32_t n_ctx;            // per-slot ctx ceiling; 0 = use model default
    uint32_t n_ubatch;         // ubatch ceiling; 0 = use 512 default
    uint32_t n_seq_max;        // max active sequences / slots; default 1
    int32_t  flash_attn_type;  // -1 = AUTO, 0 = DISABLED, 1 = ENABLED
};

// The host-resident weight create set (llama.cpp-moua L4, th32pre D-R8): per
// tensor, the SYCL ordinal of the host buffer type it was created in and the
// allocation size on that buffer type, in create order.  It is its own
// size-prefixed struct, passed by pointer and never in an array, so a later
// field is a new trailing member and a short or absent struct reads as ABSENT
// rather than as stack garbage.  Zero-init means absent.  The two arrays are
// parallel so a later field is a new array and never a changed stride.
typedef struct ggml_sycl_host_create_record {
    uint32_t         struct_size;  // sizeof(*this); FIRST.  Below the v1 size reads as ABSENT; above is read to v1
    uint32_t         present;      // 1: published for this inventory (count may be 0); 0: absent
    uint64_t         count;        // entries in both arrays
    const int32_t *  device;       // [count] SYCL ordinal of the host buft each tensor was created in, create order
    const uint64_t * alloc_bytes;  // [count] the tensor's allocation size on that buft, same order
} ggml_sycl_host_create_record;

// Set tensor inventory for tiered memory placement.
// Must be called after model metadata parsing, before tensor allocation.
// This enables automatic VRAM/host placement based on tensor priority.
// Direct calls retain legacy planning/late side effects; they do not guarantee
// eager host-zone provisioning. The loader uses stage_load_inventory_plan(..., false)
// to attempt that provisioning before buffer allocation, under lifecycle guards.
// A plan the VRAM arena's zones cannot hold is logged as an ERROR and nothing is
// planned; this entry and the early one below return no result, only the stage does.
// The stage's other plan refusals (a lazy-table refusal, a cross-card expert plan with no peer path between the
// cards) are not asked on this entry, and the model loader does not use it: only tests call it directly.
GGML_BACKEND_API void ggml_backend_sycl_set_tensor_inventory(ggml_backend_t                            backend,
                                                             const struct ggml_sycl_tensor_inventory * inventory);

// Compute the placement plan EARLY — before per-tensor create_tensor calls.
// Allows create_tensor's per-tensor buft selection to consult the plan.
// Skips late-only side effects (layer-streaming setup, host-pinned pre-allocate)
// that depend on state populated by create_tensor; those still run when
// ggml_backend_sycl_set_tensor_inventory is called later.  Idempotent.
// The stage's other plan refusals (a lazy-table refusal, a cross-card expert plan with no peer path between the
// cards) are not asked on this entry. The model loader reaches it only through
// ggml_backend_sycl_stage_load_inventory_plan(..., true), which asks them once every device has planned; only tests
// call it directly.
GGML_BACKEND_API void ggml_backend_sycl_compute_placement_plan_early(
    ggml_backend_t                            backend,
    const struct ggml_sycl_tensor_inventory * inventory);

// Sentinel returned by ggml_backend_sycl_planned_target_device when no plan
// applies to the queried tensor (no plan computed, or no entry for the name).
// Distinct from -1 which is a valid "host" placement.
#define GGML_SYCL_PLANNED_NO_PLAN INT_MIN

// Query the planned target device for a weight tensor by name.
//   - GGML_SYCL_PLANNED_NO_PLAN: no plan applies (caller should fall through
//     to the default buft selection).
//   - -1: planned for host (CPU/host-pinned).
//   - >= 0: planned for SYCL device with that index.
//
// Looks up against the dense-weight index of the active placement_plan.  MoE
// expert entries are not name-indexed and are not returned by this query;
// they continue to use the per-expert dispatch path.
GGML_BACKEND_API int ggml_backend_sycl_planned_target_device(const char * tensor_name);

// The host backing a weight is planned with (design 5efe §4.4); the values mirror the planner's.
enum ggml_sycl_host_backing {
    GGML_SYCL_HOST_BACKING_PINNED      = 0,  // a copy in the cache's pinned host pool
    GGML_SYCL_HOST_BACKING_FILE_MAPPED = 1,  // served from the model file's mapping
    GGML_SYCL_HOST_BACKING_HOST_CPU    = 2,  // a copy in a cache-owned pageable host allocation
    GGML_SYCL_HOST_BACKING_CPU_OWNED   = 3,  // a copy ggml-cpu makes in a buffer of its own (repacked)
};

// The backing the loader binds a weight's buffer type from (design 5efe §4.3), read from the bound load's staged plan,
// which holds the load's fact: the plan's dense entry for a name-indexed weight, otherwise the transaction default
// (FILE_MAPPED when the load maps files, PINNED when it does not). tensor_name NULL asks for that default alone, which
// is how the loader reads the fact. PINNED when no plan is staged for the bound load.
GGML_BACKEND_API enum ggml_sycl_host_backing ggml_backend_sycl_planned_host_backing(const char * tensor_name);

// Set the placement envelope (snapshot of llama_model_params capacity inputs)
// for this backend.  Must be called at model load alongside set_tensor_inventory.
// The setter copies into a file-static; the caller's struct does not need to
// outlive the call.  Passing NULL clears the envelope (planner falls back to
// inventory-derived sizing).
GGML_BACKEND_API void ggml_backend_sycl_set_placement_envelope(ggml_backend_t                              backend,
                                                               const struct ggml_sycl_placement_envelope * envelope);

// Update the planner metadata with the runtime context shape for the current
// inference context. This does not retroactively re-place already loaded
// weights, but it lets KV/runtime consumers size cache/control allocations from
// the active context instead of the model's training context.
//
// llama.cpp-oyfl: flash_attn_enabled is the caller's cparams.flash_attn,
// not the raw llama_flash_attn_type -- but at the constructor's own call
// (llama_context::llama_context, llama-context.cpp) an AUTO
// llama_flash_attn_type has not been resolved yet and cparams.flash_attn
// reads an optimistic `true` (see its init, same file): "not yet known to
// be off" and "known to be on" are indistinguishable at that point, and
// the guard is written to skip on true, so this call correctly does
// nothing for an AUTO context until it resolves. That resolution and the
// narrow re-check that follows it (ggml_backend_sycl_recheck_runtime
// _context_flash_attn() below) are what actually evaluate an AUTO context
// that turns out to resolve OFF. When flash_attn_enabled is false here (a
// context whose flash attention is definitely off already), this also
// checks whether the non-flash-attention batched mul_mat path's
// scratch demand at (n_ctx, n_ubatch) fits the SCRATCH zone the arena
// already reserved, and
// refuses the update (logging the size arithmetic, same style as the KV
// budget refusal) instead of leaving a shape that would abort mid-prefill.
// This predicate is EMPIRICAL, not a modeled worst case: measured on both
// discrete cards, any demand above the zone aborts regardless of how much
// VRAM is free outside the fixed arena (a ~2-4 GB outside-arena consumer
// specific to this path is unexplained and tracked separately,
// llama.cpp-k1ev) -- an earlier revision of this comment described a
// live-free-VRAM predicate that hardware measurement falsified; do not
// reintroduce it without first closing k1ev.
// llama.cpp-3aos: kv_unified -- see ggml_backend_sycl_set_runtime_context_for_model()'s
// declaration for the full rationale. This entry point has two real
// callers, both internal to ggml-sycl.cpp: ggml_backend_sycl_set_runtime_context_for_model()
// (which forwards its own caller's real kv_unified), and the legacy
// ggml_backend_sycl_set_runtime_n_ctx() (which, like its own n_seq_max=1,
// passes false -- it has no way to learn a real kv_unified either).
// llama.cpp-uajm: swa_full -- see ggml_backend_sycl_set_runtime_context_for_model()'s
// declaration; threaded exactly like kv_unified, and the legacy entry point
// passes false for it too (common's default, the pre-existing behaviour).
GGML_BACKEND_API void ggml_backend_sycl_set_runtime_context(ggml_backend_t backend,
                                                            uint32_t       n_ctx,
                                                            uint32_t       n_ubatch,
                                                            uint32_t       n_seq_max,
                                                            bool           kv_unified,
                                                            bool           swa_full,
                                                            bool           flash_attn_enabled);

// llama.cpp-tsfl (round 1 F10; round 4 Q1/Q6): per-device count of
// SUCCESSFUL host-pinned fallbacks for any of the buffer types whose
// alloc_buffer is, or delegates to,
// ggml_backend_sycl_buffer_type_alloc_buffer() (ggml-sycl.cpp) -- the name
// is kept from the plan's own Task 4b read,
// which cares specifically about compute buffers, but is not limited to
// them. Exactly two sites increment it, both only once a
// SUCCESSFUL host-pinned landing is confirmed, never merely attempted: (1)
// a single allocation exceeding the safe device-alloc limit, forced
// host-pinned and counted once that forced attempt lands; and (2) a device
// allocation that failed and was RETRIED host-pinned, counted only once
// that retry itself succeeds -- in both cases, an attempt that also fails
// falls through to the allocation-failure ERROR and is not a "fallback".
// NOT counted: the !vram_arena_enabled() < 512 MB headroom branch (dead in
// this fork's default arena-on configuration), the silent
// must_device=false routing that lets the unified cache choose VRAM or
// host-pinned on its own, or the is_kv_buft branch that routes a KV
// allocation to effective_mem_type=GGML_SYCL_MEM_HOST when it does not fit
// zone_available(KV) (ggml-sycl.cpp) -- none of the three logs or
// increments this counter, so a zero reading does not prove every compute
// buffer or KV allocation actually stayed on the device. This is a DELTA,
// not a lifetime total, and the reset is PER-DEVICE: the runtime-context
// transaction resets only ctx->device's own counter to 0 on its own
// successful completion (after the plan has been published), so on a
// multi-device plan every OTHER device's counter is left as a lifetime
// total until that device's own runtime-context transaction succeeds --
// a caller reading it sees "fallbacks since the last successful
// runtime-context transaction FOR THIS DEVICE". Returns 0 for an
// out-of-range device.
GGML_BACKEND_API uint64_t ggml_backend_sycl_compute_buffer_host_fallbacks(int device);

// llama.cpp-kpjw: whether `backend`'s context still fits the card once the compute buffers of a rung exist, asked of
// the SAME function the runtime-context transaction (its worst-case bound) asks: the plan at the rung, the rung's
// own recorded largest compute-buffer request, the KV room net of what is pending, and the cache's ledger of free
// memory with the rung's own buffers credited back. False only when the compute buffers the planned dense scratch's
// hold keeps out of the RUNTIME zone would push the device under the driver headroom the arena expects outside
// itself (a rung that would exhaust the card at its first graph). True for a null/foreign backend, when no plan
// holds anything back, and on a card that was short anyway. The auto-ubatch trial
// (llama_context::sycl_select_auto_ubatch) calls it after a candidate's sched_reserve() returned, when every buffer of
// the rung exists, and the context constructor calls it after ITS reserve when no ladder made it (a pinned -ub).
// `n_ubatch` is the shape the reserve ran at. When it returns false and `largest_ub` is non-null, `*largest_ub` is
// the largest n_ubatch (a power of two) the same function accepts, or 0 when none is known to fit; it is 0 whenever
// this returns true. It is not a pure function of the configuration and the request: it reads the live free memory
// and the cache's ledger, whose baseline is taken at the first fit after a publish, and it writes that baseline and
// nothing else. A rung nobody measured is judged from the measured ones scaled, so the -ub it names is an estimate.
GGML_BACKEND_API bool ggml_backend_sycl_planned_hold_spill_fits(ggml_backend_t backend,
                                                                uint32_t       n_ubatch,
                                                                uint32_t *     largest_ub);

// llama.cpp-wr5u: whether the KV zone of `backend`'s device still holds the room the published plan keeps for a draft
// model, once the compute buffers of a micro-batch are placed: a buffer the RUNTIME zone cannot hold spills into the KV
// zone, where that room is. True when no draft is announced, and for a null or foreign backend. The auto-ubatch trial
// asks it for a rung above the default, after that rung's sched_reserve() returned; a refusal is logged at INFO.
GGML_BACKEND_API bool ggml_backend_sycl_planned_draft_room_fits(ggml_backend_t backend);

// llama.cpp-mmi1: the by-name text for a context refused because a scheduler compute buffer fit no tier of a SYCL
// device. Writes it into `out` (NUL-terminated, truncated to `out_size`) and returns its length. It names the buffer,
// the room each tier had, the largest -ub that fits (the kpjw hold-spill fit's machinery, an estimate) and the
// GGML_SYCL_VRAM_BUDGET_PCT that would free enough outside the arena (from the budget authority); never a smaller -c.
// Returns 0, and writes an empty string, when the allocator recorded no refused compute buffer since the last
// runtime-context publish, or the backend is not a SYCL one. It consumes the record. `n_ubatch` is the shape the
// refused reserve ran at. A SYCL DSO that predates the entry exports nothing and the caller says nothing extra.
GGML_BACKEND_API size_t ggml_backend_sycl_compute_refusal_advice(ggml_backend_t backend,
                                                                 uint32_t       n_ubatch,
                                                                 char *         out,
                                                                 size_t         out_size);

// llama.cpp-kpjw: re-reads the KV room the owner's hold epoch is judged with, from the zone with the context's KV in
// place. A pinned -ub publishes once, before the memory module (the KV cache, the recurrent state) exists, so the
// room its epoch began with predates both; the constructor calls this once they exist and before it reserves the
// compute buffers. A no-op for a null or foreign backend, and before the first publish.
GGML_BACKEND_API void ggml_backend_sycl_planned_hold_epoch_refresh(ggml_backend_t backend);

// llama.cpp-kpjw (kpjw-g7): open (`enter` true) or close (false) a scheduler compute scope on the calling thread.
// A buffer-type allocation made inside it is positively a scheduler compute buffer: it asks for the KV-zone-first
// placement and is counted by the hold-spill record. The llama context wraps ggml_backend_sched_reserve and
// ggml_backend_sched_alloc_graph in one (the llama context, through llama_context::sched_reserve_graph and
// sched_alloc_graph, which every allocation on its scheduler goes through, the K-shift graph included; the multimodal
// projector's scheduler opens the same scope). Allocations outside it (weights, the recurrent state, an adapter) are
// not compute buffers, however late they are made. Scopes nest; a close with none open is ignored. Changes only a
// thread-local depth.
GGML_BACKEND_API void ggml_backend_sycl_compute_alloc_scope(bool enter);

// llama.cpp-9gah: brackets the allocation of the device next-n rows (h_nextn_dev, the target context of a load that
// announces an MTP head). A load reserves RUNTIME room for them (ggml_backend_sycl_load_reserve_compute_term's
// nextn_bytes) and the backend keeps it from other requests; the buffer allocated inside this scope takes that room.
// Scopes nest; a close with none open is ignored. Changes only a thread-local depth.
GGML_BACKEND_API void ggml_backend_sycl_planned_nextn_alloc_scope(bool enter);

// llama.cpp-nphx: whether the SYCL auto micro-batch selection trial
// (llama_context::sycl_select_auto_ubatch(), llama.cpp-xojq Task 4b) is
// enabled -- GGML_SYCL_AUTO_UBATCH, default ON.
GGML_BACKEND_API bool ggml_backend_sycl_auto_ubatch_enabled(void);

// llama.cpp-7n6n (wires nphx Task 5): the persisted auto n_ubatch tuning
// cache -- a small on-disk store at
// ~/.cache/llama.cpp/sycl-tuning/<sanitized device name>-ubatch.json (see
// tuning-cache-io.hpp's "Ubatch Cache Entry (v2)" section for the format)
// that lets a repeat start of the SAME device+model+context shape skip
// sycl_select_auto_ubatch()'s ladder entirely. `devices[0..n_devices)` are
// the logical SYCL device indices (ggml_sycl_info().devices[]) of every SYCL
// backend the context has, in order; the entry is filed under devices[0].
// The backend extends that list with any GPU the scheduler hides but the
// placement planner may still use (a level_zero:0,1 run without
// GGML_SYCL_SPLIT_RATIO/TENSOR_SPLIT exposes only device 0, yet places
// layers and KV on device 1), and keys each participating device's name,
// driver version, VRAM budget percentage and external headroom. None of
// those are passed in, so callers never duplicate that lookup; keying on the
// context's own backends alone made such a split and its first card alone
// share one entry. `model_name`/`model_size`/`model_hash` identify the
// exact set of loaded tensors (GGUF general.name, llama_model::size()'s
// total tensor bytes, and a cheap FNV-1a hash over each tensor's (name,
// byte size)) -- the same model file copied elsewhere hits; a re-quantised
// file changes tensor byte sizes and so misses. `n_seq_max`/`type_k`/
// `type_v` round out the shapes that can change which
// ladder candidates fit without changing anything the rest of the key
// tracks. `kv_unified` (llama.cpp-3aos) is
// cparams.kv_unified -- once KV sizing depends on it (see
// kv_layer_bytes_for_kind(), unified-cache.hpp), two contexts differing
// only in that flag need different auto n_ubatch candidates, so they must
// not share one cache entry either. `swa_full` (llama.cpp-uajm) is
// llama_context_params::swa_full for the same reason: with it true every
// SWA layer is sized as a FULL layer, so a CLI run (common's default,
// false) and a raw-API context (llama_context_default_params()'s true)
// have different KV demand. All pointer fields are borrowed: valid
// only for the duration of the call, never retained.
//
// The struct carries no size or version field, so the two entry points that
// take it carry its LAYOUT version as a suffix (_layout1; the unsuffixed
// names took the earlier single-device layout). A libllama and a
// libggml-sycl built against different layouts then fail to resolve the
// symbol -- a GGML_BACKEND_DL caller sees no cache accessor and runs the
// ladder -- instead of misreading the struct. This is independent of the
// on-disk CACHE_VERSION. The layout is pinned by static_asserts next to the
// accessors in ggml/src/ggml-sycl/ubatch-tuning-cache.cpp: when one fires,
// bump the suffix on both entry points and update the asserts.
struct ggml_sycl_ubatch_cache_key {
    const int *  devices;
    uint32_t     n_devices;
    const char * model_name;
    uint64_t     model_size;
    uint64_t     model_hash;
    uint32_t     n_ctx;
    uint32_t     n_batch;
    bool         flash_attn;
    uint32_t     n_seq_max;
    int32_t      type_k;
    int32_t      type_v;
    bool         kv_unified;
    bool         swa_full;
};

// Whether the persisted auto n_ubatch cache is enabled -- GGML_SYCL_TUNING_CACHE,
// default ON. "0" disables BOTH lookup and store below (every call then
// returns false without touching the filesystem); any other non-empty value
// is treated as enabled, with one WARN.
GGML_BACKEND_API bool ggml_backend_sycl_ubatch_cache_enabled(void);

// Resolve the on-disk path `device`'s cache file would use (honours
// GGML_SYCL_TUNING_CACHE_DIR; falls back to XDG per tuning-cache-io.hpp's
// get_cache_dir()), for diagnostics -- resolved unconditionally, even when
// the cache is disabled, so a WARN can still name where it would have
// written. Returns false (buf left untouched) for an out-of-range device or
// when `path` would not fit in `buf_size` bytes including the terminating
// NUL (this used to truncate silently).
GGML_BACKEND_API bool ggml_backend_sycl_ubatch_cache_path(int device, char * buf, size_t buf_size);

// Look up a previously-persisted auto n_ubatch for this exact key, along
// with the REASON it was stored with, copied into `reason_buf` and
// truncated to fit `reason_buf_size` including the terminating NUL
// (unlike `ggml_backend_sycl_ubatch_cache_path()`, which refuses instead:
// a truncated reason fails safe to non-terminal, a truncated path would
// not); `reason_buf`/`reason_buf_size` may be null/0 to skip it. The caller uses
// the reason to tell a TERMINAL outcome ("ladder exhausted", "MoE GPU
// routing ceiling") from one that merely lost a transient race, and decides
// from that whether to trust the cached value outright or resume searching
// above it. Returns false (leaving *n_ubatch and reason_buf untouched) on a
// cache miss, a disabled cache, an empty or out-of-range device list, or an
// unreadable/corrupt/wrong-version file -- the caller's ladder trial
// tolerates every one of those identically (a cold cache), so this never
// throws and never distinguishes them.
GGML_BACKEND_API bool ggml_backend_sycl_ubatch_cache_lookup_layout1(const struct ggml_sycl_ubatch_cache_key * key,
                                                                    uint32_t *                                n_ubatch,
                                                                    char * reason_buf,
                                                                    size_t reason_buf_size);

// Persist the chosen n_ubatch for this exact key (atomic write; see
// tuning-cache-io.hpp). `reason` is recorded verbatim -- llama.cpp-7n6n
// made the only caller (llama_context::sycl_select_auto_ubatch()) pass
// its OWN actual stop reason here (one of the stop reasons that
// function documents), not a fixed "ladder" literal: doing so is what lets
// a future lookup on this entry (above) tell a terminal outcome from a
// transient one. That caller never passes "cached" (a hit that produces an
// unchanged outcome does not re-store at all) or "transaction busy"/"not
// the published model" (pure races it explicitly skips storing). Returns
// false (never throws) on a disabled cache, an empty or out-of-range device
// list, or a write failure -- the caller logs one WARN and continues; a
// failed store never blocks inference.
GGML_BACKEND_API bool ggml_backend_sycl_ubatch_cache_store_layout1(const struct ggml_sycl_ubatch_cache_key * key,
                                                                   uint32_t                                  n_ubatch,
                                                                   const char *                              reason);

// llama.cpp-36j0: the MoE executor's probed per-device rates (host-to-device GB/s, on-device AOS->SOA reorder GB/s,
// and the device expert GFLOP/s per ggml type: types[i] has dev_gflops[i], for i < n_types), persisted in the tuning
// cache next to the ubatch choice (tuning-cache-io.hpp's MoeExecRatesEntry). This struct crosses the backend's
// dlopen boundary, so its layout is pinned by static_asserts in ggml/src/ggml-sycl/ubatch-tuning-cache.cpp.
// GGML_TYPE_COUNT is part of the layout and there is no capacity field: lookup writes sizeof(record) bytes, so a
// frontend built against a different GGML_TYPE_COUNT than the backend would be overrun.
// Field meaning (llama.cpp-kp1l): h2d_gbps is always finite and positive in a record lookup returns, and store refuses
// one that is not. reorder_gbps is finite and not negative; it is stored for format stability and read by nothing,
// since the ring reorders nothing and the executor prices no reorder. dev_gflops[i] is the slot for a measured device
// GEMM rate of types[i]; no probe writes it yet, and a type without an entry takes its seed.
struct ggml_sycl_moe_exec_rates_record {
    double   h2d_gbps;
    double   reorder_gbps;  // stored for format stability, read by nothing
    uint32_t n_types;
    int32_t  types[GGML_TYPE_COUNT];
    double   dev_gflops[GGML_TYPE_COUNT];
};

// Look up `device`'s persisted rates for its current driver. Returns false (leaving *out untouched) on a miss, a
// disabled cache (GGML_SYCL_TUNING_CACHE=0), an out-of-range device, or an unreadable or wrong-version file.
GGML_BACKEND_API bool ggml_backend_sycl_moe_exec_rates_lookup(int device, struct ggml_sycl_moe_exec_rates_record * out);

// Persist `rec` for `device` and its current driver (atomic write), replacing that driver's earlier entry. Returns
// false on a disabled cache, an out-of-range device, a null or malformed record, or a write failure; never throws.
GGML_BACKEND_API bool ggml_backend_sycl_moe_exec_rates_store(int                                            device,
                                                             const struct ggml_sycl_moe_exec_rates_record * rec);

// Provide the actual layer membership for the next KV buffer allocation on a
// SYCL device. llama_kv_cache may create multiple same-sized KV buffers for
// heterogeneous attention (for example non-SWA and SWA layers); the SYCL
// unified-cache planner uses this mask instead of inferring membership from
// byte size.
//
// The staged mask is correlated with the model load that staged it, so a mask
// left behind by an aborted or skipped allocation can never be applied to a
// different model. Returns a handoff id (0 if nothing was staged) to be passed
// to ggml_backend_sycl_cancel_kv_layer_mask_from_dev once the allocation window
// closes; the caller is expected to cancel unconditionally, since a mask that
// survives its own allocation is orphaned whatever the outcome was.
GGML_BACKEND_API uint64_t ggml_backend_sycl_push_kv_layer_mask_from_dev(ggml_backend_dev_t dev,
                                                                        const uint8_t *    layer_mask,
                                                                        uint32_t           layer_count);

// Drop a mask staged by ggml_backend_sycl_push_kv_layer_mask_from_dev that was
// never consumed. A no-op when the allocation already consumed it.
GGML_BACKEND_API void ggml_backend_sycl_cancel_kv_layer_mask_from_dev(ggml_backend_dev_t dev, uint64_t handoff_id);

// Backward-compatible helper for callers that only know n_ctx.
GGML_BACKEND_API void ggml_backend_sycl_set_runtime_n_ctx(ggml_backend_t backend, uint32_t n_ctx);

// Report actual tiered placement for the model currently being loaded/loaded.
// Returns true only when its completed placement_plan has host_bytes > 0.
// This is separate from unified-cache availability and resets at each outer
// model-load boundary.
GGML_BACKEND_API bool ggml_backend_sycl_is_tiered_enabled(ggml_backend_t backend);

// ggml_backend_sycl_model_exceeds_vram removed — unified non-blocking cache
// handles all model sizes without model-size branching.

// Get VRAM budget available for weights (budget minus runtime reservations).
// Returns 0 if backend is NULL or cache is not initialized.
GGML_BACKEND_API size_t ggml_backend_sycl_get_vram_budget(ggml_backend_t backend);

// Get free margin in bytes after weights + runtime allocations.
// Returns 0 if budget is exceeded. Used by llama_params_fit.
GGML_BACKEND_API size_t ggml_backend_sycl_get_vram_margin(ggml_backend_t backend);

// Check whether the unified tensor cache/dispatch gate is enabled. This is a
// cache-capability query, independent of the current model's planner placement.
GGML_BACKEND_API bool ggml_backend_sycl_has_tensor_cache(ggml_backend_t backend);

// Feed actual compute buffer sizes (from ggml_backend_sched_get_buffer_size) back to
// the unified cache zone planner.  Call once per context, after graph_reserve() completes
// and backend_buf_exp_size[] has been populated, but BEFORE the first graph_compute call.
// VRAM arena zones are a fixed pre-allocated block — they cannot grow after creation.
// This function pre-sizes the compute arena using the true scheduler-derived sizes,
// replacing the heuristic defaults set at model load time: it updates the VRAM compute
// arena reservation with the actual scheduler requirement. It does not grow the host
// pinned SCRATCH zone; ggml_backend_sycl_notify_host_buffer_sizes does that.
// sizes[i] is the compute buffer size for backend i; n_sizes is the length of sizes[].
// NULL sizes or n_sizes == 0 is a no-op.
GGML_BACKEND_API void ggml_backend_sycl_notify_compute_buffer_sizes(ggml_backend_t backend,
                                                                    const size_t * sizes,
                                                                    int            n_sizes);

// Records one llama_context's host buffer demand and grows the host pinned SCRATCH zone to
// cover it. Returns false if the zone could not grow to cover it, or if backend is not a SYCL
// backend (which is refused with a WARN before anything else is read). The demand replaces the
// context's previous one; the zone is the device of the host buffer type of backend's device.
// Scalars only, so no struct crosses the dlopen boundary; look it up by name through the
// registry's proc address.
// Proc name: "ggml_backend_sycl_notify_host_buffer_sizes".
GGML_BACKEND_API bool ggml_backend_sycl_notify_host_buffer_sizes(ggml_backend_t backend,
                                                                 size_t         host_compute_bytes,
                                                                 size_t         host_output_bytes);

// The host holder plan: the attention host staging slots and the CPU-expert pools, sized from
// the reserve graphs. begin clears the pending plan of every SYCL backend in sched; plan walks
// one graph while sched's split is live (after ggml_backend_sched_reserve_size, before the next
// reserve) and merges its figures into the pending plans as a maximum; commit makes backend's
// pending plan its committed one, which re-sizes the slots and the pools of its device. It also
// marks backend's SCRATCH demand: the next notify through backend carries the allocated size,
// and its demand line prints the measured and allocated figures. The SYCL side keeps neither
// sched nor graph past the call. Look each up by name through the registry's proc address.
// Proc name: "ggml_backend_sycl_begin_host_holders".
GGML_BACKEND_API void ggml_backend_sycl_begin_host_holders(ggml_backend_sched_t sched);
// Proc name: "ggml_backend_sycl_plan_host_holders".
GGML_BACKEND_API bool ggml_backend_sycl_plan_host_holders(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
// Proc name: "ggml_backend_sycl_commit_host_holders".
GGML_BACKEND_API bool ggml_backend_sycl_commit_host_holders(ggml_backend_t backend);

// The host SCRATCH transaction of one llama_context (§4.4, §M75), made on the backend the notify is made through.
// While a transaction is open, every chunk the host SCRATCH zone grows for it is recorded in it. OPEN opens the
// auto-n_ubatch trial's transaction; MARK opens the reserve's own one when none is open and records its chunk count;
// RETURN_TO_MARK returns the chunks grown since the mark and keeps the transaction open; KEEP closes it, its chunks
// becoming ordinary capacity; RETURN closes it, drops the context's demand and returns its chunks, each released at
// once when empty and otherwise at the context's next begin or its end. `n_ubatch` is recorded by the OPEN, or by the
// MARK that opens the transaction, and the kept|returned witness prints that recorded value; the value passed with
// KEEP, RETURN or RETURN_TO_MARK is ignored. Returns false for a non-SYCL backend or an unknown op. `op` is a plain
// int, and every argument a scalar, so no enum or struct crosses the dlopen boundary; look it up by name through the
// registry's proc address.
#define GGML_SYCL_HOST_SCRATCH_TRIAL_OPEN           0
#define GGML_SYCL_HOST_SCRATCH_TRIAL_KEEP           1
#define GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN         2
#define GGML_SYCL_HOST_SCRATCH_TRIAL_MARK           3
#define GGML_SYCL_HOST_SCRATCH_TRIAL_RETURN_TO_MARK 4
// Proc name: "ggml_backend_sycl_host_scratch_trial".
GGML_BACKEND_API bool ggml_backend_sycl_host_scratch_trial(ggml_backend_t backend, int op, uint32_t n_ubatch);

// Get cache hit/miss statistics (stub — returns zeros).
// hits/misses may be NULL if caller doesn't need that stat.
GGML_BACKEND_API void ggml_backend_sycl_get_cache_stats(ggml_backend_t backend, uint64_t * hits, uint64_t * misses);

// Get a stable cache identity for a weight tensor on the specified device.
GGML_BACKEND_API struct ggml_sycl_cache_id ggml_backend_sycl_get_weight_cache_key(const struct ggml_tensor * tensor,
                                                                                  int                        device);

// Get a cache identity for ANY tensor (weight or non-weight) on the specified device.
// Uses data pointer as unique identifier for non-GGUF tensors. Suitable for caching
// mmap'd non-weight tensors like MoE ids, get_rows indices, etc.
GGML_BACKEND_API struct ggml_sycl_cache_id ggml_backend_sycl_get_tensor_cache_key(const struct ggml_tensor * tensor,
                                                                                  int                        device);

GGML_BACKEND_API void ggml_backend_sycl_print_sycl_devices(void);
GGML_BACKEND_API void ggml_backend_sycl_get_gpu_list(int * id_list, int max_len);
GGML_BACKEND_API void ggml_backend_sycl_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API int  ggml_backend_sycl_get_device_count(void);
GGML_BACKEND_API void ggml_backend_sycl_get_device_memory(int device, size_t * free, size_t * total);

// Whether the cross-card expert path is requested: two or more GPUs and GGML_SYCL_MOE_MULTI_GPU set non-zero.
// Off by default: the cards have no peer path. When true, the backend dispatches expert work to secondary
// GPUs itself, and those GPUs are not exposed to the backend scheduler.
GGML_BACKEND_API bool ggml_backend_sycl_moe_multi_gpu_requested(void);
// Whether the placement plan spans every physical GPU for a model with or without experts. A model without
// experts gets the two-card plan whenever two GPUs are visible; one with experts only on the request above.
GGML_BACKEND_API bool ggml_backend_sycl_multi_device_plan_requested(bool has_experts);
GGML_BACKEND_API void ggml_backend_sycl_set_debug(int level);

// Device-to-host memcpy using the SYCL backend queue for the tensor's buffer.
// This avoids mixing queues/contexts in tests.
GGML_BACKEND_API void ggml_backend_sycl_memcpy_d2h(const struct ggml_tensor * tensor, void * dst, size_t size);

// SYCL doesn't support registering host memory, keep here for reference
// GGML_BACKEND_API bool ggml_backend_sycl_register_host_buffer(void * buffer, size_t size);
// GGML_BACKEND_API void ggml_backend_sycl_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_sycl_reg(void);

// Pipeline parallelism (vLLM-style layer split with chunked prefill)
// Initialize PP with specified devices and layer count. layers_per_stage can be NULL for even distribution.
GGML_BACKEND_API void ggml_backend_sycl_pp_init(const int * device_ids,
                                                int         n_devices,
                                                int         total_layers,
                                                const int * layers_per_stage);

// Clean up PP resources
GGML_BACKEND_API void ggml_backend_sycl_pp_free(void);

// Check if PP is enabled
GGML_BACKEND_API bool ggml_backend_sycl_pp_enabled(void);

// Get number of PP stages
GGML_BACKEND_API int ggml_backend_sycl_pp_num_stages(void);

// Get device ID for a given layer
GGML_BACKEND_API int ggml_backend_sycl_pp_get_device_for_layer(int layer);

// Set chunked prefill configuration
GGML_BACKEND_API void ggml_backend_sycl_pp_set_chunked_prefill(int32_t chunk_size, bool enabled);

// ===========================================================================
// GPU Sampling API (Multi-step decode support)
// These functions run sampling entirely on GPU, avoiding CPU sync overhead
// ===========================================================================

// GPU sampler handle (opaque pointer)
typedef struct ggml_sycl_sampler * ggml_sycl_sampler_t;

// Create a GPU sampler for the given backend
// n_vocab: vocabulary size (determines work buffer sizes)
// seed: RNG seed for probabilistic sampling
GGML_BACKEND_API ggml_sycl_sampler_t ggml_backend_sycl_sampler_create(ggml_backend_t backend,
                                                                      int            n_vocab,
                                                                      uint32_t       seed);

// Free GPU sampler resources
GGML_BACKEND_API void ggml_backend_sycl_sampler_free(ggml_sycl_sampler_t sampler);

// Sample a token from logits tensor on GPU
// logits_tensor: must be a SYCL tensor of shape [n_batch, n_vocab]
// temp: temperature (0 = greedy, 1 = no scaling)
// Returns: sampled token ID
GGML_BACKEND_API int32_t ggml_backend_sycl_sample_token(ggml_sycl_sampler_t sampler,
                                                        ggml_tensor *       logits_tensor,
                                                        float               temp);

// Sample from a specific index in a batched logits tensor
// logits_tensor: SYCL tensor of shape [n_batch, n_vocab]
// idx: batch index to sample from (0 to n_batch-1)
// temp: temperature (0 = greedy, 1 = no scaling)
// Returns: sampled token ID
GGML_BACKEND_API int32_t ggml_backend_sycl_sample_token_idx(ggml_sycl_sampler_t sampler,
                                                            ggml_tensor *       logits_tensor,
                                                            int                 idx,
                                                            float               temp);

// Sample from a specific index with full sampling parameters
// logits_tensor: SYCL tensor of shape [n_batch, n_vocab]
// idx: batch index to sample from (0 to n_batch-1)
// temp: temperature (0 = greedy, >0 = probabilistic)
// top_k: top-k filtering (0 = disabled)
// top_p: top-p/nucleus filtering (1.0 = disabled)
// min_p: min-p filtering (0.0 = disabled)
// Returns: sampled token ID
GGML_BACKEND_API int32_t ggml_backend_sycl_sample_token_full(ggml_sycl_sampler_t sampler,
                                                             ggml_tensor *       logits_tensor,
                                                             int                 idx,
                                                             float               temp,
                                                             int                 top_k,
                                                             float               top_p,
                                                             float               min_p);

// Async version - submit sampling kernels without waiting
// Use ggml_backend_sycl_sample_token_get() to retrieve result later
GGML_BACKEND_API void ggml_backend_sycl_sample_token_async(ggml_sycl_sampler_t sampler,
                                                           ggml_tensor *       logits_tensor,
                                                           float               temp);

// Get result from async sampling (blocks until complete)
GGML_BACKEND_API int32_t ggml_backend_sycl_sample_token_get(ggml_sycl_sampler_t sampler);

// ===========================================================================
// Multi-step GPU Sampling API
// For generating multiple tokens without CPU sync between steps
// Tokens are stored in a device-side ring buffer
// ===========================================================================

// Reset the token buffer before starting a new multi-step generation
// Call this at the beginning of each multi-step batch
GGML_BACKEND_API void ggml_backend_sycl_sampler_reset_buffer(ggml_sycl_sampler_t sampler);

// Sample a token and store it in the device-side ring buffer
// This does NOT sync to host - use for multi-step decode
// Returns the index in the buffer where the token was written
GGML_BACKEND_API int ggml_backend_sycl_sample_token_to_device(ggml_sycl_sampler_t sampler,
                                                              ggml_tensor *       logits_tensor,
                                                              float               temp);

// Sample a token with full parameters and store in device-side ring buffer
// Supports top-k, top-p, min-p filtering for multi-step decode
// Returns the index in the buffer where the token was written
GGML_BACKEND_API int ggml_backend_sycl_sample_token_to_device_full(ggml_sycl_sampler_t sampler,
                                                                   ggml_tensor *       logits_tensor,
                                                                   float               temp,
                                                                   int                 top_k,
                                                                   float               top_p,
                                                                   float               min_p);

// Get device pointer to token at specific buffer index (for embedding lookup)
// Returns NULL if index is out of range or buffer not allocated
GGML_BACKEND_API int32_t * ggml_backend_sycl_get_sampled_token_ptr(ggml_sycl_sampler_t sampler, int index);

// Get device pointer to the most recently sampled token
// Convenience function for feeding back to next decode step
GGML_BACKEND_API int32_t * ggml_backend_sycl_get_current_token_ptr(ggml_sycl_sampler_t sampler);

// Copy tokens from device buffer to host (sync point)
// tokens: host buffer to receive tokens
// max_tokens: size of host buffer
// Returns: number of tokens copied (min of token_count and max_tokens)
GGML_BACKEND_API int ggml_backend_sycl_get_sampled_tokens(ggml_sycl_sampler_t sampler,
                                                          int32_t *           tokens,
                                                          int                 max_tokens);

// Get the number of tokens currently in the buffer (since last reset)
GGML_BACKEND_API int ggml_backend_sycl_get_token_count(ggml_sycl_sampler_t sampler);

// Get the maximum buffer size (number of tokens that can be stored)
GGML_BACKEND_API int ggml_backend_sycl_get_token_buffer_size(void);

// ===========================================================================
// Speculative Decoding Verification API
// For verifying draft tokens against model logits entirely on GPU
// ===========================================================================

// Verify draft tokens against batched logits from multi-token decode
// all_logits: SYCL tensor of shape [n_outputs, n_vocab] - logits for all batch positions
// draft_tokens: array of draft token IDs [n_draft] (on host)
// n_draft: number of draft tokens to verify
// logits_offset: index into all_logits to start verification (typically 1, since logits[0] is for the base token)
// Returns: number of accepted tokens (longest matching prefix where argmax == draft)
// Note: Compares draft[i] with argmax(logits[logits_offset + i]) for i = 0..n_draft-1
GGML_BACKEND_API int ggml_backend_sycl_verify_speculative(ggml_sycl_sampler_t sampler,
                                                          ggml_tensor *       all_logits,
                                                          const int32_t *     draft_tokens,
                                                          int                 n_draft,
                                                          int                 logits_offset);

// Extended version that also returns the sampled tokens (argmax at each position)
// This is needed for llama-lookup and other speculative decoding tools
// sampled_tokens_out: [n_draft] host array to receive the argmax token at each position
// Returns: number of accepted tokens (same as ggml_backend_sycl_verify_speculative)
GGML_BACKEND_API int ggml_backend_sycl_verify_speculative_with_tokens(ggml_sycl_sampler_t sampler,
                                                                      ggml_tensor *       all_logits,
                                                                      const int32_t *     draft_tokens,
                                                                      int32_t *           sampled_tokens_out,
                                                                      int                 n_draft,
                                                                      int                 logits_offset);

// Version that takes raw GPU pointer - for use with persistent GPU logits buffer
// gpu_logits: GPU pointer to logits data [n_outputs, n_vocab] in row-major order
// n_vocab: vocabulary size (inner dimension)
// n_outputs: number of output positions (outer dimension)
GGML_BACKEND_API int ggml_backend_sycl_verify_speculative_from_ptr(ggml_sycl_sampler_t sampler,
                                                                   const float *       gpu_logits,
                                                                   int                 n_vocab,
                                                                   int                 n_outputs,
                                                                   const int32_t *     draft_tokens,
                                                                   int32_t *           sampled_tokens_out,
                                                                   int                 n_draft,
                                                                   int                 logits_offset);

// Version that takes HOST logits - copies to GPU internally (safest API)
// host_logits: HOST pointer to logits data [n_outputs, n_vocab] in row-major order
// draft_tokens: HOST pointer to draft token IDs [n_draft]
// sampled_tokens_out: HOST pointer to receive sampled tokens [n_draft]
GGML_BACKEND_API int ggml_backend_sycl_verify_speculative_from_host(ggml_sycl_sampler_t sampler,
                                                                    const float *       host_logits,
                                                                    int                 n_vocab,
                                                                    int                 n_outputs,
                                                                    const int32_t *     draft_tokens,
                                                                    int32_t *           sampled_tokens_out,
                                                                    int                 n_draft,
                                                                    int                 logits_offset);

// ===========================================================================
// Device Memory Utilities
// ===========================================================================

// Check if a buffer is a SYCL buffer
GGML_BACKEND_API bool ggml_backend_buffer_is_sycl(ggml_backend_buffer_t buffer);

// Copy data from device memory to a tensor's device memory
// Used for multi-step decode where token IDs are kept on GPU
// src_device_ptr: SYCL device pointer (source)
// tensor: destination tensor (must be on SYCL backend)
// size: number of bytes to copy
GGML_BACKEND_API void ggml_backend_sycl_copy_device_to_tensor(void * src_device_ptr, ggml_tensor * tensor, size_t size);

// Copy data from tensor to GPU buffer with offset (device-to-device)
// Used for multi-ubatch logits accumulation on GPU
// backend: SYCL backend
// src_tensor: source tensor on SYCL backend
// dst_buffer: destination GPU buffer (allocated via ggml_backend_buft_alloc_buffer)
// dst_offset: byte offset into dst_buffer
// size: number of bytes to copy
GGML_BACKEND_API void ggml_backend_sycl_copy_tensor_to_buffer(ggml_backend_t        backend,
                                                              ggml_tensor *         src_tensor,
                                                              ggml_backend_buffer_t dst_buffer,
                                                              size_t                dst_offset,
                                                              size_t                size);

// Synced version: synchronizes compute before copying
// Use this when the tensor data may still be computing asynchronously
GGML_BACKEND_API void ggml_backend_sycl_copy_tensor_to_buffer_sync(ggml_backend_t        backend,
                                                                   ggml_tensor *         src_tensor,
                                                                   ggml_backend_buffer_t dst_buffer,
                                                                   size_t                dst_offset,
                                                                   size_t                size);

// Get device pointer from a SYCL buffer
// Returns the base pointer that can be used for GPU operations
GGML_BACKEND_API void * ggml_backend_sycl_buffer_get_ptr(ggml_backend_buffer_t buffer);

// Async copy from GPU buffer to host memory (device-to-host)
// Used for deferred logits copy to reduce sync overhead
// buffer: source SYCL GPU buffer
// src_ptr: pointer within the buffer (from ggml_backend_buffer_get_base or similar)
// dst: destination host memory
// offset: byte offset in src_ptr
// size: number of bytes to copy
// The copy is async and will complete when ggml_backend_synchronize is called
GGML_BACKEND_API void ggml_backend_sycl_buffer_get_async(ggml_backend_buffer_t buffer,
                                                         const void *          src_ptr,
                                                         void *                dst,
                                                         size_t                offset,
                                                         size_t                size);

// ===========================================================================
// Pending Device Token API (for multi-step GPU decode)
// ===========================================================================

// Set a pending device token to be used by the next decode operation
// The token_ptr must point to device memory containing n_tokens int32_t tokens
// Call this before llama_decode() when using multi-step GPU decode
GGML_BACKEND_API void ggml_backend_sycl_set_pending_device_token(void * token_ptr, size_t n_tokens);

// Clear the pending device token after decode completes
GGML_BACKEND_API void ggml_backend_sycl_clear_pending_device_token(void);

// ===========================================================================
// Continuous Batching API (Multi-sequence GPU Sampling)
// For processing multiple sequences in parallel with all operations on GPU
// ===========================================================================

// Multi-sequence sampler handle (opaque pointer)
typedef struct ggml_sycl_multi_seq_sampler * ggml_sycl_multi_seq_sampler_t;

// Create a multi-sequence GPU sampler
// backend: SYCL backend to use
// max_seqs: maximum number of concurrent sequences (up to 64)
// n_vocab: vocabulary size
// seed: base RNG seed (each sequence gets seed + seq_id)
GGML_BACKEND_API ggml_sycl_multi_seq_sampler_t ggml_backend_sycl_multi_seq_sampler_create(ggml_backend_t backend,
                                                                                          int            max_seqs,
                                                                                          int            n_vocab,
                                                                                          uint32_t       seed);

// Free multi-sequence sampler resources
GGML_BACKEND_API void ggml_backend_sycl_multi_seq_sampler_free(ggml_sycl_multi_seq_sampler_t sampler);

// Add a sequence to the sampler
// seq_id: unique sequence identifier (0 to max_seqs-1)
// temp: temperature for this sequence
// Returns: true if added successfully, false if seq_id out of range or already active
GGML_BACKEND_API bool ggml_backend_sycl_multi_seq_add(ggml_sycl_multi_seq_sampler_t sampler, int seq_id, float temp);

// Remove a sequence from the sampler
// seq_id: sequence to remove
// Returns: true if removed, false if not active
GGML_BACKEND_API bool ggml_backend_sycl_multi_seq_remove(ggml_sycl_multi_seq_sampler_t sampler, int seq_id);

// Update temperature for a sequence
GGML_BACKEND_API void ggml_backend_sycl_multi_seq_set_temp(ggml_sycl_multi_seq_sampler_t sampler,
                                                           int                           seq_id,
                                                           float                         temp);

// Update all sampling parameters for a sequence
// seq_id: sequence identifier
// temp: temperature (0 = greedy)
// top_k: top-k filtering (0 = disabled)
// top_p: nucleus sampling threshold (1.0 = disabled)
// min_p: minimum probability threshold (0.0 = disabled)
GGML_BACKEND_API void ggml_backend_sycl_multi_seq_set_params(ggml_sycl_multi_seq_sampler_t sampler,
                                                             int                           seq_id,
                                                             float                         temp,
                                                             int                           top_k,
                                                             float                         top_p,
                                                             float                         min_p);

// Get number of active sequences
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_get_active_count(ggml_sycl_multi_seq_sampler_t sampler);

// Sample tokens for all active sequences from batched logits
// batched_logits: device pointer to [n_active, n_vocab] float array
//                 rows must be in same order as seq_ids from get_active_seq_ids()
// greedy: if true, use argmax; if false, use probabilistic sampling
// Returns: number of tokens sampled (equals n_active)
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_sample(ggml_sycl_multi_seq_sampler_t sampler,
                                                        float *                       batched_logits,
                                                        bool                          greedy);

// Sample tokens for specific sequences from a logits tensor with batch indices
// logits_base: device pointer to logits tensor base [n_batch, n_vocab]
// seq_ids: array of sequence IDs to sample for
// batch_indices: array of batch indices (logits row for each seq_id)
// n_seqs: number of sequences to sample
// Uses per-sequence parameters (temp, top_k, top_p, min_p) set via set_params()
// Returns: number of tokens sampled
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_sample_indexed(ggml_sycl_multi_seq_sampler_t sampler,
                                                                float *                       logits_base,
                                                                const int *                   seq_ids,
                                                                const int *                   batch_indices,
                                                                int                           n_seqs);

// Get sampled tokens to host
// tokens_out: host buffer to receive tokens [n_active]
// seq_ids_out: optional host buffer to receive corresponding seq_ids [n_active]
// max_tokens: size of output buffers
// Returns: number of tokens copied
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_get_tokens(ggml_sycl_multi_seq_sampler_t sampler,
                                                            int32_t *                     tokens_out,
                                                            int *                         seq_ids_out,
                                                            int                           max_tokens);

// Get device pointer to sampled token for a sequence (for token ring buffer)
// seq_id: sequence ID
// Returns: device pointer to int32_t, or NULL if seq_id not active
GGML_BACKEND_API int32_t * ggml_backend_sycl_multi_seq_get_token_ptr(ggml_sycl_multi_seq_sampler_t sampler, int seq_id);

// Get list of active sequence IDs (for ordering batched logits)
// seq_ids_out: host buffer to receive sequence IDs
// max_seqs: size of output buffer
// Returns: number of active sequences
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_get_active_seq_ids(ggml_sycl_multi_seq_sampler_t sampler,
                                                                    int *                         seq_ids_out,
                                                                    int                           max_seqs);

// Reset token ring buffer for a sequence (call before starting generation)
GGML_BACKEND_API void ggml_backend_sycl_multi_seq_reset_buffer(ggml_sycl_multi_seq_sampler_t sampler, int seq_id);

// Get tokens from ring buffer for a sequence
// seq_id: sequence ID
// tokens_out: host buffer to receive tokens
// max_tokens: size of output buffer
// Returns: number of tokens in buffer
GGML_BACKEND_API int ggml_backend_sycl_multi_seq_get_ring_tokens(ggml_sycl_multi_seq_sampler_t sampler,
                                                                 int                           seq_id,
                                                                 int32_t *                     tokens_out,
                                                                 int                           max_tokens);

// ===========================================================================
// Batched Logits Management
// For extracting logits from batched decode without per-sequence D2H copies
// ===========================================================================

// Extract logits pointer for a specific sequence from batched output
// This returns a device pointer - NO copy is performed
// ctx: llama context (needs access to logits tensor)
// batch_idx: index of sequence in batch (0 to n_tokens-1 for sequences needing logits)
// Returns: device pointer to float[n_vocab], or NULL on error
GGML_BACKEND_API float * ggml_backend_sycl_get_batch_logits_ptr(void * ctx, int batch_idx);

// Get number of sequences with logits in current batch
GGML_BACKEND_API int ggml_backend_sycl_get_batch_logits_count(void * ctx);

// ===========================================================================
// KV Cache Synchronization API
// For multi-ubatch processing where KV cache writes must complete before reads
// ===========================================================================

// Submit a barrier after graph execution and return immediately.
// The barrier ensures all prior commands complete before subsequent ones.
// This is lighter-weight than full queue sync - it just ensures ordering.
// Call this AFTER each ubatch's graph_compute.
GGML_BACKEND_API void ggml_backend_sycl_submit_barrier(ggml_backend_t backend);

// Wait for the previously submitted barrier to complete.
// Call this BEFORE the next ubatch's graph_compute if needed.
// Returns immediately if no barrier was submitted.
GGML_BACKEND_API void ggml_backend_sycl_wait_barrier(ggml_backend_t backend);

// ===========================================================================
// Weight Streaming Control API
// ===========================================================================

// Stable model/load identity. A numeric slot is valid only together with its
// generation; zero IDs and GGML_SYCL_MODEL_SLOT_NONE fail closed.
struct ggml_sycl_model_token {
    uint64_t model_id;
    uint64_t load_txn_id;
    uint32_t slot;
    uint64_t slot_generation;
};

struct ggml_sycl_load_txn { uint64_t id; };

struct ggml_sycl_exec_context_id { uint64_t value; };
struct ggml_sycl_exec_session_id { uint64_t value; };
struct ggml_sycl_exec_session_reset_epoch { uint64_t value; };
struct ggml_sycl_exec_graph_epoch { uint64_t value; };
struct ggml_sycl_exec_invocation_id { uint64_t value; };
struct ggml_sycl_exec_control_host_alloc_batch {
    void *   opaque;
    uint32_t count;
};
struct ggml_sycl_exec_drain_ticket {
    struct ggml_sycl_exec_context_id context_id;
    struct ggml_sycl_exec_session_id session_id;
    struct ggml_sycl_exec_session_reset_epoch reset_epoch;
    uint64_t serial;
    uint32_t extracted_control_host_allocs;
};
struct ggml_sycl_exec_reset_ticket {
    struct ggml_sycl_exec_context_id context_id;
    struct ggml_sycl_exec_session_id session_id;
    struct ggml_sycl_exec_session_reset_epoch expected_reset_epoch;
    uint64_t serial;
};

enum ggml_sycl_execution_result {
    GGML_SYCL_EXECUTION_OK = 0,
    GGML_SYCL_EXECUTION_STALE,
    GGML_SYCL_EXECUTION_MISMATCH,
    GGML_SYCL_EXECUTION_OVERFLOW,
    GGML_SYCL_EXECUTION_DEVICE_BUSY,
    GGML_SYCL_EXECUTION_BUSY,
    GGML_SYCL_EXECUTION_NULL_OUTPUT,
    GGML_SYCL_EXECUTION_FOREIGN_BACKEND,
    GGML_SYCL_EXECUTION_NOT_FOUND,
    GGML_SYCL_EXECUTION_ALLOCATION_FAILURE,
    GGML_SYCL_EXECUTION_INTERNAL_ERROR,
};

enum ggml_sycl_execution_context_state {
    GGML_SYCL_EXECUTION_CONTEXT_OPEN = 0,
    GGML_SYCL_EXECUTION_CONTEXT_DRAINING,
    GGML_SYCL_EXECUTION_CONTEXT_RESETTING,
    GGML_SYCL_EXECUTION_CONTEXT_CLOSED,
};

enum ggml_sycl_execution_session_state {
    GGML_SYCL_EXECUTION_SESSION_IDLE = 0,
    GGML_SYCL_EXECUTION_SESSION_OPEN,
    GGML_SYCL_EXECUTION_SESSION_RESETTING,
    GGML_SYCL_EXECUTION_SESSION_DRAINING,
    GGML_SYCL_EXECUTION_SESSION_CLOSED,
};

enum ggml_sycl_execution_graph_state {
    GGML_SYCL_EXECUTION_GRAPH_IDLE = 0,
    GGML_SYCL_EXECUTION_GRAPH_OPEN,
    GGML_SYCL_EXECUTION_GRAPH_SEALED,
    GGML_SYCL_EXECUTION_GRAPH_COMPLETE,
    GGML_SYCL_EXECUTION_GRAPH_QUARANTINED,
    GGML_SYCL_EXECUTION_GRAPH_RETIRED,
};

enum ggml_sycl_execution_token_root_state {
    GGML_SYCL_EXECUTION_TOKEN_ROOT_OPEN = 0,
    GGML_SYCL_EXECUTION_TOKEN_ROOT_SEALED,
    GGML_SYCL_EXECUTION_TOKEN_ROOT_COMPLETE,
    GGML_SYCL_EXECUTION_TOKEN_ROOT_QUARANTINED,
};

struct ggml_sycl_execution_snapshot {
    struct ggml_sycl_exec_context_id         context_id;
    struct ggml_sycl_exec_session_id         session_id;
    struct ggml_sycl_exec_session_reset_epoch reset_epoch;
    struct ggml_sycl_exec_graph_epoch        graph_epoch;
    struct ggml_sycl_exec_invocation_id      invocation_id;
    struct ggml_sycl_model_token             token_root;
    enum ggml_sycl_execution_context_state   context_state;
    enum ggml_sycl_execution_session_state   session_state;
    enum ggml_sycl_execution_graph_state     graph_state;
    enum ggml_sycl_execution_token_root_state token_root_state;
    uint32_t                                 bound_device_count;
    uint32_t                                 busy_device_count;
};

enum ggml_sycl_lifecycle_result {
    GGML_SYCL_LIFECYCLE_OK = 0,
    GGML_SYCL_LIFECYCLE_NESTED,
    GGML_SYCL_LIFECYCLE_ABORTED,
    GGML_SYCL_LIFECYCLE_OK_ALREADY_DEAD,
    GGML_SYCL_LIFECYCLE_SLOT_EXHAUSTED,
    GGML_SYCL_LIFECYCLE_ID_EXHAUSTED,
    GGML_SYCL_LIFECYCLE_LOAD_BUSY,
    GGML_SYCL_LIFECYCLE_WRONG_TRANSACTION,
    GGML_SYCL_LIFECYCLE_DEPTH_UNDERFLOW,
    GGML_SYCL_LIFECYCLE_DEPTH_OVERFLOW,
    GGML_SYCL_LIFECYCLE_MISSING_SUCCESS,
    GGML_SYCL_LIFECYCLE_POISONED,
    GGML_SYCL_LIFECYCLE_NOT_FOUND,
    GGML_SYCL_LIFECYCLE_STALE_IDENTITY,
    GGML_SYCL_LIFECYCLE_NULL_OUTPUT,
    GGML_SYCL_LIFECYCLE_ALLOCATION_FAILED,
    GGML_SYCL_LIFECYCLE_EFFECT_FAILED,
    GGML_SYCL_LIFECYCLE_BUSY,
    GGML_SYCL_LIFECYCLE_FOREIGN_BACKEND,
    // A deterministic refusal of a runtime plan update (budget or accounting),
    // or of a model load's plan (a lazy table it refused, a cross-card expert
    // plan with no peer path between the cards, or VRAM arena zones that
    // cannot be sized for it while something holds the arena), as
    // opposed to the transient BUSY above. Callers must NOT retry it: the
    // inputs cannot change between attempts, so a retry loop only multiplies
    // the error output. Appended last on purpose -- these values reach users as
    // `result=%d` and are quoted in tickets and logs (BUSY is 17), so inserting
    // mid-enum would silently renumber every recorded value.
    GGML_SYCL_LIFECYCLE_PLAN_REJECTED,
    // Synthesised by a CALLER that resolved no proc address for an entry point
    // the backend predates (see ggml_backend_sycl_set_runtime_context_desc).
    // The backend returns it from one place only: the stub its proc table
    // answers for the staging proc's old name, which refuses a libllama that
    // predates this backend's inventory. Appended last for the same reason.
    GGML_SYCL_LIFECYCLE_UNSUPPORTED,
};

// Registry-resolved static/DL parity entry point. Applies the exact inventory
// and placement envelope to every current SYCL device and stages the same
// immutable load candidate used by direct static calls. It derives the load's
// host-backing fact from the inventory's resolved inputs (design 5efe §4.3)
// and the staged plan holds it.
//
// A plan the backend refuses returns GGML_SYCL_LIFECYCLE_PLAN_REJECTED after
// an ERROR or WARN line that says why, and the stage puts back the per-device
// planned terms the load published; the load's transaction then ends failed.
//
// Exported under this name since the inventory began carrying those inputs.
// The registry answers the old name, ggml_backend_sycl_stage_inventory_plan,
// with a stub that logs why and returns GGML_SYCL_LIFECYCLE_UNSUPPORTED, so a
// libllama built before the inputs is refused by name instead of handing over
// an inventory whose bytes 185-187 it never set.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_stage_load_inventory_plan(
    const struct ggml_sycl_tensor_inventory *   inventory,
    const struct ggml_sycl_placement_envelope * envelope,
    bool                                        early);

// Explicit transaction API. begin reserves slot+generation and both IDs as one
// side-effect-free operation. Nested calls must carry the outer transaction.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_model_load_begin(
    struct ggml_sycl_load_txn * txn);
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_model_load_enter_nested(
    struct ggml_sycl_load_txn txn);
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_model_load_end(
    struct ggml_sycl_load_txn txn, bool explicit_success, struct ggml_sycl_model_token * model);
// Select exact immutable LIVE model authority for explicit A/B/A routing.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_activate_model_plan(
    struct ggml_sycl_model_token model);
// Foundation model-bound runtime update. Context/graph code will call this
// automatically in 1q72; callers currently bind explicitly.
//
// llama.cpp-oyfl: flash_attn_enabled forwards to
// ggml_backend_sycl_set_runtime_context() -- see that declaration's comment.
//
// llama.cpp-3aos: kv_unified mirrors llama_cparams::kv_unified
// (src/llama-context.cpp; default false). It changes how many cells a SWA
// layer's KV cache actually holds: with kv_unified==false (llama-completion/
// llama-bench's default, and llama-server unless overridden) the cache is
// split into n_seq_max independent streams of n_ctx/n_seq_max cells each,
// and EACH stream's SWA window is capped independently (one window and one
// micro-batch, not n_seq_max windows); with kv_unified==true there is one
// stream shared by all n_seq_max sequences, and ITS window scales with
// n_seq_max. See kv_layer_bytes_for_kind() (unified-cache.hpp) for the full
// derivation against src/llama-context.cpp/llama-kv-cache-iswa.cpp.
//
// llama.cpp-uajm: swa_full mirrors llama_context_params::swa_full
// (include/llama.h; llama_context_default_params() sets TRUE, common's
// default is false). With it set, llama_kv_cache_iswa allocates every SWA
// layer at the non-SWA cache's size (n_ctx_seq cells per stream), so the
// plan must size an SWA layer as a FULL layer or the K tensor overflows the
// planned slab at context init ("[KV-REMAP] ERROR: cache_k_l0 overflows
// layer alloc!" on GPT-OSS 20B for any raw-API consumer keeping the
// default). Same derivation reference as kv_unified above.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_set_runtime_context_for_model(
    ggml_backend_t               backend,
    struct ggml_sycl_model_token model,
    uint32_t                     n_ctx,
    uint32_t                     n_ubatch,
    uint32_t                     n_seq_max,
    bool                         kv_unified,
    bool                         swa_full,
    bool                         flash_attn_enabled);

// llama.cpp-tsfl (nphx comment c-wgxn): result of
// ggml_backend_sycl_probe_runtime_context_for_model() below -- a
// NON-PUBLISHING dry run of the same admission logic
// ggml_backend_sycl_set_runtime_context_for_model() uses to decide whether a
// candidate (n_ctx, n_ubatch, n_seq_max, flash_attn_enabled) fits, without
// publishing a new plan or materializing MoE MMID workspaces. `reason` is
// always a static string literal (a moe_mmid_runtime_reason name, or one of
// the probe's own refusal tags) -- never owned by the caller, and never
// NULL.
//
// llama.cpp-tsfl (round 1 F1): the "leaves no planned zone/ring changed"
// guarantee holds whenever `accepted` is true, OR whenever `reason` names a
// CANDIDATE refusal (the fit-or-not decision itself, unmet by this n_ctx/
// n_ubatch) -- both cases roll their own transient PP MoE oneDNN scratch
// ring re-plan back before returning. There are two exceptions; in each
// the ANOMALY line is logged at GGML_LOG_ERROR unconditionally (probe or
// not), even where the refusal the probe then returns still follows the
// probe's INFO policy:
//   1. reason=="probe rollback failed: ring left at candidate size": the
//      probe's OWN rollback attempt (rolling the ring back to the
//      pre-transaction n_ubatch) itself failed, and the ring is left at the
//      candidate size. Names both the candidate and the pre-transaction
//      n_ubatch it could not be restored to (llama.cpp-jumy: raised from
//      GGML_LOG_WARN to GGML_LOG_ERROR to match this policy).
//   2. A candidate refusal whose own internal restore also fails:
//      ggml_sycl_replan_pp_moe_onednn_ring()'s refuse_and_restore() closure
//      re-reserves the OLD ring on any refusal, and that re-reserve can
//      itself fail ("... restore FAILED ...", ggml-sycl.cpp) -- handled
//      (that line logged at GGML_LOG_ERROR), not asserted, but the probe
//      then returns the plain candidate refusal (logged at INFO in probe
//      mode like any candidate refusal) with the ring left unbacked by
//      any physical allocation rather than restored to its pre-candidate
//      state.
struct ggml_sycl_runtime_context_probe {
    bool         accepted;
    bool         would_demote_kv;
    size_t       host_kv_bytes;
    const char * reason;
};

// See ggml_sycl_runtime_context_probe above. `out` must not be NULL; it is
// zero-initialized on entry. Candidate refusals log at GGML_LOG_INFO, not
// the publishing path's GGML_LOG_ERROR, because a probe exists to be tried
// repeatedly and rejected quietly (Task 4b's ascending micro-batch trial).
// Two return values are argument-validation failures rather than a decision
// about the candidate itself: GGML_SYCL_LIFECYCLE_NULL_OUTPUT when `out` is
// NULL, or when `backend`/`backend->context` is NULL or n_ctx==0; and
// GGML_SYCL_LIFECYCLE_FOREIGN_BACKEND when `backend` is not a SYCL backend
// (ggml_backend_is_sycl() false, no device, or registered against a
// different backend registry).
// Refuses with GGML_SYCL_LIFECYCLE_STALE_IDENTITY when `model` does not
// identify the CURRENTLY PUBLISHED plan AT THIS FUNCTION'S OWN ENTRY CHECK
// -- unlike ggml_backend_sycl_set_runtime_context_for_model(), this probe
// does not itself select or publish a different model's plan; it only
// evaluates candidates against whichever plan is already current. The SAME
// condition, detected instead under the transaction's own lock (a race
// between this entry check and that in-lock re-check), returns
// GGML_SYCL_LIFECYCLE_BUSY, not STALE_IDENTITY -- it is a race a caller's
// retry can resolve, unlike the entry check's own refusal.
// GGML_SYCL_LIFECYCLE_BUSY (round 1 F6; round 4 Q3) means this call did not
// take effect and the caller re-attempts it at its NEXT boundary, never by
// waiting in place (llama: the reserve transaction runs again, publish
// included, at the next decode or encode, which returns -2 meanwhile and
// never computes without a published runtime context): a live-update lease
// could not be acquired, the plan changed while
// acquiring the transaction lock, the module mutation guard refused, the
// published plan's identity changed between this probe's entry check and
// the transaction's in-lock re-check (the STALE_IDENTITY-shaped race just
// above), or the PP MoE oneDNN scratch ring's release refused because it is
// still claimed by an in-flight dispatch (llama.cpp-jumy: transient, unlike
// a ring re-plan that refuses because the requested size does not fit,
// which stays PLAN_REJECTED below). It is distinct from
// GGML_SYCL_LIFECYCLE_PLAN_REJECTED, which callers must NOT retry (see that
// enum value's own comment).
// llama.cpp-3aos: kv_unified -- see ggml_backend_sycl_set_runtime_context_for_model()'s
// declaration above for the full rationale. The probe must be given the
// SAME kv_unified the candidate would actually publish with, or its
// accept/reject decision (and would_demote_kv/host_kv_bytes) answers for
// the wrong KV shape. llama.cpp-uajm: the same holds for swa_full.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_probe_runtime_context_for_model(
    ggml_backend_t                           backend,
    struct ggml_sycl_model_token             model,
    uint32_t                                 n_ctx,
    uint32_t                                 n_ubatch,
    uint32_t                                 n_seq_max,
    bool                                     kv_unified,
    bool                                     swa_full,
    bool                                     flash_attn_enabled,
    struct ggml_sycl_runtime_context_probe * out);

// llama.cpp-oyfl: re-evaluates ONLY the non-FA attention scratch guard,
// against the CURRENTLY PUBLISHED plan's shape --
// no KV replan, no MoE MMID reaccount/materialize, no plan republish, no
// BUSY re-attempt. For a caller whose n_ctx/n_ubatch have not changed and only
// flash_attn_enabled has (an AUTO llama_flash_attn_type resolving after
// ggml_backend_sycl_set_runtime_context_for_model()'s own initial call
// above already ran with an unresolved, optimistic `true`): re-running the
// full transaction would touch KV/MMID state that has no reason to change
// and would re-run the same deterministic decision for no benefit.
// GGML_SYCL_LIFECYCLE_STALE_IDENTITY if the model token does not match the
// currently published plan; GGML_SYCL_LIFECYCLE_PLAN_REJECTED if the guard
// refuses (same message and arithmetic as the full transaction's own check).
//
// llama.cpp-rqak: an asymmetry worth knowing before touching either path.
// An explicit -fa 0 context goes through the FULL transaction above, which
// records its real runtime shape via
// unified_cache_set_planned_nonfa_attn_scratch_shape() (and restores the
// previous shape if the guard refuses); an AUTO context that resolves OFF
// goes through THIS narrow re-check instead, which deliberately does not
// record anything (see ggml_sycl_check_nonfa_attn_scratch()'s allow_replan
// parameter in ggml-sycl.cpp). So an AUTO-resolved-OFF context is checked
// against the shape recorded at load time (or by an earlier explicit -fa 0
// context), never its own. This has no practical effect today: the
// plan-time raise this shape feeds is a no-op once weights hold live
// leases (see the "Where this can and cannot help" discussion in
// docs/backend/sycl-memory-design.md).
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_recheck_runtime_context_flash_attn(
    ggml_backend_t               backend,
    struct ggml_sycl_model_token model,
    bool                         flash_attn_enabled);

// ---------------------------------------------------------------------------
// The measured-tenant publish, its coverage query and the load-time late check
// (llama.cpp-moua L4, doc 2.4.2 and 2.4.4); the load's compute term, its record,
// its reservation and the reservation's units; and the load's recurrent-state
// term, its reservation, its record, its late check and the planned-state read
// (llama.cpp-p6i0).  The SYCL reg's get_proc_address answers each of them under
// the "Proc name:" its declaration carries.  A null proc address means the
// backend predates the entry point; the caller then treats it as GROWTH
// (coverage), NOT_RECORDED (either late check), GGML_SYCL_LIFECYCLE_UNSUPPORTED
// (publish), not recorded (either record), not reserved (either reservation),
// not sized (the units) and not read (the planned state, whose context-init
// comparison is then skipped).  A loader missing any of the six load-term
// entry points measures nothing and takes the unplanned path.  Resolve them
// with ggml_backend_reg_get_proc_address() under the exact names below.
//
// Layout rules, which moua owns: fields are only appended; a reader treats a
// field beyond the publisher's struct_size as absent and refuses a version it
// does not know; every array is read at its own element stride and each
// element is gated by its own struct_size.  Zone, lifetime, scope and tier of
// a tenant are NOT carried by the element: they are functions of its cohort,
// from one static cohort table (a later commit adds it beside these types).
// ---------------------------------------------------------------------------

// Version 2 appends the forced-host section (llama.cpp-moua L4 step 3d).  A version-1 publisher's struct_size is
// GGML_SYCL_RUNTIME_CONTEXT_DESC_V1_SIZE (defined after the struct) and reads as no forced layers and no_promotion
// off; a version-2 publisher's is the whole struct.
#define GGML_SYCL_RUNTIME_CONTEXT_DESC_VERSION 2

// One measured tenant slot.  device is the SYCL device index, or -1 for the
// host-pinned tier (a tier, not an owner: its slots are held by the registry
// entry of the SYCL_Host buft's device).  slot_index is the claim index.
typedef struct ggml_sycl_context_tenant_desc {
    uint32_t struct_size;  // sizeof(*this) as the publisher built it; the element stride gate
    uint32_t cohort;       // the cohort id; zone, lifetime, scope and tier are fixed per cohort
    uint32_t slot_index;   // the claim index
    int32_t  device;       // SYCL device index; -1 for the host-pinned tier
    uint64_t slot_bytes;   // the slot's cap
} ggml_sycl_context_tenant_desc;

// One KV layer, exactly the widths llama passes to ggml_new_tensor_3d for its
// K and V cache tensors.  n_embd_v_gqa is taken after the V-cache padding and
// is 0 for a model with no V (MLA).  has_kv == 0 marks a filtered, shared or
// reused layer.
typedef struct ggml_sycl_kv_layer_desc {
    uint32_t n_embd_k_gqa;
    uint32_t n_embd_v_gqa;
    uint32_t n_head_kv;
    uint32_t n_embd_head_k;
    uint8_t  has_kv;
    uint8_t  is_swa;
} ggml_sycl_kv_layer_desc;

// One recurrent-state layer, exactly the arguments llama_memory_recurrent
// passes to ggml_new_tensor_2d for r_l / s_l (n_rows = mem_size * (1 + n_rs_seq)).
typedef struct ggml_sycl_rs_layer_desc {
    uint32_t il;
    int32_t  type_r;
    int32_t  type_s;
    uint32_t n_embd_r;
    uint32_t n_embd_s;
    uint32_t n_rows;
} ggml_sycl_rs_layer_desc;

// The one publish descriptor.  pad0 is the byte the compiler would otherwise
// insert after sidecar; it is named so the layout is visible and must be 0.
// The tenants array is zhcn's section (n_tenants == 0 for a publisher that
// has none), the layers array is moua's, and so is the recurrent-state one.
// Each array is read by its own stride, so a publisher that grows an element lengthens the
// stride and stays readable.  A count above 65536 (the reader's cap) is refused as a bad array,
// as are a non-zero count with no array and a stride below the element.
typedef struct ggml_sycl_runtime_context_desc {
    uint32_t struct_size;  // sizeof(*this) as the publisher built it; the reader gates every field on it
    uint32_t version;      // GGML_SYCL_RUNTIME_CONTEXT_DESC_VERSION; bumped on any change of meaning
    // KV-shape section
    int32_t  type_k;
    int32_t  type_v;
    uint8_t  v_trans;
    uint8_t  no_alloc;
    uint8_t  sidecar;  // persistent packed-K sidecar enabled
    uint8_t  pad0;     // must be 0
    uint32_t n_stream;
    uint32_t n_layer;
    uint32_t layer_desc_size;  // element stride of layers
    const ggml_sycl_kv_layer_desc *       layers;
    // measured-tenant section
    uint32_t                              n_tenants;
    uint32_t                              tenant_desc_size;  // element stride of tenants
    const ggml_sycl_context_tenant_desc * tenants;
    // recurrent-state section; n_rs_layer == 0 for a model with no recurrent state
    uint32_t                              n_rs_layer;
    uint32_t                              rs_layer_desc_size;  // element stride of rs_layers
    const ggml_sycl_rs_layer_desc *       rs_layers;
    // forced-host section (version 2): layers the caller requires to be host-resident (zhcn's residency fixpoint
    // forces a layer to the host once an earlier probe demoted it, so a later answer never promotes it back).
    // Each index is a layer id below n_layer and appears once; the array is uint32_t at its own 4-byte stride; a
    // count above 65536, a non-zero count with no array, an index at or past n_layer and a repeated index are
    // refused.  no_promotion (0 or 1): the probe may not demote a layer outside the forced set; layers the plan
    // already places on the host are inputs, not violations.  From step 1d the commit enforces the same reading (every
    // forced index host-resident, and under no_promotion no layer the plan placed on a device demoted unforced); until
    // then the probe is the only place the rule is applied.  Neither field is in the tenant key: the key is the
    // tenants' digest.
    uint32_t                              n_forced_host;
    uint8_t                               no_promotion;
    uint8_t                               pad1[3];  // must be 0
    const uint32_t *                      forced_host;
} ggml_sycl_runtime_context_desc;

// The layout is pinned here so a changed field fails to compile instead of
// shifting every publisher's view of the next one.  The 8-byte-pointer sizes
// are asserted only where pointers are 8 bytes.
#if defined(__cplusplus)
#    define GGML_SYCL_ABI_ASSERT(cond, msg) static_assert(cond, msg)
#else
#    define GGML_SYCL_ABI_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_context_tenant_desc) == 24, "tenant desc layout changed");
GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_kv_layer_desc) == 20, "kv layer desc layout changed");
GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_rs_layer_desc) == 24, "rs layer desc layout changed");
GGML_SYCL_ABI_ASSERT(sizeof(void *) != 8 || sizeof(ggml_sycl_runtime_context_desc) == 88,
                     "runtime context desc layout changed");

// The version-1 descriptor ended where the forced-host section begins.
#define GGML_SYCL_RUNTIME_CONTEXT_DESC_V1_SIZE offsetof(ggml_sycl_runtime_context_desc, n_forced_host)
GGML_SYCL_ABI_ASSERT(sizeof(void *) != 8 || GGML_SYCL_RUNTIME_CONTEXT_DESC_V1_SIZE == 72,
                     "runtime context desc version 1 size changed");

// Coverage of a candidate publish by this context's own published entry.
// GROWTH is 0 on purpose: a zero-initialised or unwritten answer must read as
// "needs a transaction", never as "nothing to do".
enum ggml_sycl_tenant_coverage {
    GGML_SYCL_TENANT_COVERAGE_GROWTH  = 0,  // some slot is new or larger: the caller runs a full transaction
    GGML_SYCL_TENANT_COVERAGE_EQUAL   = 1,  // every slot is byte-equal to the published one
    GGML_SYCL_TENANT_COVERAGE_COVERED = 2,  // every slot fits in the published slot at the same index
};

// Outcome of the load-time late check.  NOT_RECORDED is 0: with nothing
// recorded at the early stage nothing was checked, and the caller must not
// read it as a pass.
enum ggml_sycl_late_check_result {
    GGML_SYCL_LATE_CHECK_NOT_RECORDED    = 0,  // no c(P) was recorded for this load; nothing was checked
    GGML_SYCL_LATE_CHECK_EQUAL           = 1,  // the late measure equals the term the early stage admitted
    GGML_SYCL_LATE_CHECK_SHRINK_ADMITTED = 2,  // smaller than admitted: accepted, WARN logged, zones unchanged
    GGML_SYCL_LATE_CHECK_REFUSED         = 3,  // larger than admitted: the load is refused by name
};

// Publish the context's runtime shape together with its measured tenants.
// The same contract as ggml_backend_sycl_set_runtime_context_for_model()
// (model-bound, one transaction, deterministic refusals are PLAN_REJECTED and
// are not retried) with the descriptor carrying the KV, tenant and
// recurrent-state sections.  desc is read once, under its struct_size and
// version gates; an unknown version is refused, a null desc is refused, and
// the descriptor is not retained after the call returns.  The older entry
// point stays and publishes no tenants.
// Returns GGML_SYCL_LIFECYCLE_UNSUPPORTED only from a caller that found no
// proc address; the backend itself never answers it.
// Proc name: "ggml_backend_sycl_set_runtime_context_desc".
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_set_runtime_context_desc(
    ggml_backend_t                         backend,
    struct ggml_sycl_model_token           model,
    uint32_t                               n_ctx,
    uint32_t                               n_ubatch,
    uint32_t                               n_seq_max,
    bool                                   kv_unified,
    bool                                   swa_full,
    bool                                   flash_attn_enabled,
    const ggml_sycl_runtime_context_desc * desc);

// Would publishing this geometry and candidate need a transaction?  Read-only:
// it publishes nothing, prepares no live update and takes no replan lock.  It
// reads, in one section under the registry's leaf mutex, this context's own
// entry: its published geometry, its tenant key, its slots and whether the
// table is installed.  The geometry arguments are the publish's own and mean
// the same: KV coverage depends on n_ctx, n_seq_max, kv_unified and swa_full,
// and the compute and tenant demand on n_ubatch and flash_attn_enabled, so an
// answer that could not see them would be about a different shape.  There is
// no model token: the entry already names its model, and a read has nothing
// to bind.  Fail-closed: a null or non-SYCL backend, a null candidate, an
// unknown version, a context with no published entry, a geometry that
// differs from the published one in any way that raises a demand, and any
// malformed element all answer GROWTH.  COVERED is answered only when the
// geometry demands no more than the published one and every candidate slot
// has a published slot at the same (device, cohort, slot_index) with at
// least its bytes.  EQUAL is answered only when geometry and every slot are
// byte-equal.
// Proc name: "ggml_backend_sycl_tenant_coverage".
GGML_BACKEND_API enum ggml_sycl_tenant_coverage ggml_backend_sycl_tenant_coverage(
    ggml_backend_t                         backend,
    uint32_t                               n_ctx,
    uint32_t                               n_ubatch,
    uint32_t                               n_seq_max,
    bool                                   kv_unified,
    bool                                   swa_full,
    bool                                   flash_attn_enabled,
    const ggml_sycl_runtime_context_desc * candidate);

// The late measure of a load, handed to the backend after the dev_layer sync
// and before the mappings are initialised.  compute_bytes is the measured
// compute term for device in the load's final placement.  The backend compares
// it with the term the early stage recorded for txn and returns the result
// above; REFUSED and SHRINK_ADMITTED have already logged their line.  A load
// that recorded nothing at the early stage returns NOT_RECORDED.  Fail-closed:
// a txn that is not the open load transaction returns NOT_RECORDED and logs;
// it never returns EQUAL for something it did not compare.
// Proc name: "ggml_backend_sycl_load_late_check".
GGML_BACKEND_API enum ggml_sycl_late_check_result ggml_backend_sycl_load_late_check(struct ggml_sycl_load_txn txn,
                                                                                    int32_t                   device,
                                                                                    uint64_t compute_bytes);

// The early stage's record of a load's compute term (llama.cpp-p6i0): c(P), the compute term measured for device at the
// load's admitted placement, at the n_ctx that measure ran with.  ggml_backend_sycl_load_late_check compares the late
// measure against it.  False, recording nothing, when txn is not the open load transaction, when n_ctx is 0 (a measure
// with no shape has no c(P)), or while the backend admits no mutation (a reactivation or a shutdown is in progress);
// the late check then answers NOT_RECORDED for the device.  A load's commit or rollback drops what it recorded.
// Proc name: "ggml_backend_sycl_load_record_compute_term".
GGML_BACKEND_API bool ggml_backend_sycl_load_record_compute_term(struct ggml_sycl_load_txn txn,
                                                                 int32_t                   device,
                                                                 uint64_t                  bytes,
                                                                 uint32_t                  n_ctx);

// The load's compute reservation (llama.cpp-p6i0): the probe measure's compute term for device, handed to the
// planner before the weight pack.  chunk_bytes[0..n_chunks) are the measure's per-chunk peaks (one allocation each);
// the backend sizes a planned RUNTIME term from them at its allocator's grain, with no headroom, so the weight pack
// leaves room for the scheduler's compute buffer.  n_contexts is how many contexts those peaks cover on the device
// (one, or two with the draft of an MTP head): each draws its own dense scratch from RUNTIME, so the plan holds that
// many shares of it.  nextn_bytes is the h_nextn device buffer of an MTP head on that device (0 for none), planned as
// its own term and held until the buffer is allocated.  It never touches the ledger the record writes.  False, reserving
// nothing, when txn is not the open load transaction, when n_ctx is 0, when device is out of range or has no VRAM
// arena, when chunk_bytes is null with n_chunks > 0 or the sum overflows, or while the backend admits no mutation;
// the load then goes on with its compute buffer unplanned.
// Proc name: "ggml_backend_sycl_load_reserve_compute_term".
GGML_BACKEND_API bool ggml_backend_sycl_load_reserve_compute_term(struct ggml_sycl_load_txn txn,
                                                                  int32_t                   device,
                                                                  const uint64_t *          chunk_bytes,
                                                                  uint32_t                  n_chunks,
                                                                  uint32_t                  n_ctx,
                                                                  uint32_t                  n_contexts,
                                                                  uint64_t                  nextn_bytes);

// The reservation's units (llama.cpp-p6i0): the bytes ggml_backend_sycl_load_reserve_compute_term would size from
// chunk_bytes[0..n_chunks), written to *out, with no state read or written.  The loader's admitted check sizes the
// probe bound and c(P) with it, so it compares them in the units the reservation is in rather than as raw sums.
// False, writing nothing, when out is null, when chunk_bytes is null with n_chunks > 0, or when a chunk or the sum
// overflows.
// Proc name: "ggml_backend_sycl_load_compute_term_bytes".
GGML_BACKEND_API bool ggml_backend_sycl_load_compute_term_bytes(const uint64_t * chunk_bytes,
                                                                uint32_t         n_chunks,
                                                                uint64_t *       out);

// The load's state reservation (llama.cpp-p6i0): the context memory the probe measure placed on device's plain buffer
// type (the recurrent state of a hybrid or recurrent model), handed to the planner before the weight pack as its own
// planned RUNTIME term.  The real context allocates that memory in the RUNTIME zone before the scheduler's compute
// buffer, so without it the compute term does not hold the buffer.  The backend sizes state_bytes as one allocation at
// its allocator's grain, with no headroom, and never touches the ledger.  False, reserving nothing, when txn is not the
// open load transaction, when device is out of range or has no VRAM arena, when the size overflows, or while the
// backend admits no mutation; the loader then offers no compute term for the device either.
// Proc name: "ggml_backend_sycl_load_reserve_state_term".
GGML_BACKEND_API bool ggml_backend_sycl_load_reserve_state_term(struct ggml_sycl_load_txn txn,
                                                                int32_t                   device,
                                                                uint64_t                  state_bytes);

// The early stage's record of a load's state term (llama.cpp-p6i0): the state bytes the probe reserved for device, at
// the n_ctx that measure ran with, recorded in the ledger under the state term's own name beside c(P), never added to
// it.  ggml_backend_sycl_load_late_check_state compares the late measure's state against it.  False, recording
// nothing, on the same conditions as ggml_backend_sycl_load_record_compute_term.
// Proc name: "ggml_backend_sycl_load_record_state_term".
GGML_BACKEND_API bool ggml_backend_sycl_load_record_state_term(struct ggml_sycl_load_txn txn,
                                                               int32_t                   device,
                                                               uint64_t                  bytes,
                                                               uint32_t                  n_ctx);

// The late measure's state for device against the state term the early stage recorded (llama.cpp-p6i0), under the
// rule of ggml_backend_sycl_load_late_check and with the state term's own name in its lines: a state is compared with
// a state, never with the compute term.  Fail-closed the same way.
// Proc name: "ggml_backend_sycl_load_late_check_state".
GGML_BACKEND_API enum ggml_sycl_late_check_result ggml_backend_sycl_load_late_check_state(struct ggml_sycl_load_txn txn,
                                                                                          int32_t  device,
                                                                                          uint64_t state_bytes);

// The planned state term the backend holds for device (llama.cpp-p6i0): the RUNTIME bytes the loads reserved for the
// context memory on the device's plain buffer type, merged across live models the way the reservation merges it,
// written to *out.  It reads that value only.  A context compares it at init with the state its memory allocated,
// which the load measured at n_seq_max 1 and cannot see for a context with more sequences.  False, writing nothing,
// when out is null or device is out of range.
// Proc name: "ggml_backend_sycl_planned_state_term".
GGML_BACKEND_API bool ggml_backend_sycl_planned_state_term(int32_t device, uint64_t * out);

// The residency probe (llama.cpp-moua L4 step 3d, llama.cpp-5cim).  Which layers would this context's plan leave in
// host memory?  A pure plan query: it takes no replan lock, publishes nothing and changes nothing, and works with no
// tenants and no published section (the caller asks before it publishes).
//
// Its own status enum, not ggml_sycl_lifecycle_result, whose OK is 0: the zero value here is NOT_ANSWERED, so a
// zero-initialised or never-written answer, a null proc address and a value this reader does not know all read as
// "no answer", never as "zero host layers".  Only OK carries a vector.
enum ggml_sycl_residency_probe_status {
    GGML_SYCL_RESIDENCY_PROBE_NOT_ANSWERED       = 0,  // no answer: a null proc, an unknown value, or a zeroed result
    GGML_SYCL_RESIDENCY_PROBE_OK                 = 1,  // host_resident[0..n_layer) is the answer
    // The backend has the entry point but not yet the zone geometry to answer from.  It carries no vector and is no
    // answer: a caller must not read it as OK or as "every layer is device-resident".
    GGML_SYCL_RESIDENCY_PROBE_GEOMETRY_NOT_WIRED = 2,
    GGML_SYCL_RESIDENCY_PROBE_INVALID            = 3,  // a malformed input, named in the WARN line
    GGML_SYCL_RESIDENCY_PROBE_HEAD_SLOT_REFUSED =
        4,  // a tenant head slot that fits on no zone even with every KV layer on the host
    GGML_SYCL_RESIDENCY_PROBE_NO_PROMOTION_VIOLATED =
        5,  // desc->no_promotion is set and an unforced layer would be demoted
    GGML_SYCL_RESIDENCY_PROBE_N_LAYER_CAP_TOO_SMALL =
        6,  // out->n_layer_cap is below n_layer; out->n_layer is written, nothing else
    GGML_SYCL_RESIDENCY_PROBE_FOREIGN_BACKEND = 7,  // not a SYCL backend of this module
};

#define GGML_SYCL_RESIDENCY_PROBE_VERSION 1

// The probe's answer.  The caller fills struct_size (sizeof(*this)), version, n_layer_cap (the capacity of
// host_resident in bytes) and host_resident (caller-owned).  The backend writes n_layer, the number of layers the
// answer covers, on every status that reaches it; it writes host_resident[0..n_layer) only on OK, one byte per
// layer id, 1 for a layer the plan leaves in host memory (a layer with no KV answers 0).
typedef struct ggml_sycl_residency_probe {
    uint32_t  struct_size;
    uint32_t  version;  // GGML_SYCL_RESIDENCY_PROBE_VERSION
    uint32_t  n_layer_cap;
    uint32_t  n_layer;  // written by the backend
    uint8_t * host_resident;
} ggml_sycl_residency_probe;

GGML_SYCL_ABI_ASSERT(sizeof(void *) != 8 || sizeof(ggml_sycl_residency_probe) == 24, "residency probe layout changed");

// The geometry arguments are the publish's own and mean the same (see ggml_backend_sycl_tenant_coverage).  `desc` is
// the shape and the tenants the probe answers for, read once under its struct_size and version gates (a version-2
// desc carries the forced-host set and no_promotion); NULL means no tenants.  n_layer comes from desc->n_layer; with
// no desc the backend has no layer count to answer for, so n_layer is written 0.
//
// Determinism, which the caller relies on: the answer is a pure function of the model token, the shape arguments and
// the desc.  The same call with the same inputs answers the same bytes, whatever the order the tenants arrive in,
// and does not depend on any earlier call.  A caller may therefore reuse the last answer to verify a commit instead
// of probing again.
//
// Until step 1d fills the zone geometry the backend answers GEOMETRY_NOT_WIRED (or N_LAYER_CAP_TOO_SMALL) and logs
// why at WARN; it writes only out->n_layer.  A null proc address means the backend predates the entry point; the
// caller reads that as NOT_ANSWERED.
// Proc name: "ggml_backend_sycl_probe_residency".
GGML_BACKEND_API enum ggml_sycl_residency_probe_status ggml_backend_sycl_probe_residency(
    ggml_backend_t                         backend,
    struct ggml_sycl_model_token           model,
    uint32_t                               n_ctx,
    uint32_t                               n_ubatch,
    uint32_t                               n_seq_max,
    bool                                   kv_unified,
    bool                                   swa_full,
    bool                                   flash_attn_enabled,
    const ggml_sycl_runtime_context_desc * desc,
    struct ggml_sycl_residency_probe *     out);

// ---- the host-only plan dry run (th32 §4.2 "One source for the number") ----
//
// ggml_backend_sycl_plan_dry_run plans `inventory` through the planner the load's stage calls, sizes each plan's host
// zones through the function the stage's configure step calls, and reports every host term from that plan, so its
// expected_host is the stage's host_planned_bytes by construction. It stores nothing: no host budget, no plan, no
// zone, no cache. It samples the host itself and plans against the budget computed from that sample.
//
// It is for a process with no model loaded and no load open: an open load or a live model is refused with LOAD_BUSY,
// before anything is sampled. A cache that already exists is read (its arena zones, its live oneDNN scratch), never
// created; with none, a device plans against its budget authority's fresh answer. The planners subtract the arena's
// zone reservations only on a device whose cache has an active arena, so on a device without one the plan's device
// share is an upper bound and its host terms a lower bound, and one [PLAN-DRY-RUN] line names each such device: every
// physical device a multi-device plan packs, and the scheduler-visible device of a single-device plan. An explicit
// micro-batch above the load's planning shape (inventory->n_ubatch_context) is not modelled: KV and the MoE prompt path
// are planned at the planning shape, without that micro-batch's RUNTIME room. The plans size the oneDNN Graph scratch
// floor for the context the model opens with (n_ctx_context, n_ubatch_context), but no figure the dry run reports
// includes it: a device share subtracts the ONEDNN zone an active arena already holds, or none.

#define GGML_SYCL_PLAN_DRY_RUN_VERSION     1
#define GGML_SYCL_PLAN_DRY_RUN_MAX_DEVICES 16

// The host backings a plan entry can carry, in placement_host_backing's order.
enum ggml_sycl_plan_dry_run_backing {
    GGML_SYCL_PLAN_DRY_RUN_BACKING_PINNED      = 0,
    GGML_SYCL_PLAN_DRY_RUN_BACKING_FILE_MAPPED = 1,
    GGML_SYCL_PLAN_DRY_RUN_BACKING_HOST_CPU    = 2,
    GGML_SYCL_PLAN_DRY_RUN_BACKING_CPU_OWNED   = 3,
    GGML_SYCL_PLAN_DRY_RUN_BACKING_COUNT       = 4,
};

// The caller's inputs. struct_size and version gate the read; opts may be NULL, which is all zero.
typedef struct ggml_sycl_plan_dry_run_opts {
    uint32_t struct_size;
    uint32_t version;            // GGML_SYCL_PLAN_DRY_RUN_VERSION
    uint32_t mem_available_set;  // 1: mem_available_bytes is the sample's MemAvailable instead of the live reading
    uint32_t n_device_budgets;   // device_budget_bytes[0..n) are read, at most GGML_SYCL_PLAN_DRY_RUN_MAX_DEVICES
    uint64_t mem_available_bytes;
    // The envelope the load would set (llama_model_sycl_make_placement_envelope); NULL plans without one.
    const struct ggml_sycl_placement_envelope * envelope;
    // A device's VRAM budget for the plan in bytes, in place of its budget authority's; 0 keeps the authority's.
    uint64_t                                    device_budget_bytes[GGML_SYCL_PLAN_DRY_RUN_MAX_DEVICES];
} ggml_sycl_plan_dry_run_opts;

// One plan's host terms, each the plan's own field: the WEIGHT zone's terms (placement_plan_host_weight_zone_terms),
// the commit terms (placement_plan_host_zone_commit_terms), expected_host (host_planned_bytes), the residency of the
// plan's host entries by backing, and weight_host_bytes, the plan's charge for its PINNED and HOST_CPU entries, which
// the residency of those two backings must equal (the dry run warns where it does not). The WEIGHT term swap_headroom
// is not exported: the dry run prints it on its own line, and zone_weight and expected_host already count it.
typedef struct ggml_sycl_plan_dry_run_plan {
    int32_t  device;        // the plan's device_id, the device the planner's own lines name
    uint32_t multi_device;  // 1: one plan over every physical device
    uint64_t host_budget;   // the budget the plan recorded
    uint64_t weight_host_weights;
    uint64_t weight_blocks;
    uint64_t weight_host_compute_reserve;
    uint64_t weight_layout_copies;
    uint64_t weight_tlsf_bound;
    uint64_t zone_weight;
    uint64_t zone_kv;
    uint64_t zone_staging;
    uint64_t zone_scratch;
    uint64_t runtime;
    uint64_t rounding;
    uint64_t expected_host;
    uint64_t residency_count[GGML_SYCL_PLAN_DRY_RUN_BACKING_COUNT];
    uint64_t residency_bytes[GGML_SYCL_PLAN_DRY_RUN_BACKING_COUNT];
    uint64_t weight_host_bytes;
} ggml_sycl_plan_dry_run_plan;

// The answer. The caller fills struct_size (sizeof(*this)) and version; the backend writes the rest on OK. The sample
// fields are the inputs the budget was computed from, with mem_available_bytes the option's when it was given.
typedef struct ggml_sycl_plan_dry_run_result {
    uint32_t                    struct_size;
    uint32_t                    version;  // GGML_SYCL_PLAN_DRY_RUN_VERSION
    uint64_t                    mem_total_bytes;
    uint64_t                    mem_available_bytes;
    uint64_t                    pinned_bytes;
    uint64_t                    committed_bytes;
    uint32_t                    budget_pct;
    uint32_t                    mem_available_from_opts;  // 1: mem_available_bytes is the option's
    uint32_t                    host_reserve_override;    // 1: an accepted GGML_SYCL_HOST_RESERVE_MB caps the budget
    uint32_t                    n_plans;
    uint64_t                    host_budget;  // host_ledger_compute_budget of the sample and committed_bytes
    uint64_t                    device_budget_bytes[GGML_SYCL_PLAN_DRY_RUN_MAX_DEVICES];  // each device's VRAM budget
    ggml_sycl_plan_dry_run_plan plans[GGML_SYCL_PLAN_DRY_RUN_MAX_DEVICES];
} ggml_sycl_plan_dry_run_result;

GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_plan_dry_run_opts) == 160 || sizeof(void *) != 8, "dry run opts layout changed");
GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_plan_dry_run_plan) == 184, "dry run plan layout changed");
GGML_SYCL_ABI_ASSERT(sizeof(ggml_sycl_plan_dry_run_result) == 3136, "dry run result layout changed");

// OK with the result written; NULL_OUTPUT for a null inventory or result, an inventory whose tensor or lazy-table count
// has no array behind it, or a struct header this backend does not read (a caller built against another layout, whose
// struct_size differs; a [PLAN-DRY-RUN] refused WARN names both sizes and versions); LOAD_BUSY while a load is open or
// a model is live; BUSY while the module is being mutated; NOT_FOUND with no SYCL device; EFFECT_FAILED when planning
// threw. On every status but OK the result is left as the caller wrote it.
// Proc name: "ggml_backend_sycl_plan_dry_run".
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_plan_dry_run(
    const struct ggml_sycl_tensor_inventory *  inventory,
    const struct ggml_sycl_plan_dry_run_opts * opts,
    struct ggml_sycl_plan_dry_run_result *     result);

// Capability-only form of ggml_backend_dev_supports_op for a SYCL device: supports_op with its two PLACEMENT
// declines -- host-demoted KV (the KV-host buffer type) and planner-on-host (ggml_sycl_op_is_planned_on_host) --
// switched off, so it is false only when there is no kernel for `op` (its type and shape). supports_op's "false"
// cannot tell a missing kernel from a placement; this can, for the fused ops llama_context::resolve_fused_ops
// probes (FLASH_ATTN_EXT, GATED_DELTA_NET, LIGHTNING_INDEXER, DSV4_HC_*). It is NOT residency-blind for every op:
// MUL_MAT's BF16 weight-materialize route and GET_ROWS's planned-layout check still depend on where the weight
// lives. Reached through ggml_backend_reg_get_proc_address as "ggml_backend_sycl_supports_op_capability".
GGML_BACKEND_API bool ggml_backend_sycl_supports_op_capability(ggml_backend_dev_t dev, const struct ggml_tensor * op);

// Execution-lifecycle context identity is separate from the model lifecycle.
// One ContextId is allocated per llama_context and then bound to each SYCL
// backend created for it.
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_create(
    struct ggml_sycl_exec_context_id * context);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_bind_backend(
    ggml_backend_t backend,
    struct ggml_sycl_exec_context_id context);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_extract(
    struct ggml_sycl_exec_context_id      context,
    struct ggml_sycl_execution_snapshot * out);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_close_if_idle(
    struct ggml_sycl_exec_context_id context);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_begin_drain(
    struct ggml_sycl_exec_context_id context,
    struct ggml_sycl_exec_drain_ticket * ticket);
// Owner-targeted terminal wait for exactly one context: drains the queues of
// the backends bound to it, releases that context's invocation and retires its
// terminal graph epoch. Every wait runs with no binding, execution-state or
// registry lock held. An unknown or already-closed context returns STALE and
// touches nothing; teardown never sweeps other contexts or devices.
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_drain_terminal_events(
    struct ggml_sycl_exec_context_id context);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_extract_control_host_allocs(
    struct ggml_sycl_exec_drain_ticket * ticket,
    struct ggml_sycl_exec_control_host_alloc_batch * batch);
// Destroys the extracted batch's mem_handles outside every lock. It must run
// between extract_control_host_allocs and finish_drain; the emptied batch shell
// stays valid so finish_drain still checks the ticket identity that produced it.
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_release_control_host_allocs(
    struct ggml_sycl_exec_drain_ticket ticket,
    struct ggml_sycl_exec_control_host_alloc_batch * batch);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_context_finish_drain(
    struct ggml_sycl_exec_drain_ticket ticket,
    struct ggml_sycl_exec_control_host_alloc_batch * batch);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_session_begin_reset(
    struct ggml_sycl_exec_context_id context,
    struct ggml_sycl_exec_session_id session,
    struct ggml_sycl_exec_session_reset_epoch expected_epoch,
    struct ggml_sycl_exec_reset_ticket * ticket);
GGML_BACKEND_API enum ggml_sycl_execution_result ggml_backend_sycl_execution_session_finish_reset(
    struct ggml_sycl_exec_reset_ticket ticket,
    struct ggml_sycl_exec_session_reset_epoch * next_reset_epoch);

// Deprecated bool compatibility boundary. It is abort-default and cannot be
// used to obtain ownership identity; migrated callers use the APIs above.
GGML_BACKEND_API void ggml_backend_sycl_set_model_loading(bool loading);

// === Model ownership (llama.cpp-0qlw) ===
// The backend caches, pins and evicts weights on behalf of a llama_model, but
// had no way to learn that one had gone away: set_model_loading() is load-only.
// Without that, "is this weight still owned" could only be approximated by
// in_use_count, which is zero for a LIVE model's idle weights between graphs --
// so the model-load boundary freed them and inference faulted on the stale
// handle.  A slot is the model-lifetime token that answers it directly.
#define GGML_SYCL_MODEL_SLOT_NONE 0xFFFFFFFFu

// Deprecated reporting snapshot only. It is not ownership authority and may
// return GGML_SYCL_MODEL_SLOT_NONE; use the token returned by load_end.
GGML_BACKEND_API uint32_t ggml_backend_sycl_model_slot_current(void);

// Deprecated bare-slot teardown fails closed because it cannot prove the slot
// generation. Migrated owners must use model_unloaded_token after dropping
// their tensors/buffers.
GGML_BACKEND_API void ggml_backend_sycl_model_unloaded(uint32_t slot);
// Called by a model's owner when its teardown begins, before it frees any of the model's buffers, so the model's cache
// entries and the file mappings they were staged from are both still live. It reads them and changes nothing: with
// GGML_SYCL_EXPERT_MAPPED_PARITY set to 1 or flip it prints the expert parity report of the model's slot; with it off
// (unset, empty, 0, or any other value, which is named once on stderr) it costs a read of a value cached once per
// process. Proc name: "ggml_backend_sycl_model_teardown_begin".
GGML_BACKEND_API void ggml_backend_sycl_model_teardown_begin(struct ggml_sycl_model_token model);
// Generation-safe teardown used by migrated model owners.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_model_unloaded_token(
    struct ggml_sycl_model_token model);
// Transfer a quarantined full owner token to the backend reaper when RAII can
// no longer retain it. Retries occur at safe lifecycle entry and shutdown.
GGML_BACKEND_API enum ggml_sycl_lifecycle_result ggml_backend_sycl_model_quarantine_token(
    struct ggml_sycl_model_token model);

// Release all host-backed weight extras (layout metadata, accessors, etc.)
// Call this when unloading a model to free SYCL resources associated with tensors.
// This is safe to call multiple times. Tensor->extra pointers are cleared before
// freeing to prevent use-after-free.
// Note: Extras are NOT automatically released when backends are freed, because
// tensors may outlive backends (e.g., temporary backends during model loading).
GGML_BACKEND_API void ggml_backend_sycl_release_host_weight_extras(void);

// Wire the SYCL placement plan into the ggml scheduler.  When multi-GPU
// SPLIT_RATIO is active, this tells the scheduler which backend (device)
// should process each tensor, enabling proper graph splitting during warmup
// and inference.  Must be called after compute_multi_device_plan and after
// the scheduler is created with all GPU backends.
GGML_BACKEND_API void ggml_backend_sycl_set_sched_placement_plan(ggml_backend_sched_t sched);
GGML_BACKEND_API bool ggml_backend_sycl_has_active_placement_plan(void);

// The live bytes the unified cache's runtime-allocation registry holds under `role` (an ggml_sycl::alloc_role value) on
// `device` (llama.cpp-th32 T1b), written to *out. Exported unconditionally, outside any GGML_SYCL_PRIVATE_TESTING block
// and reachable through ggml_backend_reg_get_proc_address, so a test that links libllama and not ggml-sycl reads it
// under GGML_BACKEND_DL=ON. Returns false, with *out zero, when the device has no cache, the role is out of range or
// the arguments are invalid: a VOID reading, never a zero that could be mistaken for "nothing allocated".
GGML_BACKEND_API bool ggml_backend_sycl_role_bytes_for_testing(int device, int role, uint64_t * out);

// The lazy tables a placement plan carries (th32 §4.3 step 4, §11 T3): out[0] is the table count and out[1] the sum of
// their host_resident_bytes. A nonzero model.model_id reads the plan published for (model_id, load_txn_id); model_id 0
// reads the candidate staged for load_txn_id, so a fixture reads a load's plan before and after the load's end through
// one entry. Returns false, with both outputs zero, when no such plan exists or `out` is null: a VOID reading, never a
// count of 0 that could be mistaken for "no table". Exported unconditionally and reachable through the proc table, like
// ggml_backend_sycl_role_bytes_for_testing above.
// Proc name: "ggml_sycl_plan_lazy_tables_for_testing".
GGML_BACKEND_API bool ggml_sycl_plan_lazy_tables_for_testing(struct ggml_sycl_model_token model, uint64_t out[2]);

// The IO pool's live block ring (th32 §3.3, §10): its usable bytes, which equal the plan's block_ring_need that created
// it and never its ring= charge, written to *out. Returns false, writing nothing, when no live pool has a ring or `out`
// is null: a VOID reading. Exported unconditionally and reachable through the proc table, like the accessors above.
// Proc name: "ggml_sycl_lazy_block_ring_bytes_for_testing".
GGML_BACKEND_API bool ggml_sycl_lazy_block_ring_bytes_for_testing(uint64_t * out);

// The planners' coverage reads since the process started (th32 §10's lazy_ring_coverage_reads): one per step-4
// eligibility read, block_ring_need read and block_ring_charge read made through a coverage pin, so a plan made with no
// provisional lease adds none. Written to *out; returns false only for a null `out`. Exported unconditionally and
// reachable through the proc table, like the accessors above.
// Proc name: "ggml_sycl_lazy_ring_coverage_reads_for_testing".
GGML_BACKEND_API bool ggml_sycl_lazy_ring_coverage_reads_for_testing(uint64_t * out);

// A STORAGE lazy table opened for a published model (the storage tier's consumer side): the table's O_DIRECT
// descriptor, its row cache and the gather's state. Opaque.
struct ggml_sycl_lazy_storage;

// Opens the table `info` names for `model`, whose published plan must carry it STORAGE with the same row size, table
// bytes, file offset and type, reading `file_path`. NULL, after a WARN naming the table and the reason, when the
// module refuses mutations, an argument is null or model.model_id is 0, no published plan exists, the plan has no such
// table or holds it HOST, the geometry disagrees, the materialization refuses, or, for a later open of a live table,
// the stat of `file_path` fails or names another file. The table is built from the plan's figures; `info` only has to
// agree with them. The open is a mutation, made under the module mutation guard. It throws nothing in practice: a
// failure is a NULL.
// Opens of one model and table are counted and return the same handle: a later open makes no second table and charges
// no host bytes, and it is refused, with a WARN naming the live table's file and `file_path`, when `file_path` is not
// the live table's file. Each successful open needs exactly one close; the last close releases the table, and every
// close must come before the model's unload. Gathers through any holder serialise, and the counters are the table's,
// not the caller's.
// Proc name: "ggml_backend_sycl_lazy_storage_open".
GGML_BACKEND_API struct ggml_sycl_lazy_storage * ggml_backend_sycl_lazy_storage_open(
    struct ggml_sycl_model_token             model,
    const struct ggml_sycl_lazy_table_info * info,
    const char *                             file_path);

// Copies row rows[i] of the table to dst + i * row_size for i in [0, n), from the row cache on a hit and from the file
// on a miss, and returns once every row it submitted has landed. Calls on one table are serialised. Returns:
//   0          every row landed;
//   EINVAL     a null storage, a null rows or dst with n > 0, a dst shorter than n rows, or a table whose row spans
//              more than one IO chunk, all refused before anything is read; or a row outside the table, which stops the
//              gather there, every row before it that was submitted still waited for;
//   EIO        the IO engine refused a read (no live ring, or a span the ring cannot hold or the address space cannot
//              reach), or a lookup, a submit or the serialising lock threw std::system_error;
//   ENOMEM     a lookup or a submit threw std::bad_alloc;
//   ECANCELED  the backend shut down and cancelled a queued read: not a disk error;
//   other      the first failed read's errno.
// A code that stopped the submitting (EINVAL, EIO, ENOMEM) wins over a read's errno. It never throws, and it blocks
// with no timeout until the IO engine's workers have delivered, so it must not be called from one of them.
// Proc name: "ggml_backend_sycl_lazy_storage_gather".
GGML_BACKEND_API int ggml_backend_sycl_lazy_storage_gather(struct ggml_sycl_lazy_storage * storage,
                                                           const int32_t *                 rows,
                                                           size_t                          n,
                                                           void *                          dst,
                                                           size_t                          dst_bytes);

// out[0] hits, out[1] misses, out[2] evictions (the row cache's own counters), out[3] waiters submitted for misses
// (not disk reads: rows of one block, and joined reads, share one). All zero for a null storage. It may run while a
// gather does; the four are then a relaxed snapshot each, not consistent with one another.
// Proc name: "ggml_backend_sycl_lazy_storage_counters".
GGML_BACKEND_API void ggml_backend_sycl_lazy_storage_counters(const struct ggml_sycl_lazy_storage * storage,
                                                              uint64_t                              out[4]);

// Drops one open of the table; a null storage is a no-op. The close that drops the last open releases the table: no
// other call on the handle, the counters included, may overlap that close, and the handle is dead after it. Every
// other holder's calls go on through the same handle. Never refused, with one exception that a std::mutex does not
// raise in practice: if taking the registry lock throws, the open is kept, the table stays live, and a WARN says so.
// The module mutation guard is taken only while the module admits mutations: an admitted close holds off the unload's
// drain, and a close arriving after admission closed runs unguarded, which closing before the unload makes
// unreachable.
// Proc name: "ggml_backend_sycl_lazy_storage_close".
GGML_BACKEND_API void ggml_backend_sycl_lazy_storage_close(struct ggml_sycl_lazy_storage * storage);

// The load-time measure's plan override.  While installed, every plan accessor on the
// calling thread answers from the plan named by `stage` for the load `load_txn`,
// and nothing is published.  Written only by these two functions; llama reaches them
// through one RAII guard.  Install returns false (and installs nothing) when an
// override is already installed on this thread, no plan is staged for the load, or
// the KV re-fit for `kv_shape` refuses (it says why at WARN).
enum ggml_sycl_measure_stage {
    GGML_SYCL_MEASURE_STAGE_PROBE       = 0,  // (a): the probe placement's unpublished plan
    GGML_SYCL_MEASURE_STAGE_CANDIDATE_B = 1,  // (b): the load's candidate plan
    GGML_SYCL_MEASURE_STAGE_CANDIDATE_C = 2,  // (c): the load's candidate plan, after the sync
};

// The KV shape of the context a measure builds (llama.cpp-p6i0).  Given one, install re-fits the staged plan's KV
// residency for that shape before it holds the plan, with the fit a context's runtime-context transaction runs
// (plan_runtime_kv_residency), against the KV headroom the plan leaves in the shared zone rather than the live one,
// which does not exist before the weights are allocated.  The measure's KV then sits where the context's will: a
// layer the fit demotes to the host KV tier moves its attention to the CPU, and the measure sees those splits.
// NULL holds the plan as staged.
struct ggml_sycl_measure_kv_shape {
    uint32_t n_ctx;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    bool     kv_unified;
    bool     swa_full;
    uint8_t  type_k;  // the K and V types (ggml_type); the fit counts NVFP4 in blocks, every other type as F16
    uint8_t  type_v;
};

GGML_SYCL_ABI_ASSERT(sizeof(struct ggml_sycl_measure_kv_shape) == 16, "measure KV shape layout changed");

// Proc name: "ggml_backend_sycl_measure_plan_override_install_kv".  The name changed when `kv_shape` was added: a
// libllama built for the two-argument form finds no proc under it and its measure refuses by name, where the same
// name would have handed this function garbage for `kv_shape`.
GGML_BACKEND_API bool ggml_backend_sycl_measure_plan_override_install_kv(
    uint64_t                                  load_txn,
    enum ggml_sycl_measure_stage              stage,
    const struct ggml_sycl_measure_kv_shape * kv_shape);
GGML_BACKEND_API void ggml_backend_sycl_measure_plan_override_clear(void);

// Proc name: "ggml_backend_sycl_measure_plan_staged".  Whether the load `load_txn` has a plan staged for the measure
// at `stage`, by the lookup the install makes, installing nothing.  A load the early pass could not plan stages no
// probe plan: a model built in memory (its weights are known only after create_tensor), a no_alloc load, and a load
// with the VRAM arena off.  The loader asks this first, so such a load is not refused for a measure it cannot run.
GGML_BACKEND_API bool ggml_backend_sycl_measure_plan_staged(uint64_t load_txn, enum ggml_sycl_measure_stage stage);

// === Per-context chunk-cap copy and plan scopes ===
//
// A context that runs the placement fixpoint owns one `ggml_backend_sycl_plan_caps`.
// It freezes, once, the largest buffer each compute buft may report to ggml-alloc, so
// every MEASURE and ALLOC of the context splits chunks alike.  Its state moves
// UNARMED -> FREEZING (the fixpoint's entry) -> FROZEN (its publish commit); there is
// no transition back, and set_state refuses any other move.
struct ggml_backend_sycl_plan_caps;
typedef struct ggml_backend_sycl_plan_caps * ggml_backend_sycl_plan_caps_t;

enum ggml_sycl_plan_caps_state {
    GGML_SYCL_PLAN_CAPS_UNARMED  = 0,
    GGML_SYCL_PLAN_CAPS_FREEZING = 1,
    GGML_SYCL_PLAN_CAPS_FROZEN   = 2,
};

GGML_BACKEND_API ggml_backend_sycl_plan_caps_t ggml_backend_sycl_plan_caps_new(void);
GGML_BACKEND_API void                          ggml_backend_sycl_plan_caps_free(ggml_backend_sycl_plan_caps_t caps);
GGML_BACKEND_API bool                          ggml_backend_sycl_plan_caps_set_state(ggml_backend_sycl_plan_caps_t  caps,
                                                                                     enum ggml_sycl_plan_caps_state state);

// A plan scope is thread-local and open for one MEASURE or ALLOC of one context.
// While open, the compute bufts' get_max_size answer from the context's copy.
// LOAD_MEASURE is the load-time measure's kind: it holds no copy and freezes nothing.
enum ggml_sycl_plan_scope_mode {
    GGML_SYCL_PLAN_SCOPE_MEASURE      = 0,
    GGML_SYCL_PLAN_SCOPE_ALLOC        = 1,
    GGML_SYCL_PLAN_SCOPE_LOAD_MEASURE = 2,
};

// Returns an opaque scope, or NULL when one is already open on this thread or the
// arguments do not fit the mode (MEASURE and ALLOC need `caps`, LOAD_MEASURE none).
GGML_BACKEND_API void *       ggml_backend_sycl_plan_scope_open(uint32_t                       exec_context_id,
                                                                enum ggml_sycl_plan_scope_mode mode,
                                                                ggml_backend_sycl_plan_caps_t  caps);
// LOAD_MEASURE at one of the measure stages: (a) probes at cap_min, (b) and (c) at the
// load's to-commit capacities.
GGML_BACKEND_API void *       ggml_backend_sycl_plan_scope_open_load_measure(enum ggml_sycl_measure_stage stage);
// NULL when every read in the scope succeeded, else the first failure's text (valid
// until close).  A reserve ends in a named refusal when this is non-NULL.
GGML_BACKEND_API const char * ggml_backend_sycl_plan_scope_failure(void * scope);
GGML_BACKEND_API void         ggml_backend_sycl_plan_scope_close(void * scope);

// The load-time measure's backend: non-owning, no SYCL context, no
// refcount, no lifecycle registration, its own interface with every slot but get_name and
// free NULL.  ggml_backend_free on it deletes the object only.  NULL on a bad device index.
GGML_BACKEND_API ggml_backend_t ggml_backend_sycl_measure_backend_init(int device);

// L0, the process-global re-plan transaction mutex, held by a caller outside the backend.
// A context's own transaction (the placement fixpoint at construction, and the growth
// path of a re-plan) holds it for its whole extent so that no other load, publish or
// re-plan interleaves.  Only the TRANSACTION kind is open to a caller: the backend's own
// holders (loads, lifecycle entries) take their kinds themselves.  The hold is
// thread-local, so close must run on the thread that opened.  A nested open on the
// holding thread is a no-op hold and the outermost close unlocks.  `require_outermost`
// asserts, through the always-compiled witness, that no token is held on entry:
// `[REPLAN-TOKEN] growth scope not outermost: under <kind>`.  Returns NULL for a kind
// other than TRANSACTION.
enum ggml_sycl_replan_scope_kind {
    GGML_SYCL_REPLAN_SCOPE_TRANSACTION = 1,
};

GGML_BACKEND_API void * ggml_backend_sycl_replan_scope_open(enum ggml_sycl_replan_scope_kind kind,
                                                            bool                             require_outermost);
GGML_BACKEND_API void   ggml_backend_sycl_replan_scope_close(void * scope);

// The claim scope of a context's tenant slots.  A context reserves its host-tier slots at its first
// publish (one owner-first carve per host (cohort, index), sized by the descriptor's slot_bytes) and its
// registry entry holds them for its life.  Between open and close, on the opening thread, the SYCL_Host
// buffer type's alloc_buffer does not allocate: it claims the lowest free slot of the host compute
// cohort, checks the request against that slot's size, and builds the buffer over the slot's memory.  A
// request the table cannot serve (a slot too small, or none free) is refused by name,
// "[CONTEXT-PLAN-BUG] host buffer claim refused", and returns a null buffer: it never grows and never
// falls back to the allocating path.  A buffer's free releases its slot.  Outside a scope the buffer type
// allocates as before, which is what an output buffer, a control vector and a host-resident LoRA base
// take, so a caller keeps those out of every scope.
//
// open answers a status, and writes the scope to `*scope` (NULL unless OPENED), so the situations a
// bare NULL would have conflated stay apart:
//   OPENED          a scope is in force; `*scope` is it, and close must run;
//   NO_RESERVATION  the context holds no host reservation (its descriptor carried no host slot, it has
//                   not published one, or it is not bound to an execution context): no scope is in
//                   force and the buffer type allocates as before -- the one answer a caller may treat
//                   as "allocate as before";
//   NESTED          this thread already holds a scope: refused and logged, nothing changed.  The scope
//                   in force is the OUTER one, so a SYCL_Host allocation made now would claim from
//                   ANOTHER context's slots -- the caller must not allocate on this answer;
//   INVALID_BACKEND a null or foreign backend, or a device out of range;
//   FAILED          nothing opened and nothing is known: a closed module, a null `scope`, or a
//                   caught exception.  FAILED is 0, so an unwritten answer reads as a failure.
// close must run on the thread that opened; NULL is a no-op, and anything but the thread's open scope is
// refused and logged.  A scope still open when its thread exits is a leak, reported on stderr.  claims
// returns how many claims succeeded through the scope, 0 for NULL and, logged, for anything that is not
// this thread's open scope.
enum ggml_sycl_claim_scope_status {
    GGML_SYCL_CLAIM_SCOPE_FAILED          = 0,
    GGML_SYCL_CLAIM_SCOPE_OPENED          = 1,
    GGML_SYCL_CLAIM_SCOPE_NO_RESERVATION  = 2,
    GGML_SYCL_CLAIM_SCOPE_NESTED          = 3,
    GGML_SYCL_CLAIM_SCOPE_INVALID_BACKEND = 4,
};

// Proc name: "ggml_backend_sycl_claim_scope_open".
GGML_BACKEND_API enum ggml_sycl_claim_scope_status ggml_backend_sycl_claim_scope_open(ggml_backend_t backend,
                                                                                      void **        scope);
// Proc name: "ggml_backend_sycl_claim_scope_close".
GGML_BACKEND_API void   ggml_backend_sycl_claim_scope_close(void * scope);
// Proc name: "ggml_backend_sycl_claim_scope_claims".
GGML_BACKEND_API size_t ggml_backend_sycl_claim_scope_claims(void * scope);

// A re-plan's per-context steps.  synchronize_for_replan waits every
// queue that can reach a slice of the context, after llama's synchronize(); it returns
// false if a wait failed.  graph_invalidate drops this context's own recorded graph
// state, only when it has some, and reaches no process-global effect.
GGML_BACKEND_API bool ggml_backend_sycl_synchronize_for_replan(ggml_backend_t backend);
GGML_BACKEND_API void ggml_backend_sycl_graph_invalidate(ggml_backend_t backend, const char * reason);

// === Test-only debug accessors (llama.cpp-dfo0, plan task L2) ===
#if defined(GGML_SYCL_PRIVATE_TESTING)
// The freeze's store through the production core, for a host with no SYCL device.  `buft` is stored with the core's value and the copy's
// per-buft freeze counter is incremented.  Returns the stored value.
GGML_BACKEND_API size_t                     ggml_backend_sycl_plan_caps_freeze_core(ggml_backend_sycl_plan_caps_t caps,
                                                                                    ggml_backend_buffer_type_t    buft,
                                                                                    bool                          is_vm,
                                                                                    size_t                        runtime,
                                                                                    size_t                        kv,
                                                                                    size_t                        scratch,
                                                                                    size_t                        safe_alloc,
                                                                                    size_t                        max_alloc);
// The graph_compute exit's staging step on a real context, with the call's classification
// chosen by the caller, and the tenant staging the exit and the re-plan's invalidation act on.
// park_tenant_staging allocates a host-pinned staging slice, tags it as a tenant cohort's, and
// parks it in the context's graph_input_staging; it returns the number of tenant entries now
// parked (0 when it could not allocate).  The exit and invalidation arms it exercises key on the
// tenant tag, so they are tier-agnostic, but no test parks a device-tier slice: the production
// staging path allocates one, this hook does not.  graph_exit runs the exit hooks
// as a call that recorded and/or replayed a graph would, and returns the exit's success.
GGML_BACKEND_API size_t ggml_backend_sycl_test_park_tenant_staging(ggml_backend_t backend, size_t nbytes);
GGML_BACKEND_API size_t ggml_backend_sycl_test_tenant_staging_count(ggml_backend_t backend);
GGML_BACKEND_API bool   ggml_backend_sycl_test_graph_exit(ggml_backend_t backend, bool recorded, bool replayed);
// The decode KV room on a real device without a model: open holds a room of one slot of `slot_bytes` on the backend's
// device and close drops it.  delayed_write queues on the graphs' queue a host task that sleeps `delay_ms` (and then
// throws, with `fail`) and after it a write of `size` bytes at `data` into the room tensor `dst`.
GGML_BACKEND_API bool   ggml_backend_sycl_test_kv_room_open(ggml_backend_t backend, size_t slot_bytes);
GGML_BACKEND_API void   ggml_backend_sycl_test_kv_room_close(ggml_backend_t backend);
GGML_BACKEND_API bool   ggml_backend_sycl_test_kv_room_delayed_write(ggml_tensor * dst,
                                                                     const void *  data,
                                                                     size_t        size,
                                                                     int           delay_ms,
                                                                     bool          fail);
GGML_BACKEND_API uint32_t                   ggml_backend_sycl_plan_caps_freeze_count(ggml_backend_sycl_plan_caps_t caps,
                                                                                     ggml_backend_buffer_type_t    buft);
GGML_BACKEND_API int                        ggml_backend_sycl_plan_caps_live(void);
// A device buft that touches no device: the production interface over a context naming
// `device`.  The in-scope get_max_size branch reads only the thread's scope and the buft.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type_make_for_testing(int device);
// The SYCL_Host buft with no device behind it: the production host interface, device NULL.
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_make_for_testing(void);
// Process-global by design: ggml_backend_sched does not hand test code the
// compute buffer it allocates internally, so this reads the last COMPUTE-usage
// ggml_backend_sycl_buffer_reset's post-release tensor_extras vector size,
// across whichever compute buffer (or, for a multi-chunk buffer, whichever
// single chunk) it last reset. Not meaningful with more than one compute
// buffer/chunk resetting concurrently -- single-threaded test use only.
GGML_BACKEND_API size_t ggml_backend_sycl_debug_last_compute_buffer_extra_count(void);

// llama.cpp-asdt, plan task L2b: analogous accessor for the tiered KV
// buffer's per-view-tensor extras. Process-global by design (same reason as
// above); reads the current view_extras vector size of whichever tiered KV
// buffer last processed a view tensor's init_tensor call. Single-threaded
// test use only.
GGML_BACKEND_API size_t ggml_backend_sycl_debug_last_kv_view_extra_count(void);

// llama.cpp-asdt, plan task L2b (jemalloc-profile bug fix): counts extras
// actually still allocated (marked debug_is_kv_view_extra, not yet deleted),
// unlike the container-membership accessor above -- see its own comment in
// ggml-sycl.cpp for why that distinction matters.
GGML_BACKEND_API size_t ggml_backend_sycl_debug_live_kv_view_extra_count(void);

// llama.cpp-23mk S3-3 (G6): the scratchpad decline seam. Every get_scratchpad_mem family measured so far asks for 0
// bytes, so a decline cannot be provoked from outside. After inject(site, n) the n-th call that carries the named
// site tag is declined (n == 0 disarms) and the site's call counter restarts. Sites: "dnnl_softmax", "dnnl_eltwise",
// "dnnl_binary_row", "dnnl_gemm", "dnnl_woq_q8_0", "dnnl_woq_q4_0", "dnnl_gemm_batch", "dnnl_woq_mxfp4_batch" (S3-4),
// "dnnl_woq_nvfp4_batch" (Inkling Task 26b-2). One "dnnl_gemm" call is the dense gemm's pre-query when the caller
// hoists one, and that pre-query counts as a call. Returns false, and changes nothing, for an unknown site or a
// negative n. Process-global, single-threaded test use only.
GGML_BACKEND_API bool ggml_sycl_test_inject_scratchpad_decline(const char * site, int32_t after_n);
// Zeroes every site's counters and disarms every site.
GGML_BACKEND_API void ggml_sycl_test_scratchpad_sites_reset(void);
// calls: times the wrapper consulted the site; declined: declines the seam injected; engaged: times the wrapper went on to
// submit its primitive. Returns false for an unknown site.
GGML_BACKEND_API bool ggml_sycl_test_scratchpad_site_counts(const char * site, uint64_t * calls, uint64_t * declined,
                                                            uint64_t * engaged);

// The host ledger's charge-protocol seams (th32 §11 T2): one hook table, one hook per point. A point fires its hook
// with an argument and reads the return value as its decision: an injection point fails when the hook returns nonzero;
// FORCE_TIER_HOST_CPU returns 1 to force the final tier to HOST_CPU (mode A, no charge held) or 2 to force a
// non-HOST_CPU tier (mode B, a charge held), both just before the tier-iff-charge check, its argument 1 when a charge
// is held; NESTED_HOST_CPU fires inside every unified_alloc after that check and before registry publication, with no
// allocator lock held, so a hook may allocate from it and counts its own recursion depth; OWNER_THROW's argument is 0
// before unified_alloc and 1 after it. CHARGE_BEFORE_CAS and YIELD_AFTER_INFLIGHT are hold points: a hook there blocks
// to hold the thread, and its return value is ignored.
enum ggml_sycl_test_host_ledger_point {
    GGML_SYCL_TEST_HOST_LEDGER_POINT_CHARGE_BEFORE_CAS = 0,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_YIELD_AFTER_INFLIGHT,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_HOST_CPU_MMAP_FAIL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_HOST_CPU_MLOCK_FAIL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_COORDINATOR_NULL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_CONTROL_NULL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_COHORT_FAIL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_PUBLISH_FAIL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_REGISTRY_FAIL,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_IDENTITY_MISMATCH,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_OWNER_THROW,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_FREE_REFUSED,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_FORCE_TIER_HOST_CPU,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_NESTED_HOST_CPU,
    GGML_SYCL_TEST_HOST_LEDGER_POINT_COUNT,
};

typedef int32_t (*ggml_sycl_test_host_ledger_hook_fn)(int32_t point, int32_t arg);
// Sets (fn) or clears (NULL) the point's hook. Returns false, and changes nothing, for an unknown point.
GGML_BACKEND_API bool ggml_sycl_test_host_ledger_hook(int32_t point, ggml_sycl_test_host_ledger_hook_fn fn);
// Seeds the stored budget without counting a store, so a store count read after seeding is still 0. The seeded budget
// is not the headroom refusal: the refusal's flag is cleared, and the stored sample's figures are kept.
GGML_BACKEND_API void ggml_sycl_test_host_ledger_store_budget(uint64_t budget);
// Seeds the pinned share the ledger reads (the bytes the pinned pools hold) in place of the live sum over the caches,
// which a host-only fixture cannot grow; UINT64_MAX restores the live sum.
GGML_BACKEND_API void ggml_sycl_test_host_ledger_seed_pinned_share(uint64_t bytes);
// The committed bytes; the budget stores made by the pass scope's store (the setter's are not counted); and the sum of
// charged_bytes over the live HOST_CPU registry rows. Each returns false, writing nothing, for a null pointer.
GGML_BACKEND_API bool ggml_sycl_test_host_ledger_committed(uint64_t * committed);
GGML_BACKEND_API bool ggml_sycl_test_host_ledger_stores(uint64_t * stores);
GGML_BACKEND_API bool ggml_sycl_test_host_cpu_live_bytes(uint64_t * live_bytes);

// The lazy tables' planning seams (th32 §3.3, §11 T3), for a fixture that calls a planner entry directly.
// plan_effect_begin makes `load_txn_id` this thread's staged-load transaction, as the stage does around its planner
// calls, so the entry stages its plan as that load's candidate; it returns the id it replaced, which plan_effect_end
// restores. It sets the transaction only, not the owner token the stage sets beside it, so a plan made under it skips
// the dense scratch planning, which is keyed by that owner. coverage_pin_make takes a coverage pin through the IO
// pool's registry, and a nonzero ring_bytes also ensures a ring of that many bytes through block_ring_ensure
// (lazy-io-pool.hpp); coverage_pin_release drops it and runs the closing reap.
// lazy_slot_begin publishes a pin on this thread's plan slot, the one the planner caller reads, and returns the scope
// lazy_slot_end closes. Each pair nests: close them in reverse order, on the thread that opened them.
GGML_BACKEND_API uint64_t ggml_sycl_test_plan_effect_begin(uint64_t load_txn_id);
GGML_BACKEND_API void     ggml_sycl_test_plan_effect_end(uint64_t previous_txn_id);
GGML_BACKEND_API void *   ggml_sycl_test_coverage_pin_make(uint64_t ring_bytes);
GGML_BACKEND_API void     ggml_sycl_test_coverage_pin_release(void * pin);
GGML_BACKEND_API void *   ggml_sycl_test_lazy_slot_begin(void * pin);
GGML_BACKEND_API void     ggml_sycl_test_lazy_slot_end(void * scope);
#endif

#ifdef __cplusplus
}
#endif

//
// cpu-dispatch.hpp — CPU compute path for data-local inference
// When unified cache evicts weights to host pinned memory, this dispatches
// layer computation to a SYCL CPU device instead of streaming to GPU.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_CPU_DISPATCH_HPP
#define GGML_SYCL_CPU_DISPATCH_HPP

#include "common.hpp"
#include "moe-resolved-batch.hpp"

#include <atomic>

namespace ggml_sycl {
class CpuRowWorkers;  // cpu-row-workers.hpp
}

// Dispatch a single ggml operation to the CPU SYCL device.
// Returns true if handled, false if the op is unsupported on CPU.
bool ggml_sycl_compute_forward_cpu(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst);

// Invalidate the activation quantization cache.  Call at the start of each
// graph compute to prevent stale cache hits across tokens.
void ggml_sycl_cpu_quant_cache_new_graph();

// Drain any pending async staging events (call at boundary sync points).
void ggml_sycl_cpu_staging_drain();

// Release all g_cpu_staging buffer leases back to the offload pool.
// Must be called before host_zone_boundary_check(STAGING) to prevent dangling pointers.
void ggml_sycl_cpu_staging_release();

// Clear persistent staging cache for leaf tensors.
// Call on graph shape change (new token count changes masks).
void ggml_sycl_cpu_staging_cache_clear();

// Register the original host (mmap) pointer for a weight tensor.
// Called from set_tensor when weight data is uploaded to the device.
// The CPU dispatch path uses this to access quantized weight data directly
// from the mmap'd GGUF file, avoiding dequantization when using vec_dot.
void ggml_sycl_cpu_dispatch_register_host_ptr(const char * name, const void * host_ptr, size_t size);

// Fused CPU operation handlers — eliminate intermediate staging round-trips.
// Returns true if fusion was applied, false to fall back to individual dispatch.
bool ggml_sycl_compute_fused_rms_norm_mul(ggml_backend_sycl_context & ctx,
                                           ggml_tensor * rms_dst, ggml_tensor * mul_dst);
bool ggml_sycl_compute_fused_add_rms_norm(ggml_backend_sycl_context & ctx,
                                            ggml_tensor * add_dst, ggml_tensor * rms_dst);

// Retained activation API — eliminates per-op staging overhead
// by keeping intermediate results in host scratch memory between
// consecutive CPU-dispatched ops within a layer block.
void   ggml_sycl_cpu_retained_init(int device, sycl::queue * gpu_q);
bool   ggml_sycl_cpu_retained_cleanup();
bool   ggml_sycl_cpu_retained_active();
void * ggml_sycl_cpu_retained_alloc_output(const ggml_tensor * dst);
void   ggml_sycl_cpu_retained_flush_all(int device, sycl::queue * gpu_q);
void   ggml_sycl_cpu_retained_flush_selective(int device, sycl::queue * gpu_q,
                                               const ggml_tensor * const * gpu_nodes,
                                               int n_gpu_nodes);
void   ggml_sycl_cpu_retained_deactivate();

// Check if a pointer is host-accessible USM (host or shared allocation).
// Used by can_batch_cpu() to verify HOST_COMPUTE buffers are CPU-accessible.
bool ggml_sycl_is_host_accessible_usm(void * ptr, int device);

// Tensor-split: compute vec_dot for a contiguous range of weight rows on CPU.
// src0_host must point to the FIRST row to process (pre-offset by caller).
// Output buffer receives n_rows float results.
void ggml_sycl_cpu_vec_dot_rows(ggml_type type, int ne00,
                                 const void * src0_host, const float * src1_host,
                                 float * output, int n_rows);

// Batch item for ggml_sycl_cpu_vec_dot_batched().
// Each item represents one tensor's CPU row range from tensor split.
struct cpu_vec_dot_batch_item {
    const void *  weight_data;   // host pointer to first CPU row (pre-offset by caller)
    const float * src1_host;     // host float32 activation [ne00]
    float *       output;        // output buffer for this item [n_rows]
    ggml_type     type;          // weight quant type (e.g. GGML_TYPE_Q4_0)
    int           ne00;          // K columns per row
    int           n_rows;        // number of CPU rows for this item
};

// Process multiple tensor split work items in a single TBB parallel_for.
// Deduplicates src1 quantization: items sharing the same src1_host pointer
// share one quantized copy. Distributes work across all TBB threads.
void ggml_sycl_cpu_vec_dot_batched(const cpu_vec_dot_batch_item * items, int n_items);

// Lookup the registered host (mmap) pointer for a weight tensor by name.
// Returns nullptr if not registered.
const void * ggml_sycl_cpu_dispatch_get_host_ptr(const char * name);

// HOST_COMPUTE host_task mode: when active, CPU ops run as host_task
// callbacks on gpu_q instead of parallel_for on cpu_q.  Activated when
// GGML_SYCL_HOST_COMPUTE=1 + CPU offload is active.
void   ggml_sycl_host_task_mode_set(bool active);

// BATCHED host_task mode: when active, CPU ops run as direct function calls
// inside a single batched host_task, not individual submissions.
void   ggml_sycl_batched_mode_set(bool active);
bool   ggml_sycl_batched_mode_active();

// ---------------------------------------------------------------------------
// MoE Expert CPU MUL_MAT — compute expert matmuls directly from host RAM
// ---------------------------------------------------------------------------

// Describes a single expert's matmul work for CPU dispatch.
// weight_host is a raw pointer into host RAM (e.g. mmap'd GGUF file or a
// host-pinned arena chunk).  act_host is the activation vector (float,
// length K).  output_host receives the result (float, length N).
//
// llama.cpp-0k543 (C3): weight_lease is a mem_handle that pins the
// underlying arena chunk (if any) for the lifetime of the task.  When
// this task is moved into a CpuExpertPool worker lambda via std::move,
// the handle's move constructor transfers the chunk lease to the worker
// so weight_host cannot be evicted / sycl::free'd mid-compute.  For
// non-arena pointers (mmap-backed, external malloc), the handle is a
// DIRECT no-op — pointers with lifetimes we don't manage need no refcount.
struct cpu_expert_task {
    const void *           weight_host;   // Expert weight data in host RAM (quantized)
    const float *          act_host;      // Activation vector (float32, length K)
    float *                output_host;   // Output buffer (float32, length N)
    const float *          bias = nullptr; // Optional bias vector (float32, length N)
    ggml_type              type;          // Weight quant type (Q4_0, Q8_0, Q6_K, etc.)
    int                    K;             // Input dimension (columns per weight row)
    int                    N;             // Output rows (expert output dimension)
    ggml_sycl::mem_handle  weight_lease{}; // llama.cpp-0k543: arena chunk lease for weight_host
};

// Compute one expert's matmul on CPU, reading weights directly from host RAM.
// output[i] = dot(weight_row[i], quantize(act)) for i in [0, N).
// Uses the existing TBB thread pool for parallel row computation.
// Supports any quantized type with vec_dot (Q4_0, Q8_0, Q6_K, etc.).
void ggml_sycl_cpu_expert_mul_mat(const cpu_expert_task & task);

// Stage-1 host AoS executor. All dynamic storage is supplied by the admitted
// recipe's unified-cache workspace reservation; this path never touches the
// legacy fixed thread_local dispatch buffers.
struct cpu_moe_host_aos_task {
    ggml_sycl::moe_execution_recipe recipe;
    size_t                          admitted_recipe_signature = 0;
    ggml_sycl::mem_handle           weight_lease;
    const float *                   activations = nullptr;  // [rows, K]
    float *                         output = nullptr;       // [rows, N]
    void *                          workspace = nullptr;
    size_t                          workspace_bytes = 0;
    ggml_sycl::mem_handle           workspace_lease;
    size_t                          execution_rows  = 0;  // 0 means all admitted rows
};

// Every refusal ggml_sycl_cpu_moe_host_aos_execute can make, without running anything: a caller that must not refuse
// once its job is queued asks this first, where it can still decline. The executor runs the same check first.
bool ggml_sycl_cpu_moe_host_aos_check(const cpu_moe_host_aos_task &        task,
                                      ggml_sycl::moe_batch_reject_reason * reject = nullptr);

// Runs one task, all of its execution rows, on the calling thread. No production code calls it since plan Task 28
// (llama.cpp-o1hw): the direct route's host leg and ggml_sycl_mul_mat_id's CPU dispatch path both run
// ggml_sycl_cpu_moe_host_aos_execute_batch. It stays as the reference executor that the batch's bit-exactness tests
// (test-sycl-moe-resolved-batch) compare the batch against, task by task.
bool ggml_sycl_cpu_moe_host_aos_execute(const cpu_moe_host_aos_task & task,
                                        ggml_sycl::moe_batch_reject_reason * reject = nullptr);

// Runs Q1_0/NVFP4 host-recipe tasks as one batch: a direct-route host leg's (llama.cpp-lj12, plan Task 27) and the
// recipe job of ggml_sycl_mul_mat_id's CPU dispatch path (llama.cpp-o1hw, plan Task 28). Every task is one row
// (execution_rows == 1) of a Q1_0 or NVFP4 HOST expert in AOS, and all tasks share one type, K and N; tasks may share
// a weight. q8 holds n_tasks rows of ggml_row_size(vec_dot_type, K) bytes, owned by the caller. Each task's activation
// row is quantized once into its q8 row, and output[n] = vec_dot(weight row n, q8 row) is computed over (weight, block
// of rows) items on the CPU arena. Each element is the single vec_dot call that ggml_sycl_cpu_moe_host_aos_execute
// makes, so the result is bit-identical to running the tasks one after another. Every task passes the host recipe's
// check before anything is computed. On the first refusal nothing is written, *reject names the reason and
// *failed_task the task. n_tasks == 0 is a no-op that returns true. Each task's output row must be its own and overlap
// no other task's: the arena's threads write them concurrently.
// let_go, when not null, is read after the checks, at the start of each item and after the items: once it reads
// true, no further item starts (an item already started runs to its end), the rows of the items not run are left
// unwritten, and the call returns false with *reject == NONE, since no task was refused, and *failed_task == n_tasks.
bool ggml_sycl_cpu_moe_host_aos_execute_batch(const cpu_moe_host_aos_task *        tasks,
                                              size_t                               n_tasks,
                                              void *                               q8,
                                              size_t                               q8_bytes,
                                              ggml_sycl::moe_batch_reject_reason * reject      = nullptr,
                                              size_t *                             failed_task = nullptr,
                                              const std::atomic<bool> *            let_go      = nullptr);

// Compute multiple experts concurrently on the CPU thread pool.
// Deduplicates activation quantization: tasks sharing the same act_host pointer
// and K dimension share one quantized copy.  All experts' rows are flattened
// into a single TBB parallel_for for maximum load balancing.
// n_threads is currently unused; thread count is controlled by the global
// TBB arena (see ggml_sycl_cpu_threads_hint). Parameter retained for future
// per-call control.
void ggml_sycl_cpu_expert_mul_mat_batched(
    const cpu_expert_task * tasks, int n_tasks,
    int n_threads = 0);

// The same computation, with the flattened row loop on row_workers, a
// CpuExpertPool's own row-worker set, instead of the shared TBB arena
// (llama.cpp-w4e9). For a type with no multi-row tile, such as every IQ type,
// each row runs the same kernel either way. For Q4_0, Q6_K and MXFP4 a row's
// tile, or the single-row remainder, follows the range it falls in, and the row
// workers' 64-row chunks cut the rows differently from the arena's grain.
void ggml_sycl_cpu_expert_mul_mat_batched(const cpu_expert_task *    tasks,
                                          int                        n_tasks,
                                          ggml_sycl::CpuRowWorkers & row_workers);

// Threads in one row loop: the TBB arena's size, which is GGML_SYCL_CPU_THREADS
// (default hardware threads - 2, at most 32). A CpuExpertPool sizes its row
// workers with it.
int ggml_sycl_cpu_row_loop_threads();

// Host-expert job timing (llama.cpp-b2jc), on under GGML_SYCL_MOE_IDS_COPY_TRACE
// like the decode wait census. Off, it costs one cached flag test per call and
// reads no clock.
bool ggml_sycl_cpu_expert_trace_enabled();

// Phases of the calling thread's last ggml_sycl_cpu_expert_mul_mat_batched()
// call, written only while tracing is on.
struct cpu_expert_batched_phase_times {
    double quant_us   = 0.0;  // serial activation quantize on the calling thread
    double setup_us   = 0.0;  // grouping and row metadata before the parallel loop
    double fanout_us  = 0.0;  // parallel loop entry to the first row range starting on any thread
    double compute_us = 0.0;  // first row range start to the parallel loop's return
    int    rows       = 0;
    int    threads    = 0;    // distinct threads that ran a row range

    int       q8_grouped_tasks = 0;  // tasks sharing a row interval with at least one other task
    int       q8_four_tasks    = 0;  // subset scheduled for the CPU four-activation procedure
    // Weight type of every row above, or GGML_TYPE_COUNT when the call's rows mix
    // types or there are none, and their weight bytes (llama.cpp-y9i6): with
    // compute_us they give the in-model rate of one quant type's kernel.
    ggml_type type       = GGML_TYPE_COUNT;
    uint64_t  bytes      = 0;

    // When compute_us began and ended, in steady_clock ns since its epoch (llama.cpp-j6jf);
    // 0 when the call ran no row loop.
    int64_t t_compute_start_ns = 0;
    int64_t t_compute_end_ns   = 0;
};

cpu_expert_batched_phase_times ggml_sycl_cpu_expert_batched_last_phase_times();

// ---------------------------------------------------------------------------
// CPU PP GEMM — batched GEMM on host-resident quantized weights for PP
// ---------------------------------------------------------------------------

// Compute batched GEMM on host-resident quantized weights for PP (large M).
// Primary path: quantize activations (F32 -> Q8_0), then parallel vec_dot
// per output element.  Falls back to dequant-to-F32 + dnnl_sgemm if vec_dot
// is unavailable for the weight type.
// weight_host: raw pointer to quantized weight rows [N rows, each ggml_row_size bytes]
// src1_host:   F32 activation matrix [M, K] row-major
// dst_host:    F32 output matrix [M, N] row-major
// Returns true on success, false if unsupported (no vec_dot or dequant function)
bool ggml_sycl_cpu_pp_gemm(ggml_type weight_type,
                            const void * weight_host, int64_t N, int64_t K,
                            const float * src1_host, int64_t M,
                            float * dst_host, int64_t ldc);

// ---------------------------------------------------------------------------
// Mixed-Precision Cache Miss Loading (HOBBIT-style)
// ---------------------------------------------------------------------------

// Precision mode for cache-miss expert computation.
enum class expert_miss_precision {
    FULL  = 0,   // Always use full precision (Q4_0/Q6_K as-is)
    MIXED = 1,   // Use INT4 for burst misses (>threshold per layer)
};

// Return the configured miss precision mode (always MIXED).
expert_miss_precision ggml_sycl_expert_miss_precision_mode();

// Return the burst miss threshold (always 3).
// When miss count per layer exceeds this, mixed precision activates.
int ggml_sycl_expert_miss_burst_threshold();

// Compute multiple experts with adaptive precision based on miss count.
// When n_tasks > burst_threshold AND mode == MIXED, experts beyond the
// threshold are computed at reduced precision (truncated INT4 from Q4_0).
// First burst_threshold experts always use full precision.
void ggml_sycl_cpu_expert_mul_mat_adaptive(
    const cpu_expert_task * tasks, int n_tasks,
    int n_miss_total);

// ---------------------------------------------------------------------------
// Fused Gate+Up+SiLU MoE Expert Kernel
// ---------------------------------------------------------------------------
// Computes output[i] = SiLU(dot(W_gate[i], act)) * dot(W_up[i], act)
// in a single pass over the activation, halving DRAM bandwidth for the
// gate+up phase compared to separate matmuls.
//
// For each output row, both gate and up weight rows are read and dotted
// against a shared quantized activation. The SiLU activation function
// (x * sigmoid(x)) and element-wise multiply are applied inline.

enum cpu_expert_fused_act {
    CPU_EXPERT_FUSED_ACT_SILU       = 0,  // SiLU(gate) * up (standard)
    CPU_EXPERT_FUSED_ACT_SWIGLU_OAI = 1,  // clamp(gate)/(1+exp(-gate*alpha)) * (1+clamp(up))
};

struct cpu_expert_fused_task {
    const void *         weight_gate;         // Gate projection weights in host RAM (quantized)
    const void *         weight_up;           // Up projection weights in host RAM (quantized)
    const float *        act_host;            // Activation vector (float32, length K)
    float *              output_host;         // Output buffer (float32, length N)
    ggml_type            type;                // Weight quant type (must match for gate and up)
    int                  K;                   // Input dimension (columns per weight row)
    int                  N;                   // Output rows (intermediate dimension)
    const float *        bias_gate   = nullptr; // Gate bias vector (float32, length N, or nullptr)
    const float *        bias_up     = nullptr; // Up bias vector (float32, length N, or nullptr)
    cpu_expert_fused_act act_variant = CPU_EXPERT_FUSED_ACT_SILU;
    float                alpha       = 0.0f;  // Alpha for swiglu_oai (default 1.702)
    float                limit       = 0.0f;  // Clamp limit for swiglu_oai (default 7.0)
};

// Compute one expert's fused gate+up+SiLU on CPU.
// output[i] = SiLU(dot(W_gate[i], act)) * dot(W_up[i], act) for i in [0, N).
void ggml_sycl_cpu_expert_fused_gate_up_silu(const cpu_expert_fused_task & task);

// Batch version: compute multiple fused expert tasks concurrently.
// Deduplicates activation quantization for tasks sharing the same act_host.
void ggml_sycl_cpu_expert_fused_gate_up_silu_batched(
    const cpu_expert_fused_task * tasks, int n_tasks);

#endif // GGML_SYCL_CPU_DISPATCH_HPP

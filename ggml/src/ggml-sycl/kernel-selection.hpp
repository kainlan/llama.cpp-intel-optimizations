// Kernel selection types and functions for SYCL MUL_MAT operations.
// This header exposes the kernel selection interface for testing.

#pragma once

#include <optional>
#include "ggml.h"

struct ggml_backend_sycl_context;

// Kernel types for MUL_MAT operations
enum class ggml_sycl_mul_mat_kernel {
    DMMV_SOA,
    DMMV_COALESCED,
    MMVQ_COALESCED,
    MMVQ_SOA,
    MMVQ_AOS,
    XMX_GEMM_TILED,
    XMX_GEMM_AOS,
    MMQ_COALESCED,
    MMQ_SOA,
    MMQ_AOS,
    ONEDNN_AOS,
    ONEDNN_COALESCED,
    ONEDNN_SOA,  // llama.cpp-nz1k: SOA oneDNN PP arm; Q8_0 tries WoQ-int8 first
    UNIFIED_MATMUL,
};

// Parse GGML_SYCL_FORCE_KERNEL environment variable
// Returns nullopt if unset or invalid value
std::optional<ggml_sycl_mul_mat_kernel> ggml_sycl_parse_force_kernel();

// GGML_SYCL_FORCE_KERNEL, parsed once.
const std::optional<ggml_sycl_mul_mat_kernel> & ggml_sycl_force_kernel_env();

// The kernel a diagnostic override asks for on this op: `force_kernel` (source "Forced"), else the entry of the
// dispatch tuning file (source "Tuned"), else nullopt (source nullptr). The selection below reads it, and so do the
// prompt groups, which decline when it is set.
std::optional<ggml_sycl_mul_mat_kernel> ggml_sycl_mul_mat_kernel_override(
    const ggml_tensor *                     src0,
    const ggml_tensor *                     src1,
    std::optional<ggml_sycl_mul_mat_kernel> force_kernel,
    const char *&                           source);

// Unified kernel selection for MUL_MAT operations
// Both layout selection (at finalization time) and dispatch (at runtime)
// should call this function to ensure consistent priority logic.
//
// Parameters:
//   ctx: The backend context. The selection asks it whether the oneDNN WoQ int8 arm serves a Q8_0 product of few rows
//        (llama.cpp-jn7l). A caller without one passes nullptr and such a product keeps MMVQ.
//   src0: Weight tensor (quantized type like Q4_0, Q8_0)
//   src1: Activation tensor (typically F32)
//   device: Device ID for the operation
//   force_kernel: Override from env var or benchmark, or std::nullopt for none
//   dst: The MUL_MAT node. The oneDNN f16 dequant arm serves the MMQ types it takes at PP batch only at the node's
//        default accumulator precision (llama.cpp-h9c8), so a caller without the node passes nullptr and those types
//        keep MMQ. It has no default so that a call which forgets the node does not compile, rather than quietly
//        keeping MMQ. force_kernel has no default either, because a defaulted parameter cannot precede dst.
//
// Returns:
//   The preferred kernel, or nullopt if no eligible kernel found
std::optional<ggml_sycl_mul_mat_kernel> ggml_sycl_select_preferred_kernel(
    ggml_backend_sycl_context *             ctx,
    const ggml_tensor *                     src0,
    const ggml_tensor *                     src1,
    int                                     device,
    std::optional<ggml_sycl_mul_mat_kernel> force_kernel,
    const ggml_tensor *                     dst);

// Get the kernel name as a string (for debugging/logging)
const char * ggml_sycl_mul_mat_kernel_name(ggml_sycl_mul_mat_kernel kernel);

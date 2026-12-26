//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_CONVERT_HPP
#define GGML_SYCL_CONVERT_HPP

#include "common.hpp"
#include "dequant-q8-soa-plan.hpp"

template <typename T>
using to_t_sycl_t = void (*)(const void * __restrict__ x, T * __restrict__ y, int64_t k, dpct::queue_ptr stream);
typedef to_t_sycl_t<float>      to_fp32_sycl_t;
typedef to_t_sycl_t<sycl::half> to_fp16_sycl_t;

// full_tensor: Set to false when processing row slices to disable SoA-aware kernels
// (SoA kernels compute d_offset from k, which is wrong for row slices)
to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst, bool full_tensor = true);
// Select the dequant for bytes known to be in `layout` -- the layout the operand was
// resolved in, not the one tensor->extra records. Use this wherever the caller holds a
// resolved view (ggml_sycl_resolve), so the kernel follows the materialized bytes.
to_fp16_sycl_t ggml_get_to_fp16_sycl_for_layout(ggml_type type, layout_mode layout);
to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor * dst, bool full_tensor = true);

#ifdef GGML_SYCL_HAS_BF16
typedef to_t_sycl_t<sycl::ext::oneapi::bfloat16> to_bf16_sycl_t;
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * dst);
#endif

// Nc = Non-contiguous
template <typename T>
using to_t_nc_sycl_t = void (*)(const void * x, T * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
                                   int64_t s01, int64_t s02, int64_t s03, dpct::queue_ptr queue);

typedef to_t_nc_sycl_t<sycl::half> to_fp16_nc_sycl_t;
to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type);

// ggml_fp32_to_f8_e4m3 for device code: the same steps, with the frexpf of a normal value read from its bits.
// AOT device images have no frexpf, and the kernels that call it share an image with every ADD and REPEAT kernel
// (binbcast.cpp), so none of those could load.
static inline uint8_t ggml_sycl_fp32_to_f8_e4m3(float x) {
    const uint8_t sign = sycl::signbit(x) ? 0x80 : 0;
    x                  = sycl::fabs(x);
    if (sycl::isnan(x)) {
        return 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (sycl::isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) ggml_round_to_nearest_even(x * 512.0f);
    }
    // x >= 2^-6 is normal: frexpf gives exponent (biased - 126) and twice its mantissa is x with exponent 0
    const uint32_t bits        = sycl::bit_cast<uint32_t>(x);
    const float    mantissa    = sycl::bit_cast<float>((bits & 0x7FFFFFu) | 0x3F800000u);
    int            encoded_exp = (int) ((bits >> 23) & 0xFF) - 126 + 6;
    int            encoded_man = ggml_round_to_nearest_even((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
}

template<typename dst_t, typename src_t>
 inline dst_t ggml_sycl_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr (std::is_same_v<dst_t, ggml_fp8_e4m3_t>) {
        // ggml_fp8_e4m3_t is a struct, so this branch comes before the float(x) paths
        return { ggml_sycl_fp32_to_f8_e4m3(float(x)) };
    } else if constexpr (std::is_same_v<src_t, ggml_fp8_e4m3_t>) {
        return dst_t(ggml_f8_e4m3_to_fp32(x.bits));
#ifdef GGML_SYCL_HAS_BF16
    } else if constexpr (std::is_same_v<dst_t, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::bfloat16(float(x));
    } else if constexpr (std::is_same_v<src_t, sycl::ext::oneapi::bfloat16>) {
        return static_cast<float>(x);
#endif
    } else if constexpr (std::is_same_v<src_t, sycl::float2> && std::is_same_v<dst_t, sycl::half2>) {
        return x.template convert<sycl::half, sycl::rounding_mode::rte>();
#ifdef GGML_SYCL_HAS_BF16
    } else if constexpr (std::is_same_v<src_t, sycl::float2> &&
                         std::is_same_v<dst_t, sycl::vec<sycl::ext::oneapi::bfloat16, 2>>) {
        return {x.x, x.y};
#endif
    } else if constexpr(std::is_same_v<dst_t, int32_t>) {
        return int32_t(x);
    } else {
        return float(x);
    }
}


// =============================================================================
// Q4_0 Coalesced Layout Reorder Functions
// =============================================================================
// These functions convert Q4_0 data between different memory layouts:
//
// AoS (Array of Structures): Original block_q4_0 format
//   [block0: d,qs[16]][block1: d,qs[16]]...
//
// Coalesced: Warp-optimized layout for GPU memory access
//   Tiles of MMVQ_COALESCED_TILE_BLOCKS blocks with interleaved qs for coalesced access:
//   [tile0: qs interleaved, d values][tile1...]
//
// SoA (Structure of Arrays): Intermediate format
//   [all qs bytes contiguous][all d values contiguous]
// =============================================================================

// Convert Q4_0 from AoS (block_q4_0) to SoA layout
void reorder_q4_0_aos_to_soa_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// Convert Q8_0 from AoS (block_q8_0) to the SoA layout of q8-scale-plane.hpp: the quants in block order, then
// one [ne00/32][matrix_rows] scale plane per matrix. total_rows counts the rows of every matrix in the buffer
// (total_rows % matrix_rows == 0). src and dst must not overlap.
void reorder_q8_0_aos_to_soa_kbn_sycl(const void *    src,
                                      void *          dst,
                                      int64_t         ne00,
                                      int64_t         total_rows,
                                      int64_t         matrix_rows,
                                      dpct::queue_ptr stream);

// Convert Q4_K from AoS (block_q4_K) to SoA layout
void reorder_q4_k_aos_to_soa_sycl(
    const void * src,
    void * dst,
    int64_t nblocks,
    dpct::queue_ptr stream);

// Convert Q6_K from AoS (block_q6_K) to SoA layout
void reorder_q6_k_aos_to_soa_sycl(
    const void * src,
    void * dst,
    int64_t nblocks,
    dpct::queue_ptr stream);

// Convert MXFP4 from AoS (block_mxfp4) to SoA layout
void reorder_mxfp4_aos_to_soa_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// Convert Q4_0 from AoS (block_q4_0) to Coalesced layout
void reorder_q4_0_aos_to_coalesced_sycl(
    const void * src,
    void * dst,
    int64_t ne00,  // number of elements per row
    int64_t ne01,  // number of rows
    dpct::queue_ptr stream);

// Convert Q8_0 from AoS (block_q8_0) to Coalesced layout
void reorder_q8_0_aos_to_coalesced_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// Convert MXFP4 from AoS (block_mxfp4) to Coalesced layout
void reorder_mxfp4_aos_to_coalesced_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// Convert Q6_K from AoS (block_q6_K) to Coalesced layout
void reorder_q6_k_aos_to_coalesced_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// Dequantize Q4_0 COALESCED→row-major FP16 (for oneDNN PP path)
void dequantize_row_q4_0_coalesced_to_fp16_rowmajor(
    const void * src,
    sycl::half * dst,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

// A range of rows of a Q4_0 SOA plane to row-major f16: `qs` is the first block's nibbles, `scales` its scale in the
// plane's scale array (which starts after the nibbles of every row of the plane), `n_elems` a multiple of QK4_0.
void dequantize_rows_q4_0_soa_to_fp16(const void *    qs,
                                      const void *    scales,
                                      sycl::half *    dst,
                                      int64_t         n_elems,
                                      dpct::queue_ptr stream);

void dequantize_row_q4_0_soa_to_fp16_rowmajor(
    const void * src,
    sycl::half * dst,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

void dequantize_row_q8_0_coalesced_to_fp16_rowmajor(
    const void * src,
    sycl::half * dst,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

// llama.cpp-dkw0: fp32 sibling used directly by the legacy to_fp32 call site.
void dequantize_row_q8_0_coalesced_to_fp32_rowmajor(
    const void * src,
    float * dst,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

// Q8_0 SOA to row-major f16. src is a complete SOA buffer of total_rows rows whose scale planes have
// matrix_rows rows each (q8-scale-plane.hpp); total_rows % matrix_rows == 0. matrix < 0 converts every row;
// otherwise dst receives the matrix_rows rows of that matrix only.
void dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor(const void *    src,
                                                  sycl::half *    dst,
                                                  int             blocks_per_row,
                                                  int             total_rows,
                                                  int             matrix_rows,
                                                  dpct::queue_ptr stream,
                                                  sycl::event *   out_event = nullptr,
                                                  int             matrix    = -1);

// llama.cpp-hz8c: the sg4 kernel of the converter above, submitted alone. The caller guarantees the geometry
// ggml_sycl_q8_0_soa_fp16_sg4_eligible() checks for the rows it launches (q8-soa-fp16-sg4.hpp); the
// production converter dispatches to it, and the device test calls it directly. Records nothing.
sycl::event dequantize_q8_0_soa_kbn_to_fp16_sg4(const void *    src,
                                                sycl::half *    dst,
                                                int             blocks_per_row,
                                                int             total_rows,
                                                int             matrix_rows,
                                                dpct::queue_ptr stream,
                                                int             matrix = -1);

// Convert rows [first, first + count) of a complete contiguous one-matrix Q8_0 SOA
// weight [rows][k] (scale plane of `rows` rows) to a compact [count][k] f16 buffer. Pass the unshifted
// source and the actual capacities of the two disjoint, device-accessible
// buffers in bytes. The caller owns both buffers through completion. Returns
// the raw conversion event, or nullopt on rejection before submission.
std::optional<sycl::event> ggml_sycl_dequant_q8_0_window_to_fp16(sycl::queue & stream,
                                                                 layout_mode   layout,
                                                                 const void *  src,
                                                                 size_t        src_bytes,
                                                                 sycl::half *  dst,
                                                                 size_t        dst_bytes,
                                                                 int64_t       k,
                                                                 int64_t       rows,
                                                                 int64_t       first,
                                                                 int64_t       count);

// Dequantize MXFP4 SOA→row-major FP16 (for oneDNN PP path)
void dequantize_row_mxfp4_soa_to_fp16_rowmajor(
    const void * src,
    sycl::half * dst,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream,
    sycl::event * out_event = nullptr);

// Repack MXFP4 SOA -> WOQ: de-interleave the intra-block j/j+16 nibble
// packing into sequential nibble order and transpose expert-row-major into
// oneDNN's {K,N} nibble / {K/QK_MXFP4,N} e8m0-scale layout (for the oneDNN
// f4_e2m1 grouped-scale WOQ matmul path; see convert.cpp for the exact index
// derivation). K = blocks_per_row * QK_MXFP4, N = nrows.
void repack_mxfp4_soa_to_woq(
    const void * src,
    uint8_t * dst_nibbles,
    uint8_t * dst_scales,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

// Repack MXFP4 XMX_TILED -> WOQ: inverts the tiled materializer's byte
// layout (ggml_sycl::moe_tile_convert::reorder_mxfp4_to_xmx_tiled /
// reorder_mxfp4_aos_to_xmx_tiled, moe-tile-convert.cpp) into the SAME
// destination layout as repack_mxfp4_soa_to_woq above (see convert.cpp for
// the exact index derivation). K = blocks_per_row * QK_MXFP4, N = nrows.
// tile_n_total is the device's XMX tile width (caps.N * optimal_tiles_n),
// passed by the caller -- not hardcoded here, since it is caps-dependent.
void repack_mxfp4_xmx_tiled_to_woq(
    const void * src_tiled,
    uint8_t * dst_nibbles,
    uint8_t * dst_scales,
    int blocks_per_row,
    int nrows,
    int tile_n_total,
    dpct::queue_ptr stream);

// Upper bound on expert slots batched into one WOQ repack launch by the
// *_batched entry points below (llama.cpp-1lon). The per-slot source
// pointers are passed as a fixed-capacity array captured BY VALUE into the
// kernel lambda -- an ordinary SYCL kernel argument, not a new device
// allocation or H2D buffer upload -- so this bounds that array's size, not
// any allocation. GPT-OSS 20B (the only shipped MXFP4 MoE shape today) uses
// at most 32 active slots per dispatch.
//
// Measured hard ceiling (Battlemage/bmg_g21, oneAPI 2026.1.1): the backend
// compiler rejects a kernel once its TOTAL captured-argument size exceeds
// 2048 bytes ("Total size of kernel arguments exceeds limit"); a 256-slot
// table alone (256 * 8B = 2 KiB) already exceeds it once the destination
// pointer/strides/shape scalars are added (measured 2084-2108 bytes,
// depending on kernel). 128 slots (1 KiB) leaves ~1 KiB of headroom for
// those scalars -- 4x GPT-OSS 20B's current max with margin to spare. The
// ggml-sycl.cpp call site falls back to the pre-1lon per-slot repack loop
// whenever a dispatch's active-slot count exceeds this, so correctness for
// any larger MoE expert count is unaffected -- only the batching speedup is.
constexpr int GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS = 128;

// Batched SOA MXFP4 -> WOQ repack: repacks every active expert slot's
// weights with ONE kernel launch (an added expert-slot grid dimension)
// instead of repack_mxfp4_soa_to_woq's one launch per slot. Per-slot index
// math is identical to the per-slot form; only the source pointer and the
// destination slot offset vary across slots -- everything else
// (blocks_per_row, nrows/N, weight_slot_bytes, woq_nibble_slot_bytes) is a
// per-tensor-dispatch constant shared by every slot. `srcs` is an array of
// `n_slots` per-expert source pointers (n_slots <= GGML_SYCL_MXFP4_WOQ_
// REPACK_MAX_SLOTS); `dst_weight_base` is the batched WOQ scratch base
// (slot s writes at dst_weight_base + s*weight_slot_bytes for nibbles, plus
// woq_nibble_slot_bytes for scales -- same layout repack_mxfp4_soa_to_woq's
// caller already builds per slot).
void repack_mxfp4_soa_to_woq_batched(
    const void * const * srcs,
    int n_slots,
    uint8_t * dst_weight_base,
    size_t weight_slot_bytes,
    size_t woq_nibble_slot_bytes,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream);

// Batched XMX_TILED MXFP4 -> WOQ repack: same batching as
// repack_mxfp4_soa_to_woq_batched above, for the tiled source layout (see
// repack_mxfp4_xmx_tiled_to_woq for the per-slot index derivation).
void repack_mxfp4_xmx_tiled_to_woq_batched(
    const void * const * srcs,
    int n_slots,
    uint8_t * dst_weight_base,
    size_t weight_slot_bytes,
    size_t woq_nibble_slot_bytes,
    int blocks_per_row,
    int nrows,
    int tile_n_total,
    dpct::queue_ptr stream);

// Coalesced (SLM-tiled transpose) forms of the two repack functions above
// (perf-recovery epic, track D, llama.cpp-0vqt): read/write in each
// direction's native (coalesced) axis, bridged through workgroup-local
// memory, instead of the byte-granularity scattered transpose the
// functions above perform. Byte-for-byte identical output to their
// non-coalesced counterparts in all cases -- each falls back to the
// original kernel whenever its fast-path precondition doesn't hold (N %
// 16 == 0 for the SOA forms; tile_n_total == 16 EXACTLY and N %
// tile_n_total == 0 for the XMX_TILED forms -- tightened from "even" in
// iteration 3, since the write phase's uint64 store always writes a full
// 8-byte row and would zero-pad past a narrower row into the next n-tile
// group's bytes), so the speedup is scoped but correctness is not. See
// convert.cpp for the exact tiling derivation.
// llama.cpp-iikr (sycl-kernel-profiler extension cycle): `device` is a
// DEFAULTED trailing parameter (-1 = unknown/unset), added purely to label
// the ggml_sycl_kernel_profile_record_event calls these four functions now
// make internally when GGML_SYCL_KERNEL_PROFILE is set -- it does not
// change these functions' return type or existing call sites (including
// tests/test-sycl-mxfp4-woq-*-repack.cpp, which is out of this task's file
// scope and compiles unchanged against the default). Deliberately NOT an
// event-returning signature change -- see convert.cpp's definitions for why
// that would be the wrong fix even if the scope allowed it (mirrors the
// gemm_events barrier-timing trap in gemm.hpp/ggml-sycl.cpp).
void repack_mxfp4_soa_to_woq_coalesced(
    const void * src,
    uint8_t * dst_nibbles,
    uint8_t * dst_scales,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream,
    int device = -1);

void repack_mxfp4_soa_to_woq_coalesced_batched(
    const void * const * srcs,
    int n_slots,
    uint8_t * dst_weight_base,
    size_t weight_slot_bytes,
    size_t woq_nibble_slot_bytes,
    int blocks_per_row,
    int nrows,
    dpct::queue_ptr stream,
    int device = -1);

void repack_mxfp4_xmx_tiled_to_woq_coalesced(
    const void * src_tiled,
    uint8_t * dst_nibbles,
    uint8_t * dst_scales,
    int blocks_per_row,
    int nrows,
    int tile_n_total,
    dpct::queue_ptr stream,
    int device = -1);

void repack_mxfp4_xmx_tiled_to_woq_coalesced_batched(
    const void * const * srcs,
    int n_slots,
    uint8_t * dst_weight_base,
    size_t weight_slot_bytes,
    size_t woq_nibble_slot_bytes,
    int blocks_per_row,
    int nrows,
    int tile_n_total,
    dpct::queue_ptr stream,
    int device = -1);

// Stored NVFP4 (block_nvfp4 rows, AOS) of n_slots experts -> the stored-order WOQ planes oneDNN reads as f4_e2m1
// weights {B,K,N} with strides {K*N,1,K} and f16 scales {B,K/16,N} with strides {(K/16)*N,N,1}:
//   nibble (k, n) of slot s at byte dst_nibbles + s*(N*K/2) + (n*K + k)/2, even k in the low nibble;
//   scale  (g, n) of slot s at half  dst_scales  + s*(K/16)*N + g*N + n, value = 2 * ggml_sycl_ue4m3_to_fp32(d)
//   (ggml_sycl_ue4m3_to_fp32 returns half the E4M3 value; E2M1 codes pass through unchanged).
// srcs may hold more than GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS entries: the entry launches ceil(n_slots/MAX) times.
void repack_nvfp4_to_woq_nk_batched(const void * const * srcs,
                                    int                  n_slots,
                                    uint8_t *            dst_nibbles,
                                    sycl::half *         dst_scales,
                                    int                  k,
                                    int                  n,
                                    dpct::queue_ptr      stream,
                                    int                  device = -1);

// Convert Q4_0 from Coalesced layout to SoA layout (for testing/debugging)
void reorder_q4_0_coalesced_to_soa_sycl(
    const void * src,
    void * dst,
    int64_t ne00,
    int64_t ne01,
    dpct::queue_ptr stream);

// True if ggml_sycl_dequant_batch_to_fp16 supports (type, layout).
// Q8_0 SOA is batched by default: GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=0 turns it off.
bool ggml_sycl_dequant_batch_supports_layout(ggml_type type, layout_mode layout);

// Most experts one ggml_sycl_dequant_batch_to_fp16 launch takes. Their source
// pointers travel as kernel argument bytes, and the backend compiler refuses a
// kernel whose arguments pass 2048 bytes (measured, see
// GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS): 128 pointers are 1 KiB, which leaves
// the rest for the destination and shape arguments.
constexpr size_t GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS = 128;

// Dequantizes n_experts identically-shaped experts from srcs[e] into
// dst_base + e * weight_elems (in halves) in a single SYCL kernel launch.
// Each source must be a complete expert in the same materialized layout:
// Q8_0 SOA has its own signed-byte plane followed by its own [ne00/32][ne01]
// half scale plane, never a row slice or a plane shared across experts. srcs is a host
// array of 1 to GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS device pointers; the launch
// copies it into its kernel arguments, so the array need not outlive the call
// and the device reads no pointer table. Returns an engaged event on success,
// or std::nullopt, having submitted nothing, if (type, layout) has no batched
// kernel, the shape does not fit it, n_experts is out of range or a source is
// null (the caller falls back to the per-expert loop).
std::optional<sycl::event> ggml_sycl_dequant_batch_to_fp16(sycl::queue &                    stream,
                                                           ggml_type                        type,
                                                           layout_mode                      layout,
                                                           const void * const *             srcs,
                                                           size_t                           n_experts,
                                                           sycl::half *                     dst_base,
                                                           int64_t                          weight_elems,
                                                           int64_t                          ne00,
                                                           int64_t                          ne01,
                                                           const std::vector<sycl::event> & deps,
                                                           ggml_sycl::q8_soa_dequant_variant variant =
                                                               ggml_sycl::k_q8_soa_dequant_variant);

// The sub-group sizes (bit n = size 1 << n, sizes 16 and 32 only) that ggml_sycl_dequant_batch_to_fp16's Q8_0 SOA
// variants can require of this queue's device. `variant` above is a test seam: production passes the default, and
// a variant the launch does not admit (dequant-q8-soa-plan.hpp) runs the reference kernel.
uint32_t ggml_sycl_q8_soa_dequant_sub_group_mask(sycl::queue & stream);

// Dequantizes one ne00 x ne01 expert matrix from src_device into fp16 at dst,
// returning the real kernel sycl::event directly without ext_oneapi_get_last_event(),
// or std::nullopt if (type, layout) is unsupported.
std::optional<sycl::event> ggml_sycl_dequant_single_to_fp16(
    sycl::queue & stream,
    ggml_type     type,
    layout_mode   layout,
    const void *  src_device,
    sycl::half *  dst,
    int64_t       weight_elems,
    int64_t       ne00,
    int64_t       ne01);

#endif  // GGML_SYCL_CONVERT_HPP

//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_FATTN_COMMON_HPP
#define GGML_SYCL_FATTN_COMMON_HPP

#include "common.hpp"
#include "fattn-rel.hpp"
#include "presets.hpp"

// Flash Attention constants
#define FATTN_KQ_STRIDE       256
#define SOFTMAX_FTZ_THRESHOLD -20.0f  // Softmax exp. values smaller than this are flushed to zero
// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range
// representable by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
#define FATTN_KQ_MAX_OFFSET   0.6931f  // log(2)

// A -inf mask value marks a KV cell that does not exist for that query: a
// freed cell, another sequence's cell, the pad past the used window. The CPU
// reference never reads such a cell, so its K and V rows may hold anything,
// NaN and Inf included. A kernel must therefore not ADD the mask to the score
// (NaN + -inf is NaN) and must not multiply the cell's V row by weight 0
// (0 * NaN is NaN).
static inline bool fattn_mask_is_dead(sycl::half mask_val) {
    return static_cast<float>(mask_val) == -INFINITY;
}

// The masked score: exactly -inf for a dead cell, whatever the QK^T value was.
static inline float fattn_mask_apply(float score, float slope, sycl::half mask_val) {
    return fattn_mask_is_dead(mask_val) ? -INFINITY : score + slope * static_cast<float>(mask_val);
}

// True when all n_rows query rows mask KV cell kv with -inf. The rows are the
// ones the calling work-group covers, so "dead" is decided per tile at run
// time, never globally.
//
// A cell masked for only SOME rows of the tile (a causal mask in prefill) is
// not dead, and its V is kept. If that V is non-finite, the rows that see it
// get NaN, as on the CPU, and the tile multiply also carries the NaN into the
// rows of the same tile that mask it, where the CPU is finite. This is a
// deliberate deviation. The alternative, zeroing the value, would give the
// rows that see it a finite, wrong result and hide real garbage in the
// cache. The spill keeps it visible, and it is confined to one tile of rows
// that already contains a NaN answer: the n_rows the test spans, which is the
// work-group's query rows, since all of them multiply the same V row. That is
// up to ncols rows, 32 for the XMX-v2 float-accumulator prompt leaf at
// ncols=32 (Inkling task 23, S3), where it was 16 before.
static inline bool fattn_mask_is_dead_for_rows(const sycl::half * mask, int64_t row_stride, int n_rows, int kv) {
    if (mask == nullptr || n_rows <= 0) {
        return false;
    }
    for (int j = 0; j < n_rows; ++j) {
        if (!fattn_mask_is_dead(mask[j * row_stride + kv])) {
            return false;
        }
    }
    return true;
}

// V loads for kernels that multiply a whole V tile on the matrix engine
// (S @ V). Such a kernel cannot select per element, so a dead cell's weight-0
// column still meets its V row, and 0 * NaN is NaN. A cell masked for every
// query row of the work-group (fattn_mask_is_dead_for_rows) contributes
// nothing, so zeroing its non-finite V is exact. The mask is read only for a
// non-finite value. A partially masked cell keeps its V; see
// fattn_mask_is_dead_for_rows for why that NaN may spill within the tile.
static inline sycl::half fattn_v_zero_if_dead(sycl::half         v,
                                              const sycl::half * mask,
                                              int64_t            row_stride,
                                              int                n_rows,
                                              int                kv) {
    if (!sycl::isfinite(static_cast<float>(v)) && fattn_mask_is_dead_for_rows(mask, row_stride, n_rows, kv)) {
        return sycl::half(0.0f);
    }
    return v;
}

static inline sycl::half4 fattn_v_zero_if_dead(sycl::half4        v,
                                               const sycl::half * mask,
                                               int64_t            row_stride,
                                               int                n_rows,
                                               int                kv) {
    const bool finite = sycl::isfinite(static_cast<float>(v.x())) && sycl::isfinite(static_cast<float>(v.y())) &&
                        sycl::isfinite(static_cast<float>(v.z())) && sycl::isfinite(static_cast<float>(v.w()));
    if (!finite && fattn_mask_is_dead_for_rows(mask, row_stride, n_rows, kv)) {
        return sycl::half4(0.0f);
    }
    return v;
}

// The form for a copy that moves eight V halves at once, as the four dwords of
// a 16-byte load. Each non-finite half of a dead cell becomes +0 and every other
// half keeps its bits, which is what the half overload does element by element,
// so a 16-byte copy and a scalar copy fill SLM with the same bits. (The half4
// overload zeroes all four halves of a vector that holds any non-finite one,
// finite ones included: in a dead cell that changes no output, but it does not
// give the scalar copy's bits.) A half is non-finite exactly when its five
// exponent bits are all set.
static inline sycl::uint4 fattn_v8_zero_if_dead(sycl::uint4        v,
                                                const sycl::half * mask,
                                                int64_t            row_stride,
                                                int                n_rows,
                                                int                kv) {
    sycl::uint4 nonfinite(0u);
    bool        any = false;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w  = v[q];
        const uint32_t lo = (w & 0x00007C00u) == 0x00007C00u ? 0x0000FFFFu : 0u;
        const uint32_t hi = (w & 0x7C000000u) == 0x7C000000u ? 0xFFFF0000u : 0u;
        nonfinite[q]      = lo | hi;
        any               = any || (lo | hi) != 0u;
    }
    if (any && fattn_mask_is_dead_for_rows(mask, row_stride, n_rows, kv)) {
        v &= ~nonfinite;
    }
    return v;
}

// The softmax flush-to-zero test: true when exp(diff) is flushed to 0. It is
// written `diff < T` so that a NaN diff (a visible cell with a non-finite
// score) compares false and is NOT flushed: it propagates as on the CPU
// reference. The complementary spelling `diff >= T ? exp : 0` flushes NaN to a
// weight of 0 and hides it. Callers therefore test this predicate rather than
// spell the comparison themselves.
static inline bool fattn_ftz_flushes(float diff) {
    return diff < SOFTMAX_FTZ_THRESHOLD;
}

static inline float fattn_exp_ftz(float diff) {
    return fattn_ftz_flushes(diff) ? 0.0f : sycl::exp(diff);
}

// Softmax weight slots read back by a scalar P x V loop. A dead cell is
// stored as FATTN_DEAD_WEIGHT, which no exp() produces, so the V loop skips
// exactly the dead cells. "Dead" means a -inf MASK (fattn_mask_is_dead), read
// where the mask is applied. It must not be inferred from the weight or the
// score: a VISIBLE cell whose weight underflowed to 0, or whose QK^T is itself
// -inf (a -Inf K element), still meets its V on the CPU reference (0 * V is
// added), and 0 * NaN is NaN there.
static constexpr float FATTN_DEAD_WEIGHT = -1.0f;

static inline float fattn_weight_mark_dead(bool dead, float weight) {
    return dead ? FATTN_DEAD_WEIGHT : weight;
}

// A NaN weight (a visible non-finite score) compares false, so it is never
// skipped and propagates as on the CPU.
static inline bool fattn_weight_is_dead(float weight) {
    return weight < 0.0f;
}

// The weight's contribution to the softmax denominator.
static inline float fattn_weight_sum_term(float weight) {
    return fattn_weight_is_dead(weight) ? 0.0f : weight;
}

// Default thread configuration for flash attention vector kernel
#define FATTN_VEC_NTHREADS    128

// Supported head dimensions
constexpr bool fattn_vec_supports_head_dim(int D) {
    return D == 64 || D == 128 || D == 256;
}

// Note: get_alibi_slope is defined in common.hpp

// Compute dot product of Q and K vectors for F16 type
template <int D, int nthreads>
static inline float vec_dot_fattn_vec_KQ_f16(
    const sycl::half * K_h, const sycl::half2 * Q_h2, int tid) {

    float sum = 0.0f;

    // Each thread processes D/(2*nthreads) half2 elements
    #pragma unroll
    for (int i = tid; i < D/2; i += nthreads) {
        sycl::half2 k_val = *reinterpret_cast<const sycl::half2*>(&K_h[i * 2]);
        sycl::half2 q_val = Q_h2[i / nthreads];

        // Dot product: sum += k.x * q.x + k.y * q.y
        sum += static_cast<float>(k_val.x()) * static_cast<float>(q_val.x());
        sum += static_cast<float>(k_val.y()) * static_cast<float>(q_val.y());
    }

    return sum;
}

// Dequantize V values from F16 to float2
template <int V_rows_per_thread>
static inline void dequantize_V_f16(
    const sycl::half * V_h, sycl::float2 * dst, int base_idx) {

    #pragma unroll
    for (int i = 0; i < V_rows_per_thread / 2; ++i) {
        int idx = base_idx + i * 2;
        dst[i].x() = static_cast<float>(V_h[idx]);
        dst[i].y() = static_cast<float>(V_h[idx + 1]);
    }
}

// Flash attention parameters structure
struct fattn_params {
    // Rows per tile when the oneDNN path may run this op as causal row tiles, each against its K/V prefix
    // (fattn-causal-tile.hpp). Set only after the mask was read and proven to be the start-0 causal mask; 0 = untiled.
    int32_t      causal_tile_rows = 0;
    const char * Q;
    const char * K;
    size_t K_handle_hash = 0;
    bool K_handle_valid = false;
    size_t K_view_offs = 0;
    const char * V;
    const char * mask;
    const char * sinks;  // Attention sinks tensor (src[4])
    float * dst;

    // Source tensor element types — required by the oneDNN SDPA path so it can
    // build logical_tensor descriptors with the correct data_type and element
    // strides (nb* fields are in bytes). Mask in particular may be f16 (when
    // cparams.flash_attn is set → ggml_cast to GGML_TYPE_F16) or f32.
    ggml_type Q_type;
    ggml_type K_type;
    ggml_type V_type;
    ggml_type mask_type;

    float scale;
    float max_bias;
    float m0;
    float m1;
    uint32_t n_head_log2;
    float logit_softcap;

    // Per-op precision hint from ggml_flash_attn_ext_get_prec(dst). When
    // GGML_PREC_F32 the XMX-v2 dispatcher forces a float-accumulator
    // specialization (matches test-backend-ops's tight 5e-4 NMSE gate and the
    // PREC_F32 pin at llama-graph.cpp:1726). GGML_PREC_UNDEFINED lets the
    // dispatcher pick up the build-time `afloat` typedef (half under
    // GGML_SYCL_F16, float otherwise). Mirrors CUDA's pattern at
    // ggml/src/ggml-cuda/fattn-wmma-f16.cu:541.
    ggml_prec prec;

    // Q dimensions: [ne03, ne02, ne01, ne00] = [batch, n_heads, n_queries, head_dim]
    int32_t ne00, ne01, ne02, ne03;
    int32_t nb01, nb02, nb03;

    // K dimensions: [ne13, ne12, ne11, ne10] = [batch, n_kv_heads, n_kv, head_dim]
    int32_t ne10, ne11, ne12, ne13;
    int32_t nb11, nb12;
    int64_t nb13;

    // V strides
    int32_t nb21, nb22;
    int64_t nb23;

    // Mask dimensions and strides: [ne33, ne32, ne31, ne30] = [batch, heads, n_tokens_padded, n_kv]
    int32_t ne30, ne31, ne32, ne33;
    int32_t nb31, nb32;
    int64_t nb33;

    // Multi-sequence batching support (for continuous batching)
    // When n_seqs > 1 and seq_kv_offsets != nullptr, the kernel will only process
    // KV positions belonging to each query's sequence, skipping cross-sequence computation.
    int32_t n_seqs;                   // Number of sequences in this batch (0 or 1 = disabled)
    const int32_t * seq_q_offsets;    // [n_seqs + 1] Query token boundaries: seq i has queries [seq_q_offsets[i], seq_q_offsets[i+1])
    const int32_t * seq_kv_offsets;   // [n_seqs + 1] KV position boundaries: seq i has KV [seq_kv_offsets[i], seq_kv_offsets[i+1])

    // Alternative sequence ID approach (used when KV positions are not contiguous per sequence)
    // When q_seq_ids and kv_seq_ids are set, the kernel compares IDs to skip cross-sequence attention
    // q_seq_ids[q_idx] gives the sequence ID for query token q_idx
    // kv_seq_ids[kv_idx] gives the sequence ID for KV position kv_idx (-1 = empty or multi-seq)
    const int32_t * q_seq_ids;        // [n_queries] Sequence ID for each query token
    const int32_t * kv_seq_ids;       // [n_kv] Sequence ID for each KV position (-1 = use mask)

    // PagedAttention support (vLLM-style block-based KV cache)
    // When use_paged_attn is true, K and V are stored in blocks and accessed via block_table.
    // Block layout: K/V stored as [n_embd, block_size, n_blocks] instead of [n_embd, n_kv]
    // Block table: [batch_size, max_blocks_per_seq] maps logical blocks to physical blocks
    bool use_paged_attn;              // Enable paged attention mode
    bool use_paged_layout;            // True when KV tensors are in 4D paged layout [D, block_size, n_heads, num_blocks]
    int32_t block_size;               // Number of tokens per block (typically 16, matches XMX tile size)
    int32_t max_blocks_per_seq;       // Maximum number of blocks per sequence
    const int32_t * block_table;      // [batch_size, max_blocks_per_seq] - maps logical->physical blocks
    const int32_t * seq_lens;         // [batch_size] - number of valid KV tokens per sequence

    // FP8 KV cache support (2x memory savings with on-the-fly dequantization)
    // When kv_is_fp8 is true, K and V are stored as FP8 E4M3 (1 byte per element) instead of FP16
    // The kernel will dequantize to FP16 during K/V loading
    bool kv_is_fp8;                   // True when K/V cache uses FP8 E4M3 format

    // Multi-token decode support (speculative decoding / multi-step generation)
    // When multi_token_decode is enabled, each query in the batch has its own position
    // and can only attend to KV positions <= its position (causal constraint per-query).
    // This is different from standard batching where all queries share the same causal boundary.
    //
    // Example: For 4-token decode starting at position 1000:
    //   q_positions[0] = 1000  -> can attend to KV[0..1000]
    //   q_positions[1] = 1001  -> can attend to KV[0..1001]
    //   q_positions[2] = 1002  -> can attend to KV[0..1002]
    //   q_positions[3] = 1003  -> can attend to KV[0..1003]
    bool multi_token_decode;          // Enable per-query position-based causal masking
    const int32_t * q_positions;      // [n_queries] Position for each query token (for causal boundary)
    int32_t kv_base_pos;              // Base position of KV cache (typically 0, used for offset calculation)

    // Inkling's relative-position bias (src[6..8]); rel.table == nullptr when the op carries none (Inkling Task 30f,
    // llama.cpp-vuw7)
    fattn_rel_args rel;
};

// Whether the D=512 tile launcher (launch_fattn_tile_d512, fattn-tile.hpp)
// may group the Q heads of one K/V head into one block (ncols2 > 1). Host
// callable so a host-only test pins it (tests/test-sycl-fattn-onednn-gates.cpp).
bool ggml_sycl_fattn_tile_d512_use_gqa_opt(const fattn_params & params);

#endif // GGML_SYCL_FATTN_COMMON_HPP

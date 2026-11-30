#pragma once

// Inkling's relative-position bias inside flash attention (ggml_flash_attn_ext_set_rel_bias, src[6..8]).
// SYCL-free: the device kernels include it through fattn-common.hpp, and tests/test-fattn-rel-bucket.cpp includes it
// on the host. The bucket rule is the API's (ggml.h, ggml_flash_attn_ext_set_rel_bias) and the CPU arm's
// (ggml_fa_rel_bucket, ops.cpp). Inkling Task 30f (llama.cpp-vuw7).
#include <cstdint>

// trivially copyable: each kernel takes it by value
struct fattn_rel_args {
    const float *   table    = nullptr;  // F32 [n_bucket, n_head, n_q, ne3], contiguous; null = no rel bias
    const int32_t * q_pos    = nullptr;  // I32 [n_q, ne3]
    const int32_t * kv_pos   = nullptr;  // I32 [n_kv, ne3]; negative = empty cell
    int32_t         n_bucket = 0;
    int32_t         n_head   = 0;
    int32_t         n_q      = 0;
    int32_t         n_kv     = 0;
};

// one (query, head) row of the table and the cell positions of its sequence; row == nullptr adds nothing
struct fattn_rel_row {
    const float *   row      = nullptr;
    const int32_t * kv_pos   = nullptr;
    int32_t         q_pos    = 0;
    int32_t         n_bucket = 0;
};

static inline int32_t fattn_rel_bucket(int32_t q_pos, int32_t kv_pos, int32_t n_bucket) {
    const int64_t d = (int64_t) q_pos - (int64_t) kv_pos;
    return kv_pos >= 0 && d >= 0 && d < (int64_t) n_bucket - 1 ? (int32_t) d : n_bucket - 1;
}

// seq is the op's dim-3 index (the kernels' `sequence`), q_row the query within it (dim 1), head the Q head (dim 2)
static inline fattn_rel_row fattn_rel_row_at(const fattn_rel_args & rel, int head, int q_row, int seq) {
    fattn_rel_row r;
    if (rel.table == nullptr || q_row < 0 || q_row >= rel.n_q) {
        return r;
    }
    r.row      = rel.table + (((int64_t) seq * rel.n_q + q_row) * rel.n_head + head) * rel.n_bucket;
    r.kv_pos   = rel.kv_pos + (int64_t) seq * rel.n_kv;
    r.q_pos    = rel.q_pos[(int64_t) seq * rel.n_q + q_row];
    r.n_bucket = rel.n_bucket;
    return r;
}

// the bias of cell kv (an index into the op's K/V view, 0 .. n_kv - 1) for the row's query and head
static inline float fattn_rel_bias_at(const fattn_rel_row & r, int kv) {
    return r.row ? r.row[fattn_rel_bucket(r.q_pos, r.kv_pos[kv], r.n_bucket)] : 0.0f;
}

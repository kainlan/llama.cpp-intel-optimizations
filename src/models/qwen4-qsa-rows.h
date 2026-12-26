#pragma once

#include "../llama-check-batch.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>

// The most rows the card's row-list attention takes in room form (MAX_QUERY_ROWS of its kernel). A check batch runs
// there with every row, and one of more rows than this would silently get no lists.
static constexpr uint32_t QWEN4_QSA_ROOM_MAX_ROWS = 4;
static_assert(LLAMA_CHECK_BATCH_MAX_ROWS <= QWEN4_QSA_ROOM_MAX_ROWS, "raise the list op's rows with the check batch's");

// Tokens per cell list of the sparse attention, 0 for the n_kv-wide mask. `lists_on` is false without flash attention
// or without the row-list attention op; `room_form` says the graph names the K and V of the decode room.
static inline uint32_t qwen4_qsa_sel_group(bool lists_on, bool room_form, uint32_t n_tokens, uint32_t n_seqs_unq) {
    if (!lists_on) {
        return 0;
    }
    if (room_form) {
        // the card holds the K of the room, and its list op takes one row per token
        return n_tokens <= QWEN4_QSA_ROOM_MAX_ROWS ? 1 : 0;
    }
    return n_tokens <= 8 * n_seqs_unq && n_tokens <= 64 ? 1 : 8;
}

// The list `sel_rows` and its mask `sel` are read by the attention over `k`, so they belong where the K cache is (the
// buffer of the tensor `k` views decides, as for the k-pool reduction). With K in host memory `pin`
// puts both on the CPU backend: the scores they read are computed on the GPU, and the scheduler would otherwise take
// the two ops there with them. With K on the card nothing is pinned.
template <class Pin>
static inline void qwen4_qsa_rows_pin(const ggml_tensor * k, ggml_tensor * sel_rows, ggml_tensor * sel, Pin && pin) {
    const ggml_tensor * cache = k->view_src ? k->view_src : k;
    if (cache->buffer != nullptr && ggml_backend_buffer_is_host(cache->buffer)) {
        pin(sel_rows);
        pin(sel);
    }
}

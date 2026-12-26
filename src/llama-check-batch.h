#pragma once

#include <cstdint>
#include <functional>
#include <utility>

// The most rows of a check batch, and of a draft context's catch-up. The decode room (llama_kv_room_steps::MAX_ROWS)
// reserves its graph and counts its steps by it.
static constexpr uint32_t LLAMA_CHECK_BATCH_MAX_ROWS = 4;

// Whether a ubatch of a llama_decode call is a check batch: the call carries 2 to 4 tokens and asks for the output of
// every one of them, on one sequence, in a causal generation context. Speculative decoding sends such a call to check
// a draft (the drafted tokens after the last accepted one, every position's logits read back). A backend that has a
// decode path for it can then use it; llama only marks the graph.
//
// The row count of a ubatch says nothing on its own. A prompt split into ubatches ends in a remainder of a few rows:
// that call carries more than 4 tokens, or does not ask for every output, so it is not a check batch. Parallel
// sequences decoding one token each are not one either.
//
// Nor is a batch with a token tree (llama_batch_ext_set_parent()), though it checks a draft too. Its rows are not a
// chain: branches share positions and must not see each other, which only the attention mask says. The decode paths a
// marked graph takes at 2 to 4 rows were checked with chains alone, so a tree of any size keeps the prompt path.
//
// Nor is a call on a model without experts (expert_model false). The mark opens the decode routes of routed experts
// (MUL_MAT_ID). A dense model has none, and its few rows are faster on the prompt path: Glimmer Q8 with draft chains of
// up to 7 tokens ran 2 to 5 % slower on the build that marked its calls of 2 to 4 than on the one before
// (llama.cpp-8873).
inline bool llama_is_check_batch(uint32_t n_tokens_batch,
                                 uint32_t n_outputs_batch,
                                 uint32_t n_tokens_ubatch,
                                 uint32_t n_seqs_ubatch,
                                 bool     causal_attn,
                                 bool     embeddings,
                                 bool     token_tree,
                                 bool     expert_model) {
    return expert_model && causal_attn && !embeddings && !token_tree && n_tokens_batch >= 2 &&
           n_tokens_batch <= LLAMA_CHECK_BATCH_MAX_ROWS && n_outputs_batch == n_tokens_batch && n_tokens_ubatch >= 2 &&
           n_seqs_ubatch == 1;
}

// Whether a ubatch belongs to the drafting itself: a call of an MTP draft context that carries one token, or 2 to 4
// tokens of one sequence. The first is a draft step. The second is the catch-up on the batch the target just checked; it
// asks for no output, so its rows look like the end of a prompt. A draft context has no prompt path worth keeping for a
// few tokens: a prompt that short is marked too. An MTP graph may work on several rows per token (qwen4exp projects one
// row per hyper-connection stream), so a backend that counts the rows of the first matmul would read even one token as a
// prompt. llama gives these calls the check batch's mark, which says decode at any row count.
inline bool llama_is_draft_call(bool mtp_context, uint32_t n_tokens_batch, uint32_t n_seqs_ubatch) {
    return mtp_context && (n_tokens_batch == 1 ||
                           (n_tokens_batch >= 2 && n_tokens_batch <= LLAMA_CHECK_BATCH_MAX_ROWS && n_seqs_ubatch == 1));
}

// Holds the mark for one ubatch's graph: set on entry, taken off on every way out, a throw included.
struct llama_check_batch_mark {
    llama_check_batch_mark(std::function<void(bool)> set_mark, bool marked) : set(std::move(set_mark)) { set(marked); }

    ~llama_check_batch_mark() { set(false); }

    llama_check_batch_mark(const llama_check_batch_mark &)             = delete;
    llama_check_batch_mark & operator=(const llama_check_batch_mark &) = delete;

    std::function<void(bool)> set;
};

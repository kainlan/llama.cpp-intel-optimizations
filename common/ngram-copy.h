#pragma once
//
// common/ngram-copy.h: copy lookup drafting (--spec-type ngram-copy)
//
// When a model edits a file or quotes its prompt, long runs of the output repeat tokens that are
// already there. This drafter looks at the newest places where the last few tokens occurred, and at
// where its last copy would go on, takes the one with the longest match behind it and offers what
// followed there, for the target to check in one pass. Where it has nothing to offer, the next
// implementation in the list drafts the round, usually a draft model.
//
// The state is one per sequence. Nothing here needs a model or a context.
//

#include "common.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>

struct common_ngram_copy_config {
    int32_t n_max        = 63;  // longest copy offered in one round
    int32_t n_first      = 15;  // length of the first copy of a streak, doubled plus one after each full accept
    int32_t n_min        = 6;   // shortest copy worth a round
    int32_t n_match_cold = 8;   // tokens that must match behind the source outside a streak
    int32_t n_accept_min = 5;   // a partly accepted copy with fewer tokens than this starts a cooldown
    int32_t n_cooldown   = 2;   // rounds without a copy after a bad one
};

// the longest copy, up to n_max, that one target micro-batch holds together with the token before it,
// for each of n_seq sequences that draft at once
int32_t common_ngram_copy_fit(int32_t n_max, uint32_t n_ubatch, uint32_t n_seq);

struct common_ngram_copy {
    // length of the indexed n-gram, and the match needed within a streak
    static constexpr int32_t N_GRAM = 4;

    common_ngram_copy_config config;

    size_t n_rebuild = 0;  // times the history did not extend the indexed one

    explicit common_ngram_copy(const common_ngram_copy_config & config) : config(config) {}

    // a new request: forget the streak and the cooldown, the index checks itself against the history
    void begin();

    // the history is the prompt followed by the sampled token, n_room is the longest draft the caller can take
    llama_tokens draft(const llama_tokens & prompt, llama_token sampled, int32_t n_room);

    // the verdict on the last non-empty draft
    void accept(int32_t n_accepted);

  private:
    // the newest positions at which an n-gram was followed by a token
    struct entry {
        static constexpr int32_t N_POS = 4;

        int32_t pos[N_POS];
        uint8_t n    = 0;
        uint8_t next = 0;
    };

    llama_tokens                        tokens;  // the history the index covers
    std::unordered_map<uint64_t, entry> index;

    bool    in_streak   = false;
    int32_t n_len       = 0;   // length of the next copy, 0: start of a streak
    int32_t n_wait      = 0;   // rounds left in the cooldown
    int32_t n_pending   = 0;   // tokens offered and not yet judged
    int32_t pos_pending = -1;  // source of the pending copy
    int32_t pos_next    = -1;  // where the last copy would continue

    void    push(llama_token token);
    void    sync(const llama_tokens & prompt, llama_token sampled);
    void    end_streak();
    int32_t find_source(int32_t n_span) const;
};

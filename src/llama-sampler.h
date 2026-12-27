#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// a chain of greedy and top_k stages only: in the graph each takes from one output row on its own, so what it takes
// does not depend on the order of the rows or on any token before them
bool llama_sampler_chain_is_per_row(const llama_sampler * smpl);

// the most chains build_sampling() makes per sequence for a chain of greedy and top_k only. An output row beyond them
// gets no choice from the backend sampler: the whole row is read back. 32 is twice the rows of a drafting round here (a
// draft of 15 and one more). Any other chain gets one per output row, since its stages on the CPU count on the ones
// before them
static constexpr uint32_t LLAMA_SAMPLING_CHAINS_MAX = 32;

// the chains build_sampling() makes for one sequence with this sampler
uint32_t llama_sampler_chain_n_rows_max(const llama_sampler * smpl, uint32_t n_outputs_max_per_seq);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);

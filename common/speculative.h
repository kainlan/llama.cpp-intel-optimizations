#pragma once

#include "llama.h"
#include "common.h"
#include "draft-tree.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only by a drafter that samples: probabilistically, or coupled (see coupled_pos)
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // with tree_nodes > 0 draft-dflash2 builds a tree of that many nodes into result_tree (which must be empty)
    // instead of a chain into result, at most n_max deep; the other implementations draft a chain as always
    int32_t             tree_nodes  = 0;
    common_draft_tree * result_tree = nullptr;

    // >= 0: the target's sampler draws by Gumbel-max (--spec-draft-sampling coupled), and this is the output index of
    // the first drafted token. temp and seed are then the target's, the seed resolved
    int32_t coupled_pos = -1;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// true if one of the implementations can draft a tree
bool common_speculative_has_tree(const common_speculative * spec);

// process the batch and update the internal state of the speculative context
// deferred: sequences whose tree is not verified yet, their rows are given to common_speculative_process_rows()
bool common_speculative_process(common_speculative * spec, const common_batch & batch,
                                const std::vector<llama_seq_id> & deferred = {});

// the same for one sequence and the given batch indices, in position order: the anchor and the path its tree kept
bool common_speculative_process_rows(common_speculative * spec, const common_batch & batch, llama_seq_id seq_id,
                                     const std::vector<int32_t> & rows);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// the same for a round that drafted a tree, n_accepted is the length of the path the target followed
void common_speculative_accept_tree(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted);

// where a token stands among the k candidates of one score row of a selector lattice (ids are token ids kept as floats)
struct common_speculative_candidate_rank {
    size_t rank;  // 1 is the highest score, 0 is not among the candidates
    float  score; // the token's score, 0 when it is not among them
    float  first; // the highest score of the row
    float  p;     // softmax over the k candidates only, 0 when it is not among them
};

common_speculative_candidate_rank common_speculative_rank_candidate(const float * ids, const float * scores, size_t k,
                                                                    llama_token token);

// (optional) diagnostics: the target's verdict on a draft of n_draft tokens, as the accepted draft tokens followed by
// the target's own next token. Call it once per verified draft, not for a replay. Read by the draft-dflash2 rank log
// (trace verbosity) and --spec-draft-dump
void common_speculative_verified(common_speculative * spec, llama_seq_id seq_id, uint16_t n_draft, const llama_tokens & accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

// What a program that loads a model gets when no --spec-type is given: a Qwen4 file with an embedded MTP head that
// runs on a SYCL device drafts with draft-mtp, in llama-server and llama-cli only. The length and p-min of that default
// are here and nowhere else.
constexpr int32_t COMMON_SPEC_DEFAULT_MTP_N_MAX = 3;
constexpr float   COMMON_SPEC_DEFAULT_MTP_P_MIN = 0.0f;

struct common_spec_default_mtp_facts {
    llama_example program         = LLAMA_EXAMPLE_COMMON;
    bool          explicit_type   = false;  // the user chose a type
    bool          has_draft_model = false;  // the user named a draft model file
    bool          embedding       = false;  // the context serves embeddings or ranking
    std::string   arch;                     // general.architecture of the model file
    bool          has_mtp_head = false;     // the model file carries an MTP head
    bool          on_sycl      = false;     // the model has a SYCL device to run on
};

// the rule itself
bool common_spec_default_mtp(const common_spec_default_mtp_facts & facts);

// the facts of params, the model file read from its header alone
common_spec_default_mtp_facts common_spec_default_mtp_read(const common_params & params, llama_example program);

// make draft-mtp the type of spec, keeping a length and a p-min the user gave
void common_spec_default_mtp_apply(common_params_speculative & spec);

// read, decide and apply; true if draft-mtp is on by default. Call it before the target model is loaded
bool common_spec_default_mtp_resolve(common_params & params, llama_example program);

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

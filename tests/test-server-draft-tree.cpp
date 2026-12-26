// Tree drafting in the server (--spec-draft-tree), on a tiny target and DFlash2 draft written here. The server runs in
// this process and on the CPU only.
//
// The output with trees, with chains and without a drafter has to be the same, tokens and probabilities. A tree built
// at a temperature near 0 is the greedy chain itself, so such a run also has to draft and accept exactly what the chain
// run does, round for round: that fails when the draft is fed other rows than the target keeps.

#include "server-context.h"

#include "common.h"
#include "gguf.h"
#include "log.h"
#include "test-skip.h"
#include "test-tiny-model.h"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            n_failed++;                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                     \
            fprintf(stderr, "\n");                            \
        }                                                     \
    } while (0)

// few tokens: the candidates of the draft, 4 per position, often hold the target's pick
static const uint32_t N_VOCAB = 8;
static const uint32_t N_EMBD  = 256;  // of the tiny LLaMA, the draft reads features this wide
static const int32_t  N_MAX   = 7;   // drafted positions
static const llama_token TOK_EOS = 2;

static void set_test_vocab(gguf_context * gguf) {
    std::vector<std::string>  names(N_VOCAB);
    std::vector<const char *> list(N_VOCAB);
    std::vector<float>        scores(N_VOCAB, 0.0f);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        names[i] = "tok_" + std::to_string(i);
        list[i]  = names[i].c_str();
    }
    gguf_set_val_str (gguf, "tokenizer.ggml.model", "test");
    gguf_set_arr_str (gguf, "tokenizer.ggml.tokens", list.data(), N_VOCAB);
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), N_VOCAB);
    gguf_set_val_u32 (gguf, "tokenizer.ggml.eos_token_id", TOK_EOS);
}

static void write_target(const std::string & path, llm_arch arch = LLM_ARCH_LLAMA, const char * name = "llama") {
    gguf_context_ptr gguf = get_gguf_ctx(arch, false);
    gguf_set_val_u32(gguf.get(), (std::string(name) + ".vocab_size").c_str(), N_VOCAB);
    set_test_vocab(gguf.get());

    static ggml_backend_dev_t no_devices[] = { nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = no_devices;
    mparams.n_gpu_layers = 0;
    mparams.load_mode    = LLAMA_LOAD_MODE_NONE;

    // wide enough that the logits follow the history: with near uniform logits a wrong cache would change nothing
    tensor_data_params data = { 1234, 0.2f };
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &data, mparams));
    GGML_ASSERT(model);
    llama_model_save_to_file(model.get(), path.c_str());
}

// a DFlash2 draft of one layer with its own embedding and output: blocks of 16 at most, 4 candidates per position
static void write_draft(const std::string & path) {
    ggml_init_params params = { /*.mem_size =*/ 64*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context_ptr ctx(ggml_init(params));
    gguf_context_ptr gguf(gguf_init_empty());

    const int64_t n_ff = 64;

    gguf_set_val_str(gguf.get(), "general.architecture", "dflash");
    gguf_set_val_u32(gguf.get(), "dflash.vocab_size", N_VOCAB);
    gguf_set_val_u32(gguf.get(), "dflash.context_length", 4096);
    gguf_set_val_u32(gguf.get(), "dflash.embedding_length", N_EMBD);
    gguf_set_val_u32(gguf.get(), "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "dflash.block_count", 1);
    gguf_set_val_u32(gguf.get(), "dflash.attention.head_count", 4);
    gguf_set_val_f32(gguf.get(), "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    const int32_t target_layers[] = { 1 };
    gguf_set_arr_data(gguf.get(), "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);

    gguf_set_val_u32(gguf.get(), "dflash.block_size", N_MAX + 1);
    gguf_set_val_u32(gguf.get(), "dflash.selector_rank", 4);
    gguf_set_val_u32(gguf.get(), "dflash.selector_top_k", 4);
    gguf_set_val_u32(gguf.get(), "dflash.conv_kernel_size", 2);
    gguf_set_val_u32(gguf.get(), "dflash.conv_group_size", 16);
    set_test_vocab(gguf.get());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.mask_token_id", 0);  // fills the drafted positions of a block

    std::mt19937 rng(8);  // a draft whose first picks the target often shares

    const auto add = [&](const std::string & name, std::initializer_list<int64_t> ne, float stdev) {
        int64_t dims[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (const int64_t n : ne) {
            dims[n_dims++] = n;
        }
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, n_dims, dims);
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> dist(0.0f, stdev);
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            // a norm weight around 1
            data[i] = dist(rng) + (name.find("norm") != std::string::npos ? 1.0f : 0.0f);
        }
        gguf_add_tensor(gguf.get(), t);
    };

    add("token_embd.weight", { N_EMBD, N_VOCAB }, 0.2f);
    add("output.weight",     { N_EMBD, N_VOCAB }, 0.2f);
    add("fc.weight",         { N_EMBD, N_EMBD },  0.1f);
    add("enc.output_norm.weight", { N_EMBD }, 0.05f);
    add("output_norm.weight",     { N_EMBD }, 0.05f);
    add("blk.0.attn_norm.weight", { N_EMBD }, 0.05f);
    add("blk.0.attn_q.weight",      { N_EMBD, N_EMBD }, 0.1f);
    add("blk.0.attn_k.weight",      { N_EMBD, N_EMBD }, 0.1f);
    add("blk.0.attn_v.weight",      { N_EMBD, N_EMBD }, 0.1f);
    add("blk.0.attn_output.weight", { N_EMBD, N_EMBD }, 0.1f);
    add("blk.0.ffn_norm.weight", { N_EMBD }, 0.05f);
    add("blk.0.ffn_gate.weight", { N_EMBD, n_ff }, 0.1f);
    add("blk.0.ffn_down.weight", { n_ff, N_EMBD }, 0.1f);
    add("blk.0.ffn_up.weight",   { N_EMBD, n_ff }, 0.1f);
    add("selector_predecessor.weight", { 4, N_VOCAB }, 1.0f);
    add("selector_successor.weight",   { 4, N_VOCAB }, 1.0f);
    add("selector_hidden.weight",      { N_EMBD, 4 },  0.1f);
    for (const char * side : { "attn", "ffn" }) {
        const std::string prefix = std::string("blk.0.") + side + "_conv_";
        add(prefix + "base",        { N_EMBD, 2, 2 }, 0.01f);
        add(prefix + "proj.weight", { N_EMBD, 2*2*(N_EMBD/16) }, 0.01f);
    }

    GGML_ASSERT(gguf_write_to_file(gguf.get(), path.c_str(), false));
}

struct server_config {
    int32_t tree        = 0;     // --spec-draft-tree
    float   tree_temp   = 2.0f;
    bool    draft       = true;  // false: no drafter at all
    int32_t n_parallel  = 1;
    int32_t n_ctx       = 256;   // the training context of the tiny model
    int32_t n_ubatch    = 64;
    int32_t n_ubatch_dft = 0;    // --spec-draft-ubatch, 0: as n_ubatch
    int32_t n_batch     = 64;
    bool    kv_unified  = true;
    bool    preempt     = true;  // --kv-unified-preempt
    bool    probabilistic = false;
    int32_t     cache_ram_mib = 0;     // --cache-ram
    bool        ngram_copy    = false;  // --spec-type ngram-copy,draft-dflash2
    bool        ngram_simple  = false;  // --spec-type ngram-simple,draft-dflash2, copies of 24
    uint16_t    ngram_size_n  = 2;      // tokens it looks up
    double      synth_len     = -1.0;   // --spec-synth-len
    std::string target;                 // empty: the tiny LLaMA
};

static std::string path_target;
static std::string path_draft;

// a server_context with its loop thread
struct test_server {
    common_params  params;
    server_context ctx;
    std::thread    loop;
    bool           loaded = false;

    explicit test_server(const server_config & cfg) {
        params.model.path                = cfg.target.empty() ? path_target : cfg.target;
        params.devices                 = { nullptr };
        params.n_gpu_layers            = 0;
        params.n_ctx                   = cfg.n_ctx;
        params.n_batch                 = cfg.n_batch;
        params.n_ubatch                = cfg.n_ubatch;
        params.n_parallel              = cfg.n_parallel;
        params.kv_unified              = cfg.kv_unified;
        params.kv_unified_preempt      = cfg.preempt;
        params.cpuparams.n_threads     = 1;
        params.cpuparams_batch.n_threads = 1;
        params.warmup                  = false;
        params.fit_params              = false;
        params.cache_ram_mib             = cfg.cache_ram_mib;

        if (cfg.draft) {
            params.speculative.types                 = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
            if (cfg.ngram_copy) {
                params.speculative.types.insert(params.speculative.types.begin(), COMMON_SPECULATIVE_TYPE_NGRAM_COPY);
            }
            if (cfg.ngram_simple) {
                params.speculative.types.insert(params.speculative.types.begin(), COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
                params.speculative.ngram_simple.size_n = cfg.ngram_size_n;
                params.speculative.ngram_simple.size_m = 24;
            }
            params.speculative.synth_len             = cfg.synth_len;
            params.speculative.draft.mparams.path    = path_draft;
            params.speculative.draft.devices         = { nullptr };
            params.speculative.draft.n_gpu_layers    = 0;
            params.speculative.draft.n_max           = N_MAX;
            params.speculative.draft.n_ubatch        = cfg.n_ubatch_dft;
            params.speculative.draft.tree_n          = cfg.tree;
            params.speculative.draft.tree_temp       = cfg.tree_temp;
            params.speculative.draft.probabilistic   = cfg.probabilistic;
        }

        loaded = ctx.load_model(params);
        GGML_ASSERT(loaded && "failed to load the test models");
        loop = std::thread([this] { ctx.start_loop(); });
    }

    ~test_server() {
        ctx.terminate();
        loop.join();
    }
};

struct request {
    llama_tokens prompt;
    int32_t      n_predict = 48;
    float        temp      = 0.0f;
    float        penalty   = 1.0f;
    bool         eos       = false;  // false: the end-of-sequence token is never picked
    bool         backend_sampling = false;
    int32_t      n_probs   = 1;
    std::string  grammar;
    bool         cache_prompt = true;
};

struct response {
    llama_tokens       tokens;
    std::vector<float> probs;  // of each token, under the target alone
    stop_type          stop = STOP_TYPE_NONE;
    server_slot_stats  stats;
    std::string        error;
};

// the requests are posted together and answered in their order
static std::vector<response> run(test_server & server, const std::vector<request> & requests) {
    server_response_reader reader = server.ctx.get_response_reader();

    std::vector<server_task> tasks;
    for (const request & req : requests) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id     = reader.get_new_id();
        task.index  = tasks.size();
        task.tokens = server_tokens(req.prompt, false);

        task.params.sampling                = server.params.sampling;
        task.params.sampling.temp           = req.temp;
        task.params.sampling.seed           = 42;
        task.params.sampling.penalty_repeat = req.penalty;
        task.params.sampling.n_probs        = req.n_probs;
        task.params.sampling.backend_sampling = req.backend_sampling;
        if (req.backend_sampling) {
            task.params.sampling.top_k = 4;  // at most the vocabulary, for the sampler in the graph
        }
        if (!req.eos) {
            task.params.sampling.logit_bias.push_back({ TOK_EOS, -INFINITY });
        }
        if (!req.grammar.empty()) {
            task.params.sampling.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, req.grammar);
        }

        task.params.n_predict     = req.n_predict;
        task.params.return_tokens = true;
        task.params.cache_prompt  = req.cache_prompt;

        tasks.push_back(std::move(task));
    }
    reader.post_tasks(std::move(tasks));

    std::vector<response> res(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        server_task_result_ptr result = reader.next([] { return false; });
        GGML_ASSERT(result);
        if (result->is_error()) {
            for (auto & r : res) {
                r.error = result->to_json().dump();
            }
            break;
        }
        auto * final = dynamic_cast<server_task_result_cmpl_final *>(result.get());
        GGML_ASSERT(final);

        response & r = res[final->index];
        r.tokens = final->tokens;
        r.stop   = final->stop;
        r.stats  = final->stats;
        for (const auto & p : final->probs_output) {
            r.probs.push_back(p.probs.empty() ? -1.0f : p.probs[0].prob);
        }
    }

    return res;
}

static response run_one(test_server & server, const request & req) {
    return run(server, { req })[0];
}

// requests that the server paused because the KV cache was full, since it was loaded
static uint64_t n_preempted(test_server & server) {
    server_response_reader reader = server.ctx.get_response_reader();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = reader.get_new_id();
    reader.post_task(std::move(task), true);
    server_task_result_ptr result = reader.next([] { return false; });
    auto * metrics = dynamic_cast<server_task_result_metrics *>(result.get());
    GGML_ASSERT(metrics);
    return metrics->metrics.n_kv_preempted;
}

static std::string to_string(const llama_tokens & tokens) {
    std::string res;
    for (const llama_token t : tokens) {
        res += std::to_string(t);
    }
    return res;
}

static void check_same(const char * what, const response & got, const response & want) {
    CHECK(got.error.empty(), "%s: %s", what, got.error.c_str());
    CHECK(got.tokens == want.tokens, "%s: tokens %s, want %s", what,
          to_string(got.tokens).c_str(), to_string(want.tokens).c_str());
    CHECK(got.stop == want.stop, "%s: stop type %d, want %d", what, (int) got.stop, (int) want.stop);
    CHECK(got.probs.size() == want.probs.size(), "%s: %zu probabilities, want %zu", what,
          got.probs.size(), want.probs.size());
    for (size_t i = 0; i < got.probs.size() && i < want.probs.size(); ++i) {
        // the passes have other shapes, so the last bits differ
        if (std::fabs(got.probs[i] - want.probs[i]) > 1e-3f) {
            CHECK(false, "%s: the probability of token %zu is %f, want %f", what, i, got.probs[i], want.probs[i]);
            break;
        }
    }
}

static void check_trees(const char * what, const response & got, uint64_t depth_min = 2) {
    CHECK(got.stats.n_draft_tree_rounds > 0, "%s: no tree was drafted", what);
    CHECK(got.stats.n_draft_tree_accepted > 0, "%s: nothing was accepted from a tree", what);
    CHECK(got.stats.n_draft_tree_depth_max >= depth_min, "%s: no walk went %d deep", what, (int) depth_min);
}

// A walk returns the tokens of its path and one more, so the answer has at least that many tokens for every tree
// round. It does not when a walk goes past what is left of -n, or past an end-of-sequence token with tokens below it.
// n_past: an end-of-sequence token at the end of a path is followed by a pick that is not returned
static void check_walked(const char * what, const response & r, uint64_t n_past = 0) {
    CHECK(1 + r.stats.n_draft_tree_accepted + r.stats.n_draft_tree_rounds <= r.tokens.size() + n_past,
          "%s: %d tokens accepted in %d trees, the answer has %zu", what,
          (int) r.stats.n_draft_tree_accepted, (int) r.stats.n_draft_tree_rounds, r.tokens.size());
}

static void print_stats(const char * what, const response & r) {
    fprintf(stderr, "%-28s %2zu tokens, drafted %3d accepted %3d, trees: %2d rounds %3d nodes %3d accepted, depth %d\n",
            what, r.tokens.size(), (int) r.stats.n_draft_tokens, (int) r.stats.n_draft_accepted,
            (int) r.stats.n_draft_tree_rounds, (int) r.stats.n_draft_tree_nodes,
            (int) r.stats.n_draft_tree_accepted, (int) r.stats.n_draft_tree_depth_max);
}

static const llama_tokens PROMPT_A = { 1, 2, 3, 4, 5, 6, 1, 3, 5, 2, 4, 6 };
static const llama_tokens PROMPT_B = { 6, 5, 4, 3, 2, 1, 1, 1, 2, 2 };

// tree against chain against no drafter: greedy, sampled with penalties, and with a grammar
static void test_same_output() {
    request greedy;
    greedy.prompt = PROMPT_A;

    request sampled = greedy;
    sampled.temp    = 1.0f;
    sampled.penalty = 1.2f;

    // the grammar must see each returned token once: it alternates between the halves of the vocabulary. It also
    // ends the answer, so these two have no -n that would cut their last drafts short
    request grammar = greedy;
    grammar.grammar   = "root ::= ([013] [4-7]){24}";
    grammar.eos       = true;  // a grammar takes no ban of the token, and this one lets it through at its end only
    grammar.n_predict = -1;

    request grammar_sampled = grammar;
    grammar_sampled.temp    = 1.0f;
    grammar_sampled.penalty = 1.2f;

    const std::vector<std::pair<const char *, request>> cases = {
        { "greedy", greedy }, { "sampled", sampled }, { "grammar", grammar }, { "grammar, sampled", grammar_sampled },
    };

    std::vector<response> none;
    std::vector<response> chain;
    {
        server_config cfg;
        cfg.draft = false;
        test_server server(cfg);
        for (const auto & c : cases) {
            none.push_back(run_one(server, c.second));
            CHECK(none.back().error.empty() && none.back().tokens.size() >= 48, "%s: no baseline, %zu tokens",
                  c.first, none.back().tokens.size());
        }
    }
    {
        test_server server({});
        for (size_t i = 0; i < cases.size(); ++i) {
            chain.push_back(run_one(server, cases[i].second));
            print_stats((std::string(cases[i].first) + ", chain").c_str(), chain[i]);
            check_same(cases[i].first, chain[i], none[i]);
            CHECK(chain[i].stats.n_draft_accepted > 0, "%s: the chain accepted nothing", cases[i].first);
            CHECK(chain[i].stats.n_draft_tree_rounds == 0, "%s: a tree without --spec-draft-tree", cases[i].first);
        }
    }
    // more nodes than --spec-draft-n-max, and as many
    for (const int32_t n_nodes : { 15, 7 }) {
        server_config cfg;
        cfg.tree = n_nodes;
        test_server server(cfg);
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::string what = std::string(cases[i].first) + ", tree of " + std::to_string(n_nodes);
            const response r = run_one(server, cases[i].second);
            print_stats(what.c_str(), r);
            check_same(what.c_str(), r, none[i]);
            // a grammar leaves the walk few of the candidates
            check_trees(what.c_str(), r, cases[i].second.grammar.empty() ? 2 : 1);
        }
    }
    {
        // at this temperature the most probable nodes are the greedy chain
        server_config cfg;
        cfg.tree      = N_MAX;
        cfg.tree_temp = 1e-4f;
        test_server server(cfg);
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::string what = std::string(cases[i].first) + ", tree that is a chain";
            const response r = run_one(server, cases[i].second);
            print_stats(what.c_str(), r);
            check_same(what.c_str(), r, none[i]);
            CHECK(r.stats.n_draft_tree_rounds > 0, "%s: no tree was drafted", what.c_str());
            // near the end of -n a tree keeps its node count and a chain does not
            if (cases[i].second.n_predict >= 0) {
                continue;
            }
            CHECK(r.stats.n_draft_tokens == chain[i].stats.n_draft_tokens &&
                  r.stats.n_draft_accepted == chain[i].stats.n_draft_accepted &&
                  r.stats.n_draft_verif_steps == chain[i].stats.n_draft_verif_steps,
                  "%s: drafted %d, accepted %d in %d rounds, the chain %d, %d in %d", what.c_str(),
                  (int) r.stats.n_draft_tokens, (int) r.stats.n_draft_accepted, (int) r.stats.n_draft_verif_steps,
                  (int) chain[i].stats.n_draft_tokens, (int) chain[i].stats.n_draft_accepted,
                  (int) chain[i].stats.n_draft_verif_steps);
        }
    }
}

// two requests at once, and a second turn of each that reuses its cache
static void test_two_slots() {
    request a;
    a.prompt = PROMPT_A;
    request b;
    b.prompt = PROMPT_B;
    b.temp   = 0.8f;

    const auto second_turn = [](const request & first, const response & answer) {
        request res = first;
        res.prompt.insert(res.prompt.end(), answer.tokens.begin(), answer.tokens.end());
        res.prompt.push_back(3);
        res.prompt.push_back(4);
        return res;
    };

    std::vector<response> none;
    {
        server_config cfg;
        cfg.draft      = false;
        cfg.n_parallel = 2;
        test_server server(cfg);
        none = run(server, { a, b });
        const std::vector<response> next = run(server, { second_turn(a, none[0]), second_turn(b, none[1]) });
        none.insert(none.end(), next.begin(), next.end());
    }

    server_config cfg;
    cfg.n_parallel = 2;
    cfg.tree       = 15;
    test_server server(cfg);

    std::vector<response> got = run(server, { a, b });
    const std::vector<response> next = run(server, { second_turn(a, got[0]), second_turn(b, got[1]) });
    got.insert(got.end(), next.begin(), next.end());

    const char * names[] = { "slot a", "slot b", "slot a, second turn", "slot b, second turn" };
    for (size_t i = 0; i < got.size(); ++i) {
        print_stats(names[i], got[i]);
        check_same(names[i], got[i], none[i]);
        check_trees(names[i], got[i]);
    }
    CHECK(got[2].stats.n_prompt_cached > 0, "the second turn reused nothing");
}

// --spec-draft-tree N: the slots that generate in a round share 2 * (N + 1) rows of its pass
static void test_share_rule() {
    const struct {
        int32_t n_nodes;
        int32_t n_slots;
        int32_t want;
    } cases[] = {
        // one and two slots get the whole tree
        { 15,        1,   15         },
        { 15,        2,   15         },
        { 15,        3,   9          },
        { 15,        4,   7          },
        { 15,        5,   5          },
        { 15,        8,   3          },
        // a slot drafts one node at least, also when the rows do not go round
        { 15,        16,  1          },
        { 15,        32,  1          },
        { 15,        100, 1          },
        { 3,         2,   3          },
        { 3,         4,   1          },
        { 3,         8,   1          },
        { 1,         1,   1          },
        { 1,         2,   1          },
        { 1,         8,   1          },
        { INT32_MAX, 1,   INT32_MAX  },
        { INT32_MAX, 4,   1073741823 },
    };

    for (const auto & c : cases) {
        const int32_t got = server_spec_tree_share(c.n_nodes, c.n_slots);
        CHECK(got == c.want, "%d nodes, %d slots: %d, want %d", c.n_nodes, c.n_slots, got, c.want);
    }
}

// an answer of 2 * n_pairs tokens that the grammar ends, so no round of it is near -n, where a tree is shallower
static request request_pairs(const llama_tokens & prompt, int32_t n_pairs) {
    request req;
    req.prompt    = prompt;
    req.grammar   = "root ::= ([013] [4-7]){" + std::to_string(n_pairs) + "}";
    req.eos       = true;
    req.n_predict = -1;
    return req;
}

// The requests start to generate in one round and every round of each is a tree. So round r has as many generating
// slots as there are requests with r rounds or more. share: the nodes of a tree by that number. n_silent: slots that
// generate in the first round only and draft nothing there
static void check_shares(const char *                  what,
                         const std::vector<response> & res,
                         const std::vector<int32_t> &  share,
                         size_t                        n_silent = 0) {
    for (size_t i = 0; i < res.size(); ++i) {
        const server_slot_stats & stats = res[i].stats;
        int32_t                   want  = 0;
        for (int32_t round = 1; round <= (int32_t) stats.n_draft_tree_rounds; ++round) {
            size_t n_slots = round == 1 ? n_silent : 0;
            for (const response & other : res) {
                n_slots += (int32_t) other.stats.n_draft_tree_rounds >= round;
            }
            want += share[n_slots];
        }
        CHECK(stats.n_draft_tree_rounds > 0, "%s, request %zu: no tree was drafted", what, i);
        CHECK(stats.n_draft_verif_steps == stats.n_draft_tree_rounds, "%s, request %zu: %d rounds, %d of them trees",
              what, i, (int) stats.n_draft_verif_steps, (int) stats.n_draft_tree_rounds);
        CHECK((int32_t) stats.n_draft_tree_nodes == want && stats.n_draft_tokens == stats.n_draft_tree_nodes,
              "%s, request %zu: %d nodes drafted and %d verified in %d trees, want %d", what, i,
              (int) stats.n_draft_tokens, (int) stats.n_draft_tree_nodes, (int) stats.n_draft_tree_rounds, want);
    }
}

// nodes of each tree by the number of generating slots, for --spec-draft-tree 15
static const std::vector<int32_t> SHARE_15 = { 0, 15, 15, 9, 7 };

// the requests with trees of 15 against the server without a drafter. Returns the responses with trees
static std::vector<response> run_shared(const std::string &          what,
                                        server_config                cfg,
                                        const std::vector<request> & requests) {
    cfg.draft = false;
    std::vector<response> want;
    {
        test_server server(cfg);
        want = run(server, requests);
    }
    cfg.draft = true;
    cfg.tree  = 15;
    test_server                 server(cfg);
    const std::vector<response> got = run(server, requests);
    for (size_t i = 0; i < got.size(); ++i) {
        const std::string name = what + ", request " + std::to_string(i);
        print_stats(name.c_str(), got[i]);
        check_same(name.c_str(), got[i], want[i]);
    }
    check_shares(what.c_str(), got, SHARE_15);
    return got;
}

// n_slots requests whose prompts fill one batch of 16 at most, so that all start to generate in one round
static std::vector<request> make_requests(int32_t n_slots, const int32_t * n_pairs) {
    std::vector<request> res;
    for (int32_t i = 0; i < n_slots; ++i) {
        llama_tokens prompt;
        for (int32_t j = 0; j < 16 / n_slots; ++j) {
            prompt.push_back(PROMPT_A[(i + j) % PROMPT_A.size()]);
        }
        res.push_back(request_pairs(prompt, n_pairs[i]));
    }
    return res;
}

// The slots that generate share the rows. The answers have other lengths, so the slots end one after another and the
// ones left get larger trees, the last one the whole tree again. The server has four slots, the idle ones take nothing.
// -b and -ub of 32 hold the rows of every share, so there no slot may draft a chain
static void test_shared_rows() {
    const int32_t pairs[] = { 40, 24, 12, 6 };

    for (const int32_t n_batch : { 64, 32 }) {
        for (int32_t n_slots = 1; n_slots <= 4; ++n_slots) {
            server_config cfg;
            cfg.n_parallel = 4;
            cfg.n_batch    = n_batch;
            cfg.n_ubatch   = n_batch;

            const std::string           what = std::to_string(n_slots) + " slots, -b " + std::to_string(n_batch);
            const std::vector<response> got  = run_shared(what, cfg, make_requests(n_slots, pairs));
            for (size_t i = 1; i < got.size(); ++i) {
                CHECK(got[i].stats.n_draft_tree_rounds < got[i - 1].stats.n_draft_tree_rounds,
                      "%s: request %zu did not end before the request before it", what.c_str(), i);
            }
        }
    }

    // a slot that generates takes its share also when it drafts nothing: with -n 2 a request has one token to generate
    // after its prompt, and no room to draft in that round
    {
        server_config cfg;
        cfg.n_parallel                = 3;
        cfg.tree                      = 15;
        std::vector<request> requests = make_requests(3, pairs);
        requests[2]                   = request();
        requests[2].prompt            = PROMPT_B;
        requests[2].prompt.resize(5);
        requests[2].n_predict = 2;

        test_server                 server(cfg);
        const std::vector<response> got = run(server, requests);
        CHECK(got[2].error.empty() && got[2].tokens.size() == 2 && got[2].stats.n_draft_tokens == 0,
              "a request that drafts nothing: %zu tokens, drafted %d", got[2].tokens.size(),
              (int) got[2].stats.n_draft_tokens);
        check_shares("beside a slot that drafts nothing", { got[0], got[1] }, SHARE_15, 1);
    }

    // a slot that still reads its prompt takes no share: the two long prompts come in over more rounds than the first
    // answer needs. Counted with it they would leave it 9 nodes
    server_config cfg;
    cfg.n_parallel = 3;
    cfg.n_ctx      = 512;
    cfg.n_batch    = 32;
    cfg.n_ubatch   = 32;
    cfg.tree       = 15;

    std::vector<request> requests = { request_pairs(PROMPT_A, 4) };
    for (int32_t i = 0; i < 2; ++i) {
        request req;
        req.n_predict = 2;
        for (int32_t j = 0; j < 200; ++j) {
            const llama_token t = (5 * j + j / 3 + i) % 7;
            req.prompt.push_back(t == TOK_EOS ? 6 : t);
        }
        requests.push_back(req);
    }

    test_server                 server(cfg);
    const std::vector<response> got = run(server, requests);
    print_stats("beside long prompts", got[0]);
    for (const response & r : got) {
        CHECK(r.error.empty(), "beside long prompts: %s", r.error.c_str());
    }
    check_shares("beside long prompts", { got[0] }, SHARE_15);
}

// With a second type in --spec-type a slot counts with its longest chain, here 25 rows for ngram-simple. A tree of 16
// rows or fewer is no longer than that: it is drafted also where the chains of all slots would not fit in the batch.
// The lookup of 100 tokens never matches here, so no copy is made
static void test_long_chain() {
    const int32_t pairs[] = { 24, 16, 10, 6 };

    // -b and -ub under the chains of all slots, 25 rows for one and 100 for four
    const struct {
        int32_t n_slots;
        int32_t n_batch;
    } cases[] = {
        { 1, 20 },
        { 4, 92 }
    };

    for (const auto & c : cases) {
        server_config cfg;
        cfg.n_parallel   = c.n_slots;
        cfg.n_batch      = c.n_batch;
        cfg.n_ubatch     = c.n_batch;
        cfg.ngram_simple = true;
        cfg.ngram_size_n = 100;
        run_shared("long chains, " + std::to_string(c.n_slots) + " slots", cfg, make_requests(c.n_slots, pairs));
    }

    // not with ngram-copy: its chain has to be inside the first micro-batch, and the trees go in front of it. Two
    // slots of 8 rows each, as chains or as trees of 7, and a micro-batch of 15. The draft decodes the blocks of both
    // slots in one micro-batch of its own
    server_config cfg;
    cfg.n_parallel                      = 2;
    cfg.n_ubatch                        = 15;
    cfg.n_ubatch_dft                    = 64;
    cfg.ngram_copy                      = true;
    const std::vector<request> requests = { request_pairs(PROMPT_A, 4), request_pairs(PROMPT_B, 24) };

    server_config plain = cfg;
    plain.draft         = false;
    std::vector<response> want;
    {
        test_server server(plain);
        want = run(server, requests);
    }
    cfg.tree = 7;
    test_server                 server(cfg);
    const std::vector<response> got = run(server, requests);
    for (size_t i = 0; i < got.size(); ++i) {
        const std::string what = "ngram-copy, request " + std::to_string(i);
        print_stats(what.c_str(), got[i]);
        check_same(what.c_str(), got[i], want[i]);
    }
    CHECK(got[0].stats.n_draft_tokens > 0 && got[0].stats.n_draft_tree_rounds == 0,
          "ngram-copy: %d tokens drafted, %d trees", (int) got[0].stats.n_draft_tokens,
          (int) got[0].stats.n_draft_tree_rounds);
}

// the end-of-sequence token inside a drafted tree, then a second turn on the cache that the stop left behind
static void test_end_of_generation() {
    std::vector<request> requests;
    for (int32_t i = 0; i < 7; ++i) {
        request req;
        req.prompt = { 1, 2, (llama_token) (i % 7), (llama_token) ((3*i + 1) % 7), 5 };
        req.temp   = 1.0f;
        req.eos    = true;
        requests.push_back(req);
    }

    const auto converse = [&](test_server & server) {
        std::vector<response> res;
        for (const request & req : requests) {
            res.push_back(run_one(server, req));
            request next = req;
            next.prompt.insert(next.prompt.end(), res.back().tokens.begin(), res.back().tokens.end());
            next.prompt.push_back(3);
            res.push_back(run_one(server, next));
        }
        return res;
    };

    std::vector<response> none;
    {
        server_config cfg;
        cfg.draft = false;
        test_server server(cfg);
        none = converse(server);
    }

    server_config cfg;
    cfg.tree = 15;
    test_server server(cfg);
    const std::vector<response> got = converse(server);

    uint64_t n_tree_rounds = 0;
    int      n_eos         = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check_same(("end of generation " + std::to_string(i)).c_str(), got[i], none[i]);
        check_walked(("end of generation " + std::to_string(i)).c_str(), got[i], 1);
        n_tree_rounds += got[i].stats.n_draft_tree_rounds;
        n_eos         += got[i].stop == STOP_TYPE_EOS;
    }
    CHECK(n_tree_rounds > 0, "end of generation: no tree was drafted");
    // this answer ends where the target picks the end-of-sequence token and nodes are drafted below it: the walk ends
    // there, with no pick that is not returned
    check_walked("end of generation 0, nodes below the token", got[0]);
    CHECK(n_eos >= 3, "end of generation: only %d answers ended with the end-of-sequence token", n_eos);
}

// the context fills up, and -n runs out
static void test_limits() {
    request full;
    full.prompt    = PROMPT_A;
    full.n_predict = -1;

    server_config cfg;
    cfg.draft = false;
    cfg.n_ctx = 48;

    std::vector<request> requests = { full };
    for (int32_t n = 1; n <= 20; ++n) {
        request req   = full;
        req.n_predict = n;
        requests.push_back(req);
    }

    std::vector<response> none;
    {
        test_server server(cfg);
        for (const request & req : requests) {
            none.push_back(run_one(server, req));
        }
        CHECK(none[0].stop == STOP_TYPE_LIMIT_CONTEXT, "the context did not fill up, stop type %d", (int) none[0].stop);
    }

    cfg.draft = true;
    cfg.tree  = 15;
    test_server server(cfg);
    for (size_t i = 0; i < requests.size(); ++i) {
        const std::string what = "limit " + std::to_string(requests[i].n_predict);
        const response r = run_one(server, requests[i]);
        print_stats(what.c_str(), r);
        check_same(what.c_str(), r, none[i]);
        check_walked(what.c_str(), r);
        // one slot: a tree takes only the nodes that the context has cells for, so none is dropped
        CHECK(r.stats.n_draft_tokens == r.stats.n_draft_tree_nodes, "%s: %d nodes drafted, %d verified", what.c_str(),
              (int) r.stats.n_draft_tokens, (int) r.stats.n_draft_tree_nodes);
        if (i == 0) {
            check_trees(what.c_str(), r);
        }
    }
}

// a full KV cache pauses a request whose tree is already in the batch
static void test_preemption() {
    request a;
    a.n_predict = 60;
    request b   = a;
    for (int32_t i = 0; i < 10; ++i) {
        a.prompt.insert(a.prompt.end(), PROMPT_A.begin(), PROMPT_A.end());
        b.prompt.insert(b.prompt.end(), PROMPT_B.begin(), PROMPT_B.end());
    }

    server_config cfg;
    cfg.draft      = false;
    cfg.n_parallel = 2;

    std::vector<response> none;
    {
        test_server server(cfg);
        none = { run_one(server, a), run_one(server, b) };
    }

    // the prompts and answers are 340 tokens together, the cache holds 256: one request is paused while both have
    // trees in the batch. The limits move the point where the cache runs full within a tree
    cfg.draft = true;
    cfg.tree  = 15;
    for (const int32_t n_predict : { 40, 50, 60 }) {
        request req_a   = a;
        request req_b   = b;
        req_a.n_predict = n_predict;
        req_b.n_predict = n_predict;

        test_server server(cfg);
        const std::vector<response> got = run(server, { req_a, req_b });
        for (size_t i = 0; i < got.size(); ++i) {
            const std::string what = "preemption, -n " + std::to_string(n_predict) + ", request " + std::to_string(i);
            print_stats(what.c_str(), got[i]);
            response want = none[i];
            want.tokens.resize(n_predict);
            want.probs.resize(n_predict);
            check_same(what.c_str(), got[i], want);
            CHECK(got[i].stats.n_draft_tree_rounds > 0, "%s: no tree was drafted", what.c_str());
        }
        CHECK(n_preempted(server) > 0, "preemption, -n %d: no request was paused", n_predict);
    }

    // Without preemption: the prompts and answers fit, the trees on top of them do not. The trees of a round that
    // finds no room are dropped, the requests go on
    request req_a   = a;
    request req_b   = b;
    req_a.prompt.resize(100);
    req_b.prompt.resize(96);
    req_a.n_predict = 28;
    req_b.n_predict = 28;

    server_config no_preempt = cfg;
    no_preempt.draft   = false;
    no_preempt.preempt = false;
    std::vector<response> want;
    {
        test_server server(no_preempt);
        want = run(server, { req_a, req_b });
    }
    no_preempt.draft = true;
    test_server server(no_preempt);
    const std::vector<response> got = run(server, { req_a, req_b });
    uint64_t n_dropped = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const std::string what = "no room for the trees, request " + std::to_string(i);
        print_stats(what.c_str(), got[i]);
        check_same(what.c_str(), got[i], want[i]);
        // a dropped tree is counted as drafted, but the target verified none of its nodes
        n_dropped += got[i].stats.n_draft_tokens - got[i].stats.n_draft_tree_nodes;
    }
    CHECK(n_dropped > 0, "no room for the trees: none was dropped");
}

// The draft must read the rows of the nodes the target kept, not those of a sibling. A long answer fills the draft
// cache from trees; then shorter and shorter prefixes of it are continued on that cache, and each must accept what a
// server accepts that reads the same prefix as a prompt
static void test_draft_rows() {
    server_config cfg;
    cfg.tree = 15;

    int n_rounds = 0;
    for (int32_t i = 0; i < 6; ++i) {
        request req;
        req.prompt    = { 1, 3, (llama_token) (3 + i % 4), 4, (llama_token) ((3 * i + 1) % 2), 5 };
        req.temp      = 1.0f;
        req.n_predict = 40;

        test_server    warm(cfg);
        test_server    cold(cfg);
        const response all = run_one(warm, req);

        for (int32_t n = (int32_t) all.tokens.size() - 1; n > 2; --n) {
            request next   = req;
            next.temp      = 0.0f;
            next.n_predict = 9;
            next.prompt.insert(next.prompt.end(), all.tokens.begin(), all.tokens.begin() + n);
            const response got  = run_one(warm, next);
            next.cache_prompt   = false;
            const response want = run_one(cold, next);

            check_same("draft rows", got, want);
            CHECK(got.stats.n_prompt_cached > 0 && want.stats.n_prompt_cached == 0, "draft rows: wrong caches");
            CHECK(got.stats.n_draft_tree_accepted == want.stats.n_draft_tree_accepted &&
                      got.stats.n_draft_tree_rounds == want.stats.n_draft_tree_rounds,
                  "draft rows %d, %d tokens: accepted %d in %d trees, want %d in %d", i, n,
                  (int) got.stats.n_draft_tree_accepted, (int) got.stats.n_draft_tree_rounds,
                  (int) want.stats.n_draft_tree_accepted, (int) want.stats.n_draft_tree_rounds);
            n_rounds += got.stats.n_draft_tree_rounds;
        }
    }
    CHECK(n_rounds > 100, "draft rows: only %d trees", n_rounds);
}

// a slot stops at the training context (256) while the draft still has cells, so the last drafts reach the limit
static void test_context_limit() {
    std::vector<request> requests;
    for (int32_t i = 0; i < 40; ++i) {
        request req;
        req.n_predict = -1;
        for (int32_t j = 0; j < 200 + i; ++j) {
            const llama_token t = (j * (3 + i % 4) + j / 5 + i) % 7;
            req.prompt.push_back(t == TOK_EOS ? 1 : t);
        }
        requests.push_back(req);
    }

    server_config cfg;
    cfg.draft      = false;
    cfg.n_parallel = 2;
    cfg.n_ctx      = 512;
    std::vector<response> none;
    {
        test_server server(cfg);
        for (const request & req : requests) {
            none.push_back(run_one(server, req));
        }
    }
    cfg.draft = true;
    for (const int32_t n_nodes : { 0, 15 }) {
        cfg.tree = n_nodes;
        test_server server(cfg);
        for (size_t i = 0; i < requests.size(); ++i) {
            check_same(("context limit, tree of " + std::to_string(n_nodes)).c_str(), run_one(server, requests[i]),
                       none[i]);
        }
    }
}

// the sampler throws inside a walk (a grammar with no way on): the cache of that slot must not be used or saved
static void test_failed_walk() {
    request first;
    first.grammar = "root ::= [0-7]{9} \"x\"";
    first.eos     = true;
    request other;
    other.n_predict = 8;
    for (int32_t j = 0; j < 60; ++j) {
        const llama_token a = (3 * j + j / 5) % 7;
        const llama_token b = (5 * j + j / 3) % 7;
        if (j < 40) {
            first.prompt.push_back(a == TOK_EOS ? 1 : a);
        }
        other.prompt.push_back(b == TOK_EOS ? 6 : b);
    }
    request next   = first;
    next.grammar   = "";
    next.eos       = false;
    next.n_predict = 24;
    next.prompt.insert(next.prompt.end(), { 3, 4, 5 });

    server_config cfg;
    cfg.tree          = 15;
    cfg.cache_ram_mib = 64;

    response want;
    {
        test_server server(cfg);
        want = run_one(server, next);
    }
    // directly after it, the slot goes on with what it holds. After another request, from what it saved
    for (const bool other_between : { false, true }) {
        test_server server(cfg);
        CHECK(!run_one(server, first).error.empty(), "failed walk: the sampler did not throw");
        if (other_between) {
            CHECK(run_one(server, other).error.empty(), "failed walk: the next request failed");
        }
        const response got = run_one(server, next);
        check_same(other_between ? "after a failed walk and another request" : "after a failed walk", got, want);
        CHECK(other_between || got.stats.n_prompt_cached == 0, "failed walk: the slot reused %d tokens",
              (int) got.stats.n_prompt_cached);
    }
}

// a prompt that ends in the batch whose trees find no room: its last row moves up when they are dropped
static void test_prompt_beside() {
    int n_dropped = 0;
    for (int32_t n_prompt = 200; n_prompt < 244; ++n_prompt) {
        request a;
        a.prompt    = PROMPT_A;
        a.n_predict = 30;
        request b;
        b.n_predict = 2;
        for (int32_t j = 0; j < n_prompt; ++j) {
            const llama_token t = (5 * j + j / 3 + n_prompt) % 7;
            b.prompt.push_back(t == TOK_EOS ? 6 : t);
        }

        server_config cfg;
        cfg.draft      = false;
        cfg.n_parallel = 2;
        std::vector<response> want;
        {
            test_server server(cfg);
            want = { run_one(server, a), run_one(server, b) };
        }
        cfg.draft = true;
        cfg.tree  = 15;
        test_server                 server(cfg);
        const std::vector<response> got = run(server, { a, b });
        for (size_t i = 0; i < got.size(); ++i) {
            check_same(("prompt of " + std::to_string(n_prompt) + " beside a tree, " + std::to_string(i)).c_str(),
                       got[i], want[i]);
        }
        n_dropped += got[0].stats.n_draft_tokens != got[0].stats.n_draft_tree_nodes;
    }
    CHECK(n_dropped > 0, "prompt beside a tree: no tree was dropped");
}

// Five slots and a tree of 39, a share of 16 rows for each: the trees of three of them and a chain of the longest
// draft for each of the other two fill the batch
static void test_full_batch() {
    std::vector<request> requests(5);
    for (size_t i = 0; i < requests.size(); ++i) {
        requests[i].prompt    = { 1, 3, (llama_token) (3 + i % 4), 4, 5 };
        requests[i].n_predict = 16;
    }

    server_config cfg;
    cfg.draft      = false;
    cfg.n_parallel = (int32_t) requests.size();
    std::vector<response> want;
    {
        test_server server(cfg);
        want = run(server, requests);
    }
    cfg.draft = true;
    cfg.tree  = 39;
    test_server                 server(cfg);
    const std::vector<response> got = run(server, requests);

    int n_tree_rounds  = 0;
    int n_chain_rounds = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check_same(("full batch, request " + std::to_string(i)).c_str(), got[i], want[i]);
        n_tree_rounds += got[i].stats.n_draft_tree_rounds;
        n_chain_rounds += got[i].stats.n_draft_verif_steps - got[i].stats.n_draft_tree_rounds;
    }
    CHECK(n_tree_rounds > 0 && n_chain_rounds > 0, "full batch: %d tree and %d chain rounds", n_tree_rounds,
          n_chain_rounds);
}

// where libllama would refuse a tree, or the server cannot verify one, the round drafts a chain: an answer and no error
static void test_refusals() {
    request a;
    a.prompt = PROMPT_A;
    a.temp   = 0.8f;
    request b = a;
    b.prompt = PROMPT_B;

    const auto baseline = [&](const request & req_a, const request & req_b) {
        server_config cfg;
        cfg.draft      = false;
        cfg.n_parallel = 2;
        test_server server(cfg);
        return std::vector<response>{ run_one(server, req_a), run_one(server, req_b) };
    };

    const auto check_chain = [](const char * what, const response & r) {
        CHECK(r.error.empty(), "%s: %s", what, r.error.c_str());
        CHECK(r.stats.n_draft_tokens > 0, "%s: nothing was drafted", what);
        CHECK(r.stats.n_draft_tree_rounds == 0, "%s: %d trees", what, (int) r.stats.n_draft_tree_rounds);
    };

    server_config cfg;
    cfg.n_parallel = 2;
    cfg.tree       = 15;

    const std::vector<response> none = baseline(a, b);

    {
        // separate KV streams: a tree needs the batch for itself
        server_config split = cfg;
        split.kv_unified = false;
        split.n_ctx      = 512;
        test_server server(split);
        const std::vector<response> got = run(server, { a, b });
        check_same("split streams, a", got[0], none[0]);
        check_same("split streams, b", got[1], none[1]);

        // alone, it gets a tree
        const response alone = run_one(server, a);
        check_same("split streams, alone", alone, none[0]);
        check_trees("split streams, alone", alone);
    }
    {
        // one micro-batch holds the rows of one tree: the second request drafts chains while both run
        server_config small = cfg;
        small.n_ubatch = 16;
        test_server server(small);
        const std::vector<response> got = run(server, { a, b });
        print_stats("small micro-batch, a", got[0]);
        print_stats("small micro-batch, b", got[1]);
        check_same("small micro-batch, a", got[0], none[0]);
        check_same("small micro-batch, b", got[1], none[1]);
        check_trees("small micro-batch, a", got[0]);
        CHECK(got[1].stats.n_draft_verif_steps > got[1].stats.n_draft_tree_rounds, "small micro-batch: no chain round");
    }
    {
        // a request whose sampler runs in the graph of the target drafts chains, and the other one still gets trees:
        // the trees go first in the batch, or the second request's rows would cross the micro-batch
        request backend = a;
        backend.temp             = 0.0f;
        backend.n_probs          = 0;
        backend.backend_sampling = true;
        request other = b;
        other.n_probs = 0;
        const std::vector<response> none_mixed = baseline(backend, other);

        server_config small = cfg;
        small.n_ubatch = 16;
        test_server server(small);
        const std::vector<response> got = run(server, { backend, other });
        print_stats("backend sampler", got[0]);
        print_stats("beside a backend sampler", got[1]);
        check_same("backend sampler", got[0], none_mixed[0]);
        check_same("beside a backend sampler", got[1], none_mixed[1]);
        check_chain("backend sampler", got[0]);
        check_trees("beside a backend sampler", got[1]);
    }
    {
        server_config probabilistic = cfg;
        probabilistic.probabilistic = true;
        test_server server(probabilistic);
        check_chain("probabilistic drafting", run_one(server, a));
    }
    {
        server_config synth = cfg;
        synth.synth_len     = 2.0;
        test_server server(synth);
        check_chain("synthetic acceptance", run_one(server, a));
    }
    {
        // the target checks an ngram-copy chain in one micro-batch: with that type the chain of the other slot has to
        // be there too, and 24 rows do not hold a tree and a chain of the longest draft
        server_config copy                    = cfg;
        copy.n_ubatch                         = 24;
        request other                         = b;
        other.n_predict                       = 200;
        const std::vector<response> none_long = baseline(a, other);
        for (const bool ngram_copy : { false, true }) {
            copy.ngram_copy = ngram_copy;
            test_server                 server(copy);
            const std::vector<response> got = run(server, { a, other });
            const char * what = ngram_copy ? "small micro-batch with ngram-copy" : "small micro-batch, long neighbour";
            check_same(what, got[0], none_long[0]);
            check_same(what, got[1], none_long[1]);
            if (ngram_copy) {
                CHECK(got[0].stats.n_draft_tree_rounds == 0, "%s: %d trees", what,
                      (int) got[0].stats.n_draft_tree_rounds);
            } else {
                check_trees(what, got[0]);
            }
        }
    }

    {
        // another type can answer a slot that was asked for a tree with a chain longer than the tree, and then the next
        // slot must not take its room. The prompt of the first request ends in 1 and the grammar makes it go on with 7,
        // a pair that is at its start only: ngram-simple copies 24 tokens from there. The second request has room for
        // a tree of 16 rows next to 16 of the first, not next to its 25
        request copy;
        copy.prompt = { 3, 1, 7 };
        for (int32_t j = 0; j < 27; ++j) {
            copy.prompt.push_back(3 + j % 3);
        }
        copy.prompt.push_back(1);
        copy.grammar   = "root ::= [7] [0-7]{30}";
        copy.eos       = true;
        copy.n_predict = -1;
        request other;
        other.prompt    = { 6, 5, 4, 3, 2 };
        other.n_predict = 9;

        server_config room  = cfg;
        room.ngram_simple   = true;
        room.n_batch        = 36;
        room.n_ubatch       = 36;
        server_config plain = room;
        plain.draft         = false;
        std::vector<response> want;
        {
            test_server server(plain);
            want = run(server, { copy, other });
        }
        test_server                 server(room);
        const std::vector<response> got = run(server, { copy, other });
        print_stats("long copy", got[0]);
        print_stats("beside a long copy", got[1]);
        check_same("long copy", got[0], want[0]);
        check_same("beside a long copy", got[1], want[1]);
        CHECK(got[0].stats.n_draft_tokens - got[0].stats.n_draft_tree_nodes >= 24,
              "long copy: %d tokens drafted, %d of them in trees", (int) got[0].stats.n_draft_tokens,
              (int) got[0].stats.n_draft_tree_nodes);
        CHECK(got[1].stats.n_draft_verif_steps > got[1].stats.n_draft_tree_rounds,
              "beside a long copy: no chain round");
    }

    // targets that cannot have a tree: one undoes tokens by replaying a checkpoint, one has M-RoPE positions
    const struct {
        const char * what;
        llm_arch     arch;
        const char * name;
    } targets[] = {
        { "hybrid target", LLM_ARCH_GRANITE_HYBRID, "granitehybrid" },
        { "M-RoPE target", LLM_ARCH_QWEN3VL,        "qwen3vl"       },
    };

    for (const auto & target : targets) {
        server_config other = cfg;
        other.n_parallel    = 1;
        other.target        = path_target + "." + target.name;
        write_target(other.target, target.arch, target.name);
        response want;
        {
            server_config plain = other;
            plain.draft         = false;
            test_server server(plain);
            want = run_one(server, a);
        }
        {
            test_server    server(other);
            const response got = run_one(server, a);
            check_same(target.what, got, want);
            check_chain(target.what, got);
        }
        remove(other.target.c_str());
    }
}

// an argument names the one test to run
int main(int argc, char ** argv) {
    const char * tmpdir = getenv("TMPDIR");
    std::string dir = std::string(tmpdir ? tmpdir : "/tmp") + "/test-server-draft-tree-XXXXXX";
    GGML_ASSERT(mkdtemp(&dir[0]));
    path_target = dir + "/target.gguf";
    path_draft  = dir + "/draft.gguf";

    common_init();
    llama_backend_init();

    write_target(path_target);
    write_draft(path_draft);

    const std::pair<const char *, void (*)()> tests[] = {
        { "share rule",        test_share_rule        },
        { "shared rows",       test_shared_rows       },
        { "long chains",       test_long_chain        },
        { "same output",       test_same_output       },
        { "two slots",         test_two_slots         },
        { "end of generation", test_end_of_generation },
        { "limits",            test_limits            },
        { "preemption",        test_preemption        },
        { "draft rows",        test_draft_rows        },
        { "context limit",     test_context_limit     },
        { "failed walk",       test_failed_walk       },
        { "prompt beside",     test_prompt_beside     },
        { "full batch",        test_full_batch        },
        { "refusals",          test_refusals          },
    };
    for (const auto & test : tests) {
        if (argc > 1 && std::string(argv[1]) != test.first) {
            continue;
        }
        const int before = n_failed;
        test.second();
        fprintf(stderr, "%-20s %s\n", test.first, n_failed == before ? "ok" : "FAIL");
    }

    remove(path_target.c_str());
    remove(path_draft.c_str());
    rmdir(dir.c_str());

    llama_backend_free();

    fprintf(stderr, "%s\n", n_failed ? "FAILED" : "OK");
    return n_failed ? 1 : 0;
}

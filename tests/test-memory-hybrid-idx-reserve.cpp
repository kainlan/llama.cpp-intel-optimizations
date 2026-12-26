// Host only: a tiny qwen4exp model on the CPU, no device, no model file.
//
// The k-pool sizes of the graph reserve are read through get_n_kpool() before any batch is applied, so a reserve
// context over fewer streams than the cache owns must carry them as well as the full context. With a split
// (non kv_unified) cache and several sequences the per-stream reserve is the one the measure and the scheduler
// reserve take.
//
// The same model also decodes with its KV in a decode room (llama_kv_room, here a CPU buffer), against itself without
// one.

#include "../src/llama-context.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "test-tiny-model.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            n_failed++;                                                       \
            fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
        }                                                                     \
    } while (0)

// the K and V type of the room cases, which run once with each; the indexer keeps F16 whatever this says
static ggml_type kv_type_under_test = GGML_TYPE_F16;

// kpool_pad of the library: one spare pool, rounded up to 64, never below 64
static uint32_t padded(uint32_t n_pool) {
    const uint32_t n = n_pool + 1;
    const uint32_t r = (n + 63) / 64 * 64;
    return r < 64 ? 64 : r;
}

static void run(bool kv_unified, uint32_t n_seq_max) {
    gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, moe_mandatory(LLM_ARCH_QWEN4EXP));

    llama_model_params mp                   = llama_model_default_params();
    mp.progress_callback                    = silent_model_load_progress;
    static ggml_backend_dev_t no_devices[1] = { nullptr };
    mp.devices                              = no_devices;
    mp.n_gpu_layers                         = 0;
    mp.load_mode                            = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts                      = false;

    tensor_data_params tp = { 1234, 0.1f };
    llama_model_ptr    model(llama_model_init_from_user(gguf.get(), set_tensor_data, &tp, mp));
    CHECK(model != nullptr, "the model did not build");
    if (!model) {
        return;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = 512 * n_seq_max;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_batch              = 64;
    cp.n_ubatch             = 64;
    cp.n_seq_max            = n_seq_max;
    cp.kv_unified           = kv_unified;
    cp.n_threads            = 2;
    cp.n_threads_batch      = 2;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "the context did not build");
    if (!ctx) {
        return;
    }

    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    CHECK(mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0, "no k-pool memory");
    if (!mem || !mem->get_mem_idx() || mem->get_kpool() == 0) {
        return;
    }

    const uint32_t n_stream = mem->get_mem_idx()->get_n_stream();
    CHECK(n_stream == (kv_unified ? 1u : n_seq_max), "the cache owns %u streams", n_stream);

    // the full reserve covers every stream
    {
        auto   full = mem->init_full();
        auto * c    = dynamic_cast<llama_memory_hybrid_idx_context *>(full.get());
        CHECK(c != nullptr, "full context type");
        CHECK(c->get_n_stream() == n_stream, "full context spans %u streams, want %u", c->get_n_stream(), n_stream);
        const uint32_t want = padded(mem->get_mem_idx()->get_size() / mem->get_kpool() * n_stream);
        CHECK(c->get_n_kpool() == want, "full n_kpool %u, want %u", c->get_n_kpool(), want);
        CHECK(c->get_n_kpool_new() >= 1, "full n_kpool_new %u", c->get_n_kpool_new());
    }

    // the reserve over each stream count up to the cache's own
    uint32_t prev = 0;
    for (uint32_t s = 1; s <= n_stream; ++s) {
        auto   res = mem->init_reserve(s);
        auto * c   = dynamic_cast<llama_memory_hybrid_idx_context *>(res.get());
        CHECK(c != nullptr, "reserve(%u) context type", s);
        if (!c) {
            continue;
        }
        CHECK(c->get_n_stream() == s, "reserve(%u) spans %u streams", s, c->get_n_stream());

        // worst case: every stream of the reserve fills its cells, so the bound scales with s, not with the cache
        const uint32_t n_pool_stream = mem->get_mem_idx()->get_size() / mem->get_kpool();
        const uint32_t n_pool_max    = n_pool_stream * s;
        const uint32_t want          = padded(n_pool_max);
        CHECK(c->get_n_kpool() == want, "reserve(%u) n_kpool %u, want %u", s, c->get_n_kpool(), want);
        CHECK(c->get_n_kpool() >= prev, "reserve(%u) n_kpool %u shrank below %u", s, c->get_n_kpool(), prev);
        CHECK(c->get_n_kpool_new() >= 1 && c->get_n_kpool_new() <= c->get_n_kpool(), "reserve(%u) n_kpool_new %u", s,
              c->get_n_kpool_new());
        prev = c->get_n_kpool();

        if (s == n_stream) {
            // the reserve over every stream is the full reserve
            auto   full = mem->init_full();
            auto * f    = dynamic_cast<llama_memory_hybrid_idx_context *>(full.get());
            CHECK(f->get_n_kpool() == c->get_n_kpool() && f->get_n_kpool_new() == c->get_n_kpool_new(),
                  "reserve(%u) differs from the full reserve", s);
        }
    }
    fprintf(stderr, "test-memory-hybrid-idx-reserve: unified=%d n_seq_max=%u streams=%u checked\n", (int) kv_unified,
            n_seq_max, n_stream);
}

// the K and V leaves that the nodes of a graph name, by form
struct kv_refs {
    uint32_t host = 0;
    uint32_t room = 0;
    uint32_t rot  = 0;  // rotation matrices, which have no form: one serves both
};

static bool count_kv_refs(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        auto * refs = static_cast<kv_refs *>(user_data);
        for (const ggml_tensor * src : t->src) {
            if (src && !src->view_src && (strstr(src->name, "cache_k") || strstr(src->name, "cache_v"))) {
                if (strstr(src->name, "_rot_")) {
                    refs->rot++;
                } else {
                    (strstr(src->name, "_room_") ? refs->room : refs->host)++;
                }
            }
        }
    }
    return false;  // no tensor data wanted
}

static void collect_log(ggml_log_level /*level*/, const char * text, void * user_data) {
    static_cast<std::string *>(user_data)->append(text);
}

static int count_of(const std::string & text, const char * what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) {
        n++;
    }
    return n;
}

// The same tiny model decoding twice: `host` without a room, `dev` with a room on a CPU buffer.
struct room_fixture {
    kv_refs     refs;
    uint64_t    n_submits    = 0;
    bool        fail_move_in = false;
    llama_token token        = 1;
    std::string dev_log;         // the lines of `dev`'s decodes
    bool        mtp    = false;  // both contexts run the draft graph of the model's MTP block
    llama_pos   n_past = 0;
    int         wrong  = 0;      // picks the tokens of the drafts that `dev` gets wrong

    // of both contexts, set before init()
    uint32_t n_ubatch  = 64;
    uint32_t n_rs_seq  = 0;
    uint32_t n_seq_max = 1;  // over one stream
    ggml_type type_k    = kv_type_under_test;
    ggml_type type_v    = kv_type_under_test;
    bool      can_room  = true;  // false: the K and V types are ones the room refuses

    llama_model_ptr   model;
    llama_context_ptr host;
    llama_context_ptr dev;
    llama_kv_room *   room = nullptr;  // of `dev`

    // dense: the GGUF names no compress ratio, so the model has no k-pool and no k-pool graph input
    bool init(uint32_t n_ctx = 512, uint32_t n_room = 256, bool dense = false, bool with_mtp = false) {
        mtp                   = with_mtp;
        // with MTP, one layer more: a linear and an attention layer stay in the trunk
        gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, moe_mandatory(LLM_ARCH_QWEN4EXP), mtp ? 3 : 0);
        if (mtp) {
            gguf_set_val_u32(gguf.get(), "qwen4exp.nextn_predict_layers", 1);
        }
        if (dense) {
            gguf_remove_key(gguf.get(), "qwen4exp.attention.compress_ratios");
        }

        llama_model_params mp                   = llama_model_default_params();
        mp.progress_callback                    = silent_model_load_progress;
        static ggml_backend_dev_t no_devices[1] = { nullptr };
        mp.devices                              = no_devices;
        mp.n_gpu_layers                         = 0;
        mp.load_mode                            = LLAMA_LOAD_MODE_NONE;
        mp.use_extra_bufts                      = false;
        mp.load_mtp                             = mtp;

        tensor_data_params tp = { 1234, 0.1f };
        model.reset(llama_model_init_from_user(gguf.get(), set_tensor_data, &tp, mp));
        CHECK(model != nullptr, "the model did not build");
        if (!model) {
            return false;
        }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                = n_ctx;
        cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_batch              = 64;
        cp.n_ubatch             = n_ubatch;
        cp.n_rs_seq             = n_rs_seq;
        cp.n_seq_max            = n_seq_max;
        cp.kv_unified           = true;
        cp.n_threads            = 1;
        cp.n_threads_batch      = 1;
        cp.ctx_type             = mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
        cp.type_k               = type_k;
        cp.type_v               = type_v;

        host.reset(llama_init_from_model(model.get(), cp));

        cp.cb_eval           = count_kv_refs;
        cp.cb_eval_user_data = &refs;
        dev.reset(llama_init_from_model(model.get(), cp));

        CHECK(host != nullptr && dev != nullptr, "a context did not build");
        if (!host || !dev) {
            return false;
        }

        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(dev.get()));
        CHECK(mem == nullptr || mem->get_mem_idx()->type_k() == GGML_TYPE_F16, "the indexer keys are not F16");
        CHECK(mem != nullptr && mem->room_create(ggml_backend_cpu_buffer_type(), n_room) == can_room, "room: %s",
              can_room ? "none" : "one for types it cannot attend to");
        if (!mem || !mem->get_room()) {
            return false;
        }
        room = mem->get_room();

        // one graph per reading: each step counted is one submission
        room->set_submit_count([this]() { return ++n_submits; });

        room->set_copy([this](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
            if (fail_move_in && strstr(dst->name, "_room_")) {
                return false;
            }
            std::vector<uint8_t> tmp(size);
            ggml_backend_tensor_get(src, tmp.data(), offset, size);
            ggml_backend_tensor_set(dst, tmp.data(), offset, size);
            return true;
        });

        return true;
    }

    // Decodes the next tokens of the sequence. A draft context takes the target's hidden state with each token.
    int decode(llama_context * ctx, std::vector<llama_token> & tokens) const {
        if (!mtp) {
            return llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));
        }

        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx),
                                                                                llama_batch_ext_free);
        std::vector<float>                                                state(llama_model_n_embd(model.get()) * 4);
        for (size_t t = 0; t < tokens.size(); ++t) {
            const llama_pos pos = n_past + t;
            const int32_t   idx = llama_batch_ext_add_token(batch.get(), 0, tokens[t]);
            for (size_t j = 0; j < state.size(); ++j) {
                state[j] = 0.01f * ((int) ((tokens[t] + j) % 13) - 6);
            }
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_embd_state(batch.get(), idx, { state.data(), 1, state.size() })) {
                return -1;
            }
            llama_batch_ext_set_output_logits(batch.get(), idx, t + 1 == tokens.size());
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }

    std::vector<llama_token> next_tokens(int32_t n_tokens) {
        const int32_t            n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> res;
        for (int32_t t = 0; t < n_tokens; ++t) {
            res.push_back(1 + (token++ % (n_vocab - 1)));
        }
        return res;
    }

    // One decode of `dev`: the form of its graph, from the names of its K and V, which are all of one form. A call that
    // is split into ubatches has them all in one form as well.
    template <typename F> llama_kv_form decode_dev(F && run, int i) {
        refs                            = {};
        ggml_log_callback log_callback  = nullptr;
        void *            log_user_data = nullptr;
        llama_log_get(&log_callback, &log_user_data);
        llama_log_set(collect_log, &dev_log);
        const int ret = run();
        llama_log_set(log_callback, log_user_data);
        CHECK(ret == 0, "step %d, room", i);
        CHECK((refs.host > 0) != (refs.room > 0), "step %d names %u host and %u room tensors", i, refs.host, refs.room);
        // a quantized type is rotated, in each form
        CHECK(!ggml_is_quantized(type_k) || refs.rot > 0, "step %d names no rotation", i);

        return refs.room > 0 ? LLAMA_KV_FORM_ROOM : LLAMA_KV_FORM_HOST;
    }

    // the masked attention of the room adds in another order than the row lists of the host
    void compare_logits(int32_t i_host, int32_t i_dev, int i) const {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const float * a       = llama_get_logits_ith(host.get(), i_host);
        const float * b       = llama_get_logits_ith(dev.get(), i_dev);
        CHECK(a != nullptr && b != nullptr, "step %d has no logits", i);
        if (a == nullptr || b == nullptr) {
            return;
        }
        for (int32_t t = 0; t < n_vocab; ++t) {
            if (!(std::fabs(a[t] - b[t]) <= 1e-3f * (1.0f + std::fabs(a[t])))) {
                CHECK(false, "step %d, row %d, token %d: logit %g against %g", i, i_dev, t, b[t], a[t]);
                break;
            }
        }
    }

    // Decodes the same n_tokens in both contexts and compares the logits of the last one.
    llama_kv_form step(int32_t n_tokens, int i) {
        std::vector<llama_token> tokens = next_tokens(n_tokens);
        CHECK(decode(host.get(), tokens) == 0, "step %d, host", i);
        const llama_kv_form form = decode_dev([&]() { return decode(dev.get(), tokens); }, i);
        n_past += n_tokens;
        compare_logits(-1, -1, i);

        return form;
    }

    // Decodes tokens at pos and asks for the logits of each, as a check of a draft does.
    static int decode_all(llama_context *                  ctx,
                          const std::vector<llama_token> & tokens,
                          llama_pos                        pos,
                          llama_seq_id                     seq_id = 0) {
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t t = 0; t < tokens.size(); ++t) {
            batch.token[t]     = tokens[t];
            batch.pos[t]       = pos + t;
            batch.n_seq_id[t]  = 1;
            batch.seq_id[t][0] = seq_id;
            batch.logits[t]    = 1;
        }
        batch.n_tokens = tokens.size();
        const int ret  = llama_decode(ctx, batch);
        llama_batch_free(batch);
        return ret;
    }

    // A draft: `dev` decodes n_tokens and then drops all but the first n_keep, whose tokens alone were right. `host`
    // never drafts: it decodes the n_keep tokens. The logits of the kept rows are compared. The first token is always
    // right, as the one the target chose itself: the recurrent state rolls back all of a batch but one token.
    llama_kv_form check(int32_t n_tokens, int32_t n_keep, int i) {
        const int32_t            n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> tokens  = next_tokens(n_keep);
        CHECK(decode_all(host.get(), tokens, n_past) == 0, "step %d, host", i);
        for (int32_t t = n_keep; t < n_tokens; ++t) {
            tokens.push_back(1 + ((token + 11 + 17 * wrong + 5 * t) % (n_vocab - 1)));
        }
        const llama_kv_form form = decode_dev([&]() { return decode_all(dev.get(), tokens, n_past); }, i);
        for (int32_t t = 0; t < n_keep; ++t) {
            compare_logits(t, t, i);
        }
        n_past += n_keep;
        if (n_keep < n_tokens) {
            CHECK(llama_memory_seq_rm(llama_get_memory(dev.get()), 0, n_past, -1), "step %d: not rolled back", i);
        }

        return form;
    }
};

static std::vector<uint8_t> state_of(llama_context * ctx) {
    std::vector<uint8_t> res(llama_state_seq_get_size(ctx, 0));
    CHECK(llama_state_seq_get_data(ctx, res.data(), res.size(), 0) == res.size(), "no state");
    return res;
}

// A state saved after steps in the room restores into a new context, which then decodes as the one that saved it.
static void run_room_state() {
    room_fixture f;
    room_fixture g;
    if (!f.init() || !g.init()) {
        return;
    }

    f.step(20, 0);
    for (int i = 1; i <= 8; ++i) {
        CHECK(f.step(1, i) == LLAMA_KV_FORM_ROOM, "step %d ran in host form", i);
    }

    const std::vector<uint8_t> state = state_of(f.dev.get());
    CHECK(llama_state_seq_set_data(g.dev.get(), state.data(), state.size(), 0) == state.size(), "not restored");
    CHECK(llama_state_seq_set_data(g.host.get(), state.data(), state.size(), 0) == state.size(), "not restored");
    g.n_past = f.n_past;
    g.token  = f.token;
    CHECK(state_of(g.dev.get()) == state, "the restored state differs");

    for (int i = 9; i <= 12; ++i) {
        f.step(1, i);
        g.step(1, i);
    }
    CHECK(state_of(f.dev.get()) == state_of(g.dev.get()), "the restored context decodes another state");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: state saved in the room checked\n");
}

// The row-list attention reads K and V of one type, so a context whose K and V differ has no room.
static void run_room_mixed_types() {
    const std::pair<ggml_type, ggml_type> mixed[] = {
        { GGML_TYPE_F16,   GGML_TYPE_NVFP4 },
        { GGML_TYPE_NVFP4, GGML_TYPE_F16   },
    };
    for (const auto & [k, v] : mixed) {
        room_fixture f;
        f.type_k   = k;
        f.type_v   = v;
        f.can_room = false;
        f.init();
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: no room for K and V of two types\n");
}

// A state saved with one K or V type is refused by a context of another, with a message that says which option to set.
static void run_state_type_mismatch() {
    struct type_pair {
        ggml_type    k, v;
        const char * flag;  // the option the refusal has to name
    };

    const type_pair saved_f16[] = {
        { GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, "-ctk f16" },
        { GGML_TYPE_F16,   GGML_TYPE_NVFP4, "-ctv f16" },
    };
    const type_pair saved_nvfp4[] = {
        { GGML_TYPE_F16,   GGML_TYPE_F16, "-ctk nvfp4" },
        { GGML_TYPE_NVFP4, GGML_TYPE_F16, "-ctv nvfp4" },
    };

    for (const ggml_type saved : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
        kv_type_under_test = saved;
        room_fixture f;
        if (!f.init()) {
            break;
        }
        f.step(20, 0);
        const std::vector<uint8_t> state = state_of(f.dev.get());

        for (const type_pair & other : saved == GGML_TYPE_F16 ? saved_f16 : saved_nvfp4) {
            room_fixture g;
            g.type_k   = other.k;
            g.type_v   = other.v;
            g.can_room = other.k == other.v;
            g.init();
            if (!g.host) {
                break;
            }
            std::string       log;
            ggml_log_callback log_callback  = nullptr;
            void *            log_user_data = nullptr;
            llama_log_get(&log_callback, &log_user_data);
            llama_log_set(collect_log, &log);
            const size_t n_read = llama_state_seq_set_data(g.host.get(), state.data(), state.size(), 0);
            llama_log_set(log_callback, log_user_data);
            CHECK(n_read == 0, "a %s state restored into %s / %s", ggml_type_name(saved), ggml_type_name(other.k),
                  ggml_type_name(other.v));
            CHECK(log.find(other.flag) != std::string::npos, "the refusal does not name %s:\n%s", other.flag,
                  log.c_str());
        }
    }
    kv_type_under_test = GGML_TYPE_F16;

    fprintf(stderr, "test-memory-hybrid-idx-reserve: a state of another KV type refused\n");
}

static const char * form_name(llama_kv_form form) {
    return form == LLAMA_KV_FORM_ROOM ? "room" : "host";
}

// One-token steps in the room give the logits of the host tensors, and each step's graph names the K and V of its own
// form. A step falls back to the host tensors between two room steps of the same shape, so a graph reused across the
// forms would name the wrong ones. Each stay before a fallback is long enough for the next step to move in at once.
static void run_room_decode(bool dense) {
    room_fixture f;
    if (!f.init(512, 256, dense)) {
        return;
    }

    CHECK(f.step(20, 0) == LLAMA_KV_FORM_HOST, "the prompt names room tensors");

    constexpr int LONG_STAY = llama_kv_room_stay::MIN_STAY + 1;

    for (int i = 1; i <= 2 * (LONG_STAY + 1) + 2; ++i) {
        const bool to_host = i == LONG_STAY + 1 || i == 2 * (LONG_STAY + 1);
        if (to_host) {
            // a host write of one cell, and a copy of it into the room that fails
            CHECK(f.room->take_back(), "step %d: no take back", i);
            f.room->mark(LLAMA_KV_FORM_HOST, 0);
        }
        f.fail_move_in           = to_host;
        const llama_kv_form form = f.step(1, i);
        f.fail_move_in           = false;

        CHECK(form == (to_host ? LLAMA_KV_FORM_HOST : LLAMA_KV_FORM_ROOM), "step %d ran in %s form", i,
              form_name(form));
    }

    // the context counts the one-token steps of each form, not the prompt; one backend makes one split and no copy
    const llama_kv_room_steps & in_room = f.room->get_steps(LLAMA_KV_FORM_ROOM);
    const llama_kv_room_steps & in_host = f.room->get_steps(LLAMA_KV_FORM_HOST);
    CHECK(in_room.n_steps == (uint32_t) (2 * LONG_STAY + 2) && in_host.n_steps == 2,
          "counted %u room and %u host steps", in_room.n_steps, in_host.n_steps);
    for (const llama_kv_room_steps & s : { in_room, in_host }) {
        CHECK(s.max_splits == 1, "max splits %d", s.max_splits);
        CHECK(s.max_input == 0 && s.max_kv == 0 && s.max_other == 0, "copies input %zu kv %zu other %zu", s.max_input,
              s.max_kv, s.max_other);
        CHECK(s.n_submits == s.n_steps && s.max_submits == 1, "%llu submissions in %u steps, max %llu",
              (unsigned long long) s.n_submits, s.n_steps, (unsigned long long) s.max_submits);
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: decode in the room checked\n");
}

// The stay rule of docs/design/sycl-kv-commits-with-fill.md 8.6: after a stay shorter than 32 steps the next move in
// waits for 32 one-token batches in a row, otherwise the first one-token batch moves in. A longer batch and a read of
// the KV both end a stay.
static void run_room_stay() {
    room_fixture f;
    if (!f.init()) {
        return;
    }

    int i = 0;

    auto run_steps = [&](int n, int32_t n_tokens, llama_kv_form want, const char * what) {
        for (int k = 0; k < n; ++k, ++i) {
            const llama_kv_form form = f.step(n_tokens, i);
            CHECK(form == want, "step %d, %s %d of %d: ran in %s form", i, what, k + 1, n, form_name(form));
        }
    };
    auto read_kv = [&]() {
        std::vector<uint8_t> state(llama_state_seq_get_size(f.dev.get(), 0));
        CHECK(llama_state_seq_get_data(f.dev.get(), state.data(), state.size(), 0) == state.size(), "no state");
    };

    run_steps(1, 20, LLAMA_KV_FORM_HOST, "prompt");
    run_steps(31, 1, LLAMA_KV_FORM_ROOM, "first stay, step");
    // a stay of 31 steps is short: the next move in waits for 32 one-token batches in a row
    run_steps(1, 2, LLAMA_KV_FORM_HOST, "two-token batch");
    run_steps(20, 1, LLAMA_KV_FORM_HOST, "waiting, batch");
    run_steps(1, 2, LLAMA_KV_FORM_HOST, "two-token batch");
    run_steps(31, 1, LLAMA_KV_FORM_HOST, "waiting again, batch");
    run_steps(32, 1, LLAMA_KV_FORM_ROOM, "second stay, step");
    // a stay of 32 steps: the next one-token batch moves in at once
    read_kv();
    run_steps(1, 1, LLAMA_KV_FORM_ROOM, "after a long stay, step");
    // and a read after one step makes a short stay
    read_kv();
    run_steps(1, 1, LLAMA_KV_FORM_HOST, "after a short stay, batch");
    // a check batch counts as a decode step: 32 batches of either kind in a row
    for (int k = 2; k <= 32; ++k, ++i) {
        const llama_kv_form form = k % 2 == 0 ? f.check(2, 2, i) : f.step(1, i);
        CHECK(form == (k == 32 ? LLAMA_KV_FORM_ROOM : LLAMA_KV_FORM_HOST), "waiting, decode step %d: ran in %s form", k,
              form_name(form));
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the stay rule checked\n");
}

// A stay reserves its graph when it moves in, over a context of exactly the room's cells: a step spans the cells in
// use, which stay below that count. A re-reserve of the context during a stay is followed by one of the room.
static void run_room_reserve() {
    room_fixture f;
    if (!f.init(1024, 512)) {
        return;
    }

    // n_ctx is twice the room: a reserve over the context's worst case would plan 1024 cells
    {
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(f.dev.get()));

        const llama_memory_context_ptr mctx = mem->init_reserve_room();
        const auto *                   ctx  = dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx.get());

        CHECK(ctx->get_attn()->get_n_kv() == 512, "attention reserves %u cells", ctx->get_attn()->get_n_kv());
        CHECK(ctx->get_idx()->get_n_kv() == 512, "the indexer reserves %u cells", ctx->get_idx()->get_n_kv());
    }

    int  i         = 0;
    auto run_steps = [&](int n, int32_t n_tokens, llama_kv_form want) {
        for (int k = 0; k < n; ++k, ++i) {
            const llama_kv_form form = f.step(n_tokens, i);
            CHECK(form == want, "step %d ran in %s form", i, form_name(form));
        }
    };
    auto check_lines = [&](int n_move_in, int n_again, const char * when) {
        CHECK(count_of(f.dev_log, "llama_kv_room: move in") == n_move_in, "%s: %d move-in lines, not %d", when,
              count_of(f.dev_log, "llama_kv_room: move in"), n_move_in);
        CHECK(count_of(f.dev_log, "llama_kv_room: reserve again") == n_again, "%s: %d reserve-again lines, not %d",
              when, count_of(f.dev_log, "llama_kv_room: reserve again"), n_again);
        CHECK(count_of(f.dev_log, "512 cells") == n_move_in + n_again, "%s: a line does not name the room's cells",
              when);
    };

    run_steps(10, 20, LLAMA_KV_FORM_HOST);  // 200 cells, the steps go past the 256th
    check_lines(0, 0, "prompt");
    run_steps(80, 1, LLAMA_KV_FORM_ROOM);
    check_lines(1, 0, "first stay");

    llama_set_embeddings(f.host.get(), true);
    llama_set_embeddings(f.host.get(), false);
    llama_set_embeddings(f.dev.get(), true);
    llama_set_embeddings(f.dev.get(), false);
    run_steps(4, 1, LLAMA_KV_FORM_ROOM);
    check_lines(1, 1, "re-reserved stay");

    run_steps(1, 2, LLAMA_KV_FORM_HOST);
    f.fail_move_in = true;
    run_steps(1, 1, LLAMA_KV_FORM_HOST);
    f.fail_move_in = false;
    check_lines(1, 1, "failed move in");
    run_steps(2, 1, LLAMA_KV_FORM_ROOM);
    check_lines(2, 1, "second stay");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the room's graph reserve checked\n");
}

// The draft graph of an MTP block is keyed on the form as well: a host-form step between room steps of the same shape
// names the host tensors.
static void run_room_mtp() {
    room_fixture f;
    // without the k-pool, whose row-list group differs between the forms and would refuse the reuse by itself
    if (!f.init(512, 256, true, true)) {
        return;
    }

    f.step(20, 0);
    // a stay long enough for the next step after the fallback to move in at once
    constexpr int LONG_STAY = llama_kv_room_stay::MIN_STAY + 1;
    for (int i = 1; i <= LONG_STAY + 2; ++i) {
        const bool to_host = i == LONG_STAY + 1;
        if (to_host) {
            CHECK(f.room->take_back(), "step %d: no take back", i);
            f.room->mark(LLAMA_KV_FORM_HOST, 0);
        }
        f.fail_move_in           = to_host;
        const llama_kv_form form = f.step(1, i);
        f.fail_move_in           = false;
        CHECK(form == (to_host ? LLAMA_KV_FORM_HOST : LLAMA_KV_FORM_ROOM), "draft step %d ran in %s form", i,
              form_name(form));
    }

    // the catch-up on a checked batch is a draft call, but no check batch
    CHECK(f.step(2, LONG_STAY + 3) == LLAMA_KV_FORM_HOST, "a catch-up of 2 tokens ran in the room");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the draft graph's form checked\n");
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY: every third one-token step moves the whole room back, and into the room again
// when the step runs there. The stay goes on. In host form the logits keep every bit of the run without a room.
static void run_room_forced_moves(bool host_only) {
    set_env("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY", "3");
    set_env("GGML_SYCL_KV_DECODE_ROOM_HOST", host_only ? "1" : nullptr);
    room_fixture f;
    const bool   built = f.init();
    set_env("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY", nullptr);
    set_env("GGML_SYCL_KV_DECODE_ROOM_HOST", nullptr);
    if (!built) {
        return;
    }

    // copies of the whole room, by direction, and the tensors of the room
    int                   full_in  = 0;
    int                   full_out = 0;
    std::set<std::string> twins;
    f.room->set_copy([&](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
        const bool to_room = strstr(dst->name, "_room_") != nullptr;
        if (size == f.room->get_n_cells() * dst->nb[1]) {
            (to_room ? full_in : full_out)++;
        }
        if (to_room) {
            twins.insert(dst->name);
        }
        std::vector<uint8_t> tmp(size);
        ggml_backend_tensor_get(src, tmp.data(), offset, size);
        ggml_backend_tensor_set(dst, tmp.data(), offset, size);
        return true;
    });

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(f.model.get()));

    f.step(20, 0);
    for (int i = 1; i <= 9; ++i) {
        const llama_kv_form form = f.step(1, i);
        CHECK(form == (host_only ? LLAMA_KV_FORM_HOST : LLAMA_KV_FORM_ROOM), "step %d ran in %s form", i,
              form_name(form));
        if (host_only) {
            CHECK(memcmp(llama_get_logits_ith(f.host.get(), -1), llama_get_logits_ith(f.dev.get(), -1),
                         n_vocab * sizeof(float)) == 0,
                  "step %d: the logits are not equal in every bit", i);
        }
    }

    // three forced moves in nine steps. The room is moved in whole once by the first move in, and once more by each
    // forced move of a step in room form.
    const int n_twins = twins.size();
    CHECK(n_twins > 0 && full_out == 3 * n_twins, "%d whole copies back of %d tensors", full_out, n_twins);
    CHECK(full_in == (host_only ? 1 : 4) * n_twins, "%d whole copies in of %d tensors", full_in, n_twins);

    fprintf(stderr, "test-memory-hybrid-idx-reserve: forced moves checked, %s form\n", host_only ? "host" : "room");
}

// GGML_SYCL_KV_DECODE_ROOM_SHADOW: one step also runs its graph in both forms. On one backend every input of the two
// attentions is equal, and the step and what follows it keep every bit of a run without the shadow.
static void run_room_shadow() {
    set_env("GGML_SYCL_KV_DECODE_ROOM_SHADOW", "3");
    room_fixture f;
    const bool   built = f.init();
    set_env("GGML_SYCL_KV_DECODE_ROOM_SHADOW", nullptr);
    room_fixture plain;
    if (!built || !plain.init()) {
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(f.model.get()));

    for (int i = 0; i <= 6; ++i) {
        const int32_t n_tokens = i == 0 ? 20 : 1;
        f.step(n_tokens, i);
        plain.step(n_tokens, i);
        CHECK(memcmp(llama_get_logits_ith(f.dev.get(), -1), llama_get_logits_ith(plain.dev.get(), -1),
                     n_vocab * sizeof(float)) == 0,
              "step %d: the shadow changed the logits", i);
    }

    CHECK(state_of(f.dev.get()) == state_of(plain.dev.get()), "the shadow changed the state");

    const std::string & log      = f.dev_log;
    const int           n_layers = count_of(log, "llama_kv_room: shadow layer ");
    CHECK(n_layers > 0, "no layer line:\n%s", log.c_str());
    CHECK(count_of(log, "DIFFERS") == 0, "an input or a write differs:\n%s", log.c_str());
    CHECK(count_of(log, "Q equal, K equal, V equal") == n_layers, "not every layer compared:\n%s", log.c_str());
    CHECK(count_of(log, "llama_kv_room: shadow: step 3 in room form") == 1, "no step line:\n%s", log.c_str());
    CHECK(count_of(log, "room 0,") + count_of(log, "host 0;") == 0, "a pass wrote no row:\n%s", log.c_str());
    CHECK(count_of(log, "room pass repeated equal") == 1, "the state was not put back:\n%s", log.c_str());
    CHECK(count_of(log, "with the room's attention equal") == 1, "the passes went apart:\n%s", log.c_str());
    CHECK(count_of(plain.dev_log, "shadow") == 0, "a room without the switch ran a shadow");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the shadow checked\n%s", log.c_str());
}

// The load plans a room slot for each of the model's own layers. The target context, which holds them, names the device
// of a room; the draft context, which holds the MTP block alone, names none and so asks for no slot.
static void run_room_device() {
    room_fixture f;
    if (!f.init(512, 256, false, true)) {
        return;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = 512;
    cp.n_batch              = 64;
    cp.n_ubatch             = 64;
    cp.n_threads            = 1;
    cp.n_threads_batch      = 1;
    llama_context_ptr target(llama_init_from_model(f.model.get(), cp));
    CHECK(target != nullptr, "the target context did not build");
    if (!target) {
        return;
    }

    const auto room_device = [](llama_context * ctx, bool idx) -> ggml_backend_dev_t {
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
        CHECK(mem != nullptr && mem->get_mem_idx() != nullptr, "no indexer memory");
        if (!mem || !mem->get_mem_idx()) {
            return nullptr;
        }
        return idx ? mem->get_mem_idx()->get_room_device() : mem->get_mem_attn()->get_room_device();
    };
    for (const bool idx : { false, true }) {
        const char * name = idx ? "indexer" : "attention";
        CHECK(room_device(target.get(), idx) != nullptr, "the target's %s KV names no room device", name);
        CHECK(room_device(f.host.get(), idx) == nullptr, "the draft's %s KV names a room device", name);
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the room's device checked\n");
}

// The most rows of a check batch, and the rollback the recurrent state then needs.
static constexpr int32_t CHECK_ROWS = llama_kv_room_steps::MAX_ROWS;

// Forty rounds of a check batch and, in every second round, a one-token step. All row counts and all counts of kept
// rows take turns, so the rejections fall on every position of a batch and of a pool. A rejected draft leaves no trace:
// - the logits of the kept rows are those of a context that never drafted;
// - with other wrong tokens in the rejected rows, every bit of the logits and of the state is the same;
// - the stay goes on: one move in, nothing copied back, no graph reserved again.
static void run_room_check_batch(bool dense) {
    room_fixture f;
    room_fixture other;
    f.n_rs_seq     = CHECK_ROWS;
    other.n_rs_seq = CHECK_ROWS;
    other.wrong    = 1;
    if (!f.init(512, 256, dense) || !other.init(512, 256, dense)) {
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(f.model.get()));

    const auto compare = [&](int32_t n_rows, int i) {
        for (int32_t t = 0; t < n_rows; ++t) {
            CHECK(memcmp(llama_get_logits_ith(f.dev.get(), t), llama_get_logits_ith(other.dev.get(), t),
                         n_vocab * sizeof(float)) == 0,
                  "round %d, row %d: the rejected tokens changed the logits", i, t);
        }
    };

    CHECK(f.step(20, 0) == LLAMA_KV_FORM_HOST, "the prompt names room tensors");
    other.step(20, 0);

    uint32_t      n_by_rows[CHECK_ROWS] = {};
    int32_t       n_tokens              = 2;
    int32_t       n_keep                = 1;
    constexpr int N_ROUNDS              = 40;
    for (int i = 1; i <= N_ROUNDS; ++i) {
        CHECK(f.check(n_tokens, n_keep, i) == LLAMA_KV_FORM_ROOM, "round %d: %d rows ran in host form", i, n_tokens);
        other.check(n_tokens, n_keep, i);
        compare(n_keep, i);
        n_by_rows[n_tokens - 1]++;

        if (i % 2 == 0) {
            CHECK(f.step(1, i) == LLAMA_KV_FORM_ROOM, "round %d: the one-token step ran in host form", i);
            other.step(1, i);
            compare(1, i);
            n_by_rows[0]++;
        }

        if (++n_keep > n_tokens) {
            n_keep   = 1;
            n_tokens = n_tokens == CHECK_ROWS ? 2 : n_tokens + 1;
        }
    }

    CHECK(count_of(f.dev_log, "llama_kv_room: move in") == 1, "%d moves in",
          count_of(f.dev_log, "llama_kv_room: move in"));
    CHECK(count_of(f.dev_log, "llama_kv_room: reserve again") == 0, "the stay reserved its graph again");

    const llama_kv_room_steps & in_room = f.room->get_steps(LLAMA_KV_FORM_ROOM);
    const llama_kv_room_steps & in_host = f.room->get_steps(LLAMA_KV_FORM_HOST);
    CHECK(in_host.n_steps == 0, "counted %u host steps", in_host.n_steps);
    for (int32_t r = 0; r < CHECK_ROWS; ++r) {
        CHECK(in_room.n_by_rows[r] == n_by_rows[r], "counted %u steps of %d rows, not %u", in_room.n_by_rows[r], r + 1,
              n_by_rows[r]);
    }

    // The recurrent state keeps the inputs of the last batch to replay them, rejected rows included, and a save writes
    // those rows too. A batch of the most rows, all kept, writes over every one of them.
    CHECK(f.check(CHECK_ROWS, CHECK_ROWS, N_ROUNDS + 1) == LLAMA_KV_FORM_ROOM, "the last check ran in host form");
    other.check(CHECK_ROWS, CHECK_ROWS, N_ROUNDS + 1);
    compare(CHECK_ROWS, N_ROUNDS + 1);
    CHECK(state_of(f.dev.get()) == state_of(other.dev.get()), "the rejected tokens changed the state");

    // the state above moved the room back: the host tensors go on from the same bytes. A host write of one cell gives
    // the failing move in a cell to copy.
    f.room->mark(LLAMA_KV_FORM_HOST, 0);
    f.fail_move_in = true;
    CHECK(f.step(1, N_ROUNDS + 2) == LLAMA_KV_FORM_HOST, "the step after a failed move in names room tensors");
    CHECK(f.check(3, 1, N_ROUNDS + 3) == LLAMA_KV_FORM_HOST, "the check after a failed move in names room tensors");
    CHECK(in_host.n_by_rows[0] == 1 && in_host.n_by_rows[2] == 1, "the host steps are not counted by rows");
    f.fail_move_in = false;

    fprintf(stderr, "test-memory-hybrid-idx-reserve: check batches in the room checked%s\n", dense ? ", dense" : "");
}

// A rejection, then a move of the authority before the next step writes over the rejected cells. The copy back takes the
// cells the room wrote, rejected ones included, and none of them may land on a kept row.
static void run_room_check_take_back() {
    for (int32_t n_tokens = 2; n_tokens <= CHECK_ROWS; ++n_tokens) {
        for (int32_t n_keep = 1; n_keep <= n_tokens; ++n_keep) {
            room_fixture f;
            f.n_rs_seq = CHECK_ROWS;
            if (!f.init()) {
                return;
            }
            f.step(20 + n_keep, 0);  // another place in the pool for each
            // long enough that the next decode step after the stay moves in at once
            for (int i = 1; i <= (int) llama_kv_room_stay::MIN_STAY; ++i) {
                f.step(1, i);
            }

            int i = 100 * n_tokens + 10 * n_keep;
            CHECK(f.check(n_tokens, n_keep, i) == LLAMA_KV_FORM_ROOM, "check %d ran in host form", i);
            CHECK(f.room->take_back(), "check %d: no take back", i);

            // the host writes the cells of the rejected rows, then rejects as well. Its write of one cell before that
            // gives the failing move in a cell to copy.
            f.room->mark(LLAMA_KV_FORM_HOST, 0);
            f.fail_move_in = true;
            CHECK(f.step(1, i + 1) == LLAMA_KV_FORM_HOST, "step %d ran in room form", i + 1);
            CHECK(f.check(n_tokens, n_keep, i + 2) == LLAMA_KV_FORM_HOST, "check %d ran in room form", i + 2);
            f.fail_move_in = false;

            // and the room takes over from there
            CHECK(f.check(n_tokens, n_keep, i + 3) == LLAMA_KV_FORM_ROOM, "check %d ran in host form", i + 3);
            CHECK(f.step(1, i + 4) == LLAMA_KV_FORM_ROOM, "step %d ran in host form", i + 4);
        }
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: a move after a rejection checked\n");
}

// Another sequence of the same stream ends right after a rejection, and the next batch takes its cells instead of the
// rejected ones. The sequence then has as many cells as before the rejection, but other ones: the pools have to follow.
static void run_room_check_other_cells() {
    for (int32_t n_tokens = 2; n_tokens <= CHECK_ROWS; ++n_tokens) {
        for (int32_t n_pos = 0; n_pos < 4; ++n_pos) {  // each place in a pool
            room_fixture f;
            f.n_rs_seq  = CHECK_ROWS;
            f.n_seq_max = 2;
            if (!f.init()) {
                return;
            }

            const std::vector<llama_token> tokens = f.next_tokens(20);
            for (llama_context * ctx : { f.host.get(), f.dev.get() }) {
                CHECK(f.decode_all(ctx, tokens, 0, 1) == 0, "the other sequence's prompt failed");
            }
            f.step(20 + n_pos, 0);
            for (int i = 1; i <= (int) llama_kv_room_stay::MIN_STAY; ++i) {
                f.step(1, i);
            }

            const int i = 100 * n_tokens + 10 * n_pos;
            CHECK(f.check(n_tokens, 1, i) == LLAMA_KV_FORM_ROOM, "check %d ran in host form", i);
            for (llama_context * ctx : { f.host.get(), f.dev.get() }) {
                CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1), "the other sequence did not end");
            }
            // as many tokens as were rejected, then enough to read every pool again
            f.check(n_tokens - 1, n_tokens - 1, i + 1);
            for (int k = 2; k < 8; ++k) {
                f.check(1, 1, i + k);
            }
        }
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: other cells after a rejection checked\n");
}

// A check batch runs in the room only when all its cells are below the room's size.
static void run_room_check_edge() {
    room_fixture f;
    f.n_rs_seq = CHECK_ROWS;
    if (!f.init(512, 256)) {
        return;
    }

    int i = 0;
    for (; i < 4; ++i) {
        f.step(54, i);
    }
    while (f.n_past < 252) {
        CHECK(f.step(1, i) == LLAMA_KV_FORM_ROOM, "step %d ran in host form", i);
        i++;
    }
    CHECK(f.check(4, 2, i) == LLAMA_KV_FORM_ROOM, "the last 4 cells: the check ran in host form");
    CHECK(f.check(3, 1, i + 1) == LLAMA_KV_FORM_HOST, "one cell past the room: the check ran in room form");
    // cell 255: the rejection freed what lay past the room
    CHECK(f.step(1, i + 2) == LLAMA_KV_FORM_ROOM, "the last cell: the step ran in host form");
    CHECK(f.check(2, 1, i + 3) == LLAMA_KV_FORM_HOST, "past the room: the check ran in room form");
    CHECK(f.step(1, i + 4) == LLAMA_KV_FORM_HOST, "past the room: the step ran in room form");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: check batches at the room's edge checked\n");
}

// The caller's mark admits a batch of 2 to 4 rows, not its row count.
static void run_room_check_mark() {
    room_fixture f;
    f.n_ubatch = 32;
    if (!f.init()) {
        return;
    }
    int i = 0;
    for (const int32_t n_rest : { 2, 3, 4 }) {
        CHECK(f.step(32 + n_rest, i++) == LLAMA_KV_FORM_HOST, "a prompt remainder of %d ran in the room", n_rest);
        CHECK(f.step(n_rest, i++) == LLAMA_KV_FORM_HOST, "a prompt of %d ran in the room", n_rest);
    }
    CHECK(f.check(5, 5, i++) == LLAMA_KV_FORM_HOST, "5 rows ran in the room");
    CHECK(f.check(4, 4, i++) == LLAMA_KV_FORM_ROOM, "a check batch ran in host form");
    CHECK(!f.room->is_check_batch(), "the mark outlived its batch");

    // a batch that fails takes the mark with it as well
    f.room->set_copy([](const ggml_tensor *, ggml_tensor *, size_t, size_t) { return false; });
    std::vector<llama_token> tokens = f.next_tokens(33);
    CHECK(f.decode(f.dev.get(), tokens) != 0, "a prompt ran without the rows of the room");
    CHECK(!f.room->is_check_batch(), "the mark outlived a failed batch");

    // a check batch of two ubatches
    room_fixture split;
    split.n_ubatch = 2;
    if (!split.init()) {
        return;
    }
    split.step(20, 0);
    CHECK(split.check(4, 4, 1) == LLAMA_KV_FORM_HOST, "a check batch of two ubatches ran in the room");
    CHECK(split.check(2, 2, 2) == LLAMA_KV_FORM_ROOM, "a check batch of one ubatch ran in host form");

    fprintf(stderr, "test-memory-hybrid-idx-reserve: the check batch's mark checked\n");
}

int main() {
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_NVFP4 }) {
        kv_type_under_test = type;
        fprintf(stderr, "test-memory-hybrid-idx-reserve: the room cases with %s K and V\n", ggml_type_name(type));
        run_room_shadow();
        run_room_device();
        run_room_forced_moves(true);
        run_room_forced_moves(false);
        run_room_reserve();
        run_room_mtp();
        run_room_decode(false);
        run_room_decode(true);
        run_room_stay();
        run_room_check_mark();
        run_room_check_batch(false);
        run_room_check_batch(true);
        run_room_check_take_back();
        run_room_check_other_cells();
        run_room_check_edge();
        run_room_state();
    }
    run_state_type_mismatch();
    run_room_mixed_types();
    kv_type_under_test = GGML_TYPE_F16;
    run(true, 1);
    run(false, 3);
    run(true, 3);
    return n_failed == 0 ? 0 : 1;
}

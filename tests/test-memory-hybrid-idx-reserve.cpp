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
};

static bool count_kv_refs(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        auto * refs = static_cast<kv_refs *>(user_data);
        for (const ggml_tensor * src : t->src) {
            if (src && !src->view_src && (strstr(src->name, "cache_k") || strstr(src->name, "cache_v"))) {
                (strstr(src->name, "_room_") ? refs->room : refs->host)++;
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
        cp.n_ubatch             = 64;
        cp.n_threads            = 1;
        cp.n_threads_batch      = 1;
        cp.ctx_type             = mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;

        host.reset(llama_init_from_model(model.get(), cp));

        cp.cb_eval           = count_kv_refs;
        cp.cb_eval_user_data = &refs;
        dev.reset(llama_init_from_model(model.get(), cp));

        CHECK(host != nullptr && dev != nullptr, "a context did not build");
        if (!host || !dev) {
            return false;
        }

        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(dev.get()));
        CHECK(mem != nullptr && mem->room_create(ggml_backend_cpu_buffer_type(), n_room), "no room");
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

    // Decodes the same n_tokens in both contexts and compares the logits. The form of dev's graph: the names of its
    // K and V, which are all of one form.
    llama_kv_form step(int32_t n_tokens, int i) {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        std::vector<llama_token> tokens;
        for (int32_t t = 0; t < n_tokens; ++t) {
            tokens.push_back(1 + (token++ % (n_vocab - 1)));
        }
        refs = {};
        CHECK(decode(host.get(), tokens) == 0, "step %d, host", i);
        ggml_log_callback log_callback  = nullptr;
        void *            log_user_data = nullptr;
        llama_log_get(&log_callback, &log_user_data);
        llama_log_set(collect_log, &dev_log);
        const int ret = decode(dev.get(), tokens);
        llama_log_set(log_callback, log_user_data);
        CHECK(ret == 0, "step %d, room", i);
        n_past += n_tokens;
        CHECK((refs.host > 0) != (refs.room > 0), "step %d names %u host and %u room tensors", i, refs.host, refs.room);

        const llama_kv_form form = refs.room > 0 ? LLAMA_KV_FORM_ROOM : LLAMA_KV_FORM_HOST;

        const float * a = llama_get_logits_ith(host.get(), -1);
        const float * b = llama_get_logits_ith(dev.get(), -1);
        CHECK(a != nullptr && b != nullptr, "step %d has no logits", i);
        if (a == nullptr || b == nullptr) {
            return form;
        }
        // the masked attention of the room adds in another order than the row lists of the host
        for (int32_t t = 0; t < n_vocab; ++t) {
            if (std::fabs(a[t] - b[t]) > 1e-3f * (1.0f + std::fabs(a[t]))) {
                CHECK(false, "step %d, token %d: logit %g against %g", i, t, b[t], a[t]);
                break;
            }
        }

        return form;
    }
};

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
              form == LLAMA_KV_FORM_ROOM ? "room" : "host");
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
            CHECK(form == want, "step %d, %s %d of %d: ran in %s form", i, what, k + 1, n,
                  form == LLAMA_KV_FORM_ROOM ? "room" : "host");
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
            CHECK(form == want, "step %d ran in %s form", i, form == LLAMA_KV_FORM_ROOM ? "room" : "host");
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
              form == LLAMA_KV_FORM_ROOM ? "room" : "host");
    }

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
              form == LLAMA_KV_FORM_ROOM ? "room" : "host");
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

    auto state_of = [](llama_context * ctx) {
        std::vector<uint8_t> res(llama_state_seq_get_size(ctx, 0));
        CHECK(llama_state_seq_get_data(ctx, res.data(), res.size(), 0) == res.size(), "no state");
        return res;
    };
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

int main() {
    run_room_shadow();
    run_room_device();
    run_room_forced_moves(true);
    run_room_forced_moves(false);
    run_room_reserve();
    run_room_mtp();
    run_room_decode(false);
    run_room_decode(true);
    run_room_stay();
    run(true, 1);
    run(false, 3);
    run(true, 3);
    return n_failed == 0 ? 0 : 1;
}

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

// One-token steps in the room give the logits of the host tensors, and each step's graph names the K and V of its own
// form. One step falls back to the host tensors between two room steps of the same shape, so a graph reused across the
// forms would name the wrong ones.
static void run_room_decode() {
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
    cp.n_ctx                = 512;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_batch              = 64;
    cp.n_ubatch             = 64;
    cp.n_threads            = 1;
    cp.n_threads_batch      = 1;

    llama_context_ptr host(llama_init_from_model(model.get(), cp));

    uint64_t n_submits = 0;  // read by the room of `dev` below, during its steps

    kv_refs refs;
    cp.cb_eval           = count_kv_refs;
    cp.cb_eval_user_data = &refs;
    llama_context_ptr dev(llama_init_from_model(model.get(), cp));

    CHECK(host != nullptr && dev != nullptr, "a context did not build");
    if (!host || !dev) {
        return;
    }

    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(dev.get()));
    CHECK(mem != nullptr && mem->room_create(ggml_backend_cpu_buffer_type(), 256), "no room");
    if (!mem || !mem->get_room()) {
        return;
    }
    llama_kv_room * room = mem->get_room();

    // one graph per reading: each step counted is one replay
    room->set_replay_count([&n_submits]() { return ++n_submits; });

    bool fail_move_in = false;
    room->set_copy([&](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
        if (fail_move_in && strstr(dst->name, "_room_")) {
            return false;
        }
        std::vector<uint8_t> tmp(size);
        ggml_backend_tensor_get(src, tmp.data(), offset, size);
        ggml_backend_tensor_set(dst, tmp.data(), offset, size);
        return true;
    });

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_token token = 1;
    auto        step  = [&](int32_t n_tokens, int i) {
        std::vector<llama_token> tokens;
        for (int32_t t = 0; t < n_tokens; ++t) {
            tokens.push_back(1 + (token++ % (n_vocab - 1)));
        }
        refs = {};
        CHECK(llama_decode(host.get(), llama_batch_get_one(tokens.data(), n_tokens)) == 0, "step %d, host", i);
        CHECK(llama_decode(dev.get(), llama_batch_get_one(tokens.data(), n_tokens)) == 0, "step %d, room", i);

        const float * a = llama_get_logits_ith(host.get(), -1);
        const float * b = llama_get_logits_ith(dev.get(), -1);
        CHECK(a != nullptr && b != nullptr, "step %d has no logits", i);
        if (a == nullptr || b == nullptr) {
            return;
        }
        // the masked attention of the room adds in another order than the row lists of the host
        for (int32_t t = 0; t < n_vocab; ++t) {
            if (std::fabs(a[t] - b[t]) > 1e-3f * (1.0f + std::fabs(a[t]))) {
                CHECK(false, "step %d, token %d: logit %g against %g", i, t, b[t], a[t]);
                break;
            }
        }
    };

    step(20, 0);
    CHECK(refs.host > 0 && refs.room == 0, "the prompt names %u host and %u room tensors", refs.host, refs.room);

    for (int i = 1; i <= 12; ++i) {
        const bool to_host = i == 4 || i == 8;
        if (to_host) {
            // a host write of one cell, and a copy of it into the room that fails
            CHECK(room->take_back(), "step %d: no take back", i);
            room->mark(LLAMA_KV_FORM_HOST, 0);
        }
        fail_move_in = to_host;
        step(1, i);
        fail_move_in = false;

        if (to_host) {
            CHECK(refs.host > 0 && refs.room == 0, "step %d names %u host and %u room tensors", i, refs.host,
                  refs.room);
        } else {
            CHECK(refs.room > 0 && refs.host == 0, "step %d names %u host and %u room tensors", i, refs.host,
                  refs.room);
        }
    }

    // the context counts the one-token steps of each form, not the prompt; one backend makes one split and no copy
    const llama_kv_room_steps & in_room = room->get_steps(LLAMA_KV_FORM_ROOM);
    const llama_kv_room_steps & in_host = room->get_steps(LLAMA_KV_FORM_HOST);
    CHECK(in_room.n_steps == 10 && in_host.n_steps == 2, "counted %u room and %u host steps", in_room.n_steps,
          in_host.n_steps);
    for (const llama_kv_room_steps & s : { in_room, in_host }) {
        CHECK(s.max_splits == 1, "max splits %d", s.max_splits);
        CHECK(s.max_input == 0 && s.max_kv == 0 && s.max_other == 0, "copies input %zu kv %zu other %zu", s.max_input,
              s.max_kv, s.max_other);
        CHECK(s.n_replays == s.n_steps && s.max_replays == 1, "%llu replays in %u steps, max %llu",
              (unsigned long long) s.n_replays, s.n_steps, (unsigned long long) s.max_replays);
    }

    fprintf(stderr, "test-memory-hybrid-idx-reserve: decode in the room checked\n");
}

int main() {
    run_room_decode();
    run(true, 1);
    run(false, 3);
    run(true, 3);
    return n_failed == 0 ? 0 : 1;
}

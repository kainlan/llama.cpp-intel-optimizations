// Host only: a tiny qwen4exp model on the CPU, no device, no model file.
//
// The k-pool sizes of the graph reserve are read through get_n_kpool() before any batch is applied, so a reserve
// context over fewer streams than the cache owns must carry them as well as the full context. With a split
// (non kv_unified) cache and several sequences the per-stream reserve is the one the measure and the scheduler
// reserve take.

#include "../src/llama-context.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "test-tiny-model.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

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

int main() {
    run(true, 1);
    run(false, 3);
    run(true, 3);
    return n_failed == 0 ? 0 : 1;
}

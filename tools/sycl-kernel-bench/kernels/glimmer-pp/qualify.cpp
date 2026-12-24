// Manual B70 qualification windows (ur0k). Read README.md "Qualification windows" first: lead's GPU protocol only.
//
// One model load, one context as llama-bench builds the pp512 test of `-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on`
// (n_ctx 512, n_batch = n_ubatch = 512, F16 K/V, flash attention on, 4 threads on an attached threadpool). Each
// window clears the memory, runs PP512 (one ubatch, last-row logits) and times it, clears the memory again and runs
// TG128 from position 0 (the llama-bench tg128 test: one token per step, each step synchronized), timing the 128
// steps. The same fixed pseudo-random tokens feed every window, so every window must produce the same logits: a
// different hash is a wrong result and exits 3. A missed speed threshold is reported and exits 0.
//
// Deviation from llama-bench, on purpose: TG128 runs in the pp512 context (n_ctx 512) instead of a second context
// of n_ctx 128, so one context serves every window. The attention reads only the used cells either way.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <link.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Thresholds, unrounded. PP: the 173.153296875 ms whole-prompt target of the 512-token prompt (Glimmer plan §12,
// scripts/glimmer-roofline.py prompt_budget, self-test `b70['target_ms']`). TG: 80% of the B70 memory roof, 608 GB/s
// over 14,916,685,472 useful bytes per token (§12 table "TG128 80%, Q4" 32.61; glimmer-roofline.py self-test
// `roofline(tg, 608, 183.5008)['target_80_tps']` = 32.60778012; §68 checks the decode logs against it).
static constexpr double pp_target_ms  = 173.153296875;
static constexpr double pp_target_tps = 512.0 / (pp_target_ms / 1e3);
static constexpr double tg_target_tps = 0.8 * 608e9 / 14916685472.0;

static constexpr int n_prompt  = 512;
static constexpr int n_gen     = 128;
static constexpr int n_threads = 4;
static constexpr int settled_0 = 3;  // windows 1 and 2 are "first", 3 and later "settled" (§72)

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

// 64-bit hash over the float bits of one logits row (word-wise, so the step it follows stays short).
static uint64_t hash_row(uint64_t h, const float * row, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, row + i, 4);
        h ^= bits;
        h *= 0x100000001b3ull;
        h ^= h >> 29;
    }
    return h;
}

struct window_result {
    double   pp_ms   = 0;
    double   tg_ms   = 0;
    uint64_t pp_hash = 0;
    uint64_t tg_hash = 0;

    double pp_tps() const { return n_prompt / (pp_ms / 1e3); }

    double tg_tps() const { return n_gen / (tg_ms / 1e3); }
};

static double elapsed_ms(std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}

static int qualify(int windows) {
    constexpr char model_path[] = "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    auto *         device       = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(device && std::strstr(ggml_backend_dev_description(device), "B70"), "expected B70");
    std::fprintf(stderr, "device=%s %s\n", ggml_backend_dev_name(device), ggml_backend_dev_description(device));
    dl_iterate_phdr(
        [](dl_phdr_info * so, size_t, void *) {
            if (std::strstr(so->dlpi_name, "libllama") || std::strstr(so->dlpi_name, "libggml") ||
                std::strstr(so->dlpi_name, "libexperiment")) {
                std::fprintf(stderr, "loaded=%s\n", so->dlpi_name);
            }
            return 0;
        },
        nullptr);

    // llama-bench cmd_params_instance::to_llama_mparams / to_llama_cparams for this one instance pair; the load is
    // told the larger context of the pair (bench_shared_load_n_ctx: 512).
    auto mp            = llama_model_default_params();
    mp.n_ctx_hint      = n_prompt;
    mp.n_ubatch_hint   = 512;
    mp.n_gpu_layers    = -1;
    mp.split_mode      = LLAMA_SPLIT_MODE_LAYER;
    mp.load_mode       = LLAMA_LOAD_MODE_AUTO;
    mp.lazy_mode       = LLAMA_LAZY_MODE_AUTO;
    mp.main_gpu        = 0;
    mp.no_host         = false;
    auto cp            = llama_context_default_params();
    cp.n_ctx           = n_prompt;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_ubatch_auto   = false;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.offload_kqv     = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.embeddings      = false;
    cp.op_offload      = true;
    cp.swa_full        = false;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, mp),
                                                                    llama_model_free);
    require(model != nullptr, "model load failed");
    char arch[64] = {};
    require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
                std::string(arch) == "muse-glimmer",
            "expected muse-glimmer");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int    nv    = llama_vocab_n_tokens(vocab);
    require(nv == 202048, "invalid vocabulary");

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    require(ctx != nullptr, "context creation failed");
    require(llama_n_ctx(ctx.get()) == (uint32_t) n_prompt && llama_n_ubatch(ctx.get()) == 512,
            "unexpected context: n_ctx " + std::to_string(llama_n_ctx(ctx.get())) + " n_ubatch " +
                std::to_string(llama_n_ubatch(ctx.get())));

    // The CPU threadpool llama-bench attaches (ggml_threadpool_params_default, poll 50, no mask).
    auto * cpu_reg = ggml_backend_reg_by_name("CPU");
    require(cpu_reg != nullptr, "no CPU backend");
    using pool_new_t     = ggml_threadpool_t (*)(ggml_threadpool_params *);
    using pool_free_t    = void (*)(ggml_threadpool_t);
    const auto pool_new  = (pool_new_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
    const auto pool_free = (pool_free_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
    require(pool_new && pool_free, "no CPU threadpool functions");
    ggml_threadpool_params                        tpp = ggml_threadpool_params_default(n_threads);
    std::unique_ptr<ggml_threadpool, pool_free_t> pool(pool_new(&tpp), pool_free);
    require(pool != nullptr, "threadpool creation failed");
    llama_attach_threadpool(ctx.get(), pool.get(), nullptr);
    llama_set_n_threads(ctx.get(), n_threads, n_threads);

    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),
                                                                            llama_batch_ext_free);
    require(batch != nullptr, "batch creation failed");

    // Fixed tokens, the llama-bench pattern: BOS first when the vocabulary adds one, the rest pseudo-random.
    std::mt19937             rng(42);
    std::vector<llama_token> prompt(n_prompt), gen(n_gen);
    for (auto & t : prompt) {
        t = llama_token(rng() % nv);
    }
    for (auto & t : gen) {
        t = llama_token(rng() % nv);
    }
    if (llama_vocab_get_add_bos(vocab)) {
        prompt[0] = gen[0] = llama_vocab_bos(vocab);
    }

    auto * memory = llama_get_memory(ctx.get());
    // Decode `n` tokens from `tokens` at positions start.., logits on the last row only.
    auto   decode = [&](const llama_token * tokens, int n, int start) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            const llama_pos pos = start + i;
            const int       idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(idx == i && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                          llama_batch_ext_set_output_logits(batch.get(), idx, i == n - 1),
                      "cannot populate batch");
        }
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        require(rc == 0, "decode at " + std::to_string(start) + " returned " + std::to_string(rc));
        llama_synchronize(ctx.get());
    };
    auto logits = [&]() {
        const float * row = llama_get_logits_ith(ctx.get(), -1);
        require(row != nullptr, "missing logits");
        return row;
    };

    std::vector<window_result> results;
    for (int w = 0; w < windows; ++w) {
        window_result r;
        llama_memory_clear(memory, false);
        auto begin = std::chrono::steady_clock::now();
        decode(prompt.data(), n_prompt, 0);
        r.pp_ms   = elapsed_ms(begin);
        r.pp_hash = hash_row(0xcbf29ce484222325ull, logits(), nv);

        llama_memory_clear(memory, false);
        r.tg_hash = 0xcbf29ce484222325ull;
        for (int i = 0; i < n_gen; ++i) {
            begin = std::chrono::steady_clock::now();
            decode(&gen[i], 1, i);
            r.tg_ms += elapsed_ms(begin);  // the hash below stays outside the timed steps
            r.tg_hash = hash_row(r.tg_hash, logits(), nv);
        }
        std::printf("window %2d %-7s pp_ms=%.3f pp_tps=%.2f tg_ms=%.3f tg_tps=%.4f pp_hash=%016" PRIx64
                    " tg_hash=%016" PRIx64 "\n",
                    w + 1, w + 1 < settled_0 ? "first" : "settled", r.pp_ms, r.pp_tps(), r.tg_ms, r.tg_tps(), r.pp_hash,
                    r.tg_hash);
        std::fflush(stdout);
        results.push_back(r);
    }

    int wrong = 0;
    for (const auto & r : results) {
        wrong += r.pp_hash != results[0].pp_hash || r.tg_hash != results[0].tg_hash;
    }

    // Minimum over a range of windows, with the window that set it.
    const auto lowest = [&](int from, double (window_result::*rate)() const, int & at) {
        double low = 0;
        at         = 0;
        for (int w = from; w < (int) results.size(); ++w) {
            const double v = (results[w].*rate)();
            if (!at || v < low) {
                low = v;
                at  = w + 1;
            }
        }
        return low;
    };
    int          pp_at = 0, tg_at = 0, pp_all_at = 0, tg_all_at = 0;
    const double pp_min     = lowest(settled_0 - 1, &window_result::pp_tps, pp_at);
    const double tg_min     = lowest(settled_0 - 1, &window_result::tg_tps, tg_at);
    const double pp_all_min = lowest(0, &window_result::pp_tps, pp_all_at);
    const double tg_all_min = lowest(0, &window_result::tg_tps, tg_all_at);
    for (int w = 0; w + 1 < settled_0; ++w) {
        std::printf("first   window %d: pp_tps=%.2f tg_tps=%.4f\n", w + 1, results[w].pp_tps(), results[w].tg_tps());
    }
    std::printf("settled windows %d-%d minimum: pp_tps=%.2f (window %d, %.3f ms) tg_tps=%.4f (window %d)\n", settled_0,
                windows, pp_min, pp_at, results[pp_at - 1].pp_ms, tg_min, tg_at);
    std::printf("all windows 1-%d minimum: pp_tps=%.2f (window %d) tg_tps=%.4f (window %d)\n", windows, pp_all_min,
                pp_all_at, tg_all_min, tg_all_at);
    std::printf("thresholds: pp_tps=%.6f (512 / %.9f ms) tg_tps=%.8f\n", pp_target_tps, pp_target_ms, tg_target_tps);
    if (wrong) {
        std::printf("WRONG: %d of %d windows hash differently from window 1\n", wrong, windows);
        return 3;
    }
    std::printf("hashes: all %d windows equal, pp_hash=%016" PRIx64 " tg_hash=%016" PRIx64 "\n", windows,
                results[0].pp_hash, results[0].tg_hash);
    const bool pp_ok = pp_min >= pp_target_tps, tg_ok = tg_min >= tg_target_tps;
    if (!pp_ok) {
        std::printf("MISSED PP threshold %.6f t/s: settled minimum %.2f t/s, %.3f ms over %.9f ms\n", pp_target_tps,
                    pp_min, results[pp_at - 1].pp_ms - pp_target_ms, pp_target_ms);
    }
    if (!tg_ok) {
        std::printf("MISSED TG threshold %.8f t/s: settled minimum %.4f t/s\n", tg_target_tps, tg_min);
    }
    std::printf("%s\n", pp_ok && tg_ok ? "QUALIFIED: both thresholds met by every settled window" :
                                         "NOT QUALIFIED (speed); results are exact");
    return 0;
}

int main(int argc, char ** argv) {
    const bool counted = argc == 4 && !std::strcmp(argv[2], "--windows");
    const int  windows = counted ? std::atoi(argv[3]) : 10;
    if ((argc != 2 && !counted) || std::strcmp(argv[1], "--guarded-b70") || windows < 8 || windows > 64 ||
        !std::getenv("ONEAPI_DEVICE_SELECTOR") || std::strcmp(std::getenv("ONEAPI_DEVICE_SELECTOR"), "level_zero:0")) {
        std::fprintf(stderr, "usage: ONEAPI_DEVICE_SELECTOR=level_zero:0 qualify --guarded-b70 [--windows N>=8]\n");
        return 2;
    }
    llama_backend_init();
    int rc = 2;
    try {
        rc = qualify(windows);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    llama_backend_free();
    return rc;
}

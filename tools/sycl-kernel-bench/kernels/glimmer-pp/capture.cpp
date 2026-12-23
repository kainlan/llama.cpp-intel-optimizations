// Manual B70 differential only. Read the guard and fixture requirements in README.md first.
#include "ggml-backend.h"
#include "llama.h"

#include <link.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(llama_token) == 4 && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

#ifdef GLIMMER_CAPTURE_EVENTS
extern "C" void glimmer_start_events();
extern "C" void glimmer_finish_events(const char * batch, long long wall_ns);
#endif

static int capture(const char * prompt_path, const char * output_path) {
    // One stream: 512 PP, 16 short singletons, 512+512+494 PP, 20 window singletons.
    // Last token is a held-out next-token label; no prediction is fed back.
    constexpr int     count        = 2067;
    constexpr int     rows         = 40;
    constexpr char    model_path[] = "/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    std::ifstream     in(prompt_path, std::ios::binary);
    const std::string prompt(std::istreambuf_iterator<char>(in), {});
    require(!in.bad() && prompt.size() == 14955, "expected pinned prompt.txt");
    require(!std::ifstream(output_path).good(), "refusing to overwrite a capture");

    auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(device && std::strstr(ggml_backend_dev_description(device), "B70"), "expected B70");
    std::cerr << "device=" << ggml_backend_dev_name(device) << " " << ggml_backend_dev_description(device) << '\n';
    dl_iterate_phdr(
        [](dl_phdr_info * so, size_t, void *) {
            if (std::strstr(so->dlpi_name, "libllama") || std::strstr(so->dlpi_name, "libggml") ||
                std::strstr(so->dlpi_name, "libexperiment")) {
                std::cerr << "loaded=" << so->dlpi_name << '\n';
            }
            return 0;
        },
        nullptr);

    auto cp            = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full        = false;
    auto mp            = llama_model_default_params();
    mp.n_ctx_hint      = cp.n_ctx;
    mp.n_ubatch_hint   = cp.n_ubatch;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, mp),
                                                                    llama_model_free);
    require(model != nullptr, "model load failed");
    char arch[64] = {};
    require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
                std::string(arch) == "muse-glimmer",
            "expected muse-glimmer");
    const auto window = llama_model_n_swa(model.get());
    const auto local  = llama_model_n_layer_swa(model.get());
    require(window == 2048 && local == 39 && llama_model_n_layer(model.get()) == 52, "unexpected SWA geometry");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int    nv    = llama_vocab_n_tokens(vocab);
    require(nv == 202048, "invalid vocabulary");
    std::vector<llama_token> ids(prompt.size() + 8);
    const int nt = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), true, false);
    require(nt >= count, "tokenization failed or too short: " + std::to_string(nt));
    ids.resize(count);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    require(ctx != nullptr, "context creation failed");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),
                                                                            llama_batch_ext_free);
    require(batch != nullptr, "batch creation failed");

    // GLMWIN01: <8s9IQ, int32[count] IDs, then rows of (uint32 position, float32[nv]).
    const std::array<uint32_t, 9> header = { uint32_t(nv),
                                             count,
                                             rows,
                                             llama_n_ctx(ctx.get()),
                                             llama_n_batch(ctx.get()),
                                             llama_n_ubatch(ctx.get()),
                                             uint32_t(window),
                                             uint32_t(local),
                                             uint32_t(llama_model_ftype(model.get())) };
    const uint64_t                bytes  = llama_model_size(model.get());
    std::ofstream                 out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(output_path, std::ios::binary);
    out.write("GLMWIN01", 8);
    out.write(reinterpret_cast<const char *>(header.data()), 4 * header.size());
    out.write(reinterpret_cast<const char *>(&bytes), 8);
    out.write(reinterpret_cast<const char *>(ids.data()), 4 * ids.size());
    bool               finite   = true;
    int                start    = 0;
    int                captured = 0;
    // The empty-prefix row, to compare warm repeats after a context reset.
    std::vector<float> cold;
    auto               step = [&](int n, const char * warm = nullptr) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            const llama_pos pos = start + i;
            const int       idx = llama_batch_ext_add_token(batch.get(), 0, ids.at(pos));
            require(idx == i && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                                      llama_batch_ext_set_output_logits(batch.get(), idx, i == n - 1),
                                  "cannot populate batch");
        }
#ifdef GLIMMER_CAPTURE_EVENTS
        if (n == 512) {
            glimmer_start_events();
        }
        const auto begin = std::chrono::steady_clock::now();
#endif
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        require(rc == 0, "decode at " + std::to_string(start) + " returned " + std::to_string(rc));
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits, "missing logits");
#ifdef GLIMMER_CAPTURE_EVENTS
        if (n == 512) {
            const auto        wall       = std::chrono::steady_clock::now() - begin;
            const std::string batch_name = warm ? warm : std::to_string(start);
            glimmer_finish_events(batch_name.c_str(),
                                  std::chrono::duration_cast<std::chrono::nanoseconds>(wall).count());
        }
#endif
        start += n;
        const uint32_t pos = start - 1;
        for (int j = 0; j < nv; ++j) {
            if (!std::isfinite(logits[j])) {
                std::cerr << "nonfinite pos=" << pos << " id=" << j << '\n';
                finite = false;
                break;
            }
        }
        if (warm) {
            require(finite && !std::memcmp(logits, cold.data(), sizeof(float) * nv),
                    std::string(warm) + " logits differ from the first row");
            return;
        }
        if (captured == 0) {
            cold.assign(logits, logits + nv);
        }
        out.write(reinterpret_cast<const char *>(&pos), 4);
        out.write(reinterpret_cast<const char *>(logits), 4 * nv);
        ++captured;
    };
    step(512);
    for (int i = 0; i < 16; ++i) {
        step(1);
    }
    step(512);
    step(512);
    step(494);
    for (int i = 0; i < 20; ++i) {
        step(1);
    }
    require(start == count - 1 && captured == rows, "incomplete capture");
    out.close();
    std::cerr << "captured=" << captured << " n_vocab=" << nv << " n_swa=" << window << " n_layer_swa=" << local
              << " input_tokens=" << start << " finite=" << finite << '\n';
#ifdef GLIMMER_CAPTURE_EVENTS
    // Same process and weights, empty prefix again. Not part of the 40-row file.
    for (const char * warm : { "warm1", "warm2", "warm3" }) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_synchronize(ctx.get());
        start = 0;
        step(512, warm);
    }
    std::cerr << "warm=3 rows identical to the first\n";
#endif
    return finite ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc != 4 || std::strcmp(argv[1], "--guarded-b70") || !std::getenv("ONEAPI_DEVICE_SELECTOR") ||
        std::strcmp(std::getenv("ONEAPI_DEVICE_SELECTOR"), "level_zero:0")) {
        std::cerr << "usage: capture --guarded-b70 prompt.txt output.bin\n";
        return 2;
    }
    llama_backend_init();
    int rc = 2;
    try {
        rc = capture(argv[2], argv[3]);
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
    }
    llama_backend_free();
    return rc;
}

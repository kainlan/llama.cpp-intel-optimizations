#pragma once

// Included only by the manual Linux carrier, never by test-fixed-prefix or libllama.
#include "../ggml/src/ggml-sycl/tests/q4r-dot4-witness.hpp"
#include "../ggml/src/ggml-sycl/tests/q4r-split-policy.hpp"
#include "../src/llama-model.h"
#include "arg.h"
#include "common.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "q4r-history.hpp"

#include <link.h>

#include <cstdlib>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>

namespace q4r {
using json   = nlohmann::json;
namespace fs = std::filesystem;

inline void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static std::optional<history> oracle;

static void check_modules() {
    const auto forbidden = [](dl_phdr_info * info, size_t, void *) -> int {
        std::string_view name(info->dlpi_name);
        name.remove_prefix(name.rfind('/') + 1);
        return name.find("libllama") == 0 || name.find("libggml.so") == 0 || name.find("libggml-sycl") == 0;
    };
    require(dl_iterate_phdr(forbidden, nullptr) == 0, "Q4R: ordinary backend or llama loaded");
}

static void check_registry() {
    check_modules();
    const auto sycl = ggml_backend_reg_by_name("SYCL");
    require(ggml_backend_reg_count() == 2 && ggml_backend_reg_by_name("CPU") == ggml_backend_cpu_reg() && sycl &&
                ggml_backend_reg_dev_count(sycl) == 1,
            "Q4R: unexpected static registry or device count");
}

static void configure(char ** argv, const json & ref) {
    const bool replay = !ref.is_null();
    require(capture.configure(argv[3], replay), "Q4R: role does not match reference");
    for (const char * key : { "GGML_BACKEND_PATH", "LD_PRELOAD", "LD_AUDIT", "GGML_SYCL_F16_SRC1_PLANE" }) {
        require(!std::getenv(key), "Q4R: forbidden environment override");
    }
    const auto setting = [](const char * key, const char * expected) {
        const char * value = std::getenv(key);
        if (!value || std::strcmp(value, expected)) {
            throw std::runtime_error(std::string("Q4R: missing or wrong setting: ") + key);
        }
    };
    for (const char * key : { "GGML_SYCL_Q4R_PLACEMENT", "LLAMA_KV_ROWS_DISABLE", "LLAMA_QWEN4_PLE_IM2COL",
                              "GGML_SYCL_DISABLE_GRAPH", "LLAMA_GRAPH_REUSE_DISABLE", "LLAMA_QWEN4_PLE_OVERLAP",
                              "GGML_SYCL_MOE_PP_Q8_0_HYBRID", "GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED",
                              "GGML_SYCL_CPU_Q8_ROW_GROUPS", "GGML_CPU_FA_F16_ROWS", "ZES_ENABLE_SYSMAN" }) {
        setting(key, "1");
    }
    setting("GGML_SYCL_F16_DOT4", "tiled");
    setting("ONEAPI_DEVICE_SELECTOR", "level_zero:0");
    setting("LLAMA_GRAPH_RESULT_DEBUG", "0");
    setting("GGML_SYCL_OP_TIMEOUT_MS", "180000");
    check_modules();
    oracle.emplace(argv[4], argv[5], argv[6]);
    if (replay) {
        const fs::path dir   = argv[2];
        const auto     proof = json::parse(std::ifstream(dir / "dot4.json"));
        require(proof.at("role") == "serial-reference" && proof.at("capture") == fs::canonical(dir).string() &&
                    proof.at("calls").size() == 131 && ref.at("version") == 1 && ref.at("replay") == false &&
                    ref.at("settings") == oracle->doc.at("settings") && ref.at("eog") == false &&
                    ref.at("targets") == oracle->doc.at("targets") && ref.at("greedy") == ref.at("targets"),
                "Q4R: not a matching serial reference");
    }
}

static void parse(common_params & params, char ** argv) {
    // No second role, changed capacity or model override can be appended to this command line.
    const std::string        model = oracle->doc.at("settings").at("model");
    std::vector<std::string> args  = { argv[0],
                                       "-m",
                                       model,
                                       "-f",
                                       argv[6],
                                       "-n",
                                       "128",
                                       "--seed",
                                       "42",
                                       "--temp",
                                       "0",
                                       "-no-cnv",
                                       "--no-display-prompt",
                                       "-t",
                                       "4",
                                       "-tb",
                                       "16",
                                       "--verbosity",
                                       "5" };
    std::vector<char *>      ptrs;
    for (auto & arg : args) {
        ptrs.push_back(arg.data());
    }
    ptrs.push_back(nullptr);
    require(common_params_parse(int(args.size()), ptrs.data(), params, LLAMA_EXAMPLE_COMPLETION) &&
                params.model.path == model && params.n_ctx == 0 && params.n_batch == 2048 && params.n_ubatch == 512 &&
                params.n_gpu_layers == -1 && params.warmup && params.n_predict == 128 && params.sampling.seed == 42,
            "Q4R: wrong model or capture parameters");
    check_registry();
}

static void bind_model(const llama_model & model, const json & settings) {
    // The capture has 40 routed blocks, but storage also includes the unused NextN block.
    require(settings == oracle->doc.at("settings") && model.arch == LLM_ARCH_QWEN4EXP &&
                model.hparams.n_layer_all == 41 && model.hparams.n_layer_nextn == 1 && model.layers.size() == 41 &&
                model.hparams.is_ple_impl.count() == 1 && model.hparams.is_ple_impl.test(1),
            "Q4R: unexpected model, prompt, geometry or settings");
    const auto & token = model.get_sycl_model_token();
    const auto * w     = model.layers[1].ple_conv1d;
    require(w && w == model.get_tensor(ple_name) && w->type == GGML_TYPE_F16 && ggml_is_contiguous(w) &&
                w->ne[0] == 4 && w->ne[1] == 1 && w->ne[2] == 8192 && w->ne[3] == 1 &&
                capture.bind({ token.model_id, token.load_txn_id, token.slot, token.slot_generation }, w),
            "Q4R: unexpected PLE tensor or owner");
}

static void publish(const fs::path & out, const char * role) {
    check_registry();
    require(capture.complete() && clean_teardown(), "Q4R: incomplete witness or teardown failure");
    const auto & engine = capture.engine();
    json         calls  = json::array();
    for (const auto & r : capture.rows()) {
        calls.push_back({
            { "graph",   r.graph  },
            { "drain",   r.drain  },
            { "tokens",  r.tokens },
            { "width",   r.width  },
            { "events",  r.count  },
            { "request", r.bytes  }
        });
    }
    const json proof = {
        { "capture",    fs::canonical(out).string()               },
        { "role",       role                                      },
        { "weight",     ple_name                                  },
        { "model",      engine.model.model                        },
        { "load",       engine.model.txn                          },
        { "slot",       engine.model.slot                         },
        { "generation", engine.model.generation                   },
        { "context",    engine.context                            },
        { "device",     engine.device                             },
        { "queue",      reinterpret_cast<uintptr_t>(engine.queue) },
        { "plan",       budget                                    },
        { "calls",      calls                                     }
    };
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(out / "dot4.json");
    file << proof << '\n';
    file.close();
}
}  // namespace q4r

// Manual, single-load diagnostic. No model-loading CTest. See docs/backend/fixed-prefix.md.
#include "arg.h"
#include "common.h"
#include "fixed-prefix-routes.hpp"
#include "ggml-backend.h"
#include "llama.h"
#if defined(GGML_SYCL_Q4R_PRIVATE)
#    include "q4r-capture.hpp"
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using json   = nlohmann::json;
namespace fs = std::filesystem;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static int metadata_count(const llama_model * model, const char * key) {
    char      value[32];
    const int n = llama_model_meta_val_str(model, key, value, sizeof(value));
    require(n > 0 && size_t(n) < sizeof(value), "missing qwen4exp metadata");
    int        count;
    const auto result = std::from_chars(value, value + n, count);
    require(result.ec == std::errc{} && result.ptr == value + n, "invalid qwen4exp metadata");
    return count;
}

// A callback splits and synchronizes the graph. Keep this off the ordinary logits path.
// The optional prefill file records each uncropped layer's first micro-batch before the tail replaces it.
struct layer_trace {
    struct layer {
        std::vector<float>   residual;
        std::vector<int32_t> ids;
        int64_t              pending_rows = 0;
    };

    std::vector<layer>           layers;
    std::optional<prompt_routes> routes;
    decode_routes                step{ 0 };
    std::vector<int32_t>         staging;
    std::ofstream                prefill_file;
    std::vector<float>           prefill_buffer;
    size_t                       prefill_rows = 0;
    size_t                       next_layer   = 0;
    int                          n_embd       = 0;
    int                          channels     = 0;
    int                          width        = 0;
    int                          experts      = 0;
    int                          used         = 0;
    bool                         invalid      = false;

    void init(const llama_model * model) {
        // Qwen4Exp names l_last before the final mixer, with all hyper-connection channels.
        n_embd   = llama_model_n_embd(model);
        channels = metadata_count(model, "qwen4exp.hyper_connection.count");
        width    = llama_model_n_embd_nextn(model);
        require(n_embd > 0 && channels > 1 && int64_t(n_embd) * channels == width &&
                    size_t(width) <= SIZE_MAX / sizeof(float),
                "invalid qwen4exp residual width");
        experts = metadata_count(model, "qwen4exp.expert_count");
        used    = metadata_count(model, "qwen4exp.expert_used_count");
        require(used > 0 && used <= experts, "invalid trace shape");
        layers.resize(llama_model_n_layer(model));
        require(!layers.empty(), "missing model layers");
        for (auto & l : layers) {
            l.residual.reserve(width);
            l.ids.reserve(used);
        }
    }

    static bool observe(ggml_tensor * t, bool ask, void * user) {
        auto & trace = *static_cast<layer_trace *>(user);
        // PP micro-batches with no requested output have empty last-layer tensors.
        if (trace.layers.empty() || (trace.routes && ggml_is_empty(t))) {
            return false;
        }
        const int  topk  = trace_layer_index(t->name, "ffn_moe_topk-");
        const bool route = topk >= 0;
        const int  index = route ? topk : trace_layer_index(t->name, "l_last-");
        if (index < 0) {
            return false;
        }
        if (ask) {
            return true;
        }
        if (size_t(index) >= trace.layers.size() || !ggml_backend_tensor_has_storage(t)) {
            trace.invalid = true;
            return true;
        }
        if (trace.routes && route && index == 0) {
            // Never fill a missing callback from an earlier prompt micro-batch.
            for (auto & l : trace.layers) {
                if (l.pending_rows) {
                    trace.invalid = true;
                    return true;
                }
                l.residual.clear();
                l.ids.clear();
            }
        }
        auto & dst = trace.layers[index];
        if (route) {
            // Top-k is a strided view of the full argsort. Only the IDs within a row are packed.
            if (t->type != GGML_TYPE_I32 || t->ne[0] != trace.used || t->ne[1] < 1 || t->ne[2] != 1 || t->ne[3] != 1 ||
                t->nb[0] != sizeof(int32_t) || dst.pending_rows) {
                trace.invalid = true;
                return true;
            }
            if (!trace.routes && !trace.step.add(index, t->ne[1], dst.ids)) {
                trace.invalid = true;
                return true;
            }
            dst.ids.resize(trace.used);
            if (trace.routes) {
                // Read the strided view once, not one synchronizing transfer per token.
                if (t->nb[1] % sizeof(int32_t) || t->nb[1] > size_t(trace.experts) * sizeof(int32_t) ||
                    size_t(t->ne[1]) > trace.routes->tokens) {
                    trace.invalid = true;
                    return true;
                }
                const size_t stride = t->nb[1] / sizeof(int32_t);
                const size_t last   = (t->ne[1] - 1) * stride;
                trace.staging.resize(last + trace.used);
                ggml_backend_tensor_get(t, trace.staging.data(), 0, trace.staging.size() * sizeof(int32_t));
                if (!trace.routes->add(index, t->ne[1], trace.staging.data(), stride)) {
                    trace.invalid = true;
                }
                std::copy_n(trace.staging.data() + last, trace.used, dst.ids.data());
            } else {
                ggml_backend_tensor_get(t, dst.ids.data(), 0, trace.used * sizeof(int32_t));
            }
            // The final PP layer may be cropped. Match its own top-k, not the first layer's batch.
            dst.pending_rows = t->ne[1];
        } else {
            const size_t bytes = trace.width * sizeof(float);
            // ggml_is_contiguous ignores singleton strides, including the token stride at decode.
            if (t->type != GGML_TYPE_F32 || t->ne[0] != trace.n_embd || t->ne[1] != trace.channels || t->ne[2] < 1 ||
                t->ne[2] != dst.pending_rows || t->ne[3] != 1 || size_t(t->ne[2]) > SIZE_MAX / bytes ||
                !ggml_is_contiguous(t) || t->nb[0] != sizeof(float) || t->nb[2] != bytes ||
                t->nb[3] != bytes * t->ne[2] || ggml_nbytes(t) != t->nb[3]) {
                trace.invalid = true;
                return true;
            }
            dst.pending_rows = 0;
            dst.residual.resize(trace.width);
            if (trace.prefill_rows && trace.next_layer < trace.layers.size() - 1) {
                auto &       buffer = trace.prefill_buffer;
                const size_t size   = buffer.size() * sizeof(float);
                if (size_t(index) != trace.next_layer || size_t(t->ne[2]) != trace.prefill_rows || t->nb[3] != size) {
                    trace.invalid = true;
                    return true;
                }
                ggml_backend_tensor_get(t, buffer.data(), 0, size);
                trace.prefill_file.write(reinterpret_cast<const char *>(buffer.data()), size);
                trace.invalid |= !trace.prefill_file ||
                                 !std::all_of(buffer.begin(), buffer.end(), [](float x) { return std::isfinite(x); });
                std::copy_n(buffer.end() - trace.width, trace.width, dst.residual.data());
                ++trace.next_layer;
            } else {
                ggml_backend_tensor_get(t, dst.residual.data(), t->nb[3] - bytes, bytes);
            }
        }
        return true;
    }

    void write(std::ostream & rows) {
        require(!invalid, "unexpected layer tensor");
        for (auto & l : layers) {
            require(!l.pending_rows && !l.residual.empty() && !l.ids.empty(), "missing layer or route callback");
            require(std::all_of(l.residual.begin(), l.residual.end(), [](float x) { return std::isfinite(x); }),
                    "nonfinite layer output");
            for (auto it = l.ids.begin(); it != l.ids.end(); ++it) {
                require(*it >= 0 && *it < experts && std::find(l.ids.begin(), it, *it) == it, "invalid expert IDs");
            }
            rows.write(reinterpret_cast<const char *>(l.residual.data()), width * sizeof(float));
            rows.write(reinterpret_cast<const char *>(l.ids.data()), used * sizeof(int32_t));
            l.residual.clear();
            l.ids.clear();
        }
    }
};

static llama_tokens replay_ids(const json & ref, const json & settings, const llama_vocab * vocab) {
    require(ref.at("version") == 1 && ref.at("replay") == false && ref.at("settings") == settings,
            "reference version, mode, prompt or settings mismatch");
    const auto & ids = ref.at("targets");
    require(ids.is_array() && !ids.empty() && ids.size() <= settings.at("cap").get<size_t>() && ids == ref.at("greedy"),
            "invalid reference history");
    llama_tokens result;
    for (const auto & id : ids) {
        require(id.is_number_unsigned() && id.get<uint64_t>() < uint64_t(llama_vocab_n_tokens(vocab)),
                "invalid reference token ID");
        result.push_back(id.get<llama_token>());
        const bool last = result.size() == ids.size();
        require(llama_vocab_is_eog(vocab, result.back()) == (last && ref.at("eog").get<bool>()),
                "invalid reference EOG");
    }
    require(ref.at("eog").get<bool>() || result.size() == settings.at("cap").get<size_t>(), "short reference");
    return result;
}

static void capture(common_params & params, const fs::path & out, const json & ref, const std::string & mode) {
    const bool  trace_layers = mode != "plain";
    layer_trace trace;
    if (trace_layers) {
        params.cb_eval           = layer_trace::observe;
        params.cb_eval_user_data = &trace;
    }
    using clock                      = std::chrono::steady_clock;
    const auto start                 = clock::now();
    params.sampling.backend_sampling = false;
    auto   init                      = common_init_from_params(params);
    auto * ctx                       = init->context();
    auto * model                     = init->model();
    require(ctx && model, "failed to initialize model/context");
    if (trace_layers) {
        trace.init(model);  // ignore warmup
    }
    const auto *       vocab      = llama_model_get_vocab(model);
    const int          n_vocab    = llama_vocab_n_tokens(vocab);
    const llama_tokens prompt     = common_tokenize(ctx, params.prompt, true, true);
    const int          batch_size = llama_n_batch(ctx);
    require(n_vocab >= 2 && batch_size > 0 && !prompt.empty() &&
                prompt.size() + params.n_predict - 1 <= llama_n_ctx_seq(ctx),
            "empty prompt, invalid shape or insufficient context");
    if (trace_layers) {
        trace.routes.emplace(prompt.size(), trace.layers.size(), trace.used, trace.experts, batch_size);
    }
    llama_tokens eog_ids;
    for (llama_token id = 0; id < n_vocab; ++id) {
        if (llama_vocab_is_eog(vocab, id)) {
            eog_ids.push_back(id);
        }
    }
    json settings = {
        { "model",         params.model.path          },
        { "vocab",         n_vocab                    },
        { "prompt",        prompt                     },
        { "cap",           params.n_predict           },
        { "eog_ids",       eog_ids                    },
        { "ctx",           llama_n_ctx_seq(ctx)       },
        { "batch",         batch_size                 },
        { "ubatch",        llama_n_ubatch(ctx)        },
        { "threads",       llama_n_threads(ctx)       },
        { "threads_batch", llama_n_threads_batch(ctx) },
        { "warmup",        params.warmup              },
        { "layers",        trace.layers.size()        },
        { "width",         trace.width                },
        { "experts",       trace.experts              },
        { "used",          trace.used                 },
    };
    if (mode == "prefill") {
        trace.prefill_rows = std::min<size_t>(prompt.size(), llama_n_ubatch(ctx));
        require(trace.layers.size() >= 2 && trace.prefill_rows &&
                    trace.prefill_rows <= trace.prefill_buffer.max_size() / trace.width,
                "invalid prefill shape");
        trace.prefill_buffer.resize(trace.prefill_rows * trace.width);
        trace.prefill_file.open(out / "prefill.bin", std::ios::binary);
        require(trace.prefill_file.is_open(), "cannot open prefill file");
        settings["prefill_rows"] = trace.prefill_rows;
    }
    const bool    replay  = !ref.is_null();
    llama_tokens  targets = replay ? replay_ids(ref, settings, vocab) : llama_tokens{};
    const size_t  steps   = replay ? targets.size() : size_t(params.n_predict);
    llama_tokens  greedy;
    std::ofstream rows;
    rows.exceptions(std::ios::badbit | std::ios::failbit);
    rows.open(out / "rows.bin", std::ios::binary);
    auto decode = [&](const llama_token * tokens, int count) {
        auto batch = common_batch_get_one(ctx, tokens, count);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
    };
    std::vector<int64_t> elapsed_us;
    elapsed_us.reserve(steps);
#if defined(GGML_SYCL_Q4R_PRIVATE)
    q4r::bind_model(*model, settings);
    // Armed after the warmup: from here each split gets the arithmetic the plain run gave it (q4r-split-policy.hpp).
    require(q4r::splits.arm(q4r::plain_split_profile()), "Q4R: split policy already armed");
    require(steps == 128 && q4r::capture.begin(0, int(prompt.size())) && q4r::splits.begin_step(0, int(prompt.size())),
            "Q4R: invalid prefill phase");
    // Report before the logit oracle, so a policy failure is not read as drift.
    const auto end_split_step = [](size_t i) {
        if (!q4r::splits.end_step(int(i))) {
            throw std::runtime_error("Q4R: split policy: " + q4r::splits.reason());
        }
        std::fprintf(stderr, "%s\n", q4r::splits.step_line(int(i)).c_str());
    };
#endif
    const auto prefill = clock::now();
    for (size_t pos = 0; pos < prompt.size(); pos += batch_size) {
        const size_t count = std::min<size_t>(batch_size, prompt.size() - pos);
        decode(prompt.data() + pos, count);
        if (trace.routes) {
            require(!trace.invalid && trace.routes->complete_through(pos + count), "missing logical batch routes");
        }
    }
    if (trace.prefill_rows) {
        trace.prefill_file.close();
        require(trace.prefill_file && trace.next_layer == trace.layers.size() - 1, "incomplete prefill history");
    }
    for (size_t i = 0; i < steps; ++i) {
        if (i > 0) {
            if (trace_layers) {
                trace.step = decode_routes(trace.layers.size());
            }
#if defined(GGML_SYCL_Q4R_PRIVATE)
            require(q4r::capture.begin(int(i), 1) && q4r::splits.begin_step(int(i), 1), "Q4R: invalid decode phase");
#endif
            decode(&targets[i - 1], 1);  // never feed the candidate's prediction
            if (trace_layers) {
                require(!trace.invalid && trace.step.complete(), "invalid or incomplete decode routes");
            }
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        elapsed_us.push_back(std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - prefill).count());
        if (trace.routes) {
            require(!trace.invalid && trace.routes->complete(), "incomplete prompt routes");
            std::ofstream routes;
            routes.exceptions(std::ios::badbit | std::ios::failbit);
            routes.open(out / "prompt-routes.bin", std::ios::binary);
            routes.write(reinterpret_cast<const char *>(trace.routes->ids.data()),
                         trace.routes->ids.size() * sizeof(int32_t));
            routes.close();
            trace.routes.reset();
        }
        require(logits && std::all_of(logits, logits + n_vocab, [](float x) { return std::isfinite(x); }),
                "missing or nonfinite logits");
        greedy.push_back(std::max_element(logits, logits + n_vocab) - logits);
#if defined(GGML_SYCL_Q4R_PRIVATE)
        require(q4r::capture.end(), "Q4R: incomplete PLE execution or uncovered drain");
        end_split_step(i);
        q4r::oracle->verify(i, greedy.back(), logits, n_vocab);
#endif
        rows.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
        trace.write(rows);
        if (!replay) {
            targets.push_back(greedy.back());
            if (llama_vocab_is_eog(vocab, targets.back())) {
                break;
            }
        }
    }
    rows.close();
#if defined(GGML_SYCL_Q4R_PRIVATE)
    require(q4r::splits.complete(), "Q4R: split policy incomplete");
#endif
    const json manifest = {
        { "version", 1 },
        { "startup_us", std::chrono::duration_cast<std::chrono::microseconds>(prefill - start).count() },
        // Join only to host submission spans in this process, never device profiling timestamps.
        { "prefill_steady_us",
         std::chrono::duration_cast<std::chrono::microseconds>(prefill.time_since_epoch()).count() },
        { "elapsed_us", elapsed_us },
        { "settings", settings },
        { "replay", replay },
        { "targets", targets },
        { "greedy", greedy },
        { "eog", llama_vocab_is_eog(vocab, targets.back()) }
    };
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(out / "manifest.json");
    file << manifest << '\n';
    file.close();
    std::fprintf(stderr, "fixed-prefix: %zu input tokens, %zu predictions\n", prompt.size(), targets.size());
#if !defined(GGML_SYCL_Q4R_PRIVATE)
    // Teardown check: everything is recorded, so submit one more step and free the context without reading its logits.
    const char * queued = std::getenv("LLAMA_FIXED_PREFIX_QUEUED_STEP");
    if (queued && std::string(queued) == "1") {
        require(prompt.size() + targets.size() <= llama_n_ctx_seq(ctx), "no cell left for the queued step");
        decode(&targets.back(), 1);
        std::fprintf(stderr, "fixed-prefix: one queued step left at teardown\n");
    }
#endif
}

int main(int argc, char ** argv) {
#if defined(GGML_SYCL_Q4R_PRIVATE)
    const std::string mode = "layers";
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s OUT REF_OR_- serial-reference|tiled-replay RA16_JSON WALLREF_BIN PROMPT\n",
                     argv[0]);
        return 2;
    }
#else
    const std::string mode = argc >= 4 ? argv[3] : "";
    if (argc < 5 || (mode != "plain" && mode != "layers" && mode != "prefill")) {
        std::fprintf(stderr,
                     "usage: %s OUT_DIR REF_DIR_OR_- plain|layers|prefill -m MODEL -f PROMPT -n CAP --temp 0 -no-cnv\n",
                     argv[0]);
        return 2;
    }
#endif
    int  status      = 1;
    bool initialized = false;
    try {
        const int one = 1;
        require(sizeof(float) == 4 && *reinterpret_cast<const unsigned char *>(&one) == 1,
                "requires little-endian FP32");
        const fs::path out   = argv[1];
        const fs::path input = argv[2];
        json           ref;
        if (input != "-") {
            ref = json::parse(std::ifstream(input / "manifest.json"));
            require(ref.is_object(), "invalid reference");
        }
#if defined(GGML_SYCL_Q4R_PRIVATE)
        q4r::configure(argv, ref);
#endif
        common_init();
        common_params params;
#if defined(GGML_SYCL_Q4R_PRIVATE)
        q4r::parse(params, argv);
#else
        argv[3] = argv[0];
        require(common_params_parse(argc - 3, argv + 3, params, LLAMA_EXAMPLE_COMPLETION), "invalid parameters");
#endif
        require(params.n_predict > 0 && !params.prompt.empty() && params.sampling.temp == 0 &&
                    params.conversation_mode == COMMON_CONVERSATION_MODE_DISABLED,
                "specify a prompt, positive cap, --temp 0 and -no-cnv");
        require(fs::create_directory(out), "output directory already exists");
        llama_backend_init();
        initialized = true;
        llama_numa_init(params.numa);
        capture(params, out, ref, mode);
#if defined(GGML_SYCL_Q4R_PRIVATE)
        llama_backend_free();
        initialized = false;
        q4r::publish(out, argv[3]);
#endif
        status = 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fixed-prefix: %s\n", e.what());
    }
    if (initialized) {
        llama_backend_free();
    }
    return status;
}

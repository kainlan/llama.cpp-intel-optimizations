#include "arg.h"
#include "common.h"
#include "download.h"
#include "llama.h"
#include "speculative.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#ifndef _WIN32
#    include <sys/wait.h>
#    include <unistd.h>
#endif

#undef NDEBUG
#include <cassert>

static void test(const char * executable) {
    (void) executable;
    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }

        base.moe_cache_fit = true;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(!draft.moe_cache_fit); // the MoE cache is only used by the target context
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    {
        // the speculative examples do not draw by the Gumbel-max rule: the value is refused, not ignored
        common_params coupled_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-sampling", "coupled"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), coupled_params,
                                           LLAMA_EXAMPLE_SPECULATIVE));

        common_params coupled_server_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), coupled_server_params,
                                           LLAMA_EXAMPLE_SERVER));
        assert(coupled_server_params.speculative.draft.coupled);

        common_params probabilistic_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-sampling", "probabilistic"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), probabilistic_params,
                                           LLAMA_EXAMPLE_SPECULATIVE));
    }

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    // Decode and batch placement are independent, regardless of argument order.
    {
        auto parse_threads = [&list_str_to_char](std::vector<std::string> args) {
            common_params thread_params;
            args.insert(args.begin(), { "binary_name", "-m", "model_file.gguf" });
            assert(
                common_params_parse(args.size(), list_str_to_char(args).data(), thread_params, LLAMA_EXAMPLE_COMMON));
            return thread_params;
        };
        auto check_cpu = [](const common_cpu_params & cpu, int threads, int first_cpu, bool strict) {
            assert(cpu.n_threads == threads);
            assert(cpu.strict_cpu == strict);
            assert(cpu.mask_valid);
            for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
                assert(cpu.cpumask[i] == (i >= first_cpu && i < first_cpu + threads));
            }
        };

        const auto forward = parse_threads(
            { "-t", "4", "-C", "0xf", "--cpu-strict", "0", "-tb", "16", "-Cb", "0xffff0", "--cpu-strict-batch", "1" });
        check_cpu(forward.cpuparams, 4, 0, false);
        check_cpu(forward.cpuparams_batch, 16, 4, true);

        const auto reverse = parse_threads(
            { "-tb", "16", "-Cb", "0xffff0", "--cpu-strict-batch", "0", "-t", "4", "-C", "0xf", "--cpu-strict", "1" });
        check_cpu(reverse.cpuparams, 4, 0, true);
        check_cpu(reverse.cpuparams_batch, 16, 4, false);

        // With no batch controls the entire decode configuration is inherited.
        const auto inherited = parse_threads({ "-t", "4", "-C", "0xf", "--cpu-strict", "1" });
        check_cpu(inherited.cpuparams, 4, 0, true);
        check_cpu(inherited.cpuparams_batch, 4, 0, true);
    }

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // llama.cpp-nphx Task 4a: -ub / --ubatch-size plumbing for n_ubatch_auto.
    // LLAMA_EXAMPLE_COMMON requires -m/--model (common/arg.cpp: "error:
    // --model is required" unless params.usage/completion/server_base is
    // set), so every case below carries one even though this test cares
    // only about n_ubatch/n_ubatch_auto.
    {
        common_params ubatch_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--ubatch-size", "777"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), ubatch_params, LLAMA_EXAMPLE_COMMON));
        assert(ubatch_params.n_ubatch == 777);
        assert(ubatch_params.n_ubatch_auto == false);
    }
    {
        // no -ub at all: the default is SYCL-only, both to record the
        // fork-local #ifdef and so this test fails loudly if the default
        // ever flips without the plumbing changing with it.
        common_params ubatch_params;
        argv = {"binary_name", "-m", "model_file.gguf"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), ubatch_params, LLAMA_EXAMPLE_COMMON));
#ifdef GGML_USE_SYCL
        assert(ubatch_params.n_ubatch_auto == true);
#else
        assert(ubatch_params.n_ubatch_auto == false);
#endif
    }
    {
        common_params ubatch_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-ub", "auto"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), ubatch_params, LLAMA_EXAMPLE_COMMON));
        assert(ubatch_params.n_ubatch_auto == true);
        assert(ubatch_params.moe_cache_fit_keep.n_ubatch);
    }
    {
        // llama.cpp-y8xv quality round 1, Q1: every OTHER writer of
        // params.n_ubatch must also clear n_ubatch_auto, or a preset's
        // deliberately chosen n_ubatch still arrives auto=true under SYCL
        // (default true) and Task 4b's trial can override it. Use
        // LLAMA_EXAMPLE_SERVER so common_params_parse() skips both the
        // model download and the "--model is required" check for this
        // preset (common/arg.cpp: "server will call
        // common_params_handle_models() later, so we skip it here") --
        // no network access, no -m needed.
        common_params preset_params;
        argv = {"binary_name", "--embd-gemma-default"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), preset_params, LLAMA_EXAMPLE_SERVER));
        assert(preset_params.n_ubatch == 2048);
        assert(preset_params.n_ubatch_auto == false);
    }
    {
        // llama.cpp-y8xv quality round 2, Q8: --embedding/--embeddings is a
        // TWELFTH site that had to clear n_ubatch_auto -- it does not itself
        // write params.n_ubatch (a "writers of params.n_ubatch" search does
        // not find it), but setting params.embedding=true makes the
        // non-causal path apply (src/llama-context.cpp's
        // GGML_ASSERT(causal_attn || n_ubatch >= n_tokens_all) requires
        // n_ubatch == n_batch for it), so the auto trial must be off from
        // the same handler, not just wherever n_ubatch happens to be
        // assigned.
        common_params embed_params;
        argv = {"binary_name", "--embeddings"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), embed_params, LLAMA_EXAMPLE_SERVER));
        assert(embed_params.embedding == true);
        assert(embed_params.n_ubatch_auto == false);
    }
    {
        // llama.cpp-y8xv quality round 3, Q10: --rerank/--reranking is a
        // second handler that sets params.embedding=true (same non-causal
        // n_ubatch == n_batch requirement as --embedding/--embeddings) and
        // must clear n_ubatch_auto the same way.
        common_params rerank_params;
        argv = {"binary_name", "--rerank"};
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), rerank_params, LLAMA_EXAMPLE_SERVER));
        assert(rerank_params.embedding == true);
        assert(rerank_params.n_ubatch_auto == false);
    }

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // llama.cpp-ak0p: -c reaches the model load as llama_model_params::n_ctx_hint, so the SYCL load holds that
    // context's KV room. llama.cpp-7fmt: without -c (or with -c 0) the hint asks for the model's default context, the
    // training context llama_context creates for n_ctx 0, so the load holds that context's room instead of none; a
    // negative -c names no context and asks for no room.
    {
        common_params ctx_params;
        argv = { "binary_name", "-m", "model_file.gguf", "-c", "2048" };
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), ctx_params, LLAMA_EXAMPLE_COMMON));
        assert(common_model_params_to_llama(ctx_params).n_ctx_hint == 2048);

        common_params no_ctx_params;
        argv = { "binary_name", "-m", "model_file.gguf" };
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), no_ctx_params, LLAMA_EXAMPLE_COMMON));
        assert(common_model_params_to_llama(no_ctx_params).n_ctx_hint == LLAMA_N_CTX_HINT_DEFAULT);

        common_params zero_ctx_params;
        argv = { "binary_name", "-m", "model_file.gguf", "-c", "0" };
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), zero_ctx_params, LLAMA_EXAMPLE_COMMON));
        assert(common_model_params_to_llama(zero_ctx_params).n_ctx_hint == LLAMA_N_CTX_HINT_DEFAULT);

        common_params negative_ctx_params;
        argv = { "binary_name", "-m", "model_file.gguf", "-c", "-1" };
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), negative_ctx_params,
                                           LLAMA_EXAMPLE_COMMON));
        assert(common_model_params_to_llama(negative_ctx_params).n_ctx_hint == 0);
    }

    // An explicit -ub reaches the model load as llama_model_params::n_ubatch_hint, resolved as llama_context resolves
    // it (n_batch bounds it, and a causal context's n_ctx bounds n_batch), so the SYCL load plans the PP MoE scratch
    // ring for it and moves routed experts to the host tier for its room. "-ub auto" names none (0), so the SYCL
    // backend's own trial is unchanged; without -ub a SYCL build picks the micro-batch itself and names none too.
    {
        const auto ubatch_hint = [&](std::vector<std::string> args) {
            common_params ub_params;
            assert(true ==
                   common_params_parse(args.size(), list_str_to_char(args).data(), ub_params, LLAMA_EXAMPLE_COMMON));
            return common_model_params_to_llama(ub_params).n_ubatch_hint;
        };
        assert(ubatch_hint({ "binary_name", "-m", "model_file.gguf", "-c", "4096", "-ub", "2048" }) == 2048);
        assert(ubatch_hint({ "binary_name", "-m", "model_file.gguf", "-b", "1024", "-ub", "2048" }) == 1024);
        assert(ubatch_hint({ "binary_name", "-m", "model_file.gguf", "-c", "1024", "-ub", "2048" }) == 1024);
        assert(ubatch_hint({ "binary_name", "-m", "model_file.gguf", "-ub", "auto" }) == 0);

        common_params default_params;
        argv = { "binary_name", "-m", "model_file.gguf" };
        assert(true ==
               common_params_parse(argv.size(), list_str_to_char(argv).data(), default_params, LLAMA_EXAMPLE_COMMON));
        assert(common_model_params_to_llama(default_params).n_ubatch_hint ==
               (default_params.n_ubatch_auto ? 0u : (uint32_t) default_params.n_ubatch));
    }

    // A draft that rolls the target's recurrent state back reaches the load as the n_rs_seq the context is created with
    {
        common_params rs_params;
        assert(common_model_params_to_llama(rs_params).n_rs_seq_hint == 0);
        rs_params.speculative.types       = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        rs_params.speculative.draft.n_max = 3;
        assert(common_model_params_to_llama(rs_params).n_rs_seq_hint == 3);
        assert(common_context_params_to_llama(rs_params).n_rs_seq == 3);
    }

    // The batch and the sequences reach the load as the context will have them, the batch within a named context
    {
        common_params batch_params;
        batch_params.n_batch    = 4096;
        batch_params.n_parallel = 4;
        assert(common_model_params_to_llama(batch_params).n_batch_hint == 4096);
        assert(common_model_params_to_llama(batch_params).n_seq_max_hint == 4);

        // the KV facts the load cannot read from the model
        common_params kv_params;
        assert(common_model_params_to_llama(kv_params).kv_hint == 0);
        kv_params.n_parallel = 4;
        assert(common_model_params_to_llama(kv_params).kv_hint == LLAMA_KV_HINT_SPLIT_STREAMS);
        kv_params.kv_unified = true;
        assert(common_model_params_to_llama(kv_params).kv_hint == 0);
        kv_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        assert(common_model_params_to_llama(kv_params).kv_hint == 0);  // flash attention has its own hint
        kv_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        kv_params.cache_type_v    = GGML_TYPE_Q8_0;
        assert(common_model_params_to_llama(kv_params).kv_hint == LLAMA_KV_HINT_NOT_F16);
        batch_params.n_ctx = 1024;
        assert(common_model_params_to_llama(batch_params).n_batch_hint == 1024);
    }

    // -fa reaches the model load as llama_model_params::flash_attn_type_hint, so a load without flash attention plans
    // room for attention without it.
    {
        const auto fa_hint = [&](std::vector<std::string> args) {
            common_params fa_params;
            assert(true ==
                   common_params_parse(args.size(), list_str_to_char(args).data(), fa_params, LLAMA_EXAMPLE_COMMON));
            return common_model_params_to_llama(fa_params).flash_attn_type_hint;
        };
        assert(fa_hint({ "binary_name", "-m", "model_file.gguf" }) == LLAMA_FLASH_ATTN_TYPE_AUTO);
        assert(fa_hint({ "binary_name", "-m", "model_file.gguf", "-fa", "off" }) == LLAMA_FLASH_ATTN_TYPE_DISABLED);
        assert(fa_hint({ "binary_name", "-m", "model_file.gguf", "-fa", "on" }) == LLAMA_FLASH_ATTN_TYPE_ENABLED);
    }

#ifndef _WIN32
    // --help and --version stay metadata-only with -c given: they exit inside the parse, so nothing after it (the
    // model parameters, the load) runs. Exec a fresh parser: fork alone inherits the logger's
    // queue but not its worker, so --help can block forever in common_log_flush.
    for (const char * flag : { "--help", "--version" }) {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            alarm(30);
            execlp(executable, executable, "--test-metadata", flag, static_cast<char *>(nullptr));
            _exit(2);  // exec failed
        }
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
#endif

    // --moe-cache-fit keeps the arguments that are given
    {
        common_params fit_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-t", "4", "-ub", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fit_params, LLAMA_EXAMPLE_COMMON));
        assert(fit_params.moe_cache_fit);
        assert(fit_params.moe_cache_fit_keep.threads && fit_params.moe_cache_fit_keep.n_ubatch);
        assert(!fit_params.moe_cache_fit_keep.threads_batch && !fit_params.moe_cache_fit_keep.load_mode && !fit_params.moe_cache_fit_keep.cpu_share);
        assert(!fit_params.moe_cache_fit_keep.n_batch);

        common_params lm_params;
        argv = {"binary_name", "-m", "model_file.gguf", "-tb", "4", "-lm", "dio", "--moe-cache-cpu-share", "0.5", "-b", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
        assert(!lm_params.moe_cache_fit);
        assert(lm_params.moe_cache_fit_keep.threads_batch && lm_params.moe_cache_fit_keep.load_mode && lm_params.moe_cache_fit_keep.cpu_share);
        assert(lm_params.moe_cache_fit_keep.n_batch);
        assert(!lm_params.moe_cache_fit_keep.threads && !lm_params.moe_cache_fit_keep.n_ubatch);
    }

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--test-metadata") {
            if (!freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) {
                return 2;
            }
            common_params params;
            char          ctx[]  = "-c";
            char          size[] = "2048";
            char *        args[] = { argv[0], ctx, size, argv[2], nullptr };
            common_params_parse(4, args, params, LLAMA_EXAMPLE_COMMON);
            return 3;  // the parse returned instead of exiting
        }
        test(argv[0]);
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}

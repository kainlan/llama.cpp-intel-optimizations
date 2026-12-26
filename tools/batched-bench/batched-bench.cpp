#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <string>
#include <vector>

static void print_usage(int, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n    %s -m model.gguf -c 2048 -b 2048 -ub 512 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32 [-pps]\n", argv[0]);
    LOG("\n");
}

// The cost of one decode pass by its width, with the logits of every row asked for: one prompt, then one block of
// consecutive passes of each width, forward over the widths and then backward, the added rows removed from the memory
// after each pass. A loop of constant width, so no pass pays for a graph rebuild. The first two passes of each block are
// not counted: the first pass of a graph runs direct and the second records it (SYCL graph replay).
static bool run_pass_widths(llama_context * ctx, const std::vector<int> & widths, int n_prompt) {
    const int n_skip    = 2;
    const int n_counted = 10;

    const int n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const int width_max = *std::max_element(widths.begin(), widths.end());
    const int width_min = *std::min_element(widths.begin(), widths.end());

    // a pass wider than a micro-batch would be two passes
    if (width_min < 1 || n_prompt < 1 || width_max > (int) llama_n_ubatch(ctx) ||
        n_prompt + width_max > (int) llama_n_ctx_seq(ctx)) {
        LOG_ERR("%s: need 1 <= width <= n_ubatch (%u) and prompt %d + widest pass %d <= n_ctx (%u)\n", __func__,
                llama_n_ubatch(ctx), n_prompt, width_max, llama_n_ctx_seq(ctx));
        return false;
    }

    auto * mem = llama_get_memory(ctx);
    llama_memory_clear(mem, false);

    common_batch batch(ctx);

    for (int i = 0; i < n_prompt; ++i) {
        batch.add(std::rand() % n_vocab, i, 0, i == n_prompt - 1);
    }
    for (int i = 0; i < batch.size(); i += llama_n_batch(ctx)) {
        const int n = std::min<int>(llama_n_batch(ctx), batch.size() - i);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n)) != 0) {
            LOG_ERR("%s: failed to decode the prompt\n", __func__);
            return false;
        }
    }
    llama_synchronize(ctx);

    std::vector<std::vector<double>> t_ms(widths.size());

    // the second half of the blocks runs the widths backward, so a drift over the run does not favour a width
    for (size_t block = 0; block < 2 * widths.size(); ++block) {
        const size_t w = block < widths.size() ? block : 2 * widths.size() - 1 - block;

        for (int pass = 0; pass < n_skip + n_counted; ++pass) {
            batch.clear();
            for (int i = 0; i < widths[w]; ++i) {
                batch.add(std::rand() % n_vocab, n_prompt + i, 0, true);
            }

            const int64_t t_start = ggml_time_us();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("%s: failed to decode a pass of %d rows\n", __func__, widths[w]);
                return false;
            }
            llama_synchronize(ctx);
            const int64_t t_end = ggml_time_us();

            if (pass >= n_skip) {
                t_ms[w].push_back((t_end - t_start) / 1000.0);
            }

            if (!llama_memory_seq_rm(mem, 0, n_prompt, -1)) {
                LOG_ERR("%s: this memory cannot remove the rows of a pass\n", __func__);
                return false;
            }
        }
    }

    LOG("\n%s: prompt of %d tokens, n_ubatch = %u, two blocks of consecutive passes of each width, %d counted passes "
        "in each after %d that are not\n\n",
        __func__, n_prompt, llama_n_ubatch(ctx), n_counted, n_skip);
    LOG("|%6s | %9s | %9s | %9s |\n", "rows", "median ms", "min ms", "max ms");
    LOG("|%6s-|-%9s-|-%9s-|-%9s-|\n", "------", "---------", "---------", "---------");
    for (size_t w = 0; w < widths.size(); ++w) {
        std::vector<double> & t = t_ms[w];
        std::sort(t.begin(), t.end());
        const double median = (t[(t.size() - 1) / 2] + t[t.size() / 2]) / 2.0;
        LOG("|%6d | %9.2f | %9.2f | %9.2f |\n", widths[w], median, t.front(), t.back());
    }

    return true;
}

// satisfies -Wmissing-declarations
int llama_batched_bench(int argc, char ** argv);

int llama_batched_bench(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_BENCH, print_usage)) {
        return 1;
    }

    int is_pp_shared   = params.is_pp_shared;
    int is_tg_separate = params.is_tg_separate;

    std::vector<int> n_pp = params.n_pp;
    std::vector<int> n_tg = params.n_tg;
    std::vector<int> n_pl = params.n_pl;

    // init LLM

    llama_backend_init();
    llama_numa_init(params.numa);

    // initialize the model

    llama_model_params model_params = common_model_params_to_llama(params);

    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    llama_context_params ctx_params = common_context_params_to_llama(params);

    // ensure enough sequences are available
    ctx_params.n_seq_max = n_pl.empty() ? 1 : *std::max_element(n_pl.begin(), n_pl.end());

    // room for the logits of the widest pass, not of a whole batch: what a drafting loop reserves, and what leaves the
    // weights their place on the card
    if (!params.n_pw.empty()) {
        ctx_params.n_outputs_max = std::max(1, *std::max_element(params.n_pw.begin(), params.n_pw.end()));
    }

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    const auto get_token_rand = [n_vocab]() -> llama_token {
        return std::rand() % n_vocab;
    };

    auto * mem = llama_get_memory(ctx);

    const int32_t n_kv_max = llama_n_ctx(ctx);

    common_batch batch(ctx);

    // decode in batches of ctx_params.n_batch tokens
    auto decode_helper = [](llama_context * ctx, common_batch & batch, int32_t n_batch, bool synchronize) {
        for (int32_t i = 0; i < batch.size(); i += n_batch) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - i);

            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n_tokens));
            if (ret != 0) {
                LOG_ERR("failed to decode the batch, n_batch = %d, ret = %d\n", n_batch, ret);
                return false;
            }

            if (synchronize) {
                llama_synchronize(ctx);
            }
        }

        return true;
    };

    // warm up
    {
        for (int i = 0; i < 16; ++i) {
            batch.add(get_token_rand(), i, 0, false);
        }

        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
            LOG_ERR("%s: llama_decode() failed\n", __func__);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
    }

    if (!params.n_pw.empty()) {
        const bool ok = run_pass_widths(ctx, params.n_pw, n_pp.empty() ? 512 : n_pp[0]);

        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();

        return ok ? 0 : 1;
    }

    if (!params.batched_bench_output_jsonl) {
        LOG("\n");
        LOG("%s: n_kv_max = %d, n_batch = %d, n_ubatch = %d, flash_attn = %d, is_pp_shared = %d, is_tg_separate = %d, n_gpu_layers = %d, n_threads = %u, n_threads_batch = %u\n", __func__, n_kv_max, params.n_batch, params.n_ubatch, int(params.flash_attn_type), is_pp_shared, is_tg_separate, params.n_gpu_layers, ctx_params.n_threads, ctx_params.n_threads_batch);
        LOG("\n");
        LOG("|%6s | %6s | %4s | %6s | %8s | %8s | %8s | %8s | %8s | %8s |\n", "PP", "TG", "B", "N_KV", "T_PP s", "S_PP t/s", "T_TG s", "S_TG t/s", "T s", "S t/s");
        LOG("|%6s-|-%6s-|-%4s-|-%6s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|\n", "------", "------", "----", "------", "--------", "--------", "--------", "--------", "--------", "--------");
    }

    for (        int i_pp = 0; i_pp < (int) n_pp.size(); ++i_pp) {
        for (    int i_tg = 0; i_tg < (int) n_tg.size(); ++i_tg) {
            for (int i_pl = 0; i_pl < (int) n_pl.size(); ++i_pl) {
                const int pp = n_pp[i_pp];
                const int tg = n_tg[i_tg];
                const int pl = n_pl[i_pl];

                const int n_ctx_req = is_pp_shared ? (params.kv_unified ? pp : pl*pp) + pl*tg : pl*(pp + tg);

                if (n_ctx_req > n_kv_max) {
                    continue;
                }

                batch.clear();

                for (int j = 0; j < (is_pp_shared ? 1 : pl); ++j) {
                    for (int i = 0; i < pp; ++i) {
                        batch.add(get_token_rand(), i, j, i == pp - 1);
                    }
                }

                llama_memory_clear(mem, false);

                const auto t_pp_start = ggml_time_us();

                if (!decode_helper(ctx, batch, ctx_params.n_batch, false)) {
                    LOG_ERR("%s: llama_decode() failed\n", __func__);
                    llama_free(ctx);
                    llama_model_free(model);
                    return 1;
                }

                llama_synchronize(ctx);

                const auto t_pp_end = ggml_time_us();

                if (is_pp_shared) {
                    for (int32_t i = 1; i < pl; ++i) {
                        llama_memory_seq_cp(mem, 0, i, -1, -1);
                    }

                    if (!params.kv_unified) {
                        // run one dummy token to apply the memory copy
                        batch.clear();
                        batch.add(get_token_rand(), pp + 0, 0, true);
                        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                            LOG_ERR("%s: llama_decode() failed\n", __func__);
                            llama_free(ctx);
                            llama_model_free(model);
                            return 1;
                        }
                        llama_memory_seq_rm(mem, 0, pp, -1);
                    }
                }

                const auto t_tg_start = ggml_time_us();

                if (is_tg_separate) {
                    // decode pattern:
                    // 0 0 0 ... 1 1 1 ... 2 2 2 ... 3 3 3 ...
                    for (int j = 0; j < pl; ++j) {
                        for (int i = 0; i < tg; ++i) {
                            batch.clear();

                            batch.add(get_token_rand(), pp + i, j, true);

                            if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                                LOG_ERR("%s: llama_decode() failed\n", __func__);
                                llama_free(ctx);
                                llama_model_free(model);
                                return 1;
                            }
                        }
                    }
                } else {
                    // decode pattern:
                    // 0123 0123 0123 ...
                    for (int i = 0; i < tg; ++i) {
                        batch.clear();

                        for (int j = 0; j < pl; ++j) {
                            batch.add(get_token_rand(), pp + i, j, true);
                        }

                        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                            LOG_ERR("%s: llama_decode() failed\n", __func__);
                            llama_free(ctx);
                            llama_model_free(model);
                            return 1;
                        }
                    }
                }

                const auto t_tg_end = ggml_time_us();

                const int32_t n_kv = n_ctx_req;

                const float t_pp = (t_pp_end - t_pp_start) / 1000000.0f;
                const float t_tg = (t_tg_end - t_tg_start) / 1000000.0f;
                const float t    = t_pp + t_tg;

                const float speed_pp = is_pp_shared ? pp / t_pp : pl*pp / t_pp;
                const float speed_tg = pl*tg / t_tg;
                const float speed    = ((is_pp_shared ? pp : pl*pp) + pl*tg) / t;

                if(params.batched_bench_output_jsonl) {
                    LOG(
                        "{\"n_kv_max\": %d, \"n_batch\": %d, \"n_ubatch\": %d, \"flash_attn\": %d, \"is_pp_shared\": %d, \"n_gpu_layers\": %d, \"n_threads\": %u, \"n_threads_batch\": %u, "
                        "\"pp\": %d, \"tg\": %d, \"pl\": %d, \"n_kv\": %d, \"t_pp\": %f, \"speed_pp\": %f, \"t_tg\": %f, \"speed_tg\": %f, \"t\": %f, \"speed\": %f}\n",
                        n_kv_max, params.n_batch, params.n_ubatch, int(params.flash_attn_type), params.is_pp_shared, params.n_gpu_layers, ctx_params.n_threads, ctx_params.n_threads_batch,
                        pp, tg, pl, n_kv, t_pp, speed_pp, t_tg, speed_tg, t, speed
                    );
                } else {
                    LOG("|%6d | %6d | %4d | %6d | %8.3f | %8.2f | %8.3f | %8.2f | %8.3f | %8.2f |\n", pp, tg, pl, n_kv, t_pp, speed_pp, t_tg, speed_tg, t, speed);
                }
            }
        }
    }

    LOG("\n");
    llama_perf_context_print(ctx);


    llama_free(ctx);
    llama_model_free(model);

    llama_backend_free();

    return 0;
}

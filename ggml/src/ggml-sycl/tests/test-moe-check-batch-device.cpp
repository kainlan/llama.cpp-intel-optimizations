// A marked check batch of 1 to 4 tokens through the decode routes of MUL_MAT_ID: a planned model of synthetic Q8_0
// experts, run with 1 to 4 rows marked as a check batch, and with 2 to 4 rows unmarked (the general prompt route).
// Half of the experts are on the card and half on the host, which takes the event-chained hybrid route; with
// --all-on-card every expert is on the card, which takes the direct route. Every output is compared with ggml-cpu's
// MUL_MAT_ID on the same bytes. The one-op graph is too small to be recorded, so replay is not covered.
//
// --plant-wrong-row-order compares each row of a multi-row run with its neighbour's reference; the test must then
// fail, which shows the comparison sees a row mix-up.
//
// Exit codes: 0 pass, 1 fail, 77 no SYCL device (test-skip.h).

#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "moe-planned-model-fixture.hpp"  // the planned model's shape, experts, inventory and lifecycle
#include "q1-nvfp4-production-route-test-seam.hpp"
#include "unified-cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using moe_planned_fixture::require;

constexpr int n_experts    = 32;
constexpr int n_slots      = 8;
constexpr int n_hidden     = 2048;
constexpr int n_out        = 64;
constexpr int n_card       = 16;  // experts the capped pack keeps on the card
constexpr int n_tokens_max = 4;
constexpr int n_iterations = 3;   // each with its own ids and activations

const char * const tensor_names[] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                      "blk.0.ffn_down_exps.weight" };

std::string g_log;

void capture_log(ggml_log_level, const char * text, void *) {
    g_log += text;
    std::fputs(text, stderr);
}

// Slot k of row t. Rows share experts (row 3 takes seven of row 0's), and each row takes card and host experts,
// which run() checks against the plan's split.
int32_t expert_of(int t, int k, int iteration) {
    return int32_t((2 * t + 3 * k + 5 * iteration) % n_experts);
}

// Integers in [-126, 126] with one 127 in every block of 32, so Q8_0 quantization of the activation has scale 1
// and every executor computes on the same values.
std::vector<float> activations(int tokens, int iteration) {
    std::vector<float> x(size_t(tokens) * n_hidden);
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < n_hidden; ++i) {
            x[size_t(t) * n_hidden + i] = float((i * 7 + t * 89 + iteration * 31) % 253 - 126);
        }
        for (int i = 0; i < n_hidden; i += 32) {
            x[size_t(t) * n_hidden + i + (t + iteration) % 32] = 127.0f;
        }
    }
    return x;
}

struct mmid_graph {
    std::unique_ptr<ggml_context, decltype(&ggml_free)>                       ctx{ nullptr, &ggml_free };
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{ nullptr,
                                                                                      &ggml_backend_buffer_free };
    ggml_tensor *                                                             x     = nullptr;
    ggml_tensor *                                                             order = nullptr;  // `ids` is a view of it
    ggml_tensor *                                                             ids   = nullptr;
    ggml_tensor *                                                             out   = nullptr;
    ggml_cgraph *                                                             graph = nullptr;

    // MUL_MAT_ID of `weight` (already allocated), or of a new weight tensor of the gate's shape where `weight` is
    // null, for `tokens` rows, allocated on `backend`.
    mmid_graph(ggml_backend_t backend, ggml_tensor * weight, int tokens) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        require(ctx != nullptr, "graph context");
        ggml_tensor * w = weight ? weight : ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, n_hidden, n_out, n_experts);
        x               = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_hidden, 1, tokens);
        // As ggml_argsort_top_k gives them: the first n_slots ids of each token's order of every expert.
        order           = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_experts, tokens);
        ids             = ggml_view_2d(ctx.get(), order, n_slots, tokens, order->nb[1], 0);
        ggml_set_name(x, "ffn_inp-0");
        ggml_set_name(order, "ffn_moe_argsort-0");
        ggml_set_name(ids, "ffn_moe_topk-0");
        ggml_set_input(x);
        ggml_set_input(order);
        out = ggml_mul_mat_id(ctx.get(), w, x, ids);
        ggml_set_name(out, "ffn_moe_gate-0");
        ggml_set_output(out);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        require(buffer != nullptr, "graph allocation");
    }

    std::vector<float> run(ggml_backend_t backend, int tokens, int iteration) {
        const std::vector<float> in = activations(tokens, iteration);
        // The ids past the top n_slots are never read; expert 0 there makes a packed read of the rows go wrong.
        std::vector<int32_t>     selected(size_t(tokens) * n_experts, 0);
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < n_slots; ++k) {
                selected[size_t(t) * n_experts + k] = expert_of(t, k, iteration);
            }
        }
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(order, selected.data(), 0, ggml_nbytes(order));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        ggml_backend_synchronize(backend);
        std::vector<float> result(size_t(tokens) * n_slots * n_out);
        require(ggml_nbytes(out) == result.size() * sizeof(float), "output shape");
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        return result;
    }
};

// Row `t` of `got` against row `ref_t` of `ref`, slot by slot: every value within 1% of the slot's RMS. A wrong
// expert or row differs by the whole value.
bool row_matches(const std::vector<float> & got, const std::vector<float> & ref, int t, int ref_t) {
    for (int k = 0; k < n_slots; ++k) {
        const size_t g   = (size_t(t) * n_slots + k) * n_out;
        const size_t r   = (size_t(ref_t) * n_slots + k) * n_out;
        double       rms = 0;
        for (int i = 0; i < n_out; ++i) {
            rms += double(ref[r + i]) * ref[r + i];
        }
        rms = std::sqrt(rms / n_out);
        for (int i = 0; i < n_out; ++i) {
            if (!std::isfinite(got[g + i]) || std::fabs(got[g + i] - ref[r + i]) > 0.01 * rms) {
                std::fprintf(stderr, "row %d slot %d value %d: got %f, ggml-cpu row %d has %f\n", t, k, i, got[g + i],
                             ref_t, ref[r + i]);
                return false;
            }
        }
    }
    return true;
}

void check_rows(const std::vector<float> & got,
                const std::vector<float> & ref,
                int                        tokens,
                bool                       plant,
                const char *               what) {
    for (int t = 0; t < tokens; ++t) {
        const int ref_t = plant && tokens > 1 ? (t + 1) % tokens : t;
        require(row_matches(got, ref, t, ref_t),
                std::string(what) + ": wrong output in row " + std::to_string(t) + " of " + std::to_string(tokens));
    }
    // The comparison must tell rows apart, or a row mix-up would pass it.
    require(tokens == 1 || !row_matches(got, ref, 0, 1), std::string(what) + ": rows 0 and 1 do not differ");
}

void require_split(const moe_planned_fixture::planned_model & model, bool all_on_card) {
    const auto live = ggml_sycl::lifecycle_find_placement_plan(model.model.model_id, model.model.load_txn_id);
    require(live && live->plan, "the model's placement plan was not found");
    std::vector<int> on_card(n_experts, -1);
    for (const auto & entry : live->plan->entries) {
        if (entry.name == tensor_names[0] && entry.expert_id >= 0 && entry.expert_id < n_experts) {
            on_card[entry.expert_id] = entry.on_device ? 1 : 0;
        }
    }
    for (int iteration = 0; iteration < n_iterations; ++iteration) {
        for (int t = 0; t < n_tokens_max; ++t) {
            bool card = false;
            bool host = false;
            for (int k = 0; k < n_slots; ++k) {
                const int where = on_card[expert_of(t, k, iteration)];
                require(where >= 0, "an expert has no plan entry");
                card |= where == 1;
                host |= where == 0;
            }
            require(card && host != all_on_card,
                    "row " + std::to_string(t) +
                        (all_on_card ? " selects a host expert" : " does not select both card and host experts"));
        }
    }
}

// Commit the host holder plan of a graph with the largest check batch, as llama does when it reserves its graphs. It
// sizes the host expert pools; with none committed every hybrid decode op declines the event-chained route.
void commit_host_pools(ggml_backend_t backend, ggml_backend_t cpu, ggml_tensor * weight) {
    ggml_backend_t                                                          backends[] = { backend, cpu };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false), &ggml_backend_sched_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({ 1024 * 1024, nullptr, true }), &ggml_free);
    require(sched && ctx, "host pool planning context");
    ggml_backend_sycl_begin_host_holders(sched.get());
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_tensor * act   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_hidden, 1, n_tokens_max);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_slots, n_tokens_max);
    ggml_tensor * op    = ggml_mul_mat_id(ctx.get(), weight, act, ids);
    ggml_build_forward_expand(graph, op);
    ggml_backend_sched_set_tensor_backend(sched.get(), op, backend);
    require(ggml_backend_sycl_plan_host_holders(sched.get(), graph) && ggml_backend_sycl_commit_host_holders(backend),
            "the host pool plan was refused");
}

int run(bool plant, bool all_on_card) {
    // The route lines are the evidence of which path ran.
#if defined(_WIN32)
    require(_putenv_s("GGML_SYCL_MOE_ROUTE_LOG", "1") == 0, "route log");
#else
    require(setenv("GGML_SYCL_MOE_ROUTE_LOG", "1", 1) == 0, "route log");
#endif
    ggml_log_set(capture_log, nullptr);
    if (ggml_backend_sycl_get_device_count() == 0) {
        std::printf("SKIP: no SYCL device\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    require(ggml_backend_sycl_get_device_count() == 1, "pin ONEAPI_DEVICE_SELECTOR to one card");

    std::mt19937                       rng(1234);
    moe_planned_fixture::planned_shape shape{ GGML_TYPE_Q8_0, n_experts, n_slots, n_hidden, n_out,
                                              tensor_names,   3,         512,     512 };
    ggml_sycl_q1_nvfp4_test_cap_device_expert_groups(all_on_card ? -1 : n_card);
    moe_planned_fixture::planned_model model(shape, "test-moe-check-batch-device.gguf", rng);
    ggml_sycl_q1_nvfp4_test_cap_device_expert_groups(-1);
    require_split(model, all_on_card);

    ggml_backend_reg_t reg  = ggml_backend_dev_backend_reg(ggml_backend_get_device(model.backend));
    using set_check_batch_t = void (*)(ggml_backend_t, bool);
    auto set_check_batch    = reinterpret_cast<set_check_batch_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_set_check_batch"));
    require(set_check_batch != nullptr, "the backend has no ggml_backend_sycl_set_check_batch");

    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), &ggml_backend_free);
    require(cpu != nullptr, "CPU backend");
    commit_host_pools(model.backend, cpu.get(), model.gate);

    for (int tokens = 1; tokens <= n_tokens_max; ++tokens) {
        mmid_graph    reference(cpu.get(), nullptr, tokens);
        ggml_tensor * ref_weight = reference.out->src[0];
        require(ggml_nbytes(ref_weight) == model.gate_bytes.size(), "reference weight size");
        ggml_backend_tensor_set(ref_weight, model.gate_bytes.data(), 0, model.gate_bytes.size());

        mmid_graph marked(model.backend, model.gate, tokens);
        for (int iteration = 0; iteration < n_iterations; ++iteration) {
            const auto ref = reference.run(cpu.get(), tokens, iteration);
            g_log.clear();
            set_check_batch(model.backend, true);
            const auto got = marked.run(model.backend, tokens, iteration);
            set_check_batch(model.backend, false);
            check_rows(got, ref, tokens, plant, "marked");
            const std::string rows =
                " rows=" + std::to_string(tokens * n_slots) + " tokens=" + std::to_string(tokens) + "\n";
            const size_t      at   = g_log.find(rows);
            // the route's name stands before the row count on the same line
            const size_t      from = at == std::string::npos ? 0 : g_log.rfind('\n', at) + 1;
            const std::string line = at == std::string::npos ? "" : g_log.substr(from, at - from);
            require(tokens == 1 || line.find(all_on_card ? "decode direct" : "route=hybrid") != std::string::npos,
                    std::string("a marked check batch did not take the ") + (all_on_card ? "direct" : "hybrid") +
                        " decode route");
        }

        if (tokens == 1) {
            continue;
        }
        // The same shape unmarked is a prompt remainder and stays on the prompt path.
        const auto ref = reference.run(cpu.get(), tokens, 0);
        g_log.clear();
        const auto got = marked.run(model.backend, tokens, 0);
        require(g_log.find("[MOE-ROUTE] check batch") == std::string::npos &&
                    g_log.find("[MOE-ROUTE] decode direct") == std::string::npos,
                "an unmarked multi-row op took a decode route");
        check_rows(got, ref, tokens, plant, "unmarked");
        std::printf("tokens=%d marked and unmarked match ggml-cpu\n", tokens);
    }
    require(model.cleanup(), "execution drain or model unload failed");
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    bool plant       = false;
    bool all_on_card = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plant-wrong-row-order") == 0) {
            plant = true;
        } else if (std::strcmp(argv[i], "--all-on-card") == 0) {
            all_on_card = true;
        } else {
            std::fprintf(stderr, "usage: %s [--all-on-card] [--plant-wrong-row-order]\n", argv[0]);
            return 1;
        }
    }
    try {
        return run(plant, all_on_card);
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}

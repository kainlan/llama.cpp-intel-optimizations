// Manual, model-free diagnostic: one Qwen4 shared gate, direct versus separate submissions.
#include "../ggml/src/ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

void        ggml_sycl_kernel_profile_flush(bool wait_for_events, const char * reason);
std::string ggml_sycl_kernel_profile_format_csv_for_test();

static int compare(ggml_backend_t backend, ggml_context * ctx) {
    constexpr int width  = 2048;
    auto *        shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *        gate   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    auto *        routed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *        scaled = ggml_mul(ctx, shared, gate);
    auto *        out    = ggml_add(ctx, routed, scaled);
    ggml_set_name(scaled, "ffn_shexp_gated-0");
    ggml_set_name(out, "ffn_out-0");
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (graph->n_nodes != 2 || graph->nodes[0] != scaled || graph->nodes[1] != out) {
        return 1;
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        return 1;
    }

    // Even lanes: exact product is 1/2 - 2^-47, rounded FP32 product is 1/2.
    // Odd lanes: both paths must return the same nonzero control. Compare raw device bits.
    std::array<float, width> x, bias;
    const float              weight = 0x1.fffffcp-2f;
    for (int i = 0; i < width; ++i) {
        x[i]    = i % 2 ? 1.0f : 0x1.000002p0f;
        bias[i] = i % 2 ? 0.0f : -0.5f;
    }
    ggml_backend_tensor_set(shared, x.data(), 0, sizeof(x));
    ggml_backend_tensor_set(gate, &weight, 0, sizeof(weight));
    ggml_backend_tensor_set(routed, bias.data(), 0, sizeof(bias));

    std::array<uint32_t, width> direct{}, separate{};
    auto                        mul = ggml_graph_view(graph, 0, 1);
    auto                        add = ggml_graph_view(graph, 1, 2);
    bool                        ok  = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(out, direct.data(), 0, sizeof(direct));
        ggml_backend_tensor_set(out, x.data(), 0, sizeof(x));
        ok = ggml_backend_graph_compute(backend, &mul) == GGML_STATUS_SUCCESS &&
             ggml_backend_graph_compute(backend, &add) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        ggml_backend_tensor_get(out, separate.data(), 0, sizeof(separate));
    }
    ggml_backend_buffer_free(buffer);
    if (!ok) {
        return 1;
    }

    ggml_sycl_kernel_profile_flush(true, "shared-gate");
    const auto profile = ggml_sycl_kernel_profile_format_csv_for_test();
    for (const char * kernel : { "sycl.binbcast.mul_add_fused,", "sycl.binbcast.mul,", "sycl.binbcast.add," }) {
        if (profile.find(kernel) == std::string::npos) {
            std::fprintf(stderr, "missing submission: %s\n%s\n", kernel, profile.c_str());
            return 1;
        }
    }
    int mismatches = 0;
    for (int i = 0; i < width; ++i) {
        const uint32_t expected = i % 2 ? 0x3efffffeu : 0u;
        if (separate[i] != expected || (direct[i] != expected && (i % 2 || direct[i] != 0xa8000000u))) {
            std::fprintf(stderr, "unexpected lane %d: direct=%08x separate=%08x\n", i, direct[i], separate[i]);
            return 1;
        }
        mismatches += direct[i] != separate[i];
    }
    std::printf("shared gate: direct=%08x separate=%08x mismatches=%d/%d\n", direct[0], separate[0], mismatches, width);
    return mismatches == 0 ? 0 : 1;
}

int main(int, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:0");
    for (const char * key : { "GGML_SYCL_DISABLE_GRAPH", "GGML_SYCL_KERNEL_PROFILE", "GGML_SYCL_QUEUE_PROFILING" }) {
        const char * value = std::getenv(key);
        if (!value || std::strcmp(value, "1")) {
            std::fprintf(stderr, "requires %s=1\n", key);
            return 2;
        }
    }
    auto * backend = ggml_backend_sycl_init(0);
    if (!backend) {
        return LLAMA_TEST_EXIT_SKIP;
    }
    auto *    ctx    = ggml_init({ 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    const int result = ctx ? compare(backend, ctx) : 1;
    ggml_free(ctx);
    ggml_backend_free(backend);
    return result;
}

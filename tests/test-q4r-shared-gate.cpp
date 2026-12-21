// Manual, model-free Qwen4 decode diagnostics: direct versus separate submissions.
#include "../ggml/src/ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void        ggml_sycl_kernel_profile_flush(bool wait_for_events, const char * reason);
std::string ggml_sycl_kernel_profile_format_csv_for_test();

// Force the same two nodes through separate submissions without a second backend or a change of inputs.
static bool execute_pair(ggml_backend_t backend,
                         ggml_context * ctx,
                         ggml_tensor *  first,
                         ggml_tensor *  out,
                         uint32_t *     direct,
                         uint32_t *     separate) {
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (graph->n_nodes != 2 || graph->nodes[0] != first || graph->nodes[1] != out) {
        return false;
    }
    auto left  = ggml_graph_view(graph, 0, 1);
    auto right = ggml_graph_view(graph, 1, 2);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const size_t bytes = ggml_nbytes(out);
    ggml_backend_tensor_get(out, direct, 0, bytes);
    ggml_backend_tensor_memset(out, 0xff, 0, bytes);
    if (ggml_backend_graph_compute(backend, &left) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(backend, &right) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(out, separate, 0, bytes);
    return true;
}

static int compare(ggml_backend_t backend, ggml_context * ctx) {
    constexpr int width  = 2048;
    auto *        shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *        gate   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    auto *        routed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *        scaled = ggml_mul(ctx, shared, gate);
    auto *        out    = ggml_add(ctx, routed, scaled);
    ggml_set_name(scaled, "ffn_shexp_gated-0");
    ggml_set_name(out, "ffn_out-0");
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
    const bool                  ok = execute_pair(backend, ctx, scaled, out, direct.data(), separate.data());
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

static int rms(ggml_backend_t backend, ggml_context * ctx, int width, int rows, bool add) {
    auto * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto * other  = ggml_dup_tensor(ctx, x);
    auto * first  = add ? ggml_add(ctx, x, other) : ggml_rms_norm(ctx, x, 1e-6f);
    auto * out    = add ? ggml_rms_norm(ctx, first, 1e-6f) : ggml_mul(ctx, first, other);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        return 2;
    }

    // Three half-ULPs meet 1 separately in the scalar XOR tree but together in the
    // second float4. All other rows are one-hot controls.
    const int          n = width * rows;
    std::vector<float> input(n), identity(n, add ? 0.f : 1.f);
    for (int row = 0; row < rows; ++row) {
        input[row * width] = 1.f;
        if (row == 0) {
            for (int col : { 4, 5, 6 }) {
                input[col] = 0x1p-12f;
            }
        }
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(other, identity.data(), 0, ggml_nbytes(other));
    std::vector<uint32_t> direct(n), separate(n);
    const bool            ok = execute_pair(backend, ctx, first, out, direct.data(), separate.data());
    ggml_backend_buffer_free(buffer);
    if (!ok) {
        return 2;
    }
    int mismatches = 0;
    for (int i = 0; i < n; ++i) {
        float a, b;
        std::memcpy(&a, &direct[i], sizeof(a));
        std::memcpy(&b, &separate[i], sizeof(b));
        if (!std::isfinite(a) || !std::isfinite(b) || (input[i] == 0 ? a != 0 || b != 0 : a <= 0 || b <= 0) ||
            (i >= width && direct[i] != separate[i])) {
            std::fprintf(stderr, "invalid RMS control lane %d: %08x %08x\n", i, direct[i], separate[i]);
            return 2;
        }
        mismatches += direct[i] != separate[i];
    }
    std::printf("%s %dx%d: direct=%08x separate=%08x control=%08x mismatches=%d/%d\n", add ? "ADD+RMS" : "RMS+MUL",
                width, rows, direct[0], separate[0], direct[width], mismatches, n);
    return mismatches == 0 ? 0 : 1;
}

static int compare_rms(ggml_backend_t backend, ggml_context * ctx) {
    int result = 0;

    struct example {
        int  width, rows;
        bool add;
    };

    const example cases[] = {
        { 2048, 4,  false },
        { 128,  4,  false },
        { 256,  16, false },
        { 2048, 4,  true  }
    };
    for (auto c : cases) {
        const int code = rms(backend, ctx, c.width, c.rows, c.add);
        if (code == 2) {
            return code;
        }
        result |= code;
        ggml_reset(ctx);
    }
    ggml_sycl_kernel_profile_flush(true, "rms");
    const auto profile = ggml_sycl_kernel_profile_format_csv_for_test();
    for (const char * kernel :
         { "norm.rms_norm_mul,", "norm.add_rms_norm,", "norm.rms_norm,", "sycl.binbcast.mul,", "sycl.binbcast.add," }) {
        if (profile.find(kernel) == std::string::npos) {
            std::fprintf(stderr, "missing submission: %s\n%s\n", kernel, profile.c_str());
            return 2;
        }
    }
    return result;
}

int main(int argc, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:0");
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--rms"))) {
        return 2;
    }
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
    const int result = !ctx ? 2 : argc == 2 ? compare_rms(backend, ctx) : compare(backend, ctx);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return result;
}

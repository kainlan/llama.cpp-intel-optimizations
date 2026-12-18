// A weight-backed MUL_MAT with one K=4 dot per channel, token and sequence.
// Exercise the real backend (including possible capture) with changing inputs.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// Read-only test seams in the production library. Avoid pulling SYCL device headers into a link-only fixture.
void        ggml_sycl_kernel_profile_flush(bool wait_for_events, const char * reason);
std::string ggml_sycl_kernel_profile_format_csv_for_test();
namespace ggml_sycl {
uint64_t test_backend_graph_replay_count(ggml_backend_t backend);
bool     test_backend_supports_graphs(ggml_backend_t backend);
bool     test_backend_graphs_disabled(ggml_backend_t backend);
}  // namespace ggml_sycl

static bool run_case(ggml_backend_t backend, int channels, int tokens, int seqs, bool full_precision, bool rebind = false) {
    ggml_context * weights = ggml_init({ ggml_tensor_overhead() * 2, nullptr, true });
    ggml_context * graph =
        ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true });
    GGML_ASSERT(weights && graph);
    ggml_tensor * w = ggml_new_tensor_4d(weights, GGML_TYPE_F16, 4, 1, channels, 1);
    ggml_set_name(w, "blk.1.probe.weight");
    ggml_tensor * x = ggml_new_tensor_4d(graph, GGML_TYPE_F32, 4, tokens, channels, seqs);
    ggml_tensor * y = ggml_mul_mat(graph, w, x);
    if (full_precision) {
        GGML_ASSERT(ggml_prec_set_acc(y, GGML_PREC_F32));
    }
    ggml_set_input(x);
    ggml_set_output(y);
    ggml_set_name(y, full_precision ? "control" : "dot4");
    ggml_cgraph * gf = ggml_new_graph_custom(graph, 8, false);
    ggml_build_forward_expand(gf, y);
    auto * buft = ggml_backend_sycl_buffer_type(0);
    auto * wb   = ggml_backend_alloc_ctx_tensors_from_buft(weights, buft);
    auto * gb   = ggml_backend_alloc_ctx_tensors_from_buft(graph, buft);
    GGML_ASSERT(wb && gb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(gb, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    // The scheduler must still reject dim-3 broadcast, not silently use the single-sequence path.
    const bool supported = ggml_backend_supports_op(backend, y);
    if (!supported || seqs != 1) {
        ggml_backend_buffer_free(gb);
        ggml_backend_buffer_free(wb);
        ggml_free(graph);
        ggml_free(weights);
        return !supported && seqs != 1;
    }
    std::vector<ggml_fp16_t> a(ggml_nelements(w));
    std::vector<float>       b(ggml_nelements(x));
    std::vector<float>       c(ggml_nelements(y));
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = ggml_fp32_to_fp16((int(i * 17 % 127) - 63) / (rebind ? -53.f : 53.f));
    }
    ggml_backend_tensor_set(w, a.data(), 0, ggml_nbytes(w));
    const auto replays = ggml_sycl::test_backend_graph_replay_count(backend);
    bool       ok      = true;
    for (int pass = 0; pass < 5 && ok; ++pass) {
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (int((i * 29 + pass * 43) % 257) - 128) / (full_precision ? 128.f : 79.f);
        }
        ggml_backend_tensor_set(x, b.data(), 0, ggml_nbytes(x));
        auto start = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        if (rebind && pass == 0 && ggml_sycl::test_backend_graph_replay_count(backend) != replays) {
            std::fprintf(stderr, "replayed the previous graph after replacement\n");
            ok = false;
        }
        auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        ggml_backend_tensor_get(y, c.data(), 0, ggml_nbytes(y));
        for (size_t i = 0; i < c.size(); ++i) {
            double ref = 0;
            double mag = 0;
            for (int k = 0; k < 4; ++k) {
                const float  xi   = b[4 * i + k];
                const double term = ggml_fp16_to_fp32(a[4 * ((i / tokens) % channels) + k]) *
                                    double(full_precision ? xi : ggml_fp16_to_fp32(ggml_fp32_to_fp16(xi)));
                ref += term;
                mag += std::abs(term);
            }
            if (!(std::abs(c[i] - ref) <= 4e-7 * mag)) {
                std::fprintf(stderr, "mismatch i=%zu got=%.9g expected=%.9g\n", i, c[i], ref);
                ok = false;
                break;
            }
        }
        std::printf("C=%d T=%d S=%d f32=%d pass=%d compute_us=%.1f ok=%d\n", channels, tokens, seqs, full_precision,
                    pass, us, ok);
    }
    if (tokens == 1 && ggml_sycl::test_backend_supports_graphs(backend)) {
        const auto count = ggml_sycl::test_backend_graph_replay_count(backend) - replays;
        std::printf("replays=%llu rebind=%d\n", (unsigned long long) count, rebind);
        ok = ok && (ggml_sycl::test_backend_graphs_disabled(backend) ? count == 0 : count > 0);
    }
    // Keep the old graph and allocations live to rule out accidental address reuse.
    if (ok && tokens == 1 && !rebind) {
        ok = run_case(backend, channels, tokens, seqs, full_precision, true);
    }
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(wb);
    ggml_free(graph);
    ggml_free(weights);
    return ok;
}

int main(int, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:1");
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        return LLAMA_TEST_EXIT_SKIP;
    }
    bool ok = run_case(backend, 8192, 1, 1, false) && run_case(backend, 10240, 1, 1, false) &&
              run_case(backend, 131, 7, 2, false) && run_case(backend, 131, 7, 1, false) &&
              run_case(backend, 127, 512, 1, false) && run_case(backend, 17, 3, 1, true);
    ggml_sycl_kernel_profile_flush(true, "dot4-test");
    const auto csv = ggml_sycl_kernel_profile_format_csv_for_test();
    ok = ok && csv.find("mulmat.f16_dot4,") != std::string::npos;
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

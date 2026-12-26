// A weight-backed MUL_MAT with one K=4 dot per channel, token and sequence.
// Exercise the real backend (including possible capture) with changing inputs.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"
#if defined(GGML_SYCL_Q4R_FIXTURE)
#    include "../ggml/src/ggml-sycl/tests/q4r-dot4-witness.hpp"

#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
bool q4r_fixture_scratch_ok(ggml_backend_t backend);
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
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

// Use separate processes: the backend reads GGML_SYCL_F16_DOT4 once, and an in-process toggle could
// accidentally compare a graph to itself. The reference is the raw F32 output stream in fixture order.
struct reference_file {
#if defined(GGML_SYCL_Q4R_FIXTURE)
    // Nine complete results at each prompt width (one partial failure), ten at decode.
    static constexpr size_t size   = 8192 * sizeof(float) * (9 * (512 + 230) + 10);
    FILE *                  file   = nullptr;
    bool                    serial = false;

    bool open(const char * path, bool write) {
        serial          = write;
        const int flags = write ? O_WRONLY | O_CREAT | O_EXCL : O_RDONLY | O_NONBLOCK;
        const int fd    = ::open(path, flags | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0) {
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || (!write && st.st_size != off_t(size)) ||
            !(file = fdopen(fd, write ? "wb" : "rb"))) {
            close(fd);
            return false;
        }
        return true;
    }

    bool finish() {
        const bool complete = ftell(file) == long(size) && (serial || fgetc(file) == EOF) && !ferror(file);
        return fclose(file) == 0 && complete;
    }
#else
    std::ofstream output;
    std::ifstream input;
#endif
    bool exact = true;

    bool compare(const std::vector<float> & values) {
        const auto bytes = values.size() * sizeof(float);
#if defined(GGML_SYCL_Q4R_FIXTURE)
        if (serial) {
            return fwrite(values.data(), 1, bytes, file) == bytes;
        }
        std::vector<float> expected(values.size());
        if (fread(expected.data(), 1, bytes, file) != bytes) {
            return false;
        }
#else
        if (output.is_open()) {
            return bool(output.write(reinterpret_cast<const char *>(values.data()), bytes));
        }
        if (!input.is_open()) {
            return true;
        }
        std::vector<float> expected(values.size());
        if (!input.read(reinterpret_cast<char *>(expected.data()), bytes)) {
            std::fprintf(stderr, "truncated legacy reference\n");
            return false;
        }
#endif
        size_t mismatches = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            if (std::memcmp(&values[i], &expected[i], sizeof(float)) != 0 && ++mismatches == 1) {
                std::printf("first=%zu got=%a legacy=%a ", i, values[i], expected[i]);
            }
        }
        std::printf("legacy_mismatches=%zu/%zu ", mismatches, values.size());
        exact &= mismatches == 0;  // Collect all shapes, even after a single-bit difference.
        return true;
    }
};

#if defined(GGML_SYCL_Q4R_FIXTURE)
// Query is call 1. Refuse the first execute, then the second (after a write),
// and require a successful recovery on the same backend. Never read a partial destination.
static bool fixture_pass(ggml_backend_t backend,
                         ggml_cgraph *  graph,
                         ggml_tensor *  weight,
                         int            tokens,
                         int            inject,
                         bool           serial) {
    const char * site = "dnnl_gemm";
    ggml_sycl_test_scratchpad_sites_reset();
    if (!q4r::probe.begin(weight, tokens) || !ggml_sycl_test_inject_scratchpad_decline(site, inject)) {
        return false;
    }
    const auto status = ggml_backend_graph_compute(backend, graph);
    // graph_compute can consume the deferred decode barrier. Require a full stream drain as well.
    ggml_backend_synchronize(backend);
    const int      expected         = inject ? inject - 2 : tokens == 1 ? 1 : serial ? 8192 : 4;
    const uint64_t expected_engaged = inject == 2 ? 8192 : expected;
    uint64_t       calls = 0, declined = 0, engaged = 0;
    const bool     counts = ggml_sycl_test_scratchpad_site_counts(site, &calls, &declined, &engaged);
    const bool     ok     = q4r::probe.end(expected, !inject) && q4r_fixture_scratch_ok(backend) && counts &&
                    status == (inject == 3 ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS) &&
                    declined == uint64_t(inject != 0) && engaged == expected_engaged && calls == 1 + declined + engaged;
    ggml_sycl_test_scratchpad_sites_reset();
    std::printf("private T=%d inject=%d status=%d calls=%llu declined=%llu engaged=%llu ok=%d\n", tokens, inject,
                int(status), (unsigned long long) calls, (unsigned long long) declined, (unsigned long long) engaged,
                ok);
    return ok;
}
#endif

static bool run_case(ggml_backend_t   backend,
                     reference_file & reference,
                     int              channels,
                     int              tokens,
                     int              seqs,
                     bool             full_precision,
                     bool             rebind = false) {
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
    // Probe reduction order: adding three 2^-24 products to 1 sequentially loses them all, whereas
    // pairwise addition retains one ULP. All factors are normal halves; the first activation needs rounding.
    if (!full_precision) {
        for (int k = 0; k < 4; ++k) {
            a[k] = ggml_fp32_to_fp16((rebind ? -1.f : 1.f) * (k == 0 ? 1.f : 0x1p-12f));
        }
    }
    ggml_backend_tensor_set(w, a.data(), 0, ggml_nbytes(w));
    const auto replays = ggml_sycl::test_backend_graph_replay_count(backend);
    bool       ok      = true;
    for (int pass = 0; pass < 5 && ok; ++pass) {
        // The explicit F32 case checks dispatch and accumulation only: the build permits oneDNN to
        // downconvert its inputs, so supply exactly half-representable values for that control.
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (int((i * 29 + pass * 43) % 257) - 128) / (full_precision ? 128.f : 79.f);
        }
        if (!full_precision) {
            b[0] = 1.f + 0x1p-12f;
            b[1] = b[2] = b[3] = 0x1p-12f;
        }
        ggml_backend_tensor_set(x, b.data(), 0, ggml_nbytes(x));
        auto start = std::chrono::steady_clock::now();
#if defined(GGML_SYCL_Q4R_FIXTURE)
        const int inject = tokens > 1 && !rebind ? (pass == 1 ? 2 : pass == 2 ? 3 : 0) : 0;
        ok               = fixture_pass(backend, gf, w, tokens, inject, reference.serial);
        if (!ok || inject == 3) {
            continue;
        }
#else
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
#endif
        if (rebind && pass == 0 && ggml_sycl::test_backend_graph_replay_count(backend) != replays) {
            std::fprintf(stderr, "replayed the previous graph after replacement\n");
            ok = false;
        }
        auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        ggml_backend_tensor_get(y, c.data(), 0, ggml_nbytes(y));
        size_t sequential_diff = 0;
        size_t pairwise_diff   = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            float  products[4];
            double ref = 0;
            double mag = 0;
            for (int k = 0; k < 4; ++k) {
                const float  xi   = b[4 * i + k];
                const double term = ggml_fp16_to_fp32(a[4 * ((i / tokens) % channels) + k]) *
                                    double(full_precision ? xi : ggml_fp16_to_fp32(ggml_fp32_to_fp16(xi)));
                products[k] = float(term);
                ref += term;
                mag += std::abs(term);
            }
            const float first = products[0] + products[1];
            sequential_diff += c[i] != (first + products[2]) + products[3];
            pairwise_diff += c[i] != first + (products[2] + products[3]);
            if (!(std::abs(c[i] - ref) <= 4e-7 * mag)) {
                std::fprintf(stderr, "mismatch i=%zu got=%.9g expected=%.9g\n", i, c[i], ref);
                ok = false;
                break;
            }
        }
        ok = reference.compare(c) && ok;
#if defined(GGML_SYCL_Q4R_FIXTURE)
        ok = ok && reference.exact;
#endif
        std::printf("C=%d T=%d S=%d f32=%d pass=%d compute_us=%.1f sequential_diff=%zu pairwise_diff=%zu ok=%d\n",
                    channels, tokens, seqs, full_precision, pass, us, sequential_diff, pairwise_diff, ok);
    }
    if (tokens == 1 && ggml_sycl::test_backend_supports_graphs(backend)) {
        const auto count = ggml_sycl::test_backend_graph_replay_count(backend) - replays;
        std::printf("replays=%llu rebind=%d\n", (unsigned long long) count, rebind);
        ok = ok && (ggml_sycl::test_backend_graphs_disabled(backend) ? count == 0 : count > 0);
    }
    // Keep the old graph and allocations live to rule out accidental address reuse.
#if defined(GGML_SYCL_Q4R_FIXTURE)
    if (ok && !rebind) {
#else
    if (ok && tokens == 1 && !rebind) {
#endif
        ok = run_case(backend, reference, channels, tokens, seqs, full_precision, true);
    }
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(wb);
    ggml_free(graph);
    ggml_free(weights);
    return ok;
}

#if defined(GGML_SYCL_Q4R_FIXTURE)
int main(int argc, char ** argv) {
    const auto setting = [](const char * key, const char * expected) {
        const auto * value = std::getenv(key);
        return value && !std::strcmp(value, expected);
    };
    if (argc != 3 || !setting("ONEAPI_DEVICE_SELECTOR", "level_zero:0") || !setting("GGML_SYCL_DISABLE_GRAPH", "1") ||
        !setting("GGML_SYCL_F16_DOT4", "tiled") || !setting("GGML_SYCL_ZERO_ALLOC_TRACE", "1") ||
        !setting("GGML_SYCL_Q4R_PLACEMENT", "1") || std::getenv("GGML_SYCL_F16_SRC1_PLANE") ||
        std::getenv("GGML_BACKEND_PATH") || std::getenv("LD_PRELOAD") || std::getenv("LD_AUDIT")) {
        return 2;
    }
    const bool     serial = !std::strcmp(argv[1], "--write-serial");
    reference_file reference;
    if (!serial && std::strcmp(argv[1], "--check-tiled")) {
        return 2;
    }
    if (!q4r::probe.configure(serial) || !reference.open(argv[2], serial)) {
        return 1;
    }
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        reference.finish();
        return LLAMA_TEST_EXIT_SKIP;
    }
    // Largest first: the model-free graph has no published plan. Demand must allocate once, at 8 MiB.
    bool ok = ggml_sycl::test_backend_graphs_disabled(backend);
    for (int tokens : { 512, 230, 1 }) {
        ok = ok && run_case(backend, reference, 8192, tokens, 1, false);
    }
    ggml_backend_free(backend);
    return reference.finish() && ok && q4r::clean_teardown() ? 0 : 1;
}
#else
// A single successful batch must not mask fallback on another shape. Include failed timestamps: these
// are submissions too, but not duration samples. The profiler sanitizes commas inside metadata.
static size_t submissions(const std::string & csv, const std::string & prefix) {
    std::istringstream rows(csv);
    std::string        row;
    size_t             count = 0;
    while (std::getline(rows, row)) {
        if (row.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        std::istringstream columns(row);
        std::string        value;
        for (int field = 0; std::getline(columns, value, ','); ++field) {
            if (field == 5 || field == 13) {
                count += std::stoull(value);
            }
        }
    }
    return count;
}

int main(int argc, char ** argv) {
    sycl_test_selector_fallback(argv, "level_zero:1");
    const char *      value  = std::getenv("GGML_SYCL_F16_DOT4");
    const std::string mode   = value ? value : "";
    const bool        legacy = mode.empty() || mode == "0";
    // The legacy baseline does not key rebound buffers. A warmed strided capture must actually replay.
    const char *      direct = std::getenv("GGML_SYCL_DISABLE_GRAPH");
    if ((legacy || mode == "batched") && (!direct || std::strcmp(direct, "1") != 0)) {
        std::fprintf(stderr, "legacy and batched comparisons require GGML_SYCL_DISABLE_GRAPH=1\n");
        return 1;
    }
    // Compare the full PLE batches directly with the grouped capture control, not a scalar approximation.
    const bool     tiled = mode == "tiled";
    const bool     ple   = argc == 3 && ((mode == "capture" && std::strcmp(argv[1], "--write-ple") == 0) ||
                                   (tiled && std::strcmp(argv[1], "--check-ple") == 0));
    reference_file reference;
    if (ple && tiled) {
        reference.input.open(argv[2], std::ios::binary);
    } else if (ple) {
        reference.output.open(argv[2], std::ios::binary);
    } else if (argc == 3 && legacy && std::strcmp(argv[1], "--write-reference") == 0) {
        reference.output.open(argv[2], std::ios::binary);
    } else if (argc == 3 && !legacy && std::strcmp(argv[1], "--check-reference") == 0) {
        reference.input.open(argv[2], std::ios::binary);
    } else if (argc != 1 || legacy) {
        std::fprintf(stderr,
                     "use --write-reference FILE with dot4 unset, then --check-reference FILE with dot4 enabled\n");
        return 1;
    }
    const bool capture = mode == "capture" || tiled;
    if (!reference.output || !reference.input ||
        (capture && !reference.input.is_open() && !reference.output.is_open()) || (tiled && !ple) ||
        (!legacy && mode != "1" && mode != "scalar" && mode != "batched" && !capture)) {
        std::fprintf(stderr, "invalid reference file or GGML_SYCL_F16_DOT4 mode\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        return LLAMA_TEST_EXIT_SKIP;
    }
    bool ok = run_case(backend, reference, 8192, 1, 1, false) && run_case(backend, reference, 10240, 1, 1, false) &&
              run_case(backend, reference, 131, 7, 2, false) && run_case(backend, reference, 131, 7, 1, false) &&
              run_case(backend, reference, 127, 230, 1, false) && run_case(backend, reference, 127, 512, 1, false) &&
              run_case(backend, reference, 17, 3, 1, true);
    if (ple) {
        ok = ok && run_case(backend, reference, 8192, 230, 1, false) &&
             run_case(backend, reference, 8192, 512, 1, false);
    }
    ggml_sycl_kernel_profile_flush(true, "dot4-test");
    const auto csv     = ggml_sycl_kernel_profile_format_csv_for_test();
    const auto decode  = submissions(csv, "mulmat.f16_dot4,");
    const auto prefill = submissions(csv, "mulmat.f16_dot4.pp,");
    const auto batched = submissions(csv, "mulmat.onednn_gemm.batched,mulmat,src0=f16_dot4;");
    const auto loop    = submissions(csv, "mulmat.onednn_gemm.unbatched,");
    std::printf("mode=%s decode=%zu prefill=%zu batched=%zu loop=%zu\n", mode.c_str(), decode, prefill, batched, loop);
    ok = ok && loop && (decode != 0) == (mode == "1" || mode == "scalar") && (prefill != 0) == (mode == "scalar") &&
         (batched != 0) == (mode == "batched" || capture);
    if (capture) {
        // A fallback during recording would issue thousands of legacy calls, even with correct output.
        ok = ok && !ggml_sycl::test_backend_graphs_disabled(backend) &&
             ggml_sycl::test_backend_supports_graphs(backend) && loop == 85 &&
             batched == 23 + (ple ? 2 * 5 * (tiled ? 4 : 1) : 0);
    }
    if (ggml_sycl::test_backend_graphs_disabled(backend)) {
        // Five passes on two decode widths with two bindings each, three PP widths and one F32 control.
        const size_t expected_loop =
            5 * (17 + (legacy ? 2 * (8192 + 10240) : 0) + (legacy || mode == "1" ? 131 + 127 + 127 : 0));
        ok = ok && loop == expected_loop && decode == (mode == "1" || mode == "scalar" ? 20u : 0u) &&
             prefill == (mode == "scalar" ? 15u : 0u) && batched == (mode == "batched" ? 35u : 0u);
    }
    if (reference.output.is_open()) {
        reference.output.close();
        ok = ok && bool(reference.output);
    }
    if (reference.input.is_open()) {
        ok = ok && reference.exact && reference.input.peek() == EOF && !reference.input.bad();
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
#endif

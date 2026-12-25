// Device test of a Q4_0 weight whose f16 copy does not fit the planned oneDNN PP pair (llama.cpp-wr5u): the product
// runs in chunks of output rows through the pair. The shape is a draft model's fc, K=33280 by N=6656, stored SOA, whose
// f16 copy is 422.5 MiB, against planned halves of 253.5 MiB of weights and 39936 bytes by 512 rows of activations:
// two chunks of 3328 rows, 307 activation rows a GEMM. It loads no model, so the planned halves are given by
// ggml_sycl::test_set_chunked_f16_pair; the figures a load plans are covered by the host test-zone-sizing.
//
// 9, 180 and 512 rows: below oneDNN's batch floor, inside one activation group, and two groups. A second weight of
// N=6000 has a short last chunk: 3008 rows and 2992.
//
// The process loads no model, so nothing is planned: the pair is a stand-in, and GGML_SYCL_ONEDNN_GRAPH_ZONE_MB=0
// drops the 64 MiB floor the zone keeps for oneDNN Graph attention, which would leave a pair bound of 192 MiB, below
// this pair. No attention runs here. The first case is the largest request, so the reserve holds it for all the others.
//
// The activations are exact in f16 and about the worst an 8-bit quantization can be given: in every block of 32 one
// spike of 127 sets the block's scale to 1, and the other 31 values are halfway between two 8-bit steps. The host
// computes each output twice, with the activations as they are and with ggml's Q8_0 round trip of them, and checks
// that the tolerance fails the second, so a product computed from 8-bit activations cannot pass. Rows are PATTERNS
// patterns times a scale, so the reference costs PATTERNS rows, whatever the row count. The weight is read back through
// ggml's own Q4_0 dequantisation.
//
// The route is read from the backend's route trace: a product run in chunks has one line after the chunked-f16 line,
// its own "dispatched-unified". Two cases decline the route (a forced decline at the second chunk, and 3-D
// activations): a kernel that needs no dense copy of the weight computes all of dst.
//
// GPU work runs only from the lead session, one binary at a time:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-q4-0-chunked-f16-backend
//
// Exit 0: every case passed. Exit 1: a case failed. Exit 77: no usable SYCL GPU.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

constexpr int64_t K        = 33280;
constexpr int64_t N        = 6656;
constexpr int64_t N_SHORT  = 6000;
constexpr int64_t MAX_ROWS = 512;
constexpr int     PATTERNS = 8;
constexpr int     BLOCK    = 32;

// The largest error of an output of an activation row of scale 1. The f16 route's own error, mostly the rounding of the
// weight to f16, is below half of this; the 8-bit error of one output is about 50.
constexpr float TOLERANCE = 8.0f;

constexpr size_t PAIR_WEIGHTS_BYTES     = 265814016;  // 253.5 MiB
constexpr size_t PAIR_ACTIVATIONS_BYTES = size_t{ 39936 } * 512;

// Holds what stderr receives between construction and finish(), which puts stderr back, echoes the text to it and
// returns it. The backend prints its route trace with fprintf(stderr), not through the ggml log callback.
struct stderr_capture {
    std::FILE * file  = nullptr;
    int         saved = -1;

    stderr_capture() {
        std::fflush(stderr);
        file  = std::tmpfile();
        saved = dup(STDERR_FILENO);
        if (file && saved >= 0) {
            dup2(fileno(file), STDERR_FILENO);
        }
    }

    bool capturing() const { return file && saved >= 0; }

    std::string finish() {
        std::string text;
        std::fflush(stderr);
        if (saved >= 0) {
            dup2(saved, STDERR_FILENO);
            close(saved);
            saved = -1;
        }
        if (file) {
            std::rewind(file);
            char   buf[4096];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof(buf), file)) > 0) {
                text.append(buf, n);
            }
            std::fclose(file);
            file = nullptr;
        }
        std::fputs(text.c_str(), stderr);
        return text;
    }

    ~stderr_capture() {
        if (file || saved >= 0) {
            finish();
        }
    }

    stderr_capture(const stderr_capture &)             = delete;
    stderr_capture & operator=(const stderr_capture &) = delete;
};

// Row m of activation plane p is pattern (m % PATTERNS) times row_scale(m, p).
float row_scale(int64_t m, int64_t plane) {
    constexpr float scales[] = { 1.0f, -1.0f, 2.0f };
    return scales[(m + plane) % 3];
}

std::vector<float> make_patterns() {
    std::vector<float>                 patterns(static_cast<size_t>(PATTERNS * K));
    std::mt19937                       rng(32);
    std::uniform_int_distribution<int> half(-4, 3);
    std::uniform_int_distribution<int> spike(0, BLOCK - 1);
    for (size_t b = 0; b < patterns.size(); b += BLOCK) {
        for (int i = 0; i < BLOCK; ++i) {
            patterns[b + i] = static_cast<float>(half(rng)) + 0.5f;
        }
        patterns[b + spike(rng)] = 127.0f;
    }
    return patterns;
}

std::vector<float> make_activations(const std::vector<float> & patterns, int64_t rows, int64_t planes) {
    std::vector<float> dense(static_cast<size_t>(rows * planes * K));
    for (int64_t p = 0; p < planes; ++p) {
        for (int64_t m = 0; m < rows; ++m) {
            const float * from = patterns.data() + (m % PATTERNS) * K;
            float *       to   = dense.data() + (p * rows + m) * K;
            const float   s    = row_scale(m, p);
            for (int64_t k = 0; k < K; ++k) {
                to[k] = s * from[k];
            }
        }
    }
    return dense;
}

// PATTERNS x n, row major: the outputs of each pattern, and of its Q8_0 round trip.
struct references {
    std::vector<double> exact;
    std::vector<double> q8;
};

// Quantizes a weight of `rows_n` rows row by row into `blocks`, and builds its references.
references build_weight(const std::vector<float> & patterns, int64_t rows_n, std::vector<uint8_t> & blocks) {
    constexpr int        LANES = 2 * PATTERNS;
    std::vector<float>   x(static_cast<size_t>(LANES * K));
    std::vector<float>   back(static_cast<size_t>(K));
    std::vector<uint8_t> q8_row(ggml_row_size(GGML_TYPE_Q8_0, K));
    for (int p = 0; p < PATTERNS; ++p) {
        const float * pattern = patterns.data() + p * K;
        ggml_quantize_chunk(GGML_TYPE_Q8_0, pattern, q8_row.data(), 0, 1, K, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q8_row.data(), back.data(), K);
        for (int64_t k = 0; k < K; ++k) {
            x[static_cast<size_t>(k * LANES + p)]            = pattern[k];
            x[static_cast<size_t>(k * LANES + PATTERNS + p)] = back[static_cast<size_t>(k)];
        }
    }

    const size_t                          row_bytes = ggml_row_size(GGML_TYPE_Q4_0, K);
    std::mt19937                          rng(31);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float>                    row(static_cast<size_t>(K));
    references                            ref;
    blocks.resize(row_bytes * static_cast<size_t>(rows_n));
    ref.exact.resize(static_cast<size_t>(PATTERNS * rows_n));
    ref.q8.resize(static_cast<size_t>(PATTERNS * rows_n));
    for (int64_t n = 0; n < rows_n; ++n) {
        for (float & v : row) {
            v = value(rng);
        }
        uint8_t * dst = blocks.data() + static_cast<size_t>(n) * row_bytes;
        ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), dst, 0, 1, K, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(dst, row.data(), K);
        double sum[LANES] = {};
        for (int64_t k = 0; k < K; ++k) {
            const double  w  = row[static_cast<size_t>(k)];
            const float * xk = x.data() + k * LANES;
            for (int lane = 0; lane < LANES; ++lane) {
                sum[lane] += w * xk[lane];
            }
        }
        for (int p = 0; p < PATTERNS; ++p) {
            ref.exact[static_cast<size_t>(p * rows_n + n)] = sum[p];
            ref.q8[static_cast<size_t>(p * rows_n + n)]    = sum[PATTERNS + p];
        }
    }
    return ref;
}

enum class expect {
    CHUNKED,         // runs in chunks through the pair, and nothing else touches dst
    FORCED_DECLINE,  // declines at the second chunk
    REFUSED,         // declines before the first
};

// A weight under test, the chunks the stand-in pair gives it, and its references.
struct weight_under_test {
    const char *          name;
    int64_t               n;
    int64_t               rows_per_chunk;
    ggml_tensor *         tensor = nullptr;
    ggml_backend_buffer_t buf    = nullptr;
    references            ref;
};

struct test_case {
    int64_t rows;
    int64_t planes;
    expect  route;
    bool    warns;        // the first decline of the process
    bool    short_chunk;  // the weight whose last chunk is short
};

// The lines of `trace` from `from` on that report a decision about the weight `name`.
std::vector<std::string> route_lines(const std::string & trace, size_t from, const std::string & name) {
    std::vector<std::string> lines;
    while (from < trace.size()) {
        size_t end = trace.find('\n', from);
        if (end == std::string::npos) {
            end = trace.size();
        }
        const std::string line = trace.substr(from, end - from);
        if (line.find("[MUL-MAT-ROUTE]") != std::string::npos && line.find("src0=" + name + " ") != std::string::npos) {
            lines.push_back(line);
        }
        from = end + 1;
    }
    return lines;
}

// Empty when the trace is the one the case expects.
std::string check_route(const std::string & trace, const test_case & c, const weight_under_test & w) {
    const std::string chunked = std::string("[MUL-MAT-ROUTE] chunked-f16 src0=") + w.name;
    const size_t      at      = trace.find(chunked);
    if (c.route == expect::CHUNKED) {
        const std::string want = chunked + " M=" + std::to_string(c.rows) + " K=33280 N=" + std::to_string(w.n) +
                                 " chunks=2 rows_per_chunk=" + std::to_string(w.rows_per_chunk) +
                                 " act_rows=" + std::to_string(std::min<int64_t>(c.rows, 307)) + " layout=soa";
        const size_t line = trace.find(want);
        if (line == std::string::npos) {
            return "no route line \"" + want + "\"";
        }
        // the chunked-f16 line itself is the first of these
        const std::vector<std::string> after = route_lines(trace, line, w.name);
        if (after.size() != 2 || after[1].find("[MUL-MAT-ROUTE] dispatched-unified ") == std::string::npos) {
            std::string got = "expected one dispatched-unified line after the chunked-f16 line, got:";
            for (size_t i = 1; i < after.size(); ++i) {
                got += "\n  " + after[i];
            }
            return got;
        }
        return "";
    }
    if ((c.route == expect::FORCED_DECLINE) != (at != std::string::npos)) {
        return c.route == expect::FORCED_DECLINE ? "the chunked route was not reached" :
                                                   "3-D activations ran in chunks";
    }
    // "unified idx=" is the line of the f16 route that draws a dense copy of the whole weight
    if (trace.find("[MUL-MAT-ROUTE] unified idx=") != std::string::npos) {
        return "a dense f16 copy of the weight was drawn";
    }
    if (trace.find("[MUL-MAT-ROUTE] dispatched-unified ") == std::string::npos) {
        return "no dispatched-unified line";
    }
    if (c.warns &&
        trace.find("the chunked f16 product of fc.weight declined (forced by a test)") == std::string::npos) {
        return "no warning that names the op and the reason";
    }
    return "";
}

void run_case(ggml_backend_t             backend,
              const weight_under_test &  w,
              const std::vector<float> & patterns,
              const test_case &          c) {
    ggml_tensor *      weight = w.tensor;
    const references & ref    = w.ref;
    const int64_t      n_out  = w.n;
    const std::string  label  = std::string(w.name) + " rows=" + std::to_string(c.rows) +
                              " planes=" + std::to_string(c.planes) +
                              (c.route == expect::CHUNKED        ? " chunked" :
                               c.route == expect::FORCED_DECLINE ? " forced-decline" :
                                                                   " refused");
    const auto fail = [&label](const std::string & what) {
        std::printf("FAIL [%s]: %s\n", label.c_str(), what.c_str());
        ++g_failures;
    };

    ggml_init_params params = {
        /*.mem_size   =*/1 << 20,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fail("ggml_init failed");
        return;
    }
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, c.rows, c.planes);
    ggml_set_name(input, "q4_input");
    ggml_tensor * out = ggml_mul_mat(ctx, weight, input);
    ggml_set_name(out, "q4_out");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fail("buffer allocation for the op tensors failed");
        ggml_free(ctx);
        return;
    }
    const auto done = [&] {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    const std::vector<float> dense = make_activations(patterns, c.rows, c.planes);
    ggml_backend_tensor_set(input, dense.data(), 0, dense.size() * sizeof(float));
    // The buffer can be the one an earlier case's outputs were in: columns nothing writes must not pass on those.
    std::vector<float> got(static_cast<size_t>(c.rows * c.planes * n_out), NAN);
    ggml_backend_tensor_set(out, got.data(), 0, got.size() * sizeof(float));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_sycl::test_set_chunked_f16_decline_at_chunk(c.route == expect::FORCED_DECLINE ? 1 : -1);
    stderr_capture capture;
    if (!capture.capturing()) {
        fail("stderr capture failed (tmpfile or dup), so the route check has no trace");
        done();
        return;
    }
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    const std::string trace = capture.finish();
    ggml_sycl::test_set_chunked_f16_decline_at_chunk(-1);
    if (status != GGML_STATUS_SUCCESS) {
        fail("graph compute failed");
        done();
        return;
    }
    const std::string route_error = check_route(trace, c, w);
    if (!route_error.empty()) {
        fail(route_error);
    }

    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    // A declined product is computed by a kernel that may round the activations to 8 bits, as the CPU backend does.
    double decline_bound = 0.0;
    for (size_t i = 0; i < ref.exact.size(); ++i) {
        // twice the largest 8-bit error of any output (the second 2 is the largest row scale)
        decline_bound = std::max(decline_bound, 2.0 * 2.0 * std::fabs(ref.q8[i] - ref.exact[i]));
    }
    size_t violations    = 0;
    size_t first         = 0;
    size_t q8_would_fail = 0;
    double max_diff      = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const int64_t n     = static_cast<int64_t>(i) % n_out;
        const int64_t m     = static_cast<int64_t>(i) / n_out % c.rows;
        const int64_t plane = static_cast<int64_t>(i) / n_out / c.rows;
        const size_t  at    = static_cast<size_t>((m % PATTERNS) * n_out + n);
        const double  s     = row_scale(m, plane);
        const double  tol   = TOLERANCE * std::fabs(s);
        const double  diff  = std::fabs(got[i] - s * ref.exact[at]);
        q8_would_fail += std::fabs(s * (ref.q8[at] - ref.exact[at])) > tol;
        if (!(diff <= (c.route == expect::CHUNKED ? tol : decline_bound))) {
            if (violations++ == 0) {
                first = i;
            }
        }
        if (std::isfinite(diff)) {
            max_diff = std::max(max_diff, diff);
        }
    }
    if (q8_would_fail <= got.size() / 2) {
        fail("the tolerance cannot tell 8-bit activations from exact ones: only " + std::to_string(q8_would_fail) +
             " of " + std::to_string(got.size()) + " 8-bit references are outside it");
    }
    if (violations != 0) {
        fail(std::to_string(violations) + " of " + std::to_string(got.size()) +
             " outputs do not match the reference, the first at row " + std::to_string(first / n_out) + " column " +
             std::to_string(first % n_out) + ", max_diff=" + std::to_string(max_diff));
    } else if (route_error.empty()) {
        std::printf("OK   [%s] max_diff=%.3e, 8-bit activations would miss %zu of %zu\n", label.c_str(), max_diff,
                    q8_would_fail, got.size());
    }
    done();
}

}  // namespace

int main(int, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");

    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT", "100000", 1);
    setenv("GGML_SYCL_ONEDNN_GRAPH_ZONE_MB", "0", 1);

    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_sycl::test_set_chunked_f16_pair(PAIR_WEIGHTS_BYTES, PAIR_ACTIVATIONS_BYTES);

    ggml_init_params params = {
        /*.mem_size   =*/1 << 20,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context *    ctx       = ggml_init(params);
    weight_under_test weights[] = {
        { "fc.weight",       N,       3328 },
        { "fc_short.weight", N_SHORT, 3008 },
    };
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    for (weight_under_test & w : weights) {
        w.tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, w.n);
        ggml_set_name(w.tensor, w.name);
        w.buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, w.tensor));
        if (!w.buf) {
            std::printf("FAIL: weight buffer allocation failed\n");
            return 1;
        }
        ggml_backend_buffer_set_usage(w.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(w.buf, w.tensor, ggml_backend_buffer_get_base(w.buf));
    }

    const std::vector<float> patterns = make_patterns();
    bool                     all_soa  = true;
    for (weight_under_test & w : weights) {
        std::vector<uint8_t> blocks;
        w.ref = build_weight(patterns, w.n, blocks);
        ggml_backend_tensor_set(w.tensor, blocks.data(), 0, blocks.size());
        ggml_backend_synchronize(backend);
        const ggml_sycl::test_tensor_layout_records rec = ggml_sycl::test_get_tensor_layout_records(w.tensor);
        if (!rec.has_extra || rec.own_range_layout != GGML_LAYOUT_SOA) {
            std::printf("FAIL: %s is stored %s, not SOA: the cases would not run on the layout they mean to test\n",
                        w.name, ggml_sycl::test_layout_name(rec.own_range_layout));
            ++g_failures;
            all_soa = false;
        }
    }
    if (all_soa) {
        const test_case cases[] = {
            { MAX_ROWS, 1, expect::CHUNKED,        false, false },
            { 9,        1, expect::CHUNKED,        false, false },
            { 180,      1, expect::CHUNKED,        false, false },
            { MAX_ROWS, 1, expect::CHUNKED,        false, true  },
            // the process's first decline, so the one that warns
            { 180,      1, expect::FORCED_DECLINE, true,  false },
            { MAX_ROWS, 1, expect::FORCED_DECLINE, false, false },
            { 180,      2, expect::REFUSED,        false, false },
        };
        for (const test_case & c : cases) {
            run_case(backend, weights[c.short_chunk ? 1 : 0], patterns, c);
        }
    }

    for (weight_under_test & w : weights) {
        ggml_backend_buffer_free(w.buf);
    }
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: a Q4_0 product in chunks through the planned oneDNN PP pair\n");
    return 0;
}

// Device test of a Q4_0 weight whose f16 copy does not fit the planned oneDNN PP pair (llama.cpp-wr5u): the product
// runs in chunks of output rows through the pair. The shape is a draft model's fc, K=33280 by N=6656, stored SOA, whose
// f16 copy is 422.5 MiB, against planned halves of 253.5 MiB of weights and 39936 bytes by 512 rows of activations:
// two chunks of 3328 rows, 307 activation rows a GEMM. It loads no model, so the planned halves are given by
// ggml_sycl::test_set_chunked_f16_pair; the figures a load plans are covered by the host test-zone-sizing.
//
// 9, 180 and 512 rows: below oneDNN's batch floor, inside one activation group, and two groups. Each activation row has
// 256 nonzeros at its own places, so the host reference, built from ggml's own Q4_0 dequantisation of the bytes that
// were set, costs no more than that many multiplies an output. The route is read from the backend's route trace.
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
constexpr int64_t MAX_ROWS = 512;
constexpr int     NONZEROS = 256;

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

// The activation rows, and the places of each row's nonzeros.
struct activations {
    std::vector<float>   dense;  // MAX_ROWS x K
    std::vector<int32_t> at;     // MAX_ROWS x NONZEROS
};

activations make_activations() {
    activations act;
    act.dense.assign(static_cast<size_t>(MAX_ROWS * K), 0.0f);
    act.at.resize(static_cast<size_t>(MAX_ROWS * NONZEROS));
    std::mt19937                           rng(32);
    std::uniform_real_distribution<float>  value(-1.0f, 1.0f);
    std::uniform_int_distribution<int64_t> place(0, K / NONZEROS - 1);
    for (int64_t m = 0; m < MAX_ROWS; ++m) {
        for (int i = 0; i < NONZEROS; ++i) {
            // one in each stretch of K / NONZEROS elements, so the places are distinct and cover the row
            const int64_t k                               = i * (K / NONZEROS) + place(rng);
            act.at[static_cast<size_t>(m * NONZEROS + i)] = static_cast<int32_t>(k);
            act.dense[static_cast<size_t>(m * K + k)]     = value(rng);
        }
    }
    return act;
}

// Quantizes the weight row by row into `blocks`, and leaves in ref[m][n] the product of weight row n with activation
// row m, the weight read back through ggml's own dequantisation.
void build_weight(const activations & act, std::vector<uint8_t> & blocks, std::vector<float> & ref) {
    const size_t                          row_bytes = ggml_row_size(GGML_TYPE_Q4_0, K);
    std::mt19937                          rng(31);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float>                    row(static_cast<size_t>(K));
    blocks.resize(row_bytes * static_cast<size_t>(N));
    ref.assign(static_cast<size_t>(MAX_ROWS * N), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (float & v : row) {
            v = value(rng);
        }
        uint8_t * dst = blocks.data() + static_cast<size_t>(n) * row_bytes;
        ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), dst, 0, 1, K, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(dst, row.data(), K);
        for (int64_t m = 0; m < MAX_ROWS; ++m) {
            double sum = 0.0;
            for (int i = 0; i < NONZEROS; ++i) {
                const size_t k = static_cast<size_t>(act.at[static_cast<size_t>(m * NONZEROS + i)]);
                sum += static_cast<double>(row[k]) * static_cast<double>(act.dense[static_cast<size_t>(m * K) + k]);
            }
            ref[static_cast<size_t>(m * N + n)] = static_cast<float>(sum);
        }
    }
}

void run_case(ggml_backend_t             backend,
              ggml_tensor *              weight,
              const activations &        act,
              const std::vector<float> & ref,
              int64_t                    rows) {
    const std::string label = "rows=" + std::to_string(rows);
    const auto        fail  = [&label](const std::string & what) {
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
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, rows);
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

    ggml_backend_tensor_set(input, act.dense.data(), 0, static_cast<size_t>(rows * K) * sizeof(float));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    stderr_capture capture;
    if (!capture.capturing()) {
        fail("stderr capture failed (tmpfile or dup), so the route check has no trace");
        done();
        return;
    }
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    const std::string trace = capture.finish();
    if (status != GGML_STATUS_SUCCESS) {
        fail("graph compute failed");
        done();
        return;
    }
    const std::string want =
        "[MUL-MAT-ROUTE] chunked-f16 src0=fc.weight M=" + std::to_string(rows) +
        " K=33280 N=6656 chunks=2 rows_per_chunk=3328 act_rows=" + std::to_string(std::min<int64_t>(rows, 307)) +
        " layout=soa";
    if (trace.find(want) == std::string::npos) {
        fail("no route line \"" + want + "\"");
        done();
        return;
    }

    std::vector<float> got(static_cast<size_t>(rows * N));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    size_t violations = 0;
    size_t first      = 0;
    float  max_diff   = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - ref[i]);
        if (!(diff <= 5e-2f + 1e-2f * std::fabs(ref[i]))) {
            if (violations++ == 0) {
                first = i;
            }
        }
        if (std::isfinite(diff)) {
            max_diff = std::max(max_diff, diff);
        }
    }
    if (violations != 0) {
        fail(std::to_string(violations) + " of " + std::to_string(got.size()) +
             " outputs do not match the reference, the first at row " + std::to_string(first / N) + " column " +
             std::to_string(first % N) + ", max_diff=" + std::to_string(max_diff));
    } else {
        std::printf("OK   [%s] max_diff=%.3e\n", label.c_str(), max_diff);
    }
    done();
}

}  // namespace

int main(int, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");

    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT", "100000", 1);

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
    ggml_context * ctx    = ggml_init(params);
    ggml_tensor *  weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
    ggml_set_name(weight, "fc.weight");
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, weight));
    if (!buf) {
        std::printf("FAIL: weight buffer allocation failed\n");
        return 1;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_alloc(buf, weight, ggml_backend_buffer_get_base(buf));

    const activations    act = make_activations();
    std::vector<uint8_t> blocks;
    std::vector<float>   ref;
    build_weight(act, blocks, ref);
    ggml_backend_tensor_set(weight, blocks.data(), 0, blocks.size());
    ggml_backend_synchronize(backend);

    const ggml_sycl::test_tensor_layout_records rec = ggml_sycl::test_get_tensor_layout_records(weight);
    if (!rec.has_extra || rec.own_range_layout != GGML_LAYOUT_SOA) {
        std::printf("FAIL: the weight is stored %s, not SOA: the cases would not run on the layout they mean to test\n",
                    ggml_sycl::test_layout_name(rec.own_range_layout));
        ++g_failures;
    } else {
        for (const int64_t rows : { int64_t{ 9 }, int64_t{ 180 }, MAX_ROWS }) {
            run_case(backend, weight, act, ref, rows);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: a Q4_0 product in chunks through the planned oneDNN PP pair\n");
    return 0;
}

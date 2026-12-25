// Backend test of which kernel runs a MUL_MAT of a few rows over a Q4_0 weight (llama.cpp-612r). A weight stored SOA
// runs 2 rows up to the bound on MMVQ_SOA, one kernel for each row, ahead of the unified arm. The bound is 8, or
// GGML_SYCL_Q4_0_MMVQ_MAX_ROWS. A weight stored COALESCED does not take that route.
//
// The layout decides, not the row width, so four weights are multiplied:
//   K=6656  attn_q.weight   not a multiple of 1024, so it cannot be coalesced and is stored SOA
//   K=11008 attn_q.weight   stored SOA, and not a multiple of 512 either
//   K=4096  attn_q.weight   the control, stored coalesced
//   K=4096  output.weight   the same width stored SOA, which takes the SOA route
//
// Each product is compared with a host reference built from ggml's own Q4_0 dequantisation of the bytes that were
// set, with the activations as the kernel that ran reads them (F16, or reference_mul_mat_q8). The kernel that ran is
// read from the backend's route trace: its dispatched-* stage is printed after the kernel ran, and its resolved=
// field is the layout the weight is in.
//
// GPU work runs only from the lead session, one binary at a time:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-q4-0-few-rows-backend
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 GGML_SYCL_Q4_0_MMVQ_MAX_ROWS=15 ./build/bin/test-sycl-q4-0-few-rows-backend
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

constexpr int64_t QK = 32;  // elements of one Q4_0 and one Q8_1 block

std::vector<float> make_values(size_t n, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    out(n);
    for (float & v : out) {
        v = dist(rng);
    }
    return out;
}

// out[m][n] = sum_k(w[n][k] * x[m][k])
std::vector<float> reference_mul_mat(const std::vector<float> & w,
                                     const std::vector<float> & x,
                                     int64_t                    ncols,
                                     int64_t                    rows,
                                     int64_t                    batch) {
    std::vector<float> out(static_cast<size_t>(rows * batch));
    for (int64_t m = 0; m < batch; ++m) {
        for (int64_t n = 0; n < rows; ++n) {
            double sum = 0.0;
            for (int64_t k = 0; k < ncols; ++k) {
                sum += static_cast<double>(w[static_cast<size_t>(n * ncols + k)]) *
                       static_cast<double>(x[static_cast<size_t>(m * ncols + k)]);
            }
            out[static_cast<size_t>(m * rows + n)] = static_cast<float>(sum);
        }
    }
    return out;
}

// The reference of the kernels that read the activations in 8 bits (MMVQ and MMQ). Each block of 32 activations is
// stored as 8-bit values x8, a scale d8 = amax / 127 and the sum s of the EXACT activations, d8 and s in fp16. For
// each weight block a kernel computes d4 * (d8 * sum(q * x8) - 8 * s), q being the stored quants 0..15. With
// w = d4 * (q - 8) that is the product of w and d8 * x8, plus 8 * d4 * (d8 * sum(x8) - s) for each block: the rounding
// of the activations enters the first term, and s, which was not rounded to 8 bits, brings it in once more.
std::vector<float> reference_mul_mat_q8(const std::vector<float> &   w,
                                        const std::vector<uint8_t> & blocks,
                                        const std::vector<float> &   x,
                                        int64_t                      ncols,
                                        int64_t                      rows,
                                        int64_t                      batch) {
    const int64_t      blocks_per_row = ncols / QK;
    std::vector<float> xq(x.size(), 0.0f);                                            // d8 * x8
    std::vector<float> sum_error(static_cast<size_t>(batch * blocks_per_row), 0.0f);  // d8 * sum(x8) - s
    for (size_t at = 0; at + QK <= x.size(); at += QK) {
        float amax = 0.0f;
        float sum  = 0.0f;
        for (int64_t j = 0; j < QK; ++j) {
            amax = std::max(amax, std::fabs(x[at + j]));
            sum += x[at + j];
        }
        if (amax == 0.0f) {
            continue;
        }
        const float d       = amax / 127.0f;
        const float d8      = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        int         sum_of8 = 0;
        for (int64_t j = 0; j < QK; ++j) {
            const float x8 = std::round(x[at + j] / d);
            xq[at + j]     = x8 * d8;
            sum_of8 += static_cast<int>(x8);
        }
        sum_error[at / QK] = d8 * static_cast<float>(sum_of8) - ggml_fp16_to_fp32(ggml_fp32_to_fp16(sum));
    }

    std::vector<float> out        = reference_mul_mat(w, xq, ncols, rows, batch);
    const size_t       block_size = ggml_type_size(GGML_TYPE_Q4_0);
    for (int64_t n = 0; n < rows; ++n) {
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            ggml_fp16_t stored;  // a Q4_0 block starts with its scale
            std::memcpy(&stored, blocks.data() + static_cast<size_t>(n * blocks_per_row + b) * block_size,
                        sizeof(stored));
            const float d4 = ggml_fp16_to_fp32(stored);
            for (int64_t m = 0; m < batch; ++m) {
                out[static_cast<size_t>(m * rows + n)] +=
                    8.0f * d4 * sum_error[static_cast<size_t>(m * blocks_per_row + b)];
            }
        }
    }
    return out;
}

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

// The line of the trace that reports the kernel which ran the op named q4_out, empty when there is none.
std::string dispatched_line(const std::string & trace) {
    for (size_t at = 0; at < trace.size();) {
        size_t end             = trace.find('\n', at);
        end                    = end == std::string::npos ? trace.size() : end;
        const std::string line = trace.substr(at, end - at);
        at                     = end + 1;
        if (line.find("[MUL-MAT-ROUTE] dispatched-") != std::string::npos &&
            line.find(" dst=q4_out ") != std::string::npos) {
            return line;
        }
    }
    return std::string();
}

struct weight_case {
    const char *     name;
    int64_t          ncols;
    int64_t          rows;
    ggml_layout_mode stored;
};

// The contexts and buffers of one case.
struct fixture {
    ggml_context *        ctx        = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_backend_buffer_t other_buf  = nullptr;

    fixture() {
        ggml_init_params params = {
            /*.mem_size   =*/1 << 20,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
    }

    ~fixture() {
        if (weight_buf) {
            ggml_backend_buffer_free(weight_buf);
        }
        if (other_buf) {
            ggml_backend_buffer_free(other_buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    fixture(const fixture &)             = delete;
    fixture & operator=(const fixture &) = delete;
};

void run_case(ggml_backend_t backend, const weight_case & w, int64_t batch, int64_t bound) {
    const std::string label = std::string(w.name) + " k=" + std::to_string(w.ncols) + " n=" + std::to_string(w.rows) +
                              " rows=" + std::to_string(batch);
    const auto fail = [&label](const std::string & what) {
        std::printf("FAIL [%s]: %s\n", label.c_str(), what.c_str());
        ++g_failures;
    };

    fixture fx;
    if (!fx.ctx) {
        fail("ggml_init failed");
        return;
    }
    ggml_tensor * weight = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_Q4_0, w.ncols, w.rows);
    ggml_set_name(weight, w.name);
    ggml_tensor * input = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, w.ncols, batch);
    ggml_set_name(input, "q4_input");
    ggml_tensor * out = ggml_mul_mat(fx.ctx, weight, input);
    ggml_set_name(out, "q4_out");

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    fx.weight_buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, weight));
    if (!fx.weight_buf) {
        fail("weight buffer allocation failed");
        return;
    }
    ggml_backend_buffer_set_usage(fx.weight_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_alloc(fx.weight_buf, weight, ggml_backend_buffer_get_base(fx.weight_buf));
    fx.other_buf = ggml_backend_alloc_ctx_tensors(fx.ctx, backend);
    if (!fx.other_buf) {
        fail("buffer allocation for the op tensors failed");
        return;
    }

    const std::vector<float> source = make_values(static_cast<size_t>(w.ncols * w.rows), 31);
    std::vector<uint8_t>     blocks(ggml_nbytes(weight));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, source.data(), blocks.data(), 0, w.rows, w.ncols, nullptr);
    std::vector<float> dense(source.size());
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(blocks.data(), dense.data(), w.ncols * w.rows);
    ggml_backend_tensor_set(weight, blocks.data(), 0, blocks.size());
    ggml_backend_synchronize(backend);

    const ggml_sycl::test_tensor_layout_records rec = ggml_sycl::test_get_tensor_layout_records(weight);
    if (!rec.has_extra || rec.own_range_layout != w.stored) {
        fail(std::string("the weight is stored ") + ggml_sycl::test_layout_name(rec.own_range_layout) + ", not " +
             ggml_sycl::test_layout_name(w.stored) + ": the case did not run on the layout it means to test");
        return;
    }

    const std::vector<float> act = make_values(static_cast<size_t>(w.ncols * batch), 32);
    ggml_backend_tensor_set(input, act.data(), 0, act.size() * sizeof(float));
    ggml_cgraph * graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(graph, out);
    stderr_capture capture;
    if (!capture.capturing()) {
        fail("stderr capture failed (tmpfile or dup), so the route check has no trace");
        return;
    }
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    const std::string line = dispatched_line(capture.finish());
    if (status != GGML_STATUS_SUCCESS) {
        fail("graph compute failed");
        return;
    }
    if (line.empty()) {
        fail("no dispatched-* route line names the kernel that ran");
        return;
    }

    const bool unified  = line.find("] dispatched-unified ") != std::string::npos;
    const bool mmvq_soa = !unified && line.find(" kernel=MMVQ_SOA ") != std::string::npos;
    const bool want_soa = w.stored == GGML_LAYOUT_SOA && batch <= bound;
    if (mmvq_soa != want_soa) {
        fail(std::string(want_soa ? "MMVQ_SOA did not run: " : "MMVQ_SOA ran: ") + line);
        return;
    }
    const std::string resolved = std::string(" resolved=") + ggml_sycl::test_layout_name(w.stored);
    if (line.find(resolved) == std::string::npos) {
        fail("the route line does not report" + resolved + ": " + line);
        return;
    }
    if (w.stored == GGML_LAYOUT_COALESCED && batch <= 8 && line.find(" kernel=MMVQ_COALESCED ") == std::string::npos) {
        fail("MMVQ_COALESCED did not run: " + line);
        return;
    }

    // The unified arm reads the activations in F16, within its looser tolerance of the F32 product. Every other kernel
    // these products meet reads them in 8 bits.
    const float              rel  = unified ? 1e-2f : 1e-3f;
    const float              abs_ = unified ? 5e-2f : 1e-2f;
    const std::vector<float> ref  = unified ? reference_mul_mat(dense, act, w.ncols, w.rows, batch) :
                                              reference_mul_mat_q8(dense, blocks, act, w.ncols, w.rows, batch);
    std::vector<float>       got(ref.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    size_t violations = 0;
    float  max_diff   = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - ref[i]);
        if (!(diff <= abs_ + rel * std::fabs(ref[i]))) {
            ++violations;
        }
        if (std::isfinite(diff)) {
            max_diff = std::max(max_diff, diff);
        }
    }
    if (violations != 0) {
        fail(std::to_string(violations) + " of " + std::to_string(got.size()) +
             " outputs do not match the reference, max_diff=" + std::to_string(max_diff));
        return;
    }
    std::printf("OK   [%s] %s max_diff=%.3e\n", label.c_str(),
                mmvq_soa ? "mmvq_soa" :
                unified  ? "unified" :
                           "other",
                max_diff);
}

}  // namespace

int main(int, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");

    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT", "100000", 1);

    int64_t      bound = 8;
    const char * env   = std::getenv("GGML_SYCL_Q4_0_MMVQ_MAX_ROWS");
    if (env) {
        bound = std::atoll(env);
    }

    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    std::printf("bound=%lld rows\n", static_cast<long long>(bound));

    const weight_case weights[] = {
        { "blk.0.attn_q.weight", 6656,  133, GGML_LAYOUT_SOA       },
        { "blk.0.attn_q.weight", 11008, 128, GGML_LAYOUT_SOA       },
        { "blk.0.attn_q.weight", 4096,  128, GGML_LAYOUT_COALESCED },
        { "output.weight",       4096,  128, GGML_LAYOUT_SOA       },
    };
    const int64_t batches[] = { 2, 3, 4, 8, 9, 15, 16 };
    for (const weight_case & w : weights) {
        for (const int64_t batch : batches) {
            run_case(backend, w, batch, bound);
        }
    }

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: few-row Q4_0 products by stored layout\n");
    return 0;
}

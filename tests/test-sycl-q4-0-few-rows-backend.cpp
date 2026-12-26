// Backend test of which kernel runs a MUL_MAT of a few rows over a Q4_0 weight (llama.cpp-612r, llama.cpp-typc). A
// weight stored SOA runs 2 rows up to the bound on MMVQ_SOA, ahead of the unified arm. The bound is 15
// (k_zone_q4_0_mmvq_max_rows), or GGML_SYCL_Q4_0_MMVQ_MAX_ROWS. A weight stored COALESCED does not take that route.
// Both MMVQ layouts take up to 8 activation rows in one launch of a multi-row kernel; 9 to 15 rows of an SOA weight go
// out as two launches. Each product is computed a second time with one launch for each row (test_set_mmvq_per_row): the
// two results must be the same bits.
//
// llama.cpp-ceoz: a Q4_K weight, stored AOS, does the same on MMVQ_AOS, up to 15 rows
// (GGML_SYCL_Q4_K_MMVQ_MAX_ROWS). Its weights take 1, 7, 26 and 78 blocks a row, and among them are the large matrices
// of a 30B model (K 6656 and 19968; 256, 6656 and 19968 rows).
//
// The layout decides, not the row width, so five Q4_0 weights are multiplied:
//   K=6656  attn_q.weight   not a multiple of 1024, so it cannot be coalesced and is stored SOA
//   K=11008 attn_q.weight   stored SOA, and not a multiple of 512 either
//   K=4096  attn_q.weight   the control, stored coalesced
//   K=4096  attn_q.weight   stored coalesced with a row count that does not fill the last work-group
//   K=4096  output.weight   the same width stored SOA, which takes the SOA route
//
// The activation rows each have values and a magnitude of their own, so a kernel that reads another row's values or
// scale fails. Besides plain 2-D activations the cases take activation rows that are not contiguous (a view with a row
// stride longer than the row) and 3-D activations of two planes.
//
// Each product is compared with a host reference built from ggml's own dequantisation of the bytes that were set, with
// the activations as the kernel that ran reads them (F16, or reference_mul_mat_q8). Of a large weight the reference
// covers every ref_step-th weight row. The kernel that ran is
// read from the backend's route trace: its dispatched-* stage is printed after the kernel ran, and its resolved=
// field is the layout the weight is in. The number of MMVQ launches, of one row and of several, is read from the
// backend (test_get_mmvq_launch_counts). A product of several rows makes its graph a prompt graph, which is never
// recorded, so every compute of these cases submits its launches. Command-graph replay of a rows kernel has cases of
// its own (run_replay_case).
//
// GPU work runs only from the lead session, one binary at a time:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   export ONEAPI_DEVICE_SELECTOR=level_zero:1
//   ./build/bin/test-sycl-q4-0-few-rows-backend
//   GGML_SYCL_Q4_0_MMVQ_MAX_ROWS=8 GGML_SYCL_Q4_K_MMVQ_MAX_ROWS=8 ./build/bin/test-sycl-q4-0-few-rows-backend
//
// Exit 0: every case passed. Exit 1: a case failed. Exit 77: no usable SYCL GPU.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml-sycl/zone-sizing.hpp"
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
#include <limits>
#include <memory>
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

// `rows` activation rows of `ncols` values, row r scaled by 0.5, 1, 1.5 or 2 (r mod 4) on values of its own, so that
// neighbouring rows differ in their values and in their Q8_1 scales.
std::vector<float> make_activations(int64_t ncols, int64_t rows, uint32_t seed) {
    std::vector<float> out = make_values(static_cast<size_t>(ncols * rows), seed);
    for (int64_t r = 0; r < rows; ++r) {
        const float magnitude = 0.5f * static_cast<float>(1 + r % 4);
        for (int64_t k = 0; k < ncols; ++k) {
            out[static_cast<size_t>(r * ncols + k)] *= magnitude;
        }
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
// stored as 8-bit values x8, a scale d8 = amax / 127 and the sum s of the EXACT activations, d8 and s in fp16. A kernel
// reads a weight as a scale times the quant q, less a constant: 8 * d4 for each 32 weights of Q4_0, dmin * m for each
// 32 weights of Q4_K. It multiplies the constant by a sum of the activations. With d8 * sum(x8), which Q4_K MMVQ takes,
// the whole product is that of w and d8 * x8. s, which was not rounded to 8 bits, is what Q4_0 takes and what Q4_K
// takes on MMQ (`mmq`): the product then has constant * (d8 * sum(x8) - s) more for each block.
// `rows` is the number of reference rows; reference row n is weight row n * ref_step of `blocks`.
std::vector<float> reference_mul_mat_q8(ggml_type                    type,
                                        const std::vector<float> &   w,
                                        const std::vector<uint8_t> & blocks,
                                        const std::vector<float> &   x,
                                        int64_t                      ncols,
                                        int64_t                      rows,
                                        int64_t                      batch,
                                        int64_t                      ref_step,
                                        bool                         mmq) {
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

    std::vector<float> out = reference_mul_mat(w, xq, ncols, rows, batch);
    if (type == GGML_TYPE_Q4_K && !mmq) {
        return out;
    }
    // The constants as ggml reads them: a block dequantised with its quants zeroed is the negated constant. The 4-bit
    // quants are the last bytes of a block in both types.
    const size_t         row_bytes   = ggml_row_size(type, ncols);
    const size_t         block_bytes = ggml_type_size(type);
    const size_t         quant_bytes = static_cast<size_t>(ggml_blck_size(type)) / 2;
    std::vector<uint8_t> zeroed(row_bytes);
    std::vector<float>   negated(static_cast<size_t>(ncols));
    for (int64_t n = 0; n < rows; ++n) {
        const uint8_t * row = blocks.data() + static_cast<size_t>(n * ref_step) * row_bytes;
        zeroed.assign(row, row + row_bytes);
        for (size_t end = block_bytes; end <= row_bytes; end += block_bytes) {
            std::memset(zeroed.data() + end - quant_bytes, 0, quant_bytes);
        }
        ggml_get_type_traits(type)->to_float(zeroed.data(), negated.data(), ncols);
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            for (int64_t m = 0; m < batch; ++m) {
                out[static_cast<size_t>(m * rows + n)] -=
                    negated[static_cast<size_t>(b * QK)] * sum_error[static_cast<size_t>(m * blocks_per_row + b)];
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
    ggml_type        type;
    int64_t          ncols;
    int64_t          rows;
    ggml_layout_mode stored;
    int64_t          ref_step;  // the reference covers weight rows 0, ref_step, 2 * ref_step, ...
};

// A weight's quantized bytes, and ggml's dequantisation of its reference rows, made once for all of its shapes.
struct weight_data {
    std::vector<uint8_t> blocks;
    std::vector<float>   dense;  // the reference rows, one after another
    int64_t              ref_rows = 0;
};

weight_data make_weight(const weight_case & w) {
    weight_data              data;
    const std::vector<float> source = make_values(static_cast<size_t>(w.ncols * w.rows), 31);
    const size_t             row    = ggml_row_size(w.type, w.ncols);
    data.blocks.resize(row * static_cast<size_t>(w.rows));
    ggml_quantize_chunk(w.type, source.data(), data.blocks.data(), 0, w.rows, w.ncols, nullptr);
    for (int64_t n = 0; n < w.rows; n += w.ref_step) {
        data.dense.resize(data.dense.size() + static_cast<size_t>(w.ncols));
        ggml_get_type_traits(w.type)->to_float(data.blocks.data() + static_cast<size_t>(n) * row,
                                               data.dense.data() + data.ref_rows * w.ncols, w.ncols);
        data.ref_rows++;
    }
    return data;
}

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

    // Allocates the weight in a weight buffer and every other tensor of ctx, and sets the weight's bytes. Returns what
    // failed, empty on success.
    std::string place(ggml_backend_t backend, ggml_tensor * weight, const weight_data & data) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        weight_buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, weight));
        if (!weight_buf) {
            return "weight buffer allocation failed";
        }
        ggml_backend_buffer_set_usage(weight_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(weight_buf, weight, ggml_backend_buffer_get_base(weight_buf));
        other_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!other_buf) {
            return "buffer allocation for the op tensors failed";
        }
        if (ggml_nbytes(weight) != data.blocks.size()) {
            return "the quantized bytes do not fit the weight tensor";
        }
        ggml_backend_tensor_set(weight, data.blocks.data(), 0, data.blocks.size());
        ggml_backend_synchronize(backend);
        return "";
    }
};

// The activations of one case: `batch` rows in each of `planes` planes, contiguous or a view whose row stride is longer
// than a row.
struct shape_case {
    int64_t batch;
    int64_t planes;
    bool    padded;
};

// What one compute of a case's graph gave.
struct computed {
    bool                                    ok = false;
    std::string                             line;  // the dispatched-* route line
    std::vector<float>                      out;
    ggml_sycl::test_mmvq_launch_counts      launches = { 0, 0 };
};

// Makes MMVQ take one launch for each activation row for as long as it lives.
struct per_row_scope {
    explicit per_row_scope(bool per_row) { ggml_sycl::test_set_mmvq_per_row(per_row); }

    ~per_row_scope() { ggml_sycl::test_set_mmvq_per_row(false); }

    per_row_scope(const per_row_scope &)             = delete;
    per_row_scope & operator=(const per_row_scope &) = delete;
};

computed compute_once(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * out, bool per_row) {
    computed result;
    // Outputs no launch writes stay NaN, and fail both the reference check and the comparison of the two forms.
    result.out.assign(static_cast<size_t>(ggml_nelements(out)), std::numeric_limits<float>::quiet_NaN());
    ggml_backend_tensor_set(out, result.out.data(), 0, result.out.size() * sizeof(float));
    ggml_backend_synchronize(backend);

    stderr_capture capture;
    if (!capture.capturing()) {
        return result;
    }
    const per_row_scope                           scope(per_row);
    const ggml_sycl::test_mmvq_launch_counts      before = ggml_sycl::test_get_mmvq_launch_counts();
    const ggml_status                             status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    const ggml_sycl::test_mmvq_launch_counts after      = ggml_sycl::test_get_mmvq_launch_counts();
    result.line                                         = dispatched_line(capture.finish());
    result.launches = { after.one_row - before.one_row, after.multi_row - before.multi_row };
    ggml_backend_tensor_get(out, result.out.data(), 0, result.out.size() * sizeof(float));
    result.ok = status == GGML_STATUS_SUCCESS;
    return result;
}

std::string launches_text(const ggml_sycl::test_mmvq_launch_counts & c) {
    return std::to_string(c.one_row) + " of one row and " + std::to_string(c.multi_row) + " of several";
}

void run_case(ggml_backend_t      backend,
              const weight_case & w,
              const weight_data & data,
              const shape_case &  shape,
              int64_t             bound) {
    const int64_t     batch = shape.batch;
    const std::string label = std::string(w.name) + " k=" + std::to_string(w.ncols) + " n=" + std::to_string(w.rows) +
                              " rows=" + std::to_string(batch) + " planes=" + std::to_string(shape.planes) +
                              (shape.padded ? " padded" : "");
    const auto fail = [&label](const std::string & what) {
        std::printf("FAIL [%s]: %s\n", label.c_str(), what.c_str());
        ++g_failures;
    };

    fixture fx;
    if (!fx.ctx) {
        fail("ggml_init failed");
        return;
    }
    ggml_tensor * weight = ggml_new_tensor_2d(fx.ctx, w.type, w.ncols, w.rows);
    ggml_set_name(weight, w.name);
    // A padded input is a view of the first K values of each longer row of `input_store`.
    constexpr int64_t PAD = 48;
    ggml_tensor *     input_store =
        ggml_new_tensor_3d(fx.ctx, GGML_TYPE_F32, shape.padded ? w.ncols + PAD : w.ncols, batch, shape.planes);
    ggml_set_name(input_store, "q4_input_store");
    ggml_tensor * input = input_store;
    if (shape.padded) {
        input =
            ggml_view_3d(fx.ctx, input_store, w.ncols, batch, shape.planes, input_store->nb[1], input_store->nb[2], 0);
        ggml_set_name(input, "q4_input");
    }
    ggml_tensor * out = ggml_mul_mat(fx.ctx, weight, input);
    ggml_set_name(out, "q4_out");

    const std::string unplaced = fx.place(backend, weight, data);
    if (!unplaced.empty()) {
        fail(unplaced);
        return;
    }

    const ggml_sycl::test_tensor_layout_records rec = ggml_sycl::test_get_tensor_layout_records(weight);
    if (!rec.has_extra || rec.own_range_layout != w.stored) {
        fail(std::string("the weight is stored ") + ggml_sycl::test_layout_name(rec.own_range_layout) + ", not " +
             ggml_sycl::test_layout_name(w.stored) + ": the case did not run on the layout it means to test");
        return;
    }

    // The rows of all planes, one after another: what the reference multiplies.
    const int64_t            act_rows = batch * shape.planes;
    const std::vector<float> act      = make_activations(w.ncols, act_rows, 32);
    if (shape.padded) {
        // The values between the rows are large, so that a row read at the wrong stride shows.
        const int64_t      stride = w.ncols + PAD;
        std::vector<float> store(static_cast<size_t>(stride * act_rows), 1000.0f);
        for (int64_t r = 0; r < act_rows; ++r) {
            std::memcpy(store.data() + r * stride, act.data() + r * w.ncols,
                        static_cast<size_t>(w.ncols) * sizeof(float));
        }
        ggml_backend_tensor_set(input_store, store.data(), 0, store.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(input_store, act.data(), 0, act.size() * sizeof(float));
    }
    ggml_cgraph * graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(graph, out);

    const computed multi = compute_once(backend, graph, out, false);
    if (!multi.ok) {
        fail("graph compute failed (or stderr could not be captured)");
        return;
    }
    if (multi.line.empty()) {
        fail("no dispatched-* route line names the kernel that ran");
        return;
    }

    const bool unified        = multi.line.find("] dispatched-unified ") != std::string::npos;
    const bool mmvq_soa       = !unified && multi.line.find(" kernel=MMVQ_SOA ") != std::string::npos;
    const bool mmvq_coalesced = !unified && multi.line.find(" kernel=MMVQ_COALESCED ") != std::string::npos;
    const bool mmvq_aos       = !unified && multi.line.find(" kernel=MMVQ_AOS ") != std::string::npos;
    // The route is pinned except for contiguous 3-D activations over an SOA or AOS weight, which the router may give to
    // any kernel. A coalesced weight runs MMVQ_COALESCED up to 8 rows. An SOA weight runs MMVQ_SOA, and a Q4_K weight
    // MMVQ_AOS, up to the bound for one plane, and, for rows that are not contiguous, up to 8 rows.
    if (w.stored != GGML_LAYOUT_COALESCED && (shape.planes == 1 || shape.padded)) {
        const bool        want = shape.planes == 1 ? batch <= bound : batch <= 8;
        const bool        ran  = w.stored == GGML_LAYOUT_SOA ? mmvq_soa : mmvq_aos;
        const std::string name = w.stored == GGML_LAYOUT_SOA ? "MMVQ_SOA" : "MMVQ_AOS";
        if (ran != want) {
            fail(name + (want ? " did not run: " : " ran: ") + multi.line);
            return;
        }
    }
    const std::string resolved = std::string(" resolved=") + ggml_sycl::test_layout_name(w.stored);
    if (multi.line.find(resolved) == std::string::npos) {
        fail("the route line does not report" + resolved + ": " + multi.line);
        return;
    }
    if (w.stored == GGML_LAYOUT_COALESCED && batch <= 8 && !mmvq_coalesced) {
        fail("MMVQ_COALESCED did not run: " + multi.line);
        return;
    }

    // On MMVQ each plane is read in launches of up to 8 rows: the multi-row kernels, and the one-row kernel for a last
    // row left alone. Every row has a launch of its own in the second compute.
    const bool                                    mmvq       = mmvq_soa || mmvq_coalesced || mmvq_aos;
    const uint64_t                                planes     = static_cast<uint64_t>(shape.planes);
    const uint64_t                                rows       = static_cast<uint64_t>(batch);
    const ggml_sycl::test_mmvq_launch_counts      want_multi = {
        mmvq ? planes * (rows % 8 == 1 ? 1 : 0) : 0,
        mmvq ? planes * (rows / 8 + (rows % 8 >= 2 ? 1 : 0)) : 0,
    };
    const ggml_sycl::test_mmvq_launch_counts want_single = { mmvq ? planes * rows : 0, 0 };
    if (multi.launches.one_row != want_multi.one_row || multi.launches.multi_row != want_multi.multi_row) {
        fail("launches: " + launches_text(multi.launches) + ", expected " + launches_text(want_multi) + ": " +
             multi.line);
        return;
    }

    const computed single = compute_once(backend, graph, out, true);
    if (!single.ok) {
        fail("graph compute with one launch for each row failed");
        return;
    }
    if (single.launches.one_row != want_single.one_row || single.launches.multi_row != want_single.multi_row) {
        fail("launches with one for each row: " + launches_text(single.launches) + ", expected " +
             launches_text(want_single));
        return;
    }
    size_t differing = 0;
    size_t first     = 0;
    for (size_t i = 0; i < multi.out.size(); ++i) {
        if (std::memcmp(&multi.out[i], &single.out[i], sizeof(float)) != 0) {
            if (differing == 0) {
                first = i;
            }
            ++differing;
        }
    }
    if (differing != 0) {
        char text[96];
        std::snprintf(text, sizeof(text), "multi-row %.9g, one row %.9g", multi.out[first], single.out[first]);
        fail(std::to_string(differing) + " of " + std::to_string(multi.out.size()) +
             " outputs differ in bits from one launch for each row, the first at output " +
             std::to_string(first % static_cast<size_t>(w.rows)) + " of activation row " +
             std::to_string(first / static_cast<size_t>(w.rows)) + ": " + text);
        return;
    }

    // The unified arm and the oneDNN arm read the activations in F16, within a looser tolerance of the F32 product.
    // Every other kernel these products meet reads them in 8 bits.
    const bool                 f16  = unified || multi.line.find(" kernel=ONEDNN_") != std::string::npos;
    const float                rel  = f16 ? 1e-2f : 1e-3f;
    const float                abs_ = f16 ? 5e-2f : 1e-2f;
    const bool                 mmq  = !unified && multi.line.find(" kernel=MMQ_") != std::string::npos;
    const std::vector<float>   ref  = f16 ? reference_mul_mat(data.dense, act, w.ncols, data.ref_rows, act_rows) :
                                            reference_mul_mat_q8(w.type, data.dense, data.blocks, act, w.ncols,
                                                                 data.ref_rows, act_rows, w.ref_step, mmq);
    const std::vector<float> & got  = multi.out;
    if (got.size() != static_cast<size_t>(w.rows * act_rows)) {
        fail("the output has the wrong size");
        return;
    }
    size_t violations = 0;
    float  max_diff   = 0.0f;
    for (int64_t m = 0; m < act_rows; ++m) {
        for (int64_t r = 0; r < data.ref_rows; ++r) {
            const float value = got[static_cast<size_t>(m * w.rows + r * w.ref_step)];
            const float want  = ref[static_cast<size_t>(m * data.ref_rows + r)];
            const float diff  = std::fabs(value - want);
            if (!(diff <= abs_ + rel * std::fabs(want))) {
                ++violations;
            }
            if (std::isfinite(diff)) {
                max_diff = std::max(max_diff, diff);
            }
        }
    }
    if (violations != 0) {
        fail(std::to_string(violations) + " of " + std::to_string(act_rows * data.ref_rows) +
             " outputs do not match the reference, max_diff=" + std::to_string(max_diff));
        return;
    }
    std::printf("OK   [%s] %s multi_row_launches=%llu same_bits max_diff=%.3e\n", label.c_str(),
                mmvq_soa       ? "mmvq_soa" :
                mmvq_aos       ? "mmvq_aos" :
                mmvq_coalesced ? "mmvq_coalesced" :
                unified        ? "unified" :
                                 "other",
                static_cast<unsigned long long>(multi.launches.multi_row), max_diff);
}

// llama.cpp-ceoz: the Q4_K rows kernel under command-graph replay. Only a decode graph is recorded, one whose first
// MUL_MAT has one row, so the graph holds a product of one row ahead of the product of `batch` rows. It is computed
// four times on a backend of its own, with new activations each time: the second compute records it and the later ones
// replay it. Each result of `batch` rows is held to the bits of one launch a row, computed on `backend`, and the product
// of one row to row 0 of that. A case that replayed nothing fails.
void run_replay_case(ggml_backend_t backend, const weight_case & w, const weight_data & data, int64_t batch) {
    const std::string label = std::string("replay ") + w.name + " k=" + std::to_string(w.ncols) +
                              " n=" + std::to_string(w.rows) + " rows=" + std::to_string(batch);
    const auto fail = [&label](const std::string & what) {
        std::printf("FAIL [%s]: %s\n", label.c_str(), what.c_str());
        ++g_failures;
    };

    const std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> replay(ggml_backend_sycl_init(0), ggml_backend_free);
    fixture                                                       fx;
    if (!replay || !fx.ctx) {
        fail("no second backend, or ggml_init failed");
        return;
    }
    ggml_tensor * weight = ggml_new_tensor_2d(fx.ctx, w.type, w.ncols, w.rows);
    ggml_set_name(weight, w.name);
    ggml_tensor * input_one = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, w.ncols, 1);
    ggml_set_name(input_one, "q4_input_one");
    ggml_tensor * input = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, w.ncols, batch);
    ggml_set_name(input, "q4_input");
    ggml_tensor * out_one = ggml_mul_mat(fx.ctx, weight, input_one);
    ggml_set_name(out_one, "q4_out_one");
    ggml_tensor * out = ggml_mul_mat(fx.ctx, weight, input);
    ggml_set_name(out, "q4_out");
    const std::string unplaced = fx.place(backend, weight, data);
    if (!unplaced.empty()) {
        fail(unplaced);
        return;
    }
    ggml_cgraph * rows_graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(rows_graph, out);
    ggml_cgraph * mixed_graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(mixed_graph, out_one);
    ggml_build_forward_expand(mixed_graph, out);

    // Asked before the computes: a recording that fails turns graphs off for the context.
    if (!ggml_sycl::test_backend_supports_graphs(replay.get()) ||
        ggml_sycl::test_backend_graphs_disabled(replay.get())) {
        fail("graphs are off for this backend, so nothing can be replayed");
        return;
    }
    const uint64_t rows = static_cast<uint64_t>(batch);
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const std::vector<float> act = make_activations(w.ncols, batch, 32 + pass);
        ggml_backend_tensor_set(input, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(input_one, act.data(), 0, static_cast<size_t>(w.ncols) * sizeof(float));
        const computed single = compute_once(backend, rows_graph, out, true);
        std::vector<float> one(static_cast<size_t>(w.rows), std::numeric_limits<float>::quiet_NaN());
        ggml_backend_tensor_set(out_one, one.data(), 0, one.size() * sizeof(float));
        const computed got = compute_once(replay.get(), mixed_graph, out, false);
        if (!single.ok || !got.ok) {
            fail("graph compute failed (or stderr could not be captured)");
            return;
        }
        // The first compute warms up and the second records: their route lines and launches say which kernel is
        // recorded.
        if (pass < 2 && (got.line.find(" kernel=MMVQ_AOS ") == std::string::npos ||
                         got.launches.multi_row != rows / 8 + (rows % 8 >= 2 ? 1 : 0))) {
            fail("the rows kernel did not run: " + launches_text(got.launches) + ": " + got.line);
            return;
        }
        if (std::memcmp(got.out.data(), single.out.data(), got.out.size() * sizeof(float)) != 0) {
            fail("compute " + std::to_string(pass) + " differs in bits from one launch for each row");
            return;
        }
        ggml_backend_tensor_get(out_one, one.data(), 0, one.size() * sizeof(float));
        if (std::memcmp(one.data(), single.out.data(), one.size() * sizeof(float)) != 0) {
            fail("compute " + std::to_string(pass) + ": the product of one row differs in bits from row 0 of the rows");
            return;
        }
    }
    // A recording that fails leaves the computes to run directly, with the right bits: only the count tells.
    const uint64_t replays = ggml_sycl::test_backend_graph_replay_count(replay.get());
    if (replays == 0) {
        fail("four computes of one graph replayed none");
        return;
    }
    std::printf("OK   [%s] mmvq_aos same_bits replayed_computes=%llu\n", label.c_str(),
                static_cast<unsigned long long>(replays));
}

}  // namespace

int main(int, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");

    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT", "100000", 1);
    // For the replay cases: graphs on, and a graph of two nodes is recorded. No other case records, its graph being a
    // prompt graph.
    setenv("GGML_SYCL_DISABLE_GRAPH", "0", 1);
    setenv("GGML_SYCL_GRAPH_MIN_NODES", "1", 1);

    // Read as the backend reads them: unset, empty or not a non-negative integer, it is the default.
    const auto env_bound = [](const char * name, int64_t bound) {
        const char *    env    = std::getenv(name);
        char *          end    = nullptr;
        const long long parsed = env ? std::strtoll(env, &end, 10) : 0;
        return env && end != env && *end == '\0' && parsed >= 0 ? static_cast<int64_t>(parsed) : bound;
    };
    const int64_t q4_0_bound = env_bound("GGML_SYCL_Q4_0_MMVQ_MAX_ROWS", ggml_sycl::k_zone_q4_0_mmvq_max_rows);
    const int64_t q4_k_bound = env_bound("GGML_SYCL_Q4_K_MMVQ_MAX_ROWS", ggml_sycl::k_zone_q4_k_mmvq_max_rows);

    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    std::printf("bounds: Q4_0 %lld rows, Q4_K %lld rows\n", static_cast<long long>(q4_0_bound),
                static_cast<long long>(q4_k_bound));

    const weight_case weights[] = {
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_0, 6656,  133, GGML_LAYOUT_SOA,       1 },
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_0, 11008, 128, GGML_LAYOUT_SOA,       1 },
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_0, 4096,  128, GGML_LAYOUT_COALESCED, 1 },
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_0, 4096,  133, GGML_LAYOUT_COALESCED, 1 },
        { "output.weight",         GGML_TYPE_Q4_0, 4096,  128, GGML_LAYOUT_SOA,       1 },
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_K, 256,   133, GGML_LAYOUT_AOS,       1 },
        { "blk.0.attn_q.weight",   GGML_TYPE_Q4_K, 1792,  133, GGML_LAYOUT_AOS,       1 },
        { "blk.0.ffn_gate.weight", GGML_TYPE_Q4_K, 6656,  256, GGML_LAYOUT_AOS,       1 },
    };
    // The large matrices of a 30B model: fewer shapes, and a reference of every 97th weight row.
    const weight_case large_weights[] = {
        { "blk.0.ffn_up.weight",   GGML_TYPE_Q4_K, 6656,  19968, GGML_LAYOUT_AOS, 97 },
        { "blk.0.ffn_down.weight", GGML_TYPE_Q4_K, 19968, 6656,  GGML_LAYOUT_AOS, 97 },
    };
    const shape_case shapes[] = {
        { 2,  1, false },
        { 3,  1, false },
        { 4,  1, false },
        { 5,  1, false },
        { 6,  1, false },
        { 7,  1, false },
        { 8,  1, false },
        { 9,  1, false },
        { 12, 1, false },
        { 15, 1, false },
        { 16, 1, false },
        { 5,  1, true  },
        { 7,  1, true  },
        { 12, 1, true  },
        { 5,  2, false },
        { 5,  2, true  },
    };
    const shape_case large_shapes[] = {
        { 2,  1, false },
        { 8,  1, false },
        { 12, 1, false },
        { 15, 1, false },
        { 5,  1, true  },
    };
    for (const weight_case & w : weights) {
        const weight_data data = make_weight(w);
        for (const shape_case & shape : shapes) {
            run_case(backend, w, data, shape, w.type == GGML_TYPE_Q4_K ? q4_k_bound : q4_0_bound);
        }
    }
    for (const weight_case & w : large_weights) {
        const weight_data data = make_weight(w);
        for (const shape_case & shape : large_shapes) {
            run_case(backend, w, data, shape, q4_k_bound);
        }
    }
    // One launch of several rows and, above 8 rows, two.
    const weight_case replay_weight = { "blk.0.ffn_gate.weight", GGML_TYPE_Q4_K, 6656, 256, GGML_LAYOUT_AOS, 1 };
    const weight_data replay_data   = make_weight(replay_weight);
    for (const int64_t batch : { std::min<int64_t>(5, q4_k_bound), std::min<int64_t>(12, q4_k_bound) }) {
        if (batch >= 2) {  // a bound below 2 leaves no product of several rows
            run_replay_case(backend, replay_weight, replay_data, batch);
        }
    }

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf(
        "PASS: few-row Q4_0 and Q4_K products by stored layout, several rows a launch in the bits of one row a "
        "launch\n");
    return 0;
}

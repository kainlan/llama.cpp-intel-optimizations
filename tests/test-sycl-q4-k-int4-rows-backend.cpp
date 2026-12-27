// Card test of the Q4_K int4 few-row route (GGML_SYCL_Q4_K_INT4_ROWS=1, llama.cpp-54rz), on weights made here whose
// blocks have one scale and one minimum for all their sub-blocks. It reads no model file. The weights go through a
// model load, which is what makes the resident cache entry the route binds.
//
// Each weight is multiplied by two rows at a time (one graph of two-row products, so that every row is in one of them)
// and by M rows, for M from 2 to 63 (the row counts around the split table's steps for the large shapes). Row r of
// every M-row product must have the bits that row r has in its two-row product. Selected outputs are compared with
// ggml's dequantisation of the bytes times the activations rounded to int8 with one scale per 256 columns, as
// upstream's quantize_row_q8_K_ref rounds them, which is what the route computes. In the two-row products and the
// outlier case they must also have the bits of those terms summed in the kernel's float order. An activation 100 times
// its neighbours must not cost the other columns their steps, as one scale a row would. The route trace and the route's
// product counter must show that the int4 kernels ran. A product of one row, a weight with one unequal sub-scale, a
// weight written again in part and a cleared weight must not take the route. Some block scales are subnormal halves.
//
// Graph cases: several weights times one activation, a refused one among them, and command-graph replay of a decode
// graph that holds a product of one row and one of many, with a replay count above zero; then the weight is written
// again with unequal scales: the next compute must not replay the recording and no compute may take the int4 route.
// Which weight the ordinary kernels then read is printed, not asserted (llama.cpp-ogkl).
//
// With `--route <mode>` the binary only asks the library whether the route is on in a process started that way (without
// the variable as ggml_sycl_q4_int4_default_on says, on with 1, off with 0 or when a kernel is forced). No device:
// registered as host tests.
//
// GPU work runs only from the lead session, one binary at a time:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-q4-k-int4-rows-backend    (B50)
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-q4-k-int4-rows-backend    (B70)
//
// Exit 0: every case passed. Exit 1: a case failed, or a Battlemage is present and the backend did not start on it.
// Exit 77: no Battlemage G31 or G21.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"  // quantize_row_q8_K_ref, block_q4_K
#include "ggml-sycl.h"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml-sycl/q4-int4-plan.hpp"  // ggml_sycl_q4_int4_chunks, the float order of an output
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
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

constexpr int64_t QK = 256;  // columns of a Q4_K block

struct weight_bytes {
    int64_t              k, n;
    std::vector<uint8_t> blocks;
};

// Random blocks, each with one 6-bit scale and one 6-bit min for its 8 sub-blocks (get_scale_min_k4, ggml-quants.c).
weight_bytes make_weight(int64_t k, int64_t n, uint32_t seed) {
    weight_bytes w{ k, n, {} };
    w.blocks.resize(static_cast<size_t>(n * (k / QK)) * sizeof(block_q4_K));
    std::mt19937                          rng(seed);
    // Below 6.1e-5 a half is subnormal: about one d in ten here, and one dmin in twenty (0.5 % of Glimmer 30B's blocks
    // have such a d). A kernel whose conversion to float flushed them would not have the reference's bits.
    std::uniform_real_distribution<float> d(2e-5f, 4e-4f);
    for (size_t at = 0; at < w.blocks.size(); at += sizeof(block_q4_K)) {
        block_q4_K b;
        b.d          = ggml_fp32_to_fp16(d(rng));
        b.dmin       = ggml_fp32_to_fp16(d(rng) * (rng() & 1 ? 7.5f : 1.f));
        const int sc = static_cast<int>(rng() & 63);
        const int mn = static_cast<int>(rng() & 63);
        for (int j = 0; j < 4; ++j) {
            b.scales[j]     = static_cast<uint8_t>(sc | ((sc >> 4) << 6));
            b.scales[j + 4] = static_cast<uint8_t>(mn | ((mn >> 4) << 6));
            b.scales[j + 8] = static_cast<uint8_t>((sc & 0xF) | ((mn & 0xF) << 4));
        }
        for (uint8_t & q : b.qs) {
            q = static_cast<uint8_t>(rng());
        }
        std::memcpy(w.blocks.data() + at, &b, sizeof(b));
    }
    return w;
}

// The same weight with one sub-scale of the last block's last sub-block changed.
weight_bytes make_mixed_weight(int64_t k, int64_t n, uint32_t seed) {
    weight_bytes w = make_weight(k, n, seed);
    w.blocks[w.blocks.size() - sizeof(block_q4_K) + 4 + 11] ^= 0x01;
    return w;
}

// The blocks of `w` whose scale is a subnormal half.
size_t subnormal_scales(const weight_bytes & w) {
    size_t found = 0;
    for (size_t at = 0; at < w.blocks.size(); at += sizeof(block_q4_K)) {
        block_q4_K b;
        std::memcpy(&b, w.blocks.data() + at, sizeof(b));
        found += (b.d & 0x7c00) == 0 && (b.d & 0x03ff) != 0;
    }
    return found;
}

// The same weight with another scale in sub-blocks 1 to 3 of every block. The int4 kernels take a block's scale from
// its first sub-block, so what they give on these bytes is far off.
weight_bytes make_unequal_weight(weight_bytes w) {
    for (size_t at = 0; at < w.blocks.size(); at += sizeof(block_q4_K)) {
        block_q4_K b;
        std::memcpy(&b, w.blocks.data() + at, sizeof(b));
        for (int j = 1; j < 4; ++j) {
            b.scales[j] ^= 0x3F;
        }
        std::memcpy(w.blocks.data() + at, &b, sizeof(b));
    }
    return w;
}

// `rows` rows of k values, the magnitude changing with the row and with each 256 columns, so that a scale taken from
// another row or block is far off. Row 0 is all zero.
std::vector<float> make_activations(int64_t k, int64_t rows, uint32_t seed) {
    std::vector<float>                    x(static_cast<size_t>(k * rows), 0.0f);
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (int64_t r = 1; r < rows; ++r) {
        const float magnitude = 0.25f * static_cast<float>(1 + r % 7);
        for (int64_t i = 0; i < k; ++i) {
            x[static_cast<size_t>(r * k + i)] = magnitude * static_cast<float>(1 + (i / QK + r) % 3) * value(rng);
        }
    }
    return x;
}

// The activations as the route sees them: int8 with one scale per 256 columns, rounded by upstream's reference.
std::vector<float> round_per_block(std::vector<float> x, int64_t k, int64_t rows) {
    std::vector<block_q8_K> blocks(static_cast<size_t>(rows * (k / QK)));
    for (int64_t r = 0; r < rows; ++r) {
        quantize_row_q8_K_ref(x.data() + r * k, blocks.data() + r * (k / QK), k);
    }
    for (int64_t i = 0; i < rows * k; ++i) {
        const block_q8_K & b      = blocks[static_cast<size_t>(i / QK)];
        x[static_cast<size_t>(i)] = b.d * static_cast<float>(b.qs[i % QK]);
    }
    return x;
}

// The outlier case's control: the same int8 with one scale for a whole row.
std::vector<float> round_per_row(std::vector<float> x, int64_t k, int64_t rows) {
    for (int64_t r = 0; r < rows; ++r) {
        float * row  = x.data() + r * k;
        float   amax = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            amax = std::max(amax, std::fabs(row[i]));
        }
        for (int64_t i = 0; amax > 0.0f && i < k; ++i) {
            row[i] = std::nearbyint(row[i] * (127.0f / amax)) * (amax / 127.0f);
        }
    }
    return x;
}

// What a product is compared with: ggml's dequantised weight rows 0, step, 2 * step, ... times the activations,
// which `rounded` first rounds as the route does.
std::vector<double> reference(const weight_bytes &       w,
                              int64_t                    step,
                              const std::vector<float> & x,
                              int64_t                    rows,
                              bool                       rounded) {
    std::vector<float> act(x.begin(), x.begin() + static_cast<size_t>(rows * w.k));
    if (rounded) {
        act = round_per_block(std::move(act), w.k, rows);
    }
    const size_t        row_bytes = ggml_row_size(GGML_TYPE_Q4_K, w.k);
    const int64_t       refs      = (w.n + step - 1) / step;
    std::vector<float>  dense(static_cast<size_t>(w.k));
    std::vector<double> out(static_cast<size_t>(rows * refs));
    for (int64_t j = 0; j < refs; ++j) {
        ggml_get_type_traits(GGML_TYPE_Q4_K)
            ->to_float(w.blocks.data() + static_cast<size_t>(j * step) * row_bytes, dense.data(), w.k);
        for (int64_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (int64_t i = 0; i < w.k; ++i) {
                sum += static_cast<double>(dense[static_cast<size_t>(i)]) *
                       static_cast<double>(act[static_cast<size_t>(r * w.k + i)]);
            }
            out[static_cast<size_t>(r * refs + j)] = sum;
        }
    }
    return out;
}

// The same outputs in the bits the route has to produce: activations rounded by upstream (quantize_row_q8_K_ref, whose
// d * qs is the route's scale * q, with both signs turned where d < 0), the weight as stored, w = s q - m per 256-block,
// and an output summed in the order the kernel's thread program states: K in ggml_sycl_q4_int4_chunks(k) runs of blocks,
// each from zero by F = fma(fma(dot, s, sum * -m), sx, F), the runs added in order. This file is built with
// -fp-model=precise, so the compiler keeps that order.
std::vector<float> reference_bits(const weight_bytes & w, int64_t step, const std::vector<float> & x, int64_t rows) {
    const int64_t           kb     = w.k / QK;
    const int64_t           refs   = (w.n + step - 1) / step;
    const int64_t           chunks = ggml_sycl_q4_int4_chunks(static_cast<int>(w.k));
    std::vector<block_q8_K> act(static_cast<size_t>(rows * kb));
    for (int64_t r = 0; r < rows; ++r) {
        quantize_row_q8_K_ref(x.data() + r * w.k, act.data() + r * kb, w.k);
    }
    std::vector<block_q4_K> row(static_cast<size_t>(kb));
    std::vector<float>      out(static_cast<size_t>(rows * refs));
    for (int64_t j = 0; j < refs; ++j) {
        std::memcpy(row.data(), w.blocks.data() + static_cast<size_t>(j * step * kb) * sizeof(block_q4_K),
                    row.size() * sizeof(block_q4_K));
        for (int64_t r = 0; r < rows; ++r) {
            float total = 0.0f;
            for (int64_t c = 0; c < chunks; ++c) {
                float sum_of_blocks = 0.0f;
                for (int64_t ib = c * kb / chunks; ib < (c + 1) * kb / chunks; ++ib) {
                    const block_q4_K & b    = row[static_cast<size_t>(ib)];
                    const block_q8_K & a    = act[static_cast<size_t>(r * kb + ib)];
                    const int          sign = a.d < 0.0f ? -1 : 1;
                    int32_t            dot  = 0;
                    int32_t            sum  = 0;
                    for (int p = 0; p < 4; ++p) {
                        for (int l = 0; l < 32; ++l) {
                            const int q  = b.qs[32 * p + l];
                            const int lo = sign * a.qs[64 * p + l];
                            const int hi = sign * a.qs[64 * p + 32 + l];
                            dot += lo * (q & 0xF) + hi * (q >> 4);
                            sum += lo + hi;
                        }
                    }
                    // One scale and one minimum for the block: those of its first sub-block.
                    const float s  = ggml_fp16_to_fp32(b.d) * static_cast<float>(b.scales[0] & 63);
                    const float mm = ggml_fp16_to_fp32(b.dmin) * static_cast<float>(b.scales[4] & 63);
                    const float u  = std::fma(static_cast<float>(dot), s, static_cast<float>(sum) * -mm);
                    sum_of_blocks  = std::fma(u, std::fabs(a.d), sum_of_blocks);
                }
                total = c == 0 ? sum_of_blocks : total + sum_of_blocks;
            }
            out[static_cast<size_t>(r * refs + j)] = total;
        }
    }
    return out;
}

// How many of the reference's outputs `got` does not have the value of: equal bits, but for the sign of a zero.
size_t differing_outputs(const std::vector<float> & got,
                         int64_t                    n,
                         const std::vector<float> & ref,
                         int64_t                    step,
                         int64_t                    rows) {
    const int64_t refs      = (n + step - 1) / step;
    size_t        differing = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < refs; ++j) {
            differing += !(got[static_cast<size_t>(r * n + j * step)] == ref[static_cast<size_t>(r * refs + j)]);
        }
    }
    return differing;
}

// The largest over the rows of rms(got - ref) / rms(ref) at the reference's outputs; a row whose reference is zero
// must be zero.
double worst_row_error(const std::vector<float> &  got,
                       int64_t                     n,
                       const std::vector<double> & ref,
                       int64_t                     step,
                       int64_t                     rows) {
    const int64_t refs  = (n + step - 1) / step;
    double        worst = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        double diff = 0.0;
        double norm = 0.0;
        for (int64_t j = 0; j < refs; ++j) {
            const double want = ref[static_cast<size_t>(r * refs + j)];
            const double d    = static_cast<double>(got[static_cast<size_t>(r * n + j * step)]) - want;
            diff += d * d;
            norm += want * want;
        }
        const double error = norm > 0.0  ? std::sqrt(diff / norm) :
                             diff == 0.0 ? 0.0 :
                                           std::numeric_limits<double>::infinity();
        if (!(error <= worst)) {
            worst = error;  // a NaN output ends up here too
        }
    }
    return worst;
}

// Holds what stderr receives between construction and finish(), which puts stderr back and returns it. The backend
// prints its route trace with fprintf(stderr), not through the ggml log callback.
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
            size_t got = 0;
            while ((got = std::fread(buf, 1, sizeof(buf), file)) > 0) {
                text.append(buf, got);
            }
            std::fclose(file);
            file = nullptr;
        }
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

size_t count_of(const std::string & text, const std::string & what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) {
        ++found;
    }
    return found;
}

// The int4 route line of the op named `dst`, empty when there is none.
std::string int4_line(const std::string & trace, const std::string & dst) {
    for (size_t at = 0; at < trace.size();) {
        size_t end             = trace.find('\n', at);
        end                    = end == std::string::npos ? trace.size() : end;
        const std::string line = trace.substr(at, end - at);
        at                     = end + 1;
        if (line.find("[MUL-MAT-ROUTE] dispatched-int4 ") != std::string::npos &&
            line.find(" dst=" + dst + " ") != std::string::npos) {
            return line;
        }
    }
    return std::string();
}

// What a failure shows: the route's lines about products it was given and could not run, the first few of them.
std::string declines(const std::string & trace) {
    std::string found;
    int         lines = 0;
    for (size_t at = 0; at < trace.size() && lines < 8;) {
        size_t end             = trace.find('\n', at);
        end                    = end == std::string::npos ? trace.size() : end;
        const std::string line = trace.substr(at, end - at);
        at                     = end + 1;
        if (line.find("Q4_K int4") != std::string::npos && line.find("declined") != std::string::npos) {
            found += "\n    " + line;
            ++lines;
        }
    }
    return found.empty() ? " (the route printed no declined line)" : found;
}

struct computed {
    bool        ok = false;
    std::string trace;
    uint64_t    products = 0;  // int4 products this compute submitted
};

computed compute(ggml_backend_t backend, ggml_cgraph * graph) {
    computed       result;
    const uint64_t before = ggml_sycl::test_get_q4_int4_products();
    stderr_capture capture;
    const auto     status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    result.trace    = capture.finish();
    result.ok       = status == GGML_STATUS_SUCCESS;
    result.products = ggml_sycl::test_get_q4_int4_products() - before;
    return result;
}

std::vector<float> read(const ggml_tensor * t) {
    std::vector<float> out(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return out;
}

// One ggml context. Its weights go through one model load (alloc()), each in a device buffer of its own, and every
// other tensor is in one buffer. The load is what gives a weight its resident cache entry; a device buffer because the
// route does not bind a weight in a SYCL_Host buffer.
struct fixture {
    ggml_context *                                              ctx   = nullptr;
    ggml_backend_buffer_t                                       other = nullptr;
    std::vector<ggml_backend_buffer_t>                          weights;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> to_load;
    ggml_sycl_model_token                                       model{};
    bool                                                        loaded = false;

    fixture() {
        ggml_sycl::test_clear_host_weight_registry();
        ggml_init_params params = {
            /*.mem_size   =*/1 << 23,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
    }

    ~fixture() {
        for (ggml_backend_buffer_t buf : weights) {
            ggml_backend_buffer_free(buf);
        }
        if (other) {
            ggml_backend_buffer_free(other);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (loaded) {
            (void) ggml_backend_sycl_model_unloaded_token(model);
        }
    }

    fixture(const fixture &)             = delete;
    fixture & operator=(const fixture &) = delete;

    // A weight with these bytes, which alloc() uploads.
    ggml_tensor * weight(const weight_bytes & w, const std::string & name) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, w.k, w.n);
        ggml_set_name(t, name.c_str());
        GGML_ASSERT(ggml_nbytes(t) == w.blocks.size());
        to_load.emplace_back(t, w.blocks);
        return t;
    }

    ggml_tensor * input(int64_t k, int64_t rows, const std::string & name) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_set_name(t, name.c_str());
        return t;
    }

    ggml_tensor * product(ggml_tensor * w, ggml_tensor * x, const std::string & name) {
        ggml_tensor * t = ggml_mul_mat(ctx, w, x);
        ggml_set_name(t, name.c_str());
        return t;
    }

    ggml_cgraph * graph(const std::vector<ggml_tensor *> & outs) {
        // A case makes up to 64 graphs, the largest of 63 one-row products.
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 256, false);
        for (ggml_tensor * out : outs) {
            ggml_build_forward_expand(g, out);
        }
        return g;
    }

    void alloc(ggml_backend_t backend) {
        ggml_sycl_load_txn load{};
        GGML_ASSERT(ggml_backend_sycl_model_load_begin(&load) == GGML_SYCL_LIFECYCLE_OK);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        for (const auto & [t, blocks] : to_load) {
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t));
            GGML_ASSERT(buf);
            weights.push_back(buf);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
            ggml_backend_sycl_register_host_weight_tensor(ggml_backend_get_device(backend), t);
            ggml_backend_tensor_set(t, blocks.data(), 0, blocks.size());
        }
        GGML_ASSERT(ggml_backend_sycl_model_load_end(load, true, &model) == GGML_SYCL_LIFECYCLE_OK);
        loaded = true;

        other = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(other);
        ggml_backend_buffer_set_usage(other, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }
};

void set_rows(ggml_tensor * t, const std::vector<float> & x, int64_t first_row) {
    ggml_backend_tensor_set(t, x.data() + first_row * t->ne[0], 0, ggml_nbytes(t));
}

void report(const std::string & label, const std::string & failure) {
    if (failure.empty()) {
        std::printf("OK   [%s]\n", label.c_str());
    } else {
        std::printf("FAIL [%s]: %s\n", label.c_str(), failure.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

// Row r of every M-row product has the bits it has in its two-row product, and both match the reference. A product of
// one row is not the route's.
void run_rows_case(ggml_backend_t               backend,
                   int64_t                      k,
                   int64_t                      n,
                   const std::vector<int64_t> & row_counts,
                   int64_t                      ref_step) {
    const std::string label = "rows k=" + std::to_string(k) + " n=" + std::to_string(n);
    const int64_t     max_m = *std::max_element(row_counts.begin(), row_counts.end());

    // The first row of each two-row product: rows 0..max_m - 1 are all in one, the last two in two when max_m is odd.
    std::vector<int64_t> firsts;
    for (int64_t r = 0; r + 1 < max_m; r += 2) {
        firsts.push_back(r);
    }
    if (max_m % 2 != 0) {
        firsts.push_back(max_m - 2);
    }

    const weight_bytes bytes = make_weight(k, n, static_cast<uint32_t>(k + n));
    if (subnormal_scales(bytes) == 0) {
        report(label, "the weight has no subnormal scale");
        return;
    }
    fixture                    fx;
    ggml_tensor *              w = fx.weight(bytes, "blk.0.attn_q.weight");
    std::vector<ggml_tensor *> pair_in, pair_out, rows_in, rows_out;
    for (const int64_t first : firsts) {
        pair_in.push_back(fx.input(k, 2, "pair_in_" + std::to_string(first)));
        pair_out.push_back(fx.product(w, pair_in.back(), "pair_out_" + std::to_string(first)));
    }
    for (const int64_t m : row_counts) {
        rows_in.push_back(fx.input(k, m, "rows_in_" + std::to_string(m)));
        rows_out.push_back(fx.product(w, rows_in.back(), "rows_out_" + std::to_string(m)));
    }
    ggml_tensor *              one_in  = fx.input(k, 1, "one_in");
    ggml_tensor *              one_out = fx.product(w, one_in, "one_out");
    ggml_cgraph *              pairs   = fx.graph(pair_out);
    ggml_cgraph *              single  = fx.graph({ one_out });
    std::vector<ggml_cgraph *> graphs;
    for (ggml_tensor * out : rows_out) {
        graphs.push_back(fx.graph({ out }));
    }
    fx.alloc(backend);

    const std::vector<float> x = make_activations(k, max_m, 7);
    for (size_t p = 0; p < firsts.size(); ++p) {
        set_rows(pair_in[p], x, firsts[p]);
    }
    for (ggml_tensor * in : rows_in) {
        set_rows(in, x, 0);
    }
    set_rows(one_in, x, 1);  // row 0 is all zero

    const computed two = compute(backend, pairs);
    if (!two.ok || two.products != firsts.size() ||
        count_of(two.trace, "[MUL-MAT-ROUTE] dispatched-int4 ") != firsts.size()) {
        report(label, "the two-row products did not all run on the int4 route: " + std::to_string(two.products) +
                          " of " + std::to_string(firsts.size()) + declines(two.trace));
        return;
    }
    std::vector<float> pair_rows(static_cast<size_t>(max_m * n));
    for (size_t p = 0; p < firsts.size(); ++p) {
        const std::vector<float> out = read(pair_out[p]);
        // With max_m odd the row before the last is in two pairs, second in one and first in the other.
        if (p > 0 && firsts[p] == firsts[p - 1] + 1 &&
            std::memcmp(out.data(), pair_rows.data() + firsts[p] * n, static_cast<size_t>(n) * 4) != 0) {
            report(label, "row " + std::to_string(firsts[p]) + " differs in bits between its two two-row products");
            return;
        }
        std::copy(out.begin(), out.end(), pair_rows.begin() + firsts[p] * n);
    }
    const double error = worst_row_error(pair_rows, n, reference(bytes, ref_step, x, max_m, true), ref_step, max_m);
    if (!(error <= 1e-4)) {
        report(label, "the two-row products are " + std::to_string(error) + " (rms) off the reference");
        return;
    }
    const size_t differing =
        differing_outputs(pair_rows, n, reference_bits(bytes, ref_step, x, max_m), ref_step, max_m);
    if (differing != 0) {
        report(label, std::to_string(differing) + " outputs of the two-row products are not the reference's bits");
        return;
    }
    for (size_t i = 0; i < row_counts.size(); ++i) {
        const int64_t     m    = row_counts[i];
        const std::string name = "rows_out_" + std::to_string(m);
        const computed    got  = compute(backend, graphs[i]);
        const std::string line = int4_line(got.trace, name);
        if (!got.ok || got.products != 1 || line.find(" M=" + std::to_string(m) + " ") == std::string::npos) {
            report(label, std::to_string(m) + " rows did not run on the int4 route" + declines(got.trace));
            return;
        }
        const std::vector<float> out = read(rows_out[i]);
        for (int64_t r = 0; r < m; ++r) {
            if (std::memcmp(out.data() + r * n, pair_rows.data() + r * n, static_cast<size_t>(n) * 4) != 0) {
                report(label, "row " + std::to_string(r) + " of " + std::to_string(m) +
                                  " rows differs in bits from that row of its two-row product");
                return;
            }
        }
    }
    const computed           one = compute(backend, single);
    const std::vector<float> row1(x.begin() + k, x.begin() + 2 * k);
    if (!one.ok || one.products != 0 || !int4_line(one.trace, "one_out").empty() ||
        declines(one.trace).find("declined at") != std::string::npos) {
        report(label, "a product of one row was taken by the int4 route" + declines(one.trace));
        return;
    }
    const double one_error = worst_row_error(read(one_out), n, reference(bytes, ref_step, row1, 1, false), ref_step, 1);
    if (!(one_error <= 5e-2)) {
        report(label, "the one-row product is " + std::to_string(one_error) + " (rms) off the reference");
        return;
    }
    char text[64];
    std::snprintf(text, sizeof(text), " rows_up_to=%lld error=%.1e", static_cast<long long>(max_m), error);
    report(label + text, "");
}

// An activation of 300 in each row but the first, over a weight block of zeros: the product is then all in how the rest
// is rounded. One scale per 256 columns keeps their steps; the control, one scale a row, does not.
void run_outlier_case(ggml_backend_t backend) {
    const std::string label = "outlier";
    const int64_t     k = 1280, n = 128, m = 8, big = 2;
    weight_bytes      bytes = make_weight(k, n, 17);
    for (int64_t o = 0; o < n; ++o) {
        const size_t at = static_cast<size_t>(o * (k / QK) + big) * sizeof(block_q4_K);
        std::memset(bytes.blocks.data() + at, 0, sizeof(block_q4_K));
    }
    std::vector<float> x = make_activations(k, m, 19);
    for (int64_t r = 1; r < m; ++r) {
        x[static_cast<size_t>(r * k + big * QK + 7)] = 300.0f;
    }
    fixture       fx;
    ggml_tensor * w   = fx.weight(bytes, "blk.2.attn_q.weight");
    ggml_tensor * in  = fx.input(k, m, "in");
    ggml_tensor * out = fx.product(w, in, "out");
    ggml_cgraph * g   = fx.graph({ out });
    fx.alloc(backend);
    set_rows(in, x, 0);
    const computed got = compute(backend, g);
    if (!got.ok || got.products != 1 || int4_line(got.trace, "out").empty()) {
        report(label, "the product did not run on the int4 route" + declines(got.trace));
        return;
    }
    const std::vector<float>  product = read(out);
    const std::vector<double> exact   = reference(bytes, 1, x, m, false);
    const double              error   = worst_row_error(product, n, reference(bytes, 1, x, m, true), 1, m);
    if (!(error <= 1e-4)) {
        report(label, "the product is " + std::to_string(error) + " (rms) off the reference");
        return;
    }
    const size_t differing = differing_outputs(product, n, reference_bits(bytes, 1, x, m), 1, m);
    if (differing != 0) {
        report(label, std::to_string(differing) + " outputs are not the reference's bits");
        return;
    }
    const std::vector<double> coarse = reference(bytes, 1, round_per_row(x, k, m), m, false);
    const double              off    = worst_row_error(product, n, exact, 1, m);
    const double control = worst_row_error(std::vector<float>(coarse.begin(), coarse.end()), n, exact, 1, m);
    if (!(off <= 2e-2)) {
        report(label, "the product is " + std::to_string(off) + " (rms) off the exact one");
        return;
    }
    if (!(control > 0.1)) {
        report(label, "control: one scale a row is only " + std::to_string(control) + " (rms) off the exact product");
        return;
    }
    char text[96];
    std::snprintf(text, sizeof(text), " off_exact=%.4f one_scale_a_row=%.4f", off, control);
    report(label + text, "");
}

// A weight with one unequal sub-scale, and a weight written again in part, are not the route's: it neither runs them
// nor says it declined them.
void run_refusal_case(ggml_backend_t backend) {
    const int64_t k = 4096, n = 128, m = 5;
    for (const bool rewritten : { false, true }) {
        const std::string  label = rewritten ? "refused: written again in part" : "refused: one unequal sub-scale";
        const weight_bytes bytes = rewritten ? make_weight(k, n, 3) : make_mixed_weight(k, n, 3);
        fixture            fx;
        ggml_tensor *      w   = fx.weight(bytes, "blk.1.attn_q.weight");
        ggml_tensor *      in  = fx.input(k, m, "in");
        ggml_tensor *      out = fx.product(w, in, "out");
        ggml_cgraph *      g   = fx.graph({ out });
        fx.alloc(backend);
        if (rewritten) {
            const size_t at = bytes.blocks.size() - sizeof(block_q4_K);
            ggml_backend_tensor_set(w, bytes.blocks.data() + at, at, sizeof(block_q4_K));
        }
        const std::vector<float> x = make_activations(k, m, 11);
        set_rows(in, x, 0);
        const computed    got  = compute(backend, g);
        const std::string said = declines(got.trace);
        if (!got.ok || got.products != 0 || !int4_line(got.trace, "out").empty() ||
            said.find("declined at") != std::string::npos) {
            report(label, "the int4 route took the product" + said);
            continue;
        }
        const double error = worst_row_error(read(out), n, reference(bytes, 1, x, m, false), 1, m);
        report(label, error <= 5e-2 ? "" : "the ordinary route is " + std::to_string(error) + " (rms) off");
    }
}

// Several weights times one activation are one group: each product has the bits it has alone, and a refused weight
// among them takes the ordinary route.
void run_group_case(ggml_backend_t backend) {
    const int64_t              k = 6656, m = 16;
    const int64_t              ns[4] = { 128, 256, 160, 64 };
    fixture                    fx;
    std::vector<weight_bytes>  bytes;
    std::vector<ggml_tensor *> w, out, solo;
    ggml_tensor *              x_in = fx.input(k, m, "x");
    for (int j = 0; j < 4; ++j) {
        // Weight 1 is the refused one.
        bytes.push_back(j == 1 ? make_mixed_weight(k, ns[j], 20 + j) : make_weight(k, ns[j], 20 + j));
        w.push_back(fx.weight(bytes.back(), "blk." + std::to_string(j) + ".attn_k.weight"));
    }
    for (int j = 0; j < 4; ++j) {
        out.push_back(fx.product(w[j], x_in, "out_" + std::to_string(j)));
    }
    for (int j = 0; j < 4; ++j) {
        ggml_tensor * copy = fx.input(k, m, "solo_in_" + std::to_string(j));
        solo.push_back(fx.product(w[j], copy, "solo_" + std::to_string(j)));
    }
    ggml_cgraph *              three = fx.graph({ out[0], out[2], out[3] });
    ggml_cgraph *              split = fx.graph({ out[0], out[1], out[2] });
    std::vector<ggml_cgraph *> alone;
    for (ggml_tensor * s : solo) {
        alone.push_back(fx.graph({ s }));
    }
    fx.alloc(backend);
    const std::vector<float> x = make_activations(k, m, 13);
    set_rows(x_in, x, 0);
    for (ggml_tensor * s : solo) {
        set_rows(s->src[1], x, 0);
    }
    for (int j = 0; j < 4; ++j) {
        if (!compute(backend, alone[j]).ok) {
            report("group", "a solo product failed");
            return;
        }
    }
    const auto differs = [&](int j) {
        const std::vector<float> a = read(out[j]);
        const std::vector<float> b = read(solo[j]);
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0;
    };

    const computed g3 = compute(backend, three);
    std::string    failure;
    if (!g3.ok || g3.products != 3 || g3.trace.find("Q4_K int4 rows: out_0 count=3 ") == std::string::npos) {
        failure = "three products of one activation were not one group" + declines(g3.trace);
    } else if (differs(0) || differs(2) || differs(3)) {
        failure = "a product of the group differs in bits from the product alone";
    }
    report("group of three", failure);

    const computed gs = compute(backend, split);
    failure.clear();
    if (!gs.ok || gs.products != 2 || int4_line(gs.trace, "out_0").empty() || !int4_line(gs.trace, "out_1").empty() ||
        int4_line(gs.trace, "out_2").empty()) {
        failure = "the refused weight between two admitted ones was not kept apart" + declines(gs.trace);
    } else if (differs(0) || differs(2) ||
               !(worst_row_error(read(out[1]), ns[1], reference(bytes[1], 1, x, m, false), 1, m) <= 5e-2)) {
        failure = "a product differs from the product alone, or the refused one from the reference";
    }
    report("group with a refused weight", failure);
}

// A decode graph (its first MUL_MAT has one row, which is not the route's) that also holds a product of `batch` rows,
// computed four times on a backend of its own with new activations each time: the second compute records it and the
// later ones replay it.
void run_replay_case(ggml_backend_t backend, int64_t batch) {
    const std::string label = "replay rows=" + std::to_string(batch);
    const int64_t     k = 6656, n = 256;

    const std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> replay(ggml_backend_sycl_init(0), ggml_backend_free);
    if (!replay || !ggml_sycl::test_backend_supports_graphs(replay.get()) ||
        ggml_sycl::test_backend_graphs_disabled(replay.get())) {
        report(label, "no second backend, or graphs are off for it");
        return;
    }
    fixture            fx;
    const weight_bytes bytes     = make_weight(k, n, 31);
    ggml_tensor *      w         = fx.weight(bytes, "blk.0.ffn_gate.weight");
    ggml_tensor *      one_in    = fx.input(k, 1, "one_in");
    ggml_tensor *      rows_in   = fx.input(k, batch, "rows_in");
    ggml_tensor *      eager_in  = fx.input(k, batch, "eager_in");
    ggml_tensor *      one_out   = fx.product(w, one_in, "one_out");
    ggml_tensor *      rows_out  = fx.product(w, rows_in, "rows_out");
    ggml_tensor *      eager_out = fx.product(w, eager_in, "eager_out");
    ggml_cgraph *      mixed     = fx.graph({ one_out, rows_out });
    ggml_cgraph *      eager     = fx.graph({ eager_out });
    fx.alloc(backend);

    for (uint32_t pass = 0; pass < 4; ++pass) {
        const std::vector<float> x = make_activations(k, batch, 40 + pass);
        set_rows(one_in, x, 1);  // row 0 is all zero
        set_rows(rows_in, x, 0);
        set_rows(eager_in, x, 0);
        const computed want = compute(backend, eager);
        const computed got  = compute(replay.get(), mixed);
        if (!want.ok || !got.ok || want.products != 1) {
            report(label, "compute " + std::to_string(pass) + " failed" + declines(got.trace));
            return;
        }
        // The first compute warms up and the second records: their route lines say what is recorded.
        if (pass < 2) {
            const std::string flag = pass == 1 ? " recorded=1" : " recorded=0";
            if (got.products != 1 || !int4_line(got.trace, "one_out").empty() ||
                int4_line(got.trace, "rows_out").find(flag) == std::string::npos) {
                report(label, "compute " + std::to_string(pass) + " did not submit the rows alone on the int4 route" +
                                  flag + declines(got.trace));
                return;
            }
        }
        const std::vector<float> a = read(rows_out);
        const std::vector<float> b = read(eager_out);
        const std::vector<float> o = read(one_out);
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            report(label, "compute " + std::to_string(pass) + " differs in bits from the eager product");
            return;
        }
        const std::vector<float> row1(x.begin() + k, x.begin() + 2 * k);
        const double             error = worst_row_error(o, n, reference(bytes, 1, row1, 1, false), 1, 1);
        if (!(error <= 5e-2)) {
            report(label, "compute " + std::to_string(pass) + ": the one-row product is " + std::to_string(error) +
                              " (rms) off the reference");
            return;
        }
    }
    // A recording that fails leaves the computes to run directly, with the right bits: only the count tells.
    const uint64_t replays = ggml_sycl::test_backend_graph_replay_count(replay.get());
    report(label + " replayed_computes=" + std::to_string(replays),
           replays > 0 ? "" : "four computes of one graph replayed none");

    // The weight is written again under the recording, with unequal scales. The int4 route must give it up, and the
    // recording, which holds the int4 product, must go: a replay of it submits nothing that the product count or the
    // trace shows, so the replay count is what tells.
    const weight_bytes unequal = make_unequal_weight(bytes);
    ggml_backend_tensor_set(w, unequal.blocks.data(), 0, unequal.blocks.size());
    const std::vector<float> x = make_activations(k, batch, 50);
    set_rows(one_in, x, 1);
    set_rows(rows_in, x, 0);
    const computed first = compute(replay.get(), mixed);
    if (!first.ok || ggml_sycl::test_backend_graph_replay_count(replay.get()) != replays) {
        report(label + " rewritten",
               "the first compute after the rewrite failed or replayed the recording" + declines(first.trace));
        return;
    }
    const computed second = compute(replay.get(), mixed);
    for (const computed * got : { &first, &second }) {
        if (!got->ok || got->products != 0 || !int4_line(got->trace, "rows_out").empty()) {
            report(label + " rewritten", "the int4 route took the rewritten weight" + declines(got->trace));
            return;
        }
    }
    // Which bytes the ordinary kernels read after a write to a loaded weight is not this route's doing and is not
    // asserted: a model load stages a copy of a weight under a key that a write does not change. The distances say.
    const std::vector<float> rows = read(rows_out);
    std::printf("INFO %s: after the rewrite the rows are %.3g (rms) from the new weight, %.3g from the old\n",
                label.c_str(), worst_row_error(rows, n, reference(unequal, 1, x, batch, false), 1, batch),
                worst_row_error(rows, n, reference(bytes, 1, x, batch, false), 1, batch));
    report(label + " rewritten", "");
}

// A cleared weight loses its record: the route must not take it until it is written again, although the zeroed scales
// are all equal. The product before the clear is the control.
void run_clear_case(ggml_backend_t backend) {
    const std::string  label = "clear";
    const int64_t      k = 256, n = 64, m = 4;
    const weight_bytes bytes = make_weight(k, n, 41);
    fixture            fx;
    ggml_tensor *      w   = fx.weight(bytes, "blk.0.attn_v.weight");
    ggml_tensor *      in  = fx.input(k, m, "in");
    ggml_tensor *      out = fx.product(w, in, "out");
    ggml_cgraph *      g   = fx.graph({ out });
    fx.alloc(backend);

    const std::vector<float> x = make_activations(k, m, 17);
    set_rows(in, x, 0);
    const computed before = compute(backend, g);
    ggml_backend_buffer_clear(fx.weights[0], 0);
    const computed after = compute(backend, g);
    if (!before.ok || before.products != 1) {
        report(label, "the product before the clear did not take the int4 route" + declines(before.trace));
    } else if (!after.ok || after.products != 0 || !int4_line(after.trace, "out").empty()) {
        report(label, "the int4 route took the cleared weight" + declines(after.trace));
    } else {
        report(label, "");
    }
}

bool battlemage_present() {
    namespace ex = sycl::ext::oneapi::experimental;
    for (const sycl::device & d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        const auto arch = d.get_info<ex::info::device::architecture>();
        if (arch == ex::architecture::intel_gpu_bmg_g31 || arch == ex::architecture::intel_gpu_bmg_g21) {
            return true;
        }
    }
    return false;
}

// `--route <default|on|off|forced-kernel|forced-mmq>`: what the library says about the route in a process started that
// way. The answer is read once a process, so each way is a run of its own. It asks no device.
int run_route_mode(const std::string & mode) {
    unsetenv("GGML_SYCL_Q4_K_INT4_ROWS");
    unsetenv("GGML_SYCL_FORCE_KERNEL");
    unsetenv("GGML_SYCL_FORCE_MMQ");
    if (mode != "default" && mode != "on" && mode != "off" && mode != "forced-kernel" && mode != "forced-mmq") {
        std::printf("FAILED: unknown --route mode %s\n", mode.c_str());
        return 1;
    }
    if (mode != "default") {
        setenv("GGML_SYCL_Q4_K_INT4_ROWS", mode == "off" ? "0" : "1", 1);
    }
    if (mode == "forced-kernel") {
        setenv("GGML_SYCL_FORCE_KERNEL", "MMVQ_AOS", 1);
    } else if (mode == "forced-mmq") {
        setenv("GGML_SYCL_FORCE_MMQ", "1", 1);
    }
    const bool want = mode == "on" || (mode == "default" && ggml_sycl_q4_int4_default_on);
    const bool got  = ggml_sycl::test_q4_int4_route_enabled();
    std::printf("%s: route %s: enabled=%d, wanted %d\n", got == want ? "PASS" : "FAILED", mode.c_str(), got ? 1 : 0,
                want ? 1 : 0);
    return got == want ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");
    if (argc == 3 && std::strcmp(argv[1], "--route") == 0) {
        return run_route_mode(argv[2]);
    }

    setenv("GGML_SYCL_Q4_K_INT4_ROWS", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT", "1000000", 1);
    setenv("GGML_SYCL_GRAPH_DIAG", "1", 1);  // the group line of the int4 route
    // For the replay cases: graphs on, and a graph of two nodes is recorded.
    setenv("GGML_SYCL_DISABLE_GRAPH", "0", 1);
    setenv("GGML_SYCL_GRAPH_MIN_NODES", "1", 1);

    if (!battlemage_present()) {
        std::printf("SKIP: no Battlemage G31 or G21\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("FAILED: a Battlemage is present and the SYCL backend did not start on it\n");
        return 1;
    }

    std::vector<int64_t> every;
    for (int64_t m = 2; m <= 63; ++m) {
        every.push_back(m);
    }
    const std::vector<int64_t> steps = { 2, 8, 9, 11, 12, 16, 33, 63 };

    run_rows_case(backend, 256, 128, every, 1);     // one chunk of K
    run_rows_case(backend, 768, 160, every, 1);     // three
    run_rows_case(backend, 4096, 6656, every, 97);  // Glimmer's shapes, each in the split table
    run_rows_case(backend, 6656, 4096, steps, 97);
    run_rows_case(backend, 6656, 19968, steps, 997);
    run_rows_case(backend, 19968, 6656, steps, 331);
    run_outlier_case(backend);
    run_refusal_case(backend);
    run_clear_case(backend);
    run_group_case(backend);
    for (const int64_t batch : { 5, 16, 33 }) {
        run_replay_case(backend, batch);
    }

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: Q4_K int4 few-row products in the bits of two rows at a time, refusals, groups and replay\n");
    return 0;
}

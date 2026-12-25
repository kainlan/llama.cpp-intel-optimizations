// Backend test of the Q8_0 SOA scale plane stored [K/32][matrix_rows]: a Q8_0 weight is put on a SYCL buffer, the
// backend converts it to SOA, and each reader of the plane must agree with a host reference built from ggml's own
// Q8_0 dequantisation of the bytes that were set.
//
//   readback    set_tensor then get_tensor: the whole tensor and windows that start and end inside blocks, 2-D and
//               3-D, byte-exact (the backend reorders on the CPU at set_tensor and must invert it)
//   mul_mat     MUL_MAT with one activation column (the decode kernels), with 2 to 8 columns (the oneDNN arm when it
//               serves them, else the decode kernels) and with a larger batch (the prompt route), on a tile-aligned and
//               on non-aligned shapes; ops that set an accumulator precision (BF16, F32), which the oneDNN arm does not
//               serve; graphs computed again and again with new activations: one that holds a product of one column and
//               one of a few (recorded and replayed, the few on the decode kernels), one that holds only a few (never
//               recorded), and few-column graphs with one-column graphs of the same weight between them
//   get_rows    GET_ROWS with rows in mixed order, repeats included (on the device-buffer route the 1024-column
//               weight carries a dense weight's name, because an embedding of that width is not stored SOA there)
//
// MUL_MAT_ID over a Q8_0 expert weight needs the expert records a model load publishes, which this binary does not
// build; ggml/src/ggml-sycl/tests/test-moe-decode-q8-0-soa.cpp covers it, with the same old-order control.
//
// Two producers of the SOA bytes are covered. The device-buffer route (route=device-buffer) reorders on the CPU inside
// set_tensor. The cache route (route=cache) registers a host weight inside a model-load transaction and lets the
// unified cache materialize SOA on the device. A case runs on the routes that apply to it.
//
// Every case asserts the layout it means to test and fails with a message when the weight is AOS or COALESCED, so a
// pass cannot come from a kernel that never saw the new plane. Every case also carries an order-sensitivity control: a
// second host reference in which each block takes the scale an old-order reader (row-major [row][K/32]) would pick out
// of the new plane. The device result must match the true reference and must not match that one, and a case whose two
// references are closer than the tolerance fails as insensitive.
//
// The route of a MUL_MAT of 2 columns or more depends on GGML_SYCL_ONEDNN_WOQ_Q8, which the backend reads once per
// process: the registration runs this binary twice, once with the variable 1 and once with 0. The first line printed
// names it. The MUL_MAT cases read the backend's route trace: with 1, a case of 2 columns or more fails unless the
// oneDNN arm that reads the stored int8 plane ran; with 0, any case fails if it did.
//
// GPU work runs only from the lead session, one binary at a time:
//
//   source /opt/intel/oneapi/setvars.sh --force
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 GGML_SYCL_ONEDNN_WOQ_Q8=1 ./build/bin/test-sycl-q8-0-soa-kbn-backend
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 GGML_SYCL_ONEDNN_WOQ_Q8=0 ./build/bin/test-sycl-q8-0-soa-kbn-backend
//
// Exit 0: every case passed. Exit 1: a case failed. Exit 77: no usable SYCL GPU.

#include "common.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/ggml-sycl-test.hpp"
#include "ggml-sycl/q8-scale-plane.hpp"
#include "ggml.h"
#include "sycl-selector-fallback.hpp"
#include "test-skip.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t Q8_BLOCK = 32;  // elements of one Q8_0 and one Q8_1 block

struct block_q8_0_test {
    ggml_fp16_t d;
    int8_t      qs[Q8_BLOCK];
};

static_assert(sizeof(block_q8_0_test) == 34, "block_q8_0 size mismatch");

constexpr size_t BLOCK_BYTES = sizeof(block_q8_0_test);

int g_failures = 0;

void fail_case(const char * name, const char * fmt, ...) {
    char    msg[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, args);
    va_end(args);
    std::printf("FAIL [%s]: %s\n", name, msg);
    ++g_failures;
}

enum weight_route {
    ROUTE_DEVICE_BUFFER,  // device buffer, usage WEIGHTS: set_tensor reorders to SOA in place
    ROUTE_CACHE,          // host weight in a model-load transaction: the unified cache materializes SOA
};

const char * route_name(weight_route route) {
    return route == ROUTE_DEVICE_BUFFER ? "device-buffer" : "cache";
}

struct tolerance {
    float rel;
    float abs;
};

float tolerance_bound(const tolerance & tol, float ref) {
    return tol.abs + tol.rel * std::fabs(ref);
}

// ---------------------------------------------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------------------------------------------

// Scales span a factor of 256 and depend on row, block and matrix, so a reader that takes the scale of the wrong
// block changes the result a lot. The quants are not constant.
std::vector<block_q8_0_test> make_q8_0_aos(int64_t ncols, int64_t rows, int64_t mats, uint32_t seed) {
    const int64_t                      bpr = ncols / Q8_BLOCK;
    std::mt19937                       rng(seed);
    std::uniform_int_distribution<int> qdist(-120, 120);
    std::vector<block_q8_0_test>       aos(static_cast<size_t>(mats * rows * bpr));
    for (int64_t m = 0; m < mats; ++m) {
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t kb = 0; kb < bpr; ++kb) {
                block_q8_0_test & blk   = aos[static_cast<size_t>((m * rows + row) * bpr + kb)];
                const int         shift = static_cast<int>((row * 5 + kb * 3 + m * 7) % 9);
                blk.d                   = ggml_fp32_to_fp16(0.05f / static_cast<float>(1 << shift));
                for (int64_t j = 0; j < Q8_BLOCK; ++j) {
                    blk.qs[j] = static_cast<int8_t>(qdist(rng));
                }
            }
        }
    }
    return aos;
}

std::vector<float> make_activations(int64_t ncols, int64_t n, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    x(static_cast<size_t>(ncols * n));
    for (float & v : x) {
        v = dist(rng);
    }
    return x;
}

// ggml's own dequantisation of AOS blocks: the oracle for what a weight means.
std::vector<float> dequantize_aos(const std::vector<block_q8_0_test> & aos, int64_t ncols, int64_t total_rows) {
    const int64_t      bpr    = ncols / Q8_BLOCK;
    const auto *       traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float> out(static_cast<size_t>(ncols * total_rows));
    for (int64_t row = 0; row < total_rows; ++row) {
        traits->to_float(aos.data() + row * bpr, out.data() + row * ncols, ncols);
    }
    return out;
}

// Order-sensitivity control. The SOA plane the backend builds is one plane per matrix, stored [K/32][matrix_rows].
// An old-order reader indexes it as [matrix_rows][K/32], so block (m, row, kb) would take element
// (m * matrix_rows + row) * bpr + kb of the plane. This returns the AOS weight whose blocks carry exactly those
// scales, built from the plane the production host producer writes.
std::vector<block_q8_0_test> old_order_control_aos(const std::vector<block_q8_0_test> & aos,
                                                   int64_t                              ncols,
                                                   int64_t                              rows,
                                                   int64_t                              mats) {
    const int64_t        bpr        = ncols / Q8_BLOCK;
    const int64_t        total_rows = rows * mats;
    std::vector<uint8_t> soa(aos.size() * BLOCK_BYTES);
    ggml_sycl_q8_0_aos_to_soa_kbn_host(soa.data(), aos.data(), ncols, total_rows, rows);
    const uint8_t * plane = soa.data() + ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows, bpr);

    std::vector<block_q8_0_test> out = aos;
    for (int64_t m = 0; m < mats; ++m) {
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t kb = 0; kb < bpr; ++kb) {
                const int64_t ib = (m * rows + row) * bpr + kb;
                std::memcpy(&out[static_cast<size_t>(ib)].d, plane + static_cast<size_t>(ib) * sizeof(ggml_fp16_t),
                            sizeof(ggml_fp16_t));
            }
        }
    }
    return out;
}

// Transcribed from quantize_row_q8_1_ref (ggml/src/ggml-quants.c): MMVQ quantises each activation block to Q8_1
// (scale amax/127, round, scale kept as fp16) before the dot product, so the reference must do the same.
void quantize_q8_1_ref(const float * x, int64_t n, std::vector<int8_t> & qs_out, std::vector<float> & d_out) {
    const int64_t nb = n / Q8_BLOCK;
    qs_out.resize(static_cast<size_t>(n));
    d_out.resize(static_cast<size_t>(nb));
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int64_t j = 0; j < Q8_BLOCK; ++j) {
            amax = std::max(amax, std::fabs(x[i * Q8_BLOCK + j]));
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int64_t j = 0; j < Q8_BLOCK; ++j) {
            qs_out[static_cast<size_t>(i * Q8_BLOCK + j)] =
                static_cast<int8_t>(std::lround(static_cast<double>(x[i * Q8_BLOCK + j] * id)));
        }
        d_out[static_cast<size_t>(i)] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
    }
}

// Dot product of one dequantised weight row with one activation column. quantize_q8: the activation goes through
// Q8_1 first (the MMVQ kernels); otherwise it is used as F32 (the dequantising prompt route).
float dot_row(const float * w_row, const float * act, int64_t ncols, bool quantize_q8) {
    double acc = 0.0;
    if (!quantize_q8) {
        for (int64_t k = 0; k < ncols; ++k) {
            acc += static_cast<double>(w_row[k]) * static_cast<double>(act[k]);
        }
        return static_cast<float>(acc);
    }
    std::vector<int8_t> qs;
    std::vector<float>  ds;
    quantize_q8_1_ref(act, ncols, qs, ds);
    for (int64_t kb = 0; kb < ncols / Q8_BLOCK; ++kb) {
        double s = 0.0;
        for (int64_t j = 0; j < Q8_BLOCK; ++j) {
            s += static_cast<double>(w_row[kb * Q8_BLOCK + j]) *
                 static_cast<double>(qs[static_cast<size_t>(kb * Q8_BLOCK + j)]);
        }
        acc += s * static_cast<double>(ds[static_cast<size_t>(kb)]);
    }
    return static_cast<float>(acc);
}

// MUL_MAT output [rows, batch] as ggml stores it: element b * rows + r.
std::vector<float> reference_mul_mat(const std::vector<float> & w,
                                     const std::vector<float> & act,
                                     int64_t                    ncols,
                                     int64_t                    rows,
                                     int64_t                    batch,
                                     bool                       quantize_q8) {
    std::vector<float> out(static_cast<size_t>(rows * batch));
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t r = 0; r < rows; ++r) {
            out[static_cast<size_t>(b * rows + r)] =
                dot_row(w.data() + r * ncols, act.data() + b * ncols, ncols, quantize_q8);
        }
    }
    return out;
}

std::vector<float> reference_get_rows(const std::vector<float> & w, const std::vector<int32_t> & ids, int64_t ncols) {
    std::vector<float> out(ids.size() * static_cast<size_t>(ncols));
    for (size_t i = 0; i < ids.size(); ++i) {
        std::memcpy(out.data() + i * static_cast<size_t>(ncols), w.data() + static_cast<int64_t>(ids[i]) * ncols,
                    static_cast<size_t>(ncols) * sizeof(float));
    }
    return out;
}

// The one verdict every computed case ends in. got must match ref_true; ref_old is the old-order control. A case
// whose references are not at least two tolerances apart on half of the outputs cannot tell the orders apart and
// fails as insensitive.
void check_against_references(const char *               name,
                              const std::vector<float> & got,
                              const std::vector<float> & ref_true,
                              const std::vector<float> & ref_old,
                              const tolerance &          tol,
                              const char *               info) {
    if (got.empty() || got.size() != ref_true.size() || ref_old.size() != ref_true.size()) {
        fail_case(name, "missing or mis-sized output (got=%zu ref=%zu) %s", got.size(), ref_true.size(), info);
        return;
    }
    size_t separated   = 0;
    size_t violations  = 0;
    size_t old_matches = 0;
    float  max_diff    = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float bound = tolerance_bound(tol, ref_true[i]);
        const bool  apart = std::fabs(ref_true[i] - ref_old[i]) > 2.0f * bound;
        const float diff  = std::fabs(got[i] - ref_true[i]);
        if (!(diff <= bound)) {
            ++violations;
        }
        if (std::isfinite(diff)) {
            max_diff = std::max(max_diff, diff);
        }
        if (apart) {
            ++separated;
            if (std::fabs(got[i] - ref_old[i]) <= bound) {
                ++old_matches;
            }
        }
    }
    const bool sensitive = separated * 2 >= got.size();
    const bool ok        = violations == 0 && sensitive && old_matches == 0;
    std::printf(
        "%s [%s] %s: n=%zu max_diff=%.3e violations=%zu separated=%zu old_order_matches=%zu (tol rel=%.1e abs=%.1e)\n",
        ok ? "OK  " : "FAIL", name, info, got.size(), max_diff, violations, separated, old_matches, tol.rel, tol.abs);
    if (!ok) {
        if (!sensitive) {
            std::printf(
                "     the true and the old-order reference differ by more than 2 tolerances on only %zu of %zu "
                "outputs: the case cannot tell the orders apart\n",
                separated, got.size());
        }
        if (violations != 0) {
            std::printf("     the device result does not match the true reference on %zu outputs\n", violations);
        }
        if (old_matches != 0) {
            std::printf(
                "     the device result matches the OLD-ORDER reference on %zu outputs: a reader still takes "
                "the scale of the wrong block\n",
                old_matches);
        }
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fixture: one Q8_0 weight on the SYCL backend, with the tensors of the op under test
// ---------------------------------------------------------------------------------------------------------------

ggml_backend_buffer_t alloc_tensor_buffer(ggml_backend_buffer_type_t buft,
                                          ggml_tensor *              tensor,
                                          ggml_backend_buffer_usage  usage) {
    const size_t          size   = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (!buffer) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buffer, usage);
    ggml_backend_tensor_alloc(buffer, tensor, ggml_backend_buffer_get_base(buffer));
    return buffer;
}

struct weight_fixture {
    ggml_backend_t        backend;
    weight_route          route;
    const char *          case_name;
    ggml_context *        ctx          = nullptr;
    ggml_tensor *         weight       = nullptr;
    ggml_backend_buffer_t weight_buf   = nullptr;
    ggml_backend_buffer_t other_buf    = nullptr;
    bool                  model_loaded = false;
    ggml_sycl_model_token model{};

    // The layout override has to outlive every set_tensor and every compute of the case.
    ggml_sycl::test_layout_override_guard layout_guard{ GGML_LAYOUT_SOA };

    weight_fixture(ggml_backend_t backend_, weight_route route_, const char * case_name_) :
        backend(backend_),
        route(route_),
        case_name(case_name_) {
        ggml_sycl::test_clear_host_weight_registry();
        ggml_init_params params = {
            /*.mem_size   =*/1 << 20,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
    }

    ~weight_fixture() {
        if (weight_buf) {
            ggml_backend_buffer_free(weight_buf);
        }
        if (other_buf) {
            ggml_backend_buffer_free(other_buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (model_loaded) {
            (void) ggml_backend_sycl_model_unloaded_token(model);
        }
    }

    weight_fixture(const weight_fixture &)             = delete;
    weight_fixture & operator=(const weight_fixture &) = delete;

    bool make_weight(const char * weight_name, int64_t ncols, int64_t rows, int64_t mats) {
        if (!ctx) {
            fail_case(case_name, "ggml_init failed");
            return false;
        }
        weight = mats > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, ncols, rows, mats) :
                            ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ncols, rows);
        ggml_set_name(weight, weight_name);
        return true;
    }

    // Allocates the weight (and every other tensor of the context) and uploads the AOS bytes by the route. The other
    // tensors are allocated only when alloc_others is set: a readback case has none.
    bool upload(const std::vector<block_q8_0_test> & aos, bool alloc_others) {
        ggml_backend_buffer_type_t weight_buft =
            route == ROUTE_CACHE ? ggml_backend_sycl_host_buffer_type() : ggml_backend_get_default_buffer_type(backend);
        weight_buf = alloc_tensor_buffer(weight_buft, weight, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (!weight_buf) {
            fail_case(case_name, "weight buffer allocation failed");
            return false;
        }
        if (alloc_others) {
            other_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!other_buf) {
                fail_case(case_name, "buffer allocation for the op tensors failed");
                return false;
            }
        }
        const size_t nbytes = aos.size() * BLOCK_BYTES;
        if (route == ROUTE_DEVICE_BUFFER) {
            ggml_backend_tensor_set(weight, aos.data(), 0, nbytes);
            ggml_backend_synchronize(backend);
            return true;
        }
        // Host-weight registration is honoured only inside a model-load transaction, and that transaction is the only
        // producer of a dense-weight cache entry.
        ggml_sycl_load_txn load{};
        if (ggml_backend_sycl_model_load_begin(&load) != GGML_SYCL_LIFECYCLE_OK) {
            fail_case(case_name, "model_load_begin failed");
            return false;
        }
        if (ggml_backend_dev_t dev = ggml_backend_get_device(backend)) {
            ggml_backend_sycl_register_host_weight_tensor(dev, weight);
        }
        ggml_backend_tensor_set(weight, aos.data(), 0, nbytes);
        if (ggml_backend_sycl_model_load_end(load, true, &model) != GGML_SYCL_LIFECYCLE_OK) {
            fail_case(case_name, "model_load_end failed");
            return false;
        }
        model_loaded = true;
        // The AOS staging bytes are zeroed so a kernel that reads them instead of the materialized plane cannot pass
        // by accident.
        std::memset(weight->data, 0, ggml_nbytes(weight));
        return true;
    }

    // True when the weight is stored SOA; prints a FAIL naming what it found otherwise.
    bool assert_soa(const char * when) {
        if (route == ROUTE_DEVICE_BUFFER) {
            const ggml_sycl::test_tensor_layout_records rec = ggml_sycl::test_get_tensor_layout_records(weight);
            if (!rec.has_extra) {
                fail_case(case_name, "%s: the weight has no SYCL extra, so no layout record", when);
                return false;
            }
            if (rec.own_range_layout != GGML_LAYOUT_SOA) {
                fail_case(case_name, "%s: the weight's own range is %s, not soa: the case did not run on SOA", when,
                          ggml_sycl::test_layout_name(rec.own_range_layout));
                return false;
            }
            return true;
        }
        auto resolved = ggml_sycl_resolve(weight, 0);
        if (!resolved || resolved.layout != GGML_LAYOUT_SOA) {
            fail_case(case_name, "%s: the cache resolved layout %d, not soa (%d): the case did not run on SOA", when,
                      resolved ? static_cast<int>(resolved.layout) : -1, static_cast<int>(GGML_LAYOUT_SOA));
            return false;
        }
        return true;
    }

    bool compute(ggml_tensor * out) {
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        return compute_graph(graph);
    }

    bool compute_graph(ggml_cgraph * graph) {
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);
        if (status != GGML_STATUS_SUCCESS) {
            fail_case(case_name, "graph compute failed (status=%d)", static_cast<int>(status));
            return false;
        }
        return true;
    }
};

std::vector<float> read_f32(const ggml_tensor * t) {
    std::vector<float> out(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return out;
}

std::string case_label(const char * what, weight_route route, int64_t ncols, int64_t rows, int64_t extra) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s route=%s k=%lld rows=%lld n=%lld", what, route_name(route),
                  static_cast<long long>(ncols), static_cast<long long>(rows), static_cast<long long>(extra));
    return buf;
}

// ---------------------------------------------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------------------------------------------

struct window {
    size_t offset;
    size_t size;
};

// Set, then read back whole and by windows that do not align to rows or blocks. The backend reorders on the CPU at
// set_tensor and must invert it for any reader.
void run_readback_case(ggml_backend_t backend, const char * label, int64_t ncols, int64_t rows, int64_t mats) {
    std::string    name = std::string("readback ") + label;
    // A 3-D weight carries an expert tensor's name, the way libllama names it.
    weight_fixture fx(backend, ROUTE_DEVICE_BUFFER, name.c_str());
    if (!fx.make_weight(mats > 1 ? "blk.0.ffn_down_exps.weight" : "blk.0.attn_q.weight", ncols, rows, mats)) {
        return;
    }
    const std::vector<block_q8_0_test> aos = make_q8_0_aos(ncols, rows, mats, 11);
    if (!fx.upload(aos, false) || !fx.assert_soa("after set_tensor")) {
        return;
    }

    const size_t    total     = aos.size() * BLOCK_BYTES;
    const size_t    row_bytes = static_cast<size_t>(ncols / Q8_BLOCK) * BLOCK_BYTES;
    const uint8_t * want      = reinterpret_cast<const uint8_t *>(aos.data());
    const window    windows[] = {
        { 0,                           total             }, // the whole tensor
        { 17,                          row_bytes * 2 + 5 }, // starts and ends inside blocks, crosses a row
        { row_bytes - 3,               7                 }, // straddles a row boundary
        { row_bytes + BLOCK_BYTES + 1, row_bytes         }, // one row's worth, offset inside a block
        { total - 3,                   3                 }, // the last three bytes
        { 0,                           BLOCK_BYTES       }, // one block
    };
    bool ok = true;
    for (const window & w : windows) {
        if (w.offset + w.size > total) {
            continue;
        }
        std::vector<uint8_t> got(w.size, 0xA5);
        ggml_backend_tensor_get(fx.weight, got.data(), w.offset, w.size);
        for (size_t i = 0; i < w.size; ++i) {
            if (got[i] != want[w.offset + i]) {
                fail_case(name.c_str(), "read of [%zu, %zu): byte %zu is 0x%02x, want 0x%02x", w.offset,
                          w.offset + w.size, i, static_cast<unsigned>(got[i]),
                          static_cast<unsigned>(want[w.offset + i]));
                ok = false;
                break;
            }
        }
    }
    if (ok && fx.assert_soa("after the reads")) {
        std::printf("OK   [%s] layout=soa k=%lld rows=%lld matrices=%lld: whole tensor and %zu windows byte-exact\n",
                    name.c_str(), static_cast<long long>(ncols), static_cast<long long>(rows),
                    static_cast<long long>(mats), sizeof(windows) / sizeof(windows[0]));
    }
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

bool woq_env_on() {
    const char * env = std::getenv("GGML_SYCL_ONEDNN_WOQ_Q8");
    return !env || std::atoi(env) != 0;
}

// What a MUL_MAT of `batch` columns over a Q8_0 SOA weight meets. One column runs the decode kernels against Q8_1
// activations. 2 to 8 columns run the oneDNN arm when it serves them (the int8 plane against F16 activations), else the
// decode kernels. A larger batch runs the arm, or with the variable 0 the f16 dequant; both take the activations
// unquantised. An op that sets an accumulator precision meets Q8_1 activations at every batch (MMVQ, then MMQ_SOA).
struct mul_mat_expect {
    bool      onednn_route;  // ONEDNN_SOA: activations not quantised to 8 bits
    tolerance tol;
};

// In a graph that may be recorded (`recordable`: one whose first product has one column) 2 to 8 columns keep the
// decode kernels, so that the arm's oneDNN execute stays out of the command graph.
mul_mat_expect expected_route(int64_t batch, bool prec_set, bool recordable = false) {
    const bool      onednn = !prec_set && (batch > 8 || (batch > 1 && !recordable && woq_env_on()));
    const tolerance tol    = onednn ? tolerance{ 1e-2f, 5e-2f } : tolerance{ 1e-3f, 1e-2f };
    return { onednn, tol };
}

// Which arm served the MUL_MAT. With GGML_SYCL_ONEDNN_WOQ_Q8 on, a case of 2 columns or more must have run the oneDNN
// arm that reads the stored int8 plane; with it off, no case may have, nor may one of a single column, one whose op
// sets an accumulator precision, or one of up to 8 columns in a graph that may be recorded. Numerics alone do not tell:
// the dequantising fallback gives the same result.
void check_woq_arm(const char *        name,
                   const std::string & trace,
                   int64_t             ncols,
                   int64_t             rows,
                   int64_t             batch,
                   bool                prec_set,
                   bool                recordable = false) {
    const bool        want_woq = woq_env_on() && expected_route(batch, prec_set, recordable).onednn_route;
    const std::string shape =
        " M=" + std::to_string(batch) + " K=" + std::to_string(ncols) + " N=" + std::to_string(rows) + " arm=woq_q8";
    bool        ran = false;
    std::string seen;
    for (size_t at = 0; at < trace.size();) {
        size_t end             = trace.find('\n', at);
        end                    = end == std::string::npos ? trace.size() : end;
        const std::string line = trace.substr(at, end - at);
        at                     = end + 1;
        if (line.find("[MUL-MAT-ROUTE] onednn_woq_q8 ") == std::string::npos) {
            continue;
        }
        seen += "     " + line + "\n";
        ran = ran || line.find(shape) != std::string::npos;
    }
    if (want_woq ? ran : seen.find("arm=woq_q8") == std::string::npos) {
        return;
    }
    fail_case(name, "%s",
              want_woq   ? "GGML_SYCL_ONEDNN_WOQ_Q8 is on and the oneDNN WoQ arm did not run" :
              prec_set   ? "the op sets an accumulator precision and the oneDNN WoQ arm ran" :
              recordable ? "a product in a graph that may be recorded ran the oneDNN WoQ arm" :
              batch == 1 ? "a product of one column ran the oneDNN WoQ arm" :
                           "GGML_SYCL_ONEDNN_WOQ_Q8 is off and the oneDNN WoQ arm ran");
    std::printf("%s", seen.empty() ? "     (no onednn_woq_q8 trace line)\n" : seen.c_str());
}

void run_mul_mat_case(ggml_backend_t backend,
                      weight_route   route,
                      int64_t        ncols,
                      int64_t        rows,
                      int64_t        batch,
                      ggml_prec      prec = GGML_PREC_UNDEFINED) {
    const bool        prec_set = prec != GGML_PREC_UNDEFINED;
    const std::string name     = case_label("mul_mat", route, ncols, rows, batch) +
                             (prec_set ? " prec=" + std::to_string(static_cast<int>(prec)) : std::string());
    weight_fixture fx(backend, route, name.c_str());
    if (!fx.make_weight("blk.0.attn_q.weight", ncols, rows, 1)) {
        return;
    }
    ggml_tensor * input = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, ncols, batch);
    ggml_set_name(input, "q8_kbn_input");
    ggml_tensor * out = ggml_mul_mat(fx.ctx, fx.weight, input);
    if (prec_set && !ggml_prec_set_acc(out, prec)) {
        fail_case(name.c_str(), "ggml_prec_set_acc refused the op");
        return;
    }

    const std::vector<block_q8_0_test> aos     = make_q8_0_aos(ncols, rows, 1, 21);
    const std::vector<block_q8_0_test> old_aos = old_order_control_aos(aos, ncols, rows, 1);
    const std::vector<float>           act     = make_activations(ncols, batch, 22);
    if (!fx.upload(aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    ggml_backend_tensor_set(input, act.data(), 0, act.size() * sizeof(float));
    stderr_capture capture;
    if (!capture.capturing()) {
        fail_case(name.c_str(), "stderr capture failed (tmpfile or dup), so the arm check has no trace");
        return;
    }
    const bool        computed = fx.compute(out);
    const std::string trace    = capture.finish();
    if (!computed || !fx.assert_soa("after compute")) {
        return;
    }

    const mul_mat_expect     expect = expected_route(batch, prec_set);
    const std::vector<float> ref_true =
        reference_mul_mat(dequantize_aos(aos, ncols, rows), act, ncols, rows, batch, !expect.onednn_route);
    const std::vector<float> ref_old =
        reference_mul_mat(dequantize_aos(old_aos, ncols, rows), act, ncols, rows, batch, !expect.onednn_route);
    check_against_references(name.c_str(), read_f32(out), ref_true, ref_old, expect.tol,
                             expect.onednn_route ? "onednn-route" : "q8_1-route");
    check_woq_arm(name.c_str(), trace, ncols, rows, batch, prec_set);
}

// A backend context of its own. A recorded graph is keyed by the graph's shapes, so on a shared context a later case
// of the same shapes could replay an earlier case's recording against that case's buffers. Declared before the fixture,
// so the fixture's buffers are freed first.
struct own_backend {
    ggml_backend_t backend = ggml_backend_sycl_init(0);

    own_backend() = default;

    ~own_backend() {
        if (backend) {
            ggml_backend_free(backend);
        }
    }

    own_backend(const own_backend &)             = delete;
    own_backend & operator=(const own_backend &) = delete;
};

// One MUL_MAT of `batch` columns over the fixture's weight: its activations and its result.
struct product {
    int64_t       batch = 0;
    ggml_tensor * input = nullptr;
    ggml_tensor * out   = nullptr;

    product(const weight_fixture & fx, int64_t ncols, int64_t batch_, const char * input_name) : batch(batch_) {
        input = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, ncols, batch);
        ggml_set_name(input, input_name);
        out = ggml_mul_mat(fx.ctx, fx.weight, input);
    }
};

// The weight's bytes and the values the two references are computed from.
struct weight_values {
    std::vector<block_q8_0_test> aos;
    std::vector<float>           w;
    std::vector<float>           w_old;

    weight_values(int64_t ncols, int64_t rows, uint32_t seed) :
        aos(make_q8_0_aos(ncols, rows, 1, seed)),
        w(dequantize_aos(aos, ncols, rows)),
        w_old(dequantize_aos(old_order_control_aos(aos, ncols, rows, 1), ncols, rows)) {}
};

// New activations for every product of the graph, one compute, each result against its references, and the arm check
// on the compute's trace. `recordable` says the graph's first product has one column.
bool compute_products(weight_fixture &               fx,
                      ggml_cgraph *                  graph,
                      const std::vector<product *> & products,
                      const weight_values &          values,
                      const std::string &            name,
                      int64_t                        ncols,
                      int64_t                        rows,
                      uint32_t                       seed,
                      bool                           recordable) {
    std::vector<std::vector<float>> acts;
    for (const product * p : products) {
        acts.push_back(make_activations(ncols, p->batch, seed + static_cast<uint32_t>(acts.size())));
        ggml_backend_tensor_set(p->input, acts.back().data(), 0, acts.back().size() * sizeof(float));
    }
    stderr_capture capture;
    if (!capture.capturing()) {
        fail_case(name.c_str(), "stderr capture failed (tmpfile or dup), so the arm check has no trace");
        return false;
    }
    const bool        computed = fx.compute_graph(graph);
    const std::string trace    = capture.finish();
    if (!computed) {
        return false;
    }
    for (size_t i = 0; i < products.size(); ++i) {
        const int64_t        batch  = products[i]->batch;
        const mul_mat_expect expect = expected_route(batch, false, recordable);
        check_against_references((name + " n=" + std::to_string(batch)).c_str(), read_f32(products[i]->out),
                                 reference_mul_mat(values.w, acts[i], ncols, rows, batch, !expect.onednn_route),
                                 reference_mul_mat(values.w_old, acts[i], ncols, rows, batch, !expect.onednn_route),
                                 expect.tol, expect.onednn_route ? "onednn-route" : "q8_1-route");
    }
    // In a graph that may be recorded no product runs the arm, so one product's check covers the whole trace; any
    // other graph here holds one product.
    check_woq_arm(name.c_str(), trace, ncols, rows, products.back()->batch, false, recordable);
    return true;
}

bool graphs_on(ggml_backend_t backend) {
    return ggml_sycl::test_backend_supports_graphs(backend) && !ggml_sycl::test_backend_graphs_disabled(backend);
}

// A graph whose first product has one column and whose second has a few, computed four times with new activations: the
// second compute records it and the later ones replay it (main lowers GGML_SYCL_GRAPH_MIN_NODES so that a graph this
// small is recorded). The few columns keep the decode kernels.
void run_mul_mat_mixed_replay_case(weight_route route, int64_t ncols, int64_t rows, int64_t batch) {
    const std::string name = case_label("mul_mat_mixed_replay", route, ncols, rows, batch);
    own_backend       own;
    if (!own.backend) {
        fail_case(name.c_str(), "no second backend context");
        return;
    }
    weight_fixture fx(own.backend, route, name.c_str());
    if (!fx.make_weight("blk.0.attn_q.weight", ncols, rows, 1)) {
        return;
    }
    product       one(fx, ncols, 1, "q8_kbn_input_mixed_1");
    product       few(fx, ncols, batch, "q8_kbn_input_mixed_n");
    ggml_cgraph * graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(graph, one.out);
    ggml_build_forward_expand(graph, few.out);

    const weight_values values(ncols, rows, 51);
    if (!fx.upload(values.aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    for (uint32_t pass = 0; pass < 4; ++pass) {
        if (!compute_products(fx, graph, { &one, &few }, values, name + " pass=" + std::to_string(pass), ncols, rows,
                              60 + 2 * pass, true)) {
            return;
        }
    }
    const uint64_t replays = ggml_sycl::test_backend_graph_replay_count(own.backend);
    std::printf("     [%s] replayed computes: %llu (graphs %s)\n", name.c_str(),
                static_cast<unsigned long long>(replays), graphs_on(own.backend) ? "on" : "off");
    if (graphs_on(own.backend) && replays == 0) {
        fail_case(name.c_str(), "four computes of one graph replayed none");
    }
}

// A graph that holds only a few columns is a prompt graph: it runs the arm and is never recorded.
void run_mul_mat_few_replay_case(weight_route route, int64_t ncols, int64_t rows, int64_t batch) {
    const std::string name = case_label("mul_mat_few_replay", route, ncols, rows, batch);
    own_backend       own;
    if (!own.backend) {
        fail_case(name.c_str(), "no second backend context");
        return;
    }
    weight_fixture fx(own.backend, route, name.c_str());
    if (!fx.make_weight("blk.0.attn_q.weight", ncols, rows, 1)) {
        return;
    }
    product       few(fx, ncols, batch, "q8_kbn_input_few");
    ggml_cgraph * graph = ggml_new_graph(fx.ctx);
    ggml_build_forward_expand(graph, few.out);

    const weight_values values(ncols, rows, 52);
    if (!fx.upload(values.aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    for (uint32_t pass = 0; pass < 4; ++pass) {
        if (!compute_products(fx, graph, { &few }, values, name + " pass=" + std::to_string(pass), ncols, rows,
                              70 + pass, false)) {
            return;
        }
    }
    const uint64_t replays = ggml_sycl::test_backend_graph_replay_count(own.backend);
    if (replays != 0) {
        fail_case(name.c_str(), "a graph of a few columns replayed %llu computes",
                  static_cast<unsigned long long>(replays));
    }
}

// Graphs of 2, 3 and 4 columns with one-column graphs of the same weight between them on one context. A one-column graph
// runs twice before each, so that it can be recorded again: the prompt graph drops the recording.
void run_mul_mat_alternating_case(weight_route route, int64_t ncols, int64_t rows) {
    const std::string name = case_label("mul_mat_alternating", route, ncols, rows, 0);
    own_backend       own;
    if (!own.backend) {
        fail_case(name.c_str(), "no second backend context");
        return;
    }
    weight_fixture fx(own.backend, route, name.c_str());
    if (!fx.make_weight("blk.0.attn_q.weight", ncols, rows, 1)) {
        return;
    }
    product                    one(fx, ncols, 1, "q8_kbn_input_alt_1");
    std::vector<product>       few       = { product(fx, ncols, 2, "q8_kbn_input_alt_2"),
                                             product(fx, ncols, 3, "q8_kbn_input_alt_3"),
                                             product(fx, ncols, 4, "q8_kbn_input_alt_4") };
    ggml_cgraph *              one_graph = ggml_new_graph(fx.ctx);
    std::vector<ggml_cgraph *> few_graphs;
    ggml_build_forward_expand(one_graph, one.out);
    for (const product & p : few) {
        few_graphs.push_back(ggml_new_graph(fx.ctx));
        ggml_build_forward_expand(few_graphs.back(), p.out);
    }

    const weight_values values(ncols, rows, 53);
    if (!fx.upload(values.aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    uint32_t seed = 80;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < few.size(); ++i) {
            const std::string step = name + " pass=" + std::to_string(pass) + " before=" + std::to_string(few[i].batch);
            for (int k = 0; k < 2; ++k) {
                if (!compute_products(fx, one_graph, { &one }, values, step, ncols, rows, seed++, true)) {
                    return;
                }
            }
            const uint64_t before = ggml_sycl::test_backend_graph_replay_count(own.backend);
            if (!compute_products(fx, few_graphs[i], { &few[i] }, values, step, ncols, rows, seed++, false)) {
                return;
            }
            if (ggml_sycl::test_backend_graph_replay_count(own.backend) != before) {
                fail_case(step.c_str(), "a graph of a few columns was replayed");
            }
        }
    }
    std::printf("     [%s] replayed one-column computes: %llu (graphs %s)\n", name.c_str(),
                static_cast<unsigned long long>(ggml_sycl::test_backend_graph_replay_count(own.backend)),
                graphs_on(own.backend) ? "on" : "off");
}

// A prompt through a 3-D weight runs one GEMM per matrix, each on its own rows of the one stored plane. The WoQ arm
// takes whole weights only, so the f16 dequant serves every matrix.
void run_mul_mat_3d_case(ggml_backend_t backend,
                         weight_route   route,
                         int64_t        ncols,
                         int64_t        rows,
                         int64_t        mats,
                         int64_t        batch) {
    const std::string name = case_label("mul_mat_3d", route, ncols, rows, batch);
    weight_fixture    fx(backend, route, name.c_str());
    if (!fx.make_weight("blk.0.attn_k_b.weight", ncols, rows, mats)) {
        return;
    }
    ggml_tensor * input = ggml_new_tensor_3d(fx.ctx, GGML_TYPE_F32, ncols, batch, mats);
    ggml_set_name(input, "q8_kbn_input_3d");
    ggml_tensor * out = ggml_mul_mat(fx.ctx, fx.weight, input);

    const std::vector<block_q8_0_test> aos     = make_q8_0_aos(ncols, rows, mats, 41);
    const std::vector<block_q8_0_test> old_aos = old_order_control_aos(aos, ncols, rows, mats);
    const std::vector<float>           act     = make_activations(ncols, batch * mats, 42);
    if (!fx.upload(aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    ggml_backend_tensor_set(input, act.data(), 0, act.size() * sizeof(float));
    stderr_capture capture;
    if (!capture.capturing()) {
        fail_case(name.c_str(), "stderr capture failed (tmpfile or dup), so the arm check has no trace");
        return;
    }
    const bool        computed = fx.compute(out);
    const std::string trace    = capture.finish();
    if (!computed || !fx.assert_soa("after compute")) {
        return;
    }
    if (trace.find("arm=woq_q8") != std::string::npos) {
        fail_case(name.c_str(), "the oneDNN WoQ arm ran on one matrix of a 3-D weight");
    }

    const std::vector<float> w     = dequantize_aos(aos, ncols, rows * mats);
    const std::vector<float> w_old = dequantize_aos(old_aos, ncols, rows * mats);
    std::vector<float>       ref_true;
    std::vector<float>       ref_old;
    for (int64_t m = 0; m < mats; ++m) {
        const std::vector<float> a(act.begin() + m * batch * ncols, act.begin() + (m + 1) * batch * ncols);
        for (const bool old_order : { false, true }) {
            const std::vector<float> & src = old_order ? w_old : w;
            const std::vector<float>   wm(src.begin() + m * rows * ncols, src.begin() + (m + 1) * rows * ncols);
            const std::vector<float>   r = reference_mul_mat(wm, a, ncols, rows, batch, false);
            std::vector<float> &       d = old_order ? ref_old : ref_true;
            d.insert(d.end(), r.begin(), r.end());
        }
    }
    check_against_references(name.c_str(), read_f32(out), ref_true, ref_old, tolerance{ 1e-2f, 5e-2f },
                             "prompt-route 3d");
}

void run_get_rows_case(ggml_backend_t backend, weight_route route, int64_t ncols, int64_t rows) {
    const std::string name = case_label("get_rows", route, ncols, rows, 0);
    weight_fixture    fx(backend, route, name.c_str());
    // A 1024-column token_embd is stored coalesced in a device buffer and the layout switch does not cover it, so
    // that shape goes in under a dense weight's name there; the cache route keeps the embedding name.
    const bool        dense_name  = route == ROUTE_DEVICE_BUFFER && ncols == 1024;
    const char *      weight_name = dense_name ? "blk.0.attn_q.weight" : "token_embd.weight";
    if (!fx.make_weight(weight_name, ncols, rows, 1)) {
        return;
    }
    // Mixed order, the first and the last row, and a repeat.
    std::vector<int32_t> ids   = { static_cast<int32_t>(rows - 1), 0, 5, 5, static_cast<int32_t>(rows / 2), 1,
                                   static_cast<int32_t>(rows - 2), 3 };
    ggml_tensor *        ids_t = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_I32, static_cast<int64_t>(ids.size()));
    ggml_set_name(ids_t, "q8_kbn_ids");
    ggml_tensor * out = ggml_get_rows(fx.ctx, fx.weight, ids_t);

    const std::vector<block_q8_0_test> aos     = make_q8_0_aos(ncols, rows, 1, 31);
    const std::vector<block_q8_0_test> old_aos = old_order_control_aos(aos, ncols, rows, 1);
    if (!fx.upload(aos, true) || !fx.assert_soa("after upload")) {
        return;
    }
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(int32_t));
    if (!fx.compute(out) || !fx.assert_soa("after compute")) {
        return;
    }
    const std::vector<float> ref_true = reference_get_rows(dequantize_aos(aos, ncols, rows), ids, ncols);
    const std::vector<float> ref_old  = reference_get_rows(dequantize_aos(old_aos, ncols, rows), ids, ncols);
    check_against_references(name.c_str(), read_f32(out), ref_true, ref_old, tolerance{ 2e-3f, 1e-3f },
                             "rows-mixed-order");
}

}  // namespace

int main(int, char ** argv) {
    // A plain setenv() in main() is too late for the selector; see tests/sycl-selector-fallback.hpp.
    sycl_test_selector_fallback(argv, "level_zero:1");

    // Both are read once per process. The first overrides an inherited =coalesced, which would store a 1024-column
    // dense weight coalesced in a device buffer; the second prints which arm served each MUL_MAT.
    setenv("GGML_SYCL_Q8_DENSE_LAYOUT", "soa", 1);
    setenv("GGML_SYCL_MUL_MAT_ROUTE_TRACE", "1", 1);
    // For the replay cases: a graph of one or two nodes is recorded. A graph computed once, as every other case is,
    // never records.
    setenv("GGML_SYCL_GRAPH_MIN_NODES", "1", 1);

    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        std::printf("SKIP: no SYCL GPU device available\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    const char * woq = std::getenv("GGML_SYCL_ONEDNN_WOQ_Q8");
    std::printf("GGML_SYCL_ONEDNN_WOQ_Q8=%s (read once per process)\n", woq ? woq : "(unset)");

    // Row and block counts are odd or prime on purpose, so that a swapped index cannot cancel out. The exceptions
    // are the tile-aligned shape (32 blocks) and the 256-column shapes, which are there for the sg4 converter.
    run_readback_case(backend, "2d k=160 rows=13", 160, 13, 1);
    run_readback_case(backend, "2d k=1024 rows=45", 1024, 45, 1);
    run_readback_case(backend, "3d k=96 rows=11 matrices=5", 96, 11, 5);

    const weight_route routes[] = { ROUTE_DEVICE_BUFFER, ROUTE_CACHE };
    for (const weight_route route : routes) {
        // Decode: one column.
        run_mul_mat_case(backend, route, 1024, 45, 1);
        run_mul_mat_case(backend, route, 224, 37, 1);
        run_mul_mat_case(backend, route, 800, 19, 1);
        // A few columns, 2 up to the MMVQ batch limit of 8; one of them with an accumulator precision.
        run_mul_mat_case(backend, route, 224, 37, 2);
        run_mul_mat_case(backend, route, 224, 37, 3);
        run_mul_mat_case(backend, route, 224, 37, 8);
        run_mul_mat_case(backend, route, 1024, 45, 4);
        run_mul_mat_case(backend, route, 800, 19, 5);
        run_mul_mat_case(backend, route, 224, 37, 4, GGML_PREC_BF16);
        run_mul_mat_mixed_replay_case(route, 224, 37, 4);
        run_mul_mat_few_replay_case(route, 224, 37, 4);
        run_mul_mat_alternating_case(route, 224, 37);
        // Prompt: a batch above the MMVQ limit and above the oneDNN prompt minimum.
        run_mul_mat_case(backend, route, 1024, 45, 24);
        run_mul_mat_case(backend, route, 224, 37, 24);
        run_mul_mat_case(backend, route, 800, 19, 40);
        // A prompt whose op sets an accumulator precision: a width that is not tile-aligned, and one that is.
        run_mul_mat_case(backend, route, 224, 37, 24, GGML_PREC_BF16);
        run_mul_mat_case(backend, route, 224, 37, 24, GGML_PREC_F32);
        run_mul_mat_case(backend, route, 1024, 45, 24, GGML_PREC_BF16);

        run_mul_mat_3d_case(backend, route, 224, 37, 3, 24);
        // 8 blocks per row reach the sg4 converter per matrix when one matrix has a multiple of 4 rows. With 37 rows
        // and 4 matrices only the whole plane does, and one matrix takes the scalar kernel.
        run_mul_mat_3d_case(backend, route, 256, 36, 3, 24);
        run_mul_mat_3d_case(backend, route, 256, 37, 4, 24);

        run_get_rows_case(backend, route, 224, 37);
        run_get_rows_case(backend, route, 1024, 45);
    }

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: q8_0 SOA [K/32][N] scale plane through the backend\n");
    return 0;
}

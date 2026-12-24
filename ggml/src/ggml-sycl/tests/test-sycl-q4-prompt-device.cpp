// Live check of the Q4_K prompt projection kernels (q4-prompt.cpp, llama.cpp-3m0d) on the B70 (Battlemage G31).
//
// Each of the five shapes the normal build runs is built on synthetic Q4_K weights (ggml's own quantiser over
// pseudo-random floats, so every block has real scales) and an F16-exact activation, then run at each row count of
// `compare_rows` (the floor, counts that are no multiple of 32, both sides of the one-row-tile limit, 512) four
// ways:
//   * the kernel under test, called directly on device buffers from the unified cache;
//   * the oneDNN reference: a ggml graph on the SYCL backend, MUL_MAT of the same Q4_K bytes by the same
//     activation (deterministic oneDNN, GGML_SYCL_ONEDNN_DETERMINISTIC at its default). The weight tensor carries a
//     name outside the ".ffn_" / ".attn_" families, so the backend's own group path does not run the kernels under
//     test as the reference. The joint shape's reference is SWIGLU of the two matmuls, cast to F16. What is required
//     of the comparison depends on the row count:
//       - 512 rows: every output element equals it in bits;
//       - 500, 448 and 257 rows, and below 256: the number of differing elements is printed and does not fail the
//         test. oneDNN changes its own summation order with the row count, and the kernel does not follow it for
//         every shape (q4-prompt-split.hpp);
//       - 256 rows: the elements that no longer run of the kernel reduces in the same order (below) equal it in bits,
//         and the rest are printed only. Those are elements of down, O, and gate and up; the joint shape's F32 prefixes
//         have no oneDNN value to compare with;
//   * a host reference, sampled tokens (the last row of each count among them) by every column, with ggml's Q4_K
//     row decode rounded to F16 and a double accumulation, which bounds the error without saying anything about bits;
//   * the kernel's own longer runs, which it must equal in bits. An element the kernel cuts as at 512 rows
//     (q4-prompt-split.hpp) is compared with the 512-row run. Down, O, and gate and up cut differently at 256 rows or
//     fewer: the elements that differ so are compared with the 256-row run, and at 256 rows with none, where
//     oneDNN's bits are required of them instead. The joint kernel's two F32 prefixes are compared as its output is.
// Every buffer a kernel writes carries guard rows behind its last row, which must come back unchanged, and the
// activation carries guard rows of F16 NaN, which reach a result if a kernel reads past the last row and uses it.
// Shapes: FFN down (k 19968, n 6656), attention output (k 4096, n 6656), query / attention gate with the 6-panel
// hint (k 6656, n 4096), K / V with the fold (k 6656, n 256), and joint gate+up+SwiGLU (k 6656, n 19968, F16 out).
//
// With --time the test compares nothing: it prints the median wall time of the FFN, attention and output groups
// at each row count of `timing_rows`, for the kernels and for the same matmuls on the ordinary oneDNN route (which
// includes its own F32 -> F16 cast of the activation; the kernels take F16).
//
// There are two negative controls, both on the down shape. The run at 512 rows with no cut (one linear reduction
// over k) is correct to the tolerance and must differ from the reference in bits, which shows the bit comparison can
// tell the cut from no cut, and so that the cut is what the kernels reproduce. The 256-row run compared whole with
// the 512-row run, the cuts ignored, must differ, which shows the comparison with the kernel's own runs can fail.
//
// On a mismatch the shape, the first differing element and, against oneDNN, both values and the driver version are
// printed, and the run goes on to the next row count and shape. The process exits 1 on any failure, 77 when there is
// no SYCL GPU or the device is not a G31.
//
// The reference path runs the backend's own dequantisation and oneDNN, with no planned slots in this bare
// fixture: a mismatch can therefore come from the reference not taking the path production takes, which the
// first-difference print does not tell apart from a kernel defect. A reading that matches in bits does not have
// that doubt.
#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "common.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "mem-ops.hpp"
#include "q4-prompt-split.hpp"
#include "q4-prompt.hpp"
#include "test-sycl-prompt-rows.hpp"
#include "unified-cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using prompt_rows_test::compare_rows;
using prompt_rows_test::gpu_io;
using prompt_rows_test::guarded;
using prompt_rows_test::median_ms;
using prompt_rows_test::q4_weight;
using prompt_rows_test::reference_group_ms;
using prompt_rows_test::require;
using prompt_rows_test::timing_rows;

namespace {

constexpr int max_rows = q4_prompt_rows_max;

struct xorshift {
    uint64_t s = 0x9E3779B97F4A7C15ull;

    float next() {  // uniform in [-1, 1)
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>(static_cast<int32_t>(s >> 32)) * (1.0f / 2147483648.0f);
    }
};

// Q4_K bytes for n weight rows of k values, ggml's quantiser over pseudo-random values in [-0.06, 0.06).
std::vector<uint8_t> make_weight(xorshift & rng, int64_t n, int64_t k) {
    const size_t         row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k);
    std::vector<uint8_t> out(row_bytes * static_cast<size_t>(n));
    std::vector<float>   row(static_cast<size_t>(k));
    for (int64_t r = 0; r < n; ++r) {
        for (auto & v : row) {
            v = 0.06f * rng.next();
        }
        const size_t written = ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(),
                                                   out.data() + row_bytes * static_cast<size_t>(r), 0, 1, k, nullptr);
        require(written == row_bytes, "ggml_quantize_chunk wrote a short Q4_K row");
    }
    return out;
}

float f16_round(float v) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

// max_rows x k activation in values F16 holds exactly, row-major (token-major). A batch of fewer rows is its prefix.
std::vector<float> make_activation(xorshift & rng, int64_t k) {
    std::vector<float> a(static_cast<size_t>(max_rows) * static_cast<size_t>(k));
    for (auto & v : a) {
        v = f16_round(rng.next());
    }
    return a;
}

std::vector<uint16_t> to_f16_bits(const std::vector<float> & a) {
    std::vector<uint16_t> h(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        h[i] = ggml_fp32_to_fp16(a[i]);
    }
    return h;
}

constexpr int sampled_tokens[] = { 0, 1, 63, 95, 127, 255, 256, 447, 499, 511 };

// The host reference at the sampled tokens: out[t * n + j] for every column j, in double. `w2` is a second weight
// (the up projection) when the shape is the joint one, then the value is silu(gate) * up.
std::vector<double> host_reference(const std::vector<uint8_t> & w,
                                   const std::vector<uint8_t> * w2,
                                   const std::vector<float> &   act,
                                   int64_t                      k,
                                   int64_t                      n) {
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    require(traits && traits->to_float, "ggml has no Q4_K row decode");
    const size_t        row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k);
    constexpr int       nt        = sizeof(sampled_tokens) / sizeof(sampled_tokens[0]);
    std::vector<double> out(static_cast<size_t>(nt) * static_cast<size_t>(n));
    std::vector<float>  row(static_cast<size_t>(k));
    for (int64_t j = 0; j < n; ++j) {
        double gate[nt] = {};
        double up[nt]   = {};
        for (int pass = 0; pass < (w2 ? 2 : 1); ++pass) {
            const std::vector<uint8_t> & src = pass ? *w2 : w;
            traits->to_float(src.data() + row_bytes * static_cast<size_t>(j), row.data(), k);
            for (auto & v : row) {
                v = f16_round(v);
            }
            for (int t = 0; t < nt; ++t) {
                const float * x   = act.data() + static_cast<size_t>(sampled_tokens[t]) * static_cast<size_t>(k);
                double        acc = 0;
                for (int64_t i = 0; i < k; ++i) {
                    acc += static_cast<double>(row[static_cast<size_t>(i)]) * static_cast<double>(x[i]);
                }
                (pass ? up : gate)[t] = acc;
            }
        }
        for (int t = 0; t < nt; ++t) {
            out[static_cast<size_t>(t) * static_cast<size_t>(n) + static_cast<size_t>(j)] =
                w2 ? gate[t] / (1.0 + std::exp(-gate[t])) * up[t] : gate[t];
        }
    }
    return out;
}

// NMSE of the sampled tokens below `rows` of `got` (row-major rows x n, as doubles) against the host reference.
double nmse_sampled(const std::vector<double> & got, const std::vector<double> & ref, int64_t n, int rows) {
    constexpr int nt  = sizeof(sampled_tokens) / sizeof(sampled_tokens[0]);
    double        err = 0;
    double        sig = 0;
    for (int t = 0; t < nt; ++t) {
        if (sampled_tokens[t] >= rows) {
            continue;
        }
        for (int64_t j = 0; j < n; ++j) {
            const size_t i = static_cast<size_t>(t) * static_cast<size_t>(n) + static_cast<size_t>(j);
            const double g =
                got[static_cast<size_t>(sampled_tokens[t]) * static_cast<size_t>(n) + static_cast<size_t>(j)];
            err += (g - ref[i]) * (g - ref[i]);
            sig += ref[i] * ref[i];
        }
    }
    return sig > 0 ? err / sig : err;
}

// The reference graph. `w` and `w2` are Q4_K bytes of n rows by k values; `joint` runs SWIGLU of the two and casts
// to F16. The F32 result of a plain projection goes to `out_f32`, the F16 bits of the joint one to `out_f16`.
bool run_reference(ggml_backend_t               backend,
                   const std::vector<uint8_t> & w,
                   const std::vector<uint8_t> * w2,
                   const std::vector<float> &   act,
                   int64_t                      k,
                   int64_t                      n,
                   int                          rows,
                   std::vector<float> &         out_f32,
                   std::vector<uint16_t> &      out_f16) {
    ggml_init_params params = {
        /*.mem_size   =*/ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context * ctx = ggml_init(params);
    require(ctx != nullptr, "ggml_init failed");

    ggml_tensor * wt = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
    ggml_set_name(wt, "q4prompt.ref.weight_a");
    ggml_tensor * wt2 = nullptr;
    if (w2) {
        wt2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(wt2, "q4prompt.ref.weight_b");
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    ggml_set_name(x, "q4prompt.ref.act");
    ggml_tensor * y = ggml_mul_mat(ctx, wt, x);
    if (w2) {
        ggml_tensor * u = ggml_mul_mat(ctx, wt2, x);
        y               = ggml_cast(ctx, ggml_swiglu_split(ctx, y, u), GGML_TYPE_F16);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        throw std::runtime_error("reference: ggml_backend_alloc_ctx_tensors failed");
    }
    ggml_backend_tensor_set(wt, w.data(), 0, w.size());
    if (w2) {
        ggml_backend_tensor_set(wt2, w2->data(), 0, w2->size());
    }
    ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
    const ggml_status status = ggml_backend_graph_compute(backend, gf);
    bool              ok     = status == GGML_STATUS_SUCCESS;
    if (ok) {
        if (w2) {
            out_f16.resize(static_cast<size_t>(rows) * static_cast<size_t>(n));
            ggml_backend_tensor_get(y, out_f16.data(), 0, out_f16.size() * sizeof(uint16_t));
        } else {
            out_f32.resize(static_cast<size_t>(rows) * static_cast<size_t>(n));
            ggml_backend_tensor_get(y, out_f32.data(), 0, out_f32.size() * sizeof(float));
        }
    } else {
        std::fprintf(stderr, "reference graph returned status %d\n", static_cast<int>(status));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

uint32_t bits_of(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// The word for a difference from oneDNN in a batch of `rows` rows: only at 512 rows is it a failure.
const char * differ_word(size_t rows) {
    return rows == static_cast<size_t>(max_rows) ? "MISMATCH" : "DIFFERS";
}

// Bit comparison of two F32 results. Returns the number of differing elements, and prints the first.
size_t compare_f32(const char *               shape,
                   const std::vector<float> & got,
                   const std::vector<float> & ref,
                   int64_t                    n,
                   const std::string &        driver) {
    size_t differ = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (bits_of(got[i]) != bits_of(ref[i])) {
            if (differ == 0) {
                std::fprintf(stderr,
                             "  %s %s rows %zu: first difference at token %zu column %zu: kernel %.9g (0x%08x), "
                             "reference %.9g (0x%08x); driver %s\n",
                             differ_word(got.size() / static_cast<size_t>(n)), shape,
                             got.size() / static_cast<size_t>(n), i / static_cast<size_t>(n),
                             i % static_cast<size_t>(n), got[i], bits_of(got[i]), ref[i], bits_of(ref[i]),
                             driver.c_str());
            }
            ++differ;
        }
    }
    return differ;
}

size_t compare_f16(const char *                  shape,
                   const std::vector<uint16_t> & got,
                   const std::vector<uint16_t> & ref,
                   int64_t                       n,
                   const std::string &           driver) {
    size_t differ = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            if (differ == 0) {
                std::fprintf(stderr,
                             "  %s %s rows %zu: first difference at token %zu column %zu: kernel %.9g (0x%04x), "
                             "reference %.9g (0x%04x); driver %s\n",
                             differ_word(got.size() / static_cast<size_t>(n)), shape,
                             got.size() / static_cast<size_t>(n), i / static_cast<size_t>(n),
                             i % static_cast<size_t>(n), static_cast<double>(ggml_fp16_to_fp32(got[i])), got[i],
                             static_cast<double>(ggml_fp16_to_fp32(ref[i])), ref[i], driver.c_str());
            }
            ++differ;
        }
    }
    return differ;
}

std::vector<double> sample_doubles(const std::vector<float> & v) {
    return std::vector<double>(v.begin(), v.end());
}

struct shape_case {
    const char * name;
    int64_t      k;
    int64_t      n;
    int          kind;  // 0 project, 1 hint, 2 kv, 3 joint
};

// The real rows of the buffers one kernel run wrote.
struct kernel_run {
    int                   rows   = 0;     // 0: no run
    bool                  inside = true;  // the guard rows behind every buffer are unchanged
    std::vector<float>    f32;            // a projection's output
    std::vector<uint16_t> f16;            // the joint kernel's output
    std::vector<float>    prefix;         // the joint kernel's two F32 scratch buffers
    std::vector<float>    up_prefix;
};

// Runs the kernel of shape `c` on `rows` rows and reads back what it wrote. `wu` is the joint shape's up weight.
kernel_run run_kernel(const gpu_io &                gpu,
                      const shape_case &            c,
                      const ggml_sycl::mem_handle & w,
                      const ggml_sycl::mem_handle & wu,
                      const ggml_sycl::mem_handle & a,
                      int                           rows) {
    const size_t values = static_cast<size_t>(rows) * static_cast<size_t>(c.n);
    kernel_run   run;
    run.rows = rows;
    if (c.kind == 3) {
        const guarded prefix(gpu, c.n * sizeof(float), rows);
        const guarded up_prefix(gpu, c.n * sizeof(float), rows);
        const guarded out(gpu, c.n * sizeof(uint16_t), rows);
        ggml_sycl_q4_prompt_joint(gpu.q, gpu.ptr(w), gpu.ptr(wu), gpu.ptr(a), static_cast<float *>(gpu.ptr(prefix.h)),
                                  static_cast<float *>(gpu.ptr(up_prefix.h)), gpu.ptr(out.h), rows)
            .wait_and_throw();
        run.f16.resize(values);
        run.prefix.resize(values);
        run.up_prefix.resize(values);
        run.inside = out.read(gpu, run.f16.data(), c.name, rows);
        run.inside &= prefix.read(gpu, run.prefix.data(), c.name, rows);
        run.inside &= up_prefix.read(gpu, run.up_prefix.data(), c.name, rows);
        return run;
    }
    const guarded out(gpu, c.n * sizeof(float), rows);
    float *       y = static_cast<float *>(gpu.ptr(out.h));
    if (c.kind == 0) {
        ggml_sycl_q4_prompt_project(gpu.q, gpu.ptr(w), gpu.ptr(a), y, static_cast<int>(c.k), static_cast<int>(c.n),
                                    rows)
            .wait_and_throw();
    } else if (c.kind == 1) {
        ggml_sycl_q4_prompt_project_hint(gpu.q, gpu.ptr(w), gpu.ptr(a), y, rows).wait_and_throw();
    } else {
        const ggml_sycl::mem_handle leaves = gpu.alloc(ggml_sycl_q4_prompt_leaf_bytes);
        ggml_sycl_q4_prompt_project_kv(gpu.q, gpu.ptr(w), gpu.ptr(a), gpu.ptr(leaves), y, rows).wait_and_throw();
    }
    run.f32.resize(values);
    run.inside = out.read(gpu, run.f32.data(), c.name, rows);
    return run;
}

// The earlier run that element `i` (row-major, rows x n) of a `rows`-row batch must equal in bits, or null. The
// kernel reduces an element in the order its cut gives (q4_prompt_split; K and V have no cut, and the function
// returns k for their shape), so it is the 512-row run where the batch cuts the element as that run does, else the
// kept shorter run, if that one cuts it the same.
const kernel_run * same_order_run(const shape_case & c,
                                  int                rows,
                                  size_t             i,
                                  const kernel_run & full,
                                  const kernel_run & shorter) {
    const int k   = static_cast<int>(c.k);
    const int n   = static_cast<int>(c.n);
    const int row = static_cast<int>(i / static_cast<size_t>(n));
    const int col = static_cast<int>(i % static_cast<size_t>(n));
    const int cut = q4_prompt_split(k, n, row, col, rows);
    if (full.rows != 0 && cut == q4_prompt_split(k, n, row, col)) {
        return &full;
    }
    if (shorter.rows != 0 && cut == q4_prompt_split(k, n, row, col, shorter.rows)) {
        return &shorter;
    }
    return nullptr;
}

struct own_count {
    size_t differ     = 0;  // elements whose bits differ from the run they were compared with
    size_t uncompared = 0;  // elements with no earlier run of the same order
    size_t first      = 0;  // the first differing element
    int    first_rows = 0;  // and the rows of the run it was compared with
};

// Compares one buffer of a run, element for element, with the earlier run `pick` names for it (null: none).
template <class T, class Pick>
own_count compare_own(const std::vector<T> & got, std::vector<T> kernel_run::* buffer, const Pick & pick) {
    own_count count;
    for (size_t i = 0; i < got.size(); ++i) {
        const kernel_run * ref = pick(i);
        if (ref == nullptr) {
            ++count.uncompared;
        } else if (std::memcmp(&got[i], &(ref->*buffer)[i], sizeof(T)) != 0) {
            if (count.differ++ == 0) {
                count.first      = i;
                count.first_rows = ref->rows;
            }
        }
    }
    return count;
}

// The kernel against its own earlier runs, over every buffer it wrote. Prints the counts and returns their sums.
own_count check_own(const shape_case & c, const kernel_run & run, const kernel_run & full, const kernel_run & shorter) {
    const auto pick = [&](size_t i) {
        return same_order_run(c, run.rows, i, full, shorter);
    };
    own_count  total;
    const auto check = [&](const char * what, const auto buffer) {
        const auto & got = run.*buffer;
        if (got.empty()) {
            return;
        }
        const own_count count = compare_own(got, buffer, pick);
        if (count.differ != 0) {
            std::fprintf(stderr,
                         "  MISMATCH %s rows %d %s: first difference from the %d-row run at token %zu column %zu\n",
                         c.name, run.rows, what, count.first_rows, count.first / static_cast<size_t>(c.n),
                         count.first % static_cast<size_t>(c.n));
        }
        std::fprintf(stderr,
                     "  rows %d %s: %zu of %zu elements differ from the kernel's longer runs; %zu have no run of "
                     "their order\n",
                     run.rows, what, count.differ, got.size() - count.uncompared, count.uncompared);
        total.differ += count.differ;
        total.uncompared += count.uncompared;
    };
    check("output", &kernel_run::f32);
    check("output", &kernel_run::f16);
    check("gate prefix", &kernel_run::prefix);
    check("up prefix", &kernel_run::up_prefix);
    return total;
}

// --time: the three groups of the prompt path at each row count, kernels beside the ordinary route.
void run_timing(const gpu_io & gpu, ggml_backend_t backend, xorshift & rng) {
    constexpr int64_t k    = 6656;
    const auto        make = [&](int64_t wk, int64_t wn) {
        return q4_weight{ make_weight(rng, wn, wk), wk, wn };
    };
    const q4_weight gate = make(k, 19968), up = make(k, 19968), down = make(19968, k);
    const q4_weight wq = make(k, 4096), wkey = make(k, 256), wv = make(k, 256), wg = make(k, 4096);
    const q4_weight wo = make(4096, k);

    const std::vector<float>    act   = make_activation(rng, k);
    const std::vector<float>    act_o = make_activation(rng, 4096);
    const std::vector<uint16_t> ah    = to_f16_bits(act);
    const std::vector<uint16_t> ah_o  = to_f16_bits(act_o);

    const ggml_sycl::mem_handle hg = gpu.alloc_bytes(gate.bytes), hu = gpu.alloc_bytes(up.bytes);
    const ggml_sycl::mem_handle hd = gpu.alloc_bytes(down.bytes), hq = gpu.alloc_bytes(wq.bytes);
    const ggml_sycl::mem_handle hk = gpu.alloc_bytes(wkey.bytes), hv = gpu.alloc_bytes(wv.bytes);
    const ggml_sycl::mem_handle hwg = gpu.alloc_bytes(wg.bytes), ho = gpu.alloc_bytes(wo.bytes);

    std::printf("ms per group, median of 7\n%6s  %10s %10s  %10s %10s  %10s %10s\n", "rows", "ffn", "ffn onednn",
                "attn", "attn onednn", "out", "out onednn");
    for (const int rows : timing_rows) {
        const size_t                matrix = static_cast<size_t>(rows) * 19968 * sizeof(float);
        const ggml_sycl::mem_handle a      = gpu.alloc_activation(ah, k, rows);
        const ggml_sycl::mem_handle ao     = gpu.alloc_activation(ah_o, 4096, rows);
        const ggml_sycl::mem_handle prefix = gpu.alloc(matrix), up_prefix = gpu.alloc(matrix);
        const ggml_sycl::mem_handle mid = gpu.alloc(matrix / 2), out = gpu.alloc(matrix);
        const ggml_sycl::mem_handle leaves = gpu.alloc(ggml_sycl_q4_prompt_leaf_bytes);
        float *                     y      = static_cast<float *>(gpu.ptr(out));

        const double ffn  = median_ms([&]() {
            ggml_sycl_q4_prompt_joint(gpu.q, gpu.ptr(hg), gpu.ptr(hu), gpu.ptr(a),
                                       static_cast<float *>(gpu.ptr(prefix)), static_cast<float *>(gpu.ptr(up_prefix)),
                                       gpu.ptr(mid), rows);
            ggml_sycl_q4_prompt_project(gpu.q, gpu.ptr(hd), gpu.ptr(mid), y, 19968, k, rows).wait_and_throw();
        });
        const double attn = median_ms([&]() {
            ggml_sycl_q4_prompt_project_hint(gpu.q, gpu.ptr(hq), gpu.ptr(a), y, rows);
            ggml_sycl_q4_prompt_project_kv(gpu.q, gpu.ptr(hk), gpu.ptr(a), gpu.ptr(leaves), y, rows);
            ggml_sycl_q4_prompt_project_kv(gpu.q, gpu.ptr(hv), gpu.ptr(a), gpu.ptr(leaves), y, rows);
            ggml_sycl_q4_prompt_project_hint(gpu.q, gpu.ptr(hwg), gpu.ptr(a), y, rows).wait_and_throw();
        });
        const double o    = median_ms(
            [&]() { ggml_sycl_q4_prompt_project(gpu.q, gpu.ptr(ho), gpu.ptr(ao), y, 4096, k, rows).wait_and_throw(); });
        const double ffn_ref  = reference_group_ms(backend, { &gate, &up, &down }, true, act, k, rows);
        const double attn_ref = reference_group_ms(backend, { &wq, &wkey, &wv, &wg }, false, act, k, rows);
        const double o_ref    = reference_group_ms(backend, { &wo }, false, act_o, 4096, rows);
        std::printf("%6d  %10.2f %10.2f  %10.2f %10.2f  %10.2f %10.2f\n", rows, ffn, ffn_ref, attn, attn_ref, o, o_ref);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const bool timing = argc == 2 && std::strcmp(argv[1], "--time") == 0;
    if (argc > 1 && !timing) {
        std::fprintf(stderr, "usage: %s [--time]\n", argv[0]);
        return 1;
    }
    try {
        bool have_gpu = false;
        for (const auto & d : sycl::device::get_devices()) {
            have_gpu |= d.is_gpu();
        }
        if (!have_gpu || ggml_backend_sycl_get_device_count() < 1) {
            std::fprintf(stderr, "SKIP: no usable SYCL GPU\n");
            return LLAMA_TEST_EXIT_SKIP;
        }

        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_sycl_init(0),
                                                                            &ggml_backend_free);
        require(backend != nullptr, "SYCL backend init failed");
        ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache_for_device(0);
        require(cache != nullptr, "SYCL unified cache unavailable for device 0");
        sycl::queue & q      = cache->get_queue();
        const int     device = ggml_sycl_get_device_id_from_queue(q);

        namespace ex = sycl::ext::oneapi::experimental;
        if (q.get_device().get_info<ex::info::device::architecture>() != ex::architecture::intel_gpu_bmg_g31) {
            std::fprintf(stderr, "SKIP: the selected device is not a Battlemage G31\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        const std::string driver = q.get_device().get_info<sycl::info::device::driver_version>();
        std::fprintf(stderr, "device %s, driver %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                     driver.c_str());

        const gpu_io gpu{ q, device };
        xorshift     rng;
        int          failed = 0;
        if (timing) {
            run_timing(gpu, backend.get(), rng);
            return 0;
        }

        const shape_case cases[] = {
            { "down k19968 n6656",                 19968, 6656,  0 },
            { "out k4096 n6656",                   4096,  6656,  0 },
            { "q/gate hint k6656 n4096",           6656,  4096,  1 },
            { "k/v fold k6656 n256",               6656,  256,   2 },
            { "joint gate+up+swiglu k6656 n19968", 6656,  19968, 3 },
        };

        // Kept from the down case for the control with no cut.
        std::vector<float>    down_ref;
        ggml_sycl::mem_handle down_w, down_a;
        bool                  own_control_ran = false;

        for (const shape_case & c : cases) {
            std::fprintf(stderr, "%s\n", c.name);
            try {
                const std::vector<uint8_t>  w     = make_weight(rng, c.n, c.k);
                std::vector<uint8_t>        w2v   = c.kind == 3 ? make_weight(rng, c.n, c.k) : std::vector<uint8_t>();
                const std::vector<float>    act   = make_activation(rng, c.k);
                const std::vector<uint16_t> act_h = to_f16_bits(act);

                const ggml_sycl::mem_handle hw       = gpu.alloc_bytes(w);
                const ggml_sycl::mem_handle hwu      = c.kind == 3 ? gpu.alloc_bytes(w2v) : ggml_sycl::mem_handle();
                const std::vector<double>   host_ref = host_reference(w, c.kind == 3 ? &w2v : nullptr, act, c.k, c.n);

                // The runs later batches are compared with: the 512-row one, and the first after it with elements
                // that the 512-row batch cuts differently.
                kernel_run full, shorter;

                for (const int rows : compare_rows) {
                    try {
                        const ggml_sycl::mem_handle ha  = gpu.alloc_activation(act_h, c.k, rows);
                        const kernel_run            run = run_kernel(gpu, c, hw, hwu, ha, rows);

                        std::vector<double> got = sample_doubles(run.f32);
                        for (const uint16_t h : run.f16) {
                            got.push_back(ggml_fp16_to_fp32(h));
                        }
                        const double nmse  = nmse_sampled(got, host_ref, c.n, rows);
                        const double limit = c.kind == 3 ? 1e-5 : 1e-6;
                        bool         bad   = !run.inside || !(nmse <= limit);

                        // The kernel's own runs first: a reference graph that aborts the process cannot hide them.
                        bool                keep = false;
                        // The output elements no earlier run reduces in this run's order; oneDNN is their reference.
                        // Listed before this run is kept as one of the earlier runs.
                        std::vector<size_t> alone;
                        if (rows != max_rows) {
                            if (full.rows == 0) {
                                std::fprintf(stderr, "  FAIL %s rows %d: no 512-row run to compare with\n", c.name,
                                             rows);
                                bad = true;
                            }
                            const own_count own = check_own(c, run, full, shorter);
                            bad |= own.differ != 0;
                            keep                = shorter.rows == 0 && own.uncompared != 0;
                            const size_t values = static_cast<size_t>(rows) * static_cast<size_t>(c.n);
                            for (size_t i = 0; i < values; ++i) {
                                if (same_order_run(c, rows, i, full, shorter) == nullptr) {
                                    alone.push_back(i);
                                }
                            }
                        }
                        // Negative control of that comparison: whole against the 512-row run, down must differ.
                        if (keep && full.rows != 0 && c.kind == 0 && c.k == 19968) {
                            const own_count wrong =
                                compare_own(run.f32, &kernel_run::f32, [&](size_t) { return &full; });
                            std::fprintf(stderr,
                                         "  control: rows %d against the 512-row run with the cuts ignored: %zu of %zu "
                                         "elements differ\n",
                                         rows, wrong.differ, run.f32.size());
                            if (wrong.differ == 0) {
                                std::fprintf(stderr,
                                             "  FAIL: the comparison with the kernel's own runs cannot tell the two "
                                             "orders apart\n");
                                bad = true;
                            }
                            own_control_ran = true;
                        }
                        if (rows == max_rows) {
                            full = run;
                        } else if (keep) {
                            shorter = run;
                        }

                        std::vector<float>    ref_f32;
                        std::vector<uint16_t> ref_f16;
                        require(run_reference(backend.get(), w, c.kind == 3 ? &w2v : nullptr, act, c.k, c.n, rows,
                                              ref_f32, ref_f16),
                                "reference graph failed");
                        const size_t differ  = c.kind == 3 ? compare_f16(c.name, run.f16, ref_f16, c.n, driver) :
                                                             compare_f32(c.name, run.f32, ref_f32, c.n, driver);
                        const char * verdict = rows == max_rows ? "" :
                                               alone.empty()    ? " (not a failure below 512 rows)" :
                                                                  " (the next line says which of them can fail)";
                        std::fprintf(stderr,
                                     "  rows %d: %zu of %zu elements differ from the oneDNN reference%s; NMSE vs host "
                                     "%.3g\n",
                                     rows, differ, static_cast<size_t>(rows) * static_cast<size_t>(c.n), verdict, nmse);
                        if (!alone.empty()) {
                            size_t alone_differ = 0, first = 0;
                            for (const size_t i : alone) {
                                const bool same =
                                    c.kind == 3 ? run.f16[i] == ref_f16[i] : bits_of(run.f32[i]) == bits_of(ref_f32[i]);
                                if (!same && alone_differ++ == 0) {
                                    first = i;
                                }
                            }
                            std::fprintf(stderr,
                                         "  rows %d: %zu of the %zu output elements with no run of their order differ "
                                         "from the oneDNN reference\n",
                                         rows, alone_differ, alone.size());
                            if (alone_differ != 0) {
                                std::fprintf(stderr, "  MISMATCH %s rows %d: the first is at token %zu column %zu\n",
                                             c.name, rows, first / static_cast<size_t>(c.n),
                                             first % static_cast<size_t>(c.n));
                                bad = true;
                            }
                        }
                        if ((rows == max_rows && differ != 0) || bad) {
                            ++failed;
                        }
                        if (c.kind == 0 && c.k == 19968 && rows == max_rows) {
                            down_ref = ref_f32;
                            down_w   = hw;
                            down_a   = ha;
                        }
                    } catch (const std::exception & e) {
                        std::fprintf(stderr, "  FAIL %s rows %d: %s\n", c.name, rows, e.what());
                        ++failed;
                    }
                }
            } catch (const std::exception & e) {
                std::fprintf(stderr, "  FAIL %s: %s\n", c.name, e.what());
                ++failed;
            }
        }
        if (!own_control_ran) {
            std::fprintf(stderr, "FAIL: the control of the comparison with the kernel's own runs did not run\n");
            ++failed;
        }

        // Negative control: the down shape with no cut must be correct to the tolerance yet differ in bits.
        {
            std::fprintf(stderr, "control: down k19968 n6656 with the cut removed\n");
            require(down_w.valid() && !down_ref.empty(), "the down case did not run before the control");
            const ggml_sycl::mem_handle hout = gpu.alloc(static_cast<size_t>(max_rows) * 6656 * sizeof(float));
            ggml_sycl_q4_prompt_project_uncut(q, gpu.ptr(down_w), gpu.ptr(down_a), static_cast<float *>(gpu.ptr(hout)))
                .wait_and_throw();
            std::vector<float> got(down_ref.size());
            gpu.download(got.data(), hout, got.size() * sizeof(float));
            size_t differ = 0;
            double err = 0, sig = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                differ += bits_of(got[i]) != bits_of(down_ref[i]);
                const double d = static_cast<double>(got[i]) - static_cast<double>(down_ref[i]);
                err += d * d;
                sig += static_cast<double>(down_ref[i]) * static_cast<double>(down_ref[i]);
            }
            const double nmse = sig > 0 ? err / sig : err;
            std::fprintf(stderr, "  %zu of %zu elements differ from the oneDNN reference; NMSE vs it %.3g\n", differ,
                         got.size(), nmse);
            if (differ == 0) {
                std::fprintf(stderr,
                             "  FAIL: the uncut reduction equals the reference in every bit, so this fixture cannot "
                             "tell the cut from no cut\n");
                ++failed;
            }
            if (!(nmse <= 1e-6)) {
                std::fprintf(stderr, "  FAIL: the uncut reduction is not close to the reference\n");
                ++failed;
            }
        }

        if (failed) {
            std::fprintf(stderr, "FAIL: %d checks failed (driver %s)\n", failed, driver.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "PASS: five Q4_K prompt projections equal deterministic oneDNN in bits at 512 rows, their own "
                     "longer runs at every row count and oneDNN where they have no such run, controls differ\n");
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

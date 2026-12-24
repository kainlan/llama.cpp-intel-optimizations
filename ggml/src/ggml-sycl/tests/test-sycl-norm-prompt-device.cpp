// Live check of the fused post norm, residual, pre norm and half cast kernel (norm-prompt.cpp, llama.cpp-2anq) on
// the B70 (Battlemage G31).
//
// The kernel under test is called directly on device buffers from the unified cache. The reference it must equal
// in bits is the backend's own chain on the same inputs, a ggml graph on the SYCL backend:
//   n0 = rms_norm(x, eps_post)   n1 = n0 * w_post   r = n1 + res   n3 = rms_norm(r, eps_pre)   a = n3 * w_pre
// followed by the F32 -> F16 cast the projection groups use (ggml_get_to_fp16_sycl). GGML_SYCL_FUSION_MASK is set
// before the backend starts, with bit 10 cleared and every other site left on, so the reference runs the
// backend's ordinary fused kernels and never this package's site.
//
// Inputs (512 rows x 6656 columns, weights 0.5 + 0.5 * uniform(-1, 1), eps_post 1e-8, eps_pre 1e-5):
//   random unit scale; per-row scales 2^-8 .. 2^8; x zeros; x and res zeros; denormals (1e-39 scale); large
//   (x scale 3e15); sign mixes; outlier columns (300 x every 997th); residual dominating (4000 x); cancellation
//   (res = -0.01 x); tiny x (1e-4 scale, where the first epsilon decides the result).
// Each case must show 0 differing bits in r and in the half output, at each row count of
// prompt_rows_test::compare_rows (the chain graph is built at that row count, and the kernel gets the first rows of
// the inputs). The guard rows behind the last row of r and of the half output must come back unchanged; the inputs
// behind their last row are NaN. Two cases also run in place (r over x, and r over res), which the plan admits and
// the kernel must serve.
//
// Negative controls, which must differ: the two epsilons swapped on the unit case (r and half), and on the tiny
// case (r). They show the comparison can tell a wrong epsilon from the right one.
//
// With --time the test compares nothing: it prints the median wall time of the chain at each row count of
// prompt_rows_test::timing_rows, for the kernel and for the backend's own chain with its F32 -> F16 cast.
//
// The process exits 1 on any failure, 77 when there is no SYCL GPU or the device is not a G31.
#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "common.hpp"
#include "convert.hpp"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "mem-ops.hpp"
#include "norm-prompt.hpp"
#include "test-sycl-prompt-rows.hpp"
#include "unified-cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using prompt_rows_test::compare_rows;
using prompt_rows_test::gpu_io;
using prompt_rows_test::guard_rows;
using prompt_rows_test::median_ms;
using prompt_rows_test::require;
using prompt_rows_test::timing_rows;

namespace {

constexpr int64_t cols = 6656;
constexpr int64_t rows = q4_prompt_rows_max;  // rows of every input case
constexpr size_t  n    = size_t(cols) * size_t(rows);

constexpr float eps_post = 1e-8f;
constexpr float eps_pre  = 1e-5f;

struct xorshift {
    uint64_t s = 0x9E3779B97F4A7C15ull;

    float next() {  // uniform in [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float(int32_t(s >> 33) - (1 << 30)) / float(1 << 30);
    }
};

struct input_case {
    std::string        name;
    std::vector<float> x, res, w_post, w_pre;
};

std::vector<float> fill(xorshift & g, size_t count, const std::function<float(xorshift &, size_t)> & f) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = f(g, i);
    }
    return v;
}

std::vector<input_case> make_cases() {
    std::vector<input_case> out;
    xorshift                g;
    const auto              unit = [](xorshift & r, size_t) {
        return r.next();
    };
    const auto weight = [](xorshift & r, size_t) {
        return 0.5f + 0.5f * r.next();
    };
    const auto sign_of = [](xorshift & r, size_t i) {
        return (i & 1 ? -1.f : 1.f) * (0.1f + std::fabs(r.next()));
    };
    const auto add = [&](const char * name, std::function<float(xorshift &, size_t)> fx,
                         std::function<float(xorshift &, size_t)> fr) {
        out.push_back(
            { name, fill(g, n, fx), fill(g, n, fr), fill(g, size_t(cols), weight), fill(g, size_t(cols), weight) });
    };
    add("random unit scale", unit, unit);
    add(
        "random scales per row",
        [](xorshift & r, size_t i) { return r.next() * std::ldexp(1.f, int((i / size_t(cols)) % 17) - 8); }, unit);
    add("x zeros", [](xorshift &, size_t) { return 0.f; }, unit);
    add("x and res zeros", [](xorshift &, size_t) { return 0.f; }, [](xorshift &, size_t) { return 0.f; });
    add(
        "denormals", [](xorshift & r, size_t) { return r.next() * 1e-39f; },
        [](xorshift & r, size_t) { return r.next() * 1e-39f; });
    add("large", [](xorshift & r, size_t) { return r.next() * 3e15f; }, unit);
    add("sign mixes", sign_of, sign_of);
    add("outlier columns", [](xorshift & r, size_t i) { return (i % 997 == 0 ? 300.f : 1.f) * r.next(); }, unit);
    add("residual dominates", unit, [](xorshift & r, size_t) { return 4000.f * r.next(); });
    add("cancellation", unit, [](xorshift & r, size_t) { return -r.next() * 0.01f; });
    add("tiny x", [](xorshift & r, size_t) { return r.next() * 1e-4f; }, unit);
    return out;
}

uint32_t bits_of(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// The backend's own chain on the first `n_rows` rows of the same inputs. The graph is built once; each case sets
// its inputs and reads r and a (both outputs, so no later node reuses them).
struct reference_graph {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_tensor *         x = nullptr, *res = nullptr, *w_post = nullptr, *w_pre = nullptr, *r = nullptr, *a = nullptr;
    size_t                values = 0;

    reference_graph(ggml_backend_t backend, float e_post, float e_pre, int n_rows) :
        values(size_t(cols) * size_t(n_rows)) {
        ggml_init_params params = {
            /*.mem_size   =*/ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");
        x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n_rows);
        res    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n_rows);
        w_post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, 1);
        w_pre  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, 1);
        ggml_set_name(x, "normprompt.ref.x");
        ggml_set_name(res, "normprompt.ref.res");
        ggml_set_name(w_post, "normprompt.ref.w_post");
        ggml_set_name(w_pre, "normprompt.ref.w_pre");
        ggml_tensor * n0 = ggml_rms_norm(ctx, x, e_post);
        ggml_tensor * n1 = ggml_mul(ctx, n0, w_post);
        r                = ggml_add(ctx, n1, res);
        ggml_tensor * n3 = ggml_rms_norm(ctx, r, e_pre);
        a                = ggml_mul(ctx, n3, w_pre);
        ggml_set_name(r, "normprompt.ref.r");
        ggml_set_name(a, "normprompt.ref.a");
        ggml_set_output(r);
        ggml_set_output(a);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, a);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            ggml_free(ctx);
            throw std::runtime_error("reference: ggml_backend_alloc_ctx_tensors failed");
        }
    }

    ~reference_graph() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    void set_inputs(const input_case & c) {
        ggml_backend_tensor_set(x, c.x.data(), 0, values * sizeof(float));
        ggml_backend_tensor_set(res, c.res.data(), 0, values * sizeof(float));
        ggml_backend_tensor_set(w_post, c.w_post.data(), 0, size_t(cols) * sizeof(float));
        ggml_backend_tensor_set(w_pre, c.w_pre.data(), 0, size_t(cols) * sizeof(float));
    }

    void compute(ggml_backend_t backend) {
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "reference graph failed");
    }

    // Returns r and a as the backend computes them.
    void run(ggml_backend_t backend, const input_case & c, std::vector<float> & r_out, std::vector<float> & a_out) {
        set_inputs(c);
        compute(backend);
        r_out.resize(values);
        a_out.resize(values);
        ggml_backend_tensor_get(r, r_out.data(), 0, values * sizeof(float));
        ggml_backend_tensor_get(a, a_out.data(), 0, values * sizeof(float));
    }
};

}  // namespace

int main(int argc, char ** argv) {
    const bool timing = argc == 2 && std::strcmp(argv[1], "--time") == 0;
    if (argc > 1 && !timing) {
        std::fprintf(stderr, "usage: %s [--time]\n", argv[0]);
        return 1;
    }
    try {
        // Before the backend starts: the reference runs the ordinary sites, never the fused one (bit 10).
        setenv("GGML_SYCL_FUSION_MASK", "0xFFFFFBFF", 1);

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
        auto         ptr_of = [&](const ggml_sycl::mem_handle & h) {
            return gpu.ptr(h);
        };

        // Every matrix buffer has guard rows behind the 512th, so a batch of any row count has some.
        const size_t                all       = size_t(cols) * size_t(rows + guard_rows);
        const size_t                mat_bytes = all * sizeof(float);
        const size_t                row_bytes = size_t(cols) * sizeof(float);
        const ggml_sycl::mem_handle h_x = gpu.alloc(mat_bytes), h_res = gpu.alloc(mat_bytes),
                                    h_r = gpu.alloc(mat_bytes), h_half = gpu.alloc(all * sizeof(uint16_t)),
                                    h_wpo = gpu.alloc(row_bytes), h_wpr = gpu.alloc(row_bytes),
                                    h_a = gpu.alloc(mat_bytes), h_ref_half = gpu.alloc(all * sizeof(uint16_t));

        const auto cases  = make_cases();
        int        failed = 0;

        std::vector<std::unique_ptr<reference_graph>> refs;
        for (const int n_rows : compare_rows) {
            refs.push_back(std::make_unique<reference_graph>(backend.get(), eps_post, eps_pre, n_rows));
        }
        // ggml_get_to_fp16_sycl wants the node that will consume the cast: its source 0 is the second norm.
        const to_fp16_sycl_t cast = ggml_get_to_fp16_sycl(GGML_TYPE_F32, refs.front()->a);
        require(cast != nullptr, "no F32 to F16 cast");

        struct reference_result {
            std::vector<float>    r, a;
            std::vector<uint16_t> half;
            bool                  inside = true;  // guard rows unchanged (kernel runs)
        };

        const auto reference_of = [&](reference_graph & ref, const input_case & c) {
            reference_result out;
            ref.run(backend.get(), c, out.r, out.a);
            gpu.upload(h_a, out.a.data(), ref.values * sizeof(float));
            cast(ptr_of(h_a), static_cast<sycl::half *>(ptr_of(h_ref_half)), int64_t(ref.values), &q);
            q.wait_and_throw();
            out.half.resize(ref.values);
            gpu.download(out.half.data(), h_ref_half, ref.values * sizeof(uint16_t));
            return out;
        };

        // The inputs of the first `n_rows` rows, NaN behind them; unwritten F32 and half outputs read as NaN.
        const auto load_inputs = [&](const input_case & c, int n_rows) {
            const size_t               live = size_t(cols) * size_t(n_rows) * sizeof(float);
            const std::vector<uint8_t> poison(mat_bytes, 0xFF);
            gpu.upload(h_x, poison.data(), mat_bytes);
            gpu.upload(h_res, poison.data(), mat_bytes);
            gpu.upload(h_x, c.x.data(), live);
            gpu.upload(h_res, c.res.data(), live);
            gpu.upload(h_wpo, c.w_post.data(), row_bytes);
            gpu.upload(h_wpr, c.w_pre.data(), row_bytes);
            gpu.upload(h_r, poison.data(), mat_bytes);
            gpu.upload(h_half, poison.data(), all * sizeof(uint16_t));
        };

        const auto run_kernel = [&](float e_post, float e_pre, float * r_ptr, int n_rows) {
            ggml_sycl_norm_prompt(q, static_cast<const float *>(ptr_of(h_x)), static_cast<const float *>(ptr_of(h_wpo)),
                                  static_cast<const float *>(ptr_of(h_res)), static_cast<const float *>(ptr_of(h_wpr)),
                                  r_ptr, static_cast<sycl::half *>(ptr_of(h_half)), e_post, e_pre, n_rows)
                .wait_and_throw();
        };

        // Runs the kernel. `alias`: 0 r separate, 1 r over x, 2 r over res. Returns r and the half.
        const auto fused_of = [&](const input_case & c, float e_post, float e_pre, int alias, int n_rows,
                                  reference_result & out) {
            load_inputs(c, n_rows);
            const ggml_sycl::mem_handle & rh = alias == 1 ? h_x : alias == 2 ? h_res : h_r;
            run_kernel(e_post, e_pre, static_cast<float *>(ptr_of(rh)), n_rows);
            const size_t          live = size_t(cols) * size_t(n_rows);
            std::vector<float>    r(all);
            std::vector<uint16_t> half(all);
            gpu.download(r.data(), rh, mat_bytes);
            gpu.download(half.data(), h_half, all * sizeof(uint16_t));
            out.inside = true;
            for (size_t i = live; i < all; ++i) {
                if (bits_of(r[i]) != 0xFFFFFFFFu || half[i] != 0xFFFF) {
                    std::fprintf(stderr, "  OUT OF BOUNDS rows %d: element %zu past the last row was written\n", n_rows,
                                 i - live);
                    out.inside = false;
                    break;
                }
            }
            out.r.assign(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(live));
            out.half.assign(half.begin(), half.begin() + static_cast<std::ptrdiff_t>(live));
        };

        if (timing) {
            std::printf("ms per chain, median of 7\n%6s  %10s %10s\n", "rows", "fused", "ordinary");
            for (const int n_rows : timing_rows) {
                const input_case & c = cases.front();
                reference_graph    ref(backend.get(), eps_post, eps_pre, n_rows);
                ref.set_inputs(c);
                load_inputs(c, n_rows);
                const double fused =
                    median_ms([&]() { run_kernel(eps_post, eps_pre, static_cast<float *>(ptr_of(h_r)), n_rows); });
                const double ordinary = median_ms([&]() {
                    ref.compute(backend.get());
                    cast(ptr_of(h_a), static_cast<sycl::half *>(ptr_of(h_ref_half)), int64_t(ref.values), &q);
                    q.wait_and_throw();
                });
                std::printf("%6d  %10.2f %10.2f\n", n_rows, fused, ordinary);
                std::fflush(stdout);
            }
            return 0;
        }

        const auto count_differ = [&](const char * label, const reference_result & got, const reference_result & want,
                                      size_t & r_differ, size_t & h_differ) {
            r_differ = h_differ = 0;
            for (size_t i = 0; i < want.r.size(); ++i) {
                if (bits_of(got.r[i]) != bits_of(want.r[i])) {
                    if (r_differ == 0) {
                        std::fprintf(stderr,
                                     "  %s: first r difference at row %zu column %zu: kernel %.9g (0x%08x), "
                                     "reference %.9g (0x%08x)\n",
                                     label, i / size_t(cols), i % size_t(cols), got.r[i], bits_of(got.r[i]), want.r[i],
                                     bits_of(want.r[i]));
                    }
                    ++r_differ;
                }
                if (got.half[i] != want.half[i]) {
                    if (h_differ == 0) {
                        std::fprintf(stderr,
                                     "  %s: first half difference at row %zu column %zu: kernel 0x%04x, "
                                     "reference 0x%04x\n",
                                     label, i / size_t(cols), i % size_t(cols), got.half[i], want.half[i]);
                    }
                    ++h_differ;
                }
            }
        };

        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const input_case & c        = cases[ci];
            // In place twice: only on two cases, the unit scale one and the residual-dominated one.
            const bool         in_place = c.name == "random unit scale" || c.name == "residual dominates";
            for (size_t ri = 0; ri < refs.size(); ++ri) {
                const int              n_rows = compare_rows[ri];
                const reference_result want   = reference_of(*refs[ri], c);
                for (int alias = 0; alias < (in_place ? 3 : 1); ++alias) {
                    reference_result got;
                    fused_of(c, eps_post, eps_pre, alias, n_rows, got);
                    size_t r_differ = 0, h_differ = 0;
                    count_differ(c.name.c_str(), got, want, r_differ, h_differ);
                    std::fprintf(stderr, "case %-24s rows %3d %-12s r_differ=%zu half_differ=%zu\n", c.name.c_str(),
                                 n_rows,
                                 alias == 0 ? "separate r" :
                                 alias == 1 ? "r over x" :
                                              "r over res",
                                 r_differ, h_differ);
                    if (r_differ || h_differ || !got.inside) {
                        ++failed;
                    }
                }

                // Negative controls, at 512 rows: the same kernel with the epsilons swapped must NOT match.
                if (n_rows == rows && (c.name == "random unit scale" || c.name == "tiny x")) {
                    reference_result got;
                    fused_of(c, eps_pre, eps_post, 0, n_rows, got);
                    size_t r_differ = 0, h_differ = 0;
                    count_differ("control", got, want, r_differ, h_differ);
                    std::fprintf(stderr, "control %-22s epsilons swapped: r_differ=%zu half_differ=%zu (must be > 0)\n",
                                 c.name.c_str(), r_differ, h_differ);
                    if (r_differ == 0 || (c.name == "random unit scale" && h_differ == 0)) {
                        std::fprintf(stderr, "  FAIL: the comparison cannot tell a wrong epsilon from the right one\n");
                        ++failed;
                    }
                }
            }
        }

        if (failed) {
            std::fprintf(stderr, "FAIL: %d checks failed (driver %s)\n", failed, driver.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "PASS: fused norm equals the backend's chain in bits on %zu inputs at every row count, controls "
                     "differ\n",
                     cases.size());
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

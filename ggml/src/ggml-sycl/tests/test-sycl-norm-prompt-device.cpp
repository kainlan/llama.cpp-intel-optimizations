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
// Each case must show 0 differing bits in r and in the half output. Two of them also run in place (r over x, and
// r over res), which the plan admits and the kernel must serve.
//
// Negative controls, which must differ: the two epsilons swapped on the unit case (r and half), and on the tiny
// case (r). They show the comparison can tell a wrong epsilon from the right one.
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

namespace {

constexpr int64_t cols = 6656;
constexpr int64_t rows = 512;
constexpr size_t  n    = size_t(cols) * size_t(rows);

constexpr float eps_post = 1e-8f;
constexpr float eps_pre  = 1e-5f;

void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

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

// The backend's own chain on the same inputs. The graph is built once; each case sets its inputs and reads r and
// a (both outputs, so no later node reuses them).
struct reference_graph {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_tensor *         x = nullptr, *res = nullptr, *w_post = nullptr, *w_pre = nullptr, *r = nullptr, *a = nullptr;

    reference_graph(ggml_backend_t backend, float e_post, float e_pre) {
        ggml_init_params params = {
            /*.mem_size   =*/ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ctx = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");
        x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        res    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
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

    // Returns r and a as the backend computes them.
    void run(ggml_backend_t backend, const input_case & c, std::vector<float> & r_out, std::vector<float> & a_out) {
        ggml_backend_tensor_set(x, c.x.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(res, c.res.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(w_post, c.w_post.data(), 0, size_t(cols) * sizeof(float));
        ggml_backend_tensor_set(w_pre, c.w_pre.data(), 0, size_t(cols) * sizeof(float));
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "reference graph failed");
        r_out.resize(n);
        a_out.resize(n);
        ggml_backend_tensor_get(r, r_out.data(), 0, n * sizeof(float));
        ggml_backend_tensor_get(a, a_out.data(), 0, n * sizeof(float));
    }
};

}  // namespace

int main() {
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

        auto alloc_dev = [&](size_t bytes) -> ggml_sycl::mem_handle {
            ggml_sycl::alloc_request req{};
            req.queue                          = &q;
            req.device                         = device;
            req.size                           = bytes;
            req.intent.role                    = ggml_sycl::alloc_role::COMPUTE;
            req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
            req.intent.constraints.must_device = true;
            ggml_sycl::mem_handle         h    = ggml_sycl::unified_allocate(req);
            const ggml_sycl::resolved_ptr r    = h.resolve(device);
            require(h.valid() && r.on_device && r.ptr != nullptr, "device compute allocation failed");
            return h;
        };
        auto ptr_of = [&](const ggml_sycl::mem_handle & h) {
            return h.resolve(device).ptr;
        };
        auto upload = [&](const ggml_sycl::mem_handle & dst, const void * src, size_t bytes) {
            ggml_sycl::mem_handle src_h =
                ggml_sycl_memcpy_handle_for_raw_ptr(src, -1, GGML_LAYOUT_AOS, false, false, bytes);
            ggml_sycl::mem_copy_async(dst, src_h, bytes, q).wait_and_throw();
        };
        auto download = [&](void * dst, const ggml_sycl::mem_handle & src, size_t bytes) {
            ggml_sycl::mem_handle dst_h =
                ggml_sycl_memcpy_handle_for_raw_ptr(dst, -1, GGML_LAYOUT_AOS, false, false, bytes);
            ggml_sycl::mem_copy_async(dst_h, src, bytes, q).wait_and_throw();
        };

        const size_t          mat_bytes = n * sizeof(float);
        const size_t          row_bytes = size_t(cols) * sizeof(float);
        ggml_sycl::mem_handle h_x = alloc_dev(mat_bytes), h_res = alloc_dev(mat_bytes), h_r = alloc_dev(mat_bytes),
                              h_half = alloc_dev(n * sizeof(uint16_t)), h_wpo = alloc_dev(row_bytes),
                              h_wpr = alloc_dev(row_bytes), h_a = alloc_dev(mat_bytes),
                              h_ref_half = alloc_dev(n * sizeof(uint16_t));

        const auto cases  = make_cases();
        int        failed = 0;

        reference_graph      ref(backend.get(), eps_post, eps_pre);
        // ggml_get_to_fp16_sycl wants the node that will consume the cast: its source 0 is the second norm.
        const to_fp16_sycl_t cast = ggml_get_to_fp16_sycl(GGML_TYPE_F32, ref.a);
        require(cast != nullptr, "no F32 to F16 cast");

        struct reference_result {
            std::vector<float>    r, a;
            std::vector<uint16_t> half;
        };

        const auto reference_of = [&](const input_case & c) {
            reference_result out;
            ref.run(backend.get(), c, out.r, out.a);
            upload(h_a, out.a.data(), mat_bytes);
            cast(ptr_of(h_a), static_cast<sycl::half *>(ptr_of(h_ref_half)), int64_t(n), &q);
            q.wait_and_throw();
            out.half.resize(n);
            download(out.half.data(), h_ref_half, n * sizeof(uint16_t));
            return out;
        };

        // Runs the kernel. `alias`: 0 r separate, 1 r over x, 2 r over res. Returns r and the half.
        const auto fused_of = [&](const input_case & c, float e_post, float e_pre, int alias, reference_result & out) {
            upload(h_x, c.x.data(), mat_bytes);
            upload(h_res, c.res.data(), mat_bytes);
            upload(h_wpo, c.w_post.data(), row_bytes);
            upload(h_wpr, c.w_pre.data(), row_bytes);
            const std::vector<uint8_t> poison(mat_bytes, 0xFF);  // unwritten F32 reads as NaN, unwritten half too
            upload(h_r, poison.data(), mat_bytes);
            upload(h_half, poison.data(), n * sizeof(uint16_t));
            float * r_ptr = alias == 1 ? static_cast<float *>(ptr_of(h_x)) :
                            alias == 2 ? static_cast<float *>(ptr_of(h_res)) :
                                         static_cast<float *>(ptr_of(h_r));
            ggml_sycl_norm_prompt(q, static_cast<const float *>(ptr_of(h_x)), static_cast<const float *>(ptr_of(h_wpo)),
                                  static_cast<const float *>(ptr_of(h_res)), static_cast<const float *>(ptr_of(h_wpr)),
                                  r_ptr, static_cast<sycl::half *>(ptr_of(h_half)), e_post, e_pre)
                .wait_and_throw();
            out.r.resize(n);
            out.half.resize(n);
            ggml_sycl::mem_handle & rh = alias == 1 ? h_x : alias == 2 ? h_res : h_r;
            download(out.r.data(), rh, mat_bytes);
            download(out.half.data(), h_half, n * sizeof(uint16_t));
        };

        const auto count_differ = [&](const char * label, const reference_result & got, const reference_result & want,
                                      size_t & r_differ, size_t & h_differ) {
            r_differ = h_differ = 0;
            for (size_t i = 0; i < n; ++i) {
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
            const input_case &     c        = cases[ci];
            const reference_result want     = reference_of(c);
            // In place twice: only on two cases, the unit scale one and the residual-dominated one.
            const bool             in_place = c.name == "random unit scale" || c.name == "residual dominates";
            for (int alias = 0; alias < (in_place ? 3 : 1); ++alias) {
                reference_result got;
                fused_of(c, eps_post, eps_pre, alias, got);
                size_t r_differ = 0, h_differ = 0;
                count_differ(c.name.c_str(), got, want, r_differ, h_differ);
                std::fprintf(stderr, "case %-24s %-12s r_differ=%zu half_differ=%zu\n", c.name.c_str(),
                             alias == 0 ? "separate r" :
                             alias == 1 ? "r over x" :
                                          "r over res",
                             r_differ, h_differ);
                if (r_differ || h_differ) {
                    ++failed;
                }
            }

            // Negative controls: the same kernel with the epsilons swapped must NOT match.
            if (c.name == "random unit scale" || c.name == "tiny x") {
                const reference_result want_c = c.name == "tiny x" ? want : want;
                reference_result       got;
                fused_of(c, eps_pre, eps_post, 0, got);
                size_t r_differ = 0, h_differ = 0;
                count_differ("control", got, want_c, r_differ, h_differ);
                std::fprintf(stderr, "control %-22s epsilons swapped: r_differ=%zu half_differ=%zu (must be > 0)\n",
                             c.name.c_str(), r_differ, h_differ);
                if (r_differ == 0 || (c.name == "random unit scale" && h_differ == 0)) {
                    std::fprintf(stderr, "  FAIL: the comparison cannot tell a wrong epsilon from the right one\n");
                    ++failed;
                }
            }
        }

        if (failed) {
            std::fprintf(stderr, "FAIL: %d checks failed (driver %s)\n", failed, driver.c_str());
            return 1;
        }
        std::fprintf(stderr, "PASS: fused norm equals the backend's chain in bits on %zu inputs, controls differ\n",
                     cases.size());
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

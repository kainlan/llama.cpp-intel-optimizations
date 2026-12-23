// Live check of the Q4_K prompt projection kernels (q4-prompt.cpp, llama.cpp-3m0d) on the B70 (Battlemage G31).
//
// Each of the five shapes the normal build runs at 512 rows is built on synthetic Q4_K weights (ggml's own
// quantiser over pseudo-random floats, so every block has real scales) and an F16-exact activation, then run
// three ways:
//   * the kernel under test, called directly on device buffers from the unified cache;
//   * the reference the kernel must equal in bits: a ggml graph on the SYCL backend, MUL_MAT of the same Q4_K
//     bytes by the same activation (deterministic oneDNN, GGML_SYCL_ONEDNN_DETERMINISTIC at its default). The
//     weight tensor carries a name outside the ".ffn_" / ".attn_" families, so the backend's own group path does
//     not run the kernels under test as the reference. The joint shape's reference is SWIGLU of the two matmuls,
//     cast to F16;
//   * a host reference, 8 sampled tokens by every column, with ggml's Q4_K row decode rounded to F16 and a
//     double accumulation, which bounds the error without saying anything about bits.
// Shapes: FFN down (k 19968, n 6656), attention output (k 4096, n 6656), query / attention gate with the 6-panel
// hint (k 6656, n 4096), K / V with the fold (k 6656, n 256), and joint gate+up+SwiGLU (k 6656, n 19968, F16 out).
//
// The negative control runs the down shape with no cut (one linear reduction over k). It is correct to
// the tolerance and must differ from the reference in bits, which shows the bit comparison can tell the cut
// from no cut, and so that the cut is what the kernels reproduce.
//
// On a mismatch the shape, the first differing element, both values and the driver version are printed. The
// process exits 1 on any failure, 77 when there is no SYCL GPU or the device is not a G31.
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
#include "q4-prompt.hpp"
#include "unified-cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int rows = 512;

void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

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

// 512 x k activation in values F16 holds exactly, row-major (token-major).
std::vector<float> make_activation(xorshift & rng, int64_t k) {
    std::vector<float> a(static_cast<size_t>(rows) * static_cast<size_t>(k));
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

constexpr int sampled_tokens[] = { 0, 1, 63, 64, 255, 256, 510, 511 };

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

// NMSE of the sampled tokens of `got` (row-major 512 x n, as doubles) against the host reference.
double nmse_sampled(const std::vector<double> & got, const std::vector<double> & ref, int64_t n) {
    constexpr int nt  = sizeof(sampled_tokens) / sizeof(sampled_tokens[0]);
    double        err = 0;
    double        sig = 0;
    for (int t = 0; t < nt; ++t) {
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
    ggml_backend_tensor_set(x, act.data(), 0, act.size() * sizeof(float));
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
                             "  MISMATCH %s: first difference at token %zu column %zu: kernel %.9g (0x%08x), "
                             "reference %.9g (0x%08x); driver %s\n",
                             shape, i / static_cast<size_t>(n), i % static_cast<size_t>(n), got[i], bits_of(got[i]),
                             ref[i], bits_of(ref[i]), driver.c_str());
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
                             "  MISMATCH %s: first difference at token %zu column %zu: kernel %.9g (0x%04x), "
                             "reference %.9g (0x%04x); driver %s\n",
                             shape, i / static_cast<size_t>(n), i % static_cast<size_t>(n),
                             static_cast<double>(ggml_fp16_to_fp32(got[i])), got[i],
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

}  // namespace

int main() {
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

        xorshift rng;
        int      failed = 0;

        struct shape_case {
            const char * name;
            int64_t      k;
            int64_t      n;
            int          kind;  // 0 project, 1 hint, 2 kv, 3 joint
        };

        const shape_case cases[] = {
            { "down k19968 n6656",                 19968, 6656,  0 },
            { "out k4096 n6656",                   4096,  6656,  0 },
            { "q/gate hint k6656 n4096",           6656,  4096,  1 },
            { "k/v fold k6656 n256",               6656,  256,   2 },
            { "joint gate+up+swiglu k6656 n19968", 6656,  19968, 3 },
        };

        // Kept from the down case for the negative control.
        std::vector<float>    down_ref;
        ggml_sycl::mem_handle down_w, down_a;

        for (const shape_case & c : cases) {
            std::fprintf(stderr, "%s\n", c.name);
            const std::vector<uint8_t>  w     = make_weight(rng, c.n, c.k);
            std::vector<uint8_t>        w2v   = c.kind == 3 ? make_weight(rng, c.n, c.k) : std::vector<uint8_t>();
            const std::vector<float>    act   = make_activation(rng, c.k);
            const std::vector<uint16_t> act_h = to_f16_bits(act);

            ggml_sycl::mem_handle hw = alloc_dev(w.size());
            ggml_sycl::mem_handle ha = alloc_dev(act_h.size() * sizeof(uint16_t));
            upload(hw, w.data(), w.size());
            upload(ha, act_h.data(), act_h.size() * sizeof(uint16_t));

            std::vector<float>    ref_f32;
            std::vector<uint16_t> ref_f16;
            require(run_reference(backend.get(), w, c.kind == 3 ? &w2v : nullptr, act, c.k, c.n, ref_f32, ref_f16),
                    "reference graph failed");

            const std::vector<double> host_ref = host_reference(w, c.kind == 3 ? &w2v : nullptr, act, c.k, c.n);

            if (c.kind == 3) {
                ggml_sycl::mem_handle hwu    = alloc_dev(w2v.size());
                const size_t          prefix = static_cast<size_t>(rows) * c.n * sizeof(float);
                ggml_sycl::mem_handle hp     = alloc_dev(prefix);
                ggml_sycl::mem_handle hup    = alloc_dev(prefix);
                ggml_sycl::mem_handle hout   = alloc_dev(static_cast<size_t>(rows) * c.n * sizeof(uint16_t));
                upload(hwu, w2v.data(), w2v.size());
                ggml_sycl_q4_prompt_joint(q, ptr_of(hw), ptr_of(hwu), ptr_of(ha), static_cast<float *>(ptr_of(hp)),
                                          static_cast<float *>(ptr_of(hup)), ptr_of(hout))
                    .wait_and_throw();
                std::vector<uint16_t> got(ref_f16.size());
                download(got.data(), hout, got.size() * sizeof(uint16_t));
                const size_t        differ = compare_f16(c.name, got, ref_f16, c.n, driver);
                std::vector<double> gotd(got.size());
                for (size_t i = 0; i < got.size(); ++i) {
                    gotd[i] = ggml_fp16_to_fp32(got[i]);
                }
                const double nmse = nmse_sampled(gotd, host_ref, c.n);
                std::fprintf(stderr, "  %zu of %zu elements differ from the oneDNN reference; NMSE vs host %.3g\n",
                             differ, got.size(), nmse);
                if (differ != 0 || !(nmse <= 1e-5)) {
                    ++failed;
                }
                continue;
            }

            ggml_sycl::mem_handle hout = alloc_dev(static_cast<size_t>(rows) * c.n * sizeof(float));
            float *               out  = static_cast<float *>(ptr_of(hout));
            if (c.kind == 0) {
                ggml_sycl_q4_prompt_project(q, ptr_of(hw), ptr_of(ha), out, static_cast<int>(c.k),
                                            static_cast<int>(c.n))
                    .wait_and_throw();
            } else if (c.kind == 1) {
                ggml_sycl_q4_prompt_project_hint(q, ptr_of(hw), ptr_of(ha), out).wait_and_throw();
            } else {
                ggml_sycl::mem_handle hl = alloc_dev(ggml_sycl_q4_prompt_leaf_bytes);
                ggml_sycl_q4_prompt_project_kv(q, ptr_of(hw), ptr_of(ha), ptr_of(hl), out).wait_and_throw();
            }
            std::vector<float> got(ref_f32.size());
            download(got.data(), hout, got.size() * sizeof(float));
            const size_t differ = compare_f32(c.name, got, ref_f32, c.n, driver);
            const double nmse   = nmse_sampled(sample_doubles(got), host_ref, c.n);
            std::fprintf(stderr, "  %zu of %zu elements differ from the oneDNN reference; NMSE vs host %.3g\n", differ,
                         got.size(), nmse);
            if (differ != 0 || !(nmse <= 1e-6)) {
                ++failed;
            }
            if (c.kind == 0 && c.k == 19968) {
                down_ref = ref_f32;
                down_w   = hw;
                down_a   = ha;
            }
        }

        // Negative control: the down shape with no cut must be correct to the tolerance yet differ in bits.
        {
            std::fprintf(stderr, "control: down k19968 n6656 with the cut removed\n");
            require(down_w.valid() && !down_ref.empty(), "the down case did not run before the control");
            ggml_sycl::mem_handle hout = alloc_dev(static_cast<size_t>(rows) * 6656 * sizeof(float));
            ggml_sycl_q4_prompt_project_uncut(q, ptr_of(down_w), ptr_of(down_a), static_cast<float *>(ptr_of(hout)))
                .wait_and_throw();
            std::vector<float> got(down_ref.size());
            download(got.data(), hout, got.size() * sizeof(float));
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
                     "PASS: five Q4_K prompt projections equal deterministic oneDNN in bits, control differs\n");
        return 0;
    } catch (const std::exception & e) {  // a sycl::exception is a std::exception: a device failure is a failure
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

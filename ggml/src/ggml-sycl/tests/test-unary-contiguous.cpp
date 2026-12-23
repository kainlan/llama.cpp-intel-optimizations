// The linear (contiguous) kernel and the strided generic kernel of the SYCL unary ops must produce the same bits.
//
// It compiles the SAME header (unary-op-kernels.hpp) that element_wise.cpp launches, runs every op that goes through
// ggml_sycl_op_unary on a device with both kernels, and compares the output words. No model, no ggml graph, no unified
// cache: it allocates a few MB of USM on the selected device.
//
// Cases: F32 and F16; sizes 1, 255, 256, 257, 4096x512 and a 4-D shape; special values (NaN, infinities, denormals,
// signed zero); out of place and in place (the linear kernel with src == dst); a work-item stride loop (the group
// count capped far below the element count); and strided views, which must not take the linear path (the predicate
// says so, and the generic kernel on a padded view still equals the linear kernel on the compacted data).
//
// Run:        ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-unary-contiguous
// Timing:     ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-sycl-unary-contiguous --timing [rounds]
// Timing mode alternates the generic and the linear kernel on 4096x512 F32 sigmoid (at least 12 rounds) and prints the
// median device time of each; it asserts nothing about speed. Exit 77 when no GPU is visible; a skip is not a pass.

#include "../unary-op-kernels.hpp"
#include "sycl-test-skip.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace ggml_sycl_unary;

namespace {

int g_cases  = 0;
int g_failed = 0;

struct shape4 {
    int64_t     ne[4];
    const char * name;
};

const shape4 SHAPES[] = {
    { { 1, 1, 1, 1 }, "1" },
    { { 255, 1, 1, 1 }, "255" },
    { { 256, 1, 1, 1 }, "256" },
    { { 257, 1, 1, 1 }, "257" },
    { { 4096, 512, 1, 1 }, "4096x512" },
    { { 7, 5, 3, 2 }, "7x5x3x2" },
};

// Raw f32 patterns: NaNs (quiet, signalling payload), +-inf, +-0, f32 denormals, extremes, values around the
// activation thresholds.
const uint32_t F32_SPECIAL_BITS[] = {
    0x7fc00000, 0xffc00000, 0x7f800001, 0x7f800000, 0xff800000, 0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007fffff, 0x807fffff, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x3f800000, 0xbf800000, 0x41a00000, 0xc1a00000,
};
// Raw f16 patterns: NaN, +-inf, +-0, f16 denormals, max, 1, -1.
const uint16_t F16_SPECIAL_BITS[] = {
    0x7e00, 0xfe00, 0x7c01, 0x7c00, 0xfc00, 0x0000, 0x8000, 0x0001, 0x8001,
    0x03ff, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x4d00, 0xcd00,
};

template <typename T> struct word_of;
template <> struct word_of<float>      { using type = uint32_t; };
template <> struct word_of<sycl::half> { using type = uint16_t; };

template <typename T> typename word_of<T>::type to_bits(T v) {
    typename word_of<T>::type w;
    std::memcpy(&w, &v, sizeof(w));
    return w;
}

template <typename T> T from_bits(typename word_of<T>::type w) {
    T v;
    std::memcpy(&v, &w, sizeof(v));
    return v;
}

// Deterministic input: every 4th element is a special pattern, the rest are values in [-8, 8).
template <typename T> std::vector<T> make_input(int64_t n, uint32_t seed) {
    std::vector<T> v((size_t) n);
    uint32_t       s = seed * 2654435761u + 12345u;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        if (i % 4 == 0) {
            const size_t k = (size_t) (s >> 8);
            if constexpr (std::is_same_v<T, float>) {
                v[(size_t) i] = from_bits<float>(F32_SPECIAL_BITS[k % (sizeof(F32_SPECIAL_BITS) / sizeof(uint32_t))]);
            } else {
                v[(size_t) i] = from_bits<sycl::half>(F16_SPECIAL_BITS[k % (sizeof(F16_SPECIAL_BITS) / sizeof(uint16_t))]);
            }
        } else {
            const float f = (float) (s >> 8) / (float) (1u << 24) * 16.0f - 8.0f;
            v[(size_t) i] = static_cast<T>(f);
        }
    }
    return v;
}

template <typename T> bool same_bits(const std::vector<T> & a, const std::vector<T> & b, std::string & why) {
    if (a.size() != b.size()) {
        why = "size";
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (to_bits(a[i]) != to_bits(b[i])) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "element %zu: 0x%x vs 0x%x", i, (unsigned) to_bits(a[i]),
                          (unsigned) to_bits(b[i]));
            why = buf;
            return false;
        }
    }
    return true;
}

void report(bool ok, const std::string & name, const std::string & why) {
    ++g_cases;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL %s: %s\n", name.c_str(), why.c_str());
    }
}

struct dev_buf {
    sycl::queue & q;
    void *        p = nullptr;
    dev_buf(sycl::queue & q_, size_t bytes) : q(q_) { p = sycl::malloc_device(bytes ? bytes : 1, q); }
    ~dev_buf() { sycl::free(p, q); }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
};

template <typename T> void upload(sycl::queue & q, T * d, const std::vector<T> & h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
}

template <typename T> std::vector<T> download(sycl::queue & q, const T * d, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), d, n * sizeof(T)).wait();
    return h;
}

// Generic kernel over a contiguous tensor of shape ne.
template <typename T, typename F> void run_generic_contig(sycl::queue & q, const T * x, T * y, const int64_t * ne, F f) {
    const size_t es  = sizeof(T);
    const size_t nb[4] = { es, es * ne[0], es * ne[0] * ne[1], es * ne[0] * ne[1] * ne[2] };
    unary_op_launch_generic(q, x, y, (int) (ne[0] * ne[1] * ne[2] * ne[3]), ne[0], ne[1], ne[2], ne[3], nb[0], nb[1],
                            nb[2], nb[3], nb[0], nb[1], nb[2], nb[3], f).wait();
}

template <typename T, typename F> void check_op(sycl::queue & q, const char * op, const char * tname, F f) {
    for (const shape4 & sh : SHAPES) {
        const int64_t n = sh.ne[0] * sh.ne[1] * sh.ne[2] * sh.ne[3];
        const auto    in = make_input<T>(n, (uint32_t) n);
        dev_buf       dx(q, (size_t) n * sizeof(T)), dg(q, (size_t) n * sizeof(T)), dl(q, (size_t) n * sizeof(T)),
                      dc(q, (size_t) n * sizeof(T)), dip(q, (size_t) n * sizeof(T));
        T *           x  = (T *) dx.p;
        upload(q, x, in);
        upload(q, (T *) dip.p, in);

        run_generic_contig(q, x, (T *) dg.p, sh.ne, f);
        unary_op_launch_linear(q, (const T *) x, (T *) dl.p, n, f).wait();
        unary_op_launch_linear(q, (const T *) x, (T *) dc.p, n, f, 3).wait();  // work-item stride loop
        unary_op_launch_linear(q, (const T *) dip.p, (T *) dip.p, n, f).wait();  // in place

        const auto ref = download(q, (const T *) dg.p, (size_t) n);
        std::string why;
        const std::string base = std::string(op) + "/" + tname + "/" + sh.name;
        report(same_bits(ref, download(q, (const T *) dl.p, (size_t) n), why), base + "/linear", why);
        report(same_bits(ref, download(q, (const T *) dc.p, (size_t) n), why), base + "/linear-capped-groups", why);
        report(same_bits(ref, download(q, (const T *) dip.p, (size_t) n), why), base + "/linear-in-place", why);
    }
}

// A view with a padded row pitch (a strided view) is not linear, and the generic kernel on it equals the linear
// kernel on the same elements compacted.
template <typename T, typename F> void check_strided(sycl::queue & q, const char * op, const char * tname, F f) {
    const int64_t ne[4] = { 100, 20, 1, 1 };
    const int64_t pitch = 128;  // elements per padded row
    const size_t  es    = sizeof(T);
    const size_t  nb_view[4]    = { es, es * (size_t) pitch, es * (size_t) pitch * 20, es * (size_t) pitch * 20 };
    const size_t  nb_compact[4] = { es, es * 100, es * 100 * 20, es * 100 * 20 };
    const std::string base = std::string(op) + "/" + tname + "/strided-view";
    report(!unary_layout_is_linear(ne, nb_view, es), base + "/predicate-view", "padded view reported linear");
    report(unary_layout_is_linear(ne, nb_compact, es), base + "/predicate-compact", "compact tensor reported strided");
    const int64_t ne_t[4]    = { 20, 100, 1, 1 };
    const size_t  nb_t[4]    = { es * 100, es, es * 100 * 20, es * 100 * 20 };  // a transposed view
    report(!unary_layout_is_linear(ne_t, nb_t, es), base + "/predicate-transposed", "transposed view reported linear");

    const auto padded = make_input<T>(pitch * 20, 7);
    std::vector<T> compact(100 * 20);
    for (int r = 0; r < 20; ++r) {
        for (int c = 0; c < 100; ++c) {
            compact[(size_t) (r * 100 + c)] = padded[(size_t) (r * pitch + c)];
        }
    }
    dev_buf dp(q, padded.size() * es), dc(q, compact.size() * es), dg(q, compact.size() * es), dl(q, compact.size() * es);
    upload(q, (T *) dp.p, padded);
    upload(q, (T *) dc.p, compact);
    unary_op_launch_generic(q, (const T *) dp.p, (T *) dg.p, 100 * 20, ne[0], ne[1], ne[2], ne[3], nb_view[0], nb_view[1],
                            nb_view[2], nb_view[3], nb_compact[0], nb_compact[1], nb_compact[2], nb_compact[3], f)
        .wait();
    unary_op_launch_linear(q, (const T *) dc.p, (T *) dl.p, 100 * 20, f).wait();
    std::string why;
    report(same_bits(download(q, (const T *) dg.p, compact.size()), download(q, (const T *) dl.p, compact.size()), why),
           base + "/generic-equals-linear", why);
}

// Visit every op that ggml_sycl_op_unary runs, with the same functor body element_wise.cpp passes.
template <typename T, typename Fn> void for_each_op(Fn && fn) {
    fn("sgn", [](auto x) { return op_sgn(x); });
    fn("abs", [](auto x) { return op_abs(x); });
    fn("elu", [](auto x) { return op_elu(x); });
    fn("gelu", [](auto x) { return op_gelu(x); });
    fn("silu", [](auto x) { return op_silu(x); });
    fn("gelu_quick", [](auto x) { return op_gelu_quick(x); });
    fn("gelu_erf", [](auto x) { return op_gelu_erf(x); });
    fn("tanh", [](auto x) { return op_tanh(x); });
    fn("relu", [](auto x) { return op_relu(x); });
    fn("sigmoid", [](auto x) { return op_sigmoid(x); });
    fn("softplus", [](auto x) { return op_softplus(x); });
    fn("hardsigmoid", [](auto x) { return op_hardsigmoid(x); });
    fn("hardswish", [](auto x) { return op_hardswish(x); });
    fn("exp", [](auto x) { return op_exp(x); });
    fn("neg", [](auto x) { return op_neg(x); });
    fn("step", [](auto x) { return op_step(x); });
    const float lo = -0.5f, hi = 0.75f;
    fn("clamp", [lo, hi](auto x) { return op_clamp(x, lo, hi); });
}

template <typename T> void run_type(sycl::queue & q, const char * tname) {
    for_each_op<T>([&](const char * op, auto f) {
        check_op<T>(q, op, tname, f);
        check_strided<T>(q, op, tname, f);
    });
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run_timing(sycl::queue & q, int rounds) {
    const int64_t ne[4] = { 4096, 512, 1, 1 };
    const int64_t n     = ne[0] * ne[1];
    const auto    in    = make_input<float>(n, 1);
    dev_buf       dx(q, (size_t) n * 4), dy(q, (size_t) n * 4);
    upload(q, (float *) dx.p, in);
    auto f = [](auto x) { return op_sigmoid(x); };
    std::vector<double> tg, tl;
    for (int r = -3; r < rounds; ++r) {  // 3 warm-up rounds, then `rounds` measured, kernels alternating
        const size_t es = 4;
        const size_t nb[4] = { es, es * 4096, es * 4096 * 512, es * 4096 * 512 };
        sycl::event eg = unary_op_launch_generic(q, (const float *) dx.p, (float *) dy.p, (int) n, ne[0], ne[1], ne[2],
                                                 ne[3], nb[0], nb[1], nb[2], nb[3], nb[0], nb[1], nb[2], nb[3], f);
        eg.wait();
        sycl::event el = unary_op_launch_linear(q, (const float *) dx.p, (float *) dy.p, n, f);
        el.wait();
        if (r >= 0) {
            auto us = [](sycl::event e) {
                return (double) (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                 e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3;
            };
            tg.push_back(us(eg));
            tl.push_back(us(el));
        }
    }
    std::printf("timing sigmoid F32 4096x512, %d alternating rounds: generic median %.1f us, linear median %.1f us, "
                "ratio %.2f\n", rounds, median(tg), median(tl), median(tg) / median(tl));
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    const bool timing = argc > 1 && std::strcmp(argv[1], "--timing") == 0;
    int        rounds = 16;
    if (timing && argc > 2) {
        rounds = std::max(12, std::atoi(argv[2]));
    }
    auto dev = sycl_test_require_gpu("the SYCL unary op kernels");
    if (!dev) {
        return SYCL_TEST_SKIP;
    }
    sycl::queue q(*dev, sycl::property_list{ sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() });
    std::printf("device: %s\n", dev->get_info<sycl::info::device::name>().c_str());
    if (timing) {
        return run_timing(q, rounds);
    }
    run_type<float>(q, "f32");
    run_type<sycl::half>(q, "f16");
    std::printf("%d cases, %d failed\n", g_cases, g_failed);
    return g_failed == 0 ? 0 : 1;
}

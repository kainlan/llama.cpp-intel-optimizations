// Model-free device probe for the fused Glimmer norm (norm.hpp). It runs on a GPU: only the lead runs it.
//
// Reference: the backend's own chain on the same buffers, dispatched as the backend dispatches it
//   post (rms_norm_mul_add_f32_slm_cached) -> pre (rms_norm_mul_f32_slm_cached) -> F32 -> F16 converter,
// built by norm-reference.cpp with the backend's flags. Every bit of r (F32) and of the half output is compared.
// The reference intermediate `a` (F32) is not an output of the fused kernel and is not compared.
//
// Usage: norm-probe [pre_eps] [rounds]       (defaults 1e-5, the f_norm_rms_eps of Muse-Glimmer 30B, and 16)
// Select the card with ONEAPI_DEVICE_SELECTOR=level_zero:0. Exit code 0 only when every check passes.
#include "norm-reference.hpp"
#include "norm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int           rows        = 512;
constexpr int           cols        = 6656;
constexpr size_t        n           = size_t(rows) * cols;
constexpr size_t        guard       = 4096;  // elements of sentinel on each side of every written buffer
// Fill byte of poison_all and of the guards. As F32 and as half it is a NaN, which no case may produce: a finite
// pattern such as 0xADAD occurs by chance in millions of half outputs.
constexpr unsigned char poison_byte = 0xFF;

bool g_ok = true;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    g_ok = false;
}

// A device buffer with guard words around it. The pointer handed out is the interior.
template <typename T> struct buffer {
    sycl::queue * q   = nullptr;
    T *           raw = nullptr;
    size_t        len = 0;

    buffer(sycl::queue & queue, size_t count) : q(&queue), len(count) {
        raw = sycl::malloc_device<T>(count + 2 * guard, queue);
        if (!raw) {
            throw std::runtime_error("device allocation failed");
        }
    }

    buffer(const buffer &)             = delete;
    buffer & operator=(const buffer &) = delete;

    ~buffer() { sycl::free(raw, *q); }

    T * data() const { return raw + guard; }

    void poison_all() const {
        std::vector<T> host(len + 2 * guard);
        std::memset(host.data(), poison_byte, host.size() * sizeof(T));
        q->memcpy(raw, host.data(), host.size() * sizeof(T)).wait();
    }

    void upload(const std::vector<T> & v) const {
        std::vector<T> host(len + 2 * guard);
        std::memset(host.data(), poison_byte, host.size() * sizeof(T));
        std::memcpy(host.data() + guard, v.data(), len * sizeof(T));
        q->memcpy(raw, host.data(), host.size() * sizeof(T)).wait();
    }

    std::vector<T> download() const {
        std::vector<T> host(len + 2 * guard);
        q->memcpy(host.data(), raw, host.size() * sizeof(T)).wait();
        return host;
    }
};

// Counts elements that differ in bits and whether the guards survived; also counts untouched (poison) elements.
struct verdict {
    size_t differ   = 0;
    size_t poisoned = 0;
    bool   guards   = true;
};

template <typename T> bool guards_intact(const std::vector<T> & host, size_t len) {
    for (size_t i = 0; i < guard; ++i) {
        unsigned char c[sizeof(T)];
        std::memcpy(c, &host[i], sizeof(T));
        unsigned char d[sizeof(T)];
        std::memcpy(d, &host[guard + len + i], sizeof(T));
        for (size_t b = 0; b < sizeof(T); ++b) {
            if (c[b] != poison_byte || d[b] != poison_byte) {
                return false;
            }
        }
    }
    return true;
}

template <typename T> verdict compare(const buffer<T> & a, const buffer<T> & b) {
    const auto ha = a.download(), hb = b.download();
    verdict    v;
    v.guards = guards_intact(ha, a.len) && guards_intact(hb, b.len);
    for (size_t i = 0; i < a.len; ++i) {
        v.differ += std::memcmp(&ha[guard + i], &hb[guard + i], sizeof(T)) != 0;
        if constexpr (sizeof(T) == 4) {
            uint32_t u;
            std::memcpy(&u, &hb[guard + i], 4);
            v.poisoned += u == 0xFFFFFFFFu;
        } else {
            uint16_t u;
            std::memcpy(&u, &hb[guard + i], 2);
            v.poisoned += u == 0xFFFF;
        }
    }
    return v;
}

// ---- inputs ----

struct rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;

    float next() {  // uniform in [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float(int32_t(s >> 33) - (1 << 30)) / float(1 << 30);
    }
};

struct input_case {
    std::string        name;
    std::vector<float> x, res, w_post, w_pre;
};

std::vector<float> fill(rng & g, size_t count, const std::function<float(rng &, size_t)> & f) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = f(g, i);
    }
    return v;
}

std::vector<input_case> make_cases() {
    std::vector<input_case> out;
    rng                     g;
    const auto              unit = [](rng & r, size_t) {
        return r.next();
    };
    const auto weight = [](rng & r, size_t) {
        return 0.5f + 0.5f * r.next();
    };
    const auto sign_of = [](rng & r, size_t i) {
        return (i & 1 ? -1.f : 1.f) * (0.1f + std::fabs(r.next()));
    };
    const auto add = [&](const char * name, std::function<float(rng &, size_t)> fx,
                         std::function<float(rng &, size_t)> fr) {
        out.push_back({ name, fill(g, n, fx), fill(g, n, fr), fill(g, cols, weight), fill(g, cols, weight) });
    };
    add("random unit scale", unit, unit);
    add(
        "random scales per row", [](rng & r, size_t i) { return r.next() * std::ldexp(1.f, int((i / cols) % 17) - 8); },
        unit);
    add("x zeros", [](rng &, size_t) { return 0.f; }, unit);
    add("x and res zeros", [](rng &, size_t) { return 0.f; }, [](rng &, size_t) { return 0.f; });
    add(
        "denormals", [](rng & r, size_t) { return r.next() * 1e-39f; },
        [](rng & r, size_t) { return r.next() * 1e-39f; });
    add("large", [](rng & r, size_t) { return r.next() * 3e15f; }, unit);
    add("sign mixes", sign_of, sign_of);
    add("outlier columns", [](rng & r, size_t i) { return (i % 997 == 0 ? 300.f : 1.f) * r.next(); }, unit);
    add("residual dominates", unit, [](rng & r, size_t) { return 4000.f * r.next(); });
    // cancellation: r near zero in places, so the second norm sees tiny values next to large ones
    add("cancellation", unit, [](rng & r, size_t) { return -r.next() * 0.01f; });
    return out;
}

// ---- runs ----

struct sets {
    buffer<float>      x, res, w_post, w_pre, r_ref, a_ref, r_fused;
    buffer<sycl::half> h_ref, h_fused;

    sets(sycl::queue & q) :
        x(q, n),
        res(q, n),
        w_post(q, cols),
        w_pre(q, cols),
        r_ref(q, n),
        a_ref(q, n),
        r_fused(q, n),
        h_ref(q, n),
        h_fused(q, n) {}
};

void upload_case(sets & s, const input_case & c) {
    s.x.upload(c.x);
    s.res.upload(c.res);
    s.w_post.upload(c.w_post);
    s.w_pre.upload(c.w_pre);
}

void reference_chain(sycl::queue & q, sets & s, float eps_post, float eps_pre, int wgs, std::vector<sycl::event> * ev) {
    if (!ev) {  // a timed run submits nothing but the three kernels
        s.r_ref.poison_all();
        s.a_ref.poison_all();
        s.h_ref.poison_all();
    }
    auto e0 = glimmer_ref_post(q, s.x.data(), s.w_post.data(), s.res.data(), s.r_ref.data(), cols, rows, eps_post, wgs);
    auto e1 = glimmer_ref_pre(q, s.r_ref.data(), s.w_pre.data(), s.a_ref.data(), cols, rows, eps_pre, wgs);
    auto e2 = glimmer_ref_cast(q, s.a_ref.data(), s.h_ref.data(), int64_t(n));
    if (ev) {
        *ev = { e0, e1, e2 };
    }
}

void fused_run(sycl::queue & q, sets & s, float eps_post, float eps_pre) {
    s.r_fused.poison_all();
    s.h_fused.poison_all();
    glimmer_norm_submit(q, s.x.data(), s.w_post.data(), s.res.data(), s.w_pre.data(), s.r_fused.data(),
                        s.h_fused.data(), rows, cols, eps_post, eps_pre);
}

void report(const char * name, const verdict & vr, const verdict & vh) {
    std::printf("case %-26s r_differ=%zu half_differ=%zu unwritten=%zu/%zu guards=%s\n", name, vr.differ, vh.differ,
                vr.poisoned, vh.poisoned, vr.guards && vh.guards ? "ok" : "BROKEN");
    if (vr.differ || vh.differ || vr.poisoned || vh.poisoned || !vr.guards || !vh.guards) {
        fail(name);
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0. : v[v.size() / 2];
}

double ns(const sycl::event & e, bool end) {
    return double(end ? e.get_profiling_info<sycl::info::event_profiling::command_end>() :
                        e.get_profiling_info<sycl::info::event_profiling::command_start>());
}

}  // namespace

int main(int argc, char ** argv) {
    const float eps_post = 1e-8f;
    const float eps_pre  = argc > 1 ? std::strtof(argv[1], nullptr) : 1e-5f;
    const int   rounds   = std::max(12, argc > 2 ? std::atoi(argv[2]) : 16);
    setvbuf(stdout, nullptr, _IOLBF, 0);

    sycl::queue q{
        sycl::gpu_selector_v, { sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() }
    };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::printf("eps_post=%g eps_pre=%g rows=%d cols=%d\n", eps_post, eps_pre, rows, cols);

    sets       s(q);
    const auto cases = make_cases();

    // 1. Bit identity on every input class.
    for (const auto & c : cases) {
        upload_case(s, c);
        reference_chain(q, s, eps_post, eps_pre, 1024, nullptr);
        fused_run(q, s, eps_post, eps_pre);
        q.wait();
        report(c.name.c_str(), compare(s.r_ref, s.r_fused), compare(s.h_ref, s.h_fused));
    }

    // 2. Negative controls on the first case: each must differ, or the comparison could not see the fault.
    {
        upload_case(s, cases[0]);
        fused_run(q, s, eps_post, eps_pre);
        reference_chain(q, s, eps_pre, eps_post, 1024, nullptr);  // swapped epsilons
        q.wait();
        const auto swapped_r = compare(s.r_ref, s.r_fused), swapped_h = compare(s.h_ref, s.h_fused);
        reference_chain(q, s, eps_post, eps_pre, 512, nullptr);  // changed reduction order: 512 threads per row
        q.wait();
        const auto order_r = compare(s.r_ref, s.r_fused), order_h = compare(s.h_ref, s.h_fused);
        std::printf("control swapped epsilons: r_differ=%zu half_differ=%zu (r may match: post eps is tiny)\n",
                    swapped_r.differ, swapped_h.differ);
        std::printf("control changed order:    r_differ=%zu half_differ=%zu (both must be > 0)\n", order_r.differ,
                    order_h.differ);
        if (!swapped_h.differ) {
            fail("swapped epsilon did not change the half output");
        }
        if (!order_r.differ || !order_h.differ) {
            fail("changed reduction order did not change the output");
        }
    }
    // Small x makes the post epsilon matter: a tiny-valued row shows an epsilon swap in r as well.
    {
        input_case c = cases[0];
        for (auto & v : c.x) {
            v *= 1e-4f;
        }
        upload_case(s, c);
        fused_run(q, s, eps_post, eps_pre);
        reference_chain(q, s, eps_pre, eps_post, 1024, nullptr);
        q.wait();
        const auto v = compare(s.r_ref, s.r_fused);
        std::printf("control swapped epsilons, tiny x: r_differ=%zu (must be > 0)\n", v.differ);
        if (!v.differ) {
            fail("swapped epsilon did not change r on tiny input");
        }
    }

    // 3. In place: r identical to x, then to res. Reference writes out of place.
    for (int which = 0; which < 2; ++which) {
        upload_case(s, cases[0]);
        reference_chain(q, s, eps_post, eps_pre, 1024, nullptr);
        s.h_fused.poison_all();
        float * target = which == 0 ? s.x.data() : s.res.data();
        glimmer_norm_submit(q, s.x.data(), s.w_post.data(), s.res.data(), s.w_pre.data(), target, s.h_fused.data(),
                            rows, cols, eps_post, eps_pre);
        q.wait();
        const auto & out = which == 0 ? s.x : s.res;
        report(which == 0 ? "in place r=x" : "in place r=res", compare(s.r_ref, out), compare(s.h_ref, s.h_fused));
    }

    // 4. Timing: reference chain and fused kernel interleaved, no per-event wait, rotated inputs so each
    // round reads cold-ish data. Events are read after one wait for the whole run.
    upload_case(s, cases[0]);
    q.wait();

    struct round {
        sycl::event a, b, c, f;
        bool        fused_first;
    };

    std::vector<round> log;
    for (int i = 0; i < rounds; ++i) {
        round r{};
        r.fused_first = i & 1;
        std::vector<sycl::event> ev;
        const auto               run_fused = [&] {
            r.f = glimmer_norm_submit(q, s.x.data(), s.w_post.data(), s.res.data(), s.w_pre.data(), s.r_fused.data(),
                                                    s.h_fused.data(), rows, cols, eps_post, eps_pre);
        };
        const auto run_ref = [&] {
            reference_chain(q, s, eps_post, eps_pre, 1024, &ev);
        };
        if (r.fused_first) {
            run_fused();
            run_ref();
        } else {
            run_ref();
            run_fused();
        }
        r.a = ev[0];
        r.b = ev[1];
        r.c = ev[2];
        log.push_back(r);
    }
    q.wait();
    std::vector<double> post, pre, cast, ref_sum, ref_span, fused, gap_in_ref;
    for (const auto & r : log) {
        post.push_back(ns(r.a, true) - ns(r.a, false));
        pre.push_back(ns(r.b, true) - ns(r.b, false));
        cast.push_back(ns(r.c, true) - ns(r.c, false));
        ref_sum.push_back(post.back() + pre.back() + cast.back());
        ref_span.push_back(ns(r.c, true) - ns(r.a, false));
        gap_in_ref.push_back(ref_span.back() - ref_sum.back());
        fused.push_back(ns(r.f, true) - ns(r.f, false));
    }
    std::printf("timing over %d rounds (us, medians; reference and fused alternate order):\n", rounds);
    std::printf("  ref post %.1f  ref pre %.1f  ref cast %.1f  sum of intervals %.1f\n", median(post) / 1e3,
                median(pre) / 1e3, median(cast) / 1e3, median(ref_sum) / 1e3);
    std::printf("  ref first-start to last-end %.1f  (gaps %.1f)\n", median(ref_span) / 1e3, median(gap_in_ref) / 1e3);
    std::printf("  fused %.1f\n", median(fused) / 1e3);
    std::printf("  saving per site: intervals %.1f us, with gaps %.1f us\n", (median(ref_sum) - median(fused)) / 1e3,
                (median(ref_span) - median(fused)) / 1e3);

    std::printf("norm-probe %s\n", g_ok ? "PASS" : "FAIL");
    return g_ok ? 0 : 1;
}

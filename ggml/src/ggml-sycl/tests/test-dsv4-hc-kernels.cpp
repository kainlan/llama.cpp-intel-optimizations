// DSV4_HC_PRE / _COMB / _POST, LIGHTNING_INDEXER and TOP_K_MASK kernels against an independent oracle, so a
// kernel that diverges from the op's definition fails on a host before it reaches a model.
//
// Host-only: the kernels run on the opencl:cpu SYCL device. No GPU, no model, no unified cache, no ggml graph.
// It compiles the SAME header-only kernels dsv4-hc.cpp / lightning-indexer.cpp / top-k-mask.cpp launch
// (dsv4-hc-kernels.hpp, lightning-indexer-kernel.hpp, top-k-mask-kernel.hpp), so the code under test is the shipped
// code.
//
// The oracles are written here from the op definitions in ggml.h -- they do not call the kernels, the backend, or
// the CPU backend's implementation. The HC and indexer oracles compute in double precision and are compared by NMSE;
// the top-k mask oracle moves the same raw cell patterns the kernel does and is compared bit for bit. K for the
// quantized indexer cases is
// quantized with ggml-base's reference quantizers and the oracle decodes it with ggml-base's to_float, a
// third implementation of the formats that shares nothing with lightning_indexer_k_elem.
//
// Every check that matters has a control: `controls` runs the SAME kernel output against an oracle that
// is wrong in exactly the way a plausible kernel bug would be (sigmoid dropped, null comb mistaken for a
// zero comb, one Sinkhorn iteration short, ReLU dropped, mask dropped; for the top-k mask: score liveness ignored,
// extra cells dropped, the mask's broadcast index dropped) and requires the comparison to REJECT it. A comparison that
// cannot reject those is decoration.
//
// Run: ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-dsv4-hc-kernels
// Exit 77 (ctest SKIP) when no opencl:cpu device is visible -- a skip is not a pass.

#include "../dsv4-hc-kernels.hpp"
#include "../dsv4-hc-predicates.hpp"
#include "../lightning-indexer-kernel.hpp"
#include "../lightning-indexer-predicate.hpp"
#include "../top-k-mask-kernel.hpp"
#include "../top-k-mask-predicate.hpp"
#include "sycl-kernel-profiler-off.hpp"
#include "sycl-test-skip.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace ggml_sycl_dsv4;
using namespace ggml_sycl_lightning_indexer;

namespace {

int g_cases  = 0;
int g_failed = 0;

// The K types the indexer predicate admits, generated from its own table: a type added there is exercised here
// (kernel cases and predicate cases) without an edit.
constexpr ggml_type INDEXER_K_TYPES[] = {
#define X(T) T,
    GGML_SYCL_LIGHTNING_INDEXER_K_TYPES(X)
#undef X
};

constexpr double NMSE_TOL     = 1e-9;
constexpr double NMSE_REJECTS = 1e-4;  // a control oracle must be at least this far from the kernel

// A loop that silently skipped its work would leave "no failure" standing, so each half of the run has a floor on
// the checks it produced: the decline matrix on its own, and the kernel checks on their own (so the predicate checks
// cannot stand in for them). The rule for both: about three quarters of what that half produces. The predicate half
// is device-independent, so that is simply its count; the kernel half depends on the device, so it is taken on the
// least capable one the test supports, which offers only one of the two sub-group sizes. That leaves room for cases
// to be added or reorganised and still trips when a whole loop stops running.
//
// Each family counts against its own floor, so one family's checks cannot stand in for another's: the HC and indexer
// floors were set on those two families together, and the top-k mask's on its own. A floor is a check of its own
// (expect_floor).
// DSV4_HC_* and LIGHTNING_INDEXER
constexpr int MIN_PREDICATE_CHECKS = 150;
constexpr int MIN_KERNEL_CHECKS    = 150;
// TOP_K_MASK; its kernel checks are device-independent (no sub-group size is required)
constexpr int MIN_TOP_K_MASK_PREDICATE_CHECKS = 32;
constexpr int MIN_TOP_K_MASK_KERNEL_CHECKS    = 60;

std::mt19937 g_rng(20261003);

float rnd(float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}

// ---- USM buffers (test-only; the backend itself allocates nothing) ---------------------------------------------

struct buf {
    sycl::queue * q = nullptr;
    float *       p = nullptr;
    size_t        n = 0;

    buf(sycl::queue & q, size_t n) : q(&q), p(sycl::malloc_shared<float>(n ? n : 1, q)), n(n) {}

    buf(const buf &)             = delete;
    buf & operator=(const buf &) = delete;

    ~buf() { sycl::free(p, *q); }

    void fill(float lo, float hi) {
        for (size_t i = 0; i < n; ++i) {
            p[i] = rnd(lo, hi);
        }
    }

    void fill_value(float v) {
        for (size_t i = 0; i < n; ++i) {
            p[i] = v;
        }
    }
};

// A logical [n0, n1, n2] float view with element strides, and the span of storage it needs.
struct view3 {
    int64_t n0, n1, n2;
    int64_t s0, s1, s2;

    size_t span() const { return (size_t) (1 + (n0 - 1) * s0 + (n1 - 1) * s1 + (n2 - 1) * s2); }

    size_t at(int64_t i0, int64_t i1, int64_t i2) const { return (size_t) (i0 * s0 + i1 * s1 + i2 * s2); }
};

view3 contiguous(int64_t n0, int64_t n1, int64_t n2) {
    return { n0, n1, n2, 1, n0, n0 * n1 };
}

// Same logical shape, rows and planes padded: the strides a view of a larger tensor has.
view3 padded(int64_t n0, int64_t n1, int64_t n2) {
    const int64_t s1 = n0 + 3;
    return { n0, n1, n2, 1, s1, s1 * n1 + 5 };
}

// ---- comparison ------------------------------------------------------------------------------------------------

// NMSE of `got` against `want`; -inf scores must match exactly. Returns 1e30 on a non-finite mismatch.
double nmse(const std::vector<double> & got, const std::vector<double> & want) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::isinf(want[i]) || std::isinf(got[i])) {
            if (want[i] != got[i]) {
                return 1e30;
            }
            continue;
        }
        if (std::isnan(got[i]) || std::isnan(want[i])) {
            return 1e30;
        }
        num += (got[i] - want[i]) * (got[i] - want[i]);
        den += want[i] * want[i];
    }
    return den > 0.0 ? num / den : num;
}

void report(const std::string & name, bool ok, double err) {
    ++g_cases;
    if (!ok) {
        ++g_failed;
    }
    printf("%s: %s (nmse %.3e)\n", ok ? "PASS" : "FAIL", name.c_str(), err);
}

void expect_match(const std::string & name, const std::vector<double> & got, const std::vector<double> & want) {
    const double e = nmse(got, want);
    report(name, e <= NMSE_TOL, e);
}

void expect_reject(const std::string & name, const std::vector<double> & got, const std::vector<double> & wrong) {
    const double e = nmse(got, wrong);
    report("control: " + name + " is rejected", e >= NMSE_REJECTS, e);
}

// A check whose measure is a count (mismatched cells, kept cells), not an error.
void report_count(const std::string & name, bool ok, int64_t n, const char * what) {
    ++g_cases;
    if (!ok) {
        ++g_failed;
    }
    printf("%s: %s (%lld %s)\n", ok ? "PASS" : "FAIL", name.c_str(), (long long) n, what);
}

// A family's floor: one check, failed when fewer than `floor` of its checks ran.
void expect_floor(const std::string & family, int ran, int floor) {
    report_count(family + " ran at least " + std::to_string(floor) + " checks", ran >= floor, ran, "ran");
}

// Storage outside the logical view must be exactly what the buffer held before the launch.
bool padding_untouched(const buf & b, const view3 & v, float sentinel) {
    std::vector<char> logical(b.n, 0);
    for (int64_t i2 = 0; i2 < v.n2; ++i2) {
        for (int64_t i1 = 0; i1 < v.n1; ++i1) {
            for (int64_t i0 = 0; i0 < v.n0; ++i0) {
                logical[v.at(i0, i1, i2)] = 1;
            }
        }
    }
    for (size_t i = 0; i < b.n; ++i) {
        if (!logical[i] && b.p[i] != sentinel) {
            return false;
        }
    }
    return true;
}

// ---- DSV4_HC_PRE -----------------------------------------------------------------------------------------------

std::vector<double> pre_oracle(const buf &   x,
                               const view3 & vx,
                               const buf &   w,
                               const view3 & vw,
                               bool          gated,
                               float         scale,
                               bool          wrong_no_sigmoid = false) {
    std::vector<double> out;
    for (int64_t t = 0; t < vx.n2; ++t) {
        for (int64_t i = 0; i < vx.n0; ++i) {
            double sum = 0.0;
            for (int64_t h = 0; h < vx.n1; ++h) {
                const double xv = x.p[vx.at(i, h, t)];
                double       wv;
                if (gated) {
                    const double g = w.p[vw.at(i, h, t)];
                    wv             = wrong_no_sigmoid ? g : 1.0 / (1.0 + std::exp(-g));
                } else {
                    wv = w.p[vw.at(h, t, 0)];
                }
                sum += xv * wv;
            }
            out.push_back((double) scale * sum);
        }
    }
    return out;
}

void test_pre(sycl::queue & q, int64_t n_embd, int64_t hc, int64_t n_tokens, bool gated, bool pad) {
    const view3 vx = pad ? padded(n_embd, hc, n_tokens) : contiguous(n_embd, hc, n_tokens);
    // gated: the weights are gate logits shaped like x; else [hc, n_tokens] per-stream weights
    const view3 vw = gated ? (pad ? padded(n_embd, hc, n_tokens) : contiguous(n_embd, hc, n_tokens)) :
                             (pad ? view3{ hc, n_tokens, 1, 1, hc + 2, (hc + 2) * n_tokens } :
                                    view3{ hc, n_tokens, 1, 1, hc, hc * n_tokens });
    const view3 vd = pad ? view3{ n_embd, n_tokens, 1, 1, n_embd + 7, (n_embd + 7) * n_tokens } :
                           view3{ n_embd, n_tokens, 1, 1, n_embd, n_embd * n_tokens };

    buf x(q, vx.span());
    buf w(q, vw.span());
    buf d(q, vd.span());
    x.fill(-1.0f, 1.0f);
    w.fill(gated ? -4.0f : 0.0f, gated ? 4.0f : 1.0f);
    d.fill_value(12345.0f);

    const float scale = gated ? 1.0f / (float) hc : 1.0f;

    hc_pre_args a = {};
    a.x           = x.p;
    a.w           = w.p;
    a.dst         = d.p;
    a.n_embd      = n_embd;
    a.hc          = hc;
    a.n_tokens    = n_tokens;
    a.sx0 = vx.s0, a.sx1 = vx.s1, a.sx2 = vx.s2;
    a.sw0 = vw.s0, a.sw1 = vw.s1, a.sw2 = gated ? vw.s2 : 0;
    a.sd0 = vd.s0, a.sd1 = vd.s1;
    a.scale = scale;
    a.gated = gated;
    hc_pre_launch(q, a);
    q.wait_and_throw();

    std::vector<double> got;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t i = 0; i < n_embd; ++i) {
            got.push_back(d.p[(size_t) (i * vd.s0 + t * vd.s1)]);
        }
    }
    const std::string name = "pre n_embd=" + std::to_string(n_embd) + " hc=" + std::to_string(hc) +
                             " tokens=" + std::to_string(n_tokens) + (gated ? " gated" : " plain") +
                             (pad ? " strided" : "");
    expect_match(name, got, pre_oracle(x, vx, w, vw, gated, scale));
    if (pad) {
        report(name + " leaves padding alone", padding_untouched(d, vd, 12345.0f), 0.0);
    }
    if (gated && n_embd * n_tokens >= 64) {
        expect_reject("pre gated vs no sigmoid", got, pre_oracle(x, vx, w, vw, true, scale, true));
    }
}

// ---- DSV4_HC_COMB ----------------------------------------------------------------------------------------------

// The oracle's layout, from the op definition in ggml.h rather than from the kernel: per token, mixes[:, t] is
// [pre(4), post(4), comb(4 x 4)], so source stream s, destination d of the comb sits at HC_COMB_COMB_OFFSET + 4 s + d.
std::vector<double> comb_oracle(const buf &   mixes,
                                const view3 & vm,
                                const buf &   scale,
                                int64_t       ss0,
                                const buf &   base,
                                int64_t       sb0,
                                double        eps,
                                int           n_iter) {
    const int64_t       n_tokens = vm.n1;
    std::vector<double> out(16 * (size_t) n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        double m[4][4];  // m[src][dst]
        for (int s = 0; s < HC_COMB_STREAMS; ++s) {
            double mx = -1e300;
            for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                const int64_t idx = HC_COMB_COMB_OFFSET + HC_COMB_STREAMS * s + d;
                m[s][d] =
                    (double) mixes.p[vm.at(idx, t, 0)] * scale.p[HC_COMB_SCALE_COMB_IDX * ss0] + base.p[idx * sb0];
                mx = std::max(mx, m[s][d]);
            }
            double sum = 0.0;
            for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                m[s][d] = std::exp(m[s][d] - mx);
                sum += m[s][d];
            }
            for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                m[s][d] = m[s][d] / sum + eps;
            }
        }
        auto cols = [&] {
            for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                double sum = eps;
                for (int s = 0; s < HC_COMB_STREAMS; ++s) {
                    sum += m[s][d];
                }
                for (int s = 0; s < HC_COMB_STREAMS; ++s) {
                    m[s][d] /= sum;
                }
            }
        };
        auto rows = [&] {
            for (int s = 0; s < HC_COMB_STREAMS; ++s) {
                double sum = eps;
                for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                    sum += m[s][d];
                }
                for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                    m[s][d] /= sum;
                }
            }
        };
        cols();
        for (int i = 1; i < n_iter; ++i) {
            rows();
            cols();
        }
        for (int s = 0; s < HC_COMB_STREAMS; ++s) {
            for (int d = 0; d < HC_COMB_STREAMS; ++d) {
                out[(size_t) (d + HC_COMB_STREAMS * s + HC_COMB_STREAMS * HC_COMB_STREAMS * t)] = m[s][d];
            }
        }
    }
    return out;
}

// `pad` strides every operand the way a view of a larger tensor is strided: mixes, scale and base with an element
// stride of 2 plus slack between columns, dst with padded rows and planes. A kernel that assumes packed strides, or
// that touches the slack, fails the comparison or the padding check.
void test_comb(sycl::queue & q, int64_t n_tokens, int n_iter, float eps, bool pad = false) {
    constexpr int64_t SCALE_LEN = HC_COMB_SCALE_COMB_IDX + 1;
    const int64_t     elem      = pad ? 2 : 1;
    const view3       vm        = pad ? view3{ HC_COMB_MIX_DIM, n_tokens, 1, elem, HC_COMB_MIX_DIM * elem + 3, 0 } :
                                        view3{ HC_COMB_MIX_DIM, n_tokens, 1, 1, HC_COMB_MIX_DIM, 0 };
    const view3       vd        = pad ? padded(HC_COMB_STREAMS, HC_COMB_STREAMS, n_tokens) :
                                        contiguous(HC_COMB_STREAMS, HC_COMB_STREAMS, n_tokens);
    buf               mixes(q, vm.span());
    buf               scale(q, 1 + (SCALE_LEN - 1) * elem);
    buf               base(q, 1 + (HC_COMB_MIX_DIM - 1) * elem);
    buf               d(q, vd.span());
    // logits spread over about +-8, so the softmax is peaky and Sinkhorn has real work to do; near-uniform
    // logits leave every normalisation an almost-no-op and no mutation of it would show
    mixes.fill(-2.0f, 2.0f);
    scale.fill(2.0f, 3.0f);
    base.fill(-1.0f, 1.0f);
    d.fill_value(12345.0f);

    hc_comb_args a = {};
    a.mixes        = mixes.p;
    a.scale        = scale.p;
    a.base         = base.p;
    a.dst          = d.p;
    a.n_tokens     = n_tokens;
    a.sm0 = vm.s0, a.sm1 = vm.s1;
    a.ss0 = elem;
    a.sb0 = elem;
    a.sd0 = vd.s0, a.sd1 = vd.s1, a.sd2 = vd.s2;
    a.eps    = eps;
    a.n_iter = n_iter;
    hc_comb_launch(q, a);
    q.wait_and_throw();

    std::vector<double> got;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < HC_COMB_STREAMS; ++s) {
            for (int64_t dd = 0; dd < HC_COMB_STREAMS; ++dd) {
                got.push_back(d.p[vd.at(dd, s, t)]);
            }
        }
    }
    const std::string name =
        "comb tokens=" + std::to_string(n_tokens) + " n_iter=" + std::to_string(n_iter) + (pad ? " strided" : "");
    expect_match(name, got, comb_oracle(mixes, vm, scale, elem, base, elem, eps, n_iter));
    if (pad) {
        report(name + " leaves padding alone", padding_untouched(d, vd, 12345.0f), 0.0);
    }
    if (n_iter > 1) {
        // Sinkhorn converges within a few iterations, so "one iteration fewer" is not a different answer;
        // a kernel that never ran the row normalisation (n_iter == 1) is.
        expect_reject(name + " vs no row normalisation", got, comb_oracle(mixes, vm, scale, elem, base, elem, eps, 1));
    }
}

// ---- DSV4_HC_POST ----------------------------------------------------------------------------------------------

std::vector<double> post_oracle(const buf &   x,
                                const view3 & vx,
                                const buf &   res,
                                const view3 & vr,
                                const buf &   post,
                                const view3 & vp,
                                const buf *   comb,
                                const view3 & vc,
                                bool          wrong_zero_comb = false) {
    const int64_t       n_embd = vx.n0, n_tokens = vx.n1, hc = vr.n1;
    std::vector<double> out;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t d = 0; d < hc; ++d) {
            for (int64_t i = 0; i < n_embd; ++i) {
                double sum = (double) x.p[vx.at(i, t, 0)] * post.p[vp.at(d, t, 0)];
                if (comb != nullptr) {
                    for (int64_t s = 0; s < hc; ++s) {
                        sum += (double) res.p[vr.at(i, s, t)] * comb->p[vc.at(d, s, t)];
                    }
                } else if (!wrong_zero_comb) {
                    sum += res.p[vr.at(i, d, t)];
                }
                out.push_back(sum);
            }
        }
    }
    return out;
}

void test_post(sycl::queue & q, int64_t n_embd, int64_t hc, int64_t n_tokens, bool identity, bool pad) {
    const view3 vx = pad ? view3{ n_embd, n_tokens, 1, 1, n_embd + 3, (n_embd + 3) * n_tokens } :
                           view3{ n_embd, n_tokens, 1, 1, n_embd, n_embd * n_tokens };
    const view3 vr = pad ? padded(n_embd, hc, n_tokens) : contiguous(n_embd, hc, n_tokens);
    const view3 vp =
        pad ? view3{ hc, n_tokens, 1, 1, hc + 1, (hc + 1) * n_tokens } : view3{ hc, n_tokens, 1, 1, hc, hc * n_tokens };
    const view3 vc = pad ? padded(hc, hc, n_tokens) : contiguous(hc, hc, n_tokens);
    const view3 vd = pad ? padded(n_embd, hc, n_tokens) : contiguous(n_embd, hc, n_tokens);

    buf x(q, vx.span());
    buf res(q, vr.span());
    buf post(q, vp.span());
    buf comb(q, vc.span());
    buf d(q, vd.span());
    x.fill(-1.0f, 1.0f);
    res.fill(-1.0f, 1.0f);
    post.fill(0.0f, 2.0f);
    comb.fill(0.0f, 1.0f);
    d.fill_value(12345.0f);

    hc_post_args a = {};
    a.x            = x.p;
    a.residual     = res.p;
    a.post         = post.p;
    a.comb         = identity ? nullptr : comb.p;
    a.dst          = d.p;
    a.n_embd       = n_embd;
    a.hc           = hc;
    a.n_tokens     = n_tokens;
    a.sx0 = vx.s0, a.sx1 = vx.s1;
    a.sr0 = vr.s0, a.sr1 = vr.s1, a.sr2 = vr.s2;
    a.sp0 = vp.s0, a.sp1 = vp.s1;
    a.sc0 = identity ? 0 : vc.s0, a.sc1 = identity ? 0 : vc.s1, a.sc2 = identity ? 0 : vc.s2;
    a.sd0 = vd.s0, a.sd1 = vd.s1, a.sd2 = vd.s2;
    hc_post_launch(q, a);
    q.wait_and_throw();

    std::vector<double> got;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t dd = 0; dd < hc; ++dd) {
            for (int64_t i = 0; i < n_embd; ++i) {
                got.push_back(d.p[vd.at(i, dd, t)]);
            }
        }
    }
    const std::string name = "post n_embd=" + std::to_string(n_embd) + " hc=" + std::to_string(hc) +
                             " tokens=" + std::to_string(n_tokens) + (identity ? " identity" : " comb") +
                             (pad ? " strided" : "");
    expect_match(name, got, post_oracle(x, vx, res, vr, post, vp, identity ? nullptr : &comb, vc));
    if (pad) {
        report(name + " leaves padding alone", padding_untouched(d, vd, 12345.0f), 0.0);
    }
    if (identity && n_embd * hc * n_tokens >= 64) {
        expect_reject("post identity vs zero comb", got, post_oracle(x, vx, res, vr, post, vp, nullptr, vc, true));
    }
}

// ---- LIGHTNING_INDEXER -----------------------------------------------------------------------------------------

struct lightning_indexer_case {
    int64_t   n_embd, n_head, n_kv, n_batch, n_stream, nem3;
    ggml_type type;
    bool      pad          = false;  // strided q/k/w/m/dst with slack
    int64_t   max_groups_x = 0;      // launch grid width cap (0: the production default)
};

std::vector<double> lightning_indexer_oracle(const std::vector<float> &     q,
                                             const std::vector<float> &     kf,
                                             const std::vector<float> &     w,
                                             const std::vector<float> &     m,
                                             const lightning_indexer_case & c,
                                             bool                           wrong_no_relu = false,
                                             bool                           wrong_no_mask = false) {
    std::vector<double> out;
    for (int64_t s = 0; s < c.n_stream; ++s) {
        for (int64_t t = 0; t < c.n_batch; ++t) {
            for (int64_t ik = 0; ik < c.n_kv; ++ik) {
                double score = 0.0;
                for (int64_t h = 0; h < c.n_head; ++h) {
                    double dot = 0.0;
                    for (int64_t e = 0; e < c.n_embd; ++e) {
                        dot += (double) q[(size_t) (e + c.n_embd * (h + c.n_head * (t + c.n_batch * s)))] *
                               kf[(size_t) (e + c.n_embd * (ik + c.n_kv * s))];
                    }
                    score +=
                        (wrong_no_relu ? dot : std::max(dot, 0.0)) * w[(size_t) (h + c.n_head * (t + c.n_batch * s))];
                }
                const double mv = m[(size_t) (ik + c.n_kv * (t + c.n_batch * (s % c.nem3)))];
                out.push_back(wrong_no_mask ? score : score + mv);
            }
        }
    }
    return out;
}

template <int LANES> void test_lightning_indexer(sycl::queue & q, const lightning_indexer_case & c) {
    // K rows: random floats, stored in c.type with ggml-base's reference quantizer, decoded back by its to_float
    const ggml_type_traits * tr        = ggml_get_type_traits(c.type);
    const size_t             row_bytes = ggml_row_size(c.type, c.n_embd);
    std::vector<float>       kf((size_t) (c.n_embd * c.n_kv * c.n_stream));
    for (float & v : kf) {
        v = rnd(-1.0f, 1.0f);
    }
    std::vector<char> kq(row_bytes * (size_t) (c.n_kv * c.n_stream));
    for (int64_t r = 0; r < c.n_kv * c.n_stream; ++r) {
        char *  dstrow = kq.data() + row_bytes * (size_t) r;
        float * src    = kf.data() + (size_t) (c.n_embd * r);
        if (c.type == GGML_TYPE_F32) {
            std::memcpy(dstrow, src, row_bytes);
        } else {
            tr->from_float_ref(src, dstrow, c.n_embd);
            tr->to_float(dstrow, src, c.n_embd);  // the oracle reads what the kernel reads
        }
    }

    std::vector<float> qv((size_t) (c.n_embd * c.n_head * c.n_batch * c.n_stream));
    std::vector<float> wv((size_t) (c.n_head * c.n_batch * c.n_stream));
    std::vector<float> mv((size_t) (c.n_kv * c.n_batch * c.nem3));
    for (float & v : qv) {
        v = rnd(-1.0f, 1.0f);
    }
    for (float & v : wv) {
        v = rnd(0.0f, 1.0f);
    }
    for (float & v : mv) {
        // a causal-style mask: most keys visible, some -inf
        v = rnd(0.0f, 1.0f) < 0.2f ? -INFINITY : 0.0f;
    }

    // Strides in bytes. `pad` gives every row and plane the slack a view of a larger tensor has, so a kernel that
    // assumes packed strides, or reads or writes the slack, is caught.
    const size_t pq1 = c.pad ? 16 : 0, pq2 = c.pad ? 32 : 0, pq3 = c.pad ? 64 : 0;
    const size_t pk2 = c.pad ? 32 : 0, pk3 = c.pad ? 64 : 0;
    const size_t pw1 = c.pad ? 16 : 0, pw3 = c.pad ? 32 : 0;
    const size_t pm1 = c.pad ? 8 : 0, pm3 = c.pad ? 16 : 0;
    const size_t pd1 = c.pad ? 3 * sizeof(float) : 0, pd3 = c.pad ? 5 * sizeof(float) : 0;

    lightning_indexer_args a = {};
    a.k_type                 = c.type;
    a.n_embd                 = c.n_embd;
    a.n_head                 = c.n_head;
    a.n_batch                = c.n_batch;
    a.n_stream               = c.n_stream;
    a.n_kv                   = c.n_kv;
    a.nem3                   = c.nem3;
    a.nbq1                   = sizeof(float) * c.n_embd + pq1;
    a.nbq2                   = a.nbq1 * c.n_head + pq2;
    a.nbq3                   = a.nbq2 * c.n_batch + pq3;
    a.nbk2                   = row_bytes + pk2;
    a.nbk3                   = a.nbk2 * c.n_kv + pk3;
    a.nbw1                   = sizeof(float) * c.n_head + pw1;
    a.nbw3                   = a.nbw1 * c.n_batch + pw3;
    a.nbm1                   = sizeof(sycl::half) * c.n_kv + pm1;
    a.nbm3                   = a.nbm1 * c.n_batch + pm3;
    a.nb1                    = sizeof(float) * c.n_kv + pd1;
    a.nb3                    = a.nb1 * c.n_batch + pd3;

    // whole buffers start as garbage (K as garbage blocks too), so only the strided view is meaningful
    auto alloc = [&](size_t bytes) {
        char * p = sycl::malloc_shared<char>(bytes ? bytes : 1, q);
        std::memset(p, 0x5a, bytes);
        return p;
    };
    char *       dq           = alloc(a.nbq3 * c.n_stream);
    char *       dk           = alloc(a.nbk3 * c.n_stream);
    char *       dw           = alloc(a.nbw3 * c.n_stream);
    char *       dm           = alloc(a.nbm3 * c.nem3);
    float *      dd           = (float *) alloc(a.nb3 * c.n_stream);
    const size_t n_dst_floats = a.nb3 * c.n_stream / sizeof(float);
    for (size_t i = 0; i < n_dst_floats; ++i) {
        dd[i] = 12345.0f;
    }

    for (int64_t s = 0; s < c.n_stream; ++s) {
        for (int64_t t = 0; t < c.n_batch; ++t) {
            for (int64_t h = 0; h < c.n_head; ++h) {
                std::memcpy(dq + s * a.nbq3 + t * a.nbq2 + h * a.nbq1,
                            qv.data() + (size_t) (c.n_embd * (h + c.n_head * (t + c.n_batch * s))),
                            sizeof(float) * c.n_embd);
            }
            std::memcpy(dw + s * a.nbw3 + t * a.nbw1, wv.data() + (size_t) (c.n_head * (t + c.n_batch * s)),
                        sizeof(float) * c.n_head);
        }
        for (int64_t ik = 0; ik < c.n_kv; ++ik) {
            std::memcpy(dk + s * a.nbk3 + ik * a.nbk2, kq.data() + row_bytes * (size_t) (ik + c.n_kv * s), row_bytes);
        }
    }
    for (int64_t sm = 0; sm < c.nem3; ++sm) {
        for (int64_t t = 0; t < c.n_batch; ++t) {
            for (int64_t ik = 0; ik < c.n_kv; ++ik) {
                ((sycl::half *) (dm + sm * a.nbm3 + t * a.nbm1))[ik] =
                    (sycl::half) mv[(size_t) (ik + c.n_kv * (t + c.n_batch * sm))];
            }
        }
    }
    a.q = dq, a.k = dk, a.w = dw, a.m = dm, a.dst = dd;

    const bool launched = lightning_indexer_launch<LANES>(q, a, c.max_groups_x);
    q.wait_and_throw();

    const std::string name = std::string("indexer lanes=") + std::to_string(LANES) +
                             " n_embd=" + std::to_string(c.n_embd) + " heads=" + std::to_string(c.n_head) +
                             " kv=" + std::to_string(c.n_kv) + " batch=" + std::to_string(c.n_batch) +
                             " streams=" + std::to_string(c.n_stream) + " mask_streams=" + std::to_string(c.nem3) +
                             " K=" + ggml_type_name(c.type) + (c.pad ? " strided" : "") +
                             (c.max_groups_x ? " groups_x<=" + std::to_string(c.max_groups_x) : "");
    if (!launched) {
        report(name + " launches", false, 0.0);
    } else {
        // the half mask rounds -inf/0 exactly, so the oracle may use the float mask
        std::vector<double> got;
        size_t              n_slack_touched = 0;
        std::vector<char>   seen(n_dst_floats, 0);
        for (int64_t s = 0; s < c.n_stream; ++s) {
            for (int64_t t = 0; t < c.n_batch; ++t) {
                for (int64_t ik = 0; ik < c.n_kv; ++ik) {
                    const size_t at = (size_t) (ik + t * (a.nb1 / sizeof(float)) + s * (a.nb3 / sizeof(float)));
                    got.push_back(dd[at]);
                    seen[at] = 1;
                }
            }
        }
        for (size_t i = 0; i < n_dst_floats; ++i) {
            n_slack_touched += !seen[i] && dd[i] != 12345.0f;
        }
        expect_match(name, got, lightning_indexer_oracle(qv, kf, wv, mv, c));
        if (c.pad) {
            report(name + " leaves padding alone", n_slack_touched == 0, (double) n_slack_touched);
        }
        if (c.n_kv * c.n_batch >= 16 && c.n_head >= 4) {
            expect_reject(name + " vs no ReLU", got, lightning_indexer_oracle(qv, kf, wv, mv, c, true, false));
            expect_reject(name + " vs no mask", got, lightning_indexer_oracle(qv, kf, wv, mv, c, false, true));
        }
    }

    sycl::free(dq, q);
    sycl::free(dk, q);
    sycl::free(dw, q);
    sycl::free(dm, q);
    sycl::free(dd, q);
}

// launch returns true for exactly the (K type, n_embd) combinations the predicate admits at this lane count and
// false for every other, without touching the queue; nothing else asserts the `false` half, and a launcher that
// silently ran nothing for an unadmitted shape would leave its destination unwritten.
template <int LANES> void test_lightning_indexer_dispatch(sycl::queue & q) {
    int mismatches = 0;
    int admitted   = 0;
    int refused    = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        for (int64_t n_embd : { 16LL, 32LL, 48LL, 64LL, 128LL, 256LL, 512LL, 1024LL }) {
            lightning_indexer_args a = {};
            a.k_type                 = (ggml_type) t;
            a.n_embd                 = n_embd;  // every size/count is zero: an admitted launch is a no-op range
            const bool want = k_type_supported((ggml_type) t) && n_embd % LANES == 0 && epl_supported(n_embd / LANES);
            const bool got  = lightning_indexer_launch<LANES>(q, a);
            q.wait_and_throw();
            mismatches += got != want;
            admitted += got;
            refused += !got;
        }
    }
    report("indexer launch lanes=" + std::to_string(LANES) +
               " returns true for exactly the admitted (K type, n_embd) pairs",
           mismatches == 0, (double) mismatches);
    // non-vacuous: both halves of the assertion were exercised
    report("indexer launch lanes=" + std::to_string(LANES) + " dispatch matrix has admitted and refused pairs",
           admitted > 0 && refused > 0, (double) (admitted + refused));
}

// The grid arithmetic that keeps the launch inside 32-bit work-item ids. The shapes that overflowed a 1D range
// are too big to run here, so the arithmetic is checked on them directly, with the hardware-independent bound
// the compiler assumes (every global range dimension below 2^31, every group count below 2^31).
void test_lightning_indexer_dims() {
    const int64_t INT_RANGE = int64_t(1) << 31;

    struct shape {
        const char * what;
        int64_t      n_rows;
    };

    const shape shapes[] = {
        { "empty",                                     0                      },
        { "one row",                                   1                      },
        { "one block",                                 4                      },
        { "one past a block",                          5                      },
        { "ub=512 kv=131072 (the no -c case)",         512LL * 131072         },
        { "ub=2048 kv=32768",                          2048LL * 32768         },
        { "2^26 - 1 rows (last 1D range that fit)",    (int64_t(1) << 26) - 1 },
        { "2^26 rows (first 1D overflow at 32 lanes)", int64_t(1) << 26       },
        { "ub=2048 kv=1048576",                        2048LL * 1048576       },
        { "4 streams of ub=512 kv=1048576",            4LL * 512 * 1048576    },
    };
    for (const shape & s : shapes) {
        const auto    d      = lightning_indexer_launch_dims(s.n_rows, 0);
        const int64_t groups = d.groups_x * d.groups_y;
        const bool    covers = s.n_rows == 0 ? d.groups_y == 0 : groups * LIGHTNING_INDEXER_ROWS_PER_BLOCK >= s.n_rows;
        const bool    tight  = s.n_rows == 0 || (groups - d.groups_x) * LIGHTNING_INDEXER_ROWS_PER_BLOCK < s.n_rows;
        for (int lanes : { 16, 32 }) {
            const bool fits =
                d.groups_x * LIGHTNING_INDEXER_ROWS_PER_BLOCK * lanes < INT_RANGE && d.groups_y < INT_RANGE;
            report(std::string("indexer grid ") + s.what + " lanes=" + std::to_string(lanes) +
                       " covers every row, wastes under one grid row, every dimension fits 32-bit ids",
                   covers && tight && fits, (double) groups);
        }
    }
    // a 1D range for the overflow shapes WOULD have exceeded the id range: the control that makes the above bite
    report("control: a 1D range for 2^26 rows at 32 lanes exceeds the 32-bit id range",
           ((int64_t(1) << 26) + LIGHTNING_INDEXER_ROWS_PER_BLOCK - 1) / LIGHTNING_INDEXER_ROWS_PER_BLOCK *
                   LIGHTNING_INDEXER_ROWS_PER_BLOCK * 32 >=
               INT_RANGE,
           0.0);
}

// ---- TOP_K_MASK ------------------------------------------------------------------------------------------------
//
// The kernel moves raw cell patterns, so the oracle does too and the comparison is bit-exact: a kept cell is the mask's
// own pattern and every other cell is the -inf pattern of the dst type. Cells and picks are drawn partly out of range,
// scores partly -inf and NaN, so every skip rule of the op is exercised.

template <typename T> struct ubuf {
    sycl::queue * q = nullptr;
    T *           p = nullptr;
    size_t        n = 0;

    ubuf(sycl::queue & q, size_t n) : q(&q), p(sycl::malloc_shared<T>(n ? n : 1, q)), n(n) {}

    ubuf(const ubuf &)             = delete;
    ubuf & operator=(const ubuf &) = delete;

    ~ubuf() { sycl::free(p, *q); }
};

// A logical 4-D view with element strides: packed, or with every row and plane padded, and with s0 elements between
// consecutive entries of a row (an index operand may be strided in dim 0; a mask or dst row may not).
struct view4 {
    int64_t ne[4];
    int64_t s[4];

    size_t span() const {
        int64_t last = 0;
        for (int d = 0; d < 4; ++d) {
            last += (ne[d] - 1) * s[d];
        }
        return (size_t) (last + 1);
    }

    size_t at(int64_t i0, int64_t i1, int64_t i2, int64_t i3) const {
        return (size_t) (i0 * s[0] + i1 * s[1] + i2 * s[2] + i3 * s[3]);
    }
};

view4 make_view4(int64_t n0, int64_t n1, int64_t n2, int64_t n3, bool pad, int64_t s0 = 1) {
    view4 v = {};
    v.ne[0] = n0;
    v.ne[1] = n1;
    v.ne[2] = n2;
    v.ne[3] = n3;
    v.s[0]  = s0;
    v.s[1]  = n0 * s0 + (pad ? 3 : 0);
    v.s[2]  = v.s[1] * n1 + (pad ? 5 : 0);
    v.s[3]  = v.s[2] * n2 + (pad ? 7 : 0);
    return v;
}

struct top_k_mask_case {
    const char * what;
    int64_t      n_kv;
    int64_t      n_blk;  // 0: no blocks, a pick is a cell
    int64_t      n_pick;
    int64_t      n_top;
    int64_t      n_extra;  // 0: no extra cells
    bool         score;
    int64_t      ne1, ne2, ne3;
    int64_t      m1, m2, m3;  // the mask's extents, broadcast to the rows
    bool         pad = false;  // every operand's rows and planes padded
    int64_t      s0  = 1;      // the dim-0 element stride of top_k, score, blocks and extra
};

// The result the op defines, cell by cell. `wrong` selects a control: 0 the op itself, 1 every pick live (score
// ignored), 2 the extra cells dropped, 3 every row reading the first mask row (the broadcast index dropped).
template <typename T>
std::vector<T> top_k_mask_oracle(const top_k_mask_case & c,
                                 T                       ninf,
                                 const ubuf<T> &         mask,
                                 const view4 &           vm,
                                 const ubuf<int32_t> &   top_k,
                                 const view4 &           vk,
                                 const ubuf<float> *     score,
                                 const view4 &           vs,
                                 const ubuf<int32_t> *   blocks,
                                 const view4 &           vb,
                                 const ubuf<int32_t> *   extra,
                                 const view4 &           ve,
                                 int                     wrong) {
    const int64_t  n_pick = c.n_blk > 0 ? c.n_pick : c.score ? c.n_pick : c.n_kv;
    std::vector<T> out;
    for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
        for (int64_t i2 = 0; i2 < c.ne2; ++i2) {
            for (int64_t i1 = 0; i1 < c.ne1; ++i1) {
                std::vector<T> row(c.n_kv, ninf);
                const int64_t  r1   = wrong == 3 ? 0 : i1 % c.m1;
                const int64_t  r2   = wrong == 3 ? 0 : i2 % c.m2;
                const int64_t  r3   = wrong == 3 ? 0 : i3 % c.m3;
                auto           keep = [&](int64_t cell) {
                    if (cell >= 0 && cell < c.n_kv) {
                        row[cell] = mask.p[vm.at(cell, r1, r2, r3)];
                    }
                };
                for (int64_t j = 0; j < c.n_top; ++j) {
                    const int64_t p = top_k.p[vk.at(j, i1, i2, i3)];
                    if (p < 0 || p >= n_pick) {
                        continue;
                    }
                    if (score && wrong != 1) {
                        const float s = score->p[vs.at(p, i1, i2, i3)];
                        if (std::isnan(s) || s == -INFINITY) {
                            continue;
                        }
                    }
                    if (!blocks) {
                        keep(p);
                        continue;
                    }
                    for (int64_t k = 0; k < c.n_blk; ++k) {
                        keep(blocks->p[vb.at(k, p, 0, 0)]);
                    }
                }
                if (extra && wrong != 2) {
                    for (int64_t j = 0; j < c.n_extra; ++j) {
                        keep(extra->p[ve.at(j, i1, i2, i3)]);
                    }
                }
                out.insert(out.end(), row.begin(), row.end());
            }
        }
    }
    return out;
}

// The cells that differ, or -1 when the two results differ in size, which fails both a match (0 wanted) and a
// control (more than 0 wanted).
template <typename T> int64_t count_mismatches(const std::vector<T> & got, const std::vector<T> & want) {
    if (got.size() != want.size()) {
        return -1;
    }
    int64_t n = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        n += got[i] != want[i];
    }
    return n;
}

// Points the first extra cell of every row at a cell that no live pick of that row keeps and whose mask value is
// finite, so the row changes when the extra cells are dropped. Random extra cells can all land on kept cells, outside
// the row or on -inf mask cells (they did in the qwen4exp decode shape), and the control that drops them then compares
// equal and proves nothing. `without_extra` is the op's result with the extra cells dropped. Returns the rows seeded.
template <typename T>
int64_t top_k_mask_seed_uncovered_extra(const top_k_mask_case & c,
                                        T                       ninf,
                                        const std::vector<T> &  without_extra,
                                        const ubuf<T> &         mask,
                                        const view4 &           vm,
                                        ubuf<int32_t> &         extra,
                                        const view4 &           ve) {
    int64_t seeded = 0;
    int64_t row    = 0;
    for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
        for (int64_t i2 = 0; i2 < c.ne2; ++i2) {
            for (int64_t i1 = 0; i1 < c.ne1; ++i1, ++row) {
                const T * cells = without_extra.data() + row * c.n_kv;
                // start the search at a different cell in each row, so the seeded cells are spread over the row
                for (int64_t k = 0; k < c.n_kv; ++k) {
                    const int64_t cell = (k + row * 7919) % c.n_kv;
                    const T       v    = mask.p[vm.at(cell, i1 % c.m1, i2 % c.m2, i3 % c.m3)];
                    if (cells[cell] == ninf && v != ninf) {
                        extra.p[ve.at(0, i1, i2, i3)] = (int32_t) cell;
                        ++seeded;
                        break;
                    }
                }
            }
        }
    }
    return seeded;
}

// An index drawn from [0, n) with about one in eight out of range (-1 or n), which the op must skip.
int32_t rnd_index(int64_t n) {
    const uint32_t r = g_rng() % 16;
    if (r == 0) {
        return -1;
    }
    if (r == 1) {
        return (int32_t) n;
    }
    return (int32_t) (g_rng() % (uint32_t) n);
}

template <typename T> void test_top_k_mask(sycl::queue & q, const top_k_mask_case & c) {
    constexpr bool f16 = std::is_same<T, uint16_t>::value;
    const T ninf = f16 ? (T) ggml_sycl_top_k_mask::TOP_K_MASK_NINF_F16 : (T) ggml_sycl_top_k_mask::TOP_K_MASK_NINF_F32;
    const int64_t n_pick = c.n_blk > 0 ? c.n_pick : c.score ? c.n_pick : c.n_kv;

    const view4 vm = make_view4(c.n_kv, c.m1, c.m2, c.m3, c.pad);
    const view4 vk = make_view4(c.n_top, c.ne1, c.ne2, c.ne3, c.pad, c.s0);
    const view4 vs = make_view4(n_pick, c.ne1, c.ne2, c.ne3, c.pad, c.s0);
    const view4 vb = make_view4(std::max<int64_t>(c.n_blk, 1), n_pick, 1, 1, c.pad, c.s0);
    const view4 ve = make_view4(std::max<int64_t>(c.n_extra, 1), c.ne1, c.ne2, c.ne3, c.pad, c.s0);
    const view4 vd = make_view4(c.n_kv, c.ne1, c.ne2, c.ne3, c.pad);

    ubuf<T>       mask(q, vm.span());
    ubuf<int32_t> top_k(q, vk.span());
    ubuf<float>   score(q, c.score ? vs.span() : 1);
    ubuf<int32_t> blocks(q, c.n_blk > 0 ? vb.span() : 1);
    ubuf<int32_t> extra(q, c.n_extra > 0 ? ve.span() : 1);
    ubuf<T>       dst(q, vd.span());

    for (size_t i = 0; i < mask.n; ++i) {
        const float v = g_rng() % 4 == 0 ? -INFINITY : rnd(-1.0f, 1.0f);
        if constexpr (f16) {
            mask.p[i] = ggml_fp32_to_fp16(v);
        } else {
            std::memcpy(&mask.p[i], &v, sizeof(v));
        }
    }
    for (size_t i = 0; i < top_k.n; ++i) {
        top_k.p[i] = rnd_index(n_pick);
    }
    for (size_t i = 0; i < score.n; ++i) {
        const uint32_t r = g_rng() % 8;
        score.p[i]       = r == 0 ? -INFINITY : r == 1 ? NAN : rnd(-1.0f, 1.0f);
    }
    for (size_t i = 0; i < blocks.n; ++i) {
        blocks.p[i] = rnd_index(c.n_kv);
    }
    for (size_t i = 0; i < extra.n; ++i) {
        extra.p[i] = rnd_index(c.n_kv);
    }
    // padding and every cell start as a pattern that is neither -inf nor a mask value
    const T sentinel = (T) 0x1234;
    for (size_t i = 0; i < dst.n; ++i) {
        dst.p[i] = sentinel;
    }

    const std::string name   = std::string("top_k_mask ") + (f16 ? "f16 " : "f32 ") + c.what;
    auto              oracle = [&](int wrong) {
        return top_k_mask_oracle<T>(c, ninf, mask, vm, top_k, vk, c.score ? &score : nullptr, vs,
                                    c.n_blk > 0 ? &blocks : nullptr, vb, c.n_extra > 0 ? &extra : nullptr, ve, wrong);
    };
    // every row gets an extra cell whose loss changes the row, so the extra-cell control below can discriminate
    if (c.n_extra > 0) {
        const int64_t rows   = c.ne1 * c.ne2 * c.ne3;
        const int64_t seeded = top_k_mask_seed_uncovered_extra(c, ninf, oracle(2), mask, vm, extra, ve);
        report_count(name + " has, in every row, an extra cell no pick keeps", seeded == rows, seeded, "rows");
    }

    ggml_sycl_top_k_mask::top_k_mask_args a = {};
    a.mask                                  = mask.p;
    a.top_k                                 = top_k.p;
    a.score                                 = c.score ? score.p : nullptr;
    a.blocks                                = c.n_blk > 0 ? blocks.p : nullptr;
    a.extra                                 = c.n_extra > 0 ? extra.p : nullptr;
    a.dst                                   = dst.p;
    a.type                                  = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    a.n_kv                                  = c.n_kv;
    a.ne1                                   = c.ne1;
    a.ne2                                   = c.ne2;
    a.ne3                                   = c.ne3;
    a.m1                                    = c.m1;
    a.m2                                    = c.m2;
    a.m3                                    = c.m3;
    a.n_top                                 = c.n_top;
    a.n_pick                                = n_pick;
    a.n_blk                                 = c.n_blk > 0 ? c.n_blk : 1;
    a.n_extra                               = c.n_extra;
    a.sm1                                   = vm.s[1];
    a.sm2                                   = vm.s[2];
    a.sm3                                   = vm.s[3];
    a.sd1                                   = vd.s[1];
    a.sd2                                   = vd.s[2];
    a.sd3                                   = vd.s[3];
    a.sk0                                   = vk.s[0];
    a.sk1                                   = vk.s[1];
    a.sk2                                   = vk.s[2];
    a.sk3                                   = vk.s[3];
    a.ss0                                   = vs.s[0];
    a.ss1                                   = vs.s[1];
    a.ss2                                   = vs.s[2];
    a.ss3                                   = vs.s[3];
    a.sb0                                   = vb.s[0];
    a.sb1                                   = vb.s[1];
    a.se0                                   = ve.s[0];
    a.se1                                   = ve.s[1];
    a.se2                                   = ve.s[2];
    a.se3                                   = ve.s[3];

    if (!ggml_sycl_top_k_mask::top_k_mask_launch(q, a)) {
        report_count(name + " launches", false, 0, "kernels");
        return;
    }
    q.wait();

    std::vector<T> got;
    for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
        for (int64_t i2 = 0; i2 < c.ne2; ++i2) {
            for (int64_t i1 = 0; i1 < c.ne1; ++i1) {
                for (int64_t i0 = 0; i0 < c.n_kv; ++i0) {
                    got.push_back(dst.p[vd.at(i0, i1, i2, i3)]);
                }
            }
        }
    }

    const std::vector<T> want = oracle(0);
    int64_t              kept = 0;
    for (T v : want) {
        kept += v != ninf;
    }
    const int64_t bad = count_mismatches(got, want);
    report_count(name + " is bit-exact", bad == 0, bad, "mismatched cells");
    // a case that keeps nothing would pass against an all -inf kernel
    report_count(name + " keeps some finite cells", kept > 0, kept, "kept cells");

    if (c.pad) {
        std::vector<char> logical(dst.n, 0);
        for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
            for (int64_t i2 = 0; i2 < c.ne2; ++i2) {
                for (int64_t i1 = 0; i1 < c.ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < c.n_kv; ++i0) {
                        logical[vd.at(i0, i1, i2, i3)] = 1;
                    }
                }
            }
        }
        int64_t touched = 0;
        for (size_t i = 0; i < dst.n; ++i) {
            touched += !logical[i] && dst.p[i] != sentinel;
        }
        report_count(name + " leaves the padding untouched", touched == 0, touched, "padding cells written");
    }

    // controls: the same output against an oracle wrong in one way the kernel could be
    if (c.score) {
        const int64_t n = count_mismatches(got, oracle(1));
        report_count("control: " + name + " with every pick live is rejected", n > 0, n, "mismatched cells");
    }
    if (c.n_extra > 0) {
        const int64_t n = count_mismatches(got, oracle(2));
        report_count("control: " + name + " without the extra cells is rejected", n > 0, n, "mismatched cells");
    }
    if (c.m1 * c.m2 * c.m3 > 1) {
        const int64_t n = count_mismatches(got, oracle(3));
        report_count("control: " + name + " with every row reading the first mask row is rejected", n > 0, n,
                     "mismatched cells");
    }
}

void test_top_k_mask_all(sycl::queue & q) {
    // clang-format off
    const top_k_mask_case cases[] = {
        // qwen4exp indexer: one 1-D mask for every row, kpool blocks with scores and the tail as extra cells
        { "qwen4exp decode",                       4096, 4, 1024, 512, 3, true,  1,     1, 1,  1, 1, 1 },
        { "qwen4exp prefill",                      4096, 4, 1024, 512, 3, true,  37,    1, 1,  1, 1, 1 },
        // DSA: the picks are cells, no score, no blocks, no extra, one KQ mask row per token and stream
        { "dsa cells, per-row mask",               1001, 0, 0,    64,  0, false, 7,     1, 3,  7, 1, 3 },
        { "dsa cells, mask shared by streams",     1001, 0, 0,    64,  0, false, 7,     1, 3,  7, 1, 1 },
        // blocks picked per head, the mask broadcast over the heads
        { "blocks per head",                       512,  16, 32,  4,   0, true,  6,     4, 1,  6, 1, 1 },
        { "cells with scores and extra cells",     512,  0, 32,   32,  5, true,  9,     1, 1,  9, 1, 1 },
        // more picks than work-items, so each work-item takes several
        { "picks past the work-group size",        1500, 2, 600,  300, 5, true,  3,     1, 2,  1, 1, 2 },
        // the rows and planes of every operand padded, then the index operands strided in dim 0 as well
        { "rows and planes padded",                777,  4, 70,   16,  3, true,  5,     2, 2,  5, 1, 2, true },
        { "index operands strided in dim 0",       777,  4, 70,   16,  3, true,  5,     2, 2,  5, 1, 2, true, 3 },
        { "dsa padded",                            300,  0, 0,    40,  0, false, 4,     1, 1,  1, 1, 1, true },
        // more rows than the launch has work-groups, so groups walk several rows
        { "rows past the group cap",               16,   0, 0,    4,   1, false, 70001, 1, 1,  1, 1, 1 },
    };
    // clang-format on
    for (const top_k_mask_case & c : cases) {
        test_top_k_mask<uint16_t>(q, c);
        test_top_k_mask<uint32_t>(q, c);
    }
    // the case above only means something when its rows really exceed the cap
    const int64_t groups = ggml_sycl_top_k_mask::top_k_mask_groups(70001);
    report_count("control: 70001 rows exceed the top-k mask group cap", groups < 70001, groups, "work-groups");
}

// ---- supports_op predicates ------------------------------------------------------------------------------------
//
// The predicates ggml_backend_sycl_device_supports_op asks are pure ggml, so they run here over REAL op nodes built
// with the ggml API (shapes the API itself would assert on are reached by editing the built node, the way a
// view or a graph rewrite could present them). Each decline case changes exactly one property of an accepted node,
// so a predicate that dropped that one check turns the case red; each family also has accepting cases, so a
// predicate that declined everything is not a pass.

struct node_ctx {
    ggml_context * c;

    node_ctx() {
        ggml_init_params ip = {};
        ip.mem_size         = 4 * 1024 * 1024;
        ip.no_alloc         = true;
        c                   = ggml_init(ip);
    }

    ~node_ctx() { ggml_free(c); }

    ggml_tensor * t(ggml_type ty, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        return ggml_new_tensor_4d(c, ty, n0, n1, n2, n3);
    }
};

// One single-property edit of a built op node: a tensor field of the op itself (operand DST) or of one of its
// sources, or one of the op's int params. Each factory is one line at the call site.
constexpr int DST = -1;

struct mut {
    const char * what;
    int          operand;  // DST, or the index into op->src
    char         field;    // 't'ype, 'e' (ne), 'n' (nb), 'p' (op_params slot `dim`)
    int          dim;
    int64_t      value;
    bool         relative;  // add `value` to the field instead of setting it

    static mut type(const char * w, int operand, ggml_type ty) { return { w, operand, 't', 0, ty, false }; }

    static mut ne(const char * w, int operand, int dim, int64_t v) { return { w, operand, 'e', dim, v, false }; }

    static mut ne_add(const char * w, int operand, int dim, int64_t v) { return { w, operand, 'e', dim, v, true }; }

    static mut nb(const char * w, int operand, int dim, int64_t v) { return { w, operand, 'n', dim, v, false }; }

    static mut nb_add(const char * w, int operand, int dim, int64_t v) { return { w, operand, 'n', dim, v, true }; }

    static mut param(const char * w, int slot, int32_t v) { return { w, DST, 'p', slot, v, false }; }

    void apply(ggml_tensor * op) const {
        ggml_tensor * tn = operand == DST ? op : op->src[operand];
        switch (field) {
            case 't':
                tn->type = (ggml_type) value;
                break;
            case 'e':
                tn->ne[dim] = relative ? tn->ne[dim] + value : value;
                break;
            case 'n':
                tn->nb[dim] = relative ? tn->nb[dim] + (size_t) value : (size_t) value;
                break;
            case 'p':
                {
                    const int32_t v = (int32_t) value;
                    std::memcpy((int32_t *) tn->op_params + dim, &v, sizeof(v));
                }
                break;
        }
    }
};

void expect_pred(const std::string & name, bool got, bool want) {
    report(std::string("predicate: ") + name + (want ? " is admitted" : " is declined"), got == want, 0.0);
}

// Builds a fresh node per case (so edits never leak), applies the edit, and expects `want` of the predicate.
template <typename Build, typename Pred>
void expect_edits(const char * family, Build build, Pred pred, const std::vector<mut> & edits, bool want) {
    for (const mut & m : edits) {
        node_ctx      n;
        ggml_tensor * op = build(n);
        m.apply(op);
        expect_pred(std::string(family) + " " + m.what, pred(op), want);
    }
}

// The same, for a case that needs several edits at once to be coherent (every operand of a zero-stream node at hc 0).
template <typename Build, typename Pred>
void expect_edits_together(const char * what, Build build, Pred pred, const std::vector<mut> & edits, bool want) {
    node_ctx      n;
    ggml_tensor * op = build(n);
    for (const mut & m : edits) {
        m.apply(op);
    }
    expect_pred(what, pred(op), want);
}

constexpr int64_t PRED_N_EMBD = 64;
constexpr int64_t PRED_N_TOK  = 3;
constexpr int     PRED_N_ITER = 20;

void test_predicates_pre() {
    auto build = [](bool gated) {
        return [gated](node_ctx & n) {
            ggml_tensor * x = n.t(GGML_TYPE_F32, PRED_N_EMBD, 4, PRED_N_TOK);
            return gated ? ggml_dsv4_hc_pre_gated(n.c, x, n.t(GGML_TYPE_F32, PRED_N_EMBD, 4, PRED_N_TOK), 1.0f) :
                           ggml_dsv4_hc_pre(n.c, x, n.t(GGML_TYPE_F32, 4, PRED_N_TOK));
        };
    };
    const std::vector<mut> common = {
        mut::type("x F16", 0, GGML_TYPE_F16),
        mut::type("w F16", 1, GGML_TYPE_F16),
        mut::type("dst F16", DST, GGML_TYPE_F16),
        mut::nb_add("x byte stride off a float", 0, 1, 2),
        mut::nb_add("w byte stride off a float", 1, 1, 2),
        mut::nb_add("dst byte stride off a float", DST, 1, 2),
        mut::ne("x has a 4th dim", 0, 3, 2),
        mut::ne("w has a 4th dim", 1, 3, 2),
        mut::ne_add("dst n_embd wrong", DST, 0, 1),
        mut::ne_add("dst n_tokens wrong", DST, 1, 1),
        mut::ne("dst has a plane", DST, 2, 2),
        mut::ne("dst has a 4th dim", DST, 3, 2),
    };
    const std::vector<mut> plain = {
        mut::ne_add("plain w hc wrong", 1, 0, 1),
        mut::ne_add("plain w n_tokens wrong", 1, 1, 1),
        mut::ne("plain w has a plane", 1, 2, 2),
    };
    const std::vector<mut> gated = {
        mut::ne_add("gate n_embd wrong", 1, 0, 1),
        mut::ne_add("gate hc wrong", 1, 1, 1),
        mut::ne_add("gate n_tokens wrong", 1, 2, 1),
    };
    for (bool g : { false, true }) {
        node_ctx n;
        expect_pred(std::string("hc_pre ") + (g ? "gated" : "plain"), ggml_sycl_dsv4_hc_pre_supported(build(g)(n)),
                    true);
        expect_edits(g ? "hc_pre gated" : "hc_pre plain", build(g), ggml_sycl_dsv4_hc_pre_supported, common, false);
    }
    // hc = 0 with every coherent operand at hc = 0, so no equality clause declines it first and only `hc <= 0` does
    expect_edits_together("hc_pre plain with hc = 0", build(false), ggml_sycl_dsv4_hc_pre_supported,
                          { mut::ne("x hc", 0, 1, 0), mut::ne("w hc", 1, 0, 0) }, false);
    expect_edits_together("hc_pre gated with hc = 0", build(true), ggml_sycl_dsv4_hc_pre_supported,
                          { mut::ne("x hc", 0, 1, 0), mut::ne("gate hc", 1, 1, 0) }, false);
    expect_edits("hc_pre", build(false), ggml_sycl_dsv4_hc_pre_supported, plain, false);
    expect_edits("hc_pre", build(true), ggml_sycl_dsv4_hc_pre_supported, gated, false);

    expect_pred("hc_pre null op", ggml_sycl_dsv4_hc_pre_supported(nullptr), false);
    node_ctx      n;
    ggml_tensor * op = build(false)(n);
    op->op           = GGML_OP_DSV4_HC_COMB;
    expect_pred("hc_pre fed a comb node", ggml_sycl_dsv4_hc_pre_supported(op), false);
}

void test_predicates_comb() {
    auto build = [](node_ctx & n) {
        return ggml_dsv4_hc_comb(n.c, n.t(GGML_TYPE_F32, HC_COMB_MIX_DIM, PRED_N_TOK),
                                 n.t(GGML_TYPE_F32, HC_COMB_SCALE_COMB_IDX + 1), n.t(GGML_TYPE_F32, HC_COMB_MIX_DIM),
                                 1e-6f, PRED_N_ITER);
    };
    const std::vector<mut> declined = {
        mut::type("mixes F16", 0, GGML_TYPE_F16),
        mut::type("scale F16", 1, GGML_TYPE_F16),
        mut::type("base F16", 2, GGML_TYPE_F16),
        mut::type("dst F16", DST, GGML_TYPE_F16),
        mut::nb_add("mixes stride off a float", 0, 1, 2),
        mut::ne("hc != 4 (mixes dim 20)", 0, 0, 20),
        mut::ne("hc != 4 (base dim 20)", 2, 0, 20),
        mut::ne("hc != 4 (dst dim 0 is 3)", DST, 0, 3),
        mut::ne("hc != 4 (dst dim 1 is 3)", DST, 1, 3),
        mut::ne("scale too short for the comb scale", 1, 0, HC_COMB_SCALE_COMB_IDX),
        mut::ne("mixes has a plane", 0, 2, 2),
        mut::ne("mixes has a 4th dim", 0, 3, 2),
        mut::ne_add("dst n_tokens wrong", DST, 2, 1),
        mut::ne("dst has a 4th dim", DST, 3, 2),
        mut::param("n_iter zero", HC_OP_PARAM_I32_SLOT, 0),
        mut::param("n_iter negative", HC_OP_PARAM_I32_SLOT, -1),
    };
    // a longer scale vector is fine: only element HC_COMB_SCALE_COMB_IDX is read
    const std::vector<mut> admitted = { mut::ne_add("with a longer scale vector", 1, 0, 5) };
    node_ctx               n;
    expect_pred("hc_comb", ggml_sycl_dsv4_hc_comb_supported(build(n)), true);
    expect_edits("hc_comb", build, ggml_sycl_dsv4_hc_comb_supported, admitted, true);
    expect_edits("hc_comb", build, ggml_sycl_dsv4_hc_comb_supported, declined, false);
    expect_pred("hc_comb null op", ggml_sycl_dsv4_hc_comb_supported(nullptr), false);
}

void test_predicates_post() {
    auto build = [](bool with_comb) {
        return [with_comb](node_ctx & n) {
            return ggml_dsv4_hc_post(n.c, n.t(GGML_TYPE_F32, PRED_N_EMBD, PRED_N_TOK),
                                     n.t(GGML_TYPE_F32, PRED_N_EMBD, 4, PRED_N_TOK), n.t(GGML_TYPE_F32, 4, PRED_N_TOK),
                                     with_comb ? n.t(GGML_TYPE_F32, 4, 4, PRED_N_TOK) : nullptr);
        };
    };
    // clang-format off
    const std::vector<mut> common = {
        mut::type("x F16", 0, GGML_TYPE_F16),
        mut::type("residual F16", 1, GGML_TYPE_F16),
        mut::type("post F16", 2, GGML_TYPE_F16),
        mut::type("dst F16", DST, GGML_TYPE_F16),
        mut::nb_add("x stride off a float", 0, 1, 2),
        mut::ne("x has a plane", 0, 2, 2),
        mut::ne("x has a 4th dim", 0, 3, 2),
        mut::ne_add("residual n_embd wrong", 1, 0, 1),
        mut::ne_add("residual n_tokens wrong", 1, 2, 1),
        mut::ne("residual has a 4th dim", 1, 3, 2),
        mut::ne_add("post hc wrong", 2, 0, 1),
        mut::ne_add("post n_tokens wrong", 2, 1, 1),
        mut::ne("post has a plane", 2, 2, 2),
        mut::ne("post has a 4th dim", 2, 3, 2),
        mut::ne_add("dst n_embd wrong", DST, 0, 1),
        mut::ne_add("dst hc wrong", DST, 1, 1),
        mut::ne_add("dst n_tokens wrong", DST, 2, 1),
        mut::ne("dst has a 4th dim", DST, 3, 2),
    };
    const std::vector<mut> comb_only = {
        mut::type("comb F16", 3, GGML_TYPE_F16),
        mut::nb_add("comb stride off a float", 3, 1, 2),
        mut::ne("comb dim 0 wrong", 3, 0, 3),
        mut::ne("comb dim 1 wrong", 3, 1, 3),
        mut::ne_add("comb n_tokens wrong", 3, 2, 1),
        mut::ne("comb has a 4th dim", 3, 3, 2),
    };
    // hc = 0 with every coherent operand at hc = 0, so no equality clause declines it first and only `hc <= 0` does
    const std::vector<mut> hc_zero = {
        mut::ne("residual hc", 1, 1, 0),
        mut::ne("post hc", 2, 0, 0),
        mut::ne("dst hc", DST, 1, 0),
    };
    const std::vector<mut> hc_zero_comb = {
        mut::ne("residual hc", 1, 1, 0),
        mut::ne("post hc", 2, 0, 0),
        mut::ne("dst hc", DST, 1, 0),
        mut::ne("comb dim 0", 3, 0, 0),
        mut::ne("comb dim 1", 3, 1, 0),
    };
    // clang-format on
    for (bool with_comb : { false, true }) {
        node_ctx n;
        expect_pred(std::string("hc_post ") + (with_comb ? "with comb" : "with a null comb (identity)"),
                    ggml_sycl_dsv4_hc_post_supported(build(with_comb)(n)), true);
        expect_edits(with_comb ? "hc_post with comb:" : "hc_post null comb:", build(with_comb),
                     ggml_sycl_dsv4_hc_post_supported, common, false);
    }
    expect_edits_together("hc_post null comb with hc = 0", build(false), ggml_sycl_dsv4_hc_post_supported, hc_zero,
                          false);
    expect_edits_together("hc_post with comb with hc = 0", build(true), ggml_sycl_dsv4_hc_post_supported, hc_zero_comb,
                          false);
    // a present-but-bad comb is declined where a null one is admitted
    expect_edits("hc_post with comb:", build(true), ggml_sycl_dsv4_hc_post_supported, comb_only, false);
    expect_pred("hc_post null op", ggml_sycl_dsv4_hc_post_supported(nullptr), false);
}

constexpr int64_t PRED_LANES = 32;  // the sub-group size the backend launches the indexer with

void test_predicates_indexer() {
    auto build_k = [](ggml_type kt, int64_t n_embd) {
        return [kt, n_embd](node_ctx & n) {
            return ggml_lightning_indexer(n.c, n.t(GGML_TYPE_F32, n_embd, 4, 8, 2), n.t(kt, n_embd, 1, 16, 2),
                                          n.t(GGML_TYPE_F32, 4, 8, 1, 2), n.t(GGML_TYPE_F16, 16, 8, 1, 1));
        };
    };
    // operands: 0 q, 1 k, 2 w, 3 mask. K is F16 in every edit below, so edits on k are about k alone.
    const std::vector<mut> declined = {
        mut::type("q F16", 0, GGML_TYPE_F16),
        mut::type("w F16", 2, GGML_TYPE_F16),
        mut::type("mask F32", 3, GGML_TYPE_F32),
        mut::type("mask BF16", 3, GGML_TYPE_BF16),
        mut::type("dst F16", DST, GGML_TYPE_F16),
        mut::nb("q nb[0] not one element", 0, 0, 8),
        mut::nb("k nb[0] not one element", 1, 0, 4),
        mut::nb("w nb[0] not one element", 2, 0, 8),
        mut::nb("mask nb[0] not one element", 3, 0, 4),
        mut::nb("dst nb[0] not one element", DST, 0, 8),
        mut::ne_add("q n_embd != k n_embd", 1, 0, 2),
        mut::ne("k has a dim-1 extent", 1, 1, 2),
        mut::ne("k streams != q streams", 1, 3, 1),
        mut::ne_add("w n_head wrong", 2, 0, 1),
        mut::ne_add("w n_batch wrong", 2, 1, 1),
        mut::ne("w has a dim-2 extent", 2, 2, 2),
        mut::ne("w streams != q streams", 2, 3, 1),
        mut::ne("mask has a dim-2 extent", 3, 2, 2),
        mut::ne("dst has a dim-2 extent", DST, 2, 2),
        mut::ne_add("mask n_kv wrong", 3, 0, 1),
        mut::ne_add("mask n_batch wrong", 3, 1, 1),
        mut::ne("mask streams do not divide", 3, 3, 3),
        mut::ne("mask streams zero", 3, 3, 0),
        mut::ne_add("dst n_kv wrong", DST, 0, 1),
        mut::ne_add("dst n_batch wrong", DST, 1, 1),
        mut::ne_add("dst stream count wrong", DST, 3, 1),
        mut::nb_add("q nb[1] off a float", 0, 1, 2),
        mut::nb_add("q nb[2] off a float", 0, 2, 2),
        mut::nb_add("q nb[3] off a float", 0, 3, 2),
        mut::nb_add("w nb[1] off a float", 2, 1, 2),
        mut::nb_add("w nb[3] off a float", 2, 3, 2),
        mut::nb_add("mask nb[1] odd", 3, 1, 1),
        mut::nb_add("mask nb[3] odd", 3, 3, 1),
        mut::nb_add("k nb[2] odd", 1, 2, 1),
        mut::nb_add("k nb[3] odd", 1, 3, 1),
        mut::nb_add("dst nb[1] off a float", DST, 1, 2),
        mut::nb_add("dst nb[3] off a float", DST, 3, 2),
    };
    // slack the kernel's casts tolerate: a half-aligned mask stride and a half-aligned F16 K stride
    const std::vector<mut> tolerated = {
        mut::nb_add("mask nb[1] 2-byte slack", 3, 1, 2),  mut::nb_add("mask nb[3] 2-byte slack", 3, 3, 2),
        mut::nb_add("F16 k nb[2] 2-byte slack", 1, 2, 2), mut::nb_add("F16 k nb[3] 2-byte slack", 1, 3, 2),
        mut::nb_add("q nb[1] 4-byte slack", 0, 1, 4),
    };
    auto pred = [](const ggml_tensor * op) {
        return op_supported(op, PRED_LANES);
    };

    // every K type in the table is admitted at the production head size
    for (ggml_type kt : INDEXER_K_TYPES) {
        node_ctx n;
        expect_pred(std::string("indexer K=") + ggml_type_name(kt) + " n_embd=128", pred(build_k(kt, 128)(n)), true);
    }
    for (int64_t n_embd : { 64, 128, 256, 512 }) {  // 2, 4, 8, 16 elements per lane at 32 lanes
        node_ctx n;
        expect_pred("indexer n_embd=" + std::to_string(n_embd) + " at 32 lanes",
                    op_supported(build_k(GGML_TYPE_F16, n_embd)(n), 32), true);
    }
    {
        node_ctx n;
        expect_pred("indexer n_embd=128 at 16 lanes", op_supported(build_k(GGML_TYPE_F16, 128)(n), 16), true);
    }
    expect_edits("indexer", build_k(GGML_TYPE_F16, 128), pred, tolerated, true);

    // every K type outside the table is declined, enumerated from ggml's own type list rather than a list here
    int declined_types = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const int64_t blck = ggml_blck_size((ggml_type) t);
        if (k_type_supported((ggml_type) t) || blck <= 0 || ggml_type_size((ggml_type) t) == 0 || 256 % blck != 0) {
            continue;
        }
        node_ctx n;
        expect_pred(std::string("indexer K=") + ggml_type_name((ggml_type) t), pred(build_k((ggml_type) t, 256)(n)),
                    false);
        ++declined_types;
    }
    report("predicate: the enumeration of unsupported K types is not empty", declined_types > 0,
           (double) declined_types);

    // K types whose block alignment is 4 (F32, Q4_1, Q5_1) refuse the 2-byte slack that Q8_0 tolerates
    for (ggml_type kt : { GGML_TYPE_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
        node_ctx      n;
        ggml_tensor * op = build_k(kt, 128)(n);
        op->src[1]->nb[2] += 2;
        expect_pred(std::string("indexer K=") + ggml_type_name(kt) + " k nb[2] 2-byte slack", pred(op),
                    kt == GGML_TYPE_Q8_0);
    }

    expect_edits("indexer", build_k(GGML_TYPE_F16, 128), pred, declined, false);

    // head-size / lane arithmetic: n_embd % lanes, and an elements-per-lane count the kernel is not instantiated for
    for (int64_t n_embd : { 48, 96 }) {  // F32 K so the head size is not a block-size question
        node_ctx n;
        expect_pred("indexer n_embd=" + std::to_string(n_embd) + " (not a multiple of 32 lanes)",
                    op_supported(build_k(GGML_TYPE_F32, n_embd)(n), 32), false);
    }

    struct arith {
        const char * what;
        int64_t      n_embd;
        int          lanes;
    };

    for (const arith & a : {
             arith{ "n_embd=1024 at 32 lanes (32 elements per lane)", 1024, 32 },
             arith{ "n_embd=512 at 16 lanes (32 elements per lane)",  512,  16 },
             arith{ "n_embd=32 at 32 lanes (1 element per lane)",     32,   32 },
             arith{ "lanes=0",                                        128,  0  }
    }) {
        node_ctx n;
        expect_pred(std::string("indexer ") + a.what, op_supported(build_k(GGML_TYPE_F16, a.n_embd)(n), a.lanes),
                    false);
    }
    expect_pred("indexer null op", pred(nullptr), false);
    node_ctx      n1, n2;
    ggml_tensor * no_mask = build_k(GGML_TYPE_F16, 128)(n1);
    no_mask->src[3]       = nullptr;
    expect_pred("indexer null mask", pred(no_mask), false);
    ggml_tensor * other_op = build_k(GGML_TYPE_F16, 128)(n2);
    other_op->op           = GGML_OP_DSV4_HC_PRE;
    expect_pred("indexer fed another op", pred(other_op), false);
}

void test_predicates_top_k_mask() {
    using ggml_sycl_top_k_mask::op_supported;
    // the three forms the models build: qwen4exp (1-D mask, blocks, score, extra), DSA (cells only, a per-token KQ mask
    // over streams), and per-head picks over a mask broadcast across the heads
    auto build_qwen = [](ggml_type mt) {
        return [mt](node_ctx & n) {
            return ggml_top_k_mask(n.c, n.t(mt, 256), n.t(GGML_TYPE_I32, 16, 3), n.t(GGML_TYPE_F32, 64, 3),
                                   n.t(GGML_TYPE_I32, 4, 64), n.t(GGML_TYPE_I32, 3, 3));
        };
    };
    auto build_dsa = [](ggml_type mt) {
        return [mt](node_ctx & n) {
            return ggml_top_k_mask(n.c, n.t(mt, 256, 3, 1, 2), n.t(GGML_TYPE_I32, 16, 3, 1, 2), nullptr, nullptr,
                                   nullptr);
        };
    };
    auto build_heads = [](ggml_type mt) {
        return [mt](node_ctx & n) {
            return ggml_top_k_mask(n.c, n.t(mt, 256, 3), n.t(GGML_TYPE_I32, 4, 3, 4), n.t(GGML_TYPE_F32, 32, 3, 4),
                                   n.t(GGML_TYPE_I32, 8, 32), nullptr);
        };
    };
    for (ggml_type mt : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        const std::string tn = mt == GGML_TYPE_F16 ? "f16" : "f32";
        node_ctx          n1, n2, n3;
        expect_pred("top_k_mask " + tn + " qwen4exp form", op_supported(build_qwen(mt)(n1)), true);
        expect_pred("top_k_mask " + tn + " dsa form", op_supported(build_dsa(mt)(n2)), true);
        expect_pred("top_k_mask " + tn + " per-head form", op_supported(build_heads(mt)(n3)), true);
    }

    // operands: 0 mask, 1 top_k, 2 score, 3 blocks, 4 extra; every edit is on the f16 qwen4exp form, which has all five
    // clang-format off
    const std::vector<mut> declined = {
        mut::type("mask F32 under an f16 dst", 0, GGML_TYPE_F32),
        mut::type("dst F32 over an f16 mask", DST, GGML_TYPE_F32),
        mut::type("top_k I16", 1, GGML_TYPE_I16),
        mut::type("score F16", 2, GGML_TYPE_F16),
        mut::type("blocks I16", 3, GGML_TYPE_I16),
        mut::type("extra I16", 4, GGML_TYPE_I16),
        mut::nb("mask nb[0] not one element", 0, 0, 4),
        mut::nb("dst nb[0] not one element", DST, 0, 4),
        mut::nb_add("mask row stride off an element", 0, 1, 1),
        mut::nb_add("dst row stride off an element", DST, 1, 1),
        mut::nb_add("dst plane stride off an element", DST, 3, 1),
        mut::nb_add("top_k row stride off an element", 1, 1, 2),
        mut::nb("top_k pick stride off an element", 1, 0, 2),
        mut::nb_add("score row stride off an element", 2, 1, 2),
        mut::nb_add("blocks pick stride off an element", 3, 1, 2),
        mut::nb_add("extra row stride off an element", 4, 1, 2),
        mut::ne_add("dst n_kv wrong", DST, 0, 1),
        mut::ne_add("dst rows differ from top_k", DST, 1, 1),
        mut::ne("dst has a plane top_k lacks", DST, 2, 2),
        mut::ne("mask with no rows to broadcast", 0, 1, 0),
        mut::ne("mask with no streams to broadcast", 0, 3, 0),
        mut::ne_add("score rows differ from top_k", 2, 1, 1),
        mut::ne_add("extra rows differ from top_k", 4, 1, 1),
        mut::ne("blocks has a plane", 3, 2, 2),
        mut::ne("blocks has a 4th dim", 3, 3, 2),
        mut::ne_add("score picks differ from blocks", 2, 0, 1),
    };
    // a strided mask, blocks, extra or top_k in whole elements is admitted: the kernel walks element strides
    const std::vector<mut> admitted = {
        mut::nb_add("mask rows padded by whole elements", 0, 1, 4),
        mut::nb("top_k picks strided by two elements", 1, 0, 8),
        mut::nb_add("blocks picks padded by whole elements", 3, 1, 8),
        mut::nb_add("extra rows padded by whole elements", 4, 1, 8),
    };
    // clang-format on
    expect_edits("top_k_mask f16 qwen4exp form:", build_qwen(GGML_TYPE_F16), op_supported, declined, false);
    expect_edits("top_k_mask f16 qwen4exp form:", build_qwen(GGML_TYPE_F16), op_supported, admitted, true);
    // a mask and dst of the same type outside the two the kernel copies
    expect_edits_together("top_k_mask with a BF16 mask and dst", build_qwen(GGML_TYPE_F16), op_supported,
                          { mut::type("mask", 0, GGML_TYPE_BF16), mut::type("dst", DST, GGML_TYPE_BF16) }, false);

    // each optional operand may be absent on its own; without blocks the score may be wider than the cells
    for (int i : { 2, 3, 4 }) {
        node_ctx      n;
        ggml_tensor * op = build_qwen(GGML_TYPE_F16)(n);
        op->src[i]       = nullptr;
        expect_pred("top_k_mask qwen4exp form without src " + std::to_string(i), op_supported(op), true);
    }
    // the two required operands may not
    for (int i : { 0, 1 }) {
        node_ctx      n;
        ggml_tensor * op = build_qwen(GGML_TYPE_F16)(n);
        op->src[i]       = nullptr;
        expect_pred("top_k_mask qwen4exp form without src " + std::to_string(i), op_supported(op), false);
    }
    expect_pred("top_k_mask null op", op_supported(nullptr), false);
    node_ctx      n;
    ggml_tensor * other = build_qwen(GGML_TYPE_F16)(n);
    other->op           = GGML_OP_TOP_K;
    expect_pred("top_k_mask fed a top_k node", op_supported(other), false);
}

void test_predicates() {
    const int before = g_cases;
    test_predicates_pre();
    test_predicates_comb();
    test_predicates_post();
    test_predicates_indexer();
    const int hc_indexer        = g_cases - before;
    const int before_top_k_mask = g_cases;
    test_predicates_top_k_mask();
    const int top_k_mask = g_cases - before_top_k_mask;
    expect_floor("the HC and indexer predicates", hc_indexer, MIN_PREDICATE_CHECKS);
    expect_floor("the top-k mask predicate", top_k_mask, MIN_TOP_K_MASK_PREDICATE_CHECKS);
}

bool sub_group_supported(const sycl::device & dev, size_t n) {
    for (size_t s : dev.get_info<sycl::info::device::sub_group_sizes>()) {
        if (s == n) {
            return true;
        }
    }
    return false;
}

std::vector<sycl::device> cpu_devices() {
    std::vector<sycl::device> devs;
    try {
        devs = sycl::device::get_devices(sycl::info::device_type::cpu);
    } catch (const sycl::exception & e) {
        fprintf(stderr, "SYCL exception while enumerating CPU devices: %s\n", e.what());
    }
    return devs;
}

}  // namespace

int main() {
    // pure ggml, no device: these run (and can fail the run, floors included) even where the kernels below are
    // skipped
    test_predicates();
    const int predicate_checks = g_cases;

    const std::vector<sycl::device> devs = cpu_devices();
    if (devs.empty()) {
        fprintf(stderr,
                "SKIP: no SYCL CPU device visible; this run proves NOTHING about the DSv4 HC / indexer / top-k mask "
                "kernels.\n"
                "      Source oneAPI and run with ONEAPI_DEVICE_SELECTOR=opencl:cpu.\n");
        return g_failed == 0 ? SYCL_TEST_SKIP : 1;
    }
    const sycl::device dev = devs[0];
    printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    sycl::queue q(dev, sycl::property::queue::in_order{});

    const int before_kernels = g_cases;

    // --- PRE: Qwen3.8-Flash-Next emits gated hc=4 over n_embd=2560, one token (decode) and prefill batches
    test_pre(q, 2560, 4, 1, true, false);
    test_pre(q, 2560, 4, 37, true, false);
    test_pre(q, 2560, 4, 37, true, true);
    for (int64_t hc : { 1, 2, 3, 4, 5, 8, 65 }) {
        test_pre(q, 128, hc, 17, false, false);
        test_pre(q, 128, hc, 17, true, false);
    }
    test_pre(q, 1, 4, 1, false, false);
    test_pre(q, 31, 4, 17, false, false);
    test_pre(q, 31, 4, 17, false, true);
    test_pre(q, 4096, 4, 21, false, false);
    test_pre(q, 255, 4, 3, true, true);

    // --- COMB: hc is fixed at 4; production n_iter is 20; batches that straddle the 256-wide work-group
    for (int64_t n : { 1, 17, 255, 256, 257, 1024 }) {
        test_comb(q, n, 20, 1e-6f);
    }
    test_comb(q, 1, 1, 1e-6f);
    test_comb(q, 17, 4, 1e-6f);
    test_comb(q, 17, 2, 1e-6f);
    test_comb(q, 257, 8, 1e-3f);
    test_comb(q, 17, 20, 1e-6f, true);
    test_comb(q, 257, 4, 1e-6f, true);

    // --- POST: Qwen emits the identity (null comb) form; DeepSeek-V4 passes a real comb
    test_post(q, 2560, 4, 1, true, false);
    test_post(q, 2560, 4, 37, true, false);
    test_post(q, 2560, 4, 37, true, true);
    test_post(q, 2560, 4, 37, false, false);
    test_post(q, 31, 4, 17, false, true);
    test_post(q, 1, 4, 1, false, false);
    test_post(q, 1, 4, 1, true, false);
    test_post(q, 128, 3, 257, false, false);
    test_post(q, 128, 5, 19, true, true);
    test_post(q, 4096, 4, 21, false, false);

    // --- LIGHTNING_INDEXER: head size 128 (every model that carries an indexer) at the sub-group sizes the
    // device offers, K in every type the predicate admits, one and several streams, shared and per-stream masks
    int  lanes_run = 0;
    auto run_lanes = [&](auto lanes_tag) {
        constexpr int LANES = decltype(lanes_tag)::value;
        if (!sub_group_supported(dev, LANES)) {
            printf("note: device has no sub-group size %d, indexer lanes=%d not run\n", LANES, LANES);
            return;
        }
        ++lanes_run;
        for (ggml_type t : INDEXER_K_TYPES) {
            test_lightning_indexer<LANES>(q, { 128, 4, 65, 32, 1, 1, t });
            test_lightning_indexer<LANES>(q, { 128, 32, 7, 16, 4, 4, t });
            test_lightning_indexer<LANES>(q, { 128, 4, 63, 9, 4, 1, t });
        }
        // strided operands, shared and per-stream masks, quantized and plain K
        test_lightning_indexer<LANES>(q, { 128, 4, 33, 8, 1, 1, GGML_TYPE_F16, true });
        test_lightning_indexer<LANES>(q, { 128, 4, 33, 8, 3, 3, GGML_TYPE_Q8_0, true });
        test_lightning_indexer<LANES>(q, { 128, 4, 33, 8, 3, 1, GGML_TYPE_Q4_1, true });
        test_lightning_indexer<LANES>(q, { 256, 2, 17, 5, 2, 2, GGML_TYPE_F32, true });
        // a tall grid (the width cap forces several rows of work-groups), packed and strided
        test_lightning_indexer<LANES>(q, { 128, 4, 65, 32, 2, 1, GGML_TYPE_Q8_0, false, 3 });
        test_lightning_indexer<LANES>(q, { 128, 4, 65, 32, 2, 2, GGML_TYPE_F16, true, 1 });
        test_lightning_indexer<LANES>(q, { 128, 4, 1, 1, 1, 1, GGML_TYPE_F16, false, 1 });
        test_lightning_indexer<LANES>(q, { 128, 4, 1, 1, 1, 1, GGML_TYPE_F16 });
        test_lightning_indexer<LANES>(q, { 256, 4, 33, 8, 2, 2, GGML_TYPE_F16 });
        test_lightning_indexer<LANES>(q, { 256, 4, 33, 8, 2, 1, GGML_TYPE_Q8_0 });
        test_lightning_indexer<LANES>(q, { 64, 4, 33, 8, 2, 2, GGML_TYPE_F32 });
        // n_embd 512 is 16 elements per lane at 32 lanes, an instantiated count; at 16 lanes it would be 32,
        // which is not (the launcher refuses it, checked in test_lightning_indexer_dispatch), so only 32 lanes run it
        if (LANES == 32) {
            test_lightning_indexer<LANES>(q, { 512, 2, 17, 4, 1, 1, GGML_TYPE_F16 });
        }
        test_lightning_indexer_dispatch<LANES>(q);
    };
    test_lightning_indexer_dims();
    run_lanes(std::integral_constant<int, 32>{});
    run_lanes(std::integral_constant<int, 16>{});
    ++g_cases;
    if (lanes_run == 0) {
        ++g_failed;
        printf("FAIL: the device offers neither sub-group size 16 nor 32, the indexer ran nowhere\n");
    } else {
        printf("PASS: the indexer ran at %d sub-group size(s)\n", lanes_run);
    }

    const int hc_indexer_kernels = g_cases - before_kernels;

    // --- TOP_K_MASK: the qwen4exp, DSA and per-head forms, f16 and f32 cells, strided operands, more rows than groups
    const int before_top_k_mask = g_cases;
    test_top_k_mask_all(q);
    const int top_k_mask_kernels = g_cases - before_top_k_mask;

    expect_floor("the HC and indexer kernels", hc_indexer_kernels, MIN_KERNEL_CHECKS);
    expect_floor("the top-k mask kernel", top_k_mask_kernels, MIN_TOP_K_MASK_KERNEL_CHECKS);

    printf("\n%d checks, %d failed\n", g_cases, g_failed);
    printf("%d predicate checks, %d kernel checks\n", predicate_checks, g_cases - predicate_checks);
    return g_failed == 0 ? 0 : 1;
}

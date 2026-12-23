// mask-probe: model-free device probe of the causal K-range arm for the oneDNN SDPA graph that
// ggml/src/ggml-sycl/fattn-onednn.cpp builds (Qwen4-like PP shape: 32 Q heads, 2 KV heads,
// D = 128, F16 Q/K/V/mask, one ubatch of 512 rows).
//
// Arms per shape, all against the same data:
//   full      one call, 512 rows, every K column                   (the reference)
//   split-T   512/T calls of T rows, every K column                (isolates the cost of splitting)
//   bound-T   512/T calls of T rows, K columns [lo, hi) per tile   (the candidate; lo/hi 64-aligned,
//                                                                  from positions only, as check-mask)
// Every arm is compared bit for bit with `full` (count of differing f32 outputs). An arm whose
// output differs is time-only information and is declined by the report. Output guards are checked.
// Timing: warm graphs, one wait per arm-run, rotated arm order over 15 rounds (each arm meets each
// position three times). Runs on a GPU: the lead runs it, nothing here selects a device.
#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace dnnl::graph;
using lt     = logical_tensor;
using dt     = lt::data_type;
using dims_t = lt::dims;
using dim_t  = lt::dim;

namespace {

constexpr int D = 128, HQ = 32, HKV = 2, NREP = HQ / HKV, NQ = 512, N_SWA = 2048, PAD = 256;
constexpr int LAYERS = 13;  // calls per timed arm-run, a stand-in for layers without the model
constexpr int ROUNDS = 15;

std::map<size_t, std::vector<void *>> g_free;  // in-order queue: reuse needs no event wait
std::map<void *, size_t>              g_size;

void * dnn_malloc(size_t size, size_t, const void * dev, const void * ctx) {
    auto & fl = g_free[size];
    if (!fl.empty()) {
        void * p = fl.back();
        fl.pop_back();
        return p;
    }
    void * p = sycl::malloc_device(size, *static_cast<const sycl::device *>(dev), *static_cast<const sycl::context *>(ctx));
    g_size[p] = size;
    return p;
}
void dnn_free(void * p, const void *, const void *, void *) {
    if (p) {
        g_free[g_size[p]].push_back(p);
    }
}

struct plan {
    compiled_partition       cp;
    std::vector<lt>          in, out;
};

int pad_up(int x, int p) { return (x + p - 1) / p * p; }

// Same graph as build_and_compile_sdpa (GQA, mask, f16): Q,K,scale,mask,V -> out.
plan build(int ncols, int ne11, int kcap, int mrow, const dnnl::engine & eng) {
    const dim_t q_s1 = D, q_s2 = (dim_t) NQ * D;  // Q [D, NQ, HQ] f16, tile rows are offset by pointer
    const dim_t k_s1 = D, k_s2 = (dim_t) kcap * D;
    dims_t q_d = { 1, HKV, NREP, ncols, D }, k_d = { 1, HKV, 1, ne11, D }, s_d = { 1, HKV, NREP, ncols, ne11 };
    dims_t q_st = { (dim_t) HQ * q_s2, NREP * q_s2, q_s2, q_s1, 1 };
    dims_t k_st = { (dim_t) HKV * k_s2, k_s2, k_s2, k_s1, 1 };
    dims_t s_st = { (dim_t) HQ * ncols * ne11, (dim_t) NREP * ncols * ne11, (dim_t) ncols * ne11, ne11, 1 };
    dims_t o_st = { (dim_t) HQ * ncols * D, (dim_t) NREP * D, D, (dim_t) HQ * D, 1 };
    dims_t m_d = { 1, 1, 1, ncols, ne11 }, m_st = { 0, 0, 0, mrow, 1 };
    size_t id = 0;
    lt q(id++, dt::f16, q_d, q_st), k(id++, dt::f16, k_d, k_st), sc(id++, dt::f16, dims_t{ 1 }, dims_t{ 1 });
    lt v(id++, dt::f16, k_d, k_st);
    lt s0(id++, dt::f32, s_d, s_st), s1(id++, dt::f32, s_d, s_st), s2(id++, dt::f32, s_d, s_st);
    lt pr(id++, dt::f16, s_d, s_st), out(id++, dt::f32, q_d, o_st), mk(id++, dt::f16, m_d, m_st);
    op b1(id++, op::kind::MatMul, "bmm1");
    b1.set_attr<bool>(op::attr::transpose_b, true);
    b1.add_inputs({ q, k });
    b1.add_outputs({ s0 });
    op dv(id++, op::kind::Divide, "div");
    dv.add_inputs({ s0, sc });
    dv.add_outputs({ s1 });
    op ad(id++, op::kind::Add, "add");
    ad.add_inputs({ s1, mk });
    ad.add_outputs({ s2 });
    op sm(id++, op::kind::SoftMax, "softmax");
    sm.set_attr<int64_t>(op::attr::axis, -1);
    sm.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    sm.add_inputs({ s2 });
    sm.add_outputs({ pr });
    op b2(id++, op::kind::MatMul, "bmm2");
    b2.add_inputs({ pr, v });
    b2.add_outputs({ out });
    graph g(dnnl::engine::kind::gpu);
    g.add_op(b1);
    g.add_op(dv);
    g.add_op(ad);
    g.add_op(sm);
    g.add_op(b2);
    g.finalize();
    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        std::fprintf(stderr, "FATAL: graph ncols=%d ne11=%d gave %zu partitions\n", ncols, ne11, parts.size());
        std::exit(2);
    }
    plan p;
    p.in  = { q, k, sc, mk, v };
    p.out = { out };
    p.cp  = parts[0].compile(p.in, p.out, eng);
    return p;
}

struct shape {
    const char * name;
    int          q0;
    bool         swa;
};

struct mask_model {
    int              n_kv = 0, lo_pos = 0;
    std::vector<int> col_pos;
};

mask_model make_cols(int q0, bool swa) {
    mask_model M;
    M.lo_pos = swa ? std::max(0, q0 - N_SWA + 1) : 0;
    M.n_kv   = pad_up(q0 + NQ - M.lo_pos, PAD);
    M.col_pos.assign(M.n_kv, -1);
    for (int p = M.lo_pos; p < q0 + NQ; ++p) {
        M.col_pos[p - M.lo_pos] = p;
    }
    return M;
}

// Tile interval from positions only (check-mask.cpp tile_interval, align 64).
void tile_range(const mask_model & M, int q0, int t0, int t1, bool swa, int & lo, int & hi) {
    int n_valid = 0;
    while (n_valid < M.n_kv && M.col_pos[n_valid] >= 0) {
        ++n_valid;
    }
    const int qmin = q0 + t0, qmax = q0 + t1 - 1;
    const int plo  = swa ? qmin - N_SWA + 1 : 0;
    const int c_lo = (int) (std::lower_bound(M.col_pos.begin(), M.col_pos.begin() + n_valid, plo) - M.col_pos.begin());
    const int c_hi = (int) (std::upper_bound(M.col_pos.begin(), M.col_pos.begin() + n_valid, qmax) - M.col_pos.begin());
    lo = c_lo / 64 * 64;
    hi = std::min(M.n_kv, pad_up(c_hi, 64));
}

uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }

struct arm {
    std::string name;
    int         tile;   // rows per call (NQ for full)
    bool        bound;
    std::vector<double> t_us;  // per round, per LAYERS calls
    int64_t     diff = -1;
    bool        guard_ok = true;
};

}  // namespace

int main() {
    sycl::queue q{ sycl::gpu_selector_v, sycl::property_list{ sycl::property::queue::in_order() } };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    auto alloc = sycl_interop::make_allocator(dnn_malloc, dnn_free);
    auto eng   = sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
    auto strm  = dnnl::sycl_interop::make_stream(eng, q);

    const shape shapes[] = { { "global start 0", 0, false },    { "global start 528", 528, false },
                             { "global start 1040", 1040, false }, { "local  start 4096", 4096, true } };

    // Q/K/V data (shared by every shape; K/V rows beyond a shape's n_kv are unused).
    const int kcap_max = pad_up(4096 + NQ, PAD) > 2560 ? 2560 : 2560;
    std::vector<uint16_t> hq((size_t) HQ * NQ * D), hk((size_t) HKV * kcap_max * D), hv((size_t) HKV * kcap_max * D);
    uint32_t s = 2463534242u;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (float) (s & 0xFFFF) / 32768.0f - 1.0f; };
    for (auto & x : hq) x = f2h(rnd());
    for (auto & x : hk) x = f2h(rnd());
    for (auto & x : hv) x = f2h(rnd());

    sycl::half * dq = sycl::malloc_device<sycl::half>(hq.size(), q);
    sycl::half * dk = sycl::malloc_device<sycl::half>(hk.size(), q);
    sycl::half * dv = sycl::malloc_device<sycl::half>(hv.size(), q);
    sycl::half * hs = sycl::malloc_host<sycl::half>(1, q);
    *hs             = sycl::half(std::sqrt((float) D));  // Divide by sqrt(D) == scale 1/sqrt(D)
    q.memcpy(dq, hq.data(), hq.size() * 2);
    q.memcpy(dk, hk.data(), hk.size() * 2);
    q.memcpy(dv, hv.data(), hv.size() * 2);
    q.wait();

    constexpr size_t GUARD = 8192;
    const size_t     out_n = (size_t) HQ * NQ * D;
    float *          dout  = sycl::malloc_device<float>(out_n + GUARD, q);
    const uint32_t   canary = 0x7fc0dead;

    int rc = 0;
    for (const shape & sh : shapes) {
        const mask_model M    = make_cols(sh.q0, sh.swa);
        const int        kcap = M.n_kv;
        std::vector<uint16_t> hm((size_t) NQ * M.n_kv);
        for (int i = 0; i < NQ; ++i) {
            for (int k = 0; k < M.n_kv; ++k) {
                const int  p = M.col_pos[k], qp = sh.q0 + i;
                const bool masked = p < 0 || p > qp || (sh.swa && qp - p >= N_SWA);
                hm[(size_t) i * M.n_kv + k] = masked ? 0xFC00 : 0;  // -inf / 0 in f16
            }
        }
        sycl::half * dm = sycl::malloc_device<sycl::half>(hm.size(), q);
        q.memcpy(dm, hm.data(), hm.size() * 2).wait();

        std::vector<arm> arms;
        arms.push_back({ "full", NQ, false, {}, -1, true });
        for (int t : { 128, 256 }) {
            arms.push_back({ "split-" + std::to_string(t), t, false, {}, -1, true });
        }
        for (int t : { 128, 256 }) {
            arms.push_back({ "bound-" + std::to_string(t), t, true, {}, -1, true });
        }

        // Compile every (ncols, ne11) the arms need; warm-up outside the timing.
        std::map<std::pair<int, int>, plan> plans;
        auto get = [&](int ncols, int ne11) -> plan & {
            auto key = std::make_pair(ncols, ne11);
            auto it  = plans.find(key);
            if (it == plans.end()) {
                it = plans.emplace(key, build(ncols, ne11, kcap, M.n_kv, eng)).first;
            }
            return it->second;
        };

        // One pass of an arm over the 512 rows.
        auto run_arm = [&](const arm & a) {
            for (int t0 = 0; t0 < NQ; t0 += a.tile) {
                int lo = 0, hi = M.n_kv;
                if (a.bound) {
                    tile_range(M, sh.q0, t0, t0 + a.tile, sh.swa, lo, hi);
                }
                plan &              pl = get(a.tile, hi - lo);
                dnnl::graph::tensor tq(pl.in[0], eng, (void *) (dq + (size_t) t0 * D));
                dnnl::graph::tensor tk(pl.in[1], eng, (void *) (dk + (size_t) lo * D));
                dnnl::graph::tensor ts(pl.in[2], eng, (void *) hs);
                dnnl::graph::tensor tm(pl.in[3], eng, (void *) (dm + (size_t) t0 * M.n_kv + lo));
                dnnl::graph::tensor tv(pl.in[4], eng, (void *) (dv + (size_t) lo * D));
                dnnl::graph::tensor to(pl.out[0], eng, (void *) (dout + (size_t) t0 * HQ * D));
                std::vector<dnnl::graph::tensor> outs = { to };
                std::vector<dnnl::graph::tensor> ins = { tq, tk, ts, tm, tv };
                std::vector<sycl::event>         deps;
                sycl_interop::execute(pl.cp, strm, ins, outs, deps);
            }
        };

        // Reference output and per-arm exactness.
        std::vector<uint32_t> ref(out_n), got(out_n + GUARD);
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            arm & a = arms[ai];
            std::vector<uint32_t> fill(out_n + GUARD, canary);
            q.memcpy(dout, fill.data(), (out_n + GUARD) * 4).wait();
            run_arm(a);
            q.wait();
            q.memcpy(got.data(), dout, (out_n + GUARD) * 4).wait();
            for (size_t g = out_n; g < out_n + GUARD; ++g) {
                a.guard_ok = a.guard_ok && got[g] == canary;
            }
            if (ai == 0) {
                std::copy(got.begin(), got.begin() + out_n, ref.begin());
                a.diff = 0;
            } else {
                int64_t d = 0;
                for (size_t i = 0; i < out_n; ++i) {
                    d += got[i] != ref[i];
                }
                a.diff = d;
            }
        }

        // Warm run of every arm, then rotated timing.
        for (auto & a : arms) {
            run_arm(a);
        }
        q.wait();
        const int na = (int) arms.size();
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < na; ++j) {
                arm & a  = arms[(r + j) % na];
                auto  t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < LAYERS; ++l) {
                    run_arm(a);
                }
                q.wait();
                auto t1 = std::chrono::steady_clock::now();
                a.t_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / LAYERS);
            }
        }

        std::printf("== %s (n_kv %d, %d rows, %d calls per timed run, %d rounds)\n", sh.name, M.n_kv, NQ, LAYERS, ROUNDS);
        double base = 0;
        for (auto & a : arms) {
            std::sort(a.t_us.begin(), a.t_us.end());
            const double med = a.t_us[a.t_us.size() / 2];
            if (a.name == "full") {
                base = med;
            }
            std::printf("  %-10s median %8.1f us/layer  min %8.1f  max %8.1f  vs full %+6.1f%%  differing outputs %lld  guard %s%s\n",
                        a.name.c_str(), med, a.t_us.front(), a.t_us.back(), 100.0 * (med - base) / base,
                        (long long) a.diff, a.guard_ok ? "ok" : "BROKEN", a.diff != 0 ? "  DECLINED (bits differ)" : "");
            if (!a.guard_ok) {
                rc = 1;
            }
        }
        sycl::free(dm, q);
    }
    return rc;
}

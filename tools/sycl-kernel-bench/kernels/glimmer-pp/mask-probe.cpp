// mask-probe: model-free device probe of the causal K-range arm and the mask-staging arm for the oneDNN SDPA
// graph that ggml/src/ggml-sycl/fattn-onednn.cpp builds for Muse-Glimmer-1.5-30B (32 Q heads, 2 KV heads,
// D = 128, f16 Q/K/V/mask, one ubatch of 512 rows). Every size and stride below is the backend's:
//   head counts, D     GGUF muse-glimmer.attention.head_count 32, head_count_kv 2, key/value_length 128
//   scale              src/models/muse-glimmer.cpp kq_scale = 1/sqrt(128); the graph divides, so the scalar is
//                      1 / kq_scale as f16, in host-pinned memory (fattn-onednn.cpp:995, :963)
//   Q                  f16 dense [D, rows, H_q] after ggml_cast (src/llama-graph.cpp:3403): q_s1 = D,
//                      q_s2 = rows * D (fattn-onednn.cpp:719-720); a row tile is offset by t0 * D elements
//   K and V            views of the cache (src/llama-kv-cache.cpp:1711, permuted by src/llama-graph.cpp:3354):
//                      position stride n_embd_k_gqa = 256 elements, head stride D = 128 elements, so
//                      k_s1 = 256 and k_s2 = 128 (fattn-onednn.cpp:723-727, from nb11/nb12 and nb21/nb22);
//                      a bounded tile offsets K and V by lo * 256 elements
//   mask               f16 [n_kv, rows], row stride n_kv elements (src/llama-graph.cpp:1227, :3554 and
//                      fattn-onednn.cpp:808); a tile offsets it by t0 * n_kv + lo
//   output             dense f32 [D, H_q, rows]: head stride D, row stride H_q * D (fattn-onednn.cpp:785-787)
//   softmax            "inf_as_zero" (fattn-onednn.cpp:870)
//   chunks             onednn_fa_plan_row_chunks (fattn-onednn-chunk.hpp), budget = Graph scratch direct cap / 2
//                      (fattn-onednn.cpp:1222); printed per shape. Production makes one call when it prints 1.
//
// Arms per shape, all against the same data:
//   full      one call, 512 rows, every K column                   (the reference)
//   split-T   512/T calls of T rows, every K column                (isolates the cost of splitting)
//   bound-T   512/T calls of T rows, K columns [lo, hi) per tile   (the candidate; lo/hi 64-aligned,
//                                                                  from positions only, as check-mask)
//   stage-52  52 layers, each copies the mask from host-pinned memory into one device slot, then runs SDPA
//             (production today: one copy per layer, alloc_kind 3, 22 us measured)
//   stage-2   the same 52 layers, two copies (one per distinct mask) before the first layer, then SDPA only
// Every bound/split arm is compared bit for bit with `full` (count of differing f32 outputs); stage-2 against
// stage-52. An arm whose output differs is time-only information and is declined by the report. Output guards are
// checked. Timing: graphs compiled once and warmed before any timing (compile time reported apart), one wait per
// arm-run, rotated arm order over ROUNDS rounds (each arm meets every position equally). Runs on a GPU: the lead
// runs it, nothing here selects a device.
#include "../../../../ggml/src/ggml-sycl/fattn-onednn-chunk.hpp"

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
#include <vector>

using namespace dnnl::graph;
using lt     = logical_tensor;
using dt     = lt::data_type;
using dims_t = lt::dims;
using dim_t  = lt::dim;

namespace {

constexpr int D = 128, HQ = 32, HKV = 2, NREP = HQ / HKV, NQ = 512, N_SWA = 2048, PAD = 256;
constexpr int KV_STRIDE = 256;  // n_embd_k_gqa = HKV * D: elements between two cached positions
constexpr int KV_CAP    = 2560;  // largest n_kv over the shapes below
constexpr int LAYERS_PER_RUN = 13;  // SDPA passes per timed bound/split run
constexpr int N_LAYERS  = 52;       // staging arms: one run is a full prompt's attention layers
constexpr int ROUNDS    = 16;       // even, so the two-arm staging rotation is balanced

std::map<size_t, std::vector<void *>> g_free;  // in-order queue: reuse needs no event wait
std::map<void *, size_t>              g_size;

void * dnn_malloc(size_t size, size_t, const void * dev, const void * ctx) {
    auto & fl = g_free[size];
    if (!fl.empty()) {
        void * p = fl.back();
        fl.pop_back();
        return p;
    }
    void * p = sycl::malloc_device(size, *static_cast<const sycl::device *>(dev),
                                   *static_cast<const sycl::context *>(ctx));
    g_size[p] = size;
    return p;
}

void dnn_free(void * p, const void *, const void *, void *) {
    if (p) {
        g_free[g_size[p]].push_back(p);
    }
}

struct plan {
    compiled_partition cp;
    std::vector<lt>    in, out;
};

int pad_up(int x, int p) {
    return (x + p - 1) / p * p;
}

double g_compile_ms = 0;
int    g_compiles   = 0;

// Same graph as build_and_compile_sdpa (GQA, mask, f16): Q,K,scale,mask,V -> out.
plan build(int ncols, int ne11, int mrow, const dnnl::engine & eng) {
    const auto t_begin = std::chrono::steady_clock::now();

    const dim_t q_s1 = D, q_s2 = (dim_t) NQ * D;
    const dim_t k_s1 = KV_STRIDE, k_s2 = D, k_s3 = (dim_t) KV_CAP * KV_STRIDE;
    dims_t      q_d = { 1, HKV, NREP, ncols, D }, k_d = { 1, HKV, 1, ne11, D };
    dims_t      s_d = { 1, HKV, NREP, ncols, ne11 };
    dims_t      q_st = { (dim_t) HQ * q_s2, NREP * q_s2, q_s2, q_s1, 1 };
    dims_t      k_st = { k_s3, k_s2, k_s2, k_s1, 1 };
    dims_t      s_st = { (dim_t) HQ * ncols * ne11, (dim_t) NREP * ncols * ne11, (dim_t) ncols * ne11, ne11, 1 };
    dims_t      o_st = { (dim_t) HQ * ncols * D, (dim_t) NREP * D, D, (dim_t) HQ * D, 1 };
    dims_t      m_d = { 1, 1, 1, ncols, ne11 }, m_st = { 0, 0, 0, mrow, 1 };

    size_t id = 0;
    lt     q(id++, dt::f16, q_d, q_st), k(id++, dt::f16, k_d, k_st), sc(id++, dt::f16, dims_t{ 1 }, dims_t{ 1 });
    lt     v(id++, dt::f16, k_d, k_st);
    lt     s0(id++, dt::f32, s_d, s_st), s1(id++, dt::f32, s_d, s_st), s2(id++, dt::f32, s_d, s_st);
    lt     pr(id++, dt::f16, s_d, s_st), out(id++, dt::f32, q_d, o_st), mk(id++, dt::f16, m_d, m_st);
    op     b1(id++, op::kind::MatMul, "bmm1");
    b1.set_attr<bool>(op::attr::transpose_b, true);
    b1.add_inputs({ q, k });
    b1.add_outputs({ s0 });
    op dv(id++, op::kind::Divide, "scale_div");
    dv.add_inputs({ s0, sc });
    dv.add_outputs({ s1 });
    op ad(id++, op::kind::Add, "mask_add");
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

    g_compile_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
    ++g_compiles;
    return p;
}

struct shape {
    const char * name;
    int          q0;
    bool         swa;  // the layer kind of the K-range arms; the staging arms always use one mask of each kind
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
    lo             = c_lo / 64 * 64;
    hi             = std::min(M.n_kv, pad_up(c_hi, 64));
}

uint16_t f2h(float f) {
    return sycl::bit_cast<uint16_t>(sycl::half(f));
}

struct arm {
    std::string         name;
    int                 tile;   // rows per call (NQ for full)
    bool                bound;
    std::vector<double> t_us;   // per round, per layer
    int64_t             diff     = -1;
    bool                guard_ok = true;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    sycl::queue q{ sycl::gpu_selector_v, sycl::property_list{ sycl::property::queue::in_order() } };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    auto alloc = sycl_interop::make_allocator(dnn_malloc, dnn_free);
    auto eng   = sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
    auto strm  = dnnl::sycl_interop::make_stream(eng, q);

    const shape shapes[] = { { "global start 0", 0, false },
                             { "global start 528", 528, false },
                             { "global start 1040", 1040, false },
                             { "local  start 4096", 4096, true } };

    // Q/K/V data shared by every shape. K and V are laid out like the cache: [position][KV head][D].
    std::vector<uint16_t> hq((size_t) HQ * NQ * D), hk((size_t) KV_CAP * KV_STRIDE), hv((size_t) KV_CAP * KV_STRIDE);
    uint32_t              s   = 2463534242u;
    auto                  rnd = [&]() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (float) (s & 0xFFFF) / 32768.0f - 1.0f;
    };
    for (auto & x : hq) {
        x = f2h(rnd());
    }
    for (auto & x : hk) {
        x = f2h(rnd());
    }
    for (auto & x : hv) {
        x = f2h(rnd());
    }

    sycl::half * dq = sycl::malloc_device<sycl::half>(hq.size(), q);
    sycl::half * dk = sycl::malloc_device<sycl::half>(hk.size(), q);
    sycl::half * dv = sycl::malloc_device<sycl::half>(hv.size(), q);
    sycl::half * hs = sycl::malloc_host<sycl::half>(1, q);
    // Divisor exactly as the backend forms it: 1 / key.scale with key.scale = 1 / sqrtf(D), narrowed to f16.
    const float kq_scale = 1.0f / sqrtf(float(D));
    *hs                  = sycl::half(1.0f / kq_scale);
    q.memcpy(dq, hq.data(), hq.size() * 2);
    q.memcpy(dk, hk.data(), hk.size() * 2);
    q.memcpy(dv, hv.data(), hv.size() * 2);
    q.wait();

    constexpr size_t GUARD  = 8192;
    const size_t     out_n  = (size_t) HQ * NQ * D;
    float *          dout   = sycl::malloc_device<float>(out_n + GUARD, q);
    const uint32_t   canary = 0x7fc0dead;

    int rc = 0;
    for (const shape & sh : shapes) {
        const mask_model M = make_cols(sh.q0, sh.swa);

        // Row-chunk plan the backend would make for this op (Q is f16: 2 bytes), at the default 1 GiB cap.
        {
            const size_t cap    = (size_t) 1 << 30;
            const auto   chunks = ggml_sycl::onednn_fa_plan_row_chunks(NQ, M.n_kv, HQ, 2, cap / 2);
            const double need   = (double) ggml_sycl::onednn_fa_graph_scratch_bytes(HQ, NQ, M.n_kv, 2);
            std::printf("== %s: n_kv %d, planner chunks %lld (rows %lld, tail %lld) at the 1 GiB cap; one call needs "
                        "%.1f MiB of Graph scratch, so 1 chunk holds while the cap is >= %.1f MiB\n",
                        sh.name, M.n_kv, (long long) chunks.n_chunks, (long long) chunks.rows,
                        (long long) chunks.tail_rows, need / 1048576.0, 2.0 * need / 1048576.0);
        }

        std::vector<uint16_t> hm_g((size_t) NQ * M.n_kv), hm_l((size_t) NQ * M.n_kv);  // global and local mask
        for (int i = 0; i < NQ; ++i) {
            for (int k = 0; k < M.n_kv; ++k) {
                const int  p = M.col_pos[k], qp = sh.q0 + i;
                const bool gm = p < 0 || p > qp;
                const bool lm = gm || (qp - p >= N_SWA);
                hm_g[(size_t) i * M.n_kv + k] = gm ? 0xFC00 : 0;  // -inf / 0 in f16
                hm_l[(size_t) i * M.n_kv + k] = lm ? 0xFC00 : 0;
            }
        }
        const std::vector<uint16_t> & hm = sh.swa ? hm_l : hm_g;  // the mask the K-range arms use
        sycl::half *                  dm = sycl::malloc_device<sycl::half>(hm.size(), q);
        q.memcpy(dm, hm.data(), hm.size() * 2).wait();

        std::vector<arm> arms;
        arms.push_back({ "full", NQ, false, {}, -1, true });
        for (int t : { 128, 256 }) {
            arms.push_back({ "split-" + std::to_string(t), t, false, {}, -1, true });
        }
        for (int t : { 128, 256 }) {
            arms.push_back({ "bound-" + std::to_string(t), t, true, {}, -1, true });
        }

        std::map<std::pair<int, int>, plan> plans;
        auto                                get = [&](int ncols, int ne11) -> plan & {
            auto key = std::make_pair(ncols, ne11);
            auto it  = plans.find(key);
            if (it == plans.end()) {
                it = plans.emplace(key, build(ncols, ne11, M.n_kv, eng)).first;
            }
            return it->second;
        };

        // One pass of an arm over the 512 rows, reading the mask at `mask`.
        auto run_arm = [&](const arm & a, const sycl::half * mask) {
            for (int t0 = 0; t0 < NQ; t0 += a.tile) {
                int lo = 0, hi = M.n_kv;
                if (a.bound) {
                    tile_range(M, sh.q0, t0, t0 + a.tile, sh.swa, lo, hi);
                }
                plan &              pl = get(a.tile, hi - lo);
                dnnl::graph::tensor tq(pl.in[0], eng, (void *) (dq + (size_t) t0 * D));
                dnnl::graph::tensor tk(pl.in[1], eng, (void *) (dk + (size_t) lo * KV_STRIDE));
                dnnl::graph::tensor ts(pl.in[2], eng, (void *) hs);
                dnnl::graph::tensor tm(pl.in[3], eng, (void *) (mask + (size_t) t0 * M.n_kv + lo));
                dnnl::graph::tensor tv(pl.in[4], eng, (void *) (dv + (size_t) lo * KV_STRIDE));
                dnnl::graph::tensor to(pl.out[0], eng, (void *) (dout + (size_t) t0 * HQ * D));
                std::vector<dnnl::graph::tensor> outs = { to };
                std::vector<dnnl::graph::tensor> ins  = { tq, tk, ts, tm, tv };
                std::vector<sycl::event>         deps;
                sycl_interop::execute(pl.cp, strm, ins, outs, deps);
            }
        };

        // Compile every graph once (reported apart), then exactness per arm against `full`.
        const double compile_before = g_compile_ms;
        const int    n_before       = g_compiles;
        std::vector<uint32_t> ref(out_n), got(out_n + GUARD);
        auto                  read_out = [&](std::vector<uint32_t> & dst) {
            q.wait();
            q.memcpy(dst.data(), dout, (out_n + GUARD) * 4).wait();
        };
        auto fill_canary = [&]() {
            std::vector<uint32_t> fill(out_n + GUARD, canary);
            q.memcpy(dout, fill.data(), (out_n + GUARD) * 4).wait();
        };
        auto guard_ok = [&](const std::vector<uint32_t> & v) {
            bool ok = true;
            for (size_t g = out_n; g < out_n + GUARD; ++g) {
                ok = ok && v[g] == canary;
            }
            return ok;
        };
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            arm & a = arms[ai];
            fill_canary();
            run_arm(a, dm);
            read_out(got);
            a.guard_ok = guard_ok(got);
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

        // Warm every arm, then rotated timing.
        for (int w = 0; w < 2; ++w) {
            for (auto & a : arms) {
                run_arm(a, dm);
            }
        }
        q.wait();
        const int na = (int) arms.size();
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < na; ++j) {
                arm & a  = arms[(r + j) % na];
                auto  t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < LAYERS_PER_RUN; ++l) {
                    run_arm(a, dm);
                }
                q.wait();
                auto t1 = std::chrono::steady_clock::now();
                a.t_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / LAYERS_PER_RUN);
            }
        }

        std::printf("  K-range arms (%d rows, %d passes per timed run, %d rounds; compile %.0f ms for %d graphs)\n", NQ,
                    LAYERS_PER_RUN, ROUNDS, g_compile_ms - compile_before, g_compiles - n_before);
        double base = 0;
        for (auto & a : arms) {
            const double med = median(a.t_us);
            if (a.name == "full") {
                base = med;
            }
            std::printf("    %-9s median %8.1f us/layer  min %8.1f  max %8.1f  vs full %+6.1f%%  differing outputs "
                        "%lld  guard %s%s\n",
                        a.name.c_str(), med, *std::min_element(a.t_us.begin(), a.t_us.end()),
                        *std::max_element(a.t_us.begin(), a.t_us.end()), 100.0 * (med - base) / base,
                        (long long) a.diff, a.guard_ok ? "ok" : "BROKEN", a.diff != 0 ? "  DECLINED (bits differ)" : "");
            if (!a.guard_ok) {
                rc = 1;
            }
        }

        // Staging arms: 52 layers in the order of the model (three local, one global), mask copied from
        // host-pinned memory into device memory. stage-52 copies into one slot before every layer; stage-2 copies
        // each distinct mask into its own slot once, before layer 0.
        {
            const size_t mask_bytes = hm_g.size() * 2;
            sycl::half * hp[2]      = { sycl::malloc_host<sycl::half>(hm_g.size(), q),
                                        sycl::malloc_host<sycl::half>(hm_g.size(), q) };
            std::memcpy(hp[0], hm_l.data(), mask_bytes);  // local mask: layers 0-2 of each group of four
            std::memcpy(hp[1], hm_g.data(), mask_bytes);  // global mask: layer 3 of each group of four
            sycl::half * slot[2] = { sycl::malloc_device<sycl::half>(hm_g.size(), q),
                                     sycl::malloc_device<sycl::half>(hm_g.size(), q) };
            const arm    full_arm{ "full", NQ, false, {}, 0, true };
            auto         layer_kind = [](int l) { return l % 4 == 3 ? 1 : 0; };
            auto         pass_52    = [&]() {
                for (int l = 0; l < N_LAYERS; ++l) {
                    q.memcpy(slot[0], hp[layer_kind(l)], mask_bytes);
                    run_arm(full_arm, slot[0]);
                }
            };
            auto pass_2 = [&]() {
                q.memcpy(slot[0], hp[0], mask_bytes);
                q.memcpy(slot[1], hp[1], mask_bytes);
                for (int l = 0; l < N_LAYERS; ++l) {
                    run_arm(full_arm, slot[layer_kind(l)]);
                }
            };
            std::vector<uint32_t> out52(out_n + GUARD), out2(out_n + GUARD);
            fill_canary();
            pass_52();
            read_out(out52);
            fill_canary();
            pass_2();
            read_out(out2);
            int64_t sd = 0;
            for (size_t i = 0; i < out_n; ++i) {
                sd += out52[i] != out2[i];
            }
            const bool sg = guard_ok(out52) && guard_ok(out2);
            pass_52();
            pass_2();
            q.wait();
            std::vector<double> t52, t2;
            for (int r = 0; r < ROUNDS; ++r) {
                for (int j = 0; j < 2; ++j) {
                    const bool two = ((r + j) & 1) != 0;
                    auto       t0  = std::chrono::steady_clock::now();
                    if (two) {
                        pass_2();
                    } else {
                        pass_52();
                    }
                    q.wait();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                                          .count();
                    (two ? t2 : t52).push_back(us);
                }
            }
            const double m52 = median(t52), m2 = median(t2);
            std::printf("  staging arms (%d layers of %zu B mask each, %d rounds, interleaved with SDPA)\n", N_LAYERS,
                        mask_bytes, ROUNDS);
            std::printf("    stage-52  median %9.1f us/prompt  min %9.1f  max %9.1f\n", m52,
                        *std::min_element(t52.begin(), t52.end()), *std::max_element(t52.begin(), t52.end()));
            std::printf("    stage-2   median %9.1f us/prompt  min %9.1f  max %9.1f  saves %+8.1f us (%+.1f%%)  "
                        "differing outputs %lld  guard %s%s\n",
                        m2, *std::min_element(t2.begin(), t2.end()), *std::max_element(t2.begin(), t2.end()), m52 - m2,
                        100.0 * (m52 - m2) / m52, (long long) sd, sg ? "ok" : "BROKEN",
                        sd != 0 ? "  DECLINED (bits differ)" : "");
            if (!sg || sd != 0) {
                rc = 1;
            }
            sycl::free(hp[0], q);
            sycl::free(hp[1], q);
            sycl::free(slot[0], q);
            sycl::free(slot[1], q);
        }
        sycl::free(dm, q);
    }
    return rc;
}

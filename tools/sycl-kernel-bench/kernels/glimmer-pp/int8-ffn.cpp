// Offline B70 G31 int8 systolic trial. Not a general kernel. See README.md "Int8 trial" for the design.
#include "int8-ffn.hpp"

#include "xmx-compat.hpp"

#include <stdexcept>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <type_traits>

namespace glimmer_int8 {
using namespace sycl::ext::intel::esimd;
namespace mx = ggml_sycl_xmx::esimd;
namespace ex = sycl::ext::oneapi::experimental;
namespace xe = sycl::ext::intel::experimental::esimd;
using HW     = ggml_sycl_xmx::xe2;
using U      = uint32_t;
using H      = sycl::half;
static_assert(!ggml_sycl_xmx::emulated && HW::dpas_width == 16);

// SLM, per bank and 16-output fragment: eight K32 groups of the int8 B operand [8 dwords][16 lanes] (512 B each) and
// the block's weight scale d_w (float [16]). The scales of the two blocks in flight live apart, per meta bank and
// fragment: the group extreme amax, the products ds = d * sc and dm = dmin * mn (float [8][16] each).
constexpr int B_GROUP = 512;
constexpr int B_SLAB  = 8 * B_GROUP;
constexpr int FRAG    = B_SLAB + 64;
constexpr int BANK    = 2 * FRAG;
constexpr int M_AMAX  = 0;
constexpr int M_DS    = 512;
constexpr int M_DM    = 1024;
constexpr int M_FRAG  = 1536;
constexpr int M_BANK  = 2 * M_FRAG;
constexpr int M_BASE  = 2 * BANK;
constexpr int SLM_TOT = M_BASE + 2 * M_BANK;

constexpr int TM = 2;   // row fragments of 8 rows: a thread owns 16 rows
constexpr int NT = 32;  // threads per workgroup: 512 rows
constexpr int TJ = 2;   // 16-output fragments per thread

using AccF = simd<float, 128>;
using AccI = simd<int, 128>;

// The int8 weights of one block of 16 columns: n = floor(q * a + b) - 128 with a = ds * s127, b = 128.5 - dm * s127,
// s127 = 127 / amax, and the block scale d_w = amax / 127 (n * d_w is the weight). A zero block has s127 = 0.
struct Expander {
    simd<float, 16> a, b, dw;
};

ESIMD_INLINE Expander make_expander(simd<float, 16> amax, simd<float, 16> ds, simd<float, 16> dm) {
    simd<float, 16> s127 = 127.f * inv(amax);
    s127.merge(0.f, amax == 0.f);
    Expander e;
    e.a  = ds * s127;
    e.b  = 128.5f - dm * s127;
    e.dw = amax * (1.f / 127.f);
    return e;
}

// 64 packed bytes (4 dwords of 16 columns, a nibble in each byte after the shift) to the signed int8 weights, same
// layout. x lies in [1.5, 255.5], so the truncating conversion is the floor and needs no clamp; the xor turns the
// unsigned n + 128 into the signed n.
ESIMD_INLINE simd<U, 64> expand(simd<U, 64> pay, int shift, const Expander & e) {
    simd<U, 64>        nib = (pay >> shift) & 0x0f0f0f0fu;
    simd<uint8_t, 256> nb  = nib.template bit_cast_view<uint8_t>();
    simd<float, 256>   x;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        x.template select<64, 1>(64 * w) =
            simd<float, 64>(nb.template select<64, 1>(64 * w)) * e.a.template replicate_vs_w_hs<16, 1, 4, 0>(0) +
            e.b.template replicate_vs_w_hs<16, 1, 4, 0>(0);
    }
    simd<uint8_t, 256> ub = convert<uint8_t>(x);
    return ub.template bit_cast_view<U>() ^ 0x80808080u;
}

// What one group of the header says about the 16 columns: d * sc, dmin * mn and the larger end of |w|.
struct GroupScale {
    simd<float, 16> ds, dm, amax;
};

template <int Mode, bool Joint> struct Gemm {
    const U *      wa, *wb;
    const int8_t * aq;
    const float *  da;
    void *         out;
    int            K, N;

    ESIMD_INLINE simd<U, 64> load_pay(const U * w, int ib, int u, int col) const {
        const int pitch = 144 * (K / 256) - 1;
        return mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36 + 4 + 4 * u, col);
    }

    ESIMD_INLINE simd<U, 64> load_hdr(const U * w, int ib, int col) const {
        const int pitch = 144 * (K / 256) - 1;
        return mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36, col);
    }

    // Group u of the header of 16 columns (dwords: d and dmin, scale bytes 0..3, 4..7, 8..11 of the 12).
    ESIMD_INLINE GroupScale decode(simd<U, 64> hdr, int ib, int u) const {
        simd<U, 16> dm = hdr.template select<16, 1>(0), a = hdr.template select<16, 1>(16),
                    b = hdr.template select<16, 1>(32), cc = hdr.template select<16, 1>(48);
        auto            hv   = dm.template bit_cast_view<H>();
        simd<float, 16> d    = hv.template select<16, 2>(0);
        simd<float, 16> dmin = hv.template select<16, 2>(1);
        const U         s    = 8 * (u & 3);
        simd<U, 16>     sc, mn;
        if (u < 4) {
            sc = (a >> s) & 63u;
            mn = (b >> s) & 63u;
        } else {
            sc = ((cc >> s) & 15u) | (((a >> s) & 192u) >> 2);
            mn = ((cc >> (s + 4)) & 15u) | (((b >> s) & 192u) >> 2);
        }
        if constexpr (Mode == MODE_NEG) {
            if (ib == 0 && u == 3) {
                sc += 7u;
            }
        }
        GroupScale g;
        g.ds               = d * simd<float, 16>(sc);
        g.dm               = dmin * simd<float, 16>(mn);
        simd<float, 16> hi = abs(15.f * g.ds - g.dm), lo = abs(g.dm);
        g.amax = hi;
        g.amax.merge(lo, lo > hi);
        return g;
    }

    // Stage A, header threads: publish the scale products and the group extreme of group u.
    ESIMD_INLINE void stage_a(simd<U, 64> hdr, int ib, int u, int mbase) const {
        GroupScale g = decode(hdr, ib, u);
        slm_block_store<float, 16>(mbase + M_AMAX + 64 * u, g.amax);
        slm_block_store<float, 16>(mbase + M_DS + 64 * u, g.ds);
        slm_block_store<float, 16>(mbase + M_DM + 64 * u, g.dm);
    }

    // Stage B, all threads: expand nibble half `hi` of payload quad u into the slab of group G = 2 (u / 2) + hi.
    ESIMD_INLINE void stage_b(simd<U, 64> pay, int u, int hi, int mbase, int bbase) const {
        simd<float, 128> am   = slm_block_load<float, 128>(mbase + M_AMAX);
        simd<float, 16>  amax = am.template select<16, 1>(0);
#pragma unroll
        for (int g = 1; g < 8; ++g) {
            simd<float, 16> v = am.template select<16, 1>(16 * g);
            amax.merge(v, v > amax);
        }
        const int       G  = 2 * (u >> 1) + hi;
        simd<float, 16> ds = slm_block_load<float, 16>(mbase + M_DS + 64 * G);
        simd<float, 16> dm = slm_block_load<float, 16>(mbase + M_DM + 64 * G);
        Expander        e  = make_expander(amax, ds, dm);
        slm_block_store<U, 64>(bbase + G * B_GROUP + (u & 1) * 256, expand(pay, 4 * hi, e));
        if (u == 0 && hi == 0) {
            slm_block_store<float, 16>(bbase + B_SLAB, e.dw);
        }
    }

    // MODE_REG operands: the B windows and d_w of the first block of each fragment, held in registers.
    struct RegsFull {
        simd<float, 16> dw[TJ];
        simd<U, 256>    bw[TJ];
    };

    struct RegsNone {};

    using Regs = std::conditional_t<Mode == MODE_REG, RegsFull, RegsNone>;

    // Fragment j of this workgroup: gate and up for joint, two adjacent output fragments for down.
    ESIMD_INLINE Regs make_regs(int col) const {
        Regs rg;
        if constexpr (Mode == MODE_REG) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const U *       w    = Joint ? (j ? wb : wa) : wa;
                const int       cf   = Joint ? col : col + 16 * j;
                simd<U, 64>     hdr  = load_hdr(w, 0, cf);
                simd<U, 64>     pay  = load_pay(w, 0, 0, cf);
                GroupScale      g0   = decode(hdr, 0, 0);
                simd<float, 16> amax = g0.amax;
#pragma unroll
                for (int u = 1; u < 8; ++u) {
                    GroupScale g = decode(hdr, 0, u);
                    amax.merge(g.amax, g.amax > amax);
                }
                Expander e                           = make_expander(amax, g0.ds, g0.dm);
                rg.dw[j]                             = e.dw;
                rg.bw[j].template select<64, 1>(0)   = expand(pay, 0, e);
                rg.bw[j].template select<64, 1>(64)  = expand(pay, 4, e);
                rg.bw[j].template select<64, 1>(128) = expand(pay, 2, e);
                rg.bw[j].template select<64, 1>(192) = expand(pay, 6, e);
            }
        }
        return rg;
    }

    struct Tile {
        AccF accF[TM][TJ];
    };

    // One K256 block: a chain of eight int8 K32 dpas into int32 per (row, fragment) tile, then one conversion and one
    // scaled add per block: acc += float(chain) * d_a[row] * d_w[column].
    template <bool odd> ESIMD_INLINE void block(Tile & t, const Regs & rg, int ib, int bank, int row) const {
        simd<float, 16> dw[TJ];
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            if constexpr (Mode == MODE_REG) {
                dw[j] = rg.dw[j];
            } else {
                dw[j] = slm_block_load<float, 16>(bank * BANK + j * FRAG + B_SLAB);
            }
        }
        const float *                         dp = da + ib * ROWS + row;
        simd<float, 16>                       dv = block_load<float, 16>(dp);
        AccI                                  p[TM][TJ];
        // One payload for the whole block: each load only moves x, and one message brings two K32 groups.
        xe::config_2d_mem_access<U, 8, 16, 2> ca(reinterpret_cast<const U *>(aq), K - 1, ROWS - 1, K - 1, 0, row);
#pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            ca.set_x(ib * 64 + 16 * gp);
            simd<U, 256> raw = xe::lsc_load_2d<U, 8, 16, 2, false, false>(ca);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                const int    g = 2 * gp + gg;
                simd<U, 128> bv[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    if constexpr (Mode == MODE_REG) {
                        simd<U, 256> bwj = rg.bw[j];
                        bv[j]            = bwj.template select<128, 1>(16 * g);
                    } else {
                        bv[j] = slm_block_load<U, 128>(bank * BANK + j * FRAG + g * B_GROUP);
                    }
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    simd<int8_t, 256> av =
                        raw.template select<64, 1>(128 * gg + 64 * i).template bit_cast_view<int8_t>();
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        simd<int8_t, 512> b = bv[j].template bit_cast_view<int8_t>();
                        if (g == 0) {
                            p[i][j] = mx::dpas<8, 8, int, int8_t, int8_t>(b, av);
                        } else {
                            p[i][j] = mx::dpas<8, 8, int, int>(p[i][j], b, av);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float     dr = dv[8 * i + r];
                    simd<float, 16> v  = simd<float, 16>(p[i][j].template select<16, 1>(16 * r)) * dr;
                    t.accF[i][j].template select<16, 1>(16 * r) += v * dw[j];
                }
            }
        }
    }

    // Half-iteration of block m (odd: m is odd). Barrier 1 of the pair publishes the stage A scales of block m + 1 and
    // the slab of block m; the loads for the next half go out between its signal and wait so they overlap the wait.
    // pay holds the payload of block m + 1 and hdr the header of block m + 2, both loaded one half ago.
    template <bool odd>
    ESIMD_INLINE void step(Tile &        t,
                           const Regs &  rg,
                           int           m,
                           simd<U, 64> & pay,
                           simd<U, 64> & hdr,
                           const U *     w,
                           int           cf,
                           int           f,
                           int           u,
                           int           hi,
                           int           row) const {
        const int nb = K / 256;
        fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
        xe::split_barrier<xe::split_barrier_action::signal>();
        simd<U, 64> payn, hdrn;
        if (m + 2 < nb) {
            payn = load_pay(w, m + 2, u, cf);
        }
        if (hi == 0 && m + 3 < nb) {
            hdrn = load_hdr(w, m + 3, cf);
        }
        xe::split_barrier<xe::split_barrier_action::wait>();
        if (m + 1 < nb) {
            const int nbank = odd ? 0 : 1;
            stage_b(pay, u, hi, M_BASE + nbank * M_BANK + f * M_FRAG, nbank * BANK + f * FRAG);
        }
        if (hi == 0 && m + 2 < nb) {
            stage_a(hdr, m + 2, u, M_BASE + (odd ? 1 : 0) * M_BANK + f * M_FRAG);
        }
        pay = payn;
        hdr = hdrn;
        block<odd>(t, rg, m, odd ? 1 : 0, row);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = it.get_local_linear_id(), grp = it.get_group_linear_id();
        const int col = grp * (Joint ? 16 : 32), row = tid * 16;
        const int nb = K / 256;

        Tile t;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                t.accF[i][j] = 0.f;
            }
        }
        if constexpr (Mode == MODE_REG) {
            const Regs rg = make_regs(col);
#pragma nounroll
            for (int ib = 0; ib < nb; ib += 2) {
                block<false>(t, rg, ib, 0, row);
                block<true>(t, rg, ib + 1, 1, row);
            }
            finish(t, row, col);
            return;
        } else {
            slm_init<SLM_TOT>();
            // Thread = fragment f (16 threads each), nibble half hi, payload quad u (4 dwords of the block's 32).
            const int   f = tid >> 4, hi = (tid >> 3) & 1, u = tid & 7;
            const U *   w  = Joint ? (f ? wb : wa) : wa;
            const int   cf = Joint ? col : col + 16 * f;
            const Regs  rg;
            simd<U, 64> pay, hdr;
            {
                // Prologue: the scales of blocks 0 and 1, the slab of block 0, the loads of blocks 1 and 2.
                simd<U, 64> pay0 = load_pay(w, 0, u, cf);
                if (hi == 0) {
                    simd<U, 64> h0 = load_hdr(w, 0, cf), h1 = load_hdr(w, 1, cf);
                    stage_a(h0, 0, u, M_BASE + f * M_FRAG);
                    stage_a(h1, 1, u, M_BASE + M_BANK + f * M_FRAG);
                }
                pay = load_pay(w, 1, u, cf);
                if (hi == 0) {
                    hdr = load_hdr(w, 2, cf);
                }
                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                barrier();
                stage_b(pay0, u, hi, M_BASE + f * M_FRAG, f * FRAG);
            }
#pragma nounroll
            for (int ib = 0; ib < nb; ib += 2) {
                step<false>(t, rg, ib, pay, hdr, w, cf, f, u, hi, row);
                step<true>(t, rg, ib + 1, pay, hdr, w, cf, f, u, hi, row);
            }
            finish(t, row, col);
        }
    }

    ESIMD_INLINE void finish(Tile & t, int row, int col) const {
        if constexpr (Joint) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                AccF gate  = t.accF[i][0];
                AccF up    = t.accF[i][1];
                AccF denom = 1.f + exp2(gate * (-0x1.715476p+0f));
                AccF value = (gate * up) * inv(denom);
                store_2d<H, 16, 8>(static_cast<H *>(out), 2 * N - 1, ROWS - 1, 2 * N - 1, col, row + 8 * i,
                                   simd<H, 128>(value));
            }
        } else {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    store_2d<float, 16, 8>(static_cast<float *>(out), 4 * N - 1, ROWS - 1, 4 * N - 1, col + 16 * j,
                                           row + 8 * i, t.accF[i][j]);
                }
            }
        }
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// One work-item per (256-column block, row).
struct Quantize {
    const H * a;
    int8_t *  q;
    float *   d;
    int       K;

    void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
        const int         blk = id[0] / ROWS, row = id[0] % ROWS;
        simd<float, 256>  x     = block_load<H, 256>(a + size_t(row) * K + blk * 256);
        float             amax  = hmax<float>(abs(x));
        simd<int8_t, 256> qs    = 0;
        float             scale = 0.f;
        if (amax != 0.f) {
            const float      iscale = 127.f / amax;
            simd<float, 256> y      = rnde<float>(x * iscale);
            simd<int, 256>   qi     = convert<int>(y);
            qi.merge(127, qi > 127);
            qi.merge(-127, qi < -127);
            qs    = convert<int8_t>(qi);
            scale = 1.f / iscale;
        }
        block_store<int8_t, 256>(q + size_t(row) * K + blk * 256, qs);
        d[size_t(blk) * ROWS + row] = scale;
    }
};

static void check(const void * p, const char * what) {
    if (!p || (uintptr_t(p) & 63)) {
        throw std::runtime_error(std::string("unsupported int8 FFN operand: ") + what);
    }
}

sycl::event quantize(sycl::queue & q, const sycl::half * from, int k, act to) {
    check(from, "input");
    check(to.q, "q");
    check(to.d, "d");
    return q.parallel_for(sycl::range<1>(size_t(k / 256) * ROWS), Quantize{ from, to.q, to.d, k });
}

template <int Mode, bool Joint>
static sycl::event run(sycl::queue & q, const void * wa, const void * wb, act a, void * out, int K, int N) {
    check(wa, "weights");
    check(wb, "weights");
    check(a.q, "q");
    check(a.d, "d");
    check(out, "out");
    const int groups = Joint ? N / 16 : N / 32;
    return q.parallel_for(
        sycl::nd_range<1>(size_t(groups) * NT, NT),
        Gemm<Mode, Joint>{ static_cast<const U *>(wa), static_cast<const U *>(wb), a.q, a.d, out, K, N });
}

sycl::event joint(sycl::queue & q, int mode, const void * wg, const void * wu, act a, sycl::half * mid) {
    switch (mode) {
        case MODE_FULL:
            return run<MODE_FULL, true>(q, wg, wu, a, mid, 6656, 19968);
        case MODE_REG:
            return run<MODE_REG, true>(q, wg, wu, a, mid, 6656, 19968);
        case MODE_NEG:
            return run<MODE_NEG, true>(q, wg, wu, a, mid, 6656, 19968);
    }
    throw std::runtime_error("unknown int8 mode");
}

sycl::event down(sycl::queue & q, int mode, const void * wd, act a, float * out) {
    switch (mode) {
        case MODE_FULL:
            return run<MODE_FULL, false>(q, wd, wd, a, out, 19968, 6656);
        case MODE_REG:
            return run<MODE_REG, false>(q, wd, wd, a, out, 19968, 6656);
        case MODE_NEG:
            return run<MODE_NEG, false>(q, wd, wd, a, out, 19968, 6656);
    }
    throw std::runtime_error("unknown int8 mode");
}

}  // namespace glimmer_int8

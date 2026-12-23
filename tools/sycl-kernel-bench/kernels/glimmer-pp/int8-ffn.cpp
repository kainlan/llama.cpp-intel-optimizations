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

// SLM, per bank and 16-output fragment: eight K32 groups of the int8 B operand [8 dwords][16 lanes] (512 B each),
// then the per-group scales (short [8][16]), the per-group weight-minimum terms (half [8][16]) and d (float [16]).
constexpr int B_GROUP = 512;
constexpr int B_META  = 8 * B_GROUP;
constexpr int M_SC    = 0;
constexpr int M_CM    = 256;
constexpr int M_D     = 512;
constexpr int FRAG    = B_META + 1024;
constexpr int BANK    = 2 * FRAG;

constexpr int TM = 2;   // row fragments of 8 rows: a thread owns 16 rows
constexpr int NT = 32;  // threads per workgroup: 512 rows
constexpr int TJ = 2;   // 16-output fragments per thread

using AccF = simd<float, 128>;
using AccI = simd<int, 128>;

// Centre a nibble pair of bytes: q - 8 as signed bytes, no carry between bytes (120 + 15 < 256).
template <int N> ESIMD_INLINE simd<U, N> centre(simd<U, N> w) {
    return ((w & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
}

template <int Mode, bool Joint> struct Gemm {
    const U *      wa, *wb;
    const int8_t * aq;
    const float *  da;
    const H *      ag;
    void *         out;
    int            K, N;

    struct Panel {
        simd<U, 64> hdr, pay;
    };

    ESIMD_INLINE Panel load(const U * w, int ib, int tid, int u, int col) const {
        const int pitch = 144 * (K / 256) - 1;
        Panel     p;
        if (tid < 16) {
            p.pay = mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36 + 4 + 4 * u, col);
        } else {
            p.hdr = mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36, col);
        }
        return p;
    }

    // Scale, weight-minimum term and d of group u for the 16 columns of one fragment's header.
    ESIMD_INLINE void decode(simd<U, 64>       hdr,
                             int               ib,
                             int               u,
                             simd<short, 16> & scs,
                             simd<H, 16> &     cms,
                             simd<float, 16> & d) const {
        simd<U, 16> dm = hdr.template select<16, 1>(0), a = hdr.template select<16, 1>(16),
                    b = hdr.template select<16, 1>(32), cc = hdr.template select<16, 1>(48);
        auto            hv = dm.template bit_cast_view<H>();
        simd<float, 16> dmin;
        d             = hv.template select<16, 2>(0);
        dmin          = hv.template select<16, 2>(1);
        const U     s = 8 * (u & 3);
        simd<U, 16> sc, mn;
        if (u < 4) {
            sc = (a >> s) & 63u;
            mn = (b >> s) & 63u;
        } else {
            sc = ((cc >> s) & 15u) | (((a >> s) & 192u) >> 2);
            mn = ((cc >> (s + 4)) & 15u) | (((b >> s) & 192u) >> 2);
        }
        simd<float, 16> cm = d * 8.f * simd<float, 16>(sc) - dmin * simd<float, 16>(mn);
        if constexpr (Mode == MODE_NEG) {
            if (ib == 0 && u == 3) {
                sc += 7u;
            }
        }
        scs = simd<short, 16>(sc);
        cms = simd<H, 16>(cm);
    }

    // Threads 0..15 expand their four payload dwords into the B slabs of groups 2c and 2c+1; threads 16..31 publish
    // the scale, minimum term and d of group u. Job (fragment, u) = ((tid & 15) >> 3, tid & 7).
    ESIMD_INLINE void store(Panel p, int ib, int bank, int tid, int f, int u) const {
        const int base = bank * BANK + f * FRAG;
        const int c = u >> 1, off = (u & 1) * 256;
        if (tid < 16) {
            slm_block_store<U, 64>(base + (2 * c) * B_GROUP + off, centre<64>(p.pay));
            slm_block_store<U, 64>(base + (2 * c + 1) * B_GROUP + off, centre<64>(p.pay >> 4));
            return;
        }
        simd<short, 16> scs;
        simd<H, 16>     cms;
        simd<float, 16> d;
        decode(p.hdr, ib, u, scs, cms, d);
        slm_block_store<short, 16>(base + B_META + M_SC + 32 * u, scs);
        slm_block_store<H, 16>(base + B_META + M_CM + 32 * u, cms);
        if (u == 0) {
            slm_block_store<float, 16>(base + B_META + M_D, d);
        }
    }

    // MODE_REG operands: the B windows, scales and d of the first block of each fragment, held in registers.
    struct RegsFull {
        simd<short, 128> scs[TJ];
        simd<float, 16>  df[TJ];
        simd<U, 256>     bw[TJ];
    };

    struct RegsNone {};

    using Regs = std::conditional_t<Mode == MODE_REG, RegsFull, RegsNone>;

    // Fragment j of this workgroup: gate and up for joint, two adjacent output fragments for down.
    ESIMD_INLINE Regs make_regs(simd<H, 256> (&cvec)[TJ], int col) const {
        Regs rg;
        if constexpr (Mode == MODE_REG) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const U *   w   = Joint ? (j ? wb : wa) : wa;
                const int   cf  = Joint ? col : col + 16 * j;
                Panel       p   = load(w, 0, 0, 0, cf);
                simd<U, 64> hdr = load(w, 0, 16, 0, cf).hdr;
                for (int u = 0; u < 8; ++u) {
                    simd<short, 16> sc;
                    simd<H, 16>     cm;
                    simd<float, 16> d;
                    decode(hdr, 0, u, sc, cm, d);
                    rg.scs[j].template select<16, 1>(16 * u)                      = sc;
                    rg.df[j]                                                      = d;
                    cvec[j].template select<16, 2>(32 * (u >> 1) + (u & 1))       = cm;
                    cvec[j].template select<16, 2>(32 * (4 + (u >> 1)) + (u & 1)) = cm;
                }
                simd<U, 64> pay                      = p.pay;
                rg.bw[j].template select<64, 1>(0)   = centre<64>(pay);
                rg.bw[j].template select<64, 1>(64)  = centre<64>(pay >> 4);
                rg.bw[j].template select<64, 1>(128) = centre<64>(pay >> 2);
                rg.bw[j].template select<64, 1>(192) = centre<64>(pay >> 6);
            }
        }
        return rg;
    }

    struct Tile {
        AccF accF[TM][TJ];
        AccI accI[TM][TJ];
    };

    // One K256 block: eight int8 K32 groups per row fragment, then the scale epilogue; after the odd block of a
    // pair the two blocks' weight-minimum terms go through one fp16 K16 dpas.
    template <bool odd>
    ESIMD_INLINE void block(Tile & t, simd<H, 256> (&cvec)[TJ], const Regs & rg, int ib, int bank, int row) const {
        simd<short, 128> scs[TJ];
        simd<float, 16>  df[TJ];
        if constexpr (Mode == MODE_REG) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                scs[j] = rg.scs[j];
                df[j]  = rg.df[j];
            }
        } else {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const int base  = bank * BANK + j * FRAG + B_META;
                scs[j]          = slm_block_load<short, 128>(base + M_SC);
                simd<H, 128> cn = slm_block_load<H, 128>(base + M_CM);
                df[j]           = slm_block_load<float, 16>(base + M_D);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    cvec[j].template select<16, 2>(32 * ((odd ? 4 : 0) + (g >> 1)) + (g & 1)) =
                        cn.template select<16, 1>(16 * g);
                }
            }
        }
        const float *                         dp = da + ib * ROWS + row;
        simd<float, 16>                       dv = block_load<float, 16>(dp);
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
                        auto              p = mx::dpas<8, 8, int, int8_t, int8_t>(b, av);
                        auto              s = p.template bit_cast_view<short>();
                        AccI &            a = t.accI[i][j];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            simd<int, 16> prod =
                                s.template select<16, 2>(32 * r) * scs[j].template select<16, 1>(16 * g);
                            if (g == 0) {
                                a.template select<16, 1>(16 * r) = prod;
                            } else {
                                a.template select<16, 1>(16 * r) += prod;
                            }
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
                    const float     dr    = dv[8 * i + r];
                    simd<float, 16> scale = df[j] * dr;
                    t.accF[i][j].template select<16, 1>(16 * r) +=
                        simd<float, 16>(t.accI[i][j].template select<16, 1>(16 * r)) * scale;
                }
            }
        }
        if constexpr (odd) {
            const int    pitch = K / 16 - 1;
            simd<U, 128> raw   = mx::load_2d<HW, U, 8, 16, 1>(reinterpret_cast<const U *>(ag), pitch, ROWS - 1, pitch,
                                                              8 * (ib >> 1), row);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                simd<H, 128> av = raw.template select<64, 1>(64 * i).template bit_cast_view<H>();
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    t.accF[i][j] = mx::dpas<8, 8, float, float>(t.accF[i][j], cvec[j], av);
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = it.get_local_linear_id(), grp = it.get_group_linear_id();
        const int col = grp * (Joint ? 16 : 32), row = tid * 16;
        const int nb = K / 256;

        Tile         t;
        simd<H, 256> cvec[TJ];
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            cvec[j] = 0;
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                t.accF[i][j] = 0.f;
            }
        }
        if constexpr (Mode == MODE_REG) {
            const Regs rg = make_regs(cvec, col);
#pragma nounroll
            for (int ib = 0; ib < nb; ib += 2) {
                block<false>(t, cvec, rg, ib, 0, row);
                block<true>(t, cvec, rg, ib + 1, 1, row);
            }
            finish(t, row, col);
            return;
        } else {
            slm_init<2 * BANK>();
            const int  f = (tid & 15) >> 3, u = tid & 7;
            const U *  w  = Joint ? (f ? wb : wa) : wa;
            const int  cf = Joint ? col : col + 16 * f;
            const Regs rg;
            {
                Panel p = load(w, 0, tid, u, cf);
                store(p, 0, 0, tid, f, u);
            }
#pragma nounroll
            for (int ib = 0; ib < nb; ib += 2) {
                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                xe::split_barrier<xe::split_barrier_action::signal>();
                Panel p = load(w, ib + 1, tid, u, cf);
                xe::split_barrier<xe::split_barrier_action::wait>();
                store(p, ib + 1, 1, tid, f, u);
                block<false>(t, cvec, rg, ib, 0, row);

                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                xe::split_barrier<xe::split_barrier_action::signal>();
                Panel q;
                if (ib + 2 < nb) {
                    q = load(w, ib + 2, tid, u, cf);
                }
                xe::split_barrier<xe::split_barrier_action::wait>();
                if (ib + 2 < nb) {
                    store(q, ib + 2, 0, tid, f, u);
                }
                block<true>(t, cvec, rg, ib + 1, 1, row);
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
    H *       g;
    int       K;

    void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
        const int         blk = id[0] / ROWS, row = id[0] % ROWS;
        simd<float, 256>  x     = block_load<H, 256>(a + size_t(row) * K + blk * 256);
        float             amax  = hmax<float>(abs(x));
        simd<H, 8>        gs    = 0;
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
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                simd<int, 32> grp = qi.template select<32, 1>(32 * k);
                gs[k]             = H(scale * float(sum<int>(grp)));
            }
        }
        block_store<int8_t, 256>(q + size_t(row) * K + blk * 256, qs);
        block_store<H, 8>(g + size_t(row) * (K / 32) + blk * 8, gs);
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
    check(to.g, "g");
    return q.parallel_for(sycl::range<1>(size_t(k / 256) * ROWS), Quantize{ from, to.q, to.d, to.g, k });
}

template <int Mode, bool Joint>
static sycl::event run(sycl::queue & q, const void * wa, const void * wb, act a, void * out, int K, int N) {
    check(wa, "weights");
    check(wb, "weights");
    check(a.q, "q");
    check(a.d, "d");
    check(a.g, "g");
    check(out, "out");
    const int groups = Joint ? N / 16 : N / 32;
    return q.parallel_for(
        sycl::nd_range<1>(size_t(groups) * NT, NT),
        Gemm<Mode, Joint>{ static_cast<const U *>(wa), static_cast<const U *>(wb), a.q, a.d, a.g, out, K, N });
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

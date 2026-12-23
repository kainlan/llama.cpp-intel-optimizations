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
// the block's weight scale d_w (float [16]). The scales of the blocks in flight live apart, per block parity and
// fragment: meta0 holds what the header says (per group: the group extreme amax, the products ds = d * sc and
// dm = dmin * mn, float [8][16] each), meta1 what the expansion needs (per group the fixed-point pair a and b, each of
// the 16 columns twice as 16-bit words, and the block scale d_w).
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
constexpr int F_A     = 0;
constexpr int F_B     = 512;
constexpr int F_DW    = 1024;
constexpr int F_FRAG  = 1088;
constexpr int F_BANK  = 2 * F_FRAG;
constexpr int F_BASE  = M_BASE + 2 * M_BANK;
constexpr int SLM_TOT = F_BASE + 2 * F_BANK;

constexpr int TJ = 2;  // 16-output fragments per thread

// The arms by what they change. A thread owns TM fragments of 8 rows (16 rows, 32 threads per workgroup; the wide
// shape 32 rows, 16 threads), always the 512 rows of the workgroup.
constexpr bool mode_wide(int m) {
    return m == MODE_FEED_32R || m == MODE_FEED_32R_NOBAR || m == MODE_FULL_32R || m == MODE_FULL_32R_EARLY;
}

constexpr bool mode_feed(int m) {
    return m == MODE_FEED || m == MODE_FEED_NOBAR || m == MODE_FEED_32R || m == MODE_FEED_32R_NOBAR ||
           m == MODE_FEED_256;
}

constexpr bool mode_nobar(int m) {
    return m == MODE_FEED_NOBAR || m == MODE_FEED_32R_NOBAR;
}

constexpr bool mode_early(int m) {
    return m == MODE_FULL_EARLY || m == MODE_FULL_32R_EARLY;
}

constexpr int mode_tm(int m) {
    return mode_wide(m) ? 4 : 2;
}

constexpr int mode_nt(int m) {
    return 512 / (8 * mode_tm(m));
}

using AccF = simd<float, 128>;
using AccI = simd<int, 128>;
using W16  = uint16_t;

// The int8 weights of one group of 16 columns in 8.8 fixed point: v = q * a + b with 16-bit wrapping arithmetic, and
// n = the high byte of v. a = rne(ds * s), b = rne(128 - dm * s), s = 32512 / amax; the block scale is
// d_w = amax / 127 (n * d_w is the weight). A zero block has s = 0.
struct Fixed {
    simd<W16, 16>   a, b;
    simd<float, 16> dw;
};

ESIMD_INLINE Fixed make_fixed(simd<float, 16> amax, simd<float, 16> ds, simd<float, 16> dm) {
    simd<float, 16> s = 32512.f * inv(amax);
    s.merge(0.f, amax == 0.f);
    simd<float, 16>   fa = rnde<float>(ds * s), fb = rnde<float>(128.f - dm * s);
    simd<int16_t, 16> ia = convert<int16_t>(fa), ib = convert<int16_t>(fb);
    Fixed             f;
    f.a  = ia.template bit_cast_view<W16>();
    f.b  = ib.template bit_cast_view<W16>();
    f.dw = amax * (1.f / 127.f);
    return f;
}

// Each column twice: the 32 words of one dword row of the payload are the low and high word of each column's dword.
ESIMD_INLINE simd<W16, 32> twice(simd<W16, 16> x) {
    return x.template replicate_vs_w_hs<16, 1, 2, 0>(0);
}

// 64 packed bytes (4 dwords of 16 columns, a nibble in each byte after the shift of `Hi` nibbles) to the signed int8
// weights, same layout. Per register of 32 words (a dword row): the nibbles of the two bytes of each word are picked
// by shifts and masks, v = q * a + b in 16 bits, the output word is n1 in the high byte and n0 in the low byte, where
// n is the high byte of v. 7 word instructions per register.
template <int Hi> ESIMD_INLINE simd<U, 64> expand(simd<U, 64> pay, simd<W16, 32> a, simd<W16, 32> b) {
    simd<W16, 128> pw = pay.template bit_cast_view<W16>();
    simd<W16, 128> out;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        simd<W16, 32> x = pw.template select<32, 1>(32 * w);
        simd<W16, 32> q0, q1;
        if constexpr (Hi == 0) {
            q0 = x & W16(0xf);
            q1 = (x >> W16(8)) & W16(0xf);
        } else {
            q0 = (x >> W16(4)) & W16(0xf);
            q1 = x >> W16(12);
        }
        simd<W16, 32> v0 = q0 * a + b, v1 = q1 * a + b;
        out.template select<32, 1>(32 * w) = (v1 & W16(0xff00)) | (v0 >> W16(8));
    }
    return out.template bit_cast_view<U>();
}

// What one group of the header says about the 16 columns: d * sc, dmin * mn and the larger end of |w|.
struct GroupScale {
    simd<float, 16> ds, dm, amax;
};

template <int Mode, bool Joint> struct Gemm {
    static constexpr int  TM       = mode_tm(Mode);
    static constexpr bool kWide    = mode_wide(Mode);
    static constexpr bool kFeed    = mode_feed(Mode);
    static constexpr bool kNoBar   = mode_nobar(Mode);
    static constexpr bool kEarly   = mode_early(Mode);
    static constexpr bool kNoLoad  = Mode == MODE_FULL_NOLOAD;
    static constexpr bool kNoStage = Mode == MODE_FULL_NOSTAGE;
    static constexpr bool kNoExp   = Mode == MODE_FULL_NOEXP;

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

    // Stage A, hi = 0 threads: publish the scale products and the group extreme of group u.
    ESIMD_INLINE void stage_a(simd<U, 64> hdr, int ib, int u, int mbase) const {
        GroupScale g = decode(hdr, ib, u);
        slm_block_store<float, 16>(mbase + M_AMAX + 64 * u, g.amax);
        slm_block_store<float, 16>(mbase + M_DS + 64 * u, g.ds);
        slm_block_store<float, 16>(mbase + M_DM + 64 * u, g.dm);
    }

    // Stage A2, hi = 1 threads, one step after stage A of the same block: the block extreme, then the fixed-point pair
    // of group u (and d_w, from thread 0), published for the expansion.
    ESIMD_INLINE void stage_a2(int u, int mbase, int fbase) const {
        simd<float, 128> am   = slm_block_load<float, 128>(mbase + M_AMAX);
        simd<float, 16>  amax = am.template select<16, 1>(0);
#pragma unroll
        for (int g = 1; g < 8; ++g) {
            simd<float, 16> v = am.template select<16, 1>(16 * g);
            amax.merge(v, v > amax);
        }
        simd<float, 16> ds = slm_block_load<float, 16>(mbase + M_DS + 64 * u);
        simd<float, 16> dm = slm_block_load<float, 16>(mbase + M_DM + 64 * u);
        Fixed           f  = make_fixed(amax, ds, dm);
        slm_block_store<W16, 32>(fbase + F_A + 64 * u, twice(f.a));
        slm_block_store<W16, 32>(fbase + F_B + 64 * u, twice(f.b));
        if (u == 0) {
            slm_block_store<float, 16>(fbase + F_DW, f.dw);
        }
    }

    // Stage B, all threads: expand nibble half Hi of payload quad u into the slab of group G = 2 (u / 2) + Hi; thread 0
    // also moves d_w beside the slab, where the block reads it (the pair buffer is reused two steps later).
    template <int Hi> ESIMD_INLINE void stage_b(simd<U, 64> pay, int u, int fbase, int bbase) const {
        const int G = 2 * (u >> 1) + Hi;
        if constexpr (kNoExp) {
            slm_block_store<U, 64>(bbase + G * B_GROUP + (u & 1) * 256, pay);
        } else {
            simd<W16, 32> a = slm_block_load<W16, 32>(fbase + F_A + 64 * G);
            simd<W16, 32> b = slm_block_load<W16, 32>(fbase + F_B + 64 * G);
            slm_block_store<U, 64>(bbase + G * B_GROUP + (u & 1) * 256, expand<Hi>(pay, a, b));
        }
        if (Hi == 0 && u == 0) {
            slm_block_store<float, 16>(bbase + B_SLAB, slm_block_load<float, 16>(fbase + F_DW));
        }
    }

    // The wide shape has no hi threads: every thread expands both nibble halves of its quad.
    ESIMD_INLINE void stage_b(simd<U, 64> pay, int u, int hi, int fbase, int bbase) const {
        if constexpr (kWide) {
            stage_b<0>(pay, u, fbase, bbase);
            stage_b<1>(pay, u, fbase, bbase);
        } else if (hi) {
            stage_b<1>(pay, u, fbase, bbase);
        } else {
            stage_b<0>(pay, u, fbase, bbase);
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
                Fixed         fx  = make_fixed(amax, g0.ds, g0.dm);
                simd<W16, 32> a32 = twice(fx.a), b32 = twice(fx.b);
                rg.dw[j]                             = fx.dw;
                rg.bw[j].template select<64, 1>(0)   = expand<0>(pay, a32, b32);
                rg.bw[j].template select<64, 1>(64)  = expand<1>(pay, a32, b32);
                rg.bw[j].template select<64, 1>(128) = expand<0>(pay ^ 0x11111111u, a32, b32);
                rg.bw[j].template select<64, 1>(192) = expand<1>(pay ^ 0x11111111u, a32, b32);
            }
        }
        return rg;
    }

    struct Tile {
        AccF accF[TM][TJ];
    };

    // One K256 block: a chain of eight int8 K32 dpas into int32 per (row, fragment) tile, then one conversion and one
    // scaled add per block: acc += float(chain) * d_a[row] * d_w[column]. between() runs after the last dpas is issued
    // and before the first read of a chain result: the work behind the systolic pipe's drain.
    template <bool odd, class Between>
    ESIMD_INLINE void block(Tile & t, const Regs & rg, int ib, int bank, int row, Between && between) const {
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
        simd<float, 8 * TM>                   dv = block_load<float, 8 * TM>(dp);
        AccI                                  p[TM][TJ];
        // One payload per 16 rows for the whole block: each load only moves x, and one message brings two K32 groups.
        xe::config_2d_mem_access<U, 8, 16, 2> ca(reinterpret_cast<const U *>(aq), K - 1, ROWS - 1, K - 1, 0, row);
        xe::config_2d_mem_access<U, 8, 16, 2> cb(reinterpret_cast<const U *>(aq), K - 1, ROWS - 1, K - 1, 0, row + 16);
#pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            ca.set_x(ib * 64 + 16 * gp);
            simd<U, 256> raw[TM / 2];
            raw[0] = xe::lsc_load_2d<U, 8, 16, 2, false, false>(ca);
            if constexpr (TM > 2) {
                cb.set_x(ib * 64 + 16 * gp);
                raw[1] = xe::lsc_load_2d<U, 8, 16, 2, false, false>(cb);
            }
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
                        raw[i >> 1].template select<64, 1>(128 * gg + 64 * (i & 1)).template bit_cast_view<int8_t>();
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
        between();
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

    // Step of block m (odd: m is odd). Barrier 1 of the step publishes what the stages of the previous step wrote; the
    // loads for the next steps go out between its signal and wait so they overlap the wait. In one step the block m
    // is multiplied while the pipeline behind it advances: stage B expands block m + 1, stage A2 prepares the pair of
    // block m + 2 and stage A decodes the header of block m + 3. pay holds the payload of block m + 1 and hdr the
    // header of block m + 3, both loaded one step ago. The early barrier signals right after the stage stores, behind
    // the issue of the block's dpas, and the epilogue and the next block's loads hide its latency; the wait is the
    // first thing of the next step. Its last step signals nothing, since nobody waits for it.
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
        const int  nb    = K / 256;
        const bool do_a  = kWide || hi == 0;
        const bool do_a2 = kWide || hi != 0;
        if constexpr (kFeed) {
            if constexpr (!kNoBar) {
                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                xe::split_barrier<xe::split_barrier_action::signal>();
                xe::split_barrier<xe::split_barrier_action::wait>();
            } else {
                // Without any barrier the compiler hoists the shared-memory reads of a whole pair of blocks ahead of
                // their dpas and spills; a shared-memory-only fence keeps the order and costs no barrier.
                fence<fence_mask::local_barrier>();
            }
            block<odd>(t, rg, m, odd ? 1 : 0, row, [] {});
        } else {
            simd<U, 64> payn, hdrn;
            if constexpr (!kEarly) {
                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                xe::split_barrier<xe::split_barrier_action::signal>();
            }
            if constexpr (!kNoLoad) {
                if (m + 2 < nb) {
                    payn = load_pay(w, m + 2, u, cf);
                }
                if (do_a && m + 4 < nb) {
                    hdrn = load_hdr(w, m + 4, cf);
                }
            }
            xe::split_barrier<xe::split_barrier_action::wait>();
            // The stages follow the issue of the block's dpas, so they run while the systolic pipe drains and not
            // before it starts. They write only the other bank and the meta banks, never what the block reads.
            block<odd>(t, rg, m, odd ? 1 : 0, row, [&] {
                if constexpr (!kNoStage) {
                    if (m + 1 < nb) {
                        const int nbank = odd ? 0 : 1;
                        stage_b(pay, u, hi, F_BASE + nbank * F_BANK + f * F_FRAG, nbank * BANK + f * FRAG);
                    }
                    if (do_a2 && m + 2 < nb) {
                        const int bank = odd ? 1 : 0;
                        stage_a2(u, M_BASE + bank * M_BANK + f * M_FRAG, F_BASE + bank * F_BANK + f * F_FRAG);
                    }
                    if (do_a && m + 3 < nb) {
                        stage_a(hdr, m + 3, u, M_BASE + (odd ? 0 : 1) * M_BANK + f * M_FRAG);
                    }
                }
                if constexpr (!kNoLoad) {
                    if constexpr (kNoStage) {
                        // Nothing reads the loads here: fold them into one register chain so they stay.
                        pay = payn ^ pay;
                        hdr = hdrn ^ hdr;
                    } else {
                        pay = payn;
                        hdr = hdrn;
                    }
                }
                if constexpr (kEarly) {
                    if (m + 1 < nb) {
                        fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                        xe::split_barrier<xe::split_barrier_action::signal>();
                    }
                }
            });
        }
    }

    // One barrier of the prologue: what the stages wrote is visible after it.
    ESIMD_INLINE void sync() const {
        fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
        barrier();
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = it.get_local_linear_id(), grp = it.get_group_linear_id();
        const int col = grp * (Joint ? 16 : 32), row = tid * 8 * TM;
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
                block<false>(t, rg, ib, 0, row, [] {});
                block<true>(t, rg, ib + 1, 1, row, [] {});
            }
            finish(t, row, col);
            return;
        } else {
            slm_init<SLM_TOT>();
            // Thread = fragment f (16 threads each; wide: 8), nibble half hi (wide: none, a thread does both), payload
            // quad u (4 dwords of the block's 32).
            const int   f = kWide ? tid >> 3 : tid >> 4, hi = kWide ? 0 : (tid >> 3) & 1, u = tid & 7;
            const bool  do_a = kWide || hi == 0, do_a2 = kWide || hi != 0;
            const U *   w  = Joint ? (f ? wb : wa) : wa;
            const int   cf = Joint ? col : col + 16 * f;
            const Regs  rg;
            simd<U, 64> pay, hdr;
            {
                // Prologue: three steps that fill the pipeline (stage A of block 0; stage A2 of block 0 and stage A
                // of block 1; stage B of block 0, A2 of block 1 and A of block 2), then the loop starts at block 0.
                const int   m0 = M_BASE + f * M_FRAG, m1 = m0 + M_BANK, f0 = F_BASE + f * F_FRAG, f1 = f0 + F_BANK;
                simd<U, 64> pay0 = load_pay(w, 0, u, cf);
                pay              = load_pay(w, 1, u, cf);
                simd<U, 64> h0, h1, h2;
                if (do_a) {
                    h0  = load_hdr(w, 0, cf);
                    h1  = load_hdr(w, 1, cf);
                    h2  = load_hdr(w, 2, cf);
                    hdr = load_hdr(w, 3, cf);
                    stage_a(h0, 0, u, m0);
                }
                sync();
                if (do_a2) {
                    stage_a2(u, m0, f0);
                }
                if (do_a) {
                    stage_a(h1, 1, u, m1);
                }
                sync();
                stage_b(pay0, u, hi, f0, f * FRAG);
                if (do_a2) {
                    stage_a2(u, m1, f1);
                }
                if (do_a) {
                    stage_a(h2, 2, u, m0);
                }
                if constexpr (kFeed) {
                    sync();
                    stage_b(pay, u, hi, f1, BANK + f * FRAG);
                }
                if constexpr (kEarly) {
                    // The signal the first step waits for.
                    fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                    xe::split_barrier<xe::split_barrier_action::signal>();
                } else {
                    sync();
                }
            }
            simd<U, 1024> ballast;
            if constexpr (Mode == MODE_FEED_256) {
                // Live to the end: the kernel needs the 256-register file of the full kernel.
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    ballast.template select<128, 1>(128 * c) = slm_block_load<U, 128>(c * B_GROUP);
                }
            }
#pragma nounroll
            for (int ib = 0; ib < nb; ib += 2) {
                step<false>(t, rg, ib, pay, hdr, w, cf, f, u, hi, row);
                step<true>(t, rg, ib + 1, pay, hdr, w, cf, f, u, hi, row);
            }
            if constexpr (Mode == MODE_FEED_256) {
                simd<U, 128> x = ballast.template select<128, 1>(0);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    x ^= ballast.template select<128, 1>(128 * c);
                }
                t.accF[0][0] += simd<float, 128>(x);
            }
            if constexpr (kNoStage) {
                slm_block_store<U, 16>(F_BASE, pay.template select<16, 1>(0) ^ hdr.template select<16, 1>(0));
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
        sycl::nd_range<1>(size_t(groups) * mode_nt(Mode), mode_nt(Mode)),
        Gemm<Mode, Joint>{ static_cast<const U *>(wa), static_cast<const U *>(wb), a.q, a.d, out, K, N });
}

template <bool Joint>
static sycl::event
dispatch(sycl::queue & q, int mode, const void * wa, const void * wb, act a, void * out, int K, int N) {
    switch (mode) {
        case MODE_FULL:
            return run<MODE_FULL, Joint>(q, wa, wb, a, out, K, N);
        case MODE_REG:
            return run<MODE_REG, Joint>(q, wa, wb, a, out, K, N);
        case MODE_NEG:
            return run<MODE_NEG, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FEED:
            return run<MODE_FEED, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FEED_NOBAR:
            return run<MODE_FEED_NOBAR, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FEED_32R:
            return run<MODE_FEED_32R, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FEED_32R_NOBAR:
            return run<MODE_FEED_32R_NOBAR, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FEED_256:
            return run<MODE_FEED_256, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_NOLOAD:
            return run<MODE_FULL_NOLOAD, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_NOEXP:
            return run<MODE_FULL_NOEXP, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_NOSTAGE:
            return run<MODE_FULL_NOSTAGE, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_EARLY:
            return run<MODE_FULL_EARLY, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_32R:
            return run<MODE_FULL_32R, Joint>(q, wa, wb, a, out, K, N);
        case MODE_FULL_32R_EARLY:
            return run<MODE_FULL_32R_EARLY, Joint>(q, wa, wb, a, out, K, N);
    }
    throw std::runtime_error("unknown int8 mode");
}

sycl::event joint(sycl::queue & q, int mode, const void * wg, const void * wu, act a, sycl::half * mid) {
    return dispatch<true>(q, mode, wg, wu, a, mid, 6656, 19968);
}

sycl::event down(sycl::queue & q, int mode, const void * wd, act a, float * out) {
    return dispatch<false>(q, mode, wd, wd, a, out, 19968, 6656);
}

}  // namespace glimmer_int8

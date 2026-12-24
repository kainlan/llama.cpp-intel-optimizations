// 8-bit FFN product for up to 512 rows on the B70 (Battlemage G31). See q4-int8-prompt.hpp for the contract.
//
// One ESIMD kernel computes a 16-column (joint) or 32-column (down) slab of the result for all rows with a
// work-group of 16 threads that each own 32 rows. All 16 expand the weights; in the variant for fewer than 512
// rows (Cut) a thread whose 32 rows are all past the last row multiplies and stores nothing. The Q4_K
// weights of a K256 block are expanded in shared local memory to signed bytes with one scale per column and block
// (a fixed-point rule, expand below); the activation comes from the quantiser as int8 with one scale per 256
// columns. A block is a chain of eight int8 K32 dpas into int32 (exact), scaled once per block in fp32. The
// pipeline expands block m + 1 while block m is multiplied.
// This TU is compiled with -fp-model=precise (CMakeLists.txt), like the other prompt kernels.
#include "q4-int8-prompt.hpp"

#include "q4-int8-plan.hpp"
#include "xmx-compat.hpp"

#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace q4_int8_prompt {
using namespace sycl::ext::intel::esimd;
namespace mx = ggml_sycl_xmx::esimd;
namespace ex = sycl::ext::oneapi::experimental;
namespace xe = sycl::ext::intel::experimental::esimd;
using HW     = ggml_sycl_xmx::xe2;
using U      = uint32_t;
using H      = sycl::half;
// A GGML_SYCL_XMX_EMULATION build compiles these kernels too, but the backend never launches them: the 8-bit group is
// only planned after ggml_sycl_q4_prompt_device_ok, which declines there, and the ordinary path runs.
static_assert(HW::dpas_width == 16);

constexpr int ROWS = ggml_sycl_q4_int8_rows;
constexpr int K_UP = ggml_sycl_q4_int8_k_up;
constexpr int K_DN = ggml_sycl_q4_int8_k_down;

// SLM, per block and 16-output fragment: eight K32 groups of the int8 B operand [8 dwords][16 lanes] (512 B each)
// and the block's weight scale d_w (float [16]). The scales of the blocks in flight live apart, per block and
// fragment: meta0 holds what the header says (per group: the group extreme amax, the products ds = d * sc and
// dm = dmin * mn, float [8][16] each), meta1 what the expansion needs (per group the fixed-point pair a and b, each
// of the 16 columns twice as 16-bit words, and the block scale d_w). Each of the three is a ring of two banks of one
// block.
constexpr int B_GROUP = 512;
constexpr int B_SLAB  = 8 * B_GROUP;
constexpr int FRAG    = B_SLAB + 64;
constexpr int BLK_B   = 2 * FRAG;
constexpr int M_AMAX  = 0;
constexpr int M_DS    = 512;
constexpr int M_DM    = 1024;
constexpr int M_FRAG  = 1536;
constexpr int BLK_M   = 2 * M_FRAG;
constexpr int F_A     = 0;
constexpr int F_B     = 512;
constexpr int F_DW    = 1024;
constexpr int F_FRAG  = 1088;
constexpr int BLK_F   = 2 * F_FRAG;
constexpr int SLM_MAX = 128 * 1024;  // the largest shared local memory a work-group can ask for on this hardware

// Bank b of each ring (the parity of the block).
constexpr int b_off(int bank) {
    return bank * BLK_B;
}

constexpr int m_off(int bank) {
    return 2 * BLK_B + bank * BLK_M;
}

constexpr int f_off(int bank) {
    return 2 * BLK_B + 2 * BLK_M + bank * BLK_F;
}

constexpr int SLM_TOTAL = 2 * BLK_B + 2 * BLK_M + 2 * BLK_F;
static_assert(SLM_TOTAL <= SLM_MAX, "the ring does not fit in shared local memory");

constexpr int TJ = 2;  // 16-output fragments per thread
constexpr int TM = 4;  // fragments of 8 rows per thread: 32 rows, 16 threads per work-group
constexpr int NT = ROWS / (8 * TM);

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

// Cut is the variant for fewer than ROWS rows; the full one reads no row count.
template <bool Joint, bool Cut> struct Gemm {
    const U *      wa, *wb;
    const int8_t * aq;
    const float *  da;
    void *         out;
    int            K, N, rows;

    // The height of the activation and output surfaces, less one.
    ESIMD_INLINE int height() const {
        if constexpr (Cut) {
            return rows - 1;
        } else {
            return ROWS - 1;
        }
    }

    // Whether the 32 rows of a thread from `row` on hold a row of the batch.
    ESIMD_INLINE bool has_rows(int row) const {
        if constexpr (Cut) {
            return row < rows;
        } else {
            return true;
        }
    }

    ESIMD_INLINE simd<U, 64> load_pay(const U * w, int ib, int u, int col) const {
        const int pitch = 144 * (K / 256) - 1;
        return mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36 + 4 + 4 * u, col);
    }

    ESIMD_INLINE simd<U, 64> load_hdr(const U * w, int ib, int col) const {
        const int pitch = 144 * (K / 256) - 1;
        return mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch, N - 1, pitch, ib * 36, col);
    }

    // Group u of the header of 16 columns (dwords: d and dmin, scale bytes 0..3, 4..7, 8..11 of the 12).
    ESIMD_INLINE GroupScale decode(simd<U, 64> hdr, int u) const {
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
        GroupScale g;
        g.ds               = d * simd<float, 16>(sc);
        g.dm               = dmin * simd<float, 16>(mn);
        simd<float, 16> hi = abs(15.f * g.ds - g.dm), lo = abs(g.dm);
        g.amax = hi;
        g.amax.merge(lo, lo > hi);
        return g;
    }

    // Stage A: publish the scale products and the group extreme of group u.
    ESIMD_INLINE void stage_a(simd<U, 64> hdr, int u, int mbase) const {
        GroupScale g = decode(hdr, u);
        slm_block_store<float, 16>(mbase + M_AMAX + 64 * u, g.amax);
        slm_block_store<float, 16>(mbase + M_DS + 64 * u, g.ds);
        slm_block_store<float, 16>(mbase + M_DM + 64 * u, g.dm);
    }

    // Stage A2, one step after stage A of the same block: the block extreme, then the fixed-point pair of group u
    // (and d_w, from thread 0), published for the expansion.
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

    // Stage B: expand nibble half Hi of payload quad u into the slab of group G = 2 (u / 2) + Hi; thread 0 also moves
    // d_w beside the slab, where the block reads it (the pair buffer is reused two steps later).
    template <int Hi> ESIMD_INLINE void stage_b_half(simd<U, 64> pay, int u, int fbase, int bbase) const {
        const int     G = 2 * (u >> 1) + Hi;
        simd<W16, 32> a = slm_block_load<W16, 32>(fbase + F_A + 64 * G);
        simd<W16, 32> b = slm_block_load<W16, 32>(fbase + F_B + 64 * G);
        slm_block_store<U, 64>(bbase + G * B_GROUP + (u & 1) * 256, expand<Hi>(pay, a, b));
        if (Hi == 0 && u == 0) {
            slm_block_store<float, 16>(bbase + B_SLAB, slm_block_load<float, 16>(fbase + F_DW));
        }
    }

    // Every thread expands both nibble halves of its quad.
    ESIMD_INLINE void stage_b(simd<U, 64> pay, int u, int fbase, int bbase) const {
        stage_b_half<0>(pay, u, fbase, bbase);
        stage_b_half<1>(pay, u, fbase, bbase);
    }

    struct Tile {
        AccF accF[TM][TJ];
    };

    // One K256 block: a chain of eight int8 K32 dpas into int32 per (row, fragment) tile, then one conversion and one
    // scaled add per block: acc += float(chain) * d_a[row] * d_w[column]. between() runs after the last dpas is
    // issued and before the first read of a chain result: the work behind the systolic pipe's drain.
    template <class Between> ESIMD_INLINE void block(Tile & t, int ib, int bbase, int row, Between && between) const {
        if (!has_rows(row)) {
            between();
            return;
        }
        simd<float, 16> dw[TJ];
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            dw[j] = slm_block_load<float, 16>(bbase + j * FRAG + B_SLAB);
        }
        const float *                         dp = da + ib * ROWS + row;
        simd<float, 8 * TM>                   dv = block_load<float, 8 * TM>(dp);
        AccI                                  p[TM][TJ];
        // One payload per 16 rows for the whole block: each load only moves x, and one message brings two K32 groups.
        xe::config_2d_mem_access<U, 8, 16, 2> ca(reinterpret_cast<const U *>(aq), K - 1, height(), K - 1, 0, row);
        xe::config_2d_mem_access<U, 8, 16, 2> cb(reinterpret_cast<const U *>(aq), K - 1, height(), K - 1, 0, row + 16);
#pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            ca.set_x(ib * 64 + 16 * gp);
            simd<U, 256> raw[TM / 2];
            raw[0] = xe::lsc_load_2d<U, 8, 16, 2, false, false>(ca);
            cb.set_x(ib * 64 + 16 * gp);
            raw[1] = xe::lsc_load_2d<U, 8, 16, 2, false, false>(cb);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                const int    g = 2 * gp + gg;
                simd<U, 128> bv[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    bv[j] = slm_block_load<U, 128>(bbase + j * FRAG + g * B_GROUP);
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

    // Step of block m, whose bank is cb (the parity of m). The pipeline: while block m is multiplied, stage B expands
    // block m + 1, stage A2 prepares the pair of m + 2 and stage A decodes the header of m + 3. pay holds the payload
    // of block m + 1 and hdr the header of block m + 3, both loaded one step ago. The barrier is the early kind: the
    // step waits first (nothing else waits in the loop) and signals right after its stage stores, behind the issue of
    // the block's dpas; its last read of the bank the next step overwrites is done by then. The last block signals
    // nothing, since nobody waits for it.
    ESIMD_INLINE void step(Tile &        t,
                           int           m,
                           int           cb,
                           simd<U, 64> & pay,
                           simd<U, 64> & hdr,
                           const U *     w,
                           int           cf,
                           int           f,
                           int           u,
                           int           row) const {
        const int   nb = K / 256;
        simd<U, 64> payn, hdrn;
        if (m + 2 < nb) {
            payn = load_pay(w, m + 2, u, cf);
        }
        if (m + 4 < nb) {
            hdrn = load_hdr(w, m + 4, cf);
        }
        xe::split_barrier<xe::split_barrier_action::wait>();
        // The stages follow the issue of the block's dpas, so they run while the systolic pipe drains and not before
        // it starts. They write only the other bank of the B slabs and the pairs (and meta0 for blocks no reader
        // reads yet), never what the block reads.
        block(t, m, b_off(cb), row, [&] {
            const int ob = cb ^ 1;
            if (m + 1 < nb) {
                stage_b(pay, u, f_off(ob) + f * F_FRAG, b_off(ob) + f * FRAG);
            }
            if (m + 2 < nb) {
                stage_a2(u, m_off(cb) + f * M_FRAG, f_off(cb) + f * F_FRAG);
            }
            if (m + 3 < nb) {
                stage_a(hdr, u, m_off(ob) + f * M_FRAG);
            }
            pay = payn;
            hdr = hdrn;
            if (m + 1 < nb) {
                fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
                xe::split_barrier<xe::split_barrier_action::signal>();
            }
        });
    }

    // One barrier of the prologue: what the stages wrote is visible after it.
    ESIMD_INLINE void sync() const {
        fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
        barrier();
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int tid = it.get_local_linear_id(), grp = it.get_group_linear_id();
        const int col = grp * (Joint ? 16 : 32), row = tid * 8 * TM;
        const int nb = K / 256;  // a multiple of 2 (K is a multiple of 512)

        Tile t;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                t.accF[i][j] = 0.f;
            }
        }
        slm_init<SLM_TOTAL>();
        // Thread = fragment f (8 threads each), payload quad u (4 dwords of the block's 32).
        const int   f = tid >> 3, u = tid & 7;
        const U *   w  = Joint ? (f ? wb : wa) : wa;
        const int   cf = Joint ? col : col + 16 * f;
        simd<U, 64> pay, hdr;
        {
            // Prologue: three phases that fill the pipeline (stage A of block 0; stage A2 of 0 and stage A of 1; stage
            // B of 0, A2 of 1 and A of 2), one barrier between them, then the loop starts at block 0.
            stage_a(load_hdr(w, 0, cf), u, m_off(0) + f * M_FRAG);
            sync();
            stage_a2(u, m_off(0) + f * M_FRAG, f_off(0) + f * F_FRAG);
            stage_a(load_hdr(w, 1, cf), u, m_off(1) + f * M_FRAG);
            sync();
            stage_b(load_pay(w, 0, u, cf), u, f_off(0) + f * F_FRAG, b_off(0) + f * FRAG);
            stage_a2(u, m_off(1) + f * M_FRAG, f_off(1) + f * F_FRAG);
            stage_a(load_hdr(w, 2, cf), u, m_off(0) + f * M_FRAG);
            pay = load_pay(w, 1, u, cf);
            hdr = load_hdr(w, 3, cf);
            // The signal the first step waits for.
            fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
            xe::split_barrier<xe::split_barrier_action::signal>();
        }
#pragma nounroll
        for (int ib = 0; ib < nb; ib += 2) {
            step(t, ib, 0, pay, hdr, w, cf, f, u, row);
            step(t, ib + 1, 1, pay, hdr, w, cf, f, u, row);
        }
        if (has_rows(row)) {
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
                store_2d<H, 16, 8>(static_cast<H *>(out), 2 * N - 1, height(), 2 * N - 1, col, row + 8 * i,
                                   simd<H, 128>(value));
            }
        } else {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    store_2d<float, 16, 8>(static_cast<float *>(out), 4 * N - 1, height(), 4 * N - 1, col + 16 * j,
                                           row + 8 * i, t.accF[i][j]);
                }
            }
        }
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// Rows of a batch rounded up to the 32 a thread of Gemm reads d for.
constexpr int d_rows(int rows) {
    return (rows + 31) & ~31;
}

// One work-item per (256-column block, row). The variant for fewer than ROWS rows (Cut) runs to d_rows(rows), and
// past the last row it writes the d of 0 and reads and writes nothing else.
template <bool Cut> struct Quantize {
    const H * a;
    int8_t *  q;
    float *   d;
    int       K, rows;

    void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
        int blk, row;
        if constexpr (Cut) {
            const int span = d_rows(rows);
            blk            = id[0] / span;
            row            = id[0] % span;
            if (row >= rows) {
                d[size_t(blk) * ROWS + row] = 0.f;
                return;
            }
        } else {
            blk = id[0] / ROWS;
            row = id[0] % ROWS;
        }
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

template <bool Joint, bool Cut>
static sycl::event launch(sycl::queue &  q,
                          const void *   wa,
                          const void *   wb,
                          const int8_t * aq,
                          const float *  da,
                          void *         out,
                          int            K,
                          int            N,
                          int            rows) {
    const int groups = Joint ? N / 16 : N / 32;
    return q.parallel_for(
        sycl::nd_range<1>(size_t(groups) * NT, NT),
        Gemm<Joint, Cut>{ static_cast<const U *>(wa), static_cast<const U *>(wb), aq, da, out, K, N, rows });
}

template <bool Joint>
static sycl::event run(sycl::queue &  q,
                       const void *   wa,
                       const void *   wb,
                       const int8_t * aq,
                       const float *  da,
                       void *         out,
                       int            K,
                       int            N,
                       int            rows) {
    return rows == ROWS ? launch<Joint, false>(q, wa, wb, aq, da, out, K, N, rows) :
                          launch<Joint, true>(q, wa, wb, aq, da, out, K, N, rows);
}

template <bool Cut>
static sycl::event quantize(sycl::queue & q, const sycl::half * from, int k, int8_t * q_out, float * d_out, int rows) {
    return q.parallel_for(sycl::range<1>(size_t(k / 256) * (Cut ? d_rows(rows) : ROWS)),
                          Quantize<Cut>{ from, q_out, d_out, k, rows });
}

}  // namespace q4_int8_prompt

sycl::event ggml_sycl_q4_int8_quantize(sycl::queue &      q,
                                       const sycl::half * from,
                                       int                k,
                                       int8_t *           q_out,
                                       float *            d_out,
                                       int                rows) {
    return rows == q4_int8_prompt::ROWS ? q4_int8_prompt::quantize<false>(q, from, k, q_out, d_out, rows) :
                                          q4_int8_prompt::quantize<true>(q, from, k, q_out, d_out, rows);
}

sycl::event ggml_sycl_q4_int8_joint(sycl::queue &  q,
                                    const void *   wg,
                                    const void *   wu,
                                    const int8_t * a_q,
                                    const float *  a_d,
                                    sycl::half *   mid,
                                    int            rows) {
    return q4_int8_prompt::run<true>(q, wg, wu, a_q, a_d, mid, q4_int8_prompt::K_UP, q4_int8_prompt::K_DN, rows);
}

sycl::event ggml_sycl_q4_int8_down(sycl::queue &  q,
                                   const void *   wd,
                                   const int8_t * a_q,
                                   const float *  a_d,
                                   float *        out,
                                   int            rows) {
    return q4_int8_prompt::run<false>(q, wd, wd, a_q, a_d, out, q4_int8_prompt::K_DN, q4_int8_prompt::K_UP, rows);
}

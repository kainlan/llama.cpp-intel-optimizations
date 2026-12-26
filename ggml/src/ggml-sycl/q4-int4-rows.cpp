// Q4_K int4 few-row product. See q4-int4-rows.hpp for the contract.
//
// The rounding is two plain SYCL kernels: the largest magnitude of every 256-block, then per block the row scale
// (amax / 127 as fp16, at least 2^-24, as qat_quantization_spec.json stores it), the int8 values and their sum. The
// product is one ESIMD kernel: a thread owns 16 outputs and a run of chunks of K, reads the weight's blocks with 2D
// loads and the int8 activations of up to 64 rows, multiplies with dpas.8x8 into int32 (exact per block), scales per
// block in fp32 and leaves each chunk's sum in shared local memory, where part 0 adds them in order.
// This TU is compiled with -fp-model=precise (CMakeLists.txt), like the other prompt kernels.
#include "q4-int4-rows.hpp"

#include "q4-int4-tile.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace ggml_sycl_q4_int4 {

namespace esimd = sycl::ext::intel::esimd;
namespace xe    = sycl::ext::intel::experimental::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;
namespace ex    = sycl::ext::oneapi::experimental;
using U         = uint32_t;

static sycl::event round_max(sycl::queue & q, const float * x, float * bmax, int rows, int k) {
    const int kb = k / QK;
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kb * 16, 16),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                              const auto    sg   = it.get_sub_group();
                              const int     unit = (int) it.get_group(0);
                              const int     lane = (int) sg.get_local_linear_id();
                              const float * p    = x + size_t(unit / kb) * k + size_t(unit % kb) * QK;
                              float         m    = 0.f;
                              for (int j = 0; j < QK / 16; ++j) {
                                  m = sycl::fmax(m, sycl::fabs(p[j * 16 + lane]));
                              }
                              m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                              if (lane == 0) {
                                  bmax[unit] = m;
                              }
                          });
}

static sycl::event round_quantize(sycl::queue & q,
                                  const float * x,
                                  const float * bmax,
                                  int8_t *      aq,
                                  float *       sa,
                                  float *       sum,
                                  int           rows,
                                  int           k) {
    const int kb = k / QK, mr = 8 * ggml_sycl_q4_int4_groups(rows);
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kb * 16, 16),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                              const auto sg   = it.get_sub_group();
                              const int  unit = (int) it.get_group(0);
                              const int  lane = (int) sg.get_local_linear_id();
                              const int  row = unit / kb, ib = unit % kb;
                              float      amax = 0.f;
                              for (int i = lane; i < kb; i += 16) {
                                  amax = sycl::fmax(amax, bmax[row * kb + i]);
                              }
                              amax             = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                              const float  s   = ggml_sycl_q4_int4_row_scale(amax);
                              const size_t at  = size_t(row) * k + size_t(ib) * QK;
                              int          acc = 0;
                              for (int j = 0; j < QK / 16; ++j) {
                                  const float v = sycl::clamp(sycl::rint(x[at + j * 16 + lane] / s), -127.f, 127.f);
                                  aq[at + j * 16 + lane] = (int8_t) v;
                                  acc += (int) v;
                              }
                              acc = sycl::reduce_over_group(sg, acc, sycl::plus<int>());
                              if (lane == 0) {
                                  sum[ib * mr + row] = (float) acc;
                                  if (ib == 0) {
                                      sa[row] = s;
                                  }
                              }
                          });
}

// The device Ops of tile_program (tests/test-sycl-q4-int4.cpp has the host form of the same operations).
struct esimd_ops {
    const U *     w;    // weight blocks [n][k / 256]
    const U *     aq;   // int8 activations [m][k]
    const float * sum;  // [k / 256][mr]
    const float * sa;   // [mr]
    float *       out;  // [m][n]
    int           k, n, m, mr, col, ahead;

    struct Block {
        esimd::simd<U, 64> hdr;
        esimd::simd<U, 64> pay[8];
    };

    struct Scale {
        esimd::simd<float, 16> s, mm;
    };

    using Nib   = esimd::simd<U, 128>;
    using ATile = esimd::simd<U, 128>;
    using Acc   = esimd::simd<int, 128>;
    using Sum   = esimd::simd<float, 8>;
    using F     = esimd::simd<float, 128>;

    static constexpr auto L1 = xe::cache_hint::uncached;
    static constexpr auto L2 = xe::cache_hint::cached;

    ESIMD_INLINE int blocks() const { return k / QK; }

    ESIMD_INLINE unsigned pitch() const { return 4u * BLOCK_DW * (unsigned) blocks(); }

    ESIMD_INLINE void load(Block & b, int ib) const {
        const unsigned p = pitch();
        const int      x = ib * BLOCK_DW;
        // Transposed loads of 4 dwords x 16 rows, the shape the Q4_K prompt kernels run on this card.
        b.hdr            = xe::lsc_load_2d<U, 4, 16, 1, true, false, L1, L2>(w, p - 1, n - 1, p - 1, x, col);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            b.pay[u] = xe::lsc_load_2d<U, 4, 16, 1, true, false, L1, L2>(w, p - 1, n - 1, p - 1, x + 4 + 4 * u, col);
        }
    }

    ESIMD_INLINE void fetch_ahead(int ib, int limit) const {
        if (ahead <= 0 || ib + ahead >= limit) {
            return;
        }
        const unsigned p = pitch();
        const int      x = (ib + ahead) * BLOCK_DW;
        xe::lsc_prefetch_2d<U, 16, 16, 1, L1, L2>(w, p - 1, n - 1, p - 1, x, col);
        xe::lsc_prefetch_2d<U, 16, 16, 1, L1, L2>(w, p - 1, n - 1, p - 1, x + 16, col);
        xe::lsc_prefetch_2d<U, 4, 16, 1, L1, L2>(w, p - 1, n - 1, p - 1, x + 32, col);
    }

    ESIMD_INLINE void nibbles(const Block & b, int c, Nib & lo, Nib & hi) const {
        Nib words;
        words.template select<64, 1>(0)  = b.pay[2 * c];
        words.template select<64, 1>(64) = b.pay[2 * c + 1];
        lo                               = words & U(0x0f0f0f0f);
        hi                               = (words >> U(4)) & U(0x0f0f0f0f);
    }

    // Two blocks of 8 dwords x 8 rows; rows behind the last read zero.
    ESIMD_INLINE void load_a(ATile & a, int ib, int c, int g) const {
        a = xe::lsc_load_2d<U, 8, 8, 2>(aq, k - 1, m - 1, k - 1, ib * (QK / 4) + 16 * c, 8 * g);
    }

    template <int Half> ESIMD_INLINE void dpas(Acc & acc, const Nib & b, const ATile & a, bool first) const {
        // Copies: the views of a const vector do not exist.
        Nib                      bn = b;
        ATile                    an = a;
        esimd::simd<int8_t, 512> bv = bn.template bit_cast_view<int8_t>();
        esimd::simd<int8_t, 256> av = an.template select<64, 1>(64 * Half).template bit_cast_view<int8_t>();
        if (first) {
            acc = xmx::dpas<8, 8, int, int8_t, int8_t>(bv, av);
        } else {
            acc = xmx::dpas<8, 8, int, int>(acc, bv, av);
        }
    }

    ESIMD_INLINE void scales(const Block & b, Scale & s) const {
        esimd::simd<U, 64>     hdr  = b.hdr;
        esimd::simd<U, 16>     dm   = hdr.template select<16, 1>(0);
        esimd::simd<U, 16>     sc   = hdr.template select<16, 1>(16);
        esimd::simd<U, 16>     mn   = hdr.template select<16, 1>(32);
        auto                   hv   = dm.template bit_cast_view<sycl::half>();
        esimd::simd<float, 16> d    = hv.template select<16, 2>(0);
        esimd::simd<float, 16> dmin = hv.template select<16, 2>(1);
        s.s                         = d * esimd::simd<float, 16>(sc & U(63));
        s.mm                        = dmin * esimd::simd<float, 16>(mn & U(63));
    }

    ESIMD_INLINE void load_sum(Sum & s, int ib, int g) const {
        s = esimd::block_load<float, 8>(sum + size_t(ib) * mr + 8 * g);
    }

    ESIMD_INLINE void zero(F & f) const { f = 0.f; }

    ESIMD_INLINE void add(F & f, const Acc & acc, const Scale & s, const Sum & sm) const {
        const F fa    = F(acc);
        const F s8    = s.s.template replicate<8>();
        const F m8    = esimd::simd<float, 16>(-s.mm).template replicate<8>();
        const F sum16 = sm.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        f             = xe::fma(fa, s8, f);
        f             = xe::fma(sum16, m8, f);
    }

    ESIMD_INLINE unsigned slm_at(int chunk, int g, int G) const { return (unsigned) (chunk * G + g) * 512u; }

    ESIMD_INLINE void put(int chunk, int g, int G, const F & f) const {
        esimd::slm_block_store<float, 128>(slm_at(chunk, g, G), f);
    }

    ESIMD_INLINE void barrier() const {
        esimd::fence<esimd::fence_mask::global_coherent_fence | esimd::fence_mask::local_barrier>();
        esimd::barrier();
    }

    ESIMD_INLINE void get(F & f, int chunk, int g, int G) const {
        f = esimd::slm_block_load<float, 128>(slm_at(chunk, g, G));
    }

    ESIMD_INLINE void add_chunk(F & f, int chunk, int g, int G) const {
        f += esimd::slm_block_load<float, 128>(slm_at(chunk, g, G));
    }

    ESIMD_INLINE void store(const F & f, int g) const {
        esimd::simd<float, 8> r = esimd::block_load<float, 8>(sa + 8 * g);
        const F               v = f * F(r.template replicate_vs_w_hs<8, 1, 16, 0>(0));
        const unsigned        p = 4u * (unsigned) n;
        xe::lsc_store_2d<float, 16, 8>(out, p - 1, m - 1, p - 1, col, 8 * g, v);
    }
};

// G groups of 8 rows. The work-group is the parts of one tile of 16 outputs.
template <int G> struct gemm {
    esimd_ops ops;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<ggml_sycl_q4_int4_chunks_max * G * 512>();
        esimd_ops o = ops;
        o.col       = 16 * (int) it.get_group(0);
        tile_run<G, double_buffered(G)>(o, (int) it.get_local_id(0), (int) it.get_local_range(0));
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

template <int G> static sycl::event launch(sycl::queue & q, const esimd_ops & o, int parts) {
    return q.parallel_for(sycl::nd_range<1>(size_t(o.n / 16) * parts, parts), gemm<G>{ o });
}

}  // namespace ggml_sycl_q4_int4

sycl::event ggml_sycl_q4_int4_round(sycl::queue & q, const float * x, int k, int rows, void * scratch) {
    using namespace ggml_sycl_q4_int4;
    const ggml_sycl_q4_int4_scratch at   = ggml_sycl_q4_int4_scratch_layout(k, rows);
    auto *                          base = static_cast<uint8_t *>(scratch);
    auto *                          aq   = reinterpret_cast<int8_t *>(base);
    auto *                          sa   = reinterpret_cast<float *>(base + at.sa);
    auto *                          sum  = reinterpret_cast<float *>(base + at.sum);
    auto *                          bmax = reinterpret_cast<float *>(base + at.block_max);
    round_max(q, x, bmax, rows, k);
    return round_quantize(q, x, bmax, aq, sa, sum, rows, k);
}

sycl::event
ggml_sycl_q4_int4_product(sycl::queue & q, const void * w, const void * scratch, float * out, int k, int n, int rows) {
    using namespace ggml_sycl_q4_int4;
    const ggml_sycl_q4_int4_scratch at    = ggml_sycl_q4_int4_scratch_layout(k, rows);
    const ggml_sycl_q4_int4_split   split = ggml_sycl_q4_int4_pick_split(k, n, rows);
    const auto *                    base  = static_cast<const uint8_t *>(scratch);
    const esimd_ops                 o{ static_cast<const U *>(w),
                       reinterpret_cast<const U *>(base),
                       reinterpret_cast<const float *>(base + at.sum),
                       reinterpret_cast<const float *>(base + at.sa),
                       out,
                       k,
                       n,
                       rows,
                       8 * ggml_sycl_q4_int4_groups(rows),
                       0,
                       split.prefetch };
    switch (ggml_sycl_q4_int4_groups(rows)) {
        case 1:
            return launch<1>(q, o, split.parts);
        case 2:
            return launch<2>(q, o, split.parts);
        case 3:
            return launch<3>(q, o, split.parts);
        case 4:
            return launch<4>(q, o, split.parts);
        case 5:
            return launch<5>(q, o, split.parts);
        case 6:
            return launch<6>(q, o, split.parts);
        case 7:
            return launch<7>(q, o, split.parts);
        default:
            return launch<8>(q, o, split.parts);
    }
}

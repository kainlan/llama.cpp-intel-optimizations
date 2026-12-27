// Few-row probe: one MUL_MAT of a Q4_K weight with one scale per 256 columns (stored AOS, as in the GGUF, unchanged)
// with 2 to 64 rows of F32 activations on the B70, in the integer form of int4-math.hpp. A probe, not a backend: no
// dispatch uses it. Build with build.sh. It times the activation rounding (two plain SYCL kernels) and the ESIMD
// product, checks both against the CPU reference bit for bit, and sums an estimate for Muse Glimmer 1.5 30B.
//
//   int4-rows [--rows 2,4,8,12,16,24] [--shape KxN]... [--reps 7] [--split 0] [--prefetch 0] [--check sample|all|none]
//
// --split: parts of K, one thread each, per 16 outputs (1..16; 0 picks). --prefetch D: blocks fetched ahead into L2.
// On a device without ESIMD (opencl:cpu) only the activation rounding runs and is compared.
//
//   int4-rows --walk <GiB> [--shape KxN]... [--reps 7] [--split 0] [--prefetch d] [--sweep] [--joint]
//
// Walk mode: the memory rate of the product when no cache holds the weight. Per shape and at 8 and 16 rows, one launch
// over each of many copies of one weight at different addresses, at least <GiB> of them. At one split and prefetch (the
// backend's rule unless given) it times up to three kernels: `lib`, libggml-sycl-prompt's own, when the build has it;
// `tree`, the backend's thread program (q4-int4-tile.hpp) compiled from this tree; `probe`, this probe's program, which
// keeps one activation scale per row. The first outputs of `lib` and `tree`, which have one scale per 256 columns, are
// compared with a CPU reference bit for bit. --sweep: `tree` and `probe` over split and prefetch. --joint: the products
// of one activation as one launch against one launch each (`tree`), outputs compared bit for bit.
#include "ggml-sycl/q4-int4-plan.hpp"
#include "ggml-sycl/q4-int4-tile.hpp"
#include "int4-ref.hpp"
#include "int4-tile.hpp"

#include <chrono>
#include <map>
#include <string>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#ifdef PROBE_BACKEND_KERNELS
#    include "ggml-sycl/q4-int4-rows.hpp"
#endif

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xe    = sycl::ext::intel::experimental::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;
namespace ex    = sycl::ext::oneapi::experimental;
using U         = uint32_t;

// The device Ops of int4::tile_program (int4-tile-host.hpp is the host form of the same operations).
struct esimd_ops {
    const U *     w;    // weight blocks [N][K / 256]
    const U *     aq;   // int8 activations [M][K]
    const float * sum;  // [K / 256][MR]
    const float * sa;   // [MR]
    float *       out;  // [M][N]
    int           K, N, M, MR, col, ahead;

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

    ESIMD_INLINE int blocks() const { return K / int4::QK; }

    ESIMD_INLINE unsigned pitch() const { return 4u * int4::BLOCK_DW * (unsigned) blocks(); }

    ESIMD_INLINE void load(Block & b, int ib) const {
        const unsigned p = pitch();
        const int      x = ib * int4::BLOCK_DW;
        // Transposed loads of 4 dwords x 16 rows, the shape the Q4_K prompt kernels run on this card.
        b.hdr            = xe::lsc_load_2d<U, 4, 16, 1, true, false, L1, L2>(w, p - 1, N - 1, p - 1, x, col);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            b.pay[u] = xe::lsc_load_2d<U, 4, 16, 1, true, false, L1, L2>(w, p - 1, N - 1, p - 1, x + 4 + 4 * u, col);
        }
    }

    ESIMD_INLINE void prefetch(int ib, int limit) const {
        if (ahead <= 0 || ib + ahead >= limit) {
            return;
        }
        const unsigned p = pitch();
        const int      x = (ib + ahead) * int4::BLOCK_DW;
        xe::lsc_prefetch_2d<U, 16, 16, 1, L1, L2>(w, p - 1, N - 1, p - 1, x, col);
        xe::lsc_prefetch_2d<U, 16, 16, 1, L1, L2>(w, p - 1, N - 1, p - 1, x + 16, col);
        xe::lsc_prefetch_2d<U, 4, 16, 1, L1, L2>(w, p - 1, N - 1, p - 1, x + 32, col);
    }

    ESIMD_INLINE void nibbles(const Block & b, int c, Nib & lo, Nib & hi) const {
        Nib words;
        words.template select<64, 1>(0)  = b.pay[2 * c];
        words.template select<64, 1>(64) = b.pay[2 * c + 1];
        lo                               = words & U(0x0f0f0f0f);
        hi                               = (words >> U(4)) & U(0x0f0f0f0f);
    }

    ESIMD_INLINE void load_a(ATile & a, int ib, int c, int g) const {
        a = xe::lsc_load_2d<U, 8, 8, 2>(aq, K - 1, M - 1, K - 1, ib * (int4::QK / 4) + 16 * c, 8 * g);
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
        s = esimd::block_load<float, 8>(sum + size_t(ib) * MR + 8 * g);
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

    ESIMD_INLINE void put(int part, int g, int G, const F & f) const {
        esimd::slm_block_store<float, 128>((part * G + g) * 512, f);
    }

    ESIMD_INLINE void barrier() const {
        esimd::fence<esimd::fence_mask::global_coherent_fence | esimd::fence_mask::local_barrier>();
        esimd::barrier();
    }

    ESIMD_INLINE void add_part(F & f, int p, int g, int G) const {
        f += esimd::slm_block_load<float, 128>((p * G + g) * 512);
    }

    // The names the backend's program (q4-int4-tile.hpp) uses for the same operations, and its reload of a chunk.
    ESIMD_INLINE void fetch_ahead(int ib, int limit) const { prefetch(ib, limit); }

    ESIMD_INLINE void get(F & f, int chunk, int g, int G) const {
        f = esimd::slm_block_load<float, 128>((chunk * G + g) * 512);
    }

    ESIMD_INLINE void add_chunk(F & f, int chunk, int g, int G) const { add_part(f, chunk, g, G); }

    ESIMD_INLINE void store(const F & f, int g) const {
        esimd::simd<float, 8> r = esimd::block_load<float, 8>(sa + 8 * g);
        const F               v = f * F(r.template replicate_vs_w_hs<8, 1, 16, 0>(0));
        const unsigned        p = 4u * (unsigned) N;
        xe::lsc_store_2d<float, 16, 8>(out, p - 1, M - 1, p - 1, col, 8 * g, v);
    }
};

// G groups of 8 rows; PMAX bounds the parts of K, whose partial sums meet in shared local memory.
template <int G, int PMAX> struct gemm {
    esimd_ops ops;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (PMAX > 1) {
            esimd::slm_init<PMAX * G * 512>();
        }
        esimd_ops o = ops;
        o.col       = 16 * (int) it.get_group(0);
        int4::tile_run<G, int4::double_buffered(G)>(o, (int) it.get_local_id(0), (int) it.get_local_range(0));
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

template <int G> sycl::event launch_g(sycl::queue & q, const esimd_ops & o, int parts) {
    const sycl::nd_range<1> range(size_t(o.N / 16) * parts, parts);
    if (parts == 1) {
        return q.parallel_for(range, gemm<G, 1>{ o });
    }
    if (parts <= 4) {
        return q.parallel_for(range, gemm<G, 4>{ o });
    }
    return q.parallel_for(range, gemm<G, 16>{ o });
}

sycl::event launch(sycl::queue & q, const esimd_ops & o, int parts) {
    switch (int4::row_groups(o.M)) {
        case 1:
            return launch_g<1>(q, o, parts);
        case 2:
            return launch_g<2>(q, o, parts);
        case 3:
            return launch_g<3>(q, o, parts);
        case 4:
            return launch_g<4>(q, o, parts);
        case 5:
            return launch_g<5>(q, o, parts);
        case 6:
            return launch_g<6>(q, o, parts);
        case 7:
            return launch_g<7>(q, o, parts);
        default:
            return launch_g<8>(q, o, parts);
    }
}

// The operations of the backend's program over esimd_ops: one activation scale per 256 columns (block_activations,
// int4-ref.hpp), so a block's side data is the sums and then the scales of its 8 rows, the scale is taken into the
// accumulate step and the store has none.
struct esimd_tree_ops : esimd_ops {
    const float * side;  // [K / 256][G][16]

    using Side = esimd::simd<float, 16>;

    ESIMD_INLINE void load_side(Side & s, int ib, int g) const {
        s = esimd::block_load<float, 16>(side + (size_t(ib) * (MR / 8) + g) * 16);
    }

    ESIMD_INLINE void add(F & f, const Acc & acc, const Scale & s, const Side & sm) const {
        const F fa   = F(acc);
        const F s8   = s.s.template replicate<8>();
        const F m8   = esimd::simd<float, 16>(-s.mm).template replicate<8>();
        const F sum8 = sm.template replicate_vs_w_hs<8, 1, 16, 0>(0);  // the sum of each row, over its 16 outputs
        const F sx8  = sm.template replicate_vs_w_hs<8, 1, 16, 0>(8);  // and its scale
        F       u    = sum8 * m8;
        u            = xe::fma(fa, s8, u);
        f            = xe::fma(u, sx8, f);
    }

    ESIMD_INLINE void store(const F & f, int g) const {
        const unsigned p = 4u * (unsigned) N;
        F              v = f;
        xe::lsc_store_2d<float, 16, 8>(out, p - 1, M - 1, p - 1, col, 8 * g, v);
    }
};

// The backend's thread program over this probe's operations. It sums by chunk, so no bit depends on the split.
template <int G> struct chunk_gemm {
    esimd_tree_ops ops;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<ggml_sycl_q4_int4_chunks_max * G * 512>();
        esimd_tree_ops o = ops;
        o.col            = 16 * (int) it.get_group(0);
        ggml_sycl_q4_int4::tile_run<G, ggml_sycl_q4_int4::double_buffered(G)>(o, (int) it.get_local_id(0),
                                                                              (int) it.get_local_range(0));
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The products of one activation in one launch: the tiles of member 0, then of member 1, and so on. A tile is computed
// as in chunk_gemm.
constexpr int JOINT_MAX = 4;

template <int G> struct joint_gemm {
    esimd_tree_ops ops;  // the activations; a member gives the weight, the output and N
    const U *      w[JOINT_MAX];
    float *        out[JOINT_MAX];
    int            n[JOINT_MAX];
    int            first[JOINT_MAX + 1];  // the first tile of each member, then the number of tiles

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<ggml_sycl_q4_int4_chunks_max * G * 512>();
        const int      tile = (int) it.get_group(0);
        esimd_tree_ops o    = ops;
        // Constant indices only: a member picked by a variable index puts the arrays into scratch.
#pragma unroll
        for (int j = 0; j < JOINT_MAX; ++j) {
            if (tile >= first[j] && tile < first[j + 1]) {
                o.w   = w[j];
                o.out = out[j];
                o.N   = n[j];
                o.col = 16 * (tile - first[j]);
            }
        }
        ggml_sycl_q4_int4::tile_run<G, ggml_sycl_q4_int4::double_buffered(G)>(o, (int) it.get_local_id(0),
                                                                              (int) it.get_local_range(0));
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

sycl::event launch_chunk(sycl::queue & q, const esimd_tree_ops & o, int parts) {
    const sycl::nd_range<1> range(size_t(o.N / 16) * parts, parts);
    return o.M <= 8 ? q.parallel_for(range, chunk_gemm<1>{ o }) : q.parallel_for(range, chunk_gemm<2>{ o });
}

// The activation rounding: the largest magnitude of every 256-block, then per block the row scale, the int8 values and
// their sum. Plain SYCL, one sub-group per block.
sycl::event round_max(sycl::queue & q, const float * x, float * bmax, int M, int K) {
    const int KB = K / int4::QK;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * KB * 16, 16),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                              const auto    sg   = it.get_sub_group();
                              const int     unit = (int) it.get_group(0);
                              const int     lane = (int) sg.get_local_linear_id();
                              const float * p    = x + size_t(unit / KB) * K + size_t(unit % KB) * int4::QK;
                              float         m    = 0.f;
                              for (int j = 0; j < int4::QK / 16; ++j) {
                                  m = sycl::fmax(m, sycl::fabs(p[j * 16 + lane]));
                              }
                              m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                              if (lane == 0) {
                                  bmax[unit] = m;
                              }
                          });
}

sycl::event round_quantize(sycl::queue & q,
                           const float * x,
                           const float * bmax,
                           int8_t *      aq,
                           float *       sa,
                           float *       sum,
                           int           M,
                           int           K) {
    const int KB = K / int4::QK, MR = 8 * int4::row_groups(M);
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * KB * 16, 16),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                              const auto sg   = it.get_sub_group();
                              const int  unit = (int) it.get_group(0);
                              const int  lane = (int) sg.get_local_linear_id();
                              const int  row = unit / KB, ib = unit % KB;
                              float      amax = 0.f;
                              for (int i = lane; i < KB; i += 16) {
                                  amax = sycl::fmax(amax, bmax[row * KB + i]);
                              }
                              amax             = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                              const float  s   = int4::row_scale(amax);
                              const size_t at  = size_t(row) * K + size_t(ib) * int4::QK;
                              int          acc = 0;
                              for (int j = 0; j < int4::QK / 16; ++j) {
                                  const float v = sycl::clamp(sycl::rint(x[at + j * 16 + lane] / s), -127.f, 127.f);
                                  aq[at + j * 16 + lane] = (int8_t) v;
                                  acc += (int) v;
                              }
                              acc = sycl::reduce_over_group(sg, acc, sycl::plus<int>());
                              if (lane == 0) {
                                  sum[ib * MR + row] = (float) acc;
                                  if (ib == 0) {
                                      sa[row] = s;
                                  }
                              }
                          });
}

// One pass for the rule of one scale per 256 columns: quantize_blocks (int4-ref.hpp), a work-group per (row, block).
sycl::event round_blocks(sycl::queue & q, const float * x, int8_t * aq, float * side, int M, int K) {
    const int KB = K / int4::QK, G = int4::row_groups(M);
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * KB * 16, 16),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                              const auto   sg   = it.get_sub_group();
                              const int    unit = (int) it.get_group(0);
                              const int    lane = (int) sg.get_local_linear_id();
                              const int    row = unit / KB, ib = unit % KB;
                              const size_t at   = size_t(row) * K + size_t(ib) * int4::QK;
                              float        amax = 0.f;
                              for (int j = 0; j < int4::QK / 16; ++j) {
                                  amax = sycl::fmax(amax, sycl::fabs(x[at + j * 16 + lane]));
                              }
                              amax               = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                              const float iscale = amax > 0.f ? 127.f / amax : 0.f;
                              int         acc    = 0;
                              for (int j = 0; j < int4::QK / 16; ++j) {
                                  const float v          = sycl::rint(x[at + j * 16 + lane] * iscale);
                                  aq[at + j * 16 + lane] = (int8_t) v;
                                  acc += (int) v;
                              }
                              acc = sycl::reduce_over_group(sg, acc, sycl::plus<int>());
                              if (lane == 0) {
                                  float * out      = side + (size_t(ib) * G + row / 8) * 16;
                                  out[row % 8]     = (float) acc;
                                  out[8 + row % 8] = amax > 0.f ? 1.f / iscale : 0.f;
                              }
                          });
}

struct shape {
    int K, N;
    // Products of this shape in the model: per layer (times 52), or once.
    int per_layer, once;
};

// Muse Glimmer 1.5 30B (UD-Q4_K_XL): q and attention gate, k and v, o, FFN gate and up, FFN down, the head.
const shape GLIMMER[] = {
    { 6656,  4096,   2, 0 },
    { 6656,  256,    2, 0 },
    { 4096,  6656,   1, 0 },
    { 6656,  19968,  2, 0 },
    { 19968, 6656,   1, 0 },
    { 6656,  202048, 0, 1 }
};
constexpr int LAYERS         = 52;
// Rounded activation inputs per layer, by their K: attention input (q, gate, k, v), o input, FFN input (gate, up),
// down input. Plus the head's input.
const int     LAYER_INPUTS[] = { 6656, 4096, 6656, 19968 };

struct result {
    double quant = 0, gemm = 0, wall = 0;  // ms
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double ms(const sycl::event & from, const sycl::event & to) {
    const auto a = from.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = to.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (b - a) * 1e-6;
}

int auto_split(int tiles, int KB) {
    const int cap = std::min(16, std::max(1, KB / 2));
    int       p   = 1;
    while (p * 2 <= cap && tiles * p < 2048) {
        p *= 2;
    }
    return p;
}

struct options {
    std::vector<int>   rows = { 2, 4, 8, 12, 16, 24 };
    std::vector<shape> shapes;
    int                reps = 7, split = 0, ahead = -1, check = 4096;  // check: outputs compared, 0 all, -1 none
    double             walk  = 0;                                      // GiB of weight copies a shape; 0: no walk
    bool               sweep = false, joint = false;                   // walk mode only
};

bool parse(int argc, char ** argv, options & o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char *      v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "--sweep") {
            o.sweep = true;
            continue;
        }
        if (a == "--joint") {
            o.joint = true;
            continue;
        }
        if (!v) {
            return false;
        }
        ++i;
        if (a == "--rows") {
            o.rows.clear();
            for (const char * p = v; *p;) {
                char *     end;
                const long n = std::strtol(p, &end, 10);
                if (end == p || n < 1 || n > int4::ROWS_MAX) {
                    return false;
                }
                o.rows.push_back((int) n);
                p = *end == ',' ? end + 1 : end;
            }
        } else if (a == "--shape") {
            shape s{ 0, 0, 0, 0 };
            if (std::sscanf(v, "%dx%d", &s.K, &s.N) != 2 || s.K <= 0 || s.K % int4::QK || s.N <= 0 || s.N % 16) {
                return false;
            }
            for (const shape & g : GLIMMER) {
                if (g.K == s.K && g.N == s.N) {
                    s = g;
                }
            }
            o.shapes.push_back(s);
        } else if (a == "--reps") {
            o.reps = std::atoi(v);
        } else if (a == "--split") {
            o.split = std::atoi(v);
        } else if (a == "--prefetch") {
            o.ahead = std::atoi(v);
        } else if (a == "--walk") {
            o.walk = std::atof(v);
            if (o.walk <= 0) {
                return false;
            }
        } else if (a == "--check") {
            o.check = std::string(v) == "all" ? 0 : std::string(v) == "none" ? -1 : 4096;
        } else {
            return false;
        }
    }
    if (o.shapes.empty()) {
        o.shapes.assign(std::begin(GLIMMER), std::end(GLIMMER));
    }
    return o.reps > 0 && o.split >= 0 && o.split <= 16 && !o.rows.empty();
}

struct device_buffers {
    sycl::queue &       q;
    std::vector<void *> all;

    template <class T> T * get(size_t n) {
        T * p = sycl::aligned_alloc_device<T>(64, n, q);  // the backend's kernels ask for 64 bytes
        if (!p) {
            std::fprintf(stderr, "cannot allocate %zu bytes on the device\n", n * sizeof(T));
            std::exit(2);
        }
        all.push_back(p);
        return p;
    }

    ~device_buffers() {
        for (void * p : all) {
            sycl::free(p, q);
        }
    }
};

struct pass_time {
    double kernel = 0, span = 0;  // microseconds
};

// The median over `reps` passes, after one that warms up, of the kernel time and of the span (first start to last end)
// of `launches` launches in a row. submit(i) makes the i-th.
template <class F> pass_time time_pass(F && submit, size_t launches, int reps) {
    std::vector<double>      kernel, span;
    std::vector<sycl::event> e(launches);
    for (int rep = -1; rep < reps; ++rep) {
        for (size_t i = 0; i < launches; ++i) {
            e[i] = submit(i);
        }
        e.back().wait_and_throw();  // the queue is in order
        if (rep >= 0) {
            double total = 0;
            for (const sycl::event & done : e) {
                total += ms(done, done);
            }
            kernel.push_back(total * 1e3);
            span.push_back(ms(e.front(), e.back()) * 1e3);
        }
    }
    return { median(kernel), median(span) };
}

// Copies of one [N][K] weight at different device addresses, at least `want` bytes of them.
struct weight_copies {
    size_t                  bytes, count;
    uint8_t *               data;
    std::vector<block_q4_K> host;  // one copy

    weight_copies(sycl::queue & q, device_buffers & b, int K, int N, size_t want, uint32_t seed) :
        bytes((size_t) N * (K / int4::QK) * sizeof(block_q4_K)),
        count(std::max<size_t>(2, (want + bytes - 1) / bytes)),
        data(b.get<uint8_t>(count * bytes)),
        host(int4::make_weights(K, N, seed)) {
        for (size_t c = 0; c < count; ++c) {
            q.memcpy(data + c * bytes, host.data(), bytes);
        }
        q.wait();
    }

    const U * copy(size_t c) const { return reinterpret_cast<const U *>(data + c * bytes); }
};

// One activation of M rows, rounded on the device in this probe's buffers.
struct rounded_activation {
    float *            x;
    int8_t *           q8;
    float *            sa;
    float *            sum;
    int8_t *           q8_blocks;  // one scale per 256 columns
    float *            side;
    std::vector<float> host;       // x

    rounded_activation(sycl::queue & q, device_buffers & b, int K, int M) {
        const int MR = 8 * int4::row_groups(M), KB = K / int4::QK;
        host         = int4::make_activations(M, K, 77u + (uint32_t) M);
        x            = b.get<float>(host.size());
        float * bmax = b.get<float>((size_t) M * KB);
        q8           = b.get<int8_t>(host.size());
        sa           = b.get<float>(MR);
        sum          = b.get<float>((size_t) KB * MR);
        q.memcpy(x, host.data(), host.size() * sizeof(float));
        q.memset(sa, 0, MR * sizeof(float));
        q.memset(sum, 0, (size_t) KB * MR * sizeof(float));
        round_max(q, x, bmax, M, K);
        round_quantize(q, x, bmax, q8, sa, sum, M, K);
        q8_blocks = b.get<int8_t>(host.size());
        side      = b.get<float>((size_t) KB * MR * 2);
        q.memset(side, 0, (size_t) KB * MR * 2 * sizeof(float));
        round_blocks(q, x, q8_blocks, side, M, K).wait_and_throw();
    }

    esimd_ops ops(const U * w, float * out, int K, int N, int M, int ahead) const {
        return { w, reinterpret_cast<const U *>(q8), sum, sa, out, K, N, M, 8 * int4::row_groups(M), 0, ahead };
    }

    esimd_tree_ops ops_blocks(const U * w, float * out, int K, int N, int M, int ahead) const {
        esimd_tree_ops o{ ops(w, out, K, N, M, ahead), side };
        o.aq = reinterpret_cast<const U *>(q8_blocks);
        return o;
    }
};

// GB/s of weight bytes over kernel time of one kernel that walks the copies. A kernel that leaves an output unwritten
// counts in `failed`.
template <class F>
double
walk_rate(sycl::queue & q, F && product, const weight_copies & w, float * out, size_t n_out, int reps, int & failed) {
    q.fill(reinterpret_cast<U *>(out), U(0x7fc00000), n_out).wait();
    const pass_time    t = time_pass([&](size_t i) { return product(w.copy(i)); }, w.count, reps);
    std::vector<float> got(n_out);
    q.memcpy(got.data(), out, n_out * sizeof(float)).wait();
    failed += std::any_of(got.begin(), got.end(), [](float v) { return !std::isfinite(v); });
    return (double) w.count * (double) w.bytes * 1e-3 / t.kernel;
}

// `new` or `probe` over split and prefetch: "split: prefetch=GB/s ...".
template <class F>
void sweep(sycl::queue &         q,
           const char *          name,
           F &&                  product,
           int                   parts_max,
           const weight_copies & w,
           float *               out,
           size_t                n_out,
           int &                 failed) {
    std::printf("    sweep %-5s", name);
    for (int parts = 1; parts <= parts_max; parts *= 2) {
        std::printf(" | split %2d:", parts);
        for (const int ahead : { 0, 1, 2, 4, 8 }) {
            const auto at = [&](const U * copy) {
                return product(copy, parts, ahead);
            };
            std::printf(" %d=%.0f", ahead, walk_rate(q, at, w, out, n_out, 3, failed));
        }
    }
    std::printf("\n");
    std::fflush(stdout);
}

// How values differ from the CPU reference: how many in bits (0 and -0 are one value), the largest distance in units in
// the last place, and the rms of the difference over the rms of the reference.
struct difference {
    size_t   values = 0, differing = 0;
    uint32_t max_ulp = 0;
    double   diff2 = 0.0, ref2 = 0.0;

    void add(float got, float want) {
        ++values;
        if (std::memcmp(&got, &want, 4) != 0 && !(got == 0.f && want == 0.f)) {
            ++differing;
            max_ulp = std::max(max_ulp, int4::ulp_distance(got, want));
        }
        diff2 += ((double) got - want) * ((double) got - want);
        ref2 += (double) want * want;
    }

    void print() const {
        if (!differing) {
            std::printf("%zu values = reference", values);
        } else {
            std::printf("%zu of %zu differ, %u ulp, rms %.1e", differing, values, max_ulp, std::sqrt(diff2 / ref2));
        }
    }
};

// The CPU reference of the first 64 outputs of a product, [M][64].
std::vector<float> reference_outputs(const weight_copies & w, const int4::block_activations & a, int K, int N, int M) {
    std::vector<int> outputs(std::min(N, 64));
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i] = (int) i;
    }
    std::vector<float> want((size_t) M * outputs.size());
    int4::ref_product_blocks(w.host.data(), a, ggml_sycl_q4_int4_chunks(K), outputs, want.data());
    return want;
}

// The first outputs of the product in `out` against that reference.
difference product_difference(sycl::queue & q, const std::vector<float> & want, const float * out, int N, int M) {
    const size_t       columns = want.size() / M;
    std::vector<float> got((size_t) M * N);
    q.memcpy(got.data(), out, got.size() * sizeof(float)).wait();
    difference d;
    for (int r = 0; r < M; ++r) {
        for (size_t o = 0; o < columns; ++o) {
            d.add(got[(size_t) r * N + o], want[(size_t) r * columns + o]);
        }
    }
    return d;
}

#ifdef PROBE_BACKEND_KERNELS
// The library's rounded activations in `scratch` against the host's, on their own: the int8 values, the sum of each
// row's values in each 256 columns, and their scales. Only the rows of the pass: the pad rows of a group are not written.
size_t rounding_difference(sycl::queue & q, const uint8_t * scratch, const int4::block_activations & want) {
    const ggml_sycl_q4_int4_scratch at = ggml_sycl_q4_int4_scratch_layout(want.K, want.M);
    std::vector<uint8_t>            got(at.bytes);
    q.memcpy(got.data(), scratch, at.bytes).wait();
    size_t bytes = 0;
    int    by    = 0;
    for (size_t i = 0; i < want.q.size(); ++i) {
        const int d = std::abs((int) (int8_t) got[i] - (int) want.q[i]);
        bytes += d != 0;
        by = std::max(by, d);
    }
    difference    sums, scales;
    const float * side = reinterpret_cast<const float *>(got.data() + at.side);
    for (int ib = 0; ib < want.K / int4::QK; ++ib) {
        for (int r = 0; r < want.M; ++r) {
            const size_t i = ((size_t) ib * want.G + r / 8) * 16 + r % 8;
            sums.add(side[i], want.side[i]);
            scales.add(side[i + 8], want.side[i + 8]);
        }
    }
    std::printf("      rounding in the library's layout against the host: int8 %zu of %zu differ (by up to %d) | sums ",
                bytes, want.q.size(), by);
    sums.print();
    std::printf(" | scales ");
    scales.print();
    std::printf("\n");
    return bytes + sums.differing + scales.differing;
}

// The host's rounding in the library's scratch layout, so that the library's product is checked without its rounding.
void rounding_from_host(sycl::queue & q, uint8_t * scratch, const int4::block_activations & a) {
    const ggml_sycl_q4_int4_scratch at = ggml_sycl_q4_int4_scratch_layout(a.K, a.M);
    std::vector<uint8_t>            host(at.bytes, 0);
    std::memcpy(host.data(), a.q.data(), a.q.size());
    std::memcpy(host.data() + at.side, a.side.data(), a.side.size() * sizeof(float));
    q.memcpy(scratch, host.data(), at.bytes).wait();
}
#endif

// The execution units the split rule asks about.
int units_of(const sycl::queue & q) {
    return (int) q.get_device().get_info<sycl::info::device::max_compute_units>();
}

struct group {
    const char *     name;
    int              K;
    std::vector<int> n;
};

// The products of one activation of the model: q, k, v and the attention gate; the FFN gate and up.
const group GROUPS[] = {
    { "attention", 6656, { 4096, 256, 256, 4096 } },
    { "gate+up",   6656, { 19968, 19968 }         },
};

// One launch a product against one launch a group, each instance of the group on its own copies of the weights.
template <int G>
void joint_case(sycl::queue & q, const options & o, const group & g, int M, size_t want, int & failed) {
    device_buffers     b{ q, {} };
    rounded_activation a(q, b, g.K, M);
    const int          members = (int) g.n.size();
    size_t             all     = 0;
    for (const int n : g.n) {
        all += (size_t) n * (g.K / int4::QK) * sizeof(block_q4_K);
    }
    std::vector<weight_copies> w;
    std::vector<float *>       alone, joined;
    size_t                     instances = std::max<size_t>(2, (want + all - 1) / all);
    for (int j = 0; j < members; ++j) {
        w.emplace_back(q, b, g.K, g.n[j], instances * g.n[j] * (g.K / int4::QK) * sizeof(block_q4_K), 100u + j);
        alone.push_back(b.get<float>((size_t) M * g.n[j]));
        joined.push_back(b.get<float>((size_t) M * g.n[j]));
        q.fill(reinterpret_cast<U *>(alone[j]), U(0x7fc00000), (size_t) M * g.n[j]);
        q.fill(reinterpret_cast<U *>(joined[j]), U(0x7fc00000), (size_t) M * g.n[j]);
    }
    q.wait();
    // The split and prefetch of the group: those of its largest member.
    const int                     largest  = (int) (std::max_element(g.n.begin(), g.n.end()) - g.n.begin());
    const ggml_sycl_q4_int4_split pick     = ggml_sycl_q4_int4_pick_split(g.K, g.n[largest], M, units_of(q));
    const auto                    separate = [&](size_t i) {
        const size_t                  at = i / members;
        const int                     j  = (int) (i % members);
        const ggml_sycl_q4_int4_split s  = ggml_sycl_q4_int4_pick_split(g.K, g.n[j], M, units_of(q));
        return launch_chunk(q, a.ops_blocks(w[j].copy(at), alone[j], g.K, g.n[j], M, s.prefetch), s.parts);
    };
    const auto together = [&](size_t at) {
        joint_gemm<G> k{};
        k.ops      = a.ops_blocks(nullptr, nullptr, g.K, 0, M, pick.prefetch);
        k.first[0] = 0;
        for (int j = 0; j < JOINT_MAX; ++j) {
            if (j < members) {
                k.w[j]   = w[j].copy(at);
                k.out[j] = joined[j];
                k.n[j]   = g.n[j];
            }
            k.first[j + 1] = k.first[j] + (j < members ? g.n[j] / 16 : 0);
        }
        return q.parallel_for(sycl::nd_range<1>(size_t(k.first[members]) * pick.parts, pick.parts), k);
    };
    const pass_time one   = time_pass(separate, instances * members, o.reps);
    const pass_time joint = time_pass(together, instances, o.reps);
    bool            equal = true;
    for (int j = 0; j < members; ++j) {
        std::vector<float> x((size_t) M * g.n[j]), y(x.size());
        q.memcpy(x.data(), alone[j], x.size() * sizeof(float));
        q.memcpy(y.data(), joined[j], y.size() * sizeof(float));
        q.wait();
        equal = equal && !std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) &&
                std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
    }
    failed += !equal;
    const double n = (double) instances;
    std::printf(
        "group %-9s rows %2d | %2zu groups of %5.1f MB | a launch each: %6.1f us kernel, %6.1f us span | one "
        "launch (split %d prefetch %d): %6.1f us kernel, %6.1f us span | 52 layers: %+.1f ms span | bits %s\n",
        g.name, M, instances, (double) all * 1e-6, one.kernel / n, one.span / n, pick.parts, pick.prefetch,
        joint.kernel / n, joint.span / n, 52.0 * (joint.span - one.span) / n * 1e-3, equal ? "equal" : "DIFFER");
    std::fflush(stdout);
}

int walk(sycl::queue & q, const options & o, bool gpu) {
    const size_t want   = (size_t) (o.walk * (double) (1u << 30));
    int          failed = 0;
    std::printf(
        "walk: at least %.2f GiB of copies a shape; GB/s of weight bytes per second of kernel time and us a launch, "
        "median of %d passes (the sweep: 3)\n",
        o.walk, o.reps);
    for (const shape & s : o.shapes) {
        const int           KB = s.K / int4::QK;
        device_buffers      weights{ q, {} };
        const weight_copies w(q, weights, s.K, s.N, want, 1234);
        for (const int M : { 8, 16 }) {
            device_buffers     b{ q, {} };
            rounded_activation a(q, b, s.K, M);
            char               head[96];
            std::snprintf(head, sizeof(head), "K %5d N %6d rows %2d | %4zu copies of %5.1f MB", s.K, s.N, M, w.count,
                          (double) w.bytes * 1e-6);
            if (!gpu) {  // the 256-column rounding is plain SYCL, so it is checked here
                const int4::block_activations want = int4::quantize_blocks(a.host.data(), M, s.K);
                std::vector<int8_t>           got_q(want.q.size());
                std::vector<float>            got_side(want.side.size());
                q.memcpy(got_q.data(), a.q8_blocks, got_q.size());
                q.memcpy(got_side.data(), a.side, got_side.size() * sizeof(float));
                q.wait();
                const bool equal =
                    got_q == want.q && !std::memcmp(got_side.data(), want.side.data(), got_side.size() * sizeof(float));
                failed += !equal;
                std::printf("%s | 256-column rounding %s | products skipped\n", head, equal ? "bit-exact" : "DIFFERS");
#ifdef PROBE_BACKEND_KERNELS
                // The library's kernels do not build for a CPU (their spir64 options are a GPU's), so the probe's
                // rounding, packed as the library lays it out, checks the comparison itself.
                const ggml_sycl_q4_int4_scratch at      = ggml_sycl_q4_int4_scratch_layout(s.K, M);
                uint8_t *                       scratch = b.get<uint8_t>(at.bytes);
                q.memcpy(scratch, a.q8_blocks, (size_t) M * s.K);
                q.memcpy(scratch + at.side, a.side, want.side.size() * sizeof(float));
                q.wait();
                failed += rounding_difference(q, scratch, want) != 0;
#endif
                continue;
            }
            const size_t                  n_out  = (size_t) M * s.N;
            float *                       dout   = b.get<float>(n_out);
            const ggml_sycl_q4_int4_split pick   = ggml_sycl_q4_int4_pick_split(s.K, s.N, M, units_of(q));
            const int                     parts  = o.split ? std::min(o.split, KB) : pick.parts;
            const int                     ahead  = o.ahead >= 0 ? o.ahead : pick.prefetch;
            // The backend's program has at most as many parts as chunks.
            const int                     chunks = ggml_sycl_q4_int4_chunks(s.K);
            const auto                    tree   = [&](const U * copy, int p, int d) {
                return launch_chunk(q, a.ops_blocks(copy, dout, s.K, s.N, M, d), p);
            };
            const auto probe = [&](const U * copy, int p, int d) {
                return launch(q, a.ops(copy, dout, s.K, s.N, M, d), p);
            };
            const auto report = [&](const char * name, double rate) {
                std::printf(" | %s %4.0f GB/s %6.1f us", name, rate, (double) w.bytes * 1e-3 / rate);
            };
            std::printf("%s | split %d prefetch %d", head, parts, ahead);
            // The first outputs of a kernel with one scale per 256 columns against the CPU reference.
            const int4::block_activations ref  = int4::quantize_blocks(a.host.data(), M, s.K);
            const std::vector<float>      want = reference_outputs(w, ref, s.K, s.N, M);

            const auto check = [&] {
                const difference d = product_difference(q, want, dout, s.N, M);
                failed += d.differing != 0;
                if (d.differing) {
                    std::printf(" (bits DIFFER: ");
                    d.print();
                    std::printf(")");
                } else {
                    std::printf(" (bits = reference)");
                }
            };
#ifdef PROBE_BACKEND_KERNELS
            uint8_t * scratch = b.get<uint8_t>(ggml_sycl_q4_int4_scratch_layout(s.K, M).bytes);
            ggml_sycl_q4_int4_round(q, a.x, s.K, M, scratch).wait_and_throw();
            const auto lib = [&](const U * copy) {
                return ggml_sycl_q4_int4_product(q, copy, scratch, dout, s.K, s.N, M);
            };
            report("lib", walk_rate(q, lib, w, dout, n_out, o.reps, failed));
            check();
#endif
            report("tree", walk_rate(
                               q, [&](const U * c) { return tree(c, std::min(parts, chunks), ahead); }, w, dout, n_out,
                               o.reps, failed));
            check();
            report("probe",
                   walk_rate(q, [&](const U * c) { return probe(c, parts, ahead); }, w, dout, n_out, o.reps, failed));
            std::printf("\n");
#ifdef PROBE_BACKEND_KERNELS
            // The library's two stages apart, so that a difference names its stage.
            failed += rounding_difference(q, scratch, ref) != 0;
            uint8_t * from_host = b.get<uint8_t>(ggml_sycl_q4_int4_scratch_layout(s.K, M).bytes);
            rounding_from_host(q, from_host, ref);
            q.fill(reinterpret_cast<U *>(dout), U(0x7fc00000), n_out).wait();
            ggml_sycl_q4_int4_product(q, w.copy(0), from_host, dout, s.K, s.N, M).wait_and_throw();
            std::printf("      lib product on the host's rounding: ");
            const difference alone = product_difference(q, want, dout, s.N, M);
            alone.print();
            std::printf("\n");
            failed += alone.differing != 0;
#endif
            std::fflush(stdout);
            if (o.sweep) {
                sweep(q, "tree", tree, chunks, w, dout, n_out, failed);
                sweep(q, "probe", probe, std::min(16, KB), w, dout, n_out, failed);
            }
        }
    }
    if (o.joint && gpu) {
        for (const group & g : GROUPS) {
            joint_case<1>(q, o, g, 8, want, failed);
            joint_case<2>(q, o, g, 16, want, failed);
        }
    }
    std::printf("%s\n",
                failed ? "FAIL: outputs unwritten, a product differs from its reference, or the joint launch differs" :
                         "walk done");
    return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char ** argv) {
    options o;
    if (!parse(argc, argv, o)) {
        std::fprintf(stderr,
                     "usage: %s [--rows 2,4,..] [--shape KxN]... [--reps n] [--split 0..16] [--prefetch d] "
                     "[--check sample|all|none] [--walk GiB [--sweep] [--joint]]\n",
                     argv[0]);
        return 2;
    }
    sycl::queue q{
        sycl::property_list{ sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() }
    };
    const sycl::device dev = q.get_device();
    const bool         gpu = dev.is_gpu() && dev.has(sycl::aspect::ext_intel_esimd);
    std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    if (!gpu) {
        std::printf("GEMM SKIPPED: ESIMD needs an Intel GPU; only the activation rounding runs here\n");
    }
    if (o.walk > 0) {
        return walk(q, o, gpu);
    }

    int                                                   failed = 0;
    std::map<std::pair<int, std::pair<int, int>>, result> times;       // (rows, (K, N))
    std::map<std::pair<int, int>, double>                 quant_by_k;  // (rows, K): the rounding alone
    for (const shape & s : o.shapes) {
        const int                     KB     = s.K / int4::QK;
        const std::vector<block_q4_K> w      = gpu ? int4::make_weights(s.K, s.N, 1234) : std::vector<block_q4_K>();
        const size_t                  wbytes = (size_t) s.N * KB * sizeof(block_q4_K);
        if (gpu && !int4::one_scale(w.data(), w.size())) {
            std::printf("%dx%d: not one scale per 256 columns; this form does not apply\n", s.K, s.N);
            return 1;
        }
        device_buffers weights{ q, {} };
        U *            dw = nullptr;
        if (gpu) {
            dw = reinterpret_cast<U *>(weights.get<uint8_t>(wbytes));
            q.memcpy(dw, w.data(), wbytes).wait();
        }
        const std::vector<int> outputs = int4::checked_outputs(s.N, o.check);
        for (int M : o.rows) {
            const int MR    = 8 * int4::row_groups(M);
            const int parts = o.split ? std::min(o.split, KB) : auto_split(s.N / 16, KB);

            const std::vector<float> x = int4::make_activations(M, s.K, 77u + (uint32_t) M);
            device_buffers           b{ q, {} };
            float *                  dx   = b.get<float>(x.size());
            float *                  dmax = b.get<float>((size_t) M * KB);
            int8_t *                 dq   = b.get<int8_t>(x.size());
            float *                  dsa  = b.get<float>(MR);
            float *                  dsum = b.get<float>((size_t) KB * MR);
            float *                  dout = gpu ? b.get<float>((size_t) M * s.N) : nullptr;
            q.memcpy(dx, x.data(), x.size() * sizeof(float));
            q.memset(dsa, 0, MR * sizeof(float));
            q.memset(dsum, 0, (size_t) KB * MR * sizeof(float));
            if (gpu) {
                // NaN, so an output the kernel does not write shows in the comparison.
                q.fill(reinterpret_cast<U *>(dout), U(0x7fc00000), (size_t) M * s.N);
            }
            q.wait();

            const esimd_ops ops{
                dw, reinterpret_cast<const U *>(dq), dsum, dsa, dout, s.K, s.N, M, MR, 0, std::max(0, o.ahead)
            };
            std::vector<double> t_quant, t_gemm, t_wall;
            for (int rep = -2; rep < o.reps; ++rep) {
                const auto  t0 = std::chrono::steady_clock::now();
                sycl::event m  = round_max(q, dx, dmax, M, s.K);
                sycl::event r  = round_quantize(q, dx, dmax, dq, dsa, dsum, M, s.K);
                sycl::event g  = gpu ? launch(q, ops, parts) : r;
                g.wait_and_throw();
                const auto t1 = std::chrono::steady_clock::now();
                if (rep >= 0) {
                    t_quant.push_back(ms(m, r));
                    t_gemm.push_back(gpu ? ms(g, g) : 0.0);
                    t_wall.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
            }
            const result              res{ median(t_quant), median(t_gemm), median(t_wall) };
            const std::pair<int, int> size{ s.K, s.N };
            times[std::make_pair(M, size)] = res;
            quant_by_k[{ M, s.K }]         = res.quant;

            std::string verdict = "not checked";
            std::string errors;
            if (o.check >= 0) {
                const int4::activations ref = int4::quantize(x.data(), M, s.K);
                std::vector<int8_t>     hq(x.size());
                std::vector<float>      hsa(MR), hsum((size_t) KB * MR);
                q.memcpy(hq.data(), dq, hq.size());
                q.memcpy(hsa.data(), dsa, MR * sizeof(float));
                q.memcpy(hsum.data(), dsum, hsum.size() * sizeof(float));
                q.wait();
                const bool q_ok = hq == ref.q && !std::memcmp(hsa.data(), ref.sa.data(), MR * sizeof(float)) &&
                                  !std::memcmp(hsum.data(), ref.sum.data(), hsum.size() * sizeof(float));
                verdict = q_ok ? "rounding bit-exact" : "rounding DIFFERS";
                failed += !q_ok;
                if (gpu) {
                    std::vector<float> got((size_t) M * s.N);
                    q.memcpy(got.data(), dout, got.size() * sizeof(float)).wait();
                    std::vector<float> want((size_t) M * outputs.size());
                    int4::ref_product(w.data(), ref, parts, outputs, want.data());
                    const int4::compare c = int4::compare_bits(got.data(), s.N, want.data(), M, outputs);
                    verdict +=
                        ", product " + std::to_string(c.values) + " values, " + std::to_string(c.differing) + " differ";
                    if (c.differing) {
                        verdict += " (max " + std::to_string(c.max_ulp) + " ulp) FAIL";
                        ++failed;
                    }
                    // Size of the activation rounding, against ggml's dequantised product with the F32 rows.
                    std::vector<double> f32((size_t) M * outputs.size());
                    int4::float_product(w.data(), x.data(), M, s.K, outputs, f32.data());
                    std::vector<float> pick((size_t) M * outputs.size());
                    for (int r = 0; r < M; ++r) {
                        for (size_t i = 0; i < outputs.size(); ++i) {
                            pick[(size_t) r * outputs.size() + i] = got[(size_t) r * s.N + outputs[i]];
                        }
                    }
                    // Rows 0 (zero) and 1 (clamped on purpose) are left out.
                    if (M > 2) {
                        const size_t           n = outputs.size();
                        const int4::error_size e =
                            int4::relative_error(pick.data() + 2 * n, f32.data() + 2 * n, M - 2, n);
                        char text[64];
                        std::snprintf(text, sizeof(text), "; vs F32 mean %.1e worst %.1e", e.mean, e.worst);
                        errors = text;
                    }
                }
            }
            if (gpu) {
                std::printf(
                    "%5dx%-6d rows %2d split %2d | round %.4f  gemm %.4f  wall %.4f ms | %7.1f MB, "
                    "%6.1f GB/s gemm, %6.1f GB/s wall | %s%s\n",
                    s.K, s.N, M, parts, res.quant, res.gemm, res.wall, wbytes * 1e-6, wbytes * 1e-6 / res.gemm,
                    wbytes * 1e-6 / res.wall, verdict.c_str(), errors.c_str());
            } else {
                std::printf("K %5d rows %2d | round %.4f ms | %s\n", s.K, M, res.quant, verdict.c_str());
            }
            std::fflush(stdout);
        }
    }

    // The estimate needs every product of the model; other shape sets print none.
    for (int M : o.rows) {
        double wall = 0, shared = 0, bytes = 0;
        bool   complete = gpu;
        for (const shape & g : GLIMMER) {
            const std::pair<int, int> size{ g.K, g.N };
            const auto                it = times.find(std::make_pair(M, size));
            if (it == times.end()) {
                complete = false;
                break;
            }
            const int n = g.per_layer * LAYERS + g.once;
            wall += n * it->second.wall;
            shared += n * it->second.gemm;
            bytes += (double) n * g.N * (g.K / int4::QK) * sizeof(block_q4_K);
        }
        if (!complete) {
            continue;
        }
        for (int k : LAYER_INPUTS) {
            shared += LAYERS * quant_by_k[{ M, k }];
        }
        shared += quant_by_k[{ M, 6656 }];
        std::printf(
            "estimate, rows %2d, 52 layers + head (matrix products only): %.1f ms with each product's wall "
            "time (its own rounding); %.1f ms from kernel times with one rounding per distinct input | weights "
            "%.2f GB, %.0f GB/s on the first\n",
            M, wall, shared, bytes * 1e-9, bytes * 1e-6 / wall);
    }
    std::printf("%s\n", failed ? "FAIL: a comparison differs" : "PASS: every comparison made is bit-exact");
    return failed ? 1 : 0;
}

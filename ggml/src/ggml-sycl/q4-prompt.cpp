// Q4_K prompt projections for 512 rows on the B70 (Battlemage G31). See q4-prompt.hpp for the contract.
//
// Each kernel dequantizes Q4_K weights into shared local memory (one bank in use while the other fills),
// multiplies them with the F16 activations on the XMX (dpas) in the reduction order of oneDNN's deterministic
// matmul for the shape, and stores F32 (or, for the gate and up pair, the F16 SwiGLU product). The cuts of
// that order are in q4-prompt-split.hpp. This TU is compiled with -fp-model=precise (CMakeLists.txt): the
// SwiGLU epilogue reproduces the instruction order of the ordinary-math build.
#include "q4-prompt.hpp"

#include "q4-prompt-split.hpp"
#include "xmx-compat.hpp"

#include <cstdint>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace q4_prompt {
using namespace sycl::ext::intel::esimd;
namespace mx = ggml_sycl_xmx::esimd;
namespace ex = sycl::ext::oneapi::experimental;
using HW     = ggml_sycl_xmx::xe2;
using U      = uint32_t;
using H      = sycl::half;
using V      = simd<U, 16>;
using F      = simd<float, 16>;
using Weight = simd<H, 256>;
using Acc    = simd<float, 128>;
// A GGML_SYCL_XMX_EMULATION build compiles these kernels too, but never launches them: their bits are those of the
// hardware dpas, so ggml_sycl_q4_prompt_device_ok declines there and the ordinary path runs.
static_assert(HW::dpas_width == 16);
constexpr int bank = 2 * 32 * 256;

constexpr int side(int tid) {
    return tid >> 3;
}

constexpr int pair_id(int tid) {
    return (tid >> 1) & 3;
}

constexpr int payload(int tid) {
    return 4 + 4 * (tid & 7);
}

constexpr int shift(int tid, int hi) {
    return 8 * ((tid & 2) + hi);
}

constexpr int part(int tid, int hi) {
    return 4 * pair_id(tid) + (tid & 1) + 2 * hi;
}

constexpr int slab(int ib, int k16, int j) {
    return (ib & 1) * bank + (2 * k16 + j) * 512;
}

constexpr int vnni(int j, int i) {
    return 32 * (i / 2) + 2 * j + (i & 1);
}

template <class T> inline T scale6(T a, T c, unsigned mask) {
    return ((a & 63u) & ~mask) | ((((a & 192u) >> 2) | (c & 15u)) & mask);
}

template <class T> inline T min6(T b, T c, unsigned mask) {
    return ((b & 63u) & ~mask) | ((((b & 192u) >> 2) | ((c >> 4) & 15u)) & mask);
}

// One AOS header plus 16 payload bytes per output. Each producer expands
// two K16 fragments, separated by 32 K; all sixteen consume each fragment.
// High nibbles stay in bits 4..7: compensate with an exact power of two.
using Src = simd<U, 64>;

ESIMD_INLINE void unpack(Src header, Src words, int ib, int tid, int offset) {
    V dm = header.select<16, 1>(0), a = header.select<16, 1>(16), b = header.select<16, 1>(32),
      c                = header.select<16, 1>(48);
    auto        halves = dm.bit_cast_view<H>();
    simd<H, 16> dh = halves.select<16, 2>(0), mh = halves.select<16, 2>(1);
    const U     mask = pair_id(tid) >= 2 ? ~0u : 0u;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        const U s  = shift(tid, hi);
        V       lo = a >> s, mi = b >> s, top = c >> s;
        F       d = F(dh) * F(scale6(lo, top, mask)), m0 = F(mh) * F(min6(mi, top, mask));
        Weight  out;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            V                       word = words.select<16, 1>(16 * (i / 4));
            F                       value;
            V                       masked = word & (hi ? 0xf0f0f0f0u : 0x0f0f0f0fu);
            simd<unsigned char, 16> bytes  = masked.bit_cast_view<unsigned char>().select<16, 4>(i % 4);
            value                          = F(bytes) * (d * (hi ? 0x1p-4f : 1.f)) - m0;
            out.select<16, 2>(vnni(0, i))  = simd<H, 16>(value);
        }
        slm_block_store<H, 256>(offset + slab(ib, part(tid, hi), side(tid)), out);
    }
}

ESIMD_INLINE void produce(const U * w, int pitch, int N, int ib, int tid, int col, int offset = 0) {
    int  y      = col + 16 * side(tid);
    auto header = mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch - 1, N - 1, pitch - 1, ib * 36, y);
    auto words  = mx::load_2d<HW, U, 4, 16, 1, true>(w, pitch - 1, N - 1, pitch - 1, ib * 36 + payload(tid), y);
    unpack(header, words, ib, tid, offset);
}
namespace xe = sycl::ext::intel::experimental::esimd;

// The kernels all use 16 workers of one work-group, a tile of 4 x 4 dpas blocks per worker, and two K16
// steps per load of the activations.
struct Reuse {
    static constexpr int M = 4, J = 4, Workers = 16, Step = 2;

    const U *   w, *a;
    float *     out;
    // The measured kernel argument offsets include this unused slot; the G31 text depends on them.
    const int * reserved;
    int         K, N;

    template <bool joint, class Tile> static ESIMD_INLINE void fill(const Tile & tile, int ib, int tid, int col) {
#pragma nounroll
        for (int h = 0; h < 8 * J / Workers; ++h) {
            int p = tid + h * Workers;
            if constexpr (joint) {
                produce(h ? tile.wu : tile.w, 144 * (tile.K / 256), tile.N, ib, p & 15, col, 2 * bank * (p / 16));
            } else {
                produce(tile.w, 144 * (tile.K / 256), tile.N, ib, p & 15, col + 32 * (p / 16), 2 * bank * (p / 16));
            }
        }
    }

    // Ask for the packed K256 panels that no worker has loaded yet, and keep nothing.
    // Six of the eight workers that issue no demand load here cover one panel of 64
    // columns: two column halves x three 48-byte x 32-row strips.
    template <int ahead, class Tile>
    static ESIMD_INLINE void hint(const Tile & tile, int ib, int first, int stop, int tid, int col) {
        static_assert(ahead >= 2, "the next panel is already a demand load");
        const int strip = tid - 8, panels = tile.K / 256;
        if (strip < 0 || strip >= 6) {
            return;
        }
        const int half    = strip / 3;
        const U * weights = tile.w;
        const int y       = col + 32 * half;
#pragma nounroll
        for (int p = ib != first ? ib + ahead : first + 2; p <= ib + ahead && p < stop; ++p) {
            prefetch_2d<U, 12, 32>(
                weights, 144 * panels - 1, tile.N - 1, 144 * panels - 1, p * 36 + 12 * (strip % 3), y,
                properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> });
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<J * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / (J * 16);
        int col = (g % pitch) * J * 16, row = (g / pitch * Workers + tid) * 8 * M;
        int cut = q4_prompt_split(K, N, row, col);
        project<false>(*this, tid, row, col, cut, 0);
    }

    // Use each kernel's fields directly. Repacking Joint as a Reuse temporary
    // changes register allocation and duplicates math instructions on G31.
    //
    // `leaf` runs one K832 leaf of the K and V reduction (`index`), `swiglu` with `joint` runs the gate and up
    // pair and stores their SwiGLU product, `ahead` adds the weight hint.
    template <bool leaf, bool swiglu = false, bool joint = false, int ahead = 0, class Tile>
    static ESIMD_INLINE void project(const Tile & tile, int tid, int row, int col, int cut, int index) {
        static_assert(!leaf || !swiglu);
        static_assert(joint == swiglu);
        const q4_prompt_kv_leaf span(index);
        const int               first = leaf ? span.first : 0;
        // Keep K / 256 at the loop and producer tests. Hoisting the common
        // limit changes register allocation in the measured non-leaf kernel.
        const int               limit = span.limit;

        Acc c[M][J];
#pragma unroll
        for (int i = 0; i < M; ++i) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                c[i][j] = 0.f;
            }
        }
        fill<joint>(tile, first, tid, col);
#pragma nounroll
        for (int ib = first; ib < (leaf ? limit : tile.K / 256); ++ib) {
            constexpr int count = 2;
            Src           header[count], words[count];
            const int     pitchw = 144 * (tile.K / 256);
            const bool    early  = tid < 8;
            // Publish this bank and finish all reads before reusing the other bank.
            fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
            xe::split_barrier<xe::split_barrier_action::signal>();
            if (ib + 1 < (leaf ? limit : tile.K / 256) && early) {
#pragma unroll
                for (int h = 0; h < count; ++h) {
                    int       y       = col + (joint ? 0 : 32 * h) + 16 * side(tid);
                    const U * weights = tile.w;
                    if constexpr (joint) {
                        weights = h ? tile.wu : tile.w;
                    }
                    header[h] = mx::load_2d<HW, U, 4, 16, 1, true>(weights, pitchw - 1, tile.N - 1, pitchw - 1,
                                                                   (ib + 1) * 36, y);
                    words[h]  = mx::load_2d<HW, U, 4, 16, 1, true>(weights, pitchw - 1, tile.N - 1, pitchw - 1,
                                                                   (ib + 1) * 36 + payload(tid), y);
                }
            }
            if constexpr (ahead > 0) {
                hint<ahead>(tile, ib, first, (leaf ? limit : tile.K / 256), tid, col);
            }
            xe::split_barrier<xe::split_barrier_action::wait>();
            if (ib + 1 < (leaf ? limit : tile.K / 256) && early) {
#pragma unroll
                for (int h = 0; h < count; ++h) {
                    unpack(header[h], words[h], ib + 1, tid, h * 2 * bank);
                }
            }
            // Each row half can split at a different K32. Save its prefix in
            // the output tile, accumulate the suffix from zero, then add once.
            int split = cut / 16 - ib * 16;
#pragma nounroll
            for (int start = leaf ? span.start(ib) : 0; start < 16;) {
                bool partial = !leaf && cut < tile.K && split > start && split <= 16;
                int  end     = leaf ? span.end(ib) : (partial ? split : 16);
#pragma nounroll
                for (int t = start; t < end; t += Step) {
                    simd<U, 256 * Step> raw[M / 4];
#pragma unroll
                    for (int h = 0; h < M / 4; ++h) {
                        raw[h] = mx::load_2d<HW, U, 8, 32, Step>(tile.a, 2 * tile.K - 1, 511, 2 * tile.K - 1,
                                                                 ib * 128 + 8 * t, row + 32 * h);
                    }
                    constexpr int chunk = J;
#pragma unroll
                    for (int base = 0; base < J; base += chunk) {
                        Weight buf[2][chunk];
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
#pragma unroll
                            for (int v = 0; v < chunk; ++v) {
                                int j     = base + v;
                                buf[u][v] = slm_block_load<H, 256>((j / 2) * 2 * bank + slab(ib, t + u, j % 2));
                            }
                        }
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
#pragma unroll
                            for (int v = 0; v < chunk; ++v) {
                                int j = base + v;
#pragma unroll
                                for (int i = 0; i < M; ++i) {
                                    auto         av = raw[i / 4].template bit_cast_view<H>();
                                    simd<H, 128> ar = av.template select<128, 1>(u * 512 + (i % 4) * 128);
                                    c[i][j]         = mx::dpas<8, 8, float, float>(c[i][j], buf[u][v], ar);
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < J; ++j) {
#pragma unroll
                    for (int i = 0; i < M; ++i) {
                        if (partial) {
                            float * prefix = tile.out;
                            if constexpr (joint) {
                                prefix = j < 2 ? tile.out : tile.up_prefix;
                            }
                            Acc head = c[i][j];
                            store_2d<float, 16, 8>(prefix, 4 * tile.N - 1, 511, 4 * tile.N - 1,
                                                   col + 16 * (joint ? j % 2 : j), row + 8 * i, head);
                        }
                        c[i][j].template bit_cast_view<U>() &= partial ? 0u : ~0u;
                    }
                }
                if constexpr (leaf) {
                    break;
                }
                start = end;
            }
            if (ib + 1 < (leaf ? limit : tile.K / 256) && !early) {
                fill<joint>(tile, ib + 1, tid, col);
            }
        }
#pragma unroll
        for (int i = 0; i < M; ++i) {
#pragma unroll
            for (int j = 0; j < (joint ? 2 : J); ++j) {
                if (!leaf && !joint && cut < tile.K) {
                    c[i][j] +=
                        load_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, col + 16 * j, row + 8 * i);
                }
                if constexpr (swiglu) {
                    const int x = col + 16 * j, y = row + 8 * i;
                    Acc       gate = c[i][j];
                    Acc       u    = c[i][j + 2];
                    if (cut < tile.K) {
                        gate += load_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, x, y);
                        u += load_2d<float, 16, 8>(tile.up_prefix, 4 * tile.N - 1, 511, 4 * tile.N - 1, x, y);
                    }
                    // Reproduce the ordinary-math G31 instruction order in a precise TU.
                    Acc denom = 1.f + exp2(gate * (-0x1.715476p+0f));
                    Acc value = (gate * u) * inv(denom);
                    store_2d<H, 16, 8>(tile.down_input, 2 * tile.N - 1, 511, 2 * tile.N - 1, x, y, simd<H, 128>(value));
                } else {
                    store_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, col + 16 * j, row + 8 * i,
                                           c[i][j]);
                }
            }
        }
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// One projection with the weight hint `Ahead` K256 panels early. Same fields as Reuse.
template <int Ahead> struct Hint {
    const U *   w, *a;
    float *     out;
    const int * reserved;
    int         K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / 64;
        int col = (g % pitch) * 64, row = (g / pitch * 16 + tid) * 32;
        int cut = q4_prompt_split(K, N, row, col);
        Reuse::project<false, false, false, Ahead>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The down projection as one linear reduction, no cut. Only the device test calls it, as the negative control:
// its bits must differ from oneDNN's wherever the shape cuts.
struct Uncut : Reuse {
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<J * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / (J * 16);
        int col = (g % pitch) * J * 16, row = (g / pitch * Workers + tid) * 8 * M;
        project<false>(*this, tid, row, col, K, 0);
    }
};

// Columns 0..31 and 32..63 of the register tile are the same output
// interval of gate and up respectively, with identical K32 cuts.
struct Joint {
    const U *   wu;
    float *     up_prefix;
    H *         down_input;
    const U *   w, *a;
    float *     out;
    const int * reserved;
    int         K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<Reuse::J * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / 32;
        int col = (g % pitch) * 32, row = (g / pitch * Reuse::Workers + tid) * 8 * Reuse::M;
        int cut = q4_prompt_split(K, N, row, col);
        Reuse::project<false, true, true>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// One matrix per invocation. The unused second pointer keeps the measured argument offsets.
struct KV {
    const U *w, *reserved, *a;
    float *  leaves;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int   tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int   leaf = g / 4, col = (g % 4) * 64;
        Reuse tile{ w, a, leaves + leaf * 512 * 256, nullptr, 6656, 256 };
        Reuse::project<true>(tile, tid, tid * 32, col, 6656, leaf);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The eight K832 leaves of one 512 x 256 matrix, summed in leaf order.
struct Fold {
    const float * leaves;
    float *       out, *reserved;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int stride = 512 * 256;
        const int     id     = it.get_global_linear_id() * 128;
        // The launch covers exactly one stride (matrix == 0). Keep the measured address math.
        const int     matrix = id / stride, idx = id % stride;
        const auto *  src = leaves + matrix * 8 * stride + idx;
        auto          v   = block_load<float, 128>(src);
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            v += block_load<float, 128>(src + i * stride);
        }
        block_store<float, 128>((matrix ? reserved : out) + idx, v);
    }
};
}  // namespace q4_prompt

sycl::event ggml_sycl_q4_prompt_joint(sycl::queue & q,
                                      const void *  w,
                                      const void *  wu,
                                      const void *  a,
                                      float *       prefix,
                                      float *       up_prefix,
                                      void *        down_input) {
    return q.parallel_for(sycl::nd_range<1>(624 * 16, 16),
                          q4_prompt::Joint{ static_cast<const uint32_t *>(wu), up_prefix,
                                            static_cast<sycl::half *>(down_input), static_cast<const uint32_t *>(w),
                                            static_cast<const uint32_t *>(a), prefix, nullptr, 6656, 19968 });
}

sycl::event ggml_sycl_q4_prompt_project(sycl::queue & q, const void * w, const void * a, float * out, int k, int n) {
    using R = q4_prompt::Reuse;
    return q.parallel_for(sycl::nd_range<1>((n / 16 / R::J) * (512 / R::M / 8), R::Workers),
                          R{ static_cast<const uint32_t *>(w), static_cast<const uint32_t *>(a), out, nullptr, k, n });
}

sycl::event ggml_sycl_q4_prompt_project_hint(sycl::queue & q, const void * w, const void * a, float * out) {
    constexpr int k = 6656, n = 4096;
    return q.parallel_for(
        sycl::nd_range<1>((n / 64) * 16, 16),
        q4_prompt::Hint<6>{ static_cast<const uint32_t *>(w), static_cast<const uint32_t *>(a), out, nullptr, k, n });
}

sycl::event ggml_sycl_q4_prompt_project_kv(sycl::queue & q,
                                           const void *  w,
                                           const void *  a,
                                           void *        leaves,
                                           float *       out) {
    auto * scratch = static_cast<float *>(leaves);
    q.parallel_for(sycl::nd_range<1>(32 * 16, 16), q4_prompt::KV{ static_cast<const uint32_t *>(w), nullptr,
                                                                  static_cast<const uint32_t *>(a), scratch });
    return q.parallel_for(sycl::nd_range<1>(1024, 8), q4_prompt::Fold{ scratch, out, nullptr });
}

sycl::event ggml_sycl_q4_prompt_project_uncut(sycl::queue & q, const void * w, const void * a, float * out) {
    using R = q4_prompt::Reuse;
    return q.parallel_for(
        sycl::nd_range<1>((6656 / 16 / R::J) * (512 / R::M / 8), R::Workers),
        q4_prompt::Uncut{
            R{ static_cast<const uint32_t *>(w), static_cast<const uint32_t *>(a), out, nullptr, 19968, 6656 }
    });
}

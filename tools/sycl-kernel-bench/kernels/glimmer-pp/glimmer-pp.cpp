// Offline B70 G31 diagnostic. Not a general oneDNN replacement.
// See README.md for the exact input contract and verification procedure.
#include "experiment.hpp"
#include "split.hpp"
#include "switches.hpp"
#include "xmx-compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <vector>

namespace xmx2 {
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
static_assert(!ggml_sycl_xmx::emulated && HW::dpas_width == 16);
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

template <int M, int J, int Workers, int Step, int Mode> struct Reuse {
    const U *   w, *a;
    float *     out;
    // Preserve the measured kernel argument offsets, including its unused cut table slot.
    const int * reserved;
    int         K, N;
    static_assert(M == 4 && J == 4 && Workers == 16 && Step == 2 && Mode == 3);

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
    // columns: two column halves (or matrices) x three 48-byte x 32-row strips.
    template <bool joint, int ahead, class Tile>
    static ESIMD_INLINE void hint(const Tile & tile, int ib, int first, int stop, int tid, int col) {
        static_assert(ahead >= 2, "the next panel is already a demand load");
        const int strip = tid - 8, panels = tile.K / 256;
        if (strip < 0 || strip >= 6) {
            return;
        }
        const int half    = strip / 3;
        const U * weights = tile.w;
        if constexpr (joint) {
            weights = half ? tile.wu : tile.w;
        }
        const int y = col + (joint ? 0 : 32 * half);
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
        int cut = glimmer_split(K, N, row, col);
        project<false>(*this, tid, row, col, cut, 0);
    }

    // The down projection can run as a checkpointed pair of launches. `phase` 1 stops after panel `mark` and
    // leaves the FP32 accumulator in `out`. Phase 2 loads that accumulator as its own and carries on from panel
    // `mark` (`mark` 0 is a whole tile). Phase 3 is the negative control: it restarts the accumulator from zero at
    // `mark` and adds the stored value when the segment ends, so it must differ in bits from phase 2.
    // Phase 0 is the committed kernel and must compile to the same text.
    // Use each kernel's fields directly. Repacking Epilogue as a Reuse temporary
    // changes register allocation and duplicates math instructions on G31.
    template <bool leaf, bool swiglu = false, bool joint = false, int ahead = 0, int phase = 0, class Tile>
    static ESIMD_INLINE void project(const Tile & tile, int tid, int row, int col, int cut, int index, int mark = 0) {
        static_assert(!leaf || !swiglu);
        static_assert(!joint || swiglu);
        static_assert(phase == 0 || (!leaf && !joint && !swiglu));
        const glimmer_kv_leaf span(index);
        const int             first = leaf ? span.first : (phase >= 2 ? mark : 0);
        // Keep K / 256 at the loop and producer tests. Hoisting the common
        // limit changes register allocation in the measured non-leaf kernel.
        const int             limit = span.limit;

        Acc c[M][J];
#pragma unroll
        for (int i = 0; i < M; ++i) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                c[i][j] = 0.f;
            }
        }
        fill<joint>(tile, first, tid, col);
        if constexpr (phase == 2) {
            if (mark) {
#pragma unroll
                for (int i = 0; i < M; ++i) {
#pragma unroll
                    for (int j = 0; j < J; ++j) {
                        c[i][j] = load_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, col + 16 * j,
                                                        row + 8 * i);
                    }
                }
            }
        }
#pragma nounroll
        for (int ib = first; ib < (leaf ? limit : (phase == 1 ? mark : tile.K / 256)); ++ib) {
            constexpr int count = 2;
            Src           header[count], words[count];
            const int     pitchw = 144 * (tile.K / 256);
            const bool    early  = tid < 8;
            // Publish this bank and finish all reads before reusing the other bank.
            fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
            xe::split_barrier<xe::split_barrier_action::signal>();
            if (ib + 1 < (leaf ? limit : (phase == 1 ? mark : tile.K / 256)) && early) {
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
                hint<joint, ahead>(tile, ib, first, (leaf ? limit : (phase == 1 ? mark : tile.K / 256)), tid, col);
            }
            xe::split_barrier<xe::split_barrier_action::wait>();
            if (ib + 1 < (leaf ? limit : (phase == 1 ? mark : tile.K / 256)) && early) {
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
                bool partial = phase != 1 && !leaf && cut < tile.K && split > start && split <= 16;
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
                            if constexpr (phase == 3) {
                                // The segment from zero meets the checkpoint here: it is read before it is overwritten.
                                if (mark) {
                                    head += load_2d<float, 16, 8>(prefix, 4 * tile.N - 1, 511, 4 * tile.N - 1,
                                                                  col + 16 * j, row + 8 * i);
                                }
                            }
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
            if (ib + 1 < (leaf ? limit : (phase == 1 ? mark : tile.K / 256)) && !early) {
                fill<joint>(tile, ib + 1, tid, col);
            }
        }
#pragma unroll
        for (int i = 0; i < M; ++i) {
#pragma unroll
            for (int j = 0; j < (joint ? 2 : J); ++j) {
                if (!leaf && !joint && ((phase != 1 && cut < tile.K) || (phase == 3 && mark != 0))) {
                    c[i][j] +=
                        load_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, col + 16 * j, row + 8 * i);
                }
                if constexpr (swiglu) {
                    const int x = col + 16 * j, y = row + 8 * i;
                    Acc       gate = c[i][j];
                    Acc       u;
                    if constexpr (joint) {
                        u = c[i][j + 2];
                        if (cut < tile.K) {
                            gate += load_2d<float, 16, 8>(tile.out, 4 * tile.N - 1, 511, 4 * tile.N - 1, x, y);
                            u += load_2d<float, 16, 8>(tile.up_prefix, 4 * tile.N - 1, 511, 4 * tile.N - 1, x, y);
                        }
                    } else {
                        u = load_2d<float, 16, 8>(tile.up, 4 * tile.N - 1, 511, 4 * tile.N - 1, x, y);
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

template <int M, int J, int Workers, int Step, int Mode>
sycl::event submit(sycl::queue & q, const U * w, const U * a, float * out, int K, int N) {
    return q.parallel_for(sycl::nd_range<1>((N / 16 / J) * (512 / M / 8), Workers),
                          Reuse<M, J, Workers, Step, Mode>{ w, a, out, nullptr, K, N });
}

// Preserve the measured argument layout, including the unused F32 SwiGLU output slot.
template <int M, int J, int Workers, int Step, int Mode, bool keep> struct Epilogue {
    static_assert(!keep);
    const float * up;
    float *       reserved_mid;
    H *           down_input;
    const U *     w, *a;
    float *       out;
    const int *   reserved;
    int           K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<J * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / (J * 16);
        int col = (g % pitch) * J * 16, row = (g / pitch * Workers + tid) * 8 * M;
        int cut = glimmer_split(K, N, row, col);
        Reuse<M, J, Workers, Step, Mode>::template project<false, true>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// Columns 0..31 and 32..63 of the register tile are the same output
// interval of gate and up respectively, with identical K32 cuts.
template <int M, int J, int Workers, int Step, int Mode, bool keep> struct Joint {
    static_assert(!keep);
    const U *   wu;
    float *     up_prefix;
    H *         down_input;
    const U *   w, *a;
    float *     out;
    const int * reserved;
    int         K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<J * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / 32;
        int col = (g % pitch) * 32, row = (g / pitch * Workers + tid) * 8 * M;
        int cut = glimmer_split(K, N, row, col);
        Reuse<M, J, Workers, Step, Mode>::template project<false, true, true>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// Reuse and Joint with a compressed-weight hint Ahead panels early. Each keeps the
// argument layout of its control, so a paired trial differs by the hint alone.
template <int Ahead, bool joint> struct Hint;

template <int Ahead> struct Hint<Ahead, false> {
    const U *   w, *a;
    float *     out;
    const int * reserved;
    int         K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / 64;
        int col = (g % pitch) * 64, row = (g / pitch * 16 + tid) * 32;
        int cut = glimmer_split(K, N, row, col);
        Reuse<4, 4, 16, 2, 3>::template project<false, false, false, Ahead>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

template <int Ahead> struct Hint<Ahead, true> {
    const U *   wu;
    float *     up_prefix;
    H *         down_input;
    const U *   w, *a;
    float *     out;
    const int * reserved;
    int         K, N;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int pitch = N / 32;
        int col = (g % pitch) * 32, row = (g / pitch * 16 + tid) * 32;
        int cut = glimmer_split(K, N, row, col);
        Reuse<4, 4, 16, 2, 3>::template project<false, true, true, Ahead>(*this, tid, row, col, cut, 0);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The checkpointed down projection (K 19968, N 6656), N / 64 groups of one 64-column tile each. `tiles`
// maps a group to its tile; the argument layout keeps the control's, with the table in the unused slot.
// Prefix reduces panels 0..mark-1 and leaves the FP32 accumulator in `out`.
template <int Ahead> struct Prefix {
    const U *   w, *a;
    float *     out;
    const int * tiles;
    int         K, N, mark;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int col = tiles[g] * 64, row = tid * 32;
        Reuse<4, 4, 16, 2, 3>::template project<false, false, false, Ahead, 1>(*this, tid, row, col, K, 0, mark);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// One launch for the rest. An entry below 65536 is a whole tile. Entry `continued | tile` carries on from the
// checkpoint in `out`: Variant 2 loads it as the accumulator, Variant 3 restarts from zero and adds it (negative).
template <int Ahead, int Variant> struct Rest {
    const U *   w, *a;
    float *     out;
    const int * table;
    int         K, N, mark;

    static constexpr int continued = 1 << 16;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int entry = table[g];
        int col = (entry & (continued - 1)) * 64, row = tid * 32;
        int cut = glimmer_split(K, N, row, col);
        if (entry & continued) {
            Reuse<4, 4, 16, 2, 3>::template project<false, false, false, Ahead, Variant>(*this, tid, row, col, cut, 0,
                                                                                         mark);
        } else {
            Reuse<4, 4, 16, 2, 3>::template project<false, false, false, Ahead, 0>(*this, tid, row, col, cut, 0);
        }
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// One matrix per invocation, no graph or allocator assumptions. The unused
// second pointers retain the argument offsets of the paired diagnostic.
template <int Pair> struct KV {
    static_assert(Pair == 0);
    const U *w, *reserved, *a;
    float *  leaves;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int                   tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int                   leaf = g / 4, col = (g % 4) * 64;
        Reuse<4, 4, 16, 2, 3> tile{ w, a, leaves + leaf * 512 * 256, nullptr, 6656, 256 };
        decltype(tile)::project<true>(tile, tid, tid * 32, col, 6656, leaf);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// KV with the compressed-weight hint Ahead panels early, for the same paired trial as Hint.
template <int Ahead> struct KVHint {
    const U *w, *reserved, *a;
    float *  leaves;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<4 * bank>();
        int                   tid = it.get_local_linear_id(), g = it.get_group_linear_id();
        int                   leaf = g / 4, col = (g % 4) * 64;
        Reuse<4, 4, 16, 2, 3> tile{ w, a, leaves + leaf * 512 * 256, nullptr, 6656, 256 };
        decltype(tile)::project<true, false, false, Ahead>(tile, tid, tid * 32, col, 6656, leaf);
    }

    auto get(ex::properties_tag) const { return ex::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

template <int Pair> struct Fold {
    static_assert(Pair == 0);
    const float * leaves;
    float *       out, *reserved;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int stride = 512 * 256;
        const int     id     = it.get_global_linear_id() * 128;
        // The single-matrix launch covers exactly one stride (matrix == 0).
        // Preserve the paired probe's address math for the ISA comparison.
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
}  // namespace xmx2

#ifdef GLIMMER_CAPTURE_EVENTS
// Only for the serial capture executable. No waits in the submission path.
namespace {
struct Projection {
    char        kind;
    sycl::event event;
};

constexpr size_t        projections = 51 * 9 + 5;
std::vector<Projection> pending;

// One entry per mark. Reading the last event is not free on oneAPI 2026.2: when that
// command has no event, the runtime submits a marker (about 3 us). Never time this build.
struct Mark {
    std::string label, name;
    long long   host_ns;
    sycl::event event;
};

struct Trace {
    bool                                  open  = false;
    sycl::queue *                         queue = nullptr;
    std::chrono::steady_clock::time_point start;
    std::string                           label, name;
    long long                             host_ns = 0, first_ns = 0, end_ns = 0;
    int                                   graphs = 0;
    std::optional<sycl::event>            last;
    std::vector<Mark>                     marks;
} trace;
}  // namespace

extern "C" void glimmer_mark(void * queue, const char * label, const char * name) {
    if (!trace.open) {
        return;
    }
    auto * q = static_cast<sycl::queue *>(queue);
    if (!q || !q->is_in_order() || (trace.queue && *trace.queue != *q)) {
        throw std::runtime_error("Glimmer marks need one in-order queue");
    }
    const auto now  = std::chrono::steady_clock::now() - trace.start;
    const auto ns   = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    auto       tail = q->ext_oneapi_get_last_event();
    if (!trace.queue) {
        // Work before the first node: input uploads, or an earlier batch.
        trace.queue    = q;
        trace.first_ns = ns;
        trace.label    = "base";
        trace.name     = "-";
    }
    if (tail && (!trace.last || *tail != *trace.last)) {
        trace.marks.push_back({ trace.label, trace.name, trace.host_ns, *tail });
        trace.last = tail;
    }
    trace.label   = label;
    trace.name    = name && *name ? name : "-";
    trace.host_ns = ns;
    if (!std::strcmp(label, "graph-end")) {
        trace.end_ns = ns;
        ++trace.graphs;
    }
}

extern "C" void glimmer_start_events() {
    pending.reserve(projections);
    trace = {};
    trace.marks.reserve(4096);
    trace.start = std::chrono::steady_clock::now();
    trace.open  = true;
}

// Call after ordinary logits readback. Queries events only; every one of them has completed.
extern "C" void glimmer_finish_events(const char * batch, long long wall_ns) {
    using namespace sycl::info::event_profiling;
    if (trace.queue) {
        glimmer_mark(trace.queue, "done", "-");
    }
    trace.open = false;
    if (pending.size() != projections) {
        throw std::runtime_error("unexpected Glimmer event count");
    }
    fprintf(stderr, "PP_WALL %s %lld\n", batch, wall_ns);
    for (const auto & p : pending) {
        const auto begin = p.event.get_profiling_info<command_start>();
        const auto end   = p.event.get_profiling_info<command_end>();
        fprintf(stderr, "PP_EVENT %s %c %llu %llu\n", batch, p.kind, (unsigned long long) begin,
                (unsigned long long) end);
    }
    pending.clear();
    if (trace.queue) {
        fprintf(stderr, "PP_HOST %s %lld %lld %d\n", batch, trace.first_ns, trace.end_ns, trace.graphs);
    }
    for (const auto & m : trace.marks) {
        // Zeros report an event without timestamps. The checker decides, not this process.
        unsigned long long t[3] = {};
        try {
            t[0] = m.event.get_profiling_info<command_submit>();
            t[1] = m.event.get_profiling_info<command_start>();
            t[2] = m.event.get_profiling_info<command_end>();
        } catch (const sycl::exception &) {
            t[0] = t[1] = t[2] = 0;
        }
        std::string name = m.name;
        std::replace(name.begin(), name.end(), ' ', '_');
        fprintf(stderr, "PP_MARK %s %s %s %lld %llu %llu %llu\n", batch, m.label.c_str(), name.c_str(), m.host_ns, t[0],
                t[1], t[2]);
    }
    trace = {};
}
#endif

namespace {
struct Report {
    std::atomic<unsigned> up{ 0 }, down{ 0 }, qg{ 0 }, o{ 0 };

    std::atomic<unsigned> kv{ 0 }, joint{ 0 }, norm{ 0 };

    // ur0k: hinted launches (physical, already counted above as logical products), attention ops run in row
    // tiles, masks staged and staged masks reused (switches.hpp).
    std::atomic<unsigned> hint{ 0 }, tile{ 0 }, mask_staged{ 0 }, mask_reused{ 0 };

    ~Report() {
        // The switches as the backend parsed them (same environment, same parser). The checker pairs each with
        // its counter: a hook that is on and never ran leaves a zero.
        fprintf(stderr, "GLIMMER switches best=%d fa_tile=%d mask_once=%d norm=%d qhint=%d hints_built=%d\n",
                int(glimmer_switch_best()), glimmer_switch_fa_tile(), int(glimmer_switch_on("GLIMMER_MASK_ONCE")),
                int(glimmer_switch_on("GLIMMER_NORM")), int(glimmer_switch_on("GLIMMER_QHINT")), glimmer_hints_built());
        fprintf(stderr, "JOINT ep=%u\n", joint.load());
        fprintf(stderr, "ZGAF kv=%u\n", kv.load());
        fprintf(stderr, "9IO2 norm=%u\n", norm.load());
        fprintf(stderr, "QHINT q=%u\n", hint.load());
        fprintf(stderr, "FATILE ops=%u\n", tile.load());
        fprintf(stderr, "MASKONCE staged=%u reused=%u\n", mask_staged.load(), mask_reused.load());
        fprintf(stderr, "U5WR gate_up=%u down=%u qg=%u o=%u\n", up.load(), down.load(), qg.load(), o.load());
    }
} report;
}  // namespace

extern "C" void glimmer_note_fa_tile() {
    ++report.tile;
}

extern "C" void glimmer_note_mask(int reused) {
    ++(reused ? report.mask_reused : report.mask_staged);
}

// Capture builds keep every projection event for the profile (glimmer_finish_events).
static void note_event(char kind, const sycl::event & done) {
#ifdef GLIMMER_CAPTURE_EVENTS
    pending.push_back({ kind, done });
#else
    (void) kind;
    (void) done;
#endif
}

extern "C" int glimmer_hints_built() {
#ifdef GLIMMER_HINTS
    return 1;
#else
    return 0;
#endif
}

static sycl::queue & checked_queue(void * queue) {
    if (!queue) {
        throw std::runtime_error("missing Glimmer PP queue");
    }
    auto &            q      = *static_cast<sycl::queue *>(queue);
    static const auto device = q.get_device();
    static const bool ok     = device.get_info<sycl::info::device::name>().find("B70") != std::string::npos &&
                           device.get_info<sycl::info::device::driver_version>() == "1.18.40734+11" &&
                           device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                           std::getenv("GLIMMER_R0NK") && !std::strcmp(std::getenv("GLIMMER_R0NK"), "guarded");
    if (!ok || !q.is_in_order() || device != q.get_device()) {
        throw std::runtime_error("unexpected device");
    }
    return q;
}

sycl::event glimmer_joint(void *       queue,
                          const void * w,
                          const void * wu,
                          const void * a,
                          float *      prefix,
                          float *      up_prefix,
                          void *       down_input) {
    auto & q = checked_queue(queue);
    if (!w || !wu || !a || !prefix || !up_prefix || !down_input ||
        ((uintptr_t(w) | uintptr_t(wu) | uintptr_t(a) | uintptr_t(prefix) | uintptr_t(up_prefix) |
          uintptr_t(down_input)) &
         63)) {
        throw std::runtime_error("unsupported Glimmer joint input");
    }
    auto done = q.parallel_for(
        sycl::nd_range<1>(624 * 16, 16),
        xmx2::Joint<4, 4, 16, 2, 3, false>{ static_cast<const uint32_t *>(wu), up_prefix,
                                            static_cast<sycl::half *>(down_input), static_cast<const uint32_t *>(w),
                                            static_cast<const uint32_t *>(a), prefix, nullptr, 6656, 19968 });
#ifdef GLIMMER_CAPTURE_EVENTS
    pending.push_back({ 'J', done });
#endif
    ++report.joint;
    report.up += 2;
    return done;
}

extern "C" void glimmer_joint_swiglu(void *       queue,
                                     const void * w,
                                     const void * wu,
                                     const void * a,
                                     float *      prefix,
                                     float *      up_prefix,
                                     void *       down_input) {
    glimmer_joint(queue, w, wu, a, prefix, up_prefix, down_input);
}

extern "C" void glimmer_gate_swiglu(void *        queue,
                                    const void *  w,
                                    const void *  a,
                                    const float * up,
                                    float *       prefix,
                                    void *        down_input) {
    auto & q = checked_queue(queue);
    if (!w || !a || !up || !prefix || !down_input ||
        ((uintptr_t(w) | uintptr_t(a) | uintptr_t(up) | uintptr_t(prefix) | uintptr_t(down_input)) & 63)) {
        throw std::runtime_error("unsupported Glimmer gate input");
    }
    q.parallel_for(sycl::nd_range<1>(312 * 16, 16),
                   xmx2::Epilogue<4, 4, 16, 2, 3, false>{
                       up, nullptr, static_cast<sycl::half *>(down_input), static_cast<const uint32_t *>(w),
                       static_cast<const uint32_t *>(a), prefix, nullptr, 6656, 19968 });
    ++report.up;
}

sycl::event glimmer_project_kv(sycl::queue & queue, const void * w, const void * a, void * scratch, float * out) {
    auto & q = checked_queue(&queue);
    if (!w || !a || !scratch || !out || ((uintptr_t(w) | uintptr_t(a) | uintptr_t(scratch) | uintptr_t(out)) & 63)) {
        throw std::runtime_error("unsupported Glimmer KV input");
    }
    auto * leaves = static_cast<float *>(scratch);
    auto   leaf = q.parallel_for(sycl::nd_range<1>(32 * 16, 16), xmx2::KV<0>{ static_cast<const uint32_t *>(w), nullptr,
                                                                              static_cast<const uint32_t *>(a), leaves });
    auto   done = q.parallel_for(sycl::nd_range<1>(1024, 8), xmx2::Fold<0>{ leaves, out, nullptr });
#ifdef GLIMMER_CAPTURE_EVENTS
    pending.push_back({ 'L', leaf });
    pending.push_back({ 'F', done });
#endif
    ++report.kv;
    return done;
}

extern "C" void glimmer_kv(void * queue, const void * w, const void * a, void * scratch, float * out) {
    glimmer_project_kv(checked_queue(queue), w, a, scratch, out);
}

sycl::event glimmer_project(sycl::queue & queue, const void * w, const void * a, float * o, int k, int n) {
    auto &     q         = checked_queue(&queue);
    const bool ffn       = (k == 6656 && n == 19968) || (k == 19968 && n == 6656);
    const bool attention = (k == 6656 && n == 4096) || (k == 4096 && n == 6656);
    if (!(ffn || attention) || !w || !a || !o || ((uintptr_t(w) | uintptr_t(a) | uintptr_t(o)) & 63)) {
        throw std::runtime_error("unsupported Glimmer PP input");
    }
    auto done =
        xmx2::submit<4, 4, 16, 2, 3>(q, static_cast<const uint32_t *>(w), static_cast<const uint32_t *>(a), o, k, n);
#ifdef GLIMMER_CAPTURE_EVENTS
    pending.push_back({ n == 4096 ? 'Q' : k == 4096 ? 'O' : k == 6656 ? 'U' : 'D', done });
#endif
    ++(n == 4096 ? report.qg : k == 4096 ? report.o : k == 6656 ? report.up : report.down);
    return done;
}

extern "C" void glimmer_pp_experiment(void * queue, const void * w, const void * a, float * o, int k, int n) {
    glimmer_project(checked_queue(queue), w, a, o, k, n);
}

// Run `f` with the hint distance as a constant. 0 is the control feed; 2, 4 and 6 need a GLIMMER_HINTS build.
template <class F> static auto with_ahead(int ahead, F && f) {
    switch (ahead) {
        case 0:
            return f(std::integral_constant<int, 0>{});
#ifdef GLIMMER_HINTS
        case 2:
            return f(std::integral_constant<int, 2>{});
        case 4:
            return f(std::integral_constant<int, 4>{});
        case 6:
            return f(std::integral_constant<int, 6>{});
#endif
        default:
            throw std::runtime_error("unsupported Glimmer hint distance");
    }
}

// The FFN down projection (K 19968, N 6656) as two launches. `tiles` and `table` live on the device. Each holds
// `groups` entries, one 64-column tile per group (at most 104). Panels 0..mark-1 come first, then the rest.
static void down_checkpoint_check(const void *  w,
                                  const void *  a,
                                  const float * out,
                                  const int *   table,
                                  int           groups,
                                  int           mark) {
    if (!w || !a || !out || !table || groups < 1 || groups > 6656 / 64 || mark < 1 || mark >= 19968 / 256 ||
        ((uintptr_t(w) | uintptr_t(a) | uintptr_t(out) | uintptr_t(table)) & 63)) {
        throw std::runtime_error("unsupported Glimmer checkpoint input");
    }
}

// Launch 1: reduce panels 0..mark-1 of each listed tile and store the FP32 accumulator in `out`.
sycl::event glimmer_down_prefix(sycl::queue & queue,
                                int           ahead,
                                const void *  w,
                                const void *  a,
                                float *       out,
                                const int *   tiles,
                                int           groups,
                                int           mark) {
    auto & q = checked_queue(&queue);
    down_checkpoint_check(w, a, out, tiles, groups, mark);
    return with_ahead(ahead, [&](auto d) {
        return q.parallel_for(
            sycl::nd_range<1>(groups * 16, 16),
            xmx2::Prefix<decltype(d)::value>{ static_cast<const uint32_t *>(w), static_cast<const uint32_t *>(a), out,
                                              tiles, 19968, 6656, mark });
    });
}

// Launch 2: `table` entries are a tile, or `1 << 16 | tile` to continue it from the checkpoint. With `restart` the
// continuation starts from zero and adds the checkpoint afterwards: the negative control, not a result.
sycl::event glimmer_down_rest(sycl::queue & queue,
                              int           ahead,
                              bool          restart,
                              const void *  w,
                              const void *  a,
                              float *       out,
                              const int *   table,
                              int           groups,
                              int           mark) {
    auto & q = checked_queue(&queue);
    down_checkpoint_check(w, a, out, table, groups, mark);
    return with_ahead(ahead, [&](auto d) {
        constexpr int ahead_panels = decltype(d)::value;
        const auto    wp = static_cast<const uint32_t *>(w), ap = static_cast<const uint32_t *>(a);
        const auto    range = sycl::nd_range<1>(groups * 16, 16);
        return restart ? q.parallel_for(range, xmx2::Rest<ahead_panels, 3>{ wp, ap, out, table, 19968, 6656, mark }) :
                         q.parallel_for(range, xmx2::Rest<ahead_panels, 2>{ wp, ap, out, table, 19968, 6656, mark });
    });
}

#ifdef GLIMMER_HINTS
template <int Ahead, bool joint> static sycl::event hinted(sycl::queue & q, const xmx2::Hint<Ahead, joint> & kernel) {
    return q.parallel_for(sycl::nd_range<1>((kernel.N / (joint ? 32 : 64)) * 16, 16), kernel);
}

// ahead: 2, 4 or 6 panels of K256. The joint form needs the arguments of glimmer_joint_swiglu.
sycl::event glimmer_project_hint(sycl::queue & queue,
                                 int           ahead,
                                 bool          joint,
                                 const void *  wu,
                                 const void *  w,
                                 const void *  a,
                                 float *       up_prefix,
                                 float *       out,
                                 void *        down_input,
                                 int           k,
                                 int           n) {
    auto &     q         = checked_queue(&queue);
    const bool ffn       = (k == 6656 && n == 19968) || (k == 19968 && n == 6656);
    const bool attention = (k == 6656 && n == 4096) || (k == 4096 && n == 6656);
    if (joint ? k != 6656 || n != 19968 || !wu || !up_prefix || !down_input :
                (!(ffn || attention) || wu || up_prefix || down_input)) {
        throw std::runtime_error("unsupported Glimmer hint input");
    }
    // The control's operand rules (glimmer_project, glimmer_joint): every view present and 64-byte aligned.
    if (!w || !a || !out ||
        ((uintptr_t(w) | uintptr_t(a) | uintptr_t(out) | uintptr_t(wu) | uintptr_t(up_prefix) | uintptr_t(down_input)) &
         63)) {
        throw std::runtime_error("unsupported Glimmer hint input");
    }
    const auto run = [&](auto distance) {
        constexpr int d = decltype(distance)::value;
        const auto    u = static_cast<const uint32_t *>(wu), g = static_cast<const uint32_t *>(w),
                   act = static_cast<const uint32_t *>(a);
        auto * half    = static_cast<sycl::half *>(down_input);
        return joint ? hinted(q, xmx2::Hint<d, true>{ u, up_prefix, half, g, act, out, nullptr, k, n }) :
                       hinted(q, xmx2::Hint<d, false>{ g, act, out, nullptr, k, n });
    };
    sycl::event done;
    switch (ahead) {
        case 2:
            done = run(std::integral_constant<int, 2>{});
            break;
        case 4:
            done = run(std::integral_constant<int, 4>{});
            break;
        case 6:
            done = run(std::integral_constant<int, 6>{});
            break;
        default:
            throw std::runtime_error("unsupported Glimmer hint distance");
    }
    // One launch, the same logical products as its control: the shape counters stay comparable across arms and
    // `hint` says how many of them ran hinted.
    note_event(joint ? 'J' : n == 4096 ? 'Q' : k == 4096 ? 'O' : k == 6656 ? 'U' : 'D', done);
    if (joint) {
        ++report.joint;
        report.up += 2;
    } else {
        ++(n == 4096 ? report.qg : k == 4096 ? report.o : k == 6656 ? report.up : report.down);
    }
    ++report.hint;
    return done;
}

// glimmer_project_kv with the hint `ahead` panels early (2, 4 or 6); the Fold launch is the control's.
sycl::event glimmer_project_kv_hint(sycl::queue & queue,
                                    int           ahead,
                                    const void *  w,
                                    const void *  a,
                                    void *        scratch,
                                    float *       out) {
    auto & q = checked_queue(&queue);
    if (!w || !a || !scratch || !out || ((uintptr_t(w) | uintptr_t(a) | uintptr_t(scratch) | uintptr_t(out)) & 63) ||
        ahead < 2) {
        throw std::runtime_error("unsupported Glimmer KV hint input");
    }
    auto * leaves = static_cast<float *>(scratch);
    with_ahead(ahead, [&](auto d) {
        return q.parallel_for(sycl::nd_range<1>(32 * 16, 16),
                              xmx2::KVHint<decltype(d)::value>{ static_cast<const uint32_t *>(w), nullptr,
                                                                static_cast<const uint32_t *>(a), leaves });
    });
    return q.parallel_for(sycl::nd_range<1>(1024, 8), xmx2::Fold<0>{ leaves, out, nullptr });
}
#else
// A library without GLIMMER_HINTS still exports the entry, so a backend linked against it loads; the overlay
// asks glimmer_hints_built() first and never calls this.
sycl::event glimmer_project_hint(sycl::queue &,
                                 int,
                                 bool,
                                 const void *,
                                 const void *,
                                 const void *,
                                 float *,
                                 float *,
                                 void *,
                                 int,
                                 int) {
    throw std::runtime_error("libexperiment.so was built without GLIMMER_HINTS");
}
#endif

#include "norm.hpp"

// Post norm + residual + pre norm + half cast for 512 rows of 6656. The shape guard in norm-plan.hpp ran in
// the caller; this entry repeats the device guard and the one shape the kernel was verified for.
sycl::event glimmer_norm(sycl::queue & queue,
                         const float * x,
                         const float * w_post,
                         const float * res,
                         const float * w_pre,
                         float *       r,
                         void *        half_out,
                         float         eps_post,
                         float         eps_pre) {
    auto & q = checked_queue(&queue);
    if (!x || !w_post || !res || !w_pre || !r || !half_out || ((uintptr_t(half_out)) & 63)) {
        throw std::runtime_error("unsupported Glimmer norm input");
    }
    ++report.norm;
    return glimmer_norm_submit(q, x, w_post, res, w_pre, r, static_cast<sycl::half *>(half_out), 512, 6656, eps_post,
                               eps_pre);
}

#pragma once

// The program of one thread of the Q4_K int4 few-row kernel (q4-int4-plan.hpp states the arithmetic): 16 outputs (rows
// of the weight), all activation rows (G groups of 8), the 256-blocks of its chunks of K. The device kernel
// (q4-int4-rows.cpp) and the host emulation in tests/test-sycl-q4-int4.cpp instantiate this same text over their own
// Ops, so the offsets, the block and row bookkeeping and the order of the float sum are checked on the host.
//
// The float order of an output: K is cut into `chunks` ranges of blocks; a chunk is summed from zero in block order
// (per block u = fma(dot, s, sum * -m), F = fma(u, sa, F), with sa the scale of the row's 256 activations of the block);
// the chunk sums are added in chunk order. `parts` threads take the chunks in runs, so no bit depends on the split or on
// the rows of the pass.

#include "q4-int4-plan.hpp"

#include <cstdint>

#define GGML_SYCL_Q4_INT4_INLINE inline __attribute__((always_inline))
#if defined(__clang__)
#    define GGML_SYCL_Q4_INT4_UNROLL _Pragma("unroll")
#else
#    define GGML_SYCL_Q4_INT4_UNROLL _Pragma("GCC unroll 16")
#endif

namespace ggml_sycl_q4_int4 {

constexpr int QK       = ggml_sycl_q4_int4_qk;
constexpr int BLOCK_DW = (int) (ggml_sycl_q4_int4_block_bytes / 4);  // 4 of header (d|dmin, 12 scale bytes) first

// Where part p of `parts` starts in `blocks` items (p * blocks / parts): blocks of K over chunks, and chunks over
// parts. Both counts are 1 to 4 (ggml_sycl_q4_int4_chunks_max) and no divide is made, because every thread runs this a
// few times: for Xe2 the ESIMD compiler makes a call of a divide, also of one by the constant 3, and waits for every
// outstanding load before the call; a 64-bit divide is a loop of 64 steps. The third is a multiply and a shift, exact
// for p * blocks below 98304.
static_assert(ggml_sycl_q4_int4_chunks_max == 4, "part_begin divides by 1 to 4");

GGML_SYCL_Q4_INT4_INLINE int part_begin(int p, int parts, int blocks) {
    const uint32_t x = (uint32_t) p * (uint32_t) blocks;
    return (int) (parts == 4 ? x >> 2 : parts == 3 ? (x * 43691u) >> 17 : parts == 2 ? x >> 1 : x);
}

// The activation tiles a thread holds at once. With all of them loaded ahead the launches fit 256 registers up to 6
// groups of rows; above that the tiles are loaded one group at a time.
constexpr int tiles_held(int groups) {
    return groups <= 6 ? groups : 1;
}

// Ops supplies: Block (header and the eight 4-dword payload columns of 16 weight blocks), Nib (a dpas B operand),
// ATile (the two dpas A operands of 8 rows and 64 columns), Acc (int32 [8 rows][16 outputs]), Side (the sums of q and
// the scales of 8 rows in one block), Scale (s and m of the 16 outputs) and F (float [8][16]).
template <int G, bool Double, class Ops> struct tile_program {
    const Ops &         o;
    typename Ops::F     f[G];
    typename Ops::Block blk[Double ? 2 : 1];
    int                 first, limit;              // the blocks of this part
    int                 chunk, chunks, chunk_end;  // the chunk being summed, and the block behind its last

    GGML_SYCL_Q4_INT4_INLINE void compute(const typename Ops::Block & b, int ib) {
        typename Ops::Acc acc[G];
        GGML_SYCL_Q4_INT4_UNROLL
        for (int c = 0; c < 4; ++c) {
            typename Ops::Nib lo, hi;
            o.nibbles(b, c, lo, hi);  // columns 64c .. 64c + 31 and 64c + 32 .. 64c + 63
            typename Ops::ATile a[tiles_held(G)];
            if constexpr (tiles_held(G) == G) {
                GGML_SYCL_Q4_INT4_UNROLL
                for (int g = 0; g < G; ++g) {
                    o.load_a(a[g], ib, c, g);
                }
            }
            GGML_SYCL_Q4_INT4_UNROLL
            for (int g = 0; g < G; ++g) {
                typename Ops::ATile & tile = a[tiles_held(G) == G ? g : 0];
                if constexpr (tiles_held(G) != G) {
                    o.load_a(tile, ib, c, g);
                }
                o.template dpas<0>(acc[g], lo, tile, c == 0);
                o.template dpas<1>(acc[g], hi, tile, false);
            }
        }
        typename Ops::Scale s;
        o.scales(b, s);
        GGML_SYCL_Q4_INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            typename Ops::Side side;
            o.load_side(side, ib, g);
            o.add(f[g], acc[g], s, side);
        }
    }

    // The chunk that ends at block ib goes to shared local memory and the next starts from zero.
    GGML_SYCL_Q4_INT4_INLINE void end_chunk(int ib) {
        if (ib + 1 != chunk_end) {
            return;
        }
        GGML_SYCL_Q4_INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            o.put(chunk, g, G, f[g]);
            o.zero(f[g]);
        }
        ++chunk;
        chunk_end = part_begin(chunk + 1, chunks, o.blocks());
    }

    // Block ib, ib - first having the parity P. With two buffers the next block is loaded before this one is
    // multiplied.
    template <int P> GGML_SYCL_Q4_INT4_INLINE void step(int ib) {
        if constexpr (Double) {
            if (ib + 1 < limit) {
                o.load(blk[P ^ 1], ib + 1);
            }
            o.fetch_ahead(ib, limit);
            compute(blk[P], ib);
        } else {
            o.load(blk[0], ib);
            o.fetch_ahead(ib, limit);
            compute(blk[0], ib);
        }
        end_chunk(ib);
    }

    GGML_SYCL_Q4_INT4_INLINE void run(int part, int parts) {
        chunks               = ggml_sycl_q4_int4_chunks(o.blocks() * QK);
        chunk                = part_begin(part, parts, chunks);
        const int last_chunk = part_begin(part + 1, parts, chunks);
        first                = part_begin(chunk, chunks, o.blocks());
        limit                = part_begin(last_chunk, chunks, o.blocks());
        chunk_end            = part_begin(chunk + 1, chunks, o.blocks());
        GGML_SYCL_Q4_INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            o.zero(f[g]);
        }
        if constexpr (Double) {
            o.load(blk[0], first);
        }
        int ib = first;
        for (; ib + 1 < limit; ib += 2) {
            step<0>(ib);
            step<1>(ib + 1);
        }
        if (ib < limit) {
            step<0>(ib);
        }
        // Part 0 adds the chunk sums in their order and stores.
        o.barrier();
        if (part != 0) {
            return;
        }
        GGML_SYCL_Q4_INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            o.get(f[g], 0, g, G);
        }
        for (int c = 1; c < chunks; ++c) {
            GGML_SYCL_Q4_INT4_UNROLL
            for (int g = 0; g < G; ++g) {
                o.add_chunk(f[g], c, g, G);
            }
        }
        GGML_SYCL_Q4_INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            o.store(f[g], g);
        }
    }
};

template <int G, bool Double, class Ops> GGML_SYCL_Q4_INT4_INLINE void tile_run(const Ops & o, int part, int parts) {
    tile_program<G, Double, Ops> t{ o, {}, {}, 0, 0, 0, 0, 0 };
    t.run(part, parts);
}

// Two block buffers fit the register file up to 32 rows; above that a thread holds one.
constexpr bool double_buffered(int groups) {
    return groups <= 4;
}

}  // namespace ggml_sycl_q4_int4

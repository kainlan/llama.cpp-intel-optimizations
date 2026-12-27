// The program of one thread of the few-row kernel: 16 outputs (rows of the weight tensor), all activation rows
// (G groups of 8), the 256-blocks of one part of K. The device kernel (int4-rows.cpp) and the host emulation
// (int4-tile-host.hpp) instantiate this same text over their own Ops, so the offsets, the block and row bookkeeping,
// the accumulation order and the reduction of the parts are checked on the host.
#pragma once

#include "int4-math.hpp"

namespace int4 {

// Ops supplies: Block (header and the eight 4-dword payload columns of 16 weight blocks), Nib (a dpas B operand),
// ATile (the two dpas A operands of 8 rows and 64 columns), Acc (int32 [8 rows][16 outputs]), Sum (8 row sums),
// Scale (s and m of the 16 outputs) and F (float [8][16]).
template <int G, bool Double, class Ops> struct tile_program {
    const Ops &         o;
    typename Ops::F     f[G];
    typename Ops::Block blk[Double ? 2 : 1];
    int                 first, limit;

    INT4_INLINE void compute(const typename Ops::Block & b, int ib) {
        typename Ops::Acc acc[G];
        INT4_UNROLL
        for (int c = 0; c < 4; ++c) {
            typename Ops::Nib lo, hi;
            o.nibbles(b, c, lo, hi);  // columns 64c .. 64c + 31 and 64c + 32 .. 64c + 63
            typename Ops::ATile a[G];
            INT4_UNROLL
            for (int g = 0; g < G; ++g) {
                o.load_a(a[g], ib, c, g);
            }
            INT4_UNROLL
            for (int g = 0; g < G; ++g) {
                o.template dpas<0>(acc[g], lo, a[g], c == 0);
                o.template dpas<1>(acc[g], hi, a[g], false);
            }
        }
        typename Ops::Scale s;
        o.scales(b, s);
        INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            typename Ops::Sum sum;
            o.load_sum(sum, ib, g);
            o.add(f[g], acc[g], s, sum);
        }
    }

    // Block ib of this part, ib - first having the parity P. With two buffers the next block is loaded before this one
    // is multiplied.
    template <int P> INT4_INLINE void step(int ib) {
        if constexpr (Double) {
            if (ib + 1 < limit) {
                o.load(blk[P ^ 1], ib + 1);
            }
            o.prefetch(ib, limit);
            compute(blk[P], ib);
        } else {
            o.load(blk[0], ib);
            o.prefetch(ib, limit);
            compute(blk[0], ib);
        }
    }

    INT4_INLINE void run(int part, int parts) {
        first = part_begin(part, parts, o.blocks());
        limit = part_begin(part + 1, parts, o.blocks());
        INT4_UNROLL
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
        // Part 0 adds the other parts in their order and stores; the sum order is therefore fixed by `parts`.
        if (parts > 1) {
            INT4_UNROLL
            for (int g = 0; g < G; ++g) {
                o.put(part, g, G, f[g]);
            }
            o.barrier();
            if (part != 0) {
                return;
            }
            for (int p = 1; p < parts; ++p) {
                INT4_UNROLL
                for (int g = 0; g < G; ++g) {
                    o.add_part(f[g], p, g, G);
                }
            }
        }
        INT4_UNROLL
        for (int g = 0; g < G; ++g) {
            o.store(f[g], g);
        }
    }
};

template <int G, bool Double, class Ops> INT4_INLINE void tile_run(const Ops & o, int part, int parts) {
    tile_program<G, Double, Ops> t{ o, {}, {}, 0, 0 };
    t.run(part, parts);
}

// Two block buffers fit the register file up to 32 rows; above that a thread holds one.
constexpr bool double_buffered(int groups) {
    return groups <= 4;
}

}  // namespace int4

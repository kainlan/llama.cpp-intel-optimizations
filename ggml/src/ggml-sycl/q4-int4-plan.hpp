#pragma once

// Host decisions of the Q4_K int4 few-row route (q4-int4-rows.hpp, llama.cpp-54rz): the switch, which weights it
// takes, how K is split over threads and how much scratch a pass needs. No SYCL and no ggml here, so
// tests/test-sycl-q4-int4.cpp exercises every one of them.
//
// The route takes a dense MUL_MAT of a Q4_K weight with 2 to 63 rows of F32 activations (the kernels take 1 row as
// well). The activations are rounded to int8 with one scale per 256 columns, the rule of the CPU backend for Q4_K
// (quantize_row_q8_K), and the weight is used as it is stored: with all 8 sub-scales and sub-mins of a block equal,
// w = s q - m (q in 0..15) for the whole block, so an output is
//
//     y = sum over 256-blocks of sa * ( s * dot(qa, q) - m * sum(qa) )
//
// with dot exact in int32. That needs one scale and one minimum per 256 columns of the whole weight, which is decided
// once, from the host bytes, while they are uploaded (ggml_sycl_q4_int4_scan). One scale per row of activations is too
// coarse: on Glimmer 30B it gave a KL divergence of 0.0245 from exact f16 and 1.2 % more perplexity, one per 256
// columns 0.0024 and no more perplexity (llama.cpp-mshx, llama.cpp-tic4).
//
// A NaN or an infinity in an activation does not come out as NaN: the maximum skips a NaN, which then rounds to some
// int8 like any value, and a block whose maximum is infinite takes no scales and adds nothing. The CPU backend's
// quantize_row_q8_K loses a NaN too, but gives a block with an infinity an infinite scale, which puts NaN in its
// outputs.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The fused multiply-add of the two divisions below: rounded once, so never a contracted a * b + c.
#ifdef __SYCL_DEVICE_ONLY__
#    include <sycl/sycl.hpp>
#    define GGML_SYCL_Q4_INT4_FMA(a, b, c) sycl::fma((a), (b), (c))
#else
#    define GGML_SYCL_Q4_INT4_FMA(a, b, c) std::fma((a), (b), (c))
#endif

// Products of fewer rows keep the ordinary route: one-row graphs have their own fused kernels and replay, and on the
// card one row took 46.7 ms a pass here against 32.6 ms there, two rows were equal and three and more were faster here
// (B70, Glimmer 30B, llama.cpp-54rz).
constexpr int    ggml_sycl_q4_int4_rows_min    = 2;
constexpr int    ggml_sycl_q4_int4_rows_max    = 63;
constexpr int    ggml_sycl_q4_int4_qk          = 256;  // columns of a Q4_K block
constexpr size_t ggml_sycl_q4_int4_block_bytes = 144;  // block_q4_K: d, dmin, 12 scale bytes, 128 bytes of nibbles
// K is cut into this many parts (fewer when K has fewer blocks), each summed on its own and the sums added in their
// order, so the float order of an output depends on K alone: not on the rows of the pass and not on the split.
constexpr int    ggml_sycl_q4_int4_chunks_max  = 4;

// The two divisions of the rounding, correctly rounded on any device. A card's own division is only good to 2.5 units
// in the last place: its code is built at the library's link, which passes no correct-rounding option, and adding one
// there would change the divisions and square roots of the other prompt kernels. So the quotient is refined with fma,
// which is exact everywhere: one Newton step on the reciprocal, then Markstein's correction. y is any start within 4
// units in the last place of 1 / b (1.f / b on the device). test-sycl-q4-int4 checks every significand of b.
inline __attribute__((always_inline)) float ggml_sycl_q4_int4_div127(float b, float y) {
    y             = GGML_SYCL_Q4_INT4_FMA(GGML_SYCL_Q4_INT4_FMA(-b, y, 1.f), y, y);
    const float q = 127.f * y;
    return GGML_SYCL_Q4_INT4_FMA(GGML_SYCL_Q4_INT4_FMA(-b, q, 127.f), y, q);
}

// The same for 1 / b. The one significand the correction cannot settle is all ones: there 1 / b lies just above the
// middle of two floats, and the upper one is the answer.
inline __attribute__((always_inline)) float ggml_sycl_q4_int4_recip(float b, float y) {
    const uint32_t u = __builtin_bit_cast(uint32_t, b);
    if ((u & 0x7fffffu) == 0x7fffffu) {
        return __builtin_bit_cast(float, ((253u - (u >> 23)) << 23) | 1u);
    }
    y = GGML_SYCL_Q4_INT4_FMA(GGML_SYCL_Q4_INT4_FMA(-b, y, 1.f), y, y);
    return GGML_SYCL_Q4_INT4_FMA(GGML_SYCL_Q4_INT4_FMA(-b, y, 1.f), y, y);
}

// A block of 256 activations takes scales when its largest magnitude is in [2^-118, 2^118]: then amax, both scales and
// both starts are normal numbers, so a device that flushes subnormals to zero gives the host's bits (a subnormal value
// of such a block rounds to 0 either way). Outside (a zero block, or magnitudes no model makes) both scales are 0, which
// is what upstream gives a zero block.
constexpr float ggml_sycl_q4_int4_amax_min = 0x1p-118f;
constexpr float ggml_sycl_q4_int4_amax_max = 0x1p118f;

// The scales of one block of 256 activations whose largest magnitude is amax: q = rint(x * iscale) and x is about
// scale * q. scale * q is, bit for bit, d * qs of quantize_row_q8_K, which scales by the signed extreme to -127: that
// only flips the sign of both. Kernel and host use this one text.
inline __attribute__((always_inline)) float ggml_sycl_q4_int4_iscale(float amax) {
    const bool scaled = amax >= ggml_sycl_q4_int4_amax_min && amax <= ggml_sycl_q4_int4_amax_max;
    return scaled ? ggml_sycl_q4_int4_div127(amax, 1.f / amax) : 0.f;
}

inline __attribute__((always_inline)) float ggml_sycl_q4_int4_scale(float iscale) {
    return iscale > 0.f ? ggml_sycl_q4_int4_recip(iscale, 1.f / iscale) : 0.f;
}

// Whether the route runs when GGML_SYCL_Q4_K_INT4_ROWS is not set. It stays off until the quality of int8 activations
// is measured on a model. Making the route the default is this one line; the variable then only switches it off.
constexpr bool ggml_sycl_q4_int4_default_on = false;

enum ggml_sycl_q4_int4_switch {
    GGML_SYCL_Q4_INT4_SWITCH_UNSET,
    GGML_SYCL_Q4_INT4_SWITCH_OFF,
    GGML_SYCL_Q4_INT4_SWITCH_ON,
    GGML_SYCL_Q4_INT4_SWITCH_BAD,
};

// GGML_SYCL_Q4_K_INT4_ROWS: "1" is on, "0" is off, unset or empty is unset; anything else is reported.
inline ggml_sycl_q4_int4_switch ggml_sycl_q4_int4_parse_switch(const char * value) {
    if (!value || !*value) {
        return GGML_SYCL_Q4_INT4_SWITCH_UNSET;
    }
    if (std::strcmp(value, "0") == 0) {
        return GGML_SYCL_Q4_INT4_SWITCH_OFF;
    }
    return std::strcmp(value, "1") == 0 ? GGML_SYCL_Q4_INT4_SWITCH_ON : GGML_SYCL_Q4_INT4_SWITCH_BAD;
}

// An unset or unreadable value takes the default.
inline bool ggml_sycl_q4_int4_switch_on(ggml_sycl_q4_int4_switch s) {
    return s == GGML_SYCL_Q4_INT4_SWITCH_ON || (ggml_sycl_q4_int4_default_on && s != GGML_SYCL_Q4_INT4_SWITCH_OFF);
}

// Whether the 8 sub-scales and the 8 sub-mins of a block are equal, from its 12 scale bytes (get_scale_min_k4,
// ggml-quants.c). With scale code sc and min code mn (6 bits each) the bytes are fixed: 0..3 hold sc with its two
// high bits repeated above, 4..7 the same for mn, and 8..11 the low four bits of both.
inline bool ggml_sycl_q4_int4_block_uniform(const uint8_t * scales) {
    const unsigned sc = scales[0] & 63u;
    const unsigned mn = scales[4] & 63u;
    uint8_t        want[12];
    for (int j = 0; j < 4; ++j) {
        want[j]     = (uint8_t) (sc | ((sc >> 4) << 6));
        want[j + 4] = (uint8_t) (mn | ((mn >> 4) << 6));
        want[j + 8] = (uint8_t) ((sc & 15u) | ((mn & 15u) << 4));
    }
    return std::memcmp(scales, want, sizeof(want)) == 0;
}

// Whether every block of one weight is uniform, decided while the weight's bytes pass through the upload, which may
// hand them over in several pieces in order. A piece that does not continue the one before it leaves the weight
// refused, as does any write that is not the whole weight from its first byte.
struct ggml_sycl_q4_int4_scan {
    enum state : uint8_t {
        EMPTY,    // nothing seen
        PARTIAL,  // uniform up to `fed`
        UNIFORM,  // the whole weight, every block uniform
        MIXED,    // a block with unequal sub-scales or sub-mins
        BROKEN,   // the pieces did not make up the weight
    };

    state    at  = EMPTY;
    uint64_t fed = 0;
    uint8_t  head[16];  // d, dmin and the scale bytes of a block that a piece boundary cuts

    void invalidate() { at = BROKEN; }

    bool uniform() const { return at == UNIFORM; }

    // Whether the whole weight has been judged: a second read of the same bytes would say the same.
    bool decided() const { return at == UNIFORM || at == MIXED; }

    // Bytes [offset, offset + size) of a weight of `total` bytes.
    void feed(const void * data, uint64_t offset, uint64_t size, uint64_t total) {
        if (offset == 0) {
            at  = PARTIAL;
            fed = 0;
        }
        if (at == MIXED && offset == fed) {
            fed += size;  // decided; the rest of the upload changes nothing
            return;
        }
        if (at != PARTIAL || offset != fed || !data || total % ggml_sycl_q4_int4_block_bytes != 0 || size > total ||
            offset > total - size) {
            at = BROKEN;
            return;
        }
        const uint8_t * bytes = static_cast<const uint8_t *>(data);
        const uint64_t  end   = offset + size;
        for (uint64_t block = offset / ggml_sycl_q4_int4_block_bytes; block * ggml_sycl_q4_int4_block_bytes < end;
             ++block) {
            const uint64_t first = block * ggml_sycl_q4_int4_block_bytes;
            const uint64_t lo    = first > offset ? first : offset;
            const uint64_t hi    = first + sizeof(head) < end ? first + sizeof(head) : end;
            if (hi <= lo) {
                continue;  // the piece starts behind this block's header
            }
            std::memcpy(head + (lo - first), bytes + (lo - offset), hi - lo);
            if (hi == first + sizeof(head) && !ggml_sycl_q4_int4_block_uniform(head + 4)) {
                at = MIXED;
                break;
            }
        }
        fed = end;
        if (at == PARTIAL && fed == total) {
            at = UNIFORM;
        }
    }
};

// Parts of K (one thread each per 16 outputs) and the blocks fetched ahead into L2.
struct ggml_sycl_q4_int4_split {
    int parts;
    int prefetch;
};

// Groups of 8 rows: the rows of one dpas.
constexpr int ggml_sycl_q4_int4_groups(int rows) {
    return (rows + 7) / 8;
}

constexpr int ggml_sycl_q4_int4_chunks(int k) {
    return k / ggml_sycl_q4_int4_qk < ggml_sycl_q4_int4_chunks_max ? k / ggml_sycl_q4_int4_qk :
                                                                     ggml_sycl_q4_int4_chunks_max;
}

// The fewest 256-blocks a thread should run over, when there are threads enough without more parts.
constexpr int ggml_sycl_q4_int4_run_min = 12;

// The split of a product on a device of `units` execution units. The kernels use the large register file, so a unit
// runs 4 of their threads; a product of one part has a thread per 16 outputs.
//  - As many 16-output tiles as threads or more: as many parts as K allows, so the threads that finish last are short.
//  - Fewer: parts only while each keeps a run of ggml_sycl_q4_int4_run_min blocks (a short run spends its time starting
//    and in the reduction), and then as many as it takes to give a quarter of the threads work.
// The constants are from the sweep on the Arc Pro B70 (256 units, 2026-12-26, llama.cpp-54rz; prefetch 2 was best or
// equal at every shape), whose best part count this gives for the six product shapes of Glimmer 30B. Other devices
// follow the rule; they were not swept. The split changes speed only, never a bit of the result.
// A thread of a part also holds chunks * groups * 512 B of the work-group's shared local memory, so more rows need more
// parts to keep that at or below 4 KiB a thread.
inline ggml_sycl_q4_int4_split ggml_sycl_q4_int4_pick_split(int k, int n, int rows, int units) {
    const int chunks = ggml_sycl_q4_int4_chunks(k), blocks = k / ggml_sycl_q4_int4_qk, tiles = n / 16;
    const int threads = 4 * units, groups = ggml_sycl_q4_int4_groups(rows);
    int       parts = chunks;
    if (tiles < threads) {
        parts = 1;
        while (parts * 2 <= chunks && blocks / (parts * 2) >= ggml_sycl_q4_int4_run_min) {
            parts *= 2;
        }
        while (parts * 2 <= chunks && tiles * parts < threads / 4) {
            parts *= 2;
        }
    }
    const int least = groups <= 2 ? 1 : groups <= 4 ? 2 : 4;
    if (parts < least) {
        parts = least;
    }
    return { parts < chunks ? parts : chunks, 2 };
}

// The scratch of one rounded activation input of `rows` rows and k columns, byte offsets from a 64-byte aligned base:
// q int8 [rows][k], then the side data float [k / 256][groups][16], for every block and group of 8 rows the 8 sums of q
// and the 8 scales.
struct ggml_sycl_q4_int4_scratch {
    size_t side;
    size_t bytes;
};

constexpr size_t ggml_sycl_q4_int4_align(size_t n) {
    return (n + 63) & ~size_t(63);
}

inline ggml_sycl_q4_int4_scratch ggml_sycl_q4_int4_scratch_layout(int k, int rows) {
    const size_t              blocks = (size_t) (k / ggml_sycl_q4_int4_qk);
    ggml_sycl_q4_int4_scratch s{};
    s.side  = ggml_sycl_q4_int4_align((size_t) rows * k);
    s.bytes = s.side + ggml_sycl_q4_int4_align(blocks * ggml_sycl_q4_int4_groups(rows) * 16 * sizeof(float));
    return s;
}

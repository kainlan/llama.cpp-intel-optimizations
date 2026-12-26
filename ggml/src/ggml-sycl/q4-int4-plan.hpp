#pragma once

// Host decisions of the Q4_K int4 few-row route (q4-int4-rows.hpp, llama.cpp-54rz): the switch, which weights it
// takes, how K is split over threads and how much scratch a pass needs. No SYCL and no ggml here, so
// tests/test-sycl-q4-int4.cpp exercises every one of them.
//
// The route takes a dense MUL_MAT of a Q4_K weight with 2 to 63 rows of F32 activations (the kernels take 1 row as
// well). The activations are rounded
// to int8 with one fp16 scale per row, and the weight is used as it is stored: with all 8 sub-scales and sub-mins of a
// block equal, w = s q - m (q in 0..15) for the whole block, so an output is
//
//     y = sa * sum over 256-blocks of ( s * dot(qa, q) - m * sum(qa) )
//
// with dot exact in int32. That needs one scale and one minimum per 256 columns of the whole weight, which is decided
// once, from the host bytes, while they are uploaded (ggml_sycl_q4_int4_scan).

#include <cstddef>
#include <cstdint>
#include <cstring>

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

// The nearest fp16 value (ties to even) of a finite x >= 0, as float. Kernel and host use this one text.
inline __attribute__((always_inline)) float ggml_sycl_q4_int4_fp16_round(float x) {
    if (x > 65504.f) {
        x = 65504.f;
    }
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    const int      e = (int) (u >> 23) - 127;
    if (e < -25) {
        return 0.f;  // below half of the smallest fp16 subnormal
    }
    // Bits of the 24-bit significand that fp16 drops: 13 for a normal fp16, more for a subnormal one.
    const int      shift = e < -14 ? -1 - e : 13;
    const uint32_t sig   = (u & 0x7fffffu) | 0x800000u;
    const uint32_t half  = 1u << (shift - 1);
    const uint32_t rem   = sig & ((1u << shift) - 1u);
    uint32_t       m     = sig >> shift;
    if (rem > half || (rem == half && (m & 1u))) {
        ++m;
    }
    const int      k = e - 23 + shift;  // >= -24
    const uint32_t p = (uint32_t) (k + 127) << 23;
    return (float) m * __builtin_bit_cast(float, p);
}

// The scale of one activation row whose largest magnitude is amax: fp16(max(amax / 127, 2^-24)), as
// qat_quantization_spec.json stores it.
inline __attribute__((always_inline)) float ggml_sycl_q4_int4_row_scale(float amax) {
    float s = amax / 127.f;
    if (s < 0x1p-24f) {
        s = 0x1p-24f;
    }
    return ggml_sycl_q4_int4_fp16_round(s);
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

// From the card sweep of 2026-12-26 on the Arc Pro B70 (split 1, 2, 4, 8, 16 and prefetch 0, 1, 2, 4 at 8 and 16
// rows), by shape and row count; other shapes take as many parts as fill about 2048 threads. A thread of a part holds
// chunks * groups * 512 B of the work-group's shared local memory, so more rows need more parts to keep that at or
// below 4 KiB a thread. The split changes speed only, never a bit of the result.
inline ggml_sycl_q4_int4_split ggml_sycl_q4_int4_pick_split(int k, int n, int rows) {
    const int               groups = ggml_sycl_q4_int4_groups(rows);
    const bool              few    = rows <= 11;
    ggml_sycl_q4_int4_split split  = { 1, 0 };
    if (k == 6656 && n == 19968) {
        split = few ? ggml_sycl_q4_int4_split{ 1, 2 } : ggml_sycl_q4_int4_split{ 4, 2 };
    } else if (k == 19968 && n == 6656) {
        split = few ? ggml_sycl_q4_int4_split{ 1, 2 } : ggml_sycl_q4_int4_split{ 2, 2 };
    } else if (k == 6656 && n == 4096) {
        split = { 4, 0 };
    } else if (k == 4096 && n == 6656) {
        split = few ? ggml_sycl_q4_int4_split{ 4, 0 } : ggml_sycl_q4_int4_split{ 2, 0 };
    } else {
        while (split.parts * 2 <= ggml_sycl_q4_int4_chunks(k) && (int64_t) (n / 16) * split.parts < 2048) {
            split.parts *= 2;
        }
    }
    const int least = groups <= 2 ? 1 : groups <= 4 ? 2 : 4;
    if (split.parts < least) {
        split.parts = least;
    }
    if (split.parts > ggml_sycl_q4_int4_chunks(k)) {
        split.parts = ggml_sycl_q4_int4_chunks(k);
    }
    return split;
}

// The scratch of one rounded activation input of `rows` rows and k columns, byte offsets from a 64-byte aligned base:
// q int8 [rows][k], sa float [mr] (the row scales), sum float [k / 256][mr] (the sum of each row's q per block) and
// block_max float [rows][k / 256] (work space of the rounding). mr is rows rounded up to 8.
struct ggml_sycl_q4_int4_scratch {
    size_t sa;
    size_t sum;
    size_t block_max;
    size_t bytes;
};

constexpr size_t ggml_sycl_q4_int4_align(size_t n) {
    return (n + 63) & ~size_t(63);
}

inline ggml_sycl_q4_int4_scratch ggml_sycl_q4_int4_scratch_layout(int k, int rows) {
    const size_t              mr = (size_t) 8 * ggml_sycl_q4_int4_groups(rows);
    const size_t              kb = (size_t) (k / ggml_sycl_q4_int4_qk);
    ggml_sycl_q4_int4_scratch s{};
    s.sa        = ggml_sycl_q4_int4_align((size_t) rows * k);
    s.sum       = s.sa + ggml_sycl_q4_int4_align(mr * sizeof(float));
    s.block_max = s.sum + ggml_sycl_q4_int4_align(kb * mr * sizeof(float));
    s.bytes     = s.block_max + ggml_sycl_q4_int4_align((size_t) rows * kb * sizeof(float));
    return s;
}

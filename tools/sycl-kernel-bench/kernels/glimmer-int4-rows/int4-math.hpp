// Integer form of a Q4_K weight x int8 activation product for a weight with ONE scale and minimum per 256 columns of
// an output (all 8 sub-scales and sub-mins of a Q4_K block equal; int4-ref.hpp one_scale()). Then w = s q - m with
// q in 0..15, and with the activation of a row as a = sa qa (qa int8)
//
//     y = sa * sum over 256-blocks of ( s * dot(qa, q) - m * sum(qa) )
//
// dot is exact int32 over 256 columns. Plain C++: host, plain SYCL and ESIMD code all include it.
#pragma once

#include <cstdint>

#define INT4_INLINE inline __attribute__((always_inline))
#if defined(__clang__)
#    define INT4_UNROLL _Pragma("unroll")
#else
#    define INT4_UNROLL _Pragma("GCC unroll 16")
#endif

namespace int4 {

constexpr int   QK        = 256;  // columns of a Q4_K block
constexpr int   BLOCK_DW  = 36;   // dwords of block_q4_K: d|dmin, 12 scale bytes, 128 bytes of nibbles
constexpr int   ROWS_MAX  = 64;
constexpr float SCALE_MIN = 0x1p-24f;

// The nearest fp16 value (ties to even) of a finite x >= 0, as float. The training recipe stores the activation scale
// as fp16 (qat_quantization_spec.json: scale = fp16(max(amax / 127, 2^-24))).
INT4_INLINE float fp16_round(float x) {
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

// The scale of one activation row whose largest magnitude is amax.
INT4_INLINE float row_scale(float amax) {
    float s = amax / 127.f;
    if (s < SCALE_MIN) {
        s = SCALE_MIN;
    }
    return fp16_round(s);
}

// Block range of part p of `parts` over `blocks` 256-blocks.
INT4_INLINE int part_begin(int p, int parts, int blocks) {
    return (int) (((uint32_t) p * (uint32_t) blocks) / (uint32_t) parts);  // 32 bits: it runs in every thread
}

// Groups of 8 rows: the rows of one dpas.
INT4_INLINE int row_groups(int rows) {
    return (rows + 7) / 8;
}

}  // namespace int4

#pragma once

// One NVFP4 block of 64 values (36 B): the bytes quantize_row_nvfp4_ref() (ggml-quants.c) writes, computed so a SYCL
// kernel and the host give the same ones. A quantized KV cache is written on either side and moved between them.
//
// Device code is built with a relaxed floating-point model, so nothing here depends on one: the scale's division by 6
// is done in integers, and NaN and infinity are found by their bits. Includes no SYCL and no ggml header.

#include <cstddef>
#include <cstdint>

namespace ggml_sycl {
namespace nvfp4 {

constexpr int    BLOCK_VALUES = 64;
constexpr int    SUB_VALUES   = 16;                        // one scale each
constexpr int    N_SUB        = BLOCK_VALUES / SUB_VALUES;
constexpr size_t BLOCK_BYTES  = N_SUB + BLOCK_VALUES / 2;  // the scales, then the 4-bit values

inline uint32_t bits_of(float x) {
    return __builtin_bit_cast(uint32_t, x);
}

inline float float_of(uint32_t bits) {
    return __builtin_bit_cast(float, bits);
}

// The UE4M3 scale code of a sub-block whose largest magnitude has these bits: the code of amax / 6, with the quotient
// rounded to the nearest float first.
inline uint8_t scale_code(uint32_t amax_bits) {
    if (amax_bits >= 0x7f800000u) {
        return 0x7E;  // infinity
    }
    if (amax_bits < 0x35800000u) {
        return 0;  // below 2^-20, far under the smallest scale
    }
    // amax = m * 2^e with m in [2^23, 2^24). The shift puts m * 2^shift / 6 in the same range, and the quotient is
    // never a tie, because m * 2^shift is even.
    const uint32_t m     = (amax_bits & 0x7fffffu) | 0x800000u;
    const int      e     = static_cast<int>(amax_bits >> 23) - 150;
    const int      shift = m < 0xC00000u ? 3 : 2;
    const uint32_t qm    = ((m << shift) + 3) / 6;
    const uint32_t qbits = (static_cast<uint32_t>(e - shift + 150) << 23) | (qm & 0x7fffffu);

    int exp = static_cast<int>(qbits >> 23) - 127 + 7;
    if (exp >= 15) {
        return 0x7E;
    }
    if (exp <= 0) {
        // subnormal code: man * 2^-9
        int man = static_cast<int>(float_of(qbits) * 512.0f + 0.5f);
        man     = man > 7 ? 7 : man;
        return man < 1 ? 0 : static_cast<uint8_t>(man);
    }
    int man = static_cast<int>((qbits >> 20) & 0x7u) + static_cast<int>((qbits >> 19) & 0x1u);
    if (man > 7) {
        man = 0;
        if (++exp >= 15) {
            return 0x7E;
        }
    }
    return static_cast<uint8_t>((exp << 3) | man);
}

// The value one unit of the 4-bit table stands for: ggml_ue4m3_to_fp32(), which is half the coded scale.
inline float scale_value(uint8_t code) {
    if (code == 0 || code == 0x7F) {
        return 0.0f;
    }
    const int exp = (code >> 3) & 0xF;
    const int man = code & 0x7;
    if (exp == 0) {
        return static_cast<float>(man) * (1.0f / 1024.0f);
    }
    return static_cast<float>(8 + man) * float_of(static_cast<uint32_t>(exp - 11 + 127) << 23);
}

// The table entry (kvalues_fp4) of a 4-bit value.
inline float table_value(uint8_t nibble) {
    const int i   = nibble & 0x7;
    const int mag = i < 5 ? i : (i == 7 ? 12 : 2 * i - 4);  // 0 1 2 3 4 6 8 12
    return static_cast<float>((nibble & 0x8) != 0 ? -mag : mag);
}

// The 4-bit value of x under scale value d: the first table entry nearest to x.
inline uint8_t value_code(float x, float d) {
    const uint32_t bits = bits_of(x);
    const uint32_t abs  = bits & 0x7fffffffu;
    if (abs >= 0x7f800000u) {
        return 0;  // no entry is nearer to infinity or NaN than 0
    }
    const float ax       = float_of(abs);
    uint8_t     best     = 0;
    float       best_err = ax;
    for (uint8_t i = 1; i < 8; ++i) {
        const float diff = table_value(i) * d - ax;
        const float err  = float_of(bits_of(diff) & 0x7fffffffu);
        if (err < best_err) {
            best     = i;
            best_err = err;
        }
    }
    return best != 0 && (bits >> 31) != 0 ? static_cast<uint8_t>(best | 0x8) : best;
}

// Quantizes BLOCK_VALUES floats to the BLOCK_BYTES of one block.
inline void encode_block(const float * x, uint8_t * out) {
    for (int s = 0; s < N_SUB; ++s) {
        const float * xs   = x + s * SUB_VALUES;
        uint32_t      amax = 0;
        for (int j = 0; j < SUB_VALUES; ++j) {
            const uint32_t abs = bits_of(xs[j]) & 0x7fffffffu;
            if (abs <= 0x7f800000u && abs > amax) {  // NaN takes no part
                amax = abs;
            }
        }
        const uint8_t code = scale_code(amax);
        const float   d    = scale_value(code);

        out[s] = code;
        for (int j = 0; j < SUB_VALUES / 2; ++j) {
            out[N_SUB + s * (SUB_VALUES / 2) + j] =
                static_cast<uint8_t>(value_code(xs[j], d) | (value_code(xs[SUB_VALUES / 2 + j], d) << 4));
        }
    }
}

// Dequantizes one block to BLOCK_VALUES floats, as dequantize_row_nvfp4() does.
inline void decode_block(const uint8_t * in, float * x) {
    for (int s = 0; s < N_SUB; ++s) {
        const float d = scale_value(in[s]);
        for (int j = 0; j < SUB_VALUES / 2; ++j) {
            const uint8_t q                        = in[N_SUB + s * (SUB_VALUES / 2) + j];
            x[s * SUB_VALUES + j]                  = table_value(q & 0xF) * d;
            x[s * SUB_VALUES + SUB_VALUES / 2 + j] = table_value(q >> 4) * d;
        }
    }
}

}  // namespace nvfp4
}  // namespace ggml_sycl

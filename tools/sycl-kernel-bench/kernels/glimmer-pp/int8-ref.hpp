#pragma once

// Host reference for the Q4_K x int8 trial (std only: no SYCL, no ggml). Three things live here:
//  - ref_dot: the true value of one output, sum over K of dequantised Q4_K weight x (q * d) activation, in double;
//  - emulate: the device algorithm in the same arithmetic (int16 products, exact int32 sums, fp16 minimum term),
//    with the first-order error bound that arithmetic allows;
//  - quantize_block: the device quantiser's rule (iscale = 127 / amax, rne, clamp 127).
// int8-ref-check.cpp ties ref_dot to ggml_vec_dot_q4_K_q8_K_generic; replay.cpp uses these on the real operands.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace int8_ref {

constexpr int QK    = 256;
constexpr int BYTES = 144;  // one Q4_K block: d, dmin (half), 12 scale bytes, 128 nibble bytes

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float          v;
    if (e == 0) {
        v = std::ldexp(float(m), -24);
    } else if (e == 31) {
        v = m ? NAN : INFINITY;
    } else {
        v = std::ldexp(float(1024 + m), int(e) - 25);
    }
    return sign ? -v : v;
}

// Round to nearest even binary16 and back (finite inputs below 65520; the operands here stay far inside).
inline float half_round(float x) {
    if (x == 0.f || !std::isfinite(x)) {
        return x;
    }
    int e;
    std::frexp(x, &e);  // |x| in [2^(e-1), 2^e)
    const int ulp = (e - 1 < -14 ? -14 : e - 1) - 10;
    return std::ldexp(std::nearbyint(std::ldexp(x, -ulp)), ulp);
}

// get_scale_min_k4 of ggml: the 6-bit scale and minimum of group j.
inline void scale_min(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Weight nibble of element k (0..255) of a block: chunk c = k / 64 holds group 2c in the low and 2c+1 in the high nibble.
inline int nibble(const uint8_t * b, int k) {
    const uint8_t byte = b[16 + 32 * (k / 64) + (k % 32)];
    return ((k / 32) & 1) ? (byte >> 4) : (byte & 15);
}

struct result {
    double value;  // exact, or the emulated device value
    double bound;  // first-order error bound of the emulated value against the exact one (0 for the exact)
    double fp32;   // noise of the fp32 accumulation alone: how far a faithful device run may stray from the emulation
};

// The true value: sum over blocks of da * (d * sum_g sc_g * sum q_w * q_a - dmin * sum_g mn_g * sum q_a).
// wrow = K / 256 Q4_K blocks of one output column, qa = K int8, da = one scale per 256 columns.
inline double ref_dot(const uint8_t * wrow, const int8_t * qa, const float * da, int K) {
    double total = 0;
    for (int b = 0; b < K / QK; ++b) {
        const uint8_t * w = wrow + size_t(b) * BYTES;
        uint16_t        hd, hm;
        std::memcpy(&hd, w, 2);
        std::memcpy(&hm, w + 2, 2);
        const double d = half_to_float(hd), dmin = half_to_float(hm);
        double       dotq = 0, dotm = 0;
        for (int g = 0; g < 8; ++g) {
            int sc, mn;
            scale_min(w + 4, g, sc, mn);
            long pq = 0, sa = 0;
            for (int k = 32 * g; k < 32 * g + 32; ++k) {
                pq += long(nibble(w, k)) * qa[size_t(b) * QK + k];
                sa += qa[size_t(b) * QK + k];
            }
            dotq += double(sc) * double(pq);
            dotm += double(mn) * double(sa);
        }
        total += double(da[b]) * (d * dotq - dmin * dotm);
    }
    return total;
}

// The device algorithm. neg adds 7 to the scale of block 0, group 3 in the integer path only (MODE_NEG).
// Integer path: per group P = sum 32 (q_w - 8) * q_a fits int16 (<= 32512); scaled by sc and summed over the 8
// groups it is exact in int32 (< 2^24, so also exact as float). The minimum term is
// sum_g half(da * sum q_a) * half(cm_g), cm_g = 8 d sc_g - dmin mn_g, through an fp16 dpas into an fp32 accumulator.
inline result emulate(const uint8_t * wrow, const int8_t * qa, const float * da, int K, bool neg = false) {
    float  acc = 0;
    double l1 = 0, bound = 0;
    for (int b = 0; b < K / QK; ++b) {
        const uint8_t * w = wrow + size_t(b) * BYTES;
        uint16_t        hd, hm;
        std::memcpy(&hd, w, 2);
        std::memcpy(&hm, w + 2, 2);
        const float d = half_to_float(hd), dmin = half_to_float(hm);
        int         acci  = 0;
        float       mterm = 0;
        for (int g = 0; g < 8; ++g) {
            int sc, mn;
            scale_min(w + 4, g, sc, mn);
            int p = 0, sa = 0;
            for (int k = 32 * g; k < 32 * g + 32; ++k) {
                p += (nibble(w, k) - 8) * qa[size_t(b) * QK + k];
                sa += qa[size_t(b) * QK + k];
            }
            const int sci = sc + ((neg && b == 0 && g == 3) ? 7 : 0);
            acci += sci * p;
            const float cm = d * 8.f * float(sc) - dmin * float(mn);
            const float gh = half_round(da[b] * float(sa)), ch = half_round(cm);
            mterm += gh * ch;
            bound += double(std::fabs(gh) * std::fabs(ch)) * (1.01 / 1024.0);
            l1 += double(std::fabs(gh) * std::fabs(ch));
        }
        const float scale = d * da[b];
        acc += float(acci) * scale + mterm;
        l1 += std::fabs(double(acci) * double(scale));
    }
    // fp32 accumulation: the same worst-case rounding budget as `noise` below.
    bound += (3.0 * (K / QK) + 4.0) * std::ldexp(1.0, -24) * l1;
    // up to three fp32 roundings per block (scale mad, minimum dpas, accumulate), each half an ulp of the partial sum
    const double noise = (3.0 * (K / QK) + 4.0) * std::ldexp(1.0, -24) * l1;
    return { double(acc), bound, noise };
}

// The quantiser of the device: one 256-block. Returns d = 1 / iscale (0 for an all-zero block).
inline float quantize_block(const float * x, int8_t * q) {
    float amax = 0;
    for (int k = 0; k < QK; ++k) {
        amax = std::fmax(amax, std::fabs(x[k]));
    }
    if (amax == 0.f) {
        std::memset(q, 0, QK);
        return 0.f;
    }
    const float iscale = 127.f / amax;
    for (int k = 0; k < QK; ++k) {
        int v = int(std::nearbyintf(x[k] * iscale));
        v     = v > 127 ? 127 : (v < -127 ? -127 : v);
        q[k]  = int8_t(v);
    }
    return 1.f / iscale;
}

}  // namespace int8_ref

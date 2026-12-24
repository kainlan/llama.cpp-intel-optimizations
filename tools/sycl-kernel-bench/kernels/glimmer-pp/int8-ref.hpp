#pragma once

// Host reference for the Q4_K x int8 trial (std only: no SYCL, no ggml). Three things live here:
//  - ref_dot: the true value of one output, sum over K of dequantised Q4_K weight x (q * d) activation, in double;
//  - emulate: the device algorithm in the same arithmetic (weights expanded to int8 with one scale per 256 block,
//    exact int32 chain, fp32 accumulation), with the error bounds that arithmetic allows;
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

// The weight rule of the int8 chain. One Q4_K block of one output column becomes 256 signed bytes n[k] with ONE
// scale dw (a float), so the dequantised weight is n * dw. In 8.8 fixed point, per group g of 32 elements:
//   ds_g = d * sc_g, dm_g = dmin * mn_g          (weight of nibble q in group g is ds_g * q - dm_g)
//   amax = max over the 8 groups of max(|15 ds_g - dm_g|, |dm_g|)   (the two ends of every group)
//   dw   = amax / 127,  s = 32512 * (1 / amax)   (32512 = 127 * 256)
//   a_g  = rne(ds_g * s),  b_g = rne(128 - dm_g * s)             (16-bit integers; 128 is the rounding half step)
//   v    = q * a_g + b_g  (16-bit wrapping arithmetic),  n = v >> 8 (arithmetic: the high byte of v)
// v / 256 is the weight in units of dw plus a half, so n is the weight rounded half up; a and b carry rounding errors
// of at most half a unit of 1/256 each (15 * 0.5 + 0.5 over 256 = 0.031 step at q = 15), so n stands within 0.531 step
// of the weight, and the true v never leaves -32392 .. 32648 so the 16 bits hold it and n stays in -127..127. A zero
// block (amax == 0) gives dw = 0, a = 0, b = 128 and n = 0 for every element, never NaN. `neg` adds 7 to the scale of
// group 3 (MODE_NEG; the caller says whether this is block 0). `amb[k]` marks an element whose n changes when a or b of
// its group is rounded the other way, which the device may do where 256 * A or 256 * B lies within the evaluation noise
// of a half integer (its reciprocal and fused multiply-adds are not required to match the host's last bit).
constexpr float TIE_REL = 1.5e-6f;  // relative noise of s * ds and s * dm
constexpr float TIE_ABS = 1e-4f;

struct block_weights {
    float  dw;
    int8_t n[QK];
    bool   amb[QK];
};

// The fixed-point pair of one group and the pair rounded the other way where the rounding is within the noise.
struct group_fixed {
    int a, b, a_alt, b_alt;
};

inline int round_alt(float x, int r, float tol) {
    const float fl = std::floor(x);
    if (std::fabs(x - fl - 0.5f) >= tol) {
        return r;
    }
    return r == int(fl) ? int(fl) + 1 : int(fl);
}

inline group_fixed make_group_fixed(float ds, float dm, float s) {
    group_fixed g;
    const float xa = ds * s, xb = 128.f - dm * s;
    g.a     = int(std::nearbyint(xa));
    g.b     = int(std::nearbyint(xb));
    g.a_alt = round_alt(xa, g.a, TIE_REL * std::fabs(xa) + TIE_ABS);
    g.b_alt = round_alt(xb, g.b, TIE_REL * (std::fabs(dm * s) + 128.f) + TIE_ABS);
    return g;
}

// n of nibble q under the 16-bit wrapping arithmetic of the device.
inline int fixed_n(int q, int a, int b) {
    const uint16_t v = uint16_t(q * a + b);
    return int(int16_t(v)) >> 8;
}

inline void expand_block(const uint8_t * w, bool neg, block_weights & out) {
    uint16_t hd, hm;
    std::memcpy(&hd, w, 2);
    std::memcpy(&hm, w + 2, 2);
    const float d = half_to_float(hd), dmin = half_to_float(hm);
    float       ds[8], dm[8], amax = 0.f;
    for (int g = 0; g < 8; ++g) {
        int sc, mn;
        scale_min(w + 4, g, sc, mn);
        if (neg && g == 3) {
            sc += 7;
        }
        ds[g] = d * float(sc);
        dm[g] = dmin * float(mn);
        amax  = std::fmax(amax, std::fmax(std::fabs(15.f * ds[g] - dm[g]), std::fabs(dm[g])));
    }
    const float s = amax != 0.f ? 32512.f * (1.f / amax) : 0.f;
    out.dw        = amax * (1.f / 127.f);
    group_fixed gf[8];
    for (int g = 0; g < 8; ++g) {
        gf[g] = make_group_fixed(ds[g], dm[g], s);
    }
    for (int k = 0; k < QK; ++k) {
        const group_fixed & f = gf[k / 32];
        const int           q = nibble(w, k);
        const int           n = fixed_n(q, f.a, f.b);
        out.n[k]              = int8_t(n);
        out.amb[k] =
            fixed_n(q, f.a_alt, f.b) != n || fixed_n(q, f.a, f.b_alt) != n || fixed_n(q, f.a_alt, f.b_alt) != n;
    }
}

// The device algorithm of the int8 chain in the same arithmetic. Per block: the expansion above, the exact int32
// chain I = sum n * q_a (|I| < 2^23, so also exact as float), then acc += float(I) * da * dw in fp32.
//  value  the emulated output;
//  bound  how far the emulation may stand from ref_dot: every weight is rounded to a multiple of dw (0.55 step: half a
//         step plus the fixed-point error of a and b), plus the fp32 accumulation noise;
//  fp32   how far a faithful device run may stray from the emulation: the fp32 accumulation noise plus, for every
//         element marked amb, the value of one flipped weight step (the device may round a or b the other way).
inline result emulate(const uint8_t * wrow, const int8_t * qa, const float * da, int K, bool neg = false) {
    float         acc = 0;
    double        l1 = 0, round_bound = 0, flip = 0;
    block_weights bw;
    for (int b = 0; b < K / QK; ++b) {
        const uint8_t * w = wrow + size_t(b) * BYTES;
        expand_block(w, neg && b == 0, bw);
        int    chain = 0;
        double asum = 0, aflip = 0;
        for (int k = 0; k < QK; ++k) {
            const int a = qa[size_t(b) * QK + k];
            chain += int(bw.n[k]) * a;
            asum += std::abs(a);
            aflip += bw.amb[k] ? std::abs(a) : 0;
        }
        const float t = float(chain) * da[b];
        acc += t * bw.dw;
        l1 += std::fabs(double(t) * double(bw.dw));
        round_bound += 0.55 * double(bw.dw) * double(std::fabs(da[b])) * asum;
        flip += double(bw.dw) * double(std::fabs(da[b])) * aflip;
    }
    // up to three fp32 roundings per block (the two products and the accumulate), each half an ulp of the partial sum
    const double noise = (3.0 * (K / QK) + 4.0) * std::ldexp(1.0, -24) * l1;
    return { double(acc), round_bound + noise, noise + flip };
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

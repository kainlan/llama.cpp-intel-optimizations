// Host-only check of int8-ref.hpp against ggml (no SYCL, no GPU). Build line in README.md section "Int8 trial".
//  1. ref_dot (true value, double) against ggml_vec_dot_q4_K_q8_K_generic on ggml's own Q4_K and Q8_K blocks;
//  2. the weight rule (expand_block): int8 values stay in -127..127 for every extreme of scale, minimum, d and dmin
//     and for random blocks; a zero block gives zeros, never NaN; n * dw stands within half a step of the true weight;
//  3. the device algorithm (emulate) against ref_dot (the plain Q4_K dequantisation) on the device quantiser's int8
//     values, error against its rounding bound;
//  4. the negative control (one scale +7 in group 3 of block 0) must leave the emulation's fp32 budget in nearly
//     every case. The real GGUF weights go through the same checks in `replay --int8-weights`.
#include "int8-ref.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ggml layouts (ggml/src/ggml-common.h); declared here so the check needs no ggml headers.
struct block_q4_K {
    uint16_t d, dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};

static_assert(sizeof(block_q4_K) == int8_ref::BYTES && sizeof(block_q8_K) == 292, "ggml block layout");

extern "C" {
void quantize_row_q4_K_ref(const float * x, block_q4_K * y, int64_t k);
void quantize_row_q8_K_ref(const float * x, block_q8_K * y, int64_t k);
void ggml_vec_dot_q4_K_q8_K_generic(int          n,
                                    float *      s,
                                    size_t       bs,
                                    const void * vx,
                                    size_t       bx,
                                    const void * vy,
                                    size_t       by,
                                    int          nrc);
}

// quants.c reads halves through the table that ggml.c owns; fill our own copy (the f8 table is never read here).
extern "C" {
float ggml_table_f32_f16[65536];
float ggml_table_f32_f8_e4m3[256];
}

namespace {

int failures = 0;

void expect(bool ok, const char * what, double a = 0, double b = 0) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%g, %g)\n", what, a, b);
    }
}

// The weight rule on one block: range, zero-block behaviour, distance of n * dw from the true weight.
void check_block(const uint8_t * blk, const char * what, double & worst_steps, size_t & zero_blocks) {
    int8_ref::block_weights bw;
    int8_ref::expand_block(blk, false, bw);
    uint16_t hd, hm;
    std::memcpy(&hd, blk, 2);
    std::memcpy(&hm, blk + 2, 2);
    const double d = int8_ref::half_to_float(hd), dmin = int8_ref::half_to_float(hm);
    expect(std::isfinite(bw.dw), "dw finite", bw.dw);
    zero_blocks += bw.dw == 0.f;
    for (int k = 0; k < 256; ++k) {
        int sc, mn;
        int8_ref::scale_min(blk + 4, k / 32, sc, mn);
        const double want = d * sc * int8_ref::nibble(blk, k) - dmin * mn;
        expect(bw.n[k] >= -127, what, bw.n[k]);
        if (bw.dw == 0.f) {
            expect(want == 0.0 && bw.n[k] == 0, "zero block gives zeros", want, bw.n[k]);
        } else {
            const double steps = std::fabs(double(bw.n[k]) * double(bw.dw) - want) / double(bw.dw);
            worst_steps        = std::max(worst_steps, steps);
            expect(steps <= 0.5005, "weight within half a step", steps, bw.n[k]);
        }
    }
}

}  // namespace

int main() {
    for (int i = 0; i < 65536; ++i) {
        ggml_table_f32_f16[i] = int8_ref::half_to_float(uint16_t(i));
    }
    {
        // 2. The weight rule. d and dmin from {0, -0, subnormal, small, 1, large, largest finite, both signs}, scale
        // bytes that give the largest and smallest sc and mn per group, several nibble patterns; then random blocks.
        const uint16_t halves[]         = { 0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x2e66,
                                            0x3c00, 0x4800, 0x5640, 0x7bff, 0xfbff, 0xbc00 };
        const uint8_t  scale_sets[][12] = {
            { 0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0   },
            { 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
            { 63,  63,  63,  63,  0,   0,   0,   0,   0,   0,   0,   0   },
            { 0,   0,   0,   0,   63,  63,  63,  63,  0,   0,   0,   0   },
            { 192, 192, 192, 192, 192, 192, 192, 192, 15,  15,  15,  15  },
            { 192, 192, 192, 192, 192, 192, 192, 192, 240, 240, 240, 240 },
            { 63,  0,   63,  0,   0,   63,  0,   63,  15,  240, 15,  240 },
        };
        const uint8_t nib[] = { 0x00, 0xff, 0x0f, 0xf0, 0x5a, 0xa5, 0x01, 0x10, 0x88 };
        double        worst = 0;
        size_t        zeros = 0, blocks = 0;
        for (uint16_t hd : halves) {
            for (uint16_t hm : halves) {
                for (const auto & sset : scale_sets) {
                    for (uint8_t nb : nib) {
                        uint8_t blk[144];
                        std::memcpy(blk, &hd, 2);
                        std::memcpy(blk + 2, &hm, 2);
                        std::memcpy(blk + 4, sset, 12);
                        std::memset(blk + 16, nb, 128);
                        check_block(blk, "extreme block in range", worst, zeros);
                        ++blocks;
                    }
                }
            }
        }
        std::mt19937 rr(777);
        for (int i = 0; i < 300000; ++i) {
            uint8_t blk[144];
            for (auto & x : blk) {
                x = uint8_t(rr());
            }
            const uint16_t hd = uint16_t(0x0400 + rr() % 0x7800) | uint16_t((rr() & 1) << 15);
            const uint16_t hm = uint16_t(0x0400 + rr() % 0x7800) | uint16_t((rr() & 1) << 15);
            std::memcpy(blk, &hd, 2);
            std::memcpy(blk + 2, &hm, 2);
            check_block(blk, "random block in range", worst, zeros);
            ++blocks;
            if (failures > 20) {
                return 1;
            }
        }
        std::printf("weight rule: %zu blocks (%zu zero), n in -127..127, worst |n dw - w| = %.4f steps\n", blocks,
                    zeros, worst);
    }
    std::mt19937                          rng(12345);
    std::normal_distribution<float>       nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const int                             K = 6656, NB = K / 256;
    int                                   neg_detected = 0, neg_loose = 0, neg_total = 0;
    double                                worst_ggml = 0, worst_emu = 0;

    for (int trial = 0; trial < 400; ++trial) {
        // Weights: ggml's own Q4_K quantiser on a heavy-tailed row, or (every 4th trial) random bytes with the
        // scales bytes random as well, so every 6-bit scale and minimum pattern occurs.
        std::vector<float> wf(K), af(K);
        const float        wscale = 0.02f * std::exp(2.f * nd(rng));
        for (int k = 0; k < K; ++k) {
            wf[k] = wscale * nd(rng) * (ud(rng) < 0.02f ? 8.f : 1.f);
            af[k] = nd(rng) * (ud(rng) < 0.01f ? 30.f : 1.f);
        }
        std::vector<block_q4_K> w(NB);
        quantize_row_q4_K_ref(wf.data(), w.data(), K);
        if (trial % 4 == 3) {
            for (auto & b : w) {
                for (auto & s : b.scales) {
                    s = uint8_t(rng());
                }
                for (auto & s : b.qs) {
                    s = uint8_t(rng());
                }
                b.d    = uint16_t(0x2000 + (rng() % 0x1800));  // positive normal halves
                b.dmin = uint16_t(0x2000 + (rng() % 0x1800));
            }
        }
        const uint8_t * wr = reinterpret_cast<const uint8_t *>(w.data());

        // 1. ggml's own Q8_K quantisation of the activations.
        std::vector<block_q8_K> y(NB);
        quantize_row_q8_K_ref(af.data(), y.data(), K);
        std::vector<int8_t> qg(K);
        std::vector<float>  dg(NB);
        for (int b = 0; b < NB; ++b) {
            std::copy(y[b].qs, y[b].qs + 256, qg.begin() + 256 * b);
            dg[b] = y[b].d;
        }
        float ggml_s = 0;
        ggml_vec_dot_q4_K_q8_K_generic(K, &ggml_s, 0, w.data(), 0, y.data(), 0, 1);
        const double ref_g    = int8_ref::ref_dot(wr, qg.data(), dg.data(), K);
        const double ggml_tol = 1e-4 * std::max(std::fabs(ref_g), 1e-3) + 1e-4;
        worst_ggml            = std::max(worst_ggml, std::fabs(ggml_s - ref_g) / ggml_tol);
        expect(std::fabs(ggml_s - ref_g) <= ggml_tol, "ref_dot vs ggml_vec_dot_q4_K_q8_K_generic", ggml_s, ref_g);

        // 3. the device quantiser, the device algorithm.
        std::vector<int8_t> qd(K);
        std::vector<float>  dd(NB);
        for (int b = 0; b < NB; ++b) {
            dd[b] = int8_ref::quantize_block(af.data() + 256 * b, qd.data() + 256 * b);
            for (int k = 0; k < 256; ++k) {
                const float back = float(qd[256 * b + k]) * dd[b];
                expect(std::fabs(back - af[256 * b + k]) <= 0.5001f * dd[b], "quantiser rounding");
                if (failures > 20) {
                    return 1;
                }
            }
        }
        const double ref = int8_ref::ref_dot(wr, qd.data(), dd.data(), K);
        const auto   emu = int8_ref::emulate(wr, qd.data(), dd.data(), K);
        const double err = std::fabs(emu.value - ref);
        worst_emu        = std::max(worst_emu, err / emu.bound);
        expect(err <= emu.bound, "emulated device value inside its bound", err, emu.bound);

        // 4. negative control.
        const auto bad = int8_ref::emulate(wr, qd.data(), dd.data(), K, true);
        ++neg_total;
        neg_detected += std::fabs(bad.value - emu.value) > emu.fp32;
        neg_loose += std::fabs(bad.value - ref) > emu.bound;
    }
    std::printf("ggml cross-check: worst |ggml - ref| / tol = %.3f\n", worst_ggml);
    std::printf("device emulation: worst |emu - ref| / bound = %.3f\n", worst_emu);
    std::printf(
        "negative control: %d of %d trials leave the fp32 noise of the emulation, %d leave the exact-value bound\n",
        neg_detected, neg_total, neg_loose);
    expect(neg_detected >= neg_total * 95 / 100, "negative control detected", neg_detected, neg_total);
    std::printf(failures ? "FAILED (%d)\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}

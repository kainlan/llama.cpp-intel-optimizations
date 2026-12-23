// Host-only check of int8-ref.hpp against ggml (no SYCL, no GPU). Build line in README.md section "Int8 trial".
//  1. ref_dot (true value, double) against ggml_vec_dot_q4_K_q8_K_generic on ggml's own Q4_K and Q8_K blocks;
//  2. the device algorithm (emulate) against ref_dot on the device quantiser's int8 values, error against its bound;
//  3. the negative control (one scale +7 in the integer path) must leave the emulation's fp32 noise in nearly every
//     case. Against the exact-value bound it is seen less often, because the fp16 minimum term's own error budget
//     covers many one-group errors; the replay therefore compares against the emulation, not only the exact value.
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

}  // namespace

int main() {
    for (int i = 0; i < 65536; ++i) {
        ggml_table_f32_f16[i] = int8_ref::half_to_float(uint16_t(i));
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

        // 2. the device quantiser, the device algorithm.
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

        // 3. negative control.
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

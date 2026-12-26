// Host side of the probe: the one-scale check, the activation rounding, the CPU reference of the integer form (same
// float operations in the same order as the kernel), ggml's own dequantised product, and the test data.
#pragma once

#include "int4-math.hpp"

#define GGML_COMMON_DECL_C  // anonymous unions: block.d, block.dmin, as ggml-quants.c reads them
#include "ggml-common.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// ggml-base exports it (ggml-quants.c); its header is private to ggml.
extern "C" void dequantize_row_q4_K(const block_q4_K * x, float * y, int64_t k);

namespace int4 {

static_assert(sizeof(block_q4_K) == 4 * BLOCK_DW, "block_q4_K is not 144 bytes");

// The 6-bit scale and min codes of sub-block j (0..7), as get_scale_min_k4 (ggml-quants.c) reads them.
inline void block_codes(const block_q4_K & b, int j, int & sc, int & mn) {
    const uint8_t * q = b.scales;
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Whether every block has all 8 sub-scales equal and all 8 sub-mins equal, the property the integer form needs.
// *bad receives the first block that does not. A weight that fails keeps the general path.
inline bool one_scale(const block_q4_K * x, size_t n, size_t * bad = nullptr) {
    for (size_t i = 0; i < n; ++i) {
        int sc0, mn0;
        block_codes(x[i], 0, sc0, mn0);
        for (int j = 1; j < 8; ++j) {
            int sc, mn;
            block_codes(x[i], j, sc, mn);
            if (sc != sc0 || mn != mn0) {
                if (bad) {
                    *bad = i;
                }
                return false;
            }
        }
    }
    return true;
}

// Scale and min codes of all 8 sub-blocks set to sc and mn.
inline void set_codes(block_q4_K & b, int sc, int mn) {
    for (int j = 0; j < 4; ++j) {
        b.scales[j]     = (uint8_t) (sc & 63);
        b.scales[j + 4] = (uint8_t) (mn & 63);
    }
    for (int j = 4; j < 8; ++j) {
        b.scales[j - 4] |= (uint8_t) (((sc >> 4) & 3) << 6);
        b.scales[j] |= (uint8_t) (((mn >> 4) & 3) << 6);
        b.scales[j + 4] = (uint8_t) ((sc & 0xF) | ((mn & 0xF) << 4));
    }
}

struct activations {
    int                 M = 0, K = 0, MR = 0;  // MR: M rounded up to 8
    std::vector<int8_t> q;                     // [M][K]
    std::vector<float>  sa;                    // [MR]
    std::vector<float>  sum;                   // [K / 256][MR]
};

inline activations quantize(const float * x, int M, int K) {
    activations a;
    a.M  = M;
    a.K  = K;
    a.MR = 8 * row_groups(M);
    a.q.assign((size_t) M * K, 0);
    a.sa.assign(a.MR, 0.f);
    a.sum.assign((size_t) (K / QK) * a.MR, 0.f);
    for (int r = 0; r < M; ++r) {
        const float * row  = x + (size_t) r * K;
        float         amax = 0.f;
        for (int k = 0; k < K; ++k) {
            amax = std::max(amax, std::fabs(row[k]));
        }
        const float sa = row_scale(amax);
        a.sa[r]        = sa;
        for (int ib = 0; ib < K / QK; ++ib) {
            int sum = 0;
            for (int k = ib * QK; k < (ib + 1) * QK; ++k) {
                const float v           = std::min(127.f, std::max(-127.f, std::nearbyint(row[k] / sa)));
                a.q[(size_t) r * K + k] = (int8_t) v;
                sum += (int) v;
            }
            a.sum[(size_t) ib * a.MR + r] = (float) sum;
        }
    }
    return a;
}

inline int default_threads() {
    return (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
}

template <class F> void parallel_for(size_t n, F && f) {
    const int                nt = default_threads();
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&, t] {
            for (size_t i = t; i < n; i += nt) {
                f(i);
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
}

// One activation scale per 256 columns: the values of quantize_row_q8_K, which scales by the signed extreme to -127
// and so differs only in the sign of the scale and of q together. side: [K / 256][G][16] for G groups of 8 rows, the
// sums of q of a group's rows and then their scales.
struct block_activations {
    int                 M = 0, K = 0, G = 0;
    std::vector<int8_t> q;  // [M][K]
    std::vector<float>  side;
};

inline block_activations quantize_blocks(const float * x, int M, int K) {
    block_activations a;
    a.M = M;
    a.K = K;
    a.G = row_groups(M);
    a.q.assign((size_t) M * K, 0);
    a.side.assign((size_t) (K / QK) * a.G * 16, 0.f);
    for (int r = 0; r < M; ++r) {
        for (int ib = 0; ib < K / QK; ++ib) {
            const float * v    = x + (size_t) r * K + (size_t) ib * QK;
            float         amax = 0.f;
            for (int k = 0; k < QK; ++k) {
                amax = std::max(amax, std::fabs(v[k]));
            }
            const float iscale = amax > 0.f ? 127.f / amax : 0.f;
            int         sum    = 0;
            for (int k = 0; k < QK; ++k) {
                const float q                              = std::nearbyint(v[k] * iscale);
                a.q[(size_t) r * K + (size_t) ib * QK + k] = (int8_t) q;
                sum += (int) q;
            }
            float * side    = a.side.data() + ((size_t) ib * a.G + r / 8) * 16;
            side[r % 8]     = (float) sum;
            side[8 + r % 8] = amax > 0.f ? 1.f / iscale : 0.f;
        }
    }
    return a;
}

// The integer form with those activations: per block u = fma(dot, s, sum * -mm), F = fma(u, sx, F). K is cut into
// `chunks` ranges, each summed from zero and added in order, as the backend's thread program sums.
inline void ref_product_blocks(const block_q4_K *        w,
                               const block_activations & a,
                               int                       chunks,
                               const std::vector<int> &  outputs,
                               float *                   out) {
    const int KB = a.K / QK;
    parallel_for(outputs.size(), [&](size_t o) {
        const block_q4_K *  row = w + (size_t) outputs[o] * KB;
        std::vector<float>  s(KB), mm(KB);
        std::vector<int8_t> qw((size_t) KB * QK);
        for (int ib = 0; ib < KB; ++ib) {
            int sc, mn;
            block_codes(row[ib], 0, sc, mn);
            s[ib]  = ggml_fp16_to_fp32(row[ib].d) * (float) sc;
            mm[ib] = ggml_fp16_to_fp32(row[ib].dmin) * (float) mn;
            for (int c = 0; c < 4; ++c) {
                for (int l = 0; l < 32; ++l) {
                    qw[ib * QK + 64 * c + l]      = (int8_t) (row[ib].qs[32 * c + l] & 0xF);
                    qw[ib * QK + 64 * c + 32 + l] = (int8_t) (row[ib].qs[32 * c + l] >> 4);
                }
            }
        }
        for (int r = 0; r < a.M; ++r) {
            const int8_t * q     = a.q.data() + (size_t) r * a.K;
            float          total = 0.f;
            for (int c = 0; c < chunks; ++c) {
                float F = 0.f;
                for (int ib = c * KB / chunks; ib < (c + 1) * KB / chunks; ++ib) {
                    int32_t dot = 0;
                    for (int k = ib * QK; k < (ib + 1) * QK; ++k) {
                        dot += (int32_t) q[k] * (int32_t) qw[k];
                    }
                    const float * side = a.side.data() + ((size_t) ib * a.G + r / 8) * 16;
                    const float   u    = std::fma((float) dot, s[ib], side[r % 8] * -mm[ib]);
                    F                  = std::fma(u, side[8 + r % 8], F);
                }
                total = c == 0 ? F : total + F;
            }
            out[(size_t) r * outputs.size() + o] = total;
        }
    });
}

// The integer form for the outputs listed, one value per (row, listed output) in out[M][outputs.size()]. The float
// operations are the kernel's: per block F = fma(dot, s, F), F = fma(sum, -m, F); the parts are added in their order;
// the row scale is applied once at the end.
inline void ref_product(const block_q4_K *       w,
                        const activations &      a,
                        int                      parts,
                        const std::vector<int> & outputs,
                        float *                  out) {
    const int KB = a.K / QK;
    parallel_for(outputs.size(), [&](size_t o) {
        const block_q4_K *  row = w + (size_t) outputs[o] * KB;
        std::vector<float>  s(KB), mm(KB);
        std::vector<int8_t> qw((size_t) KB * QK);
        for (int ib = 0; ib < KB; ++ib) {
            int sc, mn;
            block_codes(row[ib], 0, sc, mn);
            s[ib]  = ggml_fp16_to_fp32(row[ib].d) * (float) sc;
            mm[ib] = ggml_fp16_to_fp32(row[ib].dmin) * (float) mn;
            for (int c = 0; c < 4; ++c) {
                for (int l = 0; l < 32; ++l) {
                    qw[ib * QK + 64 * c + l]      = (int8_t) (row[ib].qs[32 * c + l] & 0xF);
                    qw[ib * QK + 64 * c + 32 + l] = (int8_t) (row[ib].qs[32 * c + l] >> 4);
                }
            }
        }
        for (int r = 0; r < a.M; ++r) {
            const int8_t * q     = a.q.data() + (size_t) r * a.K;
            float          total = 0.f;
            for (int p = 0; p < parts; ++p) {
                float F = 0.f;
                for (int ib = part_begin(p, parts, KB); ib < part_begin(p + 1, parts, KB); ++ib) {
                    int32_t dot = 0;
                    for (int k = ib * QK; k < (ib + 1) * QK; ++k) {
                        dot += (int32_t) q[k] * (int32_t) qw[k];
                    }
                    F = std::fma((float) dot, s[ib], F);
                    F = std::fma(a.sum[(size_t) ib * a.MR + r], -mm[ib], F);
                }
                total = p == 0 ? F : total + F;
            }
            out[(size_t) r * outputs.size() + o] = total * a.sa[r];
        }
    });
}

// ggml's dequantised weight times the F32 activations, summed in double: what the integer form approximates.
inline void float_product(const block_q4_K *       w,
                          const float *            x,
                          int                      M,
                          int                      K,
                          const std::vector<int> & outputs,
                          double *                 out) {
    const int KB = K / QK;
    parallel_for(outputs.size(), [&](size_t o) {
        std::vector<float> wf(K);
        dequantize_row_q4_K(w + (size_t) outputs[o] * KB, wf.data(), K);
        for (int r = 0; r < M; ++r) {
            const float * row = x + (size_t) r * K;
            double        sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += (double) wf[k] * (double) row[k];
            }
            out[(size_t) r * outputs.size() + o] = sum;
        }
    });
}

struct compare {
    size_t   values = 0, differing = 0;
    uint32_t max_ulp = 0;
};

inline uint32_t ulp_distance(float a, float b) {
    int32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    x = x < 0 ? INT32_MIN - x : x;
    y = y < 0 ? INT32_MIN - y : y;
    return (uint32_t) std::llabs((long long) x - (long long) y);
}

// Bit comparison of got[M][stride] at the listed outputs with ref[M][outputs.size()].
inline compare compare_bits(const float * got, int stride, const float * ref, int M, const std::vector<int> & outputs) {
    compare c;
    for (int r = 0; r < M; ++r) {
        for (size_t o = 0; o < outputs.size(); ++o) {
            const float g = got[(size_t) r * stride + outputs[o]];
            const float e = ref[(size_t) r * outputs.size() + o];
            ++c.values;
            if (std::memcmp(&g, &e, 4) != 0 && !(g == 0.f && e == 0.f)) {
                ++c.differing;
                c.max_ulp = std::max(c.max_ulp, ulp_distance(g, e));
            }
        }
    }
    return c;
}

// Error of the integer form against the float product: rms of the difference over rms of the float product, per row;
// the largest row is returned, with the mean. Rows whose float product is zero are left out.
struct error_size {
    double worst = 0.0, mean = 0.0;
};

inline error_size relative_error(const float * got, const double * f, int M, size_t n) {
    error_size e;
    int        rows = 0;
    for (int r = 0; r < M; ++r) {
        double diff = 0.0, ref = 0.0;
        for (size_t o = 0; o < n; ++o) {
            const double d = got[(size_t) r * n + o] - f[(size_t) r * n + o];
            diff += d * d;
            ref += f[(size_t) r * n + o] * f[(size_t) r * n + o];
        }
        if (ref > 0.0) {
            const double v = std::sqrt(diff / ref);
            e.worst        = std::max(e.worst, v);
            e.mean += v;
            ++rows;
        }
    }
    e.mean = rows ? e.mean / rows : 0.0;
    return e;
}

// Outputs to compare: all of them, or `limit` spread over N in whole tiles of 16, the last tile among them.
inline std::vector<int> checked_outputs(int N, int limit) {
    std::vector<int> out;
    const int        tiles = N / 16;
    const int        want  = limit <= 0 ? tiles : std::min(tiles, std::max(2, limit / 16));
    for (int i = 0; i < want; ++i) {
        const int t = want == 1 ? 0 : (int) (((int64_t) i * (tiles - 1)) / (want - 1));
        for (int l = 0; l < 16; ++l) {
            out.push_back(16 * t + l);
        }
    }
    return out;
}

// Random one-scale weight [N][K / 256], each block roughly zero-centred (m near 7.5 s), as trained weights are. Output
// 1 has a zero block; output 2 has a block of the largest nibbles and codes, which with row M - 1 of make_activations
// gives the largest dot.
inline std::vector<block_q4_K> make_weights(int K, int N, uint32_t seed) {
    const int               KB = K / QK;
    std::vector<block_q4_K> w((size_t) N * KB);
    parallel_for(N, [&](size_t n) {
        std::mt19937                          rng(seed + (uint32_t) n * 7919u);
        std::uniform_real_distribution<float> ud(1e-4f, 4e-4f), off(0.9f, 1.1f);
        for (int ib = 0; ib < KB; ++ib) {
            block_q4_K & b = w[n * KB + ib];
            std::memset(&b, 0, sizeof(b));
            b.d          = ggml_fp32_to_fp16(ud(rng));
            const int sc = (int) (rng() & 63), mn = 1 + (int) (rng() % 63);
            b.dmin = ggml_fp32_to_fp16(ggml_fp16_to_fp32(b.d) * (float) sc * 7.5f * off(rng) / (float) mn);
            set_codes(b, sc, mn);
            for (int i = 0; i < QK / 2; i += 4) {
                const uint32_t v = rng();
                std::memcpy(b.qs + i, &v, 4);
            }
        }
    });
    if (N > 2) {
        block_q4_K & zero = w[(size_t) 1 * KB + KB / 2];
        std::memset(&zero, 0, sizeof(zero));
        block_q4_K & top = w[(size_t) 2 * KB + KB - 1];
        std::memset(top.scales, 0, sizeof(top.scales));
        set_codes(top, 63, 63);
        std::memset(top.qs, 0xff, sizeof(top.qs));
    }
    return w;
}

// Random activations [M][K], each row with its own magnitude. Row 0 is all zero; row 1 is so small that the fp16 scale
// rounds down and the clamp to 127 acts, with one full-range column per 256; row M - 1 is one positive value everywhere
// (every q is 127).
inline std::vector<float> make_activations(int M, int K, uint32_t seed) {
    std::vector<float>                    x((size_t) M * K);
    std::mt19937                          rng(seed);
    std::normal_distribution<float>       norm(0.f, 1.f);
    std::uniform_real_distribution<float> mag(-3.f, 2.f);
    for (int r = 0; r < M; ++r) {
        const float m = std::pow(10.f, mag(rng));
        for (int k = 0; k < K; ++k) {
            x[(size_t) r * K + k] = m * norm(rng);
        }
    }
    std::fill(x.begin(), x.begin() + K, 0.f);
    if (M > 1) {
        // amax / 127 = 2.4 * 2^-24 rounds to the fp16 value 2 * 2^-24, so amax / scale is 152.
        const float amax = 127.f * 2.4f * SCALE_MIN;
        for (int k = 0; k < K; ++k) {
            x[(size_t) K + k] = (k % 256 == 5) ? ((k / 256) % 2 ? -amax : amax) : amax * 0.3f * std::sin((float) k);
        }
    }
    if (M > 2) {
        std::fill(x.begin() + (size_t) (M - 1) * K, x.end(), 3.f);
    }
    return x;
}

}  // namespace int4

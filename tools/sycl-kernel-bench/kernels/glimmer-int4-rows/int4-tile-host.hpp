// Host Ops of the tile program: the 2D block loads, the dpas and the SLM of the device kernel in plain C++, with the
// same out-of-surface rules (a load reads zero, a store writes nothing). It checks the program, not the ESIMD
// intrinsics: those are checked against the reference on the card.
#pragma once

#include "int4-ref.hpp"
#include "int4-tile.hpp"

#include <array>

namespace int4 {

struct host_ops {
    const block_q4_K * w;
    const int8_t *     aq;   // [M][K]
    const float *      sum;  // [K / 256][MR]
    const float *      sa;   // [MR]
    float *            out;  // [M][N]
    float *            slm;  // [parts][G][128]
    int                K, N, M, MR, col;

    struct Block {
        uint32_t hdr[64];
        uint32_t pay[8][64];
    };

    struct Nib {
        uint32_t v[128];  // [8 dwords of columns][16 outputs]
    };

    struct ATile {
        uint32_t v[128];  // [2 halves of 32 columns][8 rows][8 dwords]
    };

    struct Acc {
        int32_t v[128] = {};  // [8 rows][16 outputs]
    };

    struct Sum {
        float v[8];
    };

    struct Scale {
        float s[16], mm[16];
    };

    struct F {
        float v[128];  // [8 rows][16 outputs]
    };

    int blocks() const { return K / QK; }

    // Transposed 2D load of W dword columns x 16 rows of the weight: out[c * 16 + r].
    void load_t(uint32_t * to, int W, int x) const {
        const int        row_dw = blocks() * BLOCK_DW;
        const uint32_t * base   = reinterpret_cast<const uint32_t *>(w);
        for (int c = 0; c < W; ++c) {
            for (int r = 0; r < 16; ++r) {
                const bool in  = x + c < row_dw && col + r < N;
                to[c * 16 + r] = in ? base[(size_t) (col + r) * row_dw + x + c] : 0u;
            }
        }
    }

    void load(Block & b, int ib) const {
        load_t(b.hdr, 4, ib * BLOCK_DW);
        for (int u = 0; u < 8; ++u) {
            load_t(b.pay[u], 4, ib * BLOCK_DW + 4 + 4 * u);
        }
    }

    void prefetch(int, int) const {}

    void nibbles(const Block & b, int c, Nib & lo, Nib & hi) const {
        for (int i = 0; i < 128; ++i) {
            const uint32_t words = b.pay[2 * c + i / 64][i % 64];
            lo.v[i]              = words & 0x0f0f0f0fu;
            hi.v[i]              = (words >> 4) & 0x0f0f0f0fu;
        }
    }

    // Two blocks of 8 dwords x 8 rows of the int8 activations (K bytes a row, M rows), side by side.
    void load_a(ATile & a, int ib, int c, int g) const {
        const int x = ib * (QK / 4) + 16 * c, y = 8 * g;
        for (int b = 0; b < 2; ++b) {
            for (int r = 0; r < 8; ++r) {
                for (int d = 0; d < 8; ++d) {
                    uint32_t v = 0;
                    if (y + r < M && (x + 8 * b + d) * 4 < K) {
                        std::memcpy(&v, aq + (size_t) (y + r) * K + (size_t) (x + 8 * b + d) * 4, 4);
                    }
                    a.v[b * 64 + r * 8 + d] = v;
                }
            }
        }
    }

    // dpas.8x8 of signed bytes: C[r][n] += sum over d < 8, j < 4 of A[r][d] byte j * B[d][n] byte j.
    template <int Half> void dpas(Acc & c, const Nib & b, const ATile & a, bool first) const {
        for (int r = 0; r < 8; ++r) {
            for (int n = 0; n < 16; ++n) {
                int32_t s = first ? 0 : c.v[r * 16 + n];
                for (int d = 0; d < 8; ++d) {
                    for (int j = 0; j < 4; ++j) {
                        const int8_t av = (int8_t) (a.v[Half * 64 + r * 8 + d] >> (8 * j));
                        const int8_t bv = (int8_t) (b.v[d * 16 + n] >> (8 * j));
                        s += (int32_t) av * (int32_t) bv;
                    }
                }
                c.v[r * 16 + n] = s;
            }
        }
    }

    void scales(const Block & b, Scale & s) const {
        for (int n = 0; n < 16; ++n) {
            const uint32_t dm   = b.hdr[n];
            const float    d    = ggml_fp16_to_fp32((ggml_fp16_t) (dm & 0xffffu));
            const float    dmin = ggml_fp16_to_fp32((ggml_fp16_t) (dm >> 16));
            s.s[n]              = d * (float) (b.hdr[16 + n] & 63u);
            s.mm[n]             = dmin * (float) (b.hdr[32 + n] & 63u);
        }
    }

    void load_sum(Sum & s, int ib, int g) const { std::memcpy(s.v, sum + (size_t) ib * MR + 8 * g, sizeof(s.v)); }

    void zero(F & f) const {
        for (float & v : f.v) {
            v = 0.f;
        }
    }

    void add(F & f, const Acc & acc, const Scale & s, const Sum & sm) const {
        for (int r = 0; r < 8; ++r) {
            for (int n = 0; n < 16; ++n) {
                float & v = f.v[r * 16 + n];
                v         = std::fma((float) acc.v[r * 16 + n], s.s[n], v);
                v         = std::fma(sm.v[r], -s.mm[n], v);
            }
        }
    }

    void put(int part, int g, int G, const F & f) const {
        std::memcpy(slm + (size_t) (part * G + g) * 128, f.v, sizeof(f.v));
    }

    void barrier() const {}

    void add_part(F & f, int p, int g, int G) const {
        for (int i = 0; i < 128; ++i) {
            f.v[i] += slm[(size_t) (p * G + g) * 128 + i];
        }
    }

    void store(const F & f, int g) const {
        for (int r = 0; r < 8 && 8 * g + r < M; ++r) {
            for (int n = 0; n < 16 && col + n < N; ++n) {
                out[(size_t) (8 * g + r) * N + col + n] = f.v[r * 16 + n] * sa[8 * g + r];
            }
        }
    }
};

template <int G> void host_tiles(host_ops o, int parts) {
    std::vector<float> slm((size_t) parts * G * 128);
    o.slm = slm.data();
    for (int t = 0; t < o.N / 16; ++t) {
        o.col = 16 * t;
        // A barrier is nothing on the host, so part 0, which reads the others, runs last.
        for (int p = parts - 1; p >= 0; --p) {
            tile_run<G, double_buffered(G)>(o, p, parts);
        }
    }
}

// The whole product on the host, out[M][N].
inline void host_product(const block_q4_K * w, const activations & a, int N, int parts, float * out) {
    host_ops o{ w, a.q.data(), a.sum.data(), a.sa.data(), out, nullptr, a.K, N, a.M, a.MR, 0 };
    switch (row_groups(a.M)) {
        case 1:
            host_tiles<1>(o, parts);
            break;
        case 2:
            host_tiles<2>(o, parts);
            break;
        case 3:
            host_tiles<3>(o, parts);
            break;
        case 4:
            host_tiles<4>(o, parts);
            break;
        case 5:
            host_tiles<5>(o, parts);
            break;
        case 6:
            host_tiles<6>(o, parts);
            break;
        case 7:
            host_tiles<7>(o, parts);
            break;
        case 8:
            host_tiles<8>(o, parts);
            break;
        default:
            break;
    }
}

}  // namespace int4

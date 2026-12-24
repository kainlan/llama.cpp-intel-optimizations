// Host test (no SYCL, no device) of the sg4 eligibility of the Q8_0 SOA to FP16 converter (llama.cpp-hz8c):
// the probe's shape table with its off-by-one block counts and alignments, plus the overflow edge.
// Expected values come from the kernel contract (complete groups of 32 blocks, 16-byte aligned pointers), not from the
// function under test.

#include "../ggml/src/ggml-sycl/q8-soa-fp16-sg4.hpp"

#include <cstdio>

static int g_failed = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
            ++g_failed;                                                  \
        }                                                                \
    } while (0)

static bool eligible(int64_t bpr, int64_t nrows, uintptr_t src, uintptr_t dst) {
    return ggml_sycl_q8_0_soa_fp16_sg4_eligible(bpr, nrows, nrows, src, dst);
}

int main() {
    // The probe's table: {k / 32, n, expected, in_shift, out_shift}, src base 256 and dst base 512 as in the probe.
    struct row {
        int64_t bpr, n;
        bool    fast;
        size_t  in_shift, out_shift;
    };

    const row table[] = {
        { 1,   1,      false, 0,  0  }, // tiny
        { 8,   3,      false, 0,  0  }, // 24 blocks: incomplete group
        { 8,   4,      true,  0,  0  }, // exactly one group
        { 8,   5,      false, 0,  0  }, // 40 blocks: one group and a tail
        { 8,   65532,  true,  0,  0  }, // one group fewer than 65536 rows
        { 8,   65535,  false, 0,  0  }, // one row short of a group
        { 8,   65536,  true,  0,  0  }, // complete groups
        { 8,   65537,  false, 0,  0  }, // one row over
        { 8,   65540,  true,  0,  0  }, // next complete group
        { 7,   131072, false, 0,  0  }, // partial row
        { 8,   65536,  false, 2,  0  }, // src+2
        { 8,   65536,  false, 0,  2  }, // dst+2
        { 8,   65536,  true,  16, 16 }, // both still 16-byte aligned
        { 208, 19968,  true,  0,  0  }, // ffn gate/up
        { 624, 6656,   true,  0,  0  }, // ffn down
        { 208, 4096,   true,  0,  0  }, // q
    };
    for (const row & r : table) {
        CHECK(eligible(r.bpr, r.n, 256 + r.in_shift, 512 + r.out_shift) == r.fast);
    }

    // Degenerate and negative geometry.
    CHECK(!eligible(0, 10, 0, 0));
    CHECK(!eligible(8, 0, 0, 0));
    CHECK(!eligible(-8, -65536, 0, 0));
    CHECK(!eligible(8, -65536, 0, 0));

    // Every single-bit-of-misalignment of either pointer (1..15) rejects; 16 accepts.
    for (uintptr_t off = 1; off < 16; ++off) {
        CHECK(!eligible(8, 65536, 256 + off, 512));
        CHECK(!eligible(8, 65536, 256, 512 + off));
    }
    CHECK(eligible(8, 65536, 256 + 16, 512 + 32));
    CHECK(!eligible(8, 65536, 256 + 8, 512 + 8));

    // blocks_per_row must be a multiple of 8 even when the product is a multiple of 32.
    CHECK(!eligible(4, 131072, 256, 512));
    CHECK(eligible(8, 131072, 256, 512));
    CHECK(!eligible(12, 131072, 256, 512));  // 12 * 131072 is a group multiple but 12 is not a multiple of 8

    // One matrix of a plane: the rows of that matrix, not of the plane, must make complete groups.
    CHECK(eligible(8, 4 * 37, 256, 512));  // 1184 blocks, a multiple of 32, when the whole plane is launched
    CHECK(!ggml_sycl_q8_0_soa_fp16_sg4_eligible(8, 37, 4 * 37, 256, 512));   // 296 blocks per matrix
    CHECK(ggml_sycl_q8_0_soa_fp16_sg4_eligible(8, 36, 3 * 36, 256, 512));
    CHECK(ggml_sycl_q8_0_soa_fp16_sg4_eligible(8, 4, 3 * 4 + 1, 256, 512));  // the plane need not be a group multiple
    CHECK(!ggml_sycl_q8_0_soa_fp16_sg4_eligible(8, 36, 35, 256, 512));       // more rows than the plane has
    CHECK(!ggml_sycl_q8_0_soa_fp16_sg4_eligible(8, 4, static_cast<int64_t>(k_q8_soa_fp16_sg4_max_blocks / 8) + 4, 256,
                                                512));  // one small matrix of a plane past the block limit

    // Upper bound: the launch is nb * 8 lanes and must fit in 31 bits; a product that overflows int still rejects.
    constexpr size_t max_nb = k_q8_soa_fp16_sg4_max_blocks;
    CHECK(max_nb % 32 == 0 && max_nb * 8 <= static_cast<size_t>(INT32_MAX) &&
          (max_nb + 32) * 8 > static_cast<size_t>(INT32_MAX));
    CHECK(eligible(8, static_cast<int64_t>(max_nb / 8), 256, 512));
    CHECK(!eligible(8, static_cast<int64_t>(max_nb / 8) + 4, 256, 512));
    CHECK(!eligible(65536, 65536, 256, 512));              // 2^32 blocks
    CHECK(!eligible(INT32_MAX - 7, INT32_MAX, 256, 512));  // the product overflows 32 and 64-bit signed bounds alike
    CHECK(!eligible(INT64_MAX - 7, INT64_MAX, 256, 512));

    if (g_failed) {
        std::fprintf(stderr, "%d failure(s)\n", g_failed);
        return 1;
    }
    std::puts("PASS test-sycl-q8-soa-fp16-sg4-eligible");
    return 0;
}

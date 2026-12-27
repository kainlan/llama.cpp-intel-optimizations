// llama.cpp-ppzd: ggml_sycl_q8_0_soa_kbn_rows_to_f32 (ggml-sycl/q8-soa-f32-rows.hpp), the Q8_0 SOA read of MUL_MAT's
// fp32 dequant arm, against ggml's own Q8_0 dequantization of the same AOS blocks. No model, no ggml graph, no backend
// library and no card: the kernel is built into this binary and runs on the SYCL CPU device.
//
// The SOA input comes from the host producer of q8-scale-plane.hpp. Each case converts a row range of the buffer: a
// whole matrix (the vision encoder's ffn_down shape, K 8960 by N 1536, among them), part of one, one matrix of a 3-D
// weight and a range that crosses matrices. The output buffer is pre-filled with a NaN pattern with guards on both
// sides, and the source must be unmodified.
//
// Every case also converts a control buffer whose scale plane is in the old [row][K/32] order. Its result must differ
// from the reference; a control that matches means the case cannot tell the two orders apart, and the test fails.
//
// Run:  ONEAPI_DEVICE_SELECTOR=opencl:cpu ./build/bin/test-sycl-q8-soa-f32-rows
// Exit 77 when no SYCL CPU device with fp16 is visible; a skip is not a pass.

// block_q8_0, the reference layout.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-sycl/q8-scale-plane.hpp"
#include "ggml-sycl/q8-soa-f32-rows.hpp"
#include "ggml.h"
#include "test-skip.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sycl/sycl.hpp>
#include <vector>

namespace {

constexpr size_t   guard  = 64;           // elements, both sides
constexpr uint32_t poison = 0x7fc00055u;  // a NaN no product of a normal scale and an int8 gives

struct shape {
    const char * name;
    int64_t      bpr, matrix_rows, matrices;
    int64_t      first_row, n_rows;
};

const shape cases[] = {
    { "tiny",                   2,   3,    1, 0,  3    },
    { "one-block-per-row-tail", 3,   5,    1, 0,  5    },
    { "ffn-down",               280, 1536, 1, 0,  1536 },
    { "k1536-partial-rows",     48,  96,   1, 17, 40   },
    { "3d-middle-matrix",       7,   11,   3, 11, 11   },
    { "3d-across-matrices",     7,   11,   3, 5,  20   },
    { "3d-whole-buffer",        5,   13,   2, 0,  26   },
};

std::vector<block_q8_0> make_aos(size_t nb, uint32_t seed) {
    std::mt19937            rng(seed);
    std::vector<block_q8_0> blocks(nb);
    for (auto & block : blocks) {
        const float d = 0.001f + static_cast<float>(rng() % 4000) / 1000.0f;
        block.d       = ggml_fp32_to_fp16((rng() & 1) ? d : -d);
        for (auto & q : block.qs) {
            q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    return blocks;
}

int check_shape(sycl::queue & q, const shape & c, uint32_t seed) {
    const int64_t total_rows = c.matrix_rows * c.matrices;
    const size_t  nb         = static_cast<size_t>(c.bpr * total_rows);
    const size_t  soa_bytes  = nb * sizeof(block_q8_0);
    const size_t  row_elems  = static_cast<size_t>(c.bpr) * QK8_0;
    const size_t  elems      = static_cast<size_t>(c.n_rows) * row_elems;

    const std::vector<block_q8_0> aos = make_aos(nb, seed);

    std::vector<float>       expect(elems);
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    traits->to_float(aos.data() + c.first_row * c.bpr, expect.data(), static_cast<int64_t>(elems));

    std::vector<int8_t> soa(soa_bytes);
    ggml_sycl_q8_0_aos_to_soa_kbn_host(soa.data(), aos.data(), c.bpr * QK8_0, total_rows, c.matrix_rows);
    // The control: the scale of block ib at element ib, the block order of the AOS records.
    std::vector<int8_t> old_order = soa;
    int8_t *            old_d     = old_order.data() + ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows, c.bpr);
    for (size_t ib = 0; ib < nb; ++ib) {
        std::memcpy(old_d + ib * sizeof(uint16_t), &aos[ib].d, sizeof(uint16_t));
    }

    int8_t * src = sycl::malloc_shared<int8_t>(soa_bytes, q);
    float *  dst = sycl::malloc_shared<float>(elems + 2 * guard, q);
    if (!src || !dst) {
        std::fprintf(stderr, "FAIL %s: USM allocation failed\n", c.name);
        sycl::free(src, q);
        sycl::free(dst, q);
        return 1;
    }

    auto convert = [&](const std::vector<int8_t> & input) {
        std::memcpy(src, input.data(), soa_bytes);
        for (size_t i = 0; i < elems + 2 * guard; ++i) {
            std::memcpy(dst + i, &poison, sizeof(poison));
        }
        ggml_sycl_q8_0_soa_kbn_rows_to_f32(q, src, dst + guard, c.bpr, total_rows, c.matrix_rows, c.first_row, c.n_rows)
            .wait_and_throw();
        return std::memcmp(dst + guard, expect.data(), elems * sizeof(float)) == 0;
    };

    int failed = 0;
    if (!convert(soa)) {
        for (size_t i = 0; i < elems; ++i) {
            if (std::memcmp(dst + guard + i, &expect[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL %s: element %zu (row %zu) expected %g got %g\n", c.name, i, i / row_elems,
                             expect[i], dst[guard + i]);
                break;
            }
        }
        failed = 1;
    }
    for (size_t i = 0; i < guard; ++i) {
        if (std::memcmp(dst + i, &poison, sizeof(poison)) != 0 ||
            std::memcmp(dst + guard + elems + i, &poison, sizeof(poison)) != 0) {
            std::fprintf(stderr, "FAIL %s: the kernel wrote outside the output\n", c.name);
            failed = 1;
            break;
        }
    }
    if (std::memcmp(src, soa.data(), soa_bytes) != 0) {
        std::fprintf(stderr, "FAIL %s: the source was modified\n", c.name);
        failed = 1;
    }
    if (convert(old_order)) {
        std::fprintf(stderr, "FAIL %s: the old-order control matches the reference, the case cannot tell them apart\n",
                     c.name);
        failed = 1;
    }

    sycl::free(src, q);
    sycl::free(dst, q);
    std::printf("%s %s\n", failed ? "FAIL" : "OK  ", c.name);
    return failed;
}

}  // namespace

int main() {
    // ggml's fp16 tables, which the reference and the fp32-to-fp16 scale conversion read.
    ggml_init_params params = { /*.mem_size   =*/1024, /*.mem_buffer =*/nullptr, /*.no_alloc   =*/true };
    ggml_free(ggml_init(params));

    sycl::device dev;
    try {
        dev = sycl::device(sycl::cpu_selector_v);
    } catch (const sycl::exception & e) {
        std::printf("SKIP: no SYCL CPU device: %s\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    }
    if (!dev.has(sycl::aspect::fp16) || !dev.has(sycl::aspect::usm_shared_allocations)) {
        std::printf("SKIP: the SYCL CPU device has no fp16 or no shared USM\n");
        return LLAMA_TEST_EXIT_SKIP;
    }

    int failed = 0;
    try {
        sycl::queue q(dev, sycl::property::queue::in_order());
        uint32_t    seed = 1;
        for (const shape & c : cases) {
            failed += check_shape(q, c, seed++);
        }
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "FAIL: SYCL exception: %s\n", e.what());
        return 1;
    }
    std::printf("%d of %zu cases failed\n", failed, sizeof(cases) / sizeof(cases[0]));
    return failed ? 1 : 0;
}

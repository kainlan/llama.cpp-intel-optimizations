// Host unit test for Q8_0 SOA row windows and the scale-plane index mapping
// (ggml/src/ggml-sycl/q8-scale-plane.hpp) used by the oneDNN WoQ-int8 PP arm's
// scale staging kernel q8_0_soa_scale_plane_to_kbn_sycl (llama.cpp-nz1k,
// prefill L2b phase 1).
//
// What is checked, against a scalar reference that does NOT use the helpers:
//   1. For several (nrows, blocks_per_row) shapes -- including non-square and
//      non-power-of-two -- transposing through the helper exactly reproduces
//      the reference [K/32][N] plane from a synthetic [N][K/32] SOA plane.
//   2. The mapping is a bijection (every source element read exactly once).
//   3. The d-plane byte offset equals what convert.cpp's SOA reorder lays down
//      (nrows*ncols int8 quant bytes precede the d plane).
//   4. POSITIVE CONTROL: the "V5" mistake -- binding the SOA order as-is --
//      is provably NOT equal to the reference on any shape with
//      nrows != blocks_per_row, so a wrong mapping would fail this test.
//
// Default: no SYCL, no device, no ggml link. Exit 1 on any failure.

#include "../ggml/src/ggml-sycl/q8-scale-plane.hpp"

#ifdef GGML_SYCL_TEST_Q8_WINDOW_DEVICE
#    include "../ggml/src/ggml-sycl/convert.hpp"
#    include "../ggml/src/ggml-sycl/dense-f16-profile.hpp"

#    include <algorithm>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...)                                     \
    do {                                                     \
        if (!(cond)) {                                       \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
            ++failures;                                      \
        }                                                    \
    } while (0)

// Scalar reference: the oneDNN scale plane is logical (K/32, N) with strides
// {N, 1}, i.e. element (kb, row) lives at kb*nrows + row, and it must carry
// the scale of block (row, kb), which the SOA d plane stores block-major at
// row*blocks_per_row + kb. Written with plain loops, no helper calls.
static std::vector<uint16_t> reference_kbn(const std::vector<uint16_t> & soa_d, int64_t nrows, int64_t bpr) {
    std::vector<uint16_t> out(static_cast<size_t>(nrows * bpr), 0);
    for (int64_t kb = 0; kb < bpr; ++kb) {
        for (int64_t row = 0; row < nrows; ++row) {
            out[static_cast<size_t>(kb * nrows + row)] = soa_d[static_cast<size_t>(row * bpr + kb)];
        }
    }
    return out;
}

// What the device kernel does per destination element.
static std::vector<uint16_t> kernel_kbn(const std::vector<uint16_t> & soa_d,
                                        int64_t                       nrows,
                                        int64_t                       bpr,
                                        std::vector<int> &            read_count) {
    const int64_t         n = nrows * bpr;
    std::vector<uint16_t> out(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t src = ggml_sycl_q8_0_soa_scale_src_index_for_kbn(i, nrows, bpr);
        CHECK(src >= 0 && src < n, "src index out of range: i=%lld src=%lld", (long long) i, (long long) src);
        if (src >= 0 && src < n) {
            out[static_cast<size_t>(i)] = soa_d[static_cast<size_t>(src)];
            read_count[static_cast<size_t>(src)]++;
        }
    }
    return out;
}

static void run_shape(int64_t nrows, int64_t bpr) {
    const int             failures_before = failures;
    const int64_t         n               = nrows * bpr;
    // Distinct value per element so any permutation error is visible.
    std::vector<uint16_t> soa_d(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        soa_d[static_cast<size_t>(i)] = static_cast<uint16_t>((i * 2654435761ULL) & 0xFFFF);
    }

    const std::vector<uint16_t> ref = reference_kbn(soa_d, nrows, bpr);
    std::vector<int>            reads(static_cast<size_t>(n), 0);
    const std::vector<uint16_t> got = kernel_kbn(soa_d, nrows, bpr, reads);

    int64_t mismatches = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (got[static_cast<size_t>(i)] != ref[static_cast<size_t>(i)]) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0, "nrows=%lld bpr=%lld: %lld/%lld destination elements differ from the reference",
          (long long) nrows, (long long) bpr, (long long) mismatches, (long long) n);

    int64_t not_exactly_once = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (reads[static_cast<size_t>(i)] != 1) {
            ++not_exactly_once;
        }
    }
    CHECK(not_exactly_once == 0, "nrows=%lld bpr=%lld: %lld source elements not read exactly once (not a bijection)",
          (long long) nrows, (long long) bpr, (long long) not_exactly_once);

    // The two 2-D helpers agree with the flat one and with each other.
    for (int64_t row = 0; row < nrows; ++row) {
        for (int64_t kb = 0; kb < bpr; ++kb) {
            const int64_t dst = ggml_sycl_q8_0_soa_scale_kbn_index(row, kb, nrows);
            const int64_t src = ggml_sycl_q8_0_soa_scale_src_index(row, kb, bpr);
            CHECK(dst == kb * nrows + row, "kbn_index(%lld,%lld) = %lld", (long long) row, (long long) kb,
                  (long long) dst);
            CHECK(src == row * bpr + kb, "src_index(%lld,%lld) = %lld", (long long) row, (long long) kb,
                  (long long) src);
            CHECK(ggml_sycl_q8_0_soa_scale_src_index_for_kbn(dst, nrows, bpr) == src,
                  "flat mapping disagrees with the 2-D helpers at row=%lld kb=%lld", (long long) row, (long long) kb);
        }
    }

    // Offset of the d plane: nrows*ncols quant bytes, ncols = bpr*32.
    const size_t expect_off = static_cast<size_t>(nrows) * static_cast<size_t>(bpr) * 32u;
    CHECK(ggml_sycl_q8_0_soa_scale_plane_offset_bytes(nrows, bpr) == expect_off,
          "d-plane offset for nrows=%lld bpr=%lld is %zu, expected %zu", (long long) nrows, (long long) bpr,
          ggml_sycl_q8_0_soa_scale_plane_offset_bytes(nrows, bpr), expect_off);

    // POSITIVE CONTROL (probe llama.cpp-ovkn V5): handing oneDNN the SOA order
    // unchanged is a different plane whenever the matrix is a genuine 2-D
    // non-square shape (a 1xN or Nx1 plane transposes to itself). If this
    // check ever passes there, the test has lost its teeth.
    if (nrows != bpr && nrows > 1 && bpr > 1) {
        int64_t identical = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (soa_d[static_cast<size_t>(i)] == ref[static_cast<size_t>(i)]) {
                ++identical;
            }
        }
        CHECK(identical != n, "positive control void: SOA order equals the reference plane for nrows=%lld bpr=%lld",
              (long long) nrows, (long long) bpr);
    }
    std::printf("shape nrows=%lld blocks_per_row=%lld: %s\n", (long long) nrows, (long long) bpr,
                failures == failures_before ? "ok" : "FAILED");
}

// Vary both tags across power-of-two tile boundaries. Scale bits 0x3400 + m
// encode exactly 1/4 + m/4096 for 0 <= m < 1024.
static std::vector<int8_t> make_soa(int64_t rows, int64_t k) {
    std::vector<int8_t> soa(rows * k + rows * (k / 32) * 2);
    for (int64_t b = 0; b < rows * k / 32; ++b) {
        for (int j = 0; j < 32; ++j) {
            soa[b * 32 + j] = int8_t((b * 73 + b / 251 + j) % 256 - 128);
        }
        const uint16_t scale = uint16_t(0x3400 + b % 997);
        std::memcpy(&soa[rows * k + 2 * b], &scale, 2);
    }
    return soa;
}

static void run_window(int64_t first, int64_t count) {
    constexpr int64_t rows = 13, k = 96;
    const auto        soa       = make_soa(rows, k);
    size_t            qs_offset = 0, d_offset = 0;
    if (!ggml_sycl_q8_0_soa_window_offsets(rows, k / 32, first, soa.size(), qs_offset, d_offset) ||
        qs_offset > size_t((rows - count) * k) || d_offset > soa.size() - count * k / 16) {
        CHECK(false, "bad window offsets %zu, %zu", qs_offset, d_offset);
        return;
    }
    // Negative control: shifting the base and passing tile dimensions to
    // the full converter reads quant bytes or scales starting at row zero.
    const size_t wrong = (first + count) * k;
    int          bad_q = 0, bad_d = 0, bad_control = 0;
    for (int64_t i = 0; i < count * k; ++i) {
        const int64_t ref = first * k + i;
        uint16_t      scale;
        std::memcpy(&scale, &soa[d_offset + 2 * (i / 32)], 2);
        bad_d += scale != 0x3400 + ref / 32;
        bad_q += soa[qs_offset + i] != soa[ref];
        std::memcpy(&scale, &soa[wrong + 2 * (i / 32)], 2);
        bad_control += scale != 0x3400 + ref / 32;
    }
    CHECK(count == rows || bad_control, "tile-relative scale plane went undetected");
    CHECK(!bad_q && !bad_d, "first=%lld count=%lld: %d wrong quant and %d wrong scale reads", (long long) first,
          (long long) count, bad_q, bad_d);
}

static void check_window_bounds() {
    auto rejects = [](int64_t rows, int64_t bpr, int64_t first, size_t capacity) {
        size_t q = 123, d = 456;
        return !ggml_sycl_q8_0_soa_window_offsets(rows, bpr, first, capacity, q, d) && q == 123 && d == 456;
    };
    CHECK(rejects(0, 1, 0, SIZE_MAX) && rejects(1, 0, 0, SIZE_MAX) && rejects(1, -1, 0, SIZE_MAX) &&
              rejects(13, 3, -1, SIZE_MAX) && rejects(13, 3, 13, SIZE_MAX) && rejects(13, 3, 0, 13 * 3 * 34 - 1) &&
              rejects(INT64_MAX, 1, 0, SIZE_MAX) && rejects(2, INT64_MAX, 1, SIZE_MAX),
          "invalid source accepted or output sentinel touched");

    // Exercise all 12 tiles and the real 5440-row tail without a 1.43 GB allocation.
    constexpr size_t rows = 202048, k = 6656, tile = 16384, bytes = rows * 208 * 34;
    for (size_t first = 0; first < rows; first += tile) {
        size_t       q = 0, d = 0;
        const size_t count = first + tile <= rows ? tile : 5440;
        CHECK(ggml_sycl_q8_0_soa_window_offsets(rows, 208, first, bytes, q, d) && q == first * k &&
                  d == rows * k + first * 416 && q + count * k <= rows * k && d + count * 416 <= bytes,
              "bad Glimmer offsets at row %zu: %zu, %zu", first, q, d);
    }
}

#ifdef GGML_SYCL_TEST_Q8_WINDOW_DEVICE
// Standalone only: link against the production ggml-sycl and ggml-base.
// Compare raw bits (including canaries and unused tail capacity) to a CPU
// reference independent of both the offset helpers and the full converter.
static void run_device_windows(sycl::queue & q, int64_t rows, int64_t k, int64_t tile) {
    constexpr size_t      guard    = 256;
    constexpr uint16_t    sentinel = 0x7e7e;
    const auto            soa      = make_soa(rows, k);
    std::vector<uint16_t> out(tile * k + 2 * guard);
    const size_t          bytes = out.size() * 2;
    auto                  src   = sycl::malloc_device<int8_t>(soa.size(), q);
    auto                  base  = sycl::malloc_device<sycl::half>(out.size(), q);
    if (!src || !base) {
        CHECK(false, "device allocation failed");
        sycl::free(src, q);
        sycl::free(base, q);
        return;
    }
    q.memcpy(src, soa.data(), soa.size()).wait_and_throw();
    auto * dst = base + guard;
    if (rows < 16384) {
        q.memset(base, 0x7e, bytes).wait_and_throw();
        ggml_sycl::dense_f16_events sink(&q);
        auto rejected = [&](layout_mode layout, size_t src_bytes, size_t dst_bytes, int64_t first, int64_t count) {
            return !ggml_sycl_dequant_q8_0_window_to_fp16(q, layout, src, src_bytes, dst, dst_bytes, k, rows, first,
                                                          count);
        };
        CHECK(
            rejected(GGML_LAYOUT_AOS, soa.size(), 2 * k, 1, 1) &&
                rejected(GGML_LAYOUT_COALESCED, soa.size(), 2 * k, 1, 1) &&
                rejected(GGML_LAYOUT_SOA, soa.size() - 1, 2 * k, 1, 1) &&
                rejected(GGML_LAYOUT_SOA, soa.size(), 2 * k - 1, 1, 1) &&
                rejected(GGML_LAYOUT_SOA, soa.size(), 2 * k, rows, 1) &&
                rejected(GGML_LAYOUT_SOA, soa.size(), 2 * k, 1, 0) &&
                !ggml_sycl_dequant_q8_0_window_to_fp16(q, GGML_LAYOUT_SOA, src, soa.size(),
                                                       reinterpret_cast<sycl::half *>(src) + 1, 2 * k, k, rows, 1, 1) &&
                !sink.weight,
            "invalid window accepted or profiled");
        q.memcpy(out.data(), base, bytes).wait_and_throw();
        CHECK(std::count(out.begin(), out.end(), sentinel) == int64_t(out.size()), "rejection modified output");
    }
    for (int64_t first = 0; first < rows; first += tile) {
        const int64_t count = std::min(tile, rows - first);
        const size_t  elems = count * k;
        q.memset(base, 0x7e, bytes).wait_and_throw();
        ggml_sycl::dense_f16_events sink(&q);
        auto ev = ggml_sycl_dequant_q8_0_window_to_fp16(q, GGML_LAYOUT_SOA, src, soa.size(), dst, elems * 2, k, rows,
                                                        first, count);
        if (!ev) {
            CHECK(false, "valid window declined at row %lld", (long long) first);
            break;
        }
        CHECK(sink.weight == ev && sink.source == src && sink.layout == GGML_LAYOUT_SOA && !sink.activation,
              "wrong raw event or source metadata");
        ev->wait_and_throw();
        q.memcpy(out.data(), base, bytes).wait_and_throw();
        size_t bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t expected = sentinel;
            if (i >= guard && i < guard + elems) {
                const size_t index = first * k + i - guard;
                const float  scale = 0.25f + float((index / 32) % 997) / 4096.0f;
                expected           = ggml_fp32_to_fp16(soa[index] * scale);
            }
            bad += out[i] != expected;
        }
        CHECK(!bad, "%zu half or guard mismatches at row %lld", bad, (long long) first);
        std::printf("device first=%lld rows=%lld halves=%zu mismatches=%zu\n", (long long) first, (long long) count,
                    elems, bad);
    }
    sycl::free(base, q);
    sycl::free(src, q);
}
#endif

int main() {
#ifdef GGML_SYCL_TEST_Q8_WINDOW_DEVICE
    sycl::queue q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    run_device_windows(q, 13, 96, 5);  // odd starts, padded work-group and tail
    run_device_windows(q, 202048, 6656, 16384);
#endif
    check_window_bounds();
    run_window(0, 13);
    run_window(0, 5);
    run_window(5, 5);
    run_window(10, 3);
    run_window(12, 1);
    // Mistral 7B dense shapes (K/32 = 128 for K=4096, 448 for K=14336) plus
    // small, non-square and non-power-of-two cases.
    run_shape(4096, 128);
    run_shape(14336, 128);
    run_shape(4096, 448);
    run_shape(1024, 128);
    run_shape(7, 3);
    run_shape(3, 7);
    run_shape(1, 5);               // degenerate: bijection/offset checked, control skipped
    run_shape(5, 1);
    run_shape(33, 33);             // square: bijection/offset checked, control skipped
    run_shape(2560 / 32 * 3, 80);  // gemma4-ish K=2560 (bpr=80), odd row count

    if (failures) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASS: q8_0 SOA scale-plane index mapping\n");
    return 0;
}

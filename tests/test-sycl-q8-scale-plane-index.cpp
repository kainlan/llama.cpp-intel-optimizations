// Host unit test for the Q8_0 SOA layout arithmetic (ggml/src/ggml-sycl/q8-scale-plane.hpp): the host producer
// ggml_sycl_q8_0_aos_to_soa_kbn_host and every index helper that kernels and copy paths use to find a block's
// quants and scale.
//
// Layout under test (written here from the specification, never taken from the helpers): a buffer of
// total_rows = matrix_rows * matrices rows of blocks_per_row blocks holds
//   quants : block (m, row, kb) at byte ((m * matrix_rows + row) * blocks_per_row + kb) * 32
//   scales : starting at byte total_rows * blocks_per_row * 32, one f16 plane per matrix, each stored
//            [blocks_per_row][matrix_rows]: block (m, row, kb) is element
//            m * matrix_rows * blocks_per_row + kb * matrix_rows + row
// Every expected value below is plain arithmetic on that statement. Every shape has matrix_rows > 1 and
// blocks_per_row > 1 where the order matters, and the degenerate shapes (one row, one block per row, one matrix)
// where the two orders coincide. The old-order control proves the suite can tell the orders apart.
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

// Bytes of one AOS block_q8_0 record: the f16 scale, then 32 int8 quants.
static constexpr size_t AOS_BLOCK_BYTES = 34;
static constexpr size_t QS_BYTES        = 32;
static constexpr size_t SCALE_BYTES     = 2;

struct shape {
    int64_t matrix_rows;
    int64_t blocks_per_row;
    int64_t matrices;
};

// Uneven on purpose: rows not a multiple of 4, blocks per row with a tail shorter than 8, several matrices, and
// the degenerate one-row, one-block and one-matrix cases.
static const shape SHAPES[] = {
    { 1,  1,  1 },
    { 5,  3,  1 },
    { 7,  1,  1 },
    { 1,  9,  3 },
    { 3,  7,  4 },
    { 33, 5,  2 },
    { 6,  11, 1 },
};

static int64_t total_rows(const shape & s) {
    return s.matrix_rows * s.matrices;
}

static int64_t total_blocks(const shape & s) {
    return total_rows(s) * s.blocks_per_row;
}

// AOS records, block order (matrix, row, kb). Every scale is different, so a scale read from the wrong place
// cannot equal the right one by coincidence; the quants come from a fixed LCG.
static std::vector<uint8_t> make_aos(const shape & s) {
    std::vector<uint8_t> aos(static_cast<size_t>(total_blocks(s)) * AOS_BLOCK_BYTES);
    uint32_t             state = 0x12345679u;
    for (int64_t ib = 0; ib < total_blocks(s); ++ib) {
        uint8_t *      block = aos.data() + static_cast<size_t>(ib) * AOS_BLOCK_BYTES;
        const uint16_t scale = static_cast<uint16_t>(0x3000 + ib);
        std::memcpy(block, &scale, SCALE_BYTES);
        for (size_t j = 0; j < QS_BYTES; ++j) {
            state                  = state * 1664525u + 1013904223u;
            block[SCALE_BYTES + j] = static_cast<uint8_t>(state >> 24);
        }
    }
    return aos;
}

static uint16_t aos_scale(const std::vector<uint8_t> & aos, int64_t block_index) {
    uint16_t scale;
    std::memcpy(&scale, aos.data() + static_cast<size_t>(block_index) * AOS_BLOCK_BYTES, SCALE_BYTES);
    return scale;
}

static const uint8_t * aos_quants(const std::vector<uint8_t> & aos, int64_t block_index) {
    return aos.data() + static_cast<size_t>(block_index) * AOS_BLOCK_BYTES + SCALE_BYTES;
}

static void produce(const shape & s, const std::vector<uint8_t> & aos, uint8_t * dst) {
    ggml_sycl_q8_0_aos_to_soa_kbn_host(dst, aos.data(), s.blocks_per_row * 32, total_rows(s), s.matrix_rows);
}

static std::vector<uint8_t> make_soa(const shape & s, const std::vector<uint8_t> & aos) {
    std::vector<uint8_t> soa(aos.size());
    produce(s, aos, soa.data());
    return soa;
}

// Byte offset of the first scale plane: all quants come first.
static size_t plane_start(const shape & s) {
    return static_cast<size_t>(total_blocks(s)) * QS_BYTES;
}

// Element of the scale planes, counted from the first plane, that the layout gives block (m, row, kb).
static int64_t layout_scale_element(const shape & s, int64_t m, int64_t row, int64_t kb) {
    return m * s.matrix_rows * s.blocks_per_row + kb * s.matrix_rows + row;
}

static uint16_t soa_scale_at(const std::vector<uint8_t> & soa, const shape & s, int64_t element) {
    uint16_t scale;
    std::memcpy(&scale, soa.data() + plane_start(s) + static_cast<size_t>(element) * SCALE_BYTES, SCALE_BYTES);
    return scale;
}

// ---------------------------------------------------------------------------------------------------------
// The producer.
// ---------------------------------------------------------------------------------------------------------

static void producer_places_every_blocks_quants_in_block_order() {
    for (const shape & s : SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        for (int64_t m = 0; m < s.matrices; ++m) {
            for (int64_t row = 0; row < s.matrix_rows; ++row) {
                for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    const int64_t ib = (m * s.matrix_rows + row) * s.blocks_per_row + kb;
                    const size_t  at = static_cast<size_t>(ib) * QS_BYTES;
                    CHECK(std::memcmp(soa.data() + at, aos_quants(aos, ib), QS_BYTES) == 0,
                          "shape (%lld,%lld,%lld): quants of block m=%lld row=%lld kb=%lld not at byte %zu",
                          (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                          (long long) m, (long long) row, (long long) kb, at);
                }
            }
        }
    }
}

static void producer_places_every_blocks_scale_at_its_plane_element() {
    for (const shape & s : SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        for (int64_t m = 0; m < s.matrices; ++m) {
            for (int64_t row = 0; row < s.matrix_rows; ++row) {
                for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    const int64_t ib      = (m * s.matrix_rows + row) * s.blocks_per_row + kb;
                    const int64_t element = layout_scale_element(s, m, row, kb);
                    CHECK(soa_scale_at(soa, s, element) == aos_scale(aos, ib),
                          "shape (%lld,%lld,%lld): scale of block m=%lld row=%lld kb=%lld not at plane element %lld",
                          (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                          (long long) m, (long long) row, (long long) kb, (long long) element);
                }
            }
        }
    }
}

static void producer_writes_nothing_outside_the_buffer() {
    constexpr size_t  guard      = 64;
    constexpr uint8_t guard_byte = 0xA5;
    for (const shape & s : SHAPES) {
        const auto           aos = make_aos(s);
        std::vector<uint8_t> padded(aos.size() + 2 * guard, guard_byte);
        produce(s, aos, padded.data() + guard);
        bool intact = true;
        for (size_t i = 0; i < guard; ++i) {
            intact = intact && padded[i] == guard_byte && padded[guard + aos.size() + i] == guard_byte;
        }
        CHECK(intact, "shape (%lld,%lld,%lld): the producer wrote into the guard bytes", (long long) s.matrix_rows,
              (long long) s.blocks_per_row, (long long) s.matrices);
    }
}

static void producer_overwrites_every_byte_of_the_buffer() {
    for (const shape & s : SHAPES) {
        const auto           aos = make_aos(s);
        std::vector<uint8_t> from_zero(aos.size(), 0x00);
        std::vector<uint8_t> from_ones(aos.size(), 0xFF);
        produce(s, aos, from_zero.data());
        produce(s, aos, from_ones.data());
        CHECK(from_zero == from_ones, "shape (%lld,%lld,%lld): a byte of the buffer depends on its previous content",
              (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices);
    }
}

// ---------------------------------------------------------------------------------------------------------
// The index helpers, each against the layout.
// ---------------------------------------------------------------------------------------------------------

static void scale_plane_offset_is_the_byte_count_of_all_quants() {
    for (const shape & s : SHAPES) {
        const size_t expected = static_cast<size_t>(total_rows(s)) * static_cast<size_t>(s.blocks_per_row) * 32u;
        CHECK(ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows(s), s.blocks_per_row) == expected,
              "shape (%lld,%lld,%lld): plane offset %zu, expected %zu", (long long) s.matrix_rows,
              (long long) s.blocks_per_row, (long long) s.matrices,
              ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows(s), s.blocks_per_row), expected);
    }
}

static void scale_kbn_index_walks_the_plane_one_block_column_at_a_time() {
    for (const shape & s : SHAPES) {
        // Element e of one matrix's plane holds block column e / matrix_rows of row e % matrix_rows.
        for (int64_t e = 0; e < s.matrix_rows * s.blocks_per_row; ++e) {
            const int64_t kb  = e / s.matrix_rows;
            const int64_t row = e % s.matrix_rows;
            CHECK(ggml_sycl_q8_0_soa_scale_kbn_index(row, kb, s.matrix_rows) == e,
                  "shape (%lld,%lld): index of row=%lld kb=%lld is %lld, expected %lld", (long long) s.matrix_rows,
                  (long long) s.blocks_per_row, (long long) row, (long long) kb,
                  (long long) ggml_sycl_q8_0_soa_scale_kbn_index(row, kb, s.matrix_rows), (long long) e);
        }
    }
}

static void scale_kbn_index_in_buffer_adds_the_planes_of_the_earlier_matrices() {
    for (const shape & s : SHAPES) {
        for (int64_t buffer_row = 0; buffer_row < total_rows(s); ++buffer_row) {
            const int64_t m   = buffer_row / s.matrix_rows;
            const int64_t row = buffer_row % s.matrix_rows;
            for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                const int64_t expected = layout_scale_element(s, m, row, kb);
                const int64_t got =
                    ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(buffer_row, kb, s.matrix_rows, s.blocks_per_row);
                CHECK(got == expected, "shape (%lld,%lld,%lld): buffer_row=%lld kb=%lld index %lld, expected %lld",
                      (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                      (long long) buffer_row, (long long) kb, (long long) got, (long long) expected);
            }
        }
    }
}

static void scale_kbn_index_in_buffer_covers_every_plane_element_once() {
    for (const shape & s : SHAPES) {
        std::vector<int> hits(static_cast<size_t>(total_blocks(s)), 0);
        for (int64_t buffer_row = 0; buffer_row < total_rows(s); ++buffer_row) {
            for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                const int64_t e =
                    ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(buffer_row, kb, s.matrix_rows, s.blocks_per_row);
                if (e >= 0 && e < total_blocks(s)) {
                    ++hits[static_cast<size_t>(e)];
                } else {
                    CHECK(false, "shape (%lld,%lld,%lld): index %lld leaves the planes", (long long) s.matrix_rows,
                          (long long) s.blocks_per_row, (long long) s.matrices, (long long) e);
                }
            }
        }
        int64_t not_once = 0;
        for (int h : hits) {
            not_once += h != 1;
        }
        CHECK(not_once == 0, "shape (%lld,%lld,%lld): %lld plane elements not addressed exactly once",
              (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices, (long long) not_once);
    }
}

static void scale_kbn_row_stride_is_one_plane_row_of_scales() {
    for (const shape & s : SHAPES) {
        const size_t expected = static_cast<size_t>(s.matrix_rows) * SCALE_BYTES;
        CHECK(ggml_sycl_q8_0_soa_scale_kbn_row_stride_bytes(s.matrix_rows) == expected,
              "matrix_rows=%lld: stride %zu bytes, expected %zu", (long long) s.matrix_rows,
              ggml_sycl_q8_0_soa_scale_kbn_row_stride_bytes(s.matrix_rows), expected);
    }
}

static void row_stride_steps_from_one_blocks_scale_to_the_next_in_the_produced_plane() {
    for (const shape & s : SHAPES) {
        const auto   aos    = make_aos(s);
        const auto   soa    = make_soa(s, aos);
        const size_t stride = ggml_sycl_q8_0_soa_scale_kbn_row_stride_bytes(s.matrix_rows);
        for (int64_t m = 0; m < s.matrices; ++m) {
            for (int64_t row = 0; row < s.matrix_rows; ++row) {
                // The plane of matrix m starts matrix_rows * blocks_per_row scales after the first plane.
                const size_t first = plane_start(s) +
                                     static_cast<size_t>(m * s.matrix_rows * s.blocks_per_row) * SCALE_BYTES +
                                     static_cast<size_t>(row) * SCALE_BYTES;
                for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    uint16_t scale;
                    std::memcpy(&scale, soa.data() + first + static_cast<size_t>(kb) * stride, SCALE_BYTES);
                    const int64_t ib = (m * s.matrix_rows + row) * s.blocks_per_row + kb;
                    CHECK(scale == aos_scale(aos, ib), "shape (%lld,%lld,%lld): m=%lld row=%lld kb=%lld stride walk",
                          (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                          (long long) m, (long long) row, (long long) kb);
                }
            }
        }
    }
}

static void stream_run_offset_places_run_after_run_of_rows() {
    // A compact segment of `rows` rows holds, for each run, the `rows` fields of that run one after another.
    const size_t run_bytes_cases[] = { 1, 2, 16, 34 };
    for (size_t run_bytes : run_bytes_cases) {
        for (size_t rows : { size_t(1), size_t(5), size_t(7), size_t(33) }) {
            for (size_t run = 0; run < 4; ++run) {
                for (size_t row = 0; row < rows; ++row) {
                    const size_t expected = (run * rows + row) * run_bytes;
                    CHECK(ggml_sycl_soa_stream_run_offset_bytes(run, row, rows, run_bytes) == expected,
                          "run=%zu row=%zu rows=%zu run_bytes=%zu: offset %zu, expected %zu", run, row, rows, run_bytes,
                          ggml_sycl_soa_stream_run_offset_bytes(run, row, rows, run_bytes), expected);
                }
            }
        }
    }
}

static void stream_run_offset_with_one_run_is_the_row_times_the_run_bytes() {
    for (size_t run_bytes : { size_t(2), size_t(34), size_t(144) }) {
        for (size_t row = 0; row < 40; ++row) {
            CHECK(ggml_sycl_soa_stream_run_offset_bytes(0, row, 40, run_bytes) == row * run_bytes,
                  "row=%zu run_bytes=%zu: single-run offset is not row * run_bytes", row, run_bytes);
        }
    }
}

static void stream_run_offset_addresses_the_scale_of_each_block_in_the_produced_plane() {
    for (const shape & s : SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        for (int64_t m = 0; m < s.matrices; ++m) {
            const size_t matrix_plane =
                plane_start(s) + static_cast<size_t>(m * s.matrix_rows * s.blocks_per_row) * SCALE_BYTES;
            for (int64_t row = 0; row < s.matrix_rows; ++row) {
                for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    const size_t at = matrix_plane + ggml_sycl_soa_stream_run_offset_bytes(
                                                         static_cast<size_t>(kb), static_cast<size_t>(row),
                                                         static_cast<size_t>(s.matrix_rows), SCALE_BYTES);
                    uint16_t scale;
                    std::memcpy(&scale, soa.data() + at, SCALE_BYTES);
                    const int64_t ib = (m * s.matrix_rows + row) * s.blocks_per_row + kb;
                    CHECK(scale == aos_scale(aos, ib), "shape (%lld,%lld,%lld): run offset of m=%lld row=%lld kb=%lld",
                          (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                          (long long) m, (long long) row, (long long) kb);
                }
            }
        }
    }
}

// The one-matrix source a window is cut from has matrix_rows rows of blocks_per_row blocks of 34 bytes.
static size_t window_source_bytes(const shape & s) {
    return static_cast<size_t>(s.matrix_rows) * static_cast<size_t>(s.blocks_per_row) * AOS_BLOCK_BYTES;
}

static void window_offsets_accept_every_first_row_of_a_complete_source() {
    for (const shape & s : SHAPES) {
        for (int64_t first = 0; first < s.matrix_rows; ++first) {
            size_t       qs_offset = 123, d_plane_offset = 456;
            const size_t expected_qs = static_cast<size_t>(first * s.blocks_per_row) * 32u;
            const size_t expected_d  = static_cast<size_t>(s.matrix_rows * s.blocks_per_row) * 32u;
            const bool   ok          = ggml_sycl_q8_0_soa_kbn_window_offsets(s.matrix_rows, s.blocks_per_row, first,
                                                                             window_source_bytes(s), qs_offset, d_plane_offset);
            CHECK(ok && qs_offset == expected_qs && d_plane_offset == expected_d,
                  "shape (%lld,%lld) first=%lld: ok=%d qs=%zu (want %zu) d=%zu (want %zu)", (long long) s.matrix_rows,
                  (long long) s.blocks_per_row, (long long) first, (int) ok, qs_offset, expected_qs, d_plane_offset,
                  expected_d);
        }
    }
}

static void window_offsets_accept_a_source_with_spare_bytes() {
    const shape & s              = SHAPES[5];
    size_t        qs_offset      = 0;
    size_t        d_plane_offset = 0;
    CHECK(ggml_sycl_q8_0_soa_kbn_window_offsets(s.matrix_rows, s.blocks_per_row, 1, window_source_bytes(s) + 4096,
                                                qs_offset, d_plane_offset) &&
              qs_offset == size_t(s.blocks_per_row) * 32u &&
              d_plane_offset == size_t(s.matrix_rows * s.blocks_per_row) * 32u,
          "a source larger than the materialization was refused or mis-addressed");
}

// Calls the window helper with sentinel outputs and reports whether it refused and left both untouched.
static bool window_refused_untouched(int64_t matrix_rows, int64_t blocks_per_row, int64_t first, size_t src_bytes) {
    size_t qs_offset = 123, d_plane_offset = 456;
    return !ggml_sycl_q8_0_soa_kbn_window_offsets(matrix_rows, blocks_per_row, first, src_bytes, qs_offset,
                                                  d_plane_offset) &&
           qs_offset == 123 && d_plane_offset == 456;
}

static void window_offsets_reject_a_first_row_past_the_last_row() {
    for (const shape & s : SHAPES) {
        CHECK(window_refused_untouched(s.matrix_rows, s.blocks_per_row, s.matrix_rows, SIZE_MAX),
              "shape (%lld,%lld): first == matrix_rows was accepted or touched an output", (long long) s.matrix_rows,
              (long long) s.blocks_per_row);
        CHECK(window_refused_untouched(s.matrix_rows, s.blocks_per_row, s.matrix_rows + 5, SIZE_MAX),
              "shape (%lld,%lld): first > matrix_rows was accepted or touched an output", (long long) s.matrix_rows,
              (long long) s.blocks_per_row);
    }
}

static void window_offsets_reject_a_negative_first_row() {
    for (const shape & s : SHAPES) {
        CHECK(window_refused_untouched(s.matrix_rows, s.blocks_per_row, -1, SIZE_MAX),
              "shape (%lld,%lld): first=-1 was accepted or touched an output", (long long) s.matrix_rows,
              (long long) s.blocks_per_row);
    }
}

static void window_offsets_reject_a_nonpositive_blocks_per_row() {
    CHECK(window_refused_untouched(5, 0, 0, SIZE_MAX), "blocks_per_row=0 was accepted or touched an output");
    CHECK(window_refused_untouched(5, -1, 0, SIZE_MAX), "blocks_per_row=-1 was accepted or touched an output");
}

static void window_offsets_reject_a_nonpositive_row_count() {
    CHECK(window_refused_untouched(0, 3, 0, SIZE_MAX), "matrix_rows=0 was accepted or touched an output");
    CHECK(window_refused_untouched(-2, 3, 0, SIZE_MAX), "matrix_rows=-2 was accepted or touched an output");
}

static void window_offsets_reject_a_source_one_byte_too_small() {
    for (const shape & s : SHAPES) {
        CHECK(window_refused_untouched(s.matrix_rows, s.blocks_per_row, 0, window_source_bytes(s) - 1),
              "shape (%lld,%lld): a source one byte short was accepted or touched an output", (long long) s.matrix_rows,
              (long long) s.blocks_per_row);
        CHECK(window_refused_untouched(s.matrix_rows, s.blocks_per_row, 0, 0),
              "shape (%lld,%lld): an empty source was accepted or touched an output", (long long) s.matrix_rows,
              (long long) s.blocks_per_row);
    }
}

static void window_offsets_reject_sizes_whose_product_overflows() {
    CHECK(window_refused_untouched(INT64_MAX, 1, 0, SIZE_MAX),
          "matrix_rows=INT64_MAX was accepted or touched an output");
    CHECK(window_refused_untouched(2, INT64_MAX, 1, SIZE_MAX),
          "blocks_per_row=INT64_MAX was accepted or touched an output");
}

static void window_offsets_address_the_window_quants_and_scales_of_the_produced_buffer() {
    for (const shape & s : SHAPES) {
        if (s.matrices != 1) {
            continue;  // a window is cut from a complete one-matrix source
        }
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        for (int64_t first = 0; first < s.matrix_rows; ++first) {
            size_t qs_offset = 0, d_plane_offset = 0;
            if (!ggml_sycl_q8_0_soa_kbn_window_offsets(s.matrix_rows, s.blocks_per_row, first, soa.size(), qs_offset,
                                                       d_plane_offset)) {
                CHECK(false, "shape (%lld,%lld) first=%lld refused", (long long) s.matrix_rows,
                      (long long) s.blocks_per_row, (long long) first);
                continue;
            }
            int64_t wrong = 0;
            for (int64_t r = 0; first + r < s.matrix_rows; ++r) {
                for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                    const int64_t ib = (first + r) * s.blocks_per_row + kb;
                    wrong +=
                        std::memcmp(soa.data() + qs_offset + static_cast<size_t>(r * s.blocks_per_row + kb) * QS_BYTES,
                                    aos_quants(aos, ib), QS_BYTES) != 0;
                    // The scale of window row r sits at plane element kb * matrix_rows + first + r.
                    uint16_t scale;
                    std::memcpy(
                        &scale,
                        soa.data() + d_plane_offset + static_cast<size_t>(kb * s.matrix_rows + first + r) * SCALE_BYTES,
                        SCALE_BYTES);
                    wrong += scale != aos_scale(aos, ib);
                }
            }
            CHECK(wrong == 0,
                  "shape (%lld,%lld) first=%lld: %lld window quants or scales are not where the offsets say",
                  (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) first, (long long) wrong);
        }
    }
}

static void window_offsets_cover_the_glimmer_vocab_tiles() {
    // The 12 tiles and the 5440-row tail of the 202048 x 6656 output weight, without a 1.4 GB allocation: the
    // quants of tile `first` start at row `first`, and the one scale plane of the whole matrix follows the quants.
    constexpr size_t rows = 202048, k = 6656, bpr = 208, tile = 16384, bytes = rows * bpr * 34;
    for (size_t first = 0; first < rows; first += tile) {
        size_t       q = 0, d = 0;
        const size_t count = first + tile <= rows ? tile : 5440;
        CHECK(ggml_sycl_q8_0_soa_kbn_window_offsets(rows, bpr, first, bytes, q, d) && q == first * k && d == rows * k &&
                  q + count * k <= rows * k && d + rows * bpr * 2 <= bytes,
              "bad Glimmer offsets at row %zu: %zu, %zu", first, q, d);
    }
}

// ---------------------------------------------------------------------------------------------------------
// The readers of the plane: the batched dequant (per weight, and its sub-group steps) and the window dequant
// compute their scale element with these functions, so reading the produced plane through them must give each
// block the scale plain Q8_0 dequantization takes from the block's own record.
// ---------------------------------------------------------------------------------------------------------

// Rows of 96, 352 and 416 weights (none a multiple of the 256 weights one sub-group step covers), so a step
// starts and ends inside rows.
static const shape STEP_SHAPES[] = {
    { 5,  3,  1 },
    { 6,  11, 1 },
    { 40, 13, 1 },
};

static void per_weight_readers_read_each_blocks_own_scale() {
    for (const shape & s : STEP_SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        int64_t    bad = 0;
        for (int64_t block = 0; block < total_blocks(s); ++block) {
            const uint32_t element = ggml_sycl_q8_0_soa_scale_kbn_index_of_block(
                static_cast<uint32_t>(block), static_cast<uint32_t>(s.blocks_per_row),
                static_cast<uint32_t>(s.matrix_rows));
            bad += element >= total_blocks(s) || soa_scale_at(soa, s, element) != aos_scale(aos, block);
        }
        CHECK(bad == 0, "shape (%lld,%lld): %lld blocks read another block's scale", (long long) s.matrix_rows,
              (long long) s.blocks_per_row, (long long) bad);
    }
}

static void sub_group_steps_read_each_blocks_own_scale() {
    for (const shape & s : STEP_SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        int64_t    bad = 0;
        for (int64_t first = 0; first + 8 <= total_blocks(s); first += 8) {
            uint32_t element[8];
            ggml_sycl_q8_0_soa_scale_kbn_run_indices(static_cast<uint32_t>(first),
                                                     static_cast<uint32_t>(s.blocks_per_row),
                                                     static_cast<uint32_t>(s.matrix_rows), element);
            for (int b = 0; b < 8; ++b) {
                bad += element[b] >= total_blocks(s) || soa_scale_at(soa, s, element[b]) != aos_scale(aos, first + b);
            }
        }
        CHECK(bad == 0, "shape (%lld,%lld): %lld step blocks read another block's scale", (long long) s.matrix_rows,
              (long long) s.blocks_per_row, (long long) bad);
    }
}

static void window_reader_reads_each_window_blocks_own_scale() {
    for (const shape & s : STEP_SHAPES) {
        const auto aos = make_aos(s);
        const auto soa = make_soa(s, aos);
        int64_t    bad = 0;
        for (int64_t first = 0; first < s.matrix_rows; ++first) {
            size_t qs_offset = 0, d_plane_offset = 0;
            if (!ggml_sycl_q8_0_soa_kbn_window_offsets(s.matrix_rows, s.blocks_per_row, first, soa.size(), qs_offset,
                                                       d_plane_offset)) {
                ++bad;
                continue;
            }
            for (int64_t wb = 0; wb < (s.matrix_rows - first) * s.blocks_per_row; ++wb) {
                const int64_t element = ggml_sycl_q8_0_soa_scale_kbn_window_index(
                    static_cast<uint32_t>(wb), static_cast<uint32_t>(s.blocks_per_row), first, s.matrix_rows);
                uint16_t scale = 0;
                if (element >= 0 && element < total_blocks(s)) {
                    std::memcpy(&scale, soa.data() + d_plane_offset + static_cast<size_t>(element) * SCALE_BYTES,
                                SCALE_BYTES);
                }
                bad += scale != aos_scale(aos, first * s.blocks_per_row + wb);
            }
        }
        CHECK(bad == 0, "shape (%lld,%lld): %lld window blocks read another block's scale", (long long) s.matrix_rows,
              (long long) s.blocks_per_row, (long long) bad);
    }
}

static void block_index_follows_the_layout_across_matrices() {
    for (const shape & s : SHAPES) {
        for (int64_t buffer_row = 0; buffer_row < total_rows(s); ++buffer_row) {
            for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                const int64_t expected =
                    layout_scale_element(s, buffer_row / s.matrix_rows, buffer_row % s.matrix_rows, kb);
                const uint32_t got = ggml_sycl_q8_0_soa_scale_kbn_index_of_block(
                    static_cast<uint32_t>(buffer_row * s.blocks_per_row + kb), static_cast<uint32_t>(s.blocks_per_row),
                    static_cast<uint32_t>(s.matrix_rows));
                CHECK(got == expected, "shape (%lld,%lld,%lld): buffer_row=%lld kb=%lld index %u, expected %lld",
                      (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices,
                      (long long) buffer_row, (long long) kb, got, (long long) expected);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// The old-order control: the plane used to be stored [row][kb], one element per block in block order. A test
// that cannot tell that order from the new one would pass against a stale layout.
// ---------------------------------------------------------------------------------------------------------

static void old_order_read_gives_another_scale_when_rows_and_blocks_are_both_plural() {
    for (const shape & s : SHAPES) {
        if (s.matrix_rows <= 1 || s.blocks_per_row <= 1) {
            continue;
        }
        const auto aos       = make_aos(s);
        const auto soa       = make_soa(s, aos);
        int64_t    different = 0;
        for (int64_t buffer_row = 0; buffer_row < total_rows(s); ++buffer_row) {
            for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                const int64_t ib          = buffer_row * s.blocks_per_row + kb;
                const int64_t old_element = buffer_row * s.blocks_per_row + kb;
                different += soa_scale_at(soa, s, old_element) != aos_scale(aos, ib);
            }
        }
        CHECK(different > 0,
              "shape (%lld,%lld,%lld): reading the old element gave every block its own scale; the control is blind",
              (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices);
    }
}

static void old_order_read_gives_the_same_scale_when_a_dimension_is_one() {
    for (const shape & s : SHAPES) {
        if (s.matrix_rows > 1 && s.blocks_per_row > 1) {
            continue;
        }
        const auto aos       = make_aos(s);
        const auto soa       = make_soa(s, aos);
        int64_t    different = 0;
        for (int64_t buffer_row = 0; buffer_row < total_rows(s); ++buffer_row) {
            for (int64_t kb = 0; kb < s.blocks_per_row; ++kb) {
                const int64_t ib          = buffer_row * s.blocks_per_row + kb;
                const int64_t old_element = buffer_row * s.blocks_per_row + kb;
                different += soa_scale_at(soa, s, old_element) != aos_scale(aos, ib);
            }
        }
        CHECK(different == 0, "shape (%lld,%lld,%lld): %lld blocks differ although the two orders coincide",
              (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices, (long long) different);
    }
}

static void control_inputs_give_every_block_its_own_scale() {
    for (const shape & s : SHAPES) {
        const auto            aos = make_aos(s);
        std::vector<uint16_t> seen;
        for (int64_t ib = 0; ib < total_blocks(s); ++ib) {
            seen.push_back(aos_scale(aos, ib));
        }
        int64_t repeats = 0;
        for (size_t i = 0; i < seen.size(); ++i) {
            for (size_t j = i + 1; j < seen.size(); ++j) {
                repeats += seen[i] == seen[j];
            }
        }
        CHECK(repeats == 0, "shape (%lld,%lld,%lld): %lld repeated scales would let the control pass by coincidence",
              (long long) s.matrix_rows, (long long) s.blocks_per_row, (long long) s.matrices, (long long) repeats);
    }
}

#ifdef GGML_SYCL_TEST_Q8_WINDOW_DEVICE
// Standalone only: link against the production ggml-sycl and ggml-base.
// Compare raw bits (including canaries and unused tail capacity) to a CPU
// reference independent of both the offset helpers and the full converter.
//
// One-matrix SOA of rows x k, built by hand in the layout above. Vary both tags across power-of-two tile
// boundaries. Scale bits 0x3400 + m encode exactly 1/4 + m/4096 for 0 <= m < 1024.
static std::vector<int8_t> make_device_soa(int64_t rows, int64_t k) {
    const int64_t       bpr = k / 32;
    std::vector<int8_t> soa(rows * k + rows * bpr * 2);
    for (int64_t b = 0; b < rows * bpr; ++b) {
        const int64_t row = b / bpr;
        const int64_t kb  = b % bpr;
        for (int j = 0; j < 32; ++j) {
            soa[b * 32 + j] = int8_t((b * 73 + b / 251 + j) % 256 - 128);
        }
        const uint16_t scale = uint16_t(0x3400 + b % 997);
        std::memcpy(&soa[rows * k + 2 * (kb * rows + row)], &scale, 2);
    }
    return soa;
}

static void run_device_windows(sycl::queue & q, int64_t rows, int64_t k, int64_t tile) {
    constexpr size_t      guard    = 256;
    constexpr uint16_t    sentinel = 0x7e7e;
    const auto            soa      = make_device_soa(rows, k);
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

struct test_case {
    const char * name;
    void (*run)();
};

static const test_case TESTS[] = {
    { "producer_places_every_blocks_quants_in_block_order",                         producer_places_every_blocks_quants_in_block_order  },
    { "producer_places_every_blocks_scale_at_its_plane_element",
     producer_places_every_blocks_scale_at_its_plane_element                                                                            },
    { "producer_writes_nothing_outside_the_buffer",                                 producer_writes_nothing_outside_the_buffer          },
    { "producer_overwrites_every_byte_of_the_buffer",                               producer_overwrites_every_byte_of_the_buffer        },
    { "scale_plane_offset_is_the_byte_count_of_all_quants",                         scale_plane_offset_is_the_byte_count_of_all_quants  },
    { "scale_kbn_index_walks_the_plane_one_block_column_at_a_time",
     scale_kbn_index_walks_the_plane_one_block_column_at_a_time                                                                         },
    { "scale_kbn_index_in_buffer_adds_the_planes_of_the_earlier_matrices",
     scale_kbn_index_in_buffer_adds_the_planes_of_the_earlier_matrices                                                                  },
    { "scale_kbn_index_in_buffer_covers_every_plane_element_once",
     scale_kbn_index_in_buffer_covers_every_plane_element_once                                                                          },
    { "scale_kbn_row_stride_is_one_plane_row_of_scales",                            scale_kbn_row_stride_is_one_plane_row_of_scales     },
    { "row_stride_steps_from_one_blocks_scale_to_the_next_in_the_produced_plane",
     row_stride_steps_from_one_blocks_scale_to_the_next_in_the_produced_plane                                                           },
    { "stream_run_offset_places_run_after_run_of_rows",                             stream_run_offset_places_run_after_run_of_rows      },
    { "stream_run_offset_with_one_run_is_the_row_times_the_run_bytes",
     stream_run_offset_with_one_run_is_the_row_times_the_run_bytes                                                                      },
    { "stream_run_offset_addresses_the_scale_of_each_block_in_the_produced_plane",
     stream_run_offset_addresses_the_scale_of_each_block_in_the_produced_plane                                                          },
    { "window_offsets_accept_every_first_row_of_a_complete_source",
     window_offsets_accept_every_first_row_of_a_complete_source                                                                         },
    { "window_offsets_accept_a_source_with_spare_bytes",                            window_offsets_accept_a_source_with_spare_bytes     },
    { "window_offsets_reject_a_first_row_past_the_last_row",                        window_offsets_reject_a_first_row_past_the_last_row },
    { "window_offsets_reject_a_negative_first_row",                                 window_offsets_reject_a_negative_first_row          },
    { "window_offsets_reject_a_nonpositive_blocks_per_row",                         window_offsets_reject_a_nonpositive_blocks_per_row  },
    { "window_offsets_reject_a_nonpositive_row_count",                              window_offsets_reject_a_nonpositive_row_count       },
    { "window_offsets_reject_a_source_one_byte_too_small",                          window_offsets_reject_a_source_one_byte_too_small   },
    { "window_offsets_reject_sizes_whose_product_overflows",                        window_offsets_reject_sizes_whose_product_overflows },
    { "window_offsets_address_the_window_quants_and_scales_of_the_produced_buffer",
     window_offsets_address_the_window_quants_and_scales_of_the_produced_buffer                                                         },
    { "window_offsets_cover_the_glimmer_vocab_tiles",                               window_offsets_cover_the_glimmer_vocab_tiles        },
    { "per_weight_readers_read_each_blocks_own_scale",                              per_weight_readers_read_each_blocks_own_scale       },
    { "sub_group_steps_read_each_blocks_own_scale",                                 sub_group_steps_read_each_blocks_own_scale          },
    { "window_reader_reads_each_window_blocks_own_scale",                           window_reader_reads_each_window_blocks_own_scale    },
    { "block_index_follows_the_layout_across_matrices",                             block_index_follows_the_layout_across_matrices      },
    { "old_order_read_gives_another_scale_when_rows_and_blocks_are_both_plural",
     old_order_read_gives_another_scale_when_rows_and_blocks_are_both_plural                                                            },
    { "old_order_read_gives_the_same_scale_when_a_dimension_is_one",
     old_order_read_gives_the_same_scale_when_a_dimension_is_one                                                                        },
    { "control_inputs_give_every_block_its_own_scale",                              control_inputs_give_every_block_its_own_scale       },
};

int main() {
#ifdef GGML_SYCL_TEST_Q8_WINDOW_DEVICE
    sycl::queue q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    run_device_windows(q, 13, 96, 5);  // odd starts, padded work-group and tail
    run_device_windows(q, 202048, 6656, 16384);
#endif
    for (const test_case & t : TESTS) {
        const int before = failures;
        t.run();
        std::printf("%s: %s\n", t.name, failures == before ? "ok" : "FAILED");
    }

    if (failures) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASS: q8_0 SOA layout arithmetic\n");
    return 0;
}

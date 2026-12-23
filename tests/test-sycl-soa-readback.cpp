//
// Host-only gate for the inverse of the AOS->SOA weight reorder (ggml/src/ggml-sycl/soa-readback.hpp).
//
// The SYCL backend may store a quantized weight as SOA: one plane per block field, each plane holding that field
// of every block in block order, except the Q8_0 scale plane, which is stored per matrix as
// [blocks_per_row][matrix_rows]. A reader of the tensor must get ggml's block bytes back, so get_tensor rebuilds
// them with ggml_sycl_soa_to_aos_window. This test builds the SOA image from the block structs of ggml-common.h
// (field by field, never from the header's numbers), asks the inverse for windows of the AOS image, and compares.
// It also copies row slices of a stored multi-matrix weight run by run (ggml_sycl_soa_slice_run) and holds the
// result to the compact image of those rows built on its own, and holds the header's plane table to the one list
// of SOA types (soa-reorder-types.hpp).
//
// No SYCL device, queue or backend library is touched.
//

#include "ggml-sycl/q8-scale-plane.hpp"
#include "ggml-sycl/soa-readback.hpp"
#include "ggml-sycl/soa-reorder-types.hpp"
#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char * type_name, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s: %s\n", type_name, what);
        ++g_failures;
    }
}

void append(std::vector<uint8_t> & out, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    out.insert(out.end(), p, p + n);
}

template <typename block_t> block_t block_at(const std::vector<uint8_t> & aos, size_t i) {
    block_t blk;
    std::memcpy(&blk, aos.data() + i * sizeof(block_t), sizeof(block_t));
    return blk;
}

// The SOA images, stated from the structs. Plane order as the fills in ggml-sycl.cpp document it:
// Q4_0 and Q8_0 [qs][d], Q4_K [qs][scales][dm], Q6_K [ql][qh][scales][d], MXFP4 [qs][e]. Every plane is in block
// order except the Q8_0 d plane, which holds one [blocks_per_row][matrix_rows] plane per matrix. matrix_rows and
// blocks_per_row describe the AOS blocks (rows of one matrix, blocks of one row); only Q8_0 uses them.
std::vector<uint8_t> soa_q4_0(const std::vector<uint8_t> & aos, size_t, size_t) {
    const size_t         n = aos.size() / sizeof(block_q4_0);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q4_0 b = block_at<block_q4_0>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_0 b = block_at<block_q4_0>(aos, i);
        append(out, &b.d, sizeof(b.d));
    }
    return out;
}

std::vector<uint8_t> soa_q8_0(const std::vector<uint8_t> & aos, size_t matrix_rows, size_t blocks_per_row) {
    const size_t         n = aos.size() / sizeof(block_q8_0);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q8_0 b = block_at<block_q8_0>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    // One plane per matrix, in the order of the matrices, each [blocks_per_row][matrix_rows].
    const size_t matrices = n / (matrix_rows * blocks_per_row);
    for (size_t m = 0; m < matrices; ++m) {
        for (size_t kb = 0; kb < blocks_per_row; ++kb) {
            for (size_t row = 0; row < matrix_rows; ++row) {
                const block_q8_0 b = block_at<block_q8_0>(aos, (m * matrix_rows + row) * blocks_per_row + kb);
                append(out, &b.d, sizeof(b.d));
            }
        }
    }
    return out;
}

std::vector<uint8_t> soa_q4_k(const std::vector<uint8_t> & aos, size_t, size_t) {
    const size_t         n = aos.size() / sizeof(block_q4_K);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, b.scales, sizeof(b.scales));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, &b.data.dm, sizeof(b.data.dm));
    }
    return out;
}

std::vector<uint8_t> soa_q6_k(const std::vector<uint8_t> & aos, size_t, size_t) {
    const size_t         n = aos.size() / sizeof(block_q6_K);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.ql, sizeof(b.ql));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.qh, sizeof(b.qh));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.scales, sizeof(b.scales));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, &b.d, sizeof(b.d));
    }
    return out;
}

std::vector<uint8_t> soa_mxfp4(const std::vector<uint8_t> & aos, size_t, size_t) {
    const size_t         n = aos.size() / sizeof(block_mxfp4);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_mxfp4 b = block_at<block_mxfp4>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_mxfp4 b = block_at<block_mxfp4>(aos, i);
        append(out, &b.e, sizeof(b.e));
    }
    return out;
}

struct type_case {
    ggml_type    type;
    const char * name;
    std::vector<uint8_t> (*to_soa)(const std::vector<uint8_t> &, size_t, size_t);
};

const type_case CASES[] = {
    { GGML_TYPE_Q4_0,  "q4_0",  soa_q4_0  },
    { GGML_TYPE_Q8_0,  "q8_0",  soa_q8_0  },
    { GGML_TYPE_Q4_K,  "q4_K",  soa_q4_k  },
    { GGML_TYPE_Q6_K,  "q6_K",  soa_q6_k  },
    { GGML_TYPE_MXFP4, "mxfp4", soa_mxfp4 },
};

constexpr size_t  ROWS       = 5;  // one matrix of 5 rows of 3 blocks: a row boundary every third block
constexpr size_t  BPR        = 3;
constexpr size_t  N_BLOCKS   = ROWS * BPR;
constexpr size_t  GUARD      = 16;
constexpr uint8_t GUARD_BYTE = 0xA5;

void run_type(const type_case & tc) {
    const size_t block_bytes = ggml_type_size(tc.type);

    ggml_sycl_soa_plane_table table{};
    check(ggml_sycl_soa_plane_table_for_type(tc.type, &table), tc.name, "the type has no plane table");
    check(table.block_bytes == block_bytes, tc.name, "block_bytes is not ggml_type_size");
    // The planes are a partition of the block: every byte of the block belongs to exactly one plane.
    std::vector<int> owners(block_bytes, 0);
    for (size_t p = 0; p < table.n_planes; ++p) {
        for (size_t i = 0; i < table.planes[p].width; ++i) {
            const size_t at = table.planes[p].aos_offset + i;
            if (at < block_bytes) {
                ++owners[at];
            } else {
                check(false, tc.name, "a plane leaves the block");
            }
        }
    }
    for (size_t i = 0; i < block_bytes; ++i) {
        check(owners[i] == 1, tc.name, "the planes do not partition the block");
    }

    std::vector<uint8_t> aos(N_BLOCKS * block_bytes);
    uint32_t             s = 0x9E3779B9u + (uint32_t) tc.type;
    for (auto & b : aos) {
        s = s * 1664525u + 1013904223u;
        b = (uint8_t) (s >> 24);
    }
    const std::vector<uint8_t> soa = tc.to_soa(aos, ROWS, BPR);
    check(soa.size() == aos.size(), tc.name, "the SOA image is not as large as the AOS image");
    if (soa.size() != aos.size()) {
        return;
    }

    // Offsets and sizes off the block grid, a window inside one block, windows that cross a block, a row and the
    // image's end, and the last bytes.
    const size_t offsets[] = { 0,
                               1,
                               block_bytes - 1,
                               block_bytes,
                               block_bytes + 5,
                               3 * block_bytes,
                               3 * block_bytes - 2,
                               aos.size() - block_bytes - 3,
                               aos.size() - 1,
                               aos.size() };
    const size_t sizes[]   = {
        0, 1, block_bytes - 1, block_bytes, block_bytes + 1, 2 * block_bytes + 3, 4 * block_bytes, aos.size()
    };
    for (size_t offset : offsets) {
        for (size_t size : sizes) {
            if (offset + size > aos.size()) {
                continue;
            }
            std::vector<uint8_t> got(size + 2 * GUARD, GUARD_BYTE);
            uint8_t *            dst = got.data() + GUARD;
            check(ggml_sycl_soa_to_aos_window(tc.type, soa.data(), ROWS, BPR, offset, size, dst), tc.name,
                  "a window inside the image was refused");
            check(std::memcmp(got.data() + GUARD, aos.data() + offset, size) == 0, tc.name,
                  "the window does not hold the AOS bytes");
            for (size_t i = 0; i < GUARD; ++i) {
                check(got[i] == GUARD_BYTE && got[GUARD + size + i] == GUARD_BYTE, tc.name,
                      "the inverse wrote outside the window");
            }
        }
    }

    uint8_t untouched = GUARD_BYTE;
    check(!ggml_sycl_soa_to_aos_window(tc.type, soa.data(), ROWS, BPR, aos.size(), 1, &untouched), tc.name,
          "a window past the image was accepted");
    check(untouched == GUARD_BYTE, tc.name, "a refused window wrote to dst");
}

// ---------------------------------------------------------------------------------------------------------
// Row slices of a stored weight.
// ---------------------------------------------------------------------------------------------------------

struct slice_case {
    size_t matrix_rows;
    size_t blocks_per_row;
    size_t matrices;
};

// Uneven: rows not a multiple of 4, one block per row, a tail shorter than a block column group, several matrices.
const slice_case SLICE_CASES[] = {
    { 5, 3, 1 },
    { 7, 1, 2 },
    { 6, 4, 3 },
    { 9, 3, 2 },
};

std::vector<uint8_t> random_aos(const type_case & tc, size_t n_blocks) {
    std::vector<uint8_t> aos(n_blocks * ggml_type_size(tc.type));
    uint32_t             s = 0x7F4A7C15u + (uint32_t) tc.type;
    for (auto & b : aos) {
        s = s * 1664525u + 1013904223u;
        b = (uint8_t) (s >> 24);
    }
    return aos;
}

// Rows [m * matrix_rows + row_first, ... + n_rows) of the AOS weight.
std::vector<uint8_t> aos_rows(const std::vector<uint8_t> & aos,
                              size_t                       block_bytes,
                              const slice_case &           sc,
                              size_t                       m,
                              size_t                       row_first,
                              size_t                       n_rows) {
    const uint8_t * first = aos.data() + ((m * sc.matrix_rows + row_first) * sc.blocks_per_row) * block_bytes;
    return std::vector<uint8_t>(first, first + n_rows * sc.blocks_per_row * block_bytes);
}

// Copies the slice out of the stored weight run by run, as the stream copies do, into a compact image whose
// planes follow each other: the SOA image of the n_rows rows as a weight of one matrix. Returns false when a run
// leaves the stored weight or the image.
bool copy_slice_runs(const type_case &               tc,
                     const std::vector<uint8_t> &    stored,
                     const slice_case &              sc,
                     const ggml_sycl_soa_row_slice & slice,
                     std::vector<uint8_t> &          compact) {
    ggml_sycl_soa_plane_table table{};
    if (!ggml_sycl_soa_plane_table_for_type(tc.type, &table)) {
        return false;
    }
    const size_t total_blocks = sc.matrix_rows * sc.blocks_per_row * sc.matrices;
    const size_t image_blocks = slice.n_rows * sc.blocks_per_row;
    size_t       stored_base  = 0;
    size_t       image_base   = 0;
    for (size_t p = 0; p < table.n_planes; ++p) {
        const ggml_sycl_soa_plane & plane = table.planes[p];
        const size_t                runs  = ggml_sycl_soa_slice_run_count(plane, slice);
        size_t                      done  = 0;
        for (size_t run = 0; run < runs; ++run) {
            const ggml_sycl_soa_plane_run r = ggml_sycl_soa_slice_run(plane, slice, run);
            if (stored_base + r.stored_offset + r.bytes > stored.size() ||
                image_base + r.image_offset + r.bytes > compact.size()) {
                return false;
            }
            std::memcpy(compact.data() + image_base + r.image_offset, stored.data() + stored_base + r.stored_offset,
                        r.bytes);
            done += r.bytes;
        }
        if (done != image_blocks * plane.width) {
            return false;
        }
        stored_base += total_blocks * plane.width;
        image_base += image_blocks * plane.width;
    }
    return true;
}

// Calls fn for every slice of every matrix of the case: all (row_first, n_rows) inside the matrix.
template <typename fn_t> void for_each_slice(const slice_case & sc, fn_t fn) {
    for (size_t m = 0; m < sc.matrices; ++m) {
        for (size_t row_first = 0; row_first < sc.matrix_rows; ++row_first) {
            for (size_t n_rows = 1; row_first + n_rows <= sc.matrix_rows; ++n_rows) {
                fn(ggml_sycl_soa_row_slice{ sc.blocks_per_row, sc.matrix_rows, m, row_first, n_rows });
            }
        }
    }
}

void slice_runs_build_the_compact_image_of_the_rows(const type_case & tc) {
    const size_t block_bytes = ggml_type_size(tc.type);
    for (const slice_case & sc : SLICE_CASES) {
        const std::vector<uint8_t> aos    = random_aos(tc, sc.matrix_rows * sc.blocks_per_row * sc.matrices);
        const std::vector<uint8_t> stored = tc.to_soa(aos, sc.matrix_rows, sc.blocks_per_row);
        for_each_slice(sc, [&](const ggml_sycl_soa_row_slice & slice) {
            const std::vector<uint8_t> rows =
                aos_rows(aos, block_bytes, sc, slice.matrix, slice.row_first, slice.n_rows);
            const std::vector<uint8_t> expected = tc.to_soa(rows, slice.n_rows, sc.blocks_per_row);
            std::vector<uint8_t>       compact(expected.size(), 0);
            if (!copy_slice_runs(tc, stored, sc, slice, compact)) {
                check(false, tc.name, "a slice run leaves the stored weight or the compact image");
                return;
            }
            check(compact == expected, tc.name, "the runs of a slice do not build the compact SOA image of its rows");
        });
    }
}

void slice_compact_image_reads_back_as_the_rows_aos_bytes(const type_case & tc) {
    const size_t block_bytes = ggml_type_size(tc.type);
    for (const slice_case & sc : SLICE_CASES) {
        const std::vector<uint8_t> aos    = random_aos(tc, sc.matrix_rows * sc.blocks_per_row * sc.matrices);
        const std::vector<uint8_t> stored = tc.to_soa(aos, sc.matrix_rows, sc.blocks_per_row);
        for_each_slice(sc, [&](const ggml_sycl_soa_row_slice & slice) {
            const std::vector<uint8_t> rows =
                aos_rows(aos, block_bytes, sc, slice.matrix, slice.row_first, slice.n_rows);
            std::vector<uint8_t> compact(rows.size(), 0);
            if (!copy_slice_runs(tc, stored, sc, slice, compact)) {
                check(false, tc.name, "a slice run leaves the stored weight or the compact image");
                return;
            }
            std::vector<uint8_t> back(rows.size() + 2 * GUARD, GUARD_BYTE);
            check(ggml_sycl_soa_to_aos_window(tc.type, compact.data(), slice.n_rows, sc.blocks_per_row, 0, rows.size(),
                                              back.data() + GUARD),
                  tc.name, "the compact image of a slice was refused");
            check(std::memcmp(back.data() + GUARD, rows.data(), rows.size()) == 0, tc.name,
                  "a slice read back through the runs does not hold the AOS bytes of its rows");
            for (size_t i = 0; i < GUARD; ++i) {
                check(back[i] == GUARD_BYTE && back[GUARD + rows.size() + i] == GUARD_BYTE, tc.name,
                      "reading a slice back wrote outside the window");
            }
        });
    }
}

void only_the_q8_0_scale_plane_is_stored_per_matrix() {
    for (const type_case & tc : CASES) {
        ggml_sycl_soa_plane_table table{};
        check(ggml_sycl_soa_plane_table_for_type(tc.type, &table), tc.name, "the type has no plane table");
        for (size_t p = 0; p < table.n_planes; ++p) {
            // The Q8_0 plane at AOS offset 0 is the f16 scale.
            const bool is_q8_scale = tc.type == GGML_TYPE_Q8_0 && table.planes[p].aos_offset == 0;
            check(table.planes[p].kbn_order == is_q8_scale, tc.name, "kbn_order is set on the wrong plane");
        }
    }
}

void slice_run_count_follows_the_plane_order() {
    for (const type_case & tc : CASES) {
        ggml_sycl_soa_plane_table table{};
        check(ggml_sycl_soa_plane_table_for_type(tc.type, &table), tc.name, "the type has no plane table");
        for (const slice_case & sc : SLICE_CASES) {
            for_each_slice(sc, [&](const ggml_sycl_soa_row_slice & slice) {
                for (size_t p = 0; p < table.n_planes; ++p) {
                    // A block-order plane is one range per slice; a Q8_0 scale plane is one range per block column,
                    // unless the slice is the whole matrix, whose plane is one range.
                    const bool   is_q8_scale = tc.type == GGML_TYPE_Q8_0 && table.planes[p].aos_offset == 0;
                    const size_t expected    = is_q8_scale && slice.n_rows < sc.matrix_rows ? sc.blocks_per_row : 1;
                    check(ggml_sycl_soa_slice_run_count(table.planes[p], slice) == expected, tc.name,
                          "a slice has an unexpected number of runs in a plane");
                }
            });
        }
    }
}

void q8_0_image_built_here_equals_the_host_producer() {
    for (const slice_case & sc : SLICE_CASES) {
        const type_case & tc = CASES[1];
        check(tc.type == GGML_TYPE_Q8_0, tc.name, "CASES[1] is not Q8_0");
        const size_t               total_rows = sc.matrix_rows * sc.matrices;
        const std::vector<uint8_t> aos        = random_aos(tc, total_rows * sc.blocks_per_row);
        std::vector<uint8_t>       produced(aos.size());
        ggml_sycl_q8_0_aos_to_soa_kbn_host(produced.data(), aos.data(), (int64_t) (sc.blocks_per_row * 32),
                                           (int64_t) total_rows, (int64_t) sc.matrix_rows);
        check(produced == tc.to_soa(aos, sc.matrix_rows, sc.blocks_per_row), tc.name,
              "the image built from the block structs differs from the host producer's");
    }
}

}  // namespace

int main() {
    for (const type_case & tc : CASES) {
        run_type(tc);
        slice_runs_build_the_compact_image_of_the_rows(tc);
        slice_compact_image_reads_back_as_the_rows_aos_bytes(tc);
    }
    only_the_q8_0_scale_plane_is_stored_per_matrix();
    slice_run_count_follows_the_plane_order();
    q8_0_image_built_here_equals_the_host_producer();
    // One list of SOA types: the plane table has exactly the types the reorder table has.
    for (int t = 0; t < (int) GGML_TYPE_COUNT; ++t) {
        ggml_sycl_soa_plane_table table{};
        const bool                has_planes = ggml_sycl_soa_plane_table_for_type((ggml_type) t, &table);
        if (has_planes != ggml_sycl_soa_reorder_supported_type((ggml_type) t)) {
            std::fprintf(stderr, "FAIL: ggml_type %d: plane table %d, reorder table %d\n", t, (int) has_planes,
                         (int) ggml_sycl_soa_reorder_supported_type((ggml_type) t));
            ++g_failures;
        }
    }
    uint8_t byte = 0;
    if (ggml_sycl_soa_to_aos_window(GGML_TYPE_F32, &byte, 1, 1, 0, 1, &byte)) {
        std::fprintf(stderr, "FAIL: f32 has no SOA layout and was accepted\n");
        ++g_failures;
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "test-sycl-soa-readback: %d checks failed\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-sycl-soa-readback: PASS\n");
    return 0;
}

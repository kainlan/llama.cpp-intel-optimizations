//
// Q8_0 SOA scale plane: where the scale of a block is stored.
//
// Pure C++ -- NO SYCL, NO ggml includes -- so a host-only unit test
// (tests/test-sycl-q8-scale-plane-index.cpp) checks the arithmetic without a device, and host code and
// device kernels call the same functions.
//
// Q8_0 SOA materialization of a weight whose matrices have matrix_rows rows of ncols columns
// (blocks_per_row = ncols / 32). A dense weight is one matrix, a MoE expert tensor one matrix per expert:
//
//   [qs: the rows of every matrix in order, row-major int8:
//        block (m, row, kb) starts at ((m * matrix_rows + row) * blocks_per_row + kb) * 32]
//   [d : one plane per matrix, back to back, each stored [blocks_per_row][matrix_rows] f16:
//        block (m, row, kb) is element m * matrix_rows * blocks_per_row + kb * matrix_rows + row]
//
// The plane order is the one oneDNN 3.11 requires for grouped weight scales (logical (K/32, N) with strides
// {N, 1}; the row-major order bound through strides {1, K/32} is accepted and wrong), so the stored-int8
// prompt arm binds a matrix's plane as it is stored. One plane per matrix keeps an expert's plane contiguous:
// a per-expert buffer and a slice of a whole-tensor buffer use the same in-matrix index.
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// Q8_0 block width; kept local so this header stays free of ggml-common.h.
constexpr int64_t GGML_SYCL_Q8_SCALE_PLANE_QK = 32;

// Byte offset of the first d plane from the SOA base pointer. total_rows counts the rows of every matrix in
// the buffer.
constexpr size_t ggml_sycl_q8_0_soa_scale_plane_offset_bytes(int64_t total_rows, int64_t blocks_per_row) {
    return static_cast<size_t>(total_rows) * static_cast<size_t>(blocks_per_row) *
           static_cast<size_t>(GGML_SYCL_Q8_SCALE_PLANE_QK);
}

// Element index of block (row, kb) inside one matrix's plane: stored [blocks_per_row][matrix_rows].
constexpr int64_t ggml_sycl_q8_0_soa_scale_kbn_index(int64_t row, int64_t kb, int64_t matrix_rows) {
    return kb * matrix_rows + row;
}

// Element index, counted from the first plane, of block kb of buffer row buffer_row, where buffer_row counts
// the rows of every matrix in order.
constexpr int64_t ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(int64_t buffer_row,
                                                               int64_t kb,
                                                               int64_t matrix_rows,
                                                               int64_t blocks_per_row) {
    const int64_t matrix = buffer_row / matrix_rows;
    return matrix * matrix_rows * blocks_per_row +
           ggml_sycl_q8_0_soa_scale_kbn_index(buffer_row - matrix * matrix_rows, kb, matrix_rows);
}

// Element index, counted from the first plane, of `block`, where blocks count over the whole buffer in row order.
// 32-bit arithmetic: kernels call this per lane, where a 64-bit division is emulated, so callers keep the
// buffer's block count within uint32_t.
constexpr uint32_t ggml_sycl_q8_0_soa_scale_kbn_index_of_block(uint32_t block,
                                                               uint32_t blocks_per_row,
                                                               uint32_t matrix_rows) {
    const uint32_t row    = block / blocks_per_row;
    const uint32_t kb     = block - row * blocks_per_row;
    const uint32_t matrix = row / matrix_rows;
    return (matrix * blocks_per_row + kb) * matrix_rows + (row - matrix * matrix_rows);
}

static_assert(ggml_sycl_q8_0_soa_scale_kbn_index_of_block(2 * 3 * 4 + 1 * 4 + 3, 4, 3) ==
                  ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(2 * 3 + 1, 3, 3, 4),
              "the 32-bit block index must match ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer");
static_assert(ggml_sycl_q8_0_soa_scale_kbn_index_of_block(5 * 8 + 6, 8, 7) ==
                  ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(5, 6, 7, 8),
              "the 32-bit block index must match ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer");

// The elements of `n` consecutive blocks of a one-matrix plane, from first_block. A step of the batched dequant
// covers several blocks and a row may end inside it, so the next block is not always matrix_rows further on.
template <int n>
constexpr void ggml_sycl_q8_0_soa_scale_kbn_run_indices(uint32_t first_block,
                                                        uint32_t blocks_per_row,
                                                        uint32_t matrix_rows,
                                                        uint32_t (&index)[n]) {
    uint32_t row = first_block / blocks_per_row;
    uint32_t kb  = first_block - row * blocks_per_row;
    for (int b = 0; b < n; ++b) {
        index[b] = kb * matrix_rows + row;
        if (++kb == blocks_per_row) {
            kb = 0;
            ++row;
        }
    }
}

// The plane element of block `window_block` of a window that starts at row first_row of a one-matrix source.
constexpr int64_t ggml_sycl_q8_0_soa_scale_kbn_window_index(uint32_t window_block,
                                                            uint32_t blocks_per_row,
                                                            int64_t  first_row,
                                                            int64_t  matrix_rows) {
    const uint32_t r  = window_block / blocks_per_row;
    const uint32_t kb = window_block - r * blocks_per_row;
    return ggml_sycl_q8_0_soa_scale_kbn_index(first_row + r, kb, matrix_rows);
}

// Byte distance between the scales of two consecutive blocks of one row.
constexpr size_t ggml_sycl_q8_0_soa_scale_kbn_row_stride_bytes(int64_t matrix_rows) {
    return static_cast<size_t>(matrix_rows) * sizeof(uint16_t);
}

// Host producer of the layout: AOS block_q8_0 records (the f16 scale, then 32 int8) to the SOA buffer described
// above. total_rows counts the rows of every matrix in the buffer. The two buffers must not overlap.
inline void ggml_sycl_q8_0_aos_to_soa_kbn_host(void *       dst_soa,
                                               const void * src_aos,
                                               int64_t      ncols,
                                               int64_t      total_rows,
                                               int64_t      matrix_rows) {
    constexpr size_t scale_bytes    = sizeof(uint16_t);
    constexpr size_t qs_bytes       = static_cast<size_t>(GGML_SYCL_Q8_SCALE_PLANE_QK);
    constexpr size_t block_bytes    = scale_bytes + qs_bytes;
    const int64_t    blocks_per_row = ncols / GGML_SYCL_Q8_SCALE_PLANE_QK;
    const uint8_t *  aos            = static_cast<const uint8_t *>(src_aos);
    uint8_t *        soa_qs         = static_cast<uint8_t *>(dst_soa);
    const size_t     d_offset       = ggml_sycl_q8_0_soa_scale_plane_offset_bytes(total_rows, blocks_per_row);
    uint8_t *        soa_d          = soa_qs + d_offset;
    for (int64_t row = 0; row < total_rows; ++row) {
        for (int64_t kb = 0; kb < blocks_per_row; ++kb) {
            const size_t    ib    = static_cast<size_t>(row * blocks_per_row + kb);
            const uint8_t * block = aos + ib * block_bytes;
            const int64_t   id    = ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer(row, kb, matrix_rows, blocks_per_row);
            std::memcpy(soa_qs + ib * qs_bytes, block + scale_bytes, qs_bytes);
            std::memcpy(soa_d + static_cast<size_t>(id) * scale_bytes, block, scale_bytes);
        }
    }
}

// Row slices of an SOA buffer are copied segment by segment (the stream copies of mmvq.cpp, dmmv.cpp, mmq.cpp
// and getrows.cpp). A segment whose per-row bytes are contiguous is one run per row. The Q8_0 scale plane is
// blocks_per_row runs of one scale: the bytes of a row are `rows` runs apart. Byte offset, from the start of
// the segment in a buffer of `rows` rows, of run `run` of row `row`; with one run this is row * run_bytes.
constexpr size_t ggml_sycl_soa_stream_run_offset_bytes(size_t run, size_t row, size_t rows, size_t run_bytes) {
    return (run * rows + row) * run_bytes;
}

// Byte offsets, in a complete one-matrix SOA source, of the quants of row `first` and of the d plane. The
// scale of block kb of window row r is element ggml_sycl_q8_0_soa_scale_kbn_index(first + r, kb, matrix_rows)
// of that plane. Check the entire materialization before multiplying; zone_q8_head_window_bytes checks the
// row count and compact destination separately. Leave both outputs alone on failure.
constexpr bool ggml_sycl_q8_0_soa_kbn_window_offsets(int64_t  matrix_rows,
                                                     int64_t  blocks_per_row,
                                                     int64_t  first,
                                                     size_t   src_bytes,
                                                     size_t & qs_offset,
                                                     size_t & d_plane_offset) {
    constexpr size_t block_bytes = GGML_SYCL_Q8_SCALE_PLANE_QK + sizeof(uint16_t);
    if (blocks_per_row <= 0 || first < 0 || first >= matrix_rows ||
        uint64_t(matrix_rows) > src_bytes / block_bytes / uint64_t(blocks_per_row)) {
        return false;
    }
    qs_offset = static_cast<size_t>(first) * static_cast<size_t>(blocks_per_row) *
                static_cast<size_t>(GGML_SYCL_Q8_SCALE_PLANE_QK);
    d_plane_offset = ggml_sycl_q8_0_soa_scale_plane_offset_bytes(matrix_rows, blocks_per_row);
    return true;
}

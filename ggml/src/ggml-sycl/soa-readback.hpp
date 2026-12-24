//
// The inverse of the AOS->SOA weight reorder, for reading a weight back.
//
// set_tensor may store a quantized weight as SOA: every field of the block becomes one plane. A plane holds that
// field of all blocks in block order, except the Q8_0 scale plane, which is stored per matrix as
// [blocks_per_row][matrix_rows] (q8-scale-plane.hpp). The planes follow each other without padding, so the SOA
// image of n blocks is exactly as large as their AOS image. ggml_backend_tensor_get returns ggml's block bytes, so
// a read of an SOA weight rebuilds them from the planes.
//
// ggml_sycl_soa_plane_table_for_type lists, for each type of soa-reorder-types.hpp, the planes in SOA order with
// the field's offset inside the AOS block and the order the plane is stored in. The fills in ggml-sycl.cpp
// (reorder_q4_0_cpu, reorder_q4_k_cpu, reorder_q6_k_cpu, reorder_mxfp4_cpu and their device forms) and, for Q8_0,
// ggml_sycl_q8_0_aos_to_soa_kbn_host (q8-scale-plane.hpp) write this layout. tests/test-sycl-soa-readback.cpp
// holds the numbers to the block structs and this table to that type list.
//
// A reader stages whole rows of one matrix (ggml_sycl_soa_row_slice) as a compact image, which is the SOA image
// of a one-matrix weight made of those rows. ggml_sycl_soa_slice_run says where the stored weight holds each plane
// of the slice, and ggml_sycl_soa_to_aos_window rebuilds block bytes from the compact image.
//
// Pure C++ over the ggml_type enum: usable from a host-only test.
//
#pragma once

#include "ggml.h"
#include "q8-scale-plane.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

struct ggml_sycl_soa_plane {
    size_t aos_offset;  // offset of the field inside one AOS block
    size_t width;       // bytes of the field per block
    bool   kbn_order;   // stored per matrix as [blocks_per_row][matrix_rows], not in block order
};

struct ggml_sycl_soa_plane_table {
    const ggml_sycl_soa_plane * planes;       // in SOA order
    size_t                      n_planes;
    size_t                      block_bytes;  // size of one AOS block = sum of the widths
};

inline bool ggml_sycl_soa_plane_table_for_type(ggml_type type, ggml_sycl_soa_plane_table * table) {
    // Each entry is { offset in the AOS block, width, kbn_order }. Plane order: Q4_0 and Q8_0 qs, d; Q4_K qs,
    // scales, dm; Q6_K ql, qh, scales, d; MXFP4 qs, e. Only the Q8_0 d plane is stored per matrix.
    static constexpr ggml_sycl_soa_plane q4_0[] = {
        { 2, 16, false },
        { 0, 2,  false }
    };
    static constexpr ggml_sycl_soa_plane q8_0[] = {
        { 2, 32, false },
        { 0, 2,  true  }
    };
    static constexpr ggml_sycl_soa_plane q4_k[] = {
        { 16, 128, false },
        { 4,  12,  false },
        { 0,  4,   false }
    };
    static constexpr ggml_sycl_soa_plane q6_k[] = {
        { 0,   128, false },
        { 128, 64,  false },
        { 192, 16,  false },
        { 208, 2,   false }
    };
    static constexpr ggml_sycl_soa_plane mxfp4[] = {
        { 1, 16, false },
        { 0, 1,  false }
    };
    switch (type) {
        case GGML_TYPE_Q4_0:
            *table = { q4_0, 2, 18 };
            return true;
        case GGML_TYPE_Q8_0:
            *table = { q8_0, 2, 34 };
            return true;
        case GGML_TYPE_Q4_K:
            *table = { q4_k, 3, 144 };
            return true;
        case GGML_TYPE_Q6_K:
            *table = { q6_k, 4, 210 };
            return true;
        case GGML_TYPE_MXFP4:
            *table = { mxfp4, 2, 17 };
            return true;
        default:
            return false;
    }
}

// Whole rows [row_first, row_first + n_rows) of matrix `matrix` of a stored SOA weight whose matrices have
// matrix_rows rows of blocks_per_row blocks each. The rows lie inside that one matrix.
struct ggml_sycl_soa_row_slice {
    size_t blocks_per_row;
    size_t matrix_rows;
    size_t matrix;
    size_t row_first;
    size_t n_rows;
};

// One contiguous byte range of a plane of a slice: stored_offset counts from the start of the plane in the stored
// weight, image_offset from the start of the plane in the slice's compact image.
struct ggml_sycl_soa_plane_run {
    size_t stored_offset;
    size_t image_offset;
    size_t bytes;
};

// Number of contiguous ranges the stored weight holds the slice's part of the plane in. A plane in block order
// holds whole rows as one range. A kbn_order plane holds them once per block column, matrix_rows fields apart,
// unless the slice is the whole matrix.
inline size_t ggml_sycl_soa_slice_run_count(const ggml_sycl_soa_plane & plane, const ggml_sycl_soa_row_slice & slice) {
    return plane.kbn_order && slice.n_rows < slice.matrix_rows ? slice.blocks_per_row : 1;
}

// Range `run` of ggml_sycl_soa_slice_run_count(plane, slice). The ranges of a kbn_order plane follow each other in
// the compact image, so the image holds that plane as [blocks_per_row][n_rows].
inline ggml_sycl_soa_plane_run ggml_sycl_soa_slice_run(const ggml_sycl_soa_plane &     plane,
                                                       const ggml_sycl_soa_row_slice & slice,
                                                       size_t                          run) {
    const size_t matrix_base = slice.matrix * slice.matrix_rows * slice.blocks_per_row * plane.width;
    if (ggml_sycl_soa_slice_run_count(plane, slice) == 1) {
        // Block order, or the one plane of a whole matrix (row_first is 0 then): the slice's blocks in one range.
        return { matrix_base + slice.row_first * slice.blocks_per_row * plane.width, 0,
                 slice.n_rows * slice.blocks_per_row * plane.width };
    }
    return { matrix_base + ggml_sycl_soa_stream_run_offset_bytes(run, slice.row_first, slice.matrix_rows, plane.width),
             ggml_sycl_soa_stream_run_offset_bytes(run, 0, slice.n_rows, plane.width), slice.n_rows * plane.width };
}

// Writes bytes [window_offset, window_offset + window_size) of the AOS image of slice_rows rows of blocks_per_row
// blocks to dst, reading the compact SOA image of the same rows at soa: every plane in block order, a kbn_order
// plane as [blocks_per_row][slice_rows]. Returns false, and writes nothing, for a type without a plane table or a
// window that leaves the image.
inline bool ggml_sycl_soa_to_aos_window(ggml_type    type,
                                        const void * soa,
                                        size_t       slice_rows,
                                        size_t       blocks_per_row,
                                        size_t       window_offset,
                                        size_t       window_size,
                                        void *       dst) {
    ggml_sycl_soa_plane_table table{};
    if (!ggml_sycl_soa_plane_table_for_type(type, &table)) {
        return false;
    }
    const size_t n_blocks    = slice_rows * blocks_per_row;
    const size_t image_bytes = n_blocks * table.block_bytes;
    if (window_offset > image_bytes || window_size > image_bytes - window_offset) {
        return false;
    }
    if (window_size == 0) {
        return true;
    }
    const uint8_t * src         = static_cast<const uint8_t *>(soa);
    uint8_t *       out         = static_cast<uint8_t *>(dst);
    const size_t    window_end  = window_offset + window_size;
    const size_t    block_first = window_offset / table.block_bytes;
    const size_t    block_last  = (window_end - 1) / table.block_bytes;  // inclusive
    size_t          plane_base  = 0;
    for (size_t p = 0; p < table.n_planes; ++p) {
        const ggml_sycl_soa_plane & plane = table.planes[p];
        size_t                      row   = block_first / blocks_per_row;
        size_t                      kb    = block_first % blocks_per_row;
        for (size_t b = block_first; b <= block_last; ++b) {
            // The field of block b is AOS bytes [field_begin, field_end); copy its part inside the window.
            const size_t field_begin = b * table.block_bytes + plane.aos_offset;
            const size_t field_end   = field_begin + plane.width;
            const size_t lo          = field_begin > window_offset ? field_begin : window_offset;
            const size_t hi          = field_end < window_end ? field_end : window_end;
            if (lo < hi) {
                // Where the plane holds the field: block order, or run kb of row `row` of a kbn_order plane.
                const size_t at = plane.kbn_order ?
                                      ggml_sycl_soa_stream_run_offset_bytes(kb, row, slice_rows, plane.width) :
                                      b * plane.width;
                std::memcpy(out + (lo - window_offset), src + plane_base + at + (lo - field_begin), hi - lo);
            }
            if (++kb == blocks_per_row) {
                kb = 0;
                ++row;
            }
        }
        plane_base += n_blocks * plane.width;
    }
    return true;
}

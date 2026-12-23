//
// Eligibility of the Q8_0 SOA to row-major FP16 converter's sg4 kernel (llama.cpp-hz8c).
//
// Pure C++ -- NO SYCL, NO ggml includes -- so a host-only test
// (tests/test-sycl-q8-soa-fp16-sg4-eligible.cpp) can check it without a device.
//
// The sg4 kernel runs one work-group of 256 lanes per 32 blocks: each lane loads four adjacent int8 quants and
// stores four halves. A lane's block is lane / 8, and its scale is that block's element of the [K/32][N] d plane
// (ggml_sycl_q8_0_soa_scale_kbn_index_in_buffer), so a sub-group's four blocks read four scale lines, not one.
// It beat the scalar kernel in every paired round from one group (32 blocks) to 4 M blocks on the Arc Pro B70 and
// B50 with the old row-major plane, so there is no size threshold; the kbn order has not been re-measured.
//
#pragma once

#include <cstddef>
#include <cstdint>

// One group is 32 blocks; the launch is nb * 8 lanes and must fit the 32-bit range queries of the SYCL runtime.
constexpr size_t k_q8_soa_fp16_sg4_group_blocks = 32;
constexpr size_t k_q8_soa_fp16_sg4_max_blocks =
    (static_cast<size_t>(INT32_MAX) / 8) / k_q8_soa_fp16_sg4_group_blocks * k_q8_soa_fp16_sg4_group_blocks;

// Vector loads and stores need 16-byte aligned quant and output pointers, and complete groups of 32 blocks.
constexpr bool ggml_sycl_q8_0_soa_fp16_sg4_eligible(int64_t   blocks_per_row,
                                                    int64_t   nrows,
                                                    uintptr_t src,
                                                    uintptr_t dst) {
    if (blocks_per_row <= 0 || nrows <= 0) {
        return false;
    }
    // Reject before multiplying: both factors are positive int64, so compare against the limit by division.
    if (static_cast<uint64_t>(nrows) > k_q8_soa_fp16_sg4_max_blocks / static_cast<uint64_t>(blocks_per_row)) {
        return false;
    }
    const size_t nb = static_cast<size_t>(blocks_per_row) * static_cast<size_t>(nrows);
    return nb % k_q8_soa_fp16_sg4_group_blocks == 0 && blocks_per_row % 8 == 0 && ((src | dst) % 16) == 0;
}

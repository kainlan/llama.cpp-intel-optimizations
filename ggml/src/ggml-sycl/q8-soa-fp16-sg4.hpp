//
// Eligibility of the Q8_0 SOA to row-major FP16 converter's sg4 kernel (llama.cpp-hz8c).
//
// Pure C++ -- NO SYCL, NO ggml includes -- so a host-only test
// (tests/test-sycl-q8-soa-fp16-sg4-eligible.cpp) can check it without a device.
//
// The sg4 kernel runs one work-group of 256 lanes per 32 blocks: each lane loads four adjacent int8 quants and
// stores four halves, and a lane's scale is d[lane / 8]. The probe measured it only on shapes of at least
// k_q8_soa_fp16_sg4_min_blocks blocks; smaller shapes keep the scalar kernel until a measurement sets the threshold.
//
#pragma once

#include <cstddef>
#include <cstdint>

// Smallest block count the probe tried (65536 rows of 8 blocks).
constexpr size_t k_q8_soa_fp16_sg4_min_blocks = static_cast<size_t>(65536) * 8;

// One group is 32 blocks; the launch is nb * 8 lanes and must fit the 32-bit range queries of the SYCL runtime.
constexpr size_t k_q8_soa_fp16_sg4_group_blocks = 32;
constexpr size_t k_q8_soa_fp16_sg4_max_blocks =
    (static_cast<size_t>(INT32_MAX) / 8) / k_q8_soa_fp16_sg4_group_blocks * k_q8_soa_fp16_sg4_group_blocks;

// Vector loads and stores need 16-byte aligned quant and output pointers, and complete groups of 32 blocks.
// min_blocks is a parameter only so the device test can time smaller shapes; production passes the default.
constexpr bool ggml_sycl_q8_0_soa_fp16_sg4_eligible(int64_t   blocks_per_row,
                                                    int64_t   nrows,
                                                    uintptr_t src,
                                                    uintptr_t dst,
                                                    size_t    min_blocks = k_q8_soa_fp16_sg4_min_blocks) {
    if (blocks_per_row <= 0 || nrows <= 0) {
        return false;
    }
    // Reject before multiplying: both factors are positive int64, so compare against the limit by division.
    if (static_cast<uint64_t>(nrows) > k_q8_soa_fp16_sg4_max_blocks / static_cast<uint64_t>(blocks_per_row)) {
        return false;
    }
    const size_t nb = static_cast<size_t>(blocks_per_row) * static_cast<size_t>(nrows);
    return nb >= min_blocks && nb % k_q8_soa_fp16_sg4_group_blocks == 0 && blocks_per_row % 8 == 0 &&
           ((src | dst) % 16) == 0;
}

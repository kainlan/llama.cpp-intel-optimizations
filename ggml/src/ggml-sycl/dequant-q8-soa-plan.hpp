// Which kernel the batched Q8_0 SOA dequant launches (llama.cpp-66tw, G2), decided on the host before the submit.
//
// The reference kernel handles one weight per work-item. The sub-group variant reads a sub-group's contiguous quants
// as one block and writes its halves as one block, one scale read per 32-weight block. Intel's block reads and writes
// take aligned pointers: sycl/ext/oneapi/experimental/group_load_store.hpp documents 4 bytes for a global read and
// 16 bytes for a global write, and falls back to per-lane access, not to an error, when a pointer is not aligned.
// A variant therefore runs only where every source and the destination meet its alignment for the whole launch.
// Anything else, and a device without the sub-group size the variant requires, gets the reference kernel.
//
// This header has no SYCL or backend dependency, so its test needs no device.

#pragma once

#include <cstddef>
#include <cstdint>

namespace ggml_sycl {

enum class q8_soa_dequant_variant : int {
    reference = 0,  // one work-item per weight, work-group 256: the kernel every other variant must match bit for bit
    sg16_block,     // sub-group 16, block read and write of 16 values per lane (256 weights per sub-group step)
    count
};

// The variant production launches. It was the fastest of five on the B70 and the B50 and takes 53% and 58% of the
// reference's time there (docs/backend/data/qwen4-b70-stage-profile.md, "The dequant kernel").
constexpr q8_soa_dequant_variant k_q8_soa_dequant_variant = q8_soa_dequant_variant::sg16_block;

struct q8_soa_variant_shape {
    const char * name;
    int          sub_group;  // required sub-group size; 0 for the reference
    uint32_t     src_align;  // bytes, each expert's quant plane
    uint32_t     dst_align;  // bytes, the destination and every expert's slice of it
};

constexpr q8_soa_variant_shape q8_soa_variant_shape_of(q8_soa_dequant_variant v) {
    switch (v) {
        case q8_soa_dequant_variant::sg16_block:
            return { "sg16_block", 16, 4, 16 };
        default:
            return { "reference", 0, 1, 2 };
    }
}

// Bit n of a sub-group mask stands for size 1 << n.
constexpr uint32_t q8_soa_sub_group_bit(int size) {
    uint32_t bit = 0;
    while ((1 << (bit + 1)) <= size) {
        ++bit;
    }
    return 1u << bit;
}

// True if `variant` may launch for these sources: srcs[0..n) are each expert's quant plane (followed by its half
// scales), dst_base the destination of n slices of weight_elems halves. `sg_mask` holds the device's sub-group sizes.
inline bool q8_soa_dequant_variant_usable(q8_soa_dequant_variant variant,
                                          const void * const *   srcs,
                                          size_t                 n_experts,
                                          const void *           dst_base,
                                          int64_t                weight_elems,
                                          uint32_t               sg_mask) {
    if (static_cast<int>(variant) <= 0 || static_cast<int>(variant) >= static_cast<int>(q8_soa_dequant_variant::count)) {
        return false;
    }
    const q8_soa_variant_shape shape = q8_soa_variant_shape_of(variant);
    if (srcs == nullptr || n_experts == 0 || dst_base == nullptr || weight_elems <= 0 || weight_elems % 32 != 0) {
        return false;
    }
    if ((sg_mask & q8_soa_sub_group_bit(shape.sub_group)) == 0) {
        return false;
    }
    // Slice e starts 2 * e * weight_elems bytes into the destination, so one slice's size must keep the alignment.
    if (reinterpret_cast<uintptr_t>(dst_base) % shape.dst_align != 0 ||
        (static_cast<uint64_t>(weight_elems) * 2) % shape.dst_align != 0) {
        return false;
    }
    for (size_t e = 0; e < n_experts; ++e) {
        if (srcs[e] == nullptr || reinterpret_cast<uintptr_t>(srcs[e]) % shape.src_align != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace ggml_sycl

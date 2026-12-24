//
// Q8_0 dense-weight coalesced/SOA layout rule (llama.cpp-pktr, llama.cpp-2zsc).
//
// A dense projection (ATTENTION/FFN/OUTPUT weights) is SOA at every row width by
// default. GGML_SYCL_Q8_DENSE_LAYOUT=coalesced opts out: COALESCED where the row
// is tile-aligned, SOA where it is not. EMBEDDING always follows the tile rule.
//
// Pure C++ -- NO SYCL, NO ggml includes -- so a host-only unit test
// (tests/test-sycl-q8-dense-layout-rule.cpp) can check the predicate without
// a device or a SYCL toolchain, the same pattern q8-scale-plane.hpp
// established for the nz1k scale-plane index mapping.
//
// The coalesced Q8_0 MMVQ decode kernel pads the last tile of a row up to a
// full MMVQ_COALESCED_TILE_BLOCKS-block tile (ggml-sycl/common.hpp,
// ggml_sycl_coalesced_fixed_tile_count) -- it always processes whole tiles,
// never a partial one. A non-tile-aligned row pays for that padding on every
// token: measured on gemma4-E4B's K=2560 dense attention/FFN weights
// (80 blocks/row = 2 full tiles + a 16-block padded tail), SOA beats
// COALESCED by up to 14 points of B50/B70 achieved bandwidth, while
// tile-aligned dense shapes (Mistral K=4096/14336, gemma4 down-proj K=10240,
// gemma4 q/k/v K=2048) keep COALESCED ahead by 2-9 points (llama.cpp-pktr
// ticket description). ggml_sycl_adjust_layout_for_tensor (ggml-sycl.cpp) and
// planner_default_device_layout (unified-cache.cpp) both demote a COALESCED
// resolution to SOA through this header, their single definition of the
// arithmetic. The default for dense projections is defined here too, and
// layout_policy::get_optimal (common.hpp), which the planner starts from, asks it.
//
// The two constants below are LOCAL COPIES of ggml-sycl/common.hpp's QK8_0
// (from ggml-common.h) and MMVQ_COALESCED_TILE_BLOCKS (== GGML_SYCL_WARP_SIZE,
// ggml-sycl/presets.hpp), kept local so this header stays free of ggml/SYCL
// includes. common.hpp static_asserts they still match the canonical values
// it uses, so this file cannot silently drift from what the kernel dispatch
// code actually does.
//
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

// Q8_0 block width; mirrors ggml-common.h's QK8_0.
constexpr int64_t GGML_SYCL_Q8_DENSE_LAYOUT_RULE_QK = 32;

// Blocks per coalesced warp tile; mirrors ggml-sycl/common.hpp's
// MMVQ_COALESCED_TILE_BLOCKS (== GGML_SYCL_WARP_SIZE).
constexpr int64_t GGML_SYCL_Q8_DENSE_LAYOUT_RULE_TILE_BLOCKS = 32;

// True iff a Q8_0 row of width ne00 is a whole number of coalesced tiles --
// i.e. the coalesced MMVQ decode kernel pays no padding for this row.
constexpr bool ggml_sycl_q8_0_coalesced_tile_aligned(int64_t ne00) {
    return ne00 > 0 && (ne00 % GGML_SYCL_Q8_DENSE_LAYOUT_RULE_QK) == 0 &&
           ((ne00 / GGML_SYCL_Q8_DENSE_LAYOUT_RULE_QK) % GGML_SYCL_Q8_DENSE_LAYOUT_RULE_TILE_BLOCKS) == 0;
}

// GGML_SYCL_Q8_DENSE_LAYOUT: only the exact value "coalesced" opts out of SOA.
inline bool ggml_sycl_q8_dense_soa_from_env(const char * env) {
    return env == nullptr || std::strcmp(env, "coalesced") != 0;
}

// The process's setting, read once.
inline bool ggml_sycl_q8_dense_soa_default() {
    static const bool soa = ggml_sycl_q8_dense_soa_from_env(std::getenv("GGML_SYCL_Q8_DENSE_LAYOUT"));
    return soa;
}

// Whether a Q8_0 weight offered the coalesced layout keeps it. dense_projection is
// false for EMBEDDING, which the setting does not touch.
constexpr bool ggml_sycl_q8_0_coalesced_kept(bool dense_projection, bool soa_default, int64_t ne00) {
    return !(dense_projection && soa_default) && ggml_sycl_q8_0_coalesced_tile_aligned(ne00);
}

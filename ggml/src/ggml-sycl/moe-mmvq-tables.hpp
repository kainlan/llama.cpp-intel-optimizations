//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_MOE_MMVQ_TABLES_HPP
#define GGML_SYCL_MOE_MMVQ_TABLES_HPP

#include "ggml.h"

#include <cstddef>
#include <cstdint>

// Single source of truth for batched-MoE MUL_MAT_ID (type, layout) coverage.
//
// Three tables, one invariant and one publication predicate. Two tables describe
// what the executors can actually run; the third describes what the capability
// query is allowed to advertise (the predicate, moe_aos_expert_publication_wanted at
// the end, says when a tensor's per-expert handles are published):
//
//   moe_mmvq_batched_dispatch_supports_layout   -- mmvq_moe_batched_dispatch()
//   moe_mmvq_pair_glu_dispatch_supports_layout  -- the MXFP4 gate/up pair path
//   moe_mmvq_capability_supports_layout         -- ggml_sycl_moe_query_route_capability()
//
// INVARIANT: capability must be a SUBSET of the union of the executor tables.
//
// Advertising a pair no executor accepts is not a harmless optimism. The route
// is admitted, the executor then declines at submit, and the decline escapes as
// ggml_sycl_fallback_error -> GGML_STATUS_FAILED. ggml_backend_compare_graph_backend
// (ggml/src/ggml-backend.cpp) discards that status, so the harness compares a dst
// the backend never wrote and reports a numeric error instead of a refusal. A
// clean pre-submit refusal is strictly better than a false capability.
//
// The tables live here, outside any SYCL translation unit, so the invariant can
// be gated by a host-only test with no oneAPI toolchain and no GPU:
// tests/test-sycl-moe-mmvq-tables.cpp. Adding a type to one table without the
// other turns that test red.
//
// This header must stay free of SYCL and of ggml-sycl internals -- ggml.h only.
//
// Q8_0 and Q6_K are the types besides MXFP4 with a non-AOS row: the SOA _id kernel
// (mul_mat_vec_q_q8_1_soa_id_sycl) reads the per-expert SOA blocks the planner
// materializes on an XMX card. A row is a (type, layout) pair and cannot say whether
// the operand has a per-expert table. The kernel reads per-expert blocks only and
// refuses, with a WARN, an operand that is one SOA block over every expert (what a
// device-buffer upload makes). No route hands it one: that operand has no per-expert
// entry, so the retained admission refuses the op before any dispatch; the batched
// dispatcher refuses a null expert table; and the vec_q dispatcher's one caller passes
// its retained per-expert table (see the launcher's comment). vec_q takes Q8_0 and not Q6_K, so
// only the batched dispatcher launches the Q6_K kernel.

inline bool moe_mmvq_batched_dispatch_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    switch (type) {
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_0:
        // gx30. AoS only: these dispatch through mmvq_submit_quant_aos_id(), which
        // instantiates the same generic kernel as the four above. No SoA or packed
        // variant exists for them, so do not widen the layout here without adding
        // the corresponding instantiation.
        //
        // This is the complete set reachable by transcribing an existing generic
        // mul_mat_vec_q<> tuple, plus the iq* types s36q has covered so far: IQ4_NL,
        // whose dense kernel is that same generic body with vec_dot_iq4_nl_q8_1
        // (Q4_0-shaped, qi=4, vdr=2), and the IQ3 and IQ2 types, whose dense tuples
        // (qi = QI3_x / 2 or QI2_x / 2, vdr=1) take their grid-table vec_dots behind
        // generic-signature adaptors (IQ2_S's is already generic). Q2_0 (phase 4) is the
        // Q1_0 tuple shape: qi = QK2_0 / 32 q8_1 chunks, vdr = 1, generic vec_dot. IQ1_S,
        // IQ1_M and IQ4_XS (Track C Task H1 / llama.cpp-w4qk) use their dense QK_K tuples
        // (IQ1_S with an iq1s_grid_gpu adaptor; IQ1_M and IQ4_XS already generic).
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return layout == GGML_LAYOUT_AOS;
        case GGML_TYPE_MXFP4:
            return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_COALESCED ||
                   layout == GGML_LAYOUT_MXFP4_I8 || layout == GGML_LAYOUT_MXFP4_DPAS ||
                   layout == GGML_LAYOUT_XMX_TILED;
        default:
            return false;
    }
}

// True when the type has an _id kernel family at all, whatever the layout. Lets
// a caller tell "this type is not covered" from "this type is covered but not in
// this layout" without restating the table.
inline bool moe_mmvq_batched_dispatch_supports_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return true;
        default:
            return false;
    }
}

// The MXFP4 gate/up pair path accepts the bundled tiled layout that the generic
// batched dispatch does not; without this table the invariant below would read
// GGML_LAYOUT_XMX_TILED_BUNDLE4 as an over-advertisement when it is in fact
// covered by a different executor.
inline bool moe_mmvq_pair_glu_dispatch_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    if (type != GGML_TYPE_MXFP4) {
        return false;
    }
    return layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_XMX_TILED || layout == GGML_LAYOUT_XMX_TILED_BUNDLE4;
}

// Whether the grouped MXFP4 XMX_TILED executor in mmvq_moe_batched_dispatch() can take a
// route whose device entries cover n_gpu_entries slots.
//
// It always could for FULL cover. It must also for PARTIAL cover: a hybrid decode
// (some experts device-resident, the rest on the host) routes the device slots here
// and the host slots to the CPU arm, whose scatter writes them afterwards. The kernel is
// driven by the per-slot route arrays (expert id, token, slot), so it needs no
// all-slots cover -- only that those arrays exist when cover is partial. Refusing
// partial cover sent the op to a per-expert fallback that did not read this layout
// at all (llama.cpp-4hg7): a support gap closed here rather than routed around.
inline bool moe_mmvq_xmx_tiled_grouped_accepts_cover(bool full_cover, int n_gpu_entries, bool route_arrays_present) {
    return n_gpu_entries > 0 && (full_cover || route_arrays_present);
}

// Layouts the per-expert MXFP4 "direct" dispatch in ggml_sycl_mul_mat can read from the
// bytes it is handed. Its kernels decode exactly these three; every other layout
// (XMX_TILED, XMX_TILED_BUNDLE4, MXFP4_I8, MXFP4_DPAS, ...) is a different byte format and
// reading it as one of these is garbage from the first element out. A caller handed any
// other layout must refuse, never map it onto AOS (llama.cpp-4hg7).
inline bool moe_mmvq_mxfp4_direct_reads_layout(enum ggml_layout_mode layout) {
    return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_COALESCED;
}

// Whether a prompt-phase MoE layout is executable over a tensor whose probe at that layout found
// `local` device entries, `secondary` entries on another device, `host` host-planned entries and
// `missing` unresolved ones, out of n_experts.
//
// Placement decides the executor: a device entry runs on the device at the layout it is loaded in,
// a host entry runs on the CPU. So every expert is covered when nothing is missing, nothing sits on
// a secondary device (the secondary prompt executor is unvalidated), and at least one entry is on
// the device. Requiring host == 0 -- "all experts on the device" -- turned a mixed tensor (a few
// experts in VRAM, the rest on the host) into an abort that asked for a SOA copy the single-layout
// planner never builds (llama.cpp-f6zo).
//
// local > 0 only separates the two outcomes for an all-host tensor: its route layout stays SOA with
// host operands, because a host entry needs no device layout. local + host == n_experts is a defence
// of the probe's invariant (each expert is counted exactly once), not a condition production can
// reach with missing == 0 and secondary == 0; it fails closed if the probe ever double counts.
inline bool moe_mmvq_prompt_layout_cover_executable(size_t local,
                                                    size_t secondary,
                                                    size_t host,
                                                    size_t missing,
                                                    size_t n_experts) {
    return missing == 0 && secondary == 0 && local > 0 && local + host == n_experts;
}

inline bool moe_mmvq_any_dispatch_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    return moe_mmvq_batched_dispatch_supports_layout(type, layout) ||
           moe_mmvq_pair_glu_dispatch_supports_layout(type, layout);
}

inline bool moe_mmvq_capability_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    switch (type) {
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
            return layout == GGML_LAYOUT_AOS;
        case GGML_TYPE_MXFP4:
            return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_COALESCED ||
                   layout == GGML_LAYOUT_MXFP4_I8 || layout == GGML_LAYOUT_MXFP4_DPAS ||
                   layout == GGML_LAYOUT_XMX_TILED || layout == GGML_LAYOUT_XMX_TILED_BUNDLE4;
        default:
            return false;
    }
}

// Whether MUL_MAT_ID *admission* (ggml_backend_sycl_device_supports_op) may
// claim this src0 type at all -- the question "is there an MMID executor for
// this type", asked on both axes the tables describe.
//
// Why admission needs its own predicate instead of the dense MUL_MAT allowlist
// (llama.cpp-yitq): ggml_sycl_mul_mat_type_supported() answers "can this
// backend multiply this type", which is true for F32/F16/IQ1_S..IQ4_XS because
// they have real dense kernels. None of them has an _id kernel family. Sharing
// that allowlist therefore admitted 11 types whose MMID route the oracle then
// refuses one layer down, and per the header comment above that refusal escapes
// as a discarded GGML_STATUS_FAILED -- so the op reported wrong numbers instead
// of falling back to the CPU backend. Admission must key on MMID coverage.
//
// Both axes, because each alone fails open in a different direction: a type
// could have an _id kernel family while the capability query advertises no
// layout for it (admitted, then refused at route time -- the bug above), or a
// layout could be advertised for a type with no executor (the subset invariant
// this header already gates). Requiring both keeps admission, capability, and
// the executor tables in one shape.
//
// The layout scan walks the contiguous enum range rather than restating the
// list. A layout APPENDED after the current last one is not scanned, which can
// only withhold admission, never grant it -- fail-closed, same reasoning as
// all_layouts() in tests/test-sycl-moe-mmvq-tables.cpp. A layout inserted
// mid-enum is caught by that test's shape assertion.
inline bool moe_mmvq_admission_supports_type(enum ggml_type type) {
    if (!moe_mmvq_batched_dispatch_supports_type(type)) {
        return false;
    }
    for (int layout = 0; layout <= (int) GGML_LAYOUT_MXFP4_DPAS; ++layout) {
        if (moe_mmvq_capability_supports_layout(type, (enum ggml_layout_mode) layout)) {
            return true;
        }
    }
    return false;
}

// Whether a device AoS weight tensor gets per-expert retained handles published for
// it (ggml_sycl_publish_backend_aos_expert_handles). The buffer cannot see its
// consumer when the weights are uploaded, so two proxies stand in for "this is an
// expert tensor": the name-based usage classification (classified_expert) and the
// structural test ne[2] > 1. A MUL_MAT_ID dispatch publishes again just before its
// non-materializing retained resolver runs, and there the consumer IS known.
inline bool moe_aos_expert_publication_wanted(bool classified_expert, int64_t ne2, bool consumer_is_mul_mat_id) {
    return classified_expert || ne2 > 1 || consumer_is_mul_mat_id;
}

namespace ggml_sycl {

// Q1_0 and NVFP4 host experts run an immutable recipe: a HOST_CPU recipe whose host workspace is planned for the
// micro-batch (plan_moe_host_workspace) and checked exactly by validate_moe_execution_recipe, never the pinned buffer
// pool the other host experts share. The prompt CPU island does not run them for that reason
// (ggml_sycl_moe_pp_cpu_island_runs_type), and, for NVFP4, the window ring stages them for the prompt executor all the
// same (moe_pp_batched_takes_staged_type, Task 29c): immutability confines that staging to the window ring's pinned
// slots (moe_pp_ring_staged_use_needs_window in moe-ring-consumer.hpp, Task 32a). On a device
// they need nothing of their own: the capability query answers the MMVQ_COMPAT id kernel for them, but more
// narrowly than for other MMVQ id types (only an expert local to the submitting card, in AOS, with a block-aligned K),
// and validate_moe_execution_recipe checks the direct kernel's recipe by its kernel, not by this type test. They are
// also the types the MMID direct route in ggml_sycl_mul_mat_id runs on the primary card, so the planner's MMID
// workspace pools (plan_moe_mmid_workspaces) are planned for them. Defined here, the lightest header that asks it, so
// the host table test and the SYCL headers read one definition.
inline bool moe_type_has_immutable_host_recipe(ggml_type type) {
    return type == GGML_TYPE_Q1_0 || type == GGML_TYPE_NVFP4;
}

}  // namespace ggml_sycl

// The batched mul_mat_id prompt executor (try_pp_onednn_f16_batched in ggml-sycl.cpp): which
// (type, layout) pairs it runs, as two arms (llama.cpp-348c).
//
//   moe_pp_batched_f16_supports_layout  -- the f16 arm: dequantize the active experts into the planned weight
//                                          slot, in groups that fit it (moe_pp_batched_f16_plan_groups), and run
//                                          batched oneDNN GEMMs over each group.
//   moe_pp_batched_woq_supports_layout  -- the weight-only-quantized arm, MXFP4's and NVFP4's: repack each active
//                                          expert into nibble and scale planes in the slot and let oneDNN
//                                          dequantize inside the GEMM, with no f16 copy of any expert.
//
// The rule for the f16 arm: a (type, layout) pair is admitted when a kernel exists that decodes one expert, in the
// layout the cache materialized it in, to f16. That kernel is ggml_get_to_fp16_sycl_for_layout's answer for the
// pair, except Q8_0 SOA, which uses dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor because that table answers Q8_0
// with the AOS kernel for every layout. The executor picks the kernel from the layout the expert is loaded in, never
// from a policy. Every quantized type that table decodes is listed, except the two below, and each is admitted on
// AOS. Q4_0, Q8_0, Q4_K and Q6_K are admitted on SOA too, because each SOA plane is flat over one expert's blocks.
// The planner materializes Q8_0 experts SOA on an XMX card and Q6_K experts SOA (the B50 loads both that way). It
// plans Q4_0 and Q4_K experts AOS (layout_policy::get_optimal, common.hpp) and no knob changes that, so the Q4_0
// and Q4_K SOA rows have no device evidence: nothing reaches them until a plan chooses SOA for those types. MXFP4's
// f16 arm has its own SOA row-major dequant and no AOS one in this executor.
// The rule covers AOS and SOA only. COALESCED is left out although ggml_get_to_fp16_sycl_for_layout answers Q4_0
// COALESCED: that converter takes only an element count and indexes the tiled blocks as one flat run, so it does not
// promise row-major output. The oneDNN prompt path decodes a COALESCED weight with
// dequantize_row_q4_0_sycl_coalesced_rowmajor, which takes blocks_per_row and nrows, and that function's Q8_0 case
// records the same limit (llama.cpp-dkw0). This executor's per-expert call passes only the element count. No plan
// reaches the case either: the planner materializes an expert COALESCED only for MXFP4 without XMX
// (layout_policy::get_optimal), and MXFP4's f16 arm admits SOA alone.
// NVFP4 is in on AOS, its only layout: the executor claims a prompt whose every expert is on the device through this
// row, and the MMID direct route keeps decode and every node the executor does not claim (the route steps aside only
// when moe_mmid_direct_defers_to_executor says so). Such a prompt then runs NVFP4's WOQ arm when both its switches
// allow it (moe_pp_batched_woq_arm_runs), and this f16 arm otherwise. Q1_0 has a converter but is left out: it runs on
// a device through its MMVQ id kernel (the dispatch table above), and listing it here also needs
// test-moe-pp-batched-dequant to run it against the CPU, as it runs every listed type. The float types need no
// dequant and keep their own routes.
// IQ1_S, IQ1_M and IQ4_XS are in for prompts and now also have MMVQ-ID decode kernels (Track C Task H1).
// test-moe-pp-batched-dequant runs every listed type on a device except IQ1_S, IQ2_XXS and IQ2_XS, which need an
// importance matrix to quantize (ggml_quantize_requires_imatrix), so the fixture cannot make their weights.
//
// The executor's candidate gate and its claim predicate (ggml_sycl_moe_pp_onednn_batched_claims_tensor)
// both ask moe_pp_batched_supports_layout about the type. The claim then also asks
// moe_pp_batched_has_expert_entries (below), which declines a non-AOS layout of a weight in a device buffer:
// under GGML_SYCL_WEIGHTS_EVICTABLE=0 the SOA rows here are therefore never claimed, since that upload holds
// no per-expert entry at SOA, and such a weight keeps the routes it had before. The f16 arm needs no slot of its
// own: it runs in the weight slot libllama plans for the ring (sized for MXFP4's WOQ planes, about a quarter of
// every expert in f16) and groups the active experts to fit it.
inline bool moe_pp_batched_f16_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    switch (type) {
        case GGML_TYPE_MXFP4:
            return layout == GGML_LAYOUT_SOA;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA;
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_NVFP4:
            return layout == GGML_LAYOUT_AOS;
        default:
            return false;
    }
}

// The WOQ arm's rows: the layouts its repack reads. MXFP4's repack reads the SOA or XMX_TILED planes the planner
// materializes for it; NVFP4's (repack_nvfp4_to_woq_nk_batched) reads the AOS blocks as loaded.
inline bool moe_pp_batched_woq_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    return (type == GGML_TYPE_MXFP4 && (layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_XMX_TILED)) ||
           (type == GGML_TYPE_NVFP4 && layout == GGML_LAYOUT_AOS);
}

// Whether a dispatch runs the WOQ arm: the type's WOQ row, the GGML_SYCL_MOE_PP_WOQ switch, and for NVFP4 its own
// switch (GGML_SYCL_MOE_PP_WOQ_NVFP4 and the oneDNN version). The executor asks this alone; a dispatch it answers
// false for runs the f16 arm.
inline bool moe_pp_batched_woq_arm_runs(enum ggml_type        type,
                                        enum ggml_layout_mode layout,
                                        bool                  woq_enabled,
                                        bool                  nvfp4_woq_enabled) {
    return woq_enabled && moe_pp_batched_woq_supports_layout(type, layout) &&
           (type != GGML_TYPE_NVFP4 || nvfp4_woq_enabled);
}

// Where NVFP4's WOQ arm puts its active experts' planes in the weight slot. oneDNN's 3-D WOQ GEMM strides from one
// expert to the next by a single nibble stride and a single scale stride, so the planes are dense: expert s's nibbles
// (K*N/2 bytes) at s * nibble_bytes, then, from the next 256-byte boundary after the last nibble plane, expert s's f16
// scales ((K/16)*N halves) at scale_offset_bytes + s * scale_halves * 2. They end at used_bytes, which never passes
// the slot the admission asked for (align256 of each plane, per active expert). False, with *out untouched, for a K
// that is not a whole number of 64-value NVFP4 blocks, an empty shape, no active expert, or sizes that overflow.
struct moe_pp_woq_nvfp4_planes {
    size_t nibble_bytes;        // one expert's nibble plane, bytes
    size_t scale_halves;        // one expert's scale plane, f16 values
    size_t scale_offset_bytes;  // the first scale plane, bytes from the slot's start
    size_t used_bytes;          // the end of the last scale plane, bytes from the slot's start
};

// NVFP4's values per block (QK_NVFP4) and per f16 scale (QK_NVFP4_SUB). This header does not include ggml-common.h,
// so it names them itself; the executor static_asserts that the two spellings agree.
constexpr size_t moe_pp_woq_nvfp4_block       = 64;
constexpr size_t moe_pp_woq_nvfp4_scale_group = 16;
static_assert(moe_pp_woq_nvfp4_block % moe_pp_woq_nvfp4_scale_group == 0 && moe_pp_woq_nvfp4_scale_group >= 4,
              "a row's f16 scales take at most its nibble bytes, so the nibble planes' overflow checks bound them");

inline bool moe_pp_woq_nvfp4_dense_planes(size_t k, size_t n, size_t active, moe_pp_woq_nvfp4_planes * out) {
    if (out == nullptr || k == 0 || k % moe_pp_woq_nvfp4_block != 0 || n == 0 || active == 0) {
        return false;
    }
    // A row's scales are (k / 16) * 2 bytes against its k / 2 nibble bytes, so a product that bounds the nibble
    // planes bounds the scale planes too.
    if (n > SIZE_MAX / (k / 2)) {
        return false;
    }
    const size_t nibble_bytes = n * (k / 2);
    const size_t scale_halves = (k / moe_pp_woq_nvfp4_scale_group) * n;
    if (active > SIZE_MAX / nibble_bytes) {
        return false;
    }
    const size_t nibbles = active * nibble_bytes;
    const size_t scales  = active * scale_halves * 2;
    if (nibbles > SIZE_MAX - 255 || (nibbles + 255) / 256 * 256 > SIZE_MAX - scales) {
        return false;
    }
    out->nibble_bytes       = nibble_bytes;
    out->scale_halves       = scale_halves;
    out->scale_offset_bytes = (nibbles + 255) / 256 * 256;
    out->used_bytes         = out->scale_offset_bytes + scales;
    return true;
}

// One NVFP4 expert's share of the WOQ arm's planned slot, a K x N matrix: its nibble plane and its f16 scale plane,
// each rounded to 256 bytes, so `active` experts' dense planes (moe_pp_woq_nvfp4_dense_planes) never pass `active`
// times it. The window ring's sizing reads it (moe_stream_expert_unit_bytes, Inkling Task 29e (llama.cpp-bkc8)).
// src/llama-model.cpp plans the slot with its own copy of this formula, since it cannot include this header.
inline size_t moe_pp_woq_nvfp4_expert_slot_bytes(size_t k, size_t n) {
    const size_t nibbles = (n * (k / 2) + 255) / 256 * 256;
    const size_t scales  = ((k / moe_pp_woq_nvfp4_scale_group) * n * 2 + 255) / 256 * 256;
    return nibbles + scales;
}

// The one question both gates ask. woq_enabled is GGML_SYCL_MOE_PP_WOQ; aos_enabled is
// GGML_SYCL_MOE_PP_F16_BATCHED_AOS, which set to 0 drops every non-MXFP4 entry (the SOA ones too, despite
// the name) and so restricts the executor to MXFP4 as it was before llama.cpp-348c. This function's WOQ branch counts
// for MXFP4 alone, although NVFP4 has a WOQ row too: NVFP4 is claimed through its f16 row under aos_enabled,
// whichever arm then runs it, so its switch moves no claim.
inline bool moe_pp_batched_supports_layout(enum ggml_type        type,
                                           enum ggml_layout_mode layout,
                                           bool                  woq_enabled,
                                           bool                  aos_enabled) {
    if (woq_enabled && type == GGML_TYPE_MXFP4 && moe_pp_batched_woq_supports_layout(type, layout)) {
        return true;
    }
    if (type != GGML_TYPE_MXFP4 && !aos_enabled) {
        return false;
    }
    return moe_pp_batched_f16_supports_layout(type, layout);
}

// The types the batched executor takes from a host-staged ring slot (llama.cpp-3460): the one type question that the
// staged claim (ggml_sycl_moe_pp_onednn_batched_claims_tensor, host_staged) and the cost model's device-rate seed
// (moe_exec_dev_gflops_seed) both ask. So the two agree on type, and on type only: the claim can still refuse a type
// this helper takes while the seed stays at the executor's rate (9000, 5000, or NVFP4's WOQ 4900). It refuses one with
// GGML_SYCL_MOE_PP_F16_BATCHED_AOS=0, GGML_SYCL_MOE_PP_ONEDNN_F16=0 or the route not selected, in a build without
// oneDNN, and for a weight with no per-expert entries (moe_pp_batched_has_expert_entries). Two terms:
//   - an f16 row at AOS: the ring stages a claimed weight's host experts as AOS slots, which the f16 arm dequantizes;
//   - an MMVQ-ID kernel (moe_mmvq_admission_supports_type): a layer the executor does not take at dispatch (a CPU
//     decision, no ring, the decline knob) runs the hybrid path, and supports_op, which decides before that, admits no
//     other type on a hybrid layer (ggml_sycl_moe_pp_batched_admits_op).
// IQ1_S, IQ1_M and IQ4_XS gained MMVQ-ID kernels in Track C Task H1 (llama.cpp-w4qk), so they now reach the staged
// claim alongside the other IQ types. MXFP4 has no f16 row at AOS: the ring stages nothing of it, so its layer stays
// hybrid. NVFP4 has both and is staged (owner ruling 2026-11-30, Inkling plan Task 29, withdrawing the 2026-11-24
// "NVFP4 is not staged"): the executor's WOQ arm repacks a staged NVFP4 slot per window once Task 29f2 lands (until
// then a windowed op does not run the WOQ arm). Its host experts still run the immutable host recipe for decode and
// the CPU island still refuses them (moe_type_has_immutable_host_recipe, which this helper does not ask). Q1_0 has no
// f16 row, so it is never staged.
inline bool moe_pp_batched_takes_staged_type(enum ggml_type type) {
    return moe_mmvq_admission_supports_type(type) && moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_AOS);
}

// Whether an expert of `type` has a consumer of the PP MoE oneDNN scratch ring, in any layout: the batched prompt
// executor (the WOQ and f16 tables above) or the MXFP4 SOA per-expert staging (the f16 table's MXFP4 row). The load
// plans the ring only for a model with such an expert (ggml_sycl_inventory_ring_has_consumer). Q1_0 runs on its MMID
// direct route and does not draw on the ring. BF16 has a route of its own for every node, the BF16 direct route; its
// grouped prompt arm (ggml-sycl.cpp, Inkling 2 Mini plan Task 24) borrows the activation and output planes of a ring
// planned for another type and declines where there is none, so a BF16 expert is not a ring consumer here. A model
// whose experts are only Q1_0 or BF16 would otherwise hold a ring of several hundred MB in its RUNTIME zone that
// nothing needs. The answer asks no runtime knob: the ring a load plans does not change with a knob that turns an
// executor off for a run, and every type the ring stages for a host expert (moe_pp_batched_takes_staged_type) is
// served.
inline bool moe_pp_onednn_ring_serves_type(enum ggml_type type) {
    for (int layout = GGML_LAYOUT_AOS; layout <= GGML_LAYOUT_MXFP4_DPAS; ++layout) {
        const enum ggml_layout_mode mode = static_cast<enum ggml_layout_mode>(layout);
        if (moe_pp_batched_woq_supports_layout(type, mode) || moe_pp_batched_f16_supports_layout(type, mode)) {
            return true;
        }
    }
    return false;
}

// The ways a PP MoE oneDNN ring slot serves an expert weight, each named by the consumer that claims the slot. Which a
// ring's weights reach decides whether a load keeps the ring when the plan made with it leaves experts on the host
// (moe_pp_ring_check_resident_only, moe-ring-consumer.hpp).
enum moe_pp_ring_use : uint32_t {
    MOE_PP_RING_USE_NONE       = 0,
    // The batched prompt executor's resident claim: every expert of the weight planned on the device, in one layout.
    MOE_PP_RING_USE_RESIDENT   = 1u << 0,
    // The executor's staged claim: the weight's host experts are staged into ring slots.
    MOE_PP_RING_USE_STAGED     = 1u << 1,
    // The per-expert prompt path's MXFP4 f16 staging: it claims a slot for an expert planned on the device at SOA,
    // whatever the rest of the weight is planned as.
    MOE_PP_RING_USE_SOA_EXPERT = 1u << 2,
};

// The ring uses an expert weight of `type` can reach, from the tables the consumers read: the executor's arms
// (moe_pp_onednn_ring_serves_type), the types the ring stages for a host expert (moe_pp_batched_takes_staged_type) and
// the f16 arm's MXFP4 row at SOA, which the per-expert path's staging dequantizes. A type with any use is one the ring
// is planned for. Like moe_pp_onednn_ring_serves_type, the answer asks no runtime knob. These are a type's uses before
// any plan: the ring decision reads them under the plan made with the ring (moe_pp_ring_uses_in_plan in
// moe-ring-consumer.hpp), where NVFP4 loses STAGED on a plan that holds no window ring.
inline uint32_t moe_pp_ring_uses_of_type(enum ggml_type type) {
    uint32_t uses = MOE_PP_RING_USE_NONE;
    if (moe_pp_onednn_ring_serves_type(type)) {
        uses |= MOE_PP_RING_USE_RESIDENT;
    }
    if (moe_pp_batched_takes_staged_type(type)) {
        uses |= MOE_PP_RING_USE_STAGED;
    }
    if (type == GGML_TYPE_MXFP4 && moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_SOA)) {
        uses |= MOE_PP_RING_USE_SOA_EXPERT;
    }
    return uses;
}

// The expert types the MMID direct route in ggml_sycl_mul_mat_id runs, a card's experts and the host experts beside
// them in one node. The route's admission asks this, and so does the hybrid decode record build, which runs before it
// and leaves such a tensor to it, so the two cannot name different types. The ring decision asks it as well: a resident
// prompt node of such a weight still has a device route when the batched executor has no ring to run in, so a ring
// that serves only such weights may be dropped (moe_pp_ring_check_resident_only, moe-ring-consumer.hpp).
inline bool moe_mmid_direct_route_runs_type(enum ggml_type type) {
    return type == GGML_TYPE_Q1_0 || type == GGML_TYPE_NVFP4;
}

// Whether the Q1_0/NVFP4 direct MMID route steps aside for a MUL_MAT_ID node so the batched prompt executor runs it:
// a prompt (more than one token per expert row), a weight the executor claims on the device (`executor_claims`: every
// expert planned there, in a layout its tables take, ggml_sycl_moe_pp_onednn_batched_claims_tensor, or a layer the
// executor takes with its host experts read from the stream ring, pp_onednn_batched_claims_staged_layer), and a PP MoE
// oneDNN ring weight slot planned on the device. Without the slot every dispatch of the executor declines
// (SCRATCH_UNPLANNED), so the route keeps the node. Decode never steps aside: the executor runs prompts only. A node
// the executor declines before its first submission, or after it once it drained the phases it submitted (Inkling Task
// 29f2 (llama.cpp-8rmg)), runs again with both claims suppressed, and the route takes it then
// (ggml_sycl_mul_mat_id_with_direct_reentry in ggml-sycl.cpp).
inline bool moe_mmid_direct_defers_to_executor(bool prompt, bool executor_claims, size_t ring_weight_slot_bytes) {
    return prompt && executor_claims && ring_weight_slot_bytes > 0;
}

// Whether the cache holds one entry per expert of a `type` weight at `layout`, which the batched executor needs:
// the retained prompt admission resolves each active expert's own entry before the executor runs. The claim
// predicate asks this after the table, so the claim never takes a layout the cache does not hold per expert.
//   - host buffer (device_buffer false; every default load, since GGML_SYCL_WEIGHTS_EVICTABLE defaults on): the
//     load-end preload stages each device-planned expert in its planned layout, one entry per expert;
//   - device buffer, AOS: ggml_backend_sycl_buffer_set_tensor publishes one slice per expert
//     (ggml_sycl_publish_backend_aos_expert_handles) only when three conditions hold: the upload is complete, it is
//     not reordered, and the buffer is not in the host-pinned tier. This predicate encodes only the second, through
//     the layout: an AOS upload is never reordered. The first holds for every model load, because the device reports
//     async uploads off while a load is open (ggml_backend_sycl_device_get_props), so the loader writes each tensor
//     with one full set_tensor. The third holds only because ggml_backend_sycl_buffer_publish refuses a host-pinned
//     fallback of a device buffer (llama.cpp-mmi1), and that refusal is an accident of the pinned pool's alignment,
//     not a policy. If it is lifted, this predicate must also decline a host-pinned device buffer, or the claim
//     takes an AOS weight that has no per-expert entries;
//   - device buffer, any other layout: the upload reorders the whole tensor into one block over every expert, so
//     no expert has an entry of its own and the admission refuses the op.
// MXFP4 keeps the route it had before llama.cpp-348c, so it is not declined here.
inline bool moe_pp_batched_has_expert_entries(enum ggml_type type, enum ggml_layout_mode layout, bool device_buffer) {
    return type == GGML_TYPE_MXFP4 || !device_buffer || layout == GGML_LAYOUT_AOS;
}

// How the batched executor's f16 arm fits a dispatch's active experts into the weight slot it claimed
// (llama.cpp-348c). The slot is the one the plan sized for the ring, which holds about a quarter of every expert in
// f16, so the arm does not widen it: that took the room from routed experts with no cost decision (llama.cpp-348c
// c-kj22; the room rulings llama.cpp-8ecj and llama.cpp-w013). It dequantizes the experts in groups instead.
//   - The slot holds every active expert, and no cap is smaller: one group in one buffer, exactly the single
//     batched pass the arm ran before.
//   - Otherwise the slot is split into two halves when it holds two experts, and groups alternate between them,
//     so group k + 1 dequantizes while group k's GEMMs run. A slot that holds one expert is one buffer that every
//     group reuses. The dispatch chains each group on the GEMMs that last read its half, on the device.
// `cap` is GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX: 0 means none, otherwise at most that many experts per group.
// groups is 0 only when the slot cannot hold one expert, which the admission refuses first.
struct moe_pp_batched_f16_groups {
    size_t experts_per_group = 0;  // the experts one group dequantizes into its buffer
    size_t buffers           = 0;  // 1: one buffer (every expert fits, or the slot holds one); 2: two halves
    size_t groups            = 0;  // ceil(active / experts_per_group)
};

inline moe_pp_batched_f16_groups moe_pp_batched_f16_plan_groups(size_t slot_bytes,
                                                                size_t expert_bytes,
                                                                size_t active,
                                                                size_t cap) {
    moe_pp_batched_f16_groups plan;
    const size_t              fit = expert_bytes > 0 ? slot_bytes / expert_bytes : 0;
    if (fit == 0 || active == 0) {
        return plan;
    }
    if (fit >= active && (cap == 0 || cap >= active)) {
        plan.experts_per_group = active;
        plan.buffers           = 1;
        plan.groups            = 1;
        return plan;
    }
    plan.buffers           = fit >= 2 ? 2 : 1;
    plan.experts_per_group = fit / plan.buffers;
    if (cap != 0 && cap < plan.experts_per_group) {
        plan.experts_per_group = cap;
    }
    plan.groups = (active + plan.experts_per_group - 1) / plan.experts_per_group;
    return plan;
}

// The experts one group holds when the expert count is unbounded: the window the prompt stream's ring is sized to
// (moe_stream_window_experts), by the same two-buffer rule and cap. 0 when the slot holds no expert.
inline size_t moe_pp_batched_f16_window_experts(size_t slot_bytes, size_t expert_bytes, size_t cap) {
    return moe_pp_batched_f16_plan_groups(slot_bytes, expert_bytes, SIZE_MAX, cap).experts_per_group;
}

// Whether the f16 arm's phases write one region in turn (two halves alternating, or the one buffer a slot that holds a
// single expert has) and so must each wait for the GEMMs that last read their buffer. When the slot holds every active
// expert (one group) each phase has its own region and is given no wait on an earlier phase's GEMMs: a windowed op
// splits such a layer into phases by the ring window, and those phases are not made to run one after another (each
// still waits for its own window's copies).
inline bool moe_pp_batched_phases_reuse_buffers(const moe_pp_batched_f16_groups & groups) {
    return groups.groups != 1;
}

// Where the phase whose first active expert is `phase_begin` dequantizes, in half-elements from the claimed slot's
// start: its buffer's start when phases reuse buffers, otherwise its own region at phase_begin experts, which the slot
// holds because it holds every active expert.
inline size_t moe_pp_batched_phase_weight_offset(const moe_pp_batched_f16_groups & groups,
                                                 size_t                            phase_begin,
                                                 size_t                            phase_buffer,
                                                 size_t                            half_elems,
                                                 size_t                            weight_elems) {
    return moe_pp_batched_phases_reuse_buffers(groups) ? phase_buffer * half_elems : phase_begin * weight_elems;
}

// The experts one phase of an op that reads ring windows holds: the f16 group's size, capped by the experts the ring's
// phase holds (moe_stream_phase::phase_experts, G_plan). Both come from one rule, moe_pp_batched_f16_plan_groups, at
// two expert counts: G_plan at an unbounded count (moe_pp_batched_f16_window_experts), the group size at this
// dispatch's active count. So either can be the smaller: active experts that all fit one buffer can make a group larger
// than G_plan, and fewer active experts than G_plan do make it smaller. The WOQ arm has no group: a windowed NVFP4 op
// passes its active count, since its slot holds every active expert, and only G_plan bounds it (Inkling Task 29f2
// (llama.cpp-8rmg)). 0 when either is 0, which the executor asserts against.
inline size_t moe_pp_batched_phase_experts(size_t experts_per_group, size_t ring_phase_experts) {
    return ring_phase_experts < experts_per_group ? ring_phase_experts : experts_per_group;
}

// The phases `active` experts take at `phase_experts` each: ceil(active / phase_experts), 0 for no phase experts.
inline size_t moe_pp_batched_phase_count(size_t active, size_t phase_experts) {
    return phase_experts == 0 ? 0 : (active + phase_experts - 1) / phase_experts;
}

// Why the batched prompt executor declined a dispatch: one value per refusal site, so a refusal is reported
// once per (device, cause) by its name. The latch is a 32-bit mask per device: COUNT, last, is the number of
// causes, and the latch static_asserts that it fits.
enum class moe_pp_batched_refusal : uint8_t {
    NONE = 0,
    CPU_REFERENCE,       // GGML_SYCL_MOE_CPU_REFERENCE asked for the CPU reference instead
    ROUTE_OFF,           // GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED=0 (route not selected) or GGML_SYCL_MOE_PP_ONEDNN_F16=0
    CANDIDATE,           // the (type, layout) pair is not in the tables above, or src1/dst are not f32
    NO_EXPERT_CACHE,     // the dispatch has no expert cache to resolve experts through
    NO_PLAN,             // the layer has no execution plan
    DECODE,              // one token per expert row: decode stays on MMVQ
    NO_ROWS,             // zero tokens
    DIMS,                // the weight row is not a whole number of quant blocks, or a stride is not packed
    DIMS_OVERFLOW,       // a dimension does not fit the GEMM's integer types
    EXPERT_NOT_LOCAL,    // an active expert is not device-resident on this device
    EXPERT_LAYOUT,       // an active expert is materialized in another layout than the route's
    NO_ACTIVE_EXPERTS,   // no expert received a token
    XMX_TILE_CAPS,       // the XMX-tiled WOQ repack is not supported on this device
    F16_TILED,           // XMX-tiled experts reached the f16 arm, which has no tiled dequant
    NO_DEQUANT,          // no f16 dequant kernel for the expert's materialized layout
    SCRATCH_SIZE,        // the scratch arithmetic overflowed
    SCRATCH_CACHE,       // no unified cache for this device
    SCRATCH_UNPLANNED,   // the plan's ring is smaller than this dispatch needs (for the f16 arm: one expert)
    SCRATCH_RESERVE,     // the planned ring could not be reserved
    SCRATCH_SLOT,        // a ring slot could not be acquired
    SCRATCH_SLOT_SIZE,   // an acquired slot is smaller than planned
    PACKED_ROW_STAGING,  // the node's packed-row table (gather and scatter rows) did not fit
    GEMM,                // the batched GEMM failed after the experts were staged
    ROW_MAP_STAGING,     // not the executor's: the op's prompt row-map staging, allocated before it runs, did not fit
    COUNT,               // not a cause: the number of causes
};

inline const char * moe_pp_batched_refusal_name(moe_pp_batched_refusal refusal) {
    switch (refusal) {
        case moe_pp_batched_refusal::NONE:
            return "none";
        case moe_pp_batched_refusal::CPU_REFERENCE:
            return "cpu-reference";
        case moe_pp_batched_refusal::ROUTE_OFF:
            return "route-off";
        case moe_pp_batched_refusal::CANDIDATE:
            return "candidate";
        case moe_pp_batched_refusal::NO_EXPERT_CACHE:
            return "no-expert-cache";
        case moe_pp_batched_refusal::NO_PLAN:
            return "no-plan";
        case moe_pp_batched_refusal::DECODE:
            return "decode";
        case moe_pp_batched_refusal::NO_ROWS:
            return "no-rows";
        case moe_pp_batched_refusal::DIMS:
            return "dims";
        case moe_pp_batched_refusal::DIMS_OVERFLOW:
            return "dims-overflow";
        case moe_pp_batched_refusal::EXPERT_NOT_LOCAL:
            return "expert-not-local";
        case moe_pp_batched_refusal::EXPERT_LAYOUT:
            return "expert-layout";
        case moe_pp_batched_refusal::NO_ACTIVE_EXPERTS:
            return "no-active-experts";
        case moe_pp_batched_refusal::XMX_TILE_CAPS:
            return "xmx-tile-caps";
        case moe_pp_batched_refusal::F16_TILED:
            return "f16-tiled";
        case moe_pp_batched_refusal::NO_DEQUANT:
            return "no-dequant";
        case moe_pp_batched_refusal::SCRATCH_SIZE:
            return "scratch-size";
        case moe_pp_batched_refusal::SCRATCH_CACHE:
            return "scratch-cache";
        case moe_pp_batched_refusal::SCRATCH_UNPLANNED:
            return "scratch-unplanned";
        case moe_pp_batched_refusal::SCRATCH_RESERVE:
            return "scratch-reserve";
        case moe_pp_batched_refusal::SCRATCH_SLOT:
            return "scratch-slot";
        case moe_pp_batched_refusal::SCRATCH_SLOT_SIZE:
            return "scratch-slot-size";
        case moe_pp_batched_refusal::PACKED_ROW_STAGING:
            return "packed-row-staging";
        case moe_pp_batched_refusal::GEMM:
            return "gemm";
        case moe_pp_batched_refusal::ROW_MAP_STAGING:
            return "row-map-staging";
        case moe_pp_batched_refusal::COUNT:
            break;
    }
    return "unknown";
}

// Whether `refusal` is a decline the executor reaches only after the claim steered the op to it, past the MMVQ
// probes and the fused routes. Such a decline loses the fast path silently, so the executor reports it once per
// (device, cause) at default verbosity. The other causes are prechecks: the op was never this executor's, or it had
// nothing to run, so they stay behind GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE. SCRATCH_UNPLANNED is left out
// because its admission refusal already warns at default verbosity, once per process, with the sizes. DIMS_OVERFLOW
// stays trace-only at both of its sites, since one cause has one latch bit and its first site is a precheck.
inline bool moe_pp_batched_refusal_after_claim(moe_pp_batched_refusal refusal) {
    switch (refusal) {
        case moe_pp_batched_refusal::EXPERT_NOT_LOCAL:
        case moe_pp_batched_refusal::EXPERT_LAYOUT:
        case moe_pp_batched_refusal::XMX_TILE_CAPS:
        case moe_pp_batched_refusal::F16_TILED:
        case moe_pp_batched_refusal::NO_DEQUANT:
        case moe_pp_batched_refusal::SCRATCH_SIZE:
        case moe_pp_batched_refusal::SCRATCH_CACHE:
        case moe_pp_batched_refusal::SCRATCH_RESERVE:
        case moe_pp_batched_refusal::SCRATCH_SLOT:
        case moe_pp_batched_refusal::SCRATCH_SLOT_SIZE:
        case moe_pp_batched_refusal::PACKED_ROW_STAGING:
        case moe_pp_batched_refusal::GEMM:
            return true;
        default:
            return false;
    }
}

#endif  // GGML_SYCL_MOE_MMVQ_TABLES_HPP

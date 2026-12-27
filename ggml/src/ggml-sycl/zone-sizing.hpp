//
// Structural path-scoped arena zone sizing.
//
// populate_host_zone_sizing used to size every zone from one global
// max_tensor_bytes. Consumers each need "the largest tensor MY path can
// reach"; handing all of them the largest tensor in the model over-provisions
// each zone by the difference. These predicates are pure and live in their own
// TU so they can be unit-tested without a GPU (see tests/test-zone-sizing.cpp).
//
// Classification is STRUCTURAL, never by name. A per-layer weight family
// repeats once per block, so it shares its (type, ne) key with many siblings;
// the vocabulary embedding and the LM head are singletons, or a pair when they
// happen to share type and shape. Names are a GGUF convention, not a
// guarantee, and a name predicate that matches nothing fails *silently* —
// every maximum degrades straight back to the global one, which is
// indistinguishable from the reclaim genuinely being zero.
//
// MIT license
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace ggml_sycl {

// NAMING. The two function prefixes below are a contract, not drift:
//
//   zone_*        pure. No global state, no output, same answer for the same
//                 arguments. Free to call from anywhere, including a hot path.
//   zone_sizing_* touches the process-global accounting table (under a mutex)
//                 or emits log output.
//
// zone_detect_collapse and zone_sizing_warn_if_collapsed are the pattern in
// miniature: a pure detector and its logging wrapper, deliberately named on
// opposite sides of the line. Put a new function on the side its behaviour
// puts it, and do not rename across the line for prefix uniformity — the
// prefix is how a call site knows, without reading the body, whether it is
// calling something free or something that takes a mutex and writes to a log.

// Minimal descriptor: deliberately NOT placement_tensor_info, so this header
// stays free of unified-cache.hpp (which pulls in SYCL and the whole backend).
// populate_host_zone_sizing adapts its inventory into these at the call site.
//
// `type` mirrors ggml_type as a plain int rather than including ggml.h, which
// would drag the whole tensor API into a unit whose entire point is that it
// depends on nothing. The value is only ever compared for equality when
// grouping, so the enum's identity is not needed here; the call site casts.
struct zone_tensor_desc {
    size_t      size      = 0;      // THE byte size AS STORED. Authoritative for every magnitude comparison.
    int         type      = -1;     // ggml_type mirror; grouping input only.
    int64_t     ne[4]     = {};     // shape; GROUPING ONLY — never derive a size from it.
    bool        has_shape = false;  // when false, ne is meaningless and must not group.
    std::string name;               // DIAGNOSTIC ONLY — never a decision input.

    // How many weights of this type and shape the whole model holds, where the inventory is a subset of the model: the
    // load's late inventory is the GPU-resident tensors alone, and a family of five blocks with two of them on the CPU
    // is still a per-layer family. The family's size is max(this, what the inventory counts); 0 leaves the count alone.
    size_t model_group_cardinality = 0;

    // Bytes this tensor occupies once oneDNN has DEQUANTIZED it into the type
    // its matmul reorder consumes. A second authoritative magnitude, not a
    // multiple of `size`: a quantized weight expands on the way into the
    // reorder buffer, so `size` describes what the model file holds and this
    // describes what the ONEDNN zone must hold. Both are supplied by the
    // adapter, which is the only party that knows ggml's type traits — this TU
    // must never compute one from the other, nor from `ne`.
    //
    // Zero when the adapter could not establish it (no shape). A zero here
    // narrows nothing and can only under-size, so an adapter that stops
    // populating it degrades the same way a dropped `type` does — see the
    // classifier-collapse section below.
    size_t reorder_size = 0;

    // Q8_1 bytes a dense quantized MUL_MAT quantizes its activations into, PER
    // TOKEN (llama.cpp-479i): zone_mmq_src1_bytes_per_token(ne[0], ne[2], ne[3]).
    // Supplied by the adapter, never derived here: whether a tensor is a dense
    // MUL_MAT operand is the caller's knowledge. Zero means "not one" -- an expert
    // stack (MUL_MAT_ID, zone_moe_mmvq_op_bytes), a non-quantized weight, or a
    // tensor with no shape. The classifier deliberately does NOT decide this from
    // ne[2] > 1: that is the expert predicate and it misclassifies dense 3-D
    // operands such as the MLA wk_b / wv_b (llama.cpp-8xbt).
    size_t mmq_src1_bytes_per_token = 0;

    // dense f16 dequant scratch (llama.cpp-479i): f16 bytes of the WHOLE dequantized weight a
    // dense MUL_MAT's oneDNN arm materializes (zone_dequant_f16_weight_bytes(ne[0], ne[1])), and the
    // f16 activation bytes per token it converts alongside (zone_dequant_f16_src1_bytes_per_token).
    // Supplied by the adapter, which knows the type and the expert role; zero means "not a candidate".
    size_t dequant_f16_weight_bytes         = 0;
    size_t dequant_f16_src1_bytes_per_token = 0;

    // The same two figures for a dense weight the oneDNN PP scratch may or may not supply (llama.cpp-8ony): a type
    // the unified kernel's oneDNN f16 route serves (Q4_0, MXFP4). Its f16 copies come from the scratch when the
    // scratch is enabled for its type, the tensor is a per-layer weight the ONEDNN zone was sized for, and the pair it
    // asks for at the context's micro-batch fits the bound; otherwise they come from the planned dequant buffers. A
    // weight the scratch can never supply counts at every micro-batch (zone_dequant_f16_planned_when_unsupplied); one
    // it is planned to supply counts only where its pair is refused (path_scoped_maxima::dequant_f16_pairs).
    // Zero means "not such a tensor". Unlike the two fields above, these are not planned unconditionally: that would
    // reserve a copy for every layer weight the scratch supplies.
    size_t dequant_f16_if_unsupplied_weight_bytes         = 0;
    size_t dequant_f16_if_unsupplied_src1_bytes_per_token = 0;
    // The adapter's answer to "is the oneDNN PP scratch enabled for this tensor's type" (environment and the
    // default type set). Only read together with the two fields above.
    bool   pp_scratch_type_enabled                        = false;

    // True for a tensor whose only consumer is a row gather (GET_ROWS: the token / position embedding lookup), so
    // none of the MUL_MAT-side marks above describe it (llama.cpp-8ony). Supplied by the adapter from the model
    // loader's own role for the tensor, which makes a tied token embedding that doubles as the output head a
    // MUL_MAT operand and so NOT gather-only. The marks are the adapter's to set; a gather-only tensor is
    // excluded from every one of them here, in one place, rather than by each mark's own condition.
    bool   get_rows_only                                  = false;

    // f16 activation bytes per token the oneDNN PP scratch is asked for when it supplies this weight's op
    // (acquire_onednn_pp_scratch: src1 columns x K x sizeof(f16), so zone_dequant_f16_src1_bytes_per_token(ne[0],
    // ne[2], ne[3])). Supplied by the adapter for a quantized weight that is not an expert stack, of a type the
    // scratch is enabled for and the oneDNN PP admission serves. The classifier keeps it only inside the oneDNN
    // reorder eligible set, the set the pair plan's weights half covers. Zero means "not such a weight".
    size_t onednn_pp_src1_bytes_per_token = 0;

    // bf16 activation bytes per token a dense BF16 weight's oneDNN route rounds its F32 activations into before its
    // bf16 x bf16 GEMM (zone_dequant_f16_src1_bytes_per_token(ne[0], ne[2], ne[3]): bf16 is two bytes, as f16 is). The
    // copy is drawn from the dense dequant src1 buffer, which holds 16-bit activations of either type; the weight is
    // multiplied as it is placed, so there is no weight figure. Supplied by the adapter for a BF16 matrix that is not
    // an expert stack, when the oneDNN PP admission serves BF16 (the route's own gate). Zero means "not such a weight".
    size_t bf16_onednn_src1_bytes_per_token = 0;

    // For an f16 weight the dot4 kernel multiplies (GGML_SYCL_F16_DOT4): the activation row at or below
    // f16_dot4_untiled_rows rows, where the kernel takes every channel at once. Its row above that count is
    // dequant_f16_src1_bytes_per_token. Zero means "not such a weight".
    size_t dequant_f16_src1_head_bytes_per_token = 0;

    // llama.cpp-wr5u: a dense Q4_0 matrix that is stored SOA, so the chunked f16 route can read it a range of output
    // rows at a time (zone_onednn_pp_chunk_plan). Supplied by the adapter beside the if_unsupplied figures.
    bool dequant_f16_chunkable = false;
};

// One pair the oneDNN PP scratch is planned to supply, as the dense f16 dequant plan keeps it: an activation row's
// width (f16 bytes per token) and the largest f16 weight that runs with a row that wide. An empty pair has no weight.
struct zone_dequant_f16_pair {
    size_t weight_bytes         = 0;
    size_t src1_bytes_per_token = 0;
};

// The weights the oneDNN PP scratch is planned to supply, one pair per activation row width
// (zone_dequant_f16_pairs_add). The scratch's verdict only refuses more as either half grows, so at any micro-batch the
// heaviest weight of a row width is refused whenever any weight of that width is, and the plan holds exactly the
// weights and rows of the widths refused there (zone_dequant_f16_planned_at). The largest weight and the widest row
// kept apart would make a pair no op runs: refused while every op's own pair is supplied, and holding a weight heavier
// than any op refused. The pairs are kept widest first. A model with more row widths than slots keeps the widest
// `slots - 1` exactly, and the last slot holds the next widest row with the heaviest weight of that width and every
// narrower one: a pair refused whenever any of theirs is, which holds each of them.
struct zone_dequant_f16_pairs {
    static constexpr size_t slots = 4;
    zone_dequant_f16_pair   pair[slots];
};

// Adds a weight the scratch is planned to supply, with its activation row, to `pairs` under the rule above. The pairs
// come out the same whatever order the weights are added in. A weight of 0 adds nothing. Pure.
void zone_dequant_f16_pairs_add(zone_dequant_f16_pairs & pairs, size_t weight_bytes, size_t src1_bytes_per_token);

struct path_scoped_maxima {
    size_t any_tensor         = 0;  // the legacy global max; consumers not yet repointed use this
    size_t onednn_eligible    = 0;  // largest tensor that can be a oneDNN matmul reorder subject, AS STORED
    size_t cpu_quant_eligible = 0;  // largest tensor the CPU quantization slots can hold
    size_t dma_streamed       = 0;  // largest tensor the host->device weight stream can carry

    // Largest DEQUANTIZED oneDNN reorder buffer, i.e. the max over the eligible
    // set of `reorder_size`. This is what the ONEDNN zone actually has to hold.
    //
    // Two properties surprise people, and both are correct:
    //
    // 1. It may EXCEED `any_tensor`. Measured on Mistral 7B Q4_0: the largest
    //    tensor in the model is 102.5 MB, and the largest reorder buffer is
    //    112.0 MB. Dequantization can make a per-layer weight outgrow the
    //    model's biggest stored tensor. Do not assert `<= any_tensor` on it.
    //
    // 2. It is NOT `onednn_eligible` times a constant. The expansion factor is
    //    per type (Q4_0 3.56x, Q8_0 1.88x, MXFP4 3.76x), so across a
    //    mixed-quantization model the largest STORED eligible tensor and the
    //    largest EXPANDED one can be different tensors. Scaling
    //    `onednn_eligible` by the winner's factor therefore under-sizes
    //    whenever a lower-bit-rate tensor with more elements exists. The
    //    maximum has to be taken over the expanded sizes, which is why this is
    //    its own accumulator rather than a multiplier at the call site.
    size_t onednn_reorder = 0;

    // Largest Q8_1 src1 bytes-per-token over every dense MUL_MAT operand. Not a
    // per-layer-family maximum: a singleton such as the LM head is a MUL_MAT src0
    // and counts. See zone_tensor_desc::mmq_src1_bytes_per_token.
    size_t mmq_src1_bytes_per_token = 0;

    // Largest f16 dequant weight and widest f16 activation row over the adapter's marked
    // candidates. Both are plain maxima over marked tensors, like mmq_src1_bytes_per_token.
    size_t dequant_f16_weight_bytes         = 0;
    size_t dequant_f16_src1_bytes_per_token = 0;
    // The maximum of zone_tensor_desc::dequant_f16_src1_head_bytes_per_token.
    size_t dequant_f16_src1_head_bytes_per_token = 0;

    // The marked weights the oneDNN PP scratch is planned to supply, by activation row width: the per-layer weights of
    // a type the scratch is enabled for (zone_dequant_f16_planned_when_unsupplied is false for them). The scratch
    // supplies them up to the micro-batch the pair was planned at, and a wider micro-batch can push a pair past the
    // bound, where its weights draw the dequant buffers after all. So each counts only at a micro-batch where its pair
    // is not supplied (zone_dequant_f16_planned_at), never at the planning micro-batch itself.
    zone_dequant_f16_pairs dequant_f16_pairs;

    // llama.cpp-wr5u: the heaviest marked weight that can run in chunks (zone_tensor_desc::dequant_f16_chunkable) and
    // that the oneDNN PP pair was not sized for, with its activation row. It counts at every micro-batch unless the
    // chunked route takes it on the device (zone_onednn_pp_chunk_plan). Every other such weight counts in the two
    // maxima above, as a weight with no chunked route does.
    zone_dequant_f16_pair dequant_f16_chunked;

    // Widest f16 activation row (bytes per token) the oneDNN PP scratch is asked for: the maximum of the adapter's
    // marks (zone_tensor_desc::onednn_pp_src1_bytes_per_token) over the oneDNN reorder eligible set onednn_reorder is
    // the maximum over, gather-only tensors excluded. Not dequant_f16_src1_bytes_per_token: that one covers the ops
    // the scratch does NOT supply. Times the planning micro-batch it is the planned pair's activations half
    // (zone_onednn_pp_pair_plan).
    size_t onednn_pp_src1_bytes_per_token = 0;

    // Widest bf16 activation row (bytes per token) of a BF16 weight's oneDNN route: a plain maximum of the adapter's
    // marks (zone_tensor_desc::bf16_onednn_src1_bytes_per_token), gather-only tensors excluded. Kept apart from
    // dequant_f16_src1_bytes_per_token because each counts only in a build that compiles its consumer
    // (zone_dense_src1_planned_bytes_per_token).
    size_t bf16_onednn_src1_bytes_per_token = 0;
};

// A (type, ne) group must have at least this many members to be a per-layer
// weight family. Measured cardinality histograms (Task 1) show two cleanly
// separated populations on both reference models:
//
//   GPT-OSS 20B (459 tensors, 11 groups):  2x1  24x5  48x2  72x1  73x1  96x1
//   Mistral 7B  (291 tensors,  7 groups):  1x2  32x1  64x3  65x1
//
// 4 sits inside the 2 -> 24 gap and the 1 -> 32 gap. It must be >= 3 because
// GPT-OSS's embedding and LM head share type and shape and so collapse into a
// single group of cardinality 2; a `>= 2` rule would admit them and reclaim
// nothing. It is deliberately not n_layer/2 (which would be 12 and 16): a
// family present in only a subset of blocks would fall below that and be
// wrongly excluded, under-sizing the zone. Uncertainty resolves toward
// inclusion — over-inclusion costs today's over-provision, under-inclusion
// costs a runtime grow.
constexpr size_t k_zone_per_layer_min_group = 4;

// True when the tensor is one member of a repeated per-layer weight family.
// `group_cardinality` is how many inventory entries share its (type, ne) key.
bool zone_is_per_layer_weight(const zone_tensor_desc & tensor, size_t group_cardinality);

// True when the tensor is a stack of per-expert matrices rather than a single
// matmul operand. ne[2] carries the expert count on a MoE weight (32 on
// GPT-OSS) and is 1 — or unset — on a dense one, so this is structural, like
// everything else here, and needs no name.
bool zone_is_moe_expert_tensor(const zone_tensor_desc & tensor);

// The three path predicates are NO LONGER identical: the oneDNN one excludes
// MoE expert tensors, the other two do not. That divergence is the whole reason
// they were kept as separate functions — do not re-collapse them.
//
// Expert weights are consumed by a separate PP-MoE oneDNN ring with its own
// sizing (plan.pp_moe_onednn_*), never by reserve_onednn_scratch. Measured, on
// GPT-OSS 20B MXFP4 at -p 512: `zone sizing coverage: onednn observations=0`
// and `[ARENA-PP-ONEDNN] reserve_calls=0 get_calls=0`. The path is not merely
// cold on that model, it is unreachable.
//
// Including them cost real VRAM rather than only tidiness. The expert family
// dominates the eligible set, so it set the zone size for a zone the model
// never touches: 640.7 MB of ONEDNN zone on GPT-OSS, taken straight out of the
// arena weight zone, which the MoE down-i8 layout pass then could not spend on
// granted layers at ~261 MB each.
//
// KNOWN, INSTRUMENTED RISK, and the same shape as the LM-head note below. If
// some future primitive does route an expert tensor through
// reserve_onednn_scratch, this under-estimates. That is survivable by
// construction — the zone grows on demand and zone_sizing_record_underestimate
// counts it — whereas over-inclusion is silent and permanent. Uncertainty
// resolves toward exclusion HERE, opposite to the per-layer threshold, because
// here the error is instrumented and there it is not.
bool zone_is_onednn_reorder_eligible(const zone_tensor_desc & tensor, size_t group_cardinality);

// These two keep expert tensors: the CPU quantization slots and the host->device
// weight stream both genuinely carry them.
bool zone_is_cpu_quant_eligible(const zone_tensor_desc & tensor, size_t group_cardinality);
bool zone_is_dma_streamed(const zone_tensor_desc & tensor, size_t group_cardinality);

path_scoped_maxima zone_scoped_maxima(const std::vector<zone_tensor_desc> & inventory);

// ---------------------------------------------------------------------------
// Dense MMQ/MMVQ Q8_1 src1 scratch (llama.cpp-479i)
// ---------------------------------------------------------------------------
//
// A dense quantized MUL_MAT quantizes its F32 activations to Q8_1 before the
// MMQ/MMVQ kernel runs. These mirror ggml_sycl_op_mul_mat's own arithmetic
// (`required_size`) so the planner, the graph-entry check and the dispatch agree on
// one number; the backend static_asserts each constant against its source of truth
// (MATRIX_ROW_PADDING, QK8_1, sizeof(block_q8_1)). Pure: no state, no log.
constexpr int64_t k_zone_mmq_src1_row_padding  = 512;  // MATRIX_ROW_PADDING: K is padded to this
constexpr int64_t k_zone_mmq_src1_block_elems  = 32;   // QK8_1
constexpr size_t  k_zone_mmq_src1_block_bytes  = 36;   // sizeof(block_q8_1): half2 ds + 32 int8
constexpr size_t  k_zone_mmq_src1_overflow_pad = 32;   // Q6K_DS_OVERFLOW_PAD: SOA Q6_K reads 8 half2 past the ds region
constexpr size_t  k_zone_mmq_src1_align        = 256;  // plan figures are 256-aligned like the other scratch pools

// Bytes of one quantized row of `ne10` columns. False on a non-positive K or overflow.
bool zone_mmq_src1_row_bytes(int64_t ne10, size_t * out);

// Exact bytes of the buffer for `nrows` rows of `ne10` columns, exactly the dispatch's
// `required_size` (the overflow pad only when the weight layout is SOA/COALESCED).
bool zone_mmq_src1_required_bytes(int64_t nrows, int64_t ne10, bool with_overflow_pad, size_t * out);

// Bytes per TOKEN for a weight whose K is `ne0`: one quantized row per token, times
// ne2 * ne3 for a dense batched weight (src1 then has n_tokens * ne2 * ne3 rows).
bool zone_mmq_src1_bytes_per_token(int64_t ne0, int64_t ne2, int64_t ne3, size_t * out);

// The plan figure: n_ubatch tokens of `bytes_per_token`, plus the overflow pad,
// aligned up to 256. Zero when bytes_per_token is zero (no dense quantized operand).
bool zone_mmq_src1_scratch_bytes(size_t bytes_per_token, uint32_t n_ubatch, size_t * out);

// ---------------------------------------------------------------------------
// MoE batched MMVQ scratch
// ---------------------------------------------------------------------------
//
// mmvq_moe_batched_dispatch quantizes a MUL_MAT_ID op's activations to Q8_1 into one buffer and, when it cannot read
// the routing ids in place, uploads an ids table into another. An MXFP4 op whose expert rows the dispatch groups on the
// device (the XMX-tiled and grouped-DPAS paths) also takes five int32 tables and a one-entry counter
// (mmvq_moe_xmx_device_grouped_* and mmvq_moe_batched_device_grouped_*, and the host-grouped DPAS path's smaller
// tables). All of these come from the device SCRATCH zone and are released at the op's completion event. The
// host-grouped XMX-tiled path's tables are not counted: they are persistent, cached on the weight
// (moe_grouped_scratch), and allocated outside the zone. These mirror the dispatch's arithmetic: K padded to QK8_1
// only (not to MATRIX_ROW_PADDING, as the dense buffer above is), ne11 * ne12 Q8_1 rows, n_tokens * n_expert_used
// int32 ids, and the grouped tables' worst case. The Q8_1 block is k_zone_mmq_src1_block_elems /
// k_zone_mmq_src1_block_bytes and a group's row chunk is k_zone_mxfp4_moe_group_rows, which the backend static_asserts
// against QK8_1, sizeof(block_q8_1) and GGML_SYCL_MXFP4_MOE_XMX_N.
//
// Each buffer is counted as the zone's allocator places it: its request rounded up to the block grain
// (k_zone_arena_alignment, which unified-cache.cpp asserts is tlsf_allocator::block_grain; every request here asks an
// alignment no larger, so tlsf_allocator::round_request rounds by the grain). A placed block costs nothing more: the
// allocator keeps its metadata in host memory, so no header sits in the zone, and it splits a free block only where a
// whole grain is left over, which in a zone of whole grains leaves every block exactly its rounded request. The bound
// counts bytes, not where they land: a zone whose free bytes are split into pieces smaller than one buffer can still
// miss that buffer. Pure: no state, no log.
constexpr int64_t k_zone_mxfp4_moe_group_rows = 16;  // GGML_SYCL_MXFP4_MOE_XMX_N

// An expert weight the batched dispatch admits, as the dispatch sees its activations. `k` is the weight's ne0, the
// activation row length. `row_per_slot` is true when each token brings one activation row per routed slot (down, which
// reads the slots' gate/up outputs), and false when one row serves every slot (gate, up and fused gate_up, whose
// activations are broadcast). An architecture that weights the activations before the FFN (llama4) repeats them per
// slot, so its gate and up bring n_expert_used rows a token, which a false `row_per_slot` undercounts.
// `grouped_experts` is the stack's expert count (ne2) for an MXFP4 weight, whose grouped dispatch sizes its tables by
// it, and 0 for every other type.
struct zone_moe_mmvq_operand {
    int64_t k               = 0;
    bool    row_per_slot    = false;
    int64_t grouped_experts = 0;
};

// Bytes one op holds at once for `n_tokens` tokens routed to `n_expert_used` experts each: its Q8_1 buffer (n_tokens
// rows, times n_expert_used when row_per_slot, of K padded to QK8_1) plus its ids buffer, counted whether or not the
// dispatch reads the ids in place, plus, for a grouped op, its six tables in their device-grouped size: E expert ids,
// E + 1 offsets, n_tokens * n_expert_used rows, two tables of E * ceil(rows / k_zone_mxfp4_moe_group_rows) chunks and
// the counter, every entry an int32 (the host-grouped tables are no larger). Every buffer is rounded up to the block
// grain on its own, as the allocator places it. False with *out = 0 on a non-positive input (a negative
// `grouped_experts` included), false with *out = SIZE_MAX on overflow, a buffer within one grain of SIZE_MAX included
// (the allocator refuses that size too).
bool zone_moe_mmvq_op_bytes(const zone_moe_mmvq_operand & op, int64_t n_tokens, int64_t n_expert_used, size_t * out);

// The two bounds over a model's admitted expert ops: the most any one op holds, and the sum over every op, which is
// what the zone holds if every op's buffers are live at once.
struct zone_moe_mmvq_scratch {
    size_t per_op = 0;
    size_t graph  = 0;
};

// Both bounds over `ops`, one op per admitted expert tensor. Zero for no ops. False with both bounds 0 on a
// non-positive input. Saturating: an op whose figure overflows sets both bounds to SIZE_MAX, a sum that overflows sets
// the graph bound to SIZE_MAX, and either answers false.
bool zone_moe_mmvq_scratch_bytes(const std::vector<zone_moe_mmvq_operand> & ops,
                                 int64_t                                    n_tokens,
                                 int64_t                                    n_expert_used,
                                 zone_moe_mmvq_scratch *                    out);

// The SCRATCH zone's size. `required` is what the zone must hold (zone_scratch_required_bytes): the arena's default
// (`default_bytes`) or the non-FA attention scratch estimate (`nonfa_bytes`), whichever is larger, which has no other
// place to go. `wanted` is what the zone is sized to: `required`, or the MoE batched MMVQ bound (`moe_mmvq_bytes`)
// under two limits, whichever is larger. The bound is zone_moe_mmvq_scratch::graph at the context's micro-batch, every
// expert op's buffers at once: an op's buffers are released by a thread that waits on the op's completion event, and
// nothing on the prompt path makes a later op's allocation wait for that release, so no depth smaller than the op
// count holds by construction. A request of those ops the zone cannot place is a miss. When the card has room outside
// the arena it is served from raw device memory. When it has none, the allocation fails and the dispatch refuses by
// name (q8-scratch-alloc, ids-scratch-alloc, device-group-alloc). What the op does then depends on its expert type
// (k_zone_scratch_miss_path_text is the WARNs' short form):
//   - Q1_0 and NVFP4 have one executor on the card, this dispatch in AOS (moe-mmvq-tables.hpp admits them in no
//     other layout, and ggml-sycl.cpp gives the direct recipe only to the private route-testing build). The planner
//     route ends the op with a named refusal (ggml_sycl_moe_q1_nvfp4_refusal_text, thrown as ggml_sycl_fallback_error)
//     and the graph compute returns GGML_STATUS_FAILED; test-moe-q1-nvfp4-dispatch-refusal holds it to that.
//   - Every other type the dispatch admits (moe-mmvq-tables.hpp) takes another route: the planner route's per-entry
//     dispatch, or the route the batched one was tried ahead of (decode-direct, hybrid decode, MXFP4 grouped down,
//     planned PP).
// The zone is planned for the whole bound where it can be, under two limits, for every type alike:
//   - `budget_cap_bytes`, the quarter of the available budget the non-FA raise is clamped to, keeps the bound from
//     starving the WEIGHT zone;
//   - `room_bytes` (zone_arena_scratch_room) is the most the arena's reserve accepts on top of `required` with the
//     other zones as planned, so a bound the reserve cannot hold leaves the reserve as it would be without it.
// So the bound never makes a load fail where the zone without it would not, a type with no fallback included. The
// bound is a worst case, every expert op's buffers live at once, and far from what a run holds: on the
// Qwen3.6-35B-A3B NVFP4 vehicle at 2048 rows the zone's use line measured a high-water of 9.06 MB (one op's two
// buffers live) in a 727.5 MB zone. A load refused for a bound the arena cannot hold would refuse a model that runs.
// A clamped zone still holds the quarter or the room, and only a true miss beyond it on a card with no room outside
// the arena costs anything: the dispatch refuses the buffer late and by name, a refusal that never aborts and that
// for a type with no fallback is a failed compute. The route an op of another type falls to then makes its own
// allocations.
// `moe_headroom_bytes` is planned on top of a non-zero bound, for the consumers no plan sizes: they allocate from the
// zone while the expert ops hold their buffers. It is room and not the bound, so a limit that holds the bound but not
// the headroom drops headroom without a clamp.
// SIZE_MAX for either limit is no limit, for a caller with no budget or no reserve to answer to. `clamp` names the
// limit that held the zone below the bound. A zone that live allocations keep below the bound misses the same way, so
// it is kept rather than refused. Pure.
enum class zone_scratch_clamp {
    NONE,    // the zone holds the bound, or the bound is not above `required`
    BUDGET,  // the budget quarter held the zone below the bound
    ROOM,    // the reserve's room held the zone below the bound, alone or tied with the quarter
};

struct zone_scratch_plan {
    size_t             floor    = 0;  // what every zone holds: a zone kept under live allocations must hold it
    size_t             required = 0;  // what a rebuilt zone must hold
    size_t             wanted   = 0;
    zone_scratch_clamp clamp    = zone_scratch_clamp::NONE;
};

// What the SCRATCH zone holds for the consumers no plan sizes: the arena's default, and the room a plan keeps beside
// the MoE batched MMVQ bound. Measured on 4cb7a52fce (2026-12-25, llama.cpp-ni7y): the zone's high-water was 0.01 MB or
// less, with no zone miss, on Muse Glimmer 30B Q8_0 with and without its DFlash drafter (B70), Mistral 7B Q4_0 and the
// GPT-OSS 20B count gate (B50). The 512 MB reserved before was memory the weights could not use.
constexpr size_t k_zone_scratch_unplanned_bytes = 128ull * 1024ull * 1024ull;

// The SCRATCH zone the non-FA guard's outside-arena reserve was fitted with (llama.cpp-pvjr), and the default of a load
// without flash attention (zone_scratch_default_bytes).
constexpr size_t k_zone_nonfa_fit_scratch_bytes = 512ull * 1024ull * 1024ull;

// `reserve_bytes`, plus what a SCRATCH zone of `scratch_capacity_bytes` holds less than the zone the reserve was
// fitted with: that much more staging comes from outside the arena. A larger zone lowers nothing. Saturating. Pure.
size_t zone_nonfa_outside_reserve_bytes(size_t reserve_bytes, size_t scratch_capacity_bytes);

// The SCRATCH zone's default. `arena_bytes` is what ggml_sycl_compute_arena_bytes() returns: what the model load
// reserves and every zone holds; `named` says GGML_SYCL_COMPUTE_ARENA_MB set it, which wins. A load whose caller said
// flash attention is off (llama_model_params::flash_attn_type_hint) plans the zone the non-FA guard's outside-arena
// reserve was fitted with, so that its guard admits the contexts it admitted before the default shrank
// (llama.cpp-ni7y). Pure.
size_t zone_scratch_default_bytes(size_t arena_bytes, bool named, bool flash_attn_off);

// What the SCRATCH zone must hold: the larger of the arena's default and the non-FA attention estimate. Pure.
size_t zone_scratch_required_bytes(size_t default_bytes, size_t nonfa_bytes);

zone_scratch_plan zone_scratch_zone_plan(size_t default_bytes,
                                         size_t nonfa_bytes,
                                         size_t moe_mmvq_bytes,
                                         size_t budget_cap_bytes,
                                         size_t room_bytes,
                                         size_t moe_headroom_bytes = 0,
                                         size_t floor_bytes        = SIZE_MAX);

// The SCRATCH bytes a rebuild that something live blocks asks of a zone of `capacity_bytes`: `plan.wanted` when the
// zone holds it (nothing to keep) or when it holds less than `plan.floor` (it is short of the default), and the
// capacity itself between the two. There the non-FA estimate or the MoE batched MMVQ bound is what is short, and both
// consumers take device memory outside the arena for what the zone does not hold, so the zone is kept rather than
// refused: the non-FA estimate of an earlier context stays recorded, and a later load must not be refused for it.
// Pure.
size_t zone_scratch_kept_bytes(const zone_scratch_plan & plan, size_t capacity_bytes);

// Whether a SCRATCH zone WARN that latches on a figure logs: once per figure. A call whose figure is larger than the
// one the device's last WARN of its kind named (`latched_bytes`, 0 for none) warns again; the same figure, or a
// smaller one, does not. The kept zone's WARN latches on the zone it wants, the clamp's on the bound it held back.
// Pure.
bool zone_scratch_warn_due(size_t latched_bytes, size_t bytes);

// What the SCRATCH zone's WARNs say becomes of an expert op whose scratch the zone cannot place; zone_scratch_zone_plan
// gives the type split with its lines in the backend. One text, so the kept zone's WARN and the clamp's agree.
constexpr const char * k_zone_scratch_miss_path_text =
    "Expert ops whose scratch the zone cannot place take the miss path: device memory outside the arena while the card "
    "has room for it, else the dispatch refuses the buffer by name (q8-scratch-alloc) and the op takes its fallback "
    "where its type has one, while a Q1_0 or NVFP4 op, which has no other executor on the card, ends with that named "
    "refusal and a failed compute";

// The WARN a plan whose limit held the SCRATCH zone below the MoE batched MMVQ bound logs, without a newline: the zone
// the plan asks for (plan.wanted: "plans", since an arena kept as it was built may hold more), the bound
// (`bound_bytes`), the limit that held it (plan.clamp) with the budget quarter (`budget_cap_bytes`) and the largest
// zone the reserve accepts (plan.required + `room_bytes`), what the zone must hold, the miss path, and the remedy: the
// bound follows the micro-batch, so a smaller -ub lowers it. `reserve_accepts` is zone_arena_scratch_accepts at
// plan.required. When it is false the reserve refuses even the zone the plan must hold and the room is 0, which names
// no zone the reserve accepts, so the line says the reserve refuses that zone instead. Empty when plan.clamp is NONE.
// Pure.
std::string zone_scratch_clamp_text(int                       device,
                                    const zone_scratch_plan & plan,
                                    size_t                    bound_bytes,
                                    size_t                    budget_cap_bytes,
                                    size_t                    room_bytes,
                                    bool                      reserve_accepts);

// ---------------------------------------------------------------------------
// dense f16 dequant scratch (llama.cpp-479i)
// ---------------------------------------------------------------------------
//
// ggml_sycl_op_mul_mat_sycl's f16 arm converts the WHOLE src0 weight and the src1 activations to f16
// before the oneDNN GEMM, each into its own planned buffer. These mirror the dispatch's own arithmetic; the
// backend static_asserts the element size against sizeof(sycl::half). Pure: no state, no log.
constexpr size_t k_zone_dequant_f16_elem_bytes = 2;    // sizeof(sycl::half)
constexpr size_t k_zone_dequant_f16_align      = 256;  // buffer and plan figures are 256-aligned

// f16 bytes of a dequantized 2-D weight slice of ne0 x ne1. False on a non-positive extent or overflow.
bool zone_dequant_f16_weight_bytes(int64_t ne0, int64_t ne1, size_t * out);

// Hypothetical Q8_0 head demand (o56h). Only a caller that has proved tiled coverage for every use of this
// weight may set tile_certified. Otherwise count the full copy. These are raw src0 bytes, before alignment
// and before taking the maximum with other weights. Even a tile needs a representable full source plane.
constexpr int64_t k_zone_q8_head_tile_rows = 16384;
bool              zone_q8_head_weight_bytes(int64_t k, int64_t rows, bool tile_certified, size_t * out);

// Validate a nonempty window of the full Q8_0 matrix and return its compact f16 destination bytes.
// No layout or route is implied. The caller must separately validate the source storage and layout.
bool zone_q8_head_window_bytes(int64_t  k,
                               int64_t  rows,
                               int64_t  first,
                               int64_t  count,
                               size_t   capacity_bytes,
                               size_t * out);

// f16 activation bytes per token for a weight whose K is `ne0`, times ne2 * ne3 for a batched operand.
bool zone_dequant_f16_src1_bytes_per_token(int64_t ne0, int64_t ne2, int64_t ne3, size_t * out);

// Bytes of one buffer holding `elems` f16 elements (the src0 copy or the src1 copy of one op), rounded up
// to the region alignment. `elems` is 0 for an operand that needs no copy. False on a negative count or overflow.
bool zone_dequant_f16_region_bytes(int64_t elems, size_t * out);

// The plan figure, one number PER BUFFER (they are separate buffers): the largest weight copy, and n_ubatch
// activation rows at the widest K, each aligned to 256. Zero when there is no candidate. Separate numbers
// because the graph walk ensures each buffer at max(plan, demand), so a later graph never regrows (and
// retires) a buffer that a recorded graph baked. `src1_head_bytes_per_token` is the wider row an op takes at or below
// f16_dot4_untiled_rows rows: the activation buffer also holds that row times min(n_ubatch, f16_dot4_untiled_rows).
bool zone_dequant_f16_plan_bytes(size_t   max_weight_bytes,
                                 size_t   src1_bytes_per_token,
                                 uint32_t n_ubatch,
                                 size_t * src0_bytes,
                                 size_t * src1_bytes,
                                 size_t   src1_head_bytes_per_token = 0);

// The activation row (bytes per token) the dense dequant src1 buffer is planned for. The buffer holds 16-bit
// activations of either type: the f16 copy of the dequant arm (f16_bytes_per_token, the widest marked f16 row) and the
// bf16 copy of a BF16 weight's oneDNN route (bf16_bytes_per_token). One op draws it at a time, so the buffer holds the
// wider row; each counts only where its consumer is compiled into the build (`*_drawable`), so a reservation nothing
// draws is never planned.
size_t zone_dense_src1_planned_bytes_per_token(bool   f16_drawable,
                                               size_t f16_bytes_per_token,
                                               bool   bf16_drawable,
                                               size_t bf16_bytes_per_token);

// Whether a dense weight's f16 copies are planned into the dequant buffers at every micro-batch, because nothing but
// the dequant buffers will supply them: the oneDNN PP scratch is planned for the zone's own per-layer weights only.
// True for a weight the ONEDNN zone was not sized for (the LM head, a tied embedding: zone_is_onednn_reorder_eligible
// is false) and for a type the scratch is off for (GGML_SYCL_ONEDNN_PP_UNIFIED_SCRATCH=0). A head that the zone's
// slack happens to supply is still planned: whether the head runs on many rows or on the last row only depends on the
// context's n_outputs, which the load is not given when it plans, and an unused plan is bounded by that one weight's
// f16 copy.
//
// False for a per-layer weight of an enabled type, the zone's own plan. That is not "never planned": the scratch
// supplies such an op only while its pair, merged per half with the planned pair, fits the pair bound
// (zone_onednn_pp_scratch_planned). The planned pair's activations half is sized at the micro-batch the load planned
// (zone_onednn_pp_pair_plan), and the zone cannot grow once weights are live, so a context that runs a wider
// micro-batch asks for a wider activations half and can leave the bound. Such an op is refused at acquire and by the
// graph-entry walk alike and draws the dequant buffers. Its f16 figures are therefore one of the classifier's pairs
// (path_scoped_maxima::dequant_f16_pairs), and the plan counts each pair at exactly the micro-batches the runtime's own
// verdict refuses it (zone_dequant_f16_planned_at). Planning them at every micro-batch would reserve a copy the scratch
// supplies at the planning micro-batch; planning them at none would leave an op that neither the scratch nor the plan
// holds. Pure.
bool zone_dequant_f16_planned_when_unsupplied(bool pp_scratch_type_enabled, bool pair_eligible);

// The facts that decide whether the oneDNN WoQ int8 arm of ggml_sycl_op_mul_mat_sycl serves a dense Q8_0 weight. A
// served weight's stored int8 plane is bound as it is, so no f16 copy of it is made and none is planned or counted;
// its activations are still converted to f16. The load planner, the graph-entry walk and the dispatch arm ask this one
// question (ggml_sycl_q8_0_woq_decline fills in the build and env facts), each with the layout it has: the planner the
// one it plans, the walk and the dispatch the one that is loaded.
struct zone_q8_0_woq_facts {
    bool    build_has_arm     = false;  // the build compiles the arm (oneDNN and GGML_SYCL_F16)
    bool    soa_route_enabled = false;  // GGML_SYCL_Q8_ONEDNN_SOA
    bool    woq_enabled       = false;  // GGML_SYCL_ONEDNN_WOQ_Q8
    bool    layout_soa        = false;  // the weight's plane is the SOA one
    bool    is_expert         = false;  // an expert stack, which MUL_MAT_ID executes
    int64_t k                 = 0;      // ne[0]
    int64_t ne2               = 1;      // 0 or 1: 2-D
    int64_t ne3               = 1;
};

// Null when the arm serves the weight, else the name of the fact that stops it.
const char * zone_q8_0_woq_decline(const zone_q8_0_woq_facts & facts);

// The facts of one product that decide whether it asks for the arm above in place of the MMVQ kernels.
struct zone_q8_0_woq_rows_facts {
    int64_t rows              = 0;  // ne[1] of the activations
    bool    q8_0_weight       = false;
    bool    contiguous_weight = false;
    bool    whole_weight      = false;  // not in a row-split or tensor-parallel buffer: the arm takes every row
    bool    f32_activations   = false;
    bool    default_precision = false;  // an accumulator precision keeps the op out of the arm's f16 branch
    bool    dense_mul_mat     = false;  // a MUL_MAT of this weight: a MoE op's expert rows are not
    bool    recordable_graph  = false;  // the graph holding the product may go into a command graph
};

template <typename arm_serves_t>
bool zone_q8_0_woq_takes_rows(const zone_q8_0_woq_rows_facts & facts, arm_serves_t arm_serves) {
    return facts.rows > 1 && facts.q8_0_weight && facts.contiguous_weight && facts.whole_weight &&
           facts.f32_activations && facts.default_precision && facts.dense_mul_mat && !facts.recordable_graph &&
           arm_serves();
}

// llama.cpp-612r, llama.cpp-ceoz, llama.cpp-yajb: the most rows of a product that run on MMVQ ahead of the other arms
// when the weight is in the layout of its type's multi-row kernel: Q4_0 stored SOA, Q4_K stored AOS. From 16 rows the
// oneDNN PP arm takes a product and unpacks the whole weight to f16 (its minimum batch,
// GGML_SYCL_ONEDNN_PP_MIN_BATCH), so both bounds are one short of that. The rows kernel takes up to 8 rows in one
// launch, reading the weight once (llama.cpp-typc), so 9 to 15 rows are two launches.
//
// Q4_0: the unified arm's ESIMD kernel walks all of K in one thread for each output tile. A call cost at least 5 ms at
// 2 to 4 rows (B70, a 30B drafter's weights), and a drafter call of 12 rows took 289 ms with a bound of 8 against 20
// to 24 ms with 15 (B70, Glimmer's drafter). That kernel reads the activations in f16, where the MMVQ kernels round
// them to 8 bits as the CPU backend does, so 9 to 15 rows changed their bits with this bound.
constexpr int64_t k_zone_q4_0_mmvq_max_rows = 15;
// Q4_K: on the MMQ_AOS kernel 9 to 15 rows took before, a pass of Glimmer's weights at 12 rows was 819 ms against
// 238 ms at 8 (B70, one launch a row).
// MMQ_AOS also gives other bits than the one-row kernel: it multiplies each sub-block's minimum by the sum the Q8_1
// block stores, the sum of the activations before they were rounded to 8 bits (in fp16), where the MMVQ kernels add up
// the 8-bit values. So 9 to 15 rows changed their bits with this bound, and so did 8 rows where the RMSNorm fusion had
// given them to MMQ.
constexpr int64_t k_zone_q4_k_mmvq_max_rows = 15;

// The facts of one product that decide whether it runs on MMVQ ahead of the other arms.
struct zone_mmvq_rows_facts {
    int64_t rows          = 0;  // ne[1] of the activations
    int64_t max_rows      = 0;  // the bound of the weight's type
    bool    rows_type     = false;  // Q4_0 or Q4_K, the types with a multi-row kernel
    bool    rows_layout   = false;  // in, or to be stored in, the layout of that kernel: SOA for Q4_0, AOS for Q4_K
    bool    plain_2d      = false;  // one matrix and one batch of rows
    bool    whole_weight  = false;  // not in a row-split or tensor-parallel buffer
    bool    f32_operands  = false;  // activations and result
    bool    dense_mul_mat = false;  // a MUL_MAT of this weight: a MoE op's expert rows are not
};

inline bool zone_mmvq_takes_rows(const zone_mmvq_rows_facts & facts) {
    return facts.rows > 1 && facts.rows <= facts.max_rows && facts.rows_type && facts.rows_layout && facts.plain_2d &&
           facts.whole_weight && facts.f32_operands && facts.dense_mul_mat;
}

// The facts about a dense Q4_0 matrix that decide, before there is a tensor, whether it is certain to be stored SOA
// (ggml_sycl_q4_0_certain_soa fills them in).
struct zone_q4_0_certain_soa_facts {
    const char * name             = nullptr;
    int64_t      row_elements     = 0;      // ne[0]
    int64_t      tile_elements    = 0;      // a row of a whole number of these tiles, so a COALESCED answer is kept
    bool         reorder_allowed  = false;
    bool         override_other   = false;  // a layout override asks for a layout other than SOA
    bool         output_head      = false;  // the name rule calls it the output weight
    bool         policy_soa       = false;  // the layout policy's answer for the name rule's usage
    bool         policy_coalesced = false;
};

// A row that does not tile is stored SOA whether the load asks for SOA or COALESCED. A row that tiles is certain only
// where the load asks by the name rule, as the planner does. The loader registers no usage for the LM head
// (LLM_TENSOR_OUTPUT) or a draft model's fc (LLM_TENSOR_FC; llama-model-loader.cpp, usage_from_tensor), so the rule
// decides there. Any other name may be registered FFN or attention, which is stored COALESCED, though the rule does not
// know it (ffn_*_shexp is one).
inline bool zone_q4_0_certain_soa(const zone_q4_0_certain_soa_facts & facts) {
    if (!facts.reorder_allowed || facts.override_other || (!facts.policy_soa && !facts.policy_coalesced)) {
        return false;
    }
    const bool tiles        = facts.tile_elements > 0 && facts.row_elements % facts.tile_elements == 0;
    const bool unregistered = facts.output_head || (facts.name != nullptr && std::strcmp(facts.name, "fc.weight") == 0);
    return !tiles || (unregistered && facts.policy_soa);
}

// The four figures the oneDNN PP scratch's verdict on one device is computed from (zone_onednn_pp_scratch_supplies):
// whether the device has an arena, the pair bound, and the planned pair's two halves, as
// unified_cache_get_onednn_pp_pair_bound reads them from the zone the arena was built with. The planner reads them
// once and passes them in as plain numbers, so it asks the same question the op arm and the graph-entry walk ask, with
// the same numbers. With no arena, nothing was planned and the scratch comes from the unified-cache allocation path.
struct zone_onednn_pp_admission {
    bool   arena_active              = false;
    size_t pair_bound_bytes          = 0;
    size_t planned_weights_bytes     = 0;
    size_t planned_activations_bytes = 0;
};

// The dense f16 dequant plan's inputs, split by when they count. The first two count at every micro-batch (the dense
// Q8_0 marks, a weight the zone was not sized for, a type the scratch is off for, the BF16 route's row). The pairs are
// the weights the scratch is planned to supply (path_scoped_maxima::dequant_f16_pairs), each counted only at a
// micro-batch where the scratch does not supply it.
struct zone_dequant_f16_inputs {
    size_t                 weight_bytes         = 0;
    size_t                 src1_bytes_per_token = 0;
    zone_dequant_f16_pairs pairs;
    // The wider row of an op that tiles its activations above f16_dot4_untiled_rows rows: it applies to that many rows
    // at most (zone_dequant_f16_plan_bytes), and counts at every micro-batch.
    size_t                 src1_head_bytes_per_token = 0;
    zone_dequant_f16_pair  chunked;  // path_scoped_maxima::dequant_f16_chunked
};

// llama.cpp-wr5u: a dense weight whose f16 copy does not fit the oneDNN PP pair planned for the device runs in chunks
// of its output rows, each chunk through that pair. Dispatch, the legacy f16 arm, the graph-entry walk and the f16
// plan all ask zone_onednn_pp_chunk_plan, so none of them reserves a copy another does not draw.
struct zone_onednn_pp_chunks {
    int64_t rows_per_chunk = 0;  // output rows (ne[1] of the weight) of one chunk; 0: not run in chunks
    int64_t act_rows       = 0;  // activation rows of one GEMM
};

// A chunk's height is a multiple of this where the planned weights half holds that many rows, so the chunk's offset
// into the destination is 64-byte aligned.
constexpr int64_t k_zone_onednn_pp_chunk_row_align = 16;

// How the f16 product of an `n_rows` x `k` weight runs through the pair planned for the device. Not in chunks
// (rows_per_chunk 0) with no arena, or when the whole weight and one activation row pass the scratch's verdict
// (zone_onednn_pp_scratch_planned): that product keeps the route it had. Otherwise the chunks are even, as few as the
// planned weights half allows, and the activations half caps the rows of one GEMM, so neither half of the held pair
// ever grows. Also 0 when a planned half cannot hold one row, or the chunk's pair is itself refused. Pure.
zone_onednn_pp_chunks zone_onednn_pp_chunk_plan(const zone_onednn_pp_admission & admission, int64_t n_rows, int64_t k);

// Whether the oneDNN PP scratch refuses, at `n_ubatch`, one pair the plan keeps (zone_dequant_f16_pairs): its weight
// and `n_ubatch` rows of its activation row, asked of the runtime's own verdict (zone_onednn_pp_scratch_supplies, as a
// candidate of an enabled type). For a row width the pairs keep exactly, that is the verdict on the heaviest op of the
// width, refused whenever any op of the width is. False when there is no such weight. A row count that overflows is
// refused. Pure.
bool zone_dequant_f16_pair_unsupplied(const zone_onednn_pp_admission & admission,
                                      size_t                           pair_weight_bytes,
                                      size_t                           pair_src1_bytes_per_token,
                                      uint32_t                         n_ubatch);

// The dense f16 dequant plan's weight copy and activation row at `n_ubatch`: the inputs that count at every
// micro-batch, each raised to the weight and the row of every pair the scratch refuses at `n_ubatch`
// (zone_dequant_f16_pair_unsupplied), and to no other pair's, and to the chunkable weight's unless the chunked route
// takes it (zone_onednn_pp_chunk_plan). The result feeds zone_dequant_f16_plan_bytes at the same `n_ubatch`. A null out
// is ignored. Pure.
void zone_dequant_f16_planned_at(const zone_dequant_f16_inputs &  inputs,
                                 const zone_onednn_pp_admission & admission,
                                 uint32_t                         n_ubatch,
                                 size_t *                         weight_bytes,
                                 size_t *                         src1_bytes_per_token);

// The dense f16 dequant plan at `n_ubatch` of the `count` models whose inputs are `inputs`, on one device: each model's
// own plan there (zone_dequant_f16_planned_at), the weight copies and the rows each merged to their largest, as the
// published plan merges the models' figures. The models' pairs are not added together: on a device with more row widths
// than one model's slots, that would fold one model's weight onto another model's wider row, a pair no op runs. Nothing
// for no models. A null out is ignored. Pure.
void zone_dequant_f16_planned_at_merged(const zone_dequant_f16_inputs *  inputs,
                                        size_t                           count,
                                        const zone_onednn_pp_admission & admission,
                                        uint32_t                         n_ubatch,
                                        size_t *                         weight_bytes,
                                        size_t *                         src1_bytes_per_token);

// The admissions the zone sizings open on one device will store (zone_onednn_pp_admission_next), each from the
// sizing's move until its settle. Two moves of one device can be open at once: the oneDNN pair's reserve sizes the
// zones from a compute thread without the inventory lock that a load's sizing and both restores of the zone plan hold.
// The other two slots are spare: an opener no lock shown here excludes (a cache constructor's sizing holds the cache
// map's lock instead) is planned for its own admission rather than for the overflow's. Each settle closes its own move
// alone, so a sizing that ends first leaves the other's admission in force until that one ends too. A move opened
// while every slot is taken is counted in `overflow` instead; while one is, an owner is planned for an admission that
// refuses every pair as well, the most any admission can refuse.
struct zone_onednn_pp_admission_moves {
    static constexpr size_t  slots = 4;
    zone_onednn_pp_admission next[slots];
    bool                     open[slots] = {};
    size_t                   overflow    = 0;
};

// Opens a move to `next`: the token its settle passes to zone_onednn_pp_admission_moves_close, `slots` when every slot
// was open and the move is counted in `overflow`. Pure.
size_t zone_onednn_pp_admission_moves_open(zone_onednn_pp_admission_moves & moves,
                                           const zone_onednn_pp_admission & next);

// Closes the move `token` opened, and no other, provided each token is closed exactly once: a slot freed by the first
// close can be opened again by another move, and an `overflow` token (`slots`) only counts down, so a second close of
// either would close another move's. Every move is closed by the one settle paired with it. A token no move holds (a
// free slot, or `slots` with no move in `overflow`) is ignored. Pure.
void zone_onednn_pp_admission_moves_close(zone_onednn_pp_admission_moves & moves, size_t token);

// An admission as a settle read it from the cache whose ONEDNN zone it describes, with the generation of the zone state
// it was read from (unified_cache::onednn_pp_admission_stamped). The cache takes the next generation at every write of
// the zone's plan and after the zone sizing tears down or reserves the arena, and from one process-wide count, so a
// read with a larger generation saw a later state of the zone.
struct zone_onednn_pp_admission_stamped {
    zone_onednn_pp_admission admission;
    uint64_t                 generation = 0;
};

// A settle's write of the admission it read (`read`) over the one a device's dense plans are derived from (`held`,
// read at `held_generation`). A settle reads before it takes the table's mutex, so two sizings of one device can settle
// in the other order from the one they read in: the oneDNN pair's reserve reads the zone, a load stores a new plan,
// reads it and settles, and the reserve's settle comes last. So `read` replaces `held` unless it is older (a smaller
// generation), and the table never goes back to an admission the zone has left. Two reads of one generation saw one
// plan; their zones can differ only while a teardown or reserve is under way, and the sizing that does it settles
// after it with a later generation, so the later of the two is taken. Returns whether `held` took `read`. Pure.
bool zone_onednn_pp_admission_settle(zone_onednn_pp_admission &               held,
                                     uint64_t &                               held_generation,
                                     const zone_onednn_pp_admission_stamped & read);

// One owner's f16 dequant figures at `n_ubatch` (zone_dequant_f16_planned_at), each the largest over the admissions
// below. A null out is ignored. Pure. Why the moves count: a move stores a new zone plan under every model live on the
// device, a later load's keep can replace the planned pair with its own, and an op the old pair supplied can leave the
// bound under the new one. By case:
// - No move open: `held`, the device's admission, alone.
// - Moves open, an owner with a live backend context: `held` and every open move's admission (`moves`). Its graphs
//   run under `held` until a plan is stored and under one of the moves' after it, so its plan never falls below what
//   any of them refuses, and the RUNTIME zone a sizing checks counts what its new admission refuses before it is
//   stored.
// - Moves open, an owner with no live context (the loading model among them): the open moves' admissions alone. It
//   runs no graph before its context's transaction re-plans it, so the admission the device has now does not inflate
//   its plan. A sizing that can only rebuild the zone moves to the rebuilt zone's admission
//   (zone_onednn_pp_admission_next).
// - A move counted in `overflow`: also an admission that refuses every pair, the most any admission can refuse.
void zone_dequant_f16_planned_for_owner(const zone_dequant_f16_inputs &        inputs,
                                        const zone_onednn_pp_admission &       held,
                                        const zone_onednn_pp_admission_moves & moves,
                                        bool                                   context_live,
                                        uint32_t                               n_ubatch,
                                        size_t *                               weight_bytes,
                                        size_t *                               src1_bytes_per_token);

// ---------------------------------------------------------------------------
// oneDNN PP scratch admission (llama.cpp-8ony)
// ---------------------------------------------------------------------------
//
// Whether an op's f16 weight + activation copies are PLANNED to live in the ONEDNN zone (the oneDNN PP reorder
// scratch), as opposed to the planned RUNTIME-zone dense f16 dequant buffers above. One fact with one source:
// the zone the arena was actually built with. The LM head is deliberately outside the ONEDNN zone's sizing
// (zone_is_onednn_reorder_eligible) and inside the dequant plan, so asking "is this op a oneDNN PP candidate?"
// alone sends it to a scratch the plan never provisioned, and the arena then refuses to grow once weights are
// resident. Both the op arm and the graph-entry walk must ask THIS question, with the same numbers.
//
// `arena_active` is false when there is no ONEDNN zone at all (no arena): nothing was planned, nothing can
// disagree, and the scratch comes from the unified-cache allocation path as it always did. With an arena the
// pair must fit the bound the zone was planned to hold (sum <= `pair_bound_bytes`, overflow-checked: a wrapped sum
// compares as small). `pair_bound_bytes` is zone_onednn_pp_pair_bound over the zone's capacity, NOT the capacity
// itself: a caller passing the raw capacity would admit a pair that takes the bytes reserved for the Graph SDPA
// scratch.
//
// The request alone fitting the bound is not enough. The reserve holds one pair and sizes it to max(planned, held,
// requested) per half (zone_onednn_scratch_reserve_target), so an op whose per-half maximum with the planned pair
// leaves the bound could only be reserved by replacing the held pair with the request as asked. The superseded
// pair's release is event-deferred, so inside one graph every replacement leaves two blocks in the ONEDNN zone (a
// planned (60, 40) MB pair at a 100 MB bound and a (0.1, 80) MB request from a micro-batch wider than the load
// planned). So whenever the planned pair (`planned_weights_bytes`, `planned_activations_bytes`, the halves of the
// zone_onednn_plan the bound was computed from) fits the bound, max(planned, request) per half must fit it too. The
// rule reads the planned pair, not the held one, so the op arm and the graph-entry walk, which asks before anything
// is held, give the same answer; a refused op draws the f16 dequant buffers on the routes that draw them, and the
// walk sizes them for it at max(plan, demand). When the planned pair itself does not fit the bound, nothing can
// merge with it and the request alone is the rule. The arena floors the zone at the bare plan, so that is only a
// stored plan whose halves exceed the sum they were stored with, or one a failed load put back over a zone its rebuild
// made smaller, not a state the sizing builds from a consistent plan. Then a larger bound can admit less
// (zone_onednn_pp_admission_next names who relies on it not). Pass 0, 0 for no planned pair. Pure.
bool zone_onednn_pp_scratch_planned(bool   arena_active,
                                    size_t pair_bound_bytes,
                                    size_t planned_weights_bytes,
                                    size_t planned_activations_bytes,
                                    size_t weights_bytes,
                                    size_t activations_bytes);

// The pair reserve_onednn_scratch should size a reservation to, given what the cache already holds and what the
// op now asks for. Never smaller than what is held, per component: the weights and activations halves are separate
// blocks and different ops are largest in different halves (a 512-row layer op needs a wider activations half than
// the 256-row LM-head op, which needs the wider weights half), so replacing the held pair by the latest request
// shrinks one half every time and forces the regrowth that the plan never provisioned (llama.cpp-8ony).
//
// With an arena the merged pair is still bounded by `pair_bound_bytes` (zone_onednn_pp_pair_bound, not the raw
// capacity): two ops that each fit the bound can merge, per component, into a pair above it.
//
// The zone's PLANNED pair is a floor (llama.cpp-8ony): the first reservation is sized to max(held, requested, planned)
// per component, so the pair the plan provisioned is reserved once and does not regrow for the ops that plan sized
// (a regrow needs the superseded reservation and the new one in the zone at once, which a zone sized for one pair plus
// the Graph floor cannot hold). The admission (zone_onednn_pp_scratch_planned) lets an op through only when its
// per-half maximum with the planned pair fits the bound, so with a planned pair the zone holds, an admitted op's
// target is that maximum with the held pair too, and the held pair is never replaced, with one exception: in a zone
// with slack above the plan, two admitted ops that exceed the plan in DIFFERENT halves (a head-shaped (75, 10) and a
// wider micro-batch's (10, 55) against a planned (60, 40) at a bound of 120) each merge with the plan but not with
// each other.
//
// Two targets remain below the first. With a stored plan whose halves do not fit `pair_bound_bytes` (not a state the
// arena builds from a consistent plan, since it floors the zone at the bare plan), or with no planned pair stored,
// the target is the held-and-requested merge. When that does not fit either (in those cases, in the slack exception
// above, or against a pair held from an earlier plan of a zone that was kept) the request is used as asked, so a held
// pair that cannot merge does not wedge every later request.
// It replaces the held pair, whose release is event-deferred, so for a moment the superseded block and the new one
// can both occupy the zone, and if the zone allocation then fails the request is served through the unified-cache
// direct path (the transient old-plus-new case in reserve_onednn_scratch). The request fits the bound alone, which
// acquire has already admitted it against. Used only with an arena, where the planned pair exists; without one the
// planned halves are ignored. Pass 0, 0 for no planned pair. Pure; a null out is ignored.
void zone_onednn_scratch_reserve_target(bool     arena_active,
                                        size_t   pair_bound_bytes,
                                        size_t   held_weights_bytes,
                                        size_t   held_activations_bytes,
                                        size_t   planned_weights_bytes,
                                        size_t   planned_activations_bytes,
                                        size_t   requested_weights_bytes,
                                        size_t   requested_activations_bytes,
                                        size_t * weights_bytes,
                                        size_t * activations_bytes);

// The most an op's f16 pair may be for the ONEDNN zone to count it as planned there (the `pair_bound_bytes` that
// zone_onednn_pp_scratch_planned and zone_onednn_scratch_reserve_target take). The zone is sized as the
// primitive-API pair's own plan plus a floor for the oneDNN Graph SDPA scratch that shares it, and the zone is never
// smaller than a fixed minimum, so its capacity can sit well above both. A pair is admitted up to capacity - floor:
// that is slack nobody planned for, so admitting it cannot push the Graph SDPA scratch onto its DIRECT path (an
// unplanned device allocation).
// It is never admitted below the pair plan itself (a zone clamped so that capacity - floor falls under the plan
// still holds the plan, which is what the planner's own ops are sized from), and never above the capacity.
// `bare_plan_bytes` and `graph_floor_bytes` are the stored figures the zone was sized from; neither is recomputed
// by the caller. A floor larger than the capacity leaves only the plan. Pure.
size_t zone_onednn_pp_pair_bound(size_t capacity_bytes, size_t bare_plan_bytes, size_t graph_floor_bytes);

// The oneDNN PP scratch pair the ONEDNN zone is planned to hold, beside the Graph SDPA floor that shares the zone.
struct zone_onednn_pp_pair {
    size_t   weights_bytes        = 0;      // the largest dequantized eligible weight (onednn_reorder)
    size_t   activations_bytes    = 0;      // n_ubatch rows of src1_bytes_per_token
    size_t   src1_bytes_per_token = 0;      // the row it was sized from (onednn_pp_src1_bytes_per_token)
    uint32_t n_ubatch             = 0;      // the micro-batch it was sized at
    bool     sized                = false;  // false: the activations half overflowed and is 0
};

// The planned pair: the weights half `reorder_weights_bytes`, and an activations half of `n_ubatch` rows of the widest
// f16 activation row the scratch is asked for (`src1_bytes_per_token`). That is exactly what an op over a full
// micro-batch asks acquire_onednn_pp_scratch for (src1 columns x K x sizeof(f16)), unaligned like the request, so the
// first reservation covers every op the plan sized and is never replaced inside a graph. It is NOT the largest
// eligible weight as stored (path_scoped_maxima::onednn_eligible): that figure has no relation to a micro-batch, and
// once the zone is exactly pair + Graph floor a pair planned with it cannot merge the ops' halves inside the bound.
// The caller passes the micro-batch the Graph floor beside the pair is sized at, so the zone holds both for one shape.
// When the activations half or the pair's sum would overflow, the activations half is 0 and `sized` is false: the
// zone is then planned for the weights half alone, and an op above the bound is refused at acquire. Pure.
zone_onednn_pp_pair zone_onednn_pp_pair_plan(size_t   reorder_weights_bytes,
                                             size_t   src1_bytes_per_token,
                                             uint32_t n_ubatch);

// The two figures the ONEDNN zone was sized from, kept together as ONE snapshot (llama.cpp-8ony): the pair's own
// plan and the Graph SDPA floor that shares the zone. Each is a plain number the planner can overwrite for the next
// model; the zone is built once, so a bound derived from the live figures of a later plan (a draft model loaded beside
// the target) would describe a zone that does not exist.
struct zone_onednn_plan {
    size_t bare_bytes        = 0;
    size_t graph_floor_bytes = 0;
    // The two halves of the pair plan: the weights half (the largest dequantized per-layer weight) and the
    // activations half. The first reservation is sized to them, so the pair never regrows (llama.cpp-8ony).
    size_t weights_bytes     = 0;
    size_t activations_bytes = 0;
};

// The snapshot to keep when the arena's zones were found sufficient for `live` and the zone is NOT rebuilt: the zone
// stays the size an earlier plan built it to, so it must still be described by the larger plan, never by a later,
// smaller one's. The pair is kept whole (its halves sum into its bare plan): the pair of whichever plan has the larger
// bare plan, the held one on a tie. Maxing each half on its own would build a pair no plan had, above what the zone
// holds. Keeping one pair means an op sized by the other plan's halves, whose per-half maximum with the kept pair
// leaves the bound, is refused at admission (zone_onednn_pp_scratch_planned) rather than replacing the kept pair. It
// draws the f16 dequant buffers, whose plan counts a pair-eligible weight where the stored pair refuses the pair those
// weights make (zone_dequant_f16_planned_at). A model already running is held to that too: the zone sizing that keeps
// the plan re-plans every model on the device for the admission it is about to store (zone_onednn_pp_admission_next,
// zone_dequant_f16_planned_for_owner) before it checks the RUNTIME zone, so an op of a running model that the kept pair
// refuses is in that model's plan before the kept plan is stored, and a RUNTIME zone that cannot hold it refuses the
// load that keeps the plan, by name, never a graph of the running model later. The exception is a plan stored that
// refuses more than every open move planned for: that rise comes after the RUNTIME zone was sized, and the settle names
// it on a WARN. The Graph floor is a separate requirement on the same zone and keeps its own maximum. A rebuilt zone is
// described by the live plan outright (the caller stores it directly). Pure.
zone_onednn_plan zone_onednn_plan_keep(const zone_onednn_plan & held, const zone_onednn_plan & live);

// Whether two snapshots are the same in all four figures: the test a load's published record uses to tell that the
// stored snapshot still holds what the load left in it. Pure.
bool zone_onednn_plan_same(const zone_onednn_plan & a, const zone_onednn_plan & b);

// The oneDNN PP scratch's figures for an arena whose ONEDNN zone holds `capacity_bytes` and is described by `plan`: the
// pair bound over that capacity (zone_onednn_pp_pair_bound over the plan's bare figure and Graph floor) and the plan's
// two halves. The one formula the op arm's accessor (unified_cache_get_onednn_pp_pair_bound) and the dense scratch plan
// share. Pure.
zone_onednn_pp_admission zone_onednn_pp_admission_of(const zone_onednn_plan & plan, size_t capacity_bytes);

// What a device's zone sizing knows before it decides, for zone_onednn_pp_admission_next. A caller sets each field by
// name, so two flags or two sizes cannot trade places unread. The empty constructor is user-provided on purpose: it
// makes the struct no aggregate, so a positional brace list, which would bring the swap back, does not compile.
struct zone_onednn_pp_admission_next_inputs {
    zone_onednn_pp_admission_next_inputs() {}

    bool             arena_active = false;    // the device has an arena now
    bool             give_back    = false;    // zone_arena_ensure_options::give_back is set
    zone_onednn_plan stored;                  // the plan stored on the zone now
    zone_onednn_plan live;                    // the plan the sizing is for
    size_t           capacity_bytes     = 0;  // the ONEDNN zone's capacity now
    size_t           planned_zone_bytes = 0;  // the ONEDNN zone the reserve is asked for
};

// The admission a device's zone sizing for `live` will store, read before it decides. Pure. By outcome:
// - No arena: `live` over `planned_zone_bytes`.
// - An arena whose ONEDNN zone (`capacity_bytes`) cannot hold `live`'s pair, no give-back: `live` over
//   `planned_zone_bytes`. No outcome keeps that zone: a zone found sufficient holds the plan's whole zone, and one kept
//   short must hold the kept pair (zone_arena_shortfall_is_reservation_only), at least `live`'s. The sizing rebuilds
//   for `live` or refuses, so the loading model is planned for the zone it is about to get.
// - The same zone with a give-back: `stored` over the zone as built. A give-back never rebuilds for another zone and
//   stores nothing.
// - Otherwise: the plan kept from `stored` and `live` (zone_onednn_plan_keep) over the zone's capacity.
// Outcomes that admit at least that much, so a plan derived from it holds under them:
// - a zone kept short keeps the same pair under a smaller Graph floor (zone_onednn_plan_keep_short): its bound is no
//   lower;
// - a give-back rebuild keeps the same plan in a zone no smaller;
// - a reserve rounds the zone up;
// - a refusal stores nothing.
// Outcomes that store less:
// - a rebuild of a zone that could have been kept stores `live` over the rebuilt zone, and only when nothing holds the
//   arena (zone_arena_rebuild_allowed), so no model has a live context under it. The kept plan can over-plan the
//   loading model there, never under-plan it: `live` over a zone that holds its pair supplies every op it was
//   planned from;
// - a give-back that finds another zone short stores nothing and keeps `stored`, which admits no less while `stored`
//   already holds `live`'s pair (the same load's earlier sizing stored it for the same `live`).
// Each "no less" reads a larger bound as admitting no less, which holds only while the planned halves fit the bound.
// Halves that do not fit leave the request alone to decide (zone_onednn_pp_scratch_planned): halves of (60, 60) MiB
// supply an op of (100, 10) MiB under a 110 MiB bound and refuse it under 130 MiB, where they fit and merge to 160.
// - The halves sum to at most the bare figure: they are separate stored figures, the pair's setter stores their sum
//   as the bare figure, and the reserve only raises it. Exception: a failed load's restore puts the halves back on
//   their own and can lose the bare figure's compare-exchange to a raise, leaving halves above it (the state
//   zone_onednn_pp_scratch_planned names).
// - The bound is at least the bare figure: the zone the sizing asks the reserve for is floored at `live`'s bare figure
//   (the ensure's GGML_SYCL_WITNESS checks the bare figure, not the halves' sum), and a zone is kept short only while
//   it holds the kept pair (zone_arena_shortfall_is_reservation_only).
// - A stored plan whose pair exceeds its zone (one a failed load put back over a zone its rebuild made smaller,
//   unified_cache::onednn_zone_plan_put_back) cannot be kept short.
zone_onednn_pp_admission zone_onednn_pp_admission_next(const zone_onednn_pp_admission_next_inputs & in);

// Whether the oneDNN PP scratch is allowed to supply a dense op's f16 copies at all, as a function of the
// GGML_SYCL_ONEDNN_PP_UNIFIED_SCRATCH setting and the weight's type (llama.cpp-8ony). `env_mode` is the parsed
// variable: negative when unset, 0 when it turns the scratch off, positive when it turns it on for every type.
// `default_type` is the type's default (Q4_0, Q8_0 and MXFP4). Unset, only the default types are supplied; set to
// 0, none; set non-zero, all. Pure.
bool zone_onednn_pp_scratch_type_enabled(int env_mode, bool default_type);

// "The oneDNN PP scratch supplies this op's f16 copies": the op passes the PP admission, the scratch is enabled for
// its type, and the pair is planned into the ONEDNN zone (zone_onednn_pp_scratch_planned, over the planned pair's
// halves `planned_weights_bytes` and `planned_activations_bytes` as well as the bound). This is the ONE question
// the op arm, acquire_onednn_pp_scratch and the graph-entry walk must answer the same way: an op the scratch does
// not supply draws the planned dequant buffers, and the walk sizes those only for the ops it also says are not
// supplied (a K-quant weight, or any op under UNIFIED_SCRATCH=0, was skipped by the walk and refused by acquire).
// Pure.
bool zone_onednn_pp_scratch_supplies(bool   pp_candidate,
                                     bool   type_enabled,
                                     bool   arena_active,
                                     size_t pair_bound_bytes,
                                     size_t planned_weights_bytes,
                                     size_t planned_activations_bytes,
                                     size_t weights_bytes,
                                     size_t activations_bytes);

// Whether the unified kernel's oneDNN f16 route (the "Route A" of the unified dispatch) draws the planned dequant
// buffers for a node: the router picked the unified kernel, the type is one the unified kernel serves, src1 is
// plain (contiguous, not transposed or permuted), the node passes the PP admission, and the oneDNN scratch does
// NOT supply its pair (zone_onednn_pp_scratch_supplies). That is the over-zone LM head or tied embedding of a
// Q4_0 / MXFP4 model, which took a per-op pool copy of the whole weight that no plan sized (llama.cpp-8ony).
// Pure.
bool zone_unified_pp_draws_dequant(bool primary_unified,
                                   bool unified_type,
                                   bool src1_plain,
                                   bool pp_candidate,
                                   bool scratch_supplies);

// Whether the graph-entry walk counts a node toward the planned f16 dequant buffers. Two arms can draw them and they
// do not share a precision condition: the legacy f16 arm only runs for GGML_PREC_UNDEFINED, the unified kernel's
// oneDNN f16 route has no precision check at all. A walk that filtered every node on precision first would leave
// an F32-precision node the unified route draws for unsized (growth, or a plan-breach abort where the old pool copy
// degraded silently). Pure.
bool zone_walk_f16_node_draws(bool prec_default, bool legacy_route_draws, bool unified_route_draws);

// What the graph-entry walk made of one planned dense dequant buffer (ggml_sycl_dequant_f16_ensure_for_graph).
enum zone_walk_buffer_result {
    // the buffer holds the plan and the widest op's demand
    ZONE_WALK_BUFFER_RESULT_HELD,
    // it holds every op that has no other path (the plan too, unless no such op asked), not the widest op
    ZONE_WALK_BUFFER_RESULT_CAPPED,
    // it cannot hold an op that has no other path: the graph is refused
    ZONE_WALK_BUFFER_RESULT_REFUSED,
};

// The walk's decision for one buffer. `demand` is the widest op's bytes; `required` is the widest among the ops that
// have no other path (the f16 arm's copies; a BF16 weight's oneDNN route declines on a short buffer and the native
// tiled kernel computes the op). `ensure(bytes)` grows the buffer to hold `bytes`, or fails and leaves it as it was
// (ggml_sycl_runtime_scratch_ensure), so `capacity` still describes it after a failed grow.
//
// The buffer is held at max(plan, demand), so a later graph does not regrow (and retire) a backing a recorded graph
// baked. When the RUNTIME zone cannot hold that, a demand that only an op with another path makes is not a reason to
// refuse the graph: the buffer is held at max(plan, required) and the op with the wider demand declines. When that
// floor does not fit either, the graph is refused if some op needs it; if none does (required == 0, a zone short of
// its own plan), the buffer is left as it was and the op with another path declines on it.
template <typename Ensure>
zone_walk_buffer_result zone_walk_ensure_dense_buffer(size_t    capacity,
                                                      size_t    planned,
                                                      size_t    demand,
                                                      size_t    required,
                                                      Ensure && ensure) {
    const size_t target = planned > demand ? planned : demand;
    if (capacity >= target || ensure(target)) {
        return ZONE_WALK_BUFFER_RESULT_HELD;
    }
    const size_t floor = planned > required ? planned : required;
    if (floor < target && (capacity >= floor || ensure(floor))) {
        return ZONE_WALK_BUFFER_RESULT_CAPPED;
    }
    // Nothing that lacks another path asked for the buffer: an op that has one declines on whatever it holds.
    return required == 0 ? ZONE_WALK_BUFFER_RESULT_CAPPED : ZONE_WALK_BUFFER_RESULT_REFUSED;
}

// ---------------------------------------------------------------------------
// The planned dense scratch as ONE reservation (llama.cpp-kpjw)
// ---------------------------------------------------------------------------
//
// The three buffers above (Q8_1 src1, f16 src0, f16 src1) live in the RUNTIME zone. Two things were
// missing when they were only COUNTED in the zone requirement:
//
//   * They were sized at the load-time n_ubatch. The runtime n_ubatch (auto-ubatch picks it at context
//     creation) can be 4x larger, so the plan is a function of n_ubatch and the runtime-context
//     transaction must re-derive it. These helpers are the pure arithmetic of that re-derivation.
//   * Nothing RESERVED them. A compute buffer asks the same zone, may spill, and fills it before the first
//     graph materializes the planned buffer, which is then refused with 0.3 MB free. The hold is the part of
//     the plan a spill-capable allocation must leave alone.
//
// Pure: no state, no log.

// `a` + `b`, or SIZE_MAX when that does not fit: a figure no zone holds, never a smaller one.
inline size_t zone_saturating_add(size_t a, size_t b) {
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

// The scratch one backend context keeps in the RUNTIME zone, buffer by buffer: the bytes a model plans for each of its
// contexts, or the bytes one context's backings hold.
struct zone_scratch_set {
    size_t mmq_src1         = 0;  // the dense MMQ/MMVQ Q8_1 src1 buffer
    size_t dequant_f16_src0 = 0;  // the dense f16 dequant weight copy
    size_t dequant_f16_src1 = 0;  // the dense f16 dequant activation copy
    size_t host_scatter     = 0;  // the host-expert MoE scatter scratch
    size_t qwen4_gdn        = 0;  // the fused Qwen4 recurrent-layer scratch
};

// One model's scratch on one device: the set each of its contexts draws, and the contexts its load counted (two for a
// model whose MTP head runs a draft context beside the target; 0, a load that has not said, is one). Every context
// draws a whole set of its own, so a model takes its set times its contexts and the device's models add up.
struct zone_model_scratch {
    zone_scratch_set set;
    uint32_t         contexts = 1;
};

// Sets added up, the three dense buffers as one figure.
struct zone_scratch_totals {
    size_t dense        = 0;
    size_t host_scatter = 0;
    size_t qwen4_gdn    = 0;
};

// What the `count` models take with every counted context open: each model's set times its contexts, summed over the
// models. A figure that does not fit is SIZE_MAX, which no zone holds. Pure.
zone_scratch_totals zone_model_scratch_totals(const zone_model_scratch * models, size_t count);

// What of the sets a model plans for its contexts (`model` for each) `count` of them have drawn from the zone, buffer
// by buffer: `held` holds what each one's backings have now, and `contexts` is the most shares they can account for. A
// backing at or above the plan drew its share. A shorter one has not: growth allocates a new backing of the whole plan.
// Only contexts of this model belong in `held`: another model's backing is that model's share, whatever its size.
// Saturating like the totals. Pure.
zone_scratch_totals zone_model_scratch_drawn(const zone_scratch_set & model,
                                             const zone_scratch_set * held,
                                             size_t                   count,
                                             uint32_t                 contexts);

// The two halves of the dense scratch, each in bytes.
struct zone_dense_halves {
    size_t mmq_src1    = 0;
    size_t dequant_f16 = 0;  // both f16 buffers
};

// The dense scratch the RUNTIME requirement counts beside the compute term, half by half: `device_set`, the largest of
// each input over the device's models, or one model's own half for all of its contexts where that is more. It is not
// the models' sum: the compute term is room a compute buffer can give up to a dense set, so the zone sizing compares
// the sum with the requirement less that term (zone_runtime_unspillable_bytes) and grows the zone where the sum is
// more. With one model the two figures are the same. Saturating. Pure.
zone_dense_halves zone_requirement_dense_halves(const zone_model_scratch * models,
                                                size_t                     count,
                                                const zone_dense_halves &  device_set);

// One model's inputs to its dense scratch plan, and the contexts that each draw it.
struct zone_dense_model_inputs {
    size_t                  mmq_src1_bytes_per_token = 0;
    zone_dequant_f16_inputs f16;
    uint32_t                contexts = 1;
};

// The dense scratch of `count` models planned at `n_ubatch`: the halves zone_requirement_dense_halves counts for the
// models' plans there, summed. For one model that is its own plan for all of its contexts, and for one context exactly
// zone_mmq_src1_scratch_bytes and both zone_dequant_f16_plan_bytes figures. The f16 half is each model's plan at
// `n_ubatch` (zone_dequant_f16_planned_at), and the device's set merges those plans, not the models' inputs
// (zone_dequant_f16_planned_at_merged), so a micro-batch where the oneDNN PP scratch refuses a pair it was planned to
// supply counts the f16 copies drawn there instead. False when a figure cannot be sized. Pure.
bool zone_dense_scratch_bytes_at(const zone_dense_model_inputs *  models,
                                 size_t                           count,
                                 const zone_onednn_pp_admission & admission,
                                 uint32_t                         n_ubatch,
                                 size_t *                         out);

// Largest n_ubatch, a multiple of 32 no larger than `search_max`, whose planned dense scratch
// (zone_dense_scratch_bytes_at) plus `other_runtime_bytes` fits `capacity_bytes`. Zero when not even 32 rows fit.
uint32_t zone_dense_scratch_largest_ubatch(const zone_dense_model_inputs *  models,
                                           size_t                           count,
                                           const zone_onednn_pp_admission & admission,
                                           size_t                           other_runtime_bytes,
                                           size_t                           capacity_bytes,
                                           uint32_t                         search_max);

// One planned buffer: its plan figure and the bytes its backing holds now.
struct zone_planned_buffer {
    size_t plan     = 0;
    size_t capacity = 0;
};

// Bytes of the RUNTIME zone a spill-capable allocation must leave free: the whole plan of every buffer whose
// backing is still short of it. The whole plan, not the shortfall, because growth allocates the replacement
// while the old backing is still live (it retires behind a queue marker). Zero once every buffer holds its plan.
// False on overflow.
bool zone_planned_scratch_hold_bytes(const zone_planned_buffer * buffers, size_t count, size_t * out);

// Whether a spill-capable RUNTIME request of `size` bytes may take the zone's `available` bytes while `hold`
// bytes are held. A request that does not may spill exactly as one does when the zone is full.
bool zone_runtime_alloc_respects_hold(size_t available, size_t hold, size_t size);

// The decision unified_alloc takes for a request that prefers a zone: true when the request must NOT be served
// from the zone although the zone could serve it, because the hold keeps those bytes for the planned scratch.
// Only a spill-capable request for the RUNTIME zone is ever held back; a forbid-spill request is one of the
// planned consumers the hold exists for, and no other zone has a hold. A request larger than the zone's free
// bytes is NOT held back: it spills as it always did and meets the allocator's raw gate like any raw request. The
// zone's free bytes come first, then the hold, then the request size: swapped, the same numbers answer a
// different question.
bool zone_runtime_alloc_held_back(bool   runtime_zone,
                                  bool   forbid_spill,
                                  size_t zone_available,
                                  size_t hold,
                                  size_t alloc_size);

// The arena's grain: it reserves every zone as a whole number of these bytes. It is the zone allocator's block grain
// (tlsf_allocator::block_grain), which this dependency-free header cannot include, so unified-cache.cpp asserts the
// two are equal. The MoE batched MMVQ bound rounds each buffer up to it, as the allocator places a request.
constexpr size_t k_zone_arena_alignment = 256;

// `bytes` as a zone's allocator places a request: rounded up to its block grain, into *out. A plan term the zone is
// sized from is this figure, not the request's. False, with *out untouched, for a size within one grain of SIZE_MAX,
// which tlsf_allocator::round_request refuses too.
inline bool zone_block_bytes(size_t bytes, size_t * out) {
    if (bytes > SIZE_MAX - k_zone_arena_alignment) {
        return false;
    }
    *out = (bytes + k_zone_arena_alignment - 1) & ~(k_zone_arena_alignment - 1);
    return true;
}

// The RUNTIME zone the arena reserves for a plan into *out: the larger of `floor_bytes` and `requirement`, rounded up
// to k_zone_arena_alignment. False, leaving *out untouched, when the rounding would overflow. The arena's reserve, the
// zone the cache plans, the room an explicit micro-batch plans against, and the check for a zone an earlier load grew
// all ask this one function, so the zone a plan counts on and the zone the arena holds cannot round apart. Inline so
// that the host-only admission unit, which links no zone-sizing code, asks it too.
inline bool zone_runtime_reserved_bytes(size_t floor_bytes, size_t requirement, size_t * out) {
    const size_t planned = requirement > floor_bytes ? requirement : floor_bytes;
    if (planned > SIZE_MAX - (k_zone_arena_alignment - 1)) {
        return false;
    }
    *out = (planned + k_zone_arena_alignment - 1) & ~(k_zone_arena_alignment - 1);
    return true;
}

// Whether a live RUNTIME zone of `live_zone_bytes` is larger than the zone the arena reserves for a plan of
// `floor_bytes` and `requirement` (zone_runtime_reserved_bytes). The arena keeps a zone larger than a plan needs and
// rebuilds a zone only while it holds nothing, so a zone kept above a load's plan was grown by an earlier load in the
// process, and the load's routed experts are planned against it. A zone the load sized for itself, as every first
// load of a process does, is the zone its plan reserves and never qualifies; nor does any zone when the plan's
// rounding overflows.
bool zone_runtime_kept_above_plan(size_t live_zone_bytes, size_t floor_bytes, size_t requirement);

// ---------------------------------------------------------------------------
// The arena reserve's checks on its tail zones
// ---------------------------------------------------------------------------
//
// unified_cache::arena_reserve carves the ONEDNN, RUNTIME and SCRATCH zones (the tail) from the end of one chunk: the
// whole arena when it tries a single chunk, else the last of several. It refuses when the tail leaves too little
// beside it. These are its sizes and the checks that depend on the tail; arena_reserve calls them itself, so the
// SCRATCH zone's room (zone_arena_scratch_room) is built from the same tests the reserve makes. Pure.

// The least shared (KV + WEIGHT) zone the reserve carves beside the tail, in a single chunk, in the tail chunk and in
// the weight chunks together.
constexpr size_t k_zone_arena_min_shared_bytes = 16ull * 1024ull * 1024ull;

// The grain the arena's whole size is rounded down to, so that every zone carved from its end starts aligned.
constexpr size_t k_zone_arena_size_alignment = 2ull * 1024ull * 1024ull;

// A ONEDNN or SCRATCH zone of `bytes` as the reserve holds it: rounded up to k_zone_arena_alignment. It wraps as the
// reserve's own arithmetic always has; a planned zone is far below SIZE_MAX.
size_t zone_arena_zone_bytes(size_t bytes);

// An arena of `bytes`, rounded down to k_zone_arena_size_alignment.
size_t zone_arena_round_alloc_bytes(size_t bytes);

// The largest chunk the reserve allocates: the device's largest allocation (`max_alloc_size`), or the safe cap below it
// when one is known (non-zero), or the safe cap alone when the device names none. 0 when neither is known.
size_t zone_arena_per_chunk_cap(size_t max_alloc_size, size_t safe_max_alloc_size);

// Whether the reserve tries one chunk of the whole arena first: when the device names no per-allocation cap, or the
// arena is within the per-chunk cap.
bool zone_arena_single_chunk_tried(size_t alloc_bytes, size_t max_alloc_size, size_t per_chunk_cap);

// The KV share an N-chunk arena's tail chunk keeps beside the tail: a 128th of the arena, at least the least shared
// zone, held between 128 and 512 MiB.
size_t zone_arena_tail_kv_reserve(size_t alloc_bytes);

// The tail into *out: the sum of `zones`, the ONEDNN, RUNTIME and SCRATCH zones as the reserve rounds them, given one
// by one or with some already summed. False, with *out untouched, when the sum wraps, a tail no chunk holds:
// arena_reserve refuses that tail before any check reads it, and zone_arena_scratch_room and
// zone_arena_scratch_accepts sum the tails they test the same way.
bool zone_arena_tail_bytes(std::initializer_list<size_t> zones, size_t * out);

// The N-chunk arena's tail chunk: the tail and its KV share, no larger than the per-chunk cap or the arena.
// Saturating.
size_t zone_arena_tail_chunk_bytes(size_t alloc_bytes, size_t per_chunk_cap, size_t tail_bytes, size_t tail_kv_reserve);

// Whether a chunk of `chunk_bytes` holds a tail of `tail_bytes` and the least shared zone beside it. The reserve asks
// it of the single chunk, of the per-chunk cap and of the tail chunk. Saturating.
bool zone_arena_chunk_holds_tail(size_t chunk_bytes, size_t tail_bytes);

// Whether the weight chunks an N-chunk arena of `alloc_bytes` leaves beside its tail chunk hold the least shared zone.
bool zone_arena_weight_chunks_fit(size_t alloc_bytes, size_t tail_chunk_bytes);

// What the reserve sizes its chunks from, none of it by the tail: the arena (the budget, no larger than the device's
// VRAM when that is known, rounded), the per-chunk cap, whether one chunk is tried, and the tail chunk's KV share.
struct zone_arena_reserve_shape {
    size_t alloc_bytes     = 0;
    size_t per_chunk_cap   = 0;
    bool   single_chunk    = false;
    size_t tail_kv_reserve = 0;
};

// The shape of a reserve called with these arguments, as arena_reserve derives it.
zone_arena_reserve_shape zone_arena_reserve_shape_of(size_t budget_bytes,
                                                     size_t device_total_vram,
                                                     size_t max_alloc_size,
                                                     size_t safe_max_alloc_size);

// Whether the reserve's single-chunk check passes a tail of `tail_bytes`: false when the shape tries no single chunk.
bool zone_arena_single_chunk_accepts(const zone_arena_reserve_shape & shape, size_t tail_bytes);

// Whether the reserve's N-chunk checks pass a tail of `tail_bytes`: the tail chunk holds the tail beside the least
// shared zone, and the weight chunks hold the least shared zone. The reserve also refuses first when the per-chunk cap
// cannot hold the tail beside the least shared zone; the tail chunk is never above that cap, so this is the same
// refusal and is not asked twice. The reserve reaches these checks when it tries no single chunk, when the
// single-chunk check fails, and when the single chunk's allocation fails.
bool zone_arena_n_chunk_accepts(const zone_arena_reserve_shape & shape, size_t tail_bytes);

// The SCRATCH zone's room: the most bytes, a whole number of k_zone_arena_alignment, the reserve accepts on top of a
// SCRATCH zone of `scratch_bytes` with the other tail zones at `other_tail_bytes` (the ONEDNN and RUNTIME zones as the
// reserve rounds them): every check the reserve passes at `scratch_bytes`, single-chunk and N-chunk, still passes. Each
// check fails only as the tail grows, so the room is the least of the checks' own. 0 when no check passes at
// `scratch_bytes`: the reserve refuses that zone as it is, and nothing is added to it. 0 is also the room of a zone
// the reserve accepts with nothing to spare; zone_arena_scratch_accepts tells the two apart.
size_t zone_arena_scratch_room(const zone_arena_reserve_shape & shape, size_t other_tail_bytes, size_t scratch_bytes);

// Whether the reserve accepts a SCRATCH zone of `scratch_bytes` beside the other tail zones at `other_tail_bytes`:
// the zone's rounding and the tail's sum do not wrap, and the single-chunk or the N-chunk check passes. Pure.
bool zone_arena_scratch_accepts(const zone_arena_reserve_shape & shape, size_t other_tail_bytes, size_t scratch_bytes);

// The RUNTIME zone's planned terms, as unified_cache_get_planned_runtime_zone_requirement() reads them for the zone
// ensure_planned_arena_zones() sizes. Each is the term as published now, so the requirement follows whatever was
// published last: a term left behind by a plan that was then discarded is still asked for.
struct zone_runtime_terms {
    size_t base                 = 0;  // PP pipeline scratch + the ring's RUNTIME part + MoE CONTROL, checked as one sum
    // The scratch every backend context draws for itself is counted for every context the loads counted: the host
    // scatter and the Qwen4 recurrent-layer scratch summed over the models (zone_model_scratch_totals), the two dense
    // halves as zone_requirement_dense_halves counts them.
    size_t moe_host_scatter     = 0;  // the host-expert MoE scatter scratch, published by the placement plan
    size_t qwen4_gdn            = 0;  // the fused Qwen4 recurrent-layer scratch, published by the placement plan
    // The MoE MMID workspace's device pools whose owner is the device, published by the placement plan: a context
    // holds them from its creation to its teardown, so the zone is sized for them like any other tenant.
    size_t moe_mmid_device_pool = 0;
    size_t mmq_src1             = 0;  // the dense MMQ/MMVQ Q8_1 src1 buffer
    size_t dequant_f16          = 0;  // the dense f16 dequant buffer
    size_t compute              = 0;  // the compute buffer the load measured
    size_t state                = 0;  // the context memory the load measured on the plain buffer type
    // The device next-n rows of a load that announces an MTP head: one buffer, whose context allocates it after its
    // compute buffer.
    size_t nextn_dev            = 0;
};

// The RUNTIME zone's requirement: the sum of `terms`. False, with *out unwritten, when the sum would wrap or `out` is
// null: a wrapped sum would size a smaller zone instead of refusing one.
bool zone_runtime_requirement(const zone_runtime_terms & terms, size_t * out);

// What points into a VRAM arena that a plan wants larger. The arena grows only by being destroyed and reserved again,
// which moves every byte in it, so each of these keeps it as it is. The last four are not holders: they count the
// cache's own releases still to run, whose bytes the zones still count as allocated with no owner left, so the remedy
// can tell those bytes from a model's or a context's. No gate reads them.
struct zone_arena_holders {
    size_t   live_zone_bytes  = 0;  // bytes the zones count as allocated
    uint32_t chunk_leases     = 0;  // leases handles hold on the arena's chunks
    uint32_t scratch_in_arena = 0;  // the cache's scratch buffers whose pointer lies inside the arena
    uint32_t scratch_outside  = 0;  // the cache's scratch buffers allocated outside it, printed and never a holder
    uint32_t ring_in_arena    = 0;  // of scratch_in_arena, the PP MoE ring's slot buffers (current and retired slots)
    uint32_t live_beside_ring = 0;  // allocations live in the zones other than the ring's slot buffers
    size_t   queued_frees     = 0;  // frees queued in the arena and not yet run
    size_t   release_retries  = 0;  // the device's releases refused once and waiting for a retry
    size_t   retired_pending  = 0;  // the cache's retired entries not yet finalized
    size_t   evictions        = 0;  // the cache's evictions still in flight
};

// Whether the arena may be rebuilt for larger zones: only when nothing points into it. A scratch buffer allocated
// outside the arena keeps its own memory through a rebuild, so it does not refuse one; a buffer inside it does.
bool zone_arena_rebuild_allowed(const zone_arena_holders & holders);

// Whether the PP MoE ring's slot buffers are all that keeps the arena from a rebuild it needs: a rebuild is needed, a
// slot buffer of the ring lies inside the arena, and nothing else holds it (no other allocation live in its zones, no
// lease on its chunks, no other cache scratch buffer inside it). Only then may a load release the ring to rebuild.
bool zone_arena_only_ring_holds(bool rebuild_needed, const zone_arena_holders & holders);

// Why the arena's planned zones could not be sized.
enum class zone_arena_refusal_reason {
    NONE,              // they were sized
    REBUILD_HELD,      // a zone must grow and something points into the arena, so it cannot be rebuilt
    RESERVE_FAILED,    // the device could not reserve an arena with the planned zones
    NO_CACHE,          // the device has no unified cache to size them in
    TEARDOWN_REFUSED,  // the arena could not be torn down, by this call's rebuild or by an earlier one
};

// Why a teardown of the VRAM arena refused, as the teardown records it. A teardown that refuses before it has freed
// any chunk puts the arena back as it was before the attempt, so a later load may try the rebuild again. Only the two
// causes found after the teardown freed a chunk, FREE_FAILED and LEASES_OUTSTANDING_AFTER_FREE, leave the arena partly
// freed and closed to new allocations until a later teardown completes.
enum class zone_arena_teardown_refusal {
    NONE,                           // no teardown was refused
    HOST_STATE,                     // the host could not reserve the teardown's own bookkeeping
    LIVE_ALLOCATIONS,               // allocations were still live in the arena
    DRAIN_TIMEOUT,                  // a lease on one of its allocations did not end while the teardown waited
    LEASES_OUTSTANDING,             // a lease on the first chunk the teardown tried outlived its wait, so it freed none
    FIRST_FREE_FAILED,              // the device refused to free the first chunk the teardown tried, so it freed none
    LEASES_OUTSTANDING_AFTER_FREE,  // a lease on a chunk outlived the wait, after the chunks before it were freed
    FREE_FAILED,                    // the device refused to free a chunk, after the chunks before it were freed
};

// The cause of a teardown that could not free a chunk: a lease that outlived its wait kept the chunk, or the device
// refused the free, and `chunk_freed_before` says whether the teardown had already freed a chunk.
zone_arena_teardown_refusal zone_arena_unfreed_chunk_refusal(bool leases_outstanding, bool chunk_freed_before);

// Whether a teardown refused for `cause` left the arena closed to new allocations: only one that had freed a chunk.
// NONE, which the arena records while no teardown has refused since the last one completed, reads as open.
bool zone_arena_teardown_left_closed(zone_arena_teardown_refusal cause);

// The three zones a plan sizes, in bytes.
struct zone_arena_sizes {
    size_t scratch = 0;
    size_t onednn  = 0;
    size_t runtime = 0;
};

// A refusal to size the arena's planned zones: the device, the reason, and per zone the bytes the plan needs and the
// bytes the device's arena has when the decision refuses (have is 0 where no arena exists then). At REBUILD_HELD,
// holders is what the decision found pointing into the arena, which the line names and chooses its remedy from. At
// RESERVE_FAILED, released is the zones of the arena a rebuild destroyed before the reserve failed. At
// TEARDOWN_REFUSED, teardown is why the teardown refused. Each is 0 or NONE otherwise. keep_deferred is true at
// REBUILD_HELD when the PP MoE ring alone holds the arena, the caller asked to release it first
// (zone_arena_ensure_options::ring_release_first), and a keep may still serve the load: the ONEDNN zone is short of a
// reservation alone (zone_arena_shortfall_is_reservation_only), the RUNTIME zone of the compute term, or the SCRATCH
// zone of what it can go without (zone_scratch_kept_bytes). The ask without that request decides.
struct zone_arena_refusal {
    zone_arena_refusal_reason   reason = zone_arena_refusal_reason::NONE;
    int                         device = -1;
    zone_arena_sizes            need;
    zone_arena_sizes            have;
    zone_arena_holders          holders;
    zone_arena_sizes            released;
    zone_arena_teardown_refusal teardown      = zone_arena_teardown_refusal::NONE;
    bool                        keep_deferred = false;
};

// Whether an arena whose zones are `have` gives RUNTIME room back to a plan that needs `need`
// (zone_arena_ensure_options::give_back): it holds every zone the plan needs, and its RUNTIME zone is larger than the
// plan's. A zone the plan needs larger is the ensure's ordinary rebuild, not a give-back. Pure.
bool zone_arena_runtime_surplus(const zone_arena_sizes & have, const zone_arena_sizes & need);

// The zones a give-back rebuilds the arena with: SCRATCH and ONEDNN as the arena has them (never below the plan's), and
// RUNTIME at the plan's. Only the RUNTIME zone is given back; the others are kept as built, as an arena that holds
// every zone keeps them. Pure.
zone_arena_sizes zone_arena_give_back_sizes(const zone_arena_sizes & have, const zone_arena_sizes & need);

// What an ensure asked to give back a RUNTIME surplus did (zone_arena_ensure_options::give_back).
struct zone_arena_give_back {
    size_t have_runtime = 0;      // the RUNTIME zone the arena had when the call decided, 0 with no arena
    size_t need_runtime = 0;      // the RUNTIME zone the plan needs, rounded as the reserve rounds it
    bool   rebuilt      = false;  // the arena was rebuilt with its RUNTIME zone at need_runtime
    bool   held         = false;  // there was a surplus, and something pointed into the arena: kept as built
};

// How a caller asks for the arena's planned zones (unified_cache::ensure_planned_arena_zones).
struct zone_arena_ensure_options {
    // The caller releases the PP MoE ring and asks again when the ring alone holds an arena that must grow (the load
    // stage's entry ensure). A rebuild after that release gives the load its whole Graph floor, and keeping a short
    // ONEDNN zone is the fallback for a rebuild something live blocks, so while that last resort is still to come no
    // zone is kept: the call refuses as it would without the keep and sets the refusal's keep_deferred, and the caller
    // asks again without this option once it has released the ring or found it kept by a prefill's claim on one of
    // its slots. Other comments that mention this wait point here for the reason.
    bool     ring_release_first = false;
    // The load transaction the call is part of, 0 outside a staged load. A keep of a short ONEDNN zone warns once per
    // load transaction and device (zone_kept_onednn_warn_due), and at every keep for 0.
    uint64_t load_txn           = 0;
    // Set by a caller that published a smaller RUNTIME term than the arena was built for and wants the zone's surplus
    // back: the load stage, after it unpublishes a PP MoE ring that displaced experts
    // (ggml_sycl_stage_drop_displacing_ring in ggml-sycl.cpp). An arena with a surplus (zone_arena_runtime_surplus) is
    // rebuilt with the zones zone_arena_give_back_sizes names when nothing points into it (zone_arena_rebuild_allowed);
    // otherwise it is kept as built. An arena with no surplus is kept as built too, even where the plan needs another
    // zone larger: a give-back never takes the ordinary rebuild, so the room the RUNTIME zone gives up goes to the
    // WEIGHT zone or nowhere (an N-chunk arena whose tail chunk is at its cap gives it to the KV share of that chunk),
    // never to another zone. What the call did is written here. Unset, an arena that holds every zone is kept as built
    // however much larger it is: a later, smaller plan beside a live one must not shrink it.
    zone_arena_give_back * give_back          = nullptr;
    // The ceiling on the DIRECT Graph-scratch cap, 0 for none, when the caller sets one (llama.cpp-ufix): a load's entry
    // ensure asks for none, and unified_cache_plan_draft_scratch_cap asks for a smaller cap for an announced draft that
    // does not fit. The cap sizes the ONEDNN zone and splits the attention ops of every model planned under it, so it
    // moves only where nothing points into the arena (zone_arena_rebuild_allowed) and then rebuilds it, also one whose
    // zones are large enough. Unset, or where something points into the arena, the ceiling stays.
    std::optional<size_t>  graph_direct_cap_ceiling;
};

// Whether a rebuild of the arena that something live blocks can be answered by keeping the zones as they are: SCRATCH
// and RUNTIME hold what the plan needs, the ONEDNN zone does not, and it still holds `onednn_pair_bytes`, the pair it
// must keep room for (zone_onednn_kept_pair_bytes). The primitive-API pair has no DIRECT fallback, but the oneDNN
// Graph scratch floor is a reservation, not a requirement: what the zone cannot hold of it is served on the DIRECT path
// under its cap, or a context needing it is refused by name. A zone that is not short is not a keep (the caller has
// nothing to decide). Pure.
bool zone_arena_shortfall_is_reservation_only(const zone_arena_sizes & have,
                                              const zone_arena_sizes & need,
                                              size_t                   onednn_pair_bytes);

// The bytes of a RUNTIME requirement that no other place can serve (llama.cpp-5ozz). The requirement counts the compute
// term, the room for a scheduler compute buffer, and `dense_max`, the dense scratch zone_requirement_dense_halves
// answers. The compute buffer has a second place (below). The dense scratch has none, and every context holds its own
// set, so `dense_models`, each model's own plan times its contexts, summed (zone_model_scratch_totals), stands in
// `dense_max`'s place. Both count a model's every context, so a context counted in one is taken out with the other.
// False, writing nothing, when the terms are not parts of the requirement or the sum overflows. Pure.
bool zone_runtime_unspillable_bytes(size_t   requirement,
                                    size_t   compute_term,
                                    size_t   dense_max,
                                    size_t   dense_models,
                                    size_t * out);

// The RUNTIME zone a sizing that cannot rebuild checks the built zone against (llama.cpp-5ozz). The compute buffer
// alone has a second place: the arena's KV zone takes it when RUNTIME does not serve it
// (alloc_constraints::spill_to_kv_zone_before_raw), and raw device memory when that is full. So a zone of `built_bytes`
// that holds `unspillable` (zone_runtime_unspillable_bytes) serves as it is, and `built_bytes` is returned; otherwise
// `runtime_zone`, the zone the plan asks for. Pure.
size_t zone_arena_kept_runtime_need(size_t built_bytes, size_t runtime_zone, size_t unspillable);

// The pair bytes an ONEDNN zone kept short must keep room for: the pair held in the zone now (`held_pair_bytes`, 0 when
// none is, or when it lies outside the arena) or the pair plan `kept` describes, whichever is larger. Pure.
size_t zone_onednn_kept_pair_bytes(const zone_onednn_plan & kept, size_t held_pair_bytes);

// The snapshot to store for an ONEDNN zone of `capacity_bytes` kept short for `live` while `held` describes it: the
// pair of zone_onednn_plan_keep, and a Graph floor of what the zone holds beyond that pair (capacity less
// zone_onednn_kept_pair_bytes, 0 when the pair fills it), never above the larger of the two plans' floors. Not
// zone_onednn_plan_keep's maximum floor: that would raise the stored floor above what the kept zone holds, the pair
// bound (zone_onednn_pp_pair_bound) would fall with it, and a pair already held could then exceed the bound, so the
// Graph room a context check reads (capacity less the bound) would be larger than the zone has. Over the stored
// snapshot the bound is the capacity less the stored floor, never below the kept pair bytes (equal to them when the
// capacity limits the floor), so the Graph room is the stored floor. Pure.
zone_onednn_plan zone_onednn_plan_keep_short(const zone_onednn_plan & held,
                                             const zone_onednn_plan & live,
                                             size_t                   capacity_bytes,
                                             size_t                   held_pair_bytes);

// The budget snapshot the DIRECT Graph-scratch cap is derived from (onednn_graph_scratch_direct_cap), stored when the
// zones are found sufficient or kept short: it never rises while the arena is kept, so a cap that rose with the budget
// cannot raise the Graph floor of a zone nothing rebuilt. `held_bytes` 0 is unset, and `current_bytes` is stored. A
// rebuilt arena stores the current figure outright. Pure.
size_t zone_graph_direct_cap_snapshot_kept(size_t held_bytes, size_t current_bytes);

// llama.cpp-ufix: the Graph scratch one query row of the attention takes against every key: an f32 score and an f16
// probability per head and key, for the wider of the two head classes (the SWA one reads its window). The SDPA execute
// splits an op by rows and never a row. Pure.
size_t zone_onednn_graph_row_bytes(uint32_t n_head_ctx_max,
                                   uint32_t n_head_swa_max,
                                   uint32_t n_swa,
                                   uint32_t n_ubatch,
                                   uint32_t n_ctx);

// llama.cpp-ufix: the announced draft model's weights: all of them, those in its "blk." layers, and how many layers
// there are. The rest of its announced bytes is its context.
struct zone_draft_layers {
    size_t   weight_bytes       = 0;
    size_t   layer_weight_bytes = 0;
    uint32_t n_layer            = 0;
};

// llama.cpp-ufix: about how many of the draft's layers do not fit when the card has `card_bytes` for it. The draft's
// own plan gives weights the card before context, so only the weights count, in layers of the mean weight size. 0 when
// the layers are unknown.
uint32_t zone_draft_layers_short(size_t card_bytes, const zone_draft_layers & draft);

// llama.cpp-ufix: what a load's plan at one cap leaves: the target's bytes on the host that a token reads there
// (placement_plan::target_host_read_bytes), and the bytes kept for the draft.
struct zone_draft_cap_plan {
    size_t target_host = 0;
    size_t draft_kept  = 0;
};

// llama.cpp-ufix: the DIRECT Graph-scratch cap a load takes beside an announced draft model of `draft_bytes`, weights
// and context. `base_cap` is the cap it takes without one, and `plan_at(cap)` says what the load's plan at `cap` leaves,
// moving to that plan first where it is not the one held; nothing when the load cannot take `cap`.
// Smaller attention scratch costs prompt speed at long prompts, so only a load whose draft does not fit at `base_cap`
// tries it. Of `base_cap` and the caps of 512 and 256 MiB under it, the one taken leaves the fewest of the target's
// bytes on the host, which a token reads there; among those, it keeps all of the draft, or else the most whole layers
// of it; a tie goes to the larger cap. The plan held at the return is that cap's. A cap that does not hold two rows of
// `row_bytes` is not asked (fattn-onednn.cpp splits an op at half the cap).
size_t zone_draft_scratch_cap(size_t                                                            base_cap,
                              size_t                                                            row_bytes,
                              size_t                                                            draft_bytes,
                              const zone_draft_layers &                                         layers,
                              const std::function<std::optional<zone_draft_cap_plan>(size_t)> & plan_at);

// Whether a call that kept a zone short (ONEDNN or RUNTIME, each with its own latch) logs its WARN: once per load
// transaction and device. `latched_txn` is the load the device's last WARN of that kind was for. A load's stage plans
// in two passes, and a micro-batch's grow leg asks for the zones again, so one kept zone would otherwise warn up to
// three times. Every call of a staged load carries its transaction, a test's staged load included. A call outside a
// staged load (`load_txn` 0: a direct planner entry, a test that asks the cache itself, a context's best-effort
// re-plan, the oneDNN pair's reserve) has no load to latch on, and warns at every keep. Pure.
bool zone_kept_onednn_warn_due(uint64_t latched_txn, uint64_t load_txn);

// The line a model load refused for `refusal` logs, without a newline: the device, each zone's need and have in MB, the
// shortfall of each zone that is short (a zone short by under 0.1 MB prints its three figures in KB, or in bytes under
// 1 KB, so no shortfall prints as nothing), the reason, and what the caller can do. Empty for NONE. The line never
// offers a smaller context or micro-batch as the remedy, because no zone that can refuse a load follows them: the
// zones are planned at the load's fixed planning shape, except the SCRATCH zone's MoE batched MMVQ bound, which follows
// the context's micro-batch and is held to what the reserve accepts (zone_scratch_zone_plan), and a zone short of that
// bound alone is kept rather than refused.
std::string zone_arena_refusal_text(const zone_arena_refusal & refusal);

// Who asked a zone for a request: a purpose name, or, for a request that has none, the line that made it.
struct zone_request_origin {
    const char * purpose = nullptr;
    const char * file    = nullptr;
    int          line    = 0;
};

// How one arena zone (SCRATCH, RUNTIME or ONEDNN) was used over its cache's life, for the line the cache logs at
// teardown. The SCRATCH zone is shared by per-op scratch and is sized by zone_scratch_zone_plan, so this is what says
// how much of a zone was in use at once against its size, how many allocations made that up, and who asked for the
// largest block. A miss is a placement the zone refused: its caller either placed it elsewhere (raw device memory
// outside the arena, or for a compute buffer the KV zone) or refused it (reserve_persistent_scratch and
// unified_cache::arena_alloc do). The cache updates it under the zone's allocator group mutex, which every allocation
// in the zone already holds.
struct zone_use {
    size_t requests              = 0;  // requests the zone placed
    size_t largest_request_bytes = 0;  // the largest of them
    size_t high_water_bytes      = 0;  // the zone's used bytes at their highest, allocator rounding included
    size_t live_at_high_water    = 0;  // allocations live in the zone when that high-water was set
    size_t misses                = 0;  // requests the zone could not place
    size_t miss_bytes            = 0;  // their bytes, summed (saturating)
    size_t largest_miss_bytes    = 0;  // the largest of them
    char   largest_request_name[64]{};  // who asked for the largest placed request, cut to the field
    char   largest_miss_name[64]{};     // who asked for the largest miss, cut to the field
};

// A request of `request_bytes` the zone placed for `origin`, leaving `used_bytes` in use in `live` allocations. Pure.
void zone_use_note_alloc(zone_use &                  use,
                         size_t                      request_bytes,
                         size_t                      used_bytes,
                         size_t                      live,
                         const zone_request_origin & origin);

// A request of `request_bytes` for `origin` that the zone could not place. Pure.
void zone_use_note_miss(zone_use & use, size_t request_bytes, const zone_request_origin & origin);

// The teardown line, without a newline, for the zone named `zone` of `capacity_bytes` on `device`. Empty when the zone
// placed nothing and missed nothing. Pure.
std::string zone_use_text(const zone_use & use, const char * zone, int device, size_t capacity_bytes);

// The figure a graph start holds the SCRATCH zone to, after an ensure that left a zone of `capacity_bytes` for a plan
// that needs `required_bytes` and no less than `floor_bytes` (zone_scratch_plan), when `held_bytes` was held before it.
// A rebuilt (or first) zone takes this plan's figure; a kept one the larger of the two, since an earlier, larger plan
// still describes it. A kept zone that holds the floor and not this plan is held to all of itself: the graph start
// cannot ask it for more, and everything in it is the plan's. A zone below the floor keeps the larger figure, which it
// cannot hold, so that the graph start refuses it. Pure.
size_t zone_scratch_planned_next(size_t held_bytes,
                                 size_t required_bytes,
                                 size_t floor_bytes,
                                 size_t capacity_bytes,
                                 bool   rebuilt);

// What a graph start finds in a SCRATCH zone planned for `planned_bytes`: a zone built short of the plan, or one that
// does not have the planned bytes free, which something still holds. Pure.
enum class zone_scratch_start {
    OK,
    UNDER_PLANNED,
    NOT_RELEASED,
};
zone_scratch_start zone_scratch_graph_start(size_t planned_bytes, size_t capacity_bytes, size_t available_bytes);

// The worst-case bytes the hold can push outside the arena at candidate rung `n_ubatch`: the plan (the most the
// hold can be) plus the largest spill-capable RUNTIME request, because a held-back request spills whole. The
// request was observed at `hwm_n_ubatch`; compute buffers scale about linearly with n_ubatch, so it is scaled to
// the candidate (up or down) when both are known. No plan means no hold and the bound is 0. Saturating. The
// request term is a heuristic (it is what a previous rung asked), a lower bound before any rung has reserved.
size_t zone_hold_spill_bound(size_t plan, size_t request_hwm, uint32_t hwm_n_ubatch, uint32_t n_ubatch);

// An ESTIMATE of the part of a worst-case spill (zone_hold_spill_bound) that lands OUTSIDE the arena. A compute
// buffer the RUNTIME zone will not serve is placed in the arena's KV zone first
// (zone_runtime_spill_prefers_kv_zone), so only what the KV zone cannot take is raw device memory, the thing that
// eats the driver headroom. `kv_zone_free` is what a compute buffer can count on in that zone NOW
// (zone_kv_room_for_compute: its largest free block, net of the KV this context has yet to place). It is an
// estimate in three ways: other buffers may take that room before the spill does, a spill is several buffers and the
// room is one block, and the spill figure it is subtracted from is itself a heuristic. The realized check, run once
// the rung's buffers exist, asks the same bound with the rung's measured request; the RAW spills the rung made reach
// only its refusal text, so this estimate is never checked against them.
size_t zone_hold_spill_raw_demand(size_t spill_bound, size_t kv_zone_free);

// The KV-zone room a compute buffer can count on. The runtime-context transaction publishes BEFORE this context's KV
// cache exists (a pinned -ub, the first rung), so the zone still shows free the bytes its own KV is about to take:
// `kv_pending_bytes`, the KV this transaction's plan places that is not live yet, is not room. A buffer is
// indivisible, so the room is a block, `kv_largest_free`, never the sum of the zone's free bytes. Clamped at 0;
// KV already live (the recheck, a settle) passes 0 pending.
size_t zone_kv_room_for_compute(size_t kv_largest_free, size_t kv_pending_bytes);

// Driver floor shared by the placement estimate, hold-spill checks and graph entry.
constexpr size_t k_zone_driver_headroom = 256ull * 1024 * 1024;

// Minimum shared-zone room to leave for a dense hold when the load has no compute request record yet.
// The runtime still verifies actual free memory, largest block and measured requests.
size_t zone_dense_hold_room(size_t plan, size_t external_headroom);

// llama.cpp-kpjw (kpjw-g7, P4: one fact, one source): ONE predicate for "does this demand leave the card its headroom".
// `free_before` is the card WITHOUT the demand in place, `bound` the demand. The hold is blamed only when ITS demand
// is what pushes the card under the driver headroom the arena expects outside itself (free_before >= headroom and
// free_before - bound < headroom): a card already short without the demand (a full B70 with KB-scale spills) is not
// the hold's doing, and a rung with no demand is never refused. A rung that is refused runs the card out of
// resources at its first graph (B50, Qwen PPL at auto-ub1024: 107.8 MB left against 256 MB, flash attention out of
// resources). It is the verdict zone_hold_fit gives.
bool zone_hold_spill_bound_fits(size_t free_before, size_t headroom_target, size_t bound);

// What the hold-spill fit is asked of: the compute buffers of ONE rung (an n_ubatch) are, or would be, placed while
// the planned dense scratch is held out of the RUNTIME zone. The transaction-time bound (F3), the auto-ubatch
// trial's per-rung realized check and the context-init check on a pinned -ub all call zone_hold_fit over these
// inputs, so they cannot disagree about one fact. A pure function of the inputs: it reads nothing and remembers
// nothing, so the same rung asked twice, with other rungs' history in between, answers the same.
//
// One rung's measured compute-buffer request: the largest request the scheduler's compute buffers made while
// the rung's plan was the published one. Kept per rung (n_ubatch), not as a running maximum, so a rung's verdict
// does not depend on which other rungs ran before it.
struct zone_hold_rung_request {
    uint32_t n_ubatch = 0;
    size_t   bytes    = 0;
};

// The planned dense scratch (the most the hold can be) at a rung.
typedef size_t (*zone_hold_plan_fn)(void * ctx, uint32_t n_ubatch);

// ring_bytes is the prefill ring's bytes neither the planned room nor a loan covers (llama.cpp-kjef): the ring's slots
// are the room's bytes and lent bytes, so it is 0 when the two supply all of it, and a demand on free memory otherwise.
//
// compute_room_n_ubatch and compute_room_bytes name the rung whose compute buffers the plan sized the RUNTIME zone to
// hold beside the hold, and that room (placement_plan_compute_room): the explicit micro-batch the load placed, or, for
// a load that named none, the micro-batch the load measured the term at (the planning micro-batch only for an
// inventory that sent none). The room is the planned compute term (the compute buffers the load measured at that
// shape), held beside that micro-batch's ring and dense scratch. 0 for none: a multi-device plan, another device, an
// unknown measured micro-batch, or a named micro-batch the plan did not place.
// A rung can also be named with a room of 0 bytes, when no live load owns a compute term on the device (the record
// keeps the last load's micro-batch until the next load replaces it): such a room credits no request above 0 bytes,
// and the measured rung is withheld (0) with it.
//
// compute_room_measured_n_ubatch is the micro-batch the term was measured at, 0 when the record names none (no load
// recorded one, or two loads that both held a term disagreed: that mark outlives both loads and stays until the next
// inventory intake that finds no live term), when the record changed between the fit's two reads of it, or when the
// room is none or 0 bytes.
// It is a separate fact from compute_room_n_ubatch because the plan can place a micro-batch above the one the load
// measured its term at: the room's rung then says where the zone was sized, not which rung's buffers the term covers.
struct zone_hold_fit_inputs {
    size_t                         headroom_target = 0;  // the driver headroom the arena expects outside itself
    size_t                         free_before = 0;  // the cache's ledger: the card with the rung's own buffers gone
    size_t                         kv_room     = 0;  // zone_kv_room_for_compute, already net of the KV pending
    const zone_hold_rung_request * rungs       = nullptr;
    size_t                         n_rungs     = 0;
    zone_hold_plan_fn              plan_of     = nullptr;
    void *                         plan_ctx    = nullptr;
    size_t                         ring_bytes  = 0;
    uint32_t                       compute_room_n_ubatch          = 0;
    size_t                         compute_room_bytes             = 0;
    uint32_t                       compute_room_measured_n_ubatch = 0;
    // The rung whose own compute buffer the hold kept outside the arena, 0 for none: the hold epoch's rung (the asked
    // rung when the owner has no epoch), set when the epoch's spill counters show a request held outside the arena.
    // The zone did not serve that rung's buffer, so the room is not credited there. Every other rung keeps the credit
    // the plan gives it.
    uint32_t                       held_out_n_ubatch              = 0;
};

// The worst-case compute-buffer request at `n_ubatch`: the rung's own measured record when it has one (and only
// that, whatever else is recorded); otherwise the largest record scaled linearly to the rung (compute buffers grow
// about linearly with n_ubatch), so a set of records gives one answer whatever order it was made in. 0 when nothing
// is recorded: the demand is then the plan alone, a lower bound.
size_t zone_hold_fit_request(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// Whether the RUNTIME zone was planned to serve the rung's compute buffers beside the hold. Only a rung at or below
// compute_room_n_ubatch is, the rung the zone was sized for. With its own measured request (`own_record`) the rung is
// served when the request is no larger than the room (whole or nothing). Without one it is served only when it is also
// at or below compute_room_measured_n_ubatch: the room is the term measured at that rung and compute buffers grow with
// the micro-batch, so a rung no larger needs no more than the term, while a rung above it (below a placed micro-batch)
// can need more. A measured rung of 0 gives no such credit. A request scaled from another rung is an estimate and does
// not refuse a rung the term covers. Never the rung whose own buffer was held out, never a rung above the room's,
// never n_ubatch 0.
//
// It can over-credit a rung whose compute buffers span several chunks, because the request is the rung's largest
// single buffer (zone_hold_fit_request) while the room is a sum of per-chunk peaks that the other chunks draw on too.
// The bound has the same limit, since it charges one request rather than the rung's chunks. The credit at the
// micro-batch the load measured the term at (placement_plan_compute_room) shares the limit, since its room is the same
// summed term.
bool zone_hold_fit_rung_has_compute_room(const zone_hold_fit_inputs & in,
                                         uint32_t                     n_ubatch,
                                         size_t                       request,
                                         bool                         own_record);

// Whether the rung has a measured request of its own among the records.
bool zone_hold_fit_rung_has_record(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// The raw (outside-arena) demand the hold can cause at the rung: zone_hold_spill_raw_demand over
// zone_hold_spill_bound(plan, the rung's request) and the KV room, plus the ring bytes neither the planned room nor a
// loan covers (saturating). A request the zone was planned to serve (zone_hold_fit_rung_has_compute_room) is never
// held back, since the hold keeps a request out only when the zone's free bytes less the hold are short of it, so
// it adds nothing to the bound. 0 for an unknown n_ubatch.
size_t zone_hold_fit_demand(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// The terms zone_hold_fit_demand is made of at `n_ubatch`, for a refusal to print. `request` is the rung's request
// whether or not the compute room credits it; `request_credited` says the demand left it out. `demand` is the value
// zone_hold_fit_demand returns for the same inputs.
struct zone_hold_fit_terms {
    size_t plan             = 0;
    size_t request          = 0;
    bool   request_credited = false;
    size_t kv_room          = 0;
    size_t ring_uncovered   = 0;
    size_t demand           = 0;
};

zone_hold_fit_terms zone_hold_fit_terms_at(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// Whether the rung fits: zone_hold_spill_bound_fits(free_before, headroom, demand).
bool zone_hold_fit(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// The -ub a refusal names: `n_ubatch` itself when it fits, otherwise the largest power of two (at least 32) not above
// it that zone_hold_fit accepts, over the same inputs. 0 when none does or n_ubatch is unknown. By construction the
// number printed passes the fit, and twice it does not whenever twice it is a rung that was asked (not above
// `n_ubatch`; a non-power-of-two n_ubatch such as 600 names 512 or lower and never asks 1024). It can be under the
// auto-ubatch descent's floor of 64: it is the largest the function accepts, not a rung the descent walks.
uint32_t zone_hold_fit_largest_ub(const zone_hold_fit_inputs & in, uint32_t n_ubatch);

// The cache's ledger of free memory, in two steps so that no driver read after a release is ever needed (the
// driver's credit for a freed buffer lags: 602.7 MB was read where 1097 MB was true). `cold` is the free memory the
// card would show with no outside-arena cache allocation live: the driver's reading plus the bytes the cache holds
// live outside the arena at that moment (taken once per context). `before` is the free memory with `persistent_raw`
// of those still live (everything but the rung's own buffers). Saturating; never below zero.
size_t zone_hold_free_cold(size_t driver_free, size_t raw_live);
size_t zone_hold_free_before(size_t cold, size_t persistent_raw);

// The context shape a plan sizes its per-context scratch for (the oneDNN Graph attention floor).
// At load (`n_ctx_is_runtime` false) the plan's own shape is the load's planning shape, so the shape is the context the
// model opens with (`n_ctx_context`: the one the caller named, or the model's default) and the micro-batch the caller
// named (`n_ubatch_context`), each falling back to the plan's own when 0 (no request reached the load, or no
// micro-batch was named). At a context transaction the plan's own shape is the context's. The micro-batch never exceeds
// the context.
struct zone_context_shape {
    uint32_t n_ctx    = 0;
    uint32_t n_ubatch = 0;
};

zone_context_shape zone_plan_context_shape(bool     n_ctx_is_runtime,
                                           uint32_t plan_n_ctx,
                                           uint32_t n_ctx_context,
                                           uint32_t plan_n_ubatch,
                                           uint32_t n_ubatch_context);

// The planning micro-batch a plan is built at: the envelope's when the caller's envelope names one
// (`envelope_n_ubatch` != 0), the model's (`n_ubatch`) otherwise. The plan builders take their planning shape from it,
// and zone_plan_context_shape_for_envelope() below its default micro-batch.
uint32_t zone_planning_n_ubatch(uint32_t envelope_n_ubatch, uint32_t n_ubatch);

// zone_plan_context_shape() over the planner's own inputs, before a plan exists: the planning context `n_ctx`, and the
// planning micro-batch zone_planning_n_ubatch() gives. A shape published before the plan is built is then the shape the
// plan itself sizes for.
zone_context_shape zone_plan_context_shape_for_envelope(bool     n_ctx_is_runtime,
                                                        uint32_t n_ctx,
                                                        uint32_t n_ctx_context,
                                                        uint32_t envelope_n_ubatch,
                                                        uint32_t n_ubatch,
                                                        uint32_t n_ubatch_context);

// The oneDNN Graph attention scratch the ONEDNN zone holds: the modeled peak of one execute,
// max(n_head_ctx_max * n_ctx, n_head_swa_max * min(n_ctx, n_swa + n_ubatch)) * n_ubatch f32 elements, times 3/2,
// bounded by `direct_cap` (the dispatcher splits an execute to half the cap, so a full chunk and the last chunk of a
// split execute fit under it together; when one query row alone exceeds half the cap the chunks are one row each and
// can hold more), and at least 64 MiB. `direct_cap` 0 is no cap known: the formula.
// A sliding-window head sees n_swa + n_ubatch keys, not n_swa: the first query of the micro-batch looks n_swa keys
// back and the last one n_ubatch further along. The two head classes are never outstanding together, so the peak is
// the larger class, not their sum. The measurements the formula was fit to are with its caller in unified-cache.cpp.
size_t zone_onednn_graph_scratch_floor_bytes(uint32_t n_head_ctx_max,
                                             uint32_t n_head_swa_max,
                                             uint32_t n_swa,
                                             uint32_t n_ubatch,
                                             uint32_t n_ctx,
                                             size_t   direct_cap);

// The part of a context's oneDNN Graph scratch the ONEDNN zone's Graph room cannot hold: served outside the arena.
size_t zone_onednn_graph_uncovered_bytes(size_t demand, size_t graph_room);

// The largest power of two (at least 32, not above n_ubatch) whose Graph scratch fits: either the zone's Graph room
// holds all of it (nothing drawn outside the arena, so `free_outside`, `headroom` and `hold_spill` do not count; the
// hold check judges its own spill), or the part above the room plus the hold's worst-case spill leaves
// `free_outside` at least `headroom`. n_ubatch itself when it fits; 0 when no rung does. A card already under the
// headroom still gets the largest rung inside the room.
uint32_t zone_onednn_graph_fit_largest_ub(uint32_t n_head_ctx_max,
                                          uint32_t n_head_swa_max,
                                          uint32_t n_swa,
                                          uint32_t n_ubatch,
                                          uint32_t n_ctx,
                                          size_t   direct_cap,
                                          size_t   graph_room,
                                          size_t   free_outside,
                                          size_t   headroom,
                                          size_t   hold_spill);

// llama.cpp-kpjw (r7 I3: identity by ORIGIN, not by timing): what stays live without the rung is every raw byte the
// cache holds except the rung's OWN scheduler compute buffers (rows registered by a request flagged
// scheduler_compute), and only when the rung's buffers are live (the realized check). A raw byte allocated after an
// epoch began that is not one of those (the recurrent state, made after a pinned -ub's one publish) is persistent
// however late it came; a transaction (no live rung) counts every held raw byte. `compute_live` is clamped to
// `raw_held`.
size_t zone_hold_persistent_raw(size_t raw_held, size_t compute_live, bool rung_live);

// llama.cpp-kpjw (r7 I2): the baseline `cold` reading of a window (the span between two publishes). The first reading
// of a window stands; each later one can only RAISE it: the driver's credit for a freed buffer lags, and a lag only
// ever lowers a reading, so the maximum is the reading with the least lag. A new window (a publish, a quiescent
// point) forgets the previous one: another tenant may have arrived since.
size_t zone_hold_cold_update(bool have_baseline, size_t baseline, size_t candidate);

// llama.cpp-kpjw (r7 I3): the KV room the fit judges with. A rung that is live is judged with the room its own epoch
// began with (the rung's own KV-zone placements have used the zone since); any other asker, and a live rung with no
// epoch yet, reads the zone as it is now.
size_t zone_hold_pick_kv_room(bool rung_live, bool have_epoch, size_t epoch_kv_room, size_t live_kv_room);

// llama.cpp-kpjw (r7 I1): the demand the non-FA headroom check compares with the card: the non-FA attention scratch
// plus the hold's worst-case spill (zone_hold_fit_demand). Saturating, so a wrapped sum never reads as a small demand.
size_t zone_hold_nonfa_demand(size_t nonfa_scratch, size_t hold_spill);

// Whether a RUNTIME-zone request goes to the KV zone instead of the zone / raw device memory: only a request the
// caller marked as a compute buffer (`compute_spill_flag`), spill-capable (not `forbid_spill`), that the RUNTIME zone
// will not serve (`zone_misses`: held back by the hold, or larger than every free piece of the zone), and only when the
// KV zone can hold it whole. Any other request class keeps the pre-existing path unchanged.
bool zone_runtime_spill_prefers_kv_zone(bool   compute_spill_flag,
                                        bool   runtime_zone,
                                        bool   forbid_spill,
                                        bool   zone_misses,
                                        size_t kv_zone_free,
                                        size_t alloc_size);

// Whether a multi-row MUL_MAT draws a given planned scratch (the Q8_1 src1 buffer, the f16 dequant buffers),
// from the two answers the dispatch can give. `primary_*` is the router's first decision; when it picks the
// unified kernel the dispatch can still decline at run time and re-select a legacy kernel, which is
// `fallback_*`. A node the unified kernel serves draws neither buffer; a node it declines draws what the
// legacy kernel draws. One function for both buffers: two predicates for one fact eventually disagree.
bool zone_route_draws_scratch(bool decision_valid,
                              bool primary_is_unified,
                              bool primary_draws,
                              bool fallback_valid,
                              bool fallback_draws);

// llama.cpp-p6i0: the RUNTIME-zone bytes a scheduler compute buffer measured as `chunk_bytes[0..n_chunks)` takes.
// Each gallocr chunk is one backend buffer and so one allocation in the zone, which occupies
// tlsf_allocator::round_request(chunk, alignment) -- the zone allocator's own rule, read from it, not restated. A zero
// chunk allocates nothing (ggml_backend_buft_alloc_buffer answers a size-0 request without the backend). No headroom
// is added. False, with *out untouched, when the sum or a rounding would wrap: never a smaller term.
bool zone_compute_term_bytes(const uint64_t * chunk_bytes, size_t n_chunks, size_t alignment, size_t * out);

// The micro-batch the planned compute term was measured at, as the loads on a device record it, one store per
// inventory intake (a load's early plan and late intake carry the same inventory, and at its late intake the load's
// own term is live and the record already holds its value, so the repeat store keeps an equal value and changes
// nothing): the hold-spill fit reads it to place its compute room, and zone_hold_fit_rung_has_compute_room decides
// which rungs that room credits. The first load's value stands while later loads agree. A load that names a different
// one while another load still holds a compute term on the device turns the record off
// (k_zone_compute_term_n_ubatch_disagreed), because a credit at a shape the live term was not measured at is the
// defect the record prevents. When no load holds a term (`term_live` false: the merged term is 0 bytes), the earlier
// loads are gone and the new load's value replaces the record, even one turned off, so loads made one after another
// at different micro-batches each get their own credit. A load's early plan is taken in before its own term is
// reserved, so `term_live` there names only earlier loads. A load naming 0, or naming the mark itself, changes
// nothing, so the mark only ever means two live loads really disagreed and the WARN that reports it names two values
// loads did plan. A micro-batch left behind after every load is gone is harmless: the term merges to 0 bytes, and a
// 0-byte room credits nothing. So a disagreement only removes the credit, never grants one, for every term on the
// device: a load's measure can reserve a term on a device only after that device took in the load's inventory, since
// the load's stage runs the intake on every SYCL device.
constexpr uint32_t k_zone_compute_term_n_ubatch_disagreed = UINT32_MAX;

inline uint32_t zone_compute_term_n_ubatch_store(uint32_t stored, uint32_t n_ubatch, bool term_live) {
    if (n_ubatch == 0 || n_ubatch == k_zone_compute_term_n_ubatch_disagreed) {
        return stored;
    }
    if (!term_live) {
        return n_ubatch;
    }
    if (stored == k_zone_compute_term_n_ubatch_disagreed) {
        return stored;
    }
    return stored == 0 || stored == n_ubatch ? n_ubatch : k_zone_compute_term_n_ubatch_disagreed;
}

// Whether a store moved the record from `before` to `after` by turning it off: the one store the setter WARNs on. A
// record already off that stays off does not turn off again, so a later disagreeing load does not repeat the WARN.
inline bool zone_compute_term_n_ubatch_turns_off(uint32_t before, uint32_t after) {
    return before != k_zone_compute_term_n_ubatch_disagreed && after == k_zone_compute_term_n_ubatch_disagreed;
}

// The micro-batch a record names: 0 for none, and for one that disagreement turned off.
inline uint32_t zone_compute_term_n_ubatch_read(uint32_t stored) {
    return stored == k_zone_compute_term_n_ubatch_disagreed ? 0 : stored;
}

// ---------------------------------------------------------------------------
// Mispredict accounting
// ---------------------------------------------------------------------------
//
// A zone sized from a path predicate grows on demand rather than failing when
// the predicate under-estimates. That makes a wrong predicate survivable; it
// also makes it invisible. Without a counter, a predicate that mispredicts on
// some future model degrades silently into "grow every time" — slower than the
// over-provision this sizing removed, and indistinguishable from an unrelated
// regression. These counters are this unit's own regression detector.
//
// ONLY a genuine sizing miss belongs here. The growth path in
// reserve_onednn_scratch is reached by two causes that must not be conflated:
// a request larger than the planned zone (a predicate defect — record it) and
// a sub-allocation that failed while the zone was large enough (allocator
// fragmentation — do NOT record it, the predicate was right).
//
// Since llama.cpp-ndn9 the second cause has a second source, and it is NOT
// fragmentation: the superseded reservation's bytes are released behind a
// barrier rather than immediately, so a growth step transiently occupies
// old+new. Still not a predicate defect, so it stays out of the under-estimate
// counter — but it does mean the ONEDNN zone wants headroom for one superseded
// reservation above the largest single one, and that a run can report
// zone-large-enough sub-allocation failures without the zone being fragmented
// at all.
//
// The state is process-global and is reached from the multi-threaded SYCL
// backend, so every entry point below takes a mutex.
void   zone_sizing_record_underestimate(const char * path, size_t requested_bytes, size_t planned_bytes);
size_t zone_sizing_underestimate_count(const char * path);
size_t zone_sizing_max_underestimate_bytes(const char * path);

// Records that a path consulted its planned zone, whether or not the zone was
// big enough. This is what separates "the path was never entered" from "the
// path was entered and never under-estimated": both leave the under-estimate
// counter at zero and they mean opposite things. Concretely, a GPT-OSS run
// never enters reserve_onednn_scratch at all (its MoE work goes through a
// separate PP-MoE oneDNN ring), so a zero under-estimate count on that model
// is not evidence that the oneDNN predicate is correct — it is evidence that
// nothing tested it. Observations alone are not a defect and never break the
// summary's silence.
void   zone_sizing_record_observation(const char * path);
// The batched form, for a caller that already counts its own uses: one mutex take for `count` observations.
void   zone_sizing_record_observations(const char * path, size_t count);
size_t zone_sizing_observation_count(const char * path);

void zone_sizing_reset_underestimates();

// Reports every path with a non-zero under-estimate count. Returns true when
// anything was reported. NOTHING is emitted, and false is returned, when all
// counters are zero: a clean run must stay silent or the warning stops meaning
// anything. The return value is what makes that property testable host-only.
bool zone_sizing_log_underestimate_summary();

// ---------------------------------------------------------------------------
// Classifier collapse
// ---------------------------------------------------------------------------
//
// The descriptors above are copied out of the backend's own tensor inventory
// by an adapter this TU cannot see and cannot unit-test. If that adapter ever
// stopped carrying `type` / `ne` / `has_shape` — someone "simplifies" it, or a
// new call site writes its own loop copying only name and size — then every
// tensor keys uniquely, no group clears the threshold, and every path-scoped
// maximum stops narrowing anything. The zones revert to the global-max sizing
// this unit exists to remove, and NOTHING notices: the maxima stay internally
// consistent, so every existing assert, both correctness gates and the unit
// tests all keep passing while the plan reclaims nothing.
//
// The under-estimate counters above cannot catch it either — a collapse makes
// zones LARGER, so no request ever exceeds one. Hence a separate signal.
enum class zone_collapse_signal {
    NONE,          // at least one path-scoped maximum strictly narrowed
    NO_FAMILY,     // no group cleared the threshold: every scoped maximum is 0
    NO_NARROWING,  // every scoped maximum equals any_tensor: grouping is degenerate
};

// An inventory smaller than this cannot be expected to contain a per-layer
// family, so its lack of one is not evidence of anything. Four times the
// per-layer threshold: both reference models are an order of magnitude above
// it (GPT-OSS 459 tensors, Mistral 291), so a healthy run never approaches it.
constexpr size_t k_zone_collapse_min_inventory = 4 * k_zone_per_layer_min_group;

zone_collapse_signal zone_detect_collapse(const std::vector<zone_tensor_desc> & inventory,
                                          const path_scoped_maxima &            maxima);

// Emits one warning naming the likely cause when zone_detect_collapse fires,
// and nothing otherwise. Deliberately a warning and NOT an assert: a model
// that genuinely consists of singletons is legitimate, and so is one whose
// largest tensor is itself a per-layer weight.
void zone_sizing_warn_if_collapsed(const std::vector<zone_tensor_desc> & inventory, const path_scoped_maxima & maxima);

}  // namespace ggml_sycl

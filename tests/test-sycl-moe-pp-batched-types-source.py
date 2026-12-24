#!/usr/bin/env python3
"""Source gate for the type-keyed batched MoE prompt executor (llama.cpp-348c).

The batched oneDNN prompt executor (the try_pp_onednn_f16_batched lambda in ggml_sycl_mul_mat_id) used to
take MXFP4 experts only. Its f16 arm now admits a (type, layout) pair when a kernel decodes one expert of that
materialized layout to f16: every quantized type with an AOS dequant-to-f16 kernel except the two that only their
direct kernel may run on a device, and SOA too for the types the planner materializes SOA that have a per-expert SOA
dequant. These claims pin that shape:

  (a) one support table: the claim predicate and the lambda's candidate gate both ask
      ggml_sycl_moe_pp_batched_takes_layout(), which asks moe_pp_batched_supports_layout() in moe-mmvq-tables.hpp,
      and neither tests GGML_TYPE_MXFP4 itself;
  (b) the f16 table lists each required type on AOS, Q4_0, Q8_0, Q4_K and Q6_K on AOS and SOA, MXFP4 on SOA only,
      NVFP4 on AOS only, never Q1_0, its non-MXFP4 types and REQUIRED_AOS are one set (a type added to the table
      without a pin is red), and every type it lists has a case in convert.cpp's
      ggml_get_to_fp16_sycl_for_layout; that case decodes SOA with a reorder kernel for Q4_0, Q4_K and Q6_K, and
      since it answers Q8_0 with the AOS kernel for every layout, the lambda takes Q8_0 SOA to
      dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor and never asks it; the WOQ table is MXFP4 on SOA and XMX_TILED and
      NVFP4 on AOS, one row per type;
  (c) the Q4_K device-weight CPU fallback (a D2H copy per dispatch) does not fire for a prompt the executor claims,
      and the mechanism is precedence, not a term on the fallback: a claimed prompt drops the planner's prompt route
      (planner_needs_prompt_route), so an all-local claimed prompt never enters the hybrid world where the fallback
      lives, and the fallback itself stays exactly Q4_K for the hybrid ops the executor never runs;
  (d) decode keeps its ne12 == 1 / ids->ne[1] > 1 terms: the hybrid-with-plan disjunct, the two claim call sites
      and the lambda's single-token refusal;
  (e) one refusal enum with a name for every cause, ending in COUNT, which the per-(device, cause) latch
      static_asserts fits its 32-bit mask and refuses at or past; every refusal in the lambda names one; one WARN line
      per (device, cause), printed by one helper that the GEMM-stage failure uses too, so every refusal reads
      "[PP-MOE] refused". A cause reached after the claim steered the op past the MMVQ probes
      (moe_pp_batched_refusal_after_claim, exactly POST_CLAIM) prints at default verbosity; a precheck cause prints
      only under GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE;
  (f) one [PP-MOE] INFO line per (device, type, layout), naming the type, layout, experts per dispatch and the
      planned slot;
  (g) the MXFP4 profiler label strings are byte-identical and keep their counts, the non-MXFP4 labels are moe.pp.*,
      and the MXFP4 dispatch-record profile stays MXFP4-only; NVFP4's WOQ GEMM and repack keep their one label each
      (nvfp4.pp.gemm.execute in gemm.hpp, nvfp4.pp.repack.nk in convert.cpp);
  (h) the capability query admits a prompt-phase op the executor takes only after the MMVQ check (so no type that
      has an MMVQ-ID kernel changes kernel), and MUL_MAT_ID admission takes a type with no MMVQ-ID kernel only for
      a prompt the executor claims, which is only a layer whose every expert is planned on this device: the claim's
      planned-layout lookup refuses a layer with a host or other-device expert, so a hybrid layer is never admitted;
  (i) the f16 arm runs in the weight slot the inventory planned, never a wider one: the backend keeps the planned
      slot size as the inventory gave it (no plan-time widening, which displaced routed experts with no cost
      decision; a ring the drop decision keeps is put back once, from a snapshot of the slot itself), the planner
      site that publishes the ring's sizes computes no expert-count or f16 formula of its own
      (the expert counts reach it only through the row-scaled slots' shared sizer and that sizer's refusal warning)
      and hands the unified cache the inventory's slot, the arm asks the admission for one f16 expert, and it groups
      the active experts by what the slot it claimed holds;
  (j) one opt-out knob, GGML_SYCL_MOE_PP_F16_BATCHED_AOS, spelled once, read once, consulted by the support helper,
      dropping every non-MXFP4 entry (SOA ones included), so it leaves exactly the MXFP4 executor, registered in
      sycl_env_settings[] so the non-default report names it, and catalogued;
  (k) the claim takes a planned layout only where the cache holds one entry per expert at it: the claim predicate
      reads device-buffer storage from the weight's own buffer and asks moe_pp_batched_has_expert_entries, which
      declines exactly a non-AOS layout in a device buffer (GGML_SYCL_WEIGHTS_EVICTABLE=0 reorders such a tensor
      into one block over every expert) and never MXFP4, whose route is unchanged;
  (l) GGML_SYCL_MOE_PP_ONEDNN_F16 is read once, by a common.hpp accessor, and the executor's support helper asks it,
      so with it at 0 the claim takes nothing the executor would then decline, and the executor names the knob as
      route-off rather than as a candidate miss; the catalog has its row;
  (m) the f16 arm's groups alternate between the slot's two halves and chain through events: before a group
      dequantizes into a half, the stream waits, on the device, for the GEMMs that last read that half, every GEMM
      is recorded as a reader of its half, the dequant and the GEMM address the same half, and the lambda holds no
      host wait outside the debugging compare arm's CPU readback (GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_COMPARE).
      When the slot holds every active expert (one group), a windowed op's phases each dequantize into their own
      region and are given no wait on an earlier phase's GEMMs: one pure predicate in moe-mmvq-tables.hpp
      (moe_pp_batched_phases_reuse_buffers, true unless there is exactly one group) decides both the phase's offset
      (moe_pp_batched_phase_weight_offset) and whether the wait is submitted, the executor asks it and never
      re-derives it, and the phase's region is asserted to lie in the claimed slot; the route log's weight figure
      asks the same predicate, so it reports the regions the phases really used;
  (n) the dequant profiler label's name comes from a table built once per type, never from a string the dispatch
      builds;
  (o) every type the f16 table takes runs in the device test (test-moe-pp-batched-dequant.cpp's k_types), or is named
      in UNTESTED_ON_DEVICE with its reason, and never both; the untested ones are exactly the table's types that
      ggml_quantize_requires_imatrix names, since the fixture quantizes with no importance matrix;
  (p) the device test counts each case's own lines (a [PP-MOE] line in the type's first case only, once per run, and
      a success line per case), and its cases fit the backend's per-process cap on the success line, whose value
      the test copies;
  (q) one debugging knob, GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX, caps the experts in one f16 group: spelled once,
      read once into a static, registered in sycl_env_settings[] with the report's integer set from the accessor,
      and catalogued; the success line names the group count, experts per group and buffers. The device test runs
      its cases at the slot's own grouping and requires at least three groups in each; it also runs one Q4_0 case at
      each cap in k_group_caps (1 and 3), each in a child process because the knob is read once per process, and
      requires exactly the groups that cap gives, that many experts per group, and both halves. A failing child fails
      the run: the child exits 1 when its case fails, the parent counts any child that does not exit 0, and it
      counts that as a failed case;
  (r) a GEMM stage that fails partway drains before it lets go: it barriers on the GEMM events it already submitted
      (a plain barrier, after the dequants, when there are none), holds every expert's lease until that barrier,
      and only then finishes or releases its scratch claim, whose release marker follows the barrier in queue order.
      The oneDNN primitive is not ordered with the queue (llama.cpp-dboi), so without the barrier a GEMM still
      running could write the slot after the next dispatch claims it. The executor's lease hold holds the leases,
      with `_or_keep`, for this path and for both success branches (retain_expert_leases_until forwards to its
      hold_until), and its drain is the one drain (drain_submitted_phases forwards to it), for this path, for a
      deferred expert the phase loop declines, and for an exception that unwinds the executor.
  (s) one type question for a host-staged weight (llama.cpp-3460): moe_pp_batched_takes_staged_type in
      moe-mmvq-tables.hpp is exactly an MMVQ-ID kernel (moe_mmvq_admission_supports_type) and an f16 row at AOS. The
      immutable host recipe (moe_type_has_immutable_host_recipe: Q1_0, NVFP4) is not asked, since 2026-11-30 (Task
      29c); Q1_0 has no f16 row. The staged claim asks it through ggml_sycl_moe_pp_batched_claims_staged_type, which
      is exactly it beside the runtime knobs (ggml_sycl_moe_pp_batched_takes_layout at AOS), and the cost model's
      device-rate seed (moe_exec_dev_gflops_seed) asks it before it seeds any type but the WOQ arm's MXFP4 and NVFP4;
      none of them asks either table term itself. So no type is seeded at the executor's rate while the claim refuses
      it, and (h) holds for the staged claim too: it never takes a type with no MMVQ-ID kernel, so such a type is
      never admitted on a hybrid layer.
  (t) the ring is planned only for a model with an expert a ring consumer runs. moe_pp_onednn_ring_serves_type in
      moe-mmvq-tables.hpp is exactly the WOQ and f16 tables over every layout, and asks no runtime knob. The publish
      helper, after it takes the inventory's ring and before it sizes and publishes it, plans no ring (weight slot and
      depth 0) when ggml_sycl_inventory_ring_has_consumer finds no gate, up or down expert (moe_classify_tensor, the
      names the loader sizes the ring from) of a type that predicate serves. The consumer asks no knob predicate, so the
      ring a load plans never follows a runtime knob. A model whose experts are only Q1_0 (the MMID direct route) or
      BF16 (the BF16 direct route) plans none, so its RUNTIME zone carries no ring nobody would use.
  (u) the WOQ arm a dispatch runs is one header question: moe_pp_batched_woq_arm_runs (moe-mmvq-tables.hpp) is the
      type's WOQ row under GGML_SYCL_MOE_PP_WOQ and, for NVFP4, its own switch, and the executor's pp_woq_arm is that
      call alone, its NVFP4 term asked of ggml_sycl_moe_stream_nvfp4_woq, which the window ring's sizing reads too
      (Inkling Task 29e (llama.cpp-bkc8)). The claim does not move with it: moe_pp_batched_supports_layout takes the
      WOQ row for MXFP4 only, so NVFP4 is claimed through its f16 row under the AOS knob whichever arm then runs it.
      NVFP4's switch (ggml_sycl_moe_pp_woq_nvfp4_enabled) reads GGML_SYCL_MOE_PP_WOQ_NVFP4 once, asks the oneDNN
      version (DnnlGemmWrapper::woq_nvfp4_library_ok) and WARNs when the version alone turns the arm off; it is defined
      under #if GGML_SYCL_DNNL, as the wrapper is, and catalogued. Its repack and its GEMM each run under pp_woq_nvfp4
      and take the dense planes from moe_pp_woq_nvfp4_dense_planes, asked once; the MXFP4 WOQ GEMM stays under
      pp_woq_arm.
      The NVFP4 GEMM's operands are pinned whole and in order (each group's planes lo nibble planes and lo scale planes
      in), its first scale plane sits at the dense layout's scale_offset_bytes, and the repack writes from the same two
      bases. After the helper fills the planes the admission asserts that they are its own per-expert sizes and end
      inside the slots it asked for; the header names NVFP4's block and scale group itself (it cannot see
      ggml-common.h), counts with those names, and the admission static_asserts them equal to QK_NVFP4 and QK_NVFP4_SUB.
  (v) the device test checks the arm it is told, not the arm the environment gives. --arm woq|f16 names the arm
      NVFP4's cases must run (expect_woq_arm reads only that), main compares it with GGML_SYCL_MOE_PP_WOQ and
      GGML_SYCL_MOE_PP_WOQ_NVFP4, read as the backend reads them, before the backend is touched and fails the run when
      they disagree, and a child case runs with its parent's --arm. CMakeLists.txt registers the binary twice: --arm
      woq, and --types nvfp4 --arm f16 with GGML_SYCL_MOE_PP_WOQ_NVFP4=0; both carry the model label, which keeps a
      test that loads a planned model onto a card out of the unattended sweep. The hot-expert cases require the
      executor trace to name at least two GEMM groups (gemm_groups=), so the WOQ GEMM's offsets past expert 0 run;
  (w) dispatch-time claim (plan == nullptr) requires a planned PP MoE ring on the device (both planned weight slot
      bytes > 0 and planned ring depth > 0), so an unringed device stays on MMVQ-ID / hybrid instead of being
      claimed and immediately declining with SCRATCH_UNPLANNED, while planning-time calls (plan != nullptr) keep
      reading the plan's own ring decision with no bootstrap circularity.

Comments are stripped and whitespace is squeezed before matching, so a comment cannot satisfy a probe and the
probes are written with single spaces. Every claim has at least one mutant below that must turn it red.
"""
import functools
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sycl_gate import cmake_strip  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SYCL_DIR = ROOT / "ggml" / "src" / "ggml-sycl"
FILES = {
    "cmake": SYCL_DIR / "CMakeLists.txt",
    "sycl": SYCL_DIR / "ggml-sycl.cpp",
    "tables": SYCL_DIR / "moe-mmvq-tables.hpp",
    "cost": SYCL_DIR / "moe-exec-cost.hpp",
    "convert": SYCL_DIR / "convert.cpp",
    "convert_h": SYCL_DIR / "convert.hpp",
    "gemm": SYCL_DIR / "gemm.hpp",
    "common": SYCL_DIR / "common.hpp",
    "layer_plan": SYCL_DIR / "moe-layer-plan.hpp",
    "catalog": ROOT / "docs" / "backend" / "sycl-env-vars.md",
    "device_test": SYCL_DIR / "tests" / "test-moe-pp-batched-dequant.cpp",
    "ggml_c": ROOT / "ggml" / "src" / "ggml.c",
}

# Every quantized type ggml_get_to_fp16_sycl_for_layout decodes on AOS, except MXFP4 (its own SOA arm) and Q1_0
# (FORBIDDEN below). NVFP4 is last: Inkling 2 Mini's prompt experts that are all on the device. The first thirteen are
# the brief's list and the Qwen3.8 GSQ-RCO census (see the memory "a GGUF file name is not its expert quant type"); the
# last seven complete the f16 arm's rule in moe-mmvq-tables.hpp, that every type the converter decodes is admitted but
# the three above (llama.cpp-348c).
REQUIRED_AOS = [
    "GGML_TYPE_Q4_0", "GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K", "GGML_TYPE_IQ3_XXS",
    "GGML_TYPE_IQ3_S", "GGML_TYPE_IQ4_XS", "GGML_TYPE_IQ4_NL", "GGML_TYPE_Q2_0", "GGML_TYPE_IQ2_S",
    "GGML_TYPE_IQ2_XS", "GGML_TYPE_IQ2_XXS", "GGML_TYPE_Q4_1", "GGML_TYPE_Q5_0", "GGML_TYPE_Q5_1", "GGML_TYPE_Q2_K",
    "GGML_TYPE_Q3_K", "GGML_TYPE_IQ1_S", "GGML_TYPE_IQ1_M", "GGML_TYPE_NVFP4",
]
# The types the planner may materialize SOA that have a per-expert SOA dequant to f16 (the B50 loads Q8_0 and Q6_K
# experts SOA; the device test's RED run refused both).
REQUIRED_SOA = ["GGML_TYPE_Q4_0", "GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q6_K"]
AOS_SOA_EXPR = "layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA"
# Q1_0 runs on a device through its MMVQ id kernel, and the table lists it only once test-moe-pp-batched-dequant
# runs it against the CPU; float experts are not a dequant case.
FORBIDDEN = ["GGML_TYPE_Q1_0", "GGML_TYPE_F16", "GGML_TYPE_F32", "GGML_TYPE_BF16"]
AOS_EXPR = "layout == GGML_LAYOUT_AOS"
KNOB = "GGML_SYCL_MOE_PP_F16_BATCHED_AOS"
KNOB_CONST = "GGML_SYCL_MOE_PP_F16_BATCHED_AOS_ENV"
F16_KNOB = "GGML_SYCL_MOE_PP_ONEDNN_F16"
# The refusal causes the batched executor reaches only after the claim has steered the op past the MMVQ probes and
# the fused routes: a decline there loses the fast path, so it is reported at default verbosity. The others are
# prechecks (the op was never this executor's, or there is nothing to run), plus SCRATCH_UNPLANNED, whose admission
# refusal already warns at default verbosity with the sizes, once per process.
POST_CLAIM = [
    "EXPERT_NOT_LOCAL", "EXPERT_LAYOUT", "XMX_TILE_CAPS", "F16_TILED", "NO_DEQUANT", "SCRATCH_SIZE", "SCRATCH_CACHE",
    "SCRATCH_RESERVE", "SCRATCH_SLOT", "SCRATCH_SLOT_SIZE", "PACKED_ROW_STAGING", "GEMM",
]
# A decline after the dispatch took a staged ring slot, or on a weight the ring staged in full for this executor, is
# printed whatever its cause (llama.cpp-3460): its staged experts then run on the CPU path.
WARN_CONDITION = ("(pp_f16_batched_trace || moe_pp_batched_refusal_after_claim(refusal) || pp_staged_experts > 0 || "
                  "pp_onednn_batched_claims_staged_layer) && "
                  "ggml_sycl_moe_pp_batched_refusal_first(ctx.device, refusal)")
# Types the f16 table takes that the device test does not run, each with its reason. The fixture quantizes its
# weights with no importance matrix, so these three are the whole list.
GROUP_KNOB = "GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX"
GROUP_KNOB_CONST = "GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX_ENV"
# The f16 arm's phase loop, from its head to the barrier on every GEMM event that ends it.
PHASE_LOOP_HEAD = "for (size_t p = 0; p < phases.size() && !gemm_declined; ++p) {"
PHASE_LOOP_END = "stream->ext_oneapi_submit_barrier(gemm_events);"
# A phase's region of the f16 slot and its wait on the readers of its buffer, both decided by the header's predicate.
REUSE_FN = "moe_pp_batched_phases_reuse_buffers"
REUSE_BODY = "{ return groups.groups != 1; }"
OFFSET_FN = "moe_pp_batched_phase_weight_offset"
OFFSET_BODY = ("return moe_pp_batched_phases_reuse_buffers(groups) ? phase_buffer * half_elems : "
               "phase_begin * weight_elems;")
PHASE_OFFSET = ("const size_t phase_offset = "
                "moe_pp_batched_phase_weight_offset(f16_groups, phase.begin, phase.buffer, half_elems, weight_elems); "
                "sycl::half * phase_weights = batched_weights + phase_offset;")
PHASE_BOUND = ("GGML_ASSERT(pp_woq_arm || (phase_offset + (phase.end - phase.begin) * weight_elems) * "
               "sizeof(sycl::half) <= reserved.weight_size);")
# The route log's weight figure: NVFP4's dense planes, MXFP4's slots, the f16 arm's buffers when its phases reuse
# them, else every active expert's region.
WEIGHT_USED = ("const size_t f16_used_elems = moe_pp_batched_phases_reuse_buffers(f16_groups) ? "
               "phase_buffers * half_elems : active_count * weight_elems; "
               "const size_t weight_used_bytes = pp_woq_nvfp4 ? nvfp4_planes.used_bytes : pp_woq_arm ? weight_bytes : "
               "f16_used_elems * sizeof(sycl::half);")
PHASE_WAIT = ("if (moe_pp_batched_phases_reuse_buffers(f16_groups) && !half_readers[phase.buffer].empty()) { "
              "stream->ext_oneapi_submit_barrier(half_readers[phase.buffer]); half_readers[phase.buffer].clear(); }")
# The debugging compare arm (GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_COMPARE), the one block in the lambda that may wait on
# the host: it copies the result back and checks it on the CPU.
COMPARE_HEAD = "if (batched_compare && !active_experts.empty()) {"
# A host wait, spelled as the stream-enqueue gate spells it.
ANY_WAIT_RE = re.compile(r"\bwait\s*\(|\bwait_and_throw\s*\(")
# The planner site: the inventory's ring sizes become the unified cache's planned scratch, in the one publish helper the
# stage and the plan dry run both call (llama.cpp-4zup), and the stage keeps what the helper published as its globals.
PUBLISH_FN = "ggml_sycl_inventory_publish_planner_inputs"
PLAN_SITE_HEAD = "in.pp_moe_onednn_weight_slot_bytes = inventory->pp_moe_onednn_weight_slot_bytes;"
PLAN_SITE_CALL = "unified_cache_set_planned_pp_moe_onednn_scratch( device, in.pp_moe_onednn_weight_slot_bytes,"
STAGE_PUBLISH = ("const ggml_sycl_inventory_planner_inputs published = "
                 "ggml_sycl_inventory_publish_planner_inputs(ctx->device, inventory);")
STAGE_KEEPS = "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = published.pp_moe_onednn_weight_slot_bytes;"
# A ring the drop decision keeps is published again as the plan made with it found it (ggml_sycl_stage_ring_published):
# the snapshot reads the global itself before the drop publishes no ring, and the put-back writes that value back.
RING_PUBLISHED_STRUCT = "struct ggml_sycl_stage_ring_published {"
RING_SNAPSHOT_SLOT = "published.inventory_weight_slot_bytes = g_tensor_inventory_pp_moe_onednn_weight_slot_bytes;"
RING_PUT_BACK_SLOT = "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = inventory_weight_slot_bytes;"
# The device test's capped cases: one Q4_0 case per cap, each in its own process.
GROUP_CAPS = "constexpr int k_group_caps[] = { 1, 3 };"
GROUP_EXACT = "groups != want_groups || group_experts != size_t(group_cap) || buffers != 2"
# The GEMM stage's failure path: its head, the drain helper, which forwards to the lease hold's drain, and that drain:
# the barrier on the GEMMs already submitted, the leases held to it, and the scratch claim's release.
FAIL_HEAD = "auto gemm_stage_failed = [&](const char * what) -> bool {"
DRAIN_HEAD = "auto drain_submitted_phases = [&]() {"
DRAIN_CALL = "drain_submitted_phases(); if (tiled_claimed_op) {"
HOLD_DRAIN_HEAD = "void drain() {"
FAIL_BARRIER = ("const sycl::event drained = gemm_events.empty() ? queue.ext_oneapi_submit_barrier() : "
                "queue.ext_oneapi_submit_barrier(gemm_events);")
FAIL_RETAIN = "hold_until(drained);"
CLAIM_RELEASE = "claim.finish_or_release();"
LEASE_HELPER = "auto retain_expert_leases_until = [&](const sycl::event & until) {"
HOLD_TAKE_HEAD = "void take_leases() {"
HOLD_UNTIL_HEAD = "void hold_until(const sycl::event & until) {"
STAGED_TYPE = "moe_pp_batched_takes_staged_type"
STAGED_TYPE_BODY = ("{ return moe_mmvq_admission_supports_type(type) && "
                    "moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_AOS); }")
CLAIMS_STAGED_TYPE = "ggml_sycl_moe_pp_batched_claims_staged_type"
CLAIMS_STAGED_TYPE_BODY = ("{ return moe_pp_batched_takes_staged_type(type) && "
                           "ggml_sycl_moe_pp_batched_takes_layout(type, GGML_LAYOUT_AOS); }")
STAGED_CLAIM_HEAD = "planned = plan != nullptr && ggml_sycl_moe_pp_batched_claims_staged_type(weight->type) && "
SEED_GATE = "if (!moe_pp_batched_takes_staged_type(t)) { return MOE_EXEC_DEV_GFLOPS_PER_ROW_SEED; }"
# The WOQ table's rows: MXFP4's repack reads its SOA or XMX_TILED planes, NVFP4's reads its AOS blocks.
WOQ_ROWS = {"GGML_TYPE_MXFP4": ["GGML_LAYOUT_SOA", "GGML_LAYOUT_XMX_TILED"], "GGML_TYPE_NVFP4": ["GGML_LAYOUT_AOS"]}
# Which arm a dispatch runs, asked of the header, and the claim's WOQ branch, which stays MXFP4's alone. NVFP4's term
# is ggml_sycl_moe_stream_nvfp4_woq, the one spelling the window ring's sizing reads too (Inkling Task 29e
# (llama.cpp-bkc8)), asked only for an NVFP4 op.
WOQ_ARM_FN = "moe_pp_batched_woq_arm_runs"
WOQ_ARM_BODY = ("{ return woq_enabled && moe_pp_batched_woq_supports_layout(type, layout) && "
                "(type != GGML_TYPE_NVFP4 || nvfp4_woq_enabled); }")
WOQ_ARM_LINE = ("const bool pp_woq_arm = moe_pp_batched_woq_arm_runs(src0->type, route_layout, pp_woq_enabled, "
                "src0->type == GGML_TYPE_NVFP4 && ggml_sycl_moe_stream_nvfp4_woq());")
WOQ_NVFP4_LINE = "const bool pp_woq_nvfp4 = pp_woq_arm && src0->type == GGML_TYPE_NVFP4;"
WOQ_CLAIM_BRANCH = ("if (woq_enabled && type == GGML_TYPE_MXFP4 && moe_pp_batched_woq_supports_layout(type, layout)) "
                    "{ return true; }")
NVFP4_SWITCH = "ggml_sycl_moe_pp_woq_nvfp4_enabled"
NVFP4_SWITCH_HEAD = "static bool ggml_sycl_moe_pp_woq_nvfp4_enabled() {"
NVFP4_KNOB = "GGML_SYCL_MOE_PP_WOQ_NVFP4"
NVFP4_KNOB_ROW = "| `GGML_SYCL_MOE_PP_WOQ_NVFP4=0` | ON |"
NVFP4_SWITCH_TERMS = ('static const bool enabled', 'std::getenv("GGML_SYCL_MOE_PP_WOQ_NVFP4")',
                      "DnnlGemmWrapper::woq_nvfp4_library_ok()", "GGML_LOG_WARN(", "dnnl_version()")
NVFP4_REPACK = "repack_nvfp4_to_woq_nk_batched("
NVFP4_GEMM = "DnnlGemmWrapper::woq_gemm_batch_nvfp4("
MXFP4_WOQ_GEMM = "DnnlGemmWrapper::woq_gemm_batch_mxfp4("
NVFP4_PLANES = "moe_pp_woq_nvfp4_dense_planes("
# NVFP4's WOQ planes as the executor addresses them: the GEMM's every operand in order (m, n, k, the activations and
# their stride, the group's first nibble plane, its first scale plane, the output and its stride, the batch), the first
# scale plane at the dense layout's offset, and the repack writing both planes from the same two bases.
NVFP4_GEMM_CALL = ("group_event = DnnlGemmWrapper::woq_gemm_batch_nvfp4( ctx, static_cast<int>(group.n_rows), "
                   "static_cast<int>(ne01), static_cast<int>(ne00), act_base(lo), "
                   "DnnlGemmWrapper::to_dt<sycl::half>(), act_stride, "
                   "batched_weight_bytes + lo * nvfp4_planes.nibble_bytes, "
                   "woq_nvfp4_scales + lo * nvfp4_planes.scale_halves, out_base(lo), DnnlGemmWrapper::to_dt<float>(), "
                   "out_stride, static_cast<int>(hi - lo), ctx.stream(), { deps_in });")
NVFP4_SCALES_INIT = ("sycl::half * woq_nvfp4_scales = pp_woq_nvfp4 ? "
                     "reinterpret_cast<sycl::half *>(batched_weight_bytes + nvfp4_planes.scale_offset_bytes) : "
                     "nullptr;")
# The repack writes the range [begin, end) of the dense planes (Inkling Task 29f2 (llama.cpp-8rmg)): every active
# expert up front, or one windowed phase's, each expert at its own plane, as the GEMM reads it.
NVFP4_REPACK_CALL = ("repack_nvfp4_to_woq_nk_batched( repack_srcs.data(), n_slots, "
                     "batched_weight_bytes + begin * nvfp4_planes.nibble_bytes, "
                     "woq_nvfp4_scales + begin * nvfp4_planes.scale_halves, static_cast<int>(ne00), "
                     "static_cast<int>(ne01), ctx.stream(), ctx.device);")
# The admission's checks on the dense planes: the header's block and scale group are ggml-common.h's, its plane sizes
# are the admission's own per-expert sizes, and the planes end inside the slots the admission asked for.
NVFP4_BLOCK_ASSERT = ("static_assert(QK_NVFP4 == moe_pp_woq_nvfp4_block && "
                      "QK_NVFP4_SUB == moe_pp_woq_nvfp4_scale_group,")
NVFP4_SIZES_ASSERT = ("GGML_ASSERT(nvfp4_planes.nibble_bytes == nibble_bytes_per_expert && "
                      "nvfp4_planes.scale_halves * sizeof(sycl::half) == scale_bytes_per_expert);")
NVFP4_USED_ASSERT = "GGML_ASSERT(nvfp4_planes.used_bytes <= weight_bytes);"
NVFP4_HEADER_CONSTS = ("constexpr size_t moe_pp_woq_nvfp4_block = 64;",
                       "constexpr size_t moe_pp_woq_nvfp4_scale_group = 16;")
NVFP4_HELPER_TERMS = ("k % moe_pp_woq_nvfp4_block != 0", "(k / moe_pp_woq_nvfp4_scale_group) * n",
                      "out->scale_offset_bytes = (nibbles + 255) / 256 * 256;")
# The device test's two registrations. Each names the arm NVFP4's cases must run (--arm); the f16 one turns NVFP4's
# switch off in its environment, and the test fails at startup when the flag and the environment disagree. Both load
# a planned model onto a card, so both carry the model label that keeps them out of the unattended ctest sweep.
DEVICE_REG_WOQ = ('add_test(NAME test-moe-pp-batched-dequant COMMAND test-moe-pp-batched-dequant --arm woq) '
                  'set_tests_properties(test-moe-pp-batched-dequant PROPERTIES LABELS "sycl;moe;device;B50;model" '
                  'SKIP_RETURN_CODE 77 RUN_SERIAL TRUE ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;'
                  'LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}" TIMEOUT 600 )')
DEVICE_REG_F16 = ('add_test(NAME test-moe-pp-batched-dequant-nvfp4-f16 COMMAND test-moe-pp-batched-dequant '
                  '--types nvfp4 --arm f16) set_tests_properties(test-moe-pp-batched-dequant-nvfp4-f16 PROPERTIES '
                  'LABELS "sycl;moe;device;B50;model" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE '
                  'ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;GGML_SYCL_MOE_PP_WOQ_NVFP4=0;'
                  'LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}" TIMEOUT 600 )')
DEVICE_REG_COMMAND = "COMMAND test-moe-pp-batched-dequant "
ARM_EXPECT_BODY = "{ return type == GGML_TYPE_NVFP4 && g_nvfp4_woq; }"
ARM_ENV_FN = "env_runs_nvfp4_woq"
ARM_ENV_TERMS = ("std::getenv(name)", "value == nullptr || std::atoi(value) != 0",
                 'on("GGML_SYCL_MOE_PP_WOQ") && on("GGML_SYCL_MOE_PP_WOQ_NVFP4")')
ARM_SET = 'g_nvfp4_woq = std::strcmp(arm, "woq") == 0;'
ARM_CHECK = "if (env_runs_nvfp4_woq() != g_nvfp4_woq) {"
ARM_BACKEND_FIRST = 'setenv("GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE", "1", 1);'
ARM_CHILD = ('execl("/proc/self/exe", "test-moe-pp-batched-dequant", flag, arg.c_str(), "--arm", '
             'g_nvfp4_woq ? "woq" : "f16",')
# The hot-expert cases' GEMM groups, read from the executor trace: expert 0's group and the other 31's, so the WOQ
# GEMM's group offsets past expert 0 run.
HOT_GEMM_GROUPS = "c.min_gemm_groups = 2;"
GEMM_GROUPS_READ = 'g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "gemm_groups=")'
GEMM_GROUPS_CHECK = "if (c.min_gemm_groups > 0 && (gemm_groups == SIZE_MAX || gemm_groups < c.min_gemm_groups)) {"
# A preprocessor directive in squeezed text: its keyword and the first token of its condition.
DIRECTIVE_RE = re.compile(r"#\s?(ifdef|ifndef|if|elif|else|endif)\b ?([^\s#]*)")
SEED_MXFP4 = "if (t == GGML_TYPE_MXFP4) { return 3990.0; }"
SEED_NVFP4 = "if (t == GGML_TYPE_NVFP4) { return MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED; }"
TABLE_TERMS = ("moe_mmvq_admission_supports_type(", "moe_pp_batched_f16_supports_layout(")
# The types a ring consumer runs, and the publish helper's gate that plans no ring for a model with none of them.
RING_TYPE = "moe_pp_onednn_ring_serves_type"
RING_TYPE_BODY = ("{ for (int layout = GGML_LAYOUT_AOS; layout <= GGML_LAYOUT_MXFP4_DPAS; ++layout) { "
                  "const enum ggml_layout_mode mode = static_cast<enum ggml_layout_mode>(layout); "
                  "if (moe_pp_batched_woq_supports_layout(type, mode) || moe_pp_batched_f16_supports_layout(type, "
                  "mode)) { return true; } } return false; }")
RING_CONSUMER = "ggml_sycl_inventory_ring_has_consumer"
RING_CONSUMER_TERMS = ("moe_classify_tensor(t.name) == MOE_TENSOR_UNKNOWN", "moe_pp_onednn_ring_serves_type(t.type)")
RING_KNOB_TERMS = ("ggml_sycl_moe_pp_batched_takes_layout(", "ggml_sycl_moe_pp_batched_takes_type(",
                   "ggml_sycl_moe_pp_onednn_batched_claims_tensor(", "_enabled()")
RING_GATE = "if (in.pp_moe_onednn_ring_depth != 0 && !ggml_sycl_inventory_ring_has_consumer(inventory)) {"
RING_RESETS = ("in.pp_moe_onednn_weight_slot_bytes = 0;", "in.pp_moe_onednn_ring_depth = 0;")
UNTESTED_ON_DEVICE = {
    "GGML_TYPE_IQ1_S": "needs an imatrix to quantize (ggml_quantize_requires_imatrix)",
    "GGML_TYPE_IQ2_XXS": "needs an imatrix to quantize (ggml_quantize_requires_imatrix)",
    "GGML_TYPE_IQ2_XS": "needs an imatrix to quantize (ggml_quantize_requires_imatrix)",
}


def strip_comments(src):
    """Drop // and /* */ comments, leaving string and char literals intact (a quoted "//" is not a comment)."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i : j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def squeeze(src):
    return re.sub(r"\s+", " ", src)


def load():
    """Squeezed text per file; C++ sources lose their comments first, CMake its # comments, and the Markdown catalog is
    kept whole."""
    out = {}
    for key, path in FILES.items():
        text = path.read_text()
        if path.suffix == ".md":
            out[key] = squeeze(text)
        elif path.suffix == ".txt":
            out[key] = squeeze(cmake_strip(text))
        else:
            out[key] = squeeze(strip_comments(text))
    return out


def all_backend_sources():
    for path in sorted(SYCL_DIR.rglob("*")):
        if path.suffix in (".cpp", ".hpp", ".h") and "tests" not in path.relative_to(SYCL_DIR).parts:
            yield path


@functools.lru_cache(maxsize=None)
def backend_texts():
    """(comment-stripped, squeezed) text of every backend source, read once: the mutants never touch these files."""
    out = []
    for path in all_backend_sources():
        stripped = strip_comments(path.read_text())
        out.append((stripped, squeeze(stripped)))
    return tuple(out)


def match_close(text, open_pos):
    """Index just past the bracket matching text[open_pos], skipping string and char literals; -1 if unmatched."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    opener = text[open_pos]
    closer = pairs[opener]
    depth = 0
    i, n = open_pos, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def definitions(text, name):
    """Bodies (including braces) of every function definition named `name` (a call or declaration is skipped)."""
    bodies = []
    for m in re.finditer(r"\b" + re.escape(name) + r" ?\(", text):
        params_end = match_close(text, m.end() - 1)
        if params_end < 0:
            continue
        rest = text[params_end:]
        k = re.match(r" ?(const )?(noexcept )?\{", rest)
        if not k:
            continue
        open_pos = params_end + k.end() - 1
        close = match_close(text, open_pos)
        if close > 0:
            bodies.append(text[open_pos:close])
    return bodies


def one_definition(text, name):
    bodies = definitions(text, name)
    return bodies[0] if len(bodies) == 1 else None


def claim_predicate_body(sycl):
    """The three-argument ggml_sycl_moe_pp_onednn_batched_claims_tensor (the one with the plan) -- the real body."""
    for body in definitions(sycl, "ggml_sycl_moe_pp_onednn_batched_claims_tensor"):
        if "moe_classify_tensor(" in body:
            return body
    return None


def lambda_body(sycl):
    m = re.search(r"auto try_pp_onednn_f16_batched = \[&\]\(\) -> bool \{", sycl)
    if not m:
        return None
    close = match_close(sycl, m.end() - 1)
    return sycl[m.end() - 1 : close] if close > 0 else None


def statement(text, head, start=None):
    """The statement starting at `head` (or at offset `start`) up to its terminating ';' at bracket depth 0, or None."""
    if start is None:
        start = text.find(head)
    if start < 0:
        return None
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ";" and depth == 0:
            return text[start : i + 1]
        i += 1
    return None


def enclosing_if_condition(text, pos):
    """Condition text of the innermost `if (...) { ... }` whose block contains pos, or None."""
    best = None
    for m in re.finditer(r"\bif \(", text[:pos]):
        cond_end = match_close(text, m.end() - 1)
        if cond_end < 0 or cond_end > pos:
            continue
        rest = text[cond_end:]
        k = re.match(r" ?\{", rest)
        if not k:
            continue
        open_pos = cond_end + k.end() - 1
        close = match_close(text, open_pos)
        if open_pos < pos < close:
            best = text[m.end() : cond_end - 1]
    return best


def switch_cases(body):
    """{case label: return expression} for a switch whose arms are case-label runs ending in one return."""
    out = {}
    pending = []
    for m in re.finditer(r"case (GGML_TYPE_\w+) ?:|return ([^;]*);|default ?:", body):
        if m.group(1):
            pending.append(m.group(1))
        elif m.group(2) is not None:
            for label in pending:
                out[label] = m.group(2).strip()
            pending = []
        else:
            pending = ["default"]
    return out


def case_body(switch_text, label):
    """Text after `case <label>:` up to the next type case or default, or None."""
    m = re.search(r"case " + re.escape(label) + r" ?:", switch_text)
    if not m:
        return None
    nxt = re.search(r"case GGML_TYPE_\w+ ?:|default ?:", switch_text[m.end():])
    return switch_text[m.end() : m.end() + (nxt.start() if nxt else len(switch_text))]


def enum_values(text, enum_head):
    start = text.find(enum_head)
    if start < 0:
        return None
    open_pos = text.find("{", start)
    close = match_close(text, open_pos)
    names = []
    for item in text[open_pos + 1 : close - 1].split(","):
        item = item.strip()
        if item:
            names.append(item.split("=")[0].strip())
    return names


# ---------------------------------------------------------------------------------------------------------------------
# Claims. Each returns a list of failures (empty = holds).
# ---------------------------------------------------------------------------------------------------------------------


def top_level_split(expr, sep):
    """`expr` split at every `sep` outside brackets."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(expr):
        c = expr[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and expr.startswith(sep, i):
            parts.append(expr[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def unwrap(expr):
    """`expr` without the parentheses that enclose all of it, if any."""
    expr = expr.strip()
    while expr.startswith("(") and match_close(expr, 0) == len(expr):
        expr = expr[1:-1].strip()
    return expr


def woq_table_rows(body):
    """The WOQ table's rows as {type: sorted layouts}, or None unless its body returns one OR of
    `type == T && (layout == L || ...)` terms: a negation, a knob or a constant would let the rows say less than the
    table answers."""
    m = re.fullmatch(r"\{ return (.*); \}", body or "")
    if not m:
        return None
    rows = {}
    for term in top_level_split(unwrap(m.group(1)), " || "):
        row = re.fullmatch(r"type == (GGML_TYPE_\w+) && (.*)", unwrap(term))
        if not row or row.group(1) in rows:
            return None
        layouts = [re.fullmatch(r"layout == (GGML_LAYOUT_\w+)", unwrap(x)) for x in
                   top_level_split(unwrap(row.group(2)), " || ")]
        if not all(layouts):
            return None
        rows[row.group(1)] = sorted(x.group(1) for x in layouts)
    return rows


def directive_conditions_at(text, pos):
    """The `#if`/`#ifdef` conditions (first token) whose taken branch encloses `pos`, outermost first."""
    stack = []
    for m in DIRECTIVE_RE.finditer(text, 0, pos):
        kw, cond = m.group(1), m.group(2)
        if kw in ("if", "ifdef", "ifndef"):
            stack.append(cond if kw != "ifndef" else "!" + cond)
        elif kw in ("elif", "else") and stack:
            stack[-1] = "!" + stack[-1]
        elif kw == "endif" and stack:
            stack.pop()
    return stack


def claim_a_one_table(s):
    fails = []
    for fn in ("moe_pp_batched_f16_supports_layout", "moe_pp_batched_woq_supports_layout",
               "moe_pp_batched_supports_layout"):
        n = len(definitions(s["tables"], fn))
        if n != 1:
            fails.append(f"{fn} is defined {n} times in moe-mmvq-tables.hpp, want 1")
        if definitions(s["sycl"], fn):
            fails.append(f"{fn} has a second definition in ggml-sycl.cpp")
    takes = one_definition(s["sycl"], "ggml_sycl_moe_pp_batched_takes_layout")
    if takes is None:
        fails.append("ggml_sycl_moe_pp_batched_takes_layout is not defined exactly once in ggml-sycl.cpp")
    else:
        if "moe_pp_batched_supports_layout(" not in takes:
            fails.append("ggml_sycl_moe_pp_batched_takes_layout does not ask moe_pp_batched_supports_layout")
        if "GGML_TYPE_" in takes:
            fails.append("ggml_sycl_moe_pp_batched_takes_layout names a type itself instead of asking the table")
    claim = claim_predicate_body(s["sycl"])
    if claim is None:
        fails.append("the plan-taking ggml_sycl_moe_pp_onednn_batched_claims_tensor definition was not found")
    else:
        if "ggml_sycl_moe_pp_batched_takes_layout(" not in claim:
            fails.append("the claim predicate does not ask ggml_sycl_moe_pp_batched_takes_layout")
        if "GGML_TYPE_" in claim:
            fails.append("the claim predicate still tests a GGML_TYPE_ itself")
    cand = statement(s["sycl"], "const bool pp_batched_candidate =")
    if cand is None:
        fails.append("the lambda's candidate gate `const bool pp_batched_candidate = ...;` was not found")
    else:
        if "ggml_sycl_moe_pp_batched_takes_layout(src0->type, route_layout)" not in cand:
            fails.append("the candidate gate does not ask ggml_sycl_moe_pp_batched_takes_layout(src0->type, ...)")
        if "src0->type ==" in cand or "GGML_TYPE_MXFP4" in cand:
            fails.append("the candidate gate still tests the src0 type itself")
    lam = lambda_body(s["sycl"])
    if lam is None:
        fails.append("the try_pp_onednn_f16_batched lambda was not found")
    else:
        if "!pp_batched_candidate" not in lam:
            fails.append("the lambda does not refuse on !pp_batched_candidate")
        if "pp_mxfp4_soa_f16_candidate" in lam:
            fails.append("the lambda still reads the MXFP4-only pp_mxfp4_soa_f16_candidate")
    return fails


def claim_b_table_types(s):
    fails = []
    f16 = one_definition(s["tables"], "moe_pp_batched_f16_supports_layout")
    woq = one_definition(s["tables"], "moe_pp_batched_woq_supports_layout")
    for_layout = one_definition(s["convert"], "ggml_get_to_fp16_sycl_for_layout")
    if f16 is None or woq is None or for_layout is None:
        return ["the f16 table, the WOQ table or convert.cpp's ggml_get_to_fp16_sycl_for_layout was not found"]
    cases = switch_cases(f16)
    for t in REQUIRED_AOS:
        want = AOS_SOA_EXPR if t in REQUIRED_SOA else AOS_EXPR
        if cases.get(t) != want:
            fails.append(f"the f16 table does not answer {t} with `{want}` (got {cases.get(t)!r})")
    for t, expr in cases.items():
        if expr == AOS_SOA_EXPR and t not in REQUIRED_SOA:
            fails.append(f"the f16 table takes {t} on SOA, but no per-expert SOA dequant is pinned for it")
    if cases.get("GGML_TYPE_MXFP4") != "layout == GGML_LAYOUT_SOA":
        fails.append(f"the f16 table must take MXFP4 on SOA only (got {cases.get('GGML_TYPE_MXFP4')!r})")
    for t in FORBIDDEN:
        if t in cases:
            fails.append(f"the f16 table names {t}")
    unpinned = sorted(t for t in cases if t not in ("default", "GGML_TYPE_MXFP4") and t not in REQUIRED_AOS)
    if unpinned:
        fails.append(f"the f16 table takes {unpinned}, which REQUIRED_AOS does not pin")
    if cases.get("default") != "false":
        fails.append("the f16 table's default must be `return false`")
    converter_types = set(re.findall(r"case (GGML_TYPE_\w+) ?:", for_layout))
    for t, expr in cases.items():
        if expr in (AOS_EXPR, AOS_SOA_EXPR) and t not in converter_types:
            fails.append(f"the f16 table takes {t} but ggml_get_to_fp16_sycl_for_layout has no case for it")
    for t in REQUIRED_SOA:
        if t == "GGML_TYPE_Q8_0":
            continue
        body = case_body(for_layout, t) or ""
        if "use_reorder" not in body or "_reorder" not in body.replace("use_reorder", ""):
            fails.append(f"ggml_get_to_fp16_sycl_for_layout's {t} case has no reorder kernel for SOA")
    lam = lambda_body(s["sycl"]) or ""
    # Each expert's reader follows its own layout (llama.cpp-3460): a staged expert is AOS beside device experts in the
    # route's layout, so the converter is picked per expert, never from the first one.
    q8_soa = ("return src0->type == GGML_TYPE_Q8_0 && expert.layout == GGML_LAYOUT_SOA;")
    if q8_soa not in lam or "active_experts.front().layout" in lam:
        fails.append("the lambda does not name each expert's Q8_0 SOA layout (pp_q8_0_soa(expert))")
    q8_kernel = lam.find("dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor(")
    if q8_kernel < 0 or (enclosing_if_condition(lam, q8_kernel) or "").strip() != "pp_q8_0_soa(expert)":
        fails.append("the lambda does not take Q8_0 SOA experts to dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor")
    getter = lam.find("expert.to_fp16 = ggml_get_to_fp16_sycl_for_layout(src0->type, expert.layout);")
    if getter < 0 or "!pp_q8_0_soa(expert)" not in (enclosing_if_condition(lam, getter) or ""):
        fails.append("the lambda does not ask ggml_get_to_fp16_sycl_for_layout per expert, and never for Q8_0 SOA, "
                     "which it answers with the AOS kernel")
    rows = woq_table_rows(woq)
    if rows != {k: sorted(v) for k, v in WOQ_ROWS.items()}:
        fails.append(f"the WOQ table must be MXFP4 on SOA and XMX_TILED and NVFP4 on AOS, one `type == T && layout`"
                     f" row each (got {rows!r})")
    return fails


def claim_c_q4k_fallback(s):
    sycl = s["sycl"]
    fails = []
    fallback = statement(sycl, "const bool device_weight_cpu_fallback =")
    if fallback is None:
        return ["the device_weight_cpu_fallback definition was not found"]
    if fallback != "const bool device_weight_cpu_fallback = (src0->type == GGML_TYPE_Q4_K);":
        fails.append("device_weight_cpu_fallback is not exactly Q4_K: a claim term there only strips the CPU "
                     "fallback from hybrid ops the executor never runs")
    claims = statement(sycl, "const bool pp_onednn_batched_route_claims_prompt =") or ""
    if ("prompt_batch && (pp_onednn_batched_claims_staged_layer || "
            "ggml_sycl_moe_pp_onednn_batched_claims_tensor(src0, ctx.device))") not in claims:
        fails.append("pp_onednn_batched_route_claims_prompt is not the prompt-only claim")
    needs = statement(sycl, "const bool planner_needs_prompt_route =") or ""
    if "!pp_onednn_batched_route_claims_prompt" not in needs:
        fails.append("a claimed prompt does not drop the planner's prompt route (planner_needs_prompt_route)")
    selected = statement(sycl, "const bool selected_hybrid_route =") or ""
    if "planner_needs_prompt_route" not in selected:
        fails.append("selected_hybrid_route no longer reads planner_needs_prompt_route")
    hybrid = sycl.find("if (moe_hybrid_with_plan) {")
    at = sycl.find("const bool device_weight_cpu_fallback =")
    lam = sycl.find("auto try_pp_onednn_f16_batched = [&]() -> bool {")
    if not (0 <= hybrid < at < lam):
        fails.append("the fallback is not inside the hybrid world ahead of the batched executor's branch")
    return fails


def claim_d_decode_terms(s):
    fails = []
    sycl = s["sycl"]
    for text in (
        "const bool moe_hybrid_with_plan = ne12 == 1 || selected_hybrid_route;",
        "const bool pp_onednn_batched_route_claims_prompt = prompt_batch && "
        "(pp_onednn_batched_claims_staged_layer || ggml_sycl_moe_pp_onednn_batched_claims_tensor(src0, ctx.device));",
        "const bool prompt_batch = ids && ids->ne[1] > 1;",
        "const bool pp_onednn_batched_claims_op = ne12 > 1 && "
        "(pp_onednn_batched_claims_staged_layer || ggml_sycl_moe_pp_onednn_batched_claims_tensor(src0, ctx.device));",
    ):
        if text not in sycl:
            fails.append(f"missing decode-preserving term: {text}")
    lam = lambda_body(sycl) or ""
    if not re.search(r"if \([^{]*ids->ne\[1\] <= 1[^{]*\) \{ return trace_batched_skip\(", lam):
        fails.append("the lambda no longer refuses a single-token (decode) op with trace_batched_skip")
    return fails


def claim_e_refusal_enum(s):
    fails = []
    head = "enum class moe_pp_batched_refusal : uint8_t"
    defs = sum(squeezed.count(head) for _, squeezed in backend_texts())
    if defs != 1:
        return [f"`{head}` is defined {defs} times in the backend sources, want 1"]
    holder = next(k for k in ("tables", "sycl") if head in s[k])
    values = enum_values(s[holder], head) or []
    if not values or values[-1] != "COUNT":
        fails.append("the refusal enum does not end in COUNT, so nothing bounds it at compile time")
    causes = [v for v in values if v != "COUNT"]
    if len(causes) > 32:
        fails.append(f"the refusal enum has {len(causes)} causes; the per-device latch holds at most 32")
    names = one_definition(s[holder], "moe_pp_batched_refusal_name")
    if names is None:
        fails.append("moe_pp_batched_refusal_name is not defined exactly once beside the enum")
    else:
        for v in causes:
            if f"case moe_pp_batched_refusal::{v}:" not in names:
                fails.append(f"moe_pp_batched_refusal_name has no case for {v}")
    after = one_definition(s[holder], "moe_pp_batched_refusal_after_claim")
    if after is None:
        fails.append("moe_pp_batched_refusal_after_claim is not defined exactly once beside the enum")
    else:
        loud = []
        pending = []
        for m in re.finditer(r"case moe_pp_batched_refusal::(\w+) ?:|return (true|false) ?;|default ?:", after):
            if m.group(1):
                pending.append(m.group(1))
            elif m.group(2):
                if m.group(2) == "true":
                    loud.extend(pending)
                pending = []
            else:
                pending = []
        if sorted(loud) != sorted(POST_CLAIM):
            extra = sorted(set(loud) - set(POST_CLAIM))
            missing = sorted(set(POST_CLAIM) - set(loud))
            fails.append("moe_pp_batched_refusal_after_claim is loud for the wrong causes "
                         f"(precheck printed by default: {extra}; post-claim left trace-only: {missing})")
        if "default: return false;" not in after:
            fails.append("moe_pp_batched_refusal_after_claim does not default to false (a new cause would be loud)")
    lam = lambda_body(s["sycl"]) or ""
    calls = list(re.finditer(r"\b(trace_batched_skip|reject_batched)\(", lam))
    if not calls:
        fails.append("the lambda makes no trace_batched_skip/reject_batched calls")
    for m in calls:
        if not lam.startswith("moe_pp_batched_refusal::", m.end()):
            fails.append(f"{m.group(1)}({lam[m.end():m.end() + 40]}...) does not name a moe_pp_batched_refusal")
    literal = '"[PP-MOE] refused'
    if s["sycl"].count(literal) != 1:
        fails.append(f"{literal} appears {s['sycl'].count(literal)} times in ggml-sycl.cpp, want 1")
    else:
        pos = s["sycl"].find(literal)
        lam_pos = lam.find(literal)
        cond = enclosing_if_condition(lam, lam_pos) if lam_pos >= 0 else ""
        cond = cond or ""
        if cond.strip() != WARN_CONDITION:
            fails.append(f"the refusal WARN is guarded by `{cond.strip()}`, not `{WARN_CONDITION}`")
        stmt_start = s["sycl"].rfind("GGML_LOG_", 0, pos)
        if not s["sycl"].startswith("GGML_LOG_WARN(", stmt_start):
            fails.append("the refusal line is not emitted with GGML_LOG_WARN")
        stmt = statement(s["sycl"], None, start=stmt_start) or ""
        if "moe_pp_batched_refusal_name(" not in stmt:
            fails.append("the refusal WARN does not print the cause name")
    latch = one_definition(s["sycl"], "ggml_sycl_moe_pp_batched_refusal_first")
    if latch is None or "fetch_or(" not in latch or "std::atomic<uint32_t>" not in latch:
        fails.append("ggml_sycl_moe_pp_batched_refusal_first is not one per-device atomic bitmask latch")
    else:
        bound = "static_assert(static_cast<uint32_t>(moe_pp_batched_refusal::COUNT) <= 32,"
        if bound not in latch:
            fails.append("the refusal latch does not static_assert that moe_pp_batched_refusal::COUNT fits 32 bits")
        if "refusal >= moe_pp_batched_refusal::COUNT" not in latch:
            fails.append("the refusal latch does not refuse a value at or past COUNT before it shifts")
    old_prefix = '"[MOE-PP-ONEDNN-F16-BATCHED] refused'
    if old_prefix in s["sycl"]:
        fails.append(f"{old_prefix} is still printed: every refusal must read \"[PP-MOE] refused\"")
    if "warn_batched_refusal(refusal, detail);" not in lam:
        fails.append("decline_batched does not print its refusal through warn_batched_refusal")
    gemm = re.search(r"auto gemm_stage_failed = \[&\]\(const char \* what\) -> bool \{", lam)
    gemm_body = lam[gemm.end() - 1 : match_close(lam, gemm.end() - 1)] if gemm else ""
    if "warn_batched_refusal(moe_pp_batched_refusal::GEMM, what);" not in gemm_body:
        fails.append("the GEMM-stage failure does not print its refusal through warn_batched_refusal")
    return fails


def claim_f_first_run_line(s):
    fails = []
    sycl = s["sycl"]
    literal = '"[PP-MOE] device=%d type=%s layout=%s'
    if sycl.count(literal) != 1:
        return [f"{literal} appears {sycl.count(literal)} times in ggml-sycl.cpp, want 1"]
    pos = sycl.find(literal)
    lam = lambda_body(sycl) or ""
    lam_pos = lam.find(literal)
    cond = enclosing_if_condition(lam, lam_pos) if lam_pos >= 0 else ""
    cond = cond or ""
    if cond.strip() != "ggml_sycl_moe_pp_batched_first_run(ctx.device, src0->type, route_layout)":
        fails.append(f"the [PP-MOE] line is guarded by `{cond.strip()}`, not the per-(device, type, layout) latch")
    stmt_start = sycl.rfind("GGML_LOG_", 0, pos)
    if not sycl.startswith("GGML_LOG_INFO(", stmt_start):
        fails.append("the [PP-MOE] line is not emitted with GGML_LOG_INFO")
    stmt = statement(sycl, None, start=stmt_start) or ""
    for field in ("experts=", "planned_weight_slot="):
        if field not in stmt:
            fails.append(f"the [PP-MOE] line does not name {field}")
    latch = one_definition(sycl, "ggml_sycl_moe_pp_batched_first_run")
    if latch is None or "fetch_or(" not in latch or "std::atomic<uint32_t>" not in latch:
        fails.append("ggml_sycl_moe_pp_batched_first_run is not one atomic layout bitmask per (device, type)")
    elif "[GGML_SYCL_MAX_DEVICES][GGML_TYPE_COUNT]" not in latch:
        fails.append("ggml_sycl_moe_pp_batched_first_run does not keep one mask per (device, type)")
    elif "static_assert(GGML_LAYOUT_MXFP4_DPAS < 32," not in latch:
        fails.append("no static_assert that every layout fits the first-run latch's 32-bit mask")
    return fails


def claim_g_labels(s):
    fails = []
    counts = {
        ("sycl", '"mxfp4.pp.stage"'): 2,
        ("sycl", '"mxfp4.pp.stage.act"'): 1,
        ("sycl", '"mxfp4.pp.stage.scatter"'): 1,
        ("gemm", '"mxfp4.pp.gemm"'): 2,
        ("gemm", '"mxfp4.pp.gemm.execute"'): 2,
        ("convert", '"mxfp4.pp.repack"'): 8,
        ("convert", '"mxfp4.pp.repack.soa"'): 4,
        ("convert", '"mxfp4.pp.repack.tiled"'): 4,
        ("gemm", '"nvfp4.pp.gemm.execute"'): 1,
        ("convert", '"nvfp4.pp.repack.nk"'): 1,
    }
    for (key, lit), want in counts.items():
        got = s[key].count(lit)
        if got != want:
            fails.append(f"{lit} appears {got} times in {FILES[key].name}, want {want} (byte-identical WOQ labels)")
    sycl = s["sycl"]
    for text, want in (
        ("const bool pp_mxfp4_labels = src0->type == GGML_TYPE_MXFP4;", 1),
        ('pp_mxfp4_labels ? "mxfp4.pp.stage.act" : "moe.pp.stage.act"', 1),
        ('pp_mxfp4_labels ? "mxfp4.pp.stage.scatter" : "moe.pp.stage.scatter"', 1),
        ('pp_mxfp4_labels ? "mxfp4.pp.stage" : "moe.pp.stage"', 2),
        ('pp_mxfp4_labels ? nullptr : "moe.pp.gemm.execute"', 1),
        ('"moe.pp.dequant."', 1),
        ("const bool pp_profile = pp_mxfp4_labels && mxfp4_pp_batched_profile_enabled();", 1),
    ):
        got = sycl.count(text)
        if got != want:
            fails.append(f"`{text}` appears {got} times in ggml-sycl.cpp, want {want}")
    gemm = s["gemm"]
    if gemm.count('label_name ? label_name : "mulmat.onednn_gemm.execute"') != 2:
        fails.append("gemm_batch_strided's two label sites do not default to mulmat.onednn_gemm.execute")
    return fails


def claim_h_capability(s):
    fails = []
    plan = s["layer_plan"]
    if "ONEDNN_BATCHED_PROMPT = 8," not in plan and "ONEDNN_BATCHED_PROMPT = 8 }" not in plan:
        fails.append("moe_route_kernel has no ONEDNN_BATCHED_PROMPT = 8")
    if 'case moe_route_kernel::ONEDNN_BATCHED_PROMPT: return "onednn-batched-prompt";' not in plan:
        fails.append("moe_route_kernel_name has no onednn-batched-prompt case")
    cap = one_definition(s["sycl"], "ggml_sycl_moe_query_route_capability")
    if cap is None:
        return fails + ["ggml_sycl_moe_query_route_capability was not found"]
    mmvq = cap.find("cap.kernel = moe_route_kernel::MMVQ_COMPAT;")
    onednn = cap.find("cap.kernel = moe_route_kernel::ONEDNN_BATCHED_PROMPT;")
    if onednn < 0:
        fails.append("the capability query never answers ONEDNN_BATCHED_PROMPT")
    else:
        if onednn < mmvq:
            fails.append("the ONEDNN_BATCHED_PROMPT branch precedes the MMVQ check, so MMVQ types change kernel")
        cond = enclosing_if_condition(cap, onednn) or ""
        if "phase == moe_route_phase::PROMPT" not in cond or "ggml_sycl_moe_pp_batched_takes_layout(" not in cond:
            fails.append("the ONEDNN_BATCHED_PROMPT branch is not prompt-only and table-derived")
    # The BF16 direct route's predicate (Task 8g) is the gate's third term; this claim pins the first two.
    gate = ("if (!moe_mmvq_admission_supports_type(indexed_a_type) && "
            "!ggml_sycl_moe_pp_batched_admits_op(op, device) &&")
    if gate not in s["sycl"]:
        fails.append("MUL_MAT_ID admission does not fall back to ggml_sycl_moe_pp_batched_admits_op")
    admits = one_definition(s["sycl"], "ggml_sycl_moe_pp_batched_admits_op")
    if admits is None:
        fails.append("ggml_sycl_moe_pp_batched_admits_op is not defined exactly once")
    else:
        if "->ne[1] > 1" not in admits:
            fails.append("ggml_sycl_moe_pp_batched_admits_op does not require a prompt (ids ne[1] > 1)")
        if "ggml_sycl_moe_pp_onednn_batched_claims_tensor(" not in admits:
            fails.append("ggml_sycl_moe_pp_batched_admits_op does not require the executor's claim")
    # The claim reads its planned layout through the plan-taking lookup, which answers only for a layer whose every
    # expert is planned on this device: a hybrid layer (a host or other-device expert) is never claimed, so never
    # admitted for a type without an MMVQ-ID kernel.
    claim = claim_predicate_body(s["sycl"]) or ""
    if claim.count("ggml_sycl_moe_tensor_plan_primary_layout(") != 2:
        fails.append("the claim does not read its planned layout through ggml_sycl_moe_tensor_plan_primary_layout")
    lookup = next((b for b in definitions(s["sycl"], "ggml_sycl_moe_tensor_plan_primary_layout")
                   if "find_expert_entry(" in b), None)
    if lookup is None:
        fails.append("the plan-taking ggml_sycl_moe_tensor_plan_primary_layout was not found")
    else:
        if "if (!plan.all_experts_on_device(src0->name, n_experts, device)) { return false; }" not in lookup:
            fails.append("the planned-layout lookup answers for a layer not wholly planned on this device")
        per_expert = ("if (!placement || !placement->on_device || placement->target_device != device) "
                      "{ return false; }")
        if per_expert not in lookup:
            fails.append("the planned-layout lookup answers although an expert is on the host or another device")
    return fails


def claim_i_slot(s):
    fails = []
    sycl = s["sycl"]
    for gone in ("ggml_sycl_moe_pp_batched_f16_weight_slot_bytes", "ggml_sycl_pp_moe_widened_first",
                 '"[SYCL-PLAN] PP MoE oneDNN batched weight slot widened',
                 "g_tensor_inventory_pp_moe_onednn_scratch_bytes"):
        if gone in sycl:
            fails.append(f"{gone} is still in ggml-sycl.cpp: the planned weight slot must not be widened")
    # Every write to the planned weight slot's global is a reset or the inventory's own value: directly, as the publish
    # helper returned it to the stage, or put back from the global's own earlier value where the ring drop decision
    # keeps the ring. Every write to the helper's slot is the inventory's own value or a reset
    # to 0 (a ring that cannot be sized is planned as no ring), and at least one write takes the inventory's own value.
    publish = one_definition(sycl, PUBLISH_FN) or ""
    kept = ["0", "inventory->pp_moe_onednn_weight_slot_bytes"]
    if STAGE_PUBLISH in sycl:
        kept.append("published.pp_moe_onednn_weight_slot_bytes")
    # A kept ring's put-back writes the global from a snapshot of the global itself, so it brings in no value of its
    # own. It is taken once, inside the snapshot's struct, and only while every write to the snapshot's field is its
    # default 0 or that read of the global.
    struct_at = sycl.find(RING_PUBLISHED_STRUCT)
    struct_end = match_close(sycl, struct_at + len(RING_PUBLISHED_STRUCT) - 1) if struct_at >= 0 else -1
    put_back_at = sycl.find(RING_PUT_BACK_SLOT)
    field_writes = list(re.finditer(r"\binventory_weight_slot_bytes ?([-+*/|&^]?=)(?!=) ?([^;]*);", sycl))
    put_back_kept = (struct_at >= 0 and struct_at < put_back_at < struct_end and sycl.count(RING_PUT_BACK_SLOT) == 1
                     and RING_SNAPSHOT_SLOT in sycl
                     and all(m.group(1) == "=" and m.group(2).strip() in
                             ("0", "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes") for m in field_writes))
    if put_back_at >= 0 and not put_back_kept:
        fails.append("a kept ring's put-back writes the planned weight slot from a value that is not the snapshot of "
                     "the slot itself, or outside ggml_sycl_stage_ring_published, or more than once")
    writes = re.finditer(r"\bg_tensor_inventory_pp_moe_onednn_weight_slot_bytes ?([-+*/|&^]?=)(?!=) ?([^;]*);", sycl)
    for m in writes:
        if m.group(0) == RING_PUT_BACK_SLOT and put_back_kept:
            continue
        if m.group(1) != "=" or m.group(2).strip() not in kept:
            fails.append(f"the planned weight slot is written as `{m.group(0)}`, not reset or taken from the inventory")
    if STAGE_KEEPS not in sycl:
        fails.append("the stage does not keep the weight slot the publish helper took from the inventory")
    helper_writes = list(re.finditer(r"\bin\.pp_moe_onednn_weight_slot_bytes ?([-+*/|&^]?=)(?!=) ?([^;]*);", publish))
    if not helper_writes:
        fails.append("the publish helper does not take the weight slot from the inventory")
    helper_kept = ("0", "inventory->pp_moe_onednn_weight_slot_bytes")
    for m in helper_writes:
        if m.group(1) != "=" or m.group(2).strip() not in helper_kept:
            fails.append(f"the publish helper writes the weight slot as `{m.group(0)}`, "
                         "not the inventory's own value or a reset to 0")
    if helper_writes and not any(m.group(1) == "=" and m.group(2).strip() == helper_kept[1] for m in helper_writes):
        fails.append("the publish helper only resets the weight slot: no write takes the inventory's own value")
    # The planner site publishes the inventory's slot, with no formula of its own between the two.
    head = publish.find(PLAN_SITE_HEAD)
    call = publish.find("unified_cache_set_planned_pp_moe_onednn_scratch(", head) if head >= 0 else -1
    site = statement(publish, None, start=call) if call >= 0 else None
    if head < 0 or site is None:
        fails.append("the planner site that takes the weight slot from the inventory and plans the ring was not found")
    else:
        site = publish[head:call] + site
        if PLAN_SITE_CALL not in site:
            fails.append("the unified cache's planned scratch is not given the inventory's weight slot")
        # The expert counts reach the site only through the row-scaled slots' shared sizer and the warning that names
        # them when it cannot size a ring. Neither touches the weight slot, so both calls are left out of the scan.
        for exempt in ("ggml_sycl::pp_moe_onednn_slots_at(", "GGML_LOG_WARN("):
            at = site.find(exempt)
            close = match_close(site, at + len(exempt) - 1) if at >= 0 else -1
            if close > 0:
                site = site[:at] + site[close:]
        for formula in ("n_expert", "255", "sizeof(sycl::half)"):
            if formula in site:
                fails.append(f"the planner site sizes the ring with `{formula}`: the weight slot is widened again")
    lam = lambda_body(sycl) or ""
    one = "checked_mul(weight_elems, sizeof(sycl::half), f16_expert_bytes)"
    if one not in lam or "weight_bytes = f16_expert_bytes;" not in lam:
        fails.append("the f16 arm does not ask the admission for one f16 expert")
    if re.search(r"checked_mul\(weight_elems, active_count\b", lam):
        fails.append("the f16 arm still asks the admission for every active expert at once")
    plan = "moe_pp_batched_f16_plan_groups(reserved.weight_size, f16_expert_bytes, active_count, "
    at = lam.find(plan)
    if at < 0:
        fails.append("the f16 arm does not group its experts by what the slot it claimed holds")
    elif at < lam.find("batched_scratch_claim.activate("):
        fails.append("the f16 arm plans its groups before it has claimed a slot")
    elif "ggml_sycl_moe_pp_f16_group_experts_max()" not in (statement(lam, None, start=at) or ""):
        fails.append(f"the group plan does not take the {GROUP_KNOB} cap")
    return fails


def claim_j_knob(s):
    fails = []
    literal = f'"{KNOB}"'
    total = sum(stripped.count(literal) for stripped, _ in backend_texts())
    if total != 1:
        fails.append(f"{literal} appears {total} times in the backend sources, want 1")
    spelling = f"static constexpr const char * {KNOB_CONST} = {literal};"
    if spelling not in s["common"]:
        fails.append(f"common.hpp does not spell the knob once as {KNOB_CONST}")
    body = one_definition(s["common"], "ggml_sycl_moe_pp_f16_batched_aos_enabled")
    if body is None or f"std::getenv({KNOB_CONST})" not in body or "static const bool" not in body:
        fails.append("ggml_sycl_moe_pp_f16_batched_aos_enabled does not read the knob once into a static")
    elif "env == nullptr || std::atoi(env) != 0" not in body:
        fails.append("the knob is not default ON (unset or non-zero)")
    row = f"{{ {KNOB_CONST}, &g_ggml_sycl_moe_pp_f16_batched_aos, 1 }},"
    if row not in s["sycl"]:
        fails.append("sycl_env_settings[] has no row for the knob, so the non-default report never names it")
    report = "g_ggml_sycl_moe_pp_f16_batched_aos = ggml_sycl_moe_pp_f16_batched_aos_enabled() ? 1 : 0;"
    if report not in s["sycl"]:
        fails.append("the report's integer is not set from the accessor, so it can disagree with what is in effect")
    if f"| `{KNOB}=0` |" not in s["catalog"]:
        fails.append(f"docs/backend/sycl-env-vars.md has no `{KNOB}=0` row")
    takes = one_definition(s["sycl"], "ggml_sycl_moe_pp_batched_takes_layout") or ""
    if "ggml_sycl_moe_pp_f16_batched_aos_enabled()" not in takes:
        fails.append("ggml_sycl_moe_pp_batched_takes_layout does not consult the knob")
    support = one_definition(s["tables"], "moe_pp_batched_supports_layout") or ""
    if "if (type != GGML_TYPE_MXFP4 && !aos_enabled) { return false; }" not in support:
        fails.append("the knob does not drop every non-MXFP4 entry (an SOA entry would survive it)")
    return fails


def claim_k_expert_entries(s):
    fails = []
    entries = one_definition(s["tables"], "moe_pp_batched_has_expert_entries")
    if entries is None:
        return ["moe_pp_batched_has_expert_entries is not defined exactly once in moe-mmvq-tables.hpp"]
    if "return type == GGML_TYPE_MXFP4 || !device_buffer || layout == GGML_LAYOUT_AOS;" not in entries:
        fails.append("moe_pp_batched_has_expert_entries does not decline exactly a non-AOS layout in a device buffer")
    claim = claim_predicate_body(s["sycl"])
    if claim is None:
        return fails + ["the plan-taking ggml_sycl_moe_pp_onednn_batched_claims_tensor definition was not found"]
    storage = "const bool device_buffer = weight->buffer != nullptr && !ggml_backend_buffer_is_host(weight->buffer);"
    if storage not in claim:
        fails.append("the claim predicate does not read device-buffer storage from the weight's own buffer")
    ask = "if (!moe_pp_batched_has_expert_entries(weight->type, planned_layout, device_buffer)) { return false; }"
    at = claim.find(ask)
    if at < 0:
        fails.append("the claim predicate does not decline a planned layout the cache holds no per-expert entries at")
    elif at < claim.find("if (!planned) { return false; }"):
        fails.append("the claim predicate asks for per-expert entries before it has read the planned layout")
    return fails


def claim_l_f16_knob(s):
    fails = []
    literal = f'"{F16_KNOB}"'
    total = sum(stripped.count(literal) for stripped, _ in backend_texts())
    if total != 1:
        fails.append(f"{literal} appears {total} times in the backend sources, want 1 (one reader)")
    body = one_definition(s["common"], "ggml_sycl_moe_pp_onednn_f16_enabled")
    if body is None or literal not in body or "static const bool" not in body:
        fails.append("ggml_sycl_moe_pp_onednn_f16_enabled does not read the knob once into a static")
    elif "env == nullptr || std::atoi(env) != 0" not in body:
        fails.append(f"{F16_KNOB} is not default ON (unset or non-zero)")
    takes = one_definition(s["sycl"], "ggml_sycl_moe_pp_batched_takes_layout") or ""
    if "if (!ggml_sycl_moe_pp_onednn_f16_enabled()) { return false; }" not in takes:
        fails.append("the support helper does not ask the knob, so the claim takes ops the executor declines")
    lam = lambda_body(s["sycl"]) or ""
    route = ("const bool pp_f16_batched_env_enabled = ggml_sycl_moe_pp_onednn_batched_route_selected() && "
             "ggml_sycl_moe_pp_onednn_f16_enabled();")
    if route not in lam:
        fails.append("the executor's route-off refusal does not cover the knob, so it is traced as a candidate miss")
    if f"| `{F16_KNOB}=0` |" not in s["catalog"]:
        fails.append(f"docs/backend/sycl-env-vars.md has no `{F16_KNOB}=0` row")
    return fails


def claim_m_chain(s):
    fails = []
    lam = lambda_body(s["sycl"]) or ""
    start = lam.find(PHASE_LOOP_HEAD)
    # The first barrier on the GEMM events after the loop head: the failure path, defined before the loop, ends
    # in the same barrier.
    end = lam.find(PHASE_LOOP_END, start) if start >= 0 else -1
    if start < 0 or end < start:
        return ["the lambda has no phase loop ending in the barrier on every GEMM event"]
    loop = lam[start:end]
    if PHASE_OFFSET not in loop:
        fails.append("a phase does not take its region of the f16 slot from moe_pp_batched_phase_weight_offset")
    elif PHASE_BOUND not in loop or loop.find(PHASE_BOUND) < loop.find(PHASE_OFFSET):
        fails.append("a phase's region is not asserted to lie in the claimed slot after it is chosen")
    if "phase.buffer * half_elems" in loop or "f16_groups.groups" in loop or "f16_groups.buffers" in loop:
        fails.append("the phase loop re-derives the buffer reuse the header's predicate decides")
    wait = PHASE_WAIT
    dequant = "dequant_expert_f16(active_experts[i], phase_weights + (i - phase.begin) * weight_elems);"
    at_wait, at_dequant = loop.find(wait), loop.find(dequant)
    if at_wait < 0:
        fails.append("a group does not wait, on the device, for the GEMMs that last read its half")
    if at_dequant < 0:
        fails.append("a group does not dequantize its experts into its own half")
    elif at_wait > at_dequant:
        fails.append("a group dequantizes into its half before it waits for that half's readers")
    if "phase_weights + (lo - phase.begin) * weight_elems" not in loop:
        fails.append("a phase's GEMM does not read the half its experts were dequantized into")
    if "half_readers[phase.buffer].push_back(*group_event);" not in loop:
        fails.append("a GEMM is not recorded as a reader of its half, so the next group to use it does not wait")
    compare = lam.find(COMPARE_HEAD)
    compare_end = match_close(lam, compare + len(COMPARE_HEAD) - 1) if compare >= 0 else -1
    for wait in ANY_WAIT_RE.finditer(lam):
        if not compare < wait.start() < compare_end:
            fails.append(f"the lambda waits on the host outside the compare arm: `{lam[wait.start() - 30:wait.end()]}`")
    helper = one_definition(s["tables"], "moe_pp_batched_f16_plan_groups")
    if helper is None:
        fails.append("moe_pp_batched_f16_plan_groups is not defined exactly once in moe-mmvq-tables.hpp")
    elif "plan.buffers = fit >= 2 ? 2 : 1;" not in helper:
        fails.append("the group plan does not split a slot that holds two experts into two halves")
    if WEIGHT_USED not in lam:
        fails.append("the route log's weight figure does not ask the reuse predicate for the slot the phases used")
    for name, want in ((REUSE_FN, REUSE_BODY), (OFFSET_FN, OFFSET_BODY)):
        body = one_definition(s["tables"], name)
        if body is None or definitions(s["sycl"], name):
            fails.append(f"{name} is not defined exactly once, in moe-mmvq-tables.hpp")
        elif want not in body:
            fails.append(f"{name} does not answer `{want}`")
    return fails


def claim_n_dequant_label(s):
    fails = []
    sycl = s["sycl"]
    lam = lambda_body(sycl) or ""
    helper = one_definition(sycl, "ggml_sycl_moe_pp_dequant_label")
    # The helper builds each name once; anywhere else, building one is a per-dispatch allocation.
    if 'std::string("moe.pp.dequant.")' in sycl.replace(helper or "", ""):
        fails.append("a dispatch still builds the moe.pp.dequant.<type> label as a std::string")
    if "ggml_sycl_moe_pp_dequant_label(src0->type)" not in lam:
        fails.append("the lambda does not take the dequant label from ggml_sycl_moe_pp_dequant_label")
    if helper is None:
        fails.append("ggml_sycl_moe_pp_dequant_label is not defined exactly once")
    elif not re.search(r"static const std::array<std::string, GGML_TYPE_COUNT> \w+ = \[\]\(\) \{", helper):
        fails.append("ggml_sycl_moe_pp_dequant_label does not build its names once, in a function-local static table")
    return fails


def claim_o_device_coverage(s):
    fails = []
    f16 = one_definition(s["tables"], "moe_pp_batched_f16_supports_layout")
    if f16 is None:
        return ["the f16 table was not found"]
    table = {t for t in switch_cases(f16) if t not in ("default", "GGML_TYPE_MXFP4")}
    m = re.search(r"constexpr ggml_type k_types\[\] = \{([^}]*)\}", s["device_test"])
    if not m:
        return ["test-moe-pp-batched-dequant.cpp has no `constexpr ggml_type k_types[] = { ... }`"]
    tested = set(re.findall(r"GGML_TYPE_\w+", m.group(1)))
    untested = set(UNTESTED_ON_DEVICE)
    for t in sorted(tested & untested):
        fails.append(f"{t} is in the device test and also named untested on device")
    for t in sorted(table - tested - untested):
        fails.append(f"the f16 table takes {t}, which the device test does not run and nothing names untested")
    for t in sorted((tested | untested) - table):
        fails.append(f"{t} is device-tested or named untested, but the f16 table does not take it")
    # The fixture quantizes with no importance matrix, so the untested types are exactly the table's types that
    # ggml_quantize_requires_imatrix names (comments stripped, so a commented-out type is not one).
    needs = one_definition(s["ggml_c"], "ggml_quantize_requires_imatrix")
    if needs is None:
        fails.append("ggml_quantize_requires_imatrix is not defined exactly once in ggml.c")
    else:
        imatrix = set(re.findall(r"GGML_TYPE_\w+", needs)) & table
        if untested != imatrix:
            fails.append(f"UNTESTED_ON_DEVICE is {sorted(untested)}, but the table types that need an imatrix "
                         f"are {sorted(imatrix)}")
    return fails


def claim_p_device_counts(s):
    fails = []
    test = s["device_test"]
    for needle, what in (
        ('g_log.count_since(from, { "[PP-MOE] device=", type_field.c_str() })', "the case's own [PP-MOE] lines"),
        ('g_log.count_since(0, { "[PP-MOE] device=", type_field.c_str() })', "the run's [PP-MOE] total"),
        ('g_log.count_since(from, { "[MOE-PP-ONEDNN-F16-BATCHED] tensor=" })', "the case's own success lines"),
    ):
        if needle not in test:
            fails.append(f"the device test does not count {what} (`{needle}`)")
    if "pp_moe != (first_of_type ? 1u : 0u) || pp_total != 1" not in test:
        fails.append("the device test does not require the [PP-MOE] line in the type's first case only, once per run")
    backend = re.search(r"static std::atomic<int> batched_log\{ 0 \}; "
                        r"if \(batched_log\.fetch_add\(1, std::memory_order_relaxed\) < (\d+)\)", s["sycl"])
    test_cap = re.search(r"constexpr int k_route_log_cap = (\d+);", test)
    if not backend:
        fails.append("the backend's batched success-line cap was not found")
    elif not test_cap or test_cap.group(1) != backend.group(1):
        got = test_cap.group(1) if test_cap else None
        fails.append(f"the device test's k_route_log_cap is {got}, the backend's cap is {backend.group(1)}")
    if "static_assert(k_cases <= k_route_log_cap," not in test:
        fails.append("the device test does not static_assert that its cases fit the success line's cap")
    return fails


def claim_q_group_knob(s):
    fails = []
    literal = f'"{GROUP_KNOB}"'
    total = sum(stripped.count(literal) for stripped, _ in backend_texts())
    if total != 1:
        fails.append(f"{literal} appears {total} times in the backend sources, want 1")
    if f"static constexpr const char * {GROUP_KNOB_CONST} = {literal};" not in s["common"]:
        fails.append(f"common.hpp does not spell the knob once as {GROUP_KNOB_CONST}")
    body = one_definition(s["common"], "ggml_sycl_moe_pp_f16_group_experts_max")
    if body is None or f"std::getenv({GROUP_KNOB_CONST})" not in body or "static const size_t" not in body:
        fails.append("ggml_sycl_moe_pp_f16_group_experts_max does not read the knob once into a static")
    elif "value < 1 || value > 1024" not in body:
        fails.append("the knob does not reject a value outside 1 to 1024")
    row = f"{{ {GROUP_KNOB_CONST}, &g_ggml_sycl_moe_pp_f16_group_experts_max, 0 }},"
    if row not in s["sycl"]:
        fails.append("sycl_env_settings[] has no row for the group knob, so the non-default report never names it")
    report = ("g_ggml_sycl_moe_pp_f16_group_experts_max = "
              "static_cast<int>(ggml_sycl_moe_pp_f16_group_experts_max());")
    if report not in s["sycl"]:
        fails.append("the group knob's report integer is not set from the accessor")
    if f"| `{GROUP_KNOB}=<1..1024>` |" not in s["catalog"]:
        fails.append(f"docs/backend/sycl-env-vars.md has no `{GROUP_KNOB}=<1..1024>` row")
    success = re.search(r'"\[MOE-PP-ONEDNN-F16-BATCHED\] tensor=[^;]*;', s["sycl"])
    if not success or "groups=%zu" not in success.group(0) or "phases.size()" not in success.group(0):
        fails.append("the batched success line does not name the number of groups (phases.size())")
    test = s["device_test"]
    if "constexpr size_t k_min_groups = 3;" not in test or "groups < k_min_groups" not in test:
        fails.append("the device test does not require at least three groups at the slot's own grouping")
    if GROUP_CAPS not in test:
        fails.append(f"the device test does not run the capped cases `{GROUP_CAPS}`")
    if 'for (int cap : k_group_caps) { if (!run_child_case("--group-cap", cap)) { ++failed; } }' not in test:
        fails.append("the device test does not run a child process for every cap and count each failed one")
    if "if (waited && WIFEXITED(status) && WEXITSTATUS(status) == 0) { return true; }" not in test:
        fails.append("a capped case passes on something other than its child exiting 0")
    if "make_case(GGML_TYPE_Q4_0, 300, k_used, rng), true, group_cap) ? 0 : 1;" not in test:
        fails.append("a capped case's child does not exit 1 when its case fails")
    if 'execl("/proc/self/exe", "test-moe-pp-batched-dequant", flag, arg.c_str(),' not in test:
        fails.append("a capped case does not run in a fresh process of the test itself")
    sets = test.count(f'setenv("{GROUP_KNOB}",')
    if sets != 1 or f'setenv("{GROUP_KNOB}", argv[2], 1);' not in test:
        fails.append(f"the device test sets {GROUP_KNOB} {sets} times, want once, from the child's --group-cap")
    want = ("const size_t want_groups = group_cap > 0 ? "
            "(size_t(k_experts) + size_t(group_cap) - 1) / size_t(group_cap) : 0;")
    if want not in test or GROUP_EXACT not in test:
        fails.append("a capped case does not require exactly the groups, experts per group and buffers its cap gives")
    if 'g_log.min_field_since(from, "[MOE-PP-ONEDNN-F16-BATCHED] tensor=", "groups=")' not in test:
        fails.append("the device test does not read the group count from the case's own success lines")
    return fails


def claim_r_failure_drain(s):
    fails = []
    lam = lambda_body(s["sycl"]) or ""
    at = lam.find(FAIL_HEAD)
    if at < 0:
        return ["the lambda has no gemm_stage_failed helper"]
    fail_body = lam[at:match_close(lam, at + len(FAIL_HEAD) - 1)]
    # The drain is one helper, which the failure path calls once, before its XMX_TILED throw.
    drain_at = lam.find(DRAIN_HEAD)
    if drain_at < 0 or drain_at > at:
        return ["the lambda has no drain_submitted_phases helper defined ahead of gemm_stage_failed"]
    if fail_body.count("drain_submitted_phases();") != 1 or DRAIN_CALL not in fail_body:
        fails.append("a failed GEMM stage does not drain exactly once, before its XMX_TILED throw")
    if "ext_oneapi_submit_barrier" in fail_body:
        fails.append("a failed GEMM stage keeps a barrier of its own beside the shared drain")
    # The helper forwards to the lease hold's drain, which an unwind of the executor runs too, and then marks the
    # submitted phases drained, which lets a deferred node's decline go back to the direct route (Inkling Task 29f2
    # (llama.cpp-8rmg)).
    if (lam[drain_at:match_close(lam, drain_at + len(DRAIN_HEAD) - 1)]
            != DRAIN_HEAD + " lease_hold.drain(); pp_batched_drained = true; }"):
        fails.append("drain_submitted_phases does not forward to the lease hold's drain and then mark the phases "
                     "drained")
    hold_at = lam.find(HOLD_DRAIN_HEAD)
    if hold_at < 0 or hold_at > drain_at or lam.count(HOLD_DRAIN_HEAD) != 1:
        return fails + ["the lambda has no lease hold whose drain is defined once, ahead of drain_submitted_phases"]
    body = lam[hold_at:match_close(lam, hold_at + len(HOLD_DRAIN_HEAD) - 1)]
    barrier, retain, release = body.find(FAIL_BARRIER), body.find(FAIL_RETAIN), body.find(CLAIM_RELEASE)
    if barrier < 0:
        fails.append("a failed GEMM stage does not barrier on the GEMMs it already submitted")
    if retain < 0:
        fails.append("a failed GEMM stage does not hold the experts' leases until that barrier")
    if body.count(CLAIM_RELEASE) != 1:
        fails.append("a failed GEMM stage does not finish or release its scratch claim exactly once")
    elif barrier >= 0 and release < barrier:
        fails.append("a failed GEMM stage releases its scratch claim before the barrier on its GEMMs")
    elif retain >= 0 and release < retain:
        fails.append("a failed GEMM stage releases its scratch claim before it holds the experts' leases")
    helper_at = lam.find(LEASE_HELPER)
    helper = lam[helper_at:match_close(lam, helper_at + len(LEASE_HELPER) - 1)] if helper_at >= 0 else ""
    if helper != LEASE_HELPER + " lease_hold.hold_until(until); }":
        fails.append("retain_expert_leases_until does not forward to the lease hold's hold_until")
    take_at, until_at = lam.find(HOLD_TAKE_HEAD), lam.find(HOLD_UNTIL_HEAD)
    take = lam[take_at:match_close(lam, take_at + len(HOLD_TAKE_HEAD) - 1)] if take_at >= 0 else ""
    until = lam[until_at:match_close(lam, until_at + len(HOLD_UNTIL_HEAD) - 1)] if until_at >= 0 else ""
    for needle in ("for (pp_onednn_batched_expert & expert : experts) {",
                   "leases.push_back(std::move(expert.lease));"):
        if needle not in take:
            fails.append(f"the lease hold does not gather every expert's lease (`{needle}`)")
    if "ggml_sycl::retain_handles_until_event_or_keep(leases, until);" not in until:
        fails.append("the lease hold does not hold the leases until its event, whole when the publication throws")
    if helper_at > drain_at:
        fails.append("retain_expert_leases_until is defined after the drain that calls it")
    if lam.count("retain_expert_leases_until(done);") != 2:
        fails.append("the two success branches do not hold the leases through retain_expert_leases_until(done)")
    if lam.count("retain_handles_until_event_or_keep(") != 1 or lam.count("retain_handles_until_event(") != 0:
        fails.append("the lambda holds leases outside the lease hold")
    return fails


def claim_s_staged_type(s):
    fails = []
    helper = one_definition(s["tables"], STAGED_TYPE)
    if helper is None:
        return [f"{STAGED_TYPE} is not defined exactly once in moe-mmvq-tables.hpp"]
    if helper != STAGED_TYPE_BODY:
        fails.append(f"{STAGED_TYPE} is not exactly an MMVQ-ID kernel and an f16 row at AOS")
    claim = claim_predicate_body(s["sycl"])
    if claim is None:
        return fails + ["the plan-taking ggml_sycl_moe_pp_onednn_batched_claims_tensor definition was not found"]
    if statement(claim, STAGED_CLAIM_HEAD) is None:
        fails.append(f"the staged claim does not ask {CLAIMS_STAGED_TYPE} about the weight's type")
    claims_type = one_definition(s["sycl"], CLAIMS_STAGED_TYPE)
    if claims_type is None:
        fails.append(f"{CLAIMS_STAGED_TYPE} is not defined exactly once in ggml-sycl.cpp")
    elif claims_type != CLAIMS_STAGED_TYPE_BODY:
        fails.append(f"{CLAIMS_STAGED_TYPE} is not exactly {STAGED_TYPE} and ggml_sycl_moe_pp_batched_takes_layout at "
                     "AOS (the runtime knobs)")
    for term in TABLE_TERMS:
        if term in claim or (claims_type is not None and term in claims_type):
            fails.append(f"the staged claim asks {term}...) itself, a second source for the type question")
    seed = one_definition(s["cost"], "moe_exec_dev_gflops_seed")
    if seed is None:
        return fails + ["moe_exec_dev_gflops_seed is not defined exactly once in moe-exec-cost.hpp"]
    gate = seed.find(SEED_GATE)
    if gate < 0:
        fails.append(f"moe_exec_dev_gflops_seed does not seed the per-row rate for a type {STAGED_TYPE} refuses")
    else:
        head = seed[:gate]
        if head.count("return ") != 2 or SEED_MXFP4 not in head or SEED_NVFP4 not in head:
            fails.append(f"moe_exec_dev_gflops_seed seeds a type other than MXFP4 and NVFP4 (the WOQ arm's types) "
                         f"before it asks {STAGED_TYPE}")
    for term in TABLE_TERMS:
        if term in seed:
            fails.append(f"moe_exec_dev_gflops_seed asks {term}...) itself, a second source for the type question")
    return fails


def claim_t_ring_consumer(s):
    fails = []
    helper = one_definition(s["tables"], RING_TYPE)
    if helper is None:
        return [f"{RING_TYPE} is not defined exactly once in moe-mmvq-tables.hpp"]
    if helper != RING_TYPE_BODY:
        fails.append(f"{RING_TYPE} is not exactly the WOQ and f16 tables over every layout, with no knob")
    consumer = one_definition(s["sycl"], RING_CONSUMER)
    if consumer is None:
        return fails + [f"{RING_CONSUMER} is not defined exactly once in ggml-sycl.cpp"]
    for term in RING_CONSUMER_TERMS:
        if term not in consumer:
            fails.append(f"{RING_CONSUMER} does not ask `{term}`")
    for term in RING_KNOB_TERMS:
        if term in consumer:
            fails.append(f"{RING_CONSUMER} asks `{term}`: the ring a load plans would follow a runtime knob")
    publish = one_definition(s["sycl"], PUBLISH_FN) or ""
    gate = publish.find(RING_GATE)
    if gate < 0:
        return fails + ["the publish helper plans the loader's ring whatever types the model's experts have"]
    open_pos = gate + len(RING_GATE) - 1
    block = publish[open_pos : match_close(publish, open_pos)]
    for reset in RING_RESETS:
        if reset not in block:
            fails.append(f"the gate for a ring no consumer runs does not plan no ring (`{reset}` is missing)")
    head = publish.find(PLAN_SITE_HEAD)
    sizer = publish.find("ggml_sycl::pp_moe_onednn_slots_at(")
    setter = publish.find("unified_cache_set_planned_pp_moe_onednn_scratch(")
    if not (0 <= head < gate < sizer < setter):
        fails.append("the gate does not sit after the inventory's ring is taken and before it is sized and published")
    return fails


def claim_u_woq_arm(s):
    fails = []
    sycl, tables = s["sycl"], s["tables"]
    arm = one_definition(tables, WOQ_ARM_FN)
    if arm != WOQ_ARM_BODY:
        fails.append(f"{WOQ_ARM_FN} is not defined once in moe-mmvq-tables.hpp as `{WOQ_ARM_BODY}` (got {arm!r})")
    if definitions(sycl, WOQ_ARM_FN):
        fails.append(f"{WOQ_ARM_FN} has a second definition in ggml-sycl.cpp")
    supports = one_definition(tables, "moe_pp_batched_supports_layout") or ""
    if WOQ_CLAIM_BRANCH not in supports or supports.count("moe_pp_batched_woq_supports_layout(") != 1:
        fails.append("moe_pp_batched_supports_layout's WOQ branch is not MXFP4's alone: NVFP4's claim would move "
                     "with the WOQ switch instead of following its f16 row under the AOS knob")
    lam = lambda_body(sycl) or ""
    if lam.count(WOQ_ARM_LINE) != 1 or len(re.findall(r"\bpp_woq_arm =(?!=)", lam)) != 1:
        fails.append(f"the executor's pp_woq_arm is not exactly `{WOQ_ARM_LINE}`")
    if "moe_pp_batched_woq_supports_layout(" in lam:
        fails.append("the executor asks the WOQ table itself instead of moe_pp_batched_woq_arm_runs")
    if lam.count(WOQ_NVFP4_LINE) != 1 or len(re.findall(r"\bpp_woq_nvfp4 =(?!=)", lam)) != 1:
        fails.append(f"the executor does not name NVFP4's WOQ arm once as `{WOQ_NVFP4_LINE}`")
    for call, cond in ((NVFP4_REPACK, "pp_woq_nvfp4"), (NVFP4_GEMM, "pp_woq_nvfp4"), (MXFP4_WOQ_GEMM, "pp_woq_arm")):
        at = lam.find(call)
        got = (enclosing_if_condition(lam, at) or "").strip() if at >= 0 else None
        if lam.count(call) != 1 or got != cond:
            fails.append(f"`{call}` is not called once in the executor, under `if ({cond})` (got {got!r})")
    planes = lam.find(NVFP4_PLANES)
    if lam.count(NVFP4_PLANES) != 1 or (enclosing_if_condition(lam, planes) or "").strip() != "pp_woq_nvfp4":
        fails.append(f"the executor does not ask {NVFP4_PLANES[:-1]} once, under `if (pp_woq_nvfp4)`")
    for pin, what in ((NVFP4_GEMM_CALL, "NVFP4's WOQ GEMM with its operands in order"),
                      (NVFP4_SCALES_INIT, "NVFP4's first scale plane at the dense layout's scale offset"),
                      (NVFP4_REPACK_CALL, "NVFP4's repack writing the nibble and scale planes from their own bases"),
                      (NVFP4_BLOCK_ASSERT, "the static_assert tying the header's NVFP4 constants to ggml-common.h"),
                      (NVFP4_SIZES_ASSERT, "the assert that the dense planes are the admission's per-expert sizes"),
                      (NVFP4_USED_ASSERT, "the assert that the dense planes end inside the admitted slots")):
        if lam.count(pin) != 1:
            fails.append(f"the executor does not hold {what} once: `{pin}`")
    at_planes, at_sizes, at_used = (lam.find(NVFP4_PLANES), lam.find(NVFP4_SIZES_ASSERT), lam.find(NVFP4_USED_ASSERT))
    if not 0 <= at_planes < at_sizes < at_used:
        fails.append("the dense planes' asserts do not follow the one call that fills them")
    for const in NVFP4_HEADER_CONSTS:
        if tables.count(const) != 1:
            fails.append(f"moe-mmvq-tables.hpp does not name `{const}` once")
    helper = one_definition(tables, NVFP4_PLANES[:-1]) or ""
    for term in NVFP4_HELPER_TERMS:
        if term not in helper:
            fails.append(f"{NVFP4_PLANES[:-1]} does not lay the planes out with `{term}` (the header's named "
                         "constants, the 256-byte scale boundary)")
    switch = one_definition(sycl, NVFP4_SWITCH)
    if switch is None:
        fails.append(f"{NVFP4_SWITCH} is not defined exactly once in ggml-sycl.cpp")
    else:
        for term in NVFP4_SWITCH_TERMS:
            if term not in switch:
                fails.append(f"{NVFP4_SWITCH} does not hold `{term}`")
        head = sycl.find(NVFP4_SWITCH_HEAD)
        if head < 0 or "GGML_SYCL_DNNL" not in directive_conditions_at(sycl, head):
            fails.append(f"{NVFP4_SWITCH} is not defined under #if GGML_SYCL_DNNL, where the oneDNN wrapper is")
    spelled = sycl.count(f'"{NVFP4_KNOB}"')
    if spelled != 1:
        fails.append(f'"{NVFP4_KNOB}" is spelled {spelled} times in ggml-sycl.cpp, want 1 (the switch\'s one read)')
    if NVFP4_KNOB_ROW not in s["catalog"]:
        fails.append(f"docs/backend/sycl-env-vars.md has no `{NVFP4_KNOB_ROW}` row")
    return fails


def claim_v_device_arm(s):
    fails = []
    cmake, test = s["cmake"], s["device_test"]
    for reg, what in ((DEVICE_REG_WOQ, "the WOQ arm's"), (DEVICE_REG_F16, "the f16 arm's NVFP4")):
        if cmake.count(reg) != 1:
            fails.append(f"CMakeLists.txt does not hold {what} registration once as `{reg}`")
    commands = cmake.count(DEVICE_REG_COMMAND)
    if commands != 2:
        fails.append(f"CMakeLists.txt registers test-moe-pp-batched-dequant {commands} times, want the two above")
    expect = one_definition(test, "expect_woq_arm")
    if expect != ARM_EXPECT_BODY:
        fails.append(f"expect_woq_arm is not `{ARM_EXPECT_BODY}`, the flag's arm (got {expect!r})")
    env = one_definition(test, ARM_ENV_FN) or ""
    for term in ARM_ENV_TERMS:
        if term not in env:
            fails.append(f"{ARM_ENV_FN} does not read the backend's switches as the backend does (`{term}`)")
    main = one_definition(test, "main") or ""
    at_set, at_check, at_backend = main.find(ARM_SET), main.find(ARM_CHECK), main.find(ARM_BACKEND_FIRST)
    if main.count(ARM_SET) != 1 or main.count(ARM_CHECK) != 1 or not 0 <= at_set < at_check < at_backend:
        fails.append("main does not compare --arm with the environment once, after it reads the flag and before the "
                     "backend is touched")
    else:
        open_at = at_check + len(ARM_CHECK) - 1
        block = main[open_at : match_close(main, open_at)]
        if not block.startswith("{ std::fprintf(stderr,") or not block.endswith(" return 1; }"):
            fails.append("a flag the environment disagrees with does not fail the run: the check's block is "
                         f"`{block}`")
    if test.count(ARM_CHILD) != 1:
        fails.append("a child case is not run with the parent's --arm, so its own check would read another arm")
    hot = one_definition(test, "make_hot_case") or ""
    if test.count(HOT_GEMM_GROUPS) != 1 or HOT_GEMM_GROUPS not in hot:
        fails.append(f"the hot-expert cases do not ask for two GEMM groups (`{HOT_GEMM_GROUPS}` in make_hot_case)")
    run = one_definition(test, "run_case") or ""
    if GEMM_GROUPS_READ not in run or GEMM_GROUPS_CHECK not in run:
        fails.append("run_case does not read gemm_groups= from the executor trace and fail a case under its minimum")
    return fails


RING_CLAIM_GUARD = (
    "if (plan == nullptr && "
    "(ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(device) == 0 || "
    "ggml_sycl::unified_cache_get_planned_pp_moe_onednn_ring_depth(device) == 0)) { return false; }"
)

DEVICE_PART_RING_GUARD = (
    "if (ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(device) == 0 || "
    "ggml_sycl::unified_cache_get_planned_pp_moe_onednn_ring_depth(device) == 0) { return false; }"
)


def claim_w_ring_claim_guard(s):
    fails = []
    claim = claim_predicate_body(s["sycl"])
    if claim is None:
        fails.append("the plan-taking ggml_sycl_moe_pp_onednn_batched_claims_tensor definition was not found")
    elif RING_CLAIM_GUARD not in claim:
        fails.append("the dispatch-time claim (plan == nullptr) does not refuse when no PP MoE ring is planned "
                     "(weight_slot_bytes == 0 || ring_depth == 0)")
    device_part = one_definition(s["sycl"], "ggml_sycl_moe_pp_onednn_batched_claims_device_part")
    if device_part is None:
        fails.append("ggml_sycl_moe_pp_onednn_batched_claims_device_part definition was not found")
    elif DEVICE_PART_RING_GUARD not in device_part:
        fails.append("ggml_sycl_moe_pp_onednn_batched_claims_device_part does not refuse when no PP MoE ring is planned "
                     "(weight_slot_bytes == 0 || ring_depth == 0)")
    return fails


# The f16 arm's batched dequant carries its experts' source pointers to the kernel as argument bytes, at most
# GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS per launch, a phase's experts in launches of that many. A deferred expert's ring
# slot is known only after its window is staged, so a device table of those pointers needs an upload per window: a
# copy from a host vector, which mem_copy stages through a pinned allocation, queued between the window's barrier and
# its dequant, with the dequant waiting on it. With that upload, Qwen3.8's prompt on the B70 (IQ4_NL experts, a
# 4065-token prompt) ran at 154-155 t/s; without it, at 207 t/s. The executor keeps one copy, the packed-row table's,
# once per op.
DEQUANT_CAP = "constexpr size_t GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS = 128;"
DEQUANT_PHASE = "auto dequant_phase_batched = [&]("
DEQUANT_SRCS = "std::array<const void *, GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS> dequant_srcs{};"
DEQUANT_CHUNK = "for (size_t first = phase_begin; first < phase_end; first += dequant_srcs.size()) {"
DEQUANT_COUNT = "const size_t count = std::min(dequant_srcs.size(), phase_end - first);"
DEQUANT_FILL = "dequant_srcs[i] = expert.ptr;"
DEQUANT_DST = "sycl::half * const first_weights = phase_weights + (first - phase_begin) * weight_elems;"
DEQUANT_CALL = ("ggml_sycl_dequant_batch_to_fp16( profiled_queue, src0->type, phase_layout, dequant_srcs.data(), "
                "count, first_weights, static_cast<int64_t>(weight_elems), ne00, ne01, {});")
DEQUANT_DECLINE = "if (!batched) { return first; } ++phase_launches;"
DEQUANT_CALLER = ("const size_t batched_end = dequant_phase_batched(phase.begin, phase.end, phase_weights, "
                  "phase_launches); for (size_t i = batched_end; i < phase.end; ++i) {")
# After the per-expert dequant, the phase loop adds the experts the batched launches took (from the phase's start to
# where dequant_phase_batched stopped) to the executor trace's batched_dequant=. A declined launch leaves its experts
# to the per-expert dequant, whose output is the same, so the wide-phase device case reads that count and fails
# unless it is every expert.
DEQUANT_COUNTED = "pp_batched_dequant_experts += batched_end - phase.begin;"
WIDE_DEQUANT_READ = 'g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "batched_dequant=")'
WIDE_DEQUANT_CHECK = 'batched_dequant != size_t(n_experts) ? "FAIL: per-expert-dequant" :'
WIDE_DEQUANT_PASS = "return passed && aos == 1 && batched_dequant == size_t(n_experts) && mismatches == 0;"
DEQUANT_TABLE = "struct dequant_src_table { const void * ptr[GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS];"
DEQUANT_TABLE_BOUND = "static_assert(sizeof(dequant_src_table) <= 1024,"
DEQUANT_REFUSE_N = "n_experts == 0 || n_experts > GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS"
DEQUANT_TABLE_FILL = "if (srcs[e] == nullptr) { return std::nullopt; } table.ptr[e] = srcs[e];"
# What the dequant may not do between a window's barrier and its kernels: copy, allocate, build a heap vector, wait.
DEQUANT_FORBIDDEN = ("memcpy", "mem_copy", "scoped_unified_queue_temp", "unified_alloc", "std::vector", "wait(",
                     "wait_and_throw", "pp_stream_windowed")


def dequant_phase_body(lam):
    at = lam.find(DEQUANT_PHASE)
    if at < 0:
        return None
    open_pos = lam.find("{", lam.find(") -> size_t", at))
    close = match_close(lam, open_pos) if open_pos >= 0 else -1
    return lam[open_pos:close] if close > 0 else None


def claim_x_dequant_srcs_by_value(s):
    fails = []
    lam = lambda_body(s["sycl"]) or ""
    for gone in ("dequant_src_ptrs_dev", "scoped_unified_queue_temp<const void *>", "host_dequant_ptrs"):
        if gone in lam:
            fails.append(f"the executor still keeps `{gone}`: a device table of dequant source pointers")
    copies = lam.count("ggml_sycl_safe_memcpy(")
    if copies != 1:
        fails.append(f"the executor makes {copies} ggml_sycl_safe_memcpy calls, want 1 (the packed-row table, once)")
    body = dequant_phase_body(lam)
    if body is None:
        fails.append(f"`{DEQUANT_PHASE} ...) -> size_t` was not found in the executor")
    else:
        for bad in DEQUANT_FORBIDDEN:
            if bad in body:
                fails.append(f"dequant_phase_batched contains `{bad}`: the batched dequant must queue only kernels")
        steps = (DEQUANT_SRCS, DEQUANT_CHUNK, DEQUANT_COUNT, DEQUANT_FILL, DEQUANT_DST, DEQUANT_CALL, DEQUANT_DECLINE)
        at = 0
        for step in steps:
            found = body.find(step, at)
            if found < 0:
                fails.append(f"dequant_phase_batched lacks, in order: `{step}`")
                break
            at = found + len(step)
        if body.count("ggml_sycl_dequant_batch_to_fp16(") != 1:
            fails.append("dequant_phase_batched does not make exactly one ggml_sycl_dequant_batch_to_fp16 call")
    if lam.count(DEQUANT_CALLER) != 1:
        fails.append("the phase loop does not run the per-expert dequant from where dequant_phase_batched stopped")
    if lam.count(DEQUANT_COUNTED) != 1 or not 0 <= lam.find(DEQUANT_CALLER) < lam.find(DEQUANT_COUNTED):
        fails.append(f"the phase loop does not count, once and after the per-expert dequant, the experts the batched "
                     f"launches took (`{DEQUANT_COUNTED}`)")
    wide = one_definition(s["device_test"], "run_wide_phase_case") or ""
    for term in (WIDE_DEQUANT_READ, WIDE_DEQUANT_CHECK, WIDE_DEQUANT_PASS):
        if term not in wide:
            fails.append(f"run_wide_phase_case does not fail unless the batched dequant took every expert (`{term}`)")
    if DEQUANT_CAP not in s["convert_h"]:
        fails.append(f"convert.hpp does not declare `{DEQUANT_CAP}`")
    if DEQUANT_TABLE not in s["convert"] or DEQUANT_TABLE_BOUND not in s["convert"]:
        fails.append("convert.cpp has no dequant_src_table of GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS pointers bounded to "
                     "1 KiB of kernel arguments")
    batch = one_definition(s["convert"], "ggml_sycl_dequant_batch_to_fp16") or ""
    if DEQUANT_REFUSE_N not in batch:
        fails.append("ggml_sycl_dequant_batch_to_fp16 does not refuse zero experts or more than the table holds")
    if DEQUANT_TABLE_FILL not in batch:
        fails.append("ggml_sycl_dequant_batch_to_fp16 does not copy each non-null source into its by-value table")
    return fails


CLAIMS = {
    "a": claim_a_one_table,
    "b": claim_b_table_types,
    "c": claim_c_q4k_fallback,
    "d": claim_d_decode_terms,
    "e": claim_e_refusal_enum,
    "f": claim_f_first_run_line,
    "g": claim_g_labels,
    "h": claim_h_capability,
    "i": claim_i_slot,
    "j": claim_j_knob,
    "k": claim_k_expert_entries,
    "l": claim_l_f16_knob,
    "m": claim_m_chain,
    "n": claim_n_dequant_label,
    "o": claim_o_device_coverage,
    "p": claim_p_device_counts,
    "q": claim_q_group_knob,
    "r": claim_r_failure_drain,
    "s": claim_s_staged_type,
    "t": claim_t_ring_consumer,
    "u": claim_u_woq_arm,
    "v": claim_v_device_arm,
    "w": claim_w_ring_claim_guard,
    "x": claim_x_dequant_srcs_by_value,
}


@pytest.fixture(scope="module")
def sources():
    return load()


@pytest.mark.parametrize("claim", sorted(CLAIMS))
def test_claim_holds(sources, claim):
    fails = CLAIMS[claim](sources)
    assert not fails, f"claim ({claim}) failed:\n  " + "\n  ".join(fails)


# (claim, file, old, new). `old` is matched in the squeezed, comment-stripped text and must occur in it.
MUTANTS = [
    ("a", "sycl", "ggml_sycl_moe_pp_batched_takes_layout(weight->type, planned_layout)",
     "weight->type == GGML_TYPE_MXFP4 && ggml_sycl_moe_pp_batched_takes_layout(weight->type, planned_layout)"),
    ("a", "sycl", "const bool pp_batched_candidate =",
     "const bool pp_batched_candidate = src0->type == GGML_TYPE_MXFP4 &&"),
    ("a", "sycl", "!pp_batched_candidate", "!pp_mxfp4_soa_f16_candidate"),
    # Anchored on the f16 table's IQ4_XS + NVFP4 pair: moe_mmvq_batched_dispatch_supports_layout also names IQ4_XS,
    # and replace() mutates only the first occurrence.
    ("b", "tables", "case GGML_TYPE_IQ4_XS: case GGML_TYPE_NVFP4:", "case GGML_TYPE_NVFP4:"),
    ("b", "tables", "case GGML_TYPE_MXFP4: return layout == GGML_LAYOUT_SOA;",
     "case GGML_TYPE_MXFP4: return layout == GGML_LAYOUT_AOS;"),
    ("b", "tables", "case GGML_TYPE_IQ4_XS: case GGML_TYPE_NVFP4:",
     "case GGML_TYPE_IQ4_XS: case GGML_TYPE_NVFP4: case GGML_TYPE_Q1_0:"),
    # Anchored on the f16 table's last SOA case: the MMVQ executor and capability tables answer Q8_0 with the same
    # expression, and replace() mutates only the first occurrence.
    ("b", "tables", "case GGML_TYPE_Q6_K: return layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA;",
     "case GGML_TYPE_Q6_K: return layout == GGML_LAYOUT_AOS;"),
    ("b", "convert", "return dequantize_row_q6_K_sycl_reorder;", "return nullptr;"),
    ("b", "sycl", "if (pp_q8_0_soa(expert)) {", "if (false) {"),
    ("b", "sycl", "} else if (!pp_q8_0_soa(expert)) {", "} else {"),
    # One converter for every expert, from the first one's layout (the shape before llama.cpp-3460).
    ("b", "sycl", "ggml_get_to_fp16_sycl_for_layout(src0->type, expert.layout);",
     "ggml_get_to_fp16_sycl_for_layout(src0->type, active_experts.front().layout);"),
    ("c", "sycl", "const bool device_weight_cpu_fallback = (src0->type == GGML_TYPE_Q4_K);",
     "const bool device_weight_cpu_fallback = (src0->type == GGML_TYPE_Q4_K) && "
     "!pp_onednn_batched_route_claims_prompt;"),
    ("c", "sycl", "!exact_layout_override && !pp_onednn_batched_route_claims_prompt;", "!exact_layout_override;"),
    ("d", "sycl", "const bool moe_hybrid_with_plan = ne12 == 1 || selected_hybrid_route;",
     "const bool moe_hybrid_with_plan = selected_hybrid_route;"),
    ("d", "sycl", "const bool pp_onednn_batched_claims_op = ne12 > 1 && ",
     "const bool pp_onednn_batched_claims_op = "),
    ("d", "sycl", "if (ids->ne[1] <= 1) { return trace_batched_skip(",
     "if (ids->ne[1] < 1) { return trace_batched_skip("),
    ("e", "sycl", "return trace_batched_skip(moe_pp_batched_refusal::NO_ACTIVE_EXPERTS",
     'return trace_batched_skip("no-active-experts"); '
     "return trace_batched_skip(moe_pp_batched_refusal::NO_ACTIVE_EXPERTS"),
    ("e", "sycl", "ggml_sycl_moe_pp_batched_refusal_first(ctx.device, refusal)", "true"),
    ("e", "tables", "case moe_pp_batched_refusal::GEMM:", ""),
    ("e", "tables", "ROW_MAP_STAGING, COUNT", "ROW_MAP_STAGING"),
    ("e", "sycl", "static_assert(static_cast<uint32_t>(moe_pp_batched_refusal::COUNT) <= 32,",
     "static_assert(true,"),
    ("e", "sycl", "refusal >= moe_pp_batched_refusal::COUNT", "false"),
    # A post-claim cause left trace-only, and a precheck cause printed without the trace knob.
    ("e", "tables", "case moe_pp_batched_refusal::EXPERT_NOT_LOCAL: case moe_pp_batched_refusal::EXPERT_LAYOUT:",
     "case moe_pp_batched_refusal::EXPERT_LAYOUT:"),
    ("e", "tables", "case moe_pp_batched_refusal::GEMM: return true;",
     "case moe_pp_batched_refusal::GEMM: case moe_pp_batched_refusal::DECODE: return true;"),
    ("e", "sycl", "(pp_f16_batched_trace || moe_pp_batched_refusal_after_claim(refusal) || pp_staged_experts > 0 || "
     "pp_onednn_batched_claims_staged_layer) &&", "pp_f16_batched_trace &&"),
    ("e", "sycl", "(pp_f16_batched_trace || moe_pp_batched_refusal_after_claim(refusal) || pp_staged_experts > 0 || "
     "pp_onednn_batched_claims_staged_layer) &&",
     "(true || moe_pp_batched_refusal_after_claim(refusal) || pp_staged_experts > 0 || "
     "pp_onednn_batched_claims_staged_layer) &&"),
    # A decline after a staged slot left quiet when its cause is a precheck (llama.cpp-3460).
    ("e", "sycl", "|| pp_staged_experts > 0 || pp_onednn_batched_claims_staged_layer) &&",
     "|| pp_onednn_batched_claims_staged_layer) &&"),
    # A precheck decline on a weight the ring staged in full left quiet (llama.cpp-3460).
    ("e", "sycl", "|| pp_staged_experts > 0 || pp_onednn_batched_claims_staged_layer) &&",
     "|| pp_staged_experts > 0) &&"),
    ("f", "sycl", "if (ggml_sycl_moe_pp_batched_first_run(ctx.device, src0->type, route_layout))", "if (true)"),
    ("f", "sycl", "ggml_sycl_moe_pp_batched_first_run(ctx.device, src0->type, route_layout)",
     "ggml_sycl_moe_pp_batched_first_run(ctx.device, src0->type, GGML_LAYOUT_AOS)"),
    ("f", "sycl", "planned_weight_slot=", "planned_weight="),
    ("g", "sycl", 'pp_mxfp4_labels ? "mxfp4.pp.stage.act" : "moe.pp.stage.act"', '"moe.pp.stage.act"'),
    ("g", "sycl", "const bool pp_profile = pp_mxfp4_labels && mxfp4_pp_batched_profile_enabled();",
     "const bool pp_profile = mxfp4_pp_batched_profile_enabled();"),
    ("g", "gemm", 'label_name ? label_name : "mulmat.onednn_gemm.execute"', '"mulmat.onednn_gemm.execute"'),
    ("h", "sycl", "phase == moe_route_phase::PROMPT && ggml_sycl_moe_pp_batched_takes_layout(",
     "ggml_sycl_moe_pp_batched_takes_layout("),
    ("h", "sycl", "->ne[1] > 1 && ggml_sycl_moe_pp_onednn_batched_claims_tensor(",
     "ggml_sycl_moe_pp_onednn_batched_claims_tensor("),
    ("h", "sycl", " && !ggml_sycl_moe_pp_batched_admits_op(op, device) &&", " &&"),
    # The widening back, the admission asked for every expert, and the groups sized from the request, not the slot.
    ("i", "sycl", PLAN_SITE_HEAD,
     "in.pp_moe_onednn_weight_slot_bytes = std::max(inventory->pp_moe_onednn_weight_slot_bytes, "
     "size_t(inventory->n_expert) << 20);"),
    # The stage widens what the helper published, or keeps a value of its own instead.
    ("i", "sycl", STAGE_KEEPS,
     "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = std::max(published.pp_moe_onednn_weight_slot_bytes, "
     "size_t(inventory->n_expert) << 20);"),
    ("i", "sycl", STAGE_PUBLISH, "const ggml_sycl_inventory_planner_inputs published = {};"),
    # A kept ring's put-back that widens, that writes a snapshot not taken from the slot, that has no snapshot, or
    # that is written again outside the snapshot's struct.
    ("i", "sycl", RING_PUT_BACK_SLOT,
     "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = std::max(inventory_weight_slot_bytes, size_t(1) << 20);"),
    ("i", "sycl", RING_SNAPSHOT_SLOT,
     "published.inventory_weight_slot_bytes = g_tensor_inventory_pp_moe_onednn_weight_slot_bytes * 2;"),
    ("i", "sycl", RING_SNAPSHOT_SLOT, ""),
    ("i", "sycl", STAGE_KEEPS, STAGE_KEEPS + " " + RING_PUT_BACK_SLOT),
    ("i", "sycl", "weight_bytes = f16_expert_bytes;", "weight_bytes = f16_expert_bytes * active_count;"),
    ("i", "sycl", "moe_pp_batched_f16_plan_groups(reserved.weight_size, ",
     "moe_pp_batched_f16_plan_groups(weight_bytes * active_count, "),
    ("j", "sycl", "ggml_sycl_moe_pp_f16_batched_aos_enabled()", "true"),
    ("j", "tables", "if (type != GGML_TYPE_MXFP4 && !aos_enabled)", "if (layout == GGML_LAYOUT_AOS && !aos_enabled)"),
    ("j", "common", "return env == nullptr || std::atoi(env) != 0; }(); return aos_enabled;",
     "return env != nullptr && std::atoi(env) != 0; }(); return aos_enabled;"),
    ("k", "tables", "|| !device_buffer || layout == GGML_LAYOUT_AOS;", "|| layout == GGML_LAYOUT_AOS;"),
    ("k", "sycl", "weight->buffer != nullptr && !ggml_backend_buffer_is_host(weight->buffer);", "false;"),
    ("k", "sycl",
     "if (!moe_pp_batched_has_expert_entries(weight->type, planned_layout, device_buffer)) { return false; }", ""),
    ("e", "sycl", "warn_batched_refusal(moe_pp_batched_refusal::GEMM, what);", ""),
    ("e", "sycl", "warn_batched_refusal(refusal, detail);", ""),
    ("h", "sycl", "if (!plan.all_experts_on_device(src0->name, n_experts, device)) { return false; }", ""),
    ("h", "sycl",
     "= plan.find_expert_entry(layer_id, static_cast<int>(e), role); if (!placement || !placement->on_device ||",
     "= plan.find_expert_entry(layer_id, static_cast<int>(e), role); if (!placement ||"),
    ("j", "sycl", f"{{ {KNOB_CONST}, &g_ggml_sycl_moe_pp_f16_batched_aos, 1 }},", ""),
    ("j", "sycl", "g_ggml_sycl_moe_pp_f16_batched_aos = ggml_sycl_moe_pp_f16_batched_aos_enabled() ? 1 : 0;", ""),
    ("j", "catalog", f"| `{KNOB}=0` |", f"| `{KNOB}` |"),
    ("l", "sycl", "if (!ggml_sycl_moe_pp_onednn_f16_enabled()) { return false; }", ""),
    ("l", "sycl", " && ggml_sycl_moe_pp_onednn_f16_enabled();", ";"),
    ("l", "common", 'std::getenv("GGML_SYCL_MOE_PP_ONEDNN_F16"); return env == nullptr || std::atoi(env) != 0;',
     'std::getenv("GGML_SYCL_MOE_PP_ONEDNN_F16"); return env != nullptr && std::atoi(env) != 0;'),
    # The wait on the half's readers gone, made a host wait, or the readers never recorded; both halves one.
    ("m", "sycl", "stream->ext_oneapi_submit_barrier(half_readers[phase.buffer]);", ""),
    ("m", "sycl", "stream->ext_oneapi_submit_barrier(half_readers[phase.buffer]);",
     "sycl::event::wait(half_readers[phase.buffer]);"),
    ("m", "sycl", "half_readers[phase.buffer].push_back(*group_event);", ""),
    ("m", "sycl", PHASE_OFFSET, "const size_t phase_offset = 0; sycl::half * phase_weights = batched_weights;"),
    ("m", "tables", "plan.buffers = fit >= 2 ? 2 : 1;", "plan.buffers = 1;"),
    # Every phase reuses a buffer again (the one-group serialization back); the wait taken whatever the predicate
    # says; the offset taken from the buffer whatever the predicate says; the offset never by buffer; the bound gone.
    ("m", "tables", "{ return groups.groups != 1; }", "{ return true; }"),
    ("m", "tables", "? phase_buffer * half_elems : phase_begin * weight_elems;", "? phase_begin * weight_elems : "
     "phase_begin * weight_elems;"),
    ("m", "sycl", "if (moe_pp_batched_phases_reuse_buffers(f16_groups) && !half_readers[phase.buffer].empty())",
     "if (!half_readers[phase.buffer].empty())"),
    ("m", "sycl", PHASE_OFFSET, "const size_t phase_offset = phase.buffer * half_elems; "
     "sycl::half * phase_weights = batched_weights + phase_offset;"),
    ("m", "sycl", PHASE_BOUND, ""),
    # The bound re-deriving the offset from the two pointers instead of reading the helper's result.
    ("m", "sycl", PHASE_BOUND, "GGML_ASSERT(pp_woq_arm || (static_cast<size_t>(phase_weights - batched_weights) + "
     "(phase.end - phase.begin) * weight_elems) * sizeof(sycl::half) <= reserved.weight_size);"),
    # The route log's weight figure: one window's buffers whatever the predicate says, the plan re-derived there.
    ("m", "sycl", WEIGHT_USED, "const size_t weight_used_bytes = pp_woq_nvfp4 ? nvfp4_planes.used_bytes : "
     "pp_woq_arm ? weight_bytes : phase_buffers * half_elems * sizeof(sycl::half);"),
    # NVFP4's figure taken as the slots it asked for, not the dense planes it used.
    ("m", "sycl", "pp_woq_nvfp4 ? nvfp4_planes.used_bytes : pp_woq_arm ? weight_bytes :",
     "pp_woq_arm ? weight_bytes :"),
    ("m", "sycl", "f16_used_elems = moe_pp_batched_phases_reuse_buffers(f16_groups) ?",
     "f16_used_elems = f16_groups.groups != 1 ?"),
    ("m", "sycl", "phase_buffers * half_elems : active_count * weight_elems;",
     "phase_buffers * half_elems : phase_buffers * half_elems;"),
    # A second definition of either function, beside the first or in the executor's file.
    ("m", "tables", "inline bool moe_pp_batched_phases_reuse_buffers(",
     "inline bool moe_pp_batched_phases_reuse_buffers(const moe_pp_batched_f16_groups & groups, int) { "
     "return groups.groups != 1; } inline bool moe_pp_batched_phases_reuse_buffers("),
    ("m", "tables", "inline size_t moe_pp_batched_phase_weight_offset(",
     "inline size_t moe_pp_batched_phase_weight_offset(int) { return 0; } "
     "inline size_t moe_pp_batched_phase_weight_offset("),
    ("m", "sycl", "static size_t g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = 0;",
     "static size_t moe_pp_batched_phase_weight_offset(size_t b) { return b; } "
     "static size_t g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = 0;"),
    # The wait on the other half's readers; a host wait after the phase loop, outside the compare arm.
    ("m", "sycl", "stream->ext_oneapi_submit_barrier(half_readers[phase.buffer]);",
     "stream->ext_oneapi_submit_barrier(half_readers[1 - phase.buffer]);"),
    ("m", "sycl", "gemm_profile_end = ggml_sycl_submit_marker<class mxfp4_pp_profile_gemm_end_marker>(*stream);",
     "gemm_profile_end = ggml_sycl_submit_marker<class mxfp4_pp_profile_gemm_end_marker>(*stream); stream->wait();"),
    ("n", "sycl", "ggml_sycl_moe_pp_dequant_label(src0->type)",
     'std::string("moe.pp.dequant.") + ggml_type_name(src0->type)'),
    ("n", "sycl", "static const std::array<std::string, GGML_TYPE_COUNT> names = []() {",
     "const std::array<std::string, GGML_TYPE_COUNT> names = []() {"),
    ("b", "tables", "case GGML_TYPE_Q2_0: case GGML_TYPE_Q4_1:",
     "case GGML_TYPE_Q2_0: case GGML_TYPE_Q4_1: case GGML_TYPE_TQ2_0:"),
    ("o", "device_test", "GGML_TYPE_IQ4_NL,", ""),
    ("o", "device_test", "constexpr ggml_type k_types[] = {", "constexpr ggml_type k_types[] = { GGML_TYPE_IQ1_S,"),
    ("o", "ggml_c", "type == GGML_TYPE_IQ1_S;", "type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M;"),
    ("p", "device_test", 'g_log.count_since(from, { "[PP-MOE] device=", type_field.c_str() })',
     'g_log.count_since(0, { "[PP-MOE] device=", type_field.c_str() })'),
    ("p", "device_test", "pp_moe != (first_of_type ? 1u : 0u) || pp_total != 1", "pp_moe != 1"),
    ("p", "sycl", "if (batched_log.fetch_add(1, std::memory_order_relaxed) < 96)",
     "if (batched_log.fetch_add(1, std::memory_order_relaxed) < 64)"),
    ("p", "device_test", "static_assert(k_cases <= k_route_log_cap,", "static_assert(true,"),
    ("i", "sycl", "static size_t g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = 0;",
     "static size_t g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = 0; "
     "static size_t g_tensor_inventory_pp_moe_onednn_scratch_bytes = 0;"),
    # The n_expert x align256 widening re-added at the planner site, on the global or on the call's argument.
    ("i", "sycl", PLAN_SITE_HEAD,
     PLAN_SITE_HEAD + " g_tensor_inventory_pp_moe_onednn_weight_slot_bytes = std::max("
     "g_tensor_inventory_pp_moe_onednn_weight_slot_bytes, ((f16_bytes + 255) & ~static_cast<size_t>(255)) * "
     "static_cast<size_t>(inventory->n_expert));"),
    ("i", "sycl", PLAN_SITE_CALL,
     "unified_cache_set_planned_pp_moe_onednn_scratch( ctx->device, ((f16_bytes + 255) & ~static_cast<size_t>(255)) * "
     "static_cast<size_t>(inventory->n_expert),"),
    ("q", "common", "value < 1 || value > 1024", "value < 1"),
    ("q", "sycl", f"{{ {GROUP_KNOB_CONST}, &g_ggml_sycl_moe_pp_f16_group_experts_max, 0 }},", ""),
    ("q", "catalog", f"| `{GROUP_KNOB}=<1..1024>` |", f"| `{GROUP_KNOB}` |"),
    ("q", "sycl", 'out=%.1fMB " "groups=%zu', 'out=%.1fMB " "phases=%zu'),
    ("q", "device_test", "groups < k_min_groups", "groups < 1"),
    # No single-expert case; no child run; the cap set for the whole run; the child's cap never set; a loose count.
    ("q", "device_test", GROUP_CAPS, "constexpr int k_group_caps[] = { 3 };"),
    ("q", "device_test", 'if (!run_child_case("--group-cap", cap)) {', "if (false) {"),
    ("q", "device_test", 'setenv("GGML_SYCL_MOE_ROUTE_LOG", "1", 1);',
     f'setenv("GGML_SYCL_MOE_ROUTE_LOG", "1", 1); setenv("{GROUP_KNOB}", "3", 1);'),
    ("q", "device_test", f'setenv("{GROUP_KNOB}", argv[2], 1);', ""),
    ("q", "device_test", GROUP_EXACT, "groups < want_groups"),
    # A waited child passes whatever its status; the child exits 0 on a failed case; a failed child is not counted.
    ("q", "device_test", "if (waited && WIFEXITED(status) && WEXITSTATUS(status) == 0) {", "if (waited) {"),
    ("q", "device_test", "true, group_cap) ? 0 : 1;", "true, group_cap) ? 0 : 0;"),
    ("q", "device_test", 'if (!run_child_case("--group-cap", cap)) { ++failed; }',
     'if (!run_child_case("--group-cap", cap)) { }'),
    # No barrier on the GEMMs; the scratch released before the barrier; the leases not held; the hold holds none.
    ("r", "sycl", FAIL_BARRIER, "const sycl::event drained = queue.ext_oneapi_submit_barrier();"),
    ("r", "sycl", FAIL_BARRIER + " " + FAIL_RETAIN + " " + CLAIM_RELEASE,
     CLAIM_RELEASE + " " + FAIL_BARRIER + " " + FAIL_RETAIN),
    ("r", "sycl", FAIL_RETAIN, ""),
    # The failure path no longer drains, or keeps its own copy of the drain beside the helper.
    ("r", "sycl", DRAIN_CALL, "if (tiled_claimed_op) {"),
    ("r", "sycl", DRAIN_CALL, FAIL_BARRIER + " " + DRAIN_CALL),
    ("r", "sycl", "ggml_sycl::retain_handles_until_event_or_keep(leases, until);", ""),
    ("s", "tables", "moe_mmvq_admission_supports_type(type) && moe_pp_batched_f16_supports_layout(",
     "moe_pp_batched_f16_supports_layout("),
    ("s", "tables", "{ return moe_mmvq_admission_supports_type(type) && ",
     "{ return !ggml_sycl::moe_type_has_immutable_host_recipe(type) && moe_mmvq_admission_supports_type(type) && "),
    ("s", "tables", "&& moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_AOS); }",
     "&& moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_SOA); }"),
    ("s", "sycl", STAGED_CLAIM_HEAD, "planned = plan != nullptr && moe_mmvq_admission_supports_type(weight->type) && "),
    ("s", "sycl", STAGED_CLAIM_HEAD,
     STAGED_CLAIM_HEAD + "moe_pp_batched_f16_supports_layout(weight->type, GGML_LAYOUT_AOS) && "),
    ("s", "sycl", CLAIMS_STAGED_TYPE_BODY, "{ return moe_pp_batched_takes_staged_type(type); }"),
    ("s", "sycl", CLAIMS_STAGED_TYPE_BODY,
     CLAIMS_STAGED_TYPE_BODY.replace("moe_pp_batched_takes_staged_type(type)",
                                     "moe_mmvq_admission_supports_type(type)")),
    ("s", "cost", "if (!moe_pp_batched_takes_staged_type(t)) {",
     "if (!moe_pp_batched_f16_supports_layout(t, GGML_LAYOUT_AOS)) {"),
    ("s", "cost", SEED_MXFP4, SEED_MXFP4 + " if (t == GGML_TYPE_IQ4_XS) { return 5000.0; }"),
    ("s", "cost", SEED_NVFP4, ""),
    ("s", "cost", SEED_GATE, ""),
    # The predicate drops the f16 table or asks the knobs; the consumer asks the knob-reading claim; the gate is gone;
    # the gate keeps the depth; the gate moves after the slots are sized.
    ("t", "tables", " || moe_pp_batched_f16_supports_layout(type, mode)) { return true; }", ") { return true; }"),
    ("t", "tables", "if (moe_pp_batched_woq_supports_layout(type, mode) ||",
     "if (moe_pp_batched_supports_layout(type, mode, false, false) ||"),
    ("t", "sycl", "moe_pp_onednn_ring_serves_type(t.type)", "ggml_sycl_moe_pp_batched_takes_type(t.type)"),
    ("t", "sycl", RING_GATE, "if (false) {"),
    ("t", "sycl", "in.pp_moe_onednn_weight_slot_bytes = 0; in.pp_moe_onednn_ring_depth = 0; } const uint32_t n_ubatch",
     "in.pp_moe_onednn_weight_slot_bytes = 0; } const uint32_t n_ubatch"),
    ("t", "sycl", PLAN_SITE_HEAD,
     PLAN_SITE_HEAD + " (void) ggml_sycl::pp_moe_onednn_slots_at(0, 0, 0, 0, 0, nullptr, nullptr);"),
    # NVFP4's WOQ row dropped, widened to SOA, or keyed on a negation.
    ("b", "tables", " || (type == GGML_TYPE_NVFP4 && layout == GGML_LAYOUT_AOS)", ""),
    ("b", "tables", "(type == GGML_TYPE_NVFP4 && layout == GGML_LAYOUT_AOS)",
     "(type == GGML_TYPE_NVFP4 && (layout == GGML_LAYOUT_AOS || layout == GGML_LAYOUT_SOA))"),
    ("b", "tables", "(type == GGML_TYPE_NVFP4 && layout == GGML_LAYOUT_AOS)",
     "(type != GGML_TYPE_Q1_0 && layout == GGML_LAYOUT_AOS)"),
    # NVFP4's labels renamed or spelled a second time.
    ("g", "gemm", '"nvfp4.pp.gemm.execute"', '"nvfp4.pp.gemm.exec"'),
    ("g", "convert", '"nvfp4.pp.repack.nk"', '"nvfp4.pp.repack"'),
    # The arm asked of the table again, or with NVFP4's switch forced on or dropped from the header.
    ("u", "sycl", WOQ_ARM_LINE,
     "const bool pp_woq_arm = pp_woq_enabled && moe_pp_batched_woq_supports_layout(src0->type, route_layout);"),
    ("u", "sycl", WOQ_ARM_LINE, WOQ_ARM_LINE.replace("ggml_sycl_moe_stream_nvfp4_woq()", "true")),
    # NVFP4's term asked for every type, no longer NVFP4's alone.
    ("u", "sycl", WOQ_ARM_LINE, WOQ_ARM_LINE.replace("src0->type == GGML_TYPE_NVFP4 && ", "")),
    ("u", "tables", WOQ_ARM_BODY, "{ return woq_enabled && moe_pp_batched_woq_supports_layout(type, layout); }"),
    # The claim moves with the WOQ switch for NVFP4.
    ("u", "tables", "if (woq_enabled && type == GGML_TYPE_MXFP4 && moe_pp_batched_woq_supports_layout(type, layout))",
     "if (woq_enabled && moe_pp_batched_woq_supports_layout(type, layout))"),
    # NVFP4's repack or GEMM run for MXFP4 too, or the MXFP4 GEMM for NVFP4.
    ("u", "sycl", "if (pp_woq_nvfp4) { repack_nvfp4_to_woq_nk_batched(",
     "if (pp_woq_arm) { repack_nvfp4_to_woq_nk_batched("),
    ("u", "sycl", "if (pp_woq_nvfp4) { group_event = DnnlGemmWrapper::woq_gemm_batch_nvfp4(",
     "if (pp_woq_arm) { group_event = DnnlGemmWrapper::woq_gemm_batch_nvfp4("),
    ("u", "sycl", "} else if (pp_woq_arm) { group_event = DnnlGemmWrapper::woq_gemm_batch_mxfp4(",
     "} else if (true) { group_event = DnnlGemmWrapper::woq_gemm_batch_mxfp4("),
    # The scales addressed from the nibble planes' stride.
    ("u", "sycl", "woq_nvfp4_scales + lo * nvfp4_planes.scale_halves",
     "woq_nvfp4_scales + lo * nvfp4_planes.nibble_bytes"),
    # NVFP4's switch without the version gate, without its warning, outside the oneDNN guard, or uncatalogued.
    ("u", "sycl", "DnnlGemmWrapper::woq_nvfp4_library_ok()", "true"),
    ("u", "sycl", NVFP4_SWITCH_HEAD, "#endif " + NVFP4_SWITCH_HEAD),
    ("u", "sycl", 'std::getenv("GGML_SYCL_MOE_PP_WOQ_NVFP4")', 'std::getenv("GGML_SYCL_MOE_PP_WOQ")'),
    ("u", "catalog", NVFP4_KNOB_ROW, "| `GGML_SYCL_MOE_PP_WOQ_NVFP4=0` | OFF |"),
    # The GEMM's operands out of order: the activation and output strides swapped, the nibble planes stepped by the
    # scale stride, or the group's planes taken from the first expert's.
    ("u", "sycl", NVFP4_GEMM_CALL,
     NVFP4_GEMM_CALL.replace("act_stride", "@").replace("out_stride", "act_stride").replace("@", "out_stride")),
    ("u", "sycl", "batched_weight_bytes + lo * nvfp4_planes.nibble_bytes",
     "batched_weight_bytes + lo * nvfp4_planes.scale_halves"),
    ("u", "sycl", "woq_nvfp4_scales + lo * nvfp4_planes.scale_halves, out_base(lo)", "woq_nvfp4_scales, out_base(lo)"),
    # The first scale plane at the slot's start, over the nibbles, or the repack writing its scales there.
    ("u", "sycl", "reinterpret_cast<sycl::half *>(batched_weight_bytes + nvfp4_planes.scale_offset_bytes)",
     "reinterpret_cast<sycl::half *>(batched_weight_bytes)"),
    ("u", "sycl", "woq_nvfp4_scales + begin * nvfp4_planes.scale_halves, static_cast<int>(ne00)",
     "reinterpret_cast<sycl::half *>(batched_weight_bytes), static_cast<int>(ne00)"),
    # The repack writing a windowed phase's experts from the first expert's planes (Inkling Task 29f2
    # (llama.cpp-8rmg)): each phase would overwrite expert 0's nibbles, or its scales.
    ("u", "sycl", "n_slots, batched_weight_bytes + begin * nvfp4_planes.nibble_bytes,",
     "n_slots, batched_weight_bytes,"),
    ("u", "sycl", "woq_nvfp4_scales + begin * nvfp4_planes.scale_halves, static_cast<int>(ne00)",
     "woq_nvfp4_scales, static_cast<int>(ne00)"),
    # The admission's checks on the dense planes dropped, or the header's constants tied to literals instead of to
    # ggml-common.h's, or the helper counting with literals again.
    ("u", "sycl", NVFP4_USED_ASSERT, ""),
    ("u", "sycl", NVFP4_SIZES_ASSERT, ""),
    ("u", "sycl", NVFP4_BLOCK_ASSERT, "static_assert(QK_NVFP4 == 64 && QK_NVFP4_SUB == 16,"),
    ("u", "tables", "k % moe_pp_woq_nvfp4_block != 0", "k % 64 != 0"),
    # The first scale plane straight after the last nibble plane, off the 256-byte boundary.
    ("u", "tables", "out->scale_offset_bytes = (nibbles + 255) / 256 * 256;", "out->scale_offset_bytes = nibbles;"),
    ("u", "tables", NVFP4_HEADER_CONSTS[1], "constexpr size_t moe_pp_woq_nvfp4_scale_group = 32;"),
    # A registration without its arm, with the other arm, without NVFP4's switch at 0 in the f16 run's environment,
    # or without the model label, so the unattended sweep would load the planned model onto a card.
    ("v", "cmake", "GGML_SYCL_MOE_PP_WOQ_NVFP4=0;", ""),
    ("v", "cmake", "--types nvfp4 --arm f16)", "--types nvfp4)"),
    ("v", "cmake", "--types nvfp4 --arm f16)", "--types nvfp4 --arm woq)"),
    ("v", "cmake", "COMMAND test-moe-pp-batched-dequant --arm woq)", "COMMAND test-moe-pp-batched-dequant --arm f16)"),
    ("v", "cmake", 'PROPERTIES LABELS "sycl;moe;device;B50;model" SKIP_RETURN_CODE',
     'PROPERTIES LABELS "sycl;moe;device;B50" SKIP_RETURN_CODE'),
    ("v", "cmake", 'nvfp4-f16 PROPERTIES LABELS "sycl;moe;device;B50;model"',
     'nvfp4-f16 PROPERTIES LABELS "sycl;moe;device;B50"'),
    # A third registration of the binary.
    ("v", "cmake", "add_test(NAME test-moe-pp-batched-dequant-nvfp4-f16",
     "add_test(NAME x COMMAND test-moe-pp-batched-dequant --types q8_0) "
     "add_test(NAME test-moe-pp-batched-dequant-nvfp4-f16"),
    # The expected arm read from the environment again, so the test follows whichever arm it gives.
    ("v", "device_test", ARM_EXPECT_BODY, "{ return type == GGML_TYPE_NVFP4 && env_runs_nvfp4_woq(); }"),
    # The switches read as set-means-on, or one of them not read.
    ("v", "device_test", "value == nullptr || std::atoi(value) != 0", "value == nullptr"),
    ("v", "device_test", ' && on("GGML_SYCL_MOE_PP_WOQ_NVFP4")', ""),
    # The flag ignored, or the mismatch check dropped or made to adapt the flag to the environment.
    ("v", "device_test", ARM_SET, "g_nvfp4_woq = true;"),
    ("v", "device_test", ARM_CHECK, "if (false) {"),
    ("v", "device_test", ARM_CHECK, ARM_CHECK + " g_nvfp4_woq = !g_nvfp4_woq; } if (false) {"),
    # A child case run without the parent's arm.
    ("v", "device_test", ARM_CHILD, 'execl("/proc/self/exe", "test-moe-pp-batched-dequant", flag, arg.c_str(),'),
    # The hot-expert cases without a GEMM-group floor, or the floor read and never checked.
    ("v", "device_test", HOT_GEMM_GROUPS, "c.min_gemm_groups = 0;"),
    ("v", "device_test", GEMM_GROUPS_CHECK, "if (false) {"),
    # Dispatch-time claim without the ring guard, with plan != nullptr gated too, or missing depth/slot check.
    ("w", "sycl", RING_CLAIM_GUARD, ""),
    ("w", "sycl", RING_CLAIM_GUARD, RING_CLAIM_GUARD.replace("plan == nullptr && ", "")),
    ("w", "sycl", RING_CLAIM_GUARD,
     "if (plan == nullptr && ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(device) == 0) "
     "{ return false; }"),
    # A device table of the pointers back beside the by-value one, or its upload from the host array per launch.
    ("x", "sycl", DEQUANT_SRCS, "scoped_unified_queue_temp<const void *> dequant_src_ptrs_dev; " + DEQUANT_SRCS),
    ("x", "sycl", DEQUANT_FILL, DEQUANT_FILL + " (void) ggml_sycl_safe_memcpy(*stream, nullptr, dequant_srcs.data(), "
     "count * sizeof(const void *), {});"),
    # A host vector built per phase, or a host wait in front of the launch.
    ("x", "sycl", DEQUANT_SRCS, "std::vector<const void *> dequant_srcs;"),
    ("x", "sycl", DEQUANT_FILL, DEQUANT_FILL + " stream->wait();"),
    # The windowed path apart from the other again.
    ("x", "sycl", DEQUANT_CHUNK, "if (pp_stream_windowed) { } " + DEQUANT_CHUNK),
    # A launch handed the whole phase, past the table's capacity; one launch per phase, never offset; the wrong
    # destination for a later launch.
    ("x", "sycl", DEQUANT_COUNT, "const size_t count = phase_end - first;"),
    ("x", "sycl", DEQUANT_CHUNK, "for (size_t first = phase_begin; first < phase_end; first = phase_end) {"),
    ("x", "sycl", DEQUANT_DST, "sycl::half * const first_weights = phase_weights;"),
    # Every launch handed the phase's start instead of its own destination, or a second launch of the same experts.
    ("x", "sycl", DEQUANT_CALL, DEQUANT_CALL.replace("count, first_weights,", "count, phase_weights,")),
    ("x", "sycl", DEQUANT_DECLINE, DEQUANT_DECLINE + " (void) ggml_sycl_dequant_batch_to_fp16(*stream, src0->type, "
     "phase_layout, dequant_srcs.data(), count, first_weights, static_cast<int64_t>(weight_elems), ne00, ne01, {});"),
    # A declined launch leaving its experts to nobody, or the per-expert loop redoing the batched ones.
    ("x", "sycl", DEQUANT_DECLINE, "++phase_launches;"),
    ("x", "sycl", DEQUANT_CALLER, DEQUANT_CALLER.replace("size_t i = batched_end;", "size_t i = phase.begin;")),
    # The trace counting the whole phase as batched, whatever its launches took; the wide-phase case without the
    # verdict on that count, or passing whatever the count is.
    ("x", "sycl", DEQUANT_COUNTED, "pp_batched_dequant_experts += phase.end - phase.begin;"),
    ("x", "device_test", WIDE_DEQUANT_CHECK, ""),
    ("x", "device_test", WIDE_DEQUANT_PASS, WIDE_DEQUANT_PASS.replace(" && batched_dequant == size_t(n_experts)", "")),
    # The cap past the measured 2 KiB argument ceiling, the bound gone, a launch past the table, a source unchecked
    # or never copied.
    ("x", "convert_h", DEQUANT_CAP, "constexpr size_t GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS = 256;"),
    ("x", "convert", DEQUANT_TABLE_BOUND, "static_assert(true,"),
    ("x", "convert", DEQUANT_REFUSE_N, "n_experts == 0"),
    ("x", "convert", DEQUANT_TABLE_FILL, "table.ptr[e] = srcs[e];"),
    ("x", "convert", DEQUANT_TABLE_FILL, "if (srcs[e] == nullptr) { return std::nullopt; }"),
]


@pytest.mark.parametrize("claim,key,old,new", MUTANTS, ids=[f"{m[0]}-{i}" for i, m in enumerate(MUTANTS)])
def test_mutant_turns_claim_red(sources, claim, key, old, new):
    assert old in sources[key], f"mutant anchor missing from {FILES[key].name}: {old!r}"
    mutated = dict(sources)
    mutated[key] = sources[key].replace(old, new, 1)
    assert CLAIMS[claim](mutated), f"claim ({claim}) stayed green under the mutant {old!r} -> {new!r}"


def test_claims_are_not_vacuous(sources):
    """Positive controls: the probes find the real anchors, so a red claim is a missing shape, not a parse miss."""
    assert lambda_body(sources["sycl"]) is not None
    assert claim_predicate_body(sources["sycl"]) is not None
    assert one_definition(sources["convert"], "ggml_get_to_fp16_sycl_for_layout") is not None
    assert one_definition(sources["sycl"], "ggml_sycl_moe_query_route_capability") is not None
    assert one_definition(sources["ggml_c"], "ggml_quantize_requires_imatrix") is not None
    assert one_definition(sources["tables"], STAGED_TYPE) is not None
    assert one_definition(sources["sycl"], CLAIMS_STAGED_TYPE) is not None
    assert one_definition(sources["cost"], "moe_exec_dev_gflops_seed") is not None
    assert one_definition(sources["tables"], RING_TYPE) is not None
    assert one_definition(sources["sycl"], RING_CONSUMER) is not None
    assert RING_GATE in (one_definition(sources["sycl"], PUBLISH_FN) or "")
    assert woq_table_rows(one_definition(sources["tables"], "moe_pp_batched_woq_supports_layout")) is not None
    assert one_definition(sources["tables"], WOQ_ARM_FN) is not None
    assert one_definition(sources["sycl"], NVFP4_SWITCH) is not None
    # The directive scan sees the oneDNN guard around the WOQ switch it has always stood under.
    woq_switch = sources["sycl"].find("static bool ggml_sycl_moe_pp_woq_enabled() {")
    assert woq_switch >= 0 and "GGML_SYCL_DNNL" in directive_conditions_at(sources["sycl"], woq_switch)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))

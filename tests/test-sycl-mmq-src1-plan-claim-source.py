"""Source contract for llama.cpp-g6yk and llama.cpp-8vq2: the planned dense scratch (the Q8_1 src1 buffer and the two
f16 dequant buffers) is CLAIMED when its plan is published.

Host-only: reads sources, builds nothing, loads no model and touches no device.

The defect (B70, Qwen3.8 IQ3_XXS, llama-bench -p 512 -ub 512): the RUNTIME zone was sized for the PP MoE oneDNN ring
plus both dense scratch plans (4265 + 3.4 + 66 MB), and the ring re-plan was admitted against that zone less the dense
plans. Every byte was counted. But the planned Q8_1 src1 buffer was never materialized before the first graph: the
graph-entry walk did not count the nodes that drew it, so the first op found "the planned buffer holds 0" and grew it
to its OWN need (1.4 MB), and a later op grew it again (3.4 MB) while the first backing was still retained behind its
queue marker. The two backings together exceed the plan, the zone had 2.6 MB left, and the 479i plan-breach abort
fired. A planned buffer that only exists once an op asks for it is counted, not reserved.

The f16 buffers met the other half of it (llama.cpp-8vq2; B70, Glimmer Q4_K with its drafter): left to the first graph
behind a byte-count hold, the weight copy of 253.5 MB found 301.8 MB free in no one piece.

The fix this gate pins: the runtime-context transaction, on its publish path, claims each buffer at its whole plan
right after the plan is committed and before the hold is recomputed, so it holds its planned bytes before any graph
and before the compute buffers are placed, and an op within n_ubatch never grows it. A claim a larger micro-batch
rung made is given back. The claim goes through the same unified-cache allocator as every other planned RUNTIME
scratch (RUNTIME zone, spill forbidden). A claim that cannot be met is reported, not repaired: the hold still keeps the
bytes off spill-capable allocations, a node the graph-entry walk counts is refused before submission, and a node it
does not count still meets the 479i plan-breach abort.

It also pins the accounting the ticket suspected was missing and is not: the RUNTIME zone requirement folds in both
dense plans, and the ring re-plan is admitted against the zone's free bytes less the dense plans (pending demand),
where what a context has claimed already, its own included, is not pending.

Every claim is checked on COMMENT-STRIPPED, whitespace-normalized text and has a mutant that must make it fail.

Pytest-style (module-level test_* functions): register with llama_test_pytest.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_LEXEME_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'",
    re.DOTALL,
)


def strip_comments(src: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok[0] in "\"'":
            return tok
        return "\n" * tok.count("\n")

    return _LEXEME_RE.sub(repl, src)


def norm(text: str) -> str:
    """Comment-stripped, whitespace-canonical text, so a clang-format re-wrap cannot turn a claim red."""
    t = re.sub(r"\s+", " ", strip_comments(text))
    t = re.sub(r"\( ", "(", t)
    t = re.sub(r" \)", ")", t)
    t = re.sub(r" ,", ",", t)
    t = re.sub(r",(?! )", ", ", t)
    return t


def read(rel: str) -> str:
    return (ROOT / rel).read_text()


SYCL = read("ggml/src/ggml-sycl/ggml-sycl.cpp")
COMMON = read("ggml/src/ggml-sycl/common.hpp")
CACHE = read("ggml/src/ggml-sycl/unified-cache.cpp")
ZONE = read("ggml/src/ggml-sycl/zone-sizing.cpp")


def body(text: str, signature: str) -> str:
    """The brace-balanced body of the first definition whose normalized text starts with `signature` (string
    literals are skipped while balancing). Empty when there is none."""
    at = text.find(signature)
    if at < 0:
        return ""
    open_at = text.find("{", at + len(signature))
    if open_at < 0:
        return ""
    depth = 0
    i = open_at
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
        i += 1
    return ""


TXN_SIG = "static ggml_sycl_txn_result ggml_sycl_run_runtime_context_transaction("
CLAIM_SIG = "static void ggml_sycl_dense_scratch_claim_plan(ggml_backend_sycl_context & ctx)"
ONE_SIG = "inline bool ggml_sycl_planned_scratch_claim("
THREE_SIG = "inline ggml_sycl_dense_scratch_claim ggml_sycl_claim_planned_dense_scratch("
REPLACE_SIG = "inline bool ggml_sycl_planned_scratch_replace("
RING_SIG = "static ggml_sycl_ring_replan_result ggml_sycl_replan_pp_moe_onednn_ring("
ENSURE_SIG = "inline void * ggml_sycl_runtime_scratch_ensure("
REQ_SIG = "bool unified_cache_get_planned_runtime_zone_requirement(int device_id, size_t * out)"
TOTALS_SIG = "static planned_scratch_totals planned_scratch_totals_locked(int device_id)"
# The pure sum the requirement hands its terms to (zone-sizing.cpp).
ZONE_REQ_SIG = "bool zone_runtime_requirement(const zone_runtime_terms & terms, size_t * out)"


# ---- (a) the plan-time claim ------------------------------------------------------------------------------------


def claim_transaction_claims_after_commit_before_hold(sycl: str) -> bool:
    """The publish path claims the buffers after the plan is committed and the ring is re-planned, and before the
    hold is recomputed (so the hold sees each buffer at its plan, not short of it)."""
    txn = body(norm(sycl), TXN_SIG)
    if not txn:
        return False
    ring = txn.find("ggml_sycl_replan_pp_moe_onednn_ring(ctx->device, ring_n_ubatch, probe_mode, &ring_kv_zone, &ring_draft_left)")
    commit = txn.find("dense_guard.commit();")
    claim = txn.find("ggml_sycl_dense_scratch_claim_plan(*ctx);")
    if min(ring, commit, claim) < 0:
        return False
    hold = txn.find("ggml_sycl_planned_scratch_hold_refresh(*ctx);", claim)
    # The call is the statement right after the commit: once comments are stripped nothing at all stands between
    # them, so no block, condition, loop or preprocessor guard (`#if 0`) can make the claim conditional while it still
    # follows the commit in the text.
    between = txn[commit + len("dense_guard.commit();"):claim]
    # Exactly one claim, on the publish path only (after the commit, which a probe never reaches).
    return (ring < commit < claim < hold and between.strip() == ""
            and txn.count("ggml_sycl_dense_scratch_claim_plan(") == 1)


def claim_helper_claims_the_whole_plan(sycl: str) -> bool:
    """The helper claims from the context's own model's published plan (not from any op's demand, nor the device
    maximum over the models, llama.cpp-5ozz), through the context's own three buffers, and reports a claim it cannot
    meet instead of aborting or refusing after the publish."""
    helper = body(norm(sycl), CLAIM_SIG)
    if not helper:
        return False
    m = re.search(r"const ggml_sycl::planned_dense_scratch_plan (\w+) = ggml_sycl_context_dense_scratch\(ctx, (\w+)\); ",
                  helper)
    if not m:
        return False
    plan, dev = m.group(1), m.group(2)
    call = (f"ggml_sycl_claim_planned_dense_scratch(ctx.mmvq_q8_activation_cache, ctx.dequant_f16_src0_scratch, "
            f"ctx.dequant_f16_src1_scratch, {plan}, {dev}, *ctx.stream({dev}, 0));")
    call_at = helper.find(call, m.end())
    if call_at < 0:
        return False
    # The claim is the statement after the plan read: no early exit, block or condition stands before it.
    between = helper[m.end():call_at]
    # A claim that fails is reported, never fatal: no abort or assert form anywhere in the helper's CODE (string
    # literals are blanked first, since the WARN's own text names the abort a later op can still meet).
    code = re.sub(r"\"(?:\\.|[^\"\\])*\"", '""', helper)
    # A call of any of them, however spaced before its parenthesis (`GGML_ASSERT (x)`, `assert(x)`).
    fatal = re.search(r"\b(GGML_ABORT|GGML_ASSERT|abort|assert)\s*\(", code)
    return ("return" not in helper[:m.start()]
            and between.strip() == "const ggml_sycl_dense_scratch_claim held ="
            and helper.count("ggml_sycl_claim_planned_dense_scratch(") == 1
            and "GGML_LOG_WARN(" in helper and fatal is None and "malloc" not in code)


def claim_covers_every_buffer_at_its_own_plan(common: str) -> bool:
    """One claim per buffer of the dense plan, each with that buffer's own figure; a buffer's claim takes a smaller
    plan's block in the larger one's place, ensures the plan and records it. Neither body has a return beside the ones
    named here, so no early exit can leave a buffer unclaimed or a short claim reported as met."""
    text = norm(common)
    one = body(text, ONE_SIG)
    three = body(text, THREE_SIG)
    return (bool(one) and bool(three)
            and "if (buffer.slot(device).claimed > planned && !ggml_sycl_planned_scratch_replace(buffer, planned, "
                "device, queue)) { return true; }" in one
            and "if (planned > buffer.capacity(device) && buffer.ensure_buffer(planned, device, queue) == nullptr) "
                "{ return false; }" in one
            and "buffer.slot(device).claimed = planned;" in one
            and one.count("return true;") == 2 and one.count("return false;") == 1
            and len(re.findall(r"\breturn\b", one)) == 3 and len(re.findall(r"\breturn\b", three)) == 1
            and "held.src0 = ggml_sycl_planned_scratch_claim(src0, plan.f16_src0_bytes, device, queue);" in three
            and "held.src1 = ggml_sycl_planned_scratch_claim(src1, plan.f16_src1_bytes, device, queue);" in three
            and "held.q8 = ggml_sycl_planned_scratch_claim(q8, plan.q8_bytes, device, queue);" in three)


def claim_smaller_plan_takes_its_block_first(common: str) -> bool:
    """A smaller plan's block is taken while the larger one is live, so a claim never waits for the larger one's marker
    to pass; without a piece for it the larger block is put back. A plan of 0 alone gives the block back first."""
    replace = body(norm(common), REPLACE_SIG)
    taken = replace.find("if (buffer.ensure_buffer(planned, device, queue) == nullptr) {")
    restored = replace.find("slot.backing_handle = std::move(kept);", taken)
    retired = replace.find("ggml_sycl::retain_handles_until_event({ std::move(kept) },", restored)
    return (0 <= taken < restored < retired
            and "if (planned == 0) { buffer.retire(device, queue); return true; }" in replace
            and replace.count("buffer.retire(") == 1 and "drain_retained_handles" not in replace)


def claim_ring_demand_leaves_out_the_own_claims(sycl: str) -> bool:
    """What this context claimed of its own model's set at an earlier publish is out of the zone's free bytes already,
    so the ring's pending demand does not count it again. A buffer short of its plan is pending WHOLE, as the hold counts
    it: growth takes the new block while the old one is live."""
    txn = body(norm(sycl), TXN_SIG)
    held = ("ggml_sycl::zone_scratch_set own_held; own_held.mmq_src1 = ctx->mmvq_q8_activation_cache.capacity("
            "ctx->device); own_held.dequant_f16_src0 = ctx->dequant_f16_src0_scratch.capacity(ctx->device); "
            "own_held.dequant_f16_src1 = ctx->dequant_f16_src1_scratch.capacity(ctx->device); const size_t "
            "own_dense_held = ggml_sycl::zone_model_scratch_drawn(own, &own_held, 1, 1).dense;")
    less = "dense_scratch_runtime_bytes -= std::min(dense_scratch_runtime_bytes, own_dense_held);"
    at = txn.find(held)
    less_at = txn.find(less, at) if at >= 0 else -1
    charged = txn.find("ring_kv_zone.runtime_pending_bytes += dense_scratch_runtime_bytes;", less_at)
    return min(at, less_at, charged) >= 0


def claim_runtime_scratch_stays_in_the_runtime_zone(common: str) -> bool:
    """The allocator the claim goes through is the unified cache's, RUNTIME zone, spill forbidden."""
    ensure = body(norm(common), ENSURE_SIG)
    return (bool(ensure) and "ggml_sycl::unified_allocate_owner(req)" in ensure
            and "req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::RUNTIME;" in ensure
            and "req.intent.constraints.forbid_vram_zone_spill = true;" in ensure and "malloc" not in ensure)


# ---- (b) the RUNTIME zone accounting the ring is admitted against -------------------------------------------------


def claim_ring_replan_is_charged_the_dense_plans(sycl: str) -> bool:
    """The transaction measures the dense plans at the runtime n_ubatch and hands them to the ring re-plan as
    pending RUNTIME demand, before the ring is re-planned."""
    txn = body(norm(sycl), TXN_SIG)
    fit = txn.find("ggml_sycl::unified_cache_dense_scratch_runtime_fit(ctx->device, next_kv_info.n_ubatch, &needed,")
    taken = txn.find("dense_scratch_runtime_bytes = needed;", fit)
    charged = txn.find("ring_kv_zone.runtime_pending_bytes += dense_scratch_runtime_bytes;", taken)
    ring = txn.find("ggml_sycl_replan_pp_moe_onednn_ring(ctx->device, ring_n_ubatch, probe_mode, &ring_kv_zone, &ring_draft_left)",
                    charged)
    return min(fit, taken, charged, ring) >= 0


def claim_ring_admission_subtracts_the_pending_demand(sycl: str) -> bool:
    """The ring is admitted against the RUNTIME zone's free bytes LESS the pending demand, not the raw free bytes."""
    ring = body(norm(sycl), RING_SIG)
    return (bool(ring) and "const size_t runtime_pending = arena && kv_zone ? kv_zone->runtime_pending_bytes : 0;" in ring
            and "const size_t runtime_net_bytes = capacity_bytes > runtime_pending ? capacity_bytes - runtime_pending : 0;"
            in ring and "admit_in.runtime_available_bytes = runtime_net_bytes;" in ring)


def claim_zone_requirement_folds_in_the_dense_plans(cache: str, zone: str = ZONE) -> bool:
    """The RUNTIME zone is sized for both dense plans on top of the ring, pipeline and control pool: the requirement
    reads both halves from the scratch totals, which count the contexts of the model that asks most of a half
    (zone_requirement_dense_halves, llama.cpp-8873), and hands them to the pure sum, which adds them; the zone sizing
    reads that requirement, then grows the zone to every model's sum where the compute term leaves it short."""
    t = norm(cache)
    req = body(t, REQ_SIG)
    totals = body(t, TOTALS_SIG)
    pure = body(norm(zone), ZONE_REQ_SIG)
    return (bool(req) and bool(totals) and bool(pure)
            and "const planned_scratch_totals scratch = unified_cache_get_planned_scratch_totals(device_id);" in req
            and "terms.mmq_src1 = scratch.mmq_src1;" in req and "terms.dequant_f16 = scratch.dequant_f16;" in req
            and "return zone_runtime_requirement(terms, out);" in req
            and "terms.mmq_src1, terms.dequant_f16" in pure
            and "totals.mmq_src1 = halves.mmq_src1; totals.dequant_f16 = halves.dequant_f16; "
                "totals.dense_models = sums.dense;" in totals
            and "const zone_dense_halves halves = zone_requirement_dense_halves(models.model, models.count, "
                "{ unified_cache_get_planned_mmq_src1_scratch_bytes(device_id), "
                "unified_cache_get_planned_dequant_f16_scratch_bytes(device_id) });" in totals
            and "zone_runtime_unspillable_bytes(planned_runtime_scratch, planned_compute, dense_max, dense_models, "
                "&unspillable)" in t
            and re.search(r"unified_cache_get_planned_runtime_zone_requirement\(dev_id, &planned_runtime_scratch\).*?"
                          r"zone_runtime_reserved_bytes\(runtime_floor, planned_runtime_scratch, "
                          r"&runtime_zone\)", t) is not None)


def test_the_publish_claims_the_buffer_after_the_commit_and_before_the_hold():
    assert claim_transaction_claims_after_commit_before_hold(SYCL)


def test_the_claim_is_the_whole_plan_and_a_short_claim_is_reported():
    assert claim_helper_claims_the_whole_plan(SYCL)


def test_every_buffer_of_the_dense_plan_is_claimed_at_its_own_figure():
    assert claim_covers_every_buffer_at_its_own_plan(COMMON)


def test_a_smaller_plans_block_is_taken_before_the_larger_one_is_given_back():
    assert claim_smaller_plan_takes_its_block_first(COMMON)


def test_the_ring_demand_leaves_out_what_the_context_claimed():
    assert claim_ring_demand_leaves_out_the_own_claims(SYCL)


def test_the_claim_allocates_in_the_runtime_zone_with_spill_forbidden():
    assert claim_runtime_scratch_stays_in_the_runtime_zone(COMMON)


def test_the_ring_replan_is_charged_the_dense_plans():
    assert claim_ring_replan_is_charged_the_dense_plans(SYCL)


def test_the_ring_admission_subtracts_the_pending_demand():
    assert claim_ring_admission_subtracts_the_pending_demand(SYCL)


def test_the_runtime_zone_requirement_folds_in_the_dense_plans():
    assert claim_zone_requirement_folds_in_the_dense_plans(CACHE)


# ---- mutants: every claim must fail against the thing it forbids --------------------------------------------------


def _once(raw: str, old: str, new: str) -> str:
    assert raw.count(old) >= 1, f"mutant anchor not found: {old!r}"
    return raw.replace(old, new, 1)


def test_mutant_no_claim_fails():
    assert not claim_transaction_claims_after_commit_before_hold(
        _once(SYCL, "ggml_sycl_dense_scratch_claim_plan(*ctx);", ";"))


def test_mutant_claim_after_the_hold_refresh_fails():
    raw = _once(SYCL, "ggml_sycl_dense_scratch_claim_plan(*ctx);\n", "")
    raw = _once(raw, "ggml_sycl_planned_scratch_hold_refresh(*ctx);\n    // This plan's own reserve",
                "ggml_sycl_planned_scratch_hold_refresh(*ctx);\n    ggml_sycl_dense_scratch_claim_plan(*ctx);\n"
                "    // This plan's own reserve")
    assert not claim_transaction_claims_after_commit_before_hold(raw)


def test_mutant_claim_before_the_commit_fails():
    raw = _once(SYCL, "ggml_sycl_dense_scratch_claim_plan(*ctx);\n", "")
    raw = _once(raw, "dense_guard.commit();", "ggml_sycl_dense_scratch_claim_plan(*ctx);\n    dense_guard.commit();")
    assert not claim_transaction_claims_after_commit_before_hold(raw)


def test_mutant_claim_only_on_the_probe_path_fails():
    assert not claim_transaction_claims_after_commit_before_hold(
        _once(SYCL, "    ggml_sycl_dense_scratch_claim_plan(*ctx);\n",
              "    if (probe_mode) {\n        ggml_sycl_dense_scratch_claim_plan(*ctx);\n    }\n"))


def test_mutant_claim_helper_returns_first_fails():
    assert not claim_helper_claims_the_whole_plan(
        _once(SYCL, "static void ggml_sycl_dense_scratch_claim_plan(ggml_backend_sycl_context & ctx) {\n",
              "static void ggml_sycl_dense_scratch_claim_plan(ggml_backend_sycl_context & ctx) {\n    return;\n"))


_CALL_ANCHOR = "    const ggml_sycl_dense_scratch_claim         held =\n"


def test_mutant_claim_helper_returns_before_the_claim_fails():
    assert not claim_helper_claims_the_whole_plan(
        _once(SYCL, _CALL_ANCHOR, "    if (true) {\n        return;\n    }\n" + _CALL_ANCHOR))


_WARN_ANCHOR = ("    GGML_LOG_WARN(\n        \"[SYCL-PLAN] device %d: the planned dense scratch could not be claimed")


def test_mutant_claim_that_aborts_fails():
    # The WARN stays: only the abort check can fail this mutant.
    assert not claim_helper_claims_the_whole_plan(
        _once(SYCL, _WARN_ANCHOR, "    GGML_ABORT(\"claim failed\");\n" + _WARN_ANCHOR))


def test_mutant_claim_that_asserts_fails():
    assert not claim_helper_claims_the_whole_plan(
        _once(SYCL, _WARN_ANCHOR, "    GGML_ASSERT(false && \"claim failed\");\n" + _WARN_ANCHOR))


def test_mutant_claim_that_asserts_with_a_space_fails():
    assert not claim_helper_claims_the_whole_plan(
        _once(SYCL, _WARN_ANCHOR, "    GGML_ASSERT (false && \"x\");\n" + _WARN_ANCHOR))


def test_mutant_claim_with_a_plain_assert_fails():
    assert not claim_helper_claims_the_whole_plan(_once(SYCL, _WARN_ANCHOR, "    assert(false);\n" + _WARN_ANCHOR))


def test_mutant_q8_only_claim_fails():
    assert not claim_covers_every_buffer_at_its_own_plan(
        _once(COMMON, "held.src0 = ggml_sycl_planned_scratch_claim(src0, plan.f16_src0_bytes, device, queue);",
              "held.src0 = true;"))


def test_mutant_claim_sized_by_another_buffers_plan_fails():
    assert not claim_covers_every_buffer_at_its_own_plan(
        _once(COMMON, "plan.f16_src1_bytes, device, queue);", "plan.f16_src0_bytes, device, queue);"))


def test_mutant_claim_that_keeps_a_larger_rungs_block_fails():
    assert not claim_covers_every_buffer_at_its_own_plan(
        _once(COMMON, "!ggml_sycl_planned_scratch_replace(buffer, planned, device, queue)", "false"))


def test_mutant_claim_helper_of_one_buffer_returning_first_fails():
    assert not claim_covers_every_buffer_at_its_own_plan(
        _once(COMMON, "    if (buffer.slot(device).claimed > planned &&", "    return true;\n    if (buffer.slot(device).claimed > planned &&"))


def test_mutant_claim_of_the_three_returning_first_fails():
    assert not claim_covers_every_buffer_at_its_own_plan(
        _once(COMMON, "    held.src0 = ggml_sycl_planned_scratch_claim(",
              "    if (true) {\n        return held;\n    }\n    held.src0 = ggml_sycl_planned_scratch_claim("))


def test_mutant_smaller_claim_that_gives_the_block_back_first_fails():
    assert not claim_smaller_plan_takes_its_block_first(
        _once(COMMON, "    if (buffer.ensure_buffer(planned, device, queue) == nullptr) {",
              "    buffer.retire(device, queue);\n    if (buffer.ensure_buffer(planned, device, queue) == nullptr) {"))


def test_mutant_smaller_claim_that_drops_the_larger_block_fails():
    assert not claim_smaller_plan_takes_its_block_first(
        _once(COMMON, "        slot.backing_handle   = std::move(kept);\n", ""))


def test_mutant_ring_counting_a_short_buffer_in_part_fails():
    assert not claim_ring_demand_leaves_out_the_own_claims(
        _once(SYCL, "ggml_sycl::zone_model_scratch_drawn(own, &own_held, 1, 1).dense",
              "std::min(own.mmq_src1, own_held.mmq_src1)"))


def test_mutant_ring_counting_the_own_claims_as_pending_fails():
    assert not claim_ring_demand_leaves_out_the_own_claims(
        _once(SYCL, "dense_scratch_runtime_bytes -= std::min(dense_scratch_runtime_bytes, own_dense_held);", ";"))


def test_mutant_claim_under_if_0_fails():
    assert not claim_transaction_claims_after_commit_before_hold(
        _once(SYCL, "    ggml_sycl_dense_scratch_claim_plan(*ctx);\n",
              "#if 0\n    ggml_sycl_dense_scratch_claim_plan(*ctx);\n#endif\n"))


def test_mutant_claim_under_while_false_fails():
    assert not claim_transaction_claims_after_commit_before_hold(
        _once(SYCL, "    ggml_sycl_dense_scratch_claim_plan(*ctx);\n",
              "    while (false) ggml_sycl_dense_scratch_claim_plan(*ctx);\n"))


def test_mutant_runtime_scratch_spill_allowed_fails():
    assert not claim_runtime_scratch_stays_in_the_runtime_zone(
        _once(COMMON, "req.intent.constraints.forbid_vram_zone_spill = true;\n    ggml_sycl::allocation_result",
              "req.intent.constraints.forbid_vram_zone_spill = false;\n    ggml_sycl::allocation_result"))


def test_mutant_ring_not_charged_the_dense_plans_fails():
    assert not claim_ring_replan_is_charged_the_dense_plans(
        _once(SYCL, "ring_kv_zone.runtime_pending_bytes += dense_scratch_runtime_bytes;", ";"))


def test_mutant_ring_admitted_against_the_raw_free_bytes_fails():
    assert not claim_ring_admission_subtracts_the_pending_demand(
        _once(SYCL, "admit_in.runtime_available_bytes       = runtime_net_bytes;",
              "admit_in.runtime_available_bytes       = capacity_bytes;"))


def test_mutant_zone_requirement_without_the_q8_plan_fails():
    assert not claim_zone_requirement_folds_in_the_dense_plans(
        CACHE, _once(norm(ZONE), "terms.mmq_src1, terms.dequant_f16", "terms.dequant_f16"))


def test_mutant_zone_requirement_never_hands_over_the_q8_plan_fails():
    assert not claim_zone_requirement_folds_in_the_dense_plans(
        _once(norm(CACHE), "terms.mmq_src1 = scratch.mmq_src1;", ""), ZONE)


def test_mutant_zone_requirement_counting_one_context_fails():
    assert not claim_zone_requirement_folds_in_the_dense_plans(
        _once(norm(CACHE), "totals.mmq_src1 = halves.mmq_src1;",
              "totals.mmq_src1 = unified_cache_get_planned_mmq_src1_scratch_bytes(device_id);"), ZONE)


def test_mutant_zone_sizing_not_growing_to_every_models_sum_fails():
    assert not claim_zone_requirement_folds_in_the_dense_plans(
        _once(norm(CACHE), "planned_compute, dense_max, dense_models, &unspillable",
              "planned_compute, dense_max, dense_max, &unspillable"), ZONE)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

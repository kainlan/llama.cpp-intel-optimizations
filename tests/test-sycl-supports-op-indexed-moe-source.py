#!/usr/bin/env python3
"""Source contract for indexed-MoE supports_op residency architecture."""

import re
from collections import Counter
from pathlib import Path
from typing import Set, Tuple

from sycl_dense_type_list import with_dense_type_list_inlined

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
SOURCE_RAW = SOURCE_PATH.read_text(encoding="utf-8")
SOURCE = with_dense_type_list_inlined(SOURCE_RAW)
# supports_op is the thin wrapper `impl(dev, op, true)`; the decisions live in the impl, whose `placement_declines`
# parameter is what ggml_backend_sycl_supports_op_capability turns off.
FUNCTION_START = "static bool ggml_sycl_device_supports_op_impl(ggml_backend_dev_t dev, const ggml_tensor * op, bool placement_declines) {"
FUNCTION_END = "static bool ggml_backend_sycl_device_supports_buft("
EARLY_GUARD = "if (op->op == GGML_OP_ADD_ID || op->op == GGML_OP_MUL_MAT_ID) {"
ROUTER_FLAG = "const bool is_multi_gpu_router_logits ="
PLANNER_GUARD = "if (placement_declines && !is_multi_gpu_router_logits && ggml_sycl_op_is_planned_on_host(op, device)) {"
OP_SWITCH = "switch (op->op) {"
# The KV-host-tier residency decline (llama.cpp-uize/h56y, TKV-13 host attention dispatch) runs before the
# indexed-MoE early return. It is pinned verbatim, comments aside, rather than waved through: it may only ever
# return false (or `continue`) on an operand living in the dedicated KV-host buft, which no ADD_ID/MUL_MAT_ID
# operand does, and anything else that appears ahead of the early return still fails the equality below.
# Since zhcn C6k (20684475a) both acceptances ask ggml_sycl_node_is_host_dispatched(op) instead of re-deriving the
# predicate inline. It is true only for a FLASH_ATTN_EXT with K or V in the KV-host buft and a SET_ROWS into a
# KV-host dst, so it still cannot hold for ADD_ID/MUL_MAT_ID; the one narrowing (a KV-host Q or mask is declined,
# as the funnel intercept already did) only removes acceptances.
KV_HOST_RESIDENCY_BLOCK = """
    if (placement_declines && ggml_sycl_tensor_is_in_kv_host_buft(op)) {
        if (!(op->op == GGML_OP_SET_ROWS && ggml_sycl_node_is_host_dispatched(op))) {
            if (g_ggml_sycl_debug) {
                g_sycl_kv_host_decline_count.fetch_add(1, std::memory_order_relaxed);
                GGML_SYCL_DEBUG("[SYCL-SUPPORT] KV-host-buft residency decline (dst): op=%s\\n", ggml_op_name(op->op));
            }
            return false;
        }
        if (g_ggml_sycl_debug) {
            g_sycl_attn_host_accept_count.fetch_add(1, std::memory_order_relaxed);
            GGML_SYCL_DEBUG("[SYCL-SUPPORT] KV-host-buft SET_ROWS accepted for host dispatch (dst)\\n");
        }
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (placement_declines && ggml_sycl_tensor_is_in_kv_host_buft(op->src[i])) {
            if (ggml_sycl_node_is_host_dispatched(op)) {
                if (g_ggml_sycl_debug) {
                    g_sycl_attn_host_accept_count.fetch_add(1, std::memory_order_relaxed);
                    GGML_SYCL_DEBUG(
                        "[SYCL-SUPPORT] KV-host-buft %s accepted for host dispatch "
                        "(src[%d])\\n",
                        ggml_op_name(op->op), i);
                }
                continue;
            }
            if (g_ggml_sycl_debug) {
                g_sycl_kv_host_decline_count.fetch_add(1, std::memory_order_relaxed);
                GGML_SYCL_DEBUG("[SYCL-SUPPORT] KV-host-buft residency decline (src[%d]): op=%s\\n", i,
                                ggml_op_name(op->op));
            }
            return false;
        }
    }
"""
EXPECTED_PRE_INDEXED_GUARD_PREFIX = (
    "ggml_backend_sycl_device_context*sycl_ctx="
    "(ggml_backend_sycl_device_context*)dev->context;"
    "intdevice=sycl_ctx->device;"
) + re.sub(r"\s+", "", KV_HOST_RESIDENCY_BLOCK)
# The placement decline of the row-list flash attention with host K/V, the one statement between the planner's rejection
# and the switch. Pinned verbatim, comments aside: it can hold for no op but FLASH_ATTN_EXT, it only returns false, and
# the capability form (placement_declines off) skips it.
ROW_LIST_HOST_KV_BLOCK = """
    if (placement_declines && op->op == GGML_OP_FLASH_ATTN_EXT && op->src[5] != nullptr &&
        ggml_sycl::qsa_rows::kv_in_host_memory(op)) {
        return false;
    }
"""
TYPE_HELPER_START = "static bool ggml_sycl_mul_mat_type_supported(ggml_type type) {"
TYPE_HELPER_END = FUNCTION_START
MUL_MAT_TYPE_ORDER = (
    "F32", "F16", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "MXFP4",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ1_M",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
)
MUL_MAT_TYPES = set(MUL_MAT_TYPE_ORDER)


def braced_body(text: str, header: str) -> Tuple[int, int, str]:
    header_start = text.index(header)
    opening = text.index("{", header_start + len(header) - 1)
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return header_start, position, text[opening + 1 : position]
    raise ValueError(f"unclosed guard: {header}")


def supports_function(text: str) -> str:
    start = text.index(FUNCTION_START)
    end = text.index(FUNCTION_END, start)
    return text[start:end]


def executable_body(body: str) -> str:
    without_block_comments = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    without_comments = re.sub(r"//[^\n]*", "", without_block_comments)
    return re.sub(r"\s+", "", without_comments)


EXECUTOR_HELPER_HEADER = "static bool ggml_sycl_moe_multi_gpu_for_executor() {"
EXECUTOR_HELPER_BODY = (
    "if(g_measure_plan_override){"
    "returng_measure_plan_override->plan&&"
    "ggml_sycl_moe_multi_gpu_wanted(*g_measure_plan_override->plan);}"
    "returng_moe_multi_gpu_active.load(std::memory_order_acquire);"
)


def executor_helper_reads_the_latch(text: str) -> bool:
    """The call in supports_op is only as good as what the helper reads: the measure
    override's plan under a measure, the process latch otherwise, and nothing else."""
    try:
        _, _, body = braced_body(text, EXECUTOR_HELPER_HEADER)
    except (ValueError):
        return False
    return text.count(EXECUTOR_HELPER_HEADER) == 1 and executable_body(body) == EXECUTOR_HELPER_BODY


def matching_delimiter(text: str, opening: int, open_char: str, close_char: str) -> int:
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == open_char:
            depth += 1
        elif text[position] == close_char:
            depth -= 1
            if depth == 0:
                return position
    raise ValueError(f"unclosed delimiter: {open_char}")


def decision_clauses(code: str):
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    decisions = []
    position = 0
    while position < len(code):
        while position < len(code) and code[position].isspace():
            position += 1
        if position >= len(code):
            break
        if re.match(r"else\b", code[position:]):
            raise ValueError("else clauses are not valid decision-contract syntax")
        if re.match(r"if\b", code[position:]):
            condition_open = code.index("(", position + 2)
            condition_close = matching_delimiter(code, condition_open, "(", ")")
            condition = re.sub(r"\s+", "", code[condition_open + 1 : condition_close])
            body_start = condition_close + 1
            while body_start < len(code) and code[body_start].isspace():
                body_start += 1
            if code[body_start] == "{":
                body_close = matching_delimiter(code, body_start, "{", "}")
                body = code[body_start + 1 : body_close]
                position = body_close + 1
            else:
                body_close = code.index(";", body_start)
                body = code[body_start : body_close + 1]
                position = body_close + 1
            decisions.append(("if", condition, tuple(decision_clauses(body))))
            continue
        statement_end = code.index(";", position)
        statement = re.sub(r"\s+", "", code[position:statement_end])
        if not statement:
            raise ValueError("empty statement is not valid decision-contract syntax")
        if statement.startswith("return"):
            decisions.append(("return", statement[len("return") :]))
        else:
            decisions.append(("statement", statement))
        position = statement_end + 1
    return decisions


def expected_pre_guard_decisions():
    reject = (("return", "false"),)
    return [
        ("statement", "structggml_tensor*a=op->src[0]"),
        ("statement", "structggml_tensor*b=op->src[1]"),
        ("if", "a->ne[3]!=b->ne[3]", reject),
        # A non-F32 src1 is admitted only where a route reads it; the classifier the dispatch uses decides.
        ("if", "b->type!=GGML_TYPE_F32&&!ggml_sycl_mul_mat_src1_has_reader(a,b,op,device)", reject),
        ("statement", "ggml_typea_type=a->type"),
        ("if", "ggml_is_quantized(a_type)&&(ggml_is_permuted(a)||!ggml_is_contiguous(a))", reject),
        ("if", "a_type==GGML_TYPE_Q4_0", (("if", "a->ne[2]!=b->ne[2]||a->ne[2]>2", reject),)),
        # No Q4_1 decline: MMVQ's AOS Q4_1 arm serves a one-row activation (test-sycl-op-support-predicates).
        ("if", "a_type==GGML_TYPE_IQ4_NL||a_type==GGML_TYPE_IQ4_XS||a_type==GGML_TYPE_IQ3_XXS||a_type==GGML_TYPE_IQ3_S||a_type==GGML_TYPE_IQ2_XXS||a_type==GGML_TYPE_IQ2_XS||a_type==GGML_TYPE_IQ2_S||a_type==GGML_TYPE_IQ1_S||a_type==GGML_TYPE_IQ1_M", (("if", "b->ne[1]==1&&ggml_nrows(b)>1", reject),)),
        ("statement", "ggml_typesrc0_type=op->src[0]->type"),
        # llama.cpp-9qjy: a BF16 WEIGHT runs natively from the BF16 bytes the planner placed, so BF16 is admitted
        # exactly when that route is available for this op and refused otherwise. The admission reuses the
        # executor's own predicate (same composed check), so the two cannot drift apart.
        ("if", "src0_type==GGML_TYPE_BF16", (
            ("if", "ggml_sycl_bf16_weight_native_route_available(op->src[0],op->src[1],op,device)", (("return", "true"),)),
            ("return", "false"),
        )),
        ("if", "ggml_is_permuted(a)&&!ggml_is_contiguous(a)&&a->ne[2]>1&&a->ne[3]>1&&src0_type==GGML_TYPE_F16", reject),
        ("if", "!ggml_is_permuted(a)&&ggml_is_permuted(b)&&b->ne[2]>1&&b->ne[3]>1&&a->ne[0]>128&&a->ne[2]==1&&src0_type==GGML_TYPE_F16", reject),
        ("if", "!ggml_is_transposed(a)&&!ggml_is_transposed(b)&&a_type==GGML_TYPE_F16&&b->type==GGML_TYPE_F32&&b->ne[1]==1&&b->ne[3]>1&&b->ne[3]==a->ne[3]&&b->ne[2]>a->ne[2]&&a->nb[1]>ggml_row_size(a_type,a->ne[0])&&b->nb[1]>ggml_row_size(b->type,b->ne[0])&&(((a->nb[1]/ggml_type_size(a_type))&1)!=0||((b->nb[1]/ggml_type_size(b->type))&1)!=0)", reject),
    ]


def mul_mat_type_policy(text: str) -> Tuple[Set[str], bool]:
    start = text.index(TYPE_HELPER_START)
    end = text.index(TYPE_HELPER_END, start)
    helper = text[start:end]
    cases = set(re.findall(r"\bcase\s+GGML_TYPE_([A-Z0-9_]+)\s*:", helper))
    default = re.search(r"\bdefault\s*:\s*return\s+(true|false)\s*;", helper)
    if default is None:
        raise ValueError("MUL_MAT type helper has no Boolean default")
    return cases, default.group(1) == "true"


def helper_labels_flow_to_shared_true(body: str) -> bool:
    normalized = executable_body(body)
    match = re.fullmatch(
        r"switch\(type\)\{((?:caseGGML_TYPE_[A-Z0-9_]+:)+)returntrue;default:returnfalse;\}",
        normalized,
    )
    if match is None:
        return False
    labels = re.findall(r"caseGGML_TYPE_([A-Z0-9_]+):", match.group(1))
    return len(labels) == len(set(labels)) and set(labels) == MUL_MAT_TYPES


def mul_mat_type_supported(text: str, type_name: str) -> bool:
    cases, default = mul_mat_type_policy(text)
    return True if type_name in cases else default


def contract(text: str) -> bool:
    try:
        function = supports_function(text)
        function_body_open = function.index("{")
        early, early_close, early_body = braced_body(function, EARLY_GUARD)
        router_flag = function.index(ROUTER_FLAG, early_close)
        planner, planner_close, planner_body = braced_body(function, PLANNER_GUARD)
        switch = function.index(OP_SWITCH)
        allowed_types, default_type_support = mul_mat_type_policy(text)
        _, _, type_helper_body = braced_body(text, TYPE_HELPER_START)

        switch_body = function[switch:]
        mul_mat_start = switch_body.index("case GGML_OP_MUL_MAT:")
        mul_mat_end = switch_body.index("case GGML_OP_OUT_PROD:", mul_mat_start)
        mul_mat_case = switch_body[mul_mat_start:mul_mat_end]
        case_body_open = mul_mat_case.index("{")
        type_guard = "if (!ggml_sycl_mul_mat_type_supported(a_type)) {"
        type_guard_start, _, type_guard_body = braced_body(mul_mat_case, type_guard)
        planner_decisions = decision_clauses(planner_body)
        planner_control_decisions = tuple(decision for decision in planner_decisions if decision[0] != "statement")
        pre_guard_decisions = decision_clauses(mul_mat_case[case_body_open + 1 : type_guard_start])
    except (IndexError, ValueError):
        return False

    router_residency_exception = executable_body(function[early_close + 1 : planner])
    later_indexed_case = re.search(r"\bcase\s+GGML_OP_MUL_MAT_ID\s*:", switch_body)
    return (
        executor_helper_reads_the_latch(text)
        and function_body_open < early < early_close < router_flag < planner < planner_close < switch
        and executable_body(function[function_body_open + 1 : early]) == EXPECTED_PRE_INDEXED_GUARD_PREFIX
        # A MUL_MAT_ID is admitted by the MMID tables, the batched prompt executor's claim, or the BF16 direct
        # route's one predicate (Task 8g); the route asks the same predicate, so the gate and the route agree.
        and executable_body(early_body) == (
            "constggml_typeindexed_a_type=op->src[0]->type;"
            "if(op->op==GGML_OP_MUL_MAT_ID){"
            "if(!ggml_is_contiguous(op->src[0])){returnfalse;}"
            "if(!moe_mmvq_admission_supports_type(indexed_a_type)&&!ggml_sycl_moe_pp_batched_admits_op(op,device)"
            "&&!ggml_sycl_moe_bf16_direct_route_available(op,device)){"
            "returnfalse;}}"
            "elseif(indexed_a_type!=GGML_TYPE_Q1_0&&indexed_a_type!=GGML_TYPE_NVFP4"
            "&&!ggml_sycl_mul_mat_type_supported(indexed_a_type)){returnfalse;}"
            "returntrue;"
        )
        and "GGML_OP_ADD_ID" in function[early : early_close + 1]
        and "GGML_OP_MUL_MAT_ID" in function[early : early_close + 1]
        and router_residency_exception ==
            "constboolis_multi_gpu_router_logits="
            "ggml_sycl_moe_multi_gpu_for_executor()&&"
            "ggml_sycl_op_is_moe_router_logits_matmul(op);"
        # The planner rejection may log under the supports_op debug switch before it returns false; the debug
        # branch carries no decision of its own (a single logging call), so the only outcome is still `false`.
        and planner_control_decisions == (
            ("if", "ggml_sycl_supports_op_debug_enabled()",
             (("statement", "ggml_sycl_supports_op_debug_log_decline(op,device)"),)),
            ("return", "false"),
        )
        and executable_body(function[planner_close + 1 : switch]) == executable_body(ROW_LIST_HOST_KV_BLOCK)
        and later_indexed_case is None
        and len(re.findall(r"\bcase\s+GGML_OP_MUL_MAT\s*:", switch_body)) == 1
        and "op->op == GGML_OP_MUL_MAT" not in mul_mat_case
        and allowed_types == MUL_MAT_TYPES
        and not default_type_support
        and helper_labels_flow_to_shared_true(type_helper_body)
        and mul_mat_case.count(type_guard) == 1
        and Counter(pre_guard_decisions) == Counter(expected_pre_guard_decisions())
        and executable_body(type_guard_body) == "returnfalse;"
        and executable_body(mul_mat_case[type_guard_start:]) ==
            "if(!ggml_sycl_mul_mat_type_supported(a_type)){returnfalse;}returntrue;}"
    )


def test_row_list_host_kv_decline_is_pinned():
    condition = "if (placement_declines && op->op == GGML_OP_FLASH_ATTN_EXT && op->src[5] != nullptr &&"
    assert contract(SOURCE)
    assert SOURCE.count(condition) == 1
    for mutant in (
        condition.replace("placement_declines && ", ""),
        condition.replace("op->op == GGML_OP_FLASH_ATTN_EXT && ", ""),
        "if (op->op == GGML_OP_MUL_MAT) { return false; }\n    " + condition,
    ):
        assert not contract(SOURCE.replace(condition, mutant)), mutant


def modeled_router_mul_mat_support(text: str, type_name: str, planned_on_host: bool) -> bool:
    """Host-only model of the validated router path after the source contract is locked."""
    if not contract(text):
        return False
    # Router logits bypass only this planner-residency rejection, then enter MUL_MAT.
    is_multi_gpu_router_logits = True
    if planned_on_host and not is_multi_gpu_router_logits:
        return False
    return mul_mat_type_supported(text, type_name)


def replace_in_supports_function(text: str, old: str, new: str) -> str:
    start = text.index(FUNCTION_START)
    end = text.index(FUNCTION_END, start)
    function = text[start:end]
    assert function.count(old) == 1
    return text[:start] + function.replace(old, new, 1) + text[end:]


def replace_in_type_helper(text: str, old: str, new: str) -> str:
    start = text.index(TYPE_HELPER_START)
    end = text.index(TYPE_HELPER_END, start)
    helper = text[start:end]
    assert helper.count(old) == 1
    return text[:start] + helper.replace(old, new, 1) + text[end:]


def test_indexed_moe_early_return_is_the_only_capability_decision() -> None:
    assert contract(SOURCE)


def test_router_logits_bypass_only_planner_then_obey_dense_type_policy() -> None:
    assert not modeled_router_mul_mat_support(SOURCE, "FUTURE_UNKNOWN_TYPE", planned_on_host=True)
    assert not modeled_router_mul_mat_support(SOURCE, "NVFP4", planned_on_host=True)
    for supported in ("F32", "Q8_0", "MXFP4"):
        assert modeled_router_mul_mat_support(SOURCE, supported, planned_on_host=True)
        assert modeled_router_mul_mat_support(SOURCE, supported, planned_on_host=False)


def test_no_early_success_can_bypass_indexed_or_switch_validation() -> None:
    before_indexed_guard = replace_in_supports_function(
        SOURCE,
        EARLY_GUARD,
        "return true;\n    " + EARLY_GUARD,
    )
    assert not contract(before_indexed_guard)

    function = supports_function(SOURCE)
    planner, planner_close, _ = braced_body(function, PLANNER_GUARD)
    planner_guard = function[planner : planner_close + 1]
    after_planner_guard = replace_in_supports_function(
        SOURCE,
        planner_guard,
        planner_guard + "\n    return true;",
    )
    assert not contract(after_planner_guard)


def test_planner_guard_rejects_non_boolean_spelled_early_successes() -> None:
    function = supports_function(SOURCE)
    _, _, planner_body = braced_body(function, PLANNER_GUARD)
    assert planner_body.count("return false;") == 1

    for early_success in ("return 1;", "return static_cast<bool>(1);"):
        mutated_body = planner_body.replace(
            "return false;",
            early_success + "\n        return false;",
            1,
        )
        mutated = replace_in_supports_function(SOURCE, planner_body, mutated_body)
        assert not contract(mutated)


def test_router_logits_control_flow_mutations_are_rejected() -> None:
    declaration = (
        "    const bool is_multi_gpu_router_logits =\n"
        "        ggml_sycl_moe_multi_gpu_for_executor() && "
        "ggml_sycl_op_is_moe_router_logits_matmul(op);\n\n"
    )
    old_early_success = (
        "    if (ggml_sycl_moe_multi_gpu_for_executor() && "
        "ggml_sycl_op_is_moe_router_logits_matmul(op)) {\n"
        "        return true;\n"
        "    }\n\n"
    )
    assert not contract(replace_in_supports_function(SOURCE, declaration, old_early_success))

    no_exception = replace_in_supports_function(
        SOURCE,
        PLANNER_GUARD,
        "if (ggml_sycl_op_is_planned_on_host(op, device)) {",
    )
    assert not contract(no_exception)

    all_ops_bypass_planner = replace_in_supports_function(
        SOURCE,
        "const bool is_multi_gpu_router_logits =\n        ggml_sycl_moe_multi_gpu_for_executor() && "
        "ggml_sycl_op_is_moe_router_logits_matmul(op);",
        "const bool is_multi_gpu_router_logits = true;",
    )
    assert not contract(all_ops_bypass_planner)


def test_executor_helper_reads_are_pinned() -> None:
    # Asserted on the clause itself, not through contract(): contract() carries an
    # unrelated pre-existing prefix clause that is already false on this tree, so a
    # "not contract(mutant)" here would pass whether or not the helper pin works.
    assert executor_helper_reads_the_latch(SOURCE)
    # the process latch read replaced by a constant, so every host answers "multi-GPU"
    constant_latch = SOURCE.replace("return g_moe_multi_gpu_active.load(std::memory_order_acquire);",
                                    "return true;", 1)
    assert constant_latch != SOURCE and not executor_helper_reads_the_latch(constant_latch)
    # the measure override's plan ignored: a measure would read the process latch
    no_override = SOURCE.replace("if (g_measure_plan_override) {\n        return g_measure_plan_override->plan && "
                                 "ggml_sycl_moe_multi_gpu_wanted(*g_measure_plan_override->plan);\n    }\n"
                                 "    return g_moe_multi_gpu_active", "    return g_moe_multi_gpu_active", 1)
    assert no_override != SOURCE and not executor_helper_reads_the_latch(no_override)
    # the override answered with the raw request instead of the plan's own condition
    raw_request = SOURCE.replace("ggml_sycl_moe_multi_gpu_wanted(*g_measure_plan_override->plan);",
                                 "ggml_sycl_moe_multi_gpu_requested();", 1)
    assert raw_request != SOURCE and not executor_helper_reads_the_latch(raw_request)


def test_dense_mul_mat_type_policy_fails_closed() -> None:
    assert mul_mat_type_policy(SOURCE) == (MUL_MAT_TYPES, False)
    assert not mul_mat_type_supported(SOURCE, "Q1_0")
    assert not mul_mat_type_supported(SOURCE, "NVFP4")
    assert not mul_mat_type_supported(SOURCE, "FUTURE_UNKNOWN_TYPE")
    assert mul_mat_type_supported(SOURCE, "Q8_0")
    assert mul_mat_type_supported(SOURCE, "MXFP4")


def test_dense_mul_mat_type_policy_mutations_are_rejected() -> None:
    default_open = replace_in_type_helper(SOURCE, "            return false;", "            return true;")
    assert mul_mat_type_supported(default_open, "Q1_0")
    assert mul_mat_type_supported(default_open, "NVFP4")
    assert not contract(default_open)

    allowed_false = replace_in_type_helper(SOURCE, "            return true;", "            return false;")
    assert not contract(allowed_false)

    reordered = replace_in_type_helper(SOURCE, "        case GGML_TYPE_F32:\n", "")
    reordered = replace_in_type_helper(
        reordered,
        "        case GGML_TYPE_IQ4_XS:\n",
        "        case GGML_TYPE_IQ4_XS:\n        case GGML_TYPE_F32:\n",
    )
    assert contract(reordered)

    for positive in ("Q8_0", "MXFP4"):
        removed = replace_in_type_helper(SOURCE, f"        case GGML_TYPE_{positive}:\n", "")
        assert not mul_mat_type_supported(removed, positive)
        assert not contract(removed)

    unknown_added = replace_in_type_helper(
        SOURCE,
        "        case GGML_TYPE_IQ4_XS:\n",
        "        case GGML_TYPE_IQ4_XS:\n        case GGML_TYPE_COUNT:\n",
    )
    assert mul_mat_type_supported(unknown_added, "COUNT")
    assert not contract(unknown_added)

    type_guard = "                if (!ggml_sycl_mul_mat_type_supported(a_type)) {\n"
    pre_guard_mutations = (
        "                return true;\n",
        "                if (a_type == GGML_TYPE_F32) { return false; }\n",
        "                if (a_type == GGML_TYPE_COUNT) { return 1; }\n",
        "                return static_cast<bool>(1);\n",
    )
    for injected in pre_guard_mutations:
        mutated = replace_in_supports_function(SOURCE, type_guard, injected + type_guard)
        assert not contract(mutated)


def test_decision_parser_rejects_else_and_unknown_statements() -> None:
    first_rejection = (
        "                if (a->ne[3] != b->ne[3]) {\n"
        "                    return false;\n"
        "                }"
    )
    else_success = first_rejection + " else { return true; }"
    assert not contract(replace_in_supports_function(SOURCE, first_rejection, else_success))

    unknown_statement = first_rejection + "\n                audit_router_shape();"
    assert not contract(replace_in_supports_function(SOURCE, first_rejection, unknown_statement))


# The tail of the early guard: q1_0/nvfp4 flow on to the runtime route
# oracle (the sanctioned c-wps7 fail-closed class); every other type outside
# the MUL_MAT allowlist is refused here before it can compute wrong answers.
EARLY_RETURN = "return true;"
# The ADD_ID arm of the branch. Since llama.cpp-yitq this is the `else` of a
# MUL_MAT_ID-only guard, so it carries `} else if` and a deeper continuation
# indent than the standalone `if` it replaced. ADD_ID must keep this dense
# allowlist: its src[0] is the F32 activation, not an expert weight, so gating it
# on the MMID coverage tables would refuse every MoE bias-add to the CPU backend.
EARLY_TYPE_GUARD = (
    "} else if (indexed_a_type != GGML_TYPE_Q1_0 && indexed_a_type != GGML_TYPE_NVFP4 &&\n"
    "                   !ggml_sycl_mul_mat_type_supported(indexed_a_type)) {"
)
# The MUL_MAT_ID arm added by llama.cpp-yitq. Wiring is gated in its own file,
# tests/test-sycl-mmid-admission-source.py; pinned here so this gate's own
# mutations cannot silently stop covering the branch they rewrite.
EARLY_MMID_GUARD = "if (op->op == GGML_OP_MUL_MAT_ID) {"


def test_removing_only_early_return_is_rejected() -> None:
    function = supports_function(SOURCE)
    _, _, early_body = braced_body(function, EARLY_GUARD)
    assert early_body.count(EARLY_RETURN) == 1
    mutated_body = early_body.replace(EARLY_RETURN, "", 1)
    assert not contract(replace_in_supports_function(SOURCE, early_body, mutated_body))


def test_reopening_early_guard_to_unconditional_admission_is_rejected() -> None:
    # The pre-b10630 form admitted every expert type into the MoE executor;
    # q2_0 MMID then computed ERR ~90 wrong answers (it had no SYCL kernel; it has
    # one since llama.cpp-s36q phase 4, so tq2_0 stands in below). Stripping the type guard
    # back to a bare `return true;` body must fail the contract.
    function = supports_function(SOURCE)
    _, _, early_body = braced_body(function, EARLY_GUARD)
    assert EARLY_TYPE_GUARD in early_body
    mutated_body = "\n        return true;\n    "
    assert not contract(replace_in_supports_function(SOURCE, early_body, mutated_body))


def test_widening_type_guard_exemptions_is_rejected() -> None:
    # Adding another exempt type (here tq2_0, which has no SYCL kernel) reopens the
    # wrong-answer path.
    function = supports_function(SOURCE)
    _, _, early_body = braced_body(function, EARLY_GUARD)
    assert EARLY_TYPE_GUARD in early_body
    widened = early_body.replace(
        "indexed_a_type != GGML_TYPE_NVFP4",
        "indexed_a_type != GGML_TYPE_NVFP4 && indexed_a_type != GGML_TYPE_TQ2_0",
        1,
    )
    assert not contract(replace_in_supports_function(SOURCE, early_body, widened))


def test_moving_return_immediately_outside_guard_is_rejected() -> None:
    function = supports_function(SOURCE)
    early, early_close, early_body = braced_body(function, EARLY_GUARD)
    guard = function[early : early_close + 1]
    assert early_body.count(EARLY_RETURN) == 1
    moved = guard.replace(EARLY_RETURN, "", 1) + "\n    " + EARLY_RETURN
    assert not contract(replace_in_supports_function(SOURCE, guard, moved))


def test_conditioning_return_on_add_id_is_rejected() -> None:
    function = supports_function(SOURCE)
    _, _, early_body = braced_body(function, EARLY_GUARD)
    assert early_body.count(EARLY_RETURN) == 1
    conditional = early_body.replace(
        EARLY_RETURN,
        "if (op->op == GGML_OP_ADD_ID) { " + EARLY_RETURN + " }",
        1,
    )
    assert not contract(replace_in_supports_function(SOURCE, early_body, conditional))


def test_altering_mul_mat_id_guard_is_rejected() -> None:
    altered = replace_in_supports_function(
        SOURCE,
        EARLY_GUARD,
        "if (op->op == GGML_OP_ADD_ID) {",
    )
    assert not contract(altered)


def test_reinserting_later_mul_mat_id_case_is_rejected() -> None:
    mutated = replace_in_supports_function(
        SOURCE,
        "        case GGML_OP_MUL_MAT:\n",
        "        case GGML_OP_MUL_MAT:\n        case GGML_OP_MUL_MAT_ID:\n",
    )
    assert not contract(mutated)


HOST_DISPATCH_PREDICATE = "static bool ggml_sycl_node_is_host_dispatched(const ggml_tensor * node) {"
EXPECTED_HOST_DISPATCH_BODY = (
    "if(!node||!ggml_sycl_attn_host_dispatch_enabled()){returnfalse;}"
    "if(node->op==GGML_OP_FLASH_ATTN_EXT){"
    "returnggml_sycl_tensor_is_in_kv_host_buft(node->src[1])||ggml_sycl_tensor_is_in_kv_host_buft(node->src[2]);}"
    "if(node->op==GGML_OP_SET_ROWS){returnggml_sycl_tensor_is_in_kv_host_buft(node);}"
    "returnfalse;"
)


def host_dispatch_predicate_ok(text: str) -> bool:
    try:
        _, _, body = braced_body(text, HOST_DISPATCH_PREDICATE)
    except ValueError:
        return False
    return executable_body(body) == EXPECTED_HOST_DISPATCH_BODY


def test_host_dispatch_predicate_cannot_hold_for_indexed_moe() -> None:
    # The supports_op KV-host acceptances above call this predicate (zhcn C6k). The early-return gate is only
    # sound while it is true for nothing but FLASH_ATTN_EXT and SET_ROWS, so its body is pinned whole.
    assert host_dispatch_predicate_ok(SOURCE)
    widened = SOURCE.replace(
        "    if (node->op == GGML_OP_SET_ROWS) {\n        return ggml_sycl_tensor_is_in_kv_host_buft(node);\n    }\n    return false;",
        "    if (node->op == GGML_OP_SET_ROWS) {\n        return ggml_sycl_tensor_is_in_kv_host_buft(node);\n    }\n"
        "    return node->op == GGML_OP_MUL_MAT_ID;",
        1,
    )
    assert widened != SOURCE and not host_dispatch_predicate_ok(widened)
    any_slot = SOURCE.replace("ggml_sycl_tensor_is_in_kv_host_buft(node->src[2]);", "ggml_sycl_tensor_is_in_kv_host_buft(node->src[2]) || true;", 1)
    assert any_slot != SOURCE and not host_dispatch_predicate_ok(any_slot)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

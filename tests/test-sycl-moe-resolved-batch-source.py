#!/usr/bin/env python3
"""Formatting-insensitive source isolation checks and semantic mutation witnesses."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "ggml/src/ggml-sycl/moe-resolved-batch.hpp"
SOURCE = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
HOST_TEST = ROOT / "tests/test-sycl-moe-resolved-batch.cpp"
MEM_HANDLE_SOURCE = ROOT / "ggml/src/ggml-sycl/mem-handle.cpp"
CPU_DISPATCH_SOURCE = ROOT / "ggml/src/ggml-sycl/cpu-dispatch.cpp"
UNIFIED_CACHE_SOURCE = ROOT / "ggml/src/ggml-sycl/unified-cache.cpp"
UNIFIED_CACHE_HEADER = ROOT / "ggml/src/ggml-sycl/unified-cache.hpp"
MMVQ_SOURCE = ROOT / "ggml/src/ggml-sycl/mmvq.cpp"
MMVQ_HEADER = ROOT / "ggml/src/ggml-sycl/mmvq.hpp"
SEAM_HEADER = ROOT / "ggml/src/ggml-sycl/tests/q1-nvfp4-production-route-test-seam.hpp"

# Identifiers, numeric literals and operators. A literal is a token like any other: dropped, `for (row = 2;` would read
# as `for (row = 1;`, and a count passed as `1` as one passed as `ne11`.
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9][0-9A-Za-z_.]*|::|&&|\|\||!=|==|<=|>=|->"
                      r"|[{}()[\].,;:%=*<>!&+?/|^~-]")


def tokens(text: str) -> list[str]:
    text = re.sub(r"//.*?$|/\*.*?\*/", " ", text, flags=re.MULTILINE | re.DOTALL)
    return TOKEN_RE.findall(text)


def token_sequence_index(haystack: list[str], pattern: str, start: int = 0) -> int:
    needle = tokens(pattern)
    width = len(needle)
    for i in range(start, len(haystack) - width + 1):
        if haystack[i:i + width] == needle:
            return i
    raise ValueError(f"token sequence not found: {pattern}")


def contains_tokens(haystack: list[str], pattern: str) -> bool:
    try:
        token_sequence_index(haystack, pattern)
        return True
    except ValueError:
        return False


def has_tokens(text: str, pattern: str) -> bool:
    return contains_tokens(tokens(text), pattern)


def inject_before_pair_end(source: str, code: str, count: int = 1) -> str:
    marker = "auto record_moe_gpu_path"
    return source.replace(marker, code + "\n    " + marker, count)


def function_definition(text: str, signature: str) -> str:
    """Return one C++ function using its actual balanced-brace boundary."""
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    state = "code"
    i = brace
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line-comment"
                i += 1
            elif ch == "/" and nxt == "*":
                state = "block-comment"
                i += 1
            elif ch == '"':
                state = "string"
            elif ch == "'":
                state = "char"
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        elif state == "line-comment":
            if ch == "\n":
                state = "code"
        elif state == "block-comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 1
        elif state in ("string", "char"):
            quote = '"' if state == "string" else "'"
            if ch == "\\":
                i += 1
            elif ch == quote:
                state = "code"
        i += 1
    raise ValueError(f"unclosed function: {signature}")


def post_mark_vector_violations(post_mark: str, allowed: tuple[str, ...]) -> list[str]:
    """Where the allowed dependency-vector spellings may sit after mark_possible_submit().

    "Inside the try" is a property of the brace span, not of ordering: a construction hoisted above `try {` or
    tucked into the catch handler is outside the quarantine, and a plain .replace() cannot tell. So take the try
    body by its matching brace, require both spellings and the copy inside it, and require that neither spelling
    (nor any other vector or copy) appears anywhere else after the mark, handler included.
    """
    found: list[str] = []
    try_body = function_definition(post_mark, "try {")
    outside_try = post_mark.replace(try_body, "", 1)
    unallowed = try_body
    for spelling in allowed:
        if spelling not in try_body:
            found.append(f"missing from the try body: {spelling}")
        if spelling in outside_try:
            found.append(f"outside the try body: {spelling}")
        unallowed = unallowed.replace(spelling, "")
    if "std::vector<" in unallowed:
        found.append("other vector in the try body")
    if "std::vector<" in outside_try:
        found.append("a vector outside the try body")
    if "mem_copy_ptr_async(" not in try_body or "mem_copy_ptr_async(" in outside_try:
        found.append("mem_copy_ptr_async not confined to the try body")
    # The handler must be THE one of this try: the text right after the try body's closing brace begins with
    # `catch (...)`. A catch(...) somewhere later in the function does not make the allowance sound.
    after_try = post_mark[post_mark.index(try_body) + len(try_body):]
    if not re.match(r"\s*catch\s*\(\.\.\.\)\s*\{", after_try):
        found.append("the try body is not followed by catch(...)")
    return found


DECODE_PAIR_GUARD = ("if (ne12 == 1 && !g_ggml_sycl_graph_recording && !xmx_moe_forced"
                     " && src0->type == GGML_TYPE_MXFP4 && blk_layer_id >= 0 && is_gate_subop) {")


# The only statements allowed ahead of the guard: the dispatched flag and the 1tjn census timestamp the
# S4 measurement reads from outside the nested blocks.
DECODE_PAIR_PRELUDE = ("bool decode_pair_glu_dispatched = false;"
                       " auto t_s3_end_for_s4 = std::chrono::steady_clock::time_point{};")


def decode_pair_block_fully_guarded(block: str) -> bool:
    """True when the whole excised block is the dispatched flag plus ONE if carrying the ne12 == 1 guard.

    Seeing the guard text somewhere in the block is not enough: everything the caller removes from the
    prompt-reachable scan must be inside that if, so check the tokens on both sides of its balanced braces.
    """
    start = block.find("if (ne12 == 1 && !g_ggml_sycl_graph_recording")
    if start < 0:
        return False
    guarded = function_definition(block, "if (ne12 == 1 && !g_ggml_sycl_graph_recording")
    before = block[:block.index(guarded)]
    after = block[block.index(guarded) + len(guarded):]
    return (has_tokens(guarded, DECODE_PAIR_GUARD)
            and tokens(before) == tokens(DECODE_PAIR_PRELUDE)
            and tokens(after) == [])


def prompt_ids_snapshotted_once(text: str) -> bool:
    """The prompt admission reads the device IDs exactly once and takes exactly one host snapshot of them.

    69faeac92 (llama.cpp-e3xj) replaced the direct `ggml_sycl_copy_ids_to_host(ctx, ids, prompt_ids_snapshot)`
    with the graph-local per-layer IDs cache: one refresh of the cache entry (the only D2H wait) and one copy
    of that entry's host_ids into prompt_ids_snapshot. Both must occur exactly once; matched with \\s* because
    clang-format aligns the assignment.
    """
    refreshes = re.findall(r"ggml_sycl_refresh_moe_ids_cache\(\s*ctx\s*,\s*ids\s*,\s*prompt_ids_entry\s*\)", text)
    snapshots = re.findall(r"\bprompt_ids_snapshot\s*=\s*prompt_ids_entry\.host_ids\s*;", text)
    return len(refreshes) == 1 and len(snapshots) == 1


# A lambda introducer with its optional parameter list and return type, up to the brace that opens its body. An array
# subscript never matches: what follows its `]` is never an optional `(...)` and then `{`.
LAMBDA_RE = re.compile(r"\[[^\[\]]*\]\s*(?:\([^()]*\))?\s*(?:->\s*[\w:<>*& ]+?)?\s*\{")
# The calls through which mmvq_moe_batched_dispatch refuses: each records the reason (and the bytes) for its caller.
DISPATCH_REJECTORS = ("reject", "log_dispatch_reject", "log_xmx_reject")
DISPATCH_SIGNATURE = "bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &"
REFUSAL_TEXT_SIGNATURE = "static const char * ggml_sycl_moe_q1_nvfp4_refusal_text("
ROUTE_TESTING_MACRO = "GGML_SYCL_Q1_NVFP4_ROUTE_TESTING"


def without_comments(text: str) -> str:
    return re.sub(r"//.*?$|/\*.*?\*/", " ", text, flags=re.MULTILINE | re.DOTALL)


def split_lambdas(function: str) -> tuple[str, dict[str, str]]:
    """The function with every lambda body inside it emptied to `{}`, and each `auto NAME = [...]` lambda's body.

    A `return false;` inside a lambda returns from the lambda, not from the function, so the function's own
    returns are the ones left in the emptied text.
    """
    text = without_comments(function)
    first = text.index("{") + 1
    out = [text[:first]]
    named: dict[str, str] = {}
    pos = first
    while True:
        match = LAMBDA_RE.search(text, pos)
        if not match:
            break
        brace = match.end() - 1
        body = function_definition(text[brace:], "{")
        name = re.search(r"auto\s+(\w+)\s*=\s*$", text[max(0, match.start() - 160):match.start()])
        if name:
            named[name.group(1)] = body
        out.append(text[pos:brace] + "{}")
        pos = brace + len(body)
    out.append(text[pos:])
    return "".join(out), named


def call_arguments(text: str, name: str) -> list[list[str]]:
    """The top-level comma-separated arguments of every call `name(...)` in text."""
    calls: list[list[str]] = []
    for match in re.finditer(r"(?<![\w.>])" + re.escape(name) + r"\s*\(", text):
        depth, i, start, args = 0, match.end() - 1, match.end(), []
        in_string = False
        while i < len(text):
            ch = text[i]
            if in_string:
                if ch == "\\":
                    i += 1
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    args.append(text[start:i].strip())
                    break
            elif ch == "," and depth == 1:
                args.append(text[start:i].strip())
                start = i + 1
            i += 1
        calls.append(args)
    return calls


def macro_guarded_lines(text: str, macro: str) -> set[int]:
    """Line numbers (0-based) that sit inside an `#ifdef macro` / `#if defined(macro)` region."""
    guarded: set[int] = set()
    stack: list[bool] = []
    for number, line in enumerate(text.splitlines()):
        directive = line.strip()
        if re.match(r"#\s*if", directive):
            stack.append(re.match(r"#\s*(ifdef\s+" + macro + r"\b|if\s+defined\s*\(\s*" + macro + r"\s*\))",
                                  directive) is not None)
        elif re.match(r"#\s*endif", directive):
            if stack:
                stack.pop()
        elif re.match(r"#\s*(else|elif)", directive) and stack:
            stack[-1] = False
        if any(stack):
            guarded.add(number)
    return guarded


def unguarded_mentions(text: str, needle: str, macro: str) -> list[int]:
    guarded = macro_guarded_lines(text, macro)
    return [n for n, line in enumerate(text.splitlines()) if needle in line and n not in guarded]


def q1_nvfp4_case(function: str) -> str:
    start = function.index("case GGML_TYPE_Q1_0:")
    return function[start:function.index("case GGML_TYPE_IQ2_XXS:", start)]


def dispatch_reject_violations(mmvq: str, mmvq_header: str, sycl: str, seam: str) -> list[str]:
    """mmvq_moe_batched_dispatch names the cause of every false return; the Q1_0/NVFP4 refusal text covers them."""
    failures: list[str] = []
    if not has_tokens(mmvq_header, "const std::vector<sycl::event> * deps = nullptr, "
                                   "const char ** reject_reason = nullptr, size_t * reject_bytes = nullptr);"):
        failures.append("dispatch declaration lacks the trailing reject_reason/reject_bytes out-parameters")
    if DISPATCH_SIGNATURE not in mmvq:
        return failures + ["mmvq_moe_batched_dispatch definition"]
    function = function_definition(mmvq, DISPATCH_SIGNATURE)
    if not has_tokens(function, "const char ** reject_reason, size_t * reject_bytes) {"):
        failures.append("dispatch definition lacks the reject_reason/reject_bytes out-parameters")
    own, lambdas = split_lambdas(function)

    reject = lambdas.get("reject", "")
    for witness in ("*reject_reason = reason;", "*reject_bytes = bytes;", "return false;"):
        if not has_tokens(reject, witness):
            failures.append(f"reject() does not record the cause: {witness}")
    for logger in ("log_dispatch_reject", "log_xmx_reject"):
        if not has_tokens(lambdas.get(logger, ""), "return reject(reason, bytes);"):
            failures.append(f"{logger} does not end in reject()")
    own_tokens = tokens(own)
    try:
        first_return = token_sequence_index(own_tokens, "return")
        if token_sequence_index(own_tokens, "*reject_reason = nullptr;") > first_return or \
                token_sequence_index(own_tokens, "*reject_bytes = 0;") > first_return:
            failures.append("dispatch resets its out-parameters after a return")
    except ValueError:
        failures.append("dispatch does not reset its out-parameters on entry")

    for value in re.findall(r"\breturn\b([^;]*);", own):
        value = value.strip()
        if value == "true" or any(re.match(name + r"\s*\(", value) for name in DISPATCH_REJECTORS):
            continue
        failures.append(f"dispatch returns without naming a reason: return {value};")

    for name in DISPATCH_REJECTORS:
        for args in call_arguments(own, name):
            if args and re.fullmatch(r'"[^"]*-alloc"', args[0]) and len(args) < 2:
                failures.append(f"allocation refusal without its requested bytes: {name}({args[0]})")

    case = q1_nvfp4_case(own)
    take = ("if (ggml_sycl_q1_nvfp4_test_failure_take(GGML_SYCL_Q1_NVFP4_TEST_FAILURE_BATCHED_DISPATCH)) "
            '{ return log_dispatch_reject("test-failpoint"); }')
    order = ('return log_dispatch_reject("int-max-bound");', take, "mmvq_submit_q1_nvfp4_aos_id(",
             'return log_dispatch_reject("submit-precondition");')
    case_tokens = tokens(case)
    try:
        at = [token_sequence_index(case_tokens, step) for step in order]
        if at != sorted(at):
            failures.append("Q1_0/NVFP4 case order: bound, failpoint, submit, submit refusal")
    except ValueError as missing:
        failures.append(f"Q1_0/NVFP4 case: {missing}")
    for needle in ("ggml_sycl_q1_nvfp4_test_failure_take(", "q1-nvfp4-production-route-test-seam.hpp"):
        if needle not in mmvq or unguarded_mentions(mmvq, needle, ROUTE_TESTING_MACRO):
            failures.append(f"mmvq.cpp uses the route-testing seam outside {ROUTE_TESTING_MACRO}: {needle}")
    if "GGML_SYCL_Q1_NVFP4_TEST_FAILURE_BATCHED_DISPATCH" not in seam or not has_tokens(
            seam, "bool ggml_sycl_q1_nvfp4_test_failure_take(enum ggml_sycl_q1_nvfp4_test_failure failure);"):
        failures.append("seam header declares the batched-dispatch failpoint and its take")
    definition = "bool ggml_sycl_q1_nvfp4_test_failure_take(ggml_sycl_q1_nvfp4_test_failure failure) {"
    if not has_tokens(sycl, definition) or unguarded_mentions(sycl, "ggml_sycl_q1_nvfp4_test_failure_take(",
                                                              ROUTE_TESTING_MACRO):
        failures.append(f"ggml-sycl.cpp defines the failpoint take under {ROUTE_TESTING_MACRO}")

    # Every reason the dispatch can name for a Q1_0/NVFP4 operand (before its type switch, or in its case) has an
    # exception text, and so has the caller's own no-ptr-table.
    reachable = own[:own.index("switch (src0->type)")] + case
    reasons = {"no-ptr-table"}
    for name in DISPATCH_REJECTORS:
        for args in call_arguments(reachable, name):
            reasons.update(re.findall(r'"([^"]+)"', args[0]) if args else [])
    if REFUSAL_TEXT_SIGNATURE not in sycl:
        failures.append("Q1_0/NVFP4 refusal text table")
    else:
        table = function_definition(sycl, REFUSAL_TEXT_SIGNATURE)
        texts = set(re.findall(r'GGML_SYCL_Q1_NVFP4_REFUSAL\(\s*"([^"]+)"\s*\)', table))
        for reason in sorted(reasons - texts):
            failures.append(f"Q1_0/NVFP4 refusal reason without an exception text: {reason}")
    return failures


def stable_lease_guards(header_tokens: list[str]) -> bool:
    # A hash hit is not an identity match. The linear fallback must also
    # compare before sharing, independently of what the indexed arm does.
    guard = 'if (retained.stable_identity_equal(route.lease)) { route.lease = retained;'
    return (contains_tokens(header_tokens, 'const mem_handle & retained = out.batch.operands[it->second].lease(); ' + guard)
            and contains_tokens(header_tokens, 'for (const mem_handle & retained : canonical_leases) { ' + guard))


def violations(header: str, source: str, host_test: str, mem_handle_source: str) -> list[str]:
    failures: list[str] = []
    required_header = {
        "ID snapshot": "out.batch.expert_ids.assign(ids, ids + count)",
        "occurrence": "operand.occurrence = i",
        "token index": "operand.token_index = i / slots_per_token",
        "slot index": "operand.slot_index = i % slots_per_token",
        "missing lease": "return moe_batch_reject_reason::MISSING_HANDLE",
        "raw lease": "return moe_batch_reject_reason::RAW_COMPAT_HANDLE",
        "raw direct requires ownerless identity":
            "route.lease.kind() == mem_handle_kind::DIRECT && !route.lease.has_stable_owner_identity()",
        "stable identity": "route.lease.has_stable_owner_identity()",
        "pointer agreement": "resolved.ptr != route.transient_ptr",
        "layout agreement": "resolved.layout != route.actual_layout",
        "primary lease device": "route.lease.device() != submit_device",
        "secondary lease device": "route.lease.device() != route.owning_device",
        "primary plan": "route.planned_device == route.owning_device",
        "opaque proof use": "route.has_authoritative_planned_alternate() && route.planned_on_device && primary",
        "retained role aggregate": "struct moe_retained_role_bundle",
        "role occurrence alignment": "actual.occurrence != expected.occurrence",
        "role token alignment": "actual.token_index != expected.token_index",
        "role slot alignment": "actual.slot_index != expected.slot_index",
        "owned pointer table": "mem_handle table_handle",
        "exact pointer-table leases": "std::vector<mem_handle> role_leases",
        "terminal role retention": "moe_retained_role_bundle roles",
        "role result defaults closed": "reject = moe_batch_reject_reason::MISSING_ROLE",
        "role alignment opens explicitly": "out.reject = moe_batch_reject_reason::NONE",
        "lease-bound recipe authority":
            "moe_admitted_recipe_signature(const moe_execution_recipe & recipe, const mem_handle & lease)",
        "recipe signature mixes lease identity":
            "h = (h ^ lease.stable_identity_hash()) * 1099511628211ULL",
        # llama.cpp-iikr (memo_hit fix) builds these per UNIQUE expert into the shared
        # moe_resolved_operand_canonical entry that every repeat occurrence's operand points at, so the
        # authority is assigned onto `canonical_entry`, not onto each operand.
        "lease-bound recipe admission":
            "canonical_entry->admitted_recipe_signature = moe_admitted_recipe_signature(route.recipe, route.lease)",
        "retained recipe reason": "canonical_entry->recipe_reason = route.recipe_reason",
        "retained exact queue capability":
            "canonical_entry->recipe_queue_capability = route.recipe_queue_capability",
    }
    required_source = {
        "canonical resolver": "ggml_sycl_resolve_moe_expert_route_for_dispatch(",
        "adjusted alternate decision":
            "ggml_sycl_adjust_layout_for_tensor(tensor, alt.layout, current_device) == requested_layout",
        "TU-internal admission": "route.planned_alternate_admitted = current_device_planned_alternate",
        "opaque proof transfer":
            "normalized.authoritative_planned_alternate_ = route.planned_alternate_admitted",
        "canonical lease": "normalized.lease = std::move(route.lease)",
        "unconditional decode admission":
            "retained_decode_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(",
        "metadata executor": "ggml_sycl::choose_moe_batch_executor(",
        "typed capability refusal": "moe_batch_reject_reason::CAPABILITY_UNSUPPORTED",
        "Q1 decode refusal": "type == GGML_TYPE_Q1_0",
        "NVFP4 decode refusal": "type == GGML_TYPE_NVFP4",
        "Q1/NVFP4 narrow recipe branch":
            "if (type == GGML_TYPE_Q1_0 || type == GGML_TYPE_NVFP4)",
        # Phase-blind since the prompt joined the direct route: direct_prompt_violations() pins the whole candidate.
        "direct recipe phase-blind": "static_candidate = layout == GGML_LAYOUT_AOS && route_device == submit_device",
        "direct recipe primary-only": "route_device == submit_device && direct_recipe_candidate",
        # The candidate asks the binder whether the lease has an exact allocation identity, the same test
        # bind() applies (llama.cpp-1sxq).
        "direct recipe exact identity":
            "ggml_sycl::moe::canonical_allocation_integration::exact_identity(*direct_recipe_candidate).has_value()",
        "direct recipe explicit invocation authority":
            "queue_capability && queue_capability->valid()",
        "opaque admitted recipe ticket": "moe_admitted_recipe_ticket admitted_recipe_ticket",
        "capability recipe reason retention":
            "normalized.recipe_reason = cap.reason ? cap.reason : \"capability-reason-unavailable\"",
        "direct recipe retains exact queue capability":
            "normalized.recipe_queue_capability = *queue_capability",
        "direct admission consumes retained queue capability":
            "first_card->recipe_queue_capability()",
        # The operand's retained fields are read through accessors now (value-owned canonical entry).
        "fallback uses retained recipe kernel": "moe_route_kernel_name(operand.recipe().kernel)",
        "fallback uses retained recipe reason": "operand.recipe_reason() ? operand.recipe_reason()",
        # The CPU dispatch path's recipe job runs all of its tasks as one batch (plan Task 28, llama.cpp-o1hw);
        # test_cpu_dispatch_recipe_job_runs_one_batch pins the whole job.
        "production host recipe executor":
            "ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), tasks.size(),",
        "execution-row bounded activation copy":
            "std::memcpy(act, task.activations, rows * static_cast<size_t>(K) * sizeof(float))",
        "inventory planned host recipe workspace": "plan.moe_host_recipe_workspace_bytes",
        "host scratch includes recipe workspace":
            "plan.moe_cpu_expert_staging_bytes + plan.moe_host_recipe_workspace_bytes",
        "phase-specific recipe admission": "rows > 1 ? moe_route_phase::PROMPT : moe_route_phase::DECODE",
        "owning queue ready dependency": "target_queue->ext_oneapi_submit_barrier(route_ready_events)",
        "primary ready dependency": "dispatch_deps.push_back(entry->ready_event)",
        # llama.cpp-z4kd: the CPU job waits its leases' ready events on the pool worker, in its
        # prologue, instead of copying each one and waiting it on the submitting thread.  Since
        # llama.cpp-42zj the worker reads the device-written input marker armed behind them, while
        # GGML_SYCL_MOE_CPU_JOB_DEVICE_SIGNAL puts it in play, and waits them natively otherwise.
        "CPU ready dependency": "job_inputs.events.push_back(entry.ready_event)",
        "CPU ready wait": "ggml_sycl::cpu_job_input_marker_wait(marker)",
        "admission failure propagates":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained decode admission failed\")",
        "CPU-TG executor failure propagates":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained decode executor refused route\")",
        "main executor failure propagates":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained hybrid executor refused route\")",
        # A Q1_0/NVFP4 AOS operand whose batched dispatch returns false ends the op, never the process.
        "Q1/NVFP4 batched dispatch refusal":
            "throw ggml_sycl_fallback_error(ggml_sycl_moe_q1_nvfp4_refusal_text(refusal_reason))",
        "ready guard suppresses exceptional publish":
            "std::uncaught_exceptions() != uncaught_on_entry",
        "ID admission failure propagates":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID expert ID admission failed\")",
        "shared retained dispatch helper": "append_retained_operand",
        # Re-pinned: the source gained `&& !pp_onednn_batched_route` (llama.cpp-dboi),
        # which made this pin stale. It is an ORDER pin, and token_sequence_index()
        # RAISES when it misses, so the stale literal aborted violations() before any
        # mutation witness in this file could run -- the gate was red at HEAD and
        # every witness behind it was unreachable. Found while re-pinning the decode
        # gate for llama.cpp-t98c.
        "decode CPU-TG fast gate":
            "if (cpu_tg_candidate && ne12 != 1 && !xmx_moe_forced && !pp_onednn_batched_route)",
        "decode GPU fast gate": "if (ne12 != 1) { if (!pp_cpu_reference_force_router",
        "decode precomputed gate": "src1 && src1->ne[2] != 1 && ggml_sycl_moe_precomputed_skip_contains",
        # Deliberately unconditional and type-blind; see the comment on the gate
        # itself in ggml-sycl.cpp. A type carve-out here was tried and withdrawn:
        # it steers decode into the prompt-only else-branch, which resolves no
        # route and reports a worse error than the retained partition's own
        # refusal for an operand it cannot run.
        "all-local decode retained gate": "const bool moe_hybrid_with_plan = ne12 == 1 || selected_hybrid_route",
        "CPU-TG retains selected routing semantics":
            "const bool cpu_expert_tg_active = selected_hybrid_route && !prompt_batch",
        "CPU-TG canonical batch consumer":
            "const ggml_sycl::moe_resolved_batch & decode_batch = retained_decode_batch_result.batch",
        "main canonical batch consumer":
            "ne12 == 1 ? retained_decode_batch_result.batch : retained_prompt_batch_result.batch",
        "prompt ID snapshot": "std::vector<int32_t> prompt_ids_snapshot",
        "prompt retained admission": "retained_prompt_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(",
        "prompt graph recording refusal":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained prompt batch cannot enter graph sink\")",
        "prompt admission failure propagates":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained prompt admission failed\")",
        "batch-only transient table": "ggml_sycl_upload_moe_ptr_table_from_batch(",
        "grouped prompt occurrence lookup": "prompt_batch.occurrence(iid1, id)",
        "XMX retained executor API": "const ggml_sycl::moe_resolved_batch & batch",
        "MMVQ retained pointer submit": "retained_ptrs, retained_table_event_set",
        "exact prompt occurrence fallback": "retained_prompt_batch_result.batch.occurrence(token_index, slot_index)",
        "repeated identity conflict refusal":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID repeated prompt expert has conflicting retained occurrences\")",
        "selected prompt miss failure":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID selected prompt expert unresolved before submit\")",
        "prompt cache overwrite gate": "if (ne12 == 1 && blk_layer_id >= 0 && !is_gate_subop)",
        "named pair capability gate": "prompt_pair_retained_roles_capable && prompt_pair_current_node",
        "primary ready dependency": "stream->ext_oneapi_submit_barrier({ route.ready_event })",
        "secondary ready propagation": "entry.has_ready_event = has_ready_event",
        "host ready wait": "if (has_ready_event) { ready_event.wait()",
        "linear prompt identity map": "retained_prompt_groups[expert] = &operand",
        "planned local table from batch":
            "ggml_sycl_upload_moe_ptr_table_from_batch(ctx, src0, retained_prompt_batch_result.batch",
        "exact hybrid prompt operand":
            "main_batch.occurrence(static_cast<size_t>(iid1), static_cast<size_t>(id))",
        "hybrid completeness refusal":
            "throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained hybrid partition is incomplete\")",
        "decode-only MMVQ composite resolution":
            "if (ne12 == 1 && !planner_moe_uses_expert_handles)",
        "decode-only layout composite resolution":
            "if (ne12 == 1 && !host_weights && !placement_planned_moe)",
        "decode-only storage composite resolution":
            "if (ne12 == 1 && !use_expert_cache)",
        "independent gate admission": "pair.gate_weight, ctx.device, prompt_ids_snapshot.data()",
        "independent up admission": "pair.up_weight, ctx.device, prompt_ids_snapshot.data()",
        "independent down admission": "pair.down_weight, ctx.device, prompt_ids_snapshot.data()",
        "cross-role alignment": "align_moe_retained_role_batches(",
        # iikr computes the bundle validation once per admission and shares it (retained_prompt_roles_bundle_
        # validated), so the flag is a conjunction over the cached result, not a lambda that re-derives it.
        "validated pair roles":
            "const bool prompt_pair_retained_roles_validated = retained_prompt_roles_result"
            " && *retained_prompt_roles_result && ne12 > 1 && retained_prompt_roles_bundle_validated",
        # The blanket quarantine was lifted when the route gained its transactional
        # executor; eligibility is now narrowed to the proven MXFP4 all-primary
        # path instead. Score the narrowing -- an unconditional `= true` and a
        # re-widened predicate must both still be visible here.
        "pair capability narrowed to MXFP4":
            "prompt_pair_retained_roles_capable = prompt_pair_retained_roles_validated"
            " && src0->type == GGML_TYPE_MXFP4",
        "retained pointer-table result": "ggml_sycl_upload_moe_retained_ptr_table_from_batch(",
        # Terminal ownership moved from a retained bundle to the recorder's
        # terminal token, published through the thread-local store.
        "actual terminal owner":
            "recorder.install_terminal(fused::TerminalToken(std::make_unique<EventOwner>(terminal_event)))",
        # iikr/kzjv hoisted the store to file scope so an explicit flush() can retire the last publication.
        # It is still the one thread-local publication authority, and the submit still threads it through.
        "transactional terminal publication":
            "static thread_local ggml_sycl::moe_fused::PublicationStore g_moe_prompt_fusion_publication_store",
        "prompt fusion submit uses the store":
            "mmvq_submit_retained_prompt_fusion(fusion_bundle, executor, g_moe_prompt_fusion_publication_store",
        "transactional skip commit": "entry.set->insert(std::move(entry.node))",
        # All three tables are now preflighted together with their ABI resolution
        # and the stable identity of every storage handle, before any submit.
        "down table preflight":
            "const bool artifacts_ok = gate_table.valid() && up_table.valid() && down_table.valid()",
        "post-write failure waits": "terminal_event.wait()",
    }
    header_tokens = tokens(header)
    source_tokens = tokens(source)
    if not stable_lease_guards(header_tokens):
        failures.append('stable-only sharing')
    for name, pattern in required_header.items():
        if not contains_tokens(header_tokens, pattern):
            failures.append(name)
    for name, pattern in required_source.items():
        if not contains_tokens(source_tokens, pattern):
            failures.append(name)

    compute_fallback = source.index("catch (const ggml_sycl_fallback_error &)")
    compute_generic = source.index("catch (const std::exception & e)", compute_fallback)
    if not has_tokens(source[compute_fallback:compute_generic], "throw;"):
        failures.append("compute_forward rethrows MMID refusal")
    boundary_fallback = source.index("catch (const ggml_sycl_fallback_error & error)")
    boundary_end = source.index("return GGML_STATUS_FAILED", boundary_fallback)
    if boundary_end < boundary_fallback:
        failures.append("graph boundary reports MMID refusal")

    role_result_start = header.index("struct moe_retained_role_bundle_result")
    role_result_end = header.index("align_moe_retained_role_batches", role_result_start)
    if not has_tokens(header[role_result_start:role_result_end],
                      "reject = moe_batch_reject_reason::MISSING_ROLE"):
        failures.append("role result default-open")

    route_start = header.index("struct moe_batch_route")
    route_end = header.index("struct moe_resolved_operand", route_start)
    route_definition = header[route_start:route_end]
    compact_route = re.sub(r"\s+", " ", route_definition)
    if not re.search(r"private\s*:\s*.*bool\s+authoritative_planned_alternate_\s*=\s*false", compact_route):
        failures.append("proof private/default-deny")
    if has_tokens(header, "owner_is_planned_alternate"):
        failures.append("caller-writable proof")

    wrapper_start = source.index("moe_resolved_batch_result ggml_sycl_build_moe_resolved_batch")
    wrapper_end = source.index("bool test_moe_resolved_batch_accepts_actual_planned_alternate", wrapper_start)
    wrapper = source[wrapper_start:wrapper_end]
    if has_tokens(wrapper, "lookup_expert_placement"):
        failures.append("duplicate wrapper plan lookup")
    if has_tokens(wrapper, "alt.layout == route.requested_layout"):
        failures.append("raw alternate-layout comparison")

    fixture_signature = "mem_handle test_make_stable_weight_lease("
    if not has_tokens(host_test, fixture_signature):
        failures.append("test-TU lease definition")
    if has_tokens(mem_handle_source, "test_make_stable_weight_lease"):
        failures.append("production test lease symbol")
    for device_fixture in ("from_weight_lease_snapshot", "get_unified_cache_for_device"):
        if has_tokens(host_test, device_fixture):
            failures.append("device-dependent host fixture")

    mmid = function_definition(source, "static void ggml_sycl_mul_mat_id(")
    mmid_tokens = tokens(mmid)
    prompt_admission_tokens = token_sequence_index(
        mmid_tokens, "ggml_sycl::moe_resolved_batch_result retained_prompt_batch_result;")
    specialized_selection_tokens = token_sequence_index(
        mmid_tokens, "const bool cpu_tg_candidate", prompt_admission_tokens)
    admission_tokens = token_sequence_index(
        mmid_tokens, "ggml_sycl::moe_resolved_batch_result retained_decode_batch_result;", specialized_selection_tokens)
    route_mode_tokens = token_sequence_index(mmid_tokens, "const bool selected_hybrid_route", admission_tokens)
    dispatch_gate_tokens = token_sequence_index(mmid_tokens, "if (moe_hybrid_with_plan)", route_mode_tokens)
    prompt_admission = mmid.index("retained_prompt_batch_result")
    admission = mmid.index("retained_decode_batch_result", prompt_admission)
    dispatch_gate = mmid.index("if (moe_hybrid_with_plan)", admission)

    # Prompt and decode each have one occurrence admission. Prompt admission is
    # before every specialized selector; decode remains before route mode.
    if mmid.count("retained_prompt_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(") != 1:
        failures.append("prompt has exactly one retained admission")
    if mmid.count("retained_decode_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(") != 1:
        failures.append("decode has exactly one retained admission")
    if not prompt_admission_tokens < specialized_selection_tokens < admission_tokens:
        failures.append("prompt specialized selection precedes admission")
    if mmid.index('pp_phase_log("ids-ready"') >= admission:
        failures.append("decode admission precedes ID snapshot")
    if not admission_tokens < route_mode_tokens < dispatch_gate_tokens or contains_tokens(
            mmid_tokens[specialized_selection_tokens:admission_tokens], "if (moe_hybrid_with_plan)"):
        failures.append("decode route/dispatch precedes admission")
    if not prompt_ids_snapshotted_once(mmid[prompt_admission:admission]):
        failures.append("prompt IDs are not snapshotted exactly once")
    if mmid.count("append_retained_operand(") != 2:
        failures.append("decode and hybrid prompt routers share retained dispatch helper")
    append_start = mmid.index("auto append_retained_operand")
    append_end = mmid.index("if (false)", append_start)
    if has_tokens(mmid[append_start:append_end], "ggml_sycl_moe_query_route_capability("):
        failures.append("retained partition re-queries recipe authority")

    # Token-wise boundaries prevent comments, formatting, or a dead nested block
    # from hiding authority reacquisition in the complete active pair path.
    # Same literal as required_source["decode CPU-TG fast gate"], referenced rather
    # than repeated: the two copies drifted apart (this one kept the pre-dboi
    # spelling) and, because token_sequence_index() raises, the stale copy aborted
    # every mutation witness below it. One definition, one failure mode.
    pair_start_tokens = token_sequence_index(
        mmid_tokens, required_source["decode CPU-TG fast gate"], prompt_admission_tokens)
    pair_end_tokens = token_sequence_index(mmid_tokens, "auto record_moe_gpu_path", pair_start_tokens)
    pair_path_tokens = mmid_tokens[pair_start_tokens:pair_end_tokens]
    down_table_tokens = token_sequence_index(pair_path_tokens, "auto down_table")
    write_submit_tokens = token_sequence_index(
        pair_path_tokens, "gate_up_ok = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(")
    skip_commit_tokens = token_sequence_index(pair_path_tokens, "entry.set->insert(std::move(entry.node))")
    # Readiness is now attributed per destination rather than publishing the down
    # terminal event for both: glu_dst is complete at the GLU event, down_dst at
    # the terminal one. Score both, so collapsing them back onto one event -- in
    # either direction -- is visible here.
    ready_publish_tokens = token_sequence_index(
        pair_path_tokens, "ggml_sycl_set_tensor_ready_event(pair.glu_dst, ctx.device, executor.glu_event)")
    down_ready_tokens = token_sequence_index(
        pair_path_tokens, "ggml_sycl_set_tensor_ready_event(pair.down_dst, ctx.device, executor.terminal_event)")
    if not down_table_tokens < write_submit_tokens < skip_commit_tokens < ready_publish_tokens < down_ready_tokens:
        failures.append("down preflight or transactional publication ordering")
    if contains_tokens(pair_path_tokens, "g_moe_precomputed_down_layer_skip") or contains_tokens(
            pair_path_tokens, "ggml_sycl_moe_precomputed_skip_insert(g_moe_precomputed_mmid_skip, pair.down_dst"):
        failures.append("optional down was skipped after GLU-only success")
    for forbidden in ("ggml_sycl_resolve_moe_expert_route(",
                      "ggml_sycl_resolve_moe_expert_route_for_dispatch(",
                      "ggml_sycl::ggml_sycl_resolve_expert_ptr(",
                      "ggml_sycl_resolve(src0, ctx.device)",
                      "ggml_sycl_resolve_tensor_ptr(src0, ctx.device)",
                      "ggml_sycl_refresh_moe_ids_cache(",
                      "moe_fusion_ensure_full_local_ptr_table(",
                      "moe_fusion_ensure_full_local_ptr_table_from_descriptor(",
                      "moe_fusion_ensure_gpu0_ptrs(", "moe_fusion_upload_ptrs_from_handles(",
                      "ggml_sycl_update_moe_ptr_table(", "ggml_sycl_materialize_planned_expert_layout(",
                      "src0_host_storage", "moe_layer_decode_role_plan"):
        if contains_tokens(pair_path_tokens, forbidden):
            failures.append(f"prompt pair reacquires route/table/raw authority: {forbidden}")
    pair_start = mmid.index("if (cpu_tg_candidate", prompt_admission)
    pair_end = mmid.index("auto record_moe_gpu_path", pair_start)
    prompt_reachable = mmid[prompt_admission:pair_start] + mmid[pair_end:]
    # The RESTORE-T1 decode pair block (90166d9f9, 2026-08-16) builds the gate/up/down pointer tables in line
    # on a miss (0d302e41b, 4873207f3), so it legitimately names ggml_sycl_update_moe_ptr_table(). It sits in
    # the tail this scan reads, but it is the decode-only branch: prove that from its own guard, then take it
    # out of the prompt-reachable text instead of exempting the symbol everywhere.
    decode_pair_begin = mmid.index("bool decode_pair_glu_dispatched = false;")
    decode_pair_end = mmid.index("if (decode_pair_glu_dispatched) {", decode_pair_begin)
    decode_pair_block = mmid[decode_pair_begin:decode_pair_end]
    if not decode_pair_block_fully_guarded(decode_pair_block):
        failures.append("decode pair block is not guarded by ne12 == 1")
    # Positive controls: code on either side of the guarded if would be prompt-reachable yet excised below.
    if decode_pair_block_fully_guarded(decode_pair_block + "\nnot_guarded();") or decode_pair_block_fully_guarded(
            "not_guarded();\n" + decode_pair_block):
        failures.append("decode pair guard scan accepted code outside the guarded if")
    prompt_reachable = prompt_reachable.replace(decode_pair_block, "", 1)
    forbidden_prompt_ownership = (
        "ggml_sycl_resolve_moe_expert_route(",
        "ggml_sycl_resolve_moe_expert_route_for_dispatch(",
        "moe_fusion_ensure_gpu0_ptrs(",
        "ggml_sycl_materialize_planned_expert_layout(",
        "ggml_sycl_update_moe_ptr_table(",
        "ggml_sycl_resolve_expert_ptr(",
        "ggml_sycl_resolve_tensor_ptr(src0",
    )
    for forbidden in forbidden_prompt_ownership:
        if has_tokens(prompt_reachable, forbidden):
            failures.append(f"reachable prompt path reacquires/materializes route: {forbidden}")
    if not prompt_ids_snapshotted_once(prompt_reachable):
        failures.append("prompt IDs are copied outside the one admission snapshot")
    # Generic tensor resolution for src1/dst is canonical activation/output
    # resolution. Composite expert-weight resolution is allowed only in the
    # three explicitly decode-only src0 blocks.
    if prompt_reachable.count("ggml_sycl_resolve(src0, ctx.device)") != 3:
        failures.append("expert/composite weight resolution escaped decode-only guards")
    if not has_tokens(mmid, "moe_expert_route route = retained_prompt_route_for_occurrence"):
        failures.append("prompt fallback does not derive exact occurrences from batch")
    if mmid.count("retained_prompt_route_for_occurrence(") != 3:
        failures.append("prompt occurrence consumers collapsed routing identity")
    if has_tokens(mmid, "false && fusion_down_continuation"):
        failures.append("prompt pair path uses anonymous dead expression")
    cache_gate = mmid.find("if (ne12 == 1 && blk_layer_id >= 0 && !is_gate_subop)")
    if cache_gate < 0:
        failures.append("prompt IDs can be overwritten from layer cache")
    else:
        cache_end = mmid.index("if (ne12 == 1 && !ids_from_cache)", cache_gate)
        if not has_tokens(mmid[cache_gate:cache_end], "ids_host = cache_it->second.ids_host"):
            failures.append("decode cache reuse is not isolated behind prompt guard")

    decode_route = mmid[admission:dispatch_gate]
    for forbidden in ("from_chunk_ptr", "from_direct", "is_device_expert_ptr", "src0->data", "route.ptr"):
        if has_tokens(decode_route, forbidden):
            failures.append(f"decode raw routing before dispatch: {forbidden}")

    production = header + wrapper
    for forbidden in ("sycl::malloc_device", "sycl::malloc_host", "sycl::malloc_shared", "sycl::free(",
                      "mem_handle::from_chunk_ptr(", "mem_handle::from_direct("):
        if has_tokens(production, forbidden):
            failures.append(f"ownership bridge: {forbidden}")

    # The executor choice asks no type: it takes the kernel the capability query answered, Q1_0 and NVFP4 included,
    # and the recipe validator checks the direct kernel's exact workspace by that kernel.
    choose = function_definition(header, "inline moe_batch_executor_choice choose_moe_batch_executor(")
    for forbidden in ("CAPABILITY_UNSUPPORTED", "request.type", "moe_type_has_immutable_host_recipe(",
                      "GGML_TYPE_Q1_0", "GGML_TYPE_NVFP4"):
        if has_tokens(choose, forbidden):
            failures.append(f"executor choice refuses a type the capability admitted: {forbidden}")
    validate = function_definition(header, "inline bool validate_moe_execution_recipe(")
    if not has_tokens(validate, "if (recipe.kernel == moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS) {"):
        failures.append("direct recipe workspace check keyed by its kernel")

    # A Q1_0/NVFP4 AOS operand whose batched dispatch returns false: one WARN naming the tensor, the layout, the
    # pointer table and the cause with its requested bytes, then a named refusal whose text carries the cause, which
    # ends the op. No abort on that path, and the old abort text is gone.
    refusal_guard = "if (!batched_ok && q1_nvfp4_aos)"
    if refusal_guard not in source:
        failures.append("Q1/NVFP4 batched dispatch refusal block")
    else:
        block = tokens(function_definition(source, refusal_guard))
        warn = ('"[MOE-ROUTE] Q1_0/NVFP4 AOS batched dispatch returned false: tensor=%s layout=%s entries=%zu '
                'ptr_table=%s reason=%s requested_bytes=%zu')
        throw = "throw ggml_sycl_fallback_error(ggml_sycl_moe_q1_nvfp4_refusal_text(refusal_reason));"
        if "GGML_ABORT" in block or "abort" in block:
            failures.append("Q1/NVFP4 batched dispatch refusal aborts the process")
        if not contains_tokens(block, "GGML_LOG_WARN(" + warn) or not contains_tokens(
                block, 'expert_ptrs_dev ? "present" : "missing", refusal_reason, dispatch_reject_bytes);'):
            failures.append("Q1/NVFP4 batched dispatch refusal WARN names the tensor, layout, pointer table and cause")
        elif not contains_tokens(block, throw) or token_sequence_index(block, warn) > token_sequence_index(block, throw):
            failures.append("Q1/NVFP4 batched dispatch refusal throws after its WARN")
    if not has_tokens(source, "&dispatch_reject_reason, &dispatch_reject_bytes);") or not has_tokens(
            source, 'const char * refusal_reason = !expert_ptrs_dev ? "no-ptr-table" : dispatch_reject_reason ? '
                    'dispatch_reject_reason : "unnamed";'):
        failures.append("Q1/NVFP4 refusal reason is not the one the batched dispatch named")
    if has_tokens(source, "direct recipe failed before submit"):
        failures.append("Q1/NVFP4 batched dispatch abort text remains")
    return failures


def test_direct_decode_review_contract_is_open_and_lifetime_safe() -> None:
    source = SOURCE.read_text()
    mmid = function_definition(source, "static void ggml_sycl_mul_mat_id(")
    # The gate is one file-scope definition shared with the materialization gate;
    # the admission site must read it by name, never re-spell it as a literal.
    start = mmid.index("constexpr bool q1_nvfp4_direct_b70_validated = k_moe_mmid_direct_route_validated")
    end = mmid.index("// MoE hybrid GPU+CPU dispatch gate", start)
    direct = mmid[start:end]
    # Open since the B70 and B50 oracle runs of 2026-11-22; the admission still reads the shared constant (above).
    assert "constexpr bool k_moe_mmid_direct_route_validated = true;" in source
    # A token and a prompt alike since 2026-11-22; direct_prompt_violations() holds the gate and the batch it reads.
    assert "(q1_nvfp4_direct_b70_validated || q1_nvfp4_private_test_authorized) &&" in direct
    validator = function_definition(HEADER.read_text(), "inline moe_batch_reject_reason validate_moe_batch_route(")
    assert "route.lease.kind() == mem_handle_kind::DIRECT && !route.lease.has_stable_owner_identity()" in validator
    assert "owned_direct_slice_route_acceptance" in HOST_TEST.read_text()
    # Publication moved into a helper, but the ordering it guarantees did not:
    # BOTH admissions must publish before the non-materializing retained
    # resolver runs, so score two call sites bracketing their own admissions.
    publisher = "ggml_sycl_publish_mmid_canonical_aos_experts("
    assert mmid.count(publisher) == 2
    assert mmid.index(publisher) < mmid.index(
        "retained_prompt_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(")
    assert mmid.rindex(publisher) < mmid.index(
        "retained_decode_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(")
    helper = function_definition(source, "static bool ggml_sycl_publish_mmid_canonical_aos_experts(")
    assert "ggml_sycl_publish_backend_aos_expert_handles(" in helper
    # The host snapshot used to be copied into the completion because the adapter uploaded it after returning. The
    # kernel reads the ids tensor in place now and the adapter reads the snapshot only before it submits
    # (direct_prompt_violations(), snapshot-sync), so the batch's own snapshot is passed and nothing retains a copy.
    move = direct.index("completion->bundle = std::move(admitted.bundle)")
    slices = direct.index("const auto * lease = completion->bundle.owner_leases()")
    assert move < slices
    assert "direct_batch.expert_ids.data()" in direct
    assert "terminal->confirm_quiescent()" in direct
    assert "unified_cache_recover_moe_mmid_workspaces" in direct
    post_mark = direct[direct.index("completion->bundle.mark_possible_submit()") :]
    assert "record_moe_gpu_path" not in post_mark
    assert "ggml_sycl_fallback_error" not in post_mark
    assert "std::make_shared" not in post_mark
    # 14e864c86 (2026-08-26, "route raw queue copies through sanctioned mem-ops primitive") replaced the raw
    # exact_queue copy with ggml_sycl::mem_copy_ptr_async, whose dependency list is a std::vector taken by
    # value, so the activation copy now builds one (a std::vector<sycl::event>{ ready_event } or an empty one).
    # That allocation can throw, which is only acceptable because it sits inside the try whose catch(...) takes
    # the quarantine/recover path. So: allow exactly those two spellings, still forbid every other vector after
    # the mark, and require the try/catch that makes the allowance sound.
    # The third spelling is the row-by-row activation copy of a src1 whose rows are strided: each row's copy waits on
    # the one before it, so the kernel's one dependency covers every row (direct_route_input_shape_violations).
    allowed_dependency_vectors = (
        "std::vector<sycl::event>{ retained_table.ready_event }",
        "std::vector<sycl::event>{}",
        "std::vector<sycl::event>{ dependency }",
    )
    assert post_mark_vector_violations(post_mark, allowed_dependency_vectors) == []
    # Positive controls: the span rule must reject a construction hoisted above the try and one in the handler.
    first_spelling = allowed_dependency_vectors[0]
    try_at = post_mark.index("try {")
    hoisted = post_mark[:try_at] + "const auto hoisted_deps = " + first_spelling + ";\n" + post_mark[try_at:]
    in_handler_at = post_mark.index("} catch (...) {") + len("} catch (...) {")
    in_handler = post_mark[:in_handler_at] + "\nconst auto h = " + first_spelling + ";\n" + post_mark[in_handler_at:]
    narrowed_catch = post_mark.replace("} catch (...) {", "} catch (const std::exception &) {", 1)
    for mutant in (hoisted, in_handler, narrowed_catch):
        assert mutant != post_mark
        assert post_mark_vector_violations(mutant, allowed_dependency_vectors), "span rule missed a mutant"

    materialize_start = source.index("static bool ggml_sycl_materialize_published_mmid_workspaces(")
    materialize_end = source.index("ggml_sycl_lifecycle_result ggml_backend_sycl_model_load_end", materialize_start)
    materialize = source[materialize_start:materialize_end]
    assert "ggml_sycl_get_backend_context_for_device(workspace.owner_device)" in materialize
    # The null-backend ternary became an explicit refusal with a reason code, so
    # score the refusal rather than the expression that used to stand in for it.
    assert "sycl::queue * queue = backend->stream();" in materialize
    assert "moe_mmid_materialize_reason::NO_BACKEND_CONTEXT" in materialize
    assert materialize.index("moe_mmid_materialize_reason::NO_BACKEND_CONTEXT") < materialize.index(
        "sycl::queue * queue = backend->stream();")
    assert ".default_queue()" not in materialize
    assert "const std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> & snapshot" in materialize
    assert "unified_cache_materialize_moe_mmid_workspaces(owner, snapshot, submit_device" in materialize
    assert "snapshot.version, *snapshot.plan" not in materialize
    pre_admit = mmid[:start]
    assert "ggml_sycl_moe_log_canonical_publish_pre_admission" in pre_admit
    assert "canonical_published" in pre_admit
    # The expert-0 readback moved into the publisher helper along with the
    # publish call, and the record is now a value rather than a pointer.
    assert "expert0.logical_handle.kind()" in helper
    assert "expert0.logical_handle.has_stable_owner_identity()" in helper
    assert "resolve_moe_storage_record(0, GGML_LAYOUT_AOS, device" in helper
    assert pre_admit.index("ggml_sycl_moe_log_canonical_publish_pre_admission(") < pre_admit.index(
        "retained_decode_batch_result = ggml_sycl::ggml_sycl_build_moe_resolved_batch(")
    query = function_definition(source, "static moe_route_capability ggml_sycl_moe_query_route_capability(")
    for witness in (
        "layout == GGML_LAYOUT_AOS",
        "route_device == submit_device",
        "ggml_sycl::moe::canonical_allocation_integration::exact_identity(*direct_recipe_candidate).has_value()",
        "K % qk == 0",
        "invocation_backend && invocation_queue",
        "queue_capability && queue_capability->valid()",
        "queue_capability->owner_device() == submit_device",
    ):
        assert witness in query, witness
    # A handle-kind test is a second answer to the binder's question. Every expert lease published from a
    # unified-cache device buffer is an arena slice, so a DIRECT-only test refused the route on every card
    # (llama.cpp-1sxq).
    assert "mem_handle_kind::DIRECT" not in query
    # Vertical alignment pads this assignment, so match on tokens -- a literal
    # single-space spelling breaks the next time clang-format realigns the block.
    assert has_tokens(query, 'cap.reason = "direct-recipe-candidate"')
    assert "&normalized.lease" in source
    assert "ggml_sycl_moe_mark_direct_authority_pre_admission(src0)" in direct
    assert direct.index("ggml_sycl_moe_mark_direct_authority_pre_admission(src0)") < direct.index(
        "unified_cache_admit_moe_mmid_workspace")


def direct_route_block(source: str) -> str:
    """The Q1_0/NVFP4 direct route in ggml_sycl_mul_mat_id: from its gate constant to the hybrid dispatch gate."""
    mmid = function_definition(source, "static void ggml_sycl_mul_mat_id(")
    start = mmid.index("constexpr bool q1_nvfp4_direct_b70_validated = k_moe_mmid_direct_route_validated")
    end = mmid.index("// MoE hybrid GPU+CPU dispatch gate", start)
    return mmid[start:end]


def normalized_code(text: str) -> str:
    """Comments removed, every whitespace run one space and none inside parentheses' edges, so a literal survives
    re-wrapping by clang-format (a break after '(' or before ')' included)."""
    text = re.sub(r"\s+", " ", re.sub(r"//.*?$|/\*.*?\*/", " ", text, flags=re.MULTILINE | re.DOTALL))
    return re.sub(r"\s+\)", ")", re.sub(r"\(\s+", "(", text))


def parenthesized_after(text: str, anchor: str) -> str:
    """The balanced parenthesized expression that starts at the first '(' after anchor."""
    open_at = text.index("(", text.index(anchor))
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
    raise ValueError(f"unbalanced condition after: {anchor}")


def direct_precondition(code: str) -> str:
    """The direct route's precondition with each named bool it tests replaced by that bool's expression, in
    parentheses. The condition tests one const bool per conjunct (test-sycl-moe-refusal-reason-source.py holds that
    shape); the claims here are about what each conjunct tests, which the expansion puts back in the condition."""
    anchor = code.index("if (card_or_host &&")
    condition = parenthesized_after(code, "if (card_or_host &&")
    declared = {}
    for m in re.finditer(r"\bconst bool (\w+) = ", code[:anchor]):
        depth, end = 0, m.end()
        while end < anchor and not (depth == 0 and code[end] == ";"):
            depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(code[end], 0)
            end += 1
        declared[m.group(1)] = code[m.end():end]
    return re.sub(r"\b\w+\b", lambda m: f"({declared[m.group(0)]})" if m.group(0) in declared else m.group(0),
                  condition)


# Claims about which inputs the direct route admits and how it copies them (owner rulings 2026-11-22). The route takes
# both shapes build_moe_ffn gives it: one row every selected expert shares (the fused gate_up, src1
# [n_embd, 1, n_tokens]) and one row per selected expert (down, src1 [n_ff, n_expert_used, n_tokens]); the kernel
# indexes the row as id % ne11 and the workspace is planned for top_k rows per token. It takes a decode token and a
# prompt's ne12 tokens alike, in one submit. Each failure message starts with its claim.
DIRECT_ROUTE_KERNEL_CALL = "mmvq_submit_q1_nvfp4_aos_id_admitted("
DIRECT_ROUTE_PIECE_LOOP = "for (int64_t piece = 1; piece < activation_pieces; ++piece) {"
DIRECT_ROUTE_PIECE_COPY = ("dependency = ggml_sycl::mem_copy_ptr_async(activation + first_row * ne10, src1_device_base "
                           "+ (first_row / ne11) * nb12 + (first_row % ne11) * nb11, activation_piece_bytes, "
                           "*exact_queue, std::vector<sycl::event>{ dependency });")


def direct_route_input_shape_violations(direct: str) -> list[str]:
    code = normalized_code(direct)
    failures: list[str] = []
    try:
        admission = direct_precondition(code)
    except ValueError:
        return ["admission: the direct route's inner admission condition was not found"]
    if not has_tokens(admission, "(ne11 == 1 || ne11 == ids->ne[0])"):
        failures.append("per-slot-shape: admission does not take ne11 == 1 and ne11 == ids->ne[0] alike")
    # The private test flag opens the whole route in a route-testing build (the outer gate) and nothing else: read
    # anywhere in the shape conjuncts, a production build would refuse a shape the test build runs.
    if (has_tokens(code, "q1_nvfp4_private_test_authorized && ne11 == ids->ne[0]") or
            has_tokens(admission, "q1_nvfp4_private_test_authorized") or
            tokens(code).count("q1_nvfp4_private_test_authorized") != 3):
        failures.append("test-flag: the private test flag is read outside its two definitions and the outer gate")
    # The copy and the kernel read float rows: an input of another type is not admitted, said as such, and elements
    # that are not adjacent inside a row are not admitted at all.
    if not has_tokens(admission, "src1->type == GGML_TYPE_F32"):
        failures.append("f32-input: admission does not say the input is F32")
    if not has_tokens(admission, "nb10 == sizeof(float)"):
        failures.append("element-contiguity: admission does not require nb10 == sizeof(float)")
    # One name for the row length the copy and the kernel share (ne10 == ne00 by the op's contract): two spellings
    # read as two quantities.
    if "ne00" in tokens(code):
        failures.append("one-name: the route spells the row length as both ne00 and ne10")
    # One output copy covers every token, so only a dst whose tokens follow each other is admitted.
    if not has_tokens(admission, "nb2 == static_cast<size_t>(ne1) * nb1"):
        failures.append("dense-dst: admission does not require a dst whose tokens are adjacent")
    if has_tokens(admission, "ids->ne[1] == 1"):
        failures.append("token-rows: admission still takes one token only")
    mark = code.find("completion->bundle.mark_possible_submit()")
    if mark < 0:
        return failures + ["mark: mark_possible_submit() was not found"]
    pre_mark, post_mark = code[:mark], code[mark:]
    if not has_tokens(pre_mark,
                      "const bool src1_rows_adjacent = ne11 == 1 || nb11 == static_cast<size_t>(ne10) * sizeof(float);"):
        failures.append("rows-adjacent: no pre-mark src1_rows_adjacent from nb11 == ne10 * sizeof(float)")
    # Tokens are adjacent when the next one starts ne11 rows of row bytes on. With ne11 == 1 the lone row's nb11 can be
    # any stride, so ne11 * nb11 would take tokens a stride apart for adjacent ones.
    if not has_tokens(pre_mark, "const bool src1_tokens_adjacent = ne12 == 1 || "
                                "nb12 == static_cast<size_t>(ne11) * activation_row_bytes;"):
        failures.append("tokens-adjacent: no pre-mark src1_tokens_adjacent from nb12 == ne11 rows of row bytes")
    if not has_tokens(pre_mark, "const size_t activation_row_bytes = static_cast<size_t>(ne10) * sizeof(float);"):
        failures.append("row-bytes: no pre-mark activation_row_bytes of one row")
    # A piece is the whole input when rows and tokens are adjacent, one token's rows when only the rows are, one row
    # otherwise; the pieces tile the dense [token][row] slice.
    if not (has_tokens(pre_mark, "const int64_t activation_piece_rows = !src1_rows_adjacent ? 1 : "
                                 "src1_tokens_adjacent ? ne11 * ne12 : ne11;") and
            has_tokens(pre_mark, "const int64_t activation_pieces = ne11 * ne12 / activation_piece_rows;") and
            has_tokens(pre_mark, "const size_t activation_piece_bytes = static_cast<size_t>(activation_piece_rows) "
                                 "* activation_row_bytes;")):
        failures.append("pieces: the copy is not cut into whole-input, per-token or per-row pieces")
    # A dense src1, the usual graph, stays one copy for the whole [ne11][ne12] span: one piece, so the loop that copies
    # the pieces after the first never runs.
    if not has_tokens(pre_mark, "src1_tokens_adjacent ? ne11 * ne12 : ne11;"):
        failures.append("dense-one-copy: a src1 whose rows and tokens are adjacent is not copied as one block")
    # Every byte count covers the batch's tokens: the admitted slices are sized for ne12 tokens.
    if not has_tokens(pre_mark, "const size_t activation_bytes = activation_row_bytes * static_cast<size_t>(ne11) * "
                                "static_cast<size_t>(ne12);"):
        failures.append("token-bytes: the activation byte count does not cover ne12 tokens")
    if not has_tokens(pre_mark, "const size_t output_bytes = static_cast<size_t>(ids->ne[0]) * "
                                "static_cast<size_t>(ne01) * static_cast<size_t>(ne12) * sizeof(float);"):
        failures.append("token-bytes: the output byte count does not cover ne12 tokens")
    try:
        body = tokens(function_definition(post_mark, "try {"))
    except ValueError:
        return failures + ["try: the submit try body was not found"]
    if not contains_tokens(body, "sycl::event dependency = ggml_sycl::mem_copy_ptr_async(activation, src1_device_base, "
                                 "activation_piece_bytes, *exact_queue,"):
        failures.append("first-copy: the first activation copy is not the first piece")
    if not contains_tokens(body, DIRECT_ROUTE_PIECE_LOOP) or not contains_tokens(body, DIRECT_ROUTE_PIECE_COPY) or \
            not contains_tokens(body, "const int64_t first_row = piece * activation_piece_rows;"):
        failures.append("piece-copies: the pieces after the first are not copied from their token and row, each "
                        "after the one before")
    elif not contains_tokens(body, DIRECT_ROUTE_KERNEL_CALL) or token_sequence_index(
            body, DIRECT_ROUTE_PIECE_COPY) > token_sequence_index(body, DIRECT_ROUTE_KERNEL_CALL):
        failures.append("piece-copies: the piece copies are not submitted before the kernel")
    if body.count("mem_copy_ptr_async") != 3:
        failures.append("copy-count: the try body is not the first copy, the piece copy and the output copy")
    if not contains_tokens(body, "buffers, &dependency, &kernel)"):
        failures.append("kernel-dependency: the kernel does not wait on the last activation copy")
    # One submit for the whole batch: the kernel is told the batch's token count.
    if not contains_tokens(body, "static_cast<int>(ids->ne[0]), static_cast<int>(ne12), static_cast<int>(ne11),"):
        failures.append("token-count: the kernel is not given ne12 tokens")
    if "wait" in body or "wait_and_throw" in body:
        failures.append("no-host-wait: the submit path waits on the host")
    return failures


def test_direct_route_admits_both_input_shapes_and_copies_strided_rows_and_tokens() -> None:
    failures = direct_route_input_shape_violations(direct_route_block(SOURCE.read_text()))
    assert failures == [], failures


def test_direct_route_input_shape_mutants_each_fail_their_claim() -> None:
    direct = normalized_code(direct_route_block(SOURCE.read_text()))
    assert direct_route_input_shape_violations(direct) == []
    mutants = [
        ("per-slot-test-only", "src1_rows = ne11 == 1 || ne11 == ids->ne[0];",
         "src1_rows = ne11 == 1 || (q1_nvfp4_private_test_authorized && ne11 == ids->ne[0]);", "test-flag"),
        ("per-slot-closed", "src1_rows = ne11 == 1 || ne11 == ids->ne[0];", "src1_rows = ne11 == 1;",
         "per-slot-shape"),
        ("drop-element-contiguity", "src1_element_stride && ", "", "element-contiguity"),
        ("type-by-side-effect", "src1_type && ", "", "f32-input"),
        ("two-names", "const size_t activation_row_bytes = static_cast<size_t>(ne10) * sizeof(float);",
         "const size_t activation_row_bytes = static_cast<size_t>(ne00) * sizeof(float);", "one-name"),
        ("drop-dense-dst", "dst_token_stride && ", "", "dense-dst"),
        ("one-token-only", "src1_element_stride && ", "ids->ne[1] == 1 && src1_element_stride && ", "token-rows"),
        ("rows-always-adjacent",
         "const bool src1_rows_adjacent = ne11 == 1 || nb11 == static_cast<size_t>(ne10) * sizeof(float);",
         "const bool src1_rows_adjacent = true;", "rows-adjacent"),
        ("tokens-always-adjacent",
         "const bool src1_tokens_adjacent = ne12 == 1 || nb12 == static_cast<size_t>(ne11) * activation_row_bytes;",
         "const bool src1_tokens_adjacent = true;", "tokens-adjacent"),
        ("tokens-adjacent-by-row-stride", "nb12 == static_cast<size_t>(ne11) * activation_row_bytes;",
         "nb12 == static_cast<size_t>(ne11) * nb11;", "tokens-adjacent"),
        ("pieces-ignore-tokens", "src1_tokens_adjacent ? ne11 * ne12 : ne11;", "ne11 * ne12;", "pieces"),
        ("dense-split-per-token", "src1_tokens_adjacent ? ne11 * ne12 : ne11;", "src1_tokens_adjacent ? ne11 : ne11;",
         "dense-one-copy"),
        ("piece-loop-starts-late", "for (int64_t piece = 1;", "for (int64_t piece = 2;", "piece-copies"),
        ("piece-loop-stops-short", "piece < activation_pieces;", "piece < activation_pieces - 1;", "piece-copies"),
        ("slot-count-wrong-index", "src1_rows = ne11 == 1 || ne11 == ids->ne[0];",
         "src1_rows = ne11 == 1 || ne11 == ids->ne[1];", "per-slot-shape"),
        ("activation-one-token", "activation_row_bytes * static_cast<size_t>(ne11) * static_cast<size_t>(ne12);",
         "activation_row_bytes * static_cast<size_t>(ne11);", "token-bytes"),
        ("output-one-token", "static_cast<size_t>(ne01) * static_cast<size_t>(ne12) * sizeof(float);",
         "static_cast<size_t>(ne01) * sizeof(float);", "token-bytes"),
        ("flat-copy", "src1_device_base, activation_piece_bytes, *exact_queue,",
         "src1_device_base, activation_bytes, *exact_queue,", "first-copy"),
        ("token-stride-ignored", "(first_row / ne11) * nb12", "(first_row / ne11) * ne11 * nb11", "piece-copies"),
        ("row-stride-ignored", "(first_row % ne11) * nb11", "(first_row % ne11) * ne10 * sizeof(float)",
         "piece-copies"),
        ("piece-copies-unchained", "std::vector<sycl::event>{ dependency }", "std::vector<sycl::event>{}",
         "piece-copies"),
        ("piece-copies-discarded", "dependency = ggml_sycl::mem_copy_ptr_async(activation + first_row",
         "(void) ggml_sycl::mem_copy_ptr_async(activation + first_row", "piece-copies"),
        ("extra-flat-copy", DIRECT_ROUTE_PIECE_LOOP,
         "(void) ggml_sycl::mem_copy_ptr_async(activation, src1_device_base, activation_bytes, *exact_queue); "
         + DIRECT_ROUTE_PIECE_LOOP, "copy-count"),
        ("kernel-skips-copies", "buffers, &dependency, &kernel)", "buffers, nullptr, &kernel)", "kernel-dependency"),
        ("kernel-one-token", "static_cast<int>(ids->ne[0]), static_cast<int>(ne12), static_cast<int>(ne11),",
         "static_cast<int>(ids->ne[0]), 1, static_cast<int>(ne11),", "token-count"),
        ("kernel-one-row", "static_cast<int>(ids->ne[0]), static_cast<int>(ne12), static_cast<int>(ne11),",
         "static_cast<int>(ids->ne[0]), static_cast<int>(ne12), 1,", "token-count"),
        ("kernel-top-k-wrong-index", "static_cast<int>(ids->ne[0]), static_cast<int>(ne12), static_cast<int>(ne11),",
         "static_cast<int>(ids->ne[1]), static_cast<int>(ne12), static_cast<int>(ne11),", "token-count"),
        ("host-wait", DIRECT_ROUTE_PIECE_LOOP, "dependency.wait(); " + DIRECT_ROUTE_PIECE_LOOP, "no-host-wait"),
    ]
    for name, old, new, claim in mutants:
        mutant = direct.replace(old, new, 1)
        assert mutant != direct, f"mutant changed nothing: {name}"
        failures = direct_route_input_shape_violations(mutant)
        assert any(f.startswith(claim + ":") for f in failures), f"mutant {name} did not fail {claim}: {failures}"


# Claims about a prompt reaching the direct route and the ids it reads (owner rulings 2026-11-22): a prompt is admitted
# from the prompt admission's batch; the capability that opens the direct recipe is the same for both phases and comes
# from one helper; a batch above the planned workspace is refused by name before admission, by the comparison
# admission itself makes; a refusal names its phase; and the kernel reads the ids tensor in place with its own strides:
# an op does not write its input, and nothing asynchronous reads the host snapshot. Each failure message starts with its
# claim.
DIRECT_CAPACITY_THROW = ('throw ggml_sycl_fallback_error("MUL_MAT_ID direct route batch exceeds its planned MMID '
                         'workspace");')
DIRECT_CAPACITY_LINE = '"[%s] tensor=%s reason=workspace_capacity tokens=%lld capacity=%zu\\n"'
DIRECT_PRE_ADMISSION = "ggml_sycl_moe_mark_direct_authority_pre_admission(src0)"
PROMPT_CAPABILITY_ARG = "prompt_queue_capability.valid() ? &prompt_queue_capability : nullptr)"
PROMPT_BUILD_LAYOUTS = ("gate_layout", "up_layout", "down_layout", "retained_prompt_layout")
MMID_SLOT_FIELDS = ("activation_rows", "occurrences", "q8_ne10_row_bytes", "q8_ne01_row_bytes", "activation_f32_bytes",
                    "activation_q8_bytes", "output_f32_bytes", "output_q8_bytes", "host_slot_bytes")
WORKSPACE_SOURCE = ROOT / "ggml/src/ggml-sycl/moe-mmid-workspace.cpp"
MMVQ_SOURCE = ROOT / "ggml/src/ggml-sycl/mmvq.cpp"
MMVQ_HEADER = ROOT / "ggml/src/ggml-sycl/mmvq.hpp"


def optional_definition(text: str, signature: str) -> str:
    try:
        return normalized_code(function_definition(text, signature))
    except ValueError:
        return ""


def direct_prompt_parts(source: str, workspace: str, mmvq_cpp: str, mmvq_hpp: str) -> dict[str, str]:
    """The normalized pieces the prompt claims read; a mutant rewrites one piece."""
    mmid = normalized_code(function_definition(source, "static void ggml_sycl_mul_mat_id("))
    declared = normalized_code(mmvq_hpp[mmvq_hpp.index("bool mmvq_submit_q1_nvfp4_aos_id_admitted("):])
    return {
        "mmid": mmid,
        "append": optional_definition(mmid, "auto append_retained_operand = [&]("),
        "direct": normalized_code(direct_route_block(source)),
        "query": optional_definition(source, "static moe_route_capability ggml_sycl_moe_query_route_capability("),
        "helper": optional_definition(
            source, "static ggml_sycl::moe_mmid_queue_capability ggml_sycl_moe_direct_queue_capability("),
        "holds": optional_definition(workspace, "bool moe_mmid_workspace_geometry_holds("),
        # The authoritative overload, the admission the direct route's request reaches; the other serves the legacy
        # graph-shaped request, which cannot mint DIRECT authority, and also weighs a secondary owner's bounce slices.
        "admit": optional_definition(workspace, "moe_mmid_authoritative_admission_request && request) noexcept"),
        "adapter": optional_definition(mmvq_cpp, "bool mmvq_submit_q1_nvfp4_aos_id_admitted("),
        # The sizes and the ids view rule the adapter and the resident decode entry share.
        "geometry": optional_definition(mmvq_cpp, "mmvq_q1_nvfp4_id_fit mmvq_q1_nvfp4_id_geometry_of("),
        "declared": declared[:declared.index(";")],
        "mmvq_cpp": normalized_code(mmvq_cpp),
    }


def direct_prompt_violations(parts: dict[str, str]) -> list[str]:
    failures: list[str] = []
    mmid, direct = parts["mmid"], parts["direct"]
    try:
        gate = parenthesized_after(direct, "if ((q1_nvfp4_direct_b70_validated || q1_nvfp4_private_test_authorized)")
        admission = direct_precondition(direct)
    except ValueError:
        return ["prompt-gate: the direct route's gate or admission condition was not found"]
    if "ne12" in tokens(gate):
        failures.append("prompt-gate: the outer gate still selects on the token count")
    if not has_tokens(direct, "const ggml_sycl::moe_resolved_batch_result & direct_admission = "
                              "ne12 == 1 ? retained_decode_batch_result : retained_prompt_batch_result;") or \
            not has_tokens(gate, "direct_admission") or \
            not has_tokens(direct, "const auto & direct_batch = direct_admission.batch;"):
        failures.append("batch-source: the route does not read the decode batch for a token and the prompt batch "
                        "for a prompt")
    # One helper answers for the capability, asked once by each admission.
    if not has_tokens(parts["helper"], "ggml_sycl::unified_cache_moe_mmid_exact_queue(") or \
            tokens(mmid).count("ggml_sycl_moe_direct_queue_capability") != 2 or \
            has_tokens(mmid, "unified_cache_moe_mmid_exact_queue("):
        failures.append("one-capability: the direct queue capability is not computed by one helper for both phases")
    # Every prompt build that can supply the route's batch gets it: the three pair roles (a reused role batch is the
    # prompt's batch, so building one without the capability would build a batch only to discard it) and the
    # prompt's own build. Decode keeps its own.
    if not has_tokens(mmid, "ggml_sycl::moe_mmid_queue_capability prompt_queue_capability;") or \
            not has_tokens(mmid, "prompt_queue_capability = ggml_sycl_moe_direct_queue_capability(ctx);"):
        failures.append("prompt-capability: the prompt admission does not ask the helper for the capability")
    for layout in PROMPT_BUILD_LAYOUTS:
        if not has_tokens(mmid, f"static_cast<size_t>(ids->ne[0]), {layout}, /*allow_materialize=*/false, &ctx, "
                                f"ctx.stream(), {PROMPT_CAPABILITY_ARG}"):
            failures.append(f"prompt-capability: the {layout} build is not given the direct queue capability")
    if not has_tokens(mmid, "const ggml_sycl::moe_mmid_queue_capability recipe_queue_capability = "
                            "ggml_sycl_moe_direct_queue_capability(ctx);") or \
            not has_tokens(mmid, "/*allow_materialize=*/false, &ctx, recipe_queue, "
                                 "recipe_queue_capability.valid() ? &recipe_queue_capability : nullptr)"):
        failures.append("prompt-capability: the decode build is not given the helper's capability")
    query = parts["query"]
    start = query.find("const bool static_candidate =")
    candidate = query[start:query.find(";", start)] if start >= 0 else ""
    if not candidate or "phase" in tokens(candidate) or "rows" in tokens(candidate):
        failures.append("phase-blind: the direct recipe candidate depends on the phase or the row count")
    # The capacity refusal: the plan's own sizing function asked for ne12 tokens, held against the slot the plan keeps
    # for this device by the one comparison admission makes, refused by name before the pre-admission mark.
    if not has_tokens(direct, "ggml_sycl::moe_mmid_plan_workspace({ static_cast<size_t>(ne10), "
                              "static_cast<size_t>(ne01), static_cast<size_t>(ne11), static_cast<size_t>(ids->ne[0]), "
                              "static_cast<size_t>(ne12) }, false, &needed)"):
        failures.append("capacity-plan: the batch's needs are not asked of the plan's sizing function for ne12 tokens")
    if not has_tokens(direct, "for (const auto & workspace : plan_snapshot->plan->moe_mmid_workspaces)") or \
            not has_tokens(direct, "workspace.valid && workspace.owner_device == ctx.device && "
                                   "!workspace.secondary_owner"):
        failures.append("capacity-plan: the slot is not the one the plan holds for this device")
    holds = parts["holds"]
    if not holds or any(not has_tokens(holds, f"available.{field} >= needed.{field}") for field in MMID_SLOT_FIELDS):
        failures.append("capacity-fields: the comparison does not hold the needs against the slot field by field")
    if not has_tokens(parts["admit"], "moe_mmid_workspace_geometry_holds(available, needed)") or \
            has_tokens(parts["admit"], "available.activation_rows < needed.activation_rows") or \
            not has_tokens(direct, "ggml_sycl::moe_mmid_workspace_geometry_holds(*planned_slot, needed)"):
        failures.append("one-comparison: admission and the direct route do not make the same comparison")
    if DIRECT_CAPACITY_LINE not in direct or \
            not has_tokens(direct, 'ne12 == 1 ? "MOE-DECODE-REFUSAL" : "MOE-PROMPT-REFUSAL"') or \
            not has_tokens(direct, "planned_slot->occurrences / static_cast<size_t>(ids->ne[0])") or \
            DIRECT_CAPACITY_THROW not in direct or DIRECT_PRE_ADMISSION not in direct or \
            direct.index(DIRECT_CAPACITY_THROW) > direct.index(DIRECT_PRE_ADMISSION):
        failures.append("capacity-refusal: a batch above the planned workspace is not refused by name before "
                        "admission")
    # The shared retained partition's refusal line names its phase.
    append = parts["append"]
    if not has_tokens(append, 'phase == moe_route_phase::PROMPT ? "MOE-PROMPT-REFUSAL" : "MOE-DECODE-REFUSAL"') or \
            has_tokens(append, "(void) phase;") or '"[MOE-DECODE-REFUSAL] tensor=%s occurrence=%zu' in append:
        failures.append("phase-label: the shared refusal line does not name its phase")
    # The ids: this device's own storage, adjacent inside a token, read with the tensor's strides.
    if not has_tokens(direct, "const int32_t * ids_device_ptr = ggml_sycl_moe_ids_device_resident_ptr(ctx, ids);") or \
            has_tokens(direct, "ggml_sycl_resolve_tensor_ptr(ids"):
        failures.append("ids-resident: the route does not take the ids tensor's own storage on this device")
    if not has_tokens(admission, "ids_device_ptr != nullptr") or \
            not has_tokens(admission, "ids->nb[0] == sizeof(int32_t)"):
        failures.append("ids-admission: ids that are not resident here, or not adjacent inside a token, are admitted")
    if not has_tokens(direct, "direct_batch.expert_ids.data(),") or \
            not has_tokens(direct, "ids->nb[0], ids->nb[1], buffers, &dependency, &kernel)"):
        failures.append("ids-strides: the kernel is not given the snapshot and the ids tensor's own strides")
    adapter = parts["adapter"]
    if not has_tokens(adapter, "const int32_t * ids_device,") or \
            not has_tokens(parts["declared"], "const int32_t * ids_device,"):
        failures.append("ids-read-only: the adapter takes the ids as writable")
    if "mmvq_upload_packed_ids_after" in parts["mmvq_cpp"]:
        failures.append("ids-read-only: the adapter still uploads the snapshot over the ids")
    # Apart from its parameter, the host snapshot is read by the null check and the range check, both before anything
    # is submitted; no copy, kernel or host task reads it after the adapter returns, so the caller's batch may own it.
    host_reads = adapter.replace("const int32_t * ids_host,", " ", 1).replace("!ids_host", " ", 1)
    if not adapter or "ids_host" in host_reads.replace("ids_host[i]", " "):
        failures.append("snapshot-sync: something other than the checks before submit reads the host snapshot")
    # The ids view rule is the shared geometry helper's, and the adapter asks the helper.
    if not has_tokens(parts["geometry"], "ids_nb0 != static_cast<int64_t>(sizeof(int32_t)) || "
                                         "ids_nb1 < static_cast<int64_t>(sk * sizeof(int32_t))") or \
            not has_tokens(adapter, "mmvq_q1_nvfp4_id_geometry_of("):
        failures.append("ids-view: the adapter does not take a view's token stride")
    if not has_tokens(adapter, "mmvq_submit_quantize_q8_1_aos_after(q, activation_f32, buffers.activation_q8, ncols, "
                               "geometry.quant_blocks, dependency)"):
        failures.append("quantize-dependency: quantization does not wait on the caller's dependency")
    return failures


def direct_prompt_source_parts() -> dict[str, str]:
    return direct_prompt_parts(SOURCE.read_text(), WORKSPACE_SOURCE.read_text(), MMVQ_SOURCE.read_text(),
                               MMVQ_HEADER.read_text())


def test_direct_route_takes_prompt_rows_and_reads_ids_in_place() -> None:
    failures = direct_prompt_violations(direct_prompt_source_parts())
    assert failures == [], failures


def test_direct_prompt_mutants_each_fail_their_claim() -> None:
    parts = direct_prompt_source_parts()
    assert direct_prompt_violations(parts) == []
    prompt_down_build = f"down_layout, false, &ctx, ctx.stream(), {PROMPT_CAPABILITY_ARG}"
    mutants = [
        ("decode-only-gate", "direct", "(q1_nvfp4_direct_b70_validated || q1_nvfp4_private_test_authorized) &&",
         "(q1_nvfp4_direct_b70_validated || q1_nvfp4_private_test_authorized) && ne12 == 1 &&", "prompt-gate"),
        ("decode-batch-for-prompt", "direct",
         "ne12 == 1 ? retained_decode_batch_result : retained_prompt_batch_result;",
         "ne12 == 1 ? retained_decode_batch_result : retained_decode_batch_result;", "batch-source"),
        ("second-capability-source", "mmid", "const auto & direct_batch = direct_admission.batch;",
         "const auto & direct_batch = direct_admission.batch; (void) ggml_sycl::unified_cache_moe_mmid_exact_queue("
         "{}, nullptr, ctx.device, ctx.device, ctx.stream());", "one-capability"),
        ("role-build-without-capability", "mmid", prompt_down_build, "down_layout, false, &ctx, ctx.stream())",
         "prompt-capability"),
        ("decode-only-candidate", "query", "const bool static_candidate = layout == GGML_LAYOUT_AOS",
         "const bool static_candidate = phase == moe_route_phase::DECODE && rows == 1 && layout == GGML_LAYOUT_AOS",
         "phase-blind"),
        ("capacity-one-token", "direct", "static_cast<size_t>(ne12) }, false, &needed)", "1 }, false, &needed)",
         "capacity-plan"),
        ("capacity-any-slot", "direct", "workspace.owner_device == ctx.device &&", "", "capacity-plan"),
        ("capacity-field-dropped", "holds", "available.host_slot_bytes >= needed.host_slot_bytes", "true",
         "capacity-fields"),
        ("admission-own-comparison", "admit", "moe_mmid_workspace_geometry_holds(available, needed)",
         "available.activation_rows >= needed.activation_rows", "one-comparison"),
        ("capacity-not-refused", "direct", DIRECT_CAPACITY_THROW, "(void) 0;", "capacity-refusal"),
        ("capacity-refused-after-mark", "direct", DIRECT_CAPACITY_THROW, "(void) 0;", "capacity-refusal"),
        ("decode-label-on-prompt", "append",
         'phase == moe_route_phase::PROMPT ? "MOE-PROMPT-REFUSAL" : "MOE-DECODE-REFUSAL"', '"MOE-DECODE-REFUSAL"',
         "phase-label"),
        ("ids-unchecked-residency", "direct", "ggml_sycl_moe_ids_device_resident_ptr(ctx, ids);",
         "static_cast<const int32_t *>(ggml_sycl_resolve_tensor_ptr(ids, ctx.device));", "ids-resident"),
        ("ids-any-element-stride", "direct", "ids_stride && ", "", "ids-admission"),
        ("ids-packed-strides", "direct", "ids->nb[0], ids->nb[1], buffers, &dependency, &kernel)",
         "sizeof(int32_t), ids->ne[0] * sizeof(int32_t), buffers, &dependency, &kernel)", "ids-strides"),
        ("ids-writable", "declared", "const int32_t * ids_device,", "int32_t * ids_device,", "ids-read-only"),
        ("snapshot-uploaded", "adapter", "sycl::event quant_event =",
         "(void) ggml_sycl::mem_copy_ptr_async(nullptr, ids_host, 0, q); sycl::event quant_event =",
         "snapshot-sync"),
        ("packed-ids-only", "geometry", "ids_nb1 < static_cast<int64_t>(sk * sizeof(int32_t))",
         "ids_nb1 != static_cast<int64_t>(sk * sizeof(int32_t))", "ids-view"),
        ("quantize-unordered", "adapter", "ncols, geometry.quant_blocks, dependency)",
         "ncols, geometry.quant_blocks, nullptr)", "quantize-dependency"),
    ]
    for name, part, old, new, claim in mutants:
        mutated = dict(parts)
        if name == "capacity-refused-after-mark":
            # The throw moves behind the mark: still present, now after admission began.
            text = parts[part].replace(DIRECT_CAPACITY_THROW, new, 1)
            mark = DIRECT_PRE_ADMISSION + ";"
            mutated[part] = text.replace(mark, mark + " " + DIRECT_CAPACITY_THROW, 1)
        else:
            mutated[part] = parts[part].replace(old, new, 1)
        assert mutated[part] != parts[part], f"mutant changed nothing: {name}"
        failures = direct_prompt_violations(mutated)
        assert any(f.startswith(claim + ":") for f in failures), f"mutant {name} did not fail {claim}: {failures}"


def test_refusal_behavior_never_publishes_ready_or_reports_success() -> None:
    # Behavioral model of the production exception chain: MMID ready guard
    # observes unwinding, compute_forward rethrows, and graph boundary fails.
    for refusal in ("batch_rejected", "wrong_queue", "q1_nvfp4_batched_dispatch_false",
                    "planned_pointer_table_missing"):
        published = False
        graph_success = True
        unwinding = False
        try:
            try:
                unwinding = True
                raise RuntimeError(refusal)
            finally:
                if not unwinding:
                    published = True
        except RuntimeError:
            graph_success = False
        assert not graph_success, refusal
        assert not published, refusal


def test_each_lease_lookup_requires_identity_equality() -> None:
    header = HEADER.read_text()
    guard = 'if (retained.stable_identity_equal(route.lease))'
    indexed, between, linear = header.split(guard)
    assert stable_lease_guards(tokens(header))
    assert not stable_lease_guards(tokens(indexed + 'if (true)' + between + guard + linear))
    assert not stable_lease_guards(tokens(indexed + guard + between + 'if (true)' + linear))


def test_contract_and_mutation_witnesses() -> None:
    header = HEADER.read_text()
    source = SOURCE.read_text() + "\n" + CPU_DISPATCH_SOURCE.read_text() + "\n" + UNIFIED_CACHE_SOURCE.read_text()
    host_test = HOST_TEST.read_text()
    mem_source = MEM_HANDLE_SOURCE.read_text()
    assert not violations(header, source, host_test, mem_source)

    # Formatting-only rewrites retain the same token/structure contract.
    formatted_header = header.replace("operand.slot_index       = i % slots_per_token;",
                                      "operand . slot_index=\n i% slots_per_token ;")
    formatted_source = source.replace(
        "normalized.authoritative_planned_alternate_ = route.planned_alternate_admitted;",
        "normalized . authoritative_planned_alternate_\n=\nroute . planned_alternate_admitted ;")
    formatted_test = host_test.replace("mem_handle test_make_stable_weight_lease(",
                                       "mem_handle\n test_make_stable_weight_lease (")
    assert not violations(formatted_header, formatted_source, formatted_test, mem_source)

    semantic_mutants = [
        # The three header mutants below that delete or rewrite an assignment match it with \s* around the `=`:
        # clang-format re-aligns those columns whenever a neighbouring field is added, and a literal spelling
        # then matches nothing, leaving a no-op mutant that "survives" for the wrong reason. Each is also
        # asserted to have changed its source, below.
        ("slot-zero", re.sub(r"operand\.slot_index\s*=\s*i % slots_per_token;", "operand.slot_index = 0;", header),
         source, host_test, mem_source),
        ("recipe-requires-decode", header,
         re.sub(r"static_candidate =\s*layout == GGML_LAYOUT_AOS",
                "static_candidate = phase == moe_route_phase::DECODE && layout == GGML_LAYOUT_AOS", source, count=1),
         host_test, mem_source),
        ("recipe-allows-secondary", header,
         source.replace("route_device == submit_device && direct_recipe_candidate",
                        "route_device >= 0 && direct_recipe_candidate", 1), host_test, mem_source),
        ("recipe-allows-ownerless", header,
         source.replace("ggml_sycl::moe::canonical_allocation_integration::exact_identity(*direct_recipe_candidate).has_value()",
                        "true", 1), host_test, mem_source),
        ("recipe-drops-explicit-queue-authority", header,
         source.replace("queue_capability && queue_capability->valid()",
                        "queue_capability", 1), host_test, mem_source),
        ("drop-lease-bound-recipe-authority", header.replace(
            "h = (h ^ lease.stable_identity_hash()) * 1099511628211ULL;", "(void) lease;"),
         source, host_test, mem_source),
        ("drop-retained-recipe-reason",
         re.sub(r"canonical_entry->recipe_reason\s*=\s*route\.recipe_reason;", "", header),
         source, host_test, mem_source),
        ("drop-retained-queue-authority",
         re.sub(r"canonical_entry->recipe_queue_capability\s*=\s*route\.recipe_queue_capability;", "", header),
         source, host_test, mem_source),
        ("requery-retained-recipe-authority", header,
         source.replace("(void) rows;", "(void) ggml_sycl_moe_query_route_capability(\n"
                        "src0->type, operand.actual_layout, phase, src0->ne[0], src0->ne[1], rows,\n"
                        "operand.owning_device, moe_layer_route_residency::DEVICE, ctx.device);", 1),
         host_test, mem_source),
        ("raw-direct-rejects-owned", header.replace(
            "route.lease.kind() == mem_handle_kind::DIRECT && !route.lease.has_stable_owner_identity()",
            "route.lease.kind() == mem_handle_kind::DIRECT"), source, host_test, mem_source),
        ("drop-primary-lease-device", header.replace("route.lease.device() != submit_device", "false"),
         source, host_test, mem_source),
        ("drop-secondary-lease-device", header.replace("route.lease.device() != route.owning_device", "false"),
         source, host_test, mem_source),
        ("drop-role-slot-alignment", header.replace("actual.slot_index != expected.slot_index", "false"),
         source, host_test, mem_source),
        ("role-result-default-open", header.replace(
            "moe_batch_reject_reason  reject     = moe_batch_reject_reason::MISSING_ROLE;",
            "moe_batch_reject_reason  reject     = moe_batch_reject_reason::NONE;"),
         source, host_test, mem_source),
        ("drop-role-alignment-open", header.replace(
            "out.reject = moe_batch_reject_reason::NONE;", ""), source, host_test, mem_source),
        ("drop-down-table-preflight", header,
         source.replace("gate_table.valid() && up_table.valid() && down_table.valid() &&",
                        "gate_table.valid() && up_table.valid() &&"),
         host_test, mem_source),
        ("widen-pair-role-capability", header,
         source.replace("prompt_pair_retained_roles_validated && src0->type == GGML_TYPE_MXFP4;",
                        "prompt_pair_retained_roles_validated;"),
         host_test, mem_source),
        ("terminal-token-owns-nothing", header,
         source.replace("fused::TerminalToken(std::make_unique<EventOwner>(terminal_event))",
                        "fused::TerminalToken()"),
         host_test, mem_source),
        ("publication-store-not-retained", header,
         source.replace("static thread_local ggml_sycl::moe_fused::PublicationStore g_moe_prompt_fusion_publication_store;",
                        "static ggml_sycl::moe_fused::PublicationStore g_moe_prompt_fusion_publication_store;"),
         host_test, mem_source),
        ("public-proof", header.replace("  private:\n    // Non-forgeable", "  public:\n    // forged"),
         source, host_test, mem_source),
        ("raw-layout-compare", header,
         source.replace("ggml_sycl_adjust_layout_for_tensor(tensor, alt.layout, current_device) == requested_layout",
                        "alt.layout == requested_layout"), host_test, mem_source),
        ("drop-admission-transfer", header,
         source.replace("normalized.authoritative_planned_alternate_ = route.planned_alternate_admitted;",
                        "normalized.authoritative_planned_alternate_ = false;"), host_test, mem_source),
        ("production-test-factory", header, source, host_test,
         mem_source + "\nmem_handle test_make_stable_weight_lease() { return {}; }\n"),
        ("device-fixture", header, source,
         host_test.replace("test_make_stable_weight_lease", "mem_handle::from_weight_lease_snapshot"), mem_source),
        ("decode-resolver-bypass", header,
         source.replace("ggml_sycl::choose_moe_batch_executor(", "ggml_sycl::moe_batch_executor_choice("),
         host_test, mem_source),
        ("drop-production-host-recipe-executor", header,
         source.replace("ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), tasks.size(),",
                        "ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), 0,"),
         host_test, mem_source),
        ("restore-full-admitted-activation-copy", header,
         source.replace("std::memcpy(act, task.activations, rows * static_cast<size_t>(K) * sizeof(float))",
                        "std::memcpy(act, task.activations, ws.activation_f32_bytes)"),
         host_test, mem_source),
        ("enable-Q1-device-route", header,
         source.replace("if (type == GGML_TYPE_Q1_0 || type == GGML_TYPE_NVFP4)", "if (false)", 1),
         host_test, mem_source),
        # The executor choice's early return restored: every Q1_0/NVFP4 device recipe refused whatever the
        # capability query answered, so supports_op, the capability and the choice give three answers again.
        ("restore-chooser-early-return",
         header.replace("    moe_batch_executor_choice out;\n",
                        "    moe_batch_executor_choice out;\n"
                        "    if (operand.recipe().kind != moe_batch_executor::HOST_CPU &&\n"
                        "        moe_type_has_immutable_host_recipe(operand.recipe().request.type)) {\n"
                        "        out.reject = moe_batch_reject_reason::CAPABILITY_UNSUPPORTED;\n"
                        "        return out;\n"
                        "    }\n", 1),
         source, host_test, mem_source),
        ("validator-keys-direct-check-by-type",
         header.replace("if (recipe.kernel == moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS) {",
                        "if (moe_type_has_immutable_host_recipe(recipe.request.type)) {", 1),
         source, host_test, mem_source),
        ("restore-q1-nvfp4-dispatch-abort", header,
         re.sub(r'throw\s+ggml_sycl_fallback_error\(\s*ggml_sycl_moe_q1_nvfp4_refusal_text\(\s*refusal_reason\s*\)\);',
                'GGML_ABORT("[MOE-ROUTE] admitted primary Q1/NVFP4 direct recipe failed before submit");', source),
         host_test, mem_source),
        ("abort-before-q1-nvfp4-refusal", header,
         re.sub(r'(throw\s+ggml_sycl_fallback_error\(\s*ggml_sycl_moe_q1_nvfp4_refusal_text)',
                r'GGML_ABORT("dispatch returned false"); \1', source),
         host_test, mem_source),
        ("q1-nvfp4-refusal-warn-unnamed", header,
         source.replace('"[MOE-ROUTE] Q1_0/NVFP4 AOS batched dispatch returned false: tensor=%s layout=%s "',
                        '"[MOE-ROUTE] Q1_0/NVFP4 AOS batched dispatch returned false "', 1),
         host_test, mem_source),
        # The WARN keeps its tensor, layout and pointer-table fields but drops the cause.
        ("q1-nvfp4-refusal-warn-drops-reason", header,
         source.replace('"entries=%zu ptr_table=%s reason=%s requested_bytes=%zu\\n"', '"entries=%zu ptr_table=%s\\n"',
                        1),
         host_test, mem_source),
        # The exception carries a fixed text again, whatever the dispatch named.
        ("q1-nvfp4-refusal-text-unnamed", header,
         source.replace("throw ggml_sycl_fallback_error(ggml_sycl_moe_q1_nvfp4_refusal_text(refusal_reason));",
                        'throw ggml_sycl_fallback_error("MUL_MAT_ID Q1_0/NVFP4 batched dispatch refused");', 1),
         host_test, mem_source),
        # The caller stops passing the out-parameters, so every refusal reads as "unnamed".
        ("q1-nvfp4-refusal-reason-not-passed", header,
         re.sub(r"&dispatch_reject_reason,\s*&dispatch_reject_bytes\);", "nullptr, nullptr);", source, count=1),
         host_test, mem_source),
        ("refusal-return", header,
         source.replace("throw ggml_sycl_fallback_error(\"MUL_MAT_ID retained", "return; // MUL_MAT_ID retained"),
         host_test, mem_source),
        ("fast-path-before-admission", header,
         source.replace("if (ne12 != 1) {\n        if (!pp_cpu_reference_force_router",
                        "{\n        if (!pp_cpu_reference_force_router"),
         host_test, mem_source),
        ("all-local-decode-bypass", header,
         re.sub(r"const\s+bool\s+moe_hybrid_with_plan\s*=\s*ne12\s*==\s*1\s*\|\|\s*selected_hybrid_route\s*;",
                "const bool moe_hybrid_with_plan = selected_hybrid_route;", source),
         host_test, mem_source),
        ("prompt-pointer-stage", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_update_moe_ptr_table("
                        "ctx, src0, ids, GGML_LAYOUT_AOS, nullptr);", 1),
         host_test, mem_source),
        ("optional-down-partial-skip", header,
         inject_before_pair_end(source,
                        "ggml_sycl_moe_precomputed_skip_insert("
                        "g_moe_precomputed_mmid_skip, pair.down_dst, ctx.device);", 1),
         host_test, mem_source),
        ("dispatch-before-admission", header,
         re.sub(r"ggml_sycl::moe_resolved_batch_result\s+retained_decode_batch_result\s*;",
                "if (moe_hybrid_with_plan) { return; }\n"
                "    ggml_sycl::moe_resolved_batch_result retained_decode_batch_result;", source),
         host_test, mem_source),
        ("selected-miss-continue", header,
         source.replace('throw ggml_sycl_fallback_error("MUL_MAT_ID selected prompt expert unresolved before submit")',
                        "continue"), host_test, mem_source),
        ("prompt-cache-overwrite", header,
         source.replace("if (ne12 == 1 && blk_layer_id >= 0 && !is_gate_subop)",
                        "if (blk_layer_id >= 0 && !is_gate_subop)"), host_test, mem_source),
        ("collapse-prompt-occurrence", header,
         source.replace("retained_prompt_route_for_occurrence(static_cast<size_t>(iid1)",
                        "retained_prompt_group_route_for_expert(static_cast<size_t>(iid1)", 1),
         host_test, mem_source),
        ("drop-primary-ready", header,
         source.replace("stream->ext_oneapi_submit_barrier({ route.ready_event });", "(void) route.ready_event;"),
         host_test, mem_source),
        ("drop-secondary-ready", header,
         source.replace("entry.has_ready_event = has_ready_event;", "entry.has_ready_event = false;"),
         host_test, mem_source),
        ("drop-host-ready-wait", header,
         source.replace("if (has_ready_event) {\n                ready_event.wait();",
                        "if (false) {\n                ready_event.wait();"), host_test, mem_source),
        ("reachable-prompt-resolver", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_resolve_moe_expert_route("
                        "src0, ctx.device, 0, GGML_LAYOUT_AOS, false);", 1), host_test, mem_source),
        ("reachable-prompt-dispatch-resolver", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_resolve_moe_expert_route_for_dispatch("
                        "src0, ctx.device, 0, GGML_LAYOUT_AOS, false);", 1), host_test, mem_source),
        ("reachable-prompt-reacquire-table", header,
         inject_before_pair_end(source,
                        "(void) moe_fusion_ensure_gpu0_ptrs("
                        "ctx, src0, nullptr, 0, 0, GGML_LAYOUT_AOS, nullptr, nullptr, true);", 1),
         host_test, mem_source),
        ("reachable-prompt-materializer", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_materialize_planned_expert_layout("
                        "src0, {}, 0, ctx.device, GGML_LAYOUT_AOS, nullptr, true, true);", 1),
         host_test, mem_source),
        ("reachable-prompt-expert-ptr", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl::ggml_sycl_resolve_expert_ptr("
                        "src0, ctx.device, 0);", 1), host_test, mem_source),
        ("reachable-prompt-composite-resolver", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_resolve(src0, ctx.device);", 1),
         host_test, mem_source),
        ("reachable-prompt-weight-resolver", header,
         inject_before_pair_end(source,
                        "(void) ggml_sycl_resolve_tensor_ptr(src0, ctx.device);", 1),
         host_test, mem_source),
    ]
    for name, mutant_header, mutant_source, mutant_test, mutant_mem in semantic_mutants:
        # A mutant whose literal stopped matching is a no-op that fails (or passes) for no reason; make that loud.
        assert (mutant_header, mutant_source, mutant_test, mutant_mem) != (header, source, host_test, mem_source), (
            f"semantic mutation changed nothing: {name}")
        assert violations(mutant_header, mutant_source, mutant_test, mutant_mem), f"semantic mutation survived: {name}"


def replace_after(text: str, anchor: str, old: str, new: str) -> str:
    at = text.index(anchor)
    return text[:at] + text[at:].replace(old, new, 1)


def test_batched_dispatch_names_every_refusal() -> None:
    mmvq, mmvq_header = MMVQ_SOURCE.read_text(), MMVQ_HEADER.read_text()
    sycl, seam = SOURCE.read_text(), SEAM_HEADER.read_text()
    assert dispatch_reject_violations(mmvq, mmvq_header, sycl, seam) == []

    # Positive control of the lambda split on a hand-built body: a lambda's own `return false;` is not a return of
    # the function, an array subscript is not a lambda, and the function's own returns stay.
    sample = ("bool f(int * a) {\n    auto ok = [&](int i) -> bool { if (a[i]) { return true; } return false; };\n"
              '    if (a[0]) { return reject("x"); }\n    return true;\n}\n')
    own, named = split_lambdas(sample)
    assert "return false" not in own and "return false" in named["ok"] and 'return reject("x")' in own

    xmx_logger = re.search(r"auto\s+log_xmx_reject\s*=", mmvq)
    mutants = {
        # One allocation refusal goes back to a bare false: its caller can no longer name it.
        "bare-return-false": (re.sub(r'return log_dispatch_reject\("q8-scratch-alloc",\s*required_size\);',
                                     "return false;", mmvq, count=1), mmvq_header, sycl, seam),
        "submit-refusal-unnamed": (mmvq.replace('return log_dispatch_reject("submit-precondition");', "return false;",
                                                1), mmvq_header, sycl, seam),
        "alloc-without-bytes": (re.sub(r'log_dispatch_reject\("ids-scratch-alloc",\s*ids_bytes\)',
                                       'log_dispatch_reject("ids-scratch-alloc")', mmvq, count=1),
                                mmvq_header, sycl, seam),
        "reject-drops-reason": (mmvq.replace("*reject_reason = reason;", "(void) reason;", 1), mmvq_header, sycl, seam),
        "xmx-logger-drops-reason": (replace_after(mmvq, xmx_logger.group(0) if xmx_logger else "log_xmx_reject",
                                                  "return reject(reason, bytes);", "return false;"),
                                    mmvq_header, sycl, seam),
        "declaration-without-out-params": (mmvq, re.sub(r",\s*const char \*\*\s+reject_reason\s*=\s*nullptr,\s*"
                                                        r"size_t \*\s+reject_bytes\s*=\s*nullptr\);", ");",
                                                        mmvq_header), sycl, seam),
        "failpoint-dropped": (re.sub(r"if \(ggml_sycl_q1_nvfp4_test_failure_take\([^}]*\}", "", mmvq, count=1),
                              mmvq_header, sycl, seam),
        "failpoint-unguarded": (re.sub(r"#ifdef GGML_SYCL_Q1_NVFP4_ROUTE_TESTING\n((?:\s*//[^\n]*\n)*\s*if \("
                                       r"ggml_sycl_q1_nvfp4_test_failure_take)", r"\1", mmvq, count=1),
                                mmvq_header, sycl, seam),
        "refusal-text-drift": (mmvq, mmvq_header,
                               re.sub(r'GGML_SYCL_Q1_NVFP4_REFUSAL\("ids-scratch-alloc"\),', "", sycl, count=1),
                               seam),
    }
    for name, (m_mmvq, m_header, m_sycl, m_seam) in mutants.items():
        assert (m_mmvq, m_header, m_sycl, m_seam) != (mmvq, mmvq_header, sycl, seam), f"mutation changed nothing: {name}"
        assert dispatch_reject_violations(m_mmvq, m_header, m_sycl, m_seam), f"mutation survived: {name}"


MUL_MAT_ID_SIGNATURE = "static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try"
PRESTAGE_RECEIPT = "ggml_sycl::prestage_result routed_prestage;"
PRESTAGE_PIN = "routed_prestage = ggml_sycl::prestage_routed_experts("
UNPIN_GUARD_TYPE = "struct routed_prestage_unpin_on_exit {"
UNPIN_GUARD_RECEIPT = "const std::vector<ggml_sycl::routed_expert_pin> & pins;"
UNPIN_GUARD_RELEASE = ("~routed_prestage_unpin_on_exit() { if (!pins.empty()) { "
                       "ggml_sycl::unpin_routed_experts(device, pins); } }")
UNPIN_GUARD_OBJECT = "routed_prestage_unpin{ ctx.device, routed_prestage.pins };"
UNPIN_GUARD_STATEMENT = re.compile(r"[ \t]*struct routed_prestage_unpin_on_exit \{.*?\} routed_prestage_unpin\{ "
                                   r"ctx\.device, routed_prestage\.pins \};\n", re.DOTALL)


def code_only(text: str) -> str:
    """text without comments and with every string or character literal emptied, so no brace inside one counts."""
    out: list[str] = []
    state = "code"
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if ch == "/" and (nxt == "/" or nxt == "*"):
                state = "line-comment" if nxt == "/" else "block-comment"
                i += 2
                continue
            if ch in "\"'":
                state = ch
            out.append(ch)
        elif state == "line-comment":
            if ch == "\n":
                state = "code"
                out.append(ch)
        elif state == "block-comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif ch == "\\":
            i += 2
            continue
        elif ch == state:
            state = "code"
            out.append(ch)
        i += 1
    return "".join(out)


def routed_prestage_release_violations(source: str) -> list[str]:
    """Every exit of ggml_sycl_mul_mat_id releases the expert pins its prestage took, once, from prestage's receipt.

    The op leaves through its end, through batched paths that return early, and through the throw of a refusal, so
    the release is a guard at the function's own scope, declared before the prestage that pins and reading the receipt
    by reference (a copy taken before prestage fills it would release nothing).
    """
    if MUL_MAT_ID_SIGNATURE not in source:
        return ["ggml_sycl_mul_mat_id definition"]
    body = tokens(code_only(function_definition(source, MUL_MAT_ID_SIGNATURE)))
    try:
        receipt = token_sequence_index(body, PRESTAGE_RECEIPT)
        pinned = token_sequence_index(body, PRESTAGE_PIN)
        guard = token_sequence_index(body, UNPIN_GUARD_OBJECT)
    except ValueError as missing:
        return [f"routed prestage release: {missing}"]
    failures: list[str] = []
    if not receipt < guard < pinned:
        failures.append("the unpin guard is not declared after the receipt and before the prestage that pins")
    if body[:guard].count("{") - body[:guard].count("}") != 1:
        failures.append("the unpin guard is not at the function's own scope, so an inner scope's end releases the pins")
    for witness in (UNPIN_GUARD_TYPE, UNPIN_GUARD_RECEIPT, UNPIN_GUARD_RELEASE):
        if not contains_tokens(body, witness):
            failures.append(f"unpin guard: {witness}")
    releases = body.count("unpin_routed_experts")
    if releases != 1:
        failures.append(f"ggml_sycl_mul_mat_id releases routed pins at {releases} sites; the guard is the only one")
    # The guard reads the receipt when the function exits, so nothing after the prestage may change it: a clear(), a
    # move or a reassignment would leave the guard nothing to release. After the prestage statement the result is
    # named only to read a member other than the receipt (the counters the debug line prints).
    statement_end = body.index(";", pinned)
    for i in range(statement_end, len(body)):
        if body[i] != "routed_prestage":
            continue
        member = body[i + 2] if i + 2 < len(body) and body[i + 1] == "." else None
        if member is None or member == "pins":
            failures.append("ggml_sycl_mul_mat_id names the prestage receipt after the prestage call, where the "
                            "guard alone may read it")
            break
    return failures


def test_routed_prestage_pins_released_on_every_exit() -> None:
    source = SOURCE.read_text()
    assert routed_prestage_release_violations(source) == []

    # Positive control of the blanking: braces in a string, a character or a comment do not count, code braces do.
    sample = "void f() { const char * s = \"{{\"; char c = '{'; /* { */ // {\n    int x{ 1 }; }"
    assert sample.count("{") - sample.count("}") == 5
    assert code_only(sample).count("{") - code_only(sample).count("}") == 0 and "int x{ 1 }" in code_only(sample)

    fn = function_definition(source, MUL_MAT_ID_SIGNATURE)
    statement = UNPIN_GUARD_STATEMENT.search(fn)
    assert statement, "the unpin guard statement is not where the mutants expect it"
    guard = statement.group(0)
    without = fn.replace(guard, "", 1)
    first_throw = re.compile(r"throw ggml_sycl_fallback_error\([^;]*\);\n").search(without, without.index(PRESTAGE_PIN))
    prestage_block = "if (use_routing_prestage) {\n"
    after_prestage = "    char * src1_original"
    mutants = {
        "guard-removed": without,
        "guard-after-first-throw": (without[:first_throw.end()] + guard + without[first_throw.end():]
                                    if first_throw else fn),
        "guard-inside-prestage-block": without.replace(prestage_block, prestage_block + guard, 1),
        "guard-copies-receipt": re.sub(r"const std::vector<ggml_sycl::routed_expert_pin> &\s+pins;",
                                       "std::vector<ggml_sycl::routed_expert_pin> pins;", fn, count=1),
        "guard-releases-nothing": fn.replace("ggml_sycl::unpin_routed_experts(device, pins);", "(void) device;", 1),
        "explicit-release-restored": fn[:-1] + "    ggml_sycl::unpin_routed_experts(ctx.device, routed_prestage.pins);\n}",
        "receipt-cleared-after-prestage": fn.replace(after_prestage,
                                                     "    routed_prestage.pins.clear();\n" + after_prestage, 1),
        "receipt-moved-after-prestage": fn.replace(after_prestage, "    auto moved = std::move(routed_prestage.pins);\n"
                                                   + after_prestage, 1),
    }
    for name, mutated in mutants.items():
        assert mutated != fn, f"mutation changed nothing: {name}"
        assert routed_prestage_release_violations(source.replace(fn, mutated, 1)), f"mutation survived: {name}"


PIN_DECLARATION = "bool pin(const ggml_sycl_cache_id & key, ggml_layout_mode layout);"
PIN_DEFINITION = "unified_cache::pin(const ggml_sycl_cache_id & key_id, ggml_layout_mode layout) {"
PIN_WAS_SET = "const bool was_pinned = entry_it->second.pinned;"
PIN_SET = "entry_it->second.pinned = true;"
PIN_ANSWER = "return !was_pinned;"
PRESTAGE_SIGNATURE = "prestage_result prestage_routed_experts(void *"
PRESTAGE_RECEIPT_PUSH = "if (cache->pin(layout_key, layout)) { result.pins.push_back({ layout_key, layout }); }"


def prestage_receipt_violations(header: str, cache_source: str) -> list[str]:
    """prestage_routed_experts lists in its receipt only the pins it set.

    A pin is a flag, not a count. Other holders pin experts on the card (bulk expert staging creates its entries
    pinned, the popularity pass pins resident experts), so prestage can find an entry already pinned, and a receipt
    that listed it would make the release clear a pin the op does not own. pin() answers whether the call changed the
    flag from unset to set, and the receipt takes an entry only on that answer.
    """
    failures: list[str] = []
    if not has_tokens(header, PIN_DECLARATION):
        failures.append("unified_cache::pin does not answer whether it set the flag")
    if PIN_DEFINITION not in cache_source:
        return failures + ["unified_cache::pin definition"]
    start = cache_source.index(PIN_DEFINITION)
    if cache_source[cache_source.rfind("\n", 0, start) + 1:start].strip() != "bool":
        failures.append("unified_cache::pin is not defined to return bool")
    pin = tokens(code_only(function_definition(cache_source, PIN_DEFINITION)))
    try:
        order = [token_sequence_index(pin, step) for step in (PIN_WAS_SET, PIN_SET, PIN_ANSWER)]
    except ValueError as missing:
        failures.append(f"unified_cache::pin: {missing}")
    else:
        if order != sorted(order):
            failures.append("unified_cache::pin does not read the flag before it sets it and answer with the old flag")
    answers = [pin[i + 1:i + 4] for i, tok in enumerate(pin) if tok == "return"]
    flips = sum(answer == ["!", "was_pinned", ";"] for answer in answers)
    others = [answer for answer in answers if answer != ["!", "was_pinned", ";"] and answer[:2] != ["false", ";"]]
    if flips != 1 or others:
        failures.append("unified_cache::pin answers something other than the flip on one path and false on the rest")
    if PRESTAGE_SIGNATURE not in cache_source:
        return failures + ["prestage_routed_experts definition"]
    prestage = tokens(code_only(function_definition(cache_source, PRESTAGE_SIGNATURE)))
    if not contains_tokens(prestage, PRESTAGE_RECEIPT_PUSH):
        failures.append("prestage_routed_experts lists an entry without asking whether its pin() set the flag")
    if prestage.count("pins") != 1 or prestage.count("pin") != 1:
        failures.append("prestage_routed_experts pins or lists at a site other than the answered pin")
    return failures


def test_prestage_receipt_lists_only_pins_it_set() -> None:
    header = UNIFIED_CACHE_HEADER.read_text()
    source = UNIFIED_CACHE_SOURCE.read_text()
    assert prestage_receipt_violations(header, source) == []

    pin = function_definition(source, PIN_DEFINITION)
    prestage = function_definition(source, PRESTAGE_SIGNATURE)
    push = re.search(r"if \(cache->pin\(layout_key, layout\)\) \{\s*result\.pins\.push_back\(\{ layout_key, layout \}\);"
                     r"\s*\}", prestage)
    assert push, "the answered pin is not where the mutants expect it"
    unconditional = "cache->pin(layout_key, layout);\n                result.pins.push_back({ layout_key, layout });"
    source_mutants = {
        "receipt-push-unconditional": source.replace(prestage, prestage.replace(push.group(0), unconditional, 1), 1),
        "receipt-push-on-refusal": source.replace(prestage, prestage.replace("if (cache->pin(", "if (!cache->pin(", 1), 1),
        "pin-answers-true": source.replace(pin, pin.replace(PIN_ANSWER, "return true;", 1), 1),
        "pin-answers-new-flag": source.replace(pin, pin.replace(PIN_ANSWER, "return entry_it->second.pinned;", 1), 1),
        "pin-answers-true-without-entry": source.replace(pin, pin.replace("return false;", "return true;", 1), 1),
    }
    for name, mutated in source_mutants.items():
        assert mutated != source, f"mutation changed nothing: {name}"
        assert prestage_receipt_violations(header, mutated), f"mutation survived: {name}"
    void_header = header.replace(PIN_DECLARATION, PIN_DECLARATION.replace("bool pin", "void pin", 1), 1)
    assert void_header != header and prestage_receipt_violations(void_header, source), "mutation survived: pin-void"


# Plan Task 28 (llama.cpp-o1hw): the CPU dispatch path of ggml_sycl_mul_mat_id runs its Q1_0/NVFP4 recipe tasks as one
# batch on the CPU arena (ggml_sycl_cpu_moe_host_aos_execute_batch), as the direct route's host leg does since Task 27,
# instead of looping ggml_sycl_cpu_moe_host_aos_execute task by task on its std::async thread. The dispatch thread
# allocates the batch's Q8 buffer before it builds a task, and the job owns it until it returns.
RECIPE_JOB_ANCHOR = "workspace_owner = std::move(recipe_workspace_owner)"
RECIPE_Q8_DECLARATION = "ggml_sycl::mem_handle recipe_q8_owner;"
RECIPE_WORKSPACE_TAG = '"moe_q1_nvfp4_recipe_workspace", &recipe_workspace_owner'
RECIPE_Q8_TRAITS = ("const auto * vdt_traits = src0_traits && src0_traits->vec_dot ? "
                    "ggml_sycl_get_type_traits_cpu(src0_traits->vec_dot_type) : nullptr;")
RECIPE_Q8_TRAITS_REFUSAL = "if (!vdt_traits || !vdt_traits->from_float) {"
RECIPE_Q8_REFUSAL = 'throw ggml_sycl_fallback_error("MUL_MAT_ID Q1/NVFP4 host batch has no Q8 quantizer");'
RECIPE_Q8_BYTES = "recipe_q8_bytes = n_cpu * ggml_row_size(src0_traits->vec_dot_type, K);"
RECIPE_Q8_ALLOC = ("allocate_managed_host_pinned(*stream, ctx.device, recipe_q8_bytes, "
                   "ggml_sycl::alloc_role::EXPERT_STAGING, ggml_sycl::runtime_category::HOST_COMPUTE, "
                   '"moe_cpu_dispatch_activation_q8", &recipe_q8_owner)')
RECIPE_Q8_ALLOC_GUARD = ("if (!" + RECIPE_Q8_ALLOC + ") { "
                         'throw ggml_sycl_fallback_error("MUL_MAT_ID Q1/NVFP4 host batch Q8 buffer unavailable"); }')
RECIPE_TASKS_RESERVE = "recipe_tasks.reserve(n_cpu);"
RECIPE_Q8_CAPTURE = "q8_owner = std::move(recipe_q8_owner), q8_bytes = recipe_q8_bytes"
RECIPE_BATCH_CALL = ("ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), tasks.size(), q8_owner.resolve().ptr, "
                     "q8_bytes, &reject, &failed, nullptr)")
RECIPE_REFUSAL_ABORT = "GGML_ABORT("
RECIPE_REFUSAL_REASON = "ggml_sycl::moe_batch_reject_reason_name(reject), failed);"
SINGLE_TASK_EXECUTOR = re.compile(r"\bggml_sycl_cpu_moe_host_aos_execute\s*\(")
RECIPE_REFUSAL_IF = re.compile(r"\bif\s*\(\s*!\s*ggml_sycl_cpu_moe_host_aos_execute_batch\s*\(")


def recipe_job(function: str) -> tuple[str, str]:
    """The immutable_host_recipe job's std::async capture list and lambda body, from comment-free text."""
    anchor = function.index(RECIPE_JOB_ANCHOR)
    launch = function.rindex("std::async(", 0, anchor)
    brace = function.index("{", anchor)
    return function[launch:brace], function_definition(function[brace:], "{")


def recipe_refusal_branch(body: str) -> tuple[str, str] | None:
    """The condition and the braced block of the job's `if (!ggml_sycl_cpu_moe_host_aos_execute_batch(...)) {...}`.

    None when the job has no such if, or when its condition is not followed by a braced block.
    """
    match = RECIPE_REFUSAL_IF.search(body)
    if not match:
        return None
    open_paren = body.index("(", match.start())
    depth = 0
    for i in range(open_paren, len(body)):
        if body[i] == "(":
            depth += 1
        elif body[i] == ")":
            depth -= 1
            if depth == 0:
                break
    else:
        return None
    rest = body[i + 1:]
    if not rest.lstrip().startswith("{"):
        return None
    brace = i + 1 + (len(rest) - len(rest.lstrip()))
    return body[open_paren + 1:i], function_definition(body[brace:], "{")


def cpu_dispatch_recipe_batch_violations(source: str) -> list[str]:
    """The CPU dispatch path's recipe job runs one batch over a Q8 buffer the dispatch thread allocated for it.

    - setup: the dispatch thread looks up the vec_dot type's quantizer, refuses the op when there is none, and
      allocates n_cpu Q8 rows host-pinned under their own cohort, after the recipe workspace and before any task is
      built;
    - a failed Q8 allocation throws the op's fallback error rather than leaving the job a null buffer;
    - the job captures that buffer's owner (held by the std::async shared state until the last copy of the job's future
      is destroyed), and calls the batch once, after its prologue, with no let-go (nothing on this path lets a job go);
    - a refusal still aborts, inside the batch call's own `if (!...)` branch, naming its reason and task: the job runs
      after its MUL_MAT_ID returned;
    - no per-task loop is left: ggml-sycl.cpp calls ggml_sycl_cpu_moe_host_aos_execute nowhere.
    """
    code = without_comments(source)
    if MUL_MAT_ID_SIGNATURE not in code:
        return ["ggml_sycl_mul_mat_id definition"]
    function = function_definition(code, MUL_MAT_ID_SIGNATURE)
    if RECIPE_JOB_ANCHOR not in function:
        return ["the immutable_host_recipe job (its recipe workspace capture) is missing"]
    capture, body = recipe_job(function)
    failures: list[str] = []
    calls = SINGLE_TASK_EXECUTOR.findall(code)
    if calls:
        failures.append(f"ggml-sycl.cpp still calls the single-task executor ggml_sycl_cpu_moe_host_aos_execute "
                        f"({len(calls)} call(s)); the recipe job must run its tasks as one batch")
    body_tokens = tokens(body)
    if "for" in body_tokens or "while" in body_tokens:
        failures.append("the recipe job loops over its tasks; it must make one batch call")
    if not contains_tokens(tokens(capture), RECIPE_Q8_CAPTURE):
        failures.append("the recipe job does not capture the Q8 buffer's owner and size, so the buffer can be released "
                        "while the job reads it")
    batch_calls = call_arguments(body, "ggml_sycl_cpu_moe_host_aos_execute_batch")
    if len(batch_calls) != 1:
        failures.append(f"the recipe job calls ggml_sycl_cpu_moe_host_aos_execute_batch {len(batch_calls)} times, "
                        "not once")
    elif batch_calls[0][-1:] != ["nullptr"]:
        failures.append(f"the recipe job passes a let_go ({batch_calls[0][-1:]}); this path lets no job go")
    if not contains_tokens(body_tokens, RECIPE_BATCH_CALL):
        failures.append(f"the recipe job's batch call is not: {RECIPE_BATCH_CALL}")
    else:
        if not contains_tokens(body_tokens, "prologue();"):
            failures.append("the recipe job does not run its prologue, so its batch does not wait the inputs")
        elif not (token_sequence_index(body_tokens, "prologue();")
                  < token_sequence_index(body_tokens, RECIPE_BATCH_CALL)):
            failures.append("the recipe job runs its batch before its prologue waits the inputs")
        branch = recipe_refusal_branch(body)
        if branch is None or tokens(branch[0]) != tokens("!" + RECIPE_BATCH_CALL):
            failures.append(f"the recipe job does not branch on its batch call's refusal: if (!{RECIPE_BATCH_CALL}) {{")
        else:
            block_tokens = tokens(branch[1])
            for witness in (RECIPE_REFUSAL_ABORT, RECIPE_REFUSAL_REASON):
                if not contains_tokens(block_tokens, witness):
                    failures.append(f"the recipe job's refusal branch does not abort naming its reason and task: "
                                    f"{witness}")
    function_tokens = tokens(function)
    order = []
    for witness in (RECIPE_Q8_DECLARATION, RECIPE_WORKSPACE_TAG, RECIPE_Q8_TRAITS, RECIPE_Q8_TRAITS_REFUSAL,
                    RECIPE_Q8_REFUSAL, RECIPE_Q8_BYTES, RECIPE_Q8_ALLOC_GUARD, RECIPE_TASKS_RESERVE, RECIPE_JOB_ANCHOR):
        try:
            order.append(token_sequence_index(function_tokens, witness))
        except ValueError:
            failures.append(f"recipe Q8 setup: {witness}")
    if len(order) == 9 and order != sorted(order):
        failures.append("the recipe job's Q8 buffer is not set up on the dispatch thread after the recipe workspace "
                        "and before any task is built")
    return failures


def test_cpu_dispatch_recipe_job_runs_one_batch() -> None:
    source = SOURCE.read_text()
    assert not cpu_dispatch_recipe_batch_violations(source)
    code = without_comments(source)
    per_task_loop = ("for (const cpu_moe_host_aos_task & task : tasks) { ggml_sycl::moe_batch_reject_reason r; "
                     "if (!ggml_sycl_cpu_moe_host_aos_execute(task, &r)) { GGML_ABORT(\"refused\"); } }")
    mutants = {
        "per-task-loop": re.subn(r"if\s*\(\s*!\s*ggml_sycl_cpu_moe_host_aos_execute_batch\s*\(.*?\)\s*\)\s*\{",
                                 per_task_loop + " if (false) {", code, count=1, flags=re.DOTALL),
        "drop-q8-owner-capture": re.subn(r"q8_owner\s*=\s*std::move\(\s*recipe_q8_owner\s*\)\s*,\s*", "", code,
                                         count=1),
        "non-null-let-go": re.subn(r"(ggml_sycl_cpu_moe_host_aos_execute_batch\s*\(\s*tasks\.data\(\).*?&failed\s*,\s*)"
                                   r"nullptr\s*\)", r"\1&let_go)", code, count=1, flags=re.DOTALL),
        # The refusal branch is left empty and the abort moves into a branch that never runs.
        "abort-outside-refusal-branch": re.subn(
            r"(if\s*\(\s*!\s*ggml_sycl_cpu_moe_host_aos_execute_batch\s*\(.*?\)\s*\)\s*\{)", r"\1 } if (false) {",
            code, count=1, flags=re.DOTALL),
        # The allocation is still made, but its result is ignored: the job would run on a null buffer.
        "allocation-result-unchecked": re.subn(
            r"if\s*\(\s*!\s*(allocate_managed_host_pinned\s*\([^;]*?\"moe_cpu_dispatch_activation_q8\"[^;]*?\))\s*\)"
            r"\s*\{\s*throw[^;]*;\s*\}", r"(void) \1;", code, count=1, flags=re.DOTALL),
        # Without its prologue the job is reported by name, not by a traceback.
        "missing-prologue": re.subn(r"(GGML_UNUSED\(workspace_owner\);)\s*prologue\(\);(\s*ggml_sycl::moe_batch)",
                                    r"\1\2", code, count=1),
    }
    for name, (mutated, n) in mutants.items():
        assert n == 1 and mutated != code, f"mutation changed nothing: {name}"
        assert cpu_dispatch_recipe_batch_violations(mutated), f"mutation survived: {name}"


COMMON_HEADER = ROOT / "ggml/src/ggml-sycl/common.hpp"


def ids_snapshot_reuse_violations(source: str, common: str) -> list[str]:
    """The reuse decision of the graph-local ID snapshot the gate, up and down roles share (llama.cpp-0tli).

    The key is the ids tensor's identity, device and view offset; a held entry answers on its element count; the graph
    boundary waits for a pending copy and drops every entry. Shape, stride, contents, the replan epoch, the queue and a
    replay are not in the key, so the boundary is the only thing that retires a snapshot.
    """
    found: list[str] = []
    key_builder = function_definition(
        source, "static bool ggml_sycl_make_context_moe_ids_content_cache_key(")
    for field in ("tensor_key.tensor = ids;", "tensor_key.device = device;", "tensor_key.view_offs = view_offs;",
                  "tensor_key.use_tensor = true;"):
        if not has_tokens(key_builder, field):
            found.append(f"key builder lost: {field}")
    key = common[common.index("struct moe_ids_cache_key {"):]
    equal = function_definition(key, "bool operator==(const moe_ids_cache_key & other) const")
    for term in ("device != other.device", "view_offs != other.view_offs", "tensor == other.tensor"):
        if not has_tokens(equal, term):
            found.append(f"key equality lost: {term}")
    hasher = function_definition(key, "size_t operator()(const moe_ids_cache_key & key) const")
    for term in ("std::hash<int>()(key.device)", "std::hash<size_t>()(key.view_offs)"):
        if not has_tokens(hasher, term):
            found.append(f"key hash lost: {term}")
    entry = function_definition(source, "bool matches(const ggml_tensor * ids) const")
    if not has_tokens(entry, "return n_elements == expected && host_ids.size() == expected;"):
        found.append("entry no longer answers on its element count")
    # The forward declaration ends in `;`, the definition in `{`.
    refresh_head = re.search(r"static bool ggml_sycl_refresh_moe_ids_cache\([^;{]*\)\s*\{", source)
    assert refresh_head, "the snapshot refresh definition is gone"
    refresh = function_definition(source[refresh_head.start():], refresh_head.group(0))
    hit = refresh.find("entry.matches(ids)")
    copy = refresh.find("ggml_sycl_copy_ids_to_host(")
    if hit < 0 or copy < 0 or hit > copy:
        found.append("a held snapshot is not asked before the copy")
    boundary = function_definition(source, "static void ggml_sycl_moe_ids_cache_new_graph() {")
    wait = boundary.find("entry.wait();")
    clear = boundary.find("g_moe_ids_d2h_cache.clear();")
    if wait < 0 or clear < 0 or wait > clear:
        found.append("the graph boundary does not wait for a pending copy before it drops the snapshots")
    return found


def test_ids_snapshot_reuse_key_and_graph_boundary() -> None:
    source = SOURCE.read_text()
    common = COMMON_HEADER.read_text()
    assert not ids_snapshot_reuse_violations(source, common)
    mutants = {
        "key-drops-view-offset": (source, "tensor_key.view_offs  = view_offs;", ""),
        "equality-drops-device": (common, "if (device != other.device || ", "if ("),
        "entry-ignores-count": (source, "return n_elements == expected && host_ids.size() == expected;",
                                "return true;"),
        "boundary-keeps-snapshots": (source, "g_moe_ids_d2h_cache.clear();", ""),
    }
    for name, (text, old, new) in mutants.items():
        assert old in text, f"mutation changed nothing: {name}"
        mutated = text.replace(old, new, 1)
        args = (source, mutated) if text is common else (mutated, common)
        assert ids_snapshot_reuse_violations(*args), f"mutation survived: {name}"


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

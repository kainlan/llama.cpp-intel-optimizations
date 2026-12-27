#!/usr/bin/env python3
"""Source gate for llama.cpp-nz1k (prefill L2b phase 1), extended by
llama.cpp-pktr for the ONEDNN_SOA kernel-choice eligibility split.

Two SEPARATE gates now apply to the Q8_0 SOA oneDNN path, and this file
checks both:

  1. KERNEL-CHOICE ELIGIBILITY (llama.cpp-pktr): whether ONEDNN_SOA may be
     selected at all is gated by ggml_sycl_q8_0_onednn_soa_enabled()
     (GGML_SYCL_Q8_ONEDNN_SOA), which defaults ON -- the pktr per-weight
     layout rule now materializes tile-misaligned dense Q8_0 rows SOA at
     default env (e.g. gemma4-E4B's K=2560 head), and those PP batches need a
     route to oneDNN GEMM parity, not MMQ_SOA at ~3 TFLOPS.
  2. WOQ-INT8 EXECUTE (llama.cpp-nz1k): whether the int8-plane WoQ
     primitive itself runs, inside ggml_sycl_op_mul_mat_sycl, is gated by
     ggml_sycl_onednn_woq_q8_enabled() (GGML_SYCL_ONEDNN_WOQ_Q8), which
     defaults ON: the d plane is stored in the [K/32][matrix_rows] order the
     primitive reads, so the arm stages nothing and binds the stored plane
     (phase 1 staged the scale plane per call and was opt-in for that
     reason). With it off (=0), an ONEDNN_SOA-selected batch still
     reaches oneDNN PP through the SOA-aware f16 dequant + row_gemm fallback
     in the same function -- so the SOA-plane LOOKUP (writing q8_0_soa_ptr)
     must run whenever the arm is reached, unconditional of the WoQ env; only
     the prepare/execute of the WoQ primitive is gated by it.

Which weights the WoQ arm serves is one rule (llama.cpp-ipk5):
ggml_sycl_q8_0_woq_decline, asked by the load planner (no f16 weight copy is
planned for a served weight), the graph-entry walk (none is counted) and the
dispatch arm (none is drawn).

The arm must take the plane and its owner from one ggml_sycl_own_soa_plane call on the resolver's answer, that call
must be the only source of q8_0_soa_ptr, and both env vars must default as stated above.

This file exists so a quiet default flip, or a new eligibility site for
ONEDNN_SOA that forgets the correct env gate, fails a test instead of
shipping.

Runs under pytest (llama_test_pytest registration) and as a plain script.
Point it at alternate copies (to exercise the RED path with a deliberately
broken tree) via GGML_SYCL_WOQ_Q8_BACKEND_SOURCE / GGML_SYCL_WOQ_Q8_COMMON_SOURCE /
GGML_SYCL_WOQ_Q8_PLANNER_SOURCE / GGML_SYCL_WOQ_Q8_GEMM_SOURCE; defaults are
the in-tree files. No SYCL device or build is touched.
"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = Path(os.environ.get("GGML_SYCL_WOQ_Q8_BACKEND_SOURCE", str(ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp")))
COMMON = Path(os.environ.get("GGML_SYCL_WOQ_Q8_COMMON_SOURCE", str(ROOT / "ggml/src/ggml-sycl/common.hpp")))

PLANNER = Path(os.environ.get("GGML_SYCL_WOQ_Q8_PLANNER_SOURCE", str(ROOT / "ggml/src/ggml-sycl/unified-cache.cpp")))

backend = BACKEND.read_text()
common = COMMON.read_text()
planner = PLANNER.read_text()
GEMM = Path(os.environ.get("GGML_SYCL_WOQ_Q8_GEMM_SOURCE", str(ROOT / "ggml/src/ggml-sycl/gemm.hpp")))
gemm = GEMM.read_text()
dense_route = (ROOT / "ggml/src/ggml-sycl/dense-route.hpp").read_text()

def test_the_recordable_graph_answer_is_set_before_the_walks():
    # llama.cpp-jn7l: the arm's oneDNN execute must not go into a command graph, whatever order the products come in. The
    # graph-entry walks and the dispatch read one answer, set once per call under the graph lock, ahead of both walks.
    body = function_body(backend, COMPUTE_SIG)
    answer = "sycl_ctx->graph_may_be_recorded = ggml_sycl_split_may_be_recorded(*sycl_ctx, cgraph, cached_is_decode);"
    assert_statements(body, (answer,), "graph_compute")
    assert_statements(
        function_body(backend, RECORDABLE_SIG),
        (
            "if (ggml_sycl_context_graphs_off(ctx) || ctx.moe_graphs_disabled || ctx.moe_graph_preload_refused) { "
            "return false; }",
            "if (is_decode) { return true; }",
            "return (ctx.moe_graph_rerecord || ctx.moe_graphs_disabled_once) && "
            "!ggml_sycl_moe_prompt_runs_direct(ctx.device, cgraph);",
        ),
        "the record question",
    )
    # The decider and the question share their conditions.
    assert_statements(
        body,
        (
            "if (is_prompt_phase && ggml_sycl_moe_prompt_runs_direct(sycl_ctx->device, cgraph)) {",
            "use_sycl_graph = !ggml_sycl_context_graphs_off(*sycl_ctx);",
        ),
        "graph_compute",
    )
    assert len(re.findall(r"graph_may_be_recorded\s*=[^=]", backend)) == 1, "one place answers"
    set_at = ws_find(body, "sycl_ctx->graph_may_be_recorded =")
    for walk in ("ggml_sycl_mmq_src1_ensure_for_graph(", "ggml_sycl_dequant_f16_ensure_for_graph("):
        assert ws_find(body, "std::lock_guard<std::mutex> graph_lock(") < set_at < ws_find(body, walk), walk


def test_the_walks_answer_is_kept_for_the_dispatch():
    # llama.cpp-jn7l: a second ask that answered differently would route a product to kernels whose buffers the walk did
    # not count. The answer is kept from the first ask of a graph_compute call and dropped at the next call.
    body = function_body(backend, SERVES_NODE_SIG)
    assert_statements(
        body,
        (
            "const auto ask = std::make_tuple(src0, src1->ne[1], d, ldc);",
            "const auto told = ctx.woq_served_this_graph.find(ask);",
            "if (told != ctx.woq_served_this_graph.end()) { return told->second; }",
            "ctx.woq_served_this_graph.emplace(ask, served);",
        ),
        "the served question",
    )
    assert ws_find(body, "return told->second;") < ws_find(body, "woq_q8_0_prepare("), "look before asking oneDNN"
    compute = function_body(backend, COMPUTE_SIG)
    clear_at = ws_find(compute, "sycl_ctx->woq_served_this_graph.clear();")
    assert clear_at >= 0, "graph_compute must drop the last graph's answers"
    assert clear_at < ws_find(compute, "ggml_sycl_mmq_src1_ensure_for_graph("), "before the first walk"


COMPUTE_SIG = "static ggml_status ggml_backend_sycl_graph_compute_unchecked("
RECORDABLE_SIG = "static bool ggml_sycl_split_may_be_recorded(const ggml_backend_sycl_context & ctx,"
ARM_SIG = "static bool ggml_sycl_onednn_woq_q8_enabled() {"
CREATE_SIG = ("entry_ptr get_or_create_with(const char * caller, const DnnlPrimitiveKey & key, "
              "const dnnl::engine & eng, Create && create) {")
SOA_ELIGIBILITY_SIG = "static bool ggml_sycl_q8_0_onednn_soa_enabled() {"
SOA_SERVES_SIG = "static bool ggml_sycl_q8_0_onednn_soa_serves(const ggml_tensor * dst) {"
HELPER_SIG = "static layout_mode ggml_sycl_q8_0_dense_planned_layout(const ggml_sycl::resolved_ptr & loaded) {"
OP_SIG = "inline void ggml_sycl_op_mul_mat_sycl(ggml_backend_sycl_context & ctx,"
RULE_SIG = "const char * ggml_sycl_q8_0_woq_decline(const char * name, const int64_t * ne, bool layout_soa) {"
SERVES_NODE_SIG = "static bool ggml_sycl_q8_0_woq_serves_node(ggml_backend_sycl_context & ctx,"
WALK_SIG = "static bool ggml_sycl_dequant_f16_ensure_for_graph(ggml_backend_sycl_context & ctx,"
ADAPTER_SIG = "std::vector<zone_tensor_desc> unified_cache_adapt_zone_inventory("
PREPARE_SIG = "static woq_q8_0_plan woq_q8_0_prepare(ggml_backend_sycl_context & ctx,"
PICK_SIG = "auto pick_kernel_for_layout = [&](layout_mode layout) -> std::optional<ggml_sycl_mul_mat_kernel> {"
ROWS_SIG = "static bool ggml_sycl_q8_0_woq_takes_rows(ggml_backend_sycl_context * ctx,"
FACTS_SIG = "static ggml_sycl_dense_route_facts ggml_sycl_dense_facts(ggml_sycl_dense_route route,"
PROBE_SIG = "bool serves(ggml_sycl_dense_route route, int64_t"
SELECT_SIG = "std::optional<ggml_sycl_mul_mat_kernel> ggml_sycl_select_preferred_kernel("
FUSION_SIG = "static bool ggml_sycl_can_fuse_rmsnorm_mulmat(const ggml_tensor * rms_norm,"
GET_OPTIMAL_SIG = "static layout_mode get_optimal(ggml_type qtype, tensor_usage usage, int device_id = -1) {"


def matching_brace(text, open_idx):
    """Comment/string-aware brace match (self-contained copy, per this fork's
    one-file-per-gate convention)."""
    assert text[open_idx] == "{"
    depth = 0
    state = "code"
    i = open_idx
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if ch == '"':
                state = "str"
            elif ch == "'":
                state = "chr"
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        elif state == "line":
            if ch == "\n":
                state = "code"
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif state == "str":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
        elif state == "chr":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
        i += 1
    raise AssertionError("unbalanced braces")


def function_body(text, signature):
    # Whitespace-flexible (spec review nit 4, round 4): a reflowed
    # signature (e.g. a long parameter list clang-format wraps differently)
    # must not read as "missing definition".
    idx = ws_find(text, signature)
    assert idx >= 0, f"missing definition: {signature}"
    open_idx = text.find("{", idx)
    return text[open_idx : matching_brace(text, open_idx) + 1]


def ws_pattern(needle):
    """Compile a regex matching `needle` with every run of whitespace
    treated as flexible (`\\s+`), so a pure clang-format line-wrap in the
    source (demonstrably real: git-clang-format wrapped
    `q8_0_dense_planned_layout == GGML_LAYOUT_SOA &&` across two lines in
    this exact function during development) does not break an exact-string
    match. Positions returned by .search()/.finditer() are real offsets
    into the ORIGINAL, un-normalized text (spec review finding 3,
    round 3). test-sycl-q8-dense-layout-rule-source.py deliberately
    carries a more general sibling ws_pattern that also tolerates a wrap
    directly against `( ) , * &` with no whitespace in the needle (needed
    for a single-parameter signature, where clang-format at the 120-column
    limit puts the sole over-limit parameter on its own line right after
    `(`); the two are intentionally separate copies, not to be unified."""
    tokens = needle.split()
    assert tokens, "empty needle"
    return re.compile(r"\s+".join(re.escape(t) for t in tokens))


def ws_find(text, needle, start=0):
    """First match position of `needle` in `text`, whitespace-flexible, or -1."""
    m = ws_pattern(needle).search(text, start)
    return m.start() if m else -1


def ws_rfind(text, needle):
    """Last match position of `needle` in `text`, whitespace-flexible, or -1."""
    matches = list(ws_pattern(needle).finditer(text))
    return matches[-1].start() if matches else -1


def ws_in(text, needle):
    """Whitespace-flexible containment check: True iff `needle` (as a
    sequence of tokens) appears in `text` with any whitespace between
    tokens, including a line wrap. Argument order (text, needle) matches
    ws_find/ws_rfind/ws_count in this same helper block (spec review nit,
    round 6: this function alone used to take (needle, text))."""
    return ws_pattern(needle).search(text) is not None


def ws_count(text, needle):
    """Number of whitespace-flexible matches of `needle` in `text` -- for
    "defined exactly once" checks on a signature (e.g. HELPER_SIG,
    ARM_SIG, SOA_ELIGIBILITY_SIG) that a reflowed parameter list must not
    false-fail (spec review should-fix 1, round 5)."""
    return len(list(ws_pattern(needle).finditer(text)))


def enclosing_if_condition_text(text, pos):
    """Full condition text of the innermost `if (...)` whose CONDITION
    (not body) contains `pos` -- complements enclosing_if_conditions, which
    only sees ifs whose body contains the target position. Used to extract
    a guard's complete condition regardless of a line wrap inside it, so a
    substring check across the whole condition is safe rather than a
    fragile single-physical-line slice."""
    if_idx = text.rfind("if (", 0, pos)
    if if_idx < 0:
        if_idx = text.rfind("if(", 0, pos)
    if if_idx < 0:
        return None
    paren_start = text.find("(", if_idx)
    depth = 1
    j = paren_start + 1
    n = len(text)
    while depth > 0 and j < n:
        c = text[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        j += 1
    cond_end = j - 1
    if not (paren_start < pos < cond_end):
        return None
    return text[paren_start + 1 : cond_end]


def enclosing_if_conditions(text, start, target):
    """List of condition strings for every currently-open `if (...) {` block at
    `target`, scanning code (not comments/strings) from `start`. Used to check
    that a call site is actually gated by a condition possibly several nested
    `if`s above it, not just its immediate parent (spec review finding 2,
    round 2: the SOA lookup's planned-layout check sits on the OUTER
    `if`, while its own immediate guard is an unrelated inner predicate)."""
    stack = []
    i = start
    state = "code"
    n = len(text)
    while i < target:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if ch == '"':
                state = "str"
                i += 1
                continue
            if ch == "'":
                state = "chr"
                i += 1
                continue
            if text.startswith("if (", i) or text.startswith("if(", i):
                paren_start = text.find("(", i)
                depth = 1
                j = paren_start + 1
                while depth > 0 and j < n:
                    c = text[j]
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                    j += 1
                cond = text[paren_start + 1 : j - 1]
                k = j
                while k < n and text[k] in " \t\n":
                    k += 1
                if k < n and text[k] == "{":
                    stack.append(("if", cond))
                    i = k + 1
                    continue
                i = j
                continue
            if ch == "{":
                stack.append(("block", None))
                i += 1
                continue
            if ch == "}":
                if stack:
                    stack.pop()
                i += 1
                continue
            i += 1
        elif state == "line":
            if ch == "\n":
                state = "code"
            i += 1
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
            i += 1
        elif state == "str":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
            i += 1
        elif state == "chr":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
            i += 1
    return [cond for kind, cond in stack if kind == "if"]


def test_arm_env_accessor_exists_once_and_defaults_on():
    assert ws_count(backend, ARM_SIG) == 1, "ggml_sycl_onednn_woq_q8_enabled must be defined exactly once"
    body = function_body(backend, ARM_SIG)
    assert 'std::getenv("GGML_SYCL_ONEDNN_WOQ_Q8")' in body, "arm accessor must read GGML_SYCL_ONEDNN_WOQ_Q8"
    assert (
        "(env == nullptr || std::atoi(env) != 0) ? 1 : 0" in body
    ), "GGML_SYCL_ONEDNN_WOQ_Q8 must default ON (unset => 1) and =0 must turn the arm off"


def test_soa_eligibility_accessor_exists_once_and_defaults_on():
    # llama.cpp-pktr: separate accessor for whether ONEDNN_SOA may be chosen
    # at all, distinct from the WoQ-execute accessor above. Mirrors
    # ggml_sycl_q8_0_onednn_coalesced_enabled's default-ON pattern.
    assert ws_count(backend, SOA_ELIGIBILITY_SIG) == 1, "ggml_sycl_q8_0_onednn_soa_enabled must be defined exactly once"
    body = function_body(backend, SOA_ELIGIBILITY_SIG)
    assert 'std::getenv("GGML_SYCL_Q8_ONEDNN_SOA")' in body, "SOA eligibility accessor must read GGML_SYCL_Q8_ONEDNN_SOA"
    assert (
        "(env == nullptr || std::atoi(env) != 0) ? 1 : 0" in body
    ), "GGML_SYCL_Q8_ONEDNN_SOA must default ON (unset => 1; env==nullptr short-circuits atoi)"


def test_soa_selection_refuses_an_op_the_f16_branch_does_not_take():
    # The arm reads the plane only in the f16 branch, which needs GGML_SYCL_F16 and no accumulator precision.
    assert ws_count(backend, SOA_SERVES_SIG) == 1, "ggml_sycl_q8_0_onednn_soa_serves must be defined exactly once"
    body = function_body(backend, SOA_SERVES_SIG)
    assert ws_in(
        body,
        "#if GGML_SYCL_F16 return ggml_sycl_q8_0_onednn_soa_enabled() && "
        "(!dst || dst->op_params[0] == GGML_PREC_UNDEFINED); #else",
    ), "the oneDNN SOA choice must require the env gate and an undefined accumulator precision"
    assert ws_in(body, "return false; #endif"), "without GGML_SYCL_F16 no branch reads the plane"


def test_layout_env_defaults_soa_and_only_touches_dense_projections():
    assert ws_in(common, "q8_dense_soa = ggml_sycl_q8_dense_soa_default();"), "common.hpp must ask the rule header"
    # Whitespace-flexible: the original exact-string form (with a literal
    # newline and hardcoded indentation) false-failed on a pure reindent of
    # this block in common.hpp (spec review nit 3, round 4).
    soa_returns = len(
        list(ws_pattern("if (qtype == GGML_TYPE_Q8_0 && q8_dense_soa) { return GGML_LAYOUT_SOA;").finditer(common))
    )
    assert soa_returns == 2, f"expected the SOA return in the ATTENTION/FFN and OUTPUT blocks (2), found {soa_returns}"
    get_optimal = function_body(common, GET_OPTIMAL_SIG)
    emb_idx = get_optimal.find("if (usage == tensor_usage::EMBEDDING) {")
    assert emb_idx > 0, "get_optimal EMBEDDING block not found"
    emb_block = get_optimal[emb_idx : matching_brace(get_optimal, get_optimal.find("{", emb_idx)) + 1]
    assert "q8_dense_soa" not in emb_block, "GGML_SYCL_Q8_DENSE_LAYOUT must not touch EMBEDDING (nz1k scope)"


def test_every_onednn_soa_selection_site_consults_the_env_gate():
    # Four `case ONEDNN_SOA:` sites: kernel-name table, override check,
    # preferred-kernel selection, dispatch. llama.cpp-pktr: the two SELECTION
    # sites must consult the KERNEL-CHOICE ELIGIBILITY gate
    # (ggml_sycl_q8_0_onednn_soa_enabled, default ON) -- NOT the WoQ-execute
    # gate, which they must no longer reference at all; the name table and the
    # dispatch arm (which executes an already-selected kernel) consult neither.
    # Two kernel CLASSIFIERS also carry a `case ONEDNN_SOA:` label. Neither selects nor executes ONEDNN_SOA, so
    # each is pinned as its own group (exact function, exact verdict) and excluded from the selection census,
    # which therefore stays exactly the four sites it always was:
    #   - llama.cpp-479i (6ec33369f) ggml_sycl_mul_mat_kernel_quantizes_src1(): which kernels draw the planned
    #     Q8_1 src1 buffer; every oneDNN kernel falls through to `return false`.
    #   - llama.cpp-kpjw (19046aaf7) ggml_sycl_mul_mat_kernel_draws_dequant_f16(): which kernels draw the planned
    #     f16 dequant buffers; the three oneDNN legacy kernels, ONEDNN_SOA included, return true.
    classifiers = [
        (
            "static bool ggml_sycl_mul_mat_kernel_quantizes_src1(ggml_sycl_mul_mat_kernel kernel) {",
            "false",
            "ONEDNN_SOA must not be a src1-quantizing kernel",
        ),
        (
            "static bool ggml_sycl_mul_mat_kernel_draws_dequant_f16(ggml_sycl_mul_mat_kernel kernel) {",
            "true",
            "ONEDNN_SOA must be a dequant-f16-drawing kernel (its f16 arm materializes the weight)",
        ),
    ]
    classifier_spans = []
    for classifier_sig, verdict, message in classifiers:
        classifier_start = ws_find(backend, classifier_sig)
        assert classifier_start >= 0, f"missing definition: {classifier_sig}"
        classifier_end = matching_brace(backend, backend.find("{", classifier_start)) + 1
        span = backend[classifier_start:classifier_end]
        # Exactly one label: the span exclusion below hides every ONEDNN_SOA label inside a classifier, so a
        # second one (a nested switch, an appended case) must fail here instead of passing as "classifier".
        n_labels = len(re.findall(r"case ggml_sycl_mul_mat_kernel::ONEDNN_SOA:", span))
        assert n_labels == 1, f"{classifier_sig} must carry exactly one `case ONEDNN_SOA:`, found {n_labels}"
        # The label's fall-through group ends in `return <verdict>;`; other labels may sit on either side of
        # it, so reordering the group is not a failure.
        label_group = (
            r"case ggml_sycl_mul_mat_kernel::ONEDNN_SOA:\s*(?:case\s+[\w:]+:\s*)*return "
            + verdict
            + ";"
        )
        assert re.search(label_group, span), message
        classifier_spans.append((classifier_start, classifier_end))
    case_sites = [
        m.start()
        for m in re.finditer(r"case ggml_sycl_mul_mat_kernel::ONEDNN_SOA:", backend)
        if not any(lo <= m.start() < hi for lo, hi in classifier_spans)
    ]
    assert len(case_sites) == 4, (
        f"expected 4 `case ONEDNN_SOA:` sites (name table, override check, preferred selection, dispatch) "
        f"outside the {len(classifiers)} classifiers, found {len(case_sites)}"
    )
    kinds = {"gated": 0, "dispatch": 0, "name": 0, "unknown": 0}
    for start in case_sites:
        end = re.search(r"\n\s*(case |default:)", backend[start + 10 :])
        body = backend[start : start + 10 + (end.start() if end else 800)]
        if "ggml_sycl_q8_0_onednn_soa_serves(dst)" in body:
            assert (
                "ggml_sycl_onednn_woq_q8_enabled()" not in body
            ), "a kernel-choice ELIGIBILITY site must not also reference the WoQ-EXECUTE gate"
            kinds["gated"] += 1
        elif "ggml_sycl_op_mul_mat<no_quantize_q8_1>" in body:
            kinds["dispatch"] += 1
        elif 'return "ONEDNN_SOA";' in body:
            kinds["name"] += 1
        else:
            kinds["unknown"] += 1
    assert kinds == {"gated": 2, "dispatch": 1, "name": 1, "unknown": 0}, f"ONEDNN_SOA case census: {kinds}"


def test_pick_kernel_for_layout_soa_case_is_gated():
    pick = function_body(backend, PICK_SIG)
    soa_case = pick[pick.find("case GGML_LAYOUT_SOA:") : pick.find("case GGML_LAYOUT_AOS:")]
    assign = soa_case.find("layout_kernel = ggml_sycl_mul_mat_kernel::ONEDNN_SOA;")
    assert assign > 0, "pick_kernel_for_layout SOA case must be able to select ONEDNN_SOA"
    guard = soa_case[:assign]
    assert ws_in(guard, "src0->type == GGML_TYPE_Q8_0") and "ggml_sycl_q8_0_onednn_soa_serves(dst)" in guard, (
        "pick_kernel_for_layout's ONEDNN_SOA choice must be guarded by Q8_0 && the eligibility gate"
    )
    assert (
        "ggml_sycl_onednn_woq_q8_enabled()" not in guard
    ), "pick_kernel_for_layout's ONEDNN_SOA choice must not also require the WoQ-execute gate"
    # Qualified enum reference, not bare "ONEDNN_SOA": llama.cpp-pktr's env
    # var GGML_SYCL_Q8_ONEDNN_SOA also contains that substring, so a comment
    # naming the env var would otherwise double-count and false-fail this.
    assert (
        soa_case.count("ggml_sycl_mul_mat_kernel::ONEDNN_SOA") == 1
    ), "ONEDNN_SOA must be selected from exactly one branch of the SOA case"


def test_planned_layout_decided_once_and_gates_both_lookups():
    # llama.cpp-pktr: ggml_sycl_get_weight_layout_ptr does not verify that
    # what it returns matches the layout it was asked for, so a lookup's
    # own success/failure must never stand in for "the planner chose this
    # layout" -- in EITHER direction (this caused a real B50 regression,
    # `1, 2, 3, 4, 5,###############` on Mistral Q8_0 at default env, when
    # the planned-layout signal was read from get_effective_layout_mode
    # instead -- see the shared helper's own comment for why). The tensor's
    # actual materialized layout is decided ONCE, by the standalone helper
    # ggml_sycl_q8_0_dense_planned_layout, and used to gate both lookups.
    assert (
        ws_count(backend, HELPER_SIG) == 1
    ), "ggml_sycl_q8_0_dense_planned_layout must be defined exactly once"
    helper_body = function_body(backend, HELPER_SIG)
    assert (
        "get_effective_layout_mode(" not in helper_body
    ), (
        "the planned layout must NOT be read from get_effective_layout_mode "
        "(llama.cpp-pktr spec review round 2 regression source)"
    )
    assert "ggml_sycl_resolve(" not in helper_body, "the helper takes the caller's resolve, it does not resolve again"
    assert ws_in(helper_body, "loaded.on_device"), "the helper must require on_device before trusting .layout"
    op_body = function_body(backend, OP_SIG)
    assert op_body.count("ggml_sycl_resolve(src0, ctx.device)") == 1, "the op must resolve the Q8_0 weight once"
    call_pattern = re.compile(r"q8_0_dense_planned_layout\s*=\s*ggml_sycl_q8_0_dense_planned_layout\(q8_0_loaded\)")
    calls = list(call_pattern.finditer(op_body))
    assert len(calls) == 1, (
        f"ggml_sycl_op_mul_mat_sycl must assign q8_0_dense_planned_layout from the shared helper exactly once, "
        f"found {len(calls)}"
    )
    decl_idx = calls[0].start()
    soa_guard_idx = ws_find(op_body, "q8_0_dense_planned_layout == GGML_LAYOUT_SOA")
    coalesced_guard_idx = ws_find(op_body, "q8_0_dense_planned_layout == GGML_LAYOUT_COALESCED")
    assert 0 < decl_idx < soa_guard_idx, "the planned layout must be declared before the SOA lookup consults it"
    assert 0 < decl_idx < coalesced_guard_idx, "the planned layout must be declared before the COALESCED lookup consults it"
    # Neither lookup's guard may use the OTHER lookup's own pointer result as
    # a proxy for what the planner chose. Extract the FULL enclosing `if`
    # condition (not a single physical line -- a line wrap inside the
    # condition would otherwise truncate this check) via
    # enclosing_if_condition_text.
    soa_guard_text = enclosing_if_condition_text(op_body, soa_guard_idx)
    coalesced_guard_text = enclosing_if_condition_text(op_body, coalesced_guard_idx)
    assert soa_guard_text is not None, "no enclosing `if (...)` condition contains the SOA equality"
    assert coalesced_guard_text is not None, "no enclosing `if (...)` condition contains the COALESCED equality"
    assert (
        "q8_0_coalesced_ptr" not in soa_guard_text
    ), "the SOA lookup's guard must not reference q8_0_coalesced_ptr"
    assert "q8_0_soa_ptr" not in coalesced_guard_text, (
        "the COALESCED lookup's guard must not reference q8_0_soa_ptr -- a planned-SOA weight whose SOA lookup "
        "declined must not fall through to a COALESCED lookup"
    )


def test_q8_0_layout_lookups_all_gated_on_planned_layout():
    # Every COALESCED getter call (the f16 branch and the fp32 branch) sits behind the planned-layout equality, as
    # does the one SOA owner call. The SOA plane never comes from the getter: it answers for the padded buffer size,
    # which a set_tensor weight with few columns does not reach, and the arm then read SOA bytes as block records.
    # llama.cpp-pktr spec review round 3 finding 3: checking only that some enclosing `if`
    # CONTAINS the variable name is directionally blind -- a mutant gating
    # the fp32 lookup on `q8_0_dense_planned_layout != GGML_LAYOUT_SOA`
    # (wrong operator, wrong constant) passed the earlier form of this
    # test. Require the SPECIFIC equality each lookup needs: the target
    # layout it requests must equal the requested constant in an enclosing
    # condition, via `==` (not `!=`, `<`, or anything else).
    op_body = function_body(backend, OP_SIG)
    lookup_pattern = re.compile(r"ggml_sycl_get_weight_layout_ptr\(src0, ctx\.device, GGML_LAYOUT_(SOA|COALESCED)\)|"
        r"ggml_sycl_own_(soa)_plane\(")
    matches = list(lookup_pattern.finditer(op_body))
    assert len(matches) == 3, (
        f"expected exactly 3 Q8_0 layout lookups in ggml_sycl_op_mul_mat_sycl (the SOA owner, the f16-branch "
        f"COALESCED, the dkw0 fp32-branch COALESCED), found {len(matches)}"
    )
    assert [m.group(1) for m in matches] == [None, "COALESCED", "COALESCED"], "the getter must not serve SOA"
    for m in matches:
        requested_layout = m.group(1) or "SOA"
        conds = enclosing_if_conditions(op_body, 0, m.start())
        assert conds, f"lookup {m.group(0)!r} at offset {m.start()} has no enclosing `if` guard at all"
        required = f"q8_0_dense_planned_layout == GGML_LAYOUT_{requested_layout}"
        assert any(ws_in(c, required) for c in conds), (
            f"lookup {m.group(0)!r} at offset {m.start()} requests {requested_layout} but no enclosing `if` "
            f"contains the exact equality {required!r} (found {len(conds)} enclosing guard(s): {conds!r})"
        )


def test_single_gemm_call_site_consumes_the_soa_plane_and_declines_safely():
    assert backend.count("DnnlGemmWrapper::woq_gemm_q8_0(") == 1, "woq_gemm_q8_0 must be called from exactly one site"
    op_body = function_body(backend, OP_SIG)
    call = op_body.find("DnnlGemmWrapper::woq_gemm_q8_0(")
    assert call > 0, "the woq_gemm_q8_0 call must live in ggml_sycl_op_mul_mat_sycl"
    before = op_body[:call]
    # llama.cpp-pktr: the outer guard no longer requires the WoQ-execute env --
    # the SOA-plane lookup must run whenever the arm is reached (Q8_0,
    # planned SOA, row_diff > 0, contiguous), so the fallback dequant further
    # down this function can address q8_0_soa_ptr correctly regardless of
    # whether the WoQ int8-plane primitive itself is enabled.
    guard_idx = ws_rfind(
        before, "if (!used_woq && src0->type == GGML_TYPE_Q8_0 && q8_0_dense_planned_layout == GGML_LAYOUT_SOA &&"
    )
    assert guard_idx > 0, (
        "the arm must be guarded by `!used_woq && Q8_0 && q8_0_dense_planned_layout == GGML_LAYOUT_SOA && ...` "
        "(no WoQ-execute env in the outer guard)"
    )
    outer_guard_text = enclosing_if_condition_text(before, guard_idx + 5)
    assert outer_guard_text is not None, "the outer guard's own condition could not be extracted"
    assert (
        "ggml_sycl_onednn_woq_q8_enabled()" not in outer_guard_text
    ), "the WoQ-execute env must not gate the outer guard (only the decline reasoning may reference it)"
    arm = before[guard_idx:]
    owner_call = "ggml_sycl_own_soa_plane(src0, ctx.device, q8_0_loaded, &candidate)"
    assert ws_in(arm, owner_call), "the arm must take the SOA plane from the resolver's answer, with its owner"
    assert 'decline = "soa_plane_not_resident"' in arm, "a missing SOA plane must decline, not proceed"
    # The arm binds both stored planes and reads the activations through src1_ptr, so it has no use for the
    # oneDNN PP scratch: an op the planner keeps out of that scratch (the LM head) must not decline for it.
    assert "no_pp_scratch" not in backend, "an absent PP scratch must not decline the arm"
    assert "src0_pp_scratch" not in arm, "the arm must not read the PP scratch's weight buffer"
    # llama.cpp-pktr: with the WoQ-execute env off but a resident SOA plane,
    # the arm must decline with a reason that says so -- NOT
    # "soa_plane_not_resident" (the plane WAS found) and not silent success.
    # The env gates, and so the "woq_disabled" reason, come from the shared rule, asked only once the plane is in hand.
    rule_call = "decline = ggml_sycl_q8_0_woq_decline(src0->name, src0->ne, true);"
    assert ws_in(arm, rule_call), "the arm must ask the shared rule whether WoQ serves the weight"
    assert (
        0 < ws_find(arm, 'decline = "soa_plane_not_resident";') < ws_find(arm, rule_call)
    ), "decline reasons must be checked in order: plane residency, then the shared rule"
    # Structural invariant: the SOA plane is taken only for whole matrices (all of them, or one that src0_dd_i
    # names) and K-blocked, so a non-null q8_0_soa_ptr implies the fallback dequant's addressing is valid.
    assert ws_in(
        arm, "const bool one_matrix = row_low == 0 && row_diff == src0->ne[1] && q8_0_bytes_are_soa;"
    ), "one matrix is taken only from row 0, whole, and with src0_dd_i inside the plane"
    assert ws_in(arm, "if (!full_rows) { decline = \"partial_rows\";"), "the WoQ arm must decline less than all rows"
    guard = ws_find(arm, "if ((full_rows || one_matrix) && k_blocked) {")
    lookup = ws_find(arm, owner_call)
    assert 0 < guard < lookup, "the whole-matrix and K-blocked test must precede the SOA plane"
    writers = re.findall(r"\bq8_0_soa_ptr\s*=[^=]", op_body)
    assert len(writers) == 2, f"expected exactly the declaration + one guarded writer of q8_0_soa_ptr, found {len(writers)}"
    assert op_body.count("q8_0_soa_ptr = candidate;") == 1, "the guarded owner call must be the single writer"
    assert op_body.count("ggml_sycl_own_soa_plane(") == 1, "exactly one SOA owner call is allowed"
    # The d plane is stored in the [K/32][matrix_rows] order the primitive reads, so the arm stages nothing:
    # it binds the stored plane (the byte offset past the qs) of the one-matrix weight, and that binding is what
    # the execute consumes. The primitive is prepared (known good) ONCE and that same plan is what executes.
    ready = arm.find("DnnlGemmWrapper::woq_q8_0_prepare(")
    bind = ws_find(
        arm,
        "((const uint8_t *) q8_0_soa_ptr + ggml_sycl_q8_0_soa_scale_plane_offset_bytes(row_diff, blocks_per_row))",
    )
    assert bind > 0, "the arm must bind the stored scale plane in place: q8_0_soa_ptr + the plane's byte offset"
    assert bind < ready, "the stored scale plane must be bound before the primitive is prepared"
    assert ws_in(
        op_body[call : call + 160], "DnnlGemmWrapper::woq_gemm_q8_0(ctx, plan, src1_ptr, q8_0_soa_ptr, scales_kbn,"
    ), "the execute must read the scales from the bound stored plane"
    assert arm.count("DnnlGemmWrapper::woq_q8_0_prepare(") == 1, "the arm must prepare exactly once per dispatch"
    assert op_body[call:].startswith("DnnlGemmWrapper::woq_gemm_q8_0(ctx, plan,"), "the execute must consume the prepared plan"
    after = op_body[call:]
    # The decline path must dequantize from the SOA plane, and that branch must
    # be guarded by the pointer itself (an `if (false)`-style dead branch would
    # send the SOA plane to the AOS dispatcher).
    assert re.search(
        r"if \(q8_0_soa_ptr\) \{[^{}]*dequantize_row_q8_0_soa_kbn_to_fp16_rowmajor\(q8_0_soa_ptr", after
    ), "the SOA dequant fallback must be the body of `if (q8_0_soa_ptr) {`"
    assert ws_in(
        after, "static_cast<int>((src0_dd_i - q8_0_plane_begin) / src0->nb[2]);"
    ), "one matrix of a 3-D weight must be named by its offset in the plane"
    coalesced_guard_start = ws_find(after, "if (q8_0_dense_planned_layout == GGML_LAYOUT_COALESCED")
    assert coalesced_guard_start > 0, "the COALESCED lookup must be gated by the planned layout"
    coalesced_guard_text = enclosing_if_condition_text(after, coalesced_guard_start + 5)
    assert coalesced_guard_text is not None, "the COALESCED lookup's own condition could not be extracted"
    assert (
        "ggml_sycl_q8_0_onednn_coalesced_enabled()" in coalesced_guard_text
    ), "the COALESCED lookup must also still consult its own opt-out env"
    assert "q8_0_soa_ptr" not in coalesced_guard_text, (
        "the COALESCED lookup must not be gated by whether the SOA lookup declined -- not by whether the SOA "
        "lookup succeeded either"
    )


def test_q8_0_soa_bytes_never_reach_an_aos_converter():
    op_body = function_body(backend, OP_SIG)
    assert ws_count(op_body, "ggml_sycl_resolve(src0, ctx.device)") == 1, "one resolve answers for the loaded layout"
    # The three arms that convert from src0_dd_i: the f16 dequant, the oneMath dequant and the fp32 dequant. The two
    # f16 ones have no SOA kernel for what reaches them and refuse; the fp32 one reads the plane (llama.cpp-ppzd).
    aborts = [m.start() for m in ws_pattern("if (q8_0_bytes_are_soa) { abort_on_q8_0_soa(); }").finditer(op_body)]
    assert len(aborts) == 2, f"each f16 AOS arm must refuse SOA bytes, found {len(aborts)} guards"
    converters = [m.start() for m in re.finditer(r"ggml_get_to_fp(?:16|32)_sycl(?:_for_layout)?\(src0->type", op_body)]
    assert len(converters) == 3, f"expected the three AOS converter lookups, found {len(converters)}"
    assert 0 < converters[0] - aborts[0] < 600, "the first guard is not beside its converter"
    assert aborts[1] > converters[1], "the oneMath guard is not beside its converter"
    soa_reads = [
        m.start()
        for m in ws_pattern("} else if (q8_0_bytes_are_soa) { ggml_sycl_dequant_q8_0_soa_to_f32(").finditer(op_body)
    ]
    assert len(soa_reads) == 1, f"the fp32 arm must read the SOA plane, found {len(soa_reads)} branches"
    assert 0 < converters[2] - soa_reads[0] < 600, "the fp32 SOA branch is not beside the AOS converter"
    assert ws_count(op_body, "hold_q8_0_soa_plane();") == 2, "the oneDNN and the dequant reads must both hold the plane"


def test_q8_0_soa_fp32_read_holds_the_plane_and_runs_the_header_kernel():
    body = function_body(backend, "static void ggml_sycl_dequant_q8_0_soa_to_f32(")
    assert_statements(
        body,
        [
            "ggml_sycl::mem_handle plane_owner = ggml_sycl_own_soa_plane(src0, ctx.device, loaded, &plane);",
            "ggml_sycl::retain_handles_until_event({ std::move(plane_owner) }, std::move(plane_read_done));",
        ],
        "the fp32 SOA read holds the plane's owner until the kernel's reads complete",
    )
    assert ws_count(body, "ggml_sycl_q8_0_soa_kbn_rows_to_f32(") == 1, "the kernel the host test runs"
    assert ws_count(body, "ggml_sycl_chain_ready_event_if_needed(") == 1, "the plane's upload is waited for"


def squash(text):
    """The code alone: line comments dropped, then every whitespace character. A whole statement compared this way
    survives a re-wrap, and neither a comment nor a fragment of a changed statement satisfies it."""
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", text))


def assert_statements(body, statements, what):
    for statement in statements:
        assert squash(statement) in squash(body), f"{what} must contain the whole statement {statement!r}"


GETTER_SIG = ("void * ggml_sycl_get_weight_layout_ptr(const ggml_tensor * tensor, int device, layout_mode target, "
              "bool prefer_host)")


def own_range_record_violations(body):
    """llama.cpp-ppzd: a weight reordered in its own range records ggml_nbytes, without the row pad a separate copy
    carries, so the getter must ask such a record for the tensor's bytes, and must name one it finds too short."""
    code = squash(body)
    return [
        what
        for statement, what in (
            ("const bool own_range_soa = resolved == GGML_LAYOUT_SOA && extra->layout.data_ptr == tensor->data && "
             "src_ptr == tensor->data;", "an own-range record is the tensor's bytes, read where they are"),
            ("const size_t need_size = own_range_soa ? src_size : dst_size;", "an own-range record needs no row pad"),
            ("if (extra->layout.size >= need_size) {", "the record is measured against the size it needs"),
            ("ggml_sycl_warn_short_layout_record(tensor, resolved, extra->layout.size, need_size);",
             "a record too short to use is named"),
        )
        if squash(statement) not in code
    ]


def test_q8_0_soa_record_in_the_tensors_own_range_needs_no_row_pad():
    body = function_body(backend, GETTER_SIG)
    assert own_range_record_violations(body) == []
    for old, new in (
        ("extra->layout.size >= need_size", "extra->layout.size >= dst_size"),
        ("own_range_soa ? src_size : dst_size", "dst_size"),
        ("ggml_sycl_warn_short_layout_record(tensor, resolved, extra->layout.size, need_size);", ""),
    ):
        assert old in body, f"mutation target missing: {old!r}"
        assert own_range_record_violations(body.replace(old, new, 1)), f"not caught: {old!r} -> {new!r}"


def mmq_batch_violations(text):
    """llama.cpp-ppzd: a Q8_0 product with an accumulator precision keeps MMQ above the batch limit, since the arm
    that is faster there is closed to it; the router and the legacy op ask one rule."""
    code = squash(text)
    found = [
        what
        for statement, what in (
            ("const bool q8_0_precision = src0->type == GGML_TYPE_Q8_0 && dst && dst->op_params[0] != "
             "GGML_PREC_UNDEFINED;", "the exception is Q8_0 with a precision"),
            ("return q8_0_precision || src1->ne[1] <= MMQ_MAX_BATCH_SIZE;", "the limit holds for every other product"),
            ("use_mmq = use_mmq && ggml_sycl_mmq_batch_admitted(src0, src1, dst);", "the router asks the rule"),
            ("use_mul_mat_q = use_mul_mat_q && ggml_sycl_mmq_batch_admitted(src0, src1, dst);",
             "the legacy op asks the rule"),
        )
        if squash(statement) not in code
    ]
    if code.count(squash("<= MMQ_MAX_BATCH_SIZE")) != 1:
        found.append("the batch limit is stated in one place")
    return found


def test_q8_0_precision_products_keep_mmq_above_the_batch_limit():
    assert mmq_batch_violations(backend) == []
    for old, new in (
        ("return q8_0_precision || src1->ne[1] <= MMQ_MAX_BATCH_SIZE;", "return src1->ne[1] <= MMQ_MAX_BATCH_SIZE;"),
        ("use_mmq && ggml_sycl_mmq_batch_admitted(src0, src1, dst)",
         "use_mmq && (src1->ne[1] <= MMQ_MAX_BATCH_SIZE)"),
        ("use_mul_mat_q && ggml_sycl_mmq_batch_admitted(src0, src1, dst)",
         "use_mul_mat_q && (src1->ne[1] <= MMQ_MAX_BATCH_SIZE)"),
    ):
        assert backend.count(old) == 1, f"mutation target not unique: {old!r}"
        assert mmq_batch_violations(backend.replace(old, new, 1)), f"not caught: {old!r} -> {new!r}"


def test_planner_walk_and_dispatch_share_one_served_rule():
    assert_statements(
        function_body(backend, RULE_SIG),
        (
            "facts.build_has_arm = GGML_SYCL_DEQUANT_F16_ARM != 0;",
            "facts.soa_route_enabled = ggml_sycl_q8_0_onednn_soa_enabled();",
            "facts.woq_enabled = ggml_sycl_onednn_woq_q8_enabled();",
            "facts.layout_soa = layout_soa;",
            "facts.is_expert = role != ggml_sycl::expert_tensor_role::UNKNOWN;",
            "facts.k = ne[0]; facts.ne2 = ne[2]; facts.ne3 = ne[3];",
            "return ggml_sycl::zone_q8_0_woq_decline(facts);",
        ),
        "the shared rule",
    )


def test_planner_asks_the_rule_with_the_layout_it_plans():
    assert_statements(
        function_body(planner, ADAPTER_SIG),
        (
            "const bool override_other = "
            "ggml_sycl_layout_override_active(override_layout) && override_layout != GGML_LAYOUT_SOA;",
            "const bool planned_soa = ggml_sycl_reorder_enabled() && !override_other && "
            "planner_default_device_layout(item, infer_tensor_usage(item.name.c_str()), -1) == GGML_LAYOUT_SOA;",
            # The weight copy only when the rule declines; the activations either way.
            "if (ggml_sycl_q8_0_woq_decline(item.name.c_str(), item.ne, planned_soa) != nullptr) { "
            "desc.dequant_f16_weight_bytes = weight_bytes; } "
            "desc.dequant_f16_src1_bytes_per_token = src1_bytes;",
        ),
        "the planner",
    )


def test_walk_asks_for_what_the_dispatch_will_do():
    serves = function_body(backend, SERVES_NODE_SIG)
    assert_statements(
        serves,
        (
            "if (src0->view_src && ggml_nbytes(src0) != ggml_nbytes(src0->view_src)) { return false; }",
            "if (ggml_sycl_q8_0_dense_planned_layout(ggml_sycl_resolve(src0, ctx.device)) != GGML_LAYOUT_SOA || "
            "ggml_sycl_q8_0_woq_decline(src0->name, src0->ne, true) != nullptr) { return false; }",
            "const int64_t ldc = d == ctx.device ? node->ne[0] : src0->ne[1];",
            "const queue_ptr q = ctx.stream(d, 0); "
            "const DnnlGemmWrapper::woq_q8_0_plan plan = DnnlGemmWrapper::woq_q8_0_prepare( "
            "ctx, static_cast<int>(src1->ne[1]), static_cast<int>(src0->ne[1]), static_cast<int>(src1->ne[0]), q, ldc);",
            "served = plan.ready && (plan.prim->scratchpad_size == 0 || "
            "ctx.get_scratchpad_mem(plan.prim->scratchpad_md, ctx.engine_dnnl(q), q).get(true) != nullptr);",
            "src0->name, e.what()); } ctx.woq_served_this_graph.emplace(ask, served); return served;",
        ),
        "the walk's question",
    )
    # An added early return would pass every statement above.
    assert len(re.findall(r"\breturn\b", re.sub(r"//[^\n]*", "", serves))) == 4, "the walk's question has four returns"
    assert "ggml_sycl_scratchpad_declined" not in re.sub(r"//[^\n]*", "", serves), (
        "the walk must not consume the scratchpad seam's count of the dispatch's calls"
    )
    walk = function_body(backend, WALK_SIG)
    assert_statements(
        walk,
        (
            "const bool woq_serves = legacy_draws && !unified_draws && src0->type == GGML_TYPE_Q8_0 && "
            "ggml_sycl_q8_0_woq_serves_node(ctx, node, d);",
            "if (!woq_serves && src0_bytes > demand[d].src0_bytes) {",
            "if (src1_bytes > demand[d].src1_bytes) {",
        ),
        "the graph-entry walk",
    )


def test_a_declined_woq_shape_is_remembered():
    assert_statements(
        function_body(gemm, PREPARE_SIG),
        (
            "if (cache.creation_failed(key, eng)) { return plan; }",
            "auto cached = cache.get_or_create(\"woq_q8_0\", key, eng, a_md, b_md, c_md, attr);",
            "plan.prim = std::move(cached);",
        ),
        "woq_q8_0_prepare",
    )
    # The cache remembers, and only a shape that cannot be built: by the failure's status, or by a runtime_error that
    # repeats (llama.cpp-3rgf). No caller can write the memo, so none can keep a passing failure.
    assert_statements(
        function_body(gemm, CREATE_SIG),
        (
            "state.runtime_errors = e.status == dnnl_runtime_error ? state.runtime_errors + 1 : 0;",
            "const bool remember = ggml_sycl_dnnl_status_is_unbuildable(e.status) || "
            "state.runtime_errors >= max_runtime_errors_in_row;",
            "if (remember) { std::vector<dnnl::engine> & engines = failed_[key];",
            "engines.push_back(eng);",
        ),
        "the cache's failed creation",
    )
    assert gemm.count("failed_[") == 1, "the memo must have one writer"
    for writer in ("failed_.emplace", "failed_.try_emplace", "failed_.insert"):
        assert writer not in gemm, f"the memo must have one writer, not also {writer}"
    assert "note_creation_failed" not in gemm, "a caller must not be able to write the memo"


def test_few_rows_ask_one_rule_before_mmvq():
    # llama.cpp-jn7l: MMVQ reads every weight once per row of the product, so a product of 2 to 8 rows the WoQ int8 arm
    # serves leaves it. The router's walk, pick_kernel_for_layout and the RMSNorm fusion ask one function, which asks
    # the route record (dense-route.hpp): the rule in zone-sizing.hpp on the gathered facts and, last, the walk's own
    # served question. Unserved products keep MMVQ: the f16
    # dequant behind ONEDNN_SOA is not a path for them.
    assert ws_count(backend, ROWS_SIG) == 1, "ggml_sycl_q8_0_woq_takes_rows must be defined exactly once"
    assert_statements(
        function_body(backend, ROWS_SIG),
        (
            "ggml_sycl_dense_route_facts facts = "
            "ggml_sycl_dense_facts(GGML_SYCL_DENSE_ROUTE_WOQ_ROWS, ctx, src0, src1, dst);",
            "facts.kernel_forced = facts.kernel_forced && !even_if_forced;",
            "return ggml_sycl_dense_route_accepts(GGML_SYCL_DENSE_ROUTE_WOQ_ROWS, facts, "
            "ggml_sycl_dense_probe{ ctx, src0, src1, dst, device, nullptr });",
        ),
        "the few-rows question",
    )
    # A forced kernel wins over the rule in the router; the fusion's GEMM is not that kernel, so it alone ignores it.
    past_forced = re.findall(r"ggml_sycl_q8_0_woq_takes_rows\([^;{]*, true\)", backend)
    assert len(past_forced) == 1, "one caller asks past a forced kernel: the fusion, pinned below"
    assert_statements(
        function_body(backend, FACTS_SIG),
        (
            "f.rows = src1->ne[1];",
            "f.wtype = src0->type;",
            "f.atype = src1->type;",
            "f.contiguous_weight = ggml_is_contiguous(src0);",
            "f.whole_weight = !src0->buffer || "
            "(!ggml_backend_buffer_is_sycl_split(src0->buffer) && !ggml_backend_buffer_is_sycl_tp(src0->buffer));",
            "f.default_precision = dst && ggml_get_op_params_i32(dst, 0) == GGML_PREC_UNDEFINED;",
            "f.dense_mul_mat = dst && dst->op == GGML_OP_MUL_MAT && dst->src[0] == src0;",
            "f.recordable_graph = ctx && ctx->graph_may_be_recorded;",
        ),
        "the facts of a product",
    )
    assert_statements(
        function_body(backend, PROBE_SIG),
        ("return ctx && ggml_sycl_q8_0_woq_serves_node(*ctx, dst, device);",),
        "the served question of the few-rows route",
    )
    assert dense_route.count("ggml_sycl::zone_q8_0_woq_takes_rows(") == 1, "the record asks the rule once"
    assert "zone_q8_0_woq_takes_rows(" not in backend, "the backend asks the record, not the rule"
    assert_statements(
        function_body(backend, SELECT_SIG),
        (
            "if (use_mmvq_adj && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && "
            "ggml_sycl_q8_0_woq_takes_rows(ctx, src0, src1, dst, device)) { use_mmvq_adj = false; }",
        ),
        "the router's priority walk",
    )
    assert_statements(
        function_body(backend, PICK_SIG),
        (
            "} else if (batch <= MMVQ_MAX_BATCH_SIZE && "
            "!ggml_sycl_q8_0_woq_takes_rows(&ctx_, src0, src1, dst, ctx_.device)) { "
            "layout_kernel = ggml_sycl_mul_mat_kernel::MMVQ_SOA;",
        ),
        "pick_kernel_for_layout's SOA case",
    )
    assert_statements(
        function_body(backend, FUSION_SIG),
        (
            "if (ggml_sycl_q8_0_woq_takes_rows(ctx, mulmat->src[0], mulmat->src[1], mulmat, device, true)) { "
            "return false; }",
        ),
        "the RMSNorm->MUL_MAT fusion",
    )


def test_no_per_call_scale_staging_exists():
    # The old block-order [row][K/32] plane bound directly was accepted-but-garbage (probe V5), which is why a
    # per-call transpose into PP scratch existed. The stored plane is now [K/32][matrix_rows], so the transpose
    # and its profiler row must not come back, in the backend or in convert.
    convert_dir = ROOT / "ggml/src/ggml-sycl"
    for name, text in (
        ("ggml-sycl.cpp", backend),
        ("convert.cpp", (convert_dir / "convert.cpp").read_text()),
        ("convert.hpp", (convert_dir / "convert.hpp").read_text()),
    ):
        assert "q8_0_soa_scale_plane_to_kbn_sycl" not in text, f"{name}: the per-call scale transpose must stay deleted"
        assert "onednn_woq_q8.stage_scales" not in text, f"{name}: the transpose's profiler row must stay deleted"


if __name__ == "__main__":
    import sys

    failures = 0
    for fn_name, fn in sorted(list(globals().items())):
        if fn_name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {fn_name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {fn_name}: {exc}")
    if failures:
        print(f"{failures} test(s) failed")
        sys.exit(1)
    print("all tests passed")

#!/usr/bin/env python3
"""Source gate: an op that meets a source no recorded kernel can read makes a whole-graph recording run directly.

While a command graph records, an op whose source is host memory with no staged device copy cannot record a kernel
that reads it: bin-broadcast's raw host staging needs a blocking copy, and ggml_sycl_graph_input_recordable_ptr has no
raw host staging of its own. Both throw, before the op submits its own kernel; resolving the op's sources may already
have staged the source it throws for or another of them (graph-unrecordable-error.hpp). The segment, keyed-slot,
block-graphlet and MoE descriptor recorders catch any std::exception and fall back each in its own way, and a dense
block range recording lets it fail the graph (graph-unrecordable-error.hpp lists each). The two whole-graph recorders
(the first recording of a decode graph and the legacy re-record) caught only sycl::exception, so the throw reached
graph_compute's std::exception handler and every decode returned GGML_STATUS_FAILED. Qwen3-14B Q4_0 on the B70 failed
this way: a CPU split's host output fed a SYCL ADD.

This gate pins the fix, which needs a GPU to run and so is pinned here by its source:
  - the two throw sites throw ggml_sycl_graph_unrecordable_error, a SYCL-free std::runtime_error that is neither
    ggml_sycl_fallback_error (which must still reach graph_compute's handler) nor sycl::exception, and whose message
    names the op and the source tensor;
  - bin-broadcast throws ahead of three bounds in its raw host staging: the weight branch (the `if` on
    ggml_sycl_tensor_is_weight), so a source that is not a weight cannot pass the throw on its way to the staging
    allocation and the blocking copy; the weight cache stage; and the staging allocation, so a failing recording takes
    no staging block from that code and a failed allocation cannot return the host pointer into the recording;
  - both whole-graph recorders catch it next to sycl::exception and give both one shared failure body, which runs
    the graph directly (compute_impl_unlocked); neither widens its catch to std::exception or `...`;
  - the first-recording body turns graphs off for the context and logs at WARN with the exception's message;
  - both whole-graph recorders end the recording when an exception leaves the node loop, before the recorder scope
    puts the recording state back, so the direct run submits to the device and not into the abandoned graph. The
    guard is the one file-scope recording_end_guard the keyed segment recorder already used, and it cannot be copied,
    since a copy would end the recording twice.

It also pins that the keyed segment recorder keeps the nodes of a fused Qwen4 recurrent-layer stage that declines
(llama.cpp-p1ia): the planner leaves every such stage in its segments, and the recording loop dispatches the node
itself when the stage consumes nothing.

Every claim is checked against the tree, and a fixed table of mutants (each a one-place edit of the tree's text, or one
move) must each be rejected by the claim it targets, on every run; where a row names a problem, that claim must report
exactly that one.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# sycl_gate sits beside this file; appended rather than prepended, so a file in tests/ never shadows a standard module.
sys.path.append(str(Path(__file__).resolve().parent))
from sycl_gate import finish, gate, match_close, read, views  # noqa: E402

SYCL_REL = "ggml/src/ggml-sycl/ggml-sycl.cpp"
BINBCAST_REL = "ggml/src/ggml-sycl/binbcast.cpp"
STAGED_REL = "ggml/src/ggml-sycl/graph-input-staged.hpp"
ERROR_REL = "ggml/src/ggml-sycl/graph-unrecordable-error.hpp"
FALLBACK_REL = "ggml/src/ggml-sycl/fallback-error.hpp"
COMMON_REL = "ggml/src/ggml-sycl/common.hpp"

ERROR_TYPE = "ggml_sycl_graph_unrecordable_error"
FIRST_ANCHOR = "full_record_attempts.fetch_add("
REREC_ANCHOR = "rerecord_attempts.fetch_add("
FIRST_WARN = 'GGML_LOG_WARN("[SYCL-GRAPH] recording failed, disabling graphs: %s\\n", what);'
REREC_ERROR = 'GGML_LOG_ERROR("[SYCL-GRAPH] re-record+re-finalize failed: %s, falling back\\n", what);'
# A copy of the guard would end the recording twice.
GUARD_NO_COPY = (
    "recording_end_guard(const recording_end_guard &) = delete;",
    "recording_end_guard & operator=(const recording_end_guard &) = delete;",
)
GUARD_COPYABLE = "recording_end_guard must delete its copy constructor and copy assignment"
BINBCAST_THROW_LATE = ("the recording throw must come before the weight branch, the weight cache stage and the staging "
                       "allocation")


def ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def block_at(code: str, bare: str, open_at: int) -> str:
    close = match_close(bare, open_at)
    assert close > open_at, "unbalanced block at offset %d" % open_at
    return code[open_at:close + 1]


def whole_graph_site(code: str, bare: str, anchor: str):
    """The recording try of the whole-graph branch that starts at `anchor`: (pre, try_body, catches).

    `pre` is the text from the anchor to the try, where the shared failure body is declared. The try is the one whose
    block holds model_sycl_graph.begin_recording(; a guard's destructor try between the anchor and it is skipped.
    `catches` lists (declaration, handler body) in order, whitespace-canonical."""
    start = code.find(anchor)
    assert start >= 0, "missing anchor %r" % anchor
    begin = code.find("model_sycl_graph.begin_recording(", start)
    assert begin >= 0, "no model_sycl_graph.begin_recording( after %r" % anchor
    chosen = None
    for m in re.finditer(r"\btry\s*\{", bare[start:begin]):
        open_at = start + m.end() - 1
        if match_close(bare, open_at) > begin:
            chosen = (start + m.start(), open_at)
    assert chosen is not None, "no try around the recording after %r" % anchor
    try_at, open_at = chosen
    close = match_close(bare, open_at)
    try_body = code[open_at:close + 1]
    catches = []
    pos = close + 1
    while True:
        m = re.compile(r"\s*catch\s*\(").match(bare, pos)
        if not m:
            break
        paren = m.end() - 1
        paren_close = match_close(bare, paren)
        decl = ws(code[paren + 1:paren_close])
        brace = bare.index("{", paren_close)
        handler = block_at(code, bare, brace)
        catches.append((decl, ws(handler)))
        pos = brace + len(handler)
    return code[start:try_at], try_body, catches


def failure_body(pre: str, pre_bare: str) -> tuple:
    """The shared failure body declared before the try: (name, body), whitespace-canonical, or ("", "")."""
    m = re.search(r"auto\s+(\w+)\s*=\s*\[&\]\s*\(\s*const\s+char\s*\*\s*what\s*\)\s*\{", pre_bare)
    if not m:
        return "", ""
    return m.group(1), ws(block_at(pre, pre_bare, m.end() - 1))


def site_problems(texts: dict, anchor: str, first: bool) -> list:
    raw = texts[SYCL_REL]
    code, bare = views(raw)
    pre, try_body, catches = whole_graph_site(code, bare, anchor)
    start = code.find(anchor)
    name, lam = failure_body(pre, bare[start:start + len(pre)])
    problems = []
    decls = [d for d, _ in catches]
    if "const sycl::exception & exc" not in decls:
        problems.append("no sycl::exception handler (catches: %s)" % decls)
    if "const %s & exc" % ERROR_TYPE not in decls:
        problems.append("no %s handler (catches: %s)" % (ERROR_TYPE, decls))
    for d in decls:
        if d == "..." or re.search(r"\bstd::exception\b", d) or re.fullmatch(r"(const\s+)?exception\s*&?.*", d):
            problems.append("a widened handler: catch (%s)" % d)
    if not name:
        problems.append("no shared failure body `auto <name> = [&](const char * what) {` before the try")
        return problems
    for d, h in catches:
        if d in ("const sycl::exception & exc", "const %s & exc" % ERROR_TYPE):
            if "%s(exc.what());" % name not in h:
                problems.append("catch (%s) does not run the shared failure body %s(exc.what())" % (d, name))
            if first and "return GGML_STATUS_SUCCESS;" not in h:
                problems.append("catch (%s) does not return GGML_STATUS_SUCCESS after the direct run" % d)
    if "compute_impl_unlocked();" not in lam:
        problems.append("the shared failure body does not run the graph directly (compute_impl_unlocked)")
    if first:
        for token in ("sycl_ctx->graphs_disabled = true;", FIRST_WARN,
                      'sycl_exec_graph_clear_active(sycl_ctx, "recording-failed");', "record_completion(false);"):
            if ws(token) not in lam:
                problems.append("the first-recording failure body lost %s" % token)
    else:
        for token in (REREC_ERROR, 'sycl_exec_graph_clear_active(sycl_ctx, "rerecord-failed");'):
            if ws(token) not in lam:
                problems.append("the re-record failure body lost %s" % token)
    # The recording ends on unwind before the recorder scope puts the state back: the guard is declared after the
    # scope, opened right after begin_recording and closed right before end_recording.
    t = ws(try_body)
    g = re.search(r"recording_end_guard (\w+)\{ ?model_sycl_graph ?\};", t)
    if not g:
        problems.append("the recording try declares no recording_end_guard over model_sycl_graph")
    else:
        var = g.group(1)
        rec = t.find("ggml_sycl_graph_recorder recorder(")
        if rec < 0 or rec > g.start():
            problems.append("recording_end_guard must be declared after the recorder scope (it ends first)")
        if not re.search(r"model_sycl_graph\.begin_recording\([^;]*\); %s\.open = true;" % var, t):
            problems.append("%s.open = true; must follow model_sycl_graph.begin_recording directly" % var)
        if not re.search(r"%s\.open = false; model_sycl_graph\.end_recording\(\);" % var, t):
            problems.append("%s.open = false; must precede model_sycl_graph.end_recording(); directly" % var)
    return problems


def guard_problems(texts: dict) -> list:
    code, bare = views(texts[SYCL_REL])
    problems = []
    defs = [m.start() for m in re.finditer(r"\bstruct\s+recording_end_guard\s*\{", bare)]
    if len(defs) != 1:
        return ["recording_end_guard must be defined exactly once (found %d)" % len(defs)]
    slot = code.find("static void moe_graph_record_segment_slot(")
    if slot >= 0 and defs[0] > slot:
        problems.append("recording_end_guard must sit at file scope, ahead of its users, not inside one recorder")
    body = ws(block_at(code, bare, bare.index("{", defs[0])))
    if not re.search(r"~recording_end_guard\(\) \{ if \(open\) \{ try \{ graph\.end_recording\(\); \}", body):
        problems.append("recording_end_guard's destructor must end the recording when it is open")
    if any(decl not in body for decl in GUARD_NO_COPY):
        problems.append(GUARD_COPYABLE)
    if "recording_end_guard end_guard{ seg_graph };" not in ws(code):
        problems.append("the keyed segment recorder no longer uses recording_end_guard")
    return problems


def type_problems(texts: dict) -> list:
    err = texts[ERROR_REL]
    code = ws(views(err)[0])
    problems = []
    if "class %s final : public std::runtime_error {" % ERROR_TYPE not in code:
        problems.append("%s must be a final class derived from std::runtime_error, in %s" % (ERROR_TYPE, ERROR_REL))
    if re.search(r"#\s*include\s*<sycl|\bsycl::", code):
        problems.append("%s must stay SYCL-free" % ERROR_REL)
    if "ggml_sycl_fallback_error" in code:
        problems.append("%s must not be, or derive from, ggml_sycl_fallback_error" % ERROR_TYPE)
    fallback = ws(views(texts[FALLBACK_REL])[0])
    if "class ggml_sycl_fallback_error final : public std::exception {" not in fallback:
        problems.append("ggml_sycl_fallback_error must still derive from std::exception alone")
    if '#include "graph-unrecordable-error.hpp"' not in texts[COMMON_REL]:
        problems.append("common.hpp must include graph-unrecordable-error.hpp")
    return problems


def binbcast_problems(texts: dict) -> list:
    code, bare = views(texts[BINBCAST_REL])
    start = code.find("auto stage_raw_host_source = [&]")
    if start < 0:
        return ["binbcast.cpp no longer has stage_raw_host_source"]
    lam = ws(block_at(code, bare, bare.index("{", bare.index("->", start))))
    problems = []
    if "throw std::runtime_error" in lam:
        problems.append("stage_raw_host_source still throws std::runtime_error")
    # Either spelling of the recording test: ggml_sycl_graph_recording_this_thread() returns the same thread_local flag.
    # A trace may come ahead of the throw.
    m = re.search(r"if \((?:g_ggml_sycl_graph_recording|ggml_sycl_graph_recording_this_thread\(\))\) \{ "
                  r"(?:ggml_sycl_binbcast_tracef\([^;]*\); )?throw %s\(([^;]*)\); \}" % ERROR_TYPE, lam)
    if not m:
        problems.append("stage_raw_host_source must throw %s under its recording test" % ERROR_TYPE)
    else:
        if "ggml_op_name(dst->op)" not in m.group(1) or "tensor->name" not in m.group(1):
            problems.append("the recording throw's message must name the op and the source tensor")
        if lam.find(".wait();", m.end()) < 0:
            problems.append("the recording throw must come before the direct path's staging copy wait")
        # Ahead of the weight branch, so a source that is not a weight cannot pass the throw on its way to the staging
        # allocation and the blocking copy; and ahead of the weight cache stage and the staging allocation, so a failing
        # recording takes no staging block from this lambda and a failed allocation cannot return the host pointer
        # into the recording.
        bounds = [lam.find(text) for text in ("if (ggml_sycl_tensor_is_weight(tensor)",
                                              "unified_cache_direct_stage_weight(", "unified_allocate(")]
        if min(bounds) < 0 or m.start() > min(bounds):
            problems.append(BINBCAST_THROW_LATE)
    return problems


def staged_problems(texts: dict) -> list:
    code = ws(views(texts[STAGED_REL])[0])
    problems = []
    if "throw std::runtime_error" in code:
        problems.append("graph-input-staged.hpp still throws std::runtime_error")
    if not re.search(r"throw %s\(std::string\(op_name\) \+" % ERROR_TYPE, code):
        problems.append("ggml_sycl_graph_input_recordable_ptr must throw %s naming the op" % ERROR_TYPE)
    return problems


def function_body(code: str, bare: str, signature: str) -> str:
    start = code.find(signature)
    assert start >= 0, "no %s" % signature
    params_end = match_close(bare, bare.index("(", start))
    return ws(block_at(code, bare, bare.index("{", params_end)))


def keyed_stage_problems(texts: dict) -> list:
    code, bare = views(texts[SYCL_REL])
    problems = []
    planner = function_body(code, bare, "static std::vector<moe_graph_keyed_item> moe_graph_keyed_plan(")
    if "qwen4_gdn" in planner or "qwen4_decode_gdn" in planner:
        problems.append("the keyed planner must leave every recurrent-layer stage in its segments")
    helper = function_body(code, bare, "static bool moe_graph_dispatch_qwen4_block(")
    if "if (consumed == 0) { return false; }" not in helper:
        problems.append("moe_graph_dispatch_qwen4_block must return false when no stage consumed a node")
    recorder = function_body(code, bare, "static void moe_graph_record_segment_slot(")
    if ("if (!moe_graph_dispatch_qwen4_block(sycl_ctx, cgraph, i, item.end)) { "
            "moe_graph_dispatch_direct_node(sycl_ctx, cgraph->nodes[i]); }") not in recorder:
        problems.append("the keyed recording loop must dispatch a node that no fused stage took")
    return problems


CLAIMS = (
    ("the unrecordable error is its own SYCL-free std::runtime_error, apart from the fallback error", type_problems),
    ("bin-broadcast's recording throw raises the unrecordable error naming the op and source", binbcast_problems),
    ("the recordable-pointer helper raises the unrecordable error", staged_problems),
    ("the first whole-graph recording runs the graph directly on the unrecordable error",
     lambda t: site_problems(t, FIRST_ANCHOR, True)),
    ("the whole-graph re-record runs the graph directly on the unrecordable error",
     lambda t: site_problems(t, REREC_ANCHOR, False)),
    ("one file-scope recording_end_guard ends a recording an exception leaves open", guard_problems),
    ("a fused recurrent-layer stage that declines keeps its recorded segments", keyed_stage_problems),
)


def load() -> dict:
    return {rel: read(rel) for rel in (SYCL_REL, BINBCAST_REL, STAGED_REL, ERROR_REL, FALLBACK_REL, COMMON_REL)}


def replace_once(texts: dict, rel: str, old: str, new: str) -> dict:
    assert texts[rel].count(old) >= 1, "mutant precondition: %r is not in %s" % (old, rel)
    out = dict(texts)
    out[rel] = texts[rel].replace(old, new, 1)
    return out


def replace_after(texts: dict, anchor: str, old: str, new: str, before: str = "") -> dict:
    """The tree with the first `old` after `anchor` replaced; it must lie before `before` when that is given."""
    raw = texts[SYCL_REL]
    start = raw.index(anchor)
    at = raw.index(old, start)
    if before:
        assert at < raw.index(before, start), "mutant precondition: %r is not between %r and %r" % (old, anchor, before)
    out = dict(texts)
    out[SYCL_REL] = raw[:at] + new + raw[at + len(old):]
    return out


def replace_in_first_site(texts: dict, old: str, new: str) -> dict:
    return replace_after(texts, FIRST_ANCHOR, old, new)


def replace_in_rerec_site(texts: dict, old: str, new: str) -> dict:
    # The re-record branch precedes the first-recording branch in the file.
    return replace_after(texts, REREC_ANCHOR, old, new, before=FIRST_ANCHOR)


UNRECORDABLE_CATCH = "catch (const %s & exc) {" % ERROR_TYPE
SLOT_GUARD_COMMENT = ("            // A throw mid-recording ends the recording before the recorder puts the state "
                      "back.\n")
BINBCAST_THROW = "            throw %s(" % ERROR_TYPE
BINBCAST_THROW_END = '"graph-recordable");\n'
BINBCAST_COPY = "        ggml_sycl_graph_safe_memcpy(*main_stream, staged_result.ptr, source_ptr, span_bytes).wait();\n"


def binbcast_throw_moved_back(texts: dict) -> dict:
    """The tree with bin-broadcast's recording throw moved back behind the staging allocation, under its old test."""
    raw = texts[BINBCAST_REL]
    start = raw.index(BINBCAST_THROW)
    end = raw.index(BINBCAST_THROW_END, start) + len(BINBCAST_THROW_END)
    assert raw.count(BINBCAST_COPY) == 1, "mutant precondition: one staging copy in %s" % BINBCAST_REL
    rest = raw[:start] + raw[end:]
    out = dict(texts)
    out[BINBCAST_REL] = rest.replace(
        BINBCAST_COPY, "        if (g_ggml_sycl_graph_recording) {\n" + raw[start:end] + "        }\n" + BINBCAST_COPY)
    return out


BINBCAST_RECORDING_TEST = "        if (ggml_sycl_graph_recording_this_thread()) {\n"
BINBCAST_BLOCK_CLOSE = "        }\n"
BINBCAST_WEIGHT_KEY = ("            ggml_sycl_cache_id cache_key = ggml_backend_sycl_get_weight_cache_key(tensor, "
                       "device);\n")


def binbcast_throw_moved_into_weight_branch(texts: dict) -> dict:
    """The tree with bin-broadcast's whole recording block moved inside the weight branch, just before cache_key: a
    source that is not a weight then misses while recording and reaches the staging allocation and the blocking copy."""
    raw = texts[BINBCAST_REL]
    start = raw.index(BINBCAST_RECORDING_TEST)
    end = raw.index(BINBCAST_THROW_END, start) + len(BINBCAST_THROW_END)
    assert raw.startswith(BINBCAST_BLOCK_CLOSE, end), "mutant precondition: the recording block ends after its throw"
    end += len(BINBCAST_BLOCK_CLOSE)
    rest = raw[:start] + raw[end:]
    assert rest.count(BINBCAST_WEIGHT_KEY) == 1, "mutant precondition: one weight cache key in %s" % BINBCAST_REL
    moved = "".join("    " + line if line.strip() else line for line in raw[start:end].splitlines(True))
    out = dict(texts)
    out[BINBCAST_REL] = rest.replace(BINBCAST_WEIGHT_KEY, moved + BINBCAST_WEIGHT_KEY)
    return out


def guard_copy_constructor_defaulted(texts: dict) -> dict:
    """The tree with recording_end_guard's deleted copy constructor turned into a defaulted one."""
    pattern = re.compile(r"(recording_end_guard\(const recording_end_guard &\)\s*=\s*)delete;")
    raw = texts[SYCL_REL]
    assert len(pattern.findall(raw)) == 1, "mutant precondition: one deleted copy constructor in %s" % SYCL_REL
    out = dict(texts)
    out[SYCL_REL] = pattern.sub(r"\1default;", raw, count=1)
    return out


# (name, the claim it must turn red, the edit[, the one problem it must report]). Each edit is one place in the tree's
# text, or one move.
MUTANTS = (
    ("the first recording loses its unrecordable handler", 3,
     lambda t: replace_in_first_site(t, UNRECORDABLE_CATCH, "catch (const sycl::errc & exc) {")),
    ("the first recording widens its unrecordable handler to std::exception", 3,
     lambda t: replace_in_first_site(t, UNRECORDABLE_CATCH, "catch (const std::exception & exc) {")),
    ("the first recording's failure body stops running the graph directly", 3,
     lambda t: replace_in_first_site(t, "                compute_impl_unlocked();\n", "")),
    ("the first recording's failure body logs below WARN", 3,
     lambda t: replace_in_first_site(t, 'GGML_LOG_WARN("[SYCL-GRAPH] recording failed',
                                     'GGML_LOG_INFO("[SYCL-GRAPH] recording failed')),
    ("the first recording's guard is never opened", 3,
     lambda t: replace_in_first_site(t, "end_guard.open = true;", "")),
    ("the re-record loses its unrecordable handler", 4,
     lambda t: replace_in_rerec_site(t, UNRECORDABLE_CATCH, "catch (const sycl::errc & exc) {")),
    ("the re-record's guard is never opened", 4,
     lambda t: replace_in_rerec_site(t, "end_guard.open = true;", "")),
    ("bin-broadcast throws std::runtime_error again", 1,
     lambda t: replace_once(t, BINBCAST_REL, "throw %s(" % ERROR_TYPE, "throw std::runtime_error(")),
    ("bin-broadcast's message drops the tensor name", 1,
     lambda t: replace_once(t, BINBCAST_REL, '(tensor ? tensor->name : "(null)") +', '"?" +')),
    ("bin-broadcast's recording throw moves back behind the staging allocation", 1, binbcast_throw_moved_back,
     BINBCAST_THROW_LATE),
    ("bin-broadcast's recording block moves inside the weight branch", 1, binbcast_throw_moved_into_weight_branch,
     BINBCAST_THROW_LATE),
    ("the recordable-pointer helper throws std::runtime_error again", 2,
     lambda t: replace_once(t, STAGED_REL, "throw %s(" % ERROR_TYPE, "throw std::runtime_error(")),
    ("the unrecordable error derives from the fallback error", 0,
     lambda t: replace_once(t, ERROR_REL, "public std::runtime_error {",
                            "public std::runtime_error, public ggml_sycl_fallback_error {")),
    ("common.hpp stops including the unrecordable error", 0,
     lambda t: replace_once(t, COMMON_REL, '#include "graph-unrecordable-error.hpp"', "")),
    ("a second recording_end_guard is defined inside a recorder", 5,
     lambda t: replace_once(t, SYCL_REL, SLOT_GUARD_COMMENT,
                            "            struct recording_end_guard { bool open = false; };\n" + SLOT_GUARD_COMMENT)),
    ("the keyed segment recorder stops using the shared guard", 5,
     lambda t: replace_once(t, SYCL_REL, "recording_end_guard end_guard{ seg_graph };",
                            "bool end_guard_open = false;")),
    ("recording_end_guard defaults its copy constructor, so a copy can be made", 5, guard_copy_constructor_defaulted,
     GUARD_COPYABLE),
    # Dropping or defaulting the declaration leaves the copy assignment deleted, because of the reference member, so
    # this row shows only that the check reads the explicit delete.
    ("recording_end_guard drops its copy assignment's explicit delete", 5,
     lambda t: replace_once(t, SYCL_REL, "recording_end_guard & operator=(const recording_end_guard &) = delete;", ""),
     GUARD_COPYABLE),
    ("the keyed planner takes recurrent-layer stages out of its segments", 6,
     lambda t: replace_after(t, "moe_graph_keyed_plan(",
                             "ggml_sycl_qwen4_decode_moe_planned(*sycl_ctx, cgraph, i, qwen4_block)",
                             "ggml_sycl_qwen4_decode_moe_planned(*sycl_ctx, cgraph, i, qwen4_block) || "
                             "ggml_sycl::qwen4_gdn::walk(cgraph, i, gdn_block)")),
    ("the keyed recording loop drops the node a stage declined", 6,
     lambda t: replace_after(t, "static void moe_graph_record_segment_slot(",
                             "moe_graph_dispatch_direct_node(sycl_ctx, cgraph->nodes[i]);\n                }",
                             "}")),
    ("a declined stage counts as dispatched", 6,
     lambda t: replace_after(t, "static bool moe_graph_dispatch_qwen4_block(",
                             "return false;", "return true;")),
)


def main() -> None:
    texts = load()
    for name, claim in CLAIMS:
        with gate(name):
            problems = claim(texts)
            assert not problems, "; ".join(problems)
    for name, target, edit, *expect in MUTANTS:
        with gate("mutant rejected: " + name):
            mutant = edit(texts)
            claim_name, claim = CLAIMS[target]
            try:
                problems = claim(mutant)
            except AssertionError as error:
                problems = [str(error)]
            assert problems, "claim %r accepts the mutant" % claim_name
            if expect:
                assert problems == expect, "claim %r rejects the mutant for %s, not for %r" % (claim_name, problems,
                                                                                             expect[0])
    finish("SYCL graph-unrecordable fallback source gate: PASS", min_checks=len(CLAIMS) + len(MUTANTS))


if __name__ == "__main__":
    main()

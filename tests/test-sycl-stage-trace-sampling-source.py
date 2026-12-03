"""Source contract: a failed pinned staging attempt prints its [STAGE-TRACE] line only when it is due.

alloc_pinned_stage_handle (ggml/src/ggml-sycl/mem-ops.cpp) prints one [STAGE-TRACE] line of about 450 bytes for a
failed attempt, after a cache lookup and seven accessor reads. A terminal attempt (the caller has no further fallback:
it aborts or fails the operation) prints every time, since that line is the record of the pool at the failure. A
non-terminal attempt (the caller tries another device next, or refuses and lets its own caller skip or defer the copy)
can fail once per copy on a decode path, so with the stage trace off its line is sampled: the first 8 and then every
power of two, by a process-wide ordinal (stage-trace-sampling.hpp; test-stage-trace-sampling checks the decision).
These checks pin where that decision is asked and what each caller passes:

- in alloc_pinned_stage_handle the failure line is reached only through stage_alloc_failure_line_due, asked with the
  stage trace switch and an ordinal that only a non-terminal failure takes from the counter, and a sampled line carries
  its ordinal; every failure is counted before the gate, so g_stage_alloc_fail stays continuous;
- alloc_pinned_stage_handle_terminal passes the terminal class with the bounded retry;
- mem_copy_file_mapping_stage_alloc, whose callers refuse, passes the non-terminal class and no retry;
- every attempt in mem_copy_submit passes a class: the ones a fallback follows are non-terminal, and the last attempt
  of each chain, which an abort follows, is terminal and retries;
- the success branch's line is unchanged;
- no other code in mem-ops.cpp prints a [STAGE-TRACE] line: stage_trace_sample holds the file's one such format, and
  only alloc_pinned_stage_handle and stage_trace_mark call it;
- stage_trace_sample prints the ordinal at the end of a sampled line, and neither sentence that stated the old rule,
  that every failed attempt prints, is in mem-ops.cpp.

Host-only text assertions, no SYCL device. llama_test_pytest hands this file to pytest.main(), so the checks live
inside test_*() functions. Checks read COMMENT-STRIPPED, whitespace-normalised text unless they say otherwise. Each
check has a mutation witness that applies the regression it guards inside the one function it names and must make the
check fail; the stale-comment witness appends the old sentence to the raw file instead, since that part reads comments.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / "ggml/src/ggml-sycl"
MO = (SYCL / "mem-ops.cpp").read_text()

_LEXEME_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"'  # string literal (kept)
    r"|'(?:\\.|[^'\\\n])*'"  # char literal (kept)
    r"|//[^\n]*"  # line comment (dropped)
    r"|/\*.*?\*/",  # block comment (dropped)
    flags=re.DOTALL,
)


def strip_comments(src: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok[0] in "\"'":
            return tok
        return "\n" * tok.count("\n")

    return _LEXEME_RE.sub(repl, src)


def code(src: str) -> str:
    """Comment-stripped text with every run of whitespace made one space. Idempotent."""
    return re.sub(r"\s+", " ", strip_comments(src))


def block_at(text: str, start: int) -> str:
    """The brace block that opens at the first '{' at or after `start`, skipping string and char literals."""
    o = text.find("{", start) if start >= 0 else -1
    if o == -1:
        return ""
    depth, i = 0, o
    while i < len(text):
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[o : i + 1]
        i += 1
    return ""


def fn_body(text: str, sig: str) -> str:
    s = text.find(sig)
    return block_at(text, s + len(sig)) if s != -1 else ""


def mutate_in_func(src: str, sig: str, old: str, new: str, nth: int = 0) -> str:
    """`src` as code() with the nth `old` inside the function `sig` replaced by `new`; never text outside it."""
    c = code(src)
    s = c.find(sig)
    body = block_at(c, s + len(sig)) if s != -1 else ""
    assert body and body.count(old) > nth, f"witness anchor {old!r} (occurrence {nth}) is not in {sig!r}"
    k = -1
    for _ in range(nth + 1):
        k = body.find(old, k + 1)
    b = c.find(body, s)
    return c[:b] + body[:k] + new + body[k + len(old) :] + c[b + len(body) :]


ALLOC_SIG = "static bool alloc_pinned_stage_handle("
TERMINAL_SIG = "bool alloc_pinned_stage_handle_terminal("
MINT_SIG = "bool mem_copy_file_mapping_stage_alloc("
SUBMIT_SIG = "static sycl::event mem_copy_submit("
SAMPLE_SIG = "static void stage_trace_sample("

COUNT_FAIL = "g_stage_alloc_fail.fetch_add(1, std::memory_order_relaxed);"
TRACE = "const bool trace = stage_trace_enabled();"
ORDINAL = (
    "const uint64_t ordinal = attempt_class == stage_alloc_attempt::TERMINAL ? 0 : "
    "g_stage_alloc_nonterminal_fail.fetch_add(1, std::memory_order_relaxed) + 1;"
)
GATE = "if (stage_alloc_failure_line_due(attempt_class, trace, ordinal)) {"
FAIL_CALL = (
    'stage_trace_sample("alloc", cohort_id, size, false, device, require_host_usm_base ? 1 : 0, graph_self ? 1 : 0, '
    "graph_any ? 1 : 0, alloc_err, trace ? 0 : ordinal);"
)
FAIL_CALL_RE = re.compile(r'stage_trace_sample\("alloc", cohort_id, size, false\b')
OK_BRANCH = (
    "if (out->valid()) { g_stage_alloc_ok.fetch_add(1, std::memory_order_relaxed); "
    'stage_trace_sample("alloc", cohort_id, size, true, device, require_host_usm_base ? 1 : 0, graph_self ? 1 : 0, '
    "graph_any ? 1 : 0, alloc_err); return true; }"
)
TERMINAL_BODY = (
    "{ return alloc_pinned_stage_handle(size, queue, device, cohort_id, require_host_usm_base, out, "
    "stage_alloc_attempt::TERMINAL, k_stage_alloc_retries); }"
)
MINT_CALL = (
    'return alloc_pinned_stage_handle(size, file_mapping_copy_queue(dst_device, queue), dst_device, '
    '"mem-copy-file-mapping", false, stage, stage_alloc_attempt::NONTERMINAL);'
)
# The attempts in mem_copy_submit, in source order, as (cohort, class): a fallback follows each NONTERMINAL attempt; an
# abort follows each TERMINAL one, which alone retries.
SUBMIT_ATTEMPTS = (
    ("mem-copy-cross-device", "NONTERMINAL"),
    ("mem-copy-cross-device", "NONTERMINAL"),
    ("mem-copy-cross-device", "TERMINAL"),
    ("mem-copy-cross-device-dst", "NONTERMINAL"),
    ("mem-copy-cross-device-dst", "TERMINAL"),
    ("mem-copy-host-to-device", "TERMINAL"),
    ("mem-copy-device-to-host", "TERMINAL"),
)
ATTEMPT_RE = re.compile(
    r'alloc_pinned_stage_handle\([^;{}]*?"([^"]+)", (?:true|false), &\w+, stage_alloc_attempt::(\w+)'
    r"(, k_stage_alloc_retries)?\)"
)


def claim_failure_line_is_gated(mo: str) -> bool:
    body = fn_body(code(mo), ALLOC_SIG)
    if not body or "#include \"stage-trace-sampling.hpp\"" not in mo:
        return False
    gate_at = body.find(GATE)
    gated = block_at(body, gate_at) if gate_at != -1 else ""
    count_at, trace_at, ordinal_at = body.find(COUNT_FAIL), body.find(TRACE), body.find(ORDINAL)
    return (
        # one failure line, and it sits inside the gate
        len(FAIL_CALL_RE.findall(body)) == 1
        and FAIL_CALL in gated
        and body.count("stage_alloc_failure_line_due(") == 1
        # every failure is counted, before the gate and outside it; the ordinal is taken by a non-terminal failure only
        and body.count(COUNT_FAIL) == 1
        and COUNT_FAIL not in gated
        and 0 <= count_at < gate_at
        and 0 <= trace_at < gate_at
        and 0 <= ordinal_at < gate_at
        and body.count("g_stage_alloc_nonterminal_fail") == 1
        and "g_stage_alloc_nonterminal_fail" not in gated
    )


def claim_terminal_passes_terminal(mo: str) -> bool:
    return fn_body(code(mo), TERMINAL_SIG) == TERMINAL_BODY


def claim_mint_passes_nonterminal(mo: str) -> bool:
    body = fn_body(code(mo), MINT_SIG)
    return MINT_CALL in body and body.count("alloc_pinned_stage_handle(") == 1


def claim_submit_attempts_are_classed(mo: str) -> bool:
    body = fn_body(code(mo), SUBMIT_SIG)
    if not body or body.count("alloc_pinned_stage_handle(") != len(SUBMIT_ATTEMPTS):
        return False
    found = [(m.group(1), m.group(2), m.group(3) is not None) for m in ATTEMPT_RE.finditer(body)]
    want = [(cohort, cls, cls == "TERMINAL") for cohort, cls in SUBMIT_ATTEMPTS]
    return found == want


def claim_ok_branch_unchanged(mo: str) -> bool:
    body = fn_body(code(mo), ALLOC_SIG)
    return body.count(OK_BRANCH) == 1 and len(re.findall(r"\bstage_trace_sample\(", body)) == 2


MARK_SIG = "void stage_trace_mark("


def claim_no_line_outside_the_gate(mo: str) -> bool:
    c = code(mo)
    sample_body = fn_body(c, SAMPLE_SIG)
    # One definition, two calls in alloc_pinned_stage_handle (claimed above) and one in stage_trace_mark.
    return (
        len(re.findall(r"\bstage_trace_sample\(", c)) == 4
        and len(re.findall(r"\bstage_trace_sample\(", fn_body(c, MARK_SIG))) == 1
        and c.count('"[STAGE-TRACE]') == 1
        and '"[STAGE-TRACE]' in sample_body
    )


SAMPLED_FIELD = (
    'snprintf(sampled, sizeof(sampled), " nonterminal_fail_n=%llu", (unsigned long long) nonterminal_fail_n);'
)
# Present-tense text of the rule this change replaced, read from the raw source (comments included).
STALE_RULE = ("Always called on FAILURE even", "Every attempt prints, tracing off or not")


def claim_sampled_line_carries_its_ordinal(mo: str) -> bool:
    c = code(mo)
    at = c.find(SAMPLE_SIG)
    params = c[at : c.find("{", at) + 1] if at != -1 else ""
    body = fn_body(c, SAMPLE_SIG)
    fmt = re.search(r'fprintf\(stderr, ("(?:[^"\\]|\\.)*"(?: "(?:[^"\\]|\\.)*")*), (.*?)\);', body)
    if not body or fmt is None:
        return False
    args = [a.strip() for a in fmt.group(2).split(",")]
    return (
        params.endswith("uint64_t nonterminal_fail_n = 0) {")
        and "if (nonterminal_fail_n != 0) {" in body
        and SAMPLED_FIELD in body
        # the field is the line's last: the format ends with the three suffixes and the last argument is the field
        and fmt.group(1).endswith('%s%s%s\\n"')
        and args[-1] == "sampled"
        and not any(s in mo for s in STALE_RULE)
    )


def test_failure_line_is_gated():
    assert claim_failure_line_is_gated(MO), (
        "alloc_pinned_stage_handle reaches its failure line other than through stage_alloc_failure_line_due("
        "attempt_class, trace, ordinal), does not count every failure before that gate, or takes the non-terminal "
        "ordinal for a terminal attempt"
    )


def test_terminal_passes_terminal():
    assert claim_terminal_passes_terminal(MO), (
        "alloc_pinned_stage_handle_terminal does not pass stage_alloc_attempt::TERMINAL with k_stage_alloc_retries"
    )


def test_mint_passes_nonterminal():
    assert claim_mint_passes_nonterminal(MO), (
        "mem_copy_file_mapping_stage_alloc, whose callers refuse, does not pass stage_alloc_attempt::NONTERMINAL"
    )


def test_submit_attempts_are_classed():
    assert claim_submit_attempts_are_classed(MO), (
        "an attempt in mem_copy_submit does not pass the class of what follows its failure (a fallback: NONTERMINAL "
        "and no retry; an abort: TERMINAL and k_stage_alloc_retries)"
    )


def test_ok_branch_unchanged():
    assert claim_ok_branch_unchanged(MO), "alloc_pinned_stage_handle's success line changed or a third line was added"


def test_no_line_outside_the_gate():
    assert claim_no_line_outside_the_gate(MO), (
        "mem-ops.cpp prints a [STAGE-TRACE] line other than through stage_trace_sample from alloc_pinned_stage_handle "
        "or stage_trace_mark, so a failure can print around stage_alloc_failure_line_due"
    )


def test_sampled_line_carries_its_ordinal():
    assert claim_sampled_line_carries_its_ordinal(MO), (
        "stage_trace_sample does not end a sampled failure line with nonterminal_fail_n=, or a comment still says "
        "that every failed attempt prints"
    )


def test_witness_print_outside_the_gate():
    assert not claim_failure_line_is_gated(mutate_in_func(MO, ALLOC_SIG, GATE, GATE + " } {"))


def test_witness_gate_ignores_the_trace_switch():
    assert not claim_failure_line_is_gated(
        mutate_in_func(MO, ALLOC_SIG, GATE, "if (stage_alloc_failure_line_due(attempt_class, false, ordinal)) {")
    )


def test_witness_only_printed_failures_counted():
    moved = mutate_in_func(MO, ALLOC_SIG, COUNT_FAIL, "")
    assert not claim_failure_line_is_gated(mutate_in_func(moved, ALLOC_SIG, GATE, GATE + " " + COUNT_FAIL))


def test_witness_terminal_takes_an_ordinal():
    assert not claim_failure_line_is_gated(
        mutate_in_func(
            MO,
            ALLOC_SIG,
            ORDINAL,
            "const uint64_t ordinal = g_stage_alloc_nonterminal_fail.fetch_add(1, std::memory_order_relaxed) + 1;",
        )
    )


def test_witness_sampled_line_drops_its_ordinal():
    assert not claim_failure_line_is_gated(
        mutate_in_func(MO, ALLOC_SIG, "alloc_err, trace ? 0 : ordinal);", "alloc_err);")
    )


def test_witness_terminal_passes_nonterminal():
    assert not claim_terminal_passes_terminal(
        mutate_in_func(MO, TERMINAL_SIG, "stage_alloc_attempt::TERMINAL", "stage_alloc_attempt::NONTERMINAL")
    )


def test_witness_mint_passes_terminal():
    assert not claim_mint_passes_nonterminal(
        mutate_in_func(MO, MINT_SIG, "stage_alloc_attempt::NONTERMINAL", "stage_alloc_attempt::TERMINAL")
    )


def test_witness_chain_last_attempt_nonterminal():
    assert not claim_submit_attempts_are_classed(
        mutate_in_func(
            MO,
            SUBMIT_SIG,
            "stage_alloc_attempt::TERMINAL, k_stage_alloc_retries",
            "stage_alloc_attempt::NONTERMINAL, k_stage_alloc_retries",
        )
    )


def test_witness_chain_first_attempt_terminal():
    assert not claim_submit_attempts_are_classed(
        mutate_in_func(MO, SUBMIT_SIG, "stage_alloc_attempt::NONTERMINAL", "stage_alloc_attempt::TERMINAL")
    )


def test_witness_ok_branch_carries_an_ordinal():
    assert not claim_ok_branch_unchanged(
        mutate_in_func(
            MO,
            ALLOC_SIG,
            "graph_any ? 1 : 0, alloc_err); return true;",
            "graph_any ? 1 : 0, alloc_err, 1); return true;",
        )
    )


def test_witness_ok_branch_gated():
    assert not claim_ok_branch_unchanged(
        mutate_in_func(
            MO,
            ALLOC_SIG,
            'g_stage_alloc_ok.fetch_add(1, std::memory_order_relaxed); stage_trace_sample("alloc"',
            'g_stage_alloc_ok.fetch_add(1, std::memory_order_relaxed); if (false) stage_trace_sample("alloc"',
        )
    )


def test_witness_refusing_stage_prints_its_own_line():
    assert not claim_no_line_outside_the_gate(
        mutate_in_func(
            MO,
            MINT_SIG,
            "GGML_ASSERT(stage != nullptr && size != 0);",
            'GGML_ASSERT(stage != nullptr && size != 0); stage_trace_sample("alloc", "mem-copy-file-mapping", size, '
            "false, dst_device);",
        )
    )


def test_witness_raw_failure_line_elsewhere():
    assert not claim_no_line_outside_the_gate(
        mutate_in_func(
            MO,
            MINT_SIG,
            "GGML_ASSERT(stage != nullptr && size != 0);",
            'GGML_ASSERT(stage != nullptr && size != 0); fprintf(stderr, "[STAGE-TRACE] where=alloc ok=0\\n");',
        )
    )


def test_witness_field_never_printed():
    assert not claim_sampled_line_carries_its_ordinal(
        mutate_in_func(MO, SAMPLE_SIG, "if (nonterminal_fail_n != 0) {", "if (false) {")
    )


def test_witness_stale_rule_comes_back():
    assert not claim_sampled_line_carries_its_ordinal(MO + "\n// Every attempt prints, tracing off or not.\n")


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

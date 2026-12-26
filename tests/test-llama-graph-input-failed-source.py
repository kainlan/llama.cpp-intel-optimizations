"""A graph input that fails its set_input() stops the ubatch before graph_compute."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_CPP = ROOT / "src/llama-context.cpp"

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


def read_code(path: Path) -> str:
    return strip_comments(path.read_text())


def balanced(code: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> str:
    depth = 0
    for i in range(open_idx, len(code)):
        if code[i] == open_ch:
            depth += 1
        elif code[i] == close_ch:
            depth -= 1
            if depth == 0:
                return code[open_idx + 1 : i]
    raise AssertionError("unbalanced brackets")


def function_body(code: str, signature_re: str) -> str:
    m = re.search(signature_re, code)
    assert m, f"function not found: {signature_re}"
    return balanced(code, code.index("{", m.end()))


def test_process_ubatch_stops_on_a_failed_input():
    body = function_body(
        read_code(CONTEXT_CPP),
        r"llm_graph_result\s*\*\s*llama_context::process_ubatch\s*\((?:[^()]|\([^()]*\))*\)",
    )
    # The room shadow's extra passes set inputs of their own before the step does: every one is checked.
    sets = [m.start() for m in re.finditer(r"set_inputs\(", body)]
    assert sets, "process_ubatch sets no inputs"
    for i_set in sets:
        i_fail = body.find("inputs_failed()", i_set)
        i_compute = body.find("graph_compute(", i_set)
        assert 0 <= i_set < i_fail < i_compute, (
            "a failed input must stop the ubatch between set_inputs and graph_compute"
        )
    # the step's own, the last one
    seg = body[i_fail:i_compute]
    assert "GGML_STATUS_FAILED" in seg and "return nullptr" in seg, (
        "the inputs_failed() check must stop the ubatch: return FAILED and no graph, not log and carry on"
    )


def test_opt_epoch_iter_stops_on_a_failed_input():
    body = function_body(
        read_code(CONTEXT_CPP),
        r"void\s+llama_context::opt_epoch_iter\s*\((?:[^()]|\([^()]*\))*\)",
    )
    i_set = body.find("set_inputs(")
    i_fail = body.find("inputs_failed()")
    i_eval = body.find("ggml_opt_eval(")
    assert 0 <= i_set < i_fail < i_eval, (
        "the optimizer epoch must check for a failed input between set_inputs and ggml_opt_eval"
    )
    seg = body[i_fail:i_eval]
    assert "GGML_ABORT" in seg, "the optimizer epoch must abort when an input failed: the optimizer cannot be disarmed"

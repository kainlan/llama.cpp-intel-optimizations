#!/usr/bin/env python3
"""Source pins: a skipped MTP block's NVFP4 scale tensors are skipped with the block's weights.

An NVFP4 GGUF carries a ".scale" and an ".input_scale" tensor next to each quantized weight, and the MTP block's are in
the file too. When the loader skips that block's weights (TENSOR_SKIP), their sidecars must be counted and ignored
exactly as the weights are, or ml.done_getting_tensors() throws "wrong number of tensors; expected N, got N-22", and they
must never be loaded or allocated. The skip happens in glm4, bailingmoe2, exaone4, exaone-moe and dots3note, which skip
the MTP block whatever ml.load_mtp says, and in the architectures that take their flags from the trunk/MTP helper, which
adds TENSOR_SKIP when ml.load_mtp is false.

History: the fork's fix was a second pass in llama_model::load_tensors (a `skip_scales` helper over the MTP range).
Upstream aa16847 replaced every per-layer sidecar pass with one generic step inside llama_model_base::create_tensor:
each matmul weight ask also asks for its ".scale" and ".input_scale", and a weight asked with TENSOR_SKIP has its
sidecars asked with TENSOR_SKIP too. The guarantee now lives there, and this gate pins it:

- every weight goes through that step: the base create_tensor is the only caller of ml.create_tensor in src/;
- a null weight that was not skipped asks nothing, a skipped one goes on to ask its sidecars (the null pointer is not
  enough, the skip flag says the loader skipped it), and nothing in the step reads ml.load_mtp;
- the sidecar flags are TENSOR_NOT_REQUIRED plus the weight's own TENSOR_SKIP (and TENSOR_DUPLICATED), so a sidecar in
  the file is counted once and ignored, and one not in the file counts nothing;
- both suffixes are asked, each once per weight ask, through the one ml.create_tensor call with those flags;
- a sidecar reaches w_scales only beside a loaded weight;
- the load's tensor pass (load_arch_tensors .. done_getting_tensors) asks for no sidecar by name, so no sidecar is
  created twice ("too many tensors created");
- the MTP helper still adds TENSOR_SKIP when ml.load_mtp is false.

Not pinned, a known residual: a virtual load (a user-supplied gguf, no file) ignores TENSOR_SKIP. The skipped weight
itself carries TENSOR_SKIP_IF_VIRTUAL at its sites, but the sidecar flags do not, so a virtual load whose metadata
lists an MTP sidecar's tensor info would build that sidecar. No caller in the tree builds such metadata
(test-llama-archs adds no tensor infos), and an absent tensor info makes the step `continue`.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LLAMA_MODEL_CPP = (SRC / "llama-model.cpp").read_text()

# One left-to-right pass, so a `/*` inside a `//` comment cannot open a block comment.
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


def squash(text: str) -> str:
    """One space for every whitespace run, and none after `(` or before `)` and `,`, so a call clang-format wraps
    still matches its one-line spelling."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return re.sub(r"\s+,", ",", text)


CODE = squash(strip_comments(LLAMA_MODEL_CPP))

_CREATE = (
    "ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, "
    "const std::initializer_list<int64_t> & ne, int flags) {"
)
_WEIGHT_CALL = "ggml_tensor * t = ml.create_tensor("
_NOT_WEIGHT = (
    'if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) '
    "{ return t; }"
)
_NOT_MATMUL = "if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) { return t; }"
_SKIP_GUARD = "if (t == nullptr && !(flags & llama_model_loader::TENSOR_SKIP)) { return t; }"
_SKIP_FLAGS = "const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));"
_SUFFIX_SCALE = '{ "scale", &w_scales.scale },'
_SUFFIX_INPUT = '{ "input_scale", &w_scales.input_scale },'
_SIDECAR_CALL_RE = re.compile(r"ggml_tensor \* s = ml\.create_tensor\([^;]*\btn_s, [^;]*, scale_flags\);")
_MAP_GUARD = "if (t != nullptr && s != nullptr) {"
_MAP_STORE = "(*map)[t] = s;"
_MTP_SKIP = "if (!ml.load_mtp) { mtp |= TENSOR_SKIP; }"
_PASS_START = "load_arch_tensors(ml);"
_PASS_END = "ml.done_getting_tensors();"
_NAMED_SIDECAR_RE = re.compile(r'create_tensor\(tn\(LLM_TENSOR_\w+, "(?:input_)?scale"')


def matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced braces")


def create_body(code: str):
    at = code.find(_CREATE)
    if at == -1 or code.count(_CREATE) != 1:
        return None
    open_idx = at + len(_CREATE) - 1
    return code[open_idx : matching_brace(code, open_idx) + 1]


def sidecar_step_violations(code: str) -> list:
    body = create_body(code)
    if body is None:
        return ["llama_model_base::create_tensor(ml, ...) is not found exactly once"]
    violations = []
    order = [_WEIGHT_CALL, _NOT_WEIGHT, _NOT_MATMUL, _SKIP_GUARD, _SKIP_FLAGS]
    pos = [body.find(t) for t in order]
    if -1 in pos:
        missing = [t for t, p in zip(order, pos) if p == -1]
        violations.append(f"the sidecar step lost {missing!r}")
    elif pos != sorted(pos):
        violations.append("the weight ask, its two early returns, the skip guard and the sidecar flags are out of order")
    loop_at = body.find("for (")
    if loop_at == -1:
        violations.append("the per-suffix loop is not found")
        loop_at = len(body)
    # the only returns before the sidecar loop are the three pinned ones
    if body[:loop_at].count("return") != 3:
        violations.append(f"{body[:loop_at].count('return')} returns before the sidecar loop, expected 3")
    if body.count(_SUFFIX_SCALE) != 1 or body.count(_SUFFIX_INPUT) != 1:
        violations.append('the step must ask for ".scale" and ".input_scale" once each')
    if len(_SIDECAR_CALL_RE.findall(body)) != 1 or body.count("ml.create_tensor(") != 2:
        violations.append("the sidecar must be created through one ml.create_tensor call with scale_flags")
    if len(re.findall(r"\bTENSOR_SKIP\b", body)) != 2:
        violations.append("TENSOR_SKIP must appear twice: in the skip guard and in the sidecar flags")
    if "load_mtp" in body:
        violations.append("the step must not read ml.load_mtp: some architectures skip the MTP block unconditionally")
    m = body.find(_MAP_GUARD)
    if m == -1 or body.find(_MAP_STORE, m) == -1 or body.count(_MAP_STORE) != 1:
        violations.append("a sidecar must reach w_scales only beside a loaded weight")
    return violations


def single_path_violations(src_texts: dict) -> list:
    """Every weight goes through the base create_tensor: it is the only caller of the loader's create_tensor."""
    violations = []
    for rel, text in src_texts.items():
        code = squash(strip_comments(text))
        n = len(re.findall(r"\bml\s*(?:\.|->)\s*create_tensor\(", code))
        want = 2 if rel == "llama-model.cpp" else 0
        if n != want:
            violations.append(f"src/{rel} calls the loader's create_tensor {n} times, expected {want}")
    body = create_body(squash(strip_comments(src_texts.get("llama-model.cpp", ""))))
    if body is None or body.count("ml.create_tensor(") != 2:
        violations.append("the two loader calls must both sit in the base create_tensor")
    return violations


def pass_violations(code: str) -> list:
    start = code.find(_PASS_START)
    end = code.find(_PASS_END, start)
    if code.count(_PASS_START) != 1 or start == -1 or end == -1:
        return ["the load's tensor pass anchors are not found"]
    violations = []
    if _NAMED_SIDECAR_RE.search(code[start:end]) or "skip_scales" in code[start:end]:
        violations.append("the tensor pass asks for a sidecar by name: the generic step already asks for it")
    if code.count(_MTP_SKIP) != 1:
        violations.append("the MTP flags helper must add TENSOR_SKIP when ml.load_mtp is false")
    return violations


def _src_texts() -> dict:
    out = {}
    for p in sorted(SRC.rglob("*.cpp")):
        out[str(p.relative_to(SRC))] = p.read_text(errors="replace")
    return out


def test_the_generic_sidecar_step_skips_with_its_weight():
    assert sidecar_step_violations(CODE) == []


def test_sidecar_step_check_has_mutation_witnesses():
    for needle, repl in (
        # the skip no longer reaches the sidecar: it is loaded and allocated beside a skipped weight
        (_SKIP_FLAGS, _SKIP_FLAGS.replace("TENSOR_SKIP | ", "")),
        (_SKIP_FLAGS, _SKIP_FLAGS.replace("TENSOR_NOT_REQUIRED | ", "")),
        # a skipped weight returns before its sidecars are asked: the count hole
        (_SKIP_GUARD, "if (t == nullptr) { return t; }"),
        (_SKIP_GUARD, "if (t == nullptr && !ml.load_mtp) { return t; }"),
        (_SUFFIX_INPUT, ""),
        (_SUFFIX_SCALE, ""),
        (_MAP_GUARD, "if (s != nullptr) {"),
        (", scale_flags);", ", TENSOR_NOT_REQUIRED);"),
    ):
        assert CODE.count(needle) >= 1, needle
        mutated = CODE.replace(needle, repl, 1)
        assert mutated != CODE
        assert sidecar_step_violations(mutated) != [], f"the check must catch {needle!r} becoming {repl!r}"
    # an extra early return in front of the sidecar loop (a skipped weight bailing out)
    mutated = CODE.replace(_SKIP_FLAGS, "if (flags & llama_model_loader::TENSOR_SKIP) { return t; } " + _SKIP_FLAGS, 1)
    assert sidecar_step_violations(mutated) != []
    # the skip guard moved ahead of the op check
    moved = CODE.replace(_SKIP_GUARD + " ", "", 1).replace(_NOT_MATMUL, _SKIP_GUARD + " " + _NOT_MATMUL, 1)
    assert moved != CODE
    assert sidecar_step_violations(moved) != []


def test_every_weight_goes_through_the_generic_step():
    assert single_path_violations(_src_texts()) == []


def test_single_path_check_has_mutation_witnesses():
    texts = _src_texts()
    arch = dict(texts)
    arch["models/glm4.cpp"] = texts["models/glm4.cpp"] + "\nstatic void x(llama_model_loader & ml) { ml.create_tensor(a, b, c); }\n"
    assert single_path_violations(arch) != [], "a model that bypasses the base create_tensor must be caught"


def test_the_tensor_pass_asks_for_no_sidecar_by_name_and_the_mtp_flag_skips():
    assert pass_violations(CODE) == []


def test_pass_check_has_mutation_witnesses():
    at = CODE.find(_PASS_END)
    dup = CODE[:at] + 'layer.wq_s = create_tensor(tn(LLM_TENSOR_ATTN_Q, "scale", i), {1}, TENSOR_NOT_REQUIRED); ' + CODE[at:]
    assert pass_violations(dup) != [], "a second, named sidecar ask must be caught"
    assert CODE.count(_MTP_SKIP) == 1
    assert pass_violations(CODE.replace(_MTP_SKIP, "", 1)) != []


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

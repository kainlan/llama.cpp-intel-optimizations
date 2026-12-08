"""Source contract: every non-CPU, non-SYCL backend's supports_op declines a FLASH_ATTN_EXT that carries a rel bias.

Host-only: reads sources. None of these backends is compiled on this host, so text is the only check.
Inkling Task 30d (llama.cpp-x9fc). A backend that admits the op would ignore src[6..8] and return attention without
the bias.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALL = "ggml_flash_attn_ext_has_rel_bias(op)"
# file -> the text that opens its FLASH_ATTN_EXT support decision; the call must appear within WINDOW chars after it
SITES = {
    "ggml/src/ggml-cann/ggml-cann.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            {\n                // K/V row lists",
    "ggml/src/ggml-cuda/ggml-cuda.cu": "case GGML_OP_FLASH_ATTN_EXT:\n            // Q is read as F32",
    "ggml/src/ggml-et/ggml-et.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            if (",
    "ggml/src/ggml-metal/ggml-metal-device.m": "case GGML_OP_FLASH_ATTN_EXT:\n            // bias and a rel bias",
    "ggml/src/ggml-opencl/ggml-opencl.cpp": "case GGML_OP_FLASH_ATTN_EXT: {\n            // K/V row lists",
    "ggml/src/ggml-openvino/ggml-openvino.cpp": "case GGML_OP_FLASH_ATTN_EXT: {\n        if (",
    "ggml/src/ggml-vulkan/ggml-vulkan.cpp": (
        "case GGML_OP_FLASH_ATTN_EXT:\n            {\n"
        "                if (ggml_flash_attn_ext_has_bias(op) && !ggml_flash_attn_ext_bias_is_indexed(op))"
    ),
    "ggml/src/ggml-webgpu/ggml-webgpu.cpp": "// conservative support checks for whether the more resource-intensive",
    "ggml/src/ggml-zdnn/ggml-zdnn.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            return",
    "ggml/src/ggml-hexagon/ggml-hexagon.cpp": "static bool ggml_backend_hexagon_device_supports_op(",
    "ggml/src/ggml-cpu/spacemit/ime.cpp": "// K/V row lists, bias and a rel bias are handled by the generic CPU path",
}
WINDOW = 700
# (upstream aa16847 re-shaped four of these openers: CUDA gained a BF16-Q comment, Metal, Vulkan and the IME
# override a bias clause; each decline itself is unchanged)
# Every site's function returns bool except these, whose decline must return the form given. None of these backends
# is compiled here, so a bare `return false;` in a function that returns an aggregate would pass every build we run.
RETURN_FORMS = {
    # is_op_supported_case returns ggml_openvino_op_support {is_supported, reason}, which has no bool constructor
    "ggml/src/ggml-openvino/ggml-openvino.cpp": 'return {false, "',
}


# the call must decline: an `if (CALL)` that returns false, the IME override's `|| CALL)` that hands the op to the
# generic path, or `!CALL &&` in a support expression (CUDA, ET, WebGPU, zDNN)
DECLINE_FORMS = ("if (" + CALL + ")", "|| " + CALL + ")", "!" + CALL + " &&")


def declines(text: str, anchor: str) -> bool:
    i = text.find(anchor)
    if i < 0:
        return False
    window = text[i:i + WINDOW]
    return any(form in window for form in DECLINE_FORMS)


def returns_form(text: str, anchor: str, form: str) -> bool:
    i = text.find(anchor)
    j = text.find(CALL, i) if i >= 0 else -1
    if j < 0 or j >= i + WINDOW:
        return False
    k = text.find("return", j)
    return k >= 0 and text.startswith(form, k)


def test_every_site_declines():
    missing = [f for f, a in SITES.items() if not declines((ROOT / f).read_text(), a)]
    assert not missing, f"FLASH_ATTN_EXT with a rel bias is not declined in: {missing}"


def test_decline_returns_the_functions_type():
    wrong = [f for f, form in RETURN_FORMS.items() if not returns_form((ROOT / f).read_text(), SITES[f], form)]
    assert not wrong, f"the rel-bias decline does not return the function's type in: {wrong}"


def test_meta_backend_refuses_a_head_split():
    meta = (ROOT / "ggml/src/ggml-backend-meta.cpp").read_text()
    body = meta[meta.find("auto handle_flash_attn_ext"):][:1500]
    assert "ggml_flash_attn_ext_has_rel_bias(tensor)" in body


def test_mutant_one_site():
    f, a = next(iter(SITES.items()))
    text = (ROOT / f).read_text().replace(CALL, "false")
    assert not declines(text, a)


def test_mutant_inverted_polarity():
    # an `if (!CALL)` decline admits exactly the rel ops; the check must reject it at every site
    for f, a in SITES.items():
        text = (ROOT / f).read_text()
        i = text.find(a)
        j = text.find(CALL, i)
        assert i >= 0 and j >= 0, f
        # the shape comes from this site alone: `!CALL &&` (expression) or a bare CALL (if form)
        expr = text[j - 1] == "!"
        if expr:
            mutant = text[:j - 1] + text[j:]  # `!CALL &&` -> `CALL &&`
            assert mutant[j - 1:j - 1 + len(CALL) + 3] == CALL + " &&", f
        else:
            mutant = text[:j] + "!" + text[j:]  # `if (CALL)` -> `if (!CALL)`, `|| CALL)` -> `|| !CALL)`
            assert mutant[j:j + 1 + len(CALL)] == "!" + CALL, f
        assert not declines(mutant, a), f


def test_mutant_bare_return_false():
    f = "ggml/src/ggml-openvino/ggml-openvino.cpp"
    text = (ROOT / f).read_text()
    i = text.find(CALL, text.find(SITES[f]))
    k = text.find("return", i)
    end = text.find(";", k)
    mutant = text[:k] + "return false;" + text[end + 1:]
    assert mutant != text and declines(mutant, SITES[f])
    assert not returns_form(mutant, SITES[f], RETURN_FORMS[f])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

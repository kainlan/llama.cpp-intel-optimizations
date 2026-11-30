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
    "ggml/src/ggml-cuda/ggml-cuda.cu": "case GGML_OP_FLASH_ATTN_EXT:\n            return",
    "ggml/src/ggml-et/ggml-et.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            if (",
    "ggml/src/ggml-metal/ggml-metal-device.m": "case GGML_OP_FLASH_ATTN_EXT:\n            // a rel bias",
    "ggml/src/ggml-opencl/ggml-opencl.cpp": "case GGML_OP_FLASH_ATTN_EXT: {\n            // K/V row lists",
    "ggml/src/ggml-openvino/ggml-openvino.cpp": "case GGML_OP_FLASH_ATTN_EXT: {\n        // a rel bias",
    "ggml/src/ggml-vulkan/ggml-vulkan.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            {\n                // K/V row lists",
    "ggml/src/ggml-webgpu/ggml-webgpu.cpp": "// conservative support checks for whether the more resource-intensive",
    "ggml/src/ggml-zdnn/ggml-zdnn.cpp": "case GGML_OP_FLASH_ATTN_EXT:\n            return",
    "ggml/src/ggml-hexagon/ggml-hexagon.cpp": "static bool ggml_backend_hexagon_device_supports_op(",
    "ggml/src/ggml-cpu/spacemit/ime.cpp": "// K/V row lists and a rel bias are handled by the generic CPU path",
}
WINDOW = 700


def declines(text: str, anchor: str) -> bool:
    i = text.find(anchor)
    return i >= 0 and CALL in text[i:i + WINDOW]


def test_every_site_declines():
    missing = [f for f, a in SITES.items() if not declines((ROOT / f).read_text(), a)]
    assert not missing, f"FLASH_ATTN_EXT with a rel bias is not declined in: {missing}"


def test_meta_backend_refuses_a_head_split():
    meta = (ROOT / "ggml/src/ggml-backend-meta.cpp").read_text()
    body = meta[meta.find("auto handle_flash_attn_ext"):][:1500]
    assert "ggml_flash_attn_ext_has_rel_bias(tensor)" in body


def test_mutant_one_site():
    f, a = next(iter(SITES.items()))
    text = (ROOT / f).read_text().replace(CALL, "false")
    assert not declines(text, a)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

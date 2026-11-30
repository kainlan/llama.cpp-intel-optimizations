"""Source contract: Inkling's rel bias reaches only SYCL routes that add it (Inkling Task 30f, llama.cpp-vuw7, to 30h).

Host-only: reads sources. The numbers are checked by test-backend-ops (lead GPU step); this checks the wiring:
  R2. ggml_sycl_flash_attn_ext_supported admits a rel op only through ggml_sycl_fattn_rel_routes_ready(dst);
  R3. the routes with no rel arm are closed to a rel op at dispatch (oneDNN, ESIMD batched, XMX-v1, paged V2);
  R4. every launcher either adds the bias in each kernel it launches (ARMED) or refuses a rel op first;
  R5. (from Inkling Task 30h-2) every launcher the supports check can reach is ARMED and the predicate is true.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / "ggml/src/ggml-sycl"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def body(text: str, signature: str) -> str:
    start = text.find(signature)
    if start < 0:
        return ""
    i = text.find("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return ""


def src(name: str) -> str:
    return strip_comments((SYCL / name).read_text())


FATTN = src("fattn.cpp")

# launcher -> (file, signature, kernels it launches)
LAUNCHERS = {
    "esimd": ("fattn-esimd-f16.hpp", "void launch_fattn_esimd_f16_optimized(", ()),
    "vec": ("fattn-vec-f16.hpp", "void launch_fattn_vec_f16(", ("static void flash_attn_vec_f16_kernel(",)),
    "m1n64": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_decode_m1n64_leaf(",
              ("static void flash_attn_xmx_v2_decode_m1n64_kernel(",)),
    "gqa": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_decode_gqa_leaf(",
            ("static void flash_attn_xmx_v2_decode_gqa_kernel(",)),
    # the split launcher's merge kernel reads no scores; only its split-first kernel adds the bias
    "gqa_split": ("fattn-xmx-f16-v2.hpp", "static sycl::event launch_fattn_xmx_v2_decode_gqa_split_leaf(",
                  ("static void flash_attn_xmx_v2_decode_gqa_split_first_kernel(",)),
    "leaf": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_f16_leaf(",
             ("static void flash_attn_xmx_v2_f16_kernel_leaf(",)),
    "tile": ("fattn-tile-f16.hpp", "void launch_fattn_tile_f16(", ("static void flash_attn_tile_f16_kernel(",)),
    "esimd_batched": ("fattn-esimd-f16.hpp", "void launch_fattn_esimd_f16_batched(", ()),
    "xmx_v1": ("fattn-xmx-f16.hpp", "void launch_fattn_xmx_f16(", ()),
}
# no rel bias arm in Task 30 (llama.cpp-7bwl)
NEVER_ARMED = ("esimd_batched", "xmx_v1")
# Widened by each arm task: 30f (), 30g-1 esimd vec, 30g-2 + m1n64 gqa gqa_split, 30h-1 + leaf, 30h-2 + tile.
ARMED = ()
# Only the plain refusal counts: `== nullptr)` or `== nullptr && "message")`. A weakened assert (`|| true`) is none.
REFUSAL = re.compile(r"GGML_ASSERT\(\s*params\.rel\.table\s*==\s*nullptr\s*(\)|&&\s*\")")


def armed(name: str) -> bool:
    file, sig, kernels = LAUNCHERS[name]
    text = src(file)
    launcher = body(text, sig)
    if not launcher or REFUSAL.search(launcher):
        return False
    if name == "esimd":  # the kernel is the launcher's own lambda
        return "fattn_rel_row_at(" in launcher and "fattn_rel_bias_at(" in launcher
    if "params.rel" not in launcher:
        return False
    return all("fattn_rel_row_at(" in body(text, k) and "fattn_rel_bias_at(" in body(text, k) for k in kernels)


def refuses(name: str) -> bool:
    file, sig, _ = LAUNCHERS[name]
    launcher = body(src(file), sig)
    return bool(REFUSAL.search(launcher[:400]))


def test_sources_found():
    for name, (file, sig, kernels) in LAUNCHERS.items():
        text = src(file)
        assert body(text, sig), f"{sig} not found in {file}"
        for k in kernels:
            assert body(text, k), f"{k} not found in {file}"


def supports_gate(fattn: str) -> bool:
    supported = body(fattn, "bool ggml_sycl_flash_attn_ext_supported(")
    return bool(re.search(r"ggml_flash_attn_ext_has_rel_bias\(dst\)\s*&&\s*!ggml_sycl_fattn_rel_routes_ready\(dst\)",
                          supported))


def test_r2_supports_gate():
    assert supports_gate(FATTN)


# The exact closing condition of each route lambda: ESIMD batched returns false on a rel op before any other test,
# XMX-v1's admission starts with params.rel.table == nullptr.
LAMBDA_CLOSURES = (
    ("auto can_use_esimd_batched_pp",
     re.compile(r"else\s*\{\s*if\s*\(\s*params\.rel\.table\s*\)\s*\{\s*return\s+false;")),
    ("auto can_use_xmx_v1_runtime", re.compile(r"return\s+params\.rel\.table\s*==\s*nullptr\s*&&")),
)
FORCE_CLOSURE = re.compile(r"if\s*\(\s*force\s*&&\s*params\.rel\.table\s*==\s*nullptr\s*\)\s*\{")


def closures(fattn: str) -> list:
    dispatch = body(fattn, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    missing = []
    for lam, closure in LAMBDA_CLOSURES:
        if not closure.search(body(dispatch, lam)):
            missing.append(lam)
    if not FORCE_CLOSURE.search(dispatch):
        missing.append("force")
    if not re.search(r"g_sycl_fa_onednn_enabled\s*&&\s*!g_sycl_paged_v2_enabled\s*&&\s*"
                     r"params\.rel\.table\s*==\s*nullptr", dispatch):
        missing.append("oneDNN")
    if not re.search(r"should_use_paged_attention_v2\(max_context_len\)\s*&&\s*params\.rel\.table\s*==\s*nullptr",
                     fattn):
        missing.append("paged V2")
    # D=512 has its own block in the entry, outside dispatch_ncols; its first statement refuses a rel op
    if not REFUSAL.match(body(fattn, "if (D == 512) {")[1:].lstrip()):
        missing.append("D=512")
    return missing


def test_r3_closures():
    assert closures(FATTN) == []


def test_r4_every_launcher_adds_or_refuses():
    for name in LAUNCHERS:
        if name in ARMED:
            assert armed(name), f"{name} is listed ARMED but does not add the bias in every kernel it launches"
        else:
            assert refuses(name), f"{name} neither adds the bias nor refuses a rel op"
    assert not set(ARMED) & set(NEVER_ARMED)


def test_mutant_r2():
    assert not supports_gate(FATTN.replace("!ggml_sycl_fattn_rel_routes_ready(dst)", "false", 1))


def test_mutant_r3():
    m = FATTN.replace("!g_sycl_paged_v2_enabled && params.rel.table == nullptr", "!g_sycl_paged_v2_enabled", 1)
    assert "oneDNN" in closures(m)


def test_mutant_r3_esimd_batched_flipped():
    m = FATTN.replace("if (params.rel.table) {", "if (!params.rel.table) {", 1)
    assert m != FATTN and "auto can_use_esimd_batched_pp" in closures(m)


def test_mutant_r3_xmx_v1_flipped():
    m = FATTN.replace("return params.rel.table == nullptr &&", "return params.rel.table != nullptr &&", 1)
    assert m != FATTN and "auto can_use_xmx_v1_runtime" in closures(m)


def test_mutant_r3_force_open():
    m = FATTN.replace("if (force && params.rel.table == nullptr) {", "if (force) {", 1)
    assert m != FATTN and "force" in closures(m)


def test_mutant_r3_d512_no_assert():
    m = re.sub(r"(if \(D == 512\) \{)\s*GGML_ASSERT\(params\.rel\.table == nullptr\);", r"\1", FATTN, count=1)
    assert m != FATTN and "D=512" in closures(m)


def test_mutant_r4_gqa_split_no_assert():
    file, sig, _ = LAUNCHERS["gqa_split"]
    text = src(file)
    launcher = body(text, sig)
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", "GGML_ASSERT(true", 1), 1)
    assert m != text and not REFUSAL.search(body(m, sig)[:400])


# The R4 mutant that stays valid after Inkling Task 30h-2 arms tile: XMX-v1 never gets an arm (llama.cpp-7bwl).
def test_mutant_r4_xmx_v1_no_assert():
    file, sig, _ = LAUNCHERS["xmx_v1"]
    text = src(file)
    launcher = body(text, sig)
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", "GGML_ASSERT(true", 1), 1)
    assert m != text and not REFUSAL.search(body(m, sig)[:400])


# A weakened refusal is no refusal: `|| true` in a launcher's assert and in the D=512 block's assert.
def test_mutant_refusal_weakened():
    file, sig, _ = LAUNCHERS["vec"]
    text = src(file)
    launcher = body(text, sig)
    weak = "GGML_ASSERT(params.rel.table == nullptr || true"
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", weak, 1), 1)
    assert m != text and REFUSAL.search(launcher[:400]) and not REFUSAL.search(body(m, sig)[:400])
    d512 = FATTN.replace("GGML_ASSERT(params.rel.table == nullptr);",
                         "GGML_ASSERT(params.rel.table == nullptr || true);", 1)
    assert d512 != FATTN and "D=512" in closures(d512)


# Checks that the tile launcher's refusal is what R4 sees. When Inkling Task 30h-2 arms tile and removes the refusal,
# this mutant no longer removes anything: retarget it at a launcher that still refuses (esimd_batched or xmx_v1).
def test_mutant_r4():
    file, sig, _ = LAUNCHERS["tile"]
    text = src(file).replace("params.rel.table == nullptr", "true", 1)
    assert not REFUSAL.search(body(text, sig)[:400])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

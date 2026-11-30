"""Source contract: FlashAttention's src[5..8] are K/V rows (src[5]) and Inkling's rel bias (src[6..8]).

Host-only: reads sources, builds nothing, loads no model and touches no device.

Before Inkling Task 30b-1 (llama.cpp-54kg) the SYCL backend read src[7] as a paged block table and src[8] as sequence lengths
(fattn.cpp:4035-4050, :4448) although ggml.h has no setter for them. Task 30 puts the rel bias table, the query
positions and the cell positions in src[6], src[7], src[8] (ggml_flash_attn_ext_set_rel_bias): a reader that still
took them for a block table would run the paged kernels with positions as block indices.

  P1. no name of a block table, of sequence lengths or of a sequence count is bound to src[5..8] in fattn.cpp or
      ggml-sycl.cpp;
  P2. the FA graph snapshot and graph_fa_ptrs_match carry no block table and no sequence lengths;
  P3. the unbuilt tests/test-ggml-flash-attn-ext.cpp is gone and nothing in the tree calls a seq-id or paged setter;
  P4. the two D=512 routes and DPAS decline through one screen, which tests src[5..8] and op_params[5];
  P5. no sequence-id name is bound to src[5..8], and the sequence-id buffer group is gone (Inkling Task 30b-2,
      llama.cpp-qb76): fattn.cpp read src[5] and src[6] as q_seq_ids and kv_seq_ids, and src[6] is the rel bias table.
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL_DIR = ROOT / "ggml/src/ggml-sycl"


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


FATTN = strip_comments((SYCL_DIR / "fattn.cpp").read_text())
SYCL = strip_comments((SYCL_DIR / "ggml-sycl.cpp").read_text())
COMMON = strip_comments((SYCL_DIR / "common.hpp").read_text())

SEQ_BINDING = re.compile(r"\b(q_seq_ids|kv_seq_ids)\w*\s*=\s*[^;]*->src\[[5-8]\]")
PAGED_BINDING = re.compile(r"\b(block_table\w*|seq_lens\w*|\w*n_seqs)\s*=\s*[^;]*->src\[[5-8]\]")
SNAP_SIG = "struct fa_graph_ptr_snapshot {"
MATCH_SIG = "static bool graph_fa_ptrs_match("
HELPER = "ggml_sycl_fattn_has_rows_rel_or_paged_sources"
HELPER_BODY = ("{ for (int i = 5; i <= 8; ++i) { if (dst->src[i] != nullptr) { return true; } } "
               "return ((const int32_t *) dst->op_params)[5] != 0; }")
D512_SCREEN = r"if \(" + HELPER + r"\(dst\)\) \{ return false; \}"
CALLER_SCREENS = {
    "bool ggml_sycl_fattn_d512_onednn_admissible(": D512_SCREEN,
    "bool ggml_sycl_fattn_d512_tile_admissible(": D512_SCREEN,
    "bool ggml_sycl_fattn_dpas_supported(": r"if \(" + HELPER + r"\(dst\)\) \{ return ggml_sycl_fattn_dpas_decline\(dst, ",
}
DEAD_SETTERS = re.compile(r"\bggml_flash_attn_ext_set_(seq_ids|paged)\s*\(")
SOURCE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".m", ".mm", ".inc")


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def no_paged_binding(*texts: str) -> bool:
    return not any(PAGED_BINDING.search(t) for t in texts)


def no_seq_binding(*texts: str) -> bool:
    return not any(SEQ_BINDING.search(t) for t in texts)


def seq_group_gone(common: str, fattn: str) -> bool:
    return "fattn_seq_id_buffers" not in common and "ggml_sycl_fattn_seq_ids_" not in fattn


def snapshot_has_no_paged(common: str, sycl: str) -> bool:
    snap, match = body(common, SNAP_SIG), body(sycl, MATCH_SIG)
    return bool(snap) and bool(match) and not re.search(r"\b(block_table|seq_lens)\b", snap + match)


def tree_calls_no_dead_setter() -> bool:
    for top in ("src", "ggml", "tests", "tools", "common", "examples"):
        for dirpath, _, files in os.walk(ROOT / top):
            for name in files:
                if name.endswith(SOURCE_EXTS):
                    text = (Path(dirpath) / name).read_text(errors="ignore")
                    if DEAD_SETTERS.search(text):
                        return False
    return True


def one_screen(fattn: str) -> bool:
    if squash(body(fattn, "static bool " + HELPER + "(")) != HELPER_BODY:
        return False
    return all(re.search(p, squash(body(fattn, s))) for s, p in CALLER_SCREENS.items()) and \
        "has_paged_or_multiseq_sources" not in fattn


def test_sources_are_found():
    assert body(COMMON, SNAP_SIG), "struct fa_graph_ptr_snapshot not found in common.hpp"
    assert body(SYCL, MATCH_SIG), "graph_fa_ptrs_match() not found in ggml-sycl.cpp"
    for sig in CALLER_SCREENS:
        assert body(FATTN, sig), f"{sig} not found in fattn.cpp: its signature moved"


def test_p1_no_paged_binding():
    assert no_paged_binding(FATTN, SYCL), "a block table or sequence lengths is still read from src[5..8]"


def test_p2_snapshot_has_no_paged():
    assert snapshot_has_no_paged(COMMON, SYCL)


def test_p3_dead_setters_gone():
    assert not (ROOT / "tests/test-ggml-flash-attn-ext.cpp").exists()
    assert tree_calls_no_dead_setter()


def test_p4_one_screen():
    assert one_screen(FATTN)


def test_p5_no_seq_id_binding():
    """P5. no sequence-id name is bound to src[5..8], and the seq-id buffer group is gone."""
    assert no_seq_binding(FATTN, SYCL)
    assert seq_group_gone(COMMON, FATTN)


def test_mutant_p1():
    assert not no_paged_binding(FATTN + " const ggml_tensor * block_table = dst->src[7]; ", SYCL)
    assert not no_paged_binding(FATTN, SYCL + " const ggml_tensor * seq_lens = node->src[8]; ")
    assert not no_paged_binding(FATTN + " const int actual_n_seqs = dst->src[8] ? (int) dst->src[8]->ne[0] : 1; ", SYCL)


def test_mutant_p2():
    m = COMMON.replace(SNAP_SIG, SNAP_SIG + " const void * block_table = nullptr;", 1)
    assert not snapshot_has_no_paged(m, SYCL)
    m = SYCL.replace("const void * sinks_ptr  = resolve_for_graph(sinks);",
                     "const void * sinks_ptr  = resolve_for_graph(sinks); const void * seq_lens = nullptr;", 1)
    assert m != SYCL and not snapshot_has_no_paged(COMMON, m)


def test_mutant_p3():
    assert DEAD_SETTERS.search("ggml_flash_attn_ext_set_paged(ctx, fa, bt, sl);")
    assert DEAD_SETTERS.search("ggml_flash_attn_ext_set_seq_ids(fa, q, kv);")
    assert not DEAD_SETTERS.search("ggml_flash_attn_ext_set_paged_layout(fa, 1);")


def test_mutant_p4():
    m, n = re.subn(re.escape(HELPER + "(dst)"), "false", FATTN, count=1)
    assert n == 1 and not one_screen(m)
    m, n = re.subn(r"i\s*<=\s*8", "i <= 5", FATTN, count=1)
    assert n == 1 and not one_screen(m)
    helper = body(FATTN, "static bool " + HELPER + "(")
    m = FATTN.replace(helper, helper.replace("dst->src[i] != nullptr", "dst->src[i] == nullptr", 1), 1)
    assert m != FATTN and not one_screen(m)
    dpas = body(FATTN, "bool ggml_sycl_fattn_dpas_supported(")
    m = FATTN.replace(dpas, dpas.replace("if (" + HELPER + "(dst))", "if (!" + HELPER + "(dst))", 1), 1)
    assert m != FATTN and not one_screen(m)


def test_mutant_p5():
    assert not no_seq_binding(FATTN + " const ggml_tensor * kv_seq_ids = dst->src[6]; ", SYCL)
    assert not no_seq_binding(FATTN, SYCL + " const ggml_tensor * q_seq_ids = node->src[5]; ")
    assert not no_seq_binding(FATTN + " params.kv_seq_ids = (const int32_t *) dst->src[6]->data; ", SYCL)
    # The off fields fattn.cpp still writes are not a binding.
    assert no_seq_binding(" params.q_seq_ids = nullptr; params.kv_seq_ids = nullptr; ")
    assert not seq_group_gone(COMMON + " struct fattn_seq_id_buffers { }; ", FATTN)
    assert not seq_group_gone(COMMON, FATTN + " static void ggml_sycl_fattn_seq_ids_free_all() { } ")


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

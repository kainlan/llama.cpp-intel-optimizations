"""Source contract: with flash attention, Inkling's bias is read inside the op, and no dense bias is built
(Inkling Task 30i, llama.cpp-akc9). Host-only: reads sources.

  S1. models/inkling2.cpp's build_layer gathers nothing and names no distance input: it hands the table to
      build_attn (build_output's ggml_get_rows of the output rows is not the bias, so S1 reads build_layer only);
  S2. the rel build_attn overload's flash-attention branch passes a llm_graph_attn_rel and gathers nothing;
  S3. build_attn_mha attaches the rel bias to the FLASH_ATTN_EXT it builds;
  S4. the input builds the distance tensors only without flash attention, the positions only with it (all five
      input names, one mutant per clause).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def block_after(text: str, opener: str) -> str:
    start = text.find(opener)
    if start < 0:
        return ""
    i = text.find("{", start)
    if i < 0:
        return ""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return ""


INKLING = strip_comments((ROOT / "src/models/inkling2.cpp").read_text())
GRAPH = strip_comments((ROOT / "src/llama-graph.cpp").read_text())
REL_OVERLOAD = "llm_graph_context::build_attn(\n        llm_graph_input_mem_hybrid_iswa_rel * inp,"
REL_INPUT = "llm_graph_context::build_inp_mem_hybrid_iswa_rel("
LAYER = "llama_model_inkling2::graph::build_layer("
MHA = "ggml_tensor * llm_graph_context::build_attn_mha("
FA_INPUTS = ('"attn_inp_q_pos"', '"attn_inp_kv_pos"', '"attn_inp_kv_pos_swa"')
DENSE_INPUTS = ('"attn_inp_rel_pos"', '"attn_inp_rel_pos_swa"')


def s1(inkling: str) -> bool:
    layer = block_after(inkling, LAYER)
    return bool(layer) and "ggml_get_rows" not in layer and "self_rel_pos" not in layer and "Vcur, table, sinks," in layer


def s2(graph: str) -> bool:
    fa = block_after(block_after(graph, REL_OVERLOAD), "if (cparams.flash_attn)")
    return bool(fa) and "&rel" in fa and "ggml_get_rows" not in fa


def s3(graph: str) -> bool:
    return "ggml_flash_attn_ext_set_rel_bias(cur, rel->table, rel->q_pos, rel->kv_pos)" in block_after(graph, MHA)


def input_branches(graph: str) -> tuple:
    """The rel input builder's flash-attention branch and its else branch."""
    body = block_after(graph, REL_INPUT)
    fa = block_after(body, "if (cparams.flash_attn)")
    dense = block_after(body[body.find(fa) + len(fa):], "else") if fa else ""
    return fa, dense


def s4_clauses(graph: str) -> dict:
    """With flash attention the branch builds the three position inputs and neither distance input; without it, the
    reverse."""
    fa, dense = input_branches(graph)
    clauses = {"branches found": bool(fa) and bool(dense)}
    for name in FA_INPUTS:
        clauses["fa builds " + name] = name in fa
        clauses["dense omits " + name] = name not in dense
    for name in DENSE_INPUTS:
        clauses["dense builds " + name] = name in dense
        clauses["fa omits " + name] = name not in fa
    return clauses


def s4(graph: str) -> bool:
    return all(s4_clauses(graph).values())


def test_s1():
    assert s1(INKLING)


def test_s2():
    assert s2(GRAPH)


def test_s3():
    assert s3(GRAPH)


def test_s4():
    assert s4(GRAPH)


def test_mutants():
    gather = 'cb(table, "rel_table", il); ggml_get_rows(ctx0, table, rel_pos);'
    assert not s1(INKLING.replace('cb(table, "rel_table", il);', gather, 1))
    assert not s1(INKLING.replace("Vcur, table, sinks,", "Vcur, kq_b, sinks,", 1))
    fa = block_after(block_after(GRAPH, REL_OVERLOAD), "if (cparams.flash_attn)")
    assert not s2(GRAPH.replace(fa, fa.replace("&rel", "nullptr"), 1))
    assert not s3(GRAPH.replace("ggml_flash_attn_ext_set_rel_bias(cur,", "(void)(cur,", 1))
    assert not s4(GRAPH.replace('"attn_inp_kv_pos"', '"attn_inp_kv_pos_x"', 1))
    assert not s1(INKLING.replace('cb(table, "rel_table", il);', 'cb(table, "rel_table", il); inp->self_rel_pos;', 1))
    gather_fa = "llm_graph_attn_rel rel; ggml_get_rows(ctx0, rel_table, rel_table);"
    assert not s2(GRAPH.replace(fa, fa.replace("llm_graph_attn_rel rel;", gather_fa), 1))


def s4_mutants(graph: str) -> dict:
    """One mutant per S4 clause: an input name dropped from the branch that must build it, or added to the branch
    that must not."""
    fa, dense = input_branches(graph)
    mutants = {}
    for name in FA_INPUTS:
        mutants["fa builds " + name] = graph.replace(fa, fa.replace(name, name[:-1] + '_x"'), 1)
        added = dense.replace("{", "{ ggml_set_name(x, %s);" % name, 1)
        mutants["dense omits " + name] = graph.replace(dense, added, 1)
    for name in DENSE_INPUTS:
        mutants["dense builds " + name] = graph.replace(dense, dense.replace(name, name[:-1] + '_x"'), 1)
        added = fa.replace("{", "{ ggml_set_name(x, %s);" % name, 1)
        mutants["fa omits " + name] = graph.replace(fa, added, 1)
    return mutants


def test_s4_mutants():
    mutants = s4_mutants(GRAPH)
    assert len(mutants) == 10
    for clause, mutant in mutants.items():
        assert mutant != GRAPH, clause
        assert not s4(mutant), clause
        # each mutant is killed by its own clause and by no other
        assert [k for k, ok in s4_clauses(mutant).items() if not ok] == [clause]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

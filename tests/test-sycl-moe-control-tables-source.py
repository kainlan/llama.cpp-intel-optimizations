"""Source contract for the MoE inference buffers as the RUNTIME zone's planned MoE CONTROL term.

The expert pointer tables, the ids staging, the compact pointer list and its missing flag are one block of device
memory per device, allocated once at the first graph a device computes (moe_hybrid_init_once). The plan already sizes
them: its control layout (placement_plan::base_context_control_layout) counts one table per expert tensor of the model
at the GPU micro-batch ceiling, and the device's published MoE CONTROL requirement, which the RUNTIME zone's
requirement sums, is that layout's total. These checks pin that the block is that term and nothing else:

The block is sized from the plan's control layout, never from the graph split the first compute sees: a split holds
only its own MUL_MAT_ID nodes, so sizing from it under-counts every expert tensor of a later split and over-counts a
tensor several nodes use. The sizing reads the device's published requirement and gives no block (a WARN that names
it) when that is not the layout's total, so the request can never ask the zone for more than the plan put there.

Host-only text assertions, no SYCL device. llama_test_pytest hands this file to pytest.main(), so the checks live inside
test_*() functions. Checks read COMMENT-STRIPPED, whitespace-normalised text. Each check has a mutation witness that
applies the regression it guards and must make the check fail.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GS_RAW = (ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text()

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


GS = code(GS_RAW)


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


def ordered(text: str, *parts: str) -> bool:
    pos = 0
    for p in parts:
        k = text.find(p, pos)
        if k == -1:
            return False
        pos = k + len(p)
    return bool(text)


def mutate_in(src: str, sig: str, old: str, new: str) -> str:
    """`src` (already code()) with the first `old` inside the function `sig` replaced by `new`."""
    body = fn_body(src, sig)
    assert body and old in body, f"witness anchor {old!r} is not in {sig!r}"
    s = src.find(body, src.find(sig))
    return src[:s] + body.replace(old, new, 1) + src[s + len(body) :]


SIZE_SIG = "static bool ggml_sycl_moe_buffer_params_from_plan(int device, ggml_sycl::moe_buffer_params & params)"
SIZE_CALL = "ggml_sycl_moe_buffer_params_from_plan(device, moe_params)"
INIT_SIG = "static void moe_hybrid_init_once(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph)"
PREALLOC_CALL = "ggml_sycl::moe_preallocate_inference_buffers(device, moe_params)"

LAYOUT = "const ggml_sycl::moe_context_control_layout & layout = plan->base_context_control_layout;"
PLAN = "const auto plan = ggml_sycl_global_plan_owner();"
PUBLISHED = ("const ggml_sycl::moe_control_requirement planned = "
             "ggml_sycl::unified_cache_get_planned_moe_control_requirement(device);")
REFUSE_HEAD = ("if (!layout.valid || layout.table_count == 0 || !planned.valid || "
               "planned.bytes != layout.total_bytes) {")
# Every field the request's arithmetic reads, from the layout: the table count and width, the routed rows and the
# micro-batch ceiling. n_embd sizes nothing the block holds.
FROM_LAYOUT = (
    "params.n_experts = layout.n_expert;",
    "params.n_expert_used = layout.n_expert_used;",
    "params.max_batch = static_cast<int>(layout.n_ubatch);",
    "params.n_moe_layers = static_cast<int>(layout.table_count);",
    "params.n_moe_tensors = 1;",
)
# The graph's own counts must not reach the request any more.
FROM_GRAPH = (
    "moe_params.n_experts = n_experts_per_layer;",
    "moe_params.n_moe_layers = n_moe_layers;",
    "moe_params.n_expert_used = n_experts_used",
    "moe_params.max_batch = 512;",
)


def check_sized_from_plan(gs: str) -> list:
    size = fn_body(gs, SIZE_SIG)
    init = fn_body(gs, INIT_SIG)
    if not size:
        return ["the MoE inference buffers are not sized from the plan: no ggml_sycl_moe_buffer_params_from_plan"]
    if not init:
        return ["moe_hybrid_init_once is missing"]
    out = []
    if not ordered(size, PLAN, LAYOUT, PUBLISHED, REFUSE_HEAD):
        out.append("the sizing does not read the plan's control layout and the device's published requirement first")
    refuse = block_at(size, size.find(REFUSE_HEAD) + len(REFUSE_HEAD) - 1) if REFUSE_HEAD in size else ""
    if "GGML_LOG_WARN(" not in refuse or not refuse.endswith("return false; }"):
        out.append("a device with no planned term for the block is not a WARN that gives no block")
    if not ordered(size, REFUSE_HEAD, *FROM_LAYOUT, "return true; }"):
        out.append("the block's geometry is not the plan's control layout")
    for field in FROM_GRAPH:
        if field in init:
            out.append(f"the graph split's own count reaches the request: {field}")
    if init.count(SIZE_CALL) != 1 or init.count(PREALLOC_CALL) != 1:
        out.append("moe_hybrid_init_once does not size the block from the plan exactly once")
    k = init.find(f"if ({SIZE_CALL}) {{")
    if k == -1 or PREALLOC_CALL not in block_at(init, k):
        out.append("the block is allocated when the plan gave no term for it")
    if gs.count("ggml_sycl::moe_preallocate_inference_buffers(") != 1:
        out.append("the block is allocated somewhere other than moe_hybrid_init_once")
    return out


# ---- the checks on the tree ----


def test_block_is_sized_from_the_plans_control_layout():
    assert check_sized_from_plan(GS) == []


# ---- mutation witnesses: each applies the regression its check guards ----


def test_witness_table_count_from_the_graph_split():
    m = mutate_in(GS, INIT_SIG, "moe_params.n_embd =", "moe_params.n_moe_layers = n_moe_layers; moe_params.n_embd =")
    assert check_sized_from_plan(m)


def test_witness_table_count_not_from_the_layout():
    m = mutate_in(GS, SIZE_SIG, "params.n_moe_layers = static_cast<int>(layout.table_count);",
                  "params.n_moe_layers = 1;")
    assert check_sized_from_plan(m)


def test_witness_published_requirement_not_compared():
    m = mutate_in(GS, SIZE_SIG, " || planned.bytes != layout.total_bytes", "")
    assert check_sized_from_plan(m)


def test_witness_no_term_is_logged_below_warn():
    m = mutate_in(GS, SIZE_SIG, "GGML_LOG_WARN(", "GGML_LOG_INFO(")
    assert check_sized_from_plan(m)


def test_witness_no_term_still_allocates():
    m = mutate_in(GS, SIZE_SIG, "return false; }", "}")
    assert check_sized_from_plan(m)


def test_witness_block_allocated_outside_the_planned_branch():
    k = fn_body(GS, INIT_SIG).find(f"if ({SIZE_CALL}) {{")
    assert k != -1, "witness anchor: the planned branch"
    m = mutate_in(GS, INIT_SIG, f"if ({SIZE_CALL}) {{", f"(void) {SIZE_CALL}; {{")
    assert check_sized_from_plan(m)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

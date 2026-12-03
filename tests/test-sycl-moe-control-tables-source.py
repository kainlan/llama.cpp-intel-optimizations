"""Source contract for the MoE inference buffers as the RUNTIME zone's planned MoE CONTROL term.

The expert pointer tables, the ids staging, the compact pointer list and its missing flag are one block of device
memory per device, allocated once at the first graph a device computes (moe_hybrid_init_once). The plan already sizes
them: its control layout (placement_plan::base_context_control_layout) counts one table per expert tensor of the model
at the GPU micro-batch ceiling, and the device's published MoE CONTROL requirement, which the RUNTIME zone's
requirement sums, is that layout's total. These checks pin that the block is that term and nothing else:

The block is sized from the plan's control layout, never from the graph split the first compute sees: a split holds
only its own MUL_MAT_ID nodes, so sizing from it under-counts every expert tensor of a later split and over-counts a
tensor several nodes use. The sizing reads the device's published requirement and gives no block when that is not the
layout's total, so the request can never ask the zone for more than the plan put there. That is a WARN naming both
figures once a model's plan is published, and silent with none (a hand-built graph runs the init again each time).

Each of the block's requests is a device request in the RUNTIME zone that a miss refuses by name
(must_device, prefer_vram_zone = RUNTIME, forbid_vram_zone_spill): the consumers read the block as device memory, so
it may not land on the host, and the zone counted it, so it may not leave the zones.

The block lives until the last model is released: the cache's last release drops it once, behind the barrier its
device work waited for and after the oneDNN pair, before the drain that frees what the drop queues. A zoned block kept
past that point would hold the arena it lives in, and the release would leave the arena reserved. It is freed nowhere
else, and the free takes the handles out under its lock and drops them after it.

Host-only text assertions, no SYCL device. llama_test_pytest hands this file to pytest.main(), so the checks live inside
test_*() functions. Checks read COMMENT-STRIPPED, whitespace-normalised text. Each check has a mutation witness that
applies the regression it guards and must make the check fail.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GS_RAW = (ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text()
UC_RAW = (ROOT / "ggml/src/ggml-sycl/unified-cache.cpp").read_text()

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
UC = code(UC_RAW)
# The backend's other C++ sources, its tests excluded: a free called from any of them is a second release site.
_NAMED = ("ggml-sycl.cpp", "unified-cache.cpp")
OTHER_SOURCES = [
    code(p.read_text())
    for p in sorted((ROOT / "ggml/src/ggml-sycl").rglob("*"))
    if p.suffix in (".cpp", ".hpp", ".h") and "tests" not in p.relative_to(ROOT).parts and p.name not in _NAMED
]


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
# The refusal warns exactly when a model's plan is published: with none, every hand-built graph would print it.
WARN_GUARD = "if (!plan->entries.empty()) { GGML_LOG_WARN("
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
INIT_PARAM_WRITE_RE = re.compile(r"\bmoe_params\.(\w+) (?:[-+*/]?=)(?!=)")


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
    elif refuse.count("GGML_LOG_WARN(") != 1 or WARN_GUARD not in refuse:
        out.append("the refusal's WARN is not given exactly when a model's plan is published")
    if not ordered(size, REFUSE_HEAD, *FROM_LAYOUT, "return true; }"):
        out.append("the block's geometry is not the plan's control layout")
    for field in FROM_GRAPH:
        if field in init:
            out.append(f"the graph split's own count reaches the request: {field}")
    # From nothing else: besides the plan's sizing the init writes only the embedding width, which sizes nothing the
    # block holds. A write of any other field would size the request from something the zone did not count.
    for field in sorted(set(INIT_PARAM_WRITE_RE.findall(init)) - {"n_embd"}):
        out.append(f"the init writes moe_params.{field}, which sizes the block, outside the plan's sizing")
    if init.count(SIZE_CALL) != 1 or init.count(PREALLOC_CALL) != 1:
        out.append("moe_hybrid_init_once does not size the block from the plan exactly once")
    k = init.find(f"if ({SIZE_CALL}) {{")
    if k == -1 or PREALLOC_CALL not in block_at(init, k):
        out.append("the block is allocated when the plan gave no term for it")
    if gs.count("ggml_sycl::moe_preallocate_inference_buffers(") != 1:
        out.append("the block is allocated somewhere other than moe_hybrid_init_once")
    return out


PREALLOC_SIG = "bool moe_preallocate_inference_buffers(int device_id, const moe_buffer_params & params)"
FREE_SIG = "void moe_free_inference_buffers(int device_id)"
MEMBER_SIG = ("unified_cache_last_release unified_cache::release_for_no_live_model(const char * site, "
              "unified_cache_release_cause cause) noexcept")
ZONED = (
    "req.intent.constraints.must_device = true;",
    "req.intent.constraints.prefer_vram_zone = vram_zone_id::RUNTIME;",
    "req.intent.constraints.forbid_vram_zone_spill = true;",
)
REQUEST_TAIL = "alloc_handle moe_owner{}; if (!unified_alloc(req, &moe_owner) || !moe_owner.ptr) { return false; }"
FREE_CALL = "moe_free_inference_buffers(dev_id);"
BARRIER = "submit_barrier_all().wait();"
PAIR_REFUSED = "return unified_cache_last_release::PAIR_HELD; }"
DRAIN = "process_deferred_frees_public(reclaim_scope::ALL_READY);"
FREE_LOCK = "std::lock_guard<std::mutex> lock(g_moe_buffers_mutex);"
FREE_CALL_RE = re.compile(r"(?<!void )\bmoe_free_inference_buffers\(")


def check_request_zoned(uc: str) -> list:
    body = fn_body(uc, PREALLOC_SIG)
    if not body:
        return ["moe_preallocate_inference_buffers is missing"]
    out = []
    if body.count("alloc_request req{};") != 1 or body.count("unified_alloc(") != 1:
        out.append("the block's buffers are not asked for through the one request")
    if not ordered(body, "alloc_request req{};", "req.intent.role = alloc_role::CONTROL;", *ZONED, REQUEST_TAIL):
        out.append("the block's request is not a device request in the RUNTIME zone that a miss refuses by name")
    for spill in ("vram_zone_id::COUNT", "spill_to_kv_zone_before_raw", "forbid_vram_zone_spill = false"):
        if spill in body:
            out.append(f"the block's request can leave the RUNTIME zone: {spill}")
    # The request reads the last write of each constraint: a second write after the zoned one would override it.
    for field in ("must_device", "prefer_vram_zone", "forbid_vram_zone_spill"):
        if len(re.findall(rf"\breq\.intent\.constraints\.{field} =(?!=)", body)) != 1:
            out.append(f"the block's request does not set {field} exactly once")
    return out


def check_released_at_last_release(uc: str, gs: str, others=None) -> list:
    member = fn_body(uc, MEMBER_SIG)
    free = fn_body(uc, FREE_SIG)
    if not member or not free:
        return ["the cache's last release member or the MoE buffers' free is missing"]
    out = []
    if member.count(FREE_CALL) != 1 or not ordered(member, BARRIER, PAIR_REFUSED, FREE_CALL, DRAIN):
        out.append("the last release does not drop the MoE inference buffers once, behind its barrier and the pair, "
                   "before its drain")
    # Every call in the backend's sources: the definition and the declaration are the two names after "void ".
    sources = (uc, gs, *(OTHER_SOURCES if others is None else others))
    if sum(len(FREE_CALL_RE.findall(src)) for src in sources) != 1:
        out.append("the MoE inference buffers are freed somewhere other than the last release")
    k = free.find(FREE_LOCK)
    locked = block_at(free, free.rfind("{", 0, k)) if k != -1 else ""
    if not locked or locked == free or not ordered(free, "moe_inference_buffers released;", locked):
        out.append("the MoE buffers' free does not take the handles out in a block of its own under its lock")
    elif not ordered(locked, FREE_LOCK, "released = std::move(g_moe_buffers[device_id]);",
                     "g_moe_buffers[device_id] = {};"):
        out.append("the MoE buffers' free does not move the handles out under its lock")
    return out


# ---- the checks on the tree ----


def test_block_is_sized_from_the_plans_control_layout():
    assert check_sized_from_plan(GS) == []


def test_block_request_is_refused_by_name_in_the_runtime_zone():
    assert check_request_zoned(UC) == []


def test_block_is_dropped_at_the_last_release():
    assert check_released_at_last_release(UC, GS) == []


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


def test_witness_no_term_warns_with_no_plan_published():
    assert check_sized_from_plan(mutate_in(GS, SIZE_SIG, "if (!plan->entries.empty()) {", "if (true) {"))


def test_witness_no_term_still_allocates():
    m = mutate_in(GS, SIZE_SIG, "return false; }", "}")
    assert check_sized_from_plan(m)


def test_witness_block_allocated_outside_the_planned_branch():
    k = fn_body(GS, INIT_SIG).find(f"if ({SIZE_CALL}) {{")
    assert k != -1, "witness anchor: the planned branch"
    m = mutate_in(GS, INIT_SIG, f"if ({SIZE_CALL}) {{", f"(void) {SIZE_CALL}; {{")
    assert check_sized_from_plan(m)


def test_witness_geometry_written_after_the_plan():
    m = mutate_in(GS, INIT_SIG, "moe_params.n_embd =", "moe_params.max_batch = 1024; moe_params.n_embd =")
    assert check_sized_from_plan(m)


def test_witness_request_zone_overridden_after_the_zoned_write():
    override = " req.intent.constraints.prefer_vram_zone = vram_zone_id::SCRATCH;"
    m = mutate_in(UC, PREALLOC_SIG, ZONED[2], ZONED[2] + override)
    assert check_request_zoned(m)


def test_witness_request_may_land_on_the_host():
    assert check_request_zoned(mutate_in(UC, PREALLOC_SIG, ZONED[0], ""))


def test_witness_request_outside_the_zones():
    m = mutate_in(UC, PREALLOC_SIG, ZONED[1], "req.intent.constraints.prefer_vram_zone = vram_zone_id::COUNT;")
    assert check_request_zoned(m)


def test_witness_request_may_spill_on_a_miss():
    assert check_request_zoned(mutate_in(UC, PREALLOC_SIG, ZONED[2], ""))


def test_witness_last_release_keeps_the_block():
    assert check_released_at_last_release(mutate_in(UC, MEMBER_SIG, FREE_CALL, ""), GS)


def test_witness_block_dropped_after_the_drain():
    m = mutate_in(UC, MEMBER_SIG, FREE_CALL, "")
    assert check_released_at_last_release(mutate_in(m, MEMBER_SIG, DRAIN, DRAIN + " " + FREE_CALL), GS)


def test_witness_block_dropped_before_the_barrier():
    m = mutate_in(UC, MEMBER_SIG, FREE_CALL, "")
    assert check_released_at_last_release(mutate_in(m, MEMBER_SIG, BARRIER, FREE_CALL + " " + BARRIER), GS)


def test_witness_block_freed_at_another_site():
    m = mutate_in(GS, INIT_SIG, "moe_params.n_embd =", "ggml_sycl::moe_free_inference_buffers(device); "
                  "moe_params.n_embd =")
    assert check_released_at_last_release(UC, m)


def test_witness_block_freed_in_another_source():
    others = OTHER_SOURCES + ["void f() { ggml_sycl::moe_free_inference_buffers(0); }"]
    assert check_released_at_last_release(UC, GS, others)


def test_witness_block_dropped_under_the_lock():
    m = mutate_in(UC, FREE_SIG, "moe_inference_buffers released; {", "{ moe_inference_buffers released;")
    assert check_released_at_last_release(m, GS)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

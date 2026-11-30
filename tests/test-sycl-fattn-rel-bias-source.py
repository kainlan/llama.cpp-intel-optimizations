"""Source contract: Inkling's rel bias reaches only SYCL routes that add it.

Inkling Task 30f (llama.cpp-vuw7) writes it; each arm task through Inkling Task 30h-2 (llama.cpp-baft) widens it.
Host-only: reads sources. The numbers are checked by test-backend-ops (lead GPU step); this checks the wiring:
  R2. ggml_sycl_flash_attn_ext_supported declines a rel op unless ggml_sycl_fattn_rel_routes_ready(dst), and that
      predicate admits only the shape the decode arms take: a single query with F16 K/V at D <= 256;
  R3. the routes with no rel arm are closed to a rel op at dispatch (oneDNN, ESIMD batched, XMX-v1, the forced route,
      paged V2) or refuse one first (the D=512 block);
  R4. every launcher either adds the bias in each kernel it launches (ARMED) or refuses a rel op first; the decode
      arms add it unconditionally, after the softcap block and before slope*mask, each cell's own bias loaded one
      cell ahead like the mask;
  R5. (from Inkling Task 30h-2, llama.cpp-baft) every launcher the supports check can reach is ARMED and the predicate
      is true.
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
# Widened by each arm task: 30f (), 30g-1 (llama.cpp-j0tt) esimd vec, 30g-2 (llama.cpp-bd21) + m1n64 gqa gqa_split,
# 30h-1 (llama.cpp-ork9) + leaf, 30h-2 (llama.cpp-baft) + tile.
ARMED = ("esimd", "vec")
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


# The decline itself, not only its condition: the branch returns false.
SUPPORTS_GATE = re.compile(r"ggml_flash_attn_ext_has_rel_bias\(dst\)\s*&&\s*"
                           r"!ggml_sycl_fattn_rel_routes_ready\(dst\)\s*\)\s*\{\s*return\s+false;")
ROUTES_READY_SIG = "static bool ggml_sycl_fattn_rel_routes_ready("


def supports_gate(fattn: str) -> bool:
    return bool(SUPPORTS_GATE.search(body(fattn, "bool ggml_sycl_flash_attn_ext_supported(")))


def routes_ready_returns(fattn: str) -> list:
    return re.findall(r"\breturn\b[^;]*;", body(fattn, ROUTES_READY_SIG))


def test_r2_supports_gate():
    assert supports_gate(FATTN)


# The predicate admits only what the ARMED launchers take. Inkling Task 30g-1 (llama.cpp-j0tt) armed the decode
# launchers, ESIMD and VEC, which dispatch_ncols runs for a single query with F16 K/V at D <= 256: one return, these
# terms joined by &&, none negated. Inkling Task 30g-2 (llama.cpp-bd21) and 30h-1 (llama.cpp-ork9) keep the shape;
# Inkling Task 30h-2 (llama.cpp-baft) makes the predicate return true and replaces this pin with R5.
DECODE_ONLY_TERMS = (r"Q->ne\[1\]\s*==\s*1\b", r"Q->ne\[0\]\s*<=\s*256\b", r"K->type\s*==\s*GGML_TYPE_F16\b",
                     r"V->type\s*==\s*GGML_TYPE_F16\b")


def routes_ready_decode_only(fattn: str) -> bool:
    returns = routes_ready_returns(fattn)
    if len(returns) != 1 or "||" in returns[0] or "!" in returns[0]:
        return False
    return all(re.search(term, returns[0]) for term in DECODE_ONLY_TERMS)


def test_r2_routes_ready_decode_only():
    assert routes_ready_decode_only(FATTN)


# The exact closing condition of each route lambda: ESIMD batched returns false on a rel op before any other test,
# XMX-v1's admission starts with params.rel.table == nullptr.
LAMBDA_CLOSURES = (
    ("auto can_use_esimd_batched_pp",
     re.compile(r"else\s*\{\s*if\s*\(\s*params\.rel\.table\s*\)\s*\{\s*return\s+false;")),
    ("auto can_use_xmx_v1_runtime", re.compile(r"return\s+params\.rel\.table\s*==\s*nullptr\s*&&")),
)
FORCE_CLOSURE = re.compile(r"if\s*\(\s*force\s*&&\s*params\.rel\.table\s*==\s*nullptr\s*\)\s*\{")
# Anchored on the branch's own if: a dead guard elsewhere that spells the same terms closes nothing.
ONEDNN_CLOSURE = re.compile(r"if\s*\(\s*!safe_decode\s*&&\s*g_sycl_fa_onednn_enabled\s*&&\s*"
                            r"!g_sycl_paged_v2_enabled\s*&&\s*params\.rel\.table\s*==\s*nullptr\s*\)\s*\{")
PAGED_V2_CLOSURE = re.compile(r"if\s*\(\s*g_sycl_paged_v2_enabled\s*&&\s*"
                              r"should_use_paged_attention_v2\(max_context_len\)\s*&&\s*"
                              r"params\.rel\.table\s*==\s*nullptr\s*\)\s*\{")


def closures(fattn: str) -> list:
    dispatch = body(fattn, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    missing = []
    for lam, closure in LAMBDA_CLOSURES:
        if not closure.search(body(dispatch, lam)):
            missing.append(lam)
    if not FORCE_CLOSURE.search(dispatch):
        missing.append("force")
    if not ONEDNN_CLOSURE.search(dispatch):
        missing.append("oneDNN")
    if not PAGED_V2_CLOSURE.search(fattn):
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


# Where a decode arm adds the bias: after its softcap block closes and before its slope*mask, the CPU arm's order
# (ops.cpp), and unconditionally: one whole add statement at the brace depth of the softcap `if` that opens no
# statement of its own (the code before it ends in `;` or `}`), so no block and no brace-less guard holds it. The
# backend-ops decode cases check the numbers, on the ESIMD arm by default and on the VEC arm under
# GGML_SYCL_FA_ESIMD=0; this pins the place.
DECODE_BIAS_ORDER = {
    "esimd": ("esimd_tanh(score)", "score += slope * static_cast<float>(mask_val);"),
    "vec": ("sycl::tanh(dot)", "dot += slope * static_cast<float>(mask_cur);"),
}
# The value added is the cell's bias, loaded one cell ahead like the mask (DECODE_BIAS_ROTATE).
DECODE_BIAS_ADD = {
    "esimd": re.compile(r"\bscore\s*\+=\s*rel_bias_val\s*;"),
    "vec": re.compile(r"\bdot\s*\+=\s*rel_bias_cur\s*;"),
}
SOFTCAP_IF = "if constexpr (use_logit_softcap)"


def scoring_text(name: str) -> str:
    file, sig, kernels = LAUNCHERS[name]
    return body(src(file), kernels[0] if kernels else sig)


def depth(text: str, pos: int) -> int:
    return text.count("{", 0, pos) - text.count("}", 0, pos)


def bias_in_order(text: str, name: str) -> bool:
    softcap, mask = DECODE_BIAS_ORDER[name]
    adds = list(DECODE_BIAS_ADD[name].finditer(text))
    cap, msk = text.find(SOFTCAP_IF), text.find(mask)
    if len(adds) != 1 or min(cap, msk) < 0 or softcap not in body(text, SOFTCAP_IF):
        return False
    bias = adds[0].start()
    opens_nothing = text[:bias].rstrip()[-1:] in (";", "}")
    return cap < bias < msk and depth(text, bias) == depth(text, cap) and opens_nothing


def test_r4_decode_arms_bias_order():
    for name in DECODE_BIAS_ORDER:
        assert bias_in_order(scoring_text(name), name), f"{name}: the bias is not added between softcap and mask"


def bias_order_mutant(name: str, new_add) -> str:
    text = scoring_text(name)
    return DECODE_BIAS_ADD[name].sub(lambda m: new_add(m.group(0)), text, count=1)


def test_mutant_r4_esimd_bias_after_mask():
    _, mask = DECODE_BIAS_ORDER["esimd"]
    text = scoring_text("esimd")
    add = DECODE_BIAS_ADD["esimd"].search(text).group(0)
    m = text.replace(add, "", 1).replace(mask, mask + " " + add, 1)
    assert m != text and not bias_in_order(m, "esimd")


# The bias moved into the softcap block: still after the tanh and before the mask, but added only with a softcap.
def test_mutant_r4_bias_inside_softcap():
    for name, (softcap, _) in DECODE_BIAS_ORDER.items():
        text = scoring_text(name)
        add = DECODE_BIAS_ADD[name].search(text).group(0)
        cap_stmt = re.search(re.escape(softcap) + r"\s*;", text).group(0)
        m = text.replace(add, "", 1).replace(cap_stmt, cap_stmt + " " + add, 1)
        assert m != text and not bias_in_order(m, name), name


# Behind a brace-less guard: same depth, same place, added only with a mask.
def test_mutant_r4_bias_braceless_guard():
    for name in DECODE_BIAS_ORDER:
        guard = "if (mask_base) " if name == "esimd" else "if (maskh) "
        m = bias_order_mutant(name, lambda add: guard + add)
        assert m != scoring_text(name) and not bias_in_order(m, name), name


# The value read and dropped: nothing is added.
def test_mutant_r4_bias_discarded():
    for name in DECODE_BIAS_ORDER:
        m = bias_order_mutant(name, lambda add: "(void) " + add.split("+=")[1].strip())
        assert m != scoring_text(name) and not bias_in_order(m, name), name


# The bias subtracted.
def test_mutant_r4_bias_subtracted():
    for name in DECODE_BIAS_ORDER:
        m = bias_order_mutant(name, lambda add: add.replace("+=", "-=", 1))
        assert m != scoring_text(name) and not bias_in_order(m, name), name


# The one-ahead load: the first cell's bias before the loop (none when the range is empty), the loop's top takes it,
# then the next cell's is loaded under the guard that keeps the index inside the range. A null row reads nothing
# (fattn_rel_bias_at). Each entry: the KV loop's header, the load before it, the take, the guard, the load inside the
# guard.
DECODE_BIAS_ROTATE = {
    "esimd": {
        "loop": re.compile(r"\bfor\s*\(\s*int\s+kv_pos\s*=\s*kv_start\s*;\s*kv_pos\s*<\s*kv_end\s*;\s*\+\+kv_pos\s*\)"
                           r"\s*\{"),
        "first": re.compile(r"\brel_bias_prefetch\s*=\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*kv_start\s*\)\s*;"),
        "take": re.compile(r"\bconst\s+float\s+rel_bias_val\s*=\s*rel_bias_prefetch\s*;"),
        "guard": re.compile(r"\bif\s*\(\s*kv_pos\s*\+\s*1\s*<\s*kv_end\s*\)\s*\{"),
        "ahead": re.compile(r"\brel_bias_prefetch\s*=\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*kv_pos\s*\+\s*1\s*\)\s*;"),
    },
    "vec": {
        "loop": re.compile(r"\bfor\s*\(\s*int\s+kv\s*=\s*0\s*;\s*kv\s*<\s*ne11\s*;\s*\+\+kv\s*\)\s*\{"),
        "first": re.compile(r"\brel_bias_next\s*=\s*ne11\s*>\s*0\s*\?\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*0\s*\)\s*:"
                            r"\s*0\.0f\s*;"),
        "take": re.compile(r"\bconst\s+float\s+rel_bias_cur\s*=\s*rel_bias_next\s*;"),
        "guard": re.compile(r"\bif\s*\(\s*kv\s*\+\s*1\s*<\s*ne11\s*\)\s*\{"),
        "ahead": re.compile(r"\brel_bias_next\s*=\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*kv\s*\+\s*1\s*\)\s*;"),
    },
}
# The dead-cell skip of a decode arm (fattn_mask_is_dead).
DEAD_CELL_SKIP = re.compile(r"\bif\s*\([^;{}]*\bfattn_mask_is_dead\([^)]*\)\s*\)\s*\{\s*continue\s*;\s*\}")


def block_close(text: str, open_brace: int) -> int:
    return open_brace + len(body(text[open_brace:], "{"))


# Each part once; the first load before the loop; the take at the top depth of the loop body; the guard after the take
# and the ahead load inside the guard, both in the loop body; and no `continue` between the body's `{` and the end of
# the ahead load, so every cell, dead or live, loads the next one's bias.
def bias_rotates(text: str, name: str) -> bool:
    found = {part: list(rx.finditer(text)) for part, rx in DECODE_BIAS_ROTATE[name].items()}
    if any(len(m) != 1 for m in found.values()):
        return False
    loop, first, take, guard, ahead = (found[p][0] for p in ("loop", "first", "take", "guard", "ahead"))
    body_open = loop.end() - 1
    body_close = block_close(text, body_open)
    guard_open = guard.end() - 1
    in_body = body_open < take.start() < guard.start() and guard.end() <= body_close
    in_guard = guard_open < ahead.start() and ahead.end() <= block_close(text, guard_open)
    top = depth(text, take.start()) == depth(text, body_open) + 1
    no_skip = not re.search(r"\bcontinue\b", text[body_open:ahead.end()])
    return first.end() <= loop.start() and in_body and in_guard and top and no_skip


def test_r4_decode_arms_bias_rotate():
    for name in DECODE_BIAS_ROTATE:
        assert bias_rotates(scoring_text(name), name), f"{name}: the bias is not loaded one cell ahead"


def rotate_part(text: str, name: str, part: str) -> str:
    return DECODE_BIAS_ROTATE[name][part].search(text).group(0)


# Off by one: the next cell gets this cell's bias.
def test_mutant_r4_bias_ahead_same_cell():
    for name in DECODE_BIAS_ROTATE:
        text = scoring_text(name)
        ahead = DECODE_BIAS_ROTATE[name]["ahead"]
        m = ahead.sub(lambda a: re.sub(r"\s*\+\s*1\s*\)", ")", a.group(0), count=1), text, count=1)
        assert m != text and not bias_rotates(m, name), name


# The take hoisted above the loop: every cell adds the first cell's bias.
def test_mutant_r4_bias_take_hoisted():
    for name in DECODE_BIAS_ROTATE:
        text = scoring_text(name)
        take, loop = rotate_part(text, name, "take"), rotate_part(text, name, "loop")
        m = text.replace(take, "", 1).replace(loop, take + " " + loop, 1)
        assert m != text and not bias_rotates(m, name), name


# The dead-cell skip moved up to just after the take: a dead cell skips the ahead load, and the next live cell adds a
# stale bias.
def test_mutant_r4_bias_skip_before_ahead():
    for name in DECODE_BIAS_ROTATE:
        text = scoring_text(name)
        take, skip = rotate_part(text, name, "take"), DEAD_CELL_SKIP.search(text).group(0)
        m = text.replace(skip, "", 1).replace(take, take + " " + skip, 1)
        assert m != text and not bias_rotates(m, name), name


# The ahead load out of its guard: the last cell reads one past the range.
def test_mutant_r4_bias_ahead_unguarded():
    for name in DECODE_BIAS_ROTATE:
        text = scoring_text(name)
        ahead, guard = rotate_part(text, name, "ahead"), rotate_part(text, name, "guard")
        m = text.replace(ahead, "", 1).replace(guard, ahead + " " + guard, 1)
        assert m != text and not bias_rotates(m, name), name


def test_mutant_r2():
    assert not supports_gate(FATTN.replace("!ggml_sycl_fattn_rel_routes_ready(dst)", "false", 1))


def test_mutant_r2_returns_true():
    m = re.sub(r"(!ggml_sycl_fattn_rel_routes_ready\(dst\)\s*\)\s*\{\s*return\s+)false;", r"\1true;", FATTN, count=1)
    assert m != FATTN and not supports_gate(m)


def routes_ready_mutant(new_return) -> str:
    ready = body(FATTN, ROUTES_READY_SIG)
    old = routes_ready_returns(FATTN)[0]
    return FATTN.replace(ready, ready.replace(old, new_return(old), 1), 1)


def test_mutant_r2_routes_ready_true():
    m = routes_ready_mutant(lambda old: "return true;")
    assert m != FATTN and not routes_ready_decode_only(m)


# a prompt-shaped rel op admitted before a prompt arm exists
def test_mutant_r2_routes_ready_multi_query():
    m = routes_ready_mutant(lambda old: re.sub(r"Q->ne\[1\]\s*==\s*1\s*&&\s*", "", old, count=1))
    assert m != FATTN and not routes_ready_decode_only(m)


def test_mutant_r3():
    m = FATTN.replace("!g_sycl_paged_v2_enabled && params.rel.table == nullptr", "!g_sycl_paged_v2_enabled", 1)
    assert "oneDNN" in closures(m)


def test_mutant_r3_paged_v2_open():
    m = FATTN.replace("should_use_paged_attention_v2(max_context_len) && params.rel.table == nullptr)",
                      "should_use_paged_attention_v2(max_context_len))", 1)
    assert m != FATTN and closures(m) == ["paged V2"]


# The oneDNN branch reopened, with its closure terms moved to a dead guard just above it.
def test_mutant_r3_onednn_dead_guard():
    arm = "if (!safe_decode && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled && params.rel.table == nullptr) {"
    dead = ("const bool unused_guard = g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled && "
            "params.rel.table == nullptr; (void) unused_guard; "
            "if (!safe_decode && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled) {")
    m = FATTN.replace(arm, dead, 1)
    assert m != FATTN and closures(m) == ["oneDNN"]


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
    m = re.sub(r"(if \(D == 512\) \{)\s*GGML_ASSERT\(params\.rel\.table == nullptr && \"[^\"]*\"\);", r"\1", FATTN,
               count=1)
    assert m != FATTN and "D=512" in closures(m)


def test_mutant_r4_gqa_split_no_assert():
    file, sig, _ = LAUNCHERS["gqa_split"]
    text = src(file)
    launcher = body(text, sig)
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", "GGML_ASSERT(true", 1), 1)
    assert m != text and not REFUSAL.search(body(m, sig)[:400])


# The R4 mutant that stays valid after Inkling Task 30h-2 (llama.cpp-baft) arms tile: XMX-v1 never gets an arm
# (llama.cpp-7bwl).
def test_mutant_r4_xmx_v1_no_assert():
    file, sig, _ = LAUNCHERS["xmx_v1"]
    text = src(file)
    launcher = body(text, sig)
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", "GGML_ASSERT(true", 1), 1)
    assert m != text and not REFUSAL.search(body(m, sig)[:400])


# A weakened refusal is no refusal: `|| true` in a launcher's assert and in the D=512 block's assert. The launcher is
# one that never gets an arm (llama.cpp-7bwl), so the mutant stays valid as ARMED grows.
def test_mutant_refusal_weakened():
    file, sig, _ = LAUNCHERS["esimd_batched"]
    text = src(file)
    launcher = body(text, sig)
    weak = "GGML_ASSERT(params.rel.table == nullptr || true"
    m = text.replace(launcher, launcher.replace("GGML_ASSERT(params.rel.table == nullptr", weak, 1), 1)
    assert m != text and REFUSAL.search(launcher[:400]) and not REFUSAL.search(body(m, sig)[:400])
    d512 = FATTN.replace('GGML_ASSERT(params.rel.table == nullptr && "D=512',
                         'GGML_ASSERT(params.rel.table == nullptr || true && "D=512', 1)
    assert d512 != FATTN and "D=512" in closures(d512)


# Checks that the tile launcher's refusal is what R4 sees. When Inkling Task 30h-2 (llama.cpp-baft) arms tile and
# removes the refusal, this mutant no longer removes anything: retarget it at a launcher that still refuses
# (esimd_batched or xmx_v1).
def test_mutant_r4():
    file, sig, _ = LAUNCHERS["tile"]
    text = src(file)
    m = text.replace("params.rel.table == nullptr", "true", 1)
    assert m != text and not REFUSAL.search(body(m, sig)[:400])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

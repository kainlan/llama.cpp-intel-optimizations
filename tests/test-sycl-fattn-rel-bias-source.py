"""Source contract: Inkling's rel bias reaches only SYCL routes that add it.

Inkling Task 30f (llama.cpp-vuw7) writes it; each arm task through Inkling Task 30h-2 (llama.cpp-baft) widens it.
Host-only: reads sources. The numbers are checked by test-backend-ops (lead GPU step); this checks the wiring:
  R2. ggml_sycl_flash_attn_ext_supported declines a rel op unless ggml_sycl_fattn_rel_routes_ready(dst), which is
      true from Inkling Task 30h-2 (llama.cpp-baft, R5);
  R3. the routes with no rel arm are closed to a rel op at dispatch (oneDNN, ESIMD batched, XMX-v1, paged V2, and the
      forced route except for the names in R6) or refuse one first (the D=512 block);
  R4. every launcher either adds the bias in each kernel it launches (ARMED) or refuses a rel op first; the decode
      arms add it unconditionally, after the softcap block and before slope*mask, with the mask's own cell index: one
      cell ahead where the kernel loads the mask one cell ahead (ESIMD, VEC), in place where it reads the mask in place
      (the forced XMX-v2 decode kernels, from the Q head's row); and, from Inkling Task 30h-1 (llama.cpp-ork9), the
      XMX-v2 prompt leaf adds it in the same place, only for a cell inside ne11, from its queries' rows looked up
      before the KV loop; from Inkling Task 30h-1b (llama.cpp-ldk4), only in the leaf instantiation whose
      compile-time flag has_rel the launcher sets from the op's rel table; and, from Inkling Task 30h-2
      (llama.cpp-baft), the tile kernel adds it in the same place from its query's row, in the same way only in the
      instantiation with has_rel set;
  R5. (from Inkling Task 30h-2, llama.cpp-baft) every launcher the supports check can reach is ARMED and the predicate
      is true;
  R6. (from Inkling Task 30g-2, llama.cpp-bd21) a forced rel op takes the GGML_SYCL_FA_FORCE_PATH names whose kernels
      add the bias, and that list never holds "onednn" or "xmx-v1".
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
ARMED = ("esimd", "vec", "m1n64", "gqa", "gqa_split", "leaf", "tile")
# Only the plain refusal counts: `== nullptr)` or `== nullptr && "message")`. A weakened assert (`|| true`) is none.
REFUSAL = re.compile(r"GGML_ASSERT\(\s*params\.rel\.table\s*==\s*nullptr\s*(\)|&&\s*\")")


def armed_in(text: str, name: str) -> bool:
    _, sig, kernels = LAUNCHERS[name]
    launcher = body(text, sig)
    if not launcher or REFUSAL.search(launcher):
        return False
    if name == "esimd":  # the kernel is the launcher's own lambda
        return "fattn_rel_row_at(" in launcher and "fattn_rel_bias_at(" in launcher
    if "params.rel" not in launcher:
        return False
    return all("fattn_rel_row_at(" in body(text, k) and "fattn_rel_bias_at(" in body(text, k) for k in kernels)


def armed(name: str) -> bool:
    return armed_in(src(LAUNCHERS[name][0]), name)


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


def test_r2_supports_gate():
    assert supports_gate(FATTN)


# R5, Inkling Task 30h-2 (llama.cpp-baft): every launcher the supports check can reach adds the bias or refuses a rel
# op, and the routes without an arm are closed at dispatch (R3), so the predicate is true. It replaces 30g-1's pin,
# which held the predicate to the single-query shape the decode arms take.
def routes_ready_is_true(fattn: str) -> bool:
    returns = re.findall(r"\breturn\b[^;]*;", body(fattn, ROUTES_READY_SIG))
    return bool(returns) and all(re.fullmatch(r"return\s+true\s*;", r) for r in returns)


def test_r5_all_armed():
    assert set(ARMED) == set(LAUNCHERS) - set(NEVER_ARMED)
    assert routes_ready_is_true(FATTN)


def test_mutant_r5():
    ready = body(FATTN, ROUTES_READY_SIG)
    m = FATTN.replace(ready, ready.replace("return true;", "return false;", 1), 1)
    assert m != FATTN and not routes_ready_is_true(m)


# a conditional return that re-narrows the predicate ahead of the true one
def test_mutant_r5_conditional():
    ready = body(FATTN, ROUTES_READY_SIG)
    m = FATTN.replace(ready, ready.replace("return true;", "if (dst->src[0]->ne[1] != 1) { return dst->src[0]->ne[0] "
                                           "<= 256; } return true;", 1), 1)
    assert m != FATTN and not routes_ready_is_true(m)


# The exact closing condition of each route lambda: ESIMD batched returns false on a rel op before any other test,
# XMX-v1's admission starts with params.rel.table == nullptr.
LAMBDA_CLOSURES = (
    ("auto can_use_esimd_batched_pp",
     re.compile(r"else\s*\{\s*if\s*\(\s*params\.rel\.table\s*\)\s*\{\s*return\s+false;")),
    ("auto can_use_xmx_v1_runtime", re.compile(r"return\s+params\.rel\.table\s*==\s*nullptr\s*&&")),
)
# The forced route takes a rel op only under a name whose kernels add the bias (R6, Inkling Task 30g-2, llama.cpp-bd21).
FORCE_CLOSURE = re.compile(r"if\s*\(\s*force\s*&&\s*\(\s*params\.rel\.table\s*==\s*nullptr\s*\|\|\s*"
                           r"ggml_sycl_fattn_force_path_takes_rel\(\s*force\s*\)\s*\)\s*\)\s*\{")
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
# backend-ops decode cases check the numbers, on the ESIMD arm by default, on the VEC arm under GGML_SYCL_FA_ESIMD=0,
# and on the XMX-v2 decode kernels under GGML_SYCL_FA_FORCE_PATH (Inkling Task 30g-2, llama.cpp-bd21); this pins the
# place. Each entry: the softcap's tanh and the mask's add statement.
DECODE_BIAS_ORDER = {
    "esimd": ("esimd_tanh(score)", re.compile(r"\bscore\s*\+=\s*slope\s*\*\s*static_cast<float>\(\s*mask_val\s*\)\s*;")),
    "vec": ("sycl::tanh(dot)", re.compile(r"\bdot\s*\+=\s*slope\s*\*\s*static_cast<float>\(\s*mask_cur\s*\)\s*;")),
}
XMX_DECODE_MASK = re.compile(r"\bscore\s*=\s*fattn_mask_apply\(\s*score\s*,\s*slope\s*,\s*maskh\[\s*kv_abs\s*\]\s*\)\s*;")
XMX_DECODE = ("m1n64", "gqa", "gqa_split")
for _name in XMX_DECODE:
    DECODE_BIAS_ORDER[_name] = ("sycl::tanh(score)", XMX_DECODE_MASK)
# The value added: in ESIMD and VEC the cell's bias, loaded one cell ahead like the mask (DECODE_BIAS_ROTATE); in the
# XMX-v2 decode kernels, which read maskh[kv_abs] in place, the bias of the same kv_abs read in place.
DECODE_BIAS_ADD = {
    "esimd": re.compile(r"\bscore\s*\+=\s*rel_bias_val\s*;"),
    "vec": re.compile(r"\bdot\s*\+=\s*rel_bias_cur\s*;"),
}
for _name in XMX_DECODE:
    DECODE_BIAS_ADD[_name] = re.compile(r"\bscore\s*\+=\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*kv_abs\s*\)\s*;")
SOFTCAP_IF = "if constexpr (use_logit_softcap)"


def scoring_text(name: str) -> str:
    file, sig, kernels = LAUNCHERS[name]
    return body(src(file), kernels[0] if kernels else sig)


def depth(text: str, pos: int) -> int:
    return text.count("{", 0, pos) - text.count("}", 0, pos)


def bias_in_order(text: str, name: str) -> bool:
    softcap, mask = DECODE_BIAS_ORDER[name]
    adds = list(DECODE_BIAS_ADD[name].finditer(text))
    masks = list(mask.finditer(text))
    cap = text.find(SOFTCAP_IF)
    if len(adds) != 1 or len(masks) != 1 or cap < 0 or softcap not in body(text, SOFTCAP_IF):
        return False
    msk = masks[0].start()
    bias = adds[0].start()
    opens_nothing = text[:bias].rstrip()[-1:] in (";", "}")
    return cap < bias < msk and depth(text, bias) == depth(text, cap) and opens_nothing


def test_r4_decode_arms_bias_order():
    for name in DECODE_BIAS_ORDER:
        assert bias_in_order(scoring_text(name), name), f"{name}: the bias is not added between softcap and mask"


def bias_order_mutant(name: str, new_add) -> str:
    text = scoring_text(name)
    return DECODE_BIAS_ADD[name].sub(lambda m: new_add(m.group(0)), text, count=1)


def test_mutant_r4_bias_after_mask():
    for name, (_, mask) in DECODE_BIAS_ORDER.items():
        text = scoring_text(name)
        add = DECODE_BIAS_ADD[name].search(text).group(0)
        msk = mask.search(text).group(0)
        m = text.replace(add, "", 1).replace(msk, msk + " " + add, 1)
        assert m != text and not bias_in_order(m, name), name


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


# The XMX-v2 decode kernels (Inkling Task 30g-2, llama.cpp-bd21) read the mask in place, so they read the bias in place:
# no one-ahead load. The add's index is the mask's (DECODE_BIAS_ADD); a cell-local index is the wrong cell.
def test_mutant_r4_xmx_bias_cell_local_index():
    for name in XMX_DECODE:
        m = bias_order_mutant(name, lambda add: add.replace("kv_abs", "kv_local", 1))
        assert m != scoring_text(name) and not bias_in_order(m, name), name


# The row the XMX-v2 decode kernels read: the table is indexed by Q head, and in gqa and split-first one work-group
# holds a K/V head's Q heads, one per sub-group, so the Q head is kv_head * gqa_ratio + q_rel and an inactive sub-group
# (q_rel past the ratio, a query past ne01, a partition past the last) gets an empty row. Each entry: the Q head's
# definition, the row.
ROW_AT = r"fattn_rel_row_at\(\s*rel\s*,\s*head\s*,\s*q_abs\s*,\s*sequence\s*\)"
XMX_DECODE_ROW = {
    "m1n64": (re.compile(r"\bconst\s+int\s+head\s*=\s*hb_id\s*%\s*ne02\s*;"),
              re.compile(r"\bconst\s+fattn_rel_row\s+rel_r\s*=\s*" + ROW_AT + r"\s*;")),
}
for _name in ("gqa", "gqa_split"):
    XMX_DECODE_ROW[_name] = (
        re.compile(r"\bconst\s+int\s+head\s*=\s*kv_head\s*\*\s*gqa_ratio\s*\+\s*q_rel\s*;"),
        re.compile(r"\bconst\s+fattn_rel_row\s+rel_r\s*=\s*active\s*\?\s*" + ROW_AT +
                   r"\s*:\s*fattn_rel_row\s*\{\s*\}\s*;"))


def row_is_q_head(text: str, name: str) -> bool:
    head, row = XMX_DECODE_ROW[name]
    heads, rows = list(head.finditer(text)), list(row.finditer(text))
    one_lookup = text.count("fattn_rel_row_at(") == 1
    return len(heads) == 1 and len(rows) == 1 and one_lookup and heads[0].end() <= rows[0].start()


def test_r4_xmx_decode_row():
    for name in XMX_DECODE:
        assert row_is_q_head(scoring_text(name), name), f"{name}: the bias row is not the Q head's"


# The K/V head's row instead of the Q head's.
def test_mutant_r4_xmx_row_kv_head():
    for name in XMX_DECODE:
        text = scoring_text(name)
        m = text.replace("fattn_rel_row_at(rel, head,", "fattn_rel_row_at(rel, kv_head,", 1)
        assert m != text and not row_is_q_head(m, name), name


# The Q head computed as if each K/V head had one Q head.
def test_mutant_r4_xmx_row_head_unscaled():
    for name in ("gqa", "gqa_split"):
        text = scoring_text(name)
        m = re.sub(r"kv_head\s*\*\s*gqa_ratio\s*\+\s*q_rel", "kv_head + q_rel", text, count=1)
        assert m != text and not row_is_q_head(m, name), name


# An inactive sub-group's row looked up anyway: its head may be past ne02.
def test_mutant_r4_xmx_row_inactive():
    for name in ("gqa", "gqa_split"):
        text = scoring_text(name)
        m = re.sub(r"active\s*\?\s*(" + ROW_AT + r")\s*:\s*fattn_rel_row\s*\{\s*\}", r"\1", text, count=1)
        assert m != text and not row_is_q_head(m, name), name


# The XMX-v2 launchers, the decode ones and the prompt leaf's, hand the op's rel args to their kernel: a copy for the
# by-value capture, passed just before the nd_item. The leaf's joined in Inkling Task 30h-1 (llama.cpp-ork9).
XMX_LAUNCHER_REL = (re.compile(r"\bconst\s+fattn_rel_args\s+rel\s*=\s*params\.rel\s*;"),
                    re.compile(r"\bnb33\s*,\s*(?:packed_batch_stride\s*,\s*packed_head_stride\s*,\s*"
                               r"packed_block_stride\s*,\s*n_partitions\s*,\s*)?rel\s*,\s*item\s*,"))
XMX_LAUNCHERS = XMX_DECODE + ("leaf",)


def launcher_passes_rel(text: str, name: str) -> bool:
    launcher = body(text, LAUNCHERS[name][1])
    return all(len(rx.findall(launcher)) == 1 for rx in XMX_LAUNCHER_REL)


def test_r4_xmx_launchers_pass_rel():
    text = src("fattn-xmx-f16-v2.hpp")
    for name in XMX_LAUNCHERS:
        assert launcher_passes_rel(text, name), f"{name}: the launcher does not pass params.rel to its kernel"


# An empty rel args passed in place of the op's.
def test_mutant_r4_xmx_launcher_empty_rel():
    text = src("fattn-xmx-f16-v2.hpp")
    for name in XMX_LAUNCHERS:
        launcher = body(text, LAUNCHERS[name][1])
        new = re.sub(r"\brel\s*,\s*item\s*,", "fattn_rel_args{}, item,", launcher, count=1)
        m = text.replace(launcher, new, 1)
        assert m != text and not launcher_passes_rel(m, name), name


# The XMX-v2 prompt leaf, Inkling Task 30h-1 (llama.cpp-ork9). A lane holds one cell of the sub-group's TM query rows,
# so the leaf looks up the TM rows once, before the KV loop, from the absolute query index and the Q head (a query past
# ne01 gets the empty row), and adds row r's bias of the lane's absolute cell after the softcap block and before the
# mask, as the only statement of the guard that keeps the cell inside ne11 (rel.kv_pos holds ne11 cells). Each part
# once. From Inkling Task 30h-1b (llama.cpp-ldk4) the lookup loop and the guard are each the whole of an
# `if constexpr (has_rel)` block (HAS_REL_IF), and the guard's block stands where the guard stood.
LEAF_PARTS = {
    "row": re.compile(r"\bfor\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*TM\s*;\s*\+\+r\s*\)\s*\{\s*"
                      r"rel_rows\[r\]\s*=\s*fattn_rel_row_at\(\s*rel\s*,\s*head\s*,\s*ic0\s*\+\s*sg_q_base\s*\+\s*r"
                      r"\s*,\s*sequence\s*\)\s*;\s*\}"),
    "loop": re.compile(r"\bfor\s*\(\s*int\s+kv_start\s*=\s*0\s*;"),
    "guard": re.compile(r"\bif\s*\(\s*kv_start\s*\+\s*kv_col\s*\+\s*lane\s*<\s*ne11\s*\)\s*\{"),
    "add": re.compile(r"\blane_QK\[r\]\s*\+=\s*fattn_rel_bias_at\(\s*rel_rows\[r\]\s*,\s*kv_start\s*\+\s*kv_col\s*\+"
                      r"\s*lane\s*\)\s*;"),
    "mask": re.compile(r"\blane_QK\[r\]\s*=\s*fattn_mask_apply\("),
}
LEAF_SOFTCAP = "logit_softcap * sycl::tanh(lane_QK[r])"
HAS_REL_IF = re.compile(r"\bif\s+constexpr\s*\(\s*has_rel\s*\)\s*\{")
PRAGMA_UNROLL = re.compile(r"^#\s*pragma\s+unroll\s+")


def rel_if_blocks(text: str) -> list:
    return [(m.start(), m.end(), block_close(text, m.end() - 1)) for m in HAS_REL_IF.finditer(text)]


# The text inside a block, between its `{` and its `}`.
def block_inner(text: str, block: tuple) -> str:
    _, open_end, close = block
    return text[open_end:close - 1].strip()


# The lookup's block holds only the (unrolled) row loop and closes before the KV loop; the add's block holds only the
# guard, which holds only the add, and stands at the softcap's depth between the softcap block and the mask, opening no
# statement of its own.
def leaf_bias_in_place(text: str) -> bool:
    found = {part: list(rx.finditer(text)) for part, rx in LEAF_PARTS.items()}
    if any(len(m) != 1 for m in found.values()) or text.count("fattn_rel_bias_at(") != 1:
        return False
    row, loop, guard, add, mask = (found[p][0] for p in ("row", "loop", "guard", "add", "mask"))
    blocks = rel_if_blocks(text)
    cap = text.find(SOFTCAP_IF)
    if len(blocks) != 2 or cap < 0 or LEAF_SOFTCAP not in body(text, SOFTCAP_IF):
        return False
    row_block, add_block = blocks
    cap_close = block_close(text, text.find("{", cap))
    guard_close = block_close(text, guard.end() - 1)
    row_alone = PRAGMA_UNROLL.sub("", block_inner(text, row_block), count=1) == row.group(0)
    looked_up = row_alone and row_block[2] <= loop.start()
    guard_alone = block_inner(text, add_block) == text[guard.start():guard_close]
    alone = text[guard.end():add.start()].strip() == "" and text[add.end():guard_close - 1].strip() == ""
    opens_nothing = text[:add_block[0]].rstrip()[-1:] in (";", "}")
    level = depth(text, add_block[0]) == depth(text, cap)
    placed = cap_close <= add_block[0] and add_block[2] <= mask.start() and level
    return looked_up and guard_alone and alone and opens_nothing and placed


def test_r4_leaf_bias_in_place():
    assert leaf_bias_in_place(scoring_text("leaf"))


def leaf_part(text: str, part: str) -> str:
    return LEAF_PARTS[part].search(text).group(0)


def leaf_guard_block(text: str) -> str:
    guard = LEAF_PARTS["guard"].search(text)
    return text[guard.start():block_close(text, guard.end() - 1)]


# The add's `if constexpr (has_rel)` block, which holds the guard. Inkling Task 30h-1b (llama.cpp-ldk4)
def leaf_add_block(text: str) -> str:
    block = rel_if_blocks(text)[1]
    return text[block[0]:block[2]]


def leaf_move_guard(text: str, anchor: str, before: bool) -> str:
    block = leaf_add_block(text)
    m = text.replace(block, "", 1)
    return m.replace(anchor, block + " " + anchor if before else anchor + " " + block, 1)


LEAF_MUTANTS = {
    # added after the mask, where the dead-cell -FLT_MAX would no longer hold
    "after mask": lambda t: leaf_move_guard(t, "if (kv_start + kv_col + lane >= ne11)", before=True),
    # added only with a softcap
    "inside softcap": lambda t: leaf_move_guard(t, LEAF_SOFTCAP + ";", before=False),
    "subtracted": lambda t: t.replace(leaf_part(t, "add"), leaf_part(t, "add").replace("+=", "-=", 1), 1),
    # the last tile's lanes past ne11 read rel.kv_pos out of range
    "unguarded": lambda t: t.replace(leaf_guard_block(t), leaf_part(t, "add"), 1),
    "guard widened": lambda t: t.replace(leaf_part(t, "guard"), leaf_part(t, "guard").replace("<", "<=", 1), 1),
    # every row of the sub-group reads its first query's row
    "first row": lambda t: t.replace(leaf_part(t, "add"), leaf_part(t, "add").replace("rel_rows[r]", "rel_rows[0]"), 1),
    # the tile's cell index instead of the op's
    "cell-local": lambda t: t.replace(leaf_part(t, "add"), leaf_part(t, "add").replace("kv_start + ", "", 1), 1),
    # the query index within the work-group's block instead of the op's
    "row query local": lambda t: t.replace(leaf_part(t, "row"), leaf_part(t, "row").replace("ic0 + ", "", 1), 1),
    "row kv head": lambda t: t.replace(leaf_part(t, "row"), leaf_part(t, "row").replace("head", "kv_head", 1), 1),
    # only the first query's row looked up; the others stay empty
    "row loop short": lambda t: t.replace(leaf_part(t, "row"), leaf_part(t, "row").replace("r < TM", "r < 1", 1), 1),
}


def test_mutant_r4_leaf():
    text = scoring_text("leaf")
    for name, mutate in LEAF_MUTANTS.items():
        m = mutate(text)
        assert m != text and not leaf_bias_in_place(m), name


# Inkling Task 30h-1b (llama.cpp-ldk4). The leaf compiles the rel arm only into an instantiation with its compile-time
# flag has_rel set, and the launcher sets the flag exactly for an op that carries a rel table: an op without one, such
# as GPT-OSS's prompt attention, runs a leaf with no rel rows and no per-cell add, as before Inkling Task 30h-1
# (llama.cpp-ork9). Inkling Task 30h-2 (llama.cpp-baft) arms the tile kernel the same way from the start: the runtime
# arm cost GPT-OSS D=64 prompt FA 1.4% on the B50 in the leaf (llama.cpp-ldk4), with no rel table in the op.
# Each flagged launcher: its launch helper's name and its kernel's last template argument before the flag.
FLAGGED = {
    "leaf": ("run_leaf", "kv_v8"),
    "tile": ("run_tile", "Q_type"),
}
# No default: a call site that leaves the flag out does not compile, rather than silently dropping a rel op's bias.
REL_FLAG = re.compile(r",\s*bool\s+has_rel\s*>$")


def kernel_sig(name: str) -> str:
    return LAUNCHERS[name][2][0]


def kernel_name(name: str) -> str:
    return kernel_sig(name)[len("static void "):-1]


# (a) The kernel's template parameters end with the rel flag, which has no default.
def kernel_template_params(text: str, name: str) -> str:
    sig = text.find(kernel_sig(name))
    start = text.rfind("template <", 0, sig)
    return text[start:sig].strip() if sig >= 0 and start >= 0 else ""


def kernel_has_rel_flag(text: str, name: str) -> bool:
    return bool(REL_FLAG.search(kernel_template_params(text, name)))


def flag_dropped(text: str, name: str) -> str:
    params = kernel_template_params(text, name)
    return text.replace(params, REL_FLAG.sub(">", params, count=1), 1)


def flag_defaulted(text: str, name: str) -> str:
    params = kernel_template_params(text, name)
    return text.replace(params, REL_FLAG.sub(", bool has_rel = false>", params, count=1), 1)


def test_r4_leaf_rel_flag():
    assert kernel_has_rel_flag(src("fattn-xmx-f16-v2.hpp"), "leaf")


def test_mutant_r4_leaf_rel_flag_dropped():
    text = src("fattn-xmx-f16-v2.hpp")
    m = flag_dropped(text, "leaf")
    assert m != text and not kernel_has_rel_flag(m, "leaf")


def test_mutant_r4_leaf_rel_flag_defaulted():
    text = src("fattn-xmx-f16-v2.hpp")
    m = flag_defaulted(text, "leaf")
    assert m != text and not kernel_has_rel_flag(m, "leaf")


# (b) The rows are declared once, 30h-1's array of TM rows in the has_rel instantiation and an empty struct in the
# other, and every other use of the rows, of the op's rel args or of a fattn_rel_ name sits inside one of the two
# `if constexpr (has_rel)` blocks, the lookup's and the add's. The declaration's span starts at the empty struct.
LEAF_REL_DECL = re.compile(r"std::conditional_t<\s*has_rel\s*,\s*fattn_rel_row\[\s*TM\s*\]\s*,\s*"
                           r"fattn_rel_no_rows\s*>\s+rel_rows\s*;")
LEAF_REL_DECL_SPAN = re.compile(r"\bstruct\s+fattn_rel_no_rows\s*\{\s*\}\s*;\s*\[\[maybe_unused\]\]\s*" +
                                LEAF_REL_DECL.pattern)
LEAF_REL_USE = re.compile(r"\brel_rows\b|\brel\b|\bfattn_rel_\w+")


def leaf_rel_compiled_out(text: str) -> bool:
    decls = list(LEAF_REL_DECL_SPAN.finditer(text))
    blocks = rel_if_blocks(text)
    if len(decls) != 1 or len(blocks) != 2:
        return False
    decl = decls[0]
    for use in LEAF_REL_USE.finditer(text):
        if decl.start() <= use.start() < decl.end():
            continue
        if not any(open_end <= use.start() < close for _, open_end, close in blocks):
            return False
    return decl.end() <= blocks[0][0]


def test_r4_leaf_rel_compiled_out():
    assert leaf_rel_compiled_out(scoring_text("leaf"))


def rel_if_unwrap(text: str, index: int) -> str:
    block = rel_if_blocks(text)[index]
    return text[:block[0]] + block_inner(text, block) + text[block[2]:]


def after_decl(text: str, decl_span, stmt: str) -> str:
    decl = decl_span.search(text)
    return text[:decl.end()] + " " + stmt + text[decl.end():]


LEAF_REL_MUTANTS = {
    # Inkling Task 30h-1's runtime arm: the add compiled into every instantiation
    "add unwrapped": lambda t: rel_if_unwrap(t, 1),
    "rows unwrapped": lambda t: rel_if_unwrap(t, 0),
    # a runtime test of the table in place of the flag: both instantiations carry the arm
    "flag runtime": lambda t: HAS_REL_IF.sub("if (rel.table != nullptr) {", t),
    "flag true": lambda t: HAS_REL_IF.sub("if constexpr (true) {", t),
    # TM rows held by the instantiation that never reads them
    "rows full": lambda t: LEAF_REL_DECL.sub("fattn_rel_row rel_rows[TM];", t, count=1),
    # a type-only declaration hoisted out of the blocks: TM rows in every instantiation under another name
    "rel_spare": lambda t: after_decl(t, LEAF_REL_DECL_SPAN, "fattn_rel_row rel_spare[TM];"),
}


def test_mutant_r4_leaf_rel_compiled_out():
    text = scoring_text("leaf")
    for name, mutate in LEAF_REL_MUTANTS.items():
        m = mutate(text)
        assert m != text and not leaf_rel_compiled_out(m), name


# (c) The launcher picks a tag from the op's rel table, std::true_type exactly when the op carries one, and runs the
# kernel's has_rel instantiation, passing the op's rel args (copied once from params.rel), under
# `if constexpr (has_rel)`, and the other one, passing an empty fattn_rel_args built in the kernel, in its else.
LAUNCH_REL_COPY = re.compile(r"\bconst\s+fattn_rel_args\s+rel\s*=\s*params\.rel\s*;")
LAUNCH_FLAG = re.compile(r"\bconstexpr\s+bool\s+has_rel\s*=\s*decltype\(\s*rel_tag\s*\)::value\s*;")
LAUNCH_ARG = {True: re.compile(r"\bnb33\s*,\s*rel\s*,\s*item\s*,"),
              False: re.compile(r"\bnb33\s*,\s*fattn_rel_args\{\}\s*,\s*item\s*,")}


def launch_pick(name: str):
    run = FLAGGED[name][0]
    return re.compile(r"\bif\s*\(\s*rel\.table\s*!=\s*nullptr\s*\)\s*\{\s*" + run + r"\(\s*std::true_type\{\}\s*\)"
                      r"\s*;\s*\}\s*else\s*\{\s*" + run + r"\(\s*std::false_type\{\}\s*\)\s*;\s*\}")


def launch_inst(name: str, flag: bool):
    last = FLAGGED[name][1]
    return re.compile(r"\b" + kernel_name(name) + r"<[^;(]*,\s*" + last + r"\s*,\s*" + ("true" if flag else "false")
                      + r"\s*>\s*\(")


def launcher_text(text: str, name: str) -> str:
    return body(text, LAUNCHERS[name][1])


# The launcher's `if constexpr (has_rel)` block and the else block right after it, as {True: text, False: text}.
def launch_arms(text: str, name: str) -> dict:
    launcher = launcher_text(text, name)
    ifs = list(HAS_REL_IF.finditer(launcher))
    if len(ifs) != 1:
        return {}
    close = block_close(launcher, ifs[0].end() - 1)
    other = re.match(r"\s*else\s*\{", launcher[close:])
    if not other:
        return {}
    other_open = close + other.end() - 1
    return {True: launcher[ifs[0].end():close], False: launcher[other_open + 1:block_close(launcher, other_open)]}


def launch_picks_flag(text: str, name: str) -> bool:
    launcher = launcher_text(text, name)
    arms = launch_arms(text, name)
    two_inst = launcher.count(kernel_name(name) + "<") == 2
    two_calls = len(re.findall(r"\b" + FLAGGED[name][0] + r"\(", launcher)) == 2
    picked = all(len(rx.findall(launcher)) == 1 for rx in (LAUNCH_REL_COPY, LAUNCH_FLAG, launch_pick(name)))
    armed = bool(arms) and all(len(rx.findall(arms[flag])) == 1 for flag in (True, False)
                               for rx in (launch_inst(name, flag), LAUNCH_ARG[flag]))
    return two_inst and two_calls and picked and armed and launch_arms_separate(arms)


# Each arm submits its own kernel lambda: one parallel_for per arm, so the if constexpr chooses between two lambdas and
# the non-rel one never names rel (see launch_one_lambda).
def launch_arms_separate(arms: dict) -> bool:
    return bool(arms) and all(arms[flag].count("parallel_for(") == 1 for flag in (True, False))


def launch_mutant(text: str, name: str, old: str, new: str) -> str:
    launcher = launcher_text(text, name)
    return text.replace(launcher, launcher.replace(old, new), 1)


def launch_mutant_re(text: str, name: str, pattern: str, new: str) -> str:
    launcher = launcher_text(text, name)
    return text.replace(launcher, re.sub(pattern, new, launcher), 1)


# The two arms folded into one parallel_for whose kernel lambda holds the `if constexpr (has_rel)` / else pair: a lambda
# captures what a discarded if-constexpr branch names ([expr.prim.lambda.capture]), so the non-rel kernel would capture
# the op's rel args again (30h-1b's register cost), although each arm still names its own instantiation.
KERNEL_LAMBDA = re.compile(r"\[=\]\(\s*sycl::nd_item<3>\s+item\s*\)\s*\[\[[^\]]*\]\]\s*\{")


def launch_one_lambda(text: str, name: str) -> str:
    launcher = launcher_text(text, name)
    rel_if = HAS_REL_IF.search(launcher)
    close = block_close(launcher, rel_if.end() - 1)
    other_open = close + re.match(r"\s*else\s*\{", launcher[close:]).end() - 1
    other_close = block_close(launcher, other_open)
    parts = {}
    for flag, arm in ((True, launcher[rel_if.end():close - 1]), (False, launcher[other_open + 1:other_close - 1])):
        lam = KERNEL_LAMBDA.search(arm)
        body_close = block_close(arm, lam.end() - 1)
        parts[flag] = (arm[:lam.end()], arm[lam.end():body_close - 1], arm[body_close - 1:])
    head, inner_true, tail = parts[True]
    one = (head + " if constexpr (has_rel) {" + inner_true + "} else {" + parts[False][1] + "} " + tail)
    return text.replace(launcher, launcher[:rel_if.start()] + one + launcher[other_close:], 1)


def launch_mutants(name: str) -> dict:
    last = FLAGGED[name][1]
    return {
        # every op on the rel instantiation
        "hard true": lambda t: launch_mutant(t, name, "std::false_type{}", "std::true_type{}"),
        # every op on the instantiation without the arm: a rel op loses its bias
        "hard false": lambda t: launch_mutant(t, name, "std::true_type{}", "std::false_type{}"),
        "inverted": lambda t: launch_mutant(t, name, "rel.table != nullptr", "rel.table == nullptr"),
        # the tag picked, then ignored by the launch
        "flag ignored": lambda t: launch_mutant(t, name, "if constexpr (has_rel)", "if constexpr (true)"),
        # a rel op on the instantiation without the arm
        "rel arm unflagged": lambda t: launch_mutant_re(t, name, r"\b" + last + r"\s*,\s*true\s*>", last + ", false>"),
        # the rel instantiation handed empty rel args: it adds nothing
        "rel arm empty args": lambda t: launch_mutant_re(t, name, r"\bnb33\s*,\s*rel\s*,\s*item\s*,",
                                                         "nb33, fattn_rel_args{}, item,"),
        # the launcher's rel args never taken from the op: the rel instantiation adds nothing
        "rel copy empty": lambda t: launch_mutant(t, name, "const fattn_rel_args rel = params.rel;",
                                                  "const fattn_rel_args rel = {};"),
        "one lambda": lambda t: launch_one_lambda(t, name),
    }


def test_r4_leaf_launch_picks_flag():
    assert launch_picks_flag(src("fattn-xmx-f16-v2.hpp"), "leaf")


def test_mutant_r4_leaf_launch_picks_flag():
    text = src("fattn-xmx-f16-v2.hpp")
    for mutant, mutate in launch_mutants("leaf").items():
        m = mutate(text)
        assert m != text and not launch_picks_flag(m, "leaf"), mutant


# (d) The kernel without the flag never names the op's rel args, so it captures none of them: its arm holds its own
# kernel lambda, and that arm never names rel.
def launch_no_rel_capture(text: str, name: str) -> bool:
    arms = launch_arms(text, name)
    return launch_arms_separate(arms) and not re.search(r"\brel\b", arms[False])


def no_rel_capture_mutants(text: str, name: str) -> dict:
    other = launch_arms(text, name)[False]
    kernel = kernel_name(name) + "<"
    passed = re.sub(r"\bfattn_rel_args\{\}\s*,\s*item\s*,", "rel, item,", other, count=1)
    return {
        "rel passed": text.replace(other, passed, 1),
        "rel named": text.replace(other, other.replace(kernel, "(void) rel; " + kernel, 1), 1),
        "one lambda": launch_one_lambda(text, name),
    }


def test_r4_leaf_launch_no_rel_capture():
    assert launch_no_rel_capture(src("fattn-xmx-f16-v2.hpp"), "leaf")


def test_mutant_r4_leaf_launch_no_rel_capture():
    text = src("fattn-xmx-f16-v2.hpp")
    for mutant, m in no_rel_capture_mutants(text, "leaf").items():
        assert m != text and not launch_no_rel_capture(m, "leaf"), mutant


# The tile kernel, Inkling Task 30h-2 (llama.cpp-baft). A sub-group holds one query row (q_idx) at a time, and its
# lanes the cells k_idx of the KV batch at kv_start; every such cell is inside ne11 (k_idx < kv_count). The q_idx loop
# sits inside the kv_start loop, so the kernel looks up the query's row once per q_idx in each KV batch, after the skip
# of a query past ne01 and before the KV-tile (k_tile) loop, from the absolute query index and the Q head, and adds the
# row's bias of the absolute cell after the softcap block and before the mask.
# As in the leaf (Inkling Task 30h-1b, llama.cpp-ldk4) the row exists only in the has_rel instantiation: the lookup and
# the add are each the whole of an `if constexpr (has_rel)` block, and the row is an empty struct otherwise. Each part
# once.
TILE_PARTS = {
    "q_loop": re.compile(r"\bfor\s*\(\s*int\s+q_idx\s*=\s*sg_id\s*;\s*q_idx\s*<\s*ncols\s*;"),
    "skip": re.compile(r"\bif\s*\(\s*ic0\s*\+\s*q_idx\s*>=\s*ne01\s*\)\s*continue\s*;"),
    "row": re.compile(r"\brel_r\s*=\s*fattn_rel_row_at\(\s*rel\s*,\s*head\s*,\s*ic0\s*\+\s*q_idx\s*,\s*sequence\s*\)"
                      r"\s*;"),
    "k_loop": re.compile(r"\bfor\s*\(\s*int\s+k_tile\s*=\s*0\s*;"),
    "add": re.compile(r"\bdot\s*\+=\s*fattn_rel_bias_at\(\s*rel_r\s*,\s*kv_start\s*\+\s*k_idx\s*\)\s*;"),
    "mask": re.compile(r"\bdot\s*=\s*fattn_mask_apply\("),
}
TILE_SOFTCAP_IF = "if (use_logit_softcap)"
TILE_SOFTCAP = "logit_softcap * sycl::tanh(dot)"
TILE_REL_DECL = re.compile(r"std::conditional_t<\s*has_rel\s*,\s*fattn_rel_row\s*,\s*fattn_rel_no_row\s*>\s+rel_r\s*;")
TILE_REL_DECL_SPAN = re.compile(r"\bstruct\s+fattn_rel_no_row\s*\{\s*\}\s*;\s*\[\[maybe_unused\]\]\s*"
                                + TILE_REL_DECL.pattern)
TILE_REL_USE = re.compile(r"\brel_r\b|\brel\b|\bfattn_rel_\w+")


# The row's declaration and its lookup's block sit in the q_idx loop's body after the skip and before the KV-tile loop;
# the add's block holds only the add and stands at the softcap's depth between the softcap block and the mask, opening
# no statement of its own.
def tile_bias_in_place(text: str) -> bool:
    found = {part: list(rx.finditer(text)) for part, rx in TILE_PARTS.items()}
    decls = list(TILE_REL_DECL_SPAN.finditer(text))
    if any(len(m) != 1 for m in found.values()) or len(decls) != 1:
        return False
    if text.count("fattn_rel_bias_at(") != 1 or text.count("fattn_rel_row_at(") != 1:
        return False
    q_loop, skip, row, k_loop, add, mask = (found[p][0] for p in ("q_loop", "skip", "row", "k_loop", "add", "mask"))
    blocks = rel_if_blocks(text)
    cap = text.find(TILE_SOFTCAP_IF)
    if len(blocks) != 2 or cap < 0 or TILE_SOFTCAP not in body(text, TILE_SOFTCAP_IF):
        return False
    row_block, add_block = blocks
    q_open = text.find("{", q_loop.end())
    q_close = block_close(text, q_open)
    looked_up = (q_open < skip.start() and skip.end() <= decls[0].start() and decls[0].end() <= row_block[0]
                 and block_inner(text, row_block) == row.group(0) and row_block[2] <= k_loop.start() < q_close)
    cap_close = block_close(text, text.find("{", cap))
    alone = block_inner(text, add_block) == add.group(0)
    opens_nothing = text[:add_block[0]].rstrip()[-1:] in (";", "}")
    level = depth(text, add_block[0]) == depth(text, cap)
    placed = cap_close <= add_block[0] and add_block[2] <= mask.start() and level and mask.end() < q_close
    return looked_up and alone and opens_nothing and placed


# Every use of the row, of the op's rel args or of a fattn_rel_ name sits in the row's declaration or inside one of the
# two `if constexpr (has_rel)` blocks.
def tile_rel_compiled_out(text: str) -> bool:
    decls = list(TILE_REL_DECL_SPAN.finditer(text))
    blocks = rel_if_blocks(text)
    if len(decls) != 1 or len(blocks) != 2:
        return False
    decl = decls[0]
    for use in TILE_REL_USE.finditer(text):
        if decl.start() <= use.start() < decl.end():
            continue
        if not any(open_end <= use.start() < close for _, open_end, close in blocks):
            return False
    return decl.end() <= blocks[0][0]


def test_r4_tile_rel_flag():
    assert kernel_has_rel_flag(src("fattn-tile-f16.hpp"), "tile")


def test_mutant_r4_tile_rel_flag():
    text = src("fattn-tile-f16.hpp")
    for mutant, m in (("dropped", flag_dropped(text, "tile")), ("defaulted", flag_defaulted(text, "tile"))):
        assert m != text and not kernel_has_rel_flag(m, "tile"), mutant


def test_r4_tile_bias_in_place():
    assert tile_bias_in_place(scoring_text("tile"))


def tile_part(text: str, part: str) -> str:
    return TILE_PARTS[part].search(text).group(0)


def tile_add_block(text: str) -> str:
    block = rel_if_blocks(text)[1]
    return text[block[0]:block[2]]


def tile_move_add(text: str, anchor: str, before: bool) -> str:
    block = tile_add_block(text)
    m = text.replace(block, "", 1)
    return m.replace(anchor, block + " " + anchor if before else anchor + " " + block, 1)


# The lookup's block moved to the top of the KV-tile loop's body.
def tile_move_row_into_k_loop(text: str) -> str:
    block = rel_if_blocks(text)[0]
    row = text[block[0]:block[2]]
    k_loop = TILE_PARTS["k_loop"].search(text)
    k_open = text.find("{", k_loop.end())
    return text[:block[0]] + text[block[2]:k_open + 1] + " " + row + text[k_open + 1:]


# The row's declaration through the end of its lookup's block, cut and re-inserted just before the ne01 skip.
def tile_move_row_before_skip(text: str) -> str:
    start = TILE_REL_DECL_SPAN.search(text).start()
    end = rel_if_blocks(text)[0][2]
    row = text[start:end]
    m = text[:start] + text[end:]
    skip = tile_part(m, "skip")
    return m.replace(skip, row + " " + skip, 1)


def tile_sub(text: str, part: str, old: str, new: str) -> str:
    stmt = tile_part(text, part)
    return text.replace(stmt, stmt.replace(old, new, 1), 1)


TILE_MUTANTS = {
    # added after the mask, where a dead cell's -inf would no longer hold
    "after mask": lambda t: tile_move_add(t, "KQ_shared[q_idx * config::BATCH_KV + k_idx] = dot;", before=True),
    # added only with a softcap
    "inside softcap": lambda t: tile_move_add(t, TILE_SOFTCAP + ";", before=False),
    "subtracted": lambda t: tile_sub(t, "add", "+=", "-="),
    # behind a brace-less guard: added only with a mask
    "guarded": lambda t: tile_sub(t, "add", "dot", "if (maskh) dot"),
    # the batch's cell index instead of the op's
    "cell-local": lambda t: tile_sub(t, "add", "kv_start + ", ""),
    # the query index within the work-group's block instead of the op's
    "row query local": lambda t: tile_sub(t, "row", "ic0 + ", ""),
    "row kv head": lambda t: tile_sub(t, "row", "head", "kv_head"),
    # the row looked up inside the KV-tile loop: once per KV tile instead of once per q_idx
    "row in KV loop": lambda t: tile_move_row_into_k_loop(t),
    # the row's declaration and lookup moved above the skip of a query past ne01
    "row before skip": lambda t: tile_move_row_before_skip(t),
    # added before the softcap block: the softcap would squash the bias
    "before softcap": lambda t: tile_move_add(t, TILE_SOFTCAP_IF, before=True),
    # the whole has_rel block behind a brace-less guard: added only with a mask
    "block guarded": lambda t: t.replace(tile_add_block(t), "if (maskh) " + tile_add_block(t), 1),
    # the lookup's block holds a guard as well: only head 0 gets its row
    "row guarded": lambda t: tile_sub(t, "row", "rel_r =", "if (head == 0) rel_r ="),
}


def test_mutant_r4_tile():
    text = scoring_text("tile")
    for mutant, mutate in TILE_MUTANTS.items():
        m = mutate(text)
        assert m != text and not tile_bias_in_place(m), mutant


def test_r4_tile_rel_compiled_out():
    assert tile_rel_compiled_out(scoring_text("tile"))


TILE_REL_MUTANTS = {
    # the leaf's Inkling Task 30h-1 runtime arm: the add compiled into every instantiation
    "add unwrapped": lambda t: rel_if_unwrap(t, 1),
    "row unwrapped": lambda t: rel_if_unwrap(t, 0),
    # a runtime test of the table in place of the flag: both instantiations carry the arm
    "flag runtime": lambda t: HAS_REL_IF.sub("if (rel.table != nullptr) {", t),
    "flag true": lambda t: HAS_REL_IF.sub("if constexpr (true) {", t),
    # a row held by the instantiation that never reads it
    "row full": lambda t: TILE_REL_DECL.sub("fattn_rel_row rel_r;", t, count=1),
    # a type-only declaration next to the row's: a row in every instantiation under another name
    "rel_spare": lambda t: after_decl(t, TILE_REL_DECL_SPAN, "fattn_rel_row rel_spare;"),
}


def test_mutant_r4_tile_rel_compiled_out():
    text = scoring_text("tile")
    for mutant, mutate in TILE_REL_MUTANTS.items():
        m = mutate(text)
        assert m != text and not tile_rel_compiled_out(m), mutant


def test_r4_tile_launch_picks_flag():
    assert launch_picks_flag(src("fattn-tile-f16.hpp"), "tile")


def test_mutant_r4_tile_launch_picks_flag():
    text = src("fattn-tile-f16.hpp")
    for mutant, mutate in launch_mutants("tile").items():
        m = mutate(text)
        assert m != text and not launch_picks_flag(m, "tile"), mutant


def test_r4_tile_launch_no_rel_capture():
    assert launch_no_rel_capture(src("fattn-tile-f16.hpp"), "tile")


def test_mutant_r4_tile_launch_no_rel_capture():
    text = src("fattn-tile-f16.hpp")
    for mutant, m in no_rel_capture_mutants(text, "tile").items():
        assert m != text and not launch_no_rel_capture(m, "tile"), mutant


def test_mutant_r2():
    assert not supports_gate(FATTN.replace("!ggml_sycl_fattn_rel_routes_ready(dst)", "false", 1))


def test_mutant_r2_returns_true():
    m = re.sub(r"(!ggml_sycl_fattn_rel_routes_ready\(dst\)\s*\)\s*\{\s*return\s+)false;", r"\1true;", FATTN, count=1)
    assert m != FATTN and not supports_gate(m)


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


FORCE_ARM = "if (force && (params.rel.table == nullptr || ggml_sycl_fattn_force_path_takes_rel(force))) {"


def test_mutant_r3_force_open():
    m = FATTN.replace(FORCE_ARM, "if (force) {", 1)
    assert m != FATTN and "force" in closures(m)


# The name screen bypassed: every forced name takes a rel op.
def test_mutant_r3_force_screen_true():
    m = FATTN.replace(FORCE_ARM, "if (force && (params.rel.table == nullptr || true)) {", 1)
    assert m != FATTN and "force" in closures(m)


# R6. The forced names that take a rel op: those whose kernels add the bias. A listed XMX-v2 name (decode or leaf)
# whose kernel declines the shape falls back to tile, which adds the bias from Inkling Task 30h-2 (llama.cpp-baft).
# Inkling Task 30g-2 (llama.cpp-bd21) added the decode names, and Inkling Task 30h-1 (llama.cpp-ork9) the XMX-v2
# leaf's xmx-v2 xmx-v2-tm16 xmx-v2-tm8; Inkling Task 30h-2 (llama.cpp-baft) adds tile. Never onednn or xmx-v1: their
# kernels get no rel arm (llama.cpp-7bwl).
FORCE_TAKES_REL_SIG = "static bool ggml_sycl_fattn_force_path_takes_rel("
FORCE_NAMES_TAKE_REL = {
    "vec", "esimd", "xmx-v2-decode", "xmx-v2-m1n64", "xmx-v2-decode-gqa", "xmx-v2-gqa",
    "xmx-v2-decode-gqa-split-packed", "xmx-v2-decode-gqa-split-packed-k32", "xmx-v2-decode-gqa-split-packed-k16",
    "xmx-v2-gqa-split-packed", "xmx-v2-gqa-split-packed-k32", "xmx-v2-gqa-split-packed-k16",
    "xmx-v2", "xmx-v2-tm16", "xmx-v2-tm8", "tile",
}
FORCE_NAMES_NEVER_REL = {"onednn", "xmx-v1"}
# The lookup itself: true on a listed name, false otherwise.
FORCE_TAKES_REL_LOOKUP = re.compile(r"for\s*\(\s*const\s+char\s*\*\s*n\s*:\s*names\s*\)\s*\{\s*"
                                    r"if\s*\(\s*strcmp\(\s*force\s*,\s*n\s*\)\s*==\s*0\s*\)\s*\{\s*return\s+true;\s*\}\s*"
                                    r"\}\s*return\s+false;\s*\}$")


def force_names(fattn: str) -> set:
    return set(re.findall(r'"([a-z0-9-]+)"', body(fattn, FORCE_TAKES_REL_SIG)))


def if_conditions(text: str) -> list:
    conds = []
    for m in re.finditer(r"\bif\s*\(", text):
        level, i = 1, m.end()
        while level and i < len(text):
            level += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        if re.match(r"\s*\{", text[i:]):
            conds.append(text[m.end():i - 1])
    return conds


# The name's strcmp in the condition of a braced `if`: a strcmp elsewhere, such as the xmx-v2 branch's forced_variant
# ternary, which spells xmx-v2-tm16 and xmx-v2-tm8 again, handles nothing (test_mutant_r6_leaf_name_unhandled).
def force_name_handled(dispatch: str, name: str) -> bool:
    rx = re.compile(r"\bstrcmp\(\s*force\s*,\s*\"" + re.escape(name) + r"\"\s*\)\s*==\s*0")
    return any(rx.search(c) for c in if_conditions(dispatch))


def force_screen_ok(fattn: str) -> bool:
    names = force_names(fattn)
    dispatch = body(fattn, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    # every listed name is one the force block still handles: a name the force block drops would take a rel op
    # nowhere (test_mutant_r6_unhandled_name)
    handled = all(force_name_handled(dispatch, n) for n in names)
    lookup = FORCE_TAKES_REL_LOOKUP.search(body(fattn, FORCE_TAKES_REL_SIG))
    return names == FORCE_NAMES_TAKE_REL and handled and bool(lookup)


# The frozen list excludes onednn and xmx-v1, so the equality in force_screen_ok is what turns test_mutant_r6 and
# test_mutant_r6_xmx_v1 red.
def test_r6_force_names_never_onednn_or_v1():
    names = force_names(FATTN)
    assert names and not names & FORCE_NAMES_NEVER_REL
    assert not FORCE_NAMES_TAKE_REL & FORCE_NAMES_NEVER_REL
    assert force_screen_ok(FATTN)


def force_names_mutant(old: str, new: str) -> str:
    screen = body(FATTN, FORCE_TAKES_REL_SIG)
    return FATTN.replace(screen, screen.replace(old, new, 1), 1)


def test_mutant_r6():
    m = force_names_mutant('"vec",', '"vec", "onednn",')
    assert m != FATTN and force_names(m) & {"onednn"} and not force_screen_ok(m)


def test_mutant_r6_xmx_v1():
    m = force_names_mutant('"vec",', '"vec", "xmx-v1",')
    assert m != FATTN and not force_screen_ok(m)


# tile dropped from the list: a forced rel op under GGML_SYCL_FA_FORCE_PATH=tile takes the normal dispatch, although
# tile adds the bias from Inkling Task 30h-2 (llama.cpp-baft).
def test_mutant_r6_tile_dropped():
    m = force_names_mutant('"tile",', "")
    assert m != FATTN and "tile" not in force_names(m) and not force_screen_ok(m)


# A listed name the force block no longer handles: the xmx-v2-gqa alias dropped from the dispatch side, the list
# unchanged.
def test_mutant_r6_unhandled_name():
    dispatch = body(FATTN, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    new = re.sub(r"\s*\|\|\s*strcmp\(\s*force\s*,\s*\"xmx-v2-gqa\"\s*\)\s*==\s*0", "", dispatch, count=1)
    m = FATTN.replace(dispatch, new, 1)
    assert m != FATTN and force_names(m) == FORCE_NAMES_TAKE_REL and not force_screen_ok(m)


# A listed leaf name dropped from the xmx-v2 branch's condition, the list unchanged: the forced_variant ternary still
# spells it, and must not count as handling it.
def test_mutant_r6_leaf_name_unhandled():
    for name in ("xmx-v2-tm16", "xmx-v2-tm8"):
        dispatch = body(FATTN, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
        new = re.sub(r"\s*\|\|\s*strcmp\(\s*force\s*,\s*\"" + re.escape(name) + r"\"\s*\)\s*==\s*0(\s*\)\s*\{|\s*\|\|)",
                     r"\1", dispatch, count=1)
        m = FATTN.replace(dispatch, new, 1)
        assert m != FATTN and force_names(m) == FORCE_NAMES_TAKE_REL and not force_screen_ok(m), name


def test_mutant_r6_lookup_true():
    screen = body(FATTN, FORCE_TAKES_REL_SIG)
    new = re.sub(r"return\s+false;\s*\}$", "return true;\n}", screen, count=1)
    m = FATTN.replace(screen, new, 1)
    assert m != FATTN and not force_screen_ok(m)


# The D=64 batched-PP XMX-v2 dispatch (ncols 32, afloat) sits inside `if constexpr (D == 64)`: the runtime guard
# can_use_xmx_v2_d64_batched_pp is false for any other D, and the constexpr keeps dispatch_ncols from compiling the
# D=128 and D=256 leaves nothing runs, which has_rel would otherwise double. Inkling Task 30h-1b (llama.cpp-ldk4)
D64_PP_DISPATCH = re.compile(r"\bDISPATCH_NCOLS_CTX_ACC\(\s*32\s*,\s*launch_fattn_xmx_v2_f16\s*,\s*afloat\s*\)\s*;")
D64_CONSTEXPR = re.compile(r"\bif\s+constexpr\s*\(\s*D\s*==\s*64\s*\)\s*\{")


def d64_pp_dispatch_compiled_for_d64(fattn: str) -> bool:
    dispatch = body(fattn, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    calls = list(D64_PP_DISPATCH.finditer(dispatch))
    if len(calls) != 1:
        return False
    call = calls[0].start()
    return any(m.end() <= call < block_close(dispatch, m.end() - 1) for m in D64_CONSTEXPR.finditer(dispatch))


def test_r3_d64_pp_dispatch_compiled_for_d64():
    assert d64_pp_dispatch_compiled_for_d64(FATTN)


# The wrapper dropped: the D=128 and D=256 ncols=32 afloat leaves compile again.
def test_mutant_r3_d64_pp_dispatch_unwrapped():
    dispatch = body(FATTN, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    call = D64_PP_DISPATCH.search(dispatch).start()
    wraps = [m for m in D64_CONSTEXPR.finditer(dispatch) if m.end() <= call < block_close(dispatch, m.end() - 1)]
    new = dispatch
    if wraps:
        w = wraps[-1]
        new = dispatch[:w.start()] + "if (true) {" + dispatch[w.end():]
    m = FATTN.replace(dispatch, new, 1)
    assert m != FATTN and not d64_pp_dispatch_compiled_for_d64(m)


def test_mutant_r3_d512_no_assert():
    m = re.sub(r"(if \(D == 512\) \{)\s*GGML_ASSERT\(params\.rel\.table == nullptr && \"[^\"]*\"\);", r"\1", FATTN,
               count=1)
    assert m != FATTN and "D=512" in closures(m)


# An ARMED launcher whose kernel drops the add is no arm: the split launcher's split-first kernel without its bias
# (Inkling Task 30g-2, llama.cpp-bd21 armed it; its merge kernel reads no scores).
def test_mutant_r4_gqa_split_kernel_drops_bias():
    file, sig, kernels = LAUNCHERS["gqa_split"]
    text = src(file)
    kernel = body(text, kernels[0])
    add = DECODE_BIAS_ADD["gqa_split"].search(kernel).group(0)
    m = text.replace(kernel, kernel.replace(add, "", 1), 1)
    assert armed_in(text, "gqa_split") and m != text and not armed_in(m, "gqa_split")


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


# Checks that a launcher's refusal is what R4 sees: ESIMD batched, which never gets an arm (llama.cpp-7bwl). It targeted
# tile until Inkling Task 30h-2 (llama.cpp-baft) armed tile and removed its refusal.
def test_mutant_r4():
    file, sig, _ = LAUNCHERS["esimd_batched"]
    text = src(file)
    launcher = body(text, sig)
    m = text.replace(launcher, launcher.replace("params.rel.table == nullptr", "true", 1), 1)
    assert m != text and REFUSAL.search(launcher[:400]) and not REFUSAL.search(body(m, sig)[:400])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

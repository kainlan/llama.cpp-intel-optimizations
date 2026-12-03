"""Source-gate for llama.cpp-o3a0: the head-dim eligibility rule the oneDNN
Graph-scratch zone floor uses to decide which layers count toward
n_head_ctx_max/n_head_swa_max (src/llama-model.cpp) must stay identical to
the real oneDNN SDPA eligibility gate it mirrors
(ggml_sycl_flash_attn_ext_onednn_plan(), ggml/src/ggml-sycl/fattn-onednn.cpp).

src/llama-model.cpp is a llama-layer file and cannot include the SYCL-only
fattn-onednn.cpp/.hpp to share the real predicate directly (see the header
comment on llama_model_sycl_onednn_head_dim_eligible()), so the rule is
REPLICATED rather than shared. A replicated rule can silently drift from its
source without either side's own tests noticing -- each half looks correct
in isolation. This is a pure text/regex check, no build required, matching
test-sycl-onednn-graph-allocator-source.py's pytest-collectible pattern
(llama_test_pytest hands this file to pytest.main(), so checks must live
inside a test_*() function or pytest's "no tests collected" (exit 5) is
scored as a failure by design, not a skip).

Scope: this only checks the two copies stay IN SYNC with each other, not that
either is independently "correct" -- that is what the two source files' own
review and tests are for.

Hardening note: the real gate's D>256 branch is a
DISJUNCTION -- eligible when the D512 hatch is set OR the layer's own
attention scale is already canonical (1/sqrt(D)) -- not the hatch alone. An
earlier revision of the replicated rule required the hatch unconditionally,
which is STRICTER than the real gate and would silently under-count
eligibility (under-provisioning the floor) for a D>256 layer whose scale
happens to be canonical without the hatch. The checks below pin the full
disjunction, and test_removing_the_scale_clause_is_caught() proves the
disjunction check is a real mutation witness, not a check that would pass
regardless of whether the scale clause exists.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_MODEL_CPP = (ROOT / "src/llama-model.cpp").read_text(encoding="utf-8")
FATTN_ONEDNN_CPP = (ROOT / "ggml/src/ggml-sycl/fattn-onednn.cpp").read_text(encoding="utf-8")

ENV_VAR_NAME = "GGML_SYCL_FA_ONEDNN_D512_SCALE"


def extract_function_body(src: str, signature_anchor: str) -> str:
    """Return the brace-balanced body (including the braces) of the function
    whose signature contains signature_anchor, scanning from the first '{'
    at or after the anchor to its matching '}'. Mirrors
    test-sycl-onednn-graph-allocator-source.py's helper of the same name."""
    start = src.index(signature_anchor)
    brace_start = src.index("{", start)
    depth = 0
    for i in range(brace_start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start : i + 1]
    raise AssertionError(f"unbalanced braces extracting function body for {signature_anchor!r}")


_LEXEME_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"'  # string literal (kept)
    r"|'(?:\\.|[^'\\\n])*'"  # char literal (kept)
    r"|//[^\n]*"  # line comment (dropped)
    r"|/\*.*?\*/",  # block comment (dropped)
    flags=re.DOTALL,
)


def strip_comments(src: str) -> str:
    """Remove // and /* */ comments so a NEGATIVE substring check ("this
    identifier does not appear") is not fooled by an explanatory comment
    that names the very thing the code deliberately does NOT do. Mirrors
    test-sycl-onednn-graph-allocator-source.py's helper of the same name."""

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok[0] in "\"'":
            return tok
        return " " if tok.startswith("//") else re.sub(r"[^\n]", " ", tok)

    return _LEXEME_RE.sub(repl, src)


LLAMA_MODEL_ELIGIBLE_BODY = extract_function_body(
    LLAMA_MODEL_CPP,
    "static bool llama_model_sycl_onednn_head_dim_eligible(uint32_t head_dim, float f_attention_scale) {",
)
FATTN_ONEDNN_D512_SCALE_RELAXED_BODY = extract_function_body(
    FATTN_ONEDNN_CPP, "bool ggml_sycl_fa_onednn_d512_scale_relaxed() {"
)
# The real gate itself -- scoping the D-threshold and tolerance-constant
# assertions below to this body (instead of searching FATTN_ONEDNN_CPP,
# the whole file, comments included) matches how the llama-model.cpp side
# is already scoped to LLAMA_MODEL_ELIGIBLE_BODY, and rules out a stray
# comment elsewhere in this ~60k-line file coincidentally satisfying a
# check that should be reading the actual gate.
FATTN_ONEDNN_PLAN_BODY = extract_function_body(
    FATTN_ONEDNN_CPP, "ggml_sycl_flash_attn_ext_onednn_plan(const fattn_params & params,"
)
# The eligibility helper's CALLER -- pins that the head-dim argument
# passed at the call site is hparams.n_embd_head_k(il) unconditionally,
# with no MLA-specific branch (see
# test_populate_inventory_uses_n_embd_head_k_unconditionally() below).
POPULATE_INVENTORY_BODY = extract_function_body(
    LLAMA_MODEL_CPP,
    "static void llama_model_sycl_populate_inventory(ggml_sycl_tensor_inventory &         inventory,",
)


def test_both_copies_read_the_identical_env_var() -> None:
    # The single point of truth this test exists to protect: if either side
    # renames its env var (or one is fixed and the other forgotten), the
    # planner-side floor and the SYCL-side SDPA gate silently stop agreeing
    # on which layers are eligible.
    assert f'std::getenv("{ENV_VAR_NAME}")' in LLAMA_MODEL_ELIGIBLE_BODY, (
        f"llama_model_sycl_onednn_head_dim_eligible() must read {ENV_VAR_NAME} via std::getenv"
    )
    assert f'std::getenv("{ENV_VAR_NAME}")' in FATTN_ONEDNN_D512_SCALE_RELAXED_BODY, (
        f"ggml_sycl_fa_onednn_d512_scale_relaxed() must read {ENV_VAR_NAME} via std::getenv"
    )


def test_both_copies_parse_the_env_var_the_same_way() -> None:
    # Different C control-flow shape (an early `if (...) { return true; }`
    # on the llama-model.cpp side vs. a ternary on the SYCL side -- the
    # llama-model.cpp copy needs an early return so the scale-check clause
    # can follow it), but the SAME truthiness rule: nonzero via atoi(), unset
    # treated as not-relaxed. A "0"-valued or unset var must not be read
    # differently by either side.
    assert re.search(r"env\s*&&\s*std::atoi\(\s*env\s*\)\s*!=\s*0", LLAMA_MODEL_ELIGIBLE_BODY), (
        "llama_model_sycl_onednn_head_dim_eligible() must treat the hatch as set only when "
        "std::atoi(env) != 0, matching the SYCL-side truthiness rule"
    )
    assert re.search(
        r"\?\s*\(\s*std::atoi\(\s*e\s*\)\s*!=\s*0\s*\)\s*:\s*false", FATTN_ONEDNN_D512_SCALE_RELAXED_BODY
    ), "ggml_sycl_fa_onednn_d512_scale_relaxed() must parse the env var as `e ? (std::atoi(e) != 0) : false`"


def test_llama_model_copy_uses_the_same_d_thresholds_as_the_sycl_gate() -> None:
    # ggml_sycl_flash_attn_ext_onednn_plan() rejects D > 512 unconditionally
    # (UNSUPPORTED_D) and requires the D512 hatch only for D > 256
    # (params.ne00 > 256). The replicated rule must use the identical
    # thresholds, not values that happen to produce the same answer for
    # today's in-tree models but diverge for some future head dim.
    assert re.search(r"head_dim\s*>\s*512", LLAMA_MODEL_ELIGIBLE_BODY), (
        "the D > 512 reject threshold must be replicated exactly (UNSUPPORTED_D in fattn-onednn.cpp)"
    )
    assert re.search(r"head_dim\s*<=\s*256", LLAMA_MODEL_ELIGIBLE_BODY), (
        "the D <= 256 unconditional-eligibility threshold must be replicated exactly "
        "(the `params.ne00 > 256` gate in fattn-onednn.cpp)"
    )
    assert re.search(
        r"ne00\s*>\s*512", FATTN_ONEDNN_PLAN_BODY
    ), "fattn-onednn.cpp's own D > 512 reject moved or was renamed"
    assert re.search(
        r"ne00\s*>\s*256\s*&&\s*!onednn_d512_scale_relaxed", FATTN_ONEDNN_PLAN_BODY
    ), "fattn-onednn.cpp's own D > 256 scale-relaxed gate moved or was renamed"


def test_populate_inventory_uses_n_embd_head_k_unconditionally() -> None:
    # MLA architectures (deepseek2, glm-dsa, kimi-k3, kimi-linear) already
    # write kv_lora_rank + n_rot into n_embd_head_k via the conversion
    # scripts' key_length field -- the SAME width the absorbed-MLA path's
    # Q tensor actually has (ggml_concat(q_nope_absorbed, q_pe, 0)) and so
    # the SAME ne00 the real oneDNN gate reads. There is no MLA-specific
    # branch to pin here: n_embd_head_k(il) is already correct for these
    # models, and hparams.n_embd_head_k_mla()/is_mla() must NOT appear in
    # this eligibility call site at all -- that accessor is the
    # model-global decompressed size v_mla applies AFTER build_attn
    # returns, a size the flash-attention op itself never sees.
    assert re.search(
        r"llama_model_sycl_onednn_head_dim_eligible\(\s*hparams\.n_embd_head_k\(il\)\s*,", POPULATE_INVENTORY_BODY
    ), "populate_inventory's eligibility call site must pass hparams.n_embd_head_k(il) directly"
    # Comment-stripped for both negative checks: the function's own comment
    # NAMES n_embd_head_k_mla()/is_mla() to explain why they are not used,
    # which would otherwise make a raw substring check on the
    # comment-bearing body fail vacuously.
    code_only = strip_comments(POPULATE_INVENTORY_BODY)
    assert "n_embd_head_k_mla" not in code_only, (
        "populate_inventory must not branch on the MLA decompressed head size -- "
        "n_embd_head_k(il) is already the post-absorption Q width for MLA archs"
    )
    assert "is_mla" not in code_only, (
        "populate_inventory's eligibility call site has no reason to query is_mla() -- "
        "the head-dim screen does not vary by MLA-ness"
    )


def eligibility_disjunction_checks(body: str) -> dict:
    """The structural pieces of the D>256 disjunction: hatch-eligible OR
    scale-eligible. Factored into a function (rather than inlined in one
    test) so the mutation-witness test below can run it against a MUTATED
    copy of the body and confirm the scale-clause check specifically goes
    false, not just that "some check somewhere" fails.

    Note: `body` is the BODY ONLY (from extract_function_body(), starting
    at the opening brace) -- the two-parameter signature is not part of it,
    so it is not re-checked here. It is still enforced: the module-level
    LLAMA_MODEL_ELIGIBLE_BODY extraction itself uses the full
    `(uint32_t head_dim, float f_attention_scale)` signature as its anchor,
    so a missing or renamed parameter fails loudly at collection time
    (str.index() raising ValueError), before any test in this file runs."""
    return {
        "hatch branch returns eligible before the scale check": bool(
            re.search(r"std::atoi\(\s*env\s*\)\s*!=\s*0\s*\)\s*\{\s*return true;", body)
        ),
        "canonical scale derived from f_attention_scale the same way build_*.cpp does": bool(
            re.search(r"f_attention_scale\s*==\s*0\.0f\s*\?\s*1\.0f\s*/\s*sqrtf\(", body)
        ),
        "scale checked against the real gate's own tolerance (1e-3f)": bool(
            re.search(r"1\.0f\s*/\s*kq_scale\s*-\s*sqrtf\(.*?\)\s*<\s*1e-3f", body)
        ),
    }


def test_eligibility_mirrors_the_full_scale_or_hatch_disjunction() -> None:
    checks = eligibility_disjunction_checks(LLAMA_MODEL_ELIGIBLE_BODY)
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, "eligibility helper does not mirror the scale-or-hatch disjunction: " + ", ".join(failed)


def test_removing_the_scale_clause_is_caught() -> None:
    """Mutation witness: delete the final tolerance-check return statement
    -- the clause added on top of the hatch-only check -- and confirm the
    disjunction check above specifically goes false for THAT clause,
    proving it is not vacuously true regardless of whether the scale
    clause is present."""
    mutated = LLAMA_MODEL_ELIGIBLE_BODY.replace(
        "return std::fabs(1.0f / kq_scale - sqrtf(static_cast<float>(head_dim))) < 1e-3f;",
        "return false;",
    )
    assert mutated != LLAMA_MODEL_ELIGIBLE_BODY, (
        "the exact return-statement text this mutation targets was not found -- "
        "update the mutation string to match the current implementation"
    )
    mutated_checks = eligibility_disjunction_checks(mutated)
    assert not mutated_checks["scale checked against the real gate's own tolerance (1e-3f)"], (
        "the scale-tolerance check still passes after removing the clause -- "
        "the check itself is not a real mutation witness"
    )
    # The OTHER checks (hatch branch, scale derivation, D thresholds) must
    # still hold on the mutated body -- this mutation removes only the
    # tolerance-check return, so a check that also breaks here would be
    # entangled with the wrong clause.
    other_checks = {k: v for k, v in mutated_checks.items() if k != "scale checked against the real gate's own tolerance (1e-3f)"}
    still_failed = [name for name, ok in other_checks.items() if not ok]
    assert not still_failed, "unrelated checks broke on this mutation, entangled with the wrong clause: " + ", ".join(
        still_failed
    )


def test_both_copies_use_the_same_tolerance_constant() -> None:
    # The disjunction check above already pins LLAMA_MODEL_ELIGIBLE_BODY's
    # own `< 1e-3f`; this pins the SYCL-side gate's own tolerance
    # expression too, so a tolerance change on either side alone is
    # caught, not just a change to llama-model.cpp's copy.
    assert re.search(r"1\.0f\s*/\s*kq_scale\s*-\s*sqrtf\(.*?\)\s*<\s*1e-3f", LLAMA_MODEL_ELIGIBLE_BODY), (
        "llama_model_sycl_onednn_head_dim_eligible() must compare against the 1e-3f tolerance"
    )
    assert re.search(
        r"1\.0f\s*/\s*params\.scale\s*-\s*sqrtf\(.*?\)\)\s*>=\s*1e-3f", FATTN_ONEDNN_PLAN_BODY
    ), "fattn-onednn.cpp's own scale-tolerance check must compare against 1e-3f"


def test_changing_the_tolerance_constant_is_caught_on_either_side() -> None:
    """Mutation witness for test_both_copies_use_the_same_tolerance_constant():
    change 1e-3f to 1e-4f on EACH side independently and confirm that
    side's own check goes false, proving neither half of that check is
    vacuously true."""
    mutated_llama = LLAMA_MODEL_ELIGIBLE_BODY.replace(
        "sqrtf(static_cast<float>(head_dim))) < 1e-3f", "sqrtf(static_cast<float>(head_dim))) < 1e-4f"
    )
    assert mutated_llama != LLAMA_MODEL_ELIGIBLE_BODY, "the llama-model.cpp tolerance text was not found to mutate"
    assert not re.search(
        r"1\.0f\s*/\s*kq_scale\s*-\s*sqrtf\(.*?\)\s*<\s*1e-3f", mutated_llama
    ), "the llama-model.cpp tolerance check still passes after changing 1e-3f to 1e-4f"

    mutated_fattn = FATTN_ONEDNN_PLAN_BODY.replace(
        "sqrtf(static_cast<float>(params.ne00))) >= 1e-3f", "sqrtf(static_cast<float>(params.ne00))) >= 1e-4f"
    )
    assert mutated_fattn != FATTN_ONEDNN_PLAN_BODY, "the fattn-onednn.cpp tolerance text was not found to mutate"
    assert not re.search(
        r"1\.0f\s*/\s*params\.scale\s*-\s*sqrtf\(.*?\)\)\s*>=\s*1e-3f", mutated_fattn
    ), "the fattn-onednn.cpp tolerance check still passes after changing 1e-3f to 1e-4f"


def test_layers_with_sinks_do_not_count_toward_the_floor() -> None:
    # The real gate refuses an op with attention sinks before it looks at the head size, so a layer that carries
    # sinks never draws Graph scratch and must not raise the per-class head maxima the floor is sized from. The
    # all-layers maximum feeds the non-FA guard, which runs on every layer, so it still counts them.
    assert re.search(r"if\s*\(\s*params\.sinks\s*\)\s*\{\s*return\s+ggml_sycl_onednn_fa_reject\(",
                     FATTN_ONEDNN_PLAN_BODY), "the real gate no longer refuses sinks: revisit this test"
    code = strip_comments(POPULATE_INVENTORY_BODY)
    all_max = code.index("n_head_all_max = std::max(n_head_all_max, hparams.n_head(il));")
    skip = re.search(r"if\s*\(\s*sinks_layer_mask\s*&&\s*sinks_layer_mask\[il\]\s*\)\s*\{\s*continue;\s*\}", code)
    assert skip, "populate_inventory must skip layers with sinks before the per-class maxima"
    assert all_max < skip.start(), "the sinks skip must come after the all-layers maximum"
    ctx_max = code.index("n_head_ctx_max = std::max(n_head_ctx_max, hparams.n_head(il));")
    assert skip.start() < ctx_max, "the sinks skip must come before the per-class maxima"
    # Lines that are comments do not count: a comment that names the call is not a call.
    code_lines = [line for line in LLAMA_MODEL_CPP.splitlines() if not line.lstrip().startswith("//")]
    assert sum(line.count("llama_model_sycl_attn_sinks_layers(model, ml, ") for line in code_lines) == 2, (
        "both inventory builders build the mask, each from the model whose slots it maps to weight layers"
    )
    assert sum(line.count("llama_model_sycl_attn_sinks_layers(") for line in code_lines) == 3, (
        "the mask has one definition and two calls: another overload or call could build it from slot numbers"
    )


SINKS_LAYERS_BODY = extract_function_body(
    LLAMA_MODEL_CPP, "static std::unique_ptr<bool[]> llama_model_sycl_attn_sinks_layers("
)
INKLING2_CPP = (ROOT / "src/models/inkling2.cpp").read_text(encoding="utf-8")


def sinks_mask_checks(body: str) -> dict:
    """What the sinks mask must read for every KV slot, on a body with its comments stripped. A function so the
    mutation witnesses below can run it on a mutated copy and see the one claim they target go false."""
    code = strip_comments(body)
    phys = re.search(r"const\s+int\s+(\w+)\s*=\s*model\.layer_phys\(\s*\(int\)\s*il\s*\)\s*;", code)
    # The layer argument of every tensor-name lookup, whatever its spelling ((int) il, static_cast, another variable):
    # each one must be the weight layer's variable, so one lookup left on the slot number is caught.
    layers = re.findall(r'"weight"\s*,\s*([^)]*?)\s*\)', code)
    return {
        "a sinks vector (attn_sinks) marks the layer": "LLM_TENSOR_ATTN_SINKS" in code,
        # Either tensor alone marks the slot: the two lookups are joined by ||, not &&.
        "a sinks projection (attn_sink_proj) marks the layer": "LLM_TENSOR_ATTN_SINK_PROJ" in code
        and bool(re.search(r"weights_map\.end\(\)\s*\|\|\s*ml\.weights_map\.find\(", code)),
        "each slot is read from the weight layer that executes it": phys is not None
        and len(layers) == 2
        and all(layer == phys.group(1) for layer in layers),
        # The slot's own entry is set straight from the two lookups, each true when the tensor is found: a mask written
        # by weight layer, inverted, or set by a tensor that is missing marks the wrong slots.
        "a found tensor marks the slot's own entry": bool(
            re.search(r"\bsinks\[\s*il\s*\]\s*=\s*ml\.weights_map\.find\(", code)
        )
        and len(re.findall(r"!=\s*ml\.weights_map\.end\(\)", code)) == 2
        and not re.search(r"==\s*ml\.weights_map\.end\(\)", code),
    }


def test_projected_sinks_and_looped_slots_count_as_sinks() -> None:
    # Inkling 2 projects a per-token sink logit from its input (attn_sink_proj), folds it into the relative-position
    # table, and hands the attention a sinks tensor on every layer, so the real gate refuses every one of its attention
    # ops (SINKS_UNSUPPORTED). Its looped variant runs one weight layer for several KV slots, and a slot past the
    # weight layers has no tensor of its own number. A mask that read only attn_sinks, by slot number, counted all of
    # them, and the floor was planned at 24 heads x n_ctx 8192 x n_ubatch 512 x 6 B (576 MiB) on a model that draws none.
    checks = sinks_mask_checks(SINKS_LAYERS_BODY)
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, "llama_model_sycl_attn_sinks_layers() misses layers whose attention runs with sinks: " + (
        ", ".join(failed)
    )


def test_inkling2_attention_still_runs_with_sinks() -> None:
    # The guard for the claim above: the model that loads attn_sink_proj hands its attention a sinks tensor. If it
    # stops doing so, its layers become eligible again and the projection clause must go.
    assert "LLM_TENSOR_ATTN_SINK_PROJ" in INKLING2_CPP, "inkling2 no longer loads attn_sink_proj: revisit this test"
    assert re.search(r"build_lora_mm\(\s*layer\.attn_sink_proj\s*,", INKLING2_CPP), (
        "inkling2 no longer projects its sink logit from attn_sink_proj: revisit this test"
    )
    assert re.search(r"Qcur\s*,\s*Kcur\s*,\s*Vcur\s*,\s*table\s*,\s*sinks\s*,", INKLING2_CPP), (
        "inkling2's attention no longer receives a sinks tensor: revisit this test"
    )


def test_removing_the_projection_clause_is_caught() -> None:
    mutated = SINKS_LAYERS_BODY.replace("LLM_TENSOR_ATTN_SINK_PROJ", "LLM_TENSOR_ATTN_SINKS")
    assert mutated != SINKS_LAYERS_BODY, "witness anchor: the projection clause is not in the mask's body"
    checks = sinks_mask_checks(mutated)
    assert not checks["a sinks projection (attn_sink_proj) marks the layer"], (
        "the projection check still passes with the clause removed: it is not a real witness"
    )
    assert checks["a sinks vector (attn_sinks) marks the layer"], "the mutation broke an unrelated claim"


def test_reading_slots_by_number_is_caught() -> None:
    code = strip_comments(SINKS_LAYERS_BODY)
    phys = re.search(r"const\s+int\s+(\w+)\s*=\s*model\.layer_phys\(\s*\(int\)\s*il\s*\)\s*;", code)
    assert phys, "witness anchor: the mask does not name the slot's weight layer in one variable"
    mutated = re.sub(r'"weight"\s*,\s*' + phys.group(1) + r"\s*\)", '"weight", il)', code)
    assert mutated != code, "witness anchor: no tensor lookup by the weight layer's variable to replace"
    checks = sinks_mask_checks(mutated)
    assert not checks["each slot is read from the weight layer that executes it"], (
        "the slot check still passes when a tensor is looked up by slot number: it is not a real witness"
    )


def test_requiring_both_tensors_is_caught() -> None:
    mutated = SINKS_LAYERS_BODY.replace(".end() ||", ".end() &&")
    assert mutated != SINKS_LAYERS_BODY, "witness anchor: the two lookups are not joined by ||"
    assert not sinks_mask_checks(mutated)["a sinks projection (attn_sink_proj) marks the layer"], (
        "the projection check still passes when a slot needs both tensors: it is not a real witness"
    )


def test_one_lookup_by_slot_number_is_caught() -> None:
    code = strip_comments(SINKS_LAYERS_BODY)
    phys = re.search(r"const\s+int\s+(\w+)\s*=\s*model\.layer_phys\(\s*\(int\)\s*il\s*\)\s*;", code)
    assert phys, "witness anchor: the mask does not name the slot's weight layer in one variable"
    lookup = 'LLM_TENSOR_ATTN_SINK_PROJ, "weight", ' + phys.group(1) + ")"
    mutated = code.replace(lookup, 'LLM_TENSOR_ATTN_SINK_PROJ, "weight", (int) il)')
    assert mutated != code, "witness anchor: the projection is not looked up by the weight layer's variable"
    assert not sinks_mask_checks(mutated)["each slot is read from the weight layer that executes it"], (
        "the slot check still passes when one lookup reads the slot number through a cast: it is not a real witness"
    )


def test_writing_the_mask_by_weight_layer_is_caught() -> None:
    mutated = re.sub(r"\bsinks\[\s*il\s*\]\s*=", "sinks[phys] =", SINKS_LAYERS_BODY)
    assert mutated != SINKS_LAYERS_BODY, "witness anchor: the mask does not set sinks[il]"
    checks = sinks_mask_checks(mutated)
    assert not checks["a found tensor marks the slot's own entry"], (
        "the entry check still passes when the mask is written by weight layer: it is not a real witness"
    )
    assert checks["each slot is read from the weight layer that executes it"], "the mutation broke an unrelated claim"


def test_marking_a_missing_tensor_is_caught() -> None:
    mutated = SINKS_LAYERS_BODY.replace(".str()) != ml.weights_map.end();", ".str()) == ml.weights_map.end();")
    assert mutated != SINKS_LAYERS_BODY, "witness anchor: the projection's lookup does not end the statement"
    assert not sinks_mask_checks(mutated)["a found tensor marks the slot's own entry"], (
        "the entry check still passes when a missing projection marks the slot: it is not a real witness"
    )


def test_inverting_the_mask_is_caught() -> None:
    mutated = re.sub(r"(\bsinks\[\s*il\s*\]\s*=\s*)", r"\1!(", SINKS_LAYERS_BODY, count=1)
    mutated = mutated.replace(".str()) != ml.weights_map.end();", ".str()) != ml.weights_map.end());")
    assert mutated != SINKS_LAYERS_BODY, "witness anchor: the mask does not set sinks[il]"
    assert not sinks_mask_checks(mutated)["a found tensor marks the slot's own entry"], (
        "the entry check still passes when the mask is inverted: it is not a real witness"
    )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

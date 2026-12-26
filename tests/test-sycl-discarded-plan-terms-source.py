"""Source contract for a placement plan that is tried and discarded: it publishes nothing.

A load that names a micro-batch above its planning shape first plans with the room that micro-batch's PP MoE oneDNN
ring needs. When the arena cannot grow for that room, the load falls back to its planning shape: it publishes the ring
and the dense scratch at that shape again, sizes the zones, and plans without the room. The plan tried with the room is
discarded, but while it was computed the planner published terms of its own (the MoE host scatter scratch for the
experts it moved to host, the MoE CONTROL requirement, the oneDNN Graph and non-FA attention scratch shapes, and the
MoE batched MMVQ scratch bound, which raises the SCRATCH zone). The fallback used to size the zones with those terms
still published, so it asked a zone that could not grow for more than the zone held, and the load aborted.

These checks pin the fix:

The RUNTIME zone's requirement is the sum of its terms as published, computed by the pure zone_runtime_requirement
(test-zone-sizing Case 37 checks the arithmetic, the run's 92160 bytes included), which the cache's getter feeds.

The MoE MMID workspace's device pools are one of those terms (test-zone-sizing Case 37a): a context allocates each
owner's pool from the RUNTIME zone and holds it until its teardown. publish_moe_mmid_device_pool_term() publishes, per
device, the pools the plan settled on: both planners call it after the pools are planned, validated, charged or
rejected, and after the host-side sizing, which can reject them too, so a plan whose pools were rejected publishes 0.
The term is published after the plan packs, so the zone holds it from the load's next pass on: both passes run the
stage, whose entry ensure sizes the zones before the first plan packs, and load_tensors runs the early pass before the
late one.

One helper, ggml_sycl::planner_published_terms (declared in unified-cache.hpp, defined in unified-cache.cpp beside the
getters and setters it calls), snapshots and restores every term the planner publishes: every
unified_cache_set_planned_* call in the planner's own functions, and every unified_cache_publish_planned_* call (a
publish computes the term and stores it through the term's setter), has its getter in the snapshot and its setter in
the restore, fed from the field the snapshot filled. The backend keeps no copy of its own. The plan dry run, which also
discards the plans it makes, restores through the same helper and keeps no list of its own. The planner-terms case of
the sycl-runtime-alloc ctest (binary test-sycl-runtime-alloc, source
ggml/src/ggml-sycl/tests/test-unified-runtime-alloc.cpp) checks the restore against the cache's own state.

The scan for the planner's terms reads a fixed list of function bodies in unified-cache.cpp (PLANNER_SIGS):
populate_host_zone_sizing, publish_moe_host_scatter_term, publish_qwen4_gdn_scratch_term,
publish_moe_mmid_device_pool_term, record_host_ledger_plan, placement_plan_size_host_side, compute_placement_plan and
compute_multi_device_plan. It does not follow the calls those
bodies make, so a setter reached only through a function outside the list is not seen: a planner function that starts
to publish a term joins the list. PLANNER_TERMS_TODAY keeps a scan that reads the wrong bodies from passing by finding
nothing.

The stage takes the snapshot after the entry ensure and before the plan with the room, and its fallback restores it
after it publishes the planning shape again and before it sizes the zones.

Host-only text assertions, no SYCL device. llama_test_pytest hands this file to pytest.main(), so the checks live
inside test_*() functions. Checks read COMMENT-STRIPPED, whitespace-normalised text. Each check has a mutation witness
that applies the regression it guards and must make the check fail.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / "ggml/src/ggml-sycl"
GS = (SYCL / "ggml-sycl.cpp").read_text()
UC = (SYCL / "unified-cache.cpp").read_text()
UCH = (SYCL / "unified-cache.hpp").read_text()
ZS = (SYCL / "zone-sizing.cpp").read_text()
MODEL = (ROOT / "src/llama-model.cpp").read_text()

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


def definition_bodies(text: str, sig: str) -> list:
    """The body of every definition that starts with `sig`; a declaration (a ';' before any '{') is skipped."""
    bodies, pos = [], 0
    while True:
        s = text.find(sig, pos)
        if s == -1:
            return bodies
        pos = s + len(sig)
        semi, brace = text.find(";", pos), text.find("{", pos)
        if brace != -1 and (semi == -1 or brace < semi):
            bodies.append(block_at(text, pos))


def ordered(text: str, *parts: str) -> bool:
    pos = 0
    for p in parts:
        k = text.find(p, pos)
        if k == -1:
            return False
        pos = k + len(p)
    return bool(text)


def mutate_in(src: str, sig: str, old: str, new: str) -> str:
    """`src` as code() with the first `old` inside the function `sig` replaced by `new`."""
    c = code(src)
    body = fn_body(c, sig)
    assert body and old in body, f"witness anchor {old!r} is not in {sig!r}"
    s = c.find(body, c.find(sig))
    return c[:s] + body.replace(old, new, 1) + c[s + len(body) :]


def mutate(src: str, old: str, new: str) -> str:
    """`src` as code() with the first `old` replaced by `new`."""
    c = code(src)
    assert old in c, f"witness anchor {old!r} is not in the source"
    return c.replace(old, new, 1)


def call_args(text: str, start: int) -> list:
    """The top-level arguments of the call whose '(' is the first one at or after `start`."""
    o = text.find("(", start)
    depth, i, args, cur = 0, o, [], []
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
            if depth == 1:
                i += 1
                continue
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return [a for a in args if a]
        elif c == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    return []


# ---- the RUNTIME requirement is the pure sum of its published terms ----

REQ_SIG = "bool unified_cache_get_planned_runtime_zone_requirement(int device_id, size_t * out)"
PURE_SIG = "bool zone_runtime_requirement(const zone_runtime_terms & terms, size_t * out)"
# Each term the getter reads, as the field it hands the pure sum.
REQ_FIELDS = (
    "terms.base = base;",
    "terms.moe_host_scatter = scratch.host_scatter;",
    "terms.qwen4_gdn = scratch.qwen4_gdn;",
    "terms.moe_mmid_device_pool = unified_cache_get_planned_moe_mmid_device_pool_bytes(device_id);",
    "terms.mmq_src1 = scratch.mmq_src1;",
    "terms.dequant_f16 = scratch.dequant_f16;",
    "terms.compute = compute;",
    "terms.state = state;",
    "terms.nextn_dev = unified_cache_get_planned_nextn_dev_bytes(device_id);",
)
REQ_RETURN = "return zone_runtime_requirement(terms, out);"
REQ_SCRATCH = "const planned_scratch_totals scratch = unified_cache_get_planned_scratch_totals(device_id);"
# The scratch each context claims for itself, planned per model for the contexts its load counted (llama.cpp-8873): the
# model's own set and count, then the totals over the models, and what a plan made outside a load stored beside them.
MODEL_SCRATCH_SIG = "static zone_model_scratch planned_model_scratch_locked(int device_id, lifecycle::SlotToken owner)"
MODEL_SET = ("model.set = { dense.q8_bytes, dense.f16_src0_bytes, dense.f16_src1_bytes, "
             "value(planned_load_term::HOST_SCATTER_BYTES), value(planned_load_term::QWEN4_GDN_BYTES) };")
MODEL_CONTEXTS = ("model.contexts = std::max<uint32_t>(1, static_cast<uint32_t>(value(planned_load_term::"
                  "DENSE_SCRATCH_CONTEXTS)));")
TOTALS_SIG = "static planned_scratch_totals planned_scratch_totals_locked(int device_id)"
TOTALS = (
    "const planned_scratch_models models = planned_scratch_models_locked(device_id);",
    "const zone_scratch_totals sums = zone_model_scratch_totals(models.model, models.count);",
    "totals.host_scatter = zone_saturating_add(sums.host_scatter, "
    "unified_cache_get_planned_moe_host_scatter_scratch_bytes(device_id));",
    "totals.qwen4_gdn = zone_saturating_add(sums.qwen4_gdn, "
    "unified_cache_get_planned_qwen4_gdn_scratch_bytes(device_id));",
)
# The pure totals: each model's set once for each of its contexts, saturating.
PURE_TOTALS_SIG = "zone_scratch_totals zone_model_scratch_totals(const zone_model_scratch * models, size_t count)"
PURE_TOTALS = (
    "const uint32_t contexts = zone_counted_contexts(models[i].contexts);",
    "total.dense = zone_saturating_add(total.dense, zone_saturating_shares(bytes, contexts));",
    "total.host_scatter = zone_saturating_add(total.host_scatter, zone_saturating_shares(set.host_scatter, contexts));",
    "total.qwen4_gdn = zone_saturating_add(total.qwen4_gdn, zone_saturating_shares(set.qwen4_gdn, contexts));",
)
PURE_ADDED = ("const size_t added[] = { terms.moe_host_scatter, terms.qwen4_gdn, terms.mmq_src1, terms.dequant_f16, "
              "terms.compute, terms.state, terms.moe_mmid_device_pool, terms.nextn_dev };")
PURE_LOOP = (
    "size_t total = terms.base;",
    "for (const size_t term : added) { if (term == SIZE_MAX || term > SIZE_MAX - total) { return false; } "
    "total += term; }",
    "*out = total; return true;",
)


def claim_requirement_is_the_pure_sum(uc: str, zs: str) -> bool:
    """The cache's getter reads every RUNTIME term into zone_runtime_terms and returns the pure helper's answer; it
    adds nothing itself. The scratch a context claims reaches it as totals, each model's own set once for each context
    that model's load counted. The helper starts from the base and adds every term once, each addition checked, and a
    total that did not fit is no answer."""
    c = code(uc)
    z = code(zs)
    req = fn_body(c, REQ_SIG)
    pure = fn_body(z, PURE_SIG)
    return (
        bool(req)
        and bool(pure)
        and ordered(req, REQ_SCRATCH, "zone_runtime_terms terms;", *REQ_FIELDS, REQ_RETURN)
        and "*out" not in req
        and ordered(fn_body(c, MODEL_SCRATCH_SIG), MODEL_SET, MODEL_CONTEXTS, "return model;")
        and ordered(fn_body(c, TOTALS_SIG), *TOTALS, "return totals;")
        and ordered(fn_body(z, PURE_TOTALS_SIG), *PURE_TOTALS, "return total;")
        and ordered(pure, "if (out == nullptr) { return false; }", PURE_ADDED, *PURE_LOOP)
    )


# ---- one helper snapshots and restores every term the planner publishes ----

# A struct's signature stops before its brace: fn_body() opens at the first brace after the signature.
HELPER_SIG = "struct planner_published_terms"
HELPER_DECLS = (
    "static planner_published_terms snapshot(int device, lifecycle::SlotToken owner = lifecycle::SlotToken());",
    "void restore(int device) const;",
)
SNAPSHOT_SIG = "planner_published_terms planner_published_terms::snapshot(int device, lifecycle::SlotToken owner)"
RESTORE_SIG = "void planner_published_terms::restore(int device) const"
# The planner functions whose bodies the scan reads: the ones that publish a planned term today when
# compute_placement_plan or compute_multi_device_plan runs. The scan reads these bodies only and follows no call.
PLANNER_SIGS = (
    "static void populate_host_zone_sizing(",
    "static void publish_moe_host_scatter_term(",
    "static void publish_qwen4_gdn_scratch_term(",
    "static void publish_moe_mmid_device_pool_term(",
    "static void record_host_ledger_plan(",
    "static void placement_plan_size_host_side(",
    "placement_plan compute_placement_plan(",
    "placement_plan compute_multi_device_plan(",
)
# A publish (unified_cache_publish_planned_<term>) computes its term and stores it through
# unified_cache_set_planned_<term>, so it publishes that term as a setter call does.
SETTER_RE = re.compile(r"\bunified_cache_(?:set|publish)_planned_(\w+)\(")
GETTER_INTO_RE = re.compile(r"\bterms\.(\w+) = (?:ggml_sycl::)?unified_cache_get_planned_(\w+)\((device(?:, owner)?)\);")
# The terms a load's model owns: read and written back under the owner the snapshot was taken for, and under no other.
OWNED_TERMS = {"moe_host_scatter_scratch_bytes", "qwen4_gdn_scratch_bytes"}
# The terms the planner publishes today; the set the scan finds must hold them, so a scan that read the wrong bodies
# cannot pass by finding nothing.
PLANNER_TERMS_TODAY = {
    "moe_host_scatter_scratch_bytes",
    "moe_control_requirement",
    "onednn_graph_scratch_shape",
    "nonfa_attn_scratch_shape",
    "moe_mmvq_scratch_bytes",
    "moe_mmid_device_pool_bytes",
    "qwen4_gdn_scratch_bytes",
}


def planner_published(uc: str) -> set:
    c = code(uc)
    names = set()
    for sig in PLANNER_SIGS:
        for body in definition_bodies(c, sig):
            names.update(SETTER_RE.findall(body))
    return names


def claim_helper_restores_every_planner_term(uc: str, uch: str, gs: str) -> bool:
    """Every term the planner publishes is read by the helper's snapshot into a field and written back by its restore
    from that field, through the term's own getter and setter. A term the load's model owns is read and written under
    that owner. The helper is declared in the cache's header and defined in the cache, and the backend defines no helper
    of its own."""
    published = planner_published(uc)
    helper = fn_body(code(uch), HELPER_SIG)
    c = code(uc)
    snap = fn_body(c, SNAPSHOT_SIG)
    restore = fn_body(c, RESTORE_SIG)
    if not (published >= PLANNER_TERMS_TODAY and snap and restore and all(d in helper for d in HELPER_DECLS)):
        return False
    if re.search(r"\bstruct \w*planner_published_terms\b", code(gs)):
        return False
    if "terms.owner = owner;" not in snap:
        return False
    getters = GETTER_INTO_RE.findall(snap)
    if {term for _, term, args in getters if args != "device"} != OWNED_TERMS:
        return False
    field_of = {term: field for field, term, _ in getters}
    for term in published:
        field = field_of.get(term)
        call = f"unified_cache_set_planned_{term}("
        at = restore.find(call)
        if field is None or at == -1:
            return False
        args = call_args(restore, at)
        if term in OWNED_TERMS and args.pop() != "owner":
            return False
        if not args or args[0] != "device" or not all(a == field or a.startswith(field + ".") for a in args[1:]):
            return False
    return True


# ---- the stage snapshots before the plan with the room and restores in the fallback before the ensure ----

COMPUTE_SIG = "static bool compute_and_store_plan_for_inventory(ggml_backend_sycl_context * ctx, size_t vram_budget,"
ENTRY_ENSURE = "!ggml_sycl_ensure_load_arena_zones(ctx->device, refusal)) {"
SNAPSHOT = (
    "const ggml_sycl::planner_published_terms published_before = "
    "ggml_sycl::planner_published_terms::snapshot(ctx->device, g_placement_kv_info.load_owner);"
)
FIRST_PLAN = "plan_candidate = plan_single_device(true);"
FALLBACK = "if (!placed) {"
REPUBLISH = "(void) ggml_sycl_publish_load_ubatch_scratch(ctx->device, g_placement_kv_info.n_ubatch);"
RESTORE = "published_before.restore(ctx->device);"
FALLBACK_ENSURE = ("if (!ggml_sycl::unified_cache_ensure_planned_arena_zones(ctx->device, &refusal, "
                   "ggml_sycl_load_arena_options())) {")
FALLBACK_PLAN = "plan_candidate = plan_single_device(false);"


def claim_snapshot_before_the_plan_with_room(gs: str) -> bool:
    """The snapshot is taken once, after the entry ensure proved the zones hold the terms, and before the first plan
    with the room publishes any."""
    body = fn_body(code(gs), COMPUTE_SIG)
    snap_at = body.find(SNAPSHOT)
    return (
        body.count(SNAPSHOT) == 1
        and ordered(body, ENTRY_ENSURE, SNAPSHOT, FIRST_PLAN)
        and body.find(FIRST_PLAN) > snap_at
        and "plan_single_device(true)" not in body[:snap_at]
    )


def claim_fallback_restores_before_the_ensure(gs: str) -> bool:
    """The fallback publishes the planning shape again, restores the snapshot, and only then sizes the zones and plans
    without the room, which publishes its own terms."""
    body = fn_body(code(gs), COMPUTE_SIG)
    fallback = block_at(body, body.find(FALLBACK))
    return bool(fallback) and ordered(fallback, REPUBLISH, RESTORE, FALLBACK_ENSURE, FALLBACK_PLAN)


# ---- the MoE MMID workspace's device pools are published from the pools the plan settled on ----

POOL_PUBLISH_SIG = "static void publish_moe_mmid_device_pool_term(const placement_plan & plan)"
POOL_PUBLISH_CALL = "publish_moe_mmid_device_pool_term(plan);"
SINGLE_SIG = "placement_plan compute_placement_plan(const std::vector<placement_tensor_info> & tensor_inventory,"
# Both planners have an overload taking (name, size) pairs that only forwards, so each signature names the
# placement_tensor_info inventory to reach the body that plans.
MULTI_SIG = (
    "placement_plan compute_multi_device_plan(const std::vector<device_budget> & device_budgets, "
    "const std::vector<placement_tensor_info> & tensor_inventory,"
)
# What settles the pools, in the order both planners run it, then the publish: the host-side sizing can still reject
# them (populate_host_zone_sizing), so the publish comes after it.
POOL_SETTLED = (
    "plan_moe_mmid_workspaces(plan, tensor_inventory, kv_info.n_expert_used);",
    "validate_moe_mmid_execution_owners(plan);",
    "reject_moe_mmid_workspaces(plan);",
    "placement_plan_size_host_side(",
    POOL_PUBLISH_CALL,
)
POOL_BODY = (
    "std::vector<int> devices = plan.devices; if (devices.empty()) { devices.push_back(plan.device_id); }",
    "for (int device : devices) { size_t device_pool_bytes = 0;",
    "if (plan.moe_mmid_workspace_valid) {",
    "for (const moe_mmid_owner_workspace_plan & workspace : plan.moe_mmid_workspaces) {",
    # The setter follows the loop directly, so every device of the plan is written, 0 included: a publish that skipped
    # a device with no pool would leave an earlier plan's pool on it.
    "if (workspace.valid && workspace.owner_device == device) { device_pool_bytes += workspace.device_pool_bytes; } } "
    "} unified_cache_set_planned_moe_mmid_device_pool_bytes(device, device_pool_bytes);",
)


def claim_pool_term_is_the_settled_pools(uc: str) -> bool:
    """publish_moe_mmid_device_pool_term() publishes, for every device of the plan, the device pools of the
    workspaces that device owns, and 0 when the plan's pools are not valid. Both planners call it once, after every
    step that can reject the pools."""
    c = code(uc)
    publish = fn_body(c, POOL_PUBLISH_SIG)
    planners = (fn_body(c, SINGLE_SIG), fn_body(c, MULTI_SIG))
    return (
        bool(publish)
        and ordered(publish, *POOL_BODY)
        and all(ordered(body, *POOL_SETTLED) and body.count(POOL_PUBLISH_CALL) == 1 for body in planners)
        and c.count(POOL_PUBLISH_CALL) == 2
    )


# ---- the dense-scratch fit check counts the pool with the RUNTIME tenants that do not follow n_ubatch ----

FIT_SIG = "bool unified_cache_dense_scratch_runtime_fit(int device_id,"
FIT_POOL = (
    "const size_t moe_mmid_device_pool = unified_cache_get_planned_moe_mmid_device_pool_bytes(device_id);",
    "other = moe_mmid_device_pool > SIZE_MAX - other ? SIZE_MAX : other + moe_mmid_device_pool;",
    "const bool fits = other <= zone_bytes && need <= zone_bytes - other;",
)


def claim_fit_check_counts_the_pool(uc: str) -> bool:
    """The dense-scratch fit check adds the pool to `other` before it answers: the zone was raised by the pool, so a
    rung admitted into that room would take the room the pool holds for the context's lifetime."""
    return ordered(fn_body(code(uc), FIT_SIG), *FIT_POOL)


# ---- the load's late pass sizes the zones from the terms the early pass published, before it packs ----

EARLY_SIG = "static int ggml_sycl_compute_placement_plan_early_impl("
LATE_SIG = "static std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> ggml_sycl_set_tensor_inventory_impl("
STAGE_CALL = "if (!compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)) {"
MULTI_PLAN = "plan_candidate = plan_multi_device();"
LOAD_SIG = "bool llama_model_base::load_tensors(llama_model_loader & ml)"
EARLY_CALL = "llama_model_sycl_compute_early_plan(ml, *this, use_mlock, __func__);"
LATE_CALL = "llama_model_sycl_set_late_inventory(ml, *this, use_mlock, __func__);"


def claim_late_pass_sizes_the_zones_before_it_packs(gs: str, model: str) -> bool:
    """A term a plan publishes after it packs reaches the zones at the next pass: the early and the late inventory
    pass both run the stage, the stage's entry ensure comes before any plan it makes, single-device or multi-device,
    and load_tensors runs the early pass before the late one."""
    c = code(gs)
    stage = fn_body(c, COMPUTE_SIG)
    ensure_at = stage.find(ENTRY_ENSURE)
    load = fn_body(code(model), LOAD_SIG)
    return (
        STAGE_CALL in fn_body(c, EARLY_SIG)
        and STAGE_CALL in fn_body(c, LATE_SIG)
        and ensure_at != -1
        and "plan_candidate =" not in stage[:ensure_at]
        and ordered(stage, ENTRY_ENSURE, MULTI_PLAN)
        and ordered(stage, ENTRY_ENSURE, FIRST_PLAN)
        and ordered(load, EARLY_CALL, LATE_CALL)
    )


# ---- the plan dry run restores through the same helper ----

DRY_SIG = "struct ggml_sycl_plan_dry_run_saved_state"
DRY_FIELD = "ggml_sycl::planner_published_terms planner;"
DRY_SNAPSHOT = "s.planner = ggml_sycl::planner_published_terms::snapshot(d);"
DRY_RESTORE = "s.planner.restore(d);"


def claim_dry_run_restores_through_the_helper(uc: str, gs: str) -> bool:
    """The dry run keeps the planner's terms in the helper and writes them back through it, and calls none of the
    planner's setters itself, so the list of terms lives in one place."""
    dry = fn_body(code(gs), DRY_SIG)
    published = planner_published(uc)
    return (
        bool(dry)
        and DRY_FIELD in dry
        and DRY_SNAPSHOT in dry
        and DRY_RESTORE in dry
        and bool(published)
        and not any(f"unified_cache_set_planned_{term}(" in dry for term in published)
    )


# ---- tests ----


def test_the_runtime_requirement_is_the_pure_sum():
    assert claim_requirement_is_the_pure_sum(UC, ZS)


def test_one_helper_restores_every_term_the_planner_publishes():
    assert claim_helper_restores_every_planner_term(UC, UCH, GS)


def test_the_snapshot_is_taken_before_the_plan_with_the_room():
    assert claim_snapshot_before_the_plan_with_room(GS)


def test_the_fallback_restores_before_it_sizes_the_zones():
    assert claim_fallback_restores_before_the_ensure(GS)


def test_the_dry_run_restores_through_the_helper():
    assert claim_dry_run_restores_through_the_helper(UC, GS)


def test_the_mmid_pool_term_is_the_pools_the_plan_settled_on():
    assert claim_pool_term_is_the_settled_pools(UC)


def test_the_fit_check_counts_the_mmid_pool():
    assert claim_fit_check_counts_the_pool(UC)


def test_the_late_pass_sizes_the_zones_before_it_packs():
    assert claim_late_pass_sizes_the_zones_before_it_packs(GS, MODEL)


# ---- mutation witnesses: each applies the regression a check guards and must make it fail ----


def test_witness_getter_sums_its_own_terms():
    m = mutate_in(UC, REQ_SIG, REQ_RETURN, "*out = base + mmq_src1 + dequant_f16 + compute + state; return true;")
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_getter_leaves_out_the_host_scatter_term():
    m = mutate_in(UC, REQ_SIG, "terms.moe_host_scatter = scratch.host_scatter;", "")
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_pure_sum_leaves_out_the_host_scatter_term():
    m = mutate_in(ZS, PURE_SIG, "{ terms.moe_host_scatter, ", "{ ")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_pure_totals_count_one_context():
    m = mutate_in(ZS, PURE_TOTALS_SIG, "zone_saturating_shares(set.host_scatter, contexts)", "set.host_scatter")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_a_model_leaves_out_its_context_count():
    m = mutate_in(UC, MODEL_SCRATCH_SIG, MODEL_CONTEXTS, "")
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_a_model_counts_the_devices_contexts():
    m = mutate_in(UC, MODEL_SCRATCH_SIG, MODEL_CONTEXTS,
                  "model.contexts = planned_scratch_totals_locked(device_id).contexts;")
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_totals_leave_out_a_plan_made_outside_a_load():
    m = mutate_in(UC, TOTALS_SIG, TOTALS[2], "totals.host_scatter = sums.host_scatter;")
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_pure_sum_adds_unchecked():
    m = mutate_in(ZS, PURE_SIG, "if (term == SIZE_MAX || term > SIZE_MAX - total) { return false; } ", "")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_pure_sum_answers_a_total_that_did_not_fit():
    m = mutate_in(ZS, PURE_SIG, "term == SIZE_MAX || ", "")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_restore_leaves_the_host_scatter_term_published():
    m = mutate_in(UC, RESTORE_SIG, "unified_cache_set_planned_moe_host_scatter_scratch_bytes(device, scatter, owner);", "")
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_snapshot_never_reads_the_host_scatter_term():
    m = mutate_in(
        UC,
        SNAPSHOT_SIG,
        "terms.scatter = unified_cache_get_planned_moe_host_scatter_scratch_bytes(device, owner);",
        "terms.scatter = 0;",
    )
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_restore_writes_a_constant():
    m = mutate_in(
        UC,
        RESTORE_SIG,
        "unified_cache_set_planned_moe_host_scatter_scratch_bytes(device, scatter, owner);",
        "unified_cache_set_planned_moe_host_scatter_scratch_bytes(device, 0, owner);",
    )
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_restore_writes_an_owned_term_under_no_owner():
    m = mutate_in(
        UC,
        RESTORE_SIG,
        "unified_cache_set_planned_qwen4_gdn_scratch_bytes(device, qwen4_gdn, owner);",
        "unified_cache_set_planned_qwen4_gdn_scratch_bytes(device, qwen4_gdn);",
    )
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_snapshot_reads_an_owned_term_under_no_owner():
    m = mutate_in(UC, SNAPSHOT_SIG, "qwen4_gdn_scratch_bytes(device, owner)", "qwen4_gdn_scratch_bytes(device)")
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_stage_snapshots_under_no_owner():
    m = mutate(GS, SNAPSHOT, SNAPSHOT.replace(", g_placement_kv_info.load_owner", ""))
    assert not claim_snapshot_before_the_plan_with_room(m)


def test_witness_restore_leaves_the_moe_mmvq_bound_published():
    m = mutate_in(UC, RESTORE_SIG, "unified_cache_set_planned_moe_mmvq_scratch_bytes(device, moe_mmvq);", "")
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_snapshot_never_reads_the_moe_mmvq_bound():
    m = mutate_in(
        UC,
        SNAPSHOT_SIG,
        "terms.moe_mmvq = unified_cache_get_planned_moe_mmvq_scratch_bytes(device);",
        "terms.moe_mmvq = 0;",
    )
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_helper_no_longer_declared_in_the_cache_header():
    m = mutate_in(UCH, HELPER_SIG, HELPER_DECLS[1], "")
    assert not claim_helper_restores_every_planner_term(UC, m, GS)


def test_witness_backend_keeps_a_helper_of_its_own():
    m = code(GS) + " struct ggml_sycl_planner_published_terms { size_t scatter = 0; };"
    assert not claim_helper_restores_every_planner_term(UC, UCH, m)


def test_witness_planner_publishes_a_term_the_helper_does_not_know():
    sig = "static void populate_host_zone_sizing("
    c = code(UC)
    body = fn_body(c, sig)
    assert body, "witness anchor populate_host_zone_sizing is not in the source"
    s = c.find(body, c.find(sig))
    m = c[:s] + "{ unified_cache_set_planned_new_side_effect_bytes(plan.device_id, 1); " + c[s + 1 :]
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_snapshot_after_the_plan_with_the_room():
    m = mutate(mutate(GS, SNAPSHOT, ""), FIRST_PLAN, FIRST_PLAN + " " + SNAPSHOT)
    assert not claim_snapshot_before_the_plan_with_room(m)


def test_witness_snapshot_before_the_entry_ensure():
    body = fn_body(code(GS), COMPUTE_SIG)
    assert ENTRY_ENSURE in body, "witness anchor: the entry ensure is not in the stage"
    m = mutate(mutate(GS, SNAPSHOT, ""), "if (ggml_sycl::get_unified_cache_for_device(ctx->device) && " + ENTRY_ENSURE,
               SNAPSHOT + " if (ggml_sycl::get_unified_cache_for_device(ctx->device) && " + ENTRY_ENSURE)
    assert not claim_snapshot_before_the_plan_with_room(m)


def test_witness_fallback_without_the_restore():
    m = mutate_in(GS, COMPUTE_SIG, RESTORE, "")
    assert not claim_fallback_restores_before_the_ensure(m)


def test_witness_fallback_restores_after_the_ensure():
    m = mutate_in(GS, COMPUTE_SIG, RESTORE + " " + FALLBACK_ENSURE, FALLBACK_ENSURE + " " + RESTORE)
    assert not claim_fallback_restores_before_the_ensure(m)


def test_witness_fallback_restores_a_snapshot_of_its_own():
    m = mutate_in(
        GS, COMPUTE_SIG, RESTORE, "ggml_sycl::planner_published_terms::snapshot(ctx->device).restore(ctx->device);"
    )
    assert not claim_fallback_restores_before_the_ensure(m)


def test_witness_dry_run_keeps_its_own_write_back():
    m = mutate_in(GS, DRY_SIG, DRY_RESTORE, "ggml_sycl::unified_cache_set_planned_moe_host_scatter_scratch_bytes(d, 0);")
    assert not claim_dry_run_restores_through_the_helper(UC, m)


def test_witness_dry_run_never_restores():
    m = mutate_in(GS, DRY_SIG, DRY_RESTORE, "")
    assert not claim_dry_run_restores_through_the_helper(UC, m)


def test_witness_getter_leaves_out_the_mmid_pool_term():
    m = mutate_in(
        UC, REQ_SIG, "terms.moe_mmid_device_pool = unified_cache_get_planned_moe_mmid_device_pool_bytes(device_id);", ""
    )
    assert not claim_requirement_is_the_pure_sum(m, ZS)


def test_witness_pure_sum_leaves_out_the_mmid_pool_term():
    m = mutate_in(ZS, PURE_SIG, " terms.moe_mmid_device_pool,", "")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_pure_sum_leaves_out_the_next_n_term():
    m = mutate_in(ZS, PURE_SIG, ", terms.nextn_dev }", " }")
    assert not claim_requirement_is_the_pure_sum(UC, m)


def test_witness_restore_leaves_the_mmid_pool_term_published():
    m = mutate_in(UC, RESTORE_SIG, "unified_cache_set_planned_moe_mmid_device_pool_bytes(device, mmid_pool);", "")
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_snapshot_never_reads_the_mmid_pool_term():
    m = mutate_in(
        UC,
        SNAPSHOT_SIG,
        "terms.mmid_pool = unified_cache_get_planned_moe_mmid_device_pool_bytes(device);",
        "terms.mmid_pool = 0;",
    )
    assert not claim_helper_restores_every_planner_term(m, UCH, GS)


def test_witness_pool_published_before_the_host_side_sizing():
    m = mutate_in(UC, SINGLE_SIG, POOL_PUBLISH_CALL, "")
    m = mutate_in(m, SINGLE_SIG, "placement_plan_size_host_side(",
                  POOL_PUBLISH_CALL + " placement_plan_size_host_side(")
    assert not claim_pool_term_is_the_settled_pools(m)


def test_witness_multi_device_planner_never_publishes_the_pool():
    m = mutate_in(UC, MULTI_SIG, POOL_PUBLISH_CALL, "")
    assert not claim_pool_term_is_the_settled_pools(m)


def test_witness_pool_published_for_a_plan_whose_pools_were_rejected():
    m = mutate_in(UC, POOL_PUBLISH_SIG, "if (plan.moe_mmid_workspace_valid) {", "if (true) {")
    assert not claim_pool_term_is_the_settled_pools(m)


def test_witness_pool_published_on_a_device_that_owns_none():
    m = mutate_in(UC, POOL_PUBLISH_SIG, "workspace.valid && workspace.owner_device == device", "workspace.valid")
    assert not claim_pool_term_is_the_settled_pools(m)


def test_witness_fit_check_leaves_out_the_mmid_pool():
    m = mutate_in(UC, FIT_SIG, FIT_POOL[1], "")
    assert not claim_fit_check_counts_the_pool(m)


def test_witness_pool_of_zero_never_published():
    m = mutate_in(
        UC,
        POOL_PUBLISH_SIG,
        "unified_cache_set_planned_moe_mmid_device_pool_bytes(device, device_pool_bytes);",
        "if (device_pool_bytes != 0) { "
        "unified_cache_set_planned_moe_mmid_device_pool_bytes(device, device_pool_bytes); }",
    )
    assert not claim_pool_term_is_the_settled_pools(m)


def test_witness_stage_plans_before_its_entry_ensure():
    m = mutate_in(GS, COMPUTE_SIG, MULTI_PLAN, "")
    m = mutate_in(m, COMPUTE_SIG, "ggml_sycl::zone_arena_refusal refusal;",
                  MULTI_PLAN + " ggml_sycl::zone_arena_refusal refusal;")
    assert not claim_late_pass_sizes_the_zones_before_it_packs(m, MODEL)


def test_witness_late_pass_skips_the_stage():
    m = mutate_in(GS, LATE_SIG, STAGE_CALL, "if (false) {")
    assert not claim_late_pass_sizes_the_zones_before_it_packs(m, MODEL)


def test_witness_load_runs_the_late_pass_first():
    m = mutate_in(MODEL, LOAD_SIG, EARLY_CALL, "")
    m = mutate_in(m, LOAD_SIG, LATE_CALL, LATE_CALL + " " + EARLY_CALL)
    assert not claim_late_pass_sizes_the_zones_before_it_packs(GS, m)


# ---- the witnesses' own anchors: a scan that reads nothing must not pass ----


def test_the_planner_scan_finds_the_terms_published_today():
    assert planner_published(UC) >= PLANNER_TERMS_TODAY


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main(["-q", __file__]))

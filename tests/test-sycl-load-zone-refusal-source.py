"""Source contract for a model load whose plan the VRAM arena's zones cannot hold: the load is refused, never aborted.

The arena's zones grow only by a rebuild, and the arena is not rebuilt while anything points into it (a live model's
allocations, or what a freed model's context left behind). A load whose planned terms need more than the zones hold
then cannot be placed. It used to abort the process; it is now refused by name and the models already on the device
keep running. These checks pin that:

No GGML_ABORT stays on the load's plan path: compute_and_store_plan_for_inventory, the two planner entries that call
it (ggml_sycl_compute_placement_plan_early_impl, ggml_sycl_set_tensor_inventory_impl), the stage, and the ring drop
the plan function calls (ggml_sycl_stage_drop_displacing_ring).

compute_and_store_plan_for_inventory returns bool. At each of its zone ensures (the entry ensure, the micro-batch
fallback's, and the ring drop's two: one asks for the zones again with the RUNTIME zone's surplus given back where the
ring takes RUNTIME room, and one asks for them with the ring put back where that give-back rebuilt the arena and the
ring is kept) a false ensure logs the refusal line, which zone_arena_refusal_text formats from what the ensure wrote,
and the plan function returns false: the ring drop answers REFUSED, and both of the plan function's plans
(multi-device and single-device) return false on it. Those four are its only false returns.

Every caller propagates it: each planner entry reports a refused plan through its plan_refused out-flag, and the stage
returns GGML_SYCL_LIFECYCLE_PLAN_REJECTED from either pass, the late one before it checks the staged candidate (a
refused plan staged none, and that check would throw an anonymous EFFECT_FAILED). The exported direct entries keep their
void signatures across the dlopen boundary; they log the refusal and stage nothing.

The refusal names need and have: the ensure writes, at the holders refusal, the three zone sizes it decided on as the
need and the arena's zone capacities, read before either refusal, as the have; at a failed reserve, the same need, the
zones the device has after the failure as the have, and those capacities, read before the rebuild destroyed the arena,
as released; the device wrapper names a device with no cache. zone_arena_refusal_text prints both for every zone, in
MB, and a short zone whose shortfall is under 0.1 MB in KB, or in bytes under 1 KB, so no shortfall prints as 0.0 MB,
and a failed reserve's released arena. At the holders refusal the ensure also writes the holders its gate refused on,
and the text names them and chooses its remedy from them (test-zone-sizing Case 38 checks the text and each remedy).

A failed load puts back what it published: the stage captures the device-wide planned terms before its first device
plans (a load_published_record per device, kept for the one open load transaction), the abort of a load's owner
effects restores them for that transaction, and load_end forgets them once the load committed. Every device-wide
unified_cache_set_planned_* call on the load's publish path (ggml_sycl_inventory_publish_planner_inputs,
populate_inventory_globals, ggml_sycl_publish_load_ubatch_scratch, ggml_sycl_publish_no_pp_moe_onednn_ring), and each
planner term, is restored by load_published_terms::restore, the one list of the terms' setters, which
load_published_record::restore calls for every group but the sum and the zone plan; the oneDNN pair's setter by the
halves' store and the sum's own store. Owner-keyed terms leave with their owner instead, and the compute term's
micro-batch is sticky by design (EXEMPT_SETTERS).

The terms are one struct, and nothing about them is kept in a second list. Each group of the load_published_group enum
has an arm in load_published_terms::restore, in take_groups and in differing, and LOAD_PUBLISHED_GROUP_ALL is every
group; each member of the struct (and of the planner's terms it holds) is read by its snapshot, written by its restore
and compared by differing. Every planned-term setter the cache's header declares is a member's (it is called by the
restore, or writes members whose setters the restore calls), or is in NOT_LOAD_PUBLISHED with the reason it is not
one, so a new device-wide setter fails here until it is either.

The restore puts back only what still holds the load's value. A runtime context transaction of a live model publishes
some of the same terms while the load runs, and the oneDNN pair's reserve raises the stored sum. Both planner entries
construct a ggml_sycl_load_published_pass right after they take g_tensor_inventory_mutex and before they publish; it
notes into the record what the pass changed, and the record takes what another publisher wrote between passes as the
value to put back. The restore takes g_tensor_inventory_mutex before the record's mutex, puts a group back only while it
still holds what the load published (each setter under its group's bit), and puts the sum back by compare-exchange from
the pair's total the load published, so a reserve's raise outside the lock survives.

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
UH = (SYCL / "unified-cache.hpp").read_text()
ZS = (SYCL / "zone-sizing.cpp").read_text()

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


# ---- the load's plan path ----

# The definitions, by the part of each signature that names the return type: compute_and_store returns bool.
COMPUTE_SIG = "static bool compute_and_store_plan_for_inventory("
EARLY_SIG = "static int ggml_sycl_compute_placement_plan_early_impl("
LATE_SIG = "static std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> ggml_sycl_set_tensor_inventory_impl("
STAGE_SIG = "ggml_sycl_lifecycle_result ggml_backend_sycl_stage_load_inventory_plan("
EXPORTED_EARLY_SIG = "void ggml_backend_sycl_compute_placement_plan_early(ggml_backend_t backend,"
EXPORTED_LATE_SIG = "void ggml_backend_sycl_set_tensor_inventory(ggml_backend_t backend,"
DROP_SIG = "static ggml_sycl_stage_ring_drop ggml_sycl_stage_drop_displacing_ring("
PATH_SIGS = (COMPUTE_SIG, EARLY_SIG, LATE_SIG, STAGE_SIG, DROP_SIG)

# The entry ensure goes through the load's last-resort ring release (test-sycl-load-stage-effect-pass-source pins it),
# which writes the same refusal.
ENTRY_ENSURE = ("if (ggml_sycl::get_unified_cache_for_device(ctx->device) && "
                "!ggml_sycl_ensure_load_arena_zones(ctx->device, refusal)) {")
FALLBACK_ENSURE = ("if (!ggml_sycl::unified_cache_ensure_planned_arena_zones(ctx->device, &refusal, "
                   "ggml_sycl_load_arena_options())) {")
REFUSE = 'GGML_LOG_ERROR("%s\\n", ggml_sycl::zone_arena_refusal_text(refusal).c_str()); return false; }'
ABORT_LINE = 'GGML_ABORT("[SYCL-PLAN] failed to size VRAM arena zones from tensor inventory");'
# Where the ring takes RUNTIME room, the zones are asked for again with the RUNTIME zone's surplus given back; where
# that rebuilt the arena and the ring is kept, they are asked for once more with the ring put back. A false ensure at
# either logs the same refusal line and answers REFUSED, which each of the plan function's two plans turns into its own
# false. Each refusal follows its own ensure.
DROP_ENSURE = "if (!ggml_sycl::unified_cache_ensure_planned_arena_zones(device, &refusal, options)) {"
DROP_RE_ENSURE = ("if (!ggml_sycl::unified_cache_ensure_planned_arena_zones(device, &refusal, "
                  "ggml_sycl_load_arena_options())) {")
DROP_REFUSE = ('GGML_LOG_ERROR("%s\\n", ggml_sycl::zone_arena_refusal_text(refusal).c_str()); '
               "return ggml_sycl_stage_ring_drop::REFUSED; }")
DROP_PROPAGATE = "case ggml_sycl_stage_ring_drop::REFUSED: return false; }"
# llama.cpp-ufix: the step that gives an announced draft smaller attention scratch sizes the zones again
DRAFT_CAP_ENSURE = ("if (!ggml_sycl::unified_cache_plan_draft_scratch_cap( ctx->device, plan_candidate, published_before, "
                    "ggml_sycl_load_arena_options(), [&] { return plan_single_device(candidate_with_room); }, "
                    "&refusal)) {")


def claim_no_abort_on_the_path(gs: str) -> bool:
    c = code(gs)
    bodies = [fn_body(c, sig) for sig in PATH_SIGS]
    return all(bodies) and not any("GGML_ABORT(" in b for b in bodies) and \
        "failed to size VRAM arena zones" not in c


def claim_every_ensure_refuses_by_name(gs: str) -> bool:
    c = code(gs)
    body = fn_body(c, COMPUTE_SIG)
    drop = fn_body(c, DROP_SIG)
    return (ordered(body, "ggml_sycl::zone_arena_refusal refusal;", ENTRY_ENSURE, REFUSE)
            and ordered(body, "published_before.restore(ctx->device);", FALLBACK_ENSURE, REFUSE)
            and ordered(body, DRAFT_CAP_ENSURE + " " + REFUSE)
            and ordered(drop, "ggml_sycl::zone_arena_refusal refusal;", DROP_ENSURE + " " + DROP_REFUSE)
            and ordered(drop, DROP_ENSURE, "ggml_sycl::zone_arena_refusal refusal;", DROP_RE_ENSURE + " " + DROP_REFUSE)
            and drop.count("unified_cache_ensure_planned_arena_zones(") == 2
            and drop.count("ggml_sycl_stage_ring_drop::REFUSED") == 2 and body.count(DROP_PROPAGATE) == 2
            and body.count("return false;") == 5 and body.rstrip("} ").endswith("return true;"))


# The stage's per-device calls and what each does with a refused plan. The late refusal is read before the staged
# candidate is checked.
STAGE_EARLY = ("bool plan_refused = false; if (early) { const int planned = "
               "ggml_sycl_compute_placement_plan_early_impl(backend, inventory, &plan_refused); "
               "if (plan_refused) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED; }")
STAGE_LATE = ("decision.snapshot = ggml_sycl_set_tensor_inventory_impl(backend, inventory, &plan_refused, "
              "decision.effects); if (plan_refused) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED; }")
STAGE_CANDIDATE_CHECK = "if (!candidate_is_current(decision.snapshot)) {"
PLAN_CALL = "compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)"
EARLY_PROPAGATE = "if (!" + PLAN_CALL + ") { if (plan_refused != nullptr) { *plan_refused = true; } return -1; }"
LATE_PROPAGATE = "if (!" + PLAN_CALL + ") { if (plan_refused != nullptr) { *plan_refused = true; } return {}; }"


def claim_every_caller_propagates(gs: str) -> bool:
    c = code(gs)
    stage = fn_body(c, STAGE_SIG)
    return (EARLY_PROPAGATE in fn_body(c, EARLY_SIG)
            and LATE_PROPAGATE in fn_body(c, LATE_SIG)
            and ordered(stage, STAGE_EARLY, STAGE_LATE, STAGE_CANDIDATE_CHECK)
            and "ggml_sycl_compute_placement_plan_early_impl(backend, inventory, nullptr);" in
            fn_body(c, EXPORTED_EARLY_SIG)
            and "(void) ggml_sycl_set_tensor_inventory_impl(backend, inventory, nullptr, effects);" in
            fn_body(c, EXPORTED_LATE_SIG))


# ---- the refusal names need and have ----

ENSURE_SIG = ("bool unified_cache::ensure_planned_arena_zones(zone_arena_refusal * refusal, "
              "const zone_arena_ensure_options & options)")
WRAPPER_SIG = ("bool unified_cache_ensure_planned_arena_zones(int device_id, zone_arena_refusal * refusal, "
               "const zone_arena_ensure_options & options)")
# The need is the three sizes the ensure decided on; the have is the arena's zones, read once before either refusal
# (a failed reserve has destroyed the arena by the time it refuses).
NEED = "refusal->need = { scratch_zone, onednn_zone, runtime_zone };"
HAVE = "refusal->have = arena_zones;"
ZONES_READ = ("arena_zones = { zone_capacity(vram_zone_id::SCRATCH), zone_capacity(vram_zone_id::ONEDNN), "
              "zone_capacity(vram_zone_id::RUNTIME) };")
HOLDERS = "refusal->holders = holders;"
# Whether the zones would have been kept had the caller not asked to release a lone PP MoE ring first.
KEEP_DEFERRED = "refusal->keep_deferred = (reservation_only && defer_keep) || runtime_keep_deferred;"
HELD_FILL = ("if (refusal != nullptr) { refusal->reason = zone_arena_refusal_reason::REBUILD_HELD; refusal->device = "
             "dev_id; " + NEED + " " + HAVE + " " + HOLDERS + " " + KEEP_DEFERRED + " } return false;")
# A SCRATCH zone short of the MoE batched MMVQ bound alone, in an arena a lone ring holds, is kept only after the ring's
# release is tried: that refusal names the same need, have and holders, and says the zones would have been kept.
SCRATCH_HELD_FILL = ("if (refusal != nullptr) { refusal->reason = zone_arena_refusal_reason::REBUILD_HELD; "
                     "refusal->device = dev_id; " + NEED + " " + HAVE + " " + HOLDERS +
                     " refusal->keep_deferred = true; } return false;")
# A failed reserve's have is what the device has after it; the arena a rebuild destroyed for it is named as released.
RESERVE_HAVE = ("refusal->have = { zone_capacity(vram_zone_id::SCRATCH), zone_capacity(vram_zone_id::ONEDNN), "
                "zone_capacity(vram_zone_id::RUNTIME) };")
RELEASED = "refusal->released = arena_zones;"
RESERVE_FILL = ("if (refusal != nullptr) { refusal->reason = zone_arena_refusal_reason::RESERVE_FAILED; "
                "refusal->device = dev_id; " + NEED + " " + RESERVE_HAVE + " " + RELEASED + " } return false;")
NO_CACHE_FILL = ("if (!cache) { if (refusal != nullptr) { refusal->reason = zone_arena_refusal_reason::NO_CACHE; "
                 "refusal->device = device_id; } return false; }")
TEXT_SIG = "std::string zone_arena_refusal_text(const zone_arena_refusal & refusal)"
TEXT_ZONES = ('"SCRATCH", refusal.need.scratch, refusal.have.scratch', '"ONEDNN", refusal.need.onednn, '
              'refusal.have.onednn', '"RUNTIME", refusal.need.runtime, refusal.have.runtime')
TEXT_FORMAT = '"%s%s need %.1f MB have %.1f MB"'
# A short zone whose shortfall would round to nothing in MB prints its need, have and shortfall in a smaller unit.
TEXT_SMALL = ('"%s%s need %.1f KB have %.1f KB (%.1f KB short)"',
              '"%s%s need %zu bytes have %zu bytes (%zu bytes short)"')
# The holders refusal's clause is composed from the holders the ensure wrote.
TEXT_HELD = "text += zone_arena_held_text(refusal.holders, refusal.device);"
TEXT_RELEASED = "refusal.released.scratch / MiB, refusal.released.onednn / MiB, refusal.released.runtime / MiB"


def claim_refusal_names_need_and_have(uc: str, zs: str) -> bool:
    c = code(uc)
    ensure = fn_body(c, ENSURE_SIG)
    text = fn_body(code(zs), TEXT_SIG)
    return (ordered(ensure, ZONES_READ, SCRATCH_HELD_FILL, "if (!zone_arena_rebuild_allowed(holders)) {", HELD_FILL,
                    "if (!arena_destroy()) {", "if (!arena_reserve(", RESERVE_FILL)
            and ensure.count("zone_arena_refusal_reason::REBUILD_HELD;") == 2
            and NO_CACHE_FILL in fn_body(c, WRAPPER_SIG)
            and all(z in text for z in TEXT_ZONES) and TEXT_FORMAT in text and all(f in text for f in TEXT_SMALL)
            and TEXT_HELD in text and TEXT_RELEASED in text)


# ---- a failed load puts back what it published ----

ABORT_SIG = "static bool ggml_sycl_abort_owner_effects_noexcept("
LOAD_END_SIG = "ggml_sycl_lifecycle_result ggml_backend_sycl_model_load_end(ggml_sycl_load_txn txn,"
CAPTURE = "ggml_sycl_load_published_terms_capture(effect.owner.load.value);"
STAGE_LOOP = "for (int i = 0; i < n_devices; ++i) {"
# The restore runs outside every try stage of the abort, as the planned-load-terms drop does, so no failed stage skips it
# and the abort gains no catch handler; it is noexcept where it is defined.
RESTORE = "ggml_sycl_load_published_terms_restore(owner.load.value);"
RESTORE_DEF = "static void ggml_sycl_load_published_terms_restore(uint64_t txn) noexcept {"
FORGET = "ggml_sycl_load_published_terms_forget(result.token.load.value);"
COMMIT_CLEANUP = "if (result.cleanup_required) {"
COMMITTED = "if (result.committed) {"
RESTORE_SIG = "static void ggml_sycl_load_published_terms_restore(uint64_t txn) noexcept"
RECORD_RESTORE_SIG = "void load_published_record::restore(int device) const noexcept"
TERMS_RESTORE_SIG = "void load_published_terms::restore(int device, uint32_t groups) const noexcept"
TERMS_SNAPSHOT_SIG = "load_published_terms load_published_terms::snapshot(int device, lifecycle::SlotToken owner)"
DIFFERING_SIG = "uint32_t load_published_terms::differing(const load_published_terms & other) const"
TAKE_GROUPS_SIG = "void load_published_terms::take_groups(const load_published_terms & from, uint32_t groups)"
PLANNER_SNAPSHOT_SIG = ("planner_published_terms planner_published_terms::snapshot(int device, "
                        "lifecycle::SlotToken owner)")
RECORD_NOTE_SIG = ("void load_published_record::note(const load_published_terms & before, "
                   "const load_published_terms & after)")
PUBLISH_SIGS = (
    "static ggml_sycl_inventory_planner_inputs ggml_sycl_inventory_publish_planner_inputs(",
    "static void populate_inventory_globals(ggml_backend_sycl_context * ctx, const ggml_sycl_tensor_inventory * "
    "inventory)",
    "static bool ggml_sycl_publish_load_ubatch_scratch(int device, uint32_t n_ubatch)",
    "static void ggml_sycl_publish_no_pp_moe_onednn_ring(int device)",
)
# Not device-wide: the compute term's micro-batch is sticky by design and every load records the same fixed planning
# value (unified-cache.hpp says so at its setter).
EXEMPT_SETTERS = {"unified_cache_set_planned_compute_term_n_ubatch"}
SETTER_RE = re.compile(r"\b(unified_cache_set_planned_\w+)\(")
# Today's device-wide setters on the publish path, so a scan that reads the wrong bodies cannot pass by finding nothing.
PUBLISH_SETTERS_TODAY = {
    "unified_cache_set_planned_pp_pipeline_scratch_bytes",
    "unified_cache_set_planned_pp_moe_onednn_scratch",
    "unified_cache_set_planned_onednn_scratchpad_pair",
    "unified_cache_set_planned_pp_moe_onednn_kv_zone_slots",
    "unified_cache_set_planned_pp_moe_onednn_row_bytes",
    "unified_cache_set_planned_pp_moe_onednn_n_ubatch",
    "unified_cache_set_planned_pp_moe_onednn_load_n_ubatch",
    "unified_cache_set_planned_flash_attn_off",
}


def publish_path_setters(gs: str) -> set:
    c = code(gs)
    found = set()
    for sig in PUBLISH_SIGS:
        found |= set(SETTER_RE.findall(fn_body(c, sig)))
    return found - EXEMPT_SETTERS


def depth_at(body: str, idx: int) -> int:
    """Brace depth at `idx` of a block that starts with its own '{': 1 is the block's top level."""
    return body.count("{", 0, idx) - body.count("}", 0, idx)


def restored_outside_every_try(c: str) -> bool:
    abort = fn_body(c, ABORT_SIG)
    k = abort.find(RESTORE)
    return k != -1 and abort.count(RESTORE) == 1 and depth_at(abort, k) == 1 and RESTORE_DEF in c


# The terms the planners publish while they compute a plan (planner_published_terms), which the record restores too.
PLANNER_SETTERS = {
    "unified_cache_set_planned_onednn_graph_scratch_shape",
    "unified_cache_set_planned_nonfa_attn_scratch_shape",
    "unified_cache_set_planned_moe_control_requirement",
    "unified_cache_set_planned_moe_host_scatter_scratch_bytes",
    "unified_cache_set_planned_moe_mmvq_scratch_bytes",
    "unified_cache_set_planned_moe_mmid_device_pool_bytes",
    "unified_cache_set_planned_qwen4_gdn_scratch_bytes",
}
# The pair's setter stores the halves and then their total as the sum. The terms' restore stores each under its own
# group: the halves on their own and the sum by its own setter, so the record can leave the sum out of what it puts back
# through the terms and put it back by compare-exchange instead, which keeps a reserve's raise.
HALVES = "unified_cache_store_planned_onednn_pair_halves(device, onednn_weights, onednn_activations);"
SUM_STORE = "unified_cache_set_planned_onednn_scratchpad_bytes(device, onednn_stored);"
SUM_CAS = "g_planned_onednn_scratchpad_bytes[device].compare_exchange_strong(published, prior.onednn_stored,"
PAIR_SETTER = "unified_cache_set_planned_onednn_scratchpad_pair"
# The record puts every group back through the terms' own restore but the two another writer moves outside the
# inventory lock: the sum, which the pair's reserve raises, and the zone plan, which the reserve also writes through.
PRIOR_RESTORE = "prior.restore(device, back & ~(LOAD_PUBLISHED_GROUP_ONEDNN_SUM | LOAD_PUBLISHED_GROUP_ZONE_PLAN));"


def terms_restored_setters(uc: str) -> set:
    body = fn_body(code(uc), TERMS_RESTORE_SIG)
    restored = set(SETTER_RE.findall(body))
    if HALVES in body and SUM_STORE in body:
        restored.add(PAIR_SETTER)
    return restored


def claim_failed_load_restores(gs: str, uc: str) -> bool:
    c = code(gs)
    stage = fn_body(c, STAGE_SIG)
    load_end = fn_body(c, LOAD_END_SIG)
    record = fn_body(code(uc), RECORD_RESTORE_SIG)
    restored = terms_restored_setters(uc)
    setters = publish_path_setters(gs)
    return (ordered(stage, CAPTURE, STAGE_LOOP)
            and restored_outside_every_try(c)
            and ordered(load_end, COMMIT_CLEANUP, FORGET, COMMITTED)
            and PRIOR_RESTORE in record and SUM_CAS in record
            and PUBLISH_SETTERS_TODAY <= setters and setters <= restored and PLANNER_SETTERS <= restored)


# ---- a failed load keeps what another publisher wrote since ----

# Each planner entry records its pass under the inventory lock it takes, before it publishes anything.
IMPL_LOCK = "std::lock_guard lock(g_tensor_inventory_mutex);"
PASS = "ggml_sycl_load_published_pass published(g_sycl_plan_load_effect_txn);"
IMPL_POPULATE = "populate_inventory_globals(ctx, inventory);"
PASS_END_SIG = "~ggml_sycl_load_published_pass()"
PASS_NOTE = "saved.devices[d].note(before[d], ggml_sycl::load_published_terms::snapshot(static_cast<int>(d)));"
# The restore takes the inventory lock before the record's mutex, the order a pass holds them in when it notes.
RESTORE_LOCKS = ("std::lock_guard inventory(g_tensor_inventory_mutex);",
                 "std::lock_guard<std::mutex> lock(saved.mutex);", "saved.devices[d].restore(static_cast<int>(d));")
# What a pass finds that this load did not write is another publisher's, and is what the restore puts back; what the load
# published of the sum is the pair's total, which is all the pair's setter writes to it.
NOTE_OTHER = "prior.take_groups(before, before.differing(written));"
NOTE_SUM = "written.onednn_stored = after.onednn_weights + after.onednn_activations;"
# A group goes back only while it holds what the load published and differs from what it held before.
HELD = ("const uint32_t back = ~load_published_terms::snapshot(device).differing(written) & "
        "prior.differing(written);")
# The groups, read from the enum: each LOAD_PUBLISHED_GROUP_<name> = 1u << <bit>, bits 0 up without a gap, and
# LOAD_PUBLISHED_GROUP_ALL the mask of all of them. A group added to the enum is checked below without an edit here.
GROUP_RE = re.compile(r"\b(LOAD_PUBLISHED_GROUP_\w+) = 1u << (\d+),")
GROUP_ALL_RE = re.compile(r"\bLOAD_PUBLISHED_GROUP_ALL = \(1u << (\d+)\) - 1,")
# What each of today's groups is known to store, so an arm that stores the wrong group's term fails too. The zone plan's
# store is on the device's existing cache.
KNOWN_GROUP_STORES = (
    ("LOAD_PUBLISHED_GROUP_PIPELINE", "unified_cache_set_planned_pp_pipeline_scratch_bytes("),
    ("LOAD_PUBLISHED_GROUP_RING", "unified_cache_set_planned_pp_moe_onednn_scratch("),
    ("LOAD_PUBLISHED_GROUP_RING", "unified_cache_set_planned_pp_moe_onednn_kv_zone_slots("),
    ("LOAD_PUBLISHED_GROUP_RING", "unified_cache_set_planned_pp_moe_onednn_n_ubatch("),
    ("LOAD_PUBLISHED_GROUP_RING", "unified_cache_set_planned_pp_moe_onednn_load_n_ubatch("),
    ("LOAD_PUBLISHED_GROUP_RING_ROWS", "unified_cache_set_planned_pp_moe_onednn_row_bytes("),
    ("LOAD_PUBLISHED_GROUP_ONEDNN_PAIR", "unified_cache_store_planned_onednn_pair_halves("),
    ("LOAD_PUBLISHED_GROUP_ONEDNN_SUM", "unified_cache_set_planned_onednn_scratchpad_bytes("),
    ("LOAD_PUBLISHED_GROUP_GRAPH", "unified_cache_set_planned_onednn_graph_scratch_shape("),
    ("LOAD_PUBLISHED_GROUP_NONFA", "unified_cache_set_planned_nonfa_attn_scratch_shape("),
    ("LOAD_PUBLISHED_GROUP_CONTROL", "unified_cache_set_planned_moe_control_requirement("),
    ("LOAD_PUBLISHED_GROUP_SCATTER", "unified_cache_set_planned_moe_host_scatter_scratch_bytes("),
    ("LOAD_PUBLISHED_GROUP_ZONE_PLAN", "cache->onednn_zone_plan_store(onednn_zone_plan);"),
    ("LOAD_PUBLISHED_GROUP_MOE_MMVQ", "unified_cache_set_planned_moe_mmvq_scratch_bytes("),
    ("LOAD_PUBLISHED_GROUP_FLASH_ATTN", "unified_cache_set_planned_flash_attn_off("),
    ("LOAD_PUBLISHED_GROUP_MOE_MMID", "unified_cache_set_planned_moe_mmid_device_pool_bytes("),
    ("LOAD_PUBLISHED_GROUP_QWEN4_GDN", "unified_cache_set_planned_qwen4_gdn_scratch_bytes("),
)
CALL_RE = re.compile(r"\b\w+\(")
# The record's zone-plan arm: the plan goes back by a test against what this load left in it.
ZONE_PLAN_ARM = "if (back & LOAD_PUBLISHED_GROUP_ZONE_PLAN) {"
PUT_BACK = "onednn_zone_plan_put_back("
# The sum is never stored plainly by the record: a plain store would put back over a reserve's raise.
SUM_PLAIN = ("unified_cache_set_planned_onednn_scratchpad_bytes(", PAIR_SETTER + "(",
             "g_planned_onednn_scratchpad_bytes[device].store(")


def published_groups(uh: str) -> list:
    """The load_published_group enum's groups in bit order; [] when a bit is skipped or repeated, or when
    LOAD_PUBLISHED_GROUP_ALL is not the mask of every one of them."""
    c = code(uh)
    found = GROUP_RE.findall(c)
    bits = [int(b) for _, b in found]
    every = GROUP_ALL_RE.search(c)
    if not found or bits != list(range(len(found))) or not every or int(every.group(1)) != len(found):
        return []
    return [g for g, _ in found]


def group_arm(body: str, group: str) -> str:
    k = body.find("if (groups & " + group + ") {")
    return block_at(body, k) if k != -1 else ""


def claim_every_group_has_its_arms(uh: str, uc: str) -> bool:
    """Each enum group has an arm in the terms' restore that stores something, an arm in take_groups, and a bit in
    differing; each store known for a group is in that group's arm and in no other arm."""
    u = code(uc)
    groups = published_groups(uh)
    terms = fn_body(u, TERMS_RESTORE_SIG)
    take = fn_body(u, TAKE_GROUPS_SIG)
    differing = fn_body(u, DIFFERING_SIG)
    return (bool(groups)
            and all(CALL_RE.search(group_arm(terms, g)) and group_arm(take, g) and (", " + g + ")") in differing
                    for g in groups)
            and all(g in groups and s in group_arm(terms, g) and terms.count(s) == 1 for g, s in KNOWN_GROUP_STORES))


def claim_restore_keeps_a_later_publish(gs: str, uc: str) -> bool:
    c = code(gs)
    u = code(uc)
    note = fn_body(u, RECORD_NOTE_SIG)
    restore = fn_body(u, RECORD_RESTORE_SIG)
    entries = [fn_body(c, sig) for sig in (EARLY_SIG, LATE_SIG)]
    zone_arm = block_at(restore, restore.find(ZONE_PLAN_ARM)) if ZONE_PLAN_ARM in restore else ""
    return (all(ordered(e, IMPL_LOCK, PASS, IMPL_POPULATE) and e.count(PASS) == 1 for e in entries)
            and PASS_NOTE in fn_body(c, PASS_END_SIG)
            and ordered(fn_body(c, RESTORE_SIG), *RESTORE_LOCKS)
            and NOTE_OTHER in note and NOTE_SUM in note
            and ordered(restore, HELD, PRIOR_RESTORE, ZONE_PLAN_ARM, SUM_CAS)
            and restore.count("prior.restore(") == 1 and PUT_BACK in zone_arm and restore.count(PUT_BACK) == 1
            and not any(p in restore for p in SUM_PLAIN))


# ---- the terms are one struct: every member and every setter is accounted for ----

TERMS_STRUCT = "struct load_published_terms"
PLANNER_STRUCT = "struct planner_published_terms"
MEMBER_RE = re.compile(r"[\w:<>]+ (\w+)(?: = [^;]+|\{\})?")


def data_members(uh: str, struct: str) -> list:
    """The data members a struct declares, in order: each declaration in its body that has no parameter list."""
    body = fn_body(code(uh), struct)[1:-1]
    members = []
    for stmt in body.split(";"):
        stmt = stmt.strip()
        m = MEMBER_RE.fullmatch(stmt) if stmt and "(" not in stmt else None
        if m:
            members.append(m.group(1))
    return members


def claim_every_member_is_read_written_and_compared(uh: str, uc: str) -> bool:
    """Each member of load_published_terms is read by the snapshot, compared by differing, taken by take_groups and
    stored by the restore, and so is each member of the planner's terms it holds. `owner` is no term but the key two of
    them are read and stored under: the snapshot takes it, and the restore stores both under it."""
    u = code(uc)
    snapshot = fn_body(u, TERMS_SNAPSHOT_SIG)
    differing = fn_body(u, DIFFERING_SIG)
    take = fn_body(u, TAKE_GROUPS_SIG)
    restore = fn_body(u, TERMS_RESTORE_SIG)
    planner_snapshot = fn_body(u, PLANNER_SNAPSHOT_SIG)
    terms = data_members(uh, TERMS_STRUCT)
    planner = data_members(uh, PLANNER_STRUCT)
    if len(terms) < 17 or len(planner) < 4 or "planner" not in terms:
        return False

    def has(text: str, pattern: str) -> bool:
        # Whole names: ring_output must not pass on ring_output_row.
        return re.search(pattern, text) is not None

    for m in terms:
        if m == "planner":
            continue
        if not (has(snapshot, rf"\bterms\.{m} = ") and has(differing, rf"\bother\.{m}\b")
                and has(take, rf"\b{m} = from\.{m};") and has(restore, rf"\b{m}\b")):
            return False
    if not ("owner" in planner and "terms.owner = owner;" in planner_snapshot
            and all(f"unified_cache_get_planned_{t}_scratch_bytes(device, owner)" in planner_snapshot
                    and f"unified_cache_set_planned_{t}_scratch_bytes(device, planner.{m}, planner.owner);" in restore
                    for t, m in (("moe_host_scatter", "scatter"), ("qwen4_gdn", "qwen4_gdn")))):
        return False
    for m in planner:
        if m == "owner":
            continue
        if not (has(planner_snapshot, rf"\bterms\.{m} = ") and has(differing, rf"\bb\.{m}\b")
                and has(take, rf"\bplanner\.{m} = from\.planner\.{m};") and has(restore, rf"\bplanner\.{m}\b")):
            return False
    return "terms.planner = planner_published_terms::snapshot(device, owner);" in snapshot


# Every planned-term setter the cache declares or defines (its header, and the cache's own file for a file-local one),
# by the verb that writes a planned figure.
DECLARED_SETTER_RE = re.compile(r"\b(unified_cache_(?:set|raise|publish|store|add|put)_planned_\w+)\(")
# The named exclusion table: each declared setter that writes no member of load_published_terms, and why.
NOT_LOAD_PUBLISHED = {
    "unified_cache_set_planned_load_term":
        "owner-keyed: the compute and state terms' common store; an owner's terms leave with it",
    "unified_cache_set_planned_mmq_src1_scratch":
        "owner-keyed: an owner's inputs leave with it (unified_cache_drop_planned_load_terms)",
    "unified_cache_set_planned_dequant_f16_scratch":
        "owner-keyed: an owner's inputs leave with it (unified_cache_drop_planned_load_terms)",
    "unified_cache_set_planned_compute_term":
        "owner-keyed: an owner's term leaves with it (unified_cache_drop_planned_load_terms)",
    "unified_cache_set_planned_state_term":
        "owner-keyed: an owner's term leaves with it (unified_cache_drop_planned_load_terms)",
    "unified_cache_set_planned_compute_term_n_ubatch":
        "sticky by design: a record no live term uses is harmless, and each load records its own before it plans",
    "unified_cache_set_planned_scratch_hold":
        "context-keyed: a backend context publishes the hold and its teardown releases its own",
}
# A declared setter the restore does not call because it writes members the restore stores through their own setters:
# its definition calls each of these, and the terms' restore calls each of them too.
WRITES_THROUGH = {
    PAIR_SETTER: ("unified_cache_store_planned_onednn_pair_halves(", "unified_cache_set_planned_onednn_scratchpad_bytes("),
    "unified_cache_publish_planned_onednn_graph_scratch_shape": ("unified_cache_set_planned_onednn_graph_scratch_shape(",),
}
# A declared setter that only raises a member, as a live context's transaction does under the inventory lock after the
# load that published it: it writes the store the member's own setter writes, and the terms' restore calls that setter.
# A raise since the load published leaves the group differing from what the load wrote, so a failed load's record keeps
# it, and the last release stores the default through the same setter.
RAISES = {
    "unified_cache_raise_planned_moe_mmvq_scratch_bytes": "unified_cache_set_planned_moe_mmvq_scratch_bytes",
}
STORE_RE = re.compile(r"\b(g_planned_\w+)\[device_id\]")


def definition_body(text: str, name: str) -> str:
    """The body of the function `name` defines in `text` (as code()): a return type, the name, its parameter list,
    then '{'. A call is never preceded by a bare type name and a space."""
    m = re.search(rf"\b\w+ {re.escape(name)}\([^;{{}}]*\)\s*\{{", text)
    return block_at(text, m.end() - 1) if m else ""


def classified_setters(uh: str, uc: str) -> tuple:
    """(declared, members, excluded): every planned-term setter the cache declares or defines, those that write
    load_published_terms members, and those the exclusion table names."""
    u = code(uc)
    declared = set(DECLARED_SETTER_RE.findall(code(uh))) | set(DECLARED_SETTER_RE.findall(u))
    restore = fn_body(u, TERMS_RESTORE_SIG)
    members = set(DECLARED_SETTER_RE.findall(restore))
    for setter, parts in WRITES_THROUGH.items():
        body = definition_body(u, setter)
        if all(p in body and p in restore for p in parts):
            members.add(setter)
    for raiser, setter in RAISES.items():
        stores = set(STORE_RE.findall(definition_body(u, raiser)))
        if stores and stores == set(STORE_RE.findall(definition_body(u, setter))) and setter + "(" in restore:
            members.add(raiser)
    return declared, members, set(NOT_LOAD_PUBLISHED)


def claim_every_planned_setter_is_a_member_or_excluded(uh: str, uc: str) -> bool:
    declared, members, excluded = classified_setters(uh, uc)
    return (len(declared) >= 18 and declared <= members | excluded and not members & excluded
            and excluded <= declared and set(WRITES_THROUGH) <= members and set(RAISES) <= members)


def claim_the_record_stores_through_the_terms_alone(uc: str) -> bool:
    """The record stores no term through a setter of its own: each group it puts back with a plain store goes through
    the terms' restore, the one list of what a load publishes."""
    record = fn_body(code(uc), RECORD_RESTORE_SIG)
    return PRIOR_RESTORE in record and not DECLARED_SETTER_RE.search(record)


# ---- the claims, and a witness per claim ----


def test_no_abort_on_the_load_plan_path():
    assert claim_no_abort_on_the_path(GS), (
        "a GGML_ABORT is on the load's plan path, or one of its functions is gone: a load whose zones cannot be sized "
        "must be refused, never abort the process")


def test_witness_entry_ensure_aborts():
    assert not claim_no_abort_on_the_path(mutate_in(GS, COMPUTE_SIG, "return false; }", ABORT_LINE + " }"))


def test_every_ensure_refuses_by_name():
    assert claim_every_ensure_refuses_by_name(GS), (
        "compute_and_store_plan_for_inventory does not return bool, or a zone ensure that fails does not log the "
        "refusal line and return false")


def test_witness_entry_ensure_fills_no_refusal():
    m = mutate_in(GS, COMPUTE_SIG, "!ggml_sycl_ensure_load_arena_zones(ctx->device, refusal)) { GGML_LOG",
                  "!ggml_sycl::unified_cache_ensure_planned_arena_zones(ctx->device)) { GGML_LOG")
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_fallback_ensure_plans_on():
    c = code(GS)
    body = fn_body(c, COMPUTE_SIG)
    k = body.find(FALLBACK_ENSURE)
    assert k != -1, "witness anchor: the fallback ensure"
    tail = body[k:].replace("return false; }", "}", 1)
    m = c.replace(body, body[:k] + tail, 1)
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_draft_cap_refusal_plans_on():
    c = code(GS)
    body = fn_body(c, COMPUTE_SIG)
    k = body.find(DRAFT_CAP_ENSURE)
    assert k != -1, "witness anchor: the draft cap step"
    tail = body[k:].replace("return false; }", "}", 1)
    m = c.replace(body, body[:k] + tail, 1)
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_drop_ensure_aborts():
    # Not ABORT_LINE: its text alone fails the claim wherever it lands, so it would not show the drop is on the path.
    m = mutate_in(GS, DROP_SIG, "return ggml_sycl_stage_ring_drop::REFUSED; }",
                  'GGML_ABORT("[SYCL-PLAN] the ring drop cannot ask for the zones"); }')
    assert not claim_no_abort_on_the_path(m)


def test_witness_drop_refusal_plans_on():
    m = mutate_in(GS, DROP_SIG, "return ggml_sycl_stage_ring_drop::REFUSED; }",
                  "return ggml_sycl_stage_ring_drop::DROPPED; }")
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_drop_refusal_names_nothing():
    m = mutate_in(GS, DROP_SIG, 'GGML_LOG_ERROR("%s\\n", ggml_sycl::zone_arena_refusal_text(refusal).c_str()); ', "")
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_drop_re_ensure_refusal_plans_on():
    c = code(GS)
    drop = fn_body(c, DROP_SIG)
    k = drop.find(DROP_RE_ENSURE)
    assert k != -1, "witness anchor: the put-back's ensure"
    tail = drop[k:].replace("return ggml_sycl_stage_ring_drop::REFUSED; }", "}", 1)
    m = c.replace(drop, drop[:k] + tail, 1)
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_drop_re_ensure_names_nothing():
    c = code(GS)
    drop = fn_body(c, DROP_SIG)
    k = drop.find(DROP_RE_ENSURE)
    assert k != -1, "witness anchor: the put-back's ensure"
    tail = drop[k:].replace('GGML_LOG_ERROR("%s\\n", ggml_sycl::zone_arena_refusal_text(refusal).c_str()); ', "", 1)
    assert tail != drop[k:], "witness anchor: the put-back's refusal line"
    m = c.replace(drop, drop[:k] + tail, 1)
    assert not claim_every_ensure_refuses_by_name(m)


def test_witness_plan_ignores_the_drop_refusal():
    m = mutate_in(GS, COMPUTE_SIG, DROP_PROPAGATE, "case ggml_sycl_stage_ring_drop::REFUSED: break; }")
    assert not claim_every_ensure_refuses_by_name(m)


def test_every_caller_propagates_the_refusal():
    assert claim_every_caller_propagates(GS), (
        "a caller drops the refused plan: each planner entry must report it through plan_refused, and the stage must "
        "return GGML_SYCL_LIFECYCLE_PLAN_REJECTED from both passes, the late one before it checks the candidate")


def test_witness_stage_early_ignores_the_refusal():
    m = mutate_in(GS, STAGE_SIG, "if (plan_refused) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED; } if (planned >= 0) {",
                  "if (planned >= 0) {")
    assert not claim_every_caller_propagates(m)


def test_witness_stage_late_checks_the_candidate_first():
    late_check = "if (plan_refused) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED; }"
    m = mutate_in(GS, STAGE_SIG, STAGE_LATE,
                  "decision.snapshot = ggml_sycl_set_tensor_inventory_impl(backend, inventory, &plan_refused, "
                  "decision.effects);")
    m = mutate_in(m, STAGE_SIG, "if (ggml_sycl_stage_refuse_lazy_plan(decision.snapshot->plan.get(), early)) {",
                  late_check + " if (ggml_sycl_stage_refuse_lazy_plan(decision.snapshot->plan.get(), early)) {")
    assert not claim_every_caller_propagates(m)


def test_witness_late_entry_drops_the_flag():
    m = mutate_in(GS, LATE_SIG, "if (plan_refused != nullptr) { *plan_refused = true; } return {}; }", "}")
    assert not claim_every_caller_propagates(m)


def test_witness_early_entry_drops_the_flag():
    m = mutate_in(GS, EARLY_SIG, EARLY_PROPAGATE, "(void) " + PLAN_CALL + ";")
    assert not claim_every_caller_propagates(m)


# The exported entries keep their void signatures across the dlopen boundary: one that asks for the refusal itself and
# aborts on it would take the process down where the stage refuses the load.
def test_witness_exported_early_entry_aborts_on_the_flag():
    m = mutate_in(GS, EXPORTED_EARLY_SIG, "ggml_sycl_compute_placement_plan_early_impl(backend, inventory, nullptr);",
                  "bool refused = false; ggml_sycl_compute_placement_plan_early_impl(backend, inventory, &refused); "
                  "GGML_ASSERT(!refused);")
    assert not claim_every_caller_propagates(m)


def test_witness_exported_late_entry_aborts_on_the_flag():
    m = mutate_in(GS, EXPORTED_LATE_SIG,
                  "(void) ggml_sycl_set_tensor_inventory_impl(backend, inventory, nullptr, effects);",
                  "bool refused = false; (void) ggml_sycl_set_tensor_inventory_impl(backend, inventory, &refused, "
                  "effects); GGML_ASSERT(!refused);")
    assert not claim_every_caller_propagates(m)


def test_refusal_names_need_and_have():
    assert claim_refusal_names_need_and_have(UC, ZS), (
        "the ensure does not write each zone's need (the sizes it decided on) and have (the arena's capacities) at "
        "every false exit, or zone_arena_refusal_text does not print both for every zone")


def test_witness_need_written_from_the_capacities():
    m = mutate_in(UC, ENSURE_SIG, "REBUILD_HELD; refusal->device = dev_id; " + NEED,
                  "REBUILD_HELD; refusal->device = dev_id; refusal->need = arena_zones;")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_held_refusal_writes_its_need_from_the_capacities():
    m = mutate_in(UC, ENSURE_SIG, HELD_FILL, HELD_FILL.replace(NEED, "refusal->need = arena_zones;"))
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_held_refusal_drops_its_holders():
    m = mutate_in(UC, ENSURE_SIG, HELD_FILL, HELD_FILL.replace(HOLDERS, ""))
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_scratch_refusal_says_nothing_would_be_kept():
    m = mutate_in(UC, ENSURE_SIG, "refusal->keep_deferred = true;", "refusal->keep_deferred = false;")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_a_third_held_refusal_that_names_nothing():
    m = mutate_in(UC, ENSURE_SIG, "if (!arena_destroy()) {", "if (refusal != nullptr) { refusal->reason = "
                  "zone_arena_refusal_reason::REBUILD_HELD; } if (!arena_destroy()) {")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_reserve_failure_writes_nothing():
    m = mutate_in(UC, ENSURE_SIG, RESERVE_FILL, "return false;")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_have_read_after_the_arena_is_destroyed():
    m = mutate_in(UC, ENSURE_SIG, ZONES_READ, "")
    m = mutate_in(m, ENSURE_SIG, "if (!arena_reserve(", ZONES_READ + " if (!arena_reserve(")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_text_drops_the_have():
    m = mutate_in(ZS, TEXT_SIG, TEXT_FORMAT, '"%s%s need %.1f MB"')
    assert not claim_refusal_names_need_and_have(UC, m)


def test_witness_reserve_failure_names_the_destroyed_arena_as_have():
    m = mutate_in(UC, ENSURE_SIG, RESERVE_HAVE + " " + RELEASED, HAVE)
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_text_drops_the_released_arena():
    m = mutate_in(ZS, TEXT_SIG, TEXT_RELEASED, "0.0, 0.0, 0.0")
    assert not claim_refusal_names_need_and_have(UC, m)


def test_witness_held_refusal_writes_no_holders():
    m = mutate_in(UC, ENSURE_SIG, HOLDERS, "")
    assert not claim_refusal_names_need_and_have(m, ZS)


def test_witness_text_remedy_ignores_the_holders():
    m = mutate_in(ZS, TEXT_SIG, TEXT_HELD, "text += zone_arena_held_text(zone_arena_holders{}, refusal.device);")
    assert not claim_refusal_names_need_and_have(UC, m)


def test_witness_text_prints_a_small_shortfall_in_mb():
    m = mutate_in(ZS, TEXT_SIG, TEXT_SMALL[0], '"%s%s need %.1f MB have %.1f MB (%.1f MB short)"')
    assert not claim_refusal_names_need_and_have(UC, m)


def test_a_failed_load_puts_back_what_it_published():
    assert claim_failed_load_restores(GS, UC), (
        "a failed load does not put back the device-wide terms it published: the stage must capture them before its "
        "first device plans, the owner-effects abort must restore them, load_end must forget them once committed, "
        "and the restore must call every device-wide setter on the load's publish path")


def test_witness_abort_restores_nothing():
    m = mutate_in(GS, ABORT_SIG, RESTORE, "")
    assert not claim_failed_load_restores(m, UC)


def test_witness_restore_inside_a_try_stage():
    m = mutate_in(GS, ABORT_SIG, RESTORE, "try { " + RESTORE + " } catch (...) { clean = false; }")
    assert not claim_failed_load_restores(m, UC)


def test_witness_restore_declared_throwing():
    m = code(GS).replace(RESTORE_DEF, RESTORE_DEF.replace(" noexcept {", " {"), 1)
    assert not claim_failed_load_restores(m, UC)


def test_witness_capture_after_the_first_device():
    m = mutate_in(GS, STAGE_SIG, CAPTURE, "")
    m = mutate_in(m, STAGE_SIG, "rollback.started = true;", "rollback.started = true; " + CAPTURE)
    assert not claim_failed_load_restores(m, UC)


def test_witness_restore_drops_the_slot_zones():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_pp_moe_onednn_kv_zone_slots(", "(void) (")
    assert not claim_failed_load_restores(GS, m)


def test_witness_restore_drops_a_planner_term():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_moe_host_scatter_scratch_bytes(", "(void) (")
    assert not claim_failed_load_restores(GS, m)


def test_witness_record_restores_nothing_through_the_terms():
    m = mutate_in(UC, RECORD_RESTORE_SIG, PRIOR_RESTORE, "")
    assert not claim_failed_load_restores(GS, m)


def test_witness_terms_restore_stores_the_pair_and_not_its_halves():
    # The pair's setter stores the sum too, so the halves' group would write over the sum's.
    m = mutate_in(UC, TERMS_RESTORE_SIG, HALVES, PAIR_SETTER + "(device, onednn_weights, onednn_activations);")
    assert not claim_every_group_has_its_arms(UH, m)


def test_witness_restore_drops_the_moe_mmvq_bound():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_moe_mmvq_scratch_bytes(", "(void) (")
    assert not claim_failed_load_restores(GS, m)


def test_witness_restore_drops_the_mmid_pool_term():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_moe_mmid_device_pool_bytes(", "(void) (")
    assert not claim_failed_load_restores(GS, m)


def test_witness_restore_drops_the_sum():
    m = mutate_in(UC, RECORD_RESTORE_SIG, SUM_CAS, "std::atomic<size_t>{}.compare_exchange_strong(published, "
                  "prior.onednn_stored,")
    assert not claim_failed_load_restores(GS, m)


def test_witness_publish_path_gains_an_unrestored_setter():
    m = mutate_in(GS, PUBLISH_SIGS[1], "g_model_n_layer = inventory->n_layer;",
                  "ggml_sycl::unified_cache_set_planned_scratch_hold(ctx->device, 0, 0); "
                  "g_model_n_layer = inventory->n_layer;")
    assert not claim_failed_load_restores(m, UC)


def test_witness_forget_before_the_commit_cleanup():
    m = mutate_in(GS, LOAD_END_SIG, FORGET, "")
    m = mutate_in(m, LOAD_END_SIG, COMMIT_CLEANUP, FORGET + " " + COMMIT_CLEANUP)
    assert not claim_failed_load_restores(m, UC)



def test_a_failed_load_keeps_what_another_publisher_wrote_since():
    assert claim_restore_keeps_a_later_publish(GS, UC), (
        "a failed load's restore can put back over a live context's publish: both planner entries must record their "
        "pass under the inventory lock before they publish, the restore must take that lock before the record's, a "
        "group must go back only while it holds what the load published, and the sum only by compare-exchange")


def test_witness_early_entry_records_no_pass():
    m = mutate_in(GS, EARLY_SIG, PASS, "")
    assert not claim_restore_keeps_a_later_publish(m, UC)


def test_witness_late_entry_records_after_it_publishes():
    m = mutate_in(GS, LATE_SIG, PASS, "")
    m = mutate_in(m, LATE_SIG, IMPL_POPULATE, IMPL_POPULATE + " " + PASS)
    assert not claim_restore_keeps_a_later_publish(m, UC)


def test_witness_pass_notes_nothing():
    m = mutate_in(GS, PASS_END_SIG, PASS_NOTE, "")
    assert not claim_restore_keeps_a_later_publish(m, UC)


def test_witness_restore_without_the_inventory_lock():
    m = mutate_in(GS, RESTORE_SIG, RESTORE_LOCKS[0], "")
    assert not claim_restore_keeps_a_later_publish(m, UC)


def test_witness_restore_takes_the_locks_in_the_other_order():
    m = mutate_in(GS, RESTORE_SIG, RESTORE_LOCKS[0], "")
    m = mutate_in(m, RESTORE_SIG, RESTORE_LOCKS[1], RESTORE_LOCKS[1] + " " + RESTORE_LOCKS[0])
    assert not claim_restore_keeps_a_later_publish(m, UC)


def test_witness_note_ignores_another_publisher():
    m = mutate_in(UC, RECORD_NOTE_SIG, NOTE_OTHER, "")
    assert not claim_restore_keeps_a_later_publish(GS, m)


def test_witness_note_takes_a_raised_sum_as_the_loads():
    m = mutate_in(UC, RECORD_NOTE_SIG, NOTE_SUM, "")
    assert not claim_restore_keeps_a_later_publish(GS, m)


def test_witness_restore_puts_back_every_group():
    m = mutate_in(UC, RECORD_RESTORE_SIG, HELD, "const uint32_t back = LOAD_PUBLISHED_GROUP_ALL;")
    assert not claim_restore_keeps_a_later_publish(GS, m)


def test_witness_restore_puts_back_the_ring_unguarded():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "if (groups & LOAD_PUBLISHED_GROUP_RING) {", "{")
    assert not claim_every_group_has_its_arms(UH, m)


def test_witness_restore_puts_back_the_moe_mmvq_bound_unguarded():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "if (groups & LOAD_PUBLISHED_GROUP_MOE_MMVQ) {", "{")
    assert not claim_every_group_has_its_arms(UH, m)


def test_witness_restore_stores_the_sum_plainly():
    m = mutate_in(UC, RECORD_RESTORE_SIG, SUM_CAS, "unified_cache_set_planned_onednn_scratchpad_bytes(device, "
                  "prior.onednn_stored); (void) (published,")
    assert not claim_restore_keeps_a_later_publish(GS, m)


def test_witness_record_puts_the_sum_back_through_the_terms():
    m = mutate_in(UC, RECORD_RESTORE_SIG, PRIOR_RESTORE,
                  "prior.restore(device, back & ~LOAD_PUBLISHED_GROUP_ZONE_PLAN);")
    assert not claim_restore_keeps_a_later_publish(GS, m)


def test_witness_record_stores_the_zone_plan_raw():
    m = mutate_in(UC, RECORD_RESTORE_SIG, PRIOR_RESTORE,
                  "prior.restore(device, back & ~LOAD_PUBLISHED_GROUP_ONEDNN_SUM);")
    assert not claim_restore_keeps_a_later_publish(GS, m)


# ---- the terms are one struct: its groups, its members and every setter ----


def test_every_group_has_its_arms():
    assert claim_every_group_has_its_arms(UH, UC), (
        "a load_published_group lacks an arm: each LOAD_PUBLISHED_GROUP_<name> (bits 0 up, ALL their mask) must have "
        "an arm in load_published_terms::restore that stores its terms, one in take_groups and a bit in differing, and "
        "each known store must sit in its own group's arm alone")


def group_count(uh: str) -> int:
    """The group count LOAD_PUBLISHED_GROUP_ALL names, so a witness follows the enum as groups are added."""
    every = GROUP_ALL_RE.search(code(uh))
    assert every, "witness anchor: LOAD_PUBLISHED_GROUP_ALL = (1u << <n>) - 1, is not in the header"
    return int(every.group(1))


def test_witness_enum_gains_a_group_with_no_arms():
    n = group_count(UH)
    m = code(UH).replace(f"LOAD_PUBLISHED_GROUP_ALL = (1u << {n}) - 1,",
                         f"LOAD_PUBLISHED_GROUP_LATER = 1u << {n}, LOAD_PUBLISHED_GROUP_ALL = (1u << {n + 1}) - 1,", 1)
    assert m != code(UH)
    assert not claim_every_group_has_its_arms(m, UC)


def test_witness_all_misses_a_group():
    n = group_count(UH)
    m = code(UH).replace(f"LOAD_PUBLISHED_GROUP_ALL = (1u << {n}) - 1,",
                         f"LOAD_PUBLISHED_GROUP_ALL = (1u << {n - 1}) - 1,", 1)
    assert m != code(UH)
    assert not claim_every_group_has_its_arms(m, UC)


def test_witness_take_groups_drops_an_arm():
    m = mutate_in(UC, TAKE_GROUPS_SIG, "if (groups & LOAD_PUBLISHED_GROUP_SCATTER) {", "{")
    assert not claim_every_group_has_its_arms(UH, m)


def test_witness_differing_drops_a_group():
    m = mutate_in(UC, DIFFERING_SIG, ", LOAD_PUBLISHED_GROUP_SCATTER)", ", 0u)")
    assert not claim_every_group_has_its_arms(UH, m)


def test_witness_restore_stores_a_term_under_another_group():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "if (groups & LOAD_PUBLISHED_GROUP_SCATTER) {",
                  "if (groups & LOAD_PUBLISHED_GROUP_CONTROL) {")
    assert not claim_every_group_has_its_arms(UH, m)


def test_every_member_is_read_written_and_compared():
    assert claim_every_member_is_read_written_and_compared(UH, UC), (
        "a member of load_published_terms (or of the planner's terms it holds) is missing from the snapshot, "
        "differing, take_groups or the restore")


def test_witness_struct_gains_a_member_no_one_reads():
    m = code(UH).replace("size_t onednn_stored = 0;", "size_t onednn_stored = 0; size_t later_term = 0;", 1)
    assert m != code(UH)
    assert not claim_every_member_is_read_written_and_compared(m, UC)


def test_witness_differing_ignores_a_member():
    m = mutate_in(UC, DIFFERING_SIG, "|| ring_output_in_kv != other.ring_output_in_kv", "")
    assert not claim_every_member_is_read_written_and_compared(UH, m)


def test_witness_take_groups_skips_a_member():
    m = mutate_in(UC, TAKE_GROUPS_SIG, "ring_n_expert_used = from.ring_n_expert_used;", "")
    assert not claim_every_member_is_read_written_and_compared(UH, m)


def test_witness_restore_skips_a_planner_member():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "planner.scatter", "0")
    assert not claim_every_member_is_read_written_and_compared(UH, m)


def test_witness_restore_stores_an_owners_term_under_no_owner():
    m = mutate_in(UC, TERMS_RESTORE_SIG, "planner.scatter, planner.owner", "planner.scatter")
    assert not claim_every_member_is_read_written_and_compared(UH, m)


def test_witness_snapshot_reads_an_owners_term_under_no_owner():
    m = mutate_in(UC, PLANNER_SNAPSHOT_SIG, "qwen4_gdn_scratch_bytes(device, owner)", "qwen4_gdn_scratch_bytes(device)")
    assert not claim_every_member_is_read_written_and_compared(UH, m)


def test_every_planned_setter_is_a_member_or_excluded():
    declared, members, excluded = classified_setters(UH, UC)
    assert claim_every_planned_setter_is_a_member_or_excluded(UH, UC), (
        "a planned-term setter is neither restored by load_published_terms::restore nor named in NOT_LOAD_PUBLISHED: "
        f"unclassified {sorted(declared - members - excluded)}, both {sorted(members & excluded)}, "
        f"stale exclusions {sorted(excluded - declared)}")


def test_witness_a_setter_outside_the_struct():
    decl = ("void unified_cache_set_planned_later_scratch_bytes(int device_id, size_t bytes); "
            "size_t unified_cache_get_planned_later_scratch_bytes(int device_id);")
    anchor = "size_t unified_cache_get_planned_pp_pipeline_scratch_bytes(int device_id);"
    m = code(UH).replace(anchor, anchor + " " + decl, 1)
    assert m != code(UH)
    assert not claim_every_planned_setter_is_a_member_or_excluded(m, UC)


def test_witness_restore_stops_storing_the_moe_mmvq_bound():
    # The bound's setter and its raise both leave the members: the raise is one only through the setter the restore
    # calls.
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_moe_mmvq_scratch_bytes(", "(void) (")
    assert not claim_every_planned_setter_is_a_member_or_excluded(UH, m)


def test_witness_raise_writes_another_store():
    m = mutate_in(UC, "size_t unified_cache_raise_planned_moe_mmvq_scratch_bytes(int device_id, size_t bytes)",
                  "g_planned_moe_mmvq_scratch_bytes[device_id]", "g_planned_moe_host_scatter_bytes[device_id]")
    assert not claim_every_planned_setter_is_a_member_or_excluded(UH, m)


def test_the_record_stores_through_the_terms_alone():
    assert claim_the_record_stores_through_the_terms_alone(UC), (
        "load_published_record::restore stores a term through a setter of its own: each group it puts back with a "
        "plain store must go through load_published_terms::restore, the one list of what a load publishes")


def test_witness_record_restores_the_moe_mmvq_bound_itself():
    arm = ("if (back & LOAD_PUBLISHED_GROUP_MOE_MMVQ) { "
           "unified_cache_set_planned_moe_mmvq_scratch_bytes(device, prior.planner.moe_mmvq); }")
    m = mutate_in(UC, RECORD_RESTORE_SIG, PRIOR_RESTORE, PRIOR_RESTORE + " " + arm)
    assert not claim_the_record_stores_through_the_terms_alone(m)


def test_witness_exclusion_names_a_setter_that_is_gone():
    m = code(UH).replace("unified_cache_set_planned_scratch_hold(", "unified_cache_hold_planned_scratch(")
    u = code(UC).replace("unified_cache_set_planned_scratch_hold(", "unified_cache_hold_planned_scratch(")
    assert m != code(UH)
    assert not claim_every_planned_setter_is_a_member_or_excluded(m, u)


def test_witness_restore_stops_storing_the_graph_shape():
    # The publish of the shape writes through the shape's setter; with that setter gone from the restore, neither is a
    # member.
    m = mutate_in(UC, TERMS_RESTORE_SIG, "unified_cache_set_planned_onednn_graph_scratch_shape(", "(void) (")
    assert not claim_every_planned_setter_is_a_member_or_excluded(UH, m)


# ---- a failed load puts back the two-card MoE flag its planner set ----

# The planner sets g_moe_multi_gpu_active in compute_and_store_plan_for_inventory, inside the pass of either entry, and
# live models' dispatch reads it, as does the next load's planner before it writes it. A failed load puts back what it
# held before, kept as a group is: the capture reads it, each pass notes it, and the restore puts the prior back by
# compare-exchange, so a write since by another writer survives.
COMPUTE_FLAG_WRITES = ("g_moe_multi_gpu_active.store(true, std::memory_order_release);",
                       "g_moe_multi_gpu_active.store(false, std::memory_order_release);",
                       "g_moe_multi_gpu_active.exchange(false, std::memory_order_acq_rel)")
CAPTURE_SIG = "static void ggml_sycl_load_published_terms_capture(uint64_t txn)"
PASS_START_SIG = "explicit ggml_sycl_load_published_pass(uint64_t load_txn)"
FLAG_CAPTURE = ("saved.moe_multi_gpu_prior = saved.moe_multi_gpu_written = "
                "g_moe_multi_gpu_active.load(std::memory_order_acquire);")
FLAG_BEFORE = "moe_multi_gpu_before = g_moe_multi_gpu_active.load(std::memory_order_acquire);"
FLAG_NOTE = ("if (moe_multi_gpu_before != saved.moe_multi_gpu_written) { saved.moe_multi_gpu_prior = "
             "moe_multi_gpu_before; } saved.moe_multi_gpu_written = "
             "g_moe_multi_gpu_active.load(std::memory_order_acquire);")
FLAG_RESTORE = ("bool published = saved.moe_multi_gpu_written; if (saved.moe_multi_gpu_prior != published) { (void) "
                "g_moe_multi_gpu_active.compare_exchange_strong(published, saved.moe_multi_gpu_prior, "
                "std::memory_order_acq_rel); }")
TXN_CHECK = "if (txn == 0 || saved.txn != txn) { return; }"
ENTRY_PLAN_CALL = "compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)"


def claim_failed_load_restores_the_two_card_flag(gs: str) -> bool:
    c = code(gs)
    compute = fn_body(c, COMPUTE_SIG)
    restore = fn_body(c, RESTORE_SIG)
    entries = [fn_body(c, sig) for sig in (EARLY_SIG, LATE_SIG)]
    return (all(w in compute for w in COMPUTE_FLAG_WRITES)
            and all(ordered(e, PASS, ENTRY_PLAN_CALL) for e in entries)
            and FLAG_CAPTURE in fn_body(c, CAPTURE_SIG)
            and FLAG_BEFORE in fn_body(c, PASS_START_SIG)
            and FLAG_NOTE in fn_body(c, PASS_END_SIG)
            and ordered(restore, RESTORE_LOCKS[0], RESTORE_LOCKS[1], TXN_CHECK, FLAG_RESTORE)
            and "g_moe_multi_gpu_active.store(" not in restore)


def test_a_failed_load_puts_back_the_two_card_flag():
    assert claim_failed_load_restores_the_two_card_flag(GS), (
        "a failed load leaves the two-card MoE flag its planner set: the capture must read g_moe_multi_gpu_active, "
        "each planner pass must note it, and the restore must put the prior back by compare-exchange after the "
        "inventory lock and the transaction check")


def test_witness_capture_skips_the_flag():
    m = mutate_in(GS, CAPTURE_SIG, FLAG_CAPTURE, "")
    assert not claim_failed_load_restores_the_two_card_flag(m)


def test_witness_pass_does_not_note_the_flag():
    m = mutate_in(GS, PASS_END_SIG, FLAG_NOTE, "")
    assert not claim_failed_load_restores_the_two_card_flag(m)


def test_witness_restore_leaves_the_flag():
    m = mutate_in(GS, RESTORE_SIG, FLAG_RESTORE, "")
    assert not claim_failed_load_restores_the_two_card_flag(m)


def test_witness_restore_stores_the_flag_plainly():
    m = mutate_in(GS, RESTORE_SIG, FLAG_RESTORE,
                  "g_moe_multi_gpu_active.store(saved.moe_multi_gpu_prior, std::memory_order_release);")
    assert not claim_failed_load_restores_the_two_card_flag(m)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

"""Source contract for llama.cpp-45qo: the dense scratch plan's inputs are owner terms (canonical contract 12.4).

Host-only: reads sources, builds nothing, loads no model and touches no device.

The defect: the dense Q8_1 src1 and f16 dequant scratch plans (llama.cpp-479i, llama.cpp-kpjw) kept their inputs (the
bytes per token, the largest f16 weight, the n_ubatch) as device-global atomics. A setter merged its new input with the
stored one through zone_dense_scratch_merge_input(prev, next, other_model_live): the larger survived while another
backend context was live on the device, and the new one replaced it when none was. So a model unloaded beside one that
stayed live left its larger inputs in every later context's RUNTIME zone requirement on that device, and a model loaded
beside a live but contextless one replaced, and shrank, that one's plan. Neither reset had an owner key, which 12.4
forbids.

The fix this gate pins: the inputs are terms in the owner table llama.cpp-ihk6 built for the compute and state terms
(planned-load-terms.hpp), one contribution per (model slot, slot generation) per device:

  D1. the table carries the dense scratch terms, its term count follows the enum (COUNT), it stores an owner's terms
      all or nothing, and its drop and its newer-generation sweep are one walk (clear_slot);
  D2. both setters take the owner instead of a live flag and go through the one owner store every planned load term
      setter shares: store under the table's leaf mutex, republish in the same locked step, and name a swept stale
      contribution after the lock;
  D3. a store validates the figure on the merge the device will read once it lands (merged_accepted_if_set) before
      it stores; a rejected figure overwrites the owner's inputs for that buffer with 0 and raises its flag;
  D4. the dense atomics the readers load are published from the merge of the owners whose figure for each buffer was
      accepted (merged_accepted), each half's n_ubatch from its own merge, by one function, and nothing else writes
      them; the publish runs on every set and every drop, so an owner's inputs leave with it;
  D5. the runtime re-plan takes the owner and the publishing context and re-derives from that owner's own inputs,
      refuses only when that owner's own figure was rejected (llama.cpp-kpjw: one model's overflow does not invalidate
      the plan of a model already running), and publishes once it has recorded the context;
  D5a. an owner plans at the largest n_ubatch its live backend contexts last published (planned_n_ubatch), or at the
      load's n_ubatch when none is live: a context's own publish replaces its own entry, so the auto-ubatch ladder's
      settle lowers what a losing rung raised, the load's value is no floor, and a destroyed context's entry leaves,
      after which the plan may fall;
  D6. no device-global merge remains: no zone_dense_scratch_merge_input, no other_model_live, no
      ggml_sycl_other_backend_context_live;
  D7. the load-time plan is keyed by the owner of the load effect the staging proc holds on this thread, passed
      down beside its transaction id, so the stores land under that held effect and no second lease is taken;
  D8. the runtime-context transaction re-plans the published model's own plan for its own context, logs the context's
      published n_ubatch beside the model's and each half's, and its guard restores only the hold; while the guard
      lives, the contexts that model has still to open are not held, and every other model's are;
  D9. the decision is recorded in canonical contract 12.4 and in the cross-model state audit;
  D10. a model whose own figure was rejected has no dense scratch planned, so the runtime transaction refuses its
      context by name, with a WARN naming the owner and the half (INFO for a probe, which still refuses), before the
      fit check and after a re-plan that a rejection refused, instead of letting the other owners' plan pass it
      through;
  D11. a context the model has no room to record (planned_context_capacity per model per device) is refused by name
      the same way, before the fit check, rather than left out of the plan its buffers are sized from;
  D12. each reader of the published n_ubatch asks for its own half: the Q8_1 ensure reads the Q8_1 half, the f16 ensure
      the f16 half, and the claim of the dense plan names each half's own beside that half's buffers.
  D13. the f16 figures follow the n_ubatch and the zone: the oneDNN PP scratch supplies a per-layer weight only while
      its pair fits the zone, so the f16 setter keeps the owner's every-n_ubatch inputs and its pair inputs beside the
      load's n_ubatch and stores the figures they give at that n_ubatch, and the re-plan derives them at the owner's
      planned n_ubatch, both through one helper (planned_dequant_f16_figures_locked) that reads the owner's inputs and
      the device's admission as the table holds it (zone_dequant_f16_planned_for_owner); no setter, re-plan or release
      looks up a cache, so the leaf mutex never waits on the cache lock; the plan-at-n_ubatch readers take each owner's
      inputs and contexts apart and the table's admission in one snapshot under the leaf mutex
      (planned_dense_scratch_snapshot_of), and size each owner's set at their n_ubatch, times that owner's contexts,
      before they add the owners up (zone_dense_scratch_bytes_at).
  D14. a zone sizing re-plans every model on the device for the ONEDNN plan it is about to store before it reads the
      RUNTIME requirement: ensure_planned_arena_zones moves the table's admission to the one it will store
      (planned_dense_scratch_admission_move with zone_onednn_pp_admission_next over its own members) before
      runtime_floor, and a guard settles it on every exit; each restore of the zone plan moves before it stores and
      settles after; move and settle are the only writers of the table's admission and its open moves, take the leaf
      mutex alone and look up no cache; each move opens its own slot (zone_onednn_pp_admission_moves_open), returns
      it, and the settle paired with it closes that one alone, since a sizing from the oneDNN pair's reserve can be
      open beside a load's; a device re-plan walks the owners (for_each_owner) and leaves a rejected one as its
      rejection stored it; while moves are open an owner with a live context plans for the admission held and every
      open move's, one with none for the open moves' alone, and the settle names on a WARN, after the lock, a live
      owner whose plan the stored zone raised.

The table itself is unit-tested in ggml/src/ggml-sycl/tests/test-planned-load-terms.cpp; this gate pins how the
backend reaches it. Every claim is checked on COMMENT-STRIPPED, whitespace-normalized text and has a mutant that must
make that claim fail.

Pytest-style (module-level test_* functions): register with llama_test_pytest.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_LEXEME_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'",
    re.DOTALL,
)


def strip_comments(src: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok[0] in "\"'":
            return tok
        return "\n" * tok.count("\n")

    return _LEXEME_RE.sub(repl, src)


def norm(text: str) -> str:
    """Comment-stripped, whitespace-canonical text, so a clang-format re-wrap cannot turn a claim red."""
    t = re.sub(r"\s+", " ", strip_comments(text))
    t = re.sub(r"\( ", "(", t)
    t = re.sub(r" \)", ")", t)
    t = re.sub(r" ,", ",", t)
    t = re.sub(r",(?! )", ", ", t)
    return t


def read(rel: str) -> str:
    return (ROOT / rel).read_text()


SYCL = read("ggml/src/ggml-sycl/ggml-sycl.cpp")
CACHE = read("ggml/src/ggml-sycl/unified-cache.cpp")
CACHE_H = read("ggml/src/ggml-sycl/unified-cache.hpp")
TABLE = read("ggml/src/ggml-sycl/planned-load-terms.hpp")
ZONE = read("ggml/src/ggml-sycl/zone-sizing.cpp")
ZONE_H = read("ggml/src/ggml-sycl/zone-sizing.hpp")
CONTRACT = read("docs/design/sycl-canonical-memory-architecture.md")
AUDIT = read("docs/backend/sycl-cross-model-state-audit.md")


def body(text: str, signature: str) -> str:
    """The brace-balanced body of the first definition whose normalized text starts with `signature` (string
    literals are skipped while balancing). A signature that ends with its opening brace skips a declaration of the same
    name. Empty when there is none."""
    at = text.find(signature)
    if at < 0:
        return ""
    open_at = at + len(signature) - 1 if signature.endswith("{") else text.find("{", at + len(signature))
    if open_at < 0:
        return ""
    depth = 0
    i = open_at
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
        i += 1
    return ""


def ordered(text: str, *needles: str) -> bool:
    """Every needle is present, each after the one before it."""
    at = 0
    for needle in needles:
        at = text.find(needle, at)
        if at < 0:
            return False
        at += len(needle)
    return True


def _once(raw: str, old: str, new: str, within: str = "") -> str:
    """The mutant: `old` replaced by `new` in the source, all three compared as norm() text so a clang-format re-wrap
    of the source moves no anchor. The anchor must match exactly once, in the body of `within` when it is given (for
    an anchor the file repeats), else in the whole file. The claims norm() their input, so they read the result."""
    text, o, n = norm(raw), norm(old), norm(new)
    scope = body(text, within) if within else text
    assert scope.count(o) == 1, f"mutant anchor must match exactly once: {old!r} x{scope.count(o)}"
    return text.replace(scope, scope.replace(o, n, 1), 1) if within else text.replace(o, n, 1)


# ---- signatures -----------------------------------------------------------------------------------------------------

SET_MANY_SIG = ("bool set(int device, lifecycle::SlotToken owner, const planned_load_term_value * values, "
                "int n_values, planned_load_terms_replaced * replaced = nullptr)")
DROP_SIG_T = "bool drop(lifecycle::SlotToken owner)"
Q8_SET_SIG = ("bool unified_cache_set_planned_mmq_src1_scratch(int device_id, lifecycle::SlotToken owner, "
              "size_t bytes_per_token, uint32_t n_ubatch)")
F16_SET_SIG = ("bool unified_cache_set_planned_dequant_f16_scratch(int device_id, lifecycle::SlotToken owner, "
               "const zone_dequant_f16_inputs & inputs, uint32_t n_ubatch)")
INPUTS_LOCKED_SIG = ("static bool planned_dequant_f16_inputs_locked(int device_id, lifecycle::SlotToken owner, "
                     "zone_dequant_f16_inputs * inputs)")
Q8_STORE_SIG = "static bool planned_mmq_src1_scratch_store_locked(int device_id, lifecycle::SlotToken owner,"
F16_STORE_SIG = "static bool planned_dequant_f16_scratch_store_locked(int device_id, lifecycle::SlotToken owner,"
PUBLISH_SIG = "static void planned_load_terms_publish_locked()"
DENSE_PUBLISH_SIG = "static void planned_dense_scratch_publish_locked(int device_id)"
# The definition: the declaration ahead of it ends in ';'.
UNOPENED_PUBLISH_SIG = "static void planned_unopened_scratch_publish_locked(int device_id) {"
UNOPENED_PAUSE_SIG = ("void unified_cache_pause_planned_unopened_hold(int device_id, lifecycle::SlotToken model, "
                      "bool pause) {")
UNOPENED_PAUSE_BODY = ("{ std::lock_guard<std::mutex> lock(g_planned_load_terms.mutex); if "
                       "(g_planned_load_terms.owners.pause_unopened(device_id, model, pause)) { "
                       "planned_unopened_scratch_publish_locked(device_id); } }")
ANNOUNCED_HOLD_SIG = "void unified_cache_hold_announced_draft_scratch("
HOLD_OF_OTHERS_SIG = ("size_t unified_cache_get_planned_scratch_hold_of_others(int device_id, "
                      "lifecycle::SlotToken model) {")
UNOPENED_HELD_SIG = "size_t unified_cache_get_planned_unopened_held_bytes(int device_id) {"
UNOPENED_HELD_BODY = ("{ if (device_id < 0 || device_id >= GGML_SYCL_MAX_DEVICES) { return 0; } return "
                      "g_planned_unopened_scratch_bytes[device_id].load(std::memory_order_acquire); }")
REPLAN_SIG = ("bool unified_cache_replan_planned_dense_scratch(int device_id, lifecycle::SlotToken owner, "
              "uint64_t context, uint32_t n_ubatch, uint32_t * owner_n_ubatch)")
REPLAN_LOCKED_SIG = ("static bool planned_dense_scratch_replan_locked(int device_id, lifecycle::SlotToken owner, "
                     "bool * stored)")
FIGURES_LOCKED_SIG = ("static bool planned_dequant_f16_figures_locked(int device_id, lifecycle::SlotToken owner, "
                      "uint32_t n_ubatch, size_t * weight_bytes, size_t * src1_bytes_per_token)")
REPLAN_DEVICE_SIG = "static bool planned_dense_scratch_replan_device_locked(int device_id)"
OWNER_BYTES_SIG = "static size_t planned_dequant_f16_owner_bytes_locked(int device_id, lifecycle::SlotToken owner)"
PAIR_BOUND_SIG = ("bool unified_cache_get_onednn_pp_pair_bound(int device_id, size_t * bound, "
                  "size_t * planned_weights, size_t * planned_activations)")
MOVE_SIG = ("static size_t planned_dense_scratch_admission_move(int device_id, "
            "const zone_onednn_pp_admission & next)")
SETTLE_SIG = ("static void planned_dense_scratch_admission_settle(int device_id, size_t move, "
              "const zone_onednn_pp_admission_stamped & stored, planned_dense_scratch_settle_cause cause)")
SETTLE_GUARD_SIG = "struct planned_dense_scratch_admission_settle_on_exit {"
SETTLE_CAUSE_SIG = "enum class planned_dense_scratch_settle_cause {"
SNAPSHOT_SIG = ("static planned_dense_scratch_snapshot planned_dense_scratch_snapshot_of(int device_id, "
                "const lifecycle::SlotToken * model = nullptr)")
BYTES_AT_FOR_SIG = ("static bool planned_dense_scratch_bytes_at_for(const planned_dense_scratch_snapshot & snapshot, "
                    "uint32_t n_ubatch, size_t * out)")
BYTES_AT_SIG = ("bool unified_cache_planned_dense_scratch_bytes_at(int device_id, uint32_t n_ubatch, size_t * out, "
                "lifecycle::SlotToken model)")
FIT_SIG = "bool unified_cache_dense_scratch_runtime_fit(int device_id,"
ENSURE_SIG = "bool unified_cache::ensure_planned_arena_zones(zone_arena_refusal * refusal,"
TERMS_RESTORE_SIG = "void load_published_terms::restore(int device, uint32_t groups) const noexcept"
RECORD_RESTORE_SIG = "void load_published_record::restore(int device) const noexcept"
# What looks up a device's cache or reads one: none of it may run under the table's leaf mutex, which the cache's
# own sizing takes while it holds g_cache_rw_mutex.
CACHE_READS = ("get_unified_cache_for_device(", "get_existing_unified_cache_for_device(", "onednn_pp_admission(",
               "onednn_pp_admission_stamped(", "onednn_pp_admission_with(", "unified_cache_get_onednn_pp_pair_bound(",
               "zone_capacity(", "onednn_zone_plan_load(")
RELEASE_SIG = "bool unified_cache_release_planned_dense_scratch_context(int device_id, uint64_t context)"
ROOM_SIG = ("bool unified_cache_planned_dense_scratch_context_room(int device_id, lifecycle::SlotToken owner, "
            "uint64_t context)")
CTX_REFUSED_SIG = ("static bool ggml_sycl_dense_scratch_context_refused(int device, ggml_sycl::lifecycle::SlotToken "
                   "owner, uint64_t context, bool probe_mode)")
DTOR_SIG = "ggml_backend_sycl_context::~ggml_backend_sycl_context() {"
DENSE_CLAIM_SIG = "static void ggml_sycl_dense_scratch_claim_plan(ggml_backend_sycl_context & ctx)"
Q8_ENSURE_SIG = "static bool ggml_sycl_mmq_src1_ensure_for_graph(ggml_backend_sycl_context & ctx,"
F16_ENSURE_SIG = "static bool ggml_sycl_dequant_f16_ensure_for_graph(ggml_backend_sycl_context & ctx,"
POPULATE_SIG = ("static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
                "const ggml_sycl_tensor_inventory * inventory)")
STAGE_SIG = ("ggml_sycl_lifecycle_result ggml_backend_sycl_stage_load_inventory_plan(const ggml_sycl_tensor_inventory "
             "* inventory,")
STORE_HELPER_SIG = ("template <typename F> static bool planned_load_terms_store(int device_id, lifecycle::SlotToken "
                    "owner, F && store_locked)")
# Through its opening brace: the file declares it before the first setter that needs it.
TERM_SET_SIG = ("static bool unified_cache_set_planned_load_term(int device_id, lifecycle::SlotToken owner, "
                "planned_load_term term, size_t bytes) {")
REJECTED_LOCKED_SIG = ("static bool planned_dense_scratch_owner_rejected_locked(int device_id, lifecycle::SlotToken "
                       "owner, bool * q8_rejected, bool * f16_rejected)")
REJECTED_SIG = ("bool unified_cache_planned_dense_scratch_owner_rejected(int device_id, lifecycle::SlotToken owner, "
                "bool * q8_rejected, bool * f16_rejected)")
REFUSED_SIG = ("static bool ggml_sycl_dense_scratch_owner_refused(int device, ggml_sycl::lifecycle::SlotToken owner, "
               "bool probe_mode)")
SET_CTX_SIG = "bool set_context_n_ubatch(int device, lifecycle::SlotToken owner, uint64_t context, size_t n_ubatch)"
PLANNED_NUB_SIG = "size_t planned_n_ubatch(int device, lifecycle::SlotToken owner) const"
DROP_CTX_SIG = "bool drop_context(int device, uint64_t context, lifecycle::SlotToken * owner)"
ROOM_T_SIG = "bool context_room(int device, lifecycle::SlotToken owner, uint64_t context) const"
TXN_SIG = "static ggml_sycl_txn_result ggml_sycl_run_runtime_context_transaction(ggml_backend_t backend,"
GUARD_SIG = "struct ggml_sycl_dense_scratch_txn_guard {"

LOCK = "std::lock_guard<std::mutex> lock(g_planned_load_terms.mutex);"
PUBLISH_CALL = "planned_load_terms_publish_locked();"

# Each half's inputs, read over the owners whose figure for that half was accepted.
DENSE_READS = (("MMQ_SRC1_BYTES_PER_TOKEN", "q8_flag"), ("DENSE_SCRATCH_N_UBATCH", "q8_flag"),
               ("DEQUANT_F16_WEIGHT_BYTES", "f16_flag"), ("DEQUANT_F16_SRC1_BYTES_PER_TOKEN", "f16_flag"),
               ("DENSE_SCRATCH_N_UBATCH", "f16_flag"))

# The plan-at-n_ubatch readers' snapshot (D13): each owner's own inputs, a rejected half's left at 0, and the contexts
# its load counted, kept apart, at most one entry per slot of the table (the model slots and the announced draft's).
# Never a per-slot maximum, and never one model's pairs added to another's: either pairs one model's weight with another
# model's row. Never one count for the device: a model's contexts draw that model's plan (llama.cpp-8873).
SNAPSHOT_NARROWED = ("if ((narrowed && !planned_owner_is(owner, model)) || snapshot.count >= "
                     "planned_load_terms::slot_count) { return; }")
SNAPSHOT_ENTRY = "zone_dense_model_inputs & inputs = snapshot.models[snapshot.count++];"
SNAPSHOT_Q8 = ("(void) owners.get(device_id, owner, planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, "
               "&inputs.mmq_src1_bytes_per_token);")
SNAPSHOT_F16 = "if (!f16) { (void) planned_dequant_f16_inputs_locked(device_id, owner, &inputs.f16); }"
SNAPSHOT_CONTEXTS = "inputs.contexts = planned_model_scratch_locked(device_id, owner).contexts;"
SNAPSHOT_OWNERS = ("owners.for_each_owner(device_id, [&](lifecycle::SlotToken owner) {", SNAPSHOT_NARROWED,
                   SNAPSHOT_ENTRY, SNAPSHOT_Q8,
                   "(void) planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, &f16);", SNAPSHOT_F16,
                   SNAPSHOT_CONTEXTS)
# Narrowed to one model, the snapshot carries what the other models' contexts hold, from the same locked read.
SNAPSHOT_OTHERS = ("const bool narrowed = model != nullptr && owners.get(device_id, *model, "
                   "planned_load_term::DENSE_SCRATCH_N_UBATCH, &held);",
                   "const planned_scratch_models others = planned_scratch_models_locked(device_id, model);",
                   "snapshot.others_bytes = zone_model_scratch_totals(others.model, others.count).dense;")
# The readers plan each owner's inputs at their n_ubatch for its own contexts and sum the owners' sets, in the one
# function the host tests cover (test-zone-sizing), for the rung asked and every rung the fit searches.
READERS_PLAN_EACH_OWNER = ("return !snapshot.invalid && zone_dense_scratch_bytes_at(snapshot.models, snapshot.count, "
                           "snapshot.admission, n_ubatch, out);")
FIT_ADDS_THE_OTHERS = "need = zone_saturating_add(need, snapshot.others_bytes);"
FIT_SEARCHES_EACH_OWNER = ("zone_dense_scratch_largest_ubatch(snapshot.models, snapshot.count, snapshot.admission, "
                           "zone_saturating_add(other, snapshot.others_bytes), zone_bytes, n_ubatch)")

# The dense f16 dequant pairs' terms, slot by slot (zone_dequant_f16_pairs).
F16_PAIR_TERMS = tuple(f"DEQUANT_F16_PAIR_{i}_{half}" for i in range(4) for half in ("WEIGHT_BYTES",
                                                                                    "SRC1_BYTES_PER_TOKEN"))
# The inputs the f16 figures are derived from at an n_ubatch (D13).
F16_INPUT_TERMS = ("DEQUANT_F16_ALWAYS_WEIGHT_BYTES", "DEQUANT_F16_ALWAYS_SRC1_BYTES_PER_TOKEN",
                   "DEQUANT_F16_ALWAYS_SRC1_HEAD_BYTES_PER_TOKEN",
                   "DEQUANT_F16_CHUNKED_WEIGHT_BYTES", "DEQUANT_F16_CHUNKED_SRC1_BYTES_PER_TOKEN") + F16_PAIR_TERMS

DENSE_TERMS = ("MMQ_SRC1_BYTES_PER_TOKEN", "DEQUANT_F16_WEIGHT_BYTES", "DEQUANT_F16_SRC1_BYTES_PER_TOKEN",
               "DEQUANT_F16_SRC1_HEAD_BYTES_PER_TOKEN", "DENSE_SCRATCH_N_UBATCH", "DENSE_SCRATCH_LOAD_N_UBATCH",
               "MMQ_SRC1_REJECTED", "DEQUANT_F16_REJECTED", "DENSE_SCRATCH_CONTEXTS") + F16_INPUT_TERMS

# The published dense values: each one's only writer is planned_dense_scratch_publish_locked.
DENSE_ATOMICS = ("g_planned_mmq_src1_scratch_bytes", "g_planned_dequant_f16_src0_bytes",
                 "g_planned_dequant_f16_src1_bytes", "g_planned_dense_scratch_n_ubatch",
                 "g_planned_dense_scratch_invalid")

# The merged inputs once published beside the plan for the plan-at-n_ubatch readers: a reader that loaded them and
# then the admission from the cache could pair inputs and an admission of two different table states. The readers
# take both in one snapshot under the leaf mutex instead, so none of these may come back.
RETIRED_INPUT_ATOMICS = ("g_planned_mmq_src1_bytes_per_token", "g_planned_dequant_f16_weight_bytes_max",
                         "g_planned_dequant_f16_src1_bytes_per_token", "g_planned_dequant_f16_pair_weight_bytes_max",
                         "g_planned_dequant_f16_pair_src1_bytes_per_token")


def _writes(text: str, name: str) -> int:
    """Writes of `name[...]` (any index depth) by store, exchange, read-modify-write, assignment or increment."""
    idx = r"(?:\[[^\]]*\])+"
    pat = (rf"\b{name}{idx}\s*\.\s*(?:store|exchange|fetch_\w+|compare_exchange_\w+)\s*\("
           rf"|\b{name}{idx}\s*(?:[-+*/|&^]?=(?!=)|\+\+|--)"
           rf"|(?:\+\+|--)\s*{name}{idx}")
    return len(re.findall(pat, text))


# ---- D1: the table ------------------------------------------------------------------------------------------------


def claim_table_carries_the_dense_terms_all_or_nothing(table: str) -> bool:
    """The dense scratch inputs and flags are table terms, a contribution holds one value per term, a store checks
    every term before it changes anything, and drop and sweep are the same walk."""
    t = norm(table)
    enum = body(t, "enum class planned_load_term")
    s = body(t, SET_MANY_SIG)
    d = body(t, DROP_SIG_T)
    pair_arrays = [f"constexpr planned_load_term planned_load_term_dequant_f16_pair_{half}"
                   f"[planned_load_term_dequant_f16_pair_count] = {{ "
                   + " ".join(f"planned_load_term::DEQUANT_F16_PAIR_{i}_{term}," for i in range(4)) + " };"
                   for half, term in (("weight", "WEIGHT_BYTES"), ("src1", "SRC1_BYTES_PER_TOKEN"))]
    return (bool(enum) and all(re.search(rf"\b{n}\b", enum) for n in DENSE_TERMS)
            and "constexpr int planned_load_term_dequant_f16_pair_count = 4;" in t
            and all(a in t for a in pair_arrays)
            and "size_t values[planned_load_term_count] = {};" in t
            and re.search(r"\bDENSE_SCRATCH_CONTEXTS, HOST_SCATTER_BYTES, QWEN4_GDN_BYTES, NEXTN_DEV_BYTES, "
                          r"COUNT, \}", enum) is not None
            and "constexpr int planned_load_term_count = static_cast<int>(planned_load_term::COUNT);" in t
            and ordered(s, "for (int i = 0; i < n_values; ++i) { "
                           "if (!term_in_range(values[i].term)) { return false; } }",
                        "(void) clear_slot(owner.slot, owner.generation, slot_generations::OLDER, replaced);",
                        "c.generation = owner.generation;",
                        "c.values[static_cast<int>(values[i].term)] = values[i].value;")
            and "return clear_slot(owner.slot, owner.generation, slot_generations::EXACT, nullptr);" in d
            and t.count("contributions_[d][slot]") == 1)


# ---- D2: the setters ----------------------------------------------------------------------------------------------


def claim_owner_stores_share_one_helper(cache: str) -> bool:
    """The one owner store: the caller's locked store under the table's leaf mutex, the republish in that locked step,
    and the swept devices named after the lock is released. Every planned load term setter goes through it."""
    t = norm(cache)
    h = body(t, STORE_HELPER_SIG)
    term = body(t, TERM_SET_SIG)
    return (bool(h) and ordered(h, "planned_load_terms_replaced replaced;", LOCK,
                                "if (!store_locked(&replaced)) { return false; }", PUBLISH_CALL, "}",
                                "planned_load_terms_name_replaced(owner, device_id, replaced);", "return true;")
            and h.count(PUBLISH_CALL) == 1 and t.count("planned_load_terms_name_replaced(owner, device_id,") == 1
            and ordered(term, "return planned_load_terms_store(device_id, owner, [&](planned_load_terms_replaced * "
                              "replaced) {", "return g_planned_load_terms.owners.set(device_id, owner, term, bytes, "
                                             "replaced);")
            and LOCK not in term)


def _setter_is_owner_store(cache: str, sig: str, store_call: str) -> bool:
    b = body(norm(cache), sig)
    return (bool(b) and claim_owner_stores_share_one_helper(cache)
            and ordered(b, "bool planned = false;",
                        "const bool stored = planned_load_terms_store(device_id, owner, "
                        "[&](planned_load_terms_replaced * replaced) {", "return " + store_call,
                        "return stored && planned;")
            and LOCK not in b and PUBLISH_CALL not in b and ".store(" not in b and "other_model_live" not in b)


# The load-time setters also record the load's n_ubatch, which the owner plans at once none of its contexts is live.
LOAD_N_UBATCH_SET = ("g_planned_load_terms.owners.set(device_id, owner, "
                     "planned_load_term::DENSE_SCRATCH_LOAD_N_UBATCH, n_ubatch);")


def claim_q8_setter_is_the_owner_store(cache: str) -> bool:
    """The Q8_1 setter stores the owner's inputs under the leaf mutex, records the load's n_ubatch in the same locked
    store, republishes in that locked step, and names a swept stale contribution after it."""
    return _setter_is_owner_store(
        cache, Q8_SET_SIG,
        "planned_mmq_src1_scratch_store_locked(device_id, owner, bytes_per_token, n_ubatch, &planned, replaced) && "
        + LOAD_N_UBATCH_SET)


# The f16 setter records the load's n_ubatch together with the inputs a re-plan derives the f16 figures from (D13):
# the every-n_ubatch inputs, and each pair slot's weight and row.
F16_INPUTS = ("{ planned_load_term::DEQUANT_F16_ALWAYS_WEIGHT_BYTES, inputs.weight_bytes },",
              "{ planned_load_term::DEQUANT_F16_ALWAYS_SRC1_BYTES_PER_TOKEN, inputs.src1_bytes_per_token },",
              "{ planned_load_term::DENSE_SCRATCH_LOAD_N_UBATCH, n_ubatch },",
              "{ planned_load_term::DEQUANT_F16_ALWAYS_SRC1_HEAD_BYTES_PER_TOKEN, inputs.src1_head_bytes_per_token },",
              "{ planned_load_term::DEQUANT_F16_CHUNKED_WEIGHT_BYTES, inputs.chunked.weight_bytes },",
              "{ planned_load_term::DEQUANT_F16_CHUNKED_SRC1_BYTES_PER_TOKEN, inputs.chunked.src1_bytes_per_token },")
F16_PAIR_INPUTS = ("for (int i = 0; i < planned_load_term_dequant_f16_pair_count; ++i) {",
                   "terms[6 + 2 * i] = { planned_load_term_dequant_f16_pair_weight[i], "
                   "inputs.pairs.pair[i].weight_bytes };",
                   "terms[7 + 2 * i] = { planned_load_term_dequant_f16_pair_src1[i], "
                   "inputs.pairs.pair[i].src1_bytes_per_token };")
F16_INPUTS_SET = "g_planned_load_terms.owners.set(device_id, owner, terms, n_terms, replaced)"


def claim_f16_setter_is_the_owner_store(cache: str) -> bool:
    """The f16 dequant setter, the same way. In one locked store it keeps the owner's every-n_ubatch inputs, its pair
    inputs and the load's n_ubatch (D13), then validates and stores the f16 figures those inputs give at the load's
    n_ubatch against the admission the table holds (planned_dequant_f16_figures_locked), the figures a re-plan and the
    plan-at-n_ubatch readers derive, never the every-n_ubatch inputs taken as the figures."""
    b = body(norm(cache), F16_SET_SIG)
    return (_setter_is_owner_store(
        cache, F16_SET_SIG,
        F16_INPUTS_SET + " && planned_dequant_f16_figures_locked(device_id, owner, n_ubatch, &weights, &per_token) && "
        "planned_dequant_f16_scratch_store_locked(device_id, owner, weights, per_token, "
        "inputs.src1_head_bytes_per_token, n_ubatch, &planned, nullptr);")
        and ordered(b, "constexpr int n_terms = 6 + 2 * planned_load_term_dequant_f16_pair_count;",
                    "planned_load_term_value terms[n_terms] = {", *F16_INPUTS, "};", *F16_PAIR_INPUTS,
                    "const bool stored")
        and b.count("{ planned_load_term::") == len(F16_INPUTS)
        and "static_assert(planned_load_term_dequant_f16_pair_count == zone_dequant_f16_pairs::slots," in norm(cache)
        and not any(s in b for s in CACHE_READS))


# ---- D3: validate on the merge, then store ------------------------------------------------------------------------


def claim_q8_store_validates_the_merge_first(cache: str) -> bool:
    """The Q8_1 figure is sized on the merge the device reads once the owner's inputs land, over the owners whose Q8_1
    figure was accepted, before anything is stored; a rejected figure overwrites the owner's input with 0 and raises
    its flag, an accepted one clears the flag."""
    b = body(norm(cache), Q8_STORE_SIG)
    return (bool(b) and ordered(
        b, "owners.merged_accepted_if_set(device_id, owner, planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, "
        "bytes_per_token, planned_load_term::MMQ_SRC1_REJECTED);",
        "owners.merged_accepted_if_set(device_id, owner, planned_load_term::DENSE_SCRATCH_N_UBATCH, n_ubatch, "
        "planned_load_term::MMQ_SRC1_REJECTED);",
        "zone_mmq_src1_scratch_bytes(merged_per_token, static_cast<uint32_t>(merged_n_ubatch), &bytes);",
        "if (!*planned) {", "{ planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, 0 },",
        "{ planned_load_term::MMQ_SRC1_REJECTED, 1 },",
        "return owners.set(device_id, owner, rejected, 2, replaced);",
        "{ planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, bytes_per_token },",
        "{ planned_load_term::DENSE_SCRATCH_N_UBATCH, n_ubatch },", "{ planned_load_term::MMQ_SRC1_REJECTED, 0 },",
        "return owners.set(device_id, owner, accepted, 3, replaced);")
        and b.count("owners.set(") == 2 and ".store(" not in b)


def claim_f16_store_validates_the_merge_first(cache: str) -> bool:
    """The f16 dequant figure, the same way."""
    b = body(norm(cache), F16_STORE_SIG)
    return (bool(b) and ordered(
        b, "owners.merged_accepted_if_set(device_id, owner, planned_load_term::DEQUANT_F16_WEIGHT_BYTES, "
        "max_weight_bytes, planned_load_term::DEQUANT_F16_REJECTED);",
        "planned_load_term::DEQUANT_F16_SRC1_BYTES_PER_TOKEN, src1_bytes_per_token, "
        "planned_load_term::DEQUANT_F16_REJECTED);",
        "owners.merged_accepted_if_set(device_id, owner, planned_load_term::DENSE_SCRATCH_N_UBATCH, n_ubatch, "
        "planned_load_term::DEQUANT_F16_REJECTED);",
        "planned_load_term::DEQUANT_F16_SRC1_HEAD_BYTES_PER_TOKEN, src1_head_bytes_per_token, "
        "planned_load_term::DEQUANT_F16_REJECTED);",
        "zone_dequant_f16_plan_bytes(merged_weights, merged_per_token, static_cast<uint32_t>(merged_n_ubatch), "
        "&src0_bytes, &src1_bytes, merged_head);",
        "if (!*planned) {", "{ planned_load_term::DEQUANT_F16_WEIGHT_BYTES, 0 },",
        "{ planned_load_term::DEQUANT_F16_SRC1_BYTES_PER_TOKEN, 0 },",
        "{ planned_load_term::DEQUANT_F16_REJECTED, 1 },",
        "{ planned_load_term::DEQUANT_F16_SRC1_HEAD_BYTES_PER_TOKEN, 0 },",
        "return owners.set(device_id, owner, rejected, 4, replaced);",
        "{ planned_load_term::DEQUANT_F16_WEIGHT_BYTES, max_weight_bytes },",
        "{ planned_load_term::DEQUANT_F16_REJECTED, 0 },",
        "{ planned_load_term::DEQUANT_F16_SRC1_HEAD_BYTES_PER_TOKEN, src1_head_bytes_per_token },",
        "return owners.set(device_id, owner, accepted, 5, replaced);")
        and b.count("owners.set(") == 2 and ".store(" not in b)


# ---- D4: the published plan is the merge, with one writer ---------------------------------------------------------


def claim_dense_plan_is_published_from_the_merge(cache: str) -> bool:
    """Every device's publish derives each half of the dense plan from the merge of each input over the owners whose
    figure for that half was accepted; that function is the only writer of every published dense value; and it runs
    inside the one publish every set and drop calls."""
    t = norm(cache)
    pub = body(t, PUBLISH_SIG)
    dense = body(t, DENSE_PUBLISH_SIG)
    reads = all(f"owners.merged_accepted(device_id, planned_load_term::{n}, {flag});" in dense
                for n, flag in DENSE_READS)
    one_writer = all(_writes(t, a) >= 1 and _writes(t, a) == _writes(dense, a) for a in DENSE_ATOMICS)
    return (bool(pub) and bool(dense) and reads and one_writer
            and ordered(pub, "for (int device_id = 0; device_id < GGML_SYCL_MAX_DEVICES; ++device_id) {",
                        "planned_dense_scratch_publish_locked(device_id);")
            and t.count("planned_dense_scratch_publish_locked(device_id);") == 1
            and "const planned_load_term q8_flag = planned_load_term::MMQ_SRC1_REJECTED;" in dense
            and "const planned_load_term f16_flag = planned_load_term::DEQUANT_F16_REJECTED;" in dense
            and "owners.merged(" not in dense
            and ordered(dense, "zone_mmq_src1_scratch_bytes(q8_per_tok, static_cast<uint32_t>(q8_n_ubatch),",
                        "zone_dequant_f16_plan_bytes(f16_weights, f16_per_tok, static_cast<uint32_t>(f16_n_ubatch),",
                        "g_planned_mmq_src1_scratch_bytes[device_id].store(q8_valid ? q8_bytes : 0,",
                        "g_planned_dense_scratch_invalid[device_id][0].store(!q8_valid,")
            and "g_planned_dense_scratch_n_ubatch[device_id][0].store(q8_n_ubatch <= UINT32_MAX ? "
                "static_cast<uint32_t>(q8_n_ubatch) : 0," in dense
            and "g_planned_dense_scratch_n_ubatch[device_id][1].store(f16_n_ubatch <= UINT32_MAX ? "
                "static_cast<uint32_t>(f16_n_ubatch) : 0," in dense
            # D13: the merged inputs are not published for the plan-at-n_ubatch readers; they read the snapshot.
            and not any(re.search(rf"\b{a}\b", t) for a in RETIRED_INPUT_ATOMICS))


def claim_readers_take_one_snapshot_under_the_leaf(cache: str) -> bool:
    """The plan-at-n_ubatch readers (the explicit micro-batch's room and the runtime fit) take each owner's inputs (a
    rejected half's left at 0) and the contexts its load counted, kept apart, and the table's admission for the device
    in one snapshot under the leaf mutex, so the inputs and the admission are of one table state, and size each owner's
    set at their n_ubatch from it, once for each of that owner's contexts. Asked for one model, the snapshot holds that
    model's inputs and the bytes the other models' contexts hold. The fit takes the snapshot, and releases the leaf
    mutex, before it looks up the device's cache, for both the rung asked and the largest rung that fits, and counts
    the other models' bytes in both."""
    t = norm(cache)
    snap = body(t, SNAPSHOT_SIG)
    at_for = body(t, BYTES_AT_FOR_SIG)
    at = body(t, BYTES_AT_SIG)
    fit = body(t, FIT_SIG)
    return (bool(snap) and bool(at_for) and bool(at) and bool(fit)
            and ordered(snap, LOCK, "snapshot.invalid = g_planned_dense_scratch_invalid[device_id][0].load(",
                        *SNAPSHOT_OTHERS, *SNAPSHOT_OWNERS,
                        "snapshot.admission = g_planned_load_terms.admission[device_id];",
                        "snapshot.totals = planned_scratch_totals_locked(device_id);", "return snapshot;")
            and snap.count("snapshot.models[") == 1 and snap.count("snapshot.count") == 2
            and snap.count("inputs.contexts") == 1
            and "merged" not in snap and "zone_dequant_f16_pairs_add(" not in snap
            and "g_planned_load_terms.moves" not in snap and not any(s in snap for s in CACHE_READS)
            and READERS_PLAN_EACH_OWNER in at_for
            and "return planned_dense_scratch_bytes_at_for(planned_dense_scratch_snapshot_of(device_id, &model), "
                "n_ubatch, out);" in at
            and ordered(fit, "const planned_dense_scratch_snapshot snapshot = planned_dense_scratch_snapshot_of("
                             "device_id, &owner);",
                        "if (!planned_dense_scratch_bytes_at_for(snapshot, n_ubatch, &need)) {", FIT_ADDS_THE_OTHERS,
                        "unified_cache * cache = get_unified_cache_for_device(device_id);", FIT_SEARCHES_EACH_OWNER)
            and fit.count("planned_dense_scratch_snapshot_of(") == 1 and LOCK not in fit
            and fit.count("planned_dense_scratch_bytes_at_for(snapshot,")
            == fit.count("planned_dense_scratch_bytes_at_for(")
            # The two readers of the snapshot: unified_cache_planned_dense_scratch_bytes_at and
            # unified_cache_dense_scratch_runtime_fit, both checked above. A new reader changes this count.
            and t.count("planned_dense_scratch_snapshot_of(device_id") == 2
            and t.count("planned_dense_scratch_snapshot_of(device_id, &owner)") == 1)


# ---- D5: the runtime re-plan --------------------------------------------------------------------------------------


def claim_replan_rederives_the_owners_own_inputs(cache: str) -> bool:
    """The re-plan, under the leaf mutex, refuses an owner whose own figure was rejected (its inputs for that buffer
    read 0) before it records the publishing context's n_ubatch; the locked helper then reads only the owner's own
    inputs and feeds both plan stores; an owner that planned nothing on the device re-derives nothing. The device-wide
    flag refuses no owner's re-plan. Once the context is recorded the table is published whatever the stores returned,
    so the table and the published atomics never disagree: a refused store may follow one that landed, and the context
    recorded is one the model no longer has to open (llama.cpp-8873). The f16 figures (D13) come from the one helper
    the setter uses: the owner's own four inputs, at the n_ubatch the store sizes, against the admission the table
    holds and, while a zone sizing moves it, the one it will store, by whether the owner has a live context."""
    t = norm(cache)
    b = body(t, REPLAN_SIG)
    h = body(t, REPLAN_LOCKED_SIG)
    fig = body(t, FIGURES_LOCKED_SIG)
    gets = ("planned_load_term::DENSE_SCRATCH_N_UBATCH, &owner_n_ubatch)", "owner_n_ubatch == 0 ||",
            "planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, &q8_per_token)")
    inp = body(t, INPUTS_LOCKED_SIG)
    inp_gets = ("planned_load_term::DEQUANT_F16_ALWAYS_WEIGHT_BYTES, &inputs->weight_bytes)",
                "planned_load_term::DEQUANT_F16_ALWAYS_SRC1_BYTES_PER_TOKEN, &inputs->src1_bytes_per_token)",
                "planned_load_term::DEQUANT_F16_ALWAYS_SRC1_HEAD_BYTES_PER_TOKEN, "
                "&inputs->src1_head_bytes_per_token)",
                "planned_load_term::DEQUANT_F16_CHUNKED_WEIGHT_BYTES, &inputs->chunked.weight_bytes)",
                "planned_load_term::DEQUANT_F16_CHUNKED_SRC1_BYTES_PER_TOKEN, &inputs->chunked.src1_bytes_per_token)",
                "for (int i = 0; i < planned_load_term_dequant_f16_pair_count; ++i) {",
                "zone_dequant_f16_pair & pair = inputs->pairs.pair[i];",
                "planned_load_term_dequant_f16_pair_weight[i], &pair.weight_bytes)",
                "planned_load_term_dequant_f16_pair_src1[i], &pair.src1_bytes_per_token)", "return true;")
    fig_gets = ("zone_dequant_f16_inputs inputs;",
                "if (!planned_dequant_f16_inputs_locked(device_id, owner, &inputs)) { return false; }")
    return (bool(b) and bool(h) and bool(fig) and bool(inp)
            and ordered(inp, *inp_gets) and inp.count("owners.get(device_id, owner,") == 7
            and "owners.get(" not in fig
            and ordered(b, LOCK,
                        "if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) "
                        "{ return false; }",
                        "if (!g_planned_load_terms.owners.set_context_n_ubatch(device_id, owner, context, n_ubatch)) "
                        "{ return false; }",
                        "bool stored = false;",
                        "const bool planned = planned_dense_scratch_replan_locked(device_id, owner, &stored); "
                        + PUBLISH_CALL, "return planned;")
            and b.count(PUBLISH_CALL) == 1
            and ordered(h, "*stored = false;", *gets,
                        "const uint32_t next_n_ubatch = static_cast<uint32_t>(planned_n_ubatch);",
                        "if (!planned_dequant_f16_figures_locked(device_id, owner, next_n_ubatch, &f16_weights, "
                        "&f16_per_token)) { return false; }",
                        "planned_load_term::DEQUANT_F16_ALWAYS_SRC1_HEAD_BYTES_PER_TOKEN, &f16_head);",
                        "const bool q8_stored = planned_mmq_src1_scratch_store_locked(device_id, owner, "
                        "q8_per_token, next_n_ubatch, &q8, nullptr);",
                        "const bool f16_stored = q8_stored && planned_dequant_f16_scratch_store_locked("
                        "device_id, owner, f16_weights, f16_per_token, f16_head, next_n_ubatch, &f16, nullptr);",
                        "*stored = q8_stored;", "return f16_stored && q8 && f16;")
            and ordered(fig, *fig_gets,
                        "zone_dequant_f16_planned_for_owner(inputs, g_planned_load_terms.admission[device_id], "
                        "g_planned_load_terms.moves[device_id], owners.context_live(device_id, owner), n_ubatch, "
                        "weight_bytes, src1_bytes_per_token);",
                        "return true;")
            and LOCK not in h + fig + inp and PUBLISH_CALL not in h + fig + inp
            and h.count("g_planned_load_terms.owners.get(device_id, owner,") == 3
            and "planned_load_term::DEQUANT_F16_WEIGHT_BYTES," not in h + fig + inp
            and not any(s in b + h + fig + inp for s in CACHE_READS)
            and "g_planned_dense_scratch_invalid" not in b + h
            and ".merged(" not in h + fig + inp and ".merged_accepted(" not in h + fig + inp)


def claim_owner_plans_at_its_live_contexts_largest(cache: str, table: str, sycl: str) -> bool:
    """An owner plans at the largest n_ubatch its live backend contexts last published, or at the load's when none is
    live. The table replaces a context's own entry outright (no per-context latch), takes a free entry for a new
    context and refuses one past the capacity, starts the largest from 0 (the load's value is no floor), and removes a
    context's entry by its id. The re-plan sizes both stores at that value, and the context's destruction removes its
    entry, re-plans its model, whose plan may then fall, and publishes whether or not a store ran: the model has one
    context fewer open."""
    c = norm(cache)
    tb = norm(table)
    t = norm(sycl)
    setc = body(tb, SET_CTX_SIG)
    planned = body(tb, PLANNED_NUB_SIG)
    dropc = body(tb, DROP_CTX_SIG)
    h = body(c, REPLAN_LOCKED_SIG)
    rel = body(c, RELEASE_SIG)
    dtor = body(t, DTOR_SIG)
    return (bool(setc) and bool(planned) and bool(dropc) and bool(h) and bool(rel) and bool(dtor)
            and "planned_context_n_ubatch contexts[planned_context_capacity] = {};" in tb
            and ordered(setc, "planned_load_term_contribution * c = owned(device, owner);",
                        "if (c == nullptr || context == 0 || n_ubatch == 0) { return false; }",
                        "int i = context_index(*c, context);", "if (i < 0) { i = context_index(*c, 0); }",
                        "if (i < 0) { return false; } c->contexts[i] = planned_context_n_ubatch{ context, n_ubatch }; "
                        "return true;")
            and ordered(planned, "size_t out = 0;", "for (const planned_context_n_ubatch & entry : c->contexts) {",
                        "if (entry.context != 0 && entry.n_ubatch > out) { out = entry.n_ubatch; }",
                        "return out != 0 ? out : c->values[static_cast<int>(planned_load_term::"
                        "DENSE_SCRATCH_LOAD_N_UBATCH)];")
            and ordered(dropc, "c.contexts[i] = planned_context_n_ubatch{};",
                        "*owner = lifecycle::SlotToken{ slot, c.generation };", "return true;")
            and ordered(h, "const size_t planned_n_ubatch = g_planned_load_terms.owners.planned_n_ubatch(device_id, "
                           "owner);", "if (planned_n_ubatch == 0 || planned_n_ubatch > UINT32_MAX) { return false; }",
                        "const uint32_t next_n_ubatch = static_cast<uint32_t>(planned_n_ubatch);")
            and ordered(rel, LOCK,
                        "if (!g_planned_load_terms.owners.drop_context(device_id, context, &owner)) "
                        "{ return false; }", "bool stored = false;",
                        "if (!planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) { "
                        "(void) planned_dense_scratch_replan_locked(device_id, owner, &stored); } " + PUBLISH_CALL
                        + " return true;")
            and not any(s in rel for s in CACHE_READS)
            and ordered(dtor, "(void) ggml_sycl::unified_cache_release_planned_scratch_hold(device, "
                              "planned_scratch_owner);",
                        "(void) ggml_sycl::unified_cache_release_planned_dense_scratch_context(device, "
                        "planned_scratch_owner);")
            and t.count("unified_cache_release_planned_dense_scratch_context(") == 1
            and "raised_value" not in c + tb)


# ---- D6: no device-global merge remains -----------------------------------------------------------------------------


def claim_no_device_global_merge_remains(sycl: str, cache: str, cache_h: str, zone: str, zone_h: str) -> bool:
    """The live-flag merge, the flag and the context census that fed it are gone from the backend."""
    texts = [norm(x) for x in (sycl, cache, cache_h, zone, zone_h)]
    return all("zone_dense_scratch_merge_input" not in t and not re.search(r"\bother_model_live\b", t)
               and "ggml_sycl_other_backend_context_live" not in t for t in texts)


# ---- D7: the load-time owner ----------------------------------------------------------------------------------------


DENSE_HELPER_SIG = "static ggml_sycl_dense_scratch_planned ggml_sycl_plan_load_dense_scratch("


def claim_load_plan_is_keyed_by_the_open_load(sycl: str) -> bool:
    """populate_inventory_globals keys both plan stores by the owner of the load effect the staging proc holds on
    this thread, which the stage's scope sets beside the transaction id and restores with it; with no staged load it
    stores nothing. No second lease is taken, so a failed acquire cannot read as "no open load". Both stores sit in
    one helper (ggml_sycl_plan_load_dense_scratch), keyed by the owner its caller passes: populate passes this owner,
    and the explicit micro-batch's ring placement re-plans the same load's figures at its micro-batch."""
    t = norm(sycl)
    b = body(t, POPULATE_SIG)
    helper = body(t, DENSE_HELPER_SIG)
    stage = body(t, STAGE_SIG)
    owner_writes = re.findall(r"\bg_sycl_plan_load_effect_owner\s*=(?!=)", t)
    return (bool(b) and bool(stage) and ordered(
        b, "const ggml_sycl::lifecycle::SlotToken plan_owner = g_sycl_plan_load_effect_owner;",
        "const bool owned = plan_owner.generation != 0;",
        "owned ? ggml_sycl_plan_load_dense_scratch(ctx->device, plan_owner, inventory_maxima,")
        and bool(helper) and ordered(
            helper, "ggml_sycl::unified_cache_set_planned_mmq_src1_scratch(device, owner,",
            "ggml_sycl::unified_cache_set_planned_dequant_f16_scratch(device, owner,")
        and "acquire_load_effect(" not in b
        and "ggml_sycl_acquire_plan_load_effect" not in t
        and "static thread_local ggml_sycl::lifecycle::SlotToken g_sycl_plan_load_effect_owner{};" in t
        and ordered(stage, "auto effect = registry.acquire_load_effect(registry.bound_candidate());",
                    "previous_owner(g_sycl_plan_load_effect_owner) {", "g_sycl_plan_load_effect_txn = txn;",
                    "g_sycl_plan_load_effect_owner = owner;",
                    "~plan_effect_scope() { g_sycl_plan_load_effect_txn = previous; "
                    "g_sycl_plan_load_effect_owner = previous_owner; }",
                    "} authority{ effect.owner.load.value, effect.owner.owner };")
        and len(owner_writes) == 2
        and t.count("unified_cache_set_planned_mmq_src1_scratch(") == 1
        and t.count("unified_cache_set_planned_dequant_f16_scratch(") == 1)


# ---- D8: the runtime-context transaction ----------------------------------------------------------------------------


CONTEXT_PLAN_SIG = ("planned_dense_scratch_plan unified_cache_get_planned_context_dense_scratch(int device_id, "
                    "uint64_t context)")


def claim_a_context_draw_reads_the_owner_count_last(cache: str) -> bool:
    """llama.cpp-5ozz: the publish stores the owner count before every figure and a context's draw loads it after them,
    so figures merged from two models are never taken for one model's own."""
    t = norm(cache)
    publish, draw = body(t, DENSE_PUBLISH_SIG), body(t, CONTEXT_PLAN_SIG)
    count = publish.find("g_planned_dense_scratch_owners[device_id].store(n_owners,")
    reread = draw.find("g_planned_dense_scratch_owners[device_id].load(std::memory_order_acquire) > 1")
    stores = [m.start() for m in re.finditer(r"g_planned_(?!dense_scratch_owners)\w+(?:\[\w+\])+\.store\(", publish)]
    loads = [m.start() for m in re.finditer(r"plan\.\w+ = unified_cache_get_planned_", draw)]
    return 0 <= count < min(stores, default=-1) and len(stores) >= 7 and len(loads) >= 5 and max(loads) < reread


def claim_the_publish_holds_an_announced_drafts_set(sycl: str) -> bool:
    """llama.cpp-5ozz: the publish tail holds the announced draft's set beside the context's own part, before the
    scheduler places the context's compute buffers."""
    return ordered(body(norm(sycl), TXN_SIG), "ggml_sycl_planned_scratch_hold_refresh(*ctx);",
                   "ggml_sycl::unified_cache_hold_announced_draft_scratch(ctx->device);")


def claim_the_announced_set_is_one_figure(cache: str) -> bool:
    """llama.cpp-8873: the hold's announced part and the figure a rung is told of the other models read the one figure
    from the announcement's terms, so a rung asked for before the first publish is told of it too. Each reads it before
    it takes the lock the figure is under; the hold reads it twice, see the next claim. The byte figures are test-hold-ledger.cpp's."""
    t = norm(cache)
    read = "= planned_announced_draft_scratch(device_id);"
    return (ordered(body(t, ANNOUNCED_HOLD_SIG), "size_t bytes " + read, "lock(state.mutex);")
            and ordered(body(t, HOLD_OF_OTHERS_SIG), "const size_t announced " + read,
                        "lock(g_planned_load_terms.mutex);", "zone_saturating_add(announced,")
            and t.count(read) == 3)


RETRACT_SIG = "void unified_cache_clear_draft_announcement()"
REREAD = "const size_t now = planned_announced_draft_scratch(device_id);"


def claim_the_withdrawal_retires_the_owner_before_it_drops_the_part(cache: str) -> bool:
    """llama.cpp-5ozz: a publish of the announced part reads the figure again after its store, and the withdrawal
    retires the owner before it drops the parts. With either order turned round, a publish beside a withdrawal would
    keep a part that nothing drops."""
    t = norm(cache)
    return (ordered(body(t, RETRACT_SIG), "++announcement.terms_generation;", "state.parts.erase(k_announced_hold_id);")
            and ordered(body(t, ANNOUNCED_HOLD_SIG), "planned_scratch_hold_sum_locked(state);",
                        REREAD + " if (now == bytes) { return; }"))


def claim_runtime_txn_replans_the_published_models_own_plan(sycl: str) -> bool:
    """The transaction re-plans the published plan's model's own inputs for its own context, and nothing else in the
    backend re-plans. A successful re-plan logs the context's published n_ubatch, the model's planned n_ubatch and each
    half's published n_ubatch, so a run can score the settle's value against the plan's. The guard restores only the
    hold: a rollback leaves the context's entry until its next publish or its destruction."""
    t = norm(sycl)
    txn = body(t, TXN_SIG)
    guard = body(t, GUARD_SIG)
    joined = re.sub(r'"\s*"', "", txn)
    return (bool(txn) and bool(guard)
            and ordered(txn, "ggml_sycl_dense_scratch_txn_guard dense_guard(*ctx, current_token.owner, !probe_mode);",
                        "const bool replanned = ggml_sycl::unified_cache_replan_planned_dense_scratch(ctx->device, "
                        "current_token.owner, ctx->planned_scratch_owner, next_kv_info.n_ubatch, &model_n_ubatch);")
            and ordered(joined, "if (replanned) { GGML_LOG_INFO(\"[SYCL-PLAN] dense scratch re-planned on device %d: "
                                "context %llu published n_ubatch=%u; model slot %u generation %llu plans at "
                                "n_ubatch=%u; the device plans Q8_1 src1 at n_ubatch=%u and f16 dequant at "
                                "n_ubatch=%u\\n\",",
                        "ctx->device, (unsigned long long) ctx->planned_scratch_owner, (unsigned) "
                        "next_kv_info.n_ubatch, current_token.owner.slot, (unsigned long long) "
                        "current_token.owner.generation, (unsigned) model_n_ubatch, (unsigned) "
                        "ggml_sycl::unified_cache_get_planned_dense_scratch_n_ubatch(ctx->device, false), (unsigned) "
                        "ggml_sycl::unified_cache_get_planned_dense_scratch_n_ubatch(ctx->device, true));")
            and "unified_cache_dense_scratch_runtime_fit(ctx->device, next_kv_info.n_ubatch, &needed, &zone_capacity, " \
                "&largest_ub, current_token.owner)" in txn
            and ordered(guard, "prev_part = ggml_sycl::unified_cache_get_planned_scratch_hold_part(device, owner);",
                        "unified_cache_get_planned_scratch_hold_state(device, nullptr, &prev_owner);",
                        "unified_cache_set_planned_scratch_hold(device, 0, owner);",
                        "unified_cache_set_planned_scratch_hold(device, prev_part, owner);",
                        "if (prev_owner != owner) { ggml_sycl::unified_cache_set_planned_scratch_hold(device, "
                        "ggml_sycl::unified_cache_get_planned_scratch_hold_part(device, prev_owner), prev_owner); }")
            and "unified_cache_replan_planned_dense_scratch(" not in guard
            and "n_ubatch" not in guard and "plan_owner" not in guard
            and t.count("unified_cache_replan_planned_dense_scratch(") == 1)


def claim_a_transaction_pauses_its_own_models_unopened_contexts(sycl: str, cache: str) -> bool:
    """While the guard lives, what the published plan's own model has still to open is left out of the hold, and no
    other model's is (llama.cpp-8873): the guard hands its model over at both ends, on every exit that opened the
    pause, and the one writer of the held figure leaves out the owners the table holds a pause for. The request path
    reads that figure alone. The byte figures are test-hold-ledger.cpp's."""
    t = norm(sycl)
    c = norm(cache)
    guard = body(t, GUARD_SIG)
    pub = body(c, UNOPENED_PUBLISH_SIG)
    return (bool(guard) and bool(pub)
            and ordered(guard, "lifecycle::SlotToken published, bool publish)", "model(published), active(publish) {",
                        "if (active) {", "unified_cache_pause_planned_unopened_hold(device, model, true);",
                        "~ggml_sycl_dense_scratch_txn_guard() { if (active) { "
                        "ggml_sycl::unified_cache_pause_planned_unopened_hold(device, model, false); }")
            and t.count("unified_cache_pause_planned_unopened_hold(") == 2
            and "dense_guard(*ctx, current_token.owner, !probe_mode);" in body(t, TXN_SIG)
            and ordered(pub, "planned_unopened_scratch_locked(device_id, [&](lifecycle::SlotToken owner) { return "
                             "g_planned_load_terms.owners.unopened_paused(device_id, owner); });",
                        "g_planned_unopened_scratch_bytes[device_id].store(bytes, std::memory_order_release);")
            and c.count("g_planned_unopened_scratch_bytes[device_id].store(") == 1
            and "planned_unopened_scratch_publish_locked(device_id);" in body(c, PUBLISH_SIG)
            and body(c, UNOPENED_PAUSE_SIG) == UNOPENED_PAUSE_BODY
            and body(c, UNOPENED_HELD_SIG) == UNOPENED_HELD_BODY)


# ---- D9: the decision is recorded -----------------------------------------------------------------------------------


def claim_decision_is_recorded(contract: str, audit: str) -> bool:
    """Canonical contract 12.4 carries a row for the dense scratch inputs naming this ticket, and the cross-model
    audit records them as owner-keyed."""
    sec = contract[contract.find("### 12.4"):]
    sec = sec[:sec.find("\n### ", 1)] if "\n### " in sec[1:] else sec
    rows = [ln for ln in sec.splitlines() if ln.startswith("|") and "llama.cpp-45qo" in ln]
    return (any("dense scratch" in ln.lower() and "(slot, slotgeneration)" in ln.lower() for ln in rows)
            and "llama.cpp-45qo" in audit and "zone_dense_scratch_merge_input" in audit)


# The refusal helpers pick the level once, in one call with a literal format, so the format attribute type-checks it.
LEVEL_BY_PROBE = "ggml_log_internal(probe_mode ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_WARN,"

# ---- D10: a rejected owner's context is refused by name -----------------------------------------------------------


def claim_rejected_owner_is_refused_by_name(sycl: str, cache: str) -> bool:
    """The owner-scoped query reads the owner's own two flags under the leaf mutex (the re-plan's refusal reads them
    through the same locked helper); the backend helper WARNs naming the owner's slot, generation and the rejected half;
    and the transaction refuses through it before the fit check and again when a re-plan was refused by a rejection, so
    an overflowing figure never becomes a small plan that the other owners' figures pass through."""
    c = norm(cache)
    t = norm(sycl)
    locked = body(c, REJECTED_LOCKED_SIG)
    query = body(c, REJECTED_SIG)
    helper = body(t, REFUSED_SIG)
    txn = body(t, TXN_SIG)
    refusal = ("if (ggml_sycl_dense_scratch_owner_refused(ctx->device, current_token.owner, probe_mode)) { "
               "return refuse(\"a dense scratch figure of this model overflowed its sizing\"); }")
    after_replan = ("if (!replanned && ggml_sycl_dense_scratch_owner_refused(ctx->device, current_token.owner, "
                    "probe_mode)) { return refuse(\"a dense scratch figure of this model overflowed its sizing\"); }")
    fit_at = txn.find("unified_cache_dense_scratch_runtime_fit(")
    return (bool(locked) and bool(query) and bool(helper) and fit_at >= 0
            and ordered(locked, "(void) g_planned_load_terms.owners.get(device_id, owner, "
                                "planned_load_term::MMQ_SRC1_REJECTED, &q8);",
                        "(void) g_planned_load_terms.owners.get(device_id, owner, "
                        "planned_load_term::DEQUANT_F16_REJECTED, &f16);",
                        "return q8 != 0 || f16 != 0;")
            and ordered(query, LOCK, "return planned_dense_scratch_owner_rejected_locked(device_id, owner, "
                                     "q8_rejected, f16_rejected);")
            and ordered(helper, "if (!ggml_sycl::unified_cache_planned_dense_scratch_owner_rejected(device, owner, "
                                "&q8, &f16)) { return false; }",
                        LEVEL_BY_PROBE, "half, owner.slot, (unsigned long long) owner.generation, device); "
                                        "return true; }")
            and "const char * fmt" not in helper
            and "model slot %u generation %llu" in helper and "Q8_1 src1" in helper and "f16 dequant" in helper
            and 0 <= txn.find(refusal) < fit_at
            and ordered(txn, "const bool replanned = ", after_replan))


# ---- D11: a context without room is refused by name --------------------------------------------------------------


def claim_context_without_room_is_refused_by_name(sycl: str, cache: str, table: str) -> bool:
    """The room query asks the table under the leaf mutex; the table has room for a context it already records, a free
    entry, or an owner that holds nothing on the device; the backend helper WARNs naming the model's slot, generation
    and the context (INFO for a probe, which still refuses); and the transaction refuses through it after the rejected
    owner's refusal and before the fit check."""
    c = norm(cache)
    t = norm(sycl)
    room = body(c, ROOM_SIG)
    room_t = body(norm(table), ROOM_T_SIG)
    helper = body(t, CTX_REFUSED_SIG)
    txn = body(t, TXN_SIG)
    owner_refusal = ("if (ggml_sycl_dense_scratch_owner_refused(ctx->device, current_token.owner, probe_mode)) { "
                     "return refuse(\"a dense scratch figure of this model overflowed its sizing\"); }")
    refusal = ("if (ggml_sycl_dense_scratch_context_refused(ctx->device, current_token.owner, "
               "ctx->planned_scratch_owner, probe_mode)) { return refuse(\"this model has no room for another "
               "context's dense scratch n_ubatch\"); }")
    fit_at = txn.find("unified_cache_dense_scratch_runtime_fit(")
    return (bool(room) and bool(room_t) and bool(helper) and fit_at >= 0
            and ordered(room, LOCK, "return g_planned_load_terms.owners.context_room(device_id, owner, context);")
            and "return c == nullptr || (context != 0 && (context_index(*c, context) >= 0 || "
            "context_index(*c, 0) >= 0));" \
            in room_t
            and ordered(helper, "if (ggml_sycl::unified_cache_planned_dense_scratch_context_room(device, owner, "
                                "context)) { return false; }",
                        LEVEL_BY_PROBE, "owner.slot, (unsigned long long) owner.generation, device, (unsigned long "
                                        "long) context); return true; }")
            and "const char * fmt" not in helper
            and "model slot %u generation %llu" in helper and "(context %llu)" in helper
            and 0 <= txn.find(owner_refusal) < txn.find(refusal) < fit_at)


# ---- D12: each reader asks for its own half -----------------------------------------------------------------------


def claim_readers_ask_for_their_own_half(sycl: str) -> bool:
    """The Q8_1 ensure reads the Q8_1 half's n_ubatch of the context's own plan (ggml_sycl_context_dense_scratch,
    llama.cpp-5ozz), the f16 ensure the f16 half's, and the claim's log line names each half's beside that half's
    buffers. The transaction's re-plan line prints both of the device's; no other reader of the device's exists."""
    t = norm(sycl)
    claim = body(t, DENSE_CLAIM_SIG)
    q8 = body(t, Q8_ENSURE_SIG)
    f16 = body(t, F16_ENSURE_SIG)
    replan = body(t, TXN_SIG)
    own = "ggml_sycl_context_dense_scratch(ctx, d)"
    device_read = "unified_cache_get_planned_dense_scratch_n_ubatch("
    return (bool(claim) and bool(q8) and bool(f16) and bool(replan)
            and own in claim and own in q8 and own in f16
            and claim.count("plan.q8_bytes / mb, (unsigned) plan.q8_n_ubatch") == 1
            and claim.count("plan.f16_src1_bytes / mb, (unsigned) plan.f16_n_ubatch") == 1
            and claim.count("plan.q8_n_ubatch") == 1 and claim.count("plan.f16_n_ubatch") == 1
            and q8.count("plan.q8_n_ubatch") == 1 and "f16_n_ubatch" not in q8
            and f16.count("plan.f16_n_ubatch") == 1 and "q8_n_ubatch" not in f16
            and replan.count(device_read) == 2 and t.count(device_read) == 2)


# ---- D14: a zone sizing re-plans every model for the plan it will store, before the RUNTIME read ------------------

# The ensure's own members, each set by its field's name (zone_onednn_pp_admission_next_inputs), all six right before
# the call, so none is left at its default and nothing between them changes one.
MOVE_INPUT_CAPACITY = "next_inputs.capacity_bytes = zone_capacity(vram_zone_id::ONEDNN);"
MOVE_INPUT_ZONE = "next_inputs.planned_zone_bytes = onednn_zone;"
MOVE_INPUT_GIVE_BACK = "next_inputs.give_back = options.give_back != nullptr;"
MOVE_IN_ENSURE = ("zone_onednn_pp_admission_next_inputs next_inputs; "
                  "next_inputs.arena_active = arena_active() && !graph_cap_moves; " + MOVE_INPUT_GIVE_BACK + " "
                  "next_inputs.stored = onednn_zone_plan_load(); next_inputs.live = live_plan; "
                  + MOVE_INPUT_CAPACITY + " " + MOVE_INPUT_ZONE + " "
                  "const size_t admission_move = planned_dense_scratch_admission_move(dev_id, "
                  "zone_onednn_pp_admission_next(next_inputs));")
SETTLE_GUARD = "const planned_dense_scratch_admission_settle_on_exit settle_on_exit{ *this, dev_id, admission_move };"
# The move's argument that a zone the reserve rounds up admits no less needs the zone floored at the live pair.
ZONE_FLOOR_WITNESS = "GGML_SYCL_WITNESS(onednn_zone >= live_plan.bare_bytes, "
RUNTIME_READ = "unified_cache_get_planned_runtime_zone_requirement(dev_id, &planned_runtime_scratch)"
REPLAN_DEVICE_CALL = "if (planned_dense_scratch_replan_device_locked(device_id)) { " + PUBLISH_CALL + " }"
# Every writer of the plan a cache's ONEDNN zone was sized from.
ZONE_PLAN_WRITERS = ("onednn_zone_plan_keep_and_store(", "onednn_zone_plan_keep_short_and_store(",
                     "onednn_zone_plan_store(", "onednn_zone_plan_put_back(")
# Every write of the table's admission, its generation or its open moves: an assignment to any of them, the open and
# the close of a move, or the settle helper that takes the admission and its generation by reference.
_TABLE_ADMISSION_WRITE = re.compile(r"g_planned_load_terms\.(?:admission|admission_generation|moves)\[[^\]]*\]\s*=(?!=)"
                                    r"|zone_onednn_pp_admission_moves_(?:open|close)\("
                                    r"|zone_onednn_pp_admission_settle\(")
MOVES_REF = "g_planned_load_terms.moves["
# The settle each caller makes, with the cause its WARN is worded by: the ensure's guard ends a zone sizing, and each
# restore puts a zone plan back without sizing a zone.
GUARD_SETTLE = ("planned_dense_scratch_admission_settle(device_id, move, cache.onednn_pp_admission_stamped(), "
                "planned_dense_scratch_settle_cause::ZONE_SIZING);")
RESTORE_SETTLE = ("planned_dense_scratch_admission_settle(device, move, cache->onednn_pp_admission_stamped(), "
                  "planned_dense_scratch_settle_cause::ZONE_PLAN_RESTORE);")


def claim_zone_sizing_moves_the_admission_first(cache: str) -> bool:
    """A zone sizing moves the table's admission to the one it is about to store before it reads the RUNTIME
    requirement, from its own members (no cache lookup: the constructor's sizing holds g_cache_rw_mutex), and a guard
    settles it on every exit; every write of the stored zone plan in the sizing comes after the move. Each restore of
    the zone plan moves for the plan it puts back before the store and settles after. Move and settle are the only
    writers of the table's admission and its open moves, take the leaf mutex alone, re-plan every owner the device
    holds but a rejected one and republish, and look up no cache, nor does any helper they call under the leaf (the
    owner's f16 bytes, the re-plan and its figures and rejection, both publishes); the move opens a slot of its own and
    returns it, and every settle closes the move its own move returned, no other; the open moves are read only by the
    figures helper. The settle measures each owner's f16 plan before it commits and names a live owner whose plan rose
    on a WARN after the lock, worded by the cause its caller passes (the two claim_*_settle_warns_* claims). The
    ensure checks that the zone it asks for holds the live pair before it moves."""
    t = norm(cache)
    ens = body(t, ENSURE_SIG)
    move = body(t, MOVE_SIG)
    settle = body(t, SETTLE_SIG)
    guard = body(t, SETTLE_GUARD_SIG)
    dev = body(t, REPLAN_DEVICE_SIG)
    terms_restore = body(t, TERMS_RESTORE_SIG)
    record_restore = body(t, RECORD_RESTORE_SIG)
    fig = body(t, FIGURES_LOCKED_SIG)
    # Every helper the move and the settle reach with the leaf held, besides the device re-plan itself.
    leaf_helpers = [body(t, sig) for sig in (OWNER_BYTES_SIG, REPLAN_LOCKED_SIG, FIGURES_LOCKED_SIG,
                                             REJECTED_LOCKED_SIG, PUBLISH_SIG, DENSE_PUBLISH_SIG)]
    if not all((ens, move, settle, guard, dev, terms_restore, record_restore, fig, *leaf_helpers)):
        return False
    moved_at = ens.find(MOVE_IN_ENSURE)
    writers_after_move = all(ens.find(w) < 0 or ens.find(w) > moved_at for w in ZONE_PLAN_WRITERS)
    writers_scoped = all(
        t.count(w) - t.count("unified_cache::" + w) == sum(x.count(w) for x in (ens, terms_restore, record_restore))
        for w in ZONE_PLAN_WRITERS)
    admission_writes = _TABLE_ADMISSION_WRITE.findall(t)
    return (moved_at >= 0 and writers_after_move and writers_scoped
            and ordered(ens, MOVE_IN_ENSURE, SETTLE_GUARD, "const size_t runtime_floor = "
                        "unified_cache_runtime_zone_floor_bytes();", RUNTIME_READ)
            and ens.count("planned_dense_scratch_admission_move(") == 1 and ens.count(SETTLE_GUARD) == 1
            and ens.count(ZONE_FLOOR_WITNESS) == 1 and ordered(ens, ZONE_FLOOR_WITNESS, MOVE_IN_ENSURE)
            and ordered(guard, "const unified_cache & cache;", "int device_id;", "size_t move;",
                        "~planned_dense_scratch_admission_settle_on_exit() { " + GUARD_SETTLE + " }")
            and ordered(terms_restore, "unified_cache * const cache = get_existing_unified_cache_for_device(device);",
                        "const size_t move = planned_dense_scratch_admission_move(device, "
                        "cache->onednn_pp_admission_with(onednn_zone_plan));",
                        "cache->onednn_zone_plan_store(onednn_zone_plan);", RESTORE_SETTLE)
            and ordered(record_restore, "unified_cache * const cache = get_existing_unified_cache_for_device(device);",
                        "const size_t move = planned_dense_scratch_admission_move(device, "
                        "cache->onednn_pp_admission_with(prior.onednn_zone_plan));",
                        "cache->onednn_zone_plan_put_back(written.onednn_zone_plan, prior.onednn_zone_plan);",
                        RESTORE_SETTLE)
            # The move's definition and its three callers: the ensure, load_published_terms::restore and
            # load_published_record::restore. The settle's definition and its three callers: the ensure's guard
            # (~planned_dense_scratch_admission_settle_on_exit) and the same two restores. All checked above; a new
            # caller changes these counts.
            and t.count("planned_dense_scratch_admission_move(") == 4
            and t.count("planned_dense_scratch_admission_settle(") == 4
            and ordered(move, "if (device_id < 0 || device_id >= GGML_SYCL_MAX_DEVICES) { "
                        "return zone_onednn_pp_admission_moves::slots; }", LOCK,
                        "const size_t move = zone_onednn_pp_admission_moves_open("
                        "g_planned_load_terms.moves[device_id], next);", REPLAN_DEVICE_CALL, "return move;")
            and ordered(settle, "if (device_id < 0 || device_id >= GGML_SYCL_MAX_DEVICES) { return; }", LOCK,
                        "before[owner.slot] = planned_dequant_f16_owner_bytes_locked(device_id, owner);",
                        "(void) zone_onednn_pp_admission_settle(g_planned_load_terms.admission[device_id], "
                        "g_planned_load_terms.admission_generation[device_id], stored);",
                        "zone_onednn_pp_admission_moves_close(g_planned_load_terms.moves[device_id], move);",
                        REPLAN_DEVICE_CALL,
                        "const size_t after = planned_dequant_f16_owner_bytes_locked(device_id, owner);",
                        "if (owners.context_live(device_id, owner) && after > before[owner.slot]) {",
                        "}); } for (size_t i = 0; i < n_raised; ++i) {", "GGML_LOG_WARN(", "raised[i].owner.slot",
                        "raised[i].before", "raised[i].after")
            and move.count(LOCK) == 1 and settle.count(LOCK) == 1
            and not any(s in x for x in (move, settle, dev, *leaf_helpers) for s in CACHE_READS)
            # The three writes: the move's zone_onednn_pp_admission_moves_open, the settle's
            # zone_onednn_pp_admission_settle and its zone_onednn_pp_admission_moves_close. A new writer changes this.
            and len(admission_writes) == 3
            and len(admission_writes) == len(_TABLE_ADMISSION_WRITE.findall(move + settle))
            and move.count("zone_onednn_pp_admission_moves_open(") == 1
            and settle.count("zone_onednn_pp_admission_moves_close(") == 1
            # The three references to the open moves: the move's open, the settle's close and the figures helper's
            # read (planned_dequant_f16_figures_locked). A new reader or writer changes this count.
            and t.count(MOVES_REF) == sum(x.count(MOVES_REF) for x in (move, settle, fig)) == 3
            and ordered(dev, "bool changed = false;",
                        "g_planned_load_terms.owners.for_each_owner(device_id, [&](lifecycle::SlotToken owner) {",
                        "bool stored = false;",
                        "if (!planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) { "
                        "(void) planned_dense_scratch_replan_locked(device_id, owner, &stored); }",
                        "changed = changed || stored;", "return changed;")
            and LOCK not in dev and PUBLISH_CALL not in dev)


SETTLE_WARN_IF = "if (cause == planned_dense_scratch_settle_cause::ZONE_SIZING) {"
SETTLE_WARN_ELSE = "} else {"
# Both WARNs name the device, the owner by slot and generation, and its plan before and after the rise.
SETTLE_WARN_ARGS = ("device_id, raised[i].owner.slot, (unsigned long long) raised[i].owner.generation, "
                    "raised[i].before / (1024.0 * 1024.0), raised[i].after / (1024.0 * 1024.0));")
_C_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')


def settle_warn_branches(cache: str) -> tuple[str, str]:
    """The settle's two WARN branches as norm() text: the one under ZONE_SIZING and the else after it. Both empty
    unless the settle's WARNs are that one if/else with one GGML_LOG_WARN in each branch."""
    settle = body(norm(cache), SETTLE_SIG)
    at = settle.find(SETTLE_WARN_IF)
    if at < 0:
        return "", ""
    sizing = body(settle[at:], SETTLE_WARN_IF)
    tail = settle[at + len(SETTLE_WARN_IF) - 1 + len(sizing) - 1:]
    other = body(tail, SETTLE_WARN_ELSE) if tail.startswith(SETTLE_WARN_ELSE) else ""
    if (not sizing or not other or settle.count("GGML_LOG_WARN(") != 2
            or sizing.count("GGML_LOG_WARN(") != 1 or other.count("GGML_LOG_WARN(") != 1):
        return "", ""
    return sizing, other


def warn_message(branch: str) -> str:
    """The format string of a branch's WARN: its adjacent string literals joined, so a re-wrap moves no pin."""
    return "".join(_C_STRING.findall(branch))


def claim_sizing_settle_warns_of_a_rise_after_the_runtime_zone(cache: str) -> bool:
    """A zone sizing's settle words its WARN as what happened: the plan stored refuses more than the zone sizing planned
    for, and the owner's plan rose after the RUNTIME zone was sized. The ensure's guard is the one caller that passes
    ZONE_SIZING, and the branch under it names the owner and both figures and no restore."""
    t = norm(cache)
    sizing, _ = settle_warn_branches(cache)
    msg = warn_message(sizing)
    return (body(t, SETTLE_GUARD_SIG).count(GUARD_SETTLE) == 1
            # The settle's branch and the guard's call; a new caller that settles as a sizing changes this count.
            and t.count("planned_dense_scratch_settle_cause::ZONE_SIZING") == 2
            and SETTLE_WARN_ARGS in sizing
            and "the ONEDNN zone plan stored refuses more than the zone sizing planned for" in msg
            and "model slot %u generation %llu has a live context" in msg
            and msg.endswith("rose from %.1f MB to %.1f MB after the RUNTIME zone was sized\\n")
            and "restore" not in msg)


def claim_restore_settle_warns_that_no_runtime_zone_was_sized(cache: str) -> bool:
    """A restore's settle words its WARN as what happened: the zone plan the restore put back refuses more than the
    restore planned for, and a restore sizes no RUNTIME zone. Both restores pass ZONE_PLAN_RESTORE, the cause has no
    third value (the else branch is the restore's), and that branch names the owner and both figures and no sizing."""
    t = norm(cache)
    _, restore = settle_warn_branches(cache)
    msg = warn_message(restore)
    return (body(t, TERMS_RESTORE_SIG).count(RESTORE_SETTLE) == 1
            and body(t, RECORD_RESTORE_SIG).count(RESTORE_SETTLE) == 1
            # The two restores' calls; the settle's else branch does not name the cause.
            and t.count("planned_dense_scratch_settle_cause::ZONE_PLAN_RESTORE") == 2
            and body(t, SETTLE_CAUSE_SIG) == "{ ZONE_SIZING, ZONE_PLAN_RESTORE, }"
            and SETTLE_WARN_ARGS in restore
            and "the ONEDNN zone plan a restore put back refuses more than the restore planned for" in msg
            and "model slot %u generation %llu has a live context" in msg
            and msg.endswith("rose from %.1f MB to %.1f MB; a restore sizes no RUNTIME zone for it\\n")
            and "zone sizing" not in msg and "was sized" not in msg)


# ---- positive runs --------------------------------------------------------------------------------------------------


def test_table_carries_the_dense_terms_all_or_nothing():
    assert claim_table_carries_the_dense_terms_all_or_nothing(TABLE)


def test_q8_setter_is_the_owner_store():
    assert claim_q8_setter_is_the_owner_store(CACHE)


def test_f16_setter_is_the_owner_store():
    assert claim_f16_setter_is_the_owner_store(CACHE)


def test_q8_store_validates_the_merge_first():
    assert claim_q8_store_validates_the_merge_first(CACHE)


def test_f16_store_validates_the_merge_first():
    assert claim_f16_store_validates_the_merge_first(CACHE)


def test_dense_plan_is_published_from_the_merge():
    assert claim_dense_plan_is_published_from_the_merge(CACHE)


def test_readers_take_one_snapshot_under_the_leaf():
    assert claim_readers_take_one_snapshot_under_the_leaf(CACHE)


def test_replan_rederives_the_owners_own_inputs():
    assert claim_replan_rederives_the_owners_own_inputs(CACHE)


def test_zone_sizing_moves_the_admission_first():
    assert claim_zone_sizing_moves_the_admission_first(CACHE)


def test_sizing_settle_warns_of_a_rise_after_the_runtime_zone():
    assert claim_sizing_settle_warns_of_a_rise_after_the_runtime_zone(CACHE)


def test_restore_settle_warns_that_no_runtime_zone_was_sized():
    assert claim_restore_settle_warns_that_no_runtime_zone_was_sized(CACHE)


def test_owner_plans_at_its_live_contexts_largest():
    assert claim_owner_plans_at_its_live_contexts_largest(CACHE, TABLE, SYCL)


def test_context_without_room_is_refused_by_name():
    assert claim_context_without_room_is_refused_by_name(SYCL, CACHE, TABLE)


def test_readers_ask_for_their_own_half():
    assert claim_readers_ask_for_their_own_half(SYCL)


def test_owner_stores_share_one_helper():
    assert claim_owner_stores_share_one_helper(CACHE)


def test_rejected_owner_is_refused_by_name():
    assert claim_rejected_owner_is_refused_by_name(SYCL, CACHE)


def test_no_device_global_merge_remains():
    assert claim_no_device_global_merge_remains(SYCL, CACHE, CACHE_H, ZONE, ZONE_H)


def test_load_plan_is_keyed_by_the_open_load():
    assert claim_load_plan_is_keyed_by_the_open_load(SYCL)


def test_runtime_txn_replans_the_published_models_own_plan():
    assert claim_runtime_txn_replans_the_published_models_own_plan(SYCL)


def test_a_context_draw_reads_the_owner_count_last():
    assert claim_a_context_draw_reads_the_owner_count_last(CACHE)


def test_the_publish_holds_an_announced_drafts_set():
    assert claim_the_publish_holds_an_announced_drafts_set(SYCL)


def test_the_withdrawal_retires_the_owner_before_it_drops_the_part():
    assert claim_the_withdrawal_retires_the_owner_before_it_drops_the_part(CACHE)


def test_decision_is_recorded():
    assert claim_decision_is_recorded(CONTRACT, AUDIT)


# ---- mutants: each must fail the claim it names ---------------------------------------------------------------------


def test_mutant_term_count_written_as_a_literal_fails():
    assert not claim_table_carries_the_dense_terms_all_or_nothing(
        _once(TABLE, "constexpr int planned_load_term_count = static_cast<int>(planned_load_term::COUNT);",
              "constexpr int planned_load_term_count = 8;"))


def test_mutant_table_without_a_dense_term_fails():
    assert not claim_table_carries_the_dense_terms_all_or_nothing(_once(TABLE, "DEQUANT_F16_REJECTED,", ""))


def test_mutant_table_storing_before_checking_every_term_fails():
    assert not claim_table_carries_the_dense_terms_all_or_nothing(
        _once(TABLE, "if (!term_in_range(values[i].term)) { return false; }", "", within=SET_MANY_SIG))


def test_mutant_drop_with_its_own_walk_fails():
    assert not claim_table_carries_the_dense_terms_all_or_nothing(
        _once(TABLE, "return clear_slot(owner.slot, owner.generation, slot_generations::EXACT, nullptr);",
              "bool dropped = false; for (int d = 0; d < GGML_SYCL_MAX_DEVICES; ++d) { "
              "planned_load_term_contribution & c = contributions_[d][slot]; (void) c; } return dropped;"))


def test_mutant_q8_setter_storing_a_published_value_directly_fails():
    assert not claim_q8_setter_is_the_owner_store(
        _once(CACHE, "return stored && planned;", "g_planned_mmq_src1_scratch_bytes[device_id].store(0, "
              "std::memory_order_release); return stored && planned;", within=Q8_SET_SIG))


def test_mutant_q8_setter_with_its_own_lock_fails():
    assert not claim_q8_setter_is_the_owner_store(
        _once(CACHE, "bool planned = false;", "bool planned = false; " + LOCK, within=Q8_SET_SIG))


def test_mutant_owner_store_publishing_outside_the_lock_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "planned_load_terms_publish_locked(); } planned_load_terms_name_replaced(",
              "} planned_load_terms_publish_locked(); planned_load_terms_name_replaced(", within=STORE_HELPER_SIG))


def test_mutant_owner_store_never_naming_the_sweep_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "planned_load_terms_name_replaced(owner, device_id, replaced);", "",
              within=STORE_HELPER_SIG))


def test_mutant_term_setter_with_its_own_store_sequence_fails():
    assert not claim_owner_stores_share_one_helper(
        _once(CACHE, "return planned_load_terms_store(device_id, owner, [&](planned_load_terms_replaced * replaced) {",
              LOCK + " return planned_load_terms_store(device_id, owner, [&](planned_load_terms_replaced * replaced) {",
              within=TERM_SET_SIG))


def test_mutant_q8_store_validating_the_owner_alone_fails():
    assert not claim_q8_store_validates_the_merge_first(
        _once(CACHE, "zone_mmq_src1_scratch_bytes(merged_per_token,",
              "zone_mmq_src1_scratch_bytes(bytes_per_token,", within=Q8_STORE_SIG))


def test_mutant_q8_rejection_storing_the_input_fails():
    assert not claim_q8_store_validates_the_merge_first(
        _once(CACHE, "{ planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, 0 },",
              "{ planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, bytes_per_token },", within=Q8_STORE_SIG))


def test_mutant_f16_rejection_storing_the_weight_fails():
    assert not claim_f16_store_validates_the_merge_first(
        _once(CACHE, "{ planned_load_term::DEQUANT_F16_WEIGHT_BYTES, 0 },",
              "{ planned_load_term::DEQUANT_F16_WEIGHT_BYTES, max_weight_bytes },", within=F16_STORE_SIG))


def test_mutant_f16_rejection_keeping_the_src1_input_fails():
    assert not claim_f16_store_validates_the_merge_first(
        _once(CACHE, "{ planned_load_term::DEQUANT_F16_SRC1_BYTES_PER_TOKEN, 0 },", "", within=F16_STORE_SIG))


def test_mutant_f16_acceptance_keeping_the_flag_fails():
    assert not claim_f16_store_validates_the_merge_first(
        _once(CACHE, "{ planned_load_term::DEQUANT_F16_REJECTED, 0 },", "", within=F16_STORE_SIG))


def test_mutant_f16_store_validating_the_owner_alone_fails():
    assert not claim_f16_store_validates_the_merge_first(
        _once(CACHE, "zone_dequant_f16_plan_bytes(merged_weights,",
              "zone_dequant_f16_plan_bytes(max_weight_bytes,", within=F16_STORE_SIG))


def test_mutant_publish_skipping_the_dense_plan_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "planned_dense_scratch_publish_locked(device_id);", "", within=PUBLISH_SIG))


def test_mutant_second_writer_of_a_dense_value_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "uint32_t unified_cache_get_planned_dense_scratch_n_ubatch(int device_id, bool f16) {",
              "uint32_t unified_cache_get_planned_dense_scratch_n_ubatch(int device_id, bool f16) { "
              "g_planned_dense_scratch_n_ubatch[0][0].store(0, std::memory_order_release);"))


def test_mutant_q8_store_validating_against_rejected_owners_fails():
    assert not claim_q8_store_validates_the_merge_first(
        _once(CACHE, "bytes_per_token, planned_load_term::MMQ_SRC1_REJECTED);",
              "bytes_per_token, planned_load_term::DEQUANT_F16_REJECTED);", within=Q8_STORE_SIG))


def test_mutant_dense_publish_merging_rejected_owners_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "owners.merged_accepted(device_id, planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, q8_flag);",
              "owners.merged(device_id, planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN);", within=DENSE_PUBLISH_SIG))


def test_mutant_dense_publish_invalidating_on_any_owners_flag_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "const bool f16_valid = f16_n_ubatch <= UINT32_MAX &&",
              "const bool f16_valid = owners.merged(device_id, f16_flag) == 0 && f16_n_ubatch <= UINT32_MAX &&",
              within=DENSE_PUBLISH_SIG))


def test_mutant_dense_publish_one_n_ubatch_for_both_halves_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "g_planned_dense_scratch_n_ubatch[device_id][1].store(f16_n_ubatch <= UINT32_MAX ? "
              "static_cast<uint32_t>(f16_n_ubatch) : 0,", "g_planned_dense_scratch_n_ubatch[device_id][1].store("
              "q8_n_ubatch <= UINT32_MAX ? static_cast<uint32_t>(q8_n_ubatch) : 0,", within=DENSE_PUBLISH_SIG))


def test_mutant_dense_publish_sizing_q8_at_the_f16_n_ubatch_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "zone_mmq_src1_scratch_bytes(q8_per_tok, static_cast<uint32_t>(q8_n_ubatch),",
              "zone_mmq_src1_scratch_bytes(q8_per_tok, static_cast<uint32_t>(f16_n_ubatch),",
              within=DENSE_PUBLISH_SIG))


def test_mutant_replan_from_the_merged_inputs_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "planned_mmq_src1_scratch_store_locked(device_id, owner, q8_per_token,",
              "planned_mmq_src1_scratch_store_locked(device_id, owner, g_planned_load_terms.owners.merged_accepted("
              "device_id, planned_load_term::MMQ_SRC1_BYTES_PER_TOKEN, planned_load_term::MMQ_SRC1_REJECTED),",
              within=REPLAN_LOCKED_SIG))


def test_mutant_replan_for_an_owner_that_planned_nothing_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "owner_n_ubatch == 0 ||", "", within=REPLAN_LOCKED_SIG))


def test_mutant_replan_not_republishing_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, PUBLISH_CALL, "", within=REPLAN_SIG))


def test_mutant_replan_publishing_only_when_both_stored_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, PUBLISH_CALL, "if (!planned) { return false; } " + PUBLISH_CALL, within=REPLAN_SIG))


def test_mutant_replan_publishing_only_what_it_stored_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, PUBLISH_CALL, "if (stored) { " + PUBLISH_CALL + " }", within=REPLAN_SIG))


def test_mutant_replan_helper_reporting_no_store_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "*stored = q8_stored;", "*stored = f16_stored;", within=REPLAN_LOCKED_SIG))


def test_mutant_replan_recording_the_context_before_the_rejection_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) { "
              "return false; } if (!g_planned_load_terms.owners.set_context_n_ubatch(device_id, owner, context, "
              "n_ubatch)) { return false; }",
              "if (!g_planned_load_terms.owners.set_context_n_ubatch(device_id, owner, context, n_ubatch)) { "
              "return false; } if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) "
              "{ return false; }", within=REPLAN_SIG))


def test_mutant_replan_ignoring_the_owners_rejection_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) { "
              "return false; }", "", within=REPLAN_SIG))


def test_mutant_replan_refusing_every_owner_on_an_invalid_device_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) {",
              "if (planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr) || "
              "g_planned_dense_scratch_invalid[device_id][0].load(std::memory_order_acquire)) {", within=REPLAN_SIG))


def test_mutant_set_context_keeping_its_larger_value_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        CACHE, _once(TABLE, "c->contexts[i] = planned_context_n_ubatch{ context, n_ubatch };",
                     "if (n_ubatch > c->contexts[i].n_ubatch) { c->contexts[i] = planned_context_n_ubatch{ context, "
                     "n_ubatch }; }", within=SET_CTX_SIG), SYCL)


def test_mutant_set_context_overwriting_another_context_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        CACHE, _once(TABLE, "if (i < 0) { i = context_index(*c, 0); }", "if (i < 0) { i = 0; }", within=SET_CTX_SIG),
        SYCL)


def test_mutant_planned_n_ubatch_with_the_load_as_a_floor_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        CACHE, _once(TABLE, "size_t out = 0;",
                     "size_t out = c->values[static_cast<int>(planned_load_term::DENSE_SCRATCH_LOAD_N_UBATCH)];",
                     within=PLANNED_NUB_SIG), SYCL)


def test_mutant_replan_latching_the_owners_value_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        _once(CACHE, "const size_t planned_n_ubatch = g_planned_load_terms.owners.planned_n_ubatch(device_id, owner);",
              "const size_t planned_n_ubatch = owner_n_ubatch > g_planned_load_terms.owners.planned_n_ubatch("
              "device_id, owner) ? owner_n_ubatch : g_planned_load_terms.owners.planned_n_ubatch(device_id, owner);",
              within=REPLAN_LOCKED_SIG), TABLE, SYCL)


def test_mutant_drop_context_keeping_the_entry_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        CACHE, _once(TABLE, "c.contexts[i] = planned_context_n_ubatch{};", "", within=DROP_CTX_SIG), SYCL)


def test_mutant_release_not_re_planning_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        _once(CACHE, "(void) planned_dense_scratch_replan_locked(device_id, owner, &stored);", "",
              within=RELEASE_SIG), TABLE, SYCL)


def test_mutant_release_looking_up_the_cache_under_the_leaf_mutex_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        _once(CACHE, LOCK, LOCK + " (void) get_unified_cache_for_device(device_id);", within=RELEASE_SIG), TABLE, SYCL)


def test_mutant_release_not_republishing_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        _once(CACHE, PUBLISH_CALL, "", within=RELEASE_SIG), TABLE, SYCL)


def test_mutant_release_publishing_only_what_it_stored_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        _once(CACHE, PUBLISH_CALL, "if (stored) { " + PUBLISH_CALL + " }", within=RELEASE_SIG), TABLE, SYCL)


def test_mutant_destructor_keeping_the_contexts_entry_fails():
    assert not claim_owner_plans_at_its_live_contexts_largest(
        CACHE, TABLE, _once(SYCL, "(void) ggml_sycl::unified_cache_release_planned_dense_scratch_context(device, "
                                  "planned_scratch_owner);", "", within=DTOR_SIG))


def test_mutant_q8_setter_not_recording_the_load_n_ubatch_fails():
    assert not claim_q8_setter_is_the_owner_store(
        _once(CACHE, "&planned, replaced) && " + LOAD_N_UBATCH_SET, "&planned, replaced);", within=Q8_SET_SIG))


def test_mutant_f16_setter_not_recording_the_load_n_ubatch_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "{ planned_load_term::DENSE_SCRATCH_LOAD_N_UBATCH, n_ubatch },", "", within=F16_SET_SIG))


def test_mutant_f16_setter_not_storing_its_inputs_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, F16_INPUTS_SET + " &&", "", within=F16_SET_SIG))


def test_mutant_f16_setter_dropping_the_pair_inputs_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "terms[6 + 2 * i] = { planned_load_term_dequant_f16_pair_weight[i], "
              "inputs.pairs.pair[i].weight_bytes };",
              "terms[6 + 2 * i] = { planned_load_term_dequant_f16_pair_weight[i], 0 };", within=F16_SET_SIG))


def test_mutant_f16_setter_storing_its_every_n_ubatch_inputs_as_the_figures_fails():
    # The setter this one replaced: it stored the every-n_ubatch inputs while the plan readers derived pair figures.
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "planned_dequant_f16_scratch_store_locked(device_id, owner, weights, per_token,",
              "planned_dequant_f16_scratch_store_locked(device_id, owner, max_weight_bytes, src1_bytes_per_token,",
              within=F16_SET_SIG))


def test_mutant_f16_setter_reading_the_cache_admission_fails():
    assert not claim_f16_setter_is_the_owner_store(
        _once(CACHE, "bool planned = false;",
              "bool planned = false; (void) get_unified_cache_for_device(device_id);", within=F16_SET_SIG))


def test_mutant_replan_sizing_the_f16_figures_as_stored_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "zone_dequant_f16_planned_for_owner(inputs, g_planned_load_terms.admission[device_id],",
              "*weight_bytes = inputs.weight_bytes; *src1_bytes_per_token = inputs.src1_bytes_per_token; "
              "(void) (inputs, g_planned_load_terms.admission[device_id],", within=FIGURES_LOCKED_SIG))


def test_mutant_replan_deriving_the_f16_figures_at_another_n_ubatch_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "planned_dequant_f16_figures_locked(device_id, owner, next_n_ubatch,",
              "planned_dequant_f16_figures_locked(device_id, owner, static_cast<uint32_t>(owner_n_ubatch),",
              within=REPLAN_LOCKED_SIG))


def test_mutant_f16_figures_from_the_cache_admission_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "zone_dequant_f16_planned_for_owner(inputs, g_planned_load_terms.admission[device_id],",
              "zone_dequant_f16_planned_for_owner(inputs, get_unified_cache_for_device(device_id)->"
              "onednn_pp_admission(),", within=FIGURES_LOCKED_SIG))


def test_mutant_f16_figures_ignoring_the_move_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "g_planned_load_terms.moves[device_id], owners.context_live",
              "zone_onednn_pp_admission_moves{}, owners.context_live", within=FIGURES_LOCKED_SIG))


def test_mutant_f16_figures_planning_every_owner_as_live_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "owners.context_live(device_id, owner), n_ubatch,", "true, n_ubatch,",
              within=FIGURES_LOCKED_SIG))


def test_mutant_replan_looking_up_the_cache_under_the_leaf_mutex_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, LOCK, LOCK + " (void) get_unified_cache_for_device(device_id);", within=REPLAN_SIG))


def test_mutant_snapshot_without_the_context_count_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_CONTEXTS, "", within=SNAPSHOT_SIG))


def test_mutant_readers_counting_one_context_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_CONTEXTS, "inputs.contexts = 1;", within=SNAPSHOT_SIG))


def test_mutant_snapshot_counting_the_devices_contexts_for_each_model_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_CONTEXTS, "inputs.contexts = planned_scratch_totals_locked(device_id).contexts;",
              within=SNAPSHOT_SIG))


def test_mutant_fit_search_giving_one_model_the_whole_room_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "zone_saturating_add(other, snapshot.others_bytes), zone_bytes, n_ubatch",
              "other, zone_bytes, n_ubatch", within=FIT_SIG))


def test_mutant_fit_leaving_the_other_models_bytes_out_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, FIT_ADDS_THE_OTHERS, "", within=FIT_SIG))


def test_mutant_snapshot_with_the_other_models_at_one_context_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_OTHERS[-1], "snapshot.others_bytes = planned_dense_scratch_owner_plan_locked(device_id, "
              "*model).bytes();", within=SNAPSHOT_SIG))


def test_mutant_snapshot_dropping_the_f16_inputs_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_F16, "", within=SNAPSHOT_SIG))


def test_mutant_snapshot_inputs_from_a_rejected_owner_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "if (!f16) {", "{", within=SNAPSHOT_SIG))


def test_mutant_snapshot_past_the_model_slots_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "|| snapshot.count >= planned_load_terms::slot_count", "", within=SNAPSHOT_SIG))


def test_mutant_snapshot_merging_the_pairs_slot_by_slot_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_F16,
              SNAPSHOT_F16 + " snapshot.count = 1; snapshot.models[0].f16.pairs.pair[0].weight_bytes = "
              "owners.merged_accepted(device_id, planned_load_term::DEQUANT_F16_PAIR_0_WEIGHT_BYTES, "
              "planned_load_term::DEQUANT_F16_REJECTED);", within=SNAPSHOT_SIG))


def test_mutant_snapshot_adding_the_owners_pairs_together_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, SNAPSHOT_F16,
              SNAPSHOT_F16 + " for (const zone_dequant_f16_pair & pair : inputs.f16.pairs.pair) { "
              "zone_dequant_f16_pairs_add(snapshot.models[0].f16.pairs, pair.weight_bytes, "
              "pair.src1_bytes_per_token); } snapshot.count = 1;", within=SNAPSHOT_SIG))


def test_mutant_room_planning_one_owner_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "snapshot.models, snapshot.count, snapshot.admission, n_ubatch,",
              "snapshot.models, 1, snapshot.admission, n_ubatch,", within=BYTES_AT_FOR_SIG))


def test_mutant_fit_search_planning_one_owner_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "snapshot.models, snapshot.count, snapshot.admission, zone_saturating_add(",
              "snapshot.models, 1, snapshot.admission, zone_saturating_add(", within=FIT_SIG))


def test_mutant_figures_reading_one_pair_slot_fails():
    assert not claim_replan_rederives_the_owners_own_inputs(
        _once(CACHE, "for (int i = 0; i < planned_load_term_dequant_f16_pair_count; ++i) {",
              "for (int i = 0; i < 1; ++i) {", within=INPUTS_LOCKED_SIG))


def test_mutant_snapshot_reading_the_owners_figures_for_the_inputs_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "planned_dequant_f16_inputs_locked(device_id, owner, &inputs.f16)",
              "owners.get(device_id, owner, planned_load_term::DEQUANT_F16_WEIGHT_BYTES, &inputs.f16.weight_bytes)",
              within=SNAPSHOT_SIG))


def test_mutant_snapshot_outside_the_leaf_mutex_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(_once(CACHE, LOCK, "", within=SNAPSHOT_SIG))


def test_mutant_snapshot_reading_the_cache_admission_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "snapshot.admission = g_planned_load_terms.admission[device_id];",
              "snapshot.admission = get_unified_cache_for_device(device_id)->onednn_pp_admission();",
              within=SNAPSHOT_SIG))


def test_mutant_fit_taking_a_second_snapshot_fails():
    assert not claim_readers_take_one_snapshot_under_the_leaf(
        _once(CACHE, "unified_cache * cache = get_unified_cache_for_device(device_id);",
              "unified_cache * cache = get_unified_cache_for_device(device_id); (void) "
              "planned_dense_scratch_snapshot_of(device_id);", within=FIT_SIG))


def test_mutant_retired_input_atomic_back_fails():
    assert not claim_dense_plan_is_published_from_the_merge(
        _once(CACHE, "static void planned_dense_scratch_publish_locked(int device_id) {",
              "static std::atomic<size_t> g_planned_dequant_f16_pair_weight_bytes_max[GGML_SYCL_MAX_DEVICES]; "
              "static void planned_dense_scratch_publish_locked(int device_id) {"))


def test_mutant_zone_sizing_moving_after_the_runtime_read_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(_once(CACHE, MOVE_IN_ENSURE, "", within=ENSURE_SIG),
              "size_t planned_runtime_scratch = 0;", MOVE_IN_ENSURE + " size_t planned_runtime_scratch = 0;",
              within=ENSURE_SIG))


def test_mutant_zone_sizing_without_the_settle_guard_fails():
    assert not claim_zone_sizing_moves_the_admission_first(_once(CACHE, SETTLE_GUARD, "", within=ENSURE_SIG))


def test_mutant_zone_sizing_reading_the_stored_plan_for_the_move_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, MOVE_IN_ENSURE,
              "const size_t admission_move = planned_dense_scratch_admission_move(dev_id, onednn_pp_admission());",
              within=ENSURE_SIG))


def test_mutant_zone_sizing_moving_a_give_back_as_a_rebuild_fails():
    # A give-back keeps a zone too small for the live pair as built and stores nothing; moved as a sizing that may
    # rebuild, it would admit the live pair over a zone nobody builds.
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, MOVE_INPUT_GIVE_BACK, "next_inputs.give_back = false;", within=ENSURE_SIG))


def test_mutant_zone_sizing_swapping_the_two_zone_sizes_fails():
    # The zone's capacity now and the zone the reserve is asked for are both sizes; swapped, the move would plan a
    # kept zone over the size asked for and a rebuild over the zone it replaces.
    swapped = _once(_once(CACHE, MOVE_INPUT_CAPACITY, "next_inputs.capacity_bytes = onednn_zone;", within=ENSURE_SIG),
                    MOVE_INPUT_ZONE, "next_inputs.planned_zone_bytes = zone_capacity(vram_zone_id::ONEDNN);",
                    within=ENSURE_SIG)
    assert not claim_zone_sizing_moves_the_admission_first(swapped)


def test_mutant_zone_sizing_without_the_zone_floor_witness_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, ZONE_FLOOR_WITNESS + '"the planned ONEDNN zone is below the live plan\'s pair");', "",
              within=ENSURE_SIG))


def test_mutant_zone_plan_written_outside_a_move_fails():
    # The pair-bound accessor reads the stored plan; one that also stored a plan would move the admission with no
    # move open and no settle after.
    read = "const zone_onednn_pp_admission admission = cache->onednn_pp_admission();"
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, read, read + " cache->onednn_zone_plan_store(zone_onednn_plan{});", within=PAIR_BOUND_SIG))


# A helper the settle calls with the leaf held that looked up a cache would take g_cache_rw_mutex under the leaf, the
# order the cache's own sizing takes the other way round.
LEAF_CACHE_READ = "(void) get_existing_unified_cache_for_device(0);"


def test_mutant_owner_bytes_reading_a_cache_under_the_leaf_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, OWNER_BYTES_SIG + " {", OWNER_BYTES_SIG + " { " + LEAF_CACHE_READ))


def test_mutant_publish_reading_a_cache_under_the_leaf_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, PUBLISH_SIG + " {", PUBLISH_SIG + " { " + LEAF_CACHE_READ))


def test_mutant_dense_publish_reading_a_cache_under_the_leaf_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, DENSE_PUBLISH_SIG + " {", DENSE_PUBLISH_SIG + " { " + LEAF_CACHE_READ))


def test_mutant_terms_restore_without_the_move_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "const size_t move = planned_dense_scratch_admission_move(device, "
              "cache->onednn_pp_admission_with(onednn_zone_plan));",
              "const size_t move = zone_onednn_pp_admission_moves::slots;", within=TERMS_RESTORE_SIG))


def test_mutant_record_restore_without_the_settle_fails():
    assert not claim_zone_sizing_moves_the_admission_first(_once(CACHE, RESTORE_SETTLE, "", within=RECORD_RESTORE_SIG))


def test_mutant_move_looking_up_the_cache_under_the_leaf_mutex_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, LOCK, LOCK + " (void) get_unified_cache_for_device(device_id);", within=MOVE_SIG))


def test_mutant_move_not_re_planning_fails():
    assert not claim_zone_sizing_moves_the_admission_first(_once(CACHE, REPLAN_DEVICE_CALL, "", within=MOVE_SIG))


def test_mutant_settle_leaving_the_move_open_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "zone_onednn_pp_admission_moves_close(g_planned_load_terms.moves[device_id], move);", "",
              within=SETTLE_SIG))


def test_mutant_settle_closing_every_open_move_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "zone_onednn_pp_admission_moves_close(g_planned_load_terms.moves[device_id], move);",
              "g_planned_load_terms.moves[device_id] = zone_onednn_pp_admission_moves{};", within=SETTLE_SIG))


def test_mutant_move_writing_one_shared_slot_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "const size_t move = zone_onednn_pp_admission_moves_open(g_planned_load_terms.moves[device_id], "
              "next);", "g_planned_load_terms.moves[device_id].next[0] = next; "
              "g_planned_load_terms.moves[device_id].open[0] = true; const size_t move = 0;", within=MOVE_SIG))


def test_mutant_guard_settling_a_move_it_did_not_open_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, GUARD_SETTLE, GUARD_SETTLE.replace("(device_id, move,", "(device_id, 0,"),
              within=SETTLE_GUARD_SIG))


def test_mutant_restore_settling_a_move_it_did_not_open_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, RESTORE_SETTLE,
              RESTORE_SETTLE.replace("(device, move,", "(device, zone_onednn_pp_admission_moves::slots,"),
              within=RECORD_RESTORE_SIG))


def test_mutant_restore_settle_warning_as_a_zone_sizing_fails():
    # The wording before the cause: a restore's rise reported as one that came after a RUNTIME zone was sized, when a
    # restore sizes none.
    assert not claim_restore_settle_warns_that_no_runtime_zone_was_sized(
        _once(CACHE, '"%.1f MB to %.1f MB; a restore sizes no RUNTIME zone for it\\n"',
              '"%.1f MB to %.1f MB after the RUNTIME zone was sized\\n"', within=SETTLE_SIG))


def test_mutant_sizing_settle_warning_as_a_restore_fails():
    assert not claim_sizing_settle_warns_of_a_rise_after_the_runtime_zone(
        _once(CACHE, '"%.1f MB after the RUNTIME zone was sized\\n"',
              '"%.1f MB; a restore sizes no RUNTIME zone for it\\n"', within=SETTLE_SIG))


def test_mutant_guard_settling_as_a_restore_fails():
    assert not claim_sizing_settle_warns_of_a_rise_after_the_runtime_zone(
        _once(CACHE, GUARD_SETTLE, GUARD_SETTLE.replace("::ZONE_SIZING", "::ZONE_PLAN_RESTORE"),
              within=SETTLE_GUARD_SIG))


def test_mutant_restore_settling_as_a_zone_sizing_fails():
    assert not claim_restore_settle_warns_that_no_runtime_zone_was_sized(
        _once(CACHE, RESTORE_SETTLE, RESTORE_SETTLE.replace("::ZONE_PLAN_RESTORE", "::ZONE_SIZING"),
              within=RECORD_RESTORE_SIG))


def test_mutant_settle_cause_with_a_third_value_fails():
    # A third cause would take the else branch and be told a restore put the zone plan back.
    assert not claim_restore_settle_warns_that_no_runtime_zone_was_sized(
        _once(CACHE, "ZONE_PLAN_RESTORE, };", "ZONE_PLAN_RESTORE, CACHE_CONSTRUCTION, };"))


def test_mutant_settle_warning_on_a_context_less_owner_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "if (owners.context_live(device_id, owner) && after > before[owner.slot]) {",
              "if (after > before[owner.slot]) {", within=SETTLE_SIG))


def test_mutant_a_third_writer_of_the_table_admission_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "*stored = false;", "*stored = false; g_planned_load_terms.moves[device_id] = {};",
              within=REPLAN_LOCKED_SIG))


def test_mutant_settle_writing_the_admission_whatever_its_generation_fails():
    # Last writer wins: a settle that read the zone before a later sizing would replace that sizing's admission.
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "(void) zone_onednn_pp_admission_settle(g_planned_load_terms.admission[device_id], "
              "g_planned_load_terms.admission_generation[device_id], stored);",
              "g_planned_load_terms.admission[device_id] = stored.admission;", within=SETTLE_SIG))


def test_mutant_guard_reading_the_admission_and_its_generation_apart_fails():
    # Two reads: a sizing between them pairs an older admission with a newer generation, which no later settle replaces.
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "cache.onednn_pp_admission_stamped()",
              "zone_onednn_pp_admission_stamped{ cache.onednn_pp_admission(), "
              "cache.onednn_pp_admission_stamped().generation }", within=SETTLE_GUARD_SIG))


def test_mutant_device_replan_re_planning_a_rejected_owner_fails():
    assert not claim_zone_sizing_moves_the_admission_first(
        _once(CACHE, "if (!planned_dense_scratch_owner_rejected_locked(device_id, owner, nullptr, nullptr)) { "
              "(void) planned_dense_scratch_replan_locked(device_id, owner, &stored); }",
              "(void) planned_dense_scratch_replan_locked(device_id, owner, &stored);", within=REPLAN_DEVICE_SIG))


def test_mutant_merge_helper_back_fails():
    assert not claim_no_device_global_merge_remains(
        SYCL, CACHE, CACHE_H, ZONE + "\nsize_t zone_dense_scratch_merge_input(size_t prev, size_t next, "
        "bool other_model_live) { return other_model_live && prev > next ? prev : next; }\n", ZONE_H)


def test_mutant_context_census_back_fails():
    assert not claim_no_device_global_merge_remains(
        SYCL + "\nstatic bool ggml_sycl_other_backend_context_live(int device, "
        "const ggml_backend_sycl_context * self);\n",
        CACHE, CACHE_H, ZONE, ZONE_H)


def test_mutant_load_plan_without_an_owner_fails():
    assert not claim_load_plan_is_keyed_by_the_open_load(
        _once(SYCL, "owned ? ggml_sycl_plan_load_dense_scratch(ctx->device, plan_owner,",
              "owned ? ggml_sycl_plan_load_dense_scratch(ctx->device, ggml_sycl::lifecycle::SlotToken{ 0, 1 },"))


def test_mutant_dense_helper_ignores_its_owner_fails():
    assert not claim_load_plan_is_keyed_by_the_open_load(
        _once(SYCL, "ggml_sycl::unified_cache_set_planned_mmq_src1_scratch(device, owner,",
              "ggml_sycl::unified_cache_set_planned_mmq_src1_scratch(device, ggml_sycl::lifecycle::SlotToken{ 0, 1 },"))


def test_mutant_load_plan_taking_a_second_lease_fails():
    assert not claim_load_plan_is_keyed_by_the_open_load(
        _once(SYCL, "const ggml_sycl::lifecycle::SlotToken plan_owner = g_sycl_plan_load_effect_owner;",
              "const ggml_sycl::lifecycle::SlotToken plan_owner = ggml_sycl::lifecycle::global_registry()."
              "acquire_load_effect({ g_sycl_plan_load_effect_txn }).owner.owner;"))


def test_mutant_stage_scope_not_restoring_the_owner_fails():
    assert not claim_load_plan_is_keyed_by_the_open_load(
        _once(SYCL, "g_sycl_plan_load_effect_owner = previous_owner; }", "}", within=STAGE_SIG))


def test_mutant_stage_scope_passing_another_owner_fails():
    assert not claim_load_plan_is_keyed_by_the_open_load(
        _once(SYCL, "} authority{ effect.owner.load.value, effect.owner.owner };",
              "} authority{ effect.owner.load.value, ggml_sycl::lifecycle::SlotToken{} };", within=STAGE_SIG))


def test_mutant_txn_replanning_another_owner_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "unified_cache_replan_planned_dense_scratch(ctx->device, current_token.owner,",
              "unified_cache_replan_planned_dense_scratch(ctx->device, ggml_sycl::lifecycle::SlotToken{ 0, 1 },"))


def test_mutant_txn_replanning_another_context_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "current_token.owner, ctx->planned_scratch_owner, next_kv_info.n_ubatch, &model_n_ubatch);",
              "current_token.owner, 1, next_kv_info.n_ubatch, &model_n_ubatch);", within=TXN_SIG))


def test_mutant_replan_line_printing_the_published_value_as_the_plan_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "(unsigned long long) current_token.owner.generation, (unsigned) model_n_ubatch,",
              "(unsigned long long) current_token.owner.generation, (unsigned) next_kv_info.n_ubatch,",
              within=TXN_SIG))


def test_mutant_txn_fitting_another_owner_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "&zone_capacity, &largest_ub, current_token.owner)",
              "&zone_capacity, &largest_ub, ggml_sycl::lifecycle::SlotToken{})", within=TXN_SIG))


def test_mutant_guard_not_giving_the_hold_back_to_its_owner_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "if (prev_owner != owner) {", "if (false) {", within=GUARD_SIG))


def test_mutant_guard_restoring_the_sum_as_its_own_part_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "prev_part = ggml_sycl::unified_cache_get_planned_scratch_hold_part(device, owner);",
              "prev_part = ggml_sycl::unified_cache_get_planned_scratch_hold(device);", within=GUARD_SIG))


def test_mutant_publish_storing_the_owner_count_after_a_figure_fails():
    store = "g_planned_dense_scratch_owners[device_id].store(n_owners, std::memory_order_release);"
    last = "g_planned_dense_scratch_invalid[device_id][1].store(!f16_valid, std::memory_order_release);"
    moved = _once(_once(CACHE, store, "", within=DENSE_PUBLISH_SIG), last, last + " " + store, within=DENSE_PUBLISH_SIG)
    assert not claim_a_context_draw_reads_the_owner_count_last(moved)


def test_the_announced_set_is_one_figure():
    assert claim_the_announced_set_is_one_figure(CACHE)


def test_mutant_a_rung_not_told_of_the_announced_draft_fails():
    assert not claim_the_announced_set_is_one_figure(
        _once(CACHE, "const size_t announced = planned_announced_draft_scratch(device_id);",
              "const size_t announced = 0;", within=HOLD_OF_OTHERS_SIG))


def test_mutant_reading_the_announced_set_under_its_lock_fails():
    read = "const size_t announced = planned_announced_draft_scratch(device_id);"
    lock = "std::lock_guard<std::mutex> lock(g_planned_load_terms.mutex);"
    assert not claim_the_announced_set_is_one_figure(
        _once(_once(CACHE, read, "", within=HOLD_OF_OTHERS_SIG), lock, lock + " " + read, within=HOLD_OF_OTHERS_SIG))


def test_mutant_publish_storing_one_byte_figure_before_the_owner_count_fails():
    src0 = "g_planned_dequant_f16_src0_bytes[device_id].store(f16_valid ? src0_bytes : 0, std::memory_order_release);"
    first = "g_planned_dense_scratch_owners[device_id].store(n_owners, std::memory_order_release);"
    moved = _once(_once(CACHE, src0, "", within=DENSE_PUBLISH_SIG), first, src0 + " " + first, within=DENSE_PUBLISH_SIG)
    assert not claim_a_context_draw_reads_the_owner_count_last(moved)


def test_mutant_draw_loading_the_byte_figures_after_the_owner_count_fails():
    figures = ("plan.q8_bytes = unified_cache_get_planned_mmq_src1_scratch_bytes(device_id); "
               "plan.f16_src0_bytes = unified_cache_get_planned_dequant_f16_buffer_bytes(device_id, false); "
               "plan.f16_src1_bytes = unified_cache_get_planned_dequant_f16_buffer_bytes(device_id, true);")
    end = "planned_dense_scratch_owner_plan_locked(device_id, owner); } } "
    moved = _once(_once(CACHE, figures, "", within=CONTEXT_PLAN_SIG), end, end + figures + " ",
                  within=CONTEXT_PLAN_SIG)
    assert not claim_a_context_draw_reads_the_owner_count_last(moved)


def test_mutant_publish_without_the_announced_hold_fails():
    assert not claim_the_publish_holds_an_announced_drafts_set(
        _once(SYCL, "ggml_sycl::unified_cache_hold_announced_draft_scratch(ctx->device);", "", within=TXN_SIG))


def test_mutant_the_publish_reading_the_figure_again_before_its_store_fails():
    store = "{ std::lock_guard<std::mutex> lock(state.mutex);"
    moved = _once(_once(CACHE, REREAD, "", within=ANNOUNCED_HOLD_SIG), store, REREAD + " " + store,
                  within=ANNOUNCED_HOLD_SIG)
    assert not claim_the_withdrawal_retires_the_owner_before_it_drops_the_part(moved)


def test_mutant_the_withdrawal_retiring_the_owner_after_it_drops_the_part_fails():
    retire, drop = "++announcement.terms_generation;", "state.parts.erase(k_announced_hold_id);"
    moved = _once(_once(CACHE, retire, "", within=RETRACT_SIG), drop, drop + " " + retire, within=RETRACT_SIG)
    assert not claim_the_withdrawal_retires_the_owner_before_it_drops_the_part(moved)


def test_mutant_guard_re_planning_an_earlier_n_ubatch_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "ggml_sycl::unified_cache_set_planned_scratch_hold(device, prev_part, owner);",
              "(void) ggml_sycl::unified_cache_replan_planned_dense_scratch(device, ggml_sycl::lifecycle::SlotToken{}, "
              "owner, 512, nullptr); ggml_sycl::unified_cache_set_planned_scratch_hold(device, prev_part, owner);",
              within=GUARD_SIG))


def test_a_transaction_pauses_its_own_models_unopened_contexts():
    assert claim_a_transaction_pauses_its_own_models_unopened_contexts(SYCL, CACHE)


def test_mutant_guard_pausing_no_model_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        _once(SYCL, "model(published),", "model(),", within=GUARD_SIG), CACHE)


def test_mutant_guard_that_never_ends_its_pause_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        _once(SYCL, "ggml_sycl::unified_cache_pause_planned_unopened_hold(device, model, false);", "",
              within=GUARD_SIG), CACHE)


def test_mutant_guard_ending_its_pause_only_on_a_rollback_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        _once(SYCL, "~ggml_sycl_dense_scratch_txn_guard() { if (active) {",
              "~ggml_sycl_dense_scratch_txn_guard() { if (active && !committed) {", within=GUARD_SIG), CACHE)


def test_mutant_a_pause_dropping_every_models_hold_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        SYCL, _once(CACHE, "return g_planned_load_terms.owners.unopened_paused(device_id, owner);",
                    "return true;", within=UNOPENED_PUBLISH_SIG))


def test_mutant_a_publish_forgetting_the_unopened_contexts_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        SYCL, _once(CACHE, "planned_unopened_scratch_publish_locked(device_id);", "", within=PUBLISH_SIG))


def test_mutant_a_pause_that_republishes_nothing_fails():
    assert not claim_a_transaction_pauses_its_own_models_unopened_contexts(
        SYCL, _once(CACHE, "planned_unopened_scratch_publish_locked(device_id);", "", within=UNOPENED_PAUSE_SIG))


def test_mutant_a_second_replan_site_fails():
    assert not claim_runtime_txn_replans_the_published_models_own_plan(
        _once(SYCL, "static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
              "const ggml_sycl_tensor_inventory * inventory) {",
              "static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
              "const ggml_sycl_tensor_inventory * inventory) { (void) ggml_sycl::unified_cache_replan_planned_dense_"
              "scratch(ctx->device, ggml_sycl::lifecycle::SlotToken{}, 1, 512, nullptr);"))


def test_mutant_txn_without_the_rejected_owner_refusal_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, "if (ggml_sycl_dense_scratch_owner_refused(ctx->device, current_token.owner, probe_mode)) { "
              "return refuse(\"a dense scratch figure of this model overflowed its sizing\"); }", "",
              within=TXN_SIG), CACHE)


def test_mutant_txn_discarding_the_replan_result_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, "if (!replanned && ggml_sycl_dense_scratch_owner_refused(ctx->device, current_token.owner, "
              "probe_mode)) {", "if (false) {", within=TXN_SIG), CACHE)


def test_mutant_refusal_helper_silent_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, "GGML_LOG_LEVEL_WARN,", "GGML_LOG_LEVEL_DEBUG,", within=REFUSED_SIG), CACHE)


def test_mutant_refusal_probe_logging_at_warn_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, LEVEL_BY_PROBE, "ggml_log_internal(GGML_LOG_LEVEL_WARN,", within=REFUSED_SIG), CACHE)


def test_mutant_refusal_real_transaction_logging_at_info_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, LEVEL_BY_PROBE, "ggml_log_internal(probe_mode ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,",
              within=REFUSED_SIG), CACHE)


def test_mutant_refusal_probe_branch_returning_false_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        _once(SYCL, "(unsigned long long) owner.generation, device); return true;",
              "(unsigned long long) owner.generation, device); return !probe_mode;", within=REFUSED_SIG), CACHE)


def test_mutant_txn_without_the_context_room_refusal_fails():
    assert not claim_context_without_room_is_refused_by_name(
        _once(SYCL, "if (ggml_sycl_dense_scratch_context_refused(ctx->device, current_token.owner, "
              "ctx->planned_scratch_owner, probe_mode)) {", "if (false) {", within=TXN_SIG), CACHE, TABLE)


def test_mutant_context_room_helper_silent_fails():
    assert not claim_context_without_room_is_refused_by_name(
        _once(SYCL, "GGML_LOG_LEVEL_WARN,", "GGML_LOG_LEVEL_DEBUG,", within=CTX_REFUSED_SIG), CACHE, TABLE)


def test_mutant_context_room_probe_logging_at_warn_fails():
    assert not claim_context_without_room_is_refused_by_name(
        _once(SYCL, LEVEL_BY_PROBE, "ggml_log_internal(GGML_LOG_LEVEL_WARN,", within=CTX_REFUSED_SIG), CACHE, TABLE)


def test_mutant_context_room_real_transaction_logging_at_info_fails():
    assert not claim_context_without_room_is_refused_by_name(
        _once(SYCL, LEVEL_BY_PROBE, "ggml_log_internal(probe_mode ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO,",
              within=CTX_REFUSED_SIG), CACHE, TABLE)


def test_mutant_context_room_probe_branch_returning_false_fails():
    assert not claim_context_without_room_is_refused_by_name(
        _once(SYCL, "(unsigned long long) context); return true;", "(unsigned long long) context); return !probe_mode;",
              within=CTX_REFUSED_SIG), CACHE, TABLE)


def test_mutant_context_room_ignoring_a_free_entry_fails():
    assert not claim_context_without_room_is_refused_by_name(
        SYCL, CACHE, _once(TABLE, " || context_index(*c, 0) >= 0));", "));", within=ROOM_T_SIG))


def test_mutant_q8_claim_reading_the_f16_half_fails():
    assert not claim_readers_ask_for_their_own_half(
        _once(SYCL, "plan.q8_bytes / mb, (unsigned) plan.q8_n_ubatch",
              "plan.q8_bytes / mb, (unsigned) plan.f16_n_ubatch", within=DENSE_CLAIM_SIG))


def test_mutant_q8_ensure_reading_the_f16_half_fails():
    assert not claim_readers_ask_for_their_own_half(
        _once(SYCL, "(unsigned) plan.q8_n_ubatch,", "(unsigned) plan.f16_n_ubatch,", within=Q8_ENSURE_SIG))


def test_mutant_f16_ensure_reading_the_q8_half_fails():
    assert not claim_readers_ask_for_their_own_half(
        _once(SYCL, "(unsigned) plan.f16_n_ubatch,", "(unsigned) plan.q8_n_ubatch,", within=F16_ENSURE_SIG))


def test_mutant_owner_query_reading_only_the_q8_flag_fails():
    assert not claim_rejected_owner_is_refused_by_name(
        SYCL, _once(CACHE, "planned_load_term::DEQUANT_F16_REJECTED, &f16);",
                    "planned_load_term::MMQ_SRC1_REJECTED, &f16);", within=REJECTED_LOCKED_SIG))


def test_mutant_contract_without_the_row_fails():
    assert not claim_decision_is_recorded(CONTRACT.replace("llama.cpp-45qo", "llama.cpp-XXXX"), AUDIT)


def test_mutant_audit_without_the_ticket_fails():
    assert not claim_decision_is_recorded(CONTRACT, AUDIT.replace("llama.cpp-45qo", "llama.cpp-XXXX"))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

#!/usr/bin/env python3
# llama.cpp-glkg: pins the ordering/agreement/wiring fixes for the host-zone
# capacity bug (host zones configured lazily at S1-PRELOAD, 80+ seconds after
# weight loading already consumed the pinned pool's budget through the
# pre-zone runtime fallback -- see the task for the full trace). Each check
# below documents its own RED (git-archive extract of master 7b03ea03f, the
# commit this task branched from) and GREEN (this branch) state; run with
# --root <dir> to point at an extracted tree instead of this checkout.
#
# llama.cpp-jed8: the A-family checks pin the 8c8a0afae shape, not the
# 528397d03 candidate this gate was first written against. 528397d03 put the
# eager configure call inside the exported ggml_backend_sycl_set_tensor_inventory
# body, under g_tensor_inventory_mutex. 8c8a0afae moved it: the exported setter
# delegates to a private ggml_sycl_set_tensor_inventory_impl that finalizes the
# plan and captures the candidate snapshot UNDER the inventory lock, and the
# guarded ggml_backend_sycl_stage_load_inventory_plan wrapper provisions that
# retained snapshot OUTSIDE the lock (canonical contract 12.5). A 528397d03
# extract is the positive control for A3 (its setter body carries the call).
#
# The stage now runs in two passes, so that a load refused on any device
# configures no device's host zones: the decide loop captures each device's snapshot (and the
# effects its impl decided) into a late_decision, and the effect loop
# provisions each decision's retained snapshot after the last refusal. The
# A-family anchors name those fields; the shape they pin is unchanged: capture
# before provision, the retained snapshot, and no inventory lock in the stage
# (the effect helpers it calls take the lock themselves).
#
# llama.cpp-16el: check E's anchor moved with the reserve parse (lenient
# parse_env_mb_value -> strict ggml_sycl::detail::parse_host_reserve_mb) and
# E1/E2 pin the strict-parse and warn-and-fall-through behaviour.
#
# --self-test re-evaluates every check against a mutated copy of the text it
# reads and requires the check to flip to RED, so a check whose anchor silently
# stopped matching real code cannot pass vacuously.
import argparse
import re
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", default=None, help="repo root to check (default: this checkout)")
parser.add_argument("--self-test", action="store_true", help="run mutation witnesses proving each check is not vacuous")
args = parser.parse_args()

root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
sycl_cpp = (root / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text()
cache_cpp = (root / "ggml/src/ggml-sycl/unified-cache.cpp").read_text()
cache_hpp = (root / "ggml/src/ggml-sycl/unified-cache.hpp").read_text()
pool_cpp = (root / "ggml/src/ggml-sycl/pinned-pool.cpp").read_text()
plan_cpp = (root / "ggml/src/ggml-sycl/host-zone-plan.cpp").read_text()
env_doc = (root / "docs/backend/sycl-env-vars.md").read_text()


def function_window(source: str, signature_anchor: str, window: int = 12000) -> str:
    """Return the exact function body starting at `signature_anchor`, via
    brace-depth matching from the first '{' after the anchor to its matching
    '}'. `window` is an upper bound only (guards against a malformed/absent
    close), unlike the fixed-size window some other source-contract tests in
    this repo use -- a fixed window risks silently spilling into the NEXT
    function's body when two checked functions sit close together (as
    get_max_size and alloc_buffer do here), which would let one function's
    text satisfy a check meant to scope to a different function.

    Returns "" when the anchor is absent. Every check that asserts the
    ABSENCE of some text inside a window must therefore also require the
    window to be non-empty, or a renamed function would pass it vacuously.
    """
    idx = source.find(signature_anchor)
    if idx < 0:
        return ""
    start = source.find("{", idx)
    if start < 0:
        return ""
    depth = 0
    end = min(len(source), start + window)
    for i in range(start, end):
        c = source[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    return source[start:end]


def statement_window(source: str, statement_anchor: str, window: int = 1400) -> str:
    """Return `window` chars starting AT `statement_anchor` itself.

    Unlike function_window(), the anchor here is not a function signature
    ending in '{' -- it is a mid-function statement, so searching for the
    next '{' after it would skip forward past an unrelated later block.
    """
    idx = source.find(statement_anchor)
    if idx < 0:
        return ""
    return source[idx:idx + window]


# Real code text the checks anchor on (never comments).
# The inventory guard in either guard type, with or without a template argument: the lock is a witnessed_mutex, which
# a test build cannot spell std::mutex, so its guards deduce the type (std::lock_guard lock(m)).
LOCK_RE = re.compile(r"std::(?:lock_guard|unique_lock)(?:<[^<>]*>)?\s+\w+\s*\(\s*g_tensor_inventory_mutex\s*\)\s*;")
# The guard the A1 witness reintroduces, in the spelling the source uses.
LOCK_STMT = "std::lock_guard lock(g_tensor_inventory_mutex);"
# The plan store returns false when the arena's zones cannot hold the plan; the impl branches on it.
PLAN_STORE_CALL = "if (!compute_and_store_plan_for_inventory(ctx, vram_budget, budget_pct)) {"
# The exported setter has no result to give a refusal, so it passes no flag; the stage passes one and fails the load.
# Both pass an effects record the impl fills, for the caller to run once the plan is decided.
IMPL_DELEGATE_CALL = "ggml_sycl_set_tensor_inventory_impl(backend, inventory, nullptr, effects);"
SNAPSHOT_CAPTURE = "ggml_sycl_set_tensor_inventory_impl(backend, inventory, &plan_refused, decision.effects);"
# The retained-candidate overload (the decision's snapshot->plan), not the
# current-plan overload S1-PRELOAD uses.
PROVISION_CALL = "ggml_sycl::ggml_sycl_configure_host_zones_for_plan(cache, decision.device, decision.snapshot->plan);"
CURRENT_PLAN_PROVISION_CALL = "ggml_sycl::ggml_sycl_configure_host_zones_for_plan(cache, device);"
CONFIGURE_TOKEN = "configure_host_zones"

# Every window the checks read, keyed by name. Witness mutants operate on a
# copy of this dict so each check can be re-evaluated against mutated text.
texts = {
    "stage_fn": function_window(
        sycl_cpp,
        "ggml_sycl_lifecycle_result ggml_backend_sycl_stage_load_inventory_plan("
        "const ggml_sycl_tensor_inventory *   inventory,",
        window=30000),
    "impl_fn": function_window(
        sycl_cpp,
        "static std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> ggml_sycl_set_tensor_inventory_impl(",
        window=30000),
    "setter_fn": function_window(
        sycl_cpp,
        "void ggml_backend_sycl_set_tensor_inventory(ggml_backend_t backend, "
        "const ggml_sycl_tensor_inventory * inventory) {"),
    "get_max_size_fn": function_window(
        sycl_cpp,
        "static size_t ggml_backend_sycl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {"),
    "alloc_buffer_fn": function_window(
        sycl_cpp,
        "static ggml_backend_buffer_t ggml_backend_sycl_host_buffer_type_alloc_buffer("
        "ggml_backend_buffer_type_t buft,"),
    "intent_fn": function_window(
        sycl_cpp, "static ggml_sycl::alloc_intent ggml_sycl_host_buft_intent(ggml_sycl_host_buft_kind kind) {"),
    "host_zone_fn": function_window(
        sycl_cpp, "static ggml_sycl::host_zone_id ggml_sycl_host_buft_zone(ggml_sycl_host_buft_kind kind) {"),
    "host_max_size_fn": function_window(
        sycl_cpp,
        "static size_t ggml_sycl_host_buft_max_size(ggml_backend_buffer_type_t buft, int device, "
        "ggml_sycl::host_zone_id zone) {"),
    "host_alloc_fn": function_window(
        sycl_cpp, "static ggml_backend_buffer_t ggml_sycl_host_buft_alloc(ggml_backend_buffer_type_t buft,"),
    "kv_get_max_size_fn": function_window(
        sycl_cpp,
        "static size_t ggml_backend_sycl_kv_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {"),
    "kv_alloc_buffer_fn": function_window(
        sycl_cpp,
        "static ggml_backend_buffer_t ggml_backend_sycl_kv_host_buffer_type_alloc_buffer("
        "ggml_backend_buffer_type_t buft,"),
    "kv_buft_fn": function_window(sycl_cpp, "ggml_backend_buffer_type_t ggml_backend_sycl_kv_host_buffer_type() {"),
    "kv_intent_fn": function_window(sycl_cpp, "static ggml_sycl::alloc_intent ggml_sycl_kv_host_buft_intent() {"),
    "kv_request_fn": function_window(
        sycl_cpp,
        "static ggml_sycl::alloc_request ggml_sycl_kv_host_buft_request(int device, size_t size, uint64_t owner_id) {"),
    "hc_get_max_size_fn": function_window(
        sycl_cpp,
        "static size_t ggml_backend_sycl_host_compute_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {"),
    "hc_alloc_fn": function_window(
        sycl_cpp,
        "static ggml_backend_buffer_t ggml_backend_sycl_host_compute_buffer_alloc(ggml_backend_buffer_type_t buft,",
        window=20000),
    "hc_iface": statement_window(
        sycl_cpp, "static const ggml_backend_buffer_type_i ggml_backend_sycl_host_compute_buffer_type_interface = {",
        window=700),
    "select_zone_fn": function_window(plan_cpp, "host_zone_id select_zone(alloc_role       role,"),
    "populate_zone_sizing_fn": function_window(
        cache_cpp,
        "static void populate_host_zone_sizing(placement_plan &                           plan,",
        window=60000),
    "weight_zone_terms_fn": function_window(
        cache_cpp,
        "host_weight_zone_terms placement_plan_host_weight_zone_terms(const placement_plan & plan) {"),
    "swap_headroom_hold_fn": function_window(cache_cpp, "static void placement_plan_hold_moe_swap_host_headroom("),
    "mmid_replan_fn": function_window(
        cache_cpp, "bool replan_moe_mmid_workspaces_for_runtime(placement_plan & plan,", window=20000),
    "charge_host_weight_fn": function_window(
        cache_hpp, "void charge_host_weight(placement_host_backing backing, size_t bytes) noexcept {"),
    "uncharge_host_weight_fn": function_window(
        cache_hpp, "void uncharge_host_weight(placement_host_backing backing, size_t bytes) noexcept {"),
    # llama.cpp-16el: 3200 chars, not the 1400 default -- the strict-parse
    # switch (four cases, two log lines) sits after the glkg comment block and
    # the default window ended inside it.
    "host_arena_ctor_window": statement_window(
        cache_cpp, "size_t host_mem_budget = g_unified_cache_host_budget;", window=3200),
    "unified_alloc_fn": function_window(
        cache_cpp, "bool unified_alloc(const alloc_request & req_in, alloc_handle * out) {", window=120000),
    "cache_cpp": cache_cpp,
    "pool_cpp": pool_cpp,
    "env_doc": env_doc,
}


# --- A: host zones provisioned eagerly, before create_tensor allocates any
# weight buffer -- not lazily at S1-PRELOAD, which runs after weight loading
# has already gone through the pre-zone runtime-pinned fallback. The eager
# call lives in the guarded stage_load_inventory_plan wrapper (8c8a0afae shape):
# the wrapper captures the candidate snapshot from the private setter impl,
# then provisions that exact retained snapshot, in that order, in the same
# function. On master the call existed only in S1-PRELOAD.
def check_a_eager_in_stage_wrapper(t):
    fn = t["stage_fn"]
    capture_idx = fn.find(SNAPSHOT_CAPTURE)
    provision_idx = fn.find(PROVISION_CALL)
    return (
        capture_idx >= 0
        and provision_idx >= 0
        # positional: provisioning must come AFTER the snapshot is captured
        and provision_idx > capture_idx
        # and it must consume the retained snapshot, never the current plan
        and CURRENT_PLAN_PROVISION_CALL not in fn
    )


def witness_a(t):
    t["stage_fn"] = t["stage_fn"].replace(PROVISION_CALL, "")
    return t


# --- A1: the inventory lock is scoped to the private impl, which finalizes
# the plan under it; the stage wrapper that does the physical provisioning
# never takes it (canonical 12.5: provision the retained plan OUTSIDE the
# lock). Both halves are required -- the impl window must be non-empty and
# hold the lock plus the plan store, so a renamed impl cannot pass the
# absence half vacuously.
def check_a1_lock_scoped_to_impl(t):
    impl = t["impl_fn"]
    stage = t["stage_fn"]
    lock = LOCK_RE.search(impl)
    return (
        impl != ""
        and stage != ""
        and lock is not None
        and PLAN_STORE_CALL in impl
        and lock.start() < impl.find(PLAN_STORE_CALL)
        and LOCK_RE.search(stage) is None
    )


def witness_a1(t):
    # Reintroduce the 528397d03 shape's lock into the provisioning path.
    t["stage_fn"] = t["stage_fn"].replace(PROVISION_CALL, LOCK_STMT + "\n" + PROVISION_CALL)
    return t


# --- A3 (xgr6 invariant): neither setter body -- the exported
# ggml_backend_sycl_set_tensor_inventory nor its private impl -- contains a
# configure_host_zones call. 528397d03 had the eager call inside the exported
# setter, under the lock; that shape is the RED this pins against. Absence
# checks fail closed: both windows must be non-empty and the exported setter
# must actually delegate to the impl.
def check_a3_no_configure_in_setter(t):
    impl = t["impl_fn"]
    setter = t["setter_fn"]
    return (
        impl != ""
        and setter != ""
        and IMPL_DELEGATE_CALL in setter
        and CONFIGURE_TOKEN not in setter
        and CONFIGURE_TOKEN not in impl
    )


def witness_a3(t):
    # The 528397d03 defect: eager provisioning inside the exported setter.
    t["setter_fn"] = t["setter_fn"].replace(
        "(void) " + IMPL_DELEGATE_CALL,
        "(void) " + IMPL_DELEGATE_CALL + "\n    " + CURRENT_PLAN_PROVISION_CALL)
    return t


# --- B: the host bufts' size and alloc share one builder (design 5efe section 7, the C4 part f clauses "The host
# bufts' size and alloc share one builder", amending this gate). Before C4, SYCL_Host's get_max_size hard-coded
# WEIGHT because every HOST_COMPUTE request routed there; after C4 a post-load SYCL_Host buffer is a context's and
# routes to SCRATCH, so a get_max_size that names its own zone chunks against the wrong one (the glkg shape). Each
# buft's get_max_size therefore builds the same intent its alloc_buffer builds and asks select_zone, on the buft's
# own device. The select_zone call over the builder's intent is written once, in ggml_sycl_host_buft_zone, and each
# get_max_size asks that helper for its own kind. Whitespace is flattened, so alignment never decides a check.
HOST_INTENT = "ggml_sycl_host_buft_intent(ggml_sycl_host_buft_kind::HOST)"
HOST_ZONE = "ggml_sycl_host_buft_zone(ggml_sycl_host_buft_kind::HOST)"
TP_ZONE = "ggml_sycl_host_buft_zone(ggml_sycl_host_buft_kind::HOST_COMPUTE_TP)"
ZONE_FROM_INTENT = ("const ggml_sycl::alloc_intent intent = ggml_sycl_host_buft_intent(kind); "
                    "return ggml_sycl::select_zone(intent.role, intent.category, intent.lifetime, "
                    "intent.constraints.persistent_owner, false);")
HOST_DEVICE = "const int device = ggml_sycl_host_buft_device(buft);"


def flat_ws(text):
    return re.sub(r"\s+", " ", text)


def check_b_host_builder(t):
    size_fn, alloc_fn = flat_ws(t["get_max_size_fn"]), t["alloc_buffer_fn"]
    return (
        bool(size_fn) and bool(alloc_fn)
        and ZONE_FROM_INTENT in flat_ws(t["host_zone_fn"])
        and HOST_ZONE in size_fn and HOST_DEVICE in size_fn
        and "return ggml_sycl_host_buft_alloc(buft, size, " + HOST_INTENT + ");" in alloc_fn
    )


def witness_b_host_builder(t):
    # SYCL_Host's get_max_size with WEIGHT hard-coded again.
    t["get_max_size_fn"] = t["get_max_size_fn"].replace(HOST_ZONE, "ggml_sycl::host_zone_id::WEIGHT")
    return t


# No host get_max_size names a zone or calls get_current_device_id(), and SYCL_Host's and SYCL_KV_Host's paths take
# the device from ggml_sycl_host_buft_device and nowhere else (no ctx->device on those paths). The shared helpers the
# three answer through take the kind or the zone as a parameter and name none.
HOST_SIZE_WINDOWS = ("get_max_size_fn", "kv_get_max_size_fn", "hc_get_max_size_fn", "host_zone_fn", "host_max_size_fn")


def check_b_no_zone_no_current_device(t):
    for key in HOST_SIZE_WINDOWS:
        fn = t[key]
        if not fn or "host_zone_id::" in fn or "get_current_device_id(" in fn:
            return False
    for key in ("get_max_size_fn", "alloc_buffer_fn", "kv_get_max_size_fn", "kv_alloc_buffer_fn", "host_alloc_fn"):
        fn = t[key]
        if not fn or "get_current_device_id(" in fn or "ctx->device" in fn:
            return False
    return "const int exact_device = ggml_sycl_host_buft_device(buft);" in t["host_alloc_fn"]


def witness_b_no_zone_no_current_device(t):
    # SYCL_Host's get_max_size back on get_current_device_id().
    t["get_max_size_fn"] = t["get_max_size_fn"].replace("ggml_sycl_host_buft_device(buft)", "get_current_device_id()")
    return t


# SYCL_KV_Host is SYCL_Host's buffer type with three slots overridden: its own get_name, and alloc_buffer and
# get_max_size slots of its own. A copy that kept SYCL_Host's alloc_buffer would allocate host KV as pinned USM with
# SYCL_Host's role (design 5efe section M57 (a)). Since Inkling Task 31a (llama.cpp-ip6l) its memory is the HOST_CPU
# tier: only the CPU reads it (supports_op declines every op with a SYCL_KV_Host operand). Its alloc_buffer hands the
# owner entry the request its own builder makes, never the pinned host bufts' path; the builder asks for role KV and
# must_host_cpu, never must_host_pinned; and its get_max_size is the host chunk cap alone, never a zone's largest
# free block or a pinned-pool chunk.
KV_OVERRIDES = (
    "t.iface.get_name = ggml_backend_sycl_kv_host_buffer_type_name;",
    "t.iface.alloc_buffer = ggml_backend_sycl_kv_host_buffer_type_alloc_buffer;",
    "t.iface.get_max_size = ggml_backend_sycl_kv_host_buffer_type_get_max_size;",
)
KV_CHUNK_CAP = "return ggml_backend_sycl_host_buffer_type_chunk_cap();"
KV_OWNER_ALLOC = "ggml_sycl::unified_allocate_owner(ggml_sycl_kv_host_buft_request(device, size, owner_id))"
KV_REQUEST_INTENT = "req.intent = ggml_sycl_kv_host_buft_intent();"
KV_DEVICE = "const int device = ggml_sycl_host_buft_device(buft);"


def check_b_kv_own_iface(t):
    buft = flat_ws(t["kv_buft_fn"])
    size_fn = flat_ws(t["kv_get_max_size_fn"])
    alloc_fn = flat_ws(t["kv_alloc_buffer_fn"])
    intent_fn = flat_ws(t["kv_intent_fn"])
    return (
        "ggml_backend_buffer_type t = *ggml_backend_sycl_host_buffer_type();" in buft
        and all(o in buft for o in KV_OVERRIDES)
        and KV_CHUNK_CAP in size_fn and "ggml_sycl_host_buft_max_size(" not in size_fn
        and KV_DEVICE in alloc_fn and KV_OWNER_ALLOC in alloc_fn and "ggml_sycl_host_buft_alloc(" not in alloc_fn
        and KV_REQUEST_INTENT in flat_ws(t["kv_request_fn"])
        and "intent.role = ggml_sycl::alloc_role::KV;" in intent_fn
        and "intent.constraints.must_host_cpu = true;" in intent_fn
        and "must_host_pinned" not in intent_fn
        and "KV_HOST" not in t["intent_fn"]
    )


def witness_b_kv_own_iface(t):
    # SYCL_KV_Host copied from SYCL_Host with its alloc_buffer left as SYCL_Host's.
    t["kv_buft_fn"] = t["kv_buft_fn"].replace(
        "t.iface.alloc_buffer       = ggml_backend_sycl_kv_host_buffer_type_alloc_buffer;\n", "")
    return t


def witness_b_kv_pinned(t):
    # SYCL_KV_Host's builder back on pinned USM, the tier whose load-time pinned-pool budget cannot hold demoted KV.
    t["kv_intent_fn"] = t["kv_intent_fn"].replace("intent.constraints.must_host_cpu = true;",
                                                  "intent.constraints.must_host_pinned = true;")
    return t


def witness_b_kv_zone_max_size(t):
    # SYCL_KV_Host's get_max_size back on the pinned KV zone's largest free block.
    t["kv_get_max_size_fn"] = t["kv_get_max_size_fn"].replace(
        KV_CHUNK_CAP, "return ggml_sycl_host_buft_max_size(buft, -1, ggml_sycl::host_zone_id::KV);")
    return t


def witness_b_kv_shared_alloc(t):
    # SYCL_KV_Host's alloc_buffer back on the pinned bufts' shared path with SYCL_Host's intent, past the owner entry.
    t["kv_alloc_buffer_fn"] = t["kv_alloc_buffer_fn"].replace(
        KV_OWNER_ALLOC, "ggml_sycl_host_buft_alloc(buft, size, ggml_sycl_host_buft_intent(ggml_sycl_host_buft_kind::HOST))")
    return t


# SYCL_HostCompute's iface names its own get_max_size, which asks ggml_sycl_host_compute_is_tp(), the predicate its
# alloc_buffer asks, and outside TP mode delegates to the device buft's get_max_size.
def check_b_host_compute(t):
    fn = t["hc_get_max_size_fn"]
    return (
        "/* .get_max_size     = */ ggml_backend_sycl_host_compute_buffer_type_get_max_size," in t["hc_iface"]
        and "if (!ggml_sycl_host_compute_is_tp()) {\n        return ggml_backend_sycl_buffer_type_get_max_size(buft);"
        in fn
        and TP_ZONE in flat_ws(fn)
        and "if (ggml_sycl_host_compute_is_tp()) {" in t["hc_alloc_fn"]
    )


def witness_b_host_compute(t):
    # The glkg defect reversed: the host builder's answer outside TP mode.
    t["hc_get_max_size_fn"] = t["hc_get_max_size_fn"].replace(
        "return ggml_backend_sycl_buffer_type_get_max_size(buft);",
        "return ggml_sycl_host_buft_max_size(buft, -1, ggml_sycl::host_zone_id::STAGING);")
    return t


# select_zone has no category clause for WEIGHT and sends UNOWNED there: the WEIGHT returns are role WEIGHT and
# UNOWNED-or-persistent, and the HOST_COMPUTE/EXPERT_CACHE category clause returns SCRATCH.
def check_b_select_zone(t):
    fn = flat_ws(t["select_zone_fn"])
    weight_conds = re.findall(r"if \(([^{]*)\) \{ return host_zone_id::WEIGHT; \}", fn)
    return (
        weight_conds == ["role == alloc_role::WEIGHT", "lifetime == alloc_lifetime::UNOWNED || persistent_owner"]
        and "if (category == runtime_category::HOST_COMPUTE || category == runtime_category::EXPERT_CACHE) "
            "{ return host_zone_id::SCRATCH; }" in fn
    )


def witness_b_select_zone(t):
    # The pre-C4 category clause for WEIGHT restored.
    t["select_zone_fn"] = t["select_zone_fn"].replace(
        "lifetime == alloc_lifetime::UNOWNED || persistent_owner",
        "lifetime == alloc_lifetime::UNOWNED || persistent_owner || category == runtime_category::HOST_COMPUTE")
    return t


# SYCL_Host takes role WEIGHT only under in_model_load; weights_evictable no longer chooses its role.
def check_b_weight_only_in_load(t):
    fn = t["intent_fn"]
    load = fn.find("if (g_sycl_in_model_load.load(std::memory_order_acquire)) {")
    weight = fn.find("intent.role     = ggml_sycl::alloc_role::WEIGHT;")
    other = fn.find("} else {", load)
    compute = fn.find("intent.role     = ggml_sycl::alloc_role::COMPUTE;", other)
    return (
        0 <= load < weight < other < compute
        and fn.count("alloc_role::WEIGHT") == 1
        and "weights_evictable" not in fn
    )


def witness_b_weight_only_in_load(t):
    t["intent_fn"] = t["intent_fn"].replace(
        "if (g_sycl_in_model_load.load(std::memory_order_acquire)) {",
        "if (g_sycl_in_model_load.load(std::memory_order_acquire) || ggml_backend_sycl_weights_evictable()) {")
    return t


# --- C: the WEIGHT zone (where the UNOWNED runtime HOST_COMPUTE requests land,
# per select_zone above) reserves headroom for them, not just weight bytes. The
# zone is sized as the named terms of placement_plan_host_weight_zone_terms(),
# the HOST_COMPUTE reserve is one of them, and no ratio over the weights stands in for a term.
WEIGHT_ZONE_FROM_TERMS = "plan.host_zone_weight_bytes = weight_terms.total();"
RESERVE_TERM = "terms.host_compute_reserve = k_host_compute_reserve_bytes;"


def check_c_headroom(t):
    terms_fn = t["weight_zone_terms_fn"]
    return (
        bool(terms_fn)
        and "k_host_compute_reserve_bytes = 64ull * 1024ull * 1024ull;" in terms_fn
        and RESERVE_TERM in terms_fn
    )


def witness_c_headroom(t):
    t["weight_zone_terms_fn"] = t["weight_zone_terms_fn"].replace(RESERVE_TERM, "terms.host_compute_reserve = 0;")
    return t


# --- C2: the WEIGHT zone is the sum of those named terms, never a ratio over
# the host weights (slack nobody can name is a second source for a fact the
# plan already knows).
# Any write to the zone size counts, compound ones included (`*= k_..._ratio`
# after the terms assignment would otherwise pass); `==` comparisons do not.
# Two writers write the terms' total(): the sizing in
# populate_host_zone_sizing(), and the spread plan's swap-headroom hold, which
# sets the swap_headroom term and writes the total again (a `base + bytes`
# there would be a second formula for the same zone). The third, the runtime
# MMID re-plan, is checked below. The planner file holds no other write.
WEIGHT_ZONE_WRITE_RE = re.compile(r"host_zone_weight_bytes\s*[-+*/]?=(?!=)")
HOLD_ZONE_FROM_TERMS_RE = re.compile(
    r"plan\.host_zone_weight_bytes\s*=\s*placement_plan_host_weight_zone_terms\(plan\)\.total\(\);")


def check_c2_weight_zone_is_terms(t):
    fn = t["populate_zone_sizing_fn"]
    terms_fn = t["weight_zone_terms_fn"]
    hold_fn = t["swap_headroom_hold_fn"]
    return (
        bool(fn) and bool(terms_fn) and bool(hold_fn)
        and "placement_plan_host_weight_zone_terms(plan)" in fn
        and WEIGHT_ZONE_FROM_TERMS in fn
        and len(WEIGHT_ZONE_WRITE_RE.findall(fn)) == 1
        and len(WEIGHT_ZONE_WRITE_RE.findall(hold_fn)) == 1
        and len(HOLD_ZONE_FROM_TERMS_RE.findall(hold_fn)) == 1
        and len(WEIGHT_ZONE_WRITE_RE.findall(t["cache_cpp"]))
        == len(WEIGHT_ZONE_WRITE_RE.findall(fn)) + len(WEIGHT_ZONE_WRITE_RE.findall(hold_fn))
        + len(WEIGHT_ZONE_WRITE_RE.findall(t["mmid_replan_fn"])) == 3
        and "_ratio" not in fn
        and "_ratio" not in terms_fn
    )


def witness_c2_weight_zone_is_terms(t):
    t["populate_zone_sizing_fn"] = t["populate_zone_sizing_fn"].replace(
        WEIGHT_ZONE_FROM_TERMS,
        "plan.host_zone_weight_bytes = static_cast<size_t>(plan.weight_host_bytes * k_weight_headroom_ratio);")
    return t


def witness_c2_hold_adds_its_own_bytes(t):
    # The hold's zone as the base it read plus its own bytes, a second formula beside the terms' total().
    t["swap_headroom_hold_fn"] = HOLD_ZONE_FROM_TERMS_RE.sub(
        "plan.host_zone_weight_bytes = base + plan.moe_swap_host_headroom_bytes;", t["swap_headroom_hold_fn"])
    return t


# --- C2 (the third writer): the MMID workspace host pool is a WEIGHT term
# (host_weight_zone_terms::mmid_host_pool, set from moe_mmid_host_pool_bytes),
# and the runtime MMID re-plan, the zone's third writer, moves the zone by
# exactly that term's growth: one `+= growth`, growth the demand's pool less the
# plan's, and the pool field then takes the demand's, so a zone that was its
# terms' total() stays one. A total() there would resize the zone by entries a
# prompt-phase loan changed since the zone was configured, bytes the re-plan did
# not move.
POOL_TERM_RE = re.compile(r"terms\.mmid_host_pool\s*=\s*plan\.moe_mmid_host_pool_bytes\s*;")
REPLAN_GROWTH_RE = re.compile(
    r"const size_t growth\s*=\s*demand\.moe_mmid_host_pool_bytes\s*-\s*plan\.moe_mmid_host_pool_bytes\s*;")
REPLAN_ZONE_WRITE = "plan.host_zone_weight_bytes += growth;"
REPLAN_POOL_SET_RE = re.compile(r"plan\.moe_mmid_host_pool_bytes\s*=\s*demand\.moe_mmid_host_pool_bytes\s*;")


def check_c2_replan_moves_by_pool_growth(t):
    fn = t["mmid_replan_fn"]
    terms_fn = t["weight_zone_terms_fn"]
    return (
        bool(fn) and bool(terms_fn)
        and len(POOL_TERM_RE.findall(terms_fn)) == 1
        and REPLAN_GROWTH_RE.search(fn) is not None
        and len(WEIGHT_ZONE_WRITE_RE.findall(fn)) == 1
        and fn.count(REPLAN_ZONE_WRITE) == 1
        and REPLAN_POOL_SET_RE.search(fn) is not None
    )


def witness_c2_pool_not_a_term(t):
    t["weight_zone_terms_fn"] = POOL_TERM_RE.sub("", t["weight_zone_terms_fn"])
    return t


def witness_c2_replan_rewrites_the_total(t):
    t["mmid_replan_fn"] = t["mmid_replan_fn"].replace(
        REPLAN_ZONE_WRITE, "plan.host_zone_weight_bytes = placement_plan_host_weight_zone_terms(plan).total();")
    return t


# --- C3: the walk that sums the host weights and the plan's charge of
# weight_host_bytes ask one predicate which host backings the WEIGHT zone
# holds, so the two figures the [HOST-PLAN-BUG] WARN compares cannot disagree
# on which entries they count.
WALK_ASKS_PREDICATE = "placement_plan::host_backing_sizes_weight_zone(entry.host_backing)"
CHARGE_ASKS_PREDICATE = "host_backing_sizes_weight_zone(backing)"


def check_c3_one_backing_predicate(t):
    return (
        WALK_ASKS_PREDICATE in t["weight_zone_terms_fn"]
        and CHARGE_ASKS_PREDICATE in t["charge_host_weight_fn"]
        and CHARGE_ASKS_PREDICATE in t["uncharge_host_weight_fn"]
    )


def witness_c3_one_backing_predicate(t):
    t["weight_zone_terms_fn"] = t["weight_zone_terms_fn"].replace(WALK_ASKS_PREDICATE, "true")
    return t


# --- D: the pre-zone runtime-pinned fallback (the actual path that consumed
# the pool's budget before configure_zones ever ran, on master) now WARNs
# per chunk grown, naming the running total against the budget.
FALLBACK_WARN_FMT = (
    '"[HOST-ARENA] runtime pinned chunk %zu: +%.1f MB, %.1f of %.1f GB committed before host zones exist\\n"')


def check_d_fallback_warn(t):
    return FALLBACK_WARN_FMT in t["pool_cpp"]


def witness_d_fallback_warn(t):
    t["pool_cpp"] = t["pool_cpp"].replace(FALLBACK_WARN_FMT, '"[HOST-ARENA] runtime pinned chunk grown\\n"')
    return t


# --- A2: configure_zones()'s capacity-shortfall WARN names the same
# accumulator the growth guard reads (total_allocated_, which also counts
# runtime_chunks_) instead of only the chunks_-only total_capacity the old
# message printed next to the footprint with no other context.
CAPACITY_WARN_FMT = "zone-chunk bytes=%.1f MB, runtime-chunk bytes=%.1f MB, total committed=%.1f MB"


def check_a2_capacity_warn(t):
    src = t["pool_cpp"]
    return "runtime_capacity" in src and CAPACITY_WARN_FMT in src


def witness_a2_capacity_warn(t):
    t["pool_cpp"] = t["pool_cpp"].replace(CAPACITY_WARN_FMT, "capacity=%.1f MB")
    return t


# --- E: GGML_SYCL_HOST_RESERVE_MB wired as a real override of the pinned
# pool's BUDGET at construction, not parsed only by a callerless function.
# llama.cpp-16el moved the parse from the lenient parse_env_mb_value() helper
# to the strict ggml_sycl::detail::parse_host_reserve_mb() (host-reserve-env.cpp);
# the anchor is the getenv read plus that call, both inside the ctor window.
DEAD_RESOLVER_SIG = "static size_t resolve_host_reserve_bytes("
RESERVE_ENV_READ = 'std::getenv("GGML_SYCL_HOST_RESERVE_MB")'
RESERVE_PARSE_CALL = "ggml_sycl::detail::parse_host_reserve_mb(reserve_raw)"


def check_e_reserve_wired(t):
    win = t["host_arena_ctor_window"]
    return DEAD_RESOLVER_SIG not in t["cache_cpp"] and RESERVE_ENV_READ in win and RESERVE_PARSE_CALL in win


def witness_e_reserve_wired(t):
    t["cache_cpp"] = t["cache_cpp"] + "\nstatic size_t resolve_host_reserve_bytes(size_t s) { return s; }\n"
    return t


# --- E1 (llama.cpp-16el): the reserve variable never goes back through the
# lenient helper, which accepts `6144junk` as 6144, ignores ERANGE and lets the
# MiB->byte multiply wrap. Absence check, so it fails closed: the strict call
# must be present in the same window for the absence half to count.
LENIENT_RESERVE_PARSE = 'parse_env_mb_value("GGML_SYCL_HOST_RESERVE_MB"'


def check_e1_no_lenient_reserve_parse(t):
    win = t["host_arena_ctor_window"]
    return win != "" and RESERVE_PARSE_CALL in win and LENIENT_RESERVE_PARSE not in t["cache_cpp"]


def witness_e1_no_lenient_reserve_parse(t):
    # The pre-16el shape: the budget parsed by the shared lenient helper.
    t["cache_cpp"] = t["cache_cpp"].replace(
        RESERVE_PARSE_CALL,
        'parse_env_mb_value("GGML_SYCL_HOST_RESERVE_MB", host_reserve_mb)')
    t["host_arena_ctor_window"] = t["host_arena_ctor_window"].replace(
        RESERVE_PARSE_CALL,
        'parse_env_mb_value("GGML_SYCL_HOST_RESERVE_MB", host_reserve_mb)')
    return t


# --- E2 (llama.cpp-16el): a rejected value is WARNed once, naming the
# variable, the raw string and the reason, and falls through to the auto
# calculation (the REJECTED case assigns nothing to host_mem_budget). Anchors
# on the WARN's format text and the case label, both real code.
REJECTED_CASE = "case ggml_sycl::detail::host_reserve_parse_status::REJECTED:"
REJECTED_WARN_FMT = "\"[HOST-ARENA] ignoring GGML_SYCL_HOST_RESERVE_MB='%s': %s; using the auto-computed \""


def check_e2_rejection_warns_and_falls_through(t):
    win = t["host_arena_ctor_window"]
    case_idx = win.find(REJECTED_CASE)
    warn_idx = win.find(REJECTED_WARN_FMT)
    if case_idx < 0 or warn_idx < 0 or warn_idx < case_idx:
        return False
    # Between the case label and its break, nothing may assign the budget:
    # rejection must leave host_mem_budget == 0 so the auto calculation runs.
    end_idx = win.find("break;", warn_idx)
    return end_idx > warn_idx and "host_mem_budget =" not in win[case_idx:end_idx]


def witness_e2_rejection_warns_and_falls_through(t):
    # Silent rejection: drop the WARN.
    t["host_arena_ctor_window"] = t["host_arena_ctor_window"].replace(REJECTED_WARN_FMT, '"rejected"')
    return t


# --- E (docs): the env-var catalog documents the wiring and disambiguates it
# from the cache's own small staging buffer.
def check_e_docs(t):
    doc = t["env_doc"]
    return (
        "GGML_SYCL_HOST_RESERVE_MB=<MB>" in doc
        and "GGML_SYCL_HOST_STAGING_MB=<MB>" in doc
        and "a pinned-pool zone, and not the pool's overall budget" in doc
    )


def witness_e_docs(t):
    t["env_doc"] = t["env_doc"].replace("GGML_SYCL_HOST_RESERVE_MB=<MB>", "")
    return t


# --- F: unified_alloc's no-growth pre-check bounds a request by
# host_zone_no_growth_bound(), not by the zone's configured reservation. The
# load grows the WEIGHT zone past its reservation for host-buffer weights, so
# a reservation bound refused the MMID host pool at every context bind while
# the zone had room. The host test calls the bound helper directly and passes
# whatever the pre-check compares against; only this check pins the use site.
NO_GROWTH_PRECHECK = "if (req.intent.constraints.forbid_host_zone_growth) {"
NO_GROWTH_BOUND_DECL = "const size_t bound = host_zone_no_growth_bound(zone, ucache->host_zone_reserved_capacity(zone),"
NO_GROWTH_BOUND_CMP = "if (bound > 0 && ucache->host_zone_used(zone) + alloc_size > bound) {"


def no_growth_precheck_block(fn: str) -> str:
    """The first forbid_host_zone_growth block in unified_alloc (the pre-check
    ahead of host_zone_alloc), brace-matched, or "" when absent."""
    idx = fn.find(NO_GROWTH_PRECHECK)
    if idx < 0:
        return ""
    return function_window(fn[idx:], NO_GROWTH_PRECHECK, window=2000)


def check_f_no_growth_bound_use_site(t):
    block = no_growth_precheck_block(t["unified_alloc_fn"])
    return (
        bool(block)
        and NO_GROWTH_BOUND_DECL in block
        and NO_GROWTH_BOUND_CMP in block
        and "> reserved" not in block
        and "host_zone_reserved_capacity(zone);" not in block
    )


def witness_f_no_growth_bound_use_site(t):
    # Restore the pre-fix comparison: the request bounded by the reservation alone.
    block = no_growth_precheck_block(t["unified_alloc_fn"])
    head = block.find(NO_GROWTH_BOUND_DECL)
    tail = block.find(NO_GROWTH_BOUND_CMP)
    if not block or head < 0 or tail < 0:
        return t
    old = (block[:head] + "const size_t reserved = ucache->host_zone_reserved_capacity(zone);\n"
           "                    if (reserved > 0 && ucache->host_zone_used(zone) + alloc_size > reserved) {"
           + block[tail + len(NO_GROWTH_BOUND_CMP):])
    t["unified_alloc_fn"] = t["unified_alloc_fn"].replace(block, old, 1)
    return t


# --- G: the no-growth refusal WARN in unified_alloc. A WEIGHT refusal is a planning fault when the request is one the
# planner sized the zone for: a persistent owner, or a request that leaves its failure to the cache's own log. A request
# that suppresses its failure log and is no persistent owner (the evict's host copy at a decode boundary) is
# back-pressure its caller retries and counts, so its refusal must not WARN once per retry. Each operand of the
# condition is pinned alone, and the zone test with them: dropping `!suppress_failure_log` silences a planned owner
# that reports through the cache's log, dropping `persistent_owner` silences the MMID host pool's sizing figures, and
# dropping the zone test warns for the zones whose misses are back-pressure.
REFUSE_NO_GROWTH_LAMBDA = "const auto refuse_no_growth = [&](host_zone_alloc_miss miss) -> void * {"
REFUSAL_WARN_CALL = "host_zone_no_growth_refusal_warn("
REFUSAL_WARN_CONDITION = ("if (zone == host_zone_id::WEIGHT && "
                          "(!req.suppress_failure_log || req.intent.constraints.persistent_owner)) { "
                          + REFUSAL_WARN_CALL)


def refuse_no_growth_block(fn: str) -> str:
    """The refuse_no_growth lambda in unified_alloc, brace-matched and whitespace-normalized, or "" when absent."""
    return " ".join(function_window(fn, REFUSE_NO_GROWTH_LAMBDA, window=4000).split())


def check_g_refusal_warn_condition(t):
    block = refuse_no_growth_block(t["unified_alloc_fn"])
    return (
        bool(block)
        and REFUSAL_WARN_CONDITION in block
        and block.count(REFUSAL_WARN_CALL) == 1
        and t["unified_alloc_fn"].count(REFUSAL_WARN_CALL) == 1
    )


def witness_g(replacement):
    """A witness that rewrites the lambda's WARN condition (as the source spells it) into `replacement`."""
    def apply(t):
        fn = t["unified_alloc_fn"]
        start = fn.find(REFUSE_NO_GROWTH_LAMBDA)
        warn = fn.find("if (zone == host_zone_id::WEIGHT", start)
        end = fn.find("{", warn)
        if start < 0 or warn < 0 or end < 0:
            return t
        t["unified_alloc_fn"] = fn[:warn] + replacement + " " + fn[end:]
        return t
    return apply


witness_g_drop_suppress_operand = witness_g(
    "if (zone == host_zone_id::WEIGHT && (req.intent.constraints.persistent_owner))")
witness_g_drop_persistent_operand = witness_g(
    "if (zone == host_zone_id::WEIGHT && (!req.suppress_failure_log))")
witness_g_drop_zone_operand = witness_g(
    "if ((!req.suppress_failure_log || req.intent.constraints.persistent_owner))")
witness_g_always_warn = witness_g("if (zone == host_zone_id::WEIGHT)")
witness_g_never_warn = witness_g("if (false)")


def witness_g_second_warn_site(t):
    # A second, unconditional call to the WARN helper outside the lambda.
    anchor = "if (!ptr && host_miss == host_zone_alloc_miss::NONE"
    t["unified_alloc_fn"] = t["unified_alloc_fn"].replace(anchor, "host_zone_no_growth_refusal_warn();\n" + anchor, 1)
    return t


# (name, check, witness): the witness reproduces the defect textually in a
# copy of `texts`; the check must then fail against that copy.
checks = [
    ("A: host zones provisioned eagerly in stage_load_inventory_plan after the snapshot capture, "
     "from the retained snapshot",
     check_a_eager_in_stage_wrapper, witness_a),
    ("A1: inventory lock scoped to the setter impl; provisioning in stage_load_inventory_plan runs outside it",
     check_a1_lock_scoped_to_impl, witness_a1),
    ("A3: neither the exported setter nor its impl contains a configure_host_zones call",
     check_a3_no_configure_in_setter, witness_a3),
    ("B: SYCL_Host's get_max_size and alloc_buffer share the host builder, and get_max_size asks select_zone",
     check_b_host_builder, witness_b_host_builder),
    ("B: no host get_max_size names a zone or calls get_current_device_id; the device is the buft's",
     check_b_no_zone_no_current_device, witness_b_no_zone_no_current_device),
    ("B: SYCL_KV_Host is SYCL_Host's buffer type with its own get_name, alloc_buffer and get_max_size (role KV)",
     check_b_kv_own_iface, witness_b_kv_own_iface),
    ("B: SYCL_KV_Host's builder asks for the HOST_CPU tier, never pinned USM (Inkling Task 31a)",
     check_b_kv_own_iface, witness_b_kv_pinned),
    ("B: SYCL_KV_Host's get_max_size is the host chunk cap alone, never a zone's largest block (Inkling Task 31a)",
     check_b_kv_own_iface, witness_b_kv_zone_max_size),
    ("B: SYCL_KV_Host's alloc_buffer goes through the owner entry, never the pinned bufts' shared path (Inkling Task 31a)",
     check_b_kv_own_iface, witness_b_kv_shared_alloc),
    ("B: SYCL_HostCompute's own get_max_size asks the TP predicate and delegates to the device buft outside TP",
     check_b_host_compute, witness_b_host_compute),
    ("B: select_zone has no category clause for WEIGHT and sends UNOWNED to WEIGHT",
     check_b_select_zone, witness_b_select_zone),
    ("B: SYCL_Host takes role WEIGHT only under in_model_load",
     check_b_weight_only_in_load, witness_b_weight_only_in_load),
    ("C: WEIGHT zone reserves headroom for runtime host-compute requests",
     check_c_headroom, witness_c_headroom),
    ("C2: WEIGHT zone is the sum of its named terms, not a ratio",
     check_c2_weight_zone_is_terms, witness_c2_weight_zone_is_terms),
    ("C2: the swap-headroom hold writes the WEIGHT zone as its terms' total(), the planner's second writer",
     check_c2_weight_zone_is_terms, witness_c2_hold_adds_its_own_bytes),
    ("C2: the MMID host pool is a WEIGHT term", check_c2_replan_moves_by_pool_growth, witness_c2_pool_not_a_term),
    ("C2: the runtime MMID re-plan, the third writer, moves the WEIGHT zone by its pool's growth",
     check_c2_replan_moves_by_pool_growth, witness_c2_replan_rewrites_the_total),
    ("C3: the WEIGHT-term walk and charge_host_weight ask one backing predicate",
     check_c3_one_backing_predicate, witness_c3_one_backing_predicate),
    ("D: pre-zone runtime chunk growth WARNs with running total vs budget",
     check_d_fallback_warn, witness_d_fallback_warn),
    ("A2: configure_zones capacity-shortfall WARN names budget/zone/runtime bytes",
     check_a2_capacity_warn, witness_a2_capacity_warn),
    ("E: GGML_SYCL_HOST_RESERVE_MB wired at budget construction, dead resolver removed",
     check_e_reserve_wired, witness_e_reserve_wired),
    ("E1: the reserve variable is parsed by the strict parser, never the lenient helper",
     check_e1_no_lenient_reserve_parse, witness_e1_no_lenient_reserve_parse),
    ("E2: a rejected reserve value WARNs once and falls through to the auto calculation",
     check_e2_rejection_warns_and_falls_through, witness_e2_rejection_warns_and_falls_through),
    ("E: env-var catalog documents the wiring and the staging-buffer distinction",
     check_e_docs, witness_e_docs),
    ("F: unified_alloc's no-growth pre-check compares against host_zone_no_growth_bound(), not the reservation",
     check_f_no_growth_bound_use_site, witness_f_no_growth_bound_use_site),
    ("G: the no-growth refusal WARN is dropped when the request suppresses its failure log and is no persistent owner "
     "(drop !suppress_failure_log)",
     check_g_refusal_warn_condition, witness_g_drop_suppress_operand),
    ("G: the no-growth refusal WARN keeps a persistent owner (drop persistent_owner)",
     check_g_refusal_warn_condition, witness_g_drop_persistent_operand),
    ("G: the no-growth refusal WARN is WEIGHT-only (drop the zone test)",
     check_g_refusal_warn_condition, witness_g_drop_zone_operand),
    ("G: the no-growth refusal WARN is conditional (always warn for WEIGHT)",
     check_g_refusal_warn_condition, witness_g_always_warn),
    ("G: the no-growth refusal WARN is still emitted (never warn)",
     check_g_refusal_warn_condition, witness_g_never_warn),
    ("G: the no-growth refusal WARN has one call site",
     check_g_refusal_warn_condition, witness_g_second_warn_site),
]

failed = [name for name, check, _witness in checks if not check(texts)]

mutant_failures = []
witnessed = 0
if args.self_test:
    for name, check, witness in checks:
        mutated = witness(dict(texts))
        if mutated == texts:
            mutant_failures.append(name + ": witness did not change the text (anchor missing)")
        elif check(mutated):
            mutant_failures.append(name + ": mutation was not detected (check is vacuous)")
        else:
            witnessed += 1
            print("host-zone-config source contract: witness flipped -- " + name)

if failed or mutant_failures:
    if failed:
        print("host-zone-config source contract failed: " + ", ".join(failed), file=sys.stderr)
    if mutant_failures:
        print("host-zone-config source self-test failed: " + ", ".join(mutant_failures), file=sys.stderr)
    raise SystemExit(1)

if args.self_test:
    print("host-zone-config source contract: self-test PASS (%d witness mutants, one per check)" % witnessed)
print("host-zone-config source contract: PASS")

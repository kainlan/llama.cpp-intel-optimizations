#!/usr/bin/env python3
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
hpp = (root / "ggml/src/ggml-sycl/model-lifecycle.hpp").read_text()
cpp = (root / "ggml/src/ggml-sycl/model-lifecycle.cpp").read_text()
backend = (root / "ggml/src/ggml-sycl/ggml-sycl.cpp").read_text()
registry_backend = (root / "ggml/src/ggml-backend-reg.cpp").read_text()
backend_base = (root / "ggml/src/ggml-backend.cpp").read_text()
backend_dl = (root / "ggml/src/ggml-backend-dl.cpp").read_text()
public = (root / "ggml/include/ggml-sycl.h").read_text()
llama = (root / "src/llama-model.cpp").read_text()
cache_hpp = (root / "ggml/src/ggml-sycl/unified-cache.hpp").read_text()
cache_cpp = (root / "ggml/src/ggml-sycl/unified-cache.cpp").read_text()
device_pool_hpp = (root / "ggml/src/ggml-sycl/device-pool.hpp").read_text()
execution = (root / "ggml/src/ggml-sycl/execution-lifecycle.cpp").read_text()
sycl_cmake = (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
sycl_bench_cmake = (root / "tools/sycl-kernel-bench/CMakeLists.txt").read_text()
tools_cmake = (root / "tools/CMakeLists.txt").read_text()

def function_has_guard(source, name, guard):
    pattern = re.compile(r"(?:^|\n)[^\n;]*\b" + re.escape(name) + r"\s*\([^;]*?\)\s*(?:try\s*)?\{", re.S)
    return any(guard in source[m.end():m.end() + 1500] for m in pattern.finditer(source))

def function_has_module_guard(source, name):
    return function_has_guard(source, name, "sycl_module_mutation_guard")

def first_match(pattern, source):
    """Offset of the first match, or -1: an ordered chain of these fails when any link is missing."""
    m = re.search(pattern, source)
    return m.start() if m else -1

# shutdown_unified_cache()'s snapshot: a local copy of the cache map (line-anchored, so not the accessor's static),
# filled from the map, and only then the caches' teardown
cache_snapshot_decl = first_match(
    r"(?m)^[ \t]*std::unordered_map\s*<\s*int\s*,\s*std::shared_ptr\s*<\s*unified_cache\s*>\s*>\s+caches\s*;", cache_cpp)
cache_snapshot_fill = first_match(r"\bcaches\s*=\s*device_caches\s*;", cache_cpp)
cache_snapshot_ok = (0 <= cache_snapshot_decl < cache_snapshot_fill
                     and cache_snapshot_fill < cache_cpp.find("item.second->shutdown_resources()"))

saveable_mutating_procs = {
    "ggml_backend_split_buffer_type": "ggml_backend_sycl_split_buffer_type",
    "ggml_backend_tp_buffer_type": "ggml_backend_sycl_tp_buffer_type",
    "ggml_backend_sycl_kv_buffer_type_from_dev": "ggml_backend_sycl_kv_buffer_type_from_dev",
    "ggml_backend_sycl_kv_room_buffer_type_from_dev": "ggml_backend_sycl_kv_room_buffer_type_from_dev",
    "ggml_backend_sycl_kv_room_copy": "ggml_backend_sycl_kv_room_copy",
    "ggml_backend_sycl_kv_room_wait": "ggml_backend_sycl_kv_room_wait",
    "ggml_backend_sycl_push_kv_layer_mask_from_dev": "ggml_backend_sycl_push_kv_layer_mask_from_dev",
    "ggml_backend_sycl_cancel_kv_layer_mask_from_dev": "ggml_backend_sycl_cancel_kv_layer_mask_from_dev",
    "ggml_backend_sycl_kv_host_buffer_type": "ggml_backend_sycl_kv_host_buffer_type",
    "ggml_backend_sycl_kv_layer_on_device_from_dev": "ggml_backend_sycl_kv_layer_on_device_from_dev",
    "ggml_backend_sycl_test_pop_kv_layer_mask": "ggml_backend_sycl_test_pop_kv_layer_mask",
    "ggml_backend_sycl_test_pending_kv_layer_mask_count": "ggml_backend_sycl_test_pending_kv_layer_mask_count",
    "ggml_backend_sycl_host_compute_buffer_type": "ggml_backend_sycl_host_compute_buffer_type",
    "ggml_backend_sycl_cpu_offload_compute_buffer_type": "ggml_backend_sycl_cpu_offload_compute_buffer_type",
    "ggml_backend_sycl_host_buffer_type": "ggml_backend_sycl_host_buffer_type",
    "ggml_backend_sycl_host_buffer_type_for_device": "ggml_backend_sycl_host_buffer_type_for_device",
    "ggml_backend_sycl_register_host_weight_tensor": "ggml_backend_sycl_register_host_weight_tensor",
    "ggml_backend_sycl_register_weight_identity": "ggml_backend_sycl_register_weight_identity",
    "ggml_backend_sycl_register_gguf_file_identity": "ggml_backend_sycl_register_gguf_file_identity",
    "ggml_backend_sycl_register_weight_usage": "ggml_backend_sycl_register_weight_usage",
    "ggml_backend_sycl_try_register_weight_usage": "ggml_backend_sycl_try_register_weight_usage",
    # The staging proc's renamed export (design 5efe §4.3); the old name answers with a stub that refuses
    # a libllama predating the inventory's storage inputs, and mutates nothing.
    "ggml_backend_sycl_stage_load_inventory_plan": "ggml_backend_sycl_stage_load_inventory_plan",
    "ggml_backend_sycl_model_load_begin": "ggml_backend_sycl_model_load_begin",
    "ggml_backend_sycl_model_load_enter_nested": "ggml_backend_sycl_model_load_enter_nested",
    "ggml_backend_sycl_model_load_end": "ggml_backend_sycl_model_load_end",
    "ggml_backend_sycl_activate_model_plan": "ggml_backend_sycl_activate_model_plan",
    "ggml_backend_sycl_set_runtime_context_for_model": "ggml_backend_sycl_set_runtime_context_for_model",
    "ggml_backend_sycl_model_unloaded_token": "ggml_backend_sycl_model_unloaded_token",
    "ggml_backend_sycl_model_quarantine_token": "ggml_backend_sycl_model_quarantine_token",
    # A STORAGE lazy table's open materializes its row cache, and its close releases it.
    "ggml_backend_sycl_lazy_storage_open": "ggml_backend_sycl_lazy_storage_open",
    "ggml_backend_sycl_lazy_storage_close": "ggml_backend_sycl_lazy_storage_close",
    "ggml_backend_sycl_test_seed_cpu_retained": "ggml_backend_sycl_test_seed_cpu_retained",
    "ggml_backend_sycl_test_seed_moe_module_state": "ggml_backend_sycl_test_seed_moe_module_state",
    "ggml_backend_sycl_test_allocate_predictor_scores": "ggml_backend_sycl_test_allocate_predictor_scores",
    "ggml_backend_sycl_test_hold_live_update": "ggml_backend_sycl_test_hold_live_update",
    "ggml_backend_sycl_test_release_live_update": "ggml_backend_sycl_test_release_live_update",
    "ggml_backend_sycl_test_fail_next_backend_publish": "ggml_backend_sycl_test_fail_next_backend_publish",
    "ggml_backend_sycl_test_fail_next_candidate_binding_allocation": "ggml_backend_sycl_test_fail_next_candidate_binding_allocation",
    "ggml_backend_sycl_test_block_next_candidate_binding_allocation": "ggml_backend_sycl_test_block_next_candidate_binding_allocation",
    "ggml_backend_sycl_test_release_candidate_binding_failure": "ggml_backend_sycl_test_release_candidate_binding_failure",
    "ggml_backend_sycl_test_fail_next_arena_free": "ggml_backend_sycl_test_fail_next_arena_free_guarded",
    "ggml_backend_sycl_test_fail_next_shutdown_clean": "ggml_backend_sycl_test_fail_next_shutdown_clean_guarded",
    "ggml_backend_sycl_test_fail_next_registry_stage": "ggml_backend_sycl_test_fail_next_registry_stage",
    "ggml_backend_sycl_test_block_next_kv_push": "ggml_backend_sycl_test_block_next_kv_push",
    "ggml_backend_sycl_test_fail_next_abort_owner_effects_cleanup": "ggml_backend_sycl_test_fail_next_abort_owner_effects_cleanup",
}
module_proc_inventory_ok = all(
    ('strcmp(name, "' + proc + '")') in backend and function_has_module_guard(backend, function)
    for proc, function in saveable_mutating_procs.items()
)
buft_callback_inventory = [
    "ggml_backend_buft_name", "ggml_backend_buft_alloc_buffer", "ggml_backend_buft_get_alignment",
    "ggml_backend_buft_get_max_size", "ggml_backend_buft_get_alloc_size", "ggml_backend_buft_is_host",
    "ggml_backend_buft_get_caps",
]
buft_callback_inventory_ok = all(function_has_guard(backend_base, name, "device_call_guard")
                                  for name in buft_callback_inventory)
buffer_callback_inventory = [
    "ggml_backend_buffer_get_base", "ggml_backend_buffer_init_tensor",
    "ggml_backend_buffer_clear", "ggml_backend_buffer_reset", "ggml_backend_buffer_get_caps",
    "ggml_backend_buffer_copy_tensor", "ggml_backend_tensor_set", "ggml_backend_tensor_get",
    "ggml_backend_tensor_set_2d", "ggml_backend_tensor_get_2d", "ggml_backend_tensor_memset",
]
buffer_callback_inventory_ok = all(function_has_guard(backend_base, name, "device_call_guard")
                                    for name in buffer_callback_inventory) \
    and "backend buffer free callback threw" in backend_base \
    and "backend event free callback threw" in backend_base
placement_paths = sorted(
    [root / "ggml/include/ggml-sycl.h"]
    + list((root / "ggml/src/ggml-sycl").rglob("*.cpp"))
    + list((root / "ggml/src/ggml-sycl").rglob("*.hpp"))
    + list((root / "ggml/src/ggml-sycl").rglob("*.h"))
    + list((root / "src").glob("*.cpp"))
    + list((root / "src").glob("*.h"))
)
placement_sources = {path.relative_to(root).as_posix(): path.read_text(errors="replace") for path in placement_paths}
placement_production = "\n".join(placement_sources.values())
legacy_global_re = re.compile(r"\bg_(?:has_)?placement_plan\b")
legacy_cache_re = re.compile(
    r"(?:->|\.)\s*(?:has_placement_plan|get_placement_plan|get_placement_plan_owner|"
    r"plan_on_device|plan_on_this_device|moe_tensor_has_host_experts)\s*\("
)
raw_snapshot_reader_re = re.compile(r"(?:->|\.)\s*get_placement_plan_snapshot\s*\(")
raw_snapshot_writer_re = re.compile(r"(?:->|\.)\s*set_placement_plan_snapshot\s*\(")
# Cache snapshot reads return shared_ptr owners, despite the historical "raw
# snapshot" contract name. Each read is a named role: the exact statement AND the
# function it sits in, so a new cache-authority read cannot enter production by
# incrementing a count, and a listed statement cannot be pasted into another function.
raw_snapshot_reader_roles = (
    ("const auto cached = cache->get_placement_plan_snapshot();", "cache_placement_coherence"),
    # The Q1_0/NVFP4 direct recipe's queue capability. It lives in its own helper so a decode token's admission and
    # a prompt's admission get one answer from one read.
    ("const auto recipe_plan = cache ? cache->get_placement_plan_snapshot() : nullptr;",
     "ggml_sycl_moe_direct_queue_capability"),
    ("const auto plan_snapshot = route_cache ? route_cache->get_placement_plan_snapshot() : nullptr;",
     "ggml_sycl_mul_mat_id"),
    ("const auto plan = cache ? cache->get_placement_plan_snapshot() : nullptr;",
     "ggml_sycl_recover_exact_mmid_after_drain"),
    # ggml_sycl_republish_current_plan_into_empty is the one install path for a cache whose plan is empty
    # (llama.cpp-zhcn).  The emptiness predicate and the in-lock emptiness re-check both read the cache
    # as `current`; the identity check after the install reads it as `installed`.
    ("const auto current = cache->get_placement_plan_snapshot();", "ggml_sycl_cache_snapshot_empty"),
    ("const auto current = cache->get_placement_plan_snapshot();", "ggml_sycl_republish_current_plan_into_empty"),
    ("const auto installed = cache->get_placement_plan_snapshot();", "ggml_sycl_republish_current_plan_into_empty"),
)
raw_snapshot_reader_allowlist = tuple(site for site, _ in raw_snapshot_reader_roles[:4])
raw_snapshot_publication_writer = "publication.caches[i]->set_placement_plan_snapshot(publication.participates[i] ? snapshot : nullptr);"
raw_snapshot_into_empty_writer = "cache->set_placement_plan_snapshot(participates ? selected : nullptr);"
BACKEND_PATH = "ggml/src/ggml-sycl/ggml-sycl.cpp"


def _sites_in_function(active, site, function):
    """How many occurrences of site sit inside a function whose signature names `function`."""
    count = 0
    at = active.find(site)
    while at >= 0:
        # any enclosing definition may carry the name: a lambda inside the named function is inside it
        for _, body in _functions_containing(active, at):
            if re.search(r"\b" + re.escape(function) + r"\s*\(", body[:body.find("{")]):
                count += 1
                break
        at = active.find(site, at + 1)
    return count


def raw_snapshot_reader_allowlist_ok(sources, backend_text):
    found = {
        path: len(raw_snapshot_reader_re.findall(text))
        for path, text in sources.items()
        if raw_snapshot_reader_re.search(text)
    }
    active = _strip_cpp_comments(backend_text)
    per_site: dict[str, int] = {}
    for site, _ in raw_snapshot_reader_roles:
        per_site[site] = per_site.get(site, 0) + 1
    return (found == {BACKEND_PATH: len(raw_snapshot_reader_roles)}
            and all(_sites_in_function(active, site, function) == 1 for site, function in raw_snapshot_reader_roles)
            and all(active.count(site) == n for site, n in per_site.items()))


def raw_snapshot_writer_allowlist_ok(sources, backend_text):
    production = "\n".join(sources.values())
    if len(raw_snapshot_writer_re.findall(production)) != 2:
        return False
    if backend_text.count("set_placement_plan_snapshot") != 2:
        return False
    if backend_text.count(raw_snapshot_publication_writer) != 1 or backend_text.count(raw_snapshot_into_empty_writer) != 1:
        return False
    active = _strip_cpp_comments(backend_text)
    return (_sites_in_function(active, raw_snapshot_into_empty_writer, "ggml_sycl_republish_current_plan_into_empty") == 1
            and _sites_in_function(active, raw_snapshot_publication_writer,
                                   "ggml_sycl_publish_prepared_plan_locked") == 1)


def _balanced_body(source, brace):
    """Return the brace-delimited body starting at brace (comments already stripped)."""
    depth = 0
    quote = None
    pos = brace
    while pos < len(source):
        ch = source[pos]
        if quote:
            if ch == "\\":
                pos += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace:pos + 1]
        pos += 1
    return ""


def _strip_cpp_comments(source):
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), source, flags=re.S)


def _function_containing(source, position):
    """Lightweight function parser: choose the smallest definition containing position."""
    candidates = _functions_containing(source, position)
    return min(candidates)[1] if candidates else ""


def _functions_containing(source, position):
    """Every parsed definition (a lambda included) that contains position, as (length, text)."""
    candidates = []
    definition = re.compile(
        r"(?:^|\n)(?P<signature>[^;{}\n]*(?:\n[^;{}\n]*){0,8}?\([^;{}]*?\)\s*)"
        r"(?:const\s*)?(?:noexcept\s*)?(?:try\s*)?\{", re.M)
    for match in definition.finditer(source):
        signature = match.group("signature").strip()
        if re.match(r"(?:if|for|while|switch|catch)\s*\(", signature) or "=" in signature:
            continue
        brace = match.end() - 1
        body = _balanced_body(source, brace)
        if body and brace <= position < brace + len(body):
            candidates.append((len(body), signature + body))
    return candidates


def _raw_snapshot_escape_failures(source):
    """Reject raw descendants that outlive a synchronous snapshot-reader function."""
    active = _strip_cpp_comments(source)
    failures = []
    parsed_functions = set()
    for call in raw_snapshot_reader_re.finditer(active):
        function = _function_containing(active, call.start())
        if not function:
            failures.append("snapshot reader is not inside a parsed function")
            continue
        if function in parsed_functions:
            continue
        parsed_functions.add(function)
        assignments = list(re.finditer(
            r"\b(?:const\s+)?auto\s+(?P<owner>[A-Za-z_]\w*)\s*=\s*[^;]*"
            r"get_placement_plan_snapshot\s*\(\s*\)[^;]*;", function))
        if not assignments:
            failures.append("snapshot owner assignment is not structurally recognized")
            continue
        for assignment in assignments:
            owner = assignment.group("owner")
            raw: set[str] = set()
            changed = True
            while changed:
                changed = False
                for declaration in re.finditer(
                    r"\b(?:const\s+)?(?:auto|[A-Za-z_:][\w:]*)\s*\*\s*(?P<name>\w+)\s*=\s*(?P<expr>[^;]+);",
                    function):
                    expr = declaration.group("expr")
                    ancestors = {owner, *raw}
                    if any(re.search(r"\b" + re.escape(name) + r"\b", expr) for name in ancestors):
                        if declaration.group("name") not in raw:
                            raw.add(declaration.group("name"))
                            changed = True
            descendant = r"(?:" + "|".join(map(re.escape, sorted(raw))) + r")" if raw else r"(?!)"
            direct_raw = re.escape(owner) + r"\s*(?:\.get\s*\(\s*\)|->)"
            if re.search(r"\breturn\s+(?:[^;]*\b" + descendant + r"\b|[^;]*" + direct_raw + r")[^;]*;", function):
                failures.append(owner + ": raw descendant returned")
            if re.search(r"(?:\bg_\w+|\b\w+::\w+)\s*=\s*(?:[^;]*\b" + descendant + r"\b|[^;]*" + direct_raw + r")", function):
                failures.append(owner + ": raw descendant stored globally")
            lambda_capture = re.compile(r"\[[^\]]*(?:\b" + descendant + r"\b|" + direct_raw + r")[^\]]*\]")
            if lambda_capture.search(function):
                failures.append(owner + ": raw descendant captured by lambda/thread")
    return failures


def _retirement_storage_release_failures(source):
    """Walk retirement's helper graph; only gated map erase may destroy storage owners."""
    active = _strip_cpp_comments(source)
    definitions = {}
    definition = re.compile(
        r"(?:^|\n)[^;{}\n]*\bunified_cache::(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*?\)\s*"
        r"(?:const\s*)?(?:noexcept\s*)?\{", re.M)
    for match in definition.finditer(active):
        body = _balanced_body(active, match.end() - 1)
        if body:
            definitions[match.group("name")] = body
    roots = {"note_model_load_abort", "transition_to_retired_locked", "finalize_retired_entries_locked"}
    failures = ["missing retirement helper " + name for name in sorted(roots - definitions.keys())]
    reachable = set()
    pending = list(roots & definitions.keys())
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        reachable.add(name)
        body = definitions[name]
        for callee in definitions:
            if callee not in reachable and re.search(r"\b" + re.escape(callee) + r"\s*\(", body):
                pending.append(callee)
    destructive = re.compile(
        r"(?:\b(?:entry|candidate|it->second)\s*\.\s*storage_owner\s*"
        r"(?:\.reset\s*\(|=\s*(?:\{|nullptr))|"
        r"std::move\s*\(\s*(?:entry|candidate|it->second)\s*\.\s*storage_owner\s*\))")
    for name in sorted(reachable - {"erase_entry_locked"}):
        if destructive.search(definitions[name]):
            failures.append(name + ": releases storage_owner before gated erase")
    return failures


# A cache's exit path runs in static destruction. Function-local statics built during main are destroyed before
# g_device_caches, a namespace-scope static, among them dpct::dev_mgr::instance() and ggml_sycl_info(), so a
# queue-to-device lookup there reads a destroyed object: ggml_sycl_get_device_id_from_queue/_device read dev_mgr, and
# the cache's own get_device_id_from_queue reads its map. The cache resolves its device index once, while it is alive
# (device_id_), and the exit path passes that.
SHUTDOWN_LOOKUP_RE = re.compile(
    r"\b(?:ggml_sycl_get_device_id_from_queue|ggml_sycl_get_device_id_from_device|get_device_id_from_queue|"
    r"dev_mgr\s*::\s*instance|ggml_sycl_info)\s*\(")
# The exit path: the destructor, shutdown_resources up to its first drain (both of its abandon branches come before
# it), and everything those branches call that is defined beside them.
SHUTDOWN_PATH_FUNCTIONS = (
    ("~unified_cache", r"unified_cache::~unified_cache\s*\(\s*\)\s*\{"),
    ("shutdown_resources", r"bool\s+unified_cache::shutdown_resources\s*\(\s*\)\s*\{"),
    ("stop_prefetch_worker", r"void\s+unified_cache::stop_prefetch_worker\s*\(\s*\)\s*\{"),
    ("onednn_graph_scratch_log_pool_summary_locked",
     r"void\s+unified_cache::onednn_graph_scratch_log_pool_summary_locked\s*\([^)]*\)\s*const\s*\{"),
    ("arena_abandon", r"void\s+unified_cache::arena_abandon\s*\(\s*\)\s*\{"),
    ("arena_close_authority", r"unified_cache::arena_close_authority\s*\([^)]*\)\s*\{"),
    ("ext_alloc_note_arena_state", r"\bvoid\s+ext_alloc_note_arena_state\s*\([^)]*\)\s*\{"),
    ("cpu_job_signal_ring_end", r"static\s+void\s+cpu_job_signal_ring_end\s*\([^)]*\)\s*noexcept\s*\{"),
    ("cpu_job_input_marker_end", r"static\s+void\s+cpu_job_input_marker_end\s*\([^)]*\)\s*noexcept\s*\{"),
)
SHUTDOWN_DRAIN = "if (!drain_all_queues_noexcept()) return false;"


def _shutdown_path_lookup_failures(cache_source, cache_header, pool_header):
    """The cache's exit path makes no queue-to-device lookup and no dev_mgr access; it passes device_id_."""
    failures = []
    code = _strip_cpp_comments(cache_source)
    bodies = {}
    for name, signature in SHUTDOWN_PATH_FUNCTIONS:
        match = re.search(signature, code)
        body = _balanced_body(code, match.end() - 1) if match else ""
        if not body:
            failures.append(name + ": definition not found")
            continue
        if name == "shutdown_resources":
            drain = body.find(SHUTDOWN_DRAIN)
            if drain < 0:
                failures.append(name + ": its first drain was not found, so its exit branches cannot be cut")
                continue
            body = body[:drain]
        bodies[name] = body
    ring = re.search(r"class\s+cpu_job_signal_ring\s*\{", code)
    ring_body = _balanced_body(code, ring.end() - 1) if ring else ""
    for name, signature in (("cpu_job_signal_ring::~cpu_job_signal_ring", r"~cpu_job_signal_ring\s*\(\s*\)\s*\{"),
                            ("cpu_job_signal_ring::abandon", r"\bvoid\s+abandon\s*\(\s*\)\s*noexcept\s*\{")):
        match = re.search(signature, ring_body)
        body = _balanced_body(ring_body, match.end() - 1) if match else ""
        if not body:
            failures.append(name + ": definition not found")
            continue
        bodies[name] = body
    pool = _strip_cpp_comments(pool_header)
    match = re.search(r"\bvoid\s+abandon\s*\(\s*\)\s*\{", pool)
    body = _balanced_body(pool, match.end() - 1) if match else ""
    if body:
        bodies["sycl_device_pool::abandon"] = body
    else:
        failures.append("sycl_device_pool::abandon: definition not found")
    for name, body in bodies.items():
        lookup = SHUTDOWN_LOOKUP_RE.search(body)
        if lookup:
            failures.append(name + ": looks up a device on the exit path (" + lookup.group(0).rstrip("(").strip() +
                            ")")
    note = bodies.get("ext_alloc_note_arena_state", "")
    if note and not re.search(r"\bvoid\s+ext_alloc_note_arena_state\s*\(\s*int\s+dev\s*,\s*bool\s+active\s*\)", code):
        failures.append("ext_alloc_note_arena_state: does not take the device index (int dev, bool active)")
    if note and re.search(r"\b(?:try|catch)\b", note):
        failures.append("ext_alloc_note_arena_state: keeps a try/catch, which only a lookup needed")
    if note and not re.search(r"\bif\s*\(\s*dump_dev_valid\s*\(\s*dev\s*\)\s*\)", note):
        failures.append("ext_alloc_note_arena_state: writes the mirror without its dump_dev_valid guard")
    for name, active in (("arena_abandon", "false"), ("arena_destroy", "false")):
        match = re.search(r"\bunified_cache::" + name + r"\s*\(\s*\)\s*\{", code)
        body = _balanced_body(code, match.end() - 1) if match else ""
        if not re.search(r"\bext_alloc_note_arena_state\s*\(\s*device_id_\s*,\s*" + active + r"\s*\)\s*;", body):
            failures.append(name + ": does not clear the arena mirror through device_id_")
    sets = re.findall(r"\bext_alloc_note_arena_state\s*\(\s*([^,;()]*)\s*,\s*true\s*\)\s*;", code)
    if len(sets) < 2 or any(arg.strip() != "device_id_" for arg in sets):
        failures.append("arena_reserve: does not set the arena mirror through device_id_ at both arena creations")
    header = _strip_cpp_comments(cache_header)
    if not re.search(r"\bconst\s+int\s+device_id_\s*;", header):
        failures.append("unified_cache: has no const int device_id_ member")
    if not re.search(r"\bdevice_id_\s*\(\s*ggml_sycl_get_device_id_from_queue\s*\(\s*queue\s*\)\s*\)", code):
        failures.append("unified_cache: the constructor does not resolve device_id_ from its queue")
    return failures


def _required_match(pattern: str, source: str, flags: int) -> re.Match[str]:
    match = re.search(pattern, source, flags)
    if match is None:
        raise SystemExit(f"lifecycle source contract: missing required pattern: {pattern}")
    return match


# Positive controls prove the census expressions still detect both prohibited
# reader families rather than passing because of an accidentally-empty regex.
census_fixture = (
    "if (g_has_placement_plan) use(g_placement_plan); cache->get_placement_plan();"
)
resolve_expert_body = _required_match(
    r"expert_resolve_result unified_cache::resolve_expert\(.*?^}\n", cache_cpp, re.S | re.M
).group(0)
register_usage_body = _required_match(
    r"bool ggml_backend_sycl_try_register_weight_usage\(.*?^}\n", backend, re.S | re.M
).group(0)
exact_runtime_body = _required_match(
    r"static ggml_sycl_lifecycle_result ggml_sycl_set_runtime_context_for_model_impl\(.*?^}\n",
    backend, re.S | re.M
).group(0)
begin_graph_body = _required_match(
    r"static bool ggml_sycl_execution_begin_graph\(.*?^}\n",
    backend, re.S | re.M
).group(0)
expected_participants_locked_body = _required_match(
    r"static std::vector<int> ggml_sycl_execution_expected_participants_locked\(.*?^}\n",
    backend, re.S | re.M
).group(0)
for_each_bound_backend_body = _required_match(
    r"template<typename F>\nstatic void ggml_sycl_execution_for_each_bound_backend\(.*?^}\n",
    backend, re.S | re.M
).group(0)
owner_rollback_guard_body = _required_match(
    r"struct owner_rollback_guard \{.*?\} rollback\{ effect\.owner, false, false \};",
    backend, re.S | re.M
).group(0)
abort_owner_effects_noexcept_body = _required_match(
    r"static bool ggml_sycl_abort_owner_effects_noexcept\(.*?^}\n",
    backend, re.S | re.M
).group(0)
extract_control_host_allocs_body = _required_match(
    r"ggml_sycl_execution_result ggml_backend_sycl_execution_context_extract_control_host_allocs\(.*?^}\n",
    backend, re.S | re.M
).group(0)
execution_unbind_body = _required_match(
    r"static void ggml_sycl_execution_unbind_backend\(.*?^}\n",
    backend, re.S | re.M
).group(0)
execution_seal_body = _required_match(
    r"static void ggml_sycl_execution_seal_graph\(.*?^}\n",
    backend, re.S | re.M
).group(0)
execution_quarantine_body = _required_match(
    r"static void ggml_sycl_execution_quarantine_graph\(.*?^}\n",
    backend, re.S | re.M
).group(0)
execution_complete_body = _required_match(
    r"static bool ggml_sycl_execution_release_graph\(.*?^}\n",
    backend, re.S | re.M
).group(0)
cache_abort_body = _required_match(
    r"bool unified_cache::note_model_load_abort\(.*?^}\n",
    cache_cpp, re.S | re.M
).group(0)
cache_finalize_retired_body = _required_match(
    r"size_t unified_cache::finalize_retired_entries_locked\(.*?^}\n",
    cache_cpp, re.S | re.M
).group(0)
backend_destructor_body = _required_match(
    r"ggml_backend_sycl_context::~ggml_backend_sycl_context\(\) \{.*?^}\n",
    backend, re.S | re.M
).group(0)
# 30d3697da gave ggml_sycl_abort_owner_effects_noexcept() a mandatory diagnostic
# `site` argument, so every caller is `(<owner expr>, "<site>")`. The clauses
# below match the tagged form rather than a fixed argument list; requiring a
# non-empty literal keeps that commit's own contract (every call site tagged)
# under test instead of pinning one site string.
abort_owner_effects_call_re = re.compile(
    r"ggml_sycl_abort_owner_effects_noexcept\(\s*(?P<owner>[A-Za-z_][A-Za-z0-9_.]*)\s*,\s*\"[^\"]+\"\s*\)"
)
# Every explicit-abort site that captures the cleanup outcome must feed it to a
# registry finalize call and enqueue the result for quarantine. Quantifying over
# the sites (rather than naming one literal line) is deliberate: the abort sites
# are textually near-identical, so a file-global substring test for one of them
# is satisfied by any of the others and cannot see a regression at a single site.
cleanup_ok_sites = [
    m for m in re.finditer(
        r"const bool cleanup_ok =\s*" + abort_owner_effects_call_re.pattern + r"\s*;", backend
    )
]
# The DL exclusion for sycl-kernel-bench lives in tools/CMakeLists.txt, not in
# the tool's own CMakeLists: bdc576c1c guarded the whole SYCL tool block, and
# 5423506c6 then deleted the now-dead inner `if (NOT GGML_BACKEND_DL)` from
# tools/sycl-kernel-bench/CMakeLists.txt. The property is unchanged -- the
# directory is not configured under GGML_BACKEND_DL -- only the site moved.
sycl_tools_dl_block_match = re.search(
    r"if \(GGML_SYCL AND NOT GGML_BACKEND_DL\)(.*?)endif\(\)", tools_cmake, re.S
)
# Empty when the guard itself is gone, so losing the guard reports as a named
# RED check rather than an extraction crash.
sycl_tools_dl_block = sycl_tools_dl_block_match.group(1) if sycl_tools_dl_block_match else ""


def _reset_moe_module_state_body(source):
    """Extract ggml_sycl_reset_moe_module_state()'s own body (not just a
    file-wide substring hit), so a mutant that only touches this function
    is what the predicate below actually depends on."""
    m = re.search(r"static void ggml_sycl_reset_moe_module_state\(\) \{.*?^}\n", source, re.S | re.M)
    return m.group(0) if m else ""


def _moe_hybrid_init_once_body(source):
    """Extract moe_hybrid_init_once()'s own body, so the swap-idiom check is
    scoped to the function that actually republishes the registries rather
    than any file-wide occurrence of the same two lines."""
    m = re.search(
        r"static void moe_hybrid_init_once\(ggml_backend_sycl_context & ctx, ggml_cgraph \* cgraph\) \{.*?^}\n",
        source, re.S | re.M)
    return m.group(0) if m else ""


def nodelete_moe_state_reset_ok(source, wrapper_source):
    """NODELETE-on-reset contract for the two module/model-bound MoE registries.

    (ggml-sycl.cpp line numbers below are as of fed0b58e2 -- re-verify with
    `cat ggml/src/ggml-sycl/ggml-sycl.cpp | grep -n <symbol>` if they drift;
    the function/symbol names, not the numbers, are what this predicate
    itself depends on.)

    What this proves: ggml_sycl_reset_moe_module_state() (called once, from
    module shutdown, immediately before shutdown_unified_cache() -- an exact
    two-line adjacency match, not merely earlier-in-file) still (a) calls
    install_fresh() -- the routine whose own comment documents that
    g_moe_expert_meta/g_expert_groups are "value-only and intentionally
    survive teardown" rather than being cleared in place -- and (b) the
    registries are still republished, not permanently stale, via the
    build-new-then-swap idiom this predicate finds scoped inside
    moe_hybrid_init_once(). Three structural anchors, each checked inside the
    specific function body that must contain it, replace the two removed
    literal g_moe_expert_meta.clear()/g_expert_groups.clear() calls that no
    longer exist anywhere in the file.

    What this does NOT prove, so a reader does not over-read a green here:
    it does NOT prove every reader of g_moe_expert_meta/g_expert_groups is
    gated on g_moe_hybrid_init_success[d] -- it is not; the read sites at
    ggml-sycl.cpp:3729, 3807, 4063, 5138, 5521, 5625, 6580, 6910, 6990, 7017
    and 7409 (is_expert_resident, and the direct
    iterations/uses of g_moe_expert_meta/g_expert_groups) take only the
    registries' own mutexes and read unconditionally, and
    g_moe_hybrid_init_success[dev] only gates whether moe_hybrid_init_once()
    re-runs on a given device, not whether the registries it publishes are
    trusted downstream. It also does NOT prove the success flag itself is
    immune to survivorship: at ggml-sycl.cpp:99259-99264,
    `!g_expert_groups.empty()` can be satisfied by a PRIOR model's
    un-swapped-out entries whenever the current call to
    moe_hybrid_init_once() returns without publishing (the dense-model early
    return at ggml-sycl.cpp:7671-7674, or the std::bad_alloc catch at
    ggml-sycl.cpp:7817-7819) -- a real gap in the production trust
    derivation, tracked as llama.cpp-maet and NOT fixed by this test change.
    """
    reset_body = _reset_moe_module_state_body(source)
    init_once_body = _moe_hybrid_init_once_body(source)
    return (
        "ggml_sycl_reset_moe_module_state()" in source
        and bool(reset_body)
        and "g_moe_live_discovery.install_fresh();" in reset_body
        and "g_moe_hybrid_init_success[d].store(false" in source
        and bool(init_once_body)
        and "g_moe_expert_meta.swap(new_expert_meta);" in init_once_body
        and "g_expert_groups.swap(new_expert_groups);" in init_once_body
        and "intentionally survive" in source
        and "g_expert_popularity.clear()" in source
        and "g_expert_predictors[d].reset()" in source
        and "ggml_sycl_reset_moe_module_state();\n    if (!ggml_sycl::shutdown_unified_cache())" in source
        and "NODELETE reload retained model-bound MoE state" in wrapper_source
    )


# Statement lines (code only, whitespace collapsed) that call a placement-plan owning reader, per file,
# including the four reader definitions and declarations themselves. An explicit list rather than a
# count: a raw literal count of this set drifted with prose (and with every unrelated edit), and a
# count cannot say WHICH reader a new site is. A new reader, or a changed statement, fails here and is
# reviewed against docs/design/sycl-canonical-memory-architecture.md before it is added (llama.cpp-qeld).
OWNING_READER_NAMES = (
    "global_placement_plan_owner",
    "coherent_placement_plan_owner",
    "coherent_cache_placement_plan_owner",
    "cache_placement_coherence",
    # llama.cpp-7hcy: a question about one model's weight or layer is answered from that model's plan.
    "model_placement_plan_owner",
    "weight_placement_plan_owner",
)
OWNING_READER_SITES = {
    "ggml/src/ggml-sycl/common.hpp": Counter({
        # llama.cpp-7hcy: the composite-MoE refusal asks the publication and the plan of the weight's own model, so
        # two loaded models only widen it.
        "if (is_composite_moe_weight && (ggml_sycl::coherent_placement_plan_owner(cache)->entries.size() != 0 ||": 1,
        "!ggml_sycl::weight_placement_plan_owner(tensor)->entries.empty())) {": 1,
        # Three weight facts, each one read of the owning model's plan held in plan_owner:
        # ggml_sycl_get_planned_weight_residency (885c7bd16), ggml_sycl_weight_is_planned_on_other_device
        # (169b25c42, llama.cpp-21jd) and ggml_sycl_get_planned_weight_layout (f20bb3a5c, llama.cpp-qhfp:
        # the layout the plan materialises, which supports_op asks before it admits a (type, layout) pair).
        "const auto plan_owner = ggml_sycl::weight_placement_plan_owner(tensor);": 3,
        "return !ggml_sycl::coherent_placement_plan_owner(cache)->entries.empty();": 1,
    }),
    "ggml/src/ggml-sycl/expert-prefetch.cpp": Counter({
        # hint_locked is the sole policy reader (b8bb8562 removed demand_load's second read).
        "if (!coherent_placement_plan_owner(cache)->entries.empty()) {": 1,
    }),
    "ggml/src/ggml-sycl/ggml-sycl.cpp": Counter({
        # call.plan in ggml_sycl_moe_stream_prepare: one coherent read of the device cache plan, held as the
        # shared_ptr for the op (828b9f6ab, llama.cpp-xod7; census pin llama.cpp-0730).
        "call.plan = ggml_sycl::coherent_cache_placement_plan_owner(call.cache);": 1,
        "return ggml_sycl::global_placement_plan_owner();": 1,
        "std::shared_ptr<const placement_plan> global_placement_plan_owner() noexcept {": 1,
        # 1 -> 4: with at most one published model the owner accessors answer with the publication
        # (llama.cpp-7hcy), twice in model_placement_plan_owner and once in weight_placement_plan_owner.
        "return global_placement_plan_owner();": 4,
        "std::shared_ptr<const placement_plan> model_placement_plan_owner(uint64_t model_id) noexcept {": 1,
        "std::shared_ptr<const placement_plan> weight_placement_plan_owner(const ggml_tensor * tensor) noexcept {": 1,
        "return model_placement_plan_owner(::ggml_sycl_weight_model_id(tensor));": 1,
        # A weight-less op during a load asks for no model, which is that load's candidate (llama.cpp-7hcy).
        "if (const auto loading = ggml_sycl::model_placement_plan_owner(0); !loading->entries.empty()) {": 1,
        # ggml_sycl_context_plan_owner: the model the context executes.
        "return ggml_sycl::model_placement_plan_owner(bound ? owner.model.value : 0);": 1,
        # The dense dispatch readers, each asking about one weight: the oneDNN PP gate, BF16 direct admission,
        # mul_mat_weight_resolves_to_host, the MoE all-experts-on-host and weight_executes_on_host queries, and
        # the weight operand of an op in op_layer_planned_on_host.
        "const auto owner = ggml_sycl::weight_placement_plan_owner(src0);": 1,
        "const auto plan = ggml_sycl::weight_placement_plan_owner(src0);": 1,
        "const auto plan_owner = ggml_sycl::weight_placement_plan_owner(src0);": 1,
        "const auto plan_owner = ggml_sycl::weight_placement_plan_owner(tensor);": 1,
        # ggml_sycl_weight_executes_on_host leaves residency unread off the storage once a plan is published, the
        # current one or the weight's own; op_layer_planned_on_host asks the weight operand's plan after its buffer
        # (llama.cpp-7hcy).
        "if (ggml_sycl_has_global_plan() || !ggml_sycl::weight_placement_plan_owner(tensor)->entries.empty()) {": 1,
        "plan_says_host(*ggml_sycl::weight_placement_plan_owner(op->src[s]));": 1,
        "std::shared_ptr<const placement_plan> coherent_placement_plan_owner(const unified_cache * cache) noexcept {": 1,
        "return ggml_sycl::coherent_placement_plan_owner(cache);": 1,
        "std::shared_ptr<const placement_plan> coherent_cache_placement_plan_owner(const unified_cache * cache) noexcept {": 1,
        "const auto plan_owner = ggml_sycl::coherent_cache_placement_plan_owner(cache);": 1,
        "const auto woq_plan_owner = ggml_sycl::coherent_cache_placement_plan_owner(cache);": 1,
        "placement_cache_read cache_placement_coherence(const unified_cache * cache) noexcept {": 1,
        "return cache_placement_coherence(cache).owner;": 1,
        # llama.cpp-mwmr: the expert loan device test's stage-refusal diagnostic (GGML_SYCL_PRIVATE_TESTING) names in
        # its failure message what direct staging checks, the plan coherence and the plan's entry count. Each is one
        # coherent read that decides only the message.
        "if (cache_placement_coherence(cache).coherence == placement_cache_coherence::TRANSIENT_MISMATCH) {": 1,
        "coherent_cache_placement_plan_owner(cache)->entries.size());": 1,
        # The expert evict device cases check, after each accepted evict and admit, that the device's cache holds the
        # published plan, since every copy to the device refuses without it: one coherent read that decides only the
        # case's verdict.
        "return cache_placement_coherence(fx.cache).coherence == placement_cache_coherence::MATCH;": 1,
        # test_iq4_move (ef17da49e4, GGML_SYCL_PRIVATE_TESTING) makes the same check after its one move: a coherent read
        # that decides only the fixture's verdict.
        "cache_placement_coherence(get_unified_cache_for_device(0)).coherence != placement_cache_coherence::MATCH) {": 1,
    }),
    "ggml/src/ggml-sycl/mmvq.cpp": Counter({
        "const auto plan_owner = ggml_sycl::coherent_cache_placement_plan_owner(route_cache);": 1,
    }),
    "ggml/src/ggml-sycl/unified-cache.cpp": Counter({
        "if (!ptr && !!coherent_cache_placement_plan_owner(this)->entries.empty()) {": 2,
        "!coherent_cache_placement_plan_owner(this)->entries.empty() ? 1 : 0, arena_active() ? 1 : 0,": 1,
        "if (!coherent_cache_placement_plan_owner(this)->entries.empty()) {": 1,
        "const bool skip_pool = !coherent_cache_placement_plan_owner(this)->entries.empty();": 1,
        "const auto owned_read = retained_read ? placement_cache_read{} : cache_placement_coherence(this);": 2,
        "const auto placement = cache_placement_coherence(this);": 5,
        # llama.cpp-mwmr took this from 1 to 2: loan_expert_triplet makes the coherence decision its host
        # registration makes, before anything is copied, so the registration cannot refuse once the device entries
        # are withdrawn. llama.cpp-sif1 took it to 3: refill_lent_triplet refuses an incoherent plan before it copies
        # a lent triplet back, as a direct stage would.
        "if (cache_placement_coherence(this).coherence == placement_cache_coherence::TRANSIENT_MISMATCH) {": 3,
        "if (!key_id.valid || cache_placement_coherence(this).coherence == placement_cache_coherence::TRANSIENT_MISMATCH) {": 1,
    }),
    "ggml/src/ggml-sycl/unified-cache.hpp": Counter({
        "std::shared_ptr<const placement_plan> global_placement_plan_owner() noexcept;": 1,
        "std::shared_ptr<const placement_plan> model_placement_plan_owner(uint64_t model_id) noexcept;": 1,
        "std::shared_ptr<const placement_plan> weight_placement_plan_owner(const ggml_tensor * tensor) noexcept;": 1,
        "std::shared_ptr<const placement_plan> coherent_placement_plan_owner(const unified_cache * cache) noexcept;": 1,
        "std::shared_ptr<const placement_plan> coherent_cache_placement_plan_owner(const unified_cache * cache) noexcept;": 1,
        "placement_cache_read cache_placement_coherence(const unified_cache * cache) noexcept;": 1,
    }),
}


def _site_key(line):
    """The census key of one code line: whitespace-normalised, and with the padding a stripped inline comment
    leaves just inside parentheses removed too, so `f( /* why */ x)` and `f(x)` are the same statement."""
    key = " ".join(line.split())
    return re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", key))


def _owning_reader_sites():
    sites = {}
    for path, text in placement_sources.items():
        code = _strip_cpp_comments(text)
        lines: Counter[str] = Counter()
        for name in OWNING_READER_NAMES:
            for match in re.finditer(re.escape(name) + r"\(", code):
                start = code.rfind("\n", 0, match.start()) + 1
                end = code.find("\n", match.start())
                lines[_site_key(code[start:end if end >= 0 else len(code)])] += 1
        if lines:
            sites[path] = lines
    return sites


# The wrapper reads in ggml-sycl.cpp (~170 call sites) are pinned as explicit per-statement site lists, like
# OWNING_READER_SITES above, and comment-blind (the previous raw count moved with prose alone:
# ggml_sycl_global_plan_owner( appears in two comments). The old pins were bare totals (117/13/14/25), so a
# reader swapped for another one in the same statement shape kept its count; per name, a changed statement
# or a moved call now fails here and is reviewed against docs/design/sycl-canonical-memory-architecture.md
# section 5 before the list is edited. A statement line that holds two wrapper names is counted once under
# each. History of the totals, for explaining the next delta: abecb785/90a3f2a/75883a6 (127+1-6-2 readers),
# f5f0d3758 (+1, kv_layer_on_device), oyfl (+2, AUTO-FA re-check), tsfl (+1, probe entry), glkg 8c8a0afae (-1),
# nsl3 reconciliation, y2zx (+1, dense overflow filter), 56805284f yx28 (+1, canonical `!cache ||` empty-plan
# guard in the all-device decode MUL_MAT_ID table builder); 119/14/12/26 at a882b9c2a, the last green tree
# before 64ec60199's pins drifted.
# llama.cpp-0730 re-pin: the xod7 owning-reader site above (828b9f6ab); 8e9e8e100 (5tdy) and 2cd86c5cd (7pvo) moved
# the wrapper statements: copying lookup_expert_placement forms and has_host_experts forms are gone, four
# single-load plan_owner readers (phase_plan_owner, sec_plan, count_planned_experts, all_experts_on_device) came in.
# merge/combined (rev-int-zhcn-r2 F4c): the MoE residency queries now resolve their plan through
# ggml_sycl_moe_plan_owner_for_device (one cache-then-global read in place of four open-coded ones), and
# ggml_sycl_ensure_moe_secondary_queues_for_plan republishes through ggml_sycl_cache_snapshot_empty and
# ggml_sycl_republish_current_plan_into_empty instead of re-reading the cache plan: 12 statement counts moved
# (mostly down) and one helper statement came in; no new reader kind, and none of the removed reads survives as
# an unowned one.
# llama.cpp-kjef: the auto-ubatch fit's ring term (ggml_sycl_hold_ring_uncovered) reads the published plan once,
# `const auto current`, to size the prefill ring the way the stream phase does; it reads the same snapshot the expert
# loan transaction reads, so no new reader kind, and the statement count under that name moves 4 -> 5.
# The legacy expert prestage left with the name-hash expert ranking, and six of these statements with it: its
# per-expert plan check and plan read, its secondary-device loop's three plan reads and its runtime switch's check.
# The MoE reorder temp buffer's reservation, which only that prestage read, took four more: its multi-card
# condition's two global-plan checks and two global-plan reads. The single-expert SOA upload, reachable only from an
# init-time preload nothing called, took three cache-plan statements: its plan check, its plan-and-name check and
# its per-expert device check.
# The per-tensor MoE expert preload that nothing called is gone, and its two cache plan reads (the non-empty test
# before its loop and the expert placement lookup inside it) with it; the live preload keeps its own.
# The NVFP4 resident decode route asks ggml_sycl_moe_plan_owner_for_device on every decode node, so that function
# fetches the cache's owner once and answers with that copy: its empty test and its return leave their two statements
# for one `const auto plan` (4 -> 3 and 1 -> 0, 1 -> 2); the same snapshot is read, so no new reader kind.
# llama.cpp-7hcy: with two models loaded the cache's and the publication's plan are the last published model's. The
# dense dispatch and scheduler reads moved to ggml_sycl_context_plan_owner() (a context, no weight) and to the owner
# accessors (OWNING_READER_SITES above): the two simple-consumer predicates and needs-secondary, the layer map's seed
# and its per-layer classification, mul_mat_weight_resolves_to_host, the MoE all-experts-on-host query and
# op_layer_planned_on_host. build_layer_device_map is gone.
INTERNAL_WRAPPER_SITES = {
    "ggml_sycl_cache_plan_owner": Counter({
        "(*ggml_sycl_cache_plan_owner(cache))": 1,
        "(*ggml_sycl_cache_plan_owner(cache)).moe_pp_soa_promoted;": 1,
        "(*ggml_sycl_cache_plan_owner(plan_cache)).multi_device;": 1,
        "(plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty());": 1,
        "auto cache_plan = ggml_sycl_cache_plan_owner(cache);": 1,
        "const auto phase_plan_owner = ggml_sycl_cache_plan_owner(cache);": 1,
        "const auto placement = (*ggml_sycl_cache_plan_owner(cache))": 5,
        # ggml_sycl_moe_plan_owner_for_device fetches the cache's owner once and answers with it: a decode node asks.
        # The third is the preload's room refusal, which reads the plan once for the figure it names.
        "const auto plan = ggml_sycl_cache_plan_owner(cache);": 3,
        "const auto plan_hybrid_owner = ggml_sycl_cache_plan_owner(plan_cache_hybrid);": 1,
        "const auto plan_owner = cache ? ggml_sycl_cache_plan_owner(cache) : nullptr;": 1,
        # Two of these are the preload's: one per tensor for the bulk decline and each expert's slot sizing, and one
        # for a DPAS rollback's restore, each fetched once for the tensor's experts rather than once per expert.
        "const auto plan_owner = ggml_sycl_cache_plan_owner(cache);": 9,
        "const auto plan_owner = ggml_sycl_cache_plan_owner(plan_cache);": 4,
        "const auto plan_owner = ggml_sycl_cache_plan_owner(route_cache);": 1,
        "const auto plan_ref_owner = ggml_sycl_cache_plan_owner(plan_cache);": 1,
        "const bool active_plan = plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty();": 1,
        "const bool has_placement_plan = route_cache && !ggml_sycl_cache_plan_owner(route_cache)->entries.empty();": 1,
        "const bool have_plan = !ggml_sycl_cache_plan_owner(cache)->entries.empty() && !tname.empty();": 2,
        "const bool plan_active = cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty();": 1,
        "const bool plan_preloaded = cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty();": 1,
        "const bool use_planner = plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty() &&": 1,
        "ggml_sycl_cache_plan_owner(cache)->count_planned_experts(src0->name, n_experts, device);": 1,
        "ggml_sycl_cache_plan_owner(cache)->is_on_device(dense_name, device);": 1,
        "ggml_sycl_configure_host_zones_for_plan(cache, device, ggml_sycl_cache_plan_owner(cache));": 1,
        "if (!cache || ggml_sycl_cache_plan_owner(cache)->entries.empty() || tensor->name[0] == '\\0') {": 1,
        "if (!cache || ggml_sycl_cache_plan_owner(cache)->entries.empty()) {": 11,
        "if (!cgraph || !cache || ggml_sycl_cache_plan_owner(cache)->entries.empty()) {": 2,
        "if (!ggml_sycl_cache_plan_owner(cache)->entries.empty() &&": 2,
        "if (!ggml_sycl_cache_plan_owner(cache)->entries.empty() && !dense_name.empty()) {": 2,
        "if (!route_cache || ggml_sycl_cache_plan_owner(route_cache)->entries.empty()) {": 1,
        "if (cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty()) {": 3,
        "if (plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty() && src0->name && src0->name[0] != '\\0') {": 1,
        "if (plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty()) {": 3,
        "in.has_placement_plan = cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty();": 1,
        "plan_cache_hybrid && !ggml_sycl_cache_plan_owner(plan_cache_hybrid)->entries.empty();": 1,
        "return cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty() &&": 1,
        "return cache && !ggml_sycl_cache_plan_owner(cache)->entries.empty();": 1,
        "return ggml_sycl_has_global_plan() || (plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty());": 1,
        # llama.cpp-5tdy: the all-experts-resident query reads the plan once through its owning shared_ptr.
        "return ggml_sycl_cache_plan_owner(cache)->all_experts_on_device(src0->name, n_experts, device);": 1,
        "return ggml_sycl_placement_plan_moe_needs_other_device((*ggml_sycl_cache_plan_owner(plan_cache)),": 1,
        "return ggml_sycl_placement_plan_needs_secondary_devices((*ggml_sycl_cache_plan_owner(plan_cache)));": 1,
        "static std::shared_ptr<const ggml_sycl::placement_plan> ggml_sycl_cache_plan_owner(": 2,
        "stream_plan_owner = cache ? ggml_sycl_cache_plan_owner(cache) : nullptr;": 1,
    }),
    "ggml_sycl_global_plan_owner": Counter({
        # The MoE inference buffers' sizing (ggml_sycl_moe_buffer_params_from_plan) reads the published plan once, at
        # the device's first graph, for the control layout whose total is the RUNTIME zone's planned MoE CONTROL term.
        # The second is the auto micro-batch trial's question about the draft model's room
        # (ggml_backend_sycl_planned_draft_room_fits), asked of the plan the rung just published (llama.cpp-wr5u).
        "const auto plan = ggml_sycl_global_plan_owner();": 2,
        "const auto plan_owner = ggml_sycl_global_plan_owner();": 2,
        # The hold-spill fit (ggml_sycl_hold_spill_fit) reads the published plan once for the explicit micro-batch it
        # placed, whose RUNTIME zone holds the planned compute term: the fit credits a buffer no larger at that rung.
        "const auto room_plan = ggml_sycl_global_plan_owner();": 1,
        "ggml_sycl_placement_plan_moe_needs_other_device((*ggml_sycl_global_plan_owner()), ctx.device);": 1,
        "ggml_sycl_placement_plan_needs_secondary_devices((*ggml_sycl_global_plan_owner()));": 1,
        "plan_known && ggml_sycl_placement_plan_needs_moe_secondary_devices((*ggml_sycl_global_plan_owner()));": 1,
        "return !ggml_sycl_global_plan_owner()->entries.empty();": 1,
        # 2 -> 3: ggml_sycl_context_plan_owner answers with the publication while at most one model is published;
        # op_layer_planned_on_host does the same in its two arms.
        "return ggml_sycl_global_plan_owner();": 3,
        "return plan_says_host(*ggml_sycl_global_plan_owner());": 2,
        "static std::shared_ptr<const ggml_sycl::placement_plan> ggml_sycl_global_plan_owner() {": 1,
    }),
    "ggml_sycl_global_plan_snapshot": Counter({
        # test_iq4_move (ef17da49e4, GGML_SYCL_PRIVATE_TESTING): the plan before and after one move, each held as the
        # shared_ptr it is compared by, so the first cannot be freed and its address reused by the second.
        "const auto before = ggml_sycl_global_plan_snapshot();": 1,
        "const auto now = ggml_sycl_global_plan_snapshot();": 1,
        "const auto active = ggml_sycl_global_plan_snapshot();": 1,
        # ef17da49e4: test_iq4_move holds the old snapshot and verifies it was replaced.
        "const auto before = ggml_sycl_global_plan_snapshot();": 1,
        "const auto now = ggml_sycl_global_plan_snapshot();": 1,
        # llama.cpp-mwmr took this from 3 to 4: the expert loan transaction's one acquire load, held for the whole
        # transaction as the runtime context transaction holds its own.
        "const auto current = ggml_sycl_global_plan_snapshot();": 5,  # llama.cpp-kjef: +1, the ring helper
        # llama.cpp-sif1: the refill device case reads the plan its first refill published, to tell which triplet
        # came back and which is still lent.
        "const auto first = ::ggml_sycl_global_plan_snapshot();": 1,
        "const auto lifecycle_owner = ggml_sycl_global_plan_snapshot();": 1,
        # llama.cpp-mwmr: the expert loan device cases (GGML_SYCL_PRIVATE_TESTING) read the publication they started
        # under, the plan they published, and what the loan published after it; the refusal cases compare pointer
        # identity to show a refused loan published nothing. llama.cpp-sif1 took `published` from 4 to 8: the fixture's
        # lent_triplets and readmitted helpers read the current plan, and the two refill cases read the publication a
        # refused or cancelled refill must leave in place. It then took it to 9: the case for a loan refused without
        # host zones reads the publication that loan must leave in place. It then took it to 12: the fixture's still_lent
        # helper reads the current plan, and the once-per-decode-graph and unpreparable-triplet cases read the
        # publication a skipped refill and a refill that moved nothing must leave in place. llama.cpp-pu8v took it to
        # 14 and `now` to 2: test_expert_loan_and_refill_stop_on_a_missing_entry reads the publication a loan refused
        # "not resident" and a refill that dropped a triplet "not lent" must leave in place, and then reads the current
        # plan to show the dropped triplet is still on the host.
        # 2 -> 5: the padded, file-mapped and block-completing admit cases read the plan an accepted admit published.
        # 5 -> 8: the evict cases that refill after an evict, swap in one call and refuse an evict beside an admit
        # read the plan the call published, to show which side each triplet ended on.
        # 8 -> 10: the evict landing helper reads each evicted member's target and host backing in the current plan,
        # and the shared-storage case reads the plan its call published to show the refused triplet still on the
        # device.
        "const auto now = ::ggml_sycl_global_plan_snapshot();": 10,
        # 14 -> 15: the fixture's lent_bytes_are helper reads the current plan to show which bytes are lent.
        # 15 -> 16: test_expert_loan_on_a_mapping_plan_publishes_its_lent_members_as_pinned reads the published plan in
        # its members_read helper, to show each lent member's backing and the plan's mapped staging source before the
        # loan, while lent and after the refill. A test-only reader of the same snapshot the loan transaction publishes.
        # 16 -> 20: the padded, file-mapped and block-completing admit cases read the publication an admit starts from,
        # and the busy admit case's refusal check reads the one a refused admit must leave in place.
        # 20 -> 21: the case that admits from a host copy shorter than the tensor reads the publication its refusal
        # must leave in place.
        # 21 -> 25: the evict cases read the publication a call starts from: the one-evict and shared-storage cases
        # show an accepted call replaced it, and the just-admitted and lent cases show a BUSY evict left it in place.
        # 25 -> 26: the evict into a host zone without room reads the publication its BUSY refusal must leave in place.
        # 26 -> 27: the pointer-table lease case reads the publication its loan replaces, to show the loan left that
        # plan's entries as they were.
        "const auto published = ::ggml_sycl_global_plan_snapshot();": 27,
        # llama.cpp-sif1: the unpreparable-triplet case reads the publication a refill into a full WEIGHT zone must
        # leave in place, and shows it does.
        "const auto before_full = ::ggml_sycl_global_plan_snapshot();": 1,
        "if (::ggml_sycl_global_plan_snapshot().get() != before_full.get() ||": 1,
        "const auto published = ggml_sycl_global_plan_snapshot();": 1,
        "const auto snapshot = ggml_sycl_global_plan_snapshot();": 2,
        "found = ::ggml_sycl_global_plan_snapshot();": 1,
        "ggml_sycl_publish_plan_locked(ggml_sycl_global_plan_snapshot());": 1,
        # One check per call that must publish nothing, that it left the publication in place: the loan refused
        # without host zones, the loan refused inside a graph, the probe, the loan and the evict refused under a live
        # host entry (one check after both calls), the loan refused for shared storage, the refill with nothing to do,
        # the refill a loan cancelled, a boundary with no decode graph since the refill, a refill whose only triplet
        # was dropped, the busy admit case's BUSY admits (one check in its helper), the admit from a host copy shorter
        # than the tensor, and the two BUSY evicts right after an admit, the first for whichever hold it meets and
        # the second, after the copy's retention drained, for the retiring host entries alone.
        "if (::ggml_sycl_global_plan_snapshot().get() != published.get()) {": 13,
        # An accepted evict publishes a plan with the triplet on the host, so the case that evicts one resident
        # triplet shows the publication changed.
        "if (::ggml_sycl_global_plan_snapshot().get() == published.get()) {": 1,
        # The evict a loan made BUSY published nothing, kept the triplet's device entries and left the ledger alone,
        # in one condition. 1 -> 2: the evict into a host zone without room, BUSY, shows the same in one condition.
        ("if (::ggml_sycl_global_plan_snapshot().get() != published.get() || "
         "test_evict_device_entries(fx, 0, 0) != 3 ||"): 2,
        # The expert swap driver's boundary reads the published plan once, to rebuild its view of the plan when a
        # publication it was not built from appears: the snapshot the named move publishes, so no new reader kind.
        "const std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> snap = ggml_sycl_global_plan_snapshot();": 1,
        # llama.cpp-pu8v: test_expert_loan_and_refill_stop_on_a_missing_entry checks, in one condition each, that the
        # refused loan and the refill that dropped a triplet published nothing and left the request and the ledger
        # as they must be.
        "if (::ggml_sycl_global_plan_snapshot().get() != published.get() ||": 2,
        # llama.cpp-mwmr: the expert loan transaction re-checks the publication's identity under
        # g_tensor_inventory_mutex before it lends, with the lifecycle row check after the ||.
        "if (ggml_sycl_global_plan_snapshot().get() != current.get() ||": 1,
        "if (ggml_sycl_global_plan_snapshot().get() != current.get()) {": 3,
        # llama.cpp-sif1: the cancelled-refill case shows a prompt-phase boundary re-admits nothing and publishes
        # nothing.
        "if (remaining != 0 || ::ggml_sycl_global_plan_snapshot().get() != published.get()) {": 1,
        "return candidate ? candidate : ggml_sycl_global_plan_snapshot();": 1,
        "static std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> ggml_sycl_global_plan_snapshot() {": 1,
    }),
    "ggml_sycl_context_plan_owner": Counter({
        "static std::shared_ptr<const ggml_sycl::placement_plan> ggml_sycl_context_plan_owner(": 1,
        "const auto plan_owner = ggml_sycl_context_plan_owner(ctx);": 3,
        "const auto plan_owner = ggml_sycl_context_plan_owner(&ctx);": 2,
    }),
    "ggml_sycl_has_global_plan": Counter({
        # llama.cpp-jn7l: the planned MoE prompt condition moved from the compute entry into
        # ggml_sycl_moe_prompt_runs_direct, which the entry and ggml_sycl_split_may_be_recorded both ask.
        "return (ggml_sycl_has_global_plan() || ggml_sycl_planner_authoritative_residency_active(device)) &&": 1,
        "const bool has_host_inputs = ggml_sycl_has_global_plan() && ggml_sycl_graph_has_host_inputs(cgraph);": 1,
        "const bool plan_known = ggml_sycl_has_global_plan();": 1,
        "gpu_prefix_end < 0 && !(ggml_sycl_has_global_plan() && ggml_sycl_graph_has_host_inputs(cgraph)) &&": 1,
        "if (!ggml_sycl_has_global_plan() || !plan_owner->has_dense_entry(tensor_name)) {": 1,
        # Asks only whether any plan is published, before residency would be read off the storage (llama.cpp-7hcy).
        "if (ggml_sycl_has_global_plan() || !ggml_sycl::weight_placement_plan_owner(tensor)->entries.empty()) {": 1,
        "if (ggml_sycl_has_global_plan() && ggml_sycl_graph_has_host_inputs(cgraph) &&": 1,
        "if (ggml_sycl_has_global_plan() || has_runtime_plan() || g_moe_multi_gpu_active.load(std::memory_order_acquire)) {": 1,
        "if (ggml_sycl_has_global_plan()) {": 2,
        "if (use_sycl_graph && cached_is_decode && ggml_sycl_has_global_plan() && ggml_sycl_graph_has_host_inputs(cgraph)) {": 1,
        "return ggml_sycl_has_global_plan() &&": 2,
        "return ggml_sycl_has_global_plan() ||": 1,
        "return ggml_sycl_has_global_plan() || (plan_cache && !ggml_sycl_cache_plan_owner(plan_cache)->entries.empty());": 1,
        "return ggml_sycl_has_global_plan();": 1,
        "return ggml_sycl_onednn_pp_placement_for(ggml_sycl_has_global_plan() ? plan_owner.get() : nullptr);": 1,
        "static bool ggml_sycl_has_global_plan() {": 1,
    }),
}


def _wrapper_sites():
    code = _strip_cpp_comments(backend)
    sites = {}
    for name in INTERNAL_WRAPPER_SITES:
        lines: Counter[str] = Counter()
        for match in re.finditer(re.escape(name) + r"\(", code):
            start = code.rfind("\n", 0, match.start()) + 1
            end = code.find("\n", match.start())
            lines[_site_key(code[start:end if end >= 0 else len(code)])] += 1
        sites[name] = lines
    return sites


# The preload's definition, not its forward declaration: without the brace the lazy match starts at the declaration
# and ends at the next column-0 brace a few lines on, so a check of the preload would read none of its body.
_preload_match = re.search(r"static void ggml_sycl_preload_model_weights\(\)\s*\{.*?\n\}", backend, re.S)
preload_body = _preload_match.group(0) if _preload_match else ""


def _definition_body(source, signature):
    """The brace body of the definition starting with signature, comments stripped; empty when absent."""
    active = _strip_cpp_comments(source)
    start = active.find(signature)
    return _balanced_body(active, active.find("{", start)) if start >= 0 else ""


def kv_room_copies_ok(source):
    queue_body = _definition_body(source, "static sycl::queue * ggml_sycl_kv_room_queue(int device)")
    copy_body = _definition_body(source, "bool ggml_backend_sycl_kv_room_copy(")
    wait_body = _definition_body(source, "bool ggml_backend_sycl_kv_room_wait(")
    failed_since = "ggml_sycl_async_failure_since(ctx->room_cursor)"
    # a copy is refused, not queued, once a command on the device has failed
    refusal = re.search(r"if \([^{;]*" + re.escape(failed_since) + r"[^{;]*\) \{\s*return false;", copy_body)
    return (
        "ggml_sycl_execution_queue_for_device(device)" in queue_body
        and "is_in_order()" in queue_body
        and "queue_state::recording" in queue_body
        and refusal is not None
        and 0 <= copy_body.find("lock(g_sycl_graph_compute_mutex)")
        < copy_body.find("ggml_sycl_kv_room_queue(ctx->device)")
        < refusal.start()
        < copy_body.find("size, *queue)")
        # the wait's own answer is the failure latch, read after the wait
        and 0 <= wait_body.find("ggml_sycl_kv_room_queue(ctx->device)")
        < wait_body.find("ext_oneapi_submit_barrier()")
        < wait_body.find("wait_and_throw()")
        < wait_body.find("return !" + failed_since + ";")
    )


def kv_room_recordings_wired(source):
    wire_body = _definition_body(source, "static void llama_context_wire_kv_room(")
    hook_body = _definition_body(wire_body, "room->set_drop_recordings(")
    return (
        '"ggml_backend_sycl_graph_invalidate"' in wire_body
        and "recorders.emplace_back(backend.get(), invalidate);" in wire_body
        and "room->set_drop_recordings([recorders]()" in wire_body
        and re.search(
            r"for \(const auto & \[backend, invalidate\] : recorders\) \{\s*"
            r'invalidate\(backend, "kv-decode-room-release"\);',
            hook_body,
        )
        is not None
    )


# The graph is that of the largest step of a stay, a check batch with every row an output: a smaller one passes every
# host test, and only costs a new plan at each change of the row count.
def kv_room_reserved_in_room_form(source):
    body = _definition_body(source, "void llama_context::reserve_kv_room(")
    return re.search(r"room->set_form\(LLAMA_KV_FORM_ROOM\);\s*reserved\s*=\s*graph_reserve\(\s*"
                     r"llama_kv_room_steps::MAX_ROWS\s*,\s*1\s*,\s*llama_kv_room_steps::MAX_ROWS\s*,", body) is not None


# The backend's side of the decode KV room. test-kv-region-registry drives the slot table and the hold, not their
# callers, and no test without a device reaches these, so each is pinned in the source. Comments already stripped.
def _kv_decode_room_claims(active, llama_active):
    def body(signature):
        start = active.find(signature)
        return _balanced_body(active, active.find("{", start)) if start >= 0 else ""

    slot_alloc = body("static ggml_sycl::kv_region_handle ggml_sycl_kv_decode_room_slot_alloc(")
    room_open = body("static void ggml_sycl_kv_decode_room_open(")
    pending = body("static size_t ggml_sycl_kv_decode_room_pending_bytes(")
    slots_held = body("static bool ggml_sycl_kv_decode_room_slots_held(")
    pending_slots = body("static std::vector<size_t> ggml_sycl_kv_decode_room_pending_slot_bytes(")
    multi_stream = re.search(r"if\s*\(\s*!serves\s*\)\s*\{[^{}]*?return;\s*\}", room_open)
    return {
        "the KV capacity takes off a decode KV room no context holds yet": re.search(
            r"const\s+size_t\s+room\s*=\s*ggml_sycl_kv_decode_room_pending_bytes\(\s*plan\s*,\s*device\s*\)\s*;\s*"
            r"capacity\s*=\s*capacity\s*>\s*room\s*\?\s*capacity\s*-\s*room\s*:\s*0\s*;",
            body("static size_t ggml_sycl_kv_capacity_live(")) is not None,
        "the scratch hold's pending KV includes the decode KV room": re.search(
            r"const\s+size_t\s+kv_pending\s*=[^;]*\+\s*ggml_sycl_kv_decode_room_pending_bytes\(\s*next_plan\s*,"
            r"\s*ctx->device\s*\)\s*;",
            body("static ggml_sycl_txn_result ggml_sycl_run_runtime_context_transaction(")) is not None,
        "a held decode KV room is not taken off again":
            "static_cast<bool>(ggml_sycl_kv_decode_room_hold(device).held())" in slots_held
            and "ggml_sycl_kv_decode_room_slots_held(device)" in pending
            and "ggml_sycl_kv_decode_room_slots_held(device)" in pending_slots,
        "a context with more streams opens no decode KV room":
            "serves      = ggml_sycl::kv_decode_room_serves(" in room_open
            and multi_stream is not None
            and multi_stream.start() < room_open.find("ggml_sycl::kv_decode_room_table::reserve("),
        "the planner asks for a decode KV room only for an architecture that builds one": re.search(
            r"ggml_sycl::kv_decode_room_wanted_cells\(\s*std::getenv\(\s*\"GGML_SYCL_KV_DECODE_ROOM\"\s*\)\s*,"
            r"\s*inventory->kv_decode_room_arch\s*\)", active) is not None
            and re.search(r"inventory\.kv_decode_room_arch\s*=\s*llama_kv_room_arch\(\s*arch\s*\)\s*;",
                          llama_active) is not None,
        "a decode KV room buffer gives its slot back":
            "room_table->vacate(room_slot);" in body("~ggml_backend_sycl_buffer_context() {"),
        "an ended context releases the decode KV room":
            "ggml_sycl_kv_decode_room_drop(device, context_id);"
            in body("ggml_backend_sycl_context::~ggml_backend_sycl_context()")
            and "ggml_sycl_kv_decode_room_drop_ended(ticket.context_id.value);"
            in body("ggml_backend_sycl_execution_context_finish_drain(")
            and "ggml_sycl_kv_decode_room_drop_ended(context.value);"
            in body("ggml_backend_sycl_execution_context_close_if_idle(")
            and "ggml_sycl_kv_decode_room_drop(device, context_id);"
            in body("static void ggml_sycl_kv_decode_room_drop_ended("),
        "the decode KV room's slots are device memory":
            "constraints.must_device = true;" in re.sub(r"[ \t]+=", " =", slot_alloc)
            and "constraints.forbid_vram_zone_spill = true;" in slot_alloc,
    }


backend_active = _strip_cpp_comments(backend)
llama_active = _strip_cpp_comments(llama)
context_class_body = _definition_body((root / "src/llama-context.h").read_text(), "struct llama_context {")
context_cpp = _strip_cpp_comments((root / "src/llama-context.cpp").read_text())
context_memory_creates = list(re.finditer(r"(?<![A-Za-z0-9_])memory\.reset\(model\.create_memory\([^;]*;", context_cpp))
# Only the state-excess comparison may come between a create and its wiring: test-sycl-load-measure-source keeps
# that comparison right after the memory.
context_memory_wire = re.compile(
    r"\s*(?:#if[^\n]*\n\s*if \([^\n]*\)\s*\{\s*llama_context_sycl_warn_state_excess\([^;]*;\s*\}\s*#endif\s*)?"
    r"llama_context_wire_kv_room\(memory\.get\(\), backends\);")

checks = {
    "full slot token": re.search(r"struct SlotToken\s*\{\s*uint32_t\s+slot", hpp) is not None
    and "uint64_t generation" in hpp,
    "immutable publication": "std::shared_ptr<const ModelState>" in hpp,
    "two phase finish": all(
        x in hpp
        for x in (
            "COMMITTING",
            "ROLLING_BACK",
            "TEARING_DOWN",
            "prepare_end",
            "finalize_end",
            "prepare_teardown",
        )
    ),
    "checked IDs": "class CheckedCounter" in hpp and "ID_EXHAUSTED" in cpp,
    "explicit nested transaction": "enter_nested(LoadTxnId" in hpp,
    "abort default guard": "hooks.end(txn, false" in llama,
    "noncopyable guard": re.search(
        r"llama_model_sycl_loading_guard\(const llama_model_sycl_loading_guard\s*&\)\s*=\s*delete", llama
    ) is not None,
    "explicit outer success": "sycl_model_loading_guard.finish(true)" in llama,
    "no-alloc success": "if (ml.no_alloc)" in llama
    and "sycl_model_loading_guard.finish(true)" in llama,
    "generation-safe teardown": "hooks.unload(token)" in llama,
    "no legacy llama guard": "ggml_backend_sycl_set_model_loading(" not in llama,
    "public null-output result": "GGML_SYCL_LIFECYCLE_NULL_OUTPUT" in public
    and "model != nullptr" in backend,
    "C boundary catches": backend.count("catch (...)") >= 3,
    "full owner host rows": "ggml_sycl_release_host_weight_extras_for_owner" in backend,
    "mutation hooks": all(
        x in hpp for x in ("M1_SKIP_GENERATION", "M2_NESTED_COMMIT", "M3_CLEAR_POISON")
    ),
    "durable terminal identities": "tombstone_limit_" not in hpp
    and "txns_ is the durable terminal identity table" in cpp,
    "waiters refind by id": "current = txns_.find(id.value)" in cpp,
    "quarantine never live": cpp.count("model_phase::QUARANTINED") >= 3,
    "committing teardown busy": "BUSY, token" in cpp,
    "immutable full plan candidate": all(
        x in backend
        for x in (
            "lifecycle_stage_placement_plan",
            "lifecycle_publish_placement_plan",
            "lifecycle_abort_placement_plan",
        )
    ),
    "keyed transaction-local load candidate": "thread_local std::vector<candidate_binding> candidate_bindings" in cpp
    and "global_registry().bound_candidate()" in backend
    and "registry->bind_candidate(result.txn)" in backend
    and "registry_.unbind_candidate(txn_)" in backend
    and "g_load_candidate_txn_id" not in backend
    and "ggml_sycl_publish_plan_locked(have_plan ? plan_snapshot : nullptr)" not in backend
    and "ggml_sycl_reset_model_load_scratch_state(true)" in backend
    and "lifecycle_stage_no_placement_plan(g_sycl_plan_load_effect_txn" in backend
    and "if (!ggml_sycl::vram_arena_enabled())" in backend,
    "explicit exact activation": "ggml_backend_sycl_activate_model_plan" in public
    and "lifecycle_select_placement_plan" in backend
    and "ggml_backend_sycl_set_runtime_context_for_model" in public,
    "serialized coherent publication": all(
        x in backend
        for x in (
            "g_tensor_inventory_mutex",
            "ggml_sycl_publish_plan_locked",
            "set_placement_plan_snapshot(publication.participates[i] ? snapshot : nullptr)",
            "atomic_store_explicit(&g_placement_publication, snapshot",
        )
    ),
    "globally checked publication IDs": "lifecycle_next_plan_publication_id" in cache_hpp
    and "next == UINT64_MAX" in (root / "ggml/src/ggml-sycl/unified-cache.cpp").read_text()
    and "g_provisional_plan_version" not in backend,
    "single-load cross-TU coherent owners": all(
        name in cache_hpp
        for name in (
            "global_placement_plan_owner",
            "coherent_placement_plan_owner",
            "coherent_cache_placement_plan_owner",
        )
    )
    and "for (int attempt" not in backend
    and "global_second" not in backend,
    "no unsafe global placement readers": not legacy_global_re.search(
        placement_production
    ),
    "no unsafe cache placement readers": not legacy_cache_re.search(
        placement_production
    ),
    "global census positive control": len(legacy_global_re.findall(census_fixture))
    == 2,
    "cache census positive control": len(legacy_cache_re.findall(census_fixture)) == 1,
    "exact owning reader call census": _owning_reader_sites() == OWNING_READER_SITES,
    "exact internal wrapper census": _wrapper_sites() == INTERNAL_WRAPPER_SITES,
    "cache snapshot pointer identity validation": "lifecycle_plan_snapshot_matches(authority, cached)"
    in backend
    and "authority.get() == cache.get()" in cache_hpp
    and "authority->version == cache->version" not in cache_hpp,
    "raw snapshot reader exact allowlist": raw_snapshot_reader_allowlist_ok(placement_sources, backend),
    "raw snapshot writer whitelist": raw_snapshot_writer_allowlist_ok(placement_sources, backend),
    "same snapshot cache publication": backend.count(raw_snapshot_publication_writer) == 1
    and _sites_in_function(_strip_cpp_comments(backend), raw_snapshot_publication_writer,
                           "ggml_sycl_publish_prepared_plan_locked") == 1,
    "no cache plan reference accessor": "get_placement_plan(" not in cache_hpp
    and "get_placement_plan_owner(" not in cache_hpp,
    "transactional model runtime update": "g_runtime_external_lease" in backend
    and "g_runtime_update_succeeded" in backend
    and "if (!backend || !backend->context || n_ctx == 0)" in backend,
    "runtime ownership CAS": "lifecycle_replace_placement_plan(current, immutable)" in backend
    and "auto next_kv_info = current->kv_info" in backend
    and "next->kv_info       = next_kv_info" in backend
    and "registry.acquire_live_update(current_token)" in backend
    and "live_update_guard::~live_update_guard()" in cpp,
    "provisional exhaustion is typed": "ggml_sycl_placement_publication_exhausted" in backend
    and "GGML_ABORT(\"[SYCL-PLAN] placement publication ID exhausted\")" not in backend,
    "global owner has no cache dependency": "return ggml_sycl::global_placement_plan_owner();" in backend,
    "hot global owner one atomic load": _required_match(
        r"global_placement_plan_owner\(\) noexcept \{(?P<body>.*?)\n\}", backend, re.S
    ).group("body").count("atomic_load_explicit")
    == 1,
    "abort reset preserves authority": "ggml_sycl_reset_model_load_scratch_state(true)" in backend
    and "if (!preserve_placement_authority)" in backend,
    "production publisher primitive": "publish_cache_first_global_last(" in backend
    and "publish_cache_first_global_last(" in cache_hpp
    and "publish_cache_first_global_last(" in (root / "tests/test-sycl-tensor-placement.cpp").read_text(),
    "global cache aliases aggregated": "publication.caches" in backend
    and re.search(r"publication\.participates\[i\]\s*=\s*publication\.participates\[i\]\s*\|\|", backend),
    "KV allocation retains one lifecycle owner": (
        lambda body: body.count("ggml_sycl_global_plan_snapshot()") == 1
        and "g_placement_kv_info" not in body
        and "g_model_n_layer" not in body
        and "ggml_sycl_cache_plan_owner" not in body
    )(
        _required_match(
            r"tiered_kv_buft_alloc_buffer\(.*?\n\}", backend, re.S
        ).group(0)
    ),
    "cache decisions retain one coherence read": all(
        (root / "ggml/src/ggml-sycl/unified-cache.cpp").read_text().count(token) >= count
        for token, count in (
            ("planned_materialization_allowed(\"direct_stage", 3),
            ("__func__, &placement", 3),
            ("const placement_cache_read * retained_read", 2),
        )
    ),
    "snapshot owns KV geometry": "placement_kv_info                     kv_info" in cache_hpp
    and "uint32_t                              model_n_layer" in cache_hpp
    and "auto next_kv_info = current->kv_info" in backend,
    "publish replacement before reclaim": re.search(
        r"ggml_sycl_teardown_owner_effects.*?ggml_sycl_publish_plan_locked\(restoration.snapshot\).*?"
        r"ggml_sycl_release_model_slot_resources\(owner\)", backend, re.S
    )
    is not None,
    "explicit cache mismatch state": all(
        name in cache_hpp for name in ("MATCH", "GENUINE_NO_PLAN", "TRANSIENT_MISMATCH")
    )
    and (root / "ggml/src/ggml-sycl/unified-cache.cpp").read_text().count(
        "placement_cache_coherence::TRANSIENT_MISMATCH"
    )
    >= 7,
    "atomic dying cache bit": "unified_cache_set_live_model_mask(live_after)"
    not in backend,
    "candidate-only publication accounting": "publication_from_plan" in backend
    and ("cache->" + "get_placement_plan().weight_host_bytes") not in backend,
    "latest live restoration": "global_registry().latest_live()" in backend
    and "explicit_no_plan"
    in (root / "ggml/src/ggml-sycl/unified-cache.hpp").read_text(),
    "plan deletion on teardown": "lifecycle_erase_placement_plan" in backend,
    "dead metadata preallocated": "dead_.emplace" in cpp
    and cpp.index("dead_.emplace")
    < cpp.index("model->second.phase = model_phase::TEARING_DOWN"),
    "rollback effect replay": "error::EFFECT_FAILED" in cpp
    and "poisoned_after_prepare" in cpp,
    "begin_graph binding lock acquired once": begin_graph_body.count("g_execution_backend_binding_mutex") == 1
    and "ggml_sycl_execution_expected_participants_locked" in begin_graph_body,
    "expected participants follows covered device remaps": "binding->covered_devices.begin()" in expected_participants_locked_body
    and "backend->device" not in expected_participants_locked_body,
    "for_each backend callback holds no state lock": "execution_state_mutex" not in for_each_bound_backend_body,
    "rollback guard is noexcept": "~owner_rollback_guard() noexcept" in owner_rollback_guard_body
    and any(m.group("owner") == "owner"
            for m in abort_owner_effects_call_re.finditer(owner_rollback_guard_body)),
    "rollback cleanup failpoint is guarded and exported": "g_test_fail_next_abort_owner_effects_cleanup" in backend
    and 'strcmp(name, "ggml_backend_sycl_test_fail_next_abort_owner_effects_cleanup")' in backend,
    "rollback cleanup stays nonthrowing and preserves closed reset": "ggml_sycl_abort_owner_effects_cleanup_stage_maybe_throw()" in abort_owner_effects_noexcept_body
    and abort_owner_effects_noexcept_body.count("catch (...)") >= 6
    and "ggml_sycl_reset_model_load_scratch_state(true);" in abort_owner_effects_noexcept_body,
    # The owner census is exact, in this file's usual style: the three sites are
    # textually near-identical, so only a census sees an abort issued against the
    # wrong token at one of them.
    "explicit abort propagates cleanup failure": sorted(
        m.group("owner") for m in cleanup_ok_sites
    ) == ["result.token", "ticket.token", "ticket.token"]
    and all(
        re.search(r"registry->finalize_(?:end|cleanup)\([^;]*?cleanup_ok",
                  backend[m.end():m.end() + 400])
        and "ggml_sycl_enqueue_quarantined_result(" in backend[m.end():m.end() + 400]
        for m in cleanup_ok_sites
    )
    and "const auto failed = registry->finalize_end(ticket, cleanup_ok);" in backend
    and "ggml_sycl_enqueue_quarantined_result(*registry, failed, model);" in backend,
    "drain batch stores no backend pointers": "ggml_backend_sycl_context * backend" not in extract_control_host_allocs_body
    and "std::vector<ggml_sycl_execution_bound_backend_pin> bound_backends;" in extract_control_host_allocs_body
    and "ggml_sycl_execution_pin_bound_backends_locked(ticket->context_id.value)" in extract_control_host_allocs_body
    and "std::lock_guard<std::mutex> binding_lock(g_execution_backend_binding_mutex);" in extract_control_host_allocs_body,
    "execution unbind/seal/quarantine/complete snapshot under mutex": backend.count("ggml_sycl_take_execution_state_snapshot(ctx)") >= 4
    and "ctx->execution_state_mutex" in backend,
    "destructor waits before unbind": backend_destructor_body.index("qptrs[dev][s]->wait()")
    < backend_destructor_body.index("ggml_sycl_execution_abort_and_release_graph(this);")
    < backend_destructor_body.index("ggml_sycl_execution_unbind_backend(this);"),
    "centralized quarantine enqueue helper": "static void ggml_sycl_enqueue_quarantined_result" in backend
    and backend.count("ggml_sycl_enqueue_quarantined_result(") >= 5,
    "finalize poison authority": "poisoned_after_prepare" in cpp
    and "validate_end" in hpp,
    "serialized concurrent teardown": "item.second.phase == model_phase::TEARING_DOWN"
    in cpp,
    # llama.cpp-mwmr took the coherence count from 9 to 10: loan_expert_triplet's pre-copy coherence decision.
    # llama.cpp-sif1 took it to 11: refill_lent_triplet's pre-copy coherence decision.
    "retained cache coherence decisions": cache_cpp.count("cache_placement_coherence(this)") == 11
    and cache_cpp.count("planned_materialization_allowed(\"direct_stage_") == 3
    and cache_cpp.count("__func__, &placement") == 3
    and "unpin(key, layout, &placement)" in cache_cpp,
    "runtime update lease blocks teardown": "prepare_live_update" in hpp
    and "live_update_serials" in hpp
    and "current->second.live_update_count == 0" in cpp
    and "model_phase::DRAINING_UPDATES" in cpp,
    "update tickets exact one-shot": "next_live_update_serial == 0" in cpp
    and "entry.live_update_serials[index] != ticket.serial" in cpp
    and "--entry.live_update_count" in cpp,
    "fallible pre-finalize restoration": backend.index("teardown_owner_effects(owner)")
    < backend.index("finalize_teardown(ticket, true)"),
    "busy quarantine queues before defer": backend.index("if (!ggml_sycl_quarantine_enqueue(token))")
    < backend.index("registry.defer_quarantine(owner)"),
    "three phase commit publication before LIVE": backend.index("ggml_sycl_publish_prepared_plan_locked(prepared_publication)")
    < backend.index("registry->finalize_end(ticket, true, publication"),
    "DL early and late inventory planning parity": "ggml_backend_sycl_stage_load_inventory_plan" in public
    and "hooks.stage_inventory(&inventory, &envelope, early)" in llama
    and "defined(GGML_BACKEND_DL)" in llama
    and "llama_model_sycl_compute_early_plan(ml, *this, use_mlock, __func__)" in llama
    and "ggml_backend_reg_get_proc_address(reg, \"ggml_backend_sycl_stage_load_inventory_plan\")" in llama
    and "strcmp(name, \"ggml_backend_sycl_stage_load_inventory_plan\")" in backend
    and "llama_model_sycl_set_late_inventory(ml, *this, use_mlock, __func__)" in llama
    and "sycl_model_loading_guard.txn.id != 0 && has_sycl_weight_buft" in llama
    and "if (sycl_model_backend && ml.use_mmap)" in llama
    and "disabling mmap for SYCL weight layout upload" in llama
    and (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text().count(
        "ggml_backend_sycl_stage_load_inventory_plan)(&inventory, &envelope"
    ) >= 2,
    "DL allocation and metadata parity": all(
        f'LOAD_SYCL_PROC({field}, "{name}")' in (root / "src/llama-model-loader.cpp").read_text()
        for field, name in (
            ("weights_evictable", "ggml_backend_sycl_weights_evictable"),
            ("host_buffer_type_for_device", "ggml_backend_sycl_host_buffer_type_for_device"),
            ("register_host_weight", "ggml_backend_sycl_register_host_weight_tensor"),
            ("register_identity", "ggml_backend_sycl_register_weight_identity"),
            ("try_register_usage", "ggml_backend_sycl_try_register_weight_usage"),
        )
    )
    and "defined(GGML_BACKEND_DL)" in (root / "src/llama-model-loader.cpp").read_text()
    and "sycl_hooks.host_buffer_type_for_device(dev)" in (root / "src/llama-model-loader.cpp").read_text()
    and "sycl_hooks.register_host_weight" in (root / "src/llama-model-loader.cpp").read_text()
    and "allow_host_buft_with_mmap = true" in (root / "src/llama-model-loader.cpp").read_text()
    and "final_sycl_hooks.reg && final_sycl_hooks.weights_evictable" in
        (root / "src/llama-model-loader.cpp").read_text()
    and "sycl_hooks.register_identity" in (root / "src/llama-model-loader.cpp").read_text()
    and "sycl_hooks.try_register_usage" in (root / "src/llama-model-loader.cpp").read_text()
    and "ggml_backend_sycl_register_weight_usage" not in
        (root / "src/llama-model-loader.cpp").read_text()
    and "LOAD_SYCL(ggml_backend_sycl_register_weight_usage)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "LOAD_SYCL(ggml_backend_sycl_try_register_weight_usage)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and all(f'strcmp(name, "{name}")' in backend for name in (
        "ggml_backend_sycl_weights_evictable",
        "ggml_backend_sycl_host_buffer_type",
        "ggml_backend_sycl_host_buffer_type_for_device",
        "ggml_backend_sycl_register_host_weight_tensor",
        "ggml_backend_sycl_register_weight_identity",
        "ggml_backend_sycl_register_weight_usage",
        "ggml_backend_sycl_try_register_weight_usage",
    )),
    "CPU speculative lifecycle cancellation": "sycl_model_loading_guard.cancel()" in llama
    and "if (has_sycl_weight_buffer)" in llama
    and "if (sycl_model_backend)" in llama
    and "rc == GGML_SYCL_LIFECYCLE_EFFECT_FAILED && rollback_token.model_id != 0" in llama
    and "for (int i = 0; i < 40; ++i)" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "authority_before_cpu_cancels" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "load effects drain before end": "struct load_effect_lease" in hpp
    and "test_fail_next_load_effect_allocation" in hpp
    and "load-effect-allocation-failure" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text()
    and "acquire_load_effect" in cpp
    and "load_effect_serials.empty()" in cpp
    and "load-effect-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text()
    and "load-effect-abort-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text()
    and "cache-effect-abort-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text()
    and "planning-effect-abort-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text()
    and "identity-effect-abort-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text(),
    "planning and identity hold exact effects": backend.count("registry.acquire_load_effect(registry.bound_candidate())") >= 3
    and "const auto token = effect.owner" in backend
    and "plan_effect_scope" in backend
    and "g_sycl_plan_load_effect_txn" in backend,
    "parser-supported event catch boundary":
        "static void ggml_backend_sycl_event_record(ggml_backend_t backend, ggml_backend_event_t event) {" in backend
    and "static void ggml_backend_sycl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {" in backend
    and "event_record(ggml_backend_t backend, ggml_backend_event_t event) try" not in backend,
    "host registration uses one leased owner": "load_effect_lease effect" in backend
    and "const auto owner = effect.owner" in backend
    and backend.count("sycl_host_weight_extra_entry new_entry{ tensor, extra, owner }") == 1,
    "exact model-scoped weight identity": "ggml_sycl_owner_name_key" in backend
    and "g_sycl_weight_identities_by_name.find(ggml_sycl_owner_name_key" in backend
    and "ggml_sycl_erase_weight_identities_for_owner" in backend
    and "register_identity(tensor" in (root / "src/llama-model-loader.cpp").read_text()
    and (root / "src/llama-model-loader.cpp").read_text().index("register_identity(tensor") <
        (root / "src/llama-model-loader.cpp").read_text().index("register_host_weight(selected_final_dev"),
    "CPU classified before lifecycle begin": "resolved_sycl_weight_owner" in llama
    and "this->n_gpu_layers() > 0" in llama
    and "params.tensor_buft_overrides" in llama
    and "sycl_tensor_override" in llama
    and "llama_model_sycl_loading_guard sycl_model_loading_guard(resolved_sycl_weight_owner" in llama
    and "if (sycl_model_loading_guard.active)" in llama,
    "final override device metadata": "selected_final_buft" in (root / "src/llama-model-loader.cpp").read_text()
    and "selected_final_dev" in (root / "src/llama-model-loader.cpp").read_text()
    and "llama_model_loader_sycl_hooks_for(selected_final_dev)" in
        (root / "src/llama-model-loader.cpp").read_text(),
    "host rows filtered before dereference": "ggml_sycl_host_row_authorized" in backend
    and "candidate->load_txn_id" in backend
    and "candidate.value" not in backend
    and backend.count("if (!ggml_sycl_host_row_authorized(entry.second.owner))") >= 2
    and "if (!ggml_sycl_host_row_authorized(it->second.owner))" in backend,
    "finisher effects authorize synchronous preload": "struct finisher_effect_scope" in hpp
    and "acquire_finisher_effect(ticket)" in backend
    and "bound_finisher_effect()" in cache_cpp
    and "finisher_effect_serials.empty()" in cpp
    and "finisher-effect-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text(),
    "host cache registration uses exact guard":
        cache_cpp.count("bool unified_cache::register_host_") >= 2
    and cache_cpp.count("stamp_pending_owner(old->second, load_effect_guard)") >= 2
    and cache_cpp.count("stamp_pending_owner(cache_entry, load_effect_guard)") >= 2,
    "preload retains candidate identity": "const auto   preload_plan_snapshot = ggml_sycl_identity_plan_snapshot()" in backend
    and "ggml_sycl_scoped_alloc_rollback" in backend
    and preload_body != ""
    and "ggml_sycl_global_plan_snapshot()" not in preload_body
    and "SYCL host expert registration failed during preload" in backend
    and "SYCL host weight registration failed during preload" in backend
    and "dense_alloc_guard" in backend
    # A SYCL_Mapped expert is served in place and allocates nothing, so the preload declares the owning mem_handle
    # first and the branch that copies assigns the allocation to that same local (design 5efe §4.3).
    and re.search(r"\bggml_sycl::mem_handle\s+host_owner\s*;.*?(?<![\w.>])host_owner\s*=\s*"
                  r"ggml_sycl_host_expert_alloc\s*\(\s*device\s*,\s*expert_size\s*\)\s*;", preload_body,
                  re.S) is not None,
    "cache reuse stamps exact bound transaction": "void * unified_cache::try_get_cached_with_event(" in cache_cpp
    and cache_cpp.count("load_effect_guard = acquire_bound_load_effect()") >= 12
    and "stamp_pending_owner(entry_it->second, load_effect_guard)" in cache_cpp
    and "stamp_pending_owner(it->second, load_effect_guard)" in cache_cpp
    and "load_effect_state::FAILED" in cache_cpp,
    "nested loading requires exact outer ownership":
        "llama_model_sycl_loading_guard sycl_loading_guard(sycl_model_backend, sycl_model_loading_guard.txn)" in llama
    and "const bool sycl_model_backend = sycl_model_loading_guard.txn.id != 0 && has_sycl_weight_buft" in llama
    and "if (sycl_model_backend)" in llama
    and "if (ml.no_alloc)" in llama
    and "defined(GGML_USE_SYCL) || defined(GGML_BACKEND_DL)" in llama,
    # The host bufts' alloc_buffer delegates to one shared allocator (design 5efe section 4.4), so both bodies are
    # read, and the device statement is matched across the alignment the formatter gives it.
    "exact-device host allocation": "ggml_backend_sycl_host_buffer_type_for_device" in public
    and re.search(r"\breq\.device\s*=\s*exact_device;", _required_match(
        r"static ggml_backend_buffer_t ggml_sycl_host_buft_alloc\(.*?\n\}", backend, re.S
    ).group(0)) is not None
    and all("get_current_device_id()" not in _required_match(sig + r"\(.*?\n\}", backend, re.S).group(0) for sig in (
        r"ggml_backend_sycl_host_buffer_type_alloc_buffer",
        r"static ggml_backend_buffer_t ggml_sycl_host_buft_alloc",
    )),
    "DL KV and compute parity": all(f'strcmp(name, "{name}")' in backend for name in (
        "ggml_backend_sycl_kv_buffer_type_from_dev",
        "ggml_backend_sycl_push_kv_layer_mask_from_dev",
        "ggml_backend_sycl_host_compute_buffer_type",
        "ggml_backend_sycl_cpu_offload_compute_buffer_type",
        "ggml_backend_sycl_cpu_offload_available",
    ))
    and "llama_kv_cache_sycl_hooks_for" in (root / "src/llama-kv-cache.cpp").read_text()
    and "llama_recurrent_sycl_kv_buft" in (root / "src/llama-memory-recurrent.cpp").read_text()
    and "llama_context_sycl_compute_procs" in (root / "src/llama-context.cpp").read_text()
    and "hooks.device_index" in (root / "src/llama-context.cpp").read_text()
    and "hooks.has_active_plan" in (root / "src/llama-context.cpp").read_text(),
    "zero owner skips SYCL context activation": "if (owner.model_id == 0 || owner.load_txn_id == 0)" in
    (root / "src/llama-context.cpp").read_text(),
    "no global host registry clear on load": "Host-weight rows are exact-owner state" in backend
    and "ggml_sycl_release_host_weight_extras(ggml_sycl_host_weight_release_mode::release_registry_refs);" not in
        _required_match(r"ggml_sycl_model_loading_effects\(.*?\n\}", backend, re.S).group(0),
    "bound transaction uses exact effect admission": "const auto txn      = registry.bound_candidate()" in cache_cpp
    and "registry.acquire_load_effect(txn)" in cache_cpp
    and "lifecycle_find_candidate_placement_plan(effect.owner.load.value)" in cache_cpp,
    "direct cache tests link lifecycle authority": sycl_cmake.count("model-lifecycle.cpp") >= 6,
    "DL excludes only incomplete direct-source cache fixtures": all(
        re.search(r"if \(NOT GGML_BACKEND_DL\)\s+add_executable\(" + re.escape(target), sycl_cmake)
        for target in (
            "test-unified-cache-fast-path",
            "test-mem-handle-eviction",
            "test-sycl-runtime-alloc",
        )
    )
    and all(name in sycl_cmake for name in (
        "test-sycl-lifecycle-load-txn",
        "test-sycl-lifecycle-runtime-host",
        "test-sycl-lifecycle-runtime-wrapper",
        "test-sycl-module-dlopen",
        "test-sycl-lifecycle-public-api",
    ))
    and "add_subdirectory(sycl-kernel-bench)" in sycl_tools_dl_block
    and "set(TARGET sycl-kernel-bench)" in sycl_bench_cmake
    and "sycl-mxfp4-source-line-probe" in sycl_bench_cmake,
    "DL unload drains module state before dlclose": "ggml_backend_shutdown" in
        (root / "ggml/src/ggml-backend-reg.cpp").read_text()
    and "ggml_backend_sycl_shutdown" in backend
    and "g_watchdog_thread.detach()" not in (root / "ggml/src/ggml-sycl/common.cpp").read_text()
    and "unlocked tombstone load/enumeration overlap" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "ggml_backend_unload_checked(reg)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "DL SYCL module has private CPU traits and no CPU linkage":
        re.search(r"if \(NOT GGML_BACKEND_DL\).*?target_link_libraries\(ggml-sycl PRIVATE ggml-cpu\).*?endif",
                  (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text(), re.S)
    and 'if (backend STREQUAL "ggml-cpu")' not in (root / "ggml/src/CMakeLists.txt").read_text()
    and "add_library(${backend} MODULE ${ARGN})" in (root / "ggml/src/CMakeLists.txt").read_text()
    and "ggml_sycl_get_type_traits_cpu" in
        (root / "ggml/src/ggml-sycl/cpu-traits-support.cpp").read_text()
    and "RTLD_NOW | RTLD_LOCAL" in (root / "tests/test-sycl-module-dlopen.cpp").read_text(),
    "host registration insertion faults roll back": "fail_next_host_registration_insert_.exchange(false)" in cache_cpp
    and "test_host_registration_initial_insert_failures" in
        (root / "tests/test-sycl-reset-model-weight-lease-preserve.cpp").read_text(),
    "all direct mirrors carry transaction ownership": len(re.findall(
        r"pending_load_txn_id\s*=\s*load_effect_guard\.load_txn_id\(\)", cache_cpp)) >= 4,
    "expert resolution consumes lease snapshots": "from_weight_lease_locked" not in resolve_expert_body
    and resolve_expert_body.count("from_weight_lease_snapshot") == 2
    and "test_expert_abort_after_resolve_snapshot" in
        (root / "tests/test-sycl-reset-model-weight-lease-preserve.cpp").read_text(),
    "non-authoritative teardown preserves exact publication":
    "const bool owns_publication" in backend
    and "if (owns_publication)" in backend
    and "ggml_sycl_global_plan_snapshot()" in backend,
    "runtime context rejects foreign registry before mutation":
    "GGML_SYCL_LIFECYCLE_FOREIGN_BACKEND" in public
    and "ggml_backend_dev_backend_reg(backend->device) != ggml_backend_sycl_reg()" in exact_runtime_body
    and exact_runtime_body.index("return GGML_SYCL_LIFECYCLE_FOREIGN_BACKEND") <
        exact_runtime_body.index("registry.prepare_live_update(token)"),
    "runtime context snapshots and revalidates execution binding":
    "std::lock_guard<std::mutex> binding_lock(g_execution_backend_binding_mutex);" in exact_runtime_body
    and "auto binding_it = g_execution_backend_bindings.find(backend_ctx);" in exact_runtime_body
    and "exec_state = ggml_sycl_execution_snapshot_locked(backend_ctx);" in exact_runtime_body
    and "if (binding_it->second->context_id != exec_state.context_id)" in exact_runtime_body
    and "backend_ctx->execution_context_id != exec_state.context_id" in exact_runtime_body,
    "weight usage ABI wrapper and status mutation hold exact load effect":
    "void ggml_backend_sycl_register_weight_usage" in backend
    and "bool ggml_backend_sycl_try_register_weight_usage" in backend
    and "(void) ggml_backend_sycl_try_register_weight_usage" in backend
    and "acquire_load_effect(registry.bound_candidate())" in register_usage_body
    and "catch (...)" in register_usage_body
    and "usage-effect-abort-drain" in (root / "tests/test-sycl-lifecycle-load-txn.cpp").read_text(),
    "raw snapshot descendants cannot escape their reader function": not _raw_snapshot_escape_failures(backend),
    "retirement helpers cannot release storage before gated erase": not _retirement_storage_release_failures(cache_cpp),
    "lease result snapshots storage ownership": "std::shared_ptr<void> storage_owner" in cache_hpp
    and re.search(r"result\.storage_owner\s*=\s*entry\.storage_owner", cache_cpp)
    and "fresh.storage_owner = std::move(result.storage_owner)" in
        (root / "ggml/src/ggml-sycl/mem-handle.cpp").read_text()
    and "from_weight_lease_snapshot" in (root / "ggml/src/ggml-sycl/cpu-dispatch.cpp").read_text(),
    "external host registrations remain borrowed": "non_owning_external_host = !allocation_owner" in cache_cpp
    and "test_external_host_registration_never_freed" in
        (root / "tests/test-sycl-reset-model-weight-lease-preserve.cpp").read_text(),
    "no parser-breaking shared-owner defaults": "std::shared_ptr<void> allocation_owner = {}" not in cache_hpp,
    "cache-owned preload allocation lifetime": "allocation_released_via_owner" in cache_hpp
    and "ggml_sycl_transfer_alloc_owner" in backend
    and "leased_storage_owner_" in (root / "ggml/src/ggml-sycl/mem-handle.hpp").read_text()
    # Abort first withdraws and destroys direct mirror leases outside both map
    # locks. Canonical entries are then retired; finalize refuses to erase (and
    # therefore refuses to drop storage_owner) until every lease is gone and
    # any ready event is terminal. An eager storage_owner.reset() here would
    # regress that ordering.
    and cache_abort_body.index("released.reset();") < cache_abort_body.index("cache_lock(rw_mutex_)")
    and cache_abort_body.index("transition_to_retired_locked(pair.first, entry)") < cache_abort_body.index("finalize_retired_entries_locked()")
    and "entry.storage_owner.reset()" not in cache_abort_body
    and "entry.in_use_count.load() != 0" in cache_finalize_retired_body
    and "entry.ready_event.get_info<sycl::info::event::command_execution_status>()" in cache_finalize_retired_body
    and "if (!complete)" in cache_finalize_retired_body
    and "erase_entry_locked(it)" in cache_finalize_retired_body,
    "abort removes exact pending cache ownership": "direct_expert_entries_.erase(it)" in cache_cpp
    and "direct_weight_entries_.erase(it)" in cache_cpp
    and "entry.owner_mask != 0" in cache_cpp
    and "non_owning_external_host" in cache_cpp,
    "transaction-scoped cache ownership promotion": "pending_load_txn_id" in cache_hpp
    and "test_shared_entry_exact_two_owner_unload" in
        (root / "tests/test-sycl-reset-model-weight-lease-preserve.cpp").read_text()
    and "test_unrelated_thread_entry_not_claimed" in
        (root / "tests/test-sycl-reset-model-weight-lease-preserve.cpp").read_text()
    and "pair.second.pending_load_txn_id != load_txn_id" in cache_cpp
    and "acquire_bound_load_effect" in cache_cpp
    and "registry.acquire_load_effect(txn)" in cache_cpp
    and "g_pending_load_txn_id" not in cache_cpp
    and "unified_cache_note_model_load_abort" in backend
    and "unified_cache_note_model_load_end(ticket.token.owner.slot, ticket.token.load.value)" in backend,
    "DL context model-bound route": "llama_context_sycl_runtime_proc" in
    (root / "src/llama-context.cpp").read_text()
    and "ggml_backend_reg_get_proc_address" in (root / "src/llama-context.cpp").read_text()
    and "runtime_context_fn(backend.get(), token" in (root / "src/llama-context.cpp").read_text(),
    "durable quarantine reaper": all(
        x in backend
        for x in (
            "g_sycl_quarantine_queue",
            "g_sycl_quarantine_queue.take_all",
            "g_sycl_quarantine_queue.enqueue",
            "model_quarantine_token",
        )
    ),
    "late poison cleanup authority": "cleanup_required" in hpp
    and "finalize_cleanup" in cpp,
    "exact quarantine validation": "is_quarantined" in hpp
    and "tokens_[i] == token" in cpp
    and "operator==(ModelToken a, ModelToken b)" in hpp,
    "no all-device graph sweep": "release_graph_replay_leases_all_devices"
    not in backend,
    "bounded quarantine shutdown": "quarantine_drain_shutdown" in backend
    and "max_passes" in backend,
    "dynamic model lifecycle callbacks": "hooks.begin" in llama
    and "hooks.end" in llama
    and "hooks.unload" in llama
    and "static const llama_model_sycl_lifecycle_hooks" not in llama
    and "ggml_backend_reg_get_proc_address" in llama
    and "defined(GGML_BACKEND_DL)" in llama,
    "backend destructor admission tail": backend.index("delete backend;")
    < backend.rindex("global_registry().release_backend_context();")
    and "test_block_backend_context_release" in hpp
    and "checked unload crossed final backend destructor tail" in
        (root / "ggml/src/ggml-sycl/tests/test-model-lifecycle-runtime.cpp").read_text(),
    "runtime wrapper uses private seam object only for static test builds":
        "target_link_libraries(test-sycl-lifecycle-runtime-wrapper PRIVATE ggml ${CMAKE_DL_LIBS})" in sycl_cmake
        and "ggml-sycl-private-fixtures" in sycl_cmake
        and "GGML_SYCL_PRIVATE_TESTING=1" in sycl_cmake
        and "ordinary ggml-sycl DSO remains" in sycl_cmake,
    "registry builtins initialize after object construction": "ggml_backend_registry() = default" in registry_backend
    and "void register_builtin_backends()" in registry_backend
    and "ggml_backend_reg_dev_count_unchecked(reg, &count)" in registry_backend
    and "ggml_backend_reg_dev_get_unchecked(reg, i, &device)" in registry_backend
    and "device->reg != reg" not in registry_backend
    and registry_backend.index("const bool is_new = existing == backends.end()")
        < registry_backend.index("backends.reserve(backends.size() + (is_new ? 1 : 0))")
    and "reactivation_rollback_guard" in registry_backend
    and "builtin_init_state::INITIALIZING && builtin_owner == std::this_thread::get_id()" in registry_backend
    and "reg.register_builtin_backends();" in registry_backend
    and "generic registry tombstone/failure fixture" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "initial_reg_count < 2 || ggml_backend_reg_by_name(\"SYCL\") == nullptr" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "commit failure retains device tombstone identity": "Keep staged device identities linked to their REMOVED" in registry_backend
    and "published_entry->state = ggml_backend_reg_state::REMOVED" in registry_backend,
    "pre-registry buffer adoption and durable events": "ggml_backend_refresh_buffer_lifecycle" in backend_base
    and "adoption_candidate" in backend_base
    and "g_live_events" in backend_base
    and "legacy_v2_event_layout" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "sizeof(legacy_v2_event_layout) == sizeof(ggml_backend_event)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "pre_registry_buffer" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "live backend event did not block checked unload" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "registry name tombstone cache and controlled staging bypass": "ggml_backend_reg_name_unchecked" in backend_base
    and "g_registry_cached_name" in backend_base
    and "ggml_backend_registry_cached_name" in registry_backend
    and "std::string              cached_name" in registry_backend
    and "(*found)->cached_name.c_str()" in registry_backend
    and "Entry names are copied at staging and never mutated" in registry_backend
    and "const auto begin = g_registry_begin.load" in backend_base
    and "ggml_backend_reg_name_unchecked(reg)" in registry_backend
    and "!tombstoned_name" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "base-safe lifecycle admission function table": "ggml_backend_set_registry_lifecycle" in backend_base
    and "g_registry_begin.load" in backend_base
    and "ggml_backend_registry_begin_call(reg)" not in backend_base
    and "ggml_backend_set_registry_lifecycle(&lifecycle_iface)" in registry_backend,
    "callbacks outside registry lock": "mutable std::mutex" in registry_backend
    and "Stage all plugin-owned metadata while mutation admission remains closed" in registry_backend
    and "Resolver is plugin code too" in registry_backend
    and "active_calls" in registry_backend
    and "cv.wait_for(lock, active_call_drain_timeout" in registry_backend
    and "mutable std::recursive_mutex" not in registry_backend
    and "module_operation_mutex" in registry_backend
    and "hook-contended load did not fail closed or enumeration blocked" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "post-hook logical reload retry failed" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "barrier models a cross-thread dependency" in registry_backend,
    "NODELETE MoE state reset": nodelete_moe_state_reset_ok(
        backend, (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()),
    "process pinned raw handle lifetime": "Generic raw-handle policy: pin" in registry_backend
    and "dl_pin_library(handle.get(), path)" in registry_backend
    and "g_backend_raw_handle_leases" not in registry_backend
    and "g_dl_pinned_paths.count(key)" in backend_dl
    and backend_dl.count("g_dl_pinned_paths.insert(key)") == 2,
    "explicit registry tombstones": all(
        token in registry_backend for token in (
            "ggml_backend_reg_state::ACTIVE",
            "ggml_backend_reg_state::UNLOADING",
            "ggml_backend_reg_state::HIDDEN_FAILED",
            "ggml_backend_reg_state::REMOVED",
            "Never make\n            // this identity discoverable again",
        )
    ),
    "bounded stable enumeration and raced null": "g_backend_reg_enumeration.clear()" in registry_backend
    and "g_backend_dev_enumeration.clear()" in registry_backend
    and "state != ggml_backend_reg_state::ACTIVE" in registry_backend
    and "count snapshots captured before removal" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "optional unload hooks cannot throw across C API": registry_backend.count("catch (...)") >= 10
    and "resolver_failed" in registry_backend
    and "cancel_noexcept" in registry_backend,
    "predictor ownership reset precedes cache shutdown": backend.index("ggml_sycl_reset_moe_module_state();\n    if (!ggml_sycl::shutdown_unified_cache())")
    > 0
    and "test_allocate_predictor_scores" in backend
    and "unified_alloc_validate_registry(-1, \"module-reload-clean\")" in backend,
    "reload validation does not create invalid caches": "active_devices = std::min(ggml_sycl_info().device_count" in cache_cpp
    and "tracked = arena_non_weight_used_locked(d)" in cache_cpp
    and "Validation is observational: never create a cache" in cache_cpp,
    "cache exit path makes no device lookup": not _shutdown_path_lookup_failures(cache_cpp, cache_hpp, device_pool_hpp),
    "explicit arena shutdown releases registered chunks":
        "alloc_registry::instance().release_registered(c.ptr, [&] {" in cache_cpp
    and "sycl::free(c.ptr, arena_queue_->get_context())" in cache_cpp
    and "pre-destroy queue drain failed" in cache_cpp
    and "logical unload retained device memory" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "explicit cache ownership drain": "shutdown_shared_context_queues();" in cache_cpp
    and "g_live_arena_chunks.fetch_sub" in cache_cpp
    and "unified_cache_shutdown_state_clean()" in cache_cpp
    and "explicit shutdown invariant failed after owner teardown" in cache_cpp
    and "arena chunk remained registered after unregister" in cache_cpp
    and "Destroyed %zu chunk(s), released %.1f MB" in cache_cpp
    and "unified_cache_shutdown_state_clean()" in backend,
    "shutdown cleanup uses non-recursive cache snapshots": "runtime_allocation_owner_snapshot" in cache_cpp
    and "capture_runtime_allocation_owner_snapshot()" in cache_cpp
    and "runtime_allocation_owned_by_cache_snapshot" in cache_cpp
    and "canonical mem_handle destruction can" in cache_cpp
    and cache_cpp.index("owner_snapshot = capture_runtime_allocation_owner_snapshot();",
                         cache_cpp.index("bool unified_cache_shutdown_state_clean()"))
        < cache_cpp.index("return unified_cache_shutdown_retryable_postconditions_clean(owner_snapshot);",
                          cache_cpp.index("bool unified_cache_shutdown_state_clean()"))
    and "runtime allocation registry still populated at shutdown boundary" in cache_cpp,
    "backend construction publish rollback": "g_test_fail_next_backend_publish" in backend
    and "auto ctx = std::make_unique<ggml_backend_sycl_context>(device)" in backend
    and backend.index("auto sycl_backend = std::make_unique<ggml_backend>")
    < backend.index("g_backend_context_by_device[device].push_back(ctx.get())")
    # Per-device publication is an ordered vector registry: construction must
    # finish before append, and the injected failure must run only after the
    # exact appended row is visible to rollback.
    and backend.index("g_test_fail_next_backend_publish.exchange(false")
    < backend.index("auto sycl_backend = std::make_unique<ggml_backend>")
    < backend.index("g_backend_context_by_device[device].push_back(ctx.get())")
    and "backend construction failure leaked publication or admission" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "ggml_backend_t failed_backend = ggml_backend_sycl_init(0)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "atomic shutdown reservation": "reserve_shutdown()" in hpp
    and "shutdown_reserved_" in hpp
    and "backend_context_count_" in hpp
    and "global_registry().reserve_shutdown()" in backend
    and 'strcmp(name, "ggml_backend_sycl_can_unload")' in backend
    and 'strcmp(name, "ggml_backend_sycl_cancel_unload")' in backend
    and 'named_can_unload = ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_can_unload")'
        in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "ggml_backend_cancel_unload" in
        (root / "ggml/src/ggml-backend-reg.cpp").read_text()
    and "ggml_backend_complete_unload" in
        (root / "ggml/src/ggml-backend-reg.cpp").read_text()
    and "const auto settle_state" in registry_backend,
    "exhaustive saveable mutation and buffer callback admission": module_proc_inventory_ok
    and buft_callback_inventory_ok
    and buffer_callback_inventory_ok
    and "durable_owners" in registry_backend
    and "owner_lease" in backend_base
    and "ggml_backend_buffer_set_type" in backend_base
    and "ggml_backend_buffer_set_type(buffer, buft)" in backend
    and "consume_production_owner" in backend_base
    and backend_base.index("buffer_production_guard production(buft->device)")
        < backend_base.index("buft->iface.alloc_buffer(buft, size)")
    and "buffer_production_guard production(device)" in backend_base
    and "Underlying buffers already hold durable owners" in backend_base
    and "ggml_backend_buffer_clear_owner(result)" in backend_base
    and "live_owner_state::TRANSFERRING" in backend_base
    and "uint64_t epoch" in backend_base
    and "found->second.epoch != epoch" in backend_base
    and "pre_registry_buffer" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "live backend event did not block checked unload" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "remaining host-compute buffer lost durable ownership" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "sycl_module_admission_state::RETRY_CLOSED" in backend
    and "g_sycl_module_admission_cv.wait_for" in backend
    and backend.index("global_registry().reserve_shutdown()") < backend.index("g_sycl_module_admission_cv.wait_for")
    and "mutation drain timed out: calls=%zu txn=%llu models=%llu contexts=%llu" in backend
    and "g_sycl_module_shutdown_started = true" in backend
    and "if (!g_sycl_module_shutdown_started" in backend
    and "Reconcile the internal Registry gate" in backend
    and "CALL_SYCL(ggml_backend_sycl_model_load_end)(aborted, false, nullptr)" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "if (!module_guard) return GGML_SYCL_LIFECYCLE_LOAD_BUSY" in backend
    and "ggml_backend_sycl_test_admission_snapshot" in backend
    and "ggml_backend_sycl_test_shutdown_owner_census" in backend
    and "ggml_backend_sycl_test_shutdown_runtime_alloc_census" in backend
    and "ggml_backend_test_active_calls" in registry_backend
    and "shutdown reservation check failed: reserved=%d begin_rc=%d" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text().count(
        "saved_model_load_begin(&stale_txn) != GGML_SYCL_LIFECYCLE_LOAD_BUSY") == 5
    and "ggml_backend_prepare_reactivate" in backend
    and "ggml_backend_commit_reactivate" in backend
    and "ggml_backend_finalize_reactivate" in backend
    and "ggml_backend_rollback_reactivate" in backend
    and "ggml_backend_sycl_test_seed_global_runtime_pinned_owners" in backend,
    "completion, callback, arena retry and renamed DSO coverage": "shutdown_completed_" in hpp
    and "complete_shutdown()" in backend
    and "ggml_backend_commit_reactivate" in backend
    and "device_call_guard" in (root / "ggml/src/ggml-backend.cpp").read_text()
    and "failure-window saved model-load procedure" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "dirty shutdown retry lost retained cache owners: before=%llu dirty=%llu active_before=%llu active_dirty=%llu chunks_before=%llu chunks_dirty=%llu" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "dirty shutdown retry retained runtime allocation owners: total=%llu host=%llu cache_owned=%llu offload=%llu ptr=0x%llx size=%llu owner=%s device=%lld" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "runtime_alloc_census_after_dirty[0] != runtime_alloc_census_after_dirty[2]" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "retained owner retry did not clear owner census" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "retained owner retry did not clear runtime allocation census" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "saved buffer-type path allocated after completed unload" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "reactivation staging failure published or reopened module" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "measured_cache_drop" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "GGML_SYCL_RENAMED_RUNTIME_MODULE" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text(),
    "layer-stream teardown releases only the dying model's own working set":
        # Owner-gated via the ATOMIC primitive. release_if_owner() decides and
        # releases under one owner_transition_mutex_; the old two-step
        # (owner() compare, then shutdown()) left a window a concurrent load
        # could slip through.
        "ggml_sycl::get_layer_stream_manager(device).release_if_owner(dying)" in backend
        # The owner-blind form must NOT be how a single model is retired.
        # Positive-controlled: this clause fires against f8b3f6099, where the
        # teardown loop still ended in `mgr.shutdown();`.
        and "mgr.shutdown()" not in backend
        # Non-creating lookup must precede the creating one (get_layer_stream_manager
        # try_emplaces, so an unfiltered loop fabricates managers).
        and backend.index("ggml_sycl::layer_streaming_active(device)") <
            backend.index("ggml_sycl::get_layer_stream_manager(device).release_if_owner(dying)")
        # ...and it must sit inside the EXACT-OWNER teardown path, immediately
        # before the slot release, not in some later general cleanup.
        and "release_if_owner(dying);\n        }\n        ggml_sycl_release_model_slot_resources(owner);" in backend,
    "layer-stream working set is dropped at module shutdown":
        # The only one of the module-shutdown drops that owns DEVICE memory. A
        # manager still holding its buffer_handles_ presents live allocations to
        # shutdown_unified_cache(), which then throws "SYCL unified cache arena
        # release failed". g_layer_managers is never erased and the static
        # destructor runs AFTER the cache is gone, so nothing else covers it.
        # The literal presence checks come first so a deleted drop reports as a
        # named failure instead of tracebacking out of the whole gate.
        "ggml_sycl::get_layer_stream_manager(device).shutdown();" in backend
        and "ggml_sycl_reset_canonical_checksums();" in backend
        and "ggml_sycl_reset_moe_module_state();" in backend
        # It must sit BESIDE the other two drops, bracketed between them: after
        # the checksum drop and before the MoE reset, which the "predictor
        # ownership reset precedes cache shutdown" clause pins immediately
        # against shutdown_unified_cache(). Landing it between those two would
        # break that adjacency instead.
        and backend.index("ggml_sycl_reset_canonical_checksums();")
            < backend.index("ggml_sycl::get_layer_stream_manager(device).shutdown();")
            < backend.index("ggml_sycl_reset_moe_module_state();")
        # Unconditional shutdown(), not the exact-owner release_if_owner()
        # above: at module teardown there is no owner left for whom the working
        # set could be preserved. Behind the non-creating pre-filter, because
        # get_layer_stream_manager() try_emplaces and an unfiltered loop would
        # fabricate a working set on every device.
        and "if (!ggml_sycl::layer_streaming_active(device)) {\n"
            "            continue;\n"
            "        }\n"
            "        ggml_sycl::get_layer_stream_manager(device).shutdown();" in backend
        # Bounded by the real device count, and the whole loop -- not just its
        # body -- lands inside that same drop block.
        and "for (int device = 0; device < ggml_sycl_info().device_count; ++device) {" in
            backend[backend.index("ggml_sycl_reset_canonical_checksums();"):
                    backend.index("ggml_sycl_reset_moe_module_state();")],
    "pending KV-mask handoff is correlated to its staging load":
        "struct ggml_sycl_pending_kv_layer_mask" in backend
        and "ggml_sycl_kv_layer_mask_identity" in backend
        and "ggml_sycl_same_owner(front.owner, expected)" in backend
        and "ggml_sycl_reset_pending_kv_layer_masks" in backend
        and "ggml_backend_sycl_cancel_kv_layer_mask_from_dev" in public
        and "llama_kv_cache_sycl_mask_handoff" in (root / "src/llama-kv-cache.cpp").read_text()
        and "cancel_mask(dev, handoff_id)" in (root / "src/llama-kv-cache.cpp").read_text()
        and "KV-MASK-HANDOFF: load B consumed load A's abandoned mask" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "KV-MASK-HANDOFF: cancelled handoff survived its producer" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "loads A and B share a correlation key, so this case proves NOTHING" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "hidden publication until independent owner adoption":
        "entry->state = ggml_backend_reg_state::REACTIVATING" in registry_backend
        and "Serialize staging, hidden adoption, and ACTIVE publication" in registry_backend
        and registry_backend.index("operation_lock(module_operation_mutex,",
                                   registry_backend.index("bool register_backend"))
            < registry_backend.index("ggml_backend_refresh_buffer_lifecycle();",
                                     registry_backend.index("bool register_backend"))
        and registry_backend.index("ggml_backend_refresh_buffer_lifecycle();")
            < registry_backend.index("finalize_reactivate();")
            < registry_backend.index("published_entry->state = ggml_backend_reg_state::ACTIVE")
        and "device_owner_adopt" in backend_base
        and "Settle independently" in backend_base
        and "candidates.reserve" in backend_base
        and "g_fail_next_owner_adoption" in backend_base
        and "published_entry->state = ggml_backend_reg_state::REMOVED" in registry_backend
        and "reactivation rollback threw; retaining tombstone" in registry_backend
        and "ggml_backend_finalize_reactivate" in registry_backend
        and "COMMITTED_CLOSED" in backend
        and "g_sycl_reactivation_pending_finalize" in backend
        and "g_sycl_reactivation_commit_completed" in backend
        and "LEGACY_THREE_HOOK_REACTIVATE" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "g_external_hook_active" in registry_backend
        and "external_hook_scope" in registry_backend
        and "ever_active" in registry_backend
        and "first publication failure must" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "publishing committed generation" in registry_backend
        and "g_deferred_registrations" in registry_backend
        and "ggml_backend_unload_checked(g_cross_thread_fixture_reg)" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "FINALIZE_REACTIVATE_THROW" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "PREPARE_CROSS_THREAD" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "PREPARE_REACTIVATE_THROW" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "rollback_unified_cache_module_use" in backend
        and "concurrent unload blocked by hidden publication" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "unload-hook deferred registration publishes eventually" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "legacy 3-hook reactivation ABI" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "module reload finalize window keeps saved procedures closed until publication" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "TEST-DEFERRED-HOOK" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "drain_deferred_registrations" in registry_backend
        and "take_deferred_registrations" in registry_backend
        and "orphan_buffer" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "publication-raced unload completed early" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "overlapping ownership transfer reconciled" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "multi-buffer aggregate owns no duplicate lease" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "g_fail_next_buffer_wrapper" in backend_base
        and "ggml_backend_buffer_init_with_cleanup" in backend_base
        and "registry_fixture_context_cleanup" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "backend buffer wrapper allocation failed" in backend_base
        and "buffer cleanup threw after owner acquisition failure" in backend_base
        and "wrapper_owned_resources != 0" in
            (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "g_fail_next_buffer_emplace" in backend_base
        and "g_fail_next_event_emplace" in backend_base
        and "backend buffer free callback threw" in backend_base
        and "backend event free callback threw" in backend_base,
    "generation tombstones retained": "current_generation" in registry_backend
    and "find_device_identity" in registry_backend
    and "Prefer" in registry_backend and "current committed row" in registry_backend
    and "Retain every prior generation row forever" in registry_backend
    and "devices.erase(std::remove_if" not in registry_backend,
    "synchronized buffer/event adoption": "live_owner_state::ADOPTING" in backend_base
    and "g_live_owner_cv.wait" in backend_base
    and "g_live_buffers.erase(found)" in backend_base
    and "g_live_events.erase(found)" in backend_base
    and "ggml_backend_test_owner_adoption_blocked" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "overlapping_free.wait_for" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "static auto * store = new live_owner_store" in backend_base
    and "Do not adopt here: first installation occurs inside get_reg()" in backend_base
    and "Built-in devices are now published; transactionally backfill buffers" in registry_backend
    and "buffer free timed out waiting for lifecycle adoption" in backend_base
    and "event free timed out waiting for lifecycle adoption" in backend_base
    and "generic fixture: await adoption barrier" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "verify adopted event durable owner" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "ggml_backend_test_durable_owners(reg) != 0" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "await active callback entry" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "callback-drain unload joined" in
        (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text(),
    "cache shutdown owner snapshot avoids rw-lock callbacks": cache_snapshot_ok,
    "bounded retained handle drain": "wait_for(lock, std::chrono::milliseconds(timeout_ms)" in
        (root / "ggml/src/ggml-sycl/mem-handle.cpp").read_text()
        and "SYCL retained-handle drain timed out" in backend,
    "retained cleanup precedes cache shutdown": backend.index("ggml_sycl_cpu_retained_cleanup()")
        < backend.index("ggml_sycl::shutdown_unified_cache()")
        and "offload_buffer_pool_shutdown()" in backend
        and backend.index("drain_retained_handles(true, 10000)", backend.index("void ggml_backend_sycl_shutdown"))
            < backend.index("ggml_sycl_cpu_retained_cleanup()", backend.index("void ggml_backend_sycl_shutdown"))
        and "!ggml_sycl_cpu_retained_active()" in backend
        and "runtime_allocation_owned_by_live_cache" in cache_cpp
        and "canonical mem_handle destruction can" in cache_cpp
        and "g_offload_pool_slots.empty()" in cache_cpp
        and "g_offload_pool_slots.clear()" in cache_cpp
        and cache_cpp.index("caches.clear();", cache_cpp.index("bool shutdown_unified_cache()"))
            < cache_cpp.index("owner_snapshot.clear();", cache_cpp.index("bool shutdown_unified_cache()"))
            < cache_cpp.index("shutdown_shared_context_queues();", cache_cpp.index("bool shutdown_unified_cache()"))
            < cache_cpp.index("unified_cache_shutdown_state_clean();", cache_cpp.index("bool shutdown_unified_cache()")),
    "preflight, bounded generic drain, hidden reactivation and score pin":
        registry_backend.index("reserved = can_unload()") < registry_backend.index("cv.wait_for(lock, active_call_drain_timeout")
        and "ggml_backend_reg_state::REACTIVATING" in registry_backend
        and "COMMIT_REACTIVATE_THROW" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "g_commit_reactivate_block" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
        and "ggml_backend_sycl_test_block_finalize_reactivate" in backend
        and registry_backend.index("dl_pin_library(handle.get(), entry.path())")
            < registry_backend.index('dl_get_sym(handle.get(), "ggml_backend_score")',
                                     registry_backend.index("dl_pin_library(handle.get(), entry.path())"))
        and backend_dl.count("Pin before the first plugin-owned policy/score/probe callback") == 2
        and backend_dl.index("dl_pin_library(handle, path)") < backend_dl.index("(void) policy()"),
    "count/get census registered for every configuration": "add_test(NAME test-backend-count-get-null-census" in
        (root / "tests/CMakeLists.txt").read_text(),
    "dynamic runtime wrapper": "if (GGML_BACKEND_DL)"
    in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "GGML_SYCL_RUNTIME_MODULE" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and "ggml_backend_unload_checked(reg)" in (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
    and (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text().count("ggml_backend_load(") >= 2,
    "canonical G1 registration": "sycl-lifecycle-gpu-sequential"
    in (root / "tests/CMakeLists.txt").read_text()
    and "infer(o.a_shared, o, selected)"
    in (root / "tests/test-sycl-lifecycle-gpu-sequential.cpp").read_text()
    and "GGML_SYCL_G1_MODEL_A"
    not in (root / "tests/test-sycl-lifecycle-g1-aba.sh").read_text(),
    "execution submission/release split covered": "submit_invocation(" in execution
    and "release_invocation(" in execution
    and "sycl-lifecycle-h8" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-h12" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-h12b" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-h13b" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-m6" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-m7" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "sycl-lifecycle-m7b" in (root / "ggml/src/ggml-sycl/CMakeLists.txt").read_text()
    and "H8" in (root / "ggml/src/ggml-sycl/tests/test-sycl-lifecycle-event-lease.cpp").read_text()
    and "H12" in (root / "ggml/src/ggml-sycl/tests/test-sycl-lifecycle-event-lease.cpp").read_text()
    and "H12b" in (root / "ggml/src/ggml-sycl/tests/test-sycl-lifecycle-event-lease.cpp").read_text()
    and "H13b" in (root / "ggml/src/ggml-sycl/tests/test-sycl-lifecycle-event-lease.cpp").read_text()
    and "M7b" in (root / "ggml/src/ggml-sycl/tests/test-sycl-lifecycle-event-lease.cpp").read_text()
    and "submit_quarantined_invocation(" in execution
    and "M7_SUBMIT_RELEASES_DEVICES_EARLY" in execution,
    # The room buffers' own stream is not ordered with the graphs, so the copy and its wait go on the graphs' queue,
    # asked for and submitted under the graph mutex, and both refuse once a command on the device has failed.
    "decode KV room copies keep their place among the graphs": kv_room_copies_ok(backend),
    # The room's hook calls into the context's backends, so the guard that runs it has to be destroyed before them:
    # members go in reverse order of declaration. No test without a model reaches this wiring.
    "the context releases the decode KV room while its backends live":
        0 <= context_class_body.find("std::vector<ggml_backend_ptr> backends;")
        < context_class_body.find("kv_room_release room_release")
        and "room->drop_recordings()" in _definition_body(context_cpp, "llama_context::kv_room_release::~kv_room_release()")
        and len(context_memory_creates) > 0
        and all(context_memory_wire.match(context_cpp, m.end()) for m in context_memory_creates),
    # Only a SYCL backend records graphs, so no test without a device reaches this hook.
    "the decode KV room's release drops the graph recordings of the backends": kv_room_recordings_wired(context_cpp),
    # On a CPU buffer both forms reserve the same graph, so no test without a device tells them apart.
    "the decode KV room's graph is reserved in room form, for its largest step":
        kv_room_reserved_in_room_form(context_cpp),
    **_kv_decode_room_claims(backend_active, llama_active),
}
failed = [name for name, ok in checks.items() if not ok]

# Mutant/self-test negative controls run on EVERY invocation, not only under
# --self-test. The ctest registration (ggml/src/ggml-sycl/CMakeLists.txt)
# invokes this script with no arguments, so gating these behind --self-test
# left them unreachable under `ctest -R sycl-lifecycle-source-contract` --
# and doubly so once `if failed: raise SystemExit(1)` ran first on any red
# check, since Python never reaches code after a raised SystemExit. Running
# them unconditionally, before any exit, is what makes "the predicate can
# fail" itself part of the registered gate rather than an opt-in extra.
mutants = (
    ("raw lambda/thread escape", "backend", raw_snapshot_reader_allowlist[0],
     raw_snapshot_reader_allowlist[0] + "\n    auto * escaped_plan = cached.get();\n"
     "    std::thread escaped_worker([escaped_plan] { (void) escaped_plan; });"),
    ("raw return escape", "backend", raw_snapshot_reader_allowlist[0],
     raw_snapshot_reader_allowlist[0] + "\n    return cached.get();"),
    ("raw return escape from the into_empty emptiness predicate", "backend",
     "    const bool empty   = !current || !current->plan || current->plan->entries.empty();\n    return empty;",
     "    return current.get() != nullptr;"),
    ("retirement helper early storage release", "cache",
     "bool unified_cache::transition_to_retired_locked(const unified_cache_key & key, unified_cache_entry & entry) noexcept {",
     "bool unified_cache::transition_to_retired_locked(const unified_cache_key & key, unified_cache_entry & entry) noexcept {\n"
     "    entry.storage_owner.reset();"),
)
mutant_failures = []
for name, target, anchor, replacement in mutants:
    original = backend if target == "backend" else cache_cpp
    if anchor not in original:
        mutant_failures.append(name + ": anchor missing")
        continue
    mutated = original.replace(anchor, replacement, 1)
    caught = (_raw_snapshot_escape_failures(mutated) if target == "backend"
              else _retirement_storage_release_failures(mutated))
    if not caught:
        mutant_failures.append(name + ": bypass was not detected")

# Negative controls for "NODELETE MoE state reset". Three structural anchors
# feed the predicate (see nodelete_moe_state_reset_ok's docstring); each
# mutant below deletes exactly one of them from an in-memory copy of the
# real source and asserts the predicate goes False -- proving it is not
# vacuously true rather than merely trusting the anchors are meaningful.
wrapper_text = (root / "tests/test-sycl-lifecycle-runtime-wrapper.cpp").read_text()
nodelete_mutants = (
    ("NODELETE MoE state reset: swap republish removed",
     "        g_moe_expert_meta.swap(new_expert_meta);\n"
     "        g_moe_expert_meta_index.swap(new_expert_meta_index);\n"
     "        g_expert_groups.swap(new_expert_groups);\n",
     "        // NODELETE-MUTANT: swap republish removed\n"),
    ("NODELETE MoE state reset: install_fresh() removed from reset function",
     "    g_moe_live_discovery.install_fresh();\n",
     "    // NODELETE-MUTANT: install_fresh() removed\n"),
    ("NODELETE MoE state reset: reset call removed from shutdown",
     "    ggml_sycl_reset_moe_module_state();\n    if (!ggml_sycl::shutdown_unified_cache())",
     "    // NODELETE-MUTANT: reset call removed\n    if (!ggml_sycl::shutdown_unified_cache())"),
)
for name, anchor, replacement in nodelete_mutants:
    if anchor not in backend:
        mutant_failures.append(name + ": anchor missing")
        continue
    nodelete_mutated = backend.replace(anchor, replacement, 1)
    if nodelete_moe_state_reset_ok(nodelete_mutated, wrapper_text):
        mutant_failures.append(name + ": bypass was not detected")

# Negative controls for the reader and writer allowlists: each mutant adds, moves or renames one access in an
# in-memory copy of the real backend and asserts the matching predicate goes False.
snapshot_access_mutants = (
    ("an unlisted cache snapshot reader", "reader",
     backend + "\nstatic void sneaky_reader(ggml_sycl::unified_cache * other) {\n"
     "    const auto sneaky = other->get_placement_plan_snapshot();\n    (void) sneaky;\n}\n"),
    ("an unlisted cache snapshot writer", "writer",
     backend + "\nstatic void sneaky_writer(ggml_sycl::unified_cache * other) {\n"
     "    other->set_placement_plan_snapshot(nullptr);\n}\n"),
    ("the into_empty install moved out of its function", "writer",
     backend.replace(raw_snapshot_into_empty_writer, "(void) 0;", 1)
     + "\nstatic void moved_writer(ggml_sycl::unified_cache * cache, bool participates, "
     "std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> selected) {\n    "
     + raw_snapshot_into_empty_writer + "\n}\n"),
    # R4: the listed statement deleted from its function and the same line added in an unrelated one.
    ("the predicate's read deleted and the same line added in an unrelated function", "reader",
     backend.replace(
         "    const auto current = cache->get_placement_plan_snapshot();\n"
         "    // A bool, not a pointer into the snapshot",
         "    // A bool, not a pointer into the snapshot", 1)
     + "\nstatic void unrelated_reader(const ggml_sycl::unified_cache * cache) {\n"
     "    const auto current = cache->get_placement_plan_snapshot();\n    (void) current;\n}\n"),
    ("a listed read pasted into another function in place of its own", "reader",
     backend.replace("const auto cached = cache->get_placement_plan_snapshot();",
                     "const auto cached = nullptr;", 1)
     + "\nstatic void unrelated_cached(const ggml_sycl::unified_cache * cache) {\n"
     "    const auto cached = cache->get_placement_plan_snapshot();\n    (void) cached;\n}\n"),
    ("the publication writer moved out of the prepared publish", "writer",
     backend.replace(raw_snapshot_publication_writer, "(void) 0;", 1)
     + "\nstatic void moved_publish(ggml_sycl_prepared_plan_publication & publication, int i, "
     "std::shared_ptr<const ggml_sycl::lifecycle_plan_snapshot> snapshot) {\n    "
     + raw_snapshot_publication_writer + "\n}\n"),
    ("the into_empty identity read renamed out of the allowlist", "reader",
     backend.replace("const auto installed = cache->get_placement_plan_snapshot();",
                     "const auto reinstalled = cache->get_placement_plan_snapshot();", 1)),
)
for name, kind, mutated in snapshot_access_mutants:
    sources = dict(placement_sources)
    sources[BACKEND_PATH] = mutated
    ok = (raw_snapshot_reader_allowlist_ok(sources, mutated) if kind == "reader"
          else raw_snapshot_writer_allowlist_ok(sources, mutated))
    if ok:
        mutant_failures.append(name + ": bypass was not detected")

# Negative controls for the decode KV room's failure checks: a copy that queues after a failed command, or a wait that
# answers true regardless, would let a step leave the room with bytes that were never written.
kv_room_mutants = (
    ("the room copy queues after a failed command",
     "        if (!queue || ggml_sycl_async_failure_since(ctx->room_cursor)) {",
     "        if (!queue) {"),
    ("the room wait reports success after a failed command",
     "    return !ggml_sycl_async_failure_since(ctx->room_cursor);",
     "    return true;"),
)
for name, anchor, replacement in kv_room_mutants:
    if anchor not in backend:
        mutant_failures.append(name + ": anchor missing")
        continue
    if kv_room_copies_ok(backend.replace(anchor, replacement, 1)):
        mutant_failures.append(name + ": bypass was not detected")

# The same for the room's release hook: without the invalidation, or without a backend to call, a recording would
# keep naming the released tensors.
kv_room_wire_mutants = (
    ("the room release hook invalidates nothing",
     '            invalidate(backend, "kv-decode-room-release");\n', ""),
    ("the room release hook has no backend to invalidate",
     "            recorders.emplace_back(backend.get(), invalidate);\n", ""),
)
for name, anchor, replacement in kv_room_wire_mutants:
    if anchor not in context_cpp:
        mutant_failures.append(name + ": anchor missing")
        continue
    if kv_room_recordings_wired(context_cpp.replace(anchor, replacement, 1)):
        mutant_failures.append(name + ": bypass was not detected")

for name, anchor, replacement in (
    ("the room's graph is reserved in host form",
     "        room->set_form(LLAMA_KV_FORM_ROOM);\n", "        room->set_form(LLAMA_KV_FORM_HOST);\n"),
    ("the room's graph is reserved for one row",
     "graph_reserve(llama_kv_room_steps::MAX_ROWS, 1, llama_kv_room_steps::MAX_ROWS,", "graph_reserve(1, 1, 1,"),
):
    if anchor not in context_cpp:
        mutant_failures.append(name + ": anchor missing")
    elif kv_room_reserved_in_room_form(context_cpp.replace(anchor, replacement)):
        mutant_failures.append(name + ": bypass was not detected")

# Negative controls for "cache exit path makes no device lookup": each restores one lookup on the exit path in an
# in-memory copy of the cache and asserts the claim names the function it went into.
shutdown_lookup_mutants = (
    ("arena_abandon looks its device up again", "arena_abandon",
     "    weight_chunk_allocators_.clear();\n    arena_chunks_.clear();\n    arena_base_ = nullptr;\n"
     "    ext_alloc_note_arena_state(device_id_, false);",
     "    weight_chunk_allocators_.clear();\n    arena_chunks_.clear();\n    arena_base_ = nullptr;\n"
     "    ext_alloc_note_arena_state(ggml_sycl_get_device_id_from_queue(queue_), false);"),
    ("the arena note looks its device up again", "ext_alloc_note_arena_state",
     "void ext_alloc_note_arena_state(int dev, bool active) {\n",
     "void ext_alloc_note_arena_state(int dev, bool active) {\n    dev = dpct::dev_mgr::instance().current_device_id();\n"),
    ("the shutting-down branch reads dev_mgr", "shutdown_resources",
     "        arena_abandon();\n        compute_arena_ptr_",
     "        (void) dpct::dev_mgr::instance().device_count();\n        arena_abandon();\n        compute_arena_ptr_"),
    ("the SYCL-gone branch reads the device table", "shutdown_resources",
     "        g_sycl_shutting_down.store(true, std::memory_order_release);\n        if (layout_pool_) {",
     "        g_sycl_shutting_down.store(true, std::memory_order_release);\n"
     "        (void) ggml_sycl_info().device_count;\n        if (layout_pool_) {"),
    ("the destructor looks its device up", "~unified_cache",
     "unified_cache::~unified_cache() {\n",
     "unified_cache::~unified_cache() {\n    (void) get_device_id_from_queue(queue_);\n"),
)
for name, function, anchor, replacement in shutdown_lookup_mutants:
    if anchor not in cache_cpp:
        mutant_failures.append(name + ": anchor missing")
        continue
    caught = _shutdown_path_lookup_failures(cache_cpp.replace(anchor, replacement, 1), cache_hpp, device_pool_hpp)
    if not any(failure.startswith(function + ":") for failure in caught):
        mutant_failures.append(name + ": bypass was not detected")
# Negative controls for the decode KV room claims: each drops one line from an in-memory copy of the backend. An
# anchor takes its neighbour with it where the line alone is not unique.
kv_room_mutants = (
    ("a decode KV room buffer gives its slot back", "room_table->vacate(room_slot);", ""),
    ("an ended context releases the decode KV room",
     "ggml_sycl_kv_decode_room_drop(device, context_id);\n    {", "{"),
    ("an ended context releases the decode KV room",
     "ggml_sycl_kv_decode_room_drop_ended(ticket.context_id.value);", ""),
    ("an ended context releases the decode KV room", "ggml_sycl_kv_decode_room_drop_ended(context.value);", ""),
    ("an ended context releases the decode KV room",
     "        ggml_sycl_kv_decode_room_drop(device, context_id);\n    }", "    }"),
    ("the decode KV room's slots are device memory",
     "req.intent.constraints.must_device      = true;\n"
     "    req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::KV;",
     "req.intent.constraints.prefer_vram_zone = ggml_sycl::vram_zone_id::KV;"),
    ("the decode KV room's slots are device memory",
     "prefer_vram_zone = ggml_sycl::vram_zone_id::KV;\n"
     "    req.intent.constraints.forbid_vram_zone_spill = true;",
     "prefer_vram_zone = ggml_sycl::vram_zone_id::KV;"),
    ("the KV capacity takes off a decode KV room no context holds yet",
     "capacity          = capacity > room ? capacity - room : 0;", "capacity          = capacity;"),
    ("the scratch hold's pending KV includes the decode KV room",
     " +\n                              ggml_sycl_kv_decode_room_pending_bytes(next_plan, ctx->device)", ""),
    ("a held decode KV room is not taken off again",
     "static_cast<bool>(ggml_sycl_kv_decode_room_hold(device).held())", "false"),
    ("a context with more streams opens no decode KV room", "if (!serves) {", "if (false) {"),
    ("the planner asks for a decode KV room only for an architecture that builds one",
     'std::getenv("GGML_SYCL_KV_DECODE_ROOM"), inventory->kv_decode_room_arch)',
     'std::getenv("GGML_SYCL_KV_DECODE_ROOM"), true)'),
)
for claim, anchor, replacement in kv_room_mutants:
    if backend_active.count(anchor) != 1:
        mutant_failures.append(claim + ": anchor not unique or missing: " + anchor.strip())
        continue
    if _kv_decode_room_claims(backend_active.replace(anchor, replacement, 1), llama_active)[claim]:
        mutant_failures.append(claim + ": bypass was not detected: " + anchor.strip())
room_arch_line = "inventory.kv_decode_room_arch = llama_kv_room_arch(arch);"
room_arch_claim = "the planner asks for a decode KV room only for an architecture that builds one"
if llama_active.count(room_arch_line) != 1:
    mutant_failures.append(room_arch_claim + ": anchor not unique or missing: " + room_arch_line)
elif _kv_decode_room_claims(backend_active, llama_active.replace(room_arch_line, "", 1))[room_arch_claim]:
    mutant_failures.append(room_arch_claim + ": bypass was not detected: " + room_arch_line)
if failed or mutant_failures:
    if failed:
        print("lifecycle source contract failed: " + ", ".join(failed), file=sys.stderr)
    for failure in _shutdown_path_lookup_failures(cache_cpp, cache_hpp, device_pool_hpp):
        print("  cache exit path: " + failure, file=sys.stderr)
    if mutant_failures:
        print("lifecycle source self-test failed: " + ", ".join(mutant_failures), file=sys.stderr)
    raise SystemExit(1)

if "--self-test" in sys.argv:
    print("lifecycle source contract: self-test PASS (3 bypass insertion mutants, "
          "3 NODELETE MoE reset negative controls)")
print("lifecycle source contract: PASS")

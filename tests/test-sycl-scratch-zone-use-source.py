"""Source contract for the arena zones' use lines and for what a graph start demands of the SCRATCH zone.

Each of SCRATCH, RUNTIME and ONEDNN keeps what its allocations reached: the highest used bytes, the largest request
with the purpose that made it, and the requests the zone could not place. zone_alloc_once records it under the
allocator group's mutex it already holds, and the cache logs one WARN line per used zone at teardown, ahead of the
teardown's early returns. unified_alloc names a zone request by its purpose (alloc_request::zone_purpose, else the
cohort) and by its call site when it has neither.

A graph start holds the SCRATCH zone to the figure the zone plan says it must hold, not to a constant: the ensure that
plans the zone stores that figure on every exit that leaves a zone holding it, and
ggml_sycl_check_graph_scratch_headroom reads it back. The pure rules (zone_use_note_alloc, zone_use_note_miss,
zone_use_text, zone_scratch_planned_next, zone_scratch_graph_start) are checked by test-zone-sizing Cases 45 and 57.

The SCRATCH zone's default is k_zone_scratch_unplanned_bytes, and the op temp pool serves a GPU op from that zone or
from device memory outside the arena; past both, ggml_sycl_pool_alloc refuses by name. It never gives host-pinned
memory. The sizing rule is test-zone-sizing Case 58.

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
COMMON = (SYCL / "common.hpp").read_text()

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


ONCE_SIG = "void * unified_cache::zone_alloc_once("
SHUTDOWN_SIG = "bool unified_cache::shutdown_resources()"
ALLOC_SIG = "bool unified_alloc(const alloc_request & req_in, alloc_handle * out)"
ENSURE_SIG = ("bool unified_cache::ensure_planned_arena_zones(zone_arena_refusal * refusal, "
              "const zone_arena_ensure_options & options)")
CHECK_SIG = "static void ggml_sycl_check_graph_scratch_headroom(int device)"
POOL_SIG = "struct ggml_sycl_pool_leg : public ggml_sycl_pool"


# ---- the use of each arena zone is recorded under its allocator's lock ----

LOCK = "std::lock_guard<std::mutex> lock(arena_allocator_group_mutex(zone)); allocator_group & group"
TRACKED = ("const bool tracked = zone == vram_zone_id::SCRATCH || zone == vram_zone_id::RUNTIME || "
           "zone == vram_zone_id::ONEDNN;")
CLOSED_MISS = ("if (group.state != allocator_group_state::OPEN || !arena_zone_open(zone)) { if (tracked) { "
               "zone_use_note_miss(arena_zone_use_[static_cast<size_t>(zone)], size, origin); }")
PLACED = ("if (tracked) { zone_use_note_alloc(arena_zone_use_[static_cast<size_t>(zone)], size, zone_count, "
          "group.allocations.size(), origin); }")
NO_ROOM_MISS = ("*miss = zone_alloc_miss::NO_ROOM; if (tracked) { "
                "zone_use_note_miss(arena_zone_use_[static_cast<size_t>(zone)], size, origin); }")


def chk_record(uc: str) -> bool:
    body = fn_body(code(uc), ONCE_SIG)
    # the single-allocator path is the last one in the function, after the chunked KV/WEIGHT walk
    tail = body[body.rfind("tlsf_allocator * alloc = z.allocator.get();") :]
    return ordered(tail, LOCK, TRACKED, CLOSED_MISS, "zone_used_allocate(", PLACED, NO_ROOM_MISS)


def test_zone_use_recorded_under_the_group_lock():
    assert chk_record(UC)


def test_witness_runtime_zone_untracked():
    assert not chk_record(mutate_in(UC, ONCE_SIG, " || zone == vram_zone_id::RUNTIME", ""))


def test_witness_full_zone_unrecorded():
    assert not chk_record(mutate_in(UC, ONCE_SIG, NO_ROOM_MISS, "*miss = zone_alloc_miss::NO_ROOM;"))


def test_witness_request_recorded_without_its_origin():
    assert not chk_record(mutate_in(UC, ONCE_SIG, "group.allocations.size(), origin)", "group.allocations.size(), {})"))


# ---- teardown logs one line for each used zone, ahead of its early returns ----

ZONES = "{ vram_zone_id::SCRATCH, vram_zone_id::RUNTIME, vram_zone_id::ONEDNN }"
COPY = "std::lock_guard<std::mutex> lock(arena_allocator_group_mutex(zone)); use = arena_zone_use_["
TEXT = "zone_use_text(use, vram_zone_name(zone), device_id_, arena_zones_[static_cast<int>(zone)].size)"


def chk_teardown(uc: str) -> bool:
    body = fn_body(code(uc), SHUTDOWN_SIG)
    return ordered(body, ZONES, COPY, TEXT, 'GGML_LOG_WARN("%s\\n", line.c_str());',
                   "onednn_graph_scratch_high_water_bytes_ > 0")


def test_teardown_logs_each_zone():
    assert chk_teardown(UC)


def test_witness_onednn_line_dropped():
    assert not chk_teardown(mutate_in(UC, SHUTDOWN_SIG, ", vram_zone_id::ONEDNN }", " }"))


def test_witness_line_read_without_the_lock():
    assert not chk_teardown(mutate_in(UC, SHUTDOWN_SIG, "std::lock_guard<std::mutex> lock(arena_allocator_group_mutex(zone));",
                                      ""))


# ---- a zone request is named by its purpose ----

ORIGIN = ("const zone_request_origin origin{ req.zone_purpose != nullptr ? req.zone_purpose : req.intent.cohort_id, "
          "req.intent.site_file, req.intent.site_line };")


def chk_origin(uc: str) -> bool:
    body = fn_body(code(uc), ALLOC_SIG)
    return ORIGIN in body and re.search(
        r"ptr = cache->zone_alloc\(zid, [^;]*arena_runtime_registry_commit, &arena_publication, origin\);", body
    ) is not None


def test_zone_request_is_named():
    assert chk_origin(UC)


def test_witness_origin_not_passed():
    assert not chk_origin(mutate_in(UC, ALLOC_SIG, "&arena_publication, origin);", "&arena_publication);"))


def chk_pool_purpose(gs: str) -> bool:
    return re.search(
        r"unified_cache_zone_allocate_owner\( device, ggml_sycl::vram_zone_id::SCRATCH, aligned, 256, \"[^\"]+\"\);",
        fn_body(code(gs), POOL_SIG),
    ) is not None


def test_pool_scratch_request_is_named():
    assert chk_pool_purpose(GS)


def test_witness_pool_request_unnamed():
    c = code(GS)
    m = re.search(r"(aligned, 256), \"[^\"]+\"\);", fn_body(c, POOL_SIG))
    assert m, "witness anchor is missing"
    assert not chk_pool_purpose(mutate_in(GS, POOL_SIG, m.group(0), m.group(1) + ");"))


# ---- the graph start demands the plan's figure ----

REQUIRED = "const size_t scratch_required = zone_scratch_required_bytes(scratch_zone, scratch_nonfa);"
STORE = "const auto store_scratch_planned = [&](bool rebuilt) {"
NEXT = ("scratch_zone_planned_bytes_.store( "
        "zone_scratch_planned_next(scratch_zone_planned_bytes_.load(std::memory_order_acquire), scratch_required, "
        "scratch_plan.floor, zone_capacity(vram_zone_id::SCRATCH), rebuilt), std::memory_order_release); };")
KEEP = "const auto keep_arena_as_built = [&]() {"


def chk_stored(uc: str) -> bool:
    body = fn_body(code(uc), ENSURE_SIG)
    if not ordered(body, REQUIRED, STORE, NEXT, KEEP):
        return False
    # every kept zone stores it, and every success exit past the plan is a kept zone or the reserved one at the end
    if "store_scratch_planned(false);" not in block_at(body, body.find(KEEP)):
        return False
    after = body[body.find(KEEP) :]
    exits = [m.start() for m in re.finditer(r"return true;", after)]
    reserved = "store_scratch_planned(true); onednn_zone_plan_store(live_plan); return true; }"
    final = after.rfind("return true; }")
    if not after.endswith(reserved) or not ordered(after, "arena_reserve(queue_,", reserved):
        return False
    previous = 0
    for k in exits:
        if k < final and "keep_arena_as_built();" not in after[previous:k]:
            return False
        previous = k + 1
    return len(exits) >= 6


def test_ensure_stores_the_planned_figure():
    assert chk_stored(UC)


def test_witness_a_kept_zone_stores_nothing():
    assert not chk_stored(mutate_in(UC, ENSURE_SIG, "store_scratch_planned(false);", ""))


def test_witness_an_exit_that_neither_keeps_nor_reserves():
    assert not chk_stored(mutate_in(UC, ENSURE_SIG, "keep_arena_as_built(); if (zones_sufficient)",
                                    "if (zones_sufficient)"))


def test_witness_a_reserved_zone_stores_nothing():
    assert not chk_stored(mutate_in(UC, ENSURE_SIG, "store_scratch_planned(true);", ""))


START = ("const size_t scratch_planned = cache->scratch_zone_planned_bytes();",
         "switch (ggml_sycl::zone_scratch_graph_start(scratch_planned, scratch_capacity, scratch_available)) {",
         "case ggml_sycl::zone_scratch_start::UNDER_PLANNED:", "GGML_ABORT(",
         "case ggml_sycl::zone_scratch_start::NOT_RELEASED:", "GGML_ABORT(")


def chk_start(gs: str) -> bool:
    body = fn_body(code(gs), CHECK_SIG)
    arena = body[: body.find("const size_t free")] + block_at(body, body.find("if (cache && cache->arena_active())"))
    return ordered(arena, *START) and "512ull" not in block_at(body, body.find("if (cache && cache->arena_active())")) \
        and "arena_min_scratch_capacity" not in body


def test_graph_start_demands_the_planned_figure():
    assert chk_start(GS)


def test_witness_graph_start_demands_a_constant():
    assert not chk_start(mutate_in(GS, CHECK_SIG, "cache->scratch_zone_planned_bytes();", "512ull * 1024ull * 1024ull;"))


def test_witness_a_leaked_zone_passes():
    assert not chk_start(mutate_in(GS, CHECK_SIG, "scratch_capacity, scratch_available)) {",
                                   "scratch_capacity, scratch_capacity)) {"))


# ---- the default SCRATCH floor, and the room beside the MoE bound ----

ARENA_BYTES_SIG = "size_t ggml_sycl_compute_arena_bytes(int device, bool * named)"
DEFAULT_MB = "size_t mb = k_zone_scratch_unplanned_bytes / (1024 * 1024);"
NAMED = "*named = env != nullptr;"
ASKED = "size_t scratch_zone = ggml_sycl_compute_arena_bytes(dev_id, &scratch_named);"
HEADROOM = "scratch_named ? 0 : k_zone_scratch_unplanned_bytes, scratch_floor);"


def chk_floor(uc: str) -> bool:
    """The default comes from the one constant, and a size the variable names gets no room added."""
    c = code(uc)
    sizing = fn_body(c, ARENA_BYTES_SIG)
    return (DEFAULT_MB in sizing and NAMED in sizing
            and ordered(fn_body(c, ENSURE_SIG), ASKED, "zone_scratch_zone_plan(", HEADROOM))


def test_the_default_floor_is_the_one_constant():
    assert chk_floor(UC), (
        "ggml_sycl_compute_arena_bytes must default to k_zone_scratch_unplanned_bytes and say whether "
        "GGML_SYCL_COMPUTE_ARENA_MB named the size, and the ensure must add no room to a named one")


def test_witness_the_default_is_a_literal():
    assert not chk_floor(mutate_in(UC, ARENA_BYTES_SIG, DEFAULT_MB, "size_t mb = 512;"))


def test_witness_a_named_size_gets_room_added():
    assert not chk_floor(mutate_in(UC, ENSURE_SIG, HEADROOM, "k_zone_scratch_unplanned_bytes, scratch_floor);"))


# ---- a load without flash attention plans the fitted zone ----

POPULATE_SIG = ("static void populate_inventory_globals(ggml_backend_sycl_context * ctx, "
                "const ggml_sycl_tensor_inventory * inventory)")
FA_PUBLISH = ("if (g_placement_envelope_set && g_placement_envelope.flash_attn_type == 0) { "
              "ggml_sycl::unified_cache_set_planned_flash_attn_off(ctx->device, true); }")
FA_SETTER = "unified_cache_set_planned_flash_attn_off("
FLOOR_KEPT = "const size_t scratch_floor = scratch_zone;"
FA_DEFAULT = ("scratch_zone = zone_scratch_default_bytes(scratch_floor, scratch_named, "
              "unified_cache_get_planned_flash_attn_off(dev_id));")


def chk_fa_off(gs: str, uc: str) -> bool:
    """The envelope's DISABLED is published with the inventory, ahead of the ensure that sizes the zones, and the
    ensure starts from zone_scratch_default_bytes over it, keeping the arena size as the plan's floor."""
    c = code(gs)
    return (FA_PUBLISH in fn_body(c, POPULATE_SIG) and c.count(FA_SETTER) == 1
            and ordered(fn_body(code(uc), ENSURE_SIG), ASKED, FLOOR_KEPT, FA_DEFAULT, "zone_scratch_required_bytes(",
                        "zone_scratch_zone_plan(", HEADROOM))


def test_a_load_without_flash_attention_plans_the_fitted_zone():
    assert chk_fa_off(GS, UC), (
        "populate_inventory_globals must publish the envelope's flash-attention-off, and ensure_planned_arena_zones "
        "must take its SCRATCH default from zone_scratch_default_bytes with the arena size as the floor")


def test_witness_the_envelope_is_not_published():
    assert not chk_fa_off(mutate_in(GS, POPULATE_SIG, FA_PUBLISH, ""), UC)


def test_witness_the_default_ignores_the_envelope():
    assert not chk_fa_off(GS, mutate_in(UC, ENSURE_SIG, FA_DEFAULT, ""))


def test_witness_the_floor_follows_the_default():
    assert not chk_fa_off(GS, mutate_in(UC, ENSURE_SIG, HEADROOM, "scratch_named ? 0 : k_zone_scratch_unplanned_bytes);"))


# ---- the op temp pool gives a GPU op device memory or refuses ----

LEG_ALLOC_SIG = "void * alloc(size_t size, size_t * actual_size) override"
LEGACY_COHORT = 'req.intent.cohort_id = "sycl-device-pool-legacy";'
LEGACY_DEVICE = "req.intent.constraints.must_device = true;"
LEGACY_RESOLVED = "if (resolved.ptr && resolved.on_device && !ggml_sycl_ptr_is_invalid_sentinel(resolved.ptr)) { ptr ="
POOL_ALLOC_SIG = "template <typename T> struct ggml_sycl_pool_alloc"
REFUSE = "if (try_alloc(size) == nullptr && size != 0) {"
THROW = "throw ggml_sycl_fallback_error("


def pool_leg_alloc(gs: str) -> str:
    return fn_body(fn_body(code(gs), POOL_SIG), LEG_ALLOC_SIG)


def chk_pool_device_only(gs: str) -> bool:
    body = pool_leg_alloc(gs)
    legacy = body[body.find(LEGACY_COHORT) :] if LEGACY_COHORT in body else ""
    return (bool(body) and "must_host_pinned" not in body and "EXPERT_STAGING" not in body
            and ordered(legacy, LEGACY_DEVICE, "unified_allocate_owner(req)", LEGACY_RESOLVED))


def test_the_pool_gives_no_host_memory():
    assert chk_pool_device_only(GS), (
        "ggml_sycl_pool_leg::alloc must take the SCRATCH zone or device memory outside the arena and nothing else: "
        "no host-pinned fallback, and the legacy request is must_device")


def test_witness_a_host_fallback_returns():
    assert not chk_pool_device_only(
        mutate_in(GS, POOL_SIG, LEGACY_DEVICE, "req.intent.constraints.must_host_pinned = true; " + LEGACY_DEVICE))


def test_witness_the_legacy_request_may_go_to_host():
    assert not chk_pool_device_only(mutate_in(GS, POOL_SIG, LEGACY_COHORT + " " + LEGACY_DEVICE, LEGACY_COHORT))


def chk_pool_refuses(common: str) -> bool:
    """alloc() refuses by name, so no caller of the wrapper dereferences a null pointer or aborts on one."""
    body = fn_body(code(common), POOL_ALLOC_SIG)
    alloc = fn_body(body, "T * alloc(size_t size)")
    realloc = fn_body(body, "T * realloc(size_t size)")
    return ordered(alloc, REFUSE, THROW) and "alloc(size)" in realloc


def test_the_pool_wrapper_refuses_by_name():
    assert chk_pool_refuses(COMMON), "ggml_sycl_pool_alloc::alloc must throw ggml_sycl_fallback_error on a null pool"


def test_witness_the_wrapper_returns_null():
    assert not chk_pool_refuses(mutate_in(COMMON, POOL_ALLOC_SIG, THROW, "(void) ("))


def chk_packed_ids_keeps_its_route(gs: str) -> bool:
    """The one caller with another route on a refusal asks without a throw."""
    return ordered(code(gs), "ggml_sycl_pool_alloc<int32_t> packed_ids(ctx.pool());",
                   "int32_t * packed_ids_d = packed_ids.try_alloc(total_ids);", "if (!packed_ids_d) { return false; }")


def test_packed_ids_keeps_its_route():
    assert chk_packed_ids_keeps_its_route(GS)


if __name__ == "__main__":
    import sys

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name} {e}")
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)

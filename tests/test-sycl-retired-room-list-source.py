#!/usr/bin/env python3
"""Source contract: the retired-room list a revivable retire keeps a device expert's block on.

Host-only: reads the backend's sources as text. It builds nothing, loads no model and touches no device.

A revivable retire keeps its entry, and the finalize moves the block's owner into a record on retired_rooms_. A re-stage
of the key takes the record back; a KV or WEIGHT zone miss takes the oldest records its shortfall needs and releases
their owners behind each record's last write alone, with no drain. That release is safe on one rule: a room is listed
only once nothing holds its entry, and every device reader holds a lease or a counted copy of the owner until its
kernel's event. The reads outside that rule, which retired_room_record's comment names, must be ordered against the
miss before a production caller lists a room; this contract does not check them. The test-sycl-lazy-reclaim-mock cases
check what the list does on values. This contract pins what a case cannot reach: who lists, who takes back and in
what order, what runs under the list's lock, the teardown's release, the miss's gates, and the locks the release path
takes. These checks pin it:

  R1  the finalize is the only lister, and a record holds an owner, its bytes and its last write, and no zone;
  R2  the take-back asserts that the entry names a record, and each of its three callers tests that first, once;
  R3  process_deferred_frees_locked finalizes, then, under reclaim_scope::ALL_READY alone, releases the listed rooms
      and finalizes again only when that took a record;
  R4  ALL_READY is passed by shutdown_resources and release_for_no_live_model after their drains, and by
      shutdown_unified_cache only after a drain that completed; by no one else;
  R5  the finalize keeps a listed room only while its entry is still marked revivable and the record is listed;
  R6  release_entry_allocation_locked takes a listed room back before any test of what the entry holds;
  R7  the finalize erases a retired entry only after its release, and direct_stage_expert erases one only in the arm
      that found its record gone after the revive answered false;
  R8  evict_one skips a listed entry, and one whose record a miss took, before it does anything else with it;
  R9  every read or write of retired_rooms_ is under a lock_guard on retired_room_mutex_, the mutex is taken in no
      other form, and the sequence has one writer, the lister;
  R10 under that lock only map operations, the owner's use count and the event status read run: no other lock, no
      wait, no subscript, no allocation;
  R11 under that lock no owner is moved, assigned, reset or destroyed; an extracted node goes into a list or into the
      take-back's local; only the test seam copies an owner there;
  R12 the lister builds its record first, then writes the sequence, moves the owner and takes the guard, with no call
      between the move and the guard;
  R13 reclaim_retired_room has one caller, zone_alloc, after an attempt answered NO_ROOM, under no lock; it returns
      before the list's lock for a size of 0, a zone outside the WEIGHT allocator group and a computing graph (both
      arms of the gate, before it reads the zone); it wants the shortfall; it puts back what it took when the free
      bytes and the taken rooms are short of the request; NO_ROOM is written only at the two exits no allocator had a
      block for, with nothing registered on the way out;
  R14 the release path takes no lock a caller of a KV or WEIGHT allocation holds: g_runtime_alloc_mutex is let go
      before unified_free_record, get_cache_shared's hold covers the lookup alone, and the zone arm, the cache's zone
      free and zone_free name none of the callers' locks;
  R15 no KV or WEIGHT allocating call sits directly inside a scope that holds g_cache_rw_mutex, g_runtime_alloc_mutex,
      an allocator group's mutex, retired_room_mutex_, deferred_frees_mutex_ or marked_set_mutex_;
  R16 the allocators only tests call stay so: reserve_scratch_pool's two wrappers, allocate_slot,
      unified_cache_zone_allocate and vram_pool have no caller in the backend;
  R17 the miss takes a record only inside one if whose condition is its owner's use count of one and a status read of
      its last write that does not wait;
  R18 allocation_released_via_owner is set in one place, the take-back that found its record gone.

Pinned elsewhere, not here: the count of owner_use_count() callers (the alloc-zone checker's L-CALLER allowlist,
E-L-RETIRED-ROOM-SOLE-OWNER, count 1), the zone counters a placement and a free write (test-sycl-zone-own-bytes-source),
and that a placement attempt is timed (test-sycl-zone-reset-audit-source).

Checks run on comment-blanked, whitespace-squashed text. NOT VACUOUS: --self-test runs the gate on in-memory mutants of
the real sources. Each mutant names the pin that must catch it, and is reported if it survives, if a different pin
catches it, or if its anchor no longer matches exactly once (NOT APPLIED). ctest registers it with --self-test.

WHAT THIS DOES NOT PROVE. It reads text. R15 scans each lock's own scope, one level: a function called under one of
those locks that allocates KV or WEIGHT inside it is not seen. The set of locks held across such a call, which the
canonical design names, needs to know which zone a request reaches, which the request's intent decides at run time;
a scan by name reports dozens of holders that only allocate RUNTIME or SCRATCH. The lock mode of rw_mutex_ around
the lister is a naming convention (_locked) here, not a check.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "ggml/src/ggml-sycl"
U = "ggml/src/ggml-sycl/unified-cache.cpp"
H = "ggml/src/ggml-sycl/unified-cache.hpp"
SKIP_DIRS = ("tests", "docs")


class ContractError(Exception):
    pass


class MutantNotApplied(Exception):
    pass


_COMMENT_OR_LITERAL = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.DOTALL)


def blank_comments(text: str) -> str:
    def repl(m: re.Match) -> str:
        t = m.group(0)
        if t.startswith("//") or t.startswith("/*"):
            return "".join("\n" if c == "\n" else " " for c in t)
        return t

    return _COMMENT_OR_LITERAL.sub(repl, text)


def squash(text: str) -> str:
    t = re.sub(r"\s+", " ", text)
    t = re.sub(r"\( ", "(", t)
    return re.sub(r" \)", ")", t)


def brace_text(text: str, open_at: int, pin: str) -> str:
    """The balanced block opening at `open_at`, skipping string and character literals."""
    depth = 0
    k = open_at
    n = len(text)
    while k < n:
        c = text[k]
        if c in "\"'":
            k += 1
            while k < n and text[k] != c:
                k += 2 if text[k] == "\\" else 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_at : k + 1]
        k += 1
    raise ContractError(f"FAIL [pin {pin}]: unbalanced block")


def enclosing_close(text: str, pos: int) -> int:
    """Where the block that holds `pos` closes: the first '}' after `pos` that no '{' after `pos` opened."""
    depth = 0
    k = pos
    n = len(text)
    while k < n:
        c = text[k]
        if c in "\"'":
            k += 1
            while k < n and text[k] != c:
                k += 2 if text[k] == "\\" else 1
        elif c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return k
            depth -= 1
        k += 1
    return n


def need_once(hay: str, needle: str, pin: str, what: str) -> int:
    n = squash(needle)
    if hay.count(n) != 1:
        raise ContractError(f"FAIL [pin {pin}]: {what}: `{needle}` appears {hay.count(n)} times, not once")
    return hay.find(n)


def need_in(hay: str, needle: str, pin: str, what: str) -> None:
    if squash(needle) not in hay:
        raise ContractError(f"FAIL [pin {pin}]: {what}: `{needle}` is missing")


def need_count(hay: str, needle: str, count: int, pin: str, what: str) -> None:
    got = hay.count(squash(needle))
    if got != count:
        raise ContractError(f"FAIL [pin {pin}]: {what}: `{needle}` appears {got} times, not {count}")


def need_ordered(hay: str, parts: tuple, pin: str, what: str) -> None:
    pos = 0
    for p in parts:
        k = hay.find(squash(p), pos)
        if k == -1:
            raise ContractError(f"FAIL [pin {pin}]: {what}: `{p}` is missing or out of order")
        pos = k + len(squash(p))


def span(hay: str, head: str, pin: str, what: str) -> tuple[int, int, int]:
    """Where the one function whose head is `head` starts, opens its body and ends. A head that stops before its
    opening brace runs to the first ") {", ") const {" or ") noexcept {" after it."""
    start = need_once(hay, head, pin, what)
    h = squash(head)
    if h.endswith("{"):
        open_at = start + len(h) - 1
    else:
        m = re.compile(r"\) (?:const )?(?:noexcept )?\{").search(hay, start)
        if m is None:
            raise ContractError(f"FAIL [pin {pin}]: {what}: no body after `{head}`")
        open_at = m.end() - 1
    return start, open_at, open_at + len(brace_text(hay, open_at, pin))


def fn(hay: str, head: str, pin: str, what: str) -> str:
    """The body of the one function whose head is `head`, from its opening brace."""
    _, open_at, end = span(hay, head, pin, what)
    return hay[open_at:end]


def calls_of(text: str) -> set[str]:
    return set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", text))


class Sources:
    """Comment-blanked, squashed text of each source. A source whose raw text is the same object as in `base` reuses
    its squashed text, so a mutant re-reads only the file it changed."""

    def __init__(self, raws: dict[str, str], base: "Sources | None" = None):
        self.raws = raws
        self.sq = {}
        for name, text in raws.items():
            if base is not None and base.raws.get(name) is text:
                self.sq[name] = base.sq[name]
            else:
                self.sq[name] = squash(blank_comments(text))


# Heads, as squashed text.
FINALIZE = "size_t unified_cache::finalize_retired_entries_locked() {"
LISTER = "bool unified_cache::list_retired_room_locked(unified_cache_entry & entry) {"
LISTED = "bool unified_cache::retired_room_listed_locked(const unified_cache_entry & entry) const {"
TAKE_BACK = "bool unified_cache::take_back_retired_room_locked(unified_cache_entry & entry) {"
AFTER_DRAIN = "bool unified_cache::release_retired_rooms_after_drain_locked() {"
OWNERS = "size_t unified_cache::release_retired_room_owners(retired_room_list & taken) {"
RECLAIM = "size_t unified_cache::reclaim_retired_room(vram_zone_id zone, size_t size) {"
PASS = "void unified_cache::process_deferred_frees_locked(reclaim_scope scope) {"
RETIRE = "expert_retire_status unified_cache::retire_expert_entry_exact(ggml_sycl_cache_id key,"
REVIVE = "bool unified_cache::revive_retired_entry_locked(entry_map::iterator it, ggml_layout_mode layout) {"
RELEASE = "void unified_cache::release_entry_allocation_locked(unified_cache_entry & entry, vram_zone_id arena_zone) {"
STAGE = "direct_stage_result unified_cache::direct_stage_expert(ggml_sycl_cache_id key,"
EVICT_ONE = "size_t unified_cache::evict_one(size_t) {"
SHUTDOWN = "bool unified_cache::shutdown_resources() {"
MODULE_SHUTDOWN = "bool shutdown_unified_cache() {"
NO_LIVE_MODEL = "unified_cache_last_release unified_cache::release_for_no_live_model(const char * site,"
ZONE_ALLOC = "void * unified_cache::zone_alloc(vram_zone_id zone,"
ZONE_ALLOC_ONCE = "void * unified_cache::zone_alloc_once(vram_zone_id zone,"
OWNED_RELEASE = ("static registered_release_status release_registered_allocation_owned("
                 "const alloc_metadata & requested, "
                 "registered_release_mode mode, bool require_exact_key, bool promotion_cleanup_on_refusal) {")
CACHE_SHARED = "static unified_cache * get_cache_shared(int effective_device) {"
FREE_RECORD = "static bool unified_free_record(runtime_alloc_record & rec) {"
CACHE_ZONE_FREE = "bool unified_cache_zone_free(int device_id, vram_zone_id zone, void * ptr) {"
ZONE_FREE = "bool unified_cache::zone_free(vram_zone_id zone, void * ptr) {"
SEAM_COPY = ("bool unified_cache::test_retain_retired_room_owner_until_event(ggml_sycl_cache_id key, "
             "sycl::event event) {")
RECORD = "struct retired_room_record {"

# A guard on the list's lock, whatever its local is named: a renamed local is not a different lock form.
GUARD_RE = re.compile(r"std::lock_guard<std::mutex> \w+\(retired_room_mutex_\);")
TAKE_BACK_CALL = "take_back_retired_room_locked("


def guard_scopes(hay: str) -> list[tuple[int, int, int]]:
    """Each lock_guard on retired_room_mutex_: where it starts, where the code it covers starts and where that ends."""
    return [(m.start(), m.end(), enclosing_close(hay, m.end())) for m in GUARD_RE.finditer(hay)]


def check_lister_and_take_back(s: Sources) -> None:
    uc, uh = s.sq[U], s.sq[H]
    # R1: one lister, called by the finalize alone, once; the record names no zone.
    finalize = fn(uc, FINALIZE, "R1", "the finalize")
    lister_start, _, lister_end = span(uc, LISTER, "R1", "the lister")
    call = squash("list_retired_room_locked(")
    outside = uc[:lister_start] + uc[lister_end:]
    if outside.count(call) != 1 or finalize.count(call) != 1:
        raise ContractError("FAIL [pin R1]: list_retired_room_locked has a caller besides the finalize's one call, so "
                            "a room could be listed while something still holds its entry")
    record = fn(uh, RECORD, "R1", "the record")
    for field in ("mem_handle owner;", "size_t bytes = 0;", "sycl::event last_write_event;"):
        need_in(record, field, "R1", "the record")
    if re.search(r"\bzone\b|vram_zone_id", record):
        raise ContractError("FAIL [pin R1]: the record names a zone: a listed room is WEIGHT by the lister's filter, "
                            "and the miss's group check, not a field, decides who may take it")
    # R2: the assert comes first, and each of the three callers tests the sequence before it calls, once.
    take_back = fn(uc, TAKE_BACK, "R2", "the take-back")
    if not take_back.startswith(squash("{ GGML_ASSERT(entry.retired_room_sequence != 0 &&")):
        raise ContractError("FAIL [pin R2]: the take-back does not assert first that the entry names a record; an "
                            "entry that names none would be marked as holding nothing and its owner dropped unseen")
    need_count(uc, TAKE_BACK_CALL, 4, "R2", "the take-back's definition and its three calls")
    callers = (
        (RETIRE, "if (pair.second.retired_room_sequence != 0) { (void) take_back_retired_room_locked(pair.second); }",
         "the default retire's un-mark"),
        (REVIVE, "if (entry.retired_room_sequence != 0 && !take_back_retired_room_locked(entry)) { return false; }",
         "the revive"),
        (RELEASE, "if (entry.retired_room_sequence != 0) { (void) take_back_retired_room_locked(entry); }",
         "release_entry_allocation_locked"),
    )
    for head, guarded, name in callers:
        body = fn(uc, head, "R2", name)
        need_in(body, guarded, "R2", f"{name} tests the sequence before its take-back")
        need_count(body, TAKE_BACK_CALL, 1, "R2", f"{name} takes a listed room back once")


def check_passes(s: Sources) -> None:
    uc = s.sq[U]
    # R3: the teardown's release runs after the finalize, under ALL_READY alone, and a second finalize only when it
    # took a record.
    passes = fn(uc, PASS, "R3", "the deferred-free pass")
    need_ordered(passes, ("(void) finalize_retired_entries_locked();",
                          "if (scope == reclaim_scope::ALL_READY) { if (release_retired_rooms_after_drain_locked()) { "
                          "(void) finalize_retired_entries_locked(); } }"), "R3", "the pass's order")
    need_count(passes, "finalize_retired_entries_locked()", 2, "R3", "the pass's finalizes")
    need_count(uc, "release_retired_rooms_after_drain_locked(", 2, "R3", "the after-drain release's head and one call")
    need_in(uc, AFTER_DRAIN, "R3", "the after-drain release answers whether it took a record")
    need_in(uc, OWNERS, "R3", "the owners' release returns the bytes")
    # R4: three passers of ALL_READY, each behind its drain, and the pass's own test; no other source names it.
    for name, text in s.sq.items():
        if name != U and "reclaim_scope::ALL_READY" in text:
            raise ContractError(f"FAIL [pin R4]: {name} passes reclaim_scope::ALL_READY")
    need_count(uc, "reclaim_scope::ALL_READY", 4, "R4", "the pass's test and the three teardowns")
    need_ordered(fn(uc, SHUTDOWN, "R4", "shutdown_resources"),
                 ("if (!drain_all_queues_noexcept()) return false;",
                  "process_deferred_frees_public(reclaim_scope::ALL_READY);"), "R4", "shutdown_resources drains first")
    need_ordered(fn(uc, NO_LIVE_MODEL, "R4", "release_for_no_live_model"),
                 ("submit_barrier_all().wait();", "process_deferred_frees_public(reclaim_scope::ALL_READY);"), "R4",
                 "release_for_no_live_model waits its barrier first")
    need_ordered(fn(uc, MODULE_SHUTDOWN, "R4", "shutdown_unified_cache"),
                 ("const bool drained = item.second->drain_all_queues_noexcept();",
                  "if (drained) { item.second->process_deferred_frees_public(unified_cache::reclaim_scope::ALL_READY); "
                  "} else { item.second->process_deferred_frees_public(); }"),
                 "R4", "the pre-census pass releases listed rooms only behind a drain that completed")


def check_finalize_release_and_erase(s: Sources) -> None:
    uc = s.sq[U]
    finalize = fn(uc, FINALIZE, "R5", "the finalize")
    # R5: a listed room stays only while the entry is still marked revivable and the record is listed; otherwise the
    # entry is released at once.
    need_once(finalize, "if (entry.retired_room_sequence != 0 ? entry.retired_revivable && "
                        "retired_room_listed_locked(entry) : list_retired_room_locked(entry)) { continue; } "
                        "release_entry_allocation_locked(entry);", "R5", "the finalize's keep")
    # R6: the take-back is the release's first act on a pointer-holding entry.
    need_in(fn(uc, RELEASE, "R6", "release_entry_allocation_locked"),
            "{ void * ptr = entry.device_ptr; if (!ptr) { return; } if (entry.retired_room_sequence != 0) { (void) "
            "take_back_retired_room_locked(entry); } if (entry.allocation_released_via_owner || "
            "entry.non_owning_external_host) { return; }", "R6", "the release takes a listed room back first")
    # R7: the two erases of a retired entry the list can reach.
    need_ordered(finalize, ("release_entry_allocation_locked(entry);", "(void) erase_entry_locked(it);"), "R7",
                 "the finalize releases before it erases")
    need_ordered(fn(uc, STAGE, "R7", "direct_stage_expert"),
                 ("revive_retired_entry_locked(",
                  "} else if (it != entries_.end() && it->second.retired && "
                  "it->second.allocation_released_via_owner && "
                  "it->second.in_use_count.load() == 0 && it->second.state != cache_entry_state::EVICTING) { "
                  "remap_or_erase_id_mapping_locked(it->first.id, it->first); (void) erase_entry_locked(it); }"),
                 "R7", "the stage erases a retired entry only once the revive found its record gone")
    # R8: the candidate walk skips a listed entry, and one whose record a miss took, second, after the evicting test.
    need_in(fn(uc, EVICT_ONE, "R8", "evict_one"),
            "for (auto & pair : entries_) { auto & entry = pair.second; if (entry.state == "
            "cache_entry_state::EVICTING) { continue; } if (entry.retired_room_sequence != 0 || "
            "entry.allocation_released_via_owner) { continue; }", "R8", "evict_one skips a listed or taken room")
    # R18: one writer of the flag that exempts an erase from the latch, inside the take-back's gone-record arm.
    need_count(uc, "allocation_released_via_owner = true;", 1, "R18", "the released-via-owner flag's writers")
    need_in(fn(uc, TAKE_BACK, "R18", "the take-back"),
            "if (node.empty()) { entry.allocation_released_via_owner = true; return false; }", "R18",
            "the take-back marks the entry only when its record is gone")


def check_lister_order(s: Sources) -> None:
    uc = s.sq[U]
    # R12: the record is built where an allocation may fail, then the sequence, the owner's move and the guard follow
    # with nothing between the move and the guard that can throw but the lock itself.
    lister = fn(uc, LISTER, "R12", "the lister")
    need_ordered(lister, ("retired_room_list one; try { "
                          "retired_room_record & record = one[retired_room_sequence_ + 1];",
                          "} catch (const std::bad_alloc &) { return false; }",
                          "entry.retired_room_sequence = ++retired_room_sequence_; one.begin()->second.owner = "
                          "std::move(entry.direct_alloc_owner); std::lock_guard<std::mutex> "
                          "guard(retired_room_mutex_); retired_rooms_.insert(one.extract(one.begin())); "
                          "return true; }"),
                 "R12", "the lister's order")


def check_reclaim(s: Sources) -> None:
    uc = s.sq[U]
    reclaim = fn(uc, RECLAIM, "R17", "the miss's reclaim")
    # R17: one extraction, inside the sole-owner and readiness test.
    need_once(uc, "if (it->second.owner.owner_use_count() == 1 && "
                  "reclaim_event_ready_nonblocking(it->second.last_write_event)) { bytes += it->second.bytes; "
                  "taken.insert(retired_rooms_.extract(it)); }", "R17", "the miss's pick")
    need_count(reclaim, "retired_rooms_.extract(", 1, "R17", "the miss's extractions")
    if "reclaim_event_ready_nonblocking(it->second.last_write_event)" not in fn(uc, RECLAIM, "R17", "the reclaim"):
        raise ContractError("FAIL [pin R17]: the pick is not in reclaim_retired_room")
    # R13: one caller, after NO_ROOM, under no lock; gates in order before the list's lock; the shortfall; the fit test.
    start, _, end = span(uc, RECLAIM, "R13", "the miss's reclaim")
    entry = fn(uc, ZONE_ALLOC, "R13", "zone_alloc")
    call = squash("reclaim_retired_room(")
    if (uc[:start] + uc[end:]).count(call) != 1 or entry.count(call) != 1:
        raise ContractError("FAIL [pin R13]: reclaim_retired_room has a caller besides zone_alloc's one call")
    need_ordered(entry, ("zone_alloc_once(zone,",
                         "if (ptr != nullptr || miss != zone_alloc_miss::NO_ROOM) { return ptr; }",
                         "reclaim_retired_room(zone, size)"), "R13", "zone_alloc reclaims only after NO_ROOM")
    if re.search(r"\b(lock_guard|unique_lock|shared_lock|scoped_lock)\b|\.lock\(", entry):
        raise ContractError("FAIL [pin R13]: zone_alloc takes a lock: the miss's release would run under it")
    need_ordered(reclaim, (
        "if (size == 0 || arena_allocator_group_index(zone) != arena_allocator_group_index(vram_zone_id::WEIGHT)) { "
        "return 0; }",
        "if (unified_cache_is_graph_compute_active() || ggml_sycl_graph_inflight_count() != 0) { return 0; }",
        "const size_t free_bytes = zone_available(zone);",
        "const size_t want = free_bytes < size ? size - free_bytes : size;",
        "std::lock_guard<std::mutex> guard(retired_room_mutex_);",
        "for (auto it = retired_rooms_.begin(); it != retired_rooms_.end() && bytes < want;) {",
    ), "R13", "the reclaim's gates, in order, before the list's lock, and its shortfall")
    need_count(reclaim, "zone_available(", 1, "R13", "the reclaim reads the zone once, after the gates")
    if not reclaim.endswith(squash("if (free_bytes + bytes < size) { while (!taken.empty()) { "
                                   "retired_rooms_.insert(taken.extract(taken.begin())); } } } "
                                   "return release_retired_room_owners(taken); }")):
        raise ContractError("FAIL [pin R13]: the reclaim does not put back, under the list's lock, the rooms that "
                            "cannot make the request fit, and release the rest after it")
    once = fn(uc, ZONE_ALLOC_ONCE, "R13", "zone_alloc_once")
    write = squash("*miss = zone_alloc_miss::NO_ROOM;")
    if once.count(write) != 2 or uc.count(write) != 2 or once.count("*miss =") != 2:
        raise ContractError("FAIL [pin R13]: NO_ROOM is written somewhere other than the attempt's two no-block exits, "
                            "so an attempt that registered or refused for another reason would reclaim")
    need_count(uc, "zone_alloc_miss::NO_ROOM", 3, "R13", "the two writes and zone_alloc's test")
    at = once.find(write)
    while at != -1:
        tail = once[at : once.find("return nullptr;", at)]
        if re.search(r"arena_register_exact\(|arena_record_allocation_locked\(|zone_used_allocate\(", tail):
            raise ContractError("FAIL [pin R13]: a NO_ROOM exit places or registers before it returns")
        at = once.find(write, at + len(write))


def check_list_lock(s: Sources) -> None:
    uc, uh = s.sq[U], s.sq[H]
    scopes = guard_scopes(uc)
    # R9: every list access is in a guard's scope, the mutex is taken only that way, and the sequence has one writer.
    for m in re.finditer(r"\bretired_rooms_\b", uc):
        if not any(begin <= m.start() < end for _, begin, end in scopes):
            raise ContractError("FAIL [pin R9]: retired_rooms_ is read or written outside a lock_guard on "
                                "retired_room_mutex_")
    if uc.count("retired_room_mutex_") != len(scopes) or not scopes:
        raise ContractError("FAIL [pin R9]: retired_room_mutex_ is taken in a form other than a scoped lock_guard, "
                            "which could let it go or keep it past its block")
    for name in ("retired_rooms_", "retired_room_mutex_"):
        if len(re.findall(rf"\b{name}\b", uh)) != 1:
            raise ContractError(f"FAIL [pin R9]: the header names {name} outside its declaration")
    writes = re.findall(r"\+\+retired_room_sequence_\b|\bretired_room_sequence_\s*(?:\+\+|[-+]?=(?!=))", uc)
    lister = fn(uc, LISTER, "R9", "the lister")
    if len(writes) != 1 or "++retired_room_sequence_" not in lister:
        raise ContractError("FAIL [pin R9]: retired_room_sequence_ has a writer besides the lister's one increment")
    # R11 before R10: what may not happen to an owner under the lock, then what may run there at all.
    seam = fn(uc, SEAM_COPY, "R11", "the test seam that copies an owner")
    for _, begin, end in scopes:
        scope = uc[begin:end]
        bad = re.search(r"std::move\(|\.owner\s*=(?!=)|reset_owned_allocation|\.reset\(|\.erase\(|\.clear\(|"
                        r"release_retired_room_owners|node_type|retired_room_list|retired_room_record|mem_handle",
                        scope)
        if bad:
            raise ContractError(f"FAIL [pin R11]: `{bad.group(0)}` under retired_room_mutex_: an owner moved, dropped "
                                "or made there would run its release, or a holder's spin lock, under the list's lock")
        for m in re.finditer(r"\bextract\(", scope):
            if not re.search(r"(?:\binsert\(\w+|\bnode = retired_rooms_)\.$", scope[: m.start()]):
                raise ContractError("FAIL [pin R11]: a node extracted under retired_room_mutex_ is neither put into a "
                                    "list nor handed to the take-back's local, so it is destroyed under the lock")
        if re.search(r"\.owner\b(?!\.)", scope) and scope not in seam:
            raise ContractError("FAIL [pin R11]: an owner is copied under retired_room_mutex_ outside the test seam")
    allowed = {"if", "for", "while", "find", "count", "extract", "insert", "begin", "end", "next", "empty",
               "owner_use_count", "reclaim_event_ready_nonblocking"}
    for _, begin, end in scopes:
        scope = uc[begin:end]
        extra = calls_of(scope) - allowed
        if extra:
            raise ContractError(f"FAIL [pin R10]: {sorted(extra)} called under retired_room_mutex_, which admits only "
                                "map operations, the owner's use count and the event status read")
        bad = re.search(r"\[|\bnew\b|\b(lock_guard|unique_lock|shared_lock|scoped_lock)\b|wait", scope)
        if bad:
            raise ContractError(f"FAIL [pin R10]: `{bad.group(0)}` under retired_room_mutex_: no subscript, "
                                "allocation, other lock or wait runs under the list's lock")


LOCK_RE = re.compile(r"std::(?:lock_guard|unique_lock|shared_lock|scoped_lock)\s*(?:<[^;{}()]*?>)?\s+\w+\s*[({]"
                     r"\s*([^;]*?)[)}]\s*;")
RELEASE_LOCKS = ("g_cache_rw_mutex", "g_runtime_alloc_mutex", "arena_allocator_group_mutex(", "retired_room_mutex_",
                 "deferred_frees_mutex_", "marked_set_mutex_")
ALLOCATING_RE = re.compile(r"(?<![\w])(zone_alloc|unified_alloc|unified_allocate|unified_allocate_owner|"
                           r"unified_cache_zone_allocate_owner|device_pool_arena_alloc|ggml_sycl_tp_alloc_tmp)\s*\(")
CALLER_LOCKS_RE = re.compile(r"\b(rw_mutex_|direct_stage_mutex_|deferred_frees_mutex_|marked_set_mutex_|"
                             r"scratch_pool_mutex_|mutex_|partial_mutex_|retired_room_mutex_|g_tensor_inventory_mutex|"
                             r"g_tp_dev1_kv_cache_mutex|g_packed_k_sidecar_mutex)\b")


def check_release_path(s: Sources) -> None:
    uc = s.sq[U]
    # R14: the release path's locks.
    owned = fn(uc, OWNED_RELEASE, "R14", "the owned release")
    for m in LOCK_RE.finditer(owned):
        if "g_runtime_alloc_mutex" in m.group(1):
            if "unified_free_record(" in owned[m.end() : enclosing_close(owned, m.end())]:
                raise ContractError("FAIL [pin R14]: the owned release frees under g_runtime_alloc_mutex, which a "
                                    "caller of a KV or WEIGHT allocation may hold")
    if "unified_free_record(" not in owned:
        raise ContractError("FAIL [pin R14]: the owned release no longer frees through unified_free_record")
    if fn(uc, CACHE_SHARED, "R14", "get_cache_shared") != squash(
            "{ auto & device_caches = unified_cache_device_caches(); std::shared_lock<std::shared_mutex> "
            "lock(g_cache_rw_mutex); auto it = device_caches.find(effective_device); if (it == device_caches.end() || "
            "!it->second) { return nullptr; } return it->second.get(); }"):
        raise ContractError("FAIL [pin R14]: get_cache_shared's shared hold on g_cache_rw_mutex covers more than the "
                            "lookup")
    need_in(fn(uc, FREE_RECORD, "R14", "unified_free_record"),
            "if (rec.handle.zone_managed) { if (rec.handle.vram_zone != vram_zone_id::COUNT) { if "
            "(!unified_cache_zone_free(rec.handle.device, rec.handle.vram_zone, rec.handle.ptr)) { return false; } }",
            "R14", "the zone arm calls the cache's zone free and nothing else")
    for head, name in ((CACHE_ZONE_FREE, "unified_cache_zone_free"), (ZONE_FREE, "zone_free")):
        bad = CALLER_LOCKS_RE.search(fn(uc, head, "R14", name))
        if bad:
            raise ContractError(f"FAIL [pin R14]: {name} names {bad.group(0)}, a lock a caller of a KV or WEIGHT "
                                "allocation holds at a miss: the miss's release would take it again")
    need_in(fn(uc, CACHE_ZONE_FREE, "R14", "unified_cache_zone_free"),
            "auto * cache = get_existing_cache_for_device(device_id);", "R14", "the cache's zone free looks up once")


def check_allocation_scopes(s: Sources) -> None:
    # R15: no allocating call directly inside a scope of a lock the release path takes, or the list's.
    for name, text in s.sq.items():
        for m in LOCK_RE.finditer(text):
            if not any(lock in m.group(1) for lock in RELEASE_LOCKS):
                continue
            scope = text[m.end() : enclosing_close(text, m.end())]
            hit = ALLOCATING_RE.search(scope)
            if hit:
                raise ContractError(f"FAIL [pin R15]: {name}: {hit.group(1)} is called under {m.group(1).strip()}: a "
                                    "KV or WEIGHT miss there would release kept rooms under a lock the release takes")


TESTS_ONLY = {
    "unified_cache_reserve_scratch_pool": r"\bunified_cache_reserve_scratch_pool\s*\(",
    "unified_cache_reserve_moe_q8_1_scratch": r"\bunified_cache_reserve_moe_q8_1_scratch\s*\(",
    "allocate_slot": r"\ballocate_slot\s*\(",
    "unified_cache_zone_allocate": r"\bunified_cache_zone_allocate\s*\(",
}


def check_tests_only(s: Sources) -> None:
    # R16: each tests-only allocator is named by its definition and its declaration alone.
    for name, pattern in TESTS_ONLY.items():
        found = sum(len(re.findall(pattern, text)) for text in s.sq.values())
        if found != 2:
            raise ContractError(f"FAIL [pin R16]: {name} is named {found} times in the backend, not by its definition "
                                "and declaration alone: a production caller holds a lock canon does not name at a miss")
    for name, text in s.sq.items():
        if not name.endswith(("vram-pool.hpp", "vram-pool.cpp")) and re.search(r"\bvram_pool\b", text):
            raise ContractError(f"FAIL [pin R16]: {name} uses vram_pool, whose allocate has no production caller")
    # The pool's reserve is named by its declaration, its definition and one call in each wrapper.
    found = sum(len(re.findall(r"\breserve_scratch_pool\(", text)) for text in s.sq.values())
    pool_wrapper = fn(s.sq[U], "bool unified_cache_reserve_scratch_pool(int device_id, size_t pool_bytes) {", "R16",
                      "the scratch pool's wrapper")
    moe_wrapper = fn(s.sq[U], "bool unified_cache_reserve_moe_q8_1_scratch(int device_id, "
                     "const moe_q8_1_scratch_demand & demand) {", "R16", "the MoE scratch wrapper")
    reserve = "cache->reserve_scratch_pool("
    if found != 4 or pool_wrapper.count(reserve) != 1 or moe_wrapper.count(reserve) != 1:
        raise ContractError(f"FAIL [pin R16]: reserve_scratch_pool is named {found} times, not by its declaration, its "
                            "definition and its two wrappers alone")


def check(s: Sources) -> None:
    check_lister_and_take_back(s)
    check_passes(s)
    check_finalize_release_and_erase(s)
    check_lister_order(s)
    check_reclaim(s)
    check_list_lock(s)
    check_release_path(s)
    check_allocation_scopes(s)
    check_tests_only(s)


def read_sources() -> dict[str, str]:
    raws = {}
    for path in sorted(BACKEND.rglob("*")):
        rel = path.relative_to(BACKEND)
        if path.suffix not in (".cpp", ".hpp", ".h") or rel.parts[0] in SKIP_DIRS:
            continue
        raws[str(path.relative_to(ROOT))] = path.read_text(errors="replace")
    return raws


def self_test(raws: dict[str, str]) -> int:
    base = Sources(raws)
    failures: list[str] = []
    n_mutants = 0

    def mutate(file: str, edits: list) -> dict[str, str]:
        out = dict(raws)
        text = out[file]
        for old, new in edits:
            if text.count(old) != 1:
                raise MutantNotApplied(f"anchor matches {text.count(old)} times in {file}: {old[:70]!r}")
            text = text.replace(old, new, 1)
        out[file] = text
        return out

    def expect_fail(name: str, pin: str, file: str, edits: list) -> None:
        nonlocal n_mutants
        n_mutants += 1
        try:
            mutated = mutate(file, edits)
        except MutantNotApplied as e:
            failures.append(f"{name}: NOT APPLIED ({e})")
            print(f"  mutant {name}: NOT APPLIED ({e})")
            return
        try:
            check(Sources(mutated, base))
        except ContractError as e:
            if f"[pin {pin}]" not in str(e):
                failures.append(f"{name}: caught by the wrong pin ({e})")
                print(f"  mutant {name}: caught by the wrong pin, not {pin}: {e}")
            else:
                print(f"  mutant {name}: caught by {pin}: {e}")
            return
        failures.append(f"{name}: SURVIVED")
        print(f"  mutant {name}: SURVIVED (pin {pin})")

    # R1: a second lister; a record that names a zone.
    expect_fail("revive-lists", "R1", U,
                [("    unretire_entry_locked(it->first, entry);\n    entry.last_access = time_++;\n",
                  "    (void) list_retired_room_locked(entry);\n    unretire_entry_locked(it->first, entry);\n"
                  "    entry.last_access = time_++;\n")])
    expect_fail("record-names-a-zone", "R1", H,
                [("        mem_handle  owner;\n        size_t      bytes = 0;\n",
                  "        mem_handle  owner;\n        size_t      bytes = 0;\n        vram_zone_id zone = "
                  "vram_zone_id::WEIGHT;\n")])
    # R2: the assert gone; a caller that does not test first.
    expect_fail("take-back-unasserted", "R2", U,
                [('    GGML_ASSERT(entry.retired_room_sequence != 0 && '
                  '"take-back of an entry that names no retired-room record");\n', "")])
    expect_fail("unmark-untested", "R2", U,
                [("                if (pair.second.retired_room_sequence != 0) {\n"
                  "                    (void) take_back_retired_room_locked(pair.second);\n                }\n",
                  "                (void) take_back_retired_room_locked(pair.second);\n")])
    # R3: the second finalize unconditional; the release on every pass.
    expect_fail("second-finalize-always", "R3", U,
                [("        if (release_retired_rooms_after_drain_locked()) {\n"
                  "            (void) finalize_retired_entries_locked();\n        }\n",
                  "        (void) release_retired_rooms_after_drain_locked();\n"
                  "        (void) finalize_retired_entries_locked();\n")])
    expect_fail("release-on-every-pass", "R3", U,
                [("    if (scope == reclaim_scope::ALL_READY) {\n"
                  "        if (release_retired_rooms_after_drain_locked()) {",
                  "    if (true) {\n        if (release_retired_rooms_after_drain_locked()) {")])
    # R4: ALL_READY after a failed drain; every public pass ALL_READY.
    expect_fail("pre-census-after-failed-drain", "R4", U,
                [("            } else {\n                item.second->process_deferred_frees_public();\n",
                  "            } else {\n                item.second->process_deferred_frees_public("
                  "unified_cache::reclaim_scope::ALL_READY);\n")])
    expect_fail("public-pass-all-ready", "R4", U,
                [("    std::unique_lock<std::shared_mutex> lock(rw_mutex_);\n"
                  "    process_deferred_frees_locked(scope);\n",
                  "    std::unique_lock<std::shared_mutex> lock(rw_mutex_);\n"
                  "    process_deferred_frees_locked(reclaim_scope::ALL_READY);\n")])
    # R5: a cleared mark keeps its room.
    expect_fail("keep-without-mark", "R5", U,
                [("entry.retired_room_sequence != 0 ? entry.retired_revivable && retired_room_listed_locked(entry) :",
                  "entry.retired_room_sequence != 0 ? retired_room_listed_locked(entry) :")])
    # R6: the take-back after the test of what the entry holds.
    expect_fail("take-back-after-released-test", "R6", U,
                [("    if (entry.retired_room_sequence != 0) {\n        (void) take_back_retired_room_locked(entry);\n"
                  "    }\n\n    if (entry.allocation_released_via_owner || entry.non_owning_external_host) {\n"
                  "        return;\n    }\n",
                  "    if (entry.allocation_released_via_owner || entry.non_owning_external_host) {\n        return;\n"
                  "    }\n\n    if (entry.retired_room_sequence != 0) {\n"
                  "        (void) take_back_retired_room_locked(entry);\n    }\n")])
    # R7: the revive-erase arm without its test of a gone record.
    expect_fail("revive-erase-untested", "R7", U,
                [("it->second.retired && it->second.allocation_released_via_owner &&", "it->second.retired &&")])
    # R8: the skip tests the sequence alone; the skip gone.
    expect_fail("evict-skips-listed-only", "R8", U,
                [("        if (entry.retired_room_sequence != 0 || entry.allocation_released_via_owner) {\n"
                  "            continue;\n",
                  "        if (entry.retired_room_sequence != 0) {\n            continue;\n")])
    expect_fail("evict-skip-gone", "R8", U,
                [("        if (entry.retired_room_sequence != 0 || entry.allocation_released_via_owner) {\n"
                  "            continue;\n        }\n", "")])
    # R18: a second writer of the released-via-owner flag.
    expect_fail("second-released-flag-writer", "R18", U,
                [("bool unified_cache::take_back_retired_room_locked(unified_cache_entry & entry) {\n",
                  "static void mark_released(unified_cache_entry & e) {\n"
                  "    e.allocation_released_via_owner = true;\n}\n\n"
                  "bool unified_cache::take_back_retired_room_locked(unified_cache_entry & entry) {\n")])
    # R12: the guard before the owner's move; a call between the move and the guard.
    expect_fail("move-under-guard", "R12", U,
                [("    one.begin()->second.owner   = std::move(entry.direct_alloc_owner);\n"
                  "    std::lock_guard<std::mutex> guard(retired_room_mutex_);\n",
                  "    std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "    one.begin()->second.owner   = std::move(entry.direct_alloc_owner);\n")])
    expect_fail("call-between-move-and-guard", "R12", U,
                [("    one.begin()->second.owner   = std::move(entry.direct_alloc_owner);\n",
                  "    one.begin()->second.owner   = std::move(entry.direct_alloc_owner);\n"
                  "    cache_generation_bump();\n")])
    # R17: no readiness read; a wait for it.
    expect_fail("pick-without-readiness", "R17", U,
                [("it->second.owner.owner_use_count() == 1 &&\n"
                  "                reclaim_event_ready_nonblocking(it->second.last_write_event)) {",
                  "it->second.owner.owner_use_count() == 1) {")])
    expect_fail("pick-waits", "R17", U,
                [("reclaim_event_ready_nonblocking(it->second.last_write_event)) {",
                  "(it->second.last_write_event.wait(), true)) {")])
    # R13: the in-flight arm gone; the whole request wanted; NO_ROOM on another exit; the gate after the lock; a
    # second caller; no fit test; zone_alloc under a lock.
    expect_fail("gate-without-inflight", "R13", U,
                [("if (unified_cache_is_graph_compute_active() || ggml_sycl_graph_inflight_count() != 0) {",
                  "if (unified_cache_is_graph_compute_active()) {")])
    expect_fail("want-the-whole-request", "R13", U,
                [("const size_t      want       = free_bytes < size ? size - free_bytes : size;",
                  "const size_t      want       = size;")])
    expect_fail("no-room-on-a-closed-group", "R13", U,
                [("    if (group.state != allocator_group_state::OPEN || !arena_zone_open(zone)) {\n"
                  "        if (scratch) {",
                  "    if (group.state != allocator_group_state::OPEN || !arena_zone_open(zone)) {\n"
                  "        *miss = zone_alloc_miss::NO_ROOM;\n        if (scratch) {")])
    expect_fail("gate-after-the-lock", "R13", U,
                [("    if (unified_cache_is_graph_compute_active() || ggml_sycl_graph_inflight_count() != 0) {\n"
                  "        return 0;\n    }\n", ""),
                 ("        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "        size_t                      bytes = 0;\n",
                  "        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "        size_t                      bytes = 0;\n"
                  "        if (unified_cache_is_graph_compute_active() || ggml_sycl_graph_inflight_count() != 0) {\n"
                  "            return 0;\n        }\n")])
    expect_fail("second-reclaim-caller", "R13", U,
                [("bool unified_cache::zone_free(vram_zone_id zone, void * ptr) {\n",
                  "bool unified_cache::zone_free(vram_zone_id zone, void * ptr) {\n"
                  "    (void) reclaim_retired_room(zone, 0);\n")])
    expect_fail("no-fit-test", "R13", U,
                [("        if (free_bytes + bytes < size) {\n", "        if (false) {\n")])
    expect_fail("zone-alloc-under-a-lock", "R13", U,
                [("    if (allocation_id == 0) return nullptr;\n\n",
                  "    if (allocation_id == 0) return nullptr;\n"
                  "    std::lock_guard<std::mutex> lock(arena_allocator_group_mutex(zone));\n\n")])
    # R9: a read outside the lock; the mutex in a form that can let go; a second sequence writer.
    expect_fail("listed-read-unlocked", "R9", U,
                [("    std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "    return retired_rooms_.count(entry.retired_room_sequence) != 0;",
                  "    return retired_rooms_.count(entry.retired_room_sequence) != 0;")])
    expect_fail("take-back-unique-lock", "R9", U,
                [("        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "        const auto                  it = retired_rooms_.find(entry.retired_room_sequence);",
                  "        std::unique_lock<std::mutex> guard(retired_room_mutex_);\n"
                  "        const auto                  it = retired_rooms_.find(entry.retired_room_sequence);")])
    expect_fail("second-sequence-writer", "R9", U,
                [("bool unified_cache::release_retired_rooms_after_drain_locked() {\n",
                  "bool unified_cache::release_retired_rooms_after_drain_locked() {\n"
                  "    retired_room_sequence_ = 0;\n")])
    # R11: an owner released, destroyed or copied under the lock.
    expect_fail("release-under-the-lock", "R11", U,
                [("            if (reclaim_event_ready_nonblocking(it->second.last_write_event, "
                  "/*after_device_drain=*/true)) {\n",
                  "            if (reclaim_event_ready_nonblocking(it->second.last_write_event, "
                  "/*after_device_drain=*/true)) {\n"
                  "                (void) it->second.owner.reset_owned_allocation();\n")])
    expect_fail("record-destroyed-under-the-lock", "R11", U,
                [("            node = retired_rooms_.extract(it);\n", "            retired_rooms_.erase(it);\n")])
    expect_fail("extract-dropped-under-the-lock", "R11", U,
                [("            node = retired_rooms_.extract(it);\n",
                  "            (void) retired_rooms_.extract(it);\n")])
    expect_fail("owner-copied-under-the-lock", "R11", U,
                [("            const auto next = std::next(it);\n"
                  "            if (reclaim_event_ready_nonblocking(it->second.last_write_event, ",
                  "            const auto next = std::next(it);\n            auto copy = it->second.owner;\n"
                  "            if (reclaim_event_ready_nonblocking(it->second.last_write_event, ")])
    # R10: another lock, a wait, a subscript under the lock.
    expect_fail("lock-under-the-list-lock", "R10", U,
                [("        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "        const auto                  it = retired_rooms_.find(entry.retired_room_sequence);",
                  "        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                  "        std::lock_guard<std::mutex> deferred(deferred_frees_mutex_);\n"
                  "        const auto                  it = retired_rooms_.find(entry.retired_room_sequence);")])
    expect_fail("wait-under-the-list-lock", "R10", U,
                [("if (reclaim_event_ready_nonblocking(it->second.last_write_event, /*after_device_drain=*/true)) {",
                  "if ((it->second.last_write_event.wait(), true)) {")])
    expect_fail("subscript-under-the-list-lock", "R10", U,
                [("    return retired_rooms_.count(entry.retired_room_sequence) != 0;",
                  "    return retired_rooms_[entry.retired_room_sequence].bytes != 0;")])
    # R14: a free under the runtime lock; the zone free takes a caller's lock; the lookup's hold widened.
    expect_fail("free-under-runtime-lock", "R14", U,
                [("        detached.owned_segments = std::move(it->second.owned_segments);\n    }\n",
                  "        detached.owned_segments = std::move(it->second.owned_segments);\n"
                  "        (void) unified_free_record(detached);\n    }\n")])
    expect_fail("zone-free-takes-rw", "R14", U,
                [("bool unified_cache::zone_free(vram_zone_id zone, void * ptr) {\n",
                  "bool unified_cache::zone_free(vram_zone_id zone, void * ptr) {\n"
                  "    std::shared_lock<std::shared_mutex> cache_lock(rw_mutex_);\n")])
    expect_fail("lookup-hold-widened", "R14", U,
                [("    return it->second.get();\n}\n\n// Non-initializing cache lookup",
                  "    unified_cache * cache = it->second.get();\n    cache->process_deferred_frees_public();\n"
                  "    return cache;\n}\n\n// Non-initializing cache lookup")])
    # R15: an allocation under the deferred-frees lock; one under an allocator group's lock.
    expect_fail("alloc-under-deferred-lock", "R15", U,
                [("    // iteration/erasure separately. No queue wait is performed while pending.\n"
                  "    std::lock_guard<std::mutex> deferred_lock(deferred_frees_mutex_);\n",
                  "    // iteration/erasure separately. No queue wait is performed while pending.\n"
                  "    std::lock_guard<std::mutex> deferred_lock(deferred_frees_mutex_);\n"
                  "    (void) unified_alloc(nullptr);\n")])
    group_lock = ("        std::lock_guard<std::mutex> lock(arena_allocator_group_mutex(zone));\n"
                  "        allocator_group & group = arena_allocator_groups_[arena_allocator_group_index(zone)];\n"
                  "        if (group.state != allocator_group_state::OPEN || !arena_zone_open(zone)) return nullptr;\n")
    expect_fail("alloc-under-group-lock", "R15", U,
                [(group_lock, group_lock + "        (void) zone_alloc(vram_zone_id::WEIGHT, size);\n")])
    # R16: a production caller of a tests-only allocator; a vram_pool in the backend.
    expect_fail("zone-allocate-called", "R16", U,
                [("    auto * cache = get_existing_cache_for_device(device_id);\n"
                  "    return cache && cache->zone_free(zone, ptr);\n",
                  "    auto * cache = get_existing_cache_for_device(device_id);\n"
                  "    (void) unified_cache_zone_allocate(device_id, zone, 0, nullptr, 256);\n"
                  "    return cache && cache->zone_free(zone, ptr);\n")])
    expect_fail("vram-pool-used", "R16", U,
                [("static unified_cache * get_cache_shared(int effective_device) {\n",
                  "static vram_pool * g_vram_pool_probe = nullptr;\n\n"
                  "static unified_cache * get_cache_shared(int effective_device) {\n")])

    # A guard's local is a name, not a lock form: the take-back's guard renamed must still pass every pin.
    take_back_guard = ("        std::lock_guard<std::mutex> guard(retired_room_mutex_);\n"
                       "        const auto                  it = retired_rooms_.find(entry.retired_room_sequence);")
    try:
        check(Sources(mutate(U, [(take_back_guard, take_back_guard.replace("guard(", "lock("))]), base))
        print("  self-test: a renamed guard local passes")
    except (ContractError, MutantNotApplied) as e:
        failures.append(f"renamed-guard-local: {e}")
        print(f"  self-test: a renamed guard local FAILS: {e}")

    # The NOT APPLIED report must fire on an anchor the sources do not hold, or a stale mutant would pass unseen.
    try:
        mutate(U, [("this anchor is in no source", "x")])
        failures.append("stale-anchor-not-reported")
        print("  self-test: a stale mutant anchor is NOT reported")
    except MutantNotApplied:
        print("  self-test: a stale mutant anchor is reported")

    try:
        check(base)
        print("  self-test: unmodified tree passes")
    except ContractError as e:
        print(f"  self-test: unmodified tree FAILS: {e}")
        failures.append("unmodified")

    if failures:
        print(f"SELF-TEST FAIL: {', '.join(failures)}")
        return 1
    print(f"SELF-TEST PASS: {n_mutants} mutants caught by their pins, unmodified tree passes")
    return 0


def main(argv: list[str]) -> int:
    raws = read_sources()
    if U not in raws or H not in raws:
        print(f"FAIL: {U} or {H} is missing")
        return 1
    if "--self-test" in argv:
        return self_test(raws)
    try:
        check(Sources(raws))
    except ContractError as e:
        print(e)
        return 1
    print("PASS: the finalize alone lists a room; every take-back tests first; the list is touched only under its leaf "
          "lock, where no owner is dropped; the teardown releases rooms behind a drain; the miss reclaims once, after "
          "NO_ROOM, past its gates, for its shortfall, behind each record's last write")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

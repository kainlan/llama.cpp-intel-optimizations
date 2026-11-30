#!/usr/bin/env python3
"""A model-scoped reclaim releases each entry through its owner and returns the room queued when it is called, in
the same call, after waiting each queued free's own event.

Pins, on comment-stripped uc and uh:
  - reclaim_weight_entries releases every erased entry through release_entry_allocation_locked(entry), before the
    erase, and keeps no copied owner test: no push into to_free, no free_stale_weight_allocs, no stale_weight_alloc;
  - reclaim_weight_entries calls wait_then_release_queued_frees() once, after that release and after its last
    direct_stage_mutex_ block, with no release or enqueue between that call and its one return; its first
    audit.largest_free assignment comes after that call and reads zone_largest_free(vram_zone_id::WEIGHT) itself;
  - the only callers are reclaim_weight_entries and the two cache teardowns that wait first;
  - every push into deferred_frees_ stamps the free's sequence first;
  - the function copies (sequence, event) under deferred_frees_mutex_, waits nothing inside that scope and takes no
    free out of deferred_frees_ before its release; it waits each copy with no cache lock held, reads no event
    status, and, under rw_mutex_ and deferred_frees_mutex_, releases through the walk's own body only a free whose
    sequence is in the copy and whose wait returned. The walk releases through the same body;
  - a retire's free waits on the entry's last write: release_entry_allocation_locked queues an owner behind its last
    write, or behind enqueue_deferred_free_behind_all_queues (its one caller) when the entry records none; the host
    fallback records its waited copy as a complete write; an owner-less arena block is freed at once only when
    reclaim_event_ready_nonblocking reads its last write done (else queued behind that write); no event-less
    enqueue_deferred_free is declared;
  - no raw enqueue_deferred_free(void * ptr, size_t size, ...) is declared or defined, and every push into
    deferred_frees_ queues a free marked managed or zone-managed: no free is queued without an owner or a zone;
  - past its budget-charged arm, release_entry_allocation_locked only logs an ERROR and asserts: an entry of a new kind
    fails rather than be freed behind a complete event under a reader that holds no lease;
  - the walk's release (release_deferred_free_entry_locked) submits no barrier, keeps no free queued (it never returns
    false), releases nothing through a pointer lookup, and its last arm, a free with neither flag, logs an ERROR and
    asserts; the cache teardown's walk (shutdown_resources) releases nothing through a pointer lookup either;
  - the walk's release takes an arena pointer only for a managed free, so a free with neither flag reaches its
    assert wherever it points;
  - no function but an enqueue writes an `entry.event` or `entry.has_event`, so a queued free's event cannot change
    after the model-scoped release copied its sequence;
  - the cache teardown's last arm, a queued free with neither flag, logs an ERROR and asserts, as the walk's does;
  - reclaim_event_ready_nonblocking makes the status read only after a drain or on a run without queue profiling, and
    each enqueue probe (the managed overload with an event, and the zone free) reads the status only in the else of
    `if (ggml_sycl_queue_profiling_enabled())`.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UC = ROOT / "ggml/src/ggml-sycl/unified-cache.cpp"
UH = ROOT / "ggml/src/ggml-sycl/unified-cache.hpp"

RELEASE = "wait_then_release_queued_frees"
BODY = "release_deferred_free_entry_locked"
OWNER_RELEASE = "release_entry_allocation_locked(entry);"
# The deleted hand-off: a std::vector<stale_weight_alloc> to_free, a push into it per erased entry, and
# free_stale_weight_allocs(to_free). The name to_free alone is not the hand-off; a push into it is.
COPIED_OWNER_TEST = (r"\bto_free\s*\.\s*(?:push_back|emplace_back)\s*\(", r"\bfree_stale_weight_allocs\b",
                     r"\bstale_weight_alloc\b")
CALLERS = {"reclaim_weight_entries", "shutdown_resources", "release_for_no_live_model"}
STATUS_READS = ("event_complete(", "reclaim_event_ready_nonblocking(", "command_execution_status",
                "locked_event_ready(", "retired_record_ready_nonblocking(", "get_info<")
AFTER_RELEASE_FORBIDDEN = ("zone_free(", "enqueue_deferred_", "erase_entry_locked(", "release_entry_allocation_locked(",
                           "host_zone_free(")
SNAPSHOT_LOCK = "std::lock_guard<std::mutex> deferred_lock(deferred_frees_mutex_);"
STAMP = "entry.sequence = ++deferred_free_sequence_;"
WAIT = "w.event.wait_and_throw();"
CATCH = '        } catch (...) {\n            GGML_LOG_WARN(\n                "[UNIFIED-CACHE] model-scoped reclaim'
CATCH_MARKED = CATCH.replace("{\n", "{\n            w.waited = true;\n", 1)
SILENT_CATCH = r"(\} catch \(\.\.\.\) \{\n)\s*GGML_LOG_WARN\(\s*\"\[UNIFIED-CACHE\] model-scoped reclaim[^;]*;\n"
SNAPSHOT_EVENT = "            w.event    = entry.event;\n"
OWNER_LINE = "            " + OWNER_RELEASE + "\n            if (entry.device_ptr) {\n"
OWNER_ARM = "enqueue_deferred_free(ref, entry.last_write_event);"
BARRIER_ARM = "enqueue_deferred_free_behind_all_queues(ref);"
OWNER_IF = "if (entry.has_write_event) {"
HOST_OWNER = "entry.direct_alloc_owner = host_alloc_owner;"
HOST_WRITE = "entry.has_write_event    = true;"
# The checks read HOST_WRITE as a pattern: clang-format realigns an assignment when a longer one is added beside it.
# The literal stays for the mutants, which rewrite the text as it stands.
HOST_WRITE_RE = r"\bentry\.has_write_event\s*=\s*true;"
ARENA_TEST = "if (entry.has_write_event && !reclaim_event_ready_nonblocking(entry.last_write_event)) {"
ARENA_QUEUE = "enqueue_deferred_zone_free(arena_zone, ptr, entry.size, entry.last_write_event);"
READY_GATE = "if (after_device_drain || !ggml_sycl_queue_profiling_enabled()) {"
PROBE_GATE = "if (ggml_sycl_queue_profiling_enabled()) {"
PROBE_READ = "(void) event.get_info<sycl::info::event::command_execution_status>();"
PROBE_BODIES = (
    "void unified_cache::enqueue_deferred_free(const managed_alloc_ref & handle, const sycl::event & event)",
    "void unified_cache::enqueue_deferred_zone_free(")
EVENTLESS = r"enqueue_deferred_free\(\s*(?:const\s+managed_alloc_ref\s*&\s*\w*|void\s*\*\s*\w*\s*,\s*size_t\s*\w*)\s*\)"
# A raw free names a pointer, not an owner: any enqueue_deferred_free whose first parameter is a void *.
RAW_DECL = r"\benqueue_deferred_free\s*\(\s*void\s*\*[^)]*\)"
# The managed overload's declaration line, which the uh mutants insert a declaration beside.
MANAGED_DECL = "    void        enqueue_deferred_free(const managed_alloc_ref & handle, const sycl::event & event);\n"
# An ERROR line, then the assert, closing its block: the shape of pool_allocated's and the budget arm's, whose
# `return;` after the assert is allowed and not required.
ASSERT_TAIL = r"\s*GGML_LOG_ERROR\([^;]*\);\s*GGML_ASSERT\(\s*false\s*&&\s*\"[^\"]*\"\s*\);\s*(?:return\s*;\s*)?"
BUDGET_ARM = "if (entry.cache_budget_charged) {"
LEGACY_ASSERT = re.compile(r"(\n    GGML_LOG_ERROR\(\"\[UNIFIED-CACHE\] cache entry with no owner[^;]*;\n"
                           r"    GGML_ASSERT\(false && \"[^\"]*\"\);\n)\}")
WALK_HEAD = "bool unified_cache::" + BODY + "("
WALK_MANAGED = "} else if (entry.managed) {"
TEARDOWN_HEAD = "bool unified_cache::shutdown_resources() {"
TEARDOWN_LOOP = "for (auto & entry : deferred_frees_) {"
FLAGGED = r"\bentry\.(?:managed|zone_managed)\s*=\s*true\s*;"
# The model-scoped release finds a waited free by its sequence alone, which holds only while a queued free's event
# never changes: the enqueues write it before the push and no other function writes an `entry`'s event. The host
# free and unpin_on_event write their own lists' entries.
EVENT_WRITE = r"\bentry\s*\.\s*(?:event|has_event)\s*=(?!=)"
EVENT_WRITERS = {"enqueue_deferred_free_behind_all_queues", "enqueue_deferred_free", "enqueue_deferred_zone_free",
                 "enqueue_deferred_host_free", "unpin_on_event"}
WALK_VISIT = "    ggml_sycl::vector_compact_visit(deferred_frees_, [this](deferred_free_entry & entry) {\n"
BEHIND_ALL_HEAD = "void unified_cache::enqueue_deferred_free_behind_all_queues("
RELEASE_TEST = ("found == snapshot.end()", "found->sequence != entry.sequence", "!found->waited")
TAKE_OUT = (r"\bdeferred_frees_\s*(\.\s*(erase|clear|swap|pop_back|resize|assign)\b|=[^=])"
            r"|\b(swap|move|make_move_iterator)\s*\([^;]*\bdeferred_frees_\b"
            r"|\bvector_compact_visit\s*\(\s*deferred_frees_\b|std::move\(\s*entry\b")
CACHE_LOCK = r"\b(unique_lock|shared_lock|lock_guard|scoped_lock)\b|\block\s*\("
SNAPSHOT_END = "            snapshot.push_back(w);\n        }\n"
# The release call, the comment lines after it and the audit block that reads the weight zone's largest free block.
AUDIT_READ_BLOCK = (r"(    " + RELEASE + r"\(\);\n)((?:    //[^\n]*\n)*)"
                    r"(    if \(audit\.active\(\)\) \{\n        audit\.largest_free\s*=.*?\n    \}\n)")


def strip_comments(text: str) -> str:
    # One pass, so the comment that opens first wins: a `/*` inside a `//` comment is part of that comment. Stripping
    # blocks first took it for the start of a block and blanked every line up to the next `*/`, out of every check.
    return re.sub(r"//[^\n]*|/\*.*?\*/",
                  lambda m: "" if m.group(0).startswith("//") else re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def block_at(text: str, open_at: int) -> str:
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
    return ""


def body_of(text: str, head: str) -> str:
    start = text.find(head)
    if start < 0:
        return ""
    return block_at(text, text.find("{", start))


def enclosing_function(text: str, at: int) -> str:
    heads = list(re.finditer(r"^[^\s#/][^\n]*unified_cache::(\w+)\(", text[:at], flags=re.M))
    return heads[-1].group(1) if heads else ""


def check_reclaim(uc: str, uh: str, errors: list) -> None:
    reclaim = body_of(uc, "size_t unified_cache::reclaim_weight_entries(")
    if not reclaim:
        errors.append("reclaim_weight_entries not found")
        return
    for pattern in COPIED_OWNER_TEST:
        found = re.search(pattern, reclaim)
        if found:
            errors.append("reclaim_weight_entries keeps a copied owner test: %s" % found.group(0))
    for name in ("struct stale_weight_alloc", "free_stale_weight_allocs("):
        if name in uh or name in uc:
            errors.append("the copied owner test's hand-off is still declared or defined: %s" % name)
    owner = reclaim.find(OWNER_RELEASE)
    # A pattern, not a literal: clang-format aligns `it =` with an assignment added on a neighbouring line.
    erase_at = re.search(r"\bit\s*=\s*erase_entry_locked\(it\);", reclaim)
    erase = erase_at.start() if erase_at else -1
    if reclaim.count(OWNER_RELEASE) != 1 or erase < 0 or not owner < erase:
        errors.append("reclaim_weight_entries does not release each erased entry through its owner before the erase")
    if owner >= 0 and erase >= 0 and (reclaim.count("{", 0, owner) - reclaim.count("}", 0, owner) !=
                                      reclaim.count("{", 0, erase) - reclaim.count("}", 0, erase)):
        errors.append("the owner release is conditional: it is not in the erase's block")
    if owner >= 0 and reclaim[reclaim.rfind("\n", 0, owner) + 1:owner].strip():
        errors.append("the owner release is conditional: something precedes it on its line")
    if owner >= 0 and not reclaim[:owner].rstrip().endswith((";", "{", "}")):
        errors.append("the owner release is conditional: the line before it is a guard")
    call = RELEASE + "();"
    if reclaim.count(call) != 1:
        errors.append("reclaim_weight_entries does not call %s exactly once" % RELEASE)
        return
    at = reclaim.find(call)
    if owner < 0 or at < owner:
        errors.append("the release does not follow the owner releases")
    # An erased owner-backed entry's block returns only in the release call: an audit read before it under-reports.
    # The assignment must make the read itself: a value read into a local before the call under-reports the same way.
    audit_read = re.search(r"\baudit\.largest_free\s*=([^;]*);", reclaim)
    if not audit_read:
        errors.append("reclaim_weight_entries reads no largest free block for the audit")
    elif audit_read.start() < at:
        errors.append("the audit reads the largest free block before the same-call release")
    elif not re.fullmatch(r"\s*zone_largest_free\(\s*vram_zone_id::WEIGHT\s*\)\s*", audit_read.group(1)):
        errors.append("the audit's largest_free assignment does not read zone_largest_free(vram_zone_id::WEIGHT) "
                      "itself: %s" % " ".join(audit_read.group(1).split()))
    tables = reclaim.rfind("std::unique_lock<std::shared_mutex> lock(direct_stage_mutex_);")
    tables_open = reclaim.rfind("{", 0, tables)
    if tables < 0 or at < tables_open + len(block_at(reclaim, tables_open)):
        errors.append("the release does not follow the direct-stage table block")
    if len(re.findall(r"\breturn\b", reclaim)) != 1:
        errors.append("reclaim_weight_entries has a return that can skip the release")
    tail = reclaim[at + len(call):]
    for name in AFTER_RELEASE_FORBIDDEN:
        if name in tail:
            errors.append("reclaim_weight_entries frees or queues after the release: %s" % name)


def check_release(uc: str, errors: list) -> None:
    fn = body_of(uc, "void unified_cache::" + RELEASE + "()")
    if not fn:
        errors.append("%s is not defined" % RELEASE)
        return
    for read in STATUS_READS:
        if read in fn:
            errors.append("%s reads event status: %s" % (RELEASE, read))
    snap = fn.find(SNAPSHOT_LOCK)
    if snap < 0:
        errors.append("%s takes no snapshot under deferred_frees_mutex_" % RELEASE)
        return
    scope_open = fn.rfind("{", 0, snap)
    scope = block_at(fn, scope_open)
    scope_end = scope_open + len(scope)
    if "w.sequence = entry.sequence;" not in scope or "w.event    = entry.event;" not in scope:
        errors.append("the snapshot does not copy each free's sequence and event")
    if "wait" in scope.replace("queued_free_wait", ""):
        errors.append("%s waits inside the snapshot's deferred_frees_mutex_ scope" % RELEASE)
    if re.search(TAKE_OUT, fn[:fn.find("lock(rw_mutex_)")]):
        errors.append("%s takes frees out of deferred_frees_ before it releases them" % RELEASE)
    wait = fn.find(WAIT)
    rw = fn.find("lock(rw_mutex_)")
    release = fn.find(BODY + "(")
    if wait < 0 or rw < 0 or release < 0 or not (scope_end <= wait < rw < release):
        errors.append("%s does not snapshot, wait each copy, then release under rw_mutex_" % RELEASE)
    elif re.search(CACHE_LOCK, fn[scope_end:wait]):
        errors.append("%s waits with a cache lock held" % RELEASE)
    if wait >= 0:
        try_open = fn.rfind("try {", 0, wait)
        catch = fn.find("catch (...)", wait)
        handler = block_at(fn, fn.find("{", catch)) if catch >= 0 else ""
        if ("w.waited = true;" not in fn[wait:catch] or "waited = true" in fn[try_open:wait] or
                "waited = true" in handler):
            errors.append("a free whose wait threw is marked waited")
        if "GGML_LOG_WARN(" not in handler or "w.ptr" not in handler or "w.zone" not in handler:
            errors.append("a wait that threw is not logged at WARN with its pointer and zone")
    visit_at = fn.find("vector_compact_visit(deferred_frees_")
    visit = fn[visit_at:release] if 0 <= visit_at < release else ""
    for test in RELEASE_TEST:
        if test not in visit:
            errors.append("the release takes a free outside the waited snapshot (missing `%s`)" % test)


def check_retire_events(uc: str, uh: str, errors: list) -> None:
    release = body_of(uc, "void unified_cache::release_entry_allocation_locked(")
    if OWNER_ARM not in release or BARRIER_ARM not in release:
        errors.append("the owner arm does not queue behind the entry's last write, or behind a barrier on every queue "
                      "when the entry records none")
    if len(re.findall(r"\benqueue_deferred_free_behind_all_queues\(", uc)) != 2:
        errors.append("enqueue_deferred_free_behind_all_queues is called outside the owner arm")
    host_at = uc.find(HOST_OWNER)
    publish_end = uc.find("entries_.find(cache_key);", host_at) if host_at >= 0 else -1
    if host_at < 0 or publish_end < 0 or not re.search(HOST_WRITE_RE, uc[host_at:publish_end]):
        errors.append("the host fallback's waited copy records no write event")
    write_if = release.find(OWNER_IF)
    write_branch = block_at(release, release.find("{", write_if)) if write_if >= 0 else ""
    if OWNER_ARM in release and BARRIER_ARM in release and (OWNER_ARM not in write_branch or
                                                            BARRIER_ARM in write_branch):
        errors.append("the owner arm's branches are swapped: an entry with a write event does not queue behind it")
    if "submit_barrier_all(" in release:
        errors.append("release_entry_allocation_locked submits a barrier on every queue")
    arena = body_of(release, "if (vram_owns(ptr))")
    if ARENA_TEST not in arena or ARENA_QUEUE not in arena or "zone_free(arena_zone, ptr);" not in arena:
        errors.append("the arena arm does not queue a block whose last write is not known done")
    arena_if = arena.find(ARENA_TEST)
    if arena_if >= 0 and ARENA_QUEUE not in block_at(arena, arena.find("{", arena_if)):
        errors.append("the arena arm's branches are swapped: a block whose write is not done is freed at once")
    if "event_complete(" in arena:
        errors.append("the arena arm reads event status outside reclaim_event_ready_nonblocking")
    for decl in re.finditer(RAW_DECL, uh + uc):
        errors.append("a raw enqueue_deferred_free is declared or defined, which queues a free with no owner: %s"
                      % " ".join(decl.group(0).split()))
    budget = release.find(BUDGET_ARM)
    if budget < 0:
        errors.append("release_entry_allocation_locked's budget-charged arm is not found, so its last arm is unread")
    else:
        budget_open = release.find("{", budget)
        legacy = release[budget_open + len(block_at(release, budget_open)):]
        if (not re.fullmatch(ASSERT_TAIL + r"\}\s*", legacy) or
                not re.search(r",\s*ptr\s*,\s*entry\.size\s*\)\s*;", legacy)):
            errors.append("release_entry_allocation_locked's last arm does not log an ERROR with the pointer and size, "
                          "then assert: an entry past the budget-charged arm is freed instead of failing")
    for decl in re.finditer(EVENTLESS, uh + uc):
        errors.append("an event-less enqueue_deferred_free is declared or defined: %s" % decl.group(0))
    ready = body_of(uc, "bool unified_cache::reclaim_event_ready_nonblocking(")
    gate = body_of(ready, READY_GATE)
    if not gate or "return event_complete(evt);" not in gate or ready.count("event_complete(") != 1:
        errors.append("reclaim_event_ready_nonblocking reads status on a profiling run without a drain")
    for head in PROBE_BODIES:
        fn = body_of(uc, head)
        at = fn.find(PROBE_GATE)
        branch = block_at(fn, fn.find("{", at)) if at >= 0 else ""
        rest = fn[at + len(PROBE_GATE) - 1 + len(branch):] if branch else ""
        other = block_at(rest, rest.find("{")) if rest.lstrip().startswith("else {") else ""
        if fn.count(PROBE_READ) != 1 or PROBE_READ not in other:
            errors.append("an enqueue probe reads status on a profiling run: %s" % head.split("(")[0])


def last_arm_asserts(body: str) -> bool:
    # The arm after the managed arm's block is an else whose block is an ERROR line and an assert.
    managed = body.find(WALK_MANAGED)
    if managed < 0:
        return False
    managed_open = managed + len(WALK_MANAGED) - 1
    rest = body[managed_open + len(block_at(body, managed_open)):]
    return re.match(r"\s*else\s*\{" + ASSERT_TAIL + r"\}", rest) is not None


def check_walk(uc: str, errors: list) -> None:
    walk = body_of(uc, WALK_HEAD)
    if not walk:
        errors.append("%s is not defined, so the walk's release is unread" % BODY)
        return
    if "submit_barrier_all(" in walk:
        errors.append("the walk's release re-arms a free: %s submits a barrier on every queue" % BODY)
    if re.search(r"\breturn\s+false\b", walk):
        errors.append("the walk's release keeps a free queued: %s returns false" % BODY)
    if "unified_lookup(" in walk:
        errors.append("the walk's release frees a pointer through a lookup, not through its owner or zone")
    for arena in re.finditer(r"\bvram_owns\s*\(", walk):
        if not re.search(r"\bentry\.managed\s*&&\s*\Z", walk[:arena.start()]):
            errors.append("the walk's release skips an arena pointer without testing that the free is managed: a "
                          "free with neither flag in the arena leaves the queue unreleased instead of failing")
    if not last_arm_asserts(walk):
        errors.append("the walk's release does not log an ERROR and assert on a free that is neither managed nor "
                      "zone-managed")
    teardown = body_of(uc, TEARDOWN_HEAD)
    loop = body_of(teardown, TEARDOWN_LOOP) if teardown else ""
    if not loop:
        errors.append("the cache teardown's deferred-free loop (shutdown_resources) is not found")
        return
    if "unified_lookup(" in loop:
        errors.append("the cache teardown frees a queued pointer through a lookup, not through its owner or zone")
    if not last_arm_asserts(loop):
        errors.append("the cache teardown does not log an ERROR and assert on a queued free that is neither managed "
                      "nor zone-managed")


def check(uc: str, uh: str) -> list:
    errors = []
    uc = strip_comments(uc)
    uh = strip_comments(uh)
    check_reclaim(uc, uh, errors)
    callers = [enclosing_function(uc, m.start()) for m in re.finditer(r"(?<![\w:])" + RELEASE + r"\(\)\s*;", uc)]
    if callers.count("reclaim_weight_entries") != 1 or set(callers) - CALLERS:
        errors.append("%s has callers outside reclaim_weight_entries and the waiting teardowns: %s"
                      % (RELEASE, sorted(callers)))
    pushes = [m.start() for m in re.finditer(r"deferred_frees_\.(push_back|emplace_back|insert)\(", uc)]
    unstamped = [p for p in pushes if STAMP not in uc[max(0, p - 200):p]]
    if not pushes or unstamped:
        errors.append("a push into deferred_frees_ stamps no sequence (%d of %d)" % (len(unstamped), len(pushes)))
    for p in pushes:
        heads = list(re.finditer(r"^[^\s#/][^\n]*unified_cache::(\w+)\(", uc[:p], flags=re.M))
        start = heads[-1].start() if heads else 0
        if not re.search(FLAGGED, uc[start:p]):
            errors.append("a push into deferred_frees_ queues a free that is neither managed nor zone-managed: in %s"
                          % (heads[-1].group(1) if heads else "(no function)"))
    writers = {enclosing_function(uc, write.start()) for write in re.finditer(EVENT_WRITE, uc)}
    for writer in sorted(writers - EVENT_WRITERS):
        errors.append("a queued free's event is written after its push, in %s: the model-scoped release finds a "
                      "waited free by its sequence alone" % writer)
    check_release(uc, errors)
    check_retire_events(uc, uh, errors)
    check_walk(uc, errors)
    walk = body_of(uc, "void unified_cache::process_deferred_frees_locked(")
    if "return " + BODY + "(entry);" not in walk:
        errors.append("the deferred walk does not release through %s" % BODY)
    if (not re.search(r"\bvoid\s+" + RELEASE + r"\(\);", uh) or
            not re.search(r"\bbool\s+" + BODY + r"\(deferred_free_entry & entry\);", uh) or
            not re.search(r"uint64_t\s+sequence\s*=\s*0;", uh) or
            not re.search(r"uint64_t\s+deferred_free_sequence_\s*=\s*0;", uh)):
        errors.append("the declarations, the sequence field or deferred_free_sequence_ are missing from uh")
    return errors


def mutants() -> dict:
    call = "    " + RELEASE + "();\n"
    return {
        "no release": lambda u: u.replace(call, "", 1),
        "release before the direct-stage table block": lambda u: u.replace(call, "", 1).replace(
            "    if (audit.active()) {\n", call + "    if (audit.active()) {\n", 1),
        "a default walk calls it": lambda u: re.sub(r"(\n    process_deferred_frees_locked\([^)]*\);\n)\}",
                                                   lambda m: m.group(1) + "    " + RELEASE + "();\n}", u, count=1),
        "a status read": lambda u: u.replace(WAIT, "(void) event_complete(w.event);", 1),
        "no wait": lambda u: u.replace(WAIT, "", 1),
        "the walk inlines its own release": lambda u: u.replace("return " + BODY + "(entry);", "return true;", 1),
        "a free after the release": lambda u: u.replace(call, call + "    zone_free(vram_zone_id::WEIGHT, nullptr);\n",
                                                        1),
        "a wait inside the snapshot scope": lambda u: u.replace(SNAPSHOT_EVENT, SNAPSHOT_EVENT + "            " + WAIT
                                                                + "\n", 1),
        "a release after a wait that threw": lambda u: u.replace(" || !found->waited", "", 1),
        "a release of a free outside the snapshot": lambda u: u.replace(" || found->sequence != entry.sequence", "",
                                                                        1),
        "a failed wait marked waited": lambda u: u.replace(CATCH, CATCH_MARKED, 1),
        "a silent catch": lambda u: re.sub(SILENT_CATCH, r"\1", u, count=1),
        "an enqueue that stamps no sequence": lambda u: u.replace("        " + STAMP + "\n", "", 1),
        "release inside the direct-stage table block": lambda u: u.replace(call, "", 1).replace(
            "        if (!keep_direct_tables) {\n", call + "        if (!keep_direct_tables) {\n", 1),
        "a snapshot that takes the frees out": lambda u: u.replace(
            SNAPSHOT_END, SNAPSHOT_END + "        deferred_frees_.clear();\n", 1),
        "a snapshot that swaps the frees out": lambda u: u.replace(
            SNAPSHOT_END, SNAPSHOT_END + "        std::vector<deferred_free_entry> taken;\n"
            "        taken.swap(deferred_frees_);\n", 1),
        "a free marked waited before its wait": lambda u: u.replace(
            "            " + WAIT + "\n            w.waited = true;\n",
            "            w.waited = true;\n            " + WAIT + "\n", 1),
        "a wait under a cache lock": lambda u: u.replace(
            "    for (queued_free_wait & w : snapshot) {\n",
            "    std::shared_lock<std::shared_mutex> held(rw_mutex_);\n"
            "    for (queued_free_wait & w : snapshot) {\n", 1),
        "the copied owner test": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, "to_free.push_back(entry.device_ptr);"), 1),
        "a push into to_free beside the owner release": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, OWNER_RELEASE + "\n            to_free.push_back(entry.device_ptr);"), 1),
        "a guarded owner release": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, "if (!entry.direct_alloc_owner.valid()) " + OWNER_RELEASE), 1),
        "an owner release in its own block": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE,
            "if (!entry.direct_alloc_owner.valid()) {\n                " + OWNER_RELEASE + "\n            }"), 1),
        "an owner release under a braceless guard": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, "if (!entry.direct_alloc_owner.valid())\n                " + OWNER_RELEASE), 1),
        "an audit read before the release": lambda u: re.sub(AUDIT_READ_BLOCK, r"\3\1\2", u, count=1, flags=re.S),
        "no audit read": lambda u: re.sub(AUDIT_READ_BLOCK, r"\1\2", u, count=1, flags=re.S),
        "an audit read carried in a local from before the release": lambda u: re.sub(
            r"(\baudit\.largest_free\s*=\s*)zone_largest_free\(vram_zone_id::WEIGHT\);", r"\1largest_before_release;",
            u.replace(call, "    const size_t largest_before_release = zone_largest_free(vram_zone_id::WEIGHT);\n"
                      + call, 1), count=1),
        "the owner arm drops the write event": lambda u: u.replace(
            OWNER_ARM, "enqueue_deferred_free(ref, sycl::event{});", 1),
        "a retire behind a barrier on every queue": lambda u: u.replace(
            OWNER_ARM, "enqueue_deferred_free(ref, submit_barrier_all());", 1),
        "an entry with no write loses its barrier": lambda u: u.replace(
            BARRIER_ARM, "enqueue_deferred_free(ref, sycl::event{});", 1),
        "the host fallback records no write": lambda u: u[:u.find(HOST_OWNER)] + u[u.find(HOST_OWNER):].replace(
            HOST_WRITE, "entry.has_write_event    = false;", 1),
        "the arena arm frees at once": lambda u: u.replace(ARENA_TEST, "if (false) {", 1),
        "a raw overload defined again": lambda u: u.replace(
            BEHIND_ALL_HEAD, "void unified_cache::enqueue_deferred_free(void * ptr, size_t size, const sycl::event & "
            "event) {\n    (void) ptr;\n    (void) size;\n    (void) event;\n}\n\n" + BEHIND_ALL_HEAD, 1),
        "a legacy arm that queues again": lambda u: LEGACY_ASSERT.sub(
            "\n    enqueue_deferred_free(ptr, entry.size, entry.last_write_event);\n}", u, count=1),
        "a legacy arm that logs and does not assert": lambda u: LEGACY_ASSERT.sub(
            lambda m: re.sub(r"    GGML_ASSERT\([^;]*;\n", "", m.group(1)) + "}", u, count=1),
        "a walk that re-arms a barrier": lambda u: u.replace(
            WALK_HEAD + "deferred_free_entry & entry) {\n", WALK_HEAD + "deferred_free_entry & entry) {\n"
            "    if (!entry.has_event) {\n        entry.event     = submit_barrier_all();\n"
            "        entry.has_event = true;\n        return false;\n    }\n", 1),
        "a walk that waits on a barrier": lambda u: u.replace(
            WALK_HEAD + "deferred_free_entry & entry) {\n", WALK_HEAD + "deferred_free_entry & entry) {\n"
            "    submit_barrier_all().wait();\n", 1),
        "a walk that keeps a free queued": lambda u: u.replace(
            WALK_HEAD + "deferred_free_entry & entry) {\n", WALK_HEAD + "deferred_free_entry & entry) {\n"
            "    if (!entry.has_event) {\n        return false;\n    }\n", 1),
        "a walk that frees through a lookup": lambda u: u.replace(
            "GGML_SYCL_DEBUG(\"[UNIFIED-CACHE] deferred free skip arena",
            "alloc_metadata tracked{};\n            if (unified_lookup(entry.ptr, &tracked)) {\n"
            "                (void) release_registered_allocation(tracked);\n            }\n"
            "            GGML_SYCL_DEBUG(\"[UNIFIED-CACHE] deferred free skip arena", 1),
        "a walk that skips an unmanaged arena free": lambda u: u.replace(
            "} else if (entry.managed && vram_owns(entry.ptr)) {", "} else if (vram_owns(entry.ptr)) {", 1),
        "a walk that skips a free with neither flag": lambda u: u.replace(
            "GGML_ASSERT(false && \"deferred free with no owner and no zone\");", "(void) 0;", 1),
        "a teardown that frees through a lookup": lambda u: u.replace(
            "    " + TEARDOWN_LOOP + "\n", "    " + TEARDOWN_LOOP + "\n        alloc_metadata tracked{};\n"
            "        if (unified_lookup(entry.ptr, &tracked)) {\n"
            "            (void) release_registered_allocation(tracked);\n        }\n", 1),
        "a teardown that skips a free with neither flag": lambda u: u.replace(
            "GGML_ASSERT(false && \"teardown found a deferred free with no owner and no zone\");", "(void) 0;", 1),
        "a walk whose visit re-arms an eventless free": lambda u: u.replace(WALK_VISIT, WALK_VISIT + (
            "        if (!entry.has_event) {\n            entry.event     = submit_barrier_all();\n"
            "            entry.has_event = true;\n            return false;\n        }\n"), 1),
        "an unmanaged push": lambda u: u[:u.find(BEHIND_ALL_HEAD)] + u[u.find(BEHIND_ALL_HEAD):].replace(
            "    entry.managed = true;\n", "", 1),
        "the arena arm reads event_complete": lambda u: u.replace(
            "!reclaim_event_ready_nonblocking(entry.last_write_event)", "!event_complete(entry.last_write_event)", 1),
        "the readiness query reads status on a profiling run": lambda u: u.replace(READY_GATE, "if (true) {", 1),
        "the managed probe runs on a profiling run": lambda u: u[:u.find(PROBE_BODIES[0])] + u[
            u.find(PROBE_BODIES[0]):].replace(PROBE_GATE, "if (false) {", 1),
        "the zone probe runs on a profiling run": lambda u: u[:u.find(PROBE_BODIES[1])] + u[
            u.find(PROBE_BODIES[1]):].replace(PROBE_GATE, "if (false) {", 1),
        "the host fallback records no write after a realigned lookup": lambda u: u[:u.find(HOST_OWNER)] + u[
            u.find(HOST_OWNER):].replace(HOST_WRITE, "entry.has_write_event    = false;", 1).replace(
            "auto old = entries_.find(cache_key);", "auto old                 = entries_.find(cache_key);", 1),
        "the owner arm's branches swapped": lambda u: u.replace(
            OWNER_IF + "\n            " + OWNER_ARM, "if (!entry.has_write_event) {\n            " + OWNER_ARM, 1),
        "the arena arm's branches swapped": lambda u: u.replace(
            ARENA_QUEUE, "zone_free(arena_zone, ptr);", 1).replace(
            "            } else {\n                zone_free(arena_zone, ptr);\n",
            "            } else {\n                " + ARENA_QUEUE + "\n", 1),
    }


def uh_mutants() -> dict:
    return {
        "an event-less managed overload": lambda h: h.replace(
            MANAGED_DECL, "    void        enqueue_deferred_free(const managed_alloc_ref & handle);\n"
            + MANAGED_DECL, 1),
        "a raw overload declared again": lambda h: h.replace(
            MANAGED_DECL,
            "    void        enqueue_deferred_free(void * ptr, size_t size, const sycl::event & event);\n"
            + MANAGED_DECL, 1),
    }


def benign() -> dict:
    # Edits the contract must accept: a forbid-list that matches a bare name fails a later, unrelated local of it.
    return {
        "a byte count named to_free": lambda u: re.sub(r"\bbytes_erased\b", "to_free", u),
        "a legacy arm that returns after its assert, as its siblings do": lambda u: u.replace(
            "    GGML_ASSERT(false && \"cache entry with no owner and no home\");\n}",
            "    GGML_ASSERT(false && \"cache entry with no owner and no home\");\n    return;\n}", 1),
    }


def self_test(uc: str, uh: str) -> int:
    cases = mutants()
    failed = 0
    # The stripper's positive control: the code after a `/*` inside a `//` comment is code, not a block comment.
    if "x" not in strip_comments("// a /* b\nx\n/* c */"):
        print("self-test FAIL: strip_comments blanks the code after a `/*` inside a `//` comment")
        failed += 1
    for name, edit in benign().items():
        edited = edit(uc)
        if edited == uc:
            print("self-test FAIL: benign case '%s' did not apply" % name)
            failed += 1
            continue
        errors = check(edited, uh)
        if errors:
            print("self-test FAIL: benign case '%s' was rejected: %s" % (name, "; ".join(errors)))
            failed += 1
    for name, mutate in cases.items():
        mutated = mutate(uc)
        if mutated == uc:
            print("self-test FAIL: mutant '%s' did not apply" % name)
            failed += 1
        elif not check(mutated, uh):
            print("self-test FAIL: mutant '%s' was not caught" % name)
            failed += 1
    for name, mutate in uh_mutants().items():
        mutated = mutate(uh)
        if mutated == uh:
            print("self-test FAIL: mutant '%s' did not apply" % name)
            failed += 1
        elif not check(uc, mutated):
            print("self-test FAIL: mutant '%s' was not caught" % name)
            failed += 1
    if failed == 0:
        print("model-reclaim release source contract: self-test PASS (%d mutants, %d benign)" %
              (len(cases) + len(uh_mutants()), len(benign())))
    return failed


def main() -> int:
    uc = UC.read_text()
    uh = UH.read_text()
    if "--self-test" in sys.argv and self_test(uc, uh) != 0:
        return 1
    errors = check(uc, uh)
    for e in errors:
        print("FAIL: " + e)
    if errors:
        return 1
    print("model-reclaim release source contract: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

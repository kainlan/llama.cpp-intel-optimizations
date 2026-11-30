#!/usr/bin/env python3
"""A model-scoped reclaim releases each entry through its owner and returns the room queued when it is called, in
the same call, after waiting each queued free's own event.

Pins, on comment-stripped uc and uh:
  - reclaim_weight_entries releases every erased entry through release_entry_allocation_locked(entry), before the
    erase, and keeps no copied owner test: no to_free, no free_stale_weight_allocs, no stale_weight_alloc;
  - reclaim_weight_entries calls wait_then_release_queued_frees() once, after that release and after its last
    direct_stage_mutex_ block, with no release or enqueue between that call and its one return;
  - the only callers are reclaim_weight_entries and the two cache teardowns that wait first;
  - every push into deferred_frees_ stamps the free's sequence first;
  - the function copies (sequence, event) under deferred_frees_mutex_, waits nothing inside that scope and takes no
    free out of deferred_frees_ before its release; it waits each copy with no cache lock held, reads no event
    status, and, under rw_mutex_ and deferred_frees_mutex_, releases through the walk's own body only a free whose
    sequence is in the copy, whose wait returned and whose event is the one waited on. The walk releases through the
    same body.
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
COPIED_OWNER_TEST = ("to_free", "free_stale_weight_allocs", "stale_weight_alloc")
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
RELEASE_TEST = ("found == snapshot.end()", "found->sequence != entry.sequence", "!found->waited",
                "!(entry.event == found->event)")
TAKE_OUT = (r"\bdeferred_frees_\s*(\.\s*(erase|clear|swap|pop_back|resize|assign)\b|=[^=])"
            r"|\b(swap|move|make_move_iterator)\s*\([^;]*\bdeferred_frees_\b"
            r"|\bvector_compact_visit\s*\(\s*deferred_frees_\b|std::move\(\s*entry\b")
CACHE_LOCK = r"\b(unique_lock|shared_lock|lock_guard|scoped_lock)\b|\block\s*\("
SNAPSHOT_END = "            snapshot.push_back(w);\n        }\n"


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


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
    for name in COPIED_OWNER_TEST:
        if re.search(r"\b%s\b" % name, reclaim):
            errors.append("reclaim_weight_entries keeps a copied owner test: %s" % name)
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
    check_release(uc, errors)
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
        "a re-armed free released on the old wait": lambda u: u.replace(
            " ||\n            !(entry.event == found->event)", "", 1),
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
        "a guarded owner release": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, "if (!entry.direct_alloc_owner.valid()) " + OWNER_RELEASE), 1),
        "an owner release in its own block": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE,
            "if (!entry.direct_alloc_owner.valid()) {\n                " + OWNER_RELEASE + "\n            }"), 1),
        "an owner release under a braceless guard": lambda u: u.replace(OWNER_LINE, OWNER_LINE.replace(
            OWNER_RELEASE, "if (!entry.direct_alloc_owner.valid())\n                " + OWNER_RELEASE), 1),
    }


def self_test(uc: str, uh: str) -> int:
    cases = mutants()
    failed = 0
    for name, mutate in cases.items():
        mutated = mutate(uc)
        if mutated == uc:
            print("self-test FAIL: mutant '%s' did not apply" % name)
            failed += 1
        elif not check(mutated, uh):
            print("self-test FAIL: mutant '%s' was not caught" % name)
            failed += 1
    if failed == 0:
        print("model-reclaim release source contract: self-test PASS (%d mutants)" % len(cases))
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

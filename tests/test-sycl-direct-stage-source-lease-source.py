#!/usr/bin/env python3
"""Source contract: a direct-stage fill whose source is a cache entry holds that
entry's lease until the fill's event.

The fill's source is read by a copy that runs after the call returns, so a cache
reclaim that frees the source early would corrupt the copy. Each caller whose source
is a cache entry therefore builds an owner handoff for that source and retains it to
the stage result's event.

WHAT IT CHECKS, in comment-stripped ggml-sycl.cpp and expert-prefetch.cpp:
  * Every direct-stage call expression (direct_stage_weight / _expert / _expert_tensor,
    as a method or as the unified_cache_ free function) is listed in CALLS below, keyed
    by its enclosing function and its ordinal within that function, with its source
    class. A call the table does not list, or a listed call that is gone, fails: a new
    caller has to be classified here on purpose.
  * The three calls whose source is a cache entry sit between a handoff built over the
    exact handle the kernel reads, the destination installed on it, and the retain that
    binds the handoff to the very stage result of that call (not to a default result).
  * The retain helper's first statement binds handoff.owners to result.event.
  * The prefetcher keeps its source owner with the request's event, keeps the request in
    inflight_, and collects it only once its event is complete.

LIMIT.  This reads text, not control flow. An early `continue` or `return` before a
retain, or a retain moved into a catch block, still matches the pinned lines.
Device tests own that; this contract only keeps the pinned pieces in place.

`--self-test` builds mutants of the real source in memory and requires each to fail
at its named check, and the unmutated source to pass.

GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE names a ggml-sycl.cpp to check instead of
the repository's (a mutated scratch copy). It is printed whenever it is set.
"""
import os
import re
import sys
from pathlib import Path

from sycl_gate import body, finish, gate, norm, ordered, strip_comments

ROOT = Path(__file__).resolve().parents[1]
OVERRIDE_ENV = "GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE"
REPO_BACKEND = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
PREFETCH_PATH = ROOT / "ggml/src/ggml-sycl/expert-prefetch.cpp"

CACHE = "cache entry, handoff required"
TEST_BYTES = "test fixture host bytes, no cache source"
MODEL = "model-buffer data (tensor->data), outside cache reclaim"
HOST = "host tensor data (ggml_sycl_host_data(src0) slice), outside cache reclaim"
PRELOAD = "ggml_sycl_preload_model_weights"
PHASE = "ggml_sycl_materialize_moe_tensor_phase_layout"
INIT = "moe_hybrid_init_once"
PLANNED = "ggml_sycl_materialize_planned_expert_layout"

# (enclosing function, ordinal within it) -> source class. The dense preload calls take
# src_ptr, which starts as tensor->data; the one branch that could replace it asks
# ggml_sycl_get_cached_tensor_ptr_for, whose only producer (get_cached_tensor_ptr)
# always returns nullptr, so src_ptr stays tensor->data.
CALLS = {
    (PLANNED, 1): CACHE,
    (INIT, 1): CACHE,
    (INIT, 2): CACHE,
    ("stage_per_expert", 1): TEST_BYTES,
    ("stage_bulk", 1): TEST_BYTES,
    ("test_expert_direct_stage_outside_a_load_copies_through_staging", 1): TEST_BYTES,
    ("test_stage_soa_expert_handle", 1): TEST_BYTES,
    (PRELOAD, 1): MODEL,
    (PRELOAD, 2): MODEL,
    (PRELOAD, 3): MODEL,
    (PRELOAD, 4): MODEL,
    (PRELOAD, 5): MODEL,
    (PRELOAD, 6): MODEL,
    (PRELOAD, 7): MODEL,
    (PRELOAD, 8): MODEL,
    ("ggml_sycl_update_moe_ptr_table", 1): HOST,
    (PHASE, 1): MODEL,
    (PHASE, 2): MODEL,
}

CALL_RE = re.compile(r"(?:->|\.|::)(?:unified_cache_)?direct_stage_(?:expert_tensor|expert|weight)\(|"
                     r"(?<![\w:>.])unified_cache_direct_stage_(?:expert_tensor|expert|weight)\(")
HANDOFF = "ggml_sycl_direct_stage_owner_handoff handoff("
RETAIN_CALL = "ggml_sycl_retain_direct_stage_owners("
HELPER = "static void ggml_sycl_retain_direct_stage_owners("

STAGE_RESULT_RETAIN = "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
# (enclosing function, ordinal of its handoff) -> (constructor argument, retain call).
SITES = {
    (PLANNED, 1): ("stage_from_soa ? source_layout_handle : source.handle",
                   "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"),
    (INIT, 1): ("d2h_staging", STAGE_RESULT_RETAIN),
    (INIT, 2): ("d2h_staging", STAGE_RESULT_RETAIN),
}
SET_DESTINATION = "handoff.set_destination(storage_handle);"

HELPER_BODY_START = norm(
    "{ if (result.ok && result.ptr) { try { ggml_sycl::retain_handles_until_event_transactional("
    "handoff.owners, result.event, handoff.publish_ticket);")
GC_BODY_PINS = (
    norm("complete = it->second.event.get_info<sycl::info::event::command_execution_status>() == "
         "sycl::info::event_command_status::complete;"),
    "if (!complete) { ++it; continue; }",
    "it = inflight_.erase(it);",
)


def blank_directives(text: str) -> str:
    """`text` without preprocessor lines, so an #if between a function's signature and its brace does not hide the name."""
    return re.sub(r"(?m)^[ \t]*#.*$", "", text)


def scan(text: str, pattern) -> list:
    """(offset, enclosing function, ordinal within that function) of each `pattern` match in comment-stripped `text`.

    The enclosing function is the innermost open brace whose header is a function definition (not a control statement,
    lambda, namespace or type), and the ordinal counts matches inside it, so a line shift does not change a key."""
    matches = {m.start() for m in pattern.finditer(text)}
    found, stack, seen = [], [], {}
    last = at = 0
    while at < len(text):
        if at in matches:
            fn = enclosing_function(stack)
            seen[fn] = seen.get(fn, 0) + 1
            found.append((at, fn, seen[fn]))
        ch = text[at]
        if ch in "\"'":
            end = at + 1
            while end < len(text) and text[end] != ch:
                end += 2 if text[end] == "\\" else 1
            at = end + 1
            continue
        if ch == "{":
            stack.append(re.sub(r"\s+", " ", blank_directives(text[last:at])).strip())
            last = at + 1
        elif ch == "}":
            if stack:
                stack.pop()
            last = at + 1
        elif ch == ";":
            last = at + 1
        at += 1
    return found


def enclosing_function(stack: list) -> str:
    for header in reversed(stack):
        h = re.sub(r"^(?:else\s+)", "", header)
        if re.match(r"(?:if|for|while|switch|catch|do|try|else)\b", h) or "(" not in h:
            continue
        if re.search(r"\]\s*(?:\(|$)", h.split("(")[0]) or re.search(r"=\s*\[[^\]]*\]\s*\(", h):
            continue
        if re.match(r"(?:namespace|extern|struct|class|enum|union)\b", h):
            continue
        name = re.search(r"([A-Za-z_~][\w:]*)\s*\(", h)
        if name:
            return name.group(1)
    return "?"


def evaluate(backend_raw: str, prefetch_raw: str) -> list:
    """[(check name, failure text or None)] for this ggml-sycl.cpp and expert-prefetch.cpp text."""
    backend = strip_comments(backend_raw)
    prefetch = strip_comments(prefetch_raw)
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, None))
        except AssertionError as error:
            results.append((name, str(error) or "assertion failed"))

    def table():
        listed = {(fn, n) for _, fn, n in scan(backend, CALL_RE)}
        extra = sorted(listed - set(CALLS))
        gone = sorted(set(CALLS) - listed)
        assert not extra and not gone, "unlisted direct-stage calls %s; listed calls that are gone %s" % (extra, gone)

    check("every direct-stage call is in the source-class table", table)

    handoffs = {(fn, n): at for at, fn, n in scan(backend, re.compile(re.escape(HANDOFF)))}

    def sites():
        assert set(handoffs) == set(SITES), "handoff sites %s, expected %s" % (sorted(handoffs), sorted(SITES))

    check("three direct-stage call sites build a source handoff", sites)

    for key, (argument, retain) in sorted(SITES.items()):
        def site(key=key, argument=argument, retain=retain):
            assert key in handoffs, "no handoff in %s" % (key,)
            window = norm(backend[handoffs[key]:handoffs[key] + 4000])
            construct = norm("%shandoff(%s);" % ("ggml_sycl_direct_stage_owner_handoff ", argument))
            first_retain = window.find(RETAIN_CALL)
            assert window.startswith(construct), "handoff does not hold %r" % argument
            assert first_retain >= 0 and window[first_retain:].startswith(norm(retain)), \
                "the first retain after the handoff is not %r" % retain
            assert ordered(window[:first_retain + len(norm(retain))], construct, "direct_stage_expert(",
                           norm(SET_DESTINATION), norm(retain)), \
                "the handoff, the stage call, its destination and its retain are not in that order"

        check("handoff in %s #%d holds its source and retains to the stage result" % key, site)

    def helper():
        text = body(backend, HELPER)
        assert text, "retain helper is gone"
        assert norm(text).startswith(HELPER_BODY_START), \
            "the helper's first statement does not retain handoff.owners to result.event"

    check("the retain helper binds the handoff to the stage result's event", helper)

    def prefetch_owner():
        text = norm(prefetch)
        assert ordered(text, "req.event = sr.event;", "req.source_owner = std::move(info.source_owner);"), \
            "the request does not take the stage event and the source owner"

    check("prefetch keeps its source owner with its event", prefetch_owner)

    def prefetch_inflight():
        assert ordered(norm(prefetch), "req.event = sr.event;",
                       "inflight_.emplace(key, std::move(req));"), "the request is not kept in inflight_"

    check("prefetch keeps the request in inflight_", prefetch_inflight)

    def prefetch_gc():
        text = body(prefetch, "void ExpertPrefetcher::gc_completed() {")
        assert text, "gc_completed is gone"
        assert ordered(norm(text), *GC_BODY_PINS), \
            "gc_completed does not erase a request only after its event is complete"

    check("prefetch collects a request only once its event is complete", prefetch_gc)
    return results


def replace_nth(text: str, old: str, new: str, nth: int = 1) -> str:
    at = -1
    for _ in range(nth):
        at = text.find(old, at + 1)
        assert at >= 0, "mutant precondition: occurrence %d of %r is missing" % (nth, old)
    return text[:at] + new + text[at + len(old):]


SITE_PLANNED = "handoff in %s #%d holds its source and retains to the stage result" % (PLANNED, 1)
SITE_INIT1 = "handoff in %s #%d holds its source and retains to the stage result" % (INIT, 1)
SITE_INIT2 = "handoff in %s #%d holds its source and retains to the stage result" % (INIT, 2)
RETAIN_1 = "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"
HELPER_OPEN = "sycl::queue & queue) {\n    if (result.ok && result.ptr) {"
GC_GUARD = "        if (!complete) {\n            ++it;\n            continue;\n        }"
PREFETCH_OWNER = "req.source_owner      = std::move(info.source_owner);"

# name, (backend edit or None, prefetch edit or None), the one check it must fail
MUTANTS = [
    ("retain commented out", (lambda t: replace_nth(t, RETAIN_1, "// " + RETAIN_1), None), SITE_PLANNED),
    ("retain deleted", (lambda t: replace_nth(t, RETAIN_1, ""), None), SITE_PLANNED),
    ("handoff over an empty handle",
     (lambda t: replace_nth(t, "handoff(stage_from_soa ? source_layout_handle : source.handle)",
                            "handoff(ggml_sycl::mem_handle{})"), None), SITE_PLANNED),
    ("handoff over the AOS handle only",
     (lambda t: replace_nth(t, "handoff(stage_from_soa ? source_layout_handle : source.handle)",
                            "handoff(source.handle)"), None), SITE_PLANNED),
    ("retain bound to a default result",
     (lambda t: replace_nth(t, STAGE_RESULT_RETAIN,
                            "ggml_sycl_retain_direct_stage_owners(handoff, ggml_sycl::direct_stage_result{}, "
                            "*phase2_bcs);", 2), None), SITE_INIT2),
    ("destination not installed on the handoff",
     (lambda t: replace_nth(t, SET_DESTINATION, "", 2), None), SITE_INIT1),
    ("a new direct-stage caller with no table row",
     (lambda t: t + "\nstatic void injected_caller(ggml_sycl::unified_cache * cache) {\n"
                    "    cache->direct_stage_expert(key, ptr, 1, 1, GGML_LAYOUT_AOS, nullptr, nullptr, q, &h);\n}\n",
      None), "every direct-stage call is in the source-class table"),
    ("return first in the retain helper",
     (lambda t: replace_nth(t, HELPER_OPEN, "sycl::queue & queue) {\n    return;\n    if (result.ok && result.ptr) {"),
      None), "the retain helper binds the handoff to the stage result's event"),
    ("prefetch request dropped instead of kept",
     (None, lambda t: replace_nth(t, "inflight_.emplace(key, std::move(req));", "(void) req;")),
     "prefetch keeps the request in inflight_"),
    ("prefetch collects before the event completes",
     (None, lambda t: replace_nth(t, GC_GUARD, "")),
     "prefetch collects a request only once its event is complete"),
    ("prefetch drops its source owner",
     (None, lambda t: replace_nth(t, PREFETCH_OWNER, "")),
     "prefetch keeps its source owner with its event"),
]


def self_test(backend_raw: str, prefetch_raw: str) -> int:
    failed = 0
    base = [name for name, why in evaluate(backend_raw, prefetch_raw) if why]
    print("unmutated source: %s" % ("PASS" if not base else "FAIL " + "; ".join(base)))
    failed += bool(base)
    for name, (edit_backend, edit_prefetch), expected in MUTANTS:
        results = evaluate(edit_backend(backend_raw) if edit_backend else backend_raw,
                           edit_prefetch(prefetch_raw) if edit_prefetch else prefetch_raw)
        broke = {check for check, why in results if why}
        ok = broke == {expected}
        failed += not ok
        print("mutant %-48s %s" % (name, "rejected at '%s'" % expected if ok else
                                   "NOT REJECTED CLEANLY: failed %s, wanted only '%s'" % (sorted(broke), expected)))
    total = len(MUTANTS) + 1
    print("%d/%d self-test cases as required" % (total - failed, total))
    return 1 if failed else 0


def main() -> None:
    override = os.environ.get(OVERRIDE_ENV)
    if override:
        print("%s is set: checking %s instead of the repository's ggml-sycl.cpp%s" %
              (OVERRIDE_ENV, override, " (--self-test ignores it)" if "--self-test" in sys.argv else ""))
    prefetch_raw = PREFETCH_PATH.read_text(encoding="utf-8")
    if "--self-test" in sys.argv:
        sys.exit(self_test(REPO_BACKEND.read_text(encoding="utf-8"), prefetch_raw))
    backend_raw = Path(override or REPO_BACKEND).read_text(encoding="utf-8")
    for name, why in evaluate(backend_raw, prefetch_raw):
        with gate(name):
            assert why is None, why
    finish("direct-stage source lease contract: PASS", min_checks=9)


if __name__ == "__main__":
    main()

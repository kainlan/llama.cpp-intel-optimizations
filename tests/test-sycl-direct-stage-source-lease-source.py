#!/usr/bin/env python3
"""Source contract: a direct-stage fill whose source is a cache entry holds that
entry's lease until the fill's event.

The fill's source is read by a copy that runs after the call returns, so a cache
reclaim that frees the source early would corrupt the copy. Each caller whose source
is a cache entry therefore builds an owner handoff over that source and retains it to
the stage result's event.

WHAT IT CHECKS, in the comment-stripped production sources directly under
ggml/src/ggml-sycl/ (tests/ is not read):
  * Every mention of direct_stage_weight / _expert / _expert_tensor, with or without the
    unified_cache_ prefix and however it is spelled around (a call, a space before the
    paren, a function or member pointer), is listed in CALLS, keyed by file, enclosing
    function and ordinal within that function. Definitions, declarations and the
    forwarding wrappers have their own rows. An unlisted mention, or a listed one that
    is gone, fails, so a new caller has to be classified here on purpose.
  * Each listed call passes the source expression its row names, so a caller that starts
    reading another pointer is seen, not only one that appears.
  * Each of the three calls whose source is a cache entry is pinned as one block: the
    handoff built over the handle the kernel reads, the stage call and its out-handle, the
    destination installed on the handoff, and the retain over that very stage result.
  * The handoff struct and the retain helper are pinned whole, and
    get_cached_tensor_ptr is pinned to return nullptr only (the dense preload rows rest
    on that: their source cannot be a cache entry).
  * The prefetcher's request block, from the stage call through the emplace into
    inflight_, and the whole of gc_completed are pinned.

LIMITS.  This reads text, not control flow: an early `continue` or `return` ahead of a
retain, or a retain moved elsewhere in a path the block does not cover, needs a device
test. It also cannot see a call spelled by token pasting (`direct_stage_##kind`), which
no identifier match finds.

`--self-test` builds mutants of the real sources in memory and requires each to fail at
its named checks (and the separator case to still pass), and the unmutated sources to
pass.

GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE names a ggml-sycl.cpp to check instead of the
repository's, and GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_DIR a directory to read every
other backend source from (a mutated scratch copy). Each is printed whenever it is set.
"""
import functools
import os
import re
import sys
from pathlib import Path

from sycl_gate import body, finish, gate, norm, strip_comments

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ENV = "GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE"
DIR_ENV = "GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_DIR"
BACKEND_DIR = ROOT / "ggml/src/ggml-sycl"
GS = "ggml-sycl.cpp"
UC = "unified-cache.cpp"
UH = "unified-cache.hpp"
PF = "expert-prefetch.cpp"

CACHE = "cache entry, handoff required"
TEST_BYTES = "test fixture host bytes, no cache source"
TEST_PINNED = "test fixture pinned host expert allocation held by a local handle and waited, no cache source"
MODEL = "model-buffer data, outside cache reclaim"
HOST = "host tensor data slice (ggml_sycl_host_data(src0)), outside cache reclaim"
LEASED = "leased through prefetch_request::source_owner to the request's event"
DEFINITION = "definition or declaration of the direct-stage API"
FORWARD = "forwarding wrapper: passes its caller's source through"
PRELOAD = "ggml_sycl_preload_model_weights"
PHASE = "ggml_sycl_materialize_moe_tensor_phase_layout"
INIT = "moe_hybrid_init_once"
PLANNED = "ggml_sycl_materialize_planned_expert_layout"
LOAN = "test_expert_direct_stage_outside_a_load_copies_through_staging"


def _definition(file, name):
    return {(file, "definition " + name, 1): (DEFINITION, None)}


# (file, enclosing function, ordinal within it) -> (source class, source-argument expression).
# The dense preload rows pass src_ptr, which starts as tensor->data; the one branch that could
# replace it asks ggml_sycl_get_cached_tensor_ptr_for, whose only producer (get_cached_tensor_ptr)
# is pinned below to return nullptr, so src_ptr stays tensor->data.
CALLS = {
    (GS, PLANNED, 1): (CACHE, "stage_src_ptr"),
    (GS, INIT, 1): (CACHE, "upload_src"),
    (GS, INIT, 2): (CACHE, "upload_src"),
    (GS, "stage_per_expert", 1): (TEST_BYTES, "bytes[i].data()"),
    (GS, "stage_bulk", 1): (TEST_BYTES, "source.data()"),
    (GS, LOAN, 1): (TEST_PINNED, "host"),
    (GS, "test_stage_soa_expert_handle", 1): (TEST_BYTES, "data"),
    (GS, PRELOAD, 1): (MODEL, "tensor->data"),
    (GS, PRELOAD, 2): (MODEL, "expert_aos"),
    (GS, PRELOAD, 3): (MODEL, "expert_aos"),
    (GS, PRELOAD, 4): (MODEL, "src_ptr"),
    (GS, PRELOAD, 5): (MODEL, "src_ptr"),
    (GS, PRELOAD, 6): (MODEL, "src_ptr"),
    (GS, PRELOAD, 7): (MODEL, "expert_aos"),
    (GS, PRELOAD, 8): (MODEL, "expert_aos"),
    (GS, "ggml_sycl_update_moe_ptr_table", 1): (HOST, "req.src_ptr"),
    (GS, PHASE, 1): (MODEL, "src0->data"),
    (GS, PHASE, 2): (MODEL, "chunk_src"),
    ("binbcast.cpp", "ggml_sycl_op_bin_bcast", 1): (MODEL, "source_ptr"),
    (PF, "ExpertPrefetcher::hint_locked", 1): (LEASED, "info.src_ptr"),
    (UC, "unified_cache_direct_stage_weight", 1): (FORWARD, "src"),
    (UC, "unified_cache_direct_stage_expert", 1): (FORWARD, "src"),
    (UC, "unified_cache_direct_stage_expert_tensor", 1): (FORWARD, "src"),
}
for _file in (UC, UH):
    for _name in ("direct_stage_weight", "direct_stage_expert", "direct_stage_expert_tensor",
                  "unified_cache_direct_stage_weight", "unified_cache_direct_stage_expert",
                  "unified_cache_direct_stage_expert_tensor"):
        CALLS.update({k: v for k, v in _definition(_file, _name).items()})

IDENT = re.compile(r"(?<![\w])((?:unified_cache_)?direct_stage_(?:expert_tensor|expert|weight))\b")
# One pass over the code: string and character literals whole, numeric literals whole (so a digit
# separator is not read as a quote), braces, semicolons, and the identifier itself.
TOKEN = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|"
                   r"(?<![\w'])(?:0[xX][0-9a-fA-F']+|\d[\d']*)|[{};]|" + IDENT.pattern +
                   r"|(ggml_sycl_direct_stage_owner_handoff handoff\()")
CONTROL = re.compile(r"(?:if|for|while|switch|catch|do|try|else)\b")
TYPE_HEADER = re.compile(r"(?:namespace|extern|struct|class|enum|union)\b")

RETAIN_CALL = "ggml_sycl_retain_direct_stage_owners("
HANDOFF_STRUCT = "struct ggml_sycl_direct_stage_owner_handoff {"
HELPER = "static void ggml_sycl_retain_direct_stage_owners("
CACHED_PTR = "void * get_cached_tensor_ptr(const char * tensor_name, "
GC = "void ExpertPrefetcher::gc_completed() {"
SITES = ((PLANNED, 1, "SITE_PLANNED_BLOCK"), (INIT, 1, "SITE_INIT1_BLOCK"), (INIT, 2, "SITE_INIT2_BLOCK"))

# Each block is the comment-stripped, whitespace-normalised text of the production code.
SITE_PLANNED_BLOCK = (
    "ggml_sycl_direct_stage_owner_handoff handoff(stage_from_soa ? source_layout_handle : "
    "source.handle); storage_handle = ggml_sycl::mem_handle{}; ggml_sycl::direct_stage_result "
    "result{}; try { result = cache->direct_stage_expert(key, stage_src_ptr, stage_src_size, "
    "dst_bytes, layout, fill_fn, stage_fill_ctx, q, &storage_handle); "
    "handoff.set_destination(storage_handle); } catch (...) { "
    "ggml_sycl_drain_direct_stage_queue(*q); throw; } "
    "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"
)

SITE_INIT1_BLOCK = (
    "ggml_sycl_direct_stage_owner_handoff handoff(d2h_staging); ggml_sycl::mem_handle "
    "storage_handle; ggml_sycl::direct_stage_result stage_result{}; try { stage_result = "
    "budget.cache->direct_stage_expert(key, upload_src, info.bytes, dst_bytes, GGML_LAYOUT_SOA, "
    "ggml_sycl_fill_reordered_host, &reorder_ctx, phase2_bcs, &storage_handle); "
    "handoff.set_destination(storage_handle); } catch (const std::exception & e) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert EXCEPTION: %s\\n\", e.what()); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } catch (...) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert UNKNOWN EXCEPTION\\n\"); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } "
    "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
)

SITE_INIT2_BLOCK = (
    "ggml_sycl_direct_stage_owner_handoff handoff(d2h_staging); ggml_sycl::mem_handle "
    "storage_handle; ggml_sycl::direct_stage_result stage_result{}; try { stage_result = "
    "budget.cache->direct_stage_expert(key, upload_src, info.bytes, dst_bytes, GGML_LAYOUT_SOA, "
    "ggml_sycl_fill_reordered_host, &reorder_ctx, phase2_bcs, &storage_handle); "
    "handoff.set_destination(storage_handle); } catch (const std::exception & e) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert EXCEPTION: %s\\n\", e.what()); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } catch (...) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert UNKNOWN EXCEPTION\\n\"); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } "
    "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
)

HANDOFF_STRUCT_BODY = (
    "{ ggml_sycl::retained_handle_publish_ticket publish_ticket = "
    "ggml_sycl::begin_retained_handle_publish(); std::vector<ggml_sycl::mem_handle> owners; "
    "explicit ggml_sycl_direct_stage_owner_handoff(const ggml_sycl::mem_handle & source) { "
    "owners.reserve(2); owners.push_back(source); owners.emplace_back(); } void "
    "set_destination(const ggml_sycl::mem_handle & destination) { owners[1] = destination; } }"
)

RETAIN_HELPER_BODY = (
    "{ if (result.ok && result.ptr) { try { "
    "ggml_sycl::retain_handles_until_event_transactional(handoff.owners, result.event, "
    "handoff.publish_ticket); return; } catch (...) { ggml_sycl_drain_direct_stage_queue(queue); "
    "return; } } ggml_sycl_drain_direct_stage_queue(queue); }"
)

PREFETCH_REQUEST_BLOCK = (
    "direct_stage_result sr; mem_handle destination_owner; try { sr = "
    "cache->direct_stage_expert(info.cache_key, info.src_ptr, info.src_size, info.dst_size, "
    "info.layout, fill_reordered_host, &rctx, bcs_q, &destination_owner, info.deps); } catch "
    "(...) { try { bcs_q->wait_and_throw(); } catch (...) {} return false; } if (!sr.ok || "
    "!sr.ptr || !destination_owner.valid()) { try { sr.event.wait_and_throw(); } catch (...) {} "
    "return false; } prefetch_request req; req.key = key; req.event = sr.event; req.device_ptr = "
    "sr.ptr; req.source_owner = std::move(info.source_owner); req.destination_owner = "
    "std::move(destination_owner); req.cache_key = info.cache_key; req.layout = info.layout; "
    "req.size = info.dst_size; req.layer_id = info.layer_id; req.expert_id = info.expert_id; try "
    "{ inflight_.emplace(key, std::move(req)); } catch (...) { try { sr.event.wait_and_throw(); } "
    "catch (...) {} return false; }"
)

GC_COMPLETED_BODY = (
    "{ auto it = inflight_.begin(); while (it != inflight_.end()) { bool complete = false; try { "
    "complete = it->second.event.get_info<sycl::info::event::command_execution_status>() == "
    "sycl::info::event_command_status::complete; } catch (...) { ++it; continue; } if (!complete) "
    "{ ++it; continue; } try { it->second.event.wait_and_throw(); ++completed_count_; } catch "
    "(...) { } it = inflight_.erase(it); } }"
)


def last_group_name(header: str):
    """The identifier right before the header's last top-level parenthesised group (the function's name)."""
    depth, groups, start = 0, [], 0
    for at, ch in enumerate(header):
        if ch == "(":
            if depth == 0:
                start = at
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                groups.append(start)
    for start in reversed(groups):
        name = re.search(r"([A-Za-z_~][\w:]*)\s*$", header[:start])
        if name:
            return name.group(1), header[:start][:name.start()]
    return None, ""


def enclosing_function(stack: list) -> str:
    for header in reversed(stack):
        h = re.sub(r"^else\s+", "", header)
        if CONTROL.match(h) or TYPE_HEADER.match(h) or "(" not in h:
            continue
        name, before = last_group_name(h)
        if name is None or before.rstrip().endswith("]") or re.search(r"=\s*\[[^\]]*\]\s*$", before):
            continue  # a lambda
        return name
    return "?"


@functools.lru_cache(maxsize=64)
def prepared(raw: str):
    """(comment-stripped text, [(offset, enclosing function, ordinal, identifier)], {(function, ordinal): offset of
    each owner handoff declaration}) of one source file."""
    text = strip_comments(raw)
    found, handoffs, stack, seen, last = [], {}, [], {}, 0
    for m in TOKEN.finditer(text):
        tok = m.group(0)
        if tok == "{":
            stack.append(re.sub(r"\s+", " ", re.sub(r"(?m)^[ \t]*#.*$", "", text[last:m.start()])).strip())
            last = m.end()
        elif tok == "}":
            if stack:
                stack.pop()
            last = m.end()
        elif tok == ";":
            last = m.end()
        elif m.group(1):
            if re.search(r"\bdirect_stage_result\s+(?:\w+::)*$", text[last:m.start()]):
                fn = "definition " + m.group(1)
            else:
                fn = enclosing_function(stack)
            seen[fn] = seen.get(fn, 0) + 1
            found.append((m.start(), fn, seen[fn], m.group(1)))
        elif m.group(2):
            fn = enclosing_function(stack)
            seen[("handoff", fn)] = seen.get(("handoff", fn), 0) + 1
            handoffs[(fn, seen[("handoff", fn)])] = m.start()
    return text, found, handoffs


def source_argument(text: str, at: int, ident: str) -> str:
    """The normalised source argument of the call whose identifier starts at `at` (the second argument of a
    direct-stage member, the third of the unified_cache_ free function that takes a device first)."""
    open_at = re.compile(r"\s*\(").match(text, at + len(ident)).end() - 1
    depth, current, parts, at = 0, [], [], open_at
    while at < len(text):
        ch = text[at]
        if ch in "\"'":
            end = at + 1
            while text[end] != ch:
                end += 2 if text[end] == "\\" else 1
            current.append(text[at:end + 1])
            at = end + 1
            continue
        depth += ch in "([{"
        depth -= ch in ")]}"
        if depth == 0:
            break
        if ch == "," and depth == 1:
            parts.append("".join(current))
            current = []
        elif at > open_at:
            current.append(ch)
        at += 1
    parts.append("".join(current))
    return norm(parts[2 if ident.startswith("unified_cache_") else 1]).strip()


def evaluate(files: dict) -> list:
    """[(check name, failure text or None)] for these raw sources, a {file name: text} of the backend directory."""
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, None))
        except (AssertionError, AttributeError, ValueError, IndexError) as error:
            results.append((name, "%s: %s" % (type(error).__name__, error) if not isinstance(
                error, AssertionError) else (str(error) or "assertion failed")))

    scans = {name: prepared(raw) for name, raw in files.items() if IDENT.search(raw)}
    mentions = {(name, fn, n): (text, at, ident)
                for name, (text, found, _) in scans.items() for at, fn, n, ident in found}

    def table():
        extra, gone = sorted(set(mentions) - set(CALLS)), sorted(set(CALLS) - set(mentions))
        assert not extra and not gone, "unlisted direct-stage mentions %s; listed mentions that are gone %s" % (
            extra, gone)

    check("every direct-stage mention is in the source-class table", table)

    def sources():
        wrong = []
        for key, (cls, expected) in sorted(CALLS.items()):
            if expected is None or key not in mentions:
                continue
            text, at, ident = mentions[key]
            try:
                actual = source_argument(text, at, ident)
            except (AttributeError, IndexError, ValueError):
                actual = "<not a call>"
            if actual != expected:
                wrong.append("%s passes %r, row says %r" % (key, actual, expected))
        assert not wrong, "; ".join(wrong)

    check("every direct-stage call passes the source expression its row names", sources)

    gs_text, _, handoffs = prepared(files.get(GS, ""))

    def sites():
        assert set(handoffs) == {(fn, n) for fn, n, _ in SITES}, "handoff sites %s" % sorted(handoffs)

    check("three direct-stage call sites build a source handoff", sites)

    for fn, ordinal, pin in SITES:
        def site(fn=fn, ordinal=ordinal, pin=pin):
            assert (fn, ordinal) in handoffs, "no handoff in %s #%d" % (fn, ordinal)
            window = norm(gs_text[handoffs[(fn, ordinal)]:handoffs[(fn, ordinal)] + 6000])
            cut = window.find(RETAIN_CALL)
            assert cut >= 0, "no retain follows the handoff"
            block = window[:window.index(";", cut) + 1]
            assert block == globals()[pin], "the site block changed:\n  now   %s\n  wants %s" % (block, globals()[pin])

        check("handoff in %s #%d is pinned from its constructor to its retain" % (fn, ordinal), site)

    def pinned(text, signature, expected, what):
        def run():
            got = norm(body(text, signature))
            assert got == expected, "%s changed:\n  now   %s\n  wants %s" % (what, got, expected)
        return run

    check("the handoff struct is pinned whole", pinned(gs_text, HANDOFF_STRUCT, HANDOFF_STRUCT_BODY, "the struct"))
    check("the retain helper is pinned whole", pinned(gs_text, HELPER, RETAIN_HELPER_BODY, "the helper"))

    def cached_ptr():
        text = norm(body(gs_text, CACHED_PTR))
        assert text, "get_cached_tensor_ptr is gone"
        returns = re.findall(r"return[^;]*;", text)
        assert returns and all(r == "return nullptr;" for r in returns), "it returns %s" % returns

    check("get_cached_tensor_ptr returns nullptr only", cached_ptr)

    pf_text = prepared(files.get(PF, ""))[0]

    def request():
        text = norm(pf_text)
        start = text.find(PREFETCH_REQUEST_BLOCK[:60])
        assert start >= 0 and text[start:start + len(PREFETCH_REQUEST_BLOCK)] == PREFETCH_REQUEST_BLOCK, \
            "the prefetch request block changed"

    check("the prefetch request block is pinned from the stage call to the inflight_ emplace", request)
    check("gc_completed is pinned whole", pinned(pf_text, GC, GC_COMPLETED_BODY, "gc_completed"))
    return results


def load_backend() -> dict:
    """{file name: text} of every production .cpp/.hpp directly under the backend directory."""
    directory = Path(os.environ.get(DIR_ENV) or BACKEND_DIR)
    files = {p.name: p.read_text(encoding="utf-8", errors="replace")
             for p in sorted(directory.iterdir()) if p.suffix in (".cpp", ".hpp") and p.is_file()}
    if os.environ.get(SOURCE_ENV):
        files[GS] = Path(os.environ[SOURCE_ENV]).read_text(encoding="utf-8")
    return files


def replace_nth(text: str, old: str, new: str, nth: int = 1) -> str:
    at = -1
    for _ in range(nth):
        at = text.find(old, at + 1)
        assert at >= 0, "stale mutant: occurrence %d of %r is gone" % (nth, old)
    return text[:at] + new + text[at + len(old):]


def replace_in(text: str, signature: str, old: str, new: str, nth: int = 1) -> str:
    """`old` replaced inside the text that follows `signature`."""
    start = text.find(signature)
    assert start >= 0, "stale mutant: %r is gone" % signature
    return text[:start] + replace_nth(text[start:], old, new, nth)


def inject(name: str, source: str):
    """A function `name` appended to a file, to stand for a new direct-stage caller."""
    return lambda t: t + "\nstatic void %s(ggml_sycl::unified_cache * cache) {\n    %s\n}\n" % (name, source)


TABLE = "every direct-stage mention is in the source-class table"
SOURCES = "every direct-stage call passes the source expression its row names"
BLOCK_PLANNED = "handoff in %s #1 is pinned from its constructor to its retain" % PLANNED
BLOCK_INIT1 = "handoff in %s #1 is pinned from its constructor to its retain" % INIT
BLOCK_INIT2 = "handoff in %s #2 is pinned from its constructor to its retain" % INIT
STRUCT = "the handoff struct is pinned whole"
HELPER_CHECK = "the retain helper is pinned whole"
CACHED_CHECK = "get_cached_tensor_ptr returns nullptr only"
REQUEST = "the prefetch request block is pinned from the stage call to the inflight_ emplace"
GC_CHECK = "gc_completed is pinned whole"
RETAIN_1 = "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"
STAGE_RETAIN = "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
PLANNED_CTOR = "handoff(stage_from_soa ? source_layout_handle : source.handle)"
OWNER_LINE = "req.source_owner      = std::move(info.source_owner);"
CALL_NEW = "cache->direct_stage_expert (key, ptr, 1, 1, GGML_LAYOUT_AOS, nullptr, nullptr, q, &h);"

# name, file, edit, the exact set of checks that must fail (empty: the edit must still pass)
MUTANTS = [
    ("retain commented out", GS, lambda t: replace_nth(t, RETAIN_1, "// " + RETAIN_1), {BLOCK_PLANNED}),
    ("retain deleted", GS, lambda t: replace_nth(t, RETAIN_1, ""), {BLOCK_PLANNED}),
    ("handoff over an empty handle", GS,
     lambda t: replace_nth(t, PLANNED_CTOR, "handoff(ggml_sycl::mem_handle{})"), {BLOCK_PLANNED}),
    ("handoff over the AOS handle only", GS,
     lambda t: replace_nth(t, PLANNED_CTOR, "handoff(source.handle)"), {BLOCK_PLANNED}),
    ("retain bound to a default result", GS,
     lambda t: replace_nth(t, STAGE_RETAIN, "ggml_sycl_retain_direct_stage_owners(handoff, "
                           "ggml_sycl::direct_stage_result{}, *phase2_bcs);", 2), {BLOCK_INIT2}),
    ("destination not installed on the handoff", GS,
     lambda t: replace_nth(t, "handoff.set_destination(storage_handle);", "", 2), {BLOCK_INIT1}),
    ("stage reads another source (upload)", GS,
     lambda t: replace_nth(t, "key, upload_src,", "key, info.data_ptr,"), {BLOCK_INIT1, SOURCES}),
    ("stage reads another source (planned)", GS,
     lambda t: replace_nth(t, "key, stage_src_ptr,", "key, source.ptr,"), {BLOCK_PLANNED, SOURCES}),
    ("out-handle becomes nullptr", GS,
     lambda t: replace_nth(t, "stage_fill_ctx, q, &storage_handle);", "stage_fill_ctx, q, nullptr);"),
     {BLOCK_PLANNED}),
    ("queue reassigned before the retain", GS,
     lambda t: replace_nth(t, RETAIN_1, "q = &other_queue; " + RETAIN_1), {BLOCK_PLANNED}),
    ("result reset before the retain", GS,
     lambda t: replace_nth(t, RETAIN_1, "result = ggml_sycl::direct_stage_result{}; " + RETAIN_1), {BLOCK_PLANNED}),
    ("owners cleared before the retain", GS,
     lambda t: replace_nth(t, RETAIN_1, "handoff.owners.clear(); " + RETAIN_1), {BLOCK_PLANNED}),
    ("handoff stores an empty first owner", GS,
     lambda t: replace_nth(t, "owners.push_back(source);", "owners.emplace_back();"), {STRUCT}),
    ("set_destination is a no-op", GS,
     lambda t: replace_nth(t, "{ owners[1] = destination; }", "{ }"), {STRUCT}),
    ("return first in the retain helper", GS,
     lambda t: replace_nth(t, "sycl::queue & queue) {\n    if (result.ok && result.ptr) {",
                           "sycl::queue & queue) {\n    return;\n    if (result.ok && result.ptr) {"), {HELPER_CHECK}),
    ("helper's trailing drain deleted", GS,
     lambda t: replace_in(t, HELPER, "    ggml_sycl_drain_direct_stage_queue(queue);\n}", "}"), {HELPER_CHECK}),
    ("helper's catch drain deleted", GS,
     lambda t: replace_in(t, HELPER, "            ggml_sycl_drain_direct_stage_queue(queue);", ""), {HELPER_CHECK}),
    ("dense preload reads another cache entry", GS,
     lambda t: replace_nth(t, "unified_cache_direct_stage_weight(device, cache_key, src_ptr,",
                           "unified_cache_direct_stage_weight(device, cache_key, other_entry.resolve(device).ptr,"),
     {SOURCES}),
    ("get_cached_tensor_ptr returns a cache pointer", GS,
     lambda t: replace_in(t, CACHED_PTR, "    return nullptr;\n}", "    return cached_entry_ptr;\n}"), {CACHED_CHECK}),
    ("new caller, a space before the paren", GS, inject("injected_space", CALL_NEW), {TABLE}),
    ("new caller through a function pointer", GS,
     inject("injected_fnptr", "auto fn = &ggml_sycl::unified_cache_direct_stage_expert; fn(0, key, ptr);"), {TABLE}),
    ("new caller through a member pointer", GS,
     inject("injected_member", "auto fn = &ggml_sycl::unified_cache::direct_stage_expert; (cache->*fn)(key, ptr);"),
     {TABLE}),
    ("new caller through std::invoke", GS,
     inject("injected_invoke", "std::invoke(&ggml_sycl::unified_cache::direct_stage_expert, cache, key, ptr);"),
     {TABLE}),
    ("new caller in a second file", "mmvq.cpp",
     inject("injected_elsewhere", "cache->direct_stage_expert(key, ptr, 1, 1, GGML_LAYOUT_AOS, 0, 0, q, &h);"),
     {TABLE}),
    ("digit separator before an existing call", GS,
     lambda t: replace_nth(t, "auto staged = cache->direct_stage_expert(expert_cache_key, req.src_ptr, req.src_size, "
                           "req.dst_size,", "int sep_probe = 1'000; auto staged = cache->direct_stage_expert("
                           "expert_cache_key, req.src_ptr, req.src_size, req.dst_size + 0 * 'x',"), set()),
    ("event cleared before the request is built", PF,
     lambda t: replace_nth(t, "    prefetch_request req;", "    sr.event = sycl::event{};\n    prefetch_request req;"),
     {REQUEST}),
    ("request event cleared after the source owner", PF,
     lambda t: replace_nth(t, OWNER_LINE, OWNER_LINE + "\n    req.event = sycl::event{};"), {REQUEST}),
    ("request source owner reset", PF,
     lambda t: replace_nth(t, OWNER_LINE, OWNER_LINE + "\n    req.source_owner = {};"), {REQUEST}),
    ("request erased right after the emplace", PF,
     lambda t: replace_nth(t, "inflight_.emplace(key, std::move(req));",
                           "inflight_.emplace(key, std::move(req)); inflight_.erase(key);"), {REQUEST}),
    ("request dropped instead of kept", PF,
     lambda t: replace_nth(t, "inflight_.emplace(key, std::move(req));", "(void) req;"), {REQUEST}),
    ("request source owner dropped", PF, lambda t: replace_nth(t, OWNER_LINE, ""), {REQUEST}),
    ("gc guard removed", PF, lambda t: replace_nth(t, "        if (!complete) {\n            ++it;\n            continue;\n        }", ""),
     {GC_CHECK}),
    ("gc forced complete", PF,
     lambda t: replace_nth(t, "        if (!complete) {", "        complete = true;\n        if (!complete) {"), {GC_CHECK}),
]


def self_test(files: dict) -> int:
    failed, stale = 0, 0
    base = [name for name, why in evaluate(files) if why]
    print("unmutated sources: %s" % ("PASS" if not base else "FAIL " + "; ".join(base)))
    failed += bool(base)
    for name, target, edit, expected in MUTANTS:
        try:
            mutated = dict(files)
            mutated[target] = edit(files[target])
        except AssertionError as error:
            print("mutant %-48s STALE: %s" % (name, error))
            stale += 1
            continue
        broke = {check for check, why in evaluate(mutated) if why}
        ok = broke == expected
        failed += not ok
        print("mutant %-48s %s" % (name, ("rejected at %s" % sorted(expected) if expected else "still passes")
                                   if ok else "WRONG: failed %s, wanted %s" % (sorted(broke), sorted(expected))))
    total = len(MUTANTS) + 1
    print("%d/%d self-test cases as required (%d stale)" % (total - failed - stale, total, stale))
    return 1 if failed or stale else 0


def main() -> None:
    for env, what in ((SOURCE_ENV, "ggml-sycl.cpp"), (DIR_ENV, "the backend sources")):
        if os.environ.get(env):
            print("%s is set: checking %s instead of the repository's %s%s" %
                  (env, os.environ[env], what, " (--self-test ignores it)" if "--self-test" in sys.argv else ""))
    if "--self-test" in sys.argv:
        saved = {k: os.environ.pop(k) for k in (SOURCE_ENV, DIR_ENV) if k in os.environ}
        files = load_backend()
        os.environ.update(saved)
        sys.exit(self_test(files))
    for name, why in evaluate(load_backend()):
        with gate(name):
            assert why is None, why
    finish("direct-stage source lease contract: PASS", min_checks=11)


if __name__ == "__main__":
    main()

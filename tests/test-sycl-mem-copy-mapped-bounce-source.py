#!/usr/bin/env python3
"""A copy from a file mapping to a device goes through one pinned stage of its own and makes no host wait.

mem_copy_from_file_mapping_async (ggml/src/ggml-sycl/mem-ops.cpp) is how a file-mapped expert reaches a device: the
calling thread reads the mapping into a fresh EXPERT_STAGING stage, and the stage-to-device copy runs behind the
caller's events. A GPU run shows the bytes arrive; it cannot show that nothing waited or slept, that a refusal is
reported and not aborted, or that every owner the copy reads outlives it. These pins do, on comment-stripped
mem-ops.cpp and mem-ops.hpp:
  - declared: mem-ops.hpp declares the function with the caller-site defaults every copy wrapper carries;
  - no wait: its body waits for no event or dependency, sleeps nowhere, makes no GGML_ABORT of its own (a missing
    stage is refused; only a broken caller contract stops the process, through GGML_ASSERT or require_resolved_range),
    submits no barrier or host_task, catches nothing, and takes no other copy path (mem_copy, mem_copy_async,
    mem_copy_submit, the terminal stage with its retry sleep), and it notes no staged copy: the staged-copy census
    counts mem_copy_submit's synchronous staged branches only. It calls nothing outside a reviewed list, so a wait
    cannot hide in a helper, and the hold it declares, whose destructor runs on every exit after it, normal return
    included, is read the same way;
  - one stage, asked once: exactly one alloc_pinned_stage_handle call, of the whole size on the copy queue, with no
    retry count;
  - refusal: a stage that cannot be had sets *refused and returns an empty event, and that is the only place *refused
    is set true; it is set false before the stage is asked for;
  - contract: both ranges are checked before the stage is asked for, and one assert requires a refusal flag, a
    non-zero size, a device destination and a host source whose retained owner is FILE_MAPPED;
  - copy queue: the destination device's, as mem_copy_submit picks it for a host source;
  - note: the outside-materialization note is made once, after the stage is had and before the submission;
  - order: the read from the mapping into the stage comes after the stage and before the submission, which copies
    the stage to the destination behind the caller's deps, under a profiler row of its own, and names the caller's
    file, line and function; the read, the submission, the note and the publication are each made once;
  - ownership: the destination, the source and the stage are held in a mem_copy_owners_hold from before the
    submission, published until the copy's event by retain_handles_until_event_or_keep after it, and kept by the
    hold's destructor when the submission or the publication throws (released only when not even keeping them can be
    allocated, which it reports); a publish ticket is taken before the submission; the stage counts as retained in
    the stage trace; the event is returned. Nothing in between can undo them: the body names the hold only to
    declare, fill and publish it, the ticket is its first statement and is never named again, and it returns only at
    the refusal and at its end.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MO = ROOT / "ggml/src/ggml-sycl/mem-ops.cpp"
MOH = ROOT / "ggml/src/ggml-sycl/mem-ops.hpp"

NAME = "mem_copy_from_file_mapping_async"
DEF_HEAD = ("sycl::event " + NAME + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
            "size_t src_offset, size_t size, sycl::queue & queue, const std::vector<sycl::event> & deps, "
            "bool * refused, const char * file, int line, const char * function) {")
DECL = ("sycl::event " + NAME + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
        "size_t src_offset, size_t size, sycl::queue & queue, const std::vector<sycl::event> & deps, "
        "bool * refused, const char * file = __builtin_FILE(), int line = __builtin_LINE(), "
        "const char * function = __builtin_FUNCTION());")
HOLD_HEAD = "struct mem_copy_owners_hold {"
HOLD_DTOR = ("~mem_copy_owners_hold() { if (!owners.empty() && !keep_handles_after_failed_wait(owners)) { "
             "GGML_LOG_ERROR(")
HOLD_NO_COPY = ("mem_copy_owners_hold(const mem_copy_owners_hold &) = delete;",
                "mem_copy_owners_hold & operator=(const mem_copy_owners_hold &) = delete;")
# Every name the hold may call. Its destructor runs on every exit after the hold is declared, the normal return
# included, so a wait there is a wait on every copy; the hold is read against FORBIDDEN and this list like the body.
HOLD_CALLS = ("GGML_LOG_ERROR", "empty", "if", "keep_handles_after_failed_wait", "mem_copy_owners_hold", "size")
# Each is called exactly once: a second read doubles the host cost, a second submission writes `dst` behind no event
# the publication holds the stage to, and a second note counts one copy twice.
ONCE = ("alloc_pinned_stage_handle", "begin_retained_handle_publish", "mem_copy_direct_submit", "memcpy",
        "retain_handles_until_event_or_keep", "unified_cache_file_mapped_device_copy_note")

# Each is a way to wait, sleep, abort or copy through a path that does; matched on the comment-stripped body.
FORBIDDEN = (
    (r"\bwait\s*\(", "an event wait"),
    (r"\bwait_and_throw\b", "an event wait"),
    (r"\bwait_deps\s*\(", "a dependency wait"),
    (r"\bstaged_wait_\w+\s*\(", "a census-wrapped wait"),
    (r"\bsleep_for\b|\bsleep_until\b|\busleep\b", "a sleep"),
    (r"\bGGML_ABORT\b", "an abort"),
    (r"\bhost_task\b", "a host_task, which holds every later command on the queue until a runtime thread runs it"),
    (r"\bext_oneapi_submit_barrier\b", "a queue barrier"),
    (r"\bcatch\b", "a handler"),
    (r"\bmem_copy_submit\s*\(|\bmem_copy_async\s*\(|\bmem_copy\s*\(", "a copy path with a staged branch that waits"),
    (r"\balloc_pinned_stage_handle_terminal\b|\bk_stage_alloc_retries\b", "a stage that retries with a sleep"),
    (r"\bstaged_copy_note\s*\(", "a staged-copy note, which counts mem_copy_submit's synchronous branches only"),
    (r"\bretain_handles_until_event\s*\(", "a publication that releases its owners when it throws"),
)
STAGE_CALL = (r'alloc_pinned_stage_handle\(\s*size\s*,\s*copy_queue\s*,\s*dst_device\s*,\s*"[^"]+"\s*,\s*false\s*,'
              r'\s*&stage\s*\)')
REFUSAL = "{ *refused = true; return sycl::event{}; }"
CLEAR = "*refused = false;"
# Every name the body may call, each read for what it can block on here; none waits for an event or for device work:
#   - alloc_pinned_stage_handle: one attempt, so no sleep; the allocator's locks and, when the pool grows, a
#     synchronous driver allocation (bounded by GGML_SYCL_PINNED_ALLOC_TIMEOUT_MS when set), as for every stage;
#   - begin_retained_handle_publish: the retained store's lock; retain_handles_until_event_or_keep: that lock, a
#     snapshot of the CPU job gates and a notify (the process's first publication also starts the drain worker);
#   - unified_cache_file_mapped_device_copy_note: a thread-local read, a relaxed load and the registry's shared lock;
#   - mem_copy_direct_submit: an enqueue behind `deps`; it waits only in its host-to-host branch, which a device
#     destination never takes;
#   - memcpy: the one read of the mapping, the cost this path accepts (page faults on a cold file included);
#   - the rest are checks, lookups under a handle's or the cache's lock, and a relaxed counter.
# A new callee is added only after the same reading.
CALLS = ("GGML_ASSERT", "alloc_pinned_stage_handle", "begin_retained_handle_publish", "device", "fetch_add", "if",
         "mem_copy_direct_submit", "memcpy", "owner_metadata", "queue_device_or_host", "queue_for_device_or_fallback",
         "require_resolved_range", "resolve", "retain_handles_until_event_or_keep",
         "unified_cache_file_mapped_device_copy_note")
RANGES = ('require_resolved_range("mem_copy_from_file_mapping", "destination", d, dst_offset, size);',
          'require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);')
RESOLVES = ("const resolved_ptr d = dst.resolve();", "const resolved_ptr s = src.resolve();")
ASSERT_TERMS = ("refused != nullptr", "size != 0", "d.on_device", "!s.on_device", "src.owner_metadata(&src_owner)",
                "src_owner.tier == alloc_tier::FILE_MAPPED")
QUEUE = ("sycl::queue & copy_queue = (dst_device < 0 || queue_device_or_host(queue) == dst_device) ? queue : "
         "queue_for_device_or_fallback(dst_device, queue);")
DEVICE = "const int dst_device = dst.device();"
NOTE = "unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);"
READ = "std::memcpy(stage_ptr.ptr, static_cast<const char *>(s.ptr) + src_offset, size);"
STAGE_HOST = "GGML_ASSERT(stage_ptr && !stage_ptr.on_device);"
HOLD_DECL = "mem_copy_owners_hold hold;"
HOLD_FILL = "hold.owners = { dst, src, stage };"
SUBMIT = ('mem_copy_direct_submit(dst, dst_offset, stage, 0, size, copy_queue, deps, "sycl.memcpy.mem_ops", '
          '"role=memcpy;path=file_mapping", "copy", file, line, function);')
PUBLISH = "retain_handles_until_event_or_keep(hold.owners, event);"
TICKET = "auto publish_ticket = begin_retained_handle_publish();"
RETAINED = "g_stage_retained.fetch_add(1, std::memory_order_relaxed);"
TAIL = "return event; }"


def strip_comments(text: str) -> str:
    # One pass, so the comment that opens first wins: a `/*` inside a `//` comment is part of that comment.
    return re.sub(r"//[^\n]*|/\*.*?\*/",
                  lambda m: "" if m.group(0).startswith("//") else re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def flat(text: str) -> str:
    # Whitespace collapsed, and none kept just inside parentheses, so a wrapped call reads as one line.
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\( ", "(", re.sub(r" \)", ")", text))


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


def flat_definition(code: str, head: str) -> str:
    """The flattened definition whose flattened text starts with `head` (which ends at its opening brace), or ""."""
    text = flat(code)
    at = text.find(head)
    if at < 0:
        return ""
    return head[:-1] + block_at(text, at + len(head) - 1)


def find_once(body: str, needle: str, what: str, errors: list) -> int:
    n = body.count(needle)
    if n != 1:
        errors.append("%s: wants %r exactly once, found %d" % (what, needle, n))
        return -1
    return body.find(needle)


def check(mo: str, moh: str) -> list:
    errors = []
    hpp = flat(strip_comments(moh))
    if DECL not in hpp:
        errors.append("declared: mem-ops.hpp declares no %s with the caller-site defaults (wants %r)" % (NAME, DECL))
    code = strip_comments(mo)
    fn = flat_definition(code, DEF_HEAD)
    if not fn:
        errors.append("defined: mem-ops.cpp defines no %s with the expected parameters (wants %r)" % (NAME, DEF_HEAD))
        return errors
    body = fn[len(DEF_HEAD) - 1:]

    for pattern, what in FORBIDDEN:
        found = re.search(pattern, body)
        if found:
            errors.append("no wait: the body makes %s (%r)" % (what, found.group(0)))
    unlisted = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body)) - set(CALLS))
    if unlisted:
        errors.append("no wait: the body calls %s, outside the reviewed list CALLS (a wait could hide there)"
                      % ", ".join(unlisted))

    stages = re.findall(r"\balloc_pinned_stage_handle\s*\(", body)
    stage = re.search(r"if \(!" + STAGE_CALL + r"\) ", body)
    if len(stages) != 1:
        errors.append("one stage, asked once: the body calls alloc_pinned_stage_handle %d times, wants once"
                      % len(stages))
    elif not stage:
        errors.append("one stage, asked once: the call is not the whole size on the copy queue for the destination's "
                      "device into `stage` with no retry count, inside `if (!...)` (pattern %r)" % STAGE_CALL)
    if len(stages) != 1 or not stage:
        return errors
    if not body.startswith(REFUSAL, stage.end()):
        errors.append("refusal: a refused stage does not set *refused and return an empty event (wants %r)" % REFUSAL)
    if body.count("*refused = true;") != 1:
        errors.append("refusal: *refused is set true somewhere other than the refused stage")
    clear = find_once(body, CLEAR, "refusal", errors)
    if clear >= 0 and clear > stage.start():
        errors.append("refusal: *refused is cleared after the stage is asked for")

    for needle in RESOLVES:
        find_once(body, needle, "contract", errors)
    ranges = [find_once(body, needle, "contract", errors) for needle in RANGES]
    if min(ranges) >= 0 and max(ranges) > stage.start():
        errors.append("contract: a range is checked after the stage is asked for, so the read is not guarded by it")
    asserted = re.search(r"GGML_ASSERT\(([^;]*src_owner[^;]*)\);", body)
    terms = asserted.group(1).split(" && ") if asserted else []
    for term in ASSERT_TERMS:
        if term not in terms:
            errors.append("contract: the caller's assert does not require %r" % term)
    if asserted and clear >= 0 and asserted.start() > clear:
        errors.append("contract: *refused is written before the assert that checks it is not null")

    device = find_once(body, DEVICE, "copy queue", errors)
    queue = find_once(body, QUEUE, "copy queue", errors)
    if 0 <= queue < device or (queue >= 0 and queue > stage.start()):
        errors.append("copy queue: the queue is not chosen from the destination's device before the stage is asked for")

    note = find_once(body, NOTE, "note", errors)
    host = find_once(body, STAGE_HOST, "order", errors)
    read = find_once(body, READ, "order", errors)
    decl = find_once(body, HOLD_DECL, "ownership", errors)
    fill = find_once(body, HOLD_FILL, "ownership", errors)
    submit = find_once(body, SUBMIT, "submission (the stage to dst on the copy queue, behind deps, in its own "
                       "profiler row, under the caller's site)", errors)
    publish = find_once(body, PUBLISH, "ownership", errors)
    ticket = find_once(body, TICKET, "ownership", errors)
    retained = find_once(body, RETAINED, "stage trace", errors)
    if min(note, host, read, decl, fill, submit, publish, ticket, retained) < 0:
        return errors
    if not stage.end() < note < submit:
        errors.append("note: the note is not made after the stage is had and before the submission")
    if not stage.end() < host < read < submit:
        errors.append("order: the mapping is not read into a host stage after the stage is had and before the "
                      "submission")
    if not decl < fill < submit < publish < retained:
        errors.append("ownership: the owners are not held before the submission and published after it")
    if ticket > submit:
        errors.append("ownership: the publish ticket is taken after the submission")
    if not body.endswith(TAIL):
        errors.append("ownership: the body does not end by returning the copy's event")
    holds = len(re.findall(r"\bhold\b", body))
    if holds != 3:
        errors.append("ownership: the body names the hold %d times, wants 3 (declared, filled, published): a write in "
                      "between can empty it while the copy runs" % holds)
    if len(re.findall(r"\bpublish_ticket\b", body)) != 1 or not body.startswith("{ " + TICKET):
        errors.append("ownership: the publish ticket is not the body's first statement, held untouched to the return: "
                      "a graph-boundary drain could then report clear while the stage is allocated and not published")
    returns = len(re.findall(r"\breturn\b", body))
    if returns != 2:
        errors.append("ownership: the body returns %d times, wants 2 (the refusal and its end): a return between the "
                      "submission and the publication leaves the owners unpublished" % returns)
    for name in ONCE:
        calls = len(re.findall(r"\b" + name + r"\s*\(", body))
        if calls != 1:
            errors.append("order: the body calls %s %d times, wants once" % (name, calls))

    hold = flat_definition(code, HOLD_HEAD)
    if not hold:
        errors.append("ownership: mem-ops.cpp defines no %r" % HOLD_HEAD)
        return errors
    if "std::vector<mem_handle> owners;" not in hold or HOLD_DTOR not in hold:
        errors.append("ownership: the hold's destructor does not keep the owners a throw left (wants %r)" % HOLD_DTOR)
    for needle in HOLD_NO_COPY:
        if needle not in hold:
            errors.append("ownership: the hold can be copied, so two copies would keep the same owners (%r)" % needle)
    for pattern, what in FORBIDDEN:
        found = re.search(pattern, hold)
        if found:
            errors.append("no wait: the hold makes %s (%r), on every exit of the body" % (what, found.group(0)))
    unlisted = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", hold)) - set(HOLD_CALLS))
    if unlisted:
        errors.append("no wait: the hold calls %s, outside the reviewed list HOLD_CALLS" % ", ".join(unlisted))
    return errors


def sub(pattern: str, repl: str, count: int = 1):
    def mutate(text: str) -> str:
        return re.sub(pattern, repl, text, count=count, flags=re.S)
    return mutate


def chain(*edits):
    def mutate(text: str) -> str:
        for edit in edits:
            text = edit(text)
        return text
    return mutate


FN = r"(sycl::event mem_copy_from_file_mapping_async\([^)]*\) \{.*?)"
# The submission statement, through its closing `function);`: its own arguments hold a `;` inside a string.
SUBMIT_STMT = r"(\n    const sycl::event event =\n.*?file, line, function\);)"
NOTE_LINE = "\n    unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);"


def mutants() -> dict:
    return {
        "the deps waited on the host before the read": sub(
            FN + r"(\n    std::memcpy\(stage_ptr\.ptr)",
            r"\1\n    staged_wait_deps(deps, MEM_COPY_STAGED_WAIT_KIND_H2D_DEPS, file, line);\2"),
        "the deps waited through the static sycl::event::wait": sub(
            FN + r"(\n    std::memcpy\(stage_ptr\.ptr)", r"\1\n    sycl::event::wait(deps);\2"),
        "the deps waited in a helper": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\nstatic void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(FN + r"(\n    std::memcpy\(stage_ptr\.ptr)", r"\1\n    settle_deps(deps);\2")),
        "the copy's event waited before the return": sub(
            FN + r"(\n    return event;\n\})", r"\1\n    event.wait_and_throw();\2"),
        "the stage asked for with retries": sub(
            FN + r"(/\*require_host_usm_base=\*/false, &stage)\)", r"\1\2, k_stage_alloc_retries)"),
        "the terminal stage, which sleeps between retries": sub(
            FN + r"alloc_pinned_stage_handle\(size, copy_queue",
            r"\1alloc_pinned_stage_handle_terminal(size, copy_queue"),
        "a refused stage aborts": sub(
            FN + r"\*refused = true;\n        return sycl::event\{\};",
            r'\1GGML_ABORT("[MEM-OPS] no stage for a file-mapping copy");'),
        "a refused stage is not reported": sub(FN + r"\n        \*refused = true;", r"\1"),
        "a refused stage returns a submitted copy's event": sub(
            FN + r"(\*refused = true;\n        )return sycl::event\{\};",
            r"\1return mem_copy_direct_submit(dst, dst_offset, src, src_offset, size, copy_queue, deps, "
            r'"sycl.memcpy.mem_ops", "role=memcpy;path=file_mapping", "copy", file, line, function);'),
        "*refused never cleared": sub(FN + r"\n    \*refused = false;", r"\1"),
        "*refused also set on success": sub(FN + r"(\n    return event;\n\})", r"\1\n    *refused = true;\2"),
        "the tier not checked": sub(r" &&\n\s*src_owner\.tier == alloc_tier::FILE_MAPPED", ""),
        "the source range not checked": sub(
            r'\n    require_resolved_range\("mem_copy_from_file_mapping", "source", s, src_offset, size\);', ""),
        "the caller's queue taken whatever its device": sub(
            FN + r"sycl::queue & copy_queue = \(dst_device < 0 \|\| [^;]*;", r"\1sycl::queue & copy_queue = queue;"),
        "the deps dropped from the copy": sub(FN + r"(stage, 0, size, copy_queue, )deps,", r"\1\2{},"),
        "the copy made by mem_copy_async": sub(
            FN + r"mem_copy_direct_submit\(dst, dst_offset, stage, 0, size, copy_queue, deps,"
            r".*?file, line, function\);",
            r"\1mem_copy_async(dst, dst_offset, stage, 0, size, copy_queue, deps, file, line, function);"),
        "the copy counted in the other copies' profiler row": sub(
            FN + r'"role=memcpy;path=file_mapping"', r'\1"role=memcpy;path=mem_ops"'),
        "the copy names mem-ops.cpp, not its caller": sub(
            FN + r'("copy", )file, line, function\);', r"\1\2__FILE__, __LINE__, __func__);"),
        "a staged copy noted": sub(
            FN + r"(\n    unified_cache_file_mapped_device_copy_note)",
            r"\1\n    staged_copy_note(/*device_to_host=*/false);\2"),
        "the note dropped": sub(
            FN + r"\n    unified_cache_file_mapped_device_copy_note\([^;]*;", r"\1"),
        "the note made before the stage is had": chain(
            sub(FN + re.escape(NOTE_LINE), r"\1"),
            sub(FN + r"(\n    mem_handle stage;)", r"\1" + NOTE_LINE + r"\2")),
        "the note made after the submission": chain(
            sub(FN + re.escape(NOTE_LINE), r"\1"),
            sub(FN + SUBMIT_STMT, r"\1\2" + NOTE_LINE)),
        "the mapping read after the submission": sub(
            FN + r"(\n    std::memcpy\(stage_ptr\.ptr[^;]*;)(.*?)" + SUBMIT_STMT, r"\1\3\4\2"),
        "the owners held in a plain struct, which releases them on a throw": sub(
            FN + r"\n    mem_copy_owners_hold hold;", r"\1\n    struct { std::vector<mem_handle> owners; } hold;"),
        "the stage left out of the hold": sub(r"hold\.owners = \{ dst, src, stage \};", "hold.owners = { dst, src };"),
        "the owners held only after the submission": sub(
            r"(\n    hold\.owners = \{ dst, src, stage \};)(\n    //[^\n]*)?" + SUBMIT_STMT, r"\2\3\1"),
        "the publish ticket taken after the submission": chain(
            sub(FN + r"\n    auto\s+publish_ticket\s*= begin_retained_handle_publish\(\);", r"\1"),
            sub(FN + SUBMIT_STMT, r"\1\2\n    auto publish_ticket = begin_retained_handle_publish();")),
        "a publication that releases on a throw": sub(
            r"retain_handles_until_event_or_keep\(hold\.owners, event\);",
            "retain_handles_until_event(std::move(hold.owners), event);"),
        "the hold releases what a throw left behind": sub(
            r"(~mem_copy_owners_hold\(\) \{\n        if \(!owners\.empty\(\) && )"
            r"!keep_handles_after_failed_wait\(owners\)", r"\1true"),
        "the hold can be copied": sub(
            r"\n    mem_copy_owners_hold\(const mem_copy_owners_hold &\)\s*= delete;", ""),
        "no publish ticket": sub(FN + r"\n    auto\s+publish_ticket\s*= begin_retained_handle_publish\(\);", r"\1"),
        "the stage not counted as retained": sub(
            FN + r"\n    g_stage_retained\.fetch_add\(1, std::memory_order_relaxed\);", r"\1"),
        "the owners emptied between the fill and the submission": sub(
            r"(\n    hold\.owners = \{ dst, src, stage \};)", r"\1\n    hold.owners = {};"),
        "the publish ticket reset once taken": sub(
            FN + r"(\n    auto\s+publish_ticket\s*= begin_retained_handle_publish\(\);)",
            r"\1\2\n    publish_ticket = {};"),
        "the publish ticket scoped to a block of its own": sub(
            FN + r"\n    (auto\s+publish_ticket\s*= begin_retained_handle_publish\(\);)",
            r"\1\n    {\n        \2\n    }"),
        "a return between the submission and the publication": sub(
            FN + SUBMIT_STMT, r"\1\2\n    if (size != 0) {\n        return event;\n    }"),
        "the hold's destructor sleeps": sub(
            r"(\n                owners\.size\(\)\);\n        \})",
            r"\1\n        std::this_thread::sleep_for(std::chrono::microseconds(2000));"),
        "a second submission of part of the stage, behind no deps": sub(
            FN + SUBMIT_STMT,
            r'\1\2\n    mem_copy_direct_submit(dst, dst_offset, stage, 0, size / 2, copy_queue, {}, '
            r'"sycl.memcpy.mem_ops", "role=memcpy;path=file_mapping", "copy", file, line, function);'),
        "a second read of the mapping": sub(
            FN + r"(\n    std::memcpy\(stage_ptr\.ptr[^;]*;)",
            r"\1\2\n    std::memcpy(stage_ptr.ptr, static_cast<const char *>(s.ptr) + src_offset, size / 2);"),
        "the source range checked after the read": chain(
            sub(r'\n    require_resolved_range\("mem_copy_from_file_mapping", "source", s, src_offset, size\);', ""),
            sub(FN + r"(\n    std::memcpy\(stage_ptr\.ptr[^;]*;)",
                r'\1\2\n    require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);')),
    }


def hpp_mutants() -> dict:
    return {
        "the declaration dropped": sub(r"sycl::event mem_copy_from_file_mapping_async\([^;]*;\n", ""),
        "the declaration without its caller-site defaults": sub(
            r"(sycl::event mem_copy_from_file_mapping_async\([^;]*?const char \*\s+file)\s*= __builtin_FILE\(\)",
            r"\1"),
    }


def benign() -> dict:
    # Edits the contract must accept: the forbid-list reads comment-stripped text, and clang-format may wrap a call.
    return {
        "a comment in the body that names wait() and sleep_for": sub(
            FN + r"(\n    \*refused = false;)", r"\1\n    // nothing here may wait() or sleep_for a stage\2"),
        "the submission wrapped another way": sub(
            r"mem_copy_direct_submit\(dst, dst_offset, stage, 0, size, copy_queue, deps, "
            r"\"sycl\.memcpy\.mem_ops\",\n\s*",
            'mem_copy_direct_submit(\n        dst, dst_offset, stage, 0, size, copy_queue, deps, '
            '"sycl.memcpy.mem_ops", '),
    }


def self_test(mo: str, moh: str) -> int:
    failed = 0
    if "x" not in strip_comments("// a /* b\nx\n/* c */"):
        print("self-test FAIL: strip_comments blanks the code after a `/*` inside a `//` comment")
        failed += 1
    for name, edit in benign().items():
        edited = edit(mo)
        if edited == mo:
            print("self-test FAIL: benign case '%s' did not apply" % name)
            failed += 1
            continue
        errors = check(edited, moh)
        if errors:
            print("self-test FAIL: benign case '%s' was rejected: %s" % (name, "; ".join(errors)))
            failed += 1
    for name, mutate in mutants().items():
        mutated = mutate(mo)
        if mutated == mo:
            print("self-test FAIL: mutant '%s' did not apply" % name)
            failed += 1
        elif not check(mutated, moh):
            print("self-test FAIL: mutant '%s' was not caught" % name)
            failed += 1
    for name, mutate in hpp_mutants().items():
        mutated = mutate(moh)
        if mutated == moh:
            print("self-test FAIL: mutant '%s' did not apply" % name)
            failed += 1
        elif not check(mo, mutated):
            print("self-test FAIL: mutant '%s' was not caught" % name)
            failed += 1
    if failed == 0:
        print("file-mapping copy source contract: self-test PASS (%d mutants, %d benign)" %
              (len(mutants()) + len(hpp_mutants()), len(benign())))
    return failed


def main() -> int:
    mo = MO.read_text()
    moh = MOH.read_text()
    if "--self-test" in sys.argv and self_test(mo, moh) != 0:
        return 1
    errors = check(mo, moh)
    for e in errors:
        print("FAIL: " + e)
    if errors:
        return 1
    print("file-mapping copy source contract: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""A copy from a file mapping to a device goes through one pinned stage and makes no host wait.

Three definitions in ggml/src/ggml-sycl/mem-ops.cpp make the copy, with one body for the read and the submission:
  - mem_copy_from_file_mapping_staged_async, the body: the calling thread reads the mapping into a stage the caller
    owns, at the caller's offset, and the stage-to-device copy runs behind the caller's events;
  - mem_copy_file_mapping_stage_alloc, the stage: one EXPERT_STAGING allocation, asked for once, for a caller that
    must hold it before it copies;
  - mem_copy_from_file_mapping_async, the stage and the body in one call: it asks for the stage, reports a refusal,
    and hands the copy to the body.
A GPU run shows the bytes arrive; it cannot show that nothing waited or slept, that a refusal is reported and not
aborted, or that every owner the copy reads outlives it. These pins do, on comment-stripped mem-ops.cpp and
mem-ops.hpp. mem-ops.cpp is read as production compiles it: every planted-fault block (an `#if` over a
GGML_SYCL_SCRATCH_MUTANTS macro, scratch-test-mutant.hpp) is resolved by sycl_gate.resolve_mutants and its lines are
dropped, so a device test's mutant beside a pinned statement leaves the pin reading the statement alone, an edit
outside such a block is read as before (the self-test plants one in the hold's destructor of the file as it is),
and a pinned statement moved into such a block is read as gone (the self-test moves the hold's keeping statement
and the refusal's report into the planted-fault blocks beside them):
  - declared: mem-ops.hpp declares the two copies with the caller-site defaults every copy wrapper carries, and the
    stage;
  - no wait: no definition waits for an event or a dependency, sleeps, makes a GGML_ABORT of its own (a missing stage
    is refused; only a broken caller contract stops the process, through GGML_ASSERT or require_resolved_range),
    submits a barrier or a host_task, catches anything, or takes another copy path (mem_copy, mem_copy_async,
    mem_copy_submit, the terminal stage with its retry sleep), and none notes a staged copy: the staged-copy census
    counts mem_copy_submit's synchronous staged branches only. Each calls nothing outside its reviewed list, and the
    body and the copy in one call make exactly their reviewed number of statements, each pinned as written (an
    assert term by term, with no term added; any other as a whole statement, with nothing folded in front of it),
    so a wait cannot hide in a helper, in a call with template arguments, in an initializer, in an added assert
    term, in front of a statement or in the destructor of a local or a temporary of a new type; the hold, whose
    destructor runs on every exit of the body after it, is read against its own list and its own statement count;
  - the body's contract: three resolves, the three ranges (destination, source, stage) and one assert that requires
    a non-zero size, a device destination, a host source whose retained owner is FILE_MAPPED and a host stage whose
    retained owner is HOST_PINNED on the destination's device (pinned memory is USM only in the context that
    allocated it) and of role STAGING or EXPERT_STAGING (the read writes it), all before the read;
  - copy queue: the destination device's, as mem_copy_submit picks it for a host source, chosen in one helper in the
    anonymous namespace that both the stage and the body use;
  - note: the outside-materialization note is made once, after the contract and before the submission;
  - order: the read from the mapping into the stage at the caller's offset comes before the submission, which copies
    the stage from that offset to the destination behind the caller's deps, under a profiler row of its own, and
    names the caller's file, line and function; the read, the submission, the note and the publication are each made
    once;
  - ownership: the destination, the source and the stage are held in a mem_copy_owners_hold from before the
    submission, published until the copy's event by retain_handles_until_event_or_keep after it, and kept by the
    hold's destructor when the submission or the publication throws (released only when not even keeping them can be
    allocated, which it reports); the stage counts as retained in the stage trace; the event is returned. Nothing in
    between can undo them: the body names the hold only to declare, fill and publish it, its publish ticket is its
    first statement and is never named again, and it returns only at its end;
  - one stage, asked once: the stage is exactly one alloc_pinned_stage_handle call, of the size asked for, on the
    copy queue, with no retry count, returned as it is;
  - the copy in one call: it takes its own publish ticket first and holds it untouched to the return, checks both
    ranges and asserts its contract (a refusal flag among it) before it asks for the stage, clears *refused before
    the stage, sets it true only when the stage is refused and then returns an empty event, makes no copy of its own,
    and otherwise returns the body's event for its whole stage at offset 0, the caller's queue, deps and site.
"""
import re
import sys
from pathlib import Path

# sycl_gate sits beside this file. `python3 -I` leaves the script's directory off sys.path, so it is appended.
sys.path.append(str(Path(__file__).resolve().parent))
from sycl_gate import resolve_mutants  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MO = ROOT / "ggml/src/ggml-sycl/mem-ops.cpp"
MOH = ROOT / "ggml/src/ggml-sycl/mem-ops.hpp"

SITE_DEFAULTS = ("const char * file = __builtin_FILE(), int line = __builtin_LINE(), "
                 "const char * function = __builtin_FUNCTION());")

NAME = "mem_copy_from_file_mapping_async"
DEF_HEAD = ("sycl::event " + NAME + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
            "size_t src_offset, size_t size, sycl::queue & queue, const std::vector<sycl::event> & deps, "
            "bool * refused, const char * file, int line, const char * function) {")
DECL = ("sycl::event " + NAME + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
        "size_t src_offset, size_t size, sycl::queue & queue, const std::vector<sycl::event> & deps, "
        "bool * refused, " + SITE_DEFAULTS)

STAGED = "mem_copy_from_file_mapping_staged_async"
STAGED_HEAD = ("sycl::event " + STAGED + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
               "size_t src_offset, size_t size, const mem_handle & stage, size_t stage_offset, sycl::queue & queue, "
               "const std::vector<sycl::event> & deps, const char * file, int line, const char * function) {")
STAGED_DECL = ("sycl::event " + STAGED + "(const mem_handle & dst, size_t dst_offset, const mem_handle & src, "
               "size_t src_offset, size_t size, const mem_handle & stage, size_t stage_offset, sycl::queue & queue, "
               "const std::vector<sycl::event> & deps, " + SITE_DEFAULTS)

MINT = "mem_copy_file_mapping_stage_alloc"
MINT_HEAD = "bool " + MINT + "(int dst_device, size_t size, sycl::queue & queue, mem_handle * stage) {"
MINT_DECL = "bool " + MINT + "(int dst_device, size_t size, sycl::queue & queue, mem_handle * stage);"
MINT_BODY = ('{ GGML_ASSERT(stage != nullptr && size != 0); return alloc_pinned_stage_handle(size, '
             'file_mapping_copy_queue(dst_device, queue), dst_device, "mem-copy-file-mapping", false, stage, '
             'stage_alloc_attempt::NONTERMINAL); }')

QUEUE_HEAD = "sycl::queue & file_mapping_copy_queue(int dst_device, sycl::queue & queue) {"
QUEUE_BODY = ("{ return (dst_device < 0 || queue_device_or_host(queue) == dst_device) ? queue : "
              "queue_for_device_or_fallback(dst_device, queue); }")

HOLD_HEAD = "struct mem_copy_owners_hold {"
HOLD_DTOR = ("~mem_copy_owners_hold() { if (!owners.empty() && !keep_handles_after_failed_wait(owners)) { "
             "GGML_LOG_ERROR(")
HOLD_NO_COPY = ("mem_copy_owners_hold(const mem_copy_owners_hold &) = delete;",
                "mem_copy_owners_hold & operator=(const mem_copy_owners_hold &) = delete;")
# Every name the hold may call. Its destructor runs on every exit of the body after the hold is declared, the normal
# return included, so a wait there is a wait on every copy; the hold is read against FORBIDDEN and this list.
HOLD_CALLS = ("GGML_LOG_ERROR", "empty", "if", "keep_handles_after_failed_wait", "mem_copy_owners_hold", "size")

# Each is a way to wait, sleep, abort or copy through a path that does; matched on comment-stripped text.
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

# The body's reviewed callees, each read for what it can block on here; none waits for an event or for device work:
#   - begin_retained_handle_publish: the retained store's lock; retain_handles_until_event_or_keep: that lock, a
#     snapshot of the CPU job gates and a notify (the process's first publication also starts the drain worker);
#   - unified_cache_file_mapped_device_copy_note: a thread-local read, a relaxed load and the registry's shared lock;
#   - mem_copy_direct_submit: an enqueue behind `deps`; it waits only in its host-to-host branch, which a device
#     destination never takes;
#   - memcpy: the one read of the mapping, the cost this path accepts (page faults on a cold file included);
#   - file_mapping_copy_queue: a device lookup, pinned below;
#   - the rest are checks, lookups under a handle's or the cache's lock, and a relaxed counter.
# A new callee is added only after the same reading.
STAGED_CALLS = ("GGML_ASSERT", "begin_retained_handle_publish", "device", "fetch_add", "file_mapping_copy_queue",
                "mem_copy_direct_submit", "memcpy", "owner_metadata", "require_resolved_range", "resolve",
                "retain_handles_until_event_or_keep", "unified_cache_file_mapped_device_copy_note")
# The stage: alloc_pinned_stage_handle is one attempt, so no sleep; the allocator's locks and, when the pool grows, a
# synchronous driver allocation (bounded by GGML_SYCL_PINNED_ALLOC_TIMEOUT_MS when set), as for every stage.
MINT_CALLS = ("GGML_ASSERT", "alloc_pinned_stage_handle", "file_mapping_copy_queue")
# The copy in one call: the checks, the stage and the body, nothing else.
WRAP_CALLS = ("GGML_ASSERT", "begin_retained_handle_publish", "device", "if", MINT, STAGED, "owner_metadata",
              "require_resolved_range", "resolve")

# Each is called exactly once by the body: a second read doubles the host cost, a second submission writes `dst`
# behind no event the publication holds the stage to, and a second note counts one copy twice.
ONCE = ("begin_retained_handle_publish", "file_mapping_copy_queue", "mem_copy_direct_submit", "memcpy",
        "retain_handles_until_event_or_keep", "unified_cache_file_mapped_device_copy_note")

# The statements each makes, string literals blanked: one more can call what the call lists cannot see (a helper
# called with template arguments, a local whose destructor runs on every exit), so a new statement is added only
# after the reading the call lists ask for.
STAGED_STATEMENTS = 19
WRAP_STATEMENTS = 12
HOLD_STATEMENTS = 5

TICKET = "auto publish_ticket = begin_retained_handle_publish();"
RESOLVES = ("const resolved_ptr d = dst.resolve();", "const resolved_ptr s = src.resolve();")
STAGE_RESOLVE = "const resolved_ptr stage_ptr = stage.resolve();"
# The declarations no other pin reads, each pinned as written: a call in an initializer
# (`alloc_metadata src_owner = (settle<0>(deps), alloc_metadata{});`) is no `name(` token and no new statement.
STAGED_DECLS = ("alloc_metadata src_owner{};", "alloc_metadata stage_owner{};")
WRAP_DECLS = ("alloc_metadata src_owner{};", "mem_handle stage;")
RANGES = ('require_resolved_range("mem_copy_from_file_mapping", "destination", d, dst_offset, size);',
          'require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);')
STAGE_RANGE = 'require_resolved_range("mem_copy_from_file_mapping", "stage", stage_ptr, stage_offset, size);'
ASSERT_TERMS = ("size != 0", "d.on_device", "!s.on_device", "src.owner_metadata(&src_owner)",
                "src_owner.tier == alloc_tier::FILE_MAPPED")
STAGE_TERMS = ("!stage_ptr.on_device", "stage.owner_metadata(&stage_owner)",
               "stage_owner.tier == alloc_tier::HOST_PINNED", "stage_owner.device == dst.device()",
               "(stage_owner.role == alloc_role::STAGING || stage_owner.role == alloc_role::EXPERT_STAGING)")
QUEUE = "sycl::queue & copy_queue = file_mapping_copy_queue(dst.device(), queue);"
NOTE = "unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);"
READ = ("std::memcpy(static_cast<char *>(stage_ptr.ptr) + stage_offset, static_cast<const char *>(s.ptr) + "
        "src_offset, size);")
HOLD_DECL = "mem_copy_owners_hold hold;"
HOLD_FILL = "hold.owners = { dst, src, stage };"
SUBMIT = ('const sycl::event event = mem_copy_direct_submit(dst, dst_offset, stage, stage_offset, size, copy_queue, '
          'deps, "sycl.memcpy.mem_ops", "role=memcpy;path=file_mapping", "copy", file, line, function);')
PUBLISH = "retain_handles_until_event_or_keep(hold.owners, event);"
RETAINED = "g_stage_retained.fetch_add(1, std::memory_order_relaxed);"
TAIL = "return event; }"

STAGE_CALL = "if (!" + MINT + "(dst.device(), size, queue, &stage)) "
REFUSAL = "{ *refused = true; return sycl::event{}; }"
CLEAR = "*refused = false;"
WRAP_TAIL = ("return " + STAGED + "(dst, dst_offset, src, src_offset, size, stage, 0, queue, deps, file, line, "
             "function); }")


def production_text(raw: str) -> str:
    """`raw` as production compiles it: the lines of every planted-fault block dropped, every other line as it is."""
    resolved = resolve_mutants(raw).split("\n")
    kept = [line for line, seen in zip(raw.split("\n"), resolved) if not (line and not seen)]
    return "\n".join(kept)


# An edit to the hold's destructor outside a planted-fault block: the resolver must leave it for check() to reject.
RAW_HOLD_EDIT = ("        if (!owners.empty() && !keep_handles_after_failed_wait(owners)) {",
                 "        if (!owners.empty() && true) {")


def raw_hold_keep_in_block(raw: str) -> str:
    """`raw` with the hold's keeping statement moved into the planted-fault block before it: production would keep
    nothing a throw left, so check() must reject the resolved text. `raw` unchanged when the layout is not found."""
    head = "#endif\n" + RAW_HOLD_EDIT[0] + "\n"
    tail = "                owners.size());\n        }\n"
    at = raw.find(head)
    end = raw.find(tail, at) if at >= 0 and raw.count(head) == 1 else -1
    if end < 0:
        return raw
    end += len(tail)
    return raw[:at] + raw[at + len("#endif\n"):end] + "#endif\n" + raw[end:]


# The refusal's report moved into the planted-fault block after it: production would leave *refused false on a refusal.
RAW_REFUSAL_IN_BLOCK = ("        *refused = true;\n#if defined(GGML_SYCL_SCRATCH_MUTANTS)\n",
                        "#if defined(GGML_SYCL_SCRATCH_MUTANTS)\n        *refused = true;\n")


def raw_once(old: str, new: str):
    """An edit of the raw file that replaces `old` only where it occurs exactly once; `raw` unchanged otherwise."""
    def mutate(raw: str) -> str:
        return raw.replace(old, new) if raw.count(old) == 1 else raw
    return mutate


def raw_mutants() -> dict:
    """Edits of mem-ops.cpp as it is, planted-fault blocks included, that check() must reject once production_text has
    resolved them: the resolver hides no edit outside a block and no pinned statement moved into one."""
    return {
        "the hold's destructor edited outside a planted-fault block": raw_once(*RAW_HOLD_EDIT),
        "the hold's keeping statement moved into the planted-fault block before it": raw_hold_keep_in_block,
        "the refusal's report moved into the planted-fault block after it": raw_once(*RAW_REFUSAL_IN_BLOCK),
    }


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
    at = body.find(needle)
    # Every needle is a whole statement. One that does not start a statement has an expression folded in front of it
    # (`settle<0>(deps), <needle>`): no new statement, and a call with template arguments is no `name(` token.
    if body[at - 2:at] not in ("{ ", "; ", "} "):
        errors.append("%s: %r does not start a statement (%r is folded in front of it): a call the reviewed list "
                      "cannot see could hide there" % (what, needle, body[max(0, at - 40):at]))
        return -1
    return at


def no_wait(body: str, allowed: tuple, who: str, errors: list) -> None:
    for pattern, what in FORBIDDEN:
        found = re.search(pattern, body)
        if found:
            errors.append("no wait: %s makes %s (%r)" % (who, what, found.group(0)))
    unlisted = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body)) - set(allowed))
    if unlisted:
        errors.append("no wait: %s calls %s, outside its reviewed list (a wait could hide there)"
                      % (who, ", ".join(unlisted)))


def statements(body: str, wanted: int, who: str, errors: list) -> None:
    found = re.sub(r'"[^"]*"', '""', body).count(";")
    if found != wanted:
        errors.append("no wait: %s makes %d statements, wants %d: a call the reviewed list cannot see (template "
                      "arguments, a local's destructor) could hide in a new one" % (who, found, wanted))


def ticket_first(body: str, who: str, errors: list) -> None:
    if len(re.findall(r"\bpublish_ticket\b", body)) != 1 or not body.startswith("{ " + TICKET):
        errors.append("ownership: %s does not take its publish ticket first and hold it untouched to the return: a "
                      "graph-boundary drain could then report clear while a stage is held and not published" % who)


def check_staged(code: str, errors: list) -> None:
    fn = flat_definition(code, STAGED_HEAD)
    if not fn:
        errors.append("defined: mem-ops.cpp defines no %s with the expected parameters (wants %r)"
                      % (STAGED, STAGED_HEAD))
        return
    body = fn[len(STAGED_HEAD) - 1:]
    no_wait(body, STAGED_CALLS, "the body", errors)

    for needle in RESOLVES + (STAGE_RESOLVE,):
        find_once(body, needle, "contract", errors)
    ranges = [find_once(body, needle, "contract", errors) for needle in RANGES + (STAGE_RANGE,)]
    asserted = re.search(r"GGML_ASSERT\(([^;]*src_owner[^;]*)\);", body)
    terms = asserted.group(1).split(" && ") if asserted else []
    for term in ASSERT_TERMS + STAGE_TERMS:
        if term not in terms:
            errors.append("contract: the body's assert does not require %r" % term)
    if asserted and terms != list(ASSERT_TERMS + STAGE_TERMS):
        errors.append("contract: the body's assert is not exactly its terms joined by &&, in order (wants %r): an "
                      "added term can make the others vacuous or hide a call" % " && ".join(ASSERT_TERMS + STAGE_TERMS))
    for needle in STAGED_DECLS:
        find_once(body, needle, "no wait (a declaration as written, so its initializer can call nothing)", errors)
    queue = find_once(body, QUEUE, "copy queue", errors)
    note = find_once(body, NOTE, "note", errors)
    read = find_once(body, READ, "order (the mapping read into the stage at the caller's offset)", errors)
    decl = find_once(body, HOLD_DECL, "ownership", errors)
    fill = find_once(body, HOLD_FILL, "ownership", errors)
    submit = find_once(body, SUBMIT, "submission (the stage from the caller's offset to dst on the copy queue, behind "
                       "deps, in its own profiler row, under the caller's site)", errors)
    publish = find_once(body, PUBLISH, "ownership", errors)
    retained = find_once(body, RETAINED, "stage trace", errors)
    if min(ranges) >= 0 and read >= 0 and max(ranges) > read:
        errors.append("contract: a range is checked after the read, so the read is not guarded by it")
    if asserted and read >= 0 and asserted.start() > read:
        errors.append("contract: the caller's contract is asserted after the read")
    if min(queue, note, read, decl, fill, submit, publish, retained) < 0:
        return
    if asserted and not asserted.end() < note < submit:
        errors.append("note: the note is not made after the contract is asserted and before the submission")
    if not read < submit:
        errors.append("order: the mapping is not read into the stage before the submission")
    if not queue < submit:
        errors.append("copy queue: the queue is chosen after the submission")
    if not decl < fill < submit < publish < retained:
        errors.append("ownership: the owners are not held before the submission and published after it")
    ticket_first(body, "the body", errors)
    statements(body, STAGED_STATEMENTS, "the body", errors)
    if not body.endswith(TAIL):
        errors.append("ownership: the body does not end by returning the copy's event")
    holds = len(re.findall(r"\bhold\b", body))
    if holds != 3:
        errors.append("ownership: the body names the hold %d times, wants 3 (declared, filled, published): a write in "
                      "between can empty it while the copy runs" % holds)
    returns = len(re.findall(r"\breturn\b", body))
    if returns != 1:
        errors.append("ownership: the body returns %d times, wants 1 (its end): a return between the submission and "
                      "the publication leaves the owners unpublished" % returns)
    for name in ONCE:
        calls = len(re.findall(r"\b" + name + r"\s*\(", body))
        if calls != 1:
            errors.append("order: the body calls %s %d times, wants once" % (name, calls))


def check_mint(code: str, errors: list) -> None:
    fn = flat_definition(code, MINT_HEAD)
    if not fn:
        errors.append("defined: mem-ops.cpp defines no %s with the expected parameters (wants %r)" % (MINT, MINT_HEAD))
        return
    body = fn[len(MINT_HEAD) - 1:]
    no_wait(body, MINT_CALLS, "the stage", errors)
    if body != MINT_BODY:
        errors.append("one stage, asked once: the stage is not one alloc_pinned_stage_handle call of the size asked "
                      "for, on the copy queue, with no retry count, returned as it is (wants %r, found %r)"
                      % (MINT_BODY, body))


def check_queue_helper(code: str, errors: list) -> None:
    text = flat(code)
    at = text.find(QUEUE_HEAD)
    if at < 0 or block_at(text, at + len(QUEUE_HEAD) - 1) != QUEUE_BODY:
        errors.append("copy queue: mem-ops.cpp defines no %r choosing the destination device's queue as "
                      "mem_copy_submit does for a host source (wants %r)" % (QUEUE_HEAD, QUEUE_BODY))
        return
    # In the anonymous namespace with the hold, so a function of that name in another TU is not an ODR violation.
    for ns in re.finditer(r"namespace \{", text):
        block = block_at(text, ns.end() - 1)
        if HOLD_HEAD in block and QUEUE_HEAD in block:
            return
    errors.append("copy queue: the copy-queue helper is not in the anonymous namespace that holds the hold")


def check_wrapper(code: str, errors: list) -> None:
    fn = flat_definition(code, DEF_HEAD)
    if not fn:
        errors.append("defined: mem-ops.cpp defines no %s with the expected parameters (wants %r)" % (NAME, DEF_HEAD))
        return
    body = fn[len(DEF_HEAD) - 1:]
    no_wait(body, WRAP_CALLS, "the copy in one call", errors)
    stage = find_once(body, STAGE_CALL, "one stage, asked once (the stage of the whole size for the destination's "
                      "device on the caller's queue, inside `if (!...)`)", errors)
    if stage < 0:
        return
    if not body.startswith(REFUSAL, stage + len(STAGE_CALL)):
        errors.append("refusal: a refused stage does not set *refused and return an empty event (wants %r)" % REFUSAL)
    if body.count("*refused = true;") != 1:
        errors.append("refusal: *refused is set true somewhere other than the refused stage")
    clear = find_once(body, CLEAR, "refusal", errors)
    if clear >= 0 and clear > stage:
        errors.append("refusal: *refused is cleared after the stage is asked for")
    for needle in RESOLVES:
        find_once(body, needle, "contract", errors)
    ranges = [find_once(body, needle, "contract", errors) for needle in RANGES]
    if min(ranges) >= 0 and max(ranges) > stage:
        errors.append("contract: a range is checked after the stage is asked for, so a broken range can read as a "
                      "refusal")
    asserted = re.search(r"GGML_ASSERT\(([^;]*src_owner[^;]*)\);", body)
    terms = asserted.group(1).split(" && ") if asserted else []
    for term in ("refused != nullptr",) + ASSERT_TERMS:
        if term not in terms:
            errors.append("contract: the copy in one call does not assert %r before it asks for the stage" % term)
    if asserted and terms != ["refused != nullptr"] + list(ASSERT_TERMS):
        errors.append("contract: the copy in one call's assert is not exactly its terms joined by &&, in order: an "
                      "added term can make the others vacuous or hide a call")
    for needle in WRAP_DECLS:
        find_once(body, needle, "no wait (a declaration as written, so its initializer can call nothing)", errors)
    if asserted and (asserted.start() > stage or (clear >= 0 and asserted.start() > clear)):
        errors.append("contract: the assert comes after *refused is written or the stage is asked for")
    ticket_first(body, "the copy in one call", errors)
    statements(body, WRAP_STATEMENTS, "the copy in one call", errors)
    mints = len(re.findall(r"\b" + MINT + r"\s*\(", body))
    if mints != 1:
        errors.append("one stage, asked once: the copy in one call asks for a stage %d times, wants 1" % mints)
    if not body.endswith(WRAP_TAIL):
        errors.append("one body: the copy in one call does not end by returning the body's event for its stage at "
                      "offset 0 with the caller's queue, deps and site (wants %r)" % WRAP_TAIL)
    stages = len(re.findall(r"\bstage\b", body))
    if stages != 3:
        errors.append("one body: the copy in one call names its stage %d times, wants 3 (declared, asked for, handed "
                      "to the body)" % stages)
    returns = len(re.findall(r"\breturn\b", body))
    if returns != 2:
        errors.append("one body: the copy in one call returns %d times, wants 2 (the refusal and the body's event)"
                      % returns)


def check_hold(code: str, errors: list) -> None:
    hold = flat_definition(code, HOLD_HEAD)
    if not hold:
        errors.append("ownership: mem-ops.cpp defines no %r" % HOLD_HEAD)
        return
    if "std::vector<mem_handle> owners;" not in hold or HOLD_DTOR not in hold:
        errors.append("ownership: the hold's destructor does not keep the owners a throw left (wants %r)" % HOLD_DTOR)
    for needle in HOLD_NO_COPY:
        if needle not in hold:
            errors.append("ownership: the hold can be copied, so two copies would keep the same owners (%r)" % needle)
    no_wait(hold, HOLD_CALLS, "the hold, on every exit of the body,", errors)
    statements(hold, HOLD_STATEMENTS, "the hold, on every exit of the body,", errors)


def check(mo: str, moh: str) -> list:
    errors = []
    hpp = flat(strip_comments(moh))
    for name, decl in ((NAME, DECL), (STAGED, STAGED_DECL)):
        if decl not in hpp:
            errors.append("declared: mem-ops.hpp declares no %s with the caller-site defaults (wants %r)"
                          % (name, decl))
    if MINT_DECL not in hpp:
        errors.append("declared: mem-ops.hpp declares no %s (wants %r)" % (MINT, MINT_DECL))
    code = strip_comments(mo)
    check_staged(code, errors)
    check_mint(code, errors)
    check_queue_helper(code, errors)
    check_wrapper(code, errors)
    check_hold(code, errors)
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


FN = r"(sycl::event mem_copy_from_file_mapping_staged_async\([^)]*\) \{.*?)"
WRAP = r"(sycl::event mem_copy_from_file_mapping_async\([^)]*\) \{.*?)"
MINT_FN = r"(bool mem_copy_file_mapping_stage_alloc\([^)]*\) \{.*?)"
# The submission statement, through its closing `function);`: its own arguments hold a `;` inside a string.
SUBMIT_STMT = r"(\n    const sycl::event event =\n.*?file, line, function\);)"
NOTE_LINE = "\n    unified_cache_file_mapped_device_copy_note(static_cast<const char *>(s.ptr) + src_offset);"
READ_LINE = r"(\n    std::memcpy\(static_cast<char \*>\(stage_ptr\.ptr\)[^;]*;)"
SOURCE_RANGE = r'\n    require_resolved_range\("mem_copy_from_file_mapping", "source", s, src_offset, size\);'


def mutants() -> dict:
    return {
        # The body: no wait.
        "the deps waited on the host before the read": sub(
            FN + r"(\n    std::memcpy\()",
            r"\1\n    staged_wait_deps(deps, MEM_COPY_STAGED_WAIT_KIND_H2D_DEPS, file, line);\2"),
        "the deps waited through the static sycl::event::wait": sub(
            FN + r"(\n    std::memcpy\()", r"\1\n    sycl::event::wait(deps);\2"),
        "the deps waited in a helper": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\nstatic void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(FN + r"(\n    std::memcpy\()", r"\1\n    settle_deps(deps);\2")),
        "the copy's event waited before the return": sub(
            FN + r"(\n    return event;\n\})", r"\1\n    event.wait_and_throw();\2"),
        "the deps dropped from the copy": sub(FN + r"(stage, stage_offset, size, copy_queue, )deps,", r"\1\2{},"),
        "the copy made by mem_copy_async": sub(
            FN + r"mem_copy_direct_submit\(dst, dst_offset, stage, stage_offset, size, copy_queue, deps,"
            r".*?file, line, function\);",
            r"\1mem_copy_async(dst, dst_offset, stage, stage_offset, size, copy_queue, deps, file, line, function);"),
        "the copy counted in the other copies' profiler row": sub(
            FN + r'"role=memcpy;path=file_mapping"', r'\1"role=memcpy;path=mem_ops"'),
        "the copy names mem-ops.cpp, not its caller": sub(
            FN + r'("copy", )file, line, function\);', r"\1\2__FILE__, __LINE__, __func__);"),
        "a staged copy noted": sub(
            FN + r"(\n    unified_cache_file_mapped_device_copy_note)",
            r"\1\n    staged_copy_note(/*device_to_host=*/false);\2"),
        "a second submission of part of the stage, behind no deps": sub(
            FN + SUBMIT_STMT,
            r'\1\2\n    mem_copy_direct_submit(dst, dst_offset, stage, stage_offset, size / 2, copy_queue, {}, '
            r'"sycl.memcpy.mem_ops", "role=memcpy;path=file_mapping", "copy", file, line, function);'),
        # The body: its contract, the note and the order.
        "the tier not checked": sub(FN + r" &&\n\s*src_owner\.tier == alloc_tier::FILE_MAPPED", r"\1"),
        "the source range not checked": sub(FN + SOURCE_RANGE, r"\1"),
        "the source range checked after the read": chain(
            sub(FN + SOURCE_RANGE, r"\1"),
            sub(FN + READ_LINE,
                r'\1\2\n    require_resolved_range("mem_copy_from_file_mapping", "source", s, src_offset, size);')),
        "the stage's range not checked": sub(
            FN + r'\n    require_resolved_range\("mem_copy_from_file_mapping", "stage", [^;]*;', r"\1"),
        "a device stage accepted": sub(FN + r" && !stage_ptr\.on_device", r"\1"),
        "a stage of any tier accepted": sub(
            FN + r" &&\s*stage\.owner_metadata\(&stage_owner\) && stage_owner\.tier == alloc_tier::HOST_PINNED",
            r"\1"),
        "a stage of another device accepted": sub(FN + r" &&\s*stage_owner\.device == dst\.device\(\)", r"\1"),
        "a host-pinned weight accepted as a stage": sub(
            FN + r" &&\s*\(stage_owner\.role == alloc_role::STAGING \|\| "
                 r"stage_owner\.role == alloc_role::EXPERT_STAGING\)",
            r"\1"),
        "the caller's queue taken whatever its device": sub(
            FN + r"sycl::queue & copy_queue = file_mapping_copy_queue\(dst\.device\(\), queue\);",
            r"\1sycl::queue & copy_queue = queue;"),
        "the note dropped": sub(FN + re.escape(NOTE_LINE), r"\1"),
        "the note made after the submission": chain(
            sub(FN + re.escape(NOTE_LINE), r"\1"),
            sub(FN + SUBMIT_STMT, r"\1\2" + NOTE_LINE)),
        "the mapping read after the submission": sub(FN + READ_LINE + r"(.*?)" + SUBMIT_STMT, r"\1\3\4\2"),
        "a second read of the mapping": sub(
            FN + READ_LINE,
            r"\1\2\n    std::memcpy(stage_ptr.ptr, static_cast<const char *>(s.ptr) + src_offset, size / 2);"),
        "the read to the stage's start, not the caller's offset": sub(
            FN + r"std::memcpy\(static_cast<char \*>\(stage_ptr\.ptr\) \+ stage_offset,",
            r"\1std::memcpy(stage_ptr.ptr,"),
        "the copy from the stage's start, not the caller's offset": sub(
            FN + r"(mem_copy_direct_submit\(dst, dst_offset, stage, )stage_offset,", r"\1\g<2>0,"),
        # The body: ownership.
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
        # The hold and the copy queue.
        "the hold releases what a throw left behind": sub(
            r"(~mem_copy_owners_hold\(\) \{\n        if \(!owners\.empty\(\) && )"
            r"!keep_handles_after_failed_wait\(owners\)", r"\1true"),
        "the hold can be copied": sub(
            r"\n    mem_copy_owners_hold\(const mem_copy_owners_hold &\)\s*= delete;", ""),
        "the hold's destructor sleeps": sub(
            r"(\n                owners\.size\(\)\);\n        \})",
            r"\1\n        std::this_thread::sleep_for(std::chrono::microseconds(2000));"),
        "the copy queue always the caller's": sub(
            r"(sycl::queue & file_mapping_copy_queue\(int dst_device, sycl::queue & queue\) \{\n    return )[^;]*;",
            r"\1queue;"),
        "the copy-queue helper outside the anonymous namespace": chain(
            sub(r"\n// The queue mem_copy_submit copies a host source on[^\n]*\n"
                r"sycl::queue & file_mapping_copy_queue\(.*?\n\}\n", "\n"),
            sub(r"(\n\}  // namespace\n)",
                r"\1\nsycl::queue & file_mapping_copy_queue(int dst_device, sycl::queue & queue) {\n"
                r"    return (dst_device < 0 || queue_device_or_host(queue) == dst_device) ? queue :\n"
                r"                                                                         "
                r"queue_for_device_or_fallback(dst_device, queue);\n}\n")),
        # The stage.
        "the stage asked for with retries": sub(
            MINT_FN + r"(stage_alloc_attempt::NONTERMINAL)\)", r"\1\2, k_stage_alloc_retries)"),
        "the terminal stage, which sleeps between retries": sub(
            MINT_FN + r"return alloc_pinned_stage_handle\(", r"\1return alloc_pinned_stage_handle_terminal("),
        "the stage asked for on the caller's queue": sub(
            MINT_FN + r"file_mapping_copy_queue\(dst_device, queue\)", r"\1queue"),
        "a refused stage asked for once more": sub(
            MINT_FN + r"return (alloc_pinned_stage_handle\([^;]*\));",
            r"\1return \2 ||\n           \2;"),
        "the stage sleeps before it is asked for": sub(
            MINT_FN + r"(\n    return alloc_pinned_stage_handle)",
            r"\1\n    std::this_thread::sleep_for(std::chrono::microseconds(2000));\2"),
        # The copy in one call.
        "a refused stage aborts": sub(
            WRAP + r"\*refused = true;\n        return sycl::event\{\};",
            r'\1GGML_ABORT("[MEM-OPS] no stage for a file-mapping copy");'),
        "a refused stage is not reported": sub(WRAP + r"\n        \*refused = true;", r"\1"),
        "a refused stage returns a copy's event": sub(
            WRAP + r"(\*refused = true;\n        )return sycl::event\{\};",
            r"\1\2return mem_copy_from_file_mapping_staged_async(dst, dst_offset, src, src_offset, size, stage, 0, "
            r"queue, deps, file, line, function);"),
        "*refused never cleared": sub(WRAP + r"\n    \*refused = false;", r"\1"),
        "*refused also set on success": sub(
            WRAP + r"(\n    return mem_copy_from_file_mapping_staged_async\()", r"\1\n    *refused = true;\2"),
        "the copy in one call checks no range before its stage": sub(WRAP + SOURCE_RANGE, r"\1"),
        "the copy in one call does not check the tier before its stage": sub(
            WRAP + r" &&\n\s*src_owner\.tier == alloc_tier::FILE_MAPPED", r"\1"),
        "the note made before the stage is asked for": sub(
            WRAP + r"(\n    mem_handle stage;)", r"\1" + NOTE_LINE + r"\2"),
        "the copy in one call takes no ticket": sub(
            WRAP + r"\n    auto\s+publish_ticket\s*= begin_retained_handle_publish\(\);", r"\1"),
        "the copy in one call allocates its own stage": sub(
            WRAP + r"mem_copy_file_mapping_stage_alloc\(dst\.device\(\), size, queue, &stage\)",
            r'\1alloc_pinned_stage_handle(size, queue, dst.device(), "mem-copy-file-mapping", false, &stage, '
            r'stage_alloc_attempt::NONTERMINAL)'),
        "the copy in one call reads the mapping itself": sub(
            WRAP + r"(\n    return mem_copy_from_file_mapping_staged_async\()",
            r"\1\n    std::memcpy(stage.resolve().ptr, static_cast<const char *>(s.ptr) + src_offset, size);\2"),
        "the copy in one call hands the body another stage offset": sub(
            WRAP + r"(size, stage, )0(, queue, deps, file,)", r"\1\g<2>size\3"),
        "the copy in one call hands the body no deps": sub(
            WRAP + r"(size, stage, 0, queue, )deps(, file,)", r"\1\2{}\3"),
        "the stage dropped before the body has it": sub(
            WRAP + r"(\n    return mem_copy_from_file_mapping_staged_async\()", r"\1\n    stage = {};\2"),
        "the copy in one call asks for a second stage under another name": sub(
            WRAP + r"(\n    return mem_copy_from_file_mapping_staged_async\()",
            r"\1\n    mem_handle spare;\n"
            r"    (void) mem_copy_file_mapping_stage_alloc(dst.device(), size, queue, &spare);\2"),
        # Calls the call lists cannot see: they read `name(`, and these are `name<0>(` and a brace-initialized local.
        "the deps waited in a helper called with a template argument": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(FN + r"(\n    std::memcpy\()", r"\1\n    settle_deps<0>(deps);\2")),
        "the deps waited in the destructor of a local": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\nstruct deps_settler {\n    const std::vector<sycl::event> & deps;\n    ~deps_settler() {\n"
                r"        for (sycl::event e : deps) {\n            e.wait();\n        }\n    }\n};\n\1"),
            sub(FN + r"(\n    std::memcpy\()", r"\1\n    deps_settler settle{ deps };\2")),
        # The same, folded into a statement the body already makes, so neither the call lists nor the statement
        # count sees it.
        "the deps waited through a template call in an initializer": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(FN + r"alloc_metadata src_owner\{\};",
                r"\1alloc_metadata src_owner = (settle_deps<0>(deps), alloc_metadata{});")),
        "the deps waited in the destructor of a temporary in an added assert term": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\nstruct deps_settler {\n    const std::vector<sycl::event> & deps;\n    ~deps_settler() {\n"
                r"        for (sycl::event e : deps) {\n            e.wait();\n        }\n    }\n};\n\1"),
            sub(FN + r"(stage_owner\.tier == alloc_tier::HOST_PINNED)", r"\1\2 && (deps_settler{ deps }, true)")),
        "the body's assert reduced to its destination term": sub(
            FN + r"GGML_ASSERT\(size != 0 && ", r"\1GGML_ASSERT(d.on_device || false && size != 0 && "),
        "the copy in one call waits through a template call in its stage's initializer": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(WRAP + r"\n    mem_handle stage;",
                r"\1\n    mem_handle stage = (settle_deps<0>(deps), mem_handle{});")),
        "the copy in one call's assert reduced to its refusal term": sub(
            WRAP + r"GGML_ASSERT\(refused != nullptr && ",
            r"\1GGML_ASSERT(refused != nullptr || false && refused != nullptr && "),
        # The same, folded in front of a statement the body already makes, or added to the hold's destructor.
        "the deps waited through a template call folded in front of the note": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(FN + r"(\n    )(unified_cache_file_mapped_device_copy_note\()", r"\1\2settle_deps<0>(deps), \3")),
        "the copy in one call waits through a template call folded in front of *refused = false": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(WRAP + r"(\n    )(\*refused = false;)", r"\1\2settle_deps<0>(deps), \3")),
        "the hold's destructor waits through a template call": chain(
            sub(r"(\nstruct mem_copy_owners_hold \{)",
                r"\ntemplate <int N> static void settle_deps(const std::vector<sycl::event> & deps) {\n"
                r"    for (sycl::event e : deps) {\n        e.wait();\n    }\n}\n\1"),
            sub(r"(\n                owners\.size\(\)\);\n        \})", r"\1\n        settle_deps<0>({});")),
    }


def hpp_mutants() -> dict:
    return {
        "the declaration dropped": sub(r"sycl::event mem_copy_from_file_mapping_async\([^;]*;\n", ""),
        "the declaration without its caller-site defaults": sub(
            r"(sycl::event mem_copy_from_file_mapping_async\([^;]*?const char \*\s+file)\s*= __builtin_FILE\(\)",
            r"\1"),
        "the body's declaration dropped": sub(r"sycl::event mem_copy_from_file_mapping_staged_async\([^;]*;\n", ""),
        "the body's declaration without its caller-site defaults": sub(
            r"(sycl::event mem_copy_from_file_mapping_staged_async\([^;]*?const char \*\s+file)\s*= __builtin_FILE\(\)",
            r"\1"),
        "the stage's declaration dropped": sub(r"bool mem_copy_file_mapping_stage_alloc\([^;]*;\n", ""),
    }


def benign() -> dict:
    # Edits the contract must accept: the forbid-list reads comment-stripped text, and clang-format may wrap a call.
    return {
        "a comment in the body that names wait() and sleep_for": sub(
            FN + r"(\n    mem_copy_owners_hold hold;)", r"\1\n    // nothing here may wait() or sleep_for a stage\2"),
        "a comment in the copy in one call that names GGML_ABORT and wait()": sub(
            WRAP + r"(\n    \*refused = false;)", r"\1\n    // a refusal is no GGML_ABORT, and nothing may wait()\2"),
        "the submission wrapped another way": sub(
            r"mem_copy_direct_submit\(dst, dst_offset, stage, stage_offset, size, copy_queue, deps, "
            r"\"sycl\.memcpy\.mem_ops\",\n\s*",
            'mem_copy_direct_submit(\n        dst, dst_offset, stage, stage_offset, size, copy_queue, deps, '
            '"sycl.memcpy.mem_ops", '),
    }


def self_test(raw: str, moh: str) -> int:
    failed = 0
    mo = production_text(raw)
    for name, mutate in raw_mutants().items():
        mutated = mutate(raw)
        if mutated == raw:
            print("self-test FAIL: raw mutant '%s' did not apply" % name)
            failed += 1
        elif not check(production_text(mutated), moh):
            print("self-test FAIL: raw mutant '%s' was not caught" % name)
            failed += 1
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
              (len(raw_mutants()) + len(mutants()) + len(hpp_mutants()), len(benign())))
    return failed


def main() -> int:
    raw = MO.read_text()
    moh = MOH.read_text()
    if "--self-test" in sys.argv and self_test(raw, moh) != 0:
        return 1
    errors = check(production_text(raw), moh)
    for e in errors:
        print("FAIL: " + e)
    if errors:
        return 1
    print("file-mapping copy source contract: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

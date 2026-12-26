#!/usr/bin/env python3
"""The MoE pointer-table lease census (docs/backend/sycl-memory-design.md, "Pointer-table lease census"), pinned in
source.

A kernel that reads an expert pointer table reads raw device pointers, so every expert the table names must stay leased
until that kernel is done. The census grades every path that publishes or drops the leases of a weight extra's table
(P rows) and every kernel that reads expert storage through a table of pointers, wherever the table is built: the
extra's table, a record built from the extra's leases, or a host vector built from a route's own leases (R rows). This
contract pins, in text with comments and the insides of string literals blanked, matching anchors with any whitespace
between tokens:

  - the setter: its stream is a `sycl::queue &`; outside graph recording, the statement right after `take_all()`, with
    no condition of its own inside `if (!active_leases.empty())`, publishes the replaced leases with `_or_keep` behind
    a barrier on that stream, under a restore guard armed before the barrier and dismissed after the publication, in
    room reserved before the append, and the guard's body is pinned whole; under recording, a copy of the new leases
    goes to the graph sink. Its two callers pass `ctx.stream()`, they and the lease-bag replacement seam are its only
    callers, and the update function never reassigns its stream after declaring it;
  - the writers: the count of the lease bag's code sites in each of ggml-sycl.cpp, common.cpp, common.hpp and mmvq.cpp;
  - the table sources: the set of ggml-sycl.cpp functions that return a table (`const void * const *` or
    `moe_retained_pointer_table`), and each one's code-site count, so a new reader that takes a table from an upload,
    the query or one of their wrappers turns this red;
  - the table takers: the set of functions declared in a production header under ggml/src/ggml-sycl/ with a
    pointer-table parameter (`const T * const *` or `const T * const name[]`, T a plain or qualified type name), and
    each one's call count in ggml-sycl.cpp, template arguments allowed, those with no caller included, so a new kernel
    fed a table that an existing reader already holds turns this red;
  - the readers: the counts of `moe_ptrs_ptr(` sites, of dispatch-bundle snapshots, and of the snapshot and getter
    sites that read a table, each snapshot followed by a vector retain (`retain_handles_until_event`) and each call of
    the cached bundle's getter by the shared retain, in its window, which runs from the site to the next site of the
    same kind or to the closing brace of the innermost block that holds it (where its handles leave scope), whichever
    comes first; a block that no brace closes before the end of the file fails;
  - R1, the prompt MMVQ entry `ggml_sycl_mul_mat_id_vec_q`, dispatches only the table its one caller uploads: the caller
    returns before the call when the upload gave it no table, the entry refuses a null table before anything is queued
    and never replaces the one it is handed, and mmvq.cpp has no `moe_ptrs_ptr(` site and no call of the update
    function. The entry takes the table's cached bundle into its one `moe_ptr_table_bundle_hold`, declared in the body's
    own block after the stream is read, directly before the compact build's `allow_compact_alloc`, with no read of
    `expert_ptrs` between its binding and the hold, and names `retained_expert_ptrs` only at its null refusal, its
    `use_ptr_table` term and that binding. From the hold to the hand-off the entry has five `return false;` (the
    refusals the census traced, which leave through the hold's destructor) and no `return true;`, `throw`, `goto` or
    `co_return`, and calls no getter, shared retain or `hold_until`. The hand-off, `table_done` bound to a barrier on
    the stream and then `table_hold.hold_until(table_done);`, is in the body's own block; after it the snapshot of the
    compact list is retained to `table_done`, and `return true;` is the last statement;
  - R5d is unreachable: its read sits in the `else` of an `if` nested inside an `if` on the same `const` condition;
  - R12, the MMID direct route: its table handle and operand leases go into its own owner, which its admission bundle
    holds until the terminal host task releases it;
  - R13, the prompt oneDNN batched executor (the WOQ repacks and the f16 dequants): its experts' route leases move into
    `active_experts`. A lease hold, whose type is defined right after the first-submission mark and whose object is
    declared after `active_experts`, the scratch claim and `gemm_events`, retains them on any exit that has not held
    them, an exception included: to a barrier behind the submitted GEMMs, published with `_or_keep`, and kept with
    `keep_handles_after_failed_wait` when that throws; its constructor reserves room for every lease, so gathering them
    in its destructor never allocates, and no call grows `active_experts` after the mark. The success path retains them
    to the done marker, after the prompt-down release. The count of the executor's `return` and `throw` statements after
    its first repack is the set of exits the census traced;
  - R5b's retention guard, whose destructor drains the stream: the code sites of its type outside its own definition,
    per enclosing definition, are R5b's one object and nothing else, so none sits in R13's executor or R8-R10's readers;
  - R8, R9 and R10, the three default decode readers: each dispatch statement is directly preceded, in its own block,
    by one `moe_ptr_table_bundle_hold` per table the reader dispatches (R9 has two), each on the weight whose table it
    reads and on `ctx.stream()`, so each table's cached bundle is taken before anything is queued. In each one's
    window, from the end of its dispatch statement to the `if` on the dispatch's result, the last statement is a block
    opened by a bare `{` that holds exactly this: `table_done`, the dispatch's event or a barrier on `ctx.stream()`
    when the dispatcher set none, then each hold's `hold_until(table_done)`. What precedes that block in the window
    closes every brace it opens and holds no `return`, `throw`, `goto`, `break` or `continue`; the window holds no
    getter call, snapshot or retain; and the dispatch is handed the event pair that `table_done` reads. Their
    dispatchers in mmvq.cpp submit on `ctx.stream()`, and retain or snapshot nothing outside R9's prepack arm;
  - R5a, the BF16 direct route, the same way: its profiled submit statement is directly preceded by its hold, and in
    its window, from the end of that statement to the `if` on the submit's result, the last statement is
    `table_hold.hold_until(kernel_event);`, under the same rules for what precedes it and what else the window holds;
    the submit statement's lambda hands the submitter `&last` and returns `last`, so `kernel_event` is the submitter's
    own event. R5a's snapshot and its retain after the refusal stay as they were;
  - R2, the planned prompt batch, the way R8 is held: its dispatch statement is directly preceded by its hold, on `src0`
    and `ctx.stream()`, and in its window, from the end of that statement to `if (!batched_ok) {`, the last statement is
    a block opened by a bare `{` that binds `table_done` to `completion_event`, or to a barrier on `ctx.stream()` when
    the dispatcher set none, and hands it to `table_hold.hold_until`, under the same rules for what precedes it and what
    else the window holds; the dispatch is handed `&completion_event, &completion_event_set`;
  - the table readers' hold, `moe_ptr_table_bundle_hold`: one definition, in common.hpp, whose constructor takes the
    table's cached bundle, whose `hold_until` publishes a copy of it with `retain_shared_handles_until_event_or_keep`
    and only then marks it held, and whose destructor, on any exit that has not held, an exception included, holds it to
    a barrier on its queue and keeps it with `keep_shared_handles_after_failed_wait` when that throws; no host wait in
    it, one handler; its code sites outside its definition, per file and enclosing definition, are R5a's one,
    ggml_sycl_mul_mat_id's five (R8's, R9's two, R10's and R2's) and the MMVQ entry's one (R1's), in every production
    source and header under ggml/src/ggml-sycl/ (its tests/ excluded); common.hpp calls the cached bundle's getter only
    in the hold's constructor, beside the getter's declaration, and no source or header there other than ggml-sycl.cpp
    calls it;
  - the cached bundle's builder: after the bag's leases and the table's handle, it takes every handle in the extra's
    slots (`moe_expert_handles`) that has identity, so the bundle holds every expert the table names, not only the
    latest upload's;
  - the slots' writers: the count of `moe_expert_handles` code sites in each of ggml-sycl.cpp, common.hpp, common.cpp
    and mmvq.cpp, and none in any other production header; in each production function that writes a slot, a call
    that drops the cached bundle; and the text of each site outside those functions, from the `;`, `{` or `}` before
    it to the next one, so a read made a write in place (a copy made a move, a `const &` made mutable) turns this red;
  - R3b, the XMX sorted path's per-expert fallback, is removed: `try_xmx_sorted_moe` takes no cache view (`get_view(`),
    reads no storage-record payload by expert (`expert_ptrs_host[e]`) and calls no
    `ggml_sycl_xmx_moe_dispatch_expert_ptr_table(`, no `moe_xmx::launch_xmx_moe_gemm_*`, `extract_q8_0_scales(` or
    `stream_dma(`; after its last fused attempt (`try_fused_xmx_moe_mxfp4_soa(`) it refuses with
    `reject_xmx("per-expert-fallback-removed"); return fail_and_cleanup();` directly before the `#else` of its XMX
    arm, so nothing runs after the refusal;
  - R3's work hold: an `xmx_moe_work_hold`, defined once before `fail_and_cleanup`, takes the batch's leases and each
    scratch owner as `allocate_owned_scratch` makes it, and its destructor keeps them
    (`keep_handles_after_failed_wait`) when an exception leaves the function;
  - R3's failing exits, all after the token sort was queued: `fail_and_cleanup` is exactly the publication of the work
    hold's handles with `retain_handles_until_event_or_keep` behind `stream->ext_oneapi_submit_barrier()`, then
    `cleanup_all();` and `return false;`; `scatter_and_cleanup`, defined after it, has no `return false;` and leaves
    its failed scatter wait through `return fail_and_cleanup();`; the function calls `cleanup_all` twice only, so
    nothing else releases the scratch; and after the token sort is queued its one `return false;` is
    fail_and_cleanup's.

A new writer of the bag or of a slot, a new caller of a table source or a table taker, a new table taker, a table read
or built in mmvq.cpp, a call of the MMVQ entry without its caller's null check, a dropped retain, a new exit in R13's
executor or between R1's hold and its hand-off, a condition or an exit put before R2's, R5a's or one of R8-R10's hold
statements, a hold taken after the dispatch or the compact build, on another weight or in a block of its own, a retain
or snapshot added to R8-R10's dispatchers, or a change to R13's lease hold or to the table readers' hold type turns this
red: grade the change in the census, then update the pin it tripped. The forms read are a `retain_handles_until_event`
call or a dispatch-bundle snapshot, whatever then holds the snapshot's handles, in the three dispatcher bodies in
mmvq.cpp; a catch, or a call of `drain_submitted_phases`, `retain_expert_leases_until`, `retain_handles_until_event`,
`retain_handles_until_event_or_keep` or `keep_handles_after_failed_wait`, in R13's executor; an object of R5b's guard
type in any function of ggml-sycl.cpp; and an object of the table readers' hold type in any function of a production
source or header under ggml/src/ggml-sycl/.

--self-test applies in-memory mutants to the real sources and requires each to fail at its named check, applies benign
edits (re-alignment, re-wrap, comments, log strings) that must pass every check, and requires the unmutated tree to
pass and every check to be the named check of at least one mutant. A case whose precondition text is gone is reported
by name; the others still run.

LIMITS (named, not pinned):
  - Queue identity is checked through the setter callers' arguments, each decode dispatcher's `stream = ctx.stream()`
    declaration and each held reader's hold (its `*ctx.stream()` argument, and the hold's binding of the queue it is
    handed), not per submission, and not for the other readers. R1's hold is on `*ctx.stream()` and its hand-off's
    barrier on `stream`, the entry's `ctx.stream()` read before the hold; that both name the one queue `ctx.stream()`
    returns (common.hpp) was read, and is not pinned. That the event a decode dispatcher, or R2's, hands back completes
    after each of its kernels that reads the table was read in mmvq.cpp, and is not pinned. Nor is R5a's in
    moe-bf16-direct.cpp: each token chunk's launch depends on the one before it and the last one's event is the one
    handed out, and a refused submit enqueues nothing and leaves the event default.
  - R2's, R5a's, R8-R10's and R14's windows, and R1's from its hold to its hand-off, are read for braces and exit
    words, not as control flow: a `?:` that picks another event inside the hold statement is not seen. In R1's window
    only `return false;`, `return true;`, `throw`, `goto` and `co_return` are read: a `return` of anything else, such
    as those of the environment-reading lambdas of the validation block, is not counted, and neither is a new exit that
    returns a computed value. A call that throws between a dispatch and its hold statement, or anywhere in R1's window,
    or inside the dispatch statement itself (a launch after the first one fails, the profiler's record of the event),
    leaves through the holds' destructors, which `bundle-hold` pins: a throw is covered, not traced.
  - That R1's hand-off follows every submission that reads the table is pinned only through its window: the five
    refusals the window must hold include the three in the kernel switch, and the hand-off is in the body's own block,
    so it follows the switch. A submission that reads the table, added after the hand-off and before `return true;`, is
    not seen.
  - R1 also runs under graph recording, where its hold's barrier and publication are recorded:
    `retain_shared_handles_until_event_or_keep`, like the vector retain the entry's success path used before, hands the
    bundle to the recorded graph's retention (`publish_handles_until_event`, mem-handle.cpp). That was read, and is not
    pinned. R2 and R5c do not run under recording.
  - R5a's snapshot retain after the refusal publishes its vector by value, so a throw from it drops the snapshot's
    copies. The bag's leases and the table's handle stay under the held bundle; the ids' handle is the ids tensor's
    own storage, freed only by its buffer context's destructor after that buffer's stream wait. Two premises, not
    traced: the buffer's stream is the queue the reader submits on, and a scoped stage publication of an ids tensor's
    `data_handle` is released only behind a wait.
  - A slot writer is pinned per function: a production function that writes a slot must call one of the functions
    that drop the cached bundle somewhere in its body, not on the path of each write. A writer in a new function is
    seen through the per-file site count or the header count; one in a production source file other than
    ggml-sycl.cpp, common.cpp and mmvq.cpp is not seen. A site outside the writers is pinned by its text, not by what
    its callee does: a callee handed a slot that came to write through its parameter (today only the loan fixture's
    `leases_device_entry`, test only, which takes it by `const &`), or a `const_cast` of a `const &` bound at a pinned
    site, is not seen. The pin is each statement's whole text: renaming any name in it or adding a clause to the
    condition it sits in turns slot-reads red with no slot touched; check that the new text reads, not writes, and copy
    it into SLOT_READ_FORMS.
  - Two concurrency premises, not traced: the builder reads the slots under the bundle mutex, which most slot writes do
    not take (the bag's writers do), and no slot write runs while the builder reads; and no other thread writes a slot
    between a reader's hold declaration and its dispatch's last read of the table, or the bundle the hold took could
    miss an expert the dispatched kernel reads. The reader's own thread writes none before the dispatch returns: the
    hold directly precedes the dispatch (in R1, the compact build), and the dispatchers and the MMVQ entry write no slot
    (mmvq.cpp's one slot site is a pinned read). One it writes after that, with the kernel still queued, changes nothing
    the kernel reads: every write of the table's contents (P1's and P2's uploads, the in-place fill of
    ggml_sycl_ensure_moe_ptr_table) is queued on ctx.stream(), the in-order stream the kernel is on, so it runs after
    the kernel; a table moved to a new allocation retires the old one behind a barrier on that stream; and a slot
    cleared with no upload leaves the table naming what the bundle holds. Both premises rest on slot writes running on
    the thread that runs the ops or at graph and model boundaries (a loan after synchronize's stream wait, an evict
    between graphs: the premise comment at the head of ggml_sycl_drop_lent_expert_views).
  - The setter's exception exit is pinned by text: the reserve before the append, the restore guard armed before the
    barrier and dismissed after the `_or_keep` publication, and the restore's body. That the restore never allocates
    rests on that reserve and on `mem_handle`'s nothrow move, not on a measurement. The mock measures the
    publication's throw only, because the barrier's has no injection point. The bundle mutex the setter takes, and
    under which the restore runs, is not pinned: a setter that no longer takes it, or releases it before its arms,
    passes.
  - The snapshot check matches any retain text of its kind within its window: a retain of an empty or of another vector
    or bundle passes, except in R2's, R5a's and R8-R10's windows, which hold no retain and whose hold statement is
    pinned whole. R5a's snapshot is graded like any other. A snapshot whose handles move to an outer block and are
    retained after its own block closes, or that sits in braces of its own (an initializer list), is reported as not
    retained, as is a getter call written inside its retain's argument list: the retain's name lies before the getter's
    window.
  - A retain spelled other than `retain_handles_until_event` (`local_temps.add`, an owner bundle) is not seen as a
    retain. In R8-R10's dispatcher bodies, such a retain of a snapshot's handles is seen through the snapshot; one of
    handles taken otherwise (the table's leases copied from the extra) is not.
  - A renamed P10 function, or a writer that reaches the bag through a reference bound elsewhere, is seen only through
    the per-file site count; a writer in a file not read here is not seen at all. A new write through P10's own bag
    reference (P10 has no cover of its own already) is not seen.
  - Table sources are discovered in ggml-sycl.cpp only, by their return type, and table takers in the production
    headers only, by a parameter `const T * const *` or `const T * const name[]`, T a plain or qualified type name. A
    reader that gets a table from a function of another file or of another return type (a record, a ring), or of the
    same type spelled otherwise (`auto`, an alias, `const void **`), returned through an out-parameter or carried in a
    struct member (the bench argument structs in `ggml-sycl-bench.hpp`; `gate_ptrs` and `up_ptrs` of R9's prepack
    request `mxfp4_moe_gateup_prepack_request`, mmvq.hpp 347-348, built only in mmvq.cpp), is not seen, nor is a taker
    whose parameter is spelled otherwise (an alias, `const T **`, east const `T const * const *`, an unnamed array
    `const T * const []`, a template parameter, a template-id pointee) or whose pointee is a built-in type of several
    words (`long long`, `unsigned long long`; one word after `signed`, `unsigned` or `struct` is read).
    `ggml_sycl_moe_decode_direct_decide`'s out-parameter is today's instance of the out-parameter form. Once such a
    wrapper has a row, a later caller of the wrapper is not seen.
  - A table taker's calls are counted in ggml-sycl.cpp only; a call in another file, or through a function pointer,
    is not seen.
  - R13's exit count counts the executor's own `return` and `throw` statements, not calls that can throw: an exception
    from a call unwinds through the lease hold, which the chain pins by its text; that the hold's room suffices rests
    on `active_experts` not growing after the first submission (its only `push_back` is in the per-expert route loop,
    before the first-submission mark), which is pinned as no `push_back`, `emplace_back`, `emplace`, `insert`,
    `resize` or `assign` called on `active_experts` by name after the mark: growth through a reference to it, through
    another function, by `std::back_inserter(active_experts)`, by `swap` or by assigning the whole vector is not seen,
    and a new throwing call is not seen.
  - R13's pins say that each retain is there, not that the leases are still held when it runs: a clear or reset of a
    lease before it (`active_experts.front().lease = {};`, or `active_experts.clear();` before `done`) is not seen.
  - The held readers' pins (R1, R2, R5a, R8-R10 and R14) say that each hold is declared and handed its event, not
    that it still holds the bundle when it is handed it: a write of a hold's members in the window
    (`table_hold.held = true;`, `table_hold.bundle.reset();`) is not seen.
  - `moe_ptr_table_bundle_hold`, R1's, R2's, R5a's, R8-R10's and R14's cover, is pinned by `bundle-hold`. Any other
    cover that runs as the destructor of an object of a type other than R5b's guard is not seen when that type is
    defined outside the reader, nor when a type defined inside it waits or retains without a catch or a call of a
    name R13_WORDS counts (`~guard() { stream->wait(); }`). In R8-R10's dispatcher bodies, a cover other than a
    `retain_handles_until_event` call or a snapshot (a wait, a guard of another type, a `local_temps.add` of handles
    no snapshot took) is not seen.
  - An assignment to the update function's stream through an alias (`std::swap`, a pointer to it) is not seen.
  - The R5d pin and the snapshot window read braces, not the preprocessor: an `#if` around the inner `if` is not
    seen. An `#if`/`#else` pair of openers after a snapshot in a nested block carries the window past that block, to
    a brace of an enclosing one, and is not seen. In a function body at file scope the pair, like any unclosed
    opener, leaves no brace to close the body before the end of the file and fails the snapshot check.
"""
import re
import sys
import time

from sycl_gate import ROOT, match_close, norm, views

FILES = {
    "gs": "ggml/src/ggml-sycl/ggml-sycl.cpp",
    "mmvq": "ggml/src/ggml-sycl/mmvq.cpp",
    "common_cpp": "ggml/src/ggml-sycl/common.cpp",
    "common_hpp": "ggml/src/ggml-sycl/common.hpp",
}
# The production headers are loaded too, each under "hdr:" + its path; the ones under tests/ are not production.
HEADER_DIR = "ggml/src/ggml-sycl"
HEADER = "hdr:"
# The backend's other production sources, each under "src:" + its path: only bundle-hold reads them.
SOURCE = "src:"
DOC = "docs/backend/sycl-memory-design.md"
REGRADE = "if you added the retain, regrade the row in %s and update this pin" % DOC
NEW_SITE = ("A new site of a production path is a reader or writer: give it a census row and a cover; a test-only or "
            "probe site is counted too, named in the comment above the count. Log strings and comments are not "
            "counted.")

_BARE = {}


def bare_of(text: str) -> str:
    """`text` with comments and the insides of string and character literals blanked, every offset kept. Computed once
    per text: the unmutated files are shared by every self-test case, and each case drops its mutated texts after it
    runs (forget_except)."""
    got = _BARE.get(text)
    if got is None:
        got = _BARE[text] = views(text)[1]
    return got


def forget_except(keep: set) -> None:
    """Drop every memo entry whose text is not in `keep`, so the self-test holds the views of the unmutated texts
    and of one case at a time."""
    for memo in (_BARE, _TAKERS):
        for text in [text for text in memo if text not in keep]:
            del memo[text]


def path_of(key: str) -> str:
    for prefix in (HEADER, SOURCE):
        if key.startswith(prefix):
            return key[len(prefix):]
    return FILES[key]


_TOKEN_RE = re.compile(r"\w+|\S")


def word(name: str) -> str:
    """`name` with no word character before it. The pattern opens with the literal and checks the boundary with a
    lookbehind, so the regex engine finds candidates by its literal search: a leading \\b scans ~10x slower."""
    return r"%s(?<!\w%s)" % (re.escape(name), re.escape(name))


def flex(text: str) -> str:
    """A regex for `text` that allows any whitespace between tokens (none needed between punctuation), so a clang-format
    re-alignment or re-wrap does not move the match."""
    tokens = _TOKEN_RE.findall(text)
    out = []
    for i, token in enumerate(tokens):
        if i:
            word_pair = re.match(r"\w", tokens[i - 1][-1]) and re.match(r"\w", token[0])
            out.append(r"\s+" if word_pair else r"\s*")
        out.append(word(token) if i == 0 and re.match(r"\w", token[0]) else re.escape(token))
    return "".join(out)


def calls(name: str) -> str:
    """A call or declarator of `name`, with or without template arguments (`name<4, 4>(`)."""
    return word(name) + r"\s*(?:<[^;{}()]*?>\s*)?\("


def count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text))


def load() -> dict:
    sources = {}
    for key, rel in FILES.items():
        path = ROOT / rel
        sources[key] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    base = ROOT / HEADER_DIR
    named = {ROOT / rel for rel in FILES.values()}
    for path in sorted(base.rglob("*")):
        if "tests" in path.relative_to(base).parts:
            continue
        if path.suffix in (".hpp", ".h"):
            sources[HEADER + path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8", errors="replace")
        elif path.suffix == ".cpp" and path not in named:
            sources[SOURCE + path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8", errors="replace")
    return sources


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def definition(text: str, signature: str, where: str):
    """(head, body) of the one definition whose start matches the regex `signature`, both in the bare view: `head` runs
    from the signature to its `{`, and the body spans the braces."""
    bare = bare_of(text)
    found = list(re.finditer(signature, bare))
    assert found, "%s: no definition matches %r" % (where, signature)
    assert len(found) == 1, "%s: %r matches %d times, want 1" % (where, signature, len(found))
    open_at = bare.find("{", found[0].end() - 1)
    close_at = match_close(bare, open_at) if open_at >= 0 else -1
    assert close_at > open_at, "%s: no balanced body after %r" % (where, signature)
    return bare[found[0].start():open_at], bare[open_at:close_at + 1]


def check_sources(src):
    missing = [path_of(key) for key, text in src.items() if not text and not key.startswith(SOURCE)]
    assert not missing, "pinned sources not found or empty: %s" % ", ".join(missing)
    assert any(key.startswith(HEADER) for key in src), "no production header found under %s" % HEADER_DIR


SETTER_SIG = r"static\s+void\s+ggml_sycl_set_moe_ptr_table_leases\s*\("
UPDATE_SIG = word("bool") + r"\s+ggml_sycl_update_moe_ptr_table\s*\(\s*ggml_backend_sycl_context\s*&"
UPLOAD_SIG = r"static\s+const\s+void\s*\*\s*const\s*\*\s*ggml_sycl_upload_moe_transient_ptr_table\s*\("
SNAP = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle"
SNAP_DEFINITION = flex("std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(const")
SNAP_FIXTURE = flex("ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(&extra, 0, true, true)")
CACHED_SNAP = "ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle"
CACHED_SNAP_DEFINITION = flex(
    "std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(const")
CACHED_SNAP_INNER = flex(
    "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(extra, device, false, false, moe_dispatch_bundle_dedup::NONE)")
R5D_READ = flex("expert_ptrs_dev = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device));")

# The setter's whole tail after its recording arm, normalized: a restore guard is armed before the barrier, the old bag
# is taken after the barrier and, as the very next statement, published behind it with _or_keep, which leaves the
# vector whole on a throw; the guard is dismissed only after that publication, so a throw from the barrier or the
# publication puts the old and the new leases back in the bag. Nothing else touches the bag on that path.
SETTER_TAIL = ("return; } if (!active_leases.empty()) { std::vector<ggml_sycl::mem_handle> old_leases; "
               "moe_lease_bag_restore_on_throw restore{ active_leases, leases, old_leases }; const sycl::event "
               "replaced = stream.ext_oneapi_submit_barrier(); old_leases = active_leases.take_all(); "
               "ggml_sycl::retain_handles_until_event_or_keep(old_leases, replaced); restore.dismissed = true; } "
               "active_leases.assign(std::move(leases)); }")
# the reference, the reserve's size(), push_back (recording arm), empty(), the restore's binding, take_all(), assign()
SETTER_BAG_USES = 7
# Room for the table's handle and every old lease beside the new ones, made before the append and before either arm, so
# the restore guard puts the leases back without allocating.
SETTER_RESERVE = ("leases.reserve(leases.size() + 1 + active_leases.size()); ggml_sycl_append_moe_dispatch_handle("
                  "leases, extra->weight().moe_expert_ptrs_handle[device]); if (g_ggml_sycl_graph_recording) {")
# The restore guard's whole body, normalized: it moves the bag's leases and the taken ones into the new leases' vector,
# whose room the setter reserved, and assigns that back to the bag.
RESTORE_DEF = r"struct\s+moe_lease_bag_restore_on_throw\s*\{"
RESTORE_BODY = ("{ ggml_sycl::moe_lease_bag & bag; std::vector<ggml_sycl::mem_handle> & fresh; "
                "std::vector<ggml_sycl::mem_handle> & taken; bool dismissed = false; ~moe_lease_bag_restore_on_throw() "
                "{ if (dismissed) { return; } std::vector<ggml_sycl::mem_handle> held = bag.take_all(); "
                "for (ggml_sycl::mem_handle & lease : held) { fresh.push_back(std::move(lease)); } "
                "for (ggml_sycl::mem_handle & lease : taken) { fresh.push_back(std::move(lease)); } taken.clear(); "
                "bag.assign(std::move(fresh)); } }")
# The struct, its destructor's name and the setter's object. The restore writes the bag through a bound reference,
# which BAG_SITES cannot see, so a second user of the type trips this count instead.
RESTORE_SITES = 3
RECORDING_ARM = ("if (g_ggml_sycl_graph_recording) { if (!leases.empty()) { std::vector<ggml_sycl::mem_handle> "
                 "graph_leases = leases; ggml_sycl::retain_handles_until_event(std::move(graph_leases), "
                 "sycl::event{}); } for (auto & lease : leases) { active_leases.push_back(std::move(lease)); } "
                 "return; }")


def check_setter_ref(src):
    head, _ = definition(src["gs"], SETTER_SIG, "gs setter")
    assert re.search(r"std::vector<ggml_sycl::mem_handle>\s+leases\s*,\s*sycl::queue\s*&\s*stream\s*\)\s*$", head), \
        "gs setter: the stream parameter is no longer `sycl::queue & stream`: %r" % head[-120:]


def check_setter_retain(src):
    _, text = definition(src["gs"], SETTER_SIG, "gs setter")
    n = norm(text)
    assert n.endswith(SETTER_TAIL), \
        "gs setter: the tail after the recording arm is no longer the restore guard, the stream barrier, take_all() " \
        "then, as the next statement and with no condition, the _or_keep publication behind that barrier, and the " \
        "guard's dismissal; it reads: %r" % n[-400:]
    assert n.count("active_leases") == SETTER_BAG_USES, \
        "gs setter: the bag is used %d times, the census counts %d (a new use can drop leases)" % (
            n.count("active_leases"), SETTER_BAG_USES)
    assert SETTER_RESERVE in n, \
        "gs setter: the room for the old leases beside the new ones is no longer reserved before the append and the " \
        "arms, so the restore guard could allocate on a throw"
    got = count(word("moe_lease_bag_restore_on_throw"), bare_of(src["gs"]))
    assert got == RESTORE_SITES, \
        "gs: moe_lease_bag_restore_on_throw has %d code sites, the census counts %d (the struct, its destructor and " \
        "the setter's object); a new user writes the bag through a reference the bag-site count cannot see" % (
            got, RESTORE_SITES)
    _, body = definition(src["gs"], RESTORE_DEF, "gs restore guard")
    assert norm(body) == RESTORE_BODY, \
        "gs restore guard: its body is no longer the census's (the bag's and the taken leases moved into the " \
        "reserved vector, then assigned back); it reads: %r" % norm(body)


def check_setter_recording(src):
    _, text = definition(src["gs"], SETTER_SIG, "gs setter")
    assert RECORDING_ARM in norm(text), \
        "gs setter: the recording arm no longer hands a copy of the new leases to the graph sink before keeping them"


def check_setter_callers(src):
    _, upload = definition(src["gs"], UPLOAD_SIG, "gs upload")
    assert re.search(r"sycl::queue\s*&\s*q\s*=\s*\*\s*ctx\.stream\(\)\s*;", upload), \
        "gs upload: `sycl::queue & q = *ctx.stream();` is gone"
    assert re.search(flex("ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(leases), q);"), upload), \
        "gs upload: the setter call no longer passes q"
    _, update = definition(src["gs"], UPDATE_SIG, "gs update")
    assert re.search(flex("sycl::queue * stream = ctx.stream();"), update), \
        "gs update: `sycl::queue * stream = ctx.stream();` is gone"
    assert re.search(flex("ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(table_leases), *stream);"),
                     update), "gs update: the setter call no longer passes *stream"
    got = count(calls("ggml_sycl_set_moe_ptr_table_leases"), bare_of(src["gs"]))
    assert got == 5, "gs: the setter has %d code sites, the census counts 5 (definition, two callers, and the two " \
        "calls of the private test test_moe_ptr_table_replace_leases, which publishes nothing outside the host mock " \
        "and has no P row). A new caller publishes leases: give it a P row in %s, hand the setter ctx.stream() so " \
        "P3's barrier is on the readers' queue, then change the count." % (got, DOC)


def check_update_stream(src):
    _, update = definition(src["gs"], UPDATE_SIG, "gs update")
    decls = list(re.finditer(flex("sycl::queue * stream = ctx.stream();"), update))
    assert len(decls) == 1, "gs update: the stream is declared %d times, want 1" % len(decls)
    after = update[decls[0].end():]
    found = re.search(r"\bstream\s*(?:[-+*/%|&^]|<<|>>)?=(?!=)", after)
    assert found is None, "gs update: the stream is assigned after its declaration: %r" % after[
        max(0, found.start() - 60):found.end() + 40]


# The lease bag `moe_expert_ptrs_leases`, code sites per file. Writers are publication rows of the census:
#   gs 16: P5's take_key in ggml_sycl_drop_lent_expert_views; P11's clear in
#          ggml_sycl_release_stale_materialization_handles; the setter (P1-P4: take_all, assign, push_back); P10's
#          remove_if in ggml_sycl_release_moe_ptr_table_leases_for_layout; and, test only, the take_all of
#          ggml_sycl_retain_moe_ptr_table_leases_until_event, the fixture's drop_records clear and the clear in
#          test_moe_ptr_table_dispatch_bundle_retains_table_compact_missing (7). The rest read (10): the snapshot
#          helper, the graph preload's lease copy, a fixture count, six sites in two private tests, and the lease-bag
#          replacement seam's read.
#   common.cpp 1: P12's clear in release_extra_gpu.
#   common.hpp 1: the declaration.
#   mmvq.cpp 1: a const read in mxfp4_moe_ptr_table_handle_for_tensor (the prepack arm's lease copy).
BAG = word("moe_expert_ptrs_leases") + r"(?!\w)"
BAG_SITES = {"gs": 17, "common_cpp": 1, "common_hpp": 1, "mmvq": 1}


def check_bag_sites(src):
    wrong = []
    for key, want in BAG_SITES.items():
        got = count(BAG, bare_of(src[key]))
        if got != want:
            wrong.append("%s has %d, the census counts %d" % (FILES[key], got, want))
    assert not wrong, "lease bag code sites moved: %s. A new writer is a publication row (grade it); a new read is " \
        "counted in the comment above BAG_SITES; then change the count." % "; ".join(wrong)


# The ggml-sycl.cpp functions that return a pointer table, and each one's code sites (definition and forward
# declaration included). The set is discovered by return type, so a new table-returning function turns this red too.
TABLE_SOURCES = {
    # def; ggml_sycl_upload_moe_ptr_table_from_batch; moe_fusion_ensure_gpu0_ptrs (test-only callers);
    # moe_fusion_upload_ptrs_from_handles (no caller); the _from_descriptor ensure helper;
    # moe_fusion_build_full_local_ptr_table; R7's hybrid-arm layout dispatch.
    "ggml_sycl_upload_moe_transient_ptr_table": 7,
    # def; the test seam ggml_sycl::test_moe_staged_ring_upload; the retained upload; R3 (XMX); R7's grouped-down and
    # retained MMVQ routes; R5d (dead); R2.
    "ggml_sycl_upload_moe_ptr_table_from_batch": 8,
    # def; the prompt fusion executor's gate, up and down tables; R12 (the MMID direct route).
    "ggml_sycl_upload_moe_retained_ptr_table_from_batch": 5,
    # def; moe_fusion_ensure_full_local_ptr_table; ggml_sycl_moe_decode_direct_decide (R8 on a stamp miss).
    "moe_fusion_build_full_local_ptr_table": 3,
    # def; two calls in ggml_sycl_moe_direct_ensure_aos_table.
    "moe_fusion_ensure_full_local_ptr_table": 3,
    # def; graph preparation (two calls, no kernel).
    "moe_fusion_ensure_full_local_ptr_table_from_descriptor": 3,
    # forward declaration; one private test; def.
    "moe_fusion_ensure_gpu0_ptrs": 3,
    # def only: no caller.
    "moe_fusion_upload_ptrs_from_handles": 1,
    # The query, which hands the extra's own table to kernels: def; the two ensure helpers; R8's table;
    # R9's gate and up queries and re-queries (4); R10's query and re-query (2).
    "moe_fusion_full_local_ptr_table": 10,
    # forward declaration; four private-test fixtures; def; R8.
    "ggml_sycl_moe_decode_direct_table": 7,
    # def; R5a; a precheck with no kernel; R5b.
    "ggml_sycl_moe_direct_ensure_aos_table": 4,
    # def only: the private-test seam, called from ggml/src/ggml-sycl/tests.
    "test_moe_staged_ring_upload": 1,
}
TABLE_RETURN = re.compile(r"(?:const\s+void\s*\*\s*const\s*\*|\bmoe_retained_pointer_table)\s+(?:ggml_sycl\s*::\s*)?"
                          r"(\w+)\s*\(")


def check_table_sources(src):
    bare = bare_of(src["gs"])
    found = set(m.group(1) for m in TABLE_RETURN.finditer(bare))
    new = sorted(found - set(TABLE_SOURCES))
    gone = sorted(set(TABLE_SOURCES) - found)
    wrong = ["%s has %d, the census counts %d" % (name, count(calls(name), bare), want)
             for name, want in TABLE_SOURCES.items() if count(calls(name), bare) != want]
    assert not (new or gone or wrong), \
        "gs table sources moved: new %s, gone %s, counts %s. A new caller of a table source is a reader: give it a " \
        "row in %s and a cover, then change the count. %s" % (new, gone, wrong, DOC, NEW_SITE)


# Every function declared in a production header with a pointer-table parameter (the table takers): `const T * const *`
# or the array spelling `const T * const name[]`, T a plain or qualified type name. Each one's calls in ggml-sycl.cpp,
# template arguments allowed. The set is discovered, so a new taker fails until it is classified here. An overload
# shares its name's count.
TABLE_TAKERS = {
    # R11 (the hybrid decode record's table), R8, R7 twice (the prompt grouped-down dispatch and the hybrid arm's layout
    # dispatch), R5d (dead) and R2.
    "mmvq_moe_batched_dispatch": 6,
    # The retained prompt fusion executor (its owner bundle holds the retained tables) and the decode pair block (R9).
    "mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa": 2,
    # The retained prompt fusion executor and the decode pair block (R10).
    "mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4": 2,
    # R7's retained MMVQ route, which passes the table its upload returned.
    "ggml_sycl_mul_mat_id_vec_q": 1,
    # R12.
    "mmvq_submit_q1_nvfp4_aos_id_admitted": 1,
    # R5b.
    "mmvq_submit_q1_nvfp4_aos_id_resident": 1,
    # R5a's kernel, fed the table its snapshot retains.
    "moe_bf16_direct_submit": 1,
    # R11's host read: the record's host-weight table, read on the host to pick the CPU slots; the record holds it.
    "moe_host_slots_from_ids": 1,
    # R13's three repacks, fed a host vector of the batched executor's expert pointers.
    "repack_nvfp4_to_woq_nk_batched": 1,
    "repack_mxfp4_xmx_tiled_to_woq_coalesced_batched": 1,
    "repack_mxfp4_soa_to_woq_coalesced_batched": 1,
    # The Q8_0 SOA dequant's host-side launch check (dequant-q8-soa-plan.hpp): reads the pointer values for their
    # alignment only, dereferences none, and has no caller in ggml-sycl.cpp.
    "q8_soa_dequant_variant_usable": 0,
    # The secondary card's ring table (`ring.dev_ptrs`, on the opt-in multi-GPU route): outside the census.
    "mmvq_submit_mxfp4_soa_batched": 1,
    # R3's fused XMX kernels, fed the extra's table that R3 reads, cast to their typed pointee.
    "launch_fused_xmx_moe_q8_0_soa_kbn": 1,
    "try_fused_xmx_moe_mxfp4_tiled": 1,
    "try_fused_xmx_moe_mxfp4_soa": 1,
    # A table of graph-node descriptors for the retained-activation flush, read on the host: no expert storage,
    # outside the census.
    "ggml_sycl_cpu_retained_flush_selective": 1,
    # The f16 arm's batched dequant in try_pp_onednn_f16_batched's dequant_phase_batched, fed a host array of the
    # experts' pointers that it copies by value into kernel arguments, as R13's repacks do; the active_experts leases
    # R13 retains own the experts.
    "ggml_sycl_dequant_batch_to_fp16": 1,
    # No caller in ggml-sycl.cpp. A first caller is a new reader.
    "ggml_sycl_moe_down_sum_xmx_direct_final_mxfp4": 0,
    "mmvq_moe_batched_dispatch_down_sum_from_cached_q8_mxfp4": 0,
    "mmvq_moe_batched_dispatch_pair_mxfp4_soa": 0,
    "mmvq_submit_mxfp4_soa_pair_glu_batched": 0,
    "mmvq_submit_q1_nvfp4_aos_id": 0,
    "mmvq_submit_quant_aos_id": 0,
    "repack_mxfp4_soa_to_woq_batched": 0,
    "repack_mxfp4_xmx_tiled_to_woq_batched": 0,
    # The fused XMX GEMMs behind R3's try_ launchers, called only from their header.
    "fused_xmx_moe_gemm_mxfp4_soa": 0,
    "fused_xmx_moe_gemm_mxfp4_tiled": 0,
    # A table of strings (environment names and values): no expert storage, outside the census.
    "ubatch_placement_config": 0,
}
# A pointer-table type: `const T * const`, T one name or a qualified one, then `*` and, as a parameter, up to two words
# (a qualifier, a name) and `,`, `)`, `=` or `[`; or a name and `[` (the array spelling). A return type, a member or a
# cast is followed by something else.
_TABLE_TYPE = r"const\s+(?:(?:struct|unsigned|signed)\s+)?\w+(?:\s*::\s*\w+)*\s*\*\s*const"
TABLE_PARAM = re.compile(_TABLE_TYPE + r"(?:\s*\*(?=\s*(?:\w+\s*){0,2}[,)=\[])|\s+\w+\s*\[)")
# The C++ keywords. One before the `(` names no function: `for (const void * const * p = ...)`, `sizeof(...)`, the
# `void(` of a function type.
KEYWORDS = frozenset("""
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class compl
    concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete
    do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable
    namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast
    requires return short signed sizeof static static_assert static_cast struct switch template this thread_local throw
    true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq
""".split())
_TAKERS = {}


def takers_in(text: str) -> frozenset:
    """The names of the functions whose parameter lists hold a pointer-table parameter in `text`: from each parameter,
    the walk back to the unbalanced `(` and the name before it, unless that name is a keyword. A `;`, or a `{` it did
    not close, met first means the type is not a parameter."""
    got = _TAKERS.get(text)
    if got is not None:
        return got
    bare = bare_of(text)
    names = set()
    for m in TABLE_PARAM.finditer(bare):
        parens = braces = 0
        at = m.start() - 1
        while at >= 0:
            char = bare[at]
            if char == ")":
                parens += 1
            elif char == "(":
                if parens == 0:
                    name = re.search(r"(\w+)\s*$", bare[max(0, at - 200):at])
                    if name and name.group(1) not in KEYWORDS:
                        names.add(name.group(1))
                    break
                parens -= 1
            elif char == "}":
                braces += 1
            elif char == "{":
                if braces == 0:
                    break
                braces -= 1
            elif char == ";" and parens == 0 and braces == 0:
                break
            at -= 1
    got = _TAKERS[text] = frozenset(names)
    return got


def check_table_takers(src):
    found = set()
    for key, text in src.items():
        if key.startswith(HEADER):
            found |= takers_in(text)
    new = sorted(found - set(TABLE_TAKERS))
    gone = sorted(set(TABLE_TAKERS) - found)
    assert not (new or gone), \
        "production headers: table takers new %s, gone %s. Classify each new one in the comment above TABLE_TAKERS " \
        "(the census row whose kernel it is, outside the census, or no caller) and give it its gs call count; take a " \
        "gone one out" % (new, gone)
    bare = bare_of(src["gs"])
    wrong = ["%s has %d, the census counts %d" % (name, count(calls(name), bare), want)
             for name, want in TABLE_TAKERS.items() if count(calls(name), bare) != want]
    assert not wrong, "gs: table taker calls moved: %s; a new call of a table-taking function is a new kernel " \
        "reading a pointer table: give it a row in %s and a cover, then update this count (a taker classified " \
        "outside the census above needs only its count)" % ("; ".join(wrong), DOC)


# R1: ggml_sycl_mul_mat_id_vec_q dispatches the table its one caller uploads from its admitted batch. mmvq.cpp reads no
# extra's table itself and builds none: no `moe_ptrs_ptr(` site and no call of the update function. Its four sites of
# the table's handle are reads, in mxfp4_moe_ptr_table_handle_for_tensor (the prepack arm's lease copy). The
# record-built write (P7) and the update call that sat under `use_ptr_table && !retained_expert_ptrs` could not run
# (the caller returns before the call when it has no table) and are gone.
MMVQ_MOE_PTRS_PTR_SITES = 0
MMVQ_TABLE_FORMS = {"ggml_sycl_update_moe_ptr_table": 0, "moe_expert_ptrs_handle": 4}


def check_mmvq_r1_count(src):
    bare = bare_of(src["mmvq"])
    total = count(calls("moe_ptrs_ptr"), bare)
    assert total == MMVQ_MOE_PTRS_PTR_SITES, \
        "mmvq: %d moe_ptrs_ptr( code sites, the census counts %d: R1 reads only its caller's table. %s" % (
            total, MMVQ_MOE_PTRS_PTR_SITES, NEW_SITE)
    wrong = ["%s has %d, the census counts %d" % (name, count(word(name) + r"(?!\w)", bare), want)
             for name, want in MMVQ_TABLE_FORMS.items() if count(word(name) + r"(?!\w)", bare) != want]
    assert not wrong, "mmvq: %s. A table built or written in mmvq.cpp is a P row and needs its readers' cover; a " \
        "new read of the table's handle needs a row: grade it in %s, then change the count" % ("; ".join(wrong), DOC)


# R1's table is required. In gs, the one call of the MMVQ entry is handed the table the upload before it returned,
# after a null check that returns, with no assignment to it between. In mmvq, the entry refuses a null table before
# it reads the stream, and binds expert_ptrs to the table once, never assigning it again.
R1_UPLOAD = flex("const void * const * retained_ptrs = ggml_sycl_upload_moe_ptr_table_from_batch(")
R1_NULL_CHECK = flex("if (!retained_ptrs) { return false; }")
R1_CALL = flex("ggml_sycl_mul_mat_id_vec_q(ctx, src0, src1, ids, dst, &layout, retained_ptrs,")
VECQ_SIG = word("bool") + r"\s+ggml_sycl_mul_mat_id_vec_q\s*\(\s*ggml_backend_sycl_context\s*&"
VECQ_REFUSAL = flex("if (!retained_expert_ptrs) {")
VECQ_TABLE = flex("const void * const * expert_ptrs = retained_expert_ptrs;")
VECQ_STREAM = flex("const queue_ptr stream = ctx.stream();")


def check_r1_table_required(src):
    bare = bare_of(src["gs"])
    call = list(re.finditer(R1_CALL, bare))
    assert len(call) == 1, "gs: the MMVQ entry's call handed retained_ptrs occurs %d times, want 1" % len(call)
    uploads = [m for m in re.finditer(R1_UPLOAD, bare) if m.start() < call[0].start()]
    assert uploads, "gs: no `retained_ptrs` upload before the MMVQ entry's call"
    between = bare[uploads[-1].end():call[0].start()]
    check = re.search(R1_NULL_CHECK, between)
    assert check, "gs: the MMVQ entry's caller no longer returns before the call when the upload gave no table"
    assert not re.search(r"(?<![\w.>])retained_ptrs\s*=(?!=)", between[check.end():]), \
        "gs: retained_ptrs is assigned between its null check and the MMVQ entry's call"
    _, body = definition(src["mmvq"], VECQ_SIG, "mmvq MMVQ entry")
    refusal = re.search(VECQ_REFUSAL, body)
    stream = re.search(VECQ_STREAM, body)
    assert refusal and stream and refusal.start() < stream.start(), \
        "mmvq: the MMVQ entry no longer refuses a null table before it reads the stream"
    refusal_close = match_close(body, refusal.end() - 1)
    assert re.search(flex("return false;"), body[refusal.end():refusal_close]), \
        "mmvq: the MMVQ entry's null-table check no longer returns false"
    tables = list(re.finditer(VECQ_TABLE, body))
    assert len(tables) == 1, "mmvq: the MMVQ entry binds expert_ptrs to its caller's table %d times, want 1" % len(
        tables)
    assigned = re.search(r"(?<![\w.>])expert_ptrs\s*=(?!=)", body[tables[0].end():])
    assert not assigned, "mmvq: the MMVQ entry assigns expert_ptrs after binding it to its caller's table: a table " \
        "it builds or reads itself has no row"


# gs snapshot sites: the definition, one private-test fixture, the cached bundle builder's inner call, and the readers
# R5a and R5c. The readers also count each gs call of the cached bundle's getter: R5b's. The getter call in
# moe_ptr_table_bundle_hold's constructor, which R1, R2, R5a, R8, R9 (its gate and up tables) and R10 reach through
# their holds, is in common.hpp, where bundle-hold reads it.
GS_SNAPSHOT_SITES = 5
GS_SNAPSHOT_READERS = 3


def snapshot_sites(bare: str):
    return [m.start() for m in re.finditer(calls(SNAP), bare)]


def block_close(bare: str, at: int) -> int:
    """The offset of the closing brace of the innermost brace block of `bare` that holds offset `at`, the end of
    `bare` at file scope, or -1 when no brace closes that block before the end of `bare`. Walks back over balanced
    blocks to the first unmatched `{`. An extra opener inside a nested block is not -1: the brace that closes the
    enclosing block closes it instead."""
    depth = 0
    open_at, close_at = bare.rfind("{", 0, at), bare.rfind("}", 0, at)
    while open_at >= 0:
        if close_at > open_at:
            depth += 1
            close_at = bare.rfind("}", 0, close_at)
        elif depth:
            depth -= 1
            open_at = bare.rfind("{", 0, open_at)
        else:
            return match_close(bare, open_at)
    return len(bare)


def check_snapshot_count(src):
    bare = bare_of(src["gs"])
    got = len(snapshot_sites(bare))
    assert got == GS_SNAPSHOT_SITES, \
        "gs: %d snapshot sites, the census counts %d. %s" % (got, GS_SNAPSHOT_SITES, NEW_SITE)
    readers = snapshot_readers(bare)
    assert len(readers) == GS_SNAPSHOT_READERS, \
        "gs: %d snapshot and cached-bundle getter sites read a table (lines %s), the census counts %d: R5a's and " \
        "R5c's snapshots and R5b's getter call. %s" % (
            len(readers), [line_of(bare, at) for at in readers], GS_SNAPSHOT_READERS, NEW_SITE)


def snapshot_readers(bare: str) -> list:
    """The snapshot sites of `bare` that read a table: every direct snapshot site except SNAP_DEFINITION, the
    private-test fixture, and the cached-bundle builder's inner call, plus every non-definition call of
    ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle in gs (R5b's; the hold's is in common.hpp)."""
    definitions = [(m.start(), m.end()) for m in re.finditer(SNAP_DEFINITION, bare)]
    fixture = re.compile(SNAP_FIXTURE)
    cached_inner = re.compile(CACHED_SNAP_INNER)
    direct = [at for at in snapshot_sites(bare)
              if not any(start <= at < end for start, end in definitions)
              and not fixture.match(bare, at)
              and not cached_inner.match(bare, at)]
    cached_defs = [(m.start(), m.end()) for m in re.finditer(CACHED_SNAP_DEFINITION, bare)]
    cached_calls = [m.start() for m in re.finditer(calls(CACHED_SNAP), bare)
                    if not any(start <= m.start() < end for start, end in cached_defs)]
    return sorted(direct + cached_calls)


def check_snapshots_retained(src):
    """A snapshot's window runs to the next snapshot site, and must hold a vector retain; a getter call's runs to the
    next getter site, and must hold the shared retain. The hold's constructor call is in common.hpp, read by
    bundle-hold, not here."""
    bare = bare_of(src["gs"])
    readers = set(snapshot_readers(bare))
    bare_reads, unbalanced = [], []
    for sites, retain in ((snapshot_sites(bare), "retain_handles_until_event"),
                          ([m.start() for m in re.finditer(calls(CACHED_SNAP), bare)], RETAIN_SHARED)):
        for n, begin in enumerate(sites):
            if begin not in readers:
                continue
            close = block_close(bare, begin)
            if close < 0:
                unbalanced.append(line_of(bare, begin))
                continue
            end = min(sites[n + 1] if n + 1 < len(sites) else len(bare), close)
            if retain not in bare[begin:end]:
                bare_reads.append((line_of(bare, begin), retain))
    unbalanced.sort()
    bare_reads.sort()
    assert not unbalanced, "gs: the braces after the snapshot(s) at line(s) %s do not balance (an unclosed `{`, or " \
        "an #if/#else pair of openers), so the window has no end" % unbalanced
    assert not bare_reads, "gs: these sites are not retained before the next site of their kind or the end of the " \
        "block that holds them: %s" % "; ".join("line %d needs %s" % item for item in bare_reads)


# R5d: `const bool moe_hybrid_with_plan` is declared once and read at three more code sites: a log argument, the outer
# `if` and the inner `if`. The inner `if` sits inside the outer one, so its `else` (R5d's read) never runs.
HYBRID = "moe_hybrid_with_plan"
HYBRID_SITES = 4


def check_r5d_decl(src):
    bare = bare_of(src["gs"])
    got = count(word(HYBRID) + r"(?!\w)", bare)
    assert got == HYBRID_SITES, "gs: %s has %d code sites, the census counts %d. A new use can make R5d's read " \
        "reachable: check it against R5d's row in %s, name it in the comment above HYBRID_SITES, then change the " \
        "count." % (HYBRID, got, HYBRID_SITES, DOC)
    decls = count(flex("const bool %s = ne12 == 1 || selected_hybrid_route;" % HYBRID), bare)
    assert decls == 1, "gs: the const declaration of %s occurs %d times, want 1" % (HYBRID, decls)


def check_r5d_nesting(src):
    bare = bare_of(src["gs"])
    opens = [m.start() for m in re.finditer(word("if") + r"\s*\(\s*%s\s*\)\s*\{" % HYBRID, bare)]
    assert len(opens) == 2, "gs: `if (%s) {` occurs %d times, the census counts 2 (outer and inner); if R5d is now " \
        "reachable, give it its own bundle retain and regrade its row in %s" % (HYBRID, len(opens), DOC)
    outer_brace, inner_brace = (bare.index("{", at) for at in opens)
    outer_close, inner_close = match_close(bare, outer_brace), match_close(bare, inner_brace)
    assert outer_brace < opens[1] and inner_close < outer_close, "gs: the second `if (%s)` is not inside the first" % \
        HYBRID
    dead = re.compile(r"\}\s*else\s*\{").match(bare, inner_close)
    assert dead, "gs: the inner `if (%s)` has no `else`" % HYBRID
    dead_brace = dead.end() - 1
    dead_close = match_close(bare, dead_brace)
    reads = [m.start() for m in re.finditer(R5D_READ, bare)]
    assert len(reads) == 1, "gs: R5d's read occurs %d times, want 1" % len(reads)
    assert dead_brace < reads[0] < dead_close, "gs: R5d's read (line %d) is outside the dead else (lines %d-%d)" % (
        line_of(bare, reads[0]), line_of(bare, dead_brace), line_of(bare, dead_close))
    assert re.compile(r"\}\s*else\s*\{\s*sycl::event\s+ids_copy_event\s*;").match(bare, outer_close), \
        "gs: the outer `if (%s)` no longer closes into `} else { sycl::event ids_copy_event;`" % HYBRID


def dispatcher_stream(text: str, signature: str, where: str) -> str:
    _, body = definition(text, signature, where)
    assert re.search(flex("const queue_ptr stream = ctx.stream();"), body), \
        "%s: `const queue_ptr stream = ctx.stream();` is gone" % where
    return body


def check_r8_dispatcher(src):
    text = dispatcher_stream(src["mmvq"], r"\bbool\s+mmvq_moe_batched_dispatch\s*\(\s*ggml_backend_sycl_context\s*&",
                             "mmvq mmvq_moe_batched_dispatch")
    assert "retain_handles_until_event" not in text and SNAP not in text, \
        "mmvq: mmvq_moe_batched_dispatch now retains or snapshots something (%s, R8)" % REGRADE


def check_r9_r10_dispatchers(src):
    glu = dispatcher_stream(src["mmvq"], r"\bbool\s+mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa\s*\(",
                            "mmvq pair GLU dispatcher")
    retains = [re.sub(r"\s+", "", m) for m in re.findall(r"retain_handles_until_event\(\s*([^,]*),", glu)]
    assert retains == ["std::move(prepack_retained_handles)"] * 2, \
        "mmvq: the pair GLU dispatcher's retains are %r, the census counts the prepack arm's two (%s, R9)" % (
            retains, REGRADE)
    prepack = glu.find("mxfp4_moe_gateup_prepack_selected_rows_submit")
    assert 0 <= prepack < glu.find("retain_handles_until_event"), \
        "mmvq: the pair GLU dispatcher's retains are no longer in its prepack arm (%s, R9)" % REGRADE
    assert SNAP not in glu, "mmvq: the pair GLU dispatcher now takes a dispatch-bundle snapshot (%s, R9)" % REGRADE
    down = dispatcher_stream(src["mmvq"], r"\bbool\s+mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4\s*\(",
                             "mmvq cached-Q8 down dispatcher")
    assert "retain_handles_until_event" not in down and SNAP not in down, \
        "mmvq: the cached-Q8 down dispatcher now retains or snapshots something (%s, R10)" % REGRADE


R8_DISPATCH = flex("const bool direct_ok = mmvq_moe_batched_dispatch(")
R9_DISPATCH = flex("const bool ok_glu = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(")
R10_DISPATCH = flex("ok_down = mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(")
# R5a's submit statement, anchored with the statement before it: another function declares its own `kernel_event` from
# the same wrapper.
R5A_DISPATCH = flex("bool submitted = false; sycl::event kernel_event = ggml_sycl_profile_submit(")
# What each dispatch statement must hold so that the event its holds are handed covers the kernel's read of the table:
# the event pair handed to an R8-R10 dispatcher, or, in R5a's lambda, the submitter's own event handed out and
# returned.
SET_PAIR = "&%s, &%s_set"
R5A_HANDED = flex("submitted = ggml_sycl::moe_bf16_direct_submit(queue, table, src1_dev, ids_dev, dst_dev, shape, "
                  "&last); return last; });")
HOLD = "moe_ptr_table_bundle_hold"
HOLD_DECL = HOLD + " %s(%s, ctx.device, *ctx.stream());"
# The readers of a full-local table. Each one takes each table's cached bundle into a hold declared right before its
# dispatch statement, in the dispatch's own block, on the weight whose table the dispatch reads, so the bundle is taken
# before anything is queued and outlives every exit. Its window runs from the end of its dispatch statement to the `if`
# on the dispatch's result, and its last statement hands each hold the event its kernels finish by, so it runs whether
# or not the dispatch reports success: a refused dispatch may already have submitted part of its work. (row, its
# dispatch, the end of its window, its holds as (name, weight), the event, what the dispatch statement holds to set
# that event, and whether the event has a `_set` flag and a barrier stands in when it is clear)
DECODE_READERS = [
    ("R5a", R5A_DISPATCH, flex("if (!submitted) {"), [("table_hold", "src0")], "kernel_event", R5A_HANDED, False),
    ("R8", R8_DISPATCH, flex("if (direct_ok) {"), [("table_hold", "src0")], "direct_event", None, True),
    ("R9", R9_DISPATCH, flex("if (ok_glu) {"), [("gate_hold", "pair.gate_weight"), ("up_hold", "pair.up_weight")],
     "glu_event", None, True),
    ("R10", R10_DISPATCH, flex("if (ok_down) {"), [("down_hold", "pair.down_weight")], "down_event", None, True),
]
# R14, the Qwen4 fused decode launch, is a held reader in the fused kernel's own source. Its launch returns the last
# launch's event and reports no result, so its window ends at the statement that retains the other operands to it.
FUSED_KEY = SOURCE + "ggml/src/ggml-sycl/qwen4-decode-moe.cpp"
FUSED_READERS = [
    ("R14", flex("const sycl::event done = launch("),
     flex("ggml_sycl::retain_handles_until_event_or_keep(owners, done);"),
     [("hold_gate", "b.weights[W_GATE_EXPS]"), ("hold_up", "b.weights[W_UP_EXPS]"),
      ("hold_down", "b.weights[W_DOWN_EXPS]")],
     "done", flex("const sycl::event done = launch(args);"), False),
]
RETAIN_SHARED = "retain_shared_handles_until_event_or_keep"
# A word that leaves the block before the hold statement runs, so the holds fall back to their destructors' barrier
# instead of the dispatch's event. A call that throws is not one of them (LIMITS).
EXIT_WORDS = re.compile(r"(?<!\w)(?:return|throw|goto|break|continue|co_return)(?!\w)")


def decode_holds_before(holds) -> re.Pattern:
    """The hold declarations a held reader's dispatch statement follows directly: one per table, in order, and
    nothing between the last of them and the dispatch."""
    return re.compile(r"\s*".join(flex(HOLD_DECL % hold) for hold in holds) + r"\s*$")


def decode_hold_statement(event: str, holds, has_set: bool) -> re.Pattern:
    """The statement that holds a held reader's bundles on the paths that return. With a `_set` flag it is a block
    opened by a bare `{` that binds table_done to the dispatch's event, or to a barrier on ctx.stream(), and hands
    table_done to each hold. Without one (R5a) it is each hold handed the event itself."""
    if has_set:
        parts = [flex("{ const sycl::event table_done = %s_set ? %s : ctx.stream()->ext_oneapi_submit_barrier();" % (
            event, event))]
        done = "table_done"
    else:
        parts, done = [], event
    parts += [flex("%s.hold_until(%s);" % (name, done)) for name, _ in holds]
    if has_set:
        parts.append(r"\}")
    return re.compile(r"\s*".join(parts))


def check_held_readers(src, readers, source="gs"):
    """Each of `readers` (rows as DECODE_READERS lays them out), in `source`, holds its tables' bundles as
    DECODE_READERS says."""
    bare = bare_of(src[source])
    where = "gs" if source == "gs" else path_of(source)
    for row, dispatch, end, holds, event, handed, has_set in readers:
        hits = [m for m in re.finditer(dispatch, bare)]
        assert len(hits) == 1, "%s: %s's dispatch occurs %d times, want 1" % (where, row, len(hits))
        # The statement ends at the `;` after the call's closing parenthesis: a lambda argument holds `;` of its own.
        call_close = match_close(bare, hits[0].end() - 1)
        assert call_close > 0, "%s: %s's dispatch call has no closing parenthesis" % (where, row)
        statement_end = bare.find(";", call_close) + 1
        statement = bare[hits[0].start():statement_end]
        # Comments are blanked to whitespace, so strip it before bounding the look-back: a long comment between the
        # holds and the dispatch must not push the declarations out of the window.
        head = bare[:hits[0].start()].rstrip()[-2000:]
        assert decode_holds_before(holds).search(head), "%s: %s: the dispatch is not directly preceded by %s, so a " \
            "bundle is taken after work is queued, on another weight or stream, or not at all" % (
                where, row, " ".join(HOLD_DECL % hold for hold in holds))
        if has_set:
            assert re.search(flex(SET_PAIR % (event, event)) + r"(?!\w)", statement), \
                "%s: %s's dispatch is no longer handed %s, the event pair table_done reads" % (
                    where, row, SET_PAIR % (event, event))
        else:
            assert re.search(handed, statement), "%s: %s's submit statement no longer hands the submitter &last and " \
                "returns last, so %s may not be the event of its last launch" % (where, row, event)
        close = re.compile(end).search(bare, statement_end)
        assert close, "%s: %s: the statement that ends its window does not follow the dispatch" % (where, row)
        window = bare[statement_end:close.start()]
        block = decode_hold_statement(event, holds, has_set).search(window)
        assert block, "%s: %s: no statement between the dispatch and `%s` (line %d) that hands %s to %s; one under " \
            "that statement or after it does not run on every path" % (
                where, row, re.sub(r"\s+", " ", close.group(0)), line_of(bare, close.start()),
                "table_done (its event, or a barrier on ctx.stream())" if has_set else event,
                " and ".join(name for name, _ in holds))
        assert not window[block.end():].strip(), "%s: %s: the hold statement is not the last statement before the " \
            "statement that ends the window" % (where, row)
        before = window[:block.start()]
        assert not before.rstrip() or before.rstrip()[-1] in ";}", "%s: %s: the hold statement is opened by a " \
            "condition or a loop (%r), so it does not run on every path from the dispatch" % (
                where, row, before.rstrip()[-40:])
        depth = 0
        for at, ch in enumerate(before):
            depth += (ch == "{") - (ch == "}")
            assert depth >= 0, "%s: %s: a brace between the dispatch and the hold statement closes the dispatch's " \
                "block (line %d)" % (where, row, line_of(bare, statement_end + at))
        assert depth == 0, "%s: %s: %d brace(s) opened between the dispatch and the hold statement are still open " \
            "there, so the block runs under a condition or a loop" % (where, row, depth)
        exits = [line_of(bare, statement_end + m.start()) for m in EXIT_WORDS.finditer(before)]
        assert not exits, "%s: %s: an exit between the dispatch and the hold statement (line(s) %s) leaves before " \
            "the holds are handed the dispatch's event, so their destructors submit a barrier the returning path " \
            "does not need" % (where, row, exits)
        got = tuple(count(calls(name), window) for name in (CACHED_SNAP, RETAIN_SHARED, SNAP,
                                                             "retain_handles_until_event", "hold_until"))
        want = (0, 0, 0, 0, len(holds))
        assert got == want, "%s: %s's window calls the cached bundle getter, the shared retain, the snapshot, the " \
            "vector retain and hold_until %s times, want %s" % (where, row, got, want)


def check_decode_readers(src):
    check_held_readers(src, DECODE_READERS)


# R2, the planned prompt batch, dispatches the table its own upload wrote just before, through R8's dispatcher, and
# holds it as R8 does: its hold directly before its dispatch statement, and the hold statement, which binds table_done
# to the dispatch's event or a barrier, the last statement before the `if` on the dispatch's result. The hold does not
# depend on the result: a refused dispatch may already have queued its compact-list build, which reads the table.
R2_DISPATCH = flex("const bool batched_ok = mmvq_moe_batched_dispatch(")
PROMPT_READERS = [
    ("R2", R2_DISPATCH, flex("if (!batched_ok) {"), [("table_hold", "src0")], "completion_event", None, True),
]


def check_prompt_readers(src):
    check_held_readers(src, PROMPT_READERS)


def check_fused_readers(src):
    check_held_readers(src, FUSED_READERS, FUSED_KEY)


# R1, the prompt MMVQ entry. Its compact-list build and its kernels read the caller's table, so the table's cached
# bundle goes into one hold, declared in the body's own block after the stream is read and directly before the compact
# build's `allow_compact_alloc`, with no read of expert_ptrs between its binding and the hold, and names
# retained_expert_ptrs only at its null refusal, its use_ptr_table term and that binding. From the hold to the hand-off,
# the five refusals the census traced (`return false;`: a selected expert the table has no pointer for, which the
# compact build flags and a synchronous copy reads back; a recording with no compact buffer; a Q8_0 SOA refusal; and two
# MXFP4 host-payload refusals) leave through the hold's destructor, whose barrier stands behind whatever they queued.
# The hand-off binds table_done to one barrier on the stream after the kernels and hands it to the hold, in the body's
# own block; after it the snapshot of the compact list and its missing flag, which a growth of the compact storage
# replaces with no barrier, is retained to table_done, and `return true;` is the body's last statement.
R1_HOLD_DECL = flex(HOLD_DECL % ("table_hold", "src0") +
                    " const bool allow_compact_alloc = !g_ggml_sycl_graph_recording;")
R1_HAND_OFF = flex("const sycl::event table_done = stream->ext_oneapi_submit_barrier(); "
                   "table_hold.hold_until(table_done);")
R1_SNAPSHOT_RETAIN = flex("ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle), table_done);")
R1_REFUSALS = 5
R1_PARAM_SITES = 3
R1_OTHER_EXITS = re.compile(r"(?<!\w)(?:throw|goto|co_return)(?!\w)|(?<!\w)return\s+true\s*;")


def check_r1_hold(src):
    _, body = definition(src["mmvq"], VECQ_SIG, "mmvq MMVQ entry")
    holds = list(re.finditer(word(HOLD) + r"(?!\w)", body))
    assert len(holds) == 1, "mmvq: the MMVQ entry names %s %d times, want 1 (R1's hold)" % (HOLD, len(holds))
    at = holds[0].start()
    decl = re.compile(R1_HOLD_DECL).match(body, at)
    assert decl, "mmvq: R1's hold is not `%s` directly followed by the compact build's `allow_compact_alloc`: the " \
        "bundle is taken on another weight or stream, or after work that reads the table is queued" % (
            HOLD_DECL % ("table_hold", "src0"))
    depth = body.count("{", 0, at) - body.count("}", 0, at)
    assert depth == 1, "mmvq: R1's hold sits in a block of its own (depth %d), which ends before the kernels" % depth
    stream = re.search(VECQ_STREAM, body)
    assert stream and stream.end() <= at, "mmvq: R1's hold is taken before the entry reads its stream"
    table = re.search(VECQ_TABLE, body)
    early = [line_of(body, m.start()) for m in re.finditer(word("expert_ptrs") + r"(?!\w)", body)
             if table and table.end() <= m.start() < at]
    assert table and not early, "mmvq: expert_ptrs is read between its binding and R1's hold (body lines %s), so " \
        "work that reads the table may be queued before the bundle is taken" % early
    params = count(word("retained_expert_ptrs") + r"(?!\w)", body)
    assert params == R1_PARAM_SITES, "mmvq: the MMVQ entry names retained_expert_ptrs %d times, want %d (the null " \
        "refusal, the use_ptr_table term and the binding to expert_ptrs): a read of the caller's table by another " \
        "name can queue work on it before R1's hold" % (params, R1_PARAM_SITES)
    handoffs = list(re.finditer(R1_HAND_OFF, body))
    assert len(handoffs) == 1, "mmvq: R1's hand-off (table_done bound to a barrier on the stream, then " \
        "table_hold.hold_until(table_done)) occurs %d times, want 1" % len(handoffs)
    hand = handoffs[0]
    depth = body.count("{", 0, hand.start()) - body.count("}", 0, hand.start())
    assert depth == 1, "mmvq: R1's hand-off runs under a condition or a loop (depth %d), so a path that skips it " \
        "leaves the hold to its destructor's barrier and its snapshot unretained" % depth
    window = body[decl.end():hand.start()]
    refusals = count(flex("return false;"), window)
    others = [line_of(body, decl.end() + m.start()) for m in R1_OTHER_EXITS.finditer(window)]
    assert refusals == R1_REFUSALS and not others, "mmvq: R1 has %d `return false;` and other exits at body lines %s " \
        "between its hold and its hand-off; the census traced %d refusals and no other exit: trace the new one (what " \
        "it leaves queued, and the barrier the hold's destructor adds), then update R1_REFUSALS" % (
            refusals, others, R1_REFUSALS)
    got = tuple(count(calls(name), window) for name in (CACHED_SNAP, RETAIN_SHARED, "hold_until"))
    assert got == (0, 0, 0), "mmvq: R1's window calls the cached bundle getter, the shared retain and hold_until %s " \
        "times, want (0, 0, 0)" % (got,)
    tail = body[hand.end():]
    retained = list(re.finditer(R1_SNAPSHOT_RETAIN, tail))
    assert len(retained) == 1, "mmvq: after R1's hand-off, the snapshot of the compact list is retained to " \
        "table_done %d times, want 1" % len(retained)
    exits = list(EXIT_WORDS.finditer(tail))
    last = re.compile(flex("return true; }") + r"\s*$")
    assert len(exits) == 1 and last.match(tail, exits[0].start()), "mmvq: after R1's hand-off, `return true;` is not " \
        "the one exit and the body's last statement"
    assert tail.count("{", 0, exits[0].start()) == tail.count("}", 0, exits[0].start()), \
        "mmvq: the braces between R1's hand-off and its `return true;` do not balance"


# The cached bundle's builder takes the bag's leases and the table's handle (the inner snapshot), then every handle in
# the extra's slots that has identity: the bag holds only the latest upload's slots, and a full-local table can name an
# expert an earlier upload put there.
BUILDER_SLOTS = flex(
    "auto handles = ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(extra, device, false, false, "
    "moe_dispatch_bundle_dedup::NONE); const auto & slot_handles = w.moe_expert_handles[device]; "
    "handles.reserve(handles.size() + slot_handles.size()); for (const ggml_sycl::mem_handle & slot_handle : "
    "slot_handles) { if (ggml_sycl_mem_handle_has_identity(slot_handle)) { handles.push_back(slot_handle); } } auto "
    "built = std::make_shared<const std::vector<ggml_sycl::mem_handle>>(std::move(handles));")
BUILDER_STORE = flex("w.moe_ptr_table_cached_bundle[device] = built;")


def check_bundle_slots(src):
    _, body = definition(src["gs"], CACHED_SNAP_DEFINITION, "gs cached bundle builder")
    assert len(re.findall(BUILDER_SLOTS, body)) == 1, "gs: the cached bundle builder's slot block no longer reads as " \
        "BUILDER_SLOTS pins it: check that it still adds every slot handle with identity to the bag's leases and the " \
        "table's handle before it builds the bundle, then update the pin"
    stores = [m.start() for m in re.finditer(BUILDER_STORE, body)]
    assert len(stores) == 1 and stores[0] > re.search(BUILDER_SLOTS, body).end(), \
        "gs: the cached bundle builder no longer caches, once, the bundle it built with the slots"


# The slots, `moe_expert_handles`: code sites per file. The cached bundle holds a copy of every slot handle, so every
# production function that writes a slot drops the bundle (SLOT_WRITERS), or the bundle would keep an expert leased
# after its slot let it go.
#   gs 37: writers ggml_sycl_drop_lent_expert_views (4), ggml_sycl_release_stale_materialization_handles (1), the
#          upload (1, the alias the upload writes through), ggml_sycl_ensure_moe_ptr_table (8, reads and writes) and
#          ggml_sycl_update_moe_ptr_table (5); readers the cached bundle builder (1), the full-local probe (2),
#          ggml_sycl_moe_stream_release_payload (1) and ggml_sycl_mul_mat_id (4); test only, the loan fixture (8: its
#          drop_records and keep_only_table_leases write, and drop the bundle), a resize of a fresh extra's slots with
#          no bundle (1) and a read (1).
#   common.hpp 9: writers forget_moe_storage_handle_on_device and take_moe_storage_handle_on_device (3 each), two
#                 const reads in the payload builders, and the declaration.
#   common.cpp 1: release_extra_gpu, a writer. mmvq.cpp 1: a const read of the prepack arm's leases.
# No other production header names a slot in code. SLOT_READ_FORMS pins the text of every site outside the writers.
SLOT = word("moe_expert_handles") + r"(?!\w)"
SLOT_SITES = {"gs": 37, "common_hpp": 9, "common_cpp": 1, "mmvq": 1}
SLOT_WRITERS = [
    ("gs", "ggml_sycl_drop_lent_expert_views"),
    ("gs", "ggml_sycl_release_stale_materialization_handles"),
    ("gs", "ggml_sycl_upload_moe_transient_ptr_table"),
    ("gs", "ggml_sycl_ensure_moe_ptr_table"),
    ("gs", "ggml_sycl_update_moe_ptr_table"),
    ("common_hpp", "forget_moe_storage_handle_on_device"),
    ("common_hpp", "take_moe_storage_handle_on_device"),
    ("common_cpp", "release_extra_gpu"),
]
# Each drops the cached bundle: the two invalidators, the stale marks that call them, and the setter, which invalidates
# under the bundle mutex.
BUNDLE_DROPS = ("invalidate_moe_ptr_table_cached_bundle", "invalidate_moe_ptr_table_cached_bundle_locked",
                "mark_moe_device_table_stale", "mark_moe_device_table_stale_locked",
                "ggml_sycl_set_moe_ptr_table_leases")
# common.hpp is loaded twice, under "common_hpp" and under its header key; SLOT_SITES counts it under the first.
COMMON_HPP_HEADER = HEADER + FILES["common_hpp"]
# What precedes a definition's name on its line: indentation, then a return type.
SLOT_WRITER_HEAD = re.compile(r"[ \t]*(?:[\w:<>]+[ \t*&]+)+")


def slot_writer_spans(bare: str, name: str) -> list:
    """The (open, close) brace offsets of each definition of `name` in `bare` that touches the slots. A definition: a
    return type at the start of a line, then the name, then a parameter list with no `;`, `{` or `}` (a declaration ends
    with `;`, and a call follows `(`, `!`, `=` or `return`). common.hpp also defines extra-level wrappers that forward
    to the writer and touch no slot. The name is found by its literal and the return type checked on its line after, so
    the regex engine does not try the return type at every line start."""
    spans = []
    for m in re.finditer(re.escape(name) + r"\s*\([^;{}]*\)\s*(?:const\s*)?\{", bare):
        if not SLOT_WRITER_HEAD.fullmatch(bare, bare.rfind("\n", 0, m.start()) + 1, m.start()):
            continue
        open_at = m.end() - 1
        close_at = match_close(bare, open_at)
        if count(SLOT, bare[open_at:close_at + 1]):
            spans.append((open_at, close_at))
    return spans


def check_slot_writers(src):
    wrong = []
    for key, want in SLOT_SITES.items():
        got = count(SLOT, bare_of(src[key]))
        if got != want:
            wrong.append("%s has %d, the census counts %d" % (FILES[key], got, want))
    for key in sorted(k for k in src if k.startswith(HEADER) and k != COMMON_HPP_HEADER):
        got = count(SLOT, bare_of(src[key]))
        if got:
            wrong.append("%s has %d, the census counts none outside common.hpp" % (path_of(key), got))
    assert not wrong, "slot code sites moved: %s. A new writer must drop the cached bundle (add it to SLOT_WRITERS); " \
        "a new read is counted in the comment above SLOT_SITES and pinned in SLOT_READ_FORMS; then change the " \
        "count." % "; ".join(wrong)
    for key, name in SLOT_WRITERS:
        bare = bare_of(src[key])
        spans = slot_writer_spans(bare, name)
        assert len(spans) == 1, "%s: %d definitions of %s touch the slots, want 1; take it out of SLOT_WRITERS if " \
            "none does" % (FILES[key], len(spans), name)
        body = bare[spans[0][0]:spans[0][1] + 1]
        assert any(re.search(calls(drop), body) for drop in BUNDLE_DROPS), \
            "%s: %s writes a slot and no longer drops the cached bundle, which then keeps the expert leased after " \
            "its slot let it go" % (FILES[key], name)


# The text around each slot site outside SLOT_WRITERS' bodies, from the `;`, `{` or `}` before the site to the next
# one, with a space kept only between two word characters. A read made a write there (a copy made a move, a `const &`
# made mutable, an assignment) changes that text, as does a new site. None of these binds a mutable reference to a
# slot. Per file, in source order; the comment names the definition each sits in.
SLOT_READ_FORMS = {
    "gs": [
        # The loan fixture (test only): it clears and rewrites slots, and drops the bundle.
        "w.moe_expert_handles[device].clear()",
        "for(const mem_handle&h:w->moe_expert_handles[device])",
        "if(e<w.moe_expert_handles[device].size()&&leases_device_entry(w.moe_expert_handles[device][e],layer,slot,"
        "expert))",
        "if(e<w.moe_expert_handles[device].size()&&leases_device_entry(w.moe_expert_handles[device][e],layer,slot,"
        "expert))",
        "w.moe_expert_handles[device][e]=mem_handle",
        "e<routes.experts.size()&&e<w.moe_expert_handles[device].size()",
        "if(!w.moe_expert_handles[device][e].valid())",
        "routes.experts[e].lease=w.moe_expert_handles[device][e]",
        # test_moe_ptr_table_does_not_persist_pointer_cache: a fresh extra with no bundle (test only).
        "extra.weight().moe_expert_handles[0].resize(static_cast<size_t>(tensor.ne[2]))",
        # test_moe_ptr_table_lease_covers_populated_slots (test only).
        "extra.build_moe_ptr_payload_from_handles(0,extra.weight().moe_expert_handles[0].size(),ptr_payload,false,"
        "false)",
        # ggml_sycl_moe_stream_release_payload.
        "const std::vector<ggml_sycl::mem_handle>&handles=extra->weight().moe_expert_handles[device]",
        # The cached bundle's builder.
        "const auto&slot_handles=w.moe_expert_handles[device]",
        # The full-local probe.
        "if(extra->weight().moe_expert_handles[device].size()!=count)",
        "const ggml_sycl::mem_handle&stored_handle=extra->weight().moe_expert_handles[device][e]",
        # ggml_sycl_mul_mat_id: two arms, each a bound check and a copy.
        "if(expert_ptrs_host&&src0_extra&&ctx.device>=0&&ctx.device<GGML_SYCL_MAX_DEVICES&&static_cast<size_t>(i02)"
        "<src0_extra->weight().moe_expert_handles[ctx.device].size())",
        "ggml_sycl::mem_handle candidate_handle=src0_extra->weight().moe_expert_handles[ctx.device][static_cast<size_t>"
        "(i02)]",
        "else if(expert_ptrs_host&&src0_extra&&ctx.device>=0&&ctx.device<GGML_SYCL_MAX_DEVICES&&static_cast<size_t>"
        "(i02)<src0_extra->weight().moe_expert_handles[ctx.device].size())",
        "ggml_sycl::mem_handle candidate_handle=src0_extra->weight().moe_expert_handles[ctx.device][static_cast<size_t>"
        "(i02)]",
    ],
    # The two payload builders' const reads, and the declaration.
    "common_hpp": [
        "const auto&handles=moe_expert_handles[dev]",
        "const auto&handles=moe_expert_handles[dev]",
        "std::vector<ggml_sycl::mem_handle>moe_expert_handles[GGML_SYCL_MAX_DEVICES]",
    ],
    "common_cpp": [],
    # mxfp4_moe_ptr_table_handle_for_tensor: a const read of the prepack arm's leases.
    "mmvq": [
        "const auto&handles=extra->weight_ext->moe_expert_handles[device]",
    ],
}


def slot_form(text: str) -> str:
    return re.sub(r" (?!\w)|(?<!\w) ", "", re.sub(r"\s+", " ", text).strip())


def check_slot_reads(src):
    wrong = []
    for key, want in SLOT_READ_FORMS.items():
        bare = bare_of(src[key])
        spans = [span for k, name in SLOT_WRITERS if k == key for span in slot_writer_spans(bare, name)]
        got = []
        for m in re.finditer(SLOT, bare):
            at = m.start()
            if any(start <= at <= close for start, close in spans):
                continue
            begin = max(bare.rfind(ch, 0, at) for ch in ";{}") + 1
            end = min(x for x in (bare.find(";", at), bare.find("{", at), bare.find("}", at), len(bare)) if x >= 0)
            got.append((line_of(bare, at), slot_form(bare[begin:end])))
        if [form for _, form in got] != want:
            unpinned = [(line, form) for line, form in got if form not in want]
            wrong.append("%s: %d site(s) outside SLOT_WRITERS, %d pinned; not pinned: %s" % (
                FILES[key], len(got), len(want), "; ".join("line %d %r" % item for item in unpinned) or
                "none (order or count)"))
    assert not wrong, "slot sites outside the writers changed: %s. A write must sit in a function that drops the " \
        "cached bundle (add it to SLOT_WRITERS); a read's text goes into SLOT_READ_FORMS." % " | ".join(wrong)


# R12, the MMID direct route: the retained upload's table handle goes into the route's private table owner beside the
# card operands' leases; the owner goes into the admission authority, the admitted bundle moves into the completion,
# the kernel is submitted only after mark_possible_submit(), and the terminal host task releases the bundle.
R12_CHAIN = [
    ("the retained upload", flex("ggml_sycl_upload_moe_retained_ptr_table_from_batch(ctx, src0, direct_batch,")),
    ("the operand lease binding", flex("canonical_allocation_integration::bind(operand.lease(),")),
    ("the table handle's retain", flex("canonical_allocation_integration::retain(retained_table.table_handle)")),
    ("the private table owner", flex("graph_private_table_owner::create(")),
    ("the direct authority", flex("workspace_admission_authority_issuer::direct(")),
    ("the admission", flex("unified_cache_admit_moe_mmid_workspace(std::move(request))")),
    ("the bundle into the completion", flex("completion->bundle = std::move(admitted.bundle);")),
    ("mark_possible_submit", flex("completion->bundle.mark_possible_submit()")),
    ("the kernel", flex("mmvq_submit_q1_nvfp4_aos_id_admitted(")),
    ("the terminal release", flex("completion->bundle.terminal_release()")),
]


def chain(text: str, links, row: str) -> list:
    """The matches of `links` [(name, anchor)] in `text`, each occurring once and after the one before it."""
    at, found = 0, []
    for name, anchor in links:
        hits = [m for m in re.finditer(anchor, text)]
        assert len(hits) == 1, "gs: %s's %s occurs %d times, want 1; regrade %s in %s" % (
            row, name, len(hits), row, DOC)
        assert hits[0].start() >= at, "gs: %s's %s (line %d) is out of order; regrade %s in %s" % (
            row, name, line_of(text, hits[0].start()), row, DOC)
        at = hits[0].end()
        found.append(hits[0])
    return found


def check_r12_owner(src):
    chain(bare_of(src["gs"]), R12_CHAIN, "R12")


# R13, the prompt oneDNN batched executor (the WOQ repacks and the f16 dequants), inside the batched executor lambda
# of ggml_sycl_mul_mat_id. Each card expert's route lease moves into `active_experts`, a local of the lambda, and the
# repacks read a host vector of their pointers. A lease hold, whose type is defined right after the first-submission
# mark and whose object is declared after it, covers every exit: its drain retains the leases to a barrier on the
# stream before every decline and GEMM-stage failure, and its destructor runs the same drain on any other exit, an
# exception included; the success path retains them to the done marker, right after the prompt-down release when that
# runs. The constructor reserves room for one lease per expert, so gathering them in the noexcept destructor never
# allocates. Bodies are pinned whole where the cover is their whole job.
R13_LAMBDA = flex("auto try_pp_onednn_f16_batched = [&]() -> bool {")
R13_CHAIN = [
    ("holder of the leases", flex("std::vector<pp_onednn_batched_expert> active_experts;")),
    ("route lease into the expert", flex("expert.lease = std::move(route.lease);")),
    ("scratch claim", flex("pp_moe_onednn_scratch_claim batched_scratch_claim;")),
    ("first submission mark, then the hold's type",
     flex("pp_batched_submitted = true; struct pp_onednn_batched_lease_hold {")),
    ("hold constructor's reserve",
     flex("pp_onednn_batched_lease_hold(sycl::queue & submit_queue, std::vector<pp_onednn_batched_expert> & active, "
          "const std::vector<sycl::event> & submitted_gemms, pp_moe_onednn_scratch_claim & scratch_claim) : "
          "queue(submit_queue), experts(active), gemm_events(submitted_gemms), claim(scratch_claim) { "
          "leases.reserve(experts.size()); }")),
    ("hold destructor", flex("~pp_onednn_batched_lease_hold() { if (held) { return; } try { drain(); } catch (...) { "
                             "take_leases(); const size_t count = leases.size(); const bool kept = "
                             "ggml_sycl::keep_handles_after_failed_wait(leases);")),
    ("hold gathering", flex("void take_leases() { for (pp_onednn_batched_expert & expert : experts) { if "
                            "(expert.lease.valid()) { leases.push_back(std::move(expert.lease)); } } }")),
    ("hold publication", flex("void hold_until(const sycl::event & until) { if (held) { return; } take_leases(); "
                              "ggml_sycl::retain_handles_until_event_or_keep(leases, until); held = true; }")),
    ("hold drain", flex("void drain() { const sycl::event drained = gemm_events.empty() ? "
                        "queue.ext_oneapi_submit_barrier() : queue.ext_oneapi_submit_barrier(gemm_events); "
                        "hold_until(drained); claim.finish_or_release(); }")),
    ("hold armed after its type",
     flex("}; std::vector<sycl::event> gemm_events; pp_onednn_batched_lease_hold lease_hold(*stream, active_experts, "
          "gemm_events, batched_scratch_claim);")),
    ("pointer vector", flex("std::vector<const void *> repack_srcs;")),
    ("NVFP4 repack", flex("repack_nvfp4_to_woq_nk_batched(repack_srcs.data(),")),
    ("XMX_TILED repack", flex("repack_mxfp4_xmx_tiled_to_woq_coalesced_batched(repack_srcs.data(),")),
    ("SOA repack", flex("repack_mxfp4_soa_to_woq_coalesced_batched(repack_srcs.data(),")),
    ("lease retain", flex("auto retain_expert_leases_until = [&](const sycl::event & until) { "
                          "lease_hold.hold_until(until); };")),
    # The drain marks the phases drained once the leases are held, so a deferred node's decline may re-enter the
    # direct route (Inkling Task 29f2 (llama.cpp-8rmg)); the mark moves no lease.
    ("drain", flex("auto drain_submitted_phases = [&]() { lease_hold.drain(); pp_batched_drained = true; };")),
    ("drain before the GEMM stage's throws", flex("drain_submitted_phases(); if (tiled_claimed_op) {")),
    ("GEMM stage's catch", flex("} catch (const std::exception & e) { return gemm_stage_failed(e.what()); }")),
    ("declined scratchpad", flex("if (gemm_declined) { return gemm_stage_failed(")),
    ("done marker",
     flex("sycl::event done = ggml_sycl_submit_marker<pp_moe_prompt_down_dispatch_done_marker>(*stream);")),
    ("retain right after the prompt-down release",
     flex("const bool released = ggml_sycl_release_moe_tensor_layout(src0, ctx.device, GGML_LAYOUT_SOA); "
          "retain_expert_leases_until(done);")),
    ("retain without the release", flex("} else { retain_expert_leases_until(done); }")),
    ("success return", flex("return true; #else return false; #endif")),
]
# `return` and `throw` statements from the first repack to the success return, nested lambdas' included. 5 leave
# try_pp_onednn_f16_batched: the deferred-expert decline's `return false`, the GEMM stage's two
# `return gemm_stage_failed(...)` and gemm_stage_failed's two `throw`s. The other 21 return from nested lambdas:
# gemm_stage_failed 1, resolve_deferred_expert 4, dequant_expert_f16 4, dequant_phase_batched 8 (its layout lambda's
# one included), the activation-copy and scatter submit lambdas 1 each, and the two compare-switch readers 1 each.
R13_EXITS = 26
# Word counts in the lambda: its catch clauses are the GEMM stage's, the compare readback's and the lease hold's
# destructor's; retain_expert_leases_until is defined once and called by the two success branches; the by-value
# publication is gone; the hold publishes once with _or_keep and keeps once; drain_submitted_phases is defined once and
# called by the GEMM stage's failure and resolve_deferred_expert's three declines; lease_hold is named by its
# declaration and the two forwards only, so no other statement marks it held or takes its leases. A second cover, a
# cover removed or the hold disarmed changes one of these.
R13_WORDS = (("catch", 3), ("retain_expert_leases_until", 3), ("retain_handles_until_event", 0),
             ("retain_handles_until_event_or_keep", 1), ("keep_handles_after_failed_wait", 1),
             ("drain_submitted_phases", 5), ("lease_hold", 3))
# A call that can add an element to `active_experts`. The hold's constructor reserves room for the experts it finds when
# it is built, a little after the first-submission mark; every such call must come before the mark, which also keeps out
# growth in the gap before the hold. A reserve, a clear or a sort is not one.
R13_GROWTH = word("active_experts") + r"\s*\.\s*(?:push_back|emplace_back|emplace|insert|resize|assign)(?!\w)"


def check_r13_owner(src):
    bare = bare_of(src["gs"])
    _, body = definition(src["gs"], R13_LAMBDA, "gs batched executor")
    links = chain(body, R13_CHAIN, "R13")
    names = [name for name, _ in R13_CHAIN]
    region = body[links[names.index("NVFP4 repack")].start():links[-1].start()]
    exits = count(word("return") + r"(?!\w)", region) + count(word("throw") + r"(?!\w)", region)
    assert exits == R13_EXITS, "gs: the batched executor has %d return and throw statements between R13's first " \
        "repack and its success return, the census traced %d: a new one is a new exit. Say what holds each expert's " \
        "lease until the repack kernels are done, regrade R13 in %s, then update this count" % (exits, R13_EXITS, DOC)
    words = tuple(name for name, _ in R13_WORDS)
    got = tuple(count(word(name) + r"(?!\w)", body) for name in words)
    want = tuple(times for _, times in R13_WORDS)
    assert got == want, "gs: the batched executor's words %s occur %s times, the census counts %s (the lease hold " \
        "covers every exit; a second cover, a removed one or a disarmed hold needs a regrade). Regrade R13 in %s and " \
        "update this pin" % (words, got, want, DOC)
    mark = links[names.index("first submission mark, then the hold's type")].start()
    growth = [m.start() for m in re.finditer(R13_GROWTH, body)]
    assert any(at < mark for at in growth), "gs: no call grows active_experts before the batched executor's first " \
        "submission mark: the experts are added some other way, so R13_GROWTH no longer reads them. Update it"
    late = [at for at in growth if at >= mark]
    assert not late, "gs: growth calls on active_experts after the batched executor's first submission mark: %d. The " \
        "lease hold reserves room for the experts it finds when it is constructed, a little after the mark, so " \
        "gathering a later expert's lease in its noexcept destructor can allocate; the pin rejects growth from the " \
        "mark on. Grow it before the mark, or regrade R13 in %s" % (len(late), DOC)
    assert bare.count("try_pp_onednn_f16_batched") == 2, \
        "gs: try_pp_onednn_f16_batched is no longer defined once and called once"


# R5b's retention guard: a type whose destructor drains the stream before its handles go, so an object of it is a cover
# for every exit after it is armed. Its code sites outside its own definition, per enclosing column-0 definition: the
# one object in R5b's function, and none in any other (ggml_sycl_mul_mat_id, which holds R13's executor and R8-R10's
# readers, among them). A reference or pointer to the type counts as a site too.
GUARD = "ggml_sycl_moe_resident_decode_retention"
GUARD_DEF = flex("struct ggml_sycl_moe_resident_decode_retention {")
GUARD_SITES = {"ggml_sycl_mul_mat_id_nvfp4_resident_decode": 1}
_HEAD_RE = re.compile(r"[^;{}]*\{")


def enclosing_definition(bare: str, at: int) -> str:
    """The column-0 definition whose braces hold offset `at` of `bare`: a function's name, the keyword and name of a
    struct, class, union or namespace, or `file scope`. Walks back line by line from `at`."""
    pos = bare.rfind("\n", 0, at) + 1
    while True:
        if re.match(r"[A-Za-z_]", bare[pos:pos + 1]):
            head = _HEAD_RE.match(bare, pos)
            if head and head.end() - 1 < at < match_close(bare, head.end() - 1):
                text = head.group(0)
                named = re.match(r"\s*(struct|class|union|namespace)\s+(\w+)", text) or re.search(r"(\w+)\s*\(", text)
                return " ".join(named.groups()) if named else text.strip()[:60]
        if pos == 0:
            return "file scope"
        pos = bare.rfind("\n", 0, pos - 1) + 1


def check_retention_guards(src):
    bare = bare_of(src["gs"])
    defs = [m for m in re.finditer(GUARD_DEF, bare)]
    assert len(defs) == 1, "gs: the definition of %s occurs %d times, want 1" % (GUARD, len(defs))
    def_end = match_close(bare, defs[0].end() - 1)
    got = {}
    for m in re.finditer(word(GUARD) + r"(?!\w)", bare):
        if not defs[0].start() <= m.start() <= def_end:
            where = enclosing_definition(bare, m.start())
            got[where] = got.get(where, 0) + 1
    assert got == GUARD_SITES, "gs: %s's code sites outside its definition are %s per enclosing definition, the " \
        "census counts %s: a new retention guard is a new cover: regrade the row it covers in %s, then update this " \
        "count" % (GUARD, got, GUARD_SITES, DOC)


# The table readers' hold, defined in common.hpp beside the cached bundle's getter: one definition whose constructor
# takes the table's cached bundle, whose hold_until publishes a copy (so a throw leaves the bundle whole) and only then
# marks it held, and whose destructor holds to a barrier on any exit that has not held, keeping the bundle when that
# throws. Nothing in it waits. Its code sites outside its definition, per file and enclosing column-0 definition, in
# every production source and header under ggml/src/ggml-sycl/ (its tests/ excluded), are R5a's one hold, the two in
# ggml_sycl_mul_mat_id (R8's and R2's), the three in ggml_sycl_moe_decode_pair_dispatch (R9's two and R10's) and R1's
# in the MMVQ entry. Outside ggml-sycl.cpp, which
# snapshot-count reads, the getter's sites are common.hpp's two, its declaration and the hold's constructor's call, and
# none in any other source or header there.
HOLD_DEF = flex("struct moe_ptr_table_bundle_hold {")
HOLD_SITES = {("gs", "ggml_sycl_mul_mat_id_bf16_direct"): 1, ("gs", "ggml_sycl_mul_mat_id"): 2,
              ("gs", "ggml_sycl_moe_decode_pair_dispatch"): 3, ("mmvq", "ggml_sycl_mul_mat_id_vec_q"): 1,
              (FUSED_KEY, "ggml_sycl_qwen4_decode_moe_try"): 3}
CACHED_SNAP_DECL = flex("std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> "
                        "ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(const ggml_tensor_extra_gpu * extra, "
                        "int device);")
HOLD_FORMS = [
    ("its constructor binds the queue it is handed and takes the table's cached bundle",
     flex("queue(submit_queue), bundle(ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(static_cast<"
          "const ggml_tensor_extra_gpu *>(weight->extra), device))")),
    ("it cannot be copied", flex("moe_ptr_table_bundle_hold(const moe_ptr_table_bundle_hold &) = delete;")),
    ("its destructor holds to a barrier on any exit that has not held",
     flex("~moe_ptr_table_bundle_hold() { if (held) { return; } try { hold_until(queue.ext_oneapi_submit_barrier()); "
          "} catch (...) {")),
    ("its destructor keeps the bundle when that throws",
     flex("const bool kept = ggml_sycl::keep_shared_handles_after_failed_wait(bundle);")),
    ("hold_until publishes a copy, then marks it held",
     flex("void hold_until(const sycl::event & until) { if (held) { return; } "
          "ggml_sycl::retain_shared_handles_until_event_or_keep(bundle, until); held = true; }")),
]


def check_bundle_hold(src):
    hpp = bare_of(src["common_hpp"])
    defs = [m for m in re.finditer(HOLD_DEF, hpp)]
    assert len(defs) == 1, "common.hpp: the definition of %s occurs %d times, want 1" % (HOLD, len(defs))
    def_start, def_end = defs[0].start(), match_close(hpp, defs[0].end() - 1)
    body = hpp[def_start:def_end + 1]
    for what, form in HOLD_FORMS:
        assert re.search(form, body), "common.hpp: %s: %s no longer reads as pinned" % (HOLD, what)
    got = tuple(count(calls(name), body) for name in (RETAIN_SHARED, "wait", "wait_and_throw", "catch"))
    assert got == (1, 0, 0, 1), "common.hpp: %s calls the shared retain, wait, wait_and_throw and catch %s times, " \
        "want (1, 0, 0, 1): one publication, no host wait, one handler" % (HOLD, got)
    sites, getters = {}, {}
    for key, source in src.items():
        if key == COMMON_HPP_HEADER:
            continue  # common.hpp, read under "common_hpp"
        bare = bare_of(source)
        inside = (def_start, def_end) if key == "common_hpp" else (-1, -2)
        for m in re.finditer(word(HOLD) + r"(?!\w)", bare):
            if not inside[0] <= m.start() <= inside[1]:
                where = (key, enclosing_definition(bare, m.start()))
                sites[where] = sites.get(where, 0) + 1
        if key != "gs":
            decls = [(d.start(), d.end()) for d in re.finditer(CACHED_SNAP_DECL, bare)]
            for m in re.finditer(calls(CACHED_SNAP), bare):
                if not inside[0] <= m.start() <= inside[1] and not any(a <= m.start() < b for a, b in decls):
                    getters[path_of(key)] = getters.get(path_of(key), 0) + 1
    assert sites == HOLD_SITES, "%s's code sites outside its definition are %s per file and enclosing definition, " \
        "the census counts %s: a new hold is a new reader; add it to DECODE_READERS, PROMPT_READERS or R1's check " \
        "and to the rows in %s" % (HOLD, sites, HOLD_SITES, DOC)
    declared = count(CACHED_SNAP_DECL, hpp)
    assert declared == 1 and not getters, "the cached bundle's getter is declared %d times in common.hpp, want 1, " \
        "and called outside ggml-sycl.cpp other than by the hold's constructor %s: a new caller is a new reader; " \
        "give it a row in %s and a cover" % (declared, getters, DOC)


# R3b, removed: the XMX sorted prompt path's per-expert fallback in `try_xmx_sorted_moe`. It read each expert through a
# pointer no lease of its own held (a cache view, which takes none, or the storage records' payload), dispatched one
# GEMM per expert and waited on the host per expert. None of its forms may come back: no cache view, no read of the
# payload by expert, no per-expert dispatch. After the last fused attempt the function refuses by name, through
# `reject_xmx` for the reason and `fail_and_cleanup` for what the queued kernels use, and the refusal is the last
# statement of its XMX arm: nothing between it and the `#else`.
XMX_SORTED_SIG = r"static\s+bool\s+try_xmx_sorted_moe\s*\("
XMX_SORTED_FORBIDDEN = (
    ("a cache view, which takes no lease", calls("get_view")),
    ("a read of the storage records' payload by expert", word("expert_ptrs_host") + r"\s*\[\s*e\s*\]"),
    ("a per-expert GEMM dispatch", calls("ggml_sycl_xmx_moe_dispatch_expert_ptr_table")),
    ("a per-expert GEMM launch", word("launch_xmx_moe_gemm_") + r"\w*\s*(?:<[^;{}()]*?>\s*)?\("),
    ("a per-expert scale extraction", calls("extract_q8_0_scales")),
    ("an expert streamed through the cache", calls("stream_dma")),
)
XMX_SORTED_LAST_FUSED = calls("try_fused_xmx_moe_mxfp4_soa")
XMX_SORTED_REFUSAL_REASON = "per-expert-fallback-removed"
XMX_SORTED_REFUSAL = re.compile(r'reject_xmx\s*\(\s*"%s"\s*\)\s*;' % re.escape(XMX_SORTED_REFUSAL_REASON))
XMX_SORTED_TAIL = re.compile(XMX_SORTED_REFUSAL.pattern +
                             r"\s*return\s+fail_and_cleanup\s*\(\s*\)\s*;\s*#\s*else(?!\w)")


def xmx_sorted_body(src):
    """(open offset, bare body, code body) of `try_xmx_sorted_moe` in gs: the code body keeps string literals, which
    the bare view blanks, and both keep every offset of the raw text from the body's `{`."""
    text = src["gs"]
    bare = bare_of(text)
    found = list(re.finditer(XMX_SORTED_SIG, bare))
    assert len(found) == 1, "gs: try_xmx_sorted_moe is defined %d times, want 1" % len(found)
    open_at = bare.find("{", found[0].end() - 1)
    close_at = match_close(bare, open_at) if open_at >= 0 else -1
    assert close_at > open_at, "gs: no balanced body after try_xmx_sorted_moe's signature"
    return open_at, bare[open_at:close_at + 1], views(text[open_at:close_at + 1])[0]


def check_xmx_sorted_no_per_expert(src):
    open_at, body, code = xmx_sorted_body(src)
    text = src["gs"]
    back = ["%s (line %s)" % (name, ", ".join(str(line_of(text, open_at + m.start())) for m in hits))
            for name, hits in ((name, list(re.finditer(pattern, body))) for name, pattern in XMX_SORTED_FORBIDDEN)
            if hits]
    assert not back, "gs: try_xmx_sorted_moe has the removed per-expert fallback's forms back: %s. That fallback " \
        "(R3b) read experts through pointers no lease of its own held and waited on the host per expert; a new " \
        "reader there needs a hold and a row in %s" % ("; ".join(back), DOC)
    fused = list(re.finditer(XMX_SORTED_LAST_FUSED, body))
    assert fused, "gs: try_xmx_sorted_moe no longer calls try_fused_xmx_moe_mxfp4_soa, its last fused attempt: " \
        "re-anchor this check on the attempt the refusal follows"
    refusals = list(XMX_SORTED_REFUSAL.finditer(code))
    assert len(refusals) == 1, "gs: try_xmx_sorted_moe refuses with %r at %d code sites, want 1" % (
        XMX_SORTED_REFUSAL_REASON, len(refusals))
    assert refusals[0].start() > fused[-1].end(), "gs: try_xmx_sorted_moe's %r refusal (line %d) comes before its " \
        "last fused attempt (line %d)" % (XMX_SORTED_REFUSAL_REASON, line_of(text, open_at + refusals[0].start()),
                                     line_of(text, open_at + fused[-1].start()))
    assert XMX_SORTED_TAIL.match(code, refusals[0].start()), "gs: try_xmx_sorted_moe's %r refusal (line %d) is not " \
        "`reject_xmx(...); return fail_and_cleanup();` directly before the `#else` of its XMX arm: work after the " \
        "refusal is a new path; give it a row in %s" % (XMX_SORTED_REFUSAL_REASON,
                                                         line_of(text, open_at + refusals[0].start()), DOC)


# R3's work hold and failing exits. The hold takes a copy of the batch's leases when it is declared and of each scratch
# owner as `allocate_owned_scratch` makes it, so releasing a scratch buffer drops only the scratch vector's reference;
# its destructor keeps the copies (parked, or leaked) when an exception leaves the function, a failed barrier's or
# publication's included: keeping is noexcept, so no handler is needed. Every `return fail_and_cleanup();` runs after
# the token sort was queued on the stream (it writes the owned scratch), and the fused MXFP4 SoA GEMM's failed wait
# after a GEMM that reads the experts, so fail_and_cleanup is exactly the hold's publication behind one barrier on the
# stream with `_or_keep`, then the release of the scratch. The scatter's failed wait leaves through fail_and_cleanup
# too, and nothing else in the function releases the scratch.
XMX_SORTED_HOLD_CHAIN = [
    ("work hold type", flex(
        "struct xmx_moe_work_hold { std::vector<ggml_sycl::mem_handle> handles; const int exceptions = "
        "std::uncaught_exceptions(); ~xmx_moe_work_hold() { if (handles.empty() || std::uncaught_exceptions() <= "
        "exceptions) { return; } const size_t count = handles.size(); const bool kept = "
        "ggml_sycl::keep_handles_after_failed_wait(handles);")),
    ("work hold", flex("xmx_moe_work_hold work_hold;")),
    ("the batch's leases",
     flex("for (const auto & operand : batch.operands) { work_hold.handles.push_back(operand.lease()); }")),
    ("each scratch owner", flex("work_hold.handles.push_back(scratch.owner); return resolved.ptr;")),
]
XMX_SORTED_FAIL = flex("auto fail_and_cleanup = [&]() -> bool {")
XMX_SORTED_SCATTER = flex("auto scatter_and_cleanup = [&]() -> bool {")
# fail_and_cleanup's whole body. A statement added there, such as a hold emptied or moved before its publication, a
# return before it or a release before it, changes what a failing exit holds.
XMX_SORTED_FAIL_BODY = re.compile(r"\{\s*" + flex(
    "ggml_sycl::retain_handles_until_event_or_keep(work_hold.handles, stream->ext_oneapi_submit_barrier()); "
    "cleanup_all(); return false;") + r"\s*\}")
# The calls of cleanup_all in the function: the success path's, after its scatter, and fail_and_cleanup's.
XMX_SORTED_CLEANUP_CALLS = 2
# After the token sort is queued, the one `return false;` in the function is fail_and_cleanup's: a refusal there
# that frees the scratch itself releases it under the sort.
XMX_SORTED_SORT = calls("moe_sort_tokens_by_expert_async")


def lambda_body(body: str, head: str, name: str) -> tuple:
    found = list(re.finditer(head, body))
    assert len(found) == 1, "gs: try_xmx_sorted_moe defines %s %d times, want 1" % (name, len(found))
    open_at = found[0].end() - 1
    close_at = match_close(body, open_at)
    assert close_at > open_at, "gs: %s in try_xmx_sorted_moe has no balanced body" % name
    return found[0].start(), body[open_at:close_at + 1]


def check_xmx_sorted_failure_hold(src):
    _, body, _ = xmx_sorted_body(src)
    held = chain(body, XMX_SORTED_HOLD_CHAIN, "R3")
    fail_at, fail = lambda_body(body, XMX_SORTED_FAIL, "fail_and_cleanup")
    scatter_at, scatter = lambda_body(body, XMX_SORTED_SCATTER, "scatter_and_cleanup")
    assert held[0].start() < fail_at < scatter_at, "gs: try_xmx_sorted_moe must define its work hold type, then " \
        "fail_and_cleanup, then scatter_and_cleanup, whose failed scatter wait leaves through fail_and_cleanup"
    assert XMX_SORTED_FAIL_BODY.fullmatch(fail), "gs: fail_and_cleanup is no longer just the work hold's " \
        "publication behind a barrier with _or_keep, cleanup_all() and return false: a hold emptied or moved before " \
        "its publication, a return before it or a release before it frees what the queued kernels use; regrade R3 " \
        "in %s" % DOC
    exits = (count(r"return\s+false\s*;", scatter), count(r"return\s+fail_and_cleanup\s*\(\s*\)\s*;", scatter))
    assert exits == (0, 1), "gs: scatter_and_cleanup has %d `return false;` and %d `return fail_and_cleanup();`, " \
        "want 0 and 1: its failed scatter wait runs after the GEMMs and the scatter were queued, so it must hold " \
        "their leases and scratch behind the barrier fail_and_cleanup takes; regrade R3 in %s" % (
            exits[0], exits[1], DOC)
    sorts = list(re.finditer(XMX_SORTED_SORT, body))
    assert len(sorts) == 1, "gs: try_xmx_sorted_moe queues the token sort at %d sites, want 1" % len(sorts)
    after_sort = body[sorts[0].end():]
    xmx_arm_end = re.search(r"#\s*else(?!\w)", after_sort)
    assert xmx_arm_end, "gs: try_xmx_sorted_moe has no `#else` after its token sort"
    after_sort = after_sort[:xmx_arm_end.start()]
    late = (count(r"return\s+false\s*;", after_sort), count(r"return\s+reject_xmx\s*\(", after_sort))
    assert late == (1, 0), "gs: after its token sort is queued, try_xmx_sorted_moe has %d `return false;` and %d " \
        "`return reject_xmx(`, want 1 (fail_and_cleanup's) and 0: a refusal there that frees the scratch itself " \
        "releases it under the sort; leave through fail_and_cleanup, or move the refusal before the sort, and " \
        "regrade R3 in %s" % (late[0], late[1], DOC)
    cleanups = count(calls("cleanup_all"), body)
    assert cleanups == XMX_SORTED_CLEANUP_CALLS, "gs: try_xmx_sorted_moe calls cleanup_all %d times, the census " \
        "counts %d (the success path's after its scatter and fail_and_cleanup's after its hold): a new call releases " \
        "the owned scratch with no barrier behind the kernels queued on it; regrade R3 in %s" % (
            cleanups, XMX_SORTED_CLEANUP_CALLS, DOC)


# gs `moe_ptrs_ptr(` code sites. The 12:
#   3 private-test fixtures (R5f), one of them the gated reader of test_expert_loan_pointer_table_leases_case;
#   1 preload probe, no kernel (R5e);
#   1 the upload's return (P1);
#   3 in the fusion table query: a validity check and its two returns, which hand the table to kernels (R8-R10 and the
#     other callers counted in TABLE_SOURCES);
#   2 validity checks in ggml_sycl_update_moe_ptr_table (P2);
#   2 kernel readers that read the table directly: the XMX MoE path (R3) and R5d's dead read.
# The other readers reach the table through a snapshot bundle or a table source, counted above.
GS_MOE_PTRS_PTR_SITES = 12


def check_moe_ptrs_ptr_count(src):
    got = count(calls("moe_ptrs_ptr"), bare_of(src["gs"]))
    assert got == GS_MOE_PTRS_PTR_SITES, "gs: %d moe_ptrs_ptr( code sites, the census counts %d: grade the new site " \
        "in %s, then change the number. %s" % (got, GS_MOE_PTRS_PTR_SITES, DOC, NEW_SITE)


CHECKS = [
    ("sources", "the four pinned sources and the production headers exist and are not empty", check_sources),
    ("setter-ref", "the setter's stream is a sycl::queue &, so a replacement always has a queue for its barrier",
     check_setter_ref),
    ("setter-retain", "outside recording, room is reserved before the append, a restore guard is armed before the "
     "stream barrier, the statement right after take_all() publishes the old leases with _or_keep behind that barrier "
     "with no condition, the guard is dismissed after it, and the guard's body is the census's", check_setter_retain),
    ("setter-recording", "under graph recording, the setter hands a copy of the new leases to the graph sink",
     check_setter_recording),
    ("setter-callers", "the setter's two callers hand it ctx.stream(), and they and the lease-bag replacement seam "
     "are its only callers",
     check_setter_callers),
    ("update-stream", "ggml_sycl_update_moe_ptr_table never reassigns its stream after declaring it",
     check_update_stream),
    ("bag-sites", "the lease bag's code sites per file are the writer census", check_bag_sites),
    ("table-sources", "the gs functions that return a table, and their code sites, are the census",
     check_table_sources),
    ("table-takers", "the header functions with a table parameter, and their gs calls, are the census",
     check_table_takers),
    ("mmvq-r1-count", "mmvq reads no extra's table and builds none; its table-handle reads are the census count",
     check_mmvq_r1_count),
    ("r1-table-required", "R1's caller returns before the MMVQ entry's call when it has no table, and the entry "
     "refuses a null one and never replaces it", check_r1_table_required),
    ("r1-hold", "R1: the MMVQ entry takes its table's cached bundle into a hold before its compact build, leaves "
     "through the five traced refusals before its hand-off, and hands the hold and the compact list's snapshot one "
     "barrier after its kernels, in the body's own block", check_r1_hold),
    ("snapshot-count", "gs dispatch-bundle snapshot sites, and the snapshot and getter sites that read a table, are "
     "the census counts", check_snapshot_count),
    ("snapshots-retained", "every gs dispatch-bundle snapshot is retained before the next or the end of its block, "
     "and every cached-bundle getter call by the shared retain", check_snapshots_retained),
    ("r5d-decl", "R5d: moe_hybrid_with_plan is one const, declared once, at 4 code sites", check_r5d_decl),
    ("r5d-nesting", "R5d: its read is in the else of an if nested inside an if on the same const (unreachable)",
     check_r5d_nesting),
    ("decode-readers", "R5a, R8, R9 and R10 each take each table's cached dispatch bundle into a hold declared "
     "directly before the dispatch, and hand it the dispatch's event (R8-R10: or a barrier on ctx.stream()) in a "
     "statement that every path from the dispatch reaches", check_decode_readers),
    ("prompt-readers", "R2 takes its table's cached dispatch bundle into a hold declared directly before its dispatch, "
     "and hands it the dispatch's event or a barrier on ctx.stream() in a statement that every path from the dispatch "
     "reaches", check_prompt_readers),
    ("fused-reader", "R14, the Qwen4 fused decode launch, holds its three tables' cached dispatch bundles from "
     "directly before the launch to the launch's last event", check_fused_readers),
    ("bundle-slots", "the cached dispatch bundle holds every slot handle with identity beside the bag's leases and the "
     "table's handle", check_bundle_slots),
    ("slot-writers", "the slots' code sites per file are the census, none is in another header, and every production "
     "slot writer drops the cached bundle", check_slot_writers),
    ("slot-reads", "each slot site outside the slot writers reads as its pinned text", check_slot_reads),
    ("r8-dispatcher", "R8: mmvq_moe_batched_dispatch submits on ctx.stream() and retains and snapshots nothing",
     check_r8_dispatcher),
    ("r9-r10-dispatchers", "R9/R10: the pair GLU dispatcher retains only in its prepack arm, the cached-Q8 down "
     "dispatcher not at all, and neither snapshots", check_r9_r10_dispatchers),
    ("r12-owner", "R12: the MMID direct route's table and leases go into its own owner, released by its terminal task",
     check_r12_owner),
    ("r13-owner", "R13: the batched executor's lease hold, armed at the first submission, holds the route leases to a "
     "barrier on every exit, and the success path retains them to the done marker", check_r13_owner),
    ("retention-guards", "R5b's retention guard type has one object, in R5b's function, and no site in any other "
     "definition", check_retention_guards),
    ("xmx-sorted-no-per-expert", "R3b is removed: try_xmx_sorted_moe takes no cache view, reads no record payload by "
     "expert and dispatches no per-expert GEMM, and after its last fused attempt refuses by name with nothing after "
     "the refusal", check_xmx_sorted_no_per_expert),
    ("xmx-sorted-failure-hold", "R3: a work hold takes the batch's leases and every scratch owner and keeps them when "
     "an exception leaves the function; fail_and_cleanup publishes it behind one barrier with _or_keep before it "
     "releases the scratch, and the scatter's failed wait leaves through it", check_xmx_sorted_failure_hold),
    ("bundle-hold", "the table readers' hold, in common.hpp, takes the cached bundle at construction, publishes a "
     "copy, holds to a barrier from its destructor and keeps the bundle when that throws, with no host wait; its sites "
     "are the seven holds of R1, R2, R5a and R8-R10, and outside ggml-sycl.cpp only its constructor calls the getter",
     check_bundle_hold),
    ("moe-ptrs-ptr-count", "gs moe_ptrs_ptr( code sites are the census count", check_moe_ptrs_ptr_count),
]


def evaluate(src) -> dict:
    """{check key: failure message, or None when it passes}."""
    result = {}
    for key, _, check in CHECKS:
        try:
            check(src)
        except Exception as error:  # noqa: BLE001 -- a missing anchor fails its check like a wrong one
            result[key] = "%s: %s" % (type(error).__name__, error)
        else:
            result[key] = None
    return result


MMID = "static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {"
R13_DONE = "            sycl::event done = ggml_sycl_submit_marker<pp_moe_prompt_down_dispatch_done_marker>(*stream);\n"
R13_SOA_INDENT = " " * 62
R13_SUBMITTED = "            pp_batched_submitted = true;\n"
R13_ELSE_RETAIN = "            } else {\n                retain_expert_leases_until(done);\n            }\n"
R13_WOQ_FALLBACK = "            if (pp_woq_arm && !pp_woq_nvfp4 && !mxfp4_repack_batched) {\n"
# The lease hold's lines, as clang-format writes them.
R13_GEMM_EVENTS_DECL = "            std::vector<sycl::event>     gemm_events;\n"
R13_HOLD_ARMED = ("            pp_onednn_batched_lease_hold lease_hold(*stream, active_experts, gemm_events, "
                  "batched_scratch_claim);\n")
R13_HOLD_TAKE_ON_FAILURE = "                        take_leases();\n"
R13_HOLD_COUNT = "                        const size_t count = leases.size();\n"
R13_HOLD_TAKE = "                    take_leases();\n"
R13_HOLD_PUBLISH = "                    ggml_sycl::retain_handles_until_event_or_keep(leases, until);\n"
R13_HOLD_HELD = "                    held = true;\n"
R13_HOLD_RESERVE = "                    leases.reserve(experts.size());\n"
R13_DRAIN_FORWARD = ("            auto drain_submitted_phases = [&]() {\n"
                     "                lease_hold.drain();\n"
                     "                pp_batched_drained = true;\n            };\n")
NVFP4_REPACK_DECL = "void repack_nvfp4_to_woq_nk_batched(const void * const * srcs,"
# A cover for R8, R9 or R10 written the way their dispatchers hold their other temporaries: the table's dispatch bundle
# moved into the dispatcher's own `local_temps`, released after its kernel. The dispatcher-body pins read no
# `local_temps.add`, so they must see this cover through its snapshot.
SNAP_INTO_LOCAL_TEMPS = ("    for (ggml_sycl::mem_handle & held : ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(\n"
                         "             static_cast<const ggml_tensor_extra_gpu *>(src0->extra), ctx.device, false, "
                         "false)) {\n        local_temps.add(std::move(held));\n    }\n")
R8_LOCAL_TEMPS = ("    mmvq_deferred_temp_release local_temps(stream);\n"
                  "    void *                     q8_1_buffer = nullptr;\n")
R9_LOCAL_TEMPS = ("    mmvq_deferred_temp_release local_temps(stream);\n"
                  "    auto                       alloc_i32_scratch = [&](int32_t *& ptr, size_t count, const char * "
                  "cohort) {\n")
R10_LOCAL_TEMPS = "    mmvq_deferred_temp_release       local_temps(stream);\n"
R5A_SUBMIT = ("    bool                      submitted = false;\n"
              "    sycl::event kernel_event = ggml_sycl_profile_submit(")
# R5a's hold and the statement that holds it. R8's declaration is the same text deeper, so a case that touches R5a's
# alone anchors on it together with R5A_SUBMIT.
R5A_HOLD = "    moe_ptr_table_bundle_hold table_hold(src0, ctx.device, *ctx.stream());\n"
R5A_HOLD_UNTIL = "    table_hold.hold_until(kernel_event);\n"
R8_HOLD = "                moe_ptr_table_bundle_hold table_hold(src0, ctx.device, *ctx.stream());\n"
R8_HOLD_UNTIL = "                    table_hold.hold_until(table_done);\n"
R9_HOLDS = ("                moe_ptr_table_bundle_hold gate_hold(pair.gate_weight, ctx.device, *ctx.stream());\n"
            "                moe_ptr_table_bundle_hold up_hold(pair.up_weight, ctx.device, *ctx.stream());\n")
R9_UP_HOLD_UNTIL = "                    up_hold.hold_until(table_done);\n"
# R9's hold block opener, down to the event it names: R8's block opens at the same depth.
R9_BLOCK_OPEN = ("                {\n                    const sycl::event table_done =\n"
                 "                        glu_event_set ? ")
# The hold type's texts, as clang-format writes them.
HOLD_CTOR_END = ("            static_cast<const ggml_tensor_extra_gpu *>(weight->extra),\n"
                 "            device)) {}\n")
HOLD_KEEP_LINE = "            const bool   kept  = ggml_sycl::keep_shared_handles_after_failed_wait(bundle);\n"
HOLD_PUBLISH = "ggml_sycl::retain_shared_handles_until_event_or_keep(bundle, until);\n        held = true;\n"
HOLD_BARRIER = "hold_until(queue.ext_oneapi_submit_barrier());"
LONG_COMMENT = "".join("    // The kernel profile row above times the event it is handed; this comment line explains a "
                       "detail %02d.\n" % i for i in range(24))
SNAP_DEF_LINE = ("std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle("
                 "const ggml_tensor_extra_gpu * extra,\n")
REWRAP_SNAP_DEFINITION = [("gs", SNAP_DEF_LINE, SNAP_DEF_LINE.replace("(", "(\n    ", 1))]
SETTER_STREAM_PARAM = "                                               sycl::queue &                      stream) {\n"
SETTER_RESERVE_LINE = "    leases.reserve(leases.size() + 1 + active_leases.size());\n"
SETTER_RESTORE = "        moe_lease_bag_restore_on_throw     restore{ active_leases, leases, old_leases };\n"
SETTER_BARRIER = "        const sycl::event                  replaced = stream.ext_oneapi_submit_barrier();\n"
SETTER_TAKE = "        old_leases                                  = active_leases.take_all();\n"
SETTER_PUBLISH = "        ggml_sycl::retain_handles_until_event_or_keep(old_leases, replaced);\n"
SETTER_DISMISS = "        restore.dismissed = true;\n"
RESTORE_TAKEN_LOOP = ("        for (ggml_sycl::mem_handle & lease : taken) {\n"
                      "            fresh.push_back(std::move(lease));\n        }\n")
R1_TABLE_DECLS = ("    const sycl::event    table_event     = retained_table_event ? *retained_table_event : "
                  "sycl::event{};\n")
R1_REFUSAL = ("    if (!retained_expert_ptrs) {\n"
              "        mmvq_moe_trace(src0, \"missing_ptr_table\", ctx.device, (int) layout, forced_layout != nullptr, "
              "batch_size, -1,\n"
              "                       host_weights, false, false, false);\n        return false;\n    }\n")
R1_CALLER_CHECK = "            if (!retained_ptrs) {\n                return false;\n            }\n"
R1_RETAIN = "            ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle), table_done);\n"
R1_HOLD = "    moe_ptr_table_bundle_hold table_hold(src0, ctx.device, *ctx.stream());\n"
R1_COMPACT = ("    const bool                allow_compact_alloc = !g_ggml_sycl_graph_recording;\n"
              "    const bool                compact_ready =\n"
              "        expert_ptrs && ggml_sycl_moe_prepare_compact_list(ctx, src0, total_batches, "
              "allow_compact_alloc);\n")
R1_HAND_OFF_LINES = ("    const sycl::event table_done = stream->ext_oneapi_submit_barrier();\n"
                     "    table_hold.hold_until(table_done);\n")
R1_DISPATCH_PTRS = "    const void * const * dispatch_ptrs = expert_ptrs;\n"
R1_HAND_OFF_COMMENT = ("    // One barrier after the kernel holds both: table_hold's bundle, and the snapshot of the "
                       "compact list and its\n")
# R2's hold line is the tail of R8's, which is indented further: anchor it with R2's dispatch line.
R2_HOLD = "            moe_ptr_table_bundle_hold table_hold(src0, ctx.device, *ctx.stream());\n"
R2_DISPATCH_LINE = "            const bool                batched_ok = mmvq_moe_batched_dispatch(\n"
R2_CALL_END = "                &completion_event_set, dispatch_deps.empty() ? nullptr : &dispatch_deps);\n"
R2_BLOCK_OPEN = "            {\n                const sycl::event table_done =\n"
R2_BLOCK = (R2_BLOCK_OPEN + "                    completion_event_set ? completion_event : "
            "ctx.stream()->ext_oneapi_submit_barrier();\n"
            "                table_hold.hold_until(table_done);\n            }\n")
R5C_RETAIN = ("                if (!ptr_table_dispatch_bundle.empty()) {\n"
              "                    ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle),\n"
              "                                                          prompt_down_dispatch_done_set ?\n"
              "                                                              prompt_down_dispatch_done :\n"
              "                                                              stream->ext_oneapi_submit_barrier());\n"
              "                }\n")
R5A_RETAIN = ("    ggml_sycl::retain_handles_until_event(std::move(retained), kernel_event);\n"
              "    ctx.moe_graphs_disabled_once = true;\n")
R5A_REFUSAL = "    if (!submitted) {\n        refuse(\"the kernel refused the shape\");\n    }\n"
R5A_LAMBDA_RETURN = ("        submitted = ggml_sycl::moe_bf16_direct_submit(queue, table, src1_dev, ids_dev, dst_dev, "
                     "shape, &last);\n        return last;\n")
R5D_DECL = "    const bool moe_hybrid_with_plan  = ne12 == 1 || selected_hybrid_route;\n"
R3_READ = ("            expert_ptrs_device = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device));\n"
           "        }\n")
R8_CLONE = ("                    std::vector<ggml_sycl::mem_handle> table_bundle = "
            "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(\n"
            "                        static_cast<const ggml_tensor_extra_gpu *>(src0->extra), ctx.device, "
            "false, false,\n"
            "                        moe_dispatch_bundle_dedup::NONE);\n"
            "                    ggml_sycl::retain_handles_until_event(std::move(table_bundle), table_done);\n")
MOE_ROUTE_EPOCH = "inline std::atomic<uint64_t> & moe_route_table_replan_epoch() {\n"
# ggml_sycl_mul_mat_id's second arm's copy of a slot (the first arm wraps the same expression otherwise).
MMID_SLOT_COPY = ("                                    ggml_sycl::mem_handle candidate_handle =\n"
                  "                                        src0_extra->weight().moe_expert_handles[ctx.device]"
                  "[static_cast<size_t>(i02)];\n")
PROBE_SLOT_REF = ("        const ggml_sycl::mem_handle & stored_handle = extra->weight().moe_expert_handles[device][e];"
                  "\n")
MMVQ_SLOT_READ = "            const auto & handles = extra->weight_ext->moe_expert_handles[device];\n"
# The XMX sorted path's refusal after its last fused attempt, where the per-expert fallback (R3b) began.
XMX_SORTED_REFUSAL_LINES = "    reject_xmx(\"per-expert-fallback-removed\");\n    return fail_and_cleanup();\n"
# The XMX sorted path's work hold and fail_and_cleanup's publication, and the scatter's failed-wait exit, as
# clang-format writes them.
XMX_HOLD_LEASE_PUSH = "        work_hold.handles.push_back(operand.lease());\n"
XMX_HOLD_SCRATCH_PUSH = "        work_hold.handles.push_back(scratch.owner);\n"
XMX_HOLD_ON_THROW = "            if (handles.empty() || std::uncaught_exceptions() <= exceptions) {\n"
XMX_HOLD_KEEP = "            const bool   kept  = ggml_sycl::keep_handles_after_failed_wait(handles);\n"
XMX_FAIL_PUBLISH = ("        ggml_sycl::retain_handles_until_event_or_keep(work_hold.handles, "
                    "stream->ext_oneapi_submit_barrier());\n")
XMX_SCATTER_FAIL = ("                return fail_and_cleanup();\n            }\n        }\n"
                    "        if (g_ggml_sycl_debug && !g_ggml_sycl_graph_recording) {\n")

# (name, [(file, precondition text, or None for the whole file, replacement)], the check that must catch it). Each is
# a plausible good-faith edit, or an accident to a file.
MUTANTS = [
    # A header emptied by a truncated write: every taker it declares would leave the census with no other failure.
    # This one declares none, so nothing else sees it.
    ("pinned-header-emptied", [("hdr:ggml/src/ggml-sycl/presets.hpp", None, "")], "sources"),
    # The stream back to a pointer, which a caller can pass null: a replacement could then have no queue to barrier.
    ("setter-stream-back-to-a-pointer", [("gs", SETTER_STREAM_PARAM, SETTER_STREAM_PARAM.replace("&", "*", 1))],
     "setter-ref"),
    # A third publisher of the table's leases, which hands the setter a queue of its own choosing.
    ("setter-gains-a-third-caller",
     [("gs", MMID,
       "static void ggml_sycl_moe_republish_ptr_table_leases(ggml_tensor_extra_gpu * extra, int device,\n"
       "                                                     std::vector<ggml_sycl::mem_handle> leases,\n"
       "                                                     sycl::queue &                      queue) {\n"
       "    ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(leases), queue);\n}\n\n" + MMID)],
     "setter-callers"),
    # A read of the extra's own table in the vec_q entry, beside its caller's.
    ("mmvq-reads-the-extras-table",
     [("mmvq", R1_TABLE_DECLS, R1_TABLE_DECLS + "    const void * const * resident_table =\n"
       "        src0_extra ? static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device)) : nullptr;\n")],
     "mmvq-r1-count"),
    # The vec_q entry rebuilds the extra's table before its kernel, as the removed arm did.
    ("mmvq-rebuilds-the-table",
     [("mmvq", R1_TABLE_DECLS, R1_TABLE_DECLS + "    sycl::event rebuilt;\n"
       "    if (!ggml_sycl_update_moe_ptr_table(ctx, src0, ids, layout, &rebuilt)) {\n        return false;\n    }\n")],
     "mmvq-r1-count"),
    # The entry's null-table refusal deleted: a call with no table would reach the kernel with none.
    ("vec-q-null-table-refusal-removed", [("mmvq", R1_REFUSAL, "")], "r1-table-required"),
    # The entry replaces its caller's table with one it reads itself.
    ("vec-q-replaces-the-callers-table",
     [("mmvq", R1_TABLE_DECLS, R1_TABLE_DECLS + "    if (host_weights) {\n"
       "        expert_ptrs = static_cast<const void * const *>(src0_extra->weight_ext->moe_ptrs_view(ctx.device));\n"
       "    }\n")], "r1-table-required"),
    # The caller drops its null check and calls the entry with whatever the upload returned.
    ("r1-caller-drops-its-null-check", [("gs", R1_CALLER_CHECK, "")], "r1-table-required"),
    # R1's retain replaced by a use of the bundle: the snapshot's handles go at the end of its scope, with the kernel
    # still queued.
    ("r1-retain-replaced-by-a-use", [("mmvq", R1_RETAIN, "            (void) ptr_table_dispatch_bundle;\n")],
     "r1-hold"),
    # R1's hold gone, and its hand-off with it: nothing of R1's own holds the table's leases or slots, and a layout
    # release frees an expert under the queued kernel.
    ("r1-hold-removed", [("mmvq", R1_HOLD, ""), ("mmvq", "    table_hold.hold_until(table_done);\n", "")], "r1-hold"),
    # R1's hold taken on the activations: their extra has no table, so it holds nothing.
    ("r1-hold-on-the-activations",
     [("mmvq", R1_HOLD, R1_HOLD.replace("table_hold(src0,", "table_hold(src1,"))], "r1-hold"),
    # R1's hold in a block of its own, with the compact build's flags so that the hold still directly precedes them:
    # the block ends, holding to a barrier, before the build and the kernels that read the table are queued.
    ("r1-hold-in-its-own-block", [("mmvq", R1_HOLD + R1_COMPACT, "    {\n" + R1_HOLD + R1_COMPACT + "    }\n")],
     "r1-hold"),
    # R1's hold taken after the compact build: the build that reads the table is queued before the bundle is taken.
    ("r1-hold-after-the-compact-build", [("mmvq", R1_HOLD + R1_COMPACT, R1_COMPACT + R1_HOLD)], "r1-hold"),
    # R1's hold handed the compact build's event, which completes before the kernels that read the table.
    ("r1-hand-off-to-the-build-event",
     [("mmvq", "    table_hold.hold_until(table_done);\n", "    table_hold.hold_until(compact_build_event);\n")],
     "r1-hold"),
    # R1's hold handed a default event, complete at once: the bundle goes before the kernels run.
    ("r1-hand-off-to-a-default-event",
     [("mmvq", R1_HAND_OFF_LINES,
       R1_HAND_OFF_LINES.replace("stream->ext_oneapi_submit_barrier()", "sycl::event{}"))], "r1-hold"),
    # A second hold_until in R1's window, at the compact build: the hold is marked held before the kernels are queued.
    ("r1-held-at-the-compact-build",
     [("mmvq", R1_DISPATCH_PTRS, "    table_hold.hold_until(compact_build_event);\n" + R1_DISPATCH_PTRS)], "r1-hold"),
    # The compact build reads the caller's table by its parameter name before R1's hold is taken.
    ("r1-table-read-before-the-hold",
     [("mmvq", R1_HOLD,
       "    (void) ggml_sycl_build_moe_compact_list(*stream, nullptr, retained_expert_ptrs, ids_d, n_ids, num_tokens, "
       "ne02, ids_nb0, ids_nb1, nullptr, {});\n" + R1_HOLD)], "r1-hold"),
    # A sixth refusal between R1's hold and its hand-off: an exit the census did not trace.
    ("r1-sixth-refusal",
     [("mmvq", R1_DISPATCH_PTRS, R1_DISPATCH_PTRS + "    if (!dispatch_ptrs) {\n        return false;\n    }\n")],
     "r1-hold"),
    # An early success before R1's hand-off: the compact list's snapshot is not retained on that path.
    ("r1-returns-true-before-the-hand-off",
     [("mmvq", R1_HAND_OFF_COMMENT,
       "    if (!have_kernel_event) {\n        return true;\n    }\n" + R1_HAND_OFF_COMMENT)],
     "r1-hold"),
    # R1's hand-off made conditional: a path that skips it leaves the compact list's snapshot unretained.
    ("r1-hand-off-under-a-condition",
     [("mmvq", R1_HAND_OFF_LINES,
       "    if (have_kernel_event) {\n    " + R1_HAND_OFF_LINES.replace("\n    ", "\n        ") + "    }\n")],
     "r1-hold"),
    # R2's hold taken after its dispatch: the bundle is taken after the kernels are queued.
    ("r2-hold-taken-after-the-dispatch", [("gs", R2_HOLD + R2_DISPATCH_LINE, R2_DISPATCH_LINE),
                                          ("gs", R2_CALL_END, R2_CALL_END + R2_HOLD)],
     "prompt-readers"),
    # R2's hold statement deleted: the hold holds to its destructor's barrier at the end of the block, which also
    # covers the kernels, but at a barrier the dispatch's event makes needless; the pin is on the form.
    ("r2-hold-until-removed", [("gs", R2_BLOCK, "")], "prompt-readers"),
    # R2's hold statement made conditional on the dispatch's success: a refused dispatch may already have queued its
    # compact-list build, and leaves its hold to the destructor's barrier.
    ("r2-retains-only-on-success",
     [("gs", R2_BLOCK_OPEN, R2_BLOCK_OPEN.replace("            {\n", "            if (batched_ok) {\n"))],
     "prompt-readers"),
    # R2's table_done bound to a default event, which is complete at once: the bundle goes before the kernels run.
    ("r2-event-replaced",
     [("gs", "completion_event_set ? completion_event : ctx.stream()->ext_oneapi_submit_barrier();", "sycl::event{};")],
     "prompt-readers"),
    # An exit between R2's dispatch and its hold statement.
    ("r2-returns-before-its-hold",
     [("gs", R2_CALL_END, R2_CALL_END + "            if (!completion_event_set && dispatch_deps.empty()) {\n"
       "                return false;\n            }\n")], "prompt-readers"),
    # R2 back on a per-dispatch snapshot of the bag and the table's handle, which misses the slots' own handles.
    ("r2-back-on-the-snapshot",
     [("gs", R2_HOLD + R2_DISPATCH_LINE, R2_DISPATCH_LINE),
      ("gs", R2_BLOCK, "            {\n                std::vector<ggml_sycl::mem_handle> ptr_table_dispatch_bundle =\n"
       "                    ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(src0_extra, ctx.device);\n"
       "                ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle),\n"
       "                                                      completion_event_set ? completion_event :\n"
       "                                                                             "
       "stream->ext_oneapi_submit_barrier());\n            }\n")], "prompt-readers"),
    # R2's dispatch no longer handed the event pair table_done reads: the event stays default and the flag clear.
    ("r2-dispatch-not-handed-the-event",
     [("gs", "&completion_event,\n                &completion_event_set,", "nullptr,\n                nullptr,")],
     "prompt-readers"),
    # A sixth snapshot, retained in its own function: the count still sees a new reader.
    ("sixth-snapshot-retained",
     [("gs", MMID,
       "static void ggml_sycl_moe_hold_ptr_table_until(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,\n"
       "                                               sycl::event done) {\n"
       "    std::vector<ggml_sycl::mem_handle> held = ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(\n"
       "        static_cast<const ggml_tensor_extra_gpu *>(src0->extra), ctx.device);\n"
       "    ggml_sycl::retain_handles_until_event(std::move(held), done);\n}\n\n" + MMID)], "snapshot-count"),
    # A new caller of the cached bundle's getter, retained in its own function: the reader count still sees it. The
    # bundle is named before its retain, as R5b's is and as moe_ptr_table_bundle_hold's member is: a retain that
    # wraps the getter call lies before the getter's window, and snapshots-retained reports it.
    ("new-cached-bundle-caller-retained",
     [("gs", MMID,
       "static void ggml_sycl_moe_hold_cached_bundle_until(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,\n"
       "                                                  sycl::event done) {\n"
       "    std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> held =\n"
       "        ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(\n"
       "            static_cast<const ggml_tensor_extra_gpu *>(src0->extra), ctx.device);\n"
       "    ggml_sycl::retain_shared_handles_until_event_or_keep(std::move(held), done);\n}\n\n" + MMID)],
     "snapshot-count"),
    # R5a's retain deleted: its snapshot's handles go when the function returns, with the kernel still queued.
    ("r5a-retain-deleted", [("gs", R5A_RETAIN, R5A_RETAIN.split("\n", 1)[1])], "snapshots-retained"),
    # R5c's retain deleted. The prompt-down marker's other retains precede it in its lambda; the block that holds R5c's
    # snapshot holds no other retain.
    ("r5c-retain-deleted", [("gs", R5C_RETAIN, "")], "snapshots-retained"),
    # An opener left unclosed after R5a's snapshot, in a function at file scope: its block's braces never balance, and
    # the check must fail rather than read to the end of the file, where other retains lie.
    ("unclosed-opener-after-r5a-snapshot", [("gs", R5A_SUBMIT, "    if (shape.n_tokens > 0) {\n" + R5A_SUBMIT)],
     "snapshots-retained"),
    # The same imbalance spelled as an #if/#else pair of openers, which LIMITS says fails in a function body at file
    # scope (after a snapshot in a nested block it is not seen).
    ("ifdef-pair-of-openers-after-r5a-snapshot",
     [("gs", R5A_SUBMIT, "#ifdef GGML_SYCL_MOE_BF16_DIRECT_TRACE\n    if (ggml_sycl_kernel_profile_enabled()) {\n"
       "#else\n    if (!ggml_sycl_kernel_profile_enabled()) {\n#endif\n        ctx.moe_graphs_disabled_once = true;\n"
       "    }\n" + R5A_SUBMIT)], "snapshots-retained"),
    # A new use of R5d's condition, which could make R5d's read reachable.
    ("r5d-condition-gains-a-use",
     [("gs", R5D_DECL, R5D_DECL + "    const bool moe_hybrid_decode     = moe_hybrid_with_plan && ne12 == 1;\n")],
     "r5d-decl"),
    # A twelfth gs read of the extra's table: R3 reads it a second time.
    ("gs-reads-the-table-a-twelfth-time",
     [("gs", R3_READ, R3_READ + "        const void * const * recorded_ptrs_device =\n"
       "            src0_extra ? static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device)) :\n"
       "                         nullptr;\n")], "moe-ptrs-ptr-count"),
    ("r5d-made-live",
     [("gs", "        if (moe_hybrid_with_plan) {\n            // Not recordable:",
       "        if (moe_hybrid_with_plan && ne12 == 1) {\n            // Not recordable:")], "r5d-nesting"),
    ("new-no-retain-query-reader",
     [("gs", "ggml_sycl_moe_decode_direct_table(ctx, src0, ids->ne[0], &direct_layout);\n",
       "ggml_sycl_moe_decode_direct_table(ctx, src0, ids->ne[0], &direct_layout);\n"
       "            const void * const * gate_table =\n"
       "                moe_fusion_full_local_ptr_table(src0, ctx.device, direct_layout);\n")],
     "table-sources"),
    # R8's hold_until deleted: the hold then holds to a barrier from its destructor, after the `if` on the result.
    ("r14-down-hold-until-removed", [(FUSED_KEY, "    hold_down.hold_until(done);\n", "")], "fused-reader"),
    ("r8-hold-until-removed", [("gs", R8_HOLD_UNTIL, "")], "decode-readers"),
    # R8 back on a per-dispatch clone of the bag and the table's handle: the slots the bag does not cover go unheld.
    ("r8-back-on-the-clone", [("gs", R8_HOLD_UNTIL, R8_CLONE)], "decode-readers"),
    # R8's hold statement put under `if (direct_event_set)`: a dispatch that set no event leaves its hold to the
    # destructor's barrier.
    ("r8-block-under-event-set",
     [("gs", "                {\n                    const sycl::event table_done =\n"
       "                        direct_event_set ?",
       "                if (direct_event_set) {\n                {\n"
       "                    const sycl::event table_done =\n"
       "                        direct_event_set ?"),
      ("gs", "table_hold.hold_until(table_done);\n                }\n                if (direct_ok) {\n",
       "table_hold.hold_until(table_done);\n                }\n                }\n"
       "                if (direct_ok) {\n")],
     "decode-readers"),
    # The same condition spelled as the block's own opener, with no brace added.
    ("r8-block-opened-by-a-condition",
     [("gs", "                {\n                    const sycl::event table_done =\n"
       "                        direct_event_set ?",
       "                if (direct_event_set) {\n                    const sycl::event table_done =\n"
       "                        direct_event_set ?")], "decode-readers"),
    # An early return between R9's dispatch and its hold statement: a refused dispatch leaves its holds to the
    # destructors' barrier.
    ("r9-returns-before-its-hold",
     [("gs", R9_BLOCK_OPEN, "                if (!ok_glu) {\n                    return false;\n"
       "                }\n" + R9_BLOCK_OPEN)], "decode-readers"),
    # The builder back to the bag and the table's handle alone.
    ("builder-drops-the-slots",
     [("gs", "    for (const ggml_sycl::mem_handle & slot_handle : slot_handles) {\n"
       "        if (ggml_sycl_mem_handle_has_identity(slot_handle)) {\n"
       "            handles.push_back(slot_handle);\n        }\n    }\n", "")], "bundle-slots"),
    # A layout release's slot clear that no longer drops the cached bundle, which then keeps the expert leased.
    ("forget-stops-dropping-the-bundle",
     [("common_hpp", "                    mark_moe_device_table_stale(owner_device);\n"
       "                    erased = true;\n",
       "                    erased = true;\n")], "slot-writers"),
    # A new function that clears a slot, in a file the census reads.
    ("new-function-clears-a-slot",
     [("gs", MMID, "static void ggml_sycl_moe_forget_slot(ggml_tensor_extra_gpu * extra, int device, size_t slot) {\n"
       "    extra->weight().moe_expert_handles[device][slot] = {};\n}\n\n" + MMID)], "slot-writers"),
    # A slot writer in a header the per-file counts do not name: an inline helper that clears a slot.
    ("header-function-clears-a-slot",
     [("hdr:ggml/src/ggml-sycl/moe-route-table.hpp", MOE_ROUTE_EPOCH,
       "inline void moe_route_table_forget_slot(ggml_tensor_extra_gpu * extra, int device, size_t slot) {\n"
       "    extra->weight().moe_expert_handles[device][slot] = {};\n}\n\n" + MOE_ROUTE_EPOCH)], "slot-writers"),
    # A read made a write in place, where the site count does not move: ggml_sycl_mul_mat_id's copy of a slot made a
    # move, which empties the slot with no bundle drop.
    ("mmid-moves-out-of-a-slot", [("gs", MMID_SLOT_COPY, MMID_SLOT_COPY.replace(
        "src0_extra->weight().moe_expert_handles[ctx.device][static_cast<size_t>(i02)];",
        "std::move(src0_extra->weight().moe_expert_handles[ctx.device][static_cast<size_t>(i02)]);"))], "slot-reads"),
    # The full-local probe's const reference to a slot made mutable: a later write through it is a slot write.
    ("probe-binds-a-mutable-slot-reference",
     [("gs", PROBE_SLOT_REF, PROBE_SLOT_REF.replace("const ggml_sycl::mem_handle &", "ggml_sycl::mem_handle &"))],
     "slot-reads"),
    # R8's dispatch no longer hands out its event: every token then pays a barrier instead of the kernel's event.
    ("r8-event-back-to-null",
     [("gs", "nullptr, 0, &direct_event, &direct_event_set, nullptr);", "nullptr, 0, nullptr, nullptr, nullptr);")],
     "decode-readers"),
    # R9's table_done bound to a default event, which is complete at once: the bundles go before the kernel runs.
    ("r9-event-replaced",
     [("gs", "glu_event_set ? glu_event : ctx.stream()->ext_oneapi_submit_barrier();", "sycl::event{};")],
     "decode-readers"),
    # R10's hold statement made conditional on the dispatch's success: a refused dispatch may already have submitted
    # work, and it leaves its hold to the destructor's barrier. The block's own opener becomes `if (ok_down) {`, the
    # `if` R10's window ends at, so the window holds no hold statement.
    ("r10-retains-only-on-success",
     [("gs", "                        {\n                            const sycl::event table_done =\n",
       "                        if (ok_down) {\n                            const sycl::event table_done =\n")],
     "decode-readers"),
    # R5a's hold_until deleted: the hold then holds to a barrier from its destructor, after the refusal and the
    # snapshot's retain.
    ("r5a-hold-until-removed", [("gs", R5A_HOLD_UNTIL, "")], "decode-readers"),
    # R5a's hold statement moved next to its snapshot's retain, after the refusal: a refused submit leaves its hold to
    # the destructor's barrier. It enqueued nothing today, so this is the pin on the form, against a submitter that
    # launches before it refuses. The statement then lies after `if (!submitted) {`, where R5a's window ends, so the
    # window holds no hold statement.
    ("r5a-retains-only-on-success", [("gs", R5A_HOLD_UNTIL + R5A_REFUSAL, R5A_REFUSAL + R5A_HOLD_UNTIL)],
     "decode-readers"),
    # R5a back on a per-dispatch clone of the bag and the table's handle, as its snapshot is.
    ("r5a-back-on-the-clone",
     [("gs", R5A_HOLD_UNTIL,
       "    {\n        std::vector<ggml_sycl::mem_handle> table_bundle = "
       "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(\n"
       "            static_cast<const ggml_tensor_extra_gpu *>(src0->extra), ctx.device, false, false,\n"
       "            moe_dispatch_bundle_dedup::NONE);\n"
       "        ggml_sycl::retain_handles_until_event(std::move(table_bundle), kernel_event);\n    }\n")],
     "decode-readers"),
    # R5a's hold handed a default event, which is complete at once: the bundle goes before the kernel runs.
    ("r5a-event-replaced",
     [("gs", R5A_HOLD_UNTIL, R5A_HOLD_UNTIL.replace("kernel_event);", "sycl::event{});"))], "decode-readers"),
    # R5a's lambda returns an event of its own instead of the submitter's: kernel_event no longer covers the launches.
    ("r5a-lambda-returns-a-default-event",
     [("gs", R5A_LAMBDA_RETURN, R5A_LAMBDA_RETURN.replace("return last;", "return sycl::event{};"))],
     "decode-readers"),
    # The hold's destructor releases the bundle when its barrier or publication throws, instead of keeping it.
    ("hold-destructor-releases-when-the-hold-throws",
     [("common_hpp", "ggml_sycl::keep_shared_handles_after_failed_wait(bundle)", "true")], "bundle-hold"),
    # The publication moves the bundle out: a throw from it leaves the destructor nothing to keep.
    ("hold-publishes-by-move",
     [("common_hpp", HOLD_PUBLISH, HOLD_PUBLISH.replace("(bundle, until)", "(std::move(bundle), until)"))],
     "bundle-hold"),
    # Held is set before the publication: a publication that throws leaves the destructor believing it held.
    ("hold-marks-held-before-publishing",
     [("common_hpp", HOLD_PUBLISH,
       "held = true;\n        ggml_sycl::retain_shared_handles_until_event_or_keep(bundle, until);\n")],
     "bundle-hold"),
    # The destructor holds to a default event, complete at once: an exception releases the bundle under the kernel.
    ("hold-destructor-holds-to-a-default-event", [("common_hpp", HOLD_BARRIER, "hold_until(sycl::event{});")],
     "bundle-hold"),
    # A host wait in the destructor's handler, which leaves every pinned form intact: only the count sees it.
    ("hold-destructor-waits-on-the-host",
     [("common_hpp", HOLD_KEEP_LINE, HOLD_KEEP_LINE + "            queue.wait();\n")], "bundle-hold"),
    # A second handler in the constructor, which leaves every pinned form intact: only the count sees it.
    ("hold-gets-a-second-handler",
     [("common_hpp", HOLD_CTOR_END, HOLD_CTOR_END.replace(
         "device)) {}\n", "device)) {\n        try {\n        } catch (...) {\n        }\n    }\n"))], "bundle-hold"),
    # A hold in a new function: a new reader the census does not grade.
    ("new-hold-in-another-function",
     [("gs", MMID, "static void ggml_sycl_moe_hold_table(ggml_backend_sycl_context & ctx, const ggml_tensor * src0) {\n"
       "    moe_ptr_table_bundle_hold held(src0, ctx.device, *ctx.stream());\n}\n\n" + MMID)], "bundle-hold"),
    # A hold in a new mmvq.cpp function: a reader in another file than the one the old site count read.
    ("new-hold-in-an-mmvq-function",
     [("mmvq", "struct mmvq_stream_segment {\n",
       "static void mmvq_moe_hold_table(ggml_backend_sycl_context & ctx, const ggml_tensor * src0) {\n"
       "    moe_ptr_table_bundle_hold held(src0, ctx.device, *ctx.stream());\n}\n\nstruct mmvq_stream_segment {\n")],
     "bundle-hold"),
    # A hold in another backend source: the type is in common.hpp, which every source of the backend can include.
    ("new-hold-in-another-source",
     [("src:ggml/src/ggml-sycl/moe-bf16-direct.cpp", "#include <algorithm>\n",
       "#include <algorithm>\n\nstatic void hold_table(ggml_backend_sycl_context & ctx, const ggml_tensor * src0) {\n"
       "    moe_ptr_table_bundle_hold held(src0, ctx.device, *ctx.stream());\n}\n")], "bundle-hold"),
    # A new call of the cached bundle's getter in mmvq.cpp, retained: a reader the gs-only snapshot count cannot see.
    ("getter-called-in-mmvq",
     [("mmvq", "struct mmvq_stream_segment {\n",
       "static void mmvq_moe_retain_table(const ggml_tensor * src0, int device, sycl::event done) {\n"
       "    auto held = ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle(\n"
       "        static_cast<const ggml_tensor_extra_gpu *>(src0->extra), device);\n"
       "    ggml_sycl::retain_shared_handles_until_event_or_keep(held, done);\n}\n\nstruct mmvq_stream_segment {\n")],
     "bundle-hold"),
    # The hold bound to another queue than the one it is handed: its destructor's barrier no longer stands behind the
    # reader's queued work.
    ("hold-barrier-on-another-queue",
     [("common_hpp", "        queue(submit_queue),\n        bundle(",
       "        queue(dpct::get_in_order_queue()),\n        bundle(")], "bundle-hold"),
    # R8's hold taken after its dispatch: the bundle is taken after the kernel is queued.
    ("r8-hold-taken-after-the-dispatch",
     [("gs", R8_HOLD, ""), ("gs", "nullptr, 0, &direct_event, &direct_event_set, nullptr);\n",
                            "nullptr, 0, &direct_event, &direct_event_set, nullptr);\n" + R8_HOLD)], "decode-readers"),
    # R9's up hold gone: the up table's bundle is held by nothing of R9's own.
    ("r9-up-hold-missing", [("gs", R9_HOLDS, R9_HOLDS.split("\n")[0] + "\n"), ("gs", R9_UP_HOLD_UNTIL, "")],
     "decode-readers"),
    # R10's hold taken on the gate weight: the down table's bundle is not the one held.
    ("r10-hold-on-the-gate-weight",
     [("gs", "down_hold(pair.down_weight, ctx.device", "down_hold(pair.gate_weight, ctx.device")], "decode-readers"),
    # R5a's hold in a block of its own: it ends, holding to a barrier with nothing queued, before the submit.
    ("r5a-hold-in-its-own-block",
     [("gs", R5A_HOLD + R5A_SUBMIT, "    {\n" + R5A_HOLD + "    }\n" + R5A_SUBMIT)], "decode-readers"),
    ("old-leases-cleared-before-retain",
     [("gs", SETTER_TAKE + SETTER_PUBLISH, SETTER_TAKE + "        old_leases.clear();\n" + SETTER_PUBLISH)],
     "setter-retain"),
    ("retain-under-another-condition",
     [("gs", SETTER_TAKE + SETTER_PUBLISH,
       SETTER_TAKE + "        if (stream.is_in_order()) {\n    " + SETTER_PUBLISH + "        }\n")], "setter-retain"),
    # The old leases published by value: a throw from the publication destroys them on the unwinding thread.
    ("setter-publishes-by-value",
     [("gs", SETTER_PUBLISH, "        ggml_sycl::retain_handles_until_event(std::move(old_leases), replaced);\n")],
     "setter-retain"),
    # The restore armed after the barrier: a throw from the barrier submit leaves the new leases out of the bag.
    ("setter-restore-armed-after-the-barrier",
     [("gs", SETTER_RESTORE + SETTER_BARRIER, SETTER_BARRIER + SETTER_RESTORE)], "setter-retain"),
    # The restore dismissed before the publication: a throw from the publication restores nothing.
    ("setter-restore-dismissed-before-the-publication",
     [("gs", SETTER_PUBLISH + SETTER_DISMISS, SETTER_DISMISS + SETTER_PUBLISH)], "setter-retain"),
    # No room reserved: the restore's push_back can allocate, and throw, while the setter unwinds.
    ("setter-no-room-reserved", [("gs", SETTER_RESERVE_LINE, "")], "setter-retain"),
    # The restore drops the leases taken for the publication instead of putting them back.
    ("restore-drops-the-taken-leases", [("gs", RESTORE_TAKEN_LOOP, "")], "setter-retain"),
    ("update-reassigns-stream",
     [("gs", "    GGML_ASSERT(stream != nullptr && \"MoE pointer-table update",
       "    stream = &cache->get_bcs_queue();\n    GGML_ASSERT(stream != nullptr && \"MoE pointer-table update")],
     "update-stream"),
    ("new-function-clears-the-bag",
     [("gs", "void ggml_sycl_retain_moe_ptr_table_leases_until_event(ggml_tensor_extra_gpu * extra, int device, "
       "sycl::event event) {",
       "static void ggml_sycl_forget_moe_ptr_table_leases(ggml_tensor_extra_gpu * extra, int device) {\n"
       "    extra->weight().moe_expert_ptrs_leases[device].clear();\n}\n\n"
       "void ggml_sycl_retain_moe_ptr_table_leases_until_event(ggml_tensor_extra_gpu * extra, int device, "
       "sycl::event event) {")], "bag-sites"),
    ("recording-arm-stops-retaining",
     [("gs", "            ggml_sycl::retain_handles_until_event(std::move(graph_leases), sycl::event{});\n", "")],
     "setter-recording"),
    ("pair-glu-retains-outside-prepack",
     [("mmvq", "    GGML_SYCL_DEBUG(\"[MOE-PAIR-GLU] Dispatched %d GPU experts",
       "    ggml_sycl::retain_handles_until_event(std::move(table_leases), kernel_event);\n"
       "    GGML_SYCL_DEBUG(\"[MOE-PAIR-GLU] Dispatched %d GPU experts")], "r9-r10-dispatchers"),
    # A new route built the way the MMID direct route was: the retained upload, then the admitted adapter.
    ("new-reader-retained-upload-admitted",
     [("gs", MMID,
       "static bool ggml_sycl_moe_prompt_admitted_route(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,\n"
       "        const ggml_sycl::moe_resolved_batch & batch, const float * act,\n"
       "        const int32_t * ids, mmvq_q1_nvfp4_admitted_buffers buffers) {\n"
       "    ggml_sycl::moe_retained_pointer_table table = ggml_sycl_upload_moe_retained_ptr_table_from_batch(\n"
       "        ctx, src0, batch, moe_cache_layer_id(src0->name), GGML_LAYOUT_AOS, /*skip_host=*/true);\n"
       "    const void * const * table_ptr = table.resolve_abi(ctx.device);\n"
       "    sycl::event kernel;\n"
       "    return table_ptr && mmvq_submit_q1_nvfp4_aos_id_admitted(*ctx.stream(), ctx.device, src0->type,\n"
       "        GGML_LAYOUT_AOS, table_ptr, act, ids, batch.expert_ids.data(), 1, 1, 1, 1, 1, 1, 4, 4, buffers,\n"
       "        nullptr,\n"
       "        &kernel);\n"
       "}\n\n" + MMID)], "table-sources"),
    # A new route that hands an upload's table to the vec_q entry.
    ("new-reader-upload-vec-q",
     [("gs", MMID,
       "static bool ggml_sycl_moe_prompt_vecq_route(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,\n"
       "        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,\n"
       "        const ggml_sycl::moe_resolved_batch & batch) {\n"
       "    layout_mode layout = GGML_LAYOUT_SOA;\n"
       "    const void * const * table = ggml_sycl_upload_moe_ptr_table_from_batch(ctx, src0, batch, -1, layout);\n"
       "    return table && ggml_sycl_mul_mat_id_vec_q(ctx, src0, src1, ids, dst, &layout, table, nullptr);\n"
       "}\n\n" + MMID)], "table-takers"),
    ("r12-owner-drops-the-table-handle",
     [("gs", "retained_table.table_handle) : std::nullopt;", "retained_table.role_leases.front()) : std::nullopt;")],
     "r12-owner"),
    # A new kernel inside an existing reader, fed the table that reader already holds: R7's retained MMVQ route gains a
    # pair dispatch after its retain, R8 a choice of dispatcher. Neither calls a table source again, so only the
    # takers' call counts can see them.
    ("r7-reuses-its-table-in-a-new-kernel",
     [("gs", "                ggml_sycl::retain_handles_until_event(std::move(retained), "
       "ctx.stream()->ext_oneapi_submit_barrier());\n            }\n"
       "            GGML_SYCL_DEBUG(\"[MoE] MMVQ layout=%d returned %s\\n\"",
       "                ggml_sycl::retain_handles_until_event(std::move(retained), "
       "ctx.stream()->ext_oneapi_submit_barrier());\n            } else if (layout == GGML_LAYOUT_SOA) {\n"
       "                result = mmvq_moe_batched_dispatch_pair_mxfp4_soa(ctx, src0, src1, dst, retained_ptrs, "
       "retained_ptrs,\n                    1, 1, 1, layout, nullptr, 0, 0);\n            }\n"
       "            GGML_SYCL_DEBUG(\"[MoE] MMVQ layout=%d returned %s\\n\"")], "table-takers"),
    ("r8-reuses-its-table-in-a-new-kernel",
     [("gs", "                const bool                direct_ok = mmvq_moe_batched_dispatch(\n"
       "                    ctx, src0, src1, dst, direct_table,",
       "                const bool                direct_ok = direct_layout == GGML_LAYOUT_SOA ?\n"
       "                    mmvq_moe_batched_dispatch_pair_mxfp4_soa(ctx, src0, src1, dst, direct_table, direct_table, "
       "1, 1, 1,\n                        direct_layout, direct_ids, ids->nb[0], ids->nb[1]) :\n"
       "                    mmvq_moe_batched_dispatch(\n                    ctx, src0, src1, dst, direct_table,")],
     "table-takers"),
    ("new-table-taker-declared",
     [("hdr:ggml/src/ggml-sycl/mmvq.hpp", "bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &      ctx,\n",
       "bool mmvq_moe_batched_dispatch_triple_mxfp4_soa(ggml_backend_sycl_context & ctx, const void * const * gate,\n"
       "                                               const void * const * up, const void * const * down);\n\n"
       "bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &      ctx,\n")], "table-takers"),
    ("r13-retain-removed", [("gs", R13_ELSE_RETAIN, "            }\n")], "r13-owner"),
    ("r13-new-exit-before-retain",
     [("gs", R13_DONE,
       "            if (packed_rows.empty()) {\n                return false;\n            }\n" + R13_DONE)],
     "r13-owner"),
    # A second cover beside the lease hold, a guard that drains on unwind: the word counts must trip.
    ("r13-second-unwind-cover",
     [("gs", R13_DRAIN_FORWARD,
       R13_DRAIN_FORWARD + "            struct drain_on_unwind {\n                std::function<void()> drain;\n"
       "                ~drain_on_unwind() { if (std::uncaught_exceptions() > 0) { drain(); } }\n"
       "            } drain_guard{ drain_submitted_phases };\n")], "r13-owner"),
    # A second cover spelled as R5b's is: an object of R5b's guard type, armed at the first submission and disarmed
    # after the success retain. Its destructor waits on the host, which would add a host wait to a prompt dispatch. It
    # is defined outside the executor, where R13's word counts do not look, so the guard-site pin must see it (the
    # object also splits the chain's mark-then-type link).
    ("r13-second-cover-by-the-retention-guard",
     [("gs", R13_SUBMITTED,
       R13_SUBMITTED + "            ggml_sycl_moe_resident_decode_retention unwind_drain;\n"
       "            unwind_drain.submitted = stream;\n"),
      ("gs", R13_ELSE_RETAIN, R13_ELSE_RETAIN + "            unwind_drain.submitted = nullptr;\n")],
     "retention-guards"),
    # The hold never armed: an exception after the first submission unwinds with no drain.
    ("r13-hold-not-armed", [("gs", R13_HOLD_ARMED, "")], "r13-owner"),
    # The hold declared before the GEMM events its destructor's drain reads: an unwind destroys them first.
    ("r13-hold-before-the-gemm-events",
     [("gs", R13_GEMM_EVENTS_DECL + R13_HOLD_ARMED, R13_HOLD_ARMED + R13_GEMM_EVENTS_DECL)], "r13-owner"),
    # The destructor's handler releasing the leases a failed drain left it, under a dequant or repack that may still
    # read them.
    ("r13-hold-releases-when-the-drain-fails",
     [("gs", R13_HOLD_TAKE_ON_FAILURE + R13_HOLD_COUNT,
       R13_HOLD_TAKE_ON_FAILURE + "                        leases.clear();\n" + R13_HOLD_COUNT)], "r13-owner"),
    # The hold publishing by value: a publication that throws releases the leases on the unwinding thread.
    ("r13-hold-publishes-by-value",
     [("gs", "ggml_sycl::retain_handles_until_event_or_keep(leases, until);",
       "ggml_sycl::retain_handles_until_event(std::move(leases), until);")], "r13-owner"),
    # The hold marked held before its publication: a publication that throws leaves the destructor nothing to drain.
    ("r13-hold-held-before-publication",
     [("gs", R13_HOLD_PUBLISH + R13_HOLD_HELD, R13_HOLD_HELD + R13_HOLD_PUBLISH)], "r13-owner"),
    # The hold's barrier not on the submitted GEMMs, which the oneDNN primitive does not order with the queue.
    ("r13-hold-drain-ignores-the-gemms",
     [("gs", "queue.ext_oneapi_submit_barrier(gemm_events)", "queue.ext_oneapi_submit_barrier()")], "r13-owner"),
    # The constructor reserving nothing: gathering the leases in the noexcept destructor can then allocate, and a
    # failed allocation there ends the process.
    ("r13-hold-reserves-nothing", [("gs", R13_HOLD_RESERVE, "")], "r13-owner"),
    # The hold disarmed before the done marker, the way R5b's guard is disarmed after its retain: an exception after
    # it unwinds with no drain, and the leases go with active_experts while a dequant or repack may still read them.
    ("r13-hold-disarmed", [("gs", R13_DONE, "            lease_hold.held = true;\n" + R13_DONE)], "r13-owner"),
    # An expert added after the first submission: the hold's room, reserved at its construction for the experts there,
    # no longer fits every lease, and gathering them in the noexcept destructor can allocate.
    ("r13-experts-grow-after-the-mark",
     [("gs", R13_HOLD_ARMED, R13_HOLD_ARMED + "            active_experts.push_back(active_experts.back());\n")],
     "r13-owner"),
    # New takers declared with the array spelling and with a typed pointee: the two forms TABLE_PARAM reads besides
    # `const void * const *`.
    ("new-table-taker-array-spelling",
     [("hdr:ggml/src/ggml-sycl/convert.hpp", NVFP4_REPACK_DECL,
       "void repack_q4_0_to_woq_batched(const void * const srcs[], int n_slots, dpct::queue_ptr stream);\n"
       + NVFP4_REPACK_DECL)], "table-takers"),
    ("new-table-taker-typed-pointee",
     [("hdr:ggml/src/ggml-sycl/convert.hpp", NVFP4_REPACK_DECL,
       "void repack_q4_0_to_woq_batched(const uint8_t * const * srcs, int n_slots, dpct::queue_ptr stream);\n"
       + NVFP4_REPACK_DECL)], "table-takers"),
    # New calls of R3's typed fused XMX launchers, a plain one and a templated one: a taker found by its typed pointee
    # must have its calls counted, with or without template arguments.
    ("new-call-of-a-typed-xmx-launcher",
     [("gs", R13_WOQ_FALLBACK,
       R13_WOQ_FALLBACK + "                auto [ok2, ev2] = try_fused_xmx_moe_mxfp4_soa(\n"
       "                    sycl::event{}, nullptr, nullptr,\n"
       "                    reinterpret_cast<const uint8_t * const *>(repack_srcs.data()), true);\n")], "table-takers"),
    ("new-call-of-a-templated-xmx-launcher",
     [("gs", R13_WOQ_FALLBACK,
       R13_WOQ_FALLBACK + "                sycl::event ev2 = moe_xmx::launch_fused_xmx_moe_q8_0_soa_kbn<8, 4>(\n"
       "                    *stream, sycl::event{}, nullptr, nullptr,\n"
       "                    reinterpret_cast<const int8_t * const *>(repack_srcs.data()), true);\n")], "table-takers"),
    # The removed per-expert fallback's forms put back in the XMX sorted path, one at a time, before its refusal.
    ("xmx-sorted-takes-a-cache-view-again",
     [("gs", XMX_SORTED_REFUSAL_LINES,
       "    ggml_sycl::cache_ptr_view view = cache->get_view(expert_cache_key, layout);\n" + XMX_SORTED_REFUSAL_LINES)],
     "xmx-sorted-no-per-expert"),
    ("xmx-sorted-reads-the-record-payload-by-expert-again",
     [("gs", XMX_SORTED_REFUSAL_LINES, "    const void * expert_weights = expert_ptrs_host[e];\n"
       + XMX_SORTED_REFUSAL_LINES)],
     "xmx-sorted-no-per-expert"),
    ("xmx-sorted-dispatches-per-expert-again",
     [("gs", XMX_SORTED_REFUSAL_LINES,
       "    ggml_sycl_xmx_moe_dispatch_expert_ptr_table(expert_ctx, view.ptr, *stream);\n" + XMX_SORTED_REFUSAL_LINES)],
     "xmx-sorted-no-per-expert"),
    # The refusal's reason dropped: the op still leaves, but the trace no longer names why.
    ("xmx-sorted-refusal-loses-its-reason",
     [("gs", XMX_SORTED_REFUSAL_LINES, "    return fail_and_cleanup();\n")], "xmx-sorted-no-per-expert"),
    # A host drain after the refusal, as the fallback had, and a refusal that skips the cleanup of the queued work.
    ("xmx-sorted-waits-after-the-refusal",
     [("gs", XMX_SORTED_REFUSAL_LINES, XMX_SORTED_REFUSAL_LINES.replace(
         "    return", "    stream->wait_and_throw();\n    return"))], "xmx-sorted-no-per-expert"),
    ("xmx-sorted-refusal-skips-the-cleanup",
     [("gs", XMX_SORTED_REFUSAL_LINES, XMX_SORTED_REFUSAL_LINES.replace("fail_and_cleanup()", "false"))],
     "xmx-sorted-no-per-expert"),
    # The XMX sorted path's work hold loses the leases or the scratch, keeps on a return, or releases what it could
    # not keep; fail_and_cleanup publishes by value (a throw then drops the handles), releases the scratch before the
    # publication, empties the hold before it or returns before it.
    ("xmx-work-hold-drops-the-leases", [("gs", XMX_HOLD_LEASE_PUSH, "")], "xmx-sorted-failure-hold"),
    ("xmx-work-hold-drops-the-scratch", [("gs", XMX_HOLD_SCRATCH_PUSH, "")], "xmx-sorted-failure-hold"),
    ("xmx-work-hold-keeps-on-a-return",
     [("gs", XMX_HOLD_ON_THROW, "            if (handles.empty()) {\n")], "xmx-sorted-failure-hold"),
    ("xmx-work-hold-releases-when-it-cannot-keep",
     [("gs", XMX_HOLD_KEEP, "            const bool   kept  = (handles.clear(), true);\n")], "xmx-sorted-failure-hold"),
    ("xmx-failure-publication-by-value",
     [("gs", XMX_FAIL_PUBLISH, "        ggml_sycl::retain_handles_until_event(std::move(work_hold.handles), "
       "stream->ext_oneapi_submit_barrier());\n")], "xmx-sorted-failure-hold"),
    ("xmx-failure-releases-before-the-publication",
     [("gs", XMX_FAIL_PUBLISH, "        cleanup_all();\n" + XMX_FAIL_PUBLISH)], "xmx-sorted-failure-hold"),
    ("xmx-failure-empties-the-hold-before-the-publication",
     [("gs", XMX_FAIL_PUBLISH, "        work_hold.handles.clear();\n" + XMX_FAIL_PUBLISH)], "xmx-sorted-failure-hold"),
    ("xmx-failure-returns-before-the-publication",
     [("gs", XMX_FAIL_PUBLISH,
       "        if (owned_scratch.empty()) {\n            return false;\n        }\n" + XMX_FAIL_PUBLISH)],
     "xmx-sorted-failure-hold"),
    # A refusal after the sort that frees the scratch itself, as the quantized tokens' allocation failure once did.
    ("xmx-sorted-refuses-after-the-sort-without-the-hold",
     [("gs", XMX_SORTED_REFUSAL_LINES,
       "    if (!sorted_output) {\n        free_if_owned(sorted_output, sorted_output_bytes);\n        return false;\n"
       "    }\n" + XMX_SORTED_REFUSAL_LINES)], "xmx-sorted-failure-hold"),
    # A per-expert GEMM launched straight from a moe_xmx launcher, not through the removed helper.
    ("xmx-sorted-launches-a-per-expert-gemm-again",
     [("gs", XMX_SORTED_REFUSAL_LINES,
       "    moe_xmx::launch_xmx_moe_gemm_q8_0_coalesced<4, 4>(nullptr, nullptr, q_tokens, token_scales, sorted_output,\n"
       "                                                      1, out_dim, in_dim, xmx_cfg, *stream);\n"
       + XMX_SORTED_REFUSAL_LINES)],
     "xmx-sorted-no-per-expert"),
    ("xmx-scatter-failure-skips-the-hold",
     [("gs", XMX_SCATTER_FAIL,
       XMX_SCATTER_FAIL.replace("return fail_and_cleanup();\n", "cleanup_all();\n                return false;\n"))],
     "xmx-sorted-failure-hold"),
    ("r8-dispatcher-snapshots-into-local-temps",
     [("mmvq", R8_LOCAL_TEMPS, R8_LOCAL_TEMPS.replace("\n", "\n" + SNAP_INTO_LOCAL_TEMPS, 1))], "r8-dispatcher"),
    ("r9-dispatcher-snapshots-into-local-temps",
     [("mmvq", R9_LOCAL_TEMPS, R9_LOCAL_TEMPS.replace("\n", "\n" + SNAP_INTO_LOCAL_TEMPS, 1))], "r9-r10-dispatchers"),
    ("r10-dispatcher-snapshots-into-local-temps",
     [("mmvq", R10_LOCAL_TEMPS, R10_LOCAL_TEMPS + SNAP_INTO_LOCAL_TEMPS)], "r9-r10-dispatchers"),
]

# (name, [(file, precondition text, replacement)]): edits that change nothing the census grades. Every check must pass.
BENIGN = [
    # R2's hold re-wrapped, with a comment between it and its dispatch.
    ("comment-and-rewrap-at-r2-hold",
     [("gs", R2_HOLD + R2_DISPATCH_LINE,
       "            moe_ptr_table_bundle_hold table_hold(\n                src0, ctx.device, *ctx.stream());\n"
       "            // Taken before the dispatch.\n" + R2_DISPATCH_LINE)]),
    # R1's hold re-wrapped, with a comment between it and the compact build.
    ("comment-and-rewrap-at-r1-hold",
     [("mmvq", R1_HOLD, "    moe_ptr_table_bundle_hold table_hold(\n        src0, ctx.device, *ctx.stream());\n"
       "    // Taken before the compact build.\n")]),
    # R1's hand-off re-wrapped, and a log line in its window whose string says `return false;`: strings are blanked.
    ("rewrap-r1-hand-off",
     [("mmvq", R1_HAND_OFF_LINES, "    const sycl::event table_done =\n        stream->ext_oneapi_submit_barrier();\n"
       "    table_hold.hold_until(table_done);\n")]),
    ("log-string-in-r1-says-return-false",
     [("mmvq", R1_DISPATCH_PTRS,
       R1_DISPATCH_PTRS + "    GGML_SYCL_DEBUG(\"[MMVQ] a refusal below does return false;\\n\");\n")]),
    # A comment after R1's caller's null check that spells an assignment to the table: comments are blanked.
    ("comment-after-r1-null-check",
     [("gs", R1_CALLER_CHECK, R1_CALLER_CHECK + "            // retained_ptrs = the table the upload above built\n")]),
    ("realign-r5d-read",
     [("gs", "                    expert_ptrs_dev    = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(",
       "                    expert_ptrs_dev = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(")]),
    ("rewrap-r9-dispatch",
     [("gs", "                const bool                ok_glu = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(\n",
       "                const bool ok_glu =\n"
       "                    mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(\n")]),
    ("rewrap-r8-call",
     [("gs", "                    nullptr, 0, &direct_event, &direct_event_set, nullptr);\n",
       "                    nullptr, 0,\n                    &direct_event, &direct_event_set,\n"
       "                    nullptr);\n")]),
    # A comment between R9's two hold_until calls: the hold statement still reads whole.
    ("comment-between-r9-holds",
     [("gs", "                    gate_hold.hold_until(table_done);\n",
       "                    gate_hold.hold_until(table_done);\n"
       "                    // Both tables, the same event.\n")]),
    # R9's hold declarations re-wrapped after their opening parenthesis.
    ("rewrap-r9-hold-declarations",
     [("gs", R9_HOLDS, "                moe_ptr_table_bundle_hold gate_hold(\n"
       "                    pair.gate_weight, ctx.device, *ctx.stream());\n"
       "                moe_ptr_table_bundle_hold up_hold(\n"
       "                    pair.up_weight, ctx.device, *ctx.stream());\n")]),
    # A log line in R9's timing block, between its dispatch and its hold statement, whose string says `return`: string
    # insides are blanked, so it is not an exit.
    ("log-string-before-r9-retain-says-return",
     [("gs", "                    t_s3_end_for_s4 = t_s3_end;\n",
       "                    t_s3_end_for_s4 = t_s3_end;\n"
       "                    GGML_SYCL_DEBUG(\"[MOE] S3 done, return to S4\\n\");\n")]),
    ("comment-in-setter",
     [("gs", "    ggml_sycl_append_moe_dispatch_handle(leases, extra->weight().moe_expert_ptrs_handle[device]);\n"
       "    if (g_ggml_sycl_graph_recording) {\n",
       "    ggml_sycl_append_moe_dispatch_handle(leases, extra->weight().moe_expert_ptrs_handle[device]);\n"
       "    // Recording: the graph sink keeps a copy; the bag keeps the leases (retain_handles_until_event).\n"
       "    if (g_ggml_sycl_graph_recording) {\n")]),
    ("log-string-names-the-query",
     [("gs", MMID,
       "static void ggml_sycl_note_fusion_query_miss(const char * name) {\n"
       "    GGML_SYCL_DEBUG(\"[MOE] moe_fusion_full_local_ptr_table(%s) missed\\n\", name);\n}\n\n" + MMID)]),
    ("log-string-names-the-bag",
     [("common_cpp", "                old_leases = extra->weight_ext->moe_expert_ptrs_leases[i].take_all();\n",
       "                GGML_SYCL_DEBUG(\"[MOE] release_extra_gpu clears moe_expert_ptrs_leases[%d]\\n\", i);\n"
       "                old_leases = extra->weight_ext->moe_expert_ptrs_leases[i].take_all();\n")]),
    # Log lines in R12's route that name its kernel and its terminal release: each chain link must occur once in code,
    # so a string that spells it must not count.
    ("log-string-in-r12-names-the-adapter",
     [("gs", "                                ggml_sycl_moe_direct_log_refusal(\n"
       "                                    src0, ne12, \"adapter\",",
       "                                GGML_SYCL_DEBUG(\"[MOE] mmvq_submit_q1_nvfp4_aos_id_admitted() refused\\n\");\n"
       "                                ggml_sycl_moe_direct_log_refusal(\n"
       "                                    src0, ne12, \"adapter\",")]),
    ("log-string-in-r12-names-the-terminal-release",
     [("gs", "                                ggml_sycl_moe_direct_log_refusal(\n"
       "                                    src0, ne12, \"adapter\",",
       "                                GGML_SYCL_DEBUG(\"[MOE] completion->bundle.terminal_release() pending\\n\");\n"
       "                                ggml_sycl_moe_direct_log_refusal(\n"
       "                                    src0, ne12, \"adapter\",")]),
    ("rewrap-r13-repack",
     [("gs", "                    repack_mxfp4_soa_to_woq_coalesced_batched(repack_srcs.data(), n_slots, "
       "batched_weight_bytes,\n" + R13_SOA_INDENT + "weight_slot_bytes, woq_nibble_slot_bytes, blocks_per_row,\n"
       + R13_SOA_INDENT + "static_cast<int>(ne01), ctx.stream(), ctx.device);\n",
       "                    repack_mxfp4_soa_to_woq_coalesced_batched(\n"
       "                        repack_srcs.data(), n_slots, batched_weight_bytes, weight_slot_bytes, "
       "woq_nibble_slot_bytes,\n"
       "                        blocks_per_row, static_cast<int>(ne01), ctx.stream(), ctx.device);\n")]),
    # A comment naming R5b's guard in R13's executor, and R3's templated launcher with its arguments re-spaced.
    ("comment-in-r13-names-the-retention-guard",
     [("gs", R13_SUBMITTED, "            // No ggml_sycl_moe_resident_decode_retention here: the drain covers the "
       "declines.\n" + R13_SUBMITTED)]),
    ("respace-r3-templated-launcher",
     [("gs", "moe_xmx::launch_fused_xmx_moe_q8_0_soa_kbn<4, 4>(\n",
       "moe_xmx::launch_fused_xmx_moe_q8_0_soa_kbn< 4, 4 >(\n")]),
    # R13's lease hold declared with its arguments re-wrapped, and a comment inside its publication.
    ("r13-hold-declaration-rewrapped",
     [("gs", R13_HOLD_ARMED,
       "            pp_onednn_batched_lease_hold lease_hold(*stream, active_experts,\n"
       "                                                    gemm_events, batched_scratch_claim);\n")]),
    ("r13-comment-in-the-hold",
     [("gs", R13_HOLD_TAKE + R13_HOLD_PUBLISH,
       "                    // Every lease the experts still hold, a deferred expert's ring slot included.\n"
       + R13_HOLD_TAKE + R13_HOLD_PUBLISH)]),
    # A reserve of the experts after R13's lease hold is armed: it adds no expert, so the growth pin passes it.
    ("r13-experts-reserved-after-the-mark",
     [("gs", R13_HOLD_ARMED, R13_HOLD_ARMED + "            active_experts.reserve(active_experts.size());\n")]),
    # A long comment between R5a's snapshot and its retain, which also lands between its hold and its submit: the
    # snapshot's window is bounded by braces, not by a length, and the hold's look-back strips the blanked comment.
    ("long-comment-in-r5a", [("gs", R5A_SUBMIT, LONG_COMMENT + R5A_SUBMIT)]),
    # R5a's hold re-wrapped, with a comment between it and the submit.
    ("comment-and-rewrap-at-r5a-hold",
     [("gs", R5A_HOLD + R5A_SUBMIT,
       "    moe_ptr_table_bundle_hold table_hold(\n        src0, ctx.device, *ctx.stream());\n"
       "    // Taken before the submit.\n" + R5A_SUBMIT)]),
    # A slot read re-wrapped: its pinned text keeps a space only between two word characters.
    ("rewrap-mmvq-slot-read",
     [("mmvq", MMVQ_SLOT_READ, MMVQ_SLOT_READ.replace("= ", "=\n                "))]),
    # The snapshot's definition re-wrapped with its first parameter on its own line: still the definition, not a read
    # (definition_skip_problem shows the skip itself).
    ("rewrap-snapshot-definition", REWRAP_SNAP_DEFINITION),
    # A loop over a table and a sizeof of the table type in a header: a keyword's `(` opens no parameter list.
    ("header-loops-over-a-table",
     [("hdr:ggml/src/ggml-sycl/convert.hpp", NVFP4_REPACK_DECL,
       "inline int count_null_slots(const std::vector<const void *> & table) {\n    int nulls = 0;\n"
       "    for (const void * const * p = table.data(); p != table.data() + table.size(); ++p) {\n"
       "        nulls += *p == nullptr;\n    }\n    return nulls;\n}\n\n" + NVFP4_REPACK_DECL)]),
    ("header-takes-the-size-of-a-table-type",
     [("hdr:ggml/src/ggml-sycl/convert.hpp", NVFP4_REPACK_DECL,
       "constexpr size_t repack_table_entry_bytes = sizeof(const void * const *);\n\n" + NVFP4_REPACK_DECL)]),
    # The XMX sorted path's refusal re-wrapped, with a comment between it and its return: comments are blanked.
    ("rewrap-xmx-sorted-refusal",
     [("gs", XMX_SORTED_REFUSAL_LINES,
       "    reject_xmx(\n        \"per-expert-fallback-removed\");\n"
       "    // The queued kernels' leases and scratch go behind a barrier.\n    return fail_and_cleanup();\n")]),
    # A comment between fail_and_cleanup's publication and its release: comments are blanked.
    ("comment-in-xmx-fail-and-cleanup",
     [("gs", XMX_FAIL_PUBLISH,
       XMX_FAIL_PUBLISH + "        // The scratch goes now; the retained copies keep it until the barrier.\n")]),
]


def apply(real: dict, edits) -> tuple:
    """(mutated sources, None) or (None, why the precondition is stale). A precondition of None replaces the whole
    file, which must be there and not empty."""
    mutated = dict(real)
    for key, old, new in edits:
        if old is None:
            if not mutated.get(key):
                return None, "%s is missing or empty, want its whole text replaced" % path_of(key)
            mutated[key] = new
            continue
        found = mutated[key].count(old) if key in mutated else 0
        if found != 1:
            return None, "its precondition text occurs %d times in %s, want 1: %r" % (found, path_of(key), old[:80])
        mutated[key] = mutated[key].replace(old, new, 1)
    return mutated, None


def definition_skip_problem(real: dict):
    """Why the snapshot's definition is not skipped by its SNAP_DEFINITION match, as is and re-wrapped, or None. The
    re-wrapped benign case cannot show this alone: read as a snapshot, the definition's site sits at file scope and its
    window reaches the setter's retain, so that case passes whether the site is skipped or not."""
    mutated, stale = apply(real, REWRAP_SNAP_DEFINITION)
    if stale:
        return "STALE definition-skip check: %s" % stale
    for label, src in (("as is", real), ("re-wrapped", mutated)):
        bare = bare_of(src["gs"])
        readers = snapshot_readers(bare)
        if len(readers) != GS_SNAPSHOT_READERS:
            return "the snapshot definition %s: %d reader sites (lines %s), want %d; the definition must be skipped " \
                "by its SNAP_DEFINITION match" % (label, len(readers), [line_of(bare, at) for at in readers],
                                                  GS_SNAPSHOT_READERS)
    return None


def self_test() -> int:
    began = time.monotonic()
    real = load()
    keep = set(real.values())
    problems = []
    base = evaluate(real)
    for key, why in base.items():
        if why:
            problems.append("the unmutated tree fails [%s]: %s" % (key, why))
    if not problems:
        print("unmutated tree: %d/%d checks pass" % (len(base), len(base)))
    caught = 0
    for name, edits, expect in MUTANTS:
        mutated, stale = apply(real, edits)
        if stale:
            problems.append("STALE mutant %s: %s" % (name, stale))
            continue
        failed = [k for k, why in evaluate(mutated).items() if why]
        forget_except(keep)
        if expect in failed:
            caught += 1
            others = [k for k in failed if k != expect]
            print("caught %s at %s%s" % (name, expect, " (also %s)" % ", ".join(others) if others else ""))
        else:
            problems.append("MISSED mutant %s: want a failure at %s, failed: %s" % (
                name, expect, ", ".join(failed) or "nothing"))
    passed = 0
    for name, edits in BENIGN:
        mutated, stale = apply(real, edits)
        if stale:
            problems.append("STALE benign case %s: %s" % (name, stale))
            continue
        failed = {k: why for k, why in evaluate(mutated).items() if why}
        forget_except(keep)
        if failed:
            problems.append("FALSE ALARM on benign case %s: %s" % (
                name, "; ".join("[%s] %s" % item for item in failed.items())))
        else:
            passed += 1
            print("benign %s passes" % name)
    skip = definition_skip_problem(real)
    forget_except(keep)
    if skip:
        problems.append(skip)
    else:
        print("the snapshot definition, as is and re-wrapped, is skipped by its SNAP_DEFINITION match")
    expected = set(expect for _, _, expect in MUTANTS)
    uncovered = [key for key, _, _ in CHECKS if key not in expected]
    if uncovered:
        problems.append("check(s) with no mutant expecting them: %s. Add a mutant that each must catch" %
                        ", ".join(uncovered))
    print("self-test wall time: %.2f s" % (time.monotonic() - began))
    for problem in problems:
        print("FAIL " + problem, file=sys.stderr)
    if problems:
        return 1
    print("moe ptr-table lease census self-test: PASS (%d/%d mutants caught, %d/%d benign cases pass, unmutated tree "
          "passes)" % (caught, len(MUTANTS), passed, len(BENIGN)))
    return 0


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    if sys.argv[1:]:
        print("usage: %s [--self-test]" % sys.argv[0], file=sys.stderr)
        sys.exit(2)
    from sycl_gate import finish, gate
    src = load()
    for key, title, check in CHECKS:
        with gate("[%s] %s" % (key, title)):
            check(src)
    finish("moe ptr-table lease census source contract: PASS", min_checks=len(CHECKS))


if __name__ == "__main__":
    main()

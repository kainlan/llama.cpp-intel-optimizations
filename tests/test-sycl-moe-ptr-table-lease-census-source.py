#!/usr/bin/env python3
"""The MoE pointer-table lease census (docs/backend/sycl-memory-design.md, "Pointer-table lease census"), pinned in
source.

A kernel that reads an expert pointer table reads raw device pointers, so every expert the table names must stay leased
until that kernel is done. The census grades every path that publishes or drops the leases of a weight extra's table
(P rows) and every kernel that reads that table or a table built from the extra's leases (R rows). This contract pins,
in text with comments and the insides of string literals blanked, matching anchors with any whitespace between tokens:

  - the setter: its stream is a `sycl::queue &`; outside graph recording, the statement right after `take_all()`, with
    no condition of its own inside `if (!active_leases.empty())`, retains the replaced leases behind a barrier on that
    stream; under recording, a copy of the new leases goes to the graph sink. Its two callers pass `ctx.stream()`, they
    are its only callers, and the update function never reassigns its stream after declaring it;
  - the writers: the count of the lease bag's code sites in each of ggml-sycl.cpp, common.cpp, common.hpp and mmvq.cpp;
  - the table sources: the set of ggml-sycl.cpp functions that return a table (`const void * const *` or
    `moe_retained_pointer_table`), and each one's code-site count, so a new reader that takes a table from an upload,
    the query or one of their wrappers turns this red;
  - the readers: the counts of `moe_ptrs_ptr(` sites, of calls of the table dispatchers the readers use, and of
    dispatch-bundle snapshots, each snapshot followed by a retain before the next snapshot;
  - R5d is unreachable: its read sits in the `else` of an `if` nested inside an `if` on the same `const` condition;
  - R12, the MMID direct route: its table handle and operand leases go into its own owner, which its admission bundle
    holds until the terminal host task releases it;
  - R8, R9 and R10, an open defect: the three default decode readers retain nothing after their kernels. These pins
    state today's text on purpose. The fix changes them, and the census rows, in the same commit.

A new writer of the bag, a new caller of a table source or of a counted dispatcher, a dropped retain, or a retain added
to R8-R10 turns this red: grade the change in the census, then update the pin it tripped.

--self-test applies in-memory mutants to the real sources and requires each to fail at its named check, applies benign
edits (re-alignment, re-wrap, comments, log strings) that must pass every check, and requires the unmutated tree to
pass. A case whose precondition text is gone is reported by name; the others still run.

LIMITS (named, not pinned):
  - Queue identity is checked through the setter callers' arguments and each decode dispatcher's
    `stream = ctx.stream()` declaration, not per submission, and not for the other readers.
  - The snapshot check matches any retain text within its window: a retain of an empty or of another vector passes.
  - A retain spelled other than `retain_handles_until_event` (`local_temps.add`, an owner bundle) is not seen.
  - A renamed P10 function, or a writer that reaches the bag through a reference bound elsewhere, is seen only through
    the per-file site count; a writer in a file not read here is not seen at all. A new write through P10's own bag
    reference (P10 has no cover of its own already) is not seen.
  - Table sources are discovered in ggml-sycl.cpp only, by their return type: a reader that gets a table from a
    function of another file or of another return type (a record, a ring) is not seen.
  - An assignment to the update function's stream through an alias (`std::swap`, a pointer to it) is not seen.
  - The R5d pin reads braces, not the preprocessor: an `#if` around the inner `if` is not seen.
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
DOC = "docs/backend/sycl-memory-design.md"
REGRADE = "if you added the retain, regrade the row in %s and update this pin" % DOC
NEW_SITE = ("A new site of a production path is a reader or writer: give it a census row and a cover; a test-only or "
            "probe site is counted too, named in the comment above the count. Log strings and comments are not "
            "counted.")

_VIEWS = {}


def views_of(text: str):
    """(code, bare) of `text`, computed once per text: the unmutated files are shared by every self-test case. `code`
    blanks comments; `bare` also blanks the insides of string and character literals. Both keep every offset."""
    got = _VIEWS.get(text)
    if got is None:
        got = _VIEWS[text] = views(text)
    return got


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
    return word(name) + r"\s*\("


def count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text))


def load() -> dict:
    sources = {}
    for key, rel in FILES.items():
        path = ROOT / rel
        sources[key] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return sources


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def definition(text: str, signature: str, where: str):
    """(head, body_code, body_bare) of the one definition whose start matches the regex `signature` in the bare view:
    `head` runs from the signature to its `{`, and the bodies span the braces."""
    code, bare = views_of(text)
    found = list(re.finditer(signature, bare))
    assert found, "%s: no definition matches %r" % (where, signature)
    assert len(found) == 1, "%s: %r matches %d times, want 1" % (where, signature, len(found))
    open_at = bare.find("{", found[0].end())
    close_at = match_close(bare, open_at) if open_at >= 0 else -1
    assert close_at > open_at, "%s: no balanced body after %r" % (where, signature)
    return code[found[0].start():open_at], code[open_at:close_at + 1], bare[open_at:close_at + 1]


def check_sources(src):
    missing = [FILES[key] for key, text in src.items() if not text]
    assert not missing, "pinned sources not found or empty: %s" % ", ".join(missing)


SETTER_SIG = r"static\s+void\s+ggml_sycl_set_moe_ptr_table_leases\s*\("
UPDATE_SIG = word("bool") + r"\s+ggml_sycl_update_moe_ptr_table\s*\(\s*ggml_backend_sycl_context\s*&"
UPLOAD_SIG = r"static\s+const\s+void\s*\*\s*const\s*\*\s*ggml_sycl_upload_moe_transient_ptr_table\s*\("
SNAP = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle"
SNAP_DEFINITION = flex("std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(const")
SNAP_FIXTURE = flex("ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(&extra, 0, true, true)")
R5D_READ = flex("expert_ptrs_dev = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device));")
R8_TABLE = flex("ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout)")

# The setter's whole tail after its recording arm, normalized: the old bag is taken and, as the very next statement,
# retained behind a barrier on the stream; nothing else touches the bag on that path.
SETTER_TAIL = ("return; } if (!active_leases.empty()) { std::vector<ggml_sycl::mem_handle> old_leases = "
               "active_leases.take_all(); ggml_sycl::retain_handles_until_event(std::move(old_leases), "
               "stream.ext_oneapi_submit_barrier()); } active_leases.assign(std::move(leases)); }")
SETTER_BAG_USES = 5  # the reference, push_back (recording arm), empty(), take_all(), assign()
RECORDING_ARM = ("if (g_ggml_sycl_graph_recording) { if (!leases.empty()) { std::vector<ggml_sycl::mem_handle> "
                 "graph_leases = leases; ggml_sycl::retain_handles_until_event(std::move(graph_leases), "
                 "sycl::event{}); } for (auto & lease : leases) { active_leases.push_back(std::move(lease)); } "
                 "return; }")


def check_setter_ref(src):
    head, _, _ = definition(src["gs"], SETTER_SIG, "gs setter")
    assert re.search(r"std::vector<ggml_sycl::mem_handle>\s+leases\s*,\s*sycl::queue\s*&\s*stream\s*\)\s*$", head), \
        "gs setter: the stream parameter is no longer `sycl::queue & stream`: %r" % head[-120:]


def check_setter_retain(src):
    _, text, _ = definition(src["gs"], SETTER_SIG, "gs setter")
    n = norm(text)
    assert n.endswith(SETTER_TAIL), \
        "gs setter: the tail after the recording arm is no longer take_all() then, as the next statement and with no " \
        "condition, the retain behind a stream barrier; it reads: %r" % n[-400:]
    assert n.count("active_leases") == SETTER_BAG_USES, \
        "gs setter: the bag is used %d times, the census counts %d (a new use can drop leases)" % (
            n.count("active_leases"), SETTER_BAG_USES)


def check_setter_recording(src):
    _, text, _ = definition(src["gs"], SETTER_SIG, "gs setter")
    assert RECORDING_ARM in norm(text), \
        "gs setter: the recording arm no longer hands a copy of the new leases to the graph sink before keeping them"


def check_setter_callers(src):
    _, upload, _ = definition(src["gs"], UPLOAD_SIG, "gs upload")
    assert re.search(r"sycl::queue\s*&\s*q\s*=\s*\*\s*ctx\.stream\(\)\s*;", upload), \
        "gs upload: `sycl::queue & q = *ctx.stream();` is gone"
    assert re.search(flex("ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(leases), q);"), upload), \
        "gs upload: the setter call no longer passes q"
    _, update, _ = definition(src["gs"], UPDATE_SIG, "gs update")
    assert re.search(flex("sycl::queue * stream = ctx.stream();"), update), \
        "gs update: `sycl::queue * stream = ctx.stream();` is gone"
    assert re.search(flex("ggml_sycl_set_moe_ptr_table_leases(extra, device, std::move(table_leases), *stream);"),
                     update), "gs update: the setter call no longer passes *stream"
    _, bare = views_of(src["gs"])
    got = count(calls("ggml_sycl_set_moe_ptr_table_leases"), bare)
    assert got == 3, "gs: the setter has %d code sites, the census counts 3 (definition and two callers)" % got


def check_update_stream(src):
    _, _, update = definition(src["gs"], UPDATE_SIG, "gs update")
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
#          test_moe_ptr_table_dispatch_bundle_retains_table_compact_missing (7). The rest read (9): the snapshot helper,
#          the graph preload's lease copy, a fixture count, and six sites in two private tests.
#   common.cpp 1: P12's clear in release_extra_gpu.
#   common.hpp 1: the declaration.
#   mmvq.cpp 1: a const read in mxfp4_moe_ptr_table_handle_for_tensor (the prepack arm's lease copy).
BAG = word("moe_expert_ptrs_leases") + r"(?!\w)"
BAG_SITES = {"gs": 16, "common_cpp": 1, "common_hpp": 1, "mmvq": 1}


def check_bag_sites(src):
    wrong = []
    for key, want in BAG_SITES.items():
        _, bare = views_of(src[key])
        got = count(BAG, bare)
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
    _, bare = views_of(src["gs"])
    found = set(m.group(1) for m in TABLE_RETURN.finditer(bare))
    new = sorted(found - set(TABLE_SOURCES))
    gone = sorted(set(TABLE_SOURCES) - found)
    wrong = ["%s has %d, the census counts %d" % (name, count(calls(name), bare), want)
             for name, want in TABLE_SOURCES.items() if count(calls(name), bare) != want]
    assert not (new or gone or wrong), \
        "gs table sources moved: new %s, gone %s, counts %s. A new caller of a table source is a reader: give it a " \
        "row in %s and a cover, then change the count. %s" % (new, gone, wrong, DOC, NEW_SITE)


# R1: ggml_sycl_mul_mat_id_vec_q reads the extra's table in its recording arm and its direct arm.
MMVQ_MOE_PTRS_PTR_SITES = 2


def check_mmvq_r1_count(src):
    _, bare = views_of(src["mmvq"])
    got = count(flex("->moe_ptrs_ptr(ctx.device)"), bare)
    total = count(calls("moe_ptrs_ptr"), bare)
    assert got == MMVQ_MOE_PTRS_PTR_SITES and total == MMVQ_MOE_PTRS_PTR_SITES, \
        "mmvq: %d moe_ptrs_ptr( code sites, the census counts %d (R1). %s" % (total, MMVQ_MOE_PTRS_PTR_SITES, NEW_SITE)


def check_mmvq_r1_retain(src):
    code, _ = views_of(src["mmvq"])
    start = re.search(flex("std::vector<ggml_sycl::mem_handle> ptr_table_dispatch_bundle ="), code)
    end = re.search(flex("struct mmvq_stream_segment"), code[start.end():]) if start else None
    assert start and end, "mmvq: R1's dispatch bundle snapshot is gone"
    region = code[start.start():start.end() + end.start()]
    assert re.search(flex("ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle)"), region), \
        "mmvq: R1 no longer retains its dispatch bundle behind its kernel"


# gs snapshot sites: the definition, one private-test fixture, and the readers R5a, R5b, R2 and R5c.
GS_SNAPSHOT_SITES = 6


def snapshot_sites(bare: str):
    return [m.start() for m in re.finditer(calls(SNAP), bare)]


def check_snapshot_count(src):
    _, bare = views_of(src["gs"])
    got = len(snapshot_sites(bare))
    assert got == GS_SNAPSHOT_SITES, \
        "gs: %d snapshot sites, the census counts %d. %s" % (got, GS_SNAPSHOT_SITES, NEW_SITE)


def check_snapshots_retained(src):
    code, bare = views_of(src["gs"])
    sites = snapshot_sites(bare)
    definition_ends = set(m.end() for m in re.finditer(SNAP_DEFINITION, bare))
    bare_reads = []
    for n, begin in enumerate(sites):
        opens = re.compile(calls(SNAP)).match(bare, begin).end()
        if any(begin < end <= opens + 8 for end in definition_ends) or re.compile(SNAP_FIXTURE).match(code, begin):
            continue
        end = sites[n + 1] if n + 1 < len(sites) else len(code)
        if "retain_handles_until_event" not in code[begin:min(begin + 4000, end)]:
            bare_reads.append(line_of(code, begin))
    assert not bare_reads, "gs: snapshot(s) at line(s) %s are not retained before the next snapshot" % bare_reads


# R5d: `const bool moe_hybrid_with_plan` is declared once and read at three more code sites: a log argument, the outer
# `if` and the inner `if`. The inner `if` sits inside the outer one, so its `else` (R5d's read) never runs.
HYBRID = "moe_hybrid_with_plan"
HYBRID_SITES = 4


def check_r5d_decl(src):
    _, bare = views_of(src["gs"])
    got = count(word(HYBRID) + r"(?!\w)", bare)
    assert got == HYBRID_SITES, "gs: %s has %d code sites, the census counts %d" % (HYBRID, got, HYBRID_SITES)
    decls = count(flex("const bool %s = ne12 == 1 || selected_hybrid_route;" % HYBRID), bare)
    assert decls == 1, "gs: the const declaration of %s occurs %d times, want 1" % (HYBRID, decls)


def check_r5d_nesting(src):
    raw = src["gs"]
    code, bare = views_of(raw)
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
    assert re.search(r"Standard\s+\(non-hybrid\)\s+per-expert\s+dispatch", raw[dead_brace:dead_brace + 200]), \
        "gs: the inner `else` no longer opens with the \"Standard (non-hybrid) per-expert dispatch\" comment"
    reads = [m.start() for m in re.finditer(R5D_READ, code)]
    assert len(reads) == 1, "gs: R5d's read occurs %d times, want 1" % len(reads)
    assert dead_brace < reads[0] < dead_close, "gs: R5d's read (line %d) is outside the dead else (lines %d-%d)" % (
        line_of(code, reads[0]), line_of(code, dead_brace), line_of(code, dead_close))
    assert re.compile(r"\}\s*else\s*\{\s*sycl::event\s+ids_copy_event\s*;").match(bare, outer_close), \
        "gs: the outer `if (%s)` no longer closes into `} else { sycl::event ids_copy_event;`" % HYBRID


def check_r8_direct(src):
    code, _ = views_of(src["gs"])
    tables = [m for m in re.finditer(R8_TABLE, code)]
    assert len(tables) == 1, "gs: R8's table query occurs %d times, want 1" % len(tables)
    ret = re.compile(r"\breturn\s*;").search(code, tables[0].end())
    assert ret, "gs: R8 has no return after its dispatch"
    region = code[tables[0].start():ret.end()]
    assert re.search(r"mmvq_moe_batched_dispatch\(\s*ctx\s*,\s*src0\s*,\s*src1\s*,\s*dst\s*,\s*direct_table\s*,\s*"
                     r"nullptr\s*,\s*nullptr\s*,\s*nullptr\s*,[^;]*nullptr\s*,\s*0\s*,\s*nullptr\s*,\s*nullptr\s*,\s*"
                     r"nullptr\s*\)\s*;", region), \
        "gs: R8 no longer dispatches the extra's table with no completion event (%s)" % REGRADE
    assert "retain_handles_until_event" not in region and SNAP not in region, \
        "gs: R8 now retains something between its dispatch and its return (%s)" % REGRADE


def dispatcher_stream(text: str, signature: str, where: str) -> str:
    _, body_code, _ = definition(text, signature, where)
    assert re.search(flex("const queue_ptr stream = ctx.stream();"), body_code), \
        "%s: `const queue_ptr stream = ctx.stream();` is gone" % where
    return body_code


def check_r8_dispatcher(src):
    text = dispatcher_stream(src["mmvq"], r"\bbool\s+mmvq_moe_batched_dispatch\s*\(\s*ggml_backend_sycl_context\s*&",
                             "mmvq mmvq_moe_batched_dispatch")
    assert "retain_handles_until_event" not in text, \
        "mmvq: mmvq_moe_batched_dispatch now retains something (%s, R8)" % REGRADE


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
    down = dispatcher_stream(src["mmvq"], r"\bbool\s+mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4\s*\(",
                             "mmvq cached-Q8 down dispatcher")
    assert "retain_handles_until_event" not in down, \
        "mmvq: the cached-Q8 down dispatcher now retains something (%s, R10)" % REGRADE


# gs calls of the table dispatchers the readers use:
#   mmvq_moe_batched_dispatch: R11 (the hybrid decode record's table), R8, R7 twice (the prompt grouped-down dispatch
#     and the hybrid arm's layout dispatch), R5d (dead) and R2;
#   the pair GLU and cached-Q8 down dispatchers: the retained prompt fusion executor (its owner bundle holds the
#     retained tables) and the decode pair block (R9, R10);
#   ggml_sycl_mul_mat_id_vec_q: R7's retained MMVQ route, which passes the table its upload returned;
#   mmvq_submit_q1_nvfp4_aos_id_admitted: R12; mmvq_submit_q1_nvfp4_aos_id_resident: R5b.
DISPATCH_CALLS = {
    "mmvq_moe_batched_dispatch": 6,
    "mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa": 2,
    "mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4": 2,
    "ggml_sycl_mul_mat_id_vec_q": 1,
    "mmvq_submit_q1_nvfp4_aos_id_admitted": 1,
    "mmvq_submit_q1_nvfp4_aos_id_resident": 1,
}
R9_DISPATCH = flex("const bool ok_glu = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(")
R10_DISPATCH = flex("ok_down = mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(")
PAIR_END = flex("if (decode_pair_glu_dispatched) {")


def check_dispatch_calls(src):
    _, bare = views_of(src["gs"])
    wrong = ["%s has %d, the census counts %d" % (name, count(calls(name), bare), want)
             for name, want in DISPATCH_CALLS.items() if count(calls(name), bare) != want]
    assert not wrong, "gs: dispatcher calls moved: %s. A new call reads a table: give it a row in %s and a cover, " \
        "then change the count. %s" % ("; ".join(wrong), DOC, NEW_SITE)


def check_r9_r10_caller(src):
    code, _ = views_of(src["gs"])
    found = {}
    for name, anchor in (("R9 dispatch", R9_DISPATCH), ("R10 dispatch", R10_DISPATCH), ("pair end", PAIR_END)):
        hits = [m for m in re.finditer(anchor, code)]
        assert len(hits) == 1, "gs: the %s anchor occurs %d times, want 1" % (name, len(hits))
        found[name] = hits[0]
    start, end = found["R9 dispatch"].start(), found["pair end"].start()
    assert start < found["R10 dispatch"].start() < end, "gs: R9 and R10's dispatches no longer precede the pair end"
    ret = re.compile(r"\breturn\s*;").search(code, end)
    region = code[start:ret.end() if ret else end]
    assert "retain_handles_until_event" not in region and SNAP not in region, \
        "gs: the decode pair block now retains something after its dispatches (%s, R9/R10)" % REGRADE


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


def check_r12_owner(src):
    code, _ = views_of(src["gs"])
    at = 0
    for name, anchor in R12_CHAIN:
        hits = [m for m in re.finditer(anchor, code)]
        assert len(hits) == 1, "gs: R12's %s occurs %d times, want 1; regrade R12 in %s" % (name, len(hits), DOC)
        assert hits[0].start() >= at, "gs: R12's %s (line %d) is out of order; regrade R12 in %s" % (
            name, line_of(code, hits[0].start()), DOC)
        at = hits[0].end()


# gs `moe_ptrs_ptr(` code sites. The 11:
#   2 private-test fixtures (R5f);
#   1 preload probe, no kernel (R5e);
#   1 the upload's return (P1);
#   3 in the fusion table query: a validity check and its two returns, which hand the table to kernels (R8-R10 and the
#     other callers counted in TABLE_SOURCES);
#   2 validity checks in ggml_sycl_update_moe_ptr_table (P2);
#   2 kernel readers that read the table directly: the XMX MoE path (R3) and R5d's dead read.
# The other readers reach the table through a snapshot bundle or a table source, counted above.
GS_MOE_PTRS_PTR_SITES = 11


def check_moe_ptrs_ptr_count(src):
    _, bare = views_of(src["gs"])
    got = count(calls("moe_ptrs_ptr"), bare)
    assert got == GS_MOE_PTRS_PTR_SITES, "gs: %d moe_ptrs_ptr( code sites, the census counts %d: grade the new site " \
        "in %s, then change the number. %s" % (got, GS_MOE_PTRS_PTR_SITES, DOC, NEW_SITE)


CHECKS = [
    ("sources", "the four pinned sources exist and are not empty", check_sources),
    ("setter-ref", "the setter's stream is a sycl::queue &, so a replacement always has a queue for its barrier",
     check_setter_ref),
    ("setter-retain", "outside recording, the statement right after take_all() retains the old leases behind a "
     "barrier on the stream, with no condition", check_setter_retain),
    ("setter-recording", "under graph recording, the setter hands a copy of the new leases to the graph sink",
     check_setter_recording),
    ("setter-callers", "the setter's two callers hand it ctx.stream(), and they are its only callers",
     check_setter_callers),
    ("update-stream", "ggml_sycl_update_moe_ptr_table never reassigns its stream after declaring it",
     check_update_stream),
    ("bag-sites", "the lease bag's code sites per file are the writer census", check_bag_sites),
    ("table-sources", "the gs functions that return a table, and their code sites, are the census",
     check_table_sources),
    ("mmvq-r1-count", "mmvq reads the extra's table at R1's two counted sites", check_mmvq_r1_count),
    ("mmvq-r1-retain", "mmvq retains R1's dispatch bundle behind its kernel", check_mmvq_r1_retain),
    ("snapshot-count", "gs dispatch-bundle snapshot sites are the census count", check_snapshot_count),
    ("snapshots-retained", "every gs dispatch-bundle snapshot is retained before the next", check_snapshots_retained),
    ("r5d-decl", "R5d: moe_hybrid_with_plan is one const, declared once, at 4 code sites", check_r5d_decl),
    ("r5d-nesting", "R5d: its read is in the else of an if nested inside an if on the same const (unreachable)",
     check_r5d_nesting),
    ("r8-direct", "R8: the decode direct route dispatches the extra's table and returns with no retain (open defect)",
     check_r8_direct),
    ("r8-dispatcher", "R8: mmvq_moe_batched_dispatch submits on ctx.stream() and retains nothing",
     check_r8_dispatcher),
    ("r9-r10-dispatchers", "R9/R10: the pair GLU dispatcher retains only in its prepack arm, the cached-Q8 down "
     "dispatcher not at all (open defect)", check_r9_r10_dispatchers),
    ("dispatch-calls", "gs calls of the table readers' dispatchers are the census count", check_dispatch_calls),
    ("r9-r10-caller", "R9/R10: the decode pair block retains nothing after its dispatches (open defect)",
     check_r9_r10_caller),
    ("r12-owner", "R12: the MMID direct route's table and leases go into its own owner, released by its terminal task",
     check_r12_owner),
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

# (name, [(file, precondition text, replacement)], the check that must catch it). Each is a plausible good-faith edit.
MUTANTS = [
    ("r5d-made-live",
     [("gs", "        if (moe_hybrid_with_plan) {\n            // Not recordable:",
       "        if (moe_hybrid_with_plan && ne12 == 1) {\n            // Not recordable:")], "r5d-nesting"),
    ("new-no-retain-query-reader",
     [("gs", "ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout);\n",
       "ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout);\n"
       "            const void * const * gate_table =\n"
       "                moe_fusion_full_local_ptr_table(src0, ctx.device, direct_layout);\n")],
     "table-sources"),
    ("decode-direct-retain-without-pin-update",
     [("gs", "(long long) selected_rows);\n                        }\n                    }\n"
       "                    return;",
       "(long long) selected_rows);\n                        }\n                    }\n"
       "                    ggml_sycl::retain_handles_until_event(std::move(direct_retained),\n"
       "                                                          ctx.stream()->ext_oneapi_submit_barrier());\n"
       "                    return;")], "r8-direct"),
    ("old-leases-cleared-before-retain",
     [("gs", "active_leases.take_all();\n        ggml_sycl::retain_handles_until_event(std::move(old_leases), "
       "stream.ext_oneapi_submit_barrier());",
       "active_leases.take_all();\n        old_leases.clear();\n        ggml_sycl::retain_handles_until_event("
       "std::move(old_leases), stream.ext_oneapi_submit_barrier());")], "setter-retain"),
    ("retain-under-another-condition",
     [("gs", "active_leases.take_all();\n        ggml_sycl::retain_handles_until_event(std::move(old_leases), "
       "stream.ext_oneapi_submit_barrier());",
       "active_leases.take_all();\n        if (stream.is_in_order()) {\n"
       "            ggml_sycl::retain_handles_until_event("
       "std::move(old_leases), stream.ext_oneapi_submit_barrier());\n        }")], "setter-retain"),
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
       "}\n\n" + MMID)], "dispatch-calls"),
    ("r12-owner-drops-the-table-handle",
     [("gs", "retained_table.table_handle) : std::nullopt;", "retained_table.role_leases.front()) : std::nullopt;")],
     "r12-owner"),
]

# (name, [(file, precondition text, replacement)]): edits that change nothing the census grades. Every check must pass.
BENIGN = [
    ("realign-r5d-read",
     [("gs", "                    expert_ptrs_dev    = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(",
       "                    expert_ptrs_dev = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(")]),
    ("rewrap-r9-dispatch",
     [("gs", "                    const bool ok_glu = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(\n",
       "                    const bool ok_glu =\n"
       "                        mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(\n")]),
    ("rewrap-r8-call",
     [("gs", "                    nullptr, 0, nullptr, nullptr, nullptr);\n                if (direct_ok) {\n",
       "                    nullptr, 0,\n                    nullptr, nullptr,\n                    nullptr);\n"
       "                if (direct_ok) {\n")]),
    ("comment-in-setter",
     [("gs", "    auto & active_leases = extra->weight().moe_expert_ptrs_leases[device];\n"
       "    if (g_ggml_sycl_graph_recording) {\n",
       "    auto & active_leases = extra->weight().moe_expert_ptrs_leases[device];\n"
       "    // Recording: the graph sink keeps a copy; the bag keeps the leases (retain_handles_until_event).\n"
       "    if (g_ggml_sycl_graph_recording) {\n")]),
    ("log-string-names-the-query",
     [("gs", MMID,
       "static void ggml_sycl_note_fusion_query_miss(const char * name) {\n"
       "    GGML_SYCL_DEBUG(\"[MOE] moe_fusion_full_local_ptr_table(%s) missed\\n\", name);\n}\n\n" + MMID)]),
    ("log-string-names-the-bag",
     [("common_cpp", "            extra->weight_ext->moe_expert_ptrs_leases[i].clear();\n",
       "            GGML_SYCL_DEBUG(\"[MOE] release_extra_gpu clears moe_expert_ptrs_leases[%d]\\n\", i);\n"
       "            extra->weight_ext->moe_expert_ptrs_leases[i].clear();\n")]),
]


def apply(real: dict, edits) -> tuple:
    """(mutated sources, None) or (None, why the precondition is stale)."""
    mutated = dict(real)
    for key, old, new in edits:
        found = mutated[key].count(old)
        if found != 1:
            return None, "its precondition text occurs %d times in %s, want 1: %r" % (found, FILES[key], old[:80])
        mutated[key] = mutated[key].replace(old, new, 1)
    return mutated, None


def self_test() -> int:
    began = time.monotonic()
    real = load()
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
        if failed:
            problems.append("FALSE ALARM on benign case %s: %s" % (
                name, "; ".join("[%s] %s" % item for item in failed.items())))
        else:
            passed += 1
            print("benign %s passes" % name)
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

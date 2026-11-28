#!/usr/bin/env python3
"""The MoE pointer-table lease census (docs/backend/sycl-memory-design.md, "Pointer-table lease census"), pinned in
source.

A kernel that reads an expert pointer table reads raw device pointers, so every expert the table names must stay leased
until that kernel is done. The census grades every path that publishes or drops the table's leases (P rows) and every
kernel that reads a table (R rows). This contract pins, in comment-stripped text:

  - the setter: its stream is a `sycl::queue &`; outside graph recording, the statement right after `take_all()`, with
    no condition of its own inside `if (!active_leases.empty())`, retains the replaced leases behind a barrier on that
    stream; under recording, a copy of the new leases goes to the graph sink. Its two callers pass `ctx.stream()`, they
    are its only callers, and the update function never reassigns its stream after declaring it;
  - the writers: the count of the lease bag's code sites in each of ggml-sycl.cpp, common.cpp, common.hpp and mmvq.cpp;
  - the readers: the counts of `moe_ptrs_ptr(` sites, of fusion table query sites, of calls of the three mmvq
    dispatchers that decode readers use, and of dispatch-bundle snapshots, each snapshot followed by a retain before
    the next snapshot;
  - R5d is unreachable: its read sits in the `else` of an `if` nested inside an `if` on the same `const` condition;
  - R8, R9 and R10, an open defect: the three default decode readers retain nothing after their kernels. These pins
    state today's text on purpose. The fix changes them, and the census rows, in the same commit.

A new reader or writer, a dropped retain, or a retain added to R8-R10 turns this red: grade the change in the census,
then update the pin it tripped.

--self-test applies in-memory mutants to the real sources and requires each to fail at its named check, and the
unmutated tree to pass. A mutant whose precondition text is gone is reported by name; the others still run.

LIMITS (named, not pinned):
  - Queue identity is checked through the setter callers' arguments and each decode dispatcher's
    `stream = ctx.stream()` declaration, not per submission, and not for the other readers.
  - The snapshot check matches any retain text within its window: a retain of an empty or of another vector passes.
  - A retain spelled other than `retain_handles_until_event` (`local_temps.add`, an owner bundle) is not seen.
  - A renamed P10 function, or a writer that reaches the bag through a reference bound elsewhere, is seen only through
    the per-file site count; a writer in a file not read here is not seen at all.
  - An assignment to the update function's stream through an alias (`std::swap`, a pointer to it) is not seen.
  - The R5d pin reads braces, not the preprocessor: an `#if` around the inner `if` is not seen.
"""
import re
import sys
import time

from sycl_gate import ROOT, body, finish, gate, match_close, norm, views

FILES = {
    "gs": "ggml/src/ggml-sycl/ggml-sycl.cpp",
    "mmvq": "ggml/src/ggml-sycl/mmvq.cpp",
    "common_cpp": "ggml/src/ggml-sycl/common.cpp",
    "common_hpp": "ggml/src/ggml-sycl/common.hpp",
}
DOC = "docs/backend/sycl-memory-design.md"
REGRADE = ("if you added the retain, regrade the row in %s and update this pin" % DOC)

_VIEWS = {}


def views_of(text: str):
    """(code, bare) of `text`, computed once per text: the unmutated files are shared by every self-test mutant."""
    got = _VIEWS.get(text)
    if got is None:
        got = _VIEWS[text] = views(text)
    return got


def load() -> dict:
    sources = {}
    for key, rel in FILES.items():
        path = ROOT / rel
        sources[key] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return sources


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def definition(code: str, signature: str, where: str):
    """(head, body) of the one definition starting with `signature`: `head` runs from the signature to its `{`."""
    at = code.find(signature)
    assert at >= 0, "%s: no definition starts with %r" % (where, signature)
    assert code.find(signature, at + 1) < 0, "%s: %r occurs more than once" % (where, signature)
    text = body(code, signature)
    assert text, "%s: no balanced body after %r" % (where, signature)
    return code[at:code.find("{", at + len(signature))], text


def check_sources(src):
    missing = [FILES[key] for key, text in src.items() if not text]
    assert not missing, "pinned sources not found or empty: %s" % ", ".join(missing)


SETTER_SIG = "static void ggml_sycl_set_moe_ptr_table_leases("
UPDATE_SIG = "bool ggml_sycl_update_moe_ptr_table(ggml_backend_sycl_context &"
UPLOAD_SIG = "static const void * const * ggml_sycl_upload_moe_transient_ptr_table("
SNAP = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle("
SNAP_DEFINITION = "std::vector<ggml_sycl::mem_handle> ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(const"
SNAP_FIXTURE = "ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(&extra, 0, true, true)"
R5D_READ = "expert_ptrs_dev    = static_cast<const void * const *>(src0_extra->moe_ptrs_ptr(ctx.device));"
R8_TABLE = "ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout)"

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
    code, _ = views_of(src["gs"])
    head, _ = definition(code, SETTER_SIG, "gs setter")
    assert re.search(r"std::vector<ggml_sycl::mem_handle>\s+leases\s*,\s*sycl::queue\s*&\s*stream\s*\)\s*$", head), \
        "gs setter: the stream parameter is no longer `sycl::queue & stream`: %r" % head[-120:]


def check_setter_retain(src):
    code, _ = views_of(src["gs"])
    _, text = definition(code, SETTER_SIG, "gs setter")
    n = norm(text)
    assert n.endswith(SETTER_TAIL), \
        "gs setter: the tail after the recording arm is no longer take_all() then, as the next statement and with no " \
        "condition, the retain behind a stream barrier; it reads: %r" % n[-400:]
    assert n.count("active_leases") == SETTER_BAG_USES, \
        "gs setter: the bag is used %d times, the census counts %d (a new use can drop leases)" % (
            n.count("active_leases"), SETTER_BAG_USES)


def check_setter_recording(src):
    code, _ = views_of(src["gs"])
    _, text = definition(code, SETTER_SIG, "gs setter")
    assert RECORDING_ARM in norm(text), \
        "gs setter: the recording arm no longer hands a copy of the new leases to the graph sink before keeping them"


def check_setter_callers(src):
    code, _ = views_of(src["gs"])
    _, upload = definition(code, UPLOAD_SIG, "gs upload")
    assert re.search(r"sycl::queue\s*&\s*q\s*=\s*\*\s*ctx\.stream\(\)\s*;", upload), \
        "gs upload: `sycl::queue & q = *ctx.stream();` is gone"
    assert re.search(r"ggml_sycl_set_moe_ptr_table_leases\(\s*extra\s*,\s*device\s*,\s*std::move\(leases\)\s*,\s*q\s*\)"
                     r"\s*;", upload), "gs upload: the setter call no longer passes q"
    _, update = definition(code, UPDATE_SIG, "gs update")
    assert re.search(r"sycl::queue\s*\*\s*stream\s*=\s*ctx\.stream\(\)\s*;", update), \
        "gs update: `sycl::queue * stream = ctx.stream();` is gone"
    assert re.search(r"ggml_sycl_set_moe_ptr_table_leases\(\s*extra\s*,\s*device\s*,\s*std::move\(table_leases\)\s*,"
                     r"\s*\*\s*stream\s*\)\s*;", update), "gs update: the setter call no longer passes *stream"
    calls = code.count("ggml_sycl_set_moe_ptr_table_leases(")
    assert calls == 3, "gs: the setter has %d code sites, the census counts 3 (definition and two callers)" % calls


def check_update_stream(src):
    _, bare = views_of(src["gs"])
    _, update = definition(bare, UPDATE_SIG, "gs update")
    decls = list(re.finditer(r"sycl::queue\s*\*\s*stream\s*=\s*ctx\.stream\(\)\s*;", update))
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
#          test_moe_ptr_table_dispatch_bundle_retains_table_compact_missing. The rest read: the snapshot helper, the
#          graph preload's lease copy, a fixture count and five sites in two private tests.
#   common.cpp 1: P12's clear in release_extra_gpu.
#   common.hpp 1: the declaration.
#   mmvq.cpp 1: a const read in mxfp4_moe_ptr_table_handle_for_tensor (the prepack arm's lease copy).
BAG = "moe_expert_ptrs_leases"
BAG_SITES = {"gs": 16, "common_cpp": 1, "common_hpp": 1, "mmvq": 1}


def check_bag_sites(src):
    wrong = []
    for key, want in BAG_SITES.items():
        code, _ = views_of(src[key])
        got = code.count(BAG)
        if got != want:
            wrong.append("%s has %d, the census counts %d" % (FILES[key], got, want))
    assert not wrong, "lease bag code sites moved (grade a new writer as a publication row, then change the count): " \
        + "; ".join(wrong)


# R1: ggml_sycl_mul_mat_id_vec_q reads the extra's table in its recording arm and its direct arm.
MMVQ_MOE_PTRS_PTR_SITES = 2


def check_mmvq_r1_count(src):
    code, _ = views_of(src["mmvq"])
    got = code.count("->moe_ptrs_ptr(ctx.device)")
    assert got == MMVQ_MOE_PTRS_PTR_SITES and code.count("moe_ptrs_ptr(") == MMVQ_MOE_PTRS_PTR_SITES, \
        "mmvq: %d moe_ptrs_ptr( code sites, the census counts %d (R1)" % (code.count("moe_ptrs_ptr("),
                                                                         MMVQ_MOE_PTRS_PTR_SITES)


def check_mmvq_r1_retain(src):
    code, _ = views_of(src["mmvq"])
    start = code.find("std::vector<ggml_sycl::mem_handle> ptr_table_dispatch_bundle =")
    end = code.find("struct mmvq_stream_segment", start)
    assert start >= 0 and end > start, "mmvq: R1's dispatch bundle snapshot is gone"
    assert "ggml_sycl::retain_handles_until_event(std::move(ptr_table_dispatch_bundle)" in code[start:end], \
        "mmvq: R1 no longer retains its dispatch bundle behind its kernel"


# gs snapshot sites: the definition, one private-test fixture, and the readers R5a, R5b, R2 and R5c.
GS_SNAPSHOT_SITES = 6


def snapshot_sites(code: str):
    sites, at = [], code.find(SNAP)
    while at >= 0:
        sites.append(at)
        at = code.find(SNAP, at + 1)
    return sites


def check_snapshot_count(src):
    code, _ = views_of(src["gs"])
    got = len(snapshot_sites(code))
    assert got == GS_SNAPSHOT_SITES, "gs: %d snapshot sites, the census counts %d" % (got, GS_SNAPSHOT_SITES)


def check_snapshots_retained(src):
    code, _ = views_of(src["gs"])
    sites = snapshot_sites(code)
    bare_reads = []
    for n, begin in enumerate(sites):
        if SNAP_DEFINITION in code[begin - 40:begin + 80] or code.startswith(SNAP_FIXTURE, begin):
            continue
        end = sites[n + 1] if n + 1 < len(sites) else len(code)
        if "retain_handles_until_event" not in code[begin:min(begin + 4000, end)]:
            bare_reads.append(line_of(code, begin))
    assert not bare_reads, "gs: snapshot(s) at line(s) %s are not retained before the next snapshot" % bare_reads


# R5d: `const bool moe_hybrid_with_plan` is declared once and read at three more code sites: a log, the outer `if` and
# the inner `if`. The inner `if` sits inside the outer one, so its `else` (R5d's read) never runs.
HYBRID = "moe_hybrid_with_plan"
HYBRID_SITES = 4


def check_r5d_decl(src):
    code, _ = views_of(src["gs"])
    got = len(re.findall(r"\b%s\b" % HYBRID, code))
    assert got == HYBRID_SITES, "gs: %s has %d code sites, the census counts %d" % (HYBRID, got, HYBRID_SITES)
    decls = re.findall(r"const\s+bool\s+%s\s*=\s*ne12\s*==\s*1\s*\|\|\s*selected_hybrid_route\s*;" % HYBRID, code)
    assert len(decls) == 1, "gs: the const declaration of %s occurs %d times, want 1" % (HYBRID, len(decls))


def check_r5d_nesting(src):
    raw = src["gs"]
    code, bare = views_of(raw)
    opens = [m.start() for m in re.finditer(r"\bif\s*\(\s*%s\s*\)\s*\{" % HYBRID, bare)]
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
    assert "Standard (non-hybrid) per-expert dispatch" in raw[dead_brace:dead_brace + 200], \
        "gs: the inner `else` no longer opens with the \"Standard (non-hybrid) per-expert dispatch\" comment"
    assert code.count(R5D_READ) == 1, "gs: R5d's read occurs %d times, want 1" % code.count(R5D_READ)
    read = code.find(R5D_READ)
    assert dead_brace < read < dead_close, "gs: R5d's read (line %d) is outside the dead else (lines %d-%d)" % (
        line_of(code, read), line_of(code, dead_brace), line_of(code, dead_close))
    assert re.compile(r"\}\s*else\s*\{\s*sycl::event\s+ids_copy_event\s*;").match(bare, outer_close), \
        "gs: the outer `if (%s)` no longer closes into `} else { sycl::event ids_copy_event;`" % HYBRID


# The fusion table query, moe_fusion_full_local_ptr_table, hands the extra's own table to kernels. Its 10 code sites:
# the definition; the two ensure helpers (moe_fusion_ensure_full_local_ptr_table and its _from_descriptor form, whose
# callers are R5a, R5b and graph preparation); ggml_sycl_moe_decode_direct_table (R8); the pair GLU's gate and up
# queries and re-queries (R9, four); the cached-Q8 down query and re-query (R10, two).
QUERY = "moe_fusion_full_local_ptr_table("
QUERY_SITES = 10


def check_query_count(src):
    code, _ = views_of(src["gs"])
    got = code.count(QUERY)
    assert got == QUERY_SITES, "gs: %s has %d code sites, the census counts %d: a new caller is a reader; grade it " \
        "in %s, then change the count" % (QUERY, got, QUERY_SITES, DOC)


def check_r8_direct(src):
    code, _ = views_of(src["gs"])
    assert code.count(R8_TABLE) == 1, "gs: R8's table query occurs %d times, want 1" % code.count(R8_TABLE)
    at = code.find(R8_TABLE)
    ret = re.compile(r"\breturn\s*;").search(code, at)
    assert ret, "gs: R8 has no return after its dispatch"
    region = code[at:ret.end()]
    assert re.search(r"mmvq_moe_batched_dispatch\(\s*ctx\s*,\s*src0\s*,\s*src1\s*,\s*dst\s*,\s*direct_table\s*,\s*"
                     r"nullptr\s*,\s*nullptr\s*,\s*nullptr\s*,[^;]*nullptr\s*,\s*0\s*,\s*nullptr\s*,\s*nullptr\s*,\s*"
                     r"nullptr\s*\)\s*;", region), \
        "gs: R8 no longer dispatches the extra's table with no completion event (%s)" % REGRADE
    assert "retain_handles_until_event" not in region and SNAP not in region, \
        "gs: R8 now retains something between its dispatch and its return (%s)" % REGRADE


def dispatcher_stream(code: str, signature: str, where: str) -> str:
    _, text = definition(code, signature, where)
    assert re.search(r"const\s+queue_ptr\s+stream\s*=\s*ctx\.stream\(\)\s*;", text), \
        "%s: `const queue_ptr stream = ctx.stream();` is gone" % where
    return text


def check_r8_dispatcher(src):
    code, _ = views_of(src["mmvq"])
    text = dispatcher_stream(code, "bool mmvq_moe_batched_dispatch(ggml_backend_sycl_context &",
                             "mmvq mmvq_moe_batched_dispatch")
    assert "retain_handles_until_event" not in text, \
        "mmvq: mmvq_moe_batched_dispatch now retains something (%s, R8)" % REGRADE


def check_r9_r10_dispatchers(src):
    code, _ = views_of(src["mmvq"])
    glu = dispatcher_stream(code, "bool mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(", "mmvq pair GLU dispatcher")
    retains = re.findall(r"retain_handles_until_event\(\s*([^,]*),", glu)
    assert retains == ["std::move(prepack_retained_handles)"] * 2, \
        "mmvq: the pair GLU dispatcher's retains are %r, the census counts the prepack arm's two (%s, R9)" % (
            retains, REGRADE)
    prepack = glu.find("mxfp4_moe_gateup_prepack_selected_rows_submit(")
    assert 0 <= prepack < glu.find("retain_handles_until_event"), \
        "mmvq: the pair GLU dispatcher's retains are no longer in its prepack arm (%s, R9)" % REGRADE
    down = dispatcher_stream(code, "bool mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(",
                             "mmvq cached-Q8 down dispatcher")
    assert "retain_handles_until_event" not in down, \
        "mmvq: the cached-Q8 down dispatcher now retains something (%s, R10)" % REGRADE


# gs calls of the dispatchers the table readers use. mmvq_moe_batched_dispatch: R11 (the hybrid decode record's table),
# R8, R7 (the prompt grouped-down dispatch and the hybrid arm's layout dispatch), R5d (dead) and R2. The pair GLU and
# cached-Q8 down dispatchers: the retained prompt fusion executor (P8's retained tables, held by its owner bundle) and
# the decode pair block (R9, R10).
DISPATCH_CALLS = {"mmvq_moe_batched_dispatch(": 6, "mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa(": 2,
                  "mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4(": 2}
R9_DISPATCH = "const bool ok_glu = mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa("
R10_DISPATCH = "ok_down = mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4("
PAIR_END = "if (decode_pair_glu_dispatched) {"


def check_dispatch_calls(src):
    code, _ = views_of(src["gs"])
    wrong = ["%s has %d, the census counts %d" % (name, code.count(name), want)
             for name, want in DISPATCH_CALLS.items() if code.count(name) != want]
    assert not wrong, "gs: dispatcher calls moved (a new call is a reader: grade it in %s): %s" % (DOC,
                                                                                                    "; ".join(wrong))


def check_r9_r10_caller(src):
    code, _ = views_of(src["gs"])
    for anchor in (R9_DISPATCH, R10_DISPATCH, PAIR_END):
        assert code.count(anchor) == 1, "gs: %r occurs %d times, want 1" % (anchor, code.count(anchor))
    start, end = code.find(R9_DISPATCH), code.find(PAIR_END)
    assert start < code.find(R10_DISPATCH) < end, "gs: R9 and R10's dispatches no longer precede the pair block's end"
    ret = re.compile(r"\breturn\s*;").search(code, end)
    region = code[start:ret.end() if ret else end]
    assert "retain_handles_until_event" not in region and SNAP not in region, \
        "gs: the decode pair block now retains something after its dispatches (%s, R9/R10)" % REGRADE


# gs `moe_ptrs_ptr(` code sites. The 11:
#   2 private-test fixtures (R5f);
#   1 preload probe, no kernel (R5e);
#   1 the upload's return (P1);
#   3 in the fusion table query: a validity check and its two returns, which hand the table to kernels (R8-R10 and the
#     callers counted at QUERY_SITES);
#   2 validity checks in ggml_sycl_update_moe_ptr_table (P2);
#   2 kernel readers that read the table directly: the XMX MoE path (R3) and R5d's dead read.
# The other readers reach the table through a snapshot bundle or the query, counted above.
GS_MOE_PTRS_PTR_SITES = 11


def check_moe_ptrs_ptr_count(src):
    code, _ = views_of(src["gs"])
    got = code.count("moe_ptrs_ptr(")
    assert got == GS_MOE_PTRS_PTR_SITES, "gs: %d moe_ptrs_ptr( code sites, the census counts %d: grade the new site " \
        "in %s, then change the number" % (got, GS_MOE_PTRS_PTR_SITES, DOC)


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
    ("mmvq-r1-count", "mmvq reads the extra's table at R1's two counted sites", check_mmvq_r1_count),
    ("mmvq-r1-retain", "mmvq retains R1's dispatch bundle behind its kernel", check_mmvq_r1_retain),
    ("snapshot-count", "gs dispatch-bundle snapshot sites are the census count", check_snapshot_count),
    ("snapshots-retained", "every gs dispatch-bundle snapshot is retained before the next", check_snapshots_retained),
    ("r5d-decl", "R5d: moe_hybrid_with_plan is one const, declared once, at 4 code sites", check_r5d_decl),
    ("r5d-nesting", "R5d: its read is in the else of an if nested inside an if on the same const (unreachable)",
     check_r5d_nesting),
    ("query-count", "the fusion table query's code sites are the census count", check_query_count),
    ("r8-direct", "R8: the decode direct route dispatches the extra's table and returns with no retain (open defect)",
     check_r8_direct),
    ("r8-dispatcher", "R8: mmvq_moe_batched_dispatch submits on ctx.stream() and retains nothing",
     check_r8_dispatcher),
    ("r9-r10-dispatchers", "R9/R10: the pair GLU dispatcher retains only in its prepack arm, the cached-Q8 down "
     "dispatcher not at all (open defect)", check_r9_r10_dispatchers),
    ("dispatch-calls", "gs calls of the table readers' dispatchers are the census count", check_dispatch_calls),
    ("r9-r10-caller", "R9/R10: the decode pair block retains nothing after its dispatches (open defect)",
     check_r9_r10_caller),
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


# (name, file, precondition text, replacement, the check that must catch it). Each is a plausible good-faith edit.
MUTANTS = [
    ("r5d-made-live", "gs",
     "        if (moe_hybrid_with_plan) {\n            // Not recordable:",
     "        if (moe_hybrid_with_plan && ne12 == 1) {\n            // Not recordable:", "r5d-nesting"),
    ("new-no-retain-query-reader", "gs",
     "ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout);\n",
     "ggml_sycl_moe_decode_direct_table(ctx, src0, selected_rows, &direct_layout);\n"
     "            const void * const * gate_table = moe_fusion_full_local_ptr_table(src0, ctx.device, direct_layout);\n",
     "query-count"),
    ("decode-direct-retain-without-pin-update", "gs",
     "(long long) selected_rows);\n                        }\n                    }\n                    return;",
     "(long long) selected_rows);\n                        }\n                    }\n"
     "                    ggml_sycl::retain_handles_until_event(std::move(direct_retained),\n"
     "                                                          ctx.stream()->ext_oneapi_submit_barrier());\n"
     "                    return;", "r8-direct"),
    ("old-leases-cleared-before-retain", "gs",
     "active_leases.take_all();\n        ggml_sycl::retain_handles_until_event(std::move(old_leases), "
     "stream.ext_oneapi_submit_barrier());",
     "active_leases.take_all();\n        old_leases.clear();\n        ggml_sycl::retain_handles_until_event("
     "std::move(old_leases), stream.ext_oneapi_submit_barrier());", "setter-retain"),
    ("retain-under-another-condition", "gs",
     "active_leases.take_all();\n        ggml_sycl::retain_handles_until_event(std::move(old_leases), "
     "stream.ext_oneapi_submit_barrier());",
     "active_leases.take_all();\n        if (stream.is_in_order()) {\n            ggml_sycl::retain_handles_until_event("
     "std::move(old_leases), stream.ext_oneapi_submit_barrier());\n        }", "setter-retain"),
    ("update-reassigns-stream", "gs",
     "    GGML_ASSERT(stream != nullptr && \"MoE pointer-table update",
     "    stream = &cache->get_bcs_queue();\n    GGML_ASSERT(stream != nullptr && \"MoE pointer-table update",
     "update-stream"),
    ("new-function-clears-the-bag", "gs",
     "void ggml_sycl_retain_moe_ptr_table_leases_until_event(ggml_tensor_extra_gpu * extra, int device, "
     "sycl::event event) {",
     "static void ggml_sycl_forget_moe_ptr_table_leases(ggml_tensor_extra_gpu * extra, int device) {\n"
     "    extra->weight().moe_expert_ptrs_leases[device].clear();\n}\n\n"
     "void ggml_sycl_retain_moe_ptr_table_leases_until_event(ggml_tensor_extra_gpu * extra, int device, "
     "sycl::event event) {", "bag-sites"),
    ("recording-arm-stops-retaining", "gs",
     "            ggml_sycl::retain_handles_until_event(std::move(graph_leases), sycl::event{});\n",
     "", "setter-recording"),
    ("pair-glu-retains-outside-prepack", "mmvq",
     "    GGML_SYCL_DEBUG(\"[MOE-PAIR-GLU] Dispatched %d GPU experts",
     "    ggml_sycl::retain_handles_until_event(std::move(table_leases), kernel_event);\n"
     "    GGML_SYCL_DEBUG(\"[MOE-PAIR-GLU] Dispatched %d GPU experts", "r9-r10-dispatchers"),
]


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
    for name, key, old, new, expect in MUTANTS:
        found = real[key].count(old)
        if found != 1:
            problems.append("STALE mutant %s: its precondition text occurs %d times in %s, want 1" % (
                name, found, FILES[key]))
            continue
        mutated = dict(real)
        mutated[key] = real[key].replace(old, new, 1)
        failed = [k for k, why in evaluate(mutated).items() if why]
        if expect in failed:
            caught += 1
            others = [k for k in failed if k != expect]
            print("caught %s at %s%s" % (name, expect, " (also %s)" % ", ".join(others) if others else ""))
        else:
            problems.append("MISSED mutant %s: want a failure at %s, failed: %s" % (
                name, expect, ", ".join(failed) or "nothing"))
    print("self-test wall time: %.2f s" % (time.monotonic() - began))
    for problem in problems:
        print("FAIL " + problem, file=sys.stderr)
    if problems:
        return 1
    print("moe ptr-table lease census self-test: PASS (%d/%d mutants caught, unmutated tree passes)" % (
        caught, len(MUTANTS)))
    return 0


def main() -> None:
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    if sys.argv[1:]:
        print("usage: %s [--self-test]" % sys.argv[0], file=sys.stderr)
        sys.exit(2)
    src = load()
    for key, title, check in CHECKS:
        with gate("[%s] %s" % (key, title)):
            check(src)
    finish("moe ptr-table lease census source contract: PASS", min_checks=len(CHECKS))


if __name__ == "__main__":
    main()

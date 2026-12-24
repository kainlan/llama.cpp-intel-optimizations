#!/usr/bin/env python3
"""Source contract: a direct-stage fill whose source is a cache entry holds that
entry's lease until the fill's event.

The fill's source is read by a copy that runs after the call returns, so a cache
reclaim that frees the source early would corrupt the copy. Each caller whose source
is a cache entry therefore holds that source's lease until the stage result's event: it
builds an owner handoff over the source and retains it to the event, or (the prefetcher)
keeps the source owner in the request beside the event.

This is a tripwire, not a proof. A later change to a lease site, made without knowing
the rule, fails here and has to update a pin in the same commit, where a reviewer sees it.

WHAT IT CHECKS, in the comment-stripped production sources under ggml/src/ggml-sycl/
(every .cpp .hpp .h .hh .inc .cc .cxx .ipp, including dpct/ and template-instances/;
not tests/, which is test code, and not docs/, which is markdown):
  * Every mention of direct_stage_weight / _expert / _expert_tensor, with or without the
    unified_cache_ prefix and however it is spelled around (a call, a space before the
    paren, a function or member pointer), is listed in CALLS, keyed by file, enclosing
    function and ordinal within that function. Definitions, declarations and the
    forwarding wrappers have their own rows. An unlisted mention, or a listed one that
    is gone, fails, so a new caller has to be classified here on purpose.
  * Each listed call passes the source expression its row names.
  * Each call whose source is a cache entry is pinned as one block (SITES: file, function,
    constant), and the functions of the cache-entry rows of CALLS are exactly the functions
    of those blocks, so a new cache-entry caller needs a handoff block and its pin. A block
    runs from the assignments that bind the names it uses through the retain: the handoff built
    over the handle the kernel reads, the stage call and its out-handle, the destination
    installed on the handoff, and the retain over that very stage result.
  * The handoff struct, the retain helper, get_cached_tensor_ptr,
    ggml_sycl_get_cached_tensor_ptr_for and the prefetcher's cancel_all, await_owned and
    gc_completed are pinned whole; so is the prefetcher's request block (stage call
    through the end of hint_locked). Every statement in expert-prefetch.cpp or
    expert-prefetch.hpp that removes from or replaces inflight_ (erase, clear, swap, extract,
    merge, assignment, std::move, std::exchange) is in RELEASES, apart from the forms LIMITS names.
  * In the dense preload, src_ptr is assigned only at its declaration and from `cached`,
    `cached` only from ggml_sycl_get_cached_tensor_ptr_for (whose only non-null return is
    get_cached_tensor_ptr's, pinned to return nullptr), and nothing takes their address;
    so src_ptr stays tensor->data.
  * The prefetch descriptor pairs src_ptr with the source owner, and hint_locked assigns
    info.src_ptr with = nowhere and names info.source_owner only where it moves it into the request.
  * The expert host fallback in unified_cache::direct_stage_expert copies a registered or
    unregistered source into an owned block, and refuses the stage, counted, when that copy is
    refused: no source is published in place, since an entry over the source would hold no owner
    of it. The copy reads the source only after the caller's ready events (deps). Its
    source handling is pinned whole, from the source's tier lookup through the
    location the publication uses; host_ptr is assigned only its null start and the copy's
    pointer anywhere in the function, nothing marks the entry non_owning_external_host, and
    the entry's direct_alloc_owner is assigned the copy's owner (host_alloc_owner) and, on the
    device path, its own direct_alloc_owner, nothing else. It is a fixed check, not a SITES
    row: SITES lists functions that build an owner handoff over a cache-entry source, and the
    fallback builds none, it copies.
  * Each pinned definition occurs exactly once (a wrapped signature or a forward
    declaration is fine), and no #define or #undef names a pinned identifier, so a second
    copy or a macro cannot hide the real one.

LIMITS.  Each is one sentence.
  * Control flow outside the pinned spans is not seen: which paths reach a pinned site
    needs a device test.
  * Names are bound only inside the pinned spans; an assignment outside them is not seen.
  * A #define of an unpinned name that a pinned span uses is not seen.
  * hint_locked's src_ptr is checked only for a plain = assignment; a write through
    std::exchange, a reference or an alias of the descriptor is not seen, and a
    reassignment of the whole descriptor moves pointer and owner together, which this
    contract does not cover.
  * A release spelled `std :: move` or `std :: exchange` (spaces inside the qualifier) is not seen.
  * A swap whose argument before inflight_ holds a call or a cast is not seen.
  * A call spelled by token pasting (`direct_stage_##kind`) cannot be seen.
  * A call on a line that also holds a raw string with a stray quote can be misread.
  * A digit separator beside quote-holding string literals is read as a quote by
    strip_comments in sycl_gate.py, which other contracts share.

`--self-test` builds mutants of the real sources in memory and requires each to fail at
its named checks (the separator case must still pass), and the unmutated sources to
pass. `--print-pins` prints every pinned text as it is now, for updating a pin.

GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE names a ggml-sycl.cpp to check instead of the
repository's, and GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_DIR a directory to read the backend
sources from (a mutated scratch copy). Each is printed whenever it is set.
"""
import collections
import functools
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

from sycl_gate import norm, strip_comments

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "tests/test-sycl-direct-stage-source-lease-source.py"
SOURCE_ENV = "GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_SOURCE"
DIR_ENV = "GGML_SYCL_DIRECT_STAGE_LEASE_BACKEND_DIR"
BACKEND_DIR = ROOT / "ggml/src/ggml-sycl"
SUFFIXES = (".cpp", ".hpp", ".h", ".hh", ".inc", ".cc", ".cxx", ".ipp")
UNREAD_DIRS = ("tests", "docs")
GS = "ggml-sycl.cpp"
UC = "unified-cache.cpp"
UH = "unified-cache.hpp"
PF = "expert-prefetch.cpp"
PH = "expert-prefetch.hpp"

# The six names of the direct-stage API: the member functions and the unified_cache_ free functions.
API_NAMES = ("direct_stage_weight", "direct_stage_expert", "direct_stage_expert_tensor",
             "unified_cache_direct_stage_weight", "unified_cache_direct_stage_expert",
             "unified_cache_direct_stage_expert_tensor")

CACHE = "cache entry, handoff required"
TEST_BYTES = "test fixture host bytes, no cache source"
TEST_PINNED = "test fixture pinned host expert allocation held by a local handle and waited, no cache source"
TEST_MAPPED = "test fixture file mapping held by the case's owner handle, fills waited, no cache source"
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

# (file, enclosing function, ordinal within it) -> (source class, source-argument expression).
# The dense preload rows pass src_ptr, which starts as tensor->data; the one branch that could
# replace it takes `cached`, whose only producer (ggml_sycl_get_cached_tensor_ptr_for, whose only
# non-null return is get_cached_tensor_ptr's) is pinned to return nullptr, so src_ptr stays
# tensor->data.
CALLS = {
    (GS, PLANNED, 1): (CACHE, "stage_src_ptr"),
    (GS, INIT, 1): (CACHE, "upload_src"),
    (GS, INIT, 2): (CACHE, "upload_src"),
    (GS, "stage_per_expert", 1): (TEST_BYTES, "bytes[i].data()"),
    (GS, "stage_bulk", 1): (TEST_BYTES, "source.data()"),
    (GS, "stage_layer_from_mapping", 1): (TEST_MAPPED, "base + mapped_offset(s, e)"),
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
    for _name in API_NAMES:
        CALLS[(_file, "definition " + _name, 1)] = (DEFINITION, None)

# A statement that removes from or replaces the prefetcher's inflight_ map.
RELEASE = (r"(?<!\w)inflight_\s*\.\s*(?:erase|clear|swap|extract|merge)\b|(?<!\w)inflight_\s*=(?!=)|"
           r"\.\s*swap\s*\(\s*(?:this\s*->\s*)?inflight_\b|"
           r"(?<![\w.])swap\s*\(\s*(?:this\s*->\s*)?inflight_\b|"
           r"(?<![\w.])swap\s*\([^;()]*,\s*(?:this\s*->\s*)?inflight_\b|"
           r"std::(?:move|exchange)\s*\(\s*(?:this\s*->\s*)?inflight_\b")
IDENT = re.compile(r"(?<![\w])(" + "|".join(sorted(API_NAMES, key=len, reverse=True)) + r")\b")
# A handoff declaration, whatever the variable is called and however the declarations are aligned.
HANDOFF_CTOR = r"ggml_sycl_direct_stage_owner_handoff\s+\w+\s*\("
HANDOFF_RE = re.compile(HANDOFF_CTOR)
# One pass over the code: string and character literals whole, numeric literals whole (so a digit
# separator is not read as a quote), braces, semicolons, the identifier, and the handoff constructor.
TOKEN = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|"
                   r"(?<![\w'])(?:0[xX][0-9a-fA-F']+|\d[\d']*)|[{};]|" + IDENT.pattern +
                   "|(" + HANDOFF_CTOR + ")|(" + RELEASE + ")")
LITERAL = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'")
SPLICE = re.compile(r"\\\r?\n")
CONTROL = re.compile(r"(?:if|for|while|switch|catch|do|try|else)\b")
TYPE_HEADER = re.compile(r"(?:namespace|extern|struct|class|enum|union)\b")

RETAIN_CALL = "ggml_sycl_retain_direct_stage_owners("
# Text of the pinned definitions' first lines, used to write the self-test mutants.
HANDOFF_STRUCT = "struct ggml_sycl_direct_stage_owner_handoff {"
HELPER = "static void ggml_sycl_retain_direct_stage_owners("
CACHED_PTR = "void * get_cached_tensor_ptr(const char * tensor_name, "
CACHED_FOR = "void * ggml_sycl_get_cached_tensor_ptr_for("
AWAIT = "ExpertPrefetcher::owned_result ExpertPrefetcher::await_owned("
CANCEL = "void ExpertPrefetcher::cancel_all() {"
GC = "void ExpertPrefetcher::gc_completed() {"
# (file, name, kind) of each pinned definition, found by name whatever the line wrapping.
D_STRUCT = (GS, "ggml_sycl_direct_stage_owner_handoff", "struct")
D_HELPER = (GS, "ggml_sycl_retain_direct_stage_owners", "function")
D_CACHED = (GS, "get_cached_tensor_ptr", "function")
D_CACHED_FOR = (GS, "ggml_sycl_get_cached_tensor_ptr_for", "function")
D_PRELOAD = (GS, "ggml_sycl_preload_model_weights", "function")
D_DESCRIPTOR = (GS, "moe_acquire_expert_stage_descriptor", "function")
D_HINT = (PF, "ExpertPrefetcher::hint_locked", "function")
D_AWAIT = (PF, "ExpertPrefetcher::await_owned", "function")
D_CANCEL = (PF, "ExpertPrefetcher::cancel_all", "function")
D_GC = (PF, "ExpertPrefetcher::gc_completed", "function")
D_STAGE_EXPERT = (UC, "unified_cache::direct_stage_expert", "function")
# Every statement in expert-prefetch.cpp or expert-prefetch.hpp that removes from or replaces inflight_,
# by enclosing function.
RELEASES = {
    (PF, "ExpertPrefetcher::~ExpertPrefetcher", 1): "late exit: the map is leaked on purpose, never released",
    (PF, "ExpertPrefetcher::await_owned", 1): "the request's wait failed",
    (PF, "ExpertPrefetcher::await_owned", 2): "the request is claimed after its wait",
    (PF, "ExpertPrefetcher::cancel_all", 1): "swapped out, released only after every wait",
    (PF, "ExpertPrefetcher::gc_completed", 1): "erased only once its event is complete",
}
# A #define or #undef of one of these would change what the pinned text means.
PINNED_NAMES = API_NAMES + ("ggml_sycl_direct_stage_owner_handoff",
                "ggml_sycl_retain_direct_stage_owners", "retain_handles_until_event_transactional",
                "get_cached_tensor_ptr", "ggml_sycl_get_cached_tensor_ptr_for", "ggml_sycl_preload_model_weights",
                "gc_completed", "hint_locked", "cancel_all", "await_owned", "set_destination",
                "moe_acquire_expert_stage_descriptor")
NAME_RE = re.compile(r"\b(?:" + "|".join(PINNED_NAMES) + r")\b")
DEFINE_RE = re.compile(r"(?m)^[ \t]*#[ \t]*(?:define|undef)[ \t]+(?:" + "|".join(PINNED_NAMES) + r")\b.*$")

# (file, function, ordinal of its handoff, start of the block: the assignment that binds the names it uses, pin).
# Each is a function that holds a cache entry's source lease through a handoff; CALLS rows of class CACHE name
# the same (file, function) pairs.
SITES = (
    (GS, PLANNED, 1, r"sycl::queue\s*\*\s*q\s*=\s*&cache->get_bcs_queue\(\);", "SITE_PLANNED_BLOCK"),
    (GS, INIT, 1, r"const\s+void\s*\*\s*upload_src\s*=\s*info\.data_ptr;", "SITE_INIT1_BLOCK"),
    (GS, INIT, 2, r"const\s+void\s*\*\s*upload_src\s*=\s*info\.data_ptr;", "SITE_INIT2_BLOCK"),
)

# Each pinned text is the comment-stripped, whitespace-normalised production code, as --print-pins prints it.
SITE_PLANNED_BLOCK = (
    "sycl::queue * q = &cache->get_bcs_queue(); ggml_sycl::mem_handle storage_handle; "
    "ggml_sycl::mem_handle source_layout_handle; const void * stage_src_ptr = source.ptr; size_t "
    "stage_src_size = meta->bytes; const void * stage_fill_ctx = fill_ctx; bool stage_from_soa = "
    "false; bool waited_source_ready = false; #if SYCL_XMX_MOE_AVAILABLE if (layout == "
    "GGML_LAYOUT_XMX_TILED || layout == GGML_LAYOUT_XMX_TILED_BUNDLE4) { auto * extra = "
    "static_cast<ggml_tensor_extra_gpu *>(src0->extra); if (extra) { const size_t soa_bytes = "
    "ggml_sycl_layout_bytes_for_dims(meta->type, meta->ne0, meta->ne1, GGML_LAYOUT_SOA, device); "
    "ggml_tensor_extra_gpu::resolved_moe_expert_storage_record logical{}; if (soa_bytes != 0 && "
    "extra->resolve_moe_storage_record(expert_id, GGML_LAYOUT_SOA, device, soa_bytes, &logical)) "
    "{ if (logical.has_ready_event) { try { logical.ready_event.wait_and_throw(); "
    "waited_source_ready = true; } catch (const sycl::exception & e) { "
    "GGML_LOG_WARN(\"[MOE-MATERIALIZE] SOA source wait failed for %s expert=%d device=%d: %s\\n\", "
    "src0 && src0->name ? src0->name : \"?\", expert_id, device, e.what()); } } "
    "source_layout_handle = std::move(logical.logical_handle); tiled_ctx.source_layout = "
    "GGML_LAYOUT_SOA; stage_src_ptr = logical.ptr; stage_src_size = soa_bytes; stage_fill_ctx = "
    "&tiled_ctx; stage_from_soa = true; } } } #endif ggml_sycl::scoped_planned_materialization "
    "planned_materialization(cache, \"MoE selected expert layout materialize\"); auto stage_once = "
    "[&]() { ggml_sycl_direct_stage_owner_handoff handoff(stage_from_soa ? source_layout_handle : "
    "source.handle); storage_handle = ggml_sycl::mem_handle{}; ggml_sycl::direct_stage_result "
    "result{}; try { result = cache->direct_stage_expert(key, stage_src_ptr, stage_src_size, "
    "dst_bytes, layout, fill_fn, stage_fill_ctx, q, &storage_handle); "
    "handoff.set_destination(storage_handle); } catch (...) { "
    "ggml_sycl_drain_direct_stage_queue(*q); throw; } "
    "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"
)

SITE_INIT1_BLOCK = (
    "const void * upload_src = info.data_ptr; ggml_sycl::mem_handle d2h_staging; if "
    "(src_on_device) { ggml_sycl::alloc_request req{}; req.queue = &q; req.device = "
    "ggml_sycl_get_device_id_from_queue(q); req.size = info.bytes; req.intent.role = "
    "ggml_sycl::alloc_role::STAGING; req.intent.category = "
    "ggml_sycl::runtime_category::HOST_COMPUTE; req.intent.constraints.must_host_pinned = true; "
    "req.intent.constraints.use_pinned_pool = true; d2h_staging = "
    "ggml_sycl::unified_allocate(req); auto staged_result = d2h_staging.resolve(req.device); if "
    "(!staged_result || staged_result.on_device || staged_result.ptr == nullptr) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] D2H staging alloc failed for L%d E%d (%zu bytes)\\n\", "
    "info.layer_id, info.expert_idx, info.bytes); continue; } const int source_device = "
    "ggml_sycl_device_owner_for_ptr(info.data_ptr, true); sycl::queue * source_queue = "
    "ggml_sycl_owner_queue_for_ptr(info.data_ptr, source_device, q); ggml_sycl::mem_handle "
    "src_handle = ggml_sycl::mem_handle::from_chunk_ptr(const_cast<void *>(info.data_ptr), "
    "source_device, GGML_LAYOUT_AOS, true); if (!d2h_staging.valid() || !src_handle.valid()) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] D2H staging mem_handle missing for L%d E%d\\n\", info.layer_id, "
    "info.expert_idx); continue; } ggml_sycl::mem_copy(d2h_staging, src_handle, info.bytes, "
    "*source_queue); upload_src = staged_result.ptr; } reorder_ctx = {}; reorder_ctx.type = "
    "info.tensor->type; reorder_ctx.ncols = ncols; reorder_ctx.nrows = nrows; reorder_ctx.matrix_rows = "
    "nrows; reorder_ctx.nbytes = info.bytes; reorder_ctx.dst_bytes = dst_bytes; reorder_ctx.layout = GGML_LAYOUT_SOA; "
    "reorder_ctx.src_is_device = false; reorder_ctx.device_id = budget.dev; "
    "GGML_SYCL_DEBUG(\"[MOE-PHASE2-PLAN] Uploading L%d E%d to GPU%d (planner-assigned)\\n\", "
    "info.layer_id, info.expert_idx, budget.dev); sycl::queue * phase2_bcs = "
    "&budget.cache->get_bcs_queue(); ggml_sycl_direct_stage_owner_handoff handoff(d2h_staging); "
    "ggml_sycl::mem_handle storage_handle; ggml_sycl::direct_stage_result stage_result{}; try { "
    "stage_result = budget.cache->direct_stage_expert(key, upload_src, info.bytes, dst_bytes, "
    "GGML_LAYOUT_SOA, ggml_sycl_fill_reordered_host, &reorder_ctx, phase2_bcs, &storage_handle); "
    "handoff.set_destination(storage_handle); } catch (const std::exception & e) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert EXCEPTION: %s\\n\", e.what()); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } catch (...) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert UNKNOWN EXCEPTION\\n\"); "
    "ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } "
    "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
)

SITE_INIT2_BLOCK = (
    "const void * upload_src = info.data_ptr; ggml_sycl::mem_handle d2h_staging; if "
    "(src_on_device) { ggml_sycl::alloc_request req{}; req.queue = &q; req.device = "
    "ggml_sycl_get_device_id_from_queue(q); req.size = info.bytes; req.intent.role = "
    "ggml_sycl::alloc_role::STAGING; req.intent.category = "
    "ggml_sycl::runtime_category::HOST_COMPUTE; req.intent.constraints.must_host_pinned = true; "
    "req.intent.constraints.use_pinned_pool = true; d2h_staging = "
    "ggml_sycl::unified_allocate(req); auto staged_result = d2h_staging.resolve(req.device); if "
    "(!staged_result || staged_result.on_device || staged_result.ptr == nullptr) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] D2H staging alloc failed for L%d E%d (%zu bytes)\\n\", "
    "info.layer_id, info.expert_idx, info.bytes); continue; } const int source_device = "
    "ggml_sycl_device_owner_for_ptr(info.data_ptr, true); sycl::queue * source_queue = "
    "ggml_sycl_owner_queue_for_ptr(info.data_ptr, source_device, q); ggml_sycl::mem_handle "
    "src_handle = ggml_sycl::mem_handle::from_chunk_ptr(const_cast<void *>(info.data_ptr), "
    "source_device, GGML_LAYOUT_AOS, true); if (!d2h_staging.valid() || !src_handle.valid()) { "
    "GGML_LOG_ERROR(\"[MOE-PHASE2] D2H staging mem_handle missing for L%d E%d\\n\", info.layer_id, "
    "info.expert_idx); continue; } ggml_sycl::mem_copy(d2h_staging, src_handle, info.bytes, "
    "*source_queue); upload_src = staged_result.ptr; } reorder_ctx = {}; reorder_ctx.type = "
    "info.tensor->type; reorder_ctx.ncols = ncols; reorder_ctx.nrows = nrows; reorder_ctx.matrix_rows = "
    "nrows; reorder_ctx.nbytes = info.bytes; reorder_ctx.dst_bytes = dst_bytes; reorder_ctx.layout = GGML_LAYOUT_SOA; "
    "reorder_ctx.src_is_device = false; reorder_ctx.device_id = budget.dev; sycl::queue * "
    "phase2_bcs = &budget.cache->get_bcs_queue(); ggml_sycl_direct_stage_owner_handoff "
    "handoff(d2h_staging); ggml_sycl::mem_handle storage_handle; ggml_sycl::direct_stage_result "
    "stage_result{}; try { stage_result = budget.cache->direct_stage_expert(key, upload_src, "
    "info.bytes, dst_bytes, GGML_LAYOUT_SOA, ggml_sycl_fill_reordered_host, &reorder_ctx, "
    "phase2_bcs, &storage_handle); handoff.set_destination(storage_handle); } catch (const "
    "std::exception & e) { GGML_LOG_ERROR(\"[MOE-PHASE2] direct_stage_expert EXCEPTION: %s\\n\", "
    "e.what()); ggml_sycl_drain_direct_stage_queue(*phase2_bcs); continue; } catch (...) { "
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

CACHED_PTR_BODY = (
    "{ if (found_in_inventory) { *found_in_inventory = false; } if (!tensor_name) { return "
    "nullptr; } { std::lock_guard lock(g_tensor_inventory_mutex); auto it = "
    "g_tensor_inventory_index.find(tensor_name); if (it == g_tensor_inventory_index.end()) { "
    "return nullptr; } if (found_in_inventory) { *found_in_inventory = true; } } if (tier_out) { "
    "*tier_out = ggml_sycl::memory_tier::UNRESOLVED; } return nullptr; }"
)

CACHED_FOR_BODY = (
    "{ if (alloc_out) { *alloc_out = sycl::usm::alloc::unknown; } if (found_in_inventory) { "
    "*found_in_inventory = false; } if (!tensor || tensor->name[0] == '\\0') { return nullptr; } "
    "if (g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1) { return nullptr; } "
    "ggml_sycl::memory_tier tier = ggml_sycl::memory_tier::UNRESOLVED; bool in_inventory = false; "
    "void * cached_ptr = get_cached_tensor_ptr(tensor->name, &tier, &in_inventory); if "
    "(found_in_inventory) { *found_in_inventory = in_inventory; } if (tier_out) { *tier_out = "
    "tier; } if (!cached_ptr) { return nullptr; } sycl::queue & q = "
    "ggml_sycl_get_device(device).default_queue(); sycl::usm::alloc alloc = "
    "ggml_sycl_get_alloc_type(cached_ptr); if (alloc_out) { *alloc_out = alloc; } auto * extra = "
    "static_cast<ggml_tensor_extra_gpu *>(tensor->extra); if (extra && !(g_sycl_tp_config.enabled "
    "&& g_sycl_tp_config.world_size > 1)) { if (!extra->data_handle[device].is_weight()) { if "
    "(tier == ggml_sycl::memory_tier::VRAM && alloc == sycl::usm::alloc::device) { "
    "extra->set_data_device(device, cached_ptr); } else { extra->set_data_device(device, "
    "nullptr); } } if (extra->layout.mode == GGML_LAYOUT_AOS) { extra->layout.data_ptr = "
    "cached_ptr; extra->layout.size = ggml_nbytes(tensor); extra->layout.device_id = (alloc == "
    "sycl::usm::alloc::device) ? device : -1; } } return cached_ptr; }"
)

PRELOAD_SRC_ASSIGNMENTS = (
    "src_ptr = tensor->data; | src_ptr = cached;"
)

PRELOAD_CACHED_ASSIGNMENTS = (
    "cached = ggml_sycl_get_cached_tensor_ptr_for(tensor, device, &tier, nullptr, &src_alloc);"
)

DESCRIPTOR_SRC_ASSIGNMENTS = (
    "out.src_ptr = source.ptr;"
)

DESCRIPTOR_OWNER_ASSIGNMENTS = (
    "out.source_owner = std::move(source.handle);"
)

HINT_SOURCE_PTR_ASSIGNMENTS = (
    ""
)

HINT_SOURCE_OWNER_MENTIONS = (
    "req.source_owner = std::move(info.source_owner);"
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
    "catch (...) {} return false; } GGML_SYCL_DEBUG(\"[PREFETCH] hint L%d E%d: async DMA "
    "submitted, dev=%d ptr=%p\\n\", layer_idx, expert_idx, device_id_, sr.ptr); return true; }"
)

CANCEL_ALL_BODY = (
    "{ decltype(inflight_) cancelled; std::shared_ptr<sycl::queue> queue; { "
    "std::lock_guard<std::mutex> lock(mutex_); cancelled.swap(inflight_); queue = dma_queue_; } "
    "for (auto & [key, req] : cancelled) { try { req.event.wait_and_throw(); } catch (...) { } } "
    "if (queue) { try { queue->wait_and_throw(); } catch (...) { } } }"
)

AWAIT_OWNED_BODY = (
    "{ owned_result result{}; if (!is_initialized()) { return result; } expert_stage_descriptor "
    "descriptor; const bool have_descriptor = moe_acquire_expert_stage_descriptor(layer_idx, "
    "expert_idx, device_id_, descriptor); expert_prefetch_cache_key key{}; if (have_descriptor) { "
    "key = { descriptor.cache_key, descriptor.layout }; } sycl::event ev_copy; { "
    "std::lock_guard<std::mutex> lock(mutex_); if (!have_descriptor) { auto match = "
    "inflight_.end(); for (auto it = inflight_.begin(); it != inflight_.end(); ++it) { if "
    "(it->second.layer_id == layer_idx && it->second.expert_id == expert_idx) { if (match != "
    "inflight_.end()) { return result; } match = it; } } if (match == inflight_.end()) { return "
    "result; } key = match->first; } auto it = inflight_.find(key); if (it == inflight_.end()) { "
    "if (!have_descriptor) { return result; } unified_cache * cache = "
    "get_existing_unified_cache_for_device(device_id_); if (!cache) { return result; } "
    "expert_resolve_request req{}; req.key = descriptor.cache_key; req.requested_layout = "
    "descriptor.layout; req.layer_id = descriptor.layer_id; req.expert_id = descriptor.expert_id; "
    "req.current_device = device_id_; req.device_policy = "
    "expert_resolve_device_policy::CURRENT_ONLY; req.allow_host = false; auto cached = "
    "cache->resolve_expert(req); if (!cached || !cached.lifetime || !cached.lifetime->valid()) { "
    "return result; } try { if (cached.has_ready_event) { cached.ready_event.wait_and_throw(); } "
    "} catch (...) { return result; } result.ptr = cached.ptr; result.owner = "
    "std::move(*cached.lifetime); result.ready = cached.has_ready_event ? cached.ready_event : "
    "sycl::event{}; return result; } ev_copy = it->second.event; } try { "
    "ev_copy.wait_and_throw(); } catch (const sycl::exception & e) { GGML_LOG_WARN(\"[SYCL] "
    "Prefetch await failed for L%d E%d: %s\\n\", layer_idx, expert_idx, e.what()); "
    "std::lock_guard<std::mutex> lock(mutex_); inflight_.erase(key); return result; } "
    "std::lock_guard<std::mutex> lock(mutex_); auto it = inflight_.find(key); if (it == "
    "inflight_.end() || !it->second.destination_owner.valid()) { return result; } "
    "completed_count_++; result.ptr = it->second.device_ptr; result.owner = "
    "std::move(it->second.destination_owner); result.ready = it->second.event; "
    "inflight_.erase(it); return result; }"
)

GC_COMPLETED_BODY = (
    "{ auto it = inflight_.begin(); while (it != inflight_.end()) { bool complete = false; try { "
    "complete = it->second.event.get_info<sycl::info::event::command_execution_status>() == "
    "sycl::info::event_command_status::complete; } catch (...) { ++it; continue; } if (!complete) "
    "{ ++it; continue; } try { it->second.event.wait_and_throw(); ++completed_count_; } catch "
    "(...) { } it = inflight_.erase(it); } }"
)


HOST_FALLBACK_BLOCK = (
    "const host_registration_view src_view = host_registration_tier(src_ptr, src_size, "
    "cache_device); const alloc_tier src_tier = src_view.tier; if (src_tier != "
    "alloc_tier::UNREGISTERED && host_registration_refuses(\"direct_stage_expert\", src_ptr, "
    "src_size, src_view)) { return result; } void * host_ptr = nullptr; mem_handle "
    "host_alloc_owner; alloc_request host_req{}; host_req.queue = queue; host_req.device = "
    "cache_device; host_req.size = src_size; host_req.alignment = 256; host_req.intent.role = "
    "alloc_role::WEIGHT; host_req.intent.category = runtime_category::EXPERT_CACHE; "
    "host_req.intent.cohort_id = \"direct_stage_expert_host\"; "
    "host_req.intent.constraints.must_host_pinned = true; "
    "host_req.intent.constraints.use_pinned_pool = true; allocation_result host_allocation = "
    "unified_allocate_owner(host_req); if (host_allocation) { mem_handle candidate = "
    "mem_handle::from_owned_alloc(std::move(host_allocation.owner), GGML_LAYOUT_AOS); const auto "
    "resolved = candidate.resolve(); if (resolved.ptr && !resolved.on_device) { host_alloc_owner "
    "= std::move(candidate); host_ptr = resolved.ptr; mem_handle src_handle = "
    "make_copy_handle_for_raw_ptr(const_cast<void *>(src_ptr), GGML_LAYOUT_AOS, cache_device, "
    "src_size); mem_copy(host_alloc_owner, src_handle, src_size, *queue, deps); } } if "
    "(!host_ptr) { if (host_registration_refuses(\"direct_stage_expert\", src_ptr, src_size, "
    "src_view)) { return result; } g_direct_stage_in_place_refusals.fetch_add(1, "
    "std::memory_order_relaxed); GGML_LOG_WARN(\"[DIRECT-STAGE] direct_stage_expert refused: "
    "source tier %s cannot be published in place: its pinned copy was refused and an entry over "
    "the source would not own its block; ptr=%p size=%zu\\n\", alloc_tier_name(src_tier), src_ptr, "
    "src_size); return result; } const cache_location loc = cache_location::HOST_PINNED;"
)

HOST_FALLBACK_HOST_PTR_ASSIGNMENTS = (
    "host_ptr = nullptr; | host_ptr = resolved.ptr;"
)

HOST_FALLBACK_NON_OWNING_ASSIGNMENTS = (
    ""
)

HOST_FALLBACK_OWNER_ASSIGNMENTS = (
    "entry.direct_alloc_owner = host_alloc_owner; | entry.direct_alloc_owner = "
    "direct_alloc_owner;"
)

# The two ends of the expert host fallback's source handling inside direct_stage_expert, as norm() spells them.
HOST_FALLBACK_START = "const host_registration_view src_view = host_registration_tier("
HOST_FALLBACK_END = "const cache_location loc = cache_location::HOST_PINNED;"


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
        name = re.search(r"([A-Za-z_~][\w:~]*)\s*$", header[:start])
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


RELEVANT = {}  # (length, hash) of a file's text -> whether it is relevant; the key keeps no text alive


def relevant(raw: str) -> bool:
    """Whether this file's text names anything the contract pins; the rest of the files need no analysis."""
    key = (len(raw), hash(raw))
    if key not in RELEVANT:
        spliced = SPLICE.sub("", raw)
        RELEVANT[key] = bool(IDENT.search(spliced) or NAME_RE.search(spliced) or "inflight_" in spliced)
    return RELEVANT[key]


Analysis = collections.namedtuple("Analysis", "text found handoffs releases memo")


# Room for every relevant backend file (16 now) and a few mutated copies, which the least recently used leave first.
@functools.lru_cache(maxsize=20)
def analyse(raw: str) -> Analysis:
    """One source file, with a line splice removed first so an identifier split by one is still seen:
    text      the comment-stripped text;
    found     [(offset, enclosing function, ordinal, identifier)] of each direct-stage mention;
    handoffs  {(function, ordinal): offset} of each owner handoff declaration;
    releases  [(offset, enclosing function, ordinal)] of each statement that releases inflight_;
    memo      what the lookups below have already worked out for this file. It lives and dies with the analysis,
    so the few analyses the cache holds are all it keeps."""
    text = strip_comments(SPLICE.sub("", raw))
    found, handoffs, releases, stack, seen, last = [], {}, [], [], {}, 0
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
        elif m.group(3):
            fn = enclosing_function(stack)
            seen[("release", fn)] = seen.get(("release", fn), 0) + 1
            releases.append((m.start(), fn, seen[("release", fn)]))
    return Analysis(text, found, handoffs, releases, {})


def empty_strings(text: str) -> str:
    """`text` with the inside of every string literal removed, so a name in a message is not read as code."""
    return LITERAL.sub(lambda lit: '""' if lit.group(0)[0] == '"' else lit.group(0), text)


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


def match_close(text: str, open_at: int) -> int:
    """The offset of the bracket that closes the one at `open_at`, string and character literals skipped; -1 if none."""
    opening = text[open_at]
    closing = {"(": ")", "{": "}"}[opening]
    depth, at = 0, open_at
    while at < len(text):
        ch = text[at]
        if ch in "\"'":
            end = at + 1
            while end < len(text) and text[end] != ch:
                end += 2 if text[end] == "\\" else 1
            at = end + 1
            continue
        depth += ch == opening
        depth -= ch == closing
        if depth == 0:
            return at
        at += 1
    return -1


def definitions(analysis: Analysis, name: str, kind: str) -> list:
    """Offsets of the `{` that opens each definition of `name` (a struct, or a function whose parameter list is
    followed by qualifiers and `{`), however the signature is wrapped. Calls and forward declarations are not
    definitions."""
    key = ("definitions", name, kind)
    if key not in analysis.memo:
        analysis.memo[key] = find_definitions(analysis.text, name, kind)
    return analysis.memo[key]


def find_definitions(text: str, name: str, kind: str) -> list:
    if kind == "struct":
        return [m.end() - 1 for m in re.finditer(r"\bstruct\s+%s\s*\{" % re.escape(name), text)]
    found = []
    for m in re.finditer(r"(?<![\w:~>.])%s\s*\(" % re.escape(name), text):
        close = match_close(text, m.end() - 1)
        if close >= 0:
            after = re.compile(r"[\s\w:<>*&,\[\]-]*").match(text, close + 1).end()
            if after < len(text) and text[after] == "{":
                found.append(after)
    return found


def analysis_of(files: dict, name: str) -> Analysis:
    """The analysis of one backend source file, which must be there."""
    assert name in files, ("%s is missing from the backend sources (a renamed or moved file: update the contract's "
                           "file names)" % name)
    return analyse(files[name])


def definition(files: dict, where: tuple):
    """(analysis of the file, offset of the `{` of the one definition), after requiring there be exactly one."""
    name, what, kind = where
    analysis = analysis_of(files, name)
    opens = definitions(analysis, what, kind)
    assert opens, ("%s is not defined in %s: it was renamed or its signature changed, so update its D_* entry "
                   "(and the pins that read it)" % (what, name))
    assert len(opens) == 1, ("%s is defined %d times in %s, not once: a second copy or a split definition hides the "
                             "pinned one" % (what, len(opens), name))
    return analysis, opens[0]


def normalised_span(analysis: Analysis, open_at: int) -> str:
    key = ("span", open_at)
    if key not in analysis.memo:
        analysis.memo[key] = span_text(analysis.text, open_at)
    return analysis.memo[key]


def span_text(text: str, open_at: int) -> str:
    close = match_close(text, open_at)
    assert close >= 0, "no closing brace for the definition at offset %d" % open_at
    return norm(text[open_at:close + 1])


def whole_body(files: dict, where: tuple) -> str:
    analysis, open_at = definition(files, where)
    return normalised_span(analysis, open_at)


def site_block(files: dict, where: tuple) -> str:
    name, fn, ordinal, start_re, _ = where
    analysis = analysis_of(files, name)
    text, handoffs = analysis.text, analysis.handoffs
    assert (fn, ordinal) in handoffs, "no owner handoff in %s #%d of %s" % (fn, ordinal, name)
    at = handoffs[(fn, ordinal)]
    starts = [m.start() for m in re.finditer(start_re, text) if m.start() < at]
    assert starts, "the assignment that starts this block (%s) is gone" % start_re
    window = norm(text[starts[-1]:at + 8000])
    ctor = HANDOFF_RE.search(window)
    cut = window.find(RETAIN_CALL, ctor.start() if ctor else 0)
    assert ctor and cut >= 0, "no retain follows the handoff"
    return window[:window.index(";", cut) + 1]


def assignments(text: str, variable: str) -> str:
    spelled = r"\s*\.\s*".join(re.escape(part) for part in variable.split("."))
    found = re.findall(r"(?<![\w.>])%s\s*=(?!=)[^;]*;" % spelled, empty_strings(text))
    return " | ".join(found)


def mentions_of(text_files: dict, where: tuple, name: str) -> str:
    """Every statement of the function that names `name` at all (a read, a move, an assignment)."""
    body = empty_strings(whole_body(text_files, where))
    pattern = r"[^;{}]*(?<![\w.>])%s\b[^;]*;" % r"\s*\.\s*".join(re.escape(part) for part in name.split("."))
    return " | ".join(norm(m.group(0)).strip() for m in re.finditer(pattern, body))


def request_block(files: dict) -> str:
    analysis, open_at = definition(files, D_HINT)
    text, found = analysis.text, analysis.found
    start, end = text.rfind(D_HINT[1].split("::")[1], 0, open_at), match_close(text, open_at) + 1
    mention = [at for at, fn, n, _ in found if (fn, n) == (D_HINT[1], 1)]
    assert mention, "hint_locked no longer has the stage call"
    starts = [m.start() for m in re.finditer(r"direct_stage_result\s+sr;", text) if start < m.start() < mention[0]]
    assert starts and mention[0] < end, "the stage call is not in hint_locked after its result declaration"
    return norm(text[starts[-1]:end])


def assigned(files: dict, where: tuple, variable: str) -> str:
    return assignments(whole_body(files, where), variable)


def host_fallback_block(files: dict) -> str:
    """direct_stage_expert's host fallback, from the source's tier lookup through the location it publishes."""
    body = whole_body(files, D_STAGE_EXPERT)
    start = body.find(HOST_FALLBACK_START)
    assert start >= 0, "direct_stage_expert no longer looks up its source's tier: %r is gone" % HOST_FALLBACK_START
    end = body.find(HOST_FALLBACK_END, start)
    assert end >= 0, ("direct_stage_expert's host fallback no longer publishes HOST_PINNED alone: %r is gone"
                      % HOST_FALLBACK_END)
    return body[start:end + len(HOST_FALLBACK_END)]


# constant -> how to read the pinned text out of the sources now
EXTRACTORS = {
    **{site[4]: (lambda f, site=site: site_block(f, site)) for site in SITES},
    "HANDOFF_STRUCT_BODY": lambda f: whole_body(f, D_STRUCT),
    "RETAIN_HELPER_BODY": lambda f: whole_body(f, D_HELPER),
    "CACHED_PTR_BODY": lambda f: whole_body(f, D_CACHED),
    "CACHED_FOR_BODY": lambda f: whole_body(f, D_CACHED_FOR),
    "PRELOAD_SRC_ASSIGNMENTS": lambda f: assigned(f, D_PRELOAD, "src_ptr"),
    "PRELOAD_CACHED_ASSIGNMENTS": lambda f: assigned(f, D_PRELOAD, "cached"),
    "DESCRIPTOR_SRC_ASSIGNMENTS": lambda f: assigned(f, D_DESCRIPTOR, "out.src_ptr"),
    "DESCRIPTOR_OWNER_ASSIGNMENTS": lambda f: assigned(f, D_DESCRIPTOR, "out.source_owner"),
    "HINT_SOURCE_PTR_ASSIGNMENTS": lambda f: assigned(f, D_HINT, "info.src_ptr"),
    "HINT_SOURCE_OWNER_MENTIONS": lambda f: mentions_of(f, D_HINT, "info.source_owner"),
    "PREFETCH_REQUEST_BLOCK": request_block,
    "CANCEL_ALL_BODY": lambda f: whole_body(f, D_CANCEL),
    "AWAIT_OWNED_BODY": lambda f: whole_body(f, D_AWAIT),
    "GC_COMPLETED_BODY": lambda f: whole_body(f, D_GC),
    "HOST_FALLBACK_BLOCK": host_fallback_block,
    "HOST_FALLBACK_HOST_PTR_ASSIGNMENTS": lambda f: assigned(f, D_STAGE_EXPERT, "host_ptr"),
    "HOST_FALLBACK_NON_OWNING_ASSIGNMENTS": lambda f: assigned(f, D_STAGE_EXPERT, "entry.non_owning_external_host"),
    "HOST_FALLBACK_OWNER_ASSIGNMENTS": lambda f: assigned(f, D_STAGE_EXPERT, "entry.direct_alloc_owner"),
}


def mismatch(constant: str, got: str) -> str:
    wants = globals()[constant]
    at = next((i for i, (a, b) in enumerate(zip(got, wants)) if a != b), min(len(got), len(wants)))
    tail = ("If the change keeps the lease, update %s (`python3 %s --print-pins` prints the current text); "
            "if not, the change drops it." % (constant, SCRIPT))
    if constant == "HINT_SOURCE_OWNER_MENTIONS":
        tail = ("A read of the owner (a log, a validity test) is allowed: add the statement to %s "
                "(`python3 %s --print-pins` prints the current text). A move, copy, reset or swap of it "
                "before the request block drops or splits the lease." % (constant, SCRIPT))
    return "%s differs at index %d:\n  now   ...%s...\n  wants ...%s...\n%s" % (
        constant, at, got[max(0, at - 40):at + 40], wants[max(0, at - 40):at + 40], tail)


def pinned(files: dict, *constants: str):
    for constant in constants:
        got = EXTRACTORS[constant](files)
        assert got == globals()[constant], mismatch(constant, got)


def site_check_name(fn: str, ordinal: int) -> str:
    return "handoff in %s #%d is pinned from the assignments that bind it to its retain" % (fn, ordinal)


TABLE = "every direct-stage mention is in the source-class table"
SOURCES = "every direct-stage call passes the source expression its row names"
SITES_CHECK = "the functions that build a source handoff are the ones the SITES table lists"
CACHE_ROWS = "every cache-entry row of CALLS has a pinned handoff block, and every block has a cache-entry row"
STRUCT = "the handoff struct is pinned whole"
HELPER_CHECK = "the retain helper is pinned whole"
CACHED_CHECK = "get_cached_tensor_ptr and ggml_sycl_get_cached_tensor_ptr_for are pinned whole"
PRELOAD_CHECK = ("the dense preload takes cached only from ggml_sycl_get_cached_tensor_ptr_for and src_ptr only from "
                 "tensor->data or cached, and nothing takes their address")
DESCRIPTOR_CHECK = ("the prefetch descriptor pairs src_ptr with its owner and hint_locked assigns no src_ptr "
                    "with = and names the owner only to move it into the request")
RELEASES_CHECK = "every statement that removes from or replaces inflight_ is in the release table"
REQUEST = "the prefetch request block is pinned from the stage call to the end of hint_locked"
CANCEL_CHECK = "cancel_all is pinned whole"
AWAIT_CHECK = "await_owned is pinned whole"
GC_CHECK = "gc_completed is pinned whole"
DEFINES = "no #define or #undef names a pinned identifier"
HOST_FALLBACK_CHECK = ("the expert host fallback copies a registered or unregistered source into an owned block, "
                       "behind the source's ready events, and refuses the stage when the copy is refused: no source "
                       "is published in place")
FIXED_CHECKS = (TABLE, SOURCES, SITES_CHECK, CACHE_ROWS, STRUCT, HELPER_CHECK, CACHED_CHECK, PRELOAD_CHECK,
                DESCRIPTOR_CHECK, REQUEST, CANCEL_CHECK, AWAIT_CHECK, GC_CHECK, RELEASES_CHECK, DEFINES,
                HOST_FALLBACK_CHECK)
BLOCK_PLANNED = site_check_name(PLANNED, 1)
BLOCK_INIT1 = site_check_name(INIT, 1)
BLOCK_INIT2 = site_check_name(INIT, 2)
CHECK_COUNT = len(FIXED_CHECKS) + len(SITES)


def evaluate(files: dict, calls: dict = None) -> list:
    """[(check name, failure text or None)] for these raw sources, a {path under the backend directory: text},
    against the CALLS table (or the one given, for a self-test case that edits it)."""
    calls = CALLS if calls is None else calls
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, None))
        except AssertionError as error:
            results.append((name, str(error) or "assertion failed"))
        except (AttributeError, ValueError, IndexError, KeyError) as error:
            results.append((name, "the check could not read the source: %s: %s" % (type(error).__name__, error)))

    analysed = {name: analyse(raw) for name, raw in files.items() if relevant(raw)}
    mentions = {(name, fn, n): (analysis.text, at, ident)
                for name, analysis in analysed.items() for at, fn, n, ident in analysis.found}

    def table():
        for file in sorted({key[0] for key in calls}):
            analysis_of(files, file)
        extra, gone = sorted(set(mentions) - set(calls)), sorted(set(calls) - set(mentions))
        assert not extra and not gone, (
            "unlisted direct-stage mentions %s: add a CALLS row for each (its source class and the source "
            "expression it passes; a cache-entry source also needs a SITES block and its pin); listed mentions "
            "that are gone %s: delete their rows" % (extra, gone))

    def sources():
        wrong = []
        for key, (cls, expected) in sorted(calls.items()):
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

    def sites():
        for file in sorted({site[0] for site in SITES}):
            analysis_of(files, file)
        found = {(name, fn, n) for name, analysis in analysed.items() for fn, n in analysis.handoffs}
        wanted = {(file, fn, n) for file, fn, n, _, _ in SITES}
        assert found == wanted, (
            "handoffs are built in %s but SITES lists %s: pin each new block in SITES (its start assignment and a "
            "constant), or remove the handoff" % (sorted(found), sorted(wanted)))

    def cache_rows():
        rows = collections.Counter((file, fn) for (file, fn, _), (cls, _) in calls.items() if cls == CACHE)
        blocks = collections.Counter((file, fn) for file, fn, _, _, _ in SITES)
        differ = sorted(key for key in set(rows) | set(blocks) if rows[key] != blocks[key])
        assert not differ, (
            "per function, the cache-entry rows of CALLS and the handoff blocks of SITES differ: %s. For a "
            "function with more rows, add a handoff block, its SITES entry and its pin; for one with more blocks, "
            "add the cache-entry row or remove the block" % "; ".join(
                "%s %s has %d rows and %d blocks" % (key[0], key[1], rows[key], blocks[key]) for key in differ))

    def preload():
        pinned(files, "PRELOAD_SRC_ASSIGNMENTS", "PRELOAD_CACHED_ASSIGNMENTS")
        taken = re.findall(r"(?<!&)&(?!&)\s*(?:src_ptr|cached)\b", empty_strings(whole_body(files, D_PRELOAD)))
        assert not taken, "the dense preload takes the address of src_ptr or cached (%d times)" % len(taken)

    def releases():
        for file in sorted({key[0] for key in RELEASES}):
            analysis_of(files, file)
        found = {(name, fn, n) for name, analysis in analysed.items() if name in (PF, PH)
                 for _, fn, n in analysis.releases}
        extra, gone = sorted(found - set(RELEASES)), sorted(set(RELEASES) - found)
        assert not extra and not gone, (
            "unlisted inflight_ releases %s: add a RELEASES row for each, saying why the release waits for the "
            "request's event; listed releases that are gone %s: delete their rows" % (extra, gone))

    def defines():
        hits = [(name, line.strip()) for name, analysis in analysed.items()
                for line in DEFINE_RE.findall(analysis.text)]
        assert not hits, "pinned identifiers are redefined: %s" % hits

    check(TABLE, table)
    check(SOURCES, sources)
    check(SITES_CHECK, sites)
    check(CACHE_ROWS, cache_rows)
    for (_, fn, ordinal, _, constant) in SITES:
        check(site_check_name(fn, ordinal), lambda constant=constant: pinned(files, constant))
    check(STRUCT, lambda: pinned(files, "HANDOFF_STRUCT_BODY"))
    check(HELPER_CHECK, lambda: pinned(files, "RETAIN_HELPER_BODY"))
    check(CACHED_CHECK, lambda: pinned(files, "CACHED_PTR_BODY", "CACHED_FOR_BODY"))
    check(PRELOAD_CHECK, preload)
    check(DESCRIPTOR_CHECK, lambda: pinned(files, "DESCRIPTOR_SRC_ASSIGNMENTS", "DESCRIPTOR_OWNER_ASSIGNMENTS",
                                           "HINT_SOURCE_PTR_ASSIGNMENTS", "HINT_SOURCE_OWNER_MENTIONS"))
    check(REQUEST, lambda: pinned(files, "PREFETCH_REQUEST_BLOCK"))
    check(CANCEL_CHECK, lambda: pinned(files, "CANCEL_ALL_BODY"))
    check(AWAIT_CHECK, lambda: pinned(files, "AWAIT_OWNED_BODY"))
    check(GC_CHECK, lambda: pinned(files, "GC_COMPLETED_BODY"))
    check(RELEASES_CHECK, releases)
    check(DEFINES, defines)
    check(HOST_FALLBACK_CHECK, lambda: pinned(files, "HOST_FALLBACK_BLOCK", "HOST_FALLBACK_HOST_PTR_ASSIGNMENTS",
                                              "HOST_FALLBACK_NON_OWNING_ASSIGNMENTS",
                                              "HOST_FALLBACK_OWNER_ASSIGNMENTS"))
    assert len(results) == CHECK_COUNT
    return results


def literal(name: str, text: str) -> str:
    """`name = ( "..." ... )` for a pinned text, wrapped the way the constants below are written."""
    lines = textwrap.wrap(text, 92, break_long_words=False, break_on_hyphens=False) or [""]
    pieces = ["    " + json.dumps(line + (" " if at < len(lines) - 1 else "")) for at, line in enumerate(lines)]
    assert "".join(json.loads(piece) for piece in pieces) == text
    return "%s = (\n%s\n)" % (name, "\n".join(pieces))


def print_pins(files: dict) -> None:
    for constant, extract in EXTRACTORS.items():
        try:
            print(literal(constant, extract(files)) + "\n")
        except (AssertionError, KeyError, ValueError, IndexError, AttributeError) as error:
            print("# %s cannot be read from the sources: %s\n" % (constant, error))


def load_backend() -> dict:
    """{path relative to the backend directory: text} of every production source file under it (not tests/, docs/)."""
    directory = Path(os.environ.get(DIR_ENV) or BACKEND_DIR)
    if not directory.is_dir():
        sys.exit("%s is not a directory: set %s to a backend source directory, or unset it" % (directory, DIR_ENV))
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.suffix in SUFFIXES and path.is_file() and relative.parts[0] not in UNREAD_DIRS:
            files[relative.as_posix()] = path.read_text(encoding="utf-8", errors="replace")
    if os.environ.get(SOURCE_ENV):
        try:
            files[GS] = Path(os.environ[SOURCE_ENV]).read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            sys.exit("%s names a file that cannot be read (%s): fix the path or unset it" % (SOURCE_ENV, error))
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


def duplicate(signature: str, form: str):
    """The definition that starts at `signature` written twice, so the pinned one is not the first."""
    def edit(text):
        start = text.find(signature)
        assert start >= 0, "stale mutant: %r is gone" % signature
        brace = start + len(signature) - 1 if signature.endswith("{") else text.index("{", start + len(signature))
        depth, end = 0, brace
        while True:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
            if depth == 0:
                break
        copy = text[start:end]
        doubled = {"if0": "#if 0\n%s\n#else\n%s\n#endif\n", "plain": "%s\n%s\n"}[form] % (copy, copy)
        return text[:start] + doubled + text[end:]
    return edit


RETAIN_1 = "ggml_sycl_retain_direct_stage_owners(handoff, result, *q);"
STAGE_RETAIN = "ggml_sycl_retain_direct_stage_owners(handoff, stage_result, *phase2_bcs);"
PLANNED_CTOR = "handoff(stage_from_soa ? source_layout_handle : source.handle)"
PLANNED_SCOPE = ("ggml_sycl::scoped_planned_materialization planned_materialization("
                 'cache, "MoE selected expert layout materialize");')
OWNER_LINE = "req.source_owner      = std::move(info.source_owner);"
INIT_CTOR = "ggml_sycl_direct_stage_owner_handoff handoff(d2h_staging);"
UPLOAD_DONE = "                        upload_src = staged_result.ptr;\n                    }"
CALL_NEW = "cache->direct_stage_expert (key, ptr, 1, 1, GGML_LAYOUT_AOS, nullptr, nullptr, q, &h);"
INJECTED_CALL = "cache->direct_stage_expert(key, ptr, 1, 1, GGML_LAYOUT_AOS, 0, 0, q, &h);"
HINT_END = "    return true;\n}\n\nvoid ExpertPrefetcher::hint_batch("
GC_GUARD = "        if (!complete) {\n            ++it;\n            continue;\n        }"
PRELOAD_CACHED = "src_ptr = cached;"
CACHED_RETURN = "    return nullptr;\n}"
DEBRIS = "int sep_probe = 1'000; "
STAGE_EXPERT = "direct_stage_result unified_cache::direct_stage_expert(ggml_sycl_cache_id"
HOST_REQUEST = "        alloc_request host_req{};"
IN_PLACE_COUNT = "            g_direct_stage_in_place_refusals.fetch_add(1, std::memory_order_relaxed);\n"
OWNER_FIELD = "            entry.direct_alloc_owner = host_alloc_owner;"
HOST_COPY = "                mem_copy(host_alloc_owner, src_handle, src_size, *queue, deps);"


def with_decoy(edit):
    """`edit`, plus the pinned request block's text in a string literal at the start of the file."""
    return lambda t: 'static const char * decoy = "%s";\n' % globals()["PREFETCH_REQUEST_BLOCK"] + edit(t)


# name, file, edit, the exact set of checks that must fail (empty: the edit must still pass), and optionally a
# fifth element: a function that edits a copy of CALLS, for a case that changes the table and not the source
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
    ("SOA source handle emptied", GS,
     lambda t: replace_nth(t, "source_layout_handle    = std::move(logical.logical_handle);",
                           "source_layout_handle    = ggml_sycl::mem_handle{};"), {BLOCK_PLANNED}),
    ("AOS source handle reset before the scope", GS,
     lambda t: replace_nth(t, PLANNED_SCOPE, "source.handle = {};\n" + PLANNED_SCOPE), {BLOCK_PLANNED}),
    ("stage source reassigned before the scope", GS,
     lambda t: replace_nth(t, PLANNED_SCOPE, "stage_src_ptr = other_ptr;\n" + PLANNED_SCOPE), {BLOCK_PLANNED}),
    ("d2h staging handle reset after the copy", GS,
     lambda t: replace_nth(t, UPLOAD_DONE, UPLOAD_DONE + "\n d2h_staging = ggml_sycl::mem_handle{};"), {BLOCK_INIT1}),
    ("upload source reassigned before the second handoff", GS,
     lambda t: replace_nth(t, INIT_CTOR, "upload_src = other_src; " + INIT_CTOR, 2), {BLOCK_INIT2}),
    ("d2h staging replaced before the second handoff", GS,
     lambda t: replace_nth(t, INIT_CTOR, "d2h_staging = std::move(other_handle); " + INIT_CTOR, 2), {BLOCK_INIT2}),
    ("dense preload reassigns src_ptr", GS,
     lambda t: replace_nth(t, PRELOAD_CACHED, PRELOAD_CACHED + " src_ptr = other_entry.resolve(device).ptr;"),
     {PRELOAD_CHECK}),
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
    ("helper defined away by a macro", GS,
     lambda t: t + "\n#define ggml_sycl_retain_direct_stage_owners other_retain\n", {DEFINES}),
    ("helper written twice under #if 0", GS, duplicate(HELPER, "if0"), {HELPER_CHECK}),
    ("helper written twice", GS, duplicate(HELPER, "plain"), {HELPER_CHECK}),
    ("handoff struct written twice under #if 0", GS, duplicate(HANDOFF_STRUCT, "if0"), {STRUCT}),
    ("handoff struct written twice", GS, duplicate(HANDOFF_STRUCT, "plain"), {STRUCT}),
    ("get_cached_tensor_ptr written twice", GS, duplicate(CACHED_PTR, "plain"), {CACHED_CHECK}),
    ("gc_completed written twice under #if 0", PF, duplicate(GC, "if0"), {GC_CHECK, RELEASES_CHECK}),
    ("dense preload reads another cache entry", GS,
     lambda t: replace_nth(t, "unified_cache_direct_stage_weight(device, cache_key, src_ptr,",
                           "unified_cache_direct_stage_weight(device, cache_key, other_entry.resolve(device).ptr,"),
     {SOURCES}),
    ("get_cached_tensor_ptr returns a cache pointer", GS,
     lambda t: replace_in(t, CACHED_PTR, CACHED_RETURN, "    return cached_entry_ptr;\n}"), {CACHED_CHECK}),
    ("get_cached_tensor_ptr returns through a macro", GS,
     lambda t: replace_in(t, CACHED_PTR, CACHED_RETURN, "    RETURN_CACHED;\n}"), {CACHED_CHECK}),
    ("cached pointer taken from another lookup", GS,
     lambda t: replace_nth(t, "cached_ptr   = get_cached_tensor_ptr(tensor->name, &tier, &in_inventory);",
                           "cached_ptr   = other_lookup(tensor->name);"), {CACHED_CHECK}),
    ("new caller, a space before the paren", GS, inject("injected_space", CALL_NEW), {TABLE}),
    ("new caller through a function pointer", GS,
     inject("injected_fnptr", "auto fn = &ggml_sycl::unified_cache_direct_stage_expert; fn(0, key, ptr);"), {TABLE}),
    ("new caller through a member pointer", GS,
     inject("injected_member", "auto fn = &ggml_sycl::unified_cache::direct_stage_expert; (cache->*fn)(key, ptr);"),
     {TABLE}),
    ("new caller through std::invoke", GS,
     inject("injected_invoke", "std::invoke(&ggml_sycl::unified_cache::direct_stage_expert, cache, key, ptr);"),
     {TABLE}),
    ("new caller in a second file", "mmvq.cpp", inject("injected_elsewhere", INJECTED_CALL), {TABLE}),
    ("new caller in a header", "injected_header.h", inject("injected_in_h", INJECTED_CALL), {TABLE}),
    ("new caller in an include file", "injected_include.inc", inject("injected_in_inc", INJECTED_CALL), {TABLE}),
    ("new caller in a .cc file", "injected_source.cc", inject("injected_in_cc", INJECTED_CALL), {TABLE}),
    ("new caller in a scanned subdirectory", "template-instances/injected.cpp",
     inject("injected_in_dir", INJECTED_CALL), {TABLE}),
    ("digit separator before an existing call", GS,
     lambda t: replace_nth(t, "auto staged = cache->direct_stage_expert(expert_cache_key, req.src_ptr, req.src_size, "
                           "req.dst_size,", DEBRIS + "auto staged = cache->direct_stage_expert("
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
                           "inflight_.emplace(key, std::move(req)); inflight_.erase(key);"),
     {REQUEST, RELEASES_CHECK}),
    ("request erased before hint_locked returns", PF,
     lambda t: replace_nth(t, HINT_END, "    inflight_.erase(key);\n" + HINT_END),
     {REQUEST, RELEASES_CHECK}),
    ("request dropped instead of kept", PF,
     lambda t: replace_nth(t, "inflight_.emplace(key, std::move(req));", "(void) req;"), {REQUEST}),
    ("request source owner dropped", PF, lambda t: replace_nth(t, OWNER_LINE, ""),
     {REQUEST, DESCRIPTOR_CHECK}),
    ("request block copied into a string literal", PF,
     with_decoy(lambda t: replace_nth(t, "    prefetch_request req;",
                                      "    sr.event = sycl::event{};\n    prefetch_request req;")), {REQUEST}),
    ("cancel_all releases the source owner before its waits", PF,
     lambda t: replace_in(t, CANCEL, "    for (auto & [key, req] : cancelled) {",
                          "    for (auto & [key, req] : cancelled) {\n        req.source_owner = {};"), {CANCEL_CHECK}),
    ("cancel_all skips the waits", PF,
     lambda t: replace_in(t, CANCEL, "            req.event.wait_and_throw();", "            (void) req;"),
     {CANCEL_CHECK}),
    ("await erases without waiting", PF,
     lambda t: replace_in(t, AWAIT, "        ev_copy.wait_and_throw();", "        (void) ev_copy;"), {AWAIT_CHECK}),
    ("gc guard removed", PF, lambda t: replace_nth(t, GC_GUARD, ""), {GC_CHECK}),
    ("gc forced complete", PF,
     lambda t: replace_nth(t, "        if (!complete) {", "        complete = true;\n        if (!complete) {"),
     {GC_CHECK}),
    ("the wrapper returns a resident lookup when the cached pointer is null", GS,
     lambda t: replace_in(t, CACHED_FOR, "    if (!cached_ptr) {\n        return nullptr;\n    }",
                          "    if (!cached_ptr) {\n"
                          "        return ggml_sycl_lookup_resident_weight(tensor, device);\n    }"),
     {CACHED_CHECK}),
    ("the wrapper returns the layout pointer", GS,
     lambda t: replace_in(t, CACHED_FOR, "    return cached_ptr;\n}",
                          "    return extra ? extra->layout.data_ptr : cached_ptr;\n}"),
     {CACHED_CHECK}),
    ("the preload takes cached from another resolver", GS,
     lambda t: replace_nth(t, "void * cached = ggml_sycl_get_cached_tensor_ptr_for(tensor, device, &tier, nullptr, "
                           "&src_alloc);", "void * cached = ggml_sycl_resolve_resident_weight(tensor, device, "
                           "&src_alloc);"), {PRELOAD_CHECK}),
    ("the preload hands src_ptr's address to a resolver", GS,
     lambda t: replace_nth(t, PRELOAD_CACHED, PRELOAD_CACHED + " ggml_sycl_prefer_resident_source(tensor, device, "
                           "&src_ptr);"), {PRELOAD_CHECK}),
    ("await releases the source owner when the request is claimed", PF,
     lambda t: replace_in(t, AWAIT, "        ev_copy = it->second.event;",
                          "        it->second.source_owner = {};\n        ev_copy = it->second.event;"), {AWAIT_CHECK}),
    ("a new member drops every in-flight request", PF,
     lambda t: t + "\nvoid ExpertPrefetcher::drop_all() {\n    inflight_.clear();\n}\n", {RELEASES_CHECK}),
    ("descriptor takes src_ptr from another view", GS,
     lambda t: replace_nth(t, "out.src_ptr = source.ptr;", "out.src_ptr = soa_view.ptr ? soa_view.ptr : source.ptr;"),
     {DESCRIPTOR_CHECK}),
    ("descriptor takes its owner from another handle", GS,
     lambda t: replace_nth(t, "out.source_owner = std::move(source.handle);",
                           "out.source_owner = std::move(other.handle);"), {DESCRIPTOR_CHECK}),
    ("hint_locked re-points src_ptr before the stage call", PF,
     lambda t: replace_nth(t, "    sycl::queue * bcs_q = &cache->get_bcs_queue();",
                           "    if (const void * near = ggml_sycl_nearest_replica(info.cache_key, device_id_)) {\n"
                           "        info.src_ptr = near;\n    }\n    sycl::queue * bcs_q = &cache->get_bcs_queue();"),
     {DESCRIPTOR_CHECK}),
    ("hint_locked moves the owner into a local before the request", PF,
     lambda t: replace_nth(t, "    sycl::queue * bcs_q = &cache->get_bcs_queue();",
                           "    auto taken = std::move(info.source_owner);\n"
                           "    sycl::queue * bcs_q = &cache->get_bcs_queue();"),
     {DESCRIPTOR_CHECK}),
    ("a new member swaps the in-flight map with std::swap", PF,
     lambda t: t + "\nvoid ExpertPrefetcher::zz_member() {\n    decltype(inflight_) x;\n"
                   "    std::swap(x, inflight_);\n}\n",
     {RELEASES_CHECK}),
    ("a new member swaps this->inflight_ out", PF,
     lambda t: t + "\nvoid ExpertPrefetcher::zz_member() {\n    decltype(inflight_) x;\n"
                   "    x.swap(this->inflight_);\n}\n", {RELEASES_CHECK}),
    ("benign: std::swap of two unrelated values", PF,
     lambda t: t + "\nvoid ExpertPrefetcher::zz_member() {\n    int a = 0, b = 1;\n    std::swap(a, b);\n}\n", set()),
    ("hint_locked re-points src_ptr through a spaced member access", PF,
     lambda t: replace_nth(t, "    sycl::queue * bcs_q = &cache->get_bcs_queue();",
                           "    info . src_ptr = nullptr;\n    sycl::queue * bcs_q = &cache->get_bcs_queue();"),
     {DESCRIPTOR_CHECK}),
    ("a new member exchanges the in-flight map out", PF,
     lambda t: t + "\nvoid ExpertPrefetcher::take_all() {\n    auto dropped = std::exchange(inflight_, {});\n}\n",
     {RELEASES_CHECK}),
    ("an inline header member clears the in-flight map", PH,
     lambda t: t + "\nvoid drop_all() { inflight_.clear(); }\n", {RELEASES_CHECK}),
    ("benign: the preload compares cached under &&", GS,
     lambda t: replace_nth(t, PRELOAD_CACHED,
                           PRELOAD_CACHED + " if (tier != ggml_sycl::memory_tier::NONE && cached) {}"),
     set()),
    ("hint_locked empties the owner before the stage call", PF,
     lambda t: replace_nth(t, "    sycl::queue * bcs_q = &cache->get_bcs_queue();",
                           "    info.source_owner = {};\n    sycl::queue * bcs_q = &cache->get_bcs_queue();"),
     {DESCRIPTOR_CHECK}),
    ("benign: get_cached_tensor_ptr's signature wrapped", GS,
     lambda t: replace_nth(t, "void * get_cached_tensor_ptr(const char * tensor_name, ggml_sycl::memory_tier * "
                           "tier_out, bool * found_in_inventory) {", "void * get_cached_tensor_ptr(const char * "
                           "tensor_name,\n                             ggml_sycl::memory_tier * tier_out,\n"
                           "                             bool * found_in_inventory) {"), set()),
    ("benign: a forward declaration of the retain helper", GS,
     lambda t: replace_nth(t, HELPER, "static void ggml_sycl_retain_direct_stage_owners(\n"
                           "    ggml_sycl_direct_stage_owner_handoff & handoff, const ggml_sycl::direct_stage_result & "
                           "result,\n    sycl::queue & queue);\n\n" + HELPER), set()),
    ("a cache-entry row whose function builds no handoff", UC, inject("zz_cache_caller", INJECTED_CALL),
     {CACHE_ROWS}, lambda calls: calls.update({(UC, "zz_cache_caller", 1): (CACHE, "ptr")}) or calls),
    ("a third cache-entry call in a function that already has two blocks", GS, inject(INIT, INJECTED_CALL),
     {CACHE_ROWS}, lambda calls: calls.update({(GS, INIT, 3): (CACHE, "ptr")}) or calls),
    ("a block whose function has no cache-entry row", GS, lambda t: t,
     {CACHE_ROWS}, lambda calls: calls.update({(GS, PLANNED, 1): (MODEL, "stage_src_ptr")}) or calls),
    ("a fourth function builds a handoff", GS,
     inject("zz_fourth_handoff", "ggml_sycl_direct_stage_owner_handoff zz_handoff(h);"), {SITES_CHECK}),
    ("benign: a handoff declaration realigned with extra spaces", GS,
     lambda t: replace_nth(t, INIT_CTOR, "ggml_sycl_direct_stage_owner_handoff     handoff(d2h_staging);"), set()),
    ("host fallback publishes a pinned source in place again", UC,
     lambda t: replace_in(t, STAGE_EXPERT, HOST_REQUEST,
                          "        if (src_tier == alloc_tier::HOST_PINNED) {\n"
                          "            host_ptr = const_cast<void *>(src_ptr);\n        }\n" + HOST_REQUEST),
     {HOST_FALLBACK_CHECK}),
    ("host fallback publishes a mapped-file slice in place again", UC,
     lambda t: replace_in(t, STAGE_EXPERT, IN_PLACE_COUNT,
                          "            if (src_tier == alloc_tier::FILE_MAPPED) {\n"
                          "                host_ptr = const_cast<void *>(src_ptr);\n            }\n" + IN_PLACE_COUNT),
     {HOST_FALLBACK_CHECK}),
    ("host fallback's in-place refusal uncounted", UC, lambda t: replace_in(t, STAGE_EXPERT, IN_PLACE_COUNT, ""),
     {HOST_FALLBACK_CHECK}),
    ("host fallback's copy no longer waits for the source's ready events", UC,
     lambda t: replace_in(t, STAGE_EXPERT, HOST_COPY, HOST_COPY.replace("deps);", "{});")),
     {HOST_FALLBACK_CHECK}),
    ("host fallback's entry does not own its copy", UC,
     lambda t: replace_in(t, STAGE_EXPERT, OWNER_FIELD + "\n", ""), {HOST_FALLBACK_CHECK}),
    ("host fallback's entry marked non-owning", UC,
     lambda t: replace_in(t, STAGE_EXPERT, OWNER_FIELD,
                          OWNER_FIELD + "\n            entry.non_owning_external_host = true;"),
     {HOST_FALLBACK_CHECK}),
]


def self_test(files: dict) -> int:
    started = time.time()
    failed, stale = 0, 0
    base = [name for name, why in evaluate(files) if why]
    print("unmutated sources: %s" % ("PASS" if not base else "FAIL " + "; ".join(base)))
    failed += bool(base)
    for name, target, edit, expected, *tables in MUTANTS:
        try:
            mutated = dict(files)
            mutated[target] = edit(files.get(target, ""))
            calls = tables[0](dict(CALLS)) if tables else None
        except (AssertionError, KeyError, ValueError, IndexError) as error:
            print("mutant %-52s STALE: %s" % (name, error))
            stale += 1
            continue
        broke = {check for check, why in evaluate(mutated, calls) if why}
        del mutated
        ok = broke == expected
        failed += not ok
        print("mutant %-52s %s" % (name, ("rejected at %s" % sorted(expected) if expected else "still passes")
                                   if ok else "WRONG: failed %s, wanted %s" % (sorted(broke), sorted(expected))))
    total = len(MUTANTS) + 1
    print("%d/%d self-test cases as required (%d stale); wall time %.1f s" %
          (total - failed - stale, total, stale, time.time() - started))
    return 1 if failed or stale else 0


def main() -> None:
    for env, what in ((SOURCE_ENV, "ggml-sycl.cpp"), (DIR_ENV, "backend sources")):
        if os.environ.get(env):
            print("%s is set: checking %s instead of the repository's %s%s" %
                  (env, os.environ[env], what, " (--self-test ignores it)" if "--self-test" in sys.argv else ""))
    if "--self-test" in sys.argv:
        saved = {k: os.environ.pop(k) for k in (SOURCE_ENV, DIR_ENV) if k in os.environ}
        files = load_backend()
        os.environ.update(saved)
        sys.exit(self_test(files))
    if "--print-pins" in sys.argv:
        print_pins(load_backend())
        return
    results = evaluate(load_backend())
    for name, why in results:
        if why:
            print("FAIL %s\n     %s" % (name, why.replace("\n", "\n     ")), file=sys.stderr)
    failed = sum(1 for _, why in results if why)
    print("%d/%d checks passed" % (len(results) - failed, len(results)))
    if failed:
        sys.exit(1)
    print("direct-stage source lease contract: PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pin the shape of the SYCL KV planner's per-layer sizing fix (llama.cpp-3aos).

Three bugs, one root, described in the ticket:

  Bug 1: placement_kv_info::kv_bytes_per_swa_layer() hardcoded n_seq_max=1
  in its SWA cell-count formula. Any SWA model served with `--parallel > 1`
  was under-budgeted.

  Bug 2: a single global (n_embd_k_gqa, n_embd_v_gqa) width pair and one
  SWA/non-SWA mask cannot represent a heterogeneous model (Gemma 4 E4B: full
  layers wider than SWA layers, and a trailing block with no K/V of their
  own at all) -- both in the per-layer inventory (ggml-sycl.h/llama-model.cpp)
  AND in the aggregate fallback width src/llama-model.cpp assigns
  (n_embd_k_gqa_max()/n_embd_v_gqa_max(), not layer 0's width).

  Bug 3 (found on a live GPU acceptance run after Bugs 1-2 were fixed):
  llama_context splits its KV cache into n_seq_max independent STREAMS
  unless kv_unified==true (the default for llama-completion/llama-bench is
  kv_unified==false); each stream's SWA window is then capped independently
  (n_swa + n_ubatch, not n_swa * n_seq_max + n_ubatch), and there are
  n_seq_max such streams. The Bug-1 fix alone assumed the OPPOSITE (a single
  shared stream whose window scales with n_seq_max) -- correct only when
  kv_unified==true. (Since llama.cpp-t2kv a stream also has room for the
  drafted rows a sequence can take back; kv_layer_cells() has the formula.)

  Bug 4 (llama.cpp-uajm, found by a raw-API harness): llama_context_default_
  params() sets swa_full=true while common/common.h defaults it false, so no
  CLI tool ever ran the planner against the raw default. With swa_full,
  llama_kv_cache_iswa sets size_swa = size_base (src/llama-kv-cache-iswa.cpp)
  -- an SWA layer then holds n_ctx cells, byte-identical to a FULL layer --
  but the planner sized SWA layers by the window regardless, and the
  full-context K tensor overflowed the planned slab at context init
  ("[KV-REMAP] ERROR: cache_k_l0 overflows layer alloc!"). The plan must
  describe what llama allocates: swa_full is threaded from cparams through
  the same plumbing as kv_unified, and kv_layer_bytes_for_kind() sizes an
  SWA layer as FULL when it is set.

The fix threads a shared per-layer formula (kv_layer_bytes_for_kind(), a
three-way FULL/SWA/SHARED switch that consumes n_seq_max, kv_unified AND
swa_full)
through both the planner (placement_kv_info::kv_bytes_for_layer()) and the
persisted plan (placement_plan::kv_size_for_layer()), and the runtime
transaction body (ggml_sycl_run_runtime_context_transaction) threads its
caller's n_seq_max and kv_unified into next_kv_info/next_plan before the KV
budget is recomputed from them.

This is a regex/structural check on the SOURCE, not a build+run test --
see test-sycl-kv-layer-sizing.cpp for the numeric RED/GREEN behavioral
check. This file exists because the numeric test can pass for the wrong
reason (e.g. a hand test that never exercises the real n_seq_max/kv_unified
plumbing); pinning the shape independently closes that gap.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
UNIFIED_CACHE_HPP = ROOT / "ggml/src/ggml-sycl/unified-cache.hpp"
KV_RUNTIME_DEMOTION_HPP = ROOT / "ggml/src/ggml-sycl/kv-runtime-demotion.hpp"
UNIFIED_CACHE_CPP = ROOT / "ggml/src/ggml-sycl/unified-cache.cpp"
GGML_SYCL_CPP = ROOT / "ggml/src/ggml-sycl/ggml-sycl.cpp"
MEM_HANDLE_CPP = ROOT / "ggml/src/ggml-sycl/mem-handle.cpp"
LLAMA_MODEL_CPP = ROOT / "src/llama-model.cpp"
LLAMA_CONTEXT_CPP = ROOT / "src/llama-context.cpp"

KV_LAYER_BYTES_FOR_KIND = "kv_layer_bytes_for_kind"
# The cell arithmetic, factored out of kv_layer_bytes_for_kind so the load-time
# estimate and the region fit's slots share it (llama.cpp-moua).
KV_LAYER_CELLS = "kv_layer_cells"
KV_LAYER_TENSOR_BYTES = "kv_layer_tensor_bytes"
# The actual shared transaction body -- ggml_backend_sycl_set_runtime_context_
# for_model() (the public entry point) and the probe path both call into this
# one function; it is where next_kv_info/next_plan are built and consumed.
TRANSACTION_SIGNATURE = "static ggml_sycl_txn_result ggml_sycl_run_runtime_context_transaction"


def function(text: str, signature: str) -> str:
    """Extract one brace-delimited function body starting at `signature`.

    Copied from test-sycl-buffer-base-alignment-source.py's helper of the
    same name -- brace/string/comment-aware so a `{`/`}` inside a string
    literal or comment does not end the scan early.
    """
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    state = "code"
    i = brace
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
                i += 1
            elif ch == "/" and nxt == "*":
                state = "block"
                i += 1
            elif ch == '"':
                state = "string"
            elif ch == "'":
                state = "char"
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        elif state == "line":
            if ch == "\n":
                state = "code"
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 1
        else:
            quote = '"' if state == "string" else "'"
            if ch == "\\":
                i += 1
            elif ch == quote:
                state = "code"
        i += 1
    raise AssertionError(f"unclosed function {signature}")


def function_or_none(text: str, signature: str) -> str | None:
    if signature not in text:
        return None
    return function(text, signature)


def kv_layer_cells_violations(source: str) -> list[str]:
    """The SWA/FULL cell arithmetic, in kv-runtime-demotion.hpp."""
    body = function_or_none(source, "inline size_t " + KV_LAYER_CELLS)
    if body is None:
        return [f"{KV_LAYER_CELLS} is missing"]
    params = function_signature_params(source, "inline size_t " + KV_LAYER_CELLS)

    found: list[str] = []

    # Bug 1: n_seq_max must actually be consumed by the SWA cell formula --
    # not just accepted as a parameter and ignored.
    if not re.search(r"seqs\s*=\s*n_seq_max\s*>\s*0\s*\?\s*n_seq_max\s*:\s*1", body):
        found.append("does not derive seqs from n_seq_max (with a >0 guard)")

    # Bug 2: the three-way switch, SHARED charged 0.
    if not re.search(r"kind\s*==\s*KV_CELLS_SHARED\s*\)\s*\{\s*return\s+0\s*;", body):
        found.append("does not return 0 for a SHARED layer")
    if "KV_CELLS_SWA" not in body:
        found.append("does not branch on KV_CELLS_SWA")

    # Bug 3: the kv_unified two-mode split.
    if not re.search(r"bool\s+kv_unified\b", params):
        found.append("has no bool kv_unified parameter")
    if not re.search(r"if\s*\(\s*kv_unified\s*\)\s*\{", body):
        found.append("does not branch on kv_unified")
    # Unified mode: single stream, window scales with n_seq_max.
    if not re.search(r"n_ctx_seq\s*=\s*n_ctx\s*;\s*\n\s*n_stream\s*=\s*1\s*;\s*\n\s*window_seqs\s*=\s*seqs\s*;", body):
        found.append("kv_unified==true branch does not set n_ctx_seq=n_ctx, n_stream=1, window_seqs=seqs")
    # Non-unified mode: n_seq_max independent streams, each windowed at 1 sequence.
    if not re.search(r"n_ctx_seq\s*=\s*pad256\(n_ctx\s*/\s*seqs\)", body):
        found.append("kv_unified==false branch does not derive n_ctx_seq = pad256(n_ctx / seqs)")
    if not re.search(r"n_stream\s*=\s*seqs\s*;\s*\n\s*window_seqs\s*=\s*1\s*;", body):
        found.append("kv_unified==false branch does not set n_stream=seqs, window_seqs=1")
    # The 256-cell padding is the one thing llama pads cells to (GGML_PAD(x, 256));
    # kv-runtime-demotion.hpp spells it as a lambda so it needs no ggml header.
    if not re.search(r"pad256\s*=\s*\[\]\(uint32_t\s+x\)\s*\{\s*return\s*\(x\s*\+\s*255u\)\s*&\s*~255u\s*;", body):
        found.append("pad256 is not (x + 255u) & ~255u")
    # The per-stream cap and the stream multiplication must both survive
    # into the final formula, in EITHER mode.
    if not re.search(r"\(n_swa\s*\+\s*KV_DRAFT_ROWS_MAX\)\s*\*\s*window_seqs", body):
        found.append("does not multiply the window and its held draft rows by window_seqs")
    if not re.search(r"pad256\(std::min\(n_ctx_seq,\s*n_live\s*\+\s*n_room\)\)", body):
        found.append("does not cap a stream's window plus one micro-batch at n_ctx_seq")
    if not re.search(r"swa_cells\s*=\s*swa_cells_per_stream\s*\*\s*n_stream", body):
        found.append("does not multiply the per-stream cell count by n_stream")

    # Bug 4 (llama.cpp-uajm): swa_full must be a real parameter AND must be
    # consulted before the windowed SWA formula -- with swa_full llama
    # allocates an SWA layer at size_base (n_ctx_seq per stream), so the
    # windowed arithmetic above must not run for it.
    if not re.search(r"bool\s+swa_full\b", params):
        found.append("has no bool swa_full parameter")
    if not re.search(r"kind\s*==\s*KV_CELLS_SWA\s*&&\s*!\s*swa_full", body):
        found.append("does not branch on swa_full")

    return found


def kv_layer_bytes_for_kind_violations(source: str) -> list[str]:
    """kv_layer_bytes_for_kind() must take its cells from kv_layer_cells() and
    its bytes from kv_layer_tensor_bytes(), forwarding every shape input: the
    one byte function the region fit sizes a slot with, so the load-time
    estimate cannot drift from it (llama.cpp-moua)."""
    signature = "inline size_t " + KV_LAYER_BYTES_FOR_KIND
    body = function_or_none(source, signature)
    if body is None:
        return [f"{KV_LAYER_BYTES_FOR_KIND} is missing"]
    params = function_signature_params(source, signature)

    found: list[str] = []
    for param in ("kv_unified", "swa_full"):
        if not re.search(r"bool\s+" + param + r"\b", params):
            found.append(f"has no bool {param} parameter")
    call = re.search(re.escape(KV_LAYER_CELLS) + r"\(\s*kind\s*,[^;]*\)", body, re.S)
    if call is None:
        found.append(f"does not take its cell count from {KV_LAYER_CELLS}")
    else:
        for arg in ("n_ctx", "n_ubatch", "n_seq_max", "kv_unified", "swa_full", "n_swa"):
            if not re.search(r"\b" + arg + r"\b", call.group(0)):
                found.append(f"does not forward {arg} to {KV_LAYER_CELLS}")
    # The two flags are consumed positionally by kv_layer_cells and by every
    # caller, so their order is part of the contract, not just their presence.
    if not re.search(r"bool\s+kv_unified\s*,\s*bool\s+swa_full\s*,", params):
        found.append("does not take kv_unified then swa_full, in that order")
    for name in ("type_k", "type_v"):
        # llama.cpp-o6kh: a caller that names no type plans f16, as every caller did before the two were added.
        if not re.search(r"int32_t\s+" + name + r"\s*=\s*GGML_TYPE_F16\b", params):
            found.append(f"does not default {name} to f16")
    if call is not None and not re.search(
            r"\(\s*kind\s*,\s*n_ctx\s*,\s*n_ubatch\s*,\s*n_seq_max\s*,\s*kv_unified\s*,\s*swa_full\s*,\s*n_swa\s*\)",
            call.group(0)):
        found.append(f"does not pass {KV_LAYER_CELLS} its arguments in positional order")
    if KV_LAYER_TENSOR_BYTES + "(" not in body:
        found.append(f"does not size through {KV_LAYER_TENSOR_BYTES}")
    else:
        # The load-time estimate is the unpadded shape of the context's K/V types
        # (llama.cpp-o6kh) over exactly the cells kv_layer_cells returned: pin
        # each argument of the byte call.
        sized = re.search(re.escape(KV_LAYER_TENSOR_BYTES) + r"\(([^\[]*)", body)
        args = [re.sub(r"/\*.*?\*/", "", a).strip() for a in sized.group(1).split(",")] if sized else []
        if len(args) < 5:
            found.append(f"calls {KV_LAYER_TENSOR_BYTES} with too few arguments to check")
        else:
            if args[0] != "layer":
                found.append(f"does not size the layer descriptor through {KV_LAYER_TENSOR_BYTES}")
            if args[1] != "type_k" or args[2] != "type_v":
                found.append(f"does not size the caller's K and V types through {KV_LAYER_TENSOR_BYTES}")
            if args[3] != "cells":
                found.append(f"does not pass kv_layer_cells' cells to {KV_LAYER_TENSOR_BYTES}")
            if args[4] != "1":
                found.append("does not size unpadded: pad_to is not 1")
    if not re.search(r"n_embd_k_gqa\s*=\s*k_width\s*;", body) or not re.search(r"n_embd_v_gqa\s*=\s*v_width\s*;", body):
        found.append("does not map k_width to n_embd_k_gqa and v_width to n_embd_v_gqa")
    if "window_seqs" in body or "GGML_PAD" in body:
        found.append("carries a second copy of the cell arithmetic")
    return found


def function_signature_params(source: str, signature: str) -> str:
    """The parameter list text between a function signature and its opening
    brace -- used only to check a parameter TYPE/NAME exists, not to parse
    the body."""
    start = source.index(signature)
    brace = source.index("{", start)
    return source[start:brace]


def kv_bytes_for_layer_violations(source: str) -> list[str]:
    """placement_kv_info::kv_bytes_for_layer() must route through the shared
    per-layer formula when per-layer truth is populated, not re-derive its
    own copy -- the exact "two independent formulas can drift" shape this
    ticket fixes. Must also forward kv_unified, not just n_seq_max.
    """
    delegate = function_or_none(source, "size_t kv_bytes_for_layer(uint32_t slot) const")
    if delegate is None:
        return ["placement_kv_info::kv_bytes_for_layer is missing"]
    found: list[str] = []
    # llama.cpp-8ecj: the formula lives in kv_bytes_for_layer_at(slot, ctx), which also sizes the KV room of the
    # context the model opens with; kv_bytes_for_layer() charges it at the planned n_ctx.
    if not re.search(r"return\s+kv_bytes_for_layer_at\(\s*slot\s*,\s*n_ctx\s*\)\s*;", delegate):
        found.append("kv_bytes_for_layer does not forward to kv_bytes_for_layer_at at n_ctx")
    body = function_or_none(source,
                            "size_t kv_bytes_for_layer_at(uint32_t slot, uint32_t ctx, uint32_t ubatch = 0) const")
    if body is None:
        return found + ["placement_kv_info::kv_bytes_for_layer_at is missing"]
    # A real CALL, not merely a comment mentioning the function's name --
    # `kv_layer_bytes_for_kind()` also appears in this function's own prose.
    call = re.search(re.escape(KV_LAYER_BYTES_FOR_KIND) + r"\(\s*layer_kind\[slot\][^;]*\)", body, re.S)
    if call is None:
        found.append("does not call kv_layer_bytes_for_kind with the per-layer arrays")
    elif "kv_unified" not in call.group(0):
        found.append("calls kv_layer_bytes_for_kind without forwarding kv_unified")
    elif not re.search(r"\bswa_full\s*,", call.group(0)):
        # llama.cpp-uajm: and swa_full (a literal false there is exactly the
        # "size by the window regardless" defect).
        found.append("calls kv_layer_bytes_for_kind without forwarding swa_full")
    elif not re.search(r",\s*type_k\s*,\s*type_v\s*\)", call.group(0)):
        found.append("calls kv_layer_bytes_for_kind without forwarding the K and V types")
    if "has_per_layer_kv_truth" not in body:
        found.append("does not check has_per_layer_kv_truth before using per-layer arrays")
    return found


def kv_size_for_layer_violations(source: str) -> list[str]:
    """placement_plan::kv_size_for_layer() -- the function the runtime
    transaction body's refresh_kv_byte_totals()/rebuild_runtime_per_device_
    vram() actually query -- must ALSO route through kv_layer_bytes_for_kind
    (forwarding planner_kv_unified), not just placement_kv_info's copy. Two
    call sites computing the same per-layer byte count from two different
    formulas -- or the same formula fed a stale kv_unified -- is exactly how
    the planner and the allocator disagreed before this ticket.
    """
    body = function_or_none(source, "size_t kv_size_for_layer(uint32_t slot) const")
    if body is None:
        return ["placement_plan::kv_size_for_layer is missing"]
    found: list[str] = []
    call = re.search(re.escape(KV_LAYER_BYTES_FOR_KIND) + r"\(\s*layer_kind\[slot\][^;]*\)", body, re.S)
    if call is None:
        found.append("does not call kv_layer_bytes_for_kind with the per-layer arrays")
    elif "planner_kv_unified" not in call.group(0):
        found.append("calls kv_layer_bytes_for_kind without forwarding planner_kv_unified")
    elif not re.search(r"\bplanner_swa_full\s*,", call.group(0)):
        # llama.cpp-uajm: the plan's own copy of swa_full.
        found.append("calls kv_layer_bytes_for_kind without forwarding planner_swa_full")
    elif not re.search(r",\s*planner_type_k\s*,\s*planner_type_v\s*\)", call.group(0)):
        found.append("calls kv_layer_bytes_for_kind without forwarding the plan's K and V types")
    if "layer_kind" not in body or "layer_k_width" not in body or "layer_v_width" not in body:
        found.append("does not consult the plan's per-layer kind/width arrays")
    return found


def transaction_body_violations(source: str) -> list[str]:
    """The shared runtime-context transaction body must thread the caller's
    n_seq_max AND kv_unified into next_kv_info/next_plan BEFORE the KV
    budget is (re)computed from them -- setting either only afterward
    (as this file's own git history shows for planner_n_ctx/n_ubatch/
    n_seq_max) silently sizes every layer's zone from the STALE previous
    runtime context.
    """
    body = function_or_none(source, TRANSACTION_SIGNATURE)
    if body is None:
        return [f"{TRANSACTION_SIGNATURE} is missing"]

    # Whitespace-tolerant: clang-format column-aligns adjacent `=` signs, so
    # the exact spacing here drifts with whatever sibling assignment lines
    # sit next to it.
    patterns = {
        "next_kv_info.n_seq_max":    r"next_kv_info\.n_seq_max\s*=\s*n_seq_max;",
        "next_kv_info.kv_unified":   r"next_kv_info\.kv_unified\s*=\s*kv_unified;",
        "next_plan.planner_n_seq_max":   r"next_plan\.planner_n_seq_max\s*=\s*n_seq_max;",
        "next_plan.planner_kv_unified":  r"next_plan\.planner_kv_unified\s*=\s*kv_unified;",
        # llama.cpp-uajm: swa_full, same treatment as kv_unified.
        "next_kv_info.swa_full":         r"next_kv_info\.swa_full\s*=\s*swa_full;",
        "next_plan.planner_swa_full":    r"next_plan\.planner_swa_full\s*=\s*swa_full;",
        # llama.cpp-o6kh: the K and V types price every cell.
        "next_kv_info.type_k":           r"next_kv_info\.type_k\s*=",
        "next_kv_info.type_v":           r"next_kv_info\.type_v\s*=",
        "next_plan.planner_type_k":      r"next_plan\.planner_type_k\s*=\s*next_kv_info\.type_k;",
        "next_plan.planner_type_v":      r"next_plan\.planner_type_v\s*=\s*next_kv_info\.type_v;",
    }
    positions: dict[str, int] = {}
    found: list[str] = []
    for name, pattern in patterns.items():
        m = re.search(pattern, body)
        if m is None:
            found.append(f"the transaction body never sets {name}")
        else:
            positions[name] = m.start()

    # Ordering: all of them must be set before next_plan.update_runtime_kv_sizes()
    # -- that call's refresh_kv_byte_totals() walks kv_size_for_layer() per
    # layer, which reads next_plan.planner_n_seq_max/n_ubatch/n_ctx/
    # kv_unified directly, and the call also computes
    # next_kv_info.kv_bytes_per_layer()/kv_bytes_per_swa_layer() as its own
    # arguments. Anchored to the qualified CALL (`next_plan.foo(`), not a
    # bare mention -- this file's own comments name the function in prose
    # too.
    update_pos = body.find("next_plan.update_runtime_kv_sizes(")
    if update_pos == -1:
        found.append("next_plan.update_runtime_kv_sizes( is missing")
    else:
        for name, pos in positions.items():
            if pos > update_pos:
                found.append(f"{name} is not set before next_plan.update_runtime_kv_sizes() consumes it")

    return found


def n_embd_gqa_max_violations(source: str) -> list[str]:
    """llama.cpp-3aos: the inventory's FULL-attention width
    fallback fields must be the model-wide MAXIMUM per-layer width
    (hparams.n_embd_k_gqa_max()/n_embd_v_gqa_max()), not layer 0's width
    (hparams.n_embd_k_gqa()/n_embd_v_gqa() with no explicit layer index) --
    on Gemma 4 E4B layer 0 is a SWA layer, so the il=0 form silently
    under-widens the FULL-attention fallback (512 instead of 1024),
    corrupting kv_bytes_per_layer() and everything that reads it
    (ggml_sycl_largest_fitting_n_ctx(), the KV-buffer-kind heuristic).
    """
    found: list[str] = []
    if not re.search(r"inventory\.n_embd_k_gqa\s*=\s*hparams\.n_embd_k_gqa_max\(\)\s*;", source):
        found.append("inventory.n_embd_k_gqa is not assigned from hparams.n_embd_k_gqa_max()")
    if not re.search(r"inventory\.n_embd_v_gqa\s*=\s*hparams\.n_embd_v_gqa_max\(\)\s*;", source):
        found.append("inventory.n_embd_v_gqa is not assigned from hparams.n_embd_v_gqa_max()")
    return found


def llama_context_swa_full_violations(source: str) -> list[str]:
    """llama.cpp-uajm: llama-context.cpp must (1) record params.swa_full on
    cparams (llama_cparams::swa_full -- the memory module already consumes
    params.swa_full directly, but the SYCL calls below read cparams), (2)
    forward cparams.swa_full on EVERY runtime_context_fn(...) and
    probe_fn(...) call -- the probe must be given the same swa_full the
    candidate would publish with, or its accept/reject answers for the wrong
    KV shape -- and (3) key the persisted auto-n_ubatch cache on it, since
    swa_full changes the plan's KV bytes and so which candidates fit (a
    cached plan from a CLI run, swa_full=false, must not be reused by a
    raw-API context, swa_full=true).
    """
    found: list[str] = []
    if not re.search(r"cparams\.swa_full\s*=\s*params\.swa_full\s*;", source):
        found.append("cparams.swa_full is not assigned from params.swa_full")
    # Every runtime_context_fn(...) / probe_fn(...) call must carry
    # cparams.swa_full somewhere in its argument list; `[^;]*?` bounds the
    # search to one statement so a later call cannot satisfy an earlier one.
    for fn in ("runtime_context_fn", "probe_fn"):
        calls = re.findall(fn + r"\([^;]*?\)\s*;", source)
        if len(calls) < 1:
            found.append(f"expected at least one {fn}(...) call site, found {len(calls)}")
        for call in calls:
            if "cparams.swa_full" not in call:
                found.append(f"cparams.swa_full is not forwarded to {fn}")
                break
    if not re.search(r"cache_key\.swa_full\s*=\s*cparams\.swa_full\s*;", source):
        found.append("cache_key.swa_full is not assigned from cparams.swa_full")
    return found


def stale_comment_violations(hpp_source: str, cpp_source: str) -> list[str]:
    found: list[str] = []
    if "with n_seq_max=1" in hpp_source:
        found.append("unified-cache.hpp still carries the stale 'with n_seq_max=1' comment")
    if "n_seq_max=1-only" in cpp_source:
        found.append("unified-cache.cpp still carries the stale 'n_seq_max=1-only' deferral rationale")
    return found


def test_kv_layer_cells_consumes_n_seq_max_and_kv_unified() -> None:
    assert kv_layer_cells_violations(KV_RUNTIME_DEMOTION_HPP.read_text()) == []


def test_kv_layer_bytes_for_kind_takes_the_one_byte_function() -> None:
    assert kv_layer_bytes_for_kind_violations(UNIFIED_CACHE_HPP.read_text()) == []


def test_kv_bytes_for_layer_shares_the_formula() -> None:
    assert kv_bytes_for_layer_violations(UNIFIED_CACHE_HPP.read_text()) == []


def test_kv_size_for_layer_shares_the_formula() -> None:
    assert kv_size_for_layer_violations(UNIFIED_CACHE_HPP.read_text()) == []


def test_transaction_body_threads_n_seq_max_and_kv_unified_before_use() -> None:
    assert transaction_body_violations(GGML_SYCL_CPP.read_text()) == []


def test_llama_model_uses_n_embd_gqa_max() -> None:
    assert n_embd_gqa_max_violations(LLAMA_MODEL_CPP.read_text()) == []


def test_llama_context_threads_swa_full() -> None:
    assert llama_context_swa_full_violations(LLAMA_CONTEXT_CPP.read_text()) == []


def test_no_stale_n_seq_max_one_comment_remains() -> None:
    assert stale_comment_violations(UNIFIED_CACHE_HPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


# ---------------------------------------------------------------------------
# llama.cpp-3aos: each mutation below names ONE checker and ONE
# expected violation substring, and the assertion is that THAT specific
# check fires with THAT specific message -- not "any of several checkers
# fired something". A check that has gone dead (matches nothing, or matches
# the wrong thing) is caught here even if some OTHER checker happens to
# still notice the same mutated text.
# ---------------------------------------------------------------------------

def _assert_witnessed(original: str, mutated: str, checker, expected_substring: str, label: str) -> None:
    assert mutated != original, f"{label}: mutation did not change the source"
    violations = checker(mutated)
    assert any(expected_substring in v for v in violations), (
        f"{label}: expected a violation containing {expected_substring!r}, got {violations!r}")


def test_mutation_seqs_hardcoded_to_1_is_witnessed() -> None:
    hpp = KV_RUNTIME_DEMOTION_HPP.read_text()
    mutated = hpp.replace("const uint32_t seqs = n_seq_max > 0 ? n_seq_max : 1;", "const uint32_t seqs = 1;", 1)
    _assert_witnessed(hpp, mutated, kv_layer_cells_violations, "does not derive seqs from n_seq_max",
                      "seqs hardcoded to 1")


def test_mutation_shared_arm_dropped_is_witnessed() -> None:
    hpp = KV_RUNTIME_DEMOTION_HPP.read_text()
    mutated = re.sub(r"if \(kind == KV_CELLS_SHARED\) \{\s*\n\s*return 0;\s*\n\s*\}\s*\n", "", hpp, count=1)
    _assert_witnessed(hpp, mutated, kv_layer_cells_violations, "does not return 0 for a SHARED layer",
                      "SHARED arm dropped")


def test_mutation_kv_unified_param_renamed_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    # Renaming the parameter (not removing "bool") is the exact gap the old
    # `"bool" not in ...` check missed -- it would still find "bool" in the
    # signature and pass. This mutation keeps a bool parameter present
    # under a different name, so only a check anchored on "bool kv_unified"
    # as a pair (not "bool" alone) can catch it.
    # llama.cpp-uajm: kv_unified is no longer the last parameter (swa_full
    # follows it), so the rename is anchored on `bool <ws> kv_unified,`.
    mutated, n = re.subn(r"(bool\s+)kv_unified,", r"\1kv_unified_flag,", hpp, count=1)
    assert n == 1, "kv_unified parameter pattern did not match the current source"
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "has no bool kv_unified parameter",
                      "kv_unified parameter renamed away")
    cells = KV_RUNTIME_DEMOTION_HPP.read_text()
    mutated, n = re.subn(r"(bool\s+)kv_unified,", r"\1kv_unified_flag,", cells, count=1)
    assert n == 1, "kv_unified parameter pattern did not match kv_layer_cells"
    _assert_witnessed(cells, mutated, kv_layer_cells_violations, "has no bool kv_unified parameter",
                      "kv_layer_cells kv_unified parameter renamed away")


def test_mutation_swa_full_param_renamed_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated, n = re.subn(r"(bool\s+)swa_full,", r"\1swa_full_flag,", hpp, count=1)
    assert n == 1, "swa_full parameter pattern did not match the current source"
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "has no bool swa_full parameter",
                      "swa_full parameter renamed away")
    cells = KV_RUNTIME_DEMOTION_HPP.read_text()
    mutated, n = re.subn(r"(bool\s+)swa_full,", r"\1swa_full_flag,", cells, count=1)
    assert n == 1, "swa_full parameter pattern did not match kv_layer_cells"
    _assert_witnessed(cells, mutated, kv_layer_cells_violations, "has no bool swa_full parameter",
                      "kv_layer_cells swa_full parameter renamed away")


def test_mutation_swa_full_branch_dropped_is_witnessed() -> None:
    hpp = KV_RUNTIME_DEMOTION_HPP.read_text()
    # Back to "size by the window regardless of swa_full" -- the exact
    # llama.cpp-uajm defect.
    mutated, n = re.subn(r"kind == KV_CELLS_SWA && !swa_full", "kind == KV_CELLS_SWA", hpp, count=1)
    assert n == 1, "swa_full branch pattern did not match the current source"
    _assert_witnessed(hpp, mutated, kv_layer_cells_violations, "does not branch on swa_full",
                      "swa_full branch dropped")


def test_mutation_kv_unified_branch_dropped_is_witnessed() -> None:
    hpp = KV_RUNTIME_DEMOTION_HPP.read_text()
    # Collapse the two-mode split to the (kv_unified==true) formula
    # unconditionally -- the exact Bug 3 shape (assumes a single shared
    # stream regardless of the caller's real kv_unified). Skips any
    # comment lines between the brace and the assignments (a (?:...)*
    # non-capturing group, not the literal comment text) so the witness
    # anchors on code only and does not go stale when the comment's
    # wording changes.
    mutated, n = re.subn(
        r"if \(kv_unified\) \{\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"            n_ctx_seq   = n_ctx;\n"
        r"            n_stream    = 1;\n"
        r"            window_seqs = seqs;\n"
        r"        \} else \{",
        "if (true) {\n"
        "            n_ctx_seq   = n_ctx;\n"
        "            n_stream    = 1;\n"
        "            window_seqs = seqs;\n"
        "        } else if (false) {",
        hpp, count=1)
    assert n == 1, "kv_unified branch pattern did not match the current source"
    _assert_witnessed(hpp, mutated, kv_layer_cells_violations,
                      "does not branch on kv_unified", "kv_unified branch collapsed")


def test_mutation_kv_layer_bytes_for_kind_stops_taking_cells_from_the_one_function_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("kv_layer_cells(kind, n_ctx, n_ubatch, n_seq_max, kv_unified, swa_full, n_swa)", "n_ctx", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "does not take its cell count from",
                      "cells no longer from kv_layer_cells")


def test_mutation_kv_layer_bytes_for_kind_stops_forwarding_swa_full_to_the_cells_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("kv_unified, swa_full, n_swa)", "kv_unified, false, n_swa)", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "does not forward swa_full to",
                      "swa_full no longer forwarded to kv_layer_cells")


def test_mutation_kv_layer_bytes_for_kind_stops_sizing_through_the_one_function_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("return kv_layer_tensor_bytes(", "return legacy_tensor_bytes(", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "does not size through",
                      "bytes no longer from kv_layer_tensor_bytes")


def test_mutation_kv_layer_bytes_for_kind_swaps_cells_and_pad_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("type_v, cells, /*pad_to=*/1", "type_v, n_ctx, /*pad_to=*/1", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "does not pass kv_layer_cells' cells to",
                      "the byte call no longer gets kv_layer_cells' cells")
    mutated = hpp.replace("cells, /*pad_to=*/1", "cells, /*pad_to=*/256", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "pad_to is not 1",
                      "the load-time estimate padded")
    mutated = hpp.replace("layer, type_k, type_v, cells", "layer, GGML_TYPE_F16, type_v, cells", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "does not size the caller's K and V types",
                      "the load-time estimate forces an f16 K")


def test_mutation_kv_layer_bytes_for_kind_swaps_the_two_flags_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated, n = re.subn(r"bool(\s+)kv_unified,(\s*)bool(\s+)swa_full,", r"bool\1swa_full,\2bool\3kv_unified,", hpp, count=1)
    assert n == 1, "flag parameter pair pattern did not match the current source"
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "in that order", "parameter flags swapped")
    mutated = hpp.replace("kv_unified, swa_full, n_swa)", "swa_full, kv_unified, n_swa)", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "in positional order",
                      "call flags swapped")


def test_mutation_pad256_changed_is_witnessed() -> None:
    hpp = KV_RUNTIME_DEMOTION_HPP.read_text()
    mutated = hpp.replace("return (x + 255u) & ~255u;", "return (x + 256u) & ~255u;", 1)
    _assert_witnessed(hpp, mutated, kv_layer_cells_violations, "pad256 is not", "pad256 constant changed")


def test_mutation_kv_layer_bytes_for_kind_grows_a_second_cell_formula_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("    kv_layer_desc layer;", "    const uint32_t window_seqs = 1;\n    kv_layer_desc layer;", 1)
    _assert_witnessed(hpp, mutated, kv_layer_bytes_for_kind_violations, "second copy of the cell arithmetic",
                      "a second cell formula")


def test_mutation_kv_bytes_for_layer_stops_forwarding_kv_unified_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(
        "return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], ctx, n_swa,\n"
        "                                           ubatch != 0 ? ubatch : n_ubatch, n_seq_max, kv_unified, swa_full, type_k,\n"
        "                                           type_v) +",
        "return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], ctx, n_swa,\n"
        "                                           ubatch != 0 ? ubatch : n_ubatch, n_seq_max, false, swa_full, type_k,\n"
        "                                           type_v) +", 1)
    _assert_witnessed(hpp, mutated, kv_bytes_for_layer_violations, "without forwarding kv_unified",
                      "kv_bytes_for_layer stops forwarding kv_unified")


def test_mutation_kv_bytes_for_layer_stops_forwarding_swa_full_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(
        "return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], ctx, n_swa,\n"
        "                                           ubatch != 0 ? ubatch : n_ubatch, n_seq_max, kv_unified, swa_full, type_k,\n"
        "                                           type_v) +",
        "return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], ctx, n_swa,\n"
        "                                           ubatch != 0 ? ubatch : n_ubatch, n_seq_max, kv_unified, false, type_k,\n"
        "                                           type_v) +", 1)
    _assert_witnessed(hpp, mutated, kv_bytes_for_layer_violations, "without forwarding swa_full",
                      "kv_bytes_for_layer stops forwarding swa_full")


def test_mutation_kv_bytes_for_layer_stops_forwarding_the_types_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("kv_unified, swa_full, type_k,\n                                           type_v) +",
                          "kv_unified, swa_full, GGML_TYPE_F16,\n                                           GGML_TYPE_F16) +", 1)
    _assert_witnessed(hpp, mutated, kv_bytes_for_layer_violations, "without forwarding the K and V types",
                      "kv_bytes_for_layer stops forwarding the K and V types")


def test_mutation_kv_bytes_for_layer_charges_the_opening_context_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace("return kv_bytes_for_layer_at(slot, n_ctx); }",
                          "return kv_bytes_for_layer_at(slot, n_ctx_context); }", 1)
    _assert_witnessed(hpp, mutated, kv_bytes_for_layer_violations, "does not forward to kv_bytes_for_layer_at at n_ctx",
                      "kv_bytes_for_layer charges the opening context instead of n_ctx")


# placement_plan::kv_size_for_layer()'s call of the shared formula, as clang-format wraps it, up to its last two
# arguments.
KV_PAD = " " * 43
KV_SIZE_CALL_HEAD = ("return kv_layer_bytes_for_kind(layer_kind[slot], layer_k_width[slot], layer_v_width[slot], "
                     "planner_n_ctx,\n" + KV_PAD + "planner_n_swa, planner_n_ubatch, planner_n_seq_max, ")
KV_SIZE_CALL_TAIL = "planner_swa_full, planner_type_k, planner_type_v) +"


def test_mutation_kv_size_for_layer_stops_forwarding_kv_unified_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(
        KV_SIZE_CALL_HEAD + "planner_kv_unified,\n" + KV_PAD + KV_SIZE_CALL_TAIL,
        KV_SIZE_CALL_HEAD + "false,\n" + KV_PAD + KV_SIZE_CALL_TAIL, 1)
    _assert_witnessed(hpp, mutated, kv_size_for_layer_violations, "without forwarding planner_kv_unified",
                      "kv_size_for_layer stops forwarding planner_kv_unified")


def test_mutation_kv_size_for_layer_stops_forwarding_planner_swa_full_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(
        KV_SIZE_CALL_HEAD + "planner_kv_unified,\n" + KV_PAD + KV_SIZE_CALL_TAIL,
        KV_SIZE_CALL_HEAD + "planner_kv_unified,\n" + KV_PAD + "false, planner_type_k, planner_type_v) +", 1)
    _assert_witnessed(hpp, mutated, kv_size_for_layer_violations, "without forwarding planner_swa_full",
                      "kv_size_for_layer stops forwarding planner_swa_full")


def test_mutation_kv_size_for_layer_stops_forwarding_the_types_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(KV_SIZE_CALL_TAIL, "planner_swa_full, GGML_TYPE_F16, GGML_TYPE_F16) +", 1)
    _assert_witnessed(hpp, mutated, kv_size_for_layer_violations, "without forwarding the plan's K and V types",
                      "kv_size_for_layer stops forwarding the plan's types")


def test_mutation_stale_comment_reappears_is_witnessed() -> None:
    hpp = UNIFIED_CACHE_HPP.read_text()
    mutated = hpp.replace(
        "// n_seq_max scales the window of a unified stream; it used to be\n",
        "// with n_seq_max=1. n_seq_max scales the window of a unified stream; it used to be\n", 1)
    _assert_witnessed(hpp, mutated, lambda s: stale_comment_violations(s, ""),
                      "stale 'with n_seq_max=1' comment", "stale comment reappears")


def test_mutation_stale_cpp_comment_reappears_is_witnessed() -> None:
    # Mirrors the .hpp witness above for the .cpp half of
    # stale_comment_violations() -- only the .hpp half had a mutation
    # witness before this commit, so the .cpp half's marker string could
    # have gone dead (matched nothing) unnoticed.
    cpp = UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace(
        "// llama.cpp-3aos: kv_bytes_for_layer() already returns 0 for a\n",
        "// n_seq_max=1-only deferral rationale, superseded.\n"
        "// llama.cpp-3aos: kv_bytes_for_layer() already returns 0 for a\n", 1)
    _assert_witnessed(cpp, mutated, lambda s: stale_comment_violations("", s),
                      "stale 'n_seq_max=1-only' deferral rationale", "stale cpp comment reappears")


def test_mutation_next_kv_info_n_seq_max_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"[ \t]*next_kv_info\.n_seq_max\s*=\s*n_seq_max;\n", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, transaction_body_violations, "never sets next_kv_info.n_seq_max",
                      "next_kv_info.n_seq_max dropped")


def test_mutation_next_kv_info_kv_unified_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"[ \t]*next_kv_info\.kv_unified\s*=\s*kv_unified;\n", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, transaction_body_violations, "never sets next_kv_info.kv_unified",
                      "next_kv_info.kv_unified dropped")


def test_mutation_next_plan_kv_unified_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"[ \t]*next_plan\.planner_kv_unified\s*=\s*kv_unified;\n", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, transaction_body_violations, "never sets next_plan.planner_kv_unified",
                      "next_plan.planner_kv_unified dropped")


def test_mutation_next_kv_info_swa_full_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"[ \t]*next_kv_info\.swa_full\s*=\s*swa_full;\n", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, transaction_body_violations, "never sets next_kv_info.swa_full",
                      "next_kv_info.swa_full dropped")


def test_mutation_next_plan_swa_full_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"[ \t]*next_plan\.planner_swa_full\s*=\s*swa_full;\n", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, transaction_body_violations, "never sets next_plan.planner_swa_full",
                      "next_plan.planner_swa_full dropped")


def test_mutation_cparams_swa_full_not_recorded_is_witnessed() -> None:
    src = LLAMA_CONTEXT_CPP.read_text()
    mutated = re.sub(r"[ \t]*cparams\.swa_full\s*=\s*params\.swa_full;\n", "", src, count=1)
    _assert_witnessed(src, mutated, llama_context_swa_full_violations,
                      "cparams.swa_full is not assigned from params.swa_full", "cparams.swa_full assignment dropped")


def test_mutation_runtime_context_fn_drops_swa_full_is_witnessed() -> None:
    src = LLAMA_CONTEXT_CPP.read_text()
    # Replace the forwarded field with a literal at ONE call site -- the
    # check must fail if ANY site stops forwarding the real value.
    mutated = re.sub(r"(runtime_context_fn\([^;]*?)cparams\.swa_full", r"\1false", src, count=1)
    _assert_witnessed(src, mutated, llama_context_swa_full_violations,
                      "cparams.swa_full is not forwarded to runtime_context_fn",
                      "runtime_context_fn call site stops forwarding cparams.swa_full")


def test_mutation_probe_fn_drops_swa_full_is_witnessed() -> None:
    src = LLAMA_CONTEXT_CPP.read_text()
    mutated = re.sub(r"(probe_fn\([^;]*?)cparams\.swa_full", r"\1false", src, count=1)
    _assert_witnessed(src, mutated, llama_context_swa_full_violations,
                      "cparams.swa_full is not forwarded to probe_fn",
                      "probe_fn call site stops forwarding cparams.swa_full")


def test_mutation_cache_key_swa_full_dropped_is_witnessed() -> None:
    src = LLAMA_CONTEXT_CPP.read_text()
    mutated = re.sub(r"[ \t]*cache_key\.swa_full\s*=\s*cparams\.swa_full;\n", "", src, count=1)
    _assert_witnessed(src, mutated, llama_context_swa_full_violations,
                      "cache_key.swa_full is not assigned from cparams.swa_full", "cache_key.swa_full dropped")


def test_mutation_planner_assignments_reordered_after_update_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    before = (
        "    next_plan.planner_n_ctx      = n_ctx;\n"
        "    next_plan.planner_n_ubatch   = next_kv_info.n_ubatch;\n"
        "    next_plan.planner_n_seq_max  = n_seq_max;\n"
        "    next_plan.planner_kv_unified = kv_unified;\n"
        "    next_plan.planner_swa_full   = swa_full;\n"
        "    next_plan.update_runtime_kv_sizes(n_ctx, next_kv_info.kv_bytes_per_layer(), next_kv_info.kv_bytes_per_swa_layer());\n"
    )
    after = (
        "    next_plan.update_runtime_kv_sizes(n_ctx, next_kv_info.kv_bytes_per_layer(), next_kv_info.kv_bytes_per_swa_layer());\n"
        "    next_plan.planner_n_ctx      = n_ctx;\n"
        "    next_plan.planner_n_ubatch   = next_kv_info.n_ubatch;\n"
        "    next_plan.planner_n_seq_max  = n_seq_max;\n"
        "    next_plan.planner_kv_unified = kv_unified;\n"
        "    next_plan.planner_swa_full   = swa_full;\n"
    )
    mutated = cpp.replace(before, after, 1)
    _assert_witnessed(cpp, mutated, transaction_body_violations,
                      "is not set before next_plan.update_runtime_kv_sizes() consumes it",
                      "planner_* assignments moved after update_runtime_kv_sizes()")


def test_mutation_n_embd_k_gqa_reverts_to_layer0_form_is_witnessed() -> None:
    src = LLAMA_MODEL_CPP.read_text()
    # Whitespace-tolerant: clang-format column-aligns adjacent `=` signs, so
    # the exact spacing here drifts with whatever sibling assignment sits
    # next to it.
    mutated = re.sub(r"inventory\.n_embd_k_gqa(\s*)=\s*hparams\.n_embd_k_gqa_max\(\);",
                     r"inventory.n_embd_k_gqa\1= hparams.n_embd_k_gqa();", src, count=1)
    _assert_witnessed(src, mutated, n_embd_gqa_max_violations,
                      "inventory.n_embd_k_gqa is not assigned from hparams.n_embd_k_gqa_max()",
                      "n_embd_k_gqa reverts to the layer-0 (non-_max) accessor")


def test_mutation_n_embd_v_gqa_reverts_to_layer0_form_is_witnessed() -> None:
    src = LLAMA_MODEL_CPP.read_text()
    mutated = re.sub(r"inventory\.n_embd_v_gqa(\s*)=\s*hparams\.n_embd_v_gqa_max\(\);",
                     r"inventory.n_embd_v_gqa\1= hparams.n_embd_v_gqa();", src, count=1)
    _assert_witnessed(src, mutated, n_embd_gqa_max_violations,
                      "inventory.n_embd_v_gqa is not assigned from hparams.n_embd_v_gqa_max()",
                      "n_embd_v_gqa reverts to the layer-0 (non-_max) accessor")


# ---------------------------------------------------------------------------
# llama.cpp-17ea: runtime KV admission wiring. The residency decisions are
# pinned numerically by test-kv-runtime-demotion; what that host test cannot
# see is whether the transaction and the tiered KV allocator are wired to
# them, so these pin the wiring on the source.
# ---------------------------------------------------------------------------

TIERED_KV_ALLOC_SIGNATURE = "static ggml_backend_buffer_t tiered_kv_buft_alloc_buffer"
HOST_KV_REFUSAL = "and be read by device kernels over PCIe; refusing."


def strip_comments(text: str) -> str:
    """Drop // and /* */ comments, keeping string and char literals intact."""
    out: list[str] = []
    state = "code"
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if ch in "\"'":
                state = "string" if ch == '"' else "char"
            out.append(ch)
        elif state == "line":
            if ch == "\n":
                state = "code"
                out.append(ch)
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        else:
            out.append(ch)
            quote = '"' if state == "string" else "'"
            if ch == "\\":
                out.append(nxt)
                i += 2
                continue
            if ch == quote:
                state = "code"
        i += 1
    return "".join(out)


def runtime_kv_admission_violations(source: str) -> list[str]:
    body = function_or_none(source, TRANSACTION_SIGNATURE)
    if body is None:
        return ["the runtime-context transaction is missing"]
    code = strip_comments(body)
    found: list[str] = []

    if not re.search(r"kv_residency_needs_refit\(\s*published_shape\s*,\s*next_shape\s*,\s*ctx->runtime_kv_admitted\s*\)",
                     code):
        found.append("the re-fit trigger does not receive ctx->runtime_kv_admitted")

    sets = [m.start() for m in re.finditer(r"runtime_kv_admitted\s*=\s*true\s*;", strip_comments(source))]
    # moua L4: the publish tail drops the context's earlier published section after the flag and before the
    # return. The plan is already live there and the drop cannot refuse the transaction (a failed drop reaches the
    # caller as EFFECT_FAILED), so it is the one statement allowed between the flag and the return.
    tail = re.search(r"ctx->runtime_kv_admitted\s*=\s*true\s*;\s*"
                     r"(?:ggml_sycl_published_section_set\(\s*ctx\s*,\s*nullptr\s*\)\s*;\s*)?"
                     r"return\s+ggml_sycl_txn_result::ACCEPTED\s*;\s*}\s*$",
                     code)
    if not sets:
        found.append("runtime_kv_admitted is never set true")
    elif len(sets) != 1 or tail is None:
        found.append("runtime_kv_admitted is set true somewhere other than the publish tail")

    refit = re.search(r"plan_runtime_kv_residency\(in\)(.*?)rebuild_runtime_per_device_vram\(\)", code, re.S)
    if refit is None or "next_plan.refresh_layer_block_kv_devices();" not in refit.group(1):
        found.append("the re-fit does not refresh the layer blocks' KV owners")
    demoted = re.search(r"next_plan\s*=\s*std::move\(demoted_plan\);(.*?)replan_ok\s*=\s*true;", code, re.S)
    if demoted is None or "next_plan.refresh_layer_block_kv_devices();" not in demoted.group(1):
        found.append("the budget-path demotion does not refresh the layer blocks' KV owners")

    if re.search(r"ggml_sycl_largest_fitting_n_ctx\(", code):
        found.append("a -c hint is not derived from the live KV headroom (ggml_sycl_largest_fitting_n_ctx_live)")
    return found


def tiered_kv_refusal_order_violations(source: str) -> list[str]:
    body = function_or_none(source, TIERED_KV_ALLOC_SIGNATURE)
    if body is None:
        return ["the tiered KV allocator is missing"]
    code = strip_comments(body)
    found: list[str] = []
    refusal = code.find(HOST_KV_REFUSAL)
    commit = code.find("mgr = staged;")
    if refusal < 0 or commit < 0:
        return ["the host-KV refusal or the tier manager commit is missing"]
    before = code[:commit]
    if re.search(r"\bmgr\.(configure_from_plan|configure_with_weights|compute_region_layout)\(", before):
        found.append("the device's tier manager is configured before the host-KV refusal")
    for side_effect in ("host_zone_grow(", "ggml_sycl_log_load_summary(device, planned_kv_device"):
        at = code.find(side_effect)
        if at < 0 or at < refusal or at < commit:
            found.append(f"{side_effect} runs before the host-KV refusal decides")
    if refusal > commit:
        found.append("the tier manager is committed before the host-KV refusal decides")
    return found


def test_runtime_kv_admission_wiring() -> None:
    assert runtime_kv_admission_violations(GGML_SYCL_CPP.read_text()) == []


def test_tiered_kv_refusal_has_no_side_effects() -> None:
    assert tiered_kv_refusal_order_violations(GGML_SYCL_CPP.read_text()) == []


def test_mutation_admitted_flag_never_set_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"\n\s*ctx->runtime_kv_admitted\s*=\s*true;", "", cpp, count=1)
    _assert_witnessed(cpp, mutated, runtime_kv_admission_violations, "runtime_kv_admitted is never set true",
                      "the publish tail no longer sets runtime_kv_admitted")


def test_mutation_admitted_flag_set_early_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"\n(\s*)ctx->runtime_kv_admitted\s*=\s*true;", "", cpp, count=1)
    mutated = mutated.replace("    bool   kv_was_demoted        = false;\n",
                              "    bool   kv_was_demoted        = false;\n    ctx->runtime_kv_admitted = true;\n", 1)
    _assert_witnessed(cpp, mutated, runtime_kv_admission_violations,
                      "runtime_kv_admitted is set true somewhere other than the publish tail",
                      "runtime_kv_admitted set before the transaction can still refuse")


def test_mutation_refit_ignores_admission_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = re.sub(r"(kv_residency_needs_refit\(\s*published_shape\s*,\s*next_shape\s*,\s*)ctx->runtime_kv_admitted",
                     r"\1false", cpp, count=1)
    _assert_witnessed(cpp, mutated, runtime_kv_admission_violations,
                      "the re-fit trigger does not receive ctx->runtime_kv_admitted", "trigger passed a constant")


def test_mutation_refit_refresh_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TRANSACTION_SIGNATURE)
    at = body.index("plan_runtime_kv_residency(in)")
    new_body = body[:at] + body[at:].replace("next_plan.refresh_layer_block_kv_devices();\n", "", 1)
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), runtime_kv_admission_violations,
                      "the re-fit does not refresh the layer blocks' KV owners", "re-fit refresh dropped")


def test_mutation_budget_path_refresh_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TRANSACTION_SIGNATURE)
    at = body.index("next_plan = std::move(demoted_plan);")
    new_body = body[:at] + body[at:].replace("next_plan.refresh_layer_block_kv_devices();\n", "", 1)
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), runtime_kv_admission_violations,
                      "the budget-path demotion does not refresh the layer blocks' KV owners",
                      "budget-path refresh dropped")


def test_mutation_budget_hint_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("ggml_sycl_largest_fitting_n_ctx_live(next_plan, next_kv_info, -1, admitted_kv, ctx->device)",
                          "ggml_sycl_largest_fitting_n_ctx(next_plan, next_kv_info, -1, 0, 0)", 1)
    _assert_witnessed(cpp, mutated, runtime_kv_admission_violations,
                      "a -c hint is not derived from the live KV headroom", "a hint bypasses the live headroom")


def test_mutation_tier_manager_configured_in_place_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("staged.configure_from_plan(", "mgr.configure_from_plan(", 1)
    _assert_witnessed(cpp, mutated, tiered_kv_refusal_order_violations,
                      "the device's tier manager is configured before the host-KV refusal",
                      "tier manager configured in place")


def test_mutation_host_zone_grown_before_refusal_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TIERED_KV_ALLOC_SIGNATURE)
    grow_at = body.index("    if (host_kv_bytes > 0 && plan_cache && plan_cache->host_zones_configured()) {")
    grow_end = body.index("\n    }\n", body.index("host_zone_grow(", grow_at)) + len("\n    }\n")
    grow = body[grow_at:grow_end]
    rest = body[:grow_at] + body[grow_end:]
    refusal_at = rest.index("    // Demoted KV belongs in the SYCL_KV_Host buffer type")
    new_body = rest[:refusal_at] + grow + "\n" + rest[refusal_at:]
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), tiered_kv_refusal_order_violations,
                      "host_zone_grow( runs before the host-KV refusal decides", "host KV zone grown before refusal")


# ---------------------------------------------------------------------------
# llama.cpp-17ea: one live KV headroom. test-kv-runtime-demotion case 21 pins
# kv_vram_available() itself, but its inputs are constants; what makes it the
# admission number is that the transaction, the allocator and the -c hints all
# reach it through unified_cache_kv_vram_available(), and that function keeps
# the has-arena branch. Those call sites are pinned here. The transaction's
# re-fit, the -c hints and the PP MoE ring's admission read it through one
# helper, ggml_sycl_kv_capacity_live(), which adds back what the KV replaces.
# ---------------------------------------------------------------------------

KV_DEMOTION_HPP = ROOT / "ggml/src/ggml-sycl/kv-runtime-demotion.hpp"
KV_HEADROOM_SIGNATURE = "size_t unified_cache_kv_vram_available("
KV_WEIGHT_CAPACITY_SIGNATURE = "size_t unified_cache_kv_weight_capacity("
LIVE_HINT_SIGNATURE = "static uint32_t ggml_sycl_largest_fitting_n_ctx_live"
KV_CAPACITY_SIGNATURE = "static size_t ggml_sycl_kv_capacity_live"
TRY_DEMOTE_SIGNATURE = "static bool ggml_sycl_try_demote_runtime_kv"
# The budget path's demotion input, built for try_demote and for its host-room refusal's -c (Inkling Task 31b).
DEMOTION_INPUT_SIGNATURE = "static ggml_sycl::kv_demotion_input ggml_sycl_runtime_kv_demotion_input"
CTX_HINT_SIGNATURE = "static std::string ggml_sycl_all_vram_ctx_hint"
HOST_ROOM_REFUSAL_SIGNATURE = "static void ggml_sycl_log_kv_host_room_refusal("
LLAMA_CONTEXT_CTOR_SIGNATURE = "llama_context::llama_context("
RESYNC_SIGNATURE = "sched_reserve_result llama_context::sycl_publish_runtime_context(bool flash_attn)"
PLAN_OWNED_BLOCK = "if (kv_plan && kv_geometry.valid()) {"
MODE_IS_GLOBAL_SIGNATURE = "bool unified_cache_mode_is_global()"
ANNOUNCE_LAMBDA = "auto announce_kv_host_demotions = [&](const ggml_sycl::placement_plan & final_plan) {"
OVERFLOW_WARN = re.compile(r'GGML_LOG_WARN\(\s*"\[SYCL-PLAN\] KV overflow')
CHANGED_BRANCH = re.compile(r"if\s*\(\s*!probe_mode\s*&&\s*ggml_sycl::kv_device_residency_changed\(\s*"
                            r"final_plan\.load_kv_device\s*,\s*current->plan->kv_device\s*,\s*"
                            r"final_plan\.kv_device\s*,\s*rec\.device\s*\)\s*\)\s*\{")


def kv_headroom_wiring_violations(sycl_cpp: str, cache_cpp: str) -> list[str]:
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    if not re.search(r"in\.available\.push_back\(\s*ggml_sycl_kv_capacity_live\(\s*next_plan\s*,\s*device\s*,", txn):
        found.append("the transaction's in.available is not the live KV headroom")

    capacity = strip_comments(function(sycl_cpp, KV_CAPACITY_SIGNATURE))
    if "ggml_sycl::unified_cache_kv_vram_available(" not in capacity:
        found.append("the KV capacity helper does not read the live KV headroom")
    elif not re.search(r"unified_cache_kv_vram_available\(\s*device\s*,\s*plan\.multi_device\s*\)", capacity):
        found.append("the KV capacity helper's KV headroom is not asked for the plan's multi_device")

    alloc = strip_comments(function(sycl_cpp, TIERED_KV_ALLOC_SIGNATURE))
    caps = re.findall(r"\bkv_vram_cap\s*=(?!=)([^;]*);", alloc)
    if len(caps) != 1 or "ggml_sycl::unified_cache_kv_vram_available(" not in caps[0]:
        found.append("the allocator's kv_vram_cap is not the live KV headroom")
    elif not re.search(r"unified_cache_kv_vram_available\(\s*device\s*,\s*kv_multi_device\s*\)", caps[0]) or \
            not re.search(r"\bkv_multi_device\s*=\s*lifecycle_owner\s*&&\s*lifecycle_owner->plan\s*&&\s*"
                          r"lifecycle_owner->plan->multi_device\s*;", alloc):
        found.append("the allocator's KV headroom is not asked for the plan's multi_device")
    # The owner walk, from layer_owner's declaration (alignment whitespace free) to the backstop; empty when either
    # end is missing, so the claim below fails instead of reading a slice of the wrong text.
    owner_decl = re.search(r"std::vector<int>\s+layer_owner\(", alloc)
    counted_end = alloc.find("kv_admission_mismatch(")
    counted = alloc[owner_decl.start():counted_end] if owner_decl and counted_end > owner_decl.start() else ""
    if not re.search(r"kv_buffer_layer_owner\([^;]*,\s*kv_host_val\s*==\s*1\s*\)\s*;", counted):
        found.append("planned_device_bytes does not count GGML_SYCL_KV_HOST=1 as host-owned")
    backstop = re.search(r"if\s*\(\s*ggml_sycl::kv_admission_mismatch\(\s*planned_device_bytes\s*,\s*kv_vram_cap\s*\)"
                         r"\s*\)\s*\{[^{}]*return\s+nullptr\s*;", alloc)
    # The backstop runs after the tier manager is configured for this buffer (it counts each layer at the size this
    # buffer allocates, llama.cpp-8ecj), under the flag the plan-owned block sets on every planned allocation.
    block = alloc.find(PLAN_OWNED_BLOCK)
    owned = alloc.find("runtime_plan_owned = true;")
    staged = alloc.find("ggml_sycl::kv_tier_manager staged = mgr;")
    guard = alloc.find("if (runtime_plan_owned) {")
    if backstop is None:
        found.append("the allocator's kv_admission_mismatch backstop is missing or does not refuse")
    elif block < 0 or not block < owned < staged < guard < backstop.start() or \
            re.search(r"\breturn\s+nullptr\b|\bgoto\b", alloc[block:backstop.start()]):
        found.append("the allocator's backstop is not reached on every planned allocation")
    if re.search(r"runtime_kv_plan\.kv_device\[[^\]]*\]\s*=\s*-1", alloc):
        found.append("the allocator demotes device-planned KV itself")

    live = strip_comments(function(sycl_cpp, LIVE_HINT_SIGNATURE))
    if not re.search(r"ggml_sycl_kv_capacity_live\(\s*plan\s*,\s*d\s*,\s*admitted\s*,\s*ring_device\s*,\s*false\s*\)", live):
        found.append("the -c hint does not read the live KV headroom")

    if not re.search(r"if\s*\(\s*next_plan\.multi_device\s*&&\s*next_plan\.devices\.size\(\)\s*>\s*1\s*&&\s*"
                     r"ggml_sycl::unified_cache_mode_is_global\(\)\s*\)\s*\{", txn) or \
            "uses device 0's free VRAM as every device's KV headroom" not in txn:
        found.append("GLOBAL cache mode with a multi-device plan is not warned about")
    elif not re.search(r"static\s+std::atomic<bool>\s+(\w+)\s*\{\s*false\s*\}\s*;\s*if\s*\(\s*!\1\.exchange\(\s*true\s*\)"
                       r"\s*\)\s*\{\s*GGML_LOG_WARN\(\s*\"\[SYCL-PLAN\] GGML_SYCL_UNIFIED_CACHE_MODE=global", txn):
        found.append("the GLOBAL multi-device warning is not one-shot across threads")
    is_global = function_or_none(cache_cpp, MODE_IS_GLOBAL_SIGNATURE)
    if is_global is None or not re.search(r"return\s+get_effective_mode\(\)\s*==\s*unified_cache_mode::GLOBAL\s*;",
                                          strip_comments(is_global)):
        found.append("unified_cache_mode_is_global does not read the effective cache mode")

    probe_calls = re.findall(r"ggml_sycl_run_runtime_context_transaction\(([^;]*)\);", strip_comments(sycl_cpp))
    if not any(re.search(r",\s*true\s*,\s*out\s*$", c) for c in probe_calls):
        found.append("the probe does not run the transaction body")

    body = function_or_none(cache_cpp, KV_HEADROOM_SIGNATURE)
    if body is None:
        return found + ["unified_cache_kv_vram_available is missing"]
    code = strip_comments(body)
    if not re.search(r"return\s+kv_vram_available\(\s*has_arena\s*,\s*has_arena\s*\?\s*cache->zone_available\("
                     r"\s*vram_zone_id::KV\s*\)\s*:\s*0\s*,\s*has_arena\s*\?\s*0\s*:", code):
        found.append("unified_cache_kv_vram_available lost its has-arena branch")
    if re.search(r"==\s*0\s*\)", code):
        found.append("unified_cache_kv_vram_available falls back to the budget when the KV zone reads 0")
    if "get_unified_cache_for_device(" in code:
        found.append("unified_cache_kv_vram_available can create a cache (under g_tensor_inventory_mutex)")
    for sig, name in ((KV_HEADROOM_SIGNATURE, "unified_cache_kv_vram_available"),
                      (KV_WEIGHT_CAPACITY_SIGNATURE, "unified_cache_kv_weight_capacity")):
        fn = function_or_none(cache_cpp, sig)
        if fn is None or not re.search(r"kv_reads_device_arena\(\s*multi_device\s*,\s*get_effective_mode\(\)\s*==\s*"
                                       r"unified_cache_mode::GLOBAL\s*\)", strip_comments(fn)):
            found.append(f"{name} does not apply the multi-device GLOBAL special case")
    return found


def kv_overflow_announcement_violations(sycl_cpp: str) -> list[str]:
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    refit = re.search(r"plan_runtime_kv_residency\(in\)(.*?)rebuild_runtime_per_device_vram\(\)", txn, re.S)
    if refit is None:
        return ["the re-fit is missing"]
    if not re.search(r"load_it\s*=\s*next_plan\.load_kv_device\.find\(", txn) or \
            "next_plan.kv_device = next_plan.load_kv_device;" not in refit.group(1):
        found.append("the re-fit does not restart from the load residency")

    # The one overflow WARN lives in the announcement, in the branch taken only
    # when that device's residency changed; the other branch is INFO.
    if ANNOUNCE_LAMBDA not in txn:
        return found + ["the announcement is missing"]
    lam_at = txn.index(ANNOUNCE_LAMBDA)
    lam = function(txn, ANNOUNCE_LAMBDA)
    warns = [m.start() for m in OVERFLOW_WARN.finditer(txn)]
    if len(warns) != 1 or not lam_at < warns[0] < lam_at + len(lam):
        found.append("a KV overflow WARN is logged outside the announcement")
    branch = CHANGED_BRANCH.search(lam)
    if branch is None:
        found.append("the overflow WARN is not gated on that device's residency changing")
    else:
        changed = function(lam[branch.start():], branch.group(0))
        rest = lam[branch.start() + len(changed):]
        other = function(rest, "else") if re.match(r"\s*else\s*\{", rest) else ""
        if len(OVERFLOW_WARN.findall(changed)) != 1 or len(OVERFLOW_WARN.findall(lam)) != 1 or \
                "GGML_LOG_WARN(" in other or "GGML_LOG_INFO(" not in other:
            found.append("the overflow WARN is not confined to the changed-residency branch")

    # The announcement does not compute the -c hint: each record's hint is
    # read where the record is made, before the publish tail moves the
    # headroom.
    if re.search(r"ggml_sycl_largest_fitting_n_ctx_live\(|ggml_sycl_all_vram_ctx_hint\(", lam):
        found.append("the announcement computes the -c hint after publication")
    budget_at = txn.find("ggml_sycl_try_demote_runtime_kv(")
    budget_end = txn.find("next_plan = std::move(demoted_plan);", budget_at)
    budget = txn[budget_at:budget_end] if 0 <= budget_at < budget_end else ""
    hint = r"ggml_sycl_all_vram_ctx_hint\("
    if len(re.findall(hint, txn)) != 2 or len(re.findall(hint, refit.group(1))) != 1 or \
            len(re.findall(hint, budget)) != 1:
        found.append("a demotion record's -c hint is not taken where the record is made")
    # ...from the live all-VRAM fit computed for that record, and never
    # overwritten afterwards.
    fit = r"const\s+uint32_t\s+fits\s*=\s*ggml_sycl_largest_fitting_n_ctx_live\("
    for region in (refit.group(1), budget):
        if len(re.findall(r"ggml_sycl_largest_fitting_n_ctx_live\(", region)) != 1 or not re.search(fit, region):
            found.append("a demotion record's -c hint is not computed from the live fit in its region")
            break
        if not re.search(r"ggml_sycl_all_vram_ctx_hint\(\s*fits\s*\)", region):
            found.append("a demotion record's -c hint is not the fit computed for it")
            break
    # Whitelists, not blacklists of writes. The record vector appears exactly
    # four times: its declaration, the re-fit's and the budget path's
    # push_back(, and the announcement's range-for. ctx_hint appears exactly
    # twice: the field declaration and the announcement's .c_str() read. Any
    # other mention fires, even a harmless read -- deliberately, so no write
    # that names the vector or the field (+=, assign(), clear(), an alias,
    # swap, emplace_back, passing it to a helper) gets by. Record-level writes
    # that name neither (whole-record assignment, a structured binding) are
    # out of scope.
    vec = [m.start() for m in re.finditer(r"\bkv_host_demotions\b", txn)]
    if len(vec) != 4 or not re.match(r"kv_host_demotions\s*;", txn[vec[0]:]) or \
            not all(txn.startswith("kv_host_demotions.push_back(", v) for v in vec[1:3]) or \
            not lam_at <= vec[3] < lam_at + len(lam) or not re.search(r":\s*$", txn[:vec[3]]):
        found.append("the demotion records are used outside their two appends and the announcement")
    uses = list(re.finditer(r"\bctx_hint\b", txn))
    decl = re.search(r"std::string\s+ctx_hint\s*;", txn)
    if len(uses) != 2 or decl is None or uses[0].start() != decl.start() + decl.group(0).index("ctx_hint") or \
            not lam_at <= uses[1].start() < lam_at + len(lam) or \
            not re.match(r"ctx_hint\s*\.\s*c_str\(\s*\)", txn[uses[1].start():]):
        found.append("a demotion record's -c hint is used outside its record and its announcement")

    # Announced once per exit that accepts: at the probe's exit after its ring
    # rollback, and after a successful publish. Never before a refusal.
    calls = list(re.finditer(r"\bannounce_kv_host_demotions\(([^;]*)\);", txn))
    exits = [m.start() for m in re.finditer(r"\breturn\s+(?:(?:refuse|busy)\(|ggml_sycl_txn_result::(?:REFUSED|BUSY)\b)",
                                            txn)]
    rollback = txn.find("if (!rollback_ok) {")
    cas = txn.find("if (!ggml_sycl::lifecycle_replace_placement_plan(current, immutable)) {")
    published = txn.find("ggml_sycl_publish_prepared_plan_locked(prepared_publication);")
    probe_accept = txn.find("return ggml_sycl_txn_result::ACCEPTED;")
    probe = [m.start() for m in calls if m.group(1).strip() == "next_plan"]
    publish = [m.start() for m in calls if m.group(1).strip() == "*immutable->plan"]
    if min(rollback, cas, published, probe_accept) < 0:
        found.append("an announcement anchor is missing (probe rollback, CAS, publication or probe acceptance)")
    elif len(calls) != 2 or len(probe) != 1 or len(publish) != 1:
        found.append("the demotions are not announced exactly once per accepting exit")
    elif not rollback < probe[0] < probe_accept or any(probe[0] < e < probe_accept for e in exits) or \
            not cas < published < publish[0] or any(e > publish[0] for e in exits):
        found.append("the demotions can be announced before a refusal")
    return found


def kv_publish_order_violations(ctx_cpp: str) -> list[str]:
    found: list[str] = []
    ctor = strip_comments(function(ctx_cpp, LLAMA_CONTEXT_CTOR_SIGNATURE))
    publish = ctor.find("sycl_publish_runtime_context(cparams.flash_attn);")
    memory = ctor.find("memory.reset(model.create_memory(")
    ladder = ctor.find("sycl_select_auto_ubatch(")
    if min(publish, memory, ladder) < 0 or not publish < memory < ladder:
        found.append("a backend's first publish can run after the context's KV is allocated")
    resync = strip_comments(function(ctx_cpp, RESYNC_SIGNATURE))
    skips = re.findall(r"if\s*\(([^)]*)\)\s*\{\s*continue;", resync)
    if skips != ["owner.model_id == 0 || owner.load_txn_id == 0"] or resync.count("continue;") != 1:
        found.append("the constructor's publish can skip one SYCL backend of a context")
    return found


def kv_demotion_message_violations(sycl_cpp: str) -> list[str]:
    found: list[str] = []
    demote = strip_comments(function(sycl_cpp, TRY_DEMOTE_SIGNATURE))
    builder = function_or_none(sycl_cpp, DEMOTION_INPUT_SIGNATURE)
    if builder is None or "ggml_sycl_runtime_kv_demotion_input(plan, host_room)" not in demote or \
            not re.search(r"kv_demotion_in\.demote_swa\s*=\s*true\s*;", strip_comments(builder)):
        found.append("the budget-path demotion never demotes SWA")
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    if "Largest all-VRAM context is about -c %u" in txn:
        found.append("a demotion WARN prints the -c hint unguarded")
    hint = function_or_none(sycl_cpp, CTX_HINT_SIGNATURE)
    if hint is None or "fits >= 256" not in strip_comments(hint):
        found.append("the -c hint helper does not drop an answer of 0")
    # Inkling Task 31b: the host-room refusal names the context's whole KV and the share the host tier must take, and
    # a device only when one was fitted (no "device -1").
    refusal = function_or_none(sycl_cpp, HOST_ROOM_REFUSAL_SIGNATURE)
    refusal = strip_comments(refusal) if refusal is not None else ""
    if "the KV for n_ctx=%u is %.1f MB, " not in refusal or not re.search(r"\bkv_bytes\s*/\s*mb\b", refusal):
        found.append("the host-room refusal does not name the context's whole KV")
    if "of which %.1f MB must go to the host tier" not in refusal or \
            not re.search(r"\bhost_bytes\s*/\s*mb\b", refusal):
        found.append("the host-room refusal does not name the host tier's share of the KV")
    if not re.search(r"if\s*\(\s*device\s*>=\s*0\s*\)", refusal):
        found.append("the host-room refusal can name device -1")
    over = re.search(r"const\s+bool\s+plan_over_budget\s*=\s*replan_reason\s*==\s*"
                     r"ggml_sycl::moe_mmid_runtime_reason::BUDGET_EXCEEDED\s*;", txn)
    if over is None or not re.search(r"if\s*\(\s*plan_over_budget\s*\)\s*\{\s*const\s+uint32_t\s+fits\s*=", txn):
        found.append("the budget refusal quotes -c for a constraint -c does not cure")
    if not re.search(r"runtime KV update rejected: %s \(%s\)", txn):
        found.append("the budget refusal does not name its constraint")
    alloc = strip_comments(function(sycl_cpp, TIERED_KV_ALLOC_SIGNATURE))
    if "Reduce -c" in alloc:
        found.append("the allocator backstop blames the context size")
    override = re.search(r"const\s+bool\s+host_kv_override\s*=([^;]*);", alloc)
    if override is None or "kv_hot_layers_override_active(" not in override.group(1) or \
            not re.search(r"^\s*kv_host_val\s*==\s*1\s*\|\|\s*\(\s*!kv_plan\s*&&\s*\(", override.group(1)):
        found.append("the HOT_* overrides are read by presence or license host layers under a plan")
    return found


def test_kv_headroom_wiring() -> None:
    assert kv_headroom_wiring_violations(GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


def test_kv_overflow_announcement() -> None:
    assert kv_overflow_announcement_violations(GGML_SYCL_CPP.read_text()) == []


def test_kv_publish_order() -> None:
    assert kv_publish_order_violations(LLAMA_CONTEXT_CPP.read_text()) == []


def test_kv_demotion_messages() -> None:
    assert kv_demotion_message_violations(GGML_SYCL_CPP.read_text()) == []


def _headroom_checker(cache_cpp: str):
    return lambda sycl_cpp: kv_headroom_wiring_violations(sycl_cpp, cache_cpp)


def _cache_checker(sycl_cpp: str):
    return lambda cache_cpp: kv_headroom_wiring_violations(sycl_cpp, cache_cpp)


def test_mutation_headroom_reverts_to_zero_means_no_arena_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, KV_HEADROOM_SIGNATURE)
    old = body[:body.index("{") + 1] + """
    size_t available = 0;
    if (vram_arena_enabled()) {
        auto * cache = get_unified_cache_for_device(device_id);
        if (cache && cache->arena_active()) {
            available = cache->zone_available(vram_zone_id::KV);
        }
    }
    if (available == 0) {
        available = unified_cache_available_for_compute(device_id);
    }
    return available;
}"""
    _assert_witnessed(cache, cache.replace(body, old, 1), _cache_checker(cpp),
                      "falls back to the budget when the KV zone reads 0", "cc1381a71's body reverted")


def test_mutation_allocator_inline_cap_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = re.sub(r"const size_t kv_vram_cap =\s*kv_host_val != 1 \? ggml_sycl::unified_cache_kv_vram_available\("
                     r"device, kv_multi_device\) : 0;", """size_t kv_vram_cap = 0;
    if (kv_host_val != 1) {
        if (ggml_sycl::vram_arena_enabled()) {
            auto * cache = ggml_sycl::get_unified_cache_for_device(device);
            if (cache && cache->arena_active()) {
                kv_vram_cap = cache->zone_available(ggml_sycl::vram_zone_id::KV);
            }
        }
        if (kv_vram_cap == 0) {
            kv_vram_cap = ggml_sycl::unified_cache_available_for_compute(device);
        }
    }""", cpp, count=1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "the allocator's kv_vram_cap is not the live KV headroom",
                      "the old inline cap restored")


def test_mutation_available_from_budgets_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("in.available.push_back(ggml_sycl_kv_capacity_live(next_plan, device, nullptr, ctx->device,\n"
                          "                                                              /*keep_draft_room=*/probe_mode));",
                          "in.available.push_back(next_plan.per_device_vram_budgets[device]);", 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "the transaction's in.available is not the live KV headroom",
                      "in.available pointed at per_device_vram_budgets")


def test_mutation_hint_bypasses_capacity_helper_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("ggml_sycl_kv_capacity_live(plan, d, admitted, ring_device, /*keep_draft_room=*/false)",
                          "ggml_sycl::unified_cache_kv_vram_available(d, plan.multi_device)", 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "the -c hint does not read the live KV headroom",
                      "the -c hint reads the zone directly, without what its KV replaces")


def test_mutation_backstop_removed_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("if (ggml_sycl::kv_admission_mismatch(planned_device_bytes, kv_vram_cap)) {",
                          "if (false) {", 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "backstop is missing or does not refuse",
                      "backstop disabled")


def test_mutation_backstop_bypassed_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cpp, TIERED_KV_ALLOC_SIGNATURE)
    at = body.index("    // Which model layers this buffer holds")
    new_body = body[:at] + "    if (kv_vram_cap > 0) {\n        return nullptr;\n    }\n" + body[at:]
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), _headroom_checker(cache),
                      "backstop is not reached on every planned allocation", "an early return ahead of the backstop")


def test_mutation_allocator_resize_restored_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("        kv_plan            = &runtime_kv_plan;",
                          "        runtime_kv_plan.kv_device[0] = -1;\n        kv_plan = &runtime_kv_plan;", 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "the allocator demotes device-planned KV itself",
                      "the allocator's own resize restored")


def test_mutation_headroom_creates_cache_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, KV_HEADROOM_SIGNATURE)
    new_body = body.replace("get_existing_cache_for_device(device_id)", "get_unified_cache_for_device(device_id)", 1)
    _assert_witnessed(cache, cache.replace(body, new_body, 1), _cache_checker(cpp), "can create a cache",
                      "the creating lookup restored")


def test_mutation_headroom_ignores_global_mode_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, KV_HEADROOM_SIGNATURE)
    new_body = re.sub(r"kv_reads_device_arena\(multi_device, get_effective_mode\(\) == unified_cache_mode::GLOBAL\)",
                      "true", body, count=1)
    _assert_witnessed(cache, cache.replace(body, new_body, 1), _cache_checker(cpp),
                      "unified_cache_kv_vram_available does not apply the multi-device GLOBAL special case",
                      "the GLOBAL special case dropped")


def test_mutation_weight_capacity_ignores_global_mode_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, KV_WEIGHT_CAPACITY_SIGNATURE)
    new_body = body.replace("get_effective_mode() == unified_cache_mode::GLOBAL",
                            "get_effective_mode() != unified_cache_mode::GLOBAL", 1)
    _assert_witnessed(cache, cache.replace(body, new_body, 1), _cache_checker(cpp),
                      "unified_cache_kv_weight_capacity does not apply the multi-device GLOBAL special case",
                      "the GLOBAL test inverted")


def test_mutation_global_multi_device_warning_dropped_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("next_plan.devices.size() > 1 && ggml_sycl::unified_cache_mode_is_global()",
                          "next_plan.devices.size() > 1 && false", 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "is not warned about", "the GLOBAL warning disabled")


def test_mutation_global_warning_not_one_shot_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    gate = "if (!global_multi_device_warned.exchange(true)) {"
    decl = "static std::atomic<bool> global_multi_device_warned{ false };\n"
    for label, mutated in (("every call warns", cpp.replace(gate, "if (true) {", 1)),
                           ("a plain static bool", cpp.replace(
                               decl + "        " + gate,
                               "static bool global_multi_device_warned = false;\n"
                               "        if (!global_multi_device_warned) {\n"
                               "            global_multi_device_warned = true;", 1))):
        _assert_witnessed(cpp, mutated, _headroom_checker(cache), "is not one-shot across threads", label)


def test_mutation_mode_is_global_inverted_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, MODE_IS_GLOBAL_SIGNATURE)
    new_body = body.replace("== unified_cache_mode::GLOBAL", "!= unified_cache_mode::GLOBAL", 1)
    _assert_witnessed(cache, cache.replace(body, new_body, 1), _cache_checker(cpp),
                      "does not read the effective cache mode", "the mode test inverted")


def test_mutation_headroom_global_inverted_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    body = function(cache, KV_HEADROOM_SIGNATURE)
    new_body = body.replace("get_effective_mode() == unified_cache_mode::GLOBAL",
                            "get_effective_mode() != unified_cache_mode::GLOBAL", 1)
    _assert_witnessed(cache, cache.replace(body, new_body, 1), _cache_checker(cpp),
                      "unified_cache_kv_vram_available does not apply the multi-device GLOBAL special case",
                      "the GLOBAL test inverted")


def test_mutation_headroom_multi_device_dropped_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    for old, expected in (("unified_cache_kv_vram_available(device, plan.multi_device)", "the KV capacity helper's"),
                          ("unified_cache_kv_vram_available(device, kv_multi_device)", "the allocator's"),
                          ("lifecycle_owner && lifecycle_owner->plan && lifecycle_owner->plan->multi_device;",
                           "the allocator's")):
        new = re.sub(r"\((device|d), [^)]*\)$", r"(\1, false)", old) if old.endswith(")") else "false;"
        _assert_witnessed(cpp, cpp.replace(old, new, 1), _headroom_checker(cache),
                          expected + " KV headroom is not asked for the plan's multi_device", f"{old} -> {new}")


def test_mutation_planned_bytes_ignore_kv_host_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    old = "false, device, kv_host_val == 1);\n            layer_bytes[l] = staged.kv_layer_size(l);"
    mutated = cpp.replace(old, old.replace("kv_host_val == 1", "false", 1), 1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache),
                      "planned_device_bytes does not count GGML_SYCL_KV_HOST=1 as host-owned",
                      "KV_HOST=1 ignored by the planned-bytes count")


def test_mutation_hot_overrides_or_plan_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("(!kv_plan &&\n         (hot_pct_env", "(!kv_plan ||\n         (hot_pct_env", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations,
                      "license host layers under a plan", "!kv_plan && turned into ||")


def test_mutation_announce_whole_plan_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = CHANGED_BRANCH.sub("if (!probe_mode && final_plan.kv_device != current->plan->kv_device) {", cpp, count=1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "the overflow WARN is not gated on that device's residency changing",
                      "every device announced when any device changed")


def test_mutation_announce_warn_unconditional_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    lam = function(cpp, ANNOUNCE_LAMBDA)
    w_at = lam.index("                GGML_LOG_WARN(")
    w_end = lam.index("rec.ctx_hint.c_str());\n", w_at) + len("rec.ctx_hint.c_str());\n")
    warn = lam[w_at:w_end]
    rest = lam[:w_at] + lam[w_end:]
    loop_end = rest.rindex("        }\n    }")
    new_lam = rest[:loop_end] + warn + rest[loop_end:]
    _assert_witnessed(cpp, cpp.replace(lam, new_lam, 1), kv_overflow_announcement_violations,
                      "the overflow WARN is not confined to the changed-residency branch",
                      "the WARN hoisted out of the changed-residency branch")


def test_mutation_announce_unchanged_branch_warns_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace('GGML_LOG_INFO(\n                    "[SYCL-PLAN] %sKV overflow %s on the host tier',
                          'GGML_LOG_WARN(\n                    "[SYCL-PLAN] %sKV overflow %s on the host tier', 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "the overflow WARN is not confined to the changed-residency branch",
                      "the unchanged branch raised to WARN")


PUBLISH_ANNOUNCE = "    announce_kv_host_demotions(*immutable->plan);\n"
REFUSAL_ANCHORS = (
    "    if (!replan_ok && (replan_reason ==",
    "    if (!ggml_sycl_check_nonfa_attn_scratch(",
    "    if (ring_replan_result == ggml_sycl_ring_replan_result::RELEASE_REFUSED) {",
    "    if (next->version == 0) {",
    "    if (!stable_mmid && mmid_route_reachable &&",
    "    if (!ggml_sycl::lifecycle_replace_placement_plan(current, immutable)) {",
)


def test_mutation_announce_before_each_refusal_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TRANSACTION_SIGNATURE)
    for anchor in REFUSAL_ANCHORS:
        rest = body.replace(PUBLISH_ANNOUNCE, "", 1)
        at = rest.index(anchor)
        new_body = rest[:at] + PUBLISH_ANNOUNCE + rest[at:]
        _assert_witnessed(cpp, cpp.replace(body, new_body, 1), kv_overflow_announcement_violations,
                          "the demotions can be announced before a refusal", f"announced before {anchor.strip()}")
        new_body = body[:body.index(anchor)] + PUBLISH_ANNOUNCE + body[body.index(anchor):]
        _assert_witnessed(cpp, cpp.replace(body, new_body, 1), kv_overflow_announcement_violations,
                          "announced exactly once per accepting exit", f"also announced before {anchor.strip()}")


def test_mutation_probe_announces_before_rollback_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TRANSACTION_SIGNATURE)
    call = "        announce_kv_host_demotions(next_plan);\n"
    rest = body.replace(call, "", 1)
    at = rest.index("        if (!rollback_ok) {")
    new_body = rest[:at] + call + rest[at:]
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), kv_overflow_announcement_violations,
                      "the demotions can be announced before a refusal", "probe announced before its rollback check")


def test_mutation_hint_computed_in_announcement_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace(" rec.ctx_hint.c_str());",
                          " ggml_sycl_all_vram_ctx_hint(ggml_sycl_largest_fitting_n_ctx_live(\n"
                          "                        final_plan, next_kv_info, rec.device, admitted_kv)).c_str());", 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "the announcement computes the -c hint after publication", "the hint computed at announce time")


def test_mutation_hint_taken_after_cas_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, TRANSACTION_SIGNATURE)
    extra = "    (void) ggml_sycl_all_vram_ctx_hint(0);\n"
    at = body.index(PUBLISH_ANNOUNCE)
    new_body = body[:at] + extra + body[at:]
    _assert_witnessed(cpp, cpp.replace(body, new_body, 1), kv_overflow_announcement_violations,
                      "is not taken where the record is made", "a hint taken after the CAS")


PROBE_EXIT = "\n    if (probe_mode) {\n        // llama.cpp-tsfl: every candidate check"


def test_mutation_hint_filled_after_ring_replan_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    record = ("fit.host_kv_bytes_added, cause,\n"
              "                                          ggml_sycl_all_vram_ctx_hint(fits) });")
    assert cpp.count(record) == 1
    mutated = cpp.replace(record, "fit.host_kv_bytes_added, cause, std::string() });", 1)
    assert cpp.count(PROBE_EXIT) == 1
    mutated = mutated.replace(PROBE_EXIT, "\n    for (kv_host_demotion & rec : kv_host_demotions) {\n"
                              "        rec.ctx_hint = ggml_sycl_all_vram_ctx_hint(0);\n    }" + PROBE_EXIT, 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations, "is not taken where the record is made",
                      "the re-fit hint filled by a loop after the ring re-plan")


def test_mutation_hint_overwritten_before_probe_exit_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    assert cpp.count(PROBE_EXIT) == 1
    mutated = cpp.replace(PROBE_EXIT, "\n    for (kv_host_demotion & rec : kv_host_demotions) {\n"
                          "        rec.ctx_hint = \" Largest all-VRAM context is about -c \" + std::to_string(\n"
                          "            ggml_sycl_largest_fitting_n_ctx_live(next_plan, next_kv_info, rec.device,\n"
                          "                                                 admitted_kv)) + \".\";\n"
                          "    }" + PROBE_EXIT, 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "is used outside its record and its announcement",
                      "every hint overwritten after the ring re-plan")


def _only(violations: list[str], expected: str, label: str) -> None:
    assert len(violations) == 1 and expected in violations[0], f"{label}: {violations!r}"


def test_mutation_hint_respelled_write_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    loop = "        for (const kv_host_demotion & rec : kv_host_demotions) {\n"
    assert cpp.count(loop) == 1
    mutated = cpp.replace(loop, loop + "            const_cast<kv_host_demotion &>(rec).ctx_hint.assign(\" x\");\n", 1)
    _only(kv_overflow_announcement_violations(mutated), "is used outside its record and its announcement",
          "ctx_hint.assign() in the announcement")


def test_mutation_third_record_emplaced_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    assert cpp.count(PROBE_EXIT) == 1
    mutated = cpp.replace(PROBE_EXIT, "\n    kv_host_demotions.emplace_back();" + PROBE_EXIT, 1)
    assert mutated != cpp
    _only(kv_overflow_announcement_violations(mutated), "used outside their two appends and the announcement",
          "a third record via emplace_back")


def test_mutation_record_vector_aliased_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    assert cpp.count(PROBE_EXIT) == 1
    mutated = cpp.replace(PROBE_EXIT, "\n    auto & v = kv_host_demotions;\n    v.push_back({});" + PROBE_EXIT, 1)
    _only(kv_overflow_announcement_violations(mutated), "used outside their two appends and the announcement",
          "a record appended through an alias")


def test_mutation_hint_ignores_its_fit_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    record = ("fit.host_kv_bytes_added, cause,\n"
              "                                          ggml_sycl_all_vram_ctx_hint(fits) });")
    assert cpp.count(record) == 1
    mutated = cpp.replace(record, record.replace("_ctx_hint(fits)", "_ctx_hint(0)"), 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations, "is not the fit computed for it",
                      "the re-fit hint quotes 0")


def test_mutation_hint_fit_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    fit = ("            const uint32_t fits = ggml_sycl_largest_fitting_n_ctx_live(\n"
           "                demoted_plan, next_kv_info, demoted_plan.device_id, admitted_kv, ctx->device);\n")
    assert cpp.count(fit) == 1
    mutated = cpp.replace(fit, "            const uint32_t fits = 0;\n", 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "is not computed from the live fit in its region", "the budget-path hint's fit replaced by 0")


def test_mutation_bare_refusal_after_announce_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    for result in ("REFUSED", "BUSY"):
        mutated = cpp.replace(PUBLISH_ANNOUNCE, PUBLISH_ANNOUNCE + "    if (!g_runtime_update_succeeded) {\n"
                              f"        return ggml_sycl_txn_result::{result};\n    }}\n", 1)
        _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                          "the demotions can be announced before a refusal", f"a bare {result} after the announce")


def test_mutation_announcement_anchor_missing_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("        if (!rollback_ok) {", "        if (rollback_ok == false) {", 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations, "an announcement anchor is missing",
                      "the probe rollback anchor renamed")


def test_mutation_refit_sticky_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("next_plan.kv_device = next_plan.load_kv_device;\n        for (size_t l = 0; l < n_kv_layers",
                          "for (size_t l = 0; l < n_kv_layers", 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations, "does not restart from the load residency",
                      "the re-fit starts from the published residency")


def test_mutation_budget_demotion_warns_ungated_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    anchor = "                  \"the plan exceeded the device's VRAM budget\", ggml_sycl_all_vram_ctx_hint(fits) });\n"
    warn = ("            GGML_LOG_WARN(\"[SYCL-PLAN] KV overflow re-placed to host tier: %zu layer(s) demoted\\n\",\n"
            "                          demotion_result.demoted_layers.size());\n")
    mutated = cpp.replace(anchor, anchor + warn, 1)
    _assert_witnessed(cpp, mutated, kv_overflow_announcement_violations,
                      "a KV overflow WARN is logged outside the announcement", "the budget path's own WARN restored")


def test_mutation_publish_after_kv_allocation_is_witnessed() -> None:
    ctx = LLAMA_CONTEXT_CPP.read_text()
    ctor = function(ctx, LLAMA_CONTEXT_CTOR_SIGNATURE)
    line = "                const sched_reserve_result published = sycl_publish_runtime_context(cparams.flash_attn);\n"
    first = ctor.index(line)
    moved = ctor[:first] + ctor[first + len(line):]
    at = moved.index("        memory.reset(model.create_memory(params_mem, cparams, measure_only));\n")
    at += len("        memory.reset(model.create_memory(params_mem, cparams, measure_only));\n")
    moved = moved[:at] + line + moved[at:]
    _assert_witnessed(ctx, ctx.replace(ctor, moved, 1), kv_publish_order_violations,
                      "a backend's first publish can run after the context's KV is allocated",
                      "the constructor publishes after creating the KV cache")


def test_mutation_publish_skips_a_backend_is_witnessed() -> None:
    ctx = LLAMA_CONTEXT_CPP.read_text()
    mutated = ctx.replace("        if (runtime_context_fn) {\n            const auto & owner = model.get_sycl_model_token();",
                          "        if (runtime_context_fn) {\n            if (backend != backends.front()) {\n"
                          "                continue;\n            }\n"
                          "            const auto & owner = model.get_sycl_model_token();", 1)
    _assert_witnessed(ctx, mutated, kv_publish_order_violations, "can skip one SYCL backend of a context",
                      "one backend skipped")


def test_mutation_budget_path_swa_off_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("    kv_demotion_in.demote_swa  = true;\n", "", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "never demotes SWA", "budget path SWA off")


def test_mutation_unguarded_hint_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace('the CPU.%s\\n",', 'the CPU. Largest all-VRAM context is about -c %u\\n",', 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "prints the -c hint unguarded",
                      "the old unguarded -c print")


def test_mutation_hint_quotes_zero_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("return fits >= 256 ?", "return fits >= 0 ?", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "does not drop an answer of 0", "0 quoted")


def test_mutation_host_room_refusal_drops_the_total_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("the KV for n_ctx=%u is %.1f MB, ", "the KV for n_ctx=%u: ", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "does not name the context's whole KV",
                      "the host-room refusal without the total")


def test_mutation_host_room_refusal_drops_the_total_argument_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, HOST_ROOM_REFUSAL_SIGNATURE)
    mutated = cpp.replace(body, body.replace("kv_bytes / mb", "host_bytes / mb", 1), 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "does not name the context's whole KV",
                      "the host-room refusal printing another figure as the total")


def test_mutation_host_room_refusal_drops_the_host_share_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("of which %.1f MB must go to the host tier", "%.1f MB must go to the host tier", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "does not name the host tier's share",
                      "the host-room refusal without the host share")


def test_mutation_host_room_refusal_names_device_minus_one_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    body = function(cpp, HOST_ROOM_REFUSAL_SIGNATURE)
    mutated = cpp.replace(body, re.sub(r"if\s*\(\s*device\s*>=\s*0\s*\)", "if (true)", body), 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "can name device -1",
                      "the host-room refusal's device unguarded")


POPULATE_HOST_ZONE_SIZING_SIGNATURE = "static void populate_host_zone_sizing("
MULTI_DEVICE_PLAN_SIGNATURE = (
    "placement_plan compute_multi_device_plan(const std::vector<device_budget> &         device_budgets,")


def host_kv_zone_sizing_violations(cache_cpp: str) -> list[str]:
    """Host-tier KV is on HOST_CPU (Inkling Task 31b), so the pinned KV zone sits at its floor.

    populate_host_zone_sizing() records the KV zone through placement_plan_host_zone_kv_size(plan), and no
    host_zone_ term there reads kv_host_bytes. compute_multi_device_plan() records in kv_host_bytes only the KV of the
    layers it put on the host: its one plain assignment is the reset to 0, so the whole model's KV is never written
    there to size the zone.
    """
    violations: list[str] = []
    sizing = function_or_none(cache_cpp, POPULATE_HOST_ZONE_SIZING_SIGNATURE)
    if sizing is None:
        violations.append("populate_host_zone_sizing() not found")
    else:
        code = strip_comments(sizing)
        if not re.search(r"plan\.host_zone_kv_bytes\s*=\s*placement_plan_host_zone_kv_size\(\s*plan\s*\)\s*;", code):
            violations.append("populate_host_zone_sizing() does not size the KV zone with "
                              "placement_plan_host_zone_kv_size(plan)")
        for m in re.finditer(r"plan\.host_zone_\w+\s*=(?!=)[^;]*;", code):
            if "kv_host_bytes" in m.group(0):
                violations.append("a host zone term in populate_host_zone_sizing() reads kv_host_bytes: " +
                                  " ".join(m.group(0).split()))
    multi = function_or_none(cache_cpp, MULTI_DEVICE_PLAN_SIGNATURE)
    if multi is None:
        violations.append("compute_multi_device_plan() not found")
    else:
        for m in re.finditer(r"plan\.kv_host_bytes\s*=(?!=)\s*([^;]*);", strip_comments(multi)):
            if m.group(1).strip() != "0":
                violations.append("compute_multi_device_plan() assigns kv_host_bytes more than its host layers' KV: " +
                                  " ".join(m.group(0).split()))
    return violations


def test_host_kv_zone_sizing() -> None:
    assert host_kv_zone_sizing_violations(UNIFIED_CACHE_CPP.read_text()) == []


def test_mutation_kv_zone_sized_to_host_tier_kv_is_witnessed() -> None:
    cpp = UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("plan.host_zone_kv_bytes      = placement_plan_host_zone_kv_size(plan);",
                          "plan.host_zone_kv_bytes      = std::max<size_t>(k_min_zone_bytes, plan.kv_host_bytes);", 1)
    _assert_witnessed(cpp, mutated, host_kv_zone_sizing_violations, "reads kv_host_bytes",
                      "the KV zone sized to the host-tier KV")
    _assert_witnessed(cpp, mutated, host_kv_zone_sizing_violations, "does not size the KV zone",
                      "the KV zone sized without the helper")


def test_mutation_multi_device_plan_records_the_whole_kv_is_witnessed() -> None:
    cpp = UNIFIED_CACHE_CPP.read_text()
    body = function(cpp, MULTI_DEVICE_PLAN_SIGNATURE)
    anchor = "    plan.per_device_non_kv_mmid_vram = plan.per_device_vram;\n"
    assert body.count(anchor) == 1, "the multi-device plan's anchor moved"
    block = ("    if (plan.kv_host_bytes == 0 && kv_info.valid()) {\n"
             "        size_t total_kv = 0;\n"
             "        for (uint32_t il = 0; il < kv_info.n_layer; ++il) {\n"
             "            total_kv += kv_info.kv_bytes_for_layer(il);\n"
             "        }\n"
             "        plan.kv_host_bytes = total_kv;\n"
             "    }\n\n")
    mutated = cpp.replace(body, body.replace(anchor, block + anchor, 1), 1)
    _assert_witnessed(cpp, mutated, host_kv_zone_sizing_violations, "more than its host layers' KV",
                      "the multi-device plan's whole-KV block restored")


def test_mutation_mmid_refusal_quotes_c_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("        if (plan_over_budget) {\n            const uint32_t fits",
                          "        if (true) {\n            const uint32_t fits", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "quotes -c for a constraint -c does not cure",
                      "-c quoted for MMID growth")


def test_mutation_backstop_blames_context_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("device-planned KV in host memory.\\n\",", "device-planned KV in host memory. Reduce -c.\\n\",", 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "blames the context size",
                      "the old Reduce -c text")


def test_mutation_hot_layers_by_presence_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace('ggml_sycl::kv_hot_layers_override_active(std::getenv("GGML_SYCL_KV_HOT_LAYERS"))',
                          'std::getenv("GGML_SYCL_KV_HOT_LAYERS") != nullptr', 1)
    _assert_witnessed(cpp, mutated, kv_demotion_message_violations, "read by presence", "HOT_LAYERS by presence")


def test_mutation_probe_skips_transaction_is_witnessed() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    mutated = cpp.replace("flash_attn_enabled, /*probe_mode=*/true, out);", "flash_attn_enabled, /*probe_mode=*/false, out);",
                          1)
    _assert_witnessed(cpp, mutated, _headroom_checker(cache), "the probe does not run the transaction body",
                      "the probe runs the publishing path")


# ---------------------------------------------------------------------------
# Optional layout copies yield to runtime KV.
#
# S1-PRELOAD stages dense oneDNN WOQ second copies into the room the load-time
# KV sizing (n_ctx=512) leaves. A larger runtime context needs that room back:
# the transaction counts the copies as KV headroom and, only when it is really
# admitting (not probing) a context that fits with them, releases what the KV
# needs before any layer is demoted, then redoes the fit against live headroom.
# A released copy must not stay reachable through extra->layout or be
# advertised as a route, a leased copy must never be picked, and a release must
# not latch has_evictions_ (which disables graph replay and persistent TG).
# ---------------------------------------------------------------------------

PRELOAD_SIGNATURE = "static void ggml_sycl_preload_model_weights() {"
WEIGHT_LAYOUT_PTR_SIGNATURE = ("void * ggml_sycl_get_weight_layout_ptr(const ggml_tensor * tensor, int device, "
                               "layout_mode target, bool prefer_host) {")
CAN_USE_LAYOUT_SIGNATURE = ("static bool ggml_sycl_can_use_layout_for_kernel(const ggml_tensor * tensor, "
                            "layout_mode layout, int device) {")
FINALIZE_RETIRED_SIGNATURE = "size_t unified_cache::finalize_retired_entries_locked() {"
YIELDABLE_SIGNATURE = "bool unified_cache::optional_layout_yieldable_locked("


def optional_layout_yield_violations(sycl_cpp: str, cache_cpp: str) -> list[str]:
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    snapshot = txn.find("ggml_sycl::unified_cache_optional_layouts_snapshot(device, next_plan.multi_device)")
    fed = txn.find("in.optional_layouts.push_back(optional_layouts.back().fit);", max(snapshot, 0))
    if snapshot < 0 or fed < 0:
        found.append("the fit does not count optional layouts as KV headroom")
    yields = [m.start() for m in re.finditer(r"unified_cache_yield_optional_layouts_begin\(", txn)]
    first_fit = txn.find("plan_runtime_kv_residency(in)")
    demote = txn.find("if (!residency.fits)")
    if len(yields) != 1 or first_fit < 0 or demote < 0:
        found.append("the transaction does not release optional layouts exactly once")
        return found
    guard = txn.rfind("if (residency.fits && !probe_mode) {", first_fit, yields[0])
    if guard < 0:
        found.append("optional layouts are released outside a fitting, non-probe admission")
    if yields[0] > demote:
        found.append("optional layouts are released after KV demotion is decided")
    refit = re.search(r"in\.available\[i\]\s*=\s*ggml_sycl_kv_capacity_live\(\s*next_plan\s*,\s*in\.devices\[i\]\s*,"
                      r"\s*nullptr\s*,\s*ctx->device\s*,\s*false\s*\);.*?"
                      r"in\.optional_layouts\.clear\(\);\s*residency\s*=\s*ggml_sycl::plan_runtime_kv_residency\(in\);",
                      txn[yields[0]:demote], re.S)
    if refit is None:
        found.append("the fit is not redone against the live headroom after a yield")

    preload = strip_comments(function(sycl_cpp, PRELOAD_SIGNATURE))
    if "cache->mark_optional_layout(cache_key, GGML_LAYOUT_ONEDNN_WOQ);" not in preload:
        found.append("S1-PRELOAD does not mark its WOQ copies optional")

    ptr = strip_comments(function(sycl_cpp, WEIGHT_LAYOUT_PTR_SIGNATURE))
    if not re.search(r"resolved\s*!=\s*GGML_LAYOUT_ONEDNN_WOQ\s*&&\s*extra->layout\.data_ptr\s*!=\s*nullptr", ptr):
        found.append("the fast path trusts extra->layout for a yieldable WOQ copy")

    can_use = strip_comments(function(sycl_cpp, CAN_USE_LAYOUT_SIGNATURE))
    if not re.search(r"\(\s*layout\s*!=\s*GGML_LAYOUT_ONEDNN_WOQ\s*\|\|\s*"
                     r"ggml_sycl_weight_layout_cached\(\s*tensor\s*,\s*device\s*,\s*layout\s*\)\s*\)", can_use):
        found.append("a WOQ route is advertised without asking the cache")

    finalize = strip_comments(function(cache_cpp, FINALIZE_RETIRED_SIGNATURE))
    latch = re.search(r"if\s*\(([^{]*)\)\s*{\s*has_evictions_\.store\(true", finalize)
    if latch is None or "!entry.optional_layout" not in latch.group(1):
        found.append("an optional layout release latches has_evictions_")

    yieldable = strip_comments(function(cache_cpp, YIELDABLE_SIGNATURE))
    if not re.search(r"own_leases\s*=\s*mirrored\s*\?\s*1u\s*:\s*0u", yieldable):
        found.append("an optional copy someone else leases can be picked to yield")
    return found


def test_optional_layout_yield_wiring() -> None:
    assert optional_layout_yield_violations(GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


def _yield_checker_sycl(cache_cpp: str):
    return lambda sycl_cpp: optional_layout_yield_violations(sycl_cpp, cache_cpp)


def _yield_checker_cache(sycl_cpp: str):
    return lambda cache_cpp: optional_layout_yield_violations(sycl_cpp, cache_cpp)


def _sycl_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cpp, cpp.replace(old, new, 1), _yield_checker_sycl(cache), expected, label)


def _cache_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cache, cache.replace(old, new, 1), _yield_checker_cache(cpp), expected, label)


def test_mutation_yieldable_not_counted_is_witnessed() -> None:
    _sycl_mutation("in.optional_layouts.push_back(optional_layouts.back().fit);",
                   "", "does not count optional layouts", "yieldable dropped")


def test_mutation_probe_yields_is_witnessed() -> None:
    _sycl_mutation("if (residency.fits && !probe_mode) {", "if (residency.fits) {", "outside a fitting, non-probe",
                   "a probe releases copies")


def test_mutation_yield_without_fit_is_witnessed() -> None:
    _sycl_mutation("if (residency.fits && !probe_mode) {", "if (!probe_mode) {", "outside a fitting, non-probe",
                   "a non-fitting admission releases copies")


def test_mutation_no_refit_after_yield_is_witnessed() -> None:
    _sycl_mutation("                in.optional_layouts.clear();\n                residency = ggml_sycl::plan_runtime_kv_residency(in);\n",
                   "", "not redone against the live headroom", "refit dropped")


def test_mutation_refit_ignores_ring_is_witnessed() -> None:
    _sycl_mutation("in.available[i] = ggml_sycl_kv_capacity_live(next_plan, in.devices[i], nullptr, ctx->device,\n"
                   "                                                                 /*keep_draft_room=*/false);",
                   "in.available[i] = ggml_sycl::unified_cache_kv_vram_available(in.devices[i], next_plan.multi_device);",
                   "not redone against the live headroom", "refit reads a headroom that counts the ring as used")


def test_mutation_preload_does_not_mark_is_witnessed() -> None:
    _sycl_mutation("(void) cache->mark_optional_layout(cache_key, GGML_LAYOUT_ONEDNN_WOQ);", "",
                   "does not mark its WOQ copies", "mark dropped")


def test_mutation_fast_path_trusts_woq_is_witnessed() -> None:
    _sycl_mutation("if (resolved != GGML_LAYOUT_ONEDNN_WOQ && extra->layout.data_ptr != nullptr &&",
                   "if (extra->layout.data_ptr != nullptr &&", "trusts extra->layout", "fast path reverted")


def test_mutation_woq_advertised_blind_is_witnessed() -> None:
    _sycl_mutation("(layout != GGML_LAYOUT_ONEDNN_WOQ || ggml_sycl_weight_layout_cached(tensor, device, layout))",
                   "true", "advertised without asking the cache", "route check dropped")


def test_mutation_optional_release_latches_is_witnessed() -> None:
    _cache_mutation("!entry.host_resident && !entry.optional_layout &&", "!entry.host_resident &&",
                    "latches has_evictions_", "latch exemption dropped")


def test_mutation_leased_copy_yieldable_is_witnessed() -> None:
    _cache_mutation("own_leases   = mirrored ? 1u : 0u;", "own_leases   = UINT32_MAX;",
                    "someone else leases", "lease check dropped")


# GGML_SYCL_DENSE_WOQ_ALTERNATES=0 measures the copies' PP value. It must sit in
# the one predicate both the planner and S1-PRELOAD read, or the disabled arm
# would plan no copies and still stage them (or the reverse) and measure neither.
WOQ_ELIGIBLE_IMPL_SIGNATURE = "static bool ggml_sycl_dense_woq_alternate_eligible_impl("


def dense_woq_knob_violations(sycl_cpp: str) -> list[str]:
    impl = strip_comments(function(sycl_cpp, WOQ_ELIGIBLE_IMPL_SIGNATURE))
    if not re.search(r"return\s+ggml_sycl_dense_woq_alternates_enabled\(\)\s*&&", impl):
        return ["the dense WOQ copies knob is not in the shared eligibility predicate"]
    return []


def test_dense_woq_knob_in_shared_predicate() -> None:
    assert dense_woq_knob_violations(GGML_SYCL_CPP.read_text()) == []


def test_mutation_dense_woq_knob_dropped_is_witnessed() -> None:
    cpp = GGML_SYCL_CPP.read_text()
    mutated = cpp.replace("return ggml_sycl_dense_woq_alternates_enabled() && is_contiguous &&", "return is_contiguous &&", 1)
    _assert_witnessed(cpp, mutated, dense_woq_knob_violations, "not in the shared eligibility predicate", "knob dropped")


# A yield must hand the bytes back before the re-fit reads them, must not free
# a copy under a reader that took no lease, and must not leave a recorded graph
# baking a retired copy's pointer.
GRAPH_COMPUTE_SIGNATURE = "static ggml_status ggml_backend_sycl_graph_compute_unchecked("
YIELD_SIGNATURE = "optional_layout_release unified_cache::yield_optional_layouts_begin("
YIELD_FINISH_SIGNATURE = "optional_layout_yield_result unified_cache::yield_optional_layouts_finish("
YIELD_FINISH_RELEASE_SIGNATURE = "void unified_cache::finish_optional_layout_release("
OPTIONAL_SNAPSHOT_SIGNATURE = "optional_layout_snapshot unified_cache::optional_layouts_snapshot() {"


def optional_layout_release_violations(sycl_cpp: str, cache_cpp: str) -> list[str]:
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    at = txn.find("unified_cache_yield_optional_layouts_begin(")
    bump = txn.find("ggml_sycl_optional_layouts_retired();", max(at, 0))
    if at < 0 or bump < 0 or bump > txn.find("if (!residency.fits)"):
        found.append("a yield does not retire the recorded graphs")

    compute = strip_comments(function(sycl_cpp, GRAPH_COMPUTE_SIGNATURE))
    clear = compute.find('sycl_exec_graph_clear_active(sycl_ctx, "optional-layouts-retired");')
    # Every replay goes through ggml_sycl::graph_exec_submit since zhcn C7a (cec4a5f10), which counts and then calls
    # ext_oneapi_graph; the bare call no longer appears in graph compute, so a search for it alone found nothing
    # and let the ordering check below pass for any order. Look for either spelling, and refuse to pass when
    # neither is there, so a further rename cannot make this vacuous again.
    replays = [m.start() for m in re.finditer(r"graph_exec_submit\(|ext_oneapi_graph\(", compute)]
    if not replays:
        found.append("graph compute has no replay submit to order against the drop of recorded graphs")
    replay = replays[0] if replays else -1
    if clear < 0 or (replay >= 0 and replay < clear):
        found.append("graph compute can replay before dropping graphs recorded before a yield")

    body = strip_comments(function(cache_cpp, YIELD_SIGNATURE) + function(cache_cpp, YIELD_FINISH_SIGNATURE) +
                          function(cache_cpp, YIELD_FINISH_RELEASE_SIGNATURE))
    retire = body.find("transition_to_retired_locked(pick.key, entry);")
    gate = body.find("entry.last_write_event = release.readers_done;")
    barrier = body.find("release.readers_done = submit_barrier_all();")
    if min(retire, gate, barrier) < 0 or not barrier < gate < retire:
        found.append("a retired copy's free is not gated on a barrier over every queue")
    wait = body.find("release.readers_done.wait_and_throw();")
    reap = body.find("reaped           = release_retained_referencing(request);")
    # The drain drops each matching row from deferred_frees_ in its compaction visit (moved into `released`, then
    # dropped there with no lock held); a visit that keeps the row leaves the copy's storage deferred.
    # The drop is searched for only inside that visit lambda (the call to its closing "});"), so a drop elsewhere
    # cannot stand in for it.
    drain_walk = body.find("ggml_sycl::vector_compact_visit(deferred_frees_,")
    drain_end = body.find("});", drain_walk) if drain_walk >= 0 else -1
    drain_drop = (re.compile(r"released\.push_back\(std::move\(entry\)\);\s*return true;").search(
        body, drain_walk, drain_end) if drain_end >= 0 else None)
    drain = drain_drop.start() if drain_drop is not None else -1
    finalize = body.find("finalize_retired_entries_locked();")
    if min(wait, drain, finalize) < 0 or not wait < finalize < drain:
        found.append("a yield returns before the retired copies' storage is back in its zone")
    # A retained handle bound to a copy's fill still references its owner after
    # the barrier; the reap drops it (QUERY: only what is known complete).
    if reap < 0 or not wait < reap < finalize or "request.pre      = RETAINED_REAP_QUERY_EVENT_STATUS;" not in body:
        found.append("a yield frees without reaping the retained handles that reference its copies")
    # freed is what reached the zone: the yield's own owner reference, the last
    # one once the reap and the deferred rows are gone, releasing.
    counted = re.search(r"if \(release\.owners\[i\]\.reset_owned_allocation\(\)\.released\(\)\) \{\s*"
                        r"result\.freed\+\+;", body)
    if counted is None or counted.start() < drain:
        found.append("a yield counts a copy freed that did not reach its zone")
    if not re.search(r"if \(readers_finished && still_held > 0\) \{\s*if \(ggml_sycl_strict_enabled\(\)\) \{\s*"
                     r"GGML_ABORT\(\s*\"\[CONTEXT-PLAN-BUG\] optional-layout yield", body):
        found.append("a copy still referenced after the reap is not reported as a plan bug")
    return found


def test_optional_layout_release() -> None:
    assert optional_layout_release_violations(GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


def _release_sycl_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cpp, cpp.replace(old, new, 1), lambda c: optional_layout_release_violations(c, cache), expected,
                      label)


def _release_cache_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cache, cache.replace(old, new, 1), lambda c: optional_layout_release_violations(cpp, c),
                      expected, label)


def test_mutation_yield_keeps_graphs_is_witnessed() -> None:
    _release_sycl_mutation("                ggml_sycl_optional_layouts_retired();\n", "",
                           "does not retire the recorded graphs", "epoch bump dropped")


def test_mutation_graphs_not_dropped_is_witnessed() -> None:
    _release_sycl_mutation('sycl_exec_graph_clear_active(sycl_ctx, "optional-layouts-retired");', "(void) 0;",
                           "replay before dropping graphs", "epoch check dropped")


def test_mutation_graphs_dropped_after_the_replay_is_witnessed() -> None:
    # The order half of the check: the drop is still there but sits after the first replay submit.
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    clear = 'sycl_exec_graph_clear_active(sycl_ctx, "optional-layouts-retired");'
    submit = "ggml_sycl::graph_exec_submit(*sycl_ctx->stream(), *(sycl_ctx->exec_graph));"
    start = cpp.index(GRAPH_COMPUTE_SIGNATURE)
    head, tail = cpp[:start], cpp[start:]
    assert clear in tail and submit in tail
    tail = tail.replace(clear, "(void) 0;", 1).replace(submit, submit + "\n" + clear, 1)
    _assert_witnessed(cpp, head + tail, lambda c: optional_layout_release_violations(c, cache),
                      "replay before dropping graphs", "drop moved after the replay")


def test_mutation_graph_compute_without_replay_is_not_vacuous() -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    start = cpp.index(GRAPH_COMPUTE_SIGNATURE)
    tail = re.sub(r"ggml_sycl::graph_exec_submit\(|\.ext_oneapi_graph\(|->ext_oneapi_graph\(", "renamed_submit(", cpp[start:])
    _assert_witnessed(cpp, cpp[:start] + tail, lambda c: optional_layout_release_violations(c, cache),
                      "no replay submit", "replay spelling renamed away")


def test_mutation_free_gated_on_write_event_is_witnessed() -> None:
    _release_cache_mutation("            entry.last_write_event = release.readers_done;\n", "",
                            "not gated on a barrier", "barrier gate dropped")


def test_mutation_yield_without_reap_is_witnessed() -> None:
    _release_cache_mutation("        reaped           = release_retained_referencing(request);\n", "",
                            "without reaping the retained handles", "reap dropped")


def test_mutation_yield_reap_waits_is_witnessed() -> None:
    _release_cache_mutation("        request.pre      = RETAINED_REAP_QUERY_EVENT_STATUS;\n",
                            "        request.pre      = RETAINED_REAP_EVENTS_COMPLETE_BY_CALLER;\n",
                            "without reaping the retained handles", "reap mode changed")


def test_mutation_freed_counted_unreleased_is_witnessed() -> None:
    _release_cache_mutation("if (release.owners[i].reset_owned_allocation().released()) {",
                            "if ((release.owners[i].reset_owned_allocation(), true)) {",
                            "counts a copy freed that did not reach its zone", "freed counted per retired row")


def test_mutation_leftover_reference_silent_is_witnessed() -> None:
    _release_cache_mutation("    if (readers_finished && still_held > 0) {\n", "    if (false) {\n",
                            "not reported as a plan bug", "plan-bug report dropped")


def test_mutation_free_left_deferred_is_witnessed() -> None:
    _release_cache_mutation("                released.push_back(std::move(entry));\n                return true;\n",
                            "                return false;\n", "storage is back in its zone", "drain dropped")


def test_mutation_no_reader_wait_is_witnessed() -> None:
    _release_cache_mutation("        release.readers_done.wait_and_throw();\n", "", "storage is back in its zone",
                            "reader wait dropped")


# A KV layer is one allocation, so the bytes a yield frees are KV headroom only
# where a layer lands in them. The cache picks which copies to release on a
# copy of the zone's allocators, and the re-fit is held to the layers the zone
# can place: a device-planned layer it cannot place is not refused but lands in
# raw device memory outside the arena (llama.cpp-moua).
KV_DEMOTION_CPP = ROOT / "ggml/src/ggml-sycl/kv-runtime-demotion.cpp"
RESIDENCY_FIT_SIGNATURE = "kv_residency_result plan_runtime_kv_residency(const kv_residency_input & in) {"


def kv_fit_hold_violations(sycl_cpp: str, cache_cpp: str, fit_cpp: str | None = None) -> list[str]:
    if fit_cpp is None:
        fit_cpp = KV_DEMOTION_CPP.read_text()
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    begin = re.search(r"unified_cache_yield_optional_layouts_begin\(\s*in\.devices\[i\],\s*next_plan\.multi_device,"
                      r"\s*optional_layouts\[i\]\.pick_groups\(residency\.yields\[i\]\)\)", txn)
    at = begin.start() if begin else -1
    hold = txn.find("in.fit_capacity[i] = ggml_sycl::kv_device_leading_layer_bytes(in, in.devices[i], "
                    "released.kv_layers);")
    refit = txn.find("residency = ggml_sycl::plan_runtime_kv_residency(in);", max(hold, 0))
    if at < 0 or hold < at or refit < 0 or refit > txn.find("if (!residency.fits)"):
        found.append("the re-fit is not held to the KV layers the zone can place")

    # The fit picks, on the zone model the snapshot copied, and holds the KV
    # to what lands once its picks go; the cache only re-checks and retires.
    fit = strip_comments(function(fit_cpp, RESIDENCY_FIT_SIGNATURE))
    pick = fit.find("plan_optional_layout_yield(in.optional_layouts[i], kv_device_layer_alloc_bytes(in, fit.device));")
    capped = fit.find("fit.capacity = std::min(fit.capacity, kv_device_leading_layer_bytes(in, fit.device, "
                      "picks.kv_layers));", max(pick, 0))
    if pick < 0 or capped < 0:
        found.append("copies are picked without modelling where a KV layer lands")
    snapshot = strip_comments(function(cache_cpp, OPTIONAL_SNAPSHOT_SIGNATURE))
    if "snapshot.fit.zone = kv_zone_snapshot(ptrs, &snapshot.fit.copies);" not in snapshot or \
            "snapshot.picks.push_back({ pair.first, pair.second.replacement_identity() });" not in snapshot:
        found.append("the fit's zone model is not the snapshot its picks name")
    begin_body = strip_comments(function(cache_cpp, YIELD_SIGNATURE))
    if re.search(r"plan_optional_layout_yield\(|kv_zone_snapshot\(|select_optional_layout_yield\(", begin_body):
        found.append("the yield decides its own picks instead of taking the fit's")
    if "it->second.replacement_identity() == group[p].generation" not in begin_body:
        found.append("a pick is released without checking it is the copy the fit read")
    if not re.search(r"if \(!whole\) \{\s*\+\+result\.skipped_groups;\s*continue;", begin_body):
        found.append("a group is released in part")
    # A barrier that cannot be submitted is its own cause, not a stale pick.
    if not re.search(r"if \(whole && gate_failed\) \{\s*\+\+result\.ungated_groups;\s*continue;", begin_body) or \
            "released.ungated_groups > 0" not in strip_comments(sycl_cpp):
        found.append("a group the barrier failed for is reported as no longer yieldable")
    return found


def test_kv_fit_hold() -> None:
    assert kv_fit_hold_violations(GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


def _hold_sycl_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cpp, cpp.replace(old, new, 1), lambda c: kv_fit_hold_violations(c, cache), expected, label)


def test_mutation_refit_not_held_is_witnessed() -> None:
    _hold_sycl_mutation(
        "                in.fit_capacity[i] = ggml_sycl::kv_device_leading_layer_bytes(in, in.devices[i], released.kv_layers);\n",
        "", "not held to the KV layers", "hold dropped")


def test_mutation_yield_by_bytes_is_witnessed() -> None:
    cpp, cache, fit = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text(), KV_DEMOTION_CPP.read_text()
    mutated = fit.replace("fit.capacity = std::min(fit.capacity, kv_device_leading_layer_bytes(in, fit.device, "
                          "picks.kv_layers));", "(void) picks;", 1)
    _assert_witnessed(fit, mutated, lambda f: kv_fit_hold_violations(cpp, cache, f), "without modelling",
                      "zone hold dropped from the fit")


def _hold_cache_mutation(old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    _assert_witnessed(cache, cache.replace(old, new, 1), lambda c: kv_fit_hold_violations(cpp, c), expected, label)


def test_mutation_stale_pick_released_is_witnessed() -> None:
    _hold_cache_mutation("it->second.replacement_identity() == group[p].generation &&", "",
                         "without checking it is the copy the fit read", "generation check dropped")


def test_mutation_group_released_in_part_is_witnessed() -> None:
    _hold_cache_mutation("        if (!whole) {\n            ++result.skipped_groups;\n            continue;\n        }\n",
                         "", "released in part", "skip dropped")


def test_mutation_ungated_group_reported_stale_is_witnessed() -> None:
    _hold_cache_mutation("            ++result.ungated_groups;\n", "            ++result.skipped_groups;\n",
                         "reported as no longer yieldable", "barrier failure counted as a stale pick")


def test_mutation_snapshot_picks_unnamed_is_witnessed() -> None:
    _hold_cache_mutation("snapshot.picks.push_back({ pair.first, pair.second.replacement_identity() });",
                         "snapshot.picks.push_back({ pair.first, 0 });", "not the snapshot its picks name",
                         "generation not recorded")


# Weight reclaim has one authority, weight_entry_reclaimable() (CLAUDE.md, SYCL
# Memory Ownership). The yield releases optional layout copies through its
# OPTIONAL_LAYOUT_YIELD mode: a copy is reclaimable while a live model or buffer
# owns its tensor (they dispatch on the primary), never while anyone but the
# cache's own mirror leases it, and a primary never is. The predicate is
# compiled on its own and asked, so the check is of what it decides, not of how
# it is spelled. A WOQ reader keeps its copy's lease until its work completes,
# so the lease -- not the yield's barrier -- is what makes the free correct.
PREDICATE_SIGNATURE = "static bool weight_entry_reclaimable("
RECLAIM_LOOP_SIGNATURE = "size_t unified_cache::reclaim_weight_entries(weight_reclaim_mode mode, uint32_t slot) {"
ACQUIRE_LAYOUT_SIGNATURE = "static ggml_sycl::mem_handle ggml_sycl_acquire_weight_layout("

PREDICATE_HARNESS = r"""
#include <atomic>
#include <cstdint>
#include <cstdio>

struct unified_cache_entry {
    std::atomic<uint32_t> in_use_count{ 0 };
    uint32_t              owner_mask      = 0;
    bool                  owner_tagged    = false;
    bool                  optional_layout = false;
};

@ENUM@

@PREDICATE@

static void ask(const char * name, weight_reclaim_mode mode, uint32_t leases, uint32_t owner_mask, bool optional,
                uint32_t live_mask, bool buffer_owned, bool buffer_live, uint32_t own_leases) {
    unified_cache_entry entry;
    entry.in_use_count    = leases;
    entry.owner_mask      = owner_mask;
    entry.owner_tagged    = true;
    entry.optional_layout = optional;
    const bool reclaimable =
        weight_entry_reclaimable(entry, mode, live_mask, buffer_owned, buffer_live, own_leases);
    std::printf("%s=%d\n", name, reclaimable ? 1 : 0);
}

int main() {
    const weight_reclaim_mode yield = weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD;
    const weight_reclaim_mode load  = weight_reclaim_mode::LOAD_BOUNDARY;
    ask("owned_copy_mirror_only", yield, 1, 1, true, 1, true, true, 1);
    ask("copy_with_reader", yield, 2, 0, true, 0, false, false, 1);
    ask("copy_lease_not_own", yield, 1, 0, true, 0, false, false, 0);
    ask("primary_idle", yield, 0, 0, false, 0, false, false, 0);
    ask("primary_mirror_only", yield, 1, 0, false, 0, false, false, 1);
    ask("load_owned_copy", load, 0, 1, true, 1, false, false, 0);
    ask("load_unowned", load, 0, 0, false, 0, false, false, 0);
    ask("load_leased", load, 1, 0, false, 0, false, false, 0);
    return 0;
}
"""

PREDICATE_EXPECTED = {
    "owned_copy_mirror_only": 1,
    "copy_with_reader": 0,
    "copy_lease_not_own": 0,
    "primary_idle": 0,
    "primary_mirror_only": 0,
    # The whole-weight modes are unchanged: ownership and leases still veto.
    "load_owned_copy": 0,
    "load_unowned": 1,
    "load_leased": 0,
}


def definition(text: str, signature: str) -> str | None:
    """The DEFINITION of `signature`: a forward declaration ends in ';' first."""
    at = text.find(signature)
    while at >= 0:
        brace = text.find("{", at)
        semi = text.find(";", at)
        if brace >= 0 and (semi < 0 or brace < semi):
            return function(text[at:], signature)
        at = text.find(signature, at + 1)
    return None


def predicate_decisions(hpp: str, cache_cpp: str) -> dict[str, int] | str:
    import os
    import subprocess
    import tempfile

    enum = re.search(r"enum class weight_reclaim_mode \{.*?\};", hpp, re.S)
    predicate = definition(cache_cpp, PREDICATE_SIGNATURE)
    if enum is None or predicate is None:
        return "weight_reclaim_mode or weight_entry_reclaimable() is missing"
    source = PREDICATE_HARNESS.replace("@ENUM@", enum.group(0)).replace("@PREDICATE@", predicate)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "predicate.cpp"
        exe = Path(tmp) / "predicate"
        src.write_text(source)
        compiler = os.environ.get("CXX", "c++")
        built = subprocess.run([compiler, "-std=c++17", "-o", str(exe), str(src)], capture_output=True, text=True)
        if built.returncode != 0:
            first = next((line for line in built.stderr.splitlines() if "error" in line), built.stderr.strip())
            return f"does not compile on its own: {first}"
        ran = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    return {name: int(value) for name, value in (line.split("=") for line in ran.stdout.split())}


def optional_layout_reclaim_violations(hpp: str, cache_cpp: str, sycl_cpp: str) -> list[str]:
    found: list[str] = []
    decisions = predicate_decisions(hpp, cache_cpp)
    if isinstance(decisions, str):
        found.append(f"the reclaim predicate has no optional-layout mode: {decisions}")
    else:
        for name, want in PREDICATE_EXPECTED.items():
            if decisions.get(name) != want:
                found.append(f"the reclaim predicate decides {name}={decisions.get(name)}, want {want}")

    yieldable = strip_comments(definition(cache_cpp, YIELDABLE_SIGNATURE) or "")
    if not re.search(r"return\s+weight_entry_reclaimable\(\s*entry\s*,\s*weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD\s*,",
                     yieldable) or re.search(r"entry\.(optional_layout|in_use_count)", yieldable):
        found.append("the yield decides reclaim outside weight_entry_reclaimable()")
    users = strip_comments(definition(cache_cpp, OPTIONAL_SNAPSHOT_SIGNATURE) or "") + \
        strip_comments(definition(cache_cpp, YIELD_SIGNATURE) or "")
    if users.count("optional_layout_yieldable_locked(") != 2:
        found.append("a yield path picks copies without the reclaim predicate")
    # The fit's snapshot is the one reader of what yields (the definition, the
    # snapshot and begin's re-check): a second reader could disagree with it.
    if strip_comments(cache_cpp).count("optional_layout_yieldable_locked(") != 3:
        found.append("something besides the fit's snapshot reads what a yield could release")

    loop = strip_comments(definition(cache_cpp, RECLAIM_LOOP_SIGNATURE) or "")
    if not re.search(r"if \(mode == weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD\) \{\s*GGML_ABORT\(", loop):
        found.append("reclaim_weight_entries() accepts the optional-layout mode")

    code = strip_comments(sycl_cpp)
    if re.search(r"ggml_sycl_get_weight_layout_ptr\([^;]*GGML_LAYOUT_ONEDNN_WOQ\s*\)", code):
        found.append("a WOQ reader resolves its copy to a bare pointer")
    lease = code.find("ggml_sycl_acquire_weight_layout(src0, ctx.device, GGML_LAYOUT_ONEDNN_WOQ)")
    gemm = code.find("DnnlGemmWrapper::woq_gemm_q4_0(", max(lease, 0))
    retain = code.find("ggml_sycl::retain_handles_until_event({ std::move(woq_owner) }", max(gemm, 0))
    if lease < 0 or gemm < 0 or retain < 0:
        found.append("the WOQ gemm does not hold its copy's lease until its work completes")
    acquire = strip_comments(definition(sycl_cpp, ACQUIRE_LAYOUT_SIGNATURE) or "")
    if "cache->acquire_layout_handle(key, layout, device)" not in acquire or "get_view(" in acquire:
        found.append("the WOQ copy is resolved without a lease")
    return found


def test_optional_layout_reclaim() -> None:
    assert optional_layout_reclaim_violations(UNIFIED_CACHE_HPP.read_text(), UNIFIED_CACHE_CPP.read_text(),
                                              GGML_SYCL_CPP.read_text()) == []


def _reclaim_mutation(path: Path, old: str, new: str, expected: str, label: str) -> None:
    texts = {p: p.read_text() for p in (UNIFIED_CACHE_HPP, UNIFIED_CACHE_CPP, GGML_SYCL_CPP)}
    original = texts[path]

    def checker(mutated: str) -> list[str]:
        t = dict(texts)
        t[path] = mutated
        return optional_layout_reclaim_violations(t[UNIFIED_CACHE_HPP], t[UNIFIED_CACHE_CPP], t[GGML_SYCL_CPP])

    _assert_witnessed(original, original.replace(old, new, 1), checker, expected, label)


def test_mutation_owner_vetoes_copy_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP, "    if (mode == weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD) {\n        return entry.optional_layout;\n    }\n",
                      "", "owned_copy_mirror_only=0", "optional mode falls through to ownership")


def test_mutation_primary_reclaimable_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP, "        return entry.optional_layout;\n", "        return true;\n",
                      "primary_idle=1", "optional mode accepts a primary")


def test_mutation_reader_lease_ignored_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP, "if (entry.in_use_count.load() > own_leases) {",
                      "if (entry.in_use_count.load() > own_leases + 1) {", "copy_with_reader=1",
                      "a reader's lease is not a veto")


def test_mutation_mode_missing_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_HPP, "    OPTIONAL_LAYOUT_YIELD,\n", "", "has no optional-layout mode",
                      "mode removed")


def test_mutation_yield_bypasses_predicate_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP,
                      "return weight_entry_reclaimable(entry, weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD,",
                      "return entry.optional_layout && weight_entry_reclaimable(entry, weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD,",
                      "outside weight_entry_reclaimable()", "yield reads the flag itself")


def test_mutation_yield_path_unchecked_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP, "                    optional_layout_yieldable_locked(it->first, it->second);",
                      "                    true;", "without the reclaim predicate", "revalidation dropped")


def test_mutation_reclaim_loop_accepts_mode_is_witnessed() -> None:
    _reclaim_mutation(UNIFIED_CACHE_CPP, "    if (mode == weight_reclaim_mode::OPTIONAL_LAYOUT_YIELD) {\n        GGML_ABORT(",
                      "    if (false) {\n        GGML_ABORT(", "accepts the optional-layout mode", "refusal dropped")


def test_mutation_woq_reader_unleased_is_witnessed() -> None:
    _reclaim_mutation(GGML_SYCL_CPP,
                      "ggml_sycl::retain_handles_until_event({ std::move(woq_owner) }, std::move(read_done));",
                      "(void) read_done;", "does not hold its copy's lease", "retention dropped")


def test_mutation_woq_reader_bare_pointer_is_witnessed() -> None:
    _reclaim_mutation(GGML_SYCL_CPP, "void * woq_ptr = woq_owner.resolve(ctx.device).ptr;",
                      "void * woq_ptr = ggml_sycl_get_weight_layout_ptr(src0, ctx.device, GGML_LAYOUT_ONEDNN_WOQ);",
                      "resolves its copy to a bare pointer", "pointer lookup restored")


def test_mutation_woq_resolve_unleased_is_witnessed() -> None:
    _reclaim_mutation(GGML_SYCL_CPP, "cache->acquire_layout_handle(key, layout, device)",
                      "ggml_sycl::mem_handle::from_direct(cache->get_view(key, layout).ptr, layout, true, device, 0)",
                      "resolved without a lease", "view instead of lease")


# Canonical memory contract §12.5: no wait, and no release that can run a
# destructor, under g_tensor_inventory_mutex (L1). The KV transaction holds it,
# so the yield is split at its one wait: begin (picks, retires, submits the
# barrier; waits on nothing, drops nothing) under the lock, finish (waits,
# frees, drops the withdrawn mirror handles) with it released, and the lock is
# taken again with the plan re-checked before the re-fit reads the zone.
def yield_lock_violations(sycl_cpp: str, cache_cpp: str) -> list[str]:
    found: list[str] = []
    txn = strip_comments(function(sycl_cpp, TRANSACTION_SIGNATURE))
    # A unique_lock, with or without a template argument (the lock is a witnessed_mutex, so the guard deduces it): a
    # lock_guard cannot be released for the yield.
    if not re.search(r"std::unique_lock(?:<[^<>]*>)?\s+lock\s*\(\s*g_tensor_inventory_mutex\s*\)\s*;", txn):
        found.append("the transaction cannot release its inventory lock")
    begin = txn.find("unified_cache_yield_optional_layouts_begin(")
    retired = re.search(r"retired_any\s*=\s*retired_any\s*\|\|\s*releases\[i\]\.result\.retired\s*>\s*0;", txn)
    unlock = re.search(r"if \(retired_any\) \{\s*ggml_sycl_optional_layouts_retired\(\);\s*lock\.unlock\(\);\s*\}", txn)
    finish = txn.find("unified_cache_yield_optional_layouts_finish(")
    relock = re.search(r"if \(retired_any\) \{\s*lock\.lock\(\);\s*if \(ggml_sycl_global_plan_snapshot\(\)\.get\(\) != "
                       r"current\.get\(\)\) \{\s*return busy\(", txn)
    refit = txn.find("residency = ggml_sycl::plan_runtime_kv_residency(in);", max(finish, 0))
    if begin < 0 or retired is None or unlock is None or finish < 0 or not begin < unlock.start() < finish:
        found.append("the yield is finished under the inventory lock")
    if relock is None or not finish < relock.start() < refit:
        found.append("the re-fit runs without re-taking the lock and re-checking the plan")

    started = strip_comments(function(cache_cpp, YIELD_SIGNATURE))
    if re.search(r"\bwait(_and_throw)?\(|\.clear\(\)", started):
        found.append("the yield's begin waits or drops handles")
    finished = strip_comments(function(cache_cpp, YIELD_FINISH_SIGNATURE))
    helper = strip_comments(function(cache_cpp, YIELD_FINISH_RELEASE_SIGNATURE))
    guarded = re.search(r"if \(!release\.owners\.empty\(\)\) \{\s*finish_optional_layout_release\(release, result\);",
                        finished)
    if guarded is None or "wait" in finished or "wait_and_throw(" not in helper:
        found.append("the yield's finish waits when nothing was retired")
    return found


def test_yield_lock_seam() -> None:
    assert yield_lock_violations(GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()) == []


def _lock_mutation(path: Path, old: str, new: str, expected: str, label: str) -> None:
    cpp, cache = GGML_SYCL_CPP.read_text(), UNIFIED_CACHE_CPP.read_text()
    if path == GGML_SYCL_CPP:
        _assert_witnessed(cpp, cpp.replace(old, new, 1), lambda c: yield_lock_violations(c, cache), expected, label)
    else:
        _assert_witnessed(cache, cache.replace(old, new, 1), lambda c: yield_lock_violations(cpp, c), expected, label)


def test_mutation_finish_under_lock_is_witnessed() -> None:
    _lock_mutation(GGML_SYCL_CPP, "                ggml_sycl_optional_layouts_retired();\n                lock.unlock();\n",
                   "                ggml_sycl_optional_layouts_retired();\n", "finished under the inventory lock",
                   "unlock dropped")


def test_mutation_no_plan_recheck_is_witnessed() -> None:
    _lock_mutation(GGML_SYCL_CPP, 'return busy("busy (plan changed while optional layout copies were released)");',
                   "(void) 0;", "re-checking the plan", "re-check dropped")


def test_mutation_begin_waits_is_witnessed() -> None:
    _lock_mutation(UNIFIED_CACHE_CPP, "    result.retired = release.owners.size();\n    return release;\n",
                   "    result.retired = release.owners.size();\n    release.readers_done.wait_and_throw();\n    return release;\n",
                   "begin waits or drops handles", "wait moved into begin")


def test_mutation_begin_drops_mirrors_is_witnessed() -> None:
    _lock_mutation(UNIFIED_CACHE_CPP, "    result.retired = release.owners.size();\n    return release;\n",
                   "    release.mirrors.clear();\n    result.retired = release.owners.size();\n    return release;\n",
                   "begin waits or drops handles", "mirror drop moved into begin")


def test_mutation_finish_waits_unretired_is_witnessed() -> None:
    _lock_mutation(UNIFIED_CACHE_CPP, "    if (!release.owners.empty()) {\n        finish_optional_layout_release(release, result);\n    }\n",
                   "    finish_optional_layout_release(release, result);\n",
                   "waits when nothing was retired", "guard dropped")


# One abort switch for ownership, lifetime and plan defects:
# GGML_SYCL_STRICT_LEASES=1, read once in unified-cache.cpp and read everywhere
# else through ggml_sycl_strict_enabled(). The [CONTEXT-PLAN-BUG] sites keep
# their own tag; a second variable for them would be a second source for one
# fact, and so would a second reader of this one or a second name for the
# accessor.
STRICT_SWITCH_DIRS = ("ggml/src/ggml-sycl", "src", "common", "tools")
STRICT_SWITCH_SUFFIXES = {".c", ".cpp", ".h", ".hpp"}
# Assembled, so a grep of the tree finds the one real reader and no mention of
# the retired switch. The quoted name, closing quote included, appears only
# where the variable is read: every message that names it says "=1".
STRICT_LEASES_LITERAL = '"GGML_SYCL_' + 'STRICT_LEASES"'
RETIRED_STRICT_SWITCH = "GGML_SYCL_" + "STRICT_PLAN"
STRICT_ACCESSOR = "ggml_sycl_strict_enabled"
STRICT_ACCESSOR_USE = re.compile(r"(?:::)?(?:ggml_sycl::)?\bggml_sycl_strict_enabled\s*\(\s*\)")
STRICT_CACHE_CPP = "ggml/src/ggml-sycl/unified-cache.cpp"
STRICT_MEM_HANDLE_CPP = "ggml/src/ggml-sycl/mem-handle.cpp"


def strict_switch_violations(sources: dict[str, str]) -> list[str]:
    found: list[str] = []
    readers: list[str] = []
    for name, text in sources.items():
        if RETIRED_STRICT_SWITCH in text:
            found.append(f"{name} names {RETIRED_STRICT_SWITCH}, a second strict switch")
        if STRICT_LEASES_LITERAL not in text and STRICT_ACCESSOR not in text:
            continue
        code = strip_comments(text)
        readers += [name] * code.count(STRICT_LEASES_LITERAL)
        # Every site asks the accessor itself, as an if condition: a function
        # that forwards it, or a value cached from it, is a second name for the
        # one fact. Only its declaration and definition name it otherwise.
        if re.search(r"\breturn\s+" + STRICT_ACCESSOR_USE.pattern + r"\s*;", code):
            found.append(f"{name} wraps ggml_sycl_strict_enabled() in a second name")
        for use in STRICT_ACCESSOR_USE.finditer(code):
            before = code[max(0, use.start() - 16):use.start()]
            after = code[use.end():use.end() + 3]
            declared = re.search(r"\bbool\s+$", before) is not None
            condition = re.search(r"\bif\s*\(\s*$", before) is not None and after.startswith(")")
            if not declared and not condition:
                found.append(f"{name} uses ggml_sycl_strict_enabled() other than as an if condition")
                break
    if readers != [STRICT_CACHE_CPP]:
        found.append(f"GGML_SYCL_STRICT_LEASES is not read exactly once, in unified-cache.cpp: {readers}")
    cache = strip_comments(sources.get(STRICT_CACHE_CPP, ""))
    if not re.search(r"bool ggml_sycl_strict_enabled\(\) \{\s*return strict_lease_checks_enabled\(\);\s*\}", cache):
        found.append("ggml_sycl_strict_enabled() does not return the one STRICT_LEASES reading")
    if cache.count("strict_lease_checks_enabled()") != 2:
        found.append("strict_lease_checks_enabled() is called other than by ggml_sycl_strict_enabled()")
    mem = sources.get(STRICT_MEM_HANDLE_CPP, "")
    for report in ("void report_retained_reap_backstop(", "void report_retained_reap_ownerless("):
        body = function_or_none(mem, report)
        if body is None or not re.search(r"if \(ggml_sycl_strict_enabled\(\)\) \{\s*GGML_ABORT\(\s*"
                                         r"\"\[CONTEXT-PLAN-BUG\]", strip_comments(body)):
            found.append(f"{report}...) does not abort under ggml_sycl_strict_enabled()")
    return found


def _strict_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for d in STRICT_SWITCH_DIRS:
        for path in sorted((ROOT / d).rglob("*")):
            if path.suffix in STRICT_SWITCH_SUFFIXES and "node_modules" not in path.parts and path.is_file():
                sources[str(path.relative_to(ROOT))] = path.read_text(errors="replace")
    return sources


def test_one_strict_switch() -> None:
    assert strict_switch_violations(_strict_sources()) == []


def _strict_mutation(name: str, old: str, new: str, expected: str, label: str) -> None:
    sources = _strict_sources()
    assert old in sources[name], f"{label}: anchor missing"
    mutated = sources[name].replace(old, new, 1)
    _assert_witnessed(sources[name], mutated, lambda text: strict_switch_violations({**sources, name: text}),
                      expected, label)


STRICT_ANCHOR = "namespace {\n\n// Whether an event-bound record's event is known complete"


def _strict_insert(code: str, expected: str, label: str) -> None:
    _strict_mutation(STRICT_MEM_HANDLE_CPP, STRICT_ANCHOR, code + "\n\n" + STRICT_ANCHOR, expected, label)


def test_mutation_strict_plan_getenv_readded_is_witnessed() -> None:
    _strict_insert(f'static bool strict_plan() {{ return std::getenv("{RETIRED_STRICT_SWITCH}") != nullptr; }}',
                   f"names {RETIRED_STRICT_SWITCH}", "retired switch's getenv re-added")


def test_mutation_second_strict_leases_getenv_is_witnessed() -> None:
    _strict_insert(f"static bool strict() {{ return std::getenv({STRICT_LEASES_LITERAL}) != nullptr; }}",
                   "not read exactly once", "second STRICT_LEASES getenv")


def test_mutation_bare_strict_leases_getenv_is_witnessed() -> None:
    _strict_insert(f"static bool strict() {{ return getenv( {STRICT_LEASES_LITERAL} ) != nullptr; }}",
                   "not read exactly once", "bare, spaced STRICT_LEASES getenv")


def test_mutation_strict_leases_reader_outside_backend_is_witnessed() -> None:
    _strict_mutation("src/llama.cpp", "#include", f"static const char * strict_env = getenv({STRICT_LEASES_LITERAL});\n#include",
                     "not read exactly once", "STRICT_LEASES reader in src/")


def test_mutation_strict_wrapper_reintroduced_is_witnessed() -> None:
    _strict_insert("bool strict_plan_checks_enabled() {\n    return ggml_sycl_strict_enabled();\n}",
                   "wraps ggml_sycl_strict_enabled()", "wrapper reintroduced")


def test_mutation_qualified_strict_wrapper_is_witnessed() -> None:
    _strict_insert("static bool strict_plan() { return ggml_sycl::ggml_sycl_strict_enabled(); }",
                   "wraps ggml_sycl_strict_enabled()", "namespace-qualified wrapper")


def test_mutation_cached_strict_wrapper_is_witnessed() -> None:
    _strict_insert("static bool strict_plan() {\n    static const bool cached = ggml_sycl_strict_enabled();\n"
                   "    return cached;\n}", "other than as an if condition", "cached wrapper")


def test_mutation_leaked_lease_abort_bypasses_accessor_is_witnessed() -> None:
    _strict_mutation(STRICT_CACHE_CPP, "        if (ggml_sycl_strict_enabled()) {\n            GGML_ABORT(\"[UNIFIED-CACHE] leaked",
                     "        if (strict_lease_checks_enabled()) {\n            GGML_ABORT(\"[UNIFIED-CACHE] leaked",
                     "called other than by ggml_sycl_strict_enabled()", "leaked-lease abort reads the TU static")


def test_mutation_report_ungated_is_witnessed() -> None:
    _strict_mutation(STRICT_MEM_HANDLE_CPP, "    if (ggml_sycl_strict_enabled()) {\n        GGML_ABORT(\n"
                     "            \"[CONTEXT-PLAN-BUG] retained-reap backstop",
                     "    if (false) {\n        GGML_ABORT(\n            \"[CONTEXT-PLAN-BUG] retained-reap backstop",
                     "report_retained_reap_backstop", "backstop abort ungated")


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

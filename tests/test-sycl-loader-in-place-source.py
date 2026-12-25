#!/usr/bin/env python3
"""Source contract: on a load that does not map files, the loader's SYCL_Host buffer is a charged host term, and
S1-PRELOAD serves a host-planned expert from it in place under the buffer's owner, which the model owns.

The runtime halves are the host-only test sycl-loader-in-place-terms (the WEIGHT zone's terms over a hand-built plan)
and the lead-run device tests and gates. This gate pins what those cannot see: who owns a loader chunk, where its
leak check runs on every teardown path, the preload's in-place gate, and the refusal when a host-planned expert would
be registered without an owner. Each clause is a function over the comment-stripped tree (one clause reads the raw
text) that returns its problems; `--self-test` runs each witness mutant below in memory and requires its clause to
report it, and the unmodified tree to pass.

Ownership and teardown (gs = ggml-sycl.cpp)
  O1. A SYCL_Host buffer allocated inside a model load is owned by that model: ggml_sycl_host_buft_alloc mints its row
      with the owner {MODEL, model id} from ggml_sycl_loading_model_id(), which takes the id from the load effect the
      host-weight registration takes, and records the chunk with ggml_sycl_model_host_chunk_minted. Such a buffer
      keeps no BUFFER owner (owner_id 0, so free_buffer runs no BUFFER check), and the "Accepted deviation" note at
      the intent builder is gone (raw text).
  O2. The MODEL check of a model's slot release runs after unified_cache_release_model_slot: the entries that serve
      host experts in place hold the chunk until the reclaim, so a row is a leak only once it outlives the reclaim.
      The release forgets the model's chunk record after the check.
  O3. A load that rolls back keeps its leak check: free_buffer reports each freed chunk
      (ggml_sycl_model_host_chunk_freed), abort_owner_effects marks the rollback after its own
      unified_cache_release_model_slot (ggml_sycl_model_host_chunks_rolled_back), and the model's MODEL check runs
      once both have happened (ggml_sycl_model_host_chunks_check).

The preload
  P1. register_host_aos_expert serves a host-planned PINNED expert in place when the plan's loader serves host experts,
      through ggml_sycl_loader_buffer_owner, which accepts only a SYCL_Host chunk (its free_buffer) with no claim,
      lifetime MODEL, a chunk a model's load minted (model_id != 0), the expert inside the chunk, and an owner
      moe_stream_owner_streamable() accepts for the device.
  P2. No silent degrade: a host expert with no owner is counted, never registered, and the load refuses after the
      sweep with one ERROR line naming the count and the bytes, and a runtime_error.
  P4. No copy fallback: when the plan serves an expert from the loader's chunk and the gate refuses it, the plan sized
      no block for a copy, so the expert is counted with the gate's reason and returns before any room is asked
      (ggml_sycl_host_expert_alloc), and the load refuses after the sweep with one ERROR line naming the count, the
      bytes and the gate's reason, and a runtime_error.
  P3. The plan's loader term and its replay of the loader's buffers are checked against what the load holds, when one
      pool holds the loader's buffer (loader_device >= 0). A [HOST-PLAN-BUG] WARN names a loader_residency term short
      of the model's live SYCL_Host bytes on loader_device. A second, from host_zone_weight_growth_check (hpp), names a
      WEIGHT zone of loader_device's existing cache grown past the plan: from the baseline this load took, its capacity
      once the late pass decided the zones (ggml_sycl_model_host_weight_baseline_note, written there only), to its
      capacity at the preload, read once for the check and its pass line, against the loader_grown of the plan's
      recorded terms on loader_device. A load that took no baseline, or whose device has no cache or no configured host
      zones at the preload, says so at WARN, and a check that passed says so at INFO, so a log can tell a pass from no
      check.

The charge (ucc = unified-cache.cpp)
  C1. placement_plan_host_weight_zone_terms reads the loader facts, charges loader_residency only when one pool holds
      the buffer (loader_holds_weights && loader_device >= 0), sums it at TENSOR_ALIGNMENT and reports loader_served;
      populate_host_zone_sizing compares through matches_charge(plan.weight_host_bytes) and records the term as
      host_zone_loader_bytes. Each card's pool commits its own share: the zone configuration takes the card from its
      caller (int device), sizes the zones and checks its growth through
      placement_plan_host_zone_commit_terms_on_device(..., device), and names a card that leaves the term out on a
      WARN line.
  C2. The fact has one source: placement_plan_copy_host_backing_fact sets the loader facts from
      placement_loader_fact_for(info.load_maps_files, info.load_weights_evictable, info.load_loader_device, <builder's
      device>), and the kv_info fill sets load_weights_evictable from ggml_backend_sycl_weights_evictable() and
      load_loader_device from the scheduler's device count: device 0 when it sees one device, -1 otherwise.
  C3. The loader's buffers are charged as the pinned pool holds them (hpp = unified-cache.hpp), so once the plan
      admits, no loader pool growth fails (with C4's refusal): the commit terms size the zone with
      placement_loader_pool_footprint_for over plan.loader_tensor_bytes, at the buffer type's maximum size
      (host_zone_buffer_max_size of plan.loader_buffer_cap and the pool's chunk) and the pool's chunk: the WEIGHT
      zone is the record less host_zone_loader_bytes plus the footprint's zone bytes (loader_zone), and the chunks
      the pool grows for an oversize buffer are loader_grown, which total() counts. A card that does not hold the
      buffer sheds both. populate_host_zone_sizing records the tensors from its inventory, the one writer; the fact
      copy copies the cap from info.load_loader_buffer_cap, which the kv_info fill takes from the buffer type's chunk
      cap; and ggml_sycl_host_buft_max_size answers through host_zone_buffer_max_size, so the plan and the buffer
      type share one rule. The replay and the pool share theirs too: the replay sizes each buffer with
      pinned_chunk_pool::zone_grow_request at host_buft_alloc_alignment, the alignment ggml_sycl_host_buft_alloc
      allocates at, and a grown chunk with pinned_chunk_pool::chunk_footprint_for, the one definition every pool
      growth asks. zone_grow_request is one definition, the block tlsf_allocator::round_request makes of the request,
      which unified_alloc's fragmentation path and allocate_from_chunks grow by and nothing restates; pinned-pool.cpp
      spells no grain literal.
  C4. Once the plan admits, no loader pool growth fails where the pool's own budget is at least the plan's host
      budget. placement_plan_loader_pool_refusal (hpp) names
      "loader-pool-over-budget" for a plan charged the loader term (loader_holds_weights, loader_device >= 0,
      host_zone_loader_bytes > 0) whose commit total, loader_grown included (host_zone_terms.total()), exceeds
      host_budget; ggml_sycl_stage_refuse_loader_pool_plan logs it on one ERROR line, and the stage returns
      GGML_SYCL_LIFECYCLE_PLAN_REJECTED on it in both passes, for each late decision and for the early candidate. A
      plan without the term keeps the ledger's WARN-only check.
  C5. The term and the replay count exactly the tensors the loader places in its SYCL_Host buffer, through one fact and
      one per-entry rule. placement_loader_holds_host_dense (hpp) is the fact: the loader holds a host-planned dense
      weight unless the inventory is unbound (the early pass's and the dry run's, which name every weight of the file)
      and the host weight layout is not OFF, the layouts that put such a weight in a CPU-owned buffer. The fact copy sets
      plan.loader_holds_host_dense from info.host_weight_layout and info.load_inventory_unbound;
      placement_plan_loader_holds_entry (hpp) applies it to an entry (host-planned, dense, not file-mapped); the
      loader_residency sum and placement_plan_loader_tensor_bytes, the replay's tensors, both ask it; and
      populate_host_zone_sizing records the replay's tensors from that function. The early pass and the dry run mark
      their inventory unbound, and the late pass, whose inventory keeps only the tensors on SYCL buffers, marks it bound.
  C6. The layout byte has one reader. host_weight_layout_facts_of (hpp) switches over enum
      ggml_sycl_host_weight_layout with a case for each value and no default, so a new value is a -Wswitch warning,
      and reads any other byte as unknown, held by the loader and CPU-owned: the side that charges more. A byte above
      the last layout is answered before the cast, since the enum has no fixed underlying type. The fact
      (C5) and placement_host_backing_when_host (ucc) ask it, and no other code compares the byte with a value.
      ggml_sycl_inventory_malformed (gs), the refusal point of every entry point, refuses an unknown byte and names it.

Another live model's bytes in the shared zone (llama.cpp-3f0i; the figures and the rules run in
test-sycl-two-model-placement --arena)
  M1. A plan neither side can hold beside the live models is refused at the stage:
      ggml_sycl_stage_refuse_other_models_plan asks placement_plan_other_models_refusal, logs one ERROR line and answers
      true; the late and the early pass return GGML_SYCL_LIFECYCLE_PLAN_REJECTED on it, the late one before any host
      zone is configured and the early one before the probe plan is staged; and the host ledger's WARN asks the same
      predicate, so it does not say that plan is kept.
  M2. A planned weight the preload cannot place ends the load, not the process: the three s1_refuse_no_room calls sit in
      branches with no GGML_ABORT and in no try block; the refusal drains, logs one ERROR and throws, and the preload's
      call is in no try block; a failed wait in the drain leaves no later copy unwaited, and the final drain of a load
      still fails on it.
  M3. The held figure ends with its load: the call that ends an outer load holds a scope object that clears it on every
      return and throw from there, the finisher effect's included, and so does the recovery arm that ends one; a load
      that fails to begin clears it too, and unified_cache::end_model_load zeroes it.

Run: python3 -I tests/test-sycl-loader-in-place-source.py [--self-test]
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GS = "ggml/src/ggml-sycl/ggml-sycl.cpp"
UCC = "ggml/src/ggml-sycl/unified-cache.cpp"
HPP = "ggml/src/ggml-sycl/unified-cache.hpp"
PPH = "ggml/src/ggml-sycl/pinned-pool.hpp"
PPC = "ggml/src/ggml-sycl/pinned-pool.cpp"
FILES = (GS, UCC, HPP, PPH, PPC)
RAW = "raw:"  # the raw text of a file, for the one clause that reads a comment

_LEXEME_RE = re.compile(
    r'\b(?:u8|u|U|L)?R"(?P<delim>[^ ()\\\t\n]{0,16})\((?P<raw>.*?)\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"' r"|'(?:\\.|[^'\\\n])*'" r"|//[^\n]*" r"|/\*.*?\*/",
    flags=re.DOTALL,
)


def strip_comments(src: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if m.group("delim") is not None or tok[0] in "\"'":
            return tok
        return "\n" * tok.count("\n")

    return _LEXEME_RE.sub(repl, src)


def load_tree() -> dict:
    t = {}
    for rel in FILES:
        text = (ROOT / rel).read_text()
        t[rel] = strip_comments(text)
        t[RAW + rel] = text
    return t


def balanced(text: str, open_idx: int) -> str:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return ""


def body_of(text: str, signature_re: str) -> str:
    """The brace body after the one match of signature_re, or "" when it matches none or several times."""
    hits = list(re.finditer(signature_re, text))
    if len(hits) != 1:
        return ""
    brace = text.find("{", hits[0].end() - 1)
    return balanced(text, brace) if brace >= 0 else ""


def between(text: str, start: str, end: str) -> str:
    a = text.find(start)
    if a < 0:
        return ""
    b = text.find(end, a + len(start))
    return text[a:b] if b >= 0 else ""


def fn(t: dict, rel: str, name: str) -> str:
    return body_of(t[rel], rf"\bstatic\s+[\w:<>\s\*&]*?\b{name}\s*\([^;{{]*\)\s*(?:noexcept\s*)?\{{")


def ordered(text: str, first: str, second: str) -> bool:
    a = text.find(first)
    b = text.find(second)
    return a >= 0 and b >= 0 and a < b


MODEL_CHECK = "unified_cache_host_zone_owner_check(ggml_sycl::alloc_lifetime::MODEL"
RELEASE_SLOT = "ggml_sycl::unified_cache_release_model_slot("
REFUSAL_FMT = '"[S1-PRELOAD] %zu host-planned experts (%.1f MB) have no owner'
REFUSAL_THROW = 'throw std::runtime_error("S1 preload planned host experts have no owner");'
LOADER_BUG_FMT = "\"[HOST-PLAN-BUG] device=%d the loader_residency term is short of the loader's SYCL_Host buffer"
GROWTH_CHECK_CALL = (r"ggml_sycl::host_zone_weight_growth_check\s*\(\s*global_plan->loader_device\s*,\s*"
                     r"ggml_sycl::placement_plan_host_zone_commit_terms_on_device\s*\(\s*\*global_plan\s*,\s*"
                     r"global_plan->host_zone_terms\s*,\s*global_plan->loader_device\s*\)\s*,\s*baseline\s*,\s*"
                     r"capacity\s*\)")
# one reading of the WEIGHT capacity, so the figure the check judges is the figure the pass line prints
CAPACITY_READ = (r"\bconst\s+size_t\s+capacity\s*=\s*loader_cache->host_zone_capacity\s*\(\s*"
                 r"ggml_sycl::host_zone_id::WEIGHT\s*\)\s*;")
ZONES_TEST = r"if\s*\(\s*loader_cache\s*!=\s*nullptr\s*&&\s*loader_cache->host_zones_configured\s*\(\s*\)\s*\)\s*"
SKIP_FMT = "\"[HOST-PLAN] device=%d loader pool check skipped: %s at the preload"
LOADER_CACHE = (r"\bloader_cache\s*=\s*ggml_sycl::get_existing_unified_cache_for_device\s*\(\s*"
                r"global_plan->loader_device\s*\)")
BASELINE_READ = (r"ggml_sycl_model_host_weight_baseline\s*\(\s*model_id\s*,\s*global_plan->loader_device\s*,\s*"
                 r"&baseline\s*\)")
GROWTH_WARN = r'GGML_LOG_WARN\s*\(\s*"%s\\n"\s*,\s*growth_bug\.c_str\s*\(\s*\)\s*\)'
NO_BASELINE_FMT = "\"[HOST-PLAN] device=%d the loader pool check has no WEIGHT zone baseline"
GROWTH_PASS_FMT = "\"[HOST-PLAN] device=%d loader pool check passed: the WEIGHT zone grew %zu B"
# the pass line sits in the else arm of the growth WARN; the arm may read what it prints first, with no nested block
GROWTH_PASS = (GROWTH_WARN + r"\s*;\s*\}\s*else\s*\{[^{}]*?GGML_LOG_INFO\s*\(\s*" + re.escape(GROWTH_PASS_FMT))
BASELINE_NOTE = (r"ggml_sycl::ggml_sycl_configure_host_zones_for_plan\s*\(\s*cache\s*,\s*decision\.device\s*,\s*"
                 r"decision\.snapshot->plan\s*\)\s*;.{0,600}?ggml_sycl_model_host_weight_baseline_note\s*\(\s*"
                 r"owner\.model\.value\s*,\s*decision\.device\s*,\s*"
                 r"cache->host_zone_capacity\s*\(\s*ggml_sycl::host_zone_id::WEIGHT\s*\)\s*\)")
LOADER_DROP_FMT = "\"[HOST-PLAN] device=%d WEIGHT zone: loader_residency=0: the loader's SYCL_Host buffer"
GATE_REFUSAL_FMT = "\"[S1-PRELOAD] %zu host experts (%.1f MB) the plan serves from the loader's SYCL_Host buffer"
GATE_REFUSAL_THROW = 'throw std::runtime_error("S1 preload in-place host experts were refused by the loader buffer gate");'
GATE_REFUSAL_BLOCK = r"if\s*\(\s*loader_serves\s*&&\s*!\s*loader_in_place\s*\)\s*\{"


# ---- ownership and teardown ----


def clause_o1_model_owns_its_chunks(t: dict) -> list:
    problems = []
    alloc = fn(t, GS, "ggml_sycl_host_buft_alloc")
    if not alloc:
        return ["ggml_sycl_host_buft_alloc not found"]
    if not re.search(r"\bggml_sycl_loading_model_id\s*\(\s*\)", alloc):
        problems.append("the alloc does not take the loading model's id from ggml_sycl_loading_model_id()")
    if not re.search(r"alloc_owner_kind::MODEL\s*,\s*model_id\s*\}", alloc):
        problems.append("the alloc mints no {MODEL, model_id} owner")
    if "ggml_sycl_model_host_chunk_minted(" not in alloc:
        problems.append("the alloc does not record the model's chunk")
    if not re.search(r"owner_id\s*=\s*model_id\s*!=\s*0\s*\?\s*0\s*:", alloc):
        problems.append("a model-owned chunk keeps a BUFFER owner serial")
    model_id_fn = fn(t, GS, "ggml_sycl_loading_model_id")
    if "acquire_load_effect(" not in model_id_fn or "bound_candidate()" not in model_id_fn:
        problems.append("ggml_sycl_loading_model_id does not read the load effect of the bound candidate")
    if "Accepted deviation" in t[RAW + GS]:
        problems.append("the intent builder still calls the BUFFER owner of a model's chunk an accepted deviation")
    return problems


def clause_o2_model_check_after_reclaim(t: dict) -> list:
    body = fn(t, GS, "ggml_sycl_release_model_slot_resources")
    if not body:
        return ["ggml_sycl_release_model_slot_resources not found"]
    problems = []
    if body.count(MODEL_CHECK) != 0:
        problems.append("the slot release runs the MODEL check inline instead of through ggml_sycl_model_host_chunks_check")
    if not ordered(body, RELEASE_SLOT, "ggml_sycl_model_host_chunks_check("):
        problems.append("the MODEL check does not run after unified_cache_release_model_slot")
    if not ordered(body, "ggml_sycl_model_host_chunks_check(", "ggml_sycl_model_host_chunks_forget("):
        problems.append("the slot release does not forget the model's chunk record after its check")
    return problems


def clause_o3_rollback_keeps_its_check(t: dict) -> list:
    problems = []
    free_body = fn(t, GS, "ggml_backend_sycl_host_buffer_free_buffer")
    if not ordered(free_body, "ctx->buffer_handle = {};", "ggml_sycl_model_host_chunk_freed("):
        problems.append("free_buffer does not report a model's chunk after releasing its handle")
    abort_body = fn(t, GS, "ggml_sycl_abort_owner_effects_noexcept")
    if not ordered(abort_body, RELEASE_SLOT, "ggml_sycl_model_host_chunks_rolled_back("):
        problems.append("abort_owner_effects does not mark the rollback after its slot release")
    check = fn(t, GS, "ggml_sycl_model_host_chunks_check")
    if not re.search(re.escape(MODEL_CHECK) + r"\s*,\s*\{\s*ggml_sycl::alloc_owner_kind::MODEL\s*,", check):
        problems.append("ggml_sycl_model_host_chunks_check does not run the MODEL owner check")
    for name in ("ggml_sycl_model_host_chunk_freed", "ggml_sycl_model_host_chunks_rolled_back"):
        body = fn(t, GS, name)
        if not re.search(r"live\s*==\s*0", body) or "ggml_sycl_model_host_chunks_check(" not in body:
            problems.append(f"{name} does not run the check once the last chunk of a rolled-back load is gone")
    return problems


# ---- the preload ----


def register_lambda(t: dict) -> str:
    return between(t[GS], "auto register_host_aos_expert = ", "bool any_cached = false;")


def clause_p1_in_place_gate(t: dict) -> list:
    problems = []
    lam = register_lambda(t)
    if not lam:
        return ["register_host_aos_expert not found"]
    if "loader_serves_host_experts" not in lam:
        problems.append("the preload does not ask the plan whether its loader serves host experts")
    if "ggml_sycl_loader_buffer_owner(" not in lam:
        problems.append("the preload does not take the loader chunk's owner for an in-place expert")
    if "ggml_sycl_mapped_buffer_owner(" not in lam:
        problems.append("the preload lost the mapped in-place path")
    owner = fn(t, GS, "ggml_sycl_loader_buffer_owner")
    for needle, why in (
        ("ggml_backend_sycl_host_buffer_free_buffer", "the SYCL_Host identity"),
        ("ctx->claim", "the claim refusal"),
        ("alloc_lifetime::MODEL", "the lifetime check"),
        ("ctx->model_id == 0", "model_id check"),
        ("moe_stream_owner_streamable(", "the streamable owner check"),
        ("ctx->size", "the bounds check"),
    ):
        if needle not in owner:
            problems.append(f"ggml_sycl_loader_buffer_owner has no {why}")
    return problems


def clause_p2_no_silent_degrade(t: dict) -> list:
    problems = []
    lam = register_lambda(t)
    if re.search(r"host_owner\s*=\s*\{\s*\}\s*;", lam):
        problems.append("the preload still clears an expert's owner and registers it unowned")
    if "host_expert_unowned_count" not in lam:
        problems.append("the preload does not count a host expert left with no owner")
    body = fn(t, GS, "ggml_sycl_preload_model_weights")
    if body.count(REFUSAL_FMT) != 1:
        problems.append("the preload has no single refusal line for host experts with no owner")
    if not ordered(body, REFUSAL_FMT, REFUSAL_THROW):
        problems.append("the refusal line is not followed by the load's refusal")
    return problems


def clause_p4_gate_refusal_refuses_the_load(t: dict) -> list:
    problems = []
    lam = register_lambda(t)
    if not lam:
        return ["register_host_aos_expert not found"]
    hit = re.search(GATE_REFUSAL_BLOCK, lam)
    if not hit:
        problems.append("the preload has no branch for an in-place expert the loader gate refused")
    else:
        block = balanced(lam, hit.end() - 1)
        if "host_expert_loader_refused_count" not in block or "host_expert_loader_refused_reason" not in block:
            problems.append("a refused in-place expert is not counted with the gate's reason")
        if not re.search(r"\breturn\s+false\s*;", block):
            problems.append("a refused in-place expert falls through to the copy")
        alloc = lam.find("ggml_sycl_host_expert_alloc(")
        if alloc >= 0 and alloc < hit.start():
            problems.append("room is asked for an in-place expert before the gate's refusal returns")
    if "did not size" in lam:
        problems.append("a refused in-place expert is still copied into a block the plan did not size")
    body = fn(t, GS, "ggml_sycl_preload_model_weights")
    if body.count(GATE_REFUSAL_FMT) != 1:
        problems.append("the preload has no single refusal line for in-place experts the gate refused")
    if not ordered(body, GATE_REFUSAL_FMT, GATE_REFUSAL_THROW):
        problems.append("the gate's refusal line is not followed by the load's refusal")
    if "host_expert_loader_refused_reason[" not in body:
        problems.append("the gate's refusal line does not name the gate's reason")
    return problems


def clause_p3_loader_term_checked(t: dict) -> list:
    body = fn(t, GS, "ggml_sycl_preload_model_weights")
    problems = []
    if LOADER_BUG_FMT not in body:
        problems.append("the preload does not check the loader's SYCL_Host bytes against the plan")
    if "ggml_sycl_model_host_chunk_bytes(" not in body or ".loader_residency" not in body:
        problems.append("the check does not compare the model's live chunk bytes with loader_residency")
    # The term is charged whenever one pool holds the buffer, the multi-device plan's included, and that pool is
    # loader_device's, which need not be the plan's device.
    if not re.search(r"global_plan->loader_holds_weights\s*&&\s*global_plan->loader_device\s*>=\s*0", body):
        problems.append("the check does not run whenever the plan charges the loader term")
    if not re.search(r"ggml_sycl_model_host_chunk_bytes\s*\(\s*model_id\s*,\s*global_plan->loader_device\s*\)", body):
        problems.append("the check does not count the chunks in loader_device's pool")
    # The growth: the WEIGHT zone's growth from the late pass's baseline to the preload, against the plan's record of it.
    if not re.search(GROWTH_CHECK_CALL, body):
        problems.append("the preload does not check loader_device's WEIGHT zone growth against the plan's recorded terms")
    if not re.search(LOADER_CACHE, body):
        problems.append("the growth check does not read loader_device's existing cache")
    if not re.search(BASELINE_READ, body):
        problems.append("the growth check does not measure from the baseline this load took")
    if not re.search(GROWTH_WARN, body):
        problems.append("a WEIGHT zone grown past the plan is not logged at WARN")
    if NO_BASELINE_FMT not in body:
        problems.append("a load that took no baseline skips the growth check without saying so")
    if not re.search(GROWTH_PASS, body):
        problems.append("a growth check that passed says nothing, so a log cannot tell it from a check that never ran")
    if not re.search(CAPACITY_READ, body) or len(re.findall(r"\bhost_zone_capacity\s*\(", body)) != 1:
        problems.append("the preload reads the WEIGHT capacity other than once for the check and its pass line")
    # A device with no cache or no configured zones at the preload skips the check, and says so.
    zones = re.search(ZONES_TEST, body)
    if not zones or body[zones.end():zones.end() + 1] != "{":
        problems.append("the growth check is not guarded by the device's configured host zones")
    else:
        rest = body[zones.end() + len(balanced(body, zones.end())) + 2:]  # past the block's two braces
        skip = re.match(r"\s*else\s*\{", rest)
        if not skip or SKIP_FMT not in balanced(rest, skip.end() - 1):
            problems.append("a device with no cache or no configured host zones skips the growth check silently")
    helper = body_of(t[HPP], r"\binline\s+std::string\s+host_zone_weight_growth_check\s*\(")
    for needle in ('"[HOST-PLAN-BUG] device="', "terms.loader_grown", "planned=", "actual=", "excess="):
        if needle not in helper:
            problems.append(f"host_zone_weight_growth_check does not name {needle}")
    # The bound is inclusive: a zone grown by exactly loader_grown is within the plan.
    if not re.search(r"if\s*\(\s*capacity\s*<=\s*planned\s*\)\s*\{\s*return\s*\{\s*\}\s*;", helper):
        problems.append("host_zone_weight_growth_check does not pass a zone grown by exactly loader_grown")
    stage = body_of(t[GS], STAGE_SIG)
    if not re.search(BASELINE_NOTE, stage, flags=re.DOTALL):
        problems.append("the late pass does not take this load's WEIGHT zone baseline once it decided the zones")
    if len(re.findall(r"\bggml_sycl_model_host_weight_baseline_note\s*\(", t[GS])) != 2:
        problems.append("the WEIGHT zone baseline has a writer other than the late pass")
    return problems


# ---- the charge ----

HOLDS_ENTRY = r"\bplacement_plan_loader_holds_entry\s*\(\s*plan\s*,\s*entry\s*\)"
UNBOUND_EARLY = r"(int\s+ggml_sycl_compute_placement_plan_early_impl\s*\(.*?populate_inventory_globals\s*\([^;]*\);\s*)" \
                r"g_placement_kv_info\.load_inventory_unbound\s*=\s*true\s*;"
UNBOUND_LATE = r"(ggml_sycl_set_tensor_inventory_impl\s*\([^;{]*\)\s*\{.*?populate_inventory_globals\s*\([^;]*\);\s*)" \
               r"g_placement_kv_info\.load_inventory_unbound\s*=\s*false\s*;"
UNBOUND_DRY = r"(ggml_sycl_inventory_fill_kv_info\s*\(\s*kv\s*,\s*inventory\s*\)\s*;\s*)" \
              r"kv\.load_inventory_unbound\s*=\s*true\s*;"


def clause_c1_terms(t: dict) -> list:
    problems = []
    terms = body_of(t[UCC], r"\bhost_weight_zone_terms\s+placement_plan_host_weight_zone_terms\s*\(")
    for needle in ("plan.loader_holds_weights", "plan.loader_serves_host_experts", "TENSOR_ALIGNMENT",
                   "terms.loader_residency", "terms.loader_served"):
        if needle not in terms:
            problems.append(f"placement_plan_host_weight_zone_terms does not use {needle}")
    # A buffer split across the scheduler's devices is in no one pool, so no zone can commit it.
    if not re.search(r"plan\.loader_holds_weights\s*&&\s*plan\.loader_device\s*>=\s*0", terms):
        problems.append("placement_plan_host_weight_zone_terms charges the loader term when no one pool holds it")
    populate = fn(t, UCC, "populate_host_zone_sizing")
    if not re.search(r"!\s*weight_terms\.matches_charge\s*\(\s*plan\.weight_host_bytes\s*\)", populate):
        problems.append("populate_host_zone_sizing does not compare the terms through matches_charge")
    if not re.search(r"\bplan\.host_zone_loader_bytes\s*=\s*weight_terms\.loader_residency\s*;", populate):
        problems.append("populate_host_zone_sizing does not record the loader term beside the WEIGHT zone")
    writes = re.findall(r"(?:\.|->)host_zone_loader_bytes\s*=(?!=)", t[UCC] + t[GS])
    if len(writes) != 1:
        problems.append(f"host_zone_loader_bytes is written {len(writes)} time(s), want 1")
    # Every card's zones are configured from the one plan, and only loader_device's pool holds the buffer.
    configure = body_of(t[GS], r"\bstatic\s+void\s+ggml_sycl_configure_host_zones_for_plan\s*\([^;{]*\bint\s+device\s*,"
                               r"[^;{]*plan_owner\s*\)\s*\{")
    if not configure:
        return problems + ["the plan-owner overload of ggml_sycl_configure_host_zones_for_plan, taking the card from "
                           "its caller, not found"]
    per_card = re.findall(r"placement_plan_host_zone_commit_terms_on_device\s*\(\s*plan\s*,[^;]*?,\s*device\s*\)",
                          configure)
    if len(per_card) != 2:
        problems.append(f"the zone configuration takes {len(per_card)} of its two figures (the zones it sizes and the "
                        "growth it checks) as this card's share, want 2")
    if not re.search(r"host_zone_commit_check\s*\(\s*device\s*,\s*ggml_sycl::"
                     r"placement_plan_host_zone_commit_terms_on_device\s*\(\s*plan\s*,\s*plan\.host_zone_terms\s*,",
                     configure):
        problems.append("the commit check does not compare this card's growth with its share of the plan's record")
    if configure.count(LOADER_DROP_FMT) != 2:
        problems.append("the zone configuration does not name a card that leaves the loader term out, whether the "
                        "buffer is in another card's pool or split across the cards")
    return problems


def clause_c2_one_fact(t: dict) -> list:
    problems = []
    copy = fn(t, UCC, "placement_plan_copy_host_backing_fact")
    if not re.search(r"placement_loader_fact_for\s*\(\s*info\.load_maps_files\s*,\s*info\.load_weights_evictable\s*,"
                     r"\s*info\.load_loader_device\s*,", copy):
        problems.append("the fact copy does not derive the loader fact from the load's inputs")
    for field in ("plan.loader_holds_weights", "plan.loader_device", "plan.loader_serves_host_experts"):
        if field not in copy:
            problems.append(f"the fact copy does not set {field}")
    if not re.search(r"\bkv\.load_weights_evictable\s*=\s*ggml_backend_sycl_weights_evictable\s*\(\s*\)\s*;", t[GS]):
        problems.append("the kv_info fill does not take load_weights_evictable from the backend")
    # The scheduler sees one device when it collapses several to device 0, and then libllama binds that device's
    # SYCL_Host buffer type for every layer.
    if not re.search(r"\bkv\.load_loader_device\s*=\s*ggml_backend_sycl_get_device_count\s*\(\s*\)\s*==\s*1\s*\?\s*0\s*:"
                     r"\s*-1\s*;", t[GS]):
        problems.append("the kv_info fill does not take load_loader_device from the scheduler's device count")
    for rel in (GS, UCC):
        # A member write: the [HOST-PLAN] line's "loader_device=%d" is a string, not a write.
        writes = re.findall(r"(?:\.|->)loader_(?:holds_weights|device|serves_host_experts)\s*=(?!=)", t[rel])
        allowed = 3 if rel == UCC else 0
        if len(writes) != allowed:
            problems.append(f"{rel} writes a loader fact {len(writes)} time(s), want {allowed}")
    return problems


REPLAY_REQUEST = (r"\bbytes\s*=\s*pinned_chunk_pool::zone_grow_request\s*\(\s*buffer\s*,\s*"
                  r"host_buft_alloc_alignment\s*\)")
GROW_REQUEST_SIG = r"\bstatic\s+size_t\s+zone_grow_request\s*\("
ZONE_GROW_CALL = (r"\bneed\s*=\s*pinned_chunk_pool::zone_grow_request\s*\(\s*alloc_size\s*,\s*alignment\s*\)\s*;\s*"
                  r"if\s*\(\s*!\s*ucache->host_zone_grow\s*\(\s*zone\s*,\s*need\s*\)")
HOST_BUFT_ALLOC = "ggml_sycl_host_buft_alloc"


def clause_c3_pool_footprint(t: dict) -> list:
    problems = []
    terms = body_of(t[HPP], r"\binline\s+host_zone_commit_terms\s+placement_plan_host_zone_commit_terms\s*\(")
    if not terms:
        return ["placement_plan_host_zone_commit_terms not found in unified-cache.hpp"]
    if not re.search(r"\bplacement_loader_pool_footprint_for\s*\(\s*plan\.loader_tensor_bytes\s*,\s*"
                     r"host_zone_buffer_max_size\s*\(\s*plan\.loader_buffer_cap\s*,\s*chunk_bytes\s*\)\s*,\s*"
                     r"chunk_bytes\s*\)", terms):
        problems.append("the commit terms do not replay the loader's buffers at the buffer type's maximum size")
    if not re.search(r"\bterms\.loader_zone\s*=\s*\w+\.zone\s*;", terms):
        problems.append("the commit terms do not take loader_zone from the footprint")
    if not re.search(r"\bterms\.loader_grown\s*=\s*\w+\.grown\s*;", terms):
        problems.append("the commit terms do not take loader_grown from the footprint")
    # The record's rest is taken no lower than zero, so a hand-built record smaller than its term cannot wrap.
    if not re.search(r"\bterms\.weight\s*=\s*plan\.host_zone_weight_bytes\s*-\s*std::min\s*\(\s*"
                     r"plan\.host_zone_weight_bytes\s*,\s*plan\.host_zone_loader_bytes\s*\)\s*\+\s*"
                     r"terms\.loader_zone\s*;", terms):
        problems.append("the WEIGHT zone does not hold the loader's zone bytes in place of its raw bytes, the rest of "
                        "the record taken no lower than zero")
    if not re.search(r"size_t\s+total\s*\(\s*\)\s*const\s*\{\s*return\s+zones\s*\(\s*\)\s*\+\s*runtime\s*\+\s*"
                     r"rounding\s*\+\s*loader_grown\s*;", t[HPP]):
        problems.append("host_zone_commit_terms::total() does not count the chunks the loader grows")
    # One request rule and one chunk rule: the replay asks the pool's own, so the two cannot drift apart.
    replay = body_of(t[HPP], r"\binline\s+placement_loader_pool_footprint\s+placement_loader_pool_footprint_for\s*\(")
    if not re.search(REPLAY_REQUEST, replay):
        problems.append("the loader replay does not size each buffer by pinned_chunk_pool::zone_grow_request at "
                        "host_buft_alloc_alignment")
    if not re.search(r"\bpinned_chunk_pool::chunk_footprint_for\s*\(\s*chunk\s*,\s*bytes\s*\)\s*\.\s*backing", replay) \
            or "DEFAULT_ALIGNMENT" in replay or "block_grain" in replay:
        problems.append("the loader replay sizes a grown chunk by a rule of its own, not "
                        "pinned_chunk_pool::chunk_footprint_for")
    # The request a grown chunk is sized from is the block zone_alloc's TLSF takes, one definition every grower asks.
    rule = body_of(t[PPH], GROW_REQUEST_SIG)
    answers = [a.strip() for a in re.findall(r"\breturn\b([^;]*);", rule)]
    if len(re.findall(GROW_REQUEST_SIG, t[PPH] + t[PPC])) != 1 or "tlsf_allocator::round_request(" not in rule \
            or any(a != "0" and not a.startswith("tlsf_allocator::round_request(") for a in answers):
        problems.append("pinned_chunk_pool::zone_grow_request is not one definition sized by tlsf_allocator::"
                        "round_request")
    if not re.search(ZONE_GROW_CALL, t[UCC]):
        problems.append("unified_alloc's fragmentation path does not grow by pinned_chunk_pool::zone_grow_request")
    runtime_grow = body_of(t[PPC], r"\bvoid\s*\*\s*pinned_chunk_pool::allocate_from_chunks\s*\(")
    if not re.search(r"\bzone_grow_request\s*\(\s*size\s*,\s*alignment\s*\)", runtime_grow):
        problems.append("allocate_from_chunks does not grow by zone_grow_request")
    for rel in (UCC, PPC, PPH, HPP):
        if re.search(r"max\s*\(\s*alignment\s*,\s*(?:pinned_chunk_pool::)?DEFAULT_ALIGNMENT\s*\)", t[rel]):
            problems.append(f"{rel} restates the grow request's alignment slack")
    # The alignment the SYCL_Host buffer type allocates at is one named value, which the replay sizes by; the
    # allocation sets it once, so no later assignment can split the two.
    if not re.search(r"\binline\s+constexpr\s+size_t\s+host_buft_alloc_alignment\s*=", t[HPP]):
        problems.append("the SYCL_Host buffer type's allocation alignment is not named in unified-cache.hpp")
    buft_alloc = fn(t, GS, HOST_BUFT_ALLOC)
    if not re.search(r"\breq\.alignment\s*=\s*ggml_sycl::host_buft_alloc_alignment\s*;", buft_alloc) \
            or len(re.findall(r"\breq\.alignment\s*=[^=]", buft_alloc)) != 1:
        problems.append("ggml_sycl_host_buft_alloc does not allocate at ggml_sycl::host_buft_alloc_alignment alone")
    if re.search(r"\(\s*size_t\s*\)\s*256\b", t[PPC]):
        problems.append("pinned-pool.cpp spells the TLSF grain as a literal instead of tlsf_allocator::block_grain")
    if len(re.findall(r"\bchunk_footprint\s+chunk_footprint_for\s*\(", t[PPH] + t[PPC])) != 1:
        problems.append("the pool's chunk rule is not one definition")
    share = body_of(t[HPP], r"\binline\s+host_zone_commit_terms\s+placement_plan_host_zone_commit_terms_on_device\s*\(")
    if not re.search(r"\bon_device\.weight\s*-=\s*std::min\s*\(\s*on_device\.weight\s*,\s*terms\.loader_zone\s*\)", share):
        problems.append("a card that does not hold the loader's buffer does not shed its zone bytes")
    for field in ("loader_zone", "loader_grown"):
        if not re.search(rf"\bon_device\.{field}\s*=\s*0\s*;", share):
            problems.append(f"a card that does not hold the loader's buffer keeps its {field}")
    populate = fn(t, UCC, "populate_host_zone_sizing")
    if not re.search(r"\bplan\.loader_tensor_bytes\s*=\s*placement_plan_loader_tensor_bytes\s*\(", populate) or \
            "tensor_inventory" not in populate:
        problems.append("populate_host_zone_sizing does not record the loader's tensors from its inventory")
    writers = re.findall(r"(?:\.|->)loader_tensor_bytes\s*(?:=(?!=)|\.push_back|\.clear|\.assign)", t[UCC] + t[GS])
    if len(writers) != len(re.findall(r"(?:\.|->)loader_tensor_bytes\s*(?:=(?!=)|\.push_back|\.clear|\.assign)",
                                      populate)):
        problems.append("the loader's tensors are written outside populate_host_zone_sizing")
    copy = fn(t, UCC, "placement_plan_copy_host_backing_fact")
    if not re.search(r"\bplan\.loader_buffer_cap\s*=\s*info\.load_loader_buffer_cap\s*;", copy):
        problems.append("the fact copy does not copy the buffer type's chunk cap")
    if not re.search(r"\bkv\.load_loader_buffer_cap\s*=\s*ggml_backend_sycl_host_buffer_type_chunk_cap\s*\(\s*\)\s*;",
                     t[GS]):
        problems.append("the kv_info fill does not take the loader's buffer cap from the buffer type")
    max_size = fn(t, GS, "ggml_sycl_host_buft_max_size")
    if not re.search(r"\bggml_sycl::host_zone_buffer_max_size\s*\(\s*chunk_cap\s*,", max_size) or \
            "CHUNK_SIZE" in max_size:
        problems.append("ggml_sycl_host_buft_max_size states its own rule, not host_zone_buffer_max_size")
    return problems


STAGE_SIG = r"\bggml_sycl_lifecycle_result\s+ggml_backend_sycl_stage_load_inventory_plan\s*\([^)]*\)\s*\{"
LOADER_POOL_LATE = (r"if\s*\(\s*ggml_sycl_stage_refuse_loader_pool_plan\s*\(\s*decision\.snapshot->plan\.get\s*\(\s*\)\s*,"
                    r"\s*early\s*\)\s*\)\s*\{\s*return\s+GGML_SYCL_LIFECYCLE_PLAN_REJECTED\s*;")
LOADER_POOL_EARLY = (r"if\s*\(\s*early_candidate\s*&&\s*ggml_sycl_stage_refuse_loader_pool_plan\s*\(\s*early_candidate->plan"
                     r"\.get\s*\(\s*\)\s*,\s*early\s*\)\s*\)\s*\{\s*return\s+GGML_SYCL_LIFECYCLE_PLAN_REJECTED\s*;")


def clause_c4_loader_pool_refusal(t: dict) -> list:
    problems = []
    rule = body_of(t[HPP], r"\binline\s+std::string\s+placement_plan_loader_pool_refusal\s*\(")
    if not rule:
        return ["placement_plan_loader_pool_refusal not found in unified-cache.hpp"]
    for what, pattern in (
            ("the loader holding the weights", r"\bplan\.loader_holds_weights\b"),
            ("a loader_device", r"\bplan\.loader_device\s*>=\s*0"),
            ("a charged loader term", r"\bplan\.host_zone_loader_bytes\s*>\s*0"),
            ("the commit total, loader_grown included, against the budget",
             r"\bplan\.host_zone_terms\.total\s*\(\s*\)\s*>\s*plan\.host_budget\b"),
            ("the reason's name", r'"loader-pool-over-budget')):
        if not re.search(pattern, rule):
            problems.append(f"placement_plan_loader_pool_refusal does not test {what}")
    helper = fn(t, GS, "ggml_sycl_stage_refuse_loader_pool_plan")
    if not re.search(r"\bggml_sycl::placement_plan_loader_pool_refusal\s*\(\s*\*plan\s*\)", helper):
        problems.append("ggml_sycl_stage_refuse_loader_pool_plan does not ask placement_plan_loader_pool_refusal")
    if helper.count("GGML_LOG_") != 1 or "GGML_LOG_ERROR" not in helper:
        problems.append("ggml_sycl_stage_refuse_loader_pool_plan does not log the refusal on one ERROR line")
    stage = body_of(t[GS], STAGE_SIG)
    if not re.search(LOADER_POOL_LATE, stage):
        problems.append("the late pass does not refuse a decision's loader pool over the budget")
    if not re.search(LOADER_POOL_EARLY, stage):
        problems.append("the early pass does not refuse the candidate's loader pool over the budget")
    return problems


OTHER_LATE = (r"if\s*\(\s*ggml_sycl_stage_refuse_other_models_plan\s*\(\s*decision\.snapshot->plan\.get\s*\(\s*\)\s*,"
              r"\s*early\s*\)\s*\)\s*\{\s*return\s+GGML_SYCL_LIFECYCLE_PLAN_REJECTED\s*;")
OTHER_EARLY = (r"if\s*\(\s*early_candidate\s*&&\s*ggml_sycl_stage_refuse_other_models_plan\s*\(\s*early_candidate->plan"
               r"\.get\s*\(\s*\)\s*,\s*early\s*\)\s*\)\s*\{\s*return\s+GGML_SYCL_LIFECYCLE_PLAN_REJECTED\s*;")
PRELOAD_SIG = r"\bstatic\s+void\s+ggml_sycl_preload_model_weights\s*\(\s*\)\s*\{"
BEGIN_SIG = r"\bggml_sycl_lifecycle_result\s+ggml_backend_sycl_model_load_begin\s*\(\s*ggml_sycl_load_txn\s*\*\s*txn\s*\)\s*\{"
END_SIG = (r"\bggml_sycl_lifecycle_result\s+ggml_backend_sycl_model_load_end\s*\(\s*ggml_sycl_load_txn\s+txn\s*,[^)]*\)"
           r"\s*\{")
NO_ROOM_THROW = 'throw std::runtime_error("S1 preload could not place a planned weight on its device");'


def enclosing_blocks(text: str, pos: int) -> list:
    """The '{' of every brace block open at `pos`, outermost first, skipping string and char literals."""
    stack, i = [], 0
    while i < pos:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            stack.pop()
        i += 1
    return stack


def block_opens_with(text: str, brace: int, word: str) -> bool:
    return re.search(rf"\b{word}\s*\Z", text[max(0, brace - 40) : brace]) is not None


def clause_m1_other_models_refusal(t: dict) -> list:
    problems = []
    helper = fn(t, GS, "ggml_sycl_stage_refuse_other_models_plan")
    if not re.search(r"\bggml_sycl::placement_plan_other_models_refusal\s*\(\s*\*plan\s*\)", helper):
        problems.append("ggml_sycl_stage_refuse_other_models_plan does not ask placement_plan_other_models_refusal")
    if helper.count("GGML_LOG_") != 1 or "GGML_LOG_ERROR" not in helper:
        problems.append("ggml_sycl_stage_refuse_other_models_plan does not log the refusal on one ERROR line")
    if not re.search(r"\bGGML_LOG_ERROR\s*\(.*?;\s*return\s+true\s*;", helper, re.S):
        problems.append("ggml_sycl_stage_refuse_other_models_plan does not answer true for the plan it refused")
    stage = body_of(t[GS], STAGE_SIG)
    late = re.search(OTHER_LATE, stage)
    early = re.search(OTHER_EARLY, stage)
    configure = stage.find("ggml_sycl_configure_host_zones_for_plan(")
    probe = stage.find("lifecycle_stage_probe_placement_plan(")
    if not late or configure < 0 or late.start() > configure:
        problems.append("the late pass does not refuse the plan before a host zone is configured for it")
    if not early or probe < 0 or early.start() > probe:
        problems.append("the early pass does not refuse the candidate before it is staged as the probe plan")
    record = fn(t, UCC, "record_host_ledger_plan")
    if not re.search(r"!\s*placement_plan_other_models_refusal\s*\(\s*plan\s*\)\s*\.\s*empty\s*\(\s*\)", record):
        problems.append("the host ledger's WARN does not name this rule for the plan the stage refuses")
    return problems


def clause_m2_preload_refuses(t: dict) -> list:
    problems = []
    preload = body_of(t[GS], PRELOAD_SIG)
    calls = [m.start() for m in re.finditer(r"\bs1_refuse_no_room\s*\(", preload)]
    if len(calls) != 3:
        problems.append(f"the preload refuses a weight it cannot place at {len(calls)} sites, not 3")
    for call in calls:
        blocks = enclosing_blocks(preload, call)
        if any(block_opens_with(preload, b, "try") for b in blocks):
            problems.append("a try block encloses a refusal, so its throw can be swallowed")
        branch = next((b for b in reversed(blocks) if block_opens_with(preload, b, "else")), None)
        if branch is None or "GGML_ABORT" in balanced(preload, branch):
            problems.append("an out-of-room branch of the preload still aborts the process")
    refuse = body_of(preload, r"\bauto\s+s1_refuse_no_room\s*=\s*\[&\]\s*\([^)]*\)\s*\{")
    order = [refuse.find("s1_drain_all("), refuse.find("GGML_LOG_ERROR"), refuse.find(NO_ROOM_THROW)]
    if min(order, default=-1) < 0 or order != sorted(order) or refuse.count("GGML_LOG_") != 1 or "try" in refuse:
        problems.append("the refusal does not drain the copies, log one ERROR and then throw")
    drain = body_of(preload, r"\bauto\s+s1_drain_all\s*=\s*\[&\]\s*\([^)]*\)\s*\{")
    waits = [m.start() for m in re.finditer(r"\bs1_wait_event\s*\(", drain)]
    guarded = waits and all(any(block_opens_with(drain, b, "try") for b in enclosing_blocks(drain, w)) for w in waits)
    handler = re.search(r"\bcatch\s*\(\s*const\s+std::exception\s*&\s*e\s*\)\s*\{", drain)
    handled = balanced(drain, handler.end() - 1) if handler else "throw"
    if not guarded or re.search(r"\b(?:throw|break|return)\b|GGML_ABORT", handled) or "return failed;" not in drain:
        problems.append("a failed wait in the drain leaves the later copies unwaited")
    if not re.search(r'if\s*\(\s*const\s+std::exception_ptr\s+failed\s*=\s*s1_drain_all\s*\(\s*"bulk-final-drain"\s*\)\s*\)'
                     r"\s*\{\s*std::rethrow_exception\s*\(\s*failed\s*\)\s*;", preload):
        problems.append("the final drain does not re-raise a failed copy, so the load can go on without it")
    effects = fn(t, GS, "ggml_sycl_model_loading_effects")
    at = effects.find("ggml_sycl_preload_model_weights();")
    if at < 0 or any(block_opens_with(effects, b, "try") for b in enclosing_blocks(effects, at)):
        problems.append("the preload's throw does not leave the load's exit")
    return problems


def clause_m3_figure_ends_with_its_load(t: dict) -> list:
    problems = []
    finish = body_of(t[GS], END_SIG)
    guard = re.search(r"\bggml_sycl_model_load_room_end\s+room_end\s*\{\s*ticket\.outer\s*\}\s*;", finish)
    prepared = finish.find("registry->prepare_end(")
    acquire = finish.find("registry->acquire_finisher_effect(ticket)")
    # Above the acquire, and in a block the acquire is inside: an object in a block of its own would clear at once.
    held = guard is not None and 0 <= prepared < guard.start() < acquire
    if held:
        outer = enclosing_blocks(finish, guard.start())
        held = enclosing_blocks(finish, acquire)[: len(outer)] == outer
    if not held:
        problems.append("a way out of the call that ends the load keeps the held figure")
    recovery = re.search(r"\bggml_sycl_model_load_room_end\s+room_end\s*\{\s*recovery\.finisher\s*&&\s*recovery\.outer"
                         r"\s*\}\s*;", finish)
    abort = finish.find("ggml_sycl_finalize_binding_failure_abort(")
    if not recovery or abort < 0 or recovery.start() > abort:
        problems.append("a recovery that ends the load keeps the held figure")
    scope = body_of(t[GS], r"\bstruct\s+ggml_sycl_model_load_room_end\s*\{")
    if not re.search(r"~ggml_sycl_model_load_room_end\s*\(\s*\)\s*\{\s*if\s*\(\s*armed\s*\)\s*\{\s*"
                     r"ggml_sycl_end_model_load_room\s*\(\s*\)\s*;", scope):
        problems.append("the load's scope object does not clear the figure")
    if "cache->end_model_load();" not in fn(t, GS, "ggml_sycl_end_model_load_room"):
        problems.append("ggml_sycl_end_model_load_room does not end the load on the caches")
    begin = body_of(t[GS], BEGIN_SIG)
    failed = begin.find("catch (...)")
    if failed < 0 or begin.find("ggml_sycl_end_model_load_room();", failed) < 0:
        problems.append("a load that fails to begin keeps the held figure")
    end = body_of(t[UCC], r"\bvoid\s+unified_cache::end_model_load\s*\(\s*\)\s*\{")
    if not re.search(r"\bother_models_held_bytes_\s*=\s*0\s*;", end):
        problems.append("unified_cache::end_model_load keeps the figure")
    return problems


def clause_c5_loader_holds_what_it_places(t: dict) -> list:
    problems = []
    rule = body_of(t[HPP], r"\bconstexpr\s+bool\s+placement_loader_holds_host_dense\s*\(")
    if not re.search(r"return\s+!\s*inventory_unbound\s*\|\|\s*host_weight_layout_facts_of\s*\(\s*"
                     r"host_weight_layout\s*\)\s*\.\s*loader_holds_dense\s*;", rule):
        problems.append("placement_loader_holds_host_dense is not: a bound inventory, or a layout whose loader holds "
                        "the dense weight")
    entry = body_of(t[HPP], r"\binline\s+bool\s+placement_plan_loader_holds_entry\s*\(")
    for needle in ("plan.loader_holds_host_dense", "entry.on_device", "entry.expert_id", "FILE_MAPPED"):
        if needle not in entry:
            problems.append(f"placement_plan_loader_holds_entry does not read {needle}")
    copy = fn(t, UCC, "placement_plan_copy_host_backing_fact")
    if not re.search(r"\bplan\.loader_holds_host_dense\s*=\s*placement_loader_holds_host_dense\s*\(\s*"
                     r"info\.host_weight_layout\s*,\s*info\.load_inventory_unbound\s*\)\s*;", copy):
        problems.append("the fact copy does not derive loader_holds_host_dense from the layout and the pass")
    terms = body_of(t[UCC], r"\bhost_weight_zone_terms\s+placement_plan_host_weight_zone_terms\s*\(")
    if not re.search(r"if\s*\(\s*charge_loader\s*&&\s*" + HOLDS_ENTRY + r"\s*\)", terms):
        problems.append("the loader_residency sum does not ask placement_plan_loader_holds_entry")
    replay = body_of(t[UCC], r"std::vector<size_t>\s+placement_plan_loader_tensor_bytes\s*\(")
    if not re.search(HOLDS_ENTRY, replay):
        problems.append("the replay's tensors do not ask placement_plan_loader_holds_entry")
    populate = fn(t, UCC, "populate_host_zone_sizing")
    if not re.search(r"\bplan\.loader_tensor_bytes\s*=\s*placement_plan_loader_tensor_bytes\s*\(\s*plan\s*,\s*"
                     r"tensor_inventory\s*\)\s*;", populate):
        problems.append("populate_host_zone_sizing does not record the replay's tensors from its inventory")
    for what, pattern in (("the early pass", UNBOUND_EARLY), ("the late pass", UNBOUND_LATE),
                          ("the dry run", UNBOUND_DRY)):
        if not re.search(pattern, t[GS], flags=re.DOTALL):
            problems.append(f"{what} does not mark its inventory as the loader binds it")
    writes = re.findall(r"(?:\.|->)load_inventory_unbound\s*=(?!=)", t[GS] + t[UCC])
    if len(writes) != 3:
        problems.append(f"load_inventory_unbound is written {len(writes)} time(s), want 3")
    return problems


LAYOUT_FACTS_SIG = r"\bconstexpr\s+host_weight_layout_facts\s+host_weight_layout_facts_of\s*\("
LAYOUT_SWITCH = r"switch\s*\(\s*static_cast\s*<\s*ggml_sycl_host_weight_layout\s*>\s*\(\s*host_weight_layout\s*\)\s*\)"
LAYOUT_FALLBACK = r"return\s*\{\s*false\s*,\s*true\s*,\s*true\s*\}\s*;\s*$"
# a byte above the last layout is answered before the switch casts it: the enum has no fixed underlying type
LAYOUT_GUARD = (r"^\s*if\s*\(\s*host_weight_layout\s*>\s*GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN\s*\)\s*\{\s*"
                r"return\s*\{\s*false\s*,\s*true\s*,\s*true\s*\}\s*;\s*\}\s*" + LAYOUT_SWITCH)
BACKING_READ = (r"host_weight_layout_facts_of\s*\(\s*kv_info\s*\.\s*host_weight_layout\s*\)\s*\.\s*"
                r"dense_cpu_owned")
MALFORMED_SIG = r"\bstatic\s+bool\s+ggml_sycl_inventory_malformed\s*\("
MALFORMED_READ = (r"ggml_sycl::host_weight_layout_facts_of\s*\(\s*inventory->host_weight_layout\s*\)\s*\.\s*"
                  r"known")
MALFORMED_FMT = "\"[SYCL-PLAN] the inventory's host_weight_layout byte %u names no layout"


def clause_c6_layout_byte_read_once(t: dict) -> list:
    problems = []
    helper = body_of(t[HPP], LAYOUT_FACTS_SIG)
    switch = re.search(LAYOUT_SWITCH, helper)
    if not switch:
        problems.append("host_weight_layout_facts_of does not switch over enum ggml_sycl_host_weight_layout")
    else:
        cases = balanced(helper, helper.find("{", switch.end()))
        for value in ("OFF", "CPU", "PLAIN"):
            if not re.search(rf"\bcase\s+GGML_SYCL_HOST_WEIGHT_LAYOUT_{value}\s*:", cases):
                problems.append(f"host_weight_layout_facts_of has no case for {value}")
        # No default: a new layout is then a -Wswitch warning instead of a silent reading.
        if re.search(r"\bdefault\s*:", cases):
            problems.append("host_weight_layout_facts_of has a default case")
    if not re.search(LAYOUT_GUARD, helper):
        problems.append("host_weight_layout_facts_of casts a byte above the last layout to the enum")
    # A byte no case names is read on the side that charges more.
    if not re.search(LAYOUT_FALLBACK, helper):
        problems.append("host_weight_layout_facts_of does not read an unknown byte as unknown, held and CPU-owned")
    # Every reader asks the helper: no comparison of the byte with a value is left in the backend.
    for rel in FILES:
        code = t[rel].replace(helper, "")
        if re.search(r"\bhost_weight_layout\s*[!=]=", code):
            problems.append(f"{rel} compares the layout byte itself instead of asking host_weight_layout_facts_of")
    backing = body_of(t[UCC], r"\bstatic\s+placement_host_backing\s+placement_host_backing_when_host\s*\(")
    if not re.search(BACKING_READ, backing):
        problems.append("placement_host_backing_when_host does not ask host_weight_layout_facts_of")
    malformed = body_of(t[GS], MALFORMED_SIG)
    if not re.search(MALFORMED_READ, malformed):
        problems.append("ggml_sycl_inventory_malformed accepts a layout byte that names no layout")
    if MALFORMED_FMT not in malformed:
        problems.append("ggml_sycl_inventory_malformed refuses the layout byte without naming it")
    return problems


CLAUSES = [
    ("O1 a model owns the SYCL_Host chunks its load mints", clause_o1_model_owns_its_chunks),
    ("O2 the MODEL check runs after the reclaim", clause_o2_model_check_after_reclaim),
    ("O3 a rolled-back load keeps its leak check", clause_o3_rollback_keeps_its_check),
    ("P1 the preload serves a host expert from the loader's chunk", clause_p1_in_place_gate),
    ("P2 a host expert with no owner refuses the load", clause_p2_no_silent_degrade),
    ("P3 the loader term is checked against the load", clause_p3_loader_term_checked),
    ("P4 an in-place expert the gate refuses refuses the load", clause_p4_gate_refusal_refuses_the_load),
    ("C1 the WEIGHT zone charges the loader's buffer once, in its pool", clause_c1_terms),
    ("C2 the loader fact has one source", clause_c2_one_fact),
    ("C3 the loader's buffers are charged as the pool holds them", clause_c3_pool_footprint),
    ("C4 a loader pool over the budget refuses the load by name", clause_c4_loader_pool_refusal),
    ("M1 a plan the live models leave no room for is refused at the stage", clause_m1_other_models_refusal),
    ("M2 a weight the preload cannot place ends the load, not the process", clause_m2_preload_refuses),
    ("M3 the held figure ends with its load", clause_m3_figure_ends_with_its_load),
    ("C5 the term and the replay count what the loader places", clause_c5_loader_holds_what_it_places),
    ("C6 the layout byte is read through one function, an unknown byte refused", clause_c6_layout_byte_read_once),
]


def run(t: dict) -> dict:
    return {label: clause(t) for label, clause in CLAUSES}


def mutate(rel: str, old: str, new: str, raw: bool = False):
    def build(t: dict) -> dict:
        key = RAW + rel if raw else rel
        if old not in t[key]:
            raise LookupError(f"{old!r} not in {key}")
        m = dict(t)
        m[key] = t[key].replace(old, new, 1)
        return m

    return build


def mutate_re(rel: str, pattern: str, new: str):
    def build(t: dict) -> dict:
        text, n = re.subn(pattern, new, t[rel], count=1, flags=re.DOTALL)
        if n != 1:
            raise LookupError(f"{pattern!r} not in {rel}")
        m = dict(t)
        m[rel] = text
        return m

    return build


MUTANTS = [
    ("other-predicate-not-asked", "M1", mutate(GS, "ggml_sycl::placement_plan_other_models_refusal(*plan)",
                                              "std::string()")),
    ("other-refusal-logs-nothing", "M1", mutate_re(
        GS, r"(static bool ggml_sycl_stage_refuse_other_models_plan\b.*?)GGML_LOG_ERROR", r"\1(void)")),
    ("other-refusal-answers-false", "M1", mutate_re(
        GS, r"(static bool ggml_sycl_stage_refuse_other_models_plan\b.*?)return true;", r"\1return false;")),
    ("other-late-pass-goes-on", "M1", mutate_re(
        GS, r"ggml_sycl_stage_refuse_other_models_plan\(decision\.snapshot->plan\.get\(\), early\)", "false")),
    ("other-early-pass-goes-on", "M1", mutate_re(
        GS, r"ggml_sycl_stage_refuse_other_models_plan\(early_candidate->plan\.get\(\), early\)", "false")),
    ("other-late-after-the-effects", "M1", mutate_re(
        GS, r"(if \(ggml_sycl_stage_refuse_other_models_plan\(decision)",
        r"ggml_sycl_configure_host_zones_for_plan(cache, 0); \1")),
    ("other-early-after-the-probe", "M1", mutate_re(
        GS, r"(if \(early_candidate && ggml_sycl_stage_refuse_other_models_plan\()",
        r"lifecycle_stage_probe_placement_plan(txn); \1")),
    ("other-ledger-says-kept", "M1", mutate_re(
        UCC, r"!placement_plan_other_models_refusal\(plan\)\.empty\(\)", "false")),
    ("preload-refuses-two-sites", "M2", mutate(GS, "s1_refuse_no_room(tensor->name, dst_size);", "(void) 0;")),
    ("preload-branch-aborts", "M2", mutate(GS, "s1_refuse_no_room(tensor->name, dst_size);",
                                           's1_refuse_no_room(tensor->name, dst_size); GGML_ABORT("x");')),
    ("preload-refusal-swallowed", "M2", mutate(GS, "s1_refuse_no_room(tensor->name, src_size);",
                                               "try { s1_refuse_no_room(tensor->name, src_size); } catch (...) {}")),
    ("preload-refusal-undrained", "M2", mutate(GS, 's1_drain_all("no-room");', "")),
    ("preload-refusal-returns", "M2", mutate(GS, NO_ROOM_THROW, "return;")),
    ("preload-wait-unguarded", "M2", mutate_re(
        GS, r"try \{\s*(s1_wait_event\(pending, reason\);)\s*\} catch \(const ggml_sycl_fallback_error &\)", r"\1 if (false)")),
    ("preload-drain-stops-at-a-failure", "M2", mutate(GS, "failed = std::current_exception();", "break;")),
    ("preload-final-drain-swallows", "M2", mutate(GS, "std::rethrow_exception(failed);", "(void) failed;")),
    ("preload-call-in-a-try", "M2", mutate(GS, "        ggml_sycl_preload_model_weights();\n",
                                           "        try { ggml_sycl_preload_model_weights(); } catch (...) {}\n")),
    ("figure-kept-at-load-end", "M3", mutate_re(
        GS, r"ggml_sycl_model_load_room_end\s+room_end\{ ticket\.outer \};", "")),
    ("figure-kept-when-the-finisher-effect-fails", "M3", mutate_re(
        GS, r"ggml_sycl_model_load_room_end\s+room_end\{ ticket\.outer \};(.*?throw std::bad_alloc\(\);\s*\}\s*\})",
        r"\1 ggml_sycl_model_load_room_end room_end{ ticket.outer };")),
    ("figure-cleared-before-the-load-ran", "M3", mutate_re(
        GS, r"ggml_sycl_model_load_room_end\s+room_end\{ ticket\.outer \};",
        "{ ggml_sycl_model_load_room_end room_end{ ticket.outer }; }")),
    ("figure-kept-by-the-recovery", "M3", mutate_re(
        GS, r"ggml_sycl_model_load_room_end\s+room_end\{ recovery\.finisher && recovery\.outer \};", "")),
    ("figure-scope-does-nothing", "M3", mutate_re(
        GS, r"(~ggml_sycl_model_load_room_end\(\) \{\s*if \(armed\) \{)\s*ggml_sycl_end_model_load_room\(\);", r"\1")),
    ("figure-kept-by-the-helper", "M3", mutate(GS, "cache->end_model_load();", "(void) cache;")),
    ("figure-kept-on-failed-begin", "M3", mutate_re(
        GS, r"(ggml_backend_sycl_model_load_begin\(ggml_sycl_load_txn \* txn\) \{.*?)ggml_sycl_end_model_load_room\(\);",
        r"\1")),
    ("figure-end-zeroes-nothing", "M3", mutate_re(
        UCC, r"(void unified_cache::end_model_load\(\) \{.*?)other_models_held_bytes_ = 0;", r"\1")),
    ("buffer-owner-kept", "O1", mutate_re(GS, r"alloc_owner_ref\{\s*ggml_sycl::alloc_owner_kind::MODEL\s*,\s*model_id\s*\}",
                                          "alloc_owner_ref{ ggml_sycl::alloc_owner_kind::BUFFER, owner_id }")),
    ("deviation-note-back", "O1", mutate(GS, "static ggml_sycl::alloc_intent ggml_sycl_host_buft_intent(",
                                         "// Accepted deviation\nstatic ggml_sycl::alloc_intent "
                                         "ggml_sycl_host_buft_intent(", raw=True)),
    ("check-before-reclaim", "O2", mutate_re(
        GS, r"(static void ggml_sycl_release_model_slot_resources\([^)]*\)\s*\{)",
        r"\1 ggml_sycl_model_host_chunks_check(owner.model.value);")),
    ("no-rollback-mark", "O3", mutate_re(GS, r"ggml_sycl_model_host_chunks_rolled_back\(owner\.model\.value\);",
                                         "(void) 0;")),
    ("free-reports-nothing", "O3", mutate_re(GS, r"ggml_sycl_model_host_chunk_freed\(ctx->model_id[^;]*;", "(void) 0;")),
    ("gate-skips-streamable", "P1", mutate_re(GS, r"moe_stream_owner_streamable\((owner_md|md), device\)", "true")),
    ("refusal-dropped", "P2", mutate(GS, REFUSAL_THROW, "(void) 0;")),
    ("unowned-registered", "P2", mutate_re(GS, r"(auto register_host_aos_expert = .*?)(bool remembered_handle)",
                                           r"\1host_owner = {};\n\2")),
    ("gate-accepts-unminted", "P1", mutate_re(GS, r"(static bool ggml_sycl_loader_buffer_owner\([^;{]*\)\s*\{.*?)"
                                                  r"ctx->model_id\s*==\s*0", r"\1false")),
    ("gate-refusal-copies", "P4", mutate_re(GS, GATE_REFUSAL_BLOCK + r".*?return\s+false\s*;\s*\}", "")),
    ("gate-refusal-falls-through", "P4", mutate_re(GS, "(" + GATE_REFUSAL_BLOCK + r".*?)return\s+false\s*;(\s*\})",
                                                   r"\1\2")),
    ("gate-refusal-unthrown", "P4", mutate(GS, GATE_REFUSAL_THROW, "(void) 0;")),
    ("loader-term-unchecked", "P3", mutate(GS, LOADER_BUG_FMT, '"[HOST-PLAN] device=%d holds %zu B')),
    ("p3-counts-plan-device", "P3", mutate_re(
        GS, r"ggml_sycl_model_host_chunk_bytes\s*\(\s*model_id\s*,\s*global_plan->loader_device\s*\)",
        "ggml_sycl_model_host_chunk_bytes(model_id, global_plan->device_id)")),
    ("growth-check-recomputes-terms", "P3", mutate_re(
        GS, r"global_plan->host_zone_terms(?=\s*,\s*global_plan->loader_device\s*\)\s*,\s*baseline)",
        "ggml_sycl::placement_plan_host_zone_commit_terms(*global_plan, 0, 0)")),
    ("growth-from-the-first-configure", "P3", mutate_re(
        GS, BASELINE_READ, "(baseline = loader_cache->host_zone_reserved_capacity(ggml_sycl::host_zone_id::WEIGHT))")),
    ("growth-unlogged", "P3", mutate_re(GS, GROWTH_WARN, "(void) growth_bug")),
    ("growth-skip-silent", "P3", mutate(GS, NO_BASELINE_FMT, '"[HOST-PLAN] device=%d no baseline')),
    ("growth-pass-silent", "P3", mutate(GS, GROWTH_PASS_FMT, '"[HOST-PLAN] device=%d WEIGHT zone %zu B')),
    ("growth-capacity-reread", "P3", mutate_re(
        GS, r"(GGML_LOG_INFO\s*\(\s*" + re.escape(GROWTH_PASS_FMT) + r")",
        r"(void) loader_cache->host_zone_capacity(ggml_sycl::host_zone_id::WEIGHT); \1")),
    ("growth-zones-skip-silent", "P3", mutate(GS, SKIP_FMT, '"[HOST-PLAN] device=%d skipped: %s')),
    ("growth-bound-strict", "P3", mutate_re(HPP, r"if\s*\(\s*capacity\s*<=\s*planned\s*\)", "if (capacity < planned)")),
    ("baseline-untaken", "P3", mutate_re(GS, r"ggml_sycl_model_host_weight_baseline_note\s*\(\s*owner\.model\.value[^;]*;",
                                         "(void) 0;")),
    ("baseline-before-configure", "P3", mutate_re(
        GS, r"(ggml_sycl::ggml_sycl_configure_host_zones_for_plan\s*\(\s*cache\s*,\s*decision\.device\s*,\s*"
            r"decision\.snapshot->plan\s*\)\s*;)(.*?)(ggml_sycl_model_host_weight_baseline_note\s*\([^;]*;)",
        r"\3\2\1")),
    ("baseline-retaken-at-preload", "P3", mutate_re(
        GS, r"(static void ggml_sycl_preload_model_weights\(\)\s*\{)",
        r"\1 ggml_sycl_model_host_weight_baseline_note(0, 0, 0);")),
    ("terms-ignore-alignment", "C1", mutate(UCC, "TENSOR_ALIGNMENT", "1")),
    ("split-charges-loader", "C1", mutate_re(UCC, r"plan\.loader_holds_weights\s*&&\s*plan\.loader_device\s*>=\s*0",
                                             "plan.loader_holds_weights")),
    ("loader-bytes-unrecorded", "C1", mutate_re(
        UCC, r"\bplan\.host_zone_loader_bytes\s*=\s*weight_terms\.loader_residency\s*;", "")),
    ("configure-sizes-plan-device", "C1", mutate_re(
        GS, r"(placement_plan_host_zone_commit_terms_on_device\s*\(\s*plan\s*,[^;]*?,\s*)device(?=\s*\))",
        r"\1plan.device_id")),
    ("check-host-wide-record", "C1", mutate_re(
        GS, r"ggml_sycl::placement_plan_host_zone_commit_terms_on_device\s*\(\s*plan\s*,\s*plan\.host_zone_terms\s*,"
            r"\s*device\s*\)\.total\(\)", "plan.host_zone_terms.total()")),
    ("loader-drop-silent", "C1", mutate(GS, LOADER_DROP_FMT, '"[HOST-PLAN] device=%d WEIGHT zone: the buffer')),
    ("plain-charge-compare", "C1", mutate_re(UCC, r"!\s*weight_terms\.matches_charge\s*\(\s*plan\.weight_host_bytes\s*\)",
                                             "weight_terms.host_weights != plan.weight_host_bytes")),
    ("fact-ignores-evictable", "C2", mutate(UCC, "info.load_weights_evictable", "true")),
    ("fact-ignores-loader-device", "C2", mutate(UCC, "info.load_loader_device", "0")),
    ("kv-fill-pins-loader-device", "C2", mutate_re(GS, r"\bkv\.load_loader_device\s*=[^;]*;", "kv.load_loader_device = 0;")),
    ("second-fact-writer", "C2", mutate_re(
        GS, r"(static void ggml_sycl_preload_model_weights\(\)\s*\{)",
        r"\1 const_cast<ggml_sycl::placement_plan *>(nullptr)->loader_holds_weights = true;")),
    ("footprint-ignored", "C3", mutate_re(HPP, r"\bterms\.weight\s*=\s*plan\.host_zone_weight_bytes\s*-[^;]*;",
                                          "terms.weight = plan.host_zone_weight_bytes;")),
    ("replay-request-own-rule", "C3", mutate_re(HPP, REPLAY_REQUEST, "bytes = (buffer + 255) / 256 * 256")),
    ("grow-request-old-slack", "C3", mutate_re(
        PPH, r"(static\s+size_t\s+zone_grow_request\s*\([^)]*\)\s*\{)", r"\1 return size + alignment;")),
    ("zone-grow-own-rule", "C3", mutate_re(UCC, r"pinned_chunk_pool::zone_grow_request\s*\(\s*alloc_size\s*,\s*"
                                                r"alignment\s*\)", "alloc_size + alignment")),
    ("runtime-grow-own-rule", "C3", mutate_re(PPC, r"\bzone_grow_request\s*\(\s*size\s*,\s*alignment\s*\)", "size")),
    ("host-buft-alignment-split", "C3", mutate_re(
        GS, r"\breq\.alignment\s*=\s*ggml_sycl::host_buft_alloc_alignment\s*;", "req.alignment = 128;")),
    ("host-buft-alignment-reassigned", "C3", mutate_re(
        GS, r"(\breq\.alignment\s*=\s*ggml_sycl::host_buft_alloc_alignment\s*;)", r"\1 req.alignment = 128;")),
    ("replay-restates-chunk-rule", "C3", mutate(
        HPP, "pinned_chunk_pool::chunk_footprint_for(chunk, bytes).backing",
        "std::max(chunk, (bytes + 63) / 64 * 64) + pinned_chunk_pool::DEFAULT_ALIGNMENT")),
    ("pool-grain-literal", "C3", mutate(PPC, "std::max(alignment, tlsf_allocator::block_grain)",
                                         "std::max(alignment, (size_t) 256)")),
    ("pool-chunk-rule-twice", "C3", mutate_re(
        PPC, r"(bool pinned_chunk_pool::grow\()",
        r"static pinned_chunk_pool::chunk_footprint chunk_footprint_for(size_t, size_t);\n\1")),
    ("record-rest-wraps", "C3", mutate_re(HPP, r"std::min\s*\(\s*plan\.host_zone_weight_bytes\s*,\s*"
                                               r"plan\.host_zone_loader_bytes\s*\)", "plan.host_zone_loader_bytes")),
    ("footprint-at-chunk", "C3", mutate_re(HPP, r"host_zone_buffer_max_size\s*\(\s*plan\.loader_buffer_cap\s*,\s*"
                                                r"chunk_bytes\s*\)", "chunk_bytes")),
    ("grown-uncounted", "C3", mutate_re(HPP, r"(return\s+zones\s*\(\s*\)\s*\+\s*runtime\s*\+\s*rounding)\s*\+\s*"
                                             r"loader_grown\s*;", r"\1;")),
    ("card-sheds-raw", "C3", mutate_re(HPP, r"(on_device\.weight\s*-=\s*std::min\s*\(\s*on_device\.weight\s*,\s*)"
                                            r"terms\.loader_zone", r"\1plan.host_zone_loader_bytes")),
    ("card-keeps-grown", "C3", mutate_re(HPP, r"\bon_device\.loader_grown\s*=\s*0\s*;", "")),
    ("tensors-unrecorded", "C3", mutate_re(UCC, r"\bplan\.loader_tensor_bytes\s*=\s*placement_plan_loader_tensor_bytes\s*\(",
                                           "(void) (")),
    ("second-tensor-writer", "C3", mutate_re(
        GS, r"(static void ggml_sycl_preload_model_weights\(\)\s*\{)",
        r"\1 const_cast<ggml_sycl::placement_plan *>(nullptr)->loader_tensor_bytes.clear();")),
    ("cap-uncopied", "C3", mutate_re(UCC, r"\bplan\.loader_buffer_cap\s*=\s*info\.load_loader_buffer_cap\s*;", "")),
    ("cap-unfilled", "C3", mutate_re(GS, r"\bkv\.load_loader_buffer_cap\s*=[^;]*;", "")),
    ("loader-refusal-late-removed", "C4", mutate_re(GS, LOADER_POOL_LATE,
                                                    "if (false) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED;")),
    ("loader-refusal-early-removed", "C4", mutate_re(GS, LOADER_POOL_EARLY,
                                                     "if (false) { return GGML_SYCL_LIFECYCLE_PLAN_REJECTED;")),
    ("refusal-ignores-grown", "C4", mutate_re(HPP, r"(\bplan\.host_zone_terms\.)total(\s*\(\s*\)\s*>\s*plan\.host_budget)",
                                              r"\1zones\2")),
    ("refusal-for-every-plan", "C4", mutate_re(HPP, r"\bplan\.loader_device\s*>=\s*0", "true")),
    ("refusal-logs-nothing", "C4", mutate_re(GS, r"(static bool ggml_sycl_stage_refuse_loader_pool_plan\b.*?)GGML_LOG_ERROR",
                                             r"\1(void)")),
    ("late-pass-applies-layout", "C5", mutate_re(GS, UNBOUND_LATE, r"\1g_placement_kv_info.load_inventory_unbound = true;")),
    ("early-pass-counts-all", "C5", mutate_re(GS, UNBOUND_EARLY, r"\1g_placement_kv_info.load_inventory_unbound = false;")),
    ("dry-run-counts-all", "C5", mutate_re(GS, UNBOUND_DRY, r"\1kv.load_inventory_unbound = false;")),
    ("replay-skips-predicate", "C5", mutate_re(UCC, r"(std::vector<size_t>\s+placement_plan_loader_tensor_bytes\s*\(.*?)"
                                                    + HOLDS_ENTRY, r"\1true")),
    ("residency-skips-predicate", "C5", mutate_re(UCC, r"(if\s*\(\s*charge_loader\s*&&\s*)" + HOLDS_ENTRY, r"\1true")),
    ("rule-reads-cpu-only", "C5", mutate_re(HPP, r"(host_weight_layout_facts_of\s*\(\s*host_weight_layout\s*\)\s*\.\s*)"
                                                 r"loader_holds_dense", r"\1dense_cpu_owned")),
    ("layout-default-case", "C6", mutate_re(HPP, r"(case\s+GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN\s*:)",
                                            r"default:\n\1")),
    ("layout-cast-unguarded", "C6", mutate_re(HPP, r"if\s*\(\s*host_weight_layout\s*>\s*"
                                              r"GGML_SYCL_HOST_WEIGHT_LAYOUT_PLAIN\s*\)", "if (false)")),
    ("layout-unknown-undercharges", "C6", mutate_re(HPP, LAYOUT_FALLBACK.replace("$", ""),
                                                    "return { false, false, false };")),
    ("backing-compares-the-byte", "C6", mutate_re(UCC, "!" + BACKING_READ,
                                                  "kv_info.host_weight_layout != GGML_SYCL_HOST_WEIGHT_LAYOUT_CPU")),
    ("malformed-accepts-any-layout", "C6", mutate_re(GS, "!" + MALFORMED_READ, "false")),
    ("malformed-refuses-silently", "C6", mutate(GS, MALFORMED_FMT, '"[SYCL-PLAN] bad layout %u')),
    ("fact-ignores-pass", "C5", mutate_re(UCC, r"info\.load_inventory_unbound\s*\)", "true)")),
    ("max-size-restated", "C3", mutate_re(GS, r"ggml_sycl::host_zone_buffer_max_size\s*\(\s*chunk_cap\s*,",
                                          "std::min(chunk_cap, ggml_sycl::pinned_chunk_pool::CHUNK_SIZE) + 0 * (")),
]


def report(results: dict) -> int:
    failed = 0
    for label, problems in results.items():
        if problems:
            failed += 1
            print(f"FAIL {label}")
            for p in problems:
                print(f"     - {p}")
        else:
            print(f"ok   {label}")
    return failed


def self_test(t: dict) -> int:
    ok = True
    base = run(t)
    dirty = [label for label, problems in base.items() if problems]
    if dirty:
        print(f"  self-test: the unmodified tree FAILS {len(dirty)} clause(s): " + ", ".join(d.split()[0] for d in dirty))
        ok = False
    else:
        print("  self-test: the unmodified tree passes")
    for label, prefix, build in MUTANTS:
        try:
            mutant = build(t)
        except LookupError as e:
            print(f"  self-test: mutant '{label}' cannot be built: {e}")
            ok = False
            continue
        target = [c for c in CLAUSES if c[0].startswith(prefix + " ")]
        if len(target) != 1:
            print(f"  self-test: mutant '{label}' names no single clause {prefix}")
            ok = False
            continue
        problems = target[0][1](mutant)
        if problems:
            print(f"  self-test: mutant '{label}' caught by {prefix}: {problems[0]}")
        else:
            print(f"  self-test: mutant '{label}' was NOT caught by {prefix}")
            ok = False
    print("SELF-TEST " + ("PASS" if ok else "FAIL") + f": {len(MUTANTS)} mutants")
    return 0 if ok else 1


def main(argv: list) -> int:
    t = load_tree()
    failed = report(run(t))
    print(f"=== {len(CLAUSES)} clauses, {failed} failing ===")
    rc = 1 if failed else 0
    if "--self-test" in argv:
        rc = max(rc, self_test(t))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

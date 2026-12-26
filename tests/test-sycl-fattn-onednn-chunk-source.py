#!/usr/bin/env python3
"""The oneDNN SDPA execute is split into query-row chunks bounded by the DIRECT cap (llama.cpp-jwjz).

Host-only: reads sources, runs no build, loads no model and touches no device.

The defect: one oneDNN Graph SDPA execute materializes its whole score matrix and asks the Graph allocator for
H_q x rows x n_kv x 6 bytes of scratch. On Mistral 7B at ubatch 2048 that is 1536 MB at n_kv 4096, above the 1 GiB
DIRECT cap. A request above the cap takes the allocator's oversized early-out: it skips the outstanding-bytes wait
and is allocated outside the arena, once per layer. At -d 8192 the B70 ran into the SYCL watchdog and the B50 took
a copy-engine CAT fault.

The fix this gate pins:
- The dispatcher (ggml_sycl_flash_attn_ext_onednn, fattn-onednn.cpp) takes its per-execute budget as half the
  allocator's own DIRECT cap, and asks onednn_fa_plan_row_chunks() for the op's rows, keys and heads at that budget.
  With half the cap a full chunk's buffer and the shorter last chunk's buffer fit under the cap together, so no
  chunk takes the oversized early-out and every chunk goes through the outstanding-bytes wait.
- The cap it reads is the allocator's: the accessor makes the same cache lookup as the allocator callback, and the
  cache computes the cap in one place, unified_cache::onednn_graph_scratch_direct_cap_under(), which
  onednn_graph_scratch_direct_cap() calls with the held ceiling (llama.cpp-ufix) and the allocator's headroom wait
  calls through it.
- Every execute runs inside the chunk loop, each chunk offsets Q, the mask and dst by its first row, the last chunk
  runs the tail partition, both partitions are acquired before the loop, and the terminal event is the last chunk's.
- llama.cpp-kx2a: before any partition is compiled or executed, the dispatcher declines ("no_unified_cache") when the
  Graph allocator is on and the device has no unified cache. The allocator refuses there and returns nullptr, and
  oneDNN does not check the return: it launched with a null scratch and faulted the B50. The decline keeps the op
  away from the allocator, whose own once-only warning then never fires, so the guard warns once itself, at WARN
  because a default-verbosity run drops INFO, and prints a debug line on every decline under
  GGML_SYCL_FA_DISPATCH_DEBUG. The guard follows both materialize blocks, the K/V one and the F32 Q one. Each
  allocates through the cache and so creates it, so a guard placed before either would decline an op whose own
  materialize would have created the cache. The guard's comment claims both positions, so the gate pins both.

This gate is about the dispatcher's wiring only. The planner's arithmetic is proved behaviourally by
test-sycl-fattn-onednn-chunk (host C++), and the chunked execute's numerics and its scratch bound by
test-sycl-fattn-onednn-descriptors-chunked (device). This gate proves, without a build, that the production
dispatcher uses the planner at the cap-derived budget.

Run with --self-test to prove every check fires against a mutant of the thing it requires. Point --onednn and
--cache at another tree's files to score that tree (a missing file reads as empty, so every check fails).
"""
import argparse
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sycl = root / "ggml/src/ggml-sycl"

parser = argparse.ArgumentParser()
parser.add_argument("--onednn", default=str(sycl / "fattn-onednn.cpp"))
parser.add_argument("--cache", default=str(sycl / "unified-cache.cpp"))
parser.add_argument("--self-test", action="store_true")
args = parser.parse_args()

DISPATCH_SIGNATURE = "bool ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, const fattn_params & params)"
CHUNK_LOOP = "for (int64_t c = 0; c < chunks.n_chunks; ++c) {"
EXECUTE_CALL = "dnnl::graph::sycl_interop::execute("
# The one place the cache turns its plan snapshot into the DIRECT cap, and the call every other site makes.
CAP_FROM_SNAPSHOT = (
    "onednn_graph_scratch_direct_cap_bytes( "
    "onednn_graph_scratch_direct_cap_plan_snapshot_bytes_.load(std::memory_order_acquire), ceiling)"
)
CAP_HELD_CEILING = "return onednn_graph_scratch_direct_cap_under(onednn_graph_direct_cap_ceiling());"
CAP_MEMBER_CALL = "const size_t cap = onednn_graph_scratch_direct_cap();"
# llama.cpp-kx2a: without a unified cache the Graph allocator returns nullptr and oneDNN launches with that null
# scratch, so the dispatcher must decline first. The guard's parts, as squash() spells them.
NO_CACHE_TEST = (
    "if (ggml_sycl::onednn_graph_allocator_enabled() && "
    "ggml_sycl::get_existing_unified_cache_for_device(ctx.device) == nullptr) {"
)
NO_CACHE_WARN = (
    "static std::atomic<bool> warned{ false }; "
    "if (!warned.exchange(true, std::memory_order_relaxed)) { GGML_LOG_WARN( "
    "\"[SYCL] fattn: oneDNN SDPA declined on device %d: the device has no unified_cache to serve \" "
    "\"the Graph allocator's scratch, so the op falls back to native FA (only logged once)\\n\", ctx.device); }"
)
NO_CACHE_DEBUG = (
    "if (std::getenv(\"GGML_SYCL_FA_DISPATCH_DEBUG\")) { "
    "fprintf(stderr, \"[SYCL] fattn: oneDNN declined: no_unified_cache device=%d\\n\", ctx.device); }"
)
NO_CACHE_DECLINE = "return decline(\"no_unified_cache\"); }"
NO_CACHE_REPORT_CHECK = (
    "the no-cache decline warns once at WARN, and prints a debug line on every decline under GGML_SYCL_FA_DISPATCH_DEBUG"
)
# The two materialize blocks, each of which allocates through the cache and so creates it. The guard's comment says
# the guard follows both, so the gate pins both positions.
KV_MATERIALIZE = "if (layout_plan.kind == ggml_sycl_onednn_fa_layout_kind::MATERIALIZE_REQUIRED) {"
KV_MATERIALIZE_CALL = "ggml_sycl_flash_attn_ext_onednn_materialize_kv("
Q_F32_MATERIALIZE = "if (active_params.Q_type == GGML_TYPE_F32) {"
Q_F32_MATERIALIZE_CALL = "ggml_sycl_flash_attn_ext_onednn_materialize_q_f32("
# The whole guard block, which the self-test's drop and move mutants cut out.
NO_CACHE_GUARD = " ".join((NO_CACHE_TEST, NO_CACHE_WARN, NO_CACHE_DEBUG, NO_CACHE_DECLINE))
PARTITION_CACHE_ACQUIRE = "sdpa_partition_cache * cache = get_or_create_cache(ctx);"
# Any read of the snapshot through the cap formula, whatever its memory order, counted with ALL whitespace removed:
# squash() keeps the space a line-wrapped call leaves after "(", so a count of squashed text misses the same
# expression re-inlined on one line and the one-member check fails open.
CAP_SNAPSHOT_READ = "onednn_graph_scratch_direct_cap_bytes(onednn_graph_scratch_direct_cap_plan_snapshot_bytes_"


def strip_comments(source):
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


def squash(source):
    return " ".join(source.split())


def despace(source):
    return "".join(source.split())


def function_body(source, signature):
    start = source.find(signature)
    if start < 0:
        return ""
    brace = source.find("{", start + len(signature) - 1)
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[brace:i + 1]
    return ""


def read(path):
    try:
        return Path(path).read_text()
    except FileNotFoundError:
        return ""


def check(srcs):
    dispatch = squash(function_body(strip_comments(srcs["onednn"]), DISPATCH_SIGNATURE))
    loop = squash(function_body(dispatch, CHUNK_LOOP)) if CHUNK_LOOP in dispatch else ""
    loop_pos = dispatch.find(CHUNK_LOOP)
    cache_code = strip_comments(srcs["cache"])
    accessor = squash(function_body(cache_code, "size_t unified_cache_onednn_graph_scratch_direct_cap_bytes(int device_id)"))
    member = squash(function_body(cache_code, "size_t unified_cache::onednn_graph_scratch_direct_cap() const"))
    under = squash(function_body(
        cache_code, "size_t unified_cache::onednn_graph_scratch_direct_cap_under(size_t ceiling) const"))
    malloc_cb = squash(function_body(
        cache_code, "void * onednn_graph_sycl_malloc(size_t size, size_t alignment, const void * dev, const void * ctx)"))
    headroom = squash(function_body(cache_code, "bool unified_cache::onednn_graph_scratch_wait_for_direct_headroom_locked("))

    results = {}
    guard_pos = dispatch.find(NO_CACHE_TEST)
    guard = function_body(dispatch[guard_pos:], NO_CACHE_TEST) if guard_pos >= 0 else ""
    results["the dispatcher declines before any compile or execute when the device has no unified cache"] = (
        0 <= guard_pos < dispatch.find(PARTITION_CACHE_ACQUIRE) and guard_pos < loop_pos
        and guard.endswith(NO_CACHE_DECLINE))
    results[NO_CACHE_REPORT_CHECK] = NO_CACHE_WARN in guard and NO_CACHE_DEBUG in guard
    kv_pos = dispatch.find(KV_MATERIALIZE)
    kv_block = function_body(dispatch[kv_pos:], KV_MATERIALIZE) if kv_pos >= 0 else ""
    results["the no-cache guard follows the K/V materialize, which creates the cache for a materialized op"] = (
        KV_MATERIALIZE_CALL in kv_block and 0 <= kv_pos + len(kv_block) <= guard_pos)
    q_pos = dispatch.find(Q_F32_MATERIALIZE)
    q_block = function_body(dispatch[q_pos:], Q_F32_MATERIALIZE) if q_pos >= 0 else ""
    results["the no-cache guard follows the F32 Q materialize, which creates the cache for a DIRECT op"] = (
        Q_F32_MATERIALIZE_CALL in q_block and 0 <= q_pos + len(q_block) <= guard_pos)
    results["the per-execute budget is half the allocator's DIRECT cap"] = (
        "const size_t chunk_budget = ggml_sycl::unified_cache_onednn_graph_scratch_direct_cap_bytes(ctx.device) / 2;"
        in dispatch)
    results["the row plan is asked for the op's rows, keys and heads at that budget"] = re.search(
        r"ggml_sycl::onednn_fa_row_chunks chunks = ggml_sycl::onednn_fa_plan_row_chunks\( ?"
        r"active_params\.ne01, active_params\.ne11, H_q, ggml_type_size\(active_params\.Q_type\), chunk_budget\);",
        dispatch) is not None
    results["the partition keys are the chunk's and the last chunk's row counts"] = (
        "key.ncols = (int) chunks.rows;" in dispatch and "tail_key.ncols = (int) chunks.tail_rows;" in dispatch)
    results["every execute runs inside the chunk loop"] = (
        dispatch.count(EXECUTE_CALL) == 1 and loop.count(EXECUTE_CALL) == 1)
    results["each chunk offsets Q, the mask and dst by its first row"] = all(term in loop for term in (
        "const int64_t r0 = c * chunks.rows;",
        "active_params.Q + r0 * (int64_t) active_params.nb01",
        "active_params.mask + r0 * (int64_t) active_params.nb31",
        "active_params.dst + r0 * (int64_t) H_q * (int64_t) D",
        "const_cast<void *>(static_cast<const void *>(q_rows))",
        "const_cast<void *>(static_cast<const void *>(mask_rows))",
        "t_out(part.out_ports[0], eng, dst_rows)",
    ))
    results["the last chunk runs the tail partition"] = (
        "const bool is_tail = (c == chunks.n_chunks - 1);" in loop
        and "sdpa_compiled_entry & part = tiled ? *tile_entries[c] : is_tail ? *tail_entry : *entry;" in loop
        and "sycl_interop::execute(part.cp," in loop)
    results["both partitions are acquired before any chunk is submitted"] = (
        loop_pos >= 0
        and 0 <= dispatch.find("cache->hits.find(k)") < loop_pos
        and 0 <= dispatch.find("keys[i] = tiled ? &tile_keys[i] : (i == 0 ? &key : &tail_key);") < loop_pos)
    results["the terminal event is the last chunk's"] = (
        "release_guard.terminal = exec_event;" in loop and "release_guard.terminal" not in dispatch.replace(loop, ""))
    results["the cap accessor makes the allocator callback's cache lookup"] = (
        "get_existing_unified_cache_for_device(device_id)" in accessor
        and "->onednn_graph_scratch_direct_cap()" in accessor
        and "get_existing_unified_cache_for_device(device_id)" in malloc_cb)
    results["the cache computes the cap in one member, and the allocator's headroom wait calls it"] = (
        despace(CAP_FROM_SNAPSHOT) in despace(under)
        and CAP_HELD_CEILING in member
        and despace(cache_code).count(CAP_SNAPSHOT_READ) == 1
        and CAP_MEMBER_CALL in headroom)
    return results


def ws_pattern(text):
    """A regex matching `text` with any run of whitespace between its tokens."""
    return r"\s*".join(re.escape(tok) for tok in text.split())


def mutate(text, old, new):
    """Replace the first match of `old` (whitespace-tolerant) by `new`, which is literal."""
    out, n = re.subn(ws_pattern(old), lambda _m: new, text, count=1)
    assert n == 1, f"mutation target missing: {old!r}"
    return out


sources = {"onednn": read(args.onednn), "cache": read(args.cache)}
results = check(sources)

if args.self_test:
    # (check it must trip, source, then one or more text-to-replace/replacement pairs)
    mutants = [
        ("the per-execute budget is half the allocator's DIRECT cap", "onednn",
         "unified_cache_onednn_graph_scratch_direct_cap_bytes(ctx.device) / 2;",
         "unified_cache_onednn_graph_scratch_direct_cap_bytes(ctx.device);"),
        ("the per-execute budget is half the allocator's DIRECT cap", "onednn",
         "const size_t chunk_budget = ggml_sycl::unified_cache_onednn_graph_scratch_direct_cap_bytes(ctx.device) / 2;",
         "const size_t chunk_budget = size_t(1) << 30;"),
        ("the row plan is asked for the op's rows, keys and heads at that budget", "onednn",
         "ggml_type_size(active_params.Q_type), chunk_budget);", "ggml_type_size(active_params.Q_type), 0);"),
        ("the row plan is asked for the op's rows, keys and heads at that budget", "onednn",
         "active_params.ne01, active_params.ne11, H_q,", "active_params.ne01, active_params.ne11, H_kv,"),
        ("the partition keys are the chunk's and the last chunk's row counts", "onednn",
         "key.ncols = (int) chunks.rows;", "key.ncols = active_params.ne01;"),
        ("the partition keys are the chunk's and the last chunk's row counts", "onednn",
         "tail_key.ncols = (int) chunks.tail_rows;", "tail_key.ncols = (int) chunks.rows;"),
        # A single execute over the whole op, outside the loop (the pre-fix shape).
        ("every execute runs inside the chunk loop", "onednn",
         "for (int64_t c = 0; c < chunks.n_chunks; ++c) {",
         "dnnl::graph::sycl_interop::execute(entry->cp, dnnl_stream, {}, {}, deps); "
         "for (int64_t c = 0; c < chunks.n_chunks; ++c) {"),
        ("each chunk offsets Q, the mask and dst by its first row", "onednn",
         "const int64_t r0 = c * chunks.rows;", "const int64_t r0 = 0;"),
        ("each chunk offsets Q, the mask and dst by its first row", "onednn",
         "active_params.dst + r0 * (int64_t) H_q * (int64_t) D;", "active_params.dst;"),
        ("each chunk offsets Q, the mask and dst by its first row", "onednn",
         "active_params.mask + r0 * (int64_t) active_params.nb31", "active_params.mask"),
        ("each chunk offsets Q, the mask and dst by its first row", "onednn",
         "const_cast<void *>(static_cast<const void *>(q_rows))",
         "const_cast<void *>(static_cast<const void *>(active_params.Q))"),
        ("the last chunk runs the tail partition", "onednn",
         "is_tail ? *tail_entry : *entry;", "*entry;"),
        ("the last chunk runs the tail partition", "onednn",
         "const bool is_tail = (c == chunks.n_chunks - 1);", "const bool is_tail = (c == 0);"),
        ("both partitions are acquired before any chunk is submitted", "onednn",
         "(i == 0 ? &key : &tail_key);",
         "(i == 0 ? &key : &key);"),
        ("the terminal event is the last chunk's", "onednn",
         "release_guard.terminal = exec_event;", "(void) exec_event;"),
        ("the cap accessor makes the allocator callback's cache lookup", "cache",
         "const unified_cache * cache = get_existing_unified_cache_for_device(device_id);",
         "const unified_cache * cache = get_unified_cache_for_device(device_id);"),
        ("the cache computes the cap in one member, and the allocator's headroom wait calls it", "cache",
         "size_t unified_cache::onednn_graph_scratch_direct_cap() const {"
         " return onednn_graph_scratch_direct_cap_under(onednn_graph_direct_cap_ceiling());",
         "size_t unified_cache::onednn_graph_scratch_direct_cap() const { return size_t(1) << 30;"),
        # llama.cpp-ufix: the held ceiling left out, so a smaller cap the zones were sized under is not the chunking's.
        ("the cache computes the cap in one member, and the allocator's headroom wait calls it", "cache",
         "return onednn_graph_scratch_direct_cap_under(onednn_graph_direct_cap_ceiling());",
         "return onednn_graph_scratch_direct_cap_under(0);"),
        # The headroom wait computing its own cap again (the second spelling this check replaced).
        ("the cache computes the cap in one member, and the allocator's headroom wait calls it", "cache",
         "const size_t cap = onednn_graph_scratch_direct_cap();",
         "const size_t cap = onednn_graph_scratch_direct_cap_bytes("
         " onednn_graph_scratch_direct_cap_plan_snapshot_bytes_.load(std::memory_order_acquire));"),
        # The overflow WARN re-inlining the expression on one line: no space after "(", so only a whitespace-free
        # count sees it.
        ("the cache computes the cap in one member, and the allocator's headroom wait calls it", "cache",
         "onednn_graph_scratch_direct_cap() / (1024.0 * 1024.0), onednn_graph_scratch_direct_wait_count_);",
         "onednn_graph_scratch_direct_cap_bytes(onednn_graph_scratch_direct_cap_plan_snapshot_bytes_.load("
         "std::memory_order_acquire)) / (1024.0 * 1024.0), onednn_graph_scratch_direct_wait_count_);"),
        # The abort log re-inlining it with another memory order: the count keys on the snapshot read, not the order.
        ("the cache computes the cap in one member, and the allocator's headroom wait calls it", "cache",
         "onednn_graph_scratch_direct_cap() / (1024.0 * 1024.0), onednn_graph_scratch_direct_wait_count_,",
         "onednn_graph_scratch_direct_cap_bytes(onednn_graph_scratch_direct_cap_plan_snapshot_bytes_.load("
         "std::memory_order_relaxed)) / (1024.0 * 1024.0), onednn_graph_scratch_direct_wait_count_,"),
        # llama.cpp-kx2a: the no-cache guard dropped, its null test dropped, its decline turned into a
        # fallthrough, and the guard moved past the chunk loop (a second replacement re-inserts it there).
        ("the dispatcher declines before any compile or execute when the device has no unified cache", "onednn",
         NO_CACHE_GUARD, ""),
        ("the dispatcher declines before any compile or execute when the device has no unified cache", "onednn",
         "ggml_sycl::get_existing_unified_cache_for_device(ctx.device) == nullptr) {",
         "ggml_sycl::get_existing_unified_cache_for_device(ctx.device)) {"),
        ("the dispatcher declines before any compile or execute when the device has no unified cache", "onednn",
         'return decline("no_unified_cache"); }', "}"),
        ("the dispatcher declines before any compile or execute when the device has no unified cache", "onednn",
         NO_CACHE_GUARD, "",
         "ggml_sycl::unified_cache_dump_counter_add(ggml_sycl::dump_counter::onednn_sdpa_executed, ctx.device);",
         NO_CACHE_GUARD
         + " ggml_sycl::unified_cache_dump_counter_add(ggml_sycl::dump_counter::onednn_sdpa_executed, ctx.device);"),
        # The no-cache WARN dropped, demoted to INFO (which a default-verbosity run drops), its latch made
        # per-call so it warns on every decline, and the debug line dropped.
        (NO_CACHE_REPORT_CHECK, "onednn",
         NO_CACHE_WARN, ""),
        (NO_CACHE_REPORT_CHECK, "onednn",
         "GGML_LOG_WARN( \"[SYCL] fattn: oneDNN SDPA declined", "GGML_LOG_INFO( \"[SYCL] fattn: oneDNN SDPA declined"),
        (NO_CACHE_REPORT_CHECK, "onednn",
         "static std::atomic<bool> warned{ false };", "std::atomic<bool> warned{ false };"),
        (NO_CACHE_REPORT_CHECK, "onednn",
         NO_CACHE_DEBUG, ""),
        # The guard moved to just before the K/V materialize, and to just before the F32 Q materialize. Either way it
        # still precedes every compile and execute, so only the placement checks see it.
        ("the no-cache guard follows the K/V materialize, which creates the cache for a materialized op", "onednn",
         NO_CACHE_GUARD, "", KV_MATERIALIZE, NO_CACHE_GUARD + " " + KV_MATERIALIZE),
        ("the no-cache guard follows the F32 Q materialize, which creates the cache for a DIRECT op", "onednn",
         NO_CACHE_GUARD, "", Q_F32_MATERIALIZE, NO_CACHE_GUARD + " " + Q_F32_MATERIALIZE),
    ]
    covered = {name for name, *_ in mutants}
    dead = [name for name in results if name not in covered]
    for name, which, *edits in mutants:
        mutated = dict(sources)
        # Each mutant is one or more (old, new) replacements, applied in order.
        for i in range(0, len(edits), 2):
            mutated[which] = mutate(mutated[which], edits[i], edits[i + 1])
        if check(mutated)[name]:
            dead.append(name)
    for name in dead:
        print(f"SELF-TEST FAIL: no mutant trips: {name}")
    if dead:
        sys.exit(1)
    print(f"self-test: {len(mutants)} mutants caught, every check covered")

failed = [name for name, ok in results.items() if not ok]
for name, ok in results.items():
    print(("PASS " if ok else "FAIL ") + name)
sys.exit(1 if failed else 0)

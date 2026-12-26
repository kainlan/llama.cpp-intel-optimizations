#!/usr/bin/env python3
"""The SYCL compute buffer recycles its per-tensor extras across graph rebuilds (llama.cpp-2jim).

A graph shape change (a prompt after a decode, a decode after a prompt) rebuilds the graph, and the SYCL compute buffer
used to create one ggml_tensor_extra_gpu per activation tensor for it and release the extras of the graph two rebuilds
back: 1496 creations and 1913 releases, about 11 of the 18 ms ggml_backend_sched_alloc_splits took on the B70 with a
52-layer model (hostgap, logs of llama.cpp-2jim). The reset now parks those stale extras in the buffer's recycle pool
(compute-extra-recycle.hpp) and init_tensor adopts them for the tensor with the same plan-slot key.

tests/test-sycl-compute-extra-recycle.cpp checks the pool itself on the host. This gate checks the wiring in
ggml-sycl.cpp, which no host test can reach:
  * init_tensor adopts before any path creates an extra, and notes the key on both plain activation paths;
  * a tensor that adopts nothing takes another tensor's parked extra, reset, on both of those paths (llama.cpp-lre8);
    the reset destroys the old extra and constructs a new one in its storage, so no member carries over;
  * the adoption clears model_id and cache_uuid, so the provenance registration publishes the tensor's identity row as
    it does for a fresh extra, and refuses an extra whose storage pointer is not the tensor's address;
  * the COMPUTE reset releases the previous leftovers before it parks, parks only an extra that nobody else references
    and that names no storage outside this buffer, and forgets the key of every extra it releases;
  * the buffer context's destructor releases what is still parked.
Every check is witnessed by a mutation of the real source that must make it fail.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "ggml" / "src" / "ggml-sycl" / "ggml-sycl.cpp"
COMMON = ROOT / "ggml" / "src" / "ggml-sycl" / "common.cpp"

INIT_SIG = "static enum ggml_status ggml_backend_sycl_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) try {"
ADOPT_SIG = "static void ggml_sycl_compute_extra_adopt("
TAKE_SIG = "static ggml_tensor_extra_gpu * ggml_sycl_compute_extra_take("
RESET_SIG = "static void ggml_backend_sycl_buffer_reset(ggml_backend_buffer_t buffer) {"
DTOR_SIG = "~ggml_backend_sycl_buffer_context() {"
EXTRA_RESET_SIG = "void reset_extra_gpu(ggml_tensor_extra_gpu * extra) {"


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)


def body(text: str, signature: str) -> str | None:
    start = text.find(signature)
    if start < 0:
        return None
    brace = text.find("{", start + len(signature) - 1)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace : i + 1]
    return None


def violations(source: str, common: str) -> list[str]:
    found: list[str] = []
    code = strip_comments(source)

    init = body(code, INIT_SIG)
    if init is None:
        return ["ggml_backend_sycl_buffer_init_tensor is missing"]
    adopt_call = init.find("ggml_sycl_compute_extra_adopt(")
    first_new = init.find("new ggml_tensor_extra_gpu")
    if adopt_call < 0:
        found.append("init_tensor never adopts a parked extra")
    elif first_new >= 0 and adopt_call > first_new:
        found.append("init_tensor adopts only after a path has already created an extra")
    if init.count("recycle_pool.note(extra, recycle_key)") < 2:
        found.append("init_tensor does not note the key on both plain activation paths (view and owned)")

    if init.count("ggml_sycl_compute_extra_take(ctx, recyclable)") < 2:
        found.append("init_tensor creates an extra on a plain activation path while one is parked")

    take = body(code, TAKE_SIG)
    if take is None:
        found.append("ggml_sycl_compute_extra_take is missing")
    else:
        if "recyclable ? ctx->recycle_pool.take_any() : nullptr" not in take:
            found.append("the take does not hand out a parked extra to a recyclable tensor only")
        if "reset_extra_gpu(extra);" not in take:
            found.append("another tensor's extra is handed on without a reset")

    extra_reset = body(strip_comments(common), EXTRA_RESET_SIG)
    if extra_reset is None:
        found.append("reset_extra_gpu is missing")
    else:
        if "refcount.load(std::memory_order_acquire) == 1" not in extra_reset:
            found.append("the reset rewrites an extra that something else still references")
        destroy = extra_reset.find("extra->~ggml_tensor_extra_gpu();")
        construct = extra_reset.find("::new (extra) ggml_tensor_extra_gpu")
        if destroy < 0 or construct < 0 or destroy > construct:
            found.append("the reset does not destroy and construct the extra, so members carry over")
        if "ggml_sycl_unregister_optimize_feature(&extra->optimized_feature);" not in extra_reset:
            found.append("the reset leaves the old tensor's optimize_feature registered")

    adopt = body(code, ADOPT_SIG)
    if adopt is None:
        found.append("ggml_sycl_compute_extra_adopt is missing")
    else:
        if not re.search(r"recycled->model_id\s*=\s*0\s*;", adopt):
            found.append("an adopted extra keeps its model_id, so the provenance registration skips this tensor")
        if not re.search(r"recycled->cache_uuid\s*=\s*0\s*;", adopt):
            found.append("an adopted extra keeps its cache_uuid")
        if "recycled->data_device[ctx->device] != data" not in adopt:
            found.append("the adoption does not check that the extra's storage pointer is this tensor's address")
        if "tensor_extras.push_back({ tensor, recycled })" not in adopt:
            found.append("an adopted extra is not handed back to tensor_extras")

    reset = body(code, RESET_SIG)
    if reset is None:
        found.append("ggml_backend_sycl_buffer_reset is missing")
    else:
        drain = reset.find("recycle_pool.drain(")
        park = reset.find("recycle_pool.park(extra)")
        if drain < 0:
            found.append("the reset never releases the extras the last rebuild did not adopt")
        if park < 0:
            found.append("the reset never parks a stale extra")
        if drain >= 0 and park >= 0 and drain > park:
            found.append("the reset releases the pool after parking, which releases the extras it just parked")
        if not re.search(r"refcount\.load\([^)]*\)\s*==\s*1", reset) or "weight_ext == nullptr" not in reset:
            found.append("the reset parks an extra that something else still references")
        if not re.search(
            r"own_storage\s*=\s*ggml_sycl_compute_extra_holds_only_own_storage\(\s*\*extra, ctx->device, n_devices, "
            r"ctx->dev_ptr, ctx->size_bytes\)", reset
        ) or "if (unshared && own_storage && ctx->recycle_pool.park(extra))" not in reset:
            found.append("the reset parks an extra that names storage outside this buffer")
        if "recycle_pool.forget(extra)" not in reset:
            found.append("the reset releases an extra without forgetting its key")

    dtor = body(code, DTOR_SIG)
    if dtor is None:
        found.append("~ggml_backend_sycl_buffer_context is missing")
    elif "recycle_pool.drain(" not in dtor:
        found.append("the buffer context's destructor leaks the parked extras")

    return found


MUTATIONS = [
    ("ggml_sycl_compute_extra_adopt(ctx, tensor, recycle_key);", "(void) recycle_key;", "never adopts"),
    ("    recycled->model_id   = 0;\n", "", "keeps its model_id"),
    ("    recycled->cache_uuid = 0;\n", "", "keeps its cache_uuid"),
    ("recycled->data_device[ctx->device] != data", "false", "storage pointer"),
    ("ctx->recycle_pool.park(extra)", "false", "never parks"),
    ("extra->weight_ext == nullptr && ", "", "still references"),
    ("extra->refcount.load(std::memory_order_acquire) == 1 &&\n", "true &&\n", "still references"),
    ("unshared && own_storage && ", "unshared && ", "outside this buffer"),
    ("    const bool                  recyclable = ", "    delete new ggml_tensor_extra_gpu;\n    const bool recyclable = ",
     "already created an extra"),
    ("ctx->recycle_pool.note(extra, recycle_key);", ";", "does not note the key"),
    ("    ctx->tensor_extras.push_back({ tensor, recycled });\n", "", "not handed back"),
    ("ctx->recycle_pool.drain([&released]", "(void) ([&released]", "never releases the extras"),
    ("            ctx->recycle_pool.drain([&released]",
     "            ctx->recycle_pool.park(extra);\n            ctx->recycle_pool.drain([&released]", "after parking"),
    ("ctx->recycle_pool.forget(extra);", ";", "without forgetting"),
    (INIT_SIG, "", "init_tensor is missing"),
    (ADOPT_SIG, "", "extra_adopt is missing"),
    (RESET_SIG, "", "buffer_reset is missing"),
    (DTOR_SIG, "", "buffer_context is missing"),
    ("ggml_sycl_compute_extra_take(ctx, recyclable);", "new ggml_tensor_extra_gpu{};", "while one is parked"),
    ("recyclable ? ctx->recycle_pool.take_any() : nullptr", "ctx->recycle_pool.take_any()", "recyclable tensor only"),
    ("        reset_extra_gpu(extra);\n", "", "without a reset"),
    (TAKE_SIG, "", "extra_take is missing"),
    ("        recycle_pool.drain([](ggml_tensor_extra_gpu * extra) { release_extra_gpu(extra); });\n", "", "destructor"),
]


COMMON_MUTATIONS = [
    ("    GGML_ASSERT(extra->refcount.load(std::memory_order_acquire) == 1", "    GGML_ASSERT(true", "still references"),
    ("    extra->~ggml_tensor_extra_gpu();\n", "", "members carry over"),
    ("    ggml_sycl_unregister_optimize_feature(&extra->optimized_feature);\n    extra->~", "    extra->~",
     "optimize_feature registered"),
    (EXTRA_RESET_SIG, "", "reset_extra_gpu is missing"),
]


def test_current_source_is_clean() -> None:
    found = violations(SRC.read_text(), COMMON.read_text())
    assert not found, "\n".join(found)


def test_mutations_are_witnessed() -> None:
    source = SRC.read_text()
    common = COMMON.read_text()
    for in_common, mutations in ((False, MUTATIONS), (True, COMMON_MUTATIONS)):
        target = common if in_common else source
        for old, new, expect in mutations:
            assert target.count(old) >= 1, f"mutation target missing, do not trust the gate: {old!r}"
            mutated = target.replace(old, new, 1)
            found = violations(source, mutated) if in_common else violations(mutated, common)
            assert any(expect in f for f in found), f"mutation {old!r} -> {new!r} not caught (found: {found})"


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

#!/usr/bin/env python3
"""Every device command of the SYCL op files carries one kernel profiler label.

A submission is labelled when it sits inside the parentheses of a ggml_sycl_profile_* call or of
ggml_sycl_submit_binbcast_kernel, or when its event is passed to a profile record_event call later in the
same function. A second label on the same submission counts the command twice and fails the gate.
mem_copy_async and mem_fill_async label themselves in mem-ops.cpp; mem_copy_ptr_async does not.
Limits: only the files in OP_FILES are read, and only queue submissions, the unary launchers and
mem_copy_ptr_async are recognised.
"""
import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent / "ggml" / "src" / "ggml-sycl"

OP_FILES = """
binbcast.cpp concat.cpp conv2d-dw.cpp cpy.cpp cumsum.cpp element_wise.cpp fattn.cpp fattn-onednn.cpp fattn-qsa-rows.cpp
fill.cpp gated_delta_net.cpp getrows.cpp ggml-sycl.cpp im2col.cpp norm.cpp pad.cpp repeat_back.cpp
roll.cpp rope.cpp set.cpp set_rows.cpp softmax.cpp ssm_conv.cpp ssm_scan.cpp topk.cpp upscale.cpp
dsv4-hc-kernels.hpp kv-cache-quant.hpp lightning-indexer-kernel.hpp top-k-mask-kernel.hpp top-k-rows-kernel.hpp
""".split()

# reason -> {function of ggml-sycl.cpp or (file, function): unlabelled submissions}
EXEMPT_BY_REASON = {
    "test hook": {
        "ggml_backend_sycl_test_kv_room_delayed_write": 2,
        "ggml_sycl_q1_nvfp4_test_read_expert_table": 1,
        "ggml_sycl_q1_nvfp4_test_write_expert_slot": 1,
        "test_expert_admit_completes_a_block_read_through_its_table": 2,
        "test_expert_admit_completes_a_block_the_direct_route_serves": 2,
        "test_expert_loan_pointer_table_leases_case": 2,
        "test_moe_ptr_table_dispatch_bundle_retains_table_compact_missing": 1,
        "test_moe_ptr_table_does_not_persist_pointer_cache": 1,
        "test_move_owner_slot": 1,
    },
    "model load or planning, not a decode step": {
        "ggml_sycl_plan_dry_run_plans": 1,
        "ggml_sycl_reset_model_load_scratch_state": 1,
        "populate_inventory_globals": 1,
        "sycl_reorder_parallel_for": 2,
    },
    "debug read-back of a tensor, off by default": {
        "ggml_sycl_compute_forward": 1,
        "ggml_sycl_node_checksum_detail_dump_src": 1,
    },
    "empty marker or host task, no device kernel or copy": {
        "ggml_sycl_submit_mul_mat_unpin_event": 2,
        "ggml_sycl_submit_queue_sync_event": 4,
        "moe_cpu_job_join_on_queue": 1,
        "ggml_sycl_moe_direct_host_join": 1,
        "ggml_sycl_mul_mat_id": 2,
    },
    "thread pool submit, not a SYCL queue": {
        "ggml_sycl_dispatch_host_flash_attn_async": 1,
        "ggml_sycl_dispatch_host_flash_attn_sync": 1,
    },
}
EXEMPT = {("ggml-sycl.cpp", function): (count, reason)
          for reason, functions in EXEMPT_BY_REASON.items() for function, count in functions.items()}
EXEMPT["norm.cpp", "rms_norm_mul_registers"] = (1, "takes the handler of a submit that its caller labels")

SUBMIT = re.compile(r"(?:->|\.)(?:parallel_for|single_task|submit|memcpy|memset|fill|ext_oneapi_memcpy2d|copy)"
                    r"\s*(?:<[^()]*>)?\(|\b(?:unary_op_launch_\w+|mem_copy_ptr_async)\s*(?:<[^()]*>)?\(")
LABEL = re.compile(r"\b(?:\w*profile_(?:submit|op|record_returned_event)\w*|ggml_sycl_submit_binbcast_kernel)"
                   r"\s*(?:<[^()]*>)?\(")
DEFINITION = re.compile(r"^(?:[\w:<>\*&\[\]]+[ \t]+)*[\*&]?([\w:]+)\s*\(", re.M)
NOT_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)


def blank(source):
    return NOT_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)


def closing(source, opening):
    depth = 0
    for i in range(opening, len(source)):
        depth += {"(": 1, ")": -1}.get(source[i], 0)
        if depth == 0:
            return i
    return len(source)


def recorded_later(source, at):
    """True when the event of the call starting at `at` is recorded before the next definition."""
    target = re.search(r"(\w+)\s*=\s*(?:\*?[\w.]+(?:\(\))?\s*(?:->|\.)?\s*)?$", source[max(0, at - 120):at])
    if not target:
        return False
    following = DEFINITION.search(source, at)
    body = source[at:following.start() if following else len(source)]
    return re.search(r"profile_record_event\s*\([^;]*\b%s\b" % target[1], body) is not None


def check(source):
    """(unlabelled submissions as (line, enclosing function), lines of submissions labelled twice)."""
    source = blank(source)
    calls = list(LABEL.finditer(source))
    spans = [(m.end() - 1, closing(source, m.end() - 1)) for m in calls]
    line_of = lambda at: source.count("\n", 0, at) + 1
    twice = [line_of(m.start()) for m in calls
             if m[0].startswith("ggml_sycl_profile_op")
             and (any(a < m.start() < b for a, b in spans) or recorded_later(source, m.start()))]
    found = []
    for m in SUBMIT.finditer(source):
        if any(a < m.start() < b for a, b in spans):
            continue
        # the submission starts at its receiver, `stream` in `event = stream->submit(`
        receiver = re.search(r"\*?[\w.]+(?:\(\))?\s*$", source[max(0, m.start() - 80):m.start()])
        if recorded_later(source, m.start() - (len(receiver[0]) if receiver else 0)):
            # what its command group submits is labelled with it
            spans.append((m.end() - 1, closing(source, m.end() - 1)))
            continue
        names = DEFINITION.findall(source, 0, m.start())
        # a launcher's own definition is not a call of it
        if names and names[-1].startswith("unary_op_launch_"):
            continue
        found.append((line_of(m.start()), names[-1] if names else "?"))
    return found, twice


def main():
    errors = []
    seen = Counter()
    lines = {}
    for name in OP_FILES:
        found, twice = check((ROOT / name).read_text())
        errors += [f"{name}:{line}: labelled twice" for line in twice]
        for line, function in found:
            seen[name, function] += 1
            lines.setdefault((name, function), []).append(line)
    for key in sorted(set(seen) | set(EXEMPT)):
        allowed = EXEMPT.get(key, (0, ""))[0]
        if seen[key] != allowed:
            errors.append(f"{key[0]} {key[1]}: {seen[key]} unlabelled submissions, {allowed} exempt, lines {lines.get(key, [])}")
    for error in errors:
        print(error)
    print(f"{len(OP_FILES)} files, {sum(seen.values())} exempt or unlabelled submissions, {len(errors)} mismatches")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

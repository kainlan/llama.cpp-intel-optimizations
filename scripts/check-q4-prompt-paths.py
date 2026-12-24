#!/usr/bin/env python3
"""Check which Q4_K prompt projection paths, and the fused norm ahead of them, a real run took.

Read a run log made with GGML_SYCL_GRAPH_DIAG=1. The backend prints one line per submission,
"[SYCL-GRAPH] Q4_K prompt <path>: <node> n=<count>", and one per refusal,
"[SYCL-GRAPH] Q4_K prompt declined at <node>: <reason>". The fused post norm, residual, pre norm and half cast
(bit 10) prints "[SYCL-GRAPH] fused norm: <node> n=<count>" per use and
"[SYCL-GRAPH] fused norm declined (<reason>) at <node>: <condition> n=<count>" per refusal. Exit 0 only when each
of the five projection paths (ffn, q, kv, gate, out) and the norm ran at least once and nothing was declined.
Four declines per batch are the shape of the graph, against 101 uses, and are accepted up to that rate: the norm of
the embeddings (no weight product follows), the first layer's attention norm (no residual add precedes it), and the
last layer's attention norm, whose product the gather of the output rows also reads, with the second look at it that
starts from its own RMS_NORM node.
The paths take a batch of 64 to 512 rows. A batch with 64 or more output rows (llama-perplexity scores the second
half of a context that way) keeps its last layer, behind the gather of the output rows, in that range; with fewer
outputs no path looks at that layer. Per such batch the graph adds four more declines: the last layer's
attn_gate_proj ("projection shape, type or name does not match", one, and only at that layer, because the gather
parts it from Q, K and V), the fused norm whose chain ends at that gate ("the node after the chain does not start a
Q4_K prompt projection group", one) and two more "chain node 2 ... is not the ADD of the residual". The number of
such batches is read from the log, as the runs of both the out and the ffn path at the last layer (the highest layer
a q path ran at), and the extra declines are accepted only up to that count.
Exit 1 otherwise, naming the paths that never ran and the declined reasons with their counts. Exit 2 when the
log holds no such line at all (wrong flag, wrong build). Exit 2 as well, with one line, when a log cannot be read.
Pass --no-norm for a run with bit 10 cleared (a bit 9 only run): it fails when the log holds a "fused norm" line.

The 8-bit feed-forward product is the default (GGML_SYCL_PP_FFN_INT8 unset or 1): it prints
"[SYCL-GRAPH] Q4_K prompt ffn_int8: <node> n=<count>" in place of the exact "ffn" line, and one
"[SYCL-GRAPH] Q4_K int8 FFN declined at <node>: <reason>: <detail>" per refusal (the group then runs exact). By default
the check requires ffn_int8 to have run, no exact ffn group to have run (a layer that fell back is a failure here, not
a pass) and no int8 refusal.
Pass --exact-ffn for a run with GGML_SYCL_PP_FFN_INT8=0: the exact "ffn" line is required and an ffn_int8 line is a
failure. --int8-ffn is still accepted and changes nothing, so old command lines work.

    scripts/check-q4-prompt-paths.py <log> [<log> ...]
    scripts/check-q4-prompt-paths.py --self-test
"""
import collections
import contextlib
import io
import re
import sys

PATHS = ("ffn", "q", "kv", "gate", "out")
INT8_PATHS = ("ffn_int8", "q", "kv", "gate", "out")
NORM_RAN = re.compile(r"\[SYCL-GRAPH\] fused norm: (\S+) n=(\d+)")
NORM_DECLINED = re.compile(r"\[SYCL-GRAPH\] fused norm declined \((\w+)\) at (\S+): (.*) n=\d+\s*$")
# Declines that follow from the graph, not from a fault: how many per batch, and whose. Anything above fails.
NORM_EXPECTED = {
    "(chain): chain node 1 (after the first norm) is not MUL": (1, "the norm of the embeddings"),
    "(chain): chain node 2 (after the weight product) is not the ADD of the residual":
        (2, "the attention norms of the first and the last layer"),
    "(consumer): pre-norm product a has a reader outside the projection group or is an output":
        (1, "the last layer's attention input, also read by the gather of the output rows"),
}
NORM_USES_PER_BATCH = 100  # 101 in a 52-layer batch
# What a batch with 64 or more output rows adds on top, per such batch (see the docstring). Keyed like
# NORM_EXPECTED, and by the bare reason for the one projection decline, which is also pinned to the last layer's
# attn_gate_proj.
ALL_OUTPUT_EXPECTED = {
    "(group): the node after the chain does not start a Q4_K prompt projection group":
        (1, "the last layer's norm of a batch with 64 or more output rows"),
    "(chain): chain node 2 (after the weight product) is not the ADD of the residual":
        (2, "the chains around the last layer of a batch with 64 or more output rows"),
}
SHAPE_DECLINE = "projection shape, type or name does not match"
SHAPE_DECLINE_NODE = "attn_gate_proj"
LAYER = re.compile(r"-(\d+)$")
RAN = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt (\w+): (\S+) n=(\d+)")
DECLINED = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt declined at (\S+): (.*)")
INT8_DECLINED = re.compile(r"\[SYCL-GRAPH\] Q4_K int8 FFN declined at (\S+): ([^:]+): (.*)")


def scan(lines):
    ran = collections.Counter()
    declined = collections.Counter()
    first_decline = {}
    # (path, layer) -> runs, and reason -> node -> declines, for the last-layer checks of verdict().
    layer_runs = collections.Counter()
    decline_nodes = collections.defaultdict(collections.Counter)
    for line in lines:
        m = NORM_RAN.search(line)
        if m:
            ran["norm"] += 1
            continue
        m = NORM_DECLINED.search(line)
        if m:
            reason = f"fused norm declined ({m.group(1)}): {m.group(3).strip()}"
            declined[reason] += 1
            first_decline.setdefault(reason, line.strip())
            continue
        m = RAN.search(line)
        if m and m.group(1) in PATHS + ("ffn_int8",):
            ran[m.group(1)] += 1
            layer = LAYER.search(m.group(2))
            if layer:
                layer_runs[(m.group(1), int(layer.group(1)))] += 1
            continue
        m = INT8_DECLINED.search(line)
        if m:
            reason = f"int8 FFN declined: {m.group(2)}"
            declined[reason] += 1
            first_decline.setdefault(reason, line.strip())
            continue
        m = DECLINED.search(line)
        if m:
            # The part before " [" is the reason class; the bracket holds per-tensor detail.
            reason = m.group(2).split(" [", 1)[0].strip()
            declined[reason] += 1
            decline_nodes[reason][m.group(1)] += 1
            first_decline.setdefault(reason, line.strip())
    return ran, declined, first_decline, layer_runs, decline_nodes


def batches_all_output(layer_runs):
    """Batches with 64 or more output rows: the last layer runs both out and ffn, which fewer outputs trim away."""
    layers = [layer for (path, layer) in layer_runs if path == "q"]
    if not layers:
        return None, 0
    last = max(layers)
    ffn = layer_runs[("ffn", last)] + layer_runs[("ffn_int8", last)]
    return last, min(layer_runs[("out", last)], ffn)


def verdict(lines, norm=True, exact_ffn=False):
    int8 = not exact_ffn
    ran, declined, first_decline, layer_runs, decline_nodes = scan(lines)
    last_layer, all_output = batches_all_output(layer_runs)
    paths = (INT8_PATHS if int8 else PATHS) + (("norm",) if norm else ())
    out = ["path counts: " + " ".join(f"{p}={ran[p]}" for p in paths) + f" declined={sum(declined.values())}"]
    if not ran and not declined:
        out.append("no Q4_K prompt line in the log: run with GGML_SYCL_GRAPH_DIAG=1 on a build with the prompt paths")
        return 2, out
    code = 0
    for p in paths:
        if not ran[p]:
            out.append(f"FAIL: path {p} never ran")
            code = 1
    if not norm and (ran["norm"] or any(r.startswith("fused norm declined") for r in declined)):
        # A run that was meant to clear bit 10 shows the norm path: the switch did not do what the run assumed.
        out.append(f"FAIL: --no-norm, but the log holds {ran['norm']} fused norm use(s) and "
                   f"{sum(n for r, n in declined.items() if r.startswith('fused norm declined'))} refusal(s)")
        code = 1
    if int8 and ran["ffn"]:
        out.append(f"FAIL: {ran['ffn']} exact ffn groups ran by default (int8 refused or not planned)")
        code = 1
    if not int8 and ran["ffn_int8"]:
        out.append(f"FAIL: {ran['ffn_int8']} ffn_int8 groups ran with GGML_SYCL_PP_FFN_INT8=0 (--exact-ffn)")
        code = 1
    if all_output:
        out.append(f"batches with 64 or more output rows (last layer {last_layer} ran out and ffn): {all_output}")
    for reason, n in declined.most_common():
        key = reason.removeprefix("fused norm declined ")
        per_batch, whose = NORM_EXPECTED.get(key, (0, ""))
        extra, extra_whose = ALL_OUTPUT_EXPECTED.get(key, (0, ""))
        if reason == SHAPE_DECLINE and last_layer is not None:
            # Only the last layer's attn_gate_proj, and no more often than there are such batches.
            at_last = decline_nodes[reason][f"{SHAPE_DECLINE_NODE}-{last_layer}"]
            if 0 < at_last <= all_output:
                out.append(f"expected: {at_last} declined: {reason} (the last layer's {SHAPE_DECLINE_NODE} of a "
                           f"batch with 64 or more output rows)")
                n -= at_last
                if not n:
                    continue
        # The rate of the graph's own declines is per batch, counted by the norm's uses; the extra ones are counted
        # in the batches with 64 or more output rows, so the sum is compared in hundredths of a batch.
        allowed = per_batch * ran["norm"] + extra * all_output * NORM_USES_PER_BATCH
        if allowed and n * NORM_USES_PER_BATCH <= allowed:
            out.append(f"expected: {n} declined: {reason} ({whose or extra_whose})")
            continue
        out.append(f"FAIL: {n} declined: {reason}")
        out.append(f"      first: {first_decline[reason]}")
        code = 1
    if code == 0:
        out.append("OK: every path ran and nothing was declined beyond the expected")
    return code, out


def self_test():
    sub = "[SYCL-GRAPH] Q4_K prompt {}: blk.0.{} n={}"
    good = [
        "[SYCL-GRAPH] fused norm: ffn_norm-3 n=1",
        sub.format("ffn", "ffn_gate", 1),
        sub.format("q", "attn_q", 1),
        sub.format("kv", "attn_k", 1),
        sub.format("gate", "attn_gate", 1),
        sub.format("out", "attn_o_proj-3", 1),
        "unrelated line",
    ]
    int8_good = [l.replace("prompt ffn:", "prompt ffn_int8:") for l in good]
    int8_declined = ("[SYCL-GRAPH] Q4_K int8 FFN declined at ffn_gate-3: dead buffers overlap: the gate and up "
                     "outputs overlap each other")
    declined = "[SYCL-GRAPH] Q4_K prompt declined at attn_o_proj-3: input not bindable: tensor is a view [tensor x]"
    norm_first = ("[SYCL-GRAPH] fused norm declined (chain) at attn_norm-0: chain node 2 (after the weight product) "
                  "is not the ADD of the residual n=1")
    norm_embd = ("[SYCL-GRAPH] fused norm declined (chain) at embd_norm: chain node 1 (after the first norm) is not MUL "
                 "n=1")
    norm_last = ("[SYCL-GRAPH] fused norm declined (consumer) at node_2171: pre-norm product a has a reader outside the "
                 "projection group or is an output n=1")
    norm_other = "[SYCL-GRAPH] fused norm declined (alias) at ffn_norm-5: r overlaps w_post n=1"
    cases = [
        ("all paths, no decline", good, 0),
        ("out never ran", [l for l in good if " out:" not in l], 1),
        ("ffn never ran", [l for l in good if " ffn:" not in l], 1),
        ("all ran but one decline", good + [declined], 1),
        ("norm never ran", [l for l in good if "fused norm" not in l], 1),
        ("norm never ran, bit 10 off", "NONORM", 0),
        ("norm used, bit 10 said off", "NORMUSED", 1),
        ("norm declined, bit 10 said off", "NORMDECLINED", 1),
        ("norm declined for another reason", good + [norm_other], 1),
        ("first layer's norm declined once in a hundred", good * 100 + [norm_first], 0),
        ("the four declines of one batch", good * 101 + [norm_first, norm_first, norm_embd, norm_last], 0),
        ("one layer more than the last declined", good * 101 + [norm_last, norm_last], 1),
        ("three residual declines in a batch", good * 101 + [norm_first] * 3, 1),
        ("first layer's norm declined every time", good + [norm_first], 1),
        ("only declines", [declined], 1),
        ("no Q4_K line", ["nothing"], 2),
        ("empty", [], 2),
    ]
    int8_cases = [
        ("int8: every path ran, ffn as ffn_int8", int8_good, 0),
        ("int8: only the exact ffn ran (switch at 0 or not planned)", good, 1),
        ("int8: ffn_int8 never ran", [l for l in int8_good if "ffn_int8" not in l], 1),
        ("int8: one layer fell back to the exact group", int8_good + [good[1]], 1),
        ("int8: a refusal", int8_good + [int8_declined], 1),
        ("int8: no Q4_K line", ["nothing"], 2),
    ]
    # Whole batches of three layers (last layer 2). Few output rows trim the last layer to q and kv; a batch with many
    # output rows runs out and ffn there too, declines the gate projection and the norm after the ffn, and
    # has two more chain declines. Every batch has the embedding norm, the two attention norms and the gather read.
    def batch(all_output):
        g = "[SYCL-GRAPH] Q4_K prompt {}: {}-{} n=1"
        ls = ["[SYCL-GRAPH] fused norm: node_1 n=1"] * 34 * 3 + [norm_embd, norm_first, norm_first, norm_last]
        for i in range(3):
            ls += [g.format("q", "Qcur", i), g.format("kv", "Kcur", i), g.format("kv", "Vcur", i)]
            if i < 2:
                ls += [g.format("gate", "attn_gate_proj", i)]
            if i < 2 or all_output:
                ls += [g.format("out", "attn_o_proj", i), g.format("ffn", "ffn_gate", i)]
        if all_output:
            ls += [
                "[SYCL-GRAPH] Q4_K prompt declined at attn_gate_proj-2: " + SHAPE_DECLINE,
                "[SYCL-GRAPH] fused norm declined (group) at node_9: the node after the chain does not start a Q4_K "
                "prompt projection group n=1",
                "[SYCL-GRAPH] fused norm declined (chain) at norm: chain node 2 (after the weight product) is not "
                "the ADD of the residual n=1",
                "[SYCL-GRAPH] fused norm declined (chain) at node_8: chain node 2 (after the weight product) is not "
                "the ADD of the residual n=1",
            ]
        return ls

    shape_far = "[SYCL-GRAPH] Q4_K prompt declined at attn_gate_proj-1: " + SHAPE_DECLINE
    group_more = ("[SYCL-GRAPH] fused norm declined (group) at node_9: the node after the chain does not start a Q4_K "
                  "prompt projection group n=1")
    chain_more = ("[SYCL-GRAPH] fused norm declined (chain) at node_8: chain node 2 (after the weight product) is not "
                  "the ADD of the residual n=1")
    shape_more = "[SYCL-GRAPH] Q4_K prompt declined at attn_gate_proj-2: " + SHAPE_DECLINE
    cases += [
        ("batches with few output rows only", batch(False) * 3, 0),
        ("batches with few and with many output rows", batch(False) * 2 + batch(True), 0),
        ("every batch with many output rows", batch(True) * 3, 0),
        ("one more gate decline than such batches", batch(False) * 2 + batch(True) + [shape_more], 1),
        ("the gate decline at another layer", batch(False) * 2 + batch(True) + [shape_far], 1),
        ("one more group decline than such batches", batch(False) * 2 + batch(True) + [group_more], 1),
        ("one more chain decline than such batches", batch(False) * 2 + batch(True) + [chain_more], 1),
        ("the extra declines with no such batch",
         batch(False) * 3 + [l for l in batch(True) if "declined" in l and "consumer" not in l and "embd" not in l
                             and "norm-" not in l], 1),
    ]
    failed = 0
    for name, lines, want in cases:
        no_norm = lines in ("NONORM", "NORMUSED", "NORMDECLINED")
        if lines == "NORMUSED":
            lines = good
        elif lines == "NORMDECLINED":
            lines = [l for l in good if "fused norm" not in l] + [norm_other]
        elif no_norm:
            lines = [l for l in good if "fused norm" not in l]
        got, _ = verdict(lines, norm=not no_norm, exact_ffn=True)
        if got != want:
            print(f"self-test FAIL {name}: exit {got}, want {want}")
            failed += 1
    for name, lines, want in int8_cases:
        got, _ = verdict(lines)
        if got != want:
            print(f"self-test FAIL {name}: exit {got}, want {want}")
            failed += 1
    got, _ = verdict(int8_good, exact_ffn=True)
    if got != 1:
        print(f"self-test FAIL ffn_int8 in a run with --exact-ffn: exit {got}, want 1")
        failed += 1
    got, _ = verdict(good, exact_ffn=True)
    if got != 0:
        print(f"self-test FAIL exact ffn with --exact-ffn: exit {got}, want 0")
        failed += 1
    _, text = verdict(int8_good + [int8_declined, int8_declined])
    if not any("2 declined: int8 FFN declined: dead buffers overlap" in t for t in text):
        print("self-test FAIL: int8 refusals are not grouped by reason with a count")
        failed += 1
    for name, args, want in (("a missing log", ["x", "/nonexistent/q4-prompt.log"], 2),
                             ("a directory as the log", ["x", "."], 2)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            got = main(args)
        out = buf.getvalue().strip()
        if got != want or "\n" in out or "Traceback" in out or not out:
            print(f"self-test FAIL {name}: exit {got}, want {want}, output {out!r}")
            failed += 1
    _, text = verdict(good + [declined, declined])
    if not any("2 declined: input not bindable: tensor is a view" in t for t in text):
        print("self-test FAIL: declines are not grouped by reason with a count")
        failed += 1
    print("self-test " + ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    norm = "--no-norm" not in argv
    exact_ffn = "--exact-ffn" in argv
    argv = [a for a in argv if a not in ("--no-norm", "--exact-ffn", "--int8-ffn")]  # --int8-ffn: the default now
    if len(argv) < 2:
        print(__doc__)
        return 2
    lines = []
    for path in argv[1:]:
        try:
            with open(path, errors="replace") as f:
                lines.extend(f)
        except OSError as exc:
            print(f"cannot read the log {path}: {exc.strerror or exc}")
            return 2
    code, text = verdict(lines, norm, exact_ffn)
    print("\n".join(text))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

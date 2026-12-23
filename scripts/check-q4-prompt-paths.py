#!/usr/bin/env python3
"""Check which Q4_K prompt projection paths, and the fused norm ahead of them, a real run took.

Read a run log made with GGML_SYCL_GRAPH_DIAG=1. The backend prints one line per submission,
"[SYCL-GRAPH] Q4_K prompt <path>: <node> n=<count>", and one per refusal,
"[SYCL-GRAPH] Q4_K prompt declined at <node>: <reason>". The fused post norm, residual, pre norm and half cast
(bit 10) prints "[SYCL-GRAPH] fused norm: <node> n=<count>" per use and
"[SYCL-GRAPH] fused norm declined (<reason>) at <node>: <condition> n=<count>" per refusal. Exit 0 only when each
of the five projection paths (ffn, q, kv, gate, out) and the norm ran at least once and nothing was declined.
The one decline a healthy run has is the first layer's attention norm, which no residual add precedes ("chain
node 2 ... is not the ADD of the residual", once per batch): it is accepted up to 5 % of the norm's uses.
Exit 1 otherwise, naming the paths that never ran and the declined reasons with their counts. Exit 2 when the
log holds no such line at all (wrong flag, wrong build). Pass --no-norm for a run with bit 10 cleared.

    scripts/check-q4-prompt-paths.py <log> [<log> ...]
    scripts/check-q4-prompt-paths.py --self-test
"""
import collections
import re
import sys

PATHS = ("ffn", "q", "kv", "gate", "out")
NORM_RAN = re.compile(r"\[SYCL-GRAPH\] fused norm: (\S+) n=(\d+)")
NORM_DECLINED = re.compile(r"\[SYCL-GRAPH\] fused norm declined \((\w+)\) at (\S+): (.*) n=\d+\s*$")
# The first layer's attention norm follows the embedding, not an ADD: one such decline per batch is the design.
NORM_EXPECTED = "chain node 2 (after the weight product) is not the ADD of the residual"
NORM_EXPECTED_SHARE = 0.05
RAN = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt (\w+): (\S+) n=(\d+)")
DECLINED = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt declined at (\S+): (.*)")


def scan(lines):
    ran = collections.Counter()
    declined = collections.Counter()
    first_decline = {}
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
        if m and m.group(1) in PATHS:
            ran[m.group(1)] += 1
            continue
        m = DECLINED.search(line)
        if m:
            # The part before " [" is the reason class; the bracket holds per-tensor detail.
            reason = m.group(2).split(" [", 1)[0].strip()
            declined[reason] += 1
            first_decline.setdefault(reason, line.strip())
    return ran, declined, first_decline


def verdict(lines, norm=True):
    ran, declined, first_decline = scan(lines)
    paths = PATHS + (("norm",) if norm else ())
    out = ["path counts: " + " ".join(f"{p}={ran[p]}" for p in paths) + f" declined={sum(declined.values())}"]
    if not ran and not declined:
        out.append("no Q4_K prompt line in the log: run with GGML_SYCL_GRAPH_DIAG=1 on a build with the prompt paths")
        return 2, out
    code = 0
    for p in paths:
        if not ran[p]:
            out.append(f"FAIL: path {p} never ran")
            code = 1
    for reason, n in declined.most_common():
        if reason.endswith(NORM_EXPECTED) and n <= NORM_EXPECTED_SHARE * ran["norm"]:
            out.append(f"expected: {n} declined: {reason} (the first layer's attention norm)")
            continue
        out.append(f"FAIL: {n} declined: {reason}")
        out.append(f"      first: {first_decline[reason]}")
        code = 1
    if code == 0:
        out.append("OK: every path ran and nothing was declined")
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
    declined = "[SYCL-GRAPH] Q4_K prompt declined at attn_o_proj-3: input not bindable: tensor is a view [tensor x]"
    norm_first = ("[SYCL-GRAPH] fused norm declined (chain) at attn_norm-0: chain node 2 (after the weight product) "
                  "is not the ADD of the residual n=1")
    norm_other = "[SYCL-GRAPH] fused norm declined (alias) at ffn_norm-5: r overlaps w_post n=1"
    cases = [
        ("all paths, no decline", good, 0),
        ("out never ran", [l for l in good if " out:" not in l], 1),
        ("ffn never ran", [l for l in good if " ffn:" not in l], 1),
        ("all ran but one decline", good + [declined], 1),
        ("norm never ran", [l for l in good if "fused norm" not in l], 1),
        ("norm never ran, bit 10 off", "NONORM", 0),
        ("norm declined for another reason", good + [norm_other], 1),
        ("first layer's norm declined once in a hundred", good * 100 + [norm_first], 0),
        ("first layer's norm declined every time", good + [norm_first], 1),
        ("only declines", [declined], 1),
        ("no Q4_K line", ["nothing"], 2),
        ("empty", [], 2),
    ]
    failed = 0
    for name, lines, want in cases:
        no_norm = lines == "NONORM"
        got, _ = verdict([l for l in good if "fused norm" not in l] if no_norm else lines, norm=not no_norm)
        if got != want:
            print(f"self-test FAIL {name}: exit {got}, want {want}")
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
    argv = [a for a in argv if a != "--no-norm"]
    if len(argv) < 2:
        print(__doc__)
        return 2
    lines = []
    for path in argv[1:]:
        with open(path, errors="replace") as f:
            lines.extend(f)
    code, text = verdict(lines, norm)
    print("\n".join(text))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

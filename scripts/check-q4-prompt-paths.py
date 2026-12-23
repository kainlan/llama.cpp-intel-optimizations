#!/usr/bin/env python3
"""Check which Q4_K prompt projection paths a real run took.

Read a run log made with GGML_SYCL_GRAPH_DIAG=1. The backend prints one line per submission,
"[SYCL-GRAPH] Q4_K prompt <path>: <node> n=<count>", and one per refusal,
"[SYCL-GRAPH] Q4_K prompt declined at <node>: <reason>". Exit 0 only when each of the five paths (ffn, q, kv,
gate, out) ran at least once and nothing was declined. Exit 1 otherwise, naming the paths that never ran and the
declined reasons with their counts. Exit 2 when the log holds no such line at all (wrong flag, wrong build).

    scripts/check-q4-prompt-paths.py <log> [<log> ...]
    scripts/check-q4-prompt-paths.py --self-test
"""
import collections
import re
import sys

PATHS = ("ffn", "q", "kv", "gate", "out")
RAN = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt (\w+): (\S+) n=(\d+)")
DECLINED = re.compile(r"\[SYCL-GRAPH\] Q4_K prompt declined at (\S+): (.*)")


def scan(lines):
    ran = collections.Counter()
    declined = collections.Counter()
    first_decline = {}
    for line in lines:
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


def verdict(lines):
    ran, declined, first_decline = scan(lines)
    out = ["path counts: " + " ".join(f"{p}={ran[p]}" for p in PATHS) + f" declined={sum(declined.values())}"]
    if not ran and not declined:
        out.append("no Q4_K prompt line in the log: run with GGML_SYCL_GRAPH_DIAG=1 on a build with the prompt paths")
        return 2, out
    code = 0
    for p in PATHS:
        if not ran[p]:
            out.append(f"FAIL: path {p} never ran")
            code = 1
    for reason, n in declined.most_common():
        out.append(f"FAIL: {n} declined: {reason}")
        out.append(f"      first: {first_decline[reason]}")
        code = 1
    if code == 0:
        out.append("OK: every path ran and nothing was declined")
    return code, out


def self_test():
    sub = "[SYCL-GRAPH] Q4_K prompt {}: blk.0.{} n={}"
    good = [
        sub.format("ffn", "ffn_gate", 1),
        sub.format("q", "attn_q", 1),
        sub.format("kv", "attn_k", 1),
        sub.format("gate", "attn_gate", 1),
        sub.format("out", "attn_o_proj-3", 1),
        "unrelated line",
    ]
    declined = "[SYCL-GRAPH] Q4_K prompt declined at attn_o_proj-3: input not bindable: tensor is a view [tensor x]"
    cases = [
        ("all paths, no decline", good, 0),
        ("out never ran", [l for l in good if " out:" not in l], 1),
        ("ffn never ran", [l for l in good if " ffn:" not in l], 1),
        ("all ran but one decline", good + [declined], 1),
        ("only declines", [declined], 1),
        ("no Q4_K line", ["nothing"], 2),
        ("empty", [], 2),
    ]
    failed = 0
    for name, lines, want in cases:
        got, _ = verdict(lines)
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
    if len(argv) < 2:
        print(__doc__)
        return 2
    lines = []
    for path in argv[1:]:
        with open(path, errors="replace") as f:
            lines.extend(f)
    code, text = verdict(lines)
    print("\n".join(text))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

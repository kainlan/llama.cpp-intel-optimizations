#!/usr/bin/env python3
"""Summarise llama-speculative-simple logs for the qwen4exp MTP measurement.

Input: one log per arm, named `<head>_n<k>[_p05]_<prompt>.log` (`_p05` = --spec-draft-p-min 0.5) (see
scripts/qwen4exp-mtp-acceptance.sh).  Output: per-arm draft acceptance and mean
tokens per round, plus a token-weighted roll-up per (head, n-max).

What the numbers are:
  accept_rate  accepted / offered draft tokens from the per-round lines when the log has them (-lv 5),
               otherwise n_accept / n_drafted as llama-speculative-simple prints it.  With a context that
               cannot drop part of a sequence, the binary rolls a partly rejected draft back and replays
               the accepted tokens plus the target's correction; its n_drafted and n_accept count that
               replay, not the draft, so they overstate acceptance.  Such a log without the round lines is
               labelled `summary-with-replays`.
  mean_len     tokens produced per verify round (1 + accepted drafts).  Taken
               from the `#mean acc len` statistics line when the log has it
               (run with -lv 4); otherwise derived as n_predict / (n_drafted /
               n_draft), which assumes every round drafted exactly n_draft
               tokens, and labelled `derived`.

Per arm, from the round lines and the statistics line: drafts offered and accepted, the same by draft
position, rounds (one draft each), tokens a round and the sizes of the target's check batches.  round_ms is
the decode time over the rounds, draft_ms the statistics line's draft() time over the rounds, and check_ms
the rest: the check batch, the draft context's catch-up decode, any rollback and replay, and sampling.  No
log line times those apart, and no line lists the experts a check batch reads.

An arm named `base_<prompt>` is a llama-completion run without speculation.  With one, the parser prints for
each draft length the draft_length_speedup() of the arms over the plain decode of the same prompts.  It
prints the figure and decides nothing.

--pairs DIR reads interleaved baseline-vs-MTP pairs, `base_<prompt>_<n>.log` (llama-completion, no
speculation) next to `mtp_<prompt>_<n>.log` (llama-speculative-simple), and prints the MTP decode rate over
the baseline's.  The baseline rate is runs / seconds from its `common_perf_print` "eval time" line (the
log's own t/s is rounded to 2 places); the MTP rate is the `decoded ... speed` figure.  The two timers
cover 255 and 259 tokens respectively (the prompt pass emits the first token in both), a 0.4% asymmetry.

A log whose summary shows n_drafted == 0 is rejected rather than reported as
0% acceptance: that is speculation that never ran, not speculation that
failed, and the two must not share a row.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

INT_FIELDS = ("n_draft", "n_predict", "n_drafted", "n_accept")
# at -lv 4 every line carries a "<s>.<ms>.<us>.<ns> <level> " log prefix; at default verbosity none does
LOG_PREFIX = r"^(?:\d+\.\d+\.\d+\.\d+ [A-Z] )?"
STATS_RE = re.compile(r"#mean acc len = ([0-9.]+)(?:, #acc rate/pos = \(([^)]*)\))?")
BASE_EVAL_RE = re.compile(r"common_perf_print:\s+eval time =\s+([0-9.]+) ms /\s+(\d+) runs")
PAIR_NAME_RE = re.compile(r"^base_(?P<prompt>[a-z]+)_(?P<idx>\d+)\.log$")
CALLS_RE = re.compile(r"draft-mtp: #calls\(b,g,a\) =\s*\d+\s+\d+\s+(\d+),")
DUR_RE = re.compile(r"dur\(b,g,a\) = [0-9.]+, ([0-9.]+), [0-9.]+ ms")
CHECKPOINT_LINE = "speculative decoding will use checkpoints"
# not anchored: generated text has no trailing newline, so a debug line can follow it on one line
ROUND_RE = re.compile(r"partial acceptance: (\d+) < (\d+), restoring checkpoint"
                      r"|accepted (\d+)/(\d+) draft tokens, the last target token is")
DECODE_RE = re.compile(r"decoded\s+(\d+) tokens in\s+([0-9.]+) seconds, speed:\s+([0-9.]+) t/s")


class LogError(Exception):
    pass


def parse_rounds(text: str) -> dict | None:
    """Rebuild each draft's round from speculative-simple's debug lines; None when there are none."""
    rounds: list[list[int]] = []  # [offered, accepted]
    batches: dict[int, int] = {}
    replay = None  # size of the draft the next line replays
    replay_rejections = summary_drafted = summary_accepted = 0

    def checked(n_draft: int) -> None:
        batches[n_draft + 1] = batches.get(n_draft + 1, 0) + 1

    for m in ROUND_RE.finditer(text):
        if m.group(1) is not None:
            accepted, offered = int(m.group(1)), int(m.group(2))
            if replay is None:
                rounds.append([offered, accepted])
            else:
                replay_rejections += 1
                rounds[-1][1] = min(rounds[-1][1], accepted)
            checked(offered)
            replay = accepted + 1
        else:
            accepted, offered = int(m.group(3)), int(m.group(4))
            if replay is None:
                rounds.append([offered, accepted])
            replay = None
            checked(offered)
            summary_drafted += offered
            summary_accepted += accepted
    if not rounds:
        return None
    n_pos = max(r[0] for r in rounds)
    return {
        "rounds": len(rounds),
        "offered": sum(r[0] for r in rounds),
        "accepted": sum(r[1] for r in rounds),
        "pos_offered": [sum(r[0] > i for r in rounds) for i in range(n_pos)],
        "pos_accepted": [sum(r[1] > i for r in rounds) for i in range(n_pos)],
        "check_batches": {str(k): v for k, v in sorted(batches.items())},
        "replay_rejections": replay_rejections,
        "unfinished": replay is not None,
        "summary_drafted": summary_drafted,
        "summary_accepted": summary_accepted,
    }


def draft_length_speedup(tokens_per_round: float, check_ms: float, draft_ms: float, plain_ms: float) -> float:
    """Decode speedup of one draft length: the MTP token rate over the plain one.

    tokens_per_round  tokens one round adds to the output
    check_ms          target time a round (check batch and everything that is not drafting)
    draft_ms          draft time a round
    plain_ms          time of one token in a run without speculation
    """
    return tokens_per_round / (check_ms + draft_ms) * plain_ms


def parse_log(path: pathlib.Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = path.stem.split("_")
    has_p_min = len(parts) >= 4 and re.fullmatch(r"p\d+", parts[2]) is not None
    rec: dict = {"arm": path.stem}
    for name in INT_FIELDS:
        m = re.search(LOG_PREFIX + r"%s\s*= (\d+)\s*$" % name, text, re.M)
        if not m:
            raise LogError("%s: no '%s' line (the run did not reach the speculative summary)" % (path.name, name))
        rec[name] = int(m.group(1))
    if rec["n_drafted"] == 0:
        raise LogError("%s: no draft tokens were generated (n_drafted = 0); speculation was not active" % path.name)
    if rec["n_draft"] <= 0:
        raise LogError("%s: n_draft = %d" % (path.name, rec["n_draft"]))

    rec["accept_rate"] = rec["n_accept"] / rec["n_drafted"]

    stats = None
    for m in STATS_RE.finditer(text):
        stats = m
    if stats:
        rec["mean_len"] = float(stats.group(1))
        rec["mean_len_source"] = "stats"
        pos = stats.group(2)
        rec["acc_rate_per_pos"] = [float(x) for x in pos.split(",")] if pos else None
    elif has_p_min:
        # a p-min filter ends drafts early, so rounds no longer draft exactly n_draft tokens
        raise LogError("%s: a p-min arm needs the '#mean acc len' statistics line (run with -lv 4)" % path.name)
    else:
        rounds = rec["n_drafted"] / rec["n_draft"]
        rec["mean_len"] = rec["n_predict"] / rounds
        rec["mean_len_source"] = "derived"
        rec["acc_rate_per_pos"] = None

    dec = DECODE_RE.search(text)
    rec["decode_tps"] = float(dec.group(3)) if dec else None
    rec["decode_ms"] = 1000.0 * float(dec.group(2)) if dec else None

    info = parse_rounds(text)
    rec["acceptance_source"] = "summary"
    rec["offered"] = rec["accepted"] = rec["pos_offered"] = rec["pos_accepted"] = None
    rec["check_batches"] = None
    rec["replay_rejections"] = None
    calls = None
    for calls in CALLS_RE.finditer(text):
        pass
    rec["rounds"] = int(calls.group(1)) if calls else None
    if info:
        drafted, accept = info.pop("summary_drafted"), info.pop("summary_accepted")
        if info.pop("unfinished") or (drafted, accept) != (rec["n_drafted"], rec["n_accept"]):
            raise LogError("%s: the round lines do not add up to the summary (lines %d/%d, summary %d/%d); "
                           "the log is cut or torn" % (path.name, accept, drafted, rec["n_accept"], rec["n_drafted"]))
        rec.update(info)
        rec["acceptance_source"] = "rounds"
        rec["accept_rate"] = rec["accepted"] / rec["offered"]
        rec["acc_rate_per_pos"] = [a / o for a, o in zip(rec["pos_accepted"], rec["pos_offered"])]
    elif CHECKPOINT_LINE in text:
        rec["acceptance_source"] = "summary-with-replays"

    rec["tokens_per_round"] = rec["n_predict"] / rec["rounds"] if rec["rounds"] else None
    dur = None
    for dur in DUR_RE.finditer(text):
        pass
    rec["round_ms"] = rec["draft_ms"] = rec["check_ms"] = None
    if rec["rounds"] and rec["decode_ms"] is not None and dur:
        rec["round_ms"] = rec["decode_ms"] / rec["rounds"]
        rec["draft_ms"] = float(dur.group(1)) / rec["rounds"]
        rec["check_ms"] = rec["round_ms"] - rec["draft_ms"]
    rec["prompt"] = parts[-1]
    rec["plain_ms"] = rec["speedup"] = None

    rec["head"] = parts[0]
    rec["p_min"] = parts[2] if has_p_min else "none"
    return rec


def parse_baseline(path: pathlib.Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = None
    for m in BASE_EVAL_RE.finditer(text):
        pass
    if m is None:
        raise LogError("%s: no 'eval time' line (the run did not finish)" % path.name)
    ms, runs = float(m.group(1)), int(m.group(2))
    # a speculative run prints the same line for 1 run and 0.00 ms; that is not a decode measurement
    if runs <= 1 or ms <= 0.0 or re.search(LOG_PREFIX + r"n_drafted\s*= \d+", text, re.M):
        raise LogError("%s: not a no-MTP baseline (eval time covers %d run(s) in %.2f ms; "
                       "pass the llama-completion log)" % (path.name, runs, ms))
    return {"runs": runs, "eval_ms": ms, "tps": runs / (ms / 1000.0)}


def parse_pairs(directory: pathlib.Path) -> tuple[list[dict], list[str]]:
    pairs, errors = [], []
    bases = sorted(p for p in directory.glob("base_*.log") if PAIR_NAME_RE.match(p.name))
    if not bases:
        errors.append("%s: no base_<prompt>_<n>.log files" % directory)
    for base_path in bases:
        name = PAIR_NAME_RE.match(base_path.name)
        mtp_path = directory / ("mtp_%s_%s.log" % (name.group("prompt"), name.group("idx")))
        try:
            if not mtp_path.exists():
                raise LogError("%s: no %s to pair with" % (base_path.name, mtp_path.name))
            base = parse_baseline(base_path)
            mtp = parse_log(mtp_path)
            if mtp["decode_tps"] is None:
                raise LogError("%s: no 'decoded ... speed' line" % mtp_path.name)
        except LogError as e:
            errors.append(str(e))
            continue
        pairs.append({
            "prompt": name.group("prompt"),
            "pair": int(name.group("idx")),
            "base_tps": base["tps"],
            "mtp_tps": mtp["decode_tps"],
            "speedup": mtp["decode_tps"] / base["tps"],
            "n_draft": mtp["n_draft"],
            "accept_rate": mtp["accept_rate"],
            "mean_len": mtp["mean_len"],
        })
    return pairs, errors


def apply_baselines(arms: list[dict], baselines: dict[str, dict]) -> list[dict]:
    """Give each arm its figure against the plain run of its prompt, then one per draft length."""
    groups: dict[tuple, list[dict]] = {}
    for rec in arms:
        base = baselines.get(rec["prompt"])
        if base is None or rec["round_ms"] is None:
            continue
        rec["plain_ms"] = base["eval_ms"] / base["runs"]
        rec["speedup"] = draft_length_speedup(rec["tokens_per_round"], rec["check_ms"], rec["draft_ms"],
                                              rec["plain_ms"])
        groups.setdefault((rec["head"], rec["n_draft"], rec["p_min"]), []).append(rec)
    out = []
    for (head, n_draft, p_min), recs in sorted(groups.items()):
        tokens = sum(r["n_predict"] for r in recs)
        rounds = sum(r["rounds"] for r in recs)
        check_ms = sum(r["check_ms"] * r["rounds"] for r in recs) / rounds
        draft_ms = sum(r["draft_ms"] * r["rounds"] for r in recs) / rounds
        plain_ms = sum(r["plain_ms"] * r["n_predict"] for r in recs) / tokens
        out.append({
            "head": head,
            "n_draft": n_draft,
            "p_min": p_min,
            "prompts": len(recs),
            "tokens_per_round": tokens / rounds,
            "check_ms": check_ms,
            "draft_ms": draft_ms,
            "plain_ms": plain_ms,
            "speedup": draft_length_speedup(tokens / rounds, check_ms, draft_ms, plain_ms),
        })
    return out


def render_rounds(arms: list[dict], lengths: list[dict]) -> str:
    rows = []
    for r in arms:
        if r["acceptance_source"] == "summary-with-replays":
            rows.append("WARNING: %s: the accept%% above counts replayed tokens; rerun with -lv 5" % r["arm"])
        if r["offered"] is None:
            continue
        rows.append("%s: offered %d, accepted %d, by position %s; rounds %d, tokens a round %.2f; "
                    "check batches (tokens:count) %s" %
                    (r["arm"], r["offered"], r["accepted"],
                     " ".join("%d/%d" % p for p in zip(r["pos_accepted"], r["pos_offered"])), r["rounds"],
                     r["tokens_per_round"], " ".join("%s:%d" % kv for kv in r["check_batches"].items())))
        if r["round_ms"] is not None:
            rows.append("%s: ms a round %.1f = draft %.1f + check and the rest %.1f" %
                        (r["arm"], r["round_ms"], r["draft_ms"], r["check_ms"]))
    if lengths:
        rows.append("%-6s %5s %6s %7s %10s %9s %9s %9s %8s" %
                    ("head", "n_max", "p_min", "prompts", "tok/round", "check_ms", "draft_ms", "plain_ms", "speedup"))
        for g in lengths:
            rows.append("%-6s %5d %6s %7d %10.2f %9.1f %9.1f %9.1f %7.2fx" %
                        (g["head"], g["n_draft"], g["p_min"], g["prompts"], g["tokens_per_round"], g["check_ms"],
                         g["draft_ms"], g["plain_ms"], g["speedup"]))
    return "\n".join(rows)


def render_pairs(pairs: list[dict]) -> str:
    rows = ["%-10s %5s %10s %8s %9s %8s %8s" %
            ("prompt", "pair", "base_t/s", "mtp_t/s", "speedup", "accept%", "mean_len")]
    for r in pairs:
        rows.append("%-10s %5d %10.3f %8.3f %8.2fx %8.2f %8.2f" %
                    (r["prompt"], r["pair"], r["base_tps"], r["mtp_tps"], r["speedup"],
                     100.0 * r["accept_rate"], r["mean_len"]))
    return "\n".join(rows)


def aggregate(arms: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for rec in arms:
        groups.setdefault((rec["head"], rec["n_draft"], rec["p_min"]), []).append(rec)
    out = []
    for (head, n_draft, p_min), recs in sorted(groups.items()):
        drafted = sum(r["offered"] if r["offered"] is not None else r["n_drafted"] for r in recs)
        accepted = sum(r["accepted"] if r["accepted"] is not None else r["n_accept"] for r in recs)
        out.append({
            "head": head,
            "n_draft": n_draft,
            "p_min": p_min,
            "arms": len(recs),
            "accept_rate": accepted / drafted,
            "mean_len": sum(r["mean_len"] for r in recs) / len(recs),
        })
    return out


def render(arms: list[dict], groups: list[dict]) -> str:
    rows = ["%-24s %5s %9s %9s %8s %8s %-8s %-22s %9s" %
            ("arm", "n_max", "n_drafted", "n_accept", "accept%", "mean_len", "source", "acc/pos", "decode_ts")]
    for r in arms:
        pos = ",".join("%.2f" % x for x in r["acc_rate_per_pos"]) if r["acc_rate_per_pos"] else "-"
        tps = "%.2f" % r["decode_tps"] if r["decode_tps"] is not None else "-"
        rows.append("%-24s %5d %9d %9d %8.2f %8.2f %-8s %-22s %9s" %
                    (r["arm"], r["n_draft"], r["n_drafted"] if r["offered"] is None else r["offered"],
                     r["n_accept"] if r["accepted"] is None else r["accepted"], 100.0 * r["accept_rate"],
                     r["mean_len"], r["mean_len_source"], pos, tps))
    rows.append("")
    rows.append("%-24s %5s %6s %5s %8s %8s" % ("head", "n_max", "p_min", "arms", "accept%", "mean_len"))
    for g in groups:
        rows.append("%-24s %5d %6s %5d %8.2f %8.2f" %
                    (g["head"], g["n_draft"], g["p_min"], g["arms"], 100.0 * g["accept_rate"], g["mean_len"]))
    return "\n".join(rows)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=pathlib.Path)
    ap.add_argument("--pairs", type=pathlib.Path, metavar="DIR",
                    help="directory of base_<prompt>_<n>.log / mtp_<prompt>_<n>.log pairs")
    ap.add_argument("--json", action="store_true", help="emit {arms, groups, draft_lengths, pairs, errors} as JSON")
    args = ap.parse_args(argv)
    if not args.logs and args.pairs is None:
        ap.error("give arm logs, --pairs DIR, or both")

    arms, errors = [], []
    baselines: dict[str, dict] = {}
    for path in args.logs:
        try:
            if path.stem.startswith("base_"):
                baselines[path.stem.split("_")[1]] = parse_baseline(path)
                continue
            arms.append(parse_log(path))
        except (LogError, OSError) as e:
            errors.append(str(e))
    pairs: list[dict] = []
    if args.pairs is not None:
        pairs, pair_errors = parse_pairs(args.pairs)
        errors += pair_errors

    groups = aggregate(arms) if arms else []
    lengths = apply_baselines(arms, baselines)
    if args.json:
        print(json.dumps({"arms": arms, "groups": groups, "draft_lengths": lengths, "pairs": pairs, "errors": errors}, indent=2))
    else:
        if arms:
            print(render(arms, groups))
            extra = render_rounds(arms, lengths)
            if extra:
                print()
                print(extra)
        if pairs:
            if arms:
                print()
            print(render_pairs(pairs))
        for e in errors:
            print("ERROR: %s" % e)
    if errors:
        if args.json:
            for e in errors:
                print("ERROR: %s" % e, file=sys.stderr)
        # the arms that did parse are still listed above; the run as a whole failed
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Qwen4 decode ledger with the KV room on: device time, gaps and launches per layer class.

    python3 scripts/qwen4-decode-ledger.py --raw raw.json --log profiled.log --manifest plain/manifest.json

Method, inputs and limits: docs/backend/data/qwen4-decode-ledger.md. All times are means per decode step.
"""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict

GDN, QSA, HYBRID, REST, NO_NODE = "resident GDN", "resident QSA", "hybrid", "rest", "no node context"
CLASSES = (GDN, QSA, HYBRID, REST, NO_NODE)
# Kernel families the fused kernels keep as inner loops; every other timed launch is a "small op".
HEAVY_PREFIXES = ("mulmat.", "moe.", "mxfp4.", "fattn", "gdn.")
GDN_MARKS, QSA_MARKS = ("linear_attn", "beta_alpha"), ("indexer", "Kcur")
EXPERT = re.compile(r"\[SYCL-Q4R-PLAN\] expert layer=(\d+) role=(\w+) index=(\d+) resident=([01])")


class LedgerError(Exception):
    pass


def union(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def layer_of(tensor):
    found = re.findall(r"(?:-|blk\.|_l)(\d+)(?=$|[\s).])", tensor)
    return int(found[-1]) if found else None


def read_placement(log, n_layers):
    """Which layers have every expert triplet on the card."""
    seen = {}
    for layer, role, index, resident in EXPERT.findall(log):
        key = (int(layer), role, int(index))
        if seen.setdefault(key, resident) != resident:
            raise LedgerError(f"load log gives two answers for expert {key}")
    counts = Counter(k[0] for k in seen if k[0] < n_layers)
    if len(counts) != n_layers or len(set(counts.values())) != 1:
        raise LedgerError(f"load log is torn or incomplete: {len(counts)} of {n_layers} layers, "
                          f"expert lines per layer {sorted(set(counts.values()))}")
    return {layer: all(v == "1" for k, v in seen.items() if k[0] == layer) for layer in counts}


def decode_steps(events, n_steps):
    """The last n_steps graph computes, each with its node-labelled records."""
    computes = defaultdict(list)
    for e in events:
        if "node_tensor" in e:
            computes[e["node_step"]].append(e)
    if not computes or set(computes) == {-1}:
        raise LedgerError("no step counter in the capture: run the profiled arm with GGML_SYCL_TIMELINE=summary")
    ids = sorted(computes)[-n_steps:]
    if len(ids) < n_steps or ids[-1] - ids[0] != n_steps - 1:
        raise LedgerError(f"missing step: wanted {n_steps} consecutive graph computes, got {len(ids)} "
                          f"from {ids[0]} to {ids[-1]}")
    sizes = Counter(e["node_count"] for i in ids for e in computes[i])
    if len(sizes) != 1:
        raise LedgerError(f"missing step: the last {n_steps} graph computes are not one decode graph "
                          f"(node counts {sorted(sizes)})")
    return ids, computes


def classify(ids, computes, resident, n_layers):
    marks = defaultdict(set)
    for i in ids:
        present = set()
        for e in computes[i]:
            layer = layer_of(e["node_tensor"])
            if layer is None or layer >= n_layers:
                continue
            present.add(layer)
            marks[layer].update(kind for kind, words in ((GDN, GDN_MARKS), (QSA, QSA_MARKS))
                                if any(w in e["node_tensor"] for w in words))
        absent = sorted(set(range(n_layers)) - present)
        if absent:
            raise LedgerError(f"step {i} has no launch for layer {absent}")
    unclear = sorted(layer for layer in range(n_layers) if len(marks[layer]) != 1)
    if unclear:
        raise LedgerError(f"cannot tell recurrent from sparse attention for layer {unclear}")
    kinds = {layer: next(iter(marks[layer])) for layer in range(n_layers)}
    return kinds, {layer: kinds[layer] if resident[layer] else HYBRID for layer in range(n_layers)}


def step_records(ids, computes, events):
    """Per step, (class-less) records: the labelled ones plus the unlabelled ones submitted inside the step."""
    loose = sorted((e for e in events if "node_tensor" not in e), key=lambda e: e["host_submit_begin_us"])
    # a record taken from a returned event has no submit time (0) and must not open the window at zero
    starts = [min(e["host_submit_begin_us"] for e in computes[i] if e["host_submit_begin_us"]) for i in ids]
    ends = starts[1:] + [max(e["host_submit_end_us"] for e in computes[ids[-1]]) + 1]
    for i, lo, hi in zip(ids, starts, ends):
        yield computes[i] + [e for e in loose if lo <= e["host_submit_begin_us"] < hi]


def between(records, position, known):
    """{id(record): layer} of the records whose nearest known neighbours on both sides are of one layer."""
    found, layer, waiting = {}, None, []
    for e in sorted(records, key=position):
        at = known(e)
        if at is None:
            waiting.append(e)
            continue
        if at == layer:
            found.update((id(w), layer) for w in waiting)
        layer, waiting = at, []
    return found


def layers_of(records):
    """{id(record): layer} for one step. A name gives the layer. A launch with none in its name belongs to a layer when
    the nearest named launches before and after it, in graph order, are both of that layer; a launch with no node does
    by submit order. At the border of two layers it belongs to neither."""
    nodes = [e for e in records if "node_tensor" in e]
    layers = {id(e): layer for e in nodes if (layer := layer_of(e["node_tensor"])) is not None}
    if all("node_idx" in e for e in nodes):
        named = [layers[id(e)] for e in sorted(nodes, key=lambda e: e["node_idx"]) if id(e) in layers]
        if named != sorted(named):
            raise LedgerError("the layers interleave in the graph: a launch's neighbours do not tell its layer")
        layers.update(between(nodes, lambda e: e["node_idx"], lambda e: layers.get(id(e))))
        # -1: a node of no layer, which is a neighbour too
        beside = {id(e): layers.get(id(e), -1) for e in nodes}
        submitted = [e for e in records if e["host_submit_begin_us"]]
        found = between(submitted, lambda e: e["host_submit_begin_us"], lambda e: beside.get(id(e)))
        layers.update((k, v) for k, v in found.items() if v != -1)
    return layers


def build_ledger(events, log, elapsed_us, n_layers=40):
    steps_us = [b - a for a, b in zip(elapsed_us, elapsed_us[1:])]
    if not steps_us:
        raise LedgerError("the plain manifest has no decode step")
    n = len(steps_us)
    resident = read_placement(log, n_layers)
    ids, computes = decode_steps(events, n)
    kinds, layer_class = classify(ids, computes, resident, n_layers)

    sums = {c: Counter() for c in CLASSES}
    kernels = {c: defaultdict(Counter) for c in CLASSES}
    busy_all = overlap = 0.0
    for records in step_records(ids, computes, events):
        spans, heavy, timed = defaultdict(list), defaultdict(list), []
        layers = layers_of(records)
        for e in records:
            status, start, end = e["timestamp_status"], e["device_start_ns"], e["device_end_ns"]
            if status == "host_span_only" and end == start:
                continue  # a route marker, not a launch
            cls = layer_class.get(layers.get(id(e)), REST if "node_tensor" in e else NO_NODE)
            row = sums[cls]
            row["launches"] += 1
            row["host_submit_us"] += e["host_submit_end_us"] - e["host_submit_begin_us"]
            kernels[cls][e["name"]]["launches"] += 1
            if status != "ok" or end <= start:
                row["untimed"] += 1
                continue
            span = (start / 1000.0, end / 1000.0)
            kernels[cls][e["name"]]["busy_us"] += span[1] - span[0]
            spans[cls].append(span)
            timed.append((span, cls))
            if e["name"].startswith(HEAVY_PREFIXES):
                heavy[cls].append(span)
        reached = None
        for (start, end), cls in sorted(timed):
            if reached is not None and start > reached:
                sums[cls]["gap_us"] += start - reached
            reached = end if reached is None else max(reached, end)
        for cls, s in spans.items():
            sums[cls]["busy_us"] += union(s)
            sums[cls]["small_us"] += union(s) - union(heavy[cls])
        step_busy = union(span for span, _ in timed)
        busy_all += step_busy
        overlap += sum(union(s) for s in spans.values()) - step_busy

    fields = ("busy_us", "small_us", "gap_us", "launches", "untimed", "host_submit_us")
    out = {
        "steps": n,
        "step_us": statistics.fmean(steps_us),
        "step_median_us": statistics.median(steps_us),
        "layer_kind": kinds,
        "layer_class": layer_class,
        "classes": {c: {f: sums[c][f] / n for f in fields} for c in CLASSES},
        "kernels": {c: {k: {f: v[f] / n for f in ("busy_us", "launches")} for k, v in kernels[c].items()}
                    for c in CLASSES},
        "busy_us": busy_all / n,
        "cross_class_overlap_us": overlap / n,
    }
    out["unexplained_us"] = out["step_us"] - out["busy_us"]
    out["decision_2_3"] = fusion_decision(out)
    return out


def fusion_decision(out):
    """Packages 2 and 3: gaps plus small-op time in resident layers at least 10% of the step, as a bracket."""
    small = sum(out["classes"][c]["small_us"] for c in (GDN, QSA))
    gaps = sum(out["classes"][c]["gap_us"] for c in (GDN, QSA))
    # Gaps of the unreplayed capture cannot exceed the time the real step spends outside timed kernels.
    upper = small + min(gaps, max(0.0, out["unexplained_us"]))
    need = 0.10 * out["step_us"]
    verdict = "GO" if small >= need else "NO-GO" if upper < need else "NOT DECIDED"
    return {"lower_us": small, "upper_us": upper, "need_us": need, "verdict": verdict}


def attention_decision(per_layer_us, qsa_layers, step_us):
    share = per_layer_us * qsa_layers / step_us
    verdict = "BUILD FOR SPEED" if share >= 0.05 else "BUILD ONLY AS THE KERNEL 5 AND 10 NEED"
    return {"share": share, "verdict": verdict}


def render(out, attn_us=None):
    step = out["step_us"]
    kinds, classes = out["layer_kind"], out["layer_class"]
    lines = [f"Steps {out['steps']}; plain step mean {step:.1f} us, median {out['step_median_us']:.1f} us.",
             f"Timed device busy {out['busy_us']:.1f} us ({100 * out['busy_us'] / step:.1f}% of the plain step); "
             f"not explained {out['unexplained_us']:.1f} us.",
             f"Busy counted under two classes at once: {out['cross_class_overlap_us']:.1f} us.", "",
             "| Class | Layers | Busy us | Small-op us | Gap us | Launches | Untimed | Host submit us |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in CLASSES:
        row = out["classes"][name]
        layers = ",".join(str(layer) for layer, c in sorted(classes.items()) if c == name) or "-"
        lines.append(f"| {name} | {layers} | {row['busy_us']:.1f} | {row['small_us']:.1f} | {row['gap_us']:.1f} | "
                     f"{row['launches']:.1f} | {row['untimed']:.1f} | {row['host_submit_us']:.1f} |")
    lines += ["", "| Class | Kernel | Launches | Device us (summed, not a union) |", "| --- | --- | ---: | ---: |"]
    for name in CLASSES:
        top = sorted(out["kernels"][name].items(), key=lambda kv: (-kv[1]["busy_us"], -kv[1]["launches"]))
        lines += [f"| {name} | {k} | {v['launches']:.1f} | {v['busy_us']:.1f} |" for k, v in top]
    d = out["decision_2_3"]
    lines += ["", f"Resident gaps plus small ops: {d['lower_us']:.1f} to {d['upper_us']:.1f} us; "
                  f"10% of the step is {d['need_us']:.1f} us.",
              f"Decision, packages 2 and 3: {d['verdict']}"]
    qsa_layers = sum(1 for k in kinds.values() if k == QSA)
    if attn_us is None:
        lines.append("Decision, package 4: not measured (no --attn-us)")
    else:
        a = attention_decision(attn_us, qsa_layers, step)
        lines.append(f"Decision, package 4: {a['verdict']} ({qsa_layers} layers x {attn_us:.1f} us = "
                     f"{100 * a['share']:.1f}% of the step)")
    return "\n".join(lines) + "\n"


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True, help="kernel profiler JSON with raw_events (profiled arm)")
    ap.add_argument("--log", required=True, help="load log with the [SYCL-Q4R-PLAN] expert lines (profiled arm)")
    ap.add_argument("--manifest", required=True, help="test-fixed-prefix manifest.json of the plain arm")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--attn-us", type=float, help="attention device us per layer at the room's cell count")
    args = ap.parse_args(argv)
    with open(args.raw, errors="replace") as f:
        events = json.load(f)["raw_events"]
    with open(args.log, errors="replace") as f:
        log = f.read()
    with open(args.manifest) as f:
        elapsed = json.load(f)["elapsed_us"]
    return render(build_ledger(events, log, elapsed, args.layers), args.attn_us)


if __name__ == "__main__":
    try:
        print(run(), end="")
    except LedgerError as error:
        raise SystemExit(f"qwen4-decode-ledger: {error}")

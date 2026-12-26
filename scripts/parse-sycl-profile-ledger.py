#!/usr/bin/env python3
"""Reconcile SYCL timeline and named-kernel profile totals into a wall ledger."""

from __future__ import annotations

import argparse
import heapq
import importlib.machinery
import importlib.util
import json
import math
import pathlib
import re
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from typing import Any, NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_module(name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
        raise RuntimeError(f"cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve postponed annotations through the module registry
    spec.loader.exec_module(module)
    return module


timeline_parser = load_module("parse_sycl_timeline", ROOT / "scripts" / "parse-sycl-timeline.py")
kernel_parser = load_module("parse_sycl_kernel_profile", ROOT / "scripts" / "parse-sycl-kernel-profile.py")


def parse_ratio(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid coverage ratio threshold: {raw}") from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise argparse.ArgumentTypeError("--coverage-ratio-threshold must be between 0 and 1")
    return value


def unsigned(raw: Any, field: str) -> int:
    # Producer counters are uint64_t, decimal strings in CSV and integers in JSON.
    if isinstance(raw, str) and raw.isascii() and raw.isdecimal():
        raw = int(raw)
    if type(raw) is not int or not 0 <= raw < 2**64:
        raise ValueError(f"invalid {field}: {raw!r}")
    return raw


def sample_key(name: Any, device: Any) -> tuple[str, str]:
    if not isinstance(name, str) or not name or type(device) not in (str, int) or device == "":
        raise ValueError("missing kernel name or device")
    # The CSV writer replaces commas and line breaks with semicolons.
    return name.translate(str.maketrans(",\r\n", ";;;")), str(device)


def kernel_samples(rows: list[dict[str, Any]]) -> tuple[Counter[tuple[str, str]], int, int, int]:
    counts: Counter[tuple[str, str]] = Counter()
    total_ns = failed = host = 0
    for row in rows:
        key = sample_key(row.get("name"), row.get("device"))
        count = unsigned(row.get("count"), "count")
        duration = unsigned(row.get("total_ns"), "total_ns")
        failed += unsigned(row.get("failed_timestamps"), "failed_timestamps")
        if not count and duration:
            raise ValueError(f"duration without samples for {key}")
        if row.get("queue_kind") == "host":
            host += count
        else:
            counts[key] += count
            total_ns += duration
    return counts, total_ns, failed, host


def timeline_samples(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter[tuple[str, str]], int]:
    # Keep host wall/submit spans for gap analysis, but never sum synthetic host spans as device time.
    filtered = []
    counts: Counter[tuple[str, str]] = Counter()
    seen: set[str] = set()
    total_ns = 0
    for event in events:
        if event.get("ph") == "X" and timeline_parser.is_sycl_event_category(str(event.get("cat", ""))):
            fields = timeline_parser.metadata_arg_fields(event)
            fields.update(event.get("args", {}))
            if fields.get("timestamp_status") == "host_span_only" or fields.get("queue_kind") == "host":
                continue
            event_id = timeline_parser.metric_identifier(fields.get("event_id"))
            if event_id is None or event_id in seen:
                raise ValueError(f"missing or duplicate timeline event ID {event_id}")
            seen.add(event_id)
            start = unsigned(fields.get("device_start_ns"), "device_start_ns")
            end = unsigned(fields.get("device_end_ns"), "device_end_ns")
            if end <= start or fields.get("timestamp_status", "ok") not in ("ok", "submit_unavailable"):
                raise ValueError(f"invalid device timestamps for event {event_id}")
            counts[sample_key(event.get("name"), fields.get("device"))] += 1
            total_ns += end - start
        filtered.append(event)
    return filtered, counts, total_ns


def union_duration(intervals: list[tuple[int, int]]) -> int:
    total = last = 0
    for begin, end in sorted(intervals):
        total += max(0, end - max(last, begin))
        last = max(last, end)
    return total


ACT = "moe.pp.stage.act"
DEQUANT = "moe.pp.dequant.q8_0"
GEMM = "moe.pp.gemm.execute"
SCATTER = "moe.pp.stage.scatter"
PROJECTION_EVENTS = (ACT, DEQUANT, GEMM, SCATTER)
SOA_BATCH = "phase=expert_dequant_f16;batched=1;layout=soa;resident=1"


class Gate(NamedTuple):
    layer: int
    begin_ns: int
    end_ns: int


def gate_refreshes(path: pathlib.Path, device: str, begin_us: int, end_us: int) -> list[Gate]:
    # A1 records steady-clock ns. Only the gate refresh is a boundary, never
    # up/down cache hits or another device's copy.
    gates = []
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            _, tag, payload = line.partition("[Q4R-IDS]")
            if not tag:
                continue
            fields = dict(re.findall(r"(\w+)=(\S+)", payload))
            if fields.get("mode") != "refresh" or fields.get("owner") != f"SYCL{device}":
                continue
            consumer = re.fullmatch(r"blk\.([0-9]+)\.ffn_gate_exps\.weight", fields.get("consumer", ""))
            if not consumer or fields.get("layer") != consumer[1]:
                continue
            try:
                begin = unsigned(fields.get("begin_ns"), "begin_ns")
                end = unsigned(fields.get("end_ns"), "end_ns")
            except ValueError:
                return []  # No safe placement for a gate with an unknown host timestamp.
            if end <= begin:
                return []
            if begin_us * 1000 <= begin and end <= end_us * 1000:
                gates.append(Gate(int(consumer[1]), begin, end))
    return sorted(gates, key=lambda g: g.begin_ns)


def device_interval(event: dict[str, Any]) -> tuple[int, int] | None:
    # Raw profile start/end are SYCL event stamps; submit is independently optional.
    left, right = event.get("device_start_ns"), event.get("device_end_ns")
    if (event.get("queue_kind") != "compute" or event.get("graph_recorded") != 0
            or event.get("timestamp_status") not in ("ok", "submit_unavailable")
            or event.get("device_clock", "sycl_event_profiling_ns") != "sycl_event_profiling_ns"
            or type(left) is not int or type(right) is not int or not 0 < left < right < 2**64
            or right - left != event.get("duration_ns")):
        return None
    return left, right


def soa_window(gate: Gate, events: list[dict[str, Any]], following: Gate | None) -> dict[str, Any]:
    layer, start = gate.layer, gate.end_ns
    stamps = [device_interval(e) for e in events]
    row: dict[str, Any] = {
        "layer": layer, "start_ns": start, "status": "unknown", "wall_ns": None,
        "dequant_union_ns": None, "gemm_service_ns": None, "device_union_ns": None, "unattributed_ns": None,
        "failed_stamps": stamps.count(None), "events": len(events),
        "gemm_completions": sum(e["name"] == GEMM and s is not None for e, s in zip(events, stamps)),
    }
    if following is None or following.layer != layer + 1:
        return row
    end, refresh = following.end_ns, following.begin_ns
    spans = [(e["host_submit_begin_us"] * 1000, e["host_submit_end_us"] * 1000) for e in events]
    if refresh < start or any(a < start or b > refresh for a, b in spans):
        return row
    host = union_duration(spans + [(refresh, end)])
    row.update(end_ns=end, wall_ns=end - start, next_refresh_ns=end - refresh,
               host_union_ns=host, host_residual_ns=end - start - host)

    # The oneDNN execute event may time only a completion barrier. Require its
    # completion before scatter but never charge its duration as GEMM service.
    if row["failed_stamps"] or any(e.get("node_op") != "MUL_MAT_ID" for e in events):
        return row
    intervals = [s for s in stamps if s is not None]
    if max(b for _, b in intervals) - min(a for a, _ in intervals) > end - start:
        return row
    service, dequants = [], []
    groups = groupby(zip(events, intervals), key=lambda pair: pair[0].get("node_tensor"))
    roles = []
    for tensor, pairs in groups:
        roles.append(tensor)
        group = list(pairs)
        names = [e["name"] for e, _ in group]
        if (names[0] != ACT or names[-1] != SCATTER or names.count(ACT) != 1 or names.count(SCATTER) != 1
                or len(names) < 4 or names[1] != DEQUANT or names[-2] != GEMM):
            return row
        scatter = group[-1][1][0]
        # Every GEMM reads both the activation and its dequantized weights.
        inputs_ready = group[0][1][1]
        for event, interval in group:
            if event["name"] != SCATTER and interval[1] > scatter:
                return row
            if event["name"] == GEMM:
                if (event.get("metadata") not in ("variant=cached", "variant=fallback_create")
                        or interval[1] < inputs_ready):
                    return row
                continue
            if event["name"] == DEQUANT:
                if event.get("metadata") != SOA_BATCH:
                    return row
                inputs_ready = max(inputs_ready, interval[1])
                dequants.append(interval)
            service.append(interval)
    if roles != [f"ffn_moe_{role}-{layer}" for role in ("gate", "up", "down")]:
        return row
    known = union_duration(service)
    # Independent duration budgets, not a clock alignment. The remainder
    # includes uninstrumented work (including GEMMs), not necessarily idle.
    row.update(status="complete", device_union_ns=known, dequant_union_ns=union_duration(dequants),
               unattributed_ns=end - start - known)
    return row


def resident_soa_ledger(events: list[dict[str, Any]], gates: list[Gate], unplaced: int) -> dict[str, Any]:
    # Raw flush order need not be submission order. node_step may be -1 with
    # timeline off; bracket each occurrence, never group by layer alone.
    events.sort(key=lambda e: (e["host_submit_begin_us"], e["event_id"]))
    batches = sum(e["name"] == DEQUANT and e.get("metadata") == SOA_BATCH for e in events)
    other = sum(e["name"] == DEQUANT for e in events) - batches
    # No safe way to match an unanchored completion to a particular invocation.
    if unplaced:
        gates = []
    windows = []
    covered = 0
    cursor = 0
    for i, gate in enumerate(gates):
        following = gates[i + 1] if i + 1 < len(gates) else None
        # Submit stamps are truncated to microseconds, so ties at a gate
        # boundary must also pass the precise ns containment check above.
        while cursor < len(events) and events[cursor]["host_submit_begin_us"] < gate.end_ns // 1000:
            cursor += 1
        first = cursor
        while cursor < len(events) and (not following or
                                        events[cursor]["host_submit_begin_us"] < following.end_ns // 1000):
            cursor += 1
        group = events[first:cursor]
        qualified = sum(e["name"] == DEQUANT and e.get("metadata") == SOA_BATCH for e in group)
        if qualified:
            window = soa_window(gate, group, following)
            windows.append(window)
            if window["status"] == "complete":
                covered += qualified
    return {"coverage_status": "complete" if covered and covered == batches else "unknown",
            "batched_dequants": batches, "other_q8_dequants": other, "covered_dequants": covered,
            "unplaced_projection_events": unplaced,
            "complete_windows": sum(w["status"] == "complete" for w in windows), "windows": windows}


def prompt_ledger(manifest: dict[str, Any], profile: dict[str, Any],
                  ids_log: pathlib.Path | None = None) -> dict[str, Any]:
    # Select by host submission, then union *separately* on the host and single device clocks.
    # Never infer idle time from missing events, or label the sum of overlapping spans as wall.
    begin = unsigned(manifest.get("prefill_steady_us"), "prefill_steady_us")
    elapsed = manifest.get("elapsed_us")
    events = profile.get("raw_events")
    if not begin or not isinstance(elapsed, list) or not elapsed or not isinstance(events, list):
        raise ValueError("expected timed fixed-prefix manifest and raw kernel events")
    end = begin + unsigned(elapsed[0], "elapsed_us[0]")
    # Aggregate rows span the entire file, including warmup and decode. Reconcile before filtering.
    expected: Counter[tuple[str, str]] = Counter()
    missing: Counter[tuple[str, str]] = Counter()
    for row in profile.get("kernels", []):
        key = sample_key(row.get("name"), row.get("device"))
        expected[key] += unsigned(row.get("count"), "count")
        missing[key] += unsigned(row.get("failed_timestamps"), "failed")
    ids: set[int] = set()
    devices: set[str] = set()
    labels: dict[str, Counter[str]] = {}
    submissions, hosts, kernels = [], [], []
    projections = []
    unanchored = crossed = failed = unplaced = 0
    for event in events:
        eid = unsigned(event.get("event_id"), "event_id")
        if eid in ids:
            raise ValueError(f"duplicate raw event {eid}")
        ids.add(eid)
        name, device = sample_key(event.get("name"), event.get("device"))
        if event.get("timestamp_status") in ("ok", "submit_unavailable", "host_span_only"):
            expected[name, device] -= 1
        else:
            missing[name, device] -= 1
        start = unsigned(event.get("host_submit_begin_us"), "host_submit_begin_us")
        stop = unsigned(event.get("host_submit_end_us"), "host_submit_end_us")
        if stop < start:
            raise ValueError(f"reversed host interval for {eid}")
        if not start:
            unplaced += name in PROJECTION_EVENTS
            unanchored += 1
            continue
        if stop <= begin and start < begin or start >= end:
            continue
        if start < begin or stop > end:
            unplaced += name in PROJECTION_EVENTS
            crossed += 1
            continue
        devices.add(device)
        if ids_log is not None:
            if name in PROJECTION_EVENTS:
                projections.append({**event, "event_id": eid, "host_submit_begin_us": start, "host_submit_end_us": stop})
            continue
        stats = labels.setdefault(name, Counter(count=0, device_ns=0, host_us=0, submit_us=0, failed=0))
        stats["count"] += 1
        status = event.get("timestamp_status")
        if (event.get("queue_kind") == "host") != (status == "host_span_only"):
            raise ValueError(f"inconsistent host span for {eid}")
        if status == "host_span_only":
            hosts.append((start, stop))
            stats["host_us"] += stop - start
            continue
        submissions.append((start, stop))
        stats["submit_us"] += stop - start
        left = unsigned(event.get("device_start_ns"), "device_start_ns")
        right = unsigned(event.get("device_end_ns"), "device_end_ns")
        if status not in ("ok", "submit_unavailable") or right <= left:
            failed += 1
            stats["failed"] += 1
            continue
        if right - left != unsigned(event.get("duration_ns"), "duration_ns"):
            raise ValueError(f"inconsistent duration for {eid}")
        kernels.append((left, right))
        stats["device_ns"] += right - left
    if any(expected.values()) or any(missing.values()):
        raise ValueError("raw event counts disagree with kernel aggregates")
    if len(devices) != 1 or (ids_log is None and not kernels):
        raise ValueError("expected prompt events on one device; check the manifest/profile pairing")
    if ids_log is not None:
        gates = gate_refreshes(ids_log, next(iter(devices)), begin, end)
        return resident_soa_ledger(projections, gates, unplaced)
    return {"wall_us": end - begin, "submit_union_us": union_duration(submissions),
            "host_union_us": union_duration(hosts), "device_union_ns": union_duration(kernels),
            "failed": failed, "unanchored_file_events": unanchored, "boundary_events": crossed,
            "device_samples": len(kernels), "labels": labels}


Span = tuple[int, int]
COPY_PATHS = ("sycl.memcpy.mem_ops", "sycl.memcpy.cross_device")


def clipped_union(spans: list[Span], start: int, end: int) -> int:
    # Input is sorted and disjoint. At most one interval starts before this window and overlaps it.
    i = max(0, bisect_left(spans, (start, 0)) - 1)
    j = bisect_left(spans, (end, 0))
    return sum(max(0, min(b, end) - max(a, start)) for a, b in spans[i:j])


def merged_spans(spans: list[Span]) -> list[Span]:
    result: list[Span] = []
    for a, b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1] = result[-1][0], max(b, result[-1][1])
        else:
            result.append((a, b))
    return result


def transfer_windows(graphs: list[dict[str, Any]], boundaries: list[int], hosts: list[Span],
                     waits: list[Span]) -> list[dict[str, Any]]:
    # A chain submit isn't a refresh completion. Its worker stamp joins multiple
    # inputs and bounds readiness only, not the end of the CPU job or scatter.
    windows = []
    step = 0
    for g, graph in enumerate(graphs):
        if graph["phase"] == "decode":
            step += 1
        requests = sorted((r for s in graph["splits"] for r in s["requests"]), key=lambda r: r["begin_ns"])
        layers = [list(group) for _, group in groupby(requests, key=lambda r: r["layer"])]
        for index, layer in enumerate(layers):
            gate = layer[0]
            if gate["layer"] != index or not re.search(r"\.ffn_gate_exps(?:\.weight)?$", gate["consumer"]):
                raise ValueError("ambiguous gate order")
            start = gate["end_ns"]
            following = layers[index + 1][0] if index + 1 < len(layers) else None
            end = following["end_ns"] if following else boundaries[step + 1]
            ready = max(r["ready_upper_ns"] for r in layer)
            final = g + 1 == len(graphs) or graphs[g + 1]["phase"] == "decode"
            bounded = (gate["mode"] == "refresh" and start < end and ready <= end and
                       (following["mode"] == "refresh" if following else final and graph["output"]))
            windows.append({"generation": graph["generation"], "phase": graph["phase"], "ubatch": graph["ubatch"],
                            "layer": index, "start_ns": start, "end_ns": end, "ready_upper_ns": ready,
                            "endpoint": "next_gate" if following else "logits",
                            "status": "host_bound" if bounded else "unknown", "device_ns": None,
                            "wall_ns": end - start if bounded else None,
                            "host_span_union_ns": clipped_union(hosts, start, end) if bounded else None,
                            "host_wait_union_ns": clipped_union(waits, start, end) if bounded else None})
    return windows


def check_copy_population(legs: list[Span], submissions: list[Span]) -> None:
    # Each leg precedes its submission, which must fit inside the owning request.
    # Host submit stamps are truncated to us. Match earliest deadlines first; a
    # feasible assignment is a coverage check, NOT proof of individual identity.
    if len(legs) != len(submissions):
        raise ValueError("copy count mismatch")
    legs.sort()
    deadlines: list[int] = []
    i = 0
    for begin, end in sorted(submissions):
        while i < len(legs) and legs[i][0] < begin + 1000:
            heapq.heappush(deadlines, legs[i][1])
            i += 1
        if not deadlines or end > heapq.heappop(deadlines):
            raise ValueError("copy submission outside leg or consumer bounds")


def graph_safe_labels(events: list[dict[str, Any]]) -> dict[str, int]:
    """Reconcile the graph-safe helper's second label on a returned mem_ops event, before windowing."""
    # Outside recording common.hpp labels the same event twice. During recording it labels a
    # parallel_for, not a submitted DMA. Neither label has a host anchor or can price a replay.
    wrappers: Counter[tuple[Any, ...]] = Counter()
    physical: Counter[tuple[Any, ...]] = Counter()
    recordings = 0
    for event in events:
        if event["name"] not in ("sycl.memcpy.graph_safe", "sycl.memcpy.mem_ops"):
            continue
        wrapper = event["name"] == "sycl.memcpy.graph_safe"
        begin = unsigned(event["host_submit_begin_us"], "begin")
        if wrapper and begin:
            continue  # Anchored private copies remain unmatched in the main ledger.
        if not wrapper and (not begin or event["timestamp_status"] != "ok" or not event.get("device_submit_ns") or
                            event["queue_kind"] != "copy" or "node_idx" not in event):
            continue
        if (event.get("category") != "memory" or unsigned(event["device"], "device") != 0 or
                unsigned(event.get("graph_recorded"), "graph_recorded") != 0 or not unsigned(event["bytes"], "bytes") or
                event.get("device_clock", "sycl_event_profiling_ns") != "sycl_event_profiling_ns" or
                event.get("host_clock", "steady") != "steady" or
                (wrapper and (unsigned(event["host_submit_end_us"], "end") or event["queue_kind"] != "compute"))):
            raise ValueError("invalid graph-safe label or counterpart")
        stamps = tuple(unsigned(event.get(k), k) for k in
                       ("device_submit_ns", "device_start_ns", "device_end_ns", "duration_ns"))
        if wrapper and event.get("metadata") == "graph_recording=1":
            if event["timestamp_status"] != "query_failed" or any(stamps):
                raise ValueError("unexpected graph recording timestamps")
            recordings += 1
            continue
        submit, start, stop, duration = stamps
        if wrapper and (event.get("metadata") != "graph_recording=0" or event["timestamp_status"] != "ok" or
                        not 0 < submit <= start < stop or stop - start != duration):
            raise ValueError("invalid graph-safe wrapper")
        node = tuple(event.get(k) for k in ("node_step", "node_idx", "node_count", "node_op", "node_tensor"))
        if not all(type(v) is int for v in node[:3]) or not all(isinstance(v, str) for v in node[3:]):
            raise ValueError("missing graph-safe node identity")
        key = (event["device"], event["bytes"], stamps, node)
        (wrappers if wrapper else physical)[key] += 1
    if any(count != 1 or physical[key] != 1 for key, count in wrappers.items()):
        raise ValueError("missing or ambiguous graph-safe copy counterpart")
    return {"verified_wrappers": len(wrappers), "unplaced_recordings": recordings}


def transfer_coverage(manifest: dict[str, Any], profile: dict[str, Any], log: pathlib.Path,
                      placement: str) -> dict[str, Any]:
    # Reuse the aggregate/raw identity checks and A1's actual site reconciliation, not a caller's summary.
    prompt_ledger(manifest, profile)
    scheduler = load_module("parse_sycl_sched_census", ROOT / "scripts" / "parse-sycl-sched-census.py")
    with log.open() as stream:
        ledger = scheduler.transfer_ledger(stream, manifest, placement)
    start = manifest["prefill_steady_us"] * 1000
    boundaries = [start, *(start + t * 1000 for t in manifest["elapsed_us"])]
    end = boundaries[-1]
    logical: Counter[str] = Counter()
    physical: Counter[str] = Counter(ledger["outside_submitter_bytes"])
    consumers = []
    deadlines = {}
    waits = [(w["begin_ns"], w["end_ns"]) for w in ledger["outside_split_waits"]]
    for graph in ledger["graphs"]:
        for split in graph["splits"]:
            waits.extend((w["begin_ns"], w["end_ns"]) for w in split["waits"])
            owners = {("id", r["id"]): r for r in split["requests"]}
            owners.update({("input_index", e["index"]): e for e in split["edges"]})
            for leg in split["legs"]:
                physical[leg["dir"]] += leg["bytes"]
                key = (leg["thread"], leg["ns"], leg["site"], leg["path"], leg["dir"], leg["bytes"])
                if key in deadlines:
                    raise ValueError("duplicate copy leg")
                owner = owners.get(("id", leg.get("id"))) or owners.get(("input_index", leg.get("input_index")))
                deadlines[key] = (owner or split)["end_ns"]
            for r in split["edges"] + split["requests"]:
                host_request = "id" in r and r["mode"] != "device"
                src, dst = r["owner"], "CPU" if host_request else split["backend"]
                if src not in ("CPU", "SYCL0") or dst not in ("CPU", "SYCL0"):
                    raise ValueError("unknown transfer backend")
                direction = ("H" if src == "CPU" else "D") + "2" + ("H" if dst == "CPU" else "D")
                logical[direction] += r["bytes"]
                consumers.append({"generation": graph["generation"], "phase": graph["phase"], "ubatch": graph["ubatch"],
                                  "split": split["split"], "producer": r.get("producer"), "layer": r.get("layer"),
                                  "request": r.get("id"), "tensor": r["tensor"], "consumer": r["consumer"],
                                  "owner": src, "mode": r["mode"], "direction": direction, "logical_bytes": r["bytes"],
                                  "physical_bytes": r["physical"], "device_ns": None})

    # Raw memcpy labels carry path and size, NOT the submitting thread, direction or caller site.
    # Check the full capture multiset, including off-thread legs. Only a population-level union
    # is defensible: neither flush order nor a nearby timestamp proves per-consumer service.
    legs: dict[tuple[str, int], list[Span]] = defaultdict(list)
    with log.open() as stream:
        for leg in scheduler.trace_rows(stream)["Q4R-LEG"]:
            if start <= leg["ns"] < end and leg["dir"] != "H2H":
                key = (leg["thread"], leg["ns"], leg["site"], leg["path"], leg["dir"], leg["bytes"])
                legs[leg["path"], leg["bytes"]].append((leg["ns"], deadlines.get(key, end)))
    copies: dict[tuple[str, int], list[Span]] = defaultdict(list)
    hosts: list[Span] = []
    submissions: list[Span] = []
    device: list[Span] = []
    dma: list[Span] = []
    failed = failed_copies = unanchored = unmatched_bytes = 0
    unmatched: Counter[str] = Counter()
    graph_labels = graph_safe_labels(profile["raw_events"])
    for event in profile["raw_events"]:
        name = event["name"]
        other_copy = (name not in COPY_PATHS and name != "sycl.memcpy.mem_fill" and
                      (name.startswith("sycl.memcpy.") or event["queue_kind"] == "copy"))
        a, b = (unsigned(event[f"host_submit_{key}_us"], key) * 1000 for key in ("begin", "end"))
        if not a:
            unanchored += 1
            if name != "sycl.memcpy.graph_safe" and (name in COPY_PATHS or other_copy):
                raise ValueError("unanchored memcpy")
            continue
        if a >= end or (a < start and b <= start):
            continue
        if a < start or b > end or unsigned(event["device"], "device") != 0 or event.get("host_clock", "steady") != "steady":
            raise ValueError("event crosses capture or clock domain")
        status = event["timestamp_status"]
        if (event["queue_kind"] == "host") != (status == "host_span_only"):
            raise ValueError("inconsistent host event")
        # Graph-safe and private copies do not necessarily pass through mem-ops.
        # Retain their raw population separately; never assign a direction by guesswork.
        if other_copy:
            unmatched[name] += 1
            unmatched_bytes += unsigned(event["bytes"], "bytes")
        if name in COPY_PATHS:
            if event["queue_kind"] != "copy" or event.get("graph_recorded") != 0:
                raise ValueError("not a submitted memcpy")
            copies[name, unsigned(event["bytes"], "bytes")].append((a, b))
        if status == "host_span_only":
            hosts.append((a, b))
            continue
        submissions.append((a, b))
        if event.get("device_clock", "sycl_event_profiling_ns") != "sycl_event_profiling_ns":
            raise ValueError("incompatible device clock")
        if status not in ("ok", "submit_unavailable") or event.get("graph_recorded") != 0:
            failed += 1
            failed_copies += name in COPY_PATHS
            continue
        left, right = unsigned(event["device_start_ns"], "start"), unsigned(event["device_end_ns"], "end")
        if right < left or right - left != unsigned(event["duration_ns"], "duration") or right - left > end - start:
            raise ValueError("inconsistent device stamps")
        if not left or left == right:
            # The profiler admits equal stamps. They cannot establish zero-cost service.
            failed += 1
            failed_copies += name in COPY_PATHS
            continue
        device.append((left, right))
        if name in COPY_PATHS:
            dma.append((left, right))
    if not legs or copies.keys() != legs.keys():
        raise ValueError("missing or unexpected copy path/size")
    for population, times in legs.items():
        check_copy_population(times, copies[population])
    if device and max(b for _, b in device) - min(a for a, _ in device) > end - start + 2000:
        raise ValueError("device span exceeds capture")
    if any(a < start or b > end for a, b in waits):
        raise ValueError("wait crosses capture")
    waits = merged_spans(waits)
    hosts = merged_spans(hosts)
    observed = union_duration(waits + hosts + submissions)
    windows = transfer_windows(ledger["graphs"], boundaries, hosts, waits)
    incomplete = failed or unanchored or unmatched or any(w["status"] == "unknown" for w in windows)
    censused = None if failed_copies else union_duration(dma)
    return {"coverage_status": "unknown" if incomplete else "observed_only",
            "placement": ledger["placement"], "ctx": ledger["ctx"], "wall_ns": end - start,
            "logical_bytes": logical, "physical_bytes": physical, "consumers": consumers,
            "outside_submitter_bytes": ledger["outside_submitter_bytes"], "windows": windows,
            "host_wait_union_ns": union_duration(waits), "host_span_union_ns": union_duration(hosts),
            "host_submit_union_ns": union_duration(submissions), "observed_host_union_ns": observed,
            "unknown_host_ns": end - start - observed, "failed_samples": failed, "unanchored_events": unanchored,
            "device_event_union_ns": union_duration(device) if device else None,
            "graph_safe_labels": graph_labels,
            "device_copy_union_ns": None if unmatched or graph_labels["unplaced_recordings"] else censused,
            "censused_copy_union_ns": censused,
            "unmatched_copy_events": unmatched, "unmatched_copy_bytes": unmatched_bytes,
            "copy_events": sum(map(len, copies.values())), "failed_copy_samples": failed_copies,
            "consumer_device_attribution": "unknown", "cpu_scatter_completion_ns": None}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Reconcile SYCL timeline and named-kernel profile totals")
    parser.add_argument("timeline", type=pathlib.Path)
    parser.add_argument("kernel_profile", type=pathlib.Path)
    parser.add_argument("--coverage-ratio-threshold", type=parse_ratio, default=0.90)
    parser.add_argument("--fixed-prefix", action="store_true",
                        help="use a fixed-prefix manifest instead of timeline, and raw JSON from the same run")
    parser.add_argument("--resident-soa", action="store_true",
                        help="with --fixed-prefix, report Q8 SOA refresh windows; GEMM service is unknown")
    parser.add_argument("--ids-log", type=pathlib.Path, help="same-run [Q4R-IDS] log for --resident-soa")
    parser.add_argument("--transfer-log", type=pathlib.Path, help="join level-5 stderr with fixed-prefix raw events")
    parser.add_argument("--placement", help="baseline or matched A1 placement digest for --transfer-log")
    args = parser.parse_args(argv)
    if (args.transfer_log is None) != (args.placement is None) or (args.transfer_log and (
            not args.fixed_prefix or args.resident_soa)):
        parser.error("use --transfer-log PATH --placement DIGEST with --fixed-prefix only")
    if args.resident_soa != (args.ids_log is not None) or (args.resident_soa and not args.fixed_prefix):
        parser.error("use --resident-soa with --fixed-prefix and --ids-log PATH")

    try:
        if args.fixed_prefix:
            manifest = json.loads(args.timeline.read_bytes())
            profile = json.loads(args.kernel_profile.read_bytes())
            result = (transfer_coverage(manifest, profile, args.transfer_log, args.placement) if args.transfer_log else
                      prompt_ledger(manifest, profile, args.ids_log))
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        events, observed, timeline_ns = timeline_samples(timeline_parser.load_trace_events(args.timeline))
        _, _, wall_us, _, _, _ = timeline_parser.summarize_events(events)
        gap_classes_by_queue = timeline_parser.summarize_queue_gap_classes(events)
        expected, kernel_ns, failed, host = kernel_samples(kernel_parser.load_rows(args.kernel_profile))
    except (OSError, ValueError, RuntimeError, AttributeError, TypeError, OverflowError, KeyError, IndexError) as exc:
        print(f"failed to parse profile ledger: {exc}")
        return 2

    wall_total = timeline_parser.us_to_ms_x1000(wall_us)
    timeline_gpu_total = kernel_parser.ns_to_ms_x1000(timeline_ns)
    kernel_total = kernel_parser.ns_to_ms_x1000(kernel_ns)
    delta = kernel_parser.ns_to_ms_x1000(abs(kernel_ns - timeline_ns))
    ratio = round(100000 * timeline_ns / kernel_ns) if kernel_ns else 0
    missing = sum((expected - observed).values())
    extra = sum((observed - expected).values())
    # Compare before display rounding, in both directions. Identical sums can hide missing events.
    duration_ok = (min(timeline_ns, kernel_ns) > 0 and
                   min(timeline_ns, kernel_ns) / max(timeline_ns, kernel_ns) >= args.coverage_ratio_threshold)
    status = "ok" if duration_ok and not (failed or missing or extra) else "coverage_mismatch"

    aggregate_gap_classes: Counter[str] = Counter()
    for gap_classes in gap_classes_by_queue.values():
        aggregate_gap_classes.update(gap_classes)
    host_overlap = aggregate_gap_classes["host_overlap"]
    queue_serialization = aggregate_gap_classes["queue_serialization"]
    runtime_idle = aggregate_gap_classes["runtime_idle"]
    unknown_residual = max(0, wall_total - timeline_gpu_total - host_overlap - queue_serialization - runtime_idle)

    print(f"ledger.wall_ms_x1000 {wall_total}")
    print(f"ledger.timeline_gpu_event_ms_x1000 {timeline_gpu_total}")
    print(f"ledger.kernel_profile_total_ms_x1000 {kernel_total}")
    print(f"ledger.timeline_kernel_delta_ms_x1000 {delta}")
    print(f"ledger.timeline_kernel_ratio_pct_x1000 {ratio}")
    print(f"ledger.timeline_device_events {sum(observed.values())}")
    print(f"ledger.kernel_device_samples {sum(expected.values())}")
    print(f"ledger.kernel_host_samples {host}")
    print(f"ledger.kernel_failed_timestamps {failed}")
    print(f"ledger.timeline_missing_samples {missing}")
    print(f"ledger.timeline_extra_samples {extra}")
    print(f"ledger.coverage_status {status}")
    print(f"ledger.gap_class.host_overlap_ms_x1000 {host_overlap}")
    print(f"ledger.gap_class.queue_serialization_ms_x1000 {queue_serialization}")
    print(f"ledger.gap_class.runtime_idle_ms_x1000 {runtime_idle}")
    print(f"ledger.unknown_wall_residual_ms_x1000 {unknown_residual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

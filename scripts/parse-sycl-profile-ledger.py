#!/usr/bin/env python3
"""Reconcile SYCL timeline and named-kernel profile totals into a wall ledger."""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import math
import pathlib
import re
import sys
from collections import Counter
from itertools import groupby
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_module(name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
        raise RuntimeError(f"cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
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


REFRESH = "moe.pp.ids.refresh"
ACT = "moe.pp.stage.act"
DEQUANT = "moe.pp.dequant.q8_0"
GEMM = "moe.pp.gemm.execute"
SCATTER = "moe.pp.stage.scatter"
PROJECTION_EVENTS = (ACT, DEQUANT, GEMM, SCATTER, REFRESH)
SOA_BATCH = "phase=expert_dequant_f16;batched=1;layout=soa;resident=1"


def gate_layer(event: dict[str, Any]) -> int | None:
    match = re.fullmatch(r"ffn_moe_gate-([0-9]+)", str(event.get("node_tensor")))
    if (match and event.get("node_op") == "MUL_MAT_ID" and event.get("queue_kind") == "host"
            and event.get("timestamp_status") == "host_span_only"):
        return int(match[1])
    return None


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


def soa_window(gate: dict[str, Any], events: list[dict[str, Any]], following: dict[str, Any] | None) -> dict[str, Any]:
    layer = gate_layer(gate)
    start = gate["host_submit_end_us"]
    stamps = [device_interval(e) for e in events]
    row: dict[str, Any] = {
        "layer": layer, "start_us": start, "status": "unknown", "wall_us": None,
        "dequant_union_ns": None, "gemm_service_ns": None, "device_union_ns": None, "unattributed_ns": None,
        "failed_stamps": stamps.count(None), "events": len(events),
        "gemm_completions": sum(e["name"] == GEMM and s is not None for e, s in zip(events, stamps)),
    }
    if layer is None or following is None or gate_layer(following) != layer + 1:
        return row
    end = following["host_submit_end_us"]
    refresh = following["host_submit_begin_us"]
    spans = [(e["host_submit_begin_us"], e["host_submit_end_us"]) for e in events]
    if end <= start or refresh < start or any(a < start or b > refresh for a, b in spans):
        return row
    host = union_duration(spans + [(refresh, end)])
    row.update(end_us=end, wall_us=end - start, next_refresh_us=end - refresh,
               host_union_us=host, host_residual_us=end - start - host)

    # The oneDNN execute event may time only a completion barrier. Require its
    # completion before scatter but never charge its duration as GEMM service.
    if row["failed_stamps"] or any(e.get("node_op") != "MUL_MAT_ID" for e in events):
        return row
    intervals = [s for s in stamps if s is not None]
    if max(b for _, b in intervals) - min(a for a, _ in intervals) > (end - start) * 1000:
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
        dequant_end = 0
        for event, interval in group:
            if event["name"] != SCATTER and interval[1] > scatter:
                return row
            if event["name"] == GEMM:
                if (event.get("metadata") not in ("variant=cached", "variant=fallback_create")
                        or interval[1] < dequant_end):
                    return row
                continue
            if event["name"] == DEQUANT:
                if event.get("metadata") != SOA_BATCH:
                    return row
                dequant_end = max(dequant_end, interval[1])
                dequants.append(interval)
            service.append(interval)
    if roles != [f"ffn_moe_{role}-{layer}" for role in ("gate", "up", "down")]:
        return row
    known = union_duration(service)
    # Independent duration budgets, not a clock alignment. The remainder
    # includes uninstrumented work (including GEMMs), not necessarily idle.
    row.update(status="complete", device_union_ns=known, dequant_union_ns=union_duration(dequants),
               unattributed_ns=(end - start) * 1000 - known)
    return row


def resident_soa_ledger(events: list[dict[str, Any]], unplaced: int) -> dict[str, Any]:
    # Raw flush order need not be submission order. node_step may be -1 with
    # timeline off; bracket each occurrence, never group by layer alone.
    events.sort(key=lambda e: (e["host_submit_begin_us"], e["event_id"]))
    gates = [i for i, e in enumerate(events) if e["name"] == REFRESH]
    batches = sum(e["name"] == DEQUANT and e.get("metadata") == SOA_BATCH for e in events)
    other = sum(e["name"] == DEQUANT for e in events) - batches
    # No safe way to match an unanchored completion to a particular invocation.
    if unplaced:
        gates = []
    windows = []
    covered = 0
    for i, j in zip(gates, gates[1:] + [len(events)]):
        group = events[i + 1:j]
        qualified = sum(e["name"] == DEQUANT and e.get("metadata") == SOA_BATCH for e in group)
        if qualified:
            window = soa_window(events[i], group, events[j] if j < len(events) else None)
            windows.append(window)
            if window["status"] == "complete":
                covered += qualified
    return {"coverage_status": "complete" if covered and covered == batches else "unknown",
            "batched_dequants": batches, "other_q8_dequants": other, "covered_dequants": covered,
            "unplaced_projection_events": unplaced,
            "complete_windows": sum(w["status"] == "complete" for w in windows), "windows": windows}


def prompt_ledger(manifest: dict[str, Any], profile: dict[str, Any], resident_soa: bool = False) -> dict[str, Any]:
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
    for row in profile.get("kernels", []):
        key = sample_key(row.get("name"), row.get("device"))
        expected[key] += unsigned(row.get("count"), "count") + unsigned(row.get("failed_timestamps"), "failed")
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
        expected[name, device] -= 1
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
        if resident_soa:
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
    if any(expected.values()):
        raise ValueError("raw event counts disagree with kernel aggregates")
    if len(devices) != 1 or not (resident_soa or kernels):
        raise ValueError("expected prompt events on one device; check the manifest/profile pairing")
    if resident_soa:
        return resident_soa_ledger(projections, unplaced)
    return {"wall_us": end - begin, "submit_union_us": union_duration(submissions),
            "host_union_us": union_duration(hosts), "device_union_ns": union_duration(kernels),
            "failed": failed, "unanchored_file_events": unanchored, "boundary_events": crossed,
            "device_samples": len(kernels), "labels": labels}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Reconcile SYCL timeline and named-kernel profile totals")
    parser.add_argument("timeline", type=pathlib.Path)
    parser.add_argument("kernel_profile", type=pathlib.Path)
    parser.add_argument("--coverage-ratio-threshold", type=parse_ratio, default=0.90)
    parser.add_argument("--fixed-prefix", action="store_true",
                        help="use a fixed-prefix manifest instead of timeline, and raw JSON from the same run")
    parser.add_argument("--resident-soa", action="store_true",
                        help="with --fixed-prefix, report Q8 SOA refresh windows; GEMM service is unknown")
    args = parser.parse_args(argv)
    if args.resident_soa and not args.fixed_prefix:
        parser.error("--resident-soa requires --fixed-prefix")

    try:
        if args.fixed_prefix:
            result = prompt_ledger(json.loads(args.timeline.read_bytes()), json.loads(args.kernel_profile.read_bytes()),
                                   args.resident_soa)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        events, observed, timeline_ns = timeline_samples(timeline_parser.load_trace_events(args.timeline))
        _, _, wall_us, _, _, _ = timeline_parser.summarize_events(events)
        gap_classes_by_queue = timeline_parser.summarize_queue_gap_classes(events)
        expected, kernel_ns, failed, host = kernel_samples(kernel_parser.load_rows(args.kernel_profile))
    except (OSError, ValueError, RuntimeError, AttributeError, TypeError, OverflowError) as exc:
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

#!/usr/bin/env python3
"""Reconcile SYCL timeline and named-kernel profile totals into a wall ledger."""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import math
import pathlib
import sys
from collections import Counter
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


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Reconcile SYCL timeline and named-kernel profile totals")
    parser.add_argument("timeline", type=pathlib.Path)
    parser.add_argument("kernel_profile", type=pathlib.Path)
    parser.add_argument("--coverage-ratio-threshold", type=parse_ratio, default=0.90)
    args = parser.parse_args(argv)

    try:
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

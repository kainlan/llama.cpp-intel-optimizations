from __future__ import annotations

import json
import pathlib
import re
import runpy
import subprocess
import sys
import tempfile
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARSER = ROOT / "scripts" / "parse-sycl-profile-ledger.py"
BASELINE = runpy.run_path(str(ROOT / "docs" / "backend" / "data" / "qwen4-b70-baseline.py"))


def run_parser(timeline: pathlib.Path, kernels: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PARSER), *args, str(timeline), str(kernels)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def write_inputs(tmp: pathlib.Path, kernel_total_ns: int) -> tuple[pathlib.Path, pathlib.Path]:
    timeline = {
        "traceEvents": [
            {"name": "graph", "cat": "ggml.graph", "ph": "X", "ts": 0, "dur": 1000, "args": {}},
            {
                "name": "a.kernel",
                "cat": "sycl.submit",
                "ph": "X",
                "ts": 100,
                "dur": 10,
                "args": {"metadata": "event_id=1"},
            },
            {
                "name": "compute_forward_node",
                "cat": "ggml.op",
                "ph": "X",
                "ts": 110,
                "dur": 300,
                "args": {"metadata": "op=MUL_MAT"},
            },
            {
                "name": "b.kernel",
                "cat": "sycl.submit",
                "ph": "X",
                "ts": 600,
                "dur": 10,
                "args": {"metadata": "event_id=2"},
            },
            {
                "name": "a.kernel",
                "cat": "sycl.event",
                "ph": "X",
                "ts": 0,
                "dur": 1,
                "args": {"metadata": "event_id=1;device=0;queue_kind=compute;device_start_ns=0;device_end_ns=100000"},
            },
            {
                "name": "b.kernel",
                "cat": "sycl.event",
                "ph": "X",
                "ts": 0,
                "dur": 1,
                "args": {"metadata": "event_id=2;device=0;queue_kind=compute;device_start_ns=400000;device_end_ns=500000"},
            },
        ]
    }
    timeline_path = tmp / "timeline.json"
    timeline_path.write_text(json.dumps(timeline), encoding="utf-8")
    kernel_path = tmp / "kernels.csv"
    kernel_path.write_text(
        "name,category,metadata,device,queue_kind,count,total_ns,mean_ns,min_ns,p50_ns,p95_ns,max_ns,bytes,failed_timestamps,graph_recorded\n"
        + "".join(f"{name},test,,0,compute,1," + f"{kernel_total_ns // 2}," * 6 + "0,0,0\n"
                  for name in ("a.kernel", "b.kernel")),
        encoding="utf-8",
    )
    return timeline_path, kernel_path


def test_ledger_reports_coverage_mismatch_and_unknown_residual() -> None:
    with tempfile.TemporaryDirectory() as tmp_raw:
        timeline, kernels = write_inputs(pathlib.Path(tmp_raw), kernel_total_ns=1000000)
        result = run_parser(timeline, kernels)
        assert result.returncode == 0, result.stdout
        assert "ledger.wall_ms_x1000 1000" in result.stdout
        assert "ledger.timeline_gpu_event_ms_x1000 200" in result.stdout
        assert "ledger.kernel_profile_total_ms_x1000 1000" in result.stdout
        assert "ledger.timeline_kernel_delta_ms_x1000 800" in result.stdout
        assert "ledger.timeline_kernel_ratio_pct_x1000 20000" in result.stdout
        assert "ledger.coverage_status coverage_mismatch" in result.stdout
        assert "ledger.gap_class.host_overlap_ms_x1000 300" in result.stdout
        assert "ledger.gap_class.queue_serialization_ms_x1000 0" in result.stdout
        assert "ledger.gap_class.runtime_idle_ms_x1000 0" in result.stdout
        assert "ledger.unknown_wall_residual_ms_x1000 500" in result.stdout


def test_ledger_reports_ok_when_timeline_matches_kernel_profile() -> None:
    with tempfile.TemporaryDirectory() as tmp_raw:
        timeline, kernels = write_inputs(pathlib.Path(tmp_raw), kernel_total_ns=200000)
        result = run_parser(timeline, kernels, "--coverage-ratio-threshold", "0.90")
        assert result.returncode == 0, result.stdout
        assert "ledger.coverage_status ok" in result.stdout
        assert "ledger.timeline_kernel_ratio_pct_x1000 100000" in result.stdout


def test_counts_and_failures_cannot_hide_in_matching_time(tmp_path: pathlib.Path) -> None:
    timeline, kernels = write_inputs(tmp_path, 200000)
    original = kernels.read_text()
    for mutation in (
        original.replace("compute,1,", "compute,2,", 1),
        original.replace("b.kernel", "a.kernel"),
        original.replace("0,0,0\n", "0,1,0\n", 1),
    ):
        kernels.write_text(mutation)
        result = run_parser(timeline, kernels)
        assert result.returncode == 0, result.stdout
        assert "ledger.coverage_status coverage_mismatch" in result.stdout
        assert "ledger.timeline_device_events 2" in result.stdout
    assert "ledger.kernel_failed_timestamps 1" in result.stdout
    assert "ledger.kernel_device_samples 2" in result.stdout


def test_host_spans_do_not_count_as_gpu_events(tmp_path: pathlib.Path) -> None:
    timeline, kernels = write_inputs(tmp_path, 200000)
    data = json.loads(timeline.read_text())
    data["traceEvents"].append({"name": "cpu", "cat": "sycl.event", "ph": "X", "ts": 0, "dur": 600,
                                "args": {"metadata": "timestamp_status=host_span_only;queue_kind=host"}})
    timeline.write_text(json.dumps(data))
    with kernels.open("a") as f:
        f.write("cpu,test,,0,host,2,600000,300000,0,0,0,600000,0,0,0\n")
    result = run_parser(timeline, kernels)
    assert result.returncode == 0, result.stdout
    assert "ledger.kernel_host_samples 2" in result.stdout
    assert "ledger.kernel_profile_total_ms_x1000 200" in result.stdout
    assert "ledger.timeline_gpu_event_ms_x1000 200" in result.stdout
    assert "ledger.coverage_status ok" in result.stdout


def test_excess_or_absent_timeline_coverage_is_not_ok(tmp_path: pathlib.Path) -> None:
    timeline, kernels = write_inputs(tmp_path, 100000)
    assert "ledger.coverage_status coverage_mismatch" in run_parser(timeline, kernels).stdout
    timeline.write_text('{"traceEvents": []}')
    kernels.write_text(kernels.read_text().splitlines()[0] + "\n")
    assert "ledger.coverage_status coverage_mismatch" in run_parser(timeline, kernels).stdout


def test_invalid_counters_and_timestamp_ranges_fail_closed(tmp_path: pathlib.Path) -> None:
    timeline, kernels = write_inputs(tmp_path, 200000)
    original = kernels.read_text()
    for value in ("-1", "", "1.5", "0"):
        kernels.write_text(original.replace("compute,1,", f"compute,{value},", 1))
        assert run_parser(timeline, kernels).returncode == 2
    kernels.write_text(original)
    timeline.write_text(timeline.read_text().replace("device_end_ns=500000", "device_end_ns=1"))
    assert run_parser(timeline, kernels).returncode == 2


def test_sub_microsecond_durations_and_duplicate_event_ids(tmp_path: pathlib.Path) -> None:
    timeline, kernels = write_inputs(tmp_path, 200)
    data = timeline.read_text().replace("device_end_ns=100000", "device_end_ns=100")
    data = data.replace("device_end_ns=500000", "device_end_ns=400100")
    timeline.write_text(data)
    assert "ledger.coverage_status ok" in run_parser(timeline, kernels).stdout
    timeline.write_text(data.replace("device_end_ns=400100", "device_end_ns=400200"))
    assert "ledger.coverage_status coverage_mismatch" in run_parser(timeline, kernels).stdout
    timeline.write_text(data.replace("event_id=2", "event_id=1"))
    assert run_parser(timeline, kernels).returncode == 2


def test_json_failures_and_device_identity(tmp_path: pathlib.Path) -> None:
    timeline, _ = write_inputs(tmp_path, 200000)
    kernels = tmp_path / "kernels.json"
    rows: list[dict[str, object]] = [
        {"name": name, "device": 0, "queue_kind": "compute", "count": 1, "total_ns": 100000, "failed_timestamps": 0}
        for name in ("a.kernel", "b.kernel")
    ]
    kernels.write_text(json.dumps({"kernels": rows}))
    assert "ledger.coverage_status ok" in run_parser(timeline, kernels).stdout
    rows[1]["device"] = 1
    kernels.write_text(json.dumps({"kernels": rows}))
    result = run_parser(timeline, kernels)
    assert "ledger.timeline_missing_samples 1" in result.stdout
    assert "ledger.timeline_extra_samples 1" in result.stdout
    assert "ledger.coverage_status coverage_mismatch" in result.stdout
    for malformed in (False, -1, 0.5, None):
        rows[1]["failed_timestamps"] = malformed
        kernels.write_text(json.dumps({"kernels": rows}))
        assert run_parser(timeline, kernels).returncode == 2


def test_fixed_prefix_keeps_clocks_separate(tmp_path: pathlib.Path) -> None:
    manifest, profile = tmp_path / "manifest.json", tmp_path / "raw.json"
    manifest.write_text(json.dumps({"prefill_steady_us": 100, "elapsed_us": [50, 80]}))

    def event(i, name, start, end, device_start, device_end, host=False):
        return {"event_id": i, "name": name, "device": 0, "queue_kind": "host" if host else "compute",
                "timestamp_status": "host_span_only" if host else "ok", "host_submit_begin_us": start,
                "host_submit_end_us": end, "device_start_ns": device_start, "device_end_ns": device_end,
                "duration_ns": device_end - device_start}

    events = [event(1, "warmup", 70, 90, 100, 200), event(2, "a", 101, 110, 5000, 9000),
              event(3, "b", 108, 120, 8000, 10000), event(4, "cpu", 120, 140, 120000, 140000, True),
              event(5, "decode", 151, 155, 50000, 70000)]

    def run():
        rows = [{"name": e["name"], "device": e["device"], "count": int(e["timestamp_status"] != "query_failed"),
                 "failed_timestamps": int(e["timestamp_status"] == "query_failed")} for e in events]
        profile.write_text(json.dumps({"kernels": rows, "raw_events": events}))
        return run_parser(manifest, profile, "--fixed-prefix")

    result = run()
    assert result.returncode == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["wall_us"] == 50 and report["submit_union_us"] == 19
    assert report["device_union_ns"] == 5000 and report["host_union_us"] == 20
    assert set(report["labels"]) == {"a", "b", "cpu"}
    assert report["labels"]["cpu"]["device_ns"] == 0
    events[2]["timestamp_status"] = "query_failed"
    events[2]["device_start_ns"] = events[2]["device_end_ns"] = events[2]["duration_ns"] = 0
    report = json.loads(run().stdout)
    assert report["failed"] == 1 and report["device_union_ns"] == 4000
    events[2]["device"] = 1
    assert run().returncode == 2
    events[2]["device"] = 0
    result = run()
    assert result.returncode == 0
    truncated = json.loads(profile.read_text())
    truncated["raw_events"].pop()
    profile.write_text(json.dumps(truncated))
    assert run_parser(manifest, profile, "--fixed-prefix").returncode == 2
    events[1]["event_id"] = 3
    assert run().returncode == 2


def soa_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    def event(name, metadata, tensor, start, stop, left, right):
        events.append({
            "name": "moe.pp." + name, "metadata": metadata, "device": 0, "event_id": len(events) + 1,
            "node_op": "MUL_MAT_ID", "node_tensor": "ffn_moe_" + tensor, "node_step": -1,
            "host_submit_begin_us": start, "host_submit_end_us": stop, "queue_kind": "compute",
            "device_start_ns": left, "device_end_ns": right, "duration_ns": right - left,
            "timestamp_status": "ok", "graph_recorded": 0,
        })

    for i, role in enumerate(("gate", "up", "down")):
        tensor, t, d = role + "-24", 120 + i * 20, 9000000 + i * 10000
        event("stage.act", "phase=activation_copy_in", tensor, t, t + 1, d, d + 1000)
        event("dequant.q8_0", "phase=expert_dequant_f16;batched=1;layout=soa;resident=1",
              tensor, t + 1, t + 5, d + 1000, d + 4000)
        event("gemm.execute", "variant=cached", tensor, t + 3, t + 8, d + 7100, d + 7200)
        event("stage.scatter", "phase=output_scatter_out", tensor, t + 9, t + 10, d + 8000, d + 9000)
    # Mixed/staged layer, not evidence about the fully resident executor.
    event("dequant.q8_0", "phase=expert_dequant_f16", "gate-25", 230, 231, 9100000, 9101000)
    return events


def ids_refresh(layer: int, begin: int, end: int, mode: str = "refresh") -> str:
    return (f"[Q4R-IDS] thread=1 id={layer} layer={layer} owner=SYCL0 tensor=ids-{layer} "
            f"consumer=blk.{layer}.ffn_gate_exps.weight mode={mode} bytes=1024 begin_ns={begin} end_ns={end}\n")


def run_soa(tmp_path: pathlib.Path, events: list[dict[str, Any]], next_gate: str | None = None) -> dict[str, Any]:
    manifest, profile = tmp_path / "manifest.json", tmp_path / "profile.json"
    manifest.write_text(json.dumps({"prefill_steady_us": 100, "elapsed_us": [150]}))
    rows = [{"name": e["name"], "device": e["device"],
             "count": int(e["timestamp_status"] in ("ok", "submit_unavailable")),
             "failed_timestamps": int(e["timestamp_status"] not in ("ok", "submit_unavailable"))} for e in events]
    # Flush order is not submission order; gate stamps retain sub-microsecond precision.
    profile.write_text(json.dumps({"kernels": rows, "raw_events": events[::-1]}))
    ids = tmp_path / "ids.log"
    ids.write_text(ids_refresh(24, 110000, 120000) + ids_refresh(24, 125000, 125500, "hit") +
                   (ids_refresh(25, 190000, 220250) if next_gate is None else next_gate))
    result = run_parser(manifest, profile, "--fixed-prefix", "--resident-soa", "--ids-log", str(ids))
    assert result.returncode == 0, result.stdout
    return json.loads(result.stdout)


def test_resident_soa_accounts_through_next_gate_without_charging_barriers(tmp_path: pathlib.Path) -> None:
    events = soa_events()
    events[1]["timestamp_status"] = "submit_unavailable"  # start and completion still available
    report = run_soa(tmp_path, events)
    assert report["batched_dequants"] == 3 and report["other_q8_dequants"] == 1
    assert report["complete_windows"] == 1
    window, = report["windows"]
    assert window["layer"] == 24 and window["wall_ns"] == 100250 and window["next_refresh_ns"] == 30250
    assert window["host_union_ns"] == 57250 and window["host_residual_ns"] == 43000
    assert window["gemm_completions"] == 3 and window["gemm_service_ns"] is None
    assert window["dequant_union_ns"] == 9000
    assert window["device_union_ns"] == 15000 and window["unattributed_ns"] == 85250


def test_resident_soa_rejects_contradictory_completion_counts(tmp_path: pathlib.Path) -> None:
    run_soa(tmp_path, soa_events())
    profile = tmp_path / "profile.json"
    capture = json.loads(profile.read_text())
    capture["kernels"][2].update(count=0, failed_timestamps=1)
    profile.write_text(json.dumps(capture))
    result = run_parser(tmp_path / "manifest.json", profile, "--fixed-prefix", "--resident-soa",
                        "--ids-log", str(tmp_path / "ids.log"))
    assert result.returncode == 2 and "kernel aggregates" in result.stdout


def test_resident_soa_unions_overlapping_device_events_and_multiple_batches(tmp_path: pathlib.Path) -> None:
    events = soa_events()
    # A second batched launch, overlapping a device interval and its host submission.
    events.insert(2, {**events[1], "event_id": 20, "device_start_ns": 9003000, "device_end_ns": 9006000})
    events[3]["metadata"] = "variant=fallback_create"
    report = run_soa(tmp_path, events)
    assert report["coverage_status"] == "complete" and report["covered_dequants"] == 4
    window, = report["windows"]
    assert window["dequant_union_ns"] == 11000 and window["device_union_ns"] == 17000
    assert window["host_union_ns"] == 57250 and window["unattributed_ns"] == 83250


def test_resident_soa_cannot_drop_an_unanchored_or_unpaired_launch(tmp_path: pathlib.Path) -> None:
    for bad in ({"host_submit_begin_us": 0, "host_submit_end_us": 0},
                {"host_submit_begin_us": 128, "host_submit_end_us": 129}):
        events = soa_events()
        events.append({**events[1], "event_id": 30, **bad})
        report = run_soa(tmp_path, events)
        assert report["coverage_status"] == "unknown" and report["complete_windows"] == 0


def test_resident_soa_rejects_old_or_unqualified_captures(tmp_path: pathlib.Path) -> None:
    for suffix in ("", ";batched=1", ";batched=1;layout=aos;resident=1"):
        events = soa_events()
        for event in events:
            if event["name"] == "moe.pp.dequant.q8_0":
                event["metadata"] = "phase=expert_dequant_f16" + suffix
        report = run_soa(tmp_path, events)
        assert report["coverage_status"] == "unknown" and report["complete_windows"] == 0


def test_resident_soa_incomplete_windows_are_not_fast_samples(tmp_path: pathlib.Path) -> None:
    for next_gate in ("", ids_refresh(25, 190000, 220000).replace("end_ns=220000", "end_ns=unknown"),
                      ids_refresh(26, 190000, 220000), ids_refresh(25, 190000, 220000, "hit"),
                      ids_refresh(25, 190000, 260000), ids_refresh(25, 190000, 220000).replace("SYCL0", "SYCL1")):
        report = run_soa(tmp_path, soa_events(), next_gate)
        assert report["coverage_status"] == "unknown" and report["complete_windows"] == 0

    for index, patch in (
        (0, {"device_start_ns": 9006800, "device_end_ns": 9007800}),
        (1, {"timestamp_status": "query_failed"}), (2, {"timestamp_status": "unsupported"}),
        (2, {"device_clock": "unsupported"}), (2, {"device_start_ns": 9000100, "device_end_ns": 9000200}),
        (1, {"host_submit_begin_us": 0, "host_submit_end_us": 0}),
        (2, {"device_end_ns": None}), (3, {"device_start_ns": 0}), (5, {"graph_recorded": 1}),
        (5, {"metadata": "phase=expert_dequant_f16"}), (6, {"node_tensor": "ffn_moe_up-25"}),
        (2, None), (11, None),
    ):
        events = soa_events()
        if patch is None:
            del events[index]
        else:
            events[index].update(patch)
        report = run_soa(tmp_path, events)
        assert report["coverage_status"] == "unknown" and report["complete_windows"] == 0
        assert all(w["device_union_ns"] is None and w["unattributed_ns"] is None for w in report["windows"])


def transfer_capture(tmp: pathlib.Path) -> list[dict[str, Any]]:
    (tmp / "manifest.json").write_text(json.dumps({
        "prefill_steady_us": 100, "elapsed_us": [500], "targets": [5], "greedy": [5],
        "settings": {"ctx": 1048576, "batch": 2048, "ubatch": 512, "prompt": [3, 4], "layers": 0},
    }))
    path = "sycl.memcpy.mem_ops"
    lines = [
        ("[Q4R-SPLIT] thread=1 generation=7 split=0 total=2 backend=CPU inputs=0 "
         "begin_ns=101000 compute_ns=102000 end_ns=110000"),
        ("[Q4R-SPLIT] thread=1 generation=7 split=1 total=2 backend=SYCL0 inputs=1 "
         "begin_ns=111000 compute_ns=115000 end_ns=580000"),
        ("[Q4R-INPUT] thread=1 generation=7 split=1 index=0 producer=0 tensor=kv owner=CPU consumer=attn-0 "
         "bytes=256 view=1 mode=async begin_ns=112000 end_ns=114000"),
        f"[Q4R-LEG] thread=1 ns=112001 dir=H2D bytes=256 site=x.cpp:2 path={path}",
        "[Q4R-WAIT] thread=1 begin_ns=121000 end_ns=124000 site=x.cpp:3 kind=d2h",
        "[Q4R-WAIT] thread=1 begin_ns=122000 end_ns=125000 site=x.cpp:3 kind=sync",
    ]
    events: list[dict[str, Any]] = []

    def copy(size: int, at: int, stamp: int) -> None:
        events.append({"event_id": len(events) + 1, "device": 0, "name": path, "queue_kind": "copy",
                       "graph_recorded": 0, "timestamp_status": "ok", "bytes": size,
                       "host_submit_begin_us": at, "host_submit_end_us": at + 1,
                       "device_start_ns": stamp, "device_end_ns": stamp + 2000, "duration_ns": 2000})

    copy(256, 113, 9000000)
    for layer in range(40):
        at = 120 + layer * 10
        start = at * 1000
        lines.append(f"[Q4R-LEG] thread=1 ns={start+1} dir=D2H bytes=64 site=x.cpp:3 path={path}")
        copy(64, at, 9001000 + 3000 * layer)
        for i, role in enumerate(("gate", "up", "down")):
            t = start + 3000 * i
            mode = "reuse" if i else "refresh"
            lines.append(f"[Q4R-IDS] thread=1 id={layer*3+i+1} layer={layer} owner=SYCL0 tensor=ids-{layer} "
                         f"consumer=blk.{layer}.ffn_{role}_exps.weight mode={mode} bytes=64 begin_ns={t} end_ns={t+2000}")
    lines += [("[SYCL-MEMCPY-SITE-CENSUS] exit: sites=2 calls=41 bytes=2816 mem_ops_device_calls=41 "
               "mem_ops_host_calls=0 overflow_calls=0 overflow_bytes=0"),
              f"[SYCL-MEMCPY-SITE-CENSUS] rank=1 calls=40 bytes=2560 dir=D2H path={path} site=x.cpp:3 fn=copy",
              f"[SYCL-MEMCPY-SITE-CENSUS] rank=2 calls=1 bytes=256 dir=H2D path={path} site=x.cpp:2 fn=copy"]
    (tmp / "run.log").write_text("\n".join(lines))
    events.append({"event_id": 42, "device": 0, "name": "async.cpu", "queue_kind": "host",
                   "timestamp_status": "host_span_only", "host_submit_begin_us": 123, "host_submit_end_us": 136})
    return events


def transfer_result(tmp: pathlib.Path, events: list[dict[str, Any]], placement: str = "baseline",
                    ) -> subprocess.CompletedProcess[str]:
    rows = [{"name": e["name"], "device": e["device"], "count": int(e["timestamp_status"] != "query_failed"),
             "failed_timestamps": int(e["timestamp_status"] == "query_failed")} for e in events]
    raw = tmp / "raw.json"
    raw.write_text(json.dumps({"kernels": rows, "raw_events": events[::-1]}))
    return run_parser(tmp / "manifest.json", raw, "--fixed-prefix", "--transfer-log", str(tmp / "run.log"),
                      "--placement", placement)


def test_transfer_ledger_unions_and_gate_tail(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["physical_bytes"] == {"H2D": 256, "D2H": 2560}
    assert report["logical_bytes"] == {"H2D": 256, "D2H": 7680}
    assert report["device_copy_union_ns"] == 81000 and report["host_wait_union_ns"] == 4000
    assert report["observed_host_union_ns"] == 55000  # 41 us submits + 13 us CPU + 4 us waits - 3 us overlap
    assert report["wall_ns"] == 500000 and report["unknown_host_ns"] == 445000
    assert report["consumers"][0]["consumer"] == "attn-0"
    assert report["consumers"][0]["physical_bytes"] == {"H2D": 256}
    assert report["consumers"][0]["device_ns"] is None
    first, second = report["windows"][:2]
    assert (first["layer"], first["wall_ns"], first["host_span_union_ns"]) == (0, 10000, 9000)
    assert second["host_span_union_ns"] == 4000 and first["device_ns"] is None
    assert report["windows"][-1]["end_ns"] == 600000
    assert transfer_result(tmp_path, events, "0" * 64).returncode == 2


def test_transfer_ledger_refuses_unmatched_or_bad_clock(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    assert transfer_result(tmp_path, events).returncode == 0
    for bad in (events[1:], [*events, events[0]], [*events, {**events[0], "event_id": 43}],
                *([{**events[0], **change}, *events[1:]] for change in (
                    {"device_clock": "host"}, {"device": 1}, {"graph_recorded": 1}, {"bytes": 255},
                    {"host_submit_begin_us": 108, "host_submit_end_us": 109}, {"queue_kind": "compute"},
                    {"host_submit_begin_us": 220, "host_submit_end_us": 221}, {"device": False},
                    {"device_start_ns": 8000000, "duration_ns": 1002000}))):
        result = transfer_result(tmp_path, bad)
        assert result.returncode == 2 and "Traceback" not in result.stdout, result.stdout


def test_transfer_ledger_exposes_uncensused_copies(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    for name, queue in (("sycl.memcpy.unknown", "copy"), ("sycl.memcpy.graph_safe", "compute"), ("other", "copy")):
        extra = dict(events[1], event_id=43, name=name, queue_kind=queue, bytes=4096,
                     device_start_ns=9121000, device_end_ns=9123000)
        result = transfer_result(tmp_path, [*events, extra])
        assert result.returncode == 0, result.stdout[:400]
        report = json.loads(result.stdout)
        assert report["coverage_status"] == "unknown" and report["device_copy_union_ns"] is None
        assert report["unmatched_copy_events"] == {name: 1} and report["unmatched_copy_bytes"] == 4096
        assert report["device_event_union_ns"] == 83000 and report["censused_copy_union_ns"] == 81000


def test_transfer_ledger_graph_safe_labels_are_not_extra_dma(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    events[0].update(device_submit_ns=8999000, node_step=-1, node_idx=25, node_count=471,
                     node_op="CPY", node_tensor="cache_r_l0", category="memory")
    wrapper = dict(events[0], name="sycl.memcpy.graph_safe", queue_kind="compute", event_id=43,
                   metadata="graph_recording=0", host_submit_begin_us=0, host_submit_end_us=0)
    recorded = dict(wrapper, event_id=44, metadata="graph_recording=1", timestamp_status="query_failed",
                    device_submit_ns=0, device_start_ns=0, device_end_ns=0, duration_ns=0)
    result = transfer_result(tmp_path, [*events, wrapper, recorded])
    assert result.returncode == 0, result.stdout[:400]
    report = json.loads(result.stdout)
    assert report["graph_safe_labels"] == {"verified_wrappers": 1, "unplaced_recordings": 1}
    assert report["coverage_status"] == "unknown" and report["device_copy_union_ns"] is None
    assert report["copy_events"] == 41 and report["censused_copy_union_ns"] == 81000
    assert report["physical_bytes"] == {"H2D": 256, "D2H": 2560}
    for extra in ([wrapper, dict(wrapper, event_id=45)], [dict(wrapper, bytes=64)],
                  [dict(wrapper, node_idx=26)], [dict(wrapper, device_submit_ns=8999001)],
                  [dict(wrapper, host_submit_end_us=1)], [dict(wrapper, metadata="other")],
                  [dict(recorded, device_start_ns=1)], [dict(recorded, queue_kind="copy")],
                  [dict(recorded, device=1)], [dict(recorded, graph_recorded=1)],
                  [wrapper, dict(events[0], event_id=46, host_submit_begin_us=12, host_submit_end_us=13)]):
        assert transfer_result(tmp_path, [*events, *extra]).returncode == 2


def test_transfer_ledger_separates_prompt_and_decode(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    manifest = tmp_path / "manifest.json"
    data = json.loads(manifest.read_text())
    data.update(elapsed_us=[500, 1000], targets=[5, 6], greedy=[5, 6])
    manifest.write_text(json.dumps(data))
    log = tmp_path / "run.log"
    lines = log.read_text().splitlines()
    decode = [re.sub(r"(ns=| id=)(\d+)", lambda m: m[1] + str(int(m[2]) + (120 if m[1] == " id=" else 500000)),
                     line.replace("generation=7", "generation=8").replace("bytes=64", "bytes=32"))
              for line in lines[:-3]]
    totals = [lines[-3].replace("calls=41", "calls=82").replace("2816", "4352"),
              lines[-2].replace("calls=40 bytes=2560", "calls=80 bytes=3840"),
              lines[-1].replace("calls=1 bytes=256", "calls=2 bytes=512")]
    log.write_text("\n".join(lines[:-3] + decode + totals))
    for e in list(events[:-1]):
        events.append({**e, "event_id": e["event_id"] + 42, "bytes": 32 if e["bytes"] == 64 else 256,
                       "host_submit_begin_us": e["host_submit_begin_us"] + 500,
                       "host_submit_end_us": e["host_submit_end_us"] + 500,
                       "device_start_ns": e["device_start_ns"] + 500000,
                       "device_end_ns": e["device_end_ns"] + 500000})
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stdout[:400]
    report = json.loads(result.stdout)
    assert report["physical_bytes"] == {"H2D": 512, "D2H": 3840}
    assert report["windows"][39]["end_ns"] == 600000
    assert report["windows"][40]["phase"] == "decode" and report["windows"][-1]["end_ns"] == 1100000
    assert report["host_wait_union_ns"] == 8000 and report["device_copy_union_ns"] == 162000
    # Layer 0 decode reads the three ID views in place, with no device copy or host snapshot.
    direct = [re.sub('mode=(refresh|reuse)', 'mode=device', line) if ' layer=0 ' in line else line
              for line in decode if ' ns=620001 ' not in line]
    fewer = [line.replace('calls=82', 'calls=81').replace('4352', '4320')
             .replace('calls=80 bytes=3840', 'calls=79 bytes=3808') for line in totals]
    log.write_text("\n".join(lines[:-3] + direct + fewer))
    events = [e for e in events if e['event_id'] != 44]
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stderr
    mixed = json.loads(result.stdout)
    assert mixed['logical_bytes'] == {'H2D': 512, 'D2H': 11424, 'D2D': 96}
    assert mixed['physical_bytes'] == {'H2D': 512, 'D2H': 3808}
    assert mixed['windows'][40]['status'] == 'unknown'
    events[-1]["host_submit_begin_us"] = events[-1]["host_submit_end_us"] + 1
    assert transfer_result(tmp_path, events).returncode == 2


def test_transfer_ledger_failed_sample_is_not_zero_time(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    events[1].update(timestamp_status="query_failed", device_start_ns=0, device_end_ns=0, duration_ns=0)
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["failed_copy_samples"] == 1 and report["device_copy_union_ns"] is None
    assert report["coverage_status"] == "unknown" and report["physical_bytes"]["D2H"] == 2560
    events[1].update(timestamp_status="ok", device_start_ns=9001000, device_end_ns=9001000)
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stdout[:400]
    assert json.loads(result.stdout)["device_copy_union_ns"] is None


def test_transfer_ledger_chain_readiness_is_not_completion(tmp_path: pathlib.Path) -> None:
    events = transfer_capture(tmp_path)
    log = tmp_path / "run.log"
    trace = log.read_text().replace("mode=reuse", "mode=chain", 1)
    trace = trace.replace("calls=41 bytes=2816 mem_ops_device_calls=41", "calls=42 bytes=2880 mem_ops_device_calls=42")
    trace = trace.replace("calls=40 bytes=2560", "calls=41 bytes=2624")
    trace += "\n[Q4R-LEG] thread=1 ns=123001 dir=D2H bytes=64 site=x.cpp:3 path=sycl.memcpy.mem_ops"
    events.append({**events[1], "event_id": 43, "host_submit_begin_us": 123, "host_submit_end_us": 124,
                   "device_start_ns": 9003000, "device_end_ns": 9005000})
    log.write_text(trace)
    assert transfer_result(tmp_path, events).returncode == 2
    log.write_text(trace + "\n[Q4R-READY] id=2 ns=138000")
    result = transfer_result(tmp_path, events)
    assert result.returncode == 0, result.stdout
    window = json.loads(result.stdout)["windows"][0]
    assert window["ready_upper_ns"] == 138000 and window["end_ns"] == 132000
    assert window["status"] == "unknown" and window["wall_ns"] is None


def test_ledger_reports_malformed_input_without_traceback() -> None:
    with tempfile.TemporaryDirectory() as tmp_raw:
        tmp = pathlib.Path(tmp_raw)
        timeline = tmp / "bad.json"
        kernels = tmp / "kernels.csv"
        timeline.write_text("{", encoding="utf-8")
        kernels.write_text("name,total_ns\n", encoding="utf-8")
        result = run_parser(timeline, kernels)
        assert result.returncode == 2
        assert "failed to parse profile ledger" in result.stdout
        assert "Traceback" not in result.stdout


def test_ledger_reports_malformed_kernel_profile_without_traceback() -> None:
    with tempfile.TemporaryDirectory() as tmp_raw:
        tmp = pathlib.Path(tmp_raw)
        timeline = tmp / "timeline.json"
        kernels = tmp / "kernels.json"
        timeline.write_text('{"traceEvents": []}', encoding="utf-8")
        kernels.write_text("[]", encoding="utf-8")
        result = run_parser(timeline, kernels)
        assert result.returncode == 2
        assert "failed to parse profile ledger" in result.stdout
        assert "Traceback" not in result.stdout


def baseline_graphs(prompt: int = 4, decode: int = 127) -> list[dict[str, Any]]:
    graphs = []
    for i in range(prompt + decode):
        t = 1000 * i
        cpu = {"backend": "CPU", "split": 0, "begin_ns": t, "compute_ns": t + 100, "end_ns": t + 300}
        gpu = {"backend": "SYCL0", "split": 1, "begin_ns": t + 310, "compute_ns": t + 400, "end_ns": t + 900}
        graphs.append({"phase": "prompt" if i < prompt else "decode", "splits": [cpu, gpu]})
    return graphs


def test_baseline_refuses_missing_phase_and_reordered_intervals() -> None:
    windows = BASELINE["windows"]
    assert windows(baseline_graphs()) == {"prompt": (0, 3900), "decode": (4000, 130900)}
    for graphs in (baseline_graphs(decode=0), baseline_graphs(prompt=0), baseline_graphs(decode=126)):
        with pytest.raises(ValueError, match="missing or incomplete phase"):
            windows(graphs)
    graphs = baseline_graphs()
    graphs[5]["splits"][0]["begin_ns"] -= 200
    with pytest.raises(ValueError, match="overlap or run backwards"):
        windows(graphs)
    graphs = baseline_graphs()
    graphs[5]["splits"][1]["compute_ns"] = graphs[5]["splits"][1]["end_ns"] + 1
    with pytest.raises(ValueError, match="overlap or run backwards"):
        windows(graphs)
    graphs = baseline_graphs()
    for i, g in enumerate(graphs):
        g["phase"] = "decode" if i < 127 else "prompt"
    with pytest.raises(ValueError, match="missing or incomplete phase"):
        windows(graphs)


def test_baseline_refuses_another_archive() -> None:
    with tempfile.TemporaryDirectory() as tmp_raw:
        tmp = pathlib.Path(tmp_raw)
        (tmp / "stderr").write_text("plain run\n", encoding="utf-8")
        with pytest.raises(ValueError, match="wrong archive"):
            BASELINE["pinned"](tmp, "stderr")


def test_baseline_partition_counts_overlap_once() -> None:
    state = BASELINE["main_thread"](baseline_graphs())
    assert (900, 1000) in state["between graphs"] and (3900, 4000) not in state["between graphs"]
    busy = {"wait": [(420, 450), (430, 460)], "device": [(440, 1100)], "expert": [], "submit": []}
    cells = BASELINE["partition"](state, busy, 0, 3900)
    assert sum(cells.values()) == 3900
    assert cells["SYCL0 compute", frozenset({"wait"})] == 20
    assert cells["SYCL0 compute", frozenset({"wait", "device"})] == 20
    assert cells["SYCL0 compute", frozenset({"device"})] == 440
    assert cells["between graphs", frozenset({"device"})] == 100
    assert cells["CPU inputs", frozenset({"device"})] == 100
    assert BASELINE["union"]([(0, 10), (5, 7), (8, 12), (20, 21)]) == 13
    # A hole in the main-thread states is refused, not reported as idle.
    gap = state["between splits"].pop(0)
    with pytest.raises(ValueError, match="exactly once"):
        BASELINE["partition"](state, busy, 0, 3900)
    state["between splits"] += [gap, gap]
    assert sum(BASELINE["partition"](state, busy, 0, 3900).values()) == 3900
    state["CPU compute"].append(gap)
    with pytest.raises(ValueError, match="exactly once"):
        BASELINE["partition"](state, busy, 0, 3900)


def test_baseline_counts_waits_outside_every_split() -> None:
    def wait(a: int, b: int) -> dict[str, Any]:
        return {"begin_ns": a, "end_ns": b, "site": "x"}

    graphs = [{"splits": [{"waits": [wait(1, 2)]}, {"waits": []}]}]
    waits = BASELINE["recorded_waits"]({"graphs": graphs, "outside_split_waits": [wait(5, 9)]})
    assert waits == [(1, 2, "x"), (5, 9, "x")]


def test_baseline_maps_device_stamps_per_graph() -> None:
    def event(us: int, start: int, status: str = "ok", kind: str = "compute", name: str = "k") -> dict[str, Any]:
        return {"host_submit_begin_us": us, "host_submit_end_us": us + 1, "queue_kind": kind, "name": name,
                "timestamp_status": status, "device_start_ns": start, "device_end_ns": start + 500}

    graphs = [{"phase": "prompt", "splits": [{"begin_ns": 10000}]}, {"phase": "decode", "splits": [{"begin_ns": 90000}]}]
    events = [event(1, 1), event(10, 1010000), event(20, 1020700), event(95, 1096000), event(96, 0, "query_failed"),
              event(97, 0, "host_span_only", "host", "moe.pp.island.scatter_wait"),
              event(98, 0, "host_span_only", "host", "moe.pp.island.setup"),
              event(99, 0, "host_span_only", "host", "other_wait")]
    device, failed, submits, blocks, offsets = BASELINE["device_events"](events, graphs)
    assert [d[:2] for d in device] == [(10000, 10500), (20700, 21200), (95000, 95500)]
    assert offsets == (1000000, 1001000) and dict(failed) == {("decode", "compute"): 1}
    assert len(submits) == 4 and blocks == [(97000, 98000)]


def test_baseline_reads_the_log_records() -> None:
    job = "[CPU-EXPERT-POOL-JOB] token={} job=0 layer={} submit=2us compute_start=5us compute_end=9us"
    log = "\n".join([job.format(1, 26) + " host_submit_ns=12000", job.format(1, -1)])
    assert BASELINE["expert_jobs"](log) == [(15000, 19000, 26), (15000, 19000, -1)]

    lines = []
    for _ in range(2):
        for role in ("gate", "up", "down"):
            lines += [f"[SYCL-Q4R-PLAN] expert layer={i} role={role} index=0 resident={int(i < 26)}" for i in range(40)]
    warmup = [f"[MOE-EXEC-TRACE] dev 0 layer {i}: cpu (p=0.06)" for i in (25, 26)]
    prompt = ["[MOE-EXEC-TRACE] dev 0 layer 25: cpu (p=1.00)", "[MOE-EXEC-TRACE] dev 0 layer 26: ring (p=1.00)"]
    resident, order, arms = BASELINE["layer_plan"]("\n".join(lines + warmup + prompt))
    assert sum(resident.values()) == 26 and order == [26]
    assert dict(arms[25]) == {"cpu": 1} and dict(arms[26]) == {"ring": 1}
    with pytest.raises(ValueError, match="incomplete placement"):
        BASELINE["layer_plan"]("\n".join(lines[1:] + warmup + prompt))

    split = {"backend": "CPU", "edges": [{"consumer": "cache_k_l7_(view)"}, {"consumer": "node_1"}]}
    assert BASELINE["host_attention"]([{"splits": [split]}]) == {7}
    with pytest.raises(ValueError, match="outside the CPU"):
        BASELINE["host_attention"]([{"splits": [split, dict(split, backend="SYCL0")]}])


def test_baseline_layer_regions_need_every_refresh_once() -> None:
    row = "[Q4R-IDS] layer={0} consumer=blk.{0}.ffn_gate_exps.weight mode=refresh bytes=1 begin_ns=1 end_ns={1}"
    lines = [row.format(0, 5)] + [row.format(i, 1000 + i) for i in range(39)]
    splits = [{"split": 0, "begin_ns": 900, "end_ns": 950}, {"split": 90, "begin_ns": 960, "end_ns": 2000}]
    graphs = [{"phase": "prompt", "splits": splits}, {"phase": "decode", "splits": []}]
    regions = BASELINE["layer_regions"]("\n".join(lines), graphs)
    assert list(regions.values()) == [[(900, 1000)], [(1000, 1025)], [(1025, 1026)], [(1026, 2000)]]
    assert BASELINE["within"]([(990, 1010), (1030, 1040)], [(1000, 1025), (1026, 2000)]) == [(1000, 1010), (1030, 1040)]
    with pytest.raises(ValueError, match="once each"):
        BASELINE["layer_regions"]("\n".join(lines[:-1]), graphs)


def test_baseline_suffix_jobs_must_match_their_layer_batch() -> None:
    label = BASELINE["label_suffix"]
    dots = [(100, 26), (110, 26), (500, 27)]
    jobs = [(120, 130, -1), (140, 150, -1), (160, 170, -1), (520, 530, -1), (540, 550, -1), (560, 570, -1)]
    assert [j[2] for j in label(jobs, [26, 27], dots)] == [26] * 3 + [27] * 3
    with pytest.raises(ValueError, match="do not match"):
        label(jobs[:-1], [26, 27], dots)
    with pytest.raises(ValueError, match="do not match"):
        label(jobs, [27, 26], dots)
    late = jobs[:2] + [(505, 510, -1)] + jobs[3:]
    with pytest.raises(ValueError, match="outside its layer-batch"):
        label(late, [26, 27], dots)
    early = [(80, 85, -1), (86, 87, -1), (90, 95, -1)] + jobs[3:]
    with pytest.raises(ValueError, match="outside its layer-batch"):
        label(early, [26, 27], dots)


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", __file__, "-q"]))

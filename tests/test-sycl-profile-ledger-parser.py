from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARSER = ROOT / "scripts" / "parse-sycl-profile-ledger.py"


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


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", __file__, "-q"]))

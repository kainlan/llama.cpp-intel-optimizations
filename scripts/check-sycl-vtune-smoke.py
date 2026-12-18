#!/usr/bin/env python3
r"""Offline VTune xpu-offload gate (z8vx). Never launches the collector or a workload.

Lead only, Linux: use the measurement contract in docs/plans/2026-12-17-sycl-qwen-placement-review.md.
Source oneAPI, use fresh codescout scratch build ($B) and measure ($D) dirs:

  TMPDIR="${B:?}" icpx -std=c++17 -O2 -fsycl scripts/sycl-vtune-smoke.cpp -lze_loader -o "$B/smoke" || exit $?

Check load, competing processes, driver and full-boot health. Verify live B70 mapping;
set SEL and TARGET to the matching selector and VTune BDF (historically level_zero:0
and 0:4:0.0, not constants). Under global GPU.lock via scripts/sycl-lock.sh, check
scripts/sycl-host-backing.sh (<30 GiB; respect stricter guard). Monitor throughout,
stop above ~100 GiB or any fault. Run ONE authorized arm in a subshell:

  export LC_ALL=C ONEAPI_DEVICE_SELECTOR="${SEL:?}"
  bash scripts/sycl-gpu-preflight.sh "$SEL" || exit $?
  rc=0
  bash scripts/bench-guard.sh --budget 180 --log "${D:?}/guard.log" -- \
    vtune -collect xpu-offload -knob target-gpu="${TARGET:?}" -result-dir "$D/r" -- \
    "${B:?}/smoke" || rc=$?
  echo "$rc" > "$D/collect.rc"

Check backing again after 5s, kernel health, guard and exit before releasing lock.
Stop on refusal/SUSPECT/fault/nonzero, no retries. For clean collection only,
export the unmodified computing-task report (check installed version's schema):

  rr=0
  LC_ALL=C vtune -report hotspots -group-by computing-task -format csv -r "$D/r" \
    > "$D/tasks.csv" 2> "$D/report.err" || rr=$?
  echo "$rr" > "$D/report.rc"
  python3 scripts/check-sycl-vtune-smoke.py "$D/guard.log" "$D/tasks.csv" "$D/report.err" \
    --collect-rc "$(<"$D/collect.rc")" --report-rc "$rr"

For failed collection pass the same paths with --report-rc -1 (not run).
Preserve logs, version, commands, exits and report. Missing counts, transfer bytes,
unknown schemas or data loss block qualification: inspect offline, don't infer counts
from rows or directions from row order. PASS covers only these synthetic commands,
not model safety, replay, hardware utilization or speed. No model retries; distinct
workloads need approval.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

# Driver source lines aren't needed for task counts or transfer sizes. No other
# diagnostic, even for a different library, gets this exception.
DRIVER_WARNING = (
    "vtune: Warning: Cannot locate debugging information for file "
    "`/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1'."
)
# Accept only observed status lines. VTune overwrites progress with CR and
# clips the systemcollector filename; neither should hide other diagnostics.
STATUS = re.compile(
    r"vtune: (?:Collection started\. To stop the collection, either press CTRL-C or "
    r"enter from another console window: vtune -r \S+ -command stop\."
    r"|Collection stopped\.|Using result path `[^']+'"
    r"|Executing actions +(?:[0-9]{1,2}|100) %(?: "
    r"(?:Finalizing (?:results|the result)|Clearing the database|Loading raw data to the database"
    r"|Loading 'systemcollector-[\w.-]+|Loading '[\d.-]+\.trace' file"
    r"|Updating precomputed scalar metrics|Processing profile metrics and debug information"
    r"|Setting data model parameters|Resolving module symbols"
    r"|Resolving information for (?:dangling locations|`smoke'|`libze_intel_gpu\.so\.1')"
    r"|Resolving (?:bottom user stack|thread name|interrupt name) information"
    r"|Resolving call target names for dynamic code|Precomputing frequently used data"
    r"|Discarding redundant overtime data|Saving the result|Generating a report|done))? *)"
)
TRANSFER_BYTES = str(64 * 1024 * 1024)
TASK_FIELDS = {
    "Computing Task",
    "Computing Task:Total Time",
    "Computing Task:Average Time",
    "Computing Task:Average Time:Average Time",
    "Computing Task:Average Time:Median Time",
    "Computing Task:Average Time:Min Time",
    "Computing Task:Average Time:Max Time",
    "Computing Task:Instance Count",
    "Computing Task:SIMD Width",
    "Computing Task:SVM Usage Type",
    "Computing Task:Spill Memory Size",
    "Computing Task:General Register File Size",
    "Transfer Size",
    "Transfer Size:Host-to-Device",
    "Transfer Size:Device-to-Host",
    "Work Size:Global",
    "Work Size:Local",
}


def check_collection(log, rc):
    if re.search(r"(?i)\bpin\b.*(?:map|overlap)|(?:mmap|mapping).*\bpin\b", log):
        raise ValueError(f"Pin mapping collision (collect rc={rc})")
    if rc:
        raise ValueError(f"collect rc={rc}")
    stamp, _, body = log.partition("\n")
    guard = re.match(
        r"# bench-guard: VALID pci=([\da-f]{4}):([\da-f]{2}):([\da-f]{2})\.([0-7]) ",
        stamp,
    )
    if not guard:
        raise ValueError("missing or invalid guard stamp")
    domain, bus, device, function = (int(part, 16) for part in guard.groups())
    target = f"{domain}:{bus}:{device}.{function}"
    # The guard prints argv joined by spaces. Admit only the documented invocation
    # or the observed backing watchdog wrapper, never a command substring.
    command = stamp.partition(" cmd: ")[2]
    if not re.fullmatch(
        r"(?:python3 (?:\S+/)?watch\.py \S+ env LC_ALL=C )?"
        rf"vtune -collect xpu-offload -knob target-gpu={re.escape(target)} "
        r"-result-dir \S+ -- (?:\S+/)?smoke",
        command,
    ):
        raise ValueError("wrong collector, target or smoke command")
    markers = [line for line in body.splitlines() if line.startswith("vtune-smoke ")]
    if len(markers) != 3 or markers[1:] != [
        f"vtune-smoke mapped bytes={TRANSFER_BYTES}",
        "vtune-smoke verified h2d=1 kernels=2 d2h=1",
    ]:
        raise ValueError("missing, repeated or incomplete fixture")
    if (
        markers[0].lower()
        != f"vtune-smoke context pci={domain:04x}:{bus:02x}:{device:02x}.{function}"
    ):
        raise ValueError("fixture target differs from guard")
    return [line for line in body.splitlines() if line not in markers]


def check_tasks(path):
    # Both copies use the same Level Zero API. Only the directional byte
    # columns distinguish them. Require one aggregate per task and direction.
    copy = "zeCommandListAppendMemoryCopy"
    expected = {
        (copy, "1", TRANSFER_BYTES, TRANSFER_BYTES, "0"): "h2d",
        (copy, "1", TRANSFER_BYTES, "0", TRANSFER_BYTES): "d2h",
        ("VtuneSmokeIncrement", "2", "0", "0", "0"): "kernels",
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = "\t" if "\t" in stream.readline() else ","
        stream.seek(0)
        rows = csv.DictReader(stream, delimiter=delimiter, strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(TASK_FIELDS) or set(fields) != TASK_FIELDS:
            raise ValueError("coverage: unknown or ambiguous computing-task schema")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"coverage: malformed row {rows.line_num}")
            key = (
                row["Computing Task"],
                row["Computing Task:Instance Count"],
                row["Transfer Size"],
                row["Transfer Size:Host-to-Device"],
                row["Transfer Size:Device-to-Host"],
            )
            if expected.pop(key, None) is None:
                raise ValueError(f"coverage: unexpected task, count or bytes: {key}")
            # float() alone accepts Python literals such as 1_0 and padded fields.
            value = row["Computing Task:Total Time"]
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value):
                raise ValueError(f"coverage: invalid duration at row {rows.line_num}")
            duration = float(value)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"coverage: invalid duration at row {rows.line_num}")
    if expected:
        raise ValueError(f"coverage: missing {', '.join(expected.values())}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("guard_log", type=Path)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("report_err", type=Path)
    parser.add_argument("--collect-rc", required=True, type=int)
    parser.add_argument("--report-rc", required=True, type=int)
    args = parser.parse_args()
    try:
        diagnostics = check_collection(
            args.guard_log.read_text(encoding="utf-8"), args.collect_rc
        )
        if args.report_rc:
            raise ValueError(f"report rc={args.report_rc}")
        diagnostics.extend(args.report_err.read_text(encoding="utf-8").splitlines())
        for line in diagnostics:
            if line and line != DRIVER_WARNING and not STATUS.fullmatch(line):
                raise ValueError(f"collector/report diagnostic: {line}")
        check_tasks(args.tasks)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    print("PASS: synthetic mapping and task coverage only (h2d=1 kernels=2 d2h=1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

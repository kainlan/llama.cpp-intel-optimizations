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
Preserve logs, version, commands, exits and report. Missing task counts, directions,
unknown schemas or data loss block qualification: inspect offline, don't infer counts
from rows. PASS covers only these synthetic commands, not model safety, replay,
hardware utilization or speed. No model retries; distinct workloads need approval.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path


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
    if f" -collect xpu-offload -knob target-gpu={target} " not in stamp:
        raise ValueError("wrong collector or target")
    markers = [line for line in body.splitlines() if line.startswith("vtune-smoke ")]
    if len(markers) != 3 or markers[1:] != [
        "vtune-smoke mapped bytes=67108864",
        "vtune-smoke verified h2d=1 kernels=2 d2h=1",
    ]:
        raise ValueError("missing, repeated or incomplete fixture")
    if (
        markers[0].lower()
        != f"vtune-smoke context pci={domain:04x}:{bus:02x}:{device:02x}.{function}"
    ):
        raise ValueError("fixture target differs from guard")
    return body


def check_tasks(path):
    counts = {"h2d": 0, "kernels": 0, "d2h": 0}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = "\t" if "\t" in stream.readline() else ","
        stream.seek(0)
        rows = csv.DictReader(stream, delimiter=delimiter, strict=True)
        fields = rows.fieldnames or []
        if len(set(fields)) != len(fields) or "Computing Task" not in fields:
            raise ValueError("coverage: missing or ambiguous task header")
        count_cols = {"Computing Task:Count", "Computing Task Count"}.intersection(
            fields
        )
        time_cols = {"Computing Task:Total Time", "GPU Time"}.intersection(fields)
        if len(count_cols) != 1 or len(time_cols) != 1:
            raise ValueError("coverage: need unambiguous task counts and device times")
        count_col, time_col = count_cols.pop(), time_cols.pop()
        loss_cols = [
            name for name in fields if re.search(r"(?i)drop|lost|loss|overflow", name)
        ]
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"coverage: malformed row {rows.line_num}")
            if any(row[name].strip() != "0" for name in loss_cols):
                raise ValueError(
                    f"coverage: nonzero or unknown loss at row {rows.line_num}"
                )
            task = row["Computing Task"].strip()
            if re.search(r"\bVtuneSmokeIncrement\b", task):
                key = "kernels"
            elif re.fullmatch(r"(?:memcpy|memory copy) (H2D|D2H)", task, re.IGNORECASE):
                key = task[-3:].lower()
            else:
                raise ValueError(f"coverage: unexpected task {task!r}")
            count = row[count_col].strip()
            try:
                duration = float(row[time_col])
            except ValueError:
                duration = math.nan
            if (
                not re.fullmatch(r"[1-9][0-9]*", count)
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError(f"coverage: invalid count or duration for {task}")
            counts[key] += int(count)
    if counts != {"h2d": 1, "kernels": 2, "d2h": 1}:
        raise ValueError(f"coverage mismatch: {counts}")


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
        body = check_collection(
            args.guard_log.read_text(encoding="utf-8"), args.collect_rc
        )
        if args.report_rc:
            raise ValueError(f"report rc={args.report_rc}")
        diagnostics = body + "\n" + args.report_err.read_text(encoding="utf-8")
        bad = re.search(
            r"(?im)^.*(?:warning:|error:|failed|dropped|lost|loss|overflow|truncat|non-?zero|"
            r"(?:exit|return)(?:ed)?(?: with)?(?: code| status)?[:= (]+[-+]?[1-9]).*$",
            diagnostics,
        )
        if bad:
            raise ValueError(f"collector/report diagnostic: {bad.group()}")
        check_tasks(args.tasks)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    print("PASS: synthetic mapping and task coverage only (h2d=1 kernels=2 d2h=1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

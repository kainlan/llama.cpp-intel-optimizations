#!/usr/bin/env python3
"""Offline guard and computing-task fixtures. No oneAPI or device needed."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).with_name("check-sycl-vtune-smoke.py")
LOG = """# bench-guard: VALID pci=0000:04:00.0 card=/sys/class/drm/card0 cmd: vtune -collect xpu-offload -knob target-gpu=0:4:0.0 -result-dir r -- smoke
vtune-smoke context pci=0000:04:00.0
vtune-smoke mapped bytes=67108864
vtune-smoke verified h2d=1 kernels=2 d2h=1
"""
DRIVER_WARNING = (
    "vtune: Warning: Cannot locate debugging information for file "
    "`/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1'."
)
# xpu-offload hotspots grouped by computing-task. Both copies have the same name.
TASKS = (
    "Computing Task\tComputing Task:Total Time\tComputing Task:Average Time\t"
    "Computing Task:Average Time:Average Time\tComputing Task:Average Time:Median Time\t"
    "Computing Task:Average Time:Min Time\tComputing Task:Average Time:Max Time\t"
    "Computing Task:Instance Count\tComputing Task:SIMD Width\tComputing Task:SVM Usage Type\t"
    "Computing Task:Spill Memory Size\tComputing Task:General Register File Size\t"
    "Transfer Size\tTransfer Size:Host-to-Device\tTransfer Size:Device-to-Host\t"
    "Work Size:Global\tWork Size:Local\n"
)
H2D = (
    "zeCommandListAppendMemoryCopy\t0.002626\t0.002626\t0.002626\t0.002626\t0.002626\t0.002626\t"
    "1\t\t\t0\t0\t67108864\t67108864\t0\t\t\n"
)
D2H = (
    "zeCommandListAppendMemoryCopy\t0.002466\t0.002466\t0.002466\t0.002466\t0.002466\t0.002466\t"
    "1\t\t\t0\t0\t67108864\t0\t67108864\t\t\n"
)
INCREMENT = (
    "VtuneSmokeIncrement\t0.001339\t0.000669\t0.000669\t0.000669\t0.000655\t0.000684\t"
    "2\t32\t\t0\t128\t0\t0\t0\t16777216\t1024\n"
)
EXPORT = TASKS + H2D + D2H + INCREMENT


class GateTest(unittest.TestCase):
    def check(
        self,
        expected,
        log=LOG,
        report=EXPORT,
        collect_rc=0,
        report_rc=0,
        diagnostics="",
    ):
        with tempfile.TemporaryDirectory() as tmp:
            files = [
                Path(tmp) / name for name in ("guard.log", "tasks.csv", "report.err")
            ]
            for path, data in zip(files, (log, report, diagnostics)):
                path.write_text(data, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    CHECK,
                    *files,
                    "--collect-rc",
                    str(collect_rc),
                    "--report-rc",
                    str(report_rc),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(
            result.returncode, 0 if expected == "PASS" else 1, result.stderr
        )
        self.assertIn(expected, result.stdout + result.stderr)

    def test_xpu_offload(self):
        self.check(
            "PASS",
            log=LOG
            + "vtune: Executing actions 21 % Resolving module symbols  \r"
            + DRIVER_WARNING
            + "\r",
            diagnostics="vtune: Using result path `/dir/r'\n\rvtune: Executing actions 100 % done   \r",
        )
        self.check("PASS", report=TASKS + INCREMENT + D2H + H2D)
        self.check("PASS", report=EXPORT.replace("\t", ","))

    def test_guard_command(self):
        wrapped = LOG.replace(
            "cmd: vtune", "cmd: python3 /tmpdir/watch.py /logs/run env LC_ALL=C vtune"
        ).replace("-- smoke", "-- /build/smoke")
        self.check("PASS", log=wrapped)
        for bad in (
            LOG.replace("cmd: vtune", "cmd: echo vtune"),
            LOG.replace("-- smoke", "-- /usr/bin/true"),
            LOG.replace("-- smoke", "-- smoke extra"),
            wrapped.replace("watch.py", "other.py"),
            wrapped.replace("LC_ALL=C vtune", "LC_ALL=C echo vtune"),
            wrapped.replace("/build/smoke", "/build/not-smoke"),
        ):
            with self.subTest(log=bad):
                self.check("collector", log=bad)

    def test_exact_driver_diagnostic(self):
        for diagnostic in (
            DRIVER_WARNING.replace("libze_intel_gpu.so.1", "smoke"),
            DRIVER_WARNING + " More details",
            DRIVER_WARNING + "\rvtune: Warning: incomplete collection",
            "vtune: Error: collection failed\n" + DRIVER_WARNING,
            "vtune: Warning: trace data lost",
            "VTUNE: WARNING [123]: incomplete trace",
            "vtune: Fatal: could not save events",
            "vtune: Trace data incomplete",
            "Samples missed: 3",
            "vtune: Executing actions 50 % Generating a report: dropped samples",
            "Application terminated by signal 9",
            "# bench-guard: SUSPECT",
            "vtune: Unknown diagnostic",
        ):
            with self.subTest(diagnostic=diagnostic):
                self.check(
                    "diagnostic",
                    log=LOG + DRIVER_WARNING + "\n",
                    diagnostics=diagnostic,
                )

    def test_transfer_coverage(self):
        for bad in (
            EXPORT.replace(
                "Transfer Size:Host-to-Device", "Transfer Size:Device-to-Host"
            ),
            EXPORT.replace("Transfer Size:Device-to-Host", "Transfer Size:Unknown"),
            EXPORT.replace("Transfer Size\t", "Computing Task:Count\t"),
            EXPORT.replace("67108864", "4096", 1),
            EXPORT.replace("67108864", "4096"),
            EXPORT.replace("67108864\t67108864\t0", "67108864\t67108864\t1"),
            EXPORT.replace("67108864\t0\t67108864", "67108864\t0\t"),
            EXPORT.replace("67108864\t0\t67108864", "67108864\t0\t67108863"),
            EXPORT.replace("128\t0\t0\t0", "128\t1\t1\t0"),
            EXPORT.replace("\t2\t32", "\t1\t32"),
            EXPORT.replace("zeCommandListAppendMemoryCopy", "Memcpy H2D", 1),
            EXPORT.replace("VtuneSmokeIncrement", "not VtuneSmokeIncrement"),
            TASKS + H2D + H2D + INCREMENT,
            TASKS + D2H + D2H + INCREMENT,
        ):
            with self.subTest(report=bad):
                self.check("coverage", report=bad)

    def test_pin(self):
        error = "E: Application mmap overlaps an existing Pin mapping\n"
        self.check(
            "mapping",
            log=LOG.split("vtune-smoke mapped")[0] + error,
            collect_rc=4,
            report="",
        )
        self.check("mapping", log=LOG + error)

    def test_lifecycle(self):
        self.check("guard", log=LOG.replace("VALID", "SUSPECT"))
        self.check("target", log=LOG.replace("0:4:0.0", "0:9:0.0"))
        self.check(
            "target", log=LOG.replace("context pci=0000:04", "context pci=0000:09")
        )
        self.check(
            "fixture", log=LOG.split("vtune-smoke")[0]
        )  # /usr/bin/true is not a probe
        self.check("fixture", log=LOG.replace("67108864", "4096"))
        self.check("fixture", log=LOG + LOG)
        self.check("collect", collect_rc=4)
        self.check("report", report_rc=2)
        self.check("diagnostic", log=LOG + "Application exit code: 127\n")
        self.check(
            "diagnostic", log=LOG + "Application returned non-zero exit code (127)\n"
        )
        self.check("diagnostic", log=LOG + "Dropped samples: 1\n")
        self.check("diagnostic", diagnostics="Trace data loss detected\n")
        self.check("diagnostic", diagnostics="vtune: Warning: trace data lost\n")

    def test_coverage(self):
        for bad in (
            "",
            TASKS,
            TASKS + INCREMENT,
            TASKS + H2D + D2H,
            # The old mock-only schema cannot prove transferred bytes.
            (
                "Computing Task,Computing Task:Count,Computing Task:Total Time\n"
                "'mock'::VtuneSmokeIncrement,2,0.001\nMemcpy H2D,1,0.003\nMemcpy D2H,1,0.003\n"
            ),
            EXPORT.replace("Computing Task:SIMD Width", "Computing Task Count"),
            EXPORT.replace("Computing Task:SIMD Width", "Dropped Samples"),
            EXPORT.replace("Increment", "IncrementOther"),
            EXPORT.replace("Instance Count", "Time"),
            EXPORT.replace("\t2\t32", "\t2.5\t32"),
            EXPORT + INCREMENT,
            EXPORT.replace("0.001339", "nan"),
            EXPORT.replace("0.001339", "1_0"),
            EXPORT.replace("0.001339", " 1 "),
            EXPORT.replace("0.001339", "1e999"),
            EXPORT.replace("0.002626", "0"),
            EXPORT + "truncated\n",
        ):
            with self.subTest(report=bad):
                self.check("coverage", report=bad)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Fake guard and computing-task exports only. No oneAPI or device needed."""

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
HEADER = "Computing Task,Computing Task:Count,Computing Task:Total Time\n"
KERNEL = "'mock'::VtuneSmokeIncrement,2,0.001\n"
COPIES = "Memcpy H2D,1,0.003\nMemcpy D2H,1,0.003\n"
REPORT = HEADER + KERNEL + COPIES


class GateTest(unittest.TestCase):
    def check(
        self,
        expected,
        log=LOG,
        report=REPORT,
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

    def test_exact_coverage(self):
        self.check("PASS")
        self.check("PASS", report=REPORT.replace(",", "\t"))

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
            HEADER,
            HEADER + KERNEL,
            HEADER + COPIES,
            REPORT.replace("H2D", "D2H"),
            REPORT.replace("Count", "Count,Computing Task Count").replace(
                ",0.", ",0,0."
            ),
            REPORT.replace("Count", "Count,Dropped Samples").replace(",0.", ",1,0."),
            REPORT.replace("Increment", "IncrementOther"),
            REPORT.replace("Count", "Time"),
            REPORT.replace(",2,", ",1,"),
            REPORT.replace(",2,", ",2.5,"),
            REPORT + KERNEL,
            REPORT.replace("0.001", "nan"),
            REPORT.replace("0.003", "0"),
            REPORT + "truncated\n",
        ):
            with self.subTest(report=bad):
                self.check("coverage", report=bad)


if __name__ == "__main__":
    unittest.main()

"""Reject ordinary dispatcher/llama DSOs and duplicate embedded SYCL implementations."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys


def run(*args: str) -> str:
    completed = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({completed.returncode}):\n{completed.stdout}")
    return completed.stdout


def audit(binary_arg: str) -> None:
    binary = pathlib.Path(binary_arg)
    if not binary.is_file():
        raise RuntimeError(f"private carrier binary does not exist: {binary}")

    dependencies = run("ldd", str(binary))
    # Check transitive dependencies too. The ordinary dispatcher or llama
    # closure is forbidden even when libggml-sycl cannot be resolved.
    ordinary = re.search(
        r"(?:^|[/\s])(lib(?:ggml(?:-sycl)?|llama(?:-common)?)(?:\.so(?:\.[^\s]+)?)?)(?:\s|$)",
        dependencies)
    if ordinary:
        raise RuntimeError(
            f"{binary} loads ordinary {ordinary[1]} beside its embedded backend:\n{dependencies}")
    if "=> not found" in dependencies:
        raise RuntimeError(f"{binary} has unresolved dependencies:\n{dependencies}")

    symbols = run("nm", "-C", "--defined-only", str(binary))
    for symbol in ("g_tp_device1_worker", "ggml_backend_sycl_reg"):
        definitions = re.findall(rf"^[0-9a-fA-F]+\s+[A-Z]\s+{symbol}$", symbols, re.MULTILINE)
        if len(definitions) != 1:
            raise RuntimeError(
                f"{binary} must contain exactly one {symbol} definition; "
                f"found {len(definitions)}:\n" + "\n".join(definitions))

    print(f"PASS {binary}: no ordinary ggml/llama closure; one embedded SYCL backend")


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} BINARY...", file=sys.stderr)
        return 2
    try:
        for binary in sys.argv[1:]:
            audit(binary)
    except (OSError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

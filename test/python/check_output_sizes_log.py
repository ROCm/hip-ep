#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Run a command or inspect logs and fail on unexpected VerifyOutputSizes warnings."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

WARNING_MARKER = "VerifyOutputSizes"


def find_warning_lines(text: str, marker: str = WARNING_MARKER) -> list[str]:
    """Return all lines containing *marker*."""
    return [line for line in text.splitlines() if marker in line]


def run_and_check(
    cmd: list[str],
    log_path: Path | None = None,
    marker: str = WARNING_MARKER,
) -> int:
    """Run *cmd*, capture combined stdout/stderr, and fail on non-zero exit or *marker*."""
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = proc.stdout or ""
    if output:
        sys.stdout.write(output)
        if not output.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")

    warnings = find_warning_lines(output, marker)
    if warnings:
        sys.stderr.write(
            f"[ERROR] Unexpected {marker} warning(s) detected ({len(warnings)}):\n"
        )
        for line in warnings:
            sys.stderr.write(f"  {line}\n")
        sys.stderr.flush()
        return proc.returncode if proc.returncode != 0 else 1

    return proc.returncode


def check_log_files(paths: list[Path], marker: str = WARNING_MARKER) -> int:
    """Inspect existing log files and return 1 if any contains *marker*."""
    rc = 0
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        warnings = find_warning_lines(text, marker)
        if warnings:
            sys.stderr.write(
                f"[ERROR] Unexpected {marker} warning(s) in {path} ({len(warnings)}):\n"
            )
            for line in warnings:
                sys.stderr.write(f"  {line}\n")
            rc = 1
    sys.stderr.flush()
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional path to write combined stdout/stderr when wrapping a command.",
    )
    parser.add_argument(
        "--check-logs",
        type=Path,
        nargs="+",
        default=None,
        help="Inspect one or more existing log files for VerifyOutputSizes warnings.",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to run (prefix with '--').",
    )
    args = parser.parse_args(argv)

    if args.check_logs:
        return check_log_files(args.check_logs)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide either --check-logs or a command after '--'.")
    return run_and_check(cmd, log_path=args.log)


if __name__ == "__main__":
    raise SystemExit(main())

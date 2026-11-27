#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Nothing that builds or runs passes reads the process environment.

usage: test_no_environment_reads.py <repository root>

Hardware and options reach a pass only as parameters. A pass that reads the
environment itself is the shortcut that makes passes depend on settings nobody
handed them, so the only places allowed to read behaviour-changing variables
are front ends: the compiler driver and the pass registry, which translate
them into options before anything is built. The debug and timing channel
(COMPILER_DEBUG_LOG and friends) is a separate mechanism and not checked here.
"""

import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])

# Where passes, conversions, targets and the orchestrator live.
CHECKED = [
    "lib/Dialect",
    "lib/Conversion",
    "lib/Target",
    "lib/HipDNNGraph",
    "include/hip/Dialect",
    "include/hip/Conversion",
    "include/hip/Target",
    "lib/Compiler/Orchestrator.cpp",
    "include/hip/Compiler/Orchestrator.h",
]

# Front ends: they read the environment so that nothing behind them has to.
ALLOWED = {
    # The registry builds pipelines by name for hip-mlir-opt and
    # HIPDNN_EP_PIPELINE, with no driver in front of them.
    "lib/Dialect/Transforms/PipelineRegistration.cpp",
}

READ = re.compile(
    r"\b(std::)?getenv\b|GetEnvironmentVariable|\bhip_get_env\b|"
    r"\bhip_env_is_on\b|\bhip_env_lookup\b")


def sources(entry):
    path = ROOT / entry
    if path.is_file():
        yield path
    else:
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.suffix in {".cpp", ".h", ".inc", ".td"}:
                yield p


def main():
    problems = []
    for entry in CHECKED:
        for path in sources(entry):
            rel = path.relative_to(ROOT).as_posix()
            if rel in ALLOWED:
                continue
            for number, line in enumerate(
                    path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if READ.search(line):
                    problems.append(f"{rel}:{number}: {line.strip()}")
    for p in problems:
        print("FAIL environment read outside a front end:", p)
    stale = [a for a in ALLOWED if not (ROOT / a).is_file()]
    for a in stale:
        print("FAIL allowed front end no longer exists:", a)
    count = sum(1 for e in CHECKED for _ in sources(e))
    print(f"checked {count} files: " +
          ("PASSED" if not problems and not stale else "FAILED"))
    return 1 if problems or stale else 0


if __name__ == "__main__":
    sys.exit(main())

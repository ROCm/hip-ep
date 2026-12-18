#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run the native ABI test and reject silent execution through an old route."""

import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: native_route_check.py TEST_EXECUTABLE CACHE_DIRECTORY")
    env = os.environ.copy()
    env["HIPEP_BACKEND_LOG"] = "1"
    result = subprocess.run(
        [str(Path(sys.argv[1]).resolve()), sys.argv[2]],
        env=env,
        capture_output=True,
        text=True,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode:
        return result.returncode
    routes = re.findall(
        r"hipep_q40 route=matmul_nbits[^\r\n]*cache=(prepared|reuse)", result.stderr
    )
    if routes.count("prepared") != 2 or routes.count("reuse") != 2:
        print(
            "Q40_ROUTE_FAIL: expected two prepared weights and their first reuses",
            file=sys.stderr,
        )
        return 2
    print("Q40_ROUTE_PASS: ABI7 outputs, one preparation per weight, cross-M reuse")
    return 0


if __name__ == "__main__":
    sys.exit(main())

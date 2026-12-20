#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run the Q8_0/Q4_K native ABI test and check the route log.

Requires one preparation and one logged reuse per prepared weight (Q8_0 and
Q4_K), no decline, and no prepared-cache line for the Q5_1 control, so a
numerically correct run through an old route is not accepted.
"""

import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: prepared_route_check.py TEST_EXECUTABLE CACHE_DIRECTORY"
        )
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
    lines = re.findall(
        r"hipep_ggml_prepared format=(\w+) route=(\w+)[^\r\n]*cache=(\w+)",
        result.stderr,
    )
    expected = {
        ("q8_0", "matmul_nbits_u8"): {"prepared": 1, "reuse": 1},
        ("q4_k", "matmul_nbits_u4_affine"): {"prepared": 1, "reuse": 1},
    }
    seen = {}
    for fmt, route, cache in lines:
        seen.setdefault((fmt, route), {}).setdefault(cache, 0)
        seen[(fmt, route)][cache] += 1
    if seen != expected:
        print(f"PREPARED_ROUTE_FAIL: expected {expected}, got {seen}", file=sys.stderr)
        return 2
    print(
        "PREPARED_ROUTE_PASS: ABI7 outputs; Q8_0/Q4_K prepared once and "
        "reused across M; Q5_1 control stayed native"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

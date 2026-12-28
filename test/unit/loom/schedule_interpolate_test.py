#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check the packed schedule interpolation rules (schedule_interpolate.py)."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

A, B, C = {"layout": "square32"}, {"layout": "square64"}, {"layout": "row"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "schedules", type=Path, help="lib/Loom/Ops/MatmulPacked/Schedules/generator"
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.schedules))
    from schedule_interpolate import (
        agreement,
        lookup,
        predict,
        shape_schedules,
        select,
    )
    from schedule_generate import M_CAP
    from schedule_table import DEFAULT, M_LIMIT, midpoint_ranges

    # Boundaries at floor(sqrt(m_i * m_i+1)); the built-in schedule's
    # ranges are left out; the largest M's choice holds above it.
    ranges = midpoint_ranges({1: A, 2: DEFAULT, 8: B, 32: C})
    assert ranges == [(1, 1, A), (5, 16, B), (17, M_LIMIT, C)], ranges
    assert lookup(ranges, 3) is DEFAULT and lookup(ranges, 16) == B
    assert lookup(ranges, 100000) == C

    small, large = (1024, 1024), (8192, 8192)
    schedules = {small: [(1, M_LIMIT, A)], large: [(1, M_LIMIT, B)]}
    # A listed shape uses its own schedule.
    assert predict("nearest", large, 4, schedules) == B
    # Nearest in (log N, log K): 2048 is one doubling from 1024, two from 8192.
    assert predict("nearest", (2048, 2048), 4, schedules) == A
    # Equidistant shapes resolve to the smaller (N, K).
    tied = {(1024, 2048): [(1, M_LIMIT, A)], (4096, 2048): [(1, M_LIMIT, B)]}
    assert predict("nearest", (2048, 2048), 4, tied) == A
    # Work per row counts twice: (8192, 128) has small's N*K but large's N.
    assert predict("flops", (8192, 128), 4, schedules) == A
    # majority3: the most common choice of the three nearest; ties to nearest.
    three = {(1024, 1024): [(1, 9, A)], (2048, 2048): [(1, 9, B)], (512, 512): []}
    assert predict("majority3", (1024, 1024 + 1), 4, three) == A
    three[(512, 512)] = [(1, 9, B)]
    assert predict("majority3", (1024, 1024 + 1), 4, three) == B
    assert predict("default", (1, 1), 4, schedules) is DEFAULT

    # Forwarding with a margin: the nearest listed shape (every measured
    # shape), restricted to its forwarded ranges; a listed shape keeps all of
    # its own.
    profile = {
        "configs": [A, B, C],
        "groups": [
            {
                "n": small[0],
                "k": small[1],
                "ranges": [[1, 1, 2], [4, 4, 0, 0], [10, M_CAP, 1]],
            },
            {"n": large[0], "k": large[1], "ranges": []},
        ],
    }
    listed, forwarded = shape_schedules(profile)

    def nearest(shape, m):
        return predict("nearest", shape, m, listed, forwarded)

    assert nearest(small, 4) == A
    assert nearest(small, 5) is DEFAULT
    assert nearest((2048, 2048), 4) is DEFAULT
    assert nearest((2048, 2048), 1) == C
    assert nearest((2048, 2048), M_CAP) == B
    assert nearest((2048, 2048), M_CAP + 1) is DEFAULT
    assert nearest((32, 1024), 12) is DEFAULT  # square64 requires N >= 64
    assert nearest((1024, 1056), 12) == B  # valid receiving K for short blocks
    assert nearest(large, 12) is DEFAULT
    assert nearest((6144, 6144), 12) is DEFAULT  # closest group is empty
    assert predict("nearest", small, 12, {}) is DEFAULT

    # Selection: within 0.1% is a tie, won by agreement, then RULES order.
    results = [
        {"rule": "nearest", "score": 1.0301, "agreement": 0.69},
        {"rule": "majority3", "score": 1.0299, "agreement": 0.68},
        {"rule": "flops", "score": 1.05, "agreement": 0.99},
    ]
    assert select(results) == "nearest"
    results[0]["score"] = 1.04
    assert select(results) == "majority3"

    # A tiebreak table without entries compares nothing: it is an error.
    empty = {"policies": {"p": {"configs": [], "groups": []}}}
    try:
        agreement(empty, "p", "nearest")
    except SystemExit:
        pass
    else:
        raise AssertionError("agreement with no entries passed")

    # Every requested encoding must be measured.
    record = {
        "policy": "packed_matmul.f32_io.f16_operands.accum_f32.tree",
        "encoding": "q4_K",
        "m": 1,
        "n": 4096,
        "k": 4096,
        "config": C,
        "median_us": 10.0,
        "default": True,
    }
    with tempfile.TemporaryDirectory() as tmp:
        measurements = Path(tmp) / "m.jsonl"
        measurements.write_text(json.dumps(record) + "\n")
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(args.schedules / "schedule_interpolate.py"),
                str(measurements),
                "--encoding",
                "q4_K",
                "q6_K",
                "--epsilon",
                "0.03",
            ],
            capture_output=True,
            text=True,
        )
    assert result.returncode and "no measurements for encoding q6_K" in result.stderr, (
        result.stderr
    )
    print("schedule interpolate: ok")


if __name__ == "__main__":
    main()

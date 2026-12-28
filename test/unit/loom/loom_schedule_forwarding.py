#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check that the packed compiler serves unlisted shapes by the frozen rule.

1. For many (N, K), nearestScheduleGroup() (C++) must pick the same table
   group as schedule_interpolate.py's "nearest" rule, on the shipped tables.
2. Compiling an unlisted shape must use the nearest group's M ranges: its
   grid function compares the row count with that group's range bounds.
   The schedule is format-blind, so this holds for every encoding tried.
3. A group with FP32 ranges marked not forwarded (schedule_generate.py
   --forward-margin) is still the nearest group, and the forwarded schedule
   calls its forward_choice function; a mark other than 0 is rejected.
4. An unlisted shape whose nearest group has no ranges (the built-in
   schedule won at every measured M) compiles with the built-in schedule.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

F16 = "packed_matmul.f16_f32_f16.tree"
F32 = "packed_matmul.f32_io.f16_operands.accum_f32.tree"
# No shipped table has FP16 entries, so FP16 forwarding runs on a synthetic
# table with the gfx1201 FP32 group shapes (synthetic_f16_table).
CASES = [("gfx1151", "f32"), ("synthetic", "f16"), ("gfx1201", "f32")]
# (GGUF type id, block elements, block bytes): Q4_K, Q8_0 and Q4_0.
ENCODINGS = [(12, 256, 144), (8, 32, 34), (2, 32, 18)]


def shapes(listed):
    """Listed shapes, exact ties between pairs of them, and a log grid."""
    points = set(listed)
    ordered = sorted(listed)
    for (n1, k1), (n2, k2) in zip(ordered, ordered[1:]):
        if n1 * n2 > 0 and k1 == k2:
            points.add((int((n1 * n2) ** 0.5), k1))
    for i in range(24):
        for j in range(16):
            points.add((int(2 ** (i * 0.75)), int(32 * 2 ** (j * 0.75))))
    return sorted(points)


def synthetic_f16_table(schedule_dir, directory):
    """An FP16 table with one-column-per-wave ranges at the gfx1201 FP32
    group shapes, written to |directory|."""
    source = json.loads((schedule_dir / "gfx1201.lut.json").read_text())
    shapes = [(g["n"], g["k"]) for g in source["policies"][F32]["groups"]]
    table = dict(source)
    table["policies"] = {
        F16: {
            "configs": [{"columns_per_wave": 1}],
            "groups": [{"n": n, "k": k, "ranges": [[1, 1, 0]]} for n, k in shapes],
        },
        F32: {"configs": [], "groups": []},
    }
    path = Path(directory) / "synthetic-f16.lut.json"
    path.write_text(json.dumps(table))
    return path


def check_marked(tool, table_path, distance, ranked):
    """Mark one more FP32 range not forwarded: shapes nearest to its group
    still forward to it, through its forward_choice function. Every group
    with a marked range is partial."""
    table = json.loads(table_path.read_text())
    groups = table["policies"][F32]["groups"]
    marked, unmarked = next((g, r) for g in groups for r in g["ranges"] if len(r) == 3)
    unmarked.append(0)
    partial_groups = {
        (g["n"], g["k"]) for g in groups if any(len(r) == 4 for r in g["ranges"])
    }
    listed = [(g["n"], g["k"]) for g in groups]
    points = [p for p in shapes(listed) if p not in listed]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "table.lut.json"
        path.write_text(json.dumps(table))
        result = subprocess.run(
            [tool, path, "f32"],
            input="".join(f"{n} {k}\n" for n, k in points),
            capture_output=True,
            text=True,
            check=True,
        )
        partial = 0
        for (n, k), line in zip(points, result.stdout.splitlines()):
            neighbor = ranked((n, k), listed, distance)[0]
            suffix = " partial" if neighbor in partial_groups else ""
            assert line == f"{n} {k} -> {neighbor[0]} {neighbor[1]}{suffix}", line
            partial += neighbor == (marked["n"], marked["k"])
        assert partial, "no unlisted shape forwards to the marked group"
        unmarked[3] = 1
        path.write_text(json.dumps(table))
        result = subprocess.run(
            [tool, path, "f32"], input="1 256\n", capture_output=True, text=True
        )
        assert result.returncode == 1 and "malformed" in result.stderr, result.stderr
    print(
        f"marked group ({marked['n']}, {marked['k']}): {partial} shapes forward to it"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument(
        "--generator",
        type=Path,
        required=True,
        help="lib/Loom/Ops/MatmulPacked/Schedules/generator",
    )
    parser.add_argument(
        "--schedule-dir",
        type=Path,
        required=True,
        help="the shipped tables (HIP_EP_LOOM_SCHEDULE_DIR)",
    )
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.generator))
    from schedule_interpolate import _nearest_distance, _ranked

    scratch = tempfile.mkdtemp(prefix="loom-forwarding-")
    for processor, storage in CASES:
        if processor == "synthetic":
            table_path = synthetic_f16_table(args.schedule_dir, scratch)
        else:
            table_path = args.schedule_dir / f"{processor}.lut.json"
        table = json.loads(table_path.read_text())
        policy = F16 if storage == "f16" else F32
        groups = table["policies"][policy]["groups"]
        listed = [(g["n"], g["k"]) for g in groups]
        # Groups with ranges marked not forwarded forward through their
        # forward functions (the tool's " partial").
        partial = {
            (g["n"], g["k"]) for g in groups if any(len(r) == 4 for r in g["ranges"])
        }
        points = shapes(listed)
        result = subprocess.run(
            [args.tool, table_path, storage],
            input="".join(f"{n} {k}\n" for n, k in points),
            capture_output=True,
            text=True,
            check=True,
        )
        for (n, k), line in zip(points, result.stdout.splitlines()):
            if (n, k) in listed:
                expected = f"{n} {k} listed-or-none"
            else:
                neighbor = _ranked((n, k), listed, _nearest_distance)[0]
                suffix = " partial" if neighbor in partial else ""
                expected = f"{n} {k} -> {neighbor[0]} {neighbor[1]}{suffix}"
            assert line == expected, (processor, line, expected)
        print(f"{processor} {storage}: {len(points)} shapes agree")

    check_marked(
        args.tool, args.schedule_dir / "gfx1151.lut.json", _nearest_distance, _ranked
    )

    # Compile an unlisted F32 shape on gfx1151 from a relocated package; a
    # package built without gfx1151 cannot compile with its table.
    targets = json.loads((args.package / "toolchain.json").read_text())["targets"]
    if "gfx1151" not in targets:
        print(f"package targets {targets}: compiling with the gfx1151 table skipped")
        return

    table = json.loads((args.schedule_dir / "gfx1151.lut.json").read_text())
    groups = {(g["n"], g["k"]): g["ranges"] for g in table["policies"][F32]["groups"]}
    shape = (4000, 4352)
    assert shape not in groups
    neighbor = _ranked(shape, list(groups), _nearest_distance)[0]
    # Ranges marked not forwarded (a fourth element) serve only their shape.
    bounds = {r[0] for r in groups[neighbor] if len(r) == 3 and r[0] > 1}
    assert bounds, f"{neighbor} forwards no range above M = 1"
    with tempfile.TemporaryDirectory(prefix="hip loom forwarding ") as tmp:
        prefix = Path(tmp)
        (prefix / "bin").mkdir()
        driver = shutil.copy2(args.driver, prefix / "bin" / args.driver.name)
        shutil.copytree(args.package, prefix / "share/hip-ep/loom")
        for code, elements, block_bytes in ENCODINGS:
            out = prefix / f"out-{code}"
            out.mkdir()
            subprocess.run(
                [driver, "gfx1151", "f32"]
                + [str(v) for v in (code, *shape, elements, block_bytes, 40)]
                + [out],
                check=True,
                capture_output=True,
            )
            grid = (out / "grid.mlir").read_text()
            constants = {
                int(c) for c in re.findall(r"llvm.mlir.constant\((\d+) : i64\)", grid)
            }
            # The host compares the row count with each lower bound, possibly
            # canonicalized to a strict comparison with the bound minus one.
            absent = sorted(
                b for b in bounds if b not in constants and b - 1 not in constants
            )
            assert not absent, (code, absent, sorted(constants))
        print(f"unlisted {shape} uses {neighbor}'s M ranges for types {ENCODINGS}: ok")

        # A shape whose nearest group has no ranges (the built-in schedule
        # won at every measured M) keeps the built-in schedule: no forwarding
        # library, so nothing calls the group's undefined functions.
        empty = sorted(s for s, ranges in groups.items() if not ranges)
        assert empty, "the gfx1151 FP32 table lists no shape without ranges"
        near = next(
            (n + 2, k)
            for n, k in empty
            if (n + 2, k) not in groups
            and _ranked((n + 2, k), list(groups), _nearest_distance)[0] == (n, k)
        )
        out = prefix / "out-empty"
        out.mkdir()
        subprocess.run(
            [driver, "gfx1151", "f32", "12", *map(str, near), "256", "144", "40", out],
            check=True,
            capture_output=True,
        )
        print(f"unlisted {near} next to a group without ranges compiles: ok")


if __name__ == "__main__":
    main()

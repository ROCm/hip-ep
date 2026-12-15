#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reject malformed build-time schedule inputs before emitting any library, and
emit one format-blind FP16 and FP32 preference library per processor."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def tabulate(rows):
    """Schema 4 profile with one single-row range per exact record."""
    keys = ("m", "k", "n")
    configs, groups = [], []
    for row in rows:
        config = {k: v for k, v in row.items() if k not in keys}
        if config not in configs:
            configs.append(config)
        groups.append(
            {
                "n": row["n"],
                "k": row["k"],
                "ranges": [[row["m"], row["m"], configs.index(config)]],
            }
        )
    return {"configs": configs, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    args = parser.parse_args()
    f16 = "packed_matmul.f16_f32_f16.tree"
    f32 = "packed_matmul.f32_io.f16_operands.accum_f32.tree"
    key = {"m": 1, "k": 256, "n": 65}
    row = {**key, "layout": "block_pair"}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        table = work / "input.json"
        output = work / "libraries"
        command = [
            sys.executable,
            "-B",
            args.generator,
            table,
            "--processor",
            "gfx1151",
            "--output-dir",
            output,
        ]
        # One FP16 and one FP32 library, linked for every encoding.
        expected = {"gfx1151_f16.loom", "gfx1151_f32.loom"}

        def check(profiles, diagnostic=None, target="gfx1151"):
            table.write_text(
                json.dumps(
                    {
                        "schema_version": 4,
                        "target": target,
                        "provenance": {},
                        "policies": {
                            policy: tabulate(rows) if isinstance(rows, list) else rows
                            for policy, rows in profiles.items()
                        },
                    }
                )
            )
            if output.exists():
                for path in output.iterdir():
                    path.unlink()
            result = subprocess.run(command, capture_output=True, text=True)
            if diagnostic is None:
                result.check_returncode()
                written = {p.name for p in output.iterdir() if p.stat().st_size}
                if written != expected:
                    raise AssertionError(f"preference libraries: {sorted(written)}")
            elif (
                result.returncode == 0
                or diagnostic not in result.stderr
                or (output.exists() and any(output.iterdir()))
            ):
                raise AssertionError(result.stderr)

        check({f16: [], f32: [row]})
        # The entry matches N and K in the FP32 library; no provider matches
        # the format.
        for name in expected:
            text = (output / name).read_text()
            if "eq(%format" in text:
                raise AssertionError(f"format-specific provider in {name}")
            if ("where [eq(%n, 65), eq(%k, 256)]" in text) != (
                name == "gfx1151_f32.loom"
            ):
                raise AssertionError(f"entry placement in {name}")
        check(
            {f16: [], f32: [row]},
            "expected packed schedule for gfx1151",
            target="gfx1201",
        )
        check({f32: []}, "expected FP16 and FP32")
        check({f16: [], f32: [row, row]}, "duplicate packed schedule group")
        block_pair = {"layout": "block_pair"}
        square = {"layout": "square32"}

        def group(ranges):
            return {**{k: key[k] for k in ("n", "k")}, "ranges": ranges}

        check({f16: [], f32: {"configs": [block_pair], "groups": [group([[1, 1, 0]])]}})
        check(
            {f16: [], f32: {"configs": [block_pair], "groups": [group([[1, 1, 1]])]}},
            "config index out of range",
        )
        check(
            {f16: [], f32: {"configs": [block_pair, block_pair], "groups": []}},
            "duplicate packed schedule config",
        )
        check(
            {
                f16: [],
                f32: {
                    "configs": [block_pair, square],
                    "groups": [group([[2, 8, 1], [8, 16, 1]])],
                },
            },
            "sorted and disjoint",
        )
        check(
            {f16: [], f32: {"configs": [square], "groups": [group([[9, 2, 0]])]}},
            "illegal packed schedule M range",
        )
        # A decode-only layout is illegal at the upper end of a wider range.
        check(
            {f16: [], f32: {"configs": [block_pair], "groups": [group([[1, 4, 0]])]}},
            "decode preferences require M=1",
        )
        # Ranges are lowered to live M comparisons.
        check({f16: [], f32: {"configs": [square], "groups": [group([[2, 8, 0]])]}})
        # Only a group with a range marked not forwarded provides forward
        # functions, and they leave that range out.
        library = output / "gfx1151_f32.loom"
        assert "forward_choice" not in library.read_text()
        marked = group([[2, 8, 0, 0], [9, 16, 0]])
        check({f16: [], f32: {"configs": [square], "groups": [marked]}})
        text = library.read_text()
        n, k = key["n"], key["k"]
        forward = text[text.index(f"@hip_f32_group_forward_choice_{n}_{k}") :]
        forward = forward[: forward.index("\n}")]
        assert "%hi_m9_16" in forward and "%hi_m2_8" not in forward, forward
        assert f"@hip_f32_group_forward_has_layout_{n}_{k}" in text
        check(
            {f16: [], f32: {"configs": [square], "groups": [group([[2, 8, 0, 1]])]}},
            "marked 0",
        )
        check(
            {f16: {"configs": [square], "groups": [group([[2, 8, 0, 0]])]}, f32: []},
            "marked 0",
        )
        check(
            {f16: [], f32: [{**row, "k": 257}]},
            "illegal packed schedule dimensions",
        )
        # A shape must be a projection of every decoded encoding: K = 32 is
        # legal for Q4_0 but not for the 256-element super-blocks.
        check({f16: [], f32: [{**row, "k": 32}]}, "illegal packed schedule dimensions")
        check({f16: [], f32: [{**row, "m": 2}]}, "decode preferences require M=1")
        check({f16: [row], f32: []}, "choose exactly one packed schedule")
        check(
            {f16: [{**key, "columns_per_wave": 2}], f32: []},
            "illegal packed row layout",
        )
        check(
            {
                f16: [
                    {
                        **key,
                        "m": 128,
                        "matrix": {"tile_m": 33, "tile_n": 64, "stage_k": 32},
                    }
                ],
                f32: [],
            },
            "unsupported packed matrix tile",
        )


if __name__ == "__main__":
    main()

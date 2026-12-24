#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check hip-loom-prepare's output structure on one small packed matmul.

Links the Q4_0 N=65 K=256 root for the package's first target (its
toolchain.json) with the packaged recipes, that target's rules and
loom-link, for F32 and F16 output, prepares it with hip-loom-prepare, and
checks prepared.json, dispatches.json and launch.json: every unit exists,
every dispatch names a unit, a grid slot and its argument sources, the
codebook table is the one fixed parameter, and the row count M stays a
launch-time input. Also prepare an FP32 row preference at M=1, where
unreachable multi-row kernels must not produce fixed-grid dispatches.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROW_LIMIT = 2**31 - 1


def flags(recipes, name):
    out = []
    for line in (recipes / name).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        option, _, value = line.partition("=")
        out.append(line if option == "--target" else f"{option}={recipes / value}")
    return out


def check(package, processor, storage, work, extra):
    recipes = package / "recipes"
    config = work / f"{storage}.json"
    config.write_text(
        json.dumps(
            {
                "hip.board.active_cus": 40,
                "projection.format": 2,
                "projection.n": 65,
                "projection.k": 256,
                "projection.block_elements": 32,
                "projection.block_bytes": 18,
                "projection.table_bytes": (recipes / "data/codebooks.bin")
                .stat()
                .st_size,
            }
        )
    )
    linked, bundle, root = work / f"{storage}.loom", work / storage, f"packed_{storage}"
    command = [
        package / "bin/loom-link",
        recipes / "projection.loom",
        "--mode=link",
        f"--root={root}",
        *flags(recipes, "libraries.flags"),
        *flags(recipes, f"{storage}.flags"),
        *flags(
            recipes, ("rdna3" if processor.startswith("gfx11") else "rdna4") + ".flags"
        ),
        *[f"--library={recipes / library}" for library in extra],
        f"--config-file={config}",
        f"--output={linked}",
    ]
    subprocess.run([str(c) for c in command], check=True)
    subprocess.run(
        [
            package / "bin/hip-loom-prepare",
            linked,
            root,
            bundle,
            f"--target={processor}",
        ],
        check=True,
    )

    prepared = json.loads((bundle / "prepared.json").read_text())
    dispatches = json.loads((bundle / "dispatches.json").read_text())
    launch = json.loads((bundle / "launch.json").read_text())
    assert prepared["root"] == root and prepared["host_launch"] == "launch.json"
    units = prepared["units"]
    assert units and all((bundle / u["source"]).is_file() for u in units), units
    assert [p["key"] for p in prepared["parameters"]] == ["data/codebooks.bin"]
    assert prepared["parameter_roots"][0]["bytes"] == config_bytes(config)
    assert dispatches, "no dispatches"
    results = len(launch["results"])
    for dispatch in dispatches:
        assert 0 <= dispatch["unit"] < len(units), dispatch
        # Three launch counts (X, Y, Z) per dispatch, from the host results.
        assert 0 <= dispatch["grid"] and dispatch["grid"] + 3 <= results, dispatch
        for argument in dispatch["arguments"]:
            assert set(argument) in ({"result"}, {"buffer", "bytes"}), argument
    # M is the single launch-time input, constrained to [1, 2^31 - 1].
    assert launch["inputs"] == ["index"], launch["inputs"]
    assert {
        "kind": "range",
        "arguments": [{"value": 0}, {"constant": 1}, {"constant": ROW_LIMIT}],
    } in launch["predicates"], launch["predicates"]
    print(f"{storage}: {len(units)} units, {len(dispatches)} dispatches")


def config_bytes(config):
    return json.loads(config.read_text())["projection.table_bytes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--library",
        action="append",
        default=[],
        help="extra recipe library to link, relative to recipes/",
    )
    args = parser.parse_args()
    processor = json.loads((args.package / "toolchain.json").read_text())["targets"][0]
    # The processor's packaged rules (Ops/MatmulPacked/Schedules/schedules.cmake).
    rules = f"matmul/schedules/targets/{processor}_rules.loom"
    libraries = [rules, *args.library]
    with tempfile.TemporaryDirectory(prefix="hip loom prepare ") as tmp:
        for storage in ("f32", "f16"):
            check(args.package, processor, storage, Path(tmp), libraries)
        row_work = Path(tmp) / "single-row"
        row_work.mkdir()
        row_preference = Path(__file__).resolve().parent / "data/f32-row-at-one.loom"
        check(
            args.package,
            processor,
            "f32",
            row_work,
            [rules, row_preference],
        )
    print("hip-loom-prepare: ok")


if __name__ == "__main__":
    main()

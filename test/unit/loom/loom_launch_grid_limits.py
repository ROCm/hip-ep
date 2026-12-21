#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check on the CPU that every admissible packed product launches within
HIP's grid limits.

GGML lowering admits at most 2^20 rows, 2^22 columns and 2^35 outputs (rows
times columns; PackedMatmulAdmission.h). For each case the packed compiler
builds the image and its host grid function, mlir-translate and clang build
the function, and test-loom-packed-device grid applies the launcher's
selection rule and limits (work-items per dimension, and in total). Every row
count up to the case's largest admissible one must select one dispatch within
the limits. At N = 1 the narrowest selected tile is 32 rows, so 65535 rows of
tiles fit and 65536 exceed the 65535 Y limit."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROWS, COLUMNS, OUTPUTS = 1 << 20, 1 << 22, 1 << 35
TILE = 32
# storage, GGUF type, block elements, block bytes, N, K; for every target the
# package was built for (its toolchain.json).
CASES = [
    (storage, *encoding, n, k)
    for storage in ("f32", "f16")
    for encoding in (("2", "32", "18"), ("16", "256", "66"))
    for n, k in (
        ("1", "2048"),
        ("4096", "4096"),
        ("262144", "4096"),
        (str(COLUMNS), "256"),
    )
]


def admissible_rows(n):
    """Row counts to check: the row/matrix boundaries and the largest M."""
    largest = min(ROWS, OUTPUTS // n)
    return sorted({m for m in (1, 7, 15, 16, 512, 65535, largest) if m <= largest})


def run(command):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{command[0]} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--translate", type=Path, required=True)
    parser.add_argument("--clang", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hip loom grid ") as scratch:
        prefix = Path(scratch)
        (prefix / "bin").mkdir()
        driver = shutil.copy2(args.driver, prefix / "bin" / args.driver.name)
        shutil.copytree(args.package, prefix / "share/hip-ep/loom")
        targets = json.loads((args.package / "toolchain.json").read_text())["targets"]
        cases = [(processor, *case) for processor in targets for case in CASES]
        for number, case in enumerate(cases):
            processor, storage, format, elements, block, n, k = case
            directory = prefix / str(number)
            directory.mkdir()
            run(
                [
                    driver,
                    processor,
                    storage,
                    format,
                    n,
                    k,
                    elements,
                    block,
                    40,
                    directory,
                ]
            )
            run(
                [
                    args.translate,
                    "--mlir-to-llvmir",
                    directory / "grid.mlir",
                    "-o",
                    directory / "grid.ll",
                ]
            )
            run(
                [
                    args.clang,
                    "-shared",
                    "-fPIC",
                    "-O1",
                    directory / "grid.ll",
                    "-o",
                    directory / "grid.so",
                ]
            )
            rows = admissible_rows(int(n))
            if n == "1":
                rows += [TILE * 65535, TILE * 65535 + 1]
            image, grid = directory / "image.bin", directory / "grid.so"
            lines = run([args.runner, "grid", image, grid, *rows]).split("\n")
            selected = dict(line.split(" ", 1) for line in lines if line)
            label = " ".join(case)
            for m in rows:
                fits = selected[str(m)] != "over"
                if fits != (m <= TILE * 65535):
                    raise SystemExit(f"{label} M={m}: {selected[str(m)]}")
            print(label, "fits up to M =", rows[-1] if n != "1" else ROWS)
    print("loom launch grid limits: ok")


if __name__ == "__main__":
    main()

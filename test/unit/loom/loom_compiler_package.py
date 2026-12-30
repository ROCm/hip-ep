#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile from a relocated copy of the Loom package, then tamper with it.

The compile must succeed for Q4_0, IQ2_XXS (which needs the codebook
table) and Q4_K on every target the package was built for; changing any tool, a recipe or a
schedule library after installation must fail with a hash mismatch.
Processors outside the package's targets or without recipes for their
family, and GGUF type ids without a Formats.def decoder, are refused before
any tool runs; check-processor gives admission's answer for a processor,
including one the toolchain targets but no recipe covers."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

EXECUTABLE_SUFFIX = ".exe" if os.name == "nt" else ""
# On Windows the relocated package and the compiler's temporary files get a
# name the ANSI code page cannot represent, so the compile also checks that
# Loom passes paths as UTF-8 from the compiler through its tools.
WORK_PREFIX = "hip loom \u4e2d\u00e9 " if os.name == "nt" else "hip loom "

# storage, GGUF type, N, K, block elements, block bytes; each compiled for
# every target the package was built for (its toolchain.json).
CASES = [
    ("f32", "2", "65", "256", "32", "18"),
    ("f16", "16", "65", "256", "256", "66"),
    ("f32", "12", "65", "256", "256", "144"),
]
# RDNA3 and RDNA4 processors (their families have recipes); the first one the
# package was not built for checks the toolchain refusal.
FAMILY_PROCESSORS = [
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1150",
    "gfx1151",
    "gfx1200",
    "gfx1201",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=WORK_PREFIX) as directory:
        prefix = Path(directory)
        if os.name == "nt":
            temporary = prefix / "temp"
            temporary.mkdir()
            os.environ["TMP"] = os.environ["TEMP"] = str(temporary)
        (prefix / "bin").mkdir()
        driver = Path(shutil.copy2(args.driver, prefix / "bin" / args.driver.name))
        package = prefix / "share/hip-ep/loom"
        shutil.copytree(args.package, package)

        def run(case, expect=None):
            result = subprocess.run([driver, *case], capture_output=True, text=True)
            if expect is None:
                if result.returncode:
                    raise AssertionError(f"{case}: {result.stderr}")
                print(" ".join(case[:3]), result.stdout.strip())
            elif not result.returncode or expect not in result.stderr:
                raise AssertionError(f"expected {expect!r}: {result.stderr}")

        targets = json.loads((package / "toolchain.json").read_text())["targets"]
        first = targets[0]
        for processor in targets:
            for case in CASES:
                run((processor, *case))
        run((first, "f32", "99", *CASES[0][2:]), "no Loom decoder for GGUF type 99")
        # A family with recipes, but not a processor the package was built for.
        absent = next(p for p in FAMILY_PROCESSORS if p not in targets)
        run((absent, *CASES[0]), f"not built for processor {absent}")
        run((absent, *CASES[0]), "supported: " + ", ".join(targets))
        # No family recipes at all.
        run(("gfx942", *CASES[0]), "no Loom packed-matmul recipes")
        # Admission asks the same check: a toolchain target without recipes
        # is refused, and so is a recipe family the toolchain does not target.
        run(("check-processor", first))
        run(
            ("check-processor", "gfx942", "gfx942", first),
            "no Loom packed-matmul recipes",
        )
        run(("check-processor", absent), f"not built for processor {absent}")
        for relative in (
            "bin/loom-link" + EXECUTABLE_SUFFIX,
            "bin/loom-compile" + EXECUTABLE_SUFFIX,
            "bin/hip-loom-prepare" + EXECUTABLE_SUFFIX,
            "recipes/projection.loom",
            f"recipes/matmul/schedules/targets/{first}_f32.loom",
        ):
            path = package / relative
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            run((first, *CASES[0]), f"hash mismatch: {relative}")
            path.write_bytes(original)
        print("loom compiler package: ok")


if __name__ == "__main__":
    main()

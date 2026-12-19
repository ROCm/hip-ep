#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Run the pool lifetime and capacity fixtures on the host, without a GPU.

Put hip-mlir-opt, mlir-translate and clang on PATH. The baseline deliberately
checks for the original aliasing; the second run checks the assigned domains.
"""

import subprocess
import tempfile
from pathlib import Path


def run(directory: Path, assign: bool) -> None:
    inputs = Path(__file__).resolve().parent
    fixtures = inputs.parent / "Dialect"
    flags = (
        ["--hip-resolve-pool-domain-conflicts", "--hip-verify-pool-domains"]
        if assign
        else []
    )
    sources = []
    for name, passes in (
        ("hip-pool-call-lifetime", ["--hip-pool-allocs"]),
        ("hip-pool-domain-capacity", []),  # Already pooled.
    ):
        lowered = subprocess.check_output(
            [
                "hip-mlir-opt",
                fixtures / f"{name}.mlir",
                *passes,
                *flags,
                "--convert-hip-to-llvm",
                "--reconcile-unrealized-casts",
            ]
        )
        source = directory / f"{name}.ll"
        subprocess.run(
            ["mlir-translate", "--mlir-to-llvmir", "-o", source],
            input=lowered,
            check=True,
        )
        sources.append(source)

    mode = "candidate" if assign else "baseline"
    probe = directory / mode
    subprocess.run(
        ["clang", "-O1", *sources, inputs / "hip-pool-domains-probe.c", "-o", probe],
        check=True,
    )
    print(mode, flush=True)
    subprocess.run([probe, mode], check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), assign=False)
        run(Path(tmp), assign=True)

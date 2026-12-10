#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile-time guard: qconv_kernel.hip builds for wave64 targets as well as wave32 ones.

The quantized-convolution WMMA kernel (``qconv_tiled_wmma_kernel``) only runs on
gfx11, whose waves are 32 lanes, but the custom kernels are built for every
target in HIP_ARCHITECTURES. Sizing its block from ``HIPDNN_WAVE_SIZE`` (the
compile target's wave size) doubled it on wave64 targets (gfx90a, gfx942,
gfx950) and failed its static_asserts there, so hip-ep's custom kernels did not
build for Instinct GPUs.

The test compiles the real kernel source, device only and GPU-free, for wave64
and wave32 targets; each compile must succeed. Architectures the compiler
cannot target (a newer one on an older compiler) are skipped.

Run directly, or via CTest. Set HIP_CLANG/CLANG to point at the compiler; else
amdclang++ / clang++ / hipcc from PATH is used.
"""

import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
KERNELS = os.path.join(REPO_ROOT, "lib", "Runtime", "Kernels")
SOURCE = os.path.join(KERNELS, "hip", "qconv_kernel.hip")

WAVE64 = ["gfx90a", "gfx942", "gfx950"]
WAVE32 = ["gfx1100", "gfx1201"]


def find_clang():
    for cand in (
        os.environ.get("HIP_CLANG"),
        os.environ.get("CLANG"),
        "amdclang++",
        "clang++",
        "clang",
        "hipcc",
    ):
        if not cand:
            continue
        path = cand if os.path.isabs(cand) else shutil.which(cand)
        if path and os.path.exists(path):
            return path
    sys.exit(
        "ERROR: no HIP compiler found (set HIP_CLANG, or put amdclang++/"
        "clang++/hipcc on PATH)."
    )


def compile_for(clang, arch, source, extra=()):
    out = subprocess.run(
        [
            clang,
            "-x",
            "hip",
            "--cuda-device-only",
            "-fsyntax-only",
            f"--offload-arch={arch}",
            "-nogpulib",
            "-std=c++17",
            f"-I{os.path.join(KERNELS, 'include')}",
            *extra,
            source,
        ],
        capture_output=True,
        text=True,
    )
    return out.returncode == 0, out.stderr


def main():
    clang = find_clang()
    print(f"clang : {clang}")
    print(f"kernel: {SOURCE}\n")
    failures = []
    with tempfile.TemporaryDirectory() as td:
        # A trivial translation unit tells an unsupported target from a failing kernel.
        empty = os.path.join(td, "empty.hip")
        open(empty, "w").close()
        supported = {
            arch: compile_for(clang, arch, empty)[0] for arch in WAVE64 + WAVE32
        }
    for arch in WAVE64 + WAVE32:
        if not supported[arch]:
            print(f"    {arch:<8}  skipped: this compiler cannot target it")
            continue
        ok, err = compile_for(clang, arch, SOURCE)
        wave = 64 if arch in WAVE64 else 32
        print(f"    {arch:<8}  wave{wave}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{arch}:\n{err}")
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nOK: qconv_kernel.hip builds for every wave size.")


if __name__ == "__main__":
    main()

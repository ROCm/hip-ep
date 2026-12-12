#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile-time guard: dynamic_sparse_attention_kernel.hip builds for wave64 targets as well as wave32 ones.

The DynamicSparseAttention kernels run on wave32 WMMA targets only (elsewhere
``DSA_WMMA`` traps), but the custom kernels are built for every target in
HIP_ARCHITECTURES. ``__builtin_amdgcn_ballot_w32`` needs the wavefrontsize32
target feature, so calling it unguarded failed the build for gfx90a, gfx942
and gfx950. The error comes from the backend, so the test generates device
code (``-S -O3``) rather than only checking syntax.

The test compiles the real kernel source, device only and GPU-free, for wave64
and wave32 targets; each compile must succeed. Architectures the compiler
cannot target (a newer one on an older compiler) are skipped.

Run directly, or via CTest. Set HIP_CLANG/CLANG to point at the compiler; else
amdclang++ / clang++ / hipcc from PATH is used.
"""

import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
KERNELS = os.path.join(REPO_ROOT, "lib", "Runtime", "Kernels")
SOURCE = os.path.join(KERNELS, "hip", "dynamic_sparse_attention_kernel.hip")

WAVE64 = ["gfx90a", "gfx942", "gfx950"]
WAVE32 = ["gfx1100", "gfx1151"]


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
            "-S",
            "-O3",
            "-o",
            os.devnull,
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


def cannot_target(arch, stderr):
    """Whether a failed compile is clang refusing ``arch`` itself.

    That is a newer arch on an older compiler. Any other failure, a broken
    toolchain included, fails the guard.
    """
    pattern = rf"unsupported (HIP|CUDA) gpu architecture: {re.escape(arch)}\b"
    return re.search(pattern, stderr, re.IGNORECASE) is not None


def main():
    clang = find_clang()
    print(f"clang : {clang}")
    print(f"kernel: {SOURCE}\n")
    failures = []
    compiled = 0
    for arch in WAVE64 + WAVE32:
        ok, err = compile_for(clang, arch, SOURCE)
        if not ok and cannot_target(arch, err):
            print(f"    {arch:<8}  skipped: this compiler cannot target it")
            continue
        compiled += 1
        wave = 64 if arch in WAVE64 else 32
        print(f"    {arch:<8}  wave{wave}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{arch}:\n{err}")
    if not compiled:
        failures.append(
            f"this compiler can target none of {', '.join(WAVE64 + WAVE32)}"
        )
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nOK: dynamic_sparse_attention_kernel.hip builds for every wave size.")


if __name__ == "__main__":
    main()

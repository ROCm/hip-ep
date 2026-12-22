#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile-time guard for the WMMA encoding each architecture's kernels use.

``hip_arch_compat.h`` picks the WMMA encoding (``HIPDNN_HAS_WMMA``,
``HIPDNN_WMMA_GFX12``) and ``qgemm_kernel.hip`` gates its gfx11-only WMMA
kernel (``QGEMM_HAS_WMMA``) on ``__has_builtin``. A compiler can report a
builtin the target cannot select: ROCm 7.2's clang (LLVM 22) reports the gfx11
WMMA builtins on gfx1200/gfx1201 too, and a gate trusting that alone emits
gfx11 WMMA there, which fails to build ("Cannot select: intrinsic
%llvm.amdgcn.wmma...").

The test compiles one translation unit per architecture, device only and
GPU-free, that includes the real header and the *actual* ``QGEMM_HAS_WMMA``
block extracted from the kernel source (so it cannot drift from the shipping
code), and static_asserts the values each architecture must get:

    gfx11 (gfx1100, gfx1151)     -> gfx11 WMMA; qgemm's WMMA kernel built
    gfx12 (gfx1200, gfx1201)     -> gfx12 WMMA; qgemm's WMMA kernel not built
    gfx1170, when the compiler   -> gfx12 WMMA (numbered gfx11, gfx12 encoding);
    knows it                        qgemm's WMMA kernel not built
    gfx9 (gfx90a, gfx942)        -> no WMMA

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
INCLUDE = os.path.join(REPO_ROOT, "lib", "Runtime", "Kernels", "include")
QGEMM = os.path.join(REPO_ROOT, "lib", "Runtime", "Kernels", "hip", "qgemm_kernel.hip")

# arch -> (HIPDNN_HAS_WMMA, HIPDNN_WMMA_GFX12, QGEMM_HAS_WMMA)
ARCHS = {
    "gfx1100": (1, 0, 1),
    "gfx1151": (1, 0, 1),
    "gfx1200": (1, 1, 0),
    "gfx1201": (1, 1, 0),
    "gfx90a": (0, 0, 0),
    "gfx942": (0, 0, 0),
}
# Checked only when the compiler can target them.
OPTIONAL_ARCHS = {
    "gfx1170": (1, 1, 0),
}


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


def extract_qgemm_gate(src_path):
    """Return the '#if ... #define QGEMM_HAS_WMMA 1 ... #endif' block verbatim."""
    lines = open(src_path).read().splitlines()
    define_idx = next(
        (
            i
            for i, ln in enumerate(lines)
            if ln.lstrip().startswith("#define") and "QGEMM_HAS_WMMA 1" in ln
        ),
        None,
    )
    if define_idx is None:
        sys.exit(f"ERROR: QGEMM_HAS_WMMA not found in {src_path}")
    start = define_idx
    while start >= 0 and not lines[start].lstrip().startswith("#if"):
        start -= 1
    end = define_idx
    while end < len(lines) and not lines[end].lstrip().startswith("#endif"):
        end += 1
    return "\n".join(lines[start : end + 1])


def check_arch(clang, arch, expected, tu_path):
    has, gfx12, qgemm = expected
    out = subprocess.run(
        [
            clang,
            "-x",
            "hip",
            "--cuda-device-only",
            "-fsyntax-only",
            f"--offload-arch={arch}",
            "-nogpulib",
            f"-I{INCLUDE}",
            f"-DEXPECT_HAS_WMMA={has}",
            f"-DEXPECT_WMMA_GFX12={gfx12}",
            f"-DEXPECT_QGEMM_HAS_WMMA={qgemm}",
            tu_path,
        ],
        capture_output=True,
        text=True,
    )
    return out.returncode == 0, out.stderr


def arch_supported(clang, arch, tu_path):
    """Whether the compiler can target ``arch`` at all (a newer arch on an older compiler)."""
    out = subprocess.run(
        [
            clang,
            "-x",
            "hip",
            "--cuda-device-only",
            "-fsyntax-only",
            f"--offload-arch={arch}",
            "-nogpulib",
            "-DPROBE_ONLY",
            tu_path,
        ],
        capture_output=True,
        text=True,
    )
    return out.returncode == 0


def main():
    clang = find_clang()
    gate = extract_qgemm_gate(QGEMM)
    tu = (
        "#include <hip/hip_runtime.h>\n"
        "#ifndef PROBE_ONLY\n"
        '#include "hip_arch_compat.h"\n' + gate + "\n"
        "#if defined(__HIP_DEVICE_COMPILE__)\n"
        'static_assert(HIPDNN_HAS_WMMA == EXPECT_HAS_WMMA, "HIPDNN_HAS_WMMA");\n'
        'static_assert(HIPDNN_WMMA_GFX12 == EXPECT_WMMA_GFX12, "HIPDNN_WMMA_GFX12");\n'
        'static_assert(QGEMM_HAS_WMMA == EXPECT_QGEMM_HAS_WMMA, "QGEMM_HAS_WMMA");\n'
        "#endif\n"
        "#endif\n"
    )
    failures = []
    print(f"clang : {clang}\n")
    print("    arch      expect (HAS_WMMA, WMMA_GFX12, QGEMM_HAS_WMMA)   result")
    with tempfile.TemporaryDirectory() as td:
        tu_path = os.path.join(td, "wmma_probe.hip")
        open(tu_path, "w").write(tu)
        cases = dict(ARCHS)
        for arch, expected in OPTIONAL_ARCHS.items():
            if arch_supported(clang, arch, tu_path):
                cases[arch] = expected
            else:
                print(f"    {arch:<8}  skipped: this compiler cannot target it")
        for arch, expected in cases.items():
            ok, err = check_arch(clang, arch, expected, tu_path)
            print(f"    {arch:<8}  {str(expected):<40}  {'ok' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"{arch}: expected {expected}:\n{err}")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nOK: every architecture gets the WMMA encoding it can select.")


if __name__ == "__main__":
    main()

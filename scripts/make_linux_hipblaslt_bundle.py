#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Bundle hipBLASLt into a hip-ep Linux install/lib (hip-ep#2043).

The Linux package carries no hipBLASLt, so FastFlowLM loads the host's. Ubuntu
26.04's hipBLASLt has no Tensile data for gfx1150 (Radeon 890M), so image requests
fail in GEMM (FastFlowLM#1367). This copies the hipBLASLt runtime libraries and the
per-arch Tensile data from TheRock ROCm SDK distributions into the package. HIP,
comgr and the rest of ROCm stay on the host.

The runtime libraries are taken from the first --dist. Each --arch is taken from the
first --dist that has its data, so one multiarch distribution can supply them all.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# (source glob under <dist>/lib, destination path under <dest>). A source that
# matches several files is an error, so each glob names one version.
RUNTIME = [
    ("libhipblaslt.so.1.*", "libhipblaslt.so.1"),
    # FastFlowLM loads the package's libhipblaslt.so only when it is a regular
    # file, so keep a copy under that name too.
    ("libhipblaslt.so.1.*", "libhipblaslt.so"),
    ("librocroller.so.1.*", "librocroller.so.1"),
    ("liborigami.so.1.*", "liborigami.so.1"),
    ("libroctx64.so.4.*", "libroctx64.so.4"),
    (
        "rocm_sysdeps/lib/librocm_sysdeps_z.so.1.*",
        "rocm_sysdeps/lib/librocm_sysdeps_z.so.1",
    ),
]

# Provided by the host (or the build runner's ROCm), not by this bundle.
HOST_PROVIDED = {"libamdhip64.so.7", "libamd_comgr.so.3"}


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def copy_runtime(dist_lib, dest):
    for pattern, name in RUNTIME:
        matches = sorted(p for p in dist_lib.glob(pattern) if p.is_file())
        if len(matches) != 1:
            fail(f"expected one file for {pattern} in {dist_lib}, found {len(matches)}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(matches[0], target)
        print(f"  packaged {name} <- {matches[0].name}")


def find_tensile(dists, arch):
    for dist in dists:
        candidate = dist / "lib" / "hipblaslt" / "library" / arch
        if candidate.is_dir():
            return candidate
    return None


def copy_tensile(dists, arch, dest):
    source = find_tensile(dists, arch)
    if source is None:
        fail(f"no hipBLASLt Tensile data for {arch} in any --dist")
    lazy = [f"TensileLibrary_lazy_{arch}.dat", f"TensileLibrary_lazy_{arch}.dat.zlib"]
    if not any((source / name).is_file() for name in lazy):
        fail(f"{source} has no {' or '.join(lazy)}")
    target = dest / "hipblaslt" / "library" / arch
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(
        f"  packaged hipBLASLt Tensile data: hipblaslt/library/{arch} "
        f"({size / 2**20:.1f} MiB) <- {source}"
    )


def check_closure(dest):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(dest), str(dest / "rocm_sysdeps" / "lib")]
    )
    missing = set()
    for name in ("libhipblaslt.so.1", "libhipblaslt.so"):
        out = subprocess.run(
            ["ldd", str(dest / name)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        for line in out.splitlines():
            if "not found" in line:
                missing.add(line.split("=>")[0].strip())
    unexpected = missing - HOST_PROVIDED
    if unexpected:
        fail(
            f"unresolved dependencies of libhipblaslt: {', '.join(sorted(unexpected))}"
        )
    if missing:
        print(f"  host provides: {', '.join(sorted(missing))}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dist",
        action="append",
        required=True,
        type=Path,
        help="extracted TheRock ROCm SDK distribution; the first one "
        "supplies the runtime libraries (repeatable)",
    )
    parser.add_argument(
        "--arch",
        action="append",
        required=True,
        help="device ISA whose Tensile data to bundle, e.g. gfx1150 (repeatable)",
    )
    parser.add_argument(
        "--dest", required=True, type=Path, help="install/lib of the hip-ep package"
    )
    args = parser.parse_args()

    dists = [d.resolve() for d in args.dist]
    for dist in dists:
        if not (dist / "lib").is_dir():
            fail(f"--dist has no lib/: {dist}")
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    copy_runtime(dists[0] / "lib", dest)
    for arch in args.arch:
        copy_tensile(dists, arch, dest)
    check_closure(dest)
    print("[hipblaslt] bundle OK")


if __name__ == "__main__":
    main()

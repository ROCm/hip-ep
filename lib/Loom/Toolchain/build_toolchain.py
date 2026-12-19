#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Build the Loom compiler tools from the hrx-system revision in pin.json.

Installs the tools under <prefix>/bin and a manifest (<prefix>/toolchain.json)
with the pinned revision, its tree and each tool's SHA-256. Configure hip-ep
with -DHIP_EP_ENABLE_LOOM=ON -DHIP_EP_LOOM_TOOLCHAIN=<prefix>.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

PIN_FILE = Path(__file__).with_name("pin.json")
# hip-loom-prepare is built inside the Loom build from these sources.
PREPARE_SOURCES = PIN_FILE.resolve().parents[1] / "Tools/prepare"
# Each tool and where the Loom build leaves it.
PRODUCTS = {
    "loom-compile": "loom/src/loom/tools/loom-compile/loom-compile",
    "loom-link": "loom/src/loom/tools/loom-link/loom-link",
    "hip-loom-prepare": "hip-loom-prepare",
}


def prepare_sources_sha256(directory=PREPARE_SOURCES):
    """Identity of the hip-loom-prepare sources: SHA-256 over sorted
    "<relative path>:<file SHA-256>" lines. lib/Loom/CMakeLists.txt
    computes the same value and refuses a toolchain built from other sources."""
    files = sorted(
        (path for path in directory.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(directory).as_posix(),
    )
    lines = "".join(
        f"{path.relative_to(directory).as_posix()}:"
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        for path in files
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def install(build, prefix, pin, targets):
    directory = prefix / "bin"
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, product in PRODUCTS.items():
        target = directory / name
        shutil.copy2(build / product, target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (prefix / "toolchain.json").write_text(
        json.dumps(
            {
                "source": pin["revision"],
                "tree": pin["tree"],
                "targets": targets,
                "prepare_sources": prepare_sources_sha256(),
                "sha256": hashes,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    pin = json.loads(PIN_FILE.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repository",
        default=pin["repository"],
        help="Git URL or local mirror containing the revision in pin.json",
    )
    p.add_argument(
        "--work", required=True, type=Path, help="New out-of-tree work directory"
    )
    p.add_argument(
        "--prefix", required=True, type=Path, help="Output compiler toolchain prefix"
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--targets",
        default="gfx1151;gfx1201",
        help="AMDGPU processors the tools generate code for (semicolon-separated)",
    )
    p.add_argument(
        "cmake_options", nargs="*", help="Additional SDK/dependency options after --"
    )
    args = p.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    source, build = work / "source", work / "build"
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            source,
            "fetch",
            "--depth=1",
            "--no-tags",
            "--",
            args.repository,
            pin["revision"],
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"], check=True
    )
    revision, tree = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).splitlines()
    if (revision, tree) != (pin["revision"], pin["tree"]):
        raise RuntimeError(f"unexpected Loom revision {revision} or source tree {tree}")
    options = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
        "-DIREE_BUILD_TESTS=OFF",
        "-DIREE_BUILD_SAMPLES=OFF",
        "-DIREE_BUILD_BENCHMARKS=OFF",
        "-DLIBHRX_BUILD=OFF",
        "-DIREE_HAL_DRIVER_DEFAULTS=OFF",
        "-DIREE_HAL_DRIVER_AMD=OFF",
        "-DIREE_ALLOCATOR_SYSTEM=libc",
        "-DLOOM_TARGET_DEFAULT=OFF",
        "-DLOOM_ARCH_X86=ON",
        "-DLOOM_ARCH_AMDGPU=ON",
        "-DLOOM_ARCH_AMDGPU_TARGETS=" + args.targets,
        "-DLOOM_ARCH_VM=ON",
        "-DLOOM_EMIT_VM=ON",
        "-DLOOM_EMIT_ELF=ON",
        "-DLOOM_IMPORT_CXX=OFF",
        "-DLOOM_SERVE_IMAGE_INPUT=OFF",
        "-DLOOM_SERVE_AUDIO_CODECS=",
        "-DLOOM_LINK_SHARED_TOOLS=OFF",
        # hip-loom-prepare is built inside the Loom build, against its libraries.
        "-DIREE_CMAKE_TRY_FILE="
        + str(PIN_FILE.resolve().parents[1] / "Tools/prepare/include.cmake"),
    ]
    # The manifest records the targets and the pinned configuration; a user
    # option that sets one of these would build something else under that
    # record.
    controlled = {option.split("=", 1)[0] for option in options}
    overrides = sorted(
        option
        for option in args.cmake_options
        if option.split("=", 1)[0] in controlled
        or option.split("=", 1)[0].split(":", 1)[0] in controlled
    )
    if overrides:
        raise SystemExit(
            "build_toolchain.py sets these itself; use --targets for the "
            "processors: " + " ".join(overrides)
        )
    subprocess.run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            source,
            "-B",
            build,
            *options,
            *args.cmake_options,
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            build,
            "--parallel",
            str(args.jobs),
            "--target",
            *PRODUCTS,
        ],
        check=True,
    )
    install(build, args.prefix.resolve(), pin, args.targets.split(";"))


if __name__ == "__main__":
    main()

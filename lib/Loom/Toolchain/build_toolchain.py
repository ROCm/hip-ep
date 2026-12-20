#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Build the Loom compiler tools from the third_party/hrx-system submodule.

The submodule's gitlink is the pin: the checkout must be at the commit the
gitlink records, with no local changes. Nothing is fetched; run
`git submodule update --init --depth 1 third_party/hrx-system` first. --source builds
another hrx-system checkout instead (local development), under the same check.
Installs the tools under <prefix>/bin and a manifest (<prefix>/toolchain.json)
with the revision, its tree and each tool's SHA-256. Configure hip-ep with
-DHIP_EP_ENABLE_LOOM=ON -DHIP_EP_LOOM_TOOLCHAIN=<prefix>.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

LOOM_DIR = Path(__file__).resolve().parents[1]
REPOSITORY = LOOM_DIR.parents[1]
SUBMODULE = "third_party/hrx-system"
INIT_COMMAND = f"git submodule update --init --depth 1 {SUBMODULE}"
# hip-loom-prepare is built inside the Loom build from these sources.
PREPARE_SOURCES = LOOM_DIR / "Tools/prepare"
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


def pinned_revision():
    """The commit the superproject's gitlink records for the submodule."""
    entry = subprocess.check_output(
        ["git", "-C", REPOSITORY, "ls-files", "--stage", "--", SUBMODULE], text=True
    ).split()
    if len(entry) < 2 or entry[0] != "160000":
        raise SystemExit(f"{SUBMODULE} is not a submodule in {REPOSITORY}")
    return entry[1]


def checkout_identity(source, pinned):
    """The checkout's revision and tree, once it is at the pinned commit with
    no local changes."""
    if not (source / ".git").exists():
        raise SystemExit(f"{source} is not an hrx-system checkout; run: {INIT_COMMAND}")
    revision, tree = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).split()
    if revision != pinned:
        raise SystemExit(
            f"{source} is at {revision}, but the {SUBMODULE} gitlink pins {pinned}; "
            f"run: git submodule update --depth 1 {SUBMODULE}"
        )
    changes = subprocess.check_output(
        ["git", "-C", source, "status", "--porcelain"], text=True
    )
    if changes:
        raise SystemExit(f"{source} has local changes; build a clean checkout")
    return revision, tree


def install(build, prefix, revision, tree, targets):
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
                "source": revision,
                "tree": tree,
                "targets": targets,
                "prepare_sources": prepare_sources_sha256(),
                "sha256": hashes,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=REPOSITORY / SUBMODULE,
        help=f"hrx-system checkout to build (default: the {SUBMODULE} submodule); "
        "it must be at the gitlink's commit with no local changes",
    )
    p.add_argument(
        "--work", required=True, type=Path, help="New out-of-tree build directory"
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
    source = args.source.resolve()
    revision, tree = checkout_identity(source, pinned_revision())
    build = args.work.resolve()
    build.mkdir(parents=True, exist_ok=False)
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
        "-DIREE_CMAKE_TRY_FILE=" + str(PREPARE_SOURCES / "include.cmake"),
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
    install(build, args.prefix.resolve(), revision, tree, args.targets.split(";"))


if __name__ == "__main__":
    main()

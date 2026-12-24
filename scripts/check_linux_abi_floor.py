#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Fail when a shipped Linux ELF needs a newer glibc or C++ runtime than the floor.

The Linux package must run on Ubuntu 24.04 (glibc 2.39, libstdc++ GLIBCXX_3.4.33,
CXXABI_1.3.15) and Debian 13 (glibc 2.41, GLIBCXX_3.4.33), see hip-ep#2164. A
build on a newer runner (ubuntu-latest became Ubuntu 26.04) links against newer
symbol versions, and the package then fails on older hosts with
"GLIBC_2.43 not found". Those failures only show up on the user's machine, because
the build host always has the symbols it linked against. This check reads the
version needs of every ELF under the given directories and fails on any version
above the floor, so the regression is caught in CI.

Usage: check_linux_abi_floor.py DIR [DIR ...]
"""

import re
import subprocess
import sys
from pathlib import Path

# Highest version each runtime may be required at. Ubuntu 24.04 provides these.
FLOORS = {
    "GLIBC": (2, 39),
    "GLIBCXX": (3, 4, 33),
    "CXXABI": (1, 3, 15),
}

# Version needs as printed by `readelf -V`, e.g. "Name: GLIBC_2.43  Flags: none".
NEED = re.compile(r"Name: (GLIBC|GLIBCXX|CXXABI)_([0-9][0-9.]*)")


def parse(version):
    return tuple(int(part) for part in version.split("."))


def is_elf(path):
    with path.open("rb") as f:
        return f.read(4) == b"\x7fELF"


def needed_versions(path):
    res = subprocess.run(
        ["readelf", "-V", str(path)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        # An empty report would look like "no newer symbols", so a failed readelf must fail the check.
        raise RuntimeError(
            f"readelf -V {path} failed (exit {res.returncode}): {res.stderr.strip()}"
        )
    return {(m.group(1), m.group(2)) for m in NEED.finditer(res.stdout)}


def floor_text(prefix):
    return f"{prefix}_" + ".".join(str(n) for n in FLOORS[prefix])


def main(argv):
    if not argv:
        print("usage: check_linux_abi_floor.py DIR [DIR ...]", file=sys.stderr)
        return 2

    checked = 0
    violations = []
    for root in map(Path, argv):
        if not root.is_dir():
            print(f"ERROR: {root} is not a directory", file=sys.stderr)
            return 2
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or not path.is_file() or not is_elf(path):
                continue
            checked += 1
            try:
                needed = sorted(needed_versions(path))
            except RuntimeError as err:
                print(f"ERROR: {err}", file=sys.stderr)
                return 1
            for prefix, version in needed:
                if parse(version) > FLOORS[prefix]:
                    violations.append(
                        f"{path}: needs {prefix}_{version} (floor {floor_text(prefix)})"
                    )

    if checked == 0:
        print(
            "ERROR: no ELF files found; the check would pass vacuously", file=sys.stderr
        )
        return 1

    if violations:
        print("ERROR: ELF files need symbol versions newer than the Linux floor:")
        for line in violations:
            print(f"  {line}")
        print(
            "Build on ubuntu-24.04 (or otherwise an older glibc/libstdc++ host) so the "
            "package runs on Ubuntu 24.04 and Debian 13 (hip-ep#2164)."
        )
        return 1

    print(
        f"checked {checked} ELF files: all within the floor "
        + ", ".join(floor_text(p) for p in FLOORS)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

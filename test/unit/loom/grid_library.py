#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The shared library the device test host (test-loom-packed-device) loads a
compile's host grid function from: clang builds grid.ll into grid.so on Linux
and into grid.dll on Windows, which exports packed_grid by name."""

import os
from pathlib import Path

GRID_LIBRARY = "grid.dll" if os.name == "nt" else "grid.so"


def grid_library_command(clang, directory: Path, optimization="-O2"):
    """The clang command that builds directory/grid.ll into
    directory/GRID_LIBRARY."""
    if os.name == "nt":
        # A DLL exports only the symbols it names.
        flags = ["-shared", optimization, "-Wl,/EXPORT:packed_grid"]
    else:
        flags = ["-shared", "-fPIC", optimization]
    return [clang, *flags, directory / "grid.ll", "-o", directory / GRID_LIBRARY]

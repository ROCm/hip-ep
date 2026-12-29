#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Detect whether an EP DLL was built with the rocMLIR flow."""

from __future__ import annotations

from pathlib import Path

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and would pass on the ordinary kernels.
ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"


def dll_contains(path: Path, needle: bytes) -> bool:
    if not path.is_file():
        return False
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return False
            if needle in overlap + chunk:
                return True
            overlap = chunk[1 - len(needle) :]


def built_with_rocmlir(dll: str | None) -> bool:
    """True when the EP DLL at `dll` carries the rocMLIR compile arm."""
    return bool(dll) and dll_contains(Path(dll), ROCMLIR_BUILD_MARKER)

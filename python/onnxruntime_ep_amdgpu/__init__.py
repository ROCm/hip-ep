"""Runtime library helpers for the AMD GPU execution provider."""

import os
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent

# Keep the DLL directory handle alive for the lifetime of the module.
_DLL_HANDLE = os.add_dll_directory(str(_PACKAGE_DIR)) if os.name == "nt" else None


def get_library_path() -> str:
    """Return the absolute path to the execution provider library."""
    return str(_PACKAGE_DIR / "hipgpu.dll")

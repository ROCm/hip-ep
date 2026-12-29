#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Configure lib/Target/LLVM against synthetic LLVM trees and check whether
HipTargetLLVM links LLVMDTLTO. No LLVM build, linker or GPU is involved.

Run: python3 test/unit/test_llvm_dtlto_lookup.py -v
"""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CMAKE = shutil.which("cmake")
TARGET_SOURCE = Path(__file__).resolve().parents[2] / "lib/Target/LLVM"


@unittest.skipUnless(CMAKE, "CMake is required")
class LlvmDtltoLookupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(
            prefix="hip-ep-dtlto-test-", dir="/tmp" if os.name == "posix" else None
        )
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.libs = self.root / "libs"
        self.libs.mkdir()

    def configure(self, setup, *, native=True):
        # WIN32 is forced off so only the DTLTO rule is exercised: the Windows
        # LLD lookup needs real LLD packages. Explicit .lib names keep the
        # library fixture identical on every host.
        (self.root / "CMakeLists.txt").write_text(
            f"""cmake_minimum_required(VERSION 3.29)
project(HipLlvmDtltoLookupTest LANGUAGES CXX)
set(WIN32 FALSE)
set(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS {"ON" if native else "OFF"})
set(CMAKE_FIND_LIBRARY_PREFIXES "")
set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_PACKAGE_ROOT_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_PATH FALSE)
set(LLVM_LIBRARY_DIRS "{self.libs.as_posix()}")
# Only recorded by the Linux branch; nothing is linked.
set(HIPDNN_CLANG_EXECUTABLE "${{CMAKE_COMMAND}}")
function(llvm_map_components_to_libnames result)
  set(${{result}} "" PARENT_SCOPE)
endfunction()
{setup}
add_subdirectory("{TARGET_SOURCE.as_posix()}" target)
file(GENERATE OUTPUT "${{CMAKE_BINARY_DIR}}/linked.txt"
  CONTENT "$<TARGET_GENEX_EVAL:HipTargetLLVM,$<TARGET_PROPERTY:HipTargetLLVM,LINK_LIBRARIES>>")
""",
            encoding="utf-8",
        )
        result = subprocess.run(
            [CMAKE, "-S", str(self.root), "-B", str(self.root / "build")],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.root / "build/linked.txt").read_text().split(";")

    def test_library_in_llvm_prefix_is_linked(self):
        library = self.libs / "LLVMDTLTO.lib"
        library.touch()
        self.assertIn(library.as_posix(), self.configure(""))

    def test_target_is_preferred_and_survives_reconfiguration(self):
        (self.libs / "LLVMDTLTO.lib").touch()
        setup = "add_library(LLVMDTLTO INTERFACE)\n"
        for _ in range(2):
            linked = self.configure(setup)
            self.assertIn("LLVMDTLTO", linked)
            self.assertNotIn((self.libs / "LLVMDTLTO.lib").as_posix(), linked)

    def test_absent_library_is_not_linked(self):
        linked = self.configure("")
        self.assertFalse(any("DTLTO" in item for item in linked), linked)

    def test_native_artifacts_off_does_not_link_it(self):
        (self.libs / "LLVMDTLTO.lib").touch()
        linked = self.configure("add_library(LLVMDTLTO INTERFACE)\n", native=False)
        self.assertFalse(any("DTLTO" in item for item in linked), linked)


if __name__ == "__main__":
    unittest.main()

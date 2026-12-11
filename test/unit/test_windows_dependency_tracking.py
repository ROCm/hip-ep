#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free checks for reliable MSVC/Ninja header dependencies.

The MSVC compiler is replaced by a script, so these run on any host.
Run: python3 test/unit/test_windows_dependency_tracking.py -v
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "dependency_build_driver", ROOT / "build.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class WindowsDependencyTests(unittest.TestCase):
    def test_windows_child_environment_uses_same_language_preference(self):
        with (
            mock.patch.object(driver, "IS_WINDOWS", True),
            mock.patch.dict(os.environ, {"VSLANG": "2052"}),
            mock.patch.object(driver.subprocess, "run") as run,
        ):
            driver.run_subprocess(["cmake", "--build", "test-build"])
            self.assertEqual(run.call_args.kwargs["env"]["VSLANG"], "1033")
            self.assertEqual(os.environ["VSLANG"], "2052")

    def test_linux_environment_is_unchanged(self):
        with (
            mock.patch.object(driver, "IS_WINDOWS", False),
            mock.patch.dict(os.environ, {"VSLANG": "2052"}),
            mock.patch.object(driver.subprocess, "run") as run,
        ):
            driver.run_subprocess(["cmake", "--build", "test-build"])
            self.assertEqual(run.call_args.kwargs["env"]["VSLANG"], "2052")

    def test_launcher_starts_after_llvm_and_preserves_existing_launcher(self):
        deps = (ROOT / "cmake/deps.cmake").read_text()
        self.assertLess(
            deps.index("FetchContent_MakeAvailable(llvm-project)"),
            deps.index("hipdnn_msvc_ninja_host_launcher()"),
        )
        self.assertLess(
            deps.index("hipdnn_msvc_ninja_host_launcher()"),
            deps.index("add_subdirectory(morphizen)\n"),
        )
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("CMake not installed")
        with tempfile.TemporaryDirectory(
            prefix="msvc-deps-test-", dir="/tmp" if os.name == "posix" else None
        ) as temp:
            script = Path(temp) / "test.cmake"
            compiler = Path(temp) / "fake_cl.py"
            compiler.write_text(
                "print('Note: including file: /probe/hipdnn_prefix_probe.h')\n"
            )
            module = (ROOT / "cmake/MSVCNinjaDependencies.cmake").as_posix()
            script.write_text(f'''set(MSVC TRUE)
set(CMAKE_GENERATOR Ninja)
set(CMAKE_BINARY_DIR "{Path(temp).as_posix()}/build")
set(CMAKE_C_COMPILER "{Path(sys.executable).as_posix()}")
set(CMAKE_CXX_COMPILER "${{CMAKE_C_COMPILER}}")
set(CMAKE_C_COMPILER_ID_ARG1 "{compiler.as_posix()}")
set(CMAKE_CXX_COMPILER_ID_ARG1 "${{CMAKE_C_COMPILER_ID_ARG1}}")
set(CMAKE_CXX_COMPILER_LAUNCHER sccache)
set(CMAKE_CL_SHOWINCLUDES_PREFIX "broken localized prefix")
include("{module}")
if(NOT CMAKE_CL_SHOWINCLUDES_PREFIX STREQUAL "Note: including file: ")
  message(FATAL_ERROR "prefix not repaired")
endif()
hipdnn_msvc_ninja_host_launcher()
set(first "${{CMAKE_CXX_COMPILER_LAUNCHER}}")
hipdnn_msvc_ninja_host_launcher()
if(NOT first STREQUAL CMAKE_CXX_COMPILER_LAUNCHER)
  message(FATAL_ERROR "launcher duplicated")
endif()
if(NOT CMAKE_CXX_COMPILER_LAUNCHER STREQUAL "${{CMAKE_COMMAND}};-E;env;VSLANG=1033;--;sccache")
  message(FATAL_ERROR "existing launcher lost")
endif()
''')
            subprocess.run([cmake, "-P", str(script)], check=True, capture_output=True)

    def test_actual_prefix_is_preserved_without_transcoding(self):
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("CMake not installed")
        for prefix in (
            b"Note: including file: ",
            "注意: 包含文件: ".encode("utf-8"),
            "注意: 包含文件: ".encode("gbk"),
        ):
            with (
                self.subTest(prefix=prefix),
                tempfile.TemporaryDirectory(
                    prefix="msvc-prefix-test-",
                    dir="/tmp" if os.name == "posix" else None,
                ) as temp,
            ):
                directory = Path(temp)
                compiler = directory / "fake_cl.py"
                output = (
                    b"main.c\r\n" + prefix + b"C:\\probe\\hipdnn_prefix_probe.h\r\n"
                )
                compiler.write_text(
                    "import os, sys\nassert os.environ['VSLANG'] == '1033'\n"
                    "sys.stdout.buffer.write(" + repr(output) + ")\n"
                )
                module = (ROOT / "cmake/MSVCNinjaDependencies.cmake").as_posix()
                script = directory / "test.cmake"
                script.write_text(f'''set(MSVC TRUE)
set(CMAKE_GENERATOR Ninja)
set(CMAKE_BINARY_DIR "{directory.as_posix()}/build")
set(CMAKE_C_COMPILER "{Path(sys.executable).as_posix()}")
set(CMAKE_CXX_COMPILER "${{CMAKE_C_COMPILER}}")
set(CMAKE_C_COMPILER_ID_ARG1 "{compiler.as_posix()}")
set(CMAKE_CXX_COMPILER_ID_ARG1 "${{CMAKE_C_COMPILER_ID_ARG1}}")
set(CMAKE_CL_SHOWINCLUDES_PREFIX "misdecoded old cache")
include("{module}")
foreach(variable CMAKE_C_CL_SHOWINCLUDES_PREFIX CMAKE_CXX_CL_SHOWINCLUDES_PREFIX CMAKE_CL_SHOWINCLUDES_PREFIX)
  string(HEX "${{${{variable}}}}" prefix_hex)
  if(NOT prefix_hex STREQUAL "{prefix.hex()}")
    message(FATAL_ERROR "Actual compiler prefix was transcoded: ${{prefix_hex}}")
  endif()
endforeach()
''')
                subprocess.run(
                    [cmake, "-P", str(script)], check=True, capture_output=True
                )

    def test_unrecognized_prefix_stops_configuration(self):
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("CMake not installed")
        with tempfile.TemporaryDirectory(
            prefix="msvc-prefix-fail-", dir="/tmp" if os.name == "posix" else None
        ) as temp:
            directory = Path(temp)
            compiler = directory / "fake_cl.py"
            compiler.write_text("print('no include dependency emitted')\n")
            module = (ROOT / "cmake/MSVCNinjaDependencies.cmake").as_posix()
            script = directory / "test.cmake"
            script.write_text(f'''set(MSVC TRUE)
set(CMAKE_GENERATOR Ninja)
set(CMAKE_BINARY_DIR "{directory.as_posix()}/build")
set(CMAKE_C_COMPILER "{Path(sys.executable).as_posix()}")
set(CMAKE_C_COMPILER_ID_ARG1 "{compiler.as_posix()}")
include("{module}")
''')
            result = subprocess.run(
                [cmake, "-P", str(script)], capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "Refusing to generate Ninja rules", " ".join(result.stderr.split())
            )


if __name__ == "__main__":
    unittest.main()

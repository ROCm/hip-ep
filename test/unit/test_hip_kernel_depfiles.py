#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Header edits must rebuild the kernels compiled by hip_utils.cmake's HIP
custom commands (the Windows path). A stand-in compiler writes the object and
the depfile it is asked for, so the Ninja dependency graph that CMake generates
is tested on any host, without HIP or a GPU.

Run: python3 test/unit/test_hip_kernel_depfiles.py -v
"""

import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

CMAKE = shutil.which("cmake")
NINJA = shutil.which("ninja")
HIP_UTILS = (
    Path(__file__).resolve().parents[2] / "lib/Runtime/Kernels/cmake/hip_utils.cmake"
)

# Writes "-o" and, like clang -MMD -MF -MT, a depfile listing the source and
# every header it includes with quotes.
FAKE_HIPCC = """\
import re, sys
args = sys.argv[1:]
source = args[args.index("-c") + 1]
output = args[args.index("-o") + 1]
open(output, "w").write("object\\n")
if "-MF" in args:
    target = args[args.index("-MT") + 1]
    base = source.rsplit("/", 1)[0]
    headers = re.findall(r'#include "([^"]+)"', open(source).read())
    deps = " ".join([source] + [base + "/" + h for h in headers])
    open(args[args.index("-MF") + 1], "w").write(target + ": " + deps + "\\n")
"""


@unittest.skipUnless(
    CMAKE and NINJA and os.name == "posix", "CMake and Ninja on a POSIX host"
)
class HipKernelDepfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hip-ep-depfile-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        hip_bin = self.root / "hip/bin"
        hip_bin.mkdir(parents=True)
        for name in ("hipcc", "clang"):
            compiler = hip_bin / name
            compiler.write_text(f"#!{sys.executable}\n" + FAKE_HIPCC)
            compiler.chmod(compiler.stat().st_mode | stat.S_IXUSR)
        device_libs = self.root / "hip/amdgcn/bitcode"
        device_libs.mkdir(parents=True)
        (device_libs / "ocml.bc").write_bytes(b"")
        source = self.root / "src"
        source.mkdir()
        self.header = source / "kernel_common.h"
        self.header.write_text("#define VALUE 1\n")
        (source / "kernel.hip").write_text('#include "kernel_common.h"\n')
        (self.root / "CMakeLists.txt").write_text(
            textwrap.dedent(
                f"""\
                cmake_minimum_required(VERSION 3.20)
                project(HipKernelDepfileTest LANGUAGES NONE)
                # Take the hipcc custom-command branch, as on Windows.
                set(WIN32 TRUE)
                set(HIP_PATH "{(self.root / "hip").as_posix()}")
                include("{HIP_UTILS.as_posix()}")
                _hip_compile_sources(kernels "src/kernel.hip" "" "" "gfx1100" objs)
                add_custom_target(kernels ALL DEPENDS ${{objs}})
                """
            )
        )

    def configure(self, generator):
        self.build_dir = self.root / "build"
        configure = subprocess.run(
            [CMAKE, "-G", generator, "-S", str(self.root), "-B", str(self.build_dir)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(configure.returncode, 0, configure.stdout + configure.stderr)

    def ninja(self, *args):
        result = subprocess.run(
            [NINJA, "-C", str(self.build_dir), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def check_header_edit_rebuilds_kernel(self, *config):
        self.ninja(*config)
        self.assertIn("no work to do", self.ninja("-n", *config))
        mtime = self.header.stat().st_mtime + 10
        os.utime(self.header, (mtime, mtime))
        self.assertIn("Compiling HIP source: kernel.hip", self.ninja("-n", *config))

    def test_single_config(self):
        self.configure("Ninja")
        self.check_header_edit_rebuilds_kernel()

    def test_multi_config(self):
        # Per-config objects: the depfile path carries $<CONFIG>.
        self.configure("Ninja Multi-Config")
        self.check_header_edit_rebuilds_kernel("-f", "build-Release.ninja")


if __name__ == "__main__":
    unittest.main()

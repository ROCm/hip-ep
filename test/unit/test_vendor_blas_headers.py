#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU/network-free checks of the real vendor-off header resolution rules.

Selection fixtures are intentionally not compilable SDKs. The companion native
VendorBlasStubUnitTest compiles and links the shim against real official headers.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CMAKE = shutil.which("cmake")
REPO = Path(__file__).resolve().parents[2]
MODULE = REPO / "cmake/VendorBlasHeaders.cmake"
REQUIRED = (
    "hipblaslt/hipblaslt.h",
    "hipblaslt/hipblaslt-ext.hpp",
    "hipblaslt/hipblaslt-types.h",
    "hipblaslt/hipblaslt_float8.h",
    "hipblaslt/hipblaslt-export.h",
    "hipblaslt/hipblaslt-version.h",
    "hipblas-common/hipblas-common.h",
)


@unittest.skipUnless(CMAKE, "CMake is required")
class VendorBlasHeadersTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(
            prefix="hip-ep-blas-headers-test-",
            dir="/tmp" if os.name == "posix" else None,
        )
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sdk = self.root / "sdk"

    def headers(self, prefix):
        include = prefix / "include"
        for name in REQUIRED:
            path = include / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("// Selection fixture only.\n", encoding="utf-8")
        return include

    def configure(self, setup="", *, resolve=True):
        pins = []
        for line in (REPO / "cmake/deps.txt").read_text().splitlines():
            if line.startswith(("hipblaslt_headers;", "hipblas_common_headers;")):
                name, url, commit = line.split(";")
                pins.extend(
                    (f'set(DEP_URL_{name} "{url}")', f'set(DEP_HASH_{name} "{commit}")')
                )
        (self.root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(VendorBlasHeadersTest LANGUAGES NONE)\n"
            "set(BUILD_MOCK_RUNTIME OFF)\n"
            "set(HIPDNN_EP_DISABLE_VENDOR_BLAS ON)\n"
            'set(HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS OFF CACHE BOOL "")\n'
            f'set(THEROCK_DIST "{self.sdk.as_posix()}")\n'
            + "\n".join(pins)
            + f'\ninclude("{MODULE.as_posix()}")\n'
            + setup
            + (
                "\nhip_ep_resolve_vendor_blas_headers(selected dependencies)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/selected.txt" "${selected}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/dependencies.txt" "${dependencies}")\n'
                if resolve
                else "\n"
            ),
            encoding="utf-8",
        )
        return subprocess.run(
            [CMAKE, "-S", str(self.root), "-B", str(self.root / "build")],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def assert_selected(self, setup, expected):
        result = self.configure(setup)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.root / "build/selected.txt").read_text(), expected)

    def test_mock_does_not_resolve_vendor_headers(self):
        self.assert_selected("set(BUILD_MOCK_RUNTIME ON)", "")

    def test_vendor_enabled_does_not_use_header_only_fallback(self):
        self.assert_selected("set(HIPDNN_EP_DISABLE_VENDOR_BLAS OFF)", "")

    def test_complete_sdk_needs_no_download_and_tracks_headers(self):
        include = self.headers(self.sdk)
        extra = include / "hipblaslt/extra-transitive.h"
        extra.write_text("// dependency fixture\n")
        self.assert_selected("", include.as_posix())
        tracked = (self.root / "build/dependencies.txt").read_text().split(";")
        self.assertIn(extra.as_posix(), tracked)
        for name in REQUIRED:
            self.assertIn((include / name).as_posix(), tracked)

    def test_explicit_include_root_takes_precedence(self):
        self.headers(self.sdk)
        include = self.headers(self.root / "explicit")
        self.assert_selected(
            f'set(HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR "{include.as_posix()}")',
            include.as_posix(),
        )

    def test_incomplete_explicit_root_fails_instead_of_silently_fetching(self):
        include = self.headers(self.root / "incomplete")
        (include / "hipblas-common/hipblas-common.h").unlink()
        result = self.configure(
            f'set(HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR "{include.as_posix()}")'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is incomplete", result.stderr)
        self.assertIn("hipblas-common/hipblas-common.h", result.stderr)

    def test_missing_headers_offline_fail_during_configuration(self):
        result = self.configure()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or mismatched vendor BLAS header", result.stderr)
        self.assertIn("HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR", result.stderr)

    def test_downloaded_bytes_are_checked_and_reused_offline(self):
        upstream = self.root / "upstream.h"
        upstream.write_bytes(b"// pinned test fixture\n")
        expected = hashlib.sha256(upstream.read_bytes()).hexdigest()
        destination = self.root / "cached.h"
        request = (
            f'hip_ep_fetch_vendor_blas_header("{upstream.as_uri()}" '
            f'"{expected}" "{destination.as_posix()}")'
        )
        result = self.configure(
            "set(HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS ON)\n" + request,
            resolve=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(destination.read_bytes(), upstream.read_bytes())
        upstream.unlink()  # A cache hit must not touch the original URL.
        result = self.configure(request, resolve=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        destination.write_bytes(b"// tampered cache\n")
        result = self.configure(request, resolve=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or mismatched", result.stderr)

    def test_bad_download_cannot_replace_a_cached_header(self):
        upstream = self.root / "upstream.h"
        upstream.write_bytes(b"wrong bytes\n")
        destination = self.root / "cached.h"
        destination.write_bytes(b"original bytes\n")
        result = self.configure(
            "set(HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS ON)\n"
            f'hip_ep_fetch_vendor_blas_header("{upstream.as_uri()}" '
            f'"{"0" * 64}" "{destination.as_posix()}")',
            resolve=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA256 mismatch", result.stderr)
        self.assertEqual(destination.read_bytes(), b"original bytes\n")


@unittest.skipUnless(
    CMAKE and os.name == "posix" and shutil.which("make"),
    "These configure-only Windows-branch fixtures require CMake/Make on POSIX",
)
class VendorBlasStubBuildTests(unittest.TestCase):
    """Exercise the real CMake branch without pretending to compile Windows code."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(
            prefix="hip-ep-blas-build-test-", dir="/tmp"
        )
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sdk = self.root / "SDK with spaces"
        for name in ("cmake", "lib"):
            (self.root / name).symlink_to(REPO / name, target_is_directory=True)
        for name in REQUIRED:
            header = self.sdk / "include" / name
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text("// Configure-only header fixture.\n", encoding="utf-8")

    def configure(
        self,
        *,
        windows=True,
        crt="MultiThreaded",
        config="Release",
        in_tree=True,
        mock=False,
        vendor_off=True,
    ):
        compiler = self.root / "LLVM with spaces" / "clang.exe"
        compiler.parent.mkdir(exist_ok=True)
        compiler.touch()  # Never executed; just an imported tool for generation.
        tool = (
            f"add_executable(clang IMPORTED GLOBAL)\n"
            f'set_target_properties(clang PROPERTIES IMPORTED_LOCATION "{compiler}")'
            if in_tree
            else f'set(_blas_test_clang "{compiler}")'
        )
        (self.root / "CMakeLists.txt").write_text(
            f'''cmake_minimum_required(VERSION 3.20)
project(VendorBlasStubBuildFixture LANGUAGES CXX)
enable_testing()
set(WIN32 {"TRUE" if windows else "FALSE"})
set(MSVC {"TRUE" if windows else "FALSE"})
set(BUILD_MOCK_RUNTIME {"ON" if mock else "OFF"})
set(HIPDNN_EP_DISABLE_VENDOR_BLAS {"ON" if vendor_off else "OFF"})
set(HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS OFF)
set(THEROCK_DIST "{self.sdk.as_posix()}")
set(CMAKE_MSVC_RUNTIME_LIBRARY "{crt}")
add_library(HipSchemasLib INTERFACE)
{tool}
add_subdirectory("{REPO.as_posix()}/test/runtime" runtime)
if(TARGET test-vendor-blas-stub)
  file(GENERATE OUTPUT "${{CMAKE_BINARY_DIR}}/shim-type.txt"
    CONTENT "$<TARGET_PROPERTY:test-vendor-blas-stub,TYPE>")
endif()
''',
            encoding="utf-8",
        )
        result = subprocess.run(
            [
                CMAKE,
                "-S",
                str(self.root),
                "-B",
                str(self.root / "build"),
                "-G",
                "Unix Makefiles",
                f"-DCMAKE_BUILD_TYPE={config}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (
            self.root / "build/runtime/CMakeFiles/test-vendor-blas-stub.dir/build.make"
        )

    def test_windows_uses_clang_only_for_shim_and_tracks_headers(self):
        rules = self.configure().read_text()
        self.assertIn("--driver-mode=cl", rules)
        self.assertIn("/MT ", rules)
        self.assertNotIn("/MD ", rules)
        self.assertIn("/DHIPBLASLT_STATIC_DEFINE", rules)
        self.assertIn("hipblaslt-ext.hpp", rules)
        self.assertIn("vendor_blas_stub.cpp", rules)
        self.assertIn("test_vendor_blas_stub.cpp", rules)
        self.assertEqual((self.root / "build/shim-type.txt").read_text(), "UTILITY")
        tests = (self.root / "build/runtime/CTestTestfile.cmake").read_text()
        self.assertIn("vendor-blas-stub/Release/test-vendor-blas-stub.exe", tests)

    def test_windows_debug_static_crt(self):
        rules = self.configure(
            crt="MultiThreaded$<$<CONFIG:Debug>:Debug>", config="Debug"
        ).read_text()
        self.assertIn("/MTd ", rules)
        self.assertIn("/Od ", rules)
        self.assertNotIn("/DNDEBUG", rules)

    def test_windows_dynamic_crt(self):
        rules = self.configure(crt="MultiThreadedDLL").read_text()
        self.assertIn("/MD ", rules)
        self.assertNotIn("/MT ", rules)

    def test_windows_default_debug_crt(self):
        rules = self.configure(crt="", config="Debug").read_text()
        self.assertIn("/MDd ", rules)

    def test_windows_prebuilt_clang_path(self):
        rules = self.configure(in_tree=False).read_text()
        self.assertIn("LLVM with spaces/clang.exe", rules)
        self.assertIn("--driver-mode=cl", rules)

    def test_non_windows_keeps_native_executable(self):
        rules = self.configure(windows=False).read_text()
        self.assertNotIn("--driver-mode=cl", rules)
        self.assertEqual((self.root / "build/shim-type.txt").read_text(), "EXECUTABLE")

    def test_mock_does_not_add_shim_test(self):
        self.configure(mock=True)
        self.assertFalse((self.root / "build/shim-type.txt").exists())

    def test_vendor_enabled_does_not_add_shim_test(self):
        self.configure(vendor_off=False)
        self.assertFalse((self.root / "build/shim-type.txt").exists())


if __name__ == "__main__":
    unittest.main()

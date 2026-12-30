#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Native cross-platform build driver for onnx-hipdnn-ep.

Structured after ONNX Runtime's tools/ci_build/build.py (logging, run_subprocess,
update_submodules, --config/--cmake_generator/--cmake_extra_defines/
--skip_submodule_sync conventions) but deliberately plain: it ensures
submodules, sets up the platform compiler environment, picks the GPU arch, runs
the cmake configure/build/install for this project's artifacts -- the MorphiZen
EP shared library (libhipgpu.so / hipgpu.dll) plus the HIP MLIR
tools -- and (on Linux) bundles the runtime .so into a self-contained install/.

All C++ dependency *acquisition* is delegated to cmake/deps.cmake: LLVM/MLIR/LLD
(from-source fallback), protobuf/flatbuffers (from source), ONNX Runtime
(official release download), and the TheRock ROCm SDK (auto-download). This
script does NOT build or cache those itself -- caching and any
build-into-a-prefix optimization are a CI concern (see
.github/workflows/linux-build.yml), and CI injects its cached prefixes via
--cmake_prefix_path. It also does NOT build onnxruntime-genai (OGA).

Layout (siblings of the repo, matching docs/quick_start.md and CI):
    <workspace>/<repo>/          project source (this repo)
    <workspace>/build/<repo>/    cmake build tree (+ _therock, _deps)
    <workspace>/install/         install prefix (self-contained on Linux)

Usage:
    python build.py                       # real build, auto-detect arch
    python build.py --mock                # mock runtime (no GPU/HIP/TheRock)
    python build.py --hip_arch gfx1151    # explicit GPU arch
    python build.py --cmake_prefix_path "/x/llvm-install;/x/ort-install"
    python build.py --clean               # remove build/ + install/
"""

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
WORKSPACE = REPO.parent
PROJECT_NAME = REPO.name
IS_WINDOWS = os.name == "nt"

logging.basicConfig(format="[build] %(message)s", level=logging.INFO)
log = logging.getLogger("hipdnn-ep.build")


# ---------------------------------------------------------------------------
# Errors + subprocess helper (ONNX Runtime style)
# ---------------------------------------------------------------------------


class BuildError(Exception):
    pass


def run_subprocess(args, cwd=None, env=None, capture_stdout=False):
    """Run a command (sequence of str/Path), echoing it. Raises on failure."""
    if isinstance(args, str):
        raise ValueError("args should be a sequence of strings, not a string")
    args = [str(a) for a in args]
    my_env = os.environ.copy()
    if env:
        my_env.update(env)
    log.info(" ".join(shlex.quote(a) for a in args))
    return subprocess.run(
        args,
        cwd=cwd,
        env=my_env,
        check=True,
        stdout=subprocess.PIPE if capture_stdout else None,
        text=True if capture_stdout else None,
    )


def step(msg):
    bar = "=" * 68
    print(f"\n{bar}\n> {msg}\n{bar}", flush=True)


def have_tool(name):
    return shutil.which(name) is not None


def _check_python_version():
    if sys.version_info[:2] < (3, 8):
        raise BuildError(f"Python 3.8+ required; found {sys.version.split()[0]}")


# ---------------------------------------------------------------------------
# Submodules + platform toolchain
# ---------------------------------------------------------------------------


# The one submodule: the Loom compiler source, read only by HIP_EP_ENABLE_LOOM
# builds.
LOOM_SUBMODULE = "third_party/hrx-system"


def loom_enabled(args, build_dir):
    """True when this configure turns HIP_EP_ENABLE_LOOM on: the last
    --cmake_extra_defines entry for it decides, otherwise the build tree's
    cache."""
    for define in reversed(args.cmake_extra_defines):
        name, _, value = define.partition("=")
        if name.partition(":")[0] == "HIP_EP_ENABLE_LOOM":
            return value.upper() in ("ON", "TRUE", "YES", "Y", "1")
    return _cmake_cache_flag(build_dir, "HIP_EP_ENABLE_LOOM")


def update_submodules(loom):
    # MorphiZen is vendored in-tree as a git subtree. Only Loom builds need the
    # third_party/hrx-system submodule, so only they initialize it, shallow and
    # at the gitlink's commit. A checkout that already exists is left alone;
    # CMake reports one that is not at the gitlink's commit.
    if not loom:
        return
    log.info(f"Checking the {LOOM_SUBMODULE} submodule ...")
    status = subprocess.run(
        ["git", "submodule", "status", "--", LOOM_SUBMODULE],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        check=True,
    ).stdout
    if not status.strip().startswith("-"):
        log.info("  submodule OK.")
        return
    log.info(f"  initializing {LOOM_SUBMODULE} ...")
    run_subprocess(["git", "submodule", "sync", "--", LOOM_SUBMODULE], cwd=str(REPO))
    run_subprocess(
        ["git", "submodule", "update", "--init", "--depth", "1", "--", LOOM_SUBMODULE],
        cwd=str(REPO),
    )


def default_generator():
    # Ninja everywhere it is available, which on Windows means any developer
    # shell: VS ships ninja.exe and the Windows CI jobs already pass
    # `--cmake_generator Ninja`, so this makes the default the configuration
    # that is actually exercised. It also matters for the in-tree LLVM build
    # (ENABLE_ROCMLIRTRITON), where cmake/deps.cmake consumes single-config
    # build-tree paths such as ${CMAKE_BINARY_DIR}/lib/cmake/mlir that a
    # multi-config generator does not produce.
    #
    # Outside a developer shell there is no ninja, so fall back to the Visual
    # Studio generator, which locates MSVC itself. Pinned to 2022 (VS 17)
    # rather than probed: that is the toolset CI builds with, and the dependency
    # set is not yet green on VS 18. Pass --cmake_generator to override.
    if IS_WINDOWS and not have_tool("ninja"):
        return "Visual Studio 17 2022"
    return "Ninja"


def check_toolchain(generator):
    for tool in ("cmake", "git"):
        if not have_tool(tool):
            raise BuildError(f"required tool not found on PATH: {tool}")
    if generator == "Ninja" and not have_tool("ninja"):
        raise BuildError("Ninja generator selected but 'ninja' is not on PATH")
    if IS_WINDOWS:
        # The Visual Studio generator finds MSVC on its own. For Ninja we rely on
        # the caller having loaded the MSVC environment (run from an "x64 Native
        # Tools Command Prompt for VS"), exactly as ONNX Runtime's build expects.
        if generator == "Ninja" and not have_tool("cl"):
            raise BuildError(
                "cl.exe not on PATH; for the Ninja generator on Windows run from "
                "an 'x64 Native Tools Command Prompt for VS' (or pass "
                "--cmake_generator 'Visual Studio 17 2022')."
            )
    elif not (have_tool("c++") or have_tool("g++") or have_tool("clang++")):
        raise BuildError("no C++ compiler (c++/g++/clang++) on PATH")


# ---------------------------------------------------------------------------
# GPU architecture detection (no ROCm/TheRock needed)
#   Linux:   amdgpu kernel sysfs (/sys/class/kfd)
#   Windows: the driver-provided HIP runtime (amdhip64_*.dll), via ctypes
# ---------------------------------------------------------------------------


def _detect_hip_arch_windows():
    """Read gcnArchName from the driver-provided HIP runtime via ctypes.

    Loads amdhip64_*.dll (shipped by the GPU driver in System32 -- no ROCm or
    TheRock needed) and reads gcnArchName through the fixed hipDeviceProp_t
    offsets, mirroring LLVM's offload-arch. Returns a gfx string or None.
    """
    import ctypes

    # gcnArchName offset matches HIP's R0600 (6.x+) hipDeviceProp_t layout.
    class _PropR0600(ctypes.Structure):
        _fields_ = [
            ("_pad", ctypes.c_char * 1160),
            ("gcnArchName", ctypes.c_char * 256),
            ("_pad2", ctypes.c_char * 56),
        ]

    for dll in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
        try:
            lib = ctypes.WinDLL(dll)
        except OSError:
            continue
        try:
            get_count = lib.hipGetDeviceCount
            get_props = lib.hipGetDevicePropertiesR0600
        except AttributeError:
            continue
        count = ctypes.c_int(0)
        if get_count(ctypes.byref(count)) != 0 or count.value <= 0:
            continue
        prop = _PropR0600()
        if get_props(ctypes.byref(prop), 0) != 0:
            continue
        name = prop.gcnArchName.decode("ascii", "ignore").strip()
        if name:
            return name.split(":", 1)[0]  # drop feature flags (gfx1151:xnack-)
    return None


def _detect_hip_arch_linux():
    """Read gfx_target_version from /sys/class/kfd topology (no ROCm needed).

    gfx_target_version encodes the arch as major*10000 + minor*100 + step
    (e.g. 110501 -> gfx1151, 90010 -> gfx90a). The CPU node reports 0.
    Returns a gfx string or None.
    """
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if not nodes.is_dir():
        return None
    for props in sorted(nodes.glob("*/properties")):
        try:
            text = props.read_text()
        except OSError:
            continue
        ver = None
        for ln in text.splitlines():
            if ln.startswith("gfx_target_version "):
                ver = int(ln.split()[1])
                break
        if not ver:
            continue
        major, minor, step = ver // 10000, (ver // 100) % 100, ver % 100
        return f"gfx{major}{minor:x}{step:x}"
    return None


def detect_hip_arch():
    """Detect the local AMD GPU's gfx arch (TheRock-free). Returns gfx or None."""
    return _detect_hip_arch_windows() if IS_WINDOWS else _detect_hip_arch_linux()


# ---------------------------------------------------------------------------
# Configure / build / install (deps resolved by cmake/deps.cmake)
#
# The Windows host compiler is MSVC cl.exe, which is what this project's own
# sources are written for (morphizen/cmake/compile_options.msvc.cmake tunes
# /W4 /WX for it). CMake picks it up from the environment, so there is nothing
# to provision: name no CMAKE_*_COMPILER and either let the Visual Studio
# generator locate it or run Ninja from a developer shell. rocMLIR used to
# block this -- it FATAL_ERRORed on cl.exe right after project() -- until
# ROCm/rocmlirTriton#538 added the ROCMLIR_ALLOW_MSVC opt-out that
# cmake/deps.cmake now sets.
# ---------------------------------------------------------------------------


def generate_build_tree(args, build_dir, prefix_paths, hip_arch, mock):
    step(f"Configure (HIP_ARCHITECTURES={hip_arch or 'mock'})")
    cmd = ["cmake", "-S", str(REPO), "-B", str(build_dir), "-G", args.cmake_generator]
    # The Visual Studio (multi-config) generator needs the target platform via -A
    # (Ninja/Makefiles take the build type via CMAKE_BUILD_TYPE only).
    if args.cmake_generator.startswith("Visual Studio"):
        cmd += ["-A", "x64"]
    cmd += [
        f"-DCMAKE_BUILD_TYPE={args.config}",
        f"-DCMAKE_INSTALL_PREFIX={args.install_dir}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    # The wheels need the real runtime. Linux has only the PyTorch wheel, which
    # python/CMakeLists.txt skips when the PyTorch frontend is not built.
    # Always set explicitly: an omitted flag would keep a cached ON value.
    build_wheel = not mock and not args.skip_wheel
    cmd.append(f"-DBUILD_PYTHON_WHEEL={'ON' if build_wheel else 'OFF'}")
    if prefix_paths:
        # CMAKE_PREFIX_PATH always uses ';' as the list separator.
        cmd.append("-DCMAKE_PREFIX_PATH=" + ";".join(prefix_paths))
    if mock:
        cmd.append("-DBUILD_MOCK_RUNTIME=ON")
    else:
        cmd.append("-DBUILD_MOCK_RUNTIME=OFF")
        cmd.append(f"-DHIP_ARCHITECTURES={hip_arch}")
        if args.therock_dist:
            cmd.append(f"-DTHEROCK_DIST={args.therock_dist}")
    if IS_WINDOWS:
        cmd.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded")
    if have_tool("sccache"):
        cmd += [
            "-DCMAKE_C_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache",
        ]
    cmd.append(f"-DPython3_EXECUTABLE={sys.executable}")
    # Arbitrary -D escape hatch (ORT-style --cmake_extra_defines KEY=VALUE).
    for define in args.cmake_extra_defines:
        cmd.append(f"-D{define}")
    run_subprocess(cmd)


def _cmake_cache_flag(build_dir, name):
    """True when CMakeCache.txt records name:BOOL=ON (or name:STRING=ON)."""
    cache = Path(build_dir) / "CMakeCache.txt"
    if not cache.exists():
        return False
    prefix = f"{name}:"
    for line in cache.read_text(errors="ignore").splitlines():
        if line.startswith(prefix) and line.rstrip().endswith("=ON"):
            return True
    return False


def _llvm_built_from_source(build_dir):
    """True when cmake/deps.cmake built LLVM in-tree (embedded sub-build)."""
    cache = Path(build_dir) / "CMakeCache.txt"
    if not cache.exists():
        return False
    for line in cache.read_text(errors="ignore").splitlines():
        if line.startswith("HIPDNN_LLVM_EMBEDDED:") and line.rstrip().endswith("ON"):
            return True
    return False


def build_targets(args, build_dir):
    step("Build")
    run_subprocess(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            args.config,
            "--parallel",
            str(args.parallel),
        ]
    )
    # The embedded LLVM sub-build marks lld EXCLUDE_FROM_ALL, so the main build
    # never produces it. The runtime per-model link (`clang++ -fuse-ld=lld`)
    # needs ld.lld next to the in-tree clang++, so build it explicitly by name.
    # (We cannot pull lld into the CMake graph via add_dependencies -- that
    # corrupts LLVM's install(EXPORT); see cmake/deps.cmake.) clang itself is
    # already built as a dependency of lib/Runtime's bitcode step.
    # ld.lld is only required by the opt-in native artifact link
    # (clang++ -fuse-ld=lld). The default LLVM IR path does not use it.
    if (
        _llvm_built_from_source(build_dir)
        and not IS_WINDOWS
        and _cmake_cache_flag(build_dir, "HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS")
    ):
        step("Build in-tree lld (runtime device-link toolchain)")
        run_subprocess(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                args.config,
                "--parallel",
                str(args.parallel),
                "--target",
                "lld",
            ]
        )
    step("Install")
    run_subprocess(["cmake", "--install", str(build_dir), "--config", args.config])


def run_tests(args, build_dir):
    """Run the MLIR lit suite and the GPU-free compiler and runtime CTests."""
    step("Test (check-hip-mlir-lit)")
    run_subprocess(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            args.config,
            "--target",
            "check-hip-mlir-lit",
        ]
    )

    # GPU-free ctest unit suites (built as part of the default target above).
    # GPU / hip-test e2e suites are not invoked here.
    step("Test (compiler/runtime GPU-free unit tests)")
    run_subprocess(
        [
            "ctest",
            "--test-dir",
            str(build_dir),
            "-C",
            args.config,
            "-R",
            "MlirGraphInputs|"
            "StaticPlugins|OutputAllocator|LdsBarrierArchGate|EtRelKernelGate"
            "|DescriptorPlanUnit|AdaptiveBenchmark"
            "|RuntimeLoweringContractsUnit|MatMulNBitsAutotune|HipLegacyTableGen"
            "|HipDeviceSelectionUnit|KvMirrorRuntimeUnitTest"
            "|LinearAttentionRuntimeUnitTest|PoolDomainPolicyUnit|GemmLut"
            "|ArtifactAbiFingerprintUnit"
            # The rocMLIR conv rules: the Winograd gate lists and instance
            # pick, the channels-last pass, the artifact target and the
            # problem key (registered only with ENABLE_ROCMLIRTRITON), and the
            # tuning-table lookup and unpacking.
            "|^WinogradGateUnit$|^WinogradRuleUnit$|^RocMlirTargetUnit$"
            "|^RocMlirProblemKeyUnit$|^RocMlirChannelsLastUnit$"
            "|^NearestConvTuneUnit$|^ProblemCacheGunzipUnit$"
            # The Loom backend's and the packed-matmul path's tests; those
            # needing a GPU exit 77 (skipped).
            r"|^Loom\.|^PackedMatmulImage$|^PackedMatmulLaunch$|^HipepBackendUnitTest$"
            r"|^HipepBackend\.PackedMatmulRouting$|^HipepBackend\.GpuGraph$"
            "|PyTorchPythonUnit",
            "--output-on-failure",
        ]
    )


# ---------------------------------------------------------------------------
# Arguments + main
# ---------------------------------------------------------------------------


def parse_arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--config",
        default="Release",
        choices=["Release", "RelWithDebInfo", "Debug"],
        help="build configuration (default: Release)",
    )
    p.add_argument("--build_dir", default=str(WORKSPACE / "build" / PROJECT_NAME))
    p.add_argument("--install_dir", default=str(WORKSPACE / "install"))
    p.add_argument(
        "--cmake_generator",
        default=None,
        help="cmake generator (default: 'Visual Studio 17 2022' on Windows, Ninja elsewhere)",
    )
    p.add_argument(
        "--cmake_extra_defines",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra -D<KEY=VALUE> forwarded to cmake configure (repeatable)",
    )
    p.add_argument(
        "--cmake_prefix_path",
        default="",
        help="extra prefixes (';'-separated) forwarded to CMAKE_PREFIX_PATH, "
        "e.g. CI-built/cached llvm-install;ort-install",
    )
    p.add_argument(
        "--therock_dist",
        default="",
        help="path to a TheRock ROCm SDK (else cmake/deps.cmake auto-downloads)",
    )
    p.add_argument(
        "--hip_arch",
        default="",
        help="GPU arch (e.g. gfx1151); auto-detected on Linux if unset",
    )
    p.add_argument(
        "--mock", action="store_true", help="mock runtime (no GPU/HIP/TheRock)"
    )
    p.add_argument(
        "--skip_submodule_sync",
        action="store_true",
        help="do not sync/update git submodules",
    )
    p.add_argument(
        "--clean", action="store_true", help="remove build/ and install/ then exit"
    )
    p.add_argument(
        "--skip_build", action="store_true", help="configure only; do not build/install"
    )
    p.add_argument(
        "--skip_wheel",
        action="store_true",
        help="do not build the Python wheels (built by default on real builds; "
        "on Linux only the PyTorch wheel, with HIPDNN_EP_BUILD_PYTORCH=ON)",
    )
    p.add_argument(
        "--skip_tests",
        action="store_true",
        help="do not run the LIT tests after install",
    )
    p.add_argument("--allow_running_as_root", action="store_true")
    p.add_argument("-j", "--parallel", type=int, default=os.cpu_count() or 4)
    return p.parse_args()


def main():
    log.debug("argv: %s", " ".join(shlex.quote(a) for a in sys.argv[1:]))
    _check_python_version()
    args = parse_arguments()

    build_dir = Path(args.build_dir)
    install_dir = Path(args.install_dir)
    prefix_paths = [
        s for s in args.cmake_prefix_path.replace(os.pathsep, ";").split(";") if s
    ]

    if args.clean:
        for d in (build_dir, install_dir):
            if d.exists():
                log.info(f"removing {d}")
                shutil.rmtree(d)
        log.info("clean complete.")
        return

    if not IS_WINDOWS and os.geteuid() == 0 and not args.allow_running_as_root:
        raise BuildError(
            "Running as root is not allowed. Pass --allow_running_as_root to override."
        )

    log.info(f"REPO={REPO}")
    log.info(f"WORKSPACE={WORKSPACE}")
    log.info(f"platform={'windows' if IS_WINDOWS else 'linux'}  jobs={args.parallel}")

    args.cmake_generator = args.cmake_generator or default_generator()
    log.info(f"cmake generator: {args.cmake_generator}")

    if not args.skip_submodule_sync:
        update_submodules(loom_enabled(args, build_dir))
    check_toolchain(args.cmake_generator)

    mock = args.mock
    hip_arch = args.hip_arch.strip()
    if not mock and not hip_arch:
        hip_arch = detect_hip_arch() or ""
        if hip_arch:
            log.info(f"auto-detected HIP_ARCHITECTURES={hip_arch}")
        else:
            log.info("no AMD GPU detected and no --hip_arch; falling back to --mock")
            mock = True

    generate_build_tree(args, build_dir, prefix_paths, hip_arch, mock)
    if args.skip_build:
        log.info("configure done; skipping build (--skip_build).")
        return
    build_targets(args, build_dir)

    if not args.skip_tests:
        run_tests(args, build_dir)

    step("DONE")
    log.info(f"install tree: {install_dir}")


if __name__ == "__main__":
    try:
        main()
    except BuildError as exc:
        log.error(str(exc))
        sys.exit(1)

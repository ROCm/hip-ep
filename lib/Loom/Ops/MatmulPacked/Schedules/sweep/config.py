#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Settings shared by the sweep stages: the work directory, the configured
hip-ep build and the tools the stages run.

Paths come from a JSON settings file (--settings), with defaults read from the
build directory's CMakeCache.txt, so a configured Loom build with its tests is
all a sweep needs. Every path may be absolute or relative to the settings
file."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

# The packed-matmul schedule folder (Ops/MatmulPacked/Schedules) and its table
# generator.
SCHEDULES = Path(__file__).resolve().parents[1]
GENERATOR = SCHEDULES / "generator"
SOURCE = SCHEDULES.parents[4]
# Where a build packages each processor's table (Schedules/schedules.cmake),
# relative to the build directory.
PACKAGED_TABLES = Path("share/hip-ep/loom/recipes/matmul/schedules/targets")
LOOM_TESTS = SOURCE / "test" / "unit" / "loom"

# The sweep's measurement protocol: every launch reads its weights from memory
# (the weights rotate through copies of at least COLD_BYTES), WARMUPS launches
# bring the clocks up, then each of the samples is one kernel time from a
# rocprofv3 trace. The warm-up also lasts at least WARMUP_SECONDS: 200
# launches of a 50-130 us kernel take 10-26 ms, too short for the card's
# clocks to settle, so whole processes sampled in different clock states,
# 6-18% apart on gfx1201; with the floor the same points vary by 1-3% between
# processes. The runner keeps launching until the warm-up's measured time
# reaches the floor, at most WARMUP_LAUNCH_CAP launches, and reports the
# launches and seconds it ran for each M. Sources measured before protocol 2
# (the shipped tables' sources among them) warmed up with 200 launches by
# count and say so in their provenance.
WARMUPS = 200
WARMUP_SECONDS = 0.3
WARMUP_LAUNCH_CAP = 1000000
SAMPLES = 5
RESAMPLES = 25
COLD_BYTES = 128 << 20

# The version of the runner's measurement protocol (test-loom-packed-device
# protocol) these stages expect. Version 2 is the measured warm-up floor. The
# build stage installs the runner it just built and checks it; the time stage
# checks the installed runner, every timed M's report and the completed units
# it would resume, so no record claims a protocol its runner did not apply.
MEASUREMENT_PROTOCOL = 2

EXAMPLE = {
    "work": "sweep-work",
    "build": "build",
    "compute_units": 40,
}


def cmake_cache(build):
    """{name: value} of a build directory's CMakeCache.txt."""
    cache = {}
    path = Path(build) / "CMakeCache.txt"
    if not path.exists():
        return cache
    for line in path.read_text().splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line:
            continue
        name_type, value = line.split("=", 1)
        cache[name_type.split(":", 1)[0]] = value
    return cache


class Settings:
    """The sweep's settings.

    work           directory for every stage's output (plan, inputs, builds,
                   predictions, runs)
    build          a configured hip-ep build with HIP_EP_ENABLE_LOOM and the
                   Loom tests; the build stage reconfigures it per forced
                   table and restores it afterwards
    compute_units  the target GPU's physical CU count (the compiler sizes
                   grids by it)
    cmake          command list that configures (default ["cmake"])
    build_command  command list that builds targets (default
                   ["cmake", "--build"])
    mlir_translate, clang, gguf_py, ggml_reference
                   default to the build's HIP_LOOM_TEST_MLIR_TRANSLATE,
                   CLANG_EXECUTABLE, HIP_EP_LOOM_TEST_GGUF_PY and
                   HIP_EP_LOOM_TEST_GGML_REFERENCE
    rocprofv3      default: $ROCM_PATH/bin/rocprofv3, else rocprofv3 on PATH
    jobs           parallel image compiles (default 8)"""

    def __init__(self, path=None, overrides=None):
        values = {}
        base = Path.cwd()
        if path:
            path = Path(path)
            values = json.loads(path.read_text())
            base = path.resolve().parent
        values.update({k: v for k, v in (overrides or {}).items() if v is not None})

        def resolve(value):
            return (base / value).resolve() if value else None

        if "work" not in values or "build" not in values:
            raise SystemExit("settings need 'work' and 'build' (see --help)")
        self.work = resolve(values["work"])
        self.build = resolve(values["build"])
        cache = cmake_cache(self.build)
        self.source = Path(cache.get("CMAKE_HOME_DIRECTORY", SOURCE))
        self.compute_units = int(values.get("compute_units", 0)) or None
        self.cmake = values.get("cmake", ["cmake"])
        self.build_command = values.get("build_command", ["cmake", "--build"])
        self.jobs = int(values.get("jobs", 8))
        self.mlir_translate = resolve(
            values.get("mlir_translate") or cache.get("HIP_LOOM_TEST_MLIR_TRANSLATE")
        )
        self.clang = resolve(values.get("clang") or cache.get("CLANG_EXECUTABLE"))
        self.gguf_py = resolve(
            values.get("gguf_py") or cache.get("HIP_EP_LOOM_TEST_GGUF_PY")
        )
        self.ggml_reference = resolve(
            values.get("ggml_reference") or cache.get("HIP_EP_LOOM_TEST_GGML_REFERENCE")
        )
        self.schedule_dir = cache.get("HIP_EP_LOOM_SCHEDULE_DIR")
        rocprof = values.get("rocprofv3")
        if not rocprof and os.environ.get("ROCM_PATH"):
            rocprof = Path(os.environ["ROCM_PATH"]) / "bin" / "rocprofv3"
        self.rocprofv3 = resolve(rocprof) if rocprof else shutil.which("rocprofv3")

    def require(self, *names):
        missing = [name for name in names if not getattr(self, name)]
        if missing:
            raise SystemExit(f"missing settings: {', '.join(missing)} (see --help)")

    def plan(self):
        path = self.work / "plan.json"
        if not path.exists():
            raise SystemExit(f"no plan in {self.work}: run the plan stage first")
        return json.loads(path.read_text())


def source_commit(source):
    """The source checkout's commit, or None outside git."""
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return result.stdout.strip() or None


def file_sha256(path):
    """SHA-256 of a file's bytes, or None when it does not exist."""
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def tree_sha256(root):
    """SHA-256 over every file under |root|, in path order: each file's
    relative path and the SHA-256 of its bytes. Identifies a compiler
    package (its tools, recipes, tables and rules)."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def require_runner_protocol(runner):
    """Exits unless |runner| (test-loom-packed-device) reports
    MEASUREMENT_PROTOCOL. A runner from before versioning has no `protocol`
    mode and fails the check."""
    reported = None
    try:
        result = subprocess.run(
            [str(runner), "protocol"], capture_output=True, text=True, check=False
        )
    except OSError:
        result = None
    if result is not None and result.returncode == 0:
        try:
            reported = json.loads(result.stdout)["protocol"]
        except (ValueError, KeyError, TypeError):
            reported = None
    if reported != MEASUREMENT_PROTOCOL:
        raise SystemExit(
            f"{runner} reports measurement protocol {reported}, the sweep needs "
            f"{MEASUREMENT_PROTOCOL}: rebuild test-loom-packed-device from these "
            "sources (the build stage installs it)"
        )

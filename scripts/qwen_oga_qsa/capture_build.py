#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Record isolated compiler/runtime identities after CPU build/lit checks."""

import os
import hashlib
import platform
import subprocess
import sys

from protocol import ROOT, WORK, INSTALL, MEMORY_COUNTER, load, save, sha


def git(*arguments, cwd=ROOT):
    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "0"
    return subprocess.check_output(
        ["git", *arguments], cwd=cwd, env=env, text=True
    ).strip()


def main():
    states = {
        name: load(WORK / f"build-{name}-status.json")
        for name in ["configure", "native", "install", "lit", "counter"]
    }
    assert all(row["state"] == "passed" for row in states.values())
    names = git(
        "ls-files",
        "--",
        "CMakeLists.txt",
        "build.py",
        "cmake",
        "include",
        "lib",
        "backend-mlir-compiler",
    ).splitlines()
    sources = {name: sha(ROOT / name) for name in names if (ROOT / name).is_file()}
    libraries = {
        p.name: sha(p)
        for p in (INSTALL / "bin").iterdir()
        if p.is_file() and p.suffix.lower() in [".dll", ".exe", ".json", ".bc"]
    }
    assert {"hipgpu.dll", "custom_kernels_gfx1151.dll"} <= set(libraries)
    cache = {}
    for line in (
        (WORK / "build/CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    ):
        if ":" not in line or "=" not in line or line.startswith(("#", "//")):
            continue
        key, rest = line.split(":", 1)
        if key in [
            "CMAKE_C_COMPILER",
            "CMAKE_CXX_COMPILER",
            "CMAKE_BUILD_TYPE",
            "CMAKE_INSTALL_PREFIX",
            "CMAKE_GENERATOR",
            "HIP_ARCHITECTURES",
            "THEROCK_DIST",
            "LLVM_DIR",
            "MLIR_DIR",
            "LLD_DIR",
            "Python3_EXECUTABLE",
            "morphizen_CORE_DYNAMIC_UNIQUE_ID",
            "morphizen_ONNXRUNTIME_MORPHIZEN_EP_TARGET",
        ] or key.startswith("FETCHCONTENT_SOURCE_DIR_"):
            cache[key] = rest.split("=", 1)[1]
    alignment = load(WORK / "main-alignment.json")
    git("merge-base", "--is-ancestor", alignment["main_sha"], "HEAD")
    result = dict(
        state="compiled_cpu_checked_not_oga_qualified",
        source_head=git("rev-parse", "HEAD"),
        source_files_sha256=sources,
        source_files_normalized_lf_sha256={
            name: hashlib.sha256(
                (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for name in sources
        },
        main_alignment=alignment,
        dependency_receipts={
            name: load(WORK / (name + "-dependency.json"))
            for name in ["llvm", "oga", "ort", "therock"]
        },
        allocation_counter_sha256=sha(MEMORY_COUNTER),
        allocation_counter_source_sha256=sha(
            ROOT / "tools/turboquant/benchmark/windows_memory_counter.cpp"
        ),
        uncommitted_build_source_files=git(
            "diff",
            "--name-only",
            "--",
            "cmake",
            "include",
            "lib",
            "backend-mlir-compiler",
        ).splitlines(),
        morphizen_vendored_tree=git("rev-parse", "HEAD:morphizen"),
        morphizen_dirty=git(
            "status", "--porcelain", "--untracked-files=no", "--", "morphizen"
        ),
        binaries_sha256=libraries,
        cmake=cache,
        build_states=states,
        commands={name: load(WORK / f"build-{name}-command.json") for name in states},
        logs_sha256={name: sha(WORK / f"build-{name}.log") for name in states},
        genai_source=dict(
            repository=alignment["genai_repository"],
            base=alignment["genai_sha"],
            ref=alignment["genai_ref"],
            additional_patches=[],
            qsa_patch_applied=False,
            decoder="Native GenAI Model/Generator and released-model decoder/cache managers; existing per-Generator IndexerCache",
        ),
        platform=platform.platform(),
        python=sys.version,
        build_capture_sha256=sha(__file__),
        older_measured_installations_overwritten=False,
    )
    save(WORK / "build-proof.json", result)
    print("Recorded isolated build/CPU-check/source/binary identities", flush=True)


if __name__ == "__main__":
    main()

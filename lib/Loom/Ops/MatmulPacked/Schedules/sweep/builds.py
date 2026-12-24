#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The build stage (CPU only): one compiler per forced table, and every image
a build measures.

The packed compiler's package (recipes and schedule tables) is generated at
configure time and its hashes are compiled into the compiler, so each build b
reconfigures the hip-ep build with HIP_EP_LOOM_SCHEDULE_DIR=WORK/tables/
build<b>, rebuilds test-loom-packed-compiler and copies it with its package
to WORK/builds/<b>/{bin,share/hip-ep/loom}. It then compiles every
(encoding, storage, shape) the build measures into WORK/builds/<b>/images/
<encoding>-<storage>/<NxK>/: image.bin and grid.mlir, with the grid function
translated (mlir-translate) and built (clang) into grid.so. Every build also
rebuilds test-loom-packed-device, which predicts and times the launches,
installs it to WORK/bin and checks that it reports the sweep's measurement
protocol (config.MEASUREMENT_PROTOCOL), so a runner left from other sources
never times a resumed sweep.

The build directory keeps the last forced table until --restore configures
it back to the schedule directory it had before the first build.

Each packaged build records its identity in WORK/builds/<b>/identity.json:
the packaged table's and rules' hashes, which must equal the plan's, and a
hash of the whole package (package_sha256). A build packaged for another
table or rules is never reused: the stage exits instead."""

import concurrent.futures
import json
import shutil
import subprocess

from config import PACKAGED_TABLES, file_sha256, require_runner_protocol, tree_sha256
from inputs import Encodings


def _run(command, log, cwd=None):
    with open(log, "a") as out:
        out.write("$ " + " ".join(map(str, command)) + "\n")
        out.flush()
        subprocess.run(
            list(map(str, command)),
            cwd=cwd,
            check=True,
            stdout=out,
            stderr=subprocess.STDOUT,
        )


def configure(settings, schedule_dir, log, targets):
    _run(
        settings.cmake
        + ["-S", settings.source, "-B", settings.build]
        + [f"-DHIP_EP_LOOM_SCHEDULE_DIR={schedule_dir}"],
        log,
    )
    _run(settings.build_command + [settings.build, "--target", *targets], log)


def _original_schedule_dir(settings):
    """The schedule directory the build had before the first forced build."""
    record = settings.work / "builds" / "original-schedule-dir.txt"
    if not record.exists():
        if not settings.schedule_dir:
            raise SystemExit(f"{settings.build} has no HIP_EP_LOOM_SCHEDULE_DIR")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(settings.schedule_dir + "\n")
    return record.read_text().strip()


def package(settings, plan, build):
    out = settings.work / "builds" / str(build)
    logs = settings.work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    _original_schedule_dir(settings)
    targets = ["test-loom-packed-compiler", "test-loom-packed-device"]
    runner = settings.work / "bin" / "test-loom-packed-device"
    configure(
        settings,
        settings.work / "tables" / f"build{build}",
        logs / f"build-{build}.log",
        targets,
    )
    if out.exists():
        shutil.rmtree(out)
    (out / "bin").mkdir(parents=True)
    shutil.copy2(settings.build / "bin" / "test-loom-packed-compiler", out / "bin")
    shutil.copytree(settings.build / "share/hip-ep/loom", out / "share/hip-ep/loom")
    target = plan["target"]
    packaged = out / PACKAGED_TABLES / f"{target}.lut.json"
    forced = settings.work / "tables" / f"build{build}" / f"{target}.lut.json"
    if not packaged.exists() or packaged.read_text() != forced.read_text():
        raise SystemExit(
            f"build {build}: the packaged {target} table is not the forced one"
        )
    identity = {
        "target": target,
        "table_sha256": file_sha256(packaged),
        "rules_sha256": file_sha256(out / PACKAGED_TABLES / f"{target}_rules.loom"),
        "package_sha256": tree_sha256(out / "share/hip-ep/loom"),
    }
    _check_identity(plan, build, identity)
    (out / "identity.json").write_text(json.dumps(identity, indent=1) + "\n")
    runner.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(settings.build / "bin" / "test-loom-packed-device", runner)
    require_runner_protocol(runner)


def _check_identity(plan, build, identity):
    """Exits unless a packaged build holds the plan's table and rules. A
    target without its own rules packages the neutral preferences, so only
    the table is compared then."""
    entry = plan["builds"][build]
    wanted = {"target": plan["target"], "table_sha256": entry.get("table_sha256")}
    if entry.get("rules_sha256"):
        wanted["rules_sha256"] = entry["rules_sha256"]
    found = {key: identity.get(key) for key in wanted}
    if found != wanted:
        raise SystemExit(
            f"build {build} was packaged with {found}, the plan has {wanted}: "
            "plan into a new work directory"
        )


def identity_of(settings, plan, build):
    """The packaged identity of |build|, checked against the plan."""
    path = settings.work / "builds" / str(build) / "identity.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the build stage")
    identity = json.loads(path.read_text())
    _check_identity(plan, build, identity)
    return identity


def compile_one(settings, encodings, plan, build, encoding, storage, key):
    n, k = key.split("x")
    elements, block_bytes = encodings.layout(encoding)
    directory = (
        settings.work / "builds" / str(build) / "images" / f"{encoding}-{storage}" / key
    )
    if (directory / "grid.so").exists():
        return None
    directory.mkdir(parents=True, exist_ok=True)
    compiler = (
        settings.work / "builds" / str(build) / "bin" / "test-loom-packed-compiler"
    )
    commands = [
        [
            compiler,
            plan["target"],
            storage,
            encodings.type_id(encoding),
            n,
            k,
            elements,
            block_bytes,
            settings.compute_units,
            directory,
        ],
        [
            settings.mlir_translate,
            "--mlir-to-llvmir",
            directory / "grid.mlir",
            "-o",
            directory / "grid.ll",
        ],
        [
            settings.clang,
            "-shared",
            "-fPIC",
            "-O2",
            directory / "grid.ll",
            "-o",
            directory / "grid.so",
        ],
    ]
    for command in commands:
        result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
        if result.returncode:
            return (
                f"{encoding}-{storage}/{key}: {(result.stdout + result.stderr)[-300:]}"
            )
    return None


def run(settings, builds=None, restore=False):
    settings.require("compute_units", "mlir_translate", "clang")
    if restore:
        original = _original_schedule_dir(settings)
        configure(
            settings,
            original,
            settings.work / "logs" / "restore.log",
            ["test-loom-packed-compiler"],
        )
        print(f"{settings.build}: HIP_EP_LOOM_SCHEDULE_DIR={original}")
        return
    plan = settings.plan()
    encodings = Encodings(settings)
    for build in builds or [b["build"] for b in plan["builds"]]:
        marker = settings.work / "builds" / str(build) / ".packaged"
        identity = settings.work / "builds" / str(build) / "identity.json"
        if not marker.exists() or not identity.exists():
            package(settings, plan, build)
            marker.touch()
        else:
            identity_of(settings, plan, build)
        keys = sorted(plan["builds"][build]["points"])
        jobs = [
            (encoding, storage, key)
            for encoding, runs in sorted(plan["runs"].items())
            for b, storage in runs
            if b == build
            for key in keys
        ]
        with concurrent.futures.ThreadPoolExecutor(settings.jobs) as pool:
            failed = [
                problem
                for problem in pool.map(
                    lambda job: compile_one(settings, encodings, plan, build, *job),
                    jobs,
                )
                if problem
            ]
        print(json.dumps({"build": build, "images": len(jobs), "failed": failed[:5]}))
        if failed:
            raise SystemExit(f"build {build}: {len(failed)} images failed to compile")

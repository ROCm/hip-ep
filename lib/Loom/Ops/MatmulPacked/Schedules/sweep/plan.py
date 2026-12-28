#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The plan stage: which (build, encoding, storage, shape, M) points a sweep
measures, and one schedule table per build.

A sweep spec (JSON):

  {"target": "gfx1151",
   "encodings": ["q4_K", "iq2_xxs", ...],   # the measured weights
   "storages": ["f32"],                     # optional: "f32" and/or "f16"
   "shapes": [[N, K], ...],
   "ms": [M, ...],                          # row counts of every shape, or
   "shape_ms": {"NxK": [M, ...]},           # per-shape row counts
   "schedule": "built-in",                  # optional; see below
   "selection": "why these points"}         # optional, kept in provenance

A tuning sweep ("schedule": "built-in", the default) measures the layouts the
generator chooses from. Build 0 has an empty table, so every point runs the
built-in schedule. Each later build offers exactly one format-blind layout of
one output policy (FP32: the six F32 layouts; FP16: rows, the regular matrix
and the five matrix tiles) as an exact [M, M] range at every point where
schedule_table.preference_is_legal accepts it for every decoded encoding;
the other policy stays empty.

A benchmark ("schedule": "shipped") measures what hip-ep runs: build 0 carries
the target's shipped table (Schedules/<target>.lut.json), and there are no
forced builds. The vulkan and compare stages time the same points on
llama.cpp's Vulkan backend and compare the two; the sources stage refuses
such a plan.

Every table directory carries the target's production rules
(Schedules/<target>.rules.loom), so the dispatcher still applies them.

A work directory holds one plan: planning again with another schedule, target
or table for any build exits instead of overwriting it, since its builds,
images and records belong to the first plan. The plan records each build's
table and rules hashes, which the build, time and compare stages check.

Writes WORK/plan.json and WORK/tables/build<b>/<target>.lut.json."""

import hashlib
import json
import shutil
import sys

from config import GENERATOR, SCHEDULES, file_sha256

sys.path.insert(0, str(GENERATOR))
from schedule_table import (  # noqa: E402
    F32_POLICY,
    MATRIX_TILES,
    POLICY,
    SCHEMA_VERSION,
    TILE_AXES,
    dump_table,
    preference_is_legal,
    read_tables,
)

F32_LAYOUTS = [
    "row",
    "block_pair",
    "square32",
    "square64",
    "rectangle128x64",
    "wide128x128",
]
F16_CONFIGS = [{"columns_per_wave": 1}, {"matrix": {}}] + [
    {"matrix": dict(zip(TILE_AXES, tile))} for tile in sorted(MATRIX_TILES)
]
EMPTY = {"configs": [], "groups": []}
STORAGE = {F32_POLICY: "f32", POLICY: "f16"}
SCHEDULES_TIMED = ("built-in", "shipped")


def shapes_of(spec):
    shapes = []
    for n, k in sorted(map(tuple, spec["shapes"])):
        ms = spec.get("shape_ms", {}).get(f"{n}x{k}", spec.get("ms", []))
        shapes.append({"n": n, "k": k, "m": sorted(ms)})
    if len({(s["n"], s["k"]) for s in shapes}) != len(shapes):
        raise SystemExit("the spec lists a shape twice")
    if any(not s["m"] for s in shapes):
        raise SystemExit("every shape needs row counts (ms or shape_ms)")
    return shapes


def builds_of(shapes, storages, forced=True):
    """Build 0 at every point, then, when |forced|, one build per layout."""
    every_point = {f"{s['n']}x{s['k']}": s["m"] for s in shapes}
    builds = [{"build": 0, "policy": None, "config": None, "points": every_point}]
    if not forced:
        return builds
    for policy, configs in (
        (F32_POLICY, [{"layout": x} for x in F32_LAYOUTS]),
        (POLICY, F16_CONFIGS),
    ):
        if STORAGE[policy] not in storages:
            continue
        for config in configs:
            groups, points = [], {}
            for s in shapes:
                ms = [
                    m
                    for m in s["m"]
                    if preference_is_legal(policy, config, s["n"], s["k"], m, m)
                ]
                if ms:
                    groups.append(
                        {
                            "n": s["n"],
                            "k": s["k"],
                            "ranges": [[m, m, 0] for m in ms],
                        }
                    )
                    points[f"{s['n']}x{s['k']}"] = ms
            builds.append(
                {
                    "build": len(builds),
                    "policy": policy,
                    "storage": STORAGE[policy],
                    "config": config,
                    "points": points,
                    "table": {"configs": [config], "groups": groups},
                }
            )
    return builds


def table_texts(target, builds, tag, schedule="built-in"):
    """{build: table text}. Build 0 of a benchmark ("shipped") gets the
    shipped table as it is; every other build its forced table."""
    texts = {}
    for build in builds:
        if schedule == "shipped":
            shipped = SCHEDULES / f"{target}.lut.json"
            if not shipped.exists():
                raise SystemExit(f"no shipped schedule table for {target}: {shipped}")
            text = shipped.read_text()
        else:
            policies = {POLICY: EMPTY, F32_POLICY: EMPTY}
            if build["policy"]:
                policies[build["policy"]] = build.pop("table")
            text = dump_table(
                {
                    "schema_version": SCHEMA_VERSION,
                    "target": target,
                    "provenance": {
                        "sweep": tag,
                        "forced_build": build["build"],
                        "policy": build["policy"],
                        "config": build["config"],
                    },
                    "policies": policies,
                }
            )
        read_tables(text.encode(), target)  # the compiler's reader accepts it
        texts[build["build"]] = text
    return texts


def refuse_other_plan(work, target, schedule, texts):
    """Exits when |work| already holds a plan for another schedule or
    target, or a table that differs from this plan's for the same build."""
    old_path = work / "plan.json"
    if old_path.exists():
        old = json.loads(old_path.read_text())
        before = (old.get("schedule", "built-in"), old["target"])
        if before != (schedule, target):
            raise SystemExit(
                f"{work} holds a plan for schedule {before[0]!r} on {before[1]}, not "
                f"{schedule!r} on {target}: plan into a new work directory"
            )
    for build, text in texts.items():
        existing = work / "tables" / f"build{build}" / f"{target}.lut.json"
        if existing.exists() and existing.read_text() != text:
            raise SystemExit(
                f"{existing} holds another table than this plan's build {build}: "
                "its images and records belong to that table; plan into a new work "
                "directory"
            )


def write_tables(work, target, builds, texts):
    """One table directory per build: its table and the target's rules; the
    table and rules hashes go into each build's plan entry."""
    rules = SCHEDULES / f"{target}.rules.loom"
    for build in builds:
        directory = work / "tables" / f"build{build['build']}"
        directory.mkdir(parents=True, exist_ok=True)
        text = texts[build["build"]]
        (directory / f"{target}.lut.json").write_text(text)
        if rules.exists():
            shutil.copy2(rules, directory / rules.name)
        build["table_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        build["rules_sha256"] = file_sha256(rules)


def run(settings, spec_path):
    spec = json.loads(spec_path.read_text())
    target = spec["target"]
    storages = spec.get("storages", ["f32"])
    if not set(storages) <= {"f32", "f16"}:
        raise SystemExit(f"unknown storage in {storages}")
    schedule = spec.get("schedule", "built-in")
    if schedule not in SCHEDULES_TIMED:
        raise SystemExit(f"unknown schedule {schedule!r}: one of {SCHEDULES_TIMED}")
    shapes = shapes_of(spec)
    builds = builds_of(shapes, set(storages), forced=schedule == "built-in")
    settings.work.mkdir(parents=True, exist_ok=True)
    texts = table_texts(target, builds, spec_path.stem, schedule)
    refuse_other_plan(settings.work, target, schedule, texts)
    write_tables(settings.work, target, builds, texts)
    runs = sorted(
        [(0, s) for s in storages]
        + [(b["build"], b["storage"]) for b in builds[1:] if b["storage"] in storages]
    )
    plan = {
        "target": target,
        "spec": spec,
        "schedule": schedule,
        "shapes": shapes,
        "builds": builds,
        "runs": {encoding: runs for encoding in sorted(spec["encodings"])},
    }
    (settings.work / "plan.json").write_text(json.dumps(plan, indent=1))
    measurements = sum(
        len(ms)
        for encoding in plan["runs"]
        for b, _ in runs
        for ms in builds[b]["points"].values()
    )
    print(
        json.dumps(
            {
                "shapes": len(shapes),
                "builds": len(builds),
                "per_build_points": [
                    sum(map(len, b["points"].values())) for b in builds
                ],
                "encodings": len(plan["runs"]),
                "measurements": measurements,
            }
        )
    )

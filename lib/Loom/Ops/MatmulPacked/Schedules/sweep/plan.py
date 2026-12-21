#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The plan stage: which (build, encoding, storage, shape, M) points a sweep
measures, and one forced schedule table per build.

A sweep spec (JSON):

  {"target": "gfx1151",
   "encodings": ["q4_K", "iq2_xxs", ...],   # the measured weights
   "storages": ["f32"],                     # optional: "f32" and/or "f16"
   "shapes": [[N, K], ...],
   "ms": [M, ...],                          # row counts of every shape, or
   "shape_ms": {"NxK": [M, ...]},           # per-shape row counts
   "selection": "why these points"}         # optional, kept in provenance

Build 0 has an empty table, so every point runs the built-in schedule. Each
later build offers exactly one format-blind layout of one output policy
(FP32: the six F32 layouts; FP16: rows, the regular matrix and the five
matrix tiles) as an exact [M, M] range at every point where
schedule_table.preference_is_legal accepts it for every decoded encoding;
the other policy stays empty. Every table directory carries the target's
production rules (Schedules/<target>.rules.loom), so the dispatcher still
applies them.

Writes WORK/plan.json and WORK/tables/build<b>/<target>.lut.json."""

import json
import shutil
import sys

from config import GENERATOR, SCHEDULES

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


def builds_of(shapes, storages):
    every_point = {f"{s['n']}x{s['k']}": s["m"] for s in shapes}
    builds = [{"build": 0, "policy": None, "config": None, "points": every_point}]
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


def write_tables(work, target, builds, tag):
    """One table directory per build: the forced table and the rules."""
    rules = SCHEDULES / f"{target}.rules.loom"
    for build in builds:
        directory = work / "tables" / f"build{build['build']}"
        directory.mkdir(parents=True, exist_ok=True)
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
        (directory / f"{target}.lut.json").write_text(text)
        if rules.exists():
            shutil.copy2(rules, directory / rules.name)


def run(settings, spec_path):
    spec = json.loads(spec_path.read_text())
    target = spec["target"]
    storages = spec.get("storages", ["f32"])
    if not set(storages) <= {"f32", "f16"}:
        raise SystemExit(f"unknown storage in {storages}")
    shapes = shapes_of(spec)
    builds = builds_of(shapes, set(storages))
    settings.work.mkdir(parents=True, exist_ok=True)
    write_tables(settings.work, target, builds, spec_path.stem)
    runs = sorted(
        [(0, s) for s in storages]
        + [(b["build"], b["storage"]) for b in builds[1:] if b["storage"] in storages]
    )
    plan = {
        "target": target,
        "spec": spec,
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

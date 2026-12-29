#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The predict stage (CPU only): the launch at every planned point.

For every (build, encoding, storage, shape, M), test-loom-packed-device
predict evaluates the image's grid function and the launcher's selection
rule: the entry, grid, workgroup and a hash of the launched code. Writes
WORK/predictions.jsonl and WORK/predictions-summary.json.

Every prediction must select exactly one dispatch within the launch limits
(else the stage fails). A forced build's point is marked
- "same_as_default" where it launches what the built-in schedule launches
  there (entry, grid and workgroup): the timing stage does not time it, since
  the built-in record measures that launch;
- "dispatcher_override" where it launches another kernel than the forced
  layout's own, because the dispatcher (a target rule or a layout variant)
  chose it; such points are timed as launched and the flag is kept on their
  records."""

import collections
import hashlib
import json
import subprocess

# The kernels a forced layout launches when the dispatcher keeps it.
F32_KERNELS = {
    "row": ("packed_matmul_rows_f32_f16",),
    "block_pair": ("packed_matmul_rows_f32_block_pair",),
    "square32": ("packed_matmul_wmma_rows_f32",),
    "square64": ("packed_matmul_wmma_rows_f32_large",),
    "rectangle128x64": ("packed_matmul_wmma_rows_f32_128x64",),
    "wide128x128": (
        "packed_matmul_wmma_rows_f32_wide",
        "packed_matmul_wmma_rows_f32_wide_m256",
    ),
}


def layout_kernels(config):
    """(entries, prefix match) a forced build's layout launches."""
    if "layout" in config:
        return F32_KERNELS[config["layout"]], False
    if "columns_per_wave" in config:
        return ("packed_matmul_rows_f16",), True
    tile = config["matrix"]
    if not tile:
        return ("packed_matmul_wmma_f16",), True
    if (tile["tile_m"], tile["tile_n"]) == (128, 64):
        return ("packed_matmul_wmma_f16_128x64",), False
    if tile["tile_m"] == 256:
        return ("packed_matmul_wmma_f16_wide_m256",), False
    return ("packed_matmul_wmma_f16_wide",), False


def predict(runner, directory, ms):
    result = subprocess.run(
        [
            str(runner),
            "predict",
            str(directory / "image.bin"),
            str(directory / "grid.so"),
        ]
        + [str(m) for m in ms],
        capture_output=True,
        text=True,
    )
    lines = [json.loads(x) for x in result.stdout.splitlines() if x.startswith("{")]
    if len(lines) != len(ms):
        problem = (result.stderr or "missing output")[-300:]
        return {m: {"m": m, "error": problem} for m in ms}
    return {p["m"]: p for p in lines}


def run(settings):
    plan = settings.plan()
    runner = settings.work / "bin" / "test-loom-packed-device"
    rows, errors = [], []
    default = {}
    fields = ("entry", "dispatch", "grid", "workgroup", "code_hash", "error")
    for encoding, runs in sorted(plan["runs"].items()):
        for build, storage in runs:  # build 0 first for each storage
            b = plan["builds"][build]
            for key, ms in sorted(b["points"].items()):
                n, k = map(int, key.split("x"))
                directory = (
                    settings.work
                    / "builds"
                    / str(build)
                    / "images"
                    / f"{encoding}-{storage}"
                    / key
                )
                image_sha = hashlib.sha256(
                    (directory / "image.bin").read_bytes()
                ).hexdigest()
                for m, p in sorted(predict(runner, directory, ms).items()):
                    record = {
                        "build": build,
                        "format": encoding,
                        "storage": storage,
                        "config": b["config"],
                        "n": n,
                        "k": k,
                        "m": m,
                        "image_sha256": image_sha,
                        **{x: p.get(x) for x in fields},
                    }
                    point = (encoding, storage, n, k, m)
                    launch = (p.get("entry"), p.get("grid"), p.get("workgroup"))
                    if p.get("error"):
                        errors.append(record)
                    elif build == 0:
                        default[point] = launch
                    else:
                        entries, prefix = layout_kernels(b["config"])
                        own = any(
                            p["entry"].startswith(e) if prefix else p["entry"] == e
                            for e in entries
                        )
                        if not own:
                            record["dispatcher_override"] = True
                        record["same_as_default"] = default.get(point) == launch
                    rows.append({x: v for x, v in record.items() if v is not None})
    (settings.work / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    overrides = collections.Counter(
        f"{r['storage']} {json.dumps(r['config'])} {r['entry']}"
        for r in rows
        if r.get("dispatcher_override")
    )
    same = collections.Counter(
        f"{r['storage']} {json.dumps(r['config'])}"
        for r in rows
        if r.get("same_as_default")
    )
    summary = {
        "predictions": len(rows),
        "errors": len(errors),
        "same_as_default": dict(sorted(same.items())),
        "dispatcher_override": dict(sorted(overrides.items())),
        "first_errors": errors[:5],
    }
    (settings.work / "predictions-summary.json").write_text(
        json.dumps(summary, indent=1)
    )
    print(json.dumps({x: summary[x] for x in ("predictions", "errors")}))
    expected = sum(
        len(ms)
        for runs in plan["runs"].values()
        for b, _ in runs
        for ms in plan["builds"][b]["points"].values()
    )
    if errors or len(rows) != expected:
        raise SystemExit(
            f"{len(errors)} predictions failed (see predictions-summary.json)"
        )

#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check the tuning sweep's CPU stages (Schedules/sweep/sweep.py) without a build
or a GPU: the plan of a small spec, the sampled indices, the resample,
repeats and noise selections and the source files on synthetic records, the
time stage's runner checks with a stand-in runner, and the refusal of records
from another measurement protocol."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

F32 = "packed_matmul.f32_io.f16_operands.accum_f32.tree"
# The sweep's measurement protocol (Schedules/sweep/config.py), which every record
# the time stage writes carries.
PROTOCOL = 2


def record(build, n, k, m, median, samples=None, repeat=0, config=None, **extra):
    return {
        "storage": "f32",
        "build": build,
        "n": n,
        "k": k,
        "m": m,
        "repeat": repeat,
        "config": config,
        "median_us": median,
        "samples_us": samples or [median] * 5,
        "kernel": "packed_matmul_rows_f32_f16",
        "grid": [1, 1, 1],
        "prediction_match": True,
        "protocol": PROTOCOL,
        **extra,
    }


def check_plan(tool, work):
    spec = {
        "target": "gfx1151",
        "encodings": ["q4_K", "q1_0"],
        "shapes": [[4096, 4096], [2048, 512]],
        "shape_ms": {"4096x4096": [1, 4, 64], "2048x512": [1, 8]},
    }
    (work / "spec.json").write_text(json.dumps(spec))
    settings = {"work": "work", "build": "no-build", "compute_units": 40}
    (work / "settings.json").write_text(json.dumps(settings))
    subprocess.run(
        [sys.executable, "-B", str(tool), "--settings", str(work / "settings.json")]
        + ["plan", str(work / "spec.json")],
        check=True,
    )
    plan = json.loads((work / "work" / "plan.json").read_text())
    builds = plan["builds"]
    # The built-in schedule and the six F32 layouts.
    assert len(builds) == 7, [b["config"] for b in builds]
    assert builds[0]["points"] == {"2048x512": [1, 8], "4096x4096": [1, 4, 64]}
    configs = [b["config"]["layout"] for b in builds[1:]]
    assert configs[0] == "row" and configs[-1] == "wide128x128", configs
    # block_pair serves M = 1 only.
    assert builds[2]["points"] == {"2048x512": [1], "4096x4096": [1]}, builds[2]
    assert plan["runs"]["q1_0"] == [[b, "f32"] for b in range(7)], plan["runs"]
    table = json.loads((work / "work/tables/build2/gfx1151.lut.json").read_text())
    groups = table["policies"][F32]["groups"]
    assert [g["ranges"] for g in groups] == [[[1, 1, 0]], [[1, 1, 0]]], groups


def check_indices(sweep_dir):
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("numpy is not installed: the sampled indices are not checked")
        return
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(sweep_dir))
    from inputs import indices

    small = indices(65, 256, 3)
    assert len(small) == 3 * 65 and list(small) == sorted(set(small))
    large = indices(4096, 4096, 64)
    assert len(large) == 512 and large[0] == 0 and large[-1] == 64 * 4096 - 1
    assert list(indices(4096, 4096, 64)) == list(large)  # reproducible


def check_selection(tool, work):
    runs = work / "work" / "runs"
    rows = [
        # A near tie between the built-in and square32 at 4096x4096, M = 4.
        record(0, 4096, 4096, 4, 100.0),
        record(3, 4096, 4096, 4, 103.0, config={"layout": "square32"}),
        # A wide spread at M = 64; a clear winner at M = 1.
        record(0, 4096, 4096, 64, 100.0, samples=[90.0, 100.0, 100.0, 100.0, 120.0]),
        record(0, 4096, 4096, 1, 100.0),
        record(1, 4096, 4096, 1, 50.0, config={"layout": "row"}),
    ]
    for encoding in ("q4_K", "q1_0"):
        (runs / encoding).mkdir(parents=True)
        (runs / encoding / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    command = [
        sys.executable,
        "-B",
        str(tool),
        "--settings",
        str(work / "settings.json"),
    ]
    subprocess.run(command + ["resample"], check=True, capture_output=True)
    points = [
        json.loads(x)
        for x in (work / "work/resample/points-q4_K.jsonl").read_text().splitlines()
    ]
    chosen = {(p["build"], p["m"]): p["reasons"] for p in points}
    assert chosen == {
        (0, 4): ["near-tie"],
        (3, 4): ["near-tie"],
        (0, 64): ["spread"],
    }, chosen

    subprocess.run(command + ["repeats"], check=True, capture_output=True)
    repeated = (work / "work/repeats/points-q1_0.jsonl").read_text().splitlines()
    expected = [
        m
        for m in (4, 64, 1)
        if hashlib.sha256(f"q1_0 f32 4096 4096 {m}".encode()).digest()[0] % 8 == 0
    ]
    assert [json.loads(x)["m"] for x in repeated] == expected, repeated

    # Noise: repeat 1 of the built-in at M = 4 (2% off) and M = 64 (4% off).
    for encoding in ("q4_K", "q1_0"):
        with (runs / encoding / "results.jsonl").open("a") as stream:
            stream.write(json.dumps(record(0, 4096, 4096, 4, 102.0, repeat=1)) + "\n")
            stream.write(json.dumps(record(0, 4096, 4096, 64, 104.0, repeat=1)) + "\n")
    subprocess.run(command + ["noise"], check=True, capture_output=True)
    noise = json.loads((work / "work/noise.json").read_text())
    assert noise["points_per_band"] == {"below_16": 2, "from_16": 2}, noise
    assert abs(noise["epsilon_below_16"] - 2 / 102) < 1e-12, noise
    assert abs(noise["epsilon_from_16"] - 4 / 104) < 1e-12, noise


def check_sources(tool, work):
    for encoding in ("q4_K", "q1_0"):
        with (work / "work/runs" / encoding / "results.jsonl").open("a") as stream:
            # A 25-sample re-measure replaces the sweep's record.
            stream.write(
                json.dumps(
                    record(
                        3, 4096, 4096, 4, 101.0, repeat=2, config={"layout": "square32"}
                    )
                )
                + "\n"
            )
    (work / "work/tables").mkdir(exist_ok=True)
    out = work / "sources"
    command = [
        sys.executable,
        "-B",
        str(tool),
        "--settings",
        str(work / "settings.json"),
    ]
    for attempt in range(2):
        subprocess.run(
            command + ["sources", "t99", "--out", str(out)],
            check=True,
            capture_output=True,
        )
        data = (out / "gfx1151-q4_K-f32-t99.jsonl.gz").read_bytes()
        if attempt == 0:
            first = data
    assert data == first, "the source bytes are not reproducible"
    records = [json.loads(x) for x in gzip.decompress(data).decode().splitlines()]
    # Records sort by (N, K, M, config JSON), as the shipped sources do.
    assert [(r["m"], r["config"], r.get("default")) for r in records] == [
        (1, {"layout": "row"}, None),
        (1, {}, True),
        (4, {"layout": "square32"}, None),
        (4, {}, True),
        (64, {}, True),
    ], records
    assert records[2]["median_us"] == 101.0 and records[2]["samples"] == 5
    provenance = json.loads((out / "gfx1151-f32-t99.provenance.json").read_text())
    assert provenance["records"]["q4_K"]["resampled_25"] == 1, provenance
    # A forced record without a built-in record at its point is an error.
    with (work / "work/runs/q4_K/results.jsonl").open("a") as stream:
        stream.write(
            json.dumps(record(1, 1024, 1024, 1, 9.0, config={"layout": "row"})) + "\n"
        )
    result = subprocess.run(
        command + ["sources", "t99", "--out", str(out)], capture_output=True, text=True
    )
    assert result.returncode and "without a built-in record" in result.stderr, (
        result.stderr
    )


def check_time_stage(sweep_dir, work):
    """The time stage's checks before it reads a trace, with subprocess.run
    replaced by a stand-in runner: a non-finite M among finite ones writes its
    stop to stops.jsonl (the runner reports it without a warm-up count), a
    timed M of another measurement protocol stops its unit, and a runner or
    finished units of another protocol are refused."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("numpy is not installed: the time stage is not checked")
        return
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(sweep_dir))
    import config
    import timing

    root = work / "time-work"
    (root / "bin").mkdir(parents=True)
    runner = root / "bin" / "test-loom-packed-device"
    runner.write_bytes(b"stand-in")
    (root / "inputs" / "q1_0" / "2048x512").mkdir(parents=True)
    plan = json.loads((work / "work" / "plan.json").read_text())
    (root / "plan.json").write_text(json.dumps(plan))
    with (root / "predictions.jsonl").open("w") as stream:
        for build, _ in plan["runs"]["q1_0"]:
            for m in plan["builds"][build]["points"].get("2048x512", []):
                prediction = {
                    "format": "q1_0",
                    "storage": "f32",
                    "build": build,
                    "n": 2048,
                    "k": 512,
                    "m": m,
                    "entry": "packed_matmul_rows_f32_f16",
                    "grid": [8, 1, 1],
                    "workgroup": [256, 1, 1],
                    "image_sha256": "0" * 64,
                }
                stream.write(json.dumps(prediction) + "\n")
    points = root / "points.jsonl"
    points.write_text(
        "".join(
            json.dumps({"format": "q1_0", "build": 0, "n": 2048, "k": 512, "m": m})
            + "\n"
            for m in (1, 8)
        )
    )
    settings = config.Settings(
        overrides={
            "work": str(root),
            "build": str(root / "no-build"),
            "compute_units": 40,
            "rocprofv3": str(root / "rocprofv3"),
        }
    )
    state = {"runner": 2, "reported": 2, "nonfinite": set(), "seconds": 0.31}
    real_run = subprocess.run

    def stand_in(command, *args, **kwargs):
        command = [str(c) for c in command]
        if command == [str(runner), "protocol"]:
            stdout = json.dumps({"protocol": state["runner"]}) + "\n"
            return subprocess.CompletedProcess(command, 0, stdout, "")
        if "time-sampled" in command:
            ms = [int(m) for m in command[command.index("time-sampled") + 11 :]]
            lines = []
            for m in ms:
                if m in state["nonfinite"]:
                    line = {"m": m, "protocol": state["reported"], "nonfinite": 3}
                    line["error"] = "non-finite output"
                else:
                    line = {
                        "m": m,
                        "median_us": 10.0,
                        "protocol": state["reported"],
                        "warmups": 3000,
                        "warmup_seconds": state["seconds"],
                        "warmup_floor_seconds": 0.3,
                        "samples": 5,
                        "nonfinite": 0,
                    }
                lines.append(json.dumps(line) + "\n")
            code = 1 if state["nonfinite"] else 0
            return subprocess.CompletedProcess(command, code, "".join(lines), "")
        return real_run(command, *args, **kwargs)

    def time_stage():
        try:
            timing.run(settings, ["q1_0"], ["2048x512"], points, samples=5)
        except SystemExit as stop:
            return stop.code
        return 0

    stops_path = root / "runs" / "q1_0" / "stops.jsonl"
    base = {"format": "q1_0", "storage": "f32", "build": 0, "n": 2048, "k": 512}
    subprocess.run = stand_in
    try:
        # M = 8 non-finite, M = 1 finite: the stop names M = 8, nothing records.
        state["nonfinite"] = {8}
        assert time_stage() == 3
        stops = [json.loads(x) for x in stops_path.read_text().splitlines()]
        assert stops == [
            {**base, "m": 8, "error": "non-finite output", "nonfinite": 3}
        ], stops
        assert not (root / "runs/q1_0/results.jsonl").read_text()
        assert not (root / "runs/q1_0/units.jsonl").exists()
        # Finite outputs reported under another protocol stop the unit.
        state["nonfinite"] = set()
        state["reported"] = 1
        assert time_stage() == 3
        stop = json.loads(stops_path.read_text().splitlines()[-1])
        assert stop["ms"] == [1, 8] and "protocol {1: 1, 8: 1}" in stop["error"], stop
        # A warm-up short of the floor stops the unit: every record shows its own.
        state["reported"] = 2
        state["seconds"] = 0.2
        assert time_stage() == 3
        stop = json.loads(stops_path.read_text().splitlines()[-1])
        assert "warm-up short" in stop["error"] and "[3000, 0.2]" in stop["error"], stop
        state["seconds"] = 0.31
        # A runner of another protocol is refused before anything runs.
        state["runner"] = 1
        code = time_stage()
        assert "reports measurement protocol 1" in str(code), code
        # A finished unit without the protocol is refused on restart.
        state["runner"] = 2
        unit = {"unit": ["q1_0", "f32", 0, 2048, 512, 0], "ms": [1, 8]}
        (root / "runs/q1_0/units.jsonl").write_text(json.dumps(unit) + "\n")
        code = time_stage()
        assert "timed under measurement protocol None" in str(code), code
    finally:
        subprocess.run = real_run


def check_protocol_refusals(tool, work):
    """The resample, noise and sources stages refuse a work directory holding
    a record without a measurement protocol, as a runner from before protocol
    2 wrote, so no selection or source file mixes warm-ups."""
    settings = work / "settings-refuse.json"
    settings.write_text(
        json.dumps({"work": "refuse-work", "build": "no-build", "compute_units": 40})
    )
    command = [sys.executable, "-B", str(tool), "--settings", str(settings)]
    subprocess.run(
        command + ["plan", str(work / "spec.json")], check=True, capture_output=True
    )
    older = record(0, 4096, 4096, 4, 101.0, repeat=1)
    del older["protocol"]
    rows = [record(0, 4096, 4096, 4, 100.0), older]
    for encoding in ("q4_K", "q1_0"):
        path = work / "refuse-work" / "runs" / encoding / "results.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (work / "refuse-work" / "tables").mkdir(exist_ok=True)
    out = work / "refuse-sources"
    for stage in (["resample"], ["noise"], ["sources", "t99", "--out", str(out)]):
        result = subprocess.run(command + stage, capture_output=True, text=True)
        refused = "another measurement protocol than 2" in result.stderr
        assert result.returncode and refused, (stage, result.stderr)
    assert not out.exists() or not any(out.iterdir()), sorted(out.iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sweep", type=Path, help="lib/Loom/Ops/MatmulPacked/Schedules/sweep"
    )
    args = parser.parse_args()
    tool = args.sweep / "sweep.py"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        check_plan(tool, work)
        check_indices(args.sweep)
        check_selection(tool, work)
        check_sources(tool, work)
        check_time_stage(args.sweep, work)
        check_protocol_refusals(tool, work)
    print("tuning sweep: ok")


if __name__ == "__main__":
    main()

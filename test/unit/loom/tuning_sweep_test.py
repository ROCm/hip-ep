#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check the tuning sweep's CPU stages (Schedules/sweep/sweep.py) without a build
or a GPU: the plan of a small spec, the sampled indices, the resample,
repeats and noise selections and the source files on synthetic records, the
time stage's runner checks with a stand-in runner, the refusal of records
from another measurement protocol, and a benchmark plan with the Vulkan log
reader and the compare stage."""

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
    timed M of another measurement protocol stops its unit, a runner or
    finished units of another protocol are refused, and so are a finished unit
    timed with another table and a build packaged with another one."""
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
    identity = {
        "target": "gfx1151",
        "table_sha256": plan["builds"][0]["table_sha256"],
        "rules_sha256": plan["builds"][0]["rules_sha256"],
        "package_sha256": "0" * 64,
    }
    (root / "builds" / "0").mkdir(parents=True)
    (root / "builds/0/identity.json").write_text(json.dumps(identity))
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
        # A finished unit timed with another table is refused on restart.
        unit = {**unit, "protocol": 2, "table_sha256": "f" * 64}
        (root / "runs/q1_0/units.jsonl").write_text(json.dumps(unit) + "\n")
        code = time_stage()
        assert "timed with another table" in str(code), code
        (root / "runs/q1_0/units.jsonl").unlink()
        # A build packaged with another table is refused before any timing.
        other = {**identity, "table_sha256": "e" * 64}
        (root / "builds/0/identity.json").write_text(json.dumps(other))
        code = time_stage()
        assert "was packaged with" in str(code), code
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


def check_benchmark(tool, sweep_dir, work):
    """A benchmark plan times the shipped table alone, a work directory keeps
    one plan, and the sources stage refuses a benchmark. The vulkan stage
    keeps the faster of two runs, records a format both runs call unsupported,
    and stops on any other failure or on another GPU without writing the
    shape. The compare stage keeps each point's lowest Loom median, reports
    the geometric mean of Vulkan time / Loom time per encoding and band
    (output projections apart), and refuses records of another table or GPU,
    missing points and a Vulkan build without a time."""
    spec = {
        "target": "gfx1151",
        "encodings": ["q4_K", "q1_0"],
        "shapes": [[4096, 4096], [131072, 5120]],
        "shape_ms": {"4096x4096": [1, 128, 256], "131072x5120": [1, 128]},
        "schedule": "shipped",
    }
    (work / "bench-spec.json").write_text(json.dumps(spec))
    settings = work / "settings-bench.json"
    settings.write_text(
        json.dumps({"work": "bench-work", "build": "no-build", "compute_units": 40})
    )
    command = [sys.executable, "-B", str(tool), "--settings", str(settings)]
    for _ in range(2):  # planning the same spec again is allowed
        subprocess.run(
            command + ["plan", str(work / "bench-spec.json")],
            check=True,
            capture_output=True,
        )
    bench = work / "bench-work"
    plan = json.loads((bench / "plan.json").read_text())
    assert plan["schedule"] == "shipped" and len(plan["builds"]) == 1, plan["builds"]
    assert plan["runs"]["q4_K"] == [[0, "f32"]], plan["runs"]
    shipped = (sweep_dir.parent / "gfx1151.lut.json").read_text()
    assert (bench / "tables/build0/gfx1151.lut.json").read_text() == shipped
    assert (bench / "tables/build0/gfx1151.rules.loom").exists()
    build = plan["builds"][0]
    assert build["table_sha256"] == hashlib.sha256(shipped.encode()).hexdigest()

    # A sweep's work directory refuses a benchmark plan, and the other way round.
    (work / "settings-mixed.json").write_text(
        json.dumps({"work": "mixed-work", "build": "no-build", "compute_units": 40})
    )
    mixed = [
        sys.executable,
        "-B",
        str(tool),
        "--settings",
        str(work / "settings-mixed.json"),
    ]
    subprocess.run(
        mixed + ["plan", str(work / "spec.json")], check=True, capture_output=True
    )
    result = subprocess.run(
        mixed + ["plan", str(work / "bench-spec.json")], capture_output=True, text=True
    )
    assert result.returncode and "plan into a new work directory" in result.stderr, (
        result.stderr
    )

    result = subprocess.run(
        command + ["sources", "t99", "--out", str(work / "bench-sources")],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "benchmark plan" in result.stderr, result.stderr

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(sweep_dir))
    import vulkan
    from vulkan import case_report, sampled_times

    log = (
        "ggml_vulkan: device 0\nTotal time: 99.0 us.\nBEGIN\n"
        "----------------\nVulkan Timings:\nMUL_MAT q4_K m=1: 1 x 10.5 us = 10.5 us\n"
        "Total time: 10.5 us.\n----------------\nVulkan Timings:\n"
        "MUL_MAT q4_K m=1: 1 x 11 us = 11 us\nTotal time: 11 us.\nEND\n"
        '{"device": "gfx1151", "finite": true}\n'
    )
    assert sampled_times(log, 2) == [10.5, 11.0], sampled_times(log, 2)
    assert sampled_times(log, 3) is None
    assert case_report(log) == {"device": "gfx1151", "finite": True}

    # A stand-in for vulkan_case.py plays one scripted outcome per run: a time
    # ("time <base us> [<PCI it ran on>]"), "unsupported" or "fail".
    gpu = "0000:c4:00.0"
    stand_in = work / "stand_in_case.py"
    stand_in.write_text(
        "import json, os, sys\n"
        "assert os.environ['GGML_VK_PERF_LOGGER'] == '1'\n"
        "assert os.environ['GGML_VK_PERF_LOGGER_FREQUENCY'] == '1'\n"
        "pci, inputs, samples = sys.argv[2], sys.argv[3], int(sys.argv[8])\n"
        "state = json.load(open(inputs + '/state.json'))\n"
        "mode = state['modes'][state['calls']].split()\n"
        "state['calls'] += 1\n"
        "json.dump(state, open(inputs + '/state.json', 'w'))\n"
        "if mode[0] == 'unsupported':\n"
        "    print(json.dumps({'unsupported': 'no kernel'}), flush=True)\n"
        "    sys.exit(4)\n"
        "if mode[0] == 'fail':\n"
        "    print('vk::DeviceLostError', flush=True)\n"
        "    sys.exit(1)\n"
        "print('BEGIN', flush=True)\n"
        "for i in range(samples):\n"
        "    print(f'Total time: {float(mode[1]) + i} us.', file=sys.stderr, flush=True)\n"
        "print('END', flush=True)\n"
        "ran_on = mode[2] if len(mode) > 2 else pci\n"
        "report = {'device': 'stand-in', 'pci_bus_id': ran_on, 'finite': True}\n"
        "print(json.dumps(report), flush=True)\n"
    )
    case_inputs = work / "case-inputs"
    case_inputs.mkdir()

    def point(modes):
        (case_inputs / "state.json").write_text(
            json.dumps({"modes": modes, "calls": 0})
        )
        return vulkan.time_point("adapter.so", gpu, case_inputs, 12, 8, 256, 1, 3)

    real_case, vulkan.CASE = vulkan.CASE, stand_in
    try:
        fields, failure = point(["time 20", "time 10"])
        assert failure is None, failure
        assert fields["median_us"] == 11.0 and fields["samples_us"] == [
            10.0,
            11.0,
            12.0,
        ]
        assert fields["other_run_median_us"] == [21.0] and fields["runs"] == 2, fields
        assert point(["unsupported", "unsupported"]) == (
            {"unsupported": "no kernel"},
            None,
        )
        fields, failure = point(["time 10", "fail"])
        assert fields is None and failure[0].startswith("exit 1"), failure
        fields, failure = point(["time 10", "unsupported"])
        assert fields is None and failure[0] == "unsupported in one run only", failure
        fields, failure = point(["time 10 0000:03:00.0", "time 10"])
        assert fields is None and "ran on PCI 0000:03:00.0" in failure[0], failure
        # A failure stops the stage before the shape's records are written.
        stage = work / "stage-work"
        shape_inputs = stage / "inputs" / "q4_K" / "4096x4096"
        shape_inputs.mkdir(parents=True)
        modes = ["time 10", "time 10", "fail", "fail"]
        (shape_inputs / "state.json").write_text(
            json.dumps({"modes": modes, "calls": 0})
        )
        (stage / "runs" / "q4_K").mkdir(parents=True)
        holder = type("Settings", (), {"work": stage})
        try:
            vulkan.time_shape(
                holder,
                {"target": "gfx1151"},
                "adapter.so",
                gpu,
                "dot",
                "q4_K",
                12,
                (4096, 4096, [1, 128]),
                3,
            )
            raise AssertionError("a failed point did not stop the stage")
        except SystemExit as stop:
            assert stop.code == 3, stop.code
        stops = (stage / "runs/q4_K/vulkan-dot-stops.jsonl").read_text()
        assert '"m": 128' in stops and "exit 1" in stops, stops
        assert not (stage / "runs/q4_K/vulkan-dot.jsonl").exists()
    finally:
        vulkan.CASE = real_case

    identity = {
        "schedule": "shipped",
        "target": "gfx1151",
        "table_sha256": build["table_sha256"],
        "rules_sha256": build["rules_sha256"],
        "pci_bus_id": gpu,
    }
    loom = {
        "q4_K": [
            record(0, 4096, 4096, 1, 10.0, **identity),
            record(0, 4096, 4096, 1, 8.0, repeat=1, **identity),
            record(0, 4096, 4096, 128, 100.0, **identity),
            record(0, 4096, 4096, 256, 200.0, **identity),
            record(0, 131072, 5120, 1, 100.0, **identity),
            record(0, 131072, 5120, 128, 1000.0, **identity),
        ],
        "q1_0": [
            record(0, 4096, 4096, 1, 10.0, **identity),
            record(0, 4096, 4096, 128, 100.0, **identity),
            record(0, 4096, 4096, 256, 100.0, **identity),
            record(0, 131072, 5120, 1, 50.0, **identity),
            record(0, 131072, 5120, 128, 10.0, **identity),
        ],
    }
    vulkan_times = {
        "q4_K": {
            (4096, 1): 12.0,
            (4096, 128): 50.0,
            (4096, 256): 200.0,
            (131072, 1): 120.0,
            (131072, 128): 500.0,
        },
        "q1_0": {
            (4096, 1): "no kernel",
            (4096, 128): 100.0,
            (4096, 256): 400.0,
            (131072, 1): 50.0,
            (131072, 128): 20.0,
        },
    }

    def vulkan_lines(times, pci=gpu):
        lines = []
        for (n, m), value in times.items():
            row = {"n": n, "k": 4096 if n == 4096 else 5120, "m": m}
            if isinstance(value, float):
                row.update(median_us=value, pci_bus_id=pci)
            else:
                row["unsupported"] = value
            lines.append(json.dumps(row) + "\n")
        return "".join(lines)

    for encoding, rows in loom.items():
        runs = bench / "runs" / encoding
        runs.mkdir(parents=True)
        (runs / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (runs / "vulkan-integer-dot.jsonl").write_text(
            vulkan_lines(vulkan_times[encoding])
        )
        (runs / "vulkan-integer-dot-units.jsonl").write_text('{"unit": [4096, 4096]}\n')

    result = subprocess.run(command + ["compare"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "| Q4_K | 1.50 | 0.71 |" in result.stdout, result.stdout
    compared = json.loads((bench / "compare.json").read_text())
    assert compared["labels"] == ["integer-dot"] and compared["pci_bus_id"] == gpu
    tables = compared["tables"]["integer-dot"]
    layers, heads = tables["layers"], tables["vocabulary"]

    def near(value, expected):
        return abs(value - expected) < 1e-9

    # Loom's lower median (8 us) counts at q4_K M = 1: 12 / 8.
    assert near(layers["q4_K"]["M = 1"], 1.5), layers
    assert near(layers["q4_K"]["M = 128-512"], 0.5**0.5), layers
    # Vulkan has no kernel for q1_0 at M = 1: no decode mean, listed.
    assert layers["q1_0"]["M = 1"] is None, layers
    assert near(layers["q1_0"]["M = 128-512"], 2.0), layers
    assert near(layers["All"]["M = 1"], 1.5), layers
    assert near(layers["All"]["M = 128-512"], 2.0**0.25), layers
    assert near(heads["q4_K"]["M = 1"], 1.2) and near(heads["q1_0"]["M = 128-512"], 2.0)
    expected = [["q1_0", 4096, 4096, 1, "integer-dot", "no kernel"]]
    assert compared["unsupported"] == expected, compared["unsupported"]

    def refused(change, restore, message, labels=None):
        change()
        try:
            extra = ["--labels", labels] if labels else []
            result = subprocess.run(
                command + ["compare"] + extra, capture_output=True, text=True
            )
            assert result.returncode and message in result.stderr, (
                message,
                result.stderr,
            )
        finally:
            restore()

    q4k = bench / "runs" / "q4_K"
    loom_text = (q4k / "results.jsonl").read_text()
    vulkan_text = (q4k / "vulkan-integer-dot.jsonl").read_text()
    other_table = {**identity, "table_sha256": "e" * 64}
    refused(
        lambda: (q4k / "results.jsonl").write_text(
            loom_text + json.dumps(record(0, 4096, 4096, 1, 1.0, **other_table)) + "\n"
        ),
        lambda: (q4k / "results.jsonl").write_text(loom_text),
        "was timed with",
    )
    refused(
        lambda: (q4k / "vulkan-integer-dot.jsonl").write_text(
            vulkan_lines(vulkan_times["q4_K"], pci="0000:03:00.0")
        ),
        lambda: (q4k / "vulkan-integer-dot.jsonl").write_text(vulkan_text),
        "not the same GPU",
    )
    refused(
        lambda: (q4k / "vulkan-integer-dot.jsonl").write_text(
            "".join(vulkan_text.splitlines(keepends=True)[1:])
        ),
        lambda: (q4k / "vulkan-integer-dot.jsonl").write_text(vulkan_text),
        "have no record on one side",
    )
    unsupported = {key: "no kernel" for key in vulkan_times["q4_K"]}
    for encoding in ("q4_K", "q1_0"):
        (bench / "runs" / encoding / "vulkan-plain.jsonl").write_text(
            vulkan_lines(unsupported)
        )
    refused(lambda: None, lambda: None, "no Vulkan time for plain", labels="plain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sweep", type=Path, help="lib/Loom/Ops/MatmulPacked/Schedules/sweep"
    )
    args = parser.parse_args()
    tool = args.sweep / "sweep.py"
    with tempfile.TemporaryDirectory() as tmp:
        # Resolved like the sweep's settings resolve their paths, so the
        # stand-in runner's path matches (Windows temp paths may be 8.3 names).
        work = Path(tmp).resolve()
        check_plan(tool, work)
        check_indices(args.sweep)
        check_selection(tool, work)
        check_sources(tool, work)
        check_time_stage(args.sweep, work)
        check_protocol_refusals(tool, work)
        check_benchmark(tool, args.sweep, work)
    print("tuning sweep: ok")


if __name__ == "__main__":
    main()

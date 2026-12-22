#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The time stage (GPU): kernel times of the planned launches.

Run it with the GPU to itself: nothing else may launch work or hold the
memory bus, and no other stage of this tool may run at the same time.

For each selected (encoding, shape), strictly in sequence:
  1. time: for each (build, storage) measuring it, one
     test-loom-packed-device time-sampled process for all of its Ms under a
     rocprofv3 kernel trace. Each M idles 250 ms, launches once for the
     output check, then warms up and launches samples times on weights
     rotating through copies of at least COLD_BYTES. The warm-up runs at
     least WARMUPS launches and until its measured time reaches
     WARMUP_SECONDS; the runner reports each M's launches and seconds;
  2. check: a runner failure or a non-finite output stops the unit first.
     Otherwise, per M, split the trace into its 1 + warm-up + samples
     launches,
     compare every launch with the CPU prediction (entry, grid, workgroup)
     and apply the sampled float64 oracle to the first launch's output.
The median of the sampled kernel times is the point's time.

Records go to WORK/runs/<encoding>/results.jsonl only when every launch
matches its prediction and the output passes the oracle; anything else goes
to stops.jsonl and the stage exits 3. Each phase is appended to
isolation.jsonl with its start and end times. Finished (storage, build,
shape, repeat) units are skipped on restart. Forced points that launch the
built-in schedule's kernel and grid (same_as_default) are not timed: the
built-in record measures that launch.

The stage checks the measurement protocol (config.MEASUREMENT_PROTOCOL) three
times: the installed runner must report it, every timed M must report it, and
every finished unit it would skip on restart must carry it. Records and units
carry the version, so a resumed sweep never mixes protocols, and the selection
and sources stages refuse records of another version (records.load). Each M's
report must also show the floor (at least WARMUPS launches lasting at least
WARMUP_SECONDS, unless the runner stopped at WARMUP_LAUNCH_CAP launches), so
every record carries the warm-up it was timed after.

--repeat R tags the records: 0 for the sweep, 1 for noise repeats (repeats
stage), 2 for re-measures (resample stage). --points FILE (JSON lines with
build, n, k, m and optionally format and storage) limits the points."""

import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from builds import identity_of
from config import (
    COLD_BYTES,
    MEASUREMENT_PROTOCOL,
    WARMUP_LAUNCH_CAP,
    WARMUP_SECONDS,
    WARMUPS,
    require_runner_protocol,
    source_commit,
)
from inputs import oracle_ratio

GAP_NS = 200_000_000


def trace_rows(trace_dir):
    rows = []
    for path in Path(trace_dir).rglob("*kernel_trace.csv"):
        with path.open() as stream:
            rows += [
                r
                for r in csv.DictReader(stream)
                if r["Kernel_Name"].startswith("packed_matmul_")
            ]
    rows.sort(key=lambda r: int(r["Start_Timestamp"]))
    return rows


def split_by_m(rows, warmups, samples):
    """Per-M groups of 1 checked + warm-up + samples launches, by count;
    |warmups| holds each M's warm-up count, in order.

    The runner idles 250 ms before each M, so the first launch of every group
    after the first must follow a gap of more than 200 ms. The warm-up and
    timed launches are issued back to back, so every gap among launches
    2..end of a group must be shorter. The gap between the checked launch and
    the first warm-up is unconstrained: it includes copying back and scanning
    the whole output. Returns (groups, None) or (None, problem)."""
    sizes = [1 + w + samples for w in warmups]
    if len(rows) != sum(sizes):
        return None, f"trace has {len(rows)} launches for groups of {sizes}"

    def gap(i):
        return int(rows[i]["Start_Timestamp"]) - int(rows[i - 1]["End_Timestamp"])

    groups = []
    start = 0
    for j, per in enumerate(sizes):
        if j and gap(start) <= GAP_NS:
            return None, f"no idle gap before M index {j}"
        if any(gap(i) >= GAP_NS for i in range(start + 2, start + per)):
            return None, f"M index {j}: idle gap among warm-up and timed launches"
        groups.append(rows[start : start + per])
        start += per
    return groups, None


def launch_identity(row):
    workgroup = [int(row[f"Workgroup_Size_{a}"]) for a in "XYZ"]
    grid = [int(row[f"Grid_Size_{a}"]) // w for a, w in zip("XYZ", workgroup)]
    return row["Kernel_Name"], grid, workgroup


def provenance(settings, plan):
    toolchain = settings.work / "builds" / "0" / "share/hip-ep/loom/toolchain.json"
    runner = settings.work / "bin" / "test-loom-packed-device"
    sha = hashlib.sha256
    return {
        "processor": plan["target"],
        "compute_units": settings.compute_units,
        "source_commit": source_commit(settings.source),
        "runner_sha256": sha(runner.read_bytes()).hexdigest(),
        "toolchain_json_sha256": (
            sha(toolchain.read_bytes()).hexdigest() if toolchain.exists() else None
        ),
    }


def _selected_points(path):
    if path is None:
        return None
    points = set()
    for line in path.read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            points.add(
                (
                    p.get("format"),
                    p.get("storage", "f32"),
                    p["build"],
                    p["n"],
                    p["k"],
                    p["m"],
                )
            )
    return points


def run(settings, encodings=None, shapes=None, points=None, samples=5, repeat=0):
    settings.require("rocprofv3", "compute_units")
    plan = settings.plan()
    predictions = {}
    for line in (settings.work / "predictions.jsonl").read_text().splitlines():
        p = json.loads(line)
        key = (p["format"], p["storage"], p["build"], p["n"], p["k"], p["m"])
        predictions[key] = p
    prov = provenance(settings, plan)
    runner = settings.work / "bin" / "test-loom-packed-device"
    require_runner_protocol(runner)
    builds = plan["builds"]
    only = _selected_points(points)
    selected_shapes = [(s["n"], s["k"]) for s in plan["shapes"]]
    if shapes:
        keep = {tuple(map(int, x.split("x"))) for x in shapes}
        selected_shapes = [s for s in selected_shapes if s in keep]
    identities = {}

    def identity(build):
        """The packaged identity of |build|, checked against the plan."""
        if build not in identities:
            identities[build] = identity_of(settings, plan, build)
        return identities[build]

    # Refuse a build packaged for another table before timing anything.
    for entry in plan["builds"]:
        if (settings.work / "builds" / str(entry["build"])).exists():
            identity(entry["build"])

    for encoding in sorted(plan["runs"]):
        if encodings and encoding not in encodings:
            continue
        out = settings.work / "runs" / encoding
        out.mkdir(parents=True, exist_ok=True)
        done = _finished_units(out / "units.jsonl", identity)
        for n, k in selected_shapes:
            _time_shape(
                settings,
                plan,
                predictions,
                prov,
                runner,
                builds,
                only,
                done,
                out,
                encoding,
                n,
                k,
                samples,
                repeat,
                identity,
            )


def _finished_units(path, identity):
    """The units a restart skips. Exits when one was timed under another
    measurement protocol (or before units carried one): its records would
    claim a warm-up their runner did not apply. Exits too when one was timed
    with another table than its build's (units without a table hash predate
    the check; the plan stage keeps their work directory on one plan)."""
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("protocol") != MEASUREMENT_PROTOCOL:
            raise SystemExit(
                f"{path}: unit {entry['unit']} was timed under measurement "
                f"protocol {entry.get('protocol')}, this sweep uses "
                f"{MEASUREMENT_PROTOCOL}; time into a new work directory or move "
                f"{path.parent} aside"
            )
        table = entry.get("table_sha256")
        build = entry["unit"][2]
        if table is not None and table != identity(build)["table_sha256"]:
            raise SystemExit(
                f"{path}: unit {entry['unit']} was timed with another table than "
                f"build {build}'s; time into a new work directory"
            )
        done.add(tuple(entry["unit"]))
    return done


def _log(out, **fields):
    with (out / "isolation.jsonl").open("a") as stream:
        stream.write(json.dumps(fields) + "\n")


def _wanted(only, encoding, storage, build, n, k, m):
    if only is None:
        return True
    return (encoding, storage, build, n, k, m) in only or (
        None,
        storage,
        build,
        n,
        k,
        m,
    ) in only


def _time_shape(
    settings,
    plan,
    predictions,
    prov,
    runner,
    builds,
    only,
    done,
    out,
    encoding,
    n,
    k,
    samples,
    repeat,
    identity,
):
    key = f"{n}x{k}"
    units = []
    for build, storage in plan["runs"][encoding]:
        ms = []
        for m in builds[build]["points"].get(key, []):
            p = predictions[(encoding, storage, build, n, k, m)]
            if p.get("same_as_default") or not _wanted(
                only, encoding, storage, build, n, k, m
            ):
                continue
            ms.append(m)
        if ms and (encoding, storage, build, n, k, repeat) not in done:
            units.append((build, storage, ms))
    if not units:
        return
    inputs = settings.work / "inputs" / encoding / key
    work = Path(tempfile.mkdtemp(prefix=f"time-{encoding}-{key}-", dir=out))
    for f in inputs.iterdir():
        if f.suffix in (".bin", ".f32", ".i64"):
            os.symlink(f, work / f.name)
    references = {}
    results = (out / "results.jsonl").open("a")
    for build, storage, ms in units:
        trace = work / f"trace-{build}-{storage}"
        image = (
            settings.work
            / "builds"
            / str(build)
            / "images"
            / f"{encoding}-{storage}"
            / key
        )
        tag = f"{build}-{storage}"
        command = [
            settings.rocprofv3,
            "--kernel-trace",
            "--output-format",
            "csv",
            "-d",
            trace,
            "--",
            runner,
            "time-sampled",
            image / "image.bin",
            image / "grid.so",
            storage,
            n,
            k,
            work,
            tag,
            f"{WARMUPS}:{WARMUP_SECONDS}",
            samples,
            COLD_BYTES,
            *ms,
        ]
        t1 = time.time()
        result = subprocess.run(
            list(map(str, command)), capture_output=True, text=True, cwd=work
        )
        t2 = time.time()
        _log(
            out,
            phase="time",
            format=encoding,
            storage=storage,
            shape=key,
            build=build,
            ms=ms,
            start=t1,
            end=t2,
            rc=result.returncode,
        )
        events = {
            int(e["m"]): e
            for e in (
                json.loads(x) for x in result.stdout.splitlines() if x.startswith("{")
            )
        }
        base = {"format": encoding, "storage": storage, "build": build, "n": n, "k": k}
        stops = _runner_stops(base, ms, result, events)
        segments = None
        if not stops:
            warmups = [int(events[m]["warmups"]) for m in ms]
            segments, split_problem = split_by_m(trace_rows(trace), warmups, samples)
            if split_problem:
                stops.append({**base, "ms": ms, "error": split_problem})
        if not stops:
            for m, segment in zip(ms, segments):
                record = _record(
                    settings,
                    plan,
                    predictions,
                    prov,
                    builds,
                    inputs,
                    work,
                    references,
                    base,
                    m,
                    segment,
                    events.get(m, {}),
                    tag,
                    samples,
                    repeat,
                    stops,
                    identity(build),
                )
                if record:
                    results.write(json.dumps(record) + "\n")
        results.flush()
        _log(
            out,
            phase="check",
            format=encoding,
            storage=storage,
            shape=key,
            build=build,
            start=t2,
            end=time.time(),
        )
        if stops:
            with (out / "stops.jsonl").open("a") as stream:
                stream.writelines(json.dumps(s) + "\n" for s in stops)
            print(json.dumps({"stop": stops[:3]}), flush=True)
            raise SystemExit(3)
        with (out / "units.jsonl").open("a") as stream:
            unit = [encoding, storage, build, n, k, repeat]
            entry = {
                "unit": unit,
                "ms": ms,
                "protocol": MEASUREMENT_PROTOCOL,
                "table_sha256": identity(build)["table_sha256"],
            }
            stream.write(json.dumps(entry) + "\n")
        shutil.rmtree(trace, ignore_errors=True)
        print(
            f"{encoding} {key} build {build} {storage} Ms={len(ms)} {t2 - t1:.1f}s",
            flush=True,
        )
    shutil.rmtree(work, ignore_errors=True)


def _warm_up_complete(event):
    """Whether one M's report shows the sweep's warm-up: the floor it applied
    is WARMUP_SECONDS, and it ran at least WARMUPS launches lasting at least
    that long, unless it stopped at WARMUP_LAUNCH_CAP launches."""
    launches = int(event.get("warmups", 0))
    seconds = float(event.get("warmup_seconds", 0))
    return (
        event.get("warmup_floor_seconds") == WARMUP_SECONDS
        and launches >= WARMUPS
        and (seconds >= WARMUP_SECONDS or launches >= WARMUP_LAUNCH_CAP)
    )


def _runner_stops(base, ms, result, events):
    """The stops of one runner process, checked before its trace is read:
    non-finite outputs (the runner reports them without a warm-up), then a
    failed run, missing or extra M values, reports from another measurement
    protocol, and warm-ups short of the floor. An empty list means every M can
    be split and checked, and each record shows its own warm-up."""
    unwritten = {m: e for m, e in events.items() if e.get("nonfinite", 1) != 0}
    if unwritten:
        return [
            {
                **base,
                "m": m,
                "error": "non-finite output",
                "nonfinite": e.get("nonfinite"),
            }
            for m, e in sorted(unwritten.items())
        ]
    if result.returncode or sorted(events) != sorted(ms):
        return [
            {
                **base,
                "ms": ms,
                "error": f"rc {result.returncode}, reported M values {sorted(events)}",
                "stderr": (result.stderr + result.stdout)[-800:],
            }
        ]
    other = {m: events[m].get("protocol") for m in ms}
    other = {m: v for m, v in other.items() if v != MEASUREMENT_PROTOCOL}
    if other:
        return [
            {
                **base,
                "ms": ms,
                "error": f"runner reports measurement protocol {other}, "
                f"expected {MEASUREMENT_PROTOCOL}",
            }
        ]
    short = {
        m: [events[m].get(f) for f in ("warmups", "warmup_seconds")]
        for m in ms
        if not _warm_up_complete(events[m])
    }
    if short:
        return [
            {
                **base,
                "ms": ms,
                "error": f"warm-up short of {WARMUPS} launches and "
                f"{WARMUP_SECONDS} s (launches, seconds): {short}",
            }
        ]
    return []


def _record(
    settings,
    plan,
    predictions,
    prov,
    builds,
    inputs,
    work,
    references,
    base,
    m,
    segment,
    event,
    tag,
    samples,
    repeat,
    stops,
    build_identity,
):
    encoding, storage, build = base["format"], base["storage"], base["build"]
    n, k = base["n"], base["k"]
    p = predictions[(encoding, storage, build, n, k, m)]
    issued = {json.dumps(launch_identity(x)) for x in segment}
    expected = json.dumps([p["entry"], p["grid"], p["workgroup"]])
    warmups = int(event["warmups"])
    if len(segment) != 1 + warmups + samples or issued != {expected}:
        stops.append(
            {
                **base,
                "m": m,
                "error": "launch mismatch",
                "launches": len(segment),
                "issued": sorted(issued),
                "predicted": expected,
            }
        )
        return None
    if m not in references:
        z = np.load(inputs / f"ref_{m}.npz")
        references[m] = (z["idx"], z["ref"], z["bound"])
    idx, ref, bound = references[m]
    y = np.fromfile(work / f"y_{m}.{tag}.f32", dtype=np.float32)
    ratio = oracle_ratio(y, ref, bound, storage)
    if not ratio <= 1.0:
        stops.append({**base, "m": m, "error": "oracle", "oracle_ratio": ratio})
        return None
    times = [
        (int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1000
        for x in segment[-samples:]
    ]
    weight_bytes = (inputs / "weights.bin").stat().st_size
    element = 2 if storage == "f16" else 4
    copies = event.get("weight_copies") or 0
    identity = launch_identity(segment[-1])
    # A benchmark plan's build 0 runs the shipped table, not the built-in
    # schedule alone.
    schedule = plan.get("schedule", "built-in")
    record = {
        "target": plan["target"],
        **base,
        "m": m,
        "policy": builds[build]["policy"],
        "config": builds[build]["config"],
        "default": build == 0 and schedule == "built-in",
        "schedule": schedule if build == 0 else "forced",
        "repeat": repeat,
        "median_us": statistics.median(times),
        "samples_us": times,
        "kernel": identity[0],
        "grid": identity[1],
        "workgroup": identity[2],
        "predicted": {
            "entry": p["entry"],
            "grid": p["grid"],
            "workgroup": p["workgroup"],
        },
        "prediction_match": True,
        "same_as_default": bool(p.get("same_as_default")),
        "image_sha256": p["image_sha256"],
        "oracle_ratio": ratio,
        "samples_checked": int(len(idx)),
        "nonfinite": 0,
        "weight_bytes": weight_bytes,
        "weight_copies": copies,
        "weight_bytes_read": weight_bytes * (1 + warmups + samples),
        "rotated_weight_bytes": copies * weight_bytes,
        # Cold only when the rotation spans the cold size (tiny weights hit
        # the runner's copy cap).
        "cold": copies * weight_bytes >= COLD_BYTES,
        "traffic_bytes_per_launch": weight_bytes + m * k * element + m * n * element,
        "cold_bytes": COLD_BYTES,
        "protocol": MEASUREMENT_PROTOCOL,
        "warmups": warmups,
        "warmup_seconds": event["warmup_seconds"],
        "warmup_floor": {"launches": WARMUPS, "seconds": WARMUP_SECONDS},
        "samples": samples,
        "timing": "rocprofv3-kernel",
        "launch_event_median_us": event.get("median_us"),
        "runner": "time-sampled",
        "pci_bus_id": (event.get("pci_bus_id") or "").lower() or None,
        "table_sha256": build_identity["table_sha256"],
        "rules_sha256": build_identity["rules_sha256"],
        "package_sha256": build_identity["package_sha256"],
        "provenance": prov,
    }
    if p.get("dispatcher_override"):
        record["dispatcher_override"] = True
    return record

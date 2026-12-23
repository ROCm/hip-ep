#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The sources stage (CPU only): the generator's inputs from the sweep
records, written where regenerate.py reads them.

For each encoding, one record per (N, K, M, config) of the FP32 sweep: the
build's forced config ({} with "default": true for the built-in schedule),
the 25-sample median where the point was re-measured (repeat 2), otherwise
the sweep's median (repeat 0), the sample count, the launched kernel and
grid, and "dispatcher_override" where the dispatcher chose the launch.
Forced points that launch the built-in schedule's kernel and grid were not
timed; the built-in record stands for them.

Checks: no stops recorded; every record was timed under the sweep's
measurement protocol (records.load), which the provenance names; every
record's launch matched its prediction; every point has exactly one built-in
record.

Writes Schedules/sources/<target>-<encoding>-f32-<tag>.jsonl.gz (records sorted
by N, K, M and config; gzip with mtime 0, so the bytes are reproducible) and
<target>-f32-<tag>.provenance.json (the plan's spec, the source commit, each
build's table and rules hashes, the protocol, the noise thresholds and the
record counts)."""

import gzip
import hashlib
import io
import json

from config import (
    COLD_BYTES,
    MEASUREMENT_PROTOCOL,
    WARMUP_SECONDS,
    WARMUPS,
    source_commit,
)
import records

F32_POLICY = "packed_matmul.f32_io.f16_operands.accum_f32.tree"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _records(settings, encoding):
    run = settings.work / "runs" / encoding
    stops = run / "stops.jsonl"
    if stops.exists() and stops.read_text().strip():
        raise SystemExit(f"{encoding}: stops recorded in {stops}")
    chosen = {}
    for r in records.load(run / "results.jsonl"):
        if r["storage"] != "f32" or r["repeat"] not in (0, 2):
            continue
        if not r["prediction_match"]:
            raise SystemExit(
                f"{encoding}: launch mismatch at {r['build'], r['n'], r['k'], r['m']}"
            )
        key = (r["build"], r["n"], r["k"], r["m"])
        if key not in chosen or r["repeat"] == 2:
            chosen[key] = r
    defaults = {key[1:] for key in chosen if key[0] == 0}
    missing = {key[1:] for key in chosen} - defaults
    if missing:
        raise SystemExit(
            f"{encoding}: {len(missing)} points without a built-in record, "
            f"for example {sorted(missing)[:3]}"
        )
    rows = []
    for (build, n, k, m), r in chosen.items():
        record = {
            "policy": F32_POLICY,
            "encoding": encoding,
            "n": n,
            "k": k,
            "m": m,
            "config": r["config"] or {},
            "median_us": r["median_us"],
            "samples": len(r["samples_us"]),
            "kernel": r["kernel"],
            "grid": r["grid"],
        }
        if build == 0:
            record["default"] = True
        if r.get("dispatcher_override"):
            record["dispatcher_override"] = True
        rows.append(record)
    rows.sort(
        key=lambda r: (r["n"], r["k"], r["m"], json.dumps(r["config"], sort_keys=True))
    )
    resampled = sum(r["repeat"] == 2 for r in chosen.values())
    return rows, {
        "records": len(rows),
        "points": len(defaults),
        "resampled_25": resampled,
    }


def run(settings, tag, sources_dir, encodings=None):
    plan = settings.plan()
    if plan.get("schedule", "built-in") != "built-in":
        raise SystemExit(
            "a benchmark plan (schedule shipped) times the shipped table, not the "
            "built-in schedule the generator compares with; plan a sweep without "
            '"schedule" for sources'
        )
    target = plan["target"]
    sources_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for encoding in encodings or sorted(plan["runs"]):
        rows, counts[encoding] = _records(settings, encoding)
        text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        buffer = io.BytesIO()
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9
        ) as stream:
            stream.write(text.encode())
        (sources_dir / f"{target}-{encoding}-f32-{tag}.jsonl.gz").write_bytes(
            buffer.getvalue()
        )
        print(encoding, len(rows), "records")
    builds = {}
    for b in plan["builds"]:
        tables = settings.work / "tables" / f"build{b['build']}"
        rules = tables / f"{target}.rules.loom"
        builds[b["build"]] = {
            "config": b["config"],
            "lut_sha256": _sha(tables / f"{target}.lut.json"),
            "rules_sha256": _sha(rules) if rules.exists() else None,
        }
    noise_path = settings.work / "noise.json"
    provenance = {
        "target": target,
        "compute_units": settings.compute_units,
        "source_commit": source_commit(settings.source),
        "spec": plan["spec"],
        "builds": builds,
        "protocol": {
            "timing": "rocprofv3 kernel time, median of the samples",
            "warmups": f"at least {WARMUPS} launches, then until the warm-up's measured time reaches {WARMUP_SECONDS} s, per M",
            "measurement_protocol": MEASUREMENT_PROTOCOL,
            "cold_bytes": COLD_BYTES,
            "samples": "5 per point; 25 where the resample stage selected it",
            "launches": "every launch checked against its CPU prediction",
        },
        "noise": json.loads(noise_path.read_text()) if noise_path.exists() else None,
        "records": counts,
    }
    (sources_dir / f"{target}-f32-{tag}.provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n"
    )
    print("provenance written")

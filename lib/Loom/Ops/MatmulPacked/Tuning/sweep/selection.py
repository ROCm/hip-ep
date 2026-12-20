#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The resample, repeats and noise stages (CPU only): which points to time
again, and the noise thresholds the generator uses.

resample: the points to re-measure with 25 samples (time --samples 25
  --repeat 2), from each encoding's sweep records (repeat 0, FP32):
  a) sample spread (max - min) / median above 10%;
  b) a forced record that launches the built-in schedule's kernel and grid
     but whose median differs from the built-in record's by more than the
     threshold: both records;
  c) the two fastest configurations of a point within the threshold: both.
  The threshold is max(band epsilon, 5%) with the T40 bands (3.89% below
  M = 16, 5.00% from M = 16), so 5% in both bands. Writes
  WORK/resample/points-<encoding>.jsonl, points.jsonl (every encoding's) and
  summary.json.
repeats: the built-in record (build 0) at every point whose
  sha256("<encoding> f32 <N> <K> <M>") starts with a byte divisible by 8,
  chosen without looking at timings, to time again with the sweep's protocol
  (time --samples 5 --repeat 1). Writes WORK/repeats/points-<encoding>.jsonl
  and points.jsonl (every encoding's).
noise: per repeated point, |median(repeat 0) / median(repeat 1) - 1| of the
  built-in record; each band's threshold is the nearest-rank p95 over every
  repeated point of the band (M < 16 and M >= 16), pooled over the encodings.
  Writes WORK/noise.json; the generator takes the two values as --epsilon."""

import hashlib
import json
import math
from collections import defaultdict

T40_EPSILONS = {False: 0.0389, True: 0.0500}
SPREAD = 0.10
TIE = 0.05
BAND_EDGE = 16


def _records(settings, encoding, repeats):
    path = settings.work / "runs" / encoding / "results.jsonl"
    if not path.exists():
        raise SystemExit(f"no sweep records for {encoding}: {path}")
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record["storage"] == "f32" and record["repeat"] in repeats:
                out.append(record)
    return out


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def resample(settings, encodings):
    summary = {}
    every = []
    for encoding in encodings:
        main = {
            (r["build"], r["n"], r["k"], r["m"]): r
            for r in _records(settings, encoding, {0})
        }
        reason = defaultdict(set)
        for key, r in main.items():
            samples = r["samples_us"]
            if (max(samples) - min(samples)) / r["median_us"] > SPREAD:
                reason[key].add("spread")
        by_point = defaultdict(list)
        for key, r in main.items():
            by_point[key[1:]].append(r)
        for point, rs in by_point.items():
            threshold = max(T40_EPSILONS[point[2] >= BAND_EDGE], TIE)
            default = next((r for r in rs if r["build"] == 0), None)
            if default is None:
                continue
            for r in rs:
                change = abs(r["median_us"] / default["median_us"] - 1)
                if r["build"] and r.get("same_as_default") and change > threshold:
                    reason[(r["build"], *point)].add("same-kernel")
                    reason[(0, *point)].add("same-kernel")
            top = sorted(rs, key=lambda r: r["median_us"])
            if (
                len(top) > 1
                and top[1]["median_us"] / top[0]["median_us"] - 1 <= threshold
            ):
                for r in top[:2]:
                    reason[(r["build"], *point)].add("near-tie")
        rows = [
            {
                "format": encoding,
                "storage": "f32",
                "build": build,
                "n": n,
                "k": k,
                "m": m,
                "reasons": sorted(reason[(build, n, k, m)]),
            }
            for build, n, k, m in sorted(reason)
        ]
        _write(settings.work / "resample" / f"points-{encoding}.jsonl", rows)
        every += rows
        counts = defaultdict(int)
        for reasons in reason.values():
            for x in reasons:
                counts[x] += 1
        summary[encoding] = {
            "records": len(main),
            "points_to_time": len(reason),
            "by_reason": dict(counts),
            "shapes": len({key[1:3] for key in reason}),
        }
    _write(settings.work / "resample" / "points.jsonl", every)
    (settings.work / "resample" / "summary.json").write_text(
        json.dumps(summary, indent=1)
    )
    print(json.dumps(summary, indent=1))


def repeats(settings, encodings):
    every = []
    for encoding in encodings:
        rows = []
        for r in _records(settings, encoding, {0}):
            if r["build"] != 0:
                continue
            key = f"{encoding} f32 {r['n']} {r['k']} {r['m']}"
            if hashlib.sha256(key.encode()).digest()[0] % 8:
                continue
            rows.append(
                {
                    "format": encoding,
                    "storage": "f32",
                    "build": 0,
                    "n": r["n"],
                    "k": r["k"],
                    "m": r["m"],
                }
            )
        _write(settings.work / "repeats" / f"points-{encoding}.jsonl", rows)
        every += rows
        print(encoding, "repeat points", len(rows))
    _write(settings.work / "repeats" / "points.jsonl", every)


def _p95(values):
    values = sorted(values)
    return values[max(0, math.ceil(0.95 * len(values)) - 1)] if values else None


def noise(settings, encodings):
    changes = {"below_16": [], "from_16": []}
    per_encoding = {}
    for encoding in encodings:
        medians = defaultdict(dict)
        for r in _records(settings, encoding, {0, 1}):
            if r["build"] == 0:
                medians[(r["n"], r["k"], r["m"])][r["repeat"]] = r["median_us"]
        count = 0
        for (n, k, m), by_repeat in medians.items():
            if 0 in by_repeat and 1 in by_repeat:
                band = "below_16" if m < BAND_EDGE else "from_16"
                changes[band].append(abs(by_repeat[0] / by_repeat[1] - 1))
                count += 1
        per_encoding[encoding] = count
    result = {
        "method": "built-in (build 0) repeat, |r0/r1 - 1|, nearest-rank p95, pooled "
        "over the encodings; points chosen by sha256('<encoding> f32 N K M') % 8 == 0, "
        "timed with the sweep's protocol",
        "repeated_points": per_encoding,
        "points_per_band": {band: len(v) for band, v in changes.items()},
        "epsilon_below_16": _p95(changes["below_16"]),
        "epsilon_from_16": _p95(changes["from_16"]),
    }
    (settings.work / "noise.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

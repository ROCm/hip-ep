#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run the Linux HIP event replay executable and retain paired timings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from .linux_headroom import CACHE_CASES, MIN_PAIRS, paired_gain


def replay_arguments(case: str, signature: dict) -> tuple[list[int], int]:
    """Reject signatures the fixed-size qualification executable cannot replay."""
    if case == "fc2":
        fields = {
            "m": 1,
            "h": 2048,
            "i": 512,
            "k": 8,
            "gs": 32,
            "zp": 0,
            "experts": 256,
            "activation": "shuffled int8 per group",
            "activation_scale": "fp32",
            "weight": "uint4",
            "weight_scale": "fp16",
            "output": "fp16",
            "weight_row_bytes": 256,
            "scale_row_elements": 16,
            "layout": "expert-major, output-row major",
        }
        if any(signature.get(k) != v for k, v in fields.items()) or signature.get(
            "bias"
        ) not in (0, 1):
            raise ValueError(
                "FC2 signature does not match the supported shape and layout"
            )
        return [0], int(signature["bias"])
    widths = {"8192": [8192], "4096": [4096], "pair": [8192, 4096]}
    if case not in widths:
        raise ValueError(f"Unknown replay case {case}")
    precision = {
        "a": "fp16",
        "b": "uint4",
        "scale": "fp16",
        "accumulator": "fp32",
        "c": "fp16",
    }
    if (
        signature.get("precision") != precision
        or signature.get("layout")
        != "row-major A/C, N-major packed B and N-major scales"
    ):
        raise ValueError("WMMA precision or layout differs from the native replay")
    strides = []
    for width, projection in zip(widths[case], signature["projections"], strict=True):
        fields = {
            "m": 8192,
            "n": width,
            "k": 2048,
            "lda": 2048,
            "ldc": width,
            "gs": 32,
            "zp": 0,
        }
        if any(projection.get(k) != v for k, v in fields.items()):
            raise ValueError(
                "WMMA signature does not match the supported shape and strides"
            )
        stride = projection["b_row"]
        if not isinstance(stride, int) or stride < 1024 or stride % 16:
            raise ValueError("Invalid WMMA packed weight row stride")
        strides.append(stride)
    return strides, 0


def measure(executable: Path, spec: dict, output: Path) -> dict:
    case = spec["case"]
    baseline = spec["baseline"]
    signature = spec["signature"]
    strides, bias = replay_arguments(case, signature)
    size = len(strides)
    if len(baseline) != size or any(len(cfg) != size for cfg in spec["candidates"]):
        raise ValueError("each configuration must have one ID per replayed launch")
    if not spec["candidates"]:
        raise ValueError("at least one alternative configuration is required")
    captured = (
        [signature["cfg"]]
        if case == "fc2"
        else [p["cfg"] for p in signature["projections"]]
    )
    if baseline != captured:
        raise ValueError("baseline ID does not match the captured launch configuration")
    with executable.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != spec["scope"].get(
            "harness_sha256"
        ):
            raise ValueError("replay executable does not match its build identifier")

    def run(config, cache, tag):
        args = [
            str(executable.resolve()),
            case,
            str(baseline[0]),
            str(config[0]),
            cache,
            str(MIN_PAIRS),
            str(strides[0]),
            str(bias),
        ]
        if case == "pair":
            args.extend([str(baseline[1]), str(config[1]), str(strides[1])])
        result = subprocess.run(
            args, capture_output=True, text=True, encoding="utf-8", check=False
        )
        (output / f"{tag}-{cache}.csv").write_text(result.stdout, encoding="utf-8")
        (output / f"{tag}-{cache}.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode:
            return {"error": result.stderr.strip(), "pairs": []}
        rows = list(csv.DictReader(result.stdout.splitlines()))
        if len(rows) != MIN_PAIRS:
            raise ValueError(
                f"Expected {MIN_PAIRS} paired observations in {tag}-{cache}"
            )
        pairs = [
            {
                "order": row["order"],
                "baseline_us": float(row["baseline_us"]),
                "candidate_us": float(row["candidate_us"]),
            }
            for row in rows
        ]
        if any(
            pair["order"] != ("BA" if i % 2 else "AB") for i, pair in enumerate(pairs)
        ):
            raise ValueError(
                f"Expected alternating native timing order in {tag}-{cache}"
            )
        return {"pairs": pairs}

    output.mkdir(parents=True, exist_ok=True)
    sweep = []
    for i, cfg in enumerate(spec["candidates"]):
        print(f"{case}: testing {cfg}", flush=True)
        trials = {
            condition: run(cfg, condition, f"candidate-{i}")
            for condition in CACHE_CASES
        }
        sweep.append({"config": cfg, "trials": trials})
    eligible = [
        r
        for r in sweep
        if all(r["trials"][condition]["pairs"] for condition in CACHE_CASES)
    ]
    if not eligible:
        raise ValueError(f"All alternatives failed for {case}. See {output}.")

    def score(row):
        scores = []
        for condition in CACHE_CASES:
            pairs = row["trials"][condition]["pairs"]
            change = statistics.median(
                pair["baseline_us"] - pair["candidate_us"] for pair in pairs
            )
            scores.append(change)
        return min(scores)

    finalist = max(eligible, key=score)["config"]
    print(f"{case}: confirming {finalist} in fresh runs", flush=True)
    confirmation = {
        condition: run(finalist, condition, "confirmation") for condition in CACHE_CASES
    }
    correct = all(confirmation[condition]["pairs"] for condition in CACHE_CASES)
    trial = {
        "scope": spec["scope"],
        "signature": signature,
        "baseline": baseline,
        "baseline_kernels": spec["baseline_kernels"],
        "baseline_geometry": spec["baseline_geometry"],
        "candidate": finalist,
        "correct": correct,
        "sweep": sweep,
        "confirmation": {key: result["pairs"] for key, result in confirmation.items()},
        "status": "measured replay gain"
        if correct
        and all(
            paired_gain(result["pairs"]) is not None for result in confirmation.values()
        )
        else "no demonstrated gain",
    }
    (output / "trial.json").write_text(
        json.dumps(trial, indent=2) + "\n", encoding="utf-8"
    )
    return trial


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--executable", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        result = measure(args.executable, spec, args.out)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        ap.exit(1, f"kernel A/B: {exc}\n")
    print(f"{result['status']}. Evidence in {args.out / 'trial.json'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Linux dispatch inventory and evidence-backed kernel headroom."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from .. import trace

PHASES = {"prefill", "decode"}
CACHE_CASES = ("hot", "rotating")
MIN_PAIRS = 30
MIN_WINS = 21
SOURCE_ROOT = "lib/Runtime/Kernels/hip/"
SOURCES = {
    "MatMulNBits": "matmul_nbits_kernel.hip",
    "matmul_nbits": "matmul_nbits_kernel.hip",
    "qmoe_decode": "qmoe_kernel.hip",
    "qmoe_": "qmoe_kernel.hip",
    "topk_routing": "qmoe_kernel.hip",
    "dsa_attention_kernel": "dynamic_sparse_attention_kernel.hip",
    "gatedDeltaNet": "gated_delta_net_kernel.hip",
    "sai_": "sparse_attention_indexer_kernel.hip",
}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _identifier(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()[:20]


def capture_digest(path: Path) -> str:
    """Bind evidence to the native captures rather than a report filename."""
    raw = path / "raw"
    files = sorted(raw.rglob("*_results.json"))
    if not files:
        raise ValueError(f"No native rocprofv3 results in {raw}")
    digests = []
    for file in files:
        with file.open("rb") as stream:
            digests.append(
                (
                    file.relative_to(raw).as_posix(),
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    return hashlib.sha256(_canonical(digests)).hexdigest()


def inventory(tr: trace.Trace) -> dict:
    """Account for every native dispatch, including unattributed activity."""
    trace.attribute(tr)
    samples: dict[str, list[int]] = defaultdict(list)
    totals: dict[str, int] = defaultdict(int)
    rows = {}
    unclassified: dict[str, int] = defaultdict(int)
    unmatched = 0
    launches = 0
    for i, dispatch in enumerate(tr.ops):
        if dispatch["op"] != trace.OP_DISPATCH:
            continue
        launches += 1
        scope = int(tr.op_range[i])
        op = trace._innermost_op_range(tr, scope)
        phase = trace.phase_range(tr, scope)
        phase_name = phase.name.split(".", 2)[1] if phase else "unclassified"
        kernel = tr.name(dispatch["aux"])
        activity = tr.activity[int(dispatch["seq"])]
        shape = tr.ranges[op].name if op >= 0 else None
        key = {
            "phase": phase_name,
            "op_shape": shape,
            "kernel": kernel,
            "device": int(dispatch["device"]) or None,
            "grid": activity.grid,
            "workgroup": activity.workgroup,
        }
        if not tr.op_enter[i]:
            unmatched += 1
        # Missing geometry or operator attribution prohibits a replay join.
        reasons = []
        if phase_name not in PHASES:
            reasons.append("outside measured prefill or decode")
        if not shape:
            reasons.append("no operator range")
        if not (activity.grid and activity.workgroup and key["device"]):
            reasons.append("missing device or launch geometry")
        for reason in reasons:
            unclassified[reason] += 1
        identifier = _identifier(key)
        ns = int(dispatch["end"]) - int(dispatch["begin"])
        if ns < 0:
            raise ValueError(f"Negative duration for dispatch {activity.dispatch_id}")
        samples[identifier].append(ns)
        totals[phase_name] += ns
        if identifier not in rows:
            source = next(
                (
                    SOURCE_ROOT + file
                    for token, file in SOURCES.items()
                    if token in kernel
                ),
                None,
            )
            operator = trace.op_family(shape) if shape else None
            problem_shape = shape.partition(" ")[2] if shape else None
            rows[identifier] = dict(
                id=identifier,
                **key,
                source=source,
                classified=not reasons,
                operator=operator,
                problem_shape=problem_shape or None,
                unclassified_reasons=reasons,
            )
    total_ns = sum(totals.values())
    if launches != tr.meta["raw_dispatches"] or total_ns != tr.meta["raw_kernel_ns"]:
        raise ValueError(
            "Linux kernel inventory does not reconcile with the raw dispatch records"
        )
    for identifier, row in rows.items():
        ns = samples[identifier]
        summed = sum(ns)
        phase_ns = totals[row["phase"]]
        row.update(
            calls=len(ns),
            sum_ns=summed,
            median_us=statistics.median(ns) / 1000,
            p95_us=float(np.percentile(ns, 95)) / 1000,
            phase_share_pct=100 * summed / phase_ns if phase_ns else 0,
        )
    return {
        "raw_dispatches": launches,
        "raw_kernel_ns": total_ns,
        "phase_kernel_ns": dict(totals),
        "unmatched_dispatches": unmatched,
        "unclassified_dispatches": sum(
            row["calls"] for row in rows.values() if not row["classified"]
        ),
        "unclassified_by_reason": dict(unclassified),
        "groups": sorted(
            rows.values(), key=lambda row: (row["phase"], -row["sum_ns"], row["id"])
        ),
    }


def paired_gain(pairs: list[dict]) -> float | None:
    """Median saving in microseconds, gated on wins and effect size."""
    if len(pairs) != MIN_PAIRS:
        return None
    baseline = []
    deltas = []
    for i, pair in enumerate(pairs):
        if pair.get("order") != ("BA" if i % 2 else "AB"):
            return None
        a, b = float(pair["baseline_us"]), float(pair["candidate_us"])
        if not np.isfinite(a + b) or min(a, b) <= 0:
            return None
        baseline.append(a)
        deltas.append(a - b)
    gain = statistics.median(deltas)
    # 21/30 one-sided sign test p < 0.05. Also require a material median.
    if (
        sum(delta > 0 for delta in deltas) < MIN_WINS
        or gain < statistics.median(baseline) * 0.01
    ):
        return None
    return gain


def _same_case(binding: dict, trial: dict, rows: dict) -> bool:
    ids = binding["groups"]
    if not ids or any(identifier not in rows for identifier in ids):
        return False
    if not all(rows[identifier]["classified"] for identifier in ids):
        return False
    if (
        binding["signature"] != trial["signature"]
        or binding["baseline"] != trial["baseline"]
    ):
        return False
    if not binding.get("runtime_evidence") or not binding.get("model_evidence"):
        return False
    matched = [rows[identifier] for identifier in ids]
    if len({(row["phase"], row["device"]) for row in matched}) != 1:
        return False
    # A pair must have equal launch counts to have one meaningful call count.
    if len({row["calls"] for row in matched}) != 1:
        return False
    return [row["kernel"] for row in matched] == trial["baseline_kernels"] and [
        [row["grid"], row["workgroup"]] for row in matched
    ] == trial["baseline_geometry"]


def qualify(ledger: dict, qualification: dict, capture: str) -> list[dict]:
    if (
        qualification.get("schema") != 1
        or qualification.get("capture_sha256") != capture
    ):
        raise ValueError("Replay evidence is for a different native capture or schema")
    scope = qualification["scope"]
    rows = {row["id"]: row for row in ledger["groups"]}
    cases = []
    counted = set()
    for binding in qualification["bindings"]:
        trial = binding["trial"]
        if trial["scope"] != scope or not _same_case(binding, trial, rows):
            raise ValueError(
                f"Replay shape, geometry, or device mismatch for {binding['case']}"
            )
        result = {
            "case": binding["case"],
            "groups": binding["groups"],
            "status": "no demonstrated gain",
        }
        selected = [
            row for row in trial["sweep"] if row["config"] == trial["candidate"]
        ]
        if trial.get("correct") is True and len(selected) == 1:
            gains = [
                paired_gain(trial["confirmation"][condition])
                for condition in CACHE_CASES
            ]
            screening = [
                paired_gain(selected[0]["trials"][c]["pairs"]) for c in CACHE_CASES
            ]
            if all(gain is not None for gain in gains + screening):
                ids = set(binding["groups"])
                # The grouped WMMA pair corroborates the individual recipes.
                # Its time must never be counted again as a separate gain.
                status = (
                    "corroborating replay"
                    if binding.get("corroborating")
                    else "measured replay gain"
                )
                if status == "measured replay gain" and counted & ids:
                    raise ValueError(
                        f"Dispatch group counted twice for {binding['case']}"
                    )
                if status == "measured replay gain":
                    counted.update(ids)
                gain = min(gains)
                result.update(
                    status=status,
                    candidate=trial["candidate"],
                    hot_gain_us=gains[0],
                    rotating_gain_us=gains[1],
                    conservative_gain_us=gain,
                    calls=rows[binding["groups"][0]]["calls"],
                    phase=rows[binding["groups"][0]]["phase"],
                    **(
                        {
                            "opportunity_ms": gain
                            * rows[binding["groups"][0]]["calls"]
                            / 1000
                        }
                        if status == "measured replay gain"
                        else {}
                    ),
                )
        cases.append(result)
    return sorted(cases, key=lambda row: -row.get("opportunity_ms", 0.0))


def native_confirmation(evidence: dict) -> list[dict]:
    """Derive native wall-time results from paired receipts and route diagnostics."""
    results = []
    for entry in evidence.get("native_confirmation", []):
        pairs = entry["pairs"]
        history = entry["routing_check"]
        phase = entry["phase"]
        if phase not in PHASES or entry["scope"] != evidence["scope"]:
            raise ValueError("Native phase or device does not match replay evidence")
        if len(pairs) != 3 or [p["order"] for p in pairs] != ["AB", "BA", "AB"]:
            raise ValueError("Expected three interleaved native phase pairs")
        controls = (entry["baseline_config"], entry["candidate_config"])
        if not controls[1] or controls[0] == controls[1]:
            raise ValueError(
                "Native confirmation is missing its alternative configuration"
            )
        result = dict(
            case=entry["case"],
            phase=phase,
            pairs=pairs,
            routing_check=history,
            status="no demonstrated native phase gain",
        )
        baseline = []
        candidate = []
        same_sequence = True
        for pair in pairs:
            a, b = pair["baseline"], pair["candidate"]
            for row, config in zip((a, b), controls, strict=True):
                if (
                    row["configuration"] != config
                    or row["seed_sha256"] != evidence["scope"]["seed_sha256"]
                    or row["context"] != evidence["scope"]["context"]
                    or row["chunk"] != evidence["scope"]["chunk"]
                    or row["completed"] is not True
                ):
                    raise ValueError(
                        "Native run has a different workload or configuration"
                    )
            t_a, t_b = float(a[f"{phase}_seconds"]), float(b[f"{phase}_seconds"])
            if not np.isfinite(t_a + t_b) or min(t_a, t_b) <= 0:
                raise ValueError("Invalid native phase time")
            baseline.append(t_a)
            candidate.append(t_b)
            same_sequence &= (
                a["output_sha256"] == b["output_sha256"] == history.get("output_sha256")
            )
        same_routes = (
            history.get("baseline_sha256")
            and history["baseline_sha256"] == history.get("candidate_sha256")
            and history.get("calls", 0) > 0
            and history.get("baseline_resident_experts")
            == evidence["scope"]["gpu_experts"]
            and history.get("candidate_resident_experts")
            == evidence["scope"]["gpu_experts"]
        )
        result.update(
            baseline_median_ms=1000 * statistics.median(baseline),
            candidate_median_ms=1000 * statistics.median(candidate),
        )
        deltas = [a - b for a, b in zip(baseline, candidate, strict=True)]
        if same_sequence and same_routes and min(deltas) > 0:
            result.update(
                status="measured native phase gain",
                median_saving_ms=1000 * statistics.median(deltas),
            )
        elif not same_sequence or not same_routes:
            result.update(
                status="unconfirmed native timing",
                reason="token, route, or residency evidence differs",
            )
        results.append(result)
    return results


def calibration_limits(calibration: dict | None, scope: dict | None) -> dict:
    if not calibration:
        return {"status": "unavailable", "reason": "no calibration evidence"}
    if (
        scope is None
        or calibration.get("schema") != 1
        or calibration.get("scope") != scope
    ):
        raise ValueError(
            "Calibration device, clock policy, or build differs from replay evidence"
        )
    limits = {}
    requirements = {
        "physical_dram_read": {
            "large_read",
            "large_write",
            "large_copy",
            "sparse_read",
        },
        "physical_dram_write": {"large_read", "large_write", "large_copy", "writeback"},
        "fp16_wmma": {"known_operations", "wave_width", "tail"},
    }
    for name, probes in requirements.items():
        record = calibration.get("limits", {}).get(name, {})
        checks = record.get("checks", {})
        value = record.get("value")
        if (
            record.get("status") == "validated"
            and all(
                checks.get(key, {}).get("passed") is True
                and checks[key].get("evidence")
                for key in probes
            )
            and isinstance(value, (int, float))
            and np.isfinite(value)
            and value > 0
            and record.get("unit") == ("FLOP/s" if name == "fp16_wmma" else "bytes/s")
        ):
            limits[name] = record
        else:
            limits[name] = {
                "status": "unavailable",
                "reason": record.get("reason", "validation gates not met"),
            }
    return limits


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--linux-trace", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSON report path")
    ap.add_argument(
        "--qualification", type=Path, help="matched shape and replay evidence"
    )
    ap.add_argument("--calibration", type=Path, help="scoped calibration evidence")
    args = ap.parse_args(argv)
    try:
        tr = trace.load(args.linux_trace)
        if tr.meta.get("tracer") != "rocprofv3":
            raise ValueError("--linux-trace expects a rocprofv3 capture directory")
        result = inventory(tr)
        result["capture_sha256"] = capture_digest(args.linux_trace)
        evidence = _read(args.qualification) if args.qualification else {}
        result["replay_cases"] = (
            qualify(result, evidence, result["capture_sha256"]) if evidence else []
        )
        result["native_confirmation"] = native_confirmation(evidence)
        result["hardware_limits"] = calibration_limits(
            _read(args.calibration) if args.calibration else None, evidence.get("scope")
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        ap.exit(1, f"kernel headroom: {exc}\n")
    print(
        f"Reconciled {result['raw_dispatches']:,} dispatches in {len(result['groups']):,} groups. "
        f"{result['unmatched_dispatches']:,} unmatched and {result['unclassified_dispatches']:,} unclassified."
    )
    for row in result["replay_cases"]:
        suffix = (
            f" ({row['opportunity_ms']:.3f} ms kernel-time opportunity)"
            if "opportunity_ms" in row
            else ""
        )
        print(f"{row['case']}: {row['status']}{suffix}")
    if not result["replay_cases"]:
        print("Inventory only. Supply qualified same-shape measurements to rank gains.")
    print(args.out)
    return 0

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Evidence requirements for the Linux headroom path."""

from copy import deepcopy
import hashlib
import json

import pytest

from hipep_perf.analysis import linux_headroom
from hipep_perf.analysis.kernel_ab import replay_arguments


def pairs(wins=30, gain=10):
    return [
        {
            "baseline_us": 100.0,
            "candidate_us": 100.0 - gain if i < wins else 130.0,
            "order": "BA" if i % 2 else "AB",
        }
        for i in range(30)
    ]


def test_capture_identifier_is_portable(tmp_path):
    raw = tmp_path / "raw" / "host"
    raw.mkdir(parents=True)
    (raw / "123_results.json").write_bytes(b"test-dispatches")
    entries = [
        ["host/123_results.json", hashlib.sha256(b"test-dispatches").hexdigest()]
    ]
    expected = hashlib.sha256(
        json.dumps(entries, separators=(",", ":")).encode()
    ).hexdigest()
    assert linux_headroom.capture_digest(tmp_path) == expected


def matching_evidence():
    geometry = [{"x": 8192, "y": 64, "z": 1}, {"x": 128, "y": 1, "z": 1}]
    ledger = {
        "groups": [
            {
                "id": "group",
                "kernel": "projection",
                "phase": "prefill",
                "device": 1,
                "grid": geometry[0],
                "workgroup": geometry[1],
                "classified": True,
                "calls": 90,
            }
        ]
    }
    signature = {
        "m": 8192,
        "n": 8192,
        "k": 2048,
        "layout": "row",
        "group_size": 32,
        "weight_bits": 4,
        "zero_point": "implicit",
    }
    scope = {"gpu_uuid": "GPU-ground-truth", "arch": "gfx1201", "clock_policy": "auto"}
    measurements = {condition: pairs() for condition in linux_headroom.CACHE_CASES}
    trial = {
        "scope": scope,
        "signature": deepcopy(signature),
        "baseline": [0],
        "candidate": [1],
        "correct": True,
        "baseline_kernels": ["projection"],
        "baseline_geometry": [geometry],
        "confirmation": measurements,
        "sweep": [
            {
                "config": [1],
                "trials": {k: {"pairs": v} for k, v in measurements.items()},
            }
        ],
    }
    evidence = {
        "scope": scope,
        "schema": 1,
        "capture_sha256": "capture",
        "bindings": [
            {
                "case": "projection",
                "groups": ["group"],
                "signature": signature,
                "baseline": [0],
                "trial": trial,
                "model_evidence": {"attribute": 4},
                "runtime_evidence": {"launch": 0},
            }
        ],
    }
    return ledger, evidence


def test_known_faster_control():
    ledger, evidence = matching_evidence()
    (case,) = linux_headroom.qualify(ledger, evidence, "capture")
    assert case["status"] == "measured replay gain"
    assert case["opportunity_ms"] == pytest.approx(0.9)


@pytest.mark.parametrize(
    "change", ["shape", "layout", "geometry", "attribution", "capture", "device"]
)
def test_invalid_replay_binding(change):
    ledger, evidence = matching_evidence()
    trial = evidence["bindings"][0]["trial"]
    capture = "capture"
    if change == "shape":
        trial["signature"]["n"] = 4096
    elif change == "layout":
        trial["signature"]["layout"] = "transposed"
    elif change == "geometry":
        trial["baseline_geometry"] = []
    elif change == "attribution":
        ledger["groups"][0]["classified"] = False
    elif change == "capture":
        capture = "different"
    else:
        trial["scope"] = {"gpu_uuid": "GPU-other"}
    with pytest.raises(ValueError, match="mismatch|different"):
        linux_headroom.qualify(ledger, evidence, capture)


@pytest.mark.parametrize(
    "observations", [pairs(wins=20), pairs(gain=0), pairs(gain=0.5), pairs()[:29]]
)
def test_noisy_or_incomplete_control(observations):
    assert linux_headroom.paired_gain(observations) is None


def test_confirms_in_both_cache_conditions():
    ledger, evidence = matching_evidence()
    evidence["bindings"][0]["trial"]["confirmation"] = {
        "hot": pairs(),
        "rotating": pairs(wins=10),
    }
    (case,) = linux_headroom.qualify(ledger, evidence, "capture")
    assert case["status"] == "no demonstrated gain"
    assert "opportunity_ms" not in case


def test_unavailable_calibration_does_not_remove_replay():
    ledger, evidence = matching_evidence()
    assert (
        linux_headroom.calibration_limits(None, evidence["scope"])["status"]
        == "unavailable"
    )
    calibration = {
        "schema": 1,
        "scope": evidence["scope"],
        "limits": {
            "physical_dram_read": {
                "status": "validated",
                "value": 1.0,
                "unit": "bytes/s",
                "checks": {"large_read": {"passed": True, "evidence": "known reads"}},
            }
        },
    }
    assert (
        linux_headroom.calibration_limits(calibration, evidence["scope"])[
            "physical_dram_read"
        ]["status"]
        == "unavailable"
    )
    assert linux_headroom.qualify(ledger, evidence, "capture")[0]["opportunity_ms"] > 0


def test_malformed_fixed_shape_replay():
    signature = {
        "precision": {
            "a": "fp16",
            "b": "uint4",
            "scale": "fp16",
            "accumulator": "fp32",
            "c": "fp16",
        },
        "layout": "row-major A/C, N-major packed B and N-major scales",
        "projections": [
            {
                "m": 8192,
                "n": 8192,
                "k": 2048,
                "lda": 2048,
                "ldc": 8192,
                "gs": 32,
                "zp": 0,
                "b_row": 1152,
            }
        ],
    }
    assert replay_arguments("8192", signature) == ([1152], 0)
    signature["projections"][0]["ldc"] = 4096
    with pytest.raises(ValueError, match="strides"):
        replay_arguments("8192", signature)

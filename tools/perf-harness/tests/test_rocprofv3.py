#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Small records shaped like rocprofiler-sdk 1.4.1 JSON."""

import csv
import json

from hipep_perf import trace, traced
from hipep_perf.analysis import linux_headroom


def record(kind, op, corr, start, end, tid=9, **fields):
    return {
        "kind": kind,
        "operation": op,
        "correlation_id": {"internal": corr},
        "thread_id": tid,
        "start_timestamp": start,
        "end_timestamp": end,
        **fields,
    }


def capture(directory, pid, name, offset):
    def timed(kind, op, corr, start, end, **fields):
        return record(kind, op, corr, offset + start, offset + end, **fields)

    def dispatch(number, corr, start, end):
        return timed(
            3,
            0,
            corr,
            start,
            end,
            dispatch_info={
                "kernel_id": 1,
                "agent_id": {"handle": 1},
                "queue_id": {"handle": 2},
                "dispatch_id": number,
                "grid_size": {"x": 256, "y": 1, "z": 1},
                "workgroup_size": {"x": 64, "y": 1, "z": 1},
            },
        )

    labels = ["phase.prefill.0", "hip_ep.graph.text sub=0", f"hip_ep.op.{name}", "mark"]
    doc = {
        "metadata": {"pid": pid},
        "agents": [{"id": {"handle": 1}, "name": "gfx1201", "type": 2}],
        "kernel_symbols": [{"kernel_id": 1, "kernel_name": name}],
        "strings": {
            "buffer_records": [
                {"operations": ["hipLaunchKernel", "hipMemcpyAsync"]},
                {
                    "operations": [
                        "roctxMarkA",
                        "roctxThreadRangeA",
                        "roctxProcessRangeA",
                    ]
                },
                {"operations": ["MEMORY_COPY_HOST_TO_DEVICE"]},
                {"operations": ["KERNEL_DISPATCH"]},
            ],
            "marker_api": [
                {"key": i, "value": label} for i, label in enumerate(labels, 10)
            ],
        },
        "buffer_records": {
            "hip_api": [timed(0, 0, 1, 20, 30), timed(0, 1, 2, 31, 32)],
            "kernel_dispatch": [dispatch(1, 1, 55, 85), dispatch(2, 0, 90, 95)],
            "memory_copy": [timed(2, 0, 2, 63, 93, bytes=4096)],
            "marker_api": [
                timed(1, 1, 12, 12, 40),
                timed(1, 1, 11, 7, 50),
                timed(1, 0, 13, 42, 42),
                timed(1, 1, 10, 5, 100),
            ],
        },
    }
    path = directory / "raw" / f"{pid}_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rocprofiler-sdk-tool": [doc]}), encoding="utf-8")


def test_report_imports_two_processes_with_reused_ids(tmp_path):
    (tmp_path / "metadata.json").write_text('{"tracer":"rocprofv3"}', encoding="utf-8")
    capture(tmp_path, 100, "one", 100)
    capture(tmp_path, 101, "two", 300)
    traced.postprocess(tmp_path)
    with (tmp_path / "trace_dispatches.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["op_range"] for r in rows] == [
        "hip_ep.op.one",
        "hip_ep.op.one",
        "",
        "hip_ep.op.two",
        "hip_ep.op.two",
        "",
    ]
    assert [r["pid"] for r in rows] == ["100"] * 3 + ["101"] * 3
    assert rows[0]["corr"] != rows[3]["corr"]
    assert rows[0]["queue"] != rows[3]["queue"]
    assert rows[0]["kernel_or_bytes"] == "one"
    assert rows[1]["kernel_or_bytes"] == "4096"
    assert rows[0]["start_us"] == "0.000"
    assert rows[1]["start_us"] == "0.008"
    summary = json.loads((tmp_path / "trace_phases.json").read_text(encoding="utf-8"))[
        "phases"
    ]
    prefill = summary["prefill"]
    assert prefill["gpu_active_ns"] == 76
    assert prefill["idle_in_marked_windows_ns"] == 110
    assert prefill["hip_copies"]["MEMORY_COPY_HOST_TO_DEVICE"]["bytes"] == 8192
    assert prefill["op_coverage_pct"] == 100
    assert summary["unassigned"]["activities_without_api"] == 2
    validation = json.loads(
        (tmp_path / "trace_validation.json").read_text(encoding="utf-8")
    )
    assert validation["ops_with_api"] == 4
    assert validation["ops_without_api"] == 2
    assert validation["dropped"] is None


def test_missing_markers_and_api_are_visible(tmp_path):
    (tmp_path / "metadata.json").write_text('{"tracer":"rocprofv3"}', encoding="utf-8")
    capture(tmp_path, 100, "one", 100)
    path = tmp_path / "raw" / "100_results.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    buffers = doc["rocprofiler-sdk-tool"][0]["buffer_records"]
    buffers["hip_api"] = []
    buffers["marker_api"] = []
    del buffers["memory_copy"][0]["bytes"]
    path.write_text(json.dumps(doc), encoding="utf-8")

    tr = trace.load(tmp_path)
    trace.attribute(tr)
    validation = trace.validate(tr)
    assert validation["ranges"] == 0
    assert validation["ops_without_api"] == 3
    assert validation["missing_copy_sizes"] == 1
    assert not tr.marks


def test_headroom_reconciles_asynchronous_and_unmatched_dispatches(tmp_path):
    (tmp_path / "metadata.json").write_text('{"tracer":"rocprofv3"}', encoding="utf-8")
    capture(tmp_path, 100, "projection", 0)
    ledger = linux_headroom.inventory(trace.load(tmp_path))
    assert ledger["raw_dispatches"] == 2
    assert ledger["raw_kernel_ns"] == 35
    assert ledger["unmatched_dispatches"] == ledger["unclassified_dispatches"] == 1
    # The dispatch executes after its operator range closes. It is attributed by
    # its host launch, while the uncorrelated dispatch stays visible.
    (row,) = [row for row in ledger["groups"] if row["classified"]]
    assert row["op_shape"] == "hip_ep.op.projection"
    assert row["phase"] == "prefill"
    assert row["phase_share_pct"] == 100
    assert row["sum_ns"] == 30

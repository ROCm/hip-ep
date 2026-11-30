#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Independently verify the portable Llama packet without importing GPU code."""

import json
import math
import statistics
from common import ROOT, sha


def main():
    packet = ROOT / "docs/reproducibility/llama-eight-hip-ep"
    manifest = json.loads((packet / "manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        assert sha(packet / name) == expected, name
    performance = json.loads((packet / "performance.json").read_text())
    measured = warmups = 0
    for n, summary in performance["shapes"].items():
        folder = packet / "raw" / n
        rows = [
            json.loads(line)
            for line in (folder / "requests.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 8
        measured += sum(r["kind"] == "measured" for r in rows)
        warmups += sum(r["kind"] == "warmup" for r in rows)
        assert all(
            r["power"]["ac_line_status"] == 1
            and r["capacity"] == int(n) + 64
            and r["decode_tokens"] == 64
            for r in rows
        )
        for variant in ["Original", "Eight"]:
            group = [
                r for r in rows if r["variant"] == variant and r["kind"] == "measured"
            ]
            assert {r["pair"] for r in group} == {0, 1, 2} and len(group) == 3
            assert (
                len({r["output_sha256"] for r in rows if r["variant"] == variant}) == 1
            )
            for phase, tokens in [("prefill", int(n)), ("decode", 64)]:
                median = statistics.median(r[phase + "_seconds"] for r in group)
                assert median > 0 and math.isfinite(median)
                assert summary[variant][phase + "_seconds_median"] == median
                assert math.isclose(
                    summary[variant][phase + "_tps"], tokens / median, rel_tol=1e-12
                )
        assert next(
            r["output_sha256"] for r in rows if r["variant"] == "Original"
        ) != next(r["output_sha256"] for r in rows if r["variant"] == "Eight")
        for phase in ["prefill", "decode"]:
            assert math.isclose(
                summary["speedup"][phase],
                summary["Eight"][phase + "_tps"] / summary["Original"][phase + "_tps"],
                rel_tol=1e-12,
            )
        runtime = json.loads((folder / "runtime.json").read_text())
        assert runtime["state"] == "complete" and runtime["frozen_selectors_after"]
    assert (measured, warmups) == (24, 8)
    for name, field in [
        ("kernel-validation.json", "status"),
        ("model-validation.json", "state"),
        ("guard-validation.json", "state"),
        ("frozen-postrun-audit.json", "state"),
    ]:
        assert json.loads((packet / "raw" / name).read_text())[field] == "passed"
    estimate = json.loads((packet / "longbench-runtime-estimate.json").read_text())
    assert (
        estimate["state"] == "estimate_only_quality_not_started"
        and estimate["cases"] == 30
    )
    assert len({r["id"] for r in estimate["reasoning_prompts"]}) == 30
    assert (
        estimate["max_reasoning_reserved_tokens"] <= 65536
        and not performance["accuracy_measured"]
    )
    print(
        f"Packet verified: {measured} measured requests, {warmups} warmups, four shapes, all file hashes and phase aggregates"
    )


if __name__ == "__main__":
    main()

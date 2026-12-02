#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""An outlier stays in the three-request aggregate; missing trials fail closed."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest


def report_module():
    folder = Path(__file__).resolve().parents[2] / "scripts/qwen_oga_qsa"

    def read(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result

    protocol = read("matrix_test_protocol", folder / "protocol.py")
    previous = sys.modules.get("protocol")
    try:
        sys.modules["protocol"] = protocol
        return read("matrix_test_report", folder / "matrix_report.py")
    finally:
        if previous is None:
            sys.modules.pop("protocol", None)
        else:
            sys.modules["protocol"] = previous


def fixture(work, module):
    (work / "build-proof.json").write_text("{}\n")
    profiles = {key: dict(work=str(work / key)) for key in module.PROFILES}
    for profile, variants in [
        ("qwen-eight", ["Original", "Eight"]),
        ("qwen-four", ["Four"]),
        ("llama-eight", ["Original", "Eight"]),
    ]:
        for length in [16384, 32768, 65408]:
            for variant in variants:
                for trial, seconds in enumerate([100, 1, 20]):
                    row = dict(
                        label=f"trial-{trial}",
                        trial=trial,
                        prompt_tokens=length,
                        generated_tokens=128,
                        decode_model_forwards=127,
                        prompt_token_ids_sha256=f"tokens-{length}",
                        prefill_seconds=seconds,
                        ttft_seconds=seconds + 1,
                        ttft_inference_phases_seconds=seconds + 0.5,
                        decode_seconds=seconds,
                        decode_tokens_per_second=127 / seconds,
                        peak_tracked_bytes=10,
                        phase_peak_tracked_bytes=8,
                        generator_setup_peak_bytes=5,
                    )
                    rows = (
                        [dict(row, label="warmup", prefill_seconds=0.001), row]
                        if trial == 0
                        else [row]
                    )
                    path = (
                        work
                        / profile
                        / "performance"
                        / str(length)
                        / f"{trial}-{variant}"
                        / "receipt.json"
                    )
                    path.parent.mkdir(parents=True)
                    path.write_text(
                        json.dumps(
                            dict(
                                state="complete",
                                variant=variant,
                                kind="perf",
                                identity=dict(
                                    build_sha256=module.sha(work / "build-proof.json"),
                                    graph_sha256=variant,
                                ),
                                rows=rows,
                            )
                        )
                    )
    return dict(profiles=profiles)


def test_medians_use_all_three_requests_and_exclude_warmup(tmp_path):
    module = report_module()
    settings = fixture(tmp_path, module)
    packet = module.performance(tmp_path, settings)
    assert len(packet["raw_rows"]) == 60
    assert len(packet["summaries"]) == 15
    for row in packet["summaries"]:
        assert row["prefill_seconds"] == 20
        assert row["decode_tokens_per_second"] == 127 / 20
        assert row["measured_requests"] == 3 and row["warmups"] == 1
    assert len(packet["comparisons"]) == 9


def test_a_missing_measured_request_cannot_be_reported(tmp_path):
    module = report_module()
    settings = fixture(tmp_path, module)
    path = tmp_path / "qwen-eight/performance/16384/1-Original/receipt.json"
    row = json.loads(path.read_text())
    row["rows"] = []
    path.write_text(json.dumps(row))
    with pytest.raises(AssertionError):
        module.performance(tmp_path, settings)

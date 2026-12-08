#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Run models with the rocMLIR path on and read back what the fusion did.

Shared by the tests that need to know which kernels the rocMLIR fusion formed
(``test_rocmlir_attention_fusion.py``, ``test_multi_head_attention.py``): the
availability check for a build with ``ENABLE_ROCMLIRTRITON``, and a session
that reads the fusion report and the pre-fusion dump of each run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON; a build
# without it ignores HIPDNN_EP_ROCMLIR and would pass on the HIP kernels.
ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"


def dll_contains(path: Path, needle: bytes) -> bool:
    if not path.is_file():
        return False
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return False
            if needle in overlap + chunk:
                return True
            overlap = chunk[1 - len(needle) :]


def rocmlir_build_available(dll: str | None) -> bool:
    """Whether the EP at ``dll`` was built with the rocMLIR compiler."""
    return bool(dll) and dll_contains(Path(dll), ROCMLIR_BUILD_MARKER)


class RocMlirSession:
    """Runs models with the rocMLIR path on and reads back its fusion."""

    def __init__(self, model_runner, monkeypatch, root: Path):
        self._runner = model_runner
        self._monkeypatch = monkeypatch
        self._root = root
        self._runs = 0
        self.records: list[dict] = []
        self.accel_types: list[str] = []

    def _prepare(self) -> tuple[Path, Path]:
        """Point the EP at a fresh fusion report and pre-fusion dump."""
        self._runs += 1
        report = self._root / f"report{self._runs}.jsonl"
        dump = self._root / f"pre-fusion{self._runs}"
        self._monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
        self._monkeypatch.setenv("HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP", str(dump))
        return report, dump

    def _collect(self, report: Path, dump: Path) -> None:
        if not report.is_file():
            pytest.fail("the rocMLIR fusion wrote no report, so it did not run")
        self.records = [
            json.loads(line) for line in report.read_text().splitlines() if line
        ]
        header = next(iter(sorted(dump.glob("*.mlir"))), None)
        if header is None:
            pytest.fail("the rocMLIR fusion wrote no pre-fusion dump")
        self.accel_types = []
        first = header.read_text(errors="replace").splitlines()[0]
        for field in first.split():
            if field.startswith("gemm-gemm-accel-types="):
                self.accel_types = [t for t in field.split("=", 1)[1].split(",") if t]

    def run(self, model, feeds):
        """Run ``model`` on the EP only; return its outputs."""
        report, dump = self._prepare()
        path = self._runner._next_subdir() / "model.onnx"
        path.write_bytes(model.SerializeToString())
        outputs = self._runner.backend.run(str(path), feeds)
        self._collect(report, dump)
        return outputs

    def run_sample(self, model, feeds):
        """Run ``model`` on the EP and the reference; return (actual, expected)."""
        report, dump = self._prepare()
        result = self._runner.run_sample(model, feeds)
        self._collect(report, dump)
        return result

    def host_op_count(self, op: str) -> int:
        """How many ``op`` the host functions still hold after the fusion."""
        return sum(
            r.get("ops", {}).get(op, 0) for r in self.records if r.get("kind") == "host"
        )

    def kernel_count(self) -> int:
        """How many rocMLIR kernels the fusion dispatched."""
        return sum(1 for r in self.records if r.get("kind") == "kernel")

    def softmax_counts(self) -> tuple[int, int]:
        """(merged kernels holding a softmax, softmaxes left on the host)."""
        merged = sum(
            1
            for r in self.records
            if r.get("kind") == "kernel" and "hip.miopen.softmax" in r.get("ops", {})
        )
        return merged, self.host_op_count("hip.miopen.softmax")

    def expect(self, merged: int, host: int):
        actual = self.softmax_counts()
        assert actual == (merged, host), (
            f"expected {merged} merged attention kernel(s) and {host} host "
            f"softmax(es), the fusion report shows {actual}"
        )

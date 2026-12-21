#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Read back which kernels the rocMLIR fusion formed for a model.

A numeric comparison alone does not show where an operation ran: with the
rocMLIR path on, an operation is either outlined into a rocMLIR kernel or left
to its HIP runtime kernel, and both give the same numbers. The EP appends one
JSON record per kernel and per host function to the file named by
``HIPDNN_EP_ROCMLIR_FUSION_REPORT``, plus a ``fallback`` record for each kernel
that rocMLIR failed to compile. :class:`RocMlirFusion` points the EP at a
fresh report and parses it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON; a build
# without it ignores HIPDNN_EP_ROCMLIR.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"
_OFF_VALUES = {"", "0", "false", "off", "no"}


def _value_is_on(value: str) -> bool:
    """``hip_value_is_on`` of include/hip/debug_log.h: the value as given,
    compared without case; nothing is trimmed, so ``" off"`` is on."""
    return value.lower() not in _OFF_VALUES


def _file_contains(path: Path, needle: bytes) -> bool:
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


def rocmlir_path_active(ep_dll: str | None, ep_options: list[str]) -> bool:
    """Whether the EP compiles this session's models on the rocMLIR path.

    The ``rocmlir`` provider option wins over ``HIPDNN_EP_ROCMLIR``, and a
    build without the rocMLIR compiler ignores both. The option is read as
    the session gets it: ``_parse_ep_options`` (ort_ep_backend.py) trims the
    key and passes the value on unchanged, and the EP reads that value with
    ``hip_value_is_on``.
    """
    value = os.environ.get("HIPDNN_EP_ROCMLIR", "")
    for option in ep_options:
        key, separator, option_value = option.partition("=")
        if separator and key.strip() == "rocmlir":
            value = option_value
    if not _value_is_on(value):
        return False
    return bool(ep_dll) and _file_contains(Path(ep_dll), _ROCMLIR_BUILD_MARKER)


@dataclass
class FusionCompile:
    """The fusion records of one compile of ``main_graph``."""

    host_ops: dict[str, int]
    kernels: list[dict] = field(default_factory=list)
    fallbacks: list[dict] = field(default_factory=list)
    # One record for each attention a rocMLIR kernel can take: its sizes, the
    # decision ("taken" or "declined") and the reason.
    attentions: list[dict] = field(default_factory=list)

    def kernels_anchored_on(self, op: str) -> list[dict]:
        """The kernels whose anchor is ``op`` and that kept their binary."""
        fell_back = {record["name"] for record in self.fallbacks}
        return [
            kernel
            for kernel in self.kernels
            if kernel.get("anchor") == op and kernel["name"] not in fell_back
        ]


class RocMlirFusion:
    """Points the EP at a fresh fusion report and reads it back.

    ``active`` is False when the session does not use the rocMLIR path; the
    EP then writes no report and :meth:`compiles` returns an empty list.
    """

    def __init__(self, active: bool, monkeypatch, root: Path):
        self.active = active
        self._monkeypatch = monkeypatch
        self._root = root
        self._runs = 0
        self._report: Path | None = None

    def start(self) -> None:
        """Call before each model run: its compiles go to a new report."""
        self._runs += 1
        self._report = self._root / f"fusion-report-{self._runs}.jsonl"
        self._monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(self._report))

    def force_attention(self) -> None:
        """Take every attention in pieces that a rocMLIR kernel can take, also
        where the kernel does not pay on this device. For tests of the kernel
        itself. A MultiHeadAttention the kernel supports is taken without it."""
        self._monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", "1")

    def default_attention_choice(self) -> None:
        """Leave the choice of the attention kernels to the fusion."""
        self._monkeypatch.delenv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", raising=False)
        self._monkeypatch.delenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", raising=False)

    def compiles(self) -> list[FusionCompile]:
        """The compiles since :meth:`start`; fails when there is none."""
        if not self.active:
            return []
        if self._report is None or not self._report.is_file():
            pytest.fail("the rocMLIR fusion wrote no report, so it did not run")
        compiles: list[FusionCompile] = []
        # The fusion chooses the attention kernels first, so the decision
        # records of a compile come before its main_graph record.
        attentions: list[dict] = []
        for line in self._report.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            kind = record.get("kind")
            if kind == "host" and record.get("name") == "main_graph":
                compiles.append(
                    FusionCompile(host_ops=record.get("ops", {}), attentions=attentions)
                )
                attentions = []
            elif kind == "attention":
                attentions.append(record)
            elif kind == "kernel" and compiles:
                compiles[-1].kernels.append(record)
            elif kind == "fallback" and compiles:
                compiles[-1].fallbacks.append(record)
        if not compiles:
            pytest.fail("the rocMLIR fusion report holds no main_graph record")
        return compiles

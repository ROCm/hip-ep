#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Prove that an installed pytorch-ep-hip runs a convolution in hip-ep."""

import importlib.util
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest
import torch


def _skip_reason():
    if torch.version.hip is None or not torch.cuda.is_available():
        return "requires ROCm PyTorch and an AMD GPU"
    if importlib.util.find_spec("torch_mlir") is None:
        return "requires torch-mlir"
    try:
        # backend="hipep" resolves through the installed wheel's entry point.
        distribution("pytorch-ep-hip")
    except PackageNotFoundError:
        return "requires the installed pytorch-ep-hip wheel"
    return None


@pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))
def test_rocm_conv2d_dispatches_in_hip_ep():
    example = Path(__file__).resolve().parents[3] / "python/examples/pytorch_conv2d.py"
    result = subprocess.run(
        [sys.executable, str(example)],
        env={**os.environ, "HIPDNN_EP_DEBUG": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Convolution matched eager PyTorch" in result.stdout
    # The native wrapper's diagnostic proves hip-ep ran the convolution.
    assert "[REAL] wrap_conv: completed successfully" in result.stderr

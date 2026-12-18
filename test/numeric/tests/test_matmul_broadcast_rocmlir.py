#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""MatMul of an unbatched A by a batched B, with rocMLIR forced on.

tosa.matmul does not broadcast its batch dimension, so the hip-to-tosa
conversion folds B's batch into N around a single matmul with A. The fusion
report must show the MatMul as a rocMLIR kernel and none left on the host,
since a conversion failure would otherwise drop it to the HIP path. The
reference is ONNX Runtime's CPU EP.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}


def _dll_contains(path: Path, needle: bytes) -> bool:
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


def _require_rocmlir_build(request) -> None:
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
        pytest.skip("EP was built without ENABLE_ROCMLIRTRITON")


def _assert_matmul_in_kernel(report: Path) -> None:
    if not report.is_file():
        pytest.fail("HIPDNN_EP_ROCMLIR_FUSION_REPORT was not written")
    entries = [json.loads(line) for line in report.read_text().splitlines() if line]
    kernels = [e for e in entries if e.get("kind") == "kernel"]
    if not any(e.get("anchor") == "hip.matmul" for e in kernels):
        pytest.fail(f"no rocMLIR kernel is anchored on the MatMul: {entries}")
    for entry in entries:
        if entry.get("kind") == "fallback":
            pytest.fail(f"a kernel fell back to the HIP path: {entry}")
        if entry.get("kind") == "host" and entry.get("ops", {}).get("hip.matmul"):
            pytest.fail(f"a MatMul stayed on the host: {entry}")


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize(
    "a_shape,b_shape,a_constant",
    [
        # A rank-2 A against a rank-4 B with N = 1.
        ([64, 64], [6, 5, 64, 1], True),
        # An A whose batch dims are all 1.
        ([1, 1, 16, 32], [3, 4, 32, 8], True),
        # A as a graph input rather than a constant.
        ([24, 16], [5, 16, 12], False),
    ],
    ids=["rank2_a", "unit_batch_a", "runtime_a"],
)
def test_matmul_unbatched_a_rocmlir(
    model_runner, monkeypatch, request, a_shape, b_shape, a_constant, dtype
):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    rng = np.random.default_rng(5)
    onnx_type = _ONNX_TYPE[dtype]
    a = rng.uniform(-0.5, 0.5, a_shape).astype(dtype)
    b = rng.uniform(-0.5, 0.5, b_shape).astype(dtype)
    y_shape = list(np.broadcast_shapes(a_shape[:-2], b_shape[:-2]))
    y_shape += [a_shape[-2], b_shape[-1]]
    inputs = [helper.make_tensor_value_info("B", onnx_type, b_shape)]
    initializers = []
    feeds = [b]
    if a_constant:
        initializers.append(numpy_helper.from_array(a, "A"))
    else:
        inputs.insert(0, helper.make_tensor_value_info("A", onnx_type, a_shape))
        feeds.insert(0, a)
    model = make_model_from_nodes(
        [helper.make_node("MatMul", ["A", "B"], ["Y"])],
        inputs,
        [helper.make_tensor_value_info("Y", onnx_type, y_shape)],
        initializers=initializers,
    )
    with tempfile.TemporaryDirectory(prefix="matmul-broadcast-rocmlir-") as tmp:
        report = Path(tmp) / "fusion.jsonl"
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
        actual, expected = model_runner.run_sample(model, feeds)
        _assert_matmul_in_kernel(report)
    tol = 2e-2 if dtype == np.float16 else 1e-4
    compare_outputs(actual, expected, atol=tol, rtol=tol)

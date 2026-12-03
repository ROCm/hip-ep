#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Relu after a norm, with rocMLIR forced on.

Relu converts to hip.max(norm, +0). As a HIP kernel that gives +0 for a NaN
norm, which is also what the ReLU fused into hip.group_norm gives. A hip.max
that the rocMLIR fusion outlines into a kernel returns the NaN instead. The
Relu therefore folds into the norm only after the fusion, and only when it is
still a HIP op.

Each graph runs as it is and with the norm as a second graph output, which
keeps the norm and the Relu separate ops. Both must return the same values,
the NaN positions included: folding must not change what the graph returns.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and would only test the library path.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}
_TOLERANCE = {np.float16: 4e-3, np.float32: 1e-4}
_SHAPE = [2, 8, 16, 16]
_GROUPS = 4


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
        pytest.skip(
            "EP was built without ENABLE_ROCMLIRTRITON; "
            "HIPDNN_EP_ROCMLIR would not outline the Relu"
        )


def _model(consumer, dtype, norm_is_output):
    """GroupNormalization -> Relu, then nothing ("relu"), Add(a, R)
    ("relu_add") or a 3x3 Conv ("relu_conv")."""
    tp = _ONNX_TYPE[dtype]
    rng = np.random.default_rng(11)
    channels = _SHAPE[1]
    inits = [
        numpy_helper.from_array(rng.uniform(0.5, 1.5, [channels]).astype(dtype), "s"),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, [channels]).astype(dtype), "b"),
    ]
    inputs = [helper.make_tensor_value_info("X", tp, _SHAPE)]
    relu_out = "Y" if consumer == "relu" else "a"
    nodes = [
        helper.make_node(
            "GroupNormalization",
            ["X", "s", "b"],
            ["n"],
            num_groups=_GROUPS,
            epsilon=1e-5,
        ),
        helper.make_node("Relu", ["n"], [relu_out]),
    ]
    if consumer == "relu_add":
        inputs.append(helper.make_tensor_value_info("R", tp, _SHAPE))
        nodes.append(helper.make_node("Add", ["a", "R"], ["Y"]))
    elif consumer == "relu_conv":
        weight = rng.uniform(-0.1, 0.1, [channels, channels, 3, 3]).astype(dtype)
        inits.append(numpy_helper.from_array(weight, "w"))
        nodes.append(helper.make_node("Conv", ["a", "w"], ["Y"], pads=[1, 1, 1, 1]))
    outputs = [helper.make_tensor_value_info("Y", tp, _SHAPE)]
    if norm_is_output:
        outputs.append(helper.make_tensor_value_info("n", tp, _SHAPE))
    return make_model_from_nodes(nodes, inputs, outputs, initializers=inits, opset=21)


def _run(model_runner, monkeypatch, model, inputs, name):
    """Returns (Y, the IR of the compile). The tail dump starts after the
    rocMLIR fusion; a kernel's name lists its ops."""
    with tempfile.TemporaryDirectory(prefix="norm-relu-rocmlir-") as work:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(work) / "ir.mlir"))
        path = Path(work) / f"{name}.onnx"
        onnx.save(model, str(path))
        y = model_runner.backend.run(str(path), inputs)[0]
        dumps = sorted(Path(work).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    return y, ir


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize("consumer", ["relu_add", "relu_conv", "relu"])
def test_relu_after_norm_rocmlir(model_runner, monkeypatch, request, consumer, dtype):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    # The perfConfig a kernel is tuned to does not change its values.
    monkeypatch.setenv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1")

    rng = np.random.default_rng(1593)
    x = rng.uniform(-1, 1, _SHAPE).astype(dtype)
    # The norm of the group that holds a NaN is all NaN.
    x[0, 2, 3, 5] = np.nan
    inputs = [x]
    if consumer == "relu_add":
        inputs.append(rng.uniform(-1, 1, _SHAPE).astype(dtype))

    folded, folded_ir = _run(
        model_runner, monkeypatch, _model(consumer, dtype, False), inputs, "folded"
    )
    separate, _ = _run(
        model_runner, monkeypatch, _model(consumer, dtype, True), inputs, "separate"
    )

    relu_in_kernel = re.search(r"@mlir_[a-z0-9_]*max", folded_ir) is not None
    relu_in_norm = "activation = 2" in folded_ir
    if consumer == "relu":
        # One pointwise op saves no launch: the Relu stays a HIP op and folds.
        assert relu_in_norm and not relu_in_kernel
    else:
        assert relu_in_kernel, "the rocMLIR fusion did not outline the Relu"
        assert not relu_in_norm, "the norm took over a Relu that rocMLIR runs"
        assert np.isnan(separate).any(), "the NaN must reach the output"

    assert np.array_equal(np.isnan(folded), np.isnan(separate))
    tol = _TOLERANCE[dtype]
    np.testing.assert_allclose(folded, separate, rtol=tol, atol=tol, equal_nan=True)

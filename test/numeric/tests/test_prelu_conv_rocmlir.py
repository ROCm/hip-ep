#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Conv followed by a per-channel PRelu, with rocMLIR forced on.

hip.prelu lowers inside a rocMLIR kernel, so the fusion takes it into the
epilogue of the convolution with the slope as a kernel argument, and no
prelu kernel runs. A convolution deep enough to use split-K keeps the PRelu
out of its epilogue (keepsPReluOutOfEpilogue); that case is checked for its
values only. The slopes take both signs and magnitudes above one, so the
result differs from any LeakyRelu. The reference is ONNX Runtime's CPU EP.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and runs the prelu kernel.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}


def _make_model(dtype, channels, slope_shape, residual):
    """Conv(X) -> PRelu(slope), or Conv(X) + X -> PRelu(slope), then a 1x1
    Conv that reads the result."""
    rng = np.random.default_rng(45)
    onnx_type = _ONNX_TYPE[dtype]
    cin = channels if residual else 8
    inits = [
        numpy_helper.from_array(
            rng.uniform(-0.2, 0.2, [channels, cin, 3, 3]).astype(dtype), name="W"
        ),
        numpy_helper.from_array(
            rng.uniform(-1.5, 1.5, slope_shape).astype(dtype), name="slope"
        ),
        numpy_helper.from_array(
            rng.uniform(-0.3, 0.3, [4, channels, 1, 1]).astype(dtype), name="W2"
        ),
    ]
    nodes = [helper.make_node("Conv", ["X", "W"], ["c"], pads=[1, 1, 1, 1])]
    data = "c"
    if residual:
        nodes.append(helper.make_node("Add", ["c", "X"], ["s"]))
        data = "s"
    nodes += [
        helper.make_node("PRelu", [data, "slope"], ["p"]),
        helper.make_node("Conv", ["p", "W2"], ["Y"]),
    ]
    x_info = helper.make_tensor_value_info("X", onnx_type, [1, cin, 12, 12])
    y_info = helper.make_tensor_value_info("Y", onnx_type, [1, 4, 12, 12])
    return make_model_from_nodes(nodes, [x_info], [y_info], initializers=inits), cin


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
            "HIPDNN_EP_ROCMLIR would not fuse the PRelu"
        )


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize(
    "channels,slope_shape,residual,fused",
    [
        # The ONNX form of a per-channel slope; 16 f32 values are inline.
        (16, [16, 1, 1], False, True),
        # 64 channels: the slope is above the importer's inline threshold
        # and reaches the kernel as a buffer.
        (64, [64, 1, 1], False, True),
        # Written at the rank of the data.
        (32, [1, 32, 1, 1], False, True),
        # After a residual Add, as in a ResNet block with PRelu.
        (16, [16, 1, 1], True, True),
        # 64 input channels and a 3x3 window: 576 products per output, a
        # convolution that can use split-K. The PRelu stays out of it.
        (64, [64, 1, 1], True, False),
    ],
    ids=["c16", "c64", "rank4_slope", "residual", "deep_conv"],
)
def test_prelu_in_conv_kernel(
    model_runner, monkeypatch, request, dtype, channels, slope_shape, residual, fused
):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="prelu-conv-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model, cin = _make_model(dtype, channels, slope_shape, residual)
        x = np.random.default_rng(46).uniform(-1, 1, [1, cin, 12, 12]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(
            path.read_text(encoding="utf-8", errors="replace") for path in dumps
        )
    # The tail dump starts after the rocMLIR fusion and holds each kernel as
    # a named binary. A fused PRelu is in the name of the convolution's
    # kernel, and no prelu op is left.
    in_epilogue = re.search(r"@mlir_conv_(add_)?prelu_\d+", ir) is not None
    # A 3x3 fp16 convolution that the Winograd rewrite takes is no rocMLIR
    # kernel and has no epilogue; the PRelu then goes into the kernel of the
    # convolution that reads it.
    winograd = "hip.winograd_conv" in ir
    if winograd and fused:
        in_epilogue = re.search(r"@mlir_(add_)?prelu_conv_\d+", ir) is not None
    if fused and not in_epilogue:
        pytest.fail("no conv kernel took the PRelu")
    if fused and ("hip.prelu" in ir or "hip_prelu" in ir):
        pytest.fail("compiled IR still contains a prelu op")
    if not fused and in_epilogue:
        pytest.fail("a convolution that can use split-K took the PRelu")
    assert np.isfinite(actual[0]).all()
    tol = 3e-2 if dtype == np.float16 else 1e-4
    compare_outputs(actual, expected, atol=tol, rtol=tol)

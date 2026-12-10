#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""3x3 convolutions on AMDMLSS Winograd kernels (HIPDNN_EP_WINOGRAD=1).

hip-convert-conv-to-winograd replaces each eligible hip.conv with
hip.winograd_conv, which launches the code object AMDMLSS selected. The
reference is ONNX Runtime's CPU EP. The IR dump proves that the Winograd
launch ran, rather than the HIP convolution kernel or a CPU fallback.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes
from onnx import TensorProto, helper

# The EP imports AMDMLSS's C API only when it is built with
# HIPDNN_EP_ENABLE_AMDMLSS; otherwise HIPDNN_EP_WINOGRAD fails the compile.
_AMDMLSS_BUILD_MARKER = b"mlssGetBinaries"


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


def _require_amdmlss_build(request) -> None:
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _AMDMLSS_BUILD_MARKER):
        pytest.skip("EP was built without HIPDNN_EP_ENABLE_AMDMLSS")


def _make_conv_model(
    in_shape: list[int], out_channels: int, bias: bool, relu: bool, dtype, seed: int
):
    rng = np.random.default_rng(seed)
    elem = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    # Small weights keep the f16 sums of 576 products well inside range.
    w = rng.uniform(-0.1, 0.1, [out_channels, in_shape[1], 3, 3]).astype(dtype)
    initializers = [helper.make_tensor("W", elem, w.shape, w.ravel())]
    inputs = ["X", "W"]
    if bias:
        b = rng.uniform(-0.5, 0.5, [out_channels]).astype(dtype)
        initializers.append(helper.make_tensor("B", elem, b.shape, b.ravel()))
        inputs.append("B")
    conv_out = "C" if relu else "Y"
    nodes = [
        helper.make_node(
            "Conv",
            inputs,
            [conv_out],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            strides=[1, 1],
        )
    ]
    if relu:
        nodes.append(helper.make_node("Relu", ["C"], ["Y"]))
    out_shape = [in_shape[0], out_channels, *in_shape[2:]]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", elem, in_shape)],
        [helper.make_tensor_value_info("Y", elem, out_shape)],
        initializers=initializers,
        opset=13,
    )


def _assert_winograd_launched(dump_dir: Path) -> None:
    ir = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(dump_dir.glob("*.mlir"))
    )
    if not ir:
        pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
    if "hip.winograd_conv" not in ir or "wrap_launch_code_object" not in ir:
        pytest.fail("the convolution did not run on an AMDMLSS Winograd kernel")
    if "wrap_conv(" in ir:
        pytest.fail("a convolution still runs on the HIP convolution kernel")


# f32 takes the Base kernel with no scratch. f16 takes the Base kernel with
# two zeroed scratch buffers (sync counters and f32 accumulators), pooled like
# any transient; the two f16 convolutions in a row check that a reused buffer
# is zeroed again before the second launch.
@pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
@pytest.mark.parametrize(
    "in_shape,out_channels,bias,relu",
    [
        ([1, 64, 56, 56], 64, True, False),
        ([1, 64, 56, 56], 64, False, False),
        # The ReLU stays a HIP op after the Winograd launch.
        ([1, 64, 56, 56], 64, True, True),
        # Two images: the kernel strides over the batch itself.
        ([2, 64, 28, 28], 64, True, False),
    ],
    ids=["bias", "no_bias", "bias_relu", "batch2"],
)
def test_conv3x3_winograd(
    model_runner, monkeypatch, request, in_shape, out_channels, bias, relu, dtype
):
    _require_amdmlss_build(request)
    monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "1")
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    with tempfile.TemporaryDirectory(prefix="conv-winograd-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_conv_model(in_shape, out_channels, bias, relu, dtype, seed=3)
        x = np.random.default_rng(7).uniform(-1, 1, in_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        _assert_winograd_launched(Path(dump_dir))
    tolerance = 1e-2 if dtype == np.float16 else 1e-3
    compare_outputs(actual, expected, atol=tolerance, rtol=tolerance)


def _make_two_conv_model(shape: list[int], seed: int):
    rng = np.random.default_rng(seed)
    channels = shape[1]
    initializers = []
    nodes = []
    for index, (src, dst) in enumerate([("X", "C"), ("C", "Y")]):
        w = rng.uniform(-0.1, 0.1, [channels, channels, 3, 3]).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, [channels]).astype(np.float16)
        initializers += [
            helper.make_tensor(f"W{index}", TensorProto.FLOAT16, w.shape, w.ravel()),
            helper.make_tensor(f"B{index}", TensorProto.FLOAT16, b.shape, b),
        ]
        nodes.append(
            helper.make_node(
                "Conv",
                [src, f"W{index}", f"B{index}"],
                [dst],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
                strides=[1, 1],
            )
        )
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT16, shape)],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, shape)],
        initializers=initializers,
        opset=13,
    )


def test_conv3x3_winograd_f16_chain(model_runner, monkeypatch, request):
    _require_amdmlss_build(request)
    monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "1")
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    shape = [1, 64, 56, 56]
    with tempfile.TemporaryDirectory(prefix="conv-winograd-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_two_conv_model(shape, seed=5)
        x = np.random.default_rng(9).uniform(-1, 1, shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        _assert_winograd_launched(Path(dump_dir))
    compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)

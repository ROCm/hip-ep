#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Relu in front of a QuantizeLinear.

When the quantize's zero point is the lowest code of its storage type, the
quantize clamps negative inputs to that code itself, so hip-fusion-transform
lets it read the Relu's input (QdqRoundTrip.pdll), and a DequantizeLinear,
Relu, QuantizeLinear with one set of parameters goes away altogether. With any
other zero point the Relu stays. The inputs include negatives, zeros and
values past both ends of the quantized range.

Without HIPDNN_EP_ROCMLIR every output is compared with ORT CPU exactly and
the compiled IR is checked for the Relu (`hip.max`). With it the chain is one
rocMLIR kernel either way, whose quantize may round to the neighbouring code
and gives the lowest code for an input of 1e30, so there the codes may differ
by one and the far inputs are 1e6.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(25)
_SHAPE = [2, 8, 12, 12]
_ROCMLIR = os.environ.get("HIPDNN_EP_ROCMLIR", "0") not in ("", "0")
# The dump holds the module after every pass that changed it. Bufferization
# always does, and runs after hip-fusion-transform.
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {
    np.uint8: TensorProto.UINT8,
    np.int8: TensorProto.INT8,
    np.uint16: TensorProto.UINT16,
    np.int16: TensorProto.INT16,
}


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _relu_quantize(storage, scale, zero_point):
    """x (f32) -> Relu -> QuantizeLinear(scale, zero_point)."""
    nodes = [
        helper.make_node("Relu", ["x"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "s", "z"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, _SHAPE)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], _SHAPE)],
        initializers=[
            _scalar("s", scale, np.float32),
            _scalar("z", zero_point, storage),
        ],
        opset=21,
    )


def _dq_relu_quantize(storage, in_params, out_params):
    """x -> DequantizeLinear(in_params) -> Relu -> QuantizeLinear(out_params),
    each (scale, zero point)."""
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node("Relu", ["f"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], _SHAPE)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], _SHAPE)],
        initializers=[
            _scalar("s0", in_params[0], np.float32),
            _scalar("z0", in_params[1], storage),
            _scalar("s1", out_params[0], np.float32),
            _scalar("z1", out_params[1], storage),
        ],
        opset=21,
    )


def _floats(scale, levels):
    """Values from below zero to past the top of a `levels`-code range,
    with exact zeros and a few values far outside it."""
    x = _RNG.uniform(-0.6 * levels * scale, 1.2 * levels * scale, _SHAPE)
    x = x.astype(np.float32)
    flat = x.reshape(-1)
    far = 1e6 if _ROCMLIR else 1e30
    flat[:8] = [0.0, -0.0, -1e-6, 1e-6, -far, far, -scale / 2, scale / 2]
    return x


def _codes(storage):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=_SHAPE, dtype=np.int64)
    flat = x.reshape(-1)
    flat[:2] = [info.min, info.max]
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the compiled IR when the default flow compiled it."""
    with tempfile.TemporaryDirectory(prefix="qdq-relu-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, inputs)
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    if _ROCMLIR:
        return actual, expected, None
    start = ir.find(_COMPILED_DUMP)
    if start < 0:
        pytest.fail("no IR dump after bufferization")
    end = ir.find(_DUMP_HEADER, start + len(_COMPILED_DUMP))
    return actual, expected, ir[start : end if end >= 0 else len(ir)]


def _assert_codes(actual, expected):
    if not _ROCMLIR:
        np.testing.assert_array_equal(actual, expected)
        return
    diff = np.abs(actual.astype(np.int64) - expected.astype(np.int64))
    assert diff.max() <= 1, f"codes differ by {diff.max()}"


class TestReluBeforeQuantize:
    @pytest.mark.parametrize(
        "storage,scale,zero_point",
        [
            (np.uint8, 0.05, 0),
            (np.int8, 0.05, -128),
            (np.uint16, 0.001, 0),
            (np.int16, 0.001, -32768),
        ],
        ids=["u8", "i8", "u16", "i16"],
    )
    def test_relu_dropped(self, model_runner, monkeypatch, storage, scale, zero_point):
        model = _relu_quantize(storage, scale, zero_point)
        levels = np.iinfo(storage).max - np.iinfo(storage).min
        x = _floats(scale, levels)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.max" not in ir, "the Relu was not dropped"
        _assert_codes(actual[0], expected[0])

    @pytest.mark.parametrize(
        "storage,scale,zero_point",
        [(np.uint8, 0.05, 128), (np.int8, 0.05, 0), (np.uint8, 0.05, 1)],
        ids=["u8_mid", "i8_mid", "u8_one"],
    )
    def test_relu_kept(self, model_runner, monkeypatch, storage, scale, zero_point):
        """Codes below the zero point exist, and the Relu keeps negative
        inputs off them."""
        model = _relu_quantize(storage, scale, zero_point)
        x = _floats(scale, 255)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.max" in ir, "the Relu was dropped"
        _assert_codes(actual[0], expected[0])

    @pytest.mark.parametrize("storage", [np.uint8, np.uint16], ids=["u8", "u16"])
    def test_identity_chain(self, model_runner, monkeypatch, storage):
        """One set of parameters with a zero point of 0: nothing is left."""
        model = _dq_relu_quantize(storage, (0.02, 0), (0.02, 0))
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            for op in ("hip.max", "hip.quantize_linear", "hip.dequantize_linear"):
                assert op not in ir, f"{op} is left in the compiled graph"
        _assert_codes(actual[0], expected[0])
        np.testing.assert_array_equal(actual[0], x)

    @pytest.mark.parametrize(
        "storage,in_params,out_params",
        [
            (np.uint8, (0.03, 128), (0.02, 0)),
            (np.int8, (0.03, 0), (0.015, -128)),
        ],
        ids=["u8", "i8"],
    )
    def test_requantize(
        self, model_runner, monkeypatch, storage, in_params, out_params
    ):
        """Different parameters on the two ends: the dequantize and the
        quantize stay, the Relu between them goes."""
        model = _dq_relu_quantize(storage, in_params, out_params)
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.max" not in ir, "the Relu was not dropped"
            assert "hip.quantize_linear" in ir
        _assert_codes(actual[0], expected[0])

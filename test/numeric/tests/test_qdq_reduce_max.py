#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A ReduceMax or ReduceMin between a DequantizeLinear and a QuantizeLinear.

With one scale and zero point on both ends, the largest (smallest) code of a
slice is the code of its largest (smallest) value, so hip-fusion-transform
runs the reduction on the quantized tensor and drops the dequantize and the
quantize (QdqRoundTrip.pdll). The chain stays when the parameters differ. A
ReduceSum does not run on the quantized tensor either (a sum of codes is not a
code); it takes the two as its quantized I/O (test_qdq_reduce_mean.py).

Every output is compared with ORT CPU exactly: the codes of a maximum do not
depend on rounding. The compiled IR is checked for the dequantize.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(52)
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
# (scale, zero point) per storage type.
_PARAMS = {
    np.uint8: (0.125, 128),
    np.int8: (0.05, -7),
    np.uint16: (0.002, 30000),
    np.int16: (0.01, 0),
}
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _model(storage, shape, op, axes, keepdims, in_params, out_params):
    """x -> DequantizeLinear(in_params) -> `op`(axes) -> QuantizeLinear
    (out_params), each (scale, zero point)."""
    rank = len(shape)
    reduced = {a % rank for a in axes}
    out_shape = [
        1 if i in reduced else shape[i]
        for i in range(rank)
        if keepdims or i not in reduced
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node(op, ["f", "axes"], ["r"], keepdims=keepdims),
        helper.make_node("QuantizeLinear", ["r", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], out_shape)],
        initializers=[
            _scalar("s0", in_params[0], np.float32),
            _scalar("z0", in_params[1], storage),
            _scalar("s1", out_params[0], np.float32),
            _scalar("z1", out_params[1], storage),
            numpy_helper.from_array(np.array(axes, np.int64), "axes"),
        ],
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    flat = x.reshape(-1)
    flat[:2] = [info.min, info.max]
    # Slices of one code at each end of the range.
    x[0, 0] = info.min
    x[0, 1] = info.max
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-reduce-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, inputs)
        dumps = sorted(Path(dump_dir).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    start = ir.find(_COMPILED_DUMP)
    if start < 0:
        pytest.fail("no IR dump after bufferization")
    end = ir.find(_DUMP_HEADER, start + len(_COMPILED_DUMP))
    return actual, expected, ir[start : end if end >= 0 else len(ir)]


class TestReduceOnCodes:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin"])
    @pytest.mark.parametrize(
        "axes,keepdims",
        [([2, 3], 1), ([-1], 0), ([1], 1), ([1, 2, 3], 0)],
        ids=["hw", "last", "channel", "chw"],
    )
    def test_same_parameters(
        self, model_runner, monkeypatch, storage, op, axes, keepdims
    ):
        shape = [2, 6, 17, 20]
        params = _PARAMS[storage]
        model = _model(storage, shape, op, axes, keepdims, params, params)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(storage, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
        assert "hip.quantize_linear" not in ir, "the quantize is still there"

    @pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin"])
    def test_long_slices(self, model_runner, monkeypatch, op):
        """Slices longer than one thread block of the reduce kernel."""
        shape = [1, 16, 96, 96]
        params = _PARAMS[np.uint8]
        model = _model(np.uint8, shape, op, [2, 3], 1, params, params)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" not in ir


class TestNotOnCodes:
    def test_different_zero_point(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        model = _model(
            np.uint8, shape, "ReduceMax", [2, 3], 1, (0.125, 128), (0.125, 100)
        )
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" in ir, "the chain was rewritten"

    def test_reduce_sum(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        params = (0.125, 128)
        model = _model(np.uint8, shape, "ReduceSum", [-1], 1, params, params)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        # Not the reduction on codes: the sum with quantized I/O.
        assert "qdq_input_scale" in ir, "the sum ran on the codes"
        assert "hip.dequantize_linear" not in ir, "the dequantize is still there"

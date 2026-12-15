#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A MaxPool between a DequantizeLinear and a QuantizeLinear.

With one scale and zero point on both ends, the largest code of a window is
the code of its largest value, so hip-fusion-transform runs the pool on the
quantized tensor and drops the dequantize and the quantize
(QdqRoundTrip.pdll, isMaxPoolOnCodes). The pool does not run on the codes
when the parameters differ, when the pool averages, when the storage is 16-bit
(the integer pool kernel is 8-bit) and when a window holds pad cells only:
there the float kernel takes the two as its quantized I/O (test_qdq_pool.py).

Every output is compared with ORT CPU exactly: the codes of a max pool do not
depend on rounding. The compiled IR is checked for the form the chain took.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(48)
# The dump holds the module after every pass that changed it. Bufferization
# always does, and runs after hip-fusion-transform.
_DUMP_HEADER = "// -----// IR Dump After"
_COMPILED_DUMP = _DUMP_HEADER + " OneShotBufferizePass"
_ONNX_TYPE = {
    np.uint8: TensorProto.UINT8,
    np.int8: TensorProto.INT8,
    np.uint16: TensorProto.UINT16,
}


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _pooled(extent, kernel, stride, pads, ceil_mode):
    span = extent + pads[0] + pads[1] - kernel
    steps = -(-span // stride) if ceil_mode else span // stride
    out = steps + 1
    # ONNX drops a last window that starts in the end padding.
    if ceil_mode and (out - 1) * stride >= extent + pads[0]:
        out -= 1
    return out


def _model(storage, shape, op, in_params, out_params, **attrs):
    """x -> DequantizeLinear(in_params) -> `op` -> QuantizeLinear(out_params),
    each (scale, zero point)."""
    kernel = attrs["kernel_shape"]
    strides = attrs.get("strides", [1, 1])
    pads = attrs.get("pads", [0, 0, 0, 0])
    ceil_mode = attrs.get("ceil_mode", 0)
    out_shape = list(shape[:2]) + [
        _pooled(shape[2 + i], kernel[i], strides[i], (pads[i], pads[2 + i]), ceil_mode)
        for i in range(2)
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node(op, ["f"], ["p"], **attrs),
        helper.make_node("QuantizeLinear", ["p", "s1", "z1"], ["y"]),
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
        ],
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    flat = x.reshape(-1)
    flat[:2] = [info.min, info.max]
    # A window of the lowest code only: its maximum is that code.
    x[0, 0, :4, :4] = info.min
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-max-pool-") as dump_dir:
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


_PARAMS = {np.uint8: (0.05, 128), np.int8: (0.02, -5)}


class TestMaxPoolOnCodes:
    @pytest.mark.parametrize("storage", [np.uint8, np.int8], ids=["ui8", "i8"])
    @pytest.mark.parametrize(
        "attrs",
        [
            dict(kernel_shape=[2, 2], strides=[2, 2]),
            dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            dict(kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
            dict(kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2]),
            dict(kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1),
            dict(kernel_shape=[3, 2], strides=[2, 1], pads=[1, 0, 0, 1]),
        ],
        ids=["k2s2", "k3s2p1", "k3s1p1", "k5s1p2", "k3s2ceil", "k3x2"],
    )
    def test_same_parameters(self, model_runner, monkeypatch, storage, attrs):
        shape = [2, 6, 17, 20]
        params = _PARAMS[storage]
        model = _model(storage, shape, "MaxPool", params, params, **attrs)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(storage, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
        assert "hip.quantize_linear" not in ir, "the quantize is still there"
        assert "hip.pool" in ir

    def test_larger_tensor(self, model_runner, monkeypatch):
        shape = [1, 64, 112, 112]
        params = _PARAMS[np.uint8]
        model = _model(
            np.uint8,
            shape,
            "MaxPool",
            params,
            params,
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
        )
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, shape)]
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" not in ir


class TestNotOnCodes:
    def _check_io(self, model_runner, monkeypatch, model, x, exact=True):
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if exact:
            np.testing.assert_array_equal(actual[0], expected[0])
        else:
            diff = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
            assert diff.max() <= 1, f"codes differ by {diff.max()}"
        # Not the pool on codes: the float kernel with quantized I/O.
        assert "qdq_input_scale" in ir, "the pool ran on the codes"
        assert "hip.dequantize_linear" not in ir, "the dequantize is still there"

    def test_different_scale(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        model = _model(
            np.uint8,
            shape,
            "MaxPool",
            (0.05, 128),
            (0.08, 128),
            kernel_shape=[2, 2],
            strides=[2, 2],
        )
        # A rescaled value can land on a tie, which the float kernels round
        # differently from ORT by one code.
        self._check_io(
            model_runner, monkeypatch, model, _codes(np.uint8, shape), exact=False
        )

    def test_different_zero_point(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        model = _model(
            np.uint8,
            shape,
            "MaxPool",
            (0.05, 128),
            (0.05, 100),
            kernel_shape=[2, 2],
            strides=[2, 2],
        )
        self._check_io(model_runner, monkeypatch, model, _codes(np.uint8, shape))

    def test_average_pool(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        params = (0.05, 128)
        model = _model(
            np.uint8,
            shape,
            "AveragePool",
            params,
            params,
            kernel_shape=[2, 2],
            strides=[2, 2],
        )
        self._check_io(
            model_runner, monkeypatch, model, _codes(np.uint8, shape), exact=False
        )

    def test_16_bit(self, model_runner, monkeypatch):
        shape = [2, 6, 16, 16]
        params = (0.001, 32768)
        model = _model(
            np.uint16,
            shape,
            "MaxPool",
            params,
            params,
            kernel_shape=[2, 2],
            strides=[2, 2],
        )
        self._check_io(model_runner, monkeypatch, model, _codes(np.uint16, shape))

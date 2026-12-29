#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Pad between a DequantizeLinear and a QuantizeLinear.

With one scale and zero point on both ends the pad runs on the quantized
tensor: it copies its input elements, and in constant mode it fills the other
elements with the code the quantize gives the float fill value
(QdqRoundTrip.pdll, tryPadFillCode). hip-fusion-transform drops the dequantize
and the quantize. The chain stays when the parameters differ or the fill is
known only at run time.

Every output is compared with ORT CPU exactly, the fill values on a rounding
tie and past the ends of the code range included. The compiled IR is checked
for the dequantize.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(49)
_SHAPE = [2, 5, 9, 11]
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


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _model(
    storage,
    pads,
    in_params,
    out_params,
    mode="constant",
    fill=None,
    runtime_pads=False,
    runtime_fill=False,
):
    """x -> DequantizeLinear(in_params) -> Pad -> QuantizeLinear(out_params),
    each (scale, zero point). `pads` covers every axis. `fill` None leaves the
    fill input out."""
    rank = len(_SHAPE)
    out_shape = [_SHAPE[i] + pads[i] + pads[rank + i] for i in range(rank)]
    pad_inputs = ["f", "pads"]
    inits = [
        _scalar("s0", in_params[0], np.float32),
        _scalar("z0", in_params[1], storage),
        _scalar("s1", out_params[0], np.float32),
        _scalar("z1", out_params[1], storage),
    ]
    inputs = [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], _SHAPE)]
    if runtime_pads:
        inputs.append(
            helper.make_tensor_value_info("pads", TensorProto.INT64, [2 * rank])
        )
    else:
        inits.append(numpy_helper.from_array(np.array(pads, np.int64), "pads"))
    if runtime_fill:
        pad_inputs.append("fill")
        inputs.append(helper.make_tensor_value_info("fill", TensorProto.FLOAT, []))
    elif fill is not None:
        pad_inputs.append("fill")
        inits.append(_scalar("fill", fill, np.float32))
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node("Pad", pad_inputs, ["p"], mode=mode),
        helper.make_node("QuantizeLinear", ["p", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], out_shape)],
        initializers=inits,
        opset=21,
    )


def _codes(storage):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=_SHAPE, dtype=np.int64)
    flat = x.reshape(-1)
    flat[:2] = [info.min, info.max]
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-pad-") as dump_dir:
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


_PADS = [0, 0, 1, 2, 0, 0, 3, 1]
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]


def _assert_on_codes(actual, expected, ir):
    np.testing.assert_array_equal(actual[0], expected[0])
    assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
    assert "hip.quantize_linear" not in ir, "the quantize is still there"
    assert "hip.pad" in ir


class TestPadOnCodes:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize(
        "steps",
        # The fill in steps of the scale: an exact code, the default, a
        # rounding tie (to even), and values past both ends of the range.
        [3.0, None, 0.5, 1.5, -2.5, 1e6, -1e6],
        ids=[
            "exact",
            "default",
            "tie_down",
            "tie_up",
            "tie_negative",
            "above",
            "below",
        ],
    )
    def test_constant_fill(self, model_runner, monkeypatch, storage, steps):
        params = _PARAMS[storage]
        fill = None if steps is None else steps * params[0]
        model = _model(storage, _PADS, params, params, fill=fill)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [_codes(storage)])
        _assert_on_codes(actual, expected, ir)

    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("mode", ["reflect", "edge", "wrap"])
    def test_copy_modes(self, model_runner, monkeypatch, storage, mode):
        params = _PARAMS[storage]
        model = _model(storage, _PADS, params, params, mode=mode)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [_codes(storage)])
        _assert_on_codes(actual, expected, ir)

    def test_every_axis(self, model_runner, monkeypatch):
        params = _PARAMS[np.uint8]
        model = _model(np.uint8, [1, 2, 0, 3, 2, 0, 1, 1], params, params, fill=-0.75)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8)]
        )
        _assert_on_codes(actual, expected, ir)

    def test_pads_at_run_time(self, model_runner, monkeypatch):
        """The pads are a graph input, so the fill stays an operand: a
        constant of the storage type holding the code."""
        params = _PARAMS[np.uint8]
        model = _model(np.uint8, _PADS, params, params, fill=1.0, runtime_pads=True)
        actual, expected, ir = _run(
            model_runner,
            monkeypatch,
            model,
            [_codes(np.uint8), np.array(_PADS, np.int64)],
        )
        _assert_on_codes(actual, expected, ir)


class TestChainKept:
    def test_different_scale(self, model_runner, monkeypatch):
        model = _model(np.uint8, _PADS, (0.125, 128), (0.25, 128), fill=1.0)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8)]
        )
        # A rescaled value can land on a tie, which the float kernels round
        # differently from ORT by one code.
        diff = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
        assert diff.max() <= 1, f"codes differ by {diff.max()}"
        assert "hip.dequantize_linear" in ir, "the chain was rewritten"

    def test_fill_at_run_time(self, model_runner, monkeypatch):
        params = _PARAMS[np.uint8]
        model = _model(np.uint8, _PADS, params, params, runtime_fill=True)
        actual, expected, ir = _run(
            model_runner,
            monkeypatch,
            model,
            [_codes(np.uint8), np.array(1.0, np.float32)],
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        assert "hip.dequantize_linear" in ir, "the chain was rewritten"

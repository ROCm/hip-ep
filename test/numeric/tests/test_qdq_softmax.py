#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Softmax between a DequantizeLinear and a QuantizeLinear.

hip-fusion-transform moves the two into the softmax kernel (QdqKernelIo.pdll):
hip.miopen.softmax then reads and writes the quantized codes, dequantizing and
quantizing each element in registers with the arithmetic of the two ops it
replaces. The widths below reach each launch shape of the kernel (a wavefront
per row, the masked wavefront, a block per row at both block sizes and the
three-pass fallback).

The outputs are compared with the chain computed in float64: a code may
differ by one where the fp32 result of the kernel falls on the other side of
a rounding boundary, which is rare. ORT CPU is the looser check: it runs an
8-bit chain as QLinearSoftmax, from a lookup table, and is itself up to one
code away from the float result on a few percent of the elements. The
compiled IR is checked for the two ops.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(977)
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
# (input scale, input zero point) per storage type: logits of about +-6.
_IN = {
    np.uint8: (0.05, 128),
    np.int8: (0.04, -5),
    np.uint16: (0.0002, 30000),
    np.int16: (0.0002, 100),
}
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _out_params(storage, cols):
    """Probabilities are about 1 / cols; a scale that puts that a quarter of
    the way up the code range spreads the results and saturates the peaks."""
    info = np.iinfo(storage)
    levels = float(info.max) - float(info.min)
    return 4.0 / (cols * levels) * 0.9173, int(info.min)


def _model(storage, shape, in_params, out_params):
    inits = [
        _scalar("s0", in_params[0], np.float32),
        _scalar("z0", in_params[1], storage),
        _scalar("s1", out_params[0], np.float32),
        _scalar("z1", out_params[1], storage),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node("Softmax", ["f"], ["p"], axis=-1),
        helper.make_node("QuantizeLinear", ["p", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], shape)],
        initializers=inits,
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    # A row of one code: every probability is 1 / cols.
    x.reshape(-1, shape[-1])[0] = info.max
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-softmax-") as dump_dir:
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


def _reference(codes, in_params, out_params):
    """Q(Softmax(DQ(codes))) over the last axis, in float64."""
    info = np.iinfo(codes.dtype)
    x = (codes.astype(np.float64) - in_params[1]) * np.float64(np.float32(in_params[0]))
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    q = np.rint(p / np.float64(np.float32(out_params[0]))) + out_params[1]
    return np.clip(q, info.min, info.max).astype(codes.dtype)


def _assert_codes(actual, expected, reference):
    diff = np.abs(actual[0].astype(np.int64) - reference.astype(np.int64))
    assert diff.max() <= 1, f"codes differ from the float result by {diff.max()}"
    assert (diff != 0).mean() <= 0.005, (
        f"{(diff != 0).mean():.4f} of the codes differ from the float result"
    )
    ort = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
    assert ort.max() <= 1, f"codes differ from ORT by {ort.max()}"


def _assert_fused(actual, expected, reference, ir):
    _assert_codes(actual, expected, reference)
    assert "qdq_input_scale" in ir, "not fused"
    assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
    assert "hip.quantize_linear" not in ir, "the quantize is still there"


# Shapes by the launch shape their width takes on a 32-lane wave. The widths
# of one wavefront per row differ with the element size (512 one-byte values,
# 256 two-byte values).
_SHAPES = [
    pytest.param([3, 5, 10], id="masked_10"),
    pytest.param([16, 64], id="masked_64"),
    pytest.param([9, 256], id="wave_256"),
    pytest.param([9, 512], id="wave_512"),
    pytest.param([2, 3, 197], id="block_197"),
    pytest.param([4, 1000], id="block_1000"),
    pytest.param([2, 12000], id="wide_block_12000"),
    pytest.param([2, 40000], id="general_40000"),
]


class TestQdqSoftmax:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("shape", _SHAPES)
    def test_softmax(self, model_runner, monkeypatch, storage, shape):
        out = _out_params(storage, shape[-1])
        codes = _codes(storage, shape)
        model = _model(storage, shape, _IN[storage], out)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        _assert_fused(actual, expected, _reference(codes, _IN[storage], out), ir)
        info = np.iinfo(storage)
        assert actual[0].max() == info.max, "no result saturated"

    @pytest.mark.parametrize("storage", [np.uint8, np.int16], ids=["ui8", "i16"])
    def test_probability_scale(self, model_runner, monkeypatch, storage):
        """The usual output parameters: the whole code range for [0, 1)."""
        info = np.iinfo(storage)
        shape = [4, 12, 77]
        out = (1.0 / (float(info.max) - float(info.min) + 1.0), int(info.min))
        codes = _codes(storage, shape)
        model = _model(storage, shape, _IN[storage], out)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [codes])
        _assert_fused(actual, expected, _reference(codes, _IN[storage], out), ir)


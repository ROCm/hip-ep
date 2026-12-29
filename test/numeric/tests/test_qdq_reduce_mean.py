#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A ReduceSum, ReduceMean or GlobalAveragePool between a DequantizeLinear and
a QuantizeLinear.

hip-fusion-transform gives the reduction quantized I/O (QdqKernelIo.pdll): it
keeps its name and takes the parameters of the two as its qdq_* attributes,
and its kernel adds the codes of a slice as integers and converts once. The
two ends may have different parameters; they need one 8- or 16-bit storage
type. A GlobalAveragePool becomes the mean over the spatial dims.

The fused kernel computes the exact sum, where ORT adds the dequantized
values in f32 and then quantizes, so a result within rounding error of a tie
can differ by one code. The compiled IR is checked for the fused op.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(521)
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
# (input scale, input zero point) per storage type.
_IN = {
    np.uint8: (0.02, 128),
    np.int8: (0.05, -7),
    np.uint16: (0.0002, 30000),
    np.int16: (0.001, 0),
}
_STORAGES = [np.uint8, np.int8, np.uint16, np.int16]
_IDS = ["ui8", "i8", "ui16", "i16"]


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _out_params(storage, mean, slice_len):
    """Output parameters under which the results spread over the code range
    without saturating everywhere: a mean has the range of the input, a sum
    that of slice_len inputs."""
    scale, zero_point = _IN[storage]
    grow = 1.0 if mean else float(slice_len) ** 0.5
    # A long sum of 16-bit codes is fused only when an output step is well
    # above the fp32 rounding of the dequantized sum (the float chain is then
    # not what decides the code), which takes a scale that grows with the
    # slice.
    if not mean and np.iinfo(storage).bits == 16 and slice_len > 64:
        grow = float(slice_len)
    info = np.iinfo(storage)
    # The factor is not a ratio of small integers: with one (0.7, say) a
    # fraction of the exact results are rounding ties, which the exact kernel
    # and ORT's f32 arithmetic resolve differently.
    return scale * 0.7310586 * grow, int((info.min + info.max + 1) // 2 + 5)


def _model(storage, shape, op, axes, keepdims, in_params, out_params):
    """x -> DequantizeLinear -> `op` -> QuantizeLinear, each (scale, zero
    point). `axes` None builds a GlobalAveragePool."""
    rank = len(shape)
    inits = [
        _scalar("s0", in_params[0], np.float32),
        _scalar("z0", in_params[1], storage),
        _scalar("s1", out_params[0], np.float32),
        _scalar("z1", out_params[1], storage),
    ]
    if axes is None:
        out_shape = list(shape[:2]) + [1] * (rank - 2)
        reduce = helper.make_node("GlobalAveragePool", ["f"], ["r"])
    else:
        reduced = {a % rank for a in axes}
        out_shape = [
            1 if i in reduced else shape[i]
            for i in range(rank)
            if keepdims or i not in reduced
        ]
        reduce = helper.make_node(op, ["f", "axes"], ["r"], keepdims=keepdims)
        inits.append(numpy_helper.from_array(np.array(axes, np.int64), "axes"))
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        reduce,
        helper.make_node("QuantizeLinear", ["r", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], shape)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], out_shape)],
        initializers=inits,
        opset=21,
    )


def _codes(storage, shape):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=shape, dtype=np.int64)
    # Slices of one code at each end of the range: the largest and the
    # smallest sum.
    x[0, 0] = info.min
    x[0, 1] = info.max
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the IR after bufferization."""
    with tempfile.TemporaryDirectory(prefix="qdq-reduce-mean-") as dump_dir:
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


def _assert_fused(actual, expected, ir):
    diff = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
    assert diff.max() <= 1, f"codes differ by {diff.max()}"
    # Ties are rare: the kernels must agree on nearly every element.
    assert (diff != 0).mean() <= 0.02, f"{(diff != 0).mean():.3f} of the codes differ"
    assert "qdq_input_scale" in ir, "not fused"
    assert "hip.dequantize_linear" not in ir, "the dequantize is still there"
    assert "hip.quantize_linear" not in ir, "the quantize is still there"


_SHAPE = [2, 6, 17, 20]
_AXES = [([2, 3], 1), ([-1], 0), ([1], 1), ([1, 2, 3], 0)]
_AXES_IDS = ["hw", "last", "channel", "chw"]


def _slice_len(axes):
    return int(np.prod([_SHAPE[a] for a in axes]))


class TestQdqReduce:
    @pytest.mark.parametrize("storage", _STORAGES, ids=_IDS)
    @pytest.mark.parametrize("op", ["ReduceMean", "ReduceSum"])
    @pytest.mark.parametrize("axes,keepdims", _AXES, ids=_AXES_IDS)
    def test_reduce(self, model_runner, monkeypatch, storage, op, axes, keepdims):
        out_params = _out_params(storage, op == "ReduceMean", _slice_len(axes))
        model = _model(storage, _SHAPE, op, axes, keepdims, _IN[storage], out_params)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(storage, _SHAPE)]
        )
        _assert_fused(actual, expected, ir)

    @pytest.mark.parametrize("storage", [np.uint8, np.int16], ids=["ui8", "i16"])
    def test_same_parameters(self, model_runner, monkeypatch, storage):
        """A mean with the input parameters on the output: the mean code."""
        model = _model(
            storage, _SHAPE, "ReduceMean", [2, 3], 1, _IN[storage], _IN[storage]
        )
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(storage, _SHAPE)]
        )
        _assert_fused(actual, expected, ir)

    def test_sum_saturates(self, model_runner, monkeypatch):
        """A sum quantized with the input scale leaves the code range."""
        model = _model(
            np.uint8, _SHAPE, "ReduceSum", [2, 3], 1, _IN[np.uint8], _IN[np.uint8]
        )
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, _SHAPE)]
        )
        _assert_fused(actual, expected, ir)
        assert {0, 255} <= set(np.unique(actual[0]).tolist())

    @pytest.mark.parametrize("storage", [np.uint8, np.int8], ids=["ui8", "i8"])
    def test_global_average_pool(self, model_runner, monkeypatch, storage):
        shape = [1, 64, 56, 56]
        out_params = _out_params(storage, True, 56 * 56)
        model = _model(storage, shape, None, None, 1, _IN[storage], out_params)
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(storage, shape)]
        )
        _assert_fused(actual, expected, ir)


class TestChainKept:
    def test_reduce_l2(self, model_runner, monkeypatch):
        """Only the sum and the mean are fused."""
        model = _model(np.uint8, _SHAPE, "ReduceL2", [-1], 1, _IN[np.uint8], (0.05, 10))
        actual, expected, ir = _run(
            model_runner, monkeypatch, model, [_codes(np.uint8, _SHAPE)]
        )
        diff = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
        assert diff.max() <= 1, f"codes differ by {diff.max()}"
        assert "qdq_input_scale" not in ir
        assert "hip.dequantize_linear" in ir, "the chain was rewritten"

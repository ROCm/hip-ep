#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Scalar arithmetic behind a DequantizeLinear.

hip-fusion-transform turns a Mul or Div of a dequantized tensor by one
positive constant into the scale of the dequantize, and an Add or Sub of a
whole number of quantization steps into its zero point (QdqRoundTrip.pdll).
The float outputs are compared with ORT CPU to rounding (the product of the
scale and the factor is rounded once instead of twice); the quantized outputs
of a DequantizeLinear, Mul, QuantizeLinear chain may differ by one code where
that rounding crosses a tie.

Without HIPDNN_EP_ROCMLIR the compiled IR is checked for the arithmetic op
(a Div by a constant converts to a mul by its reciprocal). With it the op is
part of a rocMLIR kernel either way, whose float results differ from ORT by a
few units in the last place and whose quantize may round to the neighbouring
code.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(24)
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
# A Div by a constant converts to a mul by the reciprocal of the constant.
_HIP_OPS = {
    "Mul": ("hip.mul",),
    "Div": ("hip.div", "hip.mul", "hip.reciprocal"),
    "Add": ("hip.add",),
    "Sub": ("hip.sub",),
}


def _const(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _dq_op(storage, scale, zero_point, op, k, constant_first=False, axis=None):
    """x -> DequantizeLinear(scale, zero_point) -> op with the constant k."""
    attrs = {} if axis is None else {"axis": axis}
    operands = ["k", "f"] if constant_first else ["f", "k"]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s", "z"], ["f"], **attrs),
        helper.make_node(op, operands, ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], _SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, _SHAPE)],
        initializers=[
            _const("s", scale, np.float32),
            _const("z", zero_point, storage),
            _const("k", k, np.float32),
        ],
        opset=21,
    )


def _dq_mul_q(storage, in_params, k, out_params):
    """x -> DequantizeLinear(in_params) -> Mul(k) -> QuantizeLinear(out_params),
    each (scale, zero point)."""
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "s0", "z0"], ["f"]),
        helper.make_node("Mul", ["f", "k"], ["m"]),
        helper.make_node("QuantizeLinear", ["m", "s1", "z1"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _ONNX_TYPE[storage], _SHAPE)],
        [helper.make_tensor_value_info("y", _ONNX_TYPE[storage], _SHAPE)],
        initializers=[
            _const("s0", in_params[0], np.float32),
            _const("z0", in_params[1], storage),
            _const("k", k, np.float32),
            _const("s1", out_params[0], np.float32),
            _const("z1", out_params[1], storage),
        ],
        opset=21,
    )


def _codes(storage):
    info = np.iinfo(storage)
    x = _RNG.integers(info.min, info.max + 1, size=_SHAPE, dtype=np.int64)
    flat = x.reshape(-1)
    flat[:2] = [info.min, info.max]
    return x.astype(storage)


def _run(model_runner, monkeypatch, model, inputs):
    """Outputs, and the compiled IR when the default flow compiled it."""
    with tempfile.TemporaryDirectory(prefix="qdq-scalar-") as dump_dir:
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


def _left(ir, op):
    return [name for name in _HIP_OPS[op] if name in ir]


def _assert_floats(actual, expected, scale):
    """To rounding on the default flow; the rocMLIR kernel computes the same
    chain with a few more units in the last place."""
    rtol = 2e-5 if _ROCMLIR else 1e-6
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=float(scale) * 1e-4)


class TestScalarBehindDequantize:
    @pytest.mark.parametrize(
        "storage,scale,zero_point,op,k,constant_first",
        [
            (np.uint8, 0.125, 3, "Mul", 2.0, False),
            (np.uint8, 0.02, 128, "Mul", 0.37, True),
            (np.int8, 0.05, -7, "Div", 3.0, False),
            (np.uint16, 0.001, 1000, "Mul", 1.7, False),
            (np.int16, 0.0005, 0, "Div", 0.25, False),
        ],
        ids=["u8_mul", "u8_mul_lhs", "i8_div", "u16_mul", "i16_div"],
    )
    def test_scale_folded(
        self,
        model_runner,
        monkeypatch,
        storage,
        scale,
        zero_point,
        op,
        k,
        constant_first,
    ):
        model = _dq_op(storage, scale, zero_point, op, k, constant_first)
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert not _left(ir, op), f"the {op} was not folded"
        _assert_floats(actual[0], expected[0], scale)

    def test_scale_folded_per_axis(self, model_runner, monkeypatch):
        scale = np.linspace(0.01, 0.08, _SHAPE[1])
        zero_point = np.arange(_SHAPE[1]) * 9
        model = _dq_op(np.uint8, scale, zero_point, "Mul", 1.5, axis=1)
        x = _codes(np.uint8)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.mul" not in ir, "the Mul was not folded"
        _assert_floats(actual[0], expected[0], scale.max())

    @pytest.mark.parametrize(
        "storage,scale,zero_point,op,k,constant_first",
        [
            (np.uint8, 0.125, 10, "Add", 0.5, False),
            (np.uint8, 0.05, 100, "Add", 0.3, True),
            (np.int8, 0.125, -100, "Sub", 0.5, False),
            (np.int16, 0.25, 0, "Add", -1000.0, False),
        ],
        ids=["u8_add", "u8_add_lhs", "i8_sub", "i16_add_negative"],
    )
    def test_zero_point_folded(
        self,
        model_runner,
        monkeypatch,
        storage,
        scale,
        zero_point,
        op,
        k,
        constant_first,
    ):
        model = _dq_op(storage, scale, zero_point, op, k, constant_first)
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert not _left(ir, op), f"the {op} was not folded"
        _assert_floats(actual[0], expected[0], scale)

    @pytest.mark.parametrize(
        "storage,scale,zero_point,op,k,constant_first",
        [
            (np.uint8, 0.125, 10, "Add", 0.3, False),
            (np.uint8, 0.125, 3, "Add", 0.5, False),
            (np.int8, 0.125, 126, "Sub", 0.5, False),
            (np.uint8, 0.125, 3, "Mul", -2.0, False),
            (np.uint8, 0.125, 10, "Sub", 0.5, True),
            (np.uint8, 0.125, 10, "Div", 4.0, True),
        ],
        ids=[
            "part_of_step",
            "add_out_of_range",
            "sub_out_of_range",
            "negative_factor",
            "reversed_sub",
            "reversed_div",
        ],
    )
    def test_kept(
        self,
        model_runner,
        monkeypatch,
        storage,
        scale,
        zero_point,
        op,
        k,
        constant_first,
    ):
        model = _dq_op(storage, scale, zero_point, op, k, constant_first)
        x = _codes(storage)
        if op == "Div" and constant_first:
            # 4 / 0 where a code equals the zero point: keep the comparison on
            # finite values.
            x[x == zero_point] = zero_point + 1
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert _left(ir, op), f"the {op} was folded"
        _assert_floats(actual[0], expected[0], scale)

    @pytest.mark.parametrize("storage", [np.uint8, np.int16], ids=["u8", "i16"])
    def test_mul_then_matching_quantize(self, model_runner, monkeypatch, storage):
        """The quantize has the scaled parameters: nothing is left."""
        zero_point = 7
        model = _dq_mul_q(storage, (0.125, zero_point), 2.0, (0.25, zero_point))
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            for op in ("hip.mul", "hip.quantize_linear", "hip.dequantize_linear"):
                assert op not in ir, f"{op} is left in the compiled graph"
        if _ROCMLIR:
            diff = np.abs(actual[0].astype(np.int64) - x.astype(np.int64))
            assert diff.max() <= 1, f"codes differ by {diff.max()}"
        else:
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[0], x)

    @pytest.mark.parametrize(
        "storage,in_params,k,out_params",
        [
            (np.uint8, (0.03, 128), 0.41, (0.02, 100)),
            (np.int8, (0.05, 3), 1.9, (0.11, -20)),
        ],
        ids=["u8", "i8"],
    )
    def test_mul_then_requantize(
        self, model_runner, monkeypatch, storage, in_params, k, out_params
    ):
        """Other parameters on the quantize: the Mul goes, the pair stays."""
        model = _dq_mul_q(storage, in_params, k, out_params)
        x = _codes(storage)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x])
        if ir is not None:
            assert "hip.mul" not in ir, "the Mul was not folded"
            assert "hip.quantize_linear" in ir
        diff = np.abs(actual[0].astype(np.int64) - expected[0].astype(np.int64))
        assert diff.max() <= 1, f"codes differ by {diff.max()}"
        if not _ROCMLIR:
            assert np.count_nonzero(diff) <= diff.size // 100, (
                f"{np.count_nonzero(diff)} of {diff.size} codes differ"
            )

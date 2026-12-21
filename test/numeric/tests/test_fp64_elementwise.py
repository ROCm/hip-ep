#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""f64 elementwise kernels: Sin, Cos, Exp, Reciprocal, Div and Range.

The suite disables the ORT CPU EP fallback, so a pass means the f64 kernel ran.
References come from ORT CPU on the same f64 graph. The device math is not
bit-identical to the host libm, so values compare at a tolerance well below
f32 resolution instead of exactly.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

ATOL = 1e-12
RTOL = 1e-12


def _assert_close(actual, expected):
    """Like ``compare_outputs``, but NaN and inf must match position for position."""
    for act, exp in zip(actual, expected, strict=True):
        assert act.shape == exp.shape
        np.testing.assert_allclose(act, exp, atol=ATOL, rtol=RTOL)


def _unary_model(op_type: str, shape: list[int]):
    x = helper.make_tensor_value_info("X", TensorProto.DOUBLE, shape)
    y = helper.make_tensor_value_info("Y", TensorProto.DOUBLE, shape)
    return make_model_from_nodes([helper.make_node(op_type, ["X"], ["Y"])], [x], [y])


class TestFp64Unary:
    @pytest.mark.parametrize("op_type", ["Sin", "Cos"])
    @pytest.mark.parametrize("shape", [[7], [4, 33], [3, 1000]])
    def test_trig(self, model_runner, op_type, shape):
        rng = np.random.default_rng(1)
        # Beyond one period, where an f32 argument would already be wrong.
        x = rng.uniform(-60, 60, shape)
        actual, expected = model_runner.run_sample(_unary_model(op_type, shape), [x])
        compare_outputs(actual, expected, atol=ATOL, rtol=RTOL)

    @pytest.mark.parametrize("shape", [[7], [4, 33], [3, 1000]])
    def test_exp(self, model_runner, shape):
        rng = np.random.default_rng(2)
        x = rng.uniform(-30, 30, shape)
        actual, expected = model_runner.run_sample(_unary_model("Exp", shape), [x])
        compare_outputs(actual, expected, atol=ATOL, rtol=RTOL)

    @pytest.mark.parametrize("shape", [[7], [4, 33], [3, 1000]])
    def test_reciprocal(self, model_runner, shape):
        rng = np.random.default_rng(3)
        x = rng.uniform(0.01, 100, shape) * rng.choice([-1.0, 1.0], shape)
        actual, expected = model_runner.run_sample(
            _unary_model("Reciprocal", shape), [x]
        )
        compare_outputs(actual, expected, atol=ATOL, rtol=RTOL)


class TestFp64SpecialValues:
    """Where device and host f64 results are likeliest to differ."""

    @pytest.mark.parametrize(
        "op_type,values",
        [
            ("Reciprocal", [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, 1e308]),
            ("Exp", [710.0, -750.0, 0.0, np.inf, -np.inf, np.nan, 709.0]),
            ("Sin", [1e6, -1e6, 1e15, 0.0, -0.0, np.inf, np.nan]),
            ("Cos", [1e6, -1e6, 1e15, 0.0, -0.0, np.inf, np.nan]),
        ],
    )
    def test_unary(self, model_runner, op_type, values):
        x = np.array(values, dtype=np.float64)
        actual, expected = model_runner.run_sample(
            _unary_model(op_type, [len(values)]), [x]
        )
        _assert_close(actual, expected)

    def test_div(self, model_runner):
        lhs = np.array([1.0, -1.0, 0.0, 0.0, np.inf, 1.0, np.nan, 1e308])
        rhs = np.array([0.0, 0.0, 0.0, -0.0, np.inf, np.inf, 1.0, 1e-308])
        shape = [len(lhs)]
        a = helper.make_tensor_value_info("A", TensorProto.DOUBLE, shape)
        b = helper.make_tensor_value_info("B", TensorProto.DOUBLE, shape)
        y = helper.make_tensor_value_info("Y", TensorProto.DOUBLE, shape)
        model = make_model_from_nodes(
            [helper.make_node("Div", ["A", "B"], ["Y"])], [a, b], [y]
        )
        actual, expected = model_runner.run_sample(model, [lhs, rhs])
        _assert_close(actual, expected)


class TestFp64Div:
    @pytest.mark.parametrize(
        "lhs_shape,rhs_shape",
        [
            ([5, 9], [5, 9]),
            ([5, 9], [1]),
            ([5, 9], [9]),
            ([5, 1], [1, 9]),
            ([3, 1000], [3, 1000]),
            ([3, 1000], [1000]),
        ],
        ids=["same", "scalar", "row", "outer", "same-multiblock", "row-multiblock"],
    )
    def test_div(self, model_runner, lhs_shape, rhs_shape):
        out_shape = list(np.broadcast_shapes(tuple(lhs_shape), tuple(rhs_shape)))
        a = helper.make_tensor_value_info("A", TensorProto.DOUBLE, lhs_shape)
        b = helper.make_tensor_value_info("B", TensorProto.DOUBLE, rhs_shape)
        y = helper.make_tensor_value_info("Y", TensorProto.DOUBLE, out_shape)
        model = make_model_from_nodes(
            [helper.make_node("Div", ["A", "B"], ["Y"])], [a, b], [y]
        )
        rng = np.random.default_rng(4)
        lhs = rng.uniform(-10, 10, lhs_shape)
        rhs = rng.uniform(0.5, 10, rhs_shape) * rng.choice([-1.0, 1.0], rhs_shape)
        actual, expected = model_runner.run_sample(model, [lhs, rhs])
        compare_outputs(actual, expected, atol=ATOL, rtol=RTOL)


class TestFp64Range:
    @pytest.mark.parametrize("limit", [20.0, 64.0])
    def test_runtime_bounds(self, model_runner, limit):
        inputs = [
            helper.make_tensor_value_info(name, TensorProto.DOUBLE, [])
            for name in ("start", "limit", "delta")
        ]
        y = helper.make_tensor_value_info("Y", TensorProto.DOUBLE, ["N"])
        node = helper.make_node("Range", ["start", "limit", "delta"], ["Y"])
        model = make_model_from_nodes([node], inputs, [y])
        feeds = [np.array(v, dtype=np.float64) for v in (0.0, limit, 1.0)]
        actual, expected = model_runner.run_sample(model, feeds)
        assert actual[0].shape == expected[0].shape
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestFp64PositionEmbedding:
    """The sinusoidal table of an RT-DETR style head: an f64 range through
    div / exp / reciprocal / mul / sin / cos, concatenated and cast to f32."""

    @pytest.mark.parametrize("dim", [16, 64])
    def test_table(self, model_runner, dim):
        inputs = [
            helper.make_tensor_value_info(name, TensorProto.DOUBLE, [])
            for name in ("start", "limit", "delta")
        ]
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [20, 2 * dim])
        scalar = lambda name, v: numpy_helper.from_array(  # noqa: E731
            np.array(v, dtype=np.float64), name
        )
        inits = [
            scalar("dim", float(dim)),
            scalar("ln_temperature", float(np.log(10000.0))),
            numpy_helper.from_array(
                np.arange(20, dtype=np.float64).reshape(20, 1), "pos"
            ),
        ]
        nodes = [
            helper.make_node("Range", ["start", "limit", "delta"], ["idx"]),
            helper.make_node("Div", ["idx", "dim"], ["frac"]),
            helper.make_node("Mul", ["frac", "ln_temperature"], ["log_omega"]),
            helper.make_node("Exp", ["log_omega"], ["omega"]),
            helper.make_node("Reciprocal", ["omega"], ["inv_omega"]),
            helper.make_node("Mul", ["pos", "inv_omega"], ["angle"]),
            helper.make_node("Sin", ["angle"], ["s"]),
            helper.make_node("Cos", ["angle"], ["c"]),
            helper.make_node("Concat", ["s", "c"], ["table"], axis=1),
            helper.make_node("Cast", ["table"], ["Y"], to=TensorProto.FLOAT),
        ]
        model = make_model_from_nodes(nodes, inputs, [y], initializers=inits)
        feeds = [np.array(v, dtype=np.float64) for v in (0.0, float(dim), 1.0)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)

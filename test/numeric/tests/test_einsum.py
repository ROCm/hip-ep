#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for Einsum lowered to transposes, reshapes, slices,
ReduceSum, MatMul and Mul."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_einsum_model(equation, a_shape, b_shape, y_shape, dtype):
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    a = helper.make_tensor_value_info("A", tp, a_shape)
    b = helper.make_tensor_value_info("B", tp, b_shape)
    y = helper.make_tensor_value_info("Y", tp, y_shape)
    node = helper.make_node("Einsum", ["A", "B"], ["Y"], equation=equation)
    return make_model_from_nodes([node], [a, b], [y])


CASES = [
    ("bhwc,hkc->bhwk", [2, 3, 4, 8], [3, 5, 8], [2, 3, 4, 5]),
    ("bhwc,wkc->bhwk", [2, 3, 4, 8], [4, 5, 8], [2, 3, 4, 5]),
    ("ij,jk->ik", [4, 8], [8, 6], [4, 6]),
    ("bhk,bhkv->bhv", [1, 8, 32], [1, 8, 32, 16], [1, 8, 16]),
    ("bhmk,bhk->bhm", [2, 4, 6, 5], [2, 4, 5], [2, 4, 6]),
    # Multi-letter free group on the result.
    ("bk,bkvw->bvw", [2, 8], [2, 8, 3, 4], [2, 3, 4]),
    # Multi-letter contracted group.
    ("bhkl,bhklv->bhv", [2, 3, 4, 5], [2, 3, 4, 5, 6], [2, 3, 6]),
    # No batch letter.
    ("k,kv->v", [8], [8, 6], [6]),
]


class TestEinsum:
    @pytest.mark.parametrize("equation,a_shape,b_shape,y_shape", CASES)
    def test_einsum_f32(self, model_runner, equation, a_shape, b_shape, y_shape):
        model = _make_einsum_model(equation, a_shape, b_shape, y_shape, np.float32)
        rng = np.random.default_rng(11)
        a = rng.uniform(-1, 1, a_shape).astype(np.float32)
        b = rng.uniform(-1, 1, b_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [a, b])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("equation,a_shape,b_shape,y_shape", CASES)
    def test_einsum_f16(self, model_runner, equation, a_shape, b_shape, y_shape):
        model = _make_einsum_model(equation, a_shape, b_shape, y_shape, np.float16)
        rng = np.random.default_rng(12)
        a = rng.uniform(-1, 1, a_shape).astype(np.float16)
        b = rng.uniform(-1, 1, b_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [a, b])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2)


def _make_general_model(equation, shapes, y_shape, dtype):
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    names = [f"X{i}" for i in range(len(shapes))]
    inputs = [helper.make_tensor_value_info(n, tp, s) for n, s in zip(names, shapes)]
    y = helper.make_tensor_value_info("Y", tp, y_shape)
    node = helper.make_node("Einsum", names, ["Y"], equation=equation)
    return make_model_from_nodes([node], inputs, [y], opset=12)


# Equation, operand shapes, result shape.
GENERAL_CASES = [
    pytest.param("ij->i", [[4, 7]], [4], id="row_sum"),
    pytest.param("ij->", [[4, 7]], [], id="full_sum"),
    pytest.param("ij->ji", [[4, 7]], [7, 4], id="transpose"),
    pytest.param("ba", [[4, 7]], [7, 4], id="implicit_transpose"),
    pytest.param("bii->bi", [[2, 5, 5]], [2, 5], id="diagonal"),
    pytest.param("ibi->bi", [[5, 3, 5]], [3, 5], id="diagonal_apart"),
    pytest.param("ii", [[6, 6]], [], id="trace"),
    pytest.param("ij,j->i", [[4, 9], [9]], [4], id="matvec"),
    pytest.param("i,i->", [[16], [16]], [], id="dot"),
    pytest.param("i,j", [[3], [5]], [3, 5], id="implicit_outer"),
    pytest.param(
        "...ij,...jk->...ik",
        [[2, 3, 4, 5], [2, 3, 5, 6]],
        [2, 3, 4, 6],
        id="ellipsis",
    ),
    pytest.param(
        "...ij,...jk->...ik",
        [[2, 1, 4, 5], [2, 3, 5, 6]],
        [2, 3, 4, 6],
        id="ellipsis_broadcast",
    ),
    # Implicit: b occurs twice, so it is summed like j.
    pytest.param("bij,bjk", [[2, 4, 5], [2, 5, 3]], [4, 3], id="implicit_two_sums"),
    pytest.param("ij,jk,kl->il", [[3, 4], [4, 5], [5, 6]], [3, 6], id="three_operands"),
    pytest.param("ijk,jl->il", [[3, 4, 7], [4, 5]], [3, 5], id="sum_then_matmul"),
    # Summed letters that are not adjacent: one reduction per run.
    pytest.param("abc->b", [[2, 3, 4]], [3], id="sum_apart"),
    pytest.param("abcd->bd", [[2, 3, 4, 5]], [3, 5], id="sum_apart_two_kept"),
    # A diagonal of an operand that broadcasts along the ellipsis.
    pytest.param(
        "...ii,...i->...i", [[1, 3, 3], [2, 3]], [2, 3], id="diagonal_broadcast"
    ),
    pytest.param(
        "bhqd,bhkd->bhqk",
        [[1, 2, 8, 16], [1, 2, 6, 16]],
        [1, 2, 8, 6],
        id="attention_scores",
    ),
]


class TestEinsumGeneral:
    """Einsum forms beyond a binary contraction with M, N and K: one or three
    operands, implicit outputs, ellipsis (with a broadcast unit axis),
    repeated letters, letters summed out of one operand, and matrix-vector
    and dot products."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("equation,shapes,y_shape", GENERAL_CASES)
    def test_general(self, model_runner, dtype, equation, shapes, y_shape):
        model = _make_general_model(equation, shapes, y_shape, dtype)
        rng = np.random.default_rng(13)
        xs = [rng.uniform(-1, 1, s).astype(dtype) for s in shapes]
        actual, expected = model_runner.run_sample(model, xs)
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)

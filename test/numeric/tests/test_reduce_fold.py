#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Reductions over axes of extent 1.

Each output element then reduces one input element, and the canonicalizer
replaces the reduction by its input, or by a collapse of it without keepdims
(lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp), so no kernel runs for it. The
reduction sits between two ops that compute, so each model has an output that
only the forwarded value can produce.

ReduceL2 over one element is its absolute value and stays a kernel, as does a
reduction with one axis of several elements.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(929)


def _model(dtype, op, in_shape, axes, keepdims, computing=True):
    """Abs -> the reduction -> Neg, or the reduction alone."""
    tp = np_to_onnx_type(dtype)
    rank = len(in_shape)
    reduced = {a % rank for a in axes}
    if keepdims:
        out_shape = [1 if i in reduced else d for i, d in enumerate(in_shape)]
    else:
        out_shape = [d for i, d in enumerate(in_shape) if i not in reduced]
    src, dst = ("a", "m") if computing else ("x", "y")
    reduce = helper.make_node(op, [src, "axes"], [dst], keepdims=keepdims)
    nodes = [reduce]
    if computing:
        nodes = [
            helper.make_node("Abs", ["x"], ["a"]),
            reduce,
            helper.make_node("Neg", ["m"], ["y"]),
        ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, in_shape)],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=[numpy_helper.from_array(np.array(axes, np.int64), "axes")],
        opset=18,
    )


def _input(dtype, shape):
    if np.issubdtype(dtype, np.integer):
        return _RNG.integers(-10, 10, shape, dtype=dtype)
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


_OPS = ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"]


class TestReduceOverSingleElements:
    @pytest.mark.parametrize("op", _OPS)
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    def test_trailing_unit_axes(self, model_runner, op, keepdims, dtype):
        shape = [2, 8, 1, 1]
        model = _model(dtype, op, shape, [2, 3], keepdims)
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("op", ["ReduceSum", "ReduceMax", "ReduceMin"])
    def test_integer(self, model_runner, op):
        shape = [1, 6, 1, 5]
        model = _model(np.int32, op, shape, [0, -2], 0)
        actual, expected = model_runner.run_sample(model, [_input(np.int32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("keepdims", [1, 0])
    def test_alone(self, model_runner, keepdims):
        """The graph output is the graph input, or a collapse of it."""
        shape = [2, 8, 1, 1]
        model = _model(np.float32, "ReduceMean", shape, [2, 3], keepdims, False)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_to_scalar(self, model_runner):
        shape = [1, 1]
        model = _model(np.float32, "ReduceSum", shape, [0, 1], 0)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestReductionsThatCompute:
    def test_l2_of_one_element(self, model_runner):
        """The L2 norm of one element is its absolute value."""
        shape = [2, 8, 1, 1]
        model = _model(np.float32, "ReduceL2", shape, [2, 3], 1, False)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)

    def test_one_axis_of_several_elements(self, model_runner):
        shape = [2, 8, 1, 7]
        model = _model(np.float32, "ReduceMean", shape, [2, 3], 1)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

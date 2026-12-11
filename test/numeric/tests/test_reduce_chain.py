#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Two or three reductions of one kind in a row.

hip-fusion-transform merges them into one reduction when their axes together
are one run of consecutive axes
(lib/Dialect/Hip/Transforms/fusion_pattern/reduce_chain_fusion.cpp). The chains
over axes that are not one run, with different keepdims, or of two kinds stay
chains.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(6067)


def _reduced_shape(shape, axis, keepdims):
    axis %= len(shape)
    if keepdims:
        return shape[:axis] + [1] + shape[axis + 1 :]
    return shape[:axis] + shape[axis + 1 :]


def _model(dtype, shape, steps):
    """A chain of reductions of Neg(x). `steps` is a list of
    (op, axis, keepdims), applied in order to the result of the one before."""
    tp = np_to_onnx_type(dtype)
    nodes = [helper.make_node("Neg", ["x"], ["v0"])]
    inits = []
    current = list(shape)
    for i, (op, axis, keepdims) in enumerate(steps):
        inits.append(numpy_helper.from_array(np.array([axis], np.int64), f"axes{i}"))
        nodes.append(
            helper.make_node(
                op, [f"v{i}", f"axes{i}"], [f"v{i + 1}"], keepdims=keepdims
            )
        )
        current = _reduced_shape(current, axis, keepdims)
    nodes.append(helper.make_node("Abs", [f"v{len(steps)}"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, current)],
        initializers=inits,
        opset=18,
    )


def _input(dtype, shape):
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


def _tol(op, dtype):
    if op in ("ReduceMax", "ReduceMin"):
        return 0
    return 1e-5 if dtype == np.float32 else 2e-2


class TestReduceChain:
    @pytest.mark.parametrize(
        "op", ["ReduceMax", "ReduceMin", "ReduceSum", "ReduceMean"]
    )
    @pytest.mark.parametrize("keepdims", [0, 1])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_last_two_axes(self, model_runner, op, keepdims, dtype):
        shape = [2, 6, 7, 5]
        second = 2 if keepdims else -1
        model = _model(dtype, shape, [(op, -1, keepdims), (op, second, keepdims)])
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        tol = _tol(op, dtype)
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize(
        "axes",
        [(1, 1), (2, 1), (1, 2), (0, 0)],
        ids=["1_then_2", "2_then_1", "1_then_3", "0_then_1"],
    )
    def test_axis_order(self, model_runner, axes):
        """Without keepdims the second axis indexes the first result. "1_then_3"
        (axes 1 and 3 of x) is not one run and stays a chain."""
        shape = [2, 6, 7, 5]
        steps = [("ReduceMax", axes[0], 0), ("ReduceMax", axes[1], 0)]
        model = _model(np.float32, shape, steps)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("op", ["ReduceMax", "ReduceSum"])
    def test_three_in_a_row(self, model_runner, op):
        shape = [2, 6, 7, 5]
        model = _model(np.float32, shape, [(op, -1, 0), (op, -1, 0), (op, -1, 0)])
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        tol = _tol(op, np.float32)
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    def test_keepdims_differ(self, model_runner):
        """The first reduction keeps its axis, the second drops its own."""
        shape = [2, 6, 7, 5]
        model = _model(np.float32, shape, [("ReduceMax", 3, 1), ("ReduceMax", 2, 0)])
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_two_kinds(self, model_runner):
        """The maximum of sums is not one reduction."""
        shape = [2, 6, 7, 5]
        model = _model(np.float32, shape, [("ReduceSum", 3, 0), ("ReduceMax", 2, 0)])
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

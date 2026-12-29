#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""An L2 norm written as Sqrt(ReduceSum(x * x)).

The canonicalizer turns the three ops into one ReduceL2
(lib/Dialect/Hip/IR/HipSqrtCanonicalize.cpp). The model divides by the norm, as an
L2 normalization does, so the output depends on every element of it.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(941)


def _model(dtype, shape, axes, keepdims, spelling):
    """x / sqrt(sum(x * x)), with the square written three ways."""
    tp = np_to_onnx_type(dtype)
    rank = len(shape)
    reduced = {a % rank for a in axes}
    if keepdims:
        norm_shape = [1 if i in reduced else d for i, d in enumerate(shape)]
    else:
        norm_shape = [d for i, d in enumerate(shape) if i not in reduced]
    inits = [numpy_helper.from_array(np.array(axes, np.int64), "axes")]
    if spelling == "mul":
        nodes = [
            helper.make_node("Mul", ["x", "x"], ["q"]),
            helper.make_node("ReduceSum", ["q", "axes"], ["s"], keepdims=keepdims),
        ]
    elif spelling == "pow":
        inits.append(numpy_helper.from_array(np.array(2.0, dtype), "two"))
        nodes = [
            helper.make_node("Pow", ["x", "two"], ["q"]),
            helper.make_node("ReduceSum", ["q", "axes"], ["s"], keepdims=keepdims),
        ]
    else:
        nodes = [
            helper.make_node("ReduceSumSquare", ["x", "axes"], ["s"], keepdims=keepdims)
        ]
    nodes.append(helper.make_node("Sqrt", ["s"], ["n"]))
    outputs = [helper.make_tensor_value_info("n", tp, norm_shape)]
    if keepdims:
        nodes.append(helper.make_node("Div", ["x", "n"], ["y"]))
        outputs.append(helper.make_tensor_value_info("y", tp, shape))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        outputs,
        initializers=inits,
        opset=18,
    )


def _input(dtype, shape):
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


class TestRecognizeReduceL2:
    @pytest.mark.parametrize("spelling", ["mul", "pow", "sumsquare"])
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_last_axis(self, model_runner, spelling, keepdims, dtype):
        shape = [8, 512]
        model = _model(dtype, shape, [-1], keepdims, spelling)
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        tol = 1e-5 if dtype == np.float32 else 2e-3
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize("axes", [[1], [2, 3], [1, 2, 3]])
    def test_axes(self, model_runner, axes):
        shape = [2, 6, 5, 7]
        model = _model(np.float32, shape, axes, 1, "mul")
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

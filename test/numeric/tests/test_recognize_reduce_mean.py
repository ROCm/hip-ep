#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A mean written as ReduceSum(x) * (1 / N).

Where the factor is still an inline constant when the canonicalizer runs, the
two ops become one ReduceMean (lib/Dialect/Hip/IR/HipMulCanonicalize.cpp). The
models that scale the sum by another factor stay a sum and a multiply.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(1163)


def _model(dtype, shape, axes, keepdims, factor, factor_first=False):
    """ReduceSum(x, axes) * factor, then an Add so the mean has a reader."""
    tp = np_to_onnx_type(dtype)
    rank = len(shape)
    reduced = {a % rank for a in axes}
    if keepdims:
        out_shape = [1 if i in reduced else d for i, d in enumerate(shape)]
    else:
        out_shape = [d for i, d in enumerate(shape) if i not in reduced]
    inits = [
        numpy_helper.from_array(np.array(axes, np.int64), "axes"),
        numpy_helper.from_array(np.asarray(factor, dtype), "factor"),
        numpy_helper.from_array(np.array(0.5, dtype), "half"),
    ]
    mul_inputs = ["factor", "s"] if factor_first else ["s", "factor"]
    nodes = [
        helper.make_node("ReduceSum", ["x", "axes"], ["s"], keepdims=keepdims),
        helper.make_node("Mul", mul_inputs, ["m"]),
        helper.make_node("Add", ["m", "half"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


def _count(shape, axes):
    return int(np.prod([shape[a] for a in axes]))


def _input(dtype, shape):
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


def _tol(dtype):
    # The f16 reference multiplies an f16 sum by 1 / N rounded to f16.
    return 1e-5 if dtype == np.float32 else 4e-3


class TestRecognizeReduceMean:
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("factor_first", [False, True])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_spatial_mean(self, model_runner, keepdims, factor_first, dtype):
        shape, axes = [2, 16, 7, 7], [2, 3]
        factor = 1.0 / _count(shape, axes)
        model = _model(dtype, shape, axes, keepdims, factor, factor_first)
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        compare_outputs(actual, expected, atol=_tol(dtype), rtol=_tol(dtype))

    @pytest.mark.parametrize("axes", [[1], [-1], [0, 2], [0, 1, 2]])
    def test_axes(self, model_runner, axes):
        shape = [3, 8, 5]
        factor = 1.0 / _count(shape, axes)
        model = _model(np.float32, shape, axes, 1, factor)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    def test_factor_tensor(self, model_runner):
        """The factor is a tensor of equal values, not a scalar."""
        shape, axes = [4, 32], [1]
        factor = np.full([4, 1], 1.0 / 32)
        model = _model(np.float32, shape, axes, 1, factor)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize(
        "factor", [1.0 / 31, 0.5, [[1.0 / 32], [0.25], [1.0], [0.0]]]
    )
    def test_other_factor(self, model_runner, factor):
        """Not 1 / N: the model stays a sum and a multiply."""
        shape, axes = [4, 32], [1]
        model = _model(np.float32, shape, axes, 1, factor)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A ConvTranspose that only copies its input into blocks.

With one group per channel, stride == kernel, no padding and a filter of ones,
hip-decompose-conv-transpose turns it into a nearest Resize
(CopyingConvTransposeToResize in lib/Dialect/Hip/Transforms/DecomposeConvTranspose.cpp)
when it can read the filter. The filters here are small enough to reach the
compiler inline, except in `test_filter_by_address`. The models whose filter
is not all ones, or that add a bias, stay transposed convolutions.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(2909)


def _model(dtype, shape, kernel, weight, bias=None):
    """Abs(ConvTranspose(Neg(x))) with one group per channel, stride == kernel."""
    tp = np_to_onnx_type(dtype)
    channels = shape[1]
    out_shape = [shape[0], channels, shape[2] * kernel[0], shape[3] * kernel[1]]
    inits = [numpy_helper.from_array(weight.astype(dtype), "w")]
    inputs = ["n", "w"]
    if bias is not None:
        inits.append(numpy_helper.from_array(bias.astype(dtype), "b"))
        inputs.append("b")
    nodes = [
        helper.make_node("Neg", ["x"], ["n"]),
        helper.make_node(
            "ConvTranspose",
            inputs,
            ["c"],
            group=channels,
            kernel_shape=kernel,
            strides=kernel,
        ),
        helper.make_node("Abs", ["c"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


def _ones(channels, kernel):
    return np.ones([channels, 1, *kernel])


def _input(dtype, shape):
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


class TestConvTransposeToResize:
    @pytest.mark.parametrize("kernel", [[2, 2], [3, 2], [1, 2]])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_filter_of_ones(self, model_runner, kernel, dtype):
        shape = [2, 4, 6, 5]
        model = _model(dtype, shape, kernel, _ones(4, kernel))
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_filter_by_address(self, model_runner):
        """64 channels: the filter is too large to be inline, so the compiler
        cannot read it and the transposed convolution stays."""
        shape = [1, 64, 6, 5]
        model = _model(np.float32, shape, [2, 2], _ones(64, [2, 2]))
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_filter_scales(self, model_runner):
        """Every tap is 0.5: the op scales as well as copies."""
        shape = [2, 4, 6, 5]
        model = _model(np.float32, shape, [2, 2], 0.5 * _ones(4, [2, 2]))
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)

    def test_one_tap_differs(self, model_runner):
        weight = _ones(4, [2, 2])
        weight[2, 0, 1, 0] = 0.75
        shape = [2, 4, 6, 5]
        model = _model(np.float32, shape, [2, 2], weight)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)

    def test_with_bias(self, model_runner):
        shape = [2, 4, 6, 5]
        bias = np.array([0.5, -0.25, 1.0, 0.0])
        model = _model(np.float32, shape, [2, 2], _ones(4, [2, 2]), bias=bias)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)

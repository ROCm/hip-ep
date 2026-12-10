#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Gather that reads tokens of a LayerNormalization result.

The canonicalizer gathers the tokens first and normalizes only those
(lib/Dialect/Hip/IR/HipGatherCanonicalize.cpp). The models that gather along the
normalized axis, or that also return the normalized tensor, keep their order.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(4421)
_TOL = {np.float32: 1e-4, np.float16: 5e-3}


def _gathered_shape(shape, axis, index_shape):
    axis %= len(shape)
    return list(shape[:axis]) + list(index_shape) + list(shape[axis + 1 :])


def _model(dtype, shape, norm_axis, gather_axis, index, *, bias=True, keep_norm=False):
    """Gather(LayerNormalization(Neg(x), axis=norm_axis), index, gather_axis).

    `index` is a numpy array (an initializer) or a shape (a graph input named
    "index"). With `keep_norm` the normalized tensor is a graph output too.
    """
    tp = np_to_onnx_type(dtype)
    normalized = shape[norm_axis % len(shape) :]
    scale = _RNG.uniform(0.5, 1.5, normalized).astype(dtype)
    inits = [numpy_helper.from_array(scale, "scale")]
    norm_inputs = ["n", "scale"]
    if bias:
        inits.append(
            numpy_helper.from_array(
                _RNG.uniform(-0.5, 0.5, normalized).astype(dtype), "bias"
            )
        )
        norm_inputs.append("bias")
    inputs = [helper.make_tensor_value_info("x", tp, shape)]
    if isinstance(index, np.ndarray):
        inits.append(numpy_helper.from_array(index, "index"))
        index_shape = index.shape
    else:
        inputs.append(helper.make_tensor_value_info("index", TensorProto.INT64, index))
        index_shape = index
    nodes = [
        helper.make_node("Neg", ["x"], ["n"]),
        helper.make_node(
            "LayerNormalization", norm_inputs, ["ln"], axis=norm_axis, epsilon=1e-5
        ),
        helper.make_node("Gather", ["ln", "index"], ["y"], axis=gather_axis),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "y", tp, _gathered_shape(shape, gather_axis, index_shape)
        )
    ]
    if keep_norm:
        outputs.append(helper.make_tensor_value_info("ln", tp, shape))
    return make_model_from_nodes(nodes, inputs, outputs, initializers=inits, opset=18)


def _input(dtype, shape):
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


class TestGatherBeforeLayerNorm:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("bias", [True, False])
    def test_class_token(self, model_runner, dtype, bias):
        shape = [2, 50, 192]
        model = _model(dtype, shape, -1, 1, np.array(0, np.int64), bias=bias)
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_class_token_of_large_norm(self, model_runner, dtype):
        """2^20 elements and more: the size from which the gather moves in
        front of the norm (the smaller cases here keep their order)."""
        shape = [8, 197, 768]
        model = _model(dtype, shape, -1, 1, np.array(0, np.int64))
        actual, expected = model_runner.run_sample(model, [_input(dtype, shape)])
        compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])

    @pytest.mark.parametrize(
        "index",
        [
            np.array(-1, np.int64),
            np.array([0, 7, 49], np.int64),
            np.array([[3], [5]], np.int64),
        ],
        ids=["last", "three", "matrix"],
    )
    def test_constant_indices(self, model_runner, index):
        shape = [2, 50, 192]
        model = _model(np.float32, shape, -1, 1, index)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    def test_runtime_indices(self, model_runner):
        shape = [2, 50, 192]
        model = _model(np.float32, shape, -1, 1, [4])
        index = _RNG.integers(0, 50, [4]).astype(np.int64)
        actual, expected = model_runner.run_sample(
            model, [_input(np.float32, shape), index]
        )
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "norm_axis,gather_axis", [(-1, 0), (2, 1), (2, 0), (-2, 1)]
    )
    def test_axes(self, model_runner, norm_axis, gather_axis):
        shape = [3, 10, 6, 32]
        model = _model(np.float32, shape, norm_axis, gather_axis, np.array(1, np.int64))
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    def test_gather_along_normalized_axis(self, model_runner):
        """The Gather picks elements of normalized rows: the order stays."""
        shape = [2, 50, 192]
        model = _model(np.float32, shape, -1, 2, np.array([0, 100], np.int64))
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    def test_norm_is_an_output_too(self, model_runner):
        """The normalized tensor has another reader: the order stays."""
        shape = [2, 50, 192]
        model = _model(np.float32, shape, -1, 1, np.array(0, np.int64), keep_norm=True)
        actual, expected = model_runner.run_sample(model, [_input(np.float32, shape)])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

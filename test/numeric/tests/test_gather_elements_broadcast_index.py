#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""GatherElements whose indices are one index vector broadcast to the data.

The canonicalizer turns it into a Gather with the vector
(lib/Dialect/Hip/IR/HipGatherElementsCanonicalize.cpp). The models whose indices
differ along another axis, or do not span the data, stay a GatherElements.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(3301)


def _model(dtype, index_dtype, data_shape, index_shape, target_shape, axis, *, tile):
    """Abs(GatherElements(Neg(x), broadcast(idx), axis)).

    `idx` is a graph input of `index_shape`, broadcast to `target_shape` by an
    Expand, or by a Tile with the matching repeats when `tile` is set.
    """
    tp = np_to_onnx_type(dtype)
    nodes = [helper.make_node("Neg", ["x"], ["n"])]
    if tile:
        repeats = [t // s for t, s in zip(target_shape, index_shape)]
        inits = [numpy_helper.from_array(np.array(repeats, np.int64), "repeats")]
        nodes.append(helper.make_node("Tile", ["idx", "repeats"], ["i"]))
    else:
        inits = [numpy_helper.from_array(np.array(target_shape, np.int64), "shape")]
        nodes.append(helper.make_node("Expand", ["idx", "shape"], ["i"]))
    nodes.append(helper.make_node("GatherElements", ["n", "i"], ["g"], axis=axis))
    nodes.append(helper.make_node("Abs", ["g"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("x", tp, data_shape),
            helper.make_tensor_value_info(
                "idx", np_to_onnx_type(index_dtype), index_shape
            ),
        ],
        [helper.make_tensor_value_info("y", tp, target_shape)],
        initializers=inits,
        opset=18,
    )


def _data(dtype, shape):
    if np.issubdtype(dtype, np.integer):
        return _RNG.integers(-1000, 1000, shape).astype(dtype)
    return _RNG.uniform(-2.0, 2.0, shape).astype(dtype)


def _index(index_dtype, shape, extent, negative=False):
    low = -extent if negative else 0
    return _RNG.integers(low, extent, shape).astype(index_dtype)


def _vector_shape(rank, axis, count):
    shape = [1] * rank
    shape[axis] = count
    return shape


class TestGatherElementsBroadcastIndex:
    @pytest.mark.parametrize("axis", [0, 1, 2, -1])
    @pytest.mark.parametrize("tile", [False, True])
    def test_axis(self, model_runner, axis, tile):
        data_shape = [4, 12, 16]
        rank = len(data_shape)
        target = list(data_shape)
        target[axis] = 5
        index_shape = _vector_shape(rank, axis, 5)
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=tile
        )
        feeds = [
            _data(np.float32, data_shape),
            _index(np.int64, index_shape, data_shape[axis]),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int64])
    @pytest.mark.parametrize("index_dtype", [np.int64, np.int32])
    def test_dtypes(self, model_runner, dtype, index_dtype):
        data_shape, axis = [3, 32, 8], 1
        target = [3, 40, 8]
        index_shape = [1, 40, 1]
        model = _model(
            dtype, index_dtype, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [_data(dtype, data_shape), _index(index_dtype, index_shape, 32)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_negative_indices(self, model_runner):
        data_shape, axis = [3, 32, 8], 1
        target, index_shape = [3, 16, 8], [1, 16, 1]
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [
            _data(np.float32, data_shape),
            _index(np.int64, index_shape, 32, negative=True),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_rank1_vector_last_axis(self, model_runner):
        """A rank-1 index vector broadcasts along the leading axes."""
        data_shape, axis = [6, 32], 1
        target, index_shape = [6, 9], [9]
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [_data(np.float32, data_shape), _index(np.int64, index_shape, 32)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_indices_per_row(self, model_runner):
        """Each row of axis 0 has its own indices: stays a GatherElements."""
        data_shape, axis = [4, 12, 16], 1
        target, index_shape = [4, 5, 16], [4, 5, 1]
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [_data(np.float32, data_shape), _index(np.int64, index_shape, 12)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_indices_do_not_span_data(self, model_runner):
        """The indices cover 8 of 16 columns: stays a GatherElements."""
        data_shape, axis = [4, 12, 16], 1
        target, index_shape = [4, 5, 8], [1, 5, 1]
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [_data(np.float32, data_shape), _index(np.int64, index_shape, 12)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_single_index_along_axis(self, model_runner):
        """One index repeated along the gather axis: stays a GatherElements."""
        data_shape, axis = [4, 12, 16], 1
        target, index_shape = [4, 5, 16], [1, 1, 1]
        model = _model(
            np.float32, np.int64, data_shape, index_shape, target, axis, tile=False
        )
        feeds = [_data(np.float32, data_shape), _index(np.int64, index_shape, 12)]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

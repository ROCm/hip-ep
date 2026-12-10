#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A layout change written as Split, Unsqueeze, Concat, Transpose, Reshape.

hip-recognize-permutation follows which input element each output element is
and replaces the group by one transpose
(lib/Dialect/Hip/Transforms/RecognizePermutation.cpp). The groups here are one
NCHW -> NHWC transpose of a convolution result, as an exporter writes it, and
two groups that are not one transpose. A permutation only copies, so the
output of the group alone matches exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(4711)


def _model(dtype, shape, groups, order, with_conv):
    """Split(x, `groups` pieces on axis 1) -> Unsqueeze(axis 2) -> Concat in
    `order` on axis 2 -> Transpose [0, 3, 4, 2, 1] -> Reshape to
    [N, H, W, C]. With `with_conv` a 1x1 Conv produces the split tensor."""
    tp = np_to_onnx_type(dtype)
    n, c, h, w = shape
    piece = c // groups
    inits = [numpy_helper.from_array(np.array([2], np.int64), "axis2")]
    nodes = []
    source = "x"
    if with_conv:
        inits.append(
            numpy_helper.from_array(
                _RNG.uniform(-0.3, 0.3, [c, c, 1, 1]).astype(dtype), "wc"
            )
        )
        nodes.append(helper.make_node("Conv", ["x", "wc"], ["cv"]))
        source = "cv"
    inits.append(numpy_helper.from_array(np.array([piece] * groups, np.int64), "split"))
    pieces = [f"p{i}" for i in range(groups)]
    nodes.append(helper.make_node("Split", [source, "split"], pieces, axis=1))
    for i in range(groups):
        nodes.append(helper.make_node("Unsqueeze", [pieces[i], "axis2"], [f"u{i}"]))
    nodes.append(helper.make_node("Concat", [f"u{i}" for i in order], ["cat"], axis=2))
    nodes.append(helper.make_node("Transpose", ["cat"], ["t"], perm=[0, 3, 4, 2, 1]))
    inits.append(numpy_helper.from_array(np.array([n, h, w, c], np.int64), "shape"))
    nodes.append(helper.make_node("Reshape", ["t", "shape"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, [n, h, w, c])],
        initializers=inits,
        opset=18,
    )


class TestSplitStackTranspose:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "shape,groups",
        [([1, 96, 16, 16], 8), ([2, 12, 5, 7], 3), ([1, 8, 9, 4], 8)],
        ids=["8x12", "batch2_3x4", "8x1"],
    )
    def test_layout_change(self, model_runner, dtype, shape, groups):
        """The pieces in order: one NCHW -> NHWC transpose."""
        model = _model(dtype, shape, groups, range(groups), with_conv=False)
        x = _RNG.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_after_conv(self, model_runner, dtype):
        """The layout change of a convolution result, as at the output of an
        image model."""
        shape = [1, 48, 32, 32]
        model = _model(dtype, shape, 8, range(8), with_conv=True)
        x = _RNG.uniform(-1.0, 1.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    def test_pieces_reordered(self, model_runner):
        """The pieces in another order: not one transpose, kept as written."""
        shape = [1, 12, 5, 7]
        model = _model(np.float32, shape, 3, [2, 0, 1], with_conv=False)
        x = _RNG.uniform(-2.0, 2.0, shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

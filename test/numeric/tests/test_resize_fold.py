#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Resize to the input's own extents.

ONNX Runtime copies the input of such a Resize, whatever the mode and the
scales are. The compiler forwards the input (ResizeConversion.cpp, and
lib/Dialect/Hip/IR/HipResizeCanonicalize.cpp for a hip.resize that Upsample
lowers to), so no kernel runs for it. The Resize sits between two ops that
compute, so each model has an output that only the forwarded value can
produce.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(911)
_SHAPE = [1, 4, 6, 5]


def _resize_scales(src, dst, scales, mode, coord):
    node = helper.make_node(
        "Resize",
        [src, "", "scales"],
        [dst],
        mode=mode,
        coordinate_transformation_mode=coord,
    )
    return node, numpy_helper.from_array(np.array(scales, np.float32), "scales")


def _resize_sizes(src, dst, mode, coord):
    node = helper.make_node(
        "Resize",
        [src, "", "", "sizes"],
        [dst],
        mode=mode,
        coordinate_transformation_mode=coord,
    )
    return node, numpy_helper.from_array(np.array(_SHAPE, np.int64), "sizes")


def _model(dtype, resize, computing=True):
    """Abs -> Resize -> Neg, or the Resize alone from input to output."""
    tp = np_to_onnx_type(dtype)
    if computing:
        node, init = resize("a", "m")
        nodes = [
            helper.make_node("Abs", ["x"], ["a"]),
            node,
            helper.make_node("Neg", ["m"], ["y"]),
        ]
    else:
        node, init = resize("x", "y")
        nodes = [node]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, _SHAPE)],
        [helper.make_tensor_value_info("y", tp, _SHAPE)],
        initializers=[init],
        opset=18,
    )


def _input(dtype):
    return _RNG.uniform(-2.0, 2.0, _SHAPE).astype(dtype)


_MODES = [
    ("linear", "half_pixel"),
    ("linear", "pytorch_half_pixel"),
    ("linear", "asymmetric"),
    ("linear", "align_corners"),
    ("nearest", "asymmetric"),
    ("nearest", "half_pixel"),
]


class TestResizeToOwnExtents:
    @pytest.mark.parametrize("mode,coord", _MODES)
    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    def test_scales_of_one(self, model_runner, mode, coord, dtype):
        model = _model(dtype, lambda s, d: _resize_scales(s, d, [1.0] * 4, mode, coord))
        actual, expected = model_runner.run_sample(model, [_input(dtype)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("mode,coord", _MODES)
    def test_sizes_of_the_input(self, model_runner, mode, coord):
        model = _model(np.float32, lambda s, d: _resize_sizes(s, d, mode, coord))
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_alone(self, model_runner):
        """The graph output is the graph input."""
        model = _model(
            np.float32,
            lambda s, d: _resize_scales(s, d, [1.0] * 4, "linear", "half_pixel"),
            computing=False,
        )
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_fractional_scales(self, model_runner):
        """floor(6 * 1.1) is 6 and floor(5 * 1.1) is 5: still a copy."""
        model = _model(
            np.float32,
            lambda s, d: _resize_scales(
                s, d, [1.0, 1.0, 1.1, 1.1], "linear", "half_pixel"
            ),
        )
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_cubic(self, model_runner):
        """A mode the kernel does not implement is a copy as well."""
        model = _model(
            np.float32,
            lambda s, d: _resize_scales(s, d, [1.0] * 4, "cubic", "half_pixel"),
        )
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_upsample(self, model_runner):
        """The deprecated Upsample with scales of 1 (opset 9)."""
        tp = np_to_onnx_type(np.float32)
        scales = numpy_helper.from_array(np.ones(4, np.float32), "scales")
        model = make_model_from_nodes(
            [
                helper.make_node("Abs", ["x"], ["a"]),
                helper.make_node("Upsample", ["a", "scales"], ["m"], mode="nearest"),
                helper.make_node("Neg", ["m"], ["y"]),
            ],
            [helper.make_tensor_value_info("x", tp, _SHAPE)],
            [helper.make_tensor_value_info("y", tp, _SHAPE)],
            initializers=[scales],
            opset=9,
        )
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

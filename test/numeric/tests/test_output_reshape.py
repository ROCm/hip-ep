#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Regression tests for graph outputs returned through rank-reducing Reshape.

A dynamic internal compute buffer returned through a rank-reducing Reshape must
report the reshaped ABI shape to ORT rather than the internal compute shape.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_F32 = TensorProto.FLOAT


def _make_reshape_output_model(target_shape: list[int], output_dims: list[int | str]):
    """Build [1, 8, H, W] -> Relu -> Transpose(0, 2, 3, 1) -> Reshape -> Y."""
    x = helper.make_tensor_value_info("X", _F32, [1, 8, "H", "W"])
    y = helper.make_tensor_value_info("Y", _F32, output_dims)
    shape_init = numpy_helper.from_array(
        np.array(target_shape, dtype=np.int64), name="target_shape"
    )
    nodes = [
        helper.make_node("Relu", ["X"], ["relu_out"]),
        helper.make_node("Transpose", ["relu_out"], ["trans_out"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["trans_out", "target_shape"], ["Y"]),
    ]
    model = make_model_from_nodes(nodes, [x], [y], initializers=[shape_init])
    model.ir_version = min(model.ir_version, 10)
    return model


class TestOutputReshape:
    def test_dynamic_compute_static_reshape_output(self, model_runner):
        # Dynamic 4D internal buffer (?x?x?x8) reshaped to static 2D (64, 4).
        # Exercises the zero-copy static abi_shape path; fails before the fix
        # because ORT receives the 4D internal shape (1, 4, 8, 8).
        model = _make_reshape_output_model([64, 4], [64, 4])
        rng = np.random.default_rng(625914)
        x = rng.standard_normal((1, 8, 4, 8)).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected)

    @pytest.mark.parametrize("h,w", [(4, 8), (2, 6)])
    def test_dynamic_compute_dynamic_reshape_output(self, model_runner, h, w):
        # Dynamic 4D internal buffer reshaped to dynamic 2D (-1, 4).
        # Exercises the NeedsCopy fallback when the returned shape is dynamic.
        model = _make_reshape_output_model([-1, 4], ["M", 4])
        rng = np.random.default_rng(625914 + h * 10 + w)
        x = rng.standard_normal((1, 8, h, w)).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected)

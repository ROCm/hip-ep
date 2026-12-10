#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""PRelu whose constant slope is one value for every element.

The canonicalizer turns it into a LeakyRelu with that value as alpha
(lib/Dialect/Hip/IR/HipPReluCanonicalize.cpp) wherever it still sees the slope as
an inline constant. Both ops multiply a negative element by the same slope in
the same precision, so the result is exact either way; a PRelu with a slope
per channel stays a PRelu.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(937)
_SHAPE = [1, 4, 6, 5]


def _model(dtype, slope):
    tp = np_to_onnx_type(dtype)
    return make_model_from_nodes(
        [helper.make_node("PRelu", ["x", "slope"], ["y"])],
        [helper.make_tensor_value_info("x", tp, _SHAPE)],
        [helper.make_tensor_value_info("y", tp, _SHAPE)],
        initializers=[numpy_helper.from_array(slope.astype(dtype), "slope")],
        opset=16,
    )


def _input(dtype):
    return _RNG.uniform(-2.0, 2.0, _SHAPE).astype(dtype)


_UNIFORM = {
    "scalar": np.full([], 0.25),
    "per_channel": np.full([4, 1, 1], 0.2),
    "last_axis": np.full([5], -0.75),
    "full_shape": np.full(_SHAPE, 0.01),
}


class TestPReluUniformSlope:
    @pytest.mark.parametrize("name", sorted(_UNIFORM))
    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    def test_uniform(self, model_runner, name, dtype):
        model = _model(dtype, _UNIFORM[name])
        actual, expected = model_runner.run_sample(model, [_input(dtype)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    def test_slope_per_channel(self, model_runner, dtype):
        slope = np.array([0.1, 0.25, 0.5, -0.3]).reshape(4, 1, 1)
        model = _model(dtype, slope)
        actual, expected = model_runner.run_sample(model, [_input(dtype)])
        compare_outputs(actual, expected, atol=0, rtol=0)

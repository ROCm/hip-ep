#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for onnx.Expand against the ORT CPU reference."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


class TestExpand:
    @pytest.mark.parametrize("length", [2, 4], ids=["padded", "full"])
    def test_pad_to_fixed_length(self, model_runner, length):
        """X padded with zeros to four elements by a runtime-sized Expand.

        When X already has four elements the Expand has an empty output, as in
        a detection postprocessor that pads its selected boxes up to the
        maximum count and has selected the maximum."""
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N"])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
        initializers = [
            numpy_helper.from_array(np.array([4], dtype=np.int64), "limit"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
        ]
        nodes = [
            helper.make_node("Shape", ["X"], ["length"]),
            helper.make_node("Sub", ["limit", "length"], ["pad_length"]),
            helper.make_node("Expand", ["zero", "pad_length"], ["pad"]),
            helper.make_node("Concat", ["X", "pad"], ["Y"], axis=0),
        ]
        model = make_model_from_nodes(nodes, [x], [y], initializers=initializers)
        data = np.arange(1, length + 1, dtype=np.float32)
        actual, expected = model_runner.run_sample(model, [data])
        compare_outputs(actual, expected, atol=0)
        assert actual[0].shape == (4,)

    def test_empty_input_and_output(self, model_runner):
        """An empty input broadcast to an empty output of runtime shape."""
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 1])
        shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", "K"])
        node = helper.make_node("Expand", ["X", "shape"], ["Y"])
        model = make_model_from_nodes([node], [x, shape], [y])
        actual, expected = model_runner.run_sample(
            model,
            [np.zeros((0, 1), dtype=np.float32), np.array([0, 3], dtype=np.int64)],
        )
        assert actual[0].shape == expected[0].shape == (0, 3)

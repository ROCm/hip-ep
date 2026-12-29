#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for onnx.Range against the ORT CPU reference."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


class TestRange:
    @pytest.mark.parametrize(
        "dtype,onnx_type",
        [(np.int64, TensorProto.INT64), (np.float32, TensorProto.FLOAT)],
    )
    @pytest.mark.parametrize("limit", [9, 3], ids=["nonempty", "empty"])
    def test_runtime_bounds(self, model_runner, dtype, onnx_type, limit):
        """Range over runtime scalars; with start == limit the output is empty."""
        inputs = [
            helper.make_tensor_value_info(name, onnx_type, [])
            for name in ("start", "limit", "delta")
        ]
        y = helper.make_tensor_value_info("Y", onnx_type, ["N"])
        node = helper.make_node("Range", ["start", "limit", "delta"], ["Y"])
        model = make_model_from_nodes([node], inputs, [y])
        feeds = [np.array(v, dtype=dtype) for v in (3, limit, 2)]
        actual, expected = model_runner.run_sample(model, feeds)
        assert actual[0].shape == expected[0].shape
        if expected[0].size:
            compare_outputs(actual, expected, atol=0)

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

import numpy as np
import pytest
from framework.onnx_utils import make_model_from_nodes
from onnx import TensorProto, helper, numpy_helper


@pytest.mark.parametrize("rank", [2, 4])
@pytest.mark.parametrize("with_view", [False, True])
def test_shape_output_repeated_dimensions(model_runner, rank, with_view):
    nodes = [helper.make_node("Shape", ["x"], ["shape"])]
    inputs = [
        helper.make_tensor_value_info(
            "x", TensorProto.FLOAT, [f"d{i}" for i in range(rank)]
        )
    ]
    outputs = [helper.make_tensor_value_info("shape", TensorProto.INT64, [rank])]
    initializers = []
    if with_view:
        initializers.append(
            numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")
        )
        nodes.append(helper.make_node("Unsqueeze", ["shape", "axes"], ["view"]))
        outputs.append(
            helper.make_tensor_value_info("view", TensorProto.INT64, [1, rank])
        )
    model = make_model_from_nodes(nodes, inputs, outputs, initializers=initializers)
    path = model_runner._next_subdir() / "model.onnx"
    path.write_bytes(model.SerializeToString())
    session = model_runner.backend.create_session(str(path))
    for first, second in [(1, 16), (2, 17), (1, 1)]:
        shape = [first, second, *range(2, rank)]
        actual = session.run(None, {"x": np.ones(shape, dtype=np.float32)})
        expected = np.array(shape, dtype=np.int64)
        np.testing.assert_array_equal(actual[0], expected)
        if with_view:
            np.testing.assert_array_equal(actual[1], expected[None])

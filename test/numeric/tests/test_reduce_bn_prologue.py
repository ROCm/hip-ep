#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""ReduceSum / ReduceMean over a short axis and BatchNormalization ahead of a
convolution.

On the rocMLIR path the reduce becomes adds of slices and the batch norm a
per-channel mul and add, and both run in the convolution's prologue. The graph
is a [1, 2, C, H, W] tensor summed over its axis of two, then
BatchNormalization, Relu and a 1x1 convolution.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _model(reduce_op, parts, channels, hw, out_channels, keepdims, seed):
    rng = np.random.default_rng(seed)
    x_shape = [1, parts, channels, hw, hw]
    inits = [
        numpy_helper.from_array(np.array([1], np.int64), "axes"),
        numpy_helper.from_array(
            rng.uniform(0.5, 1.5, channels).astype(np.float32), "scale"
        ),
        numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, channels).astype(np.float32), "B"
        ),
        numpy_helper.from_array(
            rng.uniform(-0.2, 0.2, channels).astype(np.float32), "mean"
        ),
        numpy_helper.from_array(
            rng.uniform(0.5, 2.0, channels).astype(np.float32), "var"
        ),
        numpy_helper.from_array(
            (rng.standard_normal((out_channels, channels, 1, 1)) * 0.3).astype(
                np.float32
            ),
            "w",
        ),
    ]
    nodes = [helper.make_node(reduce_op, ["x", "axes"], ["r"], keepdims=keepdims)]
    if keepdims:
        inits.append(
            numpy_helper.from_array(np.array([1, channels, hw, hw], np.int64), "shape4")
        )
        nodes.append(helper.make_node("Reshape", ["r", "shape4"], ["r4"]))
        src = "r4"
    else:
        src = "r"
    nodes += [
        helper.make_node(
            "BatchNormalization",
            [src, "scale", "B", "mean", "var"],
            ["n"],
            epsilon=1e-5,
        ),
        helper.make_node("Relu", ["n"], ["a"]),
        helper.make_node("Conv", ["a", "w"], ["y"], kernel_shape=[1, 1]),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT, [1, out_channels, hw, hw]
            )
        ],
        initializers=inits,
        opset=18,
    )
    return model, x_shape


class TestShortReduceBatchNormPrologue:
    @pytest.mark.parametrize(
        "reduce_op,parts,keepdims",
        [
            ("ReduceSum", 2, 0),
            ("ReduceMean", 3, 0),
            ("ReduceSum", 4, 1),
        ],
    )
    def test_reduce_bn_relu_conv(self, model_runner, reduce_op, parts, keepdims):
        model, x_shape = _model(reduce_op, parts, 8, 32, 24, keepdims, seed=808 + parts)
        rng = np.random.default_rng(909 + parts)
        x = rng.standard_normal(x_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    def test_batch_norm_alone(self, model_runner):
        """A batch norm no convolution can absorb runs as mul and add."""
        rng = np.random.default_rng(910)
        c = 6
        inits = [
            numpy_helper.from_array(
                rng.uniform(0.5, 1.5, c).astype(np.float32), "scale"
            ),
            numpy_helper.from_array(rng.uniform(-0.5, 0.5, c).astype(np.float32), "B"),
            numpy_helper.from_array(
                rng.uniform(-0.2, 0.2, c).astype(np.float32), "mean"
            ),
            numpy_helper.from_array(rng.uniform(0.5, 2.0, c).astype(np.float32), "var"),
        ]
        node = helper.make_node(
            "BatchNormalization",
            ["x", "scale", "B", "mean", "var"],
            ["y"],
            epsilon=1e-3,
        )
        shape = [2, c, 9, 7]
        model = make_model_from_nodes(
            [node],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
            initializers=inits,
            opset=15,
        )
        x = rng.standard_normal(shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

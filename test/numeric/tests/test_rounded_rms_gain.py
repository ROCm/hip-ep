#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Primitive FP32 RMS -> FP16 round -> learned FP16 gain, not late rounding."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes


@pytest.mark.parametrize("rows", [1, 19])
def test_rounded_rms_gain(model_runner, rows):
    fp16, fp32 = TensorProto.FLOAT16, TensorProto.FLOAT
    shape = [rows, 64]
    row, col = np.indices(shape)
    factors = np.array([1, 0, 4096, 2**-24], np.float32)
    x = (((5 * col + 3 * row) % 17 - 8) * factors[row % 4]).astype(np.float16)
    gain = np.resize(np.array([0, -0.0, 0.75, -1.375, 1.3, -1.7], np.float16), 64)
    eps = np.array(1e-6, np.float32)
    node = helper.make_node
    model = make_model_from_nodes(
        [
            node("Cast", ["x"], ["a"], to=fp32),
            node("Pow", ["a", "two"], ["p"]),
            node("ReduceMean", ["p"], ["m"], axes=[-1], keepdims=1),
            node("Add", ["m", "eps"], ["e"]),
            node("Sqrt", ["e"], ["s"]),
            node("Div", ["a", "s"], ["n"]),
            node("Cast", ["n"], ["h"], to=fp16),
            node("Mul", ["h", "gain"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", fp16, shape)],
        [helper.make_tensor_value_info("y", fp16, shape)],
        initializers=[
            numpy_helper.from_array(np.array(2, np.float32), "two"),
            numpy_helper.from_array(eps, "eps"),
            numpy_helper.from_array(gain, "gain"),
        ],
    )
    # Each row has one common power-of-two factor and small integer mantissas:
    # its FP32 sum is exact regardless of the order of the reduction.
    wide = x.astype(np.float32)
    normalized = wide / np.sqrt(np.mean(wide**2, axis=-1, keepdims=True) + eps)
    early = normalized.astype(np.float16) * gain
    late = (normalized * gain).astype(np.float16)
    assert early[0, 3] == -1.9609375 and late[0, 3] == -1.9599609375
    actual, _ = model_runner.run_sample(model, [x])
    np.testing.assert_array_equal(actual[0].view(np.uint16), early.view(np.uint16))

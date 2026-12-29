#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pow whose exponent is a DequantizeLinear of scalar constants.

A QDQ model stores the exponent as a quantized scalar. The conversion folds
the dequantize into the constant exponent Pow needs
(PowDequantizedExponentFold in lib/Conversion/OnnxToHip/PowerConversion.cpp);
without the fold such a Pow is not converted. The exponent is
(q - zero_point) * scale.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(1447)


def _model(shape, code, scale, zero_point):
    """Pow(Abs(x) + 0.5, DequantizeLinear(code, scale, zero_point)).

    `code` and `zero_point` are numpy integer scalars of the quantized type;
    `zero_point` may be None.
    """
    inits = [
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.asarray(code), "q"),
        numpy_helper.from_array(np.array(scale, np.float32), "scale"),
    ]
    dq_inputs = ["q", "scale"]
    if zero_point is not None:
        inits.append(numpy_helper.from_array(np.asarray(zero_point), "zp"))
        dq_inputs.append("zp")
    nodes = [
        helper.make_node("Abs", ["x"], ["a"]),
        helper.make_node("Add", ["a", "half"], ["base"]),
        helper.make_node("DequantizeLinear", dq_inputs, ["e"]),
        helper.make_node("Pow", ["base", "e"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        initializers=inits,
        opset=18,
    )


class TestPowDequantizedExponent:
    @pytest.mark.parametrize(
        "code,scale,zero_point",
        [
            (np.uint8(4), 0.5, np.uint8(0)),  # 2: x * x
            (np.uint8(131), 1.0, np.uint8(128)),  # 3: x * x * x
            (np.uint8(1), 0.5, None),  # 0.5: sqrt
            (np.int8(-4), 0.25, np.int8(0)),  # -1: reciprocal
            (np.int8(-2), 0.25, None),  # -0.5: 1 / sqrt
            (np.uint8(200), 0.2, np.uint8(189)),  # 2.2: the pow kernel
            (np.int8(-100), 0.1, np.int8(-117)),  # 1.7: the pow kernel
            (np.uint8(1), 1.0, np.uint8(0)),  # 1: the base itself
        ],
        ids=["two", "three", "half", "minus_one", "minus_half", "2p2", "1p7", "one"],
    )
    def test_exponent(self, model_runner, code, scale, zero_point):
        shape = [4, 8, 6]
        model = _model(shape, code, scale, zero_point)
        x = _RNG.uniform(-2.0, 2.0, shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

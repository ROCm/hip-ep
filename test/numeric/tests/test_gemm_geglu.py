#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric coverage for a biased Gemm feeding GEGLU (hip.gemm_geglu)."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _make_gemm_geglu_model(rows, k, hidden, weight, bias):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [rows, k])
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT16, [rows, hidden]
    )
    initializers = [
        _const("weight", weight),
        _const("bias", bias),
        _const("zero", np.array([0], np.int64)),
        _const("hidden", np.array([hidden], np.int64)),
        _const("two_hidden", np.array([2 * hidden], np.int64)),
        _const("axis", np.array([-1], np.int64)),
        _const("sqrt2", np.array(np.sqrt(2.0), np.float16)),
        _const("one", np.array(1.0, np.float16)),
        _const("half", np.array(0.5, np.float16)),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "weight", "bias"], ["projection"]),
        helper.make_node("Slice", ["projection", "zero", "hidden", "axis"], ["value"]),
        helper.make_node(
            "Slice", ["projection", "hidden", "two_hidden", "axis"], ["gate"]
        ),
        helper.make_node("Div", ["gate", "sqrt2"], ["scaled_gate"]),
        helper.make_node("Erf", ["scaled_gate"], ["erf_gate"]),
        helper.make_node("Add", ["erf_gate", "one"], ["one_plus_erf"]),
        helper.make_node("Mul", ["gate", "one_plus_erf"], ["gate_times_erf"]),
        helper.make_node("Mul", ["gate_times_erf", "half"], ["gelu_gate"]),
        helper.make_node("Mul", ["value", "gelu_gate"], ["output"]),
    ]
    return make_model_from_nodes(nodes, [x], [output], initializers=initializers)


class TestGemmGeglu:
    @pytest.mark.parametrize(
        "rows,k,hidden",
        [
            # Shapes the fused kernel takes, including a partial last row tile.
            pytest.param(512, 320, 128, id="fused-512x320x128"),
            pytest.param(300, 64, 64, id="fused-row-tail-300"),
            pytest.param(1024, 640, 256, id="fused-1024x640x256"),
            # Below one row tile: GEMM into the session workspace, then GEGLU.
            pytest.param(128, 1280, 320, id="pair-small-rows"),
            # K and H off the fused tile keep hip.gemm + hip.geglu.
            pytest.param(64, 48, 40, id="unfused-off-tile"),
        ],
    )
    def test_shapes(self, model_runner, rows, k, hidden):
        rng = np.random.default_rng(7)
        weight = (rng.standard_normal((k, 2 * hidden)) / np.sqrt(k)).astype(np.float16)
        bias = (rng.standard_normal(2 * hidden) * 0.1).astype(np.float16)
        model = _make_gemm_geglu_model(rows, k, hidden, weight, bias)
        x = rng.standard_normal((rows, k)).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=3e-2, rtol=2e-2)

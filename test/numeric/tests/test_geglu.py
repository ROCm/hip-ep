#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric coverage for the GEGLU frontend-to-runtime path."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _make_geglu_model(rows, hidden, onnx_dtype, numpy_dtype, batch=2):
    projection = helper.make_tensor_value_info(
        "projection", onnx_dtype, [batch, rows, 2 * hidden]
    )
    output = helper.make_tensor_value_info("output", onnx_dtype, [batch, rows, hidden])
    initializers = [
        _const("zero", np.array([0], np.int64)),
        _const("hidden", np.array([hidden], np.int64)),
        _const("two_hidden", np.array([2 * hidden], np.int64)),
        _const("axis", np.array([-1], np.int64)),
        _const("sqrt2", np.array(np.sqrt(2.0), numpy_dtype)),
        _const("one", np.array(1.0, numpy_dtype)),
        _const("half", np.array(0.5, numpy_dtype)),
    ]
    nodes = [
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
    return make_model_from_nodes(
        nodes, [projection], [output], initializers=initializers
    )


class TestGeglu:
    @pytest.mark.parametrize(
        "rows,hidden,onnx_dtype,numpy_dtype",
        [
            pytest.param(256, 320, TensorProto.FLOAT16, np.float16, id="f16-small-320"),
            pytest.param(64, 640, TensorProto.FLOAT16, np.float16, id="f16-small-640"),
            pytest.param(
                16, 1280, TensorProto.FLOAT16, np.float16, id="f16-small-1280"
            ),
            pytest.param(2, 17, TensorProto.FLOAT16, np.float16, id="f16-scalar-17"),
            # [2, 4096, 2560] flattens to the 8192 x 1280 GEGLU shape.
            pytest.param(
                4096,
                1280,
                TensorProto.FLOAT16,
                np.float16,
                id="f16-8192x1280",
            ),
            pytest.param(32, 64, TensorProto.FLOAT, np.float32, id="f32-small"),
            pytest.param(2, 17, TensorProto.FLOAT, np.float32, id="f32-scalar-17"),
        ],
    )
    def test_shapes(self, model_runner, rows, hidden, onnx_dtype, numpy_dtype):
        model = _make_geglu_model(rows, hidden, onnx_dtype, numpy_dtype)
        rng = np.random.default_rng(12)
        projection = (rng.standard_normal((2, rows, 2 * hidden)) * 2).astype(
            numpy_dtype
        )
        actual, expected = model_runner.run_sample(model, [projection])
        if numpy_dtype == np.float16:
            compare_outputs(actual, expected, atol=2e-2, rtol=1e-2)
        else:
            compare_outputs(actual, expected, atol=2e-5, rtol=2e-5)

    def test_empty_dynamic_batch(self, model_runner):
        """A dynamic leading dimension of zero runs GEGLU over no rows."""
        model = _make_geglu_model(16, 320, TensorProto.FLOAT16, np.float16, "batch")
        projection = np.empty((0, 16, 640), dtype=np.float16)
        actual, expected = model_runner.run_sample(model, [projection])
        assert actual[0].shape == (0, 16, 320)
        compare_outputs(actual, expected, atol=0)

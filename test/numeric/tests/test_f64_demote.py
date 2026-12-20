#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric GPU-vs-CPU test for simplify-onnx f64 -> f32 demotion.

Exercises a mixed-precision RMS-style normalization that casts fp16 to fp64,
squares, reduces, divides by sqrt(mean + eps), and casts back to fp16. Because
there is no Sub(x, mean), FoldLayerNorm does not swallow the chain, so GPU
execution relies on simplify-onnx demoting the internal f64 region to f32.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_f16_via_f64_norm_model(shape: list[int]):
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT16, shape)
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, shape)

    two = numpy_helper.from_array(np.array(2.0, dtype=np.float64), name="two")
    eps = numpy_helper.from_array(
        np.array([1e-5], dtype=np.float64), name="eps"
    )
    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes")

    nodes = [
        helper.make_node("Cast", ["X"], ["xd"], to=TensorProto.DOUBLE),
        helper.make_node("Pow", ["xd", "two"], ["sq"]),
        helper.make_node("ReduceMean", ["sq", "axes"], ["var"], keepdims=1),
        helper.make_node("Add", ["var", "eps"], ["ve"]),
        helper.make_node("Sqrt", ["ve"], ["sd"]),
        helper.make_node("Div", ["xd", "sd"], ["dv"]),
        helper.make_node("Cast", ["dv"], ["Y"], to=TensorProto.FLOAT16),
    ]
    return make_model_from_nodes(
        nodes, [X], [Y], initializers=[two, eps, axes], opset=18
    )


@pytest.mark.parametrize("shape", [[2, 64], [4, 128]])
def test_f16_via_f64_norm_demote(model_runner, shape):
    model = _make_f16_via_f64_norm_model(shape)
    rng = np.random.default_rng(42)
    x = rng.standard_normal(shape).astype(np.float16)

    gpu_out, cpu_out = model_runner.run_sample(model, [x], reference="cpu")
    compare_outputs(gpu_out, cpu_out, rtol=1e-2, atol=1e-2)

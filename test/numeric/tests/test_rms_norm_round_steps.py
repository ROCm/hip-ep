#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""An fp32 RMS norm chain fused by hip-fold-layer-norm keeps its bits.

The reference is the same chain on the same GPU, cut after the ReduceMean into
two models so that it cannot fuse. The rows are dynamic, as in an LLM decoder:
a fully static chain sums through hip.reduce_product, in another order.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_F16, _F32 = TensorProto.FLOAT16, TensorProto.FLOAT


def _model(nodes, inputs, output):
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info(*i) for i in inputs],
        [helper.make_tensor_value_info(*output)],
        initializers=[
            numpy_helper.from_array(np.array([-1], np.int64), "axes"),
            numpy_helper.from_array(np.array([1e-6], np.float32), "eps"),
        ],
        opset=18,
    )


@pytest.mark.parametrize("width", [33, 128, 256, 258, 768, 4096])
def test_fused_chain_matches_separate_ops(model_runner, width):
    widen = helper.make_node("Cast", ["x"], ["xf"], to=_F32)
    mean = [
        helper.make_node("Mul", ["xf", "xf"], ["sq"]),
        helper.make_node("ReduceMean", ["sq", "axes"], ["m"], keepdims=1),
    ]
    divide = [
        helper.make_node("Add", ["m", "eps"], ["a"]),
        helper.make_node("Sqrt", ["a"], ["r"]),
        helper.make_node("Div", ["xf", "r"], ["yf"]),
        helper.make_node("Cast", ["yf"], ["y"], to=_F16),
    ]
    x_info = ("x", _F16, ["b", "s", width])
    m_info = ("m", _F32, ["b", "s", 1])
    y_info = ("y", _F16, ["b", "s", width])
    x = np.random.default_rng(3).normal(0, 1.5, (1, 200, width)).astype(np.float16)

    def run(model, inputs):
        return model_runner.run_sample(model, inputs, reference="cpu")[0][0]

    fused = run(_model([widen, *mean, *divide], [x_info], y_info), [x])
    m = run(_model([widen, *mean], [x_info], m_info), [x])
    separate = run(_model([widen, *divide], [x_info, m_info], y_info), [x, m])
    np.testing.assert_array_equal(fused.view(np.uint16), separate.view(np.uint16))

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Run a dynamic-batch graph whose intermediate ranks are unknown at import.

The graph folds two leading dims into one with a Reshape whose target shape is
computed from ``Shape`` at run time, and stores no intermediate shapes. Shape
inference for an opset-13 Reshape needs a constant target, so ORT cannot type
the result and the importer leaves it and everything after it unranked. The
compiler has to recover each rank before it can convert the ops: here through
Conv, HardSigmoid, Mul, GlobalAveragePool, Flatten, Gemm and Sigmoid.

The lit tests check the recovered types. These runs check that the graph
compiles with no CPU fallback and matches ORT CPU at more than one batch.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_F32 = TensorProto.FLOAT
_FRAMES = 2
_CHANNELS = 3
_SIZE = 8
_FEATURES = 8
_CLASSES = 5


def _gated_conv_classifier():
    """``x[F, batch, C, H, W]`` -> ``y[F * batch, classes]``.

    Frames and batch fold into one dim, then a Conv with a hard-swish
    activation, a squeeze-and-excitation gate, a global pool, a Gemm and a
    Sigmoid.
    """
    rng = np.random.default_rng(7)

    def weight(name, *shape):
        values = rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
        return numpy_helper.from_array(values, name)

    def index(name, value):
        return numpy_helper.from_array(np.array(value, dtype=np.int64), name)

    initializers = [
        *(index(f"i{d}", d) for d in range(5)),
        index("axis0", [0]),
        weight("conv_w", _FEATURES, _CHANNELS, 3, 3),
        weight("conv_b", _FEATURES),
        weight("gate_w", _FEATURES, _FEATURES, 1, 1),
        weight("gate_b", _FEATURES),
        weight("fc_w", _CLASSES, _FEATURES),
        weight("fc_b", _CLASSES),
    ]

    nodes = [helper.make_node("Shape", ["x"], ["shape"])]
    for d in range(5):
        nodes.append(helper.make_node("Gather", ["shape", f"i{d}"], [f"d{d}"], axis=0))
    nodes.append(helper.make_node("Mul", ["d1", "d0"], ["rows"]))
    for name in ("rows", "d2", "d3", "d4"):
        nodes.append(helper.make_node("Unsqueeze", [name, "axis0"], [f"{name}_1d"]))
    hard_sigmoid = {"alpha": 1.0 / 6.0, "beta": 0.5}
    nodes += [
        helper.make_node(
            "Concat", ["rows_1d", "d2_1d", "d3_1d", "d4_1d"], ["target"], axis=0
        ),
        helper.make_node("Reshape", ["x", "target"], ["frames"]),
        helper.make_node(
            "Conv", ["frames", "conv_w", "conv_b"], ["conv"], pads=[1, 1, 1, 1]
        ),
        helper.make_node("HardSigmoid", ["conv"], ["swish_gate"], **hard_sigmoid),
        helper.make_node("Mul", ["conv", "swish_gate"], ["act"]),
        helper.make_node("GlobalAveragePool", ["act"], ["squeezed"]),
        helper.make_node("Conv", ["squeezed", "gate_w", "gate_b"], ["excited"]),
        helper.make_node("HardSigmoid", ["excited"], ["gate"], **hard_sigmoid),
        helper.make_node("Mul", ["act", "gate"], ["gated"]),
        helper.make_node("GlobalAveragePool", ["gated"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["features"], axis=1),
        helper.make_node("Gemm", ["features", "fc_w", "fc_b"], ["logits"], transB=1),
        # Keeps the Gemm result interior: a graph output has a declared shape.
        helper.make_node("Sigmoid", ["logits"], ["y"]),
    ]
    x = helper.make_tensor_value_info(
        "x", _F32, [_FRAMES, "batch", _CHANNELS, _SIZE, _SIZE]
    )
    y = helper.make_tensor_value_info("y", _F32, [None, _CLASSES])
    # Opset 13: from opset 14 a Reshape with a computed target still gets its
    # rank from the length of the target, and nothing arrives unranked.
    return make_model_from_nodes(nodes, [x], [y], initializers=initializers, opset=13)


class TestRankFromComputedReshape:
    @pytest.mark.parametrize("batch", [1, 3])
    def test_gated_conv_classifier_dynamic_batch(self, model_runner, batch):
        model = _gated_conv_classifier()
        rng = np.random.default_rng(batch)
        x = rng.uniform(
            -1.0, 1.0, size=(_FRAMES, batch, _CHANNELS, _SIZE, _SIZE)
        ).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[0].shape == (_FRAMES * batch, _CLASSES)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-4)

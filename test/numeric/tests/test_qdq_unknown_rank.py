#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Run quantized ops whose result rank is unknown at import.

The shape of a Reshape target is read from the input at run time. Its rank is
then only known to the compiler through the shape-inference rules, and ORT's
graph rewrites would otherwise fold the target to a constant first. With those
rewrites off, the importer leaves the Reshape and everything after it
unranked. QuantizeLinear, DequantizeLinear and com.microsoft QLinearSigmoid
then have to carry the rank through, so that the Shape and ConstantOfShape
behind them can be converted.

Without the rules this fails with ``op was not bufferized`` and the session
cannot fall back to CPU.
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes
from framework.ort_ep_backend import OrtEpBackend

_F32 = TensorProto.FLOAT
_IN_SCALE = 1.0 / 64.0
_OUT_SCALE = 1.0 / 32.0
_SIG_SCALE = 1.0 / 256.0


def _quantized_model(with_sigmoid):
    """``x[batch, 4, 6]`` -> ``y[batch * 4, 6]`` through a u8 Q/DQ pair."""

    def const(name, value, dtype):
        return numpy_helper.from_array(np.array(value, dtype=dtype), name)

    initializers = [
        const("start", [0], np.int64),
        const("mid", [1], np.int64),
        const("end", [2], np.int64),
        const("last", [6], np.int64),
        const("in_scale", _IN_SCALE, np.float32),
        const("in_zp", 128, np.uint8),
        const("sig_scale", _SIG_SCALE, np.float32),
        const("sig_zp", 0, np.uint8),
        const("out_scale", _OUT_SCALE, np.float32),
        const("out_zp", 120, np.uint8),
    ]
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Slice", ["shape", "start", "mid"], ["d0"]),
        helper.make_node("Slice", ["shape", "mid", "end"], ["d1"]),
        helper.make_node("Mul", ["d0", "d1"], ["rows"]),
        helper.make_node("Concat", ["rows", "last"], ["target"], axis=0),
        helper.make_node("Reshape", ["x", "target"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "in_scale", "in_zp"], ["q"]),
    ]
    code = "q"
    if with_sigmoid:
        nodes.append(
            helper.make_node(
                "QLinearSigmoid",
                ["q", "in_scale", "in_zp", "sig_scale", "sig_zp"],
                ["g"],
                domain="com.microsoft",
            )
        )
        code = "g"
    # The output scale differs from the input scale, so the pair is not a
    # no-op that the graph rewrites could remove.
    nodes += [
        helper.make_node("DequantizeLinear", [code, "out_scale", "out_zp"], ["d"]),
        helper.make_node("Shape", ["d"], ["d_shape"]),
        helper.make_node(
            "ConstantOfShape",
            ["d_shape"],
            ["ones"],
            value=helper.make_tensor("v", _F32, [1], [1.0]),
        ),
        helper.make_node("Add", ["d", "ones"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _F32, ["batch", 4, 6])],
        [helper.make_tensor_value_info("y", _F32, [None, 6])],
        initializers=initializers,
        # Opset 13: the Reshape target is not a constant, so its result has no
        # rank from the importer.
        opset=13,
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)]
        if with_sigmoid
        else None,
    )


def _cpu_reference(path, x):
    """ORT CPU on the same file, with its default optimizations."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: x})[0]


class TestQdqUnknownRank:
    @pytest.mark.parametrize("with_sigmoid", [False, True], ids=["qdq", "qsigmoid"])
    @pytest.mark.parametrize("batch", [1, 3])
    def test_unoptimized_graph(self, model_runner, tmp_path, with_sigmoid, batch):
        if not isinstance(model_runner.backend, OrtEpBackend):
            pytest.skip("needs the EP backend: --backend ort_ep")
        model = _quantized_model(with_sigmoid)
        # onnx writes IR 14 for this opset; the installed runtime reads 13 at
        # most, and an opset-13 graph is valid at IR 8.
        model.ir_version = 8
        path = tmp_path / "model.onnx"
        onnx.save(model, str(path))

        x = np.random.default_rng(batch).uniform(-1.9, 1.9, size=(batch, 4, 6))
        x = x.astype(np.float32)
        actual = model_runner.backend.run(str(path), [x], optimize=False)[0]
        expected = _cpu_reference(path, x)

        assert actual.shape == (batch * 4, 6)
        # The float output is one dequantize step, so a rounding tie on either
        # quantize may move the code it reads by one, which is _OUT_SCALE in
        # the output in both variants.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=_OUT_SCALE * 1.01)

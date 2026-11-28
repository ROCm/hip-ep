#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Half-rotated rotary embedding written out as element-wise ops.

Qwen-VL style vision encoders apply RoPE to each [patches, heads, dim] head
tensor as

    F   = Concat(f, f)                     # f [patches, dim / 2] angles
    cos = Unsqueeze(Cast(Cos(F)), 1);  sin = Unsqueeze(Cast(Sin(F)), 1)
    x1, x2 = Split(x, [dim / 2, dim / 2], axis=-1)
    out = x * cos + Concat(-x2, x1) * sin

which hip-fusion-transform folds into one hip.rope. These cases pin its
numerics for the encoder's head shape, a few head dims, and a symbolic patch
count.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_model(
    seq: int, heads: int, dim: int, dynamic: bool = False, head_major: bool = False
):
    # head_major: the rotated tensor feeds a [1, 0, 2] transpose, as the q and
    # k of the encoder feed their attention, instead of being the graph output.
    s = "patches" if dynamic else seq
    half = dim // 2
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [s, heads, dim])
    f = helper.make_tensor_value_info("f", TensorProto.FLOAT, [s, half])
    out_shape = [heads, s, dim] if head_major else [s, heads, dim]
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, out_shape)
    initializers = [
        numpy_helper.from_array(np.array([half, half], dtype=np.int64), "split"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
    ]
    nodes = [
        helper.make_node("Concat", ["f", "f"], ["F"], axis=1),
        helper.make_node("Cos", ["F"], ["cos32"]),
        helper.make_node("Sin", ["F"], ["sin32"]),
        helper.make_node("Cast", ["cos32"], ["cos16"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["sin32"], ["sin16"], to=TensorProto.FLOAT16),
        helper.make_node("Unsqueeze", ["cos16", "axis1"], ["cos"]),
        helper.make_node("Unsqueeze", ["sin16", "axis1"], ["sin"]),
        helper.make_node("Split", ["x", "split"], ["x1", "x2"], axis=-1),
        helper.make_node("Neg", ["x2"], ["nx2"]),
        helper.make_node("Concat", ["nx2", "x1"], ["rx"], axis=-1),
        helper.make_node("Mul", ["x", "cos"], ["direct"]),
        helper.make_node("Mul", ["rx", "sin"], ["crossed"]),
        helper.make_node(
            "Add", ["direct", "crossed"], ["rot" if head_major else "out"]
        ),
    ]
    if head_major:
        nodes.append(helper.make_node("Transpose", ["rot"], ["out"], perm=[1, 0, 2]))
    return make_model_from_nodes(nodes, [x, f], [out], initializers)


def _inputs(seq, heads, dim, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, [seq, heads, dim]).astype(np.float16)
    pos = np.arange(seq, dtype=np.float32)[:, None]
    inv = 1.0 / (10000.0 ** (np.arange(dim // 2, dtype=np.float32) / (dim // 2)))
    return [x, (pos * inv).astype(np.float32)]


class TestVisionRotary:
    @pytest.mark.parametrize(
        "seq,heads,dim",
        [
            (256, 16, 72),  # the encoder's head shape
            (300, 4, 72),  # patch count not a power of two
            (130, 2, 64),
            (96, 3, 80),
        ],
    )
    def test_fp16(self, model_runner, seq, heads, dim):
        model = _make_model(seq, heads, dim, head_major=True)
        actual, expected = model_runner.run_sample(
            model, _inputs(seq, heads, dim, seed=seq + dim)
        )
        compare_outputs(actual, expected, atol=4e-3)

    @pytest.mark.parametrize("seq", [256, 7292])
    def test_fp16_dynamic_patches(self, model_runner, seq):
        model = _make_model(seq, 16, 72, dynamic=True, head_major=True)
        actual, expected = model_runner.run_sample(
            model, _inputs(seq, 16, 72, seed=seq)
        )
        compare_outputs(actual, expected, atol=4e-3)

    def test_fp16_dynamic_graph_output(self, model_runner):
        # Left unfused: the rotated tensor itself is the graph output.
        model = _make_model(300, 16, 72, dynamic=True)
        actual, expected = model_runner.run_sample(model, _inputs(300, 16, 72, seed=3))
        compare_outputs(actual, expected, atol=4e-3)
